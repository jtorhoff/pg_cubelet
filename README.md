# pg_cubelet

[![CI](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

> [!NOTE]
> pg_cubelet is under active development and is not ready for production use.

An open-source PostgreSQL extension that adds a vector index access method, `cubelet`, to the
Postgres database you already run. Keep your tables and your pgvector queries; the index is built,
stored and searched inside Postgres, in WAL-logged pages like any other index's, with no account or
network access.

- **IVF with RaBitQ codes**: a build clusters the rows into lists and stores each vector as a code of
  about one bit per dimension. A search scores the codes in the lists nearest the query, then rescores
  the best candidates with the exact distance, read from the table. The build measures how many lists
  and candidates that takes for a target recall (0.95 by default).
- **Filtered search**: an index can carry one integer or text filter column, such as a tenant ID, and
  applies an equality filter on it during the search instead of after it. When few rows match, it
  rescores all of them, so the result is exact.
- **pgvector compatible**: index existing `vector` and `halfvec` columns as they are, with pgvector's
  distance operators and operator classes of the same names: `vector_cosine_ops`, `vector_l2_ops` and
  `vector_ip_ops` (`halfvec_..._ops` for `halfvec`). Up to 2,037 dimensions.
- **Maintenance built in**: inserts join the nearest list, and `VACUUM` splits lists that have grown too
  long. An optional background worker looks after scheduled indexes: it measures again how many lists a
  search needs as new rows come in, rebuilds an index at a few sizes as it grows, and warns when another
  rebuild would pay.

## Quickstart

**Requirements:** PostgreSQL 19, superuser access, and [pgvector][pgvector] installed on the
server.

Install it one of two ways:

- **From source**: see [Build from source](#build-from-source).
- **Docker**: the [Dockerfile](Dockerfile) builds the [`pgvector/pgvector`](https://hub.docker.com/r/pgvector/pgvector)
  image with `pg_cubelet` added (Postgres 19):
  `docker build -t pg_cubelet .`, then `docker run -d -e POSTGRES_PASSWORD=secret pg_cubelet`
  (add `-c shared_preload_libraries=pg_cubelet` for the background maintenance worker).
  On amd64 the image needs a CPU with x86-64-v3 (AVX2, FMA): on one without, its library crashes Postgres. A
  build from source has no such need.

Then create the extensions and index a vector column:

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_cubelet;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES (1, '[1,2,3]'), (2, '[4,5,6]'), (3, '[7,8,9]');

-- CREATE INDEX ... USING cubelet (embedding vector_cosine_ops), in one call.
SELECT cubelet.create_index('items', 'embedding');

SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
```

`cubelet.create_index(tbl, col, metric => 'l2', filter_column => 'tenant_id')` picks another metric
(`cosine`, `l2` or `ip`) and a filter column; a plain `CREATE INDEX ... USING cubelet` works too. The
[SQL reference](docs/reference.md) lists every function and setting.

## Build from source

pg_cubelet is built with [pgrx](https://github.com/pgcentralfoundation/pgrx). You need a Rust
toolchain and the headers of the Postgres you're building for (`pg_config` on your `PATH`, or
pass its path to `--pg-config`).

```bash
git clone https://github.com/jtorhoff/pg_cubelet.git
cd pg_cubelet/pg_cubelet
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg19 "$(which pg_config)"
cargo pgrx install --release                  # builds and installs into that Postgres
```

`cargo pgrx install` writes the extension into the Postgres `pg_config` points at; then
`CREATE EXTENSION vector; CREATE EXTENSION pg_cubelet;` as above. The vector kernels pick AVX-512,
AVX2 or NEON at runtime, so no `target-cpu` flag is needed. For running the tests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## How the index works

`cubelet` is an inverted-file (IVF) index [1] with RaBitQ codes. Vectors are clustered into lists, and each
list holds a small binary code per row instead of the vector. A search scores the codes in the lists
nearest the query, then computes exact distances from the table for the best candidates. Numbers in
brackets refer to the [papers](#papers) below; the [SQL reference](docs/reference.md) has the details and
the settings.

### What is stored

- **Metapage**: the index's parameters, its random seed and the search defaults measured by its build or its
  last recalibration.
- **Filter statistics**: one page, only if the index has a filter column.
- **Centroid directory**: two levels of pages. The lists are in groups of close ones: the upper level holds each
  group's center, the lower one the centroid and first page of each of its lists. An index built with fewer than
  1,000 lists has a single group, until `VACUUM` has split them into that many.
- **List pages**: a record for each row, with its code, a few correction terms, its location in the table
  and, if there is one, its filter value. At 768 dimensions a record is 116 bytes (125 with a filter
  column), 64 to a page, against about 3 KB for the `vector` itself.

### Construction

1. **Cluster.** By default the build makes about `sqrt(rows)` lists (`n_lists`). It runs k-means on a sample
   of the rows, finishing with mini-batch steps if the sample is large [2]. The full iterations skip
   comparisons that, by the triangle inequality, cannot change a row's list [3]. Cosine indexes use spherical
   k-means [4]. Inner-product indexes cluster by L2, a simpler variant of [5], as the centroid with the
   largest norm would otherwise attract most rows.
2. **Assign.** Each row joins the list of its nearest centroid. From 1,000 lists on, the centroids are
   themselves clustered into about `2 * sqrt(lists)` groups, and a row is compared only with the centroids in
   its 16 closest groups [6, 7]. That is much faster over many lists, but the centroid it finds is not always
   the nearest of all. The index keeps these groups for inserts and searches. The mini-batch steps of k-means
   assign their rows the same way, by groups of their own.
3. **Encode.** The row's offset from its centroid is padded with zeros to a multiple of 64 dimensions (at
   least 256), randomly rotated and reduced to one sign bit per dimension: its RaBitQ code [8]. The rotation
   combines random signs, Walsh-Hadamard transforms [9] and permutations, after [10, 11, 12]; it is
   regenerated from the seed, not stored.
4. **Write.** The records are sorted by list and written, their codes interleaved in blocks of 16, 32 or 64
   rows, so that SIMD instructions score a block at a time [13].
5. **Calibrate.** The build runs up to 200 sample queries against the new lists and keeps the cheapest
   number of lists to probe and rows to rescore that reaches the target recall@10 (0.95 by default). It ranks
   the lists as a search does, so the numbers make up for near lists that the groups miss.

A build clusters and assigns on several threads (`cubelet.build_parallelism`) and holds at most 256 MB by default
(`cubelet.build_work_mem`; more only if a very large table needs it), sorting on temporary files past that.
`pg_stat_progress_create_index` shows its phase and progress.

An index built on fewer than 1,000 rows (`small_n_threshold`) is not clustered or calibrated: it is one
flat list, and a search reads all of it and is exact. Once it has grown past that, `VACUUM` splits the
list, and searches become approximate, with uncalibrated defaults until a rebuild.

### Search

1. Pick the lists whose centroids are nearest the query. In an index of more than 64 groups (over 1,024 lists
   when built), the query is compared with the groups' centers first, then only with the centroids in the 64
   closest groups [6, 7], unless those hold too few lists. Searches with an equality filter on the index's filter
   column, those that go on for more rows, and all under `relaxed_order` or `strict_order`
   (`cubelet.iterative_scan`) compare every centroid.
2. Quantize the query to 4 bits per dimension and score every code in those lists with table lookups
   [8, 13]. The estimated distance is unbiased and comes with an error bound.
3. Fetch the best candidates from the table and compute their exact distances. By default the first batch
   can stop early, after at least 100 rows, once the error bound shows that the remaining candidates are
   very unlikely to reach the top results [8].

Each batch of results is sorted by exact distance: a search can miss a row, but never ranks one by its
estimate. If the query needs more rows, the scan goes on with further batches, and by default the order
then holds only within each batch. It ends once it has rescored 20,000 rows by default
(`cubelet.max_scan_tuples`), even if the `LIMIT` is not filled.

An equality filter on the index's filter column is applied during the search. If the index estimates that
at most 1% of the rows match (`cubelet.mode_l_threshold`), it finds all of them in the lists and rescores
every one, which is exact. Otherwise it searches as above, but probes up to half of the lists and
rescores up to 1,000 rows by default. Only matching rows become candidates, and a block of codes without
a match is not scored.

### Changes over time

- **Insert**: the row is encoded and appended to the list of its nearest centroid, found by groups as the build
  does. Centroids do not move.
- **`VACUUM`**: dead rows are removed, and a list that has grown well past its expected length is split in
  two, by 2-means with k-means++ seeding [14]. This is the split step of SPFresh [15], without its
  reassignment of rows in neighboring lists. The default number of lists to probe grows with the square root
  of the number of lists.
- **New groups**: both halves of a split list stay in its group, so groups fill up. Once they are crowded, in an
  index of 1,000 lists or more, `VACUUM` clusters the centroids into groups again. That rewrites the centroid
  directory only: no row moves, and searches and inserts go on meanwhile.
- **Recalibration**: rows unlike those the index was built on lower its recall. `cubelet.recalibrate()` measures
  again how many lists a search has to probe for the target recall, without a rebuild: the lists and the number
  of rows to rescore stay as they are.
- **Rebuild**: only a `REINDEX` clusters all rows anew. `cubelet.index_overread()` tests how much more a search
  reads than it would after one, by comparing the index with a small, freshly clustered sample of the table.

The optional background worker (`shared_preload_libraries = 'pg_cubelet'`) does the last two for the indexes
scheduled with `cubelet.schedule_maintenance()`, and schedules by itself an index built flat that the table has
outgrown (at 2,000 rows by default):

- It recalibrates an index once a fifth of its rows are new.
- It rebuilds an index built flat once outgrown, and any other when it passes 100,000 or 1,000,000 rows
  (`cubelet.auto_rebuild_at`) and has at least doubled since its last build.
- It only warns of an index that is due but holds more than twice the largest of those sizes, and of any not built
  flat once the extra work of its searches adds up to the cost of a rebuild (by default), a rent-or-buy rule [16].

### Papers

1. Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* TPAMI 2011.
2. Sculley. *Web-Scale K-Means Clustering.* WWW 2010.
3. Hamerly. *Making k-means Even Faster.* SDM 2010.
4. Dhillon, Modha. *Concept Decompositions for Large Sparse Text Data Using Clustering.* Machine Learning 2001.
5. Auvolat et al. *Clustering is Efficient for Approximate Maximum Inner Product Search.* arXiv:1507.05910, 2015.
6. Nistér, Stewénius. *Scalable Recognition with a Vocabulary Tree.* CVPR 2006.
7. Muja, Lowe. *Scalable Nearest Neighbor Algorithms for High Dimensional Data.* TPAMI 2014.
8. Gao, Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate
   Nearest Neighbor Search.* SIGMOD 2024.
9. Fino, Algazi. *Unified Matrix Treatment of the Fast Walsh-Hadamard Transform.* IEEE Transactions on
   Computers 1976.
10. Ailon, Chazelle. *Approximate Nearest Neighbors and the Fast Johnson-Lindenstrauss Transform.* STOC 2006.
11. Yu et al. *Orthogonal Random Features.* NeurIPS 2016.
12. Le, Sarlós, Smola. *Fastfood: Computing Hilbert Space Expansions in Loglinear Time.* ICML 2013.
13. André, Kermarrec, Le Scouarnec. *Cache Locality Is Not Enough: High-Performance Nearest Neighbor Search
    with Product Quantization Fast Scan.* VLDB 2015.
14. Arthur, Vassilvitskii. *k-means++: The Advantages of Careful Seeding.* SODA 2007.
15. Xu et al. *SPFresh: Incremental In-Place Update for Billion-Scale Vector Search.* SOSP 2023.
16. Karlin, Manasse, Rudolph, Sleator. *Competitive Snoopy Caching.* Algorithmica 1988.

## Documentation

- [SQL reference](docs/reference.md): every function, setting, and error message
- [Operator runbook](docs/runbook.md): monitoring, upgrades, and maintenance; start with `SELECT * FROM cubelet.doctor()`
- [Changelog](CHANGELOG.md)

## Support

- **Questions, bugs and feature requests**: [GitHub issues](https://github.com/jtorhoff/pg_cubelet/issues)
- **Security issues**: see [SECURITY.md](SECURITY.md)

## Contributing

Start with an issue. See [CONTRIBUTING.md](CONTRIBUTING.md) for how proposals and pull requests
work.

## Origin

pg_cubelet is a fork of [pg_pinecone](https://github.com/pinecone-io/pg_pinecone) by Pinecone Systems, Inc.,
keeping its native engine and dropping the parts that call Pinecone's service. It is not affiliated with or
endorsed by Pinecone. Moving from pg_pinecone: see the [runbook](docs/runbook.md#moving-from-pg_pinecone).

## License

[Apache License 2.0](LICENSE); see [NOTICE](NOTICE).

<!-- Links -->
[pgvector]: https://github.com/pgvector/pgvector
