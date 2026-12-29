# pg_cubelet

[![CI](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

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
  `vector_ip_ops` (`halfvec_..._ops` for `halfvec`). Up to 3,776 dimensions.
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

`cubelet` is an inverted-file (IVF) index [1] of RaBitQ codes [2]. The rows are clustered into lists, and each
list stores its vectors as codes of about one bit per dimension. A search scores the codes in the lists nearest
the query, then ranks the best candidates by their exact distance, read from the table. Numbers in brackets
refer to the [papers](#papers); the [SQL reference](docs/reference.md) has the settings and measurements.

### What is stored

- **Metapage**: the index's parameters, its random seed and its calibrated search defaults.
- **Filter statistics**: one page with the counts of the most frequent filter values, if the index has a filter
  column.
- **Centroid directory**: where each list is and what its centroid is, with the lists in
  [groups](#the-centroid-directory-and-its-groups).
- **List pages**: a record for each row, with its code, four correction terms, its location in the table and its
  filter value, if any. At 768 dimensions a record is 116 bytes (125 with a filter column), against about 3 KB
  for the `vector` itself.

### The centroid directory and its groups

Finding the lists nearest a vector means comparing it with centroids, and a large index has thousands of them. So
the directory is a tree of two levels [12, 13]: it keeps lists with close centroids together in a group, and gives
each group a center.

```
metapage ─> center pages             directory pages, a chain a group       list pages, a chain a list

            center of group 1 ─────> centroid of list 1 ──────────────────> codes of its rows
                                     centroid of list 2 ──────────────────> ...
            center of group 2 ─────> centroid of list 3 ──────────────────> ...
            ...                      ...
```

- **Finding lists**: the vector is compared with every group's center first, then only with the centroids in the
  nearest groups: 64 of them for a search, 16 for an insert. 100 million rows get 10,000 lists in 200 groups of
  about 50, so a search makes about 3,400 comparisons, not 10,000, and an insert about 1,000.
- **When there are groups**: an index of 1,000 lists or more has about `2 * sqrt(lists)`. A smaller one has a single
  group, and compares every centroid. So does a search of an index of up to 64 groups.
- **What it costs**: the nearest list can lie in a group that is not among the nearest. Calibration searches by groups
  too, so the number of lists to probe makes up for it.
- **Stored centroids**: a centroid or center takes two bytes a dimension, two 8-bit floats [5], the second for what
  the first rounds away. Rows are assigned to and encoded against the centroid as stored, so the rounding hardly
  affects their codes. A centroid must fit one page, and so must 16 codes, which limits an index to 3,776
  dimensions.
- **In memory**: sessions read the directory once and compare centroids there, as 32-bit floats. They share one copy
  if it takes 1 MB or more, where [shared memory allows](docs/reference.md#memory-of-the-centroid-directory).
- **As the index grows**: a list that `VACUUM` splits leaves both halves in its group, so groups fill up. Once they are
  about twice as crowded as even ones, or a single group reaches 1,000 lists, `VACUUM` groups the lists anew: it
  writes a new directory beside the old one and switches to it in one step. No row moves, and searches and inserts
  go on meanwhile.

### Build

1. **Sample.** K-means trains on a random sample [3, 4] of 250 rows per list, but at least 100,000 (every row of a
   smaller table). From 32 dimensions on, the sample is held in memory as 8-bit floats, a variant of [5].
2. **Cluster.** By default there are `sqrt(rows)` lists (`n_lists`). Up to ten Lloyd iterations [6] run on the first
   100,000 sample rows (fewer if `cubelet.build_work_mem` is too small), then mini-batch steps on the others [7]. An
   iteration compares a row only with the centroids that moved far enough to have become its nearest: the triangle
   inequality rules out the rest [8, 9]. Cosine indexes use spherical k-means [10]. Inner-product indexes cluster by
   L2, a simpler variant of [11], as the centroid with the largest norm would otherwise attract most rows.
3. **Group and assign.** From 1,000 lists on, the centroids are themselves clustered into the directory's
   [groups](#the-centroid-directory-and-its-groups). Each row joins the list of its nearest centroid, looked for in
   its 16 nearest groups. This is much faster than comparing every centroid, but misses the nearest for some rows:
   about 1.5% of them at 10,000 lists.
4. **Encode.** The row's offset from its centroid is padded with zeros to a multiple of 64 dimensions (at least 256)
   and randomly rotated. The signs of the result are the row's code [2]. The rotation is four rounds of random
   signs, 64-point Walsh-Hadamard transforms [14] and a permutation, after [15, 16, 17]. It is not stored, but
   regenerated from the seed with SplitMix64 [18].
5. **Write.** The records are sorted by list, and their codes interleaved in blocks of 16, 32 or 64 rows, which SIMD
   instructions score together [19].
6. **Calibrate.** Up to 200 sample queries (rows of the table, or your own with `calibration_queries`) search the new
   lists. The index keeps the cheapest number of lists to probe and rows to rescore that reaches the target
   recall@10 (`target_recall`, 0.95 by default) with a safety margin.

A table of fewer than 1,000 rows (`small_n_threshold`) gets a flat index: one list, which a search reads whole, so
its results are exact. Once it has grown past that, `VACUUM` splits the list, and searches become approximate, with
uncalibrated defaults until a rebuild.

### Search

1. **Pick lists.** The lists whose centroids are nearest the query are probed. With more than 64
   [groups](#the-centroid-directory-and-its-groups), only the centroids in the 64 nearest are compared, unless those
   hold too few lists. Searches that filter on the
   filter column or go on past the first batch, and all under `relaxed_order` or `strict_order`
   (`cubelet.iterative_scan`), compare every centroid.
2. **Score codes.** The query is rotated like the rows and quantized to 4 bits per dimension, with random rounding.
   Table lookups then score every code in the lists, a block at a time [2, 19]. The estimated distance is unbiased
   and comes with an error bound.
3. **Rescore.** The best candidates are fetched from the table, best estimate first, and sorted by exact distance.
   By default the first batch can stop early, after at least 100 rows, once the error bound (doubled, for safety)
   shows that the remaining candidates are very unlikely to reach the top results [2].

So a search can miss a row, but never ranks one by its estimate. If the query needs more rows, the scan goes on with
further batches, and by default the order then holds only within each batch. It ends after rescoring 20,000 rows
(`cubelet.max_scan_tuples`), even if the `LIMIT` is not filled.

An equality filter on the filter column is applied while the codes are read. If the statistics put the matching rows
at 1% or less (`cubelet.mode_l_threshold`), the search finds all of them in the lists and rescores every one, which
is exact. Otherwise it goes as above with only matching rows as candidates, but probes more lists (up to half) and
rescores up to 1,000 rows by default.

### Changes over time

- **Insert**: the row is encoded and appended to the list of its nearest centroid, found by groups as in the build.
  Centroids do not move.
- **`VACUUM`** removes dead rows and splits a list over 1.5 times its expected length in two, by 2-means with k-means++
  seeding [20]. This is the split step of SPFresh [21], without its reassignment of rows in neighboring lists. The
  default number of lists to probe grows with the square root of the number of lists. From 1,000 lists on, `VACUUM`
  also [groups the lists anew](#the-centroid-directory-and-its-groups) once splits have crowded the groups.
- **Recalibration**: rows unlike those the index was built on lower its recall. `cubelet.recalibrate()` measures again
  how many lists to probe for the target recall, without a rebuild.
- **Rebuild**: only a `REINDEX` clusters all rows anew. `cubelet.index_overread()` tests how much more a search reads
  than it would after one, by comparing the index with a small sample of the table [22], freshly clustered.

The optional background worker (`shared_preload_libraries = 'pg_cubelet'`) maintains the indexes scheduled with
`cubelet.schedule_maintenance()`, and schedules by itself a flat index that its table has outgrown (at 2,000 rows by
default):

- It recalibrates an index once a fifth of its rows are new.
- It rebuilds an outgrown flat index, and any other that passes 100,000 or 1,000,000 rows
  (`cubelet.auto_rebuild_at`) and has at least doubled since its last build. If the index holds more than twice the
  largest of those sizes, it only warns.
- It also warns of an index not built flat once the extra work of its searches adds up to the cost of a rebuild (by
  default), a rent-or-buy rule [23].

The [runbook](docs/runbook.md#index-maintenance) has the details.

### Papers

1. Jégou, Douze, Schmid. *Product Quantization for Nearest Neighbor Search.* TPAMI 2011.
2. Gao, Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate
   Nearest Neighbor Search.* SIGMOD 2024.
3. Bentley, Floyd. *Programming Pearls: A Sample of Brilliance.* Communications of the ACM 1987.
4. Lemire. *Fast Random Integer Generation in an Interval.* ACM TOMACS 2019.
5. Micikevicius et al. *FP8 Formats for Deep Learning.* arXiv:2209.05433, 2022.
6. Lloyd. *Least Squares Quantization in PCM.* IEEE Transactions on Information Theory 1982.
7. Sculley. *Web-Scale K-Means Clustering.* WWW 2010.
8. Hamerly. *Making k-means Even Faster.* SDM 2010.
9. Kaukoranta, Fränti, Nevalainen. *A Fast Exact GLA Based on Code Vector Activity Detection.* IEEE Transactions
   on Image Processing 2000.
10. Dhillon, Modha. *Concept Decompositions for Large Sparse Text Data Using Clustering.* Machine Learning 2001.
11. Auvolat et al. *Clustering is Efficient for Approximate Maximum Inner Product Search.* arXiv:1507.05910, 2015.
12. Nistér, Stewénius. *Scalable Recognition with a Vocabulary Tree.* CVPR 2006.
13. Muja, Lowe. *Scalable Nearest Neighbor Algorithms for High Dimensional Data.* TPAMI 2014.
14. Fino, Algazi. *Unified Matrix Treatment of the Fast Walsh-Hadamard Transform.* IEEE Transactions on
    Computers 1976.
15. Ailon, Chazelle. *Approximate Nearest Neighbors and the Fast Johnson-Lindenstrauss Transform.* STOC 2006.
16. Yu et al. *Orthogonal Random Features.* NeurIPS 2016.
17. Le, Sarlós, Smola. *Fastfood: Computing Hilbert Space Expansions in Loglinear Time.* ICML 2013.
18. Steele, Lea, Flood. *Fast Splittable Pseudorandom Number Generators.* OOPSLA 2014.
19. André, Kermarrec, Le Scouarnec. *Cache Locality Is Not Enough: High-Performance Nearest Neighbor Search
    with Product Quantization Fast Scan.* VLDB 2015.
20. Arthur, Vassilvitskii. *k-means++: The Advantages of Careful Seeding.* SODA 2007.
21. Xu et al. *SPFresh: Incremental In-Place Update for Billion-Scale Vector Search.* SOSP 2023.
22. Vitter. *Random Sampling with a Reservoir.* ACM TOMS 1985.
23. Karlin, Manasse, Rudolph, Sleator. *Competitive Snoopy Caching.* Algorithmica 1988.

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
