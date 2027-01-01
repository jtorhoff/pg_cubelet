# pg_cubelet <picture><source media="(prefers-color-scheme: dark)" srcset="assets/icon-dark.svg"><img src="assets/icon.svg" width=40px align="absmiddle" alt="" /></picture>

`pg_cubelet` is an open-source PostgreSQL extension that adds a vector index access method, `cubelet`, to the
database you already run. Existing tables and pgvector queries stay as they are, while the index is built, stored
and searched inside PostgreSQL, in WAL-logged pages like any other index's. Each vector is stored as a corner of a
small hypercube centered on its cluster's centroid, hence the name.

- **IVF with RaBitQ codes.** A build clusters the rows into lists and stores each vector as a compact code of about
  one bit per dimension. A search first scores the codes in the lists nearest to the query, then rescores the best
  candidates using their exact distances, computed from the original vectors in the table. The build also measures
  how many lists and candidates are needed to reach a target recall (0.95 by default).
- **Filtered search.** An index can include one integer or text filter column, such as a tenant identifier. An
  equality filter on this column is applied during the search rather than after it. When only a few rows match, the
  search rescores all of them, so the result is exact.
- **pgvector compatibility.** The index works on existing `vector(n)` and `halfvec(n)` columns of up to 3,776
  dimensions. It uses pgvector's distance operators, and its operator classes have the same names as pgvector's:
  `vector_cosine_ops`, `vector_l2_ops` and `vector_ip_ops` (`halfvec_..._ops` for `halfvec`).
- **Built-in maintenance.** Insertions add each row to its nearest list, and `VACUUM` splits lists that have grown
  too long. An optional background worker maintains scheduled indexes: it measures again how many lists a search
  needs as new rows arrive, rebuilds an index at a few sizes as it grows, and warns when a further rebuild would be
  worthwhile.

## Quickstart

`pg_cubelet` requires PostgreSQL 19, superuser access and [pgvector][pgvector] installed on the server. There are
two ways to install it:

- **From source.** Follow the steps in [Build from source](#build-from-source).
- **With Docker.** The [Dockerfile](Dockerfile) adds `pg_cubelet` to the
  [`pgvector/pgvector`](https://hub.docker.com/r/pgvector/pgvector) image for PostgreSQL 19. Build it with
  `docker build -t pg_cubelet .` and start it with `docker run -d -e POSTGRES_PASSWORD=secret pg_cubelet`. To enable
  the background maintenance worker, add `-c shared_preload_libraries=pg_cubelet` to the end of the `docker run`
  command.

  On amd64, the image requires a CPU that supports x86-64-v3 (AVX2, FMA and F16C, among others). On a CPU without
  it, the extension's library crashes PostgreSQL. A build from source does not have this requirement.

Once it is installed, create the extensions and index a vector column:

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_cubelet;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES (1, '[1,2,3]'), (2, '[4,5,6]'), (3, '[7,8,9]');

-- CREATE INDEX ... USING cubelet (embedding vector_cosine_ops), in one call.
SELECT cubelet.create_index('items', 'embedding');

SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
```

`cubelet.create_index` uses cosine distance by default. To choose another metric (`cosine`, `l2` or `ip`) or add a
filter column, pass them as arguments:
`cubelet.create_index(tbl, col, metric => 'l2', filter_column => 'tenant_id')`. A plain
`CREATE INDEX ... USING cubelet` works as well. The [SQL reference](docs/reference.md) describes every function and
setting.

## Build from source

`pg_cubelet` is written in Rust and built with [pgrx](https://github.com/pgcentralfoundation/pgrx). Building it
requires Rust 1.99.1 or later, Clang and the headers of the target PostgreSQL installation. The commands below locate
that installation through the `pg_config` on your `PATH`; to use a different one, pass its path to `cargo pgrx init`
and, with `--pg-config`, to `cargo pgrx install`.

```bash
git clone https://github.com/jtorhoff/pg_cubelet.git
cd pg_cubelet/pg_cubelet
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg19 "$(which pg_config)"
cargo pgrx install --release                  # builds and installs into that Postgres
```

`cargo pgrx install` writes the extension into the PostgreSQL installation that `pg_config` points to. The
extensions can then be created as shown in the [quickstart](#quickstart). The vector kernels select AVX-512, AVX2 or
NEON at runtime, with scalar code as the fallback, so no `target-cpu` flag is needed.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to run the tests.

## How the index works

`cubelet` combines an inverted-file (IVF) index [1] with RaBitQ vector quantization [2]. IVF reduces the search
space by partitioning vectors into clusters, while RaBitQ provides a compact representation that allows approximate
distances to be evaluated efficiently. Together, they make it possible to search large vector collections without
repeatedly loading and comparing every full-dimensional vector.

The index follows a two-stage search strategy: it first estimates distances using compressed representations to
identify promising candidates, then retrieves the original vectors and computes their exact distances to determine
the final ranking. This separates the inexpensive work of finding candidates from the more expensive work of
evaluating them precisely.

Numbers in brackets refer to the [papers](#papers) listed at the end; the [SQL reference](docs/reference.md) has
the settings and measurements.

### What is stored

The index is organized into several types of pages:

- **Metapage:** Stores the index configuration, random seed and calibrated search parameters, including the default
  number of lists to probe and candidates to rescore.
- **Filter statistics:** One page that stores counts of the most frequent values in the optional filter column,
  allowing the search to estimate filter selectivity.
- **Centroid directory:** Maps each list to its centroid and its location in the index. For larger indexes, it also
  organizes lists into [groups](#the-centroid-directory-and-its-groups) to accelerate centroid lookup.
- **List pages:** Store one record per indexed row. Each record contains its RaBitQ code, four correction terms
  used by the distance estimator, the corresponding tuple location in the PostgreSQL table and, optionally, its
  filter value.

A row whose vector is `NULL` has no record. A cosine index also leaves out rows whose vector is all zeros, as
pgvector's indexes do: such a vector has no cosine distance, so an index scan never returns these rows.

The compressed representation substantially reduces the amount of data that must be read during search. For
example, at 768 dimensions, a record occupies 116 bytes, or 125 bytes with a filter column, compared with
approximately 3 KB for the original `vector`.

### The centroid directory and its groups

An IVF index partitions the vector space into regions represented by centroids. During index construction, each
vector is assigned to its nearest centroid and stored in the corresponding inverted list. At query time, only
selected lists are searched, rather than the entire dataset.

Finding the nearest centroids can itself become expensive as the number of lists grows. To address this, `cubelet`
introduces a two-level centroid directory, inspired by hierarchical vocabulary trees and scalable nearest-neighbor
search structures [12, 13].

The directory first organizes nearby list centroids into groups. Each group has a representative center, allowing
the search to identify promising groups before examining their individual centroids. The hierarchy is therefore:

1. **Group centers:** Represent collections of nearby list centroids.
2. **List centroids:** Represent individual IVF partitions.
3. **Inverted lists:** Contain the compressed records assigned to each centroid.

```
   Metapage
      |
      +-------------------------+
      |                         |
      v                         v
Center-page chain         Stats page
      |              (filtered indexes only)
      |
      +-------------------------+-------------------------+
      |                         |                         |
      v                         v                         v
 Center entry              Center entry        ... more center entries
   (group 1)                 (group 2)
      |                         |
      v                         v
Directory-page chain      Directory-page chain
   (group 1)                 (group 2)
      |                         |
      +------------+            +------------+
      |            |            |            |
      v            v            v            v
   Centroid     Centroid     Centroid     Centroid
    entry        entry        entry        entry
   (list 1)     (list 2)     (list 3)     (list 4)
      |            |            |
      v            v            v
  List-page    List-page    List-page     No list pages
    chain        chain        chain       (empty list)
   (list 1)     (list 2)     (list 3)
      |            |            |
      v            v            v
   Records      Records      Records
```

For an index with at least 1,000 lists, the number of groups is approximately twice the square root of the number
of lists. Smaller indexes use a single group, and compare every centroid. So does a search of an index with up to
64 groups.

A search first compares the query with the group centers and then examines the centroids belonging to the 64
nearest groups. An insertion uses the 16 nearest groups. This reduces the number of centroid comparisons
considerably: 100 million rows get 10,000 lists in 200 groups of about 50, so a search makes about 3,400
comparisons instead of 10,000, and an insertion about 1,000. However, it can occasionally overlook the globally
nearest centroid. The search calibration accounts for this approximation by measuring how many lists need to be
probed to achieve the desired recall.

Centroids are stored using two 8-bit floating-point values per dimension, a variant of [5]. The second value
captures the rounding error of the first, improving the accuracy of the stored representation. Rows are assigned to
and encoded against the centroid as stored, so the rounding hardly affects their codes, unless the vectors lie
[very far from the origin](docs/reference.md#limits) for their spread. A centroid must fit within a single
PostgreSQL page, and so must a block of 16 vector codes, together with the other fields of its records; this
imposes the current maximum dimensionality of 3,776.

Sessions read the directory into memory, and again after a list split or rewrite, a regrouping or a recalibration,
and compare centroids there as 32-bit floats. They share one copy if it takes 1 MB or more, where
[shared memory allows](docs/reference.md#memory-of-the-centroid-directory).

### Build

Index construction consists of clustering the data, assigning vectors to lists, encoding them with RaBitQ and
calibrating the resulting index.

1. **Sampling.** A random sample [3, 4] is collected for clustering, containing approximately 250 rows per list,
   with a minimum of 100,000 rows and at most what a quarter of `cubelet.build_work_mem` can draw (about 2.8
   million rows by default). Smaller tables are sampled in full. For vectors with at least 32 dimensions, the
   sample is held in memory using an 8-bit floating-point representation, a variant of [5], to reduce memory
   consumption.

2. **Clustering.** K-means determines the IVF centroids. By default, the number of lists is approximately the
   square root of the number of rows (`n_lists`). Up to ten Lloyd iterations [6] are performed on the first 100,000
   sampled vectors, subject to the available build memory. The remaining sample is processed using mini-batch
   k-means [7]. To avoid unnecessary distance calculations, the implementation uses triangle-inequality-based
   pruning: a vector only needs to be compared with centroids that have moved sufficiently to potentially become
   its nearest centroid [8, 9]. Cosine indexes use spherical k-means, which rescales the centroids to unit length
   after every update [10].

   Inner-product indexes use L2-based clustering instead. Directly clustering by inner product can cause centroids
   with large norms to attract disproportionate numbers of vectors, resulting in poorly balanced partitions.
   L2-based clustering avoids this problem. It is a simpler variant of the approach in [11], which first reduces
   inner-product search to cosine search and then clusters.

3. **Grouping and assignment.** For indexes with at least 1,000 lists, the centroids are themselves clustered into
   [groups](#the-centroid-directory-and-its-groups) to construct the hierarchical directory. Each data vector is
   then assigned to its nearest list centroid, identified by searching within its 16 nearest groups. This avoids
   comparing the vector against every centroid, at the cost of occasionally missing its globally nearest centroid.
   For example, with 10,000 lists, approximately 1.5% of assignments may not use the globally nearest centroid.

4. **RaBitQ encoding.** Each vector is represented relative to its assigned centroid; a cosine index first scales
   the vector to unit length. The residual (the difference between the vector and its centroid) is padded with
   zeros to a dimension divisible by 64, with a minimum of 256 dimensions. It is then transformed using a
   deterministic random rotation.

   The rotation consists of four rounds of random sign changes, 64-point Walsh-Hadamard transforms and permutations
   [14–17]. The transformation spreads information across dimensions, making a compact binary representation more
   effective. After rotation, the sign of each component determines one bit of the RaBitQ code. The resulting
   representation requires approximately one bit per dimension, rather than storing a full floating-point value for
   every dimension. Each code is a corner of a small hypercube centered on its list's centroid, hence the name.

   The random transformation is not stored explicitly. Instead, it is regenerated from the index's random seed
   using SplitMix64 [18]. This ensures that the same transformation can be reproduced during searches.

5. **Writing the index.** Encoded records are sorted by their assigned list and stored in blocks of 16, 32 or 64
   rows. This layout allows the implementation to evaluate multiple codes together using SIMD instructions,
   improving memory access patterns and computational throughput [19].

6. **Calibration.** Finally, the index is tested using up to 200 sample queries, taken either from the table itself
   or from user-supplied `calibration_queries`. The calibration process measures recall@10 for different
   combinations of lists to probe and candidates to rescore. It selects the least expensive combination that
   achieves the requested `target_recall` (0.95 by default), with an additional safety margin. These measurements
   provide the default search parameters stored in the index.

For tables below `small_n_threshold` (1,000 rows by default), construction produces a flat index consisting of a
single list. Searches read the entire list and rescore every row using its original vector, so their results are
exact. If the table subsequently grows beyond the threshold, `VACUUM` can split the list into smaller partitions.
The resulting index then uses approximate search, with uncalibrated defaults until it is rebuilt.

### Search

A search uses the centroid directory to select promising lists, evaluates their compressed records, and retrieves
the most promising original vectors for exact reranking.

1. **Selecting lists.** The query vector is compared with group centers and then with the centroids of the selected
   groups. The lists with the nearest centroids are chosen for probing (for inner product, those whose centroids
   have the largest inner product with the query). For indexes with more than 64 groups, the search normally
   examines the centroids in the 64 nearest groups, unless those groups contain too few lists. Certain searches
   compare against all centroids to avoid missing relevant partitions: those with a less selective
   [filter](#filtered-search), those that go on past the first batch, and all under `relaxed_order` or
   `strict_order` (`cubelet.iterative_scan`). Searches that rescore every matching row read all lists, and compare
   no centroids.

2. **Estimating distances.** The query is transformed using the same random rotation as the indexed vectors. Unlike
   the indexed vectors, however, the query is quantized to 4 bits per dimension using randomized rounding.

   The implementation then evaluates the query against the stored binary codes using lookup tables and SIMD
   operations. Records are processed in blocks, allowing many approximate distances to be calculated together. This
   is the core RaBitQ operation.

   RaBitQ is designed to provide an unbiased distance estimator with a theoretical probabilistic error bound [2].
   The estimator uses the binary code together with correction terms that account for information lost during
   quantization. This is an important distinction from conventional binary quantization: the code is not simply
   treated as an approximate copy of the original vector. Instead, the distance estimator explicitly compensates
   for quantization error and provides information about the reliability of its estimate.

3. **Exact reranking.** Candidates are ordered by their estimated distances, and the original vectors are fetched
   from the PostgreSQL table. Their actual distances to the query are then computed using the selected metric. The
   final ranking is based on these exact distances, not on the compressed estimates.

   The error bound also allows the search to avoid rescoring candidates that are very unlikely to enter the top
   results. By default, the first batch can stop early once it has rescored at least 100 rows that still exist and
   the error bound, doubled for safety, indicates that the remaining candidates are unlikely to affect the result.

The distinction between candidate selection and final ranking is important: quantization can cause the index to
overlook a true nearest neighbor, but an approximate distance is never used as the final ranking distance. Search
accuracy therefore depends on how effectively the selected lists and candidates cover the true nearest neighbors.

If more results are required, the scan continues in additional batches. By default, ordering is guaranteed within
each batch, rather than globally across all batches. Such a scan stops after rescoring 20,000 rows
(`cubelet.max_scan_tuples`), even if the requested `LIMIT` has not been satisfied. The limit never cuts the first
batch short, and it does not apply to searches that rescore every matching row: those of a flat index and those
with a [highly selective filter](#filtered-search).

### Filtered search

An index can optionally include one integer or text filter column, such as a tenant identifier. Unlike
post-filtering, where a conventional vector search retrieves its nearest neighbors before discarding rows that do
not match a condition, `cubelet` applies an equality condition on this column while reading the compressed records.
Any other `WHERE` condition is applied after the index returns its rows.

The filter statistics help estimate how many rows match a given value and determine the appropriate search
strategy:

- **Highly selective filters:** If the estimated matching fraction is at or below `cubelet.mode_l_threshold` (1% by
  default), the search scans the lists to identify all matching rows and rescores every one. Because every matching
  row is evaluated using its original vector, the result is exact.
- **Less selective filters:** The search follows the approximate-search strategy, but considers more lists (up to
  half of the index) and rescores only matching candidates, by default up to 1,000 per batch. If the query needs
  more rows, the scan continues with further batches, as described above.

This approach allows filtered vector search to remain efficient even when a query operates on a relatively small
subset of a larger dataset.

### Changes over time

`cubelet` supports incremental maintenance: insertions and deletions do not require a rebuild.

- **Insertions.** A new vector is assigned to its nearest centroid using the grouped directory, encoded with the
  index's existing RaBitQ transformation and appended to the corresponding list. Insertions do not move centroids.

- **VACUUM and list splitting.** `VACUUM` removes dead index entries and splits lists that exceed approximately 1.5
  times their expected size. Splitting uses two-means clustering with k-means++ initialization [20] and replaces
  the list's centroid with two new ones. This follows the partition-splitting approach of SPFresh [21], but does
  not reassign vectors in neighboring lists. The new lists retain their original group, so repeated splits can
  gradually make the directory unbalanced. The default number of lists to probe grows with the square root of the
  number of lists.

- **Reclaiming space.** Insertions only append, so the pages that `VACUUM` empties in the middle of a list are not
  filled again. Once a list occupies more than twice the pages its entries need, `VACUUM` copies it onto full
  pages and switches the list over, as a split does; a later `VACUUM` frees the old pages for reuse. The entries
  and the centroid are unchanged.

- **Directory reorganization.** Once groups become sufficiently crowded (approximately twice the expected
  occupancy), or an index with only one group reaches 1,000 lists, `VACUUM` rebuilds the
  [grouping](#the-centroid-directory-and-its-groups) of list centroids. A new directory is written alongside the
  existing one and replaces it in a single switch. Since the vectors themselves do not move, searches and
  insertions can continue while the directory is reorganized.

- **Recalibration.** As new data accumulates, the distribution of indexed vectors may diverge from the distribution
  used during construction. This can reduce recall at the original search settings. `cubelet.recalibrate()`
  measures how many lists must be probed to achieve the target recall again, without rebuilding the index. The
  number of candidates to rescore stays as the build set it. An index built flat has to be rebuilt instead.

- **Rebuilding.** Only a rebuild (`REINDEX`, or a `REPACK`, `VACUUM FULL` or `CLUSTER` of the table) reclusters the
  complete dataset and assigns all vectors to new centroids. The function `cubelet.index_overread()` estimates how
  much additional search work the current index performs compared with a freshly clustered index, using a sample of
  the table [22].

An optional background worker can automate recalibration and rebuilding when `pg_cubelet` is loaded through
`shared_preload_libraries` and indexes are scheduled with `cubelet.schedule_maintenance()`. The worker also
schedules a flat index by itself once insertions have grown it to twice `small_n_threshold` (2,000 rows by default)
and the table's statistics confirm that it has outgrown the threshold.

The worker rebuilds flat indexes that have outgrown their intended size, and can rebuild larger indexes once they
pass configured size thresholds (`cubelet.auto_rebuild_at`, 100,000 and 1,000,000 rows by default) and have at
least doubled since their previous build. It does not rebuild an index whose table holds more vectors than twice
the largest of these sizes, going by the table's statistics, but warns that a rebuild is due. An index that was not
built flat it also recalibrates once a fifth of its rows are new, and it warns when the accumulated extra cost of
searching an increasingly inefficient index has reached the cost of rebuilding it (by default; `debt_threshold`
sets how many rebuilds' worth). This last decision follows a rent-or-buy principle: continue using the existing
index while its additional search overhead remains cheaper than paying for a rebuild [23].

The [operator runbook](docs/runbook.md#index-maintenance) describes the maintenance procedures and monitoring in
more detail.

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

- **[SQL reference](docs/reference.md).** Describes every function, setting and error message.
- **[Operator runbook](docs/runbook.md).** Covers monitoring, upgrades and maintenance. A good starting point is
  `SELECT * FROM cubelet.doctor()`, which checks the installation.
- **[Changelog](CHANGELOG.md).** Lists the changes in each release.

## Support

Questions, bug reports and feature requests are welcome as
[GitHub issues](https://github.com/jtorhoff/pg_cubelet/issues). To report a security issue, follow
[SECURITY.md](SECURITY.md) instead.

## Contributing

Contributions start with an issue. [CONTRIBUTING.md](CONTRIBUTING.md) explains how proposals and pull requests are
handled.

## Origin

`pg_cubelet` is a fork of [pg_pinecone](https://github.com/pinecone-io/pg_pinecone) by Pinecone Systems, Inc. It
keeps only the native index engine and drops the rest, including the parts that call Pinecone's service. Its on-disk
format, schema and settings are its own, so a pg_pinecone installation cannot be upgraded to it. It is not affiliated
with or endorsed by Pinecone.

## License

`pg_cubelet` is available under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

<!-- Links -->
[pgvector]: https://github.com/pgvector/pgvector
