# Reference

Full detail for everything the [README](../README.md) and [runbook](runbook.md) summarize:
every GUC and function, the error-message table, and known limits.

## Configuration

| GUC | Default | |
|---|---|---|
| `cubelet.maintenance_max_attempts` | `10` | Consecutive failed attempts a scheduled maintenance `REINDEX` tolerates before its schedule parks, those cut off by the end of the worker or the server included (`cubelet.maintenance_status()` shows `queue_parked`; `cubelet.schedule_maintenance(idx)` clears it). Superuser only. |
| `cubelet.worker_enabled` | `on` | Whether the launcher spawns per-database background workers, which run maintenance. `SIGHUP` — `ALTER SYSTEM SET` + reload, not a plain `SET`. |
| `cubelet.worker_naptime_ms` | `2000` | Milliseconds the launcher and every per-database worker sleep between rounds. The insert that warns of a flat index grown out of its `small_n_threshold` does not wait for it, once per nap in a database ([runbook](runbook.md#index-maintenance)). `SIGHUP`. |
| `cubelet.databases` | *(empty = scan `pg_database`)* | CSV list of databases the launcher spawns workers for. `SIGHUP`. |
| `cubelet.am_enabled` | `on` | Planner kill switch for `pg_cubelet`-AM indexes — `off` reports `disable_cost`, so the planner always falls back to a seqscan. |
| `cubelet.auto_maintain` | `on` | Whether the background worker looks after the scheduled indexes: rebuilds them as they grow (`cubelet.auto_rebuild_at`), recalibrates them, and warns of one whose search debt has reached `cubelet.schedule_maintenance`'s threshold. It also schedules a flat index that inserts grew to twice its `small_n_threshold`, once its table's statistics show `small_n_threshold` vectors — see [the runbook's maintenance section](runbook.md#index-maintenance). Superuser only, as the worker serves every role's indexes. |
| `cubelet.auto_rebuild_at` | `100000, 1000000` | The sizes, in rows, at which that worker `REINDEX`es a scheduled index: once it has grown past one of them, and to at least twice its rows at its last build. A flat index that outgrew its `small_n_threshold` need not have passed a size. The worker rebuilds no index of a table with more than twice the largest size in vectors (by the table's statistics, zero vectors of a cosine index included, as a rebuild reads them all; without statistics of the column by the index's own count, if that is less): of one that would be due it [warns](runbook.md#index-maintenance). Empty: it rebuilds nothing; it warns of an outgrown flat index and of one whose searches make a rebuild pay, but not of size alone. A value that is not a list of row counts above 0 is refused (22023). Superuser only. |
| `cubelet.maintain_concurrently` | `on` | Whether that worker `REINDEX` is `CONCURRENTLY`, letting writes go on. `off`: a plain `REINDEX`, faster and with half the extra disk, that blocks writes to the table for the rebuild. Superuser only (`ALTER SYSTEM` or `ALTER DATABASE .. SET`). |
| `cubelet.build_parallelism` | `-1` (auto: half the cores) | Worker-thread count for a native-engine `ambuild`'s k-means training/assignment, and for that of a test of the overread (`cubelet.index_overread`, the worker's). `0` forces fully serial (for determinism cross-checks); every value produces byte-identical index pages for the same `(seed, data, cubelet.build_work_mem)` on one machine (the distance kernels differ by instruction set in the last bits, so a near-tie can fall the other way on another CPU). |
| `cubelet.build_work_mem` | `256MB` | Most memory a native-engine build holds (`CREATE INDEX`, `REINDEX`, the worker's `REINDEX`), in place of `maintenance_work_mem`, which does not change a build: see [Build memory](#native-engine-probe-count-pool-and-storage-plain). It also sizes the sample of a test of the overread (`cubelet.index_overread`, the worker's); an index whose least sample takes over four times the setting is not tested. At least `64MB`, with no maximum of its own (an integer setting takes up to 2 TB, as `maintenance_work_mem` does): `SET` refuses a smaller value, and one given before the library is loaded (in `postgresql.conf`, or anywhere without `shared_preload_libraries`) is dropped with a WARNING when it loads, leaving `256MB`. Past the setting the build sorts on temporary files, and k-means trains on its sample in smaller batches: the least to set for a full batch is [listed by dimension](#native-engine-probe-count-pool-and-storage-plain). No session's `SET` reaches the worker: `ALTER SYSTEM` or `ALTER DATABASE .. SET` it there. |
| `cubelet.rescore_multiplier` | `0` (no override) | Overrides every native-engine index's rescore pool (this times 100 rows) for scans in this session. The pool is the most rows a scan rescores: `iterative_scan = off` rescores all of it, the first batch of `auto` fewer when the estimator's bound shows the rest cannot matter ([early stop](#native-engine-blocked-scan-and-error-bound-early-stop)). Without it a scan uses the index's `rescore_multiplier` reloption if one was set, else the pool its build calibrated, else 1,000 rows (a scan with a pushed key: 1,000 rows unless the reloption pins one). See [Calibrated defaults](#native-engine-calibrated-defaults). |
| `cubelet.scan_prune` | `on` | Whether the first batch of an `auto` scan stops rescoring early (see the [early stop](#native-engine-blocked-scan-and-error-bound-early-stop)); `off` rescores its whole pool. An explicit `iterative_scan = off`, `relaxed_order`, `strict_order` and what `auto` goes on with never stop early. |
| `cubelet.scan_fraction` | `0.0` (no override) | Overrides every native-engine index's IVF probe fraction (`nprobe / n_lists`) for scans in this session. Without it an unfiltered scan probes the index's own `nprobe`, calibrated at build ([defaults](#native-engine-calibrated-defaults)); filtered (mode-H) scans auto-ramp to `min(0.5, 16 / sqrt(n_lists))`, since in-loop filtering makes extra probed lists nearly free. That ramp is already `0.5` up to about 1,000 lists (1M rows), so for a scan with a pushed key `0.5` there changes nothing and only a higher value (up to `1.0`) probes more lists. Past that the ramp falls (0.285 at 3,163 lists, 10M rows), and a key that matches about 1 % of the rows, just above `cubelet.mode_l_threshold`, can read below 0.95 recall. pg_pinecone, which has the same ramp, measured a 1.04 % correlated key on wiki_dpr (10M x 768d; not measured again on pg_cubelet): recall@10 0.943 in 60 ms at the ramp, 0.968 in 71 ms with `cubelet.scan_fraction = 0.35`, and 1.0 in about 380 ms with `cubelet.mode_l_threshold = 0.02`, which sends such a key to mode L. Set a fraction above the ramp's own, `16 / sqrt(n_lists)` (0.35 is, past about 2,100 lists), and with `SET LOCAL`, as it applies to unfiltered scans too. The threshold also changes the scan's cost estimate, so the planner may take a sequential scan instead (exact as well): check with `EXPLAIN`. `relaxed_order`, `strict_order` and what `auto` goes on with probe `ceil(4 x sqrt(n_lists))` lists a batch without a pushed key, and the ramp's with one. |
| `cubelet.mode_l_threshold` | `0.01` | Estimated filter selectivity at or below which a filtered native-engine scan uses mode L (filter-first exact scan, recall 1.0) instead of mode H (IVF probe + in-loop filtering). A flat index always uses mode L. |
| `cubelet.force_scan_mode` | `auto` | Forces every filtered native-engine scan's mode: `auto`, `l`, or `h`. A flat index always uses `l`. |
| `cubelet.iterative_scan` | `auto` | `auto`, `off`, `relaxed_order` or `strict_order`: whether a `pg_cubelet`-AM index scan keeps fetching past its first batch while the executor still wants rows (a `WHERE` the index cannot push, or a `LIMIT` above the first batch). `auto`: the scan returns `off`'s first batch with the early stop and goes on as `relaxed_order` only if the executor asks for more. `off` stops after the first batch: the whole rescored pool. Prefer `relaxed_order` and re-sort its few rows in a CTE for an exact order; `strict_order` drops rows to keep the order, so it may return fewer rows and can rescore up to `cubelet.max_scan_tuples` rows for a handful. See [Iterative scan](#iterative-scan). |
| `cubelet.max_scan_tuples` | `20000` (min `1`) | Exact-rescored rows an iterative scan may fetch before it ends quietly (the first batch is never cut, a later slice is cut to what the cap leaves; the scan reads more lists only after rescoring the ones already probed, so from about 85,000 rows the default ends it first, see [Iterative scan](#iterative-scan)). |

`cubelet.worker_enabled`/`worker_naptime_ms`/`databases` only take effect with
`shared_preload_libraries = 'pg_cubelet'` — see the [README's quickstart](../README.md#quickstart).

### Index options

`CREATE INDEX ... USING cubelet (...) WITH (...)`, or `ALTER INDEX ... SET (...)`, which takes effect at the next build unless the row says otherwise. A value out of range is refused with SQLSTATE 22023.

| Option | Default | Range | |
|---|---|---|---|
| `n_lists` | `0` | 0 to 1,000,000 | The lists the build clusters the rows into. `0`: the square root of the row count, rounded up. |
| `small_n_threshold` | `1000` | 0 to 100,000,000 | Below this many rows the build makes one list, a flat index that every search scans exactly. Also read later by the worker and `VACUUM`, once inserts have outgrown it; the insert that warns of that goes by the build's value ([runbook](runbook.md#index-maintenance)). |
| `target_recall` | `0.95` | 0.5 to 0.999 | The recall@10 the build [calibrates](#native-engine-calibrated-defaults) the probe count and the pool for. Also read by `cubelet.recalibrate`. |
| `rescore_multiplier` | `0` | 0 to 1,000 | Pins the rescore pool at this times 100 rows; the build then calibrates the probe count alone. `0`: calibrated. |
| `calibration_queries` | *(none)* | `schema.table` or `schema.table(column)` | A table of real queries to [calibrate on](#native-engine-calibrated-defaults) in place of the table's rows. Also read by `cubelet.recalibrate` and the overread tests. |
| `seed` | `0` | 0 to 2,147,483,647 | The seed of the code's rotation and of k-means: the same seed, rows and `cubelet.build_work_mem` build the same pages. `0`: derived at build time. |

### Native engine: RaBitQ codes

A native index stores each vector as a RaBitQ code (Gao and Long, SIGMOD 2024; implemented clean-room from the paper): one bit per dimension of the column padded up to a multiple of 64 and to at least 256 (`D`: 768 bits, 96 bytes, at 768 dimensions; 256 bits, 32 bytes, at 24 or 128), taken from the vector's offset to the centroid of its list after a seeded random rotation. A record is the code, three floats (`rnorm`, `dot`, `rc`: 12 bytes), the code's popcount (`pb`, 2 bytes) and the heap TID: 116 bytes at 768 dimensions, 125 with a filter column; 52 and 61 bytes up to 256 dimensions. The pages are on-disk format 3, page layout 5 (see [Index format version](#index-format-version)).

A `halfvec` column (pgvector 0.7.0 on) takes `halfvec_cosine_ops`, `halfvec_l2_ops` or `halfvec_ip_ops`. Every FP16 (an IEEE 754 binary16, a `halfvec` component) is an `f32` exactly, so the index of a `halfvec` column is the index of a `vector` column holding the same values: same codes, same calibration, same answers. A build counts a `halfvec` table's pages twice when it decides whether to hold the rows ([build memory](#native-engine-probe-count-pool-and-storage-plain)). The rescore computes the exact distance in `f32` from those FP16s, as for `vector`; pgvector's own `halfvec` and `vector` operators can differ from it, and from each other, in the last bits, so a near-tie can rank the other way.

A scan rotates the query once, quantises it to 4 bits per coordinate once per probed list, and scores the records of a list a block at a time with table lookups over their codes (AVX-512, AVX2 or NEON, else scalar, chosen when the backend first scans; [blocked scan](#native-engine-blocked-scan-and-error-bound-early-stop)). The estimate is unbiased and comes with an error bound: the scan keeps the best `pool` records by estimated distance ([calibrated](#native-engine-calibrated-defaults) per index) and rescores them exactly (in the first batch of `auto`, best estimate first, stopping once the bound shows the rest cannot enter the top rows).

- **L2** estimates the squared distance from the list's centroid. For **inner product and cosine** each probed list uses whichever of `q - c` and `q` has the smaller norm, because the estimate's error scales with that norm. A cosine index encodes `x / |x|` and scores `q / |q|`.
- `seed` seeds the rotation as well as k-means; the same `(seed, data, cubelet.build_work_mem)` build the same pages at any `cubelet.build_parallelism`.
- A vector with a NaN or infinite component (pgvector stores none) is refused at build and at insert with an error (the build names the heap tuple). A finite one whose square overflows single precision (components near 1e20) is stored: its estimate is NaN, which ranks it last in the pool.
- **Zero vectors.** A cosine index leaves out a row whose vector is all zeros (or so small that its squares vanish in single precision), as pgvector's indexes do and as every index does a `NULL`: it has no cosine distance (`<=>` is `NaN`). A sort of the whole table puts such rows last, an index scan does not return them. L2 and inner-product indexes hold them. Where nearly all rows have one, the index is built flat or not calibrated, and says so.
- **Minimum code width.** A column of fewer than 256 dimensions is zero-padded to 256 and gets a 256-bit code: 150 records to a list page. The estimator's error shrinks with the square root of the code width whatever the data's dimension, and the rotation spreads the padding over all 256 bits, so a short column ranks like a 256-d one. On a 64-bit code a pool of 300 over every list read recall@10 0.919 on a synthetic 64-d mixture (20,000 rows, 50 weakly separated blobs) and 0.870 on 24-d uniform data behind a 1-in-333 residual `WHERE`; with 256 bits it reads 1.000 and 0.925.
- **Inner-product lists are partitioned by L2.** Inner product isn't a distance, so assigning rows by it lets the largest-norm centroid take most of the table on data with a common offset. An inner-product index clusters and assigns rows by L2 and ranks lists by inner product at query time.

### Native engine: blocked scan and error-bound early stop

**Blocks.** A list page stores its codes in blocks of 64, 32 or 16 records, byte-interleaved: one vector load reads the same byte of every record of a block. A 64-record block of 768-d codes is 6 KB, so a page holds one block, and a block of 1,024-d codes would not fit a page at all. The block is therefore the widest of 64, 32 and 16 records that fits the most records on a page. Block width, records a page, and records a page before blocks: 64 / 64 / 71 at 768 dimensions, 32 / 32 / 38 at 1,536, 16 / 48 / 55 at 1,024, 16 / 16 / 29 at 2,048, 32 / 150 / 163 at 256 and below. The last block of a page is zero-padded (`n_in_page` counts live records) and the code area starts on a cache line of the page buffer. VACUUM compacts a page and rebuilds its blocks, an insert rewrites the page.

**Scan.** For each probed list the 4-bit query is expanded into one 16-entry table per four coordinates; the kernel then adds one table entry per nibble of a record's code, 16 to 64 records at a time. The sum is the integer the four AND+popcount passes gave, so estimates, keys and bounds are bit-identical to the one-record-at-a-time path, which only tests use now: the build's calibration scores blocks as a scan does. On one core it takes 2.0 (AVX-512), 2.7 (AVX2) and 2.4 (NEON) ns a record at 768 dimensions against 14.4, 20.5 and 7.4 ns (Ice Lake and M4 Max, `bench/vector/kernels`). The scan keeps the `pool` best candidates by estimate in a bounded buffer: once it is full, a block none of whose estimates beats its worst costs no candidate work. A pushed key (mode H) is tested per block from the stored filter values, and a block without a qualifying record is not scored.

**Early stop** (the first batch of `auto` only). The rescore walks the candidates best estimate first, 32 at a time, and keeps `tau`, the `k`-th best exact distance found so far. A candidate is fetched only if its bound is below `tau`; the walk ends when none of the rest is. The bound is the estimate moved by twice the estimator's own 1.9-sigma error (3.8 sigma): a candidate that belongs in the top rows is lost only if its estimate is off by more than that, about 7 in 100,000 under the estimator's error model. At the estimator's own bound, up to 16 % of the queries (1.9 % of all runs) on five synthetic sets (20,000 rows, pools of 100, 200 and 300) lost a neighbour of the unpruned pool's top 10; at 1.5 times it 3 of 9,000 runs did, at twice it none. `k` is a tenth of the pool, at least 10, so `rescore_multiplier = 10` still serves a `LIMIT 100`; the pool stays the cap. The walk goes on until at least `min(pool, 100)` rows are found (a candidate whose heap row is gone does not count), so a `LIMIT` up to 100 is filled as before. What is certified is the pool's top `k`: the ranks after it are the best of the rows the walk fetched, in exact order, not the pool's top (20,000 x 256-d inner product, 60 queries, `LIMIT 100`: other rows than the pool's top 100 on 59 queries at a pool of 200, 57 at 300 and 24 at 500).

The first batch of an `auto` scan returns the rows it rescored, sorted by exact distance. That is fewer than the pool when the bound allows, so a `LIMIT` above it, or a residual `WHERE` that discards some of the rows, leaves the executor asking for more, and `auto` goes on ([Iterative scan](#iterative-scan)). An explicit `iterative_scan = off` has nothing after its one batch, and the index cannot see a residual `WHERE`: it rescores the whole pool and returns every row of it (`SET cubelet.scan_prune = off` does the same for `auto`'s first batch). How much the walk saves depends on the data and grows with the pool: on four synthetic sets (20,000 rows, `LIMIT 10`) a pool of 300 rescored on average 100, 100, 99.7 and 48 % of its rows, a pool of 1,000 rescored 77, 71, 61 and 32 % (768-d cosine mixture, 200-d unnormalised cosine, 128-d unnormalised L2, 256-d inner product with a large offset). The calibrated pool of those sets is the 100-row floor, which is never pruned: the scan phase is where such an index gains. The pool is the cap in every case.

An explicit `off`, `relaxed_order` or `strict_order` scan never stops early, and neither does what `auto` goes on with: a batch that left candidates out would hand them over in a later batch, after rows that are farther (and `strict_order` would drop them), so every batch is rescored whole, as before. Only the first batch of `auto` stops early: it is `off`'s batch with the early stop, and the continuation takes up the rest. `strict_order` and the `max_scan_tuples` cap work on the rows rescored, as before.

`cubelet.last_scan_stats()` reports the scan phase of the last scan in the session: `scanned` (records scored: live, and passing a pushed key), `admitted` (those that entered the candidate buffer), `blocks_skipped` (blocks that gave it none), next to `rescored` (heap fetches). The three are zero for a mode-L scan and a flat index's.

### Native engine: read-ahead

A scan has its candidates before it fetches the first row. It asks the operating system for their table pages up to `effective_io_concurrency` rows ahead (the tablespace's, if set; Postgres's default is 16), so the reads overlap. `0` turns it off. The [early stop](#native-engine-blocked-scan-and-error-bound-early-stop) may leave out rows already asked for, at most that many each time its bound tightens. Measured on 10M rows of `halfvec(768)` (3,163 lists, 100 rows rescored, Postgres 19 in Docker on an M1, the caches emptied first): the median query took 10 ms against 20 to 21; 64 instead of 16 gained little. With every page in shared buffers it was no slower (1.3 to 1.4 ms).

It covers neither the index's own pages nor the TOAST table: on 300,000 rows of `vector(768)` stored out of line it made no measurable difference, so such a column gains only with [`STORAGE PLAIN`](#native-engine-probe-count-pool-and-storage-plain). It relies on `posix_fadvise`, which Linux has and macOS has not, and does nothing under `debug_io_direct`.

### Native engine: calibrated defaults

A clustered native index picks its default probe count and rescore pool when it is built, instead of carrying constants. `CREATE INDEX` and `REINDEX` search a fixed grid for the cheapest `(nprobe, pool)` whose recall@10 reaches `target_recall` (plus a safety offset, below), keep the pair and what it measured in the index, and say what they chose:

```
NOTICE:  pg_cubelet: calibrated for recall@10 0.95: probing 9 of 142 lists and rescoring 100 rows reached 0.970 on 200 sample queries (0.04 s)
```

All of it runs on the build's data: the truth during the build's scan, the search on the pages it wrote:

1. **Sample.** `min(200, 2 % of the rows)` rows of the table, seeded by the index's `seed`, at least 50 and fewer than 200 above a million rows (the exact pass below never costs more than 200 queries over a million rows), stand in for queries. A row is left out of its own search (leave one out): it is neither its own neighbour nor a candidate. With [`calibration_queries`](#native-engine-calibrated-defaults) the sample is instead up to 200 of your own queries, none left out.
2. **Truth.** The exact top 10 of every sample query over the table's live rows, by the distance the rescore uses (rows tied with the tenth count as neighbours), computed as the build's scan reads the rows, split across `cubelet.build_parallelism` workers. A dead row (updated or deleted but not yet vacuumed, which a build still indexes) is no sample query and no true neighbour, but it is a candidate, as a scan reads it. A clustered table of at least 500 rows with fewer than 500 live ones, or whose sample rows were mostly gone by the time a concurrent build read them (fewer than 50 left), or a cosine index's whose rows nearly all have a zero vector, is not calibrated: the build says so in a NOTICE naming the `VACUUM` and `REINDEX` (a WARNING in the `auto_maintain` worker, so the server log shows it at the default `log_min_messages`), and `calib_fallback` is `too_few_live`.
3. **Search.** Probe counts 8, 12, 16, 25, 37, 50, 75, 100, 150 and 200, then 300, 400, 600, 800, 1,200 and so on up to `n_lists`, and pools of 100, 200, 300, 500, 1,000 and 2,000 rows (the smallest is the `LIMIT` a scan's pool is sized for: a smaller one would underfill `LIMIT 100`). A pair costs `nprobe x rows per list + 100 x pool`: the codes scanned plus 100 per rescored row (a heap fetch and an exact distance cost 55 to 170 codes' worth on the box, `STORAGE PLAIN` to TOAST). Pairs are tried in increasing cost and the first one whose sample recall, less two standard errors, reaches `target_recall + 0.01` wins (the two standard errors: a fresh query set from the same distribution then misses the target about one time in forty; the 0.01 offset: the sample reads above queries from outside the table, see below). The offset is one constant for every data set and stops halfway to 1.0, so `target_recall = 0.99` asks for 0.995. If no pair reaches it, the cheapest that reaches `target_recall` itself wins. Each probe count is scanned once, with the scan's own estimator over the build's codes, and serves every pool: the rescore is exact, so recall at pool `P` is the share of the true neighbours among the `P` best estimates. A probe count that cannot cost less than the pair already held is not scanned.
4. **Refine.** The winner's probe count is bisected back toward the grid value below it (at most four more scans of the sample, each held to the same margin), so the default can sit between grid values: 14 lists rather than 16.

- **`target_recall`**: reloption, default `0.95`, `0.5` to `0.999` (a value outside is refused with SQLSTATE 22023). It applies at the next `CREATE INDEX`, `REINDEX` or [`cubelet.recalibrate`](#recalibrating-without-a-rebuild); `ALTER INDEX .. SET` alone changes nothing.
- **`calibration_queries`**: reloption, text, default empty: `'schema.table'` or `'schema.table(column)'`, a table, view or materialized view of real queries to calibrate on instead of rows of the indexed table (below); a foreign table is refused (a foreign server that does not answer would stall the build), and a view over the indexed table passes the check but calibrates on its own rows (do not). The schema is required (a build runs with a restricted `search_path`, which the functions a view calls see too); the column defaults to the one `vector` column of the indexed dimension, else to the one domain over such a type (name it when several match or the column is a bare `vector`); identifiers fold to lower case unless double-quoted. `cubelet.index_overread` and the maintenance worker's tests read it at once (the worker, in its tests and its rebuilds, only from a table or a populated materialized view of at most 800 MB, without row security, partitions or child tables, see [the runbook](runbook.md#index-maintenance)). Like `target_recall` it changes a scan's defaults only at the next `CREATE INDEX`, `REINDEX` or recalibration (`cubelet.recalibrate`, the maintenance worker's) (`ALTER INDEX .. SET (calibration_queries = '..')` alone changes none; `RESET` drops it). It is ignored by a flat index and a table below 500 rows, which are not calibrated (a NOTICE says so).
- **`cubelet.index_calibration(index)`**: one row: `nprobe` and `pool`, what an unfiltered scan uses by default (`nprobe` is `calib_nprobe` scaled by `sqrt(n_lists / built lists)` once VACUUM has split lists); `calib_nprobe`, `calib_pool`, `calib_recall` (the sample's mean recall@10 at that pair; a table row is left out of its own search), `calib_samples`, `calib_reached` and `target_recall`, what the build or the last recalibration measured; `queries_source`, what the sample was made of (`rows` of the table, `table` for a `calibration_queries` sample, `fallback` when that table could not be read then and rows were used; `NULL` when nothing was measured), `queries_count`, the queries drawn from the table (`calib_samples` when `queries_source` is `table`, else 0), and `calib_fallback`: `too_few_live` when a clustered build of 500 rows or more found fewer than 500 live (or fewer than 50 sample rows still live and, in a cosine index, with a vector that is not zero) and did not calibrate (the fallback defaults apply until a `VACUUM` and `REINDEX`, or, where most vectors are zero, until those rows have others and a `REINDEX`), else `NULL`. Needs `SELECT` on the table; works on any `pg_cubelet` index.

```sql
SELECT * FROM cubelet.index_calibration('items_idx');
--  nprobe | pool | calib_nprobe | calib_pool | calib_recall | calib_samples | target_recall | calib_reached | queries_source | queries_count | calib_fallback
--       9 |  100 |            9 |        100 |         0.97 |           200 |          0.95 | t             | rows           |             0 |
```

- **Calibrating on real queries.** `calibration_queries` names a table (or view) of query vectors, embedded with the model of the indexed column and never the queries you evaluate recall with. A build draws up to 200 distinct queries (equal vectors count once; seeded by `seed`; a table below 200 is used whole; at least 50, the floor of the row sample), takes the exact top 10 of each over the whole indexed table with nothing left out (so the queries must not be rows of that table: naming it is refused), and runs the search, offset and refinement above unchanged. On wiki_dpr 1M x 768-d (six builds, seeds 42, 1, 2, 3, 4 and 5; fresh recall@10 on 500 held-out queries): calibrated on rows 0.913 to 0.958, two of six below 0.95 and the sample reading 0.021 above the fresh recall (median); calibrated on 200 held-out vectors 0.965 to 0.981, six of six, the sample 0.005 above (median), at 15 to 22 probed lists instead of 8 to 14.

  ```sql
  CREATE INDEX items_idx ON items USING cubelet (embedding vector_l2_ops)
      WITH (calibration_queries = 'public.real_queries');
  -- NOTICE:  pg_cubelet: calibrated for recall@10 0.95: probing 15 of 1000 lists and rescoring 100 rows reached 0.972 on 200 queries of public.real_queries (1.46 s)
  ```

  The table is read as the owner of the indexed table, whoever runs the statement (row-level security applies to that role): it needs `USAGE` on the schema and `SELECT` on the column, and a superuser's `REINDEX` and the maintenance worker check the owner's privileges first, so they never read a table the owner cannot. It is read at `CREATE INDEX`, at every rebuild of a clustered index (`REINDEX`, `VACUUM FULL`, `CLUSTER`), by a recalibration, and by the tests of its overread (`cubelet.index_overread`, the maintenance worker), under a share lock taken without waiting (a lock its indexes or TOAST need is waited for 2 s at most) and given back when the read ends. A build sorts every row of the table, so a table or view of more than 100,000 rows is refused (the planner's estimate, or a count when there is none: a table never vacuumed or analyzed, a partitioned table, a view): name a materialized view of a sample. The queries are only read, as a standby must: a view that locks the rows it reads (`FOR UPDATE`, `FOR SHARE`) is refused. A table that cannot be used at `CREATE INDEX` is an ERROR that names the problem (the table, the column, a column that is not a `vector` of the indexed dimension, two candidate columns, fewer than 50 distinct queries, a query of another dimension, a missing privilege, a table another transaction holds exclusively; [errors](#errors); `ALTER TABLE .. ALTER COLUMN .. TYPE` on the indexed column re-creates the index like `CREATE INDEX`, so an unusable table fails it too). At a rebuild the same problems are a WARNING and the build calibrates on table rows, so a dropped, renamed, emptied or unreadable table never fails a `REINDEX` or the worker; `queries_source` reads `fallback` until a rebuild finds the table again. `pg_dump` writes the option into the `CREATE INDEX`, which a restore runs before it restores GRANTs and refreshes materialized views, so a restore fails that build when the owner of the indexed table reads the queries through a GRANT or the queries are a materialized view; a parallel `pg_restore -j` can also build the index before the queries table is loaded (it does not know the dependency), which fails on too few queries. Restore without `-j` when the queries are a table (or a view over tables) the indexed table's owner owns, in `public` or a schema that role owns; otherwise create the index after the restore.
<a id="recalibrating-without-a-rebuild"></a>
- **Recalibrating without a rebuild.** `SELECT * FROM cubelet.recalibrate('items_idx')` measures the probe count again on the index as it is. Use it when recall has fallen because the table took rows of topics the build never saw, or after `ALTER INDEX .. SET (target_recall = ..)`. The maintenance worker does the same for a scheduled index once a fifth of its rows are new ([runbook](runbook.md#index-maintenance)). It draws up to 300 queries (`calibration_queries` if set, else rows of the table, each left out of its own search), takes each one's ten nearest by a search at least eight times as wide as the index's own (256 lists at least), and then runs the index's own search at the grid's probe counts, with the build's offset and margins. The lists and the pool stay as they are: only a build measures a pool. An index built flat keeps the fallback's count, which grows with its lists, until a `REINDEX`. The count is stored at once, for every session: a `ROLLBACK` undoes neither it nor what it was measured on, so run it again after rolling back a new `target_recall` or a load. Reads go on meanwhile, and so do writes. Measured on 12 indexes of 100,000 rows (SIFT and wiki_dpr), recall@10 0.94 after as many rows of new topics rose to 0.96, and 0.92 once those had replaced every row to 0.96 (a `REINDEX` gave 0.96 and 0.97). A search then probes 1.05 to 2.7 times the lists, where a `REINDEX` needs fewer. It took 1.3 to 2.2 s at 1,000,000 rows (SIFT), where the build took 12 s, and grows with the square root of the rows (M1). `index_calibration` then shows what it measured; its `calib_nprobe` is for as many lists as the build made.
- **Nothing to calibrate.** A flat index (a table below `small_n_threshold`, a reloption, 1,000 rows by default) scans every row and reports `NULL`s, until it holds `small_n_threshold` rows and `VACUUM` splits its list: then it takes the fallback defaults below, until the worker [rebuilds it](runbook.md#index-maintenance). A clustered index on a table of fewer than 500 rows is not calibrated (a sample of 50 would be a tenth of it): it keeps the fallback defaults, `ceil(4 x sqrt(n_lists))` lists and 1,000 rows, `calib_samples` is `0` and `nprobe` and `pool` show them.
- **A target out of reach.** If no pair reaches the target (offset or not), the build keeps the cheapest pair within 0.005 of the best recall it saw, `calib_reached` is `false` and the NOTICE says so. Data with no cluster structure at the index's list count, or a `rescore_multiplier` that pins the pool too low, can do this; the best pair can then be a near-exhaustive scan (300,000 uniform 768-d vectors: all 548 lists and a pool of 2,000, recall 0.928), so lower `target_recall` to trade recall for speed.
- **Overrides.** A `rescore_multiplier` reloption (default `0`: calibrate) pins the pool in rows (`x 100`); the build then calibrates the probe count for that pool. `cubelet.scan_fraction` and `cubelet.rescore_multiplier` win over the index on every scan path, per session (the planner's cost estimate leaves them out).
- **Not calibrated: the fallback.** A scan with a pushed key (mode H) rescores the fallback pool of 1,000 rows unless a pool is pinned, and an iterative scan (`relaxed_order`, `strict_order`, and `auto` once it goes on past its first batch) probes the fallback list count: see [below](#native-engine-probe-count-pool-and-storage-plain).
- **What the sample cannot know.** By default calibration uses rows of the table as its queries, so it measures queries that look like the rows, and a query set unlike the data (question embeddings against passage embeddings, a few busy tenants) can land below the target. On the box, rows of wiki_dpr passages read 0.01 to 0.04 above held-out queries (0.06 at eight of 1,000 lists); the 0.01 offset covers a part of that, not all. Calibrate on a sample of the real queries with `calibration_queries` (above), or measure recall@10 of real queries against the exact answers, sweep `cubelet.scan_fraction` and `cubelet.rescore_multiplier` with `SET`, and pin the pool with `ALTER INDEX .. SET (rescore_multiplier = N)` and a `REINDEX` (the probe count is then calibrated for it), or raise `target_recall`. The target is recall@10, and the calibrated pool is often the 100-row minimum: a `LIMIT 100` needs a bigger one (`rescore_multiplier = 10`, [below](#native-engine-probe-count-pool-and-storage-plain)). An insert itself does not recalibrate it: [`cubelet.recalibrate`](#recalibrating-without-a-rebuild) does, and scheduled maintenance for each fifth of new rows. When `cubelet.index_overread` has risen well above what it read after the build, a `REINDEX` gets the same recall from fewer lists.
- **Cost.** 200 sample queries over the table, one dot product per row each, and an exact distance for the few rows it leaves among a query's nearest (fewer queries above a million rows: `200 x rows` is capped at 2e8), plus a scan per probe count tried and up to four more to refine. On an Apple M4 Max (release build, eight workers, 768 dimensions): 0.04 s at 20,000 rows, 0.5 s at 300,000 and 1.7 s at 1,000,000, where the k-means takes 5.6 s and the assignment and encoding about 45 s of CPU (totals measured with an exact distance per row and query). A target out of reach scans every probe count and costs a little more (0.6 s at 300,000 rows of uniform vectors).
- **Minimum code width.** See [RaBitQ codes](#native-engine-rabitq-codes).

### Native engine: probe count, pool and `STORAGE PLAIN`

An unfiltered native scan ranks the index's centroids ([by groups](#ranking-by-groups) where there are more than 64), probes the `nprobe` nearest lists, keeps the best `pool` rows by estimated distance ([RaBitQ codes](#native-engine-rabitq-codes)) and rescores those exactly from the heap: all of them under `iterative_scan = off`, best estimate first and stopping as soon as the estimator's bound shows the rest cannot enter the top rows in the first batch of `auto` ([early stop](#native-engine-blocked-scan-and-error-bound-early-stop)); the pool is the most either rescores. Both numbers are the index's [calibrated defaults](#native-engine-calibrated-defaults), the probe count scaled by `sqrt(n_lists / built lists)` once VACUUM has split lists ([runbook](runbook.md)); where nothing was calibrated they are the fallback defaults (`ceil(4 x sqrt(n_lists))` lists, 127 at 1,000 lists, and 1,000 rows). A pool pinned by the `rescore_multiplier` reloption is `rescore_multiplier x 100` rows.

Which scans use them:

- **Unfiltered scans** (`cubelet.iterative_scan = off`, and the first batch of `auto`): both numbers as stored.
- **Filtered scans, mode H (a pushed key):** the pool is the fallback, 1,000 rows, unless the reloption pins one, whatever the calibration found: the key runs inside the scan loop, so the pool is cut over candidates that all passed it, and a pool tuned for unfiltered recall@10 is too small there. On the box (1M x 768d wiki_dpr) a 300-row pool took a scan with a residual `WHERE` and `iterative_scan = off` from recall 0.751 to 0.281 behind a 1 % key (3.1 rows of 10 returned), and `relaxed_order` lost 0.02 to 0.05. The lists come from the ramp in the `cubelet.scan_fraction` row above, which calibration does not touch.
- **Iterative scans** (`relaxed_order`, `strict_order`, and `auto` past its first batch) with no pushed key (with one, they take the ramp's lists and the pool above): the fallback probe count, `ceil(4 x sqrt(n_lists))` lists, and the index's pool. The residual `WHERE` runs after the pool is cut and the candidates of the first lists decide which rows come back, so fewer lists cost recall: `LIMIT 100` behind a residual that passes 10 % of the rows gave recall@100 0.632 at 48 lists and 0.529 at 25 on a synthetic 20,000-row mixture. The pool does not matter there (0.636 at 1,000 rows), because the scan keeps rescoring until the executor has its rows. The first batch of `relaxed_order` or `strict_order` is `off`'s only when both probe the same lists, so set `cubelet.scan_fraction` for an identical one (over 64 groups they can still differ, as `off` [ranks by groups](#ranking-by-groups)); the first batch of `auto` always is `off`'s.
- `cubelet.scan_fraction` and `cubelet.rescore_multiplier` win on every scan path (the planner's cost estimate leaves them out).

Calibration targets recall@10 and the pool does not follow the `LIMIT` (none reaches an index access method), so a larger `LIMIT` gets less over-fetch: a calibrated pool is often the 100-row minimum, which leaves a `LIMIT 100` no over-fetch at all (on the box a pool of 300 read recall@100 0.842 and a pool of 1,000 read 0.956). For `LIMIT 100` workloads set `rescore_multiplier = 10`.

#### Ranking by groups

A build of 1,000 lists or more keeps them in about `2 x sqrt(n_lists)` groups of close ones, with a center each. An index of more than 64 groups (over 1,024 lists) ranks the lists of the 64 groups whose centers are closest to the query first, and then the others: a scan that finds its `nprobe` lists in the first 64 groups compares no other centroid.

- **Who uses it:** scans without a pushed key, a residual `WHERE` or not, under `iterative_scan = off` and in the first batch of `auto`. Scans with a pushed key, `relaxed_order`, `strict_order` and what `auto` goes on with rank every list.
- **Recall:** calibration, the build's and `recalibrate`'s, takes the lists in the same order, so the probe count makes up for a list the groups miss. Measured on SIFT1M and 320,000 rows of wiki_dpr 768-d in 2,000 to 40,000 lists, a search reads at most 0.3% more codes for recall@10 0.95 than with every list ranked. Where half the queries ask for topics new to the index (wiki_dpr, lists of 15 to 25 rows), it read up to 3% more.
- **`VACUUM` makes the groups anew** once an index has outgrown them. A list it splits leaves both halves in its group, so groups fill up, those nearest to new topics first, and an index built with fewer than 1,000 lists has a single one. After its splits, `VACUUM` groups the lists of an index of 1,000 or more again once the group a list is in holds, on average over the lists, twice as many lists as `2 x sqrt(n_lists)` even groups would, unless new groups would hardly be better. Old groups cost no recall, only comparisons: up to that point a search compared 1.2 (SIFT1M) to 1.5 times (wiki_dpr) as many centroids as with new groups. No row moves, and searches and inserts go on meanwhile. It writes a new centroid directory: about half a second and 32 MB of WAL at 10,000 lists of 768-d (M1). Later VACUUMs free the old one's pages for reuse, and the server log names the new groups.

#### Memory of the centroid directory

A search or an insert compares centroids in memory: an index's centroid directory, each list's centroid as it is and
rotated, the latter at two bytes a dimension. That is about `6 x dimensions` bytes a list (the rotated one is padded
to a multiple of 64 dimensions, at least 256): 4.8 MB for 1,000 lists of 768 dimensions (1M rows at the automatic list
count), 47 MB for 10,000 (100M rows).

A directory of 1 MB or more is in dynamic shared memory, once for all sessions that use the index. The first
session to need it reads it from the index, and those that need it meanwhile wait for that one, up to 10 seconds
(`Extension` in `pg_stat_activity.wait_event`), then read a copy of their own. The wait is in no lock's queue, so
`lock_timeout` does not end it; a cancel and `statement_timeout` do. The directory goes with the last session that
has it, so nothing is left of a dropped index. After a list split or rewrite, new groups or a recalibration the
next session reads a new one, and copies what did not change from its old one if it still has that; a scan that is
under way, and a session that has not used the index since, keep the old one. No setting is needed, nor the
preload.

Each session has a copy of its own, as large, and two while it reads a new one, of:

- a directory under 1 MB, and a temporary table's;
- a directory there is no shared memory for. On Linux Postgres takes it from `/dev/shm`, and the shared directories of
  all databases take at most half of that and of `min_dynamic_shared_memory`, as parallel queries need it too. A
  Docker container has 64 MB there unless started with `--shm-size`, so 32 MB for directories;
- a directory past the 64 that are shared at a time, over all databases.

The answers are the same. `cubelet.doctor()` shows how many directories the sessions of the database share and their
size, and warns once one found no shared memory, no place, or the server out of shared memory segments; the warning
stays until the server restarts. The server log says why the first time (`LOG`), and `SET client_min_messages = debug1`
shows it every time.

**`STORAGE PLAIN` for the vector column.** pgvector declares `vector` `STORAGE EXTERNAL`: a 768-d vector (3,080 bytes) lives in the TOAST table, and each rescored row costs about 5 buffer accesses (heap 0.7, TOAST heap 1.05, TOAST index 3.15) and a detoast, 3.9 ms of the 11.45 ms default query on the box. With the column `STORAGE PLAIN` the vector sits in the heap tuple: fetching 200 rows took 0.62 ms against 1.1 to 1.3 ms, and the native query at pool 200 and 20 lists fell from 2.96 to 2.29 ms (box, pg_pinecone 0.9.0 library). `CREATE INDEX` and `cubelet.create_index(..)` print a NOTICE with the statement when the column is `EXTERNAL` or `EXTENDED`, the vector is wide enough to be moved out of line (over 500 dimensions) and a PLAIN row would fit a page. They never change the column.

```sql
ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN;   -- new rows
VACUUM FULL items;                                            -- existing rows; ACCESS EXCLUSIVE, rebuilds the index
CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(768) STORAGE PLAIN);   -- or from the start
```

`UPDATE items SET embedding = embedding` leaves the rows out of line (it keeps the TOAST pointer). A PLAIN row must fit one 8 KB page: a `vector(d)` is `4d + 8` bytes, so about 2,030 dimensions beside a `bigint` id and fewer beside other wide columns (the insert then fails with `row is too big`); the notice stays quiet from 1,998 dimensions, and 3,072-d vectors cannot be PLAIN. Below about 500 dimensions the vector is inline anyway.

**Known limitation: a build reads out-of-line vectors one row at a time.** Postgres reads ahead in the table for it, not in the TOAST table, so each row's vector is a fetch of its own on the build's one reading thread, whatever `cubelet.build_parallelism` is. Measured on 500,000 768-d rows (Postgres 19, M1, eight threads), with every page read from disk: reading took 8 to 10 s of the `scan` phase, 2 s for `STORAGE PLAIN`, and the whole build 24 to 28 s, not 20 to 23 s. With the tables in memory reading took 1.7 s (one run) against 0.6 to 0.8 s. The runs from disk bypassed the operating system's cache and its read-ahead, so with those the difference is probably smaller. `STORAGE PLAIN` avoids it.

**Build memory.** `CREATE INDEX` or `REINDEX` holds at most `cubelet.build_work_mem` (256 MB unless set, at least 64 MB; `maintenance_work_mem` does not change it), whatever the table's size, except that a batch of the k-means sample is at least 10 rows a list (about 140 MB for 100M rows at 768-d, however small the setting, beside the sample's draw and sort, up to three eighths of the setting; a NOTICE says by how much a least batch is over what the setting leaves it, and what to set; in the worker's build these NOTICEs are WARNINGs in the server log). It runs in phases: it counts the table's rows (from 200,000 random blocks of a larger table, scaled up; if those show too few rows for a clustered index or for a batch of the k-means sample, from 800,000, then from every block); draws the k-means sample (100,000 rows, or 250 a list where that is more, from 400 lists on: a table of 160,000 rows at the automatic list count; every row of a smaller table; at most the live rows the count read, with a NOTICE that says how many, and at most the rows whose draw, 24 bytes each, takes a quarter of the setting, 700,000 at 64 MB and 2.8M at 256 MB, with a NOTICE that names the setting that draws them all; a list count above 100,000, the most a batch trains, counts as 100,000) and calibration's sample rows by their place among the live rows, reading only those rows' vectors; trains k-means in batches of up to 100,000 rows (below); then reads the table again in batches of at most 64 MB of vectors, assigns and encodes each row and puts its record into Postgres's external sort, which sorts in memory up to what is left and in runs on temporary files past it (`temp_tablespaces` and `temp_file_limit` apply; about 126 bytes a row at 768 dimensions, plus 21 with a filter column); and writes the lists in sort order. Calibration then reads the lists it wrote. A table whose pages fit half the memory (counting a `halfvec` twice) is read once and held; if the system refuses that memory, the build reads the table a second time as a larger one does, and says so in a NOTICE (in the worker's build a WARNING in the server log). A batch of the k-means sample of 32 dimensions or more is held, whatever the memory, as an 8-bit float a component (E3M4: 3 exponent and 4 mantissa bits, with a power-of-two scale a row): about 80 MB for a full batch at 768 dimensions, against about 310 MB of `f32`s. A row is held less a center or as it is, whichever is the shorter: the center is the median, a component at a time, of 256 live rows the count keeps at random. E3M4 moves a row by about 2^-5 of that length at most (under 2^-4 where thousands of its components are tiny beside one), so neither an offset the rows share nor a few huge rows round the rest away. A sample of fewer dimensions is held as the column's own values (`f32`s, or a `halfvec`'s FP16s unless the index is cosine): there the rows of one of many lists lie close next to that rounding, and E3M4 saves less. For a cosine index the sample's rows are normalized first, at any dimension, so each weighs the same. Only the sample is changed so: the codes, calibration and the rescore read the table's exact vectors. If a full batch does not fit as it is held, the batches are smaller (the table below lists the `cubelet.build_work_mem` that fits one); the index then depends on `cubelet.build_work_mem` as well as on `seed` and the data. Postgres's own steps of a concurrent build (`validate_index`'s TID sort) keep `maintenance_work_mem`. A sort that a full disk or `temp_file_limit` stops is `53100` or `53400`, each with a hint. With `client_min_messages = debug1` the build logs each phase's wall time and, on Linux, the backend's `RssAnon` at the phase's end and its peak, whether its sort fit in memory or how much it wrote to disk, how the k-means sample is held, the rows a sample in several batches trained on and those of a batch.

**Build progress.** `pg_stat_progress_create_index` shows which phase a `CREATE INDEX` or `REINDEX` is in, the maintenance worker's rebuilds included, and how far it is:

```sql
SELECT pid, index_relid::regclass, phase, blocks_done, blocks_total, tuples_done, tuples_total
FROM pg_stat_progress_create_index;
```

| `phase` | What it does | Blocks | Tuples |
|---|---|---|---|
| `building index: counting rows` | counts the rows, or draws blocks to estimate them from; reads a table that fits half the memory into it; then reads `calibration_queries` | of the table, or of the draw: a wider draw starts them again | |
| `building index: sampling rows` | draws the k-means sample and calibration's rows | the same, unless the table is in memory | live rows counted |
| `building index: training k-means` | trains the lists' centroids | | sample rows, a batch at a time: 0 until the first batch, the longest, is through |
| `building index: assigning and encoding rows` | gives each row its list and code | of the table, unless it is in memory | rows |
| `building index: writing index pages` | sorts the codes by list, then writes them | | rows written |
| `building index: calibrating defaults` | searches the written lists for the probe count and pool | | |

An empty cell stays 0. Each phase counts from 0 again. A `tuples_total` the count estimated is off by as much as the estimate, and grows if there are more rows. An index too small for lists skips the sampling, the training and the calibration.

**K-means in batches.** The first batch of the sample, 100,000 rows or as many as fit, is trained on as a whole: 10 Lloyd iterations from a random subset of it. A sample of more rows (a table past 160,000 rows at the automatic list count, or any sample in too little memory) goes on in further batches, each one step of mini-batch k-means (Sculley 2010): its rows are assigned to their nearest centroids (from 1,000 lists on by groups, below), and each centroid moves to the mean of every row assigned to it so far. After the first, a Lloyd iteration compares a row only with the centroids that have moved far enough to have become its nearest, by a lower bound kept a row (Hamerly 2010): the same centroids to the bit, 1.3 to 1.8 times fewer comparisons at 3,163 lists (10M rows) and 2.3 to 2.8 at 10,000. The build holds one batch at a time; the sample pass puts the rows of the later ones, as they are held, into a Postgres external sort by the place they were drawn at, so each batch is any rows of the table, not a stretch of it (in memory up to an eighth of the setting, at most 64 MB, then on temporary files: at 250 rows a list and 768 dimensions about 0.5 GB for 10M rows and 1.9 GB for 100M). A cancel is taken between batches, and during the iterations of the first. Measured on 1M rows in 1,000 lists at recall@10 0.95 (`bench/vector/kernels`' `minibatch`; the rows a scan reads over those after Lloyd's on 1,000 rows a list at once): one batch of 10 rows a list, what 100,000 rows are to the 10,000 lists of 100M rows, read 44% more on SIFT1M and 39% more on wiki_dpr 768-d; further batches to 250 rows a list 12% and 8% more. Lloyd's on those 250 a list at once reads 2% more, in ten times the time and all their memory. With batches of 100 rows a list, what 1M rows leave, the further rows to 250 a list changed less than the seeds differ (7% more against 7% on SIFT1M, 3% against 6% on wiki_dpr): a table of 1M rows gains little, one past 10M does.

**Assignment by groups.** From 1,000 lists on (1M rows at the automatic list count) the build does not compare a row with every centroid. It clusters the centroids into `2 x sqrt(lists)` groups, and gives a row the nearest list of its 16 nearest groups. A row whose nearest list is in none of them goes to another near one; calibration measures the lists as written, so it counts those rows. Measured on 1M rows of MiniLM 384-d (cosine) in 10,000 lists and 200 groups, against comparing every list (`bench/vector/kernels`' `groups`, three seeds): 1.5% of the rows in another list, 1.9% more rows read at recall@10 0.95 (0.2% to 4.4%), and the assignment 7 times faster (M1, four threads). With fewer lists both are less: 1.6 times faster at 1,000 lists for up to 0.3% more rows read, 2.5 times at 2,000 for up to 1.1% (SIFT1M and wiki_dpr 768-d, three seeds each). The index keeps the groups, and an insert picks its list by them in the same way. K-means' mini-batch steps assign their rows by groups too, made anew each step: over three seeds the lists it trains so read 2.1% fewer to 1.1% more rows at recall@10 0.95 than those trained on every comparison, no more than the seeds differ (1M rows of SIFT1M in 10,000 lists, 300,000 of wiki_dpr 768-d in 4,000). The groups depend on `seed` and the centroids alone, so the pages are the same at any `cubelet.build_parallelism`.

**The least `cubelet.build_work_mem` for a full batch of the k-means sample.** A batch is 100,000 rows (every row of a smaller table, which needs less in proportion). Below the value here the batches are smaller: the sample's rows are the same, and the Lloyd iterations run on fewer of them. A sample of more than one batch takes an eighth of the setting more (at most 64 MB) for its sort, and 24 bytes a sample row; one that fits a single batch as E3M4 is one batch. The values are for 1,000 lists, a table of 1M rows at the automatic list count (`ceil(sqrt(rows))`); the last column is what each further 1,000 lists add (10M rows: 3,163 lists; 100M: 10,000). Below 1,000 lists it is 16 kB a dimension less (12 MB at 768), as no rows are assigned by groups.

| dimensions | `vector` | `halfvec` | either, sample held as E3M4 | each further 1,000 lists |
|---|---|---|---|---|
| 384 | `159MB` | `85MB` | `49MB` | 3 MB |
| 768 | `314MB` | `168MB` | `95MB` | 6 MB |
| 1,024 | `418MB` | `222MB` | `125MB` | 8 MB |
| 1,536 | `625MB` | `332MB` | `186MB` | 12 MB |
| 2,000 | `813MB` | `431MB` | `241MB` | 16 MB |

A column of 32 dimensions or more holds its sample as E3M4, so the E3M4 value is the one to set; the `vector` and `halfvec` values are what its own values would take. The default, `256MB`, covers a sample of several batches at these 1,000 lists up to about 1,800 dimensions, and 2,000 take `282MB`; the minimum, `64MB`, covers 384. Memory past a full batch goes to the build's sort and to holding a small table, not to k-means.

**When to raise `cubelet.build_work_mem`.** Mostly for wide vectors or past about 100M rows; it seldom makes a build faster. More memory keeps the sort of the codes off disk, which saves little, as they are small: 3M rows of `halfvec(384)` built in 67 s at `256MB` (229 MB of that sort on disk) and in 64 s at `2GB` (all of it in memory), one run each on a busy M1. For a faster build raise `cubelet.build_parallelism`. At the automatic list count and up to 2,000 dimensions, `512MB` holds full batches and the whole sample's draw up to 100M rows, and `1GB` up to 500M (computed, not measured). Raise it:

- when a NOTICE names a setting (a WARNING in the server log for the worker's build): the build took more than the setting, or drew fewer than 250 sample rows a list. At `256MB` that is from about 75M rows at 1,024 dimensions, 35M at 1,536, 20M at 2,000, and 125M at fewer;
- for full batches, which no NOTICE asks for: at `256MB` they get smaller from about 60M rows at 1,024 dimensions, 8M at 1,536 and 1M at 2,000;
- when temporary files are slow or `temp_file_limit` is tight: for 100M rows at 768 dimensions the sort of the codes writes about 12.6 GB, and takes more than that to stay in memory. The k-means sample's sort has at most 64 MB at any setting, so its files (about 1.9 GB there) stay;
- when reading the table is slow and it would fit in half the setting (a `halfvec` table counts twice): the build then reads it once.

### Iterative scan

A `pg_cubelet`-AM index scan hands the executor one batch: at most the rescore pool of exact-rescored
rows (100 at the calibrated minimum; fewer in the first batch of `auto` when the
[early stop](#native-engine-blocked-scan-and-error-bound-early-stop) ends the walk) from `nprobe` lists.
A `WHERE` the index cannot push (a range, `IN`, a second column) is applied after that, so a selective
one returns fewer than `LIMIT` rows, and so does a `LIMIT` above the batch. `cubelet.iterative_scan`
lets the scan keep going while the executor wants rows:

| Value | Behavior |
|---|---|
| `auto` (default) | The first batch is `off`'s (the index's calibrated lists and pool) with the early stop: its top `pool / 10` rows (at least 10) are `off`'s, and it rescores fewer of the pool when the bound allows. Only if the executor drains it and asks for more, the scan starts over as `relaxed_order` (below) and leaves out the rows it already returned. |
| `off` | One batch: the whole rescored pool (no early stop), so a `LIMIT` above it returns fewer rows, with no error. |
| `relaxed_order` | Rescores the next `pool` candidates ([the index's pool](#native-engine-probe-count-pool-and-storage-plain)) of the probed lists per batch, best estimated distance first (all of them: an iterative scan has no [early stop](#native-engine-blocked-scan-and-error-bound-early-stop)), and probes the next `nprobe` lists (each once) only when none are left; ends quietly at `cubelet.max_scan_tuples` rescored rows or when the lists run out. |
| `strict_order` | As `relaxed_order`, dropping a row closer than the last one returned (past any whose distance is NaN). |

**`auto`.** A query the first batch satisfies, which is nearly every `LIMIT 10`, runs as under
`off`: the same lists and the same rows in the same order up to rank `pool / 10` (at least 10), at the
same cost or less (the early stop rescores fewer rows of the pool, which `rescored` in
`last_scan_stats()` shows). One it does not satisfy (a
`LIMIT` above the pool, a residual `WHERE` that discards most of the batch) pays for a second scan: the
first batch keeps only the best `pool` candidates, so the continuation probes the lists again from the
nearest, with every candidate kept, and `relaxed_order`'s rules apply from there (the fallback list count, a
pool of candidates a batch, rows ordered per batch only, a stop at `cubelet.max_scan_tuples` rescored
rows: the first batch counts against it and is never cut). The lists of the first batch are read twice
and count twice in `lists_probed`. A first batch that probed every list and fetched every row they hold
starts no second scan. The rows after the first batch are the next best by estimate over the
probed lists, so depth depends on the data: `LIMIT 200` read recall@200 0.93 on 20,000 uniform 6-d rows
(`off`: 100 rows, 0.50), 0.83 on 16-d ones and 0.80 on a 32-d mixture of 200 blobs (`off`: 0.49, 0.48), and
a larger `rescore_multiplier` buys more. A residual `WHERE` that passes few rows is paid for in rescored
rows up to the cap (20,000 at the defaults): lower `cubelet.max_scan_tuples` to bound it, or `SET
cubelet.iterative_scan = off` to stop after the first batch.

**Without a `LIMIT`.** The planner does not ask whether a query has one, as with pgvector's indexes: if it picks the
index for a query that reads every row (`ORDER BY` distance alone, `rank() OVER (ORDER BY ..)`, `count(*) OVER ()`
beside a page), the scan ends at `cubelet.max_scan_tuples` rows, or under `iterative_scan = off` after its one batch,
with no error, and the query sees only those. A flat index and mode L return every match. For every row, `SET
enable_indexscan = off`, which sorts the table.

The first batch of `relaxed_order` and `strict_order` is exact and sorted by true distance and holds what
`off` returns when both probe the same lists. They probe the fallback count of lists and `off` the index's calibrated one
([calibrated defaults](#native-engine-calibrated-defaults)): 48 lists against 8 of 142 on a calibrated
20,000-row index, which costs a `LIMIT 10` several times the work, so choose them when the first batch is
known not to be enough. After the first batch, `relaxed_order` is ordered per batch only: a later
batch can return a closer row after a farther one, and in most multi-batch queries it does (1M x 768d
benchmark, 0.3 % residual: 96 % of the queries at `rescore_multiplier` 10, 2 % at 50). `strict_order` keeps the order by dropping those
rows ("ordered but lossy", like pgvector's), so it can return fewer rows than `relaxed_order`. Where
batches overlap in distance it returns little beyond the first batch and still rescores until the
cap or the lists run out: 3 to 4 rows for up to 100,000 rescored rows (352 ms at one client, 742 ms
at eight) in that benchmark. Prefer `relaxed_order` and sort its few rows again for an exact order:

```sql
WITH relaxed AS MATERIALIZED (
  SELECT id, embedding <-> '[1,2,3]' AS distance FROM items WHERE category_id = 123
  ORDER BY distance LIMIT 10
) SELECT * FROM relaxed ORDER BY distance + 0;
```

The batch-wise order reaches every plan node that consumes the index order, not only the final
`ORDER BY ... LIMIT`: an Incremental Sort for a secondary `ORDER BY` column, MergeAppend over
partitions, a merge join, `DISTINCT ON`, window frames and `OFFSET` all take it as exact, so a
later batch's out-of-order rows come out out of order (and `OFFSET` skips the first rows of the
batch-wise stream, not the nearest). Re-sort first (the CTE above) or use `strict_order`.

Mode-L scans, a flat index's among them, already return every qualifying row and ignore the setting. `cubelet.last_scan_stats()`
returns `(batches, rescored, capped, deepened, lists_probed, scanned, admitted, blocks_skipped)` for the session's last scan:
`capped` means the cap, not the lists, ended it; `deepened` counts the batches that
rescored more candidates of lists already probed; `lists_probed` the lists read (twice for the
lists of an `auto` first batch the continuation probes again); `scanned`,
`admitted` and `blocks_skipped` count the scan phase (see the [early stop](#native-engine-blocked-scan-and-error-bound-early-stop)). The
counters belong to the session, not to a scan: each scan zeroes them when it computes its first
batch and every later batch of any scan adds to them, so with two pg_cubelet scans in one statement
they describe the scan that started last (in a nested loop its last inner rescan), plus any batch
another scan computed after that.

Batches follow the estimated-distance ranking of the probed lists, which the `WHERE` cannot see, so a
selective one is paid for in rescored rows (up to `cubelet.max_scan_tuples`; raise it if `capped`
shows), not lost to the rescore pool. Recall is still bounded by the lists probed: raise
`cubelet.scan_fraction` for a `WHERE` whose matches lie far from the query.

**The cap and widening.** The scan reads more lists only after it has rescored every candidate of
the lists already probed, that is after about `nprobe / lists x rows` rows: `4 x rows^0.75` at an
iterative scan's fraction (`4 / sqrt(n_lists)`), 126,000 at 1M rows. From about 85,000 rows that is more
than the default `cubelet.max_scan_tuples`, so a scan whose matches sit in other lists ends `capped` before it
reads one. At 1M rows with nothing pushed and 33 matching rows the default cap stopped every query
at 0.64 rows on the first 127 lists; a cap of 1,000,000 filled the `LIMIT` after rescoring 313,000
rows (1.2 s). A pushed key shrinks the first set to its own rows and never reached the default cap
in the four benchmark cells below. The levers are `cubelet.scan_fraction` (more lists in the first
batch) and a `cubelet.max_scan_tuples` of at least the probed set's size, both paid in heap
fetches (3.5 to 4 us per rescored row in the benchmark below, warm cache).

The candidates of the probed lists (12 bytes each: 1.5 MB at 1M rows, 48 MB at 100M with `4 / sqrt(n_lists)`)
are held in backend memory, outside `work_mem`, until the scan ends, and an open
cursor keeps them until it is closed or exhausted.

#### Measured: a pushed key plus a residual `WHERE` (1M x 768d)

pg_pinecone 0.9.0,
release Postgres 17.10, pgvector 0.8.6, `LIMIT 10`, 500 cross-tenant queries, one run per point. A
key the index pushes (1 % or 10 % of the rows) plus an uncorrelated residual it cannot (0.3 % or
1 %, 33 to 1,004 matches). `rm` is `rescore_multiplier`; times are p50 in ms at 1 / 8 clients.

| Key + residual (matches) | `off`: rows, recall | `relaxed_order`, rm 10: rows, recall, ms | Recall >= 0.95 reached at | Exact seqscan, ms |
|---|---|---|---|---|
| 1 % + 0.3 % (33) | 3.0, 0.30 | 10.0, 0.76, 15.5 / 15.4 | rm 50, `scan_fraction` 1.0: 0.95, 22 / 23 | 17 / 85 |
| 1 % + 1 % (113) | 9.6, 0.75 | 10.0, 0.79, 8.5 / 8.3 | not reached: 0.94 at rm 50 (higher not run), 17 / 21 | 20 / 97 |
| 10 % + 0.3 % (326) | 3.4, 0.32 | 10.0, 0.78, 15.3 / 18.1 | rm 100: 0.97, 34 / 43 | 19 / 90 |
| 10 % + 1 % (1,004) | 8.5, 0.67 | 10.0, 0.79, 11.7 / 12.1 | rm 50: 0.98, 21 / 22 | 22 / 103 |

- `relaxed_order` filled the `LIMIT` in every query of all four cells (`off`: 0 to 76 %) for 0 to 7
  ms more. Recall is bound by the rescore pool (`rescore_multiplier x 100`, cut before the residual)
  and the lists probed, so `rescore_multiplier` 50 to 100 is the lever.
- The exact parallel sequential scan is the bar. pgvector's planner took it in three of the four
  cells (16 to 19 ms at one client, 89 to 102 ms at eight); in the fourth it chose hnsw, which
  returned 0 rows at the default `hnsw.max_scan_tuples`. Forced, hnsw reached 10 rows in two cells
  only at `hnsw.max_scan_tuples` 100,000 (49 and 112 ms); the other two gave 3.3 and 8.3 rows (160
  to 180 ms).
- In the three cells that reach recall >= 0.95, pg_cubelet needs 0.95 to 1.8x the sequential scan's
  time at one client and runs 2 to 5x faster at eight (22 to 43 ms against 85 to 103 ms). The scan
  is cheap here: the vectors sit in TOAST (a 100 MB main heap) and the cache is warm.

### Privileges

`cubelet.schedule_maintenance` is **ownership-gated in code** (`object_ownercheck` on the table, the
same rule as `REINDEX`; a superuser bypasses it). A non-superuser table owner also needs `USAGE` on
schema `cubelet` and `SELECT, INSERT, UPDATE ON cubelet.index_maintenance` (one upsert; re-running it is
also the unpark path), because the extension's tables carry `REVOKE ALL FROM PUBLIC`.

> **Warning: a DML grant on `cubelet.index_maintenance` bypasses the ownership check.** The check lives in
> the function, not in the table it writes. A role that can `INSERT` there has the background worker test
> and recalibrate any index, and `REINDEX`, `SET ROLE` to the table's owner, one that has grown past a
> size or a flat one that outgrew its `small_n_threshold`. Grant it only to roles you would trust with
> `schedule_maintenance` on every table.

A scheduled maintenance `REINDEX` runs `SET ROLE` to the table's *current* owner, who needs `USAGE` on
the index's schema (and on the schema and table of its `calibration_queries`, if set).

The worker itself schedules a flat index that outgrew its `small_n_threshold`
([runbook](runbook.md#index-maintenance)), with its own role as `scheduled_by`: nobody need own or schedule
anything for that. A role that may `INSERT` into a table so causes a rebuild of its flat index, once it has
inserted twice the threshold's worth of rows and the table's statistics show the threshold's worth, which
rows deleted again or rolled back are not in. Of an index larger than `cubelet.auto_rebuild_at` allows the
worker only warns. From then on the index is rebuilt like any scheduled one as it grows past a size of
`cubelet.auto_rebuild_at`, by the statistics too. Only a role that may `DELETE` from
`cubelet.index_maintenance` ends such a schedule (a dump and restore
[does not carry it over](runbook.md#index-maintenance)).

## Functions

All live in schema `cubelet`.

| Function | What it does |
|---|---|
| `create_index(tbl, col, metric, index_name, filter_column)` | `CREATE INDEX ... USING cubelet` in one call; see [below](#create_index) |
| `index_drift(idx)` | `(inserted_since_build, total, drift_fraction)`: rows inserted since the build, an `UPDATE` among them. Reported, not a trigger |
| `index_overread(idx)` | `(records, queries, queries_source, codes, shadow_codes, overread)`: how much more a scan reads than after a rebuild, tested against a small sample clustered as a rebuild would. `codes` and `shadow_codes`: the records a search reads to reach 95% of its true neighbours, in the index and in the sample's lists; `overread` compares them, rescore included. A fresh index reads about -0.1: compare with a reading taken after a rebuild. `queries_source`: `table` (`calibration_queries`), `rows`, or `fallback` (rows, as `calibration_queries` could not be read). `NULL`s, and a NOTICE saying why, for an index it cannot test: flat, under 500 records, or with too many lists for the rows it samples, for `cubelet.build_work_mem` or for the cost of a rebuild. Reads every list page. 55P03 while the table is locked. The table's owner only; see [the runbook](runbook.md#index-maintenance) |
| `schedule_maintenance(idx, debt_threshold => 1)` | Has the background worker look after the index, with `cubelet.auto_maintain` on: `REINDEX` it as it grows past a size of `cubelet.auto_rebuild_at`; [recalibrate](#recalibrating-without-a-rebuild) it for each fifth of new rows; and warn in the server log, and in `doctor()`, that it is due for a `REINDEX` once its searches since the last build have read `debt_threshold` rebuilds' worth of records more than a fresh index's would (above 0). `'infinity'`: none of these; but an index built flat, split since or not, is rebuilt whatever its threshold once it has grown to twice its `small_n_threshold` (or, a cosine index left flat by zero vectors, to a fifth of the table's rows at its build; warned of, if larger than `cubelet.auto_rebuild_at` allows), and not while its table's statistics say the rebuild stays flat, see [the runbook](runbook.md#index-maintenance). Owner only, see [Privileges](#privileges). Re-running it updates the threshold, keeps the debt, clears a park and `retry_after`, and has the worker warn anew. 0A000 for an index on a temporary table, which the worker cannot read |
| `maintenance_status()` | One row per scheduled index (scheduled with `schedule_maintenance`, or by the worker for a flat index that outgrew its threshold): the threshold, a fresh drift read, the search `debt` (in rebuilds, `NULL` before the first round) and `overread` (`NULL` before a reading), both as of the worker's last round and `NULL` for an index built flat, split since or not, and, after a rebuild or `REINDEX`, until the next round (`overread` here is `index_overread`'s reading less the one after the build, averaged over the tests: about 0 for a fresh index; below 0.05, or 0.10 where the tests ran on table rows, it adds no debt), `queue_parked`, `last_error`, `last_maintained_at`, and `retry_after`: no rebuild before then, as one on its table gave up on another transaction or found its index renamed, or its own could not drop an earlier copy, or was cut off after another failure ([runbook](runbook.md#how-long-a-rebuild-waits)), else `NULL`. The drift is `NULL` too for a table the caller may not `SELECT` from, and, with a WARNING, for an index that cannot be read |
| `index_format(idx)` | `(format_version, readable)` of any `pg_cubelet` index, without raising on one this build does not read; see [Index format version](#index-format-version) |
| `index_calibration(idx)` | The probe count and pool a scan uses, what the build or the last recalibration measured and what its sample was made of, and whether too few live rows left it uncalibrated (`calib_fallback`); `NULL`s and zero counts for a flat or old index. Needs `SELECT` on the table; see [Calibrated defaults](#native-engine-calibrated-defaults) |
| `recalibrate(idx)` | `(old_nprobe, nprobe, recall, reached)`: measures the probe count the index needs now for its `target_recall` and makes it the default of every session's scans at once, without a `REINDEX`; see [Recalibrating without a rebuild](#recalibrating-without-a-rebuild). An index it cannot measure (built flat, or with under 500 live rows) keeps its count: a NOTICE says why, `recall` and `reached` are `NULL`, and `old_nprobe` and `nprobe` are both the count it keeps (`NULL` too for a flat index `VACUUM` has not split). A `ROLLBACK` does not undo it. 25006 in a read-only transaction or on a standby, 55P03 while the table is locked. The table's owner only |
| `last_scan_mode()` / `last_scan_stats()` | This session's last scan: its path (`h`; `l`, exact: a selective filter's or a flat index's) and its batch and scan counters; see [Iterative scan](#iterative-scan) |
| `doctor()` | One row per install check; see [below](#cubeletdoctor) |
| `worker_version()` | `(compiled, installed, idle)` of the background worker's version guard; any role with `USAGE` on schema `cubelet`, see [Limits](#limits) |

`index_drift`, `index_overread`, `index_calibration`, `recalibrate` and `schedule_maintenance` fail with 55000 for an
index of a format this build does not read; `maintenance_status()` lists it with NULL drift
([Index format version](#index-format-version)).

### `create_index`

```sql
cubelet.create_index(tbl regclass, col text, metric text DEFAULT 'cosine',
                      index_name text DEFAULT NULL, filter_column text DEFAULT NULL)
```

Runs `CREATE INDEX <index_name> ON tbl USING cubelet (col <opclass>[, filter_column])` as the caller:
`metric` picks the operator class (`cosine`: `vector_cosine_ops`, `l2`: `vector_l2_ops`, `ip`:
`vector_ip_ops`; `halfvec_..._ops` on a `halfvec` column), `index_name` defaults to
`<table>_<col>_cubelet_idx` (past 63 bytes, `<table>_<col>_<hash>_cubelet_idx` with the longer of table and column
cut), and `filter_column` (`smallint`, `integer`, `bigint`, `text` or `varchar` with a deterministic collation, or a
domain over one of them) is the one equality key a scan pushes down. A plain `CREATE INDEX ... USING cubelet` does
the same and takes the reloptions too.

### Index format version

An access-method index records its on-disk format in its metapage. pg_cubelet writes format 3 (RaBitQ codes)
with page layout 5, and `cubelet.index_format(idx)` returns `(format_version, readable)`. `ALTER EXTENSION
pg_cubelet UPDATE` rewrites no index. pg_cubelet has written no other format.

- **A released older format stays readable and writable**, as Postgres's btree and GIN keep theirs: a
  release that changes the format reads and writes every format a release wrote, so an index works across
  the restart and the update without a `REINDEX`. A `REINDEX` only gains what the new format adds, which its
  changelog says.
- **Any other format or page layout**, newer (a downgrade after a newer release built the index) or older but
  written by no release (a development build's), is **refused until `REINDEX`**: a query the index could
  serve (the planner reads its block 0), an `INSERT` into its table, `VACUUM` of dead rows (autovacuum of the
  table too), `index_drift`, `index_overread`, `index_calibration`, `recalibrate`, `schedule_maintenance` and
  `_debug_list_pages` fail with
  SQLSTATE 55000, `pg_cubelet index ... has format version N (this build reads 3): REINDEX it` (`... has
  format version 3 with page layout N (this build reads layout 5): REINDEX it` for another layout) and a
  HINT naming the `REINDEX INDEX`. A scheduled one fails its maintenance attempt each round until it parks
  (the worker does not rebuild it); `maintenance_status()` lists it with NULL drift. `index_format` still
  answers (`readable = false`), and `REINDEX` repairs it. The layout is the second byte of the format word,
  so the layout changes of a format that has not shipped need no new format number; once a format ships, a
  layout change takes a new format, which keeps the old one readable.
- **A block 0 of no known layout tag** (pg_cubelet writes tag 9; a development build's 4 to 8,
  or a corrupt page) fails every entry point above with SQLSTATE 55000,
  `pg_cubelet: index metapage has unknown version N`; `index_format` answers `(NULL, false)` and `REINDEX`
  repairs it.

## `cubelet.doctor()`

`cubelet.doctor()` is the one-call install check: one row per check, `check_name`, `status` (`ok`,
`warn` or `fail`), `detail` and a `hint` with the fix (`NULL` when `ok`). It makes no network request.

| `check_name` | Looks at | Not `ok` when |
|---|---|---|
| `version` | the loaded library against `pg_extension.extversion` | `warn`: they differ (the restart came without `ALTER EXTENSION UPDATE`), or the catalog version is unreadable |
| `shared_preload_libraries` | whether it names `pg_cubelet`, alone or by a path (`$libdir/pg_cubelet`) | `warn`: it does not while maintenance needs the worker (an index is scheduled, or a flat index waits for the worker to schedule or rebuild it), or the role may not read the setting |
| `pgvector` | `CREATE EXTENSION vector` in this database | `fail`: not installed |
| `operator_classes` | the access method's operator classes for pgvector's `vector`, and for `halfvec` where pgvector has it | `fail`: a `vector` one is missing from the extension's schema (the hint names `cubelet._install_opclasses()`, or `CREATE EXTENSION vector` first); `warn`: only `halfvec` ones are, as when the opclasses could not be added as pgvector gained `halfvec` (`ALTER EXTENSION vector UPDATE` adds them) |
| `index_format` | every `pg_cubelet` index's block 0 (another session's temporary index is passed over, here and in `calibration`) | `fail`: an index of a format or page layout this build does not read (or a block 0 it does not know), refused until `REINDEX`; reading an index, or listing them, failed (the error is in the row); `warn`: an index locked by a running `REINDEX` or DDL, not checked |
| `calibration` | whether too few live rows left a valid clustered index uncalibrated (`calib_fallback = too_few_live`) | `warn`: the last build of an index found too few live rows to calibrate (of a cosine index: too few whose vector is not zero); `VACUUM` its table and `REINDEX` it, or give most rows another vector than zero first; or the role cannot `SELECT` from an index's table, not checked; listing the indexes failed, not checked |
| `worker` | the launcher | `warn`: not running (`cubelet.worker_enabled` off, not preloaded, or down), or kept from this database by a `cubelet.databases` that does not name it, while `cubelet.auto_maintain` is on and an index is scheduled, or a flat index waits for the worker to schedule or rebuild it into lists ([runbook](runbook.md#index-maintenance)): the detail names it, unless the role cannot `SELECT` from its table; or, with the launcher running, this database's worker has waited long for a free `max_worker_processes` slot, or the last one ended in the middle of a round |
| `maintenance` | `cubelet.index_maintenance` | `fail`: a schedule is parked; `warn`: the role cannot read the table, or reading it failed; the last check or rebuild of an index failed and is tried again; or `track_counts` is off, for the server or by a role's or database's setting, while an index is scheduled; or indexes are due for a rebuild that the worker leaves to you (with `cubelet.auto_maintain` on), which the detail names |
| `cpu_paths` | the SIMD paths this backend runs: the scan kernel, the exact distances (list ranking, rescore, exact scans, inserts, calibration, k-means' norms), the dot-product tile (k-means' assignment, calibration's exact pass; listed as k-means), the `f16` conversion (`halfvec` rows), the E3M4 conversion (a build's k-means sample); and on x86_64 the features the build assumes and those the paths check at runtime (NEON is the aarch64 baseline) | `warn`: a path disagreed with the scalar one on its first-use check in this process and is not used (the next narrower path serves, scalar at worst), or a path takes the slower scalar code because the CPU (or VM) lacks its features (named per path: AVX, AVX2, FMA, F16C on x86_64) or, with them present, for a bug; the answers are the same either way. A library assumes every feature its build target enables, and the compiler may use them anywhere: on a CPU without one it crashes Postgres (SIGILL) instead of falling back, and preloaded, the server may not start. The Docker image's x86-64-v3 build assumes SSE4.2, POPCNT, AVX, AVX2, FMA, F16C and more (BMI2, MOVBE, ...), and checks AVX-512F, AVX-512BW and AVX-512 VPOPCNTDQ at runtime; an x86-64-v4 build also assumes AVX-512F and AVX-512BW |
| `shared_memory` | the [centroid directories](#memory-of-the-centroid-directory) the sessions of this database share: how many, and their size | `warn`: since the server started a directory, of any database, found no shared memory, all 64 places taken, or no shared memory segment left in the server, so each session that uses that index held a copy of its own |

The function runs as the caller and does not raise for what a role cannot see: that is a `warn`.

## Errors

Every error carries a SQLSTATE and, where there is a next step, a HINT line with the SQL to run. The message prefix is stable; the HINT column is what the server sends. When one row lists several codes, they follow the messages in order. A WARNING or NOTICE has no SQLSTATE of its own (`-`).

| SQLSTATE | Message starts with | Cause | HINT |
|---|---|---|---|
| 55000 | `pg_cubelet index ... has format version N (this build reads M): REINDEX it` (`... has format version 3 with page layout N (this build reads layout 5): REINDEX it` for another page layout; `pg_cubelet: index metapage has unknown version N` for another metapage layout, as older development builds wrote) | An index of a format this build does not read: a newer release built it (a downgrade), or a development build. | `REINDEX INDEX ...`; see [Index format version](#index-format-version). |
| - | `pg_cubelet: N% of the rows are in lists over 1000 times as far from the origin as from their own rows: ...` (WARNING) | A build's lists are far from the origin for their width, and the rounding of their centroids can cost recall; see [Limits](#limits). | Leave components far larger than the rest out of the vectors; for L2 distance, subtracting the column's average from every row and query also helps. If that many rows are copies of a few vectors, nothing is wrong. |
| 40001 | `pg_cubelet: index ... changed under this scan: a VACUUM that split or rewrote a list reused block N` | A standby query read a page a replayed VACUUM had reused. | `retry the query; on a standby, hot_standby_feedback = on keeps the primary from reusing pages a query still reads` |
| - | `pg_cubelet: index ...: the split of the list of chain N stopped: ...` / `the rewrite of the sparse list of chain N stopped: ...` (WARNING) | An error, most often a heap row that cannot be read, stopped one list's split, or one stopped the copy of a list that had come to take more than twice the pages its rows fill. The list is whole, the others were split or rewritten (after an error that is not the list's, a full disk say, the sparse lists still to come wait too), and the VACUUM went on. The DETAIL has the SQLSTATE and when the list is tried again: a rewrite at the next VACUUM; a split at the next VACUUM after an error that is not the list's (a full disk, an I/O error), else once it has grown a quarter. | The error's own, or `if it comes back: SELECT * FROM cubelet.doctor(), or REINDEX INDEX ...` |
| - | `pg_cubelet: index ...: counting the filter values stopped: ...` (WARNING) | Before `VACUUM` splits an index built flat with a filter column, it counts the filter values, in a sort. An error stopped that, most often a full disk or `temp_file_limit`. A flat index keeps its one list, searched exactly; one split before is split on, and filtered searches go by the last count. | See the HINT; the next `VACUUM` with a list to split counts again. |
| - | `pg_cubelet: index ...: grouping the lists anew stopped: ...` (WARNING) | An error, most often a full disk, stopped `VACUUM` as it made [new groups](#ranking-by-groups) of an index's lists. The lists keep their groups: searches find the same rows, only comparing more lists. The DETAIL has the SQLSTATE. | The error's own, or `if it comes back: SELECT * FROM cubelet.doctor(), or REINDEX INDEX ...`; the next `VACUUM` tries again. |
| 22000 | `pg_cubelet: the vector at heap tuple (b,o) has a non-finite value` / `cannot index a vector with a non-finite value` / `the query vector has a non-finite value` | A native build or insert met a vector with a NaN or infinite component (pgvector stores none; a scan errors the same way for such a query). | Fix or delete the row. |
| 22000 | `pg_cubelet: heap tuple (b,o) of ... has vector dimension N, the index M` | A scan's heap fetch met a row whose vector has another dimension than the index: a corrupt row, since the column's `vector(n)` forbids it. `REINDEX` cannot fix it. | `inspect the row (its ctid as of this statement; an update since moves it). Connect as the table's owner, not as a superuser, and run: SELECT * FROM ... WHERE ctid = '(b,o)';`; fix or delete it. A row updated since has another ctid: find it by its key, or run the failing query again for the current one. |
| 22000 | `pg_cubelet: the vector ... is malformed: dimension N in M payload bytes` | A `vector` value whose dimension its length does not hold: corrupt data, or another type's value. Names the heap tuple, the query vector or the inserted vector. | Fix or delete the row the message names; pass the query as a `vector`. |
| 22023 | `pg_cubelet: the pg_cubelet access method supports one vector column plus at most one filter column` | `CREATE INDEX ... USING cubelet` named more than one filter column. | Index one vector column, optionally with one plain filter column. |
| 0A000 | `pg_cubelet: the pg_cubelet access method only supports a plain indexed column, not an expression` / `a pg_cubelet filter column must be a plain column` | The vector column, or the filter column, is an expression, such as the cast `(embedding::halfvec(768))`. | Index a plain column; for `halfvec` codes, one of that type. |
| 0A000 | `pg_cubelet: partial indexes (CREATE INDEX ... WHERE ...) are not supported` | The index has a `WHERE` clause, which the access method would not evaluate. | Drop the clause; one key can go in the filter column. |
| 0A000 | `pg_cubelet: operator class ... is not supported by the pg_cubelet access method` | The vector column's operator class is not one of pg_cubelet's. | Name one of those `cubelet.doctor()` lists. |
| 0A000 | `pg_cubelet: ... only supports plans with exactly one ORDER BY <column> <op> <vector>` | A plan would scan the index without a distance to order by. Not expected: the planner is told not to. | Write the query with one `ORDER BY` of the column's distance operator. |
| 42P16 | `pg_cubelet: column ... of ... has an undeclared vector dimension` | The column is `vector` or `halfvec` without `(n)`. | `ALTER TABLE ... ALTER COLUMN ... TYPE vector(n)`. |
| 22000 | `... different vector dimensions N and M` | A query's or an inserted vector's dimension is not the index's. | Pass a vector of the column's dimension. |
| 0A000 | `pg_cubelet: filter column ... of ... is indexed with a nondeterministic collation` | The text filter column's collation in the index, its own or the table column's, was made with `deterministic = false`. | Drop an index that has it, index the column as `<column> COLLATE "C"` and filter in that collation; see [Limits](#limits). |
| 42804 | `pg_cubelet: column ... of ... has type ..., not vector or halfvec` | The indexed column isn't `vector` or `halfvec`, nor a domain over one of them. | Index a `vector(n)` or `halfvec(n)` column. |
| 53100 / 53400 | `pg_cubelet: the build's sort stopped: ...` | A build's sort (of its records, or of a k-means sample past its first batch), past its memory, writes runs to temporary files, and a full disk (53100) or `temp_file_limit` (53400) stopped it; the message ends with Postgres's reason. | 53100: free disk space or `SET temp_tablespaces` to a larger disk; 53400: `SET temp_file_limit = -1` (superuser) or larger. Then run the failed statement again. |
| 53200 | `pg_cubelet: out of memory for k-means: N lists of D dimensions take it M MB, besides the sample` / `out of memory for the rows k-means trains on` | The system refused a build the memory k-means works in, which `n_lists` sizes whatever `cubelet.build_work_mem` is, or the first batch of its sample, at least 10 rows a list. | `free memory, or build fewer lists (n_lists, 0 for the square root of the row count)` / `free memory, lower cubelet.build_work_mem, or build fewer lists (n_lists)`, then run the statement again. |
| 54000 | `pg_cubelet: an index supports at most N dimensions (a block of codes must fit one ...-byte page)` | The vector column is wider than the native engine's page-format-derived cap, 3,776. | Reduce the dimension. |
| 22023 | `value ... out of bounds for option "target_recall"` | `target_recall` outside 0.5 to 0.999, at `CREATE INDEX` or `ALTER INDEX .. SET`. | Pass a value in range; see [Calibrated defaults](#native-engine-calibrated-defaults). |
| see cause | `pg_cubelet: calibration_queries: ...` (SQLSTATE 22023 for a name that is not `schema.table` or `schema.table(column)` or a table with fewer than 50 distinct queries, 42P01 no such table, 42703 no such or no `vector` column (`halfvec` for a `halfvec` index), 42804 a column that is not of the indexed type and dimension or a query of another dimension, 42702 two candidate columns, 42809 not a table or view, or a foreign table, 42501 the owner of the indexed table cannot read it, 55P03 the table is locked, 22000 a non-finite value) | `CREATE INDEX .. WITH (calibration_queries = ..)`, or `ALTER INDEX .. SET` for the name's shape. In a test of the overread they are a WARNING (`the test of the overread of <index> cannot use it`) and rows are used (the worker first puts the test off, once, if its earlier ones read the table). The worker's test also refuses a view, a partitioned table and a table with row security or child tables (42809), a materialized view not populated (55000) and a table over 800 MB (22023). At a rebuild the problems a build has (and, in the worker's rebuild, the worker's own refusals) are a WARNING (`calibrating on table rows instead`) and `queries_source` reads `fallback`; an error raised while reading (a view's function) is reported by its SQLSTATE, its text in the server log. | Name `schema.table` or `schema.table(column)` of 50 or more queries of the indexed dimension that the owner of the indexed table can `SELECT`; `ALTER INDEX .. RESET (calibration_queries)` drops the setting; see [Calibrated defaults](#native-engine-calibrated-defaults). |
| - | `pg_cubelet worker ... idle: extension is ...` (WARNING, once per database and change) | The preloaded library and the installed extension differ, between an upgrade's restart and its `ALTER EXTENSION pg_cubelet UPDATE` (or after an update that came before the restart): the worker skips every round, so no scheduled maintenance runs. | Run the update if `compiled` is newer, restart if it is older (`cubelet.worker_version()`); see the [runbook](runbook.md#after-alter-extension-pg_cubelet-update). |
| - | `pg_cubelet: no background worker slot has been free for N s or more to maintain some databases` (WARNING, in the server log, at most once an hour) | Every `max_worker_processes` slot has been taken for 60 naps of `cubelet.worker_naptime_ms`, so these databases, whose OIDs are in the DETAIL, get no maintenance. Some may not have pg_cubelet: a worker starts in each database to look. | Raise `max_worker_processes` and restart Postgres, or set `cubelet.databases` to the databases that have pg_cubelet. |
| 22023 / 42703 / 42804 / 42804 | `cubelet.create_index: metric '...' is not supported` / `column ... not found` / `... has type ..., not vector or halfvec` / `filter column ... of ... has type ...` | A metric other than `cosine`, `l2` or `ip`, or a column that is missing, not a `vector` or `halfvec` nor a domain over one, or (the filter column) not `smallint`, `integer`, `bigint`, `text` or `varchar` nor a domain over one of them. | Fix the argument. |
| - | `pg_cubelet: index ... is due for a rebuild: ...` (WARNING, in the server log) | Searches of the index have wasted its `debt_threshold` of rebuilds, or it has grown and is larger than [`cubelet.auto_rebuild_at`](#configuration) has the worker rebuild. Said once for each build of the index, and again each time the debt has doubled or it is scheduled anew. | The `REINDEX INDEX CONCURRENTLY` the HINT shows, at a time that suits the server ([runbook](runbook.md#index-maintenance)). |
| 0A000 | `cubelet.schedule_maintenance: index ... is on a temporary table` | Only its own session reads a temporary table, not the maintenance worker. | `REINDEX INDEX ...` in that session, when it is worth it. |
| 42704 | `cubelet.create_index: operator class ... for cubelet does not exist` | The column's opclass is missing, as when pgvector gained `halfvec` but installing its opclasses failed. | `SELECT cubelet._install_opclasses()` as a superuser; `cubelet.doctor()` lists what is missing. |
| 42501 | `cubelet.<function>: must own the table of ... (or be superuser)` | `schedule_maintenance`, `recalibrate` and `index_overread` are for the table's owner. | `SET ROLE` to the owner, whom the HINT names, or run it as a superuser. |
| 42501 | `cubelet.<function>: insufficient privilege: SELECT on the table of ... is required` | `index_drift` and `index_calibration` tell of the table's rows. | The `GRANT SELECT` the HINT shows, run by the table's owner. |
| 42809 | `cubelet.<function>: ... is not a pg_cubelet access-method index` / `... is the index of a partitioned table, which holds no rows itself` | The name is of another relation, or of the parent of the partitions' indexes. | Name a pg_cubelet index, a partition's: the HINT's query lists them. |
| 22023 | `cubelet.schedule_maintenance: debt_threshold must be above 0` | The threshold is 0, negative or `NaN`. | Pass the debt to warn at, in rebuilds, or `'infinity'`. |
| 53200 | `pg_cubelet: out of memory for the centroid directory of index ...` | The system refused a session the memory for the index's centroids. | Free memory, or build fewer lists: the HINT shows the statements. |

## Limits

- **The planner prices a constant key by its selectivity.** For `WHERE col = <constant>` on a native index,
  `amcostestimate` reads the stats sketch the scan reads and prices the mode the scan will pick: mode L (at or
  below `cubelet.mode_l_threshold`) as every list page plus a heap fetch per estimated match, mode H as the
  1,000-row pool (the pinned `rescore_multiplier`, if any), or the estimated matches if fewer, over the ramped
  lists; the index selectivity is the estimate. So a mode-L key that matches many rows of wide (TOASTed)
  vectors goes to the sequential scan. A key the planner cannot see, a `$1` in a generic plan, keeps the
  mode-H price. `SET cubelet.am_enabled = off` still steers a query away.
- **On out-of-line vectors `EXPLAIN` shows a lowered index cost.** The planner prices a seq scan on the heap's
  own pages: when the vectors are in TOAST (a `vector` past about 500 dimensions, a `halfvec` past 1,000,
  unless `STORAGE PLAIN`), the fetch its sort makes for every row that passes the quals costs nothing. An
  index cannot raise that estimate, so `amcostestimate` lowers the index's own: it leaves out the TOAST
  fetches both plans make (the rescored rows that pass all the quals), and scales the rest by the share of the
  seq scan's work the planner prices (its estimate over that plus the TOAST pages of the rows beyond those the
  index rescores, about 0.05 on an unfiltered 768-d `vector`). The two compare as they would with the fetches
  priced, but the index's cost is no longer in the units of a table with inline vectors. A flat index, which
  rescores every row, keeps its price. A mode-L key, which rescores every match, is not scaled and still goes
  to the seq scan when it matches many rows (the bullet above). The heap fetches are priced at
  `random_page_cost`: at its default of 4 a key of 1 % to 3 % of 50,000 rows of 768 dimensions still goes to
  the seq scan, at the 1.1 usual for SSDs to the index.
- **A preloaded `.so` changes only with a restart, for every `cubelet.*` call — not just the
  worker, so an upgrade restarts first and runs `ALTER EXTENSION` after.** `shared_preload_libraries =
  'pg_cubelet'` loads the library once per postmaster lifetime, shared by every backend until a real
  restart; `ALTER EXTENSION` updates the catalog, not that already-loaded code, and a script that
  creates a function the loaded library lacks fails. The worker has its own version guard: every
  round it compares its compiled version with `pg_extension.extversion` and, while they differ,
  skips the whole round (no maintenance) after one WARNING per database;
  `cubelet.worker_version()` returns `(compiled, installed, idle)`. Every other call has no guard:
  it runs the loaded library against whatever catalog is installed. See "After `ALTER EXTENSION
  pg_cubelet UPDATE`" in [`docs/runbook.md`](runbook.md#after-alter-extension-pg_cubelet-update).
- **`CREATE INDEX CONCURRENTLY` and `REINDEX INDEX CONCURRENTLY` build without blocking writes.**
  Rows written during the build are assigned to the centroids the build trained, as later inserts
  are; the drift counter (`cubelet.index_drift`) counts them. A `REINDEX CONCURRENTLY` gives the index
  a new oid; its maintenance schedule moves with it, unless the table has another pg_cubelet index of
  the same definition ([runbook](runbook.md#index-maintenance)).
- **A native-engine index caps vector dimension at whatever leaves room for 16 rows' codes, with a
  filter column, on a list page** (3,776; page-format-derived) —
  enforced with a clear error at `CREATE INDEX`/`REINDEX` time, regardless of table size.
- **Rows far from the origin for their spread lose recall.** The index stores each list's centroid rounded,
  typically to within a 6,000th of its length, at worst about a 1,000th. Where a list is more than about 1,000
  times farther from the origin than from its own rows, that blurs near lists into each other: searches miss near
  rows, and far enough out all rows end up in one list. Embeddings are nowhere near that. Vectors with a component
  far larger than the rest (an id, a timestamp), or with a large offset all rows share, can be. A build that puts a
  tenth of the rows or more in such lists raises a WARNING; so many copies of a few vectors raise it too, where nothing
  is wrong. `VACUUM`'s splits do not check. Leave such a component
  out of the vector, or, for L2 distance, subtract the column's average from every row and query.
- **A composite index takes at most one filter column** (`smallint`, `integer`, `bigint`, `text`
  or `varchar`, or a domain over one of them):
  `cubelet.create_index(..., filter_column => 'col')`,
  or `CREATE INDEX ... USING cubelet (col opclass, filter_col)`. A scan pushes `WHERE filter_col = v`
  into the list scan, compared per record (no bitmap); every other qual runs after the index returns a
  batch (see [Iterative scan](#iterative-scan)).
- **A text filter column has a deterministic collation in the index.** The filter is matched by a hash of its
  bytes, so rows that differ in bytes but compare equal (`Acme` and `ACME`) would be left out. `CREATE INDEX`
  refuses an ICU collation made with `deterministic = false`, whether the index sets it (`tag COLLATE ci`) or
  takes it from the column. A column that has one can be indexed as `tag COLLATE "C"`, for filters that say
  `tag = 'Acme' COLLATE "C"`. For matches that ignore case, add a stored generated column
  (`ALTER TABLE items ADD COLUMN tag_lower text GENERATED ALWAYS AS (lower(tag)) STORED`), index that, and
  filter by `tag_lower = lower('Acme')`.
