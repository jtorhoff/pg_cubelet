# Reference

Full detail for everything the [README](../README.md) and [runbook](runbook.md) summarize:
every GUC and function, the error-message table, and known limits.

## Configuration

| GUC | Default | |
|---|---|---|
| `cubelet.maintenance_max_attempts` | `10` | Consecutive failed attempts a scheduled maintenance `REINDEX` tolerates before its schedule parks (`cubelet.maintenance_status()` shows `queue_parked`; `cubelet.schedule_maintenance(idx)` clears it). |
| `cubelet.worker_enabled` | `on` | Whether the launcher spawns per-database background workers, which run scheduled maintenance. `SIGHUP` — `ALTER SYSTEM SET` + reload, not a plain `SET`. |
| `cubelet.worker_naptime_ms` | `2000` | Milliseconds the launcher and every per-database worker sleep between rounds. `SIGHUP`. |
| `cubelet.databases` | *(empty = scan `pg_database`)* | CSV list of databases the launcher spawns workers for. `SIGHUP`. |
| `cubelet.am_enabled` | `on` | Planner kill switch for `pg_cubelet`-AM indexes — `off` reports `disable_cost`, so the planner always falls back to a seqscan. |
| `cubelet.auto_maintain` | `on` | Whether the background worker automatically `REINDEX`es a native-engine index once `cubelet.schedule_maintenance`'s drift threshold is reached (an index of an older format counts as drift 1.0) — see [the runbook's maintenance section](runbook.md#index-maintenance). |
| `cubelet.maintain_concurrently` | `on` | Whether that worker `REINDEX` is `CONCURRENTLY`, letting writes go on. `off`: a plain `REINDEX`, faster and with half the extra disk, that blocks writes to the table for the rebuild. Superuser only (`ALTER SYSTEM` or `ALTER DATABASE .. SET`). |
| `cubelet.build_parallelism` | `-1` (auto: half the cores) | Worker-thread count for a native-engine `ambuild`'s k-means training/assignment. `0` forces fully serial (for determinism cross-checks); every value produces byte-identical index pages for the same `(seed, data)` on one machine (the distance kernels differ by instruction set in the last bits, so a near-tie can fall the other way on another CPU). |
| `cubelet.rescore_multiplier` | `0` (no override) | Overrides every native-engine index's rescore pool (this times 100 rows) for scans in this session. The pool is the most rows a scan rescores: `iterative_scan = off` rescores all of it, the first batch of `auto` fewer when the estimator's bound shows the rest cannot matter ([early stop](#native-engine-blocked-scan-and-error-bound-early-stop)). Without it a scan uses the index's `rescore_multiplier` reloption if one was set, else the pool its build calibrated, else 1,000 rows (a scan with a pushed key: 1,000 rows unless the reloption pins one). See [Calibrated defaults](#native-engine-calibrated-defaults). |
| `cubelet.scan_prune` | `on` | Whether the first batch of an `auto` scan stops rescoring early (see the [early stop](#native-engine-blocked-scan-and-error-bound-early-stop)); `off` rescores its whole pool. An explicit `iterative_scan = off`, `relaxed_order`, `strict_order` and what `auto` goes on with never stop early. |
| `cubelet.scan_fraction` | `0.0` (no override) | Overrides every native-engine index's IVF probe fraction (`nprobe / n_lists`) for scans in this session. Without it an unfiltered scan probes the index's own `nprobe`, calibrated at build ([defaults](#native-engine-calibrated-defaults)); filtered (mode-H) scans auto-ramp to `min(0.5, 16 / sqrt(n_lists))`, since in-loop filtering makes extra probed lists nearly free. That ramp is already `0.5` up to about 1,000 lists (1M rows), so for a scan with a pushed key `0.5` there changes nothing and only a higher value (up to `1.0`) probes more lists. `relaxed_order`, `strict_order` and what `auto` goes on with use `ceil(4 x sqrt(n_lists))` lists. |
| `cubelet.mode_l_threshold` | `0.01` | Estimated filter selectivity at or below which a filtered native-engine scan uses mode L (filter-first exact scan, recall 1.0) instead of mode H (IVF probe + in-loop filtering). |
| `cubelet.force_scan_mode` | `auto` | Forces every filtered native-engine scan's mode: `auto`, `l`, or `h`. |
| `cubelet.iterative_scan` | `auto` | `auto`, `off`, `relaxed_order` or `strict_order`: whether a `pg_cubelet`-AM index scan keeps fetching past its first batch while the executor still wants rows (a `WHERE` the index cannot push, or a `LIMIT` above the first batch). `auto`: the scan returns `off`'s first batch with the early stop and goes on as `relaxed_order` only if the executor asks for more. `off` stops after the first batch: the whole rescored pool. Prefer `relaxed_order` and re-sort its few rows in a CTE for an exact order; `strict_order` drops rows to keep the order, so it may return fewer rows and can rescore up to `cubelet.max_scan_tuples` rows for a handful. See [Iterative scan](#iterative-scan). |
| `cubelet.max_scan_tuples` | `20000` (min `1`) | Exact-rescored rows an iterative scan may fetch before it ends quietly (the first batch is never cut, a later slice is cut to what the cap leaves; the scan reads more lists only after rescoring the ones already probed, so from about 85,000 rows the default ends it first, see [Iterative scan](#iterative-scan)). |

`cubelet.worker_enabled`/`worker_naptime_ms`/`databases` only take effect with
`shared_preload_libraries = 'pg_cubelet'` — see the [README's quickstart](../README.md#quickstart).

### Native engine: RaBitQ codes

A native index stores each vector as a RaBitQ code (Gao and Long, SIGMOD 2024; implemented clean-room from the paper): one bit per dimension of the column padded up to a multiple of 64 and to at least 256 (`D`: 768 bits, 96 bytes, at 768 dimensions; 256 bits, 32 bytes, at 24 or 128), taken from the vector's offset to the centroid of its list after a seeded random rotation. A record is the code, three floats (`rnorm`, `dot`, `rc`: 12 bytes), the code's popcount (`pb`, 2 bytes) and the heap TID: 116 bytes at 768 dimensions, 125 with a filter column; 52 and 61 bytes up to 256 dimensions. The pages are on-disk format 3, page layout 3 (see [Index format version](#index-format-version)).

A `halfvec` column (pgvector 0.7.0 on) takes `halfvec_cosine_ops`, `halfvec_l2_ops` or `halfvec_ip_ops`. Every half is an `f32` exactly, so the index of a `halfvec` column is the index of a `vector` column holding the same values: same codes, same calibration, same answers. The build holds the halves at 2 bytes a component, half a `vector`'s ([build memory](#native-engine-probe-count-pool-and-storage-plain)). The rescore computes the exact distance in `f32` from those halves, as for `vector`; pgvector's own `halfvec` and `vector` operators can differ from it, and from each other, in the last bits, so a near-tie can rank the other way.

A scan rotates the query once, quantises it to 4 bits per coordinate once per probed list, and scores the records of a list a block at a time with table lookups over their codes (AVX-512, AVX2 or NEON, else scalar, chosen when the backend first scans; [blocked scan](#native-engine-blocked-scan-and-error-bound-early-stop)). The estimate is unbiased and comes with an error bound: the scan keeps the best `pool` records by estimated distance ([calibrated](#native-engine-calibrated-defaults) per index) and rescores them exactly (in the first batch of `auto`, best estimate first, stopping once the bound shows the rest cannot enter the top rows).

- **L2** estimates the squared distance from the list's centroid. For **inner product and cosine** each probed list uses whichever of `q - c` and `q` has the smaller norm, because the estimate's error scales with that norm. A cosine index encodes `x / |x|` and scores `q / |q|`.
- `seed` seeds the rotation as well as k-means; the same `(seed, data)` build the same pages at any `cubelet.build_parallelism`.
- A vector with a NaN or infinite component (pgvector stores none) is refused at build and at insert with an error (the build names the heap tuple). A finite one whose square overflows single precision (components near 1e20) is stored: its estimate is NaN, which ranks it last in the pool.
- **Minimum code width.** A column of fewer than 256 dimensions is zero-padded to 256 and gets a 256-bit code: 150 records to a list page. The estimator's error shrinks with the square root of the code width whatever the data's dimension, and the rotation spreads the padding over all 256 bits, so a short column ranks like a 256-d one. On a 64-bit code a pool of 300 over every list read recall@10 0.919 on a synthetic 64-d mixture (20,000 rows, 50 weakly separated blobs) and 0.870 on 24-d uniform data behind a 1-in-333 residual `WHERE`; with 256 bits it reads 1.000 and 0.925. Format 3 is unreleased, so the wider code needed no format bump.
- **Inner-product lists are partitioned by L2.** Inner product isn't a distance, so assigning rows by it lets the largest-norm centroid take most of the table on data with a common offset. An inner-product index clusters and assigns rows by L2 and ranks lists by inner product at query time.

### Native engine: blocked scan and error-bound early stop

**Blocks.** A list page stores its codes in blocks of 64, 32 or 16 records, byte-interleaved: one vector load reads the same byte of every record of a block. A 64-record block of 768-d codes is 6 KB, so a page holds one block, and a block of 1,024-d codes would not fit a page at all. The block is therefore the widest of 64, 32 and 16 records that fits the most records on a page. Block width, records a page, and records a page before blocks: 64 / 64 / 71 at 768 dimensions, 32 / 32 / 38 at 1,536, 16 / 48 / 55 at 1,024, 16 / 16 / 29 at 2,048, 32 / 150 / 163 at 256 and below. The last block of a page is zero-padded (`n_in_page` counts live records) and the code area starts on a cache line of the page buffer. VACUUM compacts a page and rebuilds its blocks, an insert rewrites the page. Indexes built before this layout are refused with `REINDEX` ([Index format version](#index-format-version)); a native index is about 10 % larger at 768 dimensions.

**Scan.** For each probed list the 4-bit query is expanded into one 16-entry table per four coordinates; the kernel then adds one table entry per nibble of a record's code, 16 to 64 records at a time. The sum is the integer the four AND+popcount passes gave, so estimates, keys and bounds are bit-identical to the one-record-at-a-time path (the build's calibration still uses that path). On one core it takes 2.0 (AVX-512), 2.7 (AVX2) and 2.4 (NEON) ns a record at 768 dimensions against 14.4, 20.5 and 7.4 ns (Ice Lake and M4 Max, `bench/vector/kernels`). The scan keeps the `pool` best candidates by estimate in a bounded buffer: once it is full, a block none of whose estimates beats its worst costs no candidate work. A pushed key (mode H) is tested per block from the stored filter values, and a block without a qualifying record is not scored.

**Early stop** (the first batch of `auto` only). The rescore walks the candidates best estimate first, 32 at a time, and keeps `tau`, the `k`-th best exact distance found so far. A candidate is fetched only if its bound is below `tau`; the walk ends when none of the rest is. The bound is the estimate moved by twice the estimator's own 1.9-sigma error (3.8 sigma): a candidate that belongs in the top rows is lost only if its estimate is off by more than that, about 7 in 100,000 under the estimator's error model. At the estimator's own bound, up to 16 % of the queries (1.9 % of all runs) on five synthetic sets (20,000 rows, pools of 100, 200 and 300) lost a neighbour of the unpruned pool's top 10; at 1.5 times it 3 of 9,000 runs did, at twice it none. `k` is a tenth of the pool, at least 10, so `rescore_multiplier = 10` still serves a `LIMIT 100`; the pool stays the cap. The walk goes on until at least `min(pool, 100)` rows are found (a candidate whose heap row is gone does not count), so a `LIMIT` up to 100 is filled as before. What is certified is the pool's top `k`: the ranks after it are the best of the rows the walk fetched, in exact order, not the pool's top (20,000 x 256-d inner product, 60 queries, `LIMIT 100`: other rows than the pool's top 100 on 59 queries at a pool of 200, 57 at 300 and 24 at 500).

The first batch of an `auto` scan returns the rows it rescored, sorted by exact distance. That is fewer than the pool when the bound allows, so a `LIMIT` above it, or a residual `WHERE` that discards some of the rows, leaves the executor asking for more, and `auto` goes on ([Iterative scan](#iterative-scan)). An explicit `iterative_scan = off` has nothing after its one batch, and the index cannot see a residual `WHERE`: it rescores the whole pool and returns every row of it (`SET cubelet.scan_prune = off` does the same for `auto`'s first batch). How much the walk saves depends on the data and grows with the pool: on four synthetic sets (20,000 rows, `LIMIT 10`) a pool of 300 rescored on average 100, 100, 99.7 and 48 % of its rows, a pool of 1,000 rescored 77, 71, 61 and 32 % (768-d cosine mixture, 200-d unnormalised cosine, 128-d unnormalised L2, 256-d inner product with a large offset). The calibrated pool of those sets is the 100-row floor, which is never pruned: the scan phase is where such an index gains. The pool is the cap in every case.

An explicit `off`, `relaxed_order` or `strict_order` scan never stops early, and neither does what `auto` goes on with: a batch that left candidates out would hand them over in a later batch, after rows that are farther (and `strict_order` would drop them), so every batch is rescored whole, as before. Only the first batch of `auto` stops early: it is `off`'s batch with the early stop, and the continuation takes up the rest. `strict_order` and the `max_scan_tuples` cap work on the rows rescored, as before.

`cubelet.last_scan_stats()` reports the scan phase of the last scan in the session: `scanned` (records scored: live, and passing a pushed key), `admitted` (those that entered the candidate buffer), `blocks_skipped` (blocks that gave it none), next to `rescored` (heap fetches). The three are zero for a flat or mode-L scan.

### Native engine: calibrated defaults

A clustered native index picks its default probe count and rescore pool when it is built, instead of carrying constants. `CREATE INDEX` and `REINDEX` search a fixed grid for the cheapest `(nprobe, pool)` whose recall@10 reaches `target_recall` (plus a safety offset, below), keep the pair and what it measured in the index, and say what they chose:

```
NOTICE:  pg_cubelet: calibrated for recall@10 0.95: probing 9 of 142 lists and rescoring 100 rows reached 0.970 on 200 sample queries (0.04 s)
```

All of it runs on the build's data, before the first page is written:

1. **Sample.** `min(200, 2 % of the rows)` rows of the table, seeded by the index's `seed`, at least 50 and fewer than 200 above a million rows (the exact pass below never costs more than 200 queries over a million rows), stand in for queries. A row is left out of its own search (leave one out): it is neither its own neighbour nor a candidate. With [`calibration_queries`](#native-engine-calibrated-defaults) the sample is instead up to 200 of your own queries, none left out.
2. **Truth.** The exact top 10 of every sample query over the table, by the distance the rescore uses (rows tied with the tenth count as neighbours), split across `cubelet.build_parallelism` workers. A build that holds a rounded copy (`precision = f8unit`, or `f16` on a `vector` column) ranks the truth on the table's exact rows instead, read by TID under the latest snapshot. A sample row is read from the table first (your own `calibration_queries` need not be). Then the copy's distances, widened by the largest rounding the build measured (the error norm for L2, the query norm times it for inner product, the angle for cosine, plus `f32`'s own rounding), keep every row that can be among the exact top 10; those rows are read, each once a round, and ranked exactly: about 50 a query on 768-d unit vectors at `f8unit`, more where neighbours crowd (about 1,100 on SIFT). A row that is dead (updated or deleted but not yet vacuumed, which a build still indexes) is no sample query: the build tries rows in a seeded random order, up to 16 times the sample, and takes the first live ones. Every dead row found, in the sample or among the candidates, is left out of the truth and of the engine's answers, and a NOTICE says how many (scans still read their entries until `VACUUM`, so recall may be below the calibrated figure). A query whose candidates lost a dead row can get a second round. With fewer than 50 live sample rows the build does not calibrate and says so in a NOTICE naming the `VACUUM` and `REINDEX`. If the candidates would pass the larger of one per table row and 65,536 (across queries), or a row's rounding has no bound (a near-zero vector at `f16` under cosine), the build reads every row by TID instead (slower, the same neighbours), and says so in a NOTICE before it starts. Whether it does is the same at every `cubelet.build_parallelism`. The NOTICEs for too few live rows, dead rows left out and every row read are WARNINGs in the `auto_maintain` worker, so the server log shows them at the default `log_min_messages`.
3. **Search.** Probe counts 8, 12, 16, 25, 37, 50, 75, 100, 150 and 200, then 300, 400, 600, 800, 1,200 and so on up to `n_lists`, and pools of 100, 200, 300, 500, 1,000 and 2,000 rows (the smallest is the `LIMIT` a scan's pool is sized for: a smaller one would underfill `LIMIT 100`). A pair costs `nprobe x rows per list + 100 x pool`: the codes scanned plus 100 per rescored row (a heap fetch and an exact distance cost 55 to 170 codes' worth on the box, `STORAGE PLAIN` to TOAST). Pairs are tried in increasing cost and the first one whose sample recall, less two standard errors, reaches `target_recall + 0.01` wins (the two standard errors: a fresh query set from the same distribution then misses the target about one time in forty; the 0.01 offset: the sample reads above queries from outside the table, see below). The offset is one constant for every data set and stops halfway to 1.0, so `target_recall = 0.99` asks for 0.995. If no pair reaches it, the cheapest that reaches `target_recall` itself wins. Each probe count is scanned once, with the scan's own estimator over the build's codes, and serves every pool: the rescore is exact, so recall at pool `P` is the share of the true neighbours among the `P` best estimates. A probe count that cannot cost less than the pair already held is not scanned.
4. **Refine.** The winner's probe count is bisected back toward the grid value below it (at most four more scans of the sample, each held to the same margin), so the default can sit between grid values: 14 lists rather than 16.

- **`target_recall`**: reloption, default `0.95`, `0.5` to `0.999` (a value outside is refused with SQLSTATE 22023). It applies at the next `CREATE INDEX` or `REINDEX`; `ALTER INDEX .. SET` alone changes nothing.
- **`calibration_queries`**: reloption, text, default empty: `'schema.table'` or `'schema.table(column)'`, a table, view or materialized view of real queries to calibrate on instead of rows of the indexed table (below); a foreign table is refused (a foreign server that does not answer would stall the build), and a view over the indexed table passes the check but calibrates on its own rows (do not). The schema is required (a build runs with a restricted `search_path`, which the functions a view calls see too); the column defaults to the one `vector` column of the indexed dimension (name it when several match or the column is a bare `vector`); identifiers fold to lower case unless double-quoted. Like `target_recall` it applies at the next `CREATE INDEX` or `REINDEX` (`ALTER INDEX .. SET (calibration_queries = '..')` alone changes nothing; `RESET` drops it). It is ignored by a flat index and a table below 500 rows, which are not calibrated (a NOTICE says so).
- **`cubelet.index_calibration(index)`**: one row: `nprobe` and `pool`, what an unfiltered scan uses by default; `calib_nprobe`, `calib_pool`, `calib_recall` (the sample's mean recall@10 at that pair; a table row is left out of its own search), `calib_samples`, `calib_reached` and `target_recall`, what the build measured; `queries_source`, what the sample was made of (`rows` of the table, `table` for a `calibration_queries` sample, `fallback` when that table could not be read at the last rebuild and rows were used; `NULL` when nothing was measured), `queries_count`, the queries drawn from the table (`calib_samples` when `queries_source` is `table`, else 0), `build_precision`, what the build held its rows as (`f32`, `f16` or `f8unit`, see [build precision](#native-engine-probe-count-pool-and-storage-plain); `NULL` for an index built before the option), and `calib_fallback`, what dead rows cost a rounded build's calibration: `too_few_live` (not calibrated, the fallback defaults apply until a `VACUUM` and `REINDEX`) or `dead_rows` (left out: recall may be below `calib_recall` until `VACUUM`; the value stays until the next rebuild), else `NULL`. Needs `SELECT` on the table; works on any `pg_cubelet` index.

```sql
SELECT * FROM cubelet.index_calibration('items_idx');
--  nprobe | pool | calib_nprobe | calib_pool | calib_recall | calib_samples | target_recall | calib_reached | queries_source | queries_count | build_precision | calib_fallback
--       9 |  100 |            9 |        100 |         0.97 |           200 |          0.95 | t             | rows           |             0 | f32             |
```

- **Calibrating on real queries.** `calibration_queries` names a table (or view) of query vectors, embedded with the model of the indexed column and never the queries you evaluate recall with. A build draws up to 200 distinct queries (equal vectors count once; seeded by `seed`; a table below 200 is used whole; at least 50, the floor of the row sample), takes the exact top 10 of each over the whole indexed table with nothing left out (so the queries must not be rows of that table: naming it is refused), and runs the search, offset and refinement above unchanged. On wiki_dpr 1M x 768-d (six builds, seeds 42, 1, 2, 3, 4 and 5; fresh recall@10 on 500 held-out queries): calibrated on rows 0.913 to 0.958, two of six below 0.95 and the sample reading 0.021 above the fresh recall (median); calibrated on 200 held-out vectors 0.965 to 0.981, six of six, the sample 0.005 above (median), at 15 to 22 probed lists instead of 8 to 14.

  ```sql
  CREATE INDEX items_idx ON items USING cubelet (embedding vector_l2_ops)
      WITH (calibration_queries = 'public.real_queries');
  -- NOTICE:  pg_cubelet: calibrated for recall@10 0.95: probing 15 of 1000 lists and rescoring 100 rows reached 0.972 on 200 queries of public.real_queries (1.46 s)
  ```

  The table is read as the owner of the indexed table, whoever runs the statement (row-level security applies to that role): it needs `USAGE` on the schema and `SELECT` on the column, and a superuser's `REINDEX`, `cubelet.reindex_native_indexes()` and the maintenance worker check the owner's privileges first, so they never read a table the owner cannot. It is read at `CREATE INDEX` and at every rebuild of a clustered index (`REINDEX`, `VACUUM FULL`, `CLUSTER`), under a share lock taken without waiting (a lock its indexes or TOAST need is waited for 2 s at most) and given back when the read ends. The read sorts every row of the table, so a table or view of more than 100,000 rows is refused (the planner's estimate, or a count when there is none: a table never vacuumed or analyzed, a partitioned table, a view): name a view over a sample. It runs in a subtransaction, so the build drops out of `pg_stat_progress_create_index` once the queries are read. A table that cannot be used at `CREATE INDEX` is an ERROR that names the problem (the table, the column, a column that is not a `vector` of the indexed dimension, two candidate columns, fewer than 50 distinct queries, a query of another dimension, a missing privilege, a table another transaction holds exclusively; [errors](#errors); `ALTER TABLE .. ALTER COLUMN .. TYPE` on the indexed column re-creates the index like `CREATE INDEX`, so an unusable table fails it too). At a rebuild the same problems are a WARNING and the build calibrates on table rows, so a dropped, renamed, emptied or unreadable table never fails a `REINDEX` or the worker; `queries_source` reads `fallback` until a rebuild finds the table again. `pg_dump` writes the option into the `CREATE INDEX`, which a restore runs before it restores GRANTs and refreshes materialized views, so a restore fails that build when the owner of the indexed table reads the queries through a GRANT or the queries are a materialized view; a parallel `pg_restore -j` can also build the index before the queries table is loaded (it does not know the dependency), which fails on too few queries. Restore without `-j` when the queries are a table (or a view over tables) the indexed table's owner owns, in `public` or a schema that role owns; otherwise create the index after the restore.
- **Nothing to calibrate.** A flat index (a table below `small_n_threshold`) scans every row and reports `NULL`s. A clustered index on a table of fewer than 500 rows is not calibrated (a sample of 50 would be a tenth of it): it keeps the fallback defaults, `ceil(4 x sqrt(n_lists))` lists and 1,000 rows, `calib_samples` is `0` and `nprobe` and `pool` show them. An index of an older format is offline until `REINDEX` and reports `NULL`s too.
- **A target out of reach.** If no pair reaches the target (offset or not), the build keeps the cheapest pair within 0.005 of the best recall it saw, `calib_reached` is `false` and the NOTICE says so. Data with no cluster structure at the index's list count, or a `rescore_multiplier` that pins the pool too low, can do this; the best pair can then be a near-exhaustive scan (300,000 uniform 768-d vectors: all 548 lists and a pool of 2,000, recall 0.928), so lower `target_recall` to trade recall for speed.
- **Overrides.** A `rescore_multiplier` reloption (default `0`: calibrate) pins the pool in rows (`x 100`); the build then calibrates the probe count for that pool. `cubelet.scan_fraction` and `cubelet.rescore_multiplier` win over the index on every scan path, per session (the planner's cost estimate leaves them out).
- **Not calibrated: the fallback.** A scan with a pushed key (mode H) rescores the fallback pool of 1,000 rows unless a pool is pinned, and an iterative scan (`relaxed_order`, `strict_order`, and `auto` once it goes on past its first batch) probes the fallback list count: see [below](#native-engine-probe-count-pool-and-storage-plain).
- **What the sample cannot know.** By default calibration uses rows of the table as its queries, so it measures queries that look like the rows, and a query set unlike the data (question embeddings against passage embeddings, a few busy tenants) can land below the target. On the box, rows of wiki_dpr passages read 0.01 to 0.04 above held-out queries (0.06 at eight of 1,000 lists); the 0.01 offset covers a part of that, not all. Calibrate on a sample of the real queries with `calibration_queries` (next bullet), or measure recall@10 of real queries against the exact answers, sweep `cubelet.scan_fraction` and `cubelet.rescore_multiplier` with `SET`, and pin the pool with `ALTER INDEX .. SET (rescore_multiplier = N)` and a `REINDEX` (the probe count is then calibrated for it), or raise `target_recall`. The target is recall@10, and the calibrated pool is often the 100-row minimum: a `LIMIT 100` needs a bigger one (`rescore_multiplier = 10`, [below](#native-engine-probe-count-pool-and-storage-plain)). Rows inserted after the build do not recalibrate it; when `cubelet.index_drift` says the data has moved, a `REINDEX` does (so does scheduled maintenance).
- **Cost.** 200 sample queries over the table, one distance per row each (fewer queries above a million rows: `200 x rows` is capped at 2e8), plus a scan per probe count tried and up to four more to refine. On an Apple M4 Max (release build, eight workers, 768 dimensions): 0.04 s at 20,000 rows, 0.5 s at 300,000 and 1.7 s at 1,000,000, where the k-means takes 5.6 s and the assignment and encoding about 45 s of CPU. A target out of reach scans every probe count and costs a little more (0.6 s at 300,000 rows of uniform vectors).
- **Minimum code width.** See [RaBitQ codes](#native-engine-rabitq-codes).

### Native engine: probe count, pool and `STORAGE PLAIN`

An unfiltered native scan ranks the index's centroids, probes the `nprobe` nearest lists, keeps the best `pool` rows by estimated distance ([RaBitQ codes](#native-engine-rabitq-codes)) and rescores those exactly from the heap: all of them under `iterative_scan = off`, best estimate first and stopping as soon as the estimator's bound shows the rest cannot enter the top rows in the first batch of `auto` ([early stop](#native-engine-blocked-scan-and-error-bound-early-stop)); the pool is the most either rescores. Both numbers are the index's [calibrated defaults](#native-engine-calibrated-defaults); where nothing was calibrated they are the fallback defaults (`ceil(4 x sqrt(n_lists))` lists, 127 at 1,000 lists, and 1,000 rows). A pool pinned by the `rescore_multiplier` reloption is `rescore_multiplier x 100` rows.

Which scans use them:

- **Unfiltered scans** (`cubelet.iterative_scan = off`, and the first batch of `auto`): both numbers as stored.
- **Filtered scans, mode H (a pushed key):** the pool is the fallback, 1,000 rows, unless the reloption pins one, whatever the calibration found: the key runs inside the scan loop, so the pool is cut over candidates that all passed it, and a pool tuned for unfiltered recall@10 is too small there. On the box (1M x 768d wiki_dpr) a 300-row pool took a scan with a residual `WHERE` and `iterative_scan = off` from recall 0.751 to 0.281 behind a 1 % key (3.1 rows of 10 returned), and `relaxed_order` lost 0.02 to 0.05. The lists come from the ramp in the `cubelet.scan_fraction` row above, which calibration does not touch.
- **Iterative scans** (`relaxed_order`, `strict_order`, and `auto` past its first batch): the fallback probe count, `ceil(4 x sqrt(n_lists))` lists, and the index's pool. The residual `WHERE` runs after the pool is cut and the candidates of the first lists decide which rows come back, so fewer lists cost recall: `LIMIT 100` behind a residual that passes 10 % of the rows gave recall@100 0.632 at 48 lists and 0.529 at 25 on a synthetic 20,000-row mixture. The pool does not matter there (0.636 at 1,000 rows), because the scan keeps rescoring until the executor has its rows. The first batch of `relaxed_order` or `strict_order` is `off`'s only when both probe the same lists, so set `cubelet.scan_fraction` for an identical one; the first batch of `auto` always is `off`'s.
- `cubelet.scan_fraction` and `cubelet.rescore_multiplier` win on every scan path (the planner's cost estimate leaves them out).

Calibration targets recall@10 and the pool does not follow the `LIMIT` (none reaches an index access method), so a larger `LIMIT` gets less over-fetch: a calibrated pool is often the 100-row minimum, which leaves a `LIMIT 100` no over-fetch at all (on the box a pool of 300 read recall@100 0.842 and a pool of 1,000 read 0.956). For `LIMIT 100` workloads set `rescore_multiplier = 10`.

**`STORAGE PLAIN` for the vector column.** pgvector declares `vector` `STORAGE EXTERNAL`: a 768-d vector (3,080 bytes) lives in the TOAST table, and each rescored row costs about 5 buffer accesses (heap 0.7, TOAST heap 1.05, TOAST index 3.15) and a detoast, 3.9 ms of the 11.45 ms default query on the box. With the column `STORAGE PLAIN` the vector sits in the heap tuple: fetching 200 rows took 0.62 ms against 1.1 to 1.3 ms, and the native query at pool 200 and 20 lists fell from 2.96 to 2.29 ms (box, pg_pinecone 0.9.0 library). `CREATE INDEX` and `cubelet.create_index(..)` print a NOTICE with the statement when the column is `EXTERNAL` or `EXTENDED`, the vector is wide enough to be moved out of line (over 500 dimensions) and a PLAIN row would fit a page. They never change the column.

```sql
ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN;   -- new rows
VACUUM FULL items;                                            -- existing rows; ACCESS EXCLUSIVE, rebuilds the index
CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(768) STORAGE PLAIN);   -- or from the start
```

`UPDATE items SET embedding = embedding` leaves the rows out of line (it keeps the TOAST pointer). A PLAIN row must fit one 8 KB page: a `vector(d)` is `4d + 8` bytes, so about 2,030 dimensions beside a `bigint` id and fewer beside other wide columns (the insert then fails with `row is too big`); the notice stays quiet from 1,998 dimensions, and 3,072-d vectors cannot be PLAIN. Below about 500 dimensions the vector is inline anyway.

**Build memory.** `CREATE INDEX` or `REINDEX` holds every row in the backend until its pages are written: its vector (`4 x dimensions` bytes, `2 x dimensions` for a `halfvec` column), its code and its bookkeeping, 3,204 bytes at 768 dimensions (3.2 GB a million rows; 1,668 bytes for `halfvec`), and an allocation failure kills the build. When that passes half the memory available to Postgres beyond `shared_buffers` (available: the smaller of physical memory and the cgroup limit, v1 or v2), or `maintenance_work_mem` if larger (never more than what `shared_buffers` leaves), the build moves the vectors to a temporary file and reads them back from it (`temp_tablespaces` and `temp_file_limit` apply; the file is about `4 x dimensions` bytes a row, `2 x dimensions` for `halfvec` or `precision = f16`, `dimensions` for `f8unit`); the rest stays in memory, 132 bytes a row at 768 dimensions, and the k-means sample is read back into memory too (up to 100,000 vectors; a `halfvec` build copies it as halves, 2 bytes a component, even without spilling). The index is the same either way. If what stays in memory, with that sample, passes the budget as well, the build prints a NOTICE once and goes on. A build whose file cannot fit `temp_file_limit`, by the planner's estimate of the table's rows (or the rows read so far, if more), does not spill: it keeps its rows and its NOTICE names the setting. A spill the limit stops anyway (the estimate was low) is `53400`, one a full disk stops `53100`, each with a hint. Linux only: elsewhere the build cannot read the machine's memory and neither spills nor says anything, as when `shared_buffers` leaves no memory. With `client_min_messages = debug1` the build logs when it spills, and each phase's wall time and, on Linux, the backend's `RssAnon` at the phase's end and its peak.

**Build precision.** The `precision` reloption sets what a build holds each row as: `f32` (default: the column's own, `f32`s or a `halfvec`'s halves), `f16` (halves, rounded to nearest: 2 bytes a component) or `f8unit` (one byte a component, an 8-bit UNORM over [-1, 1]: 0.0078 a step, and no code for 0, which is held as +1/255, the same small bias in every row); another value is refused with SQLSTATE 22023. It applies at the next `CREATE INDEX` or `REINDEX`, in memory, in the temporary file and in the k-means sample, so at 768 dimensions a row holds 1,668 bytes at `f16` and 900 at `f8unit`, against 3,204. Only the build's copy is rounded: the table keeps the exact vector and the rescore reads it, so the centroids and codes are computed from the rounded rows, calibration ranks its truth on the table's exact rows ([calibrated defaults](#native-engine-calibrated-defaults), step 2), and the answers stay exact. On normalized 768-d and SIFT vectors (cosine, 500 queries), `f16` and `f8unit` builds measured the recall@10 of an `f32` build: within 0.0012 with every list probed and a 100-row pool, and within the run's noise (about 0.01, either way) at the calibrated defaults and at 5% to 10% of the lists. `f8unit` is for unit vectors: a row whose norm differs from 1 by more than 0.001, or with a component outside [-1, 1], is refused with SQLSTATE 22003 rather than clipped or quantized to a few codes (this holds for cosine indexes too: store `l2_normalize`d vectors), as is a component past `f16`'s ±65504 at `f16`, rather than made infinite. A dead version the build still indexes (one an older snapshot can see, such as the old row the HINT's `UPDATE` replaced) is clipped instead: no scan returns it. Inserts are checked the same way, against the stricter of the precision the index was built with and its current `precision`, so a later rebuild (`REINDEX`, `VACUUM FULL`, `CLUSTER`, or the `auto_maintain` worker's) never meets a row inserted since that it would refuse. `ALTER INDEX .. SET (precision = ..)` applies at the next rebuild and does not check the rows already in the table: a row that precision refuses fails that rebuild. The index records its precision in its metapage (a byte no build writes is a corrupt index, SQLSTATE XX002), and `cubelet.index_calibration` shows it (`build_precision`).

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
| `strict_order` | As `relaxed_order`, dropping a row closer than the last one returned. |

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

Mode-L and flat scans already return every qualifying row and ignore the setting. `cubelet.last_scan_stats()`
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

> **Warning: a DML grant on `cubelet.index_maintenance` bypasses the ownership check.** The check lives
> in the function, not in the table it writes. A role that can `INSERT` there schedules a `REINDEX` of
> any index, which the background worker runs `SET ROLE` to the table's owner. Grant it only to roles
> you would trust with `schedule_maintenance` on every table.

A scheduled maintenance `REINDEX` runs `SET ROLE` to the table's *current* owner, who needs `USAGE` on
the index's schema (and on the schema and table of its `calibration_queries`, if set).

## Functions

All live in schema `cubelet`.

| Function | What it does |
|---|---|
| `create_index(tbl, col, metric, index_name, filter_column)` | `CREATE INDEX ... USING cubelet` in one call; see [below](#create_index) |
| `index_drift(idx)` | `(inserted_since_build, total, drift_fraction)`: how far inserts have moved the index from its build |
| `schedule_maintenance(idx, drift_threshold => 0.2)` | Lets the background worker `REINDEX` the index once `drift_fraction` reaches the threshold (with `cubelet.auto_maintain` on); owner only, see [Privileges](#privileges). Re-running it updates the threshold and clears a park |
| `maintenance_status()` | One row per scheduled index: threshold, a fresh drift read, `queue_parked`, `last_error`, `last_maintained_at` |
| `index_format(idx)` | `(format_version, readable)` of any `pg_cubelet` index, without raising on an old or unservable one; see [Index format version](#index-format-version) |
| `reindex_native_indexes(dry_run => false)` | `REINDEX`es every index of an older format whose table the caller owns; see [Index format version](#index-format-version) |
| `index_calibration(idx)` | The probe count and pool a scan uses, what the build measured and what its sample was made of, the build's precision (`build_precision`) and what dead rows cost the calibration (`calib_fallback`); `NULL`s and zero counts for a flat or old index, apart from a flat index's `build_precision`. Needs `SELECT` on the table; see [Calibrated defaults](#native-engine-calibrated-defaults) |
| `last_scan_mode()` / `last_scan_stats()` | This session's last scan: its path (`flat`, `h`, `l`) and its batch and scan counters; see [Iterative scan](#iterative-scan) |
| `doctor()` | One row per install check; see [below](#cubeletdoctor) |
| `worker_version()` | `(compiled, installed, idle)` of the background worker's version guard; any role, see [Limits](#limits) |

`index_drift`, `schedule_maintenance` and `maintenance_status()` answer for an index of an older format
with a WARNING.

### `create_index`

```sql
cubelet.create_index(tbl regclass, col text, metric text DEFAULT 'cosine',
                      index_name text DEFAULT NULL, filter_column text DEFAULT NULL)
```

Runs `CREATE INDEX <index_name> ON tbl USING cubelet (col <opclass>[, filter_column])` as the caller:
`metric` picks the operator class (`cosine`: `vector_cosine_ops`, `l2`: `vector_l2_ops`, `ip`:
`vector_ip_ops`; `halfvec_..._ops` on a `halfvec` column), `index_name` defaults to `<table>_<col>_cubelet_idx` (cut to 63 bytes), and
`filter_column` (`smallint`, `integer`, `bigint`, `text` or `varchar` with a deterministic collation) is
the one equality key a scan pushes down. A plain `CREATE INDEX ... USING cubelet` does the same and
takes the reloptions too.

### Index format version

An access-method index records its on-disk format in its metapage. pg_cubelet writes format 3 (RaBitQ codes)
with page layout 3, and `cubelet.index_format(idx)` returns `(format_version, readable)`. `ALTER EXTENSION
pg_cubelet UPDATE` rewrites no index. pg_cubelet has written no other format; the refusals below guard the next
format change:

- **An index of an older format or page layout** is **offline until `REINDEX`**, from the restart on. The
  planner walks away from it (one WARNING per backend and index); a scan, forced or chosen, and every
  `INSERT` into its table raise SQLSTATE 55000, `pg_cubelet index '...' has format version N (this build
  reads 3): REINDEX it` (`... has format version 3 with page layout N (this build reads layout 3): REINDEX
  it` for an older layout); `VACUUM` skips it with a WARNING and completes; `index_drift`,
  `schedule_maintenance` and `maintenance_status()` still answer, with a WARNING. `index_format` never
  raises: it answers `readable = false`. The layout is the second byte of the format word, so the layout
  changes of a format that has not shipped need no new format number.
- **`cubelet.reindex_native_indexes(dry_run => false)`** runs the `REINDEX INDEX` of each index of an
  older format or page layout whose table the caller owns (a superuser: all) and returns `(index_name, outcome)` for each: `rebuilt`,
  or `skipped` if the index was dropped or renamed since the listing (a rebuild takes minutes, so one can
  be; any other error aborts the call); `dry_run => true` only lists them, outcome `stale`. A second call
  returns no rows. A plain, blocking REINDEX per index: about
  4 minutes per million 768-d rows. The call is one transaction, so every rebuilt index stays locked until
  it returns; to release each lock as its rebuild ends, run the statements one by one (in `psql`:
  `SELECT format('REINDEX INDEX %s', index_name) FROM cubelet.reindex_native_indexes(true) \gexec`).
- **A newer format** (a downgrade after a newer release built it) fails every scan, insert, `VACUUM` of dead
  rows, `index_drift`, `schedule_maintenance` and `maintenance_status()` with SQLSTATE 55000, `... (this
  build reads up to 3): REINDEX it`; `index_format` still answers (`readable = false`; `format_version` is
  `NULL` for a block 0 it does not know), and `REINDEX` repairs it.
- **An index of an older metapage layout tag** (none yet: a later layout change lists the tag it replaces)
  is treated like one of an older format, without reading any other field of it: `pg_cubelet index '...'
  has older metapage layout N (this build reads 4): REINDEX it`; `index_drift` and `maintenance_status()`
  report its counts as `NULL` and its `drift_fraction` as 1, so scheduled maintenance rebuilds it in its
  next round, and so does `reindex_native_indexes()`.
- **A block 0 of no known layout** (pg_pinecone's tags 2 and 3, or a corrupt one) fails every scan and
  insert with SQLSTATE 55000,
  `pg_cubelet: index metapage has unknown version N`; `index_format` answers `(NULL, false)` and `REINDEX`
  repairs it.

## `cubelet.doctor()`

`cubelet.doctor()` is the one-call install check: one row per check, `check_name`, `status` (`ok`,
`warn` or `fail`), `detail` and a `hint` with the fix (`NULL` when `ok`). It makes no network request.

| `check_name` | Looks at | Not `ok` when |
|---|---|---|
| `version` | the loaded library against `pg_extension.extversion` | `warn`: they differ (the restart came without `ALTER EXTENSION UPDATE`), or the catalog version is unreadable |
| `shared_preload_libraries` | whether it names `pg_cubelet` | `warn`: it does not while scheduled maintenance needs the worker, or the role may not read the setting |
| `pgvector` | `CREATE EXTENSION vector` in this database | `fail`: not installed |
| `operator_classes` | the access method's operator classes for pgvector's `vector`, and for `halfvec` where pgvector has it | `fail`: a `vector` one is missing (the hint names `cubelet._install_opclasses()`, or `CREATE EXTENSION vector` first); `warn`: only `halfvec` ones are, as when the opclasses could not be added as pgvector gained `halfvec` (`ALTER EXTENSION vector UPDATE` adds them) |
| `index_format` | every `pg_cubelet` index's block 0 | `fail`: an index of another format or page layout (or a block 0 this build does not know), offline until `REINDEX`; `warn`: an index locked by a running `REINDEX` or DDL, not checked |
| `calibration` | whether dead rows left a valid clustered index uncalibrated (`calib_fallback = too_few_live`) | `warn`: the last build of an index found too few live rows to calibrate; `VACUUM` its table and `REINDEX` it; or the role cannot `SELECT` from an index's table, not checked |
| `worker` | the launcher | `warn`: not running (`cubelet.worker_enabled` off, not preloaded, or down) while `cubelet.auto_maintain` is on and an index is scheduled |
| `maintenance` | `cubelet.index_maintenance` | `fail`: a schedule is parked; `warn`: the role cannot read the table |
| `cpu_paths` | the SIMD paths this backend runs: the scan kernel, the exact distances (list ranking, rescore, exact scans, inserts, calibration, k-means' norms), k-means' assignment tile, the `f16` conversion (`halfvec` rows and `precision = f16`'s rounding) and the `f8unit` one; and on x86_64 the features the build assumes and those the paths check at runtime (NEON is the aarch64 baseline) | `warn`: a path disagreed with the scalar one on its first-use check in this process and is not used (the next narrower path serves, scalar at worst), or a path takes the slower scalar code because the CPU (or VM) lacks its features (named per path: AVX, AVX2, FMA, F16C on x86_64) or, with them present, for a bug; the answers are the same either way. A library assumes every feature its build target enables, and the compiler may use them anywhere: on a CPU without one it crashes Postgres (SIGILL) instead of falling back, and preloaded, the server may not start. The Docker image's x86-64-v3 build assumes SSE4.2, POPCNT, AVX, AVX2, FMA, F16C and more (BMI2, MOVBE, ...), and checks AVX-512F, AVX-512BW and AVX-512 VPOPCNTDQ at runtime; an x86-64-v4 build also assumes AVX-512F and AVX-512BW |

The function runs as the caller and does not raise for what a role cannot see: that is a `warn`.

## Errors

Every error carries a SQLSTATE and, where there is a next step, a HINT line with the SQL to run. The message prefix is stable; the HINT column is what the server sends. When one row lists several codes, they follow the messages in order. A WARNING or NOTICE has no SQLSTATE of its own (`-`).

| SQLSTATE | Message starts with | Cause | HINT |
|---|---|---|---|
| 55000 | `pg_cubelet index '...' has format version N (this build reads up to M): REINDEX it` | An index a newer release built, after a downgrade. | `REINDEX INDEX ...`; see [Index format version](#index-format-version). |
| 55000 | `pg_cubelet index '...' has format version N (this build reads M): REINDEX it` (an error on a scan or `INSERT`, a WARNING from the planner, `VACUUM` and the maintenance readers; for a format-3 index of an older page layout `... has format version 3 with page layout N (this build reads layout 3): REINDEX it`) | An index of an older format or page layout (none yet: pg_cubelet has written only format 3, layout 3): offline until rebuilt. | `SELECT cubelet.reindex_native_indexes()`, or `REINDEX INDEX ...`; see [Index format version](#index-format-version). |
| 22000 | `pg_cubelet: the vector at heap tuple (b,o) has a non-finite value` / `cannot index a vector with a non-finite value` | A native build or insert met a vector with a NaN or infinite component (pgvector stores none; a scan errors the same way for such a query). | Fix or delete the row. |
| 22000 | `pg_cubelet: heap tuple (b,o) of ... has vector dimension N, the index M` | A scan's heap fetch met a row whose vector has another dimension than the index: a corrupt row, since the column's `vector(n)` forbids it. `REINDEX` cannot fix it. | `inspect the row (its ctid as of this statement; an update since moves it): SELECT * FROM ... WHERE ctid = '(b,o)'`; fix or delete it. A row updated since has another ctid: find it by its key, or run the failing query again for the current one. |
| 22000 | `pg_cubelet: the vector ... is malformed: dimension N in M payload bytes` | A `vector` value whose dimension its length does not hold: corrupt data, or another type's value. Names the heap tuple, the query vector or the inserted vector. | Fix or delete the row the message names; pass the query as a `vector`. |
| 22003 | `pg_cubelet: the vector at heap tuple (b,o)` / `a vector written during the REPACK` / `the inserted vector has component N = X, outside the [-1, 1] that precision = f8unit holds` (or `+-65504` for `f16`), or `has norm N, not the unit length that precision = f8unit holds` | A build of, or an insert into, an index with `precision = f8unit` met a vector that is not a unit vector, or with `f16` a component past the half range. | The HINT names the SQL: store normalized vectors (`l2_normalize`: an `UPDATE` of the table for a build, in the statement itself for an insert), or give the index the next wider precision (`f16`, `f32` for `f16`): for a failed `CREATE INDEX` (or an insert in its transaction) the statement again with it; if the table was also truncated or rewritten in that transaction, that or, for an `ALTER TABLE` rebuild, `ALTER INDEX .. SET (precision = ..)` before the `ALTER TABLE`; for a partition's index, the `CREATE INDEX` on the partitioned table (or the partition's own, before an `ATTACH PARTITION`; for an `ALTER TABLE`, drop the partitioned index first and create it again after); else `ALTER INDEX .. SET (precision = ..)` and `REINDEX INDEX ..`, `CONCURRENTLY` if the build was, after dropping the `_ccnew` copy a failed `REINDEX CONCURRENTLY` left (such a leftover, `_ccnew` or `_ccold`, that refuses an insert is only dropped). An insert refused only by the precision the index was built with, when its `precision` was since widened (the message says `as built`), names the `REINDEX INDEX ..` that applies it. |
| 22004 | `<function>: <arg> must not be NULL` / `<arg>[N] is NULL` | A required argument (or array element) was `NULL`. | Pass a non-`NULL` value, or omit the argument to use its default. |
| 22023, 0A000 | `pg_cubelet: the pg_cubelet access method supports one vector column plus at most one filter column` | `CREATE INDEX ... USING cubelet` named more than one filter column, or an expression. | Index one vector column, optionally with one plain filter column. |
| 42804 | `pg_cubelet: column "..." of ... has type ..., not vector or halfvec` | The indexed column isn't `vector` or `halfvec`. | Index a `vector` or `halfvec` column. |
| 53100 / 53400 | `pg_cubelet: the build's temporary file of vectors stopped: ...` | A build past its memory budget moved its vectors to a temporary file, and a full disk (53100) or `temp_file_limit` (53400) stopped it; the message ends with Postgres's reason. | 53100: free disk space or `SET temp_tablespaces` to a larger disk; 53400: `SET temp_file_limit = -1` (superuser) or larger. Then run the `CREATE INDEX` or `REINDEX` again. |
| 54000 | `pg_cubelet: an index supports at most N dimensions (a centroid must fit one ...-byte page)` | The vector column is wider than the native engine's page-format-derived cap. | Reduce the dimension (pgvector's hnsw stops at 2,000 dimensions too). |
| 22023 | `unrecognized parameter "k_bits"` | `CREATE INDEX ... USING cubelet WITH (k_bits = ...)`: pg_pinecone's `k_bits` reloption is gone. | Drop `k_bits` from the `WITH` clause. |
| 22023 | `value ... out of bounds for option "target_recall"` | `target_recall` outside 0.5 to 0.999, at `CREATE INDEX` or `ALTER INDEX .. SET`. | Pass a value in range; see [Calibrated defaults](#native-engine-calibrated-defaults). |
| 22023 | `unrecognized parameter "mode"` | `CREATE INDEX ... USING cubelet WITH (mode = ...)`: pg_pinecone's `mode` reloption is gone. | Drop `mode` from the `WITH` clause. |
| see cause | `pg_cubelet: calibration_queries: ...` (SQLSTATE 22023 for a name that is not `schema.table` or `schema.table(column)` or a table with fewer than 50 distinct queries, 42P01 no such table, 42703 no such or no `vector` column (`halfvec` for a `halfvec` index), 42804 a column that is not of the indexed type and dimension or a query of another dimension, 42702 two candidate columns, 42809 not a table or view, or a foreign table, 42501 the owner of the indexed table cannot read it, 55P03 the table is locked, 22000 a non-finite value) | `CREATE INDEX .. WITH (calibration_queries = ..)`, or `ALTER INDEX .. SET` for the name's shape. At a rebuild the same problems are a WARNING (`calibrating on table rows instead`) and `queries_source` reads `fallback`; an error raised while reading (a view's function) is reported by its SQLSTATE, its text in the server log. | Name `schema.table` or `schema.table(column)` of 50 or more queries of the indexed dimension that the owner of the indexed table can `SELECT`; `ALTER INDEX .. RESET (calibration_queries)` drops the setting; see [Calibrated defaults](#native-engine-calibrated-defaults). |
| - | `pg_cubelet worker ... idle: extension is ... — restart Postgres to load the new worker` (WARNING, once per database and change) | The preloaded library and the installed extension differ, between an upgrade's restart and its `ALTER EXTENSION pg_cubelet UPDATE` (or after an update that came before the restart): the worker skips every round, so no scheduled maintenance runs. | Run the update if `compiled` is newer, restart if it is older (`cubelet.worker_version()`); see the [runbook](runbook.md#after-alter-extension-pg_cubelet-update). |
| 22023 / 42703 / 42804 / 42804 | `cubelet.create_index: metric '...' is not supported` / `column "..." not found` / `... has type ..., not vector or halfvec` / `filter column "..." of ... has type ...` | A metric other than `cosine`, `l2` or `ip`, or a column that is missing, not a `vector` or `halfvec`, or (the filter column) not `smallint`, `integer`, `bigint`, `text` or `varchar`. | Fix the argument. |
| 42704 | `cubelet.create_index: operator class ... for cubelet does not exist` | The column's opclass is missing, as when pgvector gained `halfvec` but installing its opclasses failed. | `SELECT cubelet._install_opclasses()` as a superuser; `cubelet.doctor()` lists what is missing. |

## Limits

- **The planner prices a constant key by its selectivity.** For `WHERE col = <constant>` on a
  native index, `amcostestimate` reads the stats sketch the scan reads and prices the mode the scan
  will pick: mode L (at or below `cubelet.mode_l_threshold`) as every list page plus a heap fetch per
  estimated match, mode H as the 1,000-row pool (the pinned `rescore_multiplier`, if any) over the
  ramped lists; the index selectivity is the estimate. So a mode-L key that matches many rows of wide
  (TOASTed) vectors goes to the sequential scan. A key the planner cannot see, a `$1` in a generic
  plan, keeps the mode-H price. `SET cubelet.am_enabled = off` still steers a query away.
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
  the same definition ([runbook](runbook.md#index-maintenance)). To list every row for that, a flat index (below
  `small_n_threshold`) stores a record per row, as a clustered one does (116 bytes at 768
  dimensions), though its scan still reads the heap.
- **A native-engine index caps vector dimension at whatever fits one centroid directory entry per
  page** (page-format-derived, similar order of magnitude to pgvector's own `ivfflat` cap) —
  enforced with a clear error at `CREATE INDEX`/`REINDEX` time, regardless of table size.
- **A composite index takes at most one filter column** (`smallint`, `integer`, `bigint`, `text`
  or `varchar` with a deterministic collation): `cubelet.create_index(..., filter_column => 'col')`,
  or `CREATE INDEX ... USING cubelet (col opclass, filter_col)`. A scan pushes `WHERE filter_col = v`
  into the list scan, compared per record (no bitmap); every other qual runs after the index returns a
  batch (see [Iterative scan](#iterative-scan)).
