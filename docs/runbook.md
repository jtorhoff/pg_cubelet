# Operator runbook

Running pg_cubelet's `cubelet` index access method: the install check, the background worker,
index maintenance, and upgrades.

## Start here: `cubelet.doctor()`

`cubelet.doctor()` walks a new install or a broken one in one call: one row per
[check](reference.md#cubeletdoctor), each `ok`, `warn` or `fail` with a `hint`. It makes no network
request.

```sql
SELECT check_name, status, detail, hint FROM cubelet.doctor() WHERE status <> 'ok';
```

The [reference](reference.md#cubeletdoctor) lists what each check looks at.

## Scheduled maintenance does not run

The background worker looks after the scheduled indexes, and schedules a flat index that has outgrown its
threshold; it does nothing else. So it matters only while an index is scheduled or a flat index waits to
be (grown to twice its threshold, its table's statistics showing the threshold's worth of vectors), and
`cubelet.auto_maintain` is on (the default) ([Index maintenance](#index-maintenance)).
**Symptom**: a scheduled index has grown past a size of `cubelet.auto_rebuild_at` and to twice the rows of its
last build, by its table's statistics too, is no larger than twice the largest size, has a threshold below
`'infinity'`, and is not rebuilt; or `cubelet.maintenance_status()` shows one whose `debt` stands still though
it is searched and its `overread` is at least 0.05 (0.10 where the tests ran on table rows), or whose `overread`
stays NULL (it cannot be tested: the server log says why), or `cubelet.doctor()` warns on `worker` or
`maintenance` (`track_counts` off: no search is counted). (A scheduled flat index that has not grown to twice
its threshold is no symptom: the worker rebuilds it only into lists, see [Index
maintenance](#index-maintenance). Nor is one whose `debt` is past its threshold: the worker warns of it and
leaves the `REINDEX` to you. Nor is an index with a `retry_after`: it waits until then, as another transaction
was in the way of a rebuild on its table, or as its own rebuilds were cut off (`last_error` says which), see [How long a rebuild waits](#how-long-a-rebuild-waits).)
Checklist, in order:

1. **Preloaded?** `SHOW shared_preload_libraries;` must include `pg_cubelet`. Not there → add it and
   restart Postgres (a config reload isn't enough — background workers only register at
   `_PG_init`, during preload).
2. **Enabled?** `SHOW cubelet.worker_enabled;` — `off` means the launcher never spawns anything.
   `ALTER SYSTEM SET cubelet.worker_enabled = on;` then `SELECT pg_reload_conf();` (it's `SIGHUP`,
   not a plain `SET`). `SHOW cubelet.databases;`: unless it is empty, only the databases it names get a
   worker. In a database it leaves out that needs one, `cubelet.doctor()` warns, with the SQL that adds it.
3. **Launcher actually running?**
   ```sql
   SELECT EXISTS (
       SELECT 1 FROM pg_catalog.pg_locks
       WHERE locktype = 'advisory' AND granted AND objsubid = 3
         AND database = 0 AND classid = 1128418371  -- 0x43424C43, "CBLC"
   ) AS launcher_alive;
   ```
   `false` despite preload + `worker_enabled = on` → check the server log for why the launcher BGW
   itself isn't up (crash-looping, `max_worker_processes` exhausted by other extensions, etc.). Postgres
   starts a launcher that exited again after 5 s, after a `pg_terminate_backend` too. It connects to no
   database, so none has to exist for it.
4. **A slot free for the worker?** Each database's worker takes one of the server's `max_worker_processes`
   slots, as other extensions' and parallel queries' workers do. `cubelet.doctor()` does not see a shortage,
   the server log does: `no background worker slot has been free for 120 s or more to maintain some databases`,
   at most once an hour, once a database has waited 60 naps of `cubelet.worker_naptime_ms`. The DETAIL has
   their OIDs (`SELECT oid, datname FROM pg_database;`), those of databases without pg_cubelet too: a worker
   starts in each to look. Raise `max_worker_processes` and restart Postgres, or name the databases that have
   pg_cubelet in `cubelet.databases`. The launcher tries again at every nap.
5. **Library and extension out of step?** A preloaded `.so` never swaps itself out from under an
   already-started postmaster, and a restart does not update the extension: the worker idles until the two
   versions match, see [After `ALTER EXTENSION pg_cubelet UPDATE`](#after-alter-extension-pg_cubelet-update).
   `SELECT * FROM cubelet.worker_version();` says so with `idle = true`.

Don't check the *per-database worker's* own lock as a liveness signal — it idle-exits after 30
quiet rounds by design and is respawned by the launcher on demand (up to
`cubelet.worker_naptime_ms × 10` later if it just exited; at once for an insert that outgrew a flat
index). The launcher lock above is the authoritative check; `cubelet.doctor()` uses it.

A worker does not keep its database from being dropped, renamed, moved to another tablespace or used as a
template: Postgres ends it for these, as it does autovacuum. A rebuild it was running is lost and starts over in
a later round.

## After `ALTER EXTENSION pg_cubelet UPDATE`

An upgrade is install, restart, `ALTER EXTENSION pg_cubelet UPDATE` ([steps](#upgrading-pg_cubelet)).
A preloaded library keeps its code until Postgres restarts, and a worker must not run maintenance with code
that does not match the catalog. Every round the worker compares its compiled version with
`pg_extension.extversion`; while they differ it skips the whole round, naps, and logs one WARNING per
database: `pg_cubelet worker 0.2.0 idle: extension is 0.1.0 — run ALTER EXTENSION pg_cubelet UPDATE if the
worker's version is the newer, else restart Postgres to load the new library`.

```sql
SELECT * FROM cubelet.worker_version();   -- compiled | installed | idle
```

`idle = true`, and which way the versions differ says what is missing:

- `compiled` newer than `installed`: the normal state between the restart and the update. Run the
  `ALTER EXTENSION`; the worker resumes within a naptime.
- `compiled` older than `installed`: the update ran before the restart, or the old library file is still in
  place. Restart Postgres, with the new file installed.

`cubelet.doctor()` reports it as a `version` warning, so check one of them after every upgrade. Only the worker has this guard; every other `cubelet.*` call runs the library its session
loaded against whatever catalog is installed.

## A search sorts the table instead of using the index

`EXPLAIN` shows a `Sort` over a `Seq Scan` for a query that orders by distance. Most often Postgres cannot tell that
the query stops early: it has no `LIMIT`, or one that does not reach the part that orders by distance.

```sql
SELECT id FROM items ORDER BY embedding <-> $1;            -- sorts the table
SELECT id FROM items ORDER BY embedding <-> $1 LIMIT 10;   -- uses the index
```

That is on purpose. A scan of the index ends after `cubelet.max_scan_tuples` rows (20,000 by default), so without a
`LIMIT` it would leave rows out and not say so. The sort returns every row, in exact order, but it reads every row the
`WHERE` passes, so it gets slower as the table grows.

**Put the `LIMIT` where the distance is ordered.** Postgres hands none down into a CTE it materializes, nor through a
join, a sort or an aggregate:

```sql
-- Sorts the table: the LIMIT is outside.
WITH near AS MATERIALIZED (
    SELECT id, embedding <-> $1 AS d FROM items ORDER BY d
)
SELECT * FROM near WHERE d < 0.5 LIMIT 10;

-- Uses the index.
WITH near AS MATERIALIZED (
    SELECT id, embedding <-> $1 AS d FROM items ORDER BY d LIMIT 100
)
SELECT * FROM near WHERE d < 0.5 LIMIT 10;
```

The two are not the same query: a filter outside sees only the rows the inner `LIMIT` lets through, so leave it some
room, as the 100 does here. For a join, take the nearest rows in a subquery with its own `LIMIT` and join those.

**A total beside the page** (`count(*) OVER ()` with a `LIMIT`) needs every row too, so it sorts the table. Run the
count as a query of its own, and the page uses the index.

**If every row is what you want**, the sort is the right plan. `SET enable_seqscan = off` forces the index, but the
scan is cut at the cap as before, and past its first batch the rows are in order only batch by batch. Setting
`cubelet.max_scan_tuples` to at least the table's rows lifts the cap, but the sort will rarely be slower. A cursor uses the index, as it may stop at any row, and is cut the same way if you read it to
its end. The [reference](reference.md#iterative-scan) lists which queries count as stopping early.

If a plain `ORDER BY .. LIMIT 10` does not use the index either, this is not the reason: run `cubelet.doctor()`, and
see that the operator matches the index's operator class. On a small table the sort is simply cheaper.

## Index maintenance

A pg_cubelet index (`CREATE INDEX ... USING cubelet (col vector_l2_ops)`, or `cubelet.create_index`)
is clustered once, at the build, and takes inserts in place after that. This section is about keeping it
fast and accurate as the table changes.

**Self-builds.** The code scan's popcount kernels and the exact-distance kernels pick AVX-512, AVX2 or
NEON at runtime (a scalar path otherwise), so a source build needs no `target-cpu` flag for them; the
Docker image's x86_64 build targets x86-64-v3 (see the `Dockerfile`), so on a CPU without x86-64-v3's
features (AVX, AVX2, FMA, F16C, BMI2, ...) its library crashes Postgres (SIGILL) instead of falling back.
`cubelet.doctor()`'s `cpu_paths` row names the paths a backend runs and the features the build assumes.

**Keep the vectors inline (`STORAGE PLAIN`).** `CREATE INDEX` prints a NOTICE when a wide vector column is stored out of line (pgvector's default, `EXTERNAL`): every rescored row then costs a TOAST fetch, about 0.65 ms per 200 rows (measured on the pg_pinecone 0.9.0 profile box). A build reads such vectors one row at a time too ([reference](reference.md#native-engine-probe-count-pool-and-storage-plain)). The statement it prints, and the rewrite that moves the existing rows:

```sql
ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN;
VACUUM FULL items;   -- ACCESS EXCLUSIVE for the rewrite; rebuilds the pg_cubelet index
```

`UPDATE items SET embedding = embedding` leaves the rows out of line. A row must fit one 8 KB page, about 2,000 dimensions at most: see the [reference](reference.md#native-engine-probe-count-pool-and-storage-plain) for the limits and numbers.

**Calibrated defaults: check them, and when to override them.** `CREATE INDEX` and `REINDEX` calibrate the probe count and the rescore pool of a clustered index for `target_recall` (default 0.95) and say what they chose in a NOTICE. Read it back at any time:

```sql
SELECT * FROM cubelet.index_calibration('items_idx');
-- nprobe | pool | calib_nprobe | calib_pool | calib_recall | calib_samples | target_recall | calib_reached | queries_source | queries_count | calib_fallback
```

- `nprobe` and `pool` are what an unfiltered scan uses (`SET cubelet.scan_fraction` and `cubelet.rescore_multiplier` override them per session). `calib_samples = 0` on a clustered index means the build measured nothing and the fallback defaults apply, `ceil(4 x sqrt(n_lists))` lists and 1,000 rows. `calib_fallback` says why: `NULL` for a table under 500 rows; `too_few_live` for a clustered table of 500 rows or more with fewer than 500 live, or a build that found fewer than 50 of its sample rows fit to be queries: still live (a concurrent build's table can lose them) and, for a cosine index, with a vector that is not zero. `VACUUM` and `REINDEX` fix it, unless most vectors are zero: give those rows others first. A flat index scans exactly and shows `NULL`s; once `VACUUM` has split its list it shows the fallback defaults with `calib_samples = 0`, at any size, until it is rebuilt.
- `calib_reached = f` means no pair on the grid reached the target (the NOTICE said so) and the cheapest pair near the best recall was kept, which on data with no cluster structure can be a near-exhaustive scan. Lower `target_recall` to trade recall for speed, unset a `rescore_multiplier` that pins the pool too low, or raise `n_lists`.
- By default the sample is rows of the table (each left out of its own search), so the numbers describe queries that look like the rows; for a query set unlike the data, [calibrate on real queries](#calibrate-with-real-queries) instead. A query set unlike the data (question embeddings against passage embeddings, queries concentrated on a few tenants) can land below the target: on wiki_dpr rows read 0.01 to 0.04 above held-out queries, and the build's 0.01 offset covers a part of that. Measure recall@10 of real queries against the exact answers (the same query with `SET cubelet.am_enabled = off`), sweep `cubelet.scan_fraction` and `cubelet.rescore_multiplier` with `SET`, then pin the pool in the index with `ALTER INDEX items_idx SET (rescore_multiplier = 5)` and `REINDEX` (the build calibrates the probe count for that pool), or raise `target_recall` until the measured recall is where you want it.
- A query the first batch cannot fill (a `LIMIT` above the pool, a selective `WHERE` the index cannot push) goes on under `cubelet.iterative_scan = auto`, up to `cubelet.max_scan_tuples` rescored rows: watch `capped` in `cubelet.last_scan_stats()`; `SET cubelet.iterative_scan = off` returns the whole rescored pool and nothing more (the early stop, `cubelet.scan_prune`, is `auto`'s first batch only).
- **Capacity.** Behind a selective residual `WHERE`, the `auto` default fetches up to `cubelet.max_scan_tuples` rows (20,000, about 4 µs each when warm) for one query, and every client can do that at once. Lower it for roles whose queries carry such filters (`ALTER ROLE app SET cubelet.max_scan_tuples = 2000`) or set a `statement_timeout`.
- An insert itself does not recalibrate. If recall has fallen since the build, as it does once the table takes rows of topics the build never saw, `SELECT * FROM cubelet.recalibrate('items_idx')` measures the probe count again in seconds and changes nothing else ([reference](reference.md#recalibrating-without-a-rebuild)); scheduled maintenance does so by itself for each fifth of new rows. Scans then read more lists. When `cubelet.index_overread` has risen well above what it read after the build, `REINDEX` gives the recall back for fewer (scheduled maintenance does too).
- Calibration costs the build 200 sample queries over the table (fewer above a million rows; a dot product per row and query, and an exact distance only for the nearest) and a scan per probe count: under 1.7 s for a million 768-d rows with eight workers (0.5 s for 300,000), small next to the k-means it follows. [Reference](reference.md#native-engine-calibrated-defaults) has the method and its limits.

<a id="calibrate-with-real-queries"></a>
**Calibrate with real queries.** The build tunes the probe count and pool on rows of the table. When your queries come from another distribution than your rows (question embeddings against passage embeddings, a few busy tenants), give it a sample of the real ones:

```sql
CREATE TABLE real_queries (id serial PRIMARY KEY, embedding vector(768));
-- load 200 to 1,000 recent queries, embedded with the model of items.embedding
ALTER INDEX items_idx SET (calibration_queries = 'public.real_queries');  -- or WITH (...) at CREATE INDEX
REINDEX INDEX items_idx;                                                  -- calibrates on it, as cubelet.recalibrate('items_idx') does without a rebuild
SELECT queries_source, queries_count, calib_nprobe, calib_recall FROM cubelet.index_calibration('items_idx');
-- queries_source | queries_count | calib_nprobe | calib_recall
-- table          |           200 |           15 |       0.9715
```

- **Which queries.** 200 to 1,000 real queries, embedded with the same model as the indexed column, and never the queries you evaluate recall with: the build tunes to them, so recall measured on the same set reads too well. Up to 200 distinct queries are drawn (by `seed`; repeats count once; a table below 200 is used whole); fewer than 50 distinct is an error. The build reads the table once (0.03 s for 1,000 768-d rows, 1.8 s for 100,000), so a few thousand rows are plenty (above 100,000 the build refuses the table: name a materialized view of a sample); they must not be rows of the indexed table.
- **When.** Question/passage workloads, and tenants whose queries concentrate in a few regions of the space. Not needed when the queries look like the rows. On wiki_dpr 1M x 768-d six builds (seeds 42, 1, 2, 3, 4 and 5) read fresh recall@10 0.913 to 0.958 on 500 held-out queries calibrated on rows (two of six below 0.95), and 0.965 to 0.981 calibrated on 200 held-out vectors (six of six), at 15 to 22 probed lists instead of 8 to 14: about 0.01 ms of p50 per extra list (13 to 15 lists 0.54 to 0.55 ms, 8 to 15 lists 0.46 to 0.55 ms with recall 0.913 to 0.965; interleaved builds on one laptop, M4 Max, release build).
- **Privileges.** The table is read as the owner of the indexed table (`USAGE` on its schema, `SELECT` on the column), whoever runs the statement: a superuser's `REINDEX` and the maintenance worker never read a table the owner cannot.
- **Keep the table.** At `CREATE INDEX` a table that cannot be used (missing, wrong type or dimension, fewer than 50 distinct queries, no privilege, locked by another transaction) is an error that names the problem. At a rebuild it is a WARNING and the build calibrates on table rows, so a dropped, renamed, emptied or unreadable table never fails a `REINDEX` or the worker; `queries_source` then reads `fallback`. `ALTER INDEX items_idx RESET (calibration_queries)` drops the setting. `ALTER TABLE .. ALTER COLUMN .. TYPE` on the indexed column re-creates the index like `CREATE INDEX`, so an unusable table fails that statement.
- **Dump and restore.** `pg_dump` writes the option into the `CREATE INDEX`, which a restore runs after loading the data but before it restores GRANTs and refreshes materialized views. The build then fails, and the restore goes on without the index (or stops, with `--exit-on-error` or `ON_ERROR_STOP`), when the owner of the indexed table reads the queries through a GRANT (a table or schema another role owns) or the queries are a materialized view. A parallel `pg_restore -j` can also build the index before the queries table is loaded (it does not know the dependency). Restore without `-j` when the queries are a table (or a view over tables) the indexed table's owner owns, in `public` or a schema that role owns; otherwise create the index after the restore.
- **Refresh.** Replace the rows when the workload moves and run `cubelet.recalibrate`, or `REINDEX`: inserts into the table of queries recalibrate nothing.

**When centroids change.** The IVF centroids (and the calibrated pool) are computed at `CREATE INDEX` and
recomputed only by a REINDEX; the calibrated probe count also by `cubelet.recalibrate` and the worker. `aminsert` never moves them: it assigns each new
row to the nearest existing centroid, in an index of more than 16 groups the nearest of the 16 closest groups. **VACUUM splits a list that has grown** past 1.5 times the average list
at the build, times the square root of the table's growth since (4x the rows: 3 times), by 2-means on that
list's rows; no other list's rows move. With the automatic list count that is 1.5 times the list a fresh build
of the current rows would have; an index built with `n_lists` set gains lists past that count at the same pace.
Autovacuum's insert threshold sets the pace; a manual `VACUUM` splits at once. Both report the splits in a line
of the server log, which `VACUUM (VERBOSE)` does not print; `SET client_min_messages = log` before a manual
`VACUUM` shows it in the session too. In an index of 1,000 lists or more `VACUUM` then groups the lists anew if
the splits have crowded their groups ([ranking by groups](reference.md#ranking-by-groups)). The default probe
count grows with the square root of the list count. Simulated on SIFT1M and wiki_dpr up to 4x growth, and with
topics the build never saw, the split index scanned within -4..+10% of a fresh build at the same recall, the
unsplit one +6..+50%. `cubelet.schedule_maintenance` has
the worker rebuild the index as it grows, and say when another REINDEX pays (below).

**What makes a rebuild pay.** A rebuild costs the work of reading and encoding every row, and saves what
searches read in excess of a fresh index's. Measured on wiki_dpr (768d, 50,000 to 400,000 rows) and SIFT
(128d, 100,000 to 800,000) with VACUUM splitting lists as the table grows, as the work a search does to
reach recall@10 0.95 against a fresh build of the same rows (two such builds differ by up to 8%):

- **Rows like the built ones** cost next to nothing: -1 to 6% up to 8 times the built rows. In place of
  built rows (updates, deletes and inserts at a steady size) they cost nothing. Their index pages are reused:
  `VACUUM` rewrites a list that has come to take more than twice the pages its rows fill, and a later one frees
  the old pages, so the index levels off at a few times its built size.
- **Rows unlike the built ones** (a new topic, a new embedding model's rows) cost 4 to 22%, from the first
  tenth of them on, and no more as they go on (13% on wiki_dpr and 8% on SIFT on average).
- **Every built row replaced by rows of new topics** cost 7 to 12% on wiki_dpr and 41 to 62% on SIFT, more
  than half of whose test queries still asked for the topics gone.

So how much was written says little about whether a rebuild pays; how often the index is searched matters as
much. The worker therefore keeps a **search debt**: the searches since the last build (`idx_scan`) times what
each reads in excess. Once the debt has reached a rebuild's own work it warns, and you pick the time for the
`REINDEX`. An index nobody searches runs up no debt, nor does one that reads no more than a fresh one.

**The excess is tested, not guessed.** `cubelet.index_overread(idx)` clusters a small sample of the rows as
a rebuild would (16 rows a list) and has the same queries search the index and this shadow of it:

```sql
SELECT * FROM cubelet.index_overread('docs_idx');
-- records | queries | queries_source | codes | shadow_codes | overread
-- --------+---------+----------------+-------+--------------+----------
--  200000 |     300 | table          |  6530 |         4700 |     0.12
```

`codes` and `shadow_codes` are the records a search reads there to reach 95% of its true ten nearest;
`overread` compares them with the rescore of the index's pool added to both. The sample's lists are worse
than a build's, so **a fresh index reads about -0.1, not 0** (-0.02 to -0.16 in the builds measured, nearest
0 with small lists): compare with a reading taken right after a rebuild, as the worker does. Against the
excess measured with a real rebuild, a reading less that zero was off by 0.05 (one standard deviation) and
correlated at 0.83; on eight states it was not tuned on (wiki_dpr by cosine, questions for queries, 83,000
to 300,000 rows) by 0.03 at most. That is with **real queries, so set `calibration_queries`** (they are read
as the table's owner, as a rebuild reads them): with rows of the table for queries it sees less of a shift
(correlation about 0.5), and the worker ignores an excess below 10% instead of 5%.

A test reads every list page, as a VACUUM's pass over the index does, and 16 rows a list from the table
(16,000 at a million rows), at most the 100,000 a build trains on at once. They are held in memory: as many as
fit in `cubelet.build_work_mem`, but at least 4 a list (about 370 MB for 100M rows at 1536 dimensions); past
four times the setting the index is not tested. A test took a tenth of a rebuild's CPU at 75,000 rows and a
twentieth at 300,000 (768d).

**Scheduling maintenance:**

```sql
SELECT cubelet.schedule_maintenance('docs_idx');   -- debt_threshold 1: one rebuild's work
SELECT * FROM cubelet.maintenance_status();       -- the debt, in rebuilds, and the overread
```

`overread` there is not `index_overread`'s: it is that reading less the one after the build, averaged over the
tests, so a fresh index shows about 0. It is `NULL` before a reading and, as
`debt` is, from a rebuild to the next round. Below 0.05 it is taken for
noise and adds no debt; below 0.10 where the tests ran on table rows: without `calibration_queries`, or with
one the worker cannot use.

**A dump does not hold the schedules**, as a restore could not load them before it has made the indexes
(`pg_upgrade` keeps them). To carry them over, run this in the old database, as a superuser, and what it prints
in the new one once it is restored, as each table's owner or a superuser:

```sql
SET search_path = pg_catalog;   -- prints the names with their schemas
SELECT format('SELECT cubelet.schedule_maintenance(%L, %L);', m.index_relid, m.debt_threshold)
FROM cubelet.index_maintenance AS m
JOIN pg_class AS c ON c.oid = m.index_relid::oid;   -- not those of dropped indexes
```

A flat index that has outgrown its threshold the worker schedules by itself again.

`schedule_maintenance` only registers a policy — it never runs a REINDEX by itself. **While
`cubelet.auto_maintain` is `on`** (the default) the background worker checks every scheduled index each round,
and does one of these:

- **It rebuilds an index that has grown past a size** of `cubelet.auto_rebuild_at`, by default 100,000 and
  1,000,000 rows, searched or not: once a size, and only if the index has at least twice the rows of its last
  build. It counts by the index and by the table's statistics, whichever is less, so rows deleted since do not
  count once the table is analyzed. Whether an index is too large for it goes by the column's statistics alone, if
  it has any: a rebuild reads every vector of the table, those too that a cosine index leaves out as zero.
- **It rebuilds a flat index that has outgrown its `small_n_threshold`** (at 2,000 rows by default, see below).
- **It warns of any other index that is due**, once in the server log with the `REINDEX` to run, and again each
  time its debt has doubled: one whose `debt` has reached its `debt_threshold`, and one that has grown as above
  but holds more than twice the largest size (a large load into a small or empty index). `cubelet.doctor()`
  names them on `maintenance` until they are rebuilt.

```sql
ALTER DATABASE app SET cubelet.auto_rebuild_at = '100000';   -- no automatic rebuild past 200,000 rows
ALTER DATABASE app SET cubelet.auto_rebuild_at = '';         -- none at all: warn only
```

The worker takes the setting at its next start (`pg_terminate_backend` it, and the launcher starts another), or
at a reload if you set it with `ALTER SYSTEM`.

Why at few sizes: measured on an index made on an empty table that took 500,000 rows of wiki_dpr (384d, in
memory, M1), one after the other, with VACUUM at autovacuum's pace. The first rebuild matters most and costs
least: at 2,000 rows it takes 0.02 s. Without it a search took 0.29 ms and not 0.11 there, 1.1 ms and not 0.23
at 100,000 rows, and 2.1 ms and not 0.34 at 500,000, as the index keeps uncalibrated defaults. Rebuilt at 2,000
rows only, it took 0.45 ms at 500,000, and 0.56 where the topics changed as it grew; rebuilt at 200,000 again,
0.36 and 0.39. A rebuild took 2 s at 100,000 rows and 7 s at 500,000.

`'infinity'` never tests, recalibrates or rebuilds an index, nor warns of it (but one built flat is still
rebuilt, or warned of if too large, once it has outgrown its `small_n_threshold`). To stop all of it:

```sql
ALTER SYSTEM SET cubelet.auto_maintain = off;   -- or per database: ALTER DATABASE .. SET
SELECT pg_reload_conf();
```

After the reload a round under way stops at the end of the index it is at. A database's own setting reaches a worker
only when it starts: end the running one with `pg_terminate_backend`. To end a rebuild but not the worker, `pg_cancel_backend` the worker (backend
type `pg_cubelet worker (database <oid>)` in `pg_stat_activity`): it counts as a failed attempt.

With it off `debt` and `overread` stand still; `cubelet.index_overread` and `cubelet.index_drift` still
report, and the first round after charges the searches made meanwhile. What the worker does:

- **After each build** it tests the index once: that reading stands for no excess. An index scheduled when
  more than 5% of its rows are newer than its build has no such reading, and is held to -0.1.
- **It tests again** once searches have done two rebuilds' work since the last test and a tenth of the rows
  are new, and averages the reading with the ones before.
- **It recalibrates as rows come in.** Once a fifth of the rows are new since the build or the last time, and
  whether anything searched or not, it measures the index's probe count again, as
  [`cubelet.recalibrate`](reference.md#recalibrating-without-a-rebuild) does. Rows of topics the build never
  saw cost about 0.3 points of recall for each tenth of them, up to 0.7 (wiki_dpr, SIFT), and a search debt
  does not show that; a build keeps 1 to 2 points above its target. It takes a second or two at a million rows.
  Searches may then read more lists, or fewer: the server log says so, and says when the target is out of reach.
  Updates count as new rows. Rows a transaction still loads cannot be measured, so it looks once more after the
  transactions running then have ended. With `calibration_queries` it cannot read (below), the index keeps its
  count, with a WARNING. It leaves an index alone that would cost it more than a rebuild (nearly as many lists
  as rows), and one built flat, which it rebuilds as it grows.
- **It counts this server's searches only.** Those on a standby are not in `idx_scan` here: an index searched
  mostly there needs a lower threshold. `pg_stat_reset()` loses the searches since the last round, not the debt.
  With `track_counts` off, for the server, a database or a role, those searches are not counted and prompt no
  warning: `cubelet.doctor()` warns, and so does the worker unless only another role has it off.
- **It counts every search alike**, also those a selective filter on the index's filter column has read every
  list for ([`cubelet.last_scan_mode()`](reference.md) says `L`), which a rebuild does not speed up. Of an
  index searched mostly like that it warns too early: schedule it with a higher threshold.
- **A round tests and recalibrates for a minute at most**, or for one index if that takes longer: the indexes left wait for the
  next round and come first there.
- **It runs no code of the table's owner to test an index**, since that could hold up or end the worker for
  every table. So `calibration_queries` must be a table or a populated **materialized view**, every query in it
  of the index's dimension. For a plain view, for a table with row security, partitions or child tables, over
  800 MB, or with one vector of another dimension, it tests on rows of the indexed table and warns in the
  server log. (`cubelet.index_overread` and a `CREATE INDEX` or `REINDEX` of your own read a plain view and such
  tables too, and notice only a vector they draw.)
- **Nor to rebuild one.** The worker's rebuild reads `calibration_queries` as its tests do. What they pass over
  it passes over too, with a WARNING in the server log: the index is calibrated on rows of the indexed table,
  and `queries_source` reads `fallback` until a rebuild can read the queries.
- **If queries that its earlier tests read cannot be read**, it keeps the last reading and tests again after as
  many searches; the second time in a row it tests on rows of the table. Queries it never read it replaces with
  rows at once.
- **It waits for no other transaction long.** It passes over an index that is locked, or whose table or schedule
  is (an open `ALTER TABLE`, `REINDEX` or `schedule_maintenance`), says so once in the server log, and checks it
  in a later round. A schedule held while its index is rebuilt is moved to the new index in a later round. Only
  the rebuild itself waits for the transactions in its way, by default for 10 minutes each
  ([below](#how-long-a-rebuild-waits)), and a drop of a dead copy, for 5 s at most.
- **After a failover** it counts searches from its first round on the promoted server: the debt run up is kept,
  and the searches before that round are not charged.
- **An index it cannot test** keeps its last reading, or has none and runs up no debt; the server log says why
  (an `n_lists` far past what the table's rows call for, say). `REINDEX` it after the fix: that has it
  tested again.
- **Deletes alone** prompt no test. Lists that VACUUM emptied still take up probes until a `REINDEX`.

**A flat index that outgrows its threshold is scheduled for you.** A flat index (a table below
`small_n_threshold` at its build) has one list and scores every row of it for a query, which stops paying as
the table grows. Once the index holds `small_n_threshold` rows, `VACUUM` (so autovacuum) splits the list into
about as many as a rebuild would make, worker or not. From then on searches probe some of the lists: they are
fast, and no longer exact. A rebuild still does better, since it clusters all rows at once and calibrates the
defaults: at 20,000 rows loaded in one go and split by one `VACUUM`, a search had to read about three times a
fresh index's records for the same recall (about 0.95). For a bulk load, create the index after it or `REINDEX`
once it is done: the splits also leave up to several times the index's size in pages that the next `VACUUM`s
free for reuse. The worker does that rebuild: once
inserts have grown the index to twice the threshold, the insert that gets there warns, and the worker schedules
the index as `cubelet.schedule_maintenance(idx)` would (the default threshold, `scheduled_by` the worker's
role; the server log says so) and rebuilds it into lists, unless it holds more than twice the largest size of
`cubelet.auto_rebuild_at` (then it warns), as soon as the table's statistics show the
threshold's worth of vectors too: `pg_class.reltuples` less the vector column's share of NULLs, which
autovacuum and `ANALYZE` keep (a column that keeps no statistics, `SET STATISTICS 0`, counts as all
vectors). The statistics tell a table that grew from one whose inserts were deleted or rolled back since:
the index counts those as well, and a rebuild would leave it flat. Where the statistics hold already, the
insert that warns also wakes the worker (the launcher spawns one if none runs), so the rebuild starts at
once. A database gets one such round per `cubelet.worker_naptime_ms`: an insert that asks sooner waits for
the nap, as it does where the statistics are not there yet (the worker then finds the index in the round
after they catch up). From then on it is a scheduled index like any other: it shows in
`cubelet.maintenance_status()` and is rebuilt again as it grows past a size, until its row is deleted from
`cubelet.index_maintenance` (by default a superuser's to do).
`cubelet.auto_maintain = off` stops the scheduling too: then, and where no worker runs (`cubelet.doctor()`
warns on `worker`), `REINDEX` the index yourself. Where nothing refreshes the statistics, `ANALYZE` the
table and the worker goes on. The warning repeats at each doubling. To keep an index flat, raise its
`small_n_threshold` (`ALTER INDEX .. SET`): the worker and `VACUUM` go by the threshold a rebuild would build
under. Lists already split stay until a `REINDEX`.

A rebuild that leaves a flat index flat changes nothing, and an index built flat runs up no debt, split since
or not: its growth decides. So the worker rebuilds a scheduled flat index, whatever its `debt_threshold`, by the
same two counts: only once inserts have grown it to twice its `small_n_threshold`, and not while the table's
statistics say the rebuild would stay flat (a table without statistics goes by the index's own count).
`cubelet.maintenance_status()` shows no debt for it. A cosine index whose table has almost only zero vectors is
built flat whatever its threshold, by a build that reads the whole table: its next rebuild waits until it holds
a fifth of the rows the table had, if that is more than twice the threshold.

A scheduled index of a format this build does not read (a development build's, or a newer release's after a
downgrade) fails its attempt each round until it parks; the worker does not rebuild it, so `REINDEX INDEX` it
([reference](reference.md#index-format-version)).

**How the worker rebuilds.** By default (`cubelet.maintain_concurrently` on) the worker runs
`REINDEX INDEX CONCURRENTLY` as the table's owner: writes and reads go on, at the cost of a slower
rebuild, room for two copies of the index while it runs, and waits for other transactions
([below](#how-long-a-rebuild-waits)). It
swaps in an index with a new oid and moves the schedule to it. A failed rebuild drops the invalid
copy it left (`<index>_ccnew`, or `<index>_ccold` if it failed after its swap) and counts as a failed
attempt; while another session builds or vacuums on the table, the copy is left to a later round. An index
renamed, or whose schema is, between its check and its rebuild is not rebuilt, a failed attempt that waits as one
that gave up on a lock does. A shutdown or `pg_terminate_backend` ends a rebuild at its next interrupt check, leaving its
copy. With `auto_maintain` on, each round then drops any invalid `_ccnew` or `_ccold` of a scheduled
index's definition, unless an index build is running on the table. A drop waits at most 5 s for a
transaction on the table to end and is otherwise retried the next round, which stops dropping after
three failures. A manual `REINDEX INDEX CONCURRENTLY` also moves the schedule, except when the table
has two pg_cubelet indexes of the same definition (access method, columns, operator classes,
collations, ordering, options): which one the copy replaced is ambiguous, so the REINDEX says so in a
NOTICE, the worker drops the old schedule as gone, and `cubelet.schedule_maintenance` sets it again.
A new index scheduled before the REINDEX ends keeps that schedule, and the old one is dropped as gone.
The worker drops no schedule as gone while a `REINDEX CONCURRENTLY` runs in the database, or a
session there has `track_activities` off (it reads `pg_stat_activity`): that statement drops the
index it replaced before it moves the schedule.
A manual `REINDEX CONCURRENTLY` that fails after its swap (cancelled, or timed out waiting to drop the original) leaves
the new index under the original name and the schedule on the invalid `<index>_ccold`; the worker's
next round moves the schedule to the new index and drops `<index>_ccold`. With `auto_maintain` off,
drop `<index>_ccold` yourself after that round, or set the schedule again with
`cubelet.schedule_maintenance`.

**Copies the worker leaves.** It drops no copy of an index without a schedule, such as one a client's failed
`REINDEX INDEX CONCURRENTLY` left, nor one left before its index was renamed or its options changed, and none
at all while `cubelet.auto_maintain` is off. Those are yours to drop: each takes the disk space of an index,
and if its build got far enough every insert writes to it too. This lists the invalid copies in a database.
It leaves out a table that a rebuild may be running on, whose copy is in use: one with the lock that a
`REINDEX CONCURRENTLY` holds, as a `VACUUM` or `ANALYZE` does too, so run it again after those.

```sql
SELECT x.indexrelid::REGCLASS AS copy,
       x.indrelid::REGCLASS AS on_table,
       pg_size_pretty(pg_relation_size(x.indexrelid)) AS size
FROM pg_index AS x
JOIN pg_class AS c ON c.oid = x.indexrelid
JOIN pg_am AS a ON a.oid = c.relam
WHERE a.amname = 'cubelet'
  AND NOT x.indisvalid
  AND c.relname ~ '_cc(new|old)[0-9]*$'
  AND NOT EXISTS (
      SELECT 1
      FROM pg_locks AS l
      JOIN pg_database AS d ON d.oid = l.database
      WHERE d.datname = current_database()
        AND l.relation = x.indrelid
        AND l.mode = 'ShareUpdateExclusiveLock'
        AND l.granted);
```

As the table's owner, right after listing them, `SET lock_timeout = '5s'` and `DROP INDEX CONCURRENTLY <copy>`
each. A drop waits for the transactions on the table to end. If it times out, list the copies again before the
next try: a rebuild that has started since would fail with a deadlock on a drop that waits for it. An `_ccold`
may still hold its index's schedule (above): let the worker's next round move that first, or set it again after
the drop.

<a id="how-long-a-rebuild-waits"></a>

**How long a rebuild waits.** One worker rebuilds the indexes of a database one after the other, so what one
rebuild waits for, all the others do. A `REINDEX CONCURRENTLY` waits before its build for the transactions
that write to the table, after it for every transaction in the database with an older snapshot (a `pg_dump`, a
long report, a session idle in a `REPEATABLE READ` transaction), and at the end for those that read the table.
`pg_stat_progress_create_index` shows the phase and `pg_blocking_pids(pid)` whom it waits for.

It waits 10 minutes for each such transaction, or as long as the database's `lock_timeout` says if that is set.
Then it gives up, which is a failed attempt (below), and its work is lost, so the next attempt waits: 10 minutes
after the first failure in a row, then 20, 40 and so on up to a day (`retry_after` in
`cubelet.maintenance_status()`). The table's other indexes wait with it, those of other tables do not, but a round
ends after three rebuilds that gave up. With the default `cubelet.maintenance_max_attempts` a schedule parks once
its rebuilds have failed like this for about three days. To try at once, call `cubelet.schedule_maintenance` again
for each index of the table that should, with the threshold it had. While an index build runs on the table, the
worker starts none.

A rebuild that gave up may leave its copy, if the same transaction reads the table: the next attempt drops that
first, and fails without building another if it cannot, as `last_error` in `cubelet.maintenance_status()` says.

**A rebuild that ends with its worker or the server** (a crash, the kernel's OOM killer, a shutdown,
`pg_terminate_backend`) records nothing itself. The next round finds that it had begun and counts a failed
attempt, whose `last_error` begins `its last rebuild was cut off`. The first in a row it tries again at once, as a
shutdown is no fault of the index's. From the second on the rebuild waits, 20 minutes, then 40 and so on, and parks
at `cubelet.maintenance_max_attempts`: a rebuild that takes the server down does not do so in every round. If the
server log shows that it did, lower `cubelet.build_work_mem` for the worker (`ALTER DATABASE .. SET`, then
`pg_terminate_backend` it: the one that runs keeps the old value) before you unpark the schedule.

Where transactions run for longer than 10 minutes as a rule, let the rebuilds wait longer:
`ALTER DATABASE app SET lock_timeout = '1h'`. It holds for every new session of that database, and for the
worker from its next start (`pg_terminate_backend` it, and the launcher starts another).

With `cubelet.maintain_concurrently = off` the worker runs a plain `REINDEX INDEX`, which takes the
**same locks as any plain `REINDEX INDEX`**: it blocks writes to the table and reads that would use
this index for the whole rebuild, unattended, on the worker's naptime cadence. Use it only inside a
maintenance window.

**Choosing the threshold.** At 1, the default, and with a `REINDEX` at each warning, searches and rebuilds
together cost at most about twice what rebuilding at the best moments, known ahead, would (the rent-or-buy
rule). The worker's price of a rebuild is CPU time, measured on an Apple M1 at 9,100 to 10,400 scanned records a
row at 768 dimensions and 4,100 to 4,800 at 128. Raise the threshold where a rebuild costs you more than its CPU
(room for a second copy of the index, a busy window, WAL to a standby), lower it where recall matters more: an
index in excess also misses a little recall at its default probe count, up to 0.06 in the measurements.

In a simulation from the measured excesses (a million rows; growth, shifts and replacement; 1, 10 and 100
searches per inserted row) a `REINDEX` at each warning made 19 rebuilds where a fifth of new rows as the trigger
made 114, and searches with rebuilds and tests did 7% more work than on an always-fresh index, against 42%. Its
weak case is a table whose topics never stop changing: each rebuild is soon stale again, and at 10 searches per
inserted row never rebuilding did less (10% against 15%). Set a high threshold there.

**Who may schedule, and who the REINDEX runs as.** `cubelet.schedule_maintenance` requires the
caller to own the index's table (same rule as `REINDEX` itself; superuser bypasses), and records
who scheduled it (`cubelet.index_maintenance.scheduled_by`; the worker's own role where it
scheduled an outgrown flat index). The worker's REINDEX then runs under
`SET ROLE` to the table's *current* owner — never as the worker's own (typically superuser)
identity — so a non-superuser-owned table's owner needs everything a manual `REINDEX` needs:
`USAGE` on the index's schema.

**Warning — a DML grant on `cubelet.index_maintenance` bypasses the ownership check.** The check lives in
`schedule_maintenance`, not in the table it writes. A role with DML on `cubelet.index_maintenance` can insert
rows directly and the worker will test and recalibrate an arbitrary index, and REINDEX one that has grown past
a size, or a flat one that outgrew its `small_n_threshold`, with no ownership check ever running. Treat DML on
it as admin-only; see [the reference's privileges](reference.md#privileges) for the grants a table owner
actually needs.

**Poison/parking.** A REINDEX attempt that fails (lock conflict, permission error, whatever) is
recorded (`cubelet.maintenance_status().last_error`); after `cubelet.maintenance_max_attempts` consecutive
failures the schedule parks
(`queue_parked = true`) and the worker stops retrying it. Re-running
`cubelet.schedule_maintenance(idx, ...)` clears the park — there is no separate retry function.

**The owner-split parking case.** The worker's rebuild runs `SET ROLE` to the *table's* current
owner, but `ALTER INDEX`/`REINDEX` require owning the *index* — normally the same role, but the
two can drift apart (catalog surgery, `REASSIGN OWNED` edge cases, ownership changed between
scheduling and the attempt). A split shows up as a repeated `must be owner of index ...` in
`last_error` until the row parks — the worker retrying can never fix it. Remedy: realign with
`ALTER TABLE ... OWNER TO <role>` (which reassigns the table's indexes with it), then re-run
`schedule_maintenance` to unpark.

**What this does NOT do.** No merge of shrunken lists (VACUUM only copies a sparse one onto fewer pages): its
list splits (above) are the only in-place re-cluster, and they do not recalibrate (the worker does, as rows come in). A scheduled REINDEX rebuilds the
whole index from the live heap. No self-tuning threshold: `debt_threshold` is whatever you set it to until you
reschedule, and short of it only those splits and the rebuilds by size (`cubelet.auto_rebuild_at`) recluster.

**Build-path memory.** `ambuild`/a maintenance `REINDEX` holds at most `cubelet.build_work_mem`
(256 MB unless set, at least 64 MB; [reference](reference.md)): it encodes the rows into Postgres's
external sort, which writes runs to temporary files past that. The exception is a batch of the
k-means sample, at least 10 rows a list: about 140 MB for 100M rows at 768 dimensions, however
small the setting, beside the sample's draw and sort (up to three eighths of the setting). A
NOTICE, or the worker's WARNING in the server log, names the setting that holds it; one also says
when the count's random blocks hold fewer live rows than the sample asks, or the system refuses the
memory to hold a small table (neither needs anything done). Give `temp_tablespaces` room for about
126 bytes a row at 768 dimensions (21 more with a filter column), and `temp_file_limit` too if set.
A table past 160,000 rows trains k-means on 250 sample rows a list in batches of 100,000, and the
rows past the first batch wait in a second sort: at 768 dimensions about 0.5 GB of temporary files
for 10M rows and 1.9 GB for 100M. Below a full batch (100,000 rows: about 80 MB at 768 dimensions;
by dimension in the [reference](reference.md#native-engine-probe-count-pool-and-storage-plain)),
the batches are smaller, and the sample's rows the same, up to those whose draw (24 bytes a row)
takes a quarter of the setting: 700,000 at 64 MB, 2.8M at 256 MB, with a NOTICE past them.
`maintenance_work_mem`, which sizes `VACUUM` and every other index's build, does not change a
build. No session's `SET` reaches the worker's REINDEX: `ALTER SYSTEM` or `ALTER DATABASE .. SET`
`cubelet.build_work_mem` for the worker.

**The filtered probe-fraction ramp, and its limits.** A filtered scan in mode H
usually probes more IVF lists than an unfiltered one — `min(0.5, 16 / sqrt(n_lists))` of
them, whatever probe count the build calibrated — because in-loop filtering makes an unqualifying
record cost one compare instead of a full scoring pass. Both numbers come from a measured sweep
(fraction 0.5 delivered the 1%-correlated pass at 0.967 recall @ 9.7ms, where `4 / sqrt(n_lists)`
plateaued at 0.833) — **they are measured points, not a fitted curve**. The ramp is 0.5 up to about
1,000 lists (1M rows) and falls past that, to 0.285 at 3,163 lists (10M rows), where pg_pinecone
measured 0.943 for a 1% key: [`cubelet.scan_fraction`](reference.md#configuration) has the figures
and the two settings that raise it. On a corpus whose filter/cluster correlation differs a lot from
the bench fixtures, don't assume the ramp extrapolates — sweep `cubelet.scan_fraction` yourself (any
explicit value overrides the ramp, session- or query-scoped via `SET LOCAL`) and watch recall/latency
before standardizing on a value.

## Upgrading pg_cubelet

In place from 0.1.0 on: no drop, tables keep their indexes. The only downtime is the restart. On every node, per Postgres major:

1. **Install the new files**: the tarball's library into `pg_config --pkglibdir`, its `.control` and every `.sql` (the install script and the `pg_cubelet--<old>--<new>.sql` upgrade scripts) into `$(pg_config --sharedir)/extension`, or `cargo pgrx install --release`. Delete the old library file first: the running server keeps it mapped, and overwriting it in place (`cp`, `cargo pgrx install`) can crash it (`install -m 755` replaces it safely).
2. **Restart Postgres** to load the new library. Its worker idles, with one WARNING per database, until step 3 (`worker_version()` shows `compiled` newer than `installed`). Until then the new library serves the old catalog (releases keep that safe, see [contributing](contributing.md#schema-changes-and-upgrade-scripts)), except that a function the release removed errors: do step 3 right after the restart.
3. **`ALTER EXTENSION pg_cubelet UPDATE;`** as a superuser, in every database that has `pg_cubelet`. Postgres chains the scripts, so 0.1.0 to 0.3.0 works. The worker resumes within a naptime:

   ```sql
   SELECT * FROM cubelet.worker_version();   -- compiled = installed, idle = f
   ```

   `compiled` older than `installed` after the restart means the old library file is still in place: redo step 1.

A changed function signature or default lives in the catalog, so it takes effect at step 3, not at the restart.

**A native index of an older on-disk format keeps working.** A release that changes the format reads and writes every format a release wrote, as Postgres's btree and GIN do (pg_cubelet writes format 3 and has never written another): the update needs no `REINDEX`. Its changelog says what a `REINDEX INDEX CONCURRENTLY` gains, if anything.

**An index a development build wrote with another format or page layout is refused from the restart until `REINDEX`** (no release wrote one): a query it could serve, an `INSERT` into its table and a `VACUUM` (autovacuum too) that has dead rows to remove fail (one that has none goes on with a WARNING, `list maintenance stopped`) with `pg_cubelet: index metapage has unknown version N` (the metapage layout of an older development build) or `pg_cubelet index ... has format version 3 with page layout N (this build reads layout 5): REINDEX it` (SQLSTATE 55000 both), and `cubelet.index_format()` says `readable = false`. `cubelet.doctor()`'s `index_format` row lists them; `REINDEX INDEX` each (about 4 minutes per million 768-d rows, blocking writes). `REINDEX INDEX CONCURRENTLY` lets the table's other writes go on, but not an `INSERT` of a row with a vector, or an `UPDATE` that adds index entries: Postgres keeps writing to the old index until the new one replaces it, so they fail as before. To take writes at once, `DROP INDEX` and `CREATE INDEX CONCURRENTLY`; searches are sequential scans meanwhile.

Do not update before the restart. With `pg_cubelet` in `shared_preload_libraries` the session still has the old library mapped, so a release that adds a function fails to update (`could not find function "..._wrapper" in file ".../pg_cubelet.so"`) and the update rolls back; restart and run it again. Check `cubelet.doctor()` and one query per index afterwards. `scripts/upgrade-drill.sh` drills install, restart, update against the last release (in the window between restart and update too, catalog identical to a fresh install).

## See also

- [`reference.md`](reference.md) — every GUC and function, and the error messages.
