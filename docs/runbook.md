# Operator runbook

Running pg_pinecone's `pinecone` index access method: the install check, the background worker,
index maintenance, and upgrades.

## Start here: `pinecone.doctor()`

`pinecone.doctor()` walks a new install or a broken one in one call: one row per check (library and
catalog version, `shared_preload_libraries`, pgvector, the operator classes, indexes this build cannot
serve, the worker, parked maintenance schedules), each `ok`, `warn` or `fail` with a `hint`. It makes no
network request.

```sql
SELECT check_name, status, detail, hint FROM pinecone.doctor() WHERE status <> 'ok';
```

The [reference](reference.md#pineconedoctor) lists what each check looks at.

## Scheduled maintenance does not run

The background worker runs scheduled maintenance and nothing else, so it matters only once
`pinecone.auto_maintain` is on and an index is scheduled ([Index maintenance](#index-maintenance)).
**Symptom**: `pinecone.maintenance_status()` shows an index past its `drift_threshold` that is never
rebuilt, or `pinecone.doctor()` warns on `worker`. Checklist, in order:

1. **Preloaded?** `SHOW shared_preload_libraries;` must include `pg_pinecone`. Not there → add it and
   restart Postgres (a config reload isn't enough — background workers only register at
   `_PG_init`, during preload).
2. **Enabled?** `SHOW pinecone.worker_enabled;` — `off` means the launcher never spawns anything.
   `ALTER SYSTEM SET pinecone.worker_enabled = on;` then `SELECT pg_reload_conf();` (it's `SIGHUP`,
   not a plain `SET`).
3. **Launcher actually running?**
   ```sql
   SELECT EXISTS (
       SELECT 1 FROM pg_catalog.pg_locks
       WHERE locktype = 'advisory' AND granted AND objsubid = 2
         AND classid = 1347832899 AND objid = 0
   ) AS launcher_alive;
   ```
   `false` despite preload + `worker_enabled = on` → check the server log for why the launcher BGW
   itself isn't up (crash-looping, `max_worker_processes` exhausted by other extensions, etc.).
4. **Library and extension out of step?** A preloaded `.so` never swaps itself out from under an
   already-started postmaster, and a restart does not update the extension: the worker idles until the two
   versions match, see [After `ALTER EXTENSION pg_pinecone UPDATE`](#after-alter-extension-pg_pinecone-update).
   `SELECT * FROM pinecone.worker_version();` says so with `idle = true`.

Don't check the *per-database worker's* own lock as a liveness signal — it idle-exits after 30
quiet rounds by design and is respawned by the launcher on demand (up to
`pinecone.worker_naptime_ms × 10` later if it just exited). The launcher lock above is the
authoritative check; `pinecone.doctor()` uses it.

## After `ALTER EXTENSION pg_pinecone UPDATE`

An upgrade is install, restart, `ALTER EXTENSION pg_pinecone UPDATE` ([steps](#upgrading-from-0100-and-later)).
A preloaded library keeps its code until Postgres restarts, and a worker must not run maintenance with code
that does not match the catalog. Every round the worker compares its compiled version with
`pg_extension.extversion`; while they differ it skips the whole round, naps, and logs one WARNING per
database: `pg_pinecone worker 0.10.0 idle: extension is 0.9.0 — restart Postgres to load the new
worker`.

```sql
SELECT * FROM pinecone.worker_version();   -- compiled | installed | idle
```

`idle = true`, and which way the versions differ says what is missing:

- `compiled` newer than `installed`: the normal state between the restart and the update (the WARNING
  still says "restart", but the restart is done). Run the `ALTER EXTENSION`; the worker resumes within a
  naptime.
- `compiled` older than `installed`: the update ran before the restart, or the old library file is still in
  place. Restart Postgres, with the new file installed.

`pinecone.doctor()` reports it as a `version` warning, so check one of them after every upgrade. Only the worker has this guard; every other `pinecone.*` call runs the library its session
loaded against whatever catalog is installed.

## Index maintenance

A pg_pinecone index (`CREATE INDEX ... USING pinecone (col vector_l2_ops)`, or `pinecone.create_index`)
is clustered once, at the build, and takes inserts in place after that. This section is about keeping it
fast and accurate as the table changes.

**Self-builds.** The code scan's popcount kernels and the exact-distance kernels pick AVX-512, AVX2 or
NEON at runtime (a scalar path otherwise), so a source build needs no `target-cpu` flag for them; the
prebuilt x86_64 artifacts still target x86-64-v3 (README install section).

**Keep the vectors inline (`STORAGE PLAIN`).** `CREATE INDEX` prints a NOTICE when a wide vector column is stored out of line (pgvector's default, `EXTERNAL`): every rescored row then costs a TOAST fetch, about 0.65 ms per 200 rows (measured on the 0.9.0 profile box). The statement it prints, and the rewrite that moves the existing rows:

```sql
ALTER TABLE items ALTER COLUMN embedding SET STORAGE PLAIN;
VACUUM FULL items;   -- ACCESS EXCLUSIVE for the rewrite; rebuilds the pg_pinecone index
```

`UPDATE items SET embedding = embedding` leaves the rows out of line. A row must fit one 8 KB page, about 2,000 dimensions at most: see the [reference](reference.md#native-engine-probe-count-pool-and-storage-plain) for the limits and numbers.

**Calibrated defaults: check them, and when to override them.** `CREATE INDEX` and `REINDEX` calibrate the probe count and the rescore pool of a clustered index for `target_recall` (default 0.95) and say what they chose in a NOTICE. Read it back at any time:

```sql
SELECT * FROM pinecone.index_calibration('items_idx');
-- nprobe | pool | calib_nprobe | calib_pool | calib_recall | calib_samples | target_recall | calib_reached | queries_source | queries_count
```

- `nprobe` and `pool` are what an unfiltered scan uses (`SET pinecone.scan_fraction` and `pinecone.rescore_multiplier` override them per session). `calib_samples = 0` means the build measured nothing (a table under 500 rows, or a flat index, which scans exactly and shows `NULL`s): the 0.9.0 constants apply.
- `calib_reached = f` means no pair on the grid reached the target (the NOTICE said so) and the cheapest pair near the best recall was kept, which on data with no cluster structure can be a near-exhaustive scan. Lower `target_recall` to trade recall for speed, unset a `rescore_multiplier` that pins the pool too low, or raise `n_lists`.
- By default the sample is rows of the table (each left out of its own search), so the numbers describe queries that look like the rows; for a query set unlike the data, [calibrate on real queries](#calibrate-with-real-queries) instead. A query set unlike the data (question embeddings against passage embeddings, queries concentrated on a few tenants) can land below the target: on wiki_dpr rows read 0.01 to 0.04 above held-out queries, and the build's 0.01 offset covers a part of that. Measure recall@10 of real queries against the exact answers (the same query with `SET pinecone.am_enabled = off`), sweep `pinecone.scan_fraction` and `pinecone.rescore_multiplier` with `SET`, then pin the pool in the index with `ALTER INDEX items_idx SET (rescore_multiplier = 5)` and `REINDEX` (the build calibrates the probe count for that pool), or raise `target_recall` until the measured recall is where you want it.
- A query the first batch cannot fill (a `LIMIT` above the pool, a selective `WHERE` the index cannot push) goes on under `pinecone.iterative_scan = auto`, up to `pinecone.max_scan_tuples` rescored rows: watch `capped` in `pinecone.last_scan_stats()`; `SET pinecone.iterative_scan = off` returns the whole rescored pool and nothing more (the early stop, `pinecone.scan_prune`, is `auto`'s first batch only).
- **Capacity.** Behind a selective residual `WHERE`, the `auto` default fetches up to `pinecone.max_scan_tuples` rows (20,000, about 4 µs each when warm) for one query, and every client can do that at once. Lower it for roles whose queries carry such filters (`ALTER ROLE app SET pinecone.max_scan_tuples = 2000`) or set a `statement_timeout`.
- Inserts do not recalibrate: the pair stays what the build found. When `pinecone.index_drift` shows the data has moved, `REINDEX` recalibrates (scheduled maintenance does too).
- Calibration costs the build 200 sample queries of exact distances over the table (fewer above a million rows) and a scan per probe count: 1.7 s for a million 768-d rows with eight workers (0.5 s for 300,000, 0.04 s for 20,000), small next to the k-means it follows. [Reference](reference.md#native-engine-calibrated-defaults) has the method and its limits.

<a id="calibrate-with-real-queries"></a>
**Calibrate with real queries.** The build tunes the probe count and pool on rows of the table. When your queries come from another distribution than your rows (question embeddings against passage embeddings, a few busy tenants), give it a sample of the real ones:

```sql
CREATE TABLE real_queries (id serial PRIMARY KEY, embedding vector(768));
-- load 200 to 1,000 recent queries, embedded with the model of items.embedding
ALTER INDEX items_idx SET (calibration_queries = 'public.real_queries');  -- or WITH (...) at CREATE INDEX
REINDEX INDEX items_idx;                                                  -- the table is read at the next build
SELECT queries_source, queries_count, calib_nprobe, calib_recall FROM pinecone.index_calibration('items_idx');
-- queries_source | queries_count | calib_nprobe | calib_recall
-- table          |           200 |           15 |       0.9715
```

- **Which queries.** 200 to 1,000 real queries, embedded with the same model as the indexed column, and never the queries you evaluate recall with: the build tunes to them, so recall measured on the same set reads too well. Up to 200 distinct queries are drawn (by `seed`; repeats count once; a table below 200 is used whole); fewer than 50 distinct is an error. The build reads the table once (0.03 s for 1,000 768-d rows, 1.8 s for 100,000), so a few thousand rows are plenty (above 100,000 the build refuses the table: name a view over a sample); they must not be rows of the indexed table.
- **When.** Question/passage workloads, and tenants whose queries concentrate in a few regions of the space. Not needed when the queries look like the rows. On wiki_dpr 1M x 768-d six builds (seeds 42, 1, 2, 3, 4 and 5) read fresh recall@10 0.913 to 0.958 on 500 held-out queries calibrated on rows (two of six below 0.95), and 0.965 to 0.981 calibrated on 200 held-out vectors (six of six), at 15 to 22 probed lists instead of 8 to 14: about 0.01 ms of p50 per extra list (13 to 15 lists 0.54 to 0.55 ms, 8 to 15 lists 0.46 to 0.55 ms with recall 0.913 to 0.965; interleaved builds on one laptop, M4 Max, release build).
- **Privileges.** The table is read as the owner of the indexed table (`USAGE` on its schema, `SELECT` on the column), whoever runs the statement: a superuser's `REINDEX`, `reindex_native_indexes()` and the maintenance worker never read a table the owner cannot.
- **Keep the table.** At `CREATE INDEX` a table that cannot be used (missing, wrong type or dimension, fewer than 50 distinct queries, no privilege, locked by another transaction) is an error that names the problem. At a rebuild it is a WARNING and the build calibrates on table rows, so a dropped, renamed, emptied or unreadable table never fails a `REINDEX` or the worker; `queries_source` then reads `fallback`. `ALTER INDEX items_idx RESET (calibration_queries)` drops the setting. `ALTER TABLE .. ALTER COLUMN .. TYPE` on the indexed column re-creates the index like `CREATE INDEX`, so an unusable table fails that statement.
- **Dump and restore.** `pg_dump` writes the option into the `CREATE INDEX`, which a restore runs after loading the data but before it restores GRANTs and refreshes materialized views. The build then fails, and the restore goes on without the index (or stops, with `--exit-on-error` or `ON_ERROR_STOP`), when the owner of the indexed table reads the queries through a GRANT (a table or schema another role owns) or the queries are a materialized view. A parallel `pg_restore -j` can also build the index before the queries table is loaded (it does not know the dependency). Restore without `-j` when the queries are a table (or a view over tables) the indexed table's owner owns, in `public` or a schema that role owns; otherwise create the index after the restore.
- **Refresh.** Replace the rows when the workload moves and `REINDEX`: inserts into the table of queries recalibrate nothing.

**When centroids are rebuilt.** The IVF centroids (and the calibrated-Hamming stats) are computed
once at `CREATE INDEX` and recomputed **only** by a full build/REINDEX — there is no incremental or
scheduled centroid refresh, and `aminsert` never moves them (it assigns each new row to the nearest
existing centroid). So the centroid-rebuild cadence is exactly your REINDEX cadence: **none by
default** (`pinecone.auto_maintain` is `off`, so centroids never change after the initial build until
you `REINDEX` by hand), or — with drift-gated maintenance enabled — once a scheduled index reaches
`drift_threshold` inserts (default `0.2`, i.e. roughly every 20% of net row growth; see below).
Deletes don't count toward drift and never trigger a recompute on their own.

**The drift model.** `aminsert` appends new rows in place (nearest-centroid, 1-2 pages/record) —
cheap, but every append leaves the index's IVF clustering (its centroids and lists) a little
more stale relative to what a fresh build would produce. `pinecone.index_drift(idx)` reports exactly
how stale:

```sql
SELECT * FROM pinecone.index_drift('docs_idx');
-- inserted_since_build | total | drift_fraction
-- ------------------- +------+---------------
--                  300 | 1300 |          0.23
```

`inserted_since_build` is rows appended via `aminsert` since the last build/REINDEX;
`total` is the current effective row count; `drift_fraction = inserted_since_build / total`. It
works on any pg_pinecone index whether or not maintenance is scheduled on it — call it ad hoc
any time.

**Scheduling maintenance:**

```sql
SELECT pinecone.schedule_maintenance('docs_idx', drift_threshold => 0.2);  -- default 0.2
SELECT * FROM pinecone.maintenance_status();  -- per-scheduled-index drift, cheap
```

`schedule_maintenance` only registers a policy — it never runs a REINDEX by itself. The
background worker evaluates every scheduled index each round and REINDEXes it once
`drift_fraction >= drift_threshold`, but **only if `pinecone.auto_maintain` is `on`** (default
`off`):

```sql
ALTER SYSTEM SET pinecone.auto_maintain = on;   -- or: SET pinecone.auto_maintain = on; (session-scoped)
SELECT pg_reload_conf();
```

A scheduled index that is offline (built by an older index format, see [Upgrading from 0.10.0 and
later](#upgrading-from-0100-and-later)) counts as drift 1.0: with `auto_maintain` on, the worker rebuilds
it in its next round, whatever its threshold.

**The blocking-REINDEX caveat (read this before turning `auto_maintain` on).** There is no
`REINDEX CONCURRENTLY` here — the build has real reasons to reject it (see
`local/vacuum.rs`'s "CIC/RIC decision": a flat/bootstrap index has no TIDs to enumerate, and the k-means
snapshot/catch-up-insert interplay is unvalidated). A maintenance REINDEX therefore takes the
**same locks as any plain `REINDEX INDEX`** — it blocks writes to the table and blocks reads that
would use this index for the whole rebuild. Turning `pinecone.auto_maintain` on means the worker can
trigger that blocking rebuild unattended, on its own naptime cadence; schedule it (or watch
`pinecone.maintenance_status()` and REINDEX by hand) inside a maintenance window, not against a table
serving live traffic you can't afford to stall. This module's value is the drift *visibility* and
the *evidence-gated trigger*, never a non-blocking rebuild.

**Recommended thresholds.** In the churn benchmark (1M x 768d), pgvector's own
maintenance cost ~2400-2450s per cycle as an in-place VACUUM, or ~97-145s as a full REINDEX of its
HNSW index. Those are pgvector's figures, not the native engine's: no native rebuild time has been
re-measured since the parallel build landed, so time a `REINDEX` on your own table before you
count on a number. A rebuild is a whole-index operation either way, so batching several points of
drift into one rebuild, rather than reindexing on every small increment of churn, is the right
default trade. A 20-30% drift threshold is the recommended default band: roughly an order of
magnitude fewer REINDEX cycles than rebuilding on every couple of percent of churn (rough figure
carried from those measurements, ~14x). Lower it if query latency/recall visibly degrades before
drift reaches that band; there's no evidence in that benchmark that it does.

**Who may schedule, and who the REINDEX runs as.** `pinecone.schedule_maintenance` requires the
caller to own the index's table (same rule as `REINDEX` itself; superuser bypasses), and records
who scheduled it (`pinecone.index_maintenance.scheduled_by`). The worker's REINDEX then runs under
`SET ROLE` to the table's *current* owner — never as the worker's own (typically superuser)
identity — so a non-superuser-owned table's owner needs everything a manual `REINDEX` needs:
`USAGE` on the index's schema.

**Warning — a DML grant on `pinecone.index_maintenance` bypasses the ownership check.** The check
lives in `schedule_maintenance`, not in the table it writes. A role with DML on
`pinecone.index_maintenance` can insert rows directly and the worker will REINDEX an arbitrary index
with no ownership check ever running. Treat DML on it as admin-only; see
[the reference's privileges](reference.md#privileges) for the grants a table owner actually needs.

**Poison/parking.** A REINDEX attempt that fails (lock conflict, permission error, whatever) is
recorded (`pinecone.maintenance_status().last_error`); after `pinecone.maintenance_max_attempts` consecutive
failures the schedule parks
(`queue_parked = true`) and the worker stops retrying it. Re-running
`pinecone.schedule_maintenance(idx, ...)` clears the park — there is no separate retry function.

**The owner-split parking case.** The worker's rebuild runs `SET ROLE` to the *table's* current
owner, but `ALTER INDEX`/`REINDEX` require owning the *index* — normally the same role, but the
two can drift apart (catalog surgery, `REASSIGN OWNED` edge cases, ownership changed between
scheduling and the attempt). A split shows up as a repeated `must be owner of index ...` in
`last_error` until the row parks — the worker retrying can never fix it. Remedy: realign with
`ALTER TABLE ... OWNER TO <role>` (which reassigns the table's indexes with it), then re-run
`schedule_maintenance` to unpark.

**What this does NOT do.** No `REINDEX CONCURRENTLY` (see above — a considered rejection, not a
gap). No incremental per-list re-cluster/split-merge: a scheduled REINDEX always rebuilds the
whole index from the live heap, never patches individual IVF lists in place. No adaptive/
self-tuning threshold — `drift_threshold` is whatever you set it to, forever, until you
reschedule. Background re-cluster below the full-rebuild threshold stays evidence-gated: the churn
benchmark found zero recall drift over several cycles, so nothing here tries to recluster
preemptively — REINDEX past the threshold is the only rebuild path.

**Build-path memory.** `ambuild`/a maintenance `REINDEX` buffers every collected row's vector in
RAM for the whole build (roughly 4KB/row at 768 dimensions — the raw `f32` vector plus per-row
overhead), then peaks at roughly double that while k-means clustering runs alongside the still-live
collected set. There is no spill-to-disk path: an allocation failure here crashes the backend
running the build, not just the statement. Size `maintenance_work_mem`-equivalent RAM (i.e. actual
available backend memory, since this isn't `maintenance_work_mem`-budgeted today) for the largest
table you'll `CREATE INDEX`/`REINDEX` before turning on `pinecone.auto_maintain` or scheduling
maintenance against it.

**The filtered probe-fraction ramp, and its limits.** A filtered scan in mode H
automatically probes more IVF lists than an unfiltered one — `min(0.5, 4x the unfiltered
fraction)` — because in-loop filtering makes an unqualifying record cost one compare instead of a
full scoring pass. Both numbers come straight from the measured sweep (doubling probed lists cost
+2.3ms; fraction 0.5 delivered the 1%-correlated pass at 0.967 recall @ 9.7ms) — **they are
measured points, not a fitted curve**: the 4x multiplier is the largest swept multiple that stayed
inside the safe latency band, and the 0.5 cap is the sweep's own winning point, not an
extrapolation past it. On a corpus whose filter/cluster correlation differs a lot from the bench
fixtures, don't assume the ramp extrapolates — sweep `pinecone.scan_fraction` yourself (any explicit
value overrides the ramp, session- or query-scoped via `SET LOCAL`) and watch recall/latency
before standardizing on a value.

## Upgrading to 0.14.0

0.14.0 keeps only the native engine. It removes the `remote` engine (Pinecone serverless: `promote`,
`demote`, `sync`, the outbox, `promote_index`/`demote_index`, attached indexes, partition columns,
`recover_from_remote`, `repoint`, `backup_readiness`, `detach_storage`/`attach_storage`), the document lane
(`track_docs`, `search_docs`, `headline` and the rest), `embed`/`rerank`, the API key functions, the
`pgvector` engine (`create_index(engine => 'pgvector')`, `set_engine`) and `track`/`topk`/`untrack`/`status`.
Native indexes, their maintenance and their on-disk format are unchanged: they keep working through the
upgrade with no `REINDEX`.

**Before installing 0.14.0, still on 0.13.0**, undo what the removed features set up, in every database
that has `pg_pinecone`. The new library cannot do it: from the restart on, a write to a table that is
still synced fails (`pg_pinecone 0.14.0 removed the remote engine, but table ... is still synced to
Pinecone`), and `ALTER EXTENSION pg_pinecone UPDATE` refuses to run while any of it is left. Nothing in
Pinecone is deleted by the upgrade; delete what you no longer need there yourself.

```sql
-- On 0.13.0: what the update would refuse to run over. No row may come back.
SELECT relid::regclass::text AS left_over, 'synced table' AS kind FROM pinecone.tables
 WHERE synced_by <> 'am' AND (mode <> 'local' OR storage = 'detached')
UNION ALL SELECT am_index_relid::regclass::text, 'remote index' FROM pinecone.tables WHERE synced_by = 'am' AND mode <> 'local'
UNION ALL SELECT relid::regclass::text, 'document table' FROM pinecone.doc_tables
UNION ALL SELECT relid::regclass::text, 'queued writes' FROM pinecone.outbox GROUP BY relid
UNION ALL SELECT relid::regclass::text, 'queued document writes' FROM pinecone.doc_outbox GROUP BY relid
UNION ALL SELECT index_relid::regclass::text, 'pending demote' FROM pinecone.pending_demotes
UNION ALL SELECT index_name, 'Pinecone index to delete' FROM pinecone.pending_cleanups
UNION ALL SELECT relid::regclass::text, 'quarantined vectors' FROM pinecone.recover_quarantine GROUP BY relid;
```

- A detached table: `pinecone.attach_storage(tbl)` first, then as a promoted table.
- A promoted table: `pinecone.demote(tbl)`. Its rows stay in the table; `pinecone.create_index(tbl, col)`
  builds a native index on it (0.13.0 builds native too).
- A remote index: `pinecone.demote_index(idx)` rebuilds it as a native index (the worker does it: wait
  until `pinecone.pending_demotes` is empty), or `DROP INDEX` it.
- A document table: `pinecone.untrack_docs(tbl)`.
- Queued writes: let the worker drain them (`pinecone.flush(tbl)`, `pinecone.flush_docs(tbl)`), or
  `pinecone.outbox_discard(tbl)` what you no longer need. `pinecone.status()` shows what is left.
- A Pinecone index to delete: the worker deletes it. If it cannot (a parked row, its `last_error` says
  why), delete the index in Pinecone yourself and the row from `pinecone.pending_cleanups`.
- Quarantined vectors (`pinecone.recover_from_remote`'s misses, possibly their only copy): copy what you
  need out of `pinecone.recover_quarantine`, then delete its rows.

A bare OID names a table or index that was dropped: it does not count. Tables registered with `track()` or
`create_index(engine => 'pgvector')` need nothing: their HNSW indexes stay, as plain pgvector indexes
queried with `ORDER BY`. Then upgrade as below. The update drops the removed functions, the registry and
queue tables, the stored API key, and the event triggers that served them; your tables, their rows and
every index stay.

If 0.14.0 is already installed and the update refuses (`pg_pinecone 0.14.0 serves only the native engine:
...`, listing what is left; nothing changed), install 0.13.0's files again, restart, undo what the
message lists, then install 0.14.0 and restart again. A remote index is the exception: `DROP INDEX`
works on 0.14.0 too, and `pinecone.create_index(tbl, col)` builds the native one after the update.

Settings: `pinecone.outbox_max_attempts` is now `pinecone.maintenance_max_attempts` (rename it in
`postgresql.conf` or `ALTER SYSTEM`: 0.14.0 refuses the old name in a `SET`, and the server logs a WARNING for an unknown
`pinecone.*` setting in the file). The settings of the removed features are gone: `pinecone.api_key`,
`control_plane_url`, `timeout_ms`, `source_tag`, `sync_mode`, `backfill_round_ms`, `am_min_topk`,
`am_max_topk`, `am_cloud`, `am_region`, `scan_factor` and `max_candidates`. `pinecone.doctor()` takes no
argument any more.

## Upgrading from 0.10.0 and later

In place: no drop, tables keep their indexes. The only downtime is the restart. (From `pinegres`: [below](#upgrading-from-pinegres-090-or-earlier).) On every node, per Postgres major:

1. **Install the new files**: the tarball's library into `pg_config --pkglibdir`, its `.control` and every `.sql` (the install script and the `pg_pinecone--<old>--<new>.sql` upgrade scripts) into `$(pg_config --sharedir)/extension`, or `cargo pgrx install --release`. Delete the old library file first: the running server keeps it mapped, and overwriting it in place (`cp`, `cargo pgrx install`) can crash it (`install -m 755` replaces it safely).
2. **Restart Postgres** to load the new library. Its worker idles, with one WARNING per database, until step 3 (`worker_version()` shows `compiled` newer than `installed`). Until then the new library serves the old catalog (releases keep that safe, see [contributing](contributing.md#schema-changes-and-upgrade-scripts)), except that a function the release removed errors: do step 3 right after the restart.
3. **`ALTER EXTENSION pg_pinecone UPDATE;`** as a superuser, in every database that has `pg_pinecone`. Postgres chains the scripts, so 0.10.0 to 0.12.0 works. The worker resumes within a naptime:

   ```sql
   SELECT * FROM pinecone.worker_version();   -- compiled = installed, idle = f
   ```

   `compiled` older than `installed` after the restart means the old library file is still in place: redo step 1.

A changed function signature or default lives in the catalog, so it takes effect at step 3, not at the restart.
To 0.14.0 from 0.12.x or earlier, [undo the remote state first](#upgrading-to-0140): the update refuses to run over it.

**A native index of an older on-disk format is offline from the restart until `REINDEX`.** A release that changes the format says so in its changelog (0.10.0 writes format 3; under `pg_pinecone` nothing older exists, so this first applies at the next format change): a native index built before it cannot be read by the new library. Per entry point: the planner stops choosing it (one WARNING per backend, naming the index); a scan that is forced, and every `INSERT` into its table, fail with `pg_pinecone index '...' has format version 1 (this build reads 3): REINDEX it` (SQLSTATE 55000); `VACUUM` skips it with a WARNING and completes; `pinecone.index_format()` says `readable = false` and never raises. `ALTER EXTENSION pg_pinecone UPDATE` prints a WARNING listing these indexes. Rebuild them right after the update:

```sql
SELECT * FROM pinecone.reindex_native_indexes(dry_run => true);   -- (index_name, 'stale'): what it would rebuild
SELECT * FROM pinecone.reindex_native_indexes();                  -- REINDEX INDEX for each, as the caller: 'rebuilt'
SELECT * FROM pinecone.index_format('docs_idx');                  -- 3 | t
```

An index dropped or renamed while the call runs (a rebuild takes minutes) comes back `skipped` and the others are rebuilt; any other error aborts the call. The helper is one transaction: each rebuilt index keeps its `AccessExclusiveLock` (and the table a `ShareLock`) until the call returns, so writes to a table with a rebuilt index stay blocked for the rest of the run. To release them one index at a time, run the statements separately (in `psql`, `\gexec` runs each row as its own statement):

```sql
SELECT format('REINDEX INDEX %s', index_name) FROM pinecone.reindex_native_indexes(dry_run => true) \gexec
```

A REINDEX is blocking and rebuilds from the table: about 4 minutes per million 768-d rows (the 0.9.0 box build took 235 s). The new index is calibrated for `target_recall` instead of probing 127 lists and rescoring 1,000 rows at 1M rows (a NOTICE says what it chose and `pinecone.index_calibration()` shows it: [reference](reference.md#native-engine-calibrated-defaults)); the calibration adds about 2 s per million 768-d rows to the rebuild with eight workers. Writes to a table with a native index fail from the restart until that index is rebuilt, so run the update and the REINDEX together, one table at a time with `REINDEX INDEX` if the writers cannot all wait.

Do not update before the restart. With `pg_pinecone` in `shared_preload_libraries` the session still has the old library mapped, so a release that adds a function fails to update (`could not find function "..._wrapper" in file ".../pg_pinecone.so"`) and the update rolls back; restart and run it again. Check `pinecone.doctor()` and one query per index afterwards. `scripts/upgrade-drill.sh` drills install, restart, update against the last release (in the window between restart and update too, catalog identical to a fresh install).

## Upgrading from pinegres (0.9.0 or earlier)

There is no upgrade path: 0.10.0 renamed the extension (`pinegres` became `pg_pinecone`; schema, settings and access method `pinecone`) and Postgres cannot rename an installed extension. Reinstall: `DROP EXTENSION pinegres CASCADE` (your tables, rows and vector columns stay; the registry, queues, sync triggers and `USING pinegres` indexes go), install `pg_pinecone`, replace `pinegres` by `pg_pinecone` in `shared_preload_libraries`, restart, `CREATE EXTENSION pg_pinecone`, then build each index again (`pinecone.create_index`). From 0.10.0 on, upgrades are [in place](#upgrading-from-0100-and-later).

## See also

- [`reference.md`](reference.md) — every GUC and function, and the error messages.
