# Changelog

## Unreleased (0.1.0)

pg_cubelet's first release. Entries are relative to pg_pinecone 0.13.0; the ones below this section are
pg_pinecone's history.

- **`cubelet.auto_maintain`, `cubelet.auto_rebuild_at` and `cubelet.maintenance_max_attempts` are superuser
  settings**, as `cubelet.maintain_concurrently` is. The worker takes them from its database, whose owner could stop
  the maintenance of other roles' indexes there, or have it rebuild them at any size.
- **`cubelet.maintenance_status()` shows an index's row counts only to a role that may `SELECT` from its table**, as
  `cubelet.index_drift()` does; to others they are `NULL`. `cubelet.doctor()` no longer tells such a role that the
  table's flat index outgrew its threshold.
- **`cubelet.schedule_maintenance()` and `cubelet.maintenance_status()` use no operator or type from the caller's
  `search_path`**, where another role could have planted one to run as the caller; nor do `cubelet.index_overread()` and
  `cubelet.recalibrate()` when they refuse a caller who does not own the table.
- **Fixed: one index that could not be read made `cubelet.maintenance_status()` fail for all.** Its counts are now
  `NULL`, with a WARNING.
- **Fixed: an unexpected error in the check of one index ended the maintenance worker**, and the next one began with the
  same index, so those after it were never checked. It is now that index's failed attempt, and the round goes on.
- **The maintenance worker writes nothing when it finds nothing to do**, but for each schedule's `last_checked_at`
  once an hour. Each round took two transaction ids and updated the schedule of every index, every other second on an
  idle server.
- **A dead index copy whose drop waits for a long transaction holds up one round in 10 minutes, not each**, nor does
  the server log say so each round.
- **A cancel, a timeout or a shutdown stops a parallel build in the middle of a k-means iteration.** It waited for the
  iteration's end, which with 100,000 lists is minutes.
- **`cubelet.doctor()` warns of more**: of an index whose last check or rebuild failed and is tried again, and, with the
  launcher running, of a database whose worker finds no free slot or ended in the middle of a round.
- **Fixed: the workers of a parallel query could each put a copy of an index's centroids in shared memory.** One now
  reads them and the others wait for it.
- **Fixed: pages `VACUUM` had freed were not reused after a failover, or a crash that lost the free space map**, until it
  split or rewrote another list. The next `VACUUM` now finds them.
- **`VACUUM` stops with an error at a damaged link from a list into another's pages**, as a scan does. It could rewrite
  such a page as the list's own.
- **The HINT of more errors is the SQL to run**: the `GRANT` or `SET ROLE` a maintenance function needs, the `ALTER
  INDEX` that lowers `n_lists`, the query that lists the pg_cubelet indexes, or a partitioned table's.
- **Searches that read the table from disk are faster.** A scan asks for the pages of the rows it will rescore ahead
  of time, up to `effective_io_concurrency` rows, instead of waiting for one read after another. On 10M rows of
  `halfvec(768)` with empty caches the median query took 10 ms, not 20 to 21 (M1, Docker); with the pages cached it is
  no slower. Vectors in the TOAST table gain nothing measurable. See
  [Read-ahead](docs/reference.md#native-engine-read-ahead).
- **Fixed: a table's owner could hang the maintenance worker.** It rebuilt an index by its name, so an index on a
  function of the owner's, given that name while the rebuild waited for a lock, ran the function in the worker, without
  a time limit. The worker now checks the name under locks that keep it. An index renamed meanwhile is not rebuilt: that
  is a failed attempt, tried again after 10 minutes.
- **Fixed: turning `cubelet.auto_maintain` or `cubelet.worker_enabled` off did not stop a round under way**, which went
  on to rebuild every index it had found due. It now ends after the index it is at.
- **Fixed: `REPACK (CONCURRENTLY)` failed on an index whose `calibration_queries` could not be read.** It is a
  rebuild like `REINDEX`: it warns and calibrates on rows of the table.
- **Fixed: `CREATE EXTENSION pg_cubelet` failed in an `EUC_JP` database** (and its like), at a dash in the script's
  comments that is not ASCII.
- **Fixed: a vector column whose name is not ASCII could not be indexed in a database that is not UTF-8.**
- **A cancel stops a build during k-means' first batch**, at the next of its 10 iterations. It waited for all of
  them, minutes with tens of thousands of lists. It also stops one that is clustering its centroids into groups, for
  the directory or for a later batch's rows.
- **Fixed: a `DROP TABLE` at the wrong moment could crash the server.** The maintenance worker closed a table it had
  not opened if the table was dropped between its looking it up and locking it.
- **Fixed: the maintenance worker could keep a lock on an unrelated index** whose OID was a dropped `cubelet`
  index's, until the end of its transaction.
- **Fixed: the worker, dropping the copy of a failed rebuild, could end a client's `REINDEX CONCURRENTLY` with a
  deadlock.** It now takes the table's lock before the drop's snapshot: it waits for it before the next rebuild, and
  otherwise leaves the copy to a later round while another session builds, vacuums, analyzes or alters the table.
- **Fixed: a build with `calibration_queries` showed no progress once it had read the queries**, so the worker took
  a client's running `REINDEX CONCURRENTLY` of such an index for one that had died: each round tried to drop its
  copy, waited for its lock and warned. Reading the queries ended the build's report in
  `pg_stat_progress_create_index`, which now begins again.
- **Fixed: `cubelet.index_overread` could not read `calibration_queries` on a hot standby.** It warned that reading
  the table failed and tested on the table's rows (`queries_source` `fallback`): its lookups asked for a
  transaction id, which a standby cannot give, and now only read. A view that locks the rows it reads
  (`FOR UPDATE`, `FOR SHARE`) is refused as `calibration_queries` for it, on a primary too.
- **Fixed: `cubelet.doctor()`, `cubelet.worker_version()` and `cubelet.maintenance_status()` failed on a hot
  standby** with `cannot assign TransactionIds during recovery` (`maintenance_status()` once an index was
  scheduled). Their lookups asked for a transaction id, which a standby cannot give; they now only read.
- **Fixed: `cubelet.schedule_maintenance` failed for a role whose name needs quotes.** It recorded the calling role
  by its name, read as SQL reads one: `Admin` was looked up as `admin` (an error, or that other role recorded where
  there is one), a name with a dot or a space was a syntax error, and one of digits alone was taken for an oid.
  The role is now recorded by its oid.
- **Fixed: an index whose rows are updated or deleted grew without end.** Inserts only append to a list and
  `VACUUM` emptied pages where they were, so every round of updates added pages that nothing filled again, and
  searches read them. `VACUUM` now rewrites a list that takes more than twice the pages its rows fill onto full
  pages, with inserts and searches going on as during a split; a later `VACUUM` frees the old pages for reuse.
  The new lists are switched to together, 4,096 at a time, as sessions read the centroid directory again after a
  switch. With 3,950 lists of 768 dimensions rewritten in one `VACUUM` at autovacuum's pace, four clients' searches
  waited 0.18 s at most, and 0.23 s with 1,000 rows inserted a second (one run each, M1, Docker).
  With half of the rows replaced before each `VACUUM`, an index levelled off at 3.7 times its built size, where
  it had grown by 0.4 times a round. The server log's VACUUM line counts the lists rewritten and those left for
  the next one.
- **Searches wait less while `VACUUM` splits lists.** Each split has the sessions read the centroid directory
  again. They now copy what did not change from the one they had, 8 ms a time instead of 38 for 5,800 lists of 768
  dimensions. A session that waits for another to read it takes any directory as new as the one it asked for, not
  only the latest, which the next split could outdate before it looked. And a read that a split outdates stops
  soon after. While one `VACUUM` split list after list at autovacuum's pace, four clients ran 1,900 searches a
  second instead of 870, the longest 0.16 s instead of 0.30 (medians of three runs, M1, Docker); without a cost
  delay 890 instead of 150, the longest 0.07 s instead of 1.2 (one run). `VACUUM`, which reads the directory too,
  split two to three times as many lists in that time.
- **Fixed: a database's own `role`, `session_authorization`, `default_transaction_read_only` or `exit_on_error`
  stopped its maintenance.** Set by `ALTER DATABASE .. SET`, each of the first three ended every round of the worker
  in that database in an ERROR: it read the extension's tables as that role, or could not record what it found.
  The last ended the worker at any error a round survives, a locked table among them. The worker now pins all
  four for its session, as it does `search_path`, and a rebuild goes back to the worker's own role, not the
  database's, when it is done.
- **The maintenance worker does not start under `pg_upgrade`**, as autovacuum does not. `pg_upgrade` reads the old
  cluster's next transaction id before it starts that server, so a round's writes there took ids the new cluster
  gave out again.
- **Fixed: a build with more lists than the memory holds took the server down.** k-means allocated its centroids
  (`n_lists` vectors, twice) outside Postgres's memory accounting, and an allocation the system refused ended the
  backend, and with it every session. It is now an ERROR (SQLSTATE 53200) whose HINT names `n_lists`, as is a
  refusal of the memory for the first batch of its sample, whose HINT names `cubelet.build_work_mem`.
- **The worker's rebuild runs no code of a table's owner to read `calibration_queries`.** It read a view there as
  the owner and without a time limit, so a view that was slow or never ended held up the maintenance of every
  index in the database. It now reads the queries as the worker's tests do: from a table or a populated
  materialized view only. For anything else it warns in the server log and calibrates on rows of the table
  (`queries_source` reads `fallback`). A `REINDEX` of your own reads a view as before.
- **The worker passes over a database an interrupted `DROP DATABASE` left invalid.** It started a worker for it
  every round, which could not connect.
- **Messages quote names as Postgres does**: `table public.queries`, `column "My Col"`, not a name in quotes of
  the message's own. A name that needs no quotes has none.
- **A cosine index leaves zero vectors out**, as pgvector's indexes do. pgvector's `<=>` is `NaN` for them, which
  sorts last; the index took their distance for 1 and returned them ahead of every row further than that, in whose
  place they came under a `LIMIT`. They no longer take part in k-means or calibration either. `REINDEX` an index
  that holds some. A rebuild still reads them, so the worker counts them when it decides whether an index is too
  large for it (twice the largest `cubelet.auto_rebuild_at`), and rebuilds an index that they left flat only once
  it has grown to a fifth of the table's rows.
- **Fixed: a concurrent build could leave an index that refused every insert.** If all rows of a table larger than
  half of `cubelet.build_work_mem` were deleted between two of the build's reads of it, the index had lists without
  a page, and each `INSERT` failed with `corrupt index — no list has a head page to insert into` until a `REINDEX`.
  The index is now built flat, with a NOTICE.
- **A rebuild that takes the worker or the server down is a failed attempt.** It was not counted, so the worker
  began the same rebuild after each restart. The first is tried again at once; from the second in a row on it waits,
  longer each time, and parks at `cubelet.maintenance_max_attempts`. With `cubelet.maintain_concurrently` on or off.
- **The worker's version WARNING and `cubelet.doctor()` name both remedies**: `ALTER EXTENSION pg_cubelet UPDATE`
  where the library is the newer, a restart where it is the older.
- **Builds of large tables are faster.** From 1,000 lists on (1M rows at the automatic list count), a build
  compares each row with the lists of its 16 nearest groups of lists, not with every list. The more lists, the
  more that saves: 1M rows of `halfvec(384)` took 12 s, not 15 s, and 4M of `vector(128)` 22 s, not 35 s (M1, four
  threads). With 1M rows in 10,000 lists, what 100M rows get, the build's pass over the rows took 12 s, not 60 s;
  1.5% of the rows land in another list than their nearest, and a search reads 1.9% more rows for recall@10
  0.95. At 1,000 lists it reads at most 0.3% more.
- **Searches and inserts compare fewer lists in a large index.** A build of 1,000 lists or more now keeps the groups
  of lists it assigns rows by. Past 1,024 lists, a search ranks the lists of the 64 groups closest to the query,
  not every list, and an insert those of the 16 closest to the row. In 10,000 lists, what 100M rows get, a search
  took 0.89 ms, not 1.47 ms (320,000 rows of 768-d), and 0.34 ms, not 0.44 ms (1M of 128-d), with the same
  recall@10; an insert 0.14 ms, not 0.90 ms, and 0.05 ms, not 0.18 ms (M1, one client).
  - Calibration takes the lists in the same order, so the probe count makes up for lists the groups miss. Scans
    with a key on the filter column, `relaxed_order`, `strict_order` and what `auto` goes on with after its first
    batch rank every list.
  - About 1.5% of the inserted rows go to another list than their nearest, as a build's rows do.
  - An index built with fewer lists has one group, until `VACUUM` has split them into 1,000 or more. It then
    groups the lists, and does so again whenever its splits have crowded the groups. No row moves, and searches
    and inserts go on meanwhile.
  - An index names its lists through one more level of pages, the groups', at least one page (8 kB).
- **Vectors of up to 3,776 dimensions can be indexed**, not 2,038: `vector(3072)` columns, for one. An index now
  stores a list's centroid at two bytes a dimension, two E3M4s (8-bit floats), not four, typically within a
  6,000th of its length, and encodes the list's rows about the centroid as stored. The centroids take about half
  the pages: 16 MB, not 40 MB, for 10,000 lists of 768-d. In memory the centroids searches compare stay `f32`s and
  their rotated copies take two bytes a dimension: 47 MB, not 62 MB. The metapage changed (tag 9): an index a
  development build wrote needs a `REINDEX`.
  - Rows more than about a thousand times farther from the origin than from their centroid lose recall, which they did
    not before: the rounded centroids of near lists run into each other, and far enough out all rows end up in one list.
    Embeddings are nowhere near that; an id or a timestamp among the components can be. A build warns if a tenth of
    the rows are in such lists. See [Limits](docs/reference.md#limits).
- **Sessions share an index's centroids in memory.** Every session that searched an index, or inserted into it, held
  its own copy of the list centroids: 6.4 MB for 1M rows of 768-d and 62 MB for 100M, at the automatic list count,
  so 100 connections held 6 GB. From 1 MB on there is now one copy for all of them, in dynamic shared memory: the
  first session reads it from the index, while the others wait, at most 10 s. It goes with the last session that
  uses it; there is nothing to set.
  - The shared copies take at most half of `/dev/shm`, which leaves room for parallel queries. Where that is too little
    (a Docker container has 64 MB there unless started with `--shm-size`), each session holds a copy as before, and
    the new `shared_memory` row of `cubelet.doctor()` warns.
    See the [reference](docs/reference.md#memory-of-the-centroid-directory).
- **Searches pick their lists faster.** A search sorted every list of the index by distance to probe the nearest few;
  it now sorts only those. Finding them takes 16 µs, not 36 µs, in 1,000 lists of 128-d (1M rows at the automatic
  list count) and 0.73 ms, not 1.0 ms, in 10,000 of 768-d (100M rows; M1), before the groups above. The lists and their order are the same.
  `relaxed_order`, `strict_order` and what `auto` goes on with after its first batch still sort every list.
- **An index can be recalibrated without a rebuild.** `cubelet.recalibrate(idx)` measures the probe count the index
  needs now for its `target_recall` and makes it the default. Until now only a `REINDEX` did, so an index whose
  table took rows of new topics lost recall until then, and a new `target_recall` waited for one. On 12 indexes
  of SIFT and wiki_dpr rows, recall@10 rose from 0.94 to 0.96 after as many rows of new topics, and from 0.92 to
  0.96 where those had replaced every row; a `REINDEX` gave 0.96 and 0.97. At 1M SIFT rows it takes 1.3 to 2.2 s,
  the build 12 s (M1). The lists stay, so searches read more of them than after a `REINDEX`.
  - The maintenance worker does it for a scheduled index once a fifth of its rows are new, searched or not. A
    `debt_threshold` of `'infinity'` leaves the index alone. It never runs a view or other code of the table's
    owner: with `calibration_queries` it cannot read, the index keeps its probe count.
- **`pg_stat_progress_create_index` shows how far a build is.** Its `phase` was `building index` from start to end.
  It now names what the build does (`counting rows`, `sampling rows`, `training k-means`, `assigning and encoding
  rows`, `writing index pages`, `calibrating defaults`), with the table blocks read and the rows gone through where
  the phase has them ([reference](docs/reference.md#native-engine-probe-count-pool-and-storage-plain)). The
  maintenance worker's rebuilds show too.
- **`cubelet.index_overread` is faster.** The deep search behind it sorted every list's candidates; it now keeps
  only those that can still be among the best.
- **Calibration's pass over the table is about 3 times faster.** It took the exact distance of every row to every
  sample query. It now takes a dot product, twelve pairs at a time, and the exact distance only of the rows that
  could still be among a query's nearest: the same neighbours, so the same probe count and pool. With 200 sample
  queries and 4 threads, a 768-d row takes 1.6 µs, not 5.5 µs (M1); at 1M rows that is about 4 s less.
- **K-means is faster over many lists.** Its iterations skip the comparisons that cannot change a row's list, for
  the same lists to the bit, and from 1,000 lists on its further batches go by groups of lists, as the build's pass
  over the rows does. On 768-d rows in 10,000 lists, 100,000 rows a batch (M1, four threads), the ten iterations
  took 48 s, not 108 s, and each further batch 1.8 s, not 11.7 s: for the 25 batches 100M rows get, about 1.5
  minutes, not 6.5. In 1,000 lists the ten iterations gain 5% to 25%. The lists a search reads for recall@10
  0.95 hold as many rows as before, within what k-means' seeds differ by.
- **Loading rows into an index no longer slows down as a list grows.** Each inserted row walked its list from the
  first page to the last, so a load into one long list, as into an index made on an empty table, took time with
  the square of its rows. A session now goes on from the page its last insert into the list ended on. Six loads
  of 20,000 rows each, 64-d, into such an index took 3.6 s for the first and 8.9 s for the sixth; now each takes
  3.1 to 3.2 s (M1, a debug build of Postgres). An insert also no longer locks each page on its way against
  searches, at most the list's last page and the one it starts from.
- **pg_cubelet can be installed in a schema that is not on the `search_path`.** After `CREATE EXTENSION pg_cubelet
  SCHEMA ext`, `cubelet.create_index` failed with 42704 for any caller without `ext` on theirs, while
  `cubelet.doctor()` found nothing missing. `cubelet._install_opclasses()`, the remedy the error named, went by the
  caller's `search_path` too: it failed, or put missing operator classes in the caller's own schema. All three now
  go by the extension's schema.
- **`cubelet.create_index` names the indexes of a table with a long name.** The default name was cut at 63 bytes
  from the end, so it could lose the suffix and the column: a table name of 63 bytes gave the table's own name,
  and every call failed (42P07). Such a name is now `<table>_<col>_<hash>_cubelet_idx`, the longer of table and
  column cut to fit. Names of up to 63 bytes are as before.
- **`ORDER BY` two distances on one column no longer fails.** The planner took the index for `ORDER BY embedding
  <-> a, embedding <-> b`, and the scan, which takes one distance, raised an error (0A000). Such a query now
  sorts.
- **A search with a NULL query vector returns rows.** `ORDER BY embedding <-> NULL` leaves no row out in SQL, but
  a scan of the index returned none where the vector turned out NULL only as the query ran: a subquery that
  found no row, a parameter, a lateral join. It now returns rows, as pgvector's indexes do; their order
  means nothing.
- **`strict_order` no longer loses its place at a NaN distance.** After a batch that ended in one, which a vector
  whose distance overflows can have, the scan could return rows closer than the last number before it.
- **`VACUUM VERBOSE` counts every index row it removed.** When a VACUUM ran out of memory for dead rows and swept
  the index more than once, it reported the last sweep's rows only.
- **A build no longer leaves the table a wrong row count.** `CREATE INDEX` and `REINDEX` told Postgres that the
  table had as many rows as the index, which leaves out rows without a vector: with 95% of 200,000 vectors NULL,
  the planner took the table for 10,000 rows until the next `ANALYZE`, in every query on it. They now report the
  table's own count, as other indexes do.
- **VACUUM splits a flat index's list.** An index made on an empty or small table has one list, and every search
  scored all of it until the maintenance worker rebuilt the index. Once the index holds `small_n_threshold` rows,
  VACUUM now splits the list as it does any other, so searches get faster without a worker too; from then on
  they are no longer exact. Loaded with 20,000 rows at once, such an index had recall@10 0.95 to 1.00 at its
  default settings, reading 4 to 5 times the records of a fresh, calibrated one: the worker still rebuilds it
  once it has grown to twice its threshold. `small_n_threshold` raised with `ALTER INDEX` keeps the list whole.
- **A flat index no longer misses updated rows.** A search of a flat index (a table below `small_n_threshold` at
  its build) read the table and left out every row whose last update was HOT (one that changed no indexed column
  and found room on the row's page), with no error: at default settings the planner ran it for a `LIMIT` of 20
  to 200 on 900 rows of 768 dimensions. It now rescores every row its one list holds, as a selective filter's
  scan does (mode L): exact at any size, until VACUUM splits the list (above).
  - `cubelet.last_scan_mode()` returns `l` for it, no longer `flat`.
  - After a crash, the index of an unlogged table is an empty flat index that lists what is inserted; it
    listed nothing until a `REINDEX`.
- **The maintenance worker rebuilds an index at a few sizes, and otherwise warns.** It rebuilds a scheduled index
  once it has grown past 100,000 and past 1,000,000 rows (`cubelet.auto_rebuild_at`), if it has at least doubled
  since its last build, and an index made on an empty or small table once it has outgrown its
  `small_n_threshold`. It no longer starts a rebuild of an index more than twice the largest size, which takes
  minutes to hours: a WARNING in the server log and `cubelet.doctor()` name an index that is due, with the
  `REINDEX` to run. An empty `cubelet.auto_rebuild_at` has it only warn. On an index that grew from empty to
  500,000 rows (384-d, M1), the rebuild at 2,000 rows took 0.02 s and a search then 0.45 ms, not 2.1 ms.
- **The worker says when a rebuild pays, not by what was written.** It counts an index's searches since its last
  build and what each reads in excess of a fresh index's, and warns once that search debt has reached a
  rebuild's own work. An index nobody searches runs up none, nor does one that reads no more than a fresh one.
  `cubelet.schedule_maintenance(idx, debt_threshold => 1)` replaces `drift_threshold`; the debt is in rebuilds.
  In a simulation from excesses measured on wiki_dpr (768d) and SIFT (128d), a rebuild at each warning made 19
  where the old 0.2 made 114.
  - `cubelet.index_overread(idx)` tests the excess without a rebuild: a small sample of the rows is
    clustered as a rebuild would, and the same queries search both. Against real rebuilds it was off by
    0.05 (one standard deviation) with held-out queries, and by 0.03 at most on eight states it was not
    tuned on; set `calibration_queries`, since rows of the table see less of a shift.
  - The worker runs none of the table's owner's code to test an index: it reads `calibration_queries` only from
    a table or a populated materialized view of at most 800 MB, every query in it of the index's dimension,
    without row security, partitions or child tables, and else tests on table rows.
  - `maintenance_status()` shows `debt_threshold`, `debt` and `overread` in place of `drift_threshold`.
    `cubelet.index_drift` stays, as a report.
  - `cubelet.doctor()` warns while an index is scheduled and `track_counts` is off, which leaves searches
    uncounted.
- **The maintenance worker waits for no other transaction long.** Each index is checked in a transaction of
  its own, and what another one holds (the index, its table, its schedule) is passed over, said once in the
  server log and asked again in a later round; only a rebuild waits, 10 minutes for each transaction or as the
  database's `lock_timeout` says, and a drop of a dead copy, 5 s at most. A rebuild that gave up is tried
  again after 10 minutes, then 20 and so on up to a day (`retry_after` in `cubelet.maintenance_status()`), and
  first drops the copy it left, so copies do not pile up behind a long `pg_dump`. The worker runs without
  `transaction_timeout`, as autovacuum does. An index that its owner rebuilt or unscheduled while the rebuilds
  before it ran is left out. Each failed attempt is a line in the server log.
- **No role can keep the maintenance worker from a database.** The lock that lets one worker in was an advisory
  lock, which any role may take, from any database: it stopped the maintenance of every index there. It is now
  one that SQL cannot take. So is the launcher's, which made `cubelet.doctor()` report a stopped launcher as
  running if any role held it.
- **The maintenance worker does not block `DROP DATABASE`.** Nor `ALTER DATABASE ... RENAME` or `SET TABLESPACE`,
  nor `CREATE DATABASE ... TEMPLATE`: Postgres ends the worker for them. They failed while one was up, about 60 s
  of every 80 s.
- **The launcher needs no `postgres` database.** It connects to none and runs no SQL, which that database's owner
  could redirect. Without `postgres`, or with connections to it off, it failed to start every 5 s and no
  database got maintenance.
- **A terminated launcher is started again.** `pg_terminate_backend` ended all maintenance until the next restart
  of Postgres, with nothing in the server log.
- **The server log says when a maintenance worker cannot start.** With every `max_worker_processes` slot taken,
  a database got no worker and nothing said so. A WARNING now names the databases that have waited 60 naps of
  `cubelet.worker_naptime_ms` (2 minutes by default) for a slot, at most once an hour. An insert's request for
  a round is no longer lost when its worker finds no slot: the launcher tries again at its next tick.
- **`DROP EXTENSION` ends the worker without an ERROR** in the server log: it no longer looks for the dropped
  tables, and a drop waits for the check under way.
- **The launcher frees the handles of the workers it spawned**, about 30 bytes each that it kept for as long as
  the server ran.
- **The maintenance worker runs in a database that is not UTF-8.** An index name or an error message that is not
  ASCII ended it in every round, the rest of which was left undone.
- **Hints that show a query of your table say to run it as the table's owner**, not as a superuser: a view put
  in the table's place would run its functions as whoever reads it.
- **`pg_stat_user_indexes.idx_scan` counts the searches of a pg_cubelet index.** It stayed 0.
- **VACUUM splits grown lists.** A list past 1.5 times the average list at the build, times the square root
  of the table's growth since, is split in two by 2-means. With the automatic list count that is 1.5 times a
  fresh build's list, so an index that takes inserts keeps lists near that size between REINDEXes; one built
  with `n_lists` set gains lists at the same pace. The other lists' rows stay where they are. In simulation
  on SIFT1M and wiki_dpr, at up to 4x growth and with topics the build never saw, the scan cost at recall@10
  0.95 stayed within -4..+10% of a fresh build (+6..+50% without splits). The default probe count grows with
  the square root of the list count.
  - Inserts go on: a list being split keeps taking rows, which VACUUM copies in further rounds; it locks the
    list's last page only to publish the halves. A list that inserts keep ahead of stays whole.
  - The old list's pages are reused by a later VACUUM, once no snapshot is older than the list's split, whatever
    was split since. What a cancelled VACUUM wrote but did not switch to is reused by the next one. A standby
    query that reads a page a replayed VACUUM reused is cancelled (40001) unless `hot_standby_feedback` is on.
  - An error in one list's split is a WARNING; the other lists split and the VACUUM goes on. A list whose
    split came to nothing is tried again once it has grown a quarter, or at the next VACUUM after an error that
    is not the list's (a full disk).
  - A VACUUM that split a list, left one past the bound or grouped the lists anew says so in a line of the
    server log, with `VERBOSE` or without. A split's sample stays within half of the memory a VACUUM may use
    (`maintenance_work_mem`, or `autovacuum_work_mem`); where that holds fewer than 256 rows, the limit is 256.
  - The metapage (tag 9), directory and list pages (layout 5) changed: an index a development build wrote needs a
    REINDEX.
- **A damaged metapage field is an error, not a crash.** Scans and inserts trusted the column numbers
  and the filter's type stored in the index; they must now match the index's own columns, else XX002 with a
  REINDEX hint. A stored `rescore_multiplier` over the reloption's maximum of 1,000, whose rescore pool could
  overflow, is refused the same way.
- **The vector and the filter column may be domains**, over `vector(n)` or `halfvec(n)` and over a filter type.
  A build refused both, so an index whose column `ALTER TABLE` made a domain could not be rebuilt; with one
  over `halfvec`, its inserts and searches failed too (`malformed`). A domain was also taken for the filter
  type of the same name: one called `int4` over `bigint` had its values cut to 32 bits.
- **No false "corrupt chain" while inserts grow a list.** A scan, an insert or a VACUUM that walked a list
  while inserts added more pages than the index had to spare raised XX002 with a REINDEX hint. The walk now
  reads the index's size again before it raises; a cyclic chain still does.
- **A build draws its samples without bias, and faster.** The k-means sample and its shuffle (which sets
  the first centroids and the batches), calibration's query rows and the count's blocks took a random
  index by a multiply-shift, which favours some indices by about `bound / 2^32`; a draw that would favour
  one is now redrawn, so every index is as likely. The rows are chosen in a hash table instead of a
  B-tree: 2.5M of 100M rows in 0.07 s against 0.43 s, 10M of 100M rows in 0.4 s against 3.1 s (Apple M1).
  A seed can pick other rows than before, so an index built again can differ as one of another seed would.
  The rotation is unchanged. No reindex.
- **`calibration_queries` names are read by Postgres's `parse_ident()`.** Quoting and folding are as in
  SQL, and so is one edge case that differed: between the names a blank is only an ASCII one (U+00A0 next
  to a bare name is now part of it, as in a statement; the old parser skipped it).

- **A database with a scheduled index can be restored from a dump.** `pg_dump` wrote the rows of
  `cubelet.index_maintenance`, which a restore loads before it creates the indexes they name: it lost every
  schedule with an error, and `pg_restore -1` or `--exit-on-error` stopped there. The schedules are no longer
  dumped. The [runbook](docs/runbook.md#index-maintenance) has a query that prints the calls to schedule them
  again; `pg_upgrade` keeps them, as before.
- **`cubelet.schedule_maintenance` refuses an index on a temporary table** (0A000), which only its own session
  can read. Such a schedule failed each of the worker's rounds until it parked, and
  `cubelet.maintenance_status()` in every other session.
- **`cubelet.doctor()` runs no operator of another role's.** A query of its compared two types that Postgres has
  no operator of their own for, so a role allowed to create objects in a schema on the caller's `search_path`
  (`public`, for a database's owner) could make one, which ran as the superuser who called `doctor()` while a
  schedule was parked. It now runs under `pg_catalog, pg_temp`, and names a parked index with its schema.
  `cubelet._install_opclasses()`, run by hand, likewise.
- **`cubelet.doctor()` warns where `cubelet.databases` leaves the database out** while it needs the maintenance
  worker; `worker` was `ok` for as long as the launcher ran. The hint has the SQL that adds it. A
  `shared_preload_libraries` entry with a path (`$libdir/pg_cubelet`) no longer counts as not preloaded.
- **`CREATE EXTENSION pg_cubelet` stores no operator of another role's.** A constraint of
  `cubelet.index_maintenance` compared two types that Postgres has no operator of their own for, so a role allowed to
  create objects in the schema the extension was installed in (`public`, for a database's owner) could make one
  first. It then ran as the superuser who called `cubelet.schedule_maintenance()`, and as the maintenance worker.
- **`CREATE INDEX` checks the filter column's collation in the index, not in the table.** It took a
  nondeterministic one that the index set itself (`tag COLLATE ci`), and a search filtered in that collation
  silently left out the rows that differ in bytes but compare equal. It refused a column of such a collation
  even when indexed `COLLATE "C"`, which works.
- **The SQL in a HINT is quoted by Postgres.** Every name a message or HINT shows, and the statement it
  suggests, comes from Postgres's `format()`, as do the statements pg_cubelet runs; values go in as
  parameters. A name that needs quoting is quoted as `quote_ident` would. The HINT after a `REINDEX
  CONCURRENTLY` whose schedule did not follow quotes its threshold too (`schedule_maintenance('idx',
  '1')`).
- **The planner prices a key it cannot see in the forced scan mode.** Under `cubelet.force_scan_mode =
  l`, a filtered scan whose key is a generic plan's parameter was priced as a mode-H scan while it ran in
  mode L, which rescores every matching row; it is now priced as mode L over every row. Plans without a
  forced mode are unchanged. No reindex.
- **The planner prices the centroid directory as it is laid out.** It counted 4 bytes a list too few
  and no page header, so 1,000 lists of 768 dimensions priced 377 directory pages, not the 500 an index
  has; a plan of many lists of wide vectors costs a little more. No reindex.
- **An insert finds its list faster.** It ranks the centroids by a dot product each, four at a time, and
  takes the exact distance only of those too close to tell (usually one), and it keeps the index's
  rotation for the backend instead of drawing it for every row. The list a row goes to is the same.
  Measured on 100,000 rows of 768 dimensions, cosine, one client (Apple M1, Docker, `synchronous_commit =
  off`): an `INSERT` of one row took 0.184 ms against 0.248 ms at 1,000 lists and 1.377 ms against
  1.550 ms at 10,000, where reading the 30 MB of centroids is most of it. No reindex.
- **K-means trains on 250 sample rows a list, in batches.** The sample was at most 100,000 rows, which
  leaves the 10,000 lists of a 100M-row table 10 rows each. It is now 250 rows a list where that is more
  (from 400 lists on: a table of 160,000 rows at the automatic list count), still held 100,000 rows at a
  time: the 10 Lloyd iterations run on the first batch as before, and each further batch is one step of
  mini-batch k-means (Sculley 2010), read back from a Postgres external sort the sample pass fills (on
  temporary files past its memory: about 1.9 GB for 100M rows at 768 dimensions). Measured on 1M rows in
  1,000 lists at recall@10 0.95, over Lloyd's on 1,000 rows a list at once: after one batch of 10 rows a
  list a scan read 44% more rows (SIFT1M) and 39% more (wiki_dpr 768-d), after the further batches 12% and
  8% more; with batches of 100 rows a list, a table of 1M rows, the further rows changed little (reference:
  K-means in batches). A `cubelet.build_work_mem` too small for a full batch makes the batches smaller, not
  the sample. The draw takes at most a quarter of the setting, 24 bytes a sample row (700,000 rows at 64
  MB, 2.8M at 256 MB), and a NOTICE names the setting that draws the whole sample, or that holds a least
  batch of 10 rows a list where that is over it. A table of up to 160,000 rows whose sample fit the memory
  builds the index it did. A cancel is taken between batches. A table counted from random blocks that hold fewer
  live rows than the sample asks (wide rows a block holds few of, as a `STORAGE PLAIN` column's) trains on the rows
  counted, and a NOTICE says how many. No reindex: a rebuilt index of a larger table
  gets the new centroids.
- **A cosine index normalizes rows, queries and centroids on the SIMD paths**, and leaves a vector that is
  a unit vector already (its squared norm within 1e-6 of 1) as it is: pre-normalized embeddings are encoded
  and scored bit for bit as stored. Others are scaled by `1 / |v|`, a last-place bit off the quotient at
  most. No reindex: codes written before estimate as well, and the rescore reads the table's vectors.
- **A cosine index's lists no longer lean towards its longest rows.** K-means trained on the rows as stored,
  so a row pulled its list's centroid in proportion to its norm, though cosine ignores norms. A cosine index
  now trains on normalized rows. For recall@10 0.95 a scan of the old lists read 5% more rows on GloVe (25-d,
  1.18M rows, whose norms vary by about a quarter), 1% fewer on NYTimes (16-d, 290,000 rows), and 24% more on
  GloVe's directions with one row in a hundred 100 times as long as the rest. No reindex is needed; a
  `REINDEX` gets the new lists.
- **A build holds its k-means sample at a byte a component.** A sample of 32 dimensions or more holds each
  row as an 8-bit float a component (E3M4: 3 exponent and 4 mantissa bits, with a power-of-two scale a
  row): about 80 MB for a full batch of 100,000 rows at 768 dimensions, against about 310 MB of `f32`s. A
  `cubelet.build_work_mem` too small for a full batch of `f32`s then takes batches of up to 3.9 times the
  rows (twice, for a `halfvec` column). A row is held less a center or as it is, whichever is the shorter:
  the center is the median, a component at a time, of 256 live rows the count keeps at random. E3M4 moves a
  row by about 2^-5 of that length at most, so an offset the rows share does not round them away, nor do a
  few huge rows or a group far from the rest. Rows far from both the center and the origin round by the
  nearer's distance, and beside a component far larger than the rest the others round more coarsely. A
  column of fewer dimensions keeps its own values (normalized, as `f32`s, for a cosine index): there the
  rows of one of many lists lie close next to that rounding, and E3M4 saves less. Only the sample is
  rounded: the codes, calibration and the rescore read the table's exact vectors, so only where the
  centroids land moves. NEON and AVX2 convert the rows, and `cubelet.doctor()`'s `cpu_paths` names the
  path. No reindex.
- **One way to refuse an index of another format, and no `reindex_native_indexes()`.** A later format
  keeps reading and writing every format a release wrote, as btree and GIN do, so an upgrade refuses no
  index. An index of a format or page layout this build does not read (a newer release's after a
  downgrade, or a development build's) now fails every entry point with SQLSTATE 55000 `REINDEX it`, the
  planner and autovacuum included, with a HINT naming its `REINDEX INDEX`: the planner no longer walks away
  from it with a WARNING, `VACUUM` no longer skips it, `index_drift` and `index_calibration` no longer
  answer for it, and a scheduled one is no longer rebuilt as fully drifted (`maintenance_status()` lists it
  with NULL drift). `pinecone.reindex_native_indexes()` is not carried over: `REINDEX INDEX` such an index.
- **`cubelet.doctor()` reports a failed index listing** in its `index_format` row (a `fail` naming the error)
  and its `calibration` row (a `warn`), where it used to report no indexes and pass; a cancel or a
  termination still ends the call. An index whose read raises (a failed checksum, an I/O error, low
  memory) is a `fail` there that names it and the error, the other indexes still checked, and another
  session's temporary index is passed over; either used to fail the call.
- **PGXN recommends pgvector 1.0.0** (was 0.8.7), and `scripts/install-pgvector.sh` builds that tag. No
  catalog change.
- **A clustered build of 500 rows or more, fewer than 500 of them live, says it did not calibrate**, in a
  NOTICE (a WARNING from the `auto_maintain` worker): `not calibrated: N of the table's M rows are live`, with
  the VACUUM and REINDEX that calibrate. A concurrent build that finds fewer than 50 of its sample rows still
  live also says so and records it. `cubelet.index_calibration` keeps it in a new `calib_fallback` column
  (`too_few_live`), and `cubelet.doctor()` warns of it in a new `calibration` row. Dead rows (updated or
  deleted, not yet vacuumed) stay indexed; calibration ranks them as candidates, as a scan does, but never as
  queries or true neighbours.
- **`cubelet.doctor()` reports the CPU paths** in a `cpu_paths` row: the scan kernel, the exact distances,
  k-means' assignment (and calibration's pass), the `f16` conversion (`halfvec` rows) and the E3M4 conversion (a
  build's k-means sample), and on x86_64 the CPU features the build
  assumes and those the paths check at runtime. It warns when a path fails its first-use check against the
  scalar one (naming the path), when the CPU or VM lacks a path's features (named for each path), or when a
  path takes the scalar code with its features present. A backend logs each rejected path once, at an index
  scan, IVF build or insert (a conversion's once it has run).
- **Cosine scans rank their lists faster.** The query is scored against four centroids at a time, with each
  centroid's norm kept in the backend's cache (4 bytes a list) instead of recomputed per query. No reindex.
  On x86_64 a list at a NaN distance (a centroid or query so large its square overflows) is now probed last,
  not first, in scans and in calibration.
- **Scans prepare each probed list faster.** The 4-bit query a list is scored with (its lookup tables) is
  built in under half the time: 1.17 to 0.52 us a list at 768-d (L2) on an M1, 1.08 to 0.47 us on an EPYC 9V45
  (the x86-64-v3 build). A table is assembled four entries at a time, the range and the levels compile to
  vector code on x86_64 as they did on arm64, and the bit planes no scan reads are no longer packed. The same
  tables as before. No reindex.
- **Exact cosine distances are faster on the AVX2 path** (x86_64 without AVX-512, or with it but without
  VPOPCNTDQ): 72 ns at 768-d on an EPYC 7763 (Zen 3), was 83. Four of each of its three sums are kept in
  flight, was two, so that the CPU's two FMA units stay busy. These are the distances of cosine rescoring,
  exact scans and inserts. A distance may differ from before in its last bits, as it does between CPUs. No
  reindex.
- **A `halfvec` index rescores faster.** A rescored row's exact distance is computed from its FP16s (its IEEE
  754 binary16 components) where they lie in the heap tuple, no longer from a copy converted to `f32` first.
  At 768-d, ns a row for L2, inner product and cosine: 45 to 20, 44 to 20 and 56 to 29 on an EPYC 9V45 (the
  AVX-512 path); 96 to 52, 96 to 44 and 116 to 73 on an M1. The NEON, AVX-512 and AVX2 (with F16C) distance
  paths convert in the loop that sums; the distances are the same to the bit. No reindex.
- **`small_n_threshold` defaults to 1,000 rows**, down from 10,000. A table of 1,000 rows or more now builds
  lists (at its next `CREATE INDEX` or `REINDEX`) where it built a flat index, which scores every row: its
  answers are calibrated to `target_recall`, no longer exact. `WITH (small_n_threshold = 10000)` keeps the
  flat index. On an inline 768-d `halfvec` the planner picks the lists from 3,000 rows, where it ran a seq
  scan: ms a query on an M1 (Postgres in Docker, one client, default planner settings) 1.12 to 0.15 at 3,000
  rows and 3.65 to 0.16 at 9,999, recall@10 1.000 on a synthetic mixture.
- **The planner picks the lists on a table whose vectors are stored out of line** (a `vector` past about 500
  dimensions, a `halfvec` past 1,000), where it ran a seq scan and its sort. The planner prices a seq scan
  on the heap's own pages, without the TOAST fetch its sort makes for every row that passes the quals, so
  `amcostestimate` now scales a clustered index's estimate by the share of the seq scan's work the planner
  prices: the two compare as they would with the fetches priced. On a 768-d `vector`, ms a query on an M1
  (Postgres in Docker, one client, default planner settings, a synthetic mixture): 1.6 to 0.39 at 1,000
  rows, 5.1 to 0.43 at 3,000, 18 to 0.49 at 9,999, 35 to 0.57 at 20,000 and 68 to 0.93 at 40,000. `EXPLAIN`
  shows the scaled cost. A query whose quals leave the seq scan few rows to fetch is scaled less, and not at
  all when the index rescores as many (a mode-L key, a flat index); inline vectors are priced as before. No
  reindex.
- **The planner picks the index for a selective key on out-of-line vectors.** It charged the index for the
  TOAST fetches of the rows it rescores, the seq scan nothing for the same rows, and priced a mode-H key for
  1,000 rescored rows where fewer match. The fetches both make are now left out of the index's estimate, and
  its pool is at most the key's matches. On 50,000 rows of 768-d `vector` (M1, a production build of Postgres
  19), ms a query: 2.2 to 1.2 for a 1 % key and 3.7 to 2.7 for 3 %, both at `random_page_cost = 1.1`, and 9.2
  to 2.6 for 10 % at the default of 4, where the first two still get the seq scan. A key beside a `WHERE` that
  leaves few of its matches keeps the seq scan. No reindex.
- **The worker rebuilds a flat index that outgrew its threshold.** Once inserts have grown a flat index to
  twice its `small_n_threshold` (2,000 rows under the new default) and its table's statistics show the
  threshold's worth of vectors (`pg_class.reltuples` less the vector column's share of NULLs, which
  autovacuum and `ANALYZE` keep), the background worker schedules it as `cubelet.schedule_maintenance(idx)`
  would, with its own role as `scheduled_by`, and its `REINDEX CONCURRENTLY` makes it lists; the index then
  stays scheduled at the default threshold. Before, it stayed flat until someone ran `REINDEX`. The
  statistics keep out a small table whose inserts were deleted or rolled back since: the index counts those
  too, and a rebuild would leave it flat. Where they hold already, the insert that warns wakes the worker,
  so the rebuild starts at once and not after the worker's nap or respawn (up to about 20 s at the default
  naptime), with one such round per database per `cubelet.worker_naptime_ms`; for this a preloaded
  pg_cubelet now keeps a few bytes of shared memory. `cubelet.auto_maintain = off` stops it; to keep an
  index flat, raise its `small_n_threshold` (`ALTER INDEX .. SET`). The insert that reaches twice the
  threshold still warns, and while the index is not rebuilt (no worker runs, which `cubelet.doctor()` now
  warns of on `worker` for such an index too, or `auto_maintain` is off) the warning repeats at each
  doubling after (4,000, 8,000 rows), no longer at every multiple: an index made on an empty table warned
  99 times through a load of a million rows, and would 999 times under the new default. An index built
  before the new default keeps its threshold until rebuilt.
- **The worker rebuilds a scheduled flat index only into lists.** A rebuild that leaves a flat index flat
  changes nothing but to join the lists VACUUM split; on a small table the next few inserts made it due again.
  Whatever its threshold, a round now rebuilds a flat index only once inserts have grown it to twice its
  `small_n_threshold`, and not while the table's statistics say the rebuild would stay flat.
  `cubelet.maintenance_status()` shows no debt for it.
- **A NaN distance sorts last in exact scans and inserts.** A row or centroid so large its products
  overflow could come first from a flat index or a selective filter's exact scan, or win an insert's list, when
  the NaN had its sign bit set (as x86_64 makes it).
- **`cubelet.build_parallelism`'s default is half the cores**, no longer capped at 8: larger machines build
  with more threads. To use fewer, `SET` it for a session's builds, or `ALTER SYSTEM` / `ALTER DATABASE .. SET
  cubelet.build_parallelism` for the `auto_maintain` worker's REINDEXes, which a session's `SET` does not
  reach.
- **Faster builds.** k-means and the build's assign pass rank centroids four rows against three at a
  time (NEON or AVX2+FMA) and let the exact distance decide wherever the fast key's rounding leaves doubt, and
  k-means stops at a fixed point: the same index as before, faster. 100,000 x 768-d, 1,000 lists, 4 threads
  (M1): k-means training 21.9 s to 7.7 s (L2) and 32.6 s to 5.1 s (cosine).
- **`CREATE INDEX CONCURRENTLY` and `REINDEX INDEX CONCURRENTLY`** build a pg_cubelet index without blocking
  writes; both were refused before. A flat index (below `small_n_threshold`) now stores a record per row, as a
  clustered one does, so the build's catch-up step finds the rows it already holds. A maintenance schedule
  moves to the index `REINDEX CONCURRENTLY` swaps in, unless the table has another index of the same
  definition or the new index was scheduled meanwhile; one that fails after its swap leaves the schedule on
  `<index>_ccold`, and the worker's next round moves it to the new index (and, with `auto_maintain` on, drops
  `<index>_ccold`). While a `REINDEX CONCURRENTLY` runs in its database, or a session there has
  `track_activities` off (the worker reads `pg_stat_activity`), the worker purges no schedule of a dropped
  index: the one the REINDEX is about to move stays. A cancel or a termination while the copy looks up the
  index it copies ends the REINDEX.
- **`cubelet.auto_maintain` is on by default**: the worker now looks after an index scheduled with
  `cubelet.schedule_maintenance` without a separate opt-in; an unscheduled index is never rebuilt, but for
  a flat one that outgrew its threshold (above). To keep scheduled indexes reporting only, `ALTER SYSTEM SET
  cubelet.auto_maintain = off` (or `ALTER DATABASE .. SET`) before upgrading.
- **The worker's scheduled REINDEX is `CONCURRENTLY`**, so writes go on during it; a failed one drops the
  copy it left. `cubelet.maintain_concurrently = off` (superuser only) restores the plain, blocking
  REINDEX, which is faster and needs half the extra disk.
- **A shutdown or `pg_terminate_backend` ends the worker's REINDEX** at its next interrupt check, aborting
  it; it used to wait until the rebuild finished. With `auto_maintain` on, the next round drops the invalid
  `<index>_ccnew` or `<index>_ccold` an interrupted or failed `REINDEX CONCURRENTLY` of a scheduled index
  left, whoever ran it, unless another session builds, vacuums or analyzes the table. A drop waits at
  most 5 s for a lock, then is retried the next round.
- **The k-means sample is drawn in memory proportional to its size** (24 bytes a sample row), not 8 bytes a
  table row (800 MB at 100M rows). A given `seed` now trains on different rows than pg_pinecone's.
- **`halfvec` columns.** `halfvec_cosine_ops`, `halfvec_l2_ops` and `halfvec_ip_ops` index pgvector's
  `halfvec` (0.7.0 on), and `cubelet.create_index` picks them for a `halfvec` column. The index is the one a
  `vector` column of the same values gets, and
  the planner prices its heap fetches as inline up to 1,000 dimensions, where a `halfvec` stays out of
  TOAST. `ALTER EXTENSION vector UPDATE` to 0.7.0 adds the opclasses; `cubelet.doctor()` warns when pgvector
  has `halfvec` but they are missing: run `SELECT cubelet._install_opclasses()`.
- **Renamed: pg_cubelet, a fork of pg_pinecone (native engine only).** Extension, library and crate
  `pg_cubelet`; access method `USING cubelet`; schema `cubelet`; settings `cubelet.*`; message prefix
  `pg_cubelet:`; default index name `<table>_<column>_cubelet_idx`. Operator class names are unchanged; the
  on-disk format is not: one metapage layout (tag 9, no `mode` byte) for filtered and unfiltered indexes,
  and the list page layout below. A pg_pinecone index's metapage is an unknown version: every scan and
  insert refuses it until a `REINDEX`. There is no `ALTER EXTENSION UPDATE` from pg_pinecone. In-place upgrades
  start at 0.1.0; the next release brings `pg_cubelet--0.1.0--<new>.sql`. Not affiliated with Pinecone Systems;
  see NOTICE.
- **PostgreSQL 19 only.** pg_pinecone's PostgreSQL 17 and 18 support is dropped: the `pg17` and `pg18`
  features, `make` and the PGXN metadata accept 19 alone.
- **Only the native engine.** pg_cubelet is the `cubelet` index access method (IVF lists of RaBitQ codes,
  built and queried in-process) and its maintenance. Not carried over from pg_pinecone: the document lane
  (`track_docs`, `search_docs`, `headline`, the ad-hoc document API and the rest),
  `embed`/`embed_batch`/`rerank`, `set_api_key`/`clear_api_key`, `user_agent()`, the `pgvector` engine
  (`create_index(engine => 'pgvector')`, `set_engine`) and `track`/`topk`/`untrack`/`status`. The
  `pg_pinecone-client` crate goes with them, and so do its dependencies (`ureq`, `tokio`, `serde_json`,
  `wiremock`): the extension makes no network request.
  - `cubelet.create_index(tbl, col, metric, index_name, filter_column)` builds a native index
    (pg_pinecone's had `engine`, `pinecone_index`, `pinecone_namespace`, `attach_unchecked` and
    `partition_column` too).
  - `cubelet.doctor()` takes no argument and checks the install, the operator classes, indexes this build
    cannot read, the worker and parked maintenance.
  - `pinecone._debug_local_list_pages` is now `cubelet._debug_list_pages`.
  - No `mode` reloption: drop `WITH (mode = 'local')` (or `'auto'`) from `CREATE INDEX`; naming it is
    `22023 unrecognized parameter "mode"`.
  - No `k_bits` reloption (ignored since pg_pinecone 0.10): drop `WITH (k_bits = ...)`; naming it is
    `22023 unrecognized parameter "k_bits"`.
  - `pinecone.outbox_max_attempts` is now `cubelet.maintenance_max_attempts`. No counterpart for
    `pinecone.api_key`, `control_plane_url`, `timeout_ms`, `source_tag`, `sync_mode`, `backfill_round_ms`,
    `am_min_topk`, `am_max_topk`, `am_cloud`, `am_region`, `scan_factor` and `max_candidates`.
- **Fixed: an `INSERT` or `UPDATE` could fail with `pg_cubelet: metapage cache missing before directory read`
  (XX000).** A relcache invalidation arriving mid-insert, such as one queued by a concurrent `VACUUM` or
  `ANALYZE` and processed when the insert decodes a TOASTed vector, freed the index's cached metapage. The insert
  now reads the metapage again.
- **Fixed: a corrupt-index error is raised with the page released.** An insert, scan or `VACUUM` that met a
  corrupt page, or an index of an unknown format, raised the error while still holding the page's buffer
  lock, where its catalog lookup could wait uncancellably. An ERROR inside `VACUUM`'s delete callback now
  unwinds through the sweep instead of jumping past it.
- **An insert logs its record, not its page.** A list page now gives each of its arrays a full page's slots
  (page layout 2), so an insert writes its record in place and WAL logs those bytes; before, it rewrote the
  page and logged an image of it. At 768 dimensions an insert writes about 4 KB of WAL instead of 10 KB, heap
  row included (between checkpoints the index's share falls from about 7 KB to under 1 KB). An index of
  layout 1 (pg_pinecone 0.10 to 0.13, and pg_cubelet's development builds) has an older metapage too, and
  is refused with it (above).
- **Clearer errors.** A heap vector whose dimension differs from the index's is 22000 (was XX002) and its
  HINT names the row; an unknown metric or filter-kind byte in the metapage is XX002 with a `REINDEX` hint
  (was XX000); `create_index`'s missing-column errors and `CREATE INDEX` on a non-vector column get a HINT.
  The default index name is cut at 63 bytes, not characters.
- **`cubelet.force_scan_mode` is checked at `SET`.** It is an enum setting now: an unknown value is 22023
  when set (was an error at the next filtered scan), and `''` is no longer accepted; use `auto`.
- **An index of a format or page layout this build does not read is refused before any of its fields are
  read.**
- **PostgreSQL 19**, and only 19. pgrx moves to 0.20.1 (Rust 1.99.1+), so source builds need `cargo-pgrx`
  0.20.1. PGXN recommends pgvector 1.0.0.
- **No release or Docker publish workflows.** Nothing in this repo builds, signs or publishes release
  tarballs, the SBOM, the PGXN upload or Docker images anymore.
- **No more Postgres.app package.** Releases no longer include the Postgres.app installer
  (`pg_pinecone-pg18-<version>.pkg`).
- **`cubelet.mode_l_threshold` defaults to `0.01` (pg_pinecone's `pinecone.mode_l_threshold` was `0.03`).** A native filtered scan whose key matches
  1 to 3 % of rows now takes the IVF path (mode H) instead of the exact filter-first scan (mode L), whose cost
  grows with the matching rows. On 1M x 768-d (GCP `n2-highmem-16`, PostgreSQL 17.12 release, Cohere and wiki_dpr)
  a 2 % key fell from 96 to 143 ms p50 to 16 to 25 ms, at recall 0.994 to 1.000; the worst cell (a 1.02 %
  correlated key queried from outside its region) reads 0.976. Mean p50 over the 18 cells per corpus fell from
  57 / 45 ms to 27 / 22 ms. Keys at or below 1 % keep the exact scan (mode H fell to 0.914 at 0.5 %).
  `SET cubelet.mode_l_threshold = 0.03` restores the old routing. No catalog change.
- **The planner prices a native index's constant filter key by its selectivity.** It used to give a 1 %
  and a 10 % key the same cost, so it could pick the exact filter-first scan (mode L) where the sequential
  scan was faster (1M x 768-d, 1 % key: 33 to 34 ms against 17 to 20 ms). `amcostestimate` now reads the
  stats sketch the scan reads and prices the mode the scan will pick; a `$1` in a generic plan keeps the old
  price. No catalog or on-disk change.
- **Errors carry a real SQLSTATE and a HINT.** A user-facing error used to be `XX000` with the fix appended
  to the message after ` — `; it now has the SQLSTATE of its class (22023 bad argument, 22000 bad vector,
  55000 wrong state, 0A000 unsupported, 42501 privilege, 42703/42804/42809 missing column, wrong type, not a
  pg_cubelet index, 54000 limits, XX002 corrupt native index, whose HINT is `REINDEX INDEX <name>`) and the
  fix as the HINT line. The message prefix is unchanged. **Upgrade note:** an application that matches on
  SQLSTATE `XX000` or on the full message text (including the ` — do X` tail) should match on the new
  SQLSTATE or the prefix instead; [reference.md](docs/reference.md#errors) lists them. No catalog change.
- **`COMMENT ON` the public SQL API.** Every public function and table in schema `cubelet` has a one-line
  comment with an example call, so `\df+`, `\dt+` and `obj_description()` describe it.
- **A malformed `vector` value is refused.** A value whose dimension its length does not hold (corrupt
  data, or another type's datum) raised no error and was read past its end; it is now `22000`
  naming the row, the query vector or the inserted vector.
- **`cubelet.index_drift` and `index_calibration` name a table dropped mid-call.** They raised Postgres's
  `relation with OID N does not exist`; it is now `42P01` naming the index, with a hint to check it.
- **A build logs its phases at `DEBUG1`.** With `client_min_messages = debug1`, `CREATE INDEX` and `REINDEX`
  print one line with each phase's wall time (count, sample, k-means, scan, write, calibrate; a flat index:
  count, scan, write) and, on Linux, the backend's `RssAnon` at its end and its peak. A second line says
  whether the build's sort fit in memory or how many kB it wrote to disk. Nothing new at the default level.
- **A build stays within `cubelet.build_work_mem`**, a new setting: 256 MB unless set, at least 64 MB, with
  no maximum of its own (k-means takes a batch of its sample at a time, which 256 MB holds at 1,000 lists:
  more goes to the sort and to holding a small table, which the build reads a second time instead, with a
  NOTICE, if the system refuses the memory). `maintenance_work_mem`, which also sizes `VACUUM` and every
  other index's build, does not change a build. No session's `SET` reaches the worker's `REINDEX`: `ALTER
  SYSTEM` or `ALTER DATABASE .. SET` it there. K-means keeps at least 10 sample rows a list: about 140 MB
  at 100M rows of 768-d, whatever the setting, beside the sample's draw and sort (up to three eighths of
  the setting). A build used to hold every row until its pages were written (3.2 GB a million rows at
  768-d). Now it counts the table, trains k-means on a sample, then encodes the rows in batches into
  Postgres's external sort, which runs to temporary files past its memory (`temp_tablespaces`; about 126
  bytes a row at 768 dimensions, 21 more with a filter column), and writes the lists from the sort.
  Calibration reads the lists it wrote. A table that fits half the memory is read once and held. If a full
  batch of the k-means sample (100,000 rows) does not fit, the batches are smaller; the reference lists the
  least to set for a full batch by dimension. A sort `temp_file_limit` or a full disk stops is `53400` or
  `53100` with a hint. The same seed, table and `cubelet.build_work_mem` give the same index at any
  `build_parallelism`. A concurrent build whose table lost every row between its passes builds a flat index
  and says so in a NOTICE.

## 0.13.0 — 2026-11-16

- **`pinecone.doctor()`: a one-call setup and health check.** One row per check (`check_name`, `status` of
  `ok`/`warn`/`fail`, `detail`, `hint`): library against catalog version, `shared_preload_libraries`, pgvector,
  which credential applies (never the key), the control-plane URL, one authenticated request to Pinecone (a
  network failure, a refused key and a plan refusal are told apart), the worker, the outbox and failed
  partitions. `doctor(remote => false)` makes no request. New function, so the `0.12.1`→`0.13.0` upgrade
  script creates it.
- **The control-plane URL must be `https://`** (plain `http://` only to `localhost`, `127.0.0.0/8` or
  `::1`), so the API key is never sent in cleartext. `pinecone.set_api_key` and
  `SET pinecone.control_plane_url` refuse anything else, data-plane hosts get the same check, and the
  client no longer follows redirects (they would carry the `Api-Key` header to wherever they pointed).
  **Upgrade note:** a key stored with a non-loopback `http://` URL stops working as soon as the server
  restarts on the new library, before `ALTER EXTENSION UPDATE`: remote calls fail and the outbox parks.
  Re-run `pinecone.set_api_key('<key>', 'https://api.pinecone.io')`, then `pinecone.outbox_retry(tbl)`.
  No catalog change.
- **Signed, attested releases.** Every tarball, the PGXN zip, the Postgres.app package and a CycloneDX
  SBOM (`pg_pinecone-<version>.cdx.json`, attached to the release) carry GitHub build-provenance
  attestations; the Docker images are also signed with keyless cosign. Verify with `gh attestation verify`
  or `cosign verify`, pinning the signer to `main` or a `v*` tag: see "Verifying releases" in the README.
- **On PGXN.** A `Makefile` and `META.json` let `pgxn install pg_pinecone` (or `make && make install`)
  build from source against the `pg_config` on `PATH`; the release uploads the source zip.
- CI polices dependency licenses, sources and advisories with `cargo-deny` (replacing `cargo audit`).

## 0.12.1 — 2026-11-08

- Re-release of 0.12.0 under a fresh tag; the `v0.12.0` GitHub tag was burned by immutable releases.
  No extension code changes since 0.12.0 (the fix was to the release workflow).

## 0.12.0 — 2026-11-08

- **Hosted (integrated) embedding on the document API, including Google's `gemini-embedding-2`.**
  Declare it as a column option — `pinecone.track_docs('docs', text_columns => '{"body": {"embed":
  {"model": "gemini-embedding-2"}}}')` — and Pinecone embeds that column's text server-side on every
  write and every query; `pinecone.search_docs('docs', 'query text', mode => 'embed')` then ranks by
  meaning, with no pgvector column and no `pinecone.embed` call. The same `embed` field works on the
  ad-hoc document API (`pinecone.create_doc_index` / `upsert_docs` / `search_doc_index` with a
  `{"type": "embed"}` clause). Hosted embedding is remote-only: `search_docs(engine => 'local')`
  refuses `mode => 'embed'` (Postgres FTS can't run the model) with a pointer to `engine =>
  'remote'`. `gemini-embedding-2` is not on the standalone `pinecone.embed` API and needs a Builder
  (or higher) Pinecone plan; a plan/permission refusal now surfaces Pinecone's own message instead
  of a generic auth error. Walkthrough: [docs/tutorial-gemini-document-search.md](docs/tutorial-gemini-document-search.md).
  The model rides in the existing `text_columns` options, so there is no catalog change (the
  `0.11.0`→`0.12.0` upgrade script is empty).

## 0.11.0 — 2026-10-26

- **`native` is the default engine of `pinecone.create_index`** (it was `pgvector`). The gate the README tied the
  default to is met: on the 1M x 768-d box (AWS `r6id.4xlarge`, 2026-10-19, one client, PostgreSQL 17), native takes
  1.12 / 1.74 ms p50 at recall 0.95 / 0.99 (its calibrated default: 0.958 at 1.29 ms) against hnsw's 1.59 / 3.86 ms;
  its index is 136 MB against 4,094 MB and builds in 39 s against 62 s, and the filtered cells were already native's.
  `engine => 'pgvector'` and `'remote'` and `CREATE INDEX` are unchanged: a script that relied on the old default
  says `engine => 'pgvector'`. Create the index after the bulk load: below `small_n_threshold` (10,000 rows) a native
  index is flat, an exact scan, until `REINDEX`.
- **`set_engine(tbl, 'native')` moves an hnsw index `create_index` built to native** (it refused: "not supported
  yet"). To move an index created before 0.11.0 to native: `SELECT pinecone.set_engine('docs', 'native')`. It builds
  the native index while reads keep the hnsw one, drops the hnsw index and gives its name to the native one; the table
  then leaves `status()` and `topk`, like any native table. A table `track` or `promote` also registered is refused;
  `pgvector -> remote` goes through `native`.
- **Fix: `DROP INDEX` of an hnsw index `create_index` built (or `DROP TABLE`) kept its `pinecone.tables` row**, so
  `create_index` refused the table (`already managed with engine 'pgvector'`). The `sql_drop` event trigger now deletes
  that row with the table's last hnsw index; a row `track` or `promote` also owns stays.
- **Fix: a native inner-product index put most rows of offset data in one list** (16,384 of 20,000 on a 256-d set
  with a norm-10 offset), so a query read most of the table. Rows are now clustered and assigned by L2, and lists are
  still ranked by inner product: at 1,000 rows scanned, recall@10 on that set goes from 0.17 to 0.92. No format
  change, but `REINDEX` an inner-product native index built before: it keeps its skewed lists, and a row inserted
  after the upgrade is placed by L2 against its old centroids, which queries may probe late.
- **First in-place upgrade, 0.10.0 to 0.11.0** (`pg_pinecone--0.10.0--0.11.0.sql`): the script replaces
  `pinecone.create_index` (the new default) and `pinecone._on_sql_drop` (the fix above), and deletes the rows 0.10.0
  kept for hnsw indexes dropped under it. Indexes already built stay as they are (an hnsw index made under 0.10.0
  too). Install, restart, then `ALTER EXTENSION pg_pinecone UPDATE`
  ([runbook](docs/runbook.md#upgrading-from-0140-and-later)): until the update runs, a call without `engine` still
  builds hnsw.

## 0.10.0 — 2026-10-17

At a glance:

- **Renamed: `pinegres` is `pg_pinecone`**, and everything SQL-visible is `pinecone` (`pinecone.topk(..)`,
  `SET pinecone.api_key`, `USING pinecone`). No upgrade from `pinegres`: reinstall (below). From 0.10.0 on,
  upgrades are in place: install, restart, `ALTER EXTENSION pg_pinecone UPDATE`.
- Native engine on public algorithms: RaBitQ codes, a blocked scan with an error-bound early stop, and
  every build calibrates its probe count and rescore pool to `target_recall` (on rows, or on a table of
  real queries via `calibration_queries`). On the 1M x 768-d box the default query went from 7.1 ms p50
  at recall 0.95 to 1.3 ms, before the blocked scan's further 20 to 40 %.
- Remote engine: backfill rounds without naps and requests sized to Pinecone's limits, 847 rows/s end
  to end at 768-d (was 55); `LIMIT 100` is one request.
- Apache License 2.0.

- **Renamed: `pinegres` is `pg_pinecone`.** The package is `pg_pinecone`: `CREATE EXTENSION pg_pinecone`,
  `shared_preload_libraries = 'pg_pinecone'`, the library, the crates, the tarballs
  (`pg_pinecone-<version>-pg17-linux-x86_64.tar.gz`). Everything SQL-visible is `pinecone`: the schema
  (`pinecone.promote(..)`, `pinecone.topk(..)`, `pinecone.status()`), the settings (`SET pinecone.api_key`,
  `pinecone.worker_naptime_ms`), the index access method (`USING pinecone`) and the default index name
  (`<table>_<column>_pinecone_idx`); the scripts' variables are `PG_PINECONE_*`. Postgres cannot rename an
  installed extension, so **there is no upgrade from `pinegres`: drop it and set `pg_pinecone` up as a new
  install** ([runbook](docs/runbook.md#upgrading-from-pinegres-090-or-earlier)). From 0.10.0 on, upgrades are
  in place.
- **License.** The repository is licensed under the Apache License 2.0 (`LICENSE`); the earlier
  binary-only terms are withdrawn.

### In-place upgrades from 0.10.0 on

- `ALTER EXTENSION pg_pinecone UPDATE` takes a release to the next without dropping the extension: every
  release from 0.10.0 on ships `pg_pinecone--<prev>--<new>.sql` in its tarballs. Install the new files,
  restart Postgres, then update: the worker idles until `pinecone.worker_version()` shows equal versions.
  See the [runbook](docs/runbook.md#upgrading-from-0140-and-later).
- Every PR proves the upgrade: CI upgrades the latest release's tarball (install, restart, update) under a
  fixture of all lanes (`upgrade-test`, `scripts/upgrade-drill.sh`) and compares the catalog and the fixture's
  own schema. Until v0.10.0 is tagged there is nothing to upgrade from and the job skips its drill (the
  script tooling is still tested); the drill ran against `pinegres` 0.9.0 before the rename.
- `scripts/upgrade/diff-schema.py` proposes the upgrade script from two generated schemas. Rules for
  schema changes: [`docs/contributing.md`](docs/contributing.md#schema-changes-and-upgrade-scripts).
- The access-method metapage carries a format version, so a later on-disk change is refused with `REINDEX`
  instead of misread: 0.10.0 writes format 3, a newer one raises 55000 `REINDEX it`, and
  `pinecone.index_format(idx)` reports it. See the [reference](docs/reference.md#index-format-version).

### Remote engine: backfill and fetch sizing

- **Backfill rounds without naps.** The worker runs the chunks of a vector table's backfill (an access-method
  index by heap block, `promote` by primary key) back to back until `pinecone.backfill_round_ms` (1 s) is
  spent, at least one per round, as it does for document backfills and partition rebuilds, and starts the next
  round at once while a backfill, a partition rebuild, a `recover_from_remote` or a document backfill has
  chunks left. It ran one chunk, then napped `pinecone.worker_naptime_ms` (2 s): 43 to 55 rows/s at the
  defaults on the 0.9.0 box, four fifths of every round asleep. It now naps when its queues are idle or what
  is left is blocked (a table in backoff or parked, a failed partition). Against a mock that answers in 50 ms,
  20,000 rows took 21 s on the trigger lane (11 rounds, 10 naps) and 38 s on the access method (19 rounds,
  18 naps); they take 1.3 s. The requests, the cursors and the flip to `remote` are unchanged, a chunk that
  fails mid-round leaves the cursor at the last good one, and live writes still go out first in every
  round. See the [reference](docs/reference.md#backfill-rate).
- **Upsert requests are sized to Pinecone's limits.** A request holds as many vectors as fit 1,000 records and
  2 MB, counted as Pinecone counts it (4 bytes per value, the id, the metadata; a 1.9 MB budget): 610 at 768
  dimensions, 307 at 1,536, 1,000 at 384. 0.9.0 budgeted the JSON text, each float at twice its digits, and
  sent 99 vectors of 768 values (2.2 MB of JSON). The body is now compact JSON with each float in its
  shortest form (22 KB a 768-d vector became 8.5 KB), document requests included, so a 768-d request is about
  5 MB on the wire: mind a proxy with a lower body limit. An access-method chunk ends before the heap block
  that would overflow its request, instead of sending the overflow as a second, small request. 6,000 rows of
  768 values are 10 requests on the trigger lane (were 61) and 11 on the access method (were 89); live
  writes are packed the same way (1,300 such rows: 3 requests, were 8). Measured on the box (6,000 rows x 768-d,
  defaults, a fresh serverless index): 847 rows/s from `create_index` to worker idle, 1,475 from the first
  request to the last response, against 43 to 55.
- **`pinecone.am_min_topk` defaults to 100 (was 50).** Postgres 17 and 18 tell an index access method
  nothing of the `LIMIT` above it, so the first request cannot be sized to it: `LIMIT 100` took two (50,
  then 200: 35.3 ms against 17.7 ms in the 0.9.0 box run, and half the accepted queries per second). At 100
  any `LIMIT` up to 100 is one request. It costs about 0.3 to 0.9 ms per query at a `LIMIT` of 50 or less
  (the 0.9.0 box cells at 1M and 100k rows; read units do not depend on `topK`). `SET pinecone.am_min_topk
  = 50` restores 0.9.0. The regrow ladder is 100, 400, 1,600, 6,400, 10,000.
- **Docs.** Reads are not retried on a 429 or a 5xx, and what to do about it
  ([runbook](docs/runbook.md#reads-that-get-a-429)); Pinecone's per-namespace read ceiling is soft and per
  namespace; the backfill rate of each lane at the default naptime.

### Native engine: quick wins

"Box" is the 0.10 profile on one AWS `r6id.4xlarge` (PostgreSQL 18.6, wiki_dpr 1M x 768d, one client, p50);
details in the [reference](docs/reference.md#native-engine-probe-count-pool-and-storage-plain).

- **SIMD exact distances.** L2, dot and cosine run on AVX-512F (Ice Lake, Zen 4 and later), AVX2+FMA or
  NEON, with a portable fallback, instead of one sequential f32 sum that waits on every add: a 768-d
  distance takes 37 ns where it took 348 (cosine 58 ns, was 1,014; Apple M4 Max). On the box the loop
  cost 1.1 ms in the rescore and 0.95 ms ranking the 1,000 centroids of each 11.45 ms default query.
  k-means and inserts use the kernels too. Each path is checked against the scalar one once per process;
  they agree to about 1e-6 relative, not bit for bit, so an index built from one seed can differ between
  CPUs (not between thread counts). Microbench: `cargo run --release --bin distance` in
  `bench/vector/kernels`.
- **`STORAGE PLAIN` notice.** `CREATE INDEX` and `create_index(.., engine => 'native')` print the
  `ALTER TABLE .. SET STORAGE PLAIN` statement when a vector column of 501 to 1,997 dimensions is
  `EXTERNAL` or `EXTENDED`: every rescored row then pays a TOAST fetch, 0.65 ms per 200 rows on the box
  (2.96 to 2.29 ms per query at pool 200 and 20 lists). The column is never changed; `VACUUM FULL` moves
  the existing rows. All three together, on a patched 0.9.0 (20, 25 and 50 lists, pools of 200, 300 and
  500): 1.38, 1.53 and 2.30 ms at recall 0.956, 0.973 and 0.990, against 11.45 ms at 0.998.

### Native engine: calibrated defaults

- **`CREATE INDEX` and `REINDEX` calibrate the probe count and the rescore pool.** The quick wins'
  constants (26 lists, 300 rows) held on wiki_dpr 1M x 768d and nowhere else: recall@10 0.912 on SIFT1M,
  0.648 on a harder synthetic corpus, 0.28 behind a 1 % pushed key with `iterative_scan = off`, `LIMIT 100`
  0.84 (box measurements of those defaults). A clustered index now draws `min(200, 2 % of the rows)`
  held-out rows as queries (at least 50; fewer above a million rows; 1.7 s at a million 768-d rows with
  eight workers, 0.04 s at 20,000), computes their exact top 10 and keeps the cheapest
  `(nprobe, pool)` of a fixed grid (probes 8, 12, 16, 25, 37, 50, 75, 100, 150, 200 and on to `n_lists`;
  pools 100, 200, 300, 500, 1,000, 2,000; cost = codes scanned + 100 per rescored row) whose sample
  recall@10 (a row is left out of its own search), less two standard errors, reaches the target plus a
  0.01 safety offset (the plain target when no pair does; the offset stops halfway to 1.0, so 0.99 asks
  for 0.995). The winner's probe count is then bisected back toward the grid value below it (at most four
  more scans of the sample). A NOTICE says what it chose; the pair and the sample recall live in the
  metapage (no format change: format 3 is new in 0.10).
  [Reference](docs/reference.md#native-engine-calibrated-defaults).
- **`target_recall`** reloption: default 0.95, 0.5 to 0.999 (SQLSTATE 22023 outside); `ALTER INDEX .. SET`
  applies at the next build.
- **`calibration_queries`** reloption (`'schema.table'` or `'schema.table(column)'`): calibrate on a sample of
  your own queries instead of table rows, for workloads whose queries are unlike their rows (questions
  against passages). On wiki_dpr 1M six builds read fresh recall@10 0.913 to 0.958 calibrated on rows and
  0.965 to 0.981 calibrated on 200 held-out vectors. Up to 200 queries are drawn by `seed` (at least 50),
  their exact top 10 is taken over the whole table with nothing left out, and the grid, offset and
  refinement are unchanged. The table is read as the table's owner (a superuser's `REINDEX`,
  `reindex_native_indexes()` and the maintenance worker never read what the owner cannot); at `CREATE INDEX`
  a table that cannot be used is an error, at a rebuild a WARNING and the build falls back to table rows
  (an error raised while reading, a view's function, is reported by its SQLSTATE and logged, not echoed to
  the rebuild's runner). A table over 100,000 rows is refused by a count, not the planner's estimate alone;
  a foreign table is refused. `ALTER INDEX .. SET` applies at the next `REINDEX`.
  [Runbook](docs/runbook.md#calibrate-with-real-queries).
- **`pinecone.index_calibration(index)`** (new; callable once Postgres has restarted onto 0.10) returns the
  probe count and pool a scan uses by default and what the build measured (`calib_nprobe`, `calib_pool`,
  `calib_recall`, `calib_samples`, `calib_reached`, `target_recall`) and what the sample was made of
  (`queries_source`: `rows`, `table` or `fallback`; `queries_count`). Needs `SELECT` on the table.
- **Fallbacks.** A flat index scans exactly and a table below 500 rows is not calibrated (its sample would
  be a tenth of it): they keep the 0.9.0 constants, `ceil(4 x sqrt(n_lists))` lists and 1,000 rows, which
  the function reports. A target no pair reaches keeps the cheapest pair near the best recall and says so.
  The `max(ceil(0.8 x sqrt(n_lists)), 25)` probe rule and the pool of 300 are gone.
- **Overrides.** `rescore_multiplier` now defaults to 0 (calibrate); set, it pins the pool and the build
  calibrates the probe count for it. `pinecone.scan_fraction` and `pinecone.rescore_multiplier` still win
  on every path. A scan with a pushed key keeps the 0.9.0 pool (1,000 rows) unless one is pinned, and an
  iterative scan its 0.9.0 list count: calibration measures unfiltered scans.
- **Limits.** By default calibration uses rows of the table as queries: a query set unlike the data
  (questions against passages) may land below the target (wiki_dpr rows read 0.01 to 0.04 above held-out
  queries; the 0.01 offset covers part of that): calibrate on real queries with `calibration_queries`, or use
  the knobs the docs give to measure and pin. It targets recall@10,
  and the pool it picks is often the 100-row minimum, so set `rescore_multiplier = 10` for `LIMIT 100`.
  Inserts do not recalibrate; `REINDEX` does.
- **The planner prices the scan it will get.** A scan with a pushed key is costed at the 1,000-row pool (the
  pinned `rescore_multiplier`, if any) and the ramped lists it uses, not the calibrated pair, and list pages
  are counted from the layout: 64 records a 768-d page and 48 at 1,024-d, where the estimate said 71 and 55.
  Session `SET`s of `pinecone.rescore_multiplier` and `scan_fraction` stay out of the estimate, so a sweep
  does not move plans.
- **A NaN distance ranks last in the calibration's exact truth, whatever its sign.** A NaN with its sign
  bit set sorted before every number (x86 makes one of the cosine distance's `inf / inf`, aarch64 one of
  the inner product's negated NaN), so rows of components near 1e20 became the true neighbours of every
  sample query (the scan ranks them last) and the build could report a target not reached or pick a wider
  pair.

### Native engine: RaBitQ codes (on-disk format 3)

- **A native index of an older on-disk format is offline until `REINDEX`.** The native engine stores
  RaBitQ codes (on-disk format 3), not the FJLT/SimHash sketch (formats 1 and 2, written by `pinegres` 0.9.0
  and by snapshots of main). Such an index is refused per entry point: the planner picks another plan (one
  WARNING per backend), a scan that is forced and every `INSERT` into its table raise 55000 `pg_pinecone index
  '...' has format version N (this build reads 3): REINDEX it`, `VACUUM` skips it with a WARNING,
  `pinecone.index_format()` reports `readable = false`, `promote_index` refuses it. `ALTER EXTENSION
  pg_pinecone UPDATE` lists them in a WARNING; `SELECT pinecone.reindex_native_indexes()` (new; returns
  `(index_name, outcome)`; `dry_run => true` only lists) rebuilds the ones the caller owns, about 4 minutes
  per million 768-d rows. Remote-mode indexes carry no codes and are unaffected. A `pinegres` index goes
  with `DROP EXTENSION pinegres` (the rename is a clean break), so a released install never meets this; the
  guard is for the next format change. Runbook:
  [Upgrading from 0.10.0 and later](docs/runbook.md#upgrading-from-0140-and-later).
- **RaBitQ** (Gao and Long, SIGMOD 2024), implemented clean-room from the paper. A record is a `D`-bit code
  (the dimension padded to 64, at least 256: 96 bytes at 768 dimensions) from a seeded random rotation of the offset to its
  list's centroid, three floats, the code's popcount and the TID: 116 bytes (125 with a filter column). A scan
  rotates the query once, quantises it to 4 bits per probed list and scores a list's records in blocks (AVX-512,
  AVX2, NEON or scalar, chosen at runtime); the estimate is unbiased and has an error bound, which ends the
  rescore of `auto`'s first batch early (see below). IP and cosine pick, per probed list, the centred or the plain form of the query, whichever has the
  smaller norm. The pool, the rescore, the iterative scan, the filter modes and `last_scan_stats()` are as
  before. [Reference](docs/reference.md#native-engine-rabitq-codes).
- **Minimum code width.** A column of fewer than 256 dimensions is zero-padded to 256 and gets a 256-bit
  code (a record is 52 bytes, 150 to a page), because the estimator's error shrinks with the square root of
  the code width whatever the data's dimension: a pool of 300 over every list read recall@10 0.919 on a
  synthetic 64-d mixture and 0.870 on 24-d uniform data behind a selective `WHERE` with 64-bit codes, 1.000 and
  0.925 with 256. Format 3 is new in 0.10, so no further bump. Inner product over data with a large common
  offset collapses into few IVF lists (a limitation of the list assignment, not of the codes).
- **`k_bits` is ignored** (the codes are `D` bits): still accepted, with a NOTICE at `CREATE INDEX` and
  `REINDEX`. A vector with a NaN or infinite component is refused at build and insert.
- **`VACUUM` of a native index honours `vacuum_cost_delay`**: the sweep calls `vacuum_delay_point()` between
  list pages (it ran unthrottled, autovacuum included).
- **The earlier random-projection code is gone** from the source (`projector.rs`, the Hamming kernel). Rule
  for new quantiser and scan code: [contributing](docs/contributing.md#provenance).

### Native engine: blocked scan and error-bound early stop

- **Breaking for snapshots of `main`: page layout 1.** A list page stores its codes in blocks (below), so a
  native index built between the RaBitQ codes and this change (format 3, layout 0) is refused like an older
  format: `has format version 3 with page layout 0 (this build reads layout 1): REINDEX it`. The layout is the
  second byte of the metapage's format word; `pinecone.index_format()` reports such an index as format 3,
  `readable = false`. No release is affected: 0.9.0 indexes are format 1 or 2 and need the `REINDEX` already.
  A page holds 64 records at 768 dimensions, 71 before (a block does not split), so a native index is about 10 %
  larger there; 150 up to 256 dimensions (163), 32 at 1,536 (38).
- **Blocked scan.** A page keeps its records in blocks of 64, 32 or 16, byte-interleaved (the widest width that
  fits most records on a page: a 64-record block of 1,024-d codes would not fit one). The query is expanded
  into one 16-entry table per four coordinates and a lookup (`vpshufb`, `tbl`) adds a nibble of 16 to 64
  records at once, as in FastScan (VLDB 2015); each kernel is checked against the scalar one when the backend
  first scans. Estimates and bounds are bit-identical to the one-record path. At 768 dimensions the kernel takes
  2.0 (AVX-512), 2.7 (AVX2) and 2.4 (NEON) ns a record against 14.4, 20.5 and 7.4 for AND+popcount; the scan
  phase of a 26-list probe set (kernel, scoring, candidate buffer) takes 9.7 ns a record on Ice Lake, from 32.5
  (3.4x; 4.2x at 256 dimensions, 1.8x at 1,536) and 5.3 on an M4 Max, from 11.6. A pushed key tests a block's
  stored filter values at once; a block with no match is not scored. VACUUM compacts a page into blocks.
- **Early stop (`pinecone.scan_prune`, on).** The rescore walks the pool best estimate first, 32 rows at a
  time, and ends when no further candidate's lower bound (its estimate moved by twice the estimator's error,
  3.8 sigma) can beat the k-th best exact distance found (k = a tenth of the pool, at least 10). The
  estimator's own 1.9-sigma bound is too tight to prune with: up to 16 % of the queries on five synthetic sets
  lost a top-10 neighbour; at twice it none of 9,000 runs did. `rescore_multiplier x 100` stays the hard cap,
  and the walk goes on until `min(pool, 100)` rows are found. Ids and order equal the whole-pool rescore on
  four synthetic sets (200 queries each, pools of 100 to 1,000). At the calibrated pool of those sets, the
  100-row floor, nothing is saved; at a pool of 1,000 the scan rescored on average 32 to 77 % of it. **Only
  the first batch of `auto` stops early; an explicit `iterative_scan = off` rescores the whole pool, as 0.9.0
  did** (it is one batch, and the index cannot see a residual `WHERE` that filters it). A `LIMIT` above the
  rows `auto`'s first batch rescored, or a residual `WHERE` that discards some, makes the executor ask for
  more and `auto` goes on (next bullet); `SET pinecone.scan_prune = off` gives `auto`'s first batch the whole
  pool too. An iterative scan, mode L and the flat path are unchanged: an iterative scan rescores every batch
  whole, as a batch that left candidates out would hand them over later, after farther rows.
- **`pinecone.iterative_scan` defaults to `auto`: a `LIMIT` above the rescored pool is filled.** With the
  calibrated pool (100 rows) and the early stop, `LIMIT 200` on a native index returned 100 rows and no error
  (0.9.0's pool of 1,000 hid it). A native scan now returns `off`'s first batch, from the same lists and
  pool, with the early stop above (the same top `pool / 10` rows, a lower `rescored` in
  `last_scan_stats()`, a `LIMIT 10` that costs what it did or less), and only if the executor asks for more
  goes on as `relaxed_order`: it probes again from the nearest lists, leaving out the rows already returned,
  up to `pinecone.max_scan_tuples` rescored rows. On 20,000 uniform 6-d rows `LIMIT 200` and `LIMIT 1000`
  return 200 and 1,000 rows (100 and 100 before) at recall@200 0.93 (0.50); on 16-d uniform rows and a 32-d
  mixture it reads 0.83 and 0.80 (0.49, 0.48): rows after the first batch are the next best by estimate, so
  depth depends on the data and a larger `rescore_multiplier` buys more. A residual `WHERE` that passes few
  rows now reads up to the cap (20,000 rescored rows) before the scan ends: lower `pinecone.max_scan_tuples`, or
  `SET pinecone.iterative_scan = off` for the old "at most the pool". A remote index runs `off` as before;
  `relaxed_order` and `strict_order` are unchanged (they start with the 0.9.0 list count: 48 lists, not 8, on
  a calibrated 20,000-row index). See the [reference](docs/reference.md#iterative-scan).
- **`pinecone.last_scan_stats()`** gains `scanned`, `admitted` and `blocks_skipped` (the scan phase).
  [Reference](docs/reference.md#native-engine-blocked-scan-and-error-bound-early-stop).
- **Page parsers are fuzzed.** The list-page and directory-page parsers take 10,000 random and mutated pages
  each in the unit tests: no panic, and inconsistent counts are refused (`corrupt list page at block N`).

### Hardening

- **Release workflow token.** The build job (it runs the PR's build scripts on the dry-run trigger) has a
  read-only token that is not left in `.git/config`; only `create-release` and a new `upload` job, which runs
  after all six legs passed and never on a PR, hold `contents: write`. The tarballs reach `upload` as workflow
  artifacts.
- **rustls, h2 and chacha20 updated** for RUSTSEC-2026-0346 to 0349 and -0258 (and a yanked chacha20).
  `cargo audit` is clean but for `serde_cbor` (unmaintained, pulled in by pgrx).
- **A SIGTERM ends a vector backfill round after its current chunk.** The worker used to finish the round's
  budget first (`backfill_round_ms`, up to 60 s, plus a chunk) holding the table's lock. The budget is now
  also the round's, shared by its tables, instead of each table's.
- **`scripts/upgrade-drill.sh` fails if the base tarball has no `.sha256`** (it skipped the check silently);
  `UPGRADE_ALLOW_UNVERIFIED=1` accepts that, with a warning. CI keeps verifying.
- **`pinecone.reindex_native_indexes()` skips an index dropped meanwhile** instead of aborting the call and
  rolling back the rebuilds before it: each REINDEX runs in a subtransaction and the result lists
  `(index_name, outcome)`, `rebuilt` or `skipped` (it returned names). The call is still one transaction, so
  a rebuilt index stays locked until it returns: [runbook](docs/runbook.md#upgrading-from-0140-and-later).
- **Offline native indexes are rebuilt by scheduled maintenance.** With `pinecone.auto_maintain` on, a
  scheduled index below format 3 counts as drift 1.0 and is rebuilt in the worker's next round, whatever its
  threshold (it stayed offline until it had drifted).
- **A corrupt filter-stats page is refused, not allocated.** Its entry count went straight into an
  allocation (4 billion entries: 64 GiB, an abort where the OS refuses it). The count is now checked
  against the 256 the build stores and the page, and a filtered scan raises `corrupt stats page at block N`.
- **CI runs `cargo audit`** in the lint job; the one advisory it ignores is `serde_cbor` (unmaintained,
  pulled in by pgrx).
- **Dispatching the release workflow no longer replaces released tarballs.** `workflow_dispatch` against a
  release that has tarballs fails with a message unless `overwrite: true` is set; only a tag push
  re-attaches with `--clobber`.

## 0.9.0 and earlier

Releases 0.2 to 0.9 shipped under earlier names (0.7 to 0.9 as `pinegres`). There is no upgrade path across the
0.10.0 rename; see [docs/runbook.md](docs/runbook.md#upgrading-from-pinegres-090-or-earlier).
