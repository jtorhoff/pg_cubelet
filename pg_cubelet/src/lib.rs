use pgrx::prelude::*;

mod am;
mod catalog;
mod comments;
mod create_index;
mod doctor;
mod engine;
mod errors;
mod guard;
mod gucs;
mod maintain;
mod opclass;
mod pg;
mod spi;
mod vector;
mod worker;

::pgrx::pg_module_magic!(name, version);

#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    engine::cache::init();
    engine::options::init();
    gucs::init();

    // Background workers and shared memory are given out only while
    // shared_preload_libraries is processed: without the preload
    // indexes work but nothing runs maintenance (`cubelet.doctor()`
    // says so). Nor under pg_upgrade, as for autovacuum.
    if worker::should_register_launcher(
        pg::preloading(),
        pg::binary_upgrade(),
    ) {
        worker::register_launcher();
        worker::wake::init();
    }
}

// `#[pg_schema]` takes only an inline `mod {}`, so the thin
// `#[pg_extern]` wrappers live here and call into the crate modules.
#[pg_schema]
mod cubelet {
    use pgrx::{PgRelation, prelude::*};

    use crate::doctor;

    /// One row per install/health check: `check_name`, `status`
    /// (`ok`, `warn` or `fail`), `detail` and a `hint` with the
    /// fix. Covers the library/catalog version,
    /// `shared_preload_libraries`, pgvector and the access
    /// method's operator classes, indexes this build cannot serve or
    /// that too few live rows left uncalibrated, the CPU paths, the
    /// background worker and parked maintenance schedules. Runs as
    /// the caller; what the role cannot see is a `warn`, not a
    /// `fail`.
    #[pg_extern]
    fn doctor() -> TableIterator<
        'static,
        (
            name!(check_name, String),
            name!(status, String),
            name!(detail, String),
            name!(hint, Option<String>),
        ),
    > {
        TableIterator::new(doctor::doctor())
    }

    /// Which scan path the most recent pg_cubelet index scan in this
    /// backend ran: `'h'` (IVF probe + rescore, unfiltered or
    /// filtered mode H), `'l'` (exact: filtered mode L, filter first,
    /// or a flat index) or `'none'` (no scan yet).
    /// Backend-local; the filtered decision is also logged at
    /// `DEBUG1` with its selectivity estimate.
    #[pg_extern]
    fn last_scan_mode() -> String {
        crate::engine::scan::last_scan_mode_name().to_string()
    }

    /// What the most recent pg_cubelet index scan in this backend
    /// did: `batches` computed, `rescored` rows (exact from the
    /// heap), whether `cubelet.max_scan_tuples` ended it with the
    /// executor still asking, `deepened` (batches that rescored more
    /// of the probed lists instead of probing new ones) and
    /// `lists_probed`, then `scanned` records scored, `admitted` of
    /// them into the candidate buffer and `blocks_skipped` blocks
    /// that gave none. Under `auto` (`cubelet.scan_prune`) `rescored`
    /// is what the early stop left of the first batch's pool.
    /// Backend-local, like `last_scan_mode()`.
    #[pg_extern]
    #[allow(clippy::type_complexity)]
    fn last_scan_stats() -> TableIterator<
        'static,
        (
            name!(batches, i32),
            name!(rescored, i64),
            name!(capped, bool),
            name!(deepened, i32),
            name!(lists_probed, i32),
            name!(scanned, i64),
            name!(admitted, i64),
            name!(blocks_skipped, i64),
        ),
    > {
        let stats = crate::engine::scan::last_scan_stats();

        TableIterator::once((
            stats.batches as i32,
            stats.rescored as i64,
            stats.capped,
            stats.deepened as i32,
            stats.lists_probed as i32,
            stats.scanned as i64,
            stats.admitted as i64,
            stats.blocks_skipped as i64,
        ))
    }

    /// The `(old_relid, new_relid)` index pairs `REINDEX
    /// CONCURRENTLY` built in this backend since the last call,
    /// cleared: for the `_carry_schedules` event trigger
    /// (`maintain::carry`).
    #[pg_extern]
    fn _take_concurrent_copies() -> TableIterator<
        'static,
        (
            name!(old_relid, pg_sys::Oid),
            name!(new_relid, pg_sys::Oid),
            name!(ambiguous, bool),
        ),
    > {
        TableIterator::new(crate::maintain::take_concurrent_copies())
    }

    /// Diagnostic: every list page of a pg_cubelet index,
    /// `(list_idx, blkno, next_blkno, n_records, tids)`, `tids`
    /// rendered like `ctid::text` so they can be compared with the
    /// heap's ctids in SQL. `next_blkno = -1` marks a chain tail; an
    /// unlogged index reset by a crash reports no rows until it is
    /// rebuilt. Read-only, for chain-integrity
    /// checks and support triage.
    #[pg_extern]
    fn _debug_list_pages(
        index: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(list_idx, i32),
            name!(blkno, i64),
            name!(next_blkno, i64),
            name!(n_records, i32),
            name!(tids, Vec<String>),
        ),
    > {
        // Any relation is nameable via regclass: check the AM first
        // so block 0 of an unrelated relation is never read as a
        // metapage.
        let open = index
            .is_index()
            .then(|| {
                crate::engine::buffer::OpenIndex::open(
                    index.oid(),
                    pg_sys::AccessShareLock as pg_sys::LOCKMODE,
                )
            })
            .flatten();
        let Some(open) = open else {
            crate::errors::SqlError::new(
                PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
                format!(
                    "pg_cubelet: _debug_list_pages: {} is not a \
                     pg_cubelet access-method index",
                    crate::spi::format_sql(
                        "%I.%I",
                        &[&index.namespace(), &index.name()]
                    )
                ),
            )
            .hint("CREATE INDEX ... USING cubelet first")
            .raise();
        };
        let meta = crate::engine::metapage::read(open.index());
        let pages = crate::engine::vacuum::debug_list_pages(
            open.index(),
            &meta,
        );

        TableIterator::new(pages)
    }

    /// The worker version guard: `compiled` (this library's version),
    /// `installed` (`pg_extension.extversion`) and `idle`, whether
    /// they differ. An idle worker skips every round (one WARNING per
    /// database) until a restart loads the matching library; a
    /// preloaded library keeps its code after `ALTER EXTENSION
    /// pg_cubelet UPDATE`.
    #[pg_extern(stable)]
    fn worker_version() -> TableIterator<
        'static,
        (
            name!(compiled, String),
            name!(installed, Option<String>),
            name!(idle, bool),
        ),
    > {
        TableIterator::once(crate::worker::worker_version())
    }

    /// Read-only drift metric: rows appended via `aminsert` since
    /// `idx`'s last build/REINDEX (`inserted_since_build`), the
    /// current row count (`total`) and `drift_fraction =
    /// inserted_since_build / total`. Reported, not a trigger: the
    /// worker goes by the rows there are and the searches' debt.
    /// NULLs for an index of an older layout tag, whose counts are
    /// not read. Errors if `idx` isn't a pg_cubelet index.
    #[pg_extern]
    fn index_drift(
        idx: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(inserted_since_build, Option<i64>),
            name!(total, Option<i64>),
            name!(drift_fraction, Option<f64>),
        ),
    > {
        TableIterator::once(crate::maintain::index_drift(idx))
    }

    /// How much more a scan of pg_cubelet index `idx` reads than one
    /// of a freshly built index would, tested without building one:
    /// a small sample of the rows is clustered as a rebuild would,
    /// and the same queries search both (`queries` of them, from
    /// `calibration_queries`, `queries_source = 'table'`, or `rows`
    /// of the table). `codes` and `shadow_codes`: the records a
    /// search reads there to reach 95% of its true neighbours.
    /// `overread` compares the two, the rescore included. The small
    /// sample flatters the index: a fresh one reads about -0.1, so
    /// compare with a reading taken after a rebuild, as the
    /// maintenance worker does. `queries_source` is `fallback` where
    /// `calibration_queries` could not be read and rows were used.
    /// NULLs, and a NOTICE saying why, for an index it cannot test:
    /// a flat one, one of under 500 records or one whose `n_lists`
    /// asks for too many lists for its rows, for
    /// `cubelet.build_work_mem` or for the cost of a rebuild.
    /// Reads every list page, and rows of the table for its
    /// sample and the queries' true neighbours.
    /// 55P03 while the table is locked. The table's owner only.
    #[pg_extern]
    #[allow(clippy::type_complexity)]
    fn index_overread(
        idx: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(records, Option<i64>),
            name!(queries, Option<i32>),
            name!(queries_source, Option<String>),
            name!(codes, Option<f64>),
            name!(shadow_codes, Option<f64>),
            name!(overread, Option<f64>),
        ),
    > {
        TableIterator::once(crate::maintain::index_overread(idx))
    }

    /// Brings the search debt of a scheduled index up to date, and
    /// says whether it is due (`NULL`: it or its table is locked,
    /// ask again later): for `cubelet._maintenance_attempt`. Measures
    /// its probe count anew if it is time.
    #[pg_extern]
    fn _settle_debt(index: pg_sys::Oid) -> Option<bool> {
        crate::maintain::settle_debt(index)
    }

    /// Locks an index and its table as a plain REINDEX does, and
    /// keeps its schema from a rename, to the end of the transaction:
    /// for `cubelet._maintenance_attempt`, which then checks the
    /// name. `false` if the index is gone or its schema's name is
    /// being changed.
    #[pg_extern]
    fn _lock_index_name(index: pg_sys::Oid) -> bool {
        let index_lock =
            pg_sys::AccessExclusiveLock as pg_sys::LOCKMODE;
        let table_lock = pg_sys::ShareLock as pg_sys::LOCKMODE;

        crate::pg::find_index_table(index).is_some_and(|table| {
            crate::pg::lock_index_name(
                (index, index_lock),
                (table, table_lock),
            )
        })
    }

    /// The on-disk format of pg_cubelet index `index` and whether
    /// this build reads it (`format_version` is 3 for one built by
    /// this release). Any other, or an unknown one, has
    /// `readable = false`: scans and inserts fail until it is
    /// rebuilt. `NULL` `format_version`: block 0 is not a
    /// metapage this build knows. Errors if `index` is not a
    /// pg_cubelet index.
    #[pg_extern(stable)]
    fn index_format(
        index: PgRelation
    ) -> TableIterator<
        'static,
        (name!(format_version, Option<i32>), name!(readable, bool)),
    > {
        TableIterator::once(crate::maintain::index_format(index))
    }

    /// What the build calibrated for pg_cubelet index `index`, and
    /// the defaults its scans use. `nprobe` and `pool` are what an
    /// unfiltered scan uses with no session override (`NULL` for a
    /// flat index). `calib_nprobe`, `calib_pool`, `calib_recall` and
    /// `calib_samples` are what the build measured, or
    /// `cubelet.recalibrate` since (`calib_nprobe` for as many lists
    /// as the build made, `nprobe` for those now): the cheapest pair
    /// on its grid whose recall@10 on `calib_samples` held-out rows
    /// reached `target_recall` (`NULL` and `0` when nothing was
    /// measured: a table below 500 rows keeps the fallback defaults).
    /// `calib_reached` is false when no pair did: the build kept the
    /// cheapest pair near the best recall it saw. `queries_source`:
    /// `rows` of the table, `table` (`queries_count` rows of
    /// `calibration_queries`) or `fallback` (`calibration_queries`
    /// was set but unreadable, rows were used); `NULL` when nothing
    /// was measured. `calib_fallback`: `too_few_live` when a
    /// clustered build of 500 rows or more found fewer than 500
    /// live, or fewer than 50 sample rows still live (and, for a
    /// cosine index, with a vector that is not zero), and did not
    /// calibrate, else `NULL`. Needs `SELECT` on the table. Errors
    /// if `index` is not a pg_cubelet index.
    #[pg_extern(stable)]
    #[allow(clippy::type_complexity)]
    fn index_calibration(
        index: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(nprobe, Option<i32>),
            name!(pool, Option<i32>),
            name!(calib_nprobe, Option<i32>),
            name!(calib_pool, Option<i32>),
            name!(calib_recall, Option<f32>),
            name!(calib_samples, i32),
            name!(target_recall, Option<f32>),
            name!(calib_reached, Option<bool>),
            name!(queries_source, Option<String>),
            name!(queries_count, i32),
            name!(calib_fallback, Option<String>),
        ),
    > {
        TableIterator::once(crate::maintain::index_calibration(index))
    }

    /// Measures anew the probe count that pg_cubelet index `idx`, as
    /// it is now, needs for its `target_recall`, and makes it the
    /// default of its scans, without a REINDEX. For an index whose
    /// recall has fallen since the build (rows of new topics) or
    /// whose `target_recall` was changed. The lists and the pool
    /// stay. `old_nprobe` and `nprobe`: the default before and now.
    /// `recall`: recall@10 at `nprobe` on rows of the table or
    /// `calibration_queries`. `reached`: whether it is the target,
    /// with the margin a build keeps. An index it cannot measure (one
    /// built flat, one of under 500 live rows) keeps its count, with
    /// a NOTICE. A ROLLBACK does not undo it. 55P03 while the table
    /// is locked. The table's owner only.
    #[pg_extern]
    #[allow(clippy::type_complexity)]
    fn recalibrate(
        idx: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(old_nprobe, Option<i32>),
            name!(nprobe, Option<i32>),
            name!(recall, Option<f32>),
            name!(reached, Option<bool>),
        ),
    > {
        TableIterator::once(crate::maintain::recalibrate(idx))
    }

    /// Schedules `idx` (a pg_cubelet index) for worker-driven
    /// maintenance: with `cubelet.auto_maintain` on, the background
    /// worker REINDEXes it as it grows past a size of
    /// `cubelet.auto_rebuild_at`, `CONCURRENTLY` unless
    /// `cubelet.maintain_concurrently` is off, and warns that it is
    /// due for a rebuild once its searches since the last build have
    /// read `debt_threshold` rebuilds' worth of records more than a
    /// fresh index's would (`cubelet.index_overread`).
    /// It also measures the index's probe count anew, as
    /// `cubelet.recalibrate` does, once a fifth of the rows are new.
    /// `'infinity'`: none of these, but for an index built flat,
    /// split since or not, which is due once grown to twice its
    /// `small_n_threshold`. Re-running it updates the threshold and
    /// clears any park (see `maintain`).
    /// 0A000 for an index on a temporary table.
    #[pg_extern]
    fn schedule_maintenance(
        idx: PgRelation,
        debt_threshold: default!(f64, 1.0),
    ) {
        crate::maintain::schedule_maintenance(idx, debt_threshold)
    }

    /// Builds a pg_cubelet index on `tbl.col`: `CREATE INDEX ...
    /// USING cubelet (col <opclass>)`, the operator class picked from
    /// `metric` (`cosine`, `l2` or `ip`). `filter_column` makes the
    /// index `(col, filter_column)`: `smallint`, `integer`, `bigint`,
    /// `text` or `varchar`, or a domain over one of them, the one
    /// equality key a scan pushes down.
    /// `index_name` defaults to `<table>_<col>_cubelet_idx`.
    #[pg_extern]
    fn create_index(
        tbl: PgRelation,
        col: &str,
        metric: default!(&str, "'cosine'"),
        index_name: default!(Option<&str>, NULL),
        filter_column: default!(Option<&str>, NULL),
    ) {
        crate::create_index::create_index(
            tbl,
            col,
            metric,
            index_name,
            filter_column,
        )
    }

    /// Lists every index registered via
    /// `cubelet.schedule_maintenance`, with a fresh drift read per
    /// row, and the search `debt`, in rebuilds, and `overread` as of
    /// the worker's last round: both `NULL` for an index built flat
    /// and from a rebuild of the index to the next round. `overread`
    /// is `index_overread`'s reading less the one after the build,
    /// averaged over the tests: about 0 for a fresh index, `NULL`
    /// before a reading. Under 0.05 (0.10 where the tests ran on
    /// rows) it adds no debt. An index dropped since it was scheduled
    /// shows `index_name = '<dropped:OID>'` and `NULL` drift columns.
    /// `retry_after`: no rebuild before then, as one on its table
    /// gave up on a lock or found its index renamed, or its own
    /// could not drop an earlier copy, or was cut off after another
    /// failure; else `NULL`.
    #[pg_extern]
    #[allow(clippy::type_complexity)]
    fn maintenance_status() -> TableIterator<
        'static,
        (
            name!(index_name, String),
            name!(debt_threshold, f64),
            name!(inserted_since_build, Option<i64>),
            name!(total, Option<i64>),
            name!(drift_fraction, Option<f64>),
            name!(debt, Option<f64>),
            name!(overread, Option<f64>),
            name!(queue_parked, bool),
            name!(last_error, Option<String>),
            name!(last_maintained_at, Option<TimestampWithTimeZone>),
            name!(retry_after, Option<TimestampWithTimeZone>),
        ),
    > {
        TableIterator::new(
            crate::maintain::maintenance_status().into_iter().map(
                |r| {
                    (
                        r.index_name,
                        r.debt_threshold,
                        r.inserted_since_build,
                        r.total,
                        r.drift_fraction,
                        r.debt,
                        r.overread,
                        r.queue_parked,
                        r.last_error,
                        r.last_maintained_at,
                        r.retry_after,
                    )
                },
            ),
        )
    }
}

// The worker's alone: it reads and tests any scheduled index.
extension_sql!(
    "REVOKE EXECUTE ON FUNCTION cubelet._settle_debt (oid) \
     FROM PUBLIC;",
    name = "pg_cubelet_settle_debt_revoke",
    requires = [cubelet, _settle_debt],
);

extension_sql!(
    "REVOKE EXECUTE ON FUNCTION cubelet._lock_index_name (oid) \
     FROM PUBLIC;",
    name = "pg_cubelet_lock_index_name_revoke",
    requires = [cubelet, _lock_index_name],
);

// `_debug_list_pages` exposes per-record TIDs of any pg_cubelet index
// regardless of the caller's table privileges, so it drops the PUBLIC
// EXECUTE grant; support roles get an explicit GRANT.
extension_sql!(
    "REVOKE EXECUTE ON FUNCTION cubelet._debug_list_pages (regclass) \
     FROM PUBLIC;",
    name = "pg_cubelet_debug_list_pages_revoke",
    requires = [cubelet, _debug_list_pages],
);

// `#[pg_schema]` takes only an inline `mod {}`, and pgrx runs each
// test as `tests.<name>()`, which needs the functions in this very
// module: so the test files are `include!`d, not declared as
// modules, and share one namespace. Shared fixtures are in
// `tests/support.rs`.
#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    include!("tests/support.rs");
    include!("tests/surface.rs");
    include!("tests/doctor.rs");
    include!("tests/worker.rs");
    include!("tests/engine.rs");
    include!("tests/build.rs");
    include!("tests/insert.rs");
    include!("tests/filter.rs");
    include!("tests/defaults.rs");
    include!("tests/iterative.rs");
    include!("tests/iterative_auto.rs");
    include!("tests/maintenance.rs");
    include!("tests/security.rs");
    include!("tests/format.rs");
    include!("tests/cost.rs");
    include!("tests/build_parallelism.rs");
    include!("tests/opclasses.rs");
    include!("tests/halfvec.rs");
    include!("tests/rabitq.rs");
    include!("tests/calibration.rs");
    include!("tests/calibration_queries.rs");
    include!("tests/blockscan.rs");
    include!("tests/errors.rs");
    include!("tests/catalog.rs");
    include!("tests/concurrent.rs");
    include!("tests/split.rs");
    include!("tests/directory.rs");
    include!("tests/regroup.rs");
    include!("tests/shared.rs");
}

/// This module is required by `cargo pgrx test` invocations.
/// It must be visible at the root of your extension crate.
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}

    #[must_use]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        // Custom GUCs need the preload. `worker_enabled = off`: the
        // preloaded launcher would otherwise race the tests' own
        // maintenance fixtures.
        vec![
            "shared_preload_libraries = 'pg_cubelet'",
            "cubelet.worker_enabled = off",
            // Throw-away cluster: skip durability work.
            "fsync = off",
            "synchronous_commit = off",
            "full_page_writes = off",
            "io_method = 'sync'",
        ]
    }
}
