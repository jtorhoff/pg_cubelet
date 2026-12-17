use pgrx::prelude::*;

mod am;
mod build_checks;
mod calibration_queries;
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
mod rebuilder;
mod top_level;
mod vector;
mod worker;

::pgrx::pg_module_magic!(name, version);

#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    engine::cache::init();
    engine::options::init();
    gucs::init();

    // Background workers register only while shared_preload_libraries
    // is processed: without the preload indexes work but nothing runs
    // scheduled maintenance (`cubelet.doctor()` says so).
    if worker::should_register_launcher(pg::preloading()) {
        worker::register_launcher();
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
    /// backend ran: `'flat'` (exact bootstrap), `'h'` (IVF probe +
    /// rescore, unfiltered or filtered mode H), `'l'` (filtered mode
    /// L, filter-first exact) or `'none'` (no scan yet).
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
                    "pg_cubelet: _debug_list_pages: \"{}\" is not a \
                     pg_cubelet access-method index",
                    index.name()
                ),
            )
            .hint("CREATE INDEX ... USING cubelet first")
            .raise();
        };
        let meta = crate::engine::metapage::read(open.index());
        if meta.needs_reindex() {
            crate::engine::metapage::refuse_old_format(
                open.index(),
                meta.stored(),
            );
        }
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
    /// inserted_since_build / total`, the number
    /// `cubelet.schedule_maintenance`'s threshold compares against.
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

    /// The on-disk format of pg_cubelet index `index` and whether
    /// this build reads it (`format_version` is 3 for one built by
    /// this release). A newer, older (see `reindex_native_indexes`)
    /// or unknown one has `readable = false`: scans fail (inserts
    /// into an older one skip it) until it is rebuilt. `NULL`
    /// `format_version`: block 0 is not a metapage this build knows.
    /// Errors if `index` is not a pg_cubelet index.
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
    /// `calib_samples` are what the build measured: the cheapest pair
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
    /// live, or fewer than 50 sample rows still live, and did not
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

    /// REINDEXes the pg_cubelet indexes below this build's on-disk
    /// format and returns each with its outcome: `rebuilt`, or
    /// `skipped` if it was dropped or renamed since the listing.
    /// Those indexes are offline until rebuilt (scans raise 55000,
    /// inserts skip them, the planner avoids them; the worker
    /// rebuilds them itself with `cubelet.auto_reindex`). Runs as
    /// the caller, for indexes on tables the caller owns (any, for a
    /// superuser).
    /// `dry_run => true` only lists them, outcome `stale`. A blocking
    /// REINDEX per index (about 4 minutes per million 768-d rows), in
    /// one transaction: the rebuilt indexes stay locked until the
    /// call returns.
    #[pg_extern]
    fn reindex_native_indexes(
        dry_run: default!(bool, false)
    ) -> TableIterator<
        'static,
        (name!(index_name, String), name!(outcome, String)),
    > {
        let done = crate::maintain::reindex_native_indexes(dry_run);

        TableIterator::new(done.into_iter().map(|(name, outcome)| {
            (name, outcome.as_str().to_string())
        }))
    }

    /// Schedules `idx` (a pg_cubelet index) for worker-driven
    /// maintenance: with `cubelet.auto_maintain` on, the background
    /// worker REINDEXes it once `cubelet.index_drift(idx)`'s
    /// `drift_fraction` reaches `drift_threshold`: `CONCURRENTLY`
    /// unless `cubelet.maintain_concurrently` is off. Re-running it
    /// updates the threshold and clears any park (see `maintain`).
    #[pg_extern]
    fn schedule_maintenance(
        idx: PgRelation,
        drift_threshold: default!(f64, 0.2),
    ) {
        crate::maintain::schedule_maintenance(idx, drift_threshold)
    }

    /// Builds a pg_cubelet index on `tbl.col`: `CREATE INDEX ...
    /// USING cubelet (col <opclass>)`, the operator class picked from
    /// `metric` (`cosine`, `l2` or `ip`). `filter_column` makes the
    /// index `(col, filter_column)`: `smallint`, `integer`, `bigint`,
    /// `text` or `varchar`, the one equality key a scan pushes down.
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
    /// row. An index dropped since it was scheduled shows `index_name
    /// = '<dropped:OID>'` and `NULL` drift columns.
    #[pg_extern]
    #[allow(clippy::type_complexity)]
    fn maintenance_status() -> TableIterator<
        'static,
        (
            name!(index_name, String),
            name!(drift_threshold, f64),
            name!(inserted_since_build, Option<i64>),
            name!(total, Option<i64>),
            name!(drift_fraction, Option<f64>),
            name!(queue_parked, bool),
            name!(last_error, Option<String>),
            name!(last_maintained_at, Option<TimestampWithTimeZone>),
        ),
    > {
        TableIterator::new(
            crate::maintain::maintenance_status().into_iter().map(
                |r| {
                    (
                        r.index_name,
                        r.drift_threshold,
                        r.inserted_since_build,
                        r.total,
                        r.drift_fraction,
                        r.queue_parked,
                        r.last_error,
                        r.last_maintained_at,
                    )
                },
            ),
        )
    }
}

// `_debug_list_pages` exposes per-record TIDs of any pg_cubelet index
// regardless of the caller's table privileges, so it drops the PUBLIC
// EXECUTE grant; support roles get an explicit GRANT.
extension_sql!(
    "REVOKE EXECUTE ON FUNCTION cubelet._debug_list_pages \
     (regclass) FROM PUBLIC;",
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
            // A worker round and its stale rebuild's child, several
            // tests at a time.
            "max_worker_processes = 32",
            // Throw-away cluster: skip durability work.
            "fsync = off",
            "synchronous_commit = off",
            "full_page_writes = off",
            "io_method = 'sync'",
        ]
    }
}
