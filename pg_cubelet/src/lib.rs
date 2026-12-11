use std::ffi::CString;

use pgrx::{
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    prelude::*,
};

mod am;
mod catalog;
mod comments;
mod create_index;
mod doctor;
mod errors;
mod guard;
mod local;
mod maintain;
mod pg;
mod vector;
mod worker;

::pgrx::pg_module_magic!(name, version);

/// Consecutive failed maintenance attempts an index's schedule
/// tolerates before it parks (`maintain::record_failure`).
pub(crate) static MAINTENANCE_MAX_ATTEMPTS: GucSetting<i32> =
    GucSetting::<i32>::new(10);

/// Whether the launcher spawns per-database workers at all — `Sighup`
/// (not `Userset`): this is a cluster-wide toggle for a background
/// process, not a per-session setting, so it's changed via `ALTER
/// SYSTEM SET` + `pg_reload_conf()`/`SIGHUP`, never plain `SET`.
/// `pg_test`'s `postgresql_conf_options` boots this `off`, so the
/// deterministic test suite's own `#[pg_test]`s never race a real
/// worker reindexing their fixture indexes out from under them.
pub(crate) static WORKER_ENABLED: GucSetting<bool> =
    GucSetting::<bool>::new(true);

/// Milliseconds the launcher and every per-database worker sleep
/// between rounds. `Sighup` for the same reason as `WORKER_ENABLED`.
pub(crate) static WORKER_NAPTIME_MS: GucSetting<i32> =
    GucSetting::<i32>::new(2000);

/// CSV list of database names the launcher spawns per-database
/// workers for; empty (the default) means "scan `pg_database`".
/// `Sighup` for the same reason as `WORKER_ENABLED`.
pub(crate) static WORKER_DATABASES: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c""));

/// `cubelet.auto_maintain`'s backing GUC — see
/// `maintain::init_gucs`'s registration for its full doc; default OFF
/// (auto-REINDEX is opt-in).
pub(crate) static AUTO_MAINTAIN: GucSetting<bool> =
    GucSetting::<bool>::new(false);

#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    local::cache::init();
    GucRegistry::define_int_guc(
        c"cubelet.maintenance_max_attempts",
        c"Consecutive failed maintenance attempts an index's \
          schedule tolerates before it parks.",
        c"",
        &MAINTENANCE_MAX_ATTEMPTS,
        1,
        i32::MAX,
        GucContext::Userset,
        GucFlags::default(),
    );

    GucRegistry::define_bool_guc(
        c"cubelet.worker_enabled",
        c"Whether the pg_cubelet launcher spawns per-database \
          background workers to run index maintenance \
          (cubelet.auto_maintain).",
        c"",
        &WORKER_ENABLED,
        GucContext::Sighup,
        GucFlags::default(),
    );

    GucRegistry::define_int_guc(
        c"cubelet.worker_naptime_ms",
        c"Milliseconds the pg_cubelet launcher and per-database \
          workers sleep between rounds.",
        c"",
        &WORKER_NAPTIME_MS,
        100,
        i32::MAX,
        GucContext::Sighup,
        GucFlags::default(),
    );

    GucRegistry::define_string_guc(
        c"cubelet.databases",
        c"CSV list of databases the pg_cubelet launcher spawns \
          workers for; empty scans pg_database.",
        c"",
        &WORKER_DATABASES,
        GucContext::Sighup,
        GucFlags::default(),
    );

    am::init_gucs();
    maintain::init_gucs();

    // Reject `SET cubelet.<typo> = ...` instead of silently creating
    // a placeholder GUC.
    pg::reserve_guc_prefix();

    // Background workers can only be registered while
    // shared_preload_libraries is being processed — a `CREATE
    // EXTENSION pg_cubelet` with no preload never reaches this
    // branch, so indexes work but nothing runs scheduled maintenance
    // (`cubelet.doctor()` says so).
    if worker::should_register_launcher(pg::preloading()) {
        worker::register_launcher();
    }
}

// `#[pg_schema]` can only be attached to an inline `mod {}` (rustc
// limitation), so this module's body must live here rather than in
// its own file. Its `#[pg_extern]` wrappers are kept thin; their
// implementations live in the ordinary crate modules.
#[pg_schema]
mod cubelet {
    use pgrx::{PgRelation, prelude::*};

    use crate::doctor;

    /// One row per install/health check: `check_name`, `status`
    /// (`ok`, `warn` or `fail`), `detail` and a `hint` with the
    /// fix. Covers the library/catalog version,
    /// `shared_preload_libraries`, pgvector and the access
    /// method's operator classes, indexes this build cannot serve,
    /// the background worker and parked maintenance schedules.
    /// Runs as the caller; what the role cannot see is a `warn`,
    /// not a `fail`.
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

    /// Which scan path the most recent pg_cubelet index scan in THIS
    /// backend ran: `'flat'` (small-N exact bootstrap), `'h'`
    /// (IVF probe + Hamming + rescore — the unfiltered path, and
    /// the filtered mode-H path), `'l'` (the filtered mode-L
    /// filter-first exact scan), or `'none'` (no scan has
    /// completed a candidate computation yet). Backend-local and
    /// test/benchmark-facing (a "plan-visible mode" requirement) —
    /// the same decision is also logged per filtered scan at
    /// `DEBUG1` with the selectivity estimate that drove it.
    #[pg_extern]
    fn last_scan_mode() -> String {
        crate::local::scan::last_scan_mode_name().to_string()
    }

    /// What the most recent pg_cubelet index scan in THIS backend
    /// did: `batches` computed (slices exact-rescored),
    /// `rescored` rows (exact-rescored from the heap), whether
    /// `cubelet.max_scan_tuples` ended it with the executor still
    /// asking for more, `deepened` (batches that rescored more
    /// candidates of lists already probed rather than probing new
    /// ones) and `lists_probed`, then the scan phase: `scanned`
    /// records scored (live and passing a pushed key), `admitted`
    /// of them into the candidate buffer, `blocks_skipped` blocks
    /// that gave it none. `rescored` is what the early stop left
    /// of the pool in the first batch of `auto`
    /// (`cubelet.scan_prune`). Backend-local and
    /// test/benchmark-facing, like `last_scan_mode()`.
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
        let stats = crate::local::scan::last_scan_stats();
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

    /// Diagnostic: every list page of a clustered pg_cubelet index —
    /// `(list_idx, blkno, next_blkno, n_records, tids)`, one row per
    /// page, `tids` rendered exactly like `ctid::text`
    /// (`'(block,offset)'`) so chain contents can be joined/EXCEPTed
    /// against the heap's own ctids in plain SQL. `next_blkno = -1`
    /// marks a chain tail. Read-only (share locks); a flat index
    /// reports zero rows (it stores no list pages). Added for the
    /// concurrent-insert drill's chain-integrity assertions (no block
    /// in two chains, chain TIDs == heap TIDs) and generally useful
    /// for support triage — hence a permanent `_`-prefixed function,
    /// not a test-only one.
    #[pg_extern]
    fn _debug_local_list_pages(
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
        // Without this, `index` could be ANY relation the caller can
        // name (regclass needs no privilege beyond knowing the
        // name/oid — `pg_class` rows are publicly visible by default)
        // — `metapage::read` would happily interpret block 0 of a
        // plain heap table/other-AM index as a metapage, and its
        // unknown-version error path used to echo the raw 4 bytes it
        // found there back to the caller. Checking the AM first means
        // that path is now only ever reachable against a genuine
        // (corrupt) pg_cubelet index, never an arbitrary relation
        // this caller may have no read access to at all.
        let open = index
            .is_index()
            .then(|| {
                crate::local::buffer::OpenIndex::open(
                    index.oid(),
                    pg_sys::AccessShareLock as pg_sys::LOCKMODE,
                )
            })
            .flatten();
        let Some(open) = open else {
            crate::errors::SqlError::new(
                PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
                format!(
                    "pg_cubelet: _debug_local_list_pages: \"{}\" is \
                     not a pg_cubelet access-method index",
                    index.name()
                ),
            )
            .hint("CREATE INDEX ... USING cubelet first")
            .raise();
        };
        let meta = crate::local::metapage::read(open.index());
        if meta.needs_reindex() {
            crate::local::metapage::refuse_old_format(
                open.index(),
                meta.stored(),
            );
        }
        let pages = crate::local::vacuum::debug_list_pages(
            open.index(),
            &meta,
        );
        TableIterator::new(pages)
    }

    /// The worker version guard: `compiled` (the version this library
    /// was built from), `installed` (`pg_extension.extversion`
    /// here) and `idle`, whether they differ. A worker built from
    /// this library then skips every round (it logs one WARNING per
    /// database) until a restart loads the matching library. A
    /// preloaded library keeps its old code after `ALTER
    /// EXTENSION pg_cubelet UPDATE`, so `compiled` is the old version
    /// in every session until then.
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
    /// current effective row count (`total`), and `drift_fraction
    /// = inserted_since_build / total` — the same number
    /// `cubelet.schedule_maintenance`'s threshold compares against.
    /// Errors if `idx` isn't a pg_cubelet access-method index.
    #[pg_extern]
    fn index_drift(
        idx: PgRelation
    ) -> TableIterator<
        'static,
        (
            name!(inserted_since_build, i64),
            name!(total, i64),
            name!(drift_fraction, f64),
        ),
    > {
        TableIterator::once(crate::maintain::index_drift(idx))
    }

    /// The on-disk format of pg_cubelet access-method index `index`
    /// and whether this build reads it: `format_version` is 1 for an
    /// index built by pg_pinecone 0.9, 3 for one built (or REINDEXed)
    /// by this release. A newer one, one below 3 (its codes are the
    /// old sketch: see `reindex_native_indexes`), and one whose
    /// metapage this build does not know have `readable = false`:
    /// every scan and insert fails until it is rebuilt. `NULL`
    /// `format_version`: block 0 is not a metapage this build knows.
    /// Errors if `index` is not a pg_cubelet access-method index.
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
    /// the defaults its scans use. `nprobe` and `pool` are the
    /// lists probed and the rows rescored by an unfiltered scan when
    /// no session setting overrides them (`NULL` for a flat
    /// index, which scans exactly, and an index below format 3).
    /// `calib_nprobe`, `calib_pool`, `calib_recall` and
    /// `calib_samples` are what the build measured: the cheapest
    /// pair on its grid whose recall@10 on `calib_samples`
    /// held-out table rows reached `target_recall` (`NULL` and `0`
    /// when it measured nothing: a table below 500 rows keeps the
    /// 0.9.0 constants). `calib_reached` is false when no pair did:
    /// the build then kept the cheapest pair near the best recall it
    /// saw. `queries_source` says what the sample was made of:
    /// `rows` of the table, `table` (queries drawn from the
    /// `calibration_queries` table, `queries_count` of them) or
    /// `fallback` (`calibration_queries` was set but the last
    /// rebuild could not read it: rows were used); `NULL` when
    /// nothing was measured. Needs `SELECT` on the table. Errors
    /// if `index` is not a pg_cubelet access-method index.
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
        ),
    > {
        TableIterator::once(crate::maintain::index_calibration(index))
    }

    /// Rebuilds the pg_cubelet indexes below this build's on-disk
    /// format (every index built by pg_pinecone 0.9.0 or earlier: its
    /// 0.10 RaBitQ codes are format 3) and returns each with its
    /// outcome: `rebuilt`, or `skipped` if the index was dropped or
    /// renamed since the listing (a rebuild takes minutes, so one can
    /// be). Those indexes are offline (scans and inserts raise 55000
    /// `REINDEX it`, the planner avoids them) until rebuilt; this
    /// runs the `REINDEX INDEX` for each, as the caller, for the
    /// indexes whose table the caller owns (or any, for a superuser).
    /// `dry_run => true` only lists them, outcome `stale`. A second
    /// call returns no rows. A blocking, plain REINDEX per index:
    /// about 4 minutes per million 768-d rows. One transaction: the
    /// rebuilt indexes stay locked until the call returns.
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

    /// Schedules `idx` (a pg_cubelet access-method index) for
    /// worker-driven maintenance: once `cubelet.auto_maintain` is
    /// on, the background worker REINDEXes it whenever
    /// `cubelet.index_drift(idx)`'s `drift_fraction` reaches
    /// `drift_threshold`. A plain, BLOCKING `REINDEX INDEX` — no
    /// `CONCURRENTLY` (`local::vacuum`'s own "CIC/RIC decision"
    /// applies here too) — so it takes the same locks as any REINDEX;
    /// run it in a maintenance window. Re-running this on an
    /// already-scheduled index updates its threshold and clears any
    /// prior park (the poison-escape hatch — see `maintain`'s module
    /// rustdoc; there is no separate retry function).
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
    /// `cubelet.schedule_maintenance`, with a FRESH drift read
    /// per row (cheap — this table holds at most a handful
    /// of operator-scheduled indexes, not a per-write queue). An
    /// index dropped since it was scheduled shows `index_name =
    /// '<dropped:OID>'` and `NULL` drift columns rather than
    /// erroring.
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

// House pattern for `_`-prefixed internals (`am.rs`'s
// `_on_create_vector`): `_debug_local_list_pages` walks every list
// page of an index — read-only, but it exposes per-record TIDs
// (row-existence metadata) for ANY pg_cubelet index in the
// database regardless of the caller's privileges on the indexed
// table, so it must not ride the default PUBLIC EXECUTE grant.
// Support/triage roles get an explicit GRANT.
extension_sql!(
    "REVOKE EXECUTE ON FUNCTION cubelet._debug_local_list_pages \
     (regclass) FROM PUBLIC;",
    name = "pg_cubelet_debug_list_pages_revoke",
    requires = [cubelet, _debug_local_list_pages],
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
    include!("tests/rabitq.rs");
    include!("tests/calibration.rs");
    include!("tests/calibration_queries.rs");
    include!("tests/blockscan.rs");
    include!("tests/errors.rs");
}

/// This module is required by `cargo pgrx test` invocations.
/// It must be visible at the root of your extension crate.
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}

    #[must_use]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        // Custom GUCs must be registered before backends start, so
        // the extension has to be preloaded rather than lazily loaded
        // via CREATE EXTENSION. `worker_enabled = off`: preloading
        // also starts the real launcher BGW in this test cluster, so
        // this keeps it idle — otherwise it would race the
        // deterministic `#[pg_test]`s' own maintenance fixtures.
        let mut opts = vec![
            "shared_preload_libraries = 'pg_cubelet'",
            "cubelet.worker_enabled = off",
            // Throw-away cluster: skip durability work that only
            // slows the suite down.
            "fsync = off",
            "synchronous_commit = off",
            "full_page_writes = off",
        ];
        // PG17 does not know `io_method` and would not start.
        if cfg!(any(feature = "pg18", feature = "pg19")) {
            opts.push("io_method = 'sync'");
        }
        opts
    }
}
