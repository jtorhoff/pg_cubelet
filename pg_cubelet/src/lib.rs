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
    unsafe {
        pg_sys::MarkGUCPrefixReserved(c"cubelet".as_ptr());
    }

    // Background workers can only be registered while
    // shared_preload_libraries is being processed — a `CREATE
    // EXTENSION pg_cubelet` with no preload never reaches this
    // branch, so indexes work but nothing runs scheduled maintenance
    // (`cubelet.doctor()` says so).
    if worker::should_register_launcher(unsafe {
        pg_sys::process_shared_preload_libraries_in_progress
    }) {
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
    /// (`'(block,offset)'`) so chain contents can be
    /// joined/EXCEPTed against the heap's own ctids in plain SQL.
    /// `next_blkno = -1` marks a chain tail. Read-only (share
    /// locks); a flat index reports zero rows (it stores no list
    /// pages). Added for the concurrent-insert drill's
    /// chain-integrity assertions (no block in two chains, chain
    /// TIDs == heap TIDs) and generally useful for support triage
    /// — hence a permanent `_`-prefixed function, not a test-only
    /// one.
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
        // Without this, `index` could be ANY
        // relation the caller can name (regclass needs no privilege
        // beyond knowing the name/oid — `pg_class` rows are
        // publicly visible by default) — `metapage::read`
        // would happily interpret block 0 of a plain heap
        // table/other-AM index as a metapage, and its
        // unknown-version error path used to echo the raw 4 bytes it
        // found there back to the caller. Checking the AM
        // first means that path is now only ever reachable
        // against a genuine (corrupt) pg_cubelet index, never
        // an arbitrary relation this caller may have no read access
        // to at all.
        if !crate::maintain::is_pg_cubelet_am_index(&index) {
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
        }
        let rel = index.as_ptr();
        let meta = crate::local::metapage::read(rel);
        if !meta.mode.is_native() {
            unsafe { crate::local::metapage::refuse_remote(rel) };
        }
        if meta.needs_reindex() {
            unsafe {
                crate::local::metapage::refuse_old_format(
                    rel,
                    meta.stored(),
                )
            };
        }
        let pages = unsafe {
            crate::local::vacuum::debug_list_pages(rel, &meta)
        };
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
    /// and whether this build reads it: `format_version` is 1 for
    /// an index built by pg_pinecone 0.9, 3 for one built (or
    /// REINDEXed) by this release. A newer one, one below 3 (its
    /// codes are the old sketch: see `reindex_native_indexes`),
    /// and one the remote engine of pg_pinecone 0.13.0 or earlier
    /// built have `readable = false`: every scan and insert fails
    /// until it is rebuilt. `NULL` `format_version`: block 0 is
    /// not a metapage this build knows. Errors if `index` is not a
    /// pg_cubelet access-method index.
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
    /// format (every index built by pg_pinecone 0.9.0 or earlier:
    /// its 0.10 RaBitQ codes are format 3) and returns each with its
    /// outcome: `rebuilt`, or `skipped` if the index was dropped
    /// or renamed since the listing (a rebuild takes minutes, so
    /// one can be). Those indexes are offline (scans and inserts
    /// raise 55000 `REINDEX it`, the planner avoids them) until
    /// rebuilt; this runs the `REINDEX INDEX` for each, as the
    /// caller, for the indexes whose table the caller owns (or any,
    /// for a superuser). `dry_run => true` only lists them,
    /// outcome `stale`. A second call returns no rows. A
    /// blocking, plain REINDEX per index: about 4 minutes per million
    /// 768-d rows. One transaction: the rebuilt indexes stay
    /// locked until the call returns.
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
    /// USING cubelet (col <opclass>)`, the operator class picked
    /// from `metric` (`cosine`, `l2` or `ip`). `filter_column` makes
    /// the index `(col, filter_column)`: `smallint`, `integer`,
    /// `bigint`, `text` or `varchar`, the one equality key a scan
    /// pushes down. `index_name` defaults to
    /// `<table>_<col>_cubelet_idx`.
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

// `#[pg_schema]` can only be attached to an inline `mod {}` (rustc
// limitation), so this module's body must live here rather than in
// its own file.
#[cfg(feature = "pg_test")]
#[pg_schema]
mod tests {
    use std::sync::Mutex;

    use pgrx::{pg_sys::submodules::panic::CaughtError, prelude::*};

    #[pg_test]
    fn public_objects_carry_a_comment() {
        // Every non-underscore function and relation in schema
        // cubelet: comments.rs plus the upgrade script.
        let missing = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            kind || ' ' || name AS object
                        FROM (
                            SELECT
                                'function' AS kind,
                                p.oid::regprocedure::text AS name,
                                obj_description(p.oid, 'pg_proc') AS
                                    comment
                            FROM
                                pg_catalog.pg_proc p
                                JOIN pg_catalog.pg_namespace n ON
                                    n.oid = p.pronamespace
                            WHERE
                                n.nspname = 'cubelet'
                                AND
                            LEFT (p.proname,
                                1) <> '_'
                        UNION ALL
                        SELECT
                            'relation',
                            c.relname::text,
                            obj_description(c.oid, 'pg_class')
                        FROM
                            pg_catalog.pg_class c
                            JOIN pg_catalog.pg_namespace n ON n.oid =
                                c.relnamespace
                        WHERE
                            n.nspname = 'cubelet'
                            AND c.relkind IN ('r', 'v', 'm')
                            AND
                            LEFT (c.relname,
                                1) <> '_') o
                        WHERE
                            coalesce(btrim(comment), '') = '' ORDER BY
                                1
                    "#,
                    None,
                    &[],
                )
                .expect("select uncommented objects")
                .map(|row| {
                    row.get_by_name::<String, _>("object")
                        .expect("get object")
                        .expect("object is NOT NULL")
                })
                .collect::<Vec<_>>()
        });
        assert!(
            missing.is_empty(),
            "public objects without a COMMENT (add one to \
             comments.rs and the upgrade script): {missing:?}"
        );
        let doctor = Spi::get_one::<String>(
            r#"
                SELECT
                    obj_description('cubelet.doctor()'::regprocedure,
                        'pg_proc')
            "#,
        )
        .expect("obj_description")
        .expect("doctor has a comment");
        assert!(
            doctor.starts_with("Setup and health check"),
            "{doctor}"
        );
        let commented = Spi::get_one::<i64>(
            r#"
                SELECT
                    count(*)
                FROM
                    pg_catalog.pg_description d
                    JOIN pg_catalog.pg_proc p ON p.oid = d.objoid
                        AND d.classoid =
                            'pg_catalog.pg_proc'::regclass
                    JOIN pg_catalog.pg_namespace n ON n.oid =
                        p.pronamespace
                WHERE
                    n.nspname = 'cubelet'
            "#,
        )
        .expect("count")
        .expect("count is NOT NULL");
        assert!(
            commented >= 11,
            "{commented} commented functions in schema cubelet"
        );
    }

    #[pg_test]
    fn guc_defaults() {
        assert_eq!(
            Spi::get_one::<String>(
                "SHOW cubelet.maintenance_max_attempts"
            )
            .expect("SHOW maintenance_max_attempts"),
            Some("10".to_string())
        );
        // `cubelet.worker_naptime_ms`/`cubelet.databases` reflect
        // their coded defaults (2000/'') — nothing in
        // `postgresql_conf_options` overrides
        // either. `cubelet.worker_enabled`'s coded default is `true`,
        // but this test cluster's own conf pins it `off` (see
        // `pg_test::postgresql_conf_options`'s rustdoc) so the
        // launcher never races these deterministic tests —
        // this asserts *that* override took, not the GUC's
        // own compiled-in default.
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.worker_enabled")
                .expect("SHOW worker_enabled"),
            Some("off".to_string())
        );
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.worker_naptime_ms")
                .expect("SHOW worker_naptime_ms"),
            Some("2000".to_string())
        );
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.databases")
                .expect("SHOW databases"),
            Some(String::new())
        );
    }

    /// Extracts the message text of a `CaughtError`, regardless of
    /// which variant it came from (an `error!()`, a raw Postgres
    /// error, or a Rust panic).
    fn error_message(caught: CaughtError) -> String {
        match caught {
            CaughtError::PostgresError(e)
            | CaughtError::ErrorReport(e) => e.message().to_string(),
            CaughtError::RustPanic { ereport, .. } => {
                ereport.message().to_string()
            }
        }
    }

    /// Installs a temporary `emit_log_hook` for the duration of `f`,
    /// so a `WARNING` raised deep inside it (e.g. the planner's
    /// REINDEX warning) can be asserted on — unlike an
    /// `error!()`, a `WARNING` leaves no trace in `Spi`'s own return
    /// value.
    fn capture_warnings<T>(
        f: impl FnOnce() -> T
    ) -> (T, Vec<String>) {
        static CAPTURED: Mutex<Vec<(i32, String)>> =
            Mutex::new(Vec::new());

        unsafe extern "C-unwind" fn hook(
            edata: *mut pg_sys::ErrorData
        ) {
            let entry = unsafe {
                let elevel = (*edata).elevel;
                let message = if (*edata).message.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr((*edata).message)
                        .to_string_lossy()
                        .into_owned()
                };
                (elevel, message)
            };
            CAPTURED
                .lock()
                .expect("captured-warnings lock poisoned")
                .push(entry);
        }

        CAPTURED
            .lock()
            .expect("captured-warnings lock poisoned")
            .clear();
        let previous = unsafe { pg_sys::emit_log_hook };
        unsafe {
            pg_sys::emit_log_hook = Some(hook);
        }
        let result = f();
        unsafe {
            pg_sys::emit_log_hook = previous;
        }

        let warnings = CAPTURED
            .lock()
            .expect("captured-warnings lock poisoned")
            .iter()
            .filter(|(elevel, _)| *elevel == pg_sys::WARNING as i32)
            .map(|(_, message)| message.clone())
            .collect();
        (result, warnings)
    }

    /// Like [`capture_warnings`], but for `NOTICE`s — used by
    /// `am_scan_filters_rolled_back_tid_via_mvcc` to read a value
    /// (the ghost row's `ctid`) back out of a `plpgsql`
    /// `EXCEPTION` block whose subtransaction rolls back before
    /// the block returns: `RAISE NOTICE` itself isn't undone by
    /// that rollback (it already fired), unlike anything the
    /// block wrote to a table. Plain `SAVEPOINT`/`ROLLBACK TO
    /// SAVEPOINT` aren't usable here — `Spi::run` rejects
    /// transaction-control statements (`SpiError::Transaction`) —
    /// so `plpgsql`'s own implicit subtransaction (around `BEGIN
    /// ... EXCEPTION ... END`) is the only way to get this same
    /// rollback shape from a single `Spi::run` call.
    fn capture_notices<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        static CAPTURED: Mutex<Vec<(i32, String)>> =
            Mutex::new(Vec::new());

        unsafe extern "C-unwind" fn hook(
            edata: *mut pg_sys::ErrorData
        ) {
            let entry = unsafe {
                let elevel = (*edata).elevel;
                let message = if (*edata).message.is_null() {
                    String::new()
                } else {
                    std::ffi::CStr::from_ptr((*edata).message)
                        .to_string_lossy()
                        .into_owned()
                };
                (elevel, message)
            };
            CAPTURED
                .lock()
                .expect("captured-notices lock poisoned")
                .push(entry);
        }

        CAPTURED
            .lock()
            .expect("captured-notices lock poisoned")
            .clear();
        let previous = unsafe { pg_sys::emit_log_hook };
        unsafe {
            pg_sys::emit_log_hook = Some(hook);
        }
        let result = f();
        unsafe {
            pg_sys::emit_log_hook = previous;
        }

        let notices = CAPTURED
            .lock()
            .expect("captured-notices lock poisoned")
            .iter()
            .filter(|(elevel, _)| *elevel == pg_sys::NOTICE as i32)
            .map(|(_, message)| message.clone())
            .collect();
        (result, notices)
    }

    fn create_extension_vector() {
        Spi::run("CREATE EXTENSION IF NOT EXISTS vector")
            .expect("create extension vector");
    }

    fn doctor_rows() -> Vec<(String, String, String, Option<String>)>
    {
        Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            *
                        FROM
                            cubelet.doctor ()
                    "#,
                    None,
                    &[],
                )
                .expect("select from cubelet.doctor")
                .map(|row| {
                    (
                        row.get_by_name::<String, _>("check_name")
                            .expect("get check_name")
                            .expect("check_name is NOT NULL"),
                        row.get_by_name::<String, _>("status")
                            .expect("get status")
                            .expect("status is NOT NULL"),
                        row.get_by_name::<String, _>("detail")
                            .expect("get detail")
                            .expect("detail is NOT NULL"),
                        row.get_by_name::<String, _>("hint")
                            .expect("get hint"),
                    )
                })
                .collect()
        })
    }

    fn doctor_check(
        rows: &[(String, String, String, Option<String>)],
        name: &str,
    ) -> (String, String, Option<String>) {
        let row = rows
            .iter()
            .find(|row| row.0 == name)
            .unwrap_or_else(|| panic!("no {name} row in {rows:?}"));
        (row.1.clone(), row.2.clone(), row.3.clone())
    }

    /// The checks in their fixed order, all `ok` on a healthy install
    /// (preloaded, pgvector and the opclasses present, nothing
    /// scheduled).
    #[pg_test]
    fn doctor_reports_every_check_ok_on_a_healthy_install() {
        am_format_native("doctor_ok", false);
        let rows = doctor_rows();
        let names: Vec<_> =
            rows.iter().map(|row| row.0.as_str()).collect();
        assert_eq!(
            names,
            [
                "version",
                "shared_preload_libraries",
                "pgvector",
                "operator_classes",
                "index_format",
                "remote_indexes",
                "worker",
                "maintenance",
            ]
        );
        for row in &rows {
            assert_eq!(row.1, "ok", "{row:?}");
        }
    }

    /// The index checks name what this build cannot serve: a native
    /// index of an older format, and one the remote engine built,
    /// each with its way out.
    #[pg_test]
    fn doctor_names_old_and_remote_engine_indexes() {
        am_format_native("doctor_old", false);
        am_format_native("doctor_remote", false);
        am_format_set("doctor_old_idx", 2);
        am_format_mark_remote("doctor_remote_idx");
        let rows = doctor_rows();

        let (status, detail, hint) =
            doctor_check(&rows, "index_format");
        assert_eq!(status, "fail", "{detail}");
        assert!(
            detail.contains("public.doctor_old_idx")
                && !detail.contains("doctor_remote_idx"),
            "{detail}"
        );
        assert!(
            hint.unwrap_or_default()
                .contains("reindex_native_indexes")
        );

        let (status, detail, hint) =
            doctor_check(&rows, "remote_indexes");
        assert_eq!(status, "fail", "{detail}");
        assert!(
            detail.contains("public.doctor_remote_idx"),
            "{detail}"
        );
        assert!(hint.unwrap_or_default().contains("DROP INDEX"));
    }

    /// With `cubelet.auto_maintain` on and an index scheduled, a
    /// stopped launcher is a `warn` that says why; a parked
    /// schedule is a `fail`.
    #[pg_test]
    fn doctor_flags_scheduled_maintenance_without_a_worker_and_a_parked_schedule()
     {
        am_format_native("doctor_maint", false);
        Spi::run(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('doctor_maint_idx')
            "#,
        )
        .expect("schedule");
        let (status, _, _) = doctor_check(&doctor_rows(), "worker");
        assert_eq!(
            status, "ok",
            "auto_maintain is off: nothing needs the worker"
        );

        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");
        let (status, detail, hint) =
            doctor_check(&doctor_rows(), "worker");
        assert_eq!(status, "warn", "{detail}");
        assert!(
            detail.contains("cubelet.worker_enabled is off"),
            "{detail}"
        );
        assert!(
            hint.unwrap_or_default().contains("worker_enabled = on")
        );

        Spi::run(
            r#"
                UPDATE
                    cubelet.index_maintenance
                SET
                    queue_parked = TRUE
            "#,
        )
        .expect("park");
        let (status, detail, _) =
            doctor_check(&doctor_rows(), "maintenance");
        assert_eq!(status, "fail", "{detail}");
        assert!(detail.contains("doctor_maint_idx"), "{detail}");
    }

    // ---- worker/launcher-advisory-lock test synchronization ----
    //
    // `worker_singleton_lock_guard_exits_when_already_held` and
    // `worker_singleton_lock_guard_acquires_when_free` read or write
    // the *same* cluster-wide
    // `worker::WORKER_LOCK_MAGIC`/`worker::LAUNCHER_LOCK_MAGIC`
    // advisory locks this crate's real code uses to detect "is a
    // worker/ launcher running". `cargo pgrx test` runs
    // `#[pg_test]`s in parallel by default, and each one is its
    // own separate Postgres backend *process* — so a plain
    // in-process `std::sync::Mutex` can't serialize these tests
    // against each other; only a lock Postgres's own (genuinely
    // cross-process) lock manager understands can.
    // `TestSerializeGuard` is exactly that: a separate, dedicated
    // advisory lock all of them hold for their entire
    // lock-touching section, so at most one ever runs that section at
    // a time.

    /// Dedicated advisory-lock key for [`TestSerializeGuard`] —
    /// distinct from `worker::WORKER_LOCK_MAGIC` itself (the lock
    /// being tested/simulated here), so acquiring this one never
    /// contends with whatever a test is about to do to *that*
    /// lock.
    const TEST_SERIALIZE_LOCK_MAGIC: i64 = 0x4342_5453; // b"CBTS"

    /// RAII guard for [`TEST_SERIALIZE_LOCK_MAGIC`]: blocks (a plain,
    /// session-scoped `pg_advisory_lock` — not
    /// `pg_try_advisory_lock`) until no other guard-holding test
    /// is mid-flight, and releases on every exit path via `Drop`
    /// (which still runs during a panic's unwind), rather
    /// than only after every assertion in the guarded section happens
    /// to pass.
    struct TestSerializeGuard;

    impl TestSerializeGuard {
        fn acquire() -> Self {
            Spi::run(&format!(
                r#"
                    SELECT
                        pg_catalog.pg_advisory_lock(
                            {TEST_SERIALIZE_LOCK_MAGIC})
                "#
            ))
            .expect("acquire test-serialize lock");
            Self
        }
    }

    impl Drop for TestSerializeGuard {
        fn drop(&mut self) {
            // Best-effort: a failure releasing this must never mask
            // whatever the test itself was already
            // panicking about.
            let _ = Spi::run(&format!(
                r#"
                    SELECT
                        pg_catalog.pg_advisory_unlock(
                            {TEST_SERIALIZE_LOCK_MAGIC})
                "#
            ));
        }
    }

    /// RAII guard for `worker::WORKER_LOCK_MAGIC` itself.
    /// [`Self::acquire`] takes it directly via `pg_advisory_lock`
    /// (bypassing `pg_try_advisory_lock`/
    /// `worker::try_take_singleton_lock`) to simulate
    /// "another worker already holds this database's lock"; for a
    /// lock `try_take_singleton_lock` itself already took,
    /// construct the guard directly (it's a unit struct) purely
    /// for the `Drop`-based release. Released on every exit path
    /// via `Drop` rather than a manual `pg_advisory_unlock` call
    /// an earlier failed assertion could skip — this lock is
    /// session-scoped, so unlike everything else these tests
    /// touch, it doesn't roll back with the test's own transaction.
    struct WorkerLockTestGuard;

    impl WorkerLockTestGuard {
        fn acquire() -> Self {
            Spi::run(&format!(
                r#"
                    SELECT
                        pg_catalog.pg_advisory_lock({}, (
                                SELECT
                                    oid::int4
                                FROM pg_catalog.pg_database
                                WHERE
                                    datname =
                                    pg_catalog.current_database()))
                "#,
                crate::worker::WORKER_LOCK_MAGIC
            ))
            .expect("acquire worker lock");
            Self
        }
    }

    impl Drop for WorkerLockTestGuard {
        fn drop(&mut self) {
            let _ = Spi::run(&format!(
                r#"
                    SELECT
                        pg_catalog.pg_advisory_unlock({}, (
                                SELECT
                                    oid::int4
                                FROM pg_catalog.pg_database
                                WHERE
                                    datname =
                                    pg_catalog.current_database()))
                "#,
                crate::worker::WORKER_LOCK_MAGIC
            ));
        }
    }

    /// Single-worker guard: simulates another worker
    /// already holding this database's advisory lock by taking it in
    /// this same session first (see
    /// `worker::try_take_singleton_lock`'s rustdoc
    /// for why a probe-then-acquire shape, not a bare re-acquire
    /// attempt, is what makes this deterministic from one
    /// `#[pg_test]` connection), then asserts the worker's own
    /// startup guard fn refuses to run.
    #[pg_test]
    fn worker_singleton_lock_guard_exits_when_already_held() {
        let _serialize = TestSerializeGuard::acquire();
        let _worker_lock = WorkerLockTestGuard::acquire();

        assert!(
            !crate::worker::try_take_singleton_lock(),
            "guard must refuse to run while another backend holds \
             the lock"
        );
    }

    /// The other half of
    /// [`worker_singleton_lock_guard_exits_when_already_held`]:
    /// with nobody holding the lock, the guard both reports success
    /// and actually takes it (so `worker::worker_lock_held` now
    /// sees it granted).
    #[pg_test]
    fn worker_singleton_lock_guard_acquires_when_free() {
        let _serialize = TestSerializeGuard::acquire();
        assert!(
            crate::worker::try_take_singleton_lock(),
            "guard must succeed when nobody holds the lock"
        );
        // Already held by the `try_take_singleton_lock()` call above
        // — this guard only owns its (eventual) release.
        let _worker_lock = WorkerLockTestGuard;
        assert!(
            crate::worker::worker_lock_held(),
            "the lock this guard just took must now be visible as \
             held"
        );
    }

    /// The worker version guard's skip path, driven as the worker
    /// drives it (`worker::guarded` around the maintenance round)
    /// with a forced mismatch: nothing is rebuilt, and the same round
    /// with the real version rebuilds the drifted index.
    #[pg_test]
    fn worker_version_guard_skips_maintenance_while_the_versions_differ()
     {
        install_am_opclasses();
        let table = "wvg_skip";
        build_local_index_with_drift(table, 1, 1000, 300);
        let index = format!("{table}_idx");
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}', 0.1)
            "#
        ))
        .expect("schedule_maintenance");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");

        let mut guard = crate::worker::VersionGuard::new();
        let (skipped, warnings) = capture_warnings(|| {
            crate::worker::guarded(
                &mut guard,
                "0.0.0-forced",
                crate::maintain::run_round,
            )
        });
        assert_eq!(
            skipped, None,
            "a version mismatch must skip the round"
        );
        assert!(
            warnings.iter().any(|w| w.contains("idle")),
            "warnings = {warnings:?}"
        );
        assert_eq!(
            drift_of(&index).0,
            300,
            "a skipped round rebuilds nothing"
        );

        let ran = crate::worker::guarded(
            &mut guard,
            env!("CARGO_PKG_VERSION"),
            crate::maintain::run_round,
        );
        assert_eq!(ran, Some(1), "matching versions run the round");
        assert_eq!(drift_of(&index).0, 0);
    }

    /// On a fresh install the library and the catalog agree, so the
    /// worker does not idle. `worker_version()` is STABLE and
    /// keeps the default PUBLIC `EXECUTE`.
    #[pg_test]
    fn worker_version_reports_matching_versions_on_a_fresh_install() {
        let (compiled, installed, idle) =
            Spi::get_three::<String, String, bool>(
                r#"
                    SELECT
                        compiled,
                        installed,
                        idle
                    FROM
                        cubelet.worker_version ()
                "#,
            )
            .expect("worker_version");
        assert_eq!(
            compiled.as_deref(),
            Some(env!("CARGO_PKG_VERSION"))
        );
        assert_eq!(
            installed, compiled,
            "installed == compiled on a fresh install"
        );
        assert_eq!(idle, Some(false));

        let extversion = Spi::get_one::<String>(
            r#"
                SELECT
                    extversion::text
                FROM
                    pg_catalog.pg_extension
                WHERE
                    extname = 'pg_cubelet'
            "#,
        )
        .expect("extversion");
        assert_eq!(installed, extversion);

        let (volatility, public_execute) =
            Spi::get_two::<String, bool>(
                r#"
                    SELECT
                        provolatile::text,
                        proacl IS NULL
                    FROM
                        pg_catalog.pg_proc
                    WHERE
                        oid = 'cubelet.worker_version()'::regprocedure
                "#,
            )
            .expect("pg_proc");
        assert_eq!(volatility.as_deref(), Some("s"));
        assert_eq!(public_execute, Some(true));
    }

    /// A `dblink` conninfo string pointing back at this same test
    /// cluster — `dblink_exec(conninfo, sql)` opens a brand-new
    /// backend, runs `sql` in its own autocommitted statement,
    /// and closes it. Needed because `pgrx-tests` wraps an
    /// *entire* `#[pg_test]` body in one transaction
    /// that's always rolled back client-side (win or lose) — so
    /// nothing a test does through its own
    /// `Spi::run`/`Spi::get_one` calls is *ever* visible to
    /// another backend, e.g. a real, separately-spawned worker
    /// process. Routing setup through `dblink_exec` instead gives
    /// genuinely committed, cross-backend-visible state, and also
    /// sidesteps `ALTER SYSTEM cannot run inside a transaction block`
    /// (a `dblink_exec` call isn't inside one, from its own
    /// connection's point of view).
    fn dblink_conninfo() -> String {
        Spi::run("CREATE EXTENSION IF NOT EXISTS dblink")
            .expect("create dblink");
        let port = Spi::get_one::<String>("SHOW port")
            .expect("show port")
            .unwrap();
        let dbname = Spi::get_one::<String>(
            r#"
                SELECT
                    current_database()::text
            "#,
        )
        .expect("current_database")
        .unwrap();
        let user = Spi::get_one::<String>(
            r#"
                SELECT
                    CURRENT_USER::text
            "#,
        )
        .expect("current_user")
        .unwrap();
        format!(
            "host=127.0.0.1 port={port} dbname={dbname} user={user}"
        )
    }

    /// Runs `sql` to completion through [`dblink_conninfo`]'s
    /// standalone, autocommitting connection — panics with `sql`
    /// and the error on failure, so a broken fixture step is easy
    /// to place.
    fn dblink_exec(
        conninfo: &str,
        sql: &str,
    ) {
        Spi::run(&format!(
            "SELECT dblink_exec('{conninfo}', $ddl${sql}$ddl$)"
        ))
        .unwrap_or_else(|e| {
            panic!("dblink_exec failed for {sql:?}: {e}")
        });
    }

    /// A caught Postgres ERROR: message, HINT and SQLSTATE.
    #[derive(Debug)]
    struct SqlError {
        message: String,
        hint: Option<String>,
        sqlstate: String,
    }

    /// The five-character SQLSTATE of `code` (the inverse of
    /// `MAKE_SQLSTATE`).
    fn sqlstate_of(code: PgSqlErrorCode) -> String {
        let packed = code as i32;
        let digit = |i: u32| {
            (((packed >> (6 * i)) & 0x3F) as u8 + b'0') as char
        };
        (0..5).map(digit).collect()
    }

    fn sql_error_of_caught(caught: CaughtError) -> SqlError {
        let report = match caught {
            CaughtError::PostgresError(e)
            | CaughtError::ErrorReport(e) => e,
            CaughtError::RustPanic { ereport, .. } => ereport,
        };
        SqlError {
            message: report.message().to_string(),
            hint: report.hint().map(str::to_string),
            sqlstate: sqlstate_of(report.sql_error_code()),
        }
    }

    /// Runs `f` in a subtransaction that is always rolled back and
    /// returns the ERROR it raised
    /// (like [`run_in_subtransaction_expecting_error`], but with
    /// SQLSTATE, DETAIL and HINT).
    fn error_of(
        f: impl FnOnce() + std::panic::UnwindSafe
    ) -> SqlError {
        let oldcontext = unsafe { pg_sys::CurrentMemoryContext };
        let oldowner = unsafe { pg_sys::CurrentResourceOwner };
        unsafe {
            pg_sys::BeginInternalSubTransaction(std::ptr::null());
            pg_sys::MemoryContextSwitchTo(oldcontext);
        }
        let outcome: Result<(), SqlError> = PgTryBuilder::new(|| {
            f();
            Ok(())
        })
        .catch_others(|caught| Err(sql_error_of_caught(caught)))
        .execute();
        unsafe {
            pg_sys::RollbackAndReleaseCurrentSubTransaction();
            pg_sys::MemoryContextSwitchTo(oldcontext);
            pg_sys::CurrentResourceOwner = oldowner;
        }
        match outcome {
            Err(error) => error,
            Ok(()) => panic!(
                "expected the statement to raise an ERROR, but it \
                 succeeded"
            ),
        }
    }

    /// The ERROR `sql` raises (rolled back afterwards).
    fn sql_error(sql: &str) -> SqlError {
        error_of(|| {
            Spi::run(sql).expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
        })
    }

    /// Asserts the SQLSTATE and that the message contains every part.
    fn assert_sql_error(
        error: &SqlError,
        sqlstate: &str,
        message_parts: &[&str],
    ) {
        assert_eq!(
            error.sqlstate, sqlstate,
            "wrong SQLSTATE: {error:?}"
        );
        for part in message_parts {
            assert!(
                error.message.contains(part),
                "message lacks {part:?}: {error:?}"
            );
        }
    }

    fn assert_sql_hint(
        error: &SqlError,
        part: &str,
    ) {
        let hint = error.hint.as_deref().unwrap_or_default();
        assert!(
            hint.contains(part),
            "hint lacks {part:?}: {error:?}"
        );
    }

    fn run_sql(sql: &str) {
        Spi::run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
    }

    /// `cubelet._install_opclasses` only creates the AM's
    /// opclasses once pgvector is actually present
    /// (`am::install_opclasses`'s rustdoc — it's a
    /// `WARNING`-and-skip no-op at `CREATE EXTENSION pg_cubelet`
    /// time otherwise, unlike this test binary's shared, one-time
    /// extension bootstrap, which necessarily runs before any test's
    /// own `CREATE EXTENSION vector`). Every test that runs
    /// `CREATE INDEX ... USING cubelet` must therefore install
    /// them itself, same as a real deployment's remedy —
    /// ordinarily harmless to repeat per test since
    /// each `#[pg_test]` rolls back its whole transaction, undoing
    /// both this and `create_extension_vector`'s `CREATE
    /// EXTENSION vector`.
    ///
    /// Tolerates the opclasses already being permanently (not
    /// rolled-back) installed — via a `DO` block's own
    /// `EXCEPTION`, not a Rust-level `PgTryBuilder` (see the
    /// reloption-validation tests' shared note on why: catching a
    /// DDL error that way leaves the rest of THIS transaction
    /// unusable for further SQL, empirically confirmed
    /// elsewhere in this file, whereas a PL/pgSQL `EXCEPTION` clause
    /// opens its own internal subtransaction and doesn't poison
    /// the caller). The one test that can trigger this:
    /// `am_local_vacuum_after_tail_delete_ keeps_scans_working`'s
    /// `dblink` connection genuinely commits its own
    /// opclass install (needed so a SEPARATE, real connection can see
    /// it), unlike every other test's own call here.
    fn install_am_opclasses() {
        create_extension_vector();
        Spi::run(
            "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
             EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
        )
        .expect("install pg_cubelet am opclasses");
    }

    /// `id::text -> "block:offset"` for every row of `table`: the
    /// TIDs that actually exist.
    fn ctid_map(
        table: &str
    ) -> std::collections::HashMap<String, String> {
        Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id::text AS id,
                                ctid::text AS ctid
                            FROM
                                {table}
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("select ctids")
                .map(|row| {
                    let id = row
                        .get_by_name::<String, _>("id")
                        .expect("get id")
                        .expect("id NOT NULL");
                    let ctid = row
                        .get_by_name::<String, _>("ctid")
                        .expect("get ctid")
                        .expect("ctid NOT NULL");
                    (id, ctid_to_id(&ctid))
                })
                .collect()
        })
    }

    /// Postgres's `"(block,offset)"` `tid` text form as
    /// `"block:offset"`.
    fn ctid_to_id(raw: &str) -> String {
        raw.trim_start_matches('(')
            .trim_end_matches(')')
            .replace(',', ":")
    }

    /// The `EXPLAIN` plan of `sql`, one `String` per output line.
    fn explain_lines(sql: &str) -> Vec<String> {
        Spi::connect(|client| {
            client
                .select(&format!("EXPLAIN {sql}"), None, &[])
                .expect("explain")
                .map(|row| {
                    row.get_by_name::<String, _>("QUERY PLAN")
                        .expect("get QUERY PLAN")
                        .expect("QUERY PLAN is NOT NULL")
                })
                .collect()
        })
    }

    // =========================================================================
    // The native engine (`local::*`).
    // =========================================================================

    /// A `[f_1,...,f_dim]` pgvector text literal, `{:.6}`-formatted
    /// so the generated SQL never depends on `f32::Display`'s
    /// exact (unspecified, can vary across Rust versions)
    /// formatting choices.
    fn vector_literal(v: &[f32]) -> String {
        let parts: Vec<String> =
            v.iter().map(|x| format!("{x:.6}")).collect();
        format!("[{}]", parts.join(","))
    }

    /// `n` vectors of `dim` dimensions, clustered around `n_clusters`
    /// random centers with small jitter — an "easy" synthetic
    /// dataset (well- separated clusters), generated entirely
    /// from `crate::local::rng::SplitMix64::new(seed)` so the
    /// whole fixture is reproducible independent of Postgres's
    /// own `random()`/`setseed()`.
    fn deterministic_clustered_vectors(
        seed: u64,
        n: usize,
        dim: usize,
        n_clusters: usize,
    ) -> Vec<Vec<f32>> {
        let mut rng = crate::local::rng::SplitMix64::new(seed);
        let centers: Vec<Vec<f32>> = (0..n_clusters)
            .map(|_| {
                (0..dim)
                    .map(|_| rng.next_f32() * 20.0 - 10.0)
                    .collect()
            })
            .collect();
        (0..n)
            .map(|i| {
                let center = &centers[i % n_clusters];
                center
                    .iter()
                    .map(|&c| c + (rng.next_f32() - 0.5) * 0.5)
                    .collect()
            })
            .collect()
    }

    /// Bulk-inserts `(1-based row id, vector)` pairs into `table(id,
    /// embedding)` as one multi-row `INSERT` — far fewer SPI round
    /// trips than one `INSERT` per row for a 10k-row fixture.
    fn bulk_insert_vectors(
        table: &str,
        vectors: &[Vec<f32>],
    ) {
        let mut sql =
            format!("INSERT INTO {table} (id, embedding) VALUES ");
        for (i, v) in vectors.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector)",
                i + 1,
                vector_literal(v)
            ));
        }
        Spi::run(&sql).expect("bulk insert vectors");
    }

    /// The `id`s of `table`'s `k` nearest neighbors of `query` by
    /// `<->`, forcing (`cubelet.am_enabled = off`) or allowing
    /// (`on`) the pg_cubelet-AM index to serve the plan — `exact
    /// = true` is this fixture's brute-force ground truth (a real
    /// seqscan+sort over pgvector's own operator, not a
    /// second, independent distance implementation), `exact = false`
    /// is whatever the AM under test actually returns.
    fn nearest_ids(
        table: &str,
        query: &[f32],
        k: usize,
        exact: bool,
    ) -> Vec<i64> {
        // A tiny test table can be cheaper to seqscan than to pay the
        // pg_cubelet AM's constant startup-cost estimate —
        // `enable_seqscan` (not just `cubelet.am_enabled`)
        // forces the intended path either way, so a
        // small fixture doesn't silently exercise the wrong code path
        // in either direction.
        Spi::run(if exact {
            "SET enable_seqscan = on"
        } else {
            "SET enable_seqscan = OFF"
        })
        .expect("set enable_seqscan");
        Spi::run(if exact {
            "SET cubelet.am_enabled = OFF"
        } else {
            "SET cubelet.am_enabled = on"
        })
        .expect("set cubelet.am_enabled");
        let ids = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id
                            FROM
                                {table}
                            ORDER BY
                                embedding <-> '{}'::vector
                            LIMIT {k}
                        "#,
                        vector_literal(query)
                    ),
                    None,
                    &[],
                )
                .expect("nearest_ids query")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("restore cubelet.am_enabled");
        ids
    }

    #[pg_test]
    fn am_local_build_and_scan_recall_smoke() {
        install_am_opclasses();
        let table = "am_local_recall_smoke";
        let dim = 64;
        let n = 10_000;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");

        let vectors = deterministic_clustered_vectors(42, n, dim, 20);
        bulk_insert_vectors(table, &vectors);

        // `seed` pinned: with the reloption's `0`/auto default the
        // projector/ k-means seed derives from wall clock +
        // index oid (`local::build:: derive_seed`), which
        // would make this recall bar re-roll per run.
        // n = 10_000 == the default small_n_threshold, so this build
        // takes the IVF path (`total < threshold` is false),
        // not the exact bootstrap — the recall bar below is a
        // real ANN measurement. rescore_multiplier = 10: in
        // 20 tight clusters of 500 rows the sketch cannot rank inside
        // a cluster, so the pool has to hold most of it; at
        // the default 3 this fixture's recall@10 is 0.805.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', seed = \
             42, rescore_multiplier = 10)"
        ))
        .expect("create local pg_cubelet index");

        let num_queries = 20;
        let mut total_recall = 0.0;
        for qi in 0..num_queries {
            let query = &vectors[qi * (n / num_queries)];
            let exact: std::collections::HashSet<i64> =
                nearest_ids(table, query, 10, true)
                    .into_iter()
                    .collect();
            let approx: std::collections::HashSet<i64> =
                nearest_ids(table, query, 10, false)
                    .into_iter()
                    .collect();
            let hits = exact.intersection(&approx).count();
            total_recall += hits as f64 / 10.0;
        }
        let mean_recall = total_recall / num_queries as f64;
        assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
    }

    #[pg_test]
    fn am_local_scan_results_are_sorted_by_true_distance() {
        install_am_opclasses();
        let table = "am_local_order_by_correctness";
        let dim = 32;
        let n = 5_000;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(7, n, dim, 15);
        bulk_insert_vectors(table, &vectors);
        // `small_n_threshold = 100` forces the IVF +
        // calibrated-Hamming + exact-rescore path at n = 5000
        // (the default 10k threshold would route this through
        // the trivially-sorted exact bootstrap instead,
        // and this test exists precisely to pin the IVF path's
        // ordering guarantee — `local::scan`'s full-pool
        // rescore).
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 7)"
        ))
        .expect("create local pg_cubelet index");

        let query = &vectors[123];
        let sql = format!(
            r#"
                SELECT
                    (embedding <-> '{}'::vector) AS d
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{}'::vector
                LIMIT 50
            "#,
            vector_literal(query),
            vector_literal(query)
        );

        // `enable_seqscan = off` — without this, the
        // planner's own cost model (a tiny table vs. the AM's
        // constant startup-cost estimate —
        // `am::amcostestimate`'s own rustdoc: "tiny
        // tables still seqscan") happily serves this via a plain
        // seqscan + sort instead, which is trivially,
        // vacuously "sorted by true distance" regardless of
        // whether `local::scan`'s IVF-mode rescore logic (the
        // actual thing under test) has any bugs at all — this
        // test would keep passing even if that logic were completely
        // broken. Verified via `EXPLAIN` that the pg_cubelet-AM index
        // path is the one actually exercised, not just
        // assumed.
        Spi::run("SET enable_seqscan = OFF")
            .expect("SET enable_seqscan = off");
        let plan = explain_lines(&sql).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "must use the pg_cubelet-AM index, not a seqscan: {plan}"
        );

        let distances: Vec<f64> = Spi::connect(|client| {
            client
                .select(&sql, None, &[])
                .expect("order-by-correctness query")
                .map(|row| {
                    row.get_by_name::<f64, _>("d").unwrap().unwrap()
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");

        assert!(!distances.is_empty());
        for pair in distances.windows(2) {
            assert!(
                pair[0] <= pair[1] + 1e-6,
                "results not sorted by true distance: {distances:?}"
            );
        }
    }

    #[pg_test]
    fn am_local_small_n_bootstrap_is_exact() {
        install_am_opclasses();
        let table = "am_local_small_n_exact";
        let dim = 16;
        let n = 500; // below the default small_n_threshold (10_000)

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(99, n, dim, 8);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        for qi in 0..10 {
            let query = &vectors[qi * 40];
            let exact = nearest_ids(table, query, 10, true);
            let approx = nearest_ids(table, query, 10, false);
            assert_eq!(
                exact, approx,
                "query {qi}: small-N bootstrap must be exact"
            );
        }
    }

    #[pg_test]
    fn am_local_empty_table_scan_returns_nothing() {
        install_am_opclasses();
        let table = "am_local_empty";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8))
            "#
        ))
        .expect("create table");
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index on an empty table");

        let count = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    count(*)
                FROM (
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '[0,0,0,0,0,0,0,0]'::vector
                    LIMIT 10) s
            "#
        ))
        .expect("empty-table scan query")
        .expect("count(*) is never NULL");
        assert_eq!(count, 0);
    }

    #[pg_test]
    fn am_local_null_vectors_are_skipped() {
        install_am_opclasses();
        let table = "am_local_null_vectors";
        let dim = 8;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");

        let vectors = deterministic_clustered_vectors(5, 50, dim, 4);
        bulk_insert_vectors(table, &vectors);
        // A handful of NULL-embedding rows interspersed — must not
        // crash the build, and must never appear in a scan's
        // results.
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                VALUES
                    (1001, NULL),
                    (1002, NULL),
                    (1003, NULL)
            "#
        ))
        .expect("insert null-vector rows");

        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        let returned: Vec<i64> =
            nearest_ids(table, &vectors[0], 100, false);
        assert!(!returned.contains(&1001));
        assert!(!returned.contains(&1002));
        assert!(!returned.contains(&1003));
    }

    #[pg_test]
    fn am_local_reindex_rebuilds_and_still_scans_correctly() {
        install_am_opclasses();
        let table = "am_local_reindex";
        let dim = 16;
        let n = 2_000;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(11, n, dim, 10);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        Spi::run(&format!("REINDEX INDEX {table}_idx"))
            .expect("REINDEX a local-mode pg_cubelet index");

        let query = &vectors[7];
        let exact: std::collections::HashSet<i64> =
            nearest_ids(table, query, 10, true).into_iter().collect();
        let approx: std::collections::HashSet<i64> =
            nearest_ids(table, query, 10, false)
                .into_iter()
                .collect();
        // n=2000 is below the default small_n_threshold, so this
        // rebuilds as the exact bootstrap — recall must be
        // exactly 1.0 post-REINDEX.
        assert_eq!(exact, approx);
    }

    /// A query vector of the wrong dimension must raise a
    /// clear error at scan time, not silently score garbage
    /// (the distance kernels' `debug_assert_eq!(a.len(), b.len())`
    /// compiles out in a release build, so the mismatch would
    /// otherwise truncate to the shorter length) or panic deep in
    /// the projector's fixed-size padding. Mirrors pgvector's own
    /// distance functions, which raise the identical wording for
    /// this exact mistake (confirmed against this machine's
    /// installed `vector.dylib`: `strings vector.dylib | grep
    /// "different vector dim"` -> `"different vector dimensions
    /// %d and %d"`). `small_n_threshold` is set below `n` so this
    /// exercises the clustered (`ivf_scan`) path, not just the
    /// flat bootstrap — the dimension check sits above both in
    /// `amgettuple`, but the clustered path is the one
    /// with fixed-size per-record buffers a mismatched query could
    /// actually overrun.
    #[pg_test]
    fn am_local_query_dimension_mismatch_errors() {
        install_am_opclasses();
        let table = "am_local_query_dim_mismatch";
        let dim = 8;
        let n = 200;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(31, n, dim, 5);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10)"
        ))
        .expect("create local pg_cubelet index");

        Spi::run("SET enable_seqscan = OFF")
            .expect("disable seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("enable pg_cubelet am");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '[0.1, 0.2, 0.3]'::vector
                    LIMIT 5
                "#
            ))
            .expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message =
            outcome.expect_err("expected a dimension-mismatch error");
        assert!(
            message.contains("different vector dimensions"),
            "message = {message}"
        );
        assert!(
            message.contains(&dim.to_string())
                && message.contains('3'),
            "message = {message}"
        );
    }

    /// Perf-fix regression guard (`local::scan::cached_directory` —
    /// the centroid directory now lives in `rd_amcache` and is
    /// read from pages only once per relcache lifetime): a stale
    /// cache would be INDISTINGUISHABLE from a fresh one if the
    /// data never changed (same seed -> byte-identical rebuild),
    /// so this test deletes a third of the rows between the
    /// cache-filling queries and the REINDEX — a stale
    /// directory would then hold the OLD build's centroids and
    /// list-head block numbers pointing into the NEW
    /// relfilenode's different layout, producing wrong results
    /// (or worse) instead of the exact answer. `scan_fraction =
    /// 1.0` + an oversized rescore pool make the clustered
    /// scan EXACT by construction (every list probed, every candidate
    /// rescored), so "correct" is equality with the seqscan ground
    /// truth, not a recall band.
    #[pg_test]
    fn am_local_dir_cache_reindex_staleness_canary() {
        install_am_opclasses();
        let table = "am_dir_cache_canary";
        let dim = 16;
        let n = 4_000;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(7, n, dim, 12);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 7, rescore_multiplier \
             = 100)"
        ))
        .expect("create clustered local index");

        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe every list");

        let q = &vectors[3];
        let r1 = nearest_ids(table, q, 10, false);
        let r2 = nearest_ids(table, q, 10, false);
        assert_eq!(
            r1, r2,
            "repeated scans must agree (cache determinism)"
        );
        let exact_before = nearest_ids(table, q, 10, true);
        assert_eq!(r1, exact_before, "full-probe scan must be exact");

        // Change the data, then rebuild — the new index has different
        // centroids/list layout, so serving the old cached directory
        // would be observable below.
        Spi::run(&format!(
            r#"
                DELETE FROM {table}
                WHERE id % 3 = 0
            "#
        ))
        .expect("delete a third");
        Spi::run(&format!("REINDEX INDEX {table}_idx"))
            .expect("REINDEX");

        let exact_after = nearest_ids(table, q, 10, true);
        let r3 = nearest_ids(table, q, 10, false);
        assert_eq!(
            r3, exact_after,
            "post-REINDEX scan must serve the NEW index (stale \
             rd_amcache directory?)"
        );

        Spi::run("RESET cubelet.scan_fraction")
            .expect("reset scan_fraction");
    }

    /// `local::metapage::write_init_fork_direct`: `ambuild-
    /// empty` must populate an unlogged index's `INIT_FORKNUM` with a
    /// real, byte-correct v2 metapage — not a zero/garbage page —
    /// because that's the only thing `ResetUnloggedRelations`
    /// copies back over `MAIN_ FORKNUM` after a crash restart. A
    /// live `#[pg_test]` can't reproduce the crash itself (that's
    /// the kill-drill's territory — see this function's own
    /// module docstring), but it CAN prove the write actually
    /// lands a full, correctly-tagged page via the direct
    /// `ExtendBufferedRel`/ `MarkBufferDirty`/
    /// `log_newpage_buffer` path (`write_init_fork_direct`'s
    /// actual implementation; not an
    /// `smgrwrite`/`smgrimmedsync` path),
    /// which is what a `GenericXLog`-routed write (the bug) would
    /// have skipped the WAL-durability half of while still
    /// passing this same in-session check — so this is a
    /// regression guard for the code path, not a substitute for
    /// the crash drill.
    #[pg_test]
    fn am_local_ambuildempty_writes_valid_init_fork_for_unlogged_table()
     {
        install_am_opclasses();
        let table = "am_local_unlogged_init_fork";
        let dim = 8;
        Spi::run(&format!(
            r#"
                CREATE UNLOGGED TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create unlogged table");
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index on an unlogged table");

        let init_size = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    pg_relation_size('{table}_idx'::regclass, 'init')
            "#
        ))
        .expect("init fork size query")
        .expect(
            "pg_relation_size is never NULL for an existing relation",
        );
        assert_eq!(
            init_size, 8192,
            "ambuildempty must write exactly one full page to \
             INIT_FORKNUM"
        );

        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        // The metapage's `version: u32` field sits immediately after
        // `PageHeaderData` (24 bytes — `metapage::read`'s own rustdoc
        // notes this same constant), little-endian — decoding
        // it by hand here (rather than trusting a
        // higher-level accessor) is the point: it proves the
        // exact bytes on disk, not just that some Rust-side
        // struct happened to parse successfully.
        let version_tag = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    get_byte(p, 24)::bigint + (get_byte(p, 25)::bigint
                        << 8) + (get_byte(p, 26)::bigint << 16) + (
                        get_byte(p, 27)::bigint << 24)
                FROM
                    get_raw_page ('{table}_idx', 'init', 0) p
            "#
        ))
        .expect("version tag query")
        .expect("not null");
        assert_eq!(
            version_tag, 2,
            "init fork must hold a v2 metapage, not a zero/garbage \
             page"
        );
    }

    /// `local::vacuum`: direct, deterministic proof that
    /// `ambulkdelete_local`'s list-page sweep actually removes
    /// entries from the index's own pages — not just that
    /// heap-level visibility hides them (the old no-op's
    /// accidental safety net). This calls
    /// `local::vacuum::ambulkdelete_local` straight from Rust with a
    /// synthetic "these TIDs are dead" predicate, deliberately
    /// WITHOUT ever deleting the underlying heap rows — isolating
    /// "did the index purge its own on-disk entries" from
    /// Postgres's own (unrelated, and already-covered-elsewhere)
    /// dead-tuple determination. Proof it worked:
    /// after the sweep, querying with a "dead"-marked row's own
    /// vector as the search query no longer finds that row via
    /// the local-mode AM (structurally impossible if its
    /// list-page entry is gone — not a recall statistic), while a
    /// forced seqscan over the still-fully-live heap still finds
    /// it.
    #[pg_test]
    fn am_local_vacuum_sweep_removes_marked_dead_entries_from_list_pages()
     {
        install_am_opclasses();
        let table = "am_local_vacuum_sweep";
        let dim = 24;
        let n = 3_000;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(31, n, dim, 12);
        bulk_insert_vectors(table, &vectors);
        // `small_n_threshold` forced well below `n` so this is the
        // clustered IVF path (list pages exist at all) — the
        // flat bootstrap has none to sweep (see
        // `local::vacuum`'s own module docstring).
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 17)"
        ))
        .expect("create local pg_cubelet index");

        // Every 100th row, marked dead below — scattered across the
        // dataset (not one list), so this also exercises the
        // sweep across multiple lists/pages in one VACUUM.
        let dead_ids: Vec<i64> =
            (1..=n as i64).step_by(100).collect();
        assert!(dead_ids.len() >= 10, "fixture sanity: {dead_ids:?}");

        // Baseline: each dead-marked row is still its own exact top-1
        // match through the AM (self-distance zero) before
        // the sweep runs.
        for &id in &dead_ids[..5] {
            let v = &vectors[(id - 1) as usize];
            let top1 = nearest_ids(table, v, 1, false);
            assert_eq!(
                top1,
                vec![id],
                "row {id} must be self-findable before the sweep"
            );
        }

        let ctids = ctid_map(table);
        let dead_set: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = dead_ids
            .iter()
            .map(|id| {
                let raw = ctids
                    .get(&id.to_string())
                    .expect("ctid for dead id");
                let (block, offset) =
                    raw.split_once(':').expect("block:offset");
                (
                    block.parse::<pg_sys::BlockNumber>().unwrap(),
                    offset.parse::<pg_sys::OffsetNumber>().unwrap(),
                )
            })
            .collect();
        let expected_dead = dead_set.len() as u64;

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        let sweep = unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(
                !meta.is_flat,
                "fixture sanity: must be the clustered IVF path"
            );
            let stats = crate::local::vacuum::ambulkdelete_local(
                index,
                &meta,
                crate::local::vacuum::dead_set_predicate(dead_set),
            );
            pg_sys::RelationClose(index);
            stats
        };
        assert_eq!(
            sweep.dead, expected_dead,
            "sweep must drop exactly the marked TIDs"
        );
        assert_eq!(
            sweep.live,
            n as u64 - expected_dead,
            "every non-dead-marked record must survive the sweep"
        );

        // Post-sweep: a dead-marked row's own vector must no longer
        // surface it via the AM at all (not even a lower
        // rank) — its list-page entry is gone, so this isn't
        // a recall/approximation question.
        for &id in &dead_ids[..5] {
            let v = &vectors[(id - 1) as usize];
            let approx = nearest_ids(table, v, 25, false);
            assert!(
                !approx.contains(&id),
                "row {id}'s list-page entry must be gone after the \
                 sweep, got {approx:?}"
            );
            // The heap row itself was never deleted — a forced
            // seqscan over the still-fully-live heap must
            // still find it, proving the difference above
            // is the index's own purge, not a vanished row.
            let exact = nearest_ids(table, v, 1, true);
            assert_eq!(
                exact,
                vec![id],
                "the heap row itself must still be fully live"
            );
        }

        // Sanity: surviving rows still serve normal ANN queries
        // correctly.
        let probe = &vectors[7];
        let exact: std::collections::HashSet<i64> =
            nearest_ids(table, probe, 10, true).into_iter().collect();
        let approx: std::collections::HashSet<i64> =
            nearest_ids(table, probe, 10, false)
                .into_iter()
                .collect();
        let hits = exact.intersection(&approx).count();
        assert!(
            hits >= 8,
            "surviving-row recall regressed after the sweep: \
             {hits}/10"
        );
    }

    /// End-to-end counterpart to the test above: a REAL `VACUUM`,
    /// triggered through `dblink` (a separate autocommitting
    /// connection — needed because a `#[pg_test]`'s own enclosing
    /// transaction can never see its own deletes as reclaimable),
    /// proving the wiring from `am::ambulkdelete` through to
    /// `local::vacuum::ambulkdelete_local` works when POSTGRES
    /// ITSELF decides which TIDs are dead, not a
    /// synthetic predicate. Also attempts the heap-truncation case
    /// (`VACUUM (TRUNCATE true)` after deleting the physically-last
    /// rows): pre-fix, a stale TID surviving into a truncated
    /// heap makes any scan that later probes it raise a hard
    /// `ERROR` from `table_index_fetch_ tuple` ("could not read
    /// block... it is out of range") — this asserts queries keep
    /// working (and keep excluding the deleted rows) after a real
    /// `VACUUM`, which is the property that actually matters —
    /// whether truncation itself actually happened isn't asserted
    /// (opportunistic/ lock-timing sensitive in general, and this
    /// test's own session must avoid opening the table at all
    /// before `VACUUM` runs — see the in-line comment on that
    /// below — which also rules out an easy before/after
    /// `pg_relation_size` comparison from here).
    ///
    /// `#[ignore]`d because a `dblink`-based real-VACUUM test has
    /// side effects a rolled-back `#[pg_test]` never has: unlike
    /// every other test's own `install_am_opclasses()` /
    /// `create_extension_vector()` call, `dblink`'s connection
    /// genuinely COMMITS `CREATE EXTENSION vector` and its table,
    /// leaving them in the shared test database for the rest of that
    /// `cargo pgrx test` invocation. Run in
    /// isolation: `cargo pgrx test pg17
    /// am_local_vacuum_after_tail_delete_ keeps_scans_working --
    /// --ignored --test-threads=1`. The synthetic sweep test
    /// above it is the always-run regression guard for this same
    /// fix; this one is the real, end-to-end confirmation on demand.
    #[pg_test]
    #[ignore = "dblink's CREATE EXTENSION vector and its table \
                genuinely commit, staying in the shared test \
                database for the rest of the suite run — see this \
                test's own rustdoc; run standalone with --ignored \
                --test-threads=1"]
    fn am_local_vacuum_after_tail_delete_keeps_scans_working() {
        let conninfo = dblink_conninfo();
        let table = "am_local_vacuum_truncate";
        let dim = 8;
        let n = 2_000usize;

        dblink_exec(
            &conninfo,
            "CREATE EXTENSION IF NOT EXISTS vector",
        );
        // NOT `dblink_perform(&conninfo,
        // "cubelet._install_opclasses()")` (the other
        // `dblink`-based AM tests' usual one-liner): unlike
        // every OTHER `#[pg_test]`'s in-session
        // `install_am_opclasses()` call (rolled back with the
        // rest of that test's transaction, so it
        // never outlives it), a `dblink` call genuinely COMMITS —
        // `cubelet._install_opclasses()`'s own rustdoc already
        // documents that it errors if called a second time
        // (`CREATE OPERATOR CLASS` has no `IF NOT EXISTS`).
        // Calling it unconditionally here DID (confirmed
        // empirically, running the full suite) permanently install
        // the opclasses in the shared test database on this
        // test's first run, breaking every OTHER test that
        // runs later in the same `cargo pgrx test` invocation
        // and calls `install_am_opclasses()` in its own
        // (never-committing) session. Swallowing exactly
        // `duplicate_object` makes this idempotent regardless
        // of run order — including a later re-run of this
        // very test against a reused cluster.
        dblink_exec(
            &conninfo,
            "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
             EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
        );
        // Defensive, not routine: cleans up a leftover from a
        // previous run against a reused test cluster (see
        // this test's trailing comment for why cleanup does
        // NOT happen at the end instead). Runs before
        // this session has touched `table` at all, so it can never
        // hit the same lock-ordering hazard.
        dblink_exec(
            &conninfo,
            &format!("DROP TABLE IF EXISTS {table}"),
        );
        dblink_exec(
            &conninfo,
            &format!(
                r#"
                    CREATE TABLE {table} (
                        id bigint PRIMARY KEY,
                        embedding vector ({dim}))
                "#
            ),
        );

        let vectors = deterministic_clustered_vectors(53, n, dim, 8);
        let mut insert_sql =
            format!("INSERT INTO {table} (id, embedding) VALUES ");
        for (i, v) in vectors.iter().enumerate() {
            if i > 0 {
                insert_sql.push(',');
            }
            insert_sql.push_str(&format!(
                "({}, '{}'::vector)",
                i + 1,
                vector_literal(v)
            ));
        }
        dblink_exec(&conninfo, &insert_sql);

        dblink_exec(
            &conninfo,
            &format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = 'local', \
                 small_n_threshold = 100, seed = 5)"
            ),
        );

        // Delete the physically-last quarter of the heap (freshly
        // bulk- loaded, so id order tracks heap block order)
        // — the candidate rows for `VACUUM (TRUNCATE true)`
        // to actually reclaim pages from.
        let tail_start = (n - n / 4) as i64;
        dblink_exec(
            &conninfo,
            &format!(
                r#"
                    DELETE FROM {table}
                    WHERE id >= {tail_start}
                "#
            ),
        );

        // Refresh this session's own MVCC snapshot — without this,
        // this long-running test transaction's own snapshot
        // could still block VACUUM from reclaiming the rows
        // just deleted on a different connection.
        // Deliberately NOT reading `pg_relation_size`/anything
        // else that would open the table from THIS session before the
        // `dblink` VACUUM below: doing so takes a lock that's held
        // for the rest of this test's (long-lived,
        // pgrx-tests-wrapped) transaction — long enough to
        // make `VACUUM (TRUNCATE true)`'s own brief
        // `AccessExclusiveLock` bid for the truncation step block
        // indefinitely (confirmed empirically: this test hung for
        // minutes until the pre-VACUUM size read was
        // removed). Every table access this test needs before
        // VACUUM completes goes through `dblink`'s
        // own separate connection instead.
        Spi::run(
            r#"
                SELECT
                    1
            "#,
        )
        .expect("refresh this session's own MVCC snapshot");
        dblink_exec(
            &conninfo,
            &format!("VACUUM ( TRUNCATE TRUE) {table}"),
        );

        // The real assertion: scans keep working post-VACUUM (no
        // stale-TID heap-fetch ERROR) and correctly exclude
        // the deleted rows.
        let survivor_query = &vectors[3];
        let approx: Vec<i64> =
            nearest_ids(table, survivor_query, 20, false);
        assert!(
            !approx.is_empty(),
            "a post-VACUUM scan must still return live rows"
        );
        for id in approx {
            assert!(
                id < tail_start,
                "a post-VACUUM scan returned deleted row {id} \
                 (tail_start={tail_start})"
            );
        }

        // Deliberately no `DROP TABLE` cleanup here: this session's
        // own `nearest_ids` queries just above hold
        // `AccessShareLock` on `table` for the rest of this
        // test's (pgrx-tests-wrapped, never committed until
        // rollback) transaction — a `dblink_exec` `DROP
        // TABLE` at this point would need `AccessExclusiveLock` and
        // block waiting for a lock this very session can't
        // release until this function returns, which can't
        // happen until the blocked `dblink_ exec` call itself
        // returns: a genuine self-deadlock (confirmed
        // empirically: this hung indefinitely with the drop left in).
        // The table is dropped defensively at the TOP of this
        // test instead (`DROP TABLE IF EXISTS`, before this
        // session ever touches it), so repeated runs against
        // a reused test cluster stay idempotent without ever
        // taking this lock ordering.
    }

    // NOTE for both reloption-validation tests below: nothing (not
    // even a catalog probe) runs after the `PgTryBuilder` catch —
    // pgrx's `PgTryBuilder` (0.19, `pg_try.rs`) catches the error
    // and `FlushErrorState()`s but opens NO subtransaction, so
    // the enclosing test transaction's state after a caught DDL
    // error is unusable for further SQL (empirically: earlier
    // uncommitted work becomes invisible). Every pre-existing
    // error-shape test in this file (e.g.
    // `am_ambuild_dimension_mismatch_errors`) follows the same
    // catch-assert-end pattern for the same reason.
    #[pg_test]
    fn am_local_invalid_mode_reloption_errors() {
        install_am_opclasses();
        let table = "am_local_bad_mode";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8))
            "#
        ))
        .expect("create table");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = \
                 'not_a_real_mode')"
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();
        let message = outcome.expect_err(
            "an invalid mode value must be rejected at DDL time",
        );
        assert!(
            message.contains("invalid value")
                && message.contains("mode"),
            "message = {message}"
        );
    }

    #[pg_test]
    fn am_local_bad_k_bits_reloption_errors() {
        install_am_opclasses();
        let table = "am_local_bad_k_bits";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8))
            "#
        ))
        .expect("create table");

        // k_bits = 100 passes the reloption's own min/max bounds
        // (0..4096, 0 reserved for "auto") but violates the
        // byte-packing multiple-of-8 rule enforced by
        // `local::options::amoptions`'s validate pass (a bare `k_bits
        // = 7` would instead hit Postgres's own out-of-bounds
        // check first).
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = 'local', \
                 k_bits = 100)"
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();
        let message = outcome.expect_err(
            "k_bits not a multiple of 8 must be rejected",
        );
        assert!(
            message.contains("multiple of 8"),
            "message = {message}"
        );
    }

    /// Since 0.10 the code width follows the dimension (RaBitQ: `D`
    /// bits, the dimension padded to a multiple of 64, at
    /// least 256) and the `k_bits` reloption is ignored: the
    /// metapage's `code_bits` field (the slot `k_bits` had: page
    /// offset 24 (header) + 20 = 44) reads 256 for a 128-d column,
    /// 768 for a 768-d one, and still 768 when `k_bits = 256` is
    /// given.
    #[pg_test]
    fn am_local_code_bits_follow_the_dimension_and_ignore_k_bits() {
        install_am_opclasses();
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");

        let meta_code_bits = |index: &str| -> i64 {
            Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        get_byte(p, 44)::bigint + (get_byte(p,
                            45)::bigint << 8) + (get_byte(p,
                            46)::bigint << 16) + (get_byte(p,
                            47)::bigint << 24)
                    FROM
                        get_raw_page ('{index}', 'main', 0) p
                "#
            ))
            .expect("code_bits query")
            .expect("not null")
        };

        let table_low = "am_code_bits_low";
        let dim_low = 128;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table_low} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim_low}))
            "#
        ))
        .expect("create low-dim table");
        let vectors_low =
            deterministic_clustered_vectors(71, 200, dim_low, 5);
        bulk_insert_vectors(table_low, &vectors_low);
        Spi::run(&format!(
            "CREATE INDEX {table_low}_idx ON {table_low} USING \
             cubelet (embedding vector_l2_ops) WITH (mode = \
             'local', small_n_threshold = 10, seed = 71)"
        ))
        .expect("create low-dim index");
        assert_eq!(
            meta_code_bits(&format!("{table_low}_idx")),
            256,
            "128d codes are padded to the 256-bit minimum"
        );

        let table_high = "am_code_bits_high";
        let dim_high = 768;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table_high} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim_high}))
            "#
        ))
        .expect("create high-dim table");
        let vectors_high =
            deterministic_clustered_vectors(72, 200, dim_high, 5);
        bulk_insert_vectors(table_high, &vectors_high);
        Spi::run(&format!(
            "CREATE INDEX {table_high}_idx ON {table_high} USING \
             cubelet (embedding vector_l2_ops) WITH (mode = \
             'local', small_n_threshold = 10, seed = 72)"
        ))
        .expect("create high-dim index");
        assert_eq!(
            meta_code_bits(&format!("{table_high}_idx")),
            768,
            "768d codes are 768 bits"
        );

        // An explicit `k_bits` is accepted and changes nothing.
        let table_explicit = "am_code_bits_explicit";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table_explicit} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim_high}))
            "#
        ))
        .expect("create explicit-k_bits table");
        bulk_insert_vectors(table_explicit, &vectors_high);
        Spi::run(&format!(
            "CREATE INDEX {table_explicit}_idx ON {table_explicit} \
             USING cubelet (embedding vector_l2_ops) WITH (mode = \
             'local', small_n_threshold = 10, seed = 72, k_bits = \
             256)"
        ))
        .expect("create explicit-k_bits index");
        assert_eq!(
            meta_code_bits(&format!("{table_explicit}_idx")),
            768,
            "k_bits is ignored: the codes are D bits"
        );
    }

    /// Part A quick win #3: the centroid-directory dimension cap is
    /// now validated at `ambuild` entry REGARDLESS of row count —
    /// see `local::build::ambuild_local`'s entry check and
    /// `local::pages::max_centroid_dimension`'s docs for the actual
    /// page-format-derived cap this asserts against (not a hardcoded
    /// "~2000"). This fixture is only 5 rows — far below the default
    /// `small_n_threshold` (10,000), so pre-fix it would have
    /// silently bootstrapped FLAT and never reached the dim check
    /// at all (the exact compat-run finding this closes:
    /// a >cap-dim table that starts flat would only discover the
    /// cap on some future REINDEX at scale).
    #[pg_test]
    fn am_local_dim_cap_rejected_even_for_a_flat_size_table() {
        install_am_opclasses();
        let cap = crate::local::pages::max_centroid_dimension();
        let dim = cap + 1;
        let table = "am_dim_cap_flat";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(91, 5, dim, 1);
        bulk_insert_vectors(table, &vectors);

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = 'local')"
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();
        let message = outcome.expect_err(
            "a dimension above the centroid-directory cap must be \
             rejected",
        );
        assert!(
            message.contains("supports at most")
                && message.contains(&cap.to_string()),
            "message = {message}"
        );
    }

    /// Cap-EXACT acceptance: a column at precisely
    /// `max_centroid_dimension()` must BUILD — clustered, not just
    /// flat — and scan; one past it is rejected naming the exact
    /// cap. Also pins the cap's value on standard 8KB pages (2038
    /// = (8192 - 24 page header - 8 dir header - 8
    /// list_head/list_count) / 4 bytes per f32) so a layout
    /// change that silently moves the boundary fails a test instead
    /// of only drifting the docs.
    #[pg_test]
    fn am_local_dim_cap_exact_boundary() {
        install_am_opclasses();
        let cap = crate::local::pages::max_centroid_dimension();
        assert_eq!(cap, 2038, "documented cap on 8KB pages");

        let table = "am_dim_cap_exact";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({cap}))
            "#
        ))
        .expect("create cap-dim table");
        let vectors = deterministic_clustered_vectors(92, 20, cap, 2);
        bulk_insert_vectors(table, &vectors);
        // small_n_threshold below the row count: this must exercise
        // the real IVF path (a one-entry-per-page centroid
        // directory), not the flat bootstrap that stores no
        // centroids at all.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 92)"
        ))
        .expect("a cap-dim column must build a clustered index");
        let top1 = nearest_ids(table, &vectors[3], 1, false);
        assert_eq!(
            top1,
            vec![4],
            "cap-dim index must scan correctly"
        );
        assert_eq!(
            last_scan_mode(),
            "h",
            "must be the clustered path"
        );

        // One past the cap: rejected, naming the exact cap.
        let table2 = "am_dim_cap_exact_plus1";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table2} (
                    id bigint PRIMARY KEY,
                    embedding vector ({}))
            "#,
            cap + 1
        ))
        .expect("create cap+1 table");
        expect_ddl_error(
            &format!(
                "CREATE INDEX {table2}_idx ON {table2} USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local')"
            ),
            &format!("supports at most {cap} dimensions"),
        );
    }

    // =========================================================================
    // Local aminsert (`local::insert`).
    // =========================================================================

    /// The metapage's `inserted_since_build` counter, read raw off
    /// block 0 via `pageinspect` (24-byte page header + the
    /// field's offset within the version's raw struct: 52 for v2,
    /// 60 for v3 — `local::metapage`'s `MetaPageV2Raw`/
    /// `MetaPageV3Raw`).
    fn meta_inserted_since_build(index: &str) -> i64 {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let version = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    get_byte(p, 24)::bigint
                FROM
                    get_raw_page ('{index}', 'main', 0) p
            "#
        ))
        .expect("version query")
        .expect("not null");
        let off = 24
            + if version == 3 {
                60
            } else {
                52
            };
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    get_byte(p, {off})::bigint + (get_byte(p,
                        {o1})::bigint << 8) + (get_byte(p,
                        {o2})::bigint << 16) + (get_byte(p,
                        {o3})::bigint << 24)
                FROM
                    get_raw_page ('{index}', 'main', 0) p
            "#,
            o1 = off + 1,
            o2 = off + 2,
            o3 = off + 3,
        ))
        .expect("counter query")
        .expect("not null")
    }

    /// Insert-then-scan recall on a CLUSTERED (IVF) index: inserted
    /// rows must appear in index scans, correctly ranked (exact
    /// heap rescore makes ranking exact by construction for any
    /// candidate the probe reaches; the tight-cluster fixture
    /// guarantees an inserted row's own list is probed for a
    /// query at its own vector). Also asserts the stats-staleness
    /// counter advanced by exactly the inserted row count.
    #[pg_test]
    fn am_local_insert_then_scan_finds_inserted_rows() {
        install_am_opclasses();
        let table = "am_insert_clustered";
        let dim = 24;
        let n = 6_000;
        let n_extra = 50;
        let n_clusters = 50;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        // One deterministic pool; rows 0..n build the index, rows
        // n..n+extra are inserted AFTER it exists (same
        // generator, so each inserted vector belongs to a
        // real cluster).
        let vectors = deterministic_clustered_vectors(
            61,
            n + n_extra,
            dim,
            n_clusters,
        );
        bulk_insert_vectors(table, &vectors[..n]);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 61)"
        ))
        .expect("create clustered local index");
        assert_eq!(
            meta_inserted_since_build(&format!("{table}_idx")),
            0
        );

        for (i, v) in vectors[n..].iter().enumerate() {
            Spi::run(&format!(
                r#"
                    INSERT INTO {table} (id, embedding)
                        VALUES ({}, '{}'::vector)
                "#,
                n + i + 1,
                vector_literal(v)
            ))
            .expect("insert row through aminsert");
        }
        assert_eq!(
            meta_inserted_since_build(&format!("{table}_idx")),
            n_extra as i64,
            "every insert must bump the staleness counter exactly \
             once"
        );

        // Every inserted row is its own exact top-1 through the index
        // (its vector's nearest list is its own cluster's,
        // which the probe ranks first; distance 0 wins the
        // exact rescore outright).
        for (i, v) in vectors[n..].iter().enumerate() {
            let id = (n + i + 1) as i64;
            let top1 = nearest_ids(table, v, 1, false);
            assert_eq!(
                top1,
                vec![id],
                "inserted row {id} must be self-findable"
            );
            assert_eq!(
                last_scan_mode(),
                "h",
                "clustered index must scan mode H"
            );
        }

        // Full-coverage determinism: with every list probed and an
        // oversized rescore pool, index top-10 == brute-force
        // top-10 exactly, for queries that hit inserted rows.
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe all lists");
        Spi::run("SET cubelet.rescore_multiplier = 1000")
            .expect("oversized pool");
        for v in vectors[n..].iter().step_by(10) {
            let exact = nearest_ids(table, v, 10, true);
            let approx = nearest_ids(table, v, 10, false);
            assert_eq!(
                exact, approx,
                "full-coverage scan must be exact"
            );
        }
        Spi::run("RESET cubelet.scan_fraction")
            .expect("reset fraction");
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset multiplier");
    }

    /// A NULL vector is skipped by `aminsert` (nothing to store —
    /// matching the build path's own NULL handling), with no
    /// error and no counter bump; scans keep working.
    #[pg_test]
    fn am_local_insert_null_vector_skipped() {
        install_am_opclasses();
        let table = "am_insert_null_vec";
        let dim = 8;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(62, 500, dim, 5);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 62)"
        ))
        .expect("create clustered local index");

        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (100000, NULL)
            "#
        ))
        .expect("NULL-vector insert must not error");
        assert_eq!(
            meta_inserted_since_build(&format!("{table}_idx")),
            0,
            "a skipped NULL-vector insert must not bump the counter"
        );
        let top1 = nearest_ids(table, &vectors[0], 1, false);
        assert_eq!(
            top1,
            vec![1],
            "scans unaffected by the NULL insert"
        );
    }

    /// Flat-mode insert (the honest v1 transition policy): a flat
    /// index stores no per-record data, so inserted rows appear
    /// in (exact) flat scans with zero index maintenance; the
    /// counter still advances, and REINDEX past the threshold
    /// converts to the clustered engine with the counter reset.
    /// (The 2x-threshold WARNING's trigger arithmetic is
    /// unit-tested in `local::insert::tests` — warnings aren't
    /// capturable from a `#[pg_test]`.)
    #[pg_test]
    fn am_local_insert_flat_mode_and_reindex_transition() {
        install_am_opclasses();
        let table = "am_insert_flat";
        let dim = 8;
        let threshold = 200;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(63, 500, dim, 5);
        // below threshold -> flat
        bulk_insert_vectors(table, &vectors[..100]);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = {threshold}, seed = 63)"
        ))
        .expect("create flat local index");
        let is_flat = |index: &str| -> i64 {
            Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        get_byte(p, 30)::bigint
                    FROM
                        get_raw_page ('{index}', 'main', 0) p
                "#
            ))
            .expect("is_flat query")
            .expect("not null")
        };
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        assert_eq!(
            is_flat(&format!("{table}_idx")),
            1,
            "must bootstrap flat"
        );

        // Insert rows 101..500 — grows past the threshold (and past
        // 2x = 400, where the WARNING fires); scans stay
        // exact throughout (the flat path reads the heap).
        let mut sql =
            format!("INSERT INTO {table} (id, embedding) VALUES ");
        for (i, v) in vectors[100..].iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector)",
                101 + i,
                vector_literal(v)
            ));
        }
        Spi::run(&sql).expect("bulk insert through aminsert");
        assert_eq!(
            meta_inserted_since_build(&format!("{table}_idx")),
            400,
            "each of the 400 inserts must bump the counter"
        );
        for probe in [0usize, 150, 499] {
            let exact = nearest_ids(table, &vectors[probe], 10, true);
            let approx =
                nearest_ids(table, &vectors[probe], 10, false);
            assert_eq!(
                exact, approx,
                "flat scans are exact at any size"
            );
            assert_eq!(last_scan_mode(), "flat");
        }

        // The documented transition: REINDEX converts to IVF (500 >=
        // 200) and resets the counter.
        Spi::run(&format!("REINDEX INDEX {table}_idx"))
            .expect("reindex");
        assert_eq!(
            is_flat(&format!("{table}_idx")),
            0,
            "REINDEX past the threshold must build the clustered \
             engine"
        );
        assert_eq!(
            meta_inserted_since_build(&format!("{table}_idx")),
            0,
            "REINDEX must reset the staleness counter"
        );
        let top1 = nearest_ids(table, &vectors[499], 1, false);
        assert_eq!(
            top1,
            vec![500],
            "post-REINDEX scans serve every row"
        );
        assert_eq!(last_scan_mode(), "h");
    }

    /// Chain extension: inserts past a list page's capacity must
    /// extend the chain (the two-page GenericXLog record) and
    /// stay fully scannable. `n_lists = 1` and d = 8 (one 256-bit
    /// code, the narrowest) pin capacity analytically: one list
    /// page holds 150 records on 8KB pages (blocks of 32 records:
    /// 40 + 5 x 1,024 + 150 x 20 <= 8,168), so 100 build rows + 700
    /// inserts (800 records, six pages) guarantees five extensions.
    #[pg_test]
    fn am_local_insert_chain_extension_stays_exact() {
        install_am_opclasses();
        let table = "am_insert_chain";
        let dim = 8;
        let n_build = 100;
        let n_insert = 700;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(
            64,
            n_build + n_insert,
            dim,
            4,
        );
        bulk_insert_vectors(table, &vectors[..n_build]);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 64, n_lists = 1)"
        ))
        .expect("create 1-list local index");

        let blocks = |index: &str| -> i64 {
            Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        pg_relation_size('{index}') / 8192
                "#
            ))
            .expect("size query")
            .expect("not null")
        };
        // metapage + 1 directory page + 1 list page.
        assert_eq!(
            blocks(&format!("{table}_idx")),
            3,
            "pre-insert block count"
        );

        let mut sql =
            format!("INSERT INTO {table} (id, embedding) VALUES ");
        for (i, v) in vectors[n_build..].iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector)",
                n_build + 1 + i,
                vector_literal(v)
            ));
        }
        Spi::run(&sql).expect("bulk insert through aminsert");
        assert_eq!(
            blocks(&format!("{table}_idx")),
            8,
            "800 records at 150/page must have extended the chain \
             by exactly five pages"
        );

        // With one list there is nothing to probe-select — a
        // full-pool scan is exact by construction; verify
        // against brute force.
        Spi::run("SET cubelet.rescore_multiplier = 1000")
            .expect("oversized pool");
        for probe in [0usize, 99, 100, 500, 799] {
            let exact = nearest_ids(table, &vectors[probe], 10, true);
            let approx =
                nearest_ids(table, &vectors[probe], 10, false);
            assert_eq!(
                exact, approx,
                "probe {probe}: single-list scan must be exact"
            );
        }
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset multiplier");
    }

    /// Filtered (metapage v3) insert: the appended record carries the
    /// filter value and NULL flag — inserted rows must honor
    /// equality filters in both scan modes, and a
    /// NULL-filter-value insert appears unfiltered
    /// but never matches an equality scankey.
    #[pg_test]
    fn am_local_insert_filtered_v3_pages() {
        install_am_opclasses();
        let table = "am_insert_filtered";
        let dim = 16;
        let n = 4_000;
        let n_tenants = 50; // 2% each
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int4)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(
            65,
            n + 3,
            dim,
            n_tenants,
        );
        bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 65)"
        ))
        .expect("create filtered local index");

        // Three inserts: tenant 7, tenant 8, and a NULL tenant.
        for (offset, tenant_sql) in
            [(0usize, "7"), (1, "8"), (2, "NULL")]
        {
            Spi::run(&format!(
                r#"
                    INSERT INTO {table} (id, embedding, tenant)
                        VALUES ({}, '{}'::vector, {})
                "#,
                n + 1 + offset,
                vector_literal(&vectors[n + offset]),
                tenant_sql
            ))
            .expect("insert through aminsert");
        }
        let id7 = (n + 1) as i64;
        let id8 = (n + 2) as i64;
        let id_null = (n + 3) as i64;

        // Both scan modes must find each insert under its own filter
        // (each queried at its OWN vector, so mode H's probe
        // reaches its list — querying a tenant-8 row with a
        // tenant-7 row's vector would test probe coverage,
        // not filter storage) and never leak it under the
        // other tenant's filter.
        for force in ["l", "h"] {
            Spi::run(&format!(
                "SET cubelet.force_scan_mode = '{force}'"
            ))
            .expect("force mode");
            let hits7 = filtered_nearest_ids(
                table,
                "tenant = 7",
                &vectors[n],
                5,
                false,
            );
            assert_eq!(last_scan_mode(), force);
            assert_eq!(
                hits7.first(),
                Some(&id7),
                "mode {force}: inserted tenant-7 row must top its \
                 own filtered query"
            );
            let hits8 = filtered_nearest_ids(
                table,
                "tenant = 8",
                &vectors[n + 1],
                5,
                false,
            );
            assert_eq!(
                hits8.first(),
                Some(&id8),
                "mode {force}: inserted tenant-8 row must top its \
                 own filtered query"
            );
            let leak = filtered_nearest_ids(
                table,
                "tenant = 8",
                &vectors[n],
                5,
                false,
            );
            assert!(
                !leak.contains(&id7),
                "mode {force}: tenant-7 insert must never match \
                 tenant = 8"
            );
            assert!(
                !hits7.contains(&id_null)
                    && !hits8.contains(&id_null)
                    && !leak.contains(&id_null),
                "mode {force}: a NULL-tenant insert never matches \
                 an equality filter"
            );
        }
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("restore force");

        // Unfiltered scans still see the NULL-tenant insert.
        let top1 = nearest_ids(table, &vectors[n + 2], 1, false);
        assert_eq!(
            top1,
            vec![id_null],
            "NULL-tenant insert must be fully indexed for \
             unfiltered scans"
        );
    }

    /// Insert -> delete -> VACUUM sweep -> scan interop: the sweep
    /// must drop dead INSERTED records (which live on pages
    /// `aminsert` wrote or extended, not just build-written ones)
    /// exactly like build-time ones, and surviving inserted
    /// records must keep scanning.
    #[pg_test]
    fn am_local_insert_then_vacuum_sweep_interop() {
        install_am_opclasses();
        let table = "am_insert_vacuum";
        let dim = 16;
        let n = 3_000;
        let n_extra = 40;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(66, n + n_extra, dim, 30);
        bulk_insert_vectors(table, &vectors[..n]);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 66)"
        ))
        .expect("create clustered local index");
        for (i, v) in vectors[n..].iter().enumerate() {
            Spi::run(&format!(
                r#"
                    INSERT INTO {table} (id, embedding)
                        VALUES ({}, '{}'::vector)
                "#,
                n + i + 1,
                vector_literal(v)
            ))
            .expect("insert through aminsert");
        }

        // Kill half the inserted rows plus a few originals.
        let dead_ids: Vec<i64> = (1..=20i64)
            .map(|i| (n as i64) + i * 2) // every other inserted row
            .chain([5i64, 105, 205])
            .collect();
        let ctids = ctid_map(table);
        let dead_set: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = dead_ids
            .iter()
            .map(|id| {
                let raw = ctids
                    .get(&id.to_string())
                    .expect("ctid for dead id");
                let (block, offset) =
                    raw.split_once(':').expect("block:offset");
                (block.parse().unwrap(), offset.parse().unwrap())
            })
            .collect();
        let expected_dead = dead_set.len() as u64;

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        let sweep = unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            let stats = crate::local::vacuum::ambulkdelete_local(
                index,
                &meta,
                crate::local::vacuum::dead_set_predicate(dead_set),
            );
            pg_sys::RelationClose(index);
            stats
        };
        assert_eq!(
            sweep.dead, expected_dead,
            "sweep must drop the marked TIDs"
        );
        assert_eq!(
            sweep.live,
            (n + n_extra) as u64 - expected_dead,
            "all other records (inserted ones included) must survive"
        );

        // Dead inserted rows are gone from the index; live inserted
        // rows (odd offsets) still self-find.
        for i in 1..=20i64 {
            let dead_id = n as i64 + i * 2;
            let v = &vectors[(dead_id - 1) as usize];
            let approx = nearest_ids(table, v, 25, false);
            assert!(
                !approx.contains(&dead_id),
                "swept inserted row {dead_id} must be gone from the \
                 index"
            );
        }
        for i in [1i64, 3, 5, 21, 39] {
            let live_id = n as i64 + i;
            let v = &vectors[(live_id - 1) as usize];
            let top1 = nearest_ids(table, v, 1, false);
            assert_eq!(
                top1,
                vec![live_id],
                "live inserted row {live_id} must survive"
            );
        }
    }

    /// Stats staleness: mode selection folds uncounted inserts
    /// into its denominator, so a value whose BUILD-time fraction
    /// sits just above `cubelet.mode_l_threshold` (routing to
    /// mode H) flips to mode L after enough inserts dilute the
    /// estimate — the conservative, exactness-preserving
    /// direction (`stats.rs`'s documented drift bound).
    #[pg_test]
    fn am_local_insert_staleness_biases_mode_selection_toward_l() {
        install_am_opclasses();
        let table = "am_insert_staleness";
        let dim = 8;
        let n = 3_000;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        // Tenant 0: exactly 120 rows = 4% of 3000 (> the 3% threshold
        // set below -> mode H); everyone else spread over
        // tenants 1..=28.
        let vectors =
            deterministic_clustered_vectors(67, n + 1_500, dim, 30);
        bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
            if i < 120 {
                0
            } else {
                1 + (i % 28)
            }
            .to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 67)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("3% threshold");

        let query = &vectors[0];
        let _ = filtered_nearest_ids(
            table,
            "tenant = 0",
            query,
            10,
            false,
        );
        assert_eq!(
            last_scan_mode(),
            "h",
            "4% build-time fraction must route to mode H before \
             inserts"
        );

        // 1500 inserts (none tenant 0): est = 120/(3000+1500) = 2.67%
        // < 3%.
        let mut sql = format!(
            "INSERT INTO {table} (id, embedding, tenant) VALUES "
        );
        for (i, v) in vectors[n..].iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector, {})",
                n + 1 + i,
                vector_literal(v),
                1 + (i % 28)
            ));
        }
        Spi::run(&sql).expect("bulk insert through aminsert");

        let _ = filtered_nearest_ids(
            table,
            "tenant = 0",
            query,
            10,
            false,
        );
        assert_eq!(
            last_scan_mode(),
            "l",
            "uncounted inserts must dilute the estimate below the \
             threshold (toward mode L)"
        );
    }

    /// Empty-list handling, both halves: (1) `ivf_scan`
    /// filters empty lists BEFORE `take(nprobe)`, so a probe slot is
    /// never wasted on a list with no records — pre-fix, an empty
    /// list whose centroid ranked strictly first would eat the
    /// whole budget at nprobe=1 and return NOTHING; (2)
    /// `aminsert_local` redirects an insert whose
    /// nearest centroid heads an empty list to the nearest NON-empty
    /// list, and the redirected record is findable. The
    /// empty-list state is synthesized via
    /// `build::test_overwrite_directory_entry` (directory
    /// surgery): k-means only leaves a centroid memberless on
    /// degenerate/tie-heavy inputs, and ties rank the non-empty twin
    /// first — no black-box fixture makes the empty entry
    /// STRICTLY nearest deterministically. The surgery orphans
    /// entry 1's former records, so every assertion below queries
    /// near the synthetic centroid only.
    #[pg_test]
    fn am_local_empty_list_never_wastes_probe_slots_and_redirects_inserts()
     {
        install_am_opclasses();
        let table = "am_empty_list";
        let dim = 8;
        let n = 400;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(68, n, dim, 2);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 68, n_lists = 2)"
        ))
        .expect("create 2-list local index");

        // Surgery: entry 1 becomes an EMPTY list whose centroid sits
        // at a far-off point Q no real data is near —
        // strictly nearest for any query at Q.
        let q = vec![100.0f32; dim];
        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(!meta.is_flat, "fixture sanity: clustered build");
            assert_eq!(meta.n_lists, 2, "fixture sanity: two lists");
            crate::local::build::test_overwrite_directory_entry(
                index,
                &meta,
                1,
                &q,
                crate::local::metapage::INVALID_BLOCK,
            );
            pg_sys::RelationClose(index);
        }

        // nprobe = 1 (ceil(0.0001 * 2) = 1): the single probe slot
        // must go to a NON-empty list even though the empty
        // entry ranks strictly first for a query at Q —
        // pre-fix this returned zero rows.
        Spi::run("SET cubelet.scan_fraction = 0.0001")
            .expect("nprobe = 1");
        let hits = nearest_ids(table, &q, 5, false);
        assert_eq!(last_scan_mode(), "h");
        assert!(
            !hits.is_empty(),
            "the only probe slot must be spent on a non-empty list, \
             never the empty one"
        );

        // Redirected insert: Q's nearest centroid is the empty entry,
        // so the insert must land in the nearest NON-empty
        // list — the same list the (fixed) scan probes first
        // for Q, so it's findable even at nprobe=1.
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9001, '{}'::vector)
            "#,
            vector_literal(&q)
        ))
        .expect("insert near the empty list's centroid");
        let top1 = nearest_ids(table, &q, 1, false);
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(
            top1,
            vec![9001],
            "the redirected insert must be findable at nprobe = 1"
        );
        Spi::run("RESET cubelet.scan_fraction")
            .expect("reset fraction");
    }

    // =========================================================================
    // Composite filter key + two-mode filtered scan.
    // Ground truth throughout is brute-force SQL over pgvector's own
    // operator (`WHERE <filter> ORDER BY embedding <-> q LIMIT k`
    // as a forced seqscan), never a second Rust distance
    // implementation.
    // =========================================================================

    /// Runs `sql` (a statement expected to FAIL) inside a plpgsql
    /// `DO` block and asserts the raised message contains
    /// `needle`. plpgsql's `EXCEPTION` clause runs the block body
    /// in its own subtransaction, so — unlike a Rust-side
    /// `PgTryBuilder` catch of a DDL error (see
    /// `install_am_opclasses`' rustdoc on transaction poisoning) —
    /// the caller's transaction stays fully usable afterward,
    /// letting one test assert several DDL failures in sequence.
    /// The sentinel `RAISE EXCEPTION` (errcode `raise_exception`,
    /// which no real DDL failure uses) distinguishes "didn't
    /// error at all" from "errored wrong".
    fn expect_ddl_error(
        sql: &str,
        needle: &str,
    ) {
        // The needle may sit in the message or the HINT.
        Spi::run(&format!(
            "DO $pg_cubelet_ddl$ DECLARE hint text; BEGIN {sql}; \
             RAISE EXCEPTION 'pg_cubelet-test: statement did not \
             error'; EXCEPTION WHEN raise_exception THEN RAISE; \
             WHEN others THEN GET STACKED DIAGNOSTICS hint = \
             PG_EXCEPTION_HINT; IF \
             position($pg_cubelet_needle${needle}$pg_cubelet_needle$ \
             IN SQLERRM || ' ' || coalesce(hint, '')) = 0 THEN \
             RAISE; END IF; END $pg_cubelet_ddl$"
        ))
        .unwrap_or_else(|e| {
            panic!("DDL error assertion failed for `{sql}`: {e}")
        });
    }

    /// `cubelet.last_scan_mode()` — which local scan path the most
    /// recent scan in this backend ran ('none'/'flat'/'h'/'l').
    fn last_scan_mode() -> String {
        Spi::get_one::<String>(
            r#"
                SELECT
                    cubelet.last_scan_mode ()
            "#,
        )
        .expect("last_scan_mode query")
        .expect("last_scan_mode is never NULL")
    }

    /// Bulk-inserts `(1-based id, vector, tenant)` rows into
    /// `table(id, embedding, tenant)`; `tenant_sql(i)` produces row
    /// `i`'s tenant column as a ready SQL literal (`"7"`,
    /// `"'t-7'"`, `"NULL"`).
    fn bulk_insert_vectors_with_tenant(
        table: &str,
        vectors: &[Vec<f32>],
        tenant_sql: impl Fn(usize) -> String,
    ) {
        let mut sql = format!(
            "INSERT INTO {table} (id, embedding, tenant) VALUES "
        );
        for (i, v) in vectors.iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector, {})",
                i + 1,
                vector_literal(v),
                tenant_sql(i)
            ));
        }
        Spi::run(&sql).expect("bulk insert vectors with tenant");
    }

    /// [`nearest_ids`]'s filtered sibling: the `id`s of `table`'s `k`
    /// nearest neighbors of `query` among rows satisfying
    /// `where_sql` — `exact = true` is the brute-force seqscan
    /// ground truth, `exact = false` the pg_cubelet-AM index path
    /// (which the caller should EXPLAIN-gate via
    /// [`assert_filtered_plan_uses_index`] at least once per
    /// fixture).
    fn filtered_nearest_ids(
        table: &str,
        where_sql: &str,
        query: &[f32],
        k: usize,
        exact: bool,
    ) -> Vec<i64> {
        Spi::run(if exact {
            "SET enable_seqscan = on"
        } else {
            "SET enable_seqscan = OFF"
        })
        .expect("set enable_seqscan");
        Spi::run(if exact {
            "SET cubelet.am_enabled = OFF"
        } else {
            "SET cubelet.am_enabled = on"
        })
        .expect("set cubelet.am_enabled");
        let ids = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id
                            FROM
                                {table}
                            WHERE
                                {where_sql}
                            ORDER BY
                                embedding <-> '{}'::vector
                            LIMIT {k}
                        "#,
                        vector_literal(query)
                    ),
                    None,
                    &[],
                )
                .expect("filtered_nearest_ids query")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("restore cubelet.am_enabled");
        ids
    }

    /// EXPLAIN-gates a filtered query: the plan must be an index scan
    /// over `index_name` with the filter pushed down as an `Index
    /// Cond` (the whole point of filter pushdown — a filter the
    /// executor applies post-hoc is pgvector's exact disease).
    fn assert_filtered_plan_uses_index(
        table: &str,
        where_sql: &str,
        query: &[f32],
        k: usize,
    ) {
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    {where_sql}
                ORDER BY
                    embedding <-> '{}'::vector
                LIMIT {k}
            "#,
            vector_literal(query)
        ))
        .join("\n");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan must use the pg_cubelet index: {plan}"
        );
        assert!(
            plan.contains("Index Cond"),
            "the filter qual must be pushed into the index scan, \
             not post-filtered: {plan}"
        );
    }

    /// DDL-shape validation: each unsupported layout must
    /// fail at `CREATE INDEX` time with an explicit, remedy-naming
    /// error — never build a wrong index silently.
    #[pg_test]
    fn am_local_filtered_ddl_validation_errors() {
        install_am_opclasses();
        let table = "am_filtered_ddl";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8),
                    tenant int8,
                    region int4,
                    flag bool)
            "#
        ))
        .expect("create table");

        // More than one filter column.
        expect_ddl_error(
            &format!(
                "CREATE INDEX {table}_i1 ON {table} USING cubelet \
                 (embedding vector_l2_ops, tenant, region) WITH \
                 (mode = 'local')"
            ),
            "at most one filter column",
        );
        // Filter column first / vector column not first.
        expect_ddl_error(
            &format!(
                "CREATE INDEX {table}_i2 ON {table} USING cubelet \
                 (tenant, embedding vector_l2_ops) WITH (mode = \
                 'local')"
            ),
            "FIRST column must be the vector column",
        );
        // Expression instead of a plain filter column.
        expect_ddl_error(
            &format!(
                "CREATE INDEX {table}_i3 ON {table} USING cubelet \
                 (embedding vector_l2_ops, (tenant + 1)) WITH (mode \
                 = 'local')"
            ),
            "not an expression",
        );
        // Unsupported filter type: bool has no pg_cubelet opclass at
        // all, so Postgres's own opclass resolution produces
        // the clear error before ambuild ever runs (ambuild's
        // own type check remains as the backstop for exotic
        // binary-coercible/custom-opclass cases).
        expect_ddl_error(
            &format!(
                "CREATE INDEX {table}_i4 ON {table} USING cubelet \
                 (embedding vector_l2_ops, flag) WITH (mode = \
                 'local')"
            ),
            "no default operator class",
        );
    }

    /// `am::reject_nondeterministic_filter_collation`: a
    /// text/varchar filter column's collation must be deterministic,
    /// because the stored value is a hash of its exact bytes
    /// (`pages::fnv1a64`) — see the function's own rustdoc for
    /// why. This machine's Postgres build is `--without-icu`
    /// (`pg_config --configure`), and Postgres only supports
    /// nondeterministic collations via ICU (confirmed by
    /// hand: `CREATE COLLATION x (provider = libc, locale = 'C',
    /// deterministic = false)` raises "nondeterministic collations
    /// not supported with this provider" here) — so no real
    /// nondeterministic collation exists to drive `ambuild`'s DDL
    /// path end to end on this machine. Two-part fallback per the
    /// gate: (1) the deterministic ("C-collation-accepts") case
    /// already runs end to end through real `CREATE INDEX` DDL in
    /// every other text-filter test in this file
    /// (e.g. `am_local_filtered_text_filter_matches_exactly_with_recheck`,
    /// which uses `text`'s default — deterministic — collation and
    /// must keep succeeding); (2) this test drives the rejection
    /// function directly with a synthetic `is_deterministic`
    /// bool, exercising the exact code path `ambuild` calls
    /// without needing a real ICU collation.
    #[pg_test]
    fn am_ambuild_rejects_nondeterministic_filter_collation() {
        // The accepting (deterministic) case must not raise.
        crate::am::reject_nondeterministic_filter_collation(
            true, "tenant", "public.t",
        );

        // The rejecting (nondeterministic) case must raise, naming
        // the column and the reason.
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            crate::am::reject_nondeterministic_filter_collation(
                false, "tenant", "public.t",
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "expected a nondeterministic-collation error",
        );
        assert!(message.contains("tenant"), "message = {message}");
        assert!(
            message.contains("nondeterministic collation"),
            "message = {message}"
        );
    }

    /// Unfiltered indexes must keep writing metapage v2 —
    /// byte-compatibility with earlier indexes is a live-format
    /// guarantee, not a fossil-reader one (v2 IS still what
    /// unfiltered builds produce, so every earlier index file
    /// keeps working with zero REINDEX and the unfiltered path
    /// can't drift). Filtered builds get v3.
    #[pg_test]
    fn am_local_filtered_metapage_version_split() {
        install_am_opclasses();
        let table = "am_filtered_meta_ver";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(3, 60, 8, 4);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 4).to_string()
        });

        Spi::run(&format!(
            "CREATE INDEX {table}_plain ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create unfiltered index");
        Spi::run(&format!(
            "CREATE INDEX {table}_filt ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = 'local')"
        ))
        .expect("create filtered index");

        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let version_of = |index: &str| -> i64 {
            Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        get_byte(p, 24)::bigint + (get_byte(p,
                            25)::bigint << 8) + (get_byte(p,
                            26)::bigint << 16) + (get_byte(p,
                            27)::bigint << 24)
                    FROM
                        get_raw_page ('{index}', 'main', 0) p
                "#
            ))
            .expect("version tag query")
            .expect("not null")
        };
        assert_eq!(
            version_of(&format!("{table}_plain")),
            2,
            "unfiltered builds must stay byte-identical v2"
        );
        assert_eq!(
            version_of(&format!("{table}_filt")),
            3,
            "filtered builds must bump to v3"
        );
    }

    /// Mode L end-to-end (recall 1.0 by construction
    /// at ~1% selectivity), on the HARD correlated construction:
    /// tenant == generator cluster, so each tenant's rows live in
    /// exactly one vector cluster — the case where graph/probe
    /// engines strand and the filter-first exact mode must win.
    /// Also covers the cross-type scankey path (`int4`
    /// column, `::int8` literal).
    #[pg_test]
    fn am_local_filtered_mode_l_is_exact_at_low_selectivity() {
        install_am_opclasses();
        let table = "am_filtered_mode_l";
        let dim = 24;
        let n = 6_000;
        // == n_clusters -> 1% selectivity, fully correlated
        let n_tenants = 100;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int4)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(21, n, dim, n_tenants);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 21)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");

        assert_filtered_plan_uses_index(
            table,
            "tenant = 7",
            &vectors[7],
            10,
        );

        for tenant in [0usize, 7, 42, 99] {
            // a row OF this tenant's cluster
            let query = &vectors[tenant + n_tenants];
            let where_sql = format!("tenant = {tenant}");
            let exact = filtered_nearest_ids(
                table, &where_sql, query, 10, true,
            );
            let approx = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                exact, approx,
                "tenant {tenant}: mode L must be exact (recall \
                 1.0), including order"
            );
            assert_eq!(
                last_scan_mode(),
                "l",
                "1% selectivity must route to mode L"
            );
        }

        // Cross-type scankey: an int8 literal against the int4 column
        // still reaches the index as an Index Cond (the
        // operator family's loose cross-type members) and
        // matches the same rows.
        assert_filtered_plan_uses_index(
            table,
            "tenant = 7::int8",
            &vectors[7],
            10,
        );
        let exact = filtered_nearest_ids(
            table,
            "tenant = 7::int8",
            &vectors[107],
            10,
            true,
        );
        let approx = filtered_nearest_ids(
            table,
            "tenant = 7::int8",
            &vectors[107],
            10,
            false,
        );
        assert_eq!(
            exact, approx,
            "cross-type equality must filter identically"
        );
    }

    /// Mode H end-to-end at mid selectivity (spec: recall >= 0.9 at
    /// 20%+ on easy data), correlated construction (each tenant =
    /// 4 whole clusters).
    #[pg_test]
    fn am_local_filtered_mode_h_recall_at_mid_selectivity() {
        install_am_opclasses();
        let table = "am_filtered_mode_h";
        let dim = 24;
        let n = 8_000;
        let n_clusters = 20;
        let n_tenants = 5; // tenant = cluster % 5 -> 20% selectivity

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(33, n, dim, n_clusters);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            ((i % n_clusters) % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 33)"
        ))
        .expect("create filtered local index");

        assert_filtered_plan_uses_index(
            table,
            "tenant = 2",
            &vectors[2],
            10,
        );

        let num_queries = 10;
        let mut total_recall = 0.0;
        for qi in 0..num_queries {
            let row = qi * (n / num_queries) + 3;
            let tenant = (row % n_clusters) % n_tenants;
            let query = &vectors[row];
            let where_sql = format!("tenant = {tenant}");
            let exact: std::collections::HashSet<i64> =
                filtered_nearest_ids(
                    table, &where_sql, query, 10, true,
                )
                .into_iter()
                .collect();
            let approx: std::collections::HashSet<i64> =
                filtered_nearest_ids(
                    table, &where_sql, query, 10, false,
                )
                .into_iter()
                .collect();
            assert_eq!(
                last_scan_mode(),
                "h",
                "20% selectivity must route to mode H"
            );
            total_recall +=
                exact.intersection(&approx).count() as f64 / 10.0;
        }
        let mean_recall = total_recall / num_queries as f64;
        // Visible under `--nocapture` — the measured number behind
        // the bar, for benchmark bookkeeping.
        eprintln!(
            "pg_cubelet: filtered mode-H mean recall@10 = \
             {mean_recall}"
        );
        assert!(
            mean_recall >= 0.9,
            "filtered mode-H mean recall@10 = {mean_recall}"
        );
    }

    /// Uniform-random (unclustered) vectors — deliberately NOT
    /// [`deterministic_clustered_vectors`]'s tight generator
    /// clusters. Tried that first (with `tenant` correlated to
    /// cluster, matching every other filtered test here) and,
    /// empirically, no amount of re-tuning cluster overlap kept
    /// recall off the 1.0 ceiling past a ~5% probe fraction: the
    /// ~40x intra/inter-cluster gap means a query's true top-k always
    /// lands in its own generator cluster, which any `nprobe` >=
    /// a handful already ranks first. Real IVF corpora don't get
    /// this shortcut — a genuine high-dimensional embedding's
    /// true top-k spreads across a nontrivial fraction of nearby
    /// Voronoi cells (the C1 sweep's actual 0.833-at-12.6%
    /// -scanned / 0.967-at-50%-scanned curve) — and unclustered
    /// random vectors reproduce that same "no shortcut" property
    /// at unit-test scale: no cluster structure for k-means to
    /// exploit, so measured recall below genuinely tracks the
    /// probed fraction instead of stepping straight to
    /// 1.0 (confirmed by the diagnostic sweep that produced this
    /// fixture's parameters: 0.01->0.30, 0.05->0.56, 0.1->0.71,
    /// 0.2->0.93, 0.5->1.0).
    fn uniform_random_vectors(
        seed: u64,
        n: usize,
        dim: usize,
    ) -> Vec<Vec<f32>> {
        let mut rng = crate::local::rng::SplitMix64::new(seed);
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| rng.next_f32() * 20.0 - 10.0)
                    .collect()
            })
            .collect()
    }

    /// `scan::effective_nprobe`: a filtered mode-H scan's DEFAULT
    /// probe fraction (no `cubelet.scan_fraction` override at
    /// all) now ramps above the unfiltered `4/sqrt(n_lists)`
    /// baseline. Compares recall at the OLD fraction (reproduced
    /// via an explicit `cubelet.scan_fraction` override —
    /// the pre-fix behavior) against the actual shipped default (no
    /// override) on the identical fixture/query set: the new default
    /// must never recall worse, and — on this fixture —
    /// measurably better.
    ///
    /// Uses [`uniform_random_vectors`], not the "correlated"
    /// generator ([`deterministic_clustered_vectors`]) every
    /// other filtered test in this file shares — see that
    /// function's own docs for why: this test is exercising the
    /// nprobe/recall CURVE itself (a property of how spread-out
    /// true nearest neighbors are relative to probed lists), not
    /// the filter-pushdown/selectivity story the correlated fixture
    /// exists for and the other filtered tests already cover end
    /// to end. `tenant` is a plain round-robin tag here,
    /// uncorrelated with vector value — enough to reach mode H,
    /// nothing more.
    #[pg_test]
    fn am_local_filtered_scan_fraction_ramp_improves_recall() {
        install_am_opclasses();
        let table = "am_fraction_ramp";
        let dim = 24;
        let n = 4_000;
        // 20% selectivity per tenant -> mode H, round-robin (uncorrelated
        let n_tenants = 5;
        // with vector value — see uniform_random_vectors' own docs
        // for why this fixture needs no cluster/tenant
        // correlation to be meaningful: it's exercising the
        // nprobe/recall curve itself, not the filter pushdown
        // story the OTHER filtered tests already cover).
        // An explicit `n_lists`, well above
        // `kmeans::default_n_lists`'s `ceil(sqrt(4000))`
        // (~63) auto value — a finer partition than the
        // auto default is what the C1 production-scale sweep this
        // ramp is based on actually used.
        let n_lists: u32 = 400;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = uniform_random_vectors(101, n, dim);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 101, n_lists \
             = {n_lists})"
        ))
        .expect("create filtered local index");

        // Reproduces precisely what pre-fix
        // `resolve_nprobe`/`effective_nprobe` would have used
        // as the (unramped) default at this `n_lists`.
        let old_fraction = 4.0 / (n_lists as f64).sqrt();

        // Force H so the comparison is apples-to-apples regardless of
        // the selectivity estimator's exact fraction (20% is
        // comfortably above the 0.01 default threshold
        // anyway).
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force h");

        let measure_recall = |fraction_override: Option<f64>| -> f64 {
            Spi::run(&format!(
                "SET cubelet.scan_fraction = {}",
                fraction_override.unwrap_or(0.0)
            ))
            .expect("set scan_fraction");
            let num_queries = 8;
            let mut total_recall = 0.0;
            for qi in 0..num_queries {
                let row = qi * (n / num_queries) + 5;
                let tenant = row % n_tenants;
                let query = &vectors[row];
                let where_sql = format!("tenant = {tenant}");
                let exact: std::collections::HashSet<i64> =
                    filtered_nearest_ids(
                        table, &where_sql, query, 10, true,
                    )
                    .into_iter()
                    .collect();
                let approx: std::collections::HashSet<i64> =
                    filtered_nearest_ids(
                        table, &where_sql, query, 10, false,
                    )
                    .into_iter()
                    .collect();
                assert_eq!(
                    last_scan_mode(),
                    "h",
                    "must exercise mode H at this fraction"
                );
                total_recall +=
                    exact.intersection(&approx).count() as f64 / 10.0;
            }
            total_recall / num_queries as f64
        };

        let recall_old_default = measure_recall(Some(old_fraction));
        // 0.0 = no override = today's real default
        let recall_new_default = measure_recall(None);

        Spi::run("RESET cubelet.scan_fraction")
            .expect("reset scan_fraction");
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("restore force_scan_mode");

        eprintln!(
            "pg_cubelet: scan_fraction ramp — old default \
             ({old_fraction:.4}) recall@10 = {recall_old_default}, \
             new default (ramped) recall@10 = {recall_new_default}"
        );
        assert!(
            recall_new_default >= recall_old_default,
            "the ramped default must recall at least as well as the \
             old unfiltered-tuned default: \
             old={recall_old_default}, new={recall_new_default}"
        );
        assert!(
            recall_new_default > recall_old_default,
            "expected a REAL improvement on this harder fixture, \
             not just a tie: old={recall_old_default}, \
             new={recall_new_default}"
        );
    }

    /// The mode boundary is the `cubelet.mode_l_threshold` GUC, and
    /// `cubelet.force_scan_mode` overrides the estimator outright
    /// (the documented fallback if the stats sketch misleads) —
    /// both observable via `cubelet.last_scan_mode()`.
    #[pg_test]
    fn am_local_filtered_mode_boundary_and_force_override() {
        install_am_opclasses();
        let table = "am_filtered_boundary";
        let dim = 16;
        let n = 3_000;
        let n_tenants = 5; // 20% each

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(44, n, dim, 15);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 44)"
        ))
        .expect("create filtered local index");

        let query = &vectors[123];
        let run = |k: usize| {
            let _ = filtered_nearest_ids(
                table,
                "tenant = 3",
                query,
                k,
                false,
            );
        };

        // Default threshold (0.01) vs a 20% tenant: mode H.
        run(10);
        assert_eq!(last_scan_mode(), "h");

        // Threshold above the true fraction: mode L.
        Spi::run("SET cubelet.mode_l_threshold = 0.5")
            .expect("set threshold");
        run(10);
        assert_eq!(
            last_scan_mode(),
            "l",
            "raising the threshold must flip to L"
        );
        Spi::run("RESET cubelet.mode_l_threshold")
            .expect("restore threshold");

        // Forced modes win regardless of the estimate/threshold.
        Spi::run("SET cubelet.force_scan_mode = 'l'")
            .expect("force l");
        run(10);
        assert_eq!(last_scan_mode(), "l");
        // Forced L is the exact mode — results must equal ground
        // truth even at 20% selectivity.
        let exact = filtered_nearest_ids(
            table,
            "tenant = 3",
            query,
            10,
            true,
        );
        Spi::run("SET cubelet.force_scan_mode = 'l'")
            .expect("force l again");
        let forced_l = filtered_nearest_ids(
            table,
            "tenant = 3",
            query,
            10,
            false,
        );
        assert_eq!(exact, forced_l, "forced mode L must be exact");

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force h");
        Spi::run("SET cubelet.mode_l_threshold = 1.0")
            .expect("threshold that would say L");
        run(10);
        assert_eq!(
            last_scan_mode(),
            "h",
            "force_scan_mode must beat the threshold"
        );
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("restore force");
        Spi::run("RESET cubelet.mode_l_threshold")
            .expect("restore threshold");
    }

    /// Text filter columns: values are stored as 64-bit hashes, so
    /// matches are candidates until the executor re-checks the
    /// original qual against the heap tuple (`xs_recheck = true`
    /// — the documented text-recheck design). With duplicated
    /// values across many rows (the collision-free analogue — a
    /// true FNV-1a64 collision isn't constructible in a test) the
    /// recheck must pass everything through unchanged and never
    /// leak a wrong-tenant row.
    #[pg_test]
    fn am_local_filtered_text_filter_matches_exactly_with_recheck() {
        install_am_opclasses();
        let table = "am_filtered_text";
        let dim = 16;
        let n = 4_000;
        let n_tenants = 50; // 2% each

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant text)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(55, n, dim, n_tenants);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            format!("'tenant-{}'", i % n_tenants)
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 55)"
        ))
        .expect("create text-filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");

        assert_filtered_plan_uses_index(
            table,
            "tenant = 'tenant-7'",
            &vectors[7],
            10,
        );

        for t in [0usize, 7, 49] {
            let where_sql = format!("tenant = 'tenant-{t}'");
            let query = &vectors[t + n_tenants];
            let exact = filtered_nearest_ids(
                table, &where_sql, query, 10, true,
            );
            let approx = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                exact, approx,
                "tenant-{t}: text mode L must be exact"
            );
            assert_eq!(last_scan_mode(), "l");
        }

        // Mode H with a text filter: approximate recall, but the hash
        // match
        // + executor recheck must still never return a wrong-tenant
        //   row.
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force h");
        let approx = filtered_nearest_ids(
            table,
            "tenant = 'tenant-7'",
            &vectors[57],
            25,
            false,
        );
        assert_eq!(last_scan_mode(), "h");
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("restore force");
        assert!(
            !approx.is_empty(),
            "mode H must find same-tenant rows"
        );
        for id in &approx {
            let tenant: String = Spi::get_one::<String>(&format!(
                r#"
                    SELECT
                        tenant
                    FROM
                        {table}
                    WHERE
                        id = {id}
                "#
            ))
            .expect("tenant lookup")
            .expect("tenant not null");
            assert_eq!(
                tenant, "tenant-7",
                "row {id} leaked through the text filter"
            );
        }
    }

    /// NULL filter values: never match an equality scankey (SQL
    /// semantics), but the rows stay fully indexed and searchable
    /// without a filter.
    #[pg_test]
    fn am_local_filtered_null_filter_values() {
        install_am_opclasses();
        let table = "am_filtered_nulls";
        let dim = 16;
        let n = 3_000;
        let n_tenants = 50;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(66, n, dim, n_tenants);
        // Every 10th row has a NULL tenant.
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            if i % 10 == 0 {
                "NULL".to_string()
            } else {
                (i % n_tenants).to_string()
            }
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 66)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");

        // Filtered: exact match against ground truth (which excludes
        // NULLs by SQL semantics) in both modes.
        let query = &vectors[57]; // tenant 7 (57 % 10 != 0)
        let exact = filtered_nearest_ids(
            table,
            "tenant = 7",
            query,
            10,
            true,
        );
        let approx = filtered_nearest_ids(
            table,
            "tenant = 7",
            query,
            10,
            false,
        );
        assert_eq!(
            exact, approx,
            "NULL tenants must never match mode L"
        );
        assert_eq!(last_scan_mode(), "l");
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force h");
        let approx_h = filtered_nearest_ids(
            table,
            "tenant = 7",
            query,
            25,
            false,
        );
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("restore force");
        let null_ids: std::collections::HashSet<i64> = (0..n as i64)
            .filter(|i| i % 10 == 0)
            .map(|i| i + 1)
            .collect();
        assert!(
            approx_h.iter().all(|id| !null_ids.contains(id)),
            "NULL tenants must never match mode H either"
        );

        // Unfiltered search on the same index: a NULL-tenant row is
        // still indexed and findable (its own vector's top-1
        // is itself).
        let null_row = 40usize; // id 41, tenant NULL
        let top1 = nearest_ids(table, &vectors[null_row], 1, false);
        assert_eq!(
            top1,
            vec![null_row as i64 + 1],
            "a NULL-tenant row must stay searchable without a filter"
        );
    }

    /// The small-N flat bootstrap with a filter column: exact by
    /// construction (it reads the filter column straight off live
    /// heap tuples), reported as mode 'flat'.
    #[pg_test]
    fn am_local_filtered_flat_bootstrap_is_exact() {
        install_am_opclasses();
        let table = "am_filtered_flat";
        let dim = 12;
        let n = 400; // below the default small_n_threshold

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(77, n, dim, 8);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            if i % 20 == 0 {
                "NULL".to_string()
            } else {
                (i % 10).to_string()
            }
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = 'local')"
        ))
        .expect("create flat filtered local index");

        assert_filtered_plan_uses_index(
            table,
            "tenant = 3",
            &vectors[3],
            10,
        );
        for t in [1usize, 3, 9] {
            let query = &vectors[t + 10];
            let where_sql = format!("tenant = {t}");
            let exact = filtered_nearest_ids(
                table, &where_sql, query, 10, true,
            );
            let approx = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                exact, approx,
                "tenant {t}: flat filtered scan must be exact"
            );
            assert_eq!(last_scan_mode(), "flat");
        }
    }

    /// VACUUM's list-page sweep on format-v3 pages: surviving records
    /// must keep their filter values byte-identical (a compaction
    /// that shifted the filter arrays out of step with the TIDs
    /// would silently misfilter every later scan), dead records
    /// must stop matching.
    #[pg_test]
    fn am_local_filtered_vacuum_sweep_preserves_filter_values() {
        install_am_opclasses();
        let table = "am_filtered_vacuum";
        let dim = 16;
        let n = 3_000;
        let n_tenants = 50;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(88, n, dim, n_tenants);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 88)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");

        // Mark every 100th row dead (ids 1, 101, ...), WITHOUT
        // deleting the heap rows — isolating the index's own
        // purge exactly like
        // `am_local_vacuum_sweep_removes_marked_dead_entries_from_list_pages`.
        let dead_ids: Vec<i64> =
            (1..=n as i64).step_by(100).collect();
        let ctids = ctid_map(table);
        let dead_set: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = dead_ids
            .iter()
            .map(|id| {
                let raw = ctids
                    .get(&id.to_string())
                    .expect("ctid for dead id");
                let (block, offset) =
                    raw.split_once(':').expect("block:offset");
                (
                    block.parse::<pg_sys::BlockNumber>().unwrap(),
                    offset.parse::<pg_sys::OffsetNumber>().unwrap(),
                )
            })
            .collect();
        let expected_dead = dead_set.len() as u64;

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        let sweep = unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(
                !meta.is_flat,
                "fixture sanity: clustered path required"
            );
            assert!(
                meta.has_filter(),
                "fixture sanity: filtered index required"
            );
            let stats = crate::local::vacuum::ambulkdelete_local(
                index,
                &meta,
                crate::local::vacuum::dead_set_predicate(dead_set),
            );
            pg_sys::RelationClose(index);
            stats
        };
        assert_eq!(sweep.dead, expected_dead);
        assert_eq!(sweep.live, n as u64 - expected_dead);

        // Dead id 101 (tenant 0): its own vector no longer surfaces
        // it via the filtered scan; surviving tenant-0 rows
        // still filter exactly.
        let dead_row = 100usize; // id 101, tenant 100 % 50 = 0
        let approx = filtered_nearest_ids(
            table,
            "tenant = 0",
            &vectors[dead_row],
            25,
            false,
        );
        assert_eq!(last_scan_mode(), "l");
        assert!(
            !approx.contains(&101),
            "swept entry must be gone from filtered results: \
             {approx:?}"
        );
        assert!(
            approx.iter().all(|id| (*id - 1) % n_tenants as i64 == 0),
            "every surviving result must still carry tenant 0: \
             {approx:?}"
        );
        // And a live tenant-0 row is still its own filtered top-1.
        // id 151, tenant 0, not in the dead set
        let live_row = 150usize;
        let top1 = filtered_nearest_ids(
            table,
            "tenant = 0",
            &vectors[live_row],
            1,
            false,
        );
        assert_eq!(top1, vec![live_row as i64 + 1]);
    }

    /// A pure equality query (no ORDER BY) must never be served — or
    /// errored — by a pg_cubelet index: `amcostestimate` disables
    /// orderby-less paths (rows with a NULL vector aren't in the
    /// index, so a keys-only index scan would silently lose
    /// them), leaving the planner on the seqscan
    /// even when `enable_seqscan = off` makes both paths penalized.
    #[pg_test]
    fn am_filtered_keys_only_query_never_uses_the_pg_cubelet_index() {
        install_am_opclasses();
        let table = "am_filtered_keys_only";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (8),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(99, 200, 8, 4);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 4).to_string()
        });
        // The row a keys-only pg_cubelet scan would silently lose:
        // NULL vector, matching tenant.
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding, tenant)
                    VALUES (9001, NULL, 3)
            "#
        ))
        .expect("insert null-vector row");
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 99)"
        ))
        .expect("create filtered local index");

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    tenant = 3
            "#
        ))
        .join("\n");
        assert!(
            !plan.contains(&format!("{table}_idx")),
            "a keys-only plan must not use the pg_cubelet index: \
             {plan}"
        );
        let ids: Vec<i64> = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id
                            FROM
                                {table}
                            WHERE
                                tenant = 3
                            ORDER BY
                                id
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("keys-only query")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert!(
            ids.contains(&9001),
            "the NULL-vector row must survive a keys-only query: \
             {ids:?}"
        );
    }

    /// The unfiltered path through a FILTERED index behaves
    /// exactly like an unfiltered one: filter arrays are skipped,
    /// never read, and recall matches the unfiltered baseline on
    /// the same data/seed.
    #[pg_test]
    fn am_local_filtered_index_unfiltered_scan_matches_plain_index() {
        install_am_opclasses();
        let dim = 24;
        let n = 5_000;
        let vectors =
            deterministic_clustered_vectors(111, n, dim, 20);

        let mk = |table: &str, with_filter: bool| {
            Spi::run(&format!(
                r#"
                    CREATE TABLE {table} (
                        id bigint PRIMARY KEY,
                        embedding vector ({dim}),
                        tenant int8)
                "#
            ))
            .expect("create table");
            bulk_insert_vectors_with_tenant(table, &vectors, |i| {
                (i % 10).to_string()
            });
            let cols = if with_filter {
                "(embedding vector_l2_ops, tenant)"
            } else {
                "(embedding vector_l2_ops)"
            };
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 {cols} WITH (mode = 'local', small_n_threshold = \
                 100, seed = 111)"
            ))
            .expect("create local index");
        };
        mk("am_unfilt_plain", false);
        mk("am_unfilt_filt", true);

        // Same seed + same data -> identical projector/k-means state,
        // so an UNFILTERED query must return the identical
        // result set through both indexes (the filter arrays
        // change record layout, never membership or scoring).
        for qi in [5usize, 1234, 4321] {
            let a = nearest_ids(
                "am_unfilt_plain",
                &vectors[qi],
                10,
                false,
            );
            assert_eq!(last_scan_mode(), "h");
            let b = nearest_ids(
                "am_unfilt_filt",
                &vectors[qi],
                10,
                false,
            );
            assert_eq!(last_scan_mode(), "h");
            assert_eq!(
                a, b,
                "unfiltered scans must be identical across \
                 plain/filtered indexes"
            );
        }
    }

    // =========================================================================
    // Native engine quick wins: probe and pool defaults, and the
    // STORAGE PLAIN notice.
    // =========================================================================

    const SEPARATION_768D: f32 = 0.4;
    const SEPARATION_128D: f32 = 0.57;

    struct GaussianNoise(crate::local::rng::SplitMix64);

    impl GaussianNoise {
        fn next(&mut self) -> f32 {
            let u1 = self.0.next_f32().max(1e-7);
            let u2 = self.0.next_f32();
            (-2.0 * u1.ln()).sqrt()
                * (std::f32::consts::TAU * u2).cos()
        }
    }

    /// `n` points of a Gaussian mixture: `components` blobs of unit
    /// noise around centers drawn from N(0, separation^2), point
    /// `i` in blob `i % components`.
    fn gaussian_mixture(
        seed: u64,
        n: usize,
        dim: usize,
        components: usize,
        separation: f32,
    ) -> Vec<Vec<f32>> {
        let mut noise =
            GaussianNoise(crate::local::rng::SplitMix64::new(seed));
        let centers: Vec<Vec<f32>> = (0..components)
            .map(|_| {
                (0..dim).map(|_| noise.next() * separation).collect()
            })
            .collect();
        (0..n)
            .map(|i| {
                centers[i % components]
                    .iter()
                    .map(|&c| c + noise.next())
                    .collect()
            })
            .collect()
    }

    /// Inserts `(id, embedding, extra...)` rows 250 at a time: a
    /// 768-d row is 7 KB of text.
    fn insert_in_chunks(
        table: &str,
        columns: &str,
        vectors: &[Vec<f32>],
        extra: impl Fn(usize) -> String,
    ) {
        for (chunk_no, chunk) in vectors.chunks(250).enumerate() {
            let rows: Vec<String> = chunk
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    let row = chunk_no * 250 + i;
                    format!(
                        "({}, '{}'::vector{})",
                        row + 1,
                        vector_literal(v),
                        extra(row)
                    )
                })
                .collect();
            Spi::run(&format!(
                "INSERT INTO {table} ({columns}) VALUES {}",
                rows.join(",")
            ))
            .expect("insert chunk");
        }
    }

    fn index_meta(
        index_name: &str
    ) -> crate::local::metapage::MetaPage {
        let oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{index_name}'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(oid);
            let meta = crate::local::metapage::read(index);
            pg_sys::RelationClose(index);
            meta
        }
    }

    /// `ORDER BY embedding <op> q LIMIT k` ids, from the pg_cubelet
    /// index (`exact = false`) or the pgvector sequential scan
    /// that is the ground truth (`exact = true`).
    fn nearest_ids_by(
        table: &str,
        op: &str,
        query: &[f32],
        k: usize,
        exact: bool,
    ) -> Vec<i64> {
        Spi::run(if exact {
            "SET enable_seqscan = on"
        } else {
            "SET enable_seqscan = OFF"
        })
        .expect("set enable_seqscan");
        Spi::run(if exact {
            "SET cubelet.am_enabled = OFF"
        } else {
            "SET cubelet.am_enabled = on"
        })
        .expect("set cubelet.am_enabled");
        let ids = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        "SELECT id FROM {table} ORDER BY embedding \
                         {op} '{}'::vector LIMIT {k}",
                        vector_literal(query)
                    ),
                    None,
                    &[],
                )
                .expect("nearest_ids_by query")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("restore cubelet.am_enabled");
        ids
    }

    struct ProbeRun {
        recall: f64,
        lists_probed: i32,
        rescored: i64,
    }

    fn probe_run(
        table: &str,
        op: &str,
        queries: &[Vec<f32>],
        truth: &[Vec<i64>],
    ) -> ProbeRun {
        let mut recall = 0.0;
        let mut last = (0, 0);
        for (query, exact) in queries.iter().zip(truth) {
            recall += recall_of(
                exact,
                &nearest_ids_by(table, op, query, 10, false),
            );
            let stats = scan_stats();
            last = (stats.lists_probed, stats.rescored);
        }
        ProbeRun {
            recall: recall / queries.len() as f64,
            lists_probed: last.0,
            rescored: last.1,
        }
    }

    /// Builds `table` (a Gaussian mixture of `n` rows) with a
    /// default-options pg_cubelet index, then compares the
    /// calibrated defaults with the 0.9.0 ones, which the GUCs
    /// reproduce exactly: `scan_fraction = 4 / sqrt(n_lists)`,
    /// `rescore_multiplier = 10` and `scan_prune = off`.
    fn defaults_against_the_090_defaults(
        table: &str,
        dim: usize,
        opclass: &str,
        op: &str,
        separation: f32,
    ) -> (ProbeRun, ProbeRun) {
        install_am_opclasses();
        let (n, n_queries, components) = (20_000, 40, 64);
        let all = gaussian_mixture(
            7,
            n + n_queries,
            dim,
            components,
            separation,
        );
        let (rows, queries) = all.split_at(n);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        insert_in_chunks(table, "id, embedding", rows, |_| {
            String::new()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding {opclass}) WITH (mode = 'local', seed = 42)"
        ))
        .expect("create local index");

        let meta = index_meta(&format!("{table}_idx"));
        assert!(meta.calibrated(), "20,000 rows are calibrated");
        assert_eq!(
            meta.rescore_multiplier, 0,
            "the pool is calibrated, not pinned"
        );
        let truth: Vec<Vec<i64>> = queries
            .iter()
            .map(|q| nearest_ids_by(table, op, q, 10, true))
            .collect();

        let new = probe_run(table, op, queries, &truth);
        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            4.0 / (meta.n_lists as f64).sqrt()
        ))
        .expect("0.9.0 scan_fraction");
        Spi::run("SET cubelet.rescore_multiplier = 10")
            .expect("0.9.0 rescore_multiplier");
        // 0.9.0 rescored the whole pool: the early stop is off for
        // the reproduction.
        Spi::run("SET cubelet.scan_prune = OFF")
            .expect("0.9.0 rescored the whole pool");
        let old = probe_run(table, op, queries, &truth);
        Spi::run("RESET cubelet.scan_fraction")
            .expect("reset scan_fraction");
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset rescore_multiplier");
        Spi::run("RESET cubelet.scan_prune")
            .expect("reset scan_prune");

        eprintln!(
            "pg_cubelet: {dim}-d {op}: new defaults recall@10 {:.4} \
             ({} lists, {} rescored), 0.9.0 defaults {:.4} ({} \
             lists, {} rescored)",
            new.recall,
            new.lists_probed,
            new.rescored,
            old.recall,
            old.lists_probed,
            old.rescored
        );
        assert_eq!(new.lists_probed as u32, meta.calib_nprobe);
        assert_eq!(
            old.lists_probed as u32,
            crate::local::options::legacy_nprobe(meta.n_lists)
        );
        assert!(
            new.rescored <= i64::from(meta.calib_pool),
            "{} rows",
            new.rescored
        );
        assert_eq!(old.rescored, 1000);
        let per_list = 20_000.0 / f64::from(meta.n_lists);
        assert!(
            crate::local::calibrate::pair_cost(
                meta.calib_nprobe,
                meta.calib_pool,
                per_list
            ) < crate::local::calibrate::pair_cost(
                old.lists_probed as u32,
                1000,
                per_list
            ),
            "the calibrated pair must cost less than the 0.9.0 \
             constants"
        );
        (new, old)
    }

    #[pg_test]
    fn am_local_calibrated_defaults_hold_recall_95_for_less_than_the_090_defaults_at_768d_cosine()
     {
        let (new, _old) = defaults_against_the_090_defaults(
            "am_defaults_768",
            768,
            "vector_cosine_ops",
            "<=>",
            SEPARATION_768D,
        );
        assert!(
            new.recall >= 0.95,
            "recall@10 at the new defaults = {}",
            new.recall
        );
    }

    #[pg_test]
    fn am_local_calibrated_defaults_hold_recall_95_for_less_than_the_090_defaults_at_128d_l2()
     {
        let (new, _old) = defaults_against_the_090_defaults(
            "am_defaults_128",
            128,
            "vector_l2_ops",
            "<->",
            SEPARATION_128D,
        );
        assert!(
            new.recall >= 0.95,
            "recall@10 at the new defaults = {}",
            new.recall
        );
    }

    fn recall_over(
        table: &str,
        wheres: &[String],
        queries: &[Vec<f32>],
        truth: &[Vec<i64>],
        k: usize,
    ) -> f64 {
        let mut recall = 0.0;
        for ((where_sql, query), exact) in
            wheres.iter().zip(queries).zip(truth)
        {
            recall += recall_of(
                exact,
                &filtered_nearest_ids(
                    table, where_sql, query, k, false,
                ),
            );
        }
        recall / queries.len() as f64
    }

    /// Mode H on a pushed, vector-correlated key (each tenant is
    /// whole blobs), at 1 % and 10 % selectivity, half the
    /// queries from inside their tenant's region and half from
    /// outside it. The calibrated defaults do not reach a scan
    /// with a pushed key: it keeps the 0.9.0 pool, so its answers
    /// are exactly the ones `rescore_multiplier = 10` gives.
    #[pg_test]
    fn am_local_filtered_mode_h_keeps_the_090_pool_and_its_recall() {
        install_am_opclasses();
        let (n, n_queries, components, dim) = (20_000, 40, 100, 128);
        let all = gaussian_mixture(
            11,
            n + n_queries,
            dim,
            components,
            SEPARATION_128D,
        );
        let (rows, queries) = all.split_at(n);
        for (table, tenants) in [
            ("am_filtered_1pct", 100usize),
            ("am_filtered_10pct", 10),
        ] {
            Spi::run(&format!(
                r#"
                    CREATE TABLE {table} (
                        id bigint PRIMARY KEY,
                        embedding vector ({dim}),
                        tenant int8)
                "#
            ))
            .expect("create table");
            insert_in_chunks(
                table,
                "id, embedding, tenant",
                rows,
                |row| format!(", {}", (row % components) % tenants),
            );
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops, tenant) WITH (mode = \
                 'local', seed = 11)"
            ))
            .expect("create filtered local index");
            let meta = index_meta(&format!("{table}_idx"));
            assert_eq!(meta.rescore_multiplier, 0);
            assert!(meta.calibrated());

            let wheres: Vec<String> = (0..n_queries)
                .map(|qi| {
                    let own = (n + qi) % components % tenants;
                    let tenant = if qi % 2 == 0 {
                        own
                    } else {
                        (own + 1 + qi % (tenants - 1)) % tenants
                    };
                    format!("tenant = {tenant}")
                })
                .collect();
            let truth: Vec<Vec<i64>> = wheres
                .iter()
                .zip(queries)
                .map(|(w, q)| {
                    filtered_nearest_ids(table, w, q, 10, true)
                })
                .collect();

            assert_filtered_plan_uses_index(
                table,
                &wheres[0],
                &queries[0],
                10,
            );
            Spi::run("SET cubelet.force_scan_mode = 'h'")
                .expect("1% is mode L by default");
            let new =
                recall_over(table, &wheres, queries, &truth, 10);
            assert_eq!(last_scan_mode(), "h");
            Spi::run("SET cubelet.rescore_multiplier = 10")
                .expect("0.9.0 pool");
            let old =
                recall_over(table, &wheres, queries, &truth, 10);
            Spi::run("RESET cubelet.rescore_multiplier")
                .expect("reset pool");
            Spi::run("SET cubelet.force_scan_mode = 'auto'")
                .expect("reset mode");

            eprintln!(
                "pg_cubelet: mode H at {}% ({table}): recall@10 \
                 {new:.4} at the default pool, {old:.4} at the \
                 0.9.0 pool",
                100 / tenants
            );
            assert_eq!(
                new, old,
                "{table}: a scan with a pushed key must rescore the \
                 0.9.0 pool"
            );
        }
    }

    /// `LIMIT 100` behind a residual `WHERE` that passes 10 % of the
    /// rows whichever blob they sit in, filled by
    /// `relaxed_order`: the candidates of the first lists decide
    /// which rows come back, so the iterative path keeps the
    /// 0.9.0 probe count. The pool needs no such care, because the
    /// scan deepens until the executor is satisfied.
    #[pg_test]
    fn am_local_iterative_scan_keeps_the_090_probe_count_when_filling_limit_100()
     {
        install_am_opclasses();
        let (n, n_queries, components, dim) = (20_000, 30, 100, 128);
        let all = gaussian_mixture(
            13,
            n + n_queries,
            dim,
            components,
            SEPARATION_128D,
        );
        let (rows, queries) = all.split_at(n);
        let table = "am_iterative_limit_100";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    grp int8)
            "#
        ))
        .expect("create table");
        insert_in_chunks(table, "id, embedding, grp", rows, |row| {
            format!(", {}", (row / components) % 10)
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', seed = \
             13)"
        ))
        .expect("create local index");
        let meta = index_meta(&format!("{table}_idx"));
        let wheres: Vec<String> = (0..n_queries)
            .map(|qi| format!("grp = {}", qi % 10))
            .collect();
        let truth: Vec<Vec<i64>> = wheres
            .iter()
            .zip(queries)
            .map(|(w, q)| {
                filtered_nearest_ids(table, w, q, 100, true)
            })
            .collect();

        set_iterative_scan("relaxed_order");
        let new = recall_over(table, &wheres, queries, &truth, 100);
        let first_batch_lists = scan_stats().lists_probed as u32;
        assert_eq!(
            first_batch_lists,
            crate::local::options::legacy_nprobe(meta.n_lists),
            "the first batch probes the 0.9.0 count of lists"
        );

        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            4.0 / (meta.n_lists as f64).sqrt()
        ))
        .expect("0.9.0 scan_fraction");
        Spi::run("SET cubelet.rescore_multiplier = 10")
            .expect("0.9.0 pool");
        let old = recall_over(table, &wheres, queries, &truth, 100);

        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            (f64::from(meta.default_nprobe()) - 0.5)
                / f64::from(meta.n_lists)
        ))
        .expect("calibrated scan_fraction");
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset pool");
        let forced =
            recall_over(table, &wheres, queries, &truth, 100);
        Spi::run("RESET cubelet.scan_fraction").expect("reset");

        eprintln!(
            "pg_cubelet: iterative LIMIT 100 behind a 10% residual: \
             recall@100 {new:.4} at the shipped defaults, {old:.4} \
             at the 0.9.0 ones, {forced:.4} with the calibrated \
             probe count forced"
        );
        assert!(
            new + 0.02 >= old,
            "iterative scans lost recall: {new} against {old}"
        );
        assert!(
            forced + 0.05 < new,
            "the new probe count must cost this cell recall, or the \
             0.9.0 count is not needed: {forced} against {new}"
        );
    }

    struct NoticeReport {
        message: String,
        detail: String,
        hint: String,
    }

    fn capture_notice_reports<T>(
        f: impl FnOnce() -> T
    ) -> (T, Vec<NoticeReport>) {
        static CAPTURED: Mutex<Vec<(i32, String, String, String)>> =
            Mutex::new(Vec::new());

        unsafe extern "C-unwind" fn hook(
            edata: *mut pg_sys::ErrorData
        ) {
            let text = |p: *const std::ffi::c_char| {
                if p.is_null() {
                    String::new()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(p) }
                        .to_string_lossy()
                        .into_owned()
                }
            };
            let entry = unsafe {
                (
                    (*edata).elevel,
                    text((*edata).message),
                    text((*edata).detail),
                    text((*edata).hint),
                )
            };
            CAPTURED
                .lock()
                .expect("captured lock poisoned")
                .push(entry);
        }

        CAPTURED.lock().expect("captured lock poisoned").clear();
        let previous = unsafe { pg_sys::emit_log_hook };
        unsafe { pg_sys::emit_log_hook = Some(hook) };
        let result = f();
        unsafe { pg_sys::emit_log_hook = previous };
        let reports = CAPTURED
            .lock()
            .expect("captured lock poisoned")
            .iter()
            .filter(|(elevel, ..)| *elevel == pg_sys::NOTICE as i32)
            .map(|(_, message, detail, hint)| NoticeReport {
                message: message.clone(),
                detail: detail.clone(),
                hint: hint.clone(),
            })
            .collect();
        (result, reports)
    }

    fn plain_storage_notices(
        reports: &[NoticeReport]
    ) -> Vec<&NoticeReport> {
        reports
            .iter()
            .filter(|r| r.message.contains("SET STORAGE PLAIN"))
            .collect()
    }

    fn create_local_index_notices(
        table: &str,
        dim: usize,
        storage: Option<&str>,
    ) -> Vec<NoticeReport> {
        install_am_opclasses();
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        if let Some(storage) = storage {
            Spi::run(&format!(
                r#"
                    ALTER TABLE {table}
                        ALTER COLUMN embedding SET STORAGE {storage}
                "#
            ))
            .expect("set storage");
        }
        let (_, reports) = capture_notice_reports(|| {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_cosine_ops) WITH (mode = 'local')"
            ))
            .expect("create local index");
        });
        reports
    }

    #[pg_test]
    fn am_local_build_notices_that_plain_storage_would_keep_the_vector_inline()
     {
        let table = "am_plain_notice";
        let reports = create_local_index_notices(table, 768, None);
        let notices = plain_storage_notices(&reports);
        assert_eq!(notices.len(), 1, "one notice, once per build");
        let notice = notices[0];
        assert!(
            notice.message.contains(&format!(
                "ALTER TABLE public.{table} ALTER COLUMN embedding \
                 SET STORAGE PLAIN"
            )),
            "{}",
            notice.message
        );
        assert!(
            notice.message.contains("EXTERNAL"),
            "{}",
            notice.message
        );
        assert!(
            notice.detail.contains("0.65 ms")
                && notice.detail.contains("r6id.4xlarge"),
            "the measured effect, labelled as measured on the box: \
             {}",
            notice.detail
        );
        assert!(
            notice
                .hint
                .contains(&format!("VACUUM FULL public.{table}")),
            "{}",
            notice.hint
        );
    }

    #[pg_test]
    fn am_local_build_notice_names_extended_storage_too() {
        let reports = create_local_index_notices(
            "am_plain_notice_x",
            1536,
            Some("EXTENDED"),
        );
        let notices = plain_storage_notices(&reports);
        assert_eq!(notices.len(), 1);
        assert!(
            notices[0].message.contains("EXTENDED"),
            "{}",
            notices[0].message
        );
    }

    #[pg_test]
    fn am_local_build_notice_is_silent_when_the_column_is_already_plain_or_main()
     {
        for (table, storage) in [
            ("am_plain_quiet_p", "PLAIN"),
            ("am_plain_quiet_m", "MAIN"),
        ] {
            let reports =
                create_local_index_notices(table, 768, Some(storage));
            assert!(
                plain_storage_notices(&reports).is_empty(),
                "{storage}: {reports:?}",
                reports = reports
                    .iter()
                    .map(|r| &r.message)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[pg_test]
    fn am_local_build_notice_is_silent_when_the_row_is_inline_anyway_or_cannot_be()
     {
        for (table, dim) in [
            ("am_plain_quiet_128", 128),
            ("am_plain_quiet_500", 500),
            ("am_plain_quiet_2000", 2000),
        ] {
            let reports =
                create_local_index_notices(table, dim, None);
            assert!(
                plain_storage_notices(&reports).is_empty(),
                "dim {dim}: {:?}",
                reports
                    .iter()
                    .map(|r| &r.message)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[pg_test]
    fn create_index_native_emits_the_plain_storage_notice_once() {
        install_am_opclasses();
        let table = "am_plain_notice_ci";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (1024))
            "#
        ))
        .expect("create table");
        let (_, reports) = capture_notice_reports(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        cubelet.create_index ('{table}', 'embedding')
                "#
            ))
            .expect("create_index");
        });
        assert_eq!(plain_storage_notices(&reports).len(), 1);
    }

    /// The opclass of `index`'s first column, and the definition of
    /// its second (NULL without one).
    fn create_index_shape(index: &str) -> (String, Option<String>) {
        let (opclass, filter) =
            Spi::get_two::<String, String>(&format!(
                r#"
                    SELECT
                        o.opcname::text,
                        pg_catalog.pg_get_indexdef(i.indexrelid, 2,
                            TRUE)
                    FROM
                        pg_catalog.pg_index i
                        JOIN pg_catalog.pg_opclass o ON o.oid =
                            i.indclass[0]
                    WHERE
                        i.indexrelid = '{index}'::regclass
                "#
            ))
            .expect("index shape query");
        (
            opclass.expect("opclass is not NULL"),
            filter.filter(|f| !f.is_empty()),
        )
    }

    /// `cubelet.create_index(tbl, col)` builds a native cosine index
    /// named `<table>_<col>_cubelet_idx`; `metric` picks the
    /// opclass, `index_name` the name and `filter_column` the
    /// second key.
    #[pg_test]
    fn create_index_builds_a_native_index_with_the_metric_opclass_and_filter_key()
     {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE ci_t (
                    id bigint PRIMARY KEY,
                    embedding vector (4),
                    tenant int4)
            "#,
        )
        .expect("create table");
        bulk_insert_vectors(
            "ci_t",
            &deterministic_clustered_vectors(5, 50, 4, 2),
        );

        Spi::run(
            r#"
                SELECT
                    cubelet.create_index ('ci_t', 'embedding')
            "#,
        )
        .expect("defaults");
        assert_eq!(
            create_index_shape("ci_t_embedding_cubelet_idx"),
            ("vector_cosine_ops".to_string(), None)
        );
        assert_eq!(
            am_format_of("ci_t_embedding_cubelet_idx"),
            (Some(3), true)
        );

        Spi::run(
            r#"
                SELECT
                    cubelet.create_index ('ci_t', 'embedding', 'l2',
                        'ci_l2')
            "#,
        )
        .expect("l2");
        assert_eq!(
            create_index_shape("ci_l2"),
            ("vector_l2_ops".to_string(), None)
        );

        Spi::run(
            r#"
                SELECT
                    cubelet.create_index ('ci_t', 'embedding', metric
                        => 'ip', index_name => 'ci_ip', filter_column
                        => 'tenant')
            "#,
        )
        .expect("ip with a filter column");
        assert_eq!(
            create_index_shape("ci_ip"),
            ("vector_ip_ops".to_string(), Some("tenant".to_string()))
        );
    }

    /// The refusals name what is wrong: an unknown metric, a missing
    /// or non-vector column, and a filter column of a type no
    /// filter opclass takes.
    #[pg_test]
    fn create_index_refuses_a_bad_metric_column_or_filter_column() {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE ci_bad (
                    id bigint PRIMARY KEY,
                    embedding vector (4),
                    note jsonb)
            "#,
        )
        .expect("create table");
        for (sql, sqlstate, message, hint) in [
            (
                "SELECT cubelet.create_index('ci_bad', 'embedding', \
                 'dotproduct')",
                "22023",
                "metric 'dotproduct' is not supported",
                Some("'cosine', 'l2', or 'ip'"),
            ),
            (
                "SELECT cubelet.create_index('ci_bad', 'missing')",
                "42703",
                "column \"missing\" not found",
                Some("lists its columns"),
            ),
            (
                "SELECT cubelet.create_index('ci_bad', 'id')",
                "42804",
                "has type int8, not vector",
                Some("vector(n)"),
            ),
            (
                "SELECT cubelet.create_index('ci_bad', 'embedding', \
                 filter_column => 'note')",
                "42804",
                "has type jsonb",
                Some(
                    "must be smallint, integer, bigint, text, or \
                     varchar",
                ),
            ),
        ] {
            let error = sql_error(sql);
            assert_sql_error(&error, sqlstate, &[message]);
            match hint {
                Some(hint) => assert_sql_hint(&error, hint),
                None => {
                    assert_eq!(error.hint, None, "{sql}: {error:?}")
                }
            }
        }
    }

    /// The `\d` hint quotes a name that needs it, so psql can run it
    /// as written.
    #[pg_test]
    fn create_index_missing_column_hint_quotes_the_table() {
        install_am_opclasses();
        run_sql(
            r#"
                CREATE TABLE "CI Items" (
                    id bigint,
                    embedding vector (4),
                    tenant int4)
            "#,
        );
        for sql in [
            r#"
                SELECT
                    cubelet.create_index ('"CI Items"', 'missing')
            "#,
            r#"
                SELECT
                    cubelet.create_index ('"CI Items"', 'embedding',
                        filter_column => 'missing')
            "#,
        ] {
            let error = sql_error(sql);
            assert_sql_error(
                &error,
                "42703",
                &["\"missing\" not found"],
            );
            assert_sql_hint(
                &error,
                "\\d public.\"CI Items\" lists its columns",
            );
        }
    }

    /// The remote engine is gone: `mode = 'remote'` is not a value of
    /// the reloption any more.
    #[pg_test]
    fn am_mode_remote_reloption_is_refused() {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE am_mode_remote (
                    id bigint PRIMARY KEY,
                    embedding vector (4))
            "#,
        )
        .expect("create table");
        let error = sql_error(
            "CREATE INDEX ON am_mode_remote USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'remote')",
        );
        assert_sql_error(
            &error,
            "22023",
            &["invalid value for enum option \"mode\": remote"],
        );
    }

    #[pg_test]
    fn reindex_after_the_advised_statement_is_silent() {
        let table = "am_plain_notice_reindex";
        let reports = create_local_index_notices(table, 768, None);
        assert_eq!(plain_storage_notices(&reports).len(), 1);
        Spi::run(&format!(
            r#"
                ALTER TABLE public.{table}
                    ALTER COLUMN embedding SET STORAGE PLAIN
            "#
        ))
        .expect("advised statement");
        let (_, reports) = capture_notice_reports(|| {
            Spi::run(&format!("REINDEX INDEX {table}_idx"))
                .expect("reindex");
        });
        assert!(
            plain_storage_notices(&reports).is_empty(),
            "now PLAIN"
        );
    }

    // =========================================================================
    // Iterative scan (`cubelet.iterative_scan`,
    // `cubelet.max_scan_tuples`, `cubelet.last_scan_stats()`):
    // the native AM keeps probing past its first batch while the
    // executor still wants rows (a residual qual, or a LIMIT
    // above the rescore pool).
    // =========================================================================

    /// `cubelet.last_scan_stats()`: `(batches, rescored, capped)` of
    /// this backend's most recent index scan.
    fn last_scan_stats() -> (i32, i64, bool) {
        let (batches, rescored, capped) =
            Spi::get_three::<i32, i64, bool>(
                r#"
                    SELECT
                        batches,
                        rescored,
                        capped
                    FROM
                        cubelet.last_scan_stats ()
                "#,
            )
            .expect("last_scan_stats query");
        (
            batches.expect("batches is never NULL"),
            rescored.expect("rescored is never NULL"),
            capped.expect("capped is never NULL"),
        )
    }

    fn set_iterative_scan(mode: &str) {
        Spi::run(&format!("SET cubelet.iterative_scan = '{mode}'"))
            .expect("set iterative_scan");
    }

    /// Back to the boot value (`auto`).
    fn reset_iterative_scan() {
        Spi::run("RESET cubelet.iterative_scan")
            .expect("reset iterative_scan");
    }

    /// `auto` is the boot value: a native index reads it as an
    /// `off`-sized first batch and a `relaxed_order` continuation
    /// after it.
    #[pg_test]
    fn am_iterative_scan_gucs_default_auto_and_validate() {
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.iterative_scan")
                .expect("SHOW iterative_scan"),
            Some("auto".to_string())
        );
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.max_scan_tuples")
                .expect("SHOW max_scan_tuples"),
            Some("20000".to_string())
        );
        for mode in ["relaxed_order", "strict_order", "off", "auto"] {
            set_iterative_scan(mode);
            assert_eq!(
                Spi::get_one::<String>("SHOW cubelet.iterative_scan")
                    .unwrap(),
                Some(mode.to_string())
            );
        }
        set_iterative_scan("off");
        reset_iterative_scan();
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.iterative_scan")
                .unwrap(),
            Some("auto".to_string()),
            "RESET returns to auto"
        );
        expect_ddl_error(
            "SET cubelet.iterative_scan = 'sideways'",
            "invalid value for parameter \"cubelet.iterative_scan\"",
        );
        expect_ddl_error(
            "SET cubelet.max_scan_tuples = 0",
            "0 is outside the valid range for parameter \
             \"cubelet.max_scan_tuples\"",
        );
        Spi::run("SET cubelet.max_scan_tuples = 1")
            .expect("min is 1");
    }

    /// `last_scan_stats()` counts one batch per native scan (here
    /// `off`), in mode H and mode L alike, and starts over with
    /// every scan.
    #[pg_test]
    fn am_last_scan_stats_reports_one_batch_per_native_scan() {
        install_am_opclasses();
        let table = "am_scan_stats";
        let (n, dim, n_tenants) = (3_000, 16, 100);
        let vectors =
            deterministic_clustered_vectors(23, n, dim, n_tenants);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 23)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");

        let lists = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    count(DISTINCT list_idx)
                FROM
                    cubelet._debug_local_list_pages (
                        '{table}_idx'::regclass)
            "#
        ))
        .expect("list count query")
        .expect("count is never NULL");

        nearest_ids(table, &vectors[5], 10, false);
        assert_eq!(last_scan_mode(), "h");
        let (batches, rescored, capped) = last_scan_stats();
        assert!(batches == 1 && rescored >= 10 && !capped);
        let stats = scan_stats();
        let probed = i64::from(stats.lists_probed);
        assert!(
            stats.deepened == 0 && 0 < probed && probed < lists,
            "{stats:?}"
        );

        // 30 rows carry tenant 7: mode L rescores exactly those.
        filtered_nearest_ids(
            table,
            "tenant = 7",
            &vectors[7],
            10,
            false,
        );
        assert_eq!(last_scan_mode(), "l");
        assert_eq!(last_scan_stats(), (1, 30, false));
        let stats = scan_stats();
        assert!(stats.deepened == 0, "{stats:?}");
        assert_eq!(
            i64::from(stats.lists_probed),
            lists,
            "mode L reads every list"
        );
    }

    /// `(id, distance)` rows of `SELECT .. WHERE where_sql ORDER BY
    /// embedding <-> query LIMIT k`: the pg_cubelet index path
    /// (`exact = false`) or the seqscan ground truth (`exact =
    /// true`). [`filtered_nearest_ids`] with the distances kept,
    /// for the order assertions.
    fn ranked_rows(
        table: &str,
        where_sql: &str,
        query: &[f32],
        k: usize,
        exact: bool,
    ) -> Vec<(i64, f64)> {
        Spi::run(if exact {
            "SET enable_seqscan = on"
        } else {
            "SET enable_seqscan = OFF"
        })
        .expect("set enable_seqscan");
        Spi::run(if exact {
            "SET cubelet.am_enabled = OFF"
        } else {
            "SET cubelet.am_enabled = on"
        })
        .expect("set cubelet.am_enabled");
        let q = vector_literal(query);
        let rows = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id,
                                (embedding <-> '{q}'::vector) AS d
                            FROM
                                {table}
                            WHERE
                                {where_sql}
                            ORDER BY
                                embedding <-> '{q}'::vector
                            LIMIT {k}
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("ranked_rows query")
                .map(|row| {
                    (
                        row.get_by_name::<i64, _>("id")
                            .unwrap()
                            .unwrap(),
                        row.get_by_name::<f64, _>("d")
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("restore cubelet.am_enabled");
        rows
    }

    fn ids_of(rows: &[(i64, f64)]) -> Vec<i64> {
        rows.iter().map(|(id, _)| *id).collect()
    }

    /// Share of `exact` that `got` also contains.
    fn recall_of(
        exact: &[i64],
        got: &[i64],
    ) -> f64 {
        let got: std::collections::HashSet<i64> =
            got.iter().copied().collect();
        exact.iter().filter(|id| got.contains(id)).count() as f64
            / exact.len() as f64
    }

    /// `(id, embedding, tenant)` rows over `vectors` (`tenant = row %
    /// n_tenants`) behind a plain local pg_cubelet index: `tenant =
    /// k` is a residual qual that no index key can carry, so the
    /// executor applies it after the AM hands a row back.
    fn build_residual_table(
        table: &str,
        vectors: &[Vec<f32>],
        n_tenants: usize,
        index_with: &str,
    ) {
        let dim = vectors[0].len();
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, {index_with})"
        ))
        .expect("create local index");
    }

    /// [`assert_filtered_plan_uses_index`]'s residual twin: the
    /// pg_cubelet index serves the plan and the qual stays an
    /// executor `Filter`, never an `Index Cond`.
    fn assert_residual_plan_uses_index(
        table: &str,
        where_sql: &str,
        query: &[f32],
        k: usize,
    ) {
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    {where_sql}
                ORDER BY
                    embedding <-> '{}'::vector
                LIMIT {k}
            "#,
            vector_literal(query)
        ))
        .join("\n");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan must use the pg_cubelet index: {plan}"
        );
        assert!(
            plan.contains("Filter:") && !plan.contains("Index Cond"),
            "the qual must stay a residual Filter: {plan}"
        );
    }

    /// Test 1: a residual qual passing ~0.3% of 8k rows. `off` hands
    /// the executor one batch and under-fills `LIMIT 10`;
    /// `relaxed_order` keeps probing the next lists until the
    /// executor is satisfied. The probe fraction is pinned so a
    /// batch (10 of 100 lists, ~800 rows) fits the rescore pool:
    /// the pool cut is blind to the residual qual, so list
    /// coverage is all that limits recall here.
    #[pg_test]
    fn am_iterative_scan_relaxed_fills_limit_under_a_selective_residual()
     {
        install_am_opclasses();
        let table = "am_iter_residual";
        let (n, dim, n_clusters, n_tenants) = (8_000, 24, 20, 333);
        let vectors =
            deterministic_clustered_vectors(201, n, dim, n_clusters);
        build_residual_table(
            table,
            &vectors,
            n_tenants,
            "seed = 201, n_lists = 100",
        );
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        assert_residual_plan_uses_index(
            table,
            "tenant = 7",
            &vectors[7],
            10,
        );

        let mut total_recall = 0.0;
        let queries = [
            11usize, 1_009, 2_003, 3_001, 4_999, 5_501, 6_607, 7_919,
        ];
        for &row in &queries {
            let where_sql =
                format!("tenant = {}", (row + 100) % n_tenants);
            let query = &vectors[row];
            let exact = filtered_nearest_ids(
                table, &where_sql, query, 10, true,
            );
            assert_eq!(
                exact.len(),
                10,
                "the fixture must have >= 10 matches"
            );

            set_iterative_scan("off");
            let off = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert!(
                off.len() < 10,
                "off must under-fill: {} rows",
                off.len()
            );
            assert_eq!(
                last_scan_stats().0,
                1,
                "off scans exactly one batch"
            );

            set_iterative_scan("relaxed_order");
            let relaxed = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                relaxed.len(),
                10,
                "relaxed_order must fill the LIMIT"
            );
            let (batches, _rescored, capped) = last_scan_stats();
            assert!(
                batches > 1,
                "relaxed_order must continue: {batches} batches"
            );
            assert!(!capped);
            total_recall += recall_of(&exact, &relaxed);
        }
        let mean_recall = total_recall / queries.len() as f64;
        eprintln!(
            "pg_cubelet: iterative relaxed_order mean recall@10 = \
             {mean_recall}"
        );
        assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
    }

    /// Test 2: `strict_order` is ordered but lossy. Uniform random
    /// vectors, so each batch overlaps the previous one in
    /// distance: `relaxed_order` emits out of order,
    /// `strict_order` drops the rows that would break the
    /// order and never returns fewer rows than `off`.
    #[pg_test]
    fn am_iterative_scan_strict_order_is_monotone_but_lossy() {
        install_am_opclasses();
        let table = "am_iter_strict";
        let vectors = uniform_random_vectors(202, 6_000, 16);
        // tenant = 5: ~3% of rows
        build_residual_table(table, &vectors, 33, "seed = 202");
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        let (where_sql, query, k) = ("tenant = 5", &vectors[17], 100);

        set_iterative_scan("off");
        let off = ranked_rows(table, where_sql, query, k, false);
        set_iterative_scan("relaxed_order");
        let relaxed = ranked_rows(table, where_sql, query, k, false);
        set_iterative_scan("strict_order");
        let strict = ranked_rows(table, where_sql, query, k, false);
        assert!(
            last_scan_stats().0 > 1,
            "strict_order must continue too"
        );

        for pair in strict.windows(2) {
            assert!(
                pair[0].1 <= pair[1].1 + 1e-4,
                "strict_order must be monotone: {strict:?}"
            );
        }
        assert!(
            relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
            "the fixture must make relaxed_order emit out of order: \
             {relaxed:?}"
        );
        assert!(
            strict.len() >= off.len(),
            "strict {} rows vs off {}",
            strict.len(),
            off.len()
        );
        let relaxed_ids: std::collections::HashSet<i64> =
            ids_of(&relaxed).into_iter().collect();
        assert!(
            ids_of(&strict).iter().all(|id| relaxed_ids.contains(id)),
            "strict_order only ever drops rows relaxed_order would \
             emit"
        );
        assert!(
            strict.len() < relaxed.len(),
            "strict_order must drop out-of-order rows: strict {} vs \
             relaxed {}",
            strict.len(),
            relaxed.len()
        );
    }

    /// `rescore_multiplier = 1` makes the pool 100 rows; 4000 uniform
    /// rows keep every batch full.
    fn build_pool_100_table(table: &str) -> Vec<Vec<f32>> {
        let vectors = uniform_random_vectors(203, 4_000, 16);
        build_residual_table(
            table,
            &vectors,
            7,
            "seed = 203, rescore_multiplier = 1",
        );
        vectors
    }

    /// Test 3: a `LIMIT` above the rescore pool is filled by
    /// continuation batches; the first batch is exactly what
    /// `off` returns.
    #[pg_test]
    fn am_iterative_scan_fills_a_limit_above_the_rescore_pool() {
        install_am_opclasses();
        let table = "am_iter_pool";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        // Iterative scans default to the 0.9.0 list count and `off`
        // to the new one: pin both to 7 lists so the first
        // batch is `off`'s.
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");

        set_iterative_scan("off");
        let off = ranked_rows(table, "true", query, 150, false);
        assert_eq!(off.len(), 100, "off stops at the rescore pool");

        set_iterative_scan("relaxed_order");
        let relaxed = ranked_rows(table, "true", query, 150, false);
        assert_eq!(
            relaxed.len(),
            150,
            "relaxed_order must fill LIMIT 150"
        );
        assert_eq!(
            ids_of(&relaxed)[..100],
            ids_of(&off)[..],
            "the first batch is exactly what off returns"
        );
        let distinct: std::collections::HashSet<i64> =
            ids_of(&relaxed).into_iter().collect();
        assert_eq!(
            distinct.len(),
            150,
            "lists are disjoint: no row twice"
        );
        assert!(last_scan_stats().0 >= 2);
    }

    /// Test 4: `max_scan_tuples` counts rescored rows and is checked
    /// between batches; hitting it ends the scan quietly (no
    /// error) and says so in `last_scan_stats()`.
    #[pg_test]
    fn am_iterative_scan_max_scan_tuples_ends_the_scan_quietly() {
        install_am_opclasses();
        let table = "am_iter_cap";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];

        // 7 of 64 lists per batch: lists are left over when the cap
        // hits. Batch 2 is cut to the 50 rows the cap leaves,
        // so the total is the cap itself.
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        Spi::run("SET cubelet.max_scan_tuples = 150")
            .expect("set max_scan_tuples");
        for mode in ["relaxed_order", "strict_order"] {
            set_iterative_scan(mode);
            let rows =
                ranked_rows(table, "true", query, 1_000, false);
            assert_eq!(
                last_scan_stats(),
                (2, 150, true),
                "{mode}: ends after batch 2"
            );
            assert!(rows.len() <= 150, "{mode}: {} rows", rows.len());
            if mode == "relaxed_order" {
                assert_eq!(rows.len(), 150);
            }
        }

        // Like pgvector, the cap never cuts the first batch.
        Spi::run("SET cubelet.max_scan_tuples = 1")
            .expect("set max_scan_tuples");
        set_iterative_scan("relaxed_order");
        let rows = ranked_rows(table, "true", query, 1_000, false);
        assert_eq!(rows.len(), 100);
        assert_eq!(last_scan_stats(), (1, 100, true));

        // A cap the LIMIT never reaches is not reported as hit.
        Spi::run("RESET cubelet.max_scan_tuples")
            .expect("reset max_scan_tuples");
        let rows = ranked_rows(table, "true", query, 250, false);
        assert_eq!(rows.len(), 250);
        assert!(!last_scan_stats().2);
    }

    /// Test 5: a rescan (nested loop, parameterised scan key or query
    /// vector) starts fresh. Tenant 0 runs mode H and its first
    /// batch fills the LIMIT, leaving lists unprobed; the next
    /// execution (tenant 7, mode L) must not continue them.
    #[pg_test]
    fn am_iterative_scan_rescan_starts_fresh() {
        install_am_opclasses();
        let table = "am_iter_rescan";
        let vectors =
            deterministic_clustered_vectors(205, 6_000, 24, 20);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (24),
                    tenant int8,
                    grp int8 GENERATED ALWAYS AS (id % 50) STORED)
            "#
        ))
        .expect("create table");
        // tenant 0 = 20% of rows (mode H), tenants 1..=79 ~1% each
        // (mode L).
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            if i.is_multiple_of(5) {
                "0".to_string()
            } else {
                (1 + i % 79).to_string()
            }
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 205)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");
        set_iterative_scan("relaxed_order");

        let query = &vectors[42];
        let q = vector_literal(query);
        let h = filtered_nearest_ids(
            table,
            "tenant = 0",
            query,
            200,
            false,
        );
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(h.len(), 200);
        assert_eq!(
            last_scan_stats().0,
            1,
            "premise: batch 1 fills the LIMIT"
        );
        let l = filtered_nearest_ids(
            table,
            "tenant = 7",
            query,
            200,
            false,
        );
        assert_eq!(last_scan_mode(), "l");
        assert!(
            !l.is_empty() && l.len() < 200,
            "premise: mode L drains"
        );

        let ids_per_row = |sql: &str| -> Vec<(i64, Vec<i64>)> {
            Spi::run("SET enable_seqscan = OFF")
                .expect("set enable_seqscan off");
            let plan = explain_lines(sql).join("\n");
            assert!(
                plan.contains(&format!("{table}_idx")),
                "plan: {plan}"
            );
            let rows = Spi::connect(|client| {
                client
                    .select(sql, None, &[])
                    .expect("nested loop query")
                    .map(|row| {
                        (
                            row.get_by_name::<i64, _>("k")
                                .unwrap()
                                .unwrap(),
                            row.get_by_name::<Vec<i64>, _>("ids")
                                .unwrap()
                                .unwrap(),
                        )
                    })
                    .collect()
            });
            Spi::run("SET enable_seqscan = on")
                .expect("restore enable_seqscan");
            rows
        };

        // Parameterised scan key: H, L, H, L on one scan descriptor.
        let rows = ids_per_row(&format!(
            r#"
                SELECT
                    p.tenant AS k,
                    ARRAY (
                        SELECT
                            t.id
                        FROM
                            {table} t
                        WHERE
                            t.tenant = p.tenant
                        ORDER BY
                            t.embedding <-> '{q}'::vector
                        LIMIT 200) AS ids
                FROM (
                    VALUES (0::int8),
                        (7::int8),
                        (0::int8),
                        (7::int8)) AS p (tenant)
            "#
        ));
        let got: Vec<&Vec<i64>> =
            rows.iter().map(|(_, ids)| ids).collect();
        assert_eq!(
            got,
            vec![&h, &l, &h, &l],
            "every execution must match a fresh scan"
        );

        // Parameterised query vector with a residual qual.
        let rows = ids_per_row(&format!(
            r#"
                SELECT
                    q.id AS k,
                    ARRAY (
                        SELECT
                            t.id
                        FROM
                            {table} t
                        WHERE
                            t.grp = 3
                        ORDER BY
                            t.embedding <-> q.embedding
                        LIMIT 10) AS ids
                FROM
                    {table} q
                WHERE
                    q.id IN (43, 2001, 4003)
                ORDER BY
                    q.id
            "#
        ));
        assert_eq!(rows.len(), 3);
        for (id, ids) in rows {
            let fresh = ranked_rows(
                table,
                "grp = 3",
                &vectors[id as usize - 1],
                10,
                false,
            );
            assert_eq!(ids, ids_of(&fresh), "query row {id}");
        }
    }

    /// Test 6: a text key (hash match + executor recheck) with a
    /// residual qual. A record whose stored hash collides with
    /// the wanted label sits in a continuation batch; the
    /// executor recheck must still drop it, and NULL labels never
    /// match.
    #[pg_test]
    fn am_iterative_scan_text_key_recheck_applies_to_every_batch() {
        install_am_opclasses();
        let table = "am_iter_text";
        let (n, dim) = (6_000, 24);
        let vectors =
            deterministic_clustered_vectors(206, n, dim, 20);
        let label = |i: usize| {
            (!i.is_multiple_of(13)).then(|| format!("lbl-{}", i % 5))
        };
        let grp = |i: usize| (i / 5) % 25;
        // `grp` is generated: an UPDATE before CREATE INDEX (same
        // transaction) would leave the dead row versions
        // indexed and eat rescore-pool slots.
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant text,
                    grp int8 GENERATED ALWAYS AS (((id - 1) / 5) % 25)
                        STORED)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            label(i).map_or("NULL".to_string(), |l| format!("'{l}'"))
        });
        // rescore_multiplier = 10: the premise is two batches, the
        // first half of the lists whole and then the rest; at
        // the default pool of 300 the first half alone takes two.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 206, \
             rescore_multiplier = 10)"
        ))
        .expect("create text-filtered local index");
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force h");

        let where_sql = "tenant = 'lbl-1' AND grp = 7";
        let query = &vectors[1];
        assert_filtered_plan_uses_index(table, where_sql, query, 100);
        let expected: std::collections::BTreeSet<i64> = (0..n)
            .filter(|&i| {
                label(i).as_deref() == Some("lbl-1") && grp(i) == 7
            })
            .map(|i| i as i64 + 1)
            .collect();

        // The row the index will claim is a 'lbl-1': it satisfies the
        // residual but its heap label is 'lbl-2', and it is
        // the farthest such row, so it lives in the lists
        // probed last.
        let sq_dist = |a: &[f32]| {
            a.iter()
                .zip(query)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
        };
        let victim = (0..n)
            .filter(|&i| {
                label(i).as_deref() == Some("lbl-2") && grp(i) == 7
            })
            .max_by(|&a, &b| {
                sq_dist(&vectors[a]).total_cmp(&sq_dist(&vectors[b]))
            })
            .expect("fixture has lbl-2 rows with grp 7");
        let (block, offset) = ctid_map(table)
            [&(victim + 1).to_string()]
            .split_once(':')
            .map(|(b, o)| {
                (b.parse::<u32>().unwrap(), o.parse::<u16>().unwrap())
            })
            .expect("block:offset");
        let tid = crate::local::scan::tid_of((block, offset));
        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            let hash = crate::local::pages::fnv1a64(b"lbl-1");
            assert!(
                crate::local::vacuum::test_overwrite_filter_value(
                    index, &meta, tid, hash
                )
            );
            pg_sys::RelationClose(index);
        }

        let analyze = format!(
            "(ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) SELECT \
             id FROM {table} WHERE {where_sql} ORDER BY embedding \
             <-> '{}'::vector LIMIT 100",
            vector_literal(query)
        );
        let analyzed = || {
            Spi::run("SET enable_seqscan = OFF")
                .expect("set enable_seqscan off");
            let plan = explain_lines(&analyze).join("\n");
            Spi::run("SET enable_seqscan = on")
                .expect("restore enable_seqscan");
            plan
        };

        set_iterative_scan("off");
        let plan = analyzed();
        let off =
            ids_of(&ranked_rows(table, where_sql, query, 100, false));
        assert_eq!(last_scan_mode(), "h");
        assert!(
            off.len() < expected.len(),
            "off probes half the lists only"
        );
        assert!(
            !plan.contains("Rows Removed by Index Recheck"),
            "premise: the colliding record is not in the first \
             batch: {plan}"
        );

        set_iterative_scan("relaxed_order");
        let relaxed =
            ids_of(&ranked_rows(table, where_sql, query, 100, false));
        assert_eq!(last_scan_stats().0, 2);
        assert_eq!(
            relaxed
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<i64>>(),
            expected,
            "all and only the matching rows: no collision victim, \
             no NULL label"
        );
        let plan = analyzed();
        assert!(
            plan.contains("Rows Removed by Index Recheck: 1"),
            "the continuation batch must be rechecked by the \
             executor: {plan}"
        );
    }

    /// Test 7: mode L and the flat path are complete by construction;
    /// both GUCs leave them untouched.
    #[pg_test]
    fn am_iterative_scan_mode_l_and_flat_ignore_the_gucs() {
        install_am_opclasses();

        // Mode L: 100 tenants = 1% each, tenant == generator cluster.
        let table = "am_iter_mode_l";
        let (n, dim, n_tenants) = (6_000, 24, 100);
        let vectors =
            deterministic_clustered_vectors(21, n, dim, n_tenants);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int4)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 21)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("1-2% keys: mode L");
        for tenant in [0usize, 42, 99] {
            let where_sql = format!("tenant = {tenant}");
            let query = &vectors[tenant + n_tenants];
            let mut runs = Vec::new();
            for mode in
                ["off", "auto", "relaxed_order", "strict_order"]
            {
                set_iterative_scan(mode);
                // LIMIT above the 60 matches: the executor asks for
                // more after mode L has drained.
                let rows =
                    ranked_rows(table, &where_sql, query, 200, false);
                assert_eq!(last_scan_mode(), "l");
                assert_eq!(
                    last_scan_stats(),
                    (1, rows.len() as i64, false),
                    "{mode}"
                );
                runs.push(rows);
            }
            assert_eq!(runs[0].len(), 60);
            assert!(
                runs.iter().all(|r| *r == runs[0]),
                "tenant {tenant}: {runs:?}"
            );
        }

        // Flat: 300 rows sit below small_n_threshold, so every row is
        // scored.
        let table = "am_iter_flat";
        let vectors = deterministic_clustered_vectors(22, 300, 16, 6);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (16),
                    tenant int8)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 10).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create flat local index");
        let exact =
            ranked_rows(table, "tenant = 3", &vectors[3], 100, true);
        assert_eq!(exact.len(), 30);
        for mode in ["off", "auto", "relaxed_order", "strict_order"] {
            set_iterative_scan(mode);
            let rows = ranked_rows(
                table,
                "tenant = 3",
                &vectors[3],
                100,
                false,
            );
            assert_eq!(last_scan_mode(), "flat");
            assert_eq!(rows, exact, "{mode}");
            let (batches, _, capped) = last_scan_stats();
            assert!(batches == 1 && !capped, "{mode}");
        }
    }

    /// Test 8: the first batch is exactly what `off` returns, so a
    /// plain `ORDER BY .. LIMIT` is unchanged (see also
    /// `am_local_scan_results_are_sorted_by_true_distance`, which
    /// runs under the default `auto`, whose first batch is
    /// `off`'s whatever the lists).
    #[pg_test]
    fn am_iterative_scan_first_batch_is_identical_to_off() {
        install_am_opclasses();
        let table = "am_iter_first_batch";
        let vectors =
            deterministic_clustered_vectors(7, 5_000, 32, 15);
        // Iterative scans default to the 0.9.0 list count and `off`
        // to the new one, and the default pool is 300 rows:
        // the first batch is `off`'s when both probe the same lists
        // and `LIMIT 1000` fits the pool, so pin all three.
        build_residual_table(
            table,
            &vectors,
            10,
            "seed = 7, rescore_multiplier = 10",
        );
        Spi::run("SET cubelet.scan_fraction = 0.5")
            .expect("same lists on every path");
        let query = &vectors[123];
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{}'::vector
                LIMIT 50
            "#,
            vector_literal(query)
        ))
        .join("\n");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );

        // `off` rescores the whole pool whatever `scan_prune` says
        // (it stops `auto`'s first batch only), so a LIMIT of
        // the whole pool is met by the first batch.
        for (prune, limit) in
            [("off", 50), ("off", 1_000), ("on", 50), ("on", 1_000)]
        {
            Spi::run(&format!("SET cubelet.scan_prune = {prune}"))
                .expect("scan_prune");
            set_iterative_scan("off");
            let off = ranked_rows(table, "true", query, limit, false);
            assert_eq!(off.len(), limit);
            for mode in ["relaxed_order", "strict_order"] {
                set_iterative_scan(mode);
                let rows =
                    ranked_rows(table, "true", query, limit, false);
                assert_eq!(
                    rows, off,
                    "{mode}, LIMIT {limit}, scan_prune {prune}"
                );
                assert_eq!(
                    last_scan_stats().0,
                    1,
                    "{mode}: the LIMIT is met by batch 1"
                );
            }
        }
    }

    // =========================================================================
    // `cubelet.iterative_scan = auto` (the default): a native index's
    // first batch is exactly what `off` returns, and a `LIMIT`
    // the first batch cannot fill is served by a `relaxed_order`
    // continuation that leaves the rows already handed out aside.
    // =========================================================================

    /// `vectors` behind a native index at its calibrated defaults
    /// (`index_with`: more reloptions).
    fn auto_table(
        table: &str,
        vectors: &[Vec<f32>],
        index_with: &str,
    ) {
        let dim = vectors[0].len();
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        insert_in_chunks(table, "id, embedding", vectors, |_| {
            String::new()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             {index_with})"
        ))
        .expect("create local index");
    }

    /// At the defaults a `LIMIT` above the rescore pool is filled
    /// with the nearest rows: the pool is the calibrated 100-row
    /// minimum and `off` cuts `LIMIT 200` and `LIMIT 1000` there.
    #[pg_test]
    fn am_iterative_scan_auto_fills_limit_200_and_1000_on_a_20k_index()
     {
        install_am_opclasses();
        let table = "am_auto_fill";
        // 6-d uniform rows: the estimate ranks them well at depth
        // (recall@200 reads 0.93). The pool is pinned to the
        // calibrated minimum so it stays below both LIMITs on any
        // CPU.
        let all = uniform_random_vectors(312, 20_030, 6);
        let (rows, queries) = all.split_at(20_000);
        auto_table(table, rows, "seed = 312, rescore_multiplier = 1");
        let meta = index_meta(&format!("{table}_idx"));
        let pool = meta.default_pool() as usize;
        assert_eq!(
            pool, 100,
            "premise: the pool is below both LIMITs"
        );

        for k in [200usize, 1_000] {
            let (mut recall, mut off_recall, mut off_rows) =
                (0.0, 0.0, 0usize);
            for query in queries {
                let exact = nearest_ids(table, query, k, true);

                reset_iterative_scan();
                let got = nearest_ids(table, query, k, false);
                assert_eq!(
                    got.len(),
                    k,
                    "LIMIT {k} is filled at the defaults"
                );
                let distinct: std::collections::HashSet<i64> =
                    got.iter().copied().collect();
                assert_eq!(distinct.len(), k, "no row twice");
                let stats = scan_stats();
                assert!(
                    stats.batches >= 2 && !stats.capped,
                    "{stats:?}"
                );
                assert!(
                    stats.lists_probed as u32 > meta.default_nprobe(),
                    "the continuation reads more lists than the \
                     first batch: {stats:?}"
                );
                recall += recall_of(&exact, &got);

                set_iterative_scan("off");
                let short = nearest_ids(table, query, k, false);
                assert!(
                    short.len() <= pool,
                    "off returns the rescored pool at most: {} rows",
                    short.len()
                );
                off_rows += short.len();
                off_recall += recall_of(&exact, &short);
            }
            let c = queries.len() as f64;
            stat_line(&format!(
                "auto fill (20,000 x 6d, pool {pool}): LIMIT {k}: \
                 {k} rows at the defaults, recall@{k} {:.3}; off \
                 {:.0} rows, recall {:.3}",
                recall / c,
                off_rows as f64 / c,
                off_recall / c
            ));
            assert!(
                recall / c >= 0.9,
                "recall@{k} at the defaults: {}",
                recall / c
            );
        }
    }

    /// A query the first batch satisfies is what it was: the
    /// default's first batch is `off`'s, so ids, distances and
    /// the scan counters equal `off`'s (the pool is pinned to the
    /// 100-row floor, where the early stop saves nothing, so
    /// `rescored` agrees too), and it reads the calibrated lists,
    /// not the 0.9.0 count an explicit `relaxed_order` starts with
    /// (which costs a `LIMIT 10` about three times the time on
    /// this set).
    #[pg_test]
    fn am_iterative_scan_auto_limit_10_is_what_off_returns() {
        install_am_opclasses();
        let table = "am_auto_first";
        let (n, n_queries, components, dim) = (20_000, 20, 100, 128);
        let all = gaussian_mixture(
            13,
            n + n_queries,
            dim,
            components,
            SEPARATION_128D,
        );
        let (rows, queries) = all.split_at(n);
        auto_table(table, rows, "seed = 13, rescore_multiplier = 1");
        let meta = index_meta(&format!("{table}_idx"));
        assert_eq!(
            meta.default_pool(),
            100,
            "premise: the 100-row floor, where the early stop saves \
             nothing"
        );
        let calibrated = meta.default_nprobe() as i32;

        let run = |k: usize, query: &[f32]| {
            let found = ranked_rows(table, "true", query, k, false);
            (found, scan_stats(), scan_detail())
        };
        for query in queries {
            for k in [1usize, 10, 50, 100] {
                set_iterative_scan("off");
                let off = run(k, query);
                reset_iterative_scan();
                let auto = run(k, query);
                assert_eq!(
                    auto, off,
                    "LIMIT {k}: ids, order and counters are off's"
                );
                assert_eq!(auto.1.batches, 1, "LIMIT {k}: one batch");
                assert_eq!(
                    auto.1.lists_probed, calibrated,
                    "LIMIT {k}: the calibrated lists"
                );
            }
        }

        // With the whole pool rescored (`scan_prune = off`, a pool of
        // 300) the first batch is the pool: a `LIMIT` up to
        // it is one batch as well, and the ids are `off`'s.
        Spi::run("SET cubelet.scan_prune = OFF")
            .expect("rescore the whole pool");
        Spi::run("SET cubelet.rescore_multiplier = 3")
            .expect("a pool of 300");
        for query in queries.iter().take(5) {
            for k in [150usize, 300] {
                set_iterative_scan("off");
                let off = run(k, query);
                assert_eq!(
                    off.0.len(),
                    k,
                    "premise: off rescores the whole pool"
                );
                reset_iterative_scan();
                let auto = run(k, query);
                assert_eq!(auto, off, "LIMIT {k} of a pool of 300");
                assert_eq!(auto.1.batches, 1);
            }
        }
    }

    /// 1 % of the rows behind a key pushed into the index: `LIMIT 10`
    /// returns `off`'s rows and `LIMIT 100` is filled, at the
    /// defaults and when the first batch is too small for it (ten
    /// percent of the lists, a pool of 100), where `off` returns
    /// less.
    #[pg_test]
    fn am_iterative_scan_auto_fills_limit_100_behind_a_one_percent_key()
     {
        let case = rq_case("unnormalised_128_l2");
        let data = tk::mixture(&case.spec, 20_000, 40, 0x17E8);
        let tenant = |id: i64| -> i64 {
            if id % 100 == 0 {
                7
            } else {
                id % 6
            }
        };
        let table = "rq_auto_key";
        rq_table(table, 128, ", tenant int4");
        rq_load(table, 1, &data.vectors, Some(&tenant));
        let index = rq_index(table, RQ_L2, ", tenant", "seed = 47");
        rq_assert_format_3(&index);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("1 % is mode L by default");
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries[0],
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        let limit_100 = |query: &String| {
            let ids = rq_ids(&rq_query_sql(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                query,
                100,
            ));
            assert!(
                ids.iter().all(|id| id % 100 == 0),
                "only rows of the key come back"
            );
            (ids.len(), last_scan_stats())
        };

        // The shipped defaults: lists, pool and mode as a user has
        // them.
        for query in &queries {
            let (rows, (_, _, capped)) = limit_100(query);
            assert!(
                rows == 100 && !capped,
                "defaults: {rows} rows, capped {capped}"
            );
        }
        assert_eq!(last_scan_mode(), "h");

        // A `LIMIT 10` the first batch satisfies is `off`'s top rows
        // from the same lists, scan phase included; the early
        // stop only rescores fewer of the pool (`off` rescores all of
        // it).
        let limit_10 = |query: &String| {
            let ids = rq_ids(&rq_query_sql(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                query,
                10,
            ));
            (ids, scan_stats(), scan_detail())
        };
        for query in queries.iter().take(10) {
            set_iterative_scan("off");
            let off = limit_10(query);
            reset_iterative_scan();
            let auto = limit_10(query);
            assert_eq!(
                (&auto.0, &auto.2),
                (&off.0, &off.2),
                "ids, order, scan phase"
            );
            assert_eq!(
                (auto.1.batches, auto.1.lists_probed),
                (1, off.1.lists_probed)
            );
            assert!(
                auto.1.rescored <= off.1.rescored,
                "{:?} against {:?}",
                auto.1,
                off.1
            );
        }

        // A first batch that cannot fill it.
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("a small first batch");
        rq_set_pool(1);
        set_iterative_scan("off");
        for query in queries.iter().take(20) {
            let (rows, (batches, _, _)) = limit_100(query);
            assert!(
                rows < 100 && batches == 1,
                "off under-fills: {rows} rows"
            );
        }
        reset_iterative_scan();
        for query in queries.iter().take(20) {
            let (rows, (batches, rescored, capped)) =
                limit_100(query);
            assert!(
                rows == 100
                    && batches > 1
                    && rescored >= 100
                    && !capped,
                "the default probes further: {rows} rows, {batches} \
                 batches, {rescored} rescored"
            );
        }
    }

    /// A `LIMIT` the first batch cannot fill gets the rest in a
    /// continuation that never repeats a row of the first batch,
    /// serves what `off` returned first, and counts every rescored
    /// row against `cubelet.max_scan_tuples` (the first batch is
    /// never cut, a later slice is).
    #[pg_test]
    fn am_iterative_scan_auto_continues_without_repeating_the_first_batch()
     {
        install_am_opclasses();
        let table = "am_auto_cont";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];

        set_iterative_scan("off");
        let off = ranked_rows(table, "true", query, 150, false);
        assert_eq!(off.len(), 100, "off stops at the rescore pool");

        reset_iterative_scan();
        let auto = ranked_rows(table, "true", query, 150, false);
        assert_eq!(auto.len(), 150, "the default fills LIMIT 150");
        assert_eq!(
            ids_of(&auto)[..100],
            ids_of(&off)[..],
            "the first batch is exactly what off returns"
        );
        let distinct: std::collections::HashSet<i64> =
            ids_of(&auto).into_iter().collect();
        assert_eq!(
            distinct.len(),
            150,
            "the continuation leaves the first batch out"
        );
        assert!(last_scan_stats().0 >= 2);

        let hundred = ranked_rows(table, "true", query, 100, false);
        assert_eq!(
            ids_of(&hundred),
            ids_of(&off),
            "LIMIT 100 is the first batch"
        );
        assert_eq!(
            last_scan_stats().0,
            1,
            "and needs no continuation"
        );

        Spi::run("SET cubelet.max_scan_tuples = 120").expect("cap");
        let cut = ranked_rows(table, "true", query, 300, false);
        assert_eq!(
            cut.len(),
            120,
            "the first batch of 100 plus the 20 the cap leaves"
        );
        assert!(
            last_scan_stats().2,
            "capped: the cap ended it, not the lists"
        );

        Spi::run("SET cubelet.max_scan_tuples = 50")
            .expect("cap below the first batch");
        let first = ranked_rows(table, "true", query, 300, false);
        assert_eq!(
            ids_of(&first),
            ids_of(&off),
            "the first batch is never cut"
        );
        assert!(last_scan_stats().2);
    }

    /// The continuation leaves out every candidate the first batch
    /// fetched, found or not: a row whose heap tuple is dead
    /// (deleted, index entry not yet vacuumed) is not fetched again,
    /// and does not count twice against
    /// `cubelet.max_scan_tuples`.
    #[pg_test]
    fn am_iterative_scan_auto_does_not_fetch_a_dead_candidate_of_the_first_batch_again()
     {
        install_am_opclasses();
        let table = "am_auto_dead";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];

        set_iterative_scan("off");
        let first =
            ids_of(&ranked_rows(table, "true", query, 100, false));
        assert_eq!(
            first.len(),
            100,
            "premise: the first batch holds the pool"
        );
        let dead = &first[..60];
        let list: Vec<String> =
            dead.iter().map(i64::to_string).collect();
        Spi::run(&format!(
            r#"
                DELETE FROM {table}
                WHERE id = ANY (ARRAY[{}])
            "#,
            list.join(",")
        ))
        .expect("delete 60 rows of the first batch");
        let live =
            ids_of(&ranked_rows(table, "true", query, 100, false));
        assert_eq!(
            live,
            first[60..],
            "off: the 40 live rows of the same 100 candidates"
        );
        assert_eq!(
            last_scan_stats().1,
            100,
            "all 100 candidates were fetched"
        );

        reset_iterative_scan();
        let auto =
            ids_of(&ranked_rows(table, "true", query, 140, false));
        assert_eq!(
            auto.len(),
            140,
            "the first batch's 40 and 100 more"
        );
        assert_eq!(
            auto[..40],
            first[60..],
            "the first batch is off's"
        );
        let distinct: std::collections::HashSet<i64> =
            auto.iter().copied().collect();
        assert_eq!(distinct.len(), 140, "no row twice");
        assert!(
            auto.iter().all(|id| !dead.contains(id)),
            "no deleted row"
        );
        let stats = scan_stats();
        assert_eq!(
            (stats.batches, stats.rescored),
            (2, 200),
            "the 60 dead candidates are fetched once, in the first \
             batch: {stats:?}"
        );
    }

    /// A first batch that admits nothing (the pushed key has no rows
    /// in the nearest lists) does not exempt the next slice from
    /// `cubelet.max_scan_tuples`: the first slice that finds rows is
    /// cut to the cap, under `auto` and the explicit iterative
    /// modes.
    #[pg_test]
    fn am_iterative_scan_cap_holds_after_an_empty_first_batch() {
        let table = "am_iter_empty_first";
        let near = uniform_random_vectors(77, 2_000, 16);
        let far = uniform_random_vectors(78, 2_000, 16)
            .into_iter()
            .map(|v| v.into_iter().map(|x| x + 1_000.0).collect());
        let vectors: Vec<Vec<f32>> =
            near.into_iter().chain(far).collect();
        let tenant = |id: i64| -> i64 {
            if id > 2_000 && id % 4 == 0 {
                7
            } else {
                id % 6
            }
        };
        rq_table(table, 16, ", tenant int4");
        rq_load(table, 1, &vectors, Some(&tenant));
        let index = rq_index(
            table,
            RQ_L2,
            ", tenant",
            "seed = 77, n_lists = 20, small_n_threshold = 10",
        );
        rq_assert_format_3(&index);
        let query = rq_literal(&vectors[3]);
        let sql = rq_query_sql(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &query,
            100,
        );

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("mode H");
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("two lists a step");
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &query,
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        set_iterative_scan("off");
        assert!(
            rq_ids(&sql).is_empty(),
            "premise: the nearest lists hold no row of the key"
        );

        Spi::run("SET cubelet.max_scan_tuples = 50")
            .expect("cap below the pool");
        for mode in ["auto", "relaxed_order"] {
            set_iterative_scan(mode);
            let ids = rq_ids(&sql);
            let (_, rescored, capped) = last_scan_stats();
            assert!(
                rescored <= 50 && capped && ids.len() <= 50,
                "{mode}: {} rows, {rescored} rescored, capped \
                 {capped}",
                ids.len()
            );
            assert!(
                !ids.is_empty(),
                "{mode}: the far lists are reached"
            );
        }
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
    }

    /// A residual `WHERE` the index cannot push (1 in 333 rows) fills
    /// a `LIMIT 10` at the defaults: the first batch holds a few
    /// matches (`off` stops there), the continuation finds the rest.
    #[pg_test]
    fn am_iterative_scan_auto_fills_a_selective_residual_where() {
        install_am_opclasses();
        let table = "am_auto_residual";
        let (n, dim, n_clusters, n_tenants) = (8_000, 24, 20, 333);
        let vectors =
            deterministic_clustered_vectors(201, n, dim, n_clusters);
        build_residual_table(
            table,
            &vectors,
            n_tenants,
            "seed = 201, n_lists = 100",
        );
        assert_residual_plan_uses_index(
            table,
            "tenant = 7",
            &vectors[7],
            10,
        );

        let (mut recall, mut under_filled) = (0.0, 0);
        let queries = [
            11usize, 1_009, 2_003, 3_001, 4_999, 5_501, 6_607, 7_919,
        ];
        for &row in &queries {
            let where_sql =
                format!("tenant = {}", (row + 100) % n_tenants);
            let query = &vectors[row];
            let exact = filtered_nearest_ids(
                table, &where_sql, query, 10, true,
            );
            assert_eq!(
                exact.len(),
                10,
                "the fixture has at least 10 matches"
            );

            set_iterative_scan("off");
            under_filled += usize::from(
                filtered_nearest_ids(
                    table, &where_sql, query, 10, false,
                )
                .len()
                    < 10,
            );

            reset_iterative_scan();
            let got = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                got.len(),
                10,
                "the default fills the LIMIT (query row {row})"
            );
            assert!(last_scan_stats().0 > 1 && !last_scan_stats().2);
            recall += recall_of(&exact, &got);
        }
        assert!(under_filled > 0, "premise: off under-fills here");
        let mean = recall / queries.len() as f64;
        stat_line(&format!(
            "auto residual (8,000 x 24d, 1 in 333): off \
             under-filled {under_filled} of {} queries, default \
             recall@10 {mean:.3}",
            queries.len()
        ));
        assert!(mean >= 0.9, "mean recall@10 = {mean}");
    }

    /// `auto` behind a residual `WHERE` (1 in 333 rows) with
    /// `cubelet.max_scan_tuples` below the pool: the first batch
    /// is never cut and nothing is rescored after it (`capped`); a
    /// cap just above it cuts the continuation's first slice to
    /// what is left. No error either way, and every row returned
    /// still passes the `WHERE`.
    #[pg_test]
    fn am_iterative_scan_auto_behind_a_residual_where_ends_quietly_at_a_cap_below_the_pool()
     {
        install_am_opclasses();
        let table = "am_auto_resid_cap";
        let (n, dim, n_clusters, n_tenants) = (8_000, 24, 20, 333);
        let vectors =
            deterministic_clustered_vectors(201, n, dim, n_clusters);
        build_residual_table(
            table,
            &vectors,
            n_tenants,
            "seed = 201, n_lists = 100",
        );
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("a batch of 10 lists");
        Spi::run("SET cubelet.rescore_multiplier = 3")
            .expect("a pool of 300");
        Spi::run("SET cubelet.scan_prune = OFF")
            .expect("the first batch rescores the pool");
        assert_residual_plan_uses_index(
            table,
            "tenant = 7",
            &vectors[7],
            10,
        );

        let pool = 300;
        let mut under_filled = 0;
        for &row in &[
            11usize, 1_009, 2_003, 3_001, 4_999, 5_501, 6_607, 7_919,
        ] {
            let tenant = (row + 100) % n_tenants;
            let where_sql = format!("tenant = {tenant}");
            let query = &vectors[row];
            let passes =
                |id: &i64| (*id as usize - 1) % n_tenants == tenant;

            // The default cap: the continuation fills the LIMIT.
            let rows = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(rows.len(), 10, "query row {row}");
            let (batches, rescored, capped) = last_scan_stats();
            assert!(
                batches > 1 && rescored > pool && !capped,
                "row {row}"
            );

            // Below the pool: the first batch, whole, and then the
            // cap.
            Spi::run("SET cubelet.max_scan_tuples = 50")
                .expect("a cap below the pool");
            let rows = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            assert_eq!(
                last_scan_stats(),
                (1, pool, true),
                "row {row}"
            );
            assert!(
                rows.len() <= 10 && rows.iter().all(passes),
                "row {row}: {rows:?}"
            );
            under_filled += usize::from(rows.len() < 10);

            // Just above it: the continuation's first slice is cut to
            // the 50 the cap leaves.
            Spi::run("SET cubelet.max_scan_tuples = 350")
                .expect("a cap above the pool");
            let rows = filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            );
            let (batches, rescored, capped) = last_scan_stats();
            assert!(
                batches > 1 && rescored == 350 && capped,
                "row {row}"
            );
            assert!(rows.iter().all(passes), "row {row}: {rows:?}");
            Spi::run("RESET cubelet.max_scan_tuples")
                .expect("default cap");
        }
        assert!(
            under_filled > 0,
            "premise: a cap below the pool leaves the LIMIT short"
        );
    }

    /// A rescan starts fresh whether or not the scan before it needed
    /// its continuation: an inner scan that stopped inside its
    /// first batch leaves nothing for the next outer row, and one
    /// that went on does not hand its rows to the next.
    #[pg_test]
    fn am_iterative_scan_auto_rescans_start_fresh() {
        install_am_opclasses();
        let table = "am_auto_rescan";
        let vectors = build_pool_100_table(table);
        for limit in [10usize, 150] {
            Spi::run("SET enable_seqscan = OFF")
                .expect("set enable_seqscan off");
            let sql = format!(
                r#"
                    SELECT
                        q.id AS k,
                        ARRAY (
                            SELECT
                                t.id
                            FROM
                                {table} t
                            ORDER BY
                                t.embedding <-> q.embedding
                            LIMIT {limit}) AS ids
                    FROM
                        {table} q
                    WHERE
                        q.id IN (4, 1001, 2002, 3003)
                    ORDER BY
                        q.id
                "#
            );
            let plan = explain_lines(&sql).join("\n");
            assert!(
                plan.contains(&format!("{table}_idx")),
                "plan: {plan}"
            );
            let rows: Vec<(i64, Vec<i64>)> = Spi::connect(|client| {
                client
                    .select(&sql, None, &[])
                    .expect("nested loop query")
                    .map(|row| {
                        (
                            row.get_by_name::<i64, _>("k")
                                .unwrap()
                                .unwrap(),
                            row.get_by_name::<Vec<i64>, _>("ids")
                                .unwrap()
                                .unwrap(),
                        )
                    })
                    .collect()
            });
            Spi::run("SET enable_seqscan = on")
                .expect("restore enable_seqscan");
            assert_eq!(rows.len(), 4);
            for (id, ids) in rows {
                let fresh = ranked_rows(
                    table,
                    "true",
                    &vectors[id as usize - 1],
                    limit,
                    false,
                );
                assert_eq!(
                    ids.len(),
                    limit,
                    "LIMIT {limit}, outer row {id}"
                );
                assert_eq!(
                    ids,
                    ids_of(&fresh),
                    "LIMIT {limit}, outer row {id}"
                );
            }
        }
    }

    #[derive(Debug, PartialEq)]
    struct ScanStats {
        batches: i32,
        rescored: i64,
        capped: bool,
        deepened: i32,
        lists_probed: i32,
    }

    fn scan_stats() -> ScanStats {
        Spi::connect(|client| {
            let row = client
                .select(
                    r#"
                        SELECT
                            batches,
                            rescored,
                            capped,
                            deepened,
                            lists_probed
                        FROM
                            cubelet.last_scan_stats ()
                    "#,
                    None,
                    &[],
                )
                .expect("last_scan_stats query")
                .first();
            ScanStats {
                batches: row.get::<i32>(1).unwrap().unwrap(),
                rescored: row.get::<i64>(2).unwrap().unwrap(),
                capped: row.get::<bool>(3).unwrap().unwrap(),
                deepened: row.get::<i32>(4).unwrap().unwrap(),
                lists_probed: row.get::<i32>(5).unwrap().unwrap(),
            }
        })
    }

    fn relaxed_residual_rows_and_recall(
        table: &str,
        vectors: &[Vec<f32>],
        n_tenants: usize,
    ) -> (f64, f64) {
        set_iterative_scan("relaxed_order");
        let queries: Vec<usize> =
            (0..20).map(|q| q * 397 + 11).collect();
        let (mut rows, mut recall) = (0.0, 0.0);
        for &row in &queries {
            let where_sql =
                format!("tenant = {}", (row + 100) % n_tenants);
            let exact = filtered_nearest_ids(
                table,
                &where_sql,
                &vectors[row],
                10,
                true,
            );
            let got = filtered_nearest_ids(
                table,
                &where_sql,
                &vectors[row],
                10,
                false,
            );
            rows += got.len() as f64;
            recall += recall_of(&exact, &got);
        }
        (rows / queries.len() as f64, recall / queries.len() as f64)
    }

    /// Defaults probe 40 of 100 lists (~3200 candidates) but rescore
    /// a pool of 1000; the residual only runs after that cut.
    #[pg_test]
    fn am_iterative_scan_deepens_to_fill_the_limit_at_default_settings()
     {
        install_am_opclasses();
        let table = "am_iter_deep_clustered";
        let vectors =
            deterministic_clustered_vectors(201, 8_000, 24, 20);
        build_residual_table(
            table,
            &vectors,
            333,
            "seed = 201, n_lists = 100",
        );

        let (rows, recall) =
            relaxed_residual_rows_and_recall(table, &vectors, 333);
        eprintln!(
            "pg_cubelet: deepen, clustered, defaults: rows {rows}, \
             recall@10 {recall}"
        );
        assert_eq!(
            rows, 10.0,
            "relaxed_order must fill every LIMIT 10"
        );
        assert!(recall >= 0.9, "mean recall@10 = {recall}");
        assert!(scan_stats().deepened >= 1, "{:?}", scan_stats());
    }

    /// The 24 matching rows lie anywhere, so at defaults (40 of 100
    /// lists) recall is bounded by list coverage; with every list
    /// probed only the sketch ranking is left.
    #[pg_test]
    fn am_iterative_scan_deepens_on_uniform_data_too() {
        install_am_opclasses();
        let table = "am_iter_deep_uniform";
        let vectors = uniform_random_vectors(301, 8_000, 24);
        build_residual_table(
            table,
            &vectors,
            333,
            "seed = 201, n_lists = 100",
        );

        let (rows, recall) =
            relaxed_residual_rows_and_recall(table, &vectors, 333);
        eprintln!(
            "pg_cubelet: deepen, uniform, defaults: rows {rows}, \
             recall@10 {recall}"
        );
        assert_eq!(
            rows, 10.0,
            "relaxed_order must fill every LIMIT 10"
        );
        assert!(scan_stats().deepened >= 1, "{:?}", scan_stats());

        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("set scan_fraction");
        // A 24-d column's code is padded to 256 bits, and with every
        // list probed only the ranking by estimate is left:
        // recall@10 here is 0.925 at a pool of 300 (0.870 on the
        // 64-bit code it had before the minimum width).
        Spi::run("SET cubelet.rescore_multiplier = 3")
            .expect("set rescore_multiplier");
        let (rows, recall) =
            relaxed_residual_rows_and_recall(table, &vectors, 333);
        eprintln!(
            "pg_cubelet: deepen, uniform, all lists: rows {rows}, \
             recall@10 {recall}"
        );
        assert_eq!(
            rows, 10.0,
            "relaxed_order must fill every LIMIT 10"
        );
        assert!(recall >= 0.9, "mean recall@10 = {recall}");
    }

    /// Sets `scan_fraction` 0.1, so `build_pool_100_table` probes 7
    /// of 64 lists, and lists that first set by exact distance:
    /// an `off` scan with a pool big enough for all of them.
    fn first_probed_set(
        table: &str,
        query: &[f32],
    ) -> Vec<(i64, f64)> {
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        Spi::run("SET cubelet.rescore_multiplier = 1000")
            .expect("set rescore_multiplier");
        set_iterative_scan("off");
        let set = ranked_rows(table, "true", query, 4_000, false);
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset rescore_multiplier");
        set
    }

    fn id_set(
        rows: &[(i64, f64)]
    ) -> std::collections::BTreeSet<i64> {
        rows.iter().map(|(id, _)| *id).collect()
    }

    #[pg_test]
    fn am_iterative_scan_exhausts_the_probed_lists_before_probing_more()
     {
        install_am_opclasses();
        let table = "am_iter_deep_first";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let first = first_probed_set(table, query);
        let c = first.len();
        assert!(
            (300..1_000).contains(&c),
            "premise: 7 lists hold {c} rows"
        );
        let slices = c.div_ceil(100) as i32;

        set_iterative_scan("relaxed_order");
        let rows = ranked_rows(table, "true", query, c, false);
        assert_eq!(
            id_set(&rows),
            id_set(&first),
            "LIMIT = the first set"
        );
        assert_eq!(
            scan_stats(),
            ScanStats {
                batches: slices,
                rescored: c as i64,
                capped: false,
                deepened: slices - 1,
                lists_probed: 7,
            }
        );

        let rows = ranked_rows(table, "true", query, c + 1, false);
        assert_eq!(
            id_set(&rows[..c]),
            id_set(&first),
            "the first set comes first"
        );
        assert!(
            !id_set(&first).contains(&rows[c].0),
            "row {} is new",
            c + 1
        );
        assert_eq!(
            scan_stats(),
            ScanStats {
                batches: slices + 1,
                rescored: c as i64 + 100,
                capped: false,
                deepened: slices - 1,
                lists_probed: 14,
            }
        );

        let all = ranked_rows(table, "true", query, 4_000, false);
        assert_eq!(
            id_set(&all).len(),
            4_000,
            "every row exactly once"
        );
        let stats = scan_stats();
        assert_eq!(
            (stats.rescored, stats.capped),
            (4_000, false),
            "{stats:?}"
        );
    }

    /// The residual passes the 30 farthest rows of the first set: the
    /// bottom of its sketch ranking, still short of any new list.
    #[pg_test]
    fn am_iterative_scan_finds_a_deep_residual_match_without_probing_more_lists()
     {
        install_am_opclasses();
        let table = "am_iter_deep_residual";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let first = first_probed_set(table, query);
        let floor = first[first.len() - 31].1;
        let where_sql = format!(
            "embedding <-> '{}'::vector > {floor}",
            vector_literal(query)
        );
        assert_residual_plan_uses_index(table, &where_sql, query, 5);

        set_iterative_scan("relaxed_order");
        let rows = ranked_rows(table, &where_sql, query, 5, false);
        assert_eq!(rows.len(), 5);
        assert!(
            id_set(&rows).is_subset(&id_set(&first)),
            "a list beyond the first set was probed: {rows:?}"
        );
        let stats = scan_stats();
        assert_eq!(stats.lists_probed, 7, "{stats:?}");
        assert!(stats.deepened >= 2, "{stats:?}");
        assert_eq!(stats.batches, stats.deepened + 1, "{stats:?}");
    }

    #[pg_test]
    fn am_iterative_scan_cap_ends_the_scan_between_deepened_slices() {
        install_am_opclasses();
        let table = "am_iter_deep_cap";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let first = first_probed_set(table, query);
        assert!(first.len() > 200, "premise: {} rows", first.len());

        Spi::run("SET cubelet.max_scan_tuples = 150")
            .expect("set max_scan_tuples");
        for mode in ["relaxed_order", "strict_order"] {
            set_iterative_scan(mode);
            let rows =
                ranked_rows(table, "true", query, 1_000, false);
            assert!(
                id_set(&rows).is_subset(&id_set(&first)),
                "{mode}: a list beyond the first set was probed"
            );
            assert_eq!(
                scan_stats(),
                ScanStats {
                    batches: 2,
                    rescored: 150,
                    capped: true,
                    deepened: 1,
                    lists_probed: 7,
                },
                "{mode}"
            );
        }
    }

    #[pg_test]
    fn am_iterative_scan_deepens_under_a_pushed_key() {
        install_am_opclasses();
        let table = "am_iter_deep_key";
        let vectors = uniform_random_vectors(207, 4_000, 16);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (16),
                    tenant int8)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 4).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 207, \
             rescore_multiplier = 1)"
        ))
        .expect("create filtered local index");
        set_iterative_scan("relaxed_order");

        let ids = filtered_nearest_ids(
            table,
            "tenant = 2",
            &vectors[5],
            300,
            false,
        );
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(ids.len(), 300);
        assert!(
            ids.iter().all(|id| (id - 1) % 4 == 2),
            "only tenant 2"
        );
        let distinct: std::collections::HashSet<i64> =
            ids.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            300,
            "lists are disjoint: no row twice"
        );
        let stats = scan_stats();
        assert_eq!(stats.lists_probed, 32, "{stats:?}");
        assert_eq!(
            (stats.batches, stats.deepened),
            (3, 2),
            "{stats:?}"
        );
    }

    #[pg_test]
    fn am_iterative_scan_strict_order_stays_monotone_across_deepened_slices()
     {
        install_am_opclasses();
        let table = "am_iter_deep_strict";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");

        // A LIMIT above the 7 probed lists' rows: below it
        // strict_order refills from rows relaxed_order
        // returns too, as soon as the 256-bit codes rank well enough
        // that few rows are dropped.
        set_iterative_scan("relaxed_order");
        let relaxed = ranked_rows(table, "true", query, 4_000, false);
        set_iterative_scan("strict_order");
        let strict = ranked_rows(table, "true", query, 4_000, false);
        let stats = scan_stats();

        assert!(
            strict.windows(2).all(|p| p[0].1 <= p[1].1 + 1e-4),
            "strict_order must be monotone: {strict:?}"
        );
        assert!(
            relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
            "premise: slices overlap in distance"
        );
        assert!(
            strict.len() >= 100 && strict.len() < relaxed.len(),
            "strict {} rows vs relaxed {}",
            strict.len(),
            relaxed.len()
        );
        assert!(stats.deepened >= 1, "{stats:?}");
    }

    #[pg_test]
    fn am_iterative_scan_rescan_discards_the_unserved_candidates() {
        install_am_opclasses();
        let table = "am_iter_deep_rescan";
        let vectors = build_pool_100_table(table);
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        set_iterative_scan("relaxed_order");

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let sql = format!(
            r#"
                SELECT
                    q.id AS k,
                    ARRAY (
                        SELECT
                            t.id
                        FROM
                            {table} t
                        ORDER BY
                            t.embedding <-> q.embedding
                        LIMIT 150) AS ids
                FROM
                    {table} q
                WHERE
                    q.id IN (4, 1001, 3001)
                ORDER BY
                    q.id
            "#
        );
        let plan = explain_lines(&sql).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );
        let rows: Vec<(i64, Vec<i64>)> = Spi::connect(|client| {
            client
                .select(&sql, None, &[])
                .expect("nested loop query")
                .map(|row| {
                    (
                        row.get_by_name::<i64, _>("k")
                            .unwrap()
                            .unwrap(),
                        row.get_by_name::<Vec<i64>, _>("ids")
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");

        assert_eq!(rows.len(), 3);
        for (id, ids) in rows {
            let fresh = ranked_rows(
                table,
                "true",
                &vectors[id as usize - 1],
                150,
                false,
            );
            assert_eq!(ids, ids_of(&fresh), "query row {id}");
        }
    }

    /// m1, widen path: a pool as large as the first set makes batch 2
    /// a freshly probed set. The cap cuts it to the rows it
    /// leaves.
    #[pg_test]
    fn am_iterative_scan_cap_cuts_a_widened_batch_to_the_rows_left() {
        install_am_opclasses();
        let table = "am_iter_cap_widen_slice";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let c = first_probed_set(table, query).len() as i64;
        Spi::run("SET cubelet.rescore_multiplier = 1000")
            .expect("set rescore_multiplier");
        Spi::run(&format!(
            "SET cubelet.max_scan_tuples = {}",
            c + 50
        ))
        .expect("set cap");
        set_iterative_scan("relaxed_order");

        let rows = ranked_rows(table, "true", query, 4_000, false);
        assert_eq!(
            rows.len() as i64,
            c + 50,
            "batch 1 = the first set, batch 2 = 50 rows"
        );
        assert_eq!(
            scan_stats(),
            ScanStats {
                batches: 2,
                rescored: c + 50,
                capped: true,
                deepened: 0,
                lists_probed: 14,
            }
        );
    }

    /// Pinned: the scan widens only after every candidate of the
    /// probed lists is rescored, and the cap counts rescored
    /// rows. A cap below the first set's size ends it before a
    /// second list is read, so a residual whose matches lie in
    /// unprobed lists finds nothing (at 1M rows the default cap
    /// is that cap). A cap at the set's size lets it widen.
    #[pg_test]
    fn am_iterative_scan_cap_below_the_first_set_never_widens() {
        install_am_opclasses();
        let table = "am_iter_cap_no_widen";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let first = first_probed_set(table, query);
        let c = first.len() as i64;
        assert!(c > 250, "premise: the first set holds {c} rows");
        let in_first: Vec<String> =
            first.iter().map(|(id, _)| id.to_string()).collect();
        let where_sql = format!(
            "id <> ALL ('{{{}}}'::bigint[])",
            in_first.join(",")
        );
        assert_residual_plan_uses_index(table, &where_sql, query, 10);
        set_iterative_scan("relaxed_order");

        Spi::run("SET cubelet.max_scan_tuples = 150")
            .expect("set cap");
        let rows = ranked_rows(table, &where_sql, query, 10, false);
        assert!(
            rows.is_empty(),
            "no match lies in the probed lists: {rows:?}"
        );
        let stats = scan_stats();
        assert!(stats.capped, "{stats:?}");
        assert_eq!(stats.lists_probed, 7, "never widens: {stats:?}");
        assert!(
            stats.rescored < c,
            "the cap ended it inside the first set: {stats:?}"
        );

        Spi::run(&format!(
            "SET cubelet.max_scan_tuples = {}",
            c + 100
        ))
        .expect("raise the cap");
        let rows = ranked_rows(table, &where_sql, query, 10, false);
        assert_eq!(
            rows.len(),
            10,
            "a cap at the set's size lets it widen"
        );
        let stats = scan_stats();
        assert!(!stats.capped && stats.lists_probed > 7, "{stats:?}");
    }

    /// `(id, distance)` rows of an arbitrary query selecting `id` and
    /// `d`.
    fn rows_of_sql(sql: &str) -> Vec<(i64, f64)> {
        Spi::connect(|client| {
            client
                .select(sql, None, &[])
                .expect("rows_of_sql query")
                .map(|row| {
                    (
                        row.get_by_name::<i64, _>("id")
                            .unwrap()
                            .unwrap(),
                        row.get_by_name::<f64, _>("d")
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect()
        })
    }

    /// `relaxed_order` is batch-wise for every plan node that
    /// consumes the index order. An Incremental Sort (secondary
    /// `ORDER BY` column) trusts it and emits a later batch's
    /// rows out of order; `strict_order` stays monotone.
    #[pg_test]
    fn am_iterative_scan_order_consuming_nodes_see_the_batch_wise_order()
     {
        install_am_opclasses();
        let table = "am_iter_incsort";
        let vectors = build_pool_100_table(table);
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        let q = vector_literal(&vectors[3]);
        let sql = format!(
            r#"
                SELECT
                    id,
                    embedding <-> '{q}'::vector AS d
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{q}'::vector,
                    id
                LIMIT 250
            "#
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&sql).join("\n");
        assert!(plan.contains("Incremental Sort"), "plan: {plan}");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );

        set_iterative_scan("relaxed_order");
        let relaxed = rows_of_sql(&sql);
        assert_eq!(relaxed.len(), 250);
        assert!(
            relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
            "the Incremental Sort must pass the later batches' \
             order on: {relaxed:?}"
        );

        set_iterative_scan("strict_order");
        let strict = rows_of_sql(&sql);
        assert!(
            strict.len() >= 100,
            "batch 1 passes in full: {}",
            strict.len()
        );
        assert!(
            strict.windows(2).all(|p| p[0].1 <= p[1].1 + 1e-4),
            "strict_order must be monotone through the sort: \
             {strict:?}"
        );
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
    }

    /// Pinned: on uniform data later slices mostly hold rows closer
    /// than the last one served, so `strict_order` drops them and
    /// rescores until the lists run out (here the whole table)
    /// for the rows `off` already had. An early end loses rows on
    /// clustered data (probe), so the bill stays and the docs
    /// steer to `relaxed_order` plus a CTE re-sort.
    #[pg_test]
    fn am_iterative_scan_strict_order_pays_for_the_whole_table_on_uniform_data()
     {
        install_am_opclasses();
        let table = "am_iter_strict_burn";
        let n = 8_000;
        let vectors = uniform_random_vectors(301, n, 24);
        build_residual_table(
            table,
            &vectors,
            333,
            "seed = 201, n_lists = 100",
        );

        let queries: Vec<usize> =
            (0..20).map(|q| q * 397 + 11).collect();
        let (mut off_rows, mut relaxed_rows, mut strict_rows) =
            (0, 0, 0);
        for &row in &queries {
            let where_sql = format!("tenant = {}", (row + 100) % 333);
            let query = &vectors[row];
            set_iterative_scan("off");
            off_rows += filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            )
            .len();
            set_iterative_scan("relaxed_order");
            relaxed_rows += filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            )
            .len();
            set_iterative_scan("strict_order");
            strict_rows += filtered_nearest_ids(
                table, &where_sql, query, 10, false,
            )
            .len();
            let stats = scan_stats();
            assert_eq!(
                (stats.rescored, stats.capped),
                (n as i64, false),
                "strict_order rescored the whole table: {stats:?}"
            );
        }
        assert_eq!(
            relaxed_rows,
            10 * queries.len(),
            "relaxed_order fills every LIMIT"
        );
        assert!(
            off_rows <= strict_rows
                && strict_rows < relaxed_rows * 7 / 10,
            "off {off_rows}, strict {strict_rows}, relaxed \
             {relaxed_rows} rows over {} queries",
            queries.len()
        );
    }

    /// m2: a probe step the pushed key empties (no record of the next
    /// lists carries it) is an empty batch: counted, no heap
    /// fetch, and the scan walks on to the lists that hold the
    /// key's rows. Tenant 1 is the cluster farthest from the
    /// query, so the nearest lists match nothing.
    #[pg_test]
    fn am_iterative_scan_walks_past_probe_steps_the_pushed_key_empties()
     {
        install_am_opclasses();
        let table = "am_iter_empty_step";
        let (n, dim, n_clusters) = (6_000, 24, 20);
        let vectors =
            deterministic_clustered_vectors(208, n, dim, n_clusters);
        let query = &vectors[0];
        let sq = |v: &[f32]| -> f32 {
            v.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum()
        };
        let far_cluster = (0..n)
            .max_by(|&a, &b| {
                sq(&vectors[a]).total_cmp(&sq(&vectors[b]))
            })
            .unwrap()
            % n_clusters;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            u8::from(i % n_clusters == far_cluster).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 208)"
        ))
        .expect("create filtered local index");
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force mode H");
        set_iterative_scan("relaxed_order");
        assert_filtered_plan_uses_index(
            table,
            "tenant = 1",
            query,
            10,
        );

        let ids = filtered_nearest_ids(
            table,
            "tenant = 1",
            query,
            10,
            false,
        );
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(ids.len(), 10);
        let stats = scan_stats();
        assert!(
            stats.lists_probed >= 32,
            "the first steps match nothing: {stats:?}"
        );
        assert!(
            0 < stats.rescored && stats.rescored <= 300,
            "only the key's rows are rescored: {stats:?}"
        );
    }

    /// m4: `last_scan_stats()` belongs to the session. A scan zeroes
    /// it on its first batch and every later batch of any scan
    /// adds to it, so two scans in one statement report the one
    /// that started last (in a nested loop its last inner rescan)
    /// plus later batches of the other.
    #[pg_test]
    fn am_iterative_scan_stats_follow_the_scan_that_started_last() {
        install_am_opclasses();
        let (outer, inner) =
            ("am_iter_stats_outer", "am_iter_stats_inner");
        let vectors = build_pool_100_table(outer);
        build_pool_100_table(inner);
        set_iterative_scan("relaxed_order");
        let (q_outer, q_inner) = (&vectors[3], &vectors[5]);
        let (lit_outer, lit_inner) =
            (vector_literal(q_outer), vector_literal(q_inner));

        // Each scan alone: two batches for LIMIT 150 over a pool of
        // 100.
        ranked_rows(inner, "true", q_inner, 150, false);
        let inner_alone = scan_stats();
        ranked_rows(outer, "true", q_outer, 150, false);
        let outer_alone = scan_stats();
        assert_eq!(
            (inner_alone.batches, outer_alone.batches),
            (2, 2)
        );

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let run = |sql: &str| -> usize {
            let plan = explain_lines(sql).join("\n");
            assert!(
                plan.contains(&format!("{outer}_idx")),
                "plan: {plan}"
            );
            assert!(
                plan.contains(&format!("{inner}_idx")),
                "plan: {plan}"
            );
            Spi::connect(|client| {
                client.select(sql, None, &[]).expect("query").count()
            })
        };

        // Nested loop: the outer scan serves 3 rows from its first
        // batch and each of them rescans the inner one, which
        // resets the counters.
        let nested = format!(
            r#"
                SELECT
                    o.id AS k,
                    x.id AS id
                FROM (
                    SELECT
                        id,
                        embedding
                    FROM
                        {outer}
                    ORDER BY
                        embedding <-> '{lit_outer}'::vector
                    LIMIT 3) o
                    CROSS JOIN LATERAL (
                        SELECT
                            i.id
                        FROM
                            {inner} i
                        ORDER BY
                            i.embedding <-> o.embedding
                        LIMIT 150) x
            "#
        );
        assert_eq!(run(&nested), 3 * 150);
        let nested_stats = scan_stats();
        let last_outer =
            ids_of(&ranked_rows(outer, "true", q_outer, 3, false))[2];
        ranked_rows(
            inner,
            "true",
            &vectors[last_outer as usize - 1],
            150,
            false,
        );
        assert_eq!(
            nested_stats,
            scan_stats(),
            "the last inner rescan, not the outer scan"
        );

        // An uncorrelated subquery runs once, on the first outer row,
        // between the outer scan's first and second batch:
        // the second adds to what the inner scan left.
        let interleaved = format!(
            r#"
                SELECT
                    o.id AS id,
                    (
                        SELECT
                            count(*)
                        FROM (
                            SELECT
                                i.id
                            FROM
                                {inner} i
                            ORDER BY
                                i.embedding <-> '{lit_inner}'::vector
                            LIMIT 150) s) AS n
                FROM (
                    SELECT
                        id
                    FROM
                        {outer}
                    ORDER BY
                        embedding <-> '{lit_outer}'::vector
                    LIMIT 150) o
            "#
        );
        assert_eq!(run(&interleaved), 150);
        assert_eq!(
            scan_stats(),
            ScanStats {
                batches: inner_alone.batches + outer_alone.batches
                    - 1,
                rescored: inner_alone.rescored + outer_alone.rescored
                    - 100,
                capped: false,
                deepened: inner_alone.deepened + outer_alone.deepened,
                lists_probed: inner_alone.lists_probed,
            }
        );
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
    }

    /// `FETCH {how} FROM {cursor}`: the ids it returns.
    fn fetch_ids(
        cursor: &str,
        how: &str,
    ) -> Vec<i64> {
        Spi::connect_mut(|client| {
            client
                .update(
                    &format!("FETCH {how} FROM {cursor}"),
                    None,
                    &[],
                )
                .expect("fetch")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        })
    }

    /// Missing test 1: an index sweep between two fetches of an open
    /// cursor. The continuation holds heap TIDs and reads pages a
    /// sweep compacts in place: nothing may be skipped or served
    /// twice. A real VACUUM cannot purge a row the cursor's
    /// snapshot sees; this sweep is the worst case (entries of
    /// rows deleted after DECLARE vanish from unprobed lists, held
    /// candidates stay visible).
    #[pg_test]
    fn am_iterative_scan_survives_an_index_sweep_between_fetches() {
        install_am_opclasses();
        let table = "am_iter_sweep";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let first = id_set(&first_probed_set(table, query));
        set_iterative_scan("relaxed_order");
        let all =
            id_set(&ranked_rows(table, "true", query, 4_000, false));
        assert_eq!(all.len(), 4_000);

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let sql = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{}'::vector
            "#,
            vector_literal(query)
        );
        let plan = explain_lines(&sql).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );
        Spi::run(&format!("DECLARE c CURSOR FOR {sql}"))
            .expect("declare cursor");
        let served = fetch_ids("c", "100");
        assert_eq!(served.len(), 100, "batch 1 is served");

        let deleted: std::collections::BTreeSet<i64> =
            all.iter().copied().filter(|id| id % 5 == 0).collect();
        let ctids = ctid_map(table);
        let dead: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = deleted
            .iter()
            .map(|id| {
                let (block, offset) = ctids[&id.to_string()]
                    .split_once(':')
                    .expect("block:offset");
                (block.parse().unwrap(), offset.parse().unwrap())
            })
            .collect();
        Spi::run(&format!(
            r#"
                DELETE FROM {table}
                WHERE id % 5 = 0
            "#
        ))
        .expect("delete");
        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        let swept = unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            let stats = crate::local::vacuum::ambulkdelete_local(
                index,
                &meta,
                crate::local::vacuum::dead_set_predicate(dead),
            );
            pg_sys::RelationClose(index);
            stats
        };
        assert_eq!(
            swept.dead,
            deleted.len() as u64,
            "the sweep dropped them all"
        );

        let rest = fetch_ids("c", "ALL");
        let union: Vec<i64> =
            served.iter().chain(&rest).copied().collect();
        let distinct: std::collections::BTreeSet<i64> =
            union.iter().copied().collect();
        assert_eq!(
            distinct.len(),
            union.len(),
            "no row served twice"
        );
        let expected: std::collections::BTreeSet<i64> = all
            .iter()
            .copied()
            .filter(|id| !deleted.contains(id) || first.contains(id))
            .collect();
        assert_eq!(
            distinct, expected,
            "every surviving row, plus the deleted ones already \
             probed (the snapshot sees them)"
        );
        Spi::run("CLOSE c").expect("close cursor");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
    }

    /// Missing test 2: an ERROR mid-continuation (the live `IvfCont`
    /// is dropped by the memory-context callback, not
    /// `amendscan`) leaves the next statement unaffected. The
    /// qual raises on a batch-2 row, or the AM raises probing a
    /// corrupt list of its second step.
    fn recovers_from_an_error_mid_continuation(
        table: &str,
        mode: &str,
    ) {
        install_am_opclasses();
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        let q = vector_literal(query);
        let c = first_probed_set(table, query).len();
        set_iterative_scan(mode);
        let baseline =
            ranked_rows(table, "true", query, 4_000, false);
        assert_eq!(baseline.len(), 4_000);
        set_iterative_scan("off");
        let off = ranked_rows(table, "true", query, 100, false);
        set_iterative_scan(mode);
        assert_eq!(
            baseline[..100],
            off[..],
            "premise: batch 1 is what off returns"
        );

        // (1) The qual raises on a row served from batch 2.
        let boom_id = baseline[120].0;
        Spi::run(
            "CREATE FUNCTION am_iter_boom(bigint, bigint) RETURNS \
             boolean LANGUAGE plpgsql AS $f$ BEGIN IF $1 = $2 THEN \
             RAISE EXCEPTION 'am_iter_boom'; END IF; RETURN true; \
             END $f$",
        )
        .expect("create function");
        assert_residual_plan_uses_index(
            table,
            &format!("am_iter_boom(id, {boom_id})"),
            query,
            300,
        );
        let raising = format!(
            "DO $do$ BEGIN PERFORM id FROM {table} WHERE \
             am_iter_boom(id, {boom_id}) ORDER BY embedding <-> \
             '{q}'::vector LIMIT 300; RAISE EXCEPTION 'the qual did \
             not raise'; EXCEPTION WHEN raise_exception THEN IF \
             SQLERRM <> 'am_iter_boom' THEN RAISE; END IF; END $do$"
        );
        for _ in 0..3 {
            // `ranked_rows` turns the seqscan back on.
            Spi::run("SET enable_seqscan = OFF")
                .expect("set enable_seqscan off");
            Spi::run(&raising)
                .expect("the DO block swallows the qual's error");
            assert_eq!(
                ranked_rows(table, "true", query, 4_000, false),
                baseline
            );
        }

        // (2) The AM raises: a row of the second set lives on a page
        // whose chain loops back to itself, so the widen step
        // fails.
        let row_in_second_set = baseline[c + 10].0;
        let (blkno, next) = Spi::get_two::<i64, i64>(&format!(
            r#"
                SELECT
                    p.blkno,
                    p.next_blkno
                FROM
                    cubelet._debug_local_list_pages (
                        '{table}_idx'::regclass) p
                WHERE (
                    SELECT
                        ctid::text
                    FROM
                        {table}
                    WHERE
                        id = {row_in_second_set}) = ANY (p.tids)
            "#
        ))
        .expect("page query");
        let (blkno, next) =
            (blkno.expect("page") as u32, next.expect("next"));
        let next = if next < 0 {
            crate::local::metapage::INVALID_BLOCK
        } else {
            next as u32
        };
        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        let poke = |to: u32| unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            crate::local::vacuum::test_set_next_block(
                index, blkno, to,
            );
            pg_sys::RelationClose(index);
        };
        poke(blkno);
        let corrupt = format!(
            "DO $do$ BEGIN PERFORM id FROM {table} ORDER BY \
             embedding <-> '{q}'::vector LIMIT 4000; RAISE \
             EXCEPTION 'the scan did not raise'; EXCEPTION WHEN \
             OTHERS THEN IF SQLERRM NOT LIKE '%cyclic%' THEN RAISE; \
             END IF; END $do$"
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        for _ in 0..3 {
            Spi::run(&corrupt)
                .expect("the DO block swallows the scan's error");
        }
        poke(next);
        assert_eq!(
            ranked_rows(table, "true", query, 4_000, false),
            baseline
        );
    }

    #[pg_test]
    fn am_iterative_scan_recovers_from_an_error_mid_continuation() {
        recovers_from_an_error_mid_continuation(
            "am_iter_error",
            "relaxed_order",
        );
    }

    /// The same under `auto`, whose continuation starts over (a fresh
    /// `IvfCont`) after the first batch.
    #[pg_test]
    fn am_iterative_scan_auto_recovers_from_an_error_mid_continuation()
     {
        recovers_from_an_error_mid_continuation(
            "am_iter_error_auto",
            "auto",
        );
    }

    /// A first batch that probed every list and fetched every row has
    /// nothing left to find, so `auto` reads what `off` reads;
    /// with a pool below the table it does go on.
    #[pg_test]
    fn am_iterative_scan_auto_starts_no_continuation_after_a_whole_first_batch()
     {
        install_am_opclasses();
        let table = "am_auto_whole";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe every list");
        Spi::run("SET cubelet.rescore_multiplier = 50")
            .expect("a pool above the 4,000 rows");
        Spi::run("SET cubelet.scan_prune = OFF")
            .expect("fetch the whole pool");

        for where_sql in ["true", "tenant = 3"] {
            let all =
                ranked_rows(table, where_sql, query, 5_000, true)
                    .len();
            set_iterative_scan("off");
            let off =
                ranked_rows(table, where_sql, query, 5_000, false);
            let off_stats = scan_stats();
            reset_iterative_scan();
            let auto =
                ranked_rows(table, where_sql, query, 5_000, false);
            assert_eq!(auto.len(), all, "{where_sql}: every row");
            assert_eq!(auto, off, "{where_sql}");
            assert_eq!(
                scan_stats(),
                off_stats,
                "{where_sql}: no second scan"
            );
        }

        Spi::run("SET cubelet.rescore_multiplier = 1")
            .expect("a pool below the table");
        set_iterative_scan("off");
        ranked_rows(table, "true", query, 5_000, false);
        let off_lists = scan_stats().lists_probed;
        reset_iterative_scan();
        assert_eq!(
            ranked_rows(table, "true", query, 5_000, false).len(),
            4_000
        );
        let stats = scan_stats();
        assert!(stats.lists_probed > off_lists, "{stats:?}");
    }

    /// Missing test 3: cursor `FETCH` across a batch boundary, `MOVE`
    /// and `SCROLL`. The AM cannot scan backward (`amcanbackward
    /// = false`), so the planner puts a Material node on a
    /// scrollable cursor and replays the stream.
    #[pg_test]
    fn am_iterative_scan_serves_cursor_fetch_move_and_scroll() {
        install_am_opclasses();
        let table = "am_iter_cursor";
        let vectors = build_pool_100_table(table);
        let query = &vectors[3];
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("set scan_fraction");
        // `auto` serves the same stream through its continuation (the
        // first batch, then a relaxed_order scan that leaves
        // it out).
        for mode in ["relaxed_order", "auto"] {
            set_iterative_scan(mode);
            let plain = ids_of(&ranked_rows(
                table, "true", query, 4_000, false,
            ));
            assert_eq!(plain.len(), 4_000, "{mode}");

            Spi::run("SET enable_seqscan = OFF")
                .expect("set enable_seqscan off");
            let sql = format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '{}'::vector
                "#,
                vector_literal(query)
            );
            let scroll_plan = explain_lines(&format!(
                "DECLARE c SCROLL CURSOR FOR {sql}"
            ))
            .join("\n");
            assert!(
                scroll_plan.contains("Materialize"),
                "plan: {scroll_plan}"
            );
            assert!(
                scroll_plan.contains(&format!("{table}_idx")),
                "plan: {scroll_plan}"
            );
            let forward_plan =
                explain_lines(&format!("DECLARE c CURSOR FOR {sql}"))
                    .join("\n");
            assert!(
                !forward_plan.contains("Materialize"),
                "plan: {forward_plan}"
            );
            assert!(
                forward_plan.contains(&format!("{table}_idx")),
                "plan: {forward_plan}"
            );

            // Forward only: FETCH across the batch boundary (100),
            // MOVE, FETCH ALL.
            Spi::run(&format!("DECLARE f CURSOR FOR {sql}"))
                .expect("declare cursor");
            assert_eq!(fetch_ids("f", "150"), plain[..150]);
            Spi::run("MOVE FORWARD 20 IN f").expect("move");
            assert_eq!(fetch_ids("f", "10"), plain[170..180]);
            assert_eq!(fetch_ids("f", "ALL"), plain[180..]);

            // Scrollable: backward and absolute fetches replay the
            // same stream.
            Spi::run(&format!("DECLARE s SCROLL CURSOR FOR {sql}"))
                .expect("declare scroll cursor");
            assert_eq!(fetch_ids("s", "150"), plain[..150]);
            let back: Vec<i64> =
                plain[99..149].iter().rev().copied().collect();
            assert_eq!(fetch_ids("s", "BACKWARD 50"), back);
            Spi::run("MOVE ABSOLUTE 0 IN s")
                .expect("move to the start");
            assert_eq!(fetch_ids("s", "200"), plain[..200]);
            assert_eq!(fetch_ids("s", "ALL"), plain[200..]);
            let reversed: Vec<i64> =
                plain.iter().rev().copied().collect();
            assert_eq!(fetch_ids("s", "BACKWARD ALL"), reversed);
            Spi::run("CLOSE f").expect("close cursor");
            Spi::run("CLOSE s").expect("close scroll cursor");
            Spi::run("SET enable_seqscan = on")
                .expect("restore enable_seqscan");
        }
    }

    // =========================================================================
    // Worker-driven maintenance for the local engine
    // (`maintain.rs`) — drift metric, schedule_maintenance, and
    // auto_maintain-gated REINDEX. `crate::maintain::run_round` is
    // called directly (Rust-internal — no SQL surface).
    // =========================================================================

    /// Builds a flat (small-N bootstrap — every count here is well
    /// below the default `small_n_threshold` of 10_000) local
    /// pg_cubelet index on `table` with `n_build` rows, then
    /// inserts `n_extra` more via ordinary `INSERT` (exercising
    /// `aminsert_local`'s `inserted_since_build` bump,
    /// unlike `ambuild`'s own collect scan). Returns every vector, in
    /// insertion/id order.
    fn build_local_index_with_drift(
        table: &str,
        seed: u64,
        n_build: usize,
        n_extra: usize,
    ) -> Vec<Vec<f32>> {
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(
            seed,
            n_build + n_extra,
            dim,
            5,
        );
        bulk_insert_vectors(table, &vectors[..n_build]);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");
        insert_more_vectors(
            table,
            &vectors,
            n_build,
            n_build + n_extra,
        );
        vectors
    }

    /// Inserts `vectors[start..end]` into `table(id, embedding)` with
    /// ids `start+1..=end` — never overlapping
    /// `bulk_insert_vectors`' own `1..=n` numbering, so this is
    /// always the "more rows after the initial build" step.
    fn insert_more_vectors(
        table: &str,
        vectors: &[Vec<f32>],
        start: usize,
        end: usize,
    ) {
        let mut sql =
            format!("INSERT INTO {table} (id, embedding) VALUES ");
        for (i, v) in vectors[start..end].iter().enumerate() {
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({}, '{}'::vector)",
                start + i + 1,
                vector_literal(v)
            ));
        }
        Spi::run(&sql).expect("insert additional vectors");
    }

    /// `cubelet.index_drift(index_name)`'s three columns, read
    /// directly.
    fn drift_of(index_name: &str) -> (i64, i64, f64) {
        Spi::connect(|client| {
            let mut rows = client
                .select(
                    &format!(
                        r#"
                            SELECT
                                *
                            FROM
                                cubelet.index_drift (
                                    '{index_name}'::regclass)
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("index_drift query");
            let row =
                rows.next().expect("index_drift returned a row");
            (
                row.get_by_name::<i64, _>("inserted_since_build")
                    .unwrap()
                    .unwrap(),
                row.get_by_name::<i64, _>("total").unwrap().unwrap(),
                row.get_by_name::<f64, _>("drift_fraction")
                    .unwrap()
                    .unwrap(),
            )
        })
    }

    #[pg_test]
    fn maintenance_index_drift_build_1000_insert_300() {
        install_am_opclasses();
        let table = "maint_drift_basic";
        build_local_index_with_drift(table, 1, 1000, 300);

        let (inserted, total, drift_fraction) =
            drift_of(&format!("{table}_idx"));
        assert_eq!(inserted, 300);
        assert_eq!(total, 1300);
        assert!(
            (drift_fraction - 300.0 / 1300.0).abs() < 1e-9,
            "drift_fraction = {drift_fraction}"
        );
        assert!((drift_fraction - 0.230769).abs() < 1e-5);
    }

    #[pg_test]
    fn maintenance_index_drift_refuses_a_remote_engine_index() {
        let table = "maint_drift_remote_guard";
        am_format_native(table, false);
        am_format_mark_remote(&format!("{table}_idx"));

        let error = sql_error(&format!(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_drift ('{table}_idx')
            "#
        ));
        assert_sql_error(
            &error,
            "55000",
            &["was built by the remote engine"],
        );
    }

    /// A metapage byte no build wrote (mode, metric, filter kind) is
    /// a corrupt index: XX002 with the REINDEX hint, never a bare
    /// XX000.
    #[pg_test]
    fn an_unknown_metapage_byte_is_a_corrupt_index_with_a_reindex_hint()
     {
        type Write = unsafe fn(pg_sys::Relation, u8);
        let cases: [(&str, Write, &str); 3] = [
            (
                "meta_bad_mode",
                crate::local::metapage::test_write_mode,
                "unknown mode code 9",
            ),
            (
                "meta_bad_metric",
                crate::local::metapage::test_write_metric,
                "unknown metric code 9",
            ),
            (
                "meta_bad_filter",
                crate::local::metapage::test_write_filter_kind,
                "unknown filter kind 9",
            ),
        ];
        for (table, write, message) in cases {
            am_format_native(table, true);
            let index = format!("{table}_idx");
            unsafe {
                let rel = pg_sys::RelationIdGetRelation(
                    am_format_oid(&index),
                );
                write(rel, 9);
                pg_sys::RelationClose(rel);
            }
            let error = sql_error(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet.index_drift ('{index}')
                "#
            ));
            assert_sql_error(&error, "XX002", &[message]);
            assert_sql_hint(&error, "REINDEX INDEX");
            assert_sql_hint(&error, &index);
        }
    }

    /// A remote-built index is refused by name whatever its metric
    /// byte holds: the byte is never decoded for it.
    #[pg_test]
    fn a_remote_index_with_an_unknown_metric_byte_is_still_refused_by_name()
     {
        let table = "meta_remote_bad_metric";
        am_format_native(table, false);
        let index = format!("{table}_idx");
        am_format_mark_remote(&index);
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            crate::local::metapage::test_write_metric(rel, 9);
            pg_sys::RelationClose(rel);
        }
        let error = sql_error(&format!(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_drift ('{index}')
            "#
        ));
        assert_sql_error(
            &error,
            "55000",
            &["was built by the remote engine"],
        );
    }

    /// A heap row whose vector has another dimension than the index
    /// is 22000, and the hint's ctid selects the row even after a
    /// HOT update moved it off the index entry's TID.
    #[pg_test]
    fn a_heap_row_of_another_dimension_names_the_ctid_of_its_live_version()
     {
        let table = "heap_dim_mismatch";
        let vectors = am_format_native(table, false);
        let ctid = |id: i64| -> String {
            Spi::get_one::<String>(&format!(
                r#"
                    SELECT
                        ctid::text
                    FROM
                        {table}
                    WHERE
                        id = {id}
                "#
            ))
            .expect("ctid query")
            .expect("row exists")
        };
        let index = format!("{table}_idx");
        run_sql(&format!(
            r#"
                ALTER TABLE {table}
                    ADD COLUMN note text
            "#
        ));
        // Inserts leave half of each page free, so the HOT update
        // below fits beside the row.
        run_sql(&format!(
            "ALTER TABLE {table} SET (fillfactor = 50)"
        ));
        // Only a corrupt catalog lets a 3-element vector into the
        // column, and only an index that is not ready for
        // inserts lets the row past `aminsert`'s own dimension check.
        run_sql(&format!(
            r#"
                UPDATE
                    pg_attribute
                SET
                    atttypmod = -1
                WHERE
                    attrelid = '{table}'::regclass
                    AND attname = 'embedding'
            "#
        ));
        run_sql(&format!(
            r#"
                UPDATE
                    pg_index
                SET
                    indisready = FALSE
                WHERE
                    indexrelid = '{index}'::regclass
            "#
        ));
        run_sql(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (100000, '[1,2,3]')
            "#
        ));
        run_sql(&format!(
            r#"
                UPDATE
                    pg_index
                SET
                    indisready = TRUE
                WHERE
                    indexrelid = '{index}'::regclass
            "#
        ));
        let root = ctid(100000);
        // HOT: `note` is not indexed (a non-HOT update would reach
        // `aminsert` and fail there).
        PgTryBuilder::new(|| {
            run_sql(&format!(
                r#"
                    UPDATE
                        {table}
                    SET
                        note = 'moved'
                    WHERE
                        id = 100000
                "#
            ))
        })
        .catch_others(|caught| {
            panic!(
                "fixture: the update must be HOT, with room on the \
                 page: {:?}",
                sql_error_of_caught(caught)
            )
        })
        .execute();
        let live = ctid(100000);
        assert_ne!(root, live, "the update wrote a new version");

        let tid_of = |text: &str| {
            let (block, offset) = text
                .trim_matches(|c| c == '(' || c == ')')
                .split_once(',')
                .expect("(block,offset)");
            crate::local::scan::tid_of((
                block.parse().unwrap(),
                offset.parse().unwrap(),
            ))
        };
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            let meta = crate::local::metapage::read(rel);
            assert!(crate::local::vacuum::test_overwrite_tid(
                rel,
                &meta,
                tid_of(&ctid(1)),
                tid_of(&root)
            ));
            pg_sys::RelationClose(rel);
        }

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let error = sql_error(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{}'
                LIMIT 1
            "#,
            vector_literal(&vectors[0])
        ));
        assert_sql_error(
            &error,
            "22000",
            &["has vector dimension 3, the index 4"],
        );
        let live_tid = live.trim_matches(|c| c == '(' || c == ')');
        assert_sql_hint(&error, &format!("ctid = '({live_tid})'"));
        let found = Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    ctid = '{live}'
            "#
        ));
        assert_eq!(
            found,
            Ok(Some(100000)),
            "the hint's ctid selects the row"
        );
    }

    /// A column whose type is not `vector` itself (a domain over it
    /// passes the opclass) is 42804 with a hint naming the fix.
    #[pg_test]
    fn ambuild_refuses_a_domain_over_vector_with_a_hint() {
        install_am_opclasses();
        run_sql("CREATE DOMAIN ambuild_vec AS vector (4)");
        run_sql(
            r#"
                CREATE TABLE ambuild_domain (
                    id bigint,
                    embedding ambuild_vec,
                    tenant int4)
            "#,
        );
        // With a filter column too: the domain is already first, so
        // the hint is not the column-order one.
        for key in ["", ", tenant"] {
            let error = sql_error(&format!(
                "CREATE INDEX ON ambuild_domain USING cubelet \
                 (embedding vector_l2_ops{key})"
            ));
            assert_sql_error(
                &error,
                "42804",
                &["has type ambuild_vec, not vector"],
            );
            assert_sql_hint(&error, "vector(n)");
            assert!(
                !error
                    .hint
                    .as_deref()
                    .unwrap_or_default()
                    .contains("FIRST column"),
                "{key:?}: {error:?}"
            );
        }
    }

    #[pg_test]
    fn maintenance_schedule_maintenance_refuses_a_remote_engine_index_and_schedules_nothing()
     {
        let table = "maint_schedule_remote_guard";
        am_format_native(table, false);
        am_format_mark_remote(&format!("{table}_idx"));

        let error = sql_error(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{table}_idx')
            "#
        ));
        assert_sql_error(
            &error,
            "55000",
            &["was built by the remote engine"],
        );
        assert_sql_hint(&error, "DROP INDEX");

        let scheduled = Spi::get_one::<i64>(
            r#"
                SELECT
                    count(*)
                FROM
                    cubelet.index_maintenance
            "#,
        )
        .expect("count query")
        .expect("count(*) is never NULL");
        assert_eq!(scheduled, 0);
    }

    #[pg_test]
    fn maintenance_auto_maintain_on_reindexes_past_threshold_and_resets_drift()
     {
        install_am_opclasses();
        let table = "maint_round_reindex";
        build_local_index_with_drift(table, 2, 1000, 300);

        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{table}_idx', 0.2)
            "#
        ))
        .expect("schedule_maintenance");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");

        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 1,
            "one scheduled index over threshold must be reindexed \
             this round"
        );

        let (inserted, total, drift_fraction) =
            drift_of(&format!("{table}_idx"));
        assert_eq!(
            inserted, 0,
            "REINDEX must reset inserted_since_build"
        );
        assert_eq!(
            total, 1300,
            "REINDEX must recount the full current table"
        );
        assert_eq!(drift_fraction, 0.0);
    }

    #[pg_test]
    fn maintenance_threshold_not_reached_skips_reindex() {
        install_am_opclasses();
        let table = "maint_threshold_not_met";
        // drift ~0.2308
        build_local_index_with_drift(table, 4, 1000, 300);

        // Threshold ABOVE the actual drift — must not fire.
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{table}_idx', 0.5)
            "#
        ))
        .expect("schedule_maintenance");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");

        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 0,
            "drift below threshold must not reindex"
        );

        let (inserted, ..) = drift_of(&format!("{table}_idx"));
        assert_eq!(
            inserted, 300,
            "an unfired schedule must leave the counter untouched"
        );
    }

    /// A native index below format 3 is offline until rebuilt, so the
    /// maintenance round counts it as fully drifted and rebuilds
    /// it however little it has drifted.
    #[pg_test]
    fn maintenance_auto_maintain_rebuilds_an_offline_index_far_below_its_threshold()
     {
        install_am_opclasses();
        let table = "maint_offline";
        // drift ~0.2308
        build_local_index_with_drift(table, 7, 1000, 300);
        let index = format!("{table}_idx");
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}', 0.5)
            "#
        ))
        .expect("schedule_maintenance");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");
        am_format_set(&index, 1);
        assert_eq!(
            am_format_of(&index),
            (Some(1), false),
            "premise: offline"
        );

        let reindexed = crate::maintain::run_round();

        assert_eq!(
            reindexed, 1,
            "an offline index is rebuilt in the next round"
        );
        assert_eq!(am_format_of(&index), (Some(3), true));
        let (inserted, ..) = drift_of(&index);
        assert_eq!(inserted, 0, "the rebuild reset the counter");
        let parked = Spi::get_one::<bool>(&format!(
            r#"
                SELECT
                    queue_parked
                FROM
                    cubelet.index_maintenance
                WHERE
                    index_relid = '{index}'::regclass
            "#
        ))
        .expect("read the schedule")
        .expect("a schedule row");
        assert!(!parked, "the schedule is not parked");
    }

    #[pg_test]
    fn maintenance_auto_maintain_off_never_fires() {
        install_am_opclasses();
        let table = "maint_auto_off";
        // drift ~0.2308
        build_local_index_with_drift(table, 5, 1000, 300);

        // Threshold well below the actual drift — would fire if
        // enabled.
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{table}_idx', 0.1)
            "#
        ))
        .expect("schedule_maintenance");
        // `cubelet.auto_maintain` is left at its coded default (off)
        // — deliberately no `SET` here.

        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 0,
            "auto_maintain=off must never reindex"
        );

        let (inserted, ..) = drift_of(&format!("{table}_idx"));
        assert_eq!(
            inserted, 300,
            "a gated-off round must leave the counter untouched"
        );
    }

    #[pg_test]
    fn maintenance_repeated_failures_park_then_reschedule_clears_it()
    {
        install_am_opclasses();
        let schema = "maint_park_schema";
        let table = format!("{schema}.maint_park_case");
        let owner_role = "maint_park_owner";

        // `_maintenance_attempt`'s REINDEX line
        // now always runs under a `SET ROLE` to the table's CURRENT
        // OWNER (never the caller of `run_round`/the worker's
        // own identity) — so the only way to make a real (not
        // simulated) REINDEX attempt genuinely fail here is
        // for the OWNER itself to lack some privilege
        // the rebuild needs. A schema-qualified `REINDEX INDEX
        // schema.idx` needs `USAGE` on `schema` to even
        // resolve the name — a SEPARATE ACL check from owning
        // the table itself — so an owner with no grant on a
        // freshly-created schema (no `PUBLIC` default here,
        // unlike `public`) hits a genuine "permission denied for
        // schema" error every attempt.
        Spi::run(&format!("CREATE SCHEMA {schema}"))
            .expect("create schema");
        Spi::run(&format!("CREATE ROLE {owner_role}"))
            .expect("create role");

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (4))
            "#
        ))
        .expect("create table");
        // drift ~0.2308
        let vectors = deterministic_clustered_vectors(6, 1300, 4, 5);
        bulk_insert_vectors(&table, &vectors[..1000]);
        Spi::run(&format!(
            "CREATE INDEX maint_park_case_idx ON {table} USING \
             cubelet (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");
        insert_more_vectors(&table, &vectors, 1000, 1300);
        let index = format!("{schema}.maint_park_case_idx");
        Spi::run(&format!(
            "ALTER TABLE {table} OWNER TO {owner_role}"
        ))
        .expect("transfer table ownership");

        // Scheduling itself is done by this (superuser) test
        // connection — ownership transfer doesn't change
        // who's ALLOWED to schedule (the ownership check
        // bypasses for superuser, same as REINDEX's
        // own rule), only who the REINDEX actually runs as.
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}', 0.1)
            "#
        ))
        .expect("schedule_maintenance");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");

        let max_attempts = Spi::get_one::<i32>(
            r#"
                SELECT
                    current_setting(
                        'cubelet.maintenance_max_attempts')::int
            "#,
        )
        .expect("read maintenance_max_attempts")
        .expect("maintenance_max_attempts is never NULL");

        for i in 0..max_attempts {
            let reindexed = crate::maintain::run_round();
            assert_eq!(
                reindexed, 0,
                "attempt {i}: an owner lacking schema USAGE must \
                 never actually reindex"
            );
        }

        let (attempts, queue_parked, last_error) =
            Spi::connect(|client| {
                let mut rows = client
                    .select(
                        &format!(
                            r#"
                                SELECT
                                    attempts,
                                    queue_parked,
                                    last_error
                                FROM
                                    cubelet.index_maintenance
                                WHERE
                                    index_relid = '{index}'::regclass
                            "#
                        ),
                        None,
                        &[],
                    )
                    .expect("read maintenance row");
                let row =
                    rows.next().expect("maintenance row exists");
                (
                    row.get_by_name::<i32, _>("attempts")
                        .unwrap()
                        .unwrap(),
                    row.get_by_name::<bool, _>("queue_parked")
                        .unwrap()
                        .unwrap(),
                    row.get_by_name::<String, _>("last_error")
                        .unwrap(),
                )
            });
        assert!(
            queue_parked,
            "must park after {max_attempts} consecutive failures \
             (attempts={attempts})"
        );
        assert!(
            last_error
                .as_deref()
                .unwrap_or("")
                .to_lowercase()
                .contains("permission denied"),
            "last_error = {last_error:?}"
        );

        // A parked schedule is skipped even though drift still clears
        // the threshold — the poison escape valve, not a
        // silent infinite retry.
        let reindexed = crate::maintain::run_round();
        assert_eq!(reindexed, 0, "a parked schedule must be skipped");

        // The operator fixes the actual underlying problem (grants
        // the owner schema USAGE), then re-schedules — the
        // one retry hatch this module has — which clears the
        // park, and the next round succeeds.
        Spi::run(&format!(
            "GRANT USAGE ON SCHEMA {schema} TO {owner_role}"
        ))
        .expect(
            "grant schema usage — fixes the real underlying problem",
        );
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}', 0.1)
            "#
        ))
        .expect("re-schedule clears the park");
        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 1,
            "re-scheduling must clear the park and let the next \
             round reindex"
        );

        Spi::run(&format!("DROP SCHEMA {schema} CASCADE"))
            .expect("drop schema (and its table)");
        Spi::run(&format!("DROP ROLE {owner_role}"))
            .expect("drop role");
    }

    #[pg_test]
    fn maintenance_status_reports_scheduled_indexes() {
        install_am_opclasses();
        let table = "maint_status_case";
        build_local_index_with_drift(table, 7, 1000, 300);
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{table}_idx', 0.2)
            "#
        ))
        .expect("schedule_maintenance");

        let (
            index_name,
            drift_threshold,
            inserted,
            total,
            drift_fraction,
            queue_parked,
        ) = Spi::connect(|client| {
            let mut rows = client
                .select(
                    r#"
                        SELECT
                            *
                        FROM
                            cubelet.maintenance_status ()
                    "#,
                    None,
                    &[],
                )
                .expect("maintenance_status query");
            let row = rows
                .next()
                .expect("maintenance_status returned a row");
            (
                row.get_by_name::<String, _>("index_name")
                    .unwrap()
                    .unwrap(),
                row.get_by_name::<f64, _>("drift_threshold")
                    .unwrap()
                    .unwrap(),
                row.get_by_name::<i64, _>("inserted_since_build")
                    .unwrap(),
                row.get_by_name::<i64, _>("total").unwrap(),
                row.get_by_name::<f64, _>("drift_fraction").unwrap(),
                row.get_by_name::<bool, _>("queue_parked")
                    .unwrap()
                    .unwrap(),
            )
        });
        assert_eq!(index_name, format!("{table}_idx"));
        assert_eq!(drift_threshold, 0.2);
        assert_eq!(inserted, Some(300));
        assert_eq!(total, Some(1300));
        assert!(
            drift_fraction
                .is_some_and(|f| (f - 0.230769).abs() < 1e-5)
        );
        assert!(!queue_parked);
    }

    // =========================================================================
    // Security: schedule_maintenance
    // ownership, cached_directory/read_list_heads corruption bounds,
    // chain cycle guards, index_drift/_debug_local_list_pages
    // infoleak, NaN poisoning.
    // =========================================================================

    /// Only the table owner (or a superuser)
    /// may schedule maintenance on an index — a non-owner's attempt
    /// must error. NOTE: nothing (not even a catalog probe) runs
    /// after the `PgTryBuilder` catch — see the
    /// reloption-validation tests' shared note
    /// on why (`am_local_invalid_mode_reloption_errors` et al.) — so
    /// the `SET ROLE` happens BEFORE entering the try, and the
    /// test ends right after asserting on the message.
    #[pg_test]
    fn maintenance_schedule_maintenance_requires_table_ownership() {
        install_am_opclasses();
        let table = "maint_owner_guard";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(20, 100, dim, 3);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        let role = "maint_non_owner";
        Spi::run(&format!("CREATE ROLE {role}"))
            .expect("create role");
        Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
            .expect("grant schema usage");

        Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        cubelet.schedule_maintenance ('{table}_idx')
                "#
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "a non-owner must not be able to schedule maintenance",
        );
        assert!(message.contains("must own"), "message = {message}");
    }

    /// Neither engine evaluates `ii_Predicate`
    /// anywhere, so a partial pg_cubelet index would silently behave
    /// as a full one — rejected outright at `CREATE INDEX` time.
    /// NOTE: nothing runs after the `PgTryBuilder` catch (see the
    /// note above).
    #[pg_test]
    fn am_ambuild_rejects_partial_index() {
        install_am_opclasses();
        let table = "am_partial_index_guard";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(21, 50, dim, 3);
        bulk_insert_vectors(table, &vectors);

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    CREATE INDEX {table}_idx ON {table} USING cubelet
                        (embedding vector_l2_ops) WITH (mode =
                        'local')
                    WHERE
                        id > 10
                "#
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "a partial pg_cubelet index must be rejected at CREATE \
             INDEX",
        );
        assert!(
            message.contains("partial index"),
            "message = {message}"
        );
    }

    /// `index_drift` computes straight from the
    /// metapage buffer, entirely outside SQL's own ACL machinery —
    /// without its own `SELECT`-privilege check it would leak an
    /// approximate row count/drift fraction to any caller with
    /// bare `EXECUTE` (PUBLIC by default), regardless of whether
    /// they can read the table itself. NOTE: nothing runs after
    /// the `PgTryBuilder` catch (see the note above) — the
    /// "granting SELECT then works" half is a separate test.
    #[pg_test]
    fn maintenance_index_drift_requires_select_privilege() {
        install_am_opclasses();
        let table = "maint_drift_acl_guard";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(22, 100, dim, 3);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        let role = "maint_drift_no_select";
        Spi::run(&format!("CREATE ROLE {role}"))
            .expect("create role");
        Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
            .expect("grant schema usage");
        // Deliberately no grant on `table` itself.

        Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet.index_drift ('{table}_idx')
                "#
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "index_drift must require SELECT on the underlying table",
        );
        assert!(
            message.contains("insufficient privilege"),
            "message = {message}"
        );
    }

    /// The other half of the test above: granting `SELECT` (no
    /// ownership needed) is enough for `index_drift` to succeed — a
    /// separate test/connection from the rejection case above
    /// since nothing may run after a `PgTryBuilder`-caught error
    /// in the SAME test.
    #[pg_test]
    fn maintenance_index_drift_succeeds_with_select_privilege() {
        install_am_opclasses();
        let table = "maint_drift_select_ok";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(23, 100, dim, 3);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create local pg_cubelet index");

        let role = "maint_drift_with_select";
        Spi::run(&format!("CREATE ROLE {role}"))
            .expect("create role");
        Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
            .expect("grant schema usage");
        Spi::run(&format!("GRANT SELECT ON {table} TO {role}"))
            .expect("grant select");

        Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
        let (inserted, total, drift_fraction) =
            Spi::connect(|client| {
                let mut rows = client
                    .select(
                        &format!(
                            r#"
                                SELECT
                                    *
                                FROM
                                    cubelet.index_drift (
                                        '{table}_idx')
                            "#
                        ),
                        None,
                        &[],
                    )
                    .expect(
                        "index_drift must succeed with SELECT \
                         granted",
                    );
                let row =
                    rows.next().expect("index_drift returned a row");
                (
                    row.get_by_name::<i64, _>("inserted_since_build")
                        .unwrap()
                        .unwrap(),
                    row.get_by_name::<i64, _>("total")
                        .unwrap()
                        .unwrap(),
                    row.get_by_name::<f64, _>("drift_fraction")
                        .unwrap()
                        .unwrap(),
                )
            });
        Spi::run("RESET ROLE").expect("RESET ROLE");

        assert_eq!(inserted, 0, "no post-build inserts happened");
        assert_eq!(total, 100);
        assert_eq!(drift_fraction, 0.0);
    }

    /// `_debug_local_list_pages` used to read
    /// block 0 of WHATEVER relation it was pointed at and interpret
    /// it as a metapage — for a non-pg_cubelet relation that's a
    /// plain heap page, producing an "unknown version N" error
    /// that echoed 4 raw bytes of that page back to the caller.
    /// It must now reject any non-pg_cubelet-AM
    /// relation outright, before ever reading a page.
    #[pg_test]
    fn debug_local_list_pages_rejects_non_pg_cubelet_relation() {
        let table = "debug_pages_non_pg_cubelet_guard";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY)
            "#
        ))
        .expect("create table");
        Spi::run(&format!(
            r#"
                INSERT INTO {table}
                    VALUES (1)
            "#
        ))
        .expect("insert one row");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet._debug_local_list_pages ('{table}')
                "#
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "must reject a plain (non-pg_cubelet-AM) relation",
        );
        assert!(
            message
                .contains("is not a pg_cubelet access-method index"),
            "message = {message}"
        );
    }

    /// `metapage::read`'s own defense-in-depth
    /// bound on `n_lists` (`validate_untrusted_fields`) — a corrupt
    /// on-disk value above the `n_lists` reloption's own ceiling
    /// must raise a clean "corrupt metapage" error, not silently
    /// drive a downstream allocation/loop with a bogus count.
    #[pg_test]
    fn metapage_read_rejects_corrupt_n_lists() {
        install_am_opclasses();
        let table = "metapage_corrupt_n_lists";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(83, 50, dim, 3);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 83)"
        ))
        .expect("create clustered local pg_cubelet index");

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            // Well above MAX_N_LISTS (1_000_000).
            crate::local::metapage::test_corrupt_n_lists(
                index, 5_000_000,
            );
            pg_sys::RelationClose(index);
        }

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet.index_drift ('{table}_idx')
                "#
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome
            .expect_err("a corrupt n_lists must raise a clean ERROR");
        assert!(
            message.contains("corrupt metapage"),
            "message = {message}"
        );
    }

    // ---- metapage format version (in-place upgrades) ----

    /// The format word a build of this version writes: the format in
    /// its low byte, the page layout in the next.
    fn current_format_word() -> i64 {
        i64::from(crate::local::metapage::Stored::CURRENT.word())
    }

    /// The format word `index`'s `fork` stores on disk: the page
    /// header (24 bytes), then the last word of the metapage
    /// payload, little-endian.
    fn am_format_stored(
        index: &str,
        fork: &str,
    ) -> i64 {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let at = 24 + crate::local::metapage::FORMAT_OFFSET;
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT
                    get_byte(p, {at})::bigint + (get_byte(p,
                        {})::bigint << 8) + (get_byte(p, {})::bigint
                        << 16) + (get_byte(p, {})::bigint << 24)
                FROM
                    get_raw_page ('{index}', '{fork}', 0) p
            "#,
            at + 1,
            at + 2,
            at + 3
        ))
        .expect("format word query")
        .expect("format word is not NULL")
    }

    /// `cubelet.index_format(index)` as `(format_version, readable)`.
    fn am_format_of(index: &str) -> (Option<i32>, bool) {
        let (format, readable) = Spi::get_two::<i32, bool>(&format!(
            r#"
                SELECT
                    format_version,
                    readable
                FROM
                    cubelet.index_format ('{index}')
            "#
        ))
        .expect("index_format query");
        (format, readable.expect("readable is not NULL"))
    }

    fn am_format_oid(relation: &str) -> pg_sys::Oid {
        Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{relation}'::regclass::oid
            "#
        ))
        .expect("oid query")
        .expect("oid not null")
    }

    /// Overwrites the `u32` at `offset` of `index`'s metapage payload
    /// (0: the layout tag).
    fn am_format_write(
        index: &str,
        offset: usize,
        value: u32,
    ) {
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(index));
            crate::local::metapage::test_write_u32(
                rel, offset, value,
            );
            pg_sys::RelationClose(rel);
        }
    }

    /// Stores `value` as `index`'s format word: 0 is what 0.9 wrote.
    fn am_format_set(
        index: &str,
        value: u32,
    ) {
        am_format_write(
            index,
            crate::local::metapage::FORMAT_OFFSET,
            value,
        );
    }

    /// Sets `index`'s mode byte to 1: what an index the remote engine
    /// built carries.
    fn am_format_mark_remote(index: &str) {
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(index));
            crate::local::metapage::test_write_mode(rel, 1);
            pg_sys::RelationClose(rel);
        }
    }

    /// One `ambulkdelete` pass over `index` through Postgres's own
    /// entry point (a real `VACUUM` cannot run in a test's
    /// transaction), with a callback that kills nothing.
    fn am_format_bulk_delete(
        index: &str,
        heap: &str,
    ) {
        unsafe extern "C-unwind" fn keep(
            _tid: *mut pg_sys::ItemPointerData,
            _state: *mut std::ffi::c_void,
        ) -> bool {
            false
        }
        const LOCK: pg_sys::LOCKMODE =
            pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;
        unsafe {
            let index_rel =
                pg_sys::index_open(am_format_oid(index), LOCK);
            let heap_rel =
                pg_sys::table_open(am_format_oid(heap), LOCK);
            let mut info: pg_sys::IndexVacuumInfo =
                std::mem::zeroed();
            info.index = index_rel;
            info.heaprel = heap_rel;
            info.message_level = pg_sys::DEBUG1 as i32;
            pg_sys::index_bulk_delete(
                &mut info,
                std::ptr::null_mut(),
                Some(keep),
                std::ptr::null_mut(),
            );
            pg_sys::table_close(heap_rel, LOCK);
            pg_sys::index_close(index_rel, LOCK);
        }
    }

    /// A 300-row clustered native index (`small_n_threshold = 10`:
    /// IVF lists exist), plain or with a `tenant` filter column;
    /// returns the vectors.
    fn am_format_native(
        table: &str,
        filtered: bool,
    ) -> Vec<Vec<f32>> {
        install_am_opclasses();
        let (dim, n) = (4, 300);
        let tenant = if filtered {
            ", tenant int4"
        } else {
            ""
        };
        Spi::run(&format!(
            "CREATE TABLE {table} (id bigint PRIMARY KEY, embedding \
             vector({dim}){tenant})"
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(91, n, dim, 6);
        if filtered {
            bulk_insert_vectors_with_tenant(table, &vectors, |i| {
                (i % 5).to_string()
            });
        } else {
            bulk_insert_vectors(table, &vectors);
        }
        let key = if filtered {
            ", tenant"
        } else {
            ""
        };
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops{key}) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 91)"
        ))
        .expect("create native pg_cubelet index");
        vectors
    }

    /// An index built by this release carries format 3: plain (v2
    /// layout), filtered (v3 layout), and the init fork of an
    /// unlogged one.
    #[pg_test]
    fn am_format_fresh_indexes_report_3() {
        for (table, filtered) in
            [("am_fmt_plain", false), ("am_fmt_filtered", true)]
        {
            am_format_native(table, filtered);
            let index = format!("{table}_idx");
            assert_eq!(
                am_format_of(&index),
                (Some(3), true),
                "{table}"
            );
            assert_eq!(
                am_format_stored(&index, "main"),
                current_format_word(),
                "{table}"
            );
        }

        install_am_opclasses();
        Spi::run(
            r#"
                CREATE UNLOGGED TABLE am_fmt_unlogged (
                    id bigint PRIMARY KEY,
                    embedding vector (4))
            "#,
        )
        .expect("create unlogged table");
        Spi::run(
            "CREATE INDEX am_fmt_unlogged_idx ON am_fmt_unlogged \
             USING cubelet (embedding vector_l2_ops) WITH (mode = \
             'local')",
        )
        .expect("create unlogged index");
        assert_eq!(
            am_format_stored("am_fmt_unlogged_idx", "init"),
            current_format_word()
        );
    }

    /// A 0.9 page has zero in the format word: it reads as format 1,
    /// and a native index of that format is refused (its codes
    /// are the old sketch). REINDEX stamps the new format.
    #[pg_test]
    fn am_format_zero_is_format_1_and_a_native_one_is_refused() {
        use crate::local::metapage::FORMAT_OFFSET;
        for (table, filtered) in
            [("am_fmt_zero", false), ("am_fmt_zero_f", true)]
        {
            let vectors = am_format_native(table, filtered);
            let index = format!("{table}_idx");
            let query = &vectors[7];

            // An insert bumps the counter in place, without touching
            // the word.
            let extra = vector_literal(&vectors[0]);
            let tenant = if filtered {
                ", 1"
            } else {
                ""
            };
            let columns = if filtered {
                ", tenant"
            } else {
                ""
            };
            Spi::run(&format!(
                r#"
                    INSERT INTO {table} (id, embedding{columns})
                        VALUES (9000, '{extra}'::vector{tenant})
                "#
            ))
            .expect("insert into a format-3 index");
            am_format_bulk_delete(&index, table);
            let before = nearest_ids(table, query, 10, false);
            assert!(!before.is_empty(), "{table}");

            am_format_set(&index, 0);
            assert_eq!(
                am_format_of(&index),
                (Some(1), false),
                "{table}: zero reads as 1, and a native index of \
                 format 1 is not readable"
            );
            assert_eq!(
                am_format_stored(&index, "main"),
                0,
                "{table}"
            );
            // An explicit 1 is the same layout.
            am_format_write(&index, FORMAT_OFFSET, 1);
            assert_eq!(
                am_format_of(&index),
                (Some(1), false),
                "{table}"
            );

            let named = format!(
                "pg_cubelet index '{index}' has format version 1"
            );
            Spi::run("SET enable_seqscan = OFF")
                .expect("force the index");
            let error = sql_error(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '{}'::vector
                    LIMIT 3
                "#,
                vector_literal(query)
            ));
            Spi::run("SET enable_seqscan = on")
                .expect("restore enable_seqscan");
            assert_sql_error(
                &error,
                "55000",
                &[&named, "this build reads", "REINDEX it"],
            );

            Spi::run(&format!("REINDEX INDEX {index}"))
                .expect("REINDEX");
            assert_eq!(
                am_format_of(&index),
                (Some(3), true),
                "{table}"
            );
            assert_eq!(
                am_format_stored(&index, "main"),
                current_format_word(),
                "{table}"
            );
            assert_eq!(
                nearest_ids(table, query, 10, false),
                before,
                "{table}: scan"
            );
        }
    }

    /// A newer format (4) is refused on scan, insert, vacuum and the
    /// drift readers with 55000 and the REINDEX hint,
    /// `index_format` still reports it, and REINDEX repairs the
    /// index.
    #[pg_test]
    fn am_format_newer_native_index_is_refused_until_reindex() {
        let table = "am_fmt_newer";
        let vectors = am_format_native(table, false);
        let index = format!("{table}_idx");
        let query = vector_literal(&vectors[7]);
        let before = nearest_ids(table, &vectors[7], 10, false);
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}')
            "#
        ))
        .expect("schedule maintenance");

        am_format_set(&index, 4);
        assert_eq!(am_format_of(&index), (Some(4), false));

        let named = format!(
            "pg_cubelet index '{index}' has format version 4"
        );
        let refused = |error: SqlError| {
            assert_sql_error(
                &error,
                "55000",
                &[&named, "reads up to 3", "REINDEX it"],
            );
        };
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        refused(sql_error(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{query}'::vector
                LIMIT 3
            "#
        )));
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        refused(sql_error(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9000, '{query}'::vector)
            "#
        )));
        refused(error_of(|| am_format_bulk_delete(&index, table)));
        refused(sql_error(&format!(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_drift ('{index}')
            "#
        )));
        refused(sql_error(
            r#"
                SELECT
                    *
                FROM
                    cubelet.maintenance_status ()
            "#,
        ));

        Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
        assert_eq!(am_format_of(&index), (Some(3), true));
        assert_eq!(
            nearest_ids(table, &vectors[7], 10, false),
            before
        );
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9000, '{query}'::vector)
            "#
        ))
        .expect("insert after REINDEX");
    }

    /// `index_format` takes a pg_cubelet index only, and reports a
    /// block 0 it does not know as NULL.
    #[pg_test]
    fn am_format_index_format_rejects_other_relations_and_unknown_pages()
     {
        am_format_native("am_fmt_misc", false);
        for relation in ["am_fmt_misc", "am_fmt_misc_pkey"] {
            let error = sql_error(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet.index_format ('{relation}')
                "#
            ));
            assert!(
                error.message.contains(relation)
                    && error.message.contains(
                        "is not a pg_cubelet access-method index"
                    ),
                "{error:?}"
            );
        }
        am_format_write("am_fmt_misc_idx", 0, 99);
        assert_eq!(am_format_of("am_fmt_misc_idx"), (None, false));
    }

    /// `cached_directory`'s own per-page bound
    /// — a directory page whose on-page `n_entries` header claims
    /// more entries than could ever physically fit must raise a
    /// clean "corrupt" ERROR instead of copying past the page (or
    /// the destination allocation)'s bounds.
    #[pg_test]
    fn scan_cached_directory_rejects_oversized_n_entries() {
        install_am_opclasses();
        let table = "scan_dir_corrupt_n_entries";
        let dim = 4;
        let n = 300;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(81, n, dim, 5);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 81)"
        ))
        .expect("create clustered local pg_cubelet index");

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(!meta.is_flat, "fixture sanity: clustered build");
            crate::local::scan::test_corrupt_directory_n_entries(
                index,
                meta.centroid_dir_start,
                u32::MAX / 2,
            );
            pg_sys::RelationClose(index);
        }

        Spi::run("SET enable_seqscan = OFF")
            .expect("disable seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("enable pg_cubelet am");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '[0.1,0.2,0.3,0.4]'::vector
                    LIMIT 5
                "#
            ))
            .expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "an oversized n_entries must raise a clean ERROR, not \
             crash",
        );
        assert!(message.contains("corrupt"), "message = {message}");
    }

    /// The filter-stats page's bound: a header claiming more entries
    /// than the writer ever stores must raise a clean "corrupt"
    /// ERROR on a filtered scan, not size an allocation from it
    /// (which aborts the backend where the OS refuses it).
    #[pg_test]
    fn scan_filter_stats_page_rejects_an_oversized_n_entries() {
        install_am_opclasses();
        let table = "scan_stats_corrupt_n_entries";
        let (dim, n, n_tenants) = (4, 600, 5);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(82, n, dim, n_tenants);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 10, seed = 82)"
        ))
        .expect("create filtered clustered local index");

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(!meta.is_flat, "fixture sanity: clustered build");
            assert_ne!(
                meta.stats_start,
                crate::local::metapage::INVALID_BLOCK,
                "fixture sanity: a filtered index has a stats page"
            );
            crate::local::stats::test_corrupt_n_entries(
                index,
                meta.stats_start,
                u32::MAX,
            );
            pg_sys::RelationClose(index);
        }

        Spi::run("SET enable_seqscan = OFF")
            .expect("disable seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("enable pg_cubelet am");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    WHERE
                        tenant = 3
                    ORDER BY
                        embedding <-> '[0.1,0.2,0.3,0.4]'::vector
                    LIMIT 5
                "#
            ))
            .expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "an oversized n_entries must raise a clean ERROR",
        );
        assert!(
            message.contains("corrupt stats page")
                && message.contains("exceeds"),
            "message = {message}"
        );
    }

    /// A cyclic list-page chain (crafted by
    /// pointing a single-page list's `next_block` back at itself)
    /// must raise a clean ERROR naming the corruption, never hang
    /// the backend.
    #[pg_test]
    fn scan_list_chain_cycle_errors_cleanly_not_hang() {
        install_am_opclasses();
        let table = "scan_list_cycle_guard";
        let dim = 4;
        let n = 300;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(84, n, dim, 5);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 84, n_lists = 1)"
        ))
        .expect(
            "create single-list clustered local pg_cubelet index",
        );

        let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
            r#"
                SELECT
                    '{table}_idx'::regclass::oid
            "#
        ))
        .expect("index oid query")
        .expect("index oid not null");
        unsafe {
            let index = pg_sys::RelationIdGetRelation(index_oid);
            let meta = crate::local::metapage::read(index);
            assert!(!meta.is_flat, "fixture sanity: clustered build");
            let heads =
                crate::local::vacuum::read_list_heads(index, &meta);
            let head = heads[0];
            assert_ne!(
                head,
                crate::local::metapage::INVALID_BLOCK,
                "fixture sanity: the single list must have records"
            );
            // Self-loop: the list's own (only) page points its
            // `next_block` back at itself.
            crate::local::vacuum::test_set_next_block(
                index, head, head,
            );
            pg_sys::RelationClose(index);
        }

        Spi::run("SET enable_seqscan = OFF")
            .expect("disable seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("enable pg_cubelet am");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <-> '[0.1,0.2,0.3,0.4]'::vector
                    LIMIT 5
                "#
            ))
            .expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError (or hang)",
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "a cyclic list-page chain must raise a clean ERROR, not \
             hang",
        );
        assert!(
            message.to_lowercase().contains("cyclic")
                || message.to_lowercase().contains("corrupt"),
            "message = {message}"
        );
    }

    /// The BUILD/INSERT-path completion of the scan-path fix: a
    /// stored vector whose finite,
    /// pgvector-accepted 1e20-magnitude components overflow to Inf
    /// inside our own arithmetic (cosine: `Inf/Inf = NaN` in the
    /// similarity) must abort neither the clustered `CREATE
    /// INDEX` (k-means/final-assign `nearest_centroid`) nor a
    /// later `INSERT`'s nearest-centroid append —
    /// both used `partial_cmp().expect("NaN distance")` before this
    /// fix.
    #[pg_test]
    fn am_local_build_and_insert_tolerate_inf_overflow_vectors() {
        install_am_opclasses();
        let table = "am_nan_build";
        let dim = 4;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(23, 200, dim, 4);
        bulk_insert_vectors(table, &vectors);
        // The poison row: finite f32 components whose squared
        // magnitude overflows f32 (1e20^2 = 1e40 > f32::MAX)
        // — same vector class as the query-side test.
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9001, '[1e20,1e20,1e20,1e20]')
            "#
        ))
        .expect("insert overflow row");

        // Clustered COSINE build: final assign runs nearest_centroid
        // over EVERY row, the poison one included — panicked
        // pre-fix.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_cosine_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 23)"
        ))
        .expect(
            "clustered build over an Inf-overflow row must not panic",
        );

        // Insert path: aminsert's own nearest-centroid append on
        // another poison row — panic-free too.
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9002, '[-1e20,1e20,-1e20,1e20]')
            "#
        ))
        .expect("aminsert of an Inf-overflow row must not panic");

        // The index still answers a normal query.
        Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
        let n: i64 = Spi::get_one(&format!(
            r#"
                SELECT
                    count(*)
                FROM (
                    SELECT
                        id
                    FROM
                        {table}
                    ORDER BY
                        embedding <=> '{}'::vector
                    LIMIT 10) s
            "#,
            vector_literal(&vectors[0])
        ))
        .expect("post-build scan")
        .expect("count NOT NULL");
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
        assert_eq!(
            n, 10,
            "the index must still serve normal queries"
        );
    }

    /// A query vector engineered so the
    /// calibrated-Hamming distance ESTIMATE overflows to `Infinity -
    /// Infinity` (NaN) for essentially every candidate must never
    /// abort the scan — `total_cmp` (not
    /// `partial_cmp().expect(...)`) sorts a NaN candidate to
    /// the "worse" end instead of panicking mid-sort/mid-selection.
    #[pg_test]
    fn scan_nan_estimated_distance_never_errors_the_scan() {
        install_am_opclasses();
        let table = "scan_nan_guard";
        let dim = 4;
        let n = 300;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(85, n, dim, 5);
        bulk_insert_vectors(table, &vectors);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 10, seed = 85)"
        ))
        .expect("create clustered local pg_cubelet index");

        Spi::run("SET enable_seqscan = OFF")
            .expect("disable seqscan");
        Spi::run("SET cubelet.am_enabled = on")
            .expect("enable pg_cubelet am");

        // `1e20` is a perfectly valid (finite) `f32` component
        // pgvector itself accepts — the overflow to
        // `Infinity` (and, downstream in `estimate_distance`'
        // s `Infinity - Infinity` L2 formula, to NaN) happens
        // entirely inside pg_cubelet's own arithmetic, on ordinary
        // SQL input, no page corruption needed.
        let ids: Vec<i64> = Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                id
                            FROM
                                {table}
                            ORDER BY
                                embedding <-> '[1e20,0,0,0]'::vector
                            LIMIT 5
                        "#
                    ),
                    None,
                    &[],
                )
                .expect(
                    "a NaN-inducing query must not error the scan",
                )
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        assert!(
            !ids.is_empty(),
            "must still return some rows, not zero"
        );
    }

    // =========================================================================
    // Mode-aware amcostestimate (`local/cost.rs`) — the crutch
    // removal. These are the two planner-behavior assertions:
    // a realistic clustered local index wins at enable_seqscan = ON
    // (no crutch), and a tiny (flat) table still seqscans — correct
    // behavior.
    // =========================================================================

    /// Inserts `n` rows of random `dim`-d vectors via one SQL
    /// statement — `random()` is volatile, so the inner per-row
    /// subquery re-evaluates per outer row rather than being
    /// hoisted. Planner tests only need plausible data shape, not
    /// deterministic recall.
    fn insert_random_vectors(
        table: &str,
        n: usize,
        dim: usize,
    ) {
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                SELECT
                    i,
                    ('[' || (
                            SELECT
                                string_agg(random()::text, ',')
                            FROM
                                generate_series(1, {dim})) ||
                                    ']')::vector
                FROM
                    generate_series(1, {n}) AS i
            "#
        ))
        .expect("insert random vectors");
    }

    /// The costing headline: on a realistic clustered table, the
    /// planner picks the local pg_cubelet index at
    /// `enable_seqscan = on` — the `enable_seqscan = off` crutch
    /// every earlier local test needed is gone for this plan
    /// shape. 50k x 16d with a modest rescore pool
    /// (rescore_multiplier = 2 -> pool 200): the index's dominant
    /// cost term (Mackert-Lohman-priced random fetches for the
    /// pool) sits well under the 50k-row seqscan + top-N sort
    /// estimate.
    #[pg_test]
    fn am_costestimate_planner_picks_clustered_local_index_at_enable_seqscan_on()
     {
        install_am_opclasses();
        let table = "am_cost_realistic";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (16))
            "#
        ))
        .expect("create table");
        insert_random_vectors(table, 50_000, 16);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 1000, rescore_multiplier = 2)"
        ))
        .expect("create clustered local index");
        Spi::run(&format!("ANALYZE {table}")).expect("analyze");

        // Deliberately NO `SET enable_seqscan = off` anywhere in this
        // test.
        let explain = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '[{}]'::vector
                LIMIT 10
            "#,
            vec!["0.5"; 16].join(",")
        );
        let plan = explain_lines(&explain).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "the planner must pick the clustered local index \
             without the enable_seqscan crutch: {plan}"
        );
        assert!(
            !plan.contains("Seq Scan"),
            "no seqscan should appear in the winning plan: {plan}"
        );

        // The estimate prices the first batch, which is all a `LIMIT
        // 10` asks for, and does not read
        // `cubelet.iterative_scan`: pin that, so the `auto` default
        // cannot move a plan or its costs.
        set_iterative_scan("off");
        assert_eq!(
            explain_lines(&explain).join("\n"),
            plan,
            "the plan of a LIMIT 10 does not depend on \
             cubelet.iterative_scan"
        );
    }

    /// The other half of the same contract: a tiny (flat/small-N
    /// bootstrap) table keeps seqscanning at `enable_seqscan =
    /// on` — the flat scan duplicates the seqscan's own work with
    /// no early-exit advantage, so the correct plan is the
    /// seqscan, and `local::cost` prices the flat path above it
    /// by construction.
    #[pg_test]
    fn am_costestimate_seqscan_still_wins_on_a_tiny_flat_table() {
        install_am_opclasses();
        let table = "am_cost_tiny";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (16))
            "#
        ))
        .expect("create table");
        insert_random_vectors(table, 500, 16);
        // Default small_n_threshold (10_000) -> 500 rows build FLAT.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("create flat local index");
        Spi::run(&format!("ANALYZE {table}")).expect("analyze");

        let plan = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '[{}]'::vector
                LIMIT 10
            "#,
            vec!["0.5"; 16].join(",")
        ))
        .join("\n");
        assert!(
            plan.contains("Seq Scan"),
            "a tiny flat table must still seqscan at enable_seqscan \
             = on: {plan}"
        );
        assert!(
            !plan.contains(&format!("{table}_idx")),
            "the flat index must not win the tiny-table cost \
             comparison: {plan}"
        );
    }

    /// `(startup, total)` cost of the plan's index scan node
    /// (`EXPLAIN`'s `cost=a..b`).
    fn index_scan_cost(plan: &[String]) -> (f64, f64) {
        let line = plan
            .iter()
            .find(|line| line.contains("Index Scan using"))
            .unwrap_or_else(|| panic!("no index scan in {plan:?}"));
        let costs = line
            .split("cost=")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .expect("a cost= in the plan line");
        let (startup, total) =
            costs.split_once("..").expect("startup..total");
        (
            startup.parse().expect("startup cost"),
            total.parse().expect("total cost"),
        )
    }

    /// The mode-H price of a pushed key: it rescores the 0.9.0 pool
    /// (1,000 rows) and probes the ramped lists, not the index's
    /// calibrated pair, and the estimate prices that: the index scan
    /// of the keyed query starts later than the unfiltered one's on
    /// the same index.
    #[pg_test]
    fn am_costestimate_prices_a_pushed_key_scan_at_the_pool_and_lists_it_will_use()
     {
        install_am_opclasses();
        let table = "am_cost_pushed";
        let (n, dim, n_tenants) = (6_000, 16, 50);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(311, n, dim, 20);
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % n_tenants).to_string()
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 100, seed = 311)"
        ))
        .expect("create filtered native index");
        Spi::run(&format!("ANALYZE {table}")).expect("analyze");

        let meta = index_meta(&format!("{table}_idx"));
        assert!(
            meta.default_pool()
                < crate::local::options::FALLBACK_POOL,
            "premise: the calibrated pool ({}) is below the 0.9.0 \
             pool a pushed key keeps",
            meta.default_pool()
        );

        Spi::run("SET enable_seqscan = OFF")
            .expect("index plans only");
        Spi::run("SET cubelet.mode_l_threshold = 0.01")
            .expect("the 2 % key runs in mode H");
        let q = vector_literal(&vectors[7]);
        let plain = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{q}'::vector
                LIMIT 10
            "#
        ));
        let keyed = explain_lines(&format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    tenant = 7
                ORDER BY
                    embedding <-> '{q}'::vector
                LIMIT 10
            "#
        ));
        assert!(
            keyed.join("\n").contains("Index Cond"),
            "the key must be pushed into the index scan: {keyed:?}"
        );
        // Only the startup compares: the total also carries the
        // planner's heap charge, which now scales with the
        // key's estimated selectivity (2 % here) and so can fall
        // below the unfiltered scan's.
        let ((plain_startup, _), (keyed_startup, _)) =
            (index_scan_cost(&plain), index_scan_cost(&keyed));
        assert!(
            keyed_startup > plain_startup,
            "a pushed key scans a larger pool over more lists: \
             keyed {keyed_startup}, unfiltered {plain_startup}"
        );
    }

    /// A constant key is priced by the mode its sketch estimate
    /// routes it to: a mode-L key matching 2.5 % of the rows
    /// rescores all of them and loses to the sequential scan, a
    /// common key (mode H) keeps the index, and a generic plan's
    /// `Param`, which the planner cannot see, keeps the key-blind
    /// price and the index.
    #[pg_test]
    fn am_costestimate_prices_a_constant_key_by_its_selectivity() {
        install_am_opclasses();
        let table = "am_cost_selectivity";
        let (n, dim) = (100_000, 16);
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}),
                    tenant int8)
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(57, n, dim, 40);
        // Tenant 0: 50 %, tenant 1: 2.5 %, the rest over 400 tenants.
        bulk_insert_vectors_with_tenant(table, &vectors, |i| match i
            % 1000
        {
            0..500 => "0".to_string(),
            500..525 => "1".to_string(),
            _ => (2 + i % 400).to_string(),
        });
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', small_n_threshold = 1000, rescore_multiplier \
             = 2, seed = 57)"
        ))
        .expect("create filtered native index");
        Spi::run(&format!("ANALYZE {table}")).expect("analyze");
        Spi::run("SET cubelet.mode_l_threshold = 0.03")
            .expect("2.5 % routes to mode L");

        let q = vector_literal(&vectors[7]);
        let plan = |tenant: &str| {
            explain_lines(&format!(
                r#"
                    SELECT
                        id
                    FROM
                        {table}
                    WHERE
                        tenant = {tenant}
                    ORDER BY
                        embedding <-> '{q}'::vector
                    LIMIT 10
                "#
            ))
            .join("\n")
        };
        let index = format!("{table}_idx");
        let common = plan("0");
        assert!(
            common.contains(&index),
            "a common key keeps the index: {common}"
        );
        let many = plan("1");
        assert!(
            many.contains("Seq Scan") && !many.contains(&index),
            "a mode-L key of 2,500 rows rescores them all: the \
             seqscan is cheaper: {many}"
        );

        Spi::run("SET plan_cache_mode = force_generic_plan")
            .expect("keep the parameter");
        Spi::run(&format!(
            r#"
                PREPARE am_cost_selectivity_q (int8) AS
                SELECT
                    id
                FROM
                    {table}
                WHERE
                    tenant = $1
                ORDER BY
                    embedding <-> '{q}'::vector
                LIMIT 10
            "#
        ))
        .expect("prepare");
        let generic =
            explain_lines("EXECUTE am_cost_selectivity_q (1)")
                .join("\n");
        assert!(
            generic.contains(&index),
            "a Param key keeps the key-blind price: {generic}"
        );
        Spi::run("DEALLOCATE am_cost_selectivity_q")
            .expect("deallocate");
    }

    // ---- C7 parbuild: cubelet.build_parallelism
    // (local::kmeans/local::build) ----

    #[pg_test]
    fn build_parallelism_guc_defaults_to_auto() {
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.build_parallelism")
                .expect("SHOW cubelet.build_parallelism"),
            Some("-1".to_string()),
            "the compiled-in boot value is the auto sentinel — \
             options::build_parallelism resolves -1 to min(8, \
             cores/2) lazily, it never writes a resolved value back \
             into the GUC"
        );
    }

    #[pg_test]
    fn build_parallelism_guc_rejects_out_of_range_values() {
        for bad in ["-2", "1025"] {
            let outcome: Result<(), String> =
                PgTryBuilder::new(|| {
                    Spi::run(&format!(
                        "SET cubelet.build_parallelism = {bad}"
                    ))
                    .expect("should raise ERROR");
                    Ok(())
                })
                .catch_others(|caught| Err(error_message(caught)))
                .execute();
            let message = outcome.expect_err(&format!(
                "build_parallelism = {bad} must be rejected"
            ));
            assert!(
                message.contains("out of range")
                    || message.contains("outside the valid range"),
                "message = {message}"
            );
        }
    }

    /// **THE determinism proof for `cubelet.build_parallelism`
    /// (parbuild spec).** The SAME heap data — one table, `DROP
    /// INDEX` + rebuild in place so heap TIDs can never be a
    /// source of difference — indexed three times under the SAME
    /// seed but different `cubelet.build_ parallelism` settings
    /// (`0` = serial fallback, `2`, `4`), must produce
    /// BYTE-IDENTICAL index pages: `local::kmeans`'s chunked
    /// reduction and `local::build`'s parallel row-assignment
    /// pass are both required to be invariant under worker count
    /// (their own rustdocs). Compares every page's CONTENT —
    /// bytes 25.. in 1-indexed `substring` terms, i.e.
    /// skipping the standard 24-byte Postgres page header — rather
    /// than the raw page: `pd_lsn`/`pd_checksum` legitimately
    /// differ between separate `CREATE INDEX` WAL sequences even
    /// when the indexed content itself is identical (the same
    /// offset-24 convention `am_local_bad_
    /// k_bits_reloption_errors`'s neighbor test uses elsewhere in
    /// this file), so comparing raw header bytes would
    /// manufacture a false failure.
    #[pg_test]
    fn am_local_build_parallelism_is_byte_identical_to_serial() {
        install_am_opclasses();
        let table = "am_parbuild_determinism";
        let dim = 48;
        let n = 12_000;
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(4242, n, dim, 37);
        bulk_insert_vectors(table, &vectors);
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");

        let blocks = |index: &str| -> i64 {
            Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        pg_relation_size('{index}') / 8192
                "#
            ))
            .expect("size query")
            .expect("not null")
        };
        let content_digest = |index: &str, nblocks: i64| -> String {
            Spi::get_one::<String>(&format!(
                r#"
                    SELECT
                        md5(string_agg(substring(get_raw_page (
                            '{index}', b::int), 25), '' ORDER BY b))
                    FROM
                        generate_series(0, {nblocks} - 1) AS b
                "#
            ))
            .expect("digest query")
            .expect("digest NOT NULL")
        };

        let index = format!("{table}_idx");
        // n_lists pinned (not left auto) so every build below
        // clusters into the exact same number of lists
        // regardless of parallelism — n_lists's own default
        // is a pure function of row count anyway, but pinning
        // it keeps this test's intent (parallelism is the ONLY
        // variable across builds) explicit.
        let create_index_sql = format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 909, n_lists = 41)"
        );

        let mut digests = Vec::new();
        // `1` included: one scoped worker thread is
        // its own code path (the parallel harness with a single chunk
        // owner, distinct from `0`'s serial fallback that
        // never spawns at all) and must land byte-identical
        // too.
        for (i, parallelism) in [0, 1, 2, 4].into_iter().enumerate() {
            Spi::run(&format!(
                "SET cubelet.build_parallelism = {parallelism}"
            ))
            .expect("set build_parallelism");
            if i > 0 {
                Spi::run(&format!("DROP INDEX {index}"))
                    .expect("drop index for rebuild");
            }
            Spi::run(&create_index_sql).expect("build index");
            let nblocks = blocks(&index);
            digests.push((
                parallelism,
                nblocks,
                content_digest(&index, nblocks),
            ));
        }
        Spi::run("RESET cubelet.build_parallelism")
            .expect("restore default");

        let (_, serial_blocks, serial_digest) = &digests[0];
        for (parallelism, nblocks, digest) in &digests[1..] {
            assert_eq!(
                nblocks, serial_blocks,
                "build_parallelism={parallelism} laid out a \
                 different page count than serial"
            );
            assert_eq!(
                digest, serial_digest,
                "build_parallelism={parallelism} must produce \
                 byte-identical index pages to the serial \
                 (build_parallelism=0) build of the same (seed, \
                 data)"
            );
        }
    }

    /// Cheaper companion to the byte-identical-pages proof above: the
    /// parallel build must still be a CORRECT index, not merely a
    /// deterministic one — same recall bar as
    /// `am_local_build_and_scan_ recall_smoke`, built at
    /// `cubelet.build_parallelism = 4` explicitly (rather than
    /// whatever this machine's `auto` resolves to) so the
    /// parallel code path is what's actually under test regardless of
    /// core count.
    #[pg_test]
    fn am_local_parallel_build_recall_smoke() {
        install_am_opclasses();
        let table = "am_parbuild_recall_smoke";
        let dim = 64;
        let n = 10_000;

        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let vectors =
            deterministic_clustered_vectors(4343, n, dim, 20);
        bulk_insert_vectors(table, &vectors);

        Spi::run("SET cubelet.build_parallelism = 4")
            .expect("force parallel build");
        // See `am_local_build_and_scan_recall_smoke`: tight clusters
        // need the 0.9.0 pool.
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', seed = \
             43, rescore_multiplier = 10)"
        ))
        .expect("create local pg_cubelet index");
        Spi::run("RESET cubelet.build_parallelism")
            .expect("restore default");

        let num_queries = 20;
        let mut total_recall = 0.0;
        for qi in 0..num_queries {
            let query = &vectors[qi * (n / num_queries)];
            let exact: std::collections::HashSet<i64> =
                nearest_ids(table, query, 10, true)
                    .into_iter()
                    .collect();
            let approx: std::collections::HashSet<i64> =
                nearest_ids(table, query, 10, false)
                    .into_iter()
                    .collect();
            let hits = exact.intersection(&approx).count();
            total_recall += hits as f64 / 10.0;
        }
        let mean_recall = total_recall / num_queries as f64;
        assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
    }

    /// Reads `table`'s `col` for the row with this `id`, as
    /// `Some(values)` or `None` if the column is `NULL`.
    fn vector_of(
        table: &str,
        id: i64,
        col: &str,
    ) -> Option<Vec<f32>> {
        Spi::get_one_with_args::<Vec<Option<f32>>>(
            &format!(
                r#"
                    SELECT
                        {col}::real[]
                    FROM
                        {table}
                    WHERE
                        id = $1
                "#
            ),
            &[id.into()],
        )
        .expect("select vector")
        .map(|v| {
            v.into_iter()
                .map(|x| x.expect("vector element unexpectedly NULL"))
                .collect()
        })
    }

    // ---- opclasses: restore order, repeated installs ----

    /// `pg_restore` creates `pg_cubelet` before `vector`: the
    /// opclasses must appear when `vector` arrives, or the dump's
    /// `CREATE INDEX ... USING cubelet (embedding vector_cosine_ops)`
    /// fails. They belong to the extension, so a dump leaves them out
    /// and the next restore creates them again instead of meeting
    /// them twice.
    #[pg_test]
    fn opclasses_appear_when_vector_is_created_after_pg_cubelet() {
        run_sql("DROP EXTENSION IF EXISTS vector CASCADE");
        run_sql("CREATE EXTENSION vector");

        run_sql(
            r#"
                CREATE TABLE part_c7_restore (
                    id bigint PRIMARY KEY,
                    tenant_id bigint NOT NULL,
                    embedding vector (2))
            "#,
        );
        for opclass in
            ["vector_cosine_ops", "vector_l2_ops", "vector_ip_ops"]
        {
            run_sql(&format!(
                "CREATE INDEX ON part_c7_restore USING cubelet \
                 (embedding {opclass}, tenant_id)"
            ));
        }
        let loose = Spi::get_one::<i64>(
            r#"
                SELECT
                    count(*)
                FROM
                    pg_opclass c
                    JOIN pg_am a ON a.oid = c.opcmethod
                WHERE
                    a.amname = 'cubelet'
                    AND NOT EXISTS (
                        SELECT
                            1
                        FROM
                            pg_depend d
                        WHERE
                            d.classid = 'pg_opclass'::regclass
                            AND d.objid = c.oid
                            AND d.deptype = 'e')
            "#,
        );
        assert_eq!(
            loose,
            Ok(Some(0)),
            "an opclass outside the extension would be dumped"
        );
    }

    /// The manual remedy can run again: only what is missing is
    /// created.
    #[pg_test]
    fn install_opclasses_runs_twice() {
        create_extension_vector();
        // Every cubelet opclass and opfamily by OID, schema and name:
        // a drop and re-create, or a copy in another schema,
        // changes it.
        let catalog = || {
            Spi::get_one::<String>(
                r#"
                    SELECT
                        string_agg(k, ',' ORDER BY k)
                    FROM (
                        SELECT
                            format('c:%s:%s.%s', c.oid,
                                c.opcnamespace::regnamespace,
                                c.opcname) AS k
                        FROM
                            pg_opclass c
                            JOIN pg_am a ON a.oid = c.opcmethod
                        WHERE
                            a.amname = 'cubelet'
                        UNION ALL
                        SELECT
                            format('f:%s:%s.%s', f.oid,
                                f.opfnamespace::regnamespace,
                                f.opfname)
                        FROM
                            pg_opfamily f
                            JOIN pg_am a ON a.oid = f.opfmethod
                        WHERE
                            a.amname = 'cubelet') s
                "#,
            )
            .expect("read the cubelet opclasses")
            .unwrap_or_default()
        };
        // `CREATE EXTENSION vector` installed them already: take one
        // away so the first run has something to create.
        let has_l2_opclass = |catalog: &str| {
            catalog.split(',').any(|k| {
                k.starts_with("c:") && k.ends_with(".vector_l2_ops")
            })
        };
        let before = catalog();
        run_sql(
            r#"
                ALTER EXTENSION pg_cubelet
                    DROP OPERATOR CLASS vector_l2_ops
                        USING cubelet
            "#,
        );
        run_sql(
            r#"
                DROP OPERATOR CLASS vector_l2_ops
                    USING cubelet
            "#,
        );
        assert!(!has_l2_opclass(&catalog()), "dropped");

        run_sql(
            r#"
                SELECT
                    cubelet._install_opclasses ()
            "#,
        );
        let once = catalog();
        assert!(has_l2_opclass(&once), "re-created: {once}");
        assert_ne!(once, before, "re-created under a new OID");
        run_sql(
            r#"
                SELECT
                    cubelet._install_opclasses ()
            "#,
        );
        assert_eq!(
            catalog(),
            once,
            "the second run must create nothing"
        );
    }

    // =========================================================================
    // RaBitQ quantiser: recall, on-disk codes and format refusal. The
    // math these pin lives in `local::{rotation, rabitq,
    // kernel}`, the f64 oracle in `local::testkit`.
    // =========================================================================

    use crate::local::testkit as tk;

    #[derive(Clone, Copy)]
    struct RqMetric {
        local: crate::local::metric::Metric,
        op: &'static str,
        opclass: &'static str,
    }

    const RQ_L2: RqMetric = RqMetric {
        local: crate::local::metric::Metric::L2,
        op: "<->",
        opclass: "vector_l2_ops",
    };
    const RQ_COSINE: RqMetric = RqMetric {
        local: crate::local::metric::Metric::Cosine,
        op: "<=>",
        opclass: "vector_cosine_ops",
    };
    const RQ_IP: RqMetric = RqMetric {
        local: crate::local::metric::Metric::Ip,
        op: "<#>",
        opclass: "vector_ip_ops",
    };

    fn rq_literal(v: &[f32]) -> String {
        let parts: Vec<String> =
            v.iter().map(f32::to_string).collect();
        format!("[{}]", parts.join(","))
    }

    /// `PLAIN` keeps a 768-d row inline: the exact seqscan oracle
    /// then reads the heap, not TOAST.
    fn rq_table(
        table: &str,
        dim: usize,
        extra_columns: &str,
    ) {
        install_am_opclasses();
        Spi::run(&format!(
            "CREATE TABLE {table} (id bigint PRIMARY KEY, embedding \
             vector({dim}){extra_columns})"
        ))
        .expect("create table");
        Spi::run(&format!(
            r#"
                ALTER TABLE {table}
                    ALTER COLUMN embedding SET STORAGE PLAIN
            "#
        ))
        .expect("keep vectors inline");
    }

    /// Ids are `first_id..`; `tenant(id)` fills the `tenant` column
    /// when the table has one.
    fn rq_load(
        table: &str,
        first_id: i64,
        vectors: &[Vec<f32>],
        tenant: Option<&dyn Fn(i64) -> i64>,
    ) {
        const CHUNK: usize = 250;
        let columns = if tenant.is_some() {
            ", tenant"
        } else {
            ""
        };
        for (chunk_no, chunk) in vectors.chunks(CHUNK).enumerate() {
            let mut sql = format!(
                "INSERT INTO {table} (id, embedding{columns}) \
                 VALUES "
            );
            for (i, v) in chunk.iter().enumerate() {
                let id = first_id + (chunk_no * CHUNK + i) as i64;
                if i > 0 {
                    sql.push(',');
                }
                sql.push_str(&format!(
                    "({id}, '{}'::vector",
                    rq_literal(v)
                ));
                if let Some(tenant) = tenant {
                    sql.push_str(&format!(", {}", tenant(id)));
                }
                sql.push(')');
            }
            Spi::run(&sql).expect("load vectors");
        }
    }

    /// Builds a native index named `<table>_idx`; `key` is an extra
    /// filter column (`", tenant"`).
    fn rq_index(
        table: &str,
        metric: RqMetric,
        key: &str,
        options: &str,
    ) -> String {
        let index = format!("{table}_idx");
        Spi::run(&format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding {}{key}) WITH (mode = 'local', {options})",
            metric.opclass
        ))
        .expect("create native pg_cubelet index");
        index
    }

    fn rq_assert_format_3(index: &str) {
        assert_eq!(
            am_format_of(index),
            (Some(3), true),
            "{index}: a fresh native build must be format 3 (RaBitQ \
             codes)"
        );
    }

    fn rq_ids(sql: &str) -> Vec<i64> {
        Spi::connect(|client| {
            client
                .select(sql, None, &[])
                .expect("select ids")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        })
    }

    fn rq_query_sql(
        table: &str,
        metric: RqMetric,
        where_sql: &str,
        query: &str,
        k: usize,
    ) -> String {
        format!(
            "SELECT id FROM {table} {where_sql} ORDER BY embedding \
             {} '{query}'::vector LIMIT {k}",
            metric.op
        )
    }

    /// The exact answers: a seqscan with the pg_cubelet access method
    /// out of the planner's reach.
    fn rq_exact(
        table: &str,
        metric: RqMetric,
        where_sql: &str,
        queries: &[String],
        k: usize,
    ) -> Vec<Vec<i64>> {
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
        Spi::run("SET cubelet.am_enabled = OFF").expect("am off");
        let out = queries
            .iter()
            .map(|q| {
                rq_ids(&rq_query_sql(table, metric, where_sql, q, k))
            })
            .collect();
        Spi::run("SET cubelet.am_enabled = on").expect("am on");
        out
    }

    /// The answers of the pg_cubelet index (the planner is held to
    /// it; see [`rq_assert_uses_index`]).
    fn rq_via_index(
        table: &str,
        metric: RqMetric,
        where_sql: &str,
        queries: &[String],
        k: usize,
    ) -> Vec<Vec<i64>> {
        Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
        Spi::run("SET cubelet.am_enabled = on").expect("am on");
        let out = queries
            .iter()
            .map(|q| {
                rq_ids(&rq_query_sql(table, metric, where_sql, q, k))
            })
            .collect();
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
        out
    }

    fn rq_assert_uses_index(
        table: &str,
        metric: RqMetric,
        where_sql: &str,
        query: &str,
    ) {
        Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
        let plan = explain_lines(&rq_query_sql(
            table, metric, where_sql, query, 10,
        ))
        .join("\n");
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "the query must run on the pg_cubelet index: {plan}"
        );
    }

    fn rq_recall(
        found: &[Vec<i64>],
        truth: &[Vec<i64>],
    ) -> f64 {
        let (mut hits, mut slots) = (0usize, 0usize);
        for (f, t) in found.iter().zip(truth) {
            hits += t.iter().filter(|id| f.contains(id)).count();
            slots += t.len();
        }
        hits as f64 / slots as f64
    }

    fn rq_set_pool(multiplier: i32) {
        Spi::run(&format!(
            "SET cubelet.rescore_multiplier = {multiplier}"
        ))
        .expect("set pool");
    }

    struct RqCase {
        spec: tk::MixtureSpec,
        metric: RqMetric,
        data_seed: u64,
        index_seed: u32,
        queries: &'static [RqQueries],
    }

    /// Where the queries of a recall check come from: the data's own
    /// distribution, the same vectors scaled to unit norm (far
    /// from centroids of norm ~10), the two interleaved, and
    /// isotropic unit vectors unrelated to the data's directions
    /// (a recall floor only: no one-bit estimate separates them
    /// well at pool 200).
    #[derive(Clone, Copy)]
    enum RqQueries {
        DataLike,
        UnitScaled,
        Mixed,
        IsotropicUnit,
    }

    /// Datasets for the recall tests: Gaussian mixtures with latent
    /// factors and noise, at 20,000 rows. A common offset (all
    /// components) makes the data anisotropic, as unnormalised
    /// embeddings are; `offset_cluster` has it on one component
    /// only.
    fn rq_case(name: &str) -> RqCase {
        let spec = |dim,
                    components,
                    centre_norm,
                    offset_norm,
                    rank: usize,
                    factor_var: f64,
                    noise_norm,
                    scale_range| {
            tk::MixtureSpec {
                dim,
                components,
                centre_norm,
                offset_norm,
                offset_components: 0,
                rank,
                factor_std: (factor_var / rank as f64).sqrt(),
                noise_norm,
                scale_range,
            }
        };
        const DATA_LIKE: &[RqQueries] = &[RqQueries::DataLike];
        match name {
            "mixture_768_cosine" => RqCase {
                spec: spec(768, 20, 1.0, 6.0, 128, 0.7, 1.5, None),
                metric: RQ_COSINE,
                data_seed: 0xA11CE,
                index_seed: 7,
                queries: DATA_LIKE,
            },
            "unnormalised_128_l2" => RqCase {
                spec: spec(128, 20, 1.0, 6.0, 64, 0.7, 1.0, None),
                metric: RQ_L2,
                data_seed: 0xB0B,
                index_seed: 11,
                queries: DATA_LIKE,
            },
            "offset_cluster_256_ip" => RqCase {
                spec: tk::MixtureSpec {
                    offset_components: 1,
                    ..spec(256, 16, 3.0, 10.0, 16, 2.0, 0.8, None)
                },
                metric: RQ_IP,
                data_seed: 0xC0FFEE,
                index_seed: 13,
                queries: &[
                    RqQueries::DataLike,
                    RqQueries::UnitScaled,
                    RqQueries::Mixed,
                    RqQueries::IsotropicUnit,
                ],
            },
            "common_offset_256_ip" => RqCase {
                spec: spec(256, 16, 2.0, 10.0, 16, 2.0, 0.8, None),
                metric: RQ_IP,
                data_seed: 0xC0FFEE,
                index_seed: 13,
                queries: DATA_LIKE,
            },
            "unnormalised_cosine_200" => RqCase {
                spec: spec(
                    200,
                    20,
                    1.0,
                    4.0,
                    64,
                    0.7,
                    1.0,
                    Some((0.01, 100.0)),
                ),
                metric: RQ_COSINE,
                data_seed: 0xD00D,
                index_seed: 17,
                queries: DATA_LIKE,
            },
            other => panic!("unknown case {other}"),
        }
    }

    const RQ_PROBED_LISTS: f64 = 25.0;

    /// Recall of the index at pool 200 and 1,000 against the exact
    /// seqscan, and against the exact-estimator ceiling: the same
    /// index with a pool larger than any probed set
    /// (`rescore_multiplier = 1000`), so every scanned record is
    /// rescored exactly and only the probed lists limit it.
    fn rq_recall_case(name: &str) {
        let case = rq_case(name);
        let (n, n_queries) = (20_000, 200);
        let data =
            tk::mixture(&case.spec, n, n_queries, case.data_seed);
        let table = format!("rq_recall_{name}");
        rq_table(&table, case.spec.dim, "");
        rq_load(&table, 1, &data.vectors, None);
        let index = rq_index(
            &table,
            case.metric,
            "",
            &format!("seed = {}", case.index_seed),
        );
        rq_assert_format_3(&index);
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        let n_lists = f64::from(index_meta(&index).n_lists);
        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            (RQ_PROBED_LISTS - 0.5) / n_lists
        ))
        .expect(
            "probe the lists these thresholds were set at, not the \
             calibrated count",
        );

        let literals = |queries: &[Vec<f32>]| -> Vec<String> {
            queries.iter().map(|q| rq_literal(q)).collect()
        };
        for kind in case.queries {
            let (label, queries, floor_only) = match kind {
                RqQueries::DataLike => {
                    ("data-like queries", data.queries.clone(), false)
                }
                RqQueries::UnitScaled => (
                    "data-like queries scaled to unit norm",
                    data.queries
                        .iter()
                        .take(100)
                        .map(|q| tk::unit_f32(q))
                        .collect(),
                    false,
                ),
                RqQueries::Mixed => (
                    "data-like and unit-norm queries interleaved",
                    data.queries
                        .iter()
                        .take(100)
                        .enumerate()
                        .map(|(i, q)| {
                            if i % 2 == 0 {
                                q.clone()
                            } else {
                                tk::unit_f32(q)
                            }
                        })
                        .collect(),
                    false,
                ),
                RqQueries::IsotropicUnit => {
                    let mut rng =
                        tk::Rng::new(case.data_seed ^ 0xFA4);
                    (
                        "isotropic unit queries",
                        (0..100)
                            .map(|_| {
                                tk::to_f32(&rng.unit(case.spec.dim))
                            })
                            .collect(),
                        true,
                    )
                }
            };
            rq_check_recall(
                &format!("{name}, {label}"),
                &table,
                case.metric,
                &literals(&queries),
                floor_only,
            );
        }
    }

    fn rq_check_recall(
        label: &str,
        table: &str,
        metric: RqMetric,
        queries: &[String],
        floor_only: bool,
    ) {
        rq_assert_uses_index(table, metric, "", &queries[0]);
        let truth = rq_exact(table, metric, "", queries, 10);
        if floor_only {
            rq_set_pool(10);
            let recall_1000 = rq_recall(
                &rq_via_index(table, metric, "", queries, 10),
                &truth,
            );
            eprintln!("rabitq {label}: pool 1000 {recall_1000:.4}");
            assert!(
                recall_1000 >= 0.97,
                "{label}: recall@10 at pool 1000 is {recall_1000:.4}"
            );
            return;
        }

        let ceiling_queries = 40;
        rq_set_pool(1000);
        let ceiling_found = rq_via_index(
            table,
            metric,
            "",
            &queries[..ceiling_queries],
            10,
        );
        let ceiling =
            rq_recall(&ceiling_found, &truth[..ceiling_queries]);
        rq_set_pool(2);
        let pool_200 = rq_via_index(table, metric, "", queries, 10);
        let (recall_200, recall_200_on_ceiling_queries) = (
            rq_recall(&pool_200, &truth),
            rq_recall(
                &pool_200[..ceiling_queries],
                &truth[..ceiling_queries],
            ),
        );
        rq_set_pool(10);
        let recall_1000 = rq_recall(
            &rq_via_index(table, metric, "", queries, 10),
            &truth,
        );
        eprintln!(
            "rabitq {label}: exact-estimator ceiling {ceiling:.4}, \
             pool 200 {recall_200:.4} (same queries as the ceiling \
             {recall_200_on_ceiling_queries:.4}), pool 1000 \
             {recall_1000:.4}"
        );

        assert!(
            ceiling >= 0.99,
            "{label}: the probed lists must hold the neighbours \
             (ceiling {ceiling:.4})"
        );
        assert!(
            recall_200_on_ceiling_queries >= 0.98 * ceiling,
            "{label}: pool 200 reaches \
             {recall_200_on_ceiling_queries:.4} of the {ceiling:.4} \
             an exact estimator gets on the same lists"
        );
        assert!(
            recall_200 >= 0.95,
            "{label}: recall@10 at pool 200 is {recall_200:.4}"
        );
        assert!(
            recall_1000 >= 0.99,
            "{label}: recall@10 at pool 1000 is {recall_1000:.4}"
        );
    }

    #[pg_test]
    fn rabitq_recall_mixture_768_cosine() {
        rq_recall_case("mixture_768_cosine");
    }

    #[pg_test]
    fn rabitq_recall_unnormalised_128_l2() {
        rq_recall_case("unnormalised_128_l2");
    }

    #[pg_test]
    fn rabitq_recall_offset_cluster_256_ip() {
        rq_recall_case("offset_cluster_256_ip");
    }

    #[pg_test]
    fn rabitq_recall_unnormalised_cosine_200() {
        rq_recall_case("unnormalised_cosine_200");
    }

    #[pg_test]
    fn rabitq_recall_common_offset_256_ip() {
        rq_recall_case("common_offset_256_ip");
    }

    struct RqRecord {
        tid: (u32, u16),
        bits: Vec<u64>,
        rnorm: f32,
        dot: f32,
        rc: f32,
        fval: i64,
        fnull: bool,
    }

    struct RqPages {
        dim: usize,
        seed: u64,
        centroids: Vec<Vec<f32>>,
        lists: Vec<Vec<RqRecord>>,
    }

    fn rq_page(
        index: &str,
        block: u32,
    ) -> Vec<u8> {
        Spi::get_one::<Vec<u8>>(&format!(
            r#"
                SELECT
                    get_raw_page ('{index}', 'main', {block})
            "#
        ))
        .expect("get_raw_page")
        .expect("page is not NULL")
    }

    /// Where a list page's code blocks start (the page contents are
    /// 24 bytes into a page).
    const RQ_CODES_AT: usize = 40;

    /// The block width of a list page: the widest of 64, 32 and 16
    /// records whose page holds the most records, found by trying
    /// every record count against the layout of `local::pages`'
    /// module docs (this is a second implementation of the rule,
    /// so the engine's cannot drift unseen).
    fn rq_block_geometry(
        code_bytes: usize,
        filtered: bool,
    ) -> (usize, usize) {
        let per = 20
            + if filtered {
                9
            } else {
                0
            };
        let usable = 8168usize;
        let capacity = |lanes: usize| {
            (0..=usable)
                .rev()
                .find(|&n| {
                    n == 0
                        || RQ_CODES_AT
                            + n.div_ceil(lanes) * lanes * code_bytes
                            + n * per
                            <= usable
                })
                .unwrap_or(0)
        };
        let mut best = (16, 0);
        for lanes in [64, 32, 16] {
            let c = capacity(lanes);
            if c > best.1 {
                best = (lanes, c);
            }
        }
        best
    }

    /// Reads a format-3 clustered index's directory and list pages. A
    /// list page is a header `(next_block u32, n u32)`, padding
    /// up to byte 40, then the arrays `codes (blocks of `lanes`
    /// records, byte-interleaved: byte j of record r of block b is at
    /// b * lanes * D/8 + j * lanes + r, the last block
    /// zero-padded), rnorm f32, dot f32, rc f32, pb u16 (the code's
    /// popcount), tids (block u32 + offset u16), [fvals i64,
    /// fnulls u8]`, each with room for a full page's records
    /// (page layout 2), `n` of them live. The directory is
    /// unchanged: `(next, n)` then per entry `dim` f32, `list_head
    /// u32`, `list_count u32`.
    fn rq_decode(
        index: &str,
        filtered: bool,
    ) -> RqPages {
        rq_assert_format_3(index);
        let (dim, seed, directory, flat) = unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(index));
            let meta = crate::local::metapage::read(rel);
            pg_sys::RelationClose(rel);
            (
                meta.dim as usize,
                meta.seed,
                meta.centroid_dir_start,
                meta.is_flat,
            )
        };
        assert!(!flat, "{index}: decoding needs a clustered index");
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let invalid = crate::local::metapage::INVALID_BLOCK;
        let u32_at = |p: &[u8], at: usize| {
            u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
        };
        let f32_at = |p: &[u8], at: usize| {
            f32::from_le_bytes(p[at..at + 4].try_into().unwrap())
        };
        let code_bytes = tk::padded(dim) / 8;
        let (lanes, capacity) =
            rq_block_geometry(code_bytes, filtered);
        assert!(
            code_bytes.is_multiple_of(8)
                && (24 + RQ_CODES_AT).is_multiple_of(64)
        );

        let (mut centroids, mut heads) = (Vec::new(), Vec::new());
        let mut block = directory;
        while block != invalid {
            let page = rq_page(index, block);
            let body = &page[24..];
            let (next, n) =
                (u32_at(body, 0), u32_at(body, 4) as usize);
            for entry in 0..n {
                let at = 8 + entry * (dim * 4 + 8);
                centroids.push(
                    (0..dim)
                        .map(|i| f32_at(body, at + 4 * i))
                        .collect::<Vec<f32>>(),
                );
                heads.push(u32_at(body, at + 4 * dim));
            }
            block = next;
        }

        let lists = heads
            .iter()
            .map(|&head| {
                let mut records = Vec::new();
                let mut block = head;
                while block != invalid {
                    let page = rq_page(index, block);
                    let body = &page[24..];
                    let (next, n) =
                        (u32_at(body, 0), u32_at(body, 4) as usize);
                    assert!(
                        n > 0,
                        "a list page is written with a record"
                    );
                    let block_bytes = lanes * code_bytes;
                    // Page layout 2: each array has room for
                    // `capacity` records.
                    let c = capacity;
                    let rnorm_at =
                        RQ_CODES_AT + c.div_ceil(lanes) * block_bytes;
                    let dot_at = rnorm_at + 4 * c;
                    let rc_at = dot_at + 4 * c;
                    let pb_at = rc_at + 4 * c;
                    let tid_at = pb_at + 2 * c;
                    let fval_at = tid_at + 6 * c;
                    let fnull_at = fval_at + 8 * c;
                    assert!(
                        body[8..RQ_CODES_AT].iter().all(|b| *b == 0),
                        "padding before the first block"
                    );
                    let byte = |i: usize, j: usize| {
                        body[RQ_CODES_AT
                            + (i / lanes) * block_bytes
                            + j * lanes
                            + i % lanes]
                    };
                    for i in n..n.div_ceil(lanes) * lanes {
                        assert!(
                            (0..code_bytes).all(|j| byte(i, j) == 0),
                            "dead lane {i}"
                        );
                    }
                    for i in 0..n {
                        let code: Vec<u8> = (0..code_bytes)
                            .map(|j| byte(i, j))
                            .collect();
                        let pb = u16::from_le_bytes(
                            body[pb_at + 2 * i..pb_at + 2 * i + 2]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(
                            u32::from(pb),
                            code.iter()
                                .map(|b| b.count_ones())
                                .sum::<u32>(),
                            "pb of record {i}"
                        );
                        records.push(RqRecord {
                            tid: (
                                u32_at(body, tid_at + 6 * i),
                                u16::from_le_bytes(
                                    body[tid_at + 6 * i + 4
                                        ..tid_at + 6 * i + 6]
                                        .try_into()
                                        .unwrap(),
                                ),
                            ),
                            bits: code
                                .as_chunks::<8>()
                                .0
                                .iter()
                                .map(|w| u64::from_le_bytes(*w))
                                .collect(),
                            rnorm: f32_at(body, rnorm_at + 4 * i),
                            dot: f32_at(body, dot_at + 4 * i),
                            rc: f32_at(body, rc_at + 4 * i),
                            fval: if filtered {
                                i64::from_le_bytes(
                                    body[fval_at + 8 * i
                                        ..fval_at + 8 * i + 8]
                                        .try_into()
                                        .unwrap(),
                                )
                            } else {
                                0
                            },
                            fnull: filtered
                                && body[fnull_at + i] != 0,
                        });
                    }
                    block = next;
                }
                records
            })
            .collect();
        RqPages {
            dim,
            seed,
            centroids,
            lists,
        }
    }

    fn rq_tid_ids(
        table: &str
    ) -> std::collections::HashMap<(u32, u16), i64> {
        Spi::connect(|client| {
            client
                .select(
                    &format!(
                        r#"
                            SELECT
                                ctid::text AS ctid,
                                id
                            FROM
                                {table}
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("select ctids")
                .map(|row| {
                    let ctid = row
                        .get_by_name::<String, _>("ctid")
                        .unwrap()
                        .unwrap();
                    let (block, offset) = ctid
                        .trim_matches(|c| c == '(' || c == ')')
                        .split_once(',')
                        .unwrap();
                    (
                        (
                            block.parse().unwrap(),
                            offset.parse().unwrap(),
                        ),
                        row.get_by_name::<i64, _>("id")
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect()
        })
    }

    /// Every live row is in exactly one list page record, and
    /// `sample` of them (spread over the lists), plus the rows
    /// `extra_ids` names, carry exactly the code, `rnorm`, `dot` and
    /// `rc` the f64 oracle derives from the stored vector and the
    /// list's centroid. Cosine indexes encode the unit vector `x
    /// / |x|`.
    fn rq_assert_pages_hold_reference_codes(
        index: &str,
        table: &str,
        metric: RqMetric,
        filtered: bool,
        sample: usize,
        extra_ids: &[i64],
    ) -> RqPages {
        let pages = rq_decode(index, filtered);
        let tids = rq_tid_ids(table);
        let mut seen = std::collections::HashSet::new();
        for record in pages.lists.iter().flatten() {
            assert!(
                tids.contains_key(&record.tid),
                "{index}: a record for TID {:?}, which is no heap \
                 row",
                record.tid
            );
            assert!(
                seen.insert(record.tid),
                "{index}: TID {:?} stored twice",
                record.tid
            );
        }
        assert_eq!(
            seen.len(),
            tids.len(),
            "{index}: every live row has exactly one record"
        );

        let oracle = tk::oracle_rotation(pages.seed, pages.dim);
        let sqrt_d = (oracle.dp as f64).sqrt();
        let positions: Vec<(usize, usize)> = pages
            .lists
            .iter()
            .enumerate()
            .flat_map(|(list, records)| {
                (0..records.len()).map(move |i| (list, i))
            })
            .collect();
        let stride = (positions.len() / sample).max(1);
        let chosen: Vec<(usize, usize)> = positions
            .iter()
            .copied()
            .enumerate()
            .filter(|(k, (list, i))| {
                k % stride == 0
                    || extra_ids
                        .contains(&tids[&pages.lists[*list][*i].tid])
            })
            .map(|(_, p)| p)
            .collect();
        assert!(
            chosen.len() >= sample.min(positions.len()),
            "{index}: sampled too few records"
        );
        for (list, i) in chosen {
            let record = &pages.lists[list][i];
            let id = tids[&record.tid];
            let stored = vector_of(table, id, "embedding")
                .expect("stored vector");
            let x = if metric.local
                == crate::local::metric::Metric::Cosine
            {
                tk::unit_f32(&stored)
            } else {
                stored
            };
            let want = tk::oracle_encode(
                &oracle,
                &x,
                &pages.centroids[list],
            );
            let label = format!("{index}: list {list}, id {id}");
            assert_eq!(
                record.bits.len(),
                oracle.dp / 64,
                "{label}: code width is D bits"
            );
            let mut compared = 0;
            for bit in 0..oracle.dp {
                if want.rotated[bit].abs() * sqrt_d >= 1e-3 {
                    compared += 1;
                    assert_eq!(
                        tk::oracle_bit(&record.bits, bit),
                        tk::oracle_bit(&want.bits, bit),
                        "{label}: bit {bit}"
                    );
                }
            }
            assert!(
                compared + 8 >= oracle.dp,
                "{label}: fixture too close to bit flips"
            );
            assert!(
                (record.rnorm as f64 - want.rnorm).abs()
                    <= 1e-5 * want.rnorm,
                "{label}: rnorm {} vs {}",
                record.rnorm,
                want.rnorm
            );
            assert!(
                (record.dot as f64 - want.dot).abs() <= 1e-5,
                "{label}: dot {} vs {}",
                record.dot,
                want.dot
            );
            assert!(
                (record.rc as f64 - want.rc).abs()
                    <= 1e-4 * (1.0 + want.rc.abs()),
                "{label}: rc {} vs {}",
                record.rc,
                want.rc
            );
        }
        pages
    }

    /// What a fresh build of each metric stores, for unnormalised
    /// vectors with a norm spread (cosine must encode `x / |x|`)
    /// and a dimension that is not a multiple of 64.
    fn rq_pages_case(
        metric: RqMetric,
        table: &str,
    ) {
        let spec = tk::MixtureSpec {
            dim: 100,
            components: 12,
            centre_norm: 2.0,
            offset_norm: if metric.local
                == crate::local::metric::Metric::Ip
            {
                10.0
            } else {
                3.0
            },
            offset_components: 0,
            rank: 8,
            factor_std: 0.4,
            noise_norm: 0.8,
            scale_range: Some((0.05, 20.0)),
        };
        let data = tk::mixture(&spec, 2_400, 1, 0xDA7A);
        rq_table(table, spec.dim, "");
        rq_load(table, 1, &data.vectors, None);
        let index = rq_index(
            table,
            metric,
            "",
            "small_n_threshold = 100, seed = 31",
        );
        let pages = rq_assert_pages_hold_reference_codes(
            &index,
            table,
            metric,
            false,
            250,
            &[],
        );
        let non_empty =
            pages.lists.iter().filter(|l| !l.is_empty()).count();
        assert!(non_empty > 10, "clustered into several lists");
    }

    #[pg_test]
    fn rabitq_pages_hold_the_reference_codes_for_l2() {
        rq_pages_case(RQ_L2, "rq_pages_l2");
    }

    #[pg_test]
    fn rabitq_pages_hold_the_reference_codes_for_ip_with_an_offset() {
        rq_pages_case(RQ_IP, "rq_pages_ip");
    }

    #[pg_test]
    fn rabitq_pages_hold_the_reference_codes_for_cosine_of_unnormalised_vectors()
     {
        rq_pages_case(RQ_COSINE, "rq_pages_cosine");
    }

    fn rq_native_table(
        table: &str,
        metric: RqMetric,
        dim: usize,
        n: usize,
        seed: u64,
        tenant: Option<&dyn Fn(i64) -> i64>,
    ) -> tk::Mixture {
        let spec = tk::MixtureSpec {
            dim,
            components: 14,
            centre_norm: 2.0,
            offset_norm: match metric.local {
                crate::local::metric::Metric::Ip => 10.0,
                crate::local::metric::Metric::Cosine
                | crate::local::metric::Metric::L2 => 3.0,
            },
            offset_components: 0,
            rank: 8,
            factor_std: 0.4,
            noise_norm: 0.8,
            scale_range: if metric.local
                == crate::local::metric::Metric::Cosine
            {
                Some((0.05, 20.0))
            } else {
                None
            },
        };
        let data = tk::mixture(&spec, n, 200, seed);
        rq_table(
            table,
            dim,
            if tenant.is_some() {
                ", tenant int4"
            } else {
                ""
            },
        );
        rq_load(table, 1, &data.vectors, tenant);
        data
    }

    /// Rows inserted after the build are encoded against their own
    /// nearest centroid (and, for cosine, as unit vectors) and
    /// found as well as rows the build placed.
    #[pg_test]
    fn rabitq_inserted_rows_reach_recall_parity_with_built_rows() {
        let (built, total) = (9_000usize, 12_000usize);
        let case = rq_case("unnormalised_cosine_200");
        let data = tk::mixture(&case.spec, total, 200, 0x1_5E47);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();

        // `small_n_threshold` below the 9,000 built rows: the default
        // (10,000) would leave the insert index flat, which
        // keeps no records to insert into.
        rq_table("rq_all", 200, "");
        rq_load("rq_all", 1, &data.vectors, None);
        let all_index = rq_index(
            "rq_all",
            RQ_COSINE,
            "",
            "seed = 41, small_n_threshold = 1000",
        );
        rq_assert_format_3(&all_index);

        rq_table("rq_ins", 200, "");
        rq_load("rq_ins", 1, &data.vectors[..built], None);
        let ins_index = rq_index(
            "rq_ins",
            RQ_COSINE,
            "",
            "seed = 41, small_n_threshold = 1000",
        );
        rq_assert_format_3(&ins_index);
        rq_load(
            "rq_ins",
            built as i64 + 1,
            &data.vectors[built..],
            None,
        );
        assert_eq!(
            am_format_of(&ins_index),
            (Some(3), true),
            "inserts keep the format"
        );

        let inserted_ids: Vec<i64> =
            (total as i64 - 59..=total as i64).collect();
        rq_assert_pages_hold_reference_codes(
            &ins_index,
            "rq_ins",
            RQ_COSINE,
            false,
            150,
            &inserted_ids,
        );

        let truth = rq_exact("rq_all", RQ_COSINE, "", &queries, 10);
        let mut recalls = Vec::new();
        for table in ["rq_all", "rq_ins"] {
            Spi::run("SET cubelet.iterative_scan = 'off'")
                .expect("iterative off");
            rq_set_pool(2);
            recalls.push(rq_recall(
                &rq_via_index(table, RQ_COSINE, "", &queries, 10),
                &truth,
            ));
        }
        eprintln!(
            "rabitq insert parity: built together {:.4}, 3,000 \
             inserted {:.4}",
            recalls[0], recalls[1]
        );
        assert!(
            recalls[0] >= 0.95,
            "built together: {:.4}",
            recalls[0]
        );
        assert!(
            recalls[1] >= 0.95 && recalls[1] >= recalls[0] - 0.02,
            "inserted: {:.4} vs built {:.4}",
            recalls[1],
            recalls[0]
        );

        let own_vectors: Vec<String> = data.vectors[built..]
            .iter()
            .step_by(30)
            .map(|v| rq_literal(v))
            .collect();
        let found =
            rq_via_index("rq_ins", RQ_COSINE, "", &own_vectors, 1);
        let own_ids: Vec<i64> =
            (built as i64 + 1..=total as i64).step_by(30).collect();
        let hits = found
            .iter()
            .zip(&own_ids)
            .filter(|(f, id)| f.first() == Some(*id))
            .count();
        assert!(
            hits * 100 >= own_ids.len() * 99,
            "an inserted row finds itself: {hits}/{}",
            own_ids.len()
        );
    }

    /// Rows inserted into an inner-product index land in their
    /// L2-nearest list (`Metric::partition`),
    /// not the largest-norm one: an f64 oracle over the stored
    /// centroids.
    #[pg_test]
    fn rabitq_inserts_into_an_ip_index_take_the_l2_nearest_list() {
        let (built, total) = (9_000usize, 12_000usize);
        let case = rq_case("common_offset_256_ip");
        let data = tk::mixture(&case.spec, total, 1, case.data_seed);
        rq_table("rq_ip_ins", case.spec.dim, "");
        rq_load("rq_ip_ins", 1, &data.vectors[..built], None);
        let index = rq_index(
            "rq_ip_ins",
            RQ_IP,
            "",
            "seed = 41, small_n_threshold = 1000",
        );
        rq_load(
            "rq_ip_ins",
            built as i64 + 1,
            &data.vectors[built..],
            None,
        );

        let pages = rq_decode(&index, false);
        let tids = rq_tid_ids("rq_ip_ins");
        let l2 = |x: &[f32], c: &[f32]| -> f64 {
            x.iter()
                .zip(c)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum()
        };
        let mut checked = 0;
        for (list, records) in pages.lists.iter().enumerate() {
            for record in
                records.iter().filter(|r| tids[&r.tid] > built as i64)
            {
                let x = &data.vectors[tids[&record.tid] as usize - 1];
                let best = (pages.lists.iter().zip(&pages.centroids))
                    .filter(|(l, _)| !l.is_empty())
                    .map(|(_, c)| l2(x, c))
                    .fold(f64::INFINITY, f64::min);
                let got = l2(x, &pages.centroids[list]);
                assert!(
                    got <= best * (1.0 + 1e-4),
                    "list {list} at {got}, the nearest at {best}"
                );
                checked += 1;
            }
        }
        assert_eq!(
            checked,
            total - built,
            "every inserted row is checked"
        );
    }

    /// A 1 % filter correlated with the data (one cluster's every
    /// fifth row) served by mode H on the new codes fills the
    /// LIMIT with the exact filtered neighbours, and the
    /// filter arrays sit where the layout says.
    #[pg_test]
    fn rabitq_filtered_mode_h_with_a_one_percent_correlated_filter_fills_the_limit()
     {
        let case = rq_case("unnormalised_128_l2");
        let data =
            tk::mixture(&case.spec, 20_000, 2_000, case.data_seed);
        let tenant = |id: i64| -> i64 {
            if data.vector_component[id as usize - 1] == 3
                && id % 5 == 0
            {
                7
            } else {
                id % 6
            }
        };
        let matching =
            (1..=20_000i64).filter(|id| tenant(*id) == 7).count();
        assert!(
            (150..=250).contains(&matching),
            "fixture: {matching} rows match (1 % of 20,000)"
        );

        let table = "rq_filtered";
        rq_table(table, 128, ", tenant int4");
        rq_load(table, 1, &data.vectors, Some(&tenant));
        let index = rq_index(table, RQ_L2, ", tenant", "seed = 43");
        rq_assert_format_3(&index);

        let pages = rq_assert_pages_hold_reference_codes(
            &index,
            table,
            RQ_L2,
            true,
            150,
            &[],
        );
        let tids = rq_tid_ids(table);
        for record in pages.lists.iter().flatten() {
            let id = tids[&record.tid];
            assert!(
                !record.fnull && record.fval == tenant(id),
                "id {id}: stored filter value {} / null {}",
                record.fval,
                record.fnull
            );
        }

        let queries: Vec<String> = data
            .queries
            .iter()
            .zip(&data.query_component)
            .filter(|(_, c)| **c == 3)
            .take(60)
            .map(|(q, _)| rq_literal(q))
            .collect();
        assert!(
            queries.len() >= 40,
            "fixture: {} queries from the filtered cluster",
            queries.len()
        );
        let truth =
            rq_exact(table, RQ_L2, "WHERE tenant = 7", &queries, 10);
        assert!(
            truth.iter().all(|ids| ids.len() == 10),
            "fixture: at least 10 matches"
        );

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force mode H");
        Spi::run("SET cubelet.iterative_scan = 'relaxed_order'")
            .expect("relaxed order");
        for (multiplier, floor) in [(2, 0.95), (1, 0.95)] {
            rq_set_pool(multiplier);
            rq_assert_uses_index(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                &queries[0],
            );
            let found = rq_via_index(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                &queries,
                10,
            );
            assert_eq!(last_scan_mode(), "h");
            assert!(
                found.iter().all(|ids| ids.len() == 10),
                "pool {}: the LIMIT must be filled",
                multiplier * 100
            );
            let recall = rq_recall(&found, &truth);
            assert!(
                recall >= floor,
                "pool {}: filtered recall@10 {recall:.4}",
                multiplier * 100
            );
        }

        Spi::run("SET cubelet.force_scan_mode = 'l'")
            .expect("force mode L");
        let exact_mode = rq_via_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries,
            10,
        );
        assert_eq!(last_scan_mode(), "l");
        assert_eq!(
            exact_mode, truth,
            "mode L reads the filter arrays of the list pages and \
             is exact"
        );
    }

    /// The iterative scan keeps probing on the new codes until a
    /// LIMIT above anything the first batch can supply is filled,
    /// for a filter pushed into the index and for a residual qual.
    #[pg_test]
    fn rabitq_iterative_scan_fills_limit_100_under_a_one_percent_filter()
     {
        let case = rq_case("unnormalised_128_l2");
        let data = tk::mixture(&case.spec, 20_000, 40, 0x17E8);
        let tenant = |id: i64| -> i64 {
            if id % 100 == 0 {
                7
            } else {
                id % 6
            }
        };
        let table = "rq_iterative";
        rq_table(table, 128, ", tenant int4");
        rq_load(table, 1, &data.vectors, Some(&tenant));
        let pushed = rq_index(table, RQ_L2, ", tenant", "seed = 47");
        rq_assert_format_3(&pushed);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force mode H");
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("a small first batch");
        rq_set_pool(1);
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries[0],
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        for iterative in ["off", "relaxed_order"] {
            set_iterative_scan(iterative);
            let mut stats = Vec::new();
            for query in queries.iter().take(20) {
                let ids = rq_ids(&rq_query_sql(
                    table,
                    RQ_L2,
                    "WHERE tenant = 7",
                    query,
                    100,
                ));
                stats.push((ids.len(), last_scan_stats()));
                assert!(
                    ids.iter().all(|id| id % 100 == 0),
                    "{iterative}: only rows of the filter come back"
                );
            }
            if iterative == "off" {
                assert!(
                    stats
                        .iter()
                        .all(|(rows, (batches, _, _))| *rows < 100
                            && *batches == 1),
                    "off under-fills: {stats:?}"
                );
            } else {
                assert!(
                    stats.iter().all(
                        |(rows, (batches, rescored, capped))| *rows
                            == 100
                            && *batches > 1
                            && *rescored >= 100
                            && !*capped
                    ),
                    "relaxed_order fills the LIMIT by probing \
                     further: {stats:?}"
                );
            }
        }

        // The same on an index without the key: the qual is the
        // executor's, the scan still deepens.
        Spi::run(&format!("DROP INDEX {pushed}"))
            .expect("drop pushed index");
        let plain = rq_index(table, RQ_L2, "", "seed = 47");
        rq_assert_format_3(&plain);
        Spi::run("RESET cubelet.scan_fraction")
            .expect("default probes");
        Spi::run("SET cubelet.max_scan_tuples = 100000")
            .expect("room to deepen");
        set_iterative_scan("relaxed_order");
        rq_set_pool(10);
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries[0],
        );
        for query in queries.iter().take(4) {
            Spi::run("SET enable_seqscan = OFF")
                .expect("seqscan off");
            let ids = rq_ids(&rq_query_sql(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                query,
                100,
            ));
            assert_eq!(
                ids.len(),
                100,
                "residual qual: the LIMIT is filled"
            );
            assert!(last_scan_stats().0 > 1);
        }
    }

    /// A sweep after deletes compacts every page-local array
    /// together: afterwards each surviving record still carries
    /// the code, norms and filter value of its own heap row.
    #[pg_test]
    fn rabitq_vacuum_sweep_keeps_the_page_arrays_aligned() {
        let (n, dim) = (3_000usize, 100usize);
        rq_native_table(
            "rq_vacuum",
            RQ_L2,
            dim,
            n,
            0x5A5A,
            Some(&|id| id % 9),
        );
        let index = rq_index(
            "rq_vacuum",
            RQ_L2,
            ", tenant",
            "small_n_threshold = 100, seed = 53",
        );
        rq_assert_format_3(&index);
        rq_assert_pages_hold_reference_codes(
            &index,
            "rq_vacuum",
            RQ_L2,
            true,
            n,
            &[],
        );

        let ctids = ctid_map("rq_vacuum");
        let dead_ids: Vec<i64> = (1..=n as i64)
            .filter(|id| id % 7 == 0 || *id > n as i64 - 40)
            .collect();
        let dead_set: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = dead_ids
            .iter()
            .map(|id| {
                let (block, offset) = ctids[&id.to_string()]
                    .split_once(':')
                    .expect("block:offset");
                (block.parse().unwrap(), offset.parse().unwrap())
            })
            .collect();
        let sweep = unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            let meta = crate::local::metapage::read(rel);
            let stats = crate::local::vacuum::ambulkdelete_local(
                rel,
                &meta,
                crate::local::vacuum::dead_set_predicate(
                    dead_set.clone(),
                ),
            );
            pg_sys::RelationClose(rel);
            stats
        };
        assert_eq!(sweep.dead, dead_ids.len() as u64);
        assert_eq!(sweep.live, (n - dead_ids.len()) as u64);

        let pages = rq_decode(&index, true);
        let tids = rq_tid_ids("rq_vacuum");
        let oracle = tk::oracle_rotation(pages.seed, pages.dim);
        let sqrt_d = (oracle.dp as f64).sqrt();
        let mut survivors = 0;
        for (list, records) in pages.lists.iter().enumerate() {
            for record in records {
                let id = tids[&record.tid];
                assert!(
                    !dead_set.contains(&(record.tid.0, record.tid.1)),
                    "id {id} survived the sweep"
                );
                assert_eq!(
                    record.fval,
                    id % 9,
                    "id {id}: filter value moved with its record"
                );
                let stored = vector_of("rq_vacuum", id, "embedding")
                    .expect("stored vector");
                let want = tk::oracle_encode(
                    &oracle,
                    &stored,
                    &pages.centroids[list],
                );
                for bit in 0..oracle.dp {
                    if want.rotated[bit].abs() * sqrt_d >= 1e-3 {
                        assert_eq!(
                            tk::oracle_bit(&record.bits, bit),
                            tk::oracle_bit(&want.bits, bit),
                            "id {id}: bit {bit} after the sweep"
                        );
                    }
                }
                assert!(
                    (record.rnorm as f64 - want.rnorm).abs()
                        <= 1e-5 * want.rnorm,
                    "id {id}: rnorm"
                );
                assert!(
                    (record.dot as f64 - want.dot).abs() <= 1e-5,
                    "id {id}: dot"
                );
                assert!(
                    (record.rc as f64 - want.rc).abs()
                        <= 1e-4 * (1.0 + want.rc.abs()),
                    "id {id}: rc"
                );
                survivors += 1;
            }
        }
        assert_eq!(survivors, n - dead_ids.len());
    }

    /// The build's thread count changes nothing in the pages, and the
    /// pages hold the codes.
    #[pg_test]
    fn rabitq_codes_are_identical_across_build_parallelism() {
        let (n, dim) = (6_000usize, 100usize);
        rq_native_table("rq_par", RQ_L2, dim, n, 0xFA57, None);
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let digest = |index: &str| -> (i64, String) {
            let blocks = Spi::get_one::<i64>(&format!(
                r#"
                    SELECT
                        pg_relation_size('{index}') / 8192
                "#
            ))
            .expect("size")
            .expect("not null");
            let md5 = Spi::get_one::<String>(&format!(
                r#"
                    SELECT
                        md5(string_agg(substring(get_raw_page (
                            '{index}', b::int), 25), '' ORDER BY b))
                    FROM
                        generate_series(0, {blocks} - 1) AS b
                "#
            ))
            .expect("digest")
            .expect("digest not null");
            (blocks, md5)
        };
        let mut digests = Vec::new();
        for (i, parallelism) in [0, 1, 4].into_iter().enumerate() {
            Spi::run(&format!(
                "SET cubelet.build_parallelism = {parallelism}"
            ))
            .expect("parallelism");
            if i > 0 {
                Spi::run("DROP INDEX rq_par_idx").expect("drop");
            }
            let index = rq_index(
                "rq_par",
                RQ_L2,
                "",
                "small_n_threshold = 100, n_lists = 37, seed = 59",
            );
            if i == 0 {
                rq_assert_pages_hold_reference_codes(
                    &index,
                    "rq_par",
                    RQ_L2,
                    false,
                    200,
                    &[],
                );
            }
            digests.push((parallelism, digest(&index)));
        }
        Spi::run("RESET cubelet.build_parallelism").expect("restore");
        for (parallelism, d) in &digests[1..] {
            assert_eq!(
                d, &digests[0].1,
                "build_parallelism = {parallelism} must produce the \
                 serial build's pages"
            );
        }
    }

    /// `k_bits` stays a registered reloption (existing indexes carry
    /// it): accepted with a NOTICE and ignored, the codes are `D`
    /// bits whatever it says.
    #[pg_test]
    fn rabitq_k_bits_reloption_is_accepted_with_a_notice_and_ignored()
    {
        let (n, dim) = (1_500usize, 100usize);
        let data =
            rq_native_table("rq_kbits", RQ_L2, dim, n, 0xB175, None);
        let (_, notices) = capture_notices(|| {
            Spi::run(
                "CREATE INDEX rq_kbits_idx ON rq_kbits USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local', small_n_threshold = 100, seed = 61, \
                 k_bits = 512)",
            )
            .expect("k_bits is still accepted at CREATE INDEX");
        });
        assert!(
            notices.iter().any(|m| m.contains("k_bits")
                && m.to_lowercase().contains("ignored")),
            "a NOTICE must say k_bits is ignored: {notices:?}"
        );
        rq_assert_format_3("rq_kbits_idx");
        let pages = rq_assert_pages_hold_reference_codes(
            "rq_kbits_idx",
            "rq_kbits",
            RQ_L2,
            false,
            100,
            &[],
        );
        assert_eq!(
            pages
                .lists
                .iter()
                .flatten()
                .next()
                .expect("a record")
                .bits
                .len()
                * 8,
            32,
            "D = 256 bits (100 dimensions, the minimum) = 32 bytes, \
             not k_bits = 512"
        );

        Spi::run("ALTER INDEX rq_kbits_idx SET (k_bits = 256)")
            .expect("k_bits can still be altered");
        Spi::run("REINDEX INDEX rq_kbits_idx")
            .expect("REINDEX with k_bits set");
        rq_assert_format_3("rq_kbits_idx");
        let query = rq_literal(&data.queries[0]);
        let exact = rq_exact(
            "rq_kbits",
            RQ_L2,
            "",
            std::slice::from_ref(&query),
            10,
        );
        rq_set_pool(10);
        let found = rq_via_index("rq_kbits", RQ_L2, "", &[query], 10);
        assert!(
            rq_recall(&found, &exact) >= 0.5,
            "the index still answers after REINDEX"
        );
    }

    /// A REINDEX with a different seed rebuilds the rotation and the
    /// centroids: a backend that scanned the old index must not
    /// keep scoring against its cached state.
    #[pg_test]
    fn rabitq_reindex_with_a_new_seed_refreshes_the_cached_rotation_state()
     {
        let (n, dim) = (3_000usize, 100usize);
        let data = rq_native_table(
            "rq_reseed",
            RQ_COSINE,
            dim,
            n,
            0x5EED,
            None,
        );
        let index = rq_index(
            "rq_reseed",
            RQ_COSINE,
            "",
            "small_n_threshold = 100, seed = 5",
        );
        rq_assert_format_3(&index);
        let queries: Vec<String> = data
            .queries
            .iter()
            .take(60)
            .map(|q| rq_literal(q))
            .collect();
        let truth =
            rq_exact("rq_reseed", RQ_COSINE, "", &queries, 10);
        rq_set_pool(2);
        let before = rq_recall(
            &rq_via_index("rq_reseed", RQ_COSINE, "", &queries, 10),
            &truth,
        );
        assert!(before >= 0.9, "seed 5: recall@10 {before:.4}");
        assert_eq!(rq_decode(&index, false).seed, 5);

        Spi::run(&format!("ALTER INDEX {index} SET (seed = 6)"))
            .expect("new seed");
        Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
        rq_assert_format_3(&index);
        assert_eq!(
            rq_decode(&index, false).seed,
            6,
            "the rebuilt pages carry the new seed"
        );
        let after = rq_recall(
            &rq_via_index("rq_reseed", RQ_COSINE, "", &queries, 10),
            &truth,
        );
        assert!(
            after >= 0.9,
            "seed 6 in the same backend: recall@10 {after:.4}"
        );
    }

    /// The widest column the native engine takes (a centroid must fit
    /// one page: 2,038 dimensions, D = 2,048, 256-byte codes)
    /// builds, stores the reference codes and answers.
    #[pg_test]
    fn rabitq_max_dimension_builds_and_scans() {
        install_am_opclasses();
        let dim = crate::local::pages::max_centroid_dimension();
        assert!(
            dim > 2000,
            "the page-derived cap this test is named after: {dim}"
        );
        let table = "rq_maxdim";
        // Not `rq_table`: a 2,037-d row cannot be STORAGE PLAIN, the
        // vector is TOASTed.
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let spec = tk::MixtureSpec {
            dim,
            components: 8,
            centre_norm: 2.0,
            offset_norm: 3.0,
            offset_components: 0,
            rank: 8,
            factor_std: 0.4,
            noise_norm: 0.8,
            scale_range: None,
        };
        let data = tk::mixture(&spec, 800, 40, 0x2037);
        rq_load(table, 1, &data.vectors, None);
        let index = rq_index(
            table,
            RQ_L2,
            "",
            "small_n_threshold = 100, seed = 2037",
        );
        let pages = rq_assert_pages_hold_reference_codes(
            &index,
            table,
            RQ_L2,
            false,
            60,
            &[],
        );
        assert_eq!(
            pages
                .lists
                .iter()
                .flatten()
                .next()
                .expect("a record")
                .bits
                .len(),
            2048 / 64,
            "D = 2,048 bits"
        );

        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();
        let truth = rq_exact(table, RQ_L2, "", &queries, 10);
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        rq_set_pool(10);
        let recall = rq_recall(
            &rq_via_index(table, RQ_L2, "", &queries, 10),
            &truth,
        );
        assert!(
            recall >= 0.95,
            "recall@10 at {dim} dimensions: {recall:.4}"
        );
    }

    /// A list page's code blocks are handed to the kernels in place
    /// (never copied), each block starting on a cache line of
    /// Postgres's page buffer: the rows of a 64-lane block are 64
    /// bytes.
    #[pg_test]
    fn rabitq_list_pages_hand_out_their_codes_in_place() {
        let (n, dim) = (600usize, 100usize);
        rq_native_table(
            "rq_inplace",
            RQ_L2,
            dim,
            n,
            0x1A1ACE,
            Some(&|id| id % 4),
        );
        let index = rq_index(
            "rq_inplace",
            RQ_L2,
            ", tenant",
            "small_n_threshold = 100, seed = 71",
        );
        rq_assert_format_3(&index);
        let mut seen = 0;
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            let meta = crate::local::metapage::read(rel);
            for head in
                crate::local::vacuum::read_list_heads(rel, &meta)
            {
                if head == crate::local::metapage::INVALID_BLOCK {
                    continue;
                }
                let buffer = pg_sys::ReadBufferExtended(
                    rel,
                    pg_sys::ForkNumber::MAIN_FORKNUM,
                    head,
                    pg_sys::ReadBufferMode::RBM_NORMAL,
                    std::ptr::null_mut(),
                );
                pg_sys::LockBuffer(
                    buffer,
                    pg_sys::BUFFER_LOCK_SHARE as _,
                );
                let contents = pg_sys::PageGetContents(
                    pg_sys::BufferGetPage(buffer),
                ) as *const u8;
                let buf = std::slice::from_raw_parts(
                    contents,
                    crate::local::metapage::usable_page_bytes(),
                );
                let page = crate::local::pages::ListPage::parse(
                    buf,
                    meta.code_bytes(),
                    meta.has_filter(),
                )
                .expect("a well-formed list page");
                assert!(page.n > 0, "a list head page holds records");
                for b in 0..page.n_blocks() {
                    let rows = page.block_rows(b);
                    assert_eq!(
                        rows.len(),
                        page.lanes() * meta.code_bytes()
                    );
                    assert!(
                        (rows.as_ptr() as usize).is_multiple_of(64),
                        "block {b} of page {head} starts on a cache \
                         line: {:p}",
                        rows.as_ptr()
                    );
                    assert!(
                        buf.as_ptr_range().contains(&rows.as_ptr()),
                        "the rows of block {b} borrow the page \
                         buffer"
                    );
                }
                pg_sys::UnlockReleaseBuffer(buffer);
                seen += 1;
            }
            pg_sys::RelationClose(rel);
        }
        assert!(seen > 10, "several lists were checked: {seen}");
    }

    // ---- format 3, and what a build that reads 3 does with older
    // native indexes ----

    /// One `ambulkdelete` and one `amvacuumcleanup` pass through
    /// Postgres's own entry points, with a callback that kills
    /// nothing: what each cycle of an autovacuum does to the index.
    fn nf_vacuum_cycle(
        index: &str,
        heap: &str,
    ) {
        unsafe extern "C-unwind" fn keep(
            _tid: *mut pg_sys::ItemPointerData,
            _state: *mut std::ffi::c_void,
        ) -> bool {
            false
        }
        const LOCK: pg_sys::LOCKMODE =
            pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;
        unsafe {
            let index_rel =
                pg_sys::index_open(am_format_oid(index), LOCK);
            let heap_rel =
                pg_sys::table_open(am_format_oid(heap), LOCK);
            let mut info: pg_sys::IndexVacuumInfo =
                std::mem::zeroed();
            info.index = index_rel;
            info.heaprel = heap_rel;
            info.message_level = pg_sys::DEBUG1 as i32;
            let stats = pg_sys::index_bulk_delete(
                &mut info,
                std::ptr::null_mut(),
                Some(keep),
                std::ptr::null_mut(),
            );
            pg_sys::index_vacuum_cleanup(&mut info, stats);
            pg_sys::table_close(heap_rel, LOCK);
            pg_sys::index_close(index_rel, LOCK);
        }
    }

    fn nf_warns_to_reindex(
        warnings: &[String],
        index: &str,
        what: &str,
    ) {
        assert!(
            warnings
                .iter()
                .any(|w| w.contains(index) && w.contains("REINDEX")),
            "{what}: a WARNING naming '{index}' and REINDEX is \
             expected, got {warnings:?}"
        );
    }

    fn nf_refused(
        error: SqlError,
        index: &str,
        format: u32,
    ) {
        let named = format!(
            "pg_cubelet index '{index}' has format version {format}"
        );
        assert_sql_error(
            &error,
            "55000",
            &[&named, "this build reads", "REINDEX it"],
        );
    }

    /// A native clustered index below format 3 (forced through the
    /// metapage word, as 0.9 and the sketch format left them) is
    /// refused per entry point, mode-aware: the planner walks away
    /// with one WARNING, scans and inserts raise 55000 with the
    /// REINDEX text, VACUUM warns and completes, `index_format`
    /// reports it without raising, and REINDEX repairs it.
    #[pg_test]
    fn native_format_old_clustered_index_is_refused_per_entry_point_until_reindex()
     {
        let table = "nf_old";
        let vectors = am_format_native(table, false);
        let index = format!("{table}_idx");
        let query = vector_literal(&vectors[7]);
        let before = nearest_ids(table, &vectors[7], 10, false);
        assert_eq!(am_format_of(&index), (Some(3), true));
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('{index}')
            "#
        ))
        .expect("schedule maintenance");

        am_format_set(&index, 2);
        assert_eq!(
            am_format_of(&index),
            (Some(2), false),
            "index_format reports it and does not raise"
        );

        let sql = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{query}'::vector
                LIMIT 3
            "#
        );
        Spi::run("SET enable_seqscan = on").expect("default planner");
        let (_, warnings) = capture_warnings(|| explain_lines(&sql));
        nf_warns_to_reindex(&warnings, &index, "the planner");

        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        nf_refused(sql_error(&sql), &index, 2);
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        nf_refused(
            sql_error(&format!(
                r#"
                    INSERT INTO {table} (id, embedding)
                        VALUES (9000, '{query}'::vector)
                "#
            )),
            &index,
            2,
        );

        let (_, warnings) =
            capture_warnings(|| nf_vacuum_cycle(&index, table));
        nf_warns_to_reindex(&warnings, &index, "VACUUM");

        Spi::run(
            r#"
                SELECT
                    *
                FROM
                    cubelet.maintenance_status ()
            "#,
        )
        .expect("maintenance_status skips an unreadable index");
        let (drift, warnings) = capture_warnings(|| {
            Spi::run(&format!(
                r#"
                    SELECT
                        *
                    FROM
                        cubelet.index_drift ('{index}')
                "#
            ))
        });
        drift.expect("index_drift skips an unreadable index");
        nf_warns_to_reindex(&warnings, &index, "index_drift");

        Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
        assert_eq!(am_format_of(&index), (Some(3), true));
        assert_eq!(
            nearest_ids(table, &vectors[7], 10, false),
            before
        );
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9000, '{query}'::vector)
            "#
        ))
        .expect("insert after REINDEX");
    }

    #[pg_test]
    fn native_format_old_flat_index_is_refused_too() {
        install_am_opclasses();
        let table = "nf_flat";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (4))
            "#
        ))
        .expect("create table");
        let vectors = deterministic_clustered_vectors(77, 100, 4, 5);
        bulk_insert_vectors(table, &vectors);
        let index = format!("{table}_idx");
        Spi::run(&format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', seed = \
             77)"
        ))
        .expect("create flat native index");
        let is_flat = unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            let flat = crate::local::metapage::read(rel).is_flat;
            pg_sys::RelationClose(rel);
            flat
        };
        assert!(
            is_flat,
            "fixture: 100 rows stay below small_n_threshold"
        );
        assert_eq!(
            am_format_of(&index),
            (Some(3), true),
            "a flat index is format 3 too"
        );

        am_format_set(&index, 2);
        assert_eq!(am_format_of(&index), (Some(2), false));
        let query = vector_literal(&vectors[3]);
        let sql = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{query}'::vector
                LIMIT 3
            "#
        );
        let (_, warnings) = capture_warnings(|| explain_lines(&sql));
        nf_warns_to_reindex(&warnings, &index, "the planner");
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        nf_refused(sql_error(&sql), &index, 2);
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        nf_refused(
            sql_error(&format!(
                r#"
                    INSERT INTO {table} (id, embedding)
                        VALUES (9000, '{query}'::vector)
                "#
            )),
            &index,
            2,
        );

        Spi::run(&format!("REINDEX INDEX {index}"))
            .expect("REINDEX is instant for a flat index");
        assert_eq!(am_format_of(&index), (Some(3), true));
        assert_eq!(
            nearest_ids(table, &vectors[3], 1, false),
            vec![4]
        );
    }

    /// Where the planner picks the index (50k x 16-d, as in
    /// `am_costestimate_planner_picks_...`), an old native index
    /// gets the disabled cost: the plan flips to a seqscan, with one
    /// WARNING per backend.
    #[pg_test]
    fn native_format_planner_walks_away_from_an_old_index_where_it_would_win()
     {
        install_am_opclasses();
        let table = "nf_planner";
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id bigint PRIMARY KEY,
                    embedding vector (16))
            "#
        ))
        .expect("create table");
        insert_random_vectors(table, 50_000, 16);
        let index = format!("{table}_idx");
        Spi::run(&format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 1000, rescore_multiplier = 2)"
        ))
        .expect("create clustered native index");
        Spi::run(&format!("ANALYZE {table}")).expect("analyze");
        assert_eq!(am_format_of(&index), (Some(3), true));
        let sql = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '[{}]'::vector
                LIMIT 10
            "#,
            vec!["0.5"; 16].join(",")
        );
        let plan = explain_lines(&sql).join("\n");
        assert!(
            plan.contains(&index),
            "premise: a current index wins here: {plan}"
        );

        am_format_set(&index, 2);
        let (plan, warnings) =
            capture_warnings(|| explain_lines(&sql));
        let plan = plan.join("\n");
        assert!(
            plan.contains("Seq Scan") && !plan.contains(&index),
            "the planner must walk away from the old index: {plan}"
        );
        nf_warns_to_reindex(&warnings, &index, "the planner");
        let (_, again) = capture_warnings(|| explain_lines(&sql));
        assert!(
            !again.iter().any(|w| w.contains("REINDEX")),
            "one WARNING per backend: {again:?}"
        );
    }

    /// An index the remote engine built (mode byte 1, forced here) is
    /// refused by name: the planner walks away with one WARNING,
    /// scans and inserts raise 55000 with the way out, VACUUM warns
    /// and completes, `index_format` reports it unreadable
    /// without raising, and so is a 0.3 (v1) page. DROP INDEX and
    /// `cubelet.create_index` give a native index on the same column.
    #[pg_test]
    fn native_format_remote_engine_index_is_refused_by_name() {
        let table = "nf_remote";
        let vectors = am_format_native(table, false);
        let index = format!("{table}_idx");
        let query = vector_literal(&vectors[7]);
        am_format_mark_remote(&index);
        assert_eq!(am_format_of(&index), (Some(3), false));

        let named = format!(
            "pg_cubelet index '{index}' was built by the remote \
             engine"
        );
        let refused = |error: SqlError| {
            assert_sql_error(&error, "55000", &[&named]);
            assert_sql_hint(&error, "DROP INDEX");
        };
        let sql = format!(
            r#"
                SELECT
                    id
                FROM
                    {table}
                ORDER BY
                    embedding <-> '{query}'::vector
                LIMIT 3
            "#
        );
        let (_, warnings) = capture_warnings(|| explain_lines(&sql));
        assert!(
            warnings.iter().any(|w| w.contains(&named)),
            "the planner: {warnings:?}"
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        refused(sql_error(&sql));
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        refused(sql_error(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9000, '{query}'::vector)
            "#
        )));
        let (_, warnings) =
            capture_warnings(|| nf_vacuum_cycle(&index, table));
        assert!(
            warnings.iter().any(|w| w.contains(&named)),
            "VACUUM: {warnings:?}"
        );

        am_format_write(&index, 0, 1);
        assert_eq!(
            am_format_of(&index),
            (Some(1), false),
            "a 0.3 (v1) page is a remote index too"
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        refused(sql_error(&sql));
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");

        Spi::run(&format!("DROP INDEX {index}")).expect("DROP INDEX");
        Spi::run(&format!(
            r#"
                SELECT
                    cubelet.create_index ('{table}', 'embedding',
                        'l2', '{index}')
            "#
        ))
        .expect("create_index");
        assert_eq!(am_format_of(&index), (Some(3), true));
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                    VALUES (9000, '{query}'::vector)
            "#
        ))
        .expect("insert into the native index");
    }

    /// `cubelet.reindex_native_indexes()` (shipped in the upgrade
    /// script) rebuilds every native-mode pg_cubelet index that
    /// is below format 3 and leaves the rest alone.
    #[pg_test]
    fn native_format_reindex_native_indexes_repairs_the_old_ones_and_skips_the_rest()
     {
        let plain = am_format_native("nf_fix_plain", false);
        let filtered = am_format_native("nf_fix_filtered", true);
        am_format_native("nf_fix_remote", false);
        am_format_mark_remote("nf_fix_remote_idx");
        let before_plain =
            nearest_ids("nf_fix_plain", &plain[5], 10, false);
        let before_filtered =
            nearest_ids("nf_fix_filtered", &filtered[5], 10, false);

        for index in [
            "nf_fix_plain_idx",
            "nf_fix_filtered_idx",
            "nf_fix_remote_idx",
        ] {
            am_format_set(index, 2);
        }
        assert_eq!(
            am_format_of("nf_fix_plain_idx"),
            (Some(2), false)
        );
        assert_eq!(
            am_format_of("nf_fix_filtered_idx"),
            (Some(2), false)
        );

        assert_eq!(
            reindex_rows(true),
            [
                (
                    "public.nf_fix_filtered_idx".to_string(),
                    "stale".to_string()
                ),
                (
                    "public.nf_fix_plain_idx".to_string(),
                    "stale".to_string()
                ),
            ],
            "a dry run lists the two native indexes, not the remote \
             one"
        );
        assert_eq!(
            reindex_rows(false),
            [
                (
                    "public.nf_fix_filtered_idx".to_string(),
                    "rebuilt".to_string()
                ),
                (
                    "public.nf_fix_plain_idx".to_string(),
                    "rebuilt".to_string()
                ),
            ]
        );
        assert_eq!(am_format_of("nf_fix_plain_idx"), (Some(3), true));
        assert_eq!(
            am_format_of("nf_fix_filtered_idx"),
            (Some(3), true)
        );
        assert_eq!(
            am_format_of("nf_fix_remote_idx"),
            (Some(2), false),
            "a remote-engine index is not touched"
        );
        assert_eq!(
            nearest_ids("nf_fix_plain", &plain[5], 10, false),
            before_plain
        );
        assert_eq!(
            nearest_ids("nf_fix_filtered", &filtered[5], 10, false),
            before_filtered
        );

        assert!(
            reindex_rows(false).is_empty(),
            "a second call finds nothing to do"
        );
        assert_eq!(am_format_of("nf_fix_plain_idx"), (Some(3), true));
    }

    /// `(index_name, outcome)` of every row
    /// `cubelet.reindex_native_indexes(dry_run)` returns.
    fn reindex_rows(dry_run: bool) -> Vec<(String, String)> {
        Spi::connect(|client| {
            let rows = client
                .select(
                    &format!(
                        r#"
                            SELECT
                                index_name,
                                outcome
                            FROM
                                cubelet.reindex_native_indexes (
                                    {dry_run})
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("reindex_native_indexes");
            rows.map(|row| {
                let text = |column| {
                    let value = row
                        .get_by_name::<String, _>(column)
                        .expect("read the row");
                    value.expect("a text column is never NULL here")
                };
                (text("index_name"), text("outcome"))
            })
            .collect()
        })
    }

    /// The rebuilds follow the listing by minutes, so an index can be
    /// gone by then: of three stale indexes the one dropped in
    /// between is `skipped` and the other two are rebuilt, locks and
    /// all, in the same call.
    #[pg_test]
    fn native_format_reindex_native_indexes_skips_an_index_dropped_after_the_listing()
     {
        use crate::maintain::Reindexed::{Rebuilt, Skipped};
        for table in ["nf_gone_a", "nf_gone_b", "nf_gone_c"] {
            am_format_native(table, false);
            am_format_set(&format!("{table}_idx"), 2);
        }
        let listed = crate::maintain::stale_native_indexes();
        assert_eq!(
            listed,
            [
                "public.nf_gone_a_idx",
                "public.nf_gone_b_idx",
                "public.nf_gone_c_idx"
            ]
        );
        Spi::run("DROP INDEX nf_gone_b_idx")
            .expect("dropped after the listing");

        let done =
            crate::maintain::rebuild_native_indexes(listed, false);

        let done: Vec<(&str, _)> = done
            .iter()
            .map(|(name, o)| (name.as_str(), *o))
            .collect();
        assert_eq!(
            done,
            [
                ("public.nf_gone_a_idx", Rebuilt),
                ("public.nf_gone_b_idx", Skipped),
                ("public.nf_gone_c_idx", Rebuilt),
            ]
        );
        assert_eq!(am_format_of("nf_gone_a_idx"), (Some(3), true));
        assert_eq!(am_format_of("nf_gone_c_idx"), (Some(3), true));
    }

    /// Only an index that is gone is skipped: any other failure
    /// aborts the call, naming the index (here a name that is a
    /// table, so REINDEX INDEX refuses it).
    #[pg_test]
    fn native_format_reindex_native_indexes_raises_what_is_not_a_vanished_index()
     {
        Spi::run(
            r#"
                CREATE TABLE nf_not_an_index (
                    id int)
            "#,
        )
        .expect("create table");

        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            crate::maintain::rebuild_native_indexes(
                vec!["public.nf_not_an_index".to_string()],
                false,
            );
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();

        let message = outcome.expect_err(
            "not skipped: the name is not a vanished index",
        );
        assert!(
            message.contains(
                "REINDEX INDEX public.nf_not_an_index failed"
            ) && message.contains("is not an index"),
            "message = {message}"
        );
    }

    /// The helper rebuilds only what the caller could `REINDEX`: a
    /// role that does not own the table lists and rebuilds
    /// nothing, the owner rebuilds it.
    #[pg_test]
    fn native_format_reindex_native_indexes_is_owner_gated() {
        let table = "nf_owner";
        am_format_native(table, false);
        let index = format!("{table}_idx");
        am_format_set(&index, 2);
        Spi::run("CREATE ROLE nf_stranger").expect("create role");
        Spi::run("GRANT USAGE ON SCHEMA cubelet TO nf_stranger")
            .expect("grant schema usage");

        Spi::run("SET ROLE nf_stranger")
            .expect("become a stranger to the table");
        let listed = Spi::get_one::<i64>(
            r#"
                SELECT
                    count(*)
                FROM
                    cubelet.reindex_native_indexes (TRUE)
            "#,
        )
        .expect("the stranger's dry run");
        let rebuilt = Spi::get_one::<i64>(
            r#"
                SELECT
                    count(*)
                FROM
                    cubelet.reindex_native_indexes ()
            "#,
        )
        .expect("the stranger's call");
        Spi::run("RESET ROLE").expect("back to the owner");
        assert_eq!(
            (listed, rebuilt),
            (Some(0), Some(0)),
            "a stranger sees and rebuilds nothing"
        );
        assert_eq!(
            am_format_of(&index),
            (Some(2), false),
            "still offline"
        );

        assert_eq!(
            reindex_rows(true),
            [(format!("public.{index}"), "stale".to_string())],
            "the owner's dry run"
        );
        assert_eq!(
            am_format_of(&index),
            (Some(2), false),
            "a dry run rebuilds nothing"
        );
        Spi::run(
            r#"
                SELECT
                    cubelet.reindex_native_indexes ()
            "#,
        )
        .expect("the owner rebuilds");
        assert_eq!(am_format_of(&index), (Some(3), true));
    }

    // ---- calibrated defaults ----

    #[derive(Debug, PartialEq)]
    struct CalibRow {
        nprobe: Option<i32>,
        pool: Option<i32>,
        calib_nprobe: Option<i32>,
        calib_pool: Option<i32>,
        calib_recall: Option<f32>,
        calib_samples: i32,
        target_recall: Option<f32>,
        calib_reached: Option<bool>,
    }

    fn calib_of(index: &str) -> CalibRow {
        Spi::connect(|client| {
            let row = client
                .select(
                    &format!(
                        r#"
                            SELECT
                                *
                            FROM
                                cubelet.index_calibration ('{index}')
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("index_calibration")
                .next()
                .expect("one row");
            CalibRow {
                nprobe: row.get_by_name("nprobe").unwrap(),
                pool: row.get_by_name("pool").unwrap(),
                calib_nprobe: row
                    .get_by_name("calib_nprobe")
                    .unwrap(),
                calib_pool: row.get_by_name("calib_pool").unwrap(),
                calib_recall: row
                    .get_by_name("calib_recall")
                    .unwrap(),
                calib_samples: row
                    .get_by_name("calib_samples")
                    .unwrap()
                    .unwrap(),
                target_recall: row
                    .get_by_name("target_recall")
                    .unwrap(),
                calib_reached: row
                    .get_by_name("calib_reached")
                    .unwrap(),
            }
        })
    }

    /// Two standard errors of a recall measured on 200 queries (0.007
    /// each), plus room for the kernels of one CPU ranking a tie
    /// differently from another's.
    const CALIB_TOLERANCE: f64 = 0.02;

    fn calib_literals(queries: &[Vec<f32>]) -> Vec<String> {
        queries.iter().map(|q| rq_literal(q)).collect()
    }

    /// The recall of the index at its defaults against the exact
    /// seqscan.
    fn calib_measure(
        table: &str,
        metric: RqMetric,
        queries: &[Vec<f32>],
    ) -> f64 {
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        let queries = calib_literals(queries);
        rq_assert_uses_index(table, metric, "", &queries[0]);
        let truth = rq_exact(table, metric, "", &queries, 10);
        rq_recall(
            &rq_via_index(table, metric, "", &queries, 10),
            &truth,
        )
    }

    fn calib_assert_reaches_target(
        label: &str,
        table: &str,
        index: &str,
        metric: RqMetric,
        queries: &[Vec<f32>],
        rows: usize,
    ) -> CalibRow {
        let row = calib_of(index);
        let (nprobe, pool) = (row.calib_nprobe, row.calib_pool);
        assert_eq!(
            row.calib_samples as usize,
            crate::local::calibrate::sample_size(rows),
            "{label}: {row:?}"
        );
        assert_eq!(row.calib_reached, Some(true), "{label}: {row:?}");
        assert!(
            f64::from(row.calib_recall.expect("calibrated"))
                >= 0.95 + crate::local::calibrate::CALIB_OFFSET,
            "{label}: the sample reaches the target plus the \
             offset: {row:?}"
        );
        assert_eq!(
            (row.nprobe, row.pool),
            (nprobe, pool),
            "{label}: defaults are the calibration"
        );
        assert_eq!(row.target_recall, Some(0.95));
        let recall = calib_measure(table, metric, queries);
        eprintln!(
            "calibration {label}: probe {nprobe:?} pool {pool:?}, \
             sample recall {:?}, recall@10 on fresh queries \
             {recall:.4}",
            row.calib_recall
        );
        assert!(
            recall >= 0.95 - CALIB_TOLERANCE,
            "{label}: recall@10 at the calibrated defaults is \
             {recall:.4} ({row:?})"
        );
        row
    }

    fn calib_rq_case(name: &str) {
        let case = rq_case(name);
        let n = 20_000;
        let data = tk::mixture(&case.spec, n, 200, case.data_seed);
        let table = format!("calib_{name}");
        rq_table(&table, case.spec.dim, "");
        rq_load(&table, 1, &data.vectors, None);
        let index = rq_index(
            &table,
            case.metric,
            "",
            &format!("seed = {}", case.index_seed),
        );
        calib_assert_reaches_target(
            name,
            &table,
            &index,
            case.metric,
            &data.queries,
            n,
        );
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_mixture_768_cosine() {
        calib_rq_case("mixture_768_cosine");
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_unnormalised_128_l2() {
        calib_rq_case("unnormalised_128_l2");
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_offset_cluster_256_ip() {
        calib_rq_case("offset_cluster_256_ip");
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_unnormalised_cosine_200() {
        calib_rq_case("unnormalised_cosine_200");
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_common_offset_256_ip() {
        calib_rq_case("common_offset_256_ip");
    }

    fn calib_weak_mixture(dim: usize) -> tk::MixtureSpec {
        tk::MixtureSpec {
            dim,
            components: 50,
            centre_norm: 1.0,
            offset_norm: 0.0,
            offset_components: 0,
            rank: 4,
            factor_std: (0.3f64 / 4.0).sqrt(),
            noise_norm: 2.5,
            scale_range: None,
        }
    }

    fn calib_uniform(
        seed: u64,
        n: usize,
        dim: usize,
    ) -> Vec<Vec<f32>> {
        let mut rng = tk::Rng::new(seed);
        (0..n)
            .map(|_| (0..dim).map(|_| rng.uniform() as f32).collect())
            .collect()
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_a_64d_set() {
        let n = 20_000;
        let data =
            tk::mixture(&calib_weak_mixture(64), n, 200, 0x64D);
        rq_table("calib_64d", 64, "");
        rq_load("calib_64d", 1, &data.vectors, None);
        let index = rq_index("calib_64d", RQ_L2, "", "seed = 64");
        calib_assert_reaches_target(
            "64-d",
            "calib_64d",
            &index,
            RQ_L2,
            &data.queries,
            n,
        );
    }

    #[pg_test]
    fn native_calib_reaches_the_target_on_a_24d_set() {
        let n = 20_000;
        let vectors = calib_uniform(0x24D, n, 24);
        let queries = calib_uniform(0x24E, 200, 24);
        rq_table("calib_24d", 24, "");
        rq_load("calib_24d", 1, &vectors, None);
        let index = rq_index("calib_24d", RQ_L2, "", "seed = 24");
        calib_assert_reaches_target(
            "24-d",
            "calib_24d",
            &index,
            RQ_L2,
            &queries,
            n,
        );
    }

    fn calib_raw_u32(
        index: &str,
        offset: usize,
    ) -> u32 {
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let bytes: Vec<u8> = Spi::get_one::<Vec<u8>>(&format!(
            r#"
                SELECT
                    substr(get_raw_page ('{index}', 'main', 0), {}, 4)
            "#,
            offset + 1
        ))
        .expect("raw page bytes")
        .expect("not NULL");
        u32::from_le_bytes(bytes.try_into().expect("4 bytes"))
    }

    const PAGE_HEADER: usize = 24;

    fn calib_code_bits(index: &str) -> u32 {
        calib_raw_u32(index, PAGE_HEADER + 20)
    }

    #[pg_test]
    fn native_calib_min_code_width_64d_ranks_at_pool_300_like_a_wide_code()
     {
        let n = 20_000;
        let data =
            tk::mixture(&calib_weak_mixture(64), n, 200, 0x64D);
        rq_table("calib_w64", 64, "");
        rq_load("calib_w64", 1, &data.vectors, None);
        let index = rq_index("calib_w64", RQ_L2, "", "seed = 64");
        assert_eq!(
            calib_code_bits(&index),
            256,
            "a 64-d column gets 256-bit codes"
        );
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe every list");
        Spi::run("SET cubelet.rescore_multiplier = 3")
            .expect("pool 300");
        let recall = calib_measure("calib_w64", RQ_L2, &data.queries);
        eprintln!(
            "min code width, 64-d, pool 300, every list: recall@10 \
             {recall:.4}"
        );
        assert!(
            recall >= 0.95,
            "recall@10 at pool 300 over every list: {recall:.4}"
        );
    }

    #[pg_test]
    fn native_calib_min_code_width_stored_codes_are_256_bits_up_to_256_dimensions()
     {
        install_am_opclasses();
        for (dim, bits, per_page) in [
            (8usize, 256u32, 150i32),
            (24, 256, 150),
            (64, 256, 150),
            (200, 256, 150),
            (256, 256, 150),
            (257, 320, 128),
        ] {
            let table = format!("calib_width_{dim}");
            Spi::run(&format!(
                r#"
                    CREATE TABLE {table} (
                        id bigint PRIMARY KEY,
                        embedding vector ({dim}))
                "#
            ))
            .expect("create table");
            bulk_insert_vectors(
                &table,
                &deterministic_clustered_vectors(5, 400, dim, 4),
            );
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = 'local', \
                 small_n_threshold = 100, seed = 5, n_lists = 1)"
            ))
            .expect("create index");
            assert_eq!(
                calib_code_bits(&format!("{table}_idx")),
                bits,
                "d = {dim}"
            );
            let first_page = Spi::get_one::<i32>(&format!(
                r#"
                    SELECT
                        n_records
                    FROM
                        cubelet._debug_local_list_pages (
                            '{table}_idx')
                    ORDER BY
                        blkno
                    LIMIT 1
                "#
            ))
            .expect("list page query")
            .expect("one list page");
            assert_eq!(
                first_page, per_page,
                "d = {dim}: records on a full list page"
            );
        }
    }

    fn calib_clustered_table(
        table: &str,
        dim: usize,
        n: usize,
        seed: u64,
    ) -> tk::Mixture {
        let spec = tk::MixtureSpec {
            dim,
            components: 20,
            centre_norm: 1.0,
            offset_norm: 0.0,
            offset_components: 0,
            rank: 8,
            factor_std: (0.5f64 / 8.0).sqrt(),
            noise_norm: 0.6,
            scale_range: None,
        };
        let data = tk::mixture(&spec, n, 100, seed);
        rq_table(table, dim, "");
        rq_load(table, 1, &data.vectors, None);
        data
    }

    #[pg_test]
    fn native_calib_is_deterministic_and_identical_for_any_build_parallelism()
     {
        calib_clustered_table("calib_det", 32, 6_000, 0xDE7);
        let build = |index: &str| {
            Spi::run(&format!(
                "CREATE INDEX {index} ON calib_det USING cubelet \
                 (embedding vector_l2_ops) WITH (mode = 'local', \
                 seed = 42, small_n_threshold = 100)"
            ))
            .expect("create index");
            calib_of(index)
        };
        let first = build("calib_det_a");
        assert!(first.calib_samples > 0, "{first:?}");
        assert_eq!(
            build("calib_det_b"),
            first,
            "two builds, one seed, one calibration"
        );
        for workers in [0, 1, 5] {
            Spi::run(&format!(
                "SET cubelet.build_parallelism = {workers}"
            ))
            .expect("set workers");
            Spi::run("REINDEX INDEX calib_det_a").expect("reindex");
            assert_eq!(
                calib_of("calib_det_a"),
                first,
                "{workers} build workers"
            );
        }
        Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
            .expect("create pageinspect");
        let payload = |index: &str| {
            Spi::get_one::<Vec<u8>>(&format!(
                r#"
                    SELECT
                        substr(get_raw_page ('{index}', 'main', 0),
                            {}, 88)
                "#,
                PAGE_HEADER + 1
            ))
            .expect("page")
            .expect("not NULL")
        };
        assert_eq!(
            payload("calib_det_a"),
            payload("calib_det_b"),
            "the metapage payloads are byte for byte equal"
        );
    }

    #[pg_test]
    fn native_calib_samples_follow_the_rule_and_cost_less_than_the_build_at_300k_rows()
     {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE calib_300k (
                    id bigint PRIMARY KEY,
                    embedding vector (8))
            "#,
        )
        .expect("create table");
        Spi::run(
            r#"
                SELECT
                    setseed(0.42)
            "#,
        )
        .expect("seed random()");
        Spi::run(
            r#"
                INSERT INTO calib_300k
                SELECT
                    g,
                    ARRAY[c.x + random(), c.x - random(), c.y +
                        random(), c.y - random(), c.z + random(), c.z
                        - random(), c.w + random(), c.w -
                        random()]::real[]::vector
                FROM
                    generate_series(1, 300000) g,
                    LATERAL (
                        SELECT
                            (g % 50) * 10.0 AS x,
                            ((g % 50) * 7 % 50) * 10.0 AS y,
                            ((g % 50) * 13 % 50) * 10.0 AS z,
                            ((g % 50) * 17 % 50) * 10.0 AS w) c
            "#,
        )
        .expect("load 300k rows");
        // A target the first probe count reaches: the time is the
        // exact pass, which scales with the build's own
        // distance work whatever the CPU's popcount kernel costs.
        let started = std::time::Instant::now();
        let (_, notices) = capture_notices(|| {
            Spi::run(
                "CREATE INDEX calib_300k_idx ON calib_300k USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local', seed = 5, n_lists = 128, target_recall = \
                 0.5)",
            )
            .expect("create index");
        });
        let build_seconds = started.elapsed().as_secs_f64();
        let row = calib_of("calib_300k_idx");
        assert_eq!(
            row.calib_samples as usize,
            crate::local::calibrate::sample_size(300_000)
        );
        assert_eq!(row.calib_samples, 200);
        let notice = notices
            .iter()
            .find(|m| m.contains("sample queries"))
            .unwrap_or_else(|| {
                panic!(
                    "a NOTICE reports the calibration: {notices:?}"
                )
            });
        let seconds: f64 = notice
            .rsplit('(')
            .next()
            .and_then(|tail| tail.strip_suffix(" s)"))
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                panic!("the NOTICE ends in its duration: {notice}")
            });
        eprintln!(
            "300k rows: build {build_seconds:.1} s, calibration \
             {seconds:.2} s: {notice}"
        );
        assert!(
            seconds < build_seconds,
            "calibration took {seconds:.2} s of a \
             {build_seconds:.2} s build"
        );
    }

    fn calib_scan_stats(
        table: &str,
        where_sql: &str,
        query: &[f32],
    ) -> (i32, i64) {
        let q = rq_literal(query);
        rq_via_index(
            table,
            RQ_L2,
            where_sql,
            std::slice::from_ref(&q),
            10,
        );
        let stats = scan_stats();
        (stats.lists_probed, stats.rescored)
    }

    #[pg_test]
    fn native_calib_session_settings_and_the_reloption_win_over_the_calibration()
     {
        let data =
            calib_clustered_table("calib_ovr", 32, 8_000, 0x0E);
        let index = rq_index(
            "calib_ovr",
            RQ_L2,
            "",
            "seed = 9, small_n_threshold = 100",
        );
        let row = calib_of(&index);
        let (nprobe, pool) =
            (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
        let n_lists = index_meta(&index).n_lists as i32;
        let query = &data.queries[0];

        let (lists, rescored) =
            calib_scan_stats("calib_ovr", "", query);
        assert_eq!(lists, nprobe, "the calibrated probe count");
        assert!(
            (1..=i64::from(pool)).contains(&rescored),
            "{rescored} rows of a {pool} pool"
        );

        Spi::run("SET cubelet.scan_fraction = 0.5")
            .expect("scan_fraction");
        let (lists, _) = calib_scan_stats("calib_ovr", "", query);
        assert_eq!(
            (lists, nprobe == 45),
            (45, false),
            "half of {n_lists} lists wins"
        );
        Spi::run("RESET cubelet.scan_fraction").expect("reset");

        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("every list");
        Spi::run("SET cubelet.rescore_multiplier = 7")
            .expect("pool 700");
        let (lists, rescored) =
            calib_scan_stats("calib_ovr", "", query);
        assert_eq!(lists, n_lists);
        assert!(
            (100..=700).contains(&rescored),
            "the pool is the cap: {rescored}"
        );
        // The pool in force shows as the rows rescored when the early
        // stop does not cut it.
        Spi::run("SET cubelet.scan_prune = OFF").expect("whole pool");
        assert_eq!(
            calib_scan_stats("calib_ovr", "", query),
            (n_lists, 700)
        );
        Spi::run("RESET cubelet.scan_prune").expect("reset");
        Spi::run("RESET cubelet.scan_fraction").expect("reset");
        Spi::run("RESET cubelet.rescore_multiplier").expect("reset");
        assert_eq!(
            calib_scan_stats("calib_ovr", "", query).0,
            nprobe,
            "back to the calibration"
        );

        Spi::run("DROP INDEX calib_ovr_idx").expect("drop");
        Spi::run(
            "CREATE INDEX calib_ovr_pinned ON calib_ovr USING \
             cubelet (embedding vector_l2_ops) WITH (mode = \
             'local', seed = 9, small_n_threshold = 100, \
             rescore_multiplier = 4)",
        )
        .expect("create the pinned index");
        let pinned = calib_of("calib_ovr_pinned");
        assert_eq!(
            (pinned.pool, pinned.calib_pool),
            (Some(400), Some(400)),
            "{pinned:?}"
        );
        let (lists, rescored) =
            calib_scan_stats("calib_ovr", "", query);
        assert_eq!(
            Some(lists),
            pinned.calib_nprobe,
            "the probe count is calibrated for the pinned pool"
        );
        assert!((1..=400).contains(&rescored), "{rescored}");
    }

    fn calib_assert_matches_sql(
        index: &str,
        filtered: bool,
    ) -> CalibRow {
        let row = calib_of(index);
        let meta = index_meta(index);
        assert_eq!(row.calib_nprobe, Some(meta.calib_nprobe as i32));
        assert_eq!(row.calib_pool, Some(meta.calib_pool as i32));
        assert_eq!(row.calib_samples, meta.calib_samples as i32);
        assert_eq!(row.calib_recall, Some(meta.calib_recall));
        assert_eq!(row.target_recall, Some(meta.target_recall));
        let at = |payload: usize| {
            calib_raw_u32(index, PAGE_HEADER + payload)
        };
        let words = if filtered {
            [at(72), at(76), at(80)]
        } else {
            [at(64), at(68), at(72)]
        };
        assert_eq!(
            at(32) as i32,
            row.calib_nprobe.unwrap(),
            "the probe count sits where nprobe sat"
        );
        assert_eq!(
            (words[0] & 0xFFFF) as i32,
            row.calib_pool.unwrap()
        );
        assert_eq!((words[0] >> 16) as i32, row.calib_samples);
        assert_eq!(
            f32::from_bits(words[1]),
            row.calib_recall.unwrap()
        );
        assert_eq!(
            f32::from_bits(words[2]),
            row.target_recall.unwrap()
        );
        assert_eq!(
            i64::from(at(84)),
            current_format_word(),
            "the format word is where it was"
        );
        row
    }

    #[pg_test]
    fn native_calib_metapage_round_trip_sql_columns_and_what_recalibrates()
     {
        let spec = tk::MixtureSpec {
            dim: 32,
            components: 20,
            centre_norm: 1.0,
            offset_norm: 0.0,
            offset_components: 0,
            rank: 8,
            factor_std: (0.5f64 / 8.0).sqrt(),
            noise_norm: 0.6,
            scale_range: None,
        };
        let data = tk::mixture(&spec, 6_000, 10, 0xA1);
        rq_table("calib_mp", 32, "");
        rq_load("calib_mp", 1, &data.vectors[..3_000], None);
        let index = rq_index(
            "calib_mp",
            RQ_L2,
            "",
            "seed = 3, small_n_threshold = 100",
        );
        let built = calib_assert_matches_sql(&index, false);
        assert_eq!(
            built.calib_samples as usize,
            crate::local::calibrate::sample_size(3_000)
        );

        rq_load("calib_mp", 3_001, &data.vectors[3_000..], None);
        assert_eq!(
            calib_of(&index),
            built,
            "inserts after the build do not recalibrate"
        );
        Spi::run(&format!("REINDEX INDEX {index}")).expect("reindex");
        let rebuilt = calib_assert_matches_sql(&index, false);
        assert_eq!(
            rebuilt.calib_samples as usize,
            crate::local::calibrate::sample_size(6_000)
        );
        assert_ne!(
            rebuilt.calib_samples, built.calib_samples,
            "a rebuild recalibrates"
        );

        rq_table("calib_mp_key", 32, ", tenant int4");
        rq_load(
            "calib_mp_key",
            1,
            &data.vectors[..3_000],
            Some(&|id| id % 4),
        );
        let keyed = rq_index(
            "calib_mp_key",
            RQ_L2,
            ", tenant",
            "seed = 3, small_n_threshold = 100",
        );
        calib_assert_matches_sql(&keyed, true);
    }

    #[pg_test]
    fn native_calib_flat_and_tiny_indexes_skip_and_report_the_090_constants()
     {
        let flat_data =
            calib_clustered_table("calib_flat", 16, 300, 0xF1);
        let flat = rq_index("calib_flat", RQ_L2, "", "seed = 1");
        assert_eq!(
            calib_of(&flat),
            CalibRow {
                nprobe: None,
                pool: None,
                calib_nprobe: None,
                calib_pool: None,
                calib_recall: None,
                calib_samples: 0,
                target_recall: None,
                calib_reached: None,
            }
        );
        assert!(index_meta(&flat).is_flat);
        let q = rq_literal(&flat_data.queries[0]);
        let exact = rq_exact(
            "calib_flat",
            RQ_L2,
            "",
            std::slice::from_ref(&q),
            10,
        );
        let found = rq_via_index(
            "calib_flat",
            RQ_L2,
            "",
            std::slice::from_ref(&q),
            10,
        );
        assert_eq!(found, exact, "a flat index scans exactly");

        let tiny_data =
            calib_clustered_table("calib_tiny", 16, 400, 0xF2);
        let tiny = rq_index(
            "calib_tiny",
            RQ_L2,
            "",
            "seed = 1, small_n_threshold = 100",
        );
        let meta = index_meta(&tiny);
        assert!(!meta.is_flat);
        let row = calib_of(&tiny);
        let legacy =
            crate::local::options::legacy_nprobe(meta.n_lists) as i32;
        assert_eq!(
            (row.calib_samples, row.calib_nprobe, row.calib_pool),
            (0, None, None)
        );
        assert_eq!(row.calib_reached, None);
        assert_eq!(
            (row.nprobe, row.pool, row.target_recall),
            (Some(legacy), Some(1000), Some(0.95))
        );
        let (lists, _) =
            calib_scan_stats("calib_tiny", "", &tiny_data.queries[0]);
        assert_eq!(
            lists, legacy,
            "a scan of an uncalibrated index probes the 0.9.0 count"
        );
    }

    #[pg_test]
    fn native_calib_target_recall_is_validated_and_reported() {
        calib_clustered_table("calib_tv", 16, 1_500, 0x7A);
        let create = |value: &str| {
            format!(
                "CREATE INDEX calib_tv_idx ON calib_tv USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local', small_n_threshold = 100, seed = 2, \
                 target_recall = {value})"
            )
        };
        for bad in [
            "0.49", "0", "1", "1.0", "0.9991", "-0.5", "100",
            "'high'",
        ] {
            let error = sql_error(&create(bad));
            assert_sql_error(&error, "22023", &["target_recall"]);
        }
        for (value, shown) in
            [("0.5", 0.5f32), ("0.999", 0.999), ("0.9", 0.9)]
        {
            Spi::run(&create(value)).expect("a target in range");
            assert_eq!(
                calib_of("calib_tv_idx").target_recall,
                Some(shown),
                "{value}"
            );
            Spi::run("DROP INDEX calib_tv_idx").expect("drop");
        }
        Spi::run(&create("0.95")).expect("default value");
        let error = sql_error(
            "ALTER INDEX calib_tv_idx SET (target_recall = 1.5)",
        );
        assert_sql_error(&error, "22023", &["target_recall"]);
        Spi::run(
            "ALTER INDEX calib_tv_idx SET (target_recall = 0.8)",
        )
        .expect("alter");
        assert_eq!(
            calib_of("calib_tv_idx").target_recall,
            Some(0.95),
            "the target applies at the next build"
        );
        Spi::run("REINDEX INDEX calib_tv_idx").expect("reindex");
        assert_eq!(calib_of("calib_tv_idx").target_recall, Some(0.8));
    }

    #[pg_test]
    fn native_calib_a_higher_target_costs_more_probes_and_rows() {
        let n = 8_000;
        rq_table("calib_tm", 24, "");
        rq_load("calib_tm", 1, &calib_uniform(0x7B, n, 24), None);
        let mut found = Vec::new();
        for target in ["0.80", "0.95", "0.99"] {
            Spi::run(&format!(
                "CREATE INDEX calib_tm_idx ON calib_tm USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local', small_n_threshold = 100, seed = 11, \
                 target_recall = {target})"
            ))
            .expect("create index");
            let row = calib_of("calib_tm_idx");
            let per_list = n as f64
                / f64::from(index_meta("calib_tm_idx").n_lists);
            let cost = crate::local::calibrate::pair_cost(
                row.calib_nprobe.unwrap() as u32,
                row.calib_pool.unwrap() as u32,
                per_list,
            );
            eprintln!(
                "target {target}: probe {:?} pool {:?} recall {:?} \
                 cost {cost:.0}",
                row.calib_nprobe, row.calib_pool, row.calib_recall
            );
            found.push((cost, row.calib_recall.unwrap()));
            Spi::run("DROP INDEX calib_tm_idx").expect("drop");
        }
        assert!(
            found[0].0 <= found[1].0 && found[1].0 <= found[2].0,
            "{found:?}"
        );
        assert!(
            found[0].0 < found[2].0,
            "a target of 0.99 must cost more than 0.80: {found:?}"
        );
        assert!(
            found[0].1 <= found[1].1 && found[1].1 <= found[2].1,
            "{found:?}"
        );
    }

    #[pg_test]
    fn native_calib_a_pushed_key_rescores_the_090_pool_and_an_unfiltered_scan_the_calibrated_one()
     {
        let spec = tk::MixtureSpec {
            dim: 16,
            components: 20,
            centre_norm: 1.0,
            offset_norm: 0.0,
            offset_components: 0,
            rank: 8,
            factor_std: (0.5f64 / 8.0).sqrt(),
            noise_norm: 0.6,
            scale_range: None,
        };
        let data = tk::mixture(&spec, 12_000, 20, 0x4B);
        rq_table("calib_key", 16, ", tenant int4");
        rq_load("calib_key", 1, &data.vectors, Some(&|id| id % 2));
        let index =
            rq_index("calib_key", RQ_L2, ", tenant", "seed = 21");
        let row = calib_of(&index);
        let (nprobe, pool) =
            (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
        assert!(
            pool < 1000,
            "premise: a calibrated pool below the 0.9.0 one: {row:?}"
        );
        let query = &data.queries[0];

        let (lists, rescored) =
            calib_scan_stats("calib_key", "", query);
        assert_eq!(lists, nprobe);
        assert!(
            (1..=i64::from(pool)).contains(&rescored),
            "{rescored} rows of a {pool} pool"
        );

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("mode H");
        // The pool in force shows as the rows rescored when the early
        // stop does not cut it.
        Spi::run("SET cubelet.scan_prune = OFF").expect("whole pool");
        let (_, rescored) =
            calib_scan_stats("calib_key", "WHERE tenant = 1", query);
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(
            rescored, 1000,
            "a pushed key keeps the 0.9.0 pool"
        );

        Spi::run("SET cubelet.rescore_multiplier = 2")
            .expect("pool 200");
        let (_, rescored) =
            calib_scan_stats("calib_key", "WHERE tenant = 1", query);
        assert_eq!(
            rescored, 200,
            "the session setting wins over a pushed key's pool"
        );
        Spi::run("RESET cubelet.rescore_multiplier").expect("reset");

        Spi::run("DROP INDEX calib_key_idx").expect("drop");
        Spi::run(
            "CREATE INDEX calib_key_pinned ON calib_key USING \
             cubelet (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', seed = 21, rescore_multiplier = 3)",
        )
        .expect("create the pinned index");
        let (_, rescored) =
            calib_scan_stats("calib_key", "WHERE tenant = 1", query);
        assert_eq!(
            rescored, 300,
            "a pinned pool applies to a pushed key"
        );
    }

    #[pg_test]
    fn native_calib_iterative_scans_keep_the_090_list_count() {
        let data = calib_clustered_table("calib_it", 32, 8_000, 0x17);
        let index = rq_index(
            "calib_it",
            RQ_L2,
            "",
            "seed = 31, small_n_threshold = 100",
        );
        let row = calib_of(&index);
        let n_lists = index_meta(&index).n_lists;
        let legacy =
            crate::local::options::legacy_nprobe(n_lists) as i32;
        let nprobe = row.calib_nprobe.unwrap();
        assert!(
            nprobe < legacy,
            "premise: the calibrated count is below the 0.9.0 one: \
             {row:?}"
        );

        assert_eq!(
            calib_scan_stats("calib_it", "", &data.queries[0]).0,
            nprobe
        );
        set_iterative_scan("relaxed_order");
        let q = rq_literal(&data.queries[0]);
        rq_via_index(
            "calib_it",
            RQ_L2,
            "",
            std::slice::from_ref(&q),
            10,
        );
        assert_eq!(
            scan_stats().lists_probed,
            legacy,
            "an iterative scan's first batch"
        );
        set_iterative_scan("off");
        assert_eq!(
            calib_scan_stats("calib_it", "", &data.queries[0]).0,
            nprobe
        );
    }

    #[pg_test]
    fn native_calib_sample_recall_is_the_recall_of_a_real_scan_of_the_same_rows()
     {
        let n = 6_000;
        let data = tk::mixture(&calib_weak_mixture(64), n, 10, 0xF1D);
        rq_table("calib_fid", 64, "");
        rq_load("calib_fid", 1, &data.vectors, None);
        let index = rq_index(
            "calib_fid",
            RQ_L2,
            "",
            "seed = 77, small_n_threshold = 100",
        );
        let row = calib_of(&index);
        let (nprobe, pool) =
            (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
        let n_lists = index_meta(&index).n_lists;
        let sample = crate::local::calibrate::sample_rows(
            n,
            row.calib_samples as usize,
            77,
        );
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            (f64::from(nprobe) - 0.5) / f64::from(n_lists)
        ))
        .expect("the calibrated probe count");
        Spi::run(&format!(
            "SET cubelet.rescore_multiplier = {}",
            pool / 100
        ))
        .expect("the pool");

        let queries: Vec<String> = sample
            .iter()
            .map(|&r| rq_literal(&data.vectors[r as usize]))
            .collect();
        let ids: Vec<i64> =
            sample.iter().map(|&r| i64::from(r) + 1).collect();
        let without_self = |found: Vec<Vec<i64>>| -> Vec<Vec<i64>> {
            found
                .into_iter()
                .zip(&ids)
                .map(|(rows, id)| {
                    rows.into_iter()
                        .filter(|r| r != id)
                        .take(10)
                        .collect()
                })
                .collect()
        };
        let truth = without_self(rq_exact(
            "calib_fid",
            RQ_L2,
            "",
            &queries,
            11,
        ));
        let found = without_self(rq_via_index(
            "calib_fid",
            RQ_L2,
            "",
            &queries,
            11,
        ));
        let measured = rq_recall(&found, &truth);
        eprintln!(
            "sample recall {:?}, the same rows through real scans \
             {measured:.4}",
            row.calib_recall
        );
        assert!(
            f64::from(row.calib_recall.unwrap()) < 1.0,
            "premise: the sample recall is not perfect: {row:?}"
        );
        assert!(
            (measured - f64::from(row.calib_recall.unwrap())).abs()
                <= 0.01,
            "calibration said {:?}, real scans of the same held-out \
             rows get {measured:.4}",
            row.calib_recall
        );
    }

    #[pg_test]
    fn native_calib_reports_a_target_the_pinned_pool_cannot_reach() {
        rq_table("calib_hard", 32, "");
        rq_load(
            "calib_hard",
            1,
            &calib_uniform(0x8D, 5_000, 32),
            None,
        );
        let (_, notices) = capture_notices(|| {
            Spi::run(
                "CREATE INDEX calib_hard_idx ON calib_hard USING \
                 cubelet (embedding vector_l2_ops) WITH (mode = \
                 'local', small_n_threshold = 100, seed = 4, \
                 rescore_multiplier = 1, target_recall = 0.999)",
            )
            .expect("create index");
        });
        let row = calib_of("calib_hard_idx");
        assert_eq!(
            row.calib_pool,
            Some(100),
            "the pinned pool stays: {row:?}"
        );
        assert_eq!(row.calib_reached, Some(false), "{row:?}");
        assert!(
            notices.iter().any(|m| m.contains("not reached")),
            "a NOTICE says the target was not reached: {notices:?}"
        );
        let q = rq_literal(&calib_uniform(0x8E, 1, 32)[0]);
        let found = rq_via_index(
            "calib_hard",
            RQ_L2,
            "",
            std::slice::from_ref(&q),
            10,
        );
        assert_eq!(found[0].len(), 10, "the index still answers");
    }

    #[pg_test]
    fn native_calib_index_calibration_wants_a_pg_cubelet_index_and_select_on_its_table()
     {
        calib_clustered_table("calib_acl", 16, 700, 0xAC);
        let index = rq_index(
            "calib_acl",
            RQ_L2,
            "",
            "seed = 8, small_n_threshold = 100",
        );
        assert!(calib_of(&index).calib_samples > 0);

        let error = sql_error(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_calibration ('calib_acl_pkey')
            "#,
        );
        assert!(
            error
                .message
                .contains("not a pg_cubelet access-method index"),
            "{error:?}"
        );

        Spi::run("CREATE ROLE calib_stranger").expect("create role");
        Spi::run("GRANT USAGE ON SCHEMA cubelet TO calib_stranger")
            .expect("grant schema usage");
        Spi::run("SET ROLE calib_stranger")
            .expect("become a stranger to the table");
        let error = sql_error(&format!(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_calibration ('{index}')
            "#
        ));
        Spi::run("RESET ROLE").expect("back to the owner");
        assert!(
            error.message.contains("insufficient privilege"),
            "{error:?}"
        );
    }

    // ---- calibration_queries: calibrate on a table of real queries
    // ----

    fn calq_spec(dim: usize) -> tk::MixtureSpec {
        tk::MixtureSpec {
            dim,
            components: 20,
            centre_norm: 1.0,
            offset_norm: 0.0,
            offset_components: 0,
            rank: 8,
            factor_std: (0.5f64 / 8.0).sqrt(),
            noise_norm: 0.6,
            scale_range: None,
        }
    }

    /// `name(id serial, embedding vector(dim))` holding `vectors`.
    fn calq_queries_table(
        name: &str,
        dim: usize,
        vectors: &[Vec<f32>],
    ) {
        Spi::run(&format!(
            r#"
                CREATE TABLE {name} (
                    id serial PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create the queries table");
        for chunk in vectors.chunks(250) {
            let values: Vec<String> = chunk
                .iter()
                .map(|v| format!("('{}')", rq_literal(v)))
                .collect();
            Spi::run(&format!(
                "INSERT INTO {name} (embedding) VALUES {}",
                values.join(",")
            ))
            .expect("load the queries");
        }
    }

    /// `table`: `n` clustered rows; `{table}_q`: `n_queries` queries
    /// drawn like them.
    fn calq_tables(
        table: &str,
        dim: usize,
        n: usize,
        n_queries: usize,
        seed: u64,
    ) -> tk::Mixture {
        let data = tk::mixture(&calq_spec(dim), n, n_queries, seed);
        rq_table(table, dim, "");
        rq_load(table, 1, &data.vectors, None);
        calq_queries_table(&format!("{table}_q"), dim, &data.queries);
        data
    }

    /// `CREATE INDEX` on `table` with `calibration_queries = queries`
    /// (nothing when `None`).
    fn calq_create_sql(
        index: &str,
        table: &str,
        queries: Option<&str>,
    ) -> String {
        let option = queries
            .map(|q| format!(", calibration_queries = '{q}'"))
            .unwrap_or_default();
        format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', seed = \
             7, small_n_threshold = 100{option})"
        )
    }

    fn calq_create(
        index: &str,
        table: &str,
        queries: Option<&str>,
    ) {
        Spi::run(&calq_create_sql(index, table, queries))
            .expect("create the index");
    }

    /// `(queries_source, queries_count)` of
    /// `cubelet.index_calibration(index)`.
    fn calq_source_of(index: &str) -> (Option<String>, i32) {
        Spi::connect(|client| {
            let row = client
                .select(
                    &format!(
                        r#"
                            SELECT
                                queries_source,
                                queries_count
                            FROM
                                cubelet.index_calibration ('{index}')
                        "#
                    ),
                    None,
                    &[],
                )
                .expect("index_calibration")
                .next()
                .expect("one row");
            (
                row.get_by_name::<String, _>("queries_source")
                    .unwrap(),
                row.get_by_name::<i32, _>("queries_count")
                    .unwrap()
                    .unwrap(),
            )
        })
    }

    fn calq_is(
        index: &str,
        source: &str,
        count: i32,
    ) {
        assert_eq!(
            calq_source_of(index),
            (Some(source.to_string()), count),
            "{index}"
        );
    }

    #[pg_test]
    fn native_calib_queries_are_drawn_from_the_named_table() {
        calq_tables("calq_basic", 16, 1_500, 300, 0xC0);
        calq_create("calq_basic_rows", "calq_basic", None);
        calq_is("calq_basic_rows", "rows", 0);
        let from_rows = calib_of("calq_basic_rows");
        assert_eq!(
            from_rows.calib_samples as usize,
            crate::local::calibrate::sample_size(1_500)
        );

        let (_, notices) = capture_notices(|| {
            calq_create(
                "calq_basic_a",
                "calq_basic",
                Some("public.calq_basic_q"),
            );
        });
        let first = calib_of("calq_basic_a");
        assert_eq!(
            first.calib_samples, 200,
            "up to 200 of 300 queries: {first:?}"
        );
        assert_eq!(first.calib_reached, Some(true), "{first:?}");
        assert_eq!(first.target_recall, Some(0.95));
        calq_is("calq_basic_a", "table", 200);
        assert!(
            notices.iter().any(|m| m.contains("reached")
                && m.contains(
                    "on 200 queries of public.calq_basic_q"
                )),
            "the NOTICE says what the pair was measured on: \
             {notices:?}"
        );

        calq_create(
            "calq_basic_b",
            "calq_basic",
            Some("public.calq_basic_q"),
        );
        assert_eq!(
            calib_of("calq_basic_b"),
            first,
            "one seed, one table, one calibration"
        );
        Spi::run("REINDEX INDEX calq_basic_a").expect("reindex");
        assert_eq!(
            calib_of("calq_basic_a"),
            first,
            "a rebuild draws the same queries"
        );
        calq_is("calq_basic_a", "table", 200);

        let shifted: Vec<Vec<f32>> =
            tk::mixture(&calq_spec(16), 10, 300, 0xC0)
                .queries
                .iter()
                .map(|q| q.iter().map(|x| x + 0.75).collect())
                .collect();
        calq_queries_table("calq_basic_shifted", 16, &shifted);
        calq_create(
            "calq_basic_s",
            "calq_basic",
            Some("public.calq_basic_shifted"),
        );
        let moved = calib_of("calq_basic_s");
        assert_eq!(moved.calib_samples, 200, "{moved:?}");
        assert_ne!(
            (moved.calib_nprobe, moved.calib_recall),
            (first.calib_nprobe, first.calib_recall),
            "queries away from the rows are what the build \
             measured: {moved:?} vs {first:?}"
        );
        calq_queries_table(
            "calq_basic_few",
            16,
            &tk::mixture(&calq_spec(16), 10, 120, 0xC2).queries,
        );
        calq_create(
            "calq_basic_c",
            "calq_basic",
            Some("public.calq_basic_few"),
        );
        let few = calib_of("calq_basic_c");
        assert_eq!(
            few.calib_samples, 120,
            "all of a table below 200: {few:?}"
        );
        calq_is("calq_basic_c", "table", 120);
    }

    #[pg_test]
    fn native_calib_queries_name_forms_and_the_default_column() {
        let data = calq_tables("calq_forms", 16, 1_200, 120, 0xC1);
        let default_form = "public.calq_forms_q";
        calq_create("calq_forms_a", "calq_forms", Some(default_form));
        let want = calib_of("calq_forms_a");
        calq_is("calq_forms_a", "table", 120);
        for (n, form) in [
            "public.calq_forms_q(embedding)",
            " Public . Calq_Forms_Q ( Embedding ) ",
            "\"public\".\"calq_forms_q\"(\"embedding\")",
        ]
        .into_iter()
        .enumerate()
        {
            let index = format!("calq_forms_f{n}");
            calq_create(&index, "calq_forms", Some(form));
            assert_eq!(calib_of(&index), want, "{form:?}");
        }
        Spi::run(
            "CREATE INDEX calq_forms_bare ON calq_forms USING \
             cubelet (embedding vector_l2_ops) WITH (mode = \
             'local', seed = 7, small_n_threshold = 100, \
             calibration_queries = public.calq_forms_q)",
        )
        .expect("an unquoted name is accepted");
        assert_eq!(calib_of("calq_forms_bare"), want);

        Spi::run(
            r#"
                CREATE TABLE "Calq Mixed" (
                    "Id" serial PRIMARY KEY,
                    "Emb" vector (16))
            "#,
        )
        .expect("create a mixed-case table");
        let values: Vec<String> = data
            .queries
            .iter()
            .map(|v| format!("('{}')", rq_literal(v)))
            .collect();
        Spi::run(&format!(
            "INSERT INTO \"Calq Mixed\" (\"Emb\") VALUES {}",
            values.join(",")
        ))
        .expect("load");
        calq_create(
            "calq_forms_quoted",
            "calq_forms",
            Some("public.\"Calq Mixed\"(\"Emb\")"),
        );
        assert_eq!(
            calib_of("calq_forms_quoted"),
            want,
            "the same queries"
        );

        Spi::run(
            r#"
                CREATE TABLE calq_two (
                    id serial PRIMARY KEY,
                    a vector (16),
                    b vector (16),
                    c vector (8))
            "#,
        )
        .expect("create a table with two matching columns");
        let rows: Vec<String> = data
            .queries
            .iter()
            .map(|v| {
                format!(
                    "('{0}', '{0}', '{1}')",
                    rq_literal(v),
                    rq_literal(&v[..8])
                )
            })
            .collect();
        Spi::run(&format!(
            "INSERT INTO calq_two (a, b, c) VALUES {}",
            rows.join(",")
        ))
        .expect("load");
        let error = sql_error(&calq_create_sql(
            "calq_forms_ambiguous",
            "calq_forms",
            Some("public.calq_two"),
        ));
        assert_sql_error(
            &error,
            "42702",
            &["2 vector(16) columns", "\"a\"", "\"b\""],
        );
        assert_sql_hint(&error, "public.calq_two(column)");
        calq_create(
            "calq_forms_b",
            "calq_forms",
            Some("public.calq_two(b)"),
        );
        assert_eq!(calib_of("calq_forms_b"), want);
        let error = sql_error(&calq_create_sql(
            "calq_forms_c",
            "calq_forms",
            Some("public.calq_two(c)"),
        ));
        assert_sql_error(
            &error,
            "42804",
            &["vector(8)", "vector(16)"],
        );
    }

    #[pg_test]
    fn native_calib_queries_are_refused_at_create_index_with_a_plain_message()
     {
        let data = calq_tables("calq_err", 16, 1_000, 80, 0xC3);
        let refused =
            |queries: &str, sqlstate: &str, parts: &[&str]| {
                let error = sql_error(&calq_create_sql(
                    "calq_err_idx",
                    "calq_err",
                    Some(queries),
                ));
                assert_sql_error(&error, sqlstate, parts);
                assert!(
                    error.message.starts_with(
                        "pg_cubelet: calibration_queries"
                    ),
                    "{error:?}"
                );
            };
        refused(
            "public.calq_nope",
            "42P01",
            &["\"public.calq_nope\" does not exist"],
        );
        refused("nosuch.calq_err_q", "42P01", &["does not exist"]);
        refused(
            "public.calq_err_q(nope)",
            "42703",
            &["no column \"nope\""],
        );
        refused("calq_err_q", "22023", &["must be schema.table"]);
        refused(
            "public.calq_err_q(a,b)",
            "22023",
            &["must be schema.table"],
        );
        refused(
            "public.calq_err_q_pkey",
            "42809",
            &["is not a table or view"],
        );

        Spi::run(
            r#"
                CREATE TABLE calq_err_text (
                    id serial PRIMARY KEY,
                    body text)
            "#,
        )
        .expect("table");
        refused(
            "public.calq_err_text",
            "42703",
            &["no vector column"],
        );
        refused(
            "public.calq_err_text(body)",
            "42804",
            &["has type text, not vector(16)"],
        );
        Spi::run(
            r#"
                CREATE TABLE calq_err_arr (
                    id serial PRIMARY KEY,
                    embedding real[])
            "#,
        )
        .expect("table");
        refused(
            "public.calq_err_arr",
            "42703",
            &["no vector column"],
        );

        Spi::run(
            r#"
                CREATE TABLE calq_err_dim (
                    id serial PRIMARY KEY,
                    embedding vector (8))
            "#,
        )
        .expect("table");
        refused(
            "public.calq_err_dim",
            "42804",
            &["no vector(16) column", "embedding vector(8)"],
        );
        refused(
            "public.calq_err_dim(embedding)",
            "42804",
            &["is vector(8)", "indexed column is vector(16)"],
        );

        calq_queries_table("calq_err_few", 16, &data.queries[..30]);
        refused(
            "public.calq_err_few",
            "22023",
            &["30 distinct queries", "at least 50"],
        );
        Spi::run(
            r#"
                CREATE TABLE calq_err_empty (
                    embedding vector (16))
            "#,
        )
        .expect("table");
        refused(
            "public.calq_err_empty",
            "22023",
            &["0 distinct queries"],
        );
        Spi::run(
            r#"
                CREATE TABLE calq_err_nulls (
                    embedding vector (16))
            "#,
        )
        .expect("table");
        Spi::run(
            r#"
                INSERT INTO calq_err_nulls
                SELECT
                    NULL
                FROM
                    generate_series(1, 90)
            "#,
        )
        .expect("rows of NULL");
        refused(
            "public.calq_err_nulls",
            "22023",
            &["0 distinct queries"],
        );

        Spi::run(
            r#"
                CREATE TABLE calq_err_mixed (
                    embedding vector)
            "#,
        )
        .expect("table");
        let rows: Vec<String> = data.queries[..60]
            .iter()
            .map(|v| format!("('{}')", rq_literal(v)))
            .collect();
        Spi::run(&format!(
            "INSERT INTO calq_err_mixed VALUES {}",
            rows.join(",")
        ))
        .expect("load");
        Spi::run(&format!(
            r#"
                INSERT INTO calq_err_mixed
                    VALUES ('{}')
            "#,
            rq_literal(&data.queries[0][..8])
        ))
        .expect("one query of another dimension");
        refused(
            "public.calq_err_mixed(embedding)",
            "42804",
            &["has 8 dimensions", "index has 16"],
        );
        refused(
            "public.calq_err_mixed",
            "42804",
            &["no vector(16) column"],
        );

        Spi::run(
            r#"
                CREATE VIEW calq_err_view AS
                SELECT
                    embedding
                FROM
                    calq_err_q
                WHERE
                    id > 10
            "#,
        )
        .expect("view");
        calq_create(
            "calq_err_ok",
            "calq_err",
            Some("public.calq_err_view"),
        );
        calq_is("calq_err_ok", "table", 70);

        let rows = calib_of("calq_err_ok");
        assert_eq!(rows.calib_samples, 70, "{rows:?}");

        refused(
            "public.calq_err(embedding)",
            "22023",
            &["is the indexed table itself"],
        );
        calq_queries_table("calq_err_big", 16, &data.queries[..60]);
        Spi::run(
            r#"
                UPDATE
                    pg_class
                SET
                    reltuples = 250000
                WHERE
                    oid = 'public.calq_err_big'::regclass
            "#,
        )
        .expect("pretend the table is large");
        refused(
            "public.calq_err_big",
            "22023",
            &["about 250000 rows"],
        );
        Spi::run(
            r#"
                CREATE TABLE calq_err_fresh (
                    embedding vector (16))
            "#,
        )
        .expect("table");
        Spi::run(
            r#"
                INSERT INTO calq_err_fresh
                SELECT
                    pg_catalog.array_fill(i::real, ARRAY[16])::vector
                FROM
                    generate_series(1, 100001) i
            "#,
        )
        .expect("load past the cap");
        assert_eq!(
            Spi::get_one::<f32>(
                r#"
                    SELECT
                        reltuples
                    FROM
                        pg_class
                    WHERE
                        oid = 'public.calq_err_fresh'::regclass
                "#
            ),
            Ok(Some(-1.0)),
            "premise: a table never vacuumed or analyzed has no \
             estimate"
        );
        refused(
            "public.calq_err_fresh",
            "22023",
            &["more than 100000 rows"],
        );
        // A stale estimate (10 rows at the last ANALYZE, a load
        // since) does not pass the cap.
        Spi::run(
            r#"
                CREATE TABLE calq_err_stale (
                    embedding vector (16))
            "#,
        )
        .expect("table");
        Spi::run(
            r#"
                INSERT INTO calq_err_stale
                SELECT
                    pg_catalog.array_fill(i::real, ARRAY[16])::vector
                FROM
                    generate_series(1, 10) i
            "#,
        )
        .expect("a few rows");
        Spi::run("ANALYZE calq_err_stale").expect("analyze");
        Spi::run(
            r#"
                INSERT INTO calq_err_stale
                SELECT
                    pg_catalog.array_fill(i::real, ARRAY[16])::vector
                FROM
                    generate_series(11, 100001) i
            "#,
        )
        .expect("load past the cap");
        assert_eq!(
            Spi::get_one::<f32>(
                r#"
                    SELECT
                        reltuples
                    FROM
                        pg_class
                    WHERE
                        oid = 'public.calq_err_stale'::regclass
                "#
            ),
            Ok(Some(10.0)),
            "premise: the estimate is stale"
        );
        refused(
            "public.calq_err_stale",
            "22023",
            &["more than 100000 rows"],
        );

        // A foreign table is refused before anything is read from it.
        Spi::run("CREATE FOREIGN DATA WRAPPER calq_err_fdw")
            .expect("a wrapper with no handler");
        Spi::run(
            "CREATE SERVER calq_err_srv FOREIGN DATA WRAPPER \
             calq_err_fdw",
        )
        .expect("server");
        Spi::run(
            r#"
                CREATE FOREIGN TABLE calq_err_foreign (
                    embedding vector (16))
                SERVER calq_err_srv
            "#,
        )
        .expect("foreign table");
        refused(
            "public.calq_err_foreign",
            "42809",
            &["is a foreign table"],
        );

        // ALTER INDEX ... SET checks the shape only: the table is
        // read at the next rebuild.
        let error = sql_error(
            "ALTER INDEX calq_err_ok SET (calibration_queries = \
             'queries')",
        );
        assert_sql_error(&error, "22023", &["must be schema.table"]);
        Spi::run(
            "ALTER INDEX calq_err_ok SET (calibration_queries = \
             'public.not_yet')",
        )
        .expect("a name that does not exist yet is accepted");
    }

    #[pg_test]
    fn native_calib_queries_a_rebuild_falls_back_to_rows_with_a_warning()
     {
        calq_tables("calq_fb", 16, 1_200, 100, 0xC4);
        let queries =
            tk::mixture(&calq_spec(16), 10, 100, 0xC4).queries;
        calq_create(
            "calq_fb_idx",
            "calq_fb",
            Some("public.calq_fb_q"),
        );
        calq_is("calq_fb_idx", "table", 100);
        let rows_samples =
            crate::local::calibrate::sample_size(1_200) as i32;
        let reindexed = |why: &str, want_warning: &str| {
            let (_, warnings) = capture_warnings(|| {
                Spi::run("REINDEX INDEX calq_fb_idx")
                    .expect("a REINDEX never fails for this");
            });
            assert!(
                warnings.iter().any(|w| w
                    .contains("calibrating on table rows instead")
                    && w.contains(want_warning)),
                "{why}: {warnings:?}"
            );
            calq_is("calq_fb_idx", "fallback", 0);
            assert_eq!(
                calib_of("calq_fb_idx").calib_samples,
                rows_samples,
                "{why}"
            );
            let q = rq_literal(&queries[0]);
            let found = rq_via_index(
                "calq_fb",
                RQ_L2,
                "",
                std::slice::from_ref(&q),
                10,
            );
            assert_eq!(
                found[0].len(),
                10,
                "{why}: the index answers"
            );
        };

        Spi::run("DROP TABLE calq_fb_q").expect("drop");
        reindexed("dropped", "does not exist");
        calq_queries_table("calq_fb_q", 16, &queries);
        Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
        calq_is("calq_fb_idx", "table", 100);

        Spi::run("ALTER TABLE calq_fb_q RENAME TO calq_fb_gone")
            .expect("rename");
        reindexed("renamed", "does not exist");
        Spi::run("ALTER TABLE calq_fb_gone RENAME TO calq_fb_q")
            .expect("rename back");

        Spi::run(
            r#"
                CREATE TABLE calq_fb_side AS
                SELECT
                    *
                FROM
                    calq_fb_q
            "#,
        )
        .expect("copy");
        Spi::run("DELETE FROM calq_fb_q").expect("empty");
        reindexed("emptied", "0 distinct queries");
        Spi::run(
            r#"
                INSERT INTO calq_fb_q (embedding)
                SELECT
                    embedding
                FROM
                    calq_fb_side
                LIMIT 20
            "#,
        )
        .expect("too few");
        reindexed("too few", "20 distinct queries");
        Spi::run("DELETE FROM calq_fb_q").expect("empty again");
        Spi::run(
            r#"
                INSERT INTO calq_fb_q (embedding)
                SELECT
                    embedding
                FROM
                    calq_fb_side
            "#,
        )
        .expect("restored");
        Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
        calq_is("calq_fb_idx", "table", 100);

        // CLUSTER rebuilds the index the same way, and the same rule
        // holds.
        Spi::run("DROP TABLE calq_fb_q").expect("drop");
        let (_, warnings) = capture_warnings(|| {
            Spi::run(
                r#"
                    CLUSTER calq_fb
                    USING calq_fb_pkey
                "#,
            )
            .expect("CLUSTER never fails for this");
        });
        assert!(
            warnings.iter().any(|w| w.contains("does not exist")),
            "{warnings:?}"
        );
        calq_is("calq_fb_idx", "fallback", 0);
        calq_queries_table("calq_fb_q", 16, &queries);
        Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
        calq_is("calq_fb_idx", "table", 100);
        Spi::run("DROP TABLE calq_fb_q").expect("drop");
        let (_, warnings) = capture_warnings(|| {
            Spi::run("REINDEX TABLE calq_fb")
                .expect("REINDEX TABLE never fails for this");
        });
        assert!(
            warnings.iter().any(|w| w.contains("does not exist")),
            "{warnings:?}"
        );
        calq_is("calq_fb_idx", "fallback", 0);

        // The same statements at CREATE INDEX are errors: nothing to
        // fall back from.
        let error = sql_error(&calq_create_sql(
            "calq_fb_new",
            "calq_fb",
            Some("public.calq_fb_q"),
        ));
        assert_sql_error(&error, "42P01", &["does not exist"]);

        // An error raised while reading (a view's function) reaches
        // the rebuild's runner as its SQLSTATE only: the text
        // is the owner's, and goes to the server log.
        calq_queries_table("calq_fb_q", 16, &queries);
        Spi::run(
            "CREATE FUNCTION calq_fb_boom(v vector) RETURNS vector \
             LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION \
             'SECRET-TEXT-FROM-VIEW'; END $$",
        )
        .expect("function");
        Spi::run(
            r#"
                CREATE VIEW calq_fb_view AS
                SELECT
                    calq_fb_boom (embedding)::vector (16) AS embedding
                FROM
                    calq_fb_q
            "#,
        )
        .expect("view");
        Spi::run(
            "ALTER INDEX calq_fb_idx SET (calibration_queries = \
             'public.calq_fb_view')",
        )
        .expect("set");
        let (_, warnings) = capture_warnings(|| {
            Spi::run("REINDEX INDEX calq_fb_idx")
                .expect("a REINDEX never fails for this");
        });
        let warning = warnings
            .iter()
            .find(|w| w.contains("calibrating on table rows instead"))
            .unwrap_or_else(|| panic!("{warnings:?}"));
        assert!(
            warning.contains("SQLSTATE P0001")
                && !warning.contains("SECRET-TEXT"),
            "{warning}"
        );
        calq_is("calq_fb_idx", "fallback", 0);
        let error = sql_error(&calq_create_sql(
            "calq_fb_new",
            "calq_fb",
            Some("public.calq_fb_view"),
        ));
        assert_sql_error(&error, "P0001", &["SECRET-TEXT-FROM-VIEW"]);
    }

    #[pg_test]
    fn native_calib_queries_source_columns_alter_index_and_flat_or_tiny_tables()
     {
        calq_tables("calq_alt", 16, 1_200, 100, 0xC5);
        calq_create("calq_alt_idx", "calq_alt", None);
        calq_is("calq_alt_idx", "rows", 0);

        Spi::run(
            "ALTER INDEX calq_alt_idx SET (calibration_queries = \
             'public.calq_alt_q')",
        )
        .expect("set");
        calq_is("calq_alt_idx", "rows", 0);
        let options = Spi::get_one::<String>(
            r#"
                SELECT
                    array_to_string(reloptions, ',')
                FROM
                    pg_class
                WHERE
                    relname = 'calq_alt_idx'
            "#,
        )
        .expect("reloptions")
        .expect("not NULL");
        assert!(
            options.contains("calibration_queries=public.calq_alt_q"),
            "{options}"
        );
        Spi::run("REINDEX INDEX calq_alt_idx")
            .expect("reindex applies it");
        calq_is("calq_alt_idx", "table", 100);

        Spi::run(
            "ALTER INDEX calq_alt_idx RESET (calibration_queries)",
        )
        .expect("reset");
        calq_is("calq_alt_idx", "table", 100);
        Spi::run("REINDEX INDEX calq_alt_idx").expect("reindex");
        calq_is("calq_alt_idx", "rows", 0);

        let (_, notices) = capture_notices(|| {
            let sql = "CREATE INDEX calq_alt_flat ON calq_alt USING \
                       cubelet (embedding vector_l2_ops) WITH (mode \
                       = 'local', seed = 7, calibration_queries = \
                       'public.calq_alt_q')";
            Spi::run(sql).expect("a flat index");
        });
        assert!(
            notices.iter().any(|m| m
                .contains("calibration_queries is not used")
                && m.contains("flat")),
            "{notices:?}"
        );
        assert_eq!(calq_source_of("calq_alt_flat"), (None, 0));

        calq_tables("calq_tiny", 16, 400, 100, 0xC6);
        let (_, notices) = capture_notices(|| {
            calq_create(
                "calq_tiny_idx",
                "calq_tiny",
                Some("public.calq_tiny_q"),
            );
        });
        assert!(
            notices.iter().any(|m| m
                .contains("calibration_queries is not used")
                && m.contains("at least 500")),
            "{notices:?}"
        );
        assert_eq!(calq_source_of("calq_tiny_idx"), (None, 0));

        // A rebuild of an index that is not calibrated reads nothing
        // and says nothing, whatever has become of the table.
        // (TRUNCATE is not tried: a table created in this transaction
        // has its indexes rebuilt in place by plain
        // `index_build`, which does not mark a rebuild.)
        Spi::run("DROP TABLE calq_tiny_q").expect("drop");
        for statement in
            ["REINDEX INDEX calq_tiny_idx", "REINDEX TABLE calq_tiny"]
        {
            let (_, warnings) = capture_warnings(|| {
                Spi::run(statement).expect("the rebuild");
            });
            assert!(warnings.is_empty(), "{statement}: {warnings:?}");
            let (_, notices) = capture_notices(|| {
                Spi::run(statement).expect("the rebuild");
            });
            assert!(
                notices
                    .iter()
                    .all(|m| !m.contains("calibration_queries")),
                "{statement}: {notices:?}"
            );
        }
    }

    #[pg_test]
    fn native_calib_queries_reloption_survives_the_ddl_dump_emits() {
        calq_tables("calq_dump", 16, 1_200, 100, 0xC7);
        calq_create(
            "calq_dump_idx",
            "calq_dump",
            Some("public.calq_dump_q(embedding)"),
        );
        let definition = Spi::get_one::<String>(
            r#"
                SELECT
                    pg_get_indexdef('calq_dump_idx'::regclass)
            "#,
        )
        .expect("indexdef")
        .expect("not NULL");
        assert!(
            definition.contains(
                "calibration_queries='public.calq_dump_q(embedding)'"
            ),
            "{definition}"
        );
        let want = calib_of("calq_dump_idx");
        Spi::run("DROP INDEX calq_dump_idx").expect("drop");
        Spi::run(&definition)
            .expect("the dumped definition restores the index");
        assert_eq!(
            calib_of("calq_dump_idx"),
            want,
            "rebuilt from the same table"
        );
        calq_is("calq_dump_idx", "table", 100);
    }

    /// A build reads the queries table as the owner of the indexed
    /// table, whoever runs it.
    #[pg_test]
    fn native_calib_queries_are_read_as_the_table_owner_and_never_as_the_session()
     {
        install_am_opclasses();
        let owner = "calq_owner";
        Spi::run(&format!("CREATE ROLE {owner}"))
            .expect("create role");
        Spi::run(&format!(
            "CREATE SCHEMA calq_own AUTHORIZATION {owner}"
        ))
        .expect("schema");
        let data = tk::mixture(&calq_spec(8), 700, 100, 0xC8);
        rq_table("calq_own.t", 8, "");
        rq_load("calq_own.t", 1, &data.vectors, None);
        Spi::run(&format!("ALTER TABLE calq_own.t OWNER TO {owner}"))
            .expect("owner");
        calq_queries_table("public.calq_acl_q", 8, &data.queries);
        let create = || {
            calq_create_sql(
                "t_idx",
                "calq_own.t",
                Some("public.calq_acl_q"),
            )
        };

        // 1. The owner has no SELECT on the queries table: CREATE
        //    INDEX is a permission error.
        Spi::run(&format!("SET ROLE {owner}"))
            .expect("become the owner");
        let error = sql_error(&create());
        Spi::run("RESET ROLE").expect("back");
        assert_sql_error(
            &error,
            "42501",
            &[
                "permission denied for table \"public.calq_acl_q\"",
                "calq_owner",
            ],
        );
        assert_sql_hint(
            &error,
            "GRANT SELECT ON public.calq_acl_q TO calq_owner",
        );

        // 2. SELECT on the one column is enough.
        Spi::run(&format!(
            "GRANT SELECT (embedding) ON public.calq_acl_q TO \
             {owner}"
        ))
        .expect("column grant");
        Spi::run(&format!("SET ROLE {owner}"))
            .expect("become the owner");
        Spi::run(&create()).expect("the owner reads the column");
        Spi::run("RESET ROLE").expect("back");
        calq_is("calq_own.t_idx", "table", 100);

        // 3. A superuser's REINDEX runs as the owner, who has lost
        //    the privilege: a WARNING and rows.
        Spi::run(&format!(
            "REVOKE SELECT (embedding) ON public.calq_acl_q FROM \
             {owner}"
        ))
        .expect("revoke");
        let (_, warnings) = capture_warnings(|| {
            Spi::run("REINDEX INDEX calq_own.t_idx")
                .expect("the REINDEX does not fail");
        });
        assert!(
            warnings.iter().any(|w| w
                .contains("permission denied for table")
                && w.contains("calibrating on table rows instead")),
            "{warnings:?}"
        );
        calq_is("calq_own.t_idx", "fallback", 0);

        // 4. The same through the helper that rebuilds stale indexes.
        Spi::run(&format!(
            "GRANT SELECT ON public.calq_acl_q TO {owner}"
        ))
        .expect("grant");
        Spi::run("REINDEX INDEX calq_own.t_idx").expect("reindex");
        calq_is("calq_own.t_idx", "table", 100);
        Spi::run(&format!(
            "REVOKE SELECT ON public.calq_acl_q FROM {owner}"
        ))
        .expect("revoke");
        am_format_set("calq_own.t_idx", 2);
        let rebuilt = reindex_rows(false);
        assert_eq!(
            rebuilt,
            [("calq_own.t_idx".to_string(), "rebuilt".to_string())],
            "{rebuilt:?}"
        );
        calq_is("calq_own.t_idx", "fallback", 0);

        // 5. And through the maintenance worker's round, which
        //    switches to the owner itself.
        Spi::run(&format!(
            "GRANT SELECT ON public.calq_acl_q TO {owner}"
        ))
        .expect("grant");
        Spi::run("REINDEX INDEX calq_own.t_idx").expect("reindex");
        calq_is("calq_own.t_idx", "table", 100);
        Spi::run(&format!(
            "REVOKE SELECT ON public.calq_acl_q FROM {owner}"
        ))
        .expect("revoke");
        let more = tk::mixture(&calq_spec(8), 400, 0, 0xC9).vectors;
        rq_load("calq_own.t", 701, &more, None);
        Spi::run(
            r#"
                SELECT
                    cubelet.schedule_maintenance ('calq_own.t_idx',
                        0.1)
            "#,
        )
        .expect("schedule");
        Spi::run("SET cubelet.auto_maintain = on")
            .expect("enable auto_maintain");
        assert_eq!(
            crate::maintain::run_round(),
            1,
            "the round rebuilt the index"
        );
        calq_is("calq_own.t_idx", "fallback", 0);

        // 6. With the privilege back, the same rebuild reads the
        //    table again.
        Spi::run(&format!(
            "GRANT SELECT ON public.calq_acl_q TO {owner}"
        ))
        .expect("grant");
        Spi::run("REINDEX INDEX calq_own.t_idx").expect("reindex");
        calq_is("calq_own.t_idx", "table", 100);

        // 7a. Row-level security applies to the owner: a policy that
        // shows it 30 rows leaves too few.
        Spi::run(
            "ALTER TABLE public.calq_acl_q ENABLE ROW LEVEL SECURITY",
        )
        .expect("rls");
        Spi::run(
            r#"
                CREATE POLICY calq_few ON public.calq_acl_q
                    FOR SELECT
                    USING (id <= 30)
            "#,
        )
        .expect("policy");
        let error = sql_error(&calq_create_sql(
            "t_rls",
            "calq_own.t",
            Some("public.calq_acl_q"),
        ));
        assert_sql_error(&error, "22023", &["30 distinct queries"]);

        // 7. No USAGE on the queries table's schema is the same
        //    refusal, one level up.
        Spi::run("CREATE SCHEMA calq_hidden").expect("schema");
        Spi::run(
            r#"
                CREATE TABLE calq_hidden.q (
                    embedding vector (8))
            "#,
        )
        .expect("table");
        Spi::run(&format!(
            "GRANT SELECT ON calq_hidden.q TO {owner}"
        ))
        .expect("grant");
        let error = sql_error(&calq_create_sql(
            "t_hidden",
            "calq_own.t",
            Some("calq_hidden.q"),
        ));
        assert_sql_error(
            &error,
            "42501",
            &["permission denied for schema \"calq_hidden\""],
        );
    }

    /// The explicit check, with no `index_build` around it to switch
    /// users: the session is a superuser who can read the queries
    /// table, the table's owner cannot, and the owner is the one that
    /// counts.
    #[pg_test]
    fn native_calib_queries_draw_checks_the_owner_and_not_the_current_user()
     {
        use crate::local::queries::{Draw, draw};
        install_am_opclasses();
        Spi::run("CREATE ROLE calq_lonely").expect("create role");
        let data = tk::mixture(&calq_spec(8), 700, 80, 0xCA);
        rq_table("calq_lonely_t", 8, "");
        Spi::run("ALTER TABLE calq_lonely_t OWNER TO calq_lonely")
            .expect("owner");
        calq_queries_table("calq_lonely_q", 8, &data.queries);
        let session = Spi::get_one::<bool>(
            r#"
                SELECT
                    current_setting('is_superuser') = 'on'
            "#,
        )
        .expect("is_superuser")
        .expect("not NULL");
        assert!(session, "premise: the session reads anything");

        let heap = pgrx::PgRelation::open_with_name_and_share_lock(
            "calq_lonely_t",
        )
        .expect("heap");
        let call = |raw: Option<&str>, rebuild: bool| {
            draw(raw, heap.as_ptr(), 2, 8, 7, 200, rebuild)
        };
        let (fell_back, warnings) = capture_warnings(|| {
            matches!(
                call(Some("public.calq_lonely_q"), true),
                Draw::Fallback
            )
        });
        assert!(
            fell_back,
            "the owner cannot read it, whoever the session is"
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("permission denied for table")
                    && w.contains("calq_lonely")),
            "{warnings:?}"
        );
        let error = error_of(std::panic::AssertUnwindSafe(|| {
            call(Some("public.calq_lonely_q"), false);
        }));
        assert_sql_error(
            &error,
            "42501",
            &["permission denied for table"],
        );

        Spi::run("GRANT SELECT ON calq_lonely_q TO calq_lonely")
            .expect("grant");
        match call(Some("public.calq_lonely_q"), false) {
            Draw::Drawn(drawn) => {
                assert_eq!(
                    drawn.vectors.len(),
                    80,
                    "with the privilege the table is read"
                );
                assert_eq!(drawn.table, "public.calq_lonely_q");
            }
            _ => panic!("expected the table's queries"),
        }
        assert!(matches!(call(None, false), Draw::Unset));
        assert!(matches!(call(Some("  "), false), Draw::Unset));
    }

    /// A column whose type is only called `vector` (a domain in
    /// another schema) would hand the read something that is not
    /// a pgvector value: refused before anything is read.
    #[pg_test]
    fn native_calib_queries_a_type_called_vector_is_not_the_vector_type()
     {
        calq_tables("calq_evil", 16, 600, 10, 0xCB);
        Spi::run("CREATE SCHEMA evil_int").expect("schema");
        Spi::run("CREATE DOMAIN evil_int.vector AS int4")
            .expect("domain over int4");
        Spi::run(
            r#"
                CREATE TABLE evil_int.q (
                    embedding evil_int.vector)
            "#,
        )
        .expect("table");
        Spi::run(
            r#"
                INSERT INTO evil_int.q
                SELECT
                    g
                FROM
                    generate_series(1, 120) g
            "#,
        )
        .expect("rows");
        Spi::run("CREATE SCHEMA evil_bytea").expect("schema");
        Spi::run("CREATE DOMAIN evil_bytea.vector AS bytea")
            .expect("domain over bytea");
        Spi::run(
            r#"
                CREATE TABLE evil_bytea.q (
                    embedding evil_bytea.vector)
            "#,
        )
        .expect("table");
        Spi::run(
            r#"
                INSERT INTO evil_bytea.q
                SELECT
                    '\x0400000008000000'::bytea
                FROM
                    generate_series(1, 120)
            "#,
        )
        .expect("rows");
        for (table, ty) in [
            ("evil_int.q", "evil_int.vector"),
            ("evil_bytea.q", "evil_bytea.vector"),
        ] {
            let named = sql_error(&calq_create_sql(
                "calq_evil_idx",
                "calq_evil",
                Some(&format!("{table}(embedding)")),
            ));
            assert_sql_error(
                &named,
                "42804",
                &[&format!("has type {ty}, not vector(16)")],
            );
            let default = sql_error(&calq_create_sql(
                "calq_evil_idx",
                "calq_evil",
                Some(table),
            ));
            assert_sql_error(
                &default,
                "42703",
                &["no vector column"],
            );
        }
    }

    /// Equal queries count once: a query log with repeats is not a
    /// few queries counted many times.
    #[pg_test]
    fn native_calib_queries_repeated_queries_count_once() {
        calq_tables("calq_dup", 16, 800, 60, 0xCC);
        let distinct =
            tk::mixture(&calq_spec(16), 10, 60, 0xCC).queries;
        let repeated: Vec<Vec<f32>> =
            (0..3).flat_map(|_| distinct.clone()).collect();
        calq_queries_table("calq_dup_log", 16, &repeated);
        calq_create(
            "calq_dup_idx",
            "calq_dup",
            Some("public.calq_dup_log"),
        );
        calq_is("calq_dup_idx", "table", 60);
        assert_eq!(calib_of("calq_dup_idx").calib_samples, 60);

        let five: Vec<Vec<f32>> =
            (0..300).map(|i| distinct[i % 5].clone()).collect();
        calq_queries_table("calq_dup_five", 16, &five);
        let error = sql_error(&calq_create_sql(
            "calq_dup_idx5",
            "calq_dup",
            Some("public.calq_dup_five"),
        ));
        assert_sql_error(
            &error,
            "22023",
            &["5 distinct queries", "at least 50"],
        );
    }

    /// 1,024-d vectors are stored out of line: the datum read through
    /// SPI is a TOAST pointer. The drawn vectors are the stored
    /// ones, bit for bit, and the read leaves no lock behind.
    #[pg_test]
    fn native_calib_queries_vectors_arrive_intact_and_the_lock_ends_with_the_read()
     {
        use crate::local::queries::{Draw, draw};
        let dim = 1_024;
        let data = tk::mixture(&calq_spec(dim), 10, 120, 0xCD);
        rq_table("calq_wide", dim, "");
        // No serial column: its sequence leaves a share lock on the
        // table in the creating transaction.
        Spi::run(&format!(
            r#"
                CREATE TABLE calq_wide_q (
                    embedding vector ({dim}))
            "#
        ))
        .expect("table");
        for chunk in data.queries.chunks(60) {
            let values: Vec<String> = chunk
                .iter()
                .map(|v| format!("('{}')", rq_literal(v)))
                .collect();
            Spi::run(&format!(
                "INSERT INTO calq_wide_q VALUES {}",
                values.join(",")
            ))
            .expect("rows");
        }
        let share_locks = || {
            Spi::get_one::<i64>(
                r#"
                    SELECT
                        count(*)
                    FROM
                        pg_locks
                    WHERE
                        relation = 'calq_wide_q'::regclass
                        AND pid = pg_backend_pid()
                        AND mode = 'AccessShareLock'
                "#,
            )
            .expect("pg_locks")
            .expect("count")
        };
        assert_eq!(
            share_locks(),
            0,
            "premise: nothing holds a share lock yet"
        );
        let heap = pgrx::PgRelation::open_with_name_and_share_lock(
            "calq_wide",
        )
        .expect("heap");
        let drawn = match draw(
            Some("public.calq_wide_q"),
            heap.as_ptr(),
            2,
            dim as u32,
            7,
            200,
            false,
        ) {
            Draw::Drawn(drawn) => drawn,
            _ => panic!("expected the table's queries"),
        };
        assert_eq!(
            share_locks(),
            0,
            "the subtransaction gave the read's lock back"
        );

        let bits = |v: &[f32]| {
            v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
        };
        let mut want: Vec<Vec<u32>> = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            embedding::real[] AS v
                        FROM
                            calq_wide_q
                    "#,
                    None,
                    &[],
                )
                .expect("stored vectors")
                .map(|row| {
                    let v: Vec<f32> =
                        row.get_by_name("v").unwrap().unwrap();
                    bits(&v)
                })
                .collect()
        });
        let mut got: Vec<Vec<u32>> =
            drawn.vectors.iter().map(|v| bits(v)).collect();
        got.sort();
        want.sort();
        assert_eq!(got.len(), 120);
        assert_eq!(got, want, "all 120 queries, bit for bit");
        let toasted = Spi::get_one::<bool>(
            r#"
                SELECT
                    pg_total_relation_size('calq_wide_q'::regclass) >
                        pg_relation_size('calq_wide_q'::regclass) +
                        8192
            "#,
        )
        .expect("size")
        .expect("not NULL");
        assert!(toasted, "premise: the vectors are out of line");
    }

    // ---- blocked scan and error-bound early stop ----

    /// `(scanned, admitted, blocks_skipped)` of the last scan.
    fn scan_detail() -> (i64, i64, i64) {
        Spi::connect(|client| {
            let row = client
                .select(
                    r#"
                        SELECT
                            scanned,
                            admitted,
                            blocks_skipped
                        FROM
                            cubelet.last_scan_stats ()
                    "#,
                    None,
                    &[],
                )
                .expect("last_scan_stats query")
                .first();
            (
                row.get::<i64>(1).unwrap().unwrap(),
                row.get::<i64>(2).unwrap().unwrap(),
                row.get::<i64>(3).unwrap().unwrap(),
            )
        })
    }

    /// A measurement line of a test: appended to
    /// `$PG_CUBELET_TEST_STATS` when it is set (a test runs in
    /// the backend, whose stderr `cargo pgrx test` does not show),
    /// else printed.
    fn stat_line(line: &str) {
        match std::env::var_os("PG_CUBELET_TEST_STATS") {
            Some(path) => {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .expect("open the stats file");
                writeln!(file, "{line}")
                    .expect("write the stats line");
            }
            None => eprintln!("{line}"),
        }
    }

    const RQ_FOUR_SETS: [&str; 4] = [
        "mixture_768_cosine",
        "unnormalised_128_l2",
        "offset_cluster_256_ip",
        "unnormalised_cosine_200",
    ];

    struct Built {
        case: RqCase,
        data: tk::Mixture,
        table: String,
        index: String,
        queries: Vec<String>,
    }

    /// One of the recall sets (20,000 rows, 200 data-like queries)
    /// with a native index, scans in `auto`: only its first batch
    /// stops early (an explicit `off` rescores the whole pool).
    fn rq_built(name: &str) -> Built {
        let case = rq_case(name);
        let data =
            tk::mixture(&case.spec, 20_000, 200, case.data_seed);
        let table = format!("rq_p2_{name}");
        rq_table(&table, case.spec.dim, "");
        rq_load(&table, 1, &data.vectors, None);
        let index = rq_index(
            &table,
            case.metric,
            "",
            &format!("seed = {}", case.index_seed),
        );
        rq_assert_format_3(&index);
        set_iterative_scan("auto");
        let queries =
            data.queries.iter().map(|q| rq_literal(q)).collect();
        Built {
            case,
            data,
            table,
            index,
            queries,
        }
    }

    /// Probe exactly `lists` lists (the fraction rounds up to that
    /// many).
    fn rq_probe_lists(
        index: &str,
        lists: f64,
    ) {
        let n_lists = f64::from(index_meta(index).n_lists);
        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            (lists - 0.5) / n_lists
        ))
        .expect("probe a fixed list count");
    }

    fn rq_prune(on: bool) {
        Spi::run(&format!(
            "SET cubelet.scan_prune = {}",
            if on {
                "on"
            } else {
                "off"
            }
        ))
        .expect("set scan_prune");
    }

    /// The index's answers to `queries` (behind `where_sql`) and the
    /// rows each scan rescored.
    fn rq_run_where(
        table: &str,
        metric: RqMetric,
        where_sql: &str,
        queries: &[String],
        k: usize,
    ) -> (Vec<Vec<i64>>, Vec<i64>) {
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        let (mut ids, mut rescored) = (Vec::new(), Vec::new());
        for q in queries {
            ids.push(rq_ids(&rq_query_sql(
                table, metric, where_sql, q, k,
            )));
            rescored.push(scan_stats().rescored);
        }
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
        (ids, rescored)
    }

    /// The index's answers to the set's queries and the rows each
    /// scan rescored.
    fn rq_run(
        b: &Built,
        k: usize,
    ) -> (Vec<Vec<i64>>, Vec<i64>) {
        rq_run_where(&b.table, b.case.metric, "", &b.queries, k)
    }

    /// The pruned scan returns the ids of the unpruned one at the
    /// same lists and pool, query by query: its bound never drops
    /// a candidate of the top `LIMIT`. The `LIMIT` is a third of the
    /// rank the bound is taken at (`k` = a tenth of the pool): the
    /// bound at the very rank served is a probabilistic
    /// statement, not tested for identity here.
    fn native_prune_case(name: &str) {
        // `auto` (see `rq_built`): its first batch stops early, an
        // explicit `off` rescores the pool.
        let b = rq_built(name);
        rq_assert_uses_index(
            &b.table,
            b.case.metric,
            "",
            &b.queries[0],
        );
        let truth =
            rq_exact(&b.table, b.case.metric, "", &b.queries, 10);

        rq_probe_lists(&b.index, RQ_PROBED_LISTS);
        let (mut off_total, mut on_total) = (0i64, 0i64);
        for (multiplier, limit) in
            [(3, 10), (5, 10), (10, 10), (10, 30)]
        {
            rq_set_pool(multiplier);
            rq_prune(false);
            let (off, off_rescored) = rq_run(&b, limit);
            rq_prune(true);
            let (on, on_rescored) = rq_run(&b, limit);
            assert_eq!(
                on,
                off,
                "{name}: pool {}, LIMIT {limit}: the pruned scan \
                 returns the unpruned scan's ids",
                multiplier * 100
            );
            for (q, (a, o)) in
                on_rescored.iter().zip(&off_rescored).enumerate()
            {
                assert!(
                    a <= o,
                    "{name}: query {q} rescored {a} pruned, {o} \
                     unpruned"
                );
                assert!(
                    *a >= 100.min(multiplier as i64 * 100).min(*o),
                    "{name}: query {q}: the floor of 100 rows is \
                     rescored, got {a}"
                );
                assert!(
                    *o <= multiplier as i64 * 100,
                    "the pool is the cap"
                );
            }
            off_total += off_rescored.iter().sum::<i64>();
            on_total += on_rescored.iter().sum::<i64>();
            stat_line(&format!(
                "native_prune {name}: pool {} (k {}), LIMIT \
                 {limit}: mean rows rescored {:.1} pruned, {:.1} \
                 unpruned",
                multiplier * 100,
                (multiplier * 10).max(10),
                on_rescored.iter().sum::<i64>() as f64
                    / on_rescored.len() as f64,
                off_rescored.iter().sum::<i64>() as f64
                    / off_rescored.len() as f64
            ));
        }
        eprintln!(
            "native_prune {name}: rows rescored over 800 scans \
             {on_total} pruned, {off_total} unpruned"
        );
        assert!(on_total <= off_total);

        rq_set_pool(3);
        rq_prune(true);
        let (rows, rescored) = rq_run(&b, 100);
        assert!(
            rows.iter().all(|ids| ids.len() == 100),
            "{name}: a LIMIT of 100 is filled at a pool of 300"
        );
        assert!(
            rescored.iter().all(|&r| r <= 300),
            "{name}: by the first batch alone, no continuation: \
             {rescored:?}"
        );

        Spi::run("RESET cubelet.scan_fraction")
            .expect("calibrated lists");
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("calibrated pool");
        rq_prune(false);
        let (off, off_rescored) = rq_run(&b, 10);
        rq_prune(true);
        let (on, on_rescored) = rq_run(&b, 10);
        assert_eq!(
            on, off,
            "{name}: identical ids at the calibrated defaults"
        );
        let (recall_on, recall_off) =
            (rq_recall(&on, &truth), rq_recall(&off, &truth));
        let mean =
            |v: &[i64]| v.iter().sum::<i64>() as f64 / v.len() as f64;
        let calibrated = calib_of(&b.index);
        stat_line(&format!(
            "native_prune {name}: calibrated (nprobe {:?}, pool \
             {:?}): rows rescored {:.1} pruned, {:.1} unpruned; \
             recall@10 {recall_on:.4} pruned, {recall_off:.4} \
             unpruned",
            calibrated.nprobe,
            calibrated.pool,
            mean(&on_rescored),
            mean(&off_rescored)
        ));
        assert!(recall_on >= recall_off);
        assert!(
            recall_on >= 0.95 - CALIB_TOLERANCE,
            "{name}: {recall_on:.4}"
        );
        let _ = &b.data;
    }

    #[pg_test]
    fn native_prune_matches_the_unpruned_scan_on_mixture_768_cosine()
    {
        native_prune_case(RQ_FOUR_SETS[0]);
    }

    #[pg_test]
    fn native_prune_matches_the_unpruned_scan_on_unnormalised_128_l2()
    {
        native_prune_case(RQ_FOUR_SETS[1]);
    }

    #[pg_test]
    fn native_prune_matches_the_unpruned_scan_on_offset_cluster_256_ip()
     {
        native_prune_case(RQ_FOUR_SETS[2]);
    }

    #[pg_test]
    fn native_prune_matches_the_unpruned_scan_on_unnormalised_cosine_200()
     {
        native_prune_case(RQ_FOUR_SETS[3]);
    }

    #[pg_test]
    fn native_prune_stops_early_where_the_bound_allows_and_the_pool_is_the_cap()
     {
        // `auto` (see `rq_built`): its first batch stops early, an
        // explicit `off` rescores the pool.
        let b = rq_built("offset_cluster_256_ip");
        rq_probe_lists(&b.index, RQ_PROBED_LISTS);
        rq_set_pool(3);
        let query = &b.queries[0];
        let sql =
            rq_query_sql(&b.table, b.case.metric, "", query, 10);
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");

        rq_prune(false);
        assert_eq!(rq_ids(&sql).len(), 10);
        let (off, off_detail) = (scan_stats(), scan_detail());
        assert_eq!(
            off.rescored, 300,
            "unpruned rescores the whole pool: {off:?}"
        );
        assert_eq!(off.lists_probed, 25);
        assert!(
            off_detail.0 >= off_detail.1 && off_detail.1 >= 300,
            "scanned {} >= admitted {} >= the pool",
            off_detail.0,
            off_detail.1
        );
        assert!(
            off_detail.2 > 0,
            "blocks past the admission bound are skipped: \
             {off_detail:?}"
        );

        rq_prune(true);
        assert_eq!(rq_ids(&sql).len(), 10);
        let (on, on_detail) = (scan_stats(), scan_detail());
        assert_eq!(
            on_detail, off_detail,
            "the scan phase does not depend on the early stop"
        );
        assert!(
            (100..=300).contains(&on.rescored) && on.rescored < 300,
            "pruned rescores between the floor and the pool, fewer \
             on this set: {on:?}"
        );
        assert_eq!(
            (on.batches, on.deepened, on.capped),
            (1, 0, false)
        );

        set_iterative_scan("off");
        assert_eq!(rq_ids(&sql).len(), 10);
        assert_eq!(
            scan_stats().rescored,
            300,
            "an explicit off rescores the whole pool, scan_prune on"
        );
        set_iterative_scan("auto");

        rq_set_pool(1);
        assert_eq!(rq_ids(&sql).len(), 10);
        assert_eq!(
            scan_stats().rescored,
            100,
            "a pool of 100 is also the floor"
        );
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
    }

    /// An explicit `off` rescores the whole pool (0.9.0); only
    /// `auto`'s first batch stops early. Behind a residual
    /// `WHERE` the index cannot push (1 % pass), the pruned batch
    /// left the executor a third of the pool to filter.
    #[pg_test]
    fn native_prune_explicit_off_rescores_the_whole_pool_behind_a_residual_where()
     {
        let case = rq_case("offset_cluster_256_ip");
        let data = tk::mixture(&case.spec, 20_000, 30, 0x2B01);
        let (table, residual, pool) =
            ("rq_p2b_resid", "WHERE tenant = 7", 1_000i64);
        rq_table(table, case.spec.dim, ", tenant int4");
        rq_load(table, 1, &data.vectors, Some(&|id: i64| id % 100));
        let index = rq_index(
            table,
            case.metric,
            "",
            &format!("seed = {}", case.index_seed),
        );
        rq_assert_format_3(&index);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();
        rq_assert_uses_index(
            table,
            case.metric,
            residual,
            &queries[0],
        );
        let truth =
            rq_exact(table, case.metric, residual, &queries, 10);
        rq_probe_lists(&index, RQ_PROBED_LISTS);
        rq_set_pool(10);

        let mean =
            |v: &[i64]| v.iter().sum::<i64>() as f64 / v.len() as f64;
        let mean_rows = |r: &[Vec<i64>]| {
            r.iter().map(Vec::len).sum::<usize>() as f64
                / r.len() as f64
        };
        set_iterative_scan("auto");
        let (_, auto_rescored) =
            rq_run_where(table, case.metric, "", &queries, 10);
        assert!(
            mean(&auto_rescored) < 0.7 * pool as f64,
            "premise: auto's first batch stops early on this set: \
             {:.0} of {pool} rescored",
            mean(&auto_rescored)
        );

        set_iterative_scan("off");
        rq_prune(true);
        let (rows, rescored) =
            rq_run_where(table, case.metric, residual, &queries, 10);
        rq_prune(false);
        let (whole, whole_rescored) =
            rq_run_where(table, case.metric, residual, &queries, 10);
        let (recall, whole_recall) =
            (rq_recall(&rows, &truth), rq_recall(&whole, &truth));
        stat_line(&format!(
            "native_prune off behind a 1 % residual (20,000 x 256d, \
             pool {pool}, LIMIT 10): recall {recall:.3} ({:.1} \
             rows, {:.0} rescored), scan_prune = off \
             {whole_recall:.3} ({:.1} rows, {:.0} rescored)",
            mean_rows(&rows),
            mean(&rescored),
            mean_rows(&whole),
            mean(&whole_rescored)
        ));
        assert!(
            whole_rescored.iter().all(|&r| r == pool),
            "premise: scan_prune = off rescores the pool: \
             {whole_rescored:?}"
        );
        assert!(
            rescored.iter().all(|&r| r == pool),
            "off rescores the whole pool: {rescored:?}"
        );
        assert_eq!(rows, whole, "the rows scan_prune = off returns");
        assert!(
            recall >= whole_recall && mean_rows(&whole) >= 5.0,
            "recall {recall:.3} against {whole_recall:.3}, {:.1} \
             rows",
            mean_rows(&whole)
        );
    }

    /// At a pool of 300 `auto` and `off` return the same `LIMIT 10`
    /// ids (the certified top 30 agree), `auto` rescoring fewer
    /// rows; `off` serves `LIMIT 100` from all 300, not a pruned
    /// subset.
    #[pg_test]
    fn native_prune_auto_stops_early_with_offs_top_10_and_off_serves_limit_100_from_the_pool()
     {
        let b = rq_built("offset_cluster_256_ip");
        rq_probe_lists(&b.index, RQ_PROBED_LISTS);
        rq_set_pool(3);
        let run = |mode: &str, prune: bool, limit: usize| {
            set_iterative_scan(mode);
            rq_prune(prune);
            rq_run(&b, limit)
        };

        let (off, off_rescored) = run("off", true, 10);
        let (auto, auto_rescored) = run("auto", true, 10);
        stat_line(&format!(
            "native_prune LIMIT 10, pool 300 (20,000 x 256d): mean \
             rows rescored {:.1} auto, {:.1} off",
            auto_rescored.iter().sum::<i64>() as f64
                / auto_rescored.len() as f64,
            off_rescored.iter().sum::<i64>() as f64
                / off_rescored.len() as f64
        ));
        assert_eq!(
            auto, off,
            "LIMIT 10: auto's first batch holds off's top 10"
        );
        assert!(
            off_rescored.iter().all(|&r| r == 300),
            "off rescores the pool: {off_rescored:?}"
        );
        assert!(
            auto_rescored.iter().all(|&r| r <= 300)
                && auto_rescored.iter().sum::<i64>()
                    < off_rescored.iter().sum::<i64>(),
            "auto stops early where the bound allows: \
             {auto_rescored:?}"
        );

        let (off, off_rescored) = run("off", true, 100);
        let (whole, _) = run("off", false, 100);
        assert!(
            off.iter().all(|ids| ids.len() == 100),
            "LIMIT 100 is filled from a pool of 300"
        );
        assert!(
            off_rescored.iter().all(|&r| r == 300),
            "off rescores the pool: {off_rescored:?}"
        );
        assert_eq!(
            off, whole,
            "the ids of the whole pool, not of a pruned subset"
        );
    }

    /// `LIMIT 100` at a pool of 200 to 500 under `auto`: the first
    /// batch alone fills it (the floor), its first `k` ranks (`k`
    /// = a tenth of the pool) are the pool's exact top `k` and the
    /// ranks after them are rows the walk fetched, in the order
    /// the whole pool gives (`off` rescores all of it). Beyond `k` it
    /// is not the pool's top 100 that is promised. The bound is
    /// probabilistic at rank `k` itself (as in
    /// `native_prune_case`): a third of `k` is exact for every query,
    /// `k` for all but one in 60.
    #[pg_test]
    fn native_prune_limit_100_fills_certifies_the_pools_top_k_and_orders_the_rest_exactly()
     {
        let b = rq_built("offset_cluster_256_ip");
        rq_probe_lists(&b.index, RQ_PROBED_LISTS);
        let queries = &b.queries[..60];
        let run = |mode: &str, limit: usize| {
            set_iterative_scan(mode);
            rq_run_where(&b.table, b.case.metric, "", queries, limit)
        };
        for multiplier in [2usize, 3, 5] {
            let (pool, k) =
                (multiplier * 100, (multiplier * 10).max(10));
            rq_set_pool(multiplier as i32);
            let (whole, whole_rescored) = run("off", pool);
            assert!(
                whole.iter().all(|ids| ids.len() == pool)
                    && whole_rescored
                        .iter()
                        .all(|&r| r == pool as i64),
                "premise: off returns the whole pool of {pool}: \
                 {whole_rescored:?}"
            );
            let (auto, auto_rescored) = run("auto", 100);

            let (mut differing, mut short_of_top_k) = (0, 0);
            for (q, (ids, pool_ids)) in
                auto.iter().zip(&whole).enumerate()
            {
                assert_eq!(
                    ids.len(),
                    100,
                    "pool {pool}, query {q}: the batch is filled"
                );
                assert_eq!(
                    ids[..k / 3],
                    pool_ids[..k / 3],
                    "pool {pool}, query {q}: ranks 1..={} are the \
                     pool's exact top",
                    k / 3
                );
                short_of_top_k +=
                    usize::from(ids[..k] != pool_ids[..k]);
                let mut from = 0;
                for id in ids {
                    let at = pool_ids[from..]
                        .iter()
                        .position(|p| p == id)
                        .unwrap_or_else(|| {
                            panic!(
                                "pool {pool}, query {q}: row {id} \
                                 is not a row of the pool, or is \
                                 out of its order"
                            )
                        });
                    from += at + 1;
                }
                differing += usize::from(ids[..] != pool_ids[..100]);
                let rescored = auto_rescored[q];
                assert!(
                    (100..=pool as i64).contains(&rescored),
                    "pool {pool}, query {q}: the first batch alone, \
                     floor to pool: {rescored}"
                );
            }
            assert!(
                short_of_top_k <= 1,
                "pool {pool}: {short_of_top_k} of {} queries lost a \
                 row of the pool's top {k}",
                queries.len()
            );
            assert!(
                auto_rescored.iter().sum::<i64>()
                    < whole_rescored.iter().sum::<i64>(),
                "premise: the early stop fires at pool {pool}"
            );
            stat_line(&format!(
                "native_prune LIMIT 100, pool {pool} (k {k}): \
                 {differing} of {} queries return other rows than \
                 the pool's top 100, {short_of_top_k} lost one of \
                 its top {k} (mean rows rescored {:.1} of {pool})",
                queries.len(),
                auto_rescored.iter().sum::<i64>() as f64
                    / auto_rescored.len() as f64
            ));
        }
        set_iterative_scan("auto");
    }

    /// Heap rows deleted but not yet vacuumed keep their index
    /// entries: candidates that fetch nothing. They must not
    /// count towards the rows a `LIMIT` of up to 100 was promised,
    /// with the early stop on or off: half of the rows gone, the
    /// pool of 300 still holds 100 live ones.
    #[pg_test]
    fn native_prune_rows_the_heap_no_longer_has_do_not_count_towards_the_floor()
     {
        let (n, dim) = (6_000usize, 128usize);
        let data = rq_native_table(
            "prune_dead",
            RQ_L2,
            dim,
            n,
            0xDEAD,
            None,
        );
        let index = rq_index(
            "prune_dead",
            RQ_L2,
            "",
            "n_lists = 6, small_n_threshold = 10, seed = 8",
        );
        rq_assert_format_3(&index);
        Spi::run(
            r#"
                DELETE FROM prune_dead
                WHERE id % 2 = 0
            "#,
        )
        .expect("delete half the rows");
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("every list");
        rq_set_pool(3);
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        for on in [false, true] {
            rq_prune(on);
            for (q, query) in data.queries.iter().take(20).enumerate()
            {
                let ids = rq_ids(&rq_query_sql(
                    "prune_dead",
                    RQ_L2,
                    "",
                    &rq_literal(query),
                    100,
                ));
                assert_eq!(
                    ids.len(),
                    100,
                    "prune {on}, query {q}: the LIMIT is filled"
                );
                assert!(
                    ids.iter().all(|id| id % 2 == 1),
                    "only live rows"
                );
                assert_eq!(
                    scan_stats().batches,
                    1,
                    "prune {on}, query {q}: by the first batch alone"
                );
            }
        }
        Spi::run("SET enable_seqscan = on").expect("seqscan on");
    }

    #[pg_test]
    fn native_prune_gucs_default_on_and_validate() {
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.scan_prune")
                .unwrap()
                .unwrap(),
            "on"
        );
        rq_prune(false);
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.scan_prune")
                .unwrap()
                .unwrap(),
            "off"
        );
        Spi::run("RESET cubelet.scan_prune").expect("reset");
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.scan_prune")
                .unwrap()
                .unwrap(),
            "on"
        );
        let error = sql_error("SET cubelet.scan_prune = 'sometimes'");
        assert!(error.message.contains("scan_prune"), "{error:?}");
    }

    /// An iterative scan never stops its rescore early: a batch
    /// returned short would hand the candidates it left out over
    /// after farther rows (and `strict_order` would drop them).
    /// Behind a 1 % and a 10 % key it rescores the same rows and
    /// returns the same ids with `scan_prune` on as
    /// off, and fills `LIMIT 100` either way.
    #[pg_test]
    fn native_prune_iterative_scan_fills_limit_100_with_the_ids_of_the_unpruned_scan()
     {
        let case = rq_case("unnormalised_128_l2");
        let data = tk::mixture(&case.spec, 20_000, 40, 0x17E9);
        let tenant = |id: i64| -> i64 {
            if id % 100 == 0 {
                7
            } else if id % 10 == 1 {
                8
            } else {
                id % 6
            }
        };
        let table = "rq_p2_iter";
        rq_table(table, 128, ", tenant int4");
        rq_load(table, 1, &data.vectors, Some(&tenant));
        let index = rq_index(table, RQ_L2, ", tenant", "seed = 47");
        rq_assert_format_3(&index);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();

        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("force mode H");
        Spi::run("SET cubelet.scan_fraction = 0.1")
            .expect("a small first batch");
        set_iterative_scan("relaxed_order");
        rq_set_pool(30);
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries[0],
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("index scans only");
        for (key, share) in [(7, "1 %"), (8, "10 %")] {
            let where_sql = format!("WHERE tenant = {key}");
            let run = |on: bool| -> Vec<(Vec<i64>, i64)> {
                rq_prune(on);
                queries
                    .iter()
                    .take(20)
                    .map(|q| {
                        let ids = rq_ids(&rq_query_sql(
                            table, RQ_L2, &where_sql, q, 100,
                        ));
                        (ids, scan_stats().rescored)
                    })
                    .collect()
            };
            let (off, on) = (run(false), run(true));
            for (q, (a, b)) in on.iter().zip(&off).enumerate() {
                assert_eq!(
                    a.0.len(),
                    100,
                    "{share} key, query {q}: the LIMIT is filled"
                );
                assert_eq!(
                    a.0, b.0,
                    "{share} key, query {q}: the ids of the \
                     unpruned scan"
                );
                assert_eq!(
                    a.1, b.1,
                    "{share} key, query {q}: an iterative scan \
                     rescores whole batches, the early stop is not \
                     applied"
                );
            }
        }
    }

    /// Every page's blocks hold what the documented layout says, at
    /// the narrow code (blocks of 32, 150 records a page) and at
    /// 768 dimensions (blocks of 64, 64 a page), for a list that ends
    /// in a partial block and for one that spans several pages;
    /// and a scan reads them back.
    #[pg_test]
    fn native_block_layout_65_and_1000_records() {
        for (dim, lanes, per_page) in
            [(100usize, 32usize, 150usize), (768, 64, 64)]
        {
            let code_bytes = tk::padded(dim) / 8;
            assert_eq!(
                rq_block_geometry(code_bytes, false),
                (lanes, per_page),
                "the layout rule at {dim} dimensions"
            );
            for total in [65usize, 1_000] {
                let table = format!("blk_layout_{dim}_{total}");
                rq_native_table(
                    &table,
                    RQ_L2,
                    dim,
                    total,
                    0xB10C + total as u64,
                    None,
                );
                let index = rq_index(
                    &table,
                    RQ_L2,
                    "",
                    "n_lists = 1, small_n_threshold = 10, seed = 5",
                );
                rq_assert_format_3(&index);
                let counts: Vec<i32> = Spi::get_one(&format!(
                    r#"
                        SELECT
                            array_agg(n_records ORDER BY blkno)
                        FROM
                            cubelet._debug_local_list_pages (
                                '{index}')
                    "#
                ))
                .expect("page counts")
                .expect("the list has pages");
                let mut want =
                    vec![per_page as i32; total / per_page];
                if total % per_page > 0 {
                    want.push((total % per_page) as i32);
                }
                assert_eq!(
                    counts, want,
                    "dim {dim}, {total} records"
                );
                rq_assert_pages_hold_reference_codes(
                    &index,
                    &table,
                    RQ_L2,
                    false,
                    150,
                    &[],
                );

                Spi::run("SET cubelet.scan_fraction = 1.0")
                    .expect("probe the list");
                rq_set_pool(10);
                let queries: Vec<String> = (1..=20i64)
                    .map(|id| {
                        rq_literal(
                            &vector_of(&table, id * 3, "embedding")
                                .expect("a stored row"),
                        )
                    })
                    .collect();
                let truth = rq_exact(&table, RQ_L2, "", &queries, 10);
                for on in [false, true] {
                    rq_prune(on);
                    assert_eq!(
                        rq_via_index(&table, RQ_L2, "", &queries, 10),
                        truth,
                        "dim {dim}, {total} records, prune {on}: \
                         every row is rescored or provably out"
                    );
                }
            }
        }
    }

    /// Dropping records leaves partial blocks and pages: the sweep
    /// rebuilds each page's blocks and every array stays aligned
    /// with its record.
    #[pg_test]
    fn native_block_vacuum_compaction_keeps_blocks_valid() {
        let (n, dim) = (1_000usize, 100usize);
        rq_native_table("blk_vac", RQ_L2, dim, n, 0xBAC, None);
        let index = rq_index(
            "blk_vac",
            RQ_L2,
            "",
            "n_lists = 3, small_n_threshold = 10, seed = 6",
        );
        rq_assert_format_3(&index);
        let page_counts = || -> Vec<i32> {
            Spi::get_one(&format!(
                r#"
                    SELECT
                        array_agg(n_records ORDER BY list_idx, blkno)
                    FROM
                        cubelet._debug_local_list_pages ('{index}')
                "#
            ))
            .expect("page counts")
            .expect("pages")
        };
        let ctids = ctid_map("blk_vac");
        // The heap rows go in SQL (the test transaction cannot
        // VACUUM) and the index sweep is run on their TIDs,
        // as VACUUM's `ambulkdelete` would.
        let drop_rows = |predicate: &str| {
            let ids: Vec<i64> = Spi::connect(|client| {
                client
                    .select(
                        &format!(
                            r#"
                                SELECT
                                    id
                                FROM
                                    blk_vac
                                WHERE
                                    {predicate}
                            "#
                        ),
                        None,
                        &[],
                    )
                    .expect("select the rows to drop")
                    .map(|row| {
                        row.get_by_name::<i64, _>("id")
                            .unwrap()
                            .unwrap()
                    })
                    .collect()
            });
            let dead_set: std::collections::HashSet<(
                pg_sys::BlockNumber,
                pg_sys::OffsetNumber,
            )> = ids
                .iter()
                .map(|id| {
                    let (block, offset) = ctids[&id.to_string()]
                        .split_once(':')
                        .expect("block:offset");
                    (block.parse().unwrap(), offset.parse().unwrap())
                })
                .collect();
            Spi::run(&format!(
                r#"
                    DELETE FROM blk_vac
                    WHERE {predicate}
                "#
            ))
            .expect("delete");
            let sweep = unsafe {
                let rel = pg_sys::RelationIdGetRelation(
                    am_format_oid(&index),
                );
                let meta = crate::local::metapage::read(rel);
                let stats = crate::local::vacuum::ambulkdelete_local(
                    rel,
                    &meta,
                    crate::local::vacuum::dead_set_predicate(
                        dead_set,
                    ),
                );
                pg_sys::RelationClose(rel);
                stats
            };
            assert_eq!(sweep.dead, ids.len() as u64);
            ids.len()
        };
        let live = |sql: &str| -> i64 {
            Spi::get_one(sql).expect("count").expect("a count")
        };
        let before = page_counts();

        let dropped = drop_rows("id % 3 = 0");
        let pages = rq_assert_pages_hold_reference_codes(
            &index,
            "blk_vac",
            RQ_L2,
            false,
            300,
            &[],
        );
        assert_eq!(
            pages.lists.iter().map(Vec::len).sum::<usize>(),
            n - dropped
        );
        assert_eq!(
            page_counts().iter().sum::<i32>() as usize,
            n - dropped,
            "{before:?}"
        );

        drop_rows("id <= 800 AND id % 17 <> 0");
        let pages = rq_assert_pages_hold_reference_codes(
            &index,
            "blk_vac",
            RQ_L2,
            false,
            300,
            &[],
        );
        let remaining = live(
            r#"
                SELECT
                    count(*)
                FROM
                    blk_vac
            "#,
        );
        assert_eq!(
            pages.lists.iter().map(Vec::len).sum::<usize>() as i64,
            remaining
        );
        assert!(
            page_counts().iter().any(|n| *n > 0 && *n < 32),
            "a page is left with less than one block: {:?}",
            page_counts()
        );

        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe every list");
        rq_set_pool(10);
        let queries: Vec<String> = [850i64, 901, 998, 17, 34]
            .iter()
            .map(|id| {
                rq_literal(
                    &vector_of("blk_vac", *id, "embedding")
                        .expect("a stored row"),
                )
            })
            .collect();
        let truth = rq_exact("blk_vac", RQ_L2, "", &queries, 10);
        for on in [false, true] {
            rq_prune(on);
            assert_eq!(
                rq_via_index("blk_vac", RQ_L2, "", &queries, 10),
                truth,
                "prune {on}"
            );
        }
    }

    /// An insert appends to the last block of the tail page, opens
    /// the next block at a multiple of the block width and the
    /// next page at the page's capacity; every record stays decodable
    /// and findable.
    #[pg_test]
    fn native_block_insert_into_the_tail_block() {
        let (dim, built, total) = (100usize, 60usize, 170usize);
        let spec = tk::MixtureSpec {
            dim,
            components: 14,
            centre_norm: 2.0,
            offset_norm: 3.0,
            offset_components: 0,
            rank: 8,
            factor_std: 0.4,
            noise_norm: 0.8,
            scale_range: None,
        };
        let data = tk::mixture(&spec, total, 10, 0x1A5E);
        rq_table("blk_ins", dim, "");
        rq_load("blk_ins", 1, &data.vectors[..built], None);
        let index = rq_index(
            "blk_ins",
            RQ_L2,
            "",
            "n_lists = 1, small_n_threshold = 10, seed = 7",
        );
        rq_assert_format_3(&index);
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("probe the list");
        rq_set_pool(10);
        for id in built + 1..=total {
            rq_load(
                "blk_ins",
                id as i64,
                &data.vectors[id - 1..id],
                None,
            );
            if [61, 64, 65, 96, 97, 128, 129, 150, 151, 170]
                .contains(&id)
            {
                let counts: Vec<i32> = Spi::get_one(&format!(
                    r#"
                        SELECT
                            array_agg(n_records ORDER BY blkno)
                        FROM
                            cubelet._debug_local_list_pages (
                                '{index}')
                    "#
                ))
                .expect("page counts")
                .expect("pages");
                let want: Vec<i32> = if id <= 150 {
                    vec![id as i32]
                } else {
                    vec![150, id as i32 - 150]
                };
                assert_eq!(counts, want, "after inserting row {id}");
                let pages = rq_assert_pages_hold_reference_codes(
                    &index,
                    "blk_ins",
                    RQ_L2,
                    false,
                    400,
                    &[],
                );
                assert_eq!(
                    pages.lists[0].len(),
                    id,
                    "every row has its record"
                );
                let own = rq_literal(&data.vectors[id - 1]);
                for on in [false, true] {
                    rq_prune(on);
                    let found = rq_via_index(
                        "blk_ins",
                        RQ_L2,
                        "",
                        std::slice::from_ref(&own),
                        1,
                    );
                    assert_eq!(
                        found,
                        vec![vec![id as i64]],
                        "row {id} finds itself, prune {on}"
                    );
                }
            }
        }
    }

    /// An insert into a tail page that already holds records writes
    /// the record's slots in place (page layout 2): it logs about
    /// a record's bytes for the list page, not an image of it.
    #[pg_test]
    fn an_insert_into_a_tail_page_logs_its_record_not_the_page() {
        let (dim, built, tries) = (100usize, 100usize, 3usize);
        let spec = tk::MixtureSpec {
            dim,
            components: 14,
            centre_norm: 2.0,
            offset_norm: 3.0,
            offset_components: 0,
            rank: 8,
            factor_std: 0.4,
            noise_norm: 0.8,
            scale_range: None,
        };
        let data = tk::mixture(&spec, built + tries, 10, 0x1A5E);
        rq_table("wal_ins", dim, "");
        rq_load("wal_ins", 1, &data.vectors[..built], None);
        let index = rq_index(
            "wal_ins",
            RQ_L2,
            "",
            "n_lists = 1, small_n_threshold = 10, seed = 7",
        );
        Spi::run("CREATE EXTENSION IF NOT EXISTS pg_walinspect")
            .expect("pg_walinspect");
        let scalar = |sql: &str| -> String {
            Spi::get_one::<String>(sql)
                .expect("a query")
                .expect("a value")
        };
        // The list page's own WAL, data and full images apart: only
        // this index's blocks past the metapage, so neither
        // the heap row nor another backend's WAL counts. A checkpoint
        // between two changes of a page logs a full image of
        // it, whatever the layout: then try again.
        let mut logged = Vec::new();
        for try_no in 0..tries {
            let id = built + 1 + try_no;
            let start = scalar(
                r#"
                    SELECT
                        pg_current_wal_insert_lsn ()::text
                "#,
            );
            rq_load(
                "wal_ins",
                id as i64,
                &data.vectors[id - 1..id],
                None,
            );
            // Flushes the WAL so far: pg_walinspect reads up to the
            // flush position.
            Spi::run(
                r#"
                    SELECT
                        pg_switch_wal ()
                "#,
            )
            .expect("switch wal");
            let (data_bytes, image_bytes): (i64, i64) = {
                let row = scalar(&format!(
                    r#"
                        SELECT
                            coalesce(sum(block_data_length), 0) || ','
                                || coalesce(sum(block_fpi_length), 0)
                        FROM
                            pg_get_wal_block_info ('{start}',
                                pg_current_wal_flush_lsn (), FALSE)
                        WHERE
                            relfilenode = pg_relation_filenode(
                                '{index}')
                            AND relblocknumber <> 0
                    "#
                ));
                let (d, i) = row.split_once(',').expect("two sums");
                (d.parse().expect("bytes"), i.parse().expect("bytes"))
            };
            logged.push((data_bytes, image_bytes));
            if image_bytes == 0 {
                break;
            }
        }
        let counts: Vec<i32> = Spi::get_one(&format!(
            r#"
                SELECT
                    array_agg(n_records ORDER BY blkno)
                FROM
                    cubelet._debug_local_list_pages ('{index}')
            "#
        ))
        .expect("page counts")
        .expect("pages");
        assert_eq!(
            counts,
            vec![(built + logged.len()) as i32],
            "every row on the one list page"
        );
        // An image of the page would be ~8 KB (its arrays span the
        // page); the record's slots, its code's 32 bytes 32
        // apart in their block, take a few hundred.
        let &(data_bytes, image_bytes) =
            logged.last().expect("an insert");
        assert!(
            image_bytes == 0 && data_bytes < 1024,
            "inserts into a page of {built} records logged (data, \
             image) bytes {logged:?}"
        );
    }

    /// An in-place append refuses a list page whose `pd_lower` ends
    /// before its arrays: generic WAL would zero the record's
    /// slots above it, so the row would be lost with no error.
    #[pg_test]
    fn an_insert_into_a_list_page_whose_header_ends_before_its_arrays_is_a_corrupt_index()
     {
        let dim = 8usize;
        rq_table("short_lower", dim, "");
        let rows: Vec<Vec<f32>> = (0..40)
            .map(|i| {
                (0..dim)
                    .map(|j| ((i * 7 + j * 3) % 11) as f32)
                    .collect()
            })
            .collect();
        rq_load("short_lower", 1, &rows, None);
        let index = rq_index(
            "short_lower",
            RQ_L2,
            "",
            "n_lists = 1, small_n_threshold = 10, seed = 7",
        );
        let block: i64 = Spi::get_one(&format!(
            r#"
                SELECT
                    blkno::bigint
                FROM
                    cubelet._debug_local_list_pages ('{index}')
            "#
        ))
        .expect("the list page")
        .expect("a block");
        unsafe {
            let rel =
                pg_sys::RelationIdGetRelation(am_format_oid(&index));
            // The page header and the list header only.
            crate::local::insert::test_set_pd_lower(
                rel,
                block as u32,
                24 + 8,
            );
            pg_sys::RelationClose(rel);
        }
        let error = sql_error(&format!(
            r#"
                INSERT INTO short_lower
                    VALUES (41, '{}')
            "#,
            rq_literal(&rows[0])
        ));
        assert_sql_error(
            &error,
            "XX002",
            &["pd_lower 32 ends before its arrays"],
        );
        assert_sql_hint(&error, "REINDEX INDEX");
    }

    /// The whole scan against a record-major model: the pages
    /// decoded, every record scored with the calibration's
    /// scorer, the best `pool` of the nearest lists rescored with
    /// exact distances.
    #[pg_test]
    fn native_block_scan_matches_the_record_major_reference() {
        use crate::local::{
            kernel::Kernel, metric::exact_distance,
            rotation::Rotation, scan::Scorer,
        };
        for name in [
            "unnormalised_128_l2",
            "unnormalised_cosine_200",
            "offset_cluster_256_ip",
        ] {
            let case = rq_case(name);
            let data = tk::mixture(
                &case.spec,
                3_000,
                40,
                case.data_seed ^ 0x5CA9,
            );
            let table = format!("blk_ref_{name}");
            rq_table(&table, case.spec.dim, "");
            rq_load(&table, 1, &data.vectors, None);
            let index = rq_index(
                &table,
                case.metric,
                "",
                &format!(
                    "seed = {}, small_n_threshold = 100",
                    case.index_seed
                ),
            );
            rq_assert_format_3(&index);
            let pages = rq_decode(&index, false);
            let tids = rq_tid_ids(&table);
            let rotation = Rotation::new(pages.seed, pages.dim);
            let rotated: Vec<Vec<f32>> = pages
                .centroids
                .iter()
                .map(|c| rotation.apply(c))
                .collect();
            let (nprobe, pool) = (10usize, 200usize);

            let mut reference: Vec<Vec<i64>> = Vec::new();
            for q in &data.queries {
                let mut ranked: Vec<(usize, f32)> =
                    (0..pages.lists.len())
                        .filter(|l| !pages.lists[*l].is_empty())
                        .map(|l| {
                            (
                                l,
                                exact_distance(
                                    case.metric.local,
                                    q,
                                    &pages.centroids[l],
                                ),
                            )
                        })
                        .collect();
                ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut scorer = Scorer::build(
                    case.metric.local,
                    pages.seed,
                    Kernel::detect(),
                    &rotation,
                    q,
                );
                let mut cands: Vec<(f32, (u32, u16))> = Vec::new();
                for &(list, _) in ranked.iter().take(nprobe) {
                    scorer.prepare(
                        list as u32,
                        &pages.centroids[list],
                        &rotated[list],
                    );
                    for r in &pages.lists[list] {
                        cands.push((
                            scorer.key(&r.bits, r.dot, r.rnorm, r.rc),
                            r.tid,
                        ));
                    }
                }
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut exact: Vec<(f32, i64)> = cands
                    .iter()
                    .take(pool)
                    .map(|(_, tid)| {
                        let id = tids[tid];
                        (
                            exact_distance(
                                case.metric.local,
                                q,
                                &data.vectors[id as usize - 1],
                            ),
                            id,
                        )
                    })
                    .collect();
                exact.sort_by(|a, b| {
                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                });
                reference.push(
                    exact.iter().take(10).map(|e| e.1).collect(),
                );
            }

            Spi::run("SET cubelet.iterative_scan = 'off'")
                .expect("no iterative scan");
            let n_lists = f64::from(index_meta(&index).n_lists);
            Spi::run(&format!(
                "SET cubelet.scan_fraction = {}",
                (nprobe as f64 - 0.5) / n_lists
            ))
            .expect("fixed lists");
            rq_set_pool((pool / 100) as i32);
            rq_prune(false);
            let queries: Vec<String> =
                data.queries.iter().map(|q| rq_literal(q)).collect();
            let found =
                rq_via_index(&table, case.metric, "", &queries, 10);
            assert_eq!(
                found, reference,
                "{name}: the scan equals the record-major model"
            );
        }
    }

    /// Codes too wide for 64 records on a page use blocks of 32
    /// (1,536 dimensions) and 16 (2,000): the same layout,
    /// decoded, scanned and pruned correctly.
    #[pg_test]
    fn native_block_wide_codes_use_narrower_blocks() {
        for (dim, lanes, per_page) in
            [(1_536usize, 32usize, 32usize), (2_000, 16, 16)]
        {
            let code_bytes = tk::padded(dim) / 8;
            assert_eq!(
                rq_block_geometry(code_bytes, false),
                (lanes, per_page),
                "{dim}-d"
            );
            let table = format!("blk_wide_{dim}");
            let data = rq_native_table(
                &table,
                RQ_L2,
                dim,
                400,
                0x71DE + dim as u64,
                None,
            );
            let index = rq_index(
                &table,
                RQ_L2,
                "",
                "n_lists = 4, small_n_threshold = 50, seed = 3",
            );
            rq_assert_format_3(&index);
            let max_page: i32 = Spi::get_one(&format!(
                r#"
                    SELECT
                        max(n_records)
                    FROM
                        cubelet._debug_local_list_pages ('{index}')
                "#
            ))
            .expect("page counts")
            .expect("pages");
            assert_eq!(
                max_page as usize, per_page,
                "{dim}-d: full pages hold {per_page}"
            );
            rq_assert_pages_hold_reference_codes(
                &index,
                &table,
                RQ_L2,
                false,
                100,
                &[],
            );

            // `auto`: its first batch is the one that stops early (an
            // explicit `off` rescores the pool).
            set_iterative_scan("auto");
            Spi::run("SET cubelet.scan_fraction = 1.0")
                .expect("every list");
            rq_set_pool(10);
            let queries: Vec<String> = data
                .queries
                .iter()
                .take(20)
                .map(|q| rq_literal(q))
                .collect();
            let truth = rq_exact(&table, RQ_L2, "", &queries, 10);
            for on in [false, true] {
                rq_prune(on);
                let found =
                    rq_via_index(&table, RQ_L2, "", &queries, 10);
                assert_eq!(found, truth, "{dim}-d, prune {on}");
            }
        }
    }

    // ---- seed sweeps: the calibrated defaults on queries the build
    // never saw ----

    struct CalibSeedRun {
        seed: u32,
        row: CalibRow,
        fresh: f64,
    }

    /// The case built once per index seed (it moves the k-means
    /// start, the rotation and the sample rows), the calibrated
    /// defaults read on its 200 fresh queries.
    fn calib_seed_runs(
        name: &str,
        seeds: &[u32],
    ) -> Vec<CalibSeedRun> {
        let case = rq_case(name);
        let data =
            tk::mixture(&case.spec, 20_000, 200, case.data_seed);
        let table = format!("calib_seed_{name}");
        rq_table(&table, case.spec.dim, "");
        rq_load(&table, 1, &data.vectors, None);
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        let queries = calib_literals(&data.queries);
        let truth = rq_exact(&table, case.metric, "", &queries, 10);
        seeds
            .iter()
            .map(|&seed| {
                let index = rq_index(
                    &table,
                    case.metric,
                    "",
                    &format!("seed = {seed}"),
                );
                rq_assert_uses_index(
                    &table,
                    case.metric,
                    "",
                    &queries[0],
                );
                let row = calib_of(&index);
                let found = rq_via_index(
                    &table,
                    case.metric,
                    "",
                    &queries,
                    10,
                );
                Spi::run(&format!("DROP INDEX {index}"))
                    .expect("drop the index");
                CalibSeedRun {
                    seed,
                    row,
                    fresh: rq_recall(&found, &truth),
                }
            })
            .collect()
    }

    /// At least `reaching` builds read the target on fresh queries,
    /// and the sample overstates what fresh queries read by less
    /// than 0.01 at the median.
    fn calib_assert_seed_sweep(
        label: &str,
        runs: &[CalibSeedRun],
        reaching: usize,
    ) {
        let report: String = runs
            .iter()
            .map(|r| {
                format!(
                    "\n  seed {:>2}: probe {:?} pool {:?}, sample \
                     {:.4}, fresh {:.4}",
                    r.seed,
                    r.row.calib_nprobe,
                    r.row.calib_pool,
                    r.row.calib_recall.unwrap(),
                    r.fresh
                )
            })
            .collect();
        let mut gaps: Vec<f64> = runs
            .iter()
            .map(|r| f64::from(r.row.calib_recall.unwrap()) - r.fresh)
            .collect();
        gaps.sort_by(f64::total_cmp);
        let median =
            (gaps[(gaps.len() - 1) / 2] + gaps[gaps.len() / 2]) / 2.0;
        let reached = runs.iter().filter(|r| r.fresh >= 0.95).count();
        eprintln!(
            "calibration seeds, {label}: {reached} of {} reach \
             0.95, median gap {median:+.4}{report}",
            runs.len()
        );
        assert!(
            runs.iter().all(|r| r.row.calib_reached == Some(true)
                && f64::from(r.row.calib_recall.unwrap())
                    >= 0.95 + crate::local::calibrate::CALIB_OFFSET),
            "{label}: every build reaches the target plus the \
             offset on its sample:{report}"
        );
        assert!(
            reached >= reaching,
            "{label}: {reached} of {} builds read 0.95 on fresh \
             queries, want {reaching}:{report}",
            runs.len()
        );
        assert!(
            median < 0.01,
            "{label}: the sample overstates fresh queries by \
             {median:+.4} at the median:{report}"
        );
    }

    #[pg_test]
    fn native_calib_seed_mixture_768_cosine_reaches_the_target_on_fresh_queries()
     {
        let seeds: Vec<u32> = (1..=10).collect();
        let runs = calib_seed_runs("mixture_768_cosine", &seeds);
        calib_assert_seed_sweep("mixture 768-d cosine", &runs, 9);
    }

    #[pg_test]
    fn native_calib_seed_unnormalised_128_l2_reaches_the_target_on_fresh_queries()
     {
        let seeds: Vec<u32> = (1..=5).collect();
        let runs = calib_seed_runs("unnormalised_128_l2", &seeds);
        calib_assert_seed_sweep("unnormalised 128-d L2", &runs, 4);
    }

    // ---- end of the calibration tests ----
    // ---- end of the RaBitQ tests ----

    // ---- real SQLSTATEs and HINTs ----
    //
    // Every user-facing error carries the SQLSTATE of its class and
    // the fix as the HINT (`errors::SqlError`); the
    // internal-error rule is in docs/contributing.md#errors.

    #[pg_test]
    fn am_errors_carry_sqlstate_and_hint() {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE err_am (
                    id bigint PRIMARY KEY,
                    embedding vector (2))
            "#,
        )
        .expect("create table");

        let error = sql_error(
            r#"
                CREATE INDEX err_am_partial ON err_am USING cubelet (
                    embedding vector_l2_ops) WITH (mode = 'local')
                WHERE
                    id > 0
            "#,
        );
        assert_sql_error(&error, "0A000", &["partial indexes"]);
        assert_sql_hint(&error, "WHERE");

        let error = sql_error(
            "CREATE INDEX err_am_bits ON err_am USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', k_bits \
             = 100)",
        );
        assert_sql_error(&error, "22023", &["multiple of 8"]);
        assert_sql_hint(&error, "multiple of 8");
    }

    #[pg_test]
    fn native_index_errors_carry_sqlstate_and_hint() {
        install_am_opclasses();
        let dim = crate::local::pages::max_centroid_dimension() + 1;
        Spi::run(&format!(
            r#"
                CREATE TABLE err_native_wide (
                    id bigint PRIMARY KEY,
                    embedding vector ({dim}))
            "#
        ))
        .expect("create table");
        let error = sql_error(
            "CREATE INDEX err_native_wide_idx ON err_native_wide \
             USING cubelet (embedding vector_l2_ops) WITH (mode = \
             'local')",
        );
        assert_sql_error(&error, "54000", &["supports at most"]);
        assert_sql_hint(&error, "reduce the dimension");
    }

    #[pg_test]
    fn maintain_errors_carry_sqlstate_and_hint() {
        install_am_opclasses();
        Spi::run(
            r#"
                CREATE TABLE err_maint (
                    id bigint PRIMARY KEY,
                    embedding vector (2)
                );

                CREATE INDEX err_maint_idx ON err_maint USING cubelet
                    (embedding vector_l2_ops) WITH (mode = 'local')
            "#,
        )
        .expect("create a local index");

        let error = sql_error(
            r#"
                SELECT
                    *
                FROM
                    cubelet.index_drift ('err_maint_pkey'::regclass)
            "#,
        );
        assert_sql_error(
            &error,
            "42809",
            &["not a pg_cubelet access-method index"],
        );
        assert_sql_hint(&error, "USING cubelet");

        let error = sql_error(
            r#"
                SELECT
                    cubelet.schedule_maintenance (
                        'err_maint_idx'::regclass, drift_threshold =>
                        2)
            "#,
        );
        assert_sql_error(&error, "22023", &["drift_threshold"]);
        assert_sql_hint(&error, "between 0");
    }
}

/// This module is required by `cargo pgrx test` invocations.
/// It must be visible at the root of your extension crate.
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}

    #[must_use]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        // Custom GUCs must be registered before backends start, so
        // the extension has to be preloaded rather than
        // lazily loaded via CREATE EXTENSION. `worker_enabled
        // = off`: preloading also starts the real launcher BGW
        // in this test cluster, so this keeps it idle — otherwise it
        // would race the deterministic `#[pg_test]`s' own
        // maintenance fixtures.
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
