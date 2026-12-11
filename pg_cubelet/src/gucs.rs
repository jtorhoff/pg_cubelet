//! Every `cubelet.*` setting: its value and its registration. The
//! code that uses a setting reads the static, or the small accessor
//! beside it where the value needs resolving
//! (`options::build_parallelism`).

use std::ffi::CString;

use pgrx::{
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    prelude::*,
};

// ---- maintenance and the background worker ----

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

/// Whether the worker REINDEXes an index whose drift reached its
/// schedule's threshold; off by default (auto-REINDEX is opt-in).
pub(crate) static AUTO_MAINTAIN: GucSetting<bool> =
    GucSetting::<bool>::new(false);

// ---- the access method ----

/// `SHOW cubelet.am_enabled`'s default — the AM planner-visibility
/// kill switch: when off, `am::amcostestimate` reports
/// [`pg_sys::disable_cost`] so the planner never picks a
/// `pg_cubelet`-AM index.
pub(crate) static AM_ENABLED: GucSetting<bool> =
    GucSetting::<bool>::new(true);

/// `cubelet.iterative_scan`: keep fetching past the first batch (the
/// next lists, `engine::scan`) while the executor wants more rows.
/// `strict_order` drops rows that would arrive out of distance
/// order (so it may return fewer rows), `relaxed_order` keeps them.
/// `auto` (the boot value) returns `off`'s first batch and goes on as
/// `relaxed_order` only if the executor asks for more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PostgresGucEnum)]
pub(crate) enum IterativeScan {
    #[name = c"auto"]
    Auto,
    #[name = c"off"]
    Off,
    #[name = c"relaxed_order"]
    RelaxedOrder,
    #[name = c"strict_order"]
    StrictOrder,
}
pub(crate) static ITERATIVE_SCAN: GucSetting<IterativeScan> =
    GucSetting::<IterativeScan>::new(IterativeScan::Auto);

/// `SHOW cubelet.max_scan_tuples`'s default — the most exact-rescored
/// rows an iterative scan fetches before it ends quietly (see
/// `engine::scan`).
pub(crate) static MAX_SCAN_TUPLES: GucSetting<i32> =
    GucSetting::<i32>::new(20_000);

// ---- scan-time overrides ----

/// `SHOW cubelet.rescore_multiplier`'s default (`0` = no override) —
/// scan-time overrides for the two knobs the build fixes (the pool
/// and the probe count). Both default to a sentinel meaning "no
/// override, use what the build put in the metapage/reloptions";
/// setting either lets `SET` (session-, or even query-scoped via `SET
/// LOCAL`) sweep the knob across a whole benchmark run with zero
/// `REINDEX`s. Not a substitute for real `LIMIT` propagation (no such
/// `IndexAmRoutine` hook exists — see `scan::ASSUMED_TOP_K`).
pub(crate) static RESCORE_MULTIPLIER_OVERRIDE: GucSetting<i32> =
    GucSetting::<i32>::new(0);
/// `SHOW cubelet.scan_fraction`'s default — overrides the probe count
/// the index calibrated at build (`MetaPage::default_nprobe`), at
/// SCAN time: `0.0` means "use the index's own", any value in `(0.0,
/// 1.0]` recomputes `nprobe = clamp(ceil(fraction * n_lists), 1,
/// n_lists)` fresh, per scan, from the CURRENT directory size —
/// letting a sweep vary this without rebuilding the list pages the
/// fraction has no other effect on.
pub(crate) static SCAN_FRACTION_OVERRIDE: GucSetting<f64> =
    GucSetting::<f64>::new(0.0);
/// `SHOW cubelet.scan_prune`'s default: whether the first batch of an
/// `auto` native scan stops rescoring once the error bound shows that
/// no remaining candidate can enter the top rows
/// (`engine::blockscan::rescore_progressive`).
pub(crate) static SCAN_PRUNE: GucSetting<bool> =
    GucSetting::<bool>::new(true);
/// `SHOW cubelet.mode_l_threshold`'s default — the two-mode filtered
/// scan's selectivity boundary (`scan` module docs): estimated
/// qualifying fraction at or below this runs mode L (filter-first
/// exact), above it mode H (IVF probe + in-loop filter). 0.01: mode
/// L's cost grows with the matching rows (1M x 768-d: 76 ms at 1%,
/// 137 ms at 2%; mode H about 20 ms), and below 1% mode H's recall
/// fell to 0.914 on a correlated key.
pub(crate) static MODE_L_THRESHOLD: GucSetting<f64> =
    GucSetting::<f64>::new(0.01);
/// `SHOW cubelet.force_scan_mode`'s default — `'auto'` (use the
/// estimator + threshold), `'l'`, or `'h'`. The documented fallback
/// if the stats sketch proves unsound for some corpus (see
/// `engine::stats`'s accuracy-limits section), and the lever the
/// mode-boundary sweeps drive directly.
pub(crate) static FORCE_SCAN_MODE: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c"auto"));

// ---- builds ----

/// `SHOW cubelet.build_parallelism`'s default: `-1` is auto,
/// `min(8, cores / 2)`, resolved at build time by
/// `options::build_parallelism` (the core count is not a constant).
/// Half the cores leaves the rest to concurrent backends during a
/// foreground build; the cap of 8 is where the measured speedup
/// (200k x 768-d: 5.95x at 8 threads, 7.40x at 12) starts to bend as
/// the assign loops turn memory-bound. `0` always means serial, never
/// auto: the byte-identical cross-check in
/// `tests/build_parallelism.rs` depends on forcing it.
pub(crate) static BUILD_PARALLELISM: GucSetting<i32> =
    GucSetting::<i32>::new(-1);

/// Registers every setting, then reserves the `cubelet.` prefix so
/// `SET cubelet.<typo> = ...` is an error, not a placeholder. Called
/// once from `_PG_init`.
pub(crate) fn init() {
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
    GucRegistry::define_bool_guc(
        c"cubelet.auto_maintain",
        c"Whether the pg_cubelet background worker automatically \
          REINDEXes a pg_cubelet index once \
          cubelet.schedule_maintenance's drift threshold is reached. \
          A maintenance REINDEX is a plain, blocking rebuild (same \
          locks as any REINDEX) — off by default so it never fires \
          unannounced; \
          schedule_maintenance/index_drift/maintenance_status work \
          regardless of this GUC.",
        c"",
        &AUTO_MAINTAIN,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"cubelet.am_enabled",
        c"Whether the planner may pick a pg_cubelet access-method \
          index. When off, amcostestimate reports disable_cost so \
          plans always fall back to a seqscan.",
        c"",
        &AM_ENABLED,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_enum_guc(
        c"cubelet.iterative_scan",
        c"Whether a pg_cubelet index scan keeps fetching past its \
          first batch while the executor still wants rows: auto \
          (returns off's first batch with the early stop and then \
          goes on as relaxed_order), off (one batch), relaxed_order \
          (ordered per batch) or strict_order (ordered, but may \
          return fewer rows).",
        c"Prefer relaxed_order and re-sort its few rows in a CTE for \
          exact order: strict_order drops every row closer than the \
          last one it returned and can rescore up to max_scan_tuples \
          rows for a handful of results.",
        &ITERATIVE_SCAN,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.max_scan_tuples",
        c"Exact-rescored rows an iterative pg_cubelet index scan may \
          fetch before it ends quietly: the first batch is never \
          cut, a later slice is cut to what the cap leaves.",
        c"",
        &MAX_SCAN_TUPLES,
        1,
        i32::MAX,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.rescore_multiplier",
        c"Overrides every pg_cubelet index's rescore pool (this \
          times 100 rows) for scans in this session (0 = no \
          override: each index's own rescore_multiplier reloption, \
          else the pool its build calibrated).",
        c"",
        &RESCORE_MULTIPLIER_OVERRIDE,
        0,
        1000,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"cubelet.scan_fraction",
        c"Overrides every pg_cubelet index's IVF probe fraction \
          (nprobe / n_lists) for scans in this session (0.0 = no \
          override: unfiltered scans use each index's own calibrated \
          nprobe, iterative scans 4 / sqrt(n_lists), and FILTERED \
          mode-H scans an automatically ramped fraction — min(0.5, \
          16 / sqrt(n_lists)), already 0.5 up to about 1000 lists, \
          so a pushed key gains here only above 0.5 — since in-loop \
          filtering makes extra probed lists nearly free; any \
          explicit value here wins).",
        c"",
        &SCAN_FRACTION_OVERRIDE,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_bool_guc(
        c"cubelet.scan_prune",
        c"Whether the first batch of an auto native scan stops \
          rescoring once the estimator's error bound shows that no \
          remaining candidate can enter the top rows of the pool \
          (on); off rescores the whole pool (rescore_multiplier x \
          100 rows), as pg_pinecone 0.9 did. An explicit \
          iterative_scan = off always rescores the whole pool.",
        c"",
        &SCAN_PRUNE,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_float_guc(
        c"cubelet.mode_l_threshold",
        c"Estimated filter selectivity at or below which a filtered \
          pg_cubelet scan uses mode L (filter-first exact scan, \
          recall 1.0) instead of mode H (IVF probe with in-loop \
          filtering).",
        c"",
        &MODE_L_THRESHOLD,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_string_guc(
        c"cubelet.force_scan_mode",
        c"Forces every filtered pg_cubelet scan's mode: 'auto' \
          (selectivity estimate vs cubelet.mode_l_threshold), 'l', \
          or 'h'.",
        c"",
        &FORCE_SCAN_MODE,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.build_parallelism",
        c"Worker-thread count for a pg_cubelet index build's k-means \
          training and final centroid-assignment phases (-1 = auto: \
          min(8, cores/2); 0 = fully serial, for determinism \
          cross-checks; all values, including auto's resolved count, \
          produce byte-identical index pages for the same (seed, \
          data)).",
        c"",
        &BUILD_PARALLELISM,
        -1,
        1024,
        GucContext::Userset,
        GucFlags::default(),
    );

    crate::pg::reserve_guc_prefix();
}
