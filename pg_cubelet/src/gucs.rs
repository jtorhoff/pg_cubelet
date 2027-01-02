//! Every `cubelet.*` setting: its value and its registration. The
//! code that uses a setting reads the static, or the small accessor
//! beside it where the value needs resolving
//! (`options::build_parallelism`).

#![forbid(unsafe_code)]

use std::ffi::CString;

use pgrx::{
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    prelude::*,
};

// ---- maintenance and the background worker ----
//
// The settings that decide whether and when the worker, a superuser
// that serves every role's indexes, maintains one are `Suset`: it
// takes them from its database, whose owner could otherwise stop the
// maintenance of other roles' indexes, or have it rebuild them at
// any size (`ALTER DATABASE .. SET`).

/// Consecutive failed maintenance attempts an index's schedule
/// tolerates before it parks (`maintain::table::record_failure`).
pub(crate) static MAINTENANCE_MAX_ATTEMPTS: GucSetting<i32> =
    GucSetting::<i32>::new(10);

/// Whether the launcher spawns per-database workers: `Sighup`, as it
/// is a cluster-wide toggle for a background process. The test
/// cluster boots it `off` so no worker races the tests' fixtures.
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

/// Whether the worker looks after the scheduled indexes: tests and
/// recalibrates them and finds those due for a rebuild. On by
/// default: scheduling an index is the opt-in.
pub(crate) static AUTO_MAINTAIN: GucSetting<bool> =
    GucSetting::<bool>::new(true);

/// `cubelet.auto_rebuild_at`: the sizes, in rows, at which the
/// worker rebuilds a growing index ([`RebuildSizes`]).
pub(crate) static AUTO_REBUILD_AT: GucSetting<Option<CString>> =
    GucSetting::<Option<CString>>::new(Some(c"100000, 1000000"));

/// The sizes the worker rebuilds an index at. Few and far apart, as
/// a rebuild buys little until the table has grown several times:
/// an index rebuilt at 2,000 rows only searched 1.3 times as long as
/// a fresh one at 500,000, 1.7 times where new topics came in
/// (wiki_dpr 384-d). None much past the last: those take minutes to
/// hours, at a time nobody chose.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct RebuildSizes(Vec<u64>);

impl RebuildSizes {
    pub(crate) fn current() -> Self {
        AUTO_REBUILD_AT
            .get()
            .and_then(|list| Self::parse(list.to_str().ok()?))
            .unwrap_or_default()
    }

    /// A list of row counts above 0; `None` for anything else.
    pub(crate) fn parse(list: &str) -> Option<Self> {
        if list.trim().is_empty() {
            return Some(Self::default());
        }

        list.split(',')
            .map(|size| {
                size.trim().parse().ok().filter(|&size| size > 0)
            })
            .collect::<Option<_>>()
            .map(Self)
    }

    /// Whether the worker rebuilds an index of `rows` at all: up to
    /// twice the largest size.
    pub(crate) fn allow(
        &self,
        rows: u64,
    ) -> bool {
        self.0
            .iter()
            .max()
            .is_some_and(|most| rows <= most.saturating_mul(2))
    }

    /// Whether an index built on `built` rows has passed a size by
    /// growing to `rows`: at least twice as many, as less gains too
    /// little.
    pub(crate) fn passed(
        &self,
        built: u64,
        rows: u64,
    ) -> bool {
        rows >= built.saturating_mul(2)
            && self.0.iter().any(|&size| built < size && size <= rows)
    }
}

/// Whether the worker's maintenance REINDEX is `CONCURRENTLY`
/// (`maintain::concurrent`): on by default, so writes go on during
/// it; off rebuilds faster, with half the extra disk, under a lock
/// that blocks writes.
pub(crate) static MAINTAIN_CONCURRENTLY: GucSetting<bool> =
    GucSetting::<bool>::new(true);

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

/// `SHOW cubelet.rescore_multiplier`'s default (`0` = no override):
/// with `cubelet.scan_fraction`, overrides the two knobs the build
/// fixes (pool and probe count) per session, so a sweep needs no
/// `REINDEX`.
pub(crate) static RESCORE_MULTIPLIER_OVERRIDE: GucSetting<i32> =
    GucSetting::<i32>::new(0);
/// `SHOW cubelet.scan_fraction`'s default (`0.0` = the index's
/// calibrated probe count): any value in `(0.0, 1.0]` probes
/// `clamp(ceil(fraction * n_lists), 1, n_lists)` of the current
/// directory.
pub(crate) static SCAN_FRACTION_OVERRIDE: GucSetting<f64> =
    GucSetting::<f64>::new(0.0);
/// `SHOW cubelet.scan_prune`'s default: whether the first batch of an
/// `auto` native scan stops rescoring once the error bound shows that
/// no remaining candidate can enter the top rows
/// (`engine::blockscan::rescore_progressive`).
pub(crate) static SCAN_PRUNE: GucSetting<bool> =
    GucSetting::<bool>::new(true);
/// `SHOW cubelet.mode_l_threshold`'s default — the two-mode filtered
/// scan's selectivity boundary on an index with lists (`scan` module
/// docs; a flat index always runs mode L): estimated
/// qualifying fraction at or below this runs mode L (filter-first
/// exact), above it mode H (IVF probe + in-loop filter). 0.01: mode
/// L's cost grows with the matching rows (1M x 768-d: 76 ms at 1%,
/// 137 ms at 2%; mode H about 20 ms), and below 1% mode H's recall
/// fell to 0.914 on a correlated key.
pub(crate) static MODE_L_THRESHOLD: GucSetting<f64> =
    GucSetting::<f64>::new(0.01);
/// `cubelet.force_scan_mode`: `auto` (the boot value: the estimate
/// against `cubelet.mode_l_threshold`), `l` or `h`. Overrides the
/// stats sketch where it misleads (`engine::stats`). A flat index
/// runs `l` whatever it says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PostgresGucEnum)]
pub(crate) enum ForceScanMode {
    #[name = c"auto"]
    Auto,
    #[name = c"l"]
    L,
    #[name = c"h"]
    H,
}
pub(crate) static FORCE_SCAN_MODE: GucSetting<ForceScanMode> =
    GucSetting::<ForceScanMode>::new(ForceScanMode::Auto);

// ---- builds ----

/// `SHOW cubelet.build_parallelism`'s default: `-1` is auto,
/// `cores / 2`, resolved at build time by
/// `options::build_parallelism` (the core count is not a
/// constant). Half the cores leaves the rest to concurrent backends
/// during a foreground build. `0` always means serial, never auto:
/// the byte-identical cross-check in `tests/build_parallelism.rs`
/// depends on forcing it.
pub(crate) static BUILD_PARALLELISM: GucSetting<i32> =
    GucSetting::<i32>::new(-1);

/// `SHOW cubelet.build_work_mem`'s default, in kB: the most a build
/// holds (`engine::build`). 256 MB fits a full batch of the
/// k-means sample held as E3M4 at 1,000 lists of up to about 1,800
/// dimensions, with the sample's draw and sort; more lists or
/// dimensions make a batch smaller.
pub(crate) static BUILD_WORK_MEM: GucSetting<i32> =
    GucSetting::<i32>::new(DEFAULT_BUILD_WORK_MEM);

const DEFAULT_BUILD_WORK_MEM: i32 = 256 << 10;

/// `cubelet.build_work_mem`'s minimum, in kB: 64 MB. Under
/// `pg_test` it is 64 kB, so that a test can shrink the sample or
/// send the sort to disk with a small table.
pub(crate) const MIN_BUILD_WORK_MEM: i32 =
    if cfg!(feature = "pg_test") {
        64
    } else {
        64 << 10
    };

/// `cubelet.build_work_mem`'s maximum, in kB: none of its own,
/// the most an integer setting takes (2 TB), as
/// `maintenance_work_mem`'s is.
pub(crate) const MAX_BUILD_WORK_MEM: i32 = i32::MAX;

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
        GucContext::Suset,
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
        c"Whether the pg_cubelet background worker tests and \
          recalibrates the scheduled indexes and finds one due for \
          a rebuild once its search debt reaches \
          cubelet.schedule_maintenance's threshold (see \
          cubelet.auto_rebuild_at), and schedules a flat index that \
          inserts grew to twice its small_n_threshold, once its \
          table's statistics show small_n_threshold vectors. Off, \
          index_overread, index_drift and maintenance_status \
          still report.",
        c"",
        &AUTO_MAINTAIN,
        GucContext::Suset,
        GucFlags::default(),
    );
    crate::pg::define_rebuild_sizes_guc(
        c"cubelet.auto_rebuild_at",
        c"Sizes, in rows, at which the pg_cubelet background worker \
          REINDEXes a scheduled index that grew past one of them \
          and to twice its rows since its last build. Any other \
          index that is due, or one whose table has more vectors \
          than twice the largest size, it warns of in the server \
          log instead.",
        c"Row counts above 0, separated by commas. Empty: it only \
          warns, of a flat index that outgrew its \
          small_n_threshold too. Does nothing while \
          cubelet.auto_maintain is off.",
        &AUTO_REBUILD_AT,
    );
    GucRegistry::define_bool_guc(
        c"cubelet.maintain_concurrently",
        c"Whether the pg_cubelet worker's maintenance REINDEX is \
          CONCURRENTLY, letting writes go on. Off: a plain REINDEX, \
          faster and with half the extra disk, that blocks writes.",
        c"",
        &MAINTAIN_CONCURRENTLY,
        GucContext::Suset,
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
          (on); off rescores the whole pool. An explicit \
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
          filtering). A flat index always uses mode L.",
        c"",
        &MODE_L_THRESHOLD,
        0.0,
        1.0,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_enum_guc(
        c"cubelet.force_scan_mode",
        c"Forces every filtered pg_cubelet scan's mode: 'auto' \
          (selectivity estimate vs cubelet.mode_l_threshold), 'l', \
          or 'h'. A flat index always uses 'l'.",
        c"",
        &FORCE_SCAN_MODE,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.build_parallelism",
        c"Worker-thread count for a pg_cubelet index build's k-means \
          training and final centroid-assignment phases (-1 = auto: \
          half the cores; 0 = fully serial, for determinism \
          cross-checks; all values, including auto's resolved count, \
          produce byte-identical index pages for the same (seed, \
          data, cubelet.build_work_mem)).",
        c"",
        &BUILD_PARALLELISM,
        -1,
        1024,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.build_work_mem",
        c"Most memory a pg_cubelet index build holds (CREATE INDEX, \
          REINDEX, the worker's REINDEX), in place of \
          maintenance_work_mem, at least 64MB: past it the \
          build sorts on temporary files, and trains k-means on \
          its sample in smaller batches.",
        c"",
        &BUILD_WORK_MEM,
        MIN_BUILD_WORK_MEM,
        MAX_BUILD_WORK_MEM,
        GucContext::Userset,
        GucFlags::UNIT_KB,
    );

    crate::pg::reserve_guc_prefix();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(list: &str) -> RebuildSizes {
        RebuildSizes::parse(list).unwrap()
    }

    #[test]
    fn rebuild_sizes_are_row_counts_above_0() {
        assert_eq!(sizes("100000, 1000000").0, [100_000, 1_000_000]);
        assert_eq!(sizes(" 5 ").0, [5]);
        assert_eq!(sizes(" "), RebuildSizes::default());
        for bad in ["100k", "0", "-1", "1,,2", "1,", "1.5"] {
            assert_eq!(RebuildSizes::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn an_index_passes_a_size_once_it_has_doubled() {
        let ships = sizes("100000, 1000000");
        for (built, rows, passed) in [
            (2_000, 99_999, false),
            (2_000, 100_000, true),
            // Less than twice its rows.
            (90_000, 110_000, false),
            (90_000, 180_000, true),
            // The size was its build's.
            (100_000, 900_000, false),
            (100_000, 1_000_000, true),
            (1_000_000, 9_000_000, false),
        ] {
            assert_eq!(
                ships.passed(built, rows),
                passed,
                "{built} to {rows}"
            );
        }
        assert!(!sizes("").passed(0, u64::MAX));
    }

    #[test]
    fn an_index_past_twice_the_largest_size_is_left() {
        // In any order.
        let sizes = sizes("1000000, 100000");
        assert!(sizes.allow(2_000));
        assert!(sizes.allow(2_000_000));
        assert!(!sizes.allow(2_000_001));
        assert!(!RebuildSizes::default().allow(0));
    }

    /// What ships: 256 MB, at least 64 MB, at most what an integer
    /// setting takes. A `pg_test` build's minimum is not it.
    #[test]
    fn build_work_mem_ships_at_256_mb_from_64_mb_up() {
        assert_eq!(DEFAULT_BUILD_WORK_MEM, 262_144);
        assert_eq!(MAX_BUILD_WORK_MEM, 2_147_483_647);
        if !cfg!(feature = "pg_test") {
            assert_eq!(MIN_BUILD_WORK_MEM, 65_536);
        }
    }
}
