//! What a scan runs, decided once for the scan and for
//! `amcostestimate`'s price of it: a filtered scan's mode
//! ([`filtered_mode`]) and a batch's pool and probe count
//! ([`batch`]). The planner prices without the session's overrides,
//! so that a `SET` sweep does not move plans.

#![forbid(unsafe_code)]

use crate::engine::{
    buffer::Index,
    cache::Ranking,
    metapage::{self, INVALID_BLOCK, MetaPage},
    options::{ASSUMED_TOP_K, FALLBACK_POOL, fallback_nprobe},
    stats,
};
use crate::gucs::{
    FORCE_SCAN_MODE, ForceScanMode, IterativeScan, MODE_L_THRESHOLD,
    RESCORE_MULTIPLIER_OVERRIDE, SCAN_FRACTION_OVERRIDE,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanMode {
    L,
    H,
}

impl ScanMode {
    fn name(self) -> &'static str {
        match self {
            ScanMode::L => "L",
            ScanMode::H => "H",
        }
    }
}

/// `cubelet.force_scan_mode`, unless `auto`.
fn forced_scan_mode() -> Option<ScanMode> {
    match FORCE_SCAN_MODE.get() {
        ForceScanMode::Auto => None,
        ForceScanMode::L => Some(ScanMode::L),
        ForceScanMode::H => Some(ScanMode::H),
    }
}

/// A filtered scan's mode and the share of rows its key matches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlannedFilter {
    pub(crate) mode: ScanMode,
    /// The estimated fraction of rows the key matches.
    pub(crate) fraction: f64,
}

impl PlannedFilter {
    /// Logs the decision at DEBUG1, as the scan runs it.
    pub(super) fn log(
        self,
        meta: &MetaPage,
    ) {
        let name = self.mode.name();
        if meta.is_flat() {
            pgrx::debug1!(
                "pg_cubelet: filtered scan mode={name} (a flat index)"
            );
        } else if forced_scan_mode().is_some() {
            pgrx::debug1!(
                "pg_cubelet: filtered scan mode={name} (forced by \
                 cubelet.force_scan_mode)"
            );
        } else {
            pgrx::debug1!(
                "pg_cubelet: filtered scan mode={name} \
                 estimated_fraction={:.6} mode_l_threshold={}",
                self.fraction,
                MODE_L_THRESHOLD.get()
            );
        }
    }
}

/// The mode of a filtered scan on a filtered index whose key is
/// `point` (`None`: no single value, as a generic plan's `Param`;
/// `scan` module docs): L on a flat index, else
/// `cubelet.force_scan_mode` if set, else the estimated fraction
/// against `cubelet.mode_l_threshold`.
pub(crate) fn filtered_mode(
    index: Index,
    meta: &MetaPage,
    point: Option<i64>,
) -> PlannedFilter {
    let fraction = estimate_fraction(index, meta, point);
    let mode = if meta.is_flat() {
        ScanMode::L
    } else if let Some(forced) = forced_scan_mode() {
        forced
    } else if fraction <= MODE_L_THRESHOLD.get() {
        ScanMode::L
    } else {
        ScanMode::H
    };

    PlannedFilter { mode, fraction }
}

/// Estimated qualifying fraction of a filtered scan whose key is
/// `point` (`None`: no single value), on a filtered index.
fn estimate_fraction(
    index: Index,
    meta: &MetaPage,
    point: Option<i64>,
) -> f64 {
    if meta.stats_start == INVALID_BLOCK {
        // No stats page (shouldn't happen for a filtered index
        // ambuild wrote — it always writes one) — assume
        // unselective, the mode that degrades gracefully.
        1.0
    } else if let Some(value) = point {
        // The on-disk insert counter, not the cached copy (which
        // never sees inserts): the staleness correction must track
        // the true count to keep biasing toward mode L (`stats.rs`).
        let inserted = metapage::read_inserted_count_fresh(index);
        stats::read(index, meta.stats_start)
            .estimate_fraction(value, inserted)
    } else {
        // No single value is assumed to match every row, like a
        // missing stats page.
        1.0
    }
}

/// Who a [`batch`] is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum For {
    /// A scan, under the session's settings, over the directory's
    /// `n_lists` lists; `iterative` past `off`'s first batch.
    Scan { n_lists: usize, iterative: bool },
    /// `amcostestimate`: `off`'s first batch over the metapage's
    /// lists, without the session's overrides.
    Planner,
}

/// What a mode-H batch probes and rescores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Batch {
    /// Rows exact-rescored per batch.
    pub(crate) pool: usize,
    /// Lists in the first batch. At least 1 for an iterative scan,
    /// whose later batches probe as many again.
    pub(crate) nprobe: usize,
    pub(crate) ranking: Ranking,
}

/// The [`Batch`] of a scan on `meta`, `filtered` behind a pushed key.
pub(crate) fn batch(
    meta: &MetaPage,
    filtered: bool,
    caller: For,
) -> Batch {
    let (multiplier, fraction, n_lists, iterative) = match caller {
        For::Scan { n_lists, iterative } => (
            RESCORE_MULTIPLIER_OVERRIDE.get(),
            SCAN_FRACTION_OVERRIDE.get(),
            n_lists,
            iterative,
        ),
        For::Planner => (0, 0.0, meta.n_lists as usize, false),
    };

    Batch {
        pool: pool_for(
            multiplier,
            meta.rescore_multiplier,
            meta.default_pool(),
            filtered,
        ),
        nprobe: nprobe_for(
            meta.default_nprobe(),
            n_lists,
            fraction,
            filtered,
            iterative,
        ),
        // By groups only where the probe count is calibrated for
        // what they miss: not behind a pushed key. An iterative scan
        // can want every list.
        ranking: if filtered || iterative {
            Ranking::Every
        } else {
            Ranking::ByGroups
        },
    }
}

/// Whether a batch stops its rescore early
/// ([`crate::engine::blockscan::rescore_progressive`]): the first
/// batch of an `auto` scan, with `cubelet.scan_prune` on. An explicit
/// `off` is the whole rescored pool and nothing more (the index
/// cannot see a residual `WHERE` that filters it), and an iterative
/// mode rescores every batch whole.
pub(super) fn early_stop(
    setting: IterativeScan,
    scan_prune: bool,
) -> bool {
    scan_prune && setting == IterativeScan::Auto
}

/// Rows the scan rescores. A session `rescore_multiplier` wins; a
/// scan with a pushed key keeps [`FALLBACK_POOL`] unless the
/// reloption pinned one, because calibration measured unfiltered
/// scans: with the key in the loop every candidate qualifies, and a
/// 300-row pool left `iterative_scan = off` with 3 of 10 rows.
/// Otherwise the index's default pool.
fn pool_for(
    session_multiplier: i32,
    reloption_multiplier: u32,
    default_pool: u32,
    pushed_key: bool,
) -> usize {
    if session_multiplier > 0 {
        session_multiplier as usize * ASSUMED_TOP_K
    } else if pushed_key && reloption_multiplier == 0 {
        FALLBACK_POOL as usize
    } else {
        default_pool as usize
    }
}

/// The index's default probe count (`stored`: calibrated, else
/// [`fallback_nprobe`]), unless [`SCAN_FRACTION_OVERRIDE`]
/// (`session_fraction`) is set: then it's computed from that
/// fraction and the directory's current size (`n_lists_now`). The
/// override wins, filtered or not.
///
/// A mode-H filtered scan tests the key in the codes loop, so probing
/// more lists is nearly free: it ramps to `min(0.5, 16 /
/// sqrt(n_lists))` (on the 1 % correlated cross-tenant fixture, 0.5
/// reached 0.967 recall at 9.7 ms where `4 / sqrt(n_lists)` plateaued
/// at 0.833).
///
/// An iterative scan (`relaxed_order`, `strict_order`, what `auto`
/// goes on with) keeps [`fallback_nprobe`]: it fills a `LIMIT` behind
/// a residual `WHERE`, and the first lists' candidates decide which
/// rows it returns (recall@100 behind a 10 % residual: 0.63 at 48
/// lists, 0.53 at 25). The pool needs no such care: the scan deepens
/// until the executor is satisfied.
fn nprobe_for(
    stored: u32,
    n_lists_now: usize,
    session_fraction: f64,
    is_filtered: bool,
    iterative: bool,
) -> usize {
    if session_fraction > 0.0 {
        return ((session_fraction * n_lists_now as f64).ceil()
            as usize)
            .clamp(1, n_lists_now.max(1));
    }
    if is_filtered {
        let unfiltered_fraction =
            4.0 / (n_lists_now.max(1) as f64).sqrt();
        let ramped_fraction = (unfiltered_fraction * 4.0).min(0.5);

        return ((ramped_fraction * n_lists_now as f64).ceil()
            as usize)
            .clamp(1, n_lists_now.max(1));
    }
    if iterative {
        return fallback_nprobe(n_lists_now as u32) as usize;
    }

    (stored as usize).min(n_lists_now)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_first_batch_of_auto_stops_early_and_scan_prune_off_stops_it_everywhere()
     {
        use IterativeScan::{Auto, Off, RelaxedOrder, StrictOrder};

        for (setting, scan_prune, want) in [
            (Auto, true, true),
            (Auto, false, false),
            (Off, true, false),
            (Off, false, false),
            (RelaxedOrder, true, false),
            (StrictOrder, true, false),
        ] {
            assert_eq!(
                early_stop(setting, scan_prune),
                want,
                "{setting:?}, scan_prune {scan_prune}"
            );
        }
    }

    #[test]
    fn unfiltered_scans_use_the_stored_default_probe_count() {
        assert_eq!(nprobe_for(26, 1000, 0.0, false, false), 26);
        assert_eq!(nprobe_for(127, 1000, 0.0, false, false), 127);
        assert_eq!(nprobe_for(500, 300, 0.0, false, false), 300);
    }

    #[test]
    fn iterative_scans_keep_the_fallback_probe_count_whatever_was_calibrated()
     {
        for n in [1usize, 3, 100, 142, 1000, 31_623] {
            for stored in [1, 8, 25, 127] {
                assert_eq!(
                    nprobe_for(stored, n, 0.0, false, true),
                    fallback_nprobe(n as u32) as usize
                );
            }
        }
        assert_eq!(nprobe_for(26, 1000, 0.0, false, true), 127);
    }

    #[test]
    fn an_iterative_scan_always_probes_a_list() {
        for n in [0usize, 1, 1000] {
            for fraction in [0.0, 1e-9, 1.0] {
                for filtered in [false, true] {
                    let nprobe =
                        nprobe_for(0, n, fraction, filtered, true);
                    assert!(nprobe >= 1, "{n} {fraction} {filtered}");
                }
            }
        }
    }

    #[test]
    fn the_pool_is_the_session_setting_then_the_index_default_and_a_pushed_key_keeps_the_fallback()
     {
        assert_eq!(pool_for(0, 0, 200, false), 200);
        assert_eq!(pool_for(0, 0, 2000, false), 2000);
        assert_eq!(
            pool_for(0, 0, 200, true),
            1000,
            "a pushed key: the fallback pool"
        );
        assert_eq!(pool_for(0, 0, 100, true), 1000);
        assert_eq!(pool_for(0, 3, 300, false), 300);
        assert_eq!(
            pool_for(0, 3, 300, true),
            300,
            "a pinned pool applies to a pushed key too"
        );

        for pushed_key in [false, true] {
            assert_eq!(
                pool_for(7, 3, 300, pushed_key),
                700,
                "the session setting wins"
            );
            assert_eq!(pool_for(1000, 0, 200, pushed_key), 100_000);
        }
    }

    #[test]
    fn the_filtered_ramp_is_independent_of_the_unfiltered_default() {
        for stored in [1, 26, 127] {
            assert_eq!(
                nprobe_for(stored, 1000, 0.0, true, false),
                500
            );
            assert_eq!(
                nprobe_for(stored, 1000, 0.0, true, true),
                500
            );
            assert_eq!(nprobe_for(stored, 100, 0.0, true, false), 50);
        }
        assert_eq!(
            nprobe_for(26, 1_000_000, 0.0, true, false),
            16_000
        );
    }

    #[test]
    fn a_session_fraction_wins_on_every_path() {
        for (filtered, iterative) in [
            (false, false),
            (true, false),
            (false, true),
            (true, true),
        ] {
            assert_eq!(
                nprobe_for(26, 1000, 0.025, filtered, iterative),
                25
            );
            assert_eq!(
                nprobe_for(26, 1000, 1.0, filtered, iterative),
                1000
            );
            assert_eq!(
                nprobe_for(26, 1000, 1e-9, filtered, iterative),
                1
            );
        }
    }
}
