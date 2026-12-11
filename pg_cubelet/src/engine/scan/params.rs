//! The pool and probe count a scan uses: the session overrides, the
//! build's calibrated defaults, and the 0.9.0 values a pushed key or
//! an iterative scan keeps.

use crate::gucs::{
    IterativeScan, RESCORE_MULTIPLIER_OVERRIDE,
    SCAN_FRACTION_OVERRIDE,
};
use crate::engine::{
    metapage::MetaPage,
    options::{FALLBACK_POOL, legacy_nprobe},
};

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
/// scan with a pushed key keeps the 0.9.0 pool unless the reloption
/// pinned one, because the calibration measured unfiltered scans:
/// with the key in the scan loop the pool is cut over candidates that
/// all qualify, and a 300-row pool there left `iterative_scan = off`
/// with 3 of 10 rows. Otherwise the index's default pool.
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

pub(super) fn effective_pool(
    meta: &MetaPage,
    pushed_key: bool,
) -> usize {
    pool_for(
        RESCORE_MULTIPLIER_OVERRIDE.get(),
        meta.rescore_multiplier,
        meta.default_pool(),
        pushed_key,
    )
}

/// The index's default probe count (calibrated, else the 0.9.0 rule),
/// unless [`SCAN_FRACTION_OVERRIDE`] is set for this session — in
/// which case it's recomputed from the override fraction and the
/// directory's ACTUAL size (`n_lists_now`), not the metapage's stored
/// `n_lists`.
///
/// A mode-H FILTERED scan (`is_filtered`) intersects the filter in
/// the same codes loop (`scan_list`), so an unqualifying record costs
/// one extra compare and probing more lists is nearly free: its
/// default fraction ramps to `min(0.5, 16 / sqrt(n_lists))`
/// (measured: raising the fraction to 0.5 on the 1% correlated
/// cross-tenant fixture delivered 0.967 recall @ 9.7ms
/// where 4/sqrt(n_lists) plateaued at 0.833). The ramp is its own
/// constant, not derived from the unfiltered default, which was cut
/// to `0.8 / sqrt(n_lists)`.
///
/// An iterative scan (`relaxed_order`, `strict_order`, what `auto`
/// goes on with) keeps the 0.9.0 `4 / sqrt(n_lists)`: it fills a
/// `LIMIT` behind a residual `WHERE`, and the candidates of the first
/// lists decide which rows it returns (recall@100 behind a 10%
/// residual: 0.63 at 48 lists, 0.53 at 25). The pool needs no such
/// care: the scan deepens until the executor is satisfied. A
/// [`SCAN_FRACTION_OVERRIDE`] wins outright, filtered or not.
pub(super) fn effective_nprobe(
    meta: &MetaPage,
    n_lists_now: usize,
    is_filtered: bool,
    iterative: bool,
) -> usize {
    nprobe_for(
        meta.default_nprobe(),
        n_lists_now,
        SCAN_FRACTION_OVERRIDE.get(),
        is_filtered,
        iterative,
    )
}

/// What `amcostestimate` prices a first batch at: [`effective_pool`]
/// and [`effective_nprobe`] without the session overrides, so that a
/// `SET` sweep does not move plans.
pub(crate) fn planned_pool_and_nprobe(
    meta: &MetaPage,
    pushed_key: bool,
) -> (u32, u32) {
    let pool = pool_for(
        0,
        meta.rescore_multiplier,
        meta.default_pool(),
        pushed_key,
    );
    let lists = meta.n_lists as usize;
    let nprobe = nprobe_for(
        meta.default_nprobe(),
        lists,
        0.0,
        pushed_key,
        false,
    );
    (pool as u32, nprobe as u32)
}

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
        return legacy_nprobe(n_lists_now as u32) as usize;
    }
    (stored as usize).min(n_lists_now)
}

/// The scan has no way to learn the query's real `LIMIT` (see module
/// docstring), so the exact-rescore pool size is
/// `rescore_multiplier * ASSUMED_TOP_K` rather than
/// `rescore_multiplier * k` — a fixed
/// stand-in for "the largest `LIMIT` this index is tuned to answer
/// with full pool resolution". A `LIMIT` at or below this is filled
/// from the pool, in exact order among the rows rescored: under `off`
/// that is the whole pool, under `auto`'s first batch the early stop
/// certifies only the pool's exact top `k = max(10, pool / 10)` and
/// the ranks after it are the rows fetched. Above the pool a
/// scan under `off` under-returns rather than misordering (`auto`
/// goes on). Propagating the planner's actual `LIMIT` into the AM
/// (there's no existing `IndexAmRoutine` hook for it — it would need
/// a new support function or a planner-side hint) is the natural
/// follow-up.
pub(crate) const ASSUMED_TOP_K: usize = 100;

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
    fn iterative_scans_keep_the_090_probe_count_whatever_was_calibrated()
     {
        for n in [1usize, 3, 100, 142, 1000, 31_623] {
            for stored in [1, 8, 25, 127] {
                assert_eq!(
                    nprobe_for(stored, n, 0.0, false, true),
                    legacy_nprobe(n as u32) as usize
                );
            }
        }
        assert_eq!(nprobe_for(26, 1000, 0.0, false, true), 127);
    }

    #[test]
    fn the_pool_is_the_session_setting_then_the_index_default_and_a_pushed_key_keeps_the_090_pool()
     {
        assert_eq!(pool_for(0, 0, 200, false), 200);
        assert_eq!(pool_for(0, 0, 2000, false), 2000);
        assert_eq!(
            pool_for(0, 0, 200, true),
            1000,
            "a pushed key: the 0.9.0 pool"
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
