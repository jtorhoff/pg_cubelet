//! Choosing between mode L (filter first, exact) and mode H (the IVF
//! probe with an in-loop filter) for a filtered scan.

#![forbid(unsafe_code)]

use crate::engine::{
    buffer::Index,
    metapage::{self, INVALID_BLOCK, MetaPage},
    stats,
};

use super::filter::Predicate;
use crate::gucs::{FORCE_SCAN_MODE, ForceScanMode, MODE_L_THRESHOLD};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanMode {
    L,
    H,
}

/// `cubelet.force_scan_mode`, unless `auto`.
fn forced_scan_mode() -> Option<ScanMode> {
    match FORCE_SCAN_MODE.get() {
        ForceScanMode::Auto => None,
        ForceScanMode::L => Some(ScanMode::L),
        ForceScanMode::H => Some(ScanMode::H),
    }
}

/// The mode decision (`scan` module docs): the forced mode if set,
/// else the estimated fraction against `cubelet.mode_l_threshold`.
/// Logged at DEBUG1.
pub(super) fn choose_filtered_mode(
    index: Index,
    meta: &MetaPage,
    pred: &Predicate,
) -> ScanMode {
    if let Some(forced) = forced_scan_mode() {
        let name = match forced {
            ScanMode::L => "L",
            ScanMode::H => "H",
        };
        pgrx::debug1!(
            "pg_cubelet: filtered scan mode={name} (forced by \
             cubelet.force_scan_mode)"
        );

        return forced;
    }
    let est = estimate_fraction(index, meta, pred.point());
    let threshold = MODE_L_THRESHOLD.get();
    let mode = if est <= threshold {
        ScanMode::L
    } else {
        ScanMode::H
    };
    pgrx::debug1!(
        "pg_cubelet: filtered scan mode={} \
         estimated_fraction={est:.6} mode_l_threshold={threshold}",
        match mode {
            ScanMode::L => "L",
            ScanMode::H => "H",
        }
    );

    mode
}

/// Estimated qualifying fraction of a filtered scan whose key is
/// `point` (`None`: a wider interval), on a filtered, clustered
/// index.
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
        // The sketch only knows equality: a wider interval is assumed
        // unselective, like a missing stats page.
        1.0
    }
}

/// What a filtered scan of a key will run, as `amcostestimate` prices
/// it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PlannedFilter {
    pub(crate) mode: ScanMode,
    /// The estimated fraction of rows the key matches.
    pub(crate) fraction: f64,
}

/// The [`PlannedFilter`] of a filtered scan of key `value`.
pub(crate) fn planned_filtered_mode(
    index: Index,
    meta: &MetaPage,
    value: i64,
) -> PlannedFilter {
    let fraction = estimate_fraction(index, meta, Some(value));
    let mode = forced_scan_mode().unwrap_or(
        if fraction <= MODE_L_THRESHOLD.get() {
            ScanMode::L
        } else {
            ScanMode::H
        },
    );

    PlannedFilter { mode, fraction }
}
