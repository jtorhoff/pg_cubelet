//! Choosing between mode L (filter first, exact) and mode H (the IVF
//! probe with an in-loop filter) for a filtered scan.

use crate::engine::{
    buffer::Index,
    metapage::{self, INVALID_BLOCK, MetaPage},
    stats,
};

use super::filter::Predicate;
use crate::gucs::{FORCE_SCAN_MODE, MODE_L_THRESHOLD};

pub(super) enum ScanMode {
    L,
    H,
}

/// `cubelet.force_scan_mode`, parsed; `Err` on an invalid value.
fn parse_forced_scan_mode() -> Result<Option<ScanMode>, String> {
    let value = FORCE_SCAN_MODE.get();
    let Some(value) = value.as_deref() else {
        return Ok(None);
    };
    match value.to_str() {
        Ok("auto") | Ok("") => Ok(None),
        Ok("l") | Ok("L") => Ok(Some(ScanMode::L)),
        Ok("h") | Ok("H") => Ok(Some(ScanMode::H)),
        _ => Err(format!(
            "pg_cubelet: invalid cubelet.force_scan_mode value \
             {value:?} — valid values are 'auto', 'l', and 'h'"
        )),
    }
}

/// Registered as a plain string GUC (pgrx exposes no check-hook
/// surface), so an invalid value errors here at scan time rather than
/// at `SET` time — with the valid values named.
fn forced_scan_mode() -> Option<ScanMode> {
    parse_forced_scan_mode().unwrap_or_else(|msg| {
        crate::errors::invalid(msg)
            .hint("SET cubelet.force_scan_mode = 'auto', 'l' or 'h'")
            .raise()
    })
}

/// The mode decision (`scan` module docs): forced mode if set, else
/// the stats sketch's estimated qualifying fraction vs
/// `cubelet.mode_l_threshold`. Always logs the decision at DEBUG1 so
/// a plan run under `client_min_messages = debug1` shows which mode
/// served it.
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
/// `point` (`None`: a wider interval).
///
/// # Safety
/// `index` is an open, filtered, clustered index of `meta`.
fn estimate_fraction(
    index: Index,
    meta: &MetaPage,
    point: Option<i64>,
) -> f64 {
    if meta.stats_start == INVALID_BLOCK {
        // No stats page (shouldn't happen for a filtered clustered
        // index — ambuild always writes one) — assume
        // unselective, the mode that degrades gracefully.
        1.0
    } else if let Some(value) = point {
        // The CURRENT on-disk insert counter, not the cached
        // copy — a long-lived backend's cache never learns
        // about other backends' (or its own) inserts, and the
        // staleness correction must be monotone in the true
        // insert count to keep its toward-mode-L
        // guarantee (`stats.rs`'s insert-staleness bound). One extra
        // buffered block-0 read per FILTERED scan only, alongside the
        // stats-page read this branch already pays.
        let inserted = metapage::read_inserted_count_fresh(index);
        stats::read(index, meta.stats_start)
            .estimate_fraction(value, inserted)
    } else {
        // The sketch only knows equality: a wider interval is assumed
        // unselective, like a missing stats page.
        1.0
    }
}

/// What a filtered scan of key `value` will run, for
/// `amcostestimate`: `(mode L, estimated fraction)`. An invalid
/// `cubelet.force_scan_mode` counts as unset; the scan reports it.
///
/// # Safety
/// As [`estimate_fraction`].
pub(crate) fn planned_filtered_mode(
    index: Index,
    meta: &MetaPage,
    value: i64,
) -> (bool, f64) {
    let est = estimate_fraction(index, meta, Some(value));
    let mode = match parse_forced_scan_mode() {
        Ok(Some(forced)) => forced,
        _ if est <= MODE_L_THRESHOLD.get() => ScanMode::L,
        _ => ScanMode::H,
    };
    (matches!(mode, ScanMode::L), est)
}
