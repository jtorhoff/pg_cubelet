//! What the session's scans did, for `cubelet.last_scan_mode()` and
//! `cubelet.last_scan_stats()`, so tests and benchmarks can assert on
//! it without parsing DEBUG logs. Session-wide, not per scan: the
//! scan that started last zeroes the counters, and later batches of
//! any scan in the statement add to them.

use std::cell::Cell;

use crate::engine::blockscan::ScanCounters;

/// The path a scan ran.
#[derive(Clone, Copy)]
pub(super) enum ScanPath {
    /// A flat index's exact heap scan.
    Flat,
    /// The IVF probe.
    H,
    /// The filter-first exact scan.
    L,
}

/// The session's scan counters (module docs).
#[derive(Clone, Copy)]
pub(crate) struct ScanStats {
    /// Batches computed.
    pub(crate) batches: u32,
    /// Rows rescored with exact distances.
    pub(crate) rescored: u64,
    /// Whether `cubelet.max_scan_tuples` ended the scan with the
    /// executor still asking.
    pub(crate) capped: bool,
    /// Batches that went deeper into lists already probed.
    pub(crate) deepened: u32,
    pub(crate) lists_probed: u32,
    /// Records scored, records that entered the candidate buffer and
    /// blocks that gave it none (`blockscan::ScanCounters`), summed
    /// over the probe steps.
    pub(crate) scanned: u64,
    pub(crate) admitted: u64,
    pub(crate) blocks_skipped: u64,
}

impl ScanStats {
    const ZERO: ScanStats = ScanStats {
        batches: 0,
        rescored: 0,
        capped: false,
        deepened: 0,
        lists_probed: 0,
        scanned: 0,
        admitted: 0,
        blocks_skipped: 0,
    };
}

thread_local! {
    /// The most recent scan's path, `None` before the first; never
    /// reset between scans.
    static PATH: Cell<Option<ScanPath>> = const { Cell::new(None) };
    /// Its counters, reset when a scan computes its first batch.
    static STATS: Cell<ScanStats> =
        const { Cell::new(ScanStats::ZERO) };
}

fn update(f: impl FnOnce(&mut ScanStats)) {
    STATS.with(|cell| {
        let mut stats = cell.get();
        f(&mut stats);
        cell.set(stats);
    });
}

pub(super) fn record_scan_mode(path: ScanPath) {
    PATH.with(|cell| cell.set(Some(path)));
}

pub(crate) fn last_scan_mode_name() -> &'static str {
    match PATH.with(Cell::get) {
        None => "none",
        Some(ScanPath::Flat) => "flat",
        Some(ScanPath::H) => "h",
        Some(ScanPath::L) => "l",
    }
}

pub(super) fn reset_scan_stats() {
    STATS.with(|cell| cell.set(ScanStats::ZERO));
}

pub(super) fn record_scan_counters(c: &ScanCounters) {
    update(|s| {
        s.scanned = s.scanned.wrapping_add(c.scanned);
        s.admitted = s.admitted.wrapping_add(c.admitted);
        s.blocks_skipped =
            s.blocks_skipped.wrapping_add(c.blocks_skipped);
    });
}

/// One more batch; `rescored` rows join the running total.
pub(super) fn record_scan_batch(rescored: u64) {
    update(|s| {
        s.batches = s.batches.wrapping_add(1);
        s.rescored = s.rescored.wrapping_add(rescored);
    });
}

pub(super) fn record_scan_deepened() {
    update(|s| s.deepened = s.deepened.wrapping_add(1));
}

pub(super) fn record_lists_probed(n: usize) {
    update(|s| {
        s.lists_probed = s.lists_probed.wrapping_add(n as u32)
    });
}

/// The scan stopped at `cubelet.max_scan_tuples` with the executor
/// still asking.
pub(super) fn record_scan_capped() {
    update(|s| s.capped = true);
}

pub(crate) fn last_scan_stats() -> ScanStats {
    STATS.with(Cell::get)
}
