//! TEST-ONLY hooks: thread-locals the `pg_test`s set to steer a
//! build, and their readers, which are constant without the
//! feature.

#[cfg(feature = "pg_test")]
use std::cell::{Cell, RefCell};

#[cfg(feature = "pg_test")]
use pgrx::prelude::*;

use crate::engine::groups::MIN_LISTS;

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: never hold the table's rows (a streamed build).
    pub(crate) static TEST_NEVER_HOLD: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: hold the k-means sample as the column's own
    /// values, whatever its dimensions.
    pub(crate) static TEST_OWN_SAMPLE: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the count reads this many random blocks, no more.
    pub(crate) static TEST_COUNT_BLOCKS: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the sorts' memory in bytes, in place of the share
    /// of `cubelet.build_work_mem`: a small one forces a sort to
    /// write its runs to disk.
    pub(crate) static TEST_SORT_MEMORY: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the bytes held rows may take, in place of half the
    /// memory: past them a held build streams.
    pub(crate) static TEST_HOLD_LIMIT: Cell<Option<u64>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the system refuses the memory for held rows.
    pub(crate) static TEST_NO_HOLD_MEMORY: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the system refuses the memory for the first batch
    /// of the k-means sample.
    pub(crate) static TEST_NO_SAMPLE_MEMORY: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the system refuses the memory for k-means.
    pub(crate) static TEST_NO_KMEANS_MEMORY: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the count's first draw of random blocks, widened
    /// as any draw is.
    pub(crate) static TEST_FIRST_DRAW: Cell<Option<u32>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the most rows of a batch of the k-means sample,
    /// in place of what the memory holds: a small one trains a
    /// small table in several batches.
    pub(crate) static TEST_BATCH_ROWS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: a cancel arrives as the sample's batches past
    /// the first are read back.
    pub(crate) static TEST_CANCEL_BATCHES: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: a cancel arrives as k-means trains on the first
    /// batch of the sample.
    pub(crate) static TEST_CANCEL_TRAINING: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: a cancel arrives as the directory's lists are put
    /// in groups.
    pub(crate) static TEST_CANCEL_GROUPING: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the sample pass sees this many live rows, as if a
    /// concurrent build's table lost the others after the count.
    pub(crate) static TEST_KEEP_ROWS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the scan pass sees no row, as if a concurrent
    /// build's table lost them all after the sample.
    pub(crate) static TEST_NO_ROWS: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the fewest lists whose rows are assigned by
    /// groups, in place of [`MIN_LISTS`].
    pub(crate) static TEST_GROUPED_LISTS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the groups the directory's lists are cut into, in
    /// order and as even as they go, in place of the build's.
    pub(crate) static TEST_DIRECTORY_GROUPS: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: `(block, n)`: calibration reads `n` as that list
    /// page's entry count, as if the disk had changed it.
    pub(crate) static TEST_PAGE_ENTRIES: Cell<Option<(u32, u32)>> =
        const { Cell::new(None) };
    /// TEST-ONLY: if set, takes the backend's progress report after
    /// each change the build makes to it and at each phase's end.
    pub(crate) static TEST_PROGRESS:
        RefCell<Option<Vec<crate::pg::Progress>>> =
        const { RefCell::new(None) };
}

/// TEST-ONLY: adds the progress report to [`TEST_PROGRESS`].
pub(super) fn test_log_progress() {
    #[cfg(feature = "pg_test")]
    TEST_PROGRESS.with_borrow_mut(|log| {
        if let Some(log) = log {
            log.extend(crate::pg::Progress::now());
        }
    });
}

pub(super) fn never_hold() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NEVER_HOLD.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

pub(super) fn test_no_hold_memory() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NO_HOLD_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

pub(super) fn test_no_sample_memory() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NO_SAMPLE_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

pub(super) fn test_no_kmeans_memory() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NO_KMEANS_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

/// TEST-ONLY: [`raise_cancel`] if [`TEST_CANCEL_BATCHES`] is set.
pub(super) fn test_cancel_batches() {
    #[cfg(feature = "pg_test")]
    if TEST_CANCEL_BATCHES.with(Cell::get) {
        raise_cancel();
    }
}

/// TEST-ONLY: [`raise_cancel`] if [`TEST_CANCEL_TRAINING`] is set.
pub(super) fn test_cancel_training() {
    #[cfg(feature = "pg_test")]
    if TEST_CANCEL_TRAINING.with(Cell::get) {
        raise_cancel();
    }
}

/// TEST-ONLY: [`raise_cancel`] if [`TEST_CANCEL_GROUPING`] is set.
pub(super) fn test_cancel_grouping() {
    #[cfg(feature = "pg_test")]
    if TEST_CANCEL_GROUPING.with(Cell::get) {
        raise_cancel();
    }
}

/// TEST-ONLY: raises this backend's cancel flags: the next interrupt
/// check takes the cancel.
#[cfg(feature = "pg_test")]
fn raise_cancel() {
    // SAFETY: this backend's own flags, as a cancel's signal
    // handler sets them.
    unsafe {
        pg_sys::QueryCancelPending = 1;
        pg_sys::InterruptPending = 1;
    }
}

pub(super) fn test_count_blocks() -> Option<u32> {
    #[cfg(feature = "pg_test")]
    return TEST_COUNT_BLOCKS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

pub(super) fn test_first_draw() -> Option<u32> {
    #[cfg(feature = "pg_test")]
    return TEST_FIRST_DRAW.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

pub(super) fn test_keep_rows() -> Option<usize> {
    #[cfg(feature = "pg_test")]
    return TEST_KEEP_ROWS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

pub(super) fn test_no_rows() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_NO_ROWS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

pub(super) fn test_own_sample() -> bool {
    #[cfg(feature = "pg_test")]
    return TEST_OWN_SAMPLE.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    false
}

pub(super) fn test_batch_rows() -> Option<usize> {
    #[cfg(feature = "pg_test")]
    return TEST_BATCH_ROWS.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

/// The fewest lists whose rows, the sample's later batches' and the
/// table's, are assigned by groups, and that VACUUM groups anew.
pub(in crate::engine) fn grouped_from() -> usize {
    #[cfg(feature = "pg_test")]
    if let Some(lists) = TEST_GROUPED_LISTS.with(Cell::get) {
        return lists;
    }

    MIN_LISTS
}

/// The lists of each group of the directory, if a test cuts them.
pub(super) fn test_directory_groups(
    n_lists: usize
) -> Option<Vec<usize>> {
    #[cfg(feature = "pg_test")]
    if let Some(groups) = TEST_DIRECTORY_GROUPS.with(Cell::get) {
        let groups = groups.min(n_lists);

        return Some(
            (0..groups)
                .map(|g| {
                    (g + 1) * n_lists / groups - g * n_lists / groups
                })
                .collect(),
        );
    }
    let _ = n_lists;

    None
}

pub(super) fn test_hold_limit() -> Option<u64> {
    #[cfg(feature = "pg_test")]
    return TEST_HOLD_LIMIT.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}

pub(super) fn test_sort_memory() -> Option<u64> {
    #[cfg(feature = "pg_test")]
    return TEST_SORT_MEMORY.with(Cell::get);
    #[cfg(not(feature = "pg_test"))]
    None
}
