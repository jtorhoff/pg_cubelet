//! The exact paths: a flat index's heap scan and the mode-L scan of
//! every list's matching rows.

use pgrx::prelude::*;

use crate::engine::{
    blockscan::nan_last,
    buffer::Index,
    cache::Directory,
    chain::Walker,
    heap::{Heap, tid_of},
    metapage::{INVALID_BLOCK, MetaPage},
    metric::key_to_distance,
    pages::Geometry,
};

use super::directory::{cached_directory, check_sweeps};
use super::filter::{FilterState, Predicate};
use super::ivf::rescore_and_sort;
use super::last_scan::record_lists_probed;

/// Small-N exact bootstrap: a table scan scoring every live, non-NULL
/// vector exactly (recall 1.0 below `small_n_threshold`). A filter
/// key is tested against the heap's filter column (a flat index
/// stores none): NULL never matches, text compares by hash with the
/// executor recheck dropping collisions.
pub(super) fn exact_scan_all(
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    filter: &FilterState,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    if matches!(filter, FilterState::MatchNothing) {
        return Vec::new();
    }
    // The filter column is read only for a key to test.
    let mut scan = heap.seq_scan(
        meta.heap_attnum,
        matches!(filter, FilterState::Match(_))
            .then_some((meta.filter_heap_attnum, meta.filter_kind)),
    );
    // One scratch for the whole scan: a row allocates nothing
    // (`heap::IndexRow::exact_key`).
    let mut scratch = vec![0f32; meta.dim as usize];
    let mut out = Vec::new();
    while let Some(row) = scan.next() {
        if let FilterState::Match(pred) = filter
            && !row.filter_value().is_some_and(|v| pred.matches(v))
        {
            continue;
        }
        if let Some(key) =
            row.exact_key(meta.metric, query, &mut scratch)
        {
            out.push((row.tid(), key_to_distance(meta.metric, key)));
        }
    }

    // `nan_last`: a NaN distance (e.g. `Inf - Inf` from an
    // engineered query) sorts last instead of aborting the scan.
    out.sort_by(|a, b| nan_last(a.1, b.1));

    out
}

/// Mode L (`scan` module docs): collect every TID whose stored filter
/// value matches from all list pages, then rescore them all exactly
/// (recall 1.0; text-hash collisions fall to the executor recheck).
/// No pool cap: the estimate routed only small match sets here, and a
/// cap would forfeit exactness. A row a split (`engine::split`) is
/// moving can be in two lists: it is rescored once.
pub(super) fn mode_l_scan(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    pred: &Predicate,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let walker = Walker::new(index);
    let directory = cached_directory(index, meta);
    record_lists_probed(
        (0..directory.n_entries())
            .filter(|&i| directory.list_head(i) != INVALID_BLOCK)
            .count(),
    );
    let geometry = walker.geometry(meta);
    let mut matches =
        matching_tids(&walker, &geometry, pred, &directory);
    // On a standby: is every record still there?
    check_sweeps(index, &directory);
    matches.sort_unstable();
    matches.dedup();

    rescore_and_sort(
        heap,
        meta,
        query,
        matches.into_iter().map(tid_of),
    )
}

/// The TIDs of `directory`'s lists whose stored filter value `pred`
/// matches, in chain order: mode L's candidate set.
fn matching_tids(
    walker: &Walker,
    geometry: &Geometry,
    pred: &Predicate,
    directory: &Directory,
) -> Vec<(u32, u16)> {
    let mut matches = Vec::new();
    for entry in 0..directory.n_entries() {
        if directory.list_head(entry) == INVALID_BLOCK {
            continue;
        }
        walker.chain_pages(
            directory.chain(entry),
            geometry,
            |_, list_page| {
                for i in 0..list_page.n {
                    if !list_page.fnull(i)
                        && pred.matches(list_page.fval(i))
                    {
                        matches.push(list_page.tid(i));
                    }
                }
            },
        );
    }

    matches
}
