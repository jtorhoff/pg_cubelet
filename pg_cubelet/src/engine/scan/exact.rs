//! The exact paths: a flat index's heap scan and the mode-L scan of
//! every list's matching rows.

use pgrx::prelude::*;

use crate::engine::{
    blockscan::nan_last,
    buffer::{Index, Lock},
    heap::Heap,
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::key_to_distance,
    pages::ListPage,
};

use super::filter::{FilterState, Predicate};
use super::ivf::{rescore_and_sort, tid_of};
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
/// cap would forfeit exactness.
pub(super) fn mode_l_scan(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    pred: &Predicate,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let idx = index;
    let heads = crate::engine::vacuum::read_list_heads(idx, meta);
    record_lists_probed(
        heads.iter().filter(|&&h| h != INVALID_BLOCK).count(),
    );
    let matches = matching_tids(idx, meta, pred, &heads);

    rescore_and_sort(heap, meta, query, matches.into_iter())
}

/// The TIDs of `heads`' lists whose stored filter value `pred`
/// matches, in chain order: mode L's candidate set.
fn matching_tids(
    index: Index,
    meta: &MetaPage,
    pred: &Predicate,
    heads: &[pg_sys::BlockNumber],
) -> Vec<pg_sys::ItemPointerData> {
    let max_hops = metapage::max_chain_hops(index);
    let mut matches = Vec::new();
    for &head in heads {
        let mut block = head;
        let mut hops = 0u64;
        while block != INVALID_BLOCK {
            // See `scan_list`'s identical guard for the rationale.
            check_for_interrupts();
            hops += 1;
            if hops > max_hops {
                crate::errors::corrupt!(
                    index,
                    "pg_cubelet: list page chain exceeds the \
                     relation's own block count — cyclic or corrupt \
                     chain"
                );
            }
            let page = index.read(block, Lock::Share);
            let list_page = match ListPage::parse(
                page.contents(),
                meta.code_bytes(),
                meta.has_filter(),
            ) {
                Ok(list_page) => list_page,
                Err(problem) => {
                    drop(page);
                    crate::errors::corrupt!(
                        index,
                        "pg_cubelet: corrupt list page at block \
                         {block} — {problem}"
                    )
                }
            };
            for i in 0..list_page.n {
                if !list_page.fnull(i)
                    && pred.matches(list_page.fval(i))
                {
                    matches.push(tid_of(list_page.tid(i)));
                }
            }
            block = list_page.next_block;
        }
    }

    matches
}
