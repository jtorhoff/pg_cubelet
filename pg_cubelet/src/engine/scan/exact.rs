//! The exact paths: a flat index's heap scan and the mode-L scan of
//! every list's matching rows.

use pgrx::prelude::*;

use crate::engine::{
    buffer::{Index, Lock},
    heap::Heap,
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::exact_distance,
    pages::ListPage,
};

use super::filter::{FilterState, Predicate};
use super::ivf::{rescore_and_sort, tid_of};
use super::last_scan::record_lists_probed;

/// Small-N exact bootstrap: a plain forward table scan, computing the
/// true distance for every live, non-NULL-vector tuple and sorting —
/// recall 1.0 by construction, the correctness floor below
/// `small_n_threshold`. A filter scankey is applied right here
/// against the LIVE heap value of the filter column (a flat index
/// stores no per-record data at all): NULL filter values never match;
/// text values compare by hash, with the executor recheck discarding
/// any collision (`scan` module docs).
pub(super) fn exact_scan_all(
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    filter: &FilterState,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    if matches!(filter, FilterState::MatchNothing) {
        return Vec::new();
    }
    let mut scan = heap.seq_scan();
    let mut out = Vec::new();
    while let Some(row) = scan.next() {
        if let FilterState::Match(pred) = filter {
            let value = row.filter_value(
                meta.filter_heap_attnum,
                meta.filter_kind,
            );
            if !value.is_some_and(|value| pred.matches(value)) {
                continue;
            }
        }
        if let Some(vector) = row.vector(meta.heap_attnum) {
            out.push((
                row.tid(),
                exact_distance(meta.metric, query, &vector),
            ));
        }
    }

    // `total_cmp`, not `partial_cmp().expect(...)`: a NaN distance —
    // reachable from an engineered query vector containing
    // `Inf`/`-Inf` (finite `f32` inputs can still combine into a NaN
    // distance, e.g. `Inf - Inf` inside a squared-L2 sum) — must
    // never abort the whole scan. `total_cmp` gives every `f32` a
    // real total order (NaN sorts as the single largest value, per
    // IEEE 754's totalOrder predicate), so a NaN-scored row simply
    // sorts last — never higher-ranked than a genuinely-scored one,
    // and trivially dropped by any `LIMIT`/rescore-pool cut same as
    // an ordinary low-ranked candidate.
    out.sort_by(|a, b| a.1.total_cmp(&b.1));
    out
}

/// Mode L (`scan` module docs): walk EVERY list page collecting the
/// TIDs whose stored filter value matches, then exact-rescore all of
/// them from the heap — recall 1.0 by construction (the candidate set
/// IS the qualifying set; text-hash collisions are removed by the
/// executor recheck). No code scoring, no rotation, no rescore-pool
/// cap: the match set is small by the very selectivity estimate that
/// routed the scan here, and capping it would forfeit the mode's
/// exactness guarantee.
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
            pgrx::check_for_interrupts();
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
