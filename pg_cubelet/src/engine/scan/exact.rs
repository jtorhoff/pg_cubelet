//! The exact scan of every list's matching rows: mode L, and every
//! scan of a flat index.

use pgrx::prelude::*;

use crate::engine::{
    buffer::Index,
    cache::Directory,
    chain::Walker,
    heap::{Heap, tid_of},
    metapage::{INVALID_BLOCK, MetaPage},
    pages::Geometry,
};

use super::directory::cached_directory;
use super::filter::Predicate;
use super::ivf::rescore_and_sort;
use super::last_scan::record_lists_probed;

/// Mode L (`scan` module docs): collect every TID whose stored filter
/// value matches `pred` (`None`: every TID) from all list pages, then
/// rescore them all exactly (recall 1.0; text-hash collisions fall to
/// the executor recheck). No pool cap: the estimate routed only small
/// match sets here, or the index is flat, and a cap would forfeit
/// exactness.
pub(super) fn mode_l_scan(
    index: Index,
    heap: Heap,
    meta: &MetaPage,
    query: &[f32],
    pred: Option<&Predicate>,
) -> Vec<(pg_sys::ItemPointerData, f32)> {
    let walker = Walker::new(index);
    let directory = cached_directory(index, meta);
    record_lists_probed(
        (0..directory.n_entries())
            .filter(|&i| directory.list_head(i) != INVALID_BLOCK)
            .count(),
    );
    let geometry = walker.geometry(meta);
    let matches = matching_tids(&walker, &geometry, pred, &directory);

    rescore_and_sort(heap, meta, query, matches.into_iter())
}

/// The TIDs of `directory`'s lists whose stored filter value `pred`
/// matches, or all of them, in chain order: mode L's candidate set.
fn matching_tids(
    walker: &Walker,
    geometry: &Geometry,
    pred: Option<&Predicate>,
    directory: &Directory,
) -> Vec<pg_sys::ItemPointerData> {
    let mut matches = Vec::new();
    for entry in 0..directory.n_entries() {
        walker.chain_pages(
            directory.chain(entry),
            geometry,
            |_, list_page| {
                for i in 0..list_page.n {
                    if pred.is_none_or(|pred| {
                        !list_page.fnull(i)
                            && pred.matches(list_page.fval(i))
                    }) {
                        matches.push(tid_of(list_page.tid(i)));
                    }
                }
            },
        );
    }

    matches
}
