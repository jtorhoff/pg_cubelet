//! `ambulkdelete`'s body: drops dead TIDs from list pages.
//!
//! A stale TID is not harmless: VACUUM can truncate trailing heap
//! pages, and fetching a TID into a truncated block raises an ERROR
//! on every later scan of that list until a REINDEX. So every list
//! page is visited once per VACUUM, but only pages with a dead record
//! are rewritten (one `GenericXLog` record each), keeping writes and
//! WAL proportional to churn, not index size.
//!
//! A flat index's one list holds its TIDs too, swept like any
//! other. Only an unlogged index's reset image has no list
//! (`am::ambuildempty`): its inserts store no TIDs, so
//! [`bulk_delete`] has nothing to sweep.
//!
//! ## `CREATE INDEX CONCURRENTLY`
//!
//! `validate_index` enumerates the index's TIDs through
//! `index_bulk_delete` (a callback that reports none dead) and
//! re-inserts the heap rows it doesn't find: those written during
//! the build, assigned to the built centroids as any later insert.
//! Every index `ambuild` writes, flat ones included, lists every row
//! it saw, so nothing is re-inserted twice.

#![forbid(unsafe_code)]

// `pg_test`-only: its callers are feature-gated tests, and
// `any(test, ...)` would warn it dead under `clippy --all-targets`.
#[cfg(feature = "pg_test")]
use std::collections::HashSet;

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock},
    metapage::{self, INVALID_BLOCK, MetaPage},
    pages::{self, ListBody, ListPage},
};

/// [`bulk_delete`]'s result, folded into `IndexBulkDeleteResult` by
/// `am::ambulkdelete`.
pub(crate) struct SweepStats {
    /// Records that survived the sweep, across every list.
    pub(crate) live: u64,
    /// Records the callback reported dead (and this sweep dropped).
    pub(crate) dead: u64,
}

/// `ambulkdelete`'s body. `is_dead` mirrors `IndexBulkDeleteCallback`
/// as a closure, so tests can pass a plain predicate over TIDs.
pub(crate) fn bulk_delete(
    index: Index,
    meta: &MetaPage,
    mut is_dead: impl FnMut(pg_sys::ItemPointerData) -> bool,
) -> SweepStats {
    if meta.n_lists == 0 {
        // A listless reset image: nothing can go stale.
        return SweepStats {
            live: meta.total_vectors as u64,
            dead: 0,
        };
    }

    let code_bytes = meta.code_bytes();
    let has_filter = meta.has_filter();
    let list_heads = read_list_heads(index, meta);

    let mut live = 0u64;
    let mut dead = 0u64;
    let max_hops = metapage::max_chain_hops(index);
    for head in list_heads {
        let mut block = head;
        let mut hops = 0u64;
        while block != INVALID_BLOCK {
            check_for_interrupts();
            // Between pages, with no buffer held: honour
            // vacuum_cost_delay like core's index AMs.
            crate::pg::vacuum_delay();
            hops += 1;
            if hops > max_hops {
                crate::engine::buffer::corrupt!(
                    index,
                    "pg_cubelet: list page chain exceeds the \
                     relation's own block count — cyclic or corrupt \
                     chain"
                );
            }
            block = sweep_page(
                index,
                block,
                code_bytes,
                has_filter,
                &mut is_dead,
                &mut live,
                &mut dead,
            );
        }
    }

    SweepStats { live, dead }
}

/// Reads only each directory entry's `list_head`, skipping the
/// `n_lists * dim` centroid floats [`bulk_delete`] and mode L never
/// use.
pub(crate) fn read_list_heads(
    index: Index,
    meta: &MetaPage,
) -> Vec<pg_sys::BlockNumber> {
    let dim = meta.dim as usize;
    let mut out = Vec::with_capacity(meta.n_lists as usize);
    let max_hops = metapage::max_chain_hops(index);
    let mut hops = 0u64;
    let mut block = meta.centroid_dir_start;
    while block != INVALID_BLOCK {
        check_for_interrupts();
        hops += 1;
        if hops > max_hops {
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: centroid directory chain exceeds the \
                 relation's own block count — cyclic or corrupt \
                 chain"
            );
        }
        let page = index.read(block, Lock::Share);
        let dir_page =
            match pages::DirPage::parse(page.contents(), dim) {
                Ok(dir_page) => dir_page,
                Err(problem) => {
                    drop(page);
                    crate::engine::buffer::corrupt!(
                        index,
                        "pg_cubelet: corrupt directory page at \
                         block {block} — {problem}"
                    )
                }
            };
        // Same total-count bound as `scan::cached_directory`.
        if out.len() + dir_page.n_entries > meta.n_lists as usize {
            drop(page);
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt centroid directory — more \
                 entries across its pages than the metapage's \
                 n_lists ({})",
                meta.n_lists
            );
        }
        out.extend(
            (0..dir_page.n_entries).map(|i| dir_page.list_head(i)),
        );
        block = dir_page.next_block;
    }

    out
}

/// Sweeps one list page: rewrites it in place (same `next_block`,
/// fewer records) only if a record died, and returns `next_block`.
/// Filter values/null flags are compacted with the codes, or filtered
/// scans would misfilter the survivors.
fn sweep_page(
    index: Index,
    block: pg_sys::BlockNumber,
    code_bytes: usize,
    has_filter: bool,
    is_dead: &mut impl FnMut(pg_sys::ItemPointerData) -> bool,
    live: &mut u64,
    dead: &mut u64,
) -> pg_sys::BlockNumber {
    // Exclusive from the start: this may rewrite the page. The buffer
    // lock serializes it with `aminsert` (VACUUM doesn't block
    // inserts); chains are append-only, so a record appended behind
    // the sweep is live and left for the next VACUUM.
    let mut page = index.read(block, Lock::Exclusive);
    let list_page = match ListPage::parse(
        page.contents(),
        code_bytes,
        has_filter,
    ) {
        Ok(list_page) => list_page,
        Err(problem) => {
            drop(page);
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 {problem}"
            )
        }
    };
    let next_block = list_page.next_block;
    let n_in_page = list_page.n;

    let keep: Vec<usize> = (0..n_in_page)
        .filter(|&i| {
            !is_dead(crate::engine::scan::tid_of(list_page.tid(i)))
        })
        .collect();
    let dropped = n_in_page - keep.len();
    if dropped == 0 {
        *live += n_in_page as u64;

        return next_block;
    }

    let mut compacted =
        ListBody::with_capacity(has_filter, code_bytes, keep.len());
    for &i in &keep {
        compacted.push(&list_page.record(i));
    }
    let body = compacted.finish(next_block);
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(&body)
    });

    *live += keep.len() as u64;
    *dead += dropped as u64;

    next_block
}

/// Builds an `is_dead` predicate from a TID set for tests.
#[cfg(feature = "pg_test")]
pub(crate) fn dead_set_predicate(
    dead_tids: HashSet<(pg_sys::BlockNumber, pg_sys::OffsetNumber)>
) -> impl FnMut(pg_sys::ItemPointerData) -> bool {
    move |tid| {
        dead_tids.contains(&pgrx::itemptr::item_pointer_get_both(tid))
    }
}

/// One list page as [`debug_list_pages`] reports it: `(list_idx,
/// blkno, next_blkno, n_records, tids)`. `next_blkno` is `-1` for a
/// chain tail; `tids` are rendered like `ctid::text`,
/// `"(block,offset)"`.
pub(crate) type DebugListPage = (i32, i64, i64, i32, Vec<String>);

/// Walks every list chain read-only and reports each page, for
/// `cubelet._debug_list_pages`'s chain-integrity checks. A listless
/// reset image (`am::ambuildempty`) reports no rows.
pub(crate) fn debug_list_pages(
    index: Index,
    meta: &MetaPage,
) -> Vec<DebugListPage> {
    let mut out = Vec::new();
    if meta.n_lists == 0 {
        return out;
    }
    let code_bytes = meta.code_bytes();
    let max_hops = metapage::max_chain_hops(index);
    for (list_idx, head) in
        read_list_heads(index, meta).into_iter().enumerate()
    {
        let mut block = head;
        let mut hops: u64 = 0;
        while block != INVALID_BLOCK {
            // A corrupt chain must ERROR here, not loop: bounded by
            // the relation's block count.
            check_for_interrupts();
            hops += 1;
            if hops > max_hops {
                crate::engine::buffer::corrupt!(
                    index,
                    "pg_cubelet: list {list_idx} chain exceeds the \
                     relation's own block count — cyclic or corrupt \
                     chain"
                );
            }
            let page = index.read(block, Lock::Share);
            let list_page = match ListPage::parse(
                page.contents(),
                code_bytes,
                meta.has_filter(),
            ) {
                Ok(list_page) => list_page,
                Err(problem) => {
                    drop(page);
                    crate::engine::buffer::corrupt!(
                        index,
                        "pg_cubelet: corrupt list page at block \
                         {block} — {problem}"
                    )
                }
            };
            let (next_block, n_in_page) =
                (list_page.next_block, list_page.n);
            let tids: Vec<String> = (0..n_in_page)
                .map(|i| {
                    let (tid_block, tid_offset) = list_page.tid(i);
                    format!("({tid_block},{tid_offset})")
                })
                .collect();
            out.push((
                list_idx as i32,
                block as i64,
                if next_block == INVALID_BLOCK {
                    -1
                } else {
                    next_block as i64
                },
                n_in_page as i32,
                tids,
            ));
            block = next_block;
        }
    }

    out
}

/// Test-only: overwrites `block`'s `next_block`, the first `u32` of
/// both directory and list pages, to build a cyclic chain for the
/// walkers' hop-count guards.
#[cfg(feature = "pg_test")]
pub(crate) fn test_set_next_block(
    index: Index,
    block: pg_sys::BlockNumber,
    next_block: pg_sys::BlockNumber,
) {
    let mut page = index.read(block, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        image.contents_mut()[..4]
            .copy_from_slice(&next_block.to_le_bytes())
    });
    drop(page);
    index.invalidate_relcache();
}

/// Test-only: rewrites the filter value of the record whose TID is
/// `tid` (clearing its NULL flag), returning whether it was found.
/// Simulates a text-hash collision, which only the executor's recheck
/// can catch.
#[cfg(feature = "pg_test")]
pub(crate) fn test_overwrite_filter_value(
    index: Index,
    meta: &MetaPage,
    tid: pg_sys::ItemPointerData,
    value: i64,
) -> bool {
    test_edit_record(index, meta, tid, |contents, layout, i| {
        let at = layout.fvals_off + i * pages::FILTER_VALUE_SIZE;
        contents[at..at + 8].copy_from_slice(&value.to_le_bytes());
        contents[layout.fnulls_off + i] = 0;
    })
}

/// Test-only: points the record whose TID is `tid` at `to`, returning
/// whether it was found: an index entry for a row it wasn't built
/// from.
#[cfg(feature = "pg_test")]
pub(crate) fn test_overwrite_tid(
    index: Index,
    meta: &MetaPage,
    tid: pg_sys::ItemPointerData,
    to: pg_sys::ItemPointerData,
) -> bool {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(to);

    test_edit_record(index, meta, tid, |contents, layout, i| {
        let at = layout.tids_off + i * pages::TID_SIZE;
        contents[at..at + 4].copy_from_slice(&block.to_le_bytes());
        contents[at + 4..at + 6]
            .copy_from_slice(&offset.to_le_bytes());
    })
}

/// Finds the list record whose heap TID is `tid` and applies `edit`
/// to its page's contents (WAL-logged), returning whether it was
/// found.
#[cfg(feature = "pg_test")]
fn test_edit_record(
    index: Index,
    meta: &MetaPage,
    tid: pg_sys::ItemPointerData,
    edit: impl FnOnce(&mut [u8], &pages::ListLayout, usize),
) -> bool {
    let (want_block, want_offset) =
        pgrx::itemptr::item_pointer_get_both(tid);
    let code_bytes = meta.code_bytes();
    for head in read_list_heads(index, meta) {
        let mut block = head;
        while block != INVALID_BLOCK {
            let mut page = index.read(block, Lock::Exclusive);
            let buf = page.contents();
            let next_block = pages::read_u32(buf, 0);
            let n_in_page = pages::read_u32(buf, 4) as usize;
            let layout = pages::list_layout(
                n_in_page,
                code_bytes,
                meta.has_filter(),
            );
            let found = (0..n_in_page).find(|&i| {
                let at = layout.tids_off + i * pages::TID_SIZE;
                pages::read_u32(buf, at) == want_block
                    && pages::read_u16(buf, at + 4) == want_offset
            });
            if let Some(i) = found {
                buffer::write(
                    index,
                    [(&mut page, Image::Delta)],
                    |[image]| edit(image.contents_mut(), &layout, i),
                );

                return true;
            }
            block = next_block;
        }
    }

    false
}
