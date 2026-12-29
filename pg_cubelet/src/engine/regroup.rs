//! Groups made anew by `amvacuumcleanup`, after its splits. A split
//! (`engine::split`) keeps both halves in their list's group, so an
//! index outgrows the groups its build made: one built with few
//! lists has a single group however many it gets, and the lists of
//! new topics crowd into the few groups nearest them. A query's
//! nearest groups then hold more lists to compare it with. Once
//! they are crowded enough (`groups::outgrown`) the centroids are
//! clustered in groups again, as a build does.
//!
//! ## How
//! 1. Cluster the directory's centroids. Groups hardly better than
//!    the old ones are dropped (`groups::worthwhile`), and none are
//!    tried again until a split changes the centroids.
//! 2. Take a chain id for each group and one for the center pages,
//!    then write their pages: the entries as they are, each group's
//!    together, on pages nothing names.
//! 3. Publish, in one record of the metapage alone: it names the new
//!    center pages, moves its generation and stamps the retirement
//!    of the old directory's pages.
//!
//! No list page is read or written, so inserts go on meanwhile, and
//! one that chose its list in the old directory appends to the same
//! chain. Only VACUUM changes the directory, and two of one table
//! exclude each other. A reader that meets a page of the old
//! directory reused finds the generation moved and reads the new one
//! (`scan::cached_directory`); the pages wait for the stamp as a
//! split list's do (`engine::split`, "Page reuse").
//!
//! Before 3 nothing names the new pages. The metapage's split flag
//! is set while they are written: a crash or a cancel leaves them to
//! the next VACUUM, as an interrupted split's.

#![forbid(unsafe_code)]

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, PageBuf},
    build,
    chain::Walker,
    groups::{self, clusters, default_groups},
    metapage::{self, INVALID_BLOCK},
    pages::{self, Packed},
    scan::cached_directory,
    split::{edit_meta, edit_meta_result, set_running},
};

/// Groups the lists of `index` anew if they have outgrown their
/// groups (module docs), and returns how many groups there are now.
/// `None` where they keep the old. The caller clears the split flag,
/// and stamps the pages an error left.
pub(super) fn regroup(index: Index) -> Option<u32> {
    let meta = metapage::read(index);
    let directory = cached_directory(index, &meta);
    let old_sizes = directory.group_sizes();
    if metapage::read_split_state(index).keeps_groups
        || !groups::outgrown(&old_sizes, build::grouped_from())
    {
        return None;
    }

    // 1.
    #[cfg(feature = "pg_test")]
    TEST_TRIES.set(TEST_TRIES.get() + 1);
    let n_lists = directory.n_entries();
    let centroids: Vec<&[f32]> =
        (0..n_lists).map(|list| directory.centroid(list)).collect();
    let (centers, members) = clusters(
        &centroids,
        default_groups(n_lists),
        meta.metric,
        meta.seed,
        0,
        check_for_interrupts,
    );
    let new_sizes: Vec<usize> =
        members.iter().map(Vec::len).collect();
    if !groups::worthwhile(&new_sizes, &old_sizes) {
        edit_meta(index, |fields| fields.keep_groups());

        return None;
    }

    // 2.
    set_running(index, true);
    let n_groups = members.len() as u32;
    let first = edit_meta_result(index, |fields| {
        fields.reserve_chain_ids(n_groups + 1)
    });
    let dim = meta.dim as usize;
    // Their bytes, not made anew (`pages::Packed`).
    let mut list_entries = Vec::with_capacity(n_lists);
    Walker::new(index)
        .dir_pages(&meta, |_, _, page| {
            list_entries.extend(
                (0..page.n_entries).map(|i| page.entry(i).to_vec()),
            );
        })
        .unwrap_or_else(|misread| misread.raise(index, &meta));
    let center_entries: Vec<Vec<u8>> = centers
        .iter()
        .zip(&members)
        .zip(first..)
        .map(|((center, lists), id)| {
            let entries =
                lists.iter().map(|&list| list_entries[list].clone());
            let head = write_chain(index, dim, id, entries);
            #[cfg(feature = "pg_test")]
            test_after_group();
            // No lock is held through a cost delay.
            crate::pg::vacuum_delay();

            pages::dir_entry(&Packed::of(center), head, id)
        })
        .collect();
    let centers_chain = first + n_groups;
    let centers_start = write_chain(
        index,
        dim,
        centers_chain,
        center_entries.into_iter(),
    );

    // 3.
    edit_meta_result(index, |fields| {
        fields.publish_groups(
            n_lists,
            n_groups,
            (centers_start, centers_chain),
            crate::pg::next_full_xid(),
        )
    });

    Some(n_groups)
}

/// Writes `entries`, at least one, on the pages of a new directory
/// chain `id` and returns its first block. Each page is written once:
/// its lock is held while the next one, whose block it names, is
/// taken. Nothing names either page yet.
fn write_chain(
    index: Index,
    dim: usize,
    id: u32,
    entries: impl Iterator<Item = Vec<u8>>,
) -> pg_sys::BlockNumber {
    let per_page = pages::dir_entries_per_page(dim);
    let mut entries = entries.peekable();
    let mut page = index.allocate();
    let head = page.block();

    loop {
        let on_page: Vec<Vec<u8>> =
            entries.by_ref().take(per_page).collect();
        let next = entries.peek().map(|_| index.allocate());
        let next_block =
            next.as_ref().map_or(INVALID_BLOCK, PageBuf::block);
        let body = pages::dir_page_body(next_block, id, &on_page);
        buffer::write(
            index,
            [(&mut page, Image::Full)],
            |[image]| image.write_body(&body),
        );
        let Some(next) = next else {
            return head;
        };
        page = next;
    }
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: runs once, when the first new group's pages are
    /// written and nothing names them.
    pub(crate) static TEST_AFTER_GROUP:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: how often centroids were clustered.
    pub(crate) static TEST_TRIES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "pg_test")]
fn test_after_group() {
    if let Some(run) = TEST_AFTER_GROUP.take() {
        run();
    }
}
