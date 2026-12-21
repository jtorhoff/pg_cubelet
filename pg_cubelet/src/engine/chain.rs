//! Walks the index's page chains: a list's pages from its head, and
//! the centroid directory's from the metapage's
//! `centroid_dir_start`. Every walk checks for a cancel at each page
//! and counts its hops ([`metapage::max_chain_hops`]), so a corrupt,
//! cyclic `next_block` raises instead of spinning.
//!
//! The read-only walks are here whole. VACUUM's sweep and an insert's
//! tail append rewrite the page they hold, so they read it
//! themselves and take only the [`Hops`] guard.

#![forbid(unsafe_code)]

use std::fmt;

use pgrx::pg_sys;

use super::{
    buffer::{Index, Lock, corrupt},
    metapage::{self, INVALID_BLOCK, MetaPage},
    pages::{DirPage, Geometry, ListPage},
};

/// Which chain a walk follows, as its errors name it.
#[derive(Clone, Copy)]
pub(crate) enum Chain {
    /// A list's pages, for a walk that does not know the list's
    /// number.
    List,
    /// The pages of list number `.0`, for one that does
    /// (`_debug_list_pages`).
    NumberedList(usize),
    /// The centroid directory's pages.
    Directory,
}

impl fmt::Display for Chain {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Chain::List => f.write_str("list page"),
            Chain::NumberedList(list) => write!(f, "list {list}"),
            Chain::Directory => f.write_str("centroid directory"),
        }
    }
}

/// The walks of one index. The hop ceiling is its block count when
/// the walker is made: a walker kept across a long sweep keeps it.
pub(crate) struct Walker<'rel> {
    index: Index<'rel>,
    max_hops: u64,
}

impl<'rel> Walker<'rel> {
    pub(crate) fn new(index: Index<'rel>) -> Self {
        Walker {
            index,
            max_hops: metapage::max_chain_hops(index),
        }
    }

    /// The index walked.
    pub(crate) fn index(&self) -> Index<'rel> {
        self.index
    }

    /// The guard of one walk along `chain`.
    pub(crate) fn hops(
        &self,
        chain: Chain,
    ) -> Hops<'rel> {
        Hops {
            index: self.index,
            chain,
            taken: 0,
            max: self.max_hops,
        }
    }

    /// The geometry of `meta`'s list pages, checked once for a walk.
    /// A width the metapage's validation let through cannot fail it.
    pub(crate) fn geometry(
        &self,
        meta: &MetaPage,
    ) -> Geometry {
        match Geometry::checked(
            meta.format,
            meta.code_bytes(),
            meta.has_filter(),
        ) {
            Ok(geometry) => geometry,
            Err(problem) => corrupt!(
                self.index,
                "pg_cubelet: corrupt metapage — {problem}"
            ),
        }
    }

    /// Visits each page of the list chain from `head` in order,
    /// share-locked and parsed with `geometry`
    /// ([`geometry`](Self::geometry)).
    pub(crate) fn list_pages(
        &self,
        head: pg_sys::BlockNumber,
        geometry: &Geometry,
        chain: Chain,
        mut visit: impl FnMut(pg_sys::BlockNumber, &ListPage<'_>),
    ) {
        let mut hops = self.hops(chain);
        let mut block = head;
        while block != INVALID_BLOCK {
            hops.step();
            let page = self.index.read(block, Lock::Share);
            let list_page =
                match ListPage::parse_with(page.contents(), geometry)
                {
                    Ok(list_page) => list_page,
                    Err(problem) => {
                        drop(page);
                        corrupt!(
                            self.index,
                            "pg_cubelet: corrupt list page at block \
                             {block} — {problem}"
                        )
                    }
                };
            visit(block, &list_page);
            block = list_page.next_block;
        }
    }

    /// [`list_pages`](Self::list_pages) of the chain a directory
    /// entry names: every page must carry `chain_id`. A reader whose
    /// directory is older than a split's reuse of its pages
    /// (`engine::split`) finds another id. On a primary the reuse
    /// waits for every snapshot that could hold that directory, so
    /// there it is corruption; on a standby nothing makes the replay
    /// wait, so it cancels the query as a recovery conflict would.
    pub(crate) fn chain_pages(
        &self,
        head: pg_sys::BlockNumber,
        chain_id: u32,
        geometry: &Geometry,
        mut visit: impl FnMut(pg_sys::BlockNumber, &ListPage<'_>),
    ) {
        self.list_pages(
            head,
            geometry,
            Chain::List,
            |block, page| {
                if page.chain_id != chain_id {
                    retired_chain(
                        self.index,
                        block,
                        chain_id,
                        page.chain_id,
                    )
                }
                visit(block, page)
            },
        );
    }

    /// Visits the centroid directory's pages in order, share-locked.
    /// Raises once they hold more entries than `meta`'s `n_lists`.
    pub(crate) fn dir_pages(
        &self,
        meta: &MetaPage,
        visit: impl FnMut(&DirPage<'_>),
    ) {
        if self.dir_pages_of(meta, visit).is_err() {
            corrupt!(
                self.index,
                "pg_cubelet: corrupt centroid directory — more \
                 entries across its pages than the metapage's \
                 n_lists ({})",
                meta.n_lists
            );
        }
    }

    /// [`dir_pages`](Self::dir_pages), stopping with `Err` where
    /// the pages hold more entries than `meta`'s `n_lists`: a split
    /// that appended one after `meta` was read
    /// (`scan::directory`), or corruption.
    pub(crate) fn dir_pages_of(
        &self,
        meta: &MetaPage,
        mut visit: impl FnMut(&DirPage<'_>),
    ) -> Result<(), MoreEntries> {
        let dim = meta.dim as usize;
        let n_lists = meta.n_lists as usize;
        let mut seen = 0;
        let mut hops = self.hops(Chain::Directory);
        let mut block = meta.centroid_dir_start;
        while block != INVALID_BLOCK {
            hops.step();
            let page = self.index.read(block, Lock::Share);
            let dir_page = match DirPage::parse(page.contents(), dim)
            {
                Ok(dir_page) => dir_page,
                Err(problem) => {
                    drop(page);
                    corrupt!(
                        self.index,
                        "pg_cubelet: corrupt directory page at \
                         block {block} — {problem}"
                    )
                }
            };
            if seen + dir_page.n_entries > n_lists {
                return Err(MoreEntries);
            }
            seen += dir_page.n_entries;
            visit(&dir_page);
            block = dir_page.next_block;
        }

        Ok(())
    }

    /// Each directory entry's `list_head`, in list order, without the
    /// centroids: for the walks that visit every list.
    pub(crate) fn list_heads(
        &self,
        meta: &MetaPage,
    ) -> Vec<pg_sys::BlockNumber> {
        let mut heads = Vec::with_capacity(meta.n_lists as usize);
        self.dir_pages(meta, |dir_page| {
            heads.extend(
                (0..dir_page.n_entries)
                    .map(|i| dir_page.list_head(i)),
            );
        });

        heads
    }
}

/// [`Walker::chain_pages`]'s error for a page of another chain.
fn retired_chain(
    index: Index,
    block: pg_sys::BlockNumber,
    want: u32,
    found: u32,
) -> ! {
    if crate::pg::recovery_in_progress() {
        crate::errors::SqlError::new(
            pgrx::PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE,
            format!(
                "pg_cubelet: index \"{}\" changed under this scan: \
                 a list split replayed from the primary reused block \
                 {block}",
                index.name()
            ),
        )
        .hint(
            "retry the query; hot_standby_feedback = on keeps the \
             primary from reusing pages a standby query still reads",
        )
        .raise()
    }

    corrupt!(
        index,
        "pg_cubelet: corrupt list page at block {block} — chain id \
         {found}, the directory names {want}"
    )
}

/// The directory's pages hold more entries than the metapage read
/// before the walk names ([`Walker::dir_pages_of`]).
#[derive(Debug)]
pub(crate) struct MoreEntries;

/// The guard of one walk: [`step`](Self::step) before each page.
#[must_use = "a walk must `step` its guard before each page"]
pub(crate) struct Hops<'rel> {
    index: Index<'rel>,
    chain: Chain,
    taken: u64,
    max: u64,
}

impl Hops<'_> {
    /// Before reading the next page: raises on a cancel, or once the
    /// walk has taken more hops than [`metapage::max_chain_hops`].
    pub(crate) fn step(&mut self) {
        pgrx::check_for_interrupts();
        self.taken += 1;
        if self.taken > self.max {
            corrupt!(
                self.index,
                "pg_cubelet: {} chain exceeds the relation's own \
                 block count — cyclic or corrupt chain",
                self.chain
            );
        }
    }
}
