//! Walks the index's page chains: a list's pages from its head, and
//! the centroid directory's, the center pages from the metapage's
//! `centers_start` and each group's from its center. Every walk
//! checks for a cancel at each page and counts its hops
//! ([`metapage::max_chain_hops`]), so a corrupt, cyclic `next_block`
//! raises instead of spinning.
//!
//! The read-only walks are here whole and check the chain id of
//! every page. VACUUM's sweep and an insert's tail append rewrite the
//! page they hold, so they read it themselves, check its id too and
//! take only the [`Hops`] guard.

#![forbid(unsafe_code)]

use std::{collections::HashSet, fmt};

use pgrx::pg_sys;

use super::{
    buffer::{Index, Lock, PageBuf, corrupt},
    metapage::{self, INVALID_BLOCK, MetaPage},
    pages::{self, DirPage, Geometry, ListPage},
};

/// A chain as a directory entry, or for the center pages the
/// metapage, names it: the first block, the id its pages carry, and
/// the metapage generation of the directory it was read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChainRef {
    pub(crate) head: pg_sys::BlockNumber,
    pub(crate) id: u32,
    pub(crate) generation: u32,
}

/// Which chain a walk follows, as its errors name it.
#[derive(Clone, Copy)]
pub(crate) enum Chain {
    /// A list's pages.
    List,
    /// The centroid directory's pages, the center pages too.
    Directory,
}

impl fmt::Display for Chain {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Chain::List => f.write_str("list page"),
            Chain::Directory => f.write_str("centroid directory"),
        }
    }
}

/// The pages of a [`watching`](Walker::watching) walk from one look
/// at the generation to the next. At 768 dimensions a page takes some
/// 55 us to unpack and rotate, a look about 1 us.
const WATCHED_EVERY: u64 = 16;

/// The walks of one index. The hop ceiling is its block count when
/// the walker is made; a walk past it reads the count again
/// ([`Hops::step`]).
pub(crate) struct Walker<'rel> {
    index: Index<'rel>,
    max_hops: u64,
    /// A directory walk ends once the generation is no longer this
    /// one ([`watching`](Self::watching)).
    watched: Option<u32>,
}

impl<'rel> Walker<'rel> {
    pub(crate) fn new(index: Index<'rel>) -> Self {
        Walker {
            index,
            max_hops: metapage::max_chain_hops(index),
            watched: None,
        }
    }

    /// Has the walks of the directory end with [`Misread::Moved`]
    /// soon after the metapage's generation is no longer
    /// `generation`: what they read is of no use then.
    pub(crate) fn watching(
        self,
        generation: u32,
    ) -> Self {
        Walker {
            watched: Some(generation),
            ..self
        }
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

    /// Visits each page of the chain a directory entry names, in
    /// order, share-locked and parsed with `geometry`
    /// ([`geometry`](Self::geometry)). Every page must carry the
    /// chain's id, checked before the page is parsed
    /// (`pages::chain_id_of`). A standby's scan whose directory is
    /// older than the reuse of a page (`engine::split`) finds another
    /// id: nothing makes the replay wait for it, and where the
    /// generation has moved since, the query is cancelled as a
    /// recovery conflict would. (A primary's reuse waits for every
    /// snapshot that could hold that directory.) With the generation
    /// unmoved it is corruption.
    pub(crate) fn chain_pages(
        &self,
        chain: ChainRef,
        geometry: &Geometry,
        mut visit: impl FnMut(pg_sys::BlockNumber, &ListPage<'_>),
    ) {
        let mut hops = self.hops(Chain::List);
        let mut block = chain.head;
        while block != INVALID_BLOCK {
            hops.step();
            let page = self.index.read(block, Lock::Share);
            let found = pages::chain_id_of(page.contents());
            if found != Some(chain.id) {
                drop(page);
                retired_chain(
                    self.index,
                    block,
                    chain,
                    found.unwrap_or(pages::NO_CHAIN),
                )
            }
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

    /// The chain of each group of lists, from the center pages
    /// (`pages` module docs).
    fn groups(
        &self,
        meta: &MetaPage,
        hops: &mut Hops<'_>,
    ) -> Result<Vec<ChainRef>, Misread> {
        let mut groups = Vec::with_capacity(meta.n_groups as usize);
        self.center_entries(meta, hops, |page, i| {
            groups.push(ChainRef {
                head: page.list_head(i),
                id: page.chain_id(i),
                generation: meta.generation,
            });
        })?;
        // One named twice would stand in for another's lists.
        let mut seen = HashSet::from([meta.centers_chain]);
        if let Some(twice) =
            groups.iter().find(|g| !seen.insert(g.id))
        {
            return Err(Misread::ChainTwice { chain: twice.id });
        }

        Ok(groups)
    }

    /// Each group's center, in the center pages' order. `Err` as
    /// [`dir_pages`](Self::dir_pages)'.
    pub(crate) fn centers(
        &self,
        meta: &MetaPage,
        visit: impl FnMut(&DirPage<'_>, usize),
    ) -> Result<(), Misread> {
        let mut hops = self.hops(Chain::Directory);

        self.center_entries(meta, &mut hops, visit)
    }

    /// Visits each entry of the center pages, one a group.
    fn center_entries(
        &self,
        meta: &MetaPage,
        hops: &mut Hops<'_>,
        mut visit: impl FnMut(&DirPage<'_>, usize),
    ) -> Result<(), Misread> {
        let centers = ChainRef {
            head: meta.centers_start,
            id: meta.centers_chain,
            generation: meta.generation,
        };
        let mut left = meta.n_groups as usize;
        self.dir_chain(centers, meta, hops, |_, page| {
            left = left
                .checked_sub(page.n_entries)
                .ok_or(Misread::MoreGroups)?;
            for i in 0..page.n_entries {
                visit(page, i);
            }

            Ok(())
        })?;

        if left > 0 {
            return Err(Misread::FewerGroups);
        }

        Ok(())
    }

    /// Visits one chain of directory pages in order, share-locked.
    /// As for a list's, a page's chain id is checked before the page
    /// is parsed.
    fn dir_chain(
        &self,
        chain: ChainRef,
        meta: &MetaPage,
        hops: &mut Hops<'_>,
        mut visit: impl FnMut(
            pg_sys::BlockNumber,
            &DirPage<'_>,
        ) -> Result<(), Misread>,
    ) -> Result<(), Misread> {
        let mut block = chain.head;
        while block != INVALID_BLOCK {
            hops.step();
            // Under no page's lock: a publish holds the metapage's
            // and takes a directory page's.
            if let Some(generation) = self.watched
                && hops.taken.is_multiple_of(WATCHED_EVERY)
                && metapage::read_generation_fresh(self.index)
                    != Some(generation)
            {
                return Err(Misread::Moved);
            }
            let page = self.index.read(block, Lock::Share);
            let found = pages::chain_id_of(page.contents())
                .unwrap_or(pages::NO_CHAIN);
            if found != chain.id {
                return Err(Misread::OtherChain {
                    block,
                    found,
                    named: chain.id,
                });
            }
            let parsed =
                DirPage::parse(page.contents(), meta.dim as usize);
            let dir_page = match parsed {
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
            visit(block, &dir_page)?;
            block = dir_page.next_block;
        }

        Ok(())
    }

    /// Visits the pages that hold the directory's lists, group by
    /// group in the center pages' order, with the group's chain id
    /// and the block of each. Counted in that order, the entries are
    /// the lists' numbers. `Err` where the pages are not the
    /// directory `meta` names: a VACUUM changed it after `meta` was
    /// read (`scan::directory`), or it is corrupt.
    pub(crate) fn dir_pages(
        &self,
        meta: &MetaPage,
        mut visit: impl FnMut(u32, pg_sys::BlockNumber, &DirPage<'_>),
    ) -> Result<(), Misread> {
        let n_lists = meta.n_lists as usize;
        let mut seen = 0;
        // One guard for them all: no page is on two chains.
        let mut hops = self.hops(Chain::Directory);
        for group in self.groups(meta, &mut hops)? {
            if group.head == INVALID_BLOCK {
                return Err(Misread::EmptyGroup { chain: group.id });
            }
            self.dir_chain(group, meta, &mut hops, |block, page| {
                if seen + page.n_entries > n_lists {
                    return Err(Misread::MoreLists);
                }
                seen += page.n_entries;
                visit(group.id, block, page);

                Ok(())
            })?;
        }

        if seen < n_lists {
            return Err(Misread::FewerLists);
        }

        Ok(())
    }

    /// Each directory entry's chain, in list order, without the
    /// centroids: for the walks that visit every list.
    pub(crate) fn list_chains(
        &self,
        meta: &MetaPage,
    ) -> Vec<ChainRef> {
        let mut chains = Vec::with_capacity(meta.n_lists as usize);
        self.dir_pages(meta, |_, _, page| {
            chains.extend((0..page.n_entries).map(|i| ChainRef {
                head: page.list_head(i),
                id: page.chain_id(i),
                generation: meta.generation,
            }));
        })
        .unwrap_or_else(|misread| misread.raise(self.index, meta));

        chains
    }

    /// TEST-ONLY: the heads of [`list_chains`](Self::list_chains).
    #[cfg(feature = "pg_test")]
    pub(crate) fn list_heads(
        &self,
        meta: &MetaPage,
    ) -> Vec<pg_sys::BlockNumber> {
        self.list_chains(meta).iter().map(|c| c.head).collect()
    }

    /// The pages [`dir_pages`](Self::dir_pages) visits. For VACUUM,
    /// which alone changes the directory.
    pub(crate) fn dir_blocks(
        &self,
        meta: &MetaPage,
    ) -> Vec<DirBlock> {
        let mut blocks = Vec::new();
        self.dir_pages(meta, |chain, block, page| {
            blocks.push(DirBlock {
                chain,
                block,
                n_entries: page.n_entries,
            });
        })
        .unwrap_or_else(|misread| misread.raise(self.index, meta));

        blocks
    }
}

/// Page `block` of the chain of id `chain`, locked, for VACUUM, under
/// which no list is retired; corrupt unless it carries the chain's id
/// and its whole header lies below `pd_lower` (an edit in place
/// reaches no further).
pub(super) fn read_chain_page(
    index: Index,
    chain: u32,
    block: pg_sys::BlockNumber,
    lock: Lock,
) -> PageBuf {
    let page = index.read(block, lock);
    if pages::chain_id_of(page.used_contents()) != Some(chain) {
        drop(page);
        corrupt!(
            index,
            "pg_cubelet: corrupt list page at block {block} — \
             not of chain {chain}"
        );
    }

    page
}

/// A page of a group's directory chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirBlock {
    /// The chain's id, its group's own.
    pub(crate) chain: u32,
    pub(crate) block: pg_sys::BlockNumber,
    pub(crate) n_entries: usize,
}

/// The page of `blocks`, the directory's, that holds entry `entry`,
/// and the entry's slot there.
pub(crate) fn place_of(
    blocks: &[DirBlock],
    entry: usize,
) -> Option<(&DirBlock, usize)> {
    let mut slot = entry;
    for dir in blocks {
        if slot < dir.n_entries {
            return Some((dir, slot));
        }
        slot -= dir.n_entries;
    }

    None
}

/// [`Walker::chain_pages`]'s error for a page of another chain.
fn retired_chain(
    index: Index,
    block: pg_sys::BlockNumber,
    chain: ChainRef,
    found: u32,
) -> ! {
    // Not whether this is a standby: it may have been promoted since
    // the scan read its directory.
    if metapage::read_generation_fresh(index)
        != Some(chain.generation)
    {
        crate::errors::SqlError::new(
            pgrx::PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE,
            format!(
                "pg_cubelet: index {} changed under this scan: \
                 a VACUUM that split or rewrote a list reused block \
                 {block}",
                index.qualified_name()
            ),
        )
        .hint(
            "retry the query; on a standby, hot_standby_feedback = \
             on keeps the primary from reusing pages a query still \
             reads",
        )
        .raise()
    }

    corrupt!(
        index,
        "pg_cubelet: corrupt list page at block {block} — chain id \
         {found}, the directory names {}",
        chain.id
    )
}

/// What a walk of the directory found that the metapage read before
/// it does not name ([`Walker::dir_pages`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Misread {
    /// The generation is another ([`Walker::watching`]).
    Moved,
    MoreLists,
    /// A walk that took them for all would pass lists over, or take
    /// their pages for unused.
    FewerLists,
    MoreGroups,
    FewerGroups,
    /// The group of directory chain `chain` has no page.
    EmptyGroup {
        chain: u32,
    },
    /// Two groups, or one and the center pages, are of chain
    /// `chain`.
    ChainTwice {
        chain: u32,
    },
    /// Page `block` carries chain id `found`, not the one named.
    OtherChain {
        block: pg_sys::BlockNumber,
        found: u32,
        named: u32,
    },
}

impl Misread {
    /// Raises it as corruption: the metapage, `meta`, has not moved.
    pub(crate) fn raise(
        self,
        index: Index,
        meta: &MetaPage,
    ) -> ! {
        let (n_lists, n_groups) = (meta.n_lists, meta.n_groups);
        let problem = match self {
            // internal: the caller found the metapage unmoved.
            Misread::Moved => "its generation moved".to_string(),
            Misread::MoreLists => format!(
                "more entries across its pages than the metapage's \
                 n_lists ({n_lists})"
            ),
            Misread::FewerLists => format!(
                "fewer entries across its pages than the metapage's \
                 n_lists ({n_lists})"
            ),
            Misread::MoreGroups => format!(
                "more entries across its center pages than the \
                 metapage's n_groups ({n_groups})"
            ),
            Misread::FewerGroups => format!(
                "fewer entries across its center pages than the \
                 metapage's n_groups ({n_groups})"
            ),
            Misread::EmptyGroup { chain } => {
                format!("the group of chain id {chain} has no page")
            }
            Misread::ChainTwice { chain } => {
                format!("chain id {chain} is named twice")
            }
            Misread::OtherChain {
                block,
                found,
                named,
            } => format!(
                "the page at block {block} has chain id {found}, \
                 not {named}"
            ),
        };

        corrupt!(
            index,
            "pg_cubelet: corrupt centroid directory — {problem}"
        )
    }
}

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
    /// walk has taken more hops than [`metapage::max_chain_hops`],
    /// read again first: inserts may have grown the chain since.
    pub(crate) fn step(&mut self) {
        pgrx::check_for_interrupts();
        self.taken += 1;
        if self.taken > self.max {
            self.max = metapage::max_chain_hops(self.index);
        }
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
