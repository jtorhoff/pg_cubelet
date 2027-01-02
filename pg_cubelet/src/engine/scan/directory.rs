//! The centroid directory and the rotation, read or built once per
//! relcache lifetime (the directory once per metapage generation
//! too) into the backend's cache. A large directory is read by one
//! session and shared with the others.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    rc::Rc,
    time::{Duration, Instant},
};

use pgrx::check_for_interrupts;

use crate::engine::{
    buffer::{Index, LoadLock},
    cache::{self, Directory, Shape},
    chain::{Misread, Walker},
    metapage::{self, MetaPage},
    pages::dir_entries_per_page,
    rotation::{self, Rotation},
    shared::{self, Refusal},
};

/// The index's rotation, built on its first use per relcache
/// lifetime and cached ([`crate::engine::cache`]) for scans and
/// inserts: its tables take about 11 us to draw at 768 dimensions,
/// a few percent of an insert into 1,000 lists. A rebuild with
/// another seed is a new relfilenode, which drops the cache.
pub(crate) fn cached_rotation(
    index: Index,
    meta: &MetaPage,
) -> Rc<Rotation> {
    if let Some(rotation) = cache::rotation(index) {
        return rotation;
    }
    let rotation =
        Rc::new(Rotation::new(meta.seed, meta.dim as usize));
    cache::put_rotation(index, rotation.clone());

    rotation
}

/// The centroid directory, read on the first clustered scan per
/// relcache lifetime and metapage generation, and cached
/// ([`crate::engine::cache`]). Of `meta`'s generation or a later one.
pub(crate) fn cached_directory(
    index: Index,
    meta: &MetaPage,
) -> Rc<Directory> {
    if let Some(directory) = cache::directory(index, meta.generation)
    {
        return directory;
    }
    let directory = Rc::new(shared_or_read(index, *meta));
    cache::put_directory(index, directory.clone());

    directory
}

/// How long a session waits for a directory another session shares,
/// before it reads a copy of its own: past what 16 MB of page reads
/// take from a slow disk, and an end where the session that reads is
/// stuck. Any shared directory of the generation asked for, or a
/// later one, ends the wait.
const PATIENCE: Duration = Duration::from_secs(10);

/// The longest nap of a wait.
const LONGEST_NAP: Duration = Duration::from_millis(10);

/// A wait for the session that reads the directory.
struct Wait {
    until: Instant,
    nap: Duration,
}

impl Wait {
    fn new() -> Self {
        #[cfg(feature = "pg_test")]
        let patience = TEST_PATIENCE.get().unwrap_or(PATIENCE);
        #[cfg(not(feature = "pg_test"))]
        let patience = PATIENCE;

        Wait {
            until: Instant::now() + patience,
            nap: Duration::from_millis(1),
        }
    }

    fn is_over(&self) -> bool {
        Instant::now() >= self.until
    }

    /// Naps, twice as long each time, and takes a cancel.
    fn nap(&mut self) {
        nap(self.nap);
        self.nap = (self.nap * 2).min(LONGEST_NAP);
    }
}

/// Naps, and takes a cancel.
fn nap(time: Duration) {
    #[cfg(feature = "pg_test")]
    if let Some(run) = TEST_NAP.take() {
        run();
    }
    crate::pg::nap(time);
    check_for_interrupts();
}

/// The directory another session shares ([`shared`]), or else read
/// from its page chains, to be shared if it is large: at 10,000 lists
/// of 768 dimensions that is 16 MB of locked page reads. One session
/// reads it and those that want it meanwhile wait, or a split would
/// have each of them take the memory at once. They wait for
/// [`PATIENCE`] and in no lock's queue
/// ([`Index::try_lock_directory_load`]): sharing saves memory, and
/// is not worth a failed search or VACUUM.
///
/// A split or a rewrite (`engine::split`) or new groups
/// (`engine::regroup`) change the directory and bump the generation
/// in one WAL record, but a walk locks one page at a time: a walk is
/// kept only if the generation it started at is still the one after
/// it, else it starts again. But a directory shared whole serves
/// whoever asked before it was outdated: a list retired since is left
/// as it was for their snapshots. Were only the latest good enough, a
/// VACUUM that splits list after list could have each one shared
/// outdated before those that wait look again.
fn shared_or_read(
    index: Index,
    mut meta: MetaPage,
) -> Directory {
    let since = meta.generation;
    let mut previous = cache::take_previous(index);
    let mut alone: Option<LoadLock<'_>> = None;
    let mut wait = Wait::new();
    loop {
        let shape = shape_of(index, &meta);
        let (mut room, mut refused) = (None, None);
        if shared::is_worth(index, &shape) {
            match shared_since(index, &shape, since) {
                Ok(Some(directory)) => return directory,
                Ok(None) => {}
                Err(refusal) => refused = Some(refusal),
            }
            if alone.is_none() {
                alone = try_lock_load(index);
                if alone.is_some() || !wait.is_over() {
                    if alone.is_none() {
                        // The one that reads may need its room.
                        previous.take_if(|old| old.is_shared());
                        wait.nap();
                    }
                    // Whoever had the lock may have shared it, of a
                    // later generation too.
                    meta = metapage::read(index);
                    continue;
                }
            }
            let create =
                || shared::create(index, &shape, meta.generation);
            let made = if alone.is_some() {
                create().or_else(|refusal| {
                    if refusal.is_unread() {
                        return Err(refusal);
                    }
                    // Perhaps for want of the room the old one takes.
                    previous
                        .take_if(|old| old.is_shared())
                        .ok_or(refusal)?;

                    create()
                })
            } else {
                Err(Refusal::unread())
            };
            match made {
                Ok(words) => room = Some(words),
                // A worker of the same parallel query reads it: the
                // lock does not part those.
                Err(refusal)
                    if refusal.is_unread()
                        && alone.is_some()
                        && !wait.is_over() =>
                {
                    alone = None;
                    previous.take_if(|old| old.is_shared());
                    wait.nap();
                    meta = metapage::read(index);
                    continue;
                }
                Err(refusal) => refused = refused.or(Some(refusal)),
            }
        }
        let empty = match room {
            Some(words) => Directory::empty(
                shape,
                Box::new(words),
                meta.generation,
            ),
            None => {
                // Nothing for the others to wait for. First, as a
                // client that does not read what it is told would
                // hold them up.
                alone = None;
                if let Some(refusal) = refused {
                    refusal.report();
                }

                let private =
                    || Directory::private(shape, meta.generation);
                private().or_else(|| {
                    previous.take()?;

                    private()
                })
            }
        };
        let mut directory =
            empty.unwrap_or_else(|| out_of_memory(index, &meta));
        let read = read_into(
            &mut directory,
            index,
            &meta,
            previous.as_deref(),
        );
        #[cfg(feature = "pg_test")]
        if let Some(split) = TEST_DIRECTORY_READ.take() {
            split();
        }
        let moved = metapage::read(index);
        if moved.generation != meta.generation {
            drop(directory);
            meta = settled(index, moved);
            continue;
        }
        // An unmoved metapage names the entries there are.
        read.unwrap_or_else(|misread| misread.raise(index, &meta));
        directory.share();

        return directory;
    }
}

/// [`Index::try_lock_directory_load`].
fn try_lock_load(index: Index<'_>) -> Option<LoadLock<'_>> {
    #[cfg(feature = "pg_test")]
    if TEST_LOAD_BUSY.get() {
        return None;
    }

    index.try_lock_directory_load()
}

/// The latest directory shared, if of generation `since` or later.
/// `like` has the index's dimension.
fn shared_since(
    index: Index,
    like: &Shape,
    since: u32,
) -> Result<Option<Directory>, Refusal> {
    let found = shared::find(index, like, since)?;

    Ok(found.map(|(words, shape, generation)| {
        Directory::whole(shape, Box::new(words), generation)
            .unwrap_or_else(|| {
                out_of_memory(index, &metapage::read(index))
            })
    }))
}

/// The metapage, `meta` at first, once its generation stays for a
/// millisecond: a VACUUM publishes the lists it rewrote one right
/// after another (`engine::split`), and a walk begun meanwhile comes
/// to nothing.
fn settled(
    index: Index,
    mut meta: MetaPage,
) -> MetaPage {
    loop {
        nap(Duration::from_millis(1));
        let now = metapage::read(index);
        if now.generation == meta.generation {
            return now;
        }
        meta = now;
    }
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: runs once, after a walk of a directory and before
    /// the metapage is read again.
    pub(crate) static TEST_DIRECTORY_READ:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: another session reads the directory.
    pub(crate) static TEST_LOAD_BUSY: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// TEST-ONLY: runs once, as this session naps.
    pub(crate) static TEST_NAP:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: the centroids rotated, not copied.
    pub(crate) static TEST_ROTATED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// TEST-ONLY: [`PATIENCE`].
    pub(crate) static TEST_PATIENCE:
        std::cell::Cell<Option<Duration>> =
        const { std::cell::Cell::new(None) };
}

/// How much the directory `meta` names holds. No more than the
/// index has pages for: the memory is taken before a page is read,
/// and a corrupt list count could ask for more than the machine has.
fn shape_of(
    index: Index,
    meta: &MetaPage,
) -> Shape {
    let dim = meta.dim as usize;
    let shape = Shape {
        dim,
        padded: rotation::padded_dim(dim),
        lists: meta.n_lists as usize,
        groups: meta.n_groups as usize,
    };
    let pages = shape.lists.div_ceil(dir_entries_per_page(dim));
    if pages > index.n_blocks() as usize {
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — n_lists {} takes more \
             pages than the index has (dim {dim})",
            meta.n_lists
        );
    }

    shape
}

/// The allocator refused the directory `meta` names.
fn out_of_memory(
    index: Index,
    meta: &MetaPage,
) -> ! {
    crate::errors::SqlError::new(
        pgrx::PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY,
        format!(
            "pg_cubelet: out of memory for the centroid directory of \
             index {} ({} lists of {} dimensions)",
            index.qualified_name(),
            meta.n_lists,
            meta.dim
        ),
    )
    .hint(format!(
        "free memory, or lower n_lists: {}; {}",
        crate::spi::format_sql(
            "ALTER INDEX %s SET (n_lists = %L)",
            &[&index.qualified_name(), &(meta.n_lists / 2).max(1)],
        ),
        index.reindex_hint()
    ))
    .raise()
}

/// One walk of the directory `meta` names, which a split may move
/// under it: `Err` where the pages are not that directory, or its
/// generation moved.
///
/// An entry of `previous`, an older generation's, is copied if its
/// list's chain id and head are the same: a list keeps its head and
/// centroid as long as its chain id (`engine::split` takes new ids).
/// The head tells an id that a damaged page took from another list.
/// Of 4,000 lists a split changes two, and to unpack and rotate each
/// centroid takes most of a walk.
fn read_into(
    directory: &mut Directory,
    index: Index,
    meta: &MetaPage,
    previous: Option<&Directory>,
) -> Result<(), Misread> {
    // By chain id. Without the memory for it every one is rotated.
    let mut known = HashMap::new();
    if let Some(old) = previous
        && known.try_reserve(old.n_entries()).is_ok()
    {
        known.extend(
            (0..old.n_entries()).map(|i| (old.chain_id(i), i)),
        );
    }
    // `P^T c` for every entry, once per directory read.
    let rotation = cached_rotation(index, meta);

    let walker = Walker::new(index).watching(meta.generation);
    walker.centers(meta, |page, i| {
        directory.push_center(page.centroid(i));
    })?;
    // A group can have several pages.
    let mut last = None;
    walker.dir_pages(meta, |chain, _, dir_page| {
        if last.replace(chain) != Some(chain) {
            directory.open_group();
        }
        for i in 0..dir_page.n_entries {
            let (head, id) =
                (dir_page.list_head(i), dir_page.chain_id(i));
            if let Some(old) = previous
                && let Some(&j) = known.get(&id)
                && old.list_head(j) == head
            {
                debug_assert!(
                    dir_page
                        .centroid(i)
                        .into_iter()
                        .eq(old.centroid(j).iter().copied()),
                    "chain {id} has another centroid"
                );
                directory.push_from(old, j);
                continue;
            }
            #[cfg(feature = "pg_test")]
            TEST_ROTATED.set(TEST_ROTATED.get() + 1);
            directory.push(
                dir_page.centroid(i),
                head,
                id,
                |centroid, out| rotation.apply_into(centroid, out),
            );
        }
    })?;

    Ok(())
}

/// Test-only: overwrites directory page `block`'s `n_entries`, the
/// corruption [`cached_directory`]'s bounds checks catch.
#[cfg(feature = "pg_test")]
pub(crate) fn test_corrupt_directory_n_entries(
    index: Index,
    block: pgrx::pg_sys::BlockNumber,
    n_entries: u32,
) {
    let mut page =
        index.read(block, crate::engine::buffer::Lock::Exclusive);
    crate::engine::buffer::write(
        index,
        [(&mut page, crate::engine::buffer::Image::Delta)],
        // `n_entries` is the directory page header's second `u32`
        // (right after `next_block`) — see
        // `pages::DIR_HEADER_SIZE`/module docs.
        |[image]| {
            image.contents_mut()[4..8]
                .copy_from_slice(&n_entries.to_le_bytes())
        },
    );
    drop(page);
    index.invalidate_relcache();
}
