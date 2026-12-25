//! The centroid directory and the rotation, read or built once per
//! relcache lifetime (the directory once per metapage generation
//! too) into the backend's cache. A large directory is read by one
//! session and shared with the others.

use std::rc::Rc;

use crate::engine::{
    buffer::{Index, LoadLock},
    cache::{self, Directory, Shape},
    chain::{Misread, Walker},
    metapage::{self, MetaPage},
    pages::dir_entries_per_page,
    rotation::{self, Rotation},
    shared,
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

/// The directory another session shares ([`shared`]), or else read
/// from its page chains, to be shared if it is large: at 10,000 lists
/// of 768 dimensions that is 40 MB of locked page reads. One session
/// reads it and those that want it meanwhile wait, or a split would
/// have each of them take the memory at once.
///
/// A split (`engine::split`) or new groups (`engine::regroup`)
/// change the directory and bump the generation in one WAL record,
/// but a walk locks one page at a time: a walk is kept only if the
/// generation it started at is still the one after it, else it
/// starts again.
fn shared_or_read(
    index: Index,
    mut meta: MetaPage,
) -> Directory {
    let mut alone: Option<LoadLock<'_>> = None;
    loop {
        let shape = shape_of(index, &meta);
        let mut room = None;
        if shared::is_worth(index, &shape) {
            let found = shared::find(index, &shape, meta.generation);
            if let Some(words) = found {
                return Directory::whole(
                    shape,
                    Box::new(words),
                    meta.generation,
                )
                .unwrap_or_else(|| out_of_memory(index, &meta));
            }
            if alone.is_none() {
                alone = Some(index.lock_directory_load());
                // Whoever had the lock may have shared it, of a
                // later generation too.
                meta = metapage::read(index);
                continue;
            }
            room = shared::create(index, &shape, meta.generation);
        }
        let empty = match room {
            Some(words) => Directory::empty(
                shape,
                Box::new(words),
                meta.generation,
            ),
            None => {
                // Nothing for the others to wait for.
                alone = None;

                Directory::private(shape, meta.generation)
            }
        };
        let mut directory =
            empty.unwrap_or_else(|| out_of_memory(index, &meta));
        let read = read_into(&mut directory, index, &meta);
        #[cfg(feature = "pg_test")]
        if let Some(split) = TEST_DIRECTORY_READ.take() {
            split();
        }
        let moved = metapage::read(index);
        if moved.generation != meta.generation {
            meta = moved;
            continue;
        }
        // An unmoved metapage names the entries there are.
        read.unwrap_or_else(|misread| misread.raise(index, &meta));
        directory.share();

        return directory;
    }
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: runs once, after a walk of a directory and before
    /// the metapage is read again.
    pub(crate) static TEST_DIRECTORY_READ:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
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
             index \"{}\" ({} lists of {} dimensions)",
            index.name(),
            meta.n_lists,
            meta.dim
        ),
    )
    .hint(format!(
        "free memory, or lower n_lists (ALTER INDEX ... SET (n_lists \
         = ...)) and run {}",
        index.reindex_hint()
    ))
    .raise()
}

/// One walk of the directory `meta` names, which a split may move
/// under it: `Err` where the pages are not that directory.
fn read_into(
    directory: &mut Directory,
    index: Index,
    meta: &MetaPage,
) -> Result<(), Misread> {
    // `P^T c` for every entry, once per directory read.
    let rotation = cached_rotation(index, meta);

    let walker = Walker::new(index);
    walker.centers(meta, |page, i| {
        directory.push_center(page.centroid(i));
    })?;
    // A group can have several pages.
    let mut last = None;
    walker.dir_pages(meta, |group, _, dir_page| {
        if last.replace(group) != Some(group) {
            directory.open_group();
        }
        for i in 0..dir_page.n_entries {
            directory.push(
                dir_page.centroid(i),
                dir_page.list_head(i),
                dir_page.chain_id(i),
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
