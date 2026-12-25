//! The centroid directory and the rotation, read or built once per
//! relcache lifetime (the directory once per metapage generation
//! too) into the backend's cache.

use std::rc::Rc;

use crate::engine::{
    buffer::Index,
    cache::{self, Directory},
    chain::{Misread, Walker},
    metapage::{self, MetaPage},
    rotation::{self, Rotation},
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

/// The centroid directory, read from its page chain on the first
/// clustered scan per relcache lifetime and metapage generation, and
/// cached ([`crate::engine::cache`]): at 1M x 768d it is ~3MB of
/// locked page reads. Of `meta`'s generation or a later one.
///
/// A split (`engine::split`) or new groups (`engine::regroup`)
/// change the directory and bump the generation in one WAL record,
/// but a walk locks one page at a time: a walk is kept only if the
/// generation it started at is still the one after it, else it
/// starts again.
pub(crate) fn cached_directory(
    index: Index,
    meta: &MetaPage,
) -> Rc<Directory> {
    if let Some(directory) = cache::directory(index, meta.generation)
    {
        return directory;
    }
    let mut meta = *meta;
    loop {
        let read = read_directory(index, &meta);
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
        let directory = read
            .unwrap_or_else(|misread| misread.raise(index, &meta));
        let directory = Rc::new(directory);
        cache::put_directory(index, directory.clone());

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

/// One walk of the directory `meta` names, which a split may move
/// under it: `Err` where the pages are not that directory.
fn read_directory(
    index: Index,
    meta: &MetaPage,
) -> Result<Directory, Misread> {
    let dim = meta.dim as usize;
    let padded = rotation::padded_dim(dim);
    // Bounded by `metapage::read`'s validation, but the one place a
    // bound missed upstream would turn into a wildly oversized
    // allocation: a clear corruption error instead.
    let n_lists = meta.n_lists as usize;
    if n_lists.checked_mul(dim + padded).is_none() {
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — directory allocation \
             size overflows (n_lists {}, dim {dim})",
            meta.n_lists
        );
    }
    let room = Directory::try_with_capacity(
        dim,
        padded,
        n_lists,
        meta.generation,
    )
    .and_then(|mut directory| {
        directory.try_reserve_groups(meta.n_groups as usize)?;

        Ok(directory)
    });
    let Ok(mut directory) = room else {
        crate::errors::SqlError::new(
            pgrx::PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY,
            format!(
                "pg_cubelet: out of memory for the centroid \
                 directory of index \"{}\" ({} lists of {dim} \
                 dimensions)",
                index.name(),
                meta.n_lists
            ),
        )
        .hint(format!(
            "free memory, or lower n_lists (ALTER INDEX ... SET \
             (n_lists = ...)) and run {}",
            index.reindex_hint()
        ))
        .raise()
    };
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

    Ok(directory)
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
