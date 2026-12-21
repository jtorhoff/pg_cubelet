//! The centroid directory and the rotation, read or built once per
//! relcache lifetime (the directory once per metapage generation
//! too) into the backend's cache.

use std::rc::Rc;

use crate::engine::{
    buffer::Index,
    cache::{self, Directory},
    chain::Walker,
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
/// A split (`engine::split`) changes the directory and bumps the
/// generation in one WAL record, but a walk locks one page at a
/// time: a walk is kept only if the generation it started at is
/// still the one after it, else it starts again.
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
        if let Some(directory) = read_directory(index, &meta) {
            let directory = Rc::new(directory);
            cache::put_directory(
                index,
                meta.generation,
                directory.clone(),
            );

            return directory;
        }
        let moved = metapage::read(index);
        if moved.generation == meta.generation {
            // The pages hold more entries than an unmoved metapage
            // names.
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt centroid directory — more \
                 entries across its pages than the metapage's \
                 n_lists ({})",
                meta.n_lists
            );
        }
        meta = moved;
    }
}

/// One walk of the directory `meta` names, `None` if a split moved
/// the generation meanwhile.
fn read_directory(
    index: Index,
    meta: &MetaPage,
) -> Option<Directory> {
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
    let Ok(mut directory) =
        Directory::try_with_capacity(dim, padded, n_lists)
    else {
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
    // A cleanup moves the generation too: the check after the walk
    // covers this read.
    // No metapage of this build any more: the caller's next read of
    // it raises.
    let sweeps = metapage::read_sweeps_fresh(index)?;

    let walked = Walker::new(index).dir_pages_of(meta, |dir_page| {
        for i in 0..dir_page.n_entries {
            let entry = dir_page.entry(i);
            directory.push(
                entry[..dim * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&f| f32::from_le_bytes(f)),
                dir_page.list_head(i),
                dir_page.chain_id(i),
                |centroid, out| rotation.apply_into(centroid, out),
            );
        }
    });
    let still = metapage::read_generation_fresh(index)
        == Some(meta.generation);
    directory.set_read_at(meta.generation, sweeps);

    (walked.is_ok() && still).then_some(directory)
}

/// On a standby: cancels the scan (40001) if a copy cleanup
/// (`engine::split`) replayed since `directory` was read. It may have
/// dropped a row's copy in a list this directory names, the other
/// copy being in a list it does not; nothing held the primary's
/// cleanup back for this scan. A primary's cleanup waits for every
/// snapshot that could hold an older directory.
pub(crate) fn check_sweeps(
    index: Index,
    directory: &Directory,
) {
    if !crate::pg::recovery_in_progress() {
        return;
    }
    let Some(sweeps) = metapage::read_sweeps_fresh(index) else {
        // Not a page of this build: raises, as no retry helps.
        metapage::read(index);

        return;
    };
    if sweeps == directory.sweeps() {
        return;
    }

    crate::errors::SqlError::new(
        pgrx::PgSqlErrorCode::ERRCODE_T_R_SERIALIZATION_FAILURE,
        format!(
            "pg_cubelet: index \"{}\" changed under this scan: a \
             VACUUM replayed from the primary dropped records it \
             read",
            index.name()
        ),
    )
    .hint(
        "retry the query; hot_standby_feedback = on keeps the \
         primary from dropping records a standby query still reads",
    )
    .raise()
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
