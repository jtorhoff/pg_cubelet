//! The centroid directory and the rotation, read or built once per
//! relcache lifetime into the backend's cache.

use std::rc::Rc;

use crate::engine::{
    buffer::{Index, Lock},
    cache::{self, Directory},
    metapage::{self, INVALID_BLOCK, MetaPage},
    pages,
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
/// clustered scan per relcache lifetime and cached
/// ([`crate::engine::cache`]): at 1M x 768d it is ~3MB of locked page
/// reads.
pub(crate) fn cached_directory(
    index: Index,
    meta: &MetaPage,
) -> Rc<Directory> {
    if let Some(directory) = cache::directory(index) {
        return directory;
    }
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
    // `P^T c` for every entry, once per relcache lifetime.
    let rotation = cached_rotation(index, meta);

    let max_hops = metapage::max_chain_hops(index);
    let mut hops = 0u64;
    let mut block = meta.centroid_dir_start;
    while block != INVALID_BLOCK {
        pgrx::check_for_interrupts();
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
        if directory.n_entries() + dir_page.n_entries > n_lists {
            drop(page);
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt centroid directory — more \
                 entries across its pages than the metapage's \
                 n_lists ({})",
                meta.n_lists
            );
        }
        for i in 0..dir_page.n_entries {
            let entry = dir_page.entry(i);
            directory.push(
                entry[..dim * 4]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&f| f32::from_le_bytes(f)),
                dir_page.list_head(i),
                |centroid, out| rotation.apply_into(centroid, out),
            );
        }
        block = dir_page.next_block;
    }

    let directory = Rc::new(directory);
    cache::put_directory(index, directory.clone());

    directory
}

/// Test-only: overwrites directory page `block`'s `n_entries`, the
/// corruption [`cached_directory`]'s bounds checks catch.
#[cfg(feature = "pg_test")]
pub(crate) fn test_corrupt_directory_n_entries(
    index: Index,
    block: pgrx::pg_sys::BlockNumber,
    n_entries: u32,
) {
    let mut page = index.read(block, Lock::Exclusive);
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
