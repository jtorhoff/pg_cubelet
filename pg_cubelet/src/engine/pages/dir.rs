//! Centroid directory pages: [`DirPage`] reads one. Layout in the
//! parent module's docs.

use super::*;

/// A directory page's contents, bounds-checked once by
/// [`DirPage::parse`].
pub(crate) struct DirPage<'a> {
    pub(crate) next_block: u32,
    pub(crate) n_entries: usize,
    entry_size: usize,
    dim: usize,
    entries: &'a [u8],
}

impl<'a> DirPage<'a> {
    /// `buf` is the page's contents; `dim` the column dimension.
    pub(crate) fn parse(
        buf: &'a [u8],
        dim: usize,
    ) -> Result<DirPage<'a>, String> {
        if buf.len() < DIR_HEADER_SIZE {
            return Err(format!(
                "a {}-byte page has no directory header",
                buf.len()
            ));
        }
        let entry_size = dir_entry_size(dim);
        let capacity = dir_entries_per_page(dim);
        let n_entries = read_u32(buf, 4) as usize;
        if n_entries > capacity {
            return Err(format!(
                "n_entries {n_entries} exceeds this page's capacity \
                 {capacity}"
            ));
        }

        Ok(DirPage {
            next_block: read_u32(buf, 0),
            n_entries,
            entry_size,
            dim,
            entries: region(
                buf,
                DIR_HEADER_SIZE,
                n_entries * entry_size,
            )?,
        })
    }

    /// Entry `i`: the centroid's `dim` little-endian `f32`s, then the
    /// list head and the chain id.
    pub(crate) fn entry(
        &self,
        i: usize,
    ) -> &'a [u8] {
        &self.entries[i * self.entry_size..(i + 1) * self.entry_size]
    }

    /// The first block of entry `i`'s list,
    /// [`metapage::INVALID_BLOCK`] when it is empty.
    pub(crate) fn list_head(
        &self,
        i: usize,
    ) -> u32 {
        read_u32(self.entry(i), self.dim * 4)
    }

    /// The chain id of entry `i`'s list: every page of the chain
    /// carries it.
    pub(crate) fn chain_id(
        &self,
        i: usize,
    ) -> u32 {
        read_u32(self.entry(i), self.dim * 4 + 4)
    }
}
