//! Centroid directory pages: [`DirPage`] reads one. Layout in the
//! parent module's docs.

use super::*;

/// A directory page's contents, bounds-checked once by
/// [`DirPage::parse`]. A center page is one too: its entries are the
/// groups' (parent module's docs).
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

    /// Entry `i`'s centroid.
    pub(crate) fn centroid(
        &self,
        i: usize,
    ) -> impl Iterator<Item = f32> + use<'a> {
        self.entry(i)[..self.dim * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&f| f32::from_le_bytes(f))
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

/// Directory entry bytes: the centroid's little-endian `f32`s, the
/// list head and the chain id.
pub(crate) fn dir_entry(
    centroid: &[f32],
    head: u32,
    chain_id: u32,
) -> Vec<u8> {
    let mut out: Vec<u8> =
        centroid.iter().flat_map(|f| f.to_le_bytes()).collect();
    out.extend_from_slice(&head.to_le_bytes());
    out.extend_from_slice(&chain_id.to_le_bytes());

    out
}

/// A directory page's body: the header, then `entries`.
pub(crate) fn dir_page_body(
    next_block: u32,
    chain_id: u32,
    entries: &[Vec<u8>],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(
        DIR_HEADER_SIZE + entries.iter().map(Vec::len).sum::<usize>(),
    );
    body.extend_from_slice(&next_block.to_le_bytes());
    body.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    body.extend_from_slice(&chain_id.to_le_bytes());
    for entry in entries {
        body.extend_from_slice(entry);
    }

    body
}

/// The bytes a directory page of `n` entries uses past its contents'
/// start: where its `pd_lower` sits, less the page header.
pub(crate) fn dir_used_bytes(
    n: usize,
    dim: usize,
) -> usize {
    DIR_HEADER_SIZE + n * dir_entry_size(dim)
}

/// Writes `entry` ([`dir_entry`]) over slot `slot` of directory page
/// contents `contents`.
pub(crate) fn put_dir_entry(
    contents: &mut [u8],
    slot: usize,
    entry: &[u8],
) {
    let at = DIR_HEADER_SIZE + slot * entry.len();
    contents[at..at + entry.len()].copy_from_slice(entry);
}

/// Sets a directory page's entry count.
pub(crate) fn set_dir_count(
    contents: &mut [u8],
    n: usize,
) {
    contents[4..8].copy_from_slice(&(n as u32).to_le_bytes());
}

/// Sets a directory page's next block.
pub(crate) fn set_dir_next(
    contents: &mut [u8],
    next_block: u32,
) {
    contents[..4].copy_from_slice(&next_block.to_le_bytes());
}

#[cfg(test)]
mod writer_tests {
    use super::*;

    #[test]
    fn written_entries_parse_back() {
        let dim = 3;
        let a = dir_entry(&[1.0, 2.0, 3.0], 7, 11);
        let b = dir_entry(&[-1.0, 0.5, 4.0], 9, 12);
        assert_eq!(a.len(), dir_entry_size(dim));
        let mut body =
            dir_page_body(99, 13, std::slice::from_ref(&a));
        assert_eq!(body.len(), dir_used_bytes(1, dim));
        body.extend_from_slice(&b);
        set_dir_count(&mut body, 2);
        put_dir_entry(&mut body, 0, &b);
        set_dir_next(&mut body, 5);
        let page = DirPage::parse(&body, dim).unwrap();
        assert_eq!((page.next_block, page.n_entries), (5, 2));
        assert_eq!(chain_id_of(&body), Some(13));
        for i in 0..2 {
            assert_eq!(page.list_head(i), 9);
            assert_eq!(page.chain_id(i), 12);
            assert_eq!(page.entry(i), &b[..]);
        }
    }
}
