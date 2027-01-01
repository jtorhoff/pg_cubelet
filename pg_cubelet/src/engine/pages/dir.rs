//! Centroid directory pages: [`DirPage`] reads one. Layout in the
//! parent module's docs.

use super::*;
use crate::vector::E3M4;

/// The second E3M4 of a component counts in this part of the first's
/// steps. The first rounds at most a quarter of a unit away from a
/// scaled component of up to 16 ([`E3M4::scale`]), so 64 times that
/// fits an E3M4.
const REST: f32 = 64.0;

/// A vector as two E3M4s a component, the second of what the first
/// rounds away, and the scale of both: off by a 6,000th of its length
/// typically, by about a 1,000th at worst, which only lists far from
/// the origin for their width notice (`engine::build`'s warning). How
/// the directory's pages store a centroid or a group's
/// center, and `engine::cache` a rotated centroid. Rows are encoded
/// about [`vector`](Self::vector), never about the vector it was
/// made from: every reader must know the centroid the codes are of.
/// Bytes once made are copied, not made again of what they read as,
/// which could round to others.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Packed(Vec<u8>);

impl Packed {
    /// The bytes of one.
    pub(crate) const fn size(dim: usize) -> usize {
        2 * dim + 4
    }

    pub(crate) fn of(x: &[f32]) -> Packed {
        let scale = E3M4::scale(x);
        let mut first = vec![E3M4::default(); x.len()];
        E3M4::from_f32s(x, scale, &mut first);
        let mut rest = vec![0.0; x.len()];
        E3M4::to_f32s(&first, 1.0, &mut rest);
        for (rest, x) in rest.iter_mut().zip(x) {
            *rest = x * scale - *rest;
        }
        let mut second = vec![E3M4::default(); x.len()];
        E3M4::from_f32s(&rest, REST, &mut second);
        let mut bytes: Vec<u8> = first
            .into_iter()
            .chain(second)
            .map(E3M4::to_bits)
            .collect();
        bytes.extend_from_slice(&scale.recip().to_le_bytes());

        Packed(bytes)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }

    /// The E3M4s and the scale they are read times.
    pub(crate) fn parts(&self) -> (&[u8], f32) {
        parts(&self.0)
    }

    /// What is stored: the vector every reader has.
    pub(crate) fn vector(&self) -> Vec<f32> {
        unpacked(&self.0)
    }
}

/// [`Packed`]'s `bytes` as its E3M4s and scale.
fn parts(bytes: &[u8]) -> (&[u8], f32) {
    let (codes, scale) = bytes.split_at(bytes.len() - 4);
    let by = f32::from_le_bytes(
        scale.try_into().expect("four bytes"), // internal
    );

    (codes, by)
}

/// The vector of [`Packed`]'s `bytes`.
fn unpacked(bytes: &[u8]) -> Vec<f32> {
    let (codes, by) = parts(bytes);

    unpacked_by(codes, by)
}

/// The vector of a [`Packed`]'s E3M4s, `codes`, and scale, `by`: a
/// sum of 17 bits at most, so exact.
pub(crate) fn unpacked_by(
    codes: &[u8],
    by: f32,
) -> Vec<f32> {
    /// Components at a time: what the second E3M4s add needs no
    /// vector of its own.
    const STEP: usize = 64;

    let dim = codes.len() / 2;
    let (first, second) = E3M4::from_bits_of(codes).split_at(dim);
    let mut out = vec![0.0; dim];
    let mut rest = [0.0; STEP];
    for ((out, first), second) in out
        .chunks_mut(STEP)
        .zip(first.chunks(STEP))
        .zip(second.chunks(STEP))
    {
        let rest = &mut rest[..out.len()];
        E3M4::to_f32s(first, by, out);
        E3M4::to_f32s(second, by / REST, rest);
        for (x, rest) in out.iter_mut().zip(rest) {
            *x += *rest;
        }
    }

    out
}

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

    /// Entry `i`: the centroid's [`Packed`] bytes, then the list head
    /// and the chain id.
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
    ) -> Vec<f32> {
        unpacked(&self.entry(i)[..Packed::size(self.dim)])
    }

    /// The first block of entry `i`'s list,
    /// [`metapage::INVALID_BLOCK`] when it is empty.
    pub(crate) fn list_head(
        &self,
        i: usize,
    ) -> u32 {
        read_u32(self.entry(i), Packed::size(self.dim))
    }

    /// The chain id of entry `i`'s list: every page of the chain
    /// carries it.
    pub(crate) fn chain_id(
        &self,
        i: usize,
    ) -> u32 {
        read_u32(self.entry(i), Packed::size(self.dim) + 4)
    }
}

/// Directory entry bytes: the centroid's, the list head and the
/// chain id.
pub(crate) fn dir_entry(
    centroid: &Packed,
    head: u32,
    chain_id: u32,
) -> Vec<u8> {
    let mut out = centroid.bytes().to_vec();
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
    // No flags.
    body.extend_from_slice(&0u32.to_le_bytes());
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

/// Gives slot `slot` of directory page contents `contents` the list
/// head `head` and chain id `chain_id`; its centroid, of `dim`
/// dimensions, stays.
pub(crate) fn set_dir_entry_chain(
    contents: &mut [u8],
    slot: usize,
    dim: usize,
    head: u32,
    chain_id: u32,
) {
    let at = DIR_HEADER_SIZE
        + slot * dir_entry_size(dim)
        + Packed::size(dim);
    contents[at..at + 4].copy_from_slice(&head.to_le_bytes());
    contents[at + 4..at + 8].copy_from_slice(&chain_id.to_le_bytes());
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
        let a = dir_entry(&Packed::of(&[1.0, 2.0, 3.0]), 7, 11);
        let b = dir_entry(&Packed::of(&[-1.0, 0.5, 4.0]), 9, 12);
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
            assert_eq!(page.centroid(i), [-1.0, 0.5, 4.0]);
        }
    }

    /// Off, at 100 dimensions and any scale, by less than a 5,000th
    /// of a vector's length, one component far larger than the rest
    /// included, and by less than a 3,000th with an offset all share.
    /// Equal components, which all round as badly as each other, are
    /// off by less than a 2,000th.
    #[test]
    fn a_vector_is_held_to_a_small_part_of_its_length() {
        let wave = |i: usize| (i as f32 * 0.7).sin();
        let length = |x: &[f32]| -> f64 {
            x.iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let check = |x: &[f32], part: f64| {
            let packed = Packed::of(x);
            assert_eq!(packed.bytes().len(), Packed::size(x.len()));
            let got = packed.vector();
            let off: Vec<f32> =
                got.iter().zip(x).map(|(g, x)| g - x).collect();
            assert!(
                length(&off) <= length(x) / part,
                "{:?}...: {}",
                &x[..8],
                length(&off) / length(x)
            );
        };
        for scale in [1e-37f32, 1e-20, 1.0, 1e4, 1e30, 1e37] {
            for (offset, spike, part) in [
                (0.0, 1.0, 5_000.0),
                (20.0, 1.0, 3_000.0),
                (0.0, 50.0, 5_000.0),
            ] {
                let mut x: Vec<f32> = (0..100)
                    .map(|i| (offset + wave(i)) * scale)
                    .collect();
                x[7] *= spike;
                check(&x, part);
            }
        }
        for i in 0..5_000 {
            check(&[8.0 + i as f32 * 8.0 / 5_000.0; 9], 2_000.0);
        }
        assert_eq!(Packed::of(&[0.0; 9]).vector(), [0.0; 9]);
    }
}
