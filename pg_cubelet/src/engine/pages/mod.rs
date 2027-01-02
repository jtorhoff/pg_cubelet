//! On-disk layout of the engine's page kinds, shared by the writer
//! (`build/`), the rewriters (`insert.rs`, `vacuum.rs`) and the
//! reader (`scan`) so they cannot disagree about offsets. Pages are
//! fixed-layout byte regions at `PageGetContents` (no line pointers),
//! sized from `metapage::usable_page_bytes()`.
//!
//! **Centroid directory page**: a header (`next_block: u32`,
//! `n_entries: u32`, `chain_id: u32`, `flags: u32`, always 0), then
//! `n_entries` entries of `[E3M4; 2 * dim]` + `scale: f32` (the
//! centroid, [`Packed`]) + `list_head: u32` (the list's first page,
//! or [`crate::engine::metapage::INVALID_BLOCK`] when empty) +
//! `chain_id: u32` (the id every page of that chain carries).
//!
//! The directory has two levels of these pages. Its lists are in
//! groups, a chain of pages each. The **center pages**, the chain
//! the metapage names, hold an entry a group: its center, its
//! chain's first page and its chain's id. Every entry of a group is
//! a list's. A build of few lists writes one group
//! (`crate::engine::groups`), and VACUUM makes the groups anew as
//! splits crowd them (`crate::engine::regroup`).
//!
//! **List page** (one list's records, chained): a header of
//! [`LIST_HEADER_SIZE`] bytes (`next_block: u32`, `n_in_page: u32`,
//! `chain_id: u32`, `flags: u32`, `tried: u32`, `retired: u64`),
//! padding up to
//! [`CODES_OFFSET`], then arrays of `cap` (the page's capacity)
//! elements, the first `n_in_page` live:
//! ```text
//! codes   blocks(cap) * lanes * D/8 bytes   RaBitQ codes in blocks of `lanes` records (below)
//! rnorm   cap * f32                         |x - c|, the residual norm
//! dot     cap * f32                         |o'|_1 / sqrt(D), the estimator's correction factor
//! rc      cap * f32                         <x - c, c>, the centroid term of the inner-product keys
//! pb      cap * u16                         popcount of the code (the estimator's `pb`)
//! tids    cap * 6 bytes                     heap block u32 + offset u16
//! fvals   cap * i64                         filtered indexes only: the filter value (int kinds raw, text its FNV hash)
//! fnulls  cap * u8                          filtered indexes only: 1 = the filter column was NULL (then fval is 0)
//! ```
//! A block holds `lanes` records (64, 32 or 16: [`Geometry`] picks
//! the width that fits the most records) and is byte-interleaved:
//! byte `j` of record `r` of block `b` is at `codes[b * lanes * D/8 +
//! j * lanes + r]`, so one vector load reads byte `j` of every record
//! (FastScan, `kernel.rs`). The last block's dead lanes hold the zero
//! code. At [`CODES_OFFSET`] every row of a 64-lane block is one
//! cache line. Array offsets don't depend on `n_in_page`, so an
//! insert writes its slots in place and WAL logs only those bytes.
//!
//! The chain id ties a page to the directory entry it was written
//! for: a split or a rewrite (`engine::split`) retires whole chains
//! and VACUUM reuses their pages, so a reader holding an older
//! directory checks it to tell its list's page from a reused one;
//! [`NO_CHAIN`], 0, is no chain's. Directory pages keep theirs and
//! their flags at the same offsets, the ids from the same sequence.
//! `flags` ([`PageFlags`]) holds `SEALED` (a split or a rewrite
//! retired the chain, or was about to: inserts look at the
//! metapage's generation) and `FREE` (a reusable page, in the free
//! space map). `retired`, on a sealed tail, is the next full
//! transaction id when the chain was retired, 0 before: its pages
//! wait for every older snapshot. A head's `tried` is the rows of
//! the list when a split of it last came to nothing. A rewrite in
//! place keeps the three ([`ListBody::finish_rewrite`]).
//!
//! The filter value sits beside the code, not in a sidecar, so mode H
//! can skip records before scoring and mode L can collect TIDs
//! without touching the heap. Unfiltered pages carry neither filter
//! array.

#![forbid(unsafe_code)]

use std::borrow::Cow;

use super::{
    metapage::{self, Format},
    rotation::padded_dim,
};

mod dir;
mod list;

pub(crate) use dir::{
    DirPage, Packed, dir_entry, dir_page_body, dir_used_bytes,
    put_dir_entry, set_dir_count, set_dir_entry_chain, set_dir_next,
    unpacked_by,
};
pub(crate) use list::{
    BlockScalars, ListBody, ListPage, ListRecord, append_in_place,
    chain_id_of, free_page_body, is_free, retire_in_place,
    retired_of, seal_in_place, set_tried_in_place,
};

// next_block: u32, n_entries: u32, chain_id: u32, flags: u32
pub(crate) const DIR_HEADER_SIZE: usize = 16;
// next_block: u32, n_in_page: u32, chain_id: u32, flags: u32,
// tried: u32, retired: u64
pub(crate) const LIST_HEADER_SIZE: usize = 28;
/// Where a list or directory page's chain id sits in its header.
pub(crate) const CHAIN_ID_OFFSET: usize = 8;
/// Where a list or directory page's flags sit in its header.
pub(crate) const FLAGS_OFFSET: usize = 12;
const _: () = assert!(FLAGS_OFFSET + 4 <= DIR_HEADER_SIZE);
/// Where a chain's head keeps the rows its list had when a split of
/// it last came to nothing (`engine::split`), 0 for none.
pub(crate) const TRIED_OFFSET: usize = 16;
/// Where a sealed tail keeps the stamp of its chain's retirement
/// (`engine::split`, "Page reuse"), 0 for none.
pub(crate) const RETIRED_OFFSET: usize = 20;
const _: () = assert!(RETIRED_OFFSET + 8 <= LIST_HEADER_SIZE);
/// The chain id of no chain: a free page's. A build numbers its
/// chains from 1.
pub(crate) const NO_CHAIN: u32 = 0;

/// `PageGetContents`'s offset in a page,
/// `MAXALIGN(sizeof(PageHeaderData))` (a test pins it).
pub(crate) const CONTENTS_OFFSET: usize = 24;
/// Where the code blocks start in the page contents: with the 24-byte
/// page header and a 64-byte aligned buffer, every 64-byte row of a
/// block is one cache line.
pub(crate) const CODES_OFFSET: usize = 40;
const _: () = assert!(
    CODES_OFFSET >= LIST_HEADER_SIZE
        && (CONTENTS_OFFSET + CODES_OFFSET).is_multiple_of(64)
);

/// One TID: `block: u32` + `offset: u16`.
pub(crate) const TID_SIZE: usize = 6;

/// `rnorm`, `dot` and `rc`: one little-endian `f32` each per record.
pub(crate) const SCALARS_PER_RECORD: usize = 3;
pub(crate) const SCALAR_SIZE: usize = 4;

/// One stored filter value: `i64`, little-endian (int kinds
/// sign-extended, text its [`super::filter::fnv1a64`] hash).
pub(crate) const FILTER_VALUE_SIZE: usize = 8;
/// One per-record filter NULL flag (`1` = NULL).
pub(crate) const FILTER_FLAG_SIZE: usize = 1;
/// `pb`: one little-endian `u16` per record, the popcount of its
/// code.
pub(crate) const PB_SIZE: usize = 2;

/// Record counts of a page block, widest first (the order breaks
/// ties).
const BLOCK_LANES: [usize; 3] = [64, 32, 16];
// A block's results fit their arrays, and its filter mask a `u64`.
const _: () = assert!(
    BLOCK_LANES[0] <= crate::engine::kernel::BLOCK_MAX_LANES
        && crate::engine::kernel::BLOCK_MAX_LANES <= 64
);

/// `D`, the code width in bits: the column dimension padded up to a
/// multiple of 64 and to at least 256.
pub(crate) fn code_bits(dim: usize) -> usize {
    padded_dim(dim)
}

/// Bytes of one stored code, `D / 8` (a multiple of 8).
pub(crate) fn code_bytes(dim: usize) -> usize {
    padded_dim(dim) / 8
}

pub(crate) fn dir_entry_size(dim: usize) -> usize {
    Packed::size(dim) + 4 + 4 // centroid + list_head + chain_id
}

pub(crate) fn dir_entries_per_page(dim: usize) -> usize {
    (metapage::usable_page_bytes() - DIR_HEADER_SIZE)
        / dir_entry_size(dim)
}

/// The largest dimension an index takes: a list page must hold a
/// block of the fewest lanes with a filter column. A directory entry
/// is smaller. Tracks `BLCKSZ`.
pub(crate) fn max_dimension() -> usize {
    let lanes = BLOCK_LANES[BLOCK_LANES.len() - 1];
    let room = metapage::usable_page_bytes()
        - CODES_OFFSET
        - lanes * record_overhead(true);

    // A code is of whole words.
    room / lanes / 8 * 64
}

/// The pages of a chain of `n_entries` directory entries,
/// `ceil(n_entries / dir_entries_per_page(dim))`, at least 1.
pub(crate) fn dir_page_count(
    n_entries: usize,
    dim: usize,
) -> usize {
    dir_page_count_within(
        n_entries,
        dim,
        metapage::usable_page_bytes(),
    )
}

/// [`dir_page_count`] for pages of `usable` bytes: no Postgres, for
/// the planner's cost math.
pub(crate) fn dir_page_count_within(
    n_entries: usize,
    dim: usize,
    usable: usize,
) -> usize {
    let per_page = (usable - DIR_HEADER_SIZE) / dir_entry_size(dim);

    n_entries.div_ceil(per_page).max(1)
}

/// Bytes a record takes outside its code: three scalars, `pb`, the
/// TID and the filter pair.
pub(crate) fn record_overhead(has_filter: bool) -> usize {
    let filter = if has_filter {
        FILTER_VALUE_SIZE + FILTER_FLAG_SIZE
    } else {
        0
    };

    SCALARS_PER_RECORD * SCALAR_SIZE + PB_SIZE + TID_SIZE + filter
}

/// Most records a `Format::V3` page of `usable` bytes holds with
/// blocks of `lanes` records (0 when not even one fits).
fn capacity_with(
    lanes: usize,
    code_bytes: usize,
    has_filter: bool,
    usable: usize,
) -> usize {
    let (per, block) = (
        record_overhead(has_filter),
        lanes.saturating_mul(code_bytes),
    );
    let Some(room) = usable.checked_sub(CODES_OFFSET) else {
        return 0;
    };
    let mut best = 0;
    for blocks in 1..=room / block.max(1) {
        let Some(left) = room.checked_sub(blocks * block) else {
            break;
        };
        let n = (left / per).min(blocks * lanes);
        if n <= (blocks - 1) * lanes {
            break;
        }
        best = best.max(n);
    }

    best
}

/// The block width and record capacity of one index's list pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Geometry {
    /// The index's format: [`layout`](Self::layout) lays its pages
    /// out.
    pub(crate) format: Format,
    pub(crate) code_bytes: usize,
    pub(crate) has_filter: bool,
    /// Records per block: the widest of 64, 32 and 16 that fits the
    /// most records on a page.
    pub(crate) lanes: usize,
    /// Records per page.
    pub(crate) capacity: usize,
}

impl Geometry {
    pub(crate) fn new(
        format: Format,
        code_bytes: usize,
        has_filter: bool,
    ) -> Geometry {
        Geometry::within(
            format,
            code_bytes,
            has_filter,
            metapage::usable_page_bytes(),
        )
    }

    /// [`new`](Self::new) for a code width a page can hold: whole
    /// words, at least one.
    pub(crate) fn checked(
        format: Format,
        code_bytes: usize,
        has_filter: bool,
    ) -> Result<Geometry, String> {
        if code_bytes == 0
            || !code_bytes.is_multiple_of(8)
            || code_bytes > metapage::usable_page_bytes()
        {
            return Err(format!(
                "code width of {code_bytes} bytes is not a whole \
                 number of words that fits a page"
            ));
        }

        Ok(Geometry::new(format, code_bytes, has_filter))
    }

    /// For a page of `usable` contents bytes. A new format's arm
    /// sizes its pages here; [`layout`](Self::layout) lays them
    /// out.
    pub(crate) fn within(
        format: Format,
        code_bytes: usize,
        has_filter: bool,
        usable: usize,
    ) -> Geometry {
        let capacity_of = match format {
            Format::V3 => capacity_with,
        };
        let mut best = Geometry {
            format,
            code_bytes,
            has_filter,
            lanes: BLOCK_LANES[BLOCK_LANES.len() - 1],
            capacity: 0,
        };
        for lanes in BLOCK_LANES {
            let capacity =
                capacity_of(lanes, code_bytes, has_filter, usable);
            if capacity > best.capacity {
                best = Geometry {
                    lanes,
                    capacity,
                    ..best
                };
            }
        }

        best
    }

    /// Bytes of one block's codes.
    pub(crate) fn block_bytes(&self) -> usize {
        self.lanes * self.code_bytes
    }

    pub(crate) fn blocks(
        &self,
        n: usize,
    ) -> usize {
        n.div_ceil(self.lanes)
    }

    /// Byte offsets of the arrays of a page holding `n` records. Each
    /// array has room for a full page's records, so its offsets
    /// do not depend on `n` up to the capacity: an append writes one
    /// slot of each in place ([`append_in_place`]) rather than
    /// shifting them all.
    ///
    /// One of the two matches on the format in list page code (the
    /// other is [`within`](Self::within)'s): a new format's arm
    /// lays its pages out here.
    pub(crate) fn layout(
        &self,
        n: usize,
    ) -> ListLayout {
        match self.format {
            Format::V3 => self.layout_v3(n),
        }
    }

    fn layout_v3(
        &self,
        n: usize,
    ) -> ListLayout {
        let slots = n.max(self.capacity);
        let codes_off = CODES_OFFSET;
        let rnorm_off =
            codes_off + self.blocks(slots) * self.block_bytes();
        let dot_off = rnorm_off + slots * SCALAR_SIZE;
        let rc_off = dot_off + slots * SCALAR_SIZE;
        let pb_off = rc_off + slots * SCALAR_SIZE;
        let tids_off = pb_off + slots * PB_SIZE;
        let fvals_off = tids_off + slots * TID_SIZE;
        let fnulls_off = fvals_off + slots * FILTER_VALUE_SIZE;
        let end = if n == 0 {
            LIST_HEADER_SIZE
        } else if self.has_filter {
            fnulls_off + slots * FILTER_FLAG_SIZE
        } else {
            fvals_off
        };

        ListLayout {
            codes_off,
            rnorm_off,
            dot_off,
            rc_off,
            pb_off,
            tids_off,
            fvals_off,
            fnulls_off,
            end,
        }
    }
}

/// Records per list page of an index with these codes.
pub(crate) fn list_entries_per_page(
    format: Format,
    code_bytes: usize,
    has_filter: bool,
) -> usize {
    Geometry::new(format, code_bytes, has_filter).capacity
}

/// List pages for `count` records; 0 for an empty list, whose head is
/// [`metapage::INVALID_BLOCK`].
pub(crate) fn list_page_count(
    count: usize,
    format: Format,
    code_bytes: usize,
    has_filter: bool,
) -> usize {
    if count == 0 {
        0
    } else {
        count.div_ceil(list_entries_per_page(
            format, code_bytes, has_filter,
        ))
    }
}

/// Byte offsets of a list page's arrays, relative to
/// `PageGetContents`. The filter offsets are backed by bytes only on
/// a filtered index; `end` is past the last array that exists.
pub(crate) struct ListLayout {
    pub(crate) codes_off: usize,
    pub(crate) rnorm_off: usize,
    pub(crate) dot_off: usize,
    pub(crate) rc_off: usize,
    pub(crate) pb_off: usize,
    pub(crate) tids_off: usize,
    pub(crate) fvals_off: usize,
    pub(crate) fnulls_off: usize,
    pub(crate) end: usize,
}

// test seams
#[cfg_attr(not(any(test, feature = "pg_test")), allow(dead_code))]
pub(crate) fn list_layout(
    n_in_page: usize,
    format: Format,
    code_bytes: usize,
    has_filter: bool,
) -> ListLayout {
    Geometry::new(format, code_bytes, has_filter).layout(n_in_page)
}

/// `buf[off..off + len]`, or why not.
fn region(
    buf: &[u8],
    off: usize,
    len: usize,
) -> Result<&[u8], String> {
    off.checked_add(len)
        .and_then(|end| buf.get(off..end))
        .ok_or_else(|| {
            format!(
                "array of {len} bytes at offset {off} runs past the \
                 page"
            )
        })
}

pub(crate) fn read_u32(
    buf: &[u8],
    offset: usize,
) -> u32 {
    u32::from_le_bytes(
        buf[offset..offset + 4]
            .try_into()
            .expect("pg_cubelet: page read out of bounds"),
    )
}

pub(crate) fn read_u16(
    buf: &[u8],
    offset: usize,
) -> u16 {
    u16::from_le_bytes(
        buf[offset..offset + 2]
            .try_into()
            .expect("pg_cubelet: page read out of bounds"),
    )
}

pub(crate) fn read_f32(
    buf: &[u8],
    offset: usize,
) -> f32 {
    f32::from_le_bytes(
        buf[offset..offset + 4]
            .try_into()
            .expect("pg_cubelet: page read out of bounds"),
    )
}

pub(crate) fn read_i64(
    buf: &[u8],
    offset: usize,
) -> i64 {
    i64::from_le_bytes(
        buf[offset..offset + 8]
            .try_into()
            .expect("pg_cubelet: page read out of bounds"),
    )
}

pub(crate) fn read_u64(
    buf: &[u8],
    offset: usize,
) -> u64 {
    u64::from_le_bytes(
        buf[offset..offset + 8]
            .try_into()
            .expect("pg_cubelet: page read out of bounds"),
    )
}

#[cfg(test)]
mod tests;
