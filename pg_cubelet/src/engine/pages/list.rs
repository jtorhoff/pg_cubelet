//! List pages: [`ListBody`] writes one, [`append_in_place`] adds a
//! record to one, [`ListPage`] reads one. Layout in the parent
//! module's docs.

use super::*;
use crate::engine::kernel::BLOCK_MAX_LANES;

/// One stored record, as the writers take it and [`ListPage::record`]
/// hands it back.
pub(crate) struct ListRecord<'a> {
    /// `code_bytes` bytes: the code's `D / 64` words, little-endian.
    pub(crate) code: Cow<'a, [u8]>,
    pub(crate) rnorm: f32,
    pub(crate) dot: f32,
    pub(crate) rc: f32,
    /// Heap `(block, offset)`.
    pub(crate) tid: (u32, u16),
    /// `0` and `false` on an unfiltered index.
    pub(crate) fval: i64,
    pub(crate) fnull: bool,
}

/// A list page's body under construction. The one writer for build,
/// insert and VACUUM, so the layout has a single implementation.
#[derive(Clone)]
pub(crate) struct ListBody {
    geo: Geometry,
    n: u32,
    codes: Vec<u8>,
    rnorm: Vec<u8>,
    dot: Vec<u8>,
    rc: Vec<u8>,
    pb: Vec<u8>,
    tids: Vec<u8>,
    fvals: Vec<u8>,
    fnulls: Vec<u8>,
}

impl ListBody {
    /// A page of `geo`'s index for `records` records.
    pub(crate) fn with_capacity(
        geo: &Geometry,
        records: usize,
    ) -> ListBody {
        let geo = *geo;
        let (filter_values, filter_flags) = if geo.has_filter {
            (records, records)
        } else {
            (0, 0)
        };

        ListBody {
            geo,
            n: 0,
            codes: Vec::with_capacity(
                geo.blocks(records) * geo.block_bytes(),
            ),
            rnorm: Vec::with_capacity(records * SCALAR_SIZE),
            dot: Vec::with_capacity(records * SCALAR_SIZE),
            rc: Vec::with_capacity(records * SCALAR_SIZE),
            pb: Vec::with_capacity(records * PB_SIZE),
            tids: Vec::with_capacity(records * TID_SIZE),
            fvals: Vec::with_capacity(
                filter_values * FILTER_VALUE_SIZE,
            ),
            fnulls: Vec::with_capacity(
                filter_flags * FILTER_FLAG_SIZE,
            ),
        }
    }

    pub(crate) fn push(
        &mut self,
        r: &ListRecord<'_>,
    ) {
        let (lanes, code_bytes) =
            (self.geo.lanes, self.geo.code_bytes);
        assert_eq!(
            r.code.len(),
            code_bytes,
            "pg_cubelet: record code width"
        );
        let lane = self.n as usize % lanes;
        if lane == 0 {
            self.codes
                .resize(self.codes.len() + self.geo.block_bytes(), 0);
        }
        let block_start = self.codes.len() - self.geo.block_bytes();
        for (j, byte) in r.code.iter().enumerate() {
            self.codes[block_start + j * lanes + lane] = *byte;
        }
        self.n += 1;
        self.rnorm.extend_from_slice(&r.rnorm.to_le_bytes());
        self.dot.extend_from_slice(&r.dot.to_le_bytes());
        self.rc.extend_from_slice(&r.rc.to_le_bytes());
        self.pb.extend_from_slice(&popcount(&r.code).to_le_bytes());
        self.tids.extend_from_slice(&r.tid.0.to_le_bytes());
        self.tids.extend_from_slice(&r.tid.1.to_le_bytes());

        if self.geo.has_filter {
            self.fvals.extend_from_slice(&r.fval.to_le_bytes());
            self.fnulls.push(r.fnull as u8);
        }
    }

    /// [`finish`](Self::finish) for a page that replaces `old` where
    /// it is: `old`'s links, chain id, flags, `tried` and `retired`.
    pub(crate) fn finish_rewrite(
        self,
        old: &ListPage<'_>,
    ) -> Vec<u8> {
        let mut body = self.finish(old.next_block, old.chain_id);
        set_flags_in_place(&mut body, old.flags);
        set_tried_in_place(&mut body, old.tried);
        retire_in_place(&mut body, old.retired);

        body
    }

    /// A new page's bytes to write at `PageGetContents`: the header
    /// (no flags), then each array at its offset, the unused slots
    /// zero.
    pub(crate) fn finish(
        self,
        next_block: u32,
        chain_id: u32,
    ) -> Vec<u8> {
        let l = self.geo.layout(self.n as usize);
        let mut body = vec![0; l.end];
        body[..4].copy_from_slice(&next_block.to_le_bytes());
        body[4..8].copy_from_slice(&self.n.to_le_bytes());
        body[CHAIN_ID_OFFSET..CHAIN_ID_OFFSET + 4]
            .copy_from_slice(&chain_id.to_le_bytes());
        for (off, array) in [
            (l.codes_off, &self.codes),
            (l.rnorm_off, &self.rnorm),
            (l.dot_off, &self.dot),
            (l.rc_off, &self.rc),
            (l.pb_off, &self.pb),
            (l.tids_off, &self.tids),
            (l.fvals_off, &self.fvals),
            (l.fnulls_off, &self.fnulls),
        ] {
            // Empty: an unfiltered page's filter arrays (their
            // offsets lie past its end), or any array of no records.
            if array.is_empty() {
                continue;
            }
            body[off..off + array.len()].copy_from_slice(array);
        }

        body
    }
}

/// The popcount of a code, its `pb`.
fn popcount(code: &[u8]) -> u16 {
    code.iter().map(|b| b.count_ones()).sum::<u32>() as u16
}

/// Appends `r` to the list page whose contents are `buf`, in place:
/// slot `n` of each array and the header's count, nothing else, so a
/// generic WAL delta logs about a record's worth of bytes. The
/// page must hold at least one record (its arrays are laid out) and
/// have room for one more.
pub(crate) fn append_in_place(
    buf: &mut [u8],
    geo: &Geometry,
    r: &ListRecord<'_>,
) -> Result<(), String> {
    let n = read_u32(buf, 4) as usize;
    if n == 0 || n >= geo.capacity {
        return Err(format!(
            "append to a page of {n} records (capacity {})",
            geo.capacity
        ));
    }
    if r.code.len() != geo.code_bytes {
        return Err(format!(
            "a {}-byte code on a {}-byte page",
            r.code.len(),
            geo.code_bytes
        ));
    }
    let l = geo.layout(n + 1);
    if l.end > buf.len() {
        return Err(format!(
            "a {}-byte page holds no {}-byte layout",
            buf.len(),
            l.end
        ));
    }
    let (lanes, block) =
        (geo.lanes, l.codes_off + n / geo.lanes * geo.block_bytes());
    for (j, byte) in r.code.iter().enumerate() {
        buf[block + j * lanes + n % lanes] = *byte;
    }
    let mut put = |off: usize, bytes: &[u8]| {
        buf[off..off + bytes.len()].copy_from_slice(bytes)
    };
    put(l.rnorm_off + n * SCALAR_SIZE, &r.rnorm.to_le_bytes());
    put(l.dot_off + n * SCALAR_SIZE, &r.dot.to_le_bytes());
    put(l.rc_off + n * SCALAR_SIZE, &r.rc.to_le_bytes());
    put(l.pb_off + n * PB_SIZE, &popcount(&r.code).to_le_bytes());
    put(l.tids_off + n * TID_SIZE, &r.tid.0.to_le_bytes());
    put(l.tids_off + n * TID_SIZE + 4, &r.tid.1.to_le_bytes());
    if geo.has_filter {
        put(
            l.fvals_off + n * FILTER_VALUE_SIZE,
            &r.fval.to_le_bytes(),
        );
        put(l.fnulls_off + n * FILTER_FLAG_SIZE, &[r.fnull as u8]);
    }
    put(4, &((n + 1) as u32).to_le_bytes());

    Ok(())
}

/// A list page's header flags (`pages` module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PageFlags(u32);

impl PageFlags {
    /// A split or a rewrite retired the chain, or is about to: an
    /// insert appends only if the metapage's generation has not
    /// moved.
    const SEALED: u32 = 1;
    /// The page belongs to no chain and waits for reuse.
    const FREE: u32 = 2;
}

/// Sets `flags` in the header of the list page whose contents are
/// `buf`, in place.
fn set_flags_in_place(
    buf: &mut [u8],
    flags: PageFlags,
) {
    buf[FLAGS_OFFSET..FLAGS_OFFSET + 4]
        .copy_from_slice(&flags.0.to_le_bytes());
}

/// Seals the list page whose contents are `buf`, in place.
pub(crate) fn seal_in_place(buf: &mut [u8]) {
    let flags = read_u32(buf, FLAGS_OFFSET) | PageFlags::SEALED;
    set_flags_in_place(buf, PageFlags(flags));
}

/// Sets a head's `tried` (`pages` module docs) in place.
pub(crate) fn set_tried_in_place(
    buf: &mut [u8],
    rows: u32,
) {
    buf[TRIED_OFFSET..TRIED_OFFSET + 4]
        .copy_from_slice(&rows.to_le_bytes());
}

/// Sets a sealed tail's `retired` (`pages` module docs) in place.
pub(crate) fn retire_in_place(
    buf: &mut [u8],
    stamp: u64,
) {
    buf[RETIRED_OFFSET..RETIRED_OFFSET + 8]
        .copy_from_slice(&stamp.to_le_bytes());
}

/// The `retired` of the page whose contents are `buf`, a list's or a
/// directory's, if it is sealed.
pub(crate) fn retired_of(buf: &[u8]) -> Option<u64> {
    let header = buf.get(..LIST_HEADER_SIZE)?;
    if read_u32(header, FLAGS_OFFSET) & PageFlags::SEALED == 0 {
        return None;
    }

    header[RETIRED_OFFSET..]
        .first_chunk()
        .map(|stamp| u64::from_le_bytes(*stamp))
}

/// The chain id in the header of the list or directory page whose
/// contents are `buf`, at one offset in both: a reader checks it
/// before it parses the page, so a reused one is not taken for its
/// chain's.
pub(crate) fn chain_id_of(buf: &[u8]) -> Option<u32> {
    (buf.len() >= LIST_HEADER_SIZE)
        .then(|| read_u32(buf, CHAIN_ID_OFFSET))
}

impl ListPage<'_> {
    pub(crate) fn sealed(&self) -> bool {
        self.flags.0 & PageFlags::SEALED != 0
    }
}

/// Whether the page whose used contents (up to `pd_lower`) are
/// `used` is a page VACUUM freed: exactly [`free_page_body`]. A free
/// space map entry can outlive a crash, so a page is taken only on
/// this signature, which no directory page (at least one entry) and
/// no list page of a chain (its id) matches.
pub(crate) fn is_free(used: &[u8]) -> bool {
    used == free_page_body()
}

/// The body VACUUM writes over a page it frees: an empty list page
/// of [`NO_CHAIN`], flagged free.
pub(crate) fn free_page_body() -> Vec<u8> {
    let mut body = vec![0; LIST_HEADER_SIZE];
    body[..4].copy_from_slice(&metapage::INVALID_BLOCK.to_le_bytes());
    set_flags_in_place(&mut body, PageFlags(PageFlags::FREE));

    body
}

/// The scalars of one block, copied out of the page as native values.
pub(crate) struct BlockScalars {
    pub(crate) rnorm: [f32; BLOCK_MAX_LANES],
    pub(crate) dot: [f32; BLOCK_MAX_LANES],
    pub(crate) rc: [f32; BLOCK_MAX_LANES],
    pub(crate) pb: [u16; BLOCK_MAX_LANES],
}

impl BlockScalars {
    pub(crate) fn new() -> BlockScalars {
        BlockScalars {
            rnorm: [0.0; BLOCK_MAX_LANES],
            dot: [0.0; BLOCK_MAX_LANES],
            rc: [0.0; BLOCK_MAX_LANES],
            pb: [0; BLOCK_MAX_LANES],
        }
    }
}

/// A list page's contents, bounds-checked once by [`ListPage::parse`]
/// so a corrupt header cannot send a reader past the buffer.
pub(crate) struct ListPage<'a> {
    pub(crate) next_block: u32,
    pub(crate) n: usize,
    /// The chain the page was written for (module docs).
    pub(crate) chain_id: u32,
    flags: PageFlags,
    /// On a head: the rows when a split last came to nothing.
    pub(crate) tried: u32,
    /// On a sealed tail: the stamp of the chain's retirement.
    retired: u64,
    geo: Geometry,
    codes: &'a [u8],
    rnorm: &'a [u8],
    dot: &'a [u8],
    rc: &'a [u8],
    pb: &'a [u8],
    tids: &'a [u8],
    fvals: &'a [u8],
    fnulls: &'a [u8],
}

impl<'a> ListPage<'a> {
    /// `buf` is the page's contents (`usable_page_bytes()` long);
    /// `code_bytes` is `D / 8`.
    pub(crate) fn parse(
        buf: &'a [u8],
        format: Format,
        code_bytes: usize,
        has_filter: bool,
    ) -> Result<ListPage<'a>, String> {
        if buf.len() < LIST_HEADER_SIZE {
            return Err(format!(
                "a {}-byte page has no list header",
                buf.len()
            ));
        }
        if code_bytes > buf.len() {
            return Err(format!(
                "code width of {code_bytes} bytes is not a whole \
                 number of words that fits a page"
            ));
        }

        ListPage::parse_with(
            buf,
            &Geometry::checked(format, code_bytes, has_filter)?,
        )
    }

    /// [`parse`](Self::parse) with the index's [`Geometry`], worked
    /// out once (every page of a scan has the same).
    pub(crate) fn parse_with(
        buf: &'a [u8],
        geo: &Geometry,
    ) -> Result<ListPage<'a>, String> {
        let (geo, has_filter) = (*geo, geo.has_filter);
        if buf.len() < LIST_HEADER_SIZE {
            return Err(format!(
                "a {}-byte page has no list header",
                buf.len()
            ));
        }
        let next_block = read_u32(buf, 0);
        let n = read_u32(buf, 4) as usize;
        let chain_id = read_u32(buf, CHAIN_ID_OFFSET);
        let flags = PageFlags(read_u32(buf, FLAGS_OFFSET));
        let tried = read_u32(buf, TRIED_OFFSET);
        let retired = retired_of(buf).unwrap_or(0);
        if n > geo.capacity {
            return Err(format!(
                "n_in_page {n} exceeds this page's capacity {}",
                geo.capacity
            ));
        }
        if n == 0 {
            return Ok(ListPage {
                next_block,
                n,
                chain_id,
                flags,
                tried,
                retired,
                geo,
                codes: &[],
                rnorm: &[],
                dot: &[],
                rc: &[],
                pb: &[],
                tids: &[],
                fvals: &[],
                fnulls: &[],
            });
        }
        let layout = geo.layout(n);
        // The filter arrays exist on a filtered index's pages only:
        // their offsets mean nothing (and may lie past the
        // page) on an unfiltered one.
        let (fvals, fnulls): (&[u8], &[u8]) = if has_filter {
            (
                region(buf, layout.fvals_off, n * FILTER_VALUE_SIZE)?,
                region(buf, layout.fnulls_off, n * FILTER_FLAG_SIZE)?,
            )
        } else {
            (&[], &[])
        };

        Ok(ListPage {
            next_block,
            n,
            chain_id,
            flags,
            tried,
            retired,
            geo,
            codes: region(
                buf,
                layout.codes_off,
                geo.blocks(n) * geo.block_bytes(),
            )?,
            rnorm: region(buf, layout.rnorm_off, n * SCALAR_SIZE)?,
            dot: region(buf, layout.dot_off, n * SCALAR_SIZE)?,
            rc: region(buf, layout.rc_off, n * SCALAR_SIZE)?,
            pb: region(buf, layout.pb_off, n * PB_SIZE)?,
            tids: region(buf, layout.tids_off, n * TID_SIZE)?,
            fvals,
            fnulls,
        })
    }

    /// Records per block.
    pub(crate) fn lanes(&self) -> usize {
        self.geo.lanes
    }

    pub(crate) fn n_blocks(&self) -> usize {
        self.geo.blocks(self.n)
    }

    /// Live records of block `b`: all `lanes` but the last block's
    /// remainder.
    pub(crate) fn block_live(
        &self,
        b: usize,
    ) -> usize {
        self.n
            .saturating_sub(b * self.geo.lanes)
            .min(self.geo.lanes)
    }

    /// The interleaved codes of block `b`: `D / 8` rows of `lanes`
    /// bytes (borrowed from the page).
    pub(crate) fn block_rows(
        &self,
        b: usize,
    ) -> &'a [u8] {
        let size = self.geo.block_bytes();

        &self.codes[b * size..(b + 1) * size]
    }

    /// The scalars of the live records of block `b` into
    /// `out[..live]`.
    pub(crate) fn block_scalars(
        &self,
        b: usize,
        out: &mut BlockScalars,
    ) {
        let (first, live) = (b * self.geo.lanes, self.block_live(b));
        for (dst, src) in [
            (&mut out.rnorm, self.rnorm),
            (&mut out.dot, self.dot),
            (&mut out.rc, self.rc),
        ] {
            let bytes = &src
                [first * SCALAR_SIZE..(first + live) * SCALAR_SIZE];
            for (d, s) in dst.iter_mut().zip(bytes.as_chunks::<4>().0)
            {
                *d = f32::from_le_bytes(*s);
            }
        }
        let bytes =
            &self.pb[first * PB_SIZE..(first + live) * PB_SIZE];

        for (d, s) in out.pb.iter_mut().zip(bytes.as_chunks::<2>().0)
        {
            *d = u16::from_le_bytes(*s);
        }
    }

    /// Bit `r` of the result: record `b * lanes + r` has a filter
    /// value within `lo..=hi` (a NULL never matches). Only on a
    /// filtered index's page.
    pub(crate) fn block_filter_mask(
        &self,
        b: usize,
        lo: i64,
        hi: i64,
    ) -> u64 {
        let first = b * self.geo.lanes;

        (0..self.block_live(b)).fold(0u64, |mask, r| {
            let i = first + r;
            let v = self.fval(i);
            mask | u64::from(!self.fnull(i) && lo <= v && v <= hi)
                << r
        })
    }

    pub(crate) fn rnorm(
        &self,
        i: usize,
    ) -> f32 {
        scalar_at(self.rnorm, i)
    }

    pub(crate) fn dot(
        &self,
        i: usize,
    ) -> f32 {
        scalar_at(self.dot, i)
    }

    pub(crate) fn rc(
        &self,
        i: usize,
    ) -> f32 {
        scalar_at(self.rc, i)
    }

    // tests; the scan reads `pb` per block
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn pb(
        &self,
        i: usize,
    ) -> u16 {
        read_u16(self.pb, i * PB_SIZE)
    }

    pub(crate) fn tid(
        &self,
        i: usize,
    ) -> (u32, u16) {
        let at = i * TID_SIZE;

        (read_u32(self.tids, at), read_u16(self.tids, at + 4))
    }

    /// The stored filter value of record `i`; only on a filtered
    /// index's page.
    pub(crate) fn fval(
        &self,
        i: usize,
    ) -> i64 {
        read_i64(self.fvals, i * FILTER_VALUE_SIZE)
    }

    /// Whether record `i`'s filter column was NULL; only on a
    /// filtered index's page.
    pub(crate) fn fnull(
        &self,
        i: usize,
    ) -> bool {
        self.fnulls[i] != 0
    }

    /// Record `i`'s code as `D / 8` bytes (gathered from its block).
    pub(crate) fn code(
        &self,
        i: usize,
    ) -> Vec<u8> {
        let (lanes, code_bytes) =
            (self.geo.lanes, self.geo.code_bytes);
        let (block, lane) = (i / lanes, i % lanes);
        let rows = self.block_rows(block);

        (0..code_bytes).map(|j| rows[j * lanes + lane]).collect()
    }

    /// Record `i` whole, to copy it into a [`ListBody`].
    pub(crate) fn record(
        &self,
        i: usize,
    ) -> ListRecord<'a> {
        ListRecord {
            code: Cow::Owned(self.code(i)),
            rnorm: self.rnorm(i),
            dot: self.dot(i),
            rc: self.rc(i),
            tid: self.tid(i),
            fval: if self.geo.has_filter {
                self.fval(i)
            } else {
                0
            },
            fnull: self.geo.has_filter && self.fnull(i),
        }
    }
}

fn scalar_at(
    array: &[u8],
    i: usize,
) -> f32 {
    read_f32(array, i * SCALAR_SIZE)
}
