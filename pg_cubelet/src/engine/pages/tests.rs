use super::*;
use crate::engine::testkit::Rng;
use std::panic::{AssertUnwindSafe, catch_unwind};

const CONTENTS: usize = size_of::<pgrx::pg_sys::PageHeaderData>();
const USABLE: usize = 8168;

#[test]
fn dir_page_count_matches_naive_division() {
    let per_page = dir_entries_per_page(8);
    assert!(per_page > 0);
    assert_eq!(dir_page_count(0, 8), 1);
    assert_eq!(dir_page_count(per_page, 8), 1);
    assert_eq!(dir_page_count(per_page + 1, 8), 2);
    assert_eq!(dir_page_count(10 * per_page, 8), 10);
}

/// Pages of `usable` bytes: a 16-byte header, then entries of two
/// bytes a dimension, a scale, a list head and a chain id. At 8
/// dimensions an entry is 28 bytes, so 100 bytes hold 3 and 99 hold
/// 2.
#[test]
fn dir_page_count_within_counts_whole_entries_after_the_header() {
    for (n_lists, usable, pages) in [
        (0, 100, 1),
        (1, 100, 1),
        (3, 100, 1),
        (4, 100, 2),
        (6, 100, 2),
        (3, 99, 2),
        (1, 44, 1),
        (2, 44, 2),
    ] {
        assert_eq!(
            dir_page_count_within(n_lists, 8, usable),
            pages,
            "{n_lists} lists in {usable} bytes"
        );
    }
    // 8,168 bytes: five 768-d entries a page.
    assert_eq!(dir_page_count_within(1000, 768, USABLE), 200);
}

#[test]
fn list_page_count_zero_for_empty_list() {
    assert_eq!(list_page_count(0, Format::CURRENT, 64, false), 0);
    assert_eq!(list_page_count(0, Format::CURRENT, 64, true), 0);
}

#[test]
fn a_record_costs_its_code_and_20_bytes_29_with_a_filter() {
    assert_eq!(record_overhead(false), 12 + 2 + 6);
    assert_eq!(record_overhead(true), record_overhead(false) + 8 + 1);
    assert_eq!(metapage::usable_page_bytes(), USABLE);
}

#[test]
fn the_code_is_the_padded_dimension() {
    for (dim, bits) in [
        (1, 256),
        (8, 256),
        (24, 256),
        (64, 256),
        (65, 256),
        (100, 256),
        (256, 256),
        (257, 320),
        (768, 768),
    ] {
        assert_eq!(code_bits(dim), bits, "d = {dim}");
        assert_eq!(code_bytes(dim), bits / 8, "d = {dim}");
    }
}

/// The largest `n` whose arrays fit `usable` bytes, found by
/// trying every `n` against the layout arithmetic written out
/// (blocks of `lanes` records of `code_bytes` rows, then the
/// arrays).
fn brute_capacity(
    lanes: usize,
    code_bytes: usize,
    has_filter: bool,
    usable: usize,
) -> usize {
    let per = 12
        + 2
        + 6
        + if has_filter {
            9
        } else {
            0
        };

    (0..=usable)
        .rev()
        .find(|&n| {
            n == 0
                || 40
                    + n.div_ceil(lanes) * lanes * code_bytes
                    + n * per
                    <= usable
        })
        .unwrap_or(0)
}

#[test]
fn the_block_width_is_the_one_that_fits_the_most_records_the_wider_on_a_tie()
 {
    for dim in (256..=2048usize).step_by(64) {
        for has_filter in [false, true] {
            let bytes = dim / 8;
            let caps: Vec<usize> = [64, 32, 16]
                .iter()
                .map(|&lanes| {
                    brute_capacity(lanes, bytes, has_filter, USABLE)
                })
                .collect();
            let best = *caps.iter().max().unwrap();
            let lanes = [64, 32, 16]
                [caps.iter().position(|c| *c == best).unwrap()];
            let geo =
                Geometry::new(Format::CURRENT, bytes, has_filter);
            assert_eq!(
                (geo.lanes, geo.capacity),
                (lanes, best),
                "D = {dim}, filter {has_filter}: capacities \
                 {caps:?}"
            );
        }
    }
}

#[test]
fn the_block_width_and_capacity_of_the_common_dimensions_are_pinned()
{
    for (dim, has_filter, lanes, capacity) in [
        (768, false, 64, 64),
        (768, true, 64, 64),
        (256, false, 32, 150),
        (1536, false, 32, 32),
        (1024, false, 16, 48),
        (2048, false, 16, 16),
        (832, false, 64, 64),
        (896, false, 64, 48),
    ] {
        let geo = Geometry::new(Format::CURRENT, dim / 8, has_filter);
        assert_eq!(
            (geo.lanes, geo.capacity),
            (lanes, capacity),
            "D = {dim}, filter {has_filter}"
        );
        assert_eq!(
            list_entries_per_page(
                Format::CURRENT,
                dim / 8,
                has_filter
            ),
            capacity
        );
    }
}

#[test]
fn a_block_of_64_cannot_hold_a_1024_dimensional_code_in_one_page() {
    assert_eq!(capacity_with(64, 128, false, USABLE), 0);
    assert!(Geometry::new(Format::CURRENT, 128, false).lanes < 64);
}

#[test]
fn the_code_blocks_start_on_a_cache_line_of_an_aligned_page() {
    assert_eq!(
        CONTENTS, CONTENTS_OFFSET,
        "MAXALIGN(sizeof(PageHeaderData))"
    );
    assert!((CONTENTS + CODES_OFFSET).is_multiple_of(64));

    for dim in (256..=2048usize).step_by(64) {
        let geo = Geometry::new(Format::CURRENT, dim / 8, false);
        assert!(geo.block_bytes().is_multiple_of(64), "D = {dim}");
        let layout = geo.layout(geo.capacity);
        for b in 0..geo.blocks(geo.capacity) {
            assert!(
                (CONTENTS + layout.codes_off + b * geo.block_bytes())
                    .is_multiple_of(64),
                "D = {dim}, block {b}"
            );
        }
        assert!((layout.rnorm_off + CONTENTS).is_multiple_of(4));
    }
}

#[test]
fn layout_arrays_sit_at_a_full_pages_offsets_whatever_the_count() {
    for (code_bytes, has_filter) in
        [(32, false), (96, true), (128, false), (256, true)]
    {
        let geo =
            Geometry::new(Format::CURRENT, code_bytes, has_filter);
        let counts = [
            1,
            2,
            geo.lanes - 1,
            geo.lanes,
            geo.lanes + 1,
            geo.capacity,
        ];
        for count in counts.into_iter().filter(|&n| n <= geo.capacity)
        {
            let l = geo.layout(count);
            let n = geo.capacity;
            let blocks = n.div_ceil(geo.lanes);
            assert_eq!(l.codes_off, CODES_OFFSET);
            assert_eq!(
                l.rnorm_off,
                l.codes_off + blocks * geo.lanes * code_bytes
            );
            assert_eq!(l.dot_off, l.rnorm_off + 4 * n);
            assert_eq!(l.rc_off, l.dot_off + 4 * n);
            assert_eq!(l.pb_off, l.rc_off + 4 * n);
            assert_eq!(l.tids_off, l.pb_off + 2 * n);
            assert_eq!(l.fvals_off, l.tids_off + 6 * n);
            assert_eq!(l.fnulls_off, l.fvals_off + 8 * n);
            let end = if has_filter {
                l.fnulls_off + n
            } else {
                l.tids_off + 6 * n
            };
            assert_eq!(l.end, end, "{count} records");
            assert_eq!(
                list_layout(
                    count,
                    Format::CURRENT,
                    code_bytes,
                    has_filter
                )
                .end,
                end
            );
        }
        assert_eq!(geo.layout(0).end, LIST_HEADER_SIZE);
    }
}

#[test]
fn a_full_page_fits_and_one_more_record_does_not_at_every_supported_dimension()
 {
    for dim in (256..=max_dimension()).step_by(64) {
        for has_filter in [false, true] {
            let geo =
                Geometry::new(Format::CURRENT, dim / 8, has_filter);
            assert!(
                geo.capacity >= 16,
                "D = {dim}: a block's worth must fit"
            );
            assert!(
                geo.layout(geo.capacity).end <= USABLE,
                "D = {dim}"
            );
            assert!(
                geo.layout(geo.capacity + 1).end > USABLE,
                "D = {dim}"
            );
        }
    }
    // The largest dimension is the last to fit a block and a filter.
    let max = max_dimension();
    assert_eq!((max, padded_dim(max)), (3_776, 3_776));
    let fits = |dim: usize| {
        Geometry::new(Format::CURRENT, dim / 8, true).capacity >= 16
    };
    assert!(fits(max) && !fits(max + 64));
    assert_eq!(dir_entries_per_page(max), 1);
}

#[test]
fn the_most_records_a_list_needs_pages_for_follow_the_capacity() {
    let (bytes, filter) = (code_bytes(768), false);
    let cap = list_entries_per_page(Format::CURRENT, bytes, filter);
    assert_eq!(list_page_count(1, Format::CURRENT, bytes, filter), 1);
    assert_eq!(
        list_page_count(cap, Format::CURRENT, bytes, filter),
        1
    );
    assert_eq!(
        list_page_count(cap + 1, Format::CURRENT, bytes, filter),
        2
    );
    assert_eq!(
        list_page_count(1000, Format::CURRENT, bytes, filter),
        1000_usize.div_ceil(cap)
    );
}

fn sample(
    i: usize,
    code_bytes: usize,
) -> (Vec<u8>, f32, f32, f32, (u32, u16), i64, bool) {
    let code: Vec<u8> =
        (0..code_bytes).map(|b| (i * 31 + b * 7) as u8).collect();

    (
        code,
        i as f32 + 0.5,
        1.0 / (i as f32 + 2.0),
        -(i as f32),
        (1000 + i as u32, (i % 200) as u16 + 1),
        (i as i64 - 3) * 1_000_000_007,
        i.is_multiple_of(3),
    )
}

fn record_of(
    i: usize,
    code_bytes: usize,
    has_filter: bool,
) -> ListRecord<'static> {
    let (code, rnorm, dot, rc, tid, fval, fnull) =
        sample(i, code_bytes);

    ListRecord {
        code: Cow::Owned(code),
        rnorm,
        dot,
        rc,
        tid,
        fval: if has_filter {
            fval
        } else {
            0
        },
        fnull: has_filter && fnull,
    }
}

fn body_of(
    n: usize,
    code_bytes: usize,
    has_filter: bool,
    next: u32,
) -> Vec<u8> {
    let mut body = ListBody::with_capacity(
        &Geometry::new(Format::CURRENT, code_bytes, has_filter),
        n,
    );
    for i in 0..n {
        body.push(&record_of(i, code_bytes, has_filter));
    }

    body.finish(next, 1)
}

/// A page-sized, 8-aligned buffer holding `body` at its start
/// (the contents of a page).
#[repr(align(8))]
struct Page([u8; 8192]);

fn page_with(body: &[u8]) -> Box<Page> {
    let mut page = Box::new(Page([0; 8192]));
    page.0[..body.len()].copy_from_slice(body);

    page
}

fn parse(
    page: &Page,
    code_bytes: usize,
    has_filter: bool,
) -> ListPage<'_> {
    ListPage::parse(
        &page.0[..USABLE],
        Format::CURRENT,
        code_bytes,
        has_filter,
    )
    .expect("a page this module wrote")
}

#[test]
fn an_append_in_place_writes_the_page_the_writer_would() {
    for code_bytes in [32, 96, 128, 256] {
        for has_filter in [false, true] {
            let geo = Geometry::new(
                Format::CURRENT,
                code_bytes,
                has_filter,
            );
            let mut page =
                page_with(&body_of(1, code_bytes, has_filter, 77));
            for n in 1..geo.capacity {
                append_in_place(
                    &mut page.0[..USABLE],
                    &geo,
                    &record_of(n, code_bytes, has_filter),
                )
                .expect("room for one more");
                let want = body_of(n + 1, code_bytes, has_filter, 77);
                assert_eq!(
                    &page.0[..want.len()],
                    &want[..],
                    "D/8 = {code_bytes}, n = {n}"
                );
                assert!(page.0[want.len()..].iter().all(|&b| b == 0));
            }
            let full = append_in_place(
                &mut page.0[..USABLE],
                &geo,
                &record_of(0, code_bytes, has_filter),
            );
            assert!(full.is_err(), "a full page takes no more");
            let mut empty =
                page_with(&body_of(0, code_bytes, has_filter, 77));
            let none = append_in_place(
                &mut empty.0[..USABLE],
                &geo,
                &record_of(0, code_bytes, has_filter),
            );
            assert!(
                none.is_err(),
                "an empty page has no arrays laid out"
            );
        }
    }
}

#[test]
fn a_page_round_trips_through_the_writer_and_the_reader() {
    for code_bytes in [32, 96, 128, 256] {
        for has_filter in [false, true] {
            let geo = Geometry::new(
                Format::CURRENT,
                code_bytes,
                has_filter,
            );
            let lanes = geo.lanes;
            for n in [
                0,
                1,
                lanes - 1,
                lanes,
                lanes + 1,
                2 * lanes + 3,
                geo.capacity,
            ] {
                let n = n.min(geo.capacity);
                let body = body_of(n, code_bytes, has_filter, 77);
                assert_eq!(body.len(), geo.layout(n).end, "n = {n}");
                let page = page_with(&body);
                let parsed = parse(&page, code_bytes, has_filter);
                assert_eq!((parsed.next_block, parsed.n), (77, n));
                assert_eq!(parsed.n_blocks(), n.div_ceil(lanes));
                for i in 0..n {
                    let (code, rnorm, dot, rc, tid, fval, fnull) =
                        sample(i, code_bytes);
                    let r = parsed.record(i);
                    assert_eq!(&*r.code, &code[..], "record {i}");
                    assert_eq!(
                        (r.rnorm, r.dot, r.rc, r.tid),
                        (rnorm, dot, rc, tid)
                    );
                    assert_eq!(
                        r.fval,
                        if has_filter {
                            fval
                        } else {
                            0
                        }
                    );
                    assert_eq!(r.fnull, has_filter && fnull);
                    let pb: u32 =
                        code.iter().map(|b| b.count_ones()).sum();
                    assert_eq!(u32::from(parsed.pb(i)), pb);
                }
                for b in 0..parsed.n_blocks() {
                    let (rows, live) =
                        (parsed.block_rows(b), parsed.block_live(b));
                    assert_eq!(rows.len(), code_bytes * lanes);
                    assert_eq!(live, (n - b * lanes).min(lanes));
                    for lane in 0..lanes {
                        for j in 0..code_bytes {
                            let want = if lane < live {
                                sample(b * lanes + lane, code_bytes).0
                                    [j]
                            } else {
                                0
                            };
                            assert_eq!(
                                rows[j * lanes + lane],
                                want,
                                "block {b} row {j} lane {lane}"
                            );
                        }
                    }
                    let mut scalars = BlockScalars::new();
                    parsed.block_scalars(b, &mut scalars);
                    for lane in 0..live {
                        let i = b * lanes + lane;
                        assert_eq!(
                            scalars.rnorm[lane],
                            parsed.rnorm(i)
                        );
                        assert_eq!(scalars.dot[lane], parsed.dot(i));
                        assert_eq!(scalars.rc[lane], parsed.rc(i));
                        assert_eq!(scalars.pb[lane], parsed.pb(i));
                    }
                }
            }
        }
    }
}

#[test]
fn a_small_page_has_the_documented_bytes() {
    let (code_bytes, n) = (32usize, 3usize);
    let geo = Geometry::new(Format::CURRENT, code_bytes, false);
    assert_eq!(geo.lanes, 32);
    let mut body = ListBody::with_capacity(
        &Geometry::new(Format::CURRENT, code_bytes, false),
        n,
    );
    for r in 0..n {
        body.push(&ListRecord {
            code: Cow::Owned(
                (0..code_bytes).map(|j| (r * 16 + j) as u8).collect(),
            ),
            rnorm: 1.5 + r as f32,
            dot: 0.75,
            rc: -2.0,
            tid: (0x0A0B_0C0D + r as u32, 7 + r as u16),
            fval: 0,
            fnull: false,
        });
    }
    let bytes = body.finish(0x0102_0304, 1);
    // A full page: 150 records of 20 bytes beside 5 blocks of 32
    // codes (40 + 5 * 1024 + 150 * 20 fits 8168 bytes; a
    // sixth block leaves room for 99 records, fewer than five
    // blocks hold).
    let slots = 150;
    assert_eq!(geo.capacity, slots);
    assert_eq!(bytes.len(), 40 + 5 * 32 * 32 + slots * 20);
    assert_eq!(&bytes[0..4], &0x0102_0304u32.to_le_bytes());
    assert_eq!(&bytes[4..8], &3u32.to_le_bytes());
    assert_eq!(&bytes[8..12], &1u32.to_le_bytes(), "the chain id");
    assert!(
        bytes[12..40].iter().all(|b| *b == 0),
        "no flags, and padding up to the first block"
    );
    for (r, j) in [(0, 0), (2, 5), (1, 31)] {
        assert_eq!(
            bytes[40 + j * 32 + r],
            (r * 16 + j) as u8,
            "row {j} lane {r}"
        );
    }
    assert!(
        bytes[40 + 3..40 + 32].iter().all(|b| *b == 0),
        "dead lanes of row 0 are zero"
    );
    assert!(
        bytes[40 + 32 * 32..40 + 5 * 32 * 32]
            .iter()
            .all(|b| *b == 0),
        "the unused blocks are zero"
    );
    let rnorm = 40 + 5 * 32 * 32;
    assert_eq!(&bytes[rnorm + 4..rnorm + 8], &2.5f32.to_le_bytes());
    let dot = rnorm + 4 * slots;
    assert_eq!(&bytes[dot..dot + 4], &0.75f32.to_le_bytes());
    let rc = dot + 4 * slots;
    assert_eq!(&bytes[rc + 8..rc + 12], &(-2.0f32).to_le_bytes());
    let pb = rc + 4 * slots;
    let pb0: u32 = (0..32u32).map(|j| (j as u8).count_ones()).sum();
    assert_eq!(&bytes[pb..pb + 2], &(pb0 as u16).to_le_bytes());
    let tids = pb + 2 * slots;
    assert_eq!(
        &bytes[tids + 6..tids + 10],
        &(0x0A0B_0C0D_u32 + 1).to_le_bytes()
    );
    assert_eq!(&bytes[tids + 10..tids + 12], &8u16.to_le_bytes());
    assert!(
        bytes[tids + 18..].iter().all(|b| *b == 0),
        "the unused slots are zero"
    );
    assert_eq!(bytes.len(), tids + 6 * slots);
}

/// The page image is a function of its record sequence alone:
/// rebuilding it after an append or after dropping records
/// gives the bytes of building the survivors from scratch.
#[test]
fn appending_and_compacting_give_the_bytes_of_a_fresh_build() {
    for (code_bytes, has_filter) in
        [(32, false), (96, true), (128, false)]
    {
        let geo =
            Geometry::new(Format::CURRENT, code_bytes, has_filter);
        let n = (geo.lanes + 1).min(geo.capacity - 1);
        let page = page_with(&body_of(n, code_bytes, has_filter, 5));
        let parsed = parse(&page, code_bytes, has_filter);

        let mut appended = ListBody::with_capacity(
            &Geometry::new(Format::CURRENT, code_bytes, has_filter),
            n + 1,
        );
        for i in 0..n {
            appended.push(&parsed.record(i));
        }
        appended.push(&record_of(n, code_bytes, has_filter));
        assert_eq!(
            appended.finish(5, 1),
            body_of(n + 1, code_bytes, has_filter, 5),
            "append at {n} records"
        );

        let keep: Vec<usize> =
            (0..n).filter(|i| i % 3 != 1).collect();
        let mut compacted = ListBody::with_capacity(
            &Geometry::new(Format::CURRENT, code_bytes, has_filter),
            keep.len(),
        );
        for &i in &keep {
            compacted.push(&parsed.record(i));
        }
        let mut fresh = ListBody::with_capacity(
            &Geometry::new(Format::CURRENT, code_bytes, has_filter),
            keep.len(),
        );
        for &i in &keep {
            fresh.push(&record_of(i, code_bytes, has_filter));
        }
        assert_eq!(
            compacted.finish(9, 1),
            fresh.finish(9, 1),
            "compaction of {n} records"
        );
    }
}

#[test]
fn sixty_five_and_a_thousand_records_fill_pages_and_blocks_exactly() {
    for (code_bytes, has_filter, total) in
        [(32, false, 65), (96, false, 1000), (32, true, 1000)]
    {
        let geo =
            Geometry::new(Format::CURRENT, code_bytes, has_filter);
        let pages = list_page_count(
            total,
            Format::CURRENT,
            code_bytes,
            has_filter,
        );
        let mut seen = 0usize;
        for p in 0..pages {
            let n = geo.capacity.min(total - seen);
            let mut body = ListBody::with_capacity(
                &Geometry::new(
                    Format::CURRENT,
                    code_bytes,
                    has_filter,
                ),
                n,
            );
            for i in seen..seen + n {
                body.push(&record_of(i, code_bytes, has_filter));
            }
            let page = page_with(&body.finish(p as u32 + 1, 1));
            let parsed = parse(&page, code_bytes, has_filter);
            assert_eq!(parsed.n, n);
            assert_eq!(parsed.n_blocks(), n.div_ceil(geo.lanes));
            for k in 0..n {
                assert_eq!(
                    &*parsed.record(k).code,
                    &sample(seen + k, code_bytes).0[..]
                );
            }
            seen += n;
        }
        assert_eq!(seen, total);
    }
}

#[test]
fn filter_masks_select_the_non_null_values_inside_the_range() {
    let (code_bytes, n) = (32, 40);
    let page = page_with(&body_of(n, code_bytes, true, 0));
    let parsed = parse(&page, code_bytes, true);
    let lanes = parsed.lanes();

    for (lo, hi) in
        [(i64::MIN, i64::MAX), (0, 5_000_000_000), (7, 7), (1, 0)]
    {
        for b in 0..parsed.n_blocks() {
            let mask = parsed.block_filter_mask(b, lo, hi);
            for lane in 0..lanes {
                let i = b * lanes + lane;
                let want = i < n
                    && !parsed.fnull(i)
                    && lo <= parsed.fval(i)
                    && parsed.fval(i) <= hi;
                assert_eq!(
                    mask >> lane & 1 == 1,
                    want,
                    "range {lo}..={hi}, record {i}"
                );
            }
        }
    }
}

#[test]
fn a_page_claiming_more_records_than_fit_is_refused() {
    let mut body = body_of(2, 32, false, 0);
    let capacity = Geometry::new(Format::CURRENT, 32, false).capacity;
    body[4..8].copy_from_slice(&(capacity as u32 + 1).to_le_bytes());
    let page = page_with(&body);
    let error = ListPage::parse(
        &page.0[..USABLE],
        Format::CURRENT,
        32,
        false,
    )
    .err()
    .expect("refused");
    assert!(
        error.contains("exceeds this page's capacity"),
        "{error}"
    );
    body[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let page = page_with(&body);
    assert!(
        ListPage::parse(
            &page.0[..USABLE],
            Format::CURRENT,
            32,
            false
        )
        .is_err()
    );
    body[4..8].copy_from_slice(&(capacity as u32).to_le_bytes());
    let page = page_with(&body);
    assert!(
        ListPage::parse(
            &page.0[..USABLE],
            Format::CURRENT,
            32,
            false
        )
        .is_ok()
    );
}

#[test]
fn a_code_width_that_is_not_whole_words_or_does_not_fit_is_refused() {
    let buf = [0u8; 64];
    assert!(
        ListPage::parse(&buf, Format::CURRENT, 12, false).is_err()
    );
    assert!(
        ListPage::parse(&buf, Format::CURRENT, 0, false).is_err()
    );
    assert!(
        ListPage::parse(&buf[..4], Format::CURRENT, 8, false)
            .is_err()
    );

    for width in [usize::MAX & !7, 1 << 62, 8 * 1024, USABLE + 8] {
        assert!(
            ListPage::parse(&buf, Format::CURRENT, width, true)
                .is_err(),
            "width {width}"
        );
    }
}

#[test]
fn a_buffer_shorter_than_the_arrays_it_claims_is_refused() {
    let body = body_of(100, 32, false, 0);
    let page = page_with(&body);
    // The last array a page of 100 records reads is the TIDs, 100
    // of the page's slots.
    let tids_end = Geometry::new(Format::CURRENT, 32, false)
        .layout(100)
        .tids_off
        + 100 * TID_SIZE;
    for len in [LIST_HEADER_SIZE, 40, 500, tids_end - 1] {
        assert!(
            ListPage::parse(
                &page.0[..len],
                Format::CURRENT,
                32,
                false
            )
            .is_err(),
            "a {len}-byte buffer cannot hold 100 records"
        );
    }
    assert!(
        ListPage::parse(
            &page.0[..tids_end],
            Format::CURRENT,
            32,
            false
        )
        .is_ok()
    );
}

/// Everything a reader may do with a page that parsed.
fn exercise(
    page: &ListPage<'_>,
    code_bytes: usize,
    has_filter: bool,
) {
    assert!(
        page.n
            <= Geometry::new(Format::CURRENT, code_bytes, has_filter)
                .capacity,
        "a parsed page holds no more records than a page does"
    );
    let mut scalars = BlockScalars::new();
    for b in 0..page.n_blocks() {
        assert_eq!(
            page.block_rows(b).len(),
            page.lanes() * code_bytes
        );
        assert!(page.block_live(b) <= page.lanes());
        page.block_scalars(b, &mut scalars);
        if has_filter {
            let _ = page.block_filter_mask(b, i64::MIN, i64::MAX);
        }
    }

    for i in 0..page.n {
        let (_, _, _, _, _) = (
            page.rnorm(i),
            page.dot(i),
            page.rc(i),
            page.pb(i),
            page.tid(i),
        );
        let record = page.record(i);
        assert_eq!(record.code.len(), code_bytes);
        if has_filter {
            let _ = (page.fval(i), page.fnull(i));
        }
    }
}

/// Random pages, valid pages with flipped bytes and rewritten
/// counts, and truncated buffers: the parser answers `Err` or
/// hands out slices a reader can use, and never panics or reads
/// outside.
#[test]
fn list_page_parse_survives_random_and_mutated_pages() {
    let mut rng = Rng::new(0xF022_5EED);
    let (mut parsed_ok, mut refused) = (0usize, 0usize);
    for round in 0..10_000 {
        let code_bytes =
            [8usize, 32, 96, 128, 192, 256][rng.below(6)];
        let has_filter = rng.below(2) == 1;
        let geo =
            Geometry::new(Format::CURRENT, code_bytes, has_filter);
        let mut page = Box::new(Page([0; 8192]));
        let mut len = USABLE;
        match round % 5 {
            0 => page.0[..USABLE]
                .iter_mut()
                .for_each(|b| *b = rng.u64() as u8),
            1 | 2 => {
                let n = rng.below(geo.capacity + 1);
                let body = body_of(
                    n,
                    code_bytes,
                    has_filter,
                    rng.u64() as u32,
                );
                page.0[..body.len()].copy_from_slice(&body);
                for _ in 0..=rng.below(8) {
                    let at = if round % 5 == 1 {
                        rng.below(USABLE)
                    } else {
                        rng.below(48)
                    };
                    page.0[at] ^= 1 << rng.below(8);
                }
            }
            3 => {
                let n = [
                    0,
                    1,
                    geo.capacity - 1,
                    geo.capacity,
                    geo.capacity + 1,
                    u32::MAX as usize,
                ][rng.below(6)];
                let body = body_of(
                    n.min(geo.capacity),
                    code_bytes,
                    has_filter,
                    3,
                );
                page.0[..body.len()].copy_from_slice(&body);
                page.0[4..8]
                    .copy_from_slice(&(n as u32).to_le_bytes());
            }
            _ => {
                let n = rng.below(geo.capacity + 1);
                let body = body_of(n, code_bytes, has_filter, 3);
                page.0[..body.len()].copy_from_slice(&body);
                len = rng.below(USABLE + 1);
            }
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            ListPage::parse(
                &page.0[..len],
                Format::CURRENT,
                code_bytes,
                has_filter,
            )
            .map(|p| {
                exercise(&p, code_bytes, has_filter);
            })
        }));
        match outcome {
            Ok(Ok(())) => parsed_ok += 1,
            Ok(Err(_)) => refused += 1,
            Err(_) => panic!(
                "ListPage::parse or a read panicked on round \
                 {round} (kind {})",
                round % 5
            ),
        }
    }
    assert!(
        parsed_ok > 1_000 && refused > 1_000,
        "{parsed_ok} parsed, {refused} refused"
    );
}

#[test]
fn list_page_parse_survives_odd_code_widths() {
    let mut rng = Rng::new(0x0DD);

    for _ in 0..2_000 {
        let width = [
            0usize,
            1,
            7,
            8,
            12,
            24,
            100,
            4096,
            8160,
            1 << 40,
            usize::MAX,
        ][rng.below(11)];
        let mut page = Box::new(Page([0; 8192]));
        page.0[..USABLE]
            .iter_mut()
            .for_each(|b| *b = rng.u64() as u8);
        let has_filter = rng.below(2) == 1;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let _ = ListPage::parse(
                &page.0[..USABLE],
                Format::CURRENT,
                width,
                has_filter,
            );
        }));
        assert!(outcome.is_ok(), "panic at code width {width}");
    }
}

#[test]
fn dir_page_parse_survives_random_and_mutated_pages() {
    let mut rng = Rng::new(0xD1F);
    let (mut parsed_ok, mut refused) = (0usize, 0usize);
    for round in 0..10_000 {
        let dim = [1usize, 8, 128, 768, 3776][rng.below(5)];
        let entry = dir_entry_size(dim);
        let capacity = (USABLE - DIR_HEADER_SIZE) / entry;
        let mut page = Box::new(Page([0; 8192]));
        let mut len = USABLE;
        match round % 4 {
            0 => page.0[..USABLE]
                .iter_mut()
                .for_each(|b| *b = rng.u64() as u8),
            1 => {
                let n = rng.below(capacity + 1);
                page.0[..4].copy_from_slice(
                    &(rng.u64() as u32).to_le_bytes(),
                );
                page.0[4..8]
                    .copy_from_slice(&(n as u32).to_le_bytes());
                page.0[8..USABLE]
                    .iter_mut()
                    .for_each(|b| *b = rng.u64() as u8);
                page.0[rng.below(48)] ^= 1 << rng.below(8);
            }
            2 => {
                let n =
                    [0, 1, capacity, capacity + 1, u32::MAX as usize]
                        [rng.below(5)];
                page.0[4..8]
                    .copy_from_slice(&(n as u32).to_le_bytes());
            }
            _ => {
                let n = rng.below(capacity + 1);
                page.0[4..8]
                    .copy_from_slice(&(n as u32).to_le_bytes());
                len = rng.below(USABLE + 1);
            }
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            DirPage::parse(&page.0[..len], dim).map(|p| {
                assert!(p.n_entries <= capacity);
                for i in 0..p.n_entries {
                    assert_eq!(p.entry(i).len(), entry);
                    let _ = p.list_head(i);
                }
            })
        }));
        match outcome {
            Ok(Ok(())) => parsed_ok += 1,
            Ok(Err(_)) => refused += 1,
            Err(_) => panic!(
                "DirPage::parse or a read panicked on round \
                 {round}"
            ),
        }
    }
    assert!(
        parsed_ok > 1_000 && refused > 1_000,
        "{parsed_ok} parsed, {refused} refused"
    );
}

#[test]
fn a_directory_page_claiming_more_entries_than_fit_is_refused() {
    let dim = 768;
    let capacity = (USABLE - DIR_HEADER_SIZE) / dir_entry_size(dim);
    let mut page = Box::new(Page([0; 8192]));
    page.0[4..8].copy_from_slice(&(capacity as u32).to_le_bytes());
    assert!(DirPage::parse(&page.0[..USABLE], dim).is_ok());
    page.0[4..8]
        .copy_from_slice(&(capacity as u32 + 1).to_le_bytes());
    let error = DirPage::parse(&page.0[..USABLE], dim)
        .err()
        .expect("refused");
    assert!(
        error.contains("exceeds this page's capacity"),
        "{error}"
    );
    assert!(DirPage::parse(&page.0[..4], dim).is_err());
}

/// The stamp reads back from a sealed page alone, whatever a
/// directory page's entries hold where a list page keeps it, and
/// stays when the page is written again where it is.
#[test]
fn a_stamp_is_a_sealed_pages() {
    let geo = Geometry::new(Format::CURRENT, 32, false);
    let mut page = ListBody::with_capacity(&geo, 0).finish(7, 9);
    retire_in_place(&mut page, u64::MAX - 1);
    assert_eq!(retired_of(&page), None);
    seal_in_place(&mut page);
    assert_eq!(retired_of(&page), Some(u64::MAX - 1));
    let old = ListPage::parse_with(&page, &geo).unwrap();
    let again = ListBody::with_capacity(&geo, 0).finish_rewrite(&old);
    assert_eq!(again, page);

    let entry = dir_entry(&Packed::of(&[1.0; 8]), 7, 11);
    let page = dir_page_body(5, 3, &[entry]);
    assert_eq!(retired_of(&page), None);
    assert_eq!(chain_id_of(&page), Some(3));
}
