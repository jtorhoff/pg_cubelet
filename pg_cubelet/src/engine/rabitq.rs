//! RaBitQ codes, the unbiased distance estimator and its error bound.
//!
//! Papers: Gao & Long, RaBitQ, SIGMOD 2024; Gao, Gou, Xu, Yang,
//! Long & Wong, extended RaBitQ, SIGMOD 2025 (arXiv:2409.09913).
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.
//!
//! All in the rotated, padded frame (`D` from
//! [`super::rotation::padded_dim`]: the dimension padded to a
//! multiple of 64 and to at least 256, vectors zero-padded):
//! ```text
//! encode(x, c):  r = x - c, rnorm = |r|, o' = P^T (r / rnorm), bit i = [o'_i >= 0] (word i/64, bit i%64),
//!                dot = |o'|_1 / sqrt(D), rc = <r, c>;  rnorm = 0 -> code 0, dot = 1, rc = 0
//! prepare:       the error of est scales with rnorm * gnorm, so each list takes the smaller scale:
//!                centred   (always for L2; IP and cosine when |q - c| < |q|):
//!                          g = q - c, gnorm = |g|, q' = (P^T q - P^T c) / gnorm
//!                uncentred (IP and cosine otherwise):
//!                          g = q,     gnorm = |q|, q' = P^T q / gnorm       (one rotation per query)
//!                cq = <c, q>; v_l = min q', v_r = max q', delta = (v_r - v_l) / 15, s_q = sum qbar,
//!                qbar_i = min(15, floor((q'_i - v_l) / delta + u_i)), u_i in [0, 1) seeded from (seed, list),
//!                plane_j = bit j of qbar
//! estimate:      acc = sum_j 2^j popcnt(b & plane_j), pb = popcnt(b)
//!                ip = (delta * (2 acc - s_q) + v_l * (2 pb - D)) / sqrt(D), est = ip / dot  (~ <o, g> / |g|)
//!                err = 1.9 * sqrt((1 - dot^2) / (dot^2 * (D - 1)))
//! keys (ascending = best, no sqrt):
//!   L2      gnorm^2 + rnorm^2 - 2 gnorm rnorm est
//!   IP      -(cq + rnorm gnorm est + rc) centred,  -(cq + rnorm gnorm est) uncentred
//!   cosine  1 - (the same sum), on x^ = x/|x| and q^ = q/|q| chosen by the caller
//! lo = the key with est + err (L2 clamped at 0)
//! ```
//! `err` is a 1.9 sigma statement for a query orthogonal to the
//! vector (about 94 % coverage). Block form: the same `acc` as one
//! table lookup per nibble of a code (`lut`, 16 entries per 4
//! coordinates: entry `v` of group `g` sums the 4-bit levels of the
//! coordinates of `g` whose bit is set in `v`; see `kernel.rs`), over
//! blocks of codes stored byte-interleaved, with `pb` stored per
//! record. [`score_block`] evaluates `est`, the key and the pruning
//! bound for a whole block with the arithmetic of [`estimate_bits`].
//! A scan prepares only the tables; the planes are kept for a prep
//! made [`QueryPrep::with_planes`].
//! Guards: `gnorm = 0` gives est 0 (keys stay finite); `delta = 0` (a
//! constant q') keeps the `v_l` term, which is exact for a constant
//! q'; `dot < 1e-3` gives est 0 and err = +inf (never pruned).
//!
//! Arithmetic is f32 with fixed accumulation orders (eight lanes,
//! then a fixed tree), so results do not depend on the platform or on
//! auto-vectorisation. f64 is used only for `cq`, an inner product
//! that cancels (the golden tests pin it to 1e-5 absolute; eight f32
//! lanes reach 5e-6 there). The rounding offsets `u_i` take one byte
//! each, `(byte + 1/2) / 256`: unbiased on average, and never 0 or 1,
//! so the minimum always maps to level 0 and the maximum to 15.

#![forbid(unsafe_code)]

use super::{
    kernel::{BLOCK_MAX_LANES, Kernel},
    metric::Metric,
    rng::{SplitMix64, domain},
    rotation::Rotation,
};

pub(crate) const EPSILON: f32 = 1.9;
/// The scan prunes with the bound at this many times [`EPSILON`]'s
/// `err` (3.8 sigma): a candidate that belongs in the top rows is
/// dropped only if its estimate is off by more than that (about 7 in
/// 100,000, against 3 in 100 at 1.9 sigma, where 6 to 14 % of the
/// queries of the test sets lose a neighbour).
pub(crate) const PRUNE_MARGIN: f32 = 2.0;
/// Bits per query coordinate; the metapage's `bq_bits`.
pub(crate) const QUERY_BITS: u32 = 4;
pub(crate) const QUERY_LEVELS: u32 = (1 << QUERY_BITS) - 1;

/// A `dot` below this is a degenerate code: no estimate, no bound.
const MIN_DOT: f32 = 1e-3;
const LANES: usize = 8;

/// One record's stored quantisation: `D / 64` words, plus three f32
/// (the on-disk record).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Code {
    pub(crate) bits: Vec<u64>,
    pub(crate) rnorm: f32,
    pub(crate) dot: f32,
    pub(crate) rc: f32,
}

/// The 4-bit query and the constants of one probed list.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QueryPrep {
    /// Bit `j` of every level, for [`estimate_bits`]. Empty unless
    /// made [`with_planes`](Self::with_planes): a scan reads only
    /// `lut`.
    pub(crate) planes: [Vec<u64>; 4],
    /// The same levels as 16-entry tables, `4 D` bytes (module
    /// docs); every entry is at most 60.
    pub(crate) lut: Vec<u8>,
    pub(crate) v_l: f32,
    pub(crate) delta: f32,
    pub(crate) s_q: u32,
    pub(crate) gnorm: f32,
    pub(crate) cq: f32,
    /// The form this list uses: `true` = centred (`g = q - c`),
    /// `false` = uncentred (`g = q`).
    pub(crate) centred: bool,
    /// `1 / sqrt(D)`.
    pub(crate) inv_sqrt_d: f32,
    /// `EPSILON / sqrt(D - 1)`.
    pub(crate) err_scale: f32,
}

impl QueryPrep {
    /// An empty prep for padded dimension `dp`, to be filled by
    /// [`prepare_query_into`]: the tables, no planes.
    pub(crate) fn new(dp: usize) -> QueryPrep {
        QueryPrep {
            planes: Default::default(),
            lut: vec![0; dp * 4],
            v_l: 0.0,
            delta: 0.0,
            s_q: 0,
            gnorm: 0.0,
            cq: 0.0,
            centred: true,
            inv_sqrt_d: 0.0,
            err_scale: 0.0,
        }
    }

    /// [`new`](Self::new) with the planes, which
    /// [`prepare_query_into`] then fills too.
    pub(crate) fn with_planes(dp: usize) -> QueryPrep {
        QueryPrep {
            planes: std::array::from_fn(|_| vec![0; dp / 64]),
            ..QueryPrep::new(dp)
        }
    }
}

/// The eight lane sums of a reduction, combined in a fixed tree.
fn fold(lanes: [f32; LANES]) -> f32 {
    ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
}

/// `sum_i f(a_i, b_i)` in eight lanes plus a sequential tail.
#[inline(always)]
fn lane_sum(
    a: &[f32],
    b: &[f32],
    f: impl Fn(f32, f32) -> f32,
) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0f32; LANES];
    let ((ca, ra), (cb, rb)) =
        (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ca.iter().zip(cb) {
        for ((lane, p), q) in lanes.iter_mut().zip(x).zip(y) {
            *lane += f(*p, *q);
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| f(*x, *y)).sum();

    fold(lanes) + tail
}

fn sum_sq(a: &[f32]) -> f32 {
    lane_sum(a, a, |x, _| x * x)
}

fn sum_sq_diff(
    a: &[f32],
    b: &[f32],
) -> f32 {
    lane_sum(a, b, |x, y| (x - y) * (x - y))
}

fn sum_abs(a: &[f32]) -> f32 {
    lane_sum(a, a, |x, _| x.abs())
}

/// `<a, b>` in f64: the cancelling reduction (`cq`).
fn dot_f64(
    a: &[f32],
    b: &[f32],
) -> f64 {
    let mut lanes = [0.0f64; LANES];
    let ((ca, ra), (cb, rb)) =
        (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (x, y) in ca.iter().zip(cb) {
        for ((lane, p), q) in lanes.iter_mut().zip(x).zip(y) {
            *lane += f64::from(*p) * f64::from(*q);
        }
    }
    let tail: f64 = ra
        .iter()
        .zip(rb)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum();

    ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]))
        + tail
}

/// Lanes of [`min_max`]. Their number does not change its result
/// (but for the sign of a zero). Measured with rustc 1.100: 32
/// vectorised on aarch64 and on x86_64 with and without AVX2,
/// neither 8 nor 16 on all three.
const RANGE_LANES: usize = 32;

/// `v` where it is less, so a NaN `v` is skipped; `l` is never one.
/// `f32::min` also guards against a NaN `l`, which x86's `minps`
/// does not do by itself.
#[inline(always)]
fn lesser(
    v: f32,
    l: f32,
) -> f32 {
    if v < l {
        v
    } else {
        l
    }
}

/// [`lesser`] for the maximum.
#[inline(always)]
fn greater(
    v: f32,
    h: f32,
) -> f32 {
    if v > h {
        v
    } else {
        h
    }
}

/// Minimum and maximum of `a`, skipping NaNs.
fn min_max(a: &[f32]) -> (f32, f32) {
    let (chunks, tail) = a.as_chunks::<RANGE_LANES>();
    let (mut lo, mut hi) = (
        [f32::INFINITY; RANGE_LANES],
        [f32::NEG_INFINITY; RANGE_LANES],
    );
    for chunk in chunks {
        for ((l, h), v) in lo.iter_mut().zip(&mut hi).zip(chunk) {
            *l = lesser(*v, *l);
            *h = greater(*v, *h);
        }
    }

    finish_min_max(lo, hi, tail.iter().copied())
}

/// [`min_max`] of `a - b`.
fn min_max_diff(
    a: &[f32],
    b: &[f32],
) -> (f32, f32) {
    debug_assert_eq!(a.len(), b.len());
    let ((ca, ra), (cb, rb)) =
        (a.as_chunks::<RANGE_LANES>(), b.as_chunks::<RANGE_LANES>());
    let (mut lo, mut hi) = (
        [f32::INFINITY; RANGE_LANES],
        [f32::NEG_INFINITY; RANGE_LANES],
    );
    for (x, y) in ca.iter().zip(cb) {
        for (((l, h), p), q) in
            lo.iter_mut().zip(&mut hi).zip(x).zip(y)
        {
            let v = p - q;
            *l = lesser(v, *l);
            *h = greater(v, *h);
        }
    }

    finish_min_max(lo, hi, ra.iter().zip(rb).map(|(x, y)| x - y))
}

fn finish_min_max(
    lo: [f32; RANGE_LANES],
    hi: [f32; RANGE_LANES],
    tail: impl Iterator<Item = f32>,
) -> (f32, f32) {
    let lo_all =
        lo.into_iter().fold(f32::INFINITY, |l, v| lesser(v, l));
    let hi_all =
        hi.into_iter().fold(f32::NEG_INFINITY, |h, v| greater(v, h));

    tail.fold((lo_all, hi_all), |(l, h), v| {
        (lesser(v, l), greater(v, h))
    })
}

/// Reusable buffers of [`encode_into`]: the unit residual, its
/// rotation and the rotation's scratch.
#[derive(Default)]
pub(crate) struct EncodeScratch(Vec<f32>);

/// `x` and `c` have length `rot.dim()`; cosine callers pass `x /
/// |x|`.
pub(crate) fn encode(
    rot: &Rotation,
    x: &[f32],
    c: &[f32],
) -> Code {
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    encode_into(rot, x, c, &mut EncodeScratch::default(), &mut code);

    code
}

/// [`encode`] into `code`, reusing its `bits` and `scratch`: no
/// allocation after the first call.
pub(crate) fn encode_into(
    rot: &Rotation,
    x: &[f32],
    c: &[f32],
    scratch: &mut EncodeScratch,
    code: &mut Code,
) {
    let (d, dp) = (rot.dim(), rot.padded());
    assert_eq!(x.len(), d, "encode: vector length");
    assert_eq!(c.len(), d, "encode: centroid length");
    code.bits.clear();
    code.bits.resize(dp / 64, 0);
    let rr = lane_sum(x, c, |a, b| (a - b) * (a - b));
    if rr == 0.0 {
        (code.rnorm, code.dot, code.rc) = (0.0, 1.0, 0.0);

        return;
    }
    let rnorm = rr.sqrt();
    scratch.0.resize(d + 2 * dp, 0.0);
    let (unit, rest) = scratch.0.split_at_mut(d);
    let (rotated, spare) = rest.split_at_mut(dp);
    for ((u, a), b) in unit.iter_mut().zip(x).zip(c) {
        *u = (a - b) / rnorm;
    }
    rot.apply_into_with(unit, rotated, spare);
    for (word, chunk) in
        code.bits.iter_mut().zip(rotated.as_chunks::<64>().0)
    {
        *word = chunk
            .iter()
            .enumerate()
            .fold(0, |w, (i, v)| w | u64::from(*v >= 0.0) << i);
    }
    code.rnorm = rnorm;
    code.dot = sum_abs(rotated) / (dp as f32).sqrt();
    code.rc = lane_sum(x, c, |a, b| (a - b) * b);
}

/// `ptq = rot.apply(q)` once per query and `ptc = rot.apply(c)` once
/// per centroid; cosine callers pass `q / |q|`. IP and cosine pick
/// the centred form only when `|q - c| < |q|` (a tie is uncentred);
/// L2 is always centred. `seed` is the index seed and `list` the list
/// number: the rounding offsets `u_i` are a pure function of both.
/// The prep has its planes.
// tests; the scan refills a `QueryPrep` with `prepare_query_into`
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn prepare_query(
    metric: Metric,
    q: &[f32],
    ptq: &[f32],
    c: &[f32],
    ptc: &[f32],
    seed: u64,
    list: u32,
) -> QueryPrep {
    let mut prep = QueryPrep::with_planes(ptq.len());
    prepare_query_into(&mut prep, metric, q, ptq, c, ptc, seed, list);

    prep
}

/// [`prepare_query`] into `prep`, reusing its buffers: no allocation
/// once `prep` has the right size. The planes are filled only for a
/// prep that has them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_query_into(
    prep: &mut QueryPrep,
    metric: Metric,
    q: &[f32],
    ptq: &[f32],
    c: &[f32],
    ptc: &[f32],
    seed: u64,
    list: u32,
) {
    let dp = ptq.len();
    assert!(
        dp > 0 && dp.is_multiple_of(64),
        "prepare_query: padded length {dp}"
    );
    assert_eq!(
        ptc.len(),
        dp,
        "prepare_query: rotated centroid length"
    );
    assert_eq!(c.len(), q.len(), "prepare_query: centroid length");
    let diff_sq = sum_sq_diff(q, c);
    let (centred, plain_sq) = match metric {
        Metric::L2 => (true, 0.0),
        Metric::Ip | Metric::Cosine => {
            let plain_sq = sum_sq(q);
            (diff_sq < plain_sq, plain_sq)
        }
    };
    prep.centred = centred;
    let scale_sq = if centred {
        diff_sq
    } else {
        plain_sq
    };
    prep.gnorm = scale_sq.sqrt();
    prep.cq = match metric {
        Metric::L2 => 0.0,
        Metric::Ip | Metric::Cosine => dot_f64(c, q) as f32,
    };
    prep.inv_sqrt_d = 1.0 / (dp as f32).sqrt();
    prep.err_scale = EPSILON / ((dp - 1) as f32).sqrt();
    (prep.v_l, prep.delta, prep.s_q) = (0.0, 0.0, 0);
    let plane_words = if prep.planes[0].is_empty() {
        0
    } else {
        dp / 64
    };
    for plane in &mut prep.planes {
        plane.clear();
        plane.resize(plane_words, 0);
    }
    // Quantising rewrites every table; when it does not run or
    // finds no step, they are zeroed.
    prep.lut.resize(dp * 4, 0);
    if !(prep.gnorm > 0.0 && quantise(prep, ptq, ptc, seed, list)) {
        prep.lut.fill(0);
    }
}

/// The start of list `list`'s rounding stream: the index seed in its
/// own domain, with the list number folded in through one SplitMix64
/// step, so no two (seed, list) pairs share a stream.
fn rounding_seed(
    seed: u64,
    list: u32,
) -> u64 {
    let base =
        SplitMix64::for_domain(seed, domain::ROUNDING).next_u64();

    SplitMix64::new(base.wrapping_add(u64::from(list))).next_u64()
}

/// Bit `j` of each of the eight bytes of `x`, as the eight bits of
/// the result (byte `k` becomes bit `k`).
fn gather_bit(
    x: u64,
    j: u32,
) -> u64 {
    ((x >> j) & 0x0101_0101_0101_0101)
        .wrapping_mul(0x0102_0408_1020_4080)
        >> 56
}

/// The tables (and the planes, for a prep that has them) of the
/// 4-bit `q' = (ptq - ptc) / gnorm` (`ptq / gnorm` when uncentred),
/// with `v_l`, `delta` and `s_q`. Needs `gnorm > 0`. `false` for a
/// constant `q'`: it has no step and stays at level 0, the tables
/// and planes untouched.
fn quantise(
    prep: &mut QueryPrep,
    ptq: &[f32],
    ptc: &[f32],
    seed: u64,
    list: u32,
) -> bool {
    match (prep.centred, prep.planes[0].is_empty()) {
        (true, true) => {
            quantise_form::<true, false>(prep, ptq, ptc, seed, list)
        }
        (true, false) => {
            quantise_form::<true, true>(prep, ptq, ptc, seed, list)
        }
        (false, true) => {
            quantise_form::<false, false>(prep, ptq, ptc, seed, list)
        }
        (false, false) => {
            quantise_form::<false, true>(prep, ptq, ptc, seed, list)
        }
    }
}

/// One loop per form and with or without the planes, so neither
/// choice is re-tested per element or word.
fn quantise_form<const CENTRED: bool, const PLANES: bool>(
    prep: &mut QueryPrep,
    ptq: &[f32],
    ptc: &[f32],
    seed: u64,
    list: u32,
) -> bool {
    let (lo, hi) = if CENTRED {
        min_max_diff(ptq, ptc)
    } else {
        min_max(ptq)
    };
    let range = hi - lo;
    let scale = QUERY_LEVELS as f32 / range;
    prep.v_l = lo / prep.gnorm;
    if !(range > 0.0 && scale.is_finite()) {
        return false;
    }
    prep.delta = range / (prep.gnorm * QUERY_LEVELS as f32);
    let mut rng = SplitMix64::new(rounding_seed(seed, list));
    let mut s_q = 0;
    let words =
        ptq.as_chunks::<64>().0.iter().zip(ptc.as_chunks::<64>().0);
    let luts = prep.lut.as_chunks_mut::<256>().0.iter_mut();
    for (w, ((x, y), lut)) in words.zip(luts).enumerate() {
        let offsets = rounding_bytes(&mut rng);
        let levels =
            word_levels::<CENTRED>(x, y, lo, scale, &offsets);
        build_lut_word(&levels, lut);
        s_q += levels.iter().map(|l| u32::from(*l)).sum::<u32>();
        if PLANES {
            let packed = pack_planes(&levels);
            for (plane, bits) in prep.planes.iter_mut().zip(packed) {
                plane[w] = bits;
            }
        }
    }
    prep.s_q = s_q;

    true
}

/// The rounding bytes `u_i` of one 64-coordinate word: eight per
/// draw.
fn rounding_bytes(rng: &mut SplitMix64) -> [u8; 64] {
    let mut bytes = [0u8; 64];
    for eight in bytes.as_chunks_mut::<8>().0 {
        *eight = rng.next_u64().to_le_bytes();
    }

    bytes
}

/// The 4-bit levels of one 64-coordinate word of `q'` (before the
/// division by `gnorm`).
fn word_levels<const CENTRED: bool>(
    x: &[f32; 64],
    y: &[f32; 64],
    lo: f32,
    scale: f32,
    offsets: &[u8; 64],
) -> [u8; 64] {
    let mut levels = [0u8; 64];
    for (((level, offset), a), b) in
        levels.iter_mut().zip(offsets).zip(x).zip(y)
    {
        let value = if CENTRED {
            a - b
        } else {
            *a
        };
        let rounding = (f32::from(*offset) + 0.5) * (1.0 / 256.0);
        *level = level_of((value - lo) * scale + rounding);
    }

    levels
}

/// `x` rounded down and clamped to `0 ..= 15`; 15 for a NaN.
#[inline(always)]
fn level_of(x: f32) -> u8 {
    let t = x.min(QUERY_LEVELS as f32);

    // x86 has no vector form of the saturating cast; the floor
    // needs `t >= 0`.
    if cfg!(target_arch = "x86_64") {
        floor_by_rounding(t.max(0.0))
    } else {
        t as u8
    }
}

/// `floor(t)` for `0 <= t < 256` without a cast: `t + 2^23` is
/// exactly `2^23 + round(t)`, the integer in its low mantissa bits,
/// and one more than the floor where that rounded up.
#[inline(always)]
fn floor_by_rounding(t: f32) -> u8 {
    const BIG: f32 = 8_388_608.0;
    let u = t + BIG;

    u.to_bits().wrapping_sub(u32::from(u - BIG > t)) as u8
}

/// The 16 tables of one 64-coordinate word: group `g` (coordinates `4
/// g ..= 4 g + 3`, the bits of its nibble in that order) is `out[16 g
/// ..][..16]`, entry `v` the sum of the levels whose bit is set. A
/// table is four `u32`, one per value of the nibble's high two bits,
/// its bytes the four sums with the low two: levels of at most 15
/// carry nothing from byte to byte.
fn build_lut_word(
    levels: &[u8; 64],
    out: &mut [u8; 256],
) {
    const EVERY_BYTE: u32 = 0x0101_0101;
    for (group, table) in levels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<16>().0)
    {
        let [a, b, c, d] = group.map(u32::from);
        let low = a << 8 | b << 16 | (a + b) << 24;
        let (c, d) = (c * EVERY_BYTE, d * EVERY_BYTE);
        let quads = [low, low + c, low + d, low + c + d];
        for (quad, slot) in
            quads.iter().zip(table.as_chunks_mut::<4>().0)
        {
            *slot = quad.to_le_bytes();
        }
    }
}

/// Bit `j` of every level as one word per plane, coordinate `k` at
/// bit `k`.
fn pack_planes(levels: &[u8; 64]) -> [u64; 4] {
    let mut planes = [0u64; 4];
    for (g, group) in levels.as_chunks::<8>().0.iter().enumerate() {
        let eight = u64::from_le_bytes(*group);
        for (j, plane) in planes.iter_mut().enumerate() {
            *plane |= gather_bit(eight, j as u32) << (8 * g);
        }
    }

    planes
}

/// `(est, err)`.
// tests; the scan calls `estimate_bits` with its `Kernel`
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn estimate(
    prep: &QueryPrep,
    code: &Code,
) -> (f32, f32) {
    estimate_bits(Kernel::detect(), prep, &code.bits, code.dot)
}

/// [`estimate`] on a stored code's words and `dot`, without a
/// [`Code`]. The kernel is a parameter so that [`Kernel::detect`] is
/// resolved once, not per record.
pub(crate) fn estimate_bits(
    kernel: Kernel,
    prep: &QueryPrep,
    bits: &[u64],
    dot: f32,
) -> (f32, f32) {
    debug_assert_eq!(
        bits.len(),
        prep.planes[0].len(),
        "estimate_bits: the prep needs its planes (`with_planes`)"
    );
    if dot.is_nan() || dot < MIN_DOT {
        return (0.0, f32::INFINITY);
    }
    let [p0, p1, p2, p3] = &prep.planes;
    let counts = kernel.and_popcount_4(bits, &[p0, p1, p2, p3]);
    let acc =
        counts[0] + 2 * counts[1] + 4 * counts[2] + 8 * counts[3];
    let pb = kernel.popcount(bits);

    estimate_from_counts(prep, acc, pb, bits.len() as i32 * 64, dot)
}

/// `(est, err)` from a record's `acc` and `pb`: the one body of the
/// estimator, shared by the record-major path and the block path so
/// their results are the same bits. `dp` is `D`.
#[inline(always)]
fn estimate_from_counts(
    prep: &QueryPrep,
    acc: u32,
    pb: u32,
    dp: i32,
    dot: f32,
) -> (f32, f32) {
    let (est, inv_dot) = estimate_of(prep, acc, pb, dp, dot);

    (est, error_of(prep, dot, inv_dot))
}

/// `(est, 1 / dot)`; the estimate is 0 for an unusable `dot`. No
/// early return: a block loop over this compiles to vector selects (a
/// NaN `dot` fails `>=`).
#[inline(always)]
fn estimate_of(
    prep: &QueryPrep,
    acc: u32,
    pb: u32,
    dp: i32,
    dot: f32,
) -> (f32, f32) {
    let usable = dot >= MIN_DOT;
    let signed_acc = 2 * acc as i32 - prep.s_q as i32;
    let signed_pb = 2 * pb as i32 - dp;
    let ip = (prep.delta * signed_acc as f32
        + prep.v_l * signed_pb as f32)
        * prep.inv_sqrt_d;
    let inv_dot = 1.0 / dot;

    (
        if usable {
            ip * inv_dot
        } else {
            0.0
        },
        inv_dot,
    )
}

/// The error bound of a record, `+inf` for an unusable `dot`;
/// `inv_dot` is `1 / dot`.
#[inline(always)]
fn error_of(
    prep: &QueryPrep,
    dot: f32,
    inv_dot: f32,
) -> f32 {
    let err =
        prep.err_scale * (1.0 - dot * dot).max(0.0).sqrt() * inv_dot;

    if dot >= MIN_DOT {
        err
    } else {
        f32::INFINITY
    }
}

/// `rnorm * gnorm * est`, 0 when either factor is (so an infinite
/// `est` cannot make a NaN).
fn cross(
    prep: &QueryPrep,
    rnorm: f32,
    est: f32,
) -> f32 {
    let scale = prep.gnorm * rnorm;

    if scale == 0.0 {
        0.0
    } else {
        scale * est
    }
}

/// `<x, q>` up to the sign: the IP key is `-inner`, the cosine key
/// `1 - inner`.
fn inner(
    prep: &QueryPrep,
    rc: f32,
    cross: f32,
) -> f32 {
    prep.cq
        + cross
        + if prep.centred {
            rc
        } else {
            0.0
        }
}

// tests; the scan calls `key_from_parts`
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn key(
    metric: Metric,
    prep: &QueryPrep,
    code: &Code,
    est: f32,
) -> f32 {
    key_from_parts(metric, prep, code.rnorm, code.rc, est)
}

/// [`key`] from a record's stored `rnorm` and `rc`, without a
/// [`Code`]: what the scan evaluates per record, next to
/// [`estimate_bits`].
pub(crate) fn key_from_parts(
    metric: Metric,
    prep: &QueryPrep,
    rnorm: f32,
    rc: f32,
    est: f32,
) -> f32 {
    let cross = cross(prep, rnorm, est);

    match metric {
        Metric::L2 => {
            prep.gnorm * prep.gnorm + rnorm * rnorm - 2.0 * cross
        }
        Metric::Ip => -inner(prep, rc, cross),
        Metric::Cosine => 1.0 - inner(prep, rc, cross),
    }
}

// tests; the scan calls `lo_from_parts`
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn lo(
    metric: Metric,
    prep: &QueryPrep,
    code: &Code,
    est: f32,
    err: f32,
) -> f32 {
    lo_from_parts(metric, prep, code.rnorm, code.rc, est, err)
}

/// [`lo`] from a record's stored `rnorm` and `rc`: the key at `est +
/// err`, the best distance the record could have if the estimate is
/// off by `err` (clamped at 0 for L2).
#[inline(always)]
pub(crate) fn lo_from_parts(
    metric: Metric,
    prep: &QueryPrep,
    rnorm: f32,
    rc: f32,
    est: f32,
    err: f32,
) -> f32 {
    let optimistic =
        key_from_parts(metric, prep, rnorm, rc, est + err);

    match metric {
        Metric::L2 => optimistic.max(0.0),
        Metric::Ip | Metric::Cosine => optimistic,
    }
}

/// A block's records as the scan reads them off a page: for every
/// live lane the kernel's `acc` and the stored `pb`, `dot`, `rnorm`
/// and `rc`, all as long as the number of live lanes.
pub(crate) struct BlockInput<'a> {
    pub(crate) acc: &'a [u32],
    pub(crate) pb: &'a [u16],
    pub(crate) dot: &'a [f32],
    pub(crate) rnorm: &'a [f32],
    pub(crate) rc: &'a [f32],
}

/// The first pass over a block: `est` (the key, ascending is better)
/// of every live lane, with the estimate and error it came from kept
/// for [`score_block_bounds`]. Written as short passes over the
/// lanes, each of which the compiler turns into vector code; the
/// arithmetic per lane is that of the record-major path
/// ([`estimate_bits`], [`key_from_parts`]), operation for operation,
/// so the results are the same bits.
pub(crate) struct BlockScores {
    pub(crate) est: [f32; BLOCK_MAX_LANES],
    e: [f32; BLOCK_MAX_LANES],
    inv_dot: [f32; BLOCK_MAX_LANES],
}

impl BlockScores {
    pub(crate) fn new() -> BlockScores {
        BlockScores {
            est: [0.0; BLOCK_MAX_LANES],
            e: [0.0; BLOCK_MAX_LANES],
            inv_dot: [0.0; BLOCK_MAX_LANES],
        }
    }
}

/// Fills `scores.est[..n]` for the `n` live lanes of `input` (`dp` is
/// `D`).
pub(crate) fn score_block_keys(
    metric: Metric,
    prep: &QueryPrep,
    dp: usize,
    input: &BlockInput<'_>,
    scores: &mut BlockScores,
) {
    let n = input.acc.len();
    let (acc, pb, dot) =
        (&input.acc[..n], &input.pb[..n], &input.dot[..n]);
    let (rnorm, rc) = (&input.rnorm[..n], &input.rc[..n]);
    let dp = dp as i32;
    let (e, inv_dot, est) = (
        &mut scores.e[..n],
        &mut scores.inv_dot[..n],
        &mut scores.est[..n],
    );
    for i in 0..n {
        (e[i], inv_dot[i]) =
            estimate_of(prep, acc[i], u32::from(pb[i]), dp, dot[i]);
    }

    match metric {
        Metric::L2 => keys::<L2>(prep, rnorm, rc, e, est),
        Metric::Ip => keys::<IP>(prep, rnorm, rc, e, est),
        Metric::Cosine => keys::<COSINE>(prep, rnorm, rc, e, est),
    }
}

/// The second pass: `lo` (the key at `est + margin * err`, see
/// [`PRUNE_MARGIN`]) of the lanes [`score_block_keys`] scored, into
/// `lo[..n]`.
pub(crate) fn score_block_bounds(
    metric: Metric,
    prep: &QueryPrep,
    margin: f32,
    input: &BlockInput<'_>,
    scores: &BlockScores,
    lo: &mut [f32],
) {
    let n = input.acc.len();
    let (rnorm, rc, dot, lo) = (
        &input.rnorm[..n],
        &input.rc[..n],
        &input.dot[..n],
        &mut lo[..n],
    );
    let (e, inv_dot) = (&scores.e[..n], &scores.inv_dot[..n]);
    let mut err = [0f32; BLOCK_MAX_LANES];
    let err = &mut err[..n];
    for i in 0..n {
        err[i] = error_of(prep, dot[i], inv_dot[i]);
    }

    match metric {
        Metric::L2 => {
            bounds::<L2>(prep, margin, rnorm, rc, e, err, lo)
        }
        Metric::Ip => {
            bounds::<IP>(prep, margin, rnorm, rc, e, err, lo)
        }
        Metric::Cosine => {
            bounds::<COSINE>(prep, margin, rnorm, rc, e, err, lo)
        }
    }
}

/// Both passes: `est` of every live lane, and `lo` when asked for:
/// exactly the values [`estimate_bits`] and [`key_from_parts`] /
/// [`lo_from_parts`] give the record on its own.
// tests; the scan runs the two passes itself
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn score_block(
    metric: Metric,
    prep: &QueryPrep,
    dp: usize,
    margin: f32,
    input: &BlockInput<'_>,
    est: &mut [f32],
    lo: Option<&mut [f32]>,
) {
    let n = input.acc.len();
    let mut scores = BlockScores::new();
    score_block_keys(metric, prep, dp, input, &mut scores);
    est[..n].copy_from_slice(&scores.est[..n]);

    if let Some(lo) = lo {
        score_block_bounds(metric, prep, margin, input, &scores, lo);
    }
}

const L2: u8 = 0;
const IP: u8 = 1;
const COSINE: u8 = 2;

/// [`key_from_parts`] for one metric fixed at compile time.
#[inline(always)]
fn key_lane<const M: u8>(
    prep: &QueryPrep,
    rnorm: f32,
    rc: f32,
    est: f32,
) -> f32 {
    let cross = cross(prep, rnorm, est);

    match M {
        L2 => prep.gnorm * prep.gnorm + rnorm * rnorm - 2.0 * cross,
        IP => -inner(prep, rc, cross),
        _ => 1.0 - inner(prep, rc, cross),
    }
}

#[inline(always)]
fn keys<const M: u8>(
    prep: &QueryPrep,
    rnorm: &[f32],
    rc: &[f32],
    e: &[f32],
    est: &mut [f32],
) {
    for i in 0..e.len() {
        est[i] = key_lane::<M>(prep, rnorm[i], rc[i], e[i]);
    }
}

#[inline(always)]
fn bounds<const M: u8>(
    prep: &QueryPrep,
    margin: f32,
    rnorm: &[f32],
    rc: &[f32],
    e: &[f32],
    err: &[f32],
    lo: &mut [f32],
) {
    for i in 0..e.len() {
        let optimistic = key_lane::<M>(
            prep,
            rnorm[i],
            rc[i],
            e[i] + margin * err[i],
        );
        lo[i] = if M == L2 {
            optimistic.max(0.0)
        } else {
            optimistic
        };
    }
}

// The bench includes this file by `#[path]`, which would move a
// plain `mod tests;` beside it: name the path.
#[cfg(test)]
#[path = "rabitq/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "rabitq/hot_path_tests.rs"]
mod hot_path_tests;
