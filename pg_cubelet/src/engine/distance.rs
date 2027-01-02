//! Exact f32 kernels behind `metric.rs`: squared L2, dot product and
//! cosine distance, dispatched once per process to AVX-512F,
//! AVX2+FMA, NEON or a portable path. Every path keeps at least 16
//! independent accumulator lanes, so no add waits on the previous
//! one. The vector paths also take a `halfvec` row as its FP16s
//! (`*_fp16s`) and convert them in the same loop: a rescore saves
//! its copy of every row, the bits are the same.
//! [`normalize`] scales a vector to unit length on the same paths.

#![cfg_attr(not(test), allow(dead_code))]

use std::sync::OnceLock;

use super::features::Feature;

const LANES: usize = 16;
// 157 floats run every loop stage of every path: body, single step
// and tail.
const SELF_CHECK_DIM: usize = 157;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

pub(crate) fn l2_sq(
    a: &[f32],
    b: &[f32],
) -> f32 {
    // SAFETY: `best` only returns a kernel this CPU supports.
    unsafe { Kernel::best().l2_sq_unchecked(a, b) }
}

pub(crate) fn dot(
    a: &[f32],
    b: &[f32],
) -> f32 {
    // SAFETY: `best` only returns a kernel this CPU supports.
    unsafe { Kernel::best().dot_unchecked(a, b) }
}

/// Cosine distance `1 - cos`; 1.0 when either vector has zero norm.
pub(crate) fn cosine(
    a: &[f32],
    b: &[f32],
) -> f32 {
    // SAFETY: `best` only returns a kernel this CPU supports.
    unsafe { Kernel::best().cosine_unchecked(a, b) }
}

/// [`l2_sq`] of `a` and a `halfvec` row read where it lies:
/// `fp16s` holds the row's native-endian binary16s, two bytes a
/// component, aligned anywhere. An FP16 is read as the `f32` it
/// equals and the sums are [`l2_sq`]'s own, so the bits are those
/// of [`l2_sq`] on the converted row, without the copy. `None`
/// where the best path reads no FP16s: the caller converts the row
/// first.
pub(crate) fn l2_sq_fp16s(
    a: &[f32],
    fp16s: &[u8],
) -> Option<f32> {
    let d = detected();

    // SAFETY: `fp16s` is set only for a kernel that reads them.
    d.fp16s
        .then(|| unsafe { d.best.l2_sq_fp16s_unchecked(a, fp16s) })
}

/// [`dot`] as [`l2_sq_fp16s`].
pub(crate) fn dot_fp16s(
    a: &[f32],
    fp16s: &[u8],
) -> Option<f32> {
    let d = detected();

    // SAFETY: `fp16s` is set only for a kernel that reads them.
    d.fp16s
        .then(|| unsafe { d.best.dot_fp16s_unchecked(a, fp16s) })
}

/// [`cosine`] as [`l2_sq_fp16s`].
pub(crate) fn cosine_fp16s(
    a: &[f32],
    fp16s: &[u8],
) -> Option<f32> {
    let d = detected();

    // SAFETY: `fp16s` is set only for a kernel that reads them.
    d.fp16s
        .then(|| unsafe { d.best.cosine_fp16s_unchecked(a, fp16s) })
}

/// A squared norm this close to 1 is a unit vector's: `f32`
/// rounding leaves a normalized vector's well within it.
pub(crate) const UNIT_EPS: f32 = 1e-6;

/// `v / |v|` in place, as one multiplication a component by
/// `1 / |v|` (a last-place bit off the quotient at most). `v` is
/// left as it is where it is a unit vector already (its squared
/// norm within [`UNIT_EPS`] of 1), and where it has no direction:
/// a zero vector, or a norm that overflows or is NaN.
pub(crate) fn normalize(v: &mut [f32]) {
    // SAFETY: `best` only returns a kernel this CPU supports.
    unsafe { Kernel::best().normalize_unchecked(v) }
}

/// What [`normalize`] multiplies a vector of squared norm `nn` by;
/// `None` where it leaves the vector alone.
fn unit_scale(nn: f32) -> Option<f32> {
    let unit = (nn - 1.0).abs() <= UNIT_EPS;

    (!unit && nn > 0.0 && nn.is_finite()).then(|| 1.0 / nn.sqrt())
}

/// Cosine distance from a dot product and the two norms; 1.0 when
/// either is zero.
pub(crate) fn cosine_from(
    ab: f32,
    a_norm: f32,
    b_norm: f32,
) -> f32 {
    let denom = a_norm * b_norm;

    if denom == 0.0 {
        1.0
    } else {
        1.0 - ab / denom
    }
}

/// A norm below this has a square near the subnormals, where a
/// dot product's rounding is no longer a share of its scale.
pub(crate) const TINY_NORM: f32 = 1e-15;

/// How far a key made of a dot product may be from its exact value,
/// per unit of its scale (`(|x| + |c|)^2` for `|c|^2 - 2 x.c`,
/// `|x|` for `-x.c / |c|`): a dot product of `n` terms in `f32` is
/// off by at most `n u |x||c|` (Higham's `gamma_n`, `u` the unit
/// roundoff), here `n` the dimension and the lane tree; doubled
/// for the norms and the key's own arithmetic, and again for slack.
///
/// Only where nothing underflows: see [`TINY_NORM`].
pub(crate) fn key_error_per_scale(dim: usize) -> f32 {
    4.0 * (dim as f32 + 16.0) * (f32::EPSILON / 2.0)
}

/// `<q, c>` for each of `cs`, all of `q`'s length: `q`'s lanes are
/// loaded once for the four. A pair's bits do not depend on its slot
/// or on the other vectors, but may differ from [`dot`]'s.
pub(crate) fn dot_four(
    q: &[f32],
    cs: [&[f32]; 4],
) -> [f32; 4] {
    // SAFETY: `best` only returns a kernel this CPU supports.
    unsafe { Kernel::best().dot_four_unchecked(q, cs) }
}

/// Rows and vectors one [`dot_tile`] takes: 12 sums on every
/// architecture. On x86_64 they keep the FMA units busy (two
/// units, 5 cycles an FMA on Zen 2) and take all 16 registers with
/// the loads; on aarch64 they are 24 half-width sums, all 32
/// registers with the loads.
pub(crate) const TILE_ROWS: usize = 4;
pub(crate) const TILE_COLS: usize = 3;

/// Lanes a [`dot_tile`] pair sums in.
const TILE_LANES: usize = 8;

/// `<xs[r], cs[c]>` for every pair of a tile of vectors of one
/// length: each `xs` lane loaded serves [`TILE_COLS`] products and
/// each `cs` lane [`TILE_ROWS`], where [`dot`] loads two lanes a
/// product. Every pair is summed alike, wherever it sits in a
/// caller's grid: eight lanes over whole 8-float chunks, the tail as
/// one more chunk zero-padded, then [`lane_tree`]. A padded edge tile
/// so gives its real pairs the bits an inner tile would. NEON on
/// aarch64, AVX2+FMA where the CPU has it, else portable: one path a
/// process, so every call agrees.
pub(crate) fn dot_tile(
    xs: &TileRows<'_>,
    cs: [&[f32]; TILE_COLS],
) -> [[f32; TILE_COLS]; TILE_ROWS] {
    #[cfg(target_arch = "aarch64")]
    {
        tile_neon::dot_tile(xs, cs)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if tile_fma() {
            // SAFETY: AVX2 and FMA detected.
            return unsafe { tile_avx2::dot_tile(xs, cs) };
        }
        dot_tile_portable(xs, cs)
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        dot_tile_portable(xs, cs)
    }
}

/// Rows [`dot_rows`] takes past each group of vectors together:
/// [`TILE_COLS`] tiles of [`TILE_ROWS`] share each [`TILE_COLS`]
/// vectors read.
pub(crate) const BLOCK_ROWS: usize = TILE_COLS * TILE_ROWS;

/// For every row `key(c, <row, cs[c]>)` of each of `cs`, in the
/// rows' order, to `each` with the row's place; `each` may overwrite
/// them. The products come a [`dot_tile`] at a time, [`BLOCK_ROWS`]
/// rows past each [`TILE_COLS`] of `cs`, and `key` is applied as they
/// are stored: a second pass over them took k-means' assignment 4
/// to 23% longer. A row's keys do not depend on its neighbours: a
/// short last tile repeats a row, a short last group a vector.
pub(crate) fn dot_rows<C: AsRef<[f32]>>(
    rows: &[&[f32]],
    cs: &[C],
    key: impl Fn(usize, f32) -> f32,
    mut each: impl FnMut(usize, &mut [f32]),
) {
    let k = cs.len();
    assert!(k > 0, "pg_cubelet: dot_rows of no vectors");
    // Whole tiles, so that every write is one size.
    let stride = k.next_multiple_of(TILE_COLS);
    let mut keys = vec![0f32; BLOCK_ROWS * stride];

    for (b, block) in rows.chunks(BLOCK_ROWS).enumerate() {
        let tiles: Vec<TileRows<'_>> = block
            .chunks(TILE_ROWS)
            .map(|tile| {
                TileRows::new(std::array::from_fn(|r| {
                    tile[r.min(tile.len() - 1)]
                }))
            })
            .collect();
        for first in (0..k).step_by(TILE_COLS) {
            let group: [usize; TILE_COLS] =
                std::array::from_fn(|j| (first + j).min(k - 1));
            let vectors = group.map(|c| cs[c].as_ref());
            for (t, tile) in tiles.iter().enumerate() {
                let sums = dot_tile(tile, vectors);
                for (r, sums) in sums.iter().enumerate() {
                    let at = (t * TILE_ROWS + r) * stride + first;
                    let out = &mut keys[at..][..TILE_COLS];
                    for j in 0..TILE_COLS {
                        out[j] = key(group[j], sums[j]);
                    }
                }
            }
        }
        for at in 0..block.len() {
            each(b * BLOCK_ROWS + at, &mut keys[at * stride..][..k]);
        }
    }
}

/// Whether this build has a SIMD [`dot_tile`] for this CPU family
/// (the CPU may still lack its features).
pub(crate) const TILE_CPU_BUILT: bool =
    cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));

/// The x86_64 features [`tile_fma`] checks, which
/// `cubelet.doctor()` names.
pub(crate) const TILE_CPU_NEEDS: &[Feature] =
    &[Feature::Avx2, Feature::Fma];

#[cfg(target_arch = "x86_64")]
fn tile_fma() -> bool {
    static FMA: OnceLock<bool> = OnceLock::new();

    *FMA.get_or_init(|| super::features::has(TILE_CPU_NEEDS))
}

/// The path [`dot_tile`] takes (k-means' assignment, calibration's
/// exact pass), if not the portable one. It has no check against
/// the scalar code: it is tested against an `f64` oracle instead.
pub(crate) fn dot_tile_path() -> Option<&'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        Some("NEON")
    }
    #[cfg(target_arch = "x86_64")]
    {
        tile_fma().then_some("AVX2 + FMA")
    }

    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        None
    }
}

/// Four rows of one length ready for [`dot_tile`]: their
/// zero-padded tail chunks made once, not once a centroid group.
pub(crate) struct TileRows<'a> {
    xs: [&'a [f32]; TILE_ROWS],
    /// Whole 8-float chunks.
    m: usize,
    tail: Option<[[f32; TILE_LANES]; TILE_ROWS]>,
}

impl<'a> TileRows<'a> {
    pub(crate) fn new(xs: [&'a [f32]; TILE_ROWS]) -> Self {
        let n = xs[0].len();
        assert!(
            xs.iter().all(|v| v.len() == n),
            "pg_cubelet: dot_tile of unequal lengths"
        );
        let (m, tail) = tile_tails(xs);

        TileRows { xs, m, tail }
    }

    /// Every path asserts this itself: the SIMD ones read `cs` by
    /// pointer, as far as the rows go.
    #[inline(always)]
    fn assert_as_long(
        &self,
        cs: [&[f32]; TILE_COLS],
    ) {
        let n = self.xs[0].len();
        assert!(
            cs.iter().all(|v| v.len() == n),
            "pg_cubelet: dot_tile of unequal lengths"
        );
    }
}

/// One pair's eight lanes to its sum, in the fixed order every
/// [`dot_tile`] path uses.
#[inline(always)]
fn lane_tree(l: [f32; TILE_LANES]) -> f32 {
    ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]))
}

/// The chunk count and the zero-padded tail chunk of each of
/// `vs`, if the length leaves one.
#[inline(always)]
fn tile_tails<const N: usize>(
    vs: [&[f32]; N]
) -> (usize, Option<[[f32; TILE_LANES]; N]>) {
    let n = vs[0].len();
    let m = n / TILE_LANES;
    let tail = (n > m * TILE_LANES).then(|| {
        vs.map(|v| {
            let mut out = [0.0; TILE_LANES];
            out[..n - m * TILE_LANES]
                .copy_from_slice(&v[m * TILE_LANES..]);
            out
        })
    });

    (m, tail)
}

/// [`dot_tile`] without vector instructions, and without FMA.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_tile_portable(
    rows: &TileRows<'_>,
    cs: [&[f32]; TILE_COLS],
) -> [[f32; TILE_COLS]; TILE_ROWS] {
    rows.assert_as_long(cs);
    let TileRows { xs, m, tail } = rows;
    const W: usize = TILE_LANES;
    let mut acc = [[[0f32; W]; TILE_COLS]; TILE_ROWS];
    let mut step = |x: [&[f32]; TILE_ROWS],
                    c: [&[f32]; TILE_COLS]| {
        for r in 0..TILE_ROWS {
            for j in 0..TILE_COLS {
                for l in 0..W {
                    acc[r][j][l] += x[r][l] * c[j][l];
                }
            }
        }
    };
    let (_, ctail) = tile_tails(cs);
    for i in 0..*m {
        let at = i * W;
        step(xs.map(|x| &x[at..at + W]), cs.map(|c| &c[at..at + W]));
    }
    if let (Some(x), Some(c)) = (tail, ctail) {
        step(
            x.each_ref().map(|v| &v[..]),
            c.each_ref().map(|v| &v[..]),
        );
    }

    acc.map(|row| row.map(lane_tree))
}

#[cfg(target_arch = "aarch64")]
mod tile_neon {
    use super::{TILE_COLS, TILE_LANES, TILE_ROWS};
    use super::{TileRows, lane_tree, tile_tails};
    use std::arch::aarch64::*;

    /// Lanes 0-3 and 4-7 of every pair, fused-multiply-added.
    type Acc = [[[float32x4_t; 2]; TILE_COLS]; TILE_ROWS];

    /// # Safety
    /// Every pointer reads 8 floats.
    #[inline(always)]
    unsafe fn step(
        acc: &mut Acc,
        x: [*const f32; TILE_ROWS],
        c: [*const f32; TILE_COLS],
    ) {
        // SAFETY: the caller's.
        unsafe {
            let c: [[float32x4_t; 2]; TILE_COLS] =
                c.map(|p| [vld1q_f32(p), vld1q_f32(p.add(4))]);
            for r in 0..TILE_ROWS {
                let x = [vld1q_f32(x[r]), vld1q_f32(x[r].add(4))];
                for j in 0..TILE_COLS {
                    for h in 0..2 {
                        acc[r][j][h] =
                            vfmaq_f32(acc[r][j][h], x[h], c[j][h]);
                    }
                }
            }
        }
    }

    pub(super) fn dot_tile(
        rows: &TileRows<'_>,
        cs: [&[f32]; TILE_COLS],
    ) -> [[f32; TILE_COLS]; TILE_ROWS] {
        rows.assert_as_long(cs);
        let TileRows { xs, m, tail } = rows;
        let (_, ctail) = tile_tails(cs);

        // SAFETY: NEON is baseline on aarch64. Chunk `i < m` reads
        // floats `8i..8i + 8` of slices at least `8m` long; the
        // tail reads 8-float arrays.
        unsafe {
            let mut acc: Acc =
                [[[vdupq_n_f32(0.0); 2]; TILE_COLS]; TILE_ROWS];
            for i in 0..*m {
                let at = i * TILE_LANES;
                step(
                    &mut acc,
                    xs.map(|x| x.as_ptr().add(at)),
                    cs.map(|c| c.as_ptr().add(at)),
                );
            }
            if let (Some(x), Some(c)) = (tail, ctail) {
                step(
                    &mut acc,
                    x.each_ref().map(|v| v.as_ptr()),
                    c.each_ref().map(|v| v.as_ptr()),
                );
            }
            acc.map(|row| {
                row.map(|[low, high]| {
                    let mut l = [0.0; TILE_LANES];
                    vst1q_f32(l.as_mut_ptr(), low);
                    vst1q_f32(l.as_mut_ptr().add(4), high);
                    lane_tree(l)
                })
            })
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod tile_avx2 {
    use super::{TILE_COLS, TILE_LANES, TILE_ROWS};
    use super::{TileRows, lane_tree, tile_tails};
    use std::arch::x86_64::*;

    /// All 8 lanes of every pair, fused-multiply-added.
    type Acc = [[__m256; TILE_COLS]; TILE_ROWS];

    /// # Safety
    /// The CPU has AVX2 and FMA; every pointer reads 8 floats.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn step(
        acc: &mut Acc,
        x: [*const f32; TILE_ROWS],
        c: [*const f32; TILE_COLS],
    ) {
        // SAFETY: the caller's.
        unsafe {
            let c: [__m256; TILE_COLS] =
                c.map(|p| _mm256_loadu_ps(p));
            for r in 0..TILE_ROWS {
                let x = _mm256_loadu_ps(x[r]);
                for j in 0..TILE_COLS {
                    acc[r][j] = _mm256_fmadd_ps(x, c[j], acc[r][j]);
                }
            }
        }
    }

    /// # Safety
    /// The CPU has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_tile(
        rows: &TileRows<'_>,
        cs: [&[f32]; TILE_COLS],
    ) -> [[f32; TILE_COLS]; TILE_ROWS] {
        rows.assert_as_long(cs);
        let TileRows { xs, m, tail } = rows;
        let (_, ctail) = tile_tails(cs);

        // SAFETY: the caller's features. Chunk `i < m` reads floats
        // `8i..8i + 8` of slices at least `8m` long; the tail reads
        // 8-float arrays.
        unsafe {
            let mut acc: Acc =
                [[_mm256_setzero_ps(); TILE_COLS]; TILE_ROWS];
            for i in 0..*m {
                let at = i * TILE_LANES;
                step(
                    &mut acc,
                    xs.map(|x| x.as_ptr().add(at)),
                    cs.map(|c| c.as_ptr().add(at)),
                );
            }
            if let (Some(x), Some(c)) = (tail, ctail) {
                step(
                    &mut acc,
                    x.each_ref().map(|v| v.as_ptr()),
                    c.each_ref().map(|v| v.as_ptr()),
                );
            }
            acc.map(|row| {
                row.map(|v| {
                    let mut l = [0.0; TILE_LANES];
                    _mm256_storeu_ps(l.as_mut_ptr(), v);
                    lane_tree(l)
                })
            })
        }
    }
}

/// Whether this build has SIMD distance paths for this CPU family
/// (the CPU may still lack their features).
pub(crate) const DISTANCE_CPU_BUILT: bool = Kernel::ALL.len() > 1;

impl Kernel {
    /// Narrowest path first.
    #[cfg(target_arch = "x86_64")]
    pub(crate) const ALL: &'static [Kernel] =
        &[Kernel::Scalar, Kernel::Avx2, Kernel::Avx512];
    #[cfg(target_arch = "aarch64")]
    pub(crate) const ALL: &'static [Kernel] =
        &[Kernel::Scalar, Kernel::Neon];
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    pub(crate) const ALL: &'static [Kernel] = &[Kernel::Scalar];

    pub(crate) fn best() -> Kernel {
        detected().best
    }

    /// The paths [`best`](Self::best) skipped for disagreeing with
    /// the scalar one on their check (none on healthy hardware).
    pub(crate) fn rejected() -> &'static [Kernel] {
        &detected().rejected
    }

    fn agrees_with_scalar(self) -> bool {
        let a: Vec<f32> = (0..SELF_CHECK_DIM)
            .map(|i| 0.25 + (i % 7) as f32 * 0.5)
            .collect();
        let b: Vec<f32> = (0..SELF_CHECK_DIM)
            .map(|i| 1.5 - (i % 5) as f32 * 0.25)
            .collect();
        let close =
            |x: f32, y: f32| (x - y).abs() <= 1e-4 * y.abs().max(1.0);

        // SAFETY: callers pass a supported kernel, its FP16s path
        // runs only behind `reads_fp16s`; scalar is always
        // supported.
        unsafe {
            close(
                self.l2_sq_unchecked(&a, &b),
                Kernel::Scalar.l2_sq_unchecked(&a, &b),
            ) && close(
                self.dot_unchecked(&a, &b),
                Kernel::Scalar.dot_unchecked(&a, &b),
            ) && close(
                self.cosine_unchecked(&a, &b),
                Kernel::Scalar.cosine_unchecked(&a, &b),
            ) && {
                let cs = [&a[..], &b, &b, &a];
                self.dot_four_unchecked(&a, cs)
                    .into_iter()
                    .zip(Kernel::Scalar.dot_four_unchecked(&a, cs))
                    .all(|(x, y)| close(x, y))
            } && {
                let (mut x, mut y) = (a.clone(), a.clone());
                self.normalize_unchecked(&mut x);
                Kernel::Scalar.normalize_unchecked(&mut y);
                x.iter().zip(&y).all(|(&x, &y)| close(x, y))
            } && (!self.reads_fp16s() || {
                // `b`, every third negative (the conversion's
                // signs), as a `halfvec` row.
                let mut s = b.clone();
                s.iter_mut().step_by(3).for_each(|x| *x = -*x);
                let h: Vec<u8> = s
                    .iter()
                    .flat_map(|&x| exact_fp16(x).to_ne_bytes())
                    .collect();
                close(
                    self.l2_sq_fp16s_unchecked(&a, &h),
                    Kernel::Scalar.l2_sq_unchecked(&a, &s),
                ) && close(
                    self.dot_fp16s_unchecked(&a, &h),
                    Kernel::Scalar.dot_unchecked(&a, &s),
                ) && close(
                    self.cosine_fp16s_unchecked(&a, &h),
                    Kernel::Scalar.cosine_unchecked(&a, &s),
                )
            })
        }
    }

    /// The path's name, as `cubelet.doctor()` and the log show it.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kernel::Scalar => "scalar",
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => "AVX2 + FMA",
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => "AVX-512",
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => "NEON",
        }
    }

    /// The x86_64 features [`supported`](Self::supported) checks,
    /// which `cubelet.doctor()` names.
    pub(crate) fn cpu_needs(self) -> &'static [Feature] {
        match self {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => &[Feature::Avx2, Feature::Fma],
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => &[Feature::Avx512f],
            _ => &[],
        }
    }

    pub(crate) fn supported(self) -> bool {
        match self {
            Kernel::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 | Kernel::Avx512 => {
                super::features::has(self.cpu_needs())
            }
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => {
                std::arch::is_aarch64_feature_detected!("neon")
            }
        }
    }

    // Skylake and Cascade Lake lose more clock to 512-bit FMA than
    // the kernel saves; Ice Lake and Zen 4 (the parts with
    // VPOPCNTDQ, like `kernel.rs`'s AVX-512 gate) do not.
    fn preferred(self) -> bool {
        match self {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => {
                self.supported()
                    && super::features::has(&[
                        Feature::Avx512vpopcntdq,
                    ])
            }
            _ => self.supported(),
        }
    }

    fn require_supported(self) {
        assert!(
            self.supported(),
            "{} is not supported by this CPU",
            self.name()
        );
    }

    pub(crate) fn l2_sq(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        self.require_supported();

        // SAFETY: just checked.
        unsafe { self.l2_sq_unchecked(a, b) }
    }

    pub(crate) fn dot(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        self.require_supported();

        // SAFETY: just checked.
        unsafe { self.dot_unchecked(a, b) }
    }

    pub(crate) fn cosine(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        self.require_supported();

        // SAFETY: just checked.
        unsafe { self.cosine_unchecked(a, b) }
    }

    pub(crate) fn normalize(
        self,
        v: &mut [f32],
    ) {
        self.require_supported();

        // SAFETY: just checked.
        unsafe { self.normalize_unchecked(v) }
    }

    /// The caller must have checked [`Kernel::supported`]. A shorter
    /// `b` truncates, never over-reads.
    pub(crate) unsafe fn l2_sq_unchecked(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        debug_assert_eq!(a.len(), b.len());

        match self {
            Kernel::Scalar => scalar::sum::<true>(a, b),
            // SAFETY: the caller checked `Kernel::supported`, as this
            // function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::sum_avx2::<true>(a, b) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86::sum_avx512::<true>(a, b)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::sum::<true>(a, b) },
        }
    }

    /// See [`Kernel::l2_sq_unchecked`].
    pub(crate) unsafe fn dot_unchecked(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        debug_assert_eq!(a.len(), b.len());

        match self {
            Kernel::Scalar => scalar::sum::<false>(a, b),
            // SAFETY: the caller checked `Kernel::supported`, as this
            // function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::sum_avx2::<false>(a, b) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86::sum_avx512::<false>(a, b)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::sum::<false>(a, b) },
        }
    }

    /// See [`Kernel::l2_sq_unchecked`].
    pub(crate) unsafe fn cosine_unchecked(
        self,
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let (ab, aa, bb) = match self {
            Kernel::Scalar => scalar::dot3(a, b),
            // SAFETY: the caller checked `Kernel::supported`, as this
            // function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot3_avx2(a, b) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86::dot3_avx512(a, b) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::dot3(a, b) },
        };

        cosine_from(ab, aa.sqrt(), bb.sqrt())
    }

    /// `<v, v>`, the bits of [`Kernel::dot_unchecked`] on `v` and
    /// itself, from one load a step: two keep half the FMA units
    /// waiting on the load ports. The caller must have checked
    /// [`Kernel::supported`].
    pub(crate) unsafe fn norm_sq_unchecked(
        self,
        v: &[f32],
    ) -> f32 {
        match self {
            Kernel::Scalar => scalar::sum::<false>(v, v),
            // SAFETY: the caller checked `Kernel::supported`, as this
            // function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::norm_sq_avx2(v) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86::norm_sq_avx512(v) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::norm_sq(v) },
        }
    }

    /// [`normalize`] on this path. The caller must have checked
    /// [`Kernel::supported`].
    pub(crate) unsafe fn normalize_unchecked(
        self,
        v: &mut [f32],
    ) {
        // SAFETY: the caller checked `Kernel::supported`, as this
        // function requires.
        let nn = unsafe { self.norm_sq_unchecked(v) };
        let Some(k) = unit_scale(nn) else {
            return;
        };

        match self {
            Kernel::Scalar => scalar::scale(v, k),
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::scale_avx2(v, k) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86::scale_avx512(v, k) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::scale(v, k) },
        }
    }

    /// Whether this path reads a `halfvec` row's FP16s itself
    /// ([`Kernel::l2_sq_fp16s_unchecked`] and the like): the
    /// vector paths, AVX2 where the CPU also has F16C (every AVX2
    /// CPU does). The dispatch check covers the FP16s path too.
    pub(crate) fn reads_fp16s(self) -> bool {
        match self {
            Kernel::Scalar => false,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => {
                self.supported()
                    && super::features::has(&[Feature::F16c])
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => self.supported(),
            // Loaded as bytes and reinterpreted: the FP16s only on
            // little-endian.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => {
                cfg!(target_endian = "little") && self.supported()
            }
        }
    }

    /// [`Kernel::l2_sq_unchecked`] of `a` and the `halfvec` row
    /// whose FP16s `fp16s` holds ([`l2_sq_fp16s`]): the same
    /// bits. The caller must have checked
    /// [`Kernel::reads_fp16s`]. A shorter side truncates, never
    /// over-reads.
    pub(crate) unsafe fn l2_sq_fp16s_unchecked(
        self,
        a: &[f32],
        fp16s: &[u8],
    ) -> f32 {
        debug_assert_eq!(2 * a.len(), fp16s.len());

        match self {
            Kernel::Scalar => no_fp16s(),
            // SAFETY: the caller checked `Kernel::reads_fp16s`, as
            // this function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe {
                x86::sum_avx2_fp16s::<true>(a, fp16s)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86::sum_avx512_fp16s::<true>(a, fp16s)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe {
                neon::sum_fp16s::<true>(a, fp16s)
            },
        }
    }

    /// See [`Kernel::l2_sq_fp16s_unchecked`].
    pub(crate) unsafe fn dot_fp16s_unchecked(
        self,
        a: &[f32],
        fp16s: &[u8],
    ) -> f32 {
        debug_assert_eq!(2 * a.len(), fp16s.len());

        match self {
            Kernel::Scalar => no_fp16s(),
            // SAFETY: the caller checked `Kernel::reads_fp16s`, as
            // this function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe {
                x86::sum_avx2_fp16s::<false>(a, fp16s)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86::sum_avx512_fp16s::<false>(a, fp16s)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe {
                neon::sum_fp16s::<false>(a, fp16s)
            },
        }
    }

    /// See [`Kernel::l2_sq_fp16s_unchecked`].
    pub(crate) unsafe fn cosine_fp16s_unchecked(
        self,
        a: &[f32],
        fp16s: &[u8],
    ) -> f32 {
        debug_assert_eq!(2 * a.len(), fp16s.len());
        let (ab, aa, bb) = match self {
            Kernel::Scalar => no_fp16s(),
            // SAFETY: the caller checked `Kernel::reads_fp16s`, as
            // this function requires.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot3_avx2_fp16s(a, fp16s) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe {
                x86::dot3_avx512_fp16s(a, fp16s)
            },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::dot3_fp16s(a, fp16s) },
        };

        cosine_from(ab, aa.sqrt(), bb.sqrt())
    }

    /// [`dot_four`] on this path. The caller must have checked
    /// [`Kernel::supported`].
    pub(crate) unsafe fn dot_four_unchecked(
        self,
        q: &[f32],
        cs: [&[f32]; 4],
    ) -> [f32; 4] {
        assert!(
            cs.iter().all(|c| c.len() == q.len()),
            "pg_cubelet: dot_four of unequal lengths"
        ); // internal

        match self {
            Kernel::Scalar => cs.map(|c| scalar::sum::<false>(q, c)),
            // SAFETY: the caller checked `Kernel::supported`, as this
            // function requires; the lengths are equal.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => unsafe { x86::dot_four_avx2(q, cs) },
            // SAFETY: as above.
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => unsafe { x86::dot_four_avx512(q, cs) },
            // SAFETY: as above.
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => unsafe { neon::dot_four(q, cs) },
        }
    }
}

struct Detected {
    best: Kernel,
    rejected: Vec<Kernel>,
    /// [`Kernel::reads_fp16s`] of `best`.
    fp16s: bool,
}

/// The best kernel, and the ones skipped, resolved once per process.
/// `cpu_paths::report_rejected_paths` logs the skipped ones (this
/// file has no pgrx: the bench includes it).
fn detected() -> &'static Detected {
    static DETECTED: OnceLock<Detected> = OnceLock::new();

    DETECTED.get_or_init(|| {
        let mut rejected = Vec::new();
        for &kernel in Kernel::ALL.iter().rev() {
            if !kernel.preferred() {
                continue;
            }
            if kernel.agrees_with_scalar() {
                return Detected {
                    best: kernel,
                    rejected,
                    fp16s: kernel.reads_fp16s(),
                };
            }
            rejected.push(kernel);
        }
        Detected {
            best: Kernel::Scalar,
            rejected,
            fp16s: false,
        }
    })
}

/// The scalar path reads no FP16s ([`Kernel::reads_fp16s`]).
fn no_fp16s() -> ! {
    unreachable!("pg_cubelet: the scalar path reads no FP16s")
}

/// The binary16 bits of `x`, a normal FP16 with no bit to round:
/// its sign, its exponent rebiased from 127 to 15 and the top 10
/// fraction bits.
fn exact_fp16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exponent = ((bits >> 23) & 0xff) - 112;

    (sign | (exponent << 10) | ((bits >> 13) & 0x3ff)) as u16
}

#[inline(always)]
fn term<const L2: bool>(
    p: f32,
    q: f32,
) -> f32 {
    if L2 {
        let d = p - q;
        d * d
    } else {
        p * q
    }
}

mod scalar {
    use super::{LANES, term};

    fn reduce(v: [f32; LANES]) -> f32 {
        let h: [f32; 8] = std::array::from_fn(|i| v[i] + v[i + 8]);
        let q: [f32; 4] = std::array::from_fn(|i| h[i] + h[i + 4]);

        (q[0] + q[2]) + (q[1] + q[3])
    }

    pub(super) fn sum<const L2: bool>(
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        let n = a.len().min(b.len());
        let (ca, ta) = a[..n].as_chunks::<LANES>();
        let (cb, tb) = b[..n].as_chunks::<LANES>();
        let mut acc = [0f32; LANES];
        for (x, y) in ca.iter().zip(cb) {
            for ((s, &p), &q) in acc.iter_mut().zip(x).zip(y) {
                *s += term::<L2>(p, q);
            }
        }
        let mut total = reduce(acc);
        for (&p, &q) in ta.iter().zip(tb) {
            total += term::<L2>(p, q);
        }

        total
    }

    pub(super) fn scale(
        v: &mut [f32],
        k: f32,
    ) {
        for x in v {
            *x *= k;
        }
    }

    pub(super) fn dot3(
        a: &[f32],
        b: &[f32],
    ) -> (f32, f32, f32) {
        let n = a.len().min(b.len());
        let (ca, ta) = a[..n].as_chunks::<LANES>();
        let (cb, tb) = b[..n].as_chunks::<LANES>();
        let (mut ab, mut aa, mut bb) =
            ([0f32; LANES], [0f32; LANES], [0f32; LANES]);
        for (x, y) in ca.iter().zip(cb) {
            for (i, (&p, &q)) in x.iter().zip(y).enumerate() {
                ab[i] += p * q;
                aa[i] += p * p;
                bb[i] += q * q;
            }
        }
        let (mut sab, mut saa, mut sbb) =
            (reduce(ab), reduce(aa), reduce(bb));
        for (&p, &q) in ta.iter().zip(tb) {
            sab += p * q;
            saa += p * p;
            sbb += q * q;
        }

        (sab, saa, sbb)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::term;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn step256<const L2: bool>(
        x: __m256,
        y: __m256,
        acc: __m256,
    ) -> __m256 {
        if L2 {
            let d = _mm256_sub_ps(x, y);
            _mm256_fmadd_ps(d, d, acc)
        } else {
            _mm256_fmadd_ps(x, y, acc)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn hsum256(v: __m256) -> f32 {
        let q = _mm_add_ps(
            _mm256_castps256_ps128(v),
            _mm256_extractf128_ps::<1>(v),
        );
        let d = _mm_add_ps(q, _mm_movehl_ps(q, q));

        _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<1>(d, d)))
    }

    #[derive(Clone, Copy)]
    struct Acc256 {
        ab: __m256,
        aa: __m256,
        bb: __m256,
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn step256x3(
        x: __m256,
        y: __m256,
        acc: Acc256,
    ) -> Acc256 {
        Acc256 {
            ab: _mm256_fmadd_ps(x, y, acc.ab),
            aa: _mm256_fmadd_ps(x, x, acc.aa),
            bb: _mm256_fmadd_ps(y, y, acc.bb),
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sum_avx2<const L2: bool>(
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm256_loadu_ps(pa.add(i + 8 * j));
                    let y = _mm256_loadu_ps(pb.add(i + 8 * j));
                    *s = step256::<L2>(x, y, *s);
                }
                i += 32;
            }
            while i + 8 <= n {
                let x = _mm256_loadu_ps(pa.add(i));
                let y = _mm256_loadu_ps(pb.add(i));
                acc[0] = step256::<L2>(x, y, acc[0]);
                i += 8;
            }
            let pairs = _mm256_add_ps(
                _mm256_add_ps(acc[0], acc[1]),
                _mm256_add_ps(acc[2], acc[3]),
            );
            let mut total = hsum256(pairs);
            while i < n {
                total += term::<L2>(*pa.add(i), *pb.add(i));
                i += 1;
            }
            total
        }
    }

    /// `sum_avx2::<false>(v, v)`, its bits, from one load a step.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn norm_sq_avx2(v: &[f32]) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`.
        unsafe {
            let n = v.len();
            let p = v.as_ptr();
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm256_loadu_ps(p.add(i + 8 * j));
                    *s = _mm256_fmadd_ps(x, x, *s);
                }
                i += 32;
            }
            while i + 8 <= n {
                let x = _mm256_loadu_ps(p.add(i));
                acc[0] = _mm256_fmadd_ps(x, x, acc[0]);
                i += 8;
            }
            let pairs = _mm256_add_ps(
                _mm256_add_ps(acc[0], acc[1]),
                _mm256_add_ps(acc[2], acc[3]),
            );
            let mut total = hsum256(pairs);
            while i < n {
                total += *p.add(i) * *p.add(i);
                i += 1;
            }

            total
        }
    }

    /// `v * k` in place.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_avx2(
        v: &mut [f32],
        k: f32,
    ) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // and store stays below `n`.
        unsafe {
            let n = v.len();
            let p = v.as_mut_ptr();
            let ks = _mm256_set1_ps(k);
            let mut i = 0;
            while i + 32 <= n {
                for j in 0..4 {
                    let q = p.add(i + 8 * j);
                    let x = _mm256_loadu_ps(q);
                    _mm256_storeu_ps(q, _mm256_mul_ps(x, ks));
                }
                i += 32;
            }
            while i + 8 <= n {
                let x = _mm256_loadu_ps(p.add(i));
                _mm256_storeu_ps(p.add(i), _mm256_mul_ps(x, ks));
                i += 8;
            }
            while i < n {
                *p.add(i) *= k;
                i += 1;
            }
        }
    }

    /// Four of each sum: twelve FMAs in flight fill two FMA units
    /// at 4 or 5 cycles an FMA, where six left them 25% or 40%
    /// idle.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot3_avx2(
        a: &[f32],
        b: &[f32],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let zero = _mm256_setzero_ps();
            let mut acc = [Acc256 {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm256_loadu_ps(pa.add(i + 8 * j));
                    let y = _mm256_loadu_ps(pb.add(i + 8 * j));
                    *s = step256x3(x, y, *s);
                }
                i += 32;
            }
            // Under 4 chunks are left: one a sum, so none waits.
            for s in &mut acc {
                if i + 8 > n {
                    break;
                }
                let x = _mm256_loadu_ps(pa.add(i));
                let y = _mm256_loadu_ps(pb.add(i));
                *s = step256x3(x, y, *s);
                i += 8;
            }
            let fold = |pick: fn(&Acc256) -> __m256| {
                let lo = _mm256_add_ps(pick(&acc[0]), pick(&acc[1]));
                let hi = _mm256_add_ps(pick(&acc[2]), pick(&acc[3]));
                hsum256(_mm256_add_ps(lo, hi))
            };
            let (mut ab, mut aa, mut bb) =
                (fold(|s| s.ab), fold(|s| s.aa), fold(|s| s.bb));
            while i < n {
                let (p, q) = (*pa.add(i), *pb.add(i));
                ab += p * q;
                aa += p * p;
                bb += q * q;
                i += 1;
            }
            (ab, aa, bb)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_four_avx2(
        q: &[f32],
        cs: [&[f32]; 4],
    ) -> [f32; 4] {
        // SAFETY: the caller checked `Kernel::supported` and that
        // `cs` are of `q`'s length `n`; every load stays below it.
        unsafe {
            let n = q.len();
            let mut acc = [[_mm256_setzero_ps(); 4]; 2];
            let mut i = 0;
            while i + 16 <= n {
                for (j, acc) in acc.iter_mut().enumerate() {
                    let at = i + 8 * j;
                    let x = _mm256_loadu_ps(q.as_ptr().add(at));
                    for (s, c) in acc.iter_mut().zip(cs) {
                        let y = _mm256_loadu_ps(c.as_ptr().add(at));
                        *s = _mm256_fmadd_ps(x, y, *s);
                    }
                }
                i += 16;
            }
            if i + 8 <= n {
                let x = _mm256_loadu_ps(q.as_ptr().add(i));
                for (s, c) in acc[0].iter_mut().zip(cs) {
                    let y = _mm256_loadu_ps(c.as_ptr().add(i));
                    *s = _mm256_fmadd_ps(x, y, *s);
                }
                i += 8;
            }
            std::array::from_fn(|c| {
                let mut total =
                    hsum256(_mm256_add_ps(acc[0][c], acc[1][c]));
                for (&p, &q) in q[i..].iter().zip(&cs[c][i..]) {
                    total += p * q;
                }
                total
            })
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot_four_avx512(
        q: &[f32],
        cs: [&[f32]; 4],
    ) -> [f32; 4] {
        // SAFETY: the caller checked `Kernel::supported` and that
        // `cs` are of `q`'s length `n`; every load stays below it
        // (the last one masked).
        unsafe {
            let n = q.len();
            let mut acc = [[_mm512_setzero_ps(); 4]; 2];
            let mut i = 0;
            while i + 32 <= n {
                for (j, acc) in acc.iter_mut().enumerate() {
                    let at = i + 16 * j;
                    let x = _mm512_loadu_ps(q.as_ptr().add(at));
                    for (s, c) in acc.iter_mut().zip(cs) {
                        let y = _mm512_loadu_ps(c.as_ptr().add(at));
                        *s = _mm512_fmadd_ps(x, y, *s);
                    }
                }
                i += 32;
            }
            while i < n {
                let left = (n - i).min(16);
                let mask = ((1u32 << left) - 1) as u16;
                let x =
                    _mm512_maskz_loadu_ps(mask, q.as_ptr().add(i));
                for (s, c) in acc[0].iter_mut().zip(cs) {
                    let y = _mm512_maskz_loadu_ps(
                        mask,
                        c.as_ptr().add(i),
                    );
                    *s = _mm512_fmadd_ps(x, y, *s);
                }
                i += left;
            }
            std::array::from_fn(|c| {
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0][c], acc[1][c],
                ))
            })
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn step512<const L2: bool>(
        x: __m512,
        y: __m512,
        acc: __m512,
    ) -> __m512 {
        if L2 {
            let d = _mm512_sub_ps(x, y);
            _mm512_fmadd_ps(d, d, acc)
        } else {
            _mm512_fmadd_ps(x, y, acc)
        }
    }

    #[derive(Clone, Copy)]
    struct Acc512 {
        ab: __m512,
        aa: __m512,
        bb: __m512,
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn step512x3(
        x: __m512,
        y: __m512,
        acc: Acc512,
    ) -> Acc512 {
        Acc512 {
            ab: _mm512_fmadd_ps(x, y, acc.ab),
            aa: _mm512_fmadd_ps(x, x, acc.aa),
            bb: _mm512_fmadd_ps(y, y, acc.bb),
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sum_avx512<const L2: bool>(
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut i = 0;
            while i + 64 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_ps(pa.add(i + 16 * j));
                    let y = _mm512_loadu_ps(pb.add(i + 16 * j));
                    *s = step512::<L2>(x, y, *s);
                }
                i += 64;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(pa.add(i));
                let y = _mm512_loadu_ps(pb.add(i));
                acc[0] = step512::<L2>(x, y, acc[0]);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, pa.add(i));
                let y = _mm512_maskz_loadu_ps(mask, pb.add(i));
                acc[0] = step512::<L2>(x, y, acc[0]);
            }
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc[0], acc[1]),
                _mm512_add_ps(acc[2], acc[3]),
            ))
        }
    }

    /// `sum_avx512::<false>(v, v)`, its bits, from one load a
    /// step.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn norm_sq_avx512(v: &[f32]) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the last one by its mask.
        unsafe {
            let n = v.len();
            let p = v.as_ptr();
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut i = 0;
            while i + 64 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_ps(p.add(i + 16 * j));
                    *s = _mm512_fmadd_ps(x, x, *s);
                }
                i += 64;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(p.add(i));
                acc[0] = _mm512_fmadd_ps(x, x, acc[0]);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, p.add(i));
                acc[0] = _mm512_fmadd_ps(x, x, acc[0]);
            }
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc[0], acc[1]),
                _mm512_add_ps(acc[2], acc[3]),
            ))
        }
    }

    /// `v * k` in place.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn scale_avx512(
        v: &mut [f32],
        k: f32,
    ) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // and store stays below `n`, the last ones by their mask.
        unsafe {
            let n = v.len();
            let p = v.as_mut_ptr();
            let ks = _mm512_set1_ps(k);
            let mut i = 0;
            while i + 64 <= n {
                for j in 0..4 {
                    let q = p.add(i + 16 * j);
                    let x = _mm512_loadu_ps(q);
                    _mm512_storeu_ps(q, _mm512_mul_ps(x, ks));
                }
                i += 64;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(p.add(i));
                _mm512_storeu_ps(p.add(i), _mm512_mul_ps(x, ks));
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, p.add(i));
                _mm512_mask_storeu_ps(
                    p.add(i),
                    mask,
                    _mm512_mul_ps(x, ks),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot3_avx512(
        a: &[f32],
        b: &[f32],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let zero = _mm512_setzero_ps();
            let mut acc = [Acc512 {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 2];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_ps(pa.add(i + 16 * j));
                    let y = _mm512_loadu_ps(pb.add(i + 16 * j));
                    *s = step512x3(x, y, *s);
                }
                i += 32;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(pa.add(i));
                let y = _mm512_loadu_ps(pb.add(i));
                acc[0] = step512x3(x, y, acc[0]);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, pa.add(i));
                let y = _mm512_maskz_loadu_ps(mask, pb.add(i));
                acc[0] = step512x3(x, y, acc[0]);
            }
            (
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].ab, acc[1].ab,
                )),
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].aa, acc[1].aa,
                )),
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].bb, acc[1].bb,
                )),
            )
        }
    }

    /// The `f32`s the eight FP16s at `p` equal.
    ///
    /// # Safety
    /// `p` reads 16 bytes, aligned anywhere.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn fp16s256(p: *const u8) -> __m256 {
        // SAFETY: the caller's; `loadu` takes any alignment.
        unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p.cast())) }
    }

    /// The `f32`s the `left < 8` FP16s at `p` equal, zeros after
    /// them.
    ///
    /// # Safety
    /// `p` reads `2 * left` bytes.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn tail256(
        p: *const u8,
        left: usize,
    ) -> [f32; 8] {
        let mut h = [0u8; 16];
        let mut out = [0f32; 8];
        // SAFETY: the caller's; `h` holds 16 bytes, `2 * left` of
        // them copied, and `out` 8 floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                p,
                h.as_mut_ptr(),
                2 * left,
            );
            _mm256_storeu_ps(out.as_mut_ptr(), fp16s256(h.as_ptr()));
        }

        out
    }

    /// [`sum_avx2`] with `b` read from its FP16s `h`: the same
    /// sums in the same order.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn sum_avx2_fp16s<const L2: bool>(
        a: &[f32],
        h: &[u8],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's.
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let at = i + 8 * j;
                    let x = _mm256_loadu_ps(pa.add(at));
                    let y = fp16s256(ph.add(2 * at));
                    *s = step256::<L2>(x, y, *s);
                }
                i += 32;
            }
            while i + 8 <= n {
                let x = _mm256_loadu_ps(pa.add(i));
                let y = fp16s256(ph.add(2 * i));
                acc[0] = step256::<L2>(x, y, acc[0]);
                i += 8;
            }
            let pairs = _mm256_add_ps(
                _mm256_add_ps(acc[0], acc[1]),
                _mm256_add_ps(acc[2], acc[3]),
            );
            let mut total = hsum256(pairs);
            if i < n {
                let tail = tail256(ph.add(2 * i), n - i);
                for (k, &q) in tail[..n - i].iter().enumerate() {
                    total += term::<L2>(*pa.add(i + k), q);
                }
            }
            total
        }
    }

    /// [`dot3_avx2`] with `b` read from its FP16s `h`: the same
    /// sums in the same order.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn dot3_avx2_fp16s(
        a: &[f32],
        h: &[u8],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's.
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let zero = _mm256_setzero_ps();
            let mut acc = [Acc256 {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 4];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let at = i + 8 * j;
                    let x = _mm256_loadu_ps(pa.add(at));
                    let y = fp16s256(ph.add(2 * at));
                    *s = step256x3(x, y, *s);
                }
                i += 32;
            }
            // Under 4 chunks are left: one a sum, so none waits.
            for s in &mut acc {
                if i + 8 > n {
                    break;
                }
                let x = _mm256_loadu_ps(pa.add(i));
                let y = fp16s256(ph.add(2 * i));
                *s = step256x3(x, y, *s);
                i += 8;
            }
            let fold = |pick: fn(&Acc256) -> __m256| {
                let lo = _mm256_add_ps(pick(&acc[0]), pick(&acc[1]));
                let hi = _mm256_add_ps(pick(&acc[2]), pick(&acc[3]));
                hsum256(_mm256_add_ps(lo, hi))
            };
            let (mut ab, mut aa, mut bb) =
                (fold(|s| s.ab), fold(|s| s.aa), fold(|s| s.bb));
            if i < n {
                let tail = tail256(ph.add(2 * i), n - i);
                for (k, &q) in tail[..n - i].iter().enumerate() {
                    let p = *pa.add(i + k);
                    ab += p * q;
                    aa += p * p;
                    bb += q * q;
                }
            }
            (ab, aa, bb)
        }
    }

    /// The `f32`s the 16 FP16s at `p` equal.
    ///
    /// # Safety
    /// `p` reads 32 bytes, aligned anywhere.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn fp16s512(p: *const u8) -> __m512 {
        // SAFETY: the caller's; `loadu` takes any alignment.
        unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p.cast())) }
    }

    /// The `f32`s the `left < 16` FP16s at `p` equal, zeros after
    /// them, as a masked load leaves.
    ///
    /// # Safety
    /// `p` reads `2 * left` bytes.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn tail512(
        p: *const u8,
        left: usize,
    ) -> __m512 {
        let mut h = [0u8; 32];

        // SAFETY: the caller's; `h` holds 32 bytes, `2 * left` of
        // them copied.
        unsafe {
            std::ptr::copy_nonoverlapping(
                p,
                h.as_mut_ptr(),
                2 * left,
            );
            fp16s512(h.as_ptr())
        }
    }

    /// [`sum_avx512`] with `b` read from its FP16s `h`: the same
    /// sums in the same order.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn sum_avx512_fp16s<const L2: bool>(
        a: &[f32],
        h: &[u8],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's (the
        // last one of `a` masked).
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let mut acc = [_mm512_setzero_ps(); 4];
            let mut i = 0;
            while i + 64 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let at = i + 16 * j;
                    let x = _mm512_loadu_ps(pa.add(at));
                    let y = fp16s512(ph.add(2 * at));
                    *s = step512::<L2>(x, y, *s);
                }
                i += 64;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(pa.add(i));
                let y = fp16s512(ph.add(2 * i));
                acc[0] = step512::<L2>(x, y, acc[0]);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, pa.add(i));
                let y = tail512(ph.add(2 * i), n - i);
                acc[0] = step512::<L2>(x, y, acc[0]);
            }
            _mm512_reduce_add_ps(_mm512_add_ps(
                _mm512_add_ps(acc[0], acc[1]),
                _mm512_add_ps(acc[2], acc[3]),
            ))
        }
    }

    /// [`dot3_avx512`] with `b` read from its FP16s `h`: the same
    /// sums in the same order.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot3_avx512_fp16s(
        a: &[f32],
        h: &[u8],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's (the
        // last one of `a` masked).
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let zero = _mm512_setzero_ps();
            let mut acc = [Acc512 {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 2];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let at = i + 16 * j;
                    let x = _mm512_loadu_ps(pa.add(at));
                    let y = fp16s512(ph.add(2 * at));
                    *s = step512x3(x, y, *s);
                }
                i += 32;
            }
            while i + 16 <= n {
                let x = _mm512_loadu_ps(pa.add(i));
                let y = fp16s512(ph.add(2 * i));
                acc[0] = step512x3(x, y, acc[0]);
                i += 16;
            }
            if i < n {
                let mask = ((1u32 << (n - i)) - 1) as u16;
                let x = _mm512_maskz_loadu_ps(mask, pa.add(i));
                let y = tail512(ph.add(2 * i), n - i);
                acc[0] = step512x3(x, y, acc[0]);
            }
            (
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].ab, acc[1].ab,
                )),
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].aa, acc[1].aa,
                )),
                _mm512_reduce_add_ps(_mm512_add_ps(
                    acc[0].bb, acc[1].bb,
                )),
            )
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::term;
    use std::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn step<const L2: bool>(
        x: float32x4_t,
        y: float32x4_t,
        acc: float32x4_t,
    ) -> float32x4_t {
        if L2 {
            let d = vsubq_f32(x, y);
            vfmaq_f32(acc, d, d)
        } else {
            vfmaq_f32(acc, x, y)
        }
    }

    #[derive(Clone, Copy)]
    struct Acc {
        ab: float32x4_t,
        aa: float32x4_t,
        bb: float32x4_t,
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn step3(
        x: float32x4_t,
        y: float32x4_t,
        acc: Acc,
    ) -> Acc {
        Acc {
            ab: vfmaq_f32(acc.ab, x, y),
            aa: vfmaq_f32(acc.aa, x, x),
            bb: vfmaq_f32(acc.bb, y, y),
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sum<const L2: bool>(
        a: &[f32],
        b: &[f32],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); 8];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = vld1q_f32(pa.add(i + 4 * j));
                    let y = vld1q_f32(pb.add(i + 4 * j));
                    *s = step::<L2>(x, y, *s);
                }
                i += 32;
            }
            while i + 4 <= n {
                let x = vld1q_f32(pa.add(i));
                let y = vld1q_f32(pb.add(i));
                acc[0] = step::<L2>(x, y, acc[0]);
                i += 4;
            }
            let lo = vaddq_f32(
                vaddq_f32(acc[0], acc[1]),
                vaddq_f32(acc[2], acc[3]),
            );
            let hi = vaddq_f32(
                vaddq_f32(acc[4], acc[5]),
                vaddq_f32(acc[6], acc[7]),
            );
            let mut total = vaddvq_f32(vaddq_f32(lo, hi));
            while i < n {
                total += term::<L2>(*pa.add(i), *pb.add(i));
                i += 1;
            }
            total
        }
    }

    /// `sum::<false>(v, v)`, its bits, from one load a step.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn norm_sq(v: &[f32]) -> f32 {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`.
        unsafe {
            let n = v.len();
            let p = v.as_ptr();
            let mut acc = [vdupq_n_f32(0.0); 8];
            let mut i = 0;
            while i + 32 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = vld1q_f32(p.add(i + 4 * j));
                    *s = vfmaq_f32(*s, x, x);
                }
                i += 32;
            }
            while i + 4 <= n {
                let x = vld1q_f32(p.add(i));
                acc[0] = vfmaq_f32(acc[0], x, x);
                i += 4;
            }
            let lo = vaddq_f32(
                vaddq_f32(acc[0], acc[1]),
                vaddq_f32(acc[2], acc[3]),
            );
            let hi = vaddq_f32(
                vaddq_f32(acc[4], acc[5]),
                vaddq_f32(acc[6], acc[7]),
            );
            let mut total = vaddvq_f32(vaddq_f32(lo, hi));
            while i < n {
                total += *p.add(i) * *p.add(i);
                i += 1;
            }

            total
        }
    }

    /// `v * k` in place.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn scale(
        v: &mut [f32],
        k: f32,
    ) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // and store stays below `n`.
        unsafe {
            let n = v.len();
            let p = v.as_mut_ptr();
            let ks = vdupq_n_f32(k);
            let mut i = 0;
            while i + 16 <= n {
                for j in 0..4 {
                    let q = p.add(i + 4 * j);
                    vst1q_f32(q, vmulq_f32(vld1q_f32(q), ks));
                }
                i += 16;
            }
            while i + 4 <= n {
                let q = p.add(i);
                vst1q_f32(q, vmulq_f32(vld1q_f32(q), ks));
                i += 4;
            }
            while i < n {
                *p.add(i) *= k;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot3(
        a: &[f32],
        b: &[f32],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::supported`; every load
        // stays below `n`, the shorter slice's length.
        unsafe {
            let n = a.len().min(b.len());
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let zero = vdupq_n_f32(0.0);
            let mut acc = [Acc {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 4];
            let mut i = 0;
            while i + 16 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = vld1q_f32(pa.add(i + 4 * j));
                    let y = vld1q_f32(pb.add(i + 4 * j));
                    *s = step3(x, y, *s);
                }
                i += 16;
            }
            while i + 4 <= n {
                let x = vld1q_f32(pa.add(i));
                let y = vld1q_f32(pb.add(i));
                acc[0] = step3(x, y, acc[0]);
                i += 4;
            }
            let fold = |pick: fn(&Acc) -> float32x4_t| {
                let lo = vaddq_f32(pick(&acc[0]), pick(&acc[1]));
                let hi = vaddq_f32(pick(&acc[2]), pick(&acc[3]));
                vaddvq_f32(vaddq_f32(lo, hi))
            };
            let (mut ab, mut aa, mut bb) =
                (fold(|s| s.ab), fold(|s| s.aa), fold(|s| s.bb));
            while i < n {
                let (p, q) = (*pa.add(i), *pb.add(i));
                ab += p * q;
                aa += p * p;
                bb += q * q;
                i += 1;
            }
            (ab, aa, bb)
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_four(
        q: &[f32],
        cs: [&[f32]; 4],
    ) -> [f32; 4] {
        // SAFETY: the caller checked `Kernel::supported` and that
        // `cs` are of `q`'s length `n`; every load stays below it.
        unsafe {
            let n = q.len();
            let mut acc = [[vdupq_n_f32(0.0); 4]; 2];
            let mut i = 0;
            while i + 8 <= n {
                for (j, acc) in acc.iter_mut().enumerate() {
                    let at = i + 4 * j;
                    let x = vld1q_f32(q.as_ptr().add(at));
                    for (s, c) in acc.iter_mut().zip(cs) {
                        let y = vld1q_f32(c.as_ptr().add(at));
                        *s = vfmaq_f32(*s, x, y);
                    }
                }
                i += 8;
            }
            if i + 4 <= n {
                let x = vld1q_f32(q.as_ptr().add(i));
                for (s, c) in acc[0].iter_mut().zip(cs) {
                    let y = vld1q_f32(c.as_ptr().add(i));
                    *s = vfmaq_f32(*s, x, y);
                }
                i += 4;
            }
            std::array::from_fn(|c| {
                let mut total =
                    vaddvq_f32(vaddq_f32(acc[0][c], acc[1][c]));
                for (&p, &q) in q[i..].iter().zip(&cs[c][i..]) {
                    total += p * q;
                }
                total
            })
        }
    }

    /// The `f32`s the four FP16s at `p` equal.
    ///
    /// # Safety
    /// `p` reads 8 bytes, aligned anywhere.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn fp16s4(p: *const u8) -> float32x4_t {
        // SAFETY: the caller's; `vld1_u8` reads bytes, aligned
        // anywhere.
        unsafe {
            let h = vreinterpret_u16_u8(vld1_u8(p));
            vcvt_f32_f16(vreinterpret_f16_u16(h))
        }
    }

    /// The `f32`s the eight FP16s at `p` equal: the first four,
    /// then the next four.
    ///
    /// # Safety
    /// `p` reads 16 bytes, aligned anywhere.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn fp16s8(p: *const u8) -> [float32x4_t; 2] {
        // SAFETY: the caller's; `vld1q_u8` reads bytes, aligned
        // anywhere.
        unsafe {
            let h = vreinterpretq_u16_u8(vld1q_u8(p));
            [
                vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))),
                vcvt_high_f32_f16(vreinterpretq_f16_u16(h)),
            ]
        }
    }

    /// The `f32`s the `left < 4` FP16s at `p` equal, zeros after
    /// them.
    ///
    /// # Safety
    /// `p` reads `2 * left` bytes.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn tail4(
        p: *const u8,
        left: usize,
    ) -> [f32; 4] {
        let mut h = [0u8; 8];
        let mut out = [0f32; 4];
        // SAFETY: the caller's; `h` holds 8 bytes, `2 * left` of
        // them copied, and `out` 4 floats.
        unsafe {
            std::ptr::copy_nonoverlapping(
                p,
                h.as_mut_ptr(),
                2 * left,
            );
            vst1q_f32(out.as_mut_ptr(), fp16s4(h.as_ptr()));
        }

        out
    }

    /// [`sum`] with `b` read from its FP16s `h`, eight a load: the
    /// same sums in the same order.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sum_fp16s<const L2: bool>(
        a: &[f32],
        h: &[u8],
    ) -> f32 {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's.
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let mut acc = [vdupq_n_f32(0.0); 8];
            let mut i = 0;
            while i + 32 <= n {
                let (pairs, _) = acc.as_chunks_mut::<2>();
                for (j, s) in pairs.iter_mut().enumerate() {
                    let at = i + 8 * j;
                    let [lo, hi] = fp16s8(ph.add(2 * at));
                    let x = vld1q_f32(pa.add(at));
                    s[0] = step::<L2>(x, lo, s[0]);
                    let x = vld1q_f32(pa.add(at + 4));
                    s[1] = step::<L2>(x, hi, s[1]);
                }
                i += 32;
            }
            while i + 4 <= n {
                let x = vld1q_f32(pa.add(i));
                let y = fp16s4(ph.add(2 * i));
                acc[0] = step::<L2>(x, y, acc[0]);
                i += 4;
            }
            let lo = vaddq_f32(
                vaddq_f32(acc[0], acc[1]),
                vaddq_f32(acc[2], acc[3]),
            );
            let hi = vaddq_f32(
                vaddq_f32(acc[4], acc[5]),
                vaddq_f32(acc[6], acc[7]),
            );
            let mut total = vaddvq_f32(vaddq_f32(lo, hi));
            if i < n {
                let tail = tail4(ph.add(2 * i), n - i);
                for (k, &q) in tail[..n - i].iter().enumerate() {
                    total += term::<L2>(*pa.add(i + k), q);
                }
            }
            total
        }
    }

    /// [`dot3`] with `b` read from its FP16s `h`, eight a load:
    /// the same sums in the same order.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot3_fp16s(
        a: &[f32],
        h: &[u8],
    ) -> (f32, f32, f32) {
        // SAFETY: the caller checked `Kernel::reads_fp16s`; every
        // load stays below `n` components, the shorter side's.
        unsafe {
            let n = a.len().min(h.len() / 2);
            let (pa, ph) = (a.as_ptr(), h.as_ptr());
            let zero = vdupq_n_f32(0.0);
            let mut acc = [Acc {
                ab: zero,
                aa: zero,
                bb: zero,
            }; 4];
            let mut i = 0;
            while i + 16 <= n {
                let (pairs, _) = acc.as_chunks_mut::<2>();
                for (j, s) in pairs.iter_mut().enumerate() {
                    let at = i + 8 * j;
                    let [lo, hi] = fp16s8(ph.add(2 * at));
                    let x = vld1q_f32(pa.add(at));
                    s[0] = step3(x, lo, s[0]);
                    let x = vld1q_f32(pa.add(at + 4));
                    s[1] = step3(x, hi, s[1]);
                }
                i += 16;
            }
            while i + 4 <= n {
                let x = vld1q_f32(pa.add(i));
                let y = fp16s4(ph.add(2 * i));
                acc[0] = step3(x, y, acc[0]);
                i += 4;
            }
            let fold = |pick: fn(&Acc) -> float32x4_t| {
                let lo = vaddq_f32(pick(&acc[0]), pick(&acc[1]));
                let hi = vaddq_f32(pick(&acc[2]), pick(&acc[3]));
                vaddvq_f32(vaddq_f32(lo, hi))
            };
            let (mut ab, mut aa, mut bb) =
                (fold(|s| s.ab), fold(|s| s.aa), fold(|s| s.bb));
            if i < n {
                let tail = tail4(ph.add(2 * i), n - i);
                for (k, &q) in tail[..n - i].iter().enumerate() {
                    let p = *pa.add(i + k);
                    ab += p * q;
                    aa += p * p;
                    bb += q * q;
                }
            }
            (ab, aa, bb)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);

            z ^ (z >> 31)
        }

        fn unit(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Shape {
        MixedSigns,
        AllPositive,
        MagnitudesFarApart,
    }

    fn vector(
        rng: &mut Rng,
        n: usize,
        shape: Shape,
        side: usize,
    ) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = rng.unit();
                match shape {
                    Shape::MixedSigns => u,
                    Shape::AllPositive => u + 1.0,
                    Shape::MagnitudesFarApart => {
                        u * if side == 0 {
                            1e4
                        } else {
                            1e-4
                        }
                    }
                }
            })
            .collect()
    }

    fn dot64(
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
    }

    fn abs_dot64(
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64 * y as f64).abs())
            .sum()
    }

    fn l2_sq64(
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
            .sum()
    }

    fn cosine64(
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        let denom = dot64(a, a).sqrt() * dot64(b, b).sqrt();

        if denom == 0.0 {
            1.0
        } else {
            1.0 - dot64(a, b) / denom
        }
    }

    const TOLERANCE: f64 = 1e-5;
    const DIMS: [usize; 5] = [3, 64, 768, 1536, 2000];
    const TAIL_DIMS: [usize; 22] = [
        0, 1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 100,
        127, 129, 255, 257, 1000, 1999,
    ];

    fn supported_kernels() -> impl Iterator<Item = Kernel> {
        Kernel::ALL.iter().copied().filter(|k| k.supported())
    }

    // Mixed-sign dot products cancel, so their error is judged
    // against sum |a_i * b_i|.
    fn check(
        kernel: Kernel,
        a: &[f32],
        b: &[f32],
        context: &str,
    ) {
        let name = kernel.name();
        let got = kernel.l2_sq(a, b) as f64;
        let want = l2_sq64(a, b);
        assert!(
            (got - want).abs() <= TOLERANCE * want,
            "{name} l2_sq {context}: got {got}, want {want}"
        );
        let got = kernel.dot(a, b) as f64;
        let want = dot64(a, b);
        let scale = abs_dot64(a, b);
        assert!(
            (got - want).abs() <= TOLERANCE * scale,
            "{name} dot {context}: got {got}, want {want}, scale \
             {scale}"
        );
        let got = kernel.cosine(a, b) as f64;
        let want = cosine64(a, b);
        assert!(
            (got - want).abs() <= TOLERANCE,
            "{name} cosine {context}: got {got}, want {want}"
        );
    }

    #[test]
    fn every_supported_path_matches_the_f64_oracle() {
        let mut rng = Rng(0x5EED_0001);
        let (mut tested, mut skipped) = (Vec::new(), Vec::new());
        for &kernel in Kernel::ALL {
            if !kernel.supported() {
                skipped.push(kernel.name());
                continue;
            }
            tested.push(kernel.name());
            for shape in [
                Shape::MixedSigns,
                Shape::AllPositive,
                Shape::MagnitudesFarApart,
            ] {
                for &dim in &DIMS {
                    for trial in 0..24 {
                        let a = vector(&mut rng, dim, shape, 0);
                        let b = vector(&mut rng, dim, shape, 1);
                        check(
                            kernel,
                            &a,
                            &b,
                            &format!(
                                "{shape:?} dim {dim} trial {trial}"
                            ),
                        );
                    }
                }
                for &dim in &TAIL_DIMS {
                    let a = vector(&mut rng, dim, shape, 0);
                    let b = vector(&mut rng, dim, shape, 1);
                    check(
                        kernel,
                        &a,
                        &b,
                        &format!("{shape:?} dim {dim}"),
                    );
                }
            }
        }
        eprintln!(
            "distance kernels: checked {tested:?}, skipped (CPU \
             lacks the feature) {skipped:?}"
        );
        assert!(tested.contains(&"scalar"));
    }

    #[test]
    fn every_length_is_exact_on_small_integers() {
        let mut rng = Rng(0x5EED_0002);

        for kernel in supported_kernels() {
            for n in 0..=300 {
                let a: Vec<f32> = (0..n)
                    .map(|_| (rng.unit() * 8.0).round())
                    .collect();
                let b: Vec<f32> = (0..n)
                    .map(|_| (rng.unit() * 8.0).round())
                    .collect();
                let name = kernel.name();
                assert_eq!(
                    kernel.dot(&a, &b) as f64,
                    dot64(&a, &b),
                    "{name} dot n={n}"
                );
                assert_eq!(
                    kernel.l2_sq(&a, &b) as f64,
                    l2_sq64(&a, &b),
                    "{name} l2_sq n={n}"
                );
            }
        }
    }

    /// Each of the four against an f64 oracle at every length (so
    /// every tail), and the same bits in any slot beside any others.
    #[test]
    fn dot_four_sums_each_vector_alike_in_any_slot() {
        let mut rng = Rng(0x5EED_0005);
        let dims = (0..=70).chain(DIMS).chain(TAIL_DIMS);

        for dim in dims {
            let mut v =
                || vector(&mut rng, dim, Shape::MixedSigns, 0);
            let (q, vs) = (v(), [v(), v(), v(), v()]);
            for kernel in supported_kernels() {
                let name = kernel.name();
                let four = |cs| {
                    // SAFETY: a supported kernel.
                    unsafe { kernel.dot_four_unchecked(&q, cs) }
                };
                let got = four(vs.each_ref().map(|v| &v[..]));
                for (slot, v) in vs.iter().enumerate() {
                    let (got, want) =
                        (got[slot] as f64, dot64(&q, v));
                    let scale = abs_dot64(&q, v);
                    assert!(
                        (got - want).abs() <= TOLERANCE * scale,
                        "{name} dim {dim} slot {slot}: got {got}, \
                         want {want}"
                    );
                    let alone = four([v; 4]);
                    assert!(
                        alone
                            .iter()
                            .all(|x| x.to_bits()
                                == (got as f32).to_bits()),
                        "{name} dim {dim} slot {slot}: {alone:?} \
                         beside itself, {got} beside others"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "dot_four of unequal lengths")]
    fn dot_four_refuses_unequal_lengths() {
        dot_four(
            &[0.0; 8],
            [&[0.0; 8], &[0.0; 8], &[0.0; 7], &[0.0; 8]],
        );
    }

    #[test]
    fn results_do_not_depend_on_alignment() {
        let mut rng = Rng(0x5EED_0003);
        let a: Vec<f32> = (0..2100).map(|_| rng.unit()).collect();
        let b: Vec<f32> = (0..2100).map(|_| rng.unit()).collect();

        for kernel in supported_kernels() {
            for offset in 0..16 {
                let x = &a[offset..offset + 2000];
                let y = &b[16 - offset..16 - offset + 2000];
                check(kernel, x, y, &format!("offset {offset}"));
            }
        }
    }

    #[test]
    fn cosine_edge_cases() {
        for kernel in supported_kernels() {
            let name = kernel.name();
            let v: Vec<f32> =
                (1..=70).map(|i| i as f32 * 0.25 - 9.0).collect();
            let zero = vec![0.0f32; 70];
            assert_eq!(
                kernel.cosine(&zero, &v),
                1.0,
                "{name}: zero vs v"
            );
            assert_eq!(
                kernel.cosine(&v, &zero),
                1.0,
                "{name}: v vs zero"
            );
            assert_eq!(
                kernel.cosine(&zero, &zero),
                1.0,
                "{name}: zero vs zero"
            );
            assert_eq!(kernel.cosine(&[], &[]), 1.0, "{name}: empty");
            assert!(
                kernel.cosine(&v, &v).abs() < 1e-6,
                "{name}: same"
            );
            let scaled: Vec<f32> =
                v.iter().map(|x| x * 3.5).collect();
            assert!(
                kernel.cosine(&v, &scaled).abs() < 1e-6,
                "{name}: scaled"
            );
            let negated: Vec<f32> = v.iter().map(|x| -x).collect();
            assert!(
                (kernel.cosine(&v, &negated) - 2.0).abs() < 1e-6,
                "{name}: opposite"
            );
            assert!(
                (kernel.cosine(&[1.0, 0.0], &[0.0, 1.0]) - 1.0).abs()
                    < 1e-6,
                "{name}: orthogonal"
            );
        }
    }

    #[test]
    fn non_finite_inputs_propagate_from_body_and_tail() {
        for kernel in supported_kernels() {
            let name = kernel.name();
            for dim in [3usize, 16, 70, 768, 2000] {
                for at in [0, dim / 2, dim - 1] {
                    let mut a = vec![1.0f32; dim];
                    let b = vec![0.5f32; dim];
                    a[at] = f32::NAN;
                    assert!(
                        kernel.l2_sq(&a, &b).is_nan(),
                        "{name} l2 nan dim {dim} at {at}"
                    );
                    assert!(
                        kernel.dot(&a, &b).is_nan(),
                        "{name} dot nan dim {dim} at {at}"
                    );
                    assert!(
                        kernel.cosine(&a, &b).is_nan(),
                        "{name} cos nan dim {dim} at {at}"
                    );
                    a[at] = f32::INFINITY;
                    assert_eq!(
                        kernel.l2_sq(&a, &b),
                        f32::INFINITY,
                        "{name} l2 inf dim {dim}"
                    );
                    assert_eq!(
                        kernel.dot(&a, &b),
                        f32::INFINITY,
                        "{name} dot inf dim {dim}"
                    );
                }
            }
        }
    }

    #[test]
    fn dispatch_picks_the_widest_preferred_path() {
        #[cfg(target_arch = "x86_64")]
        let want = if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vpopcntdq")
        {
            "AVX-512"
        } else if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            "AVX2 + FMA"
        } else {
            "scalar"
        };
        #[cfg(target_arch = "aarch64")]
        let want = "NEON";
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64"
        )))]
        let want = "scalar";
        assert_eq!(Kernel::best().name(), want);
    }

    /// On healthy hardware nothing is rejected, and the best path
    /// is the widest preferred one.
    #[test]
    fn the_best_path_is_the_widest_one_kept() {
        assert!(
            Kernel::rejected().is_empty(),
            "{:?}",
            Kernel::rejected()
        );
        let widest =
            Kernel::ALL.iter().rev().copied().find(|k| k.preferred());
        assert_eq!(Some(Kernel::best()), widest);
    }

    /// On CI the tile's SIMD path runs, so its tests compare it.
    #[test]
    fn the_tile_path_runs_on_ci() {
        if cfg!(target_arch = "aarch64")
            || std::env::var_os("CI").is_some()
        {
            assert!(dot_tile_path().is_some());
        }
    }

    #[test]
    fn every_supported_path_passes_the_dispatch_self_check() {
        for kernel in supported_kernels() {
            assert!(kernel.agrees_with_scalar(), "{}", kernel.name());
        }
    }

    #[test]
    fn entry_points_are_the_best_kernel() {
        let mut rng = Rng(0x5EED_0004);
        let a: Vec<f32> = (0..768).map(|_| rng.unit()).collect();
        let b: Vec<f32> = (0..768).map(|_| rng.unit()).collect();
        let best = Kernel::best();
        assert_eq!(
            l2_sq(&a, &b).to_bits(),
            best.l2_sq(&a, &b).to_bits()
        );
        assert_eq!(dot(&a, &b).to_bits(), best.dot(&a, &b).to_bits());
        assert_eq!(
            cosine(&a, &b).to_bits(),
            best.cosine(&a, &b).to_bits()
        );
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn normalize_matches_the_f64_oracle_at_every_length() {
        let mut rng = Rng(0x5EED_0005);
        let shapes = [Shape::MixedSigns, Shape::AllPositive];
        let dims = TAIL_DIMS.iter().chain(&DIMS).chain(&[16_000]);
        for &n in dims {
            for (side, shape) in shapes.into_iter().enumerate() {
                // `side` 1 of the third shape: components of 1e-4.
                let far = Shape::MagnitudesFarApart;
                for v in [
                    vector(&mut rng, n, shape, side),
                    vector(&mut rng, n, far, side),
                ] {
                    let norm = dot64(&v, &v).sqrt();
                    for kernel in supported_kernels() {
                        let name = kernel.name();
                        // SAFETY: the kernel is supported.
                        let nn =
                            unsafe { kernel.norm_sq_unchecked(&v) };
                        assert_eq!(
                            nn.to_bits(),
                            kernel.dot(&v, &v).to_bits(),
                            "{name} norm_sq, {n}-d {shape:?}"
                        );
                        let mut got = v.clone();
                        kernel.normalize(&mut got);
                        for (&g, &x) in got.iter().zip(&v) {
                            let want = x as f64 / norm;
                            assert!(
                                (g as f64 - want).abs()
                                    <= 1e-6 * want.abs(),
                                "{name}, {n}-d {shape:?}: got {g}, \
                                 want {want}"
                            );
                        }
                        // What it made is a unit vector to it.
                        let unit = bits(&got);
                        kernel.normalize(&mut got);
                        assert_eq!(
                            bits(&got),
                            unit,
                            "{name}, {n}-d {shape:?}: scaled twice"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn normalize_scales_only_past_unit_eps() {
        for kernel in supported_kernels() {
            let name = kernel.name();
            for n in [1, 5, 40, 157] {
                // Squared norms of 1 + 4.8e-7 and 1 + 4e-6.
                for (x, scaled) in [
                    (1.0 + 2.0 * f32::EPSILON, false),
                    (1.000002, true),
                ] {
                    let mut v = vec![0f32; n];
                    v[n - 1] = x;
                    kernel.normalize(&mut v);
                    assert_eq!(
                        v[n - 1] == 1.0,
                        scaled,
                        "{name}, {n}-d, {x}: {}",
                        v[n - 1]
                    );
                }
            }
        }
    }

    #[test]
    fn normalize_leaves_a_vector_with_no_direction() {
        for kernel in supported_kernels() {
            for n in [0, 3, 40, 157] {
                // Zero, a norm that overflows, NaN and infinity in
                // the body and in the tail.
                let mut cases = vec![vec![0f32; n], vec![3e20; n]];
                for at in [0, n.saturating_sub(1)] {
                    for x in [f32::NAN, f32::INFINITY] {
                        let mut v = vec![0.5f32; n];
                        if let Some(slot) = v.get_mut(at) {
                            *slot = x;
                        }
                        cases.push(v);
                    }
                }
                for v in cases {
                    let mut got = v.clone();
                    kernel.normalize(&mut got);
                    assert_eq!(
                        bits(&got),
                        bits(&v),
                        "{}, {v:?}",
                        kernel.name()
                    );
                }
            }
        }
    }

    #[test]
    fn normalize_is_the_best_kernel() {
        let mut rng = Rng(0x5EED_0006);
        let v: Vec<f32> = (0..768).map(|_| rng.unit()).collect();
        let (mut got, mut want) = (v.clone(), v);
        normalize(&mut got);
        Kernel::best().normalize(&mut want);
        assert_eq!(bits(&got), bits(&want));
    }

    /// The FP16 `h` (not infinity or NaN) as the `f32` it equals,
    /// from the definition of binary16: `frac x 2^-24` for a
    /// subnormal, else `(1024 + frac) x 2^(exp - 25)`.
    fn fp16_value(h: u16) -> f32 {
        let exp = i32::from((h >> 10) & 0x1f);
        let frac = f32::from(h & 0x3ff);
        let x = if exp == 0 {
            frac * 2f32.powi(-24)
        } else {
            (1024.0 + frac) * 2f32.powi(exp - 25)
        };

        if h & 0x8000 == 0 {
            x
        } else {
            -x
        }
    }

    /// A row of `n` random finite FP16s, of any magnitude an FP16
    /// has for `wide`, else of an embedding's (below 1): its bytes
    /// from `offset` on, and the `f32`s they equal.
    fn fp16s_row(
        rng: &mut Rng,
        n: usize,
        wide: bool,
        offset: usize,
    ) -> (Vec<u8>, Vec<f32>) {
        let mut bytes = vec![0xA5; offset];
        let mut values = Vec::with_capacity(n);
        for _ in 0..n {
            let bits = rng.next_u64() as u16;
            let exp = (bits >> 10) & 0x1f;
            // Exponent 31 is infinity or NaN, 15 on is 1 or more.
            let exp = if wide {
                exp.min(30)
            } else {
                exp % 15
            };
            let h = (bits & 0x83ff) | (exp << 10);
            bytes.extend(h.to_ne_bytes());
            values.push(fp16_value(h));
        }

        (bytes, values)
    }

    fn fp16s_kernels() -> impl Iterator<Item = Kernel> {
        supported_kernels().filter(|k| k.reads_fp16s())
    }

    /// The dispatch check's row holds the FP16s of its `b`, of
    /// either sign.
    #[test]
    fn exact_fp16_is_the_fp16_of_the_dispatch_checks_values() {
        for x in [1.5f32, 1.25, 1.0, 0.75, 0.5] {
            assert_eq!(fp16_value(exact_fp16(x)), x);
            assert_eq!(fp16_value(exact_fp16(-x)), -x);
        }
    }

    /// Each FP16s path against its own `f32` path on the values
    /// the FP16s equal: the same bits at every length (so every
    /// loop stage and tail), from any byte offset, for FP16s of
    /// any magnitude and for an embedding's.
    #[test]
    fn a_fp16s_path_gives_its_f32_paths_bits_at_every_length() {
        let mut rng = Rng(0x5EED_0006);
        let dims = (0..=300).chain(DIMS).chain(TAIL_DIMS);

        for dim in dims {
            for wide in [false, true] {
                let offset = (rng.next_u64() % 8) as usize;
                let q = vector(&mut rng, dim, Shape::MixedSigns, 0);
                let (bytes, row) =
                    fp16s_row(&mut rng, dim, wide, offset);
                let h = &bytes[offset..];
                for kernel in fp16s_kernels() {
                    // SAFETY: a supported kernel that reads FP16s.
                    let got = unsafe {
                        [
                            kernel.l2_sq_fp16s_unchecked(&q, h),
                            kernel.dot_fp16s_unchecked(&q, h),
                            kernel.cosine_fp16s_unchecked(&q, h),
                        ]
                    };
                    let want = [
                        kernel.l2_sq(&q, &row),
                        kernel.dot(&q, &row),
                        kernel.cosine(&q, &row),
                    ];
                    assert_eq!(
                        got.map(f32::to_bits),
                        want.map(f32::to_bits),
                        "{} dim {dim} wide {wide} offset {offset}: \
                         {got:?}, the f32 path {want:?}",
                        kernel.name()
                    );
                }
            }
        }
    }

    /// An infinite or NaN FP16 reaches the result from the body and
    /// from the tail, as an `f32` one does.
    #[test]
    fn non_finite_fp16s_propagate_from_body_and_tail() {
        for kernel in fp16s_kernels() {
            let name = kernel.name();
            for dim in [3usize, 16, 70, 768, 2000] {
                for at in [0, dim / 2, dim - 1] {
                    let a = vec![1.0f32; dim];
                    // FP16s of 0.5, but `bad` at `at`.
                    let row = |bad: u16| -> Vec<u8> {
                        (0..dim)
                            .flat_map(|i| {
                                let h = if i == at {
                                    bad
                                } else {
                                    0x3800
                                };
                                h.to_ne_bytes()
                            })
                            .collect()
                    };
                    let (nan, inf) = (row(0x7e00), row(0x7c00));
                    // SAFETY: a supported kernel that reads FP16s.
                    unsafe {
                        assert!(
                            kernel
                                .l2_sq_fp16s_unchecked(&a, &nan)
                                .is_nan(),
                            "{name} l2 nan dim {dim} at {at}"
                        );
                        assert!(
                            kernel
                                .dot_fp16s_unchecked(&a, &nan)
                                .is_nan(),
                            "{name} dot nan dim {dim} at {at}"
                        );
                        assert!(
                            kernel
                                .cosine_fp16s_unchecked(&a, &nan)
                                .is_nan(),
                            "{name} cos nan dim {dim} at {at}"
                        );
                        assert_eq!(
                            kernel.l2_sq_fp16s_unchecked(&a, &inf),
                            f32::INFINITY,
                            "{name} l2 inf dim {dim} at {at}"
                        );
                        assert_eq!(
                            kernel.dot_fp16s_unchecked(&a, &inf),
                            f32::INFINITY,
                            "{name} dot inf dim {dim} at {at}"
                        );
                    }
                }
            }
        }
    }

    /// The entry points are the best kernel's FP16s path, `None`
    /// where it has none. On CI it has one, so the tests above
    /// compare it.
    #[test]
    fn fp16s_entry_points_are_the_best_kernel() {
        let mut rng = Rng(0x5EED_0007);
        let q = vector(&mut rng, 768, Shape::MixedSigns, 0);
        let (h, _) = fp16s_row(&mut rng, 768, false, 0);
        let best = Kernel::best();
        let got = [
            l2_sq_fp16s(&q, &h),
            dot_fp16s(&q, &h),
            cosine_fp16s(&q, &h),
        ];
        if cfg!(all(
            target_arch = "aarch64",
            target_endian = "little"
        )) || std::env::var_os("CI").is_some()
        {
            assert!(best.reads_fp16s(), "{}", best.name());
        }
        // SAFETY: only where the kernel reads FP16s.
        let want = best.reads_fp16s().then(|| unsafe {
            [
                best.l2_sq_fp16s_unchecked(&q, &h),
                best.dot_fp16s_unchecked(&q, &h),
                best.cosine_fp16s_unchecked(&q, &h),
            ]
        });
        match want {
            Some(want) => assert_eq!(
                got.map(|x| x.map(f32::to_bits)),
                want.map(|x| Some(x.to_bits()))
            ),
            None => assert_eq!(got, [None; 3]),
        }
    }

    #[test]
    #[should_panic(expected = "the scalar path reads no FP16s")]
    fn the_scalar_path_reads_no_fp16s() {
        assert!(!Kernel::Scalar.reads_fp16s());
        // SAFETY: the scalar path needs no CPU feature.
        unsafe {
            Kernel::Scalar.dot_fp16s_unchecked(&[0.0; 2], &[0; 4])
        };
    }

    /// Every pair of a tile against an f64 oracle, at lengths with
    /// and without a tail chunk; and the same bits for a pair in
    /// any slot of the tile (a caller's grid cannot change it). The
    /// portable path too: CI's CPUs never dispatch to it.
    #[test]
    fn dot_tile_sums_each_pair_alike_in_any_slot() {
        check_tile(dot_tile);
        check_tile(dot_tile_portable);
    }

    /// The SIMD paths read the columns by pointer, as far as the
    /// rows go: each path refuses a shorter one.
    #[test]
    fn dot_tile_refuses_unequal_lengths() {
        type Tile = fn(
            &TileRows<'_>,
            [&[f32]; TILE_COLS],
        ) -> [[f32; TILE_COLS]; TILE_ROWS];
        let paths: [Tile; 2] = [dot_tile, dot_tile_portable];
        for path in paths {
            let refused = std::panic::catch_unwind(|| {
                let mut cs: [&[f32]; TILE_COLS] =
                    [&[0.0; 16]; TILE_COLS];
                cs[TILE_COLS - 1] = &[0.0; 8];

                path(&TileRows::new([&[0.0; 16]; TILE_ROWS]), cs)
            });
            assert!(refused.is_err());
        }
    }

    fn check_tile(
        dot_tile: impl Fn(
            &TileRows<'_>,
            [&[f32]; TILE_COLS],
        ) -> [[f32; TILE_COLS]; TILE_ROWS]
    ) {
        let mut rng = Rng(0x5EED_0005);

        for n in 0..=40 {
            let vs: Vec<Vec<f32>> = (0..TILE_ROWS + TILE_COLS)
                .map(|_| (0..n).map(|_| rng.unit()).collect())
                .collect();
            let xs = [&vs[0][..], &vs[1][..], &vs[2][..], &vs[3][..]];
            let cs: [&[f32]; TILE_COLS] =
                std::array::from_fn(|j| &vs[TILE_ROWS + j][..]);
            let got = dot_tile(&TileRows::new(xs), cs);
            for (r, x) in xs.iter().enumerate() {
                for (j, c) in cs.iter().enumerate() {
                    let want: f64 = x
                        .iter()
                        .zip(*c)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    assert!(
                        (f64::from(got[r][j]) - want).abs() <= 1e-5,
                        "n {n}, pair ({r}, {j})"
                    );
                }
            }
            // Rows and columns rotated one slot.
            let moved = dot_tile(
                &TileRows::new([xs[3], xs[0], xs[1], xs[2]]),
                std::array::from_fn(|j| cs[(j + 1) % TILE_COLS]),
            );
            for r in 0..TILE_ROWS {
                for j in 0..TILE_COLS {
                    assert_eq!(
                        moved[(r + 1) % TILE_ROWS]
                            [(j + TILE_COLS - 1) % TILE_COLS]
                            .to_bits(),
                        got[r][j].to_bits(),
                        "n {n}, pair ({r}, {j})"
                    );
                }
            }
        }
    }
}
