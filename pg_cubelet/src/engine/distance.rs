//! Exact f32 kernels behind `metric.rs`: squared L2, dot product and
//! cosine distance, dispatched once per process to AVX-512F,
//! AVX2+FMA, NEON or a portable path. Every path keeps at least 16
//! independent accumulator lanes, so no add waits on the previous
//! one.

#![cfg_attr(not(test), allow(dead_code))]

use std::sync::OnceLock;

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

/// Rows and vectors one [`dot_tile`] takes. The tile holds as many
/// sums as keep the FMA units busy: 12 on x86_64 (two units, 5
/// cycles an FMA on Zen 2, and all 16 registers with the loads), 16
/// half-width ones on aarch64 (four units, 4 cycles on an M1).
pub(crate) const TILE_ROWS: usize = 4;
pub(crate) const TILE_COLS: usize = if cfg!(target_arch = "x86_64") {
    3
} else {
    2
};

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
    let n = xs.xs[0].len();
    assert!(
        cs.iter().all(|v| v.len() == n),
        "pg_cubelet: dot_tile of unequal lengths"
    );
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

/// The x86_64 features [`tile_fma`] checks, for `cubelet.doctor()`
/// to name; its tests hold the two in step.
pub(crate) const TILE_NEEDS: &[&str] = &["avx2", "fma"];

#[cfg(target_arch = "x86_64")]
fn tile_fma() -> bool {
    static FMA: OnceLock<bool> = OnceLock::new();

    *FMA.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    })
}

/// The path [`dot_tile`] takes (k-means' assignment), if not the
/// portable one. It has no check against the scalar code: it is
/// tested against an `f64` oracle instead.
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

        // SAFETY: callers pass a supported kernel; scalar is always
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
            }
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
    /// for `cubelet.doctor()` to name; its tests hold the two in
    /// step.
    pub(crate) fn needs(self) -> &'static [&'static str] {
        match self {
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => &["avx2", "fma"],
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => &["avx512f"],
            _ => &[],
        }
    }

    pub(crate) fn supported(self) -> bool {
        match self {
            Kernel::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => {
                is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => is_x86_feature_detected!("avx512f"),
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
                    && is_x86_feature_detected!("avx512vpopcntdq")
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
}

/// The best kernel, and the ones skipped, resolved once per process.
/// `scan::report_rejected_paths` logs the skipped ones (this file
/// has no pgrx: the bench includes it).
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
                };
            }
            rejected.push(kernel);
        }
        Detected {
            best: Kernel::Scalar,
            rejected,
        }
    })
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

    /// Eight sums, so that a chunk's FMA does not wait on the one
    /// before: at 5 cycles an FMA (Zen 2, Haswell) four held a
    /// chunk to 1.25 cycles, where its two loads take one.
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
            let mut acc = [_mm256_setzero_ps(); 8];
            let mut i = 0;
            while i + 64 <= n {
                for (j, s) in acc.iter_mut().enumerate() {
                    let x = _mm256_loadu_ps(pa.add(i + 8 * j));
                    let y = _mm256_loadu_ps(pb.add(i + 8 * j));
                    *s = step256::<L2>(x, y, *s);
                }
                i += 64;
            }
            // Under 8 chunks are left: one a sum, so none waits.
            for s in &mut acc {
                if i + 8 > n {
                    break;
                }
                let x = _mm256_loadu_ps(pa.add(i));
                let y = _mm256_loadu_ps(pb.add(i));
                *s = step256::<L2>(x, y, *s);
                i += 8;
            }
            let lo = _mm256_add_ps(
                _mm256_add_ps(acc[0], acc[1]),
                _mm256_add_ps(acc[2], acc[3]),
            );
            let hi = _mm256_add_ps(
                _mm256_add_ps(acc[4], acc[5]),
                _mm256_add_ps(acc[6], acc[7]),
            );
            let mut total = hsum256(_mm256_add_ps(lo, hi));
            while i < n {
                total += term::<L2>(*pa.add(i), *pb.add(i));
                i += 1;
            }
            total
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

    /// Every pair of a tile against an f64 oracle, at lengths with
    /// and without a tail chunk; and the same bits for a pair in
    /// any slot of the tile (a caller's grid cannot change it). The
    /// portable path too: CI's CPUs never dispatch to it.
    #[test]
    fn dot_tile_sums_each_pair_alike_in_any_slot() {
        check_tile(dot_tile);
        check_tile(dot_tile_portable);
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
