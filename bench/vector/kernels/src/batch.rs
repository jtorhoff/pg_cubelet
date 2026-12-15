//! Prototypes beside pg_cubelet's one-pair kernels, for the
//! `distance` bench: one query against four centroids a call, and
//! the cosine sums with more accumulators or without the query's own
//! norm. Nothing in the extension uses them.

/// One SIMD width's prototypes. Slices of one call are of one
/// length; whole vectors are summed in SIMD, the tail one by one
/// (the extension's AVX-512 kernels mask it: at a `--dim` with a
/// tail these look a little worse than they could be).
macro_rules! prototypes {
    (
        $name:ident, $features:literal, $lanes:literal,
        $zero:expr, $load:ident, $add:ident, $sub:ident,
        $fma:expr, $sum:expr
    ) => {
        pub mod $name {
            #[cfg(target_arch = "aarch64")]
            use std::arch::aarch64::*;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::*;

            const LANES: usize = $lanes;

            /// `q`'s dot product with each of `cs`, or with `L2` the
            /// squared distance. `U` accumulators a centroid.
            ///
            /// # Safety
            /// The CPU has the module's features.
            #[target_feature(enable = $features)]
            pub unsafe fn four<const L2: bool, const U: usize>(
                q: &[f32],
                cs: [&[f32]; 4],
            ) -> [f32; 4] {
                let n = q.len();
                assert!(cs.iter().all(|c| c.len() == n));
                let mut acc = [[$zero; 4]; U];
                let mut i = 0;
                while i + LANES * U <= n {
                    for (u, acc) in acc.iter_mut().enumerate() {
                        let at = i + LANES * u;
                        let x = $load(q.as_ptr().add(at));
                        for (s, c) in acc.iter_mut().zip(cs) {
                            let y = $load(c.as_ptr().add(at));
                            *s = if L2 {
                                let d = $sub(x, y);
                                $fma(d, d, *s)
                            } else {
                                $fma(x, y, *s)
                            };
                        }
                    }
                    i += LANES * U;
                }
                while i + LANES <= n {
                    let x = $load(q.as_ptr().add(i));
                    for (s, c) in acc[0].iter_mut().zip(cs) {
                        let y = $load(c.as_ptr().add(i));
                        *s = if L2 {
                            let d = $sub(x, y);
                            $fma(d, d, *s)
                        } else {
                            $fma(x, y, *s)
                        };
                    }
                    i += LANES;
                }
                let mut out = [0f32; 4];
                for (j, (o, c)) in out.iter_mut().zip(cs).enumerate()
                {
                    let mut v = acc[0][j];
                    for a in &acc[1..] {
                        v = $add(v, a[j]);
                    }
                    *o = $sum(v);
                    for (&x, &y) in q[i..].iter().zip(&c[i..]) {
                        *o += if L2 {
                            (x - y) * (x - y)
                        } else {
                            x * y
                        };
                    }
                }
                out
            }

            /// `(a.b, a.a, b.b)`, `U` accumulators a sum; without
            /// `AA`, `a.a` is left 0.
            ///
            /// # Safety
            /// The CPU has the module's features.
            #[target_feature(enable = $features)]
            pub unsafe fn dot3<const AA: bool, const U: usize>(
                a: &[f32],
                b: &[f32],
            ) -> (f32, f32, f32) {
                let n = a.len();
                assert_eq!(b.len(), n);
                let mut acc = [[$zero; 3]; U];
                let mut i = 0;
                while i + LANES * U <= n {
                    for (u, s) in acc.iter_mut().enumerate() {
                        let at = i + LANES * u;
                        let x = $load(a.as_ptr().add(at));
                        let y = $load(b.as_ptr().add(at));
                        s[0] = $fma(x, y, s[0]);
                        if AA {
                            s[1] = $fma(x, x, s[1]);
                        }
                        s[2] = $fma(y, y, s[2]);
                    }
                    i += LANES * U;
                }
                while i + LANES <= n {
                    let x = $load(a.as_ptr().add(i));
                    let y = $load(b.as_ptr().add(i));
                    let s = &mut acc[0];
                    s[0] = $fma(x, y, s[0]);
                    if AA {
                        s[1] = $fma(x, x, s[1]);
                    }
                    s[2] = $fma(y, y, s[2]);
                    i += LANES;
                }
                let mut v = acc[0];
                for a in &acc[1..] {
                    for (v, &s) in v.iter_mut().zip(a) {
                        *v = $add(*v, s);
                    }
                }
                let mut out = ($sum(v[0]), $sum(v[1]), $sum(v[2]));
                for (&x, &y) in a[i..].iter().zip(&b[i..]) {
                    out.0 += x * y;
                    if AA {
                        out.1 += x * x;
                    }
                    out.2 += y * y;
                }
                out
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
prototypes!(
    avx2,
    "avx2,fma",
    8,
    _mm256_setzero_ps(),
    _mm256_loadu_ps,
    _mm256_add_ps,
    _mm256_sub_ps,
    |x, y, s| _mm256_fmadd_ps(x, y, s),
    |v: __m256| {
        let mut l = [0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), v);
        l.iter().sum::<f32>()
    }
);

#[cfg(target_arch = "x86_64")]
prototypes!(
    avx512,
    "avx512f",
    16,
    _mm512_setzero_ps(),
    _mm512_loadu_ps,
    _mm512_add_ps,
    _mm512_sub_ps,
    |x, y, s| _mm512_fmadd_ps(x, y, s),
    |v: __m512| _mm512_reduce_add_ps(v)
);

#[cfg(target_arch = "aarch64")]
prototypes!(
    neon,
    "neon",
    4,
    vdupq_n_f32(0.0),
    vld1q_f32,
    vaddq_f32,
    vsubq_f32,
    |x, y, s| vfmaq_f32(s, x, y),
    |v: float32x4_t| vaddvq_f32(v)
);
