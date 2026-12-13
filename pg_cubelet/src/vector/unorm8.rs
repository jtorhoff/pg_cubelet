//! `precision = f8unit`'s component: an 8-bit UNORM `u = b / 255`
//! over [0, 1], read as `x = 2u - 1` over [-1, 1] (a step of 2/255;
//! no code is 0, which reads as +1/255). One at a time, and a row at
//! a time by NEON or AVX2 ([`cpu`]), byte for byte the same. No pgrx,
//! so `bench/vector/kernels` can include this file.

/// A component held as one byte: see the module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FP8Unit(pub(crate) u8);

impl FP8Unit {
    pub(crate) const ZERO: FP8Unit = FP8Unit(0);

    #[cfg(test)]
    pub(crate) fn from_bits(bits: u8) -> FP8Unit {
        FP8Unit(bits)
    }

    /// The byte nearest `255 u` for `u = (x + 1) / 2`, ties to even
    /// (`255 u` is exact in `f64`); below 0 and NaN 0, past 1 255.
    /// Branch-free: `as u8` saturates, NaN to 0, which is the clamp.
    pub(crate) fn encode(x: f32) -> FP8Unit {
        FP8Unit(
            (f64::from((x + 1.0) * 0.5) * 255.0).round_ties_even()
                as u8,
        )
    }

    /// `2 b / 255 - 1`, the division rounded once.
    pub(crate) fn decode(self) -> f32 {
        f32::from(self.0) / 255.0 * 2.0 - 1.0
    }

    /// `held`'s bytes, borrowed as long.
    fn bytes(held: &[FP8Unit]) -> &[u8] {
        // SAFETY: `FP8Unit` is a transparent `u8`: same size, the
        // same bytes, no alignment.
        unsafe {
            std::slice::from_raw_parts(
                held.as_ptr().cast(),
                held.len(),
            )
        }
    }

    fn bytes_mut(held: &mut [FP8Unit]) -> &mut [u8] {
        // SAFETY: as `bytes`, and every byte is an `FP8Unit`.
        unsafe {
            std::slice::from_raw_parts_mut(
                held.as_mut_ptr().cast(),
                held.len(),
            )
        }
    }
}

/// `xs` encoded into `out`, which holds as many: eight at a time by
/// the CPU where it can, the rest by [`FP8Unit::encode`], the same
/// bytes either way.
pub(crate) fn f32s_to_unorm8(
    xs: &[f32],
    out: &mut [FP8Unit],
) {
    assert_eq!(xs.len(), out.len()); // internal
    let done = cpu::encode(xs, FP8Unit::bytes_mut(out));
    for (o, &x) in out[done..].iter_mut().zip(&xs[done..]) {
        *o = FP8Unit::encode(x);
    }
}

/// `held` decoded into `out`, which holds as many: eight at a time by
/// the CPU where it can, the rest by [`FP8Unit::decode`], the same
/// values either way.
pub(crate) fn unorm8_to_f32s(
    held: &[FP8Unit],
    out: &mut [f32],
) {
    assert_eq!(held.len(), out.len()); // internal
    let done = cpu::decode(FP8Unit::bytes(held), out);
    for (x, &b) in out[done..].iter_mut().zip(&held[done..]) {
        *x = b.decode();
    }
}

/// NEON (the aarch64 baseline), eight components a step; each
/// returns the components done, a multiple of 8.
///
/// The encode rounds `p = 255 t` (`t = (x + 1) / 2`, as the scalar
/// computes it) in `f32`, then corrects it to the nearest of the
/// exact product, which `f64` holds: `fma(t, 255, -p)` is the exact
/// residual `e`, and the rounded `p` can differ from the exact one's
/// nearest integer only when `p` lands on a half (a rounding to a
/// half from either side). There `e`'s sign picks the side, and a
/// zero `e` is a true tie, to even. Then `max` with 0 (NaN to 0)
/// and `min` with 255.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod cpu {
    use std::arch::aarch64::*;

    /// NEON is the aarch64 baseline.
    #[cfg(test)]
    pub(super) fn available() -> bool {
        true
    }

    pub(super) fn encode(
        xs: &[f32],
        out: &mut [u8],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: NEON is baseline. `i + 8 <= out.len() ==
            // xs.len()`: the 8 `f32`s read and 8 bytes written are
            // in bounds, aligned as their slices.
            unsafe {
                let low = nearest(vld1q_f32(xs.as_ptr().add(i)));
                let high = nearest(vld1q_f32(xs.as_ptr().add(i + 4)));
                let words =
                    vcombine_u16(vmovn_u32(low), vmovn_u32(high));
                vst1_u8(out.as_mut_ptr().add(i), vmovn_u16(words));
            }
        }
        n
    }

    /// The scalar encode of 4 lanes, as `u32`s in 0..=255.
    ///
    /// # Safety
    /// NEON (baseline).
    #[inline(always)]
    unsafe fn nearest(x: float32x4_t) -> uint32x4_t {
        // SAFETY: register arithmetic only.
        unsafe {
            let t = vmulq_n_f32(vaddq_f32(x, vdupq_n_f32(1.0)), 0.5);
            let k = vdupq_n_f32(255.0);
            let p = vmulq_f32(t, k);
            let e = vfmaq_f32(vnegq_f32(p), t, k);
            let half = vceqq_f32(
                vsubq_f32(p, vrndmq_f32(p)),
                vdupq_n_f32(0.5),
            );
            let up = vandq_u32(half, vcgtq_f32(e, vdupq_n_f32(0.0)));
            let down =
                vandq_u32(half, vcltq_f32(e, vdupq_n_f32(0.0)));
            let r = vrndnq_f32(p);
            let r = vbslq_f32(up, vaddq_f32(p, vdupq_n_f32(0.5)), r);
            let r =
                vbslq_f32(down, vsubq_f32(p, vdupq_n_f32(0.5)), r);
            let r = vminq_f32(
                vmaxnmq_f32(r, vdupq_n_f32(0.0)),
                vdupq_n_f32(255.0),
            );
            vcvtq_u32_f32(r)
        }
    }

    pub(super) fn decode(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: NEON is baseline. `i + 8 <= out.len() ==
            // bytes.len()`: in bounds, aligned as their slices.
            unsafe {
                let w = vmovl_u8(vld1_u8(bytes.as_ptr().add(i)));
                let low = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));
                let high = vcvtq_f32_u32(vmovl_high_u16(w));
                vst1q_f32(out.as_mut_ptr().add(i), scale(low));
                vst1q_f32(out.as_mut_ptr().add(i + 4), scale(high));
            }
        }
        n
    }

    /// `b / 255 * 2 - 1`, as the scalar rounds it.
    ///
    /// # Safety
    /// NEON (baseline).
    #[inline(always)]
    unsafe fn scale(b: float32x4_t) -> float32x4_t {
        // SAFETY: register arithmetic only.
        unsafe {
            vsubq_f32(
                vmulq_n_f32(vdivq_f32(b, vdupq_n_f32(255.0)), 2.0),
                vdupq_n_f32(1.0),
            )
        }
    }
}

/// AVX2 and FMA, where detected, eight components a step; each
/// returns the components done, a multiple of 8. The encode is the
/// NEON one's (see there).
#[cfg(target_arch = "x86_64")]
mod cpu {
    use std::arch::x86_64::*;

    /// Whether this CPU has the path: AVX2 and FMA.
    pub(super) fn available() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    }

    pub(super) fn encode(
        xs: &[f32],
        out: &mut [u8],
    ) -> usize {
        if !available() {
            return 0;
        }
        // SAFETY: both features detected.
        unsafe { encode_avx2(xs, out) }
    }

    pub(super) fn decode(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        if !available() {
            return 0;
        }
        // SAFETY: both features detected.
        unsafe { decode_avx2(bytes, out) }
    }

    /// # Safety
    /// The CPU has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn encode_avx2(
        xs: &[f32],
        out: &mut [u8],
    ) -> usize {
        let n = out.len() / 8 * 8;
        let (one, half, zero, k) = (
            _mm256_set1_ps(1.0),
            _mm256_set1_ps(0.5),
            _mm256_setzero_ps(),
            _mm256_set1_ps(255.0),
        );
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= out.len() == xs.len()`: the 8 `f32`s
            // read and 8 bytes written are in bounds; `loadu` and
            // `storel` take any alignment.
            unsafe {
                let x = _mm256_loadu_ps(xs.as_ptr().add(i));
                let t = _mm256_mul_ps(_mm256_add_ps(x, one), half);
                let p = _mm256_mul_ps(t, k);
                let e = _mm256_fmsub_ps(t, k, p);
                let on_half = _mm256_cmp_ps::<_CMP_EQ_OQ>(
                    _mm256_sub_ps(p, _mm256_floor_ps(p)),
                    half,
                );
                let up = _mm256_and_ps(
                    on_half,
                    _mm256_cmp_ps::<_CMP_GT_OQ>(e, zero),
                );
                let down = _mm256_and_ps(
                    on_half,
                    _mm256_cmp_ps::<_CMP_LT_OQ>(e, zero),
                );
                let r = _mm256_round_ps::<
                    { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                >(p);
                let r =
                    _mm256_blendv_ps(r, _mm256_add_ps(p, half), up);
                let r =
                    _mm256_blendv_ps(r, _mm256_sub_ps(p, half), down);
                // `max` gives its second operand for a NaN: 0.
                let r = _mm256_min_ps(_mm256_max_ps(r, zero), k);
                let words = _mm256_cvttps_epi32(r);
                let w = _mm_packus_epi32(
                    _mm256_castsi256_si128(words),
                    _mm256_extracti128_si256::<1>(words),
                );
                _mm_storel_epi64(
                    out.as_mut_ptr().add(i).cast(),
                    _mm_packus_epi16(w, w),
                );
            }
        }
        n
    }

    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn decode_avx2(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        let n = out.len() / 8 * 8;
        let (k, two, one) = (
            _mm256_set1_ps(255.0),
            _mm256_set1_ps(2.0),
            _mm256_set1_ps(1.0),
        );
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= out.len() == bytes.len()`: in
            // bounds; `loadl` and `storeu` take any alignment.
            unsafe {
                let b = _mm_loadl_epi64(bytes.as_ptr().add(i).cast());
                let f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
                let x = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_div_ps(f, k), two),
                    one,
                );
                _mm256_storeu_ps(out.as_mut_ptr().add(i), x);
            }
        }
        n
    }
}

/// Neither: [`FP8Unit::encode`] and [`FP8Unit::decode`] do every
/// component.
#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
mod cpu {
    #[cfg(test)]
    pub(super) fn available() -> bool {
        false
    }

    pub(super) fn encode(
        _: &[f32],
        _: &mut [u8],
    ) -> usize {
        0
    }

    pub(super) fn decode(
        _: &[u8],
        _: &mut [f32],
    ) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inputs the encodes are compared on: every 65,521st `f32`
    /// bit pattern (NaN, infinities, subnormals of both signs), a
    /// fine grid over [-1.1, 1.1], each code's value, and every
    /// `f32` within 64 ulps of a value whose `255 t` is a half,
    /// where the `f32` product needs its correction.
    fn encode_inputs() -> Vec<f32> {
        let mut xs: Vec<f32> = (0..=u32::MAX)
            .step_by(65_521)
            .map(f32::from_bits)
            .collect();
        xs.extend((0..=22_000).map(|i| i as f32 / 10_000.0 - 1.1));
        for k in 0..=255u8 {
            xs.push(FP8Unit(k).decode());
        }
        for k in 0..255u32 {
            let x = ((f64::from(k) + 0.5) / 255.0 * 2.0 - 1.0) as f32;
            for d in -64i32..=64 {
                xs.push(f32::from_bits(
                    x.to_bits().wrapping_add_signed(d),
                ));
            }
        }
        xs.extend([
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            0.0,
            -0.0,
            1.0,
            -1.0,
        ]);
        xs
    }

    fn scalar(xs: &[f32]) -> Vec<u8> {
        xs.iter().map(|&x| FP8Unit::encode(x).0).collect()
    }

    /// On CI the CPU path must run, so the tests below compare it,
    /// not the scalar code with itself: NEON on aarch64; AVX2 and
    /// FMA on x86_64, which every CI runner has.
    #[test]
    fn the_cpu_path_runs_on_ci() {
        if cfg!(target_arch = "aarch64")
            || std::env::var_os("CI").is_some()
        {
            assert!(
                cpu::available(),
                "no CPU path for f8unit here: the equivalence tests \
                 would compare the scalar code with itself"
            );
        }
    }

    /// The CPU's encode, called alone, does every whole step of
    /// eight and gives the scalar's bytes.
    #[test]
    fn the_cpu_encode_gives_the_scalar_bytes() {
        let xs = encode_inputs();
        let want = scalar(&xs);
        let mut got = vec![0u8; xs.len()];
        let done = cpu::encode(&xs, &mut got);
        if !cpu::available() {
            assert_eq!(done, 0);
            return;
        }
        assert_eq!(done, xs.len() / 8 * 8);
        for i in 0..done {
            assert_eq!(
                got[i],
                want[i],
                "{:#010x} ({:e})",
                xs[i].to_bits(),
                xs[i]
            );
        }
    }

    /// The CPU's decode, called alone, does every whole step of
    /// eight and gives the scalar's bits for every byte.
    #[test]
    fn the_cpu_decode_gives_the_scalar_bits() {
        let bytes: Vec<u8> =
            (0..=255u8).cycle().take(256 * 3).collect();
        let mut got = vec![0f32; bytes.len()];
        let done = cpu::decode(&bytes, &mut got);
        if !cpu::available() {
            assert_eq!(done, 0);
            return;
        }
        assert_eq!(done, bytes.len());
        for (b, x) in bytes.iter().zip(&got) {
            assert_eq!(
                x.to_bits(),
                FP8Unit(*b).decode().to_bits(),
                "byte {b}"
            );
        }
    }

    /// Row by row, any length (the CPU's steps, then a scalar tail)
    /// and any start, the dispatched encode and decode are the scalar
    /// ones.
    #[test]
    fn rows_of_any_length_match_the_scalar_code() {
        let xs = encode_inputs();
        let want = scalar(&xs);
        for start in [0, 1, 3, 7] {
            for len in 0..=33 {
                let row = &xs[start..start + len];
                let mut out = vec![FP8Unit::ZERO; len];
                f32s_to_unorm8(row, &mut out);
                let got: Vec<u8> = out.iter().map(|b| b.0).collect();
                assert_eq!(
                    got,
                    &want[start..start + len],
                    "{start}+{len}"
                );
                let mut back = vec![0f32; len];
                unorm8_to_f32s(&out, &mut back);
                for (b, x) in out.iter().zip(&back) {
                    assert_eq!(x.to_bits(), b.decode().to_bits());
                }
            }
        }
        let mut all = vec![FP8Unit::ZERO; xs.len()];
        f32s_to_unorm8(&xs, &mut all);
        assert!(all.iter().map(|b| b.0).eq(want));
    }
}
