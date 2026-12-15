//! `precision = f8unit`'s component: an 8-bit UNORM `u = b / 255`
//! over [0, 1], read as `x = 2u - 1` over [-1, 1] (a step of 2/255;
//! no code is 0, which reads as +1/255). One at a time, and a row at
//! a time by NEON or AVX2 + FMA ([`cpu`]), byte for byte the same.
//! No pgrx, so `bench/vector/kernels` can include this file.

use std::sync::OnceLock;

/// A component held as one byte: see the module. Every byte is a
/// code: the slice casts below and the spill file's reads rely on
/// it, so reserving one would break them. `Default` is byte 0,
/// [`NEG_ONE`](Self::NEG_ONE): filler for scratch, not a zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FP8Unit(pub(crate) u8);

impl FP8Unit {
    /// Byte 0, which reads as -1: no code reads as 0.
    pub(crate) const NEG_ONE: FP8Unit = FP8Unit(0);

    /// The byte nearest `255 u` for `u = (x + 1) / 2`, ties to even
    /// (`255 u` is exact in `f64`); below 0 and NaN 0, past 1 255.
    /// Branch-free: `as u8` saturates, NaN to 0, which is the clamp.
    pub(crate) fn encode(x: f32) -> FP8Unit {
        FP8Unit(
            (f64::from((x + 1.0) * 0.5) * 255.0).round_ties_even()
                as u8,
        )
    }

    /// `b / 255 * 2 - 1` in `f32`, each step rounded as written (the
    /// `- 1` too, for codes 1 to 63); the CPU paths keep that order.
    pub(crate) fn decode(self) -> f32 {
        f32::from(self.0) / 255.0 * 2.0 - 1.0
    }

    /// `held`'s bytes, borrowed as long.
    fn bytes(held: &[FP8Unit]) -> &[u8] {
        // SAFETY: `FP8Unit` is a transparent `u8`: the same size,
        // bytes and alignment (1).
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
    let bytes = FP8Unit::bytes_mut(out);
    let done = if cpu_serves() {
        8 * cpu::encode(
            xs.as_chunks::<8>().0,
            bytes.as_chunks_mut::<8>().0,
        )
    } else {
        0
    };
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
    let done = if cpu_serves() {
        8 * cpu::decode(
            FP8Unit::bytes(held).as_chunks::<8>().0,
            out.as_chunks_mut::<8>().0,
        )
    } else {
        0
    };
    for (x, &b) in out[done..].iter_mut().zip(&held[done..]) {
        *x = b.decode();
    }
}

/// The CPU's f8unit conversion this build uses, if any.
pub(crate) fn unorm8_cpu_path() -> Option<&'static str> {
    cpu::path().filter(|_| cpu_serves())
}

/// The CPU's conversion if it failed its check against the scalar
/// code and is not used (never on healthy hardware).
pub(crate) fn unorm8_cpu_rejected() -> Option<&'static str> {
    cpu::path().filter(|_| !cpu_serves())
}

/// `None` until the check has run in this process (a conversion,
/// [`unorm8_cpu_path`] or [`unorm8_cpu_rejected`] runs it); then
/// the latter's answer. It never runs the check itself.
pub(crate) fn unorm8_cpu_checked() -> Option<Option<&'static str>> {
    SERVES.get().map(|&serves| cpu::path().filter(|_| !serves))
}

/// Whether this build has a CPU conversion for this CPU family (the
/// CPU may still lack its features).
pub(crate) const UNORM8_CPU_BUILT: bool = cpu::BUILT;

/// The x86_64 features the CPU's conversion needs, for
/// `cubelet.doctor()` to name; its tests hold them in step with
/// [`cpu`]'s check.
pub(crate) const UNORM8_CPU_NEEDS: &[&str] = &["avx2", "fma"];

/// [`cpu_serves`], once resolved.
static SERVES: OnceLock<bool> = OnceLock::new();

/// Whether the CPU's conversion serves, resolved once per process:
/// the CPU has it and it gave the scalar code's bytes and values on
/// its check.
fn cpu_serves() -> bool {
    *SERVES.get_or_init(|| {
        cpu::path().is_some() && cpu_agrees_with_scalar()
    })
}

/// Through [`cpu`], eight a step, against the scalar code, bit for
/// bit: every byte decoded, and encoded each code's value, the
/// midpoints between codes, their neighbouring `f32`s, values out
/// of range and NaN.
fn cpu_agrees_with_scalar() -> bool {
    let bytes: Vec<u8> = (0..=u8::MAX).collect();
    let mut values = vec![0f32; bytes.len()];
    let decoded =
        cpu::decode(bytes.as_chunks().0, values.as_chunks_mut().0);
    let read = 8 * decoded == bytes.len()
        && bytes.iter().zip(&values).all(|(&b, x)| {
            x.to_bits() == FP8Unit(b).decode().to_bits()
        });
    let mut xs = Vec::new();
    for pair in values.windows(2) {
        let mid = (pair[0] + pair[1]) * 0.5;
        for x in [pair[0], mid] {
            xs.extend([x, x.next_up(), x.next_down()]);
        }
    }
    xs.extend([-2.0, 2.0, f32::NAN, f32::INFINITY, -0.0, 0.0]);
    xs.truncate(xs.len() / 8 * 8);
    let mut out = vec![0u8; xs.len()];
    let encoded =
        cpu::encode(xs.as_chunks().0, out.as_chunks_mut().0);
    read && 8 * encoded == xs.len()
        && xs
            .iter()
            .zip(&out)
            .all(|(&x, &b)| b == FP8Unit::encode(x).0)
}

/// NEON (the aarch64 baseline), on little-endian targets only:
/// eight components a step, as many steps as both sides hold; each
/// returns the steps done.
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

    pub(super) const BUILT: bool = true;

    pub(super) fn path() -> Option<&'static str> {
        Some("NEON")
    }

    pub(super) fn encode(
        xs: &[[f32; 8]],
        out: &mut [[u8; 8]],
    ) -> usize {
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `x` holds 8 `f32`s and `o` 8
            // bytes: the two loads and the store stay inside them.
            unsafe {
                let low = nearest(vld1q_f32(x.as_ptr()));
                let high = nearest(vld1q_f32(x.as_ptr().add(4)));
                let words =
                    vcombine_u16(vmovn_u32(low), vmovn_u32(high));
                vst1_u8(o.as_mut_ptr(), vmovn_u16(words));
            }
            n += 1;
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
        bytes: &[[u8; 8]],
        out: &mut [[f32; 8]],
    ) -> usize {
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `b` holds 8 bytes and `o` 8
            // `f32`s: the load and the two stores stay inside them.
            unsafe {
                let w = vmovl_u8(vld1_u8(b.as_ptr()));
                let low = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w)));
                let high = vcvtq_f32_u32(vmovl_high_u16(w));
                vst1q_f32(o.as_mut_ptr(), scale(low));
                vst1q_f32(o.as_mut_ptr().add(4), scale(high));
            }
            n += 1;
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

/// AVX2 and FMA, where detected, eight components a step, as many
/// steps as both sides hold; each returns the steps done. The encode
/// is the NEON one's (see there).
#[cfg(target_arch = "x86_64")]
mod cpu {
    use std::arch::x86_64::*;

    pub(super) const BUILT: bool = true;

    /// Whether this CPU has the path: AVX2 and FMA.
    fn available() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    }

    pub(super) fn path() -> Option<&'static str> {
        available().then_some("AVX2 + FMA")
    }

    pub(super) fn encode(
        xs: &[[f32; 8]],
        out: &mut [[u8; 8]],
    ) -> usize {
        if !available() {
            return 0;
        }
        // SAFETY: both features detected.
        unsafe { encode_avx2(xs, out) }
    }

    pub(super) fn decode(
        bytes: &[[u8; 8]],
        out: &mut [[f32; 8]],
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
        xs: &[[f32; 8]],
        out: &mut [[u8; 8]],
    ) -> usize {
        let (one, half, zero, k) = (
            _mm256_set1_ps(1.0),
            _mm256_set1_ps(0.5),
            _mm256_setzero_ps(),
            _mm256_set1_ps(255.0),
        );
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: `x` holds 8 `f32`s and `o` 8 bytes: the load
            // and the store stay inside them; `loadu` and `storel`
            // take any alignment.
            unsafe {
                let x = _mm256_loadu_ps(x.as_ptr());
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
                    o.as_mut_ptr().cast(),
                    _mm_packus_epi16(w, w),
                );
            }
            n += 1;
        }
        n
    }

    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn decode_avx2(
        bytes: &[[u8; 8]],
        out: &mut [[f32; 8]],
    ) -> usize {
        let (k, two, one) = (
            _mm256_set1_ps(255.0),
            _mm256_set1_ps(2.0),
            _mm256_set1_ps(1.0),
        );
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: `b` holds 8 bytes and `o` 8 `f32`s: the load
            // and the store stay inside them; `loadl` and `storeu`
            // take any alignment.
            unsafe {
                let b = _mm_loadl_epi64(b.as_ptr().cast());
                let f = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
                let x = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_div_ps(f, k), two),
                    one,
                );
                _mm256_storeu_ps(o.as_mut_ptr(), x);
            }
            n += 1;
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
    pub(super) const BUILT: bool = false;

    pub(super) fn path() -> Option<&'static str> {
        None
    }

    pub(super) fn encode(
        _: &[[f32; 8]],
        _: &mut [[u8; 8]],
    ) -> usize {
        0
    }

    pub(super) fn decode(
        _: &[[u8; 8]],
        _: &mut [[f32; 8]],
    ) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every `f32` within 64 steps of `next_up` / `next_down` of a
    /// value whose `255 t` is a half, where the `f32` product needs
    /// its correction (across zero into negative subnormals, not into
    /// the NaN patterns a bit offset reaches): around each of the 255
    /// halves in turn, so neighbouring inputs encode to neighbouring
    /// codes.
    fn ties() -> Vec<f32> {
        let mut xs = Vec::new();
        for k in 0..255u32 {
            let x = ((f64::from(k) + 0.5) / 255.0 * 2.0 - 1.0) as f32;
            let (mut below, mut above) = (x, x);
            let mut near = vec![x];
            for _ in 0..64 {
                below = below.next_down();
                above = above.next_up();
                near.push(below);
                near.push(above);
            }
            near.sort_by(f32::total_cmp);
            xs.extend(near);
        }
        xs
    }

    /// The inputs the encodes are compared on: every 65,521st `f32`
    /// bit pattern (NaNs, subnormals of both signs), a fine grid over
    /// [-1.1, 1.1], each code's value, [`ties`], and the specials
    /// (infinities among them).
    fn encode_inputs() -> Vec<f32> {
        let mut xs: Vec<f32> = (0..=u32::MAX)
            .step_by(65_521)
            .map(f32::from_bits)
            .collect();
        xs.extend((0..=22_000).map(|i| i as f32 / 10_000.0 - 1.1));
        for k in 0..=255u8 {
            xs.push(FP8Unit(k).decode());
        }
        xs.extend(ties());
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

    /// Where the CPU has the path, it passes its first-use check
    /// and serves: nothing is rejected on healthy hardware.
    #[test]
    fn the_cpu_path_passes_its_check() {
        assert!(cpu_agrees_with_scalar() || cpu::path().is_none());
        assert_eq!(cpu_serves(), cpu::path().is_some());
        assert_eq!(unorm8_cpu_rejected(), None);
        assert_eq!(unorm8_cpu_checked(), Some(None));
    }

    /// On CI the CPU path must run, so the tests below compare it,
    /// not the scalar code with itself: NEON on little-endian
    /// aarch64; AVX2 and FMA on x86_64, which every CI runner has.
    #[test]
    fn the_cpu_path_runs_on_ci() {
        let neon = cfg!(all(
            target_arch = "aarch64",
            target_endian = "little"
        ));
        if neon || std::env::var_os("CI").is_some() {
            assert!(
                cpu::path().is_some(),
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
        let steps =
            cpu::encode(xs.as_chunks().0, got.as_chunks_mut().0);
        if cpu::path().is_none() {
            assert_eq!(steps, 0);
            return;
        }
        assert_eq!(steps, xs.len() / 8);
        for i in 0..8 * steps {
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
        let steps =
            cpu::decode(bytes.as_chunks().0, got.as_chunks_mut().0);
        if cpu::path().is_none() {
            assert_eq!(steps, 0);
            return;
        }
        assert_eq!(8 * steps, bytes.len());
        for (b, x) in bytes.iter().zip(&got) {
            assert_eq!(
                x.to_bits(),
                FP8Unit(*b).decode().to_bits(),
                "byte {b}"
            );
        }
    }

    /// Steps of eight the shorter side lacks are not done: the
    /// bounds are the slices'.
    #[test]
    fn the_cpu_paths_stop_at_the_shorter_side() {
        let xs = [0.5f32; 24];
        let mut out = [[0u8; 8]; 2];
        let steps = cpu::encode(xs.as_chunks().0, &mut out);
        assert_eq!(
            steps,
            if cpu::path().is_some() {
                2
            } else {
                0
            }
        );
        let bytes = [7u8; 8];
        let mut back = [[0f32; 8]; 3];
        let steps = cpu::decode(bytes.as_chunks().0, &mut back);
        assert_eq!(
            steps,
            if cpu::path().is_some() {
                1
            } else {
                0
            }
        );
    }

    /// Row by row, any length (the CPU's steps, then a scalar tail)
    /// and any start, on inputs whose codes change from one to the
    /// next, corrections among them, the dispatched encode and decode
    /// are the scalar ones.
    #[test]
    fn rows_of_any_length_match_the_scalar_code() {
        // From the window of half `37 j mod 255` at offset `j mod
        // 129`: each next input is about another half, so the codes
        // differ from one to the next, and every offset (the
        // corrected inputs among them) comes up.
        let ties = ties();
        let xs: Vec<f32> = (0..1_000)
            .map(|j| ties[129 * (37 * j % 255) + j % 129])
            .collect();
        let want = scalar(&xs);
        for start in [0, 1, 3, 7, 64, 130] {
            for len in 0..=33 {
                let row = &xs[start..start + len];
                let codes = &want[start..start + len];
                assert!(
                    len < 2 || codes.windows(2).any(|w| w[0] != w[1]),
                    "{start}+{len}: one code"
                );
                let mut out = vec![FP8Unit::NEG_ONE; len];
                f32s_to_unorm8(row, &mut out);
                let got: Vec<u8> = out.iter().map(|b| b.0).collect();
                assert_eq!(got, codes, "{start}+{len}");
                let mut back = vec![0f32; len];
                unorm8_to_f32s(&out, &mut back);
                for (b, x) in out.iter().zip(&back) {
                    assert_eq!(
                        x.to_bits(),
                        b.decode().to_bits(),
                        "{start}+{len}"
                    );
                }
            }
        }
        let all = encode_inputs();
        let mut held = vec![FP8Unit::NEG_ONE; all.len()];
        f32s_to_unorm8(&all, &mut held);
        assert!(held.iter().map(|b| b.0).eq(scalar(&all)));
    }
}
