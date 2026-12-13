//! IEEE 754-2008 binary16, `halfvec`'s component, to and from
//! `f32`: one at a time, and a row at a time by the CPU's own
//! conversion where it has one ([`cpu`]). No pgrx, so
//! `bench/vector/kernels` can include this file.

/// `bytes`' native-endian halves into `out`, which holds as many:
/// eight at a time by the CPU (`fcvtl` on aarch64, F16C on x86_64),
/// the rest by [`f16_to_f32`]. Both are exact; a signalling NaN may
/// come out quiet.
pub(crate) fn halves_to_f32(
    bytes: &[u8],
    out: &mut [f32],
) {
    assert_eq!(bytes.len(), 2 * out.len()); // internal
    let done = cpu::from_halves(bytes, out);
    let (halves, _) = bytes[2 * done..].as_chunks::<2>();
    for (x, &h) in out[done..].iter_mut().zip(halves) {
        *x = f16_to_f32(u16::from_ne_bytes(h));
    }
}

/// [`halves_to_f32`] for halves held as `u16`s.
pub(crate) fn u16s_to_f32(
    halves: &[u16],
    out: &mut [f32],
) {
    // SAFETY: the `u16`s' own bytes, borrowed as long; a `u8` needs
    // no alignment.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            halves.as_ptr().cast::<u8>(),
            size_of_val(halves),
        )
    };
    halves_to_f32(bytes, out);
}

/// `xs`, each a half's value ([`f32_to_f16`]), into `out`, which
/// holds as many: eight at a time by the CPU (`fcvtn` on aarch64,
/// F16C on x86_64), the rest by [`f32_to_f16`]. The CPU rounds where
/// `f32_to_f16` truncates; a half's value needs neither.
pub(crate) fn f32_to_halves(
    xs: &[f32],
    out: &mut [u16],
) {
    assert_eq!(xs.len(), out.len()); // internal
    let done = cpu::to_halves(xs, out);
    for (h, &x) in out[done..].iter_mut().zip(&xs[done..]) {
        *h = f32_to_f16(x);
    }
    debug_assert!(
        xs.iter()
            .zip(&*out)
            .all(|(&x, &h)| x.is_nan() || f16_to_f32(h) == x),
        "a value no half has"
    );
}

/// NEON (the aarch64 baseline): `fcvtl`/`fcvtl2` and
/// `fcvtn`/`fcvtn2`, eight components a step. Each returns the
/// components done, a multiple of 8.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod cpu {
    use std::arch::aarch64::*;

    pub(super) fn from_halves(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: NEON is baseline. `i + 8 <= out.len()` and
            // `bytes` holds two bytes a component, so the 16 bytes
            // read and the 8 `f32`s written are in bounds;
            // `vld1q_u8` reads bytes, aligned anywhere.
            unsafe {
                let h = vreinterpretq_u16_u8(vld1q_u8(
                    bytes.as_ptr().add(2 * i),
                ));
                let low = vcvt_f32_f16(vreinterpret_f16_u16(
                    vget_low_u16(h),
                ));
                let high =
                    vcvt_high_f32_f16(vreinterpretq_f16_u16(h));
                vst1q_f32(out.as_mut_ptr().add(i), low);
                vst1q_f32(out.as_mut_ptr().add(i + 4), high);
            }
        }
        n
    }

    pub(super) fn to_halves(
        xs: &[f32],
        out: &mut [u16],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: NEON is baseline. `i + 8 <= out.len() ==
            // xs.len()`: the 8 `f32`s read and 8 `u16`s written are
            // in bounds and aligned as their slices.
            unsafe {
                let low = vld1q_f32(xs.as_ptr().add(i));
                let high = vld1q_f32(xs.as_ptr().add(i + 4));
                let h = vcvt_high_f16_f32(vcvt_f16_f32(low), high);
                vst1q_u16(
                    out.as_mut_ptr().add(i),
                    vreinterpretq_u16_f16(h),
                );
            }
        }
        n
    }
}

/// F16C (every AVX2 CPU has it), where detected: `vcvtph2ps` and
/// `vcvtps2ph`, eight components a step. Each returns the
/// components done, a multiple of 8.
#[cfg(target_arch = "x86_64")]
mod cpu {
    use std::arch::x86_64::*;

    fn f16c() -> bool {
        is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("f16c")
    }

    pub(super) fn from_halves(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        if !f16c() {
            return 0;
        }
        // SAFETY: both features detected.
        unsafe { from_halves_f16c(bytes, out) }
    }

    pub(super) fn to_halves(
        xs: &[f32],
        out: &mut [u16],
    ) -> usize {
        if !f16c() {
            return 0;
        }
        // SAFETY: both features detected.
        unsafe { to_halves_f16c(xs, out) }
    }

    /// # Safety
    /// The CPU has AVX and F16C.
    #[target_feature(enable = "avx,f16c")]
    unsafe fn from_halves_f16c(
        bytes: &[u8],
        out: &mut [f32],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= out.len()` and `bytes` holds two
            // bytes a component: in bounds. `loadu` and `storeu`
            // take any alignment.
            unsafe {
                let h =
                    _mm_loadu_si128(bytes.as_ptr().add(2 * i).cast());
                _mm256_storeu_ps(
                    out.as_mut_ptr().add(i),
                    _mm256_cvtph_ps(h),
                );
            }
        }
        n
    }

    /// # Safety
    /// The CPU has AVX and F16C.
    #[target_feature(enable = "avx,f16c")]
    unsafe fn to_halves_f16c(
        xs: &[f32],
        out: &mut [u16],
    ) -> usize {
        let n = out.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            // SAFETY: `i + 8 <= out.len() == xs.len()`: in bounds.
            // `loadu` and `storeu` take any alignment.
            unsafe {
                let x = _mm256_loadu_ps(xs.as_ptr().add(i));
                let h =
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
                _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), h);
            }
        }
        n
    }
}

/// No conversion by the CPU: [`f16_to_f32`] and [`f32_to_f16`] do
/// every component.
#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
mod cpu {
    pub(super) fn from_halves(
        _: &[u8],
        _: &mut [f32],
    ) -> usize {
        0
    }

    pub(super) fn to_halves(
        _: &[f32],
        _: &mut [u16],
    ) -> usize {
        0
    }
}

/// The binary16 `h` as the `f32` it equals: every half is one
/// exactly (IEEE 754-2008, 3.6: 1 sign, 5 exponent bits biased by
/// 15, 10 fraction bits; exponent 0 is zero or subnormal, 31
/// infinity or NaN).
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let frac = u32::from(h & 0x3ff);
    match exp {
        // Subnormal (or zero): `frac x 2^-24`, exact in an `f32`.
        0 => {
            let x = frac as f32 * f32::from_bits(0x3380_0000);
            if sign == 0 {
                x
            } else {
                -x
            }
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (frac << 13)),
        // Rebias 15 to 127.
        _ => {
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        }
    }
}

/// The binary16 equal to `x`, which a half read by [`f16_to_f32`]
/// gave: its low 13 fraction bits are zero (more for a subnormal) and
/// its exponent within a half's, so nothing rounds. NaN keeps its top
/// fraction bits.
pub(crate) fn f32_to_f16(x: f32) -> u16 {
    let h = truncated_f16(x);
    debug_assert!(x.is_nan() || f16_to_f32(h) == x, "{x} is no half");
    h
}

/// [`f32_to_f16`] without its check: any other `x` truncates toward
/// zero, to infinity past a half's range. Wrong then, but a half in
/// every build, not a shift past the word.
fn truncated_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    let h = match exp {
        0 => 0,
        0xff => 0x7c00 | (frac >> 13) as u16 | u16::from(frac != 0),
        // Past 65504.
        e if e > 127 + 15 => 0x7c00,
        // A half's normal range: 2^-14 up.
        e if e >= 127 - 14 => {
            (((e - 112) as u16) << 10) | (frac >> 13) as u16
        }
        // A half's subnormal: `x = m x 2^-24`, `m < 1024`.
        e => (frac | 0x80_0000)
            .checked_shr((126 - e) as u32)
            .unwrap_or(0) as u16,
    };
    sign | h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every half, at an odd byte offset as a short-header datum's,
    /// through [`halves_to_f32`] at lengths that leave every tail,
    /// against [`f16_to_f32`]: the same `f32`, or NaN for NaN.
    #[test]
    fn a_row_converts_as_its_halves_do_one_by_one() {
        let mut buf = vec![0u8];
        buf.extend((0..=u16::MAX).flat_map(u16::to_ne_bytes));
        let all = &buf[1..];
        let check = |bytes: &[u8], got: &[f32]| {
            let (halves, _) = bytes.as_chunks::<2>();
            for (&h, &x) in halves.iter().zip(got) {
                let h = u16::from_ne_bytes(h);
                let want = f16_to_f32(h);
                assert!(
                    x.to_bits() == want.to_bits()
                        || (x.is_nan() && want.is_nan()),
                    "{h:#06x}: {x} against {want}"
                );
            }
        };
        let mut out = vec![0f32; 1 << 16];
        halves_to_f32(all, &mut out);
        check(all, &out);
        for len in 0..=17 {
            let bytes = &all[2 * 0x3bf0..][..2 * len];
            let mut out = vec![0f32; len];
            halves_to_f32(bytes, &mut out);
            check(bytes, &out);
        }
    }

    /// Every half's value back to its half through
    /// [`f32_to_halves`], at lengths that leave every tail; and
    /// through [`u16s_to_f32`] as from a datum's bytes.
    #[test]
    fn a_row_of_half_values_converts_back_to_its_halves() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut xs = vec![0f32; all.len()];
        u16s_to_f32(&all, &mut xs);
        let check = |want: &[u16], got: &[u16]| {
            for (&w, &h) in want.iter().zip(got) {
                let nan = f16_to_f32(w).is_nan();
                assert!(
                    h == w || (nan && f16_to_f32(h).is_nan()),
                    "{w:#06x} came back {h:#06x}"
                );
            }
        };
        for (h, &x) in all.iter().zip(&xs) {
            let want = f16_to_f32(*h);
            assert!(
                x.to_bits() == want.to_bits()
                    || (x.is_nan() && want.is_nan()),
                "{h:#06x}"
            );
        }
        let mut back = vec![0u16; all.len()];
        f32_to_halves(&xs, &mut back);
        check(&all, &back);
        for len in 0..=17 {
            let mut back = vec![0u16; len];
            f32_to_halves(&xs[0xbbf0..][..len], &mut back);
            check(&all[0xbbf0..][..len], &back);
        }
    }

    #[test]
    fn every_half_survives_the_trip_through_f32() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(
                    f16_to_f32(f32_to_f16(x)).is_nan(),
                    "{h:#06x}"
                );
            } else {
                assert_eq!(f32_to_f16(x), h, "{h:#06x}");
            }
        }
    }

    #[test]
    fn an_f32_that_is_no_half_truncates_to_one() {
        for (x, h) in [
            (1.000_000_1f32, 0x3c00u16),
            (1e-30, 0),
            (-1e-30, 0x8000),
            (2f32.powi(-25), 0),
            (1e10, 0x7c00),
            (-1e10, 0xfc00),
            (65_519.0, 0x7bff),
        ] {
            assert_eq!(truncated_f16(x), h, "{x}");
        }
    }

    /// Against the definition, in `f64`: `(-1)^s x 2^(e - 15) x (1 +
    /// f / 1024)`, or `2^-14 x f / 1024` for `e = 0`.
    #[test]
    fn every_half_reads_as_the_value_it_encodes() {
        for h in 0..=u16::MAX {
            let s = if h & 0x8000 == 0 {
                1.0
            } else {
                -1.0
            };
            let e = i32::from((h >> 10) & 0x1f);
            let f = f64::from(h & 0x3ff) / 1024.0;
            let got = f16_to_f32(h);
            match e {
                31 if f == 0.0 => {
                    assert_eq!(f64::from(got), s * f64::INFINITY)
                }
                31 => assert!(got.is_nan(), "{h:#06x}"),
                _ => {
                    let want = if e == 0 {
                        s * 2f64.powi(-14) * f
                    } else {
                        s * 2f64.powi(e - 15) * (1.0 + f)
                    };
                    assert_eq!(f64::from(got), want, "{h:#06x}");
                    assert_eq!(
                        got.is_sign_negative(),
                        h & 0x8000 != 0,
                        "{h:#06x}"
                    );
                }
            }
        }
    }
}
