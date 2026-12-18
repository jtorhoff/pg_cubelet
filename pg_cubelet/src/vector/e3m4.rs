//! An 8-bit float, E3M4: 1 sign bit, 3 exponent bits biased by 3
//! and 4 mantissa bits. This crate's own format, laid out as the
//! E4M3 of Micikevicius et al., "FP8 Formats for Deep Learning"
//! (arXiv:2209.05433), with a bit moved from the exponent to the
//! mantissa. Exponent 0 is zero or subnormal; there is no infinity,
//! and `S.111.1111` is NaN, so magnitudes run from 2^-6 to 30. To
//! and from `f32`, times a factor on the way: one at a time, and a
//! row at a time by NEON or AVX2 ([`cpu`]), bit for bit the same.
//! Clean-room from the paper: no code from any implementation. No
//! pgrx, so `bench/vector/kernels` can include this file.

use std::sync::OnceLock;

/// A component's E3M4 bits. A newtype: its `u8` is bits, not a
/// number. `Default` is +0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct E3M4(pub(crate) u8);

impl E3M4 {
    /// `held`'s bits, for as long as `held`.
    fn bits(held: &[E3M4]) -> &[u8] {
        // SAFETY: `E3M4` is a transparent `u8`: the same size, bits
        // and alignment.
        unsafe {
            std::slice::from_raw_parts(
                held.as_ptr().cast(),
                held.len(),
            )
        }
    }

    fn bits_mut(held: &mut [E3M4]) -> &mut [u8] {
        // SAFETY: as `bits`, and every `u8` is an `E3M4`.
        unsafe {
            std::slice::from_raw_parts_mut(
                held.as_mut_ptr().cast(),
                held.len(),
            )
        }
    }
}

/// The largest magnitude, `1.875 x 2^4`: code `0x7e`.
const MAX: f32 = 30.0;

/// The NaN code, less its sign.
const NAN: u8 = 0x7f;

/// The power of two that brings `xs`' largest magnitude into
/// [8, 16), the widest binade E3M4 holds whole: a row is encoded
/// times it ([`f32_to_e3m4s`]) and read times its inverse
/// ([`e3m4s_to_f32`]), so a row of any scale keeps 4 mantissa bits
/// down to 2^-5 of its largest component, and steps of at most 2^-9
/// of it below. At most 2^126, so the inverse is a normal `f32`, and
/// at least 2^-123: the largest `f32`s are scaled into [16, 32),
/// where codes stop at 30, as in [8, 16) one that rounds up to 16
/// would read back as infinity (2^128). 1 for a row of zeros, or one
/// with an infinity or a NaN.
pub(crate) fn e3m4_scale(xs: &[f32]) -> f32 {
    // Magnitudes order as their bits do.
    let top = xs
        .iter()
        .map(|x| x.to_bits() & 0x7fff_ffff)
        .max()
        .unwrap_or(0);
    let exp = top >> 23;
    if top == 0 || exp == 0xff {
        return 1.0;
    }

    // 2^(3 - (exp - 127)), its exponent biased by 127.
    f32::from_bits((257 - exp).clamp(4, 253) << 23)
}

/// `held`'s values times `by` into `out`, which holds as many: eight
/// at a time by the CPU, the rest by [`e3m4_to_f32`]. The value is
/// exact, the product rounded once.
pub(crate) fn e3m4s_to_f32(
    held: &[E3M4],
    by: f32,
    out: &mut [f32],
) {
    assert_eq!(held.len(), out.len()); // internal
    let bytes = E3M4::bits(held);
    let done = if cpu_serves() {
        8 * cpu::from_e3m4s(
            bytes.as_chunks::<8>().0,
            by,
            out.as_chunks_mut::<8>().0,
        )
    } else {
        0
    };

    for (x, &b) in out[done..].iter_mut().zip(&bytes[done..]) {
        *x = e3m4_to_f32(b) * by;
    }
}

/// `xs` times `by` to the nearest codes (ties to even) into `out`,
/// which holds as many: eight at a time by the CPU, the rest by
/// [`f32_to_e3m4`], which rounds alike.
pub(crate) fn f32_to_e3m4s(
    xs: &[f32],
    by: f32,
    out: &mut [E3M4],
) {
    assert_eq!(xs.len(), out.len()); // internal
    let out = E3M4::bits_mut(out);
    let done = if cpu_serves() {
        8 * cpu::to_e3m4s(
            xs.as_chunks::<8>().0,
            by,
            out.as_chunks_mut::<8>().0,
        )
    } else {
        0
    };

    for (b, &x) in out[done..].iter_mut().zip(&xs[done..]) {
        *b = f32_to_e3m4(x * by);
    }
}

/// The CPU's conversion of E3M4 this build uses, if any.
pub(crate) fn e3m4_cpu_path() -> Option<&'static str> {
    cpu::path().filter(|_| cpu_serves())
}

/// The CPU's conversion if it failed its check against the scalar
/// code and is not used (never on healthy hardware).
pub(crate) fn e3m4_cpu_rejected() -> Option<&'static str> {
    cpu::path().filter(|_| !cpu_serves())
}

/// `None` until the check has run in this process (a conversion,
/// [`e3m4_cpu_path`] or [`e3m4_cpu_rejected`] runs it); then the
/// latter's answer. It never runs the check itself.
pub(crate) fn e3m4_cpu_checked() -> Option<Option<&'static str>> {
    SERVES.get().map(|&serves| cpu::path().filter(|_| !serves))
}

/// Whether this build has a CPU conversion for this CPU family (the
/// CPU may still lack its features).
pub(crate) const E3M4_CPU_BUILT: bool = cpu::BUILT;

/// The x86_64 features the CPU's conversion needs, for
/// `cubelet.doctor()` to name; its tests hold them in step with
/// [`cpu`]'s check.
pub(crate) const E3M4_CPU_NEEDS: &[&str] = &["avx2"];

/// [`cpu_serves`], once resolved.
static SERVES: OnceLock<bool> = OnceLock::new();

/// Whether the CPU's conversion serves, resolved once per process:
/// the CPU has it and it gave the scalar code's values on every
/// code, and back.
fn cpu_serves() -> bool {
    *SERVES.get_or_init(|| {
        cpu::path().is_some() && cpu_agrees_with_scalar()
    })
}

/// `f32`s to check a conversion to codes on: every code's value,
/// the ties between neighbours and the `f32`s either side of each,
/// both signs; and zero, the underflow, the overflow, an infinity
/// and a NaN.
fn check_values() -> Vec<f32> {
    let mut xs = vec![
        0.0,
        2f32.powi(-8),
        2f32.powi(-9),
        f32::MIN_POSITIVE / 2.0,
        30.5,
        31.0,
        1e30,
        f32::INFINITY,
        f32::NAN,
    ];
    for b in 0..NAN - 1 {
        let (x, next) = (e3m4_to_f32(b), e3m4_to_f32(b + 1));
        let tie = (x + next) / 2.0;
        let bits = tie.to_bits();
        xs.extend([
            x,
            next,
            tie,
            f32::from_bits(bits - 1),
            f32::from_bits(bits + 1),
        ]);
    }
    let negated: Vec<f32> = xs.iter().map(|x| -x).collect();
    xs.extend(negated);
    xs.truncate(xs.len() / 8 * 8);

    xs
}

/// Through [`cpu`], eight a step, against the scalar code, bit for
/// bit (NaN for NaN), at two factors: every code to `f32`, and
/// [`check_values`] to codes.
fn cpu_agrees_with_scalar() -> bool {
    let codes: Vec<u8> = (0..=u8::MAX).collect();
    let xs = check_values();
    let mut read = vec![0f32; codes.len()];
    let mut back = vec![0u8; xs.len()];

    [1.0f32, 0.25].into_iter().all(|by| {
        let from = cpu::from_e3m4s(
            codes.as_chunks().0,
            by,
            read.as_chunks_mut().0,
        );
        let to = cpu::to_e3m4s(
            xs.as_chunks().0,
            by,
            back.as_chunks_mut().0,
        );

        8 * from == codes.len()
            && 8 * to == xs.len()
            && codes.iter().zip(&read).all(|(&b, x)| {
                let want = e3m4_to_f32(b) * by;
                x.to_bits() == want.to_bits()
                    || (x.is_nan() && want.is_nan())
            })
            && xs
                .iter()
                .zip(&back)
                .all(|(&x, &b)| b == f32_to_e3m4(x * by))
    })
}

/// NEON (the aarch64 baseline), on little-endian targets only, eight
/// components a step, as many steps as both sides hold; each returns
/// the steps done.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod cpu {
    use std::arch::aarch64::*;

    use super::{MAX, NAN};

    pub(super) const BUILT: bool = true;

    pub(super) fn path() -> Option<&'static str> {
        Some("NEON")
    }

    pub(super) fn from_e3m4s(
        bytes: &[[u8; 8]],
        by: f32,
        out: &mut [[f32; 8]],
    ) -> usize {
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `b` holds 8 bytes and `o` 8
            // `f32`s: the load and `values`' two stores of four
            // stay inside them.
            unsafe {
                let b = vmovl_u8(vld1_u8(b.as_ptr()));
                let o = o.as_mut_ptr();
                values(vmovl_u16(vget_low_u16(b)), by, o);
                values(vmovl_high_u16(b), by, o.add(4));
            }
            n += 1;
        }

        n
    }

    /// Four codes' values times `by`, stored at `out`:
    /// [`super::e3m4_to_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// `out` is valid for writing four `f32`s.
    #[inline]
    unsafe fn values(
        b: uint32x4_t,
        by: f32,
        out: *mut f32,
    ) {
        // SAFETY: NEON is baseline; the store is the caller's.
        unsafe {
            let e = vandq_u32(vshrq_n_u32::<4>(b), vdupq_n_u32(7));
            let m = vandq_u32(b, vdupq_n_u32(0xf));
            // The implicit bit, where the exponent is not 0.
            let one = vandq_u32(vtstq_u32(e, e), vdupq_n_u32(16));
            let sig = vcvtq_f32_u32(vorrq_u32(m, one));
            let exp = vmaxq_u32(e, vdupq_n_u32(1));
            let unit = vreinterpretq_f32_u32(vshlq_n_u32::<23>(
                vaddq_u32(exp, vdupq_n_u32(120)),
            ));
            let nan = vdupq_n_u32(u32::from(NAN));
            let is_nan = vceqq_u32(vandq_u32(b, nan), nan);
            let x = vbslq_f32(
                is_nan,
                vdupq_n_f32(f32::NAN),
                vmulq_f32(sig, unit),
            );
            let sign =
                vshlq_n_u32::<24>(vandq_u32(b, vdupq_n_u32(0x80)));
            let x = vreinterpretq_f32_u32(vorrq_u32(
                vreinterpretq_u32_f32(x),
                sign,
            ));
            vst1q_f32(out, vmulq_f32(x, vdupq_n_f32(by)));
        }
    }

    pub(super) fn to_e3m4s(
        xs: &[[f32; 8]],
        by: f32,
        out: &mut [[u8; 8]],
    ) -> usize {
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `x` holds 8 `f32`s and `o`
            // 8 bytes: `codes`' two loads of four and the store
            // stay inside them.
            unsafe {
                let x = x.as_ptr();
                let low = vmovn_u32(codes(x, by));
                let high = vmovn_u32(codes(x.add(4), by));
                let b = vmovn_u16(vcombine_u16(low, high));
                vst1_u8(o.as_mut_ptr(), b);
            }
            n += 1;
        }

        n
    }

    /// The codes of the four `f32`s at `xs` times `by`:
    /// [`super::f32_to_e3m4`]'s steps, a lane each.
    ///
    /// # Safety
    /// `xs` is valid for reading four `f32`s.
    #[inline]
    unsafe fn codes(
        xs: *const f32,
        by: f32,
    ) -> uint32x4_t {
        // SAFETY: NEON is baseline; the load is the caller's.
        unsafe {
            let x = vmulq_f32(vld1q_f32(xs), vdupq_n_f32(by));
            let sign = vandq_u32(
                vshrq_n_u32::<24>(vreinterpretq_u32_f32(x)),
                vdupq_n_u32(0x80),
            );
            let a = vminq_f32(vabsq_f32(x), vdupq_n_f32(MAX));
            let floor = vdupq_n_u32(125);
            let exp = vmaxq_u32(
                vshrq_n_u32::<23>(vreinterpretq_u32_f32(a)),
                floor,
            );
            let unit = vreinterpretq_f32_u32(vshlq_n_u32::<23>(
                vsubq_u32(vdupq_n_u32(258), exp),
            ));
            // To nearest, ties to even.
            let steps = vcvtnq_u32_f32(vmulq_f32(a, unit));
            let code = vaddq_u32(
                vshlq_n_u32::<4>(vsubq_u32(exp, floor)),
                steps,
            );
            // A NaN's lane held no code: `x == x` is false there.
            vbslq_u32(
                vceqq_f32(x, x),
                vorrq_u32(code, sign),
                vdupq_n_u32(u32::from(NAN)),
            )
        }
    }
}

/// AVX2, where detected, eight components a step, as many steps as
/// both sides hold; each returns the steps done.
#[cfg(target_arch = "x86_64")]
mod cpu {
    use std::arch::x86_64::*;

    use super::{MAX, NAN};

    pub(super) const BUILT: bool = true;

    fn avx2() -> bool {
        is_x86_feature_detected!("avx2")
    }

    pub(super) fn path() -> Option<&'static str> {
        avx2().then_some("AVX2")
    }

    pub(super) fn from_e3m4s(
        bytes: &[[u8; 8]],
        by: f32,
        out: &mut [[f32; 8]],
    ) -> usize {
        if !avx2() {
            return 0;
        }

        // SAFETY: the feature is detected.
        unsafe { from_e3m4s_avx2(bytes, by, out) }
    }

    pub(super) fn to_e3m4s(
        xs: &[[f32; 8]],
        by: f32,
        out: &mut [[u8; 8]],
    ) -> usize {
        if !avx2() {
            return 0;
        }

        // SAFETY: the feature is detected.
        unsafe { to_e3m4s_avx2(xs, by, out) }
    }

    /// [`super::e3m4_to_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn from_e3m4s_avx2(
        bytes: &[[u8; 8]],
        by: f32,
        out: &mut [[f32; 8]],
    ) -> usize {
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: `b` holds 8 bytes and `o` 8 `f32`s: the load
            // (`loadl` reads 8 bytes) and the store stay inside
            // them, at any alignment.
            unsafe {
                let set = |x: i32| _mm256_set1_epi32(x);
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    b.as_ptr().cast(),
                ));
                let e = _mm256_and_si256(
                    _mm256_srli_epi32::<4>(b),
                    set(7),
                );
                let m = _mm256_and_si256(b, set(0xf));
                // The implicit bit, where the exponent is not 0.
                let one = _mm256_andnot_si256(
                    _mm256_cmpeq_epi32(e, _mm256_setzero_si256()),
                    set(16),
                );
                let sig = _mm256_cvtepi32_ps(_mm256_or_si256(m, one));
                let exp = _mm256_max_epu32(e, set(1));
                let unit =
                    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(
                        _mm256_add_epi32(exp, set(120)),
                    ));
                let nan = set(i32::from(NAN));
                let is_nan =
                    _mm256_cmpeq_epi32(_mm256_and_si256(b, nan), nan);
                let x = _mm256_blendv_ps(
                    _mm256_mul_ps(sig, unit),
                    _mm256_set1_ps(f32::NAN),
                    _mm256_castsi256_ps(is_nan),
                );
                let sign = _mm256_slli_epi32::<24>(_mm256_and_si256(
                    b,
                    set(0x80),
                ));
                let x = _mm256_or_ps(x, _mm256_castsi256_ps(sign));
                _mm256_storeu_ps(
                    o.as_mut_ptr(),
                    _mm256_mul_ps(x, _mm256_set1_ps(by)),
                );
            }
            n += 1;
        }

        n
    }

    /// [`super::f32_to_e3m4`]'s steps, a lane each.
    ///
    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn to_e3m4s_avx2(
        xs: &[[f32; 8]],
        by: f32,
        out: &mut [[u8; 8]],
    ) -> usize {
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: `x` holds 8 `f32`s and `o` 8 bytes: the load
            // and the store (`storel` writes 8 bytes) stay inside
            // them, at any alignment.
            unsafe {
                let set = |x: i32| _mm256_set1_epi32(x);
                let x = _mm256_mul_ps(
                    _mm256_loadu_ps(x.as_ptr()),
                    _mm256_set1_ps(by),
                );
                let sign = _mm256_and_si256(
                    _mm256_srli_epi32::<24>(_mm256_castps_si256(x)),
                    set(0x80),
                );
                let a = _mm256_min_ps(
                    _mm256_andnot_ps(_mm256_set1_ps(-0.0), x),
                    _mm256_set1_ps(MAX),
                );
                let floor = set(125);
                let exp = _mm256_max_epu32(
                    _mm256_srli_epi32::<23>(_mm256_castps_si256(a)),
                    floor,
                );
                let unit =
                    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(
                        _mm256_sub_epi32(set(258), exp),
                    ));
                // To nearest, ties to even: MXCSR's default.
                let steps =
                    _mm256_cvtps_epi32(_mm256_mul_ps(a, unit));
                let code = _mm256_add_epi32(
                    _mm256_slli_epi32::<4>(_mm256_sub_epi32(
                        exp, floor,
                    )),
                    steps,
                );
                // A NaN's lane held no code.
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
                let code = _mm256_blendv_epi8(
                    _mm256_or_si256(code, sign),
                    set(i32::from(NAN)),
                    _mm256_castps_si256(is_nan),
                );
                // Each below 256: no pack saturates.
                let words = _mm_packus_epi32(
                    _mm256_castsi256_si128(code),
                    _mm256_extracti128_si256::<1>(code),
                );
                _mm_storel_epi64(
                    o.as_mut_ptr().cast(),
                    _mm_packus_epi16(words, words),
                );
            }
            n += 1;
        }

        n
    }
}

/// No conversion by the CPU: [`e3m4_to_f32`] and [`f32_to_e3m4`] do
/// every component.
#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
mod cpu {
    pub(super) const BUILT: bool = false;

    pub(super) fn path() -> Option<&'static str> {
        None
    }

    pub(super) fn from_e3m4s(
        _: &[[u8; 8]],
        _: f32,
        _: &mut [[f32; 8]],
    ) -> usize {
        0
    }

    pub(super) fn to_e3m4s(
        _: &[[f32; 8]],
        _: f32,
        _: &mut [[u8; 8]],
    ) -> usize {
        0
    }
}

/// The E3M4 `b` as the `f32` it equals: every code but NaN is one
/// exactly. A significand of five bits (the implicit one unless the
/// exponent is 0) times `2^(e - 7)`, a subnormal's `e` read as 1.
pub(crate) fn e3m4_to_f32(b: u8) -> f32 {
    if b & NAN == NAN {
        return f32::NAN;
    }
    let e = u32::from((b >> 4) & 7);
    let m = u32::from(b & 0xf);
    let sig = if e == 0 {
        m
    } else {
        16 | m
    };
    // Rebias 7 to 127.
    let x = sig as f32 * f32::from_bits((e.max(1) + 120) << 23);

    if b & 0x80 == 0 {
        x
    } else {
        -x
    }
}

/// The E3M4 nearest `x`, ties to even: past 30 it is 30, there
/// being no infinity; NaN is the NaN code, unsigned.
pub(crate) fn f32_to_e3m4(x: f32) -> u8 {
    if x.is_nan() {
        return NAN;
    }
    let sign = ((x.to_bits() >> 24) & 0x80) as u8;
    let a = x.abs().min(MAX);
    // The `f32`'s biased exponent, at least 2^-2's: below it a code
    // is subnormal, in the same steps of 2^-6.
    let exp = (a.to_bits() >> 23).max(125);
    // `a` in its binade's steps, a sixteenth of its power of two: 16
    // to 32 of them, 32 carrying into the next binade; 0 to 16 below.
    let unit = f32::from_bits((258 - exp) << 23);
    let steps = (a * unit).round_ties_even() as u32;

    sign | ((exp - 125) * 16 + steps) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, in `f64`: `(-1)^s x 2^(e - 3) x (1 + m / 16)`,
    /// or `2^-2 x m / 16` for `e = 0`; `None` for NaN.
    fn defined(b: u8) -> Option<f64> {
        let s = if b & 0x80 == 0 {
            1.0
        } else {
            -1.0
        };
        let e = i32::from((b >> 4) & 7);
        let m = f64::from(b & 0xf) / 16.0;

        match (e, b & 0xf) {
            (7, 15) => None,
            (0, _) => Some(s * 2f64.powi(-2) * m),
            _ => Some(s * 2f64.powi(e - 3) * (1.0 + m)),
        }
    }

    /// The code nearest `x` by the definition, every code tried: of
    /// two as near, the even one.
    fn nearest(x: f32) -> u8 {
        let a = f64::from(x.abs());
        let mut best = (f64::INFINITY, 0u8);
        for b in 0..NAN {
            let off = (defined(b).expect("finite") - a).abs();
            if off < best.0 || (off == best.0 && b & 1 == 0) {
                best = (off, b);
            }
        }

        best.1 | ((x.to_bits() >> 24) & 0x80) as u8
    }

    #[test]
    fn every_code_reads_as_the_value_it_encodes() {
        for b in 0..=u8::MAX {
            let got = e3m4_to_f32(b);
            match defined(b) {
                None => assert!(got.is_nan(), "{b:#04x}"),
                Some(want) => {
                    assert_eq!(f64::from(got), want, "{b:#04x}");
                    assert_eq!(
                        got.is_sign_negative(),
                        b & 0x80 != 0,
                        "{b:#04x}"
                    );
                }
            }
        }
        assert_eq!(e3m4_to_f32(0x7e), MAX);
        assert_eq!(e3m4_to_f32(0x01), 2f32.powi(-6));
        assert_eq!(e3m4_to_f32(0x10), 0.25);
    }

    #[test]
    fn every_code_survives_the_trip_through_f32() {
        for b in 0..=u8::MAX {
            let x = e3m4_to_f32(b);
            if x.is_nan() {
                assert_eq!(f32_to_e3m4(x), NAN, "{b:#04x}");
            } else {
                assert_eq!(f32_to_e3m4(x), b, "{b:#04x}");
            }
        }
    }

    /// Against [`nearest`], the independent oracle: random `f32`s
    /// of every exponent a code spans, and every tie and near-tie.
    #[test]
    fn an_f32_rounds_to_the_nearest_code_ties_to_even() {
        let mut state = 0x5EEDu64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut xs = check_values();
        for _ in 0..1 << 16 {
            // Exponents 2^-10 to 2^7, either sign.
            let bits = next();
            let exp = 117 + (bits >> 23) % 18;
            xs.push(f32::from_bits(
                (bits & 0x807f_ffff) | (exp << 23),
            ));
        }

        for x in xs {
            if x.is_nan() {
                assert_eq!(f32_to_e3m4(x), NAN);
            } else {
                assert_eq!(
                    f32_to_e3m4(x),
                    nearest(x),
                    "{x:e} ({:#010x})",
                    x.to_bits()
                );
            }
        }
        // Ties to even, the overflow and the underflow.
        for (x, b) in [
            (1.0f32, 0x30u8),
            (1.03125, 0x30),
            (1.09375, 0x32),
            (30.0, 0x7e),
            (1e30, 0x7e),
            (f32::NEG_INFINITY, 0xfe),
            (2f32.powi(-7), 0x00),
            (-(2f32.powi(-7)), 0x80),
            (1.5 * 2f32.powi(-7), 0x01),
        ] {
            assert_eq!(f32_to_e3m4(x), b, "{x}");
        }
    }

    /// Rows through [`f32_to_e3m4s`] and [`e3m4s_to_f32`] at
    /// lengths that leave every tail, against the scalar code.
    #[test]
    fn a_row_converts_as_its_components_do_one_by_one() {
        let xs = check_values();
        let codes: Vec<E3M4> = (0..=u8::MAX).map(E3M4).collect();
        let same = |x: f32, want: f32| {
            x.to_bits() == want.to_bits()
                || (x.is_nan() && want.is_nan())
        };

        for by in [1.0f32, 64.0, 0.001] {
            for len in (0..=17).chain([xs.len()]) {
                let xs = &xs[xs.len() - len..];
                let mut got = vec![E3M4::default(); len];
                f32_to_e3m4s(xs, by, &mut got);
                for (&x, &E3M4(b)) in xs.iter().zip(&got) {
                    assert_eq!(b, f32_to_e3m4(x * by), "{x:e}");
                }
            }
            for len in (0..=17).chain([codes.len()]) {
                let codes = &codes[codes.len() - len..];
                let mut got = vec![0f32; len];
                e3m4s_to_f32(codes, by, &mut got);
                for (&E3M4(b), &x) in codes.iter().zip(&got) {
                    assert!(same(x, e3m4_to_f32(b) * by), "{b:#04x}");
                }
            }
        }
    }

    /// A row's scale is a power of two that puts its largest
    /// magnitude in [8, 16), whatever the row's own scale.
    #[test]
    fn a_scale_brings_the_largest_magnitude_under_16() {
        for top in [1.0f32, -0.9, 0.036, 30.0, 3e9, 1e-20] {
            let by = e3m4_scale(&[top / 3.0, top, -top / 2.0]);
            assert_eq!(by.to_bits() & 0x7f_ffff, 0, "{top}");
            let scaled = (top * by).abs();
            assert!((8.0..16.0).contains(&scaled), "{top}");
            assert!(by.recip().is_normal(), "{top}");
        }
        // The largest `f32`s, a binade up, and a subnormal one: the
        // inverse stays normal.
        assert_eq!(e3m4_scale(&[f32::MAX]), 2f32.powi(-123));
        assert_eq!(e3m4_scale(&[2f32.powi(127)]), 2f32.powi(-123));
        assert_eq!(
            e3m4_scale(&[1.9 * 2f32.powi(126)]),
            2f32.powi(-123)
        );
        assert_eq!(
            e3m4_scale(&[f32::MIN_POSITIVE / 2.0]),
            2f32.powi(126)
        );
        for xs in [
            &[][..],
            &[0.0, -0.0],
            &[1.0, f32::INFINITY],
            &[1.0, f32::NAN],
        ] {
            assert_eq!(e3m4_scale(xs), 1.0, "{xs:?}");
        }
    }

    /// A scaled row comes back within a thirty-second of each
    /// component, or of 2^-5 of the largest for a smaller one.
    #[test]
    fn a_scaled_row_comes_back_within_half_a_step() {
        for scale in [1.0f32, 1e-6, 7e7] {
            let xs: Vec<f32> = (0..100)
                .map(|i| {
                    let x = ((i * 37 % 101) as f32 - 50.0) / 50.0;
                    x * x * x * scale
                })
                .collect();
            let by = e3m4_scale(&xs);
            let mut held = vec![E3M4::default(); xs.len()];
            f32_to_e3m4s(&xs, by, &mut held);
            let mut back = vec![0f32; xs.len()];
            e3m4s_to_f32(&held, by.recip(), &mut back);
            let top = xs.iter().fold(0f32, |m, x| m.max(x.abs()));

            for (&x, &y) in xs.iter().zip(&back) {
                let room = x.abs().max(top * 2f32.powi(-5)) / 32.0;
                assert!((x - y).abs() <= room, "{x:e} as {y:e}");
            }
        }
    }

    /// The largest `f32`s come back finite: a code rounded up to
    /// the next power of two would read back as infinity.
    #[test]
    fn the_largest_f32s_come_back_finite() {
        let tie = 1.96875 * 2f32.powi(127);
        for top in [
            f32::MAX,
            tie,
            f32::from_bits(tie.to_bits() - 1),
            2f32.powi(127),
            f32::from_bits(2f32.powi(127).to_bits() - 1),
        ] {
            let xs =
                [top, -top, top / 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5];
            let by = e3m4_scale(&xs);
            let mut held = [E3M4::default(); 9];
            f32_to_e3m4s(&xs, by, &mut held);
            let mut back = [0f32; 9];
            e3m4s_to_f32(&held, by.recip(), &mut back);
            assert!(back.iter().all(|x| x.is_finite()), "{top:e}");
            // Within E3M4's half step, or the 30 a code stops at.
            let off = (f64::from(back[0]) - f64::from(top)).abs();
            assert!(off <= f64::from(top) / 15.0, "{top:e}");
            assert_eq!(back[1], -back[0], "{top:e}");
        }
    }

    /// Where the CPU has the path, it passes its first-use check
    /// and serves; the doctor's accessors say so.
    #[test]
    fn the_cpu_path_passes_its_check() {
        assert!(cpu_agrees_with_scalar() || cpu::path().is_none());
        assert_eq!(cpu_serves(), cpu::path().is_some());
        assert_eq!(e3m4_cpu_path(), cpu::path());
        assert_eq!(e3m4_cpu_rejected(), None);
        assert_eq!(e3m4_cpu_checked(), Some(None));
    }

    /// On CI the CPU path must run, so the tests compare it, not
    /// the scalar code with itself: NEON on little-endian aarch64;
    /// AVX2 on x86_64, which every CI runner has.
    #[test]
    fn the_cpu_path_runs_on_ci() {
        let neon = cfg!(all(
            target_arch = "aarch64",
            target_endian = "little"
        ));

        if neon || std::env::var_os("CI").is_some() {
            assert!(
                cpu::path().is_some(),
                "no CPU path for E3M4 here: the equivalence tests \
                 would compare the scalar code with itself"
            );
        }
    }
}
