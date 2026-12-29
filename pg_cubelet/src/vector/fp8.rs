//! 8-bit floats, [`FP8<E, M>`]: 1 sign bit, `E` exponent bits
//! biased by `2^(E - 1) - 1` and `M` mantissa bits, 7 together. Laid
//! out as the E4M3 of Micikevicius et al., "FP8 Formats for Deep
//! Learning" (arXiv:2209.05433), which is `FP8<4, 3>`: exponent 0
//! is zero or subnormal; there is no infinity, and `S.1111.111` is
//! NaN (so `FP8<5, 2>` is not the paper's E5M2, which has
//! infinities). [`E3M4`], this crate's own format and the one it
//! holds, moves a bit from the exponent to the mantissa: magnitudes
//! from 2^-6 to 30. To and from `f32`, times a factor on the way:
//! one at a time, and a row at a time by NEON or AVX2 ([`cpu`]),
//! bit for bit the same. Clean-room from the paper: no code from
//! any implementation. No pgrx, so `bench/vector/kernels` can
//! include this file.

use std::sync::OnceLock;

use super::features::Feature;

/// A component's bits as an 8-bit float of `E` exponent and `M`
/// mantissa bits: 7 together, `E` at least 2 and `M` at least 1,
/// or nothing that makes, converts or checks one compiles
/// ([`FP8::VALID`]). A newtype: its `u8` is bits, not a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FP8<const E: i32, const M: i32>(u8);

/// +0, through [`FP8::from_bits`]: a derive would not read
/// [`FP8::VALID`].
impl<const E: i32, const M: i32> Default for FP8<E, M> {
    fn default() -> Self {
        Self::from_bits(0)
    }
}

/// 3 exponent bits biased by 3 and 4 mantissa bits.
pub(crate) type E3M4 = FP8<3, 4>;

/// The NaN code, less its sign, in every format.
const NAN: u8 = 0x7f;

/// Whether the CPU's conversion serves a format, by its `E`:
/// [`FP8::cpu_serves`], once resolved.
static SERVES: [OnceLock<bool>; 8] = [const { OnceLock::new() }; 8];

/// Whether this build has a CPU conversion for this CPU family (the
/// CPU may still lack its features).
pub(crate) const FP8_CPU_BUILT: bool = cpu::BUILT;

/// The x86_64 features [`cpu`]'s conversion checks, which
/// `cubelet.doctor()` names.
pub(crate) const FP8_CPU_NEEDS: &[Feature] = &[Feature::Avx2];

impl<const E: i32, const M: i32> FP8<E, M> {
    /// That `E` and `M` are a format: what reads this does not
    /// compile for a pair that is none. `BIAS`, `SLOT` and
    /// `from_bits` read it; the conversions reach it through
    /// `BIAS` and what derives from it.
    const VALID: () = assert!(E >= 2 && M >= 1 && E + M == 7);

    /// The exponent's bias: 3 for E3M4.
    const BIAS: u32 = {
        let () = Self::VALID;

        (1u32 << (E - 1)) - 1
    };

    /// The format's place in [`SERVES`].
    const SLOT: usize = {
        let () = Self::VALID;

        E as usize
    };

    /// The exponent's bits, shifted down, and the mantissa's.
    const E_MASK: u32 = (1u32 << E) - 1;
    const M_MASK: u32 = (1u32 << M) - 1;

    /// The implicit bit, above the mantissa's.
    const ONE: u32 = 1u32 << M;

    /// Added to an exponent `e` of 1 or more, the `f32` biased
    /// exponent of `2^(e - BIAS - M)`, the significand's last bit.
    const STEP: u32 = 127 - Self::BIAS - M as u32;

    /// The `f32` biased exponent of the least normal value,
    /// `2^(1 - BIAS)`.
    const FLOOR: u32 = 128 - Self::BIAS;

    /// Less an `f32`'s biased exponent, that of the power of two
    /// that counts it in its binade's steps.
    const UNIT: u32 = 254 + M as u32;

    /// The largest magnitude, code `0x7e`: the mantissa all ones
    /// but the last, the exponent `BIAS + 1`. E3M4's is
    /// `1.875 x 2^4`, 30.
    const MAX: f32 = f32::from_bits(
        ((128 + Self::BIAS) << 23) | ((Self::ONE - 2) << (23 - M)),
    );

    pub(crate) const fn from_bits(bits: u8) -> Self {
        let () = Self::VALID;

        Self(bits)
    }

    pub(crate) const fn to_bits(self) -> u8 {
        self.0
    }

    /// The codes `bits` are, for as long as `bits`.
    pub(crate) fn from_bits_of(bits: &[u8]) -> &[Self] {
        let () = Self::VALID;

        // SAFETY: `FP8` is a transparent `u8`, and every `u8` is one.
        unsafe {
            std::slice::from_raw_parts(
                bits.as_ptr().cast(),
                bits.len(),
            )
        }
    }

    /// `held`'s bits, for as long as `held`.
    fn bits(held: &[Self]) -> &[u8] {
        // SAFETY: `FP8` is a transparent `u8`: the same size, bits
        // and alignment.
        unsafe {
            std::slice::from_raw_parts(
                held.as_ptr().cast(),
                held.len(),
            )
        }
    }

    fn bits_mut(held: &mut [Self]) -> &mut [u8] {
        // SAFETY: as `bits`, and every `u8` is an `FP8`.
        unsafe {
            std::slice::from_raw_parts_mut(
                held.as_mut_ptr().cast(),
                held.len(),
            )
        }
    }

    /// The power of two that brings `xs`' largest magnitude into
    /// `[2^BIAS, 2^(BIAS + 1))`, the widest binade the format holds
    /// whole ([8, 16) for E3M4): a row is encoded times it
    /// ([`Self::from_f32s`]) and read times its inverse
    /// ([`Self::to_f32s`]), so a row of any scale keeps `M`
    /// mantissa bits down to `2^(1 - 2 BIAS)` of its largest
    /// component (2^-5 for E3M4), and steps of at most that over
    /// `2^M` below. At most 2^126, so the inverse is a normal
    /// `f32`, and at least `2^(BIAS - 126)`: the largest `f32`s are
    /// scaled a binade up, where codes stop at [`Self::MAX`], as
    /// one that rounds up to the next power of two would read back
    /// as infinity (2^128). 1 for a row of zeros, or one with an
    /// infinity or a NaN.
    pub(crate) fn scale(xs: &[f32]) -> f32 {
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

        // 2^(BIAS - (exp - 127)), its exponent biased by 127.
        let most = 254 + Self::BIAS;
        f32::from_bits((most - exp).clamp(Self::BIAS + 1, 253) << 23)
    }

    /// `held`'s values times `by` into `out`, which holds as many:
    /// eight at a time by the CPU, the rest by [`Self::to_f32`].
    /// The value is exact, the product rounded once.
    pub(crate) fn to_f32s(
        held: &[Self],
        by: f32,
        out: &mut [f32],
    ) {
        assert_eq!(held.len(), out.len()); // internal
        let bytes = Self::bits(held);
        let done = if Self::cpu_serves() {
            8 * cpu::from_fp8s::<E, M>(
                bytes.as_chunks::<8>().0,
                by,
                out.as_chunks_mut::<8>().0,
            )
        } else {
            0
        };

        for (x, &b) in out[done..].iter_mut().zip(&bytes[done..]) {
            *x = Self(b).to_f32() * by;
        }
    }

    /// `xs` times `by` to the nearest codes (ties to even) into
    /// `out`, which holds as many: eight at a time by the CPU, the
    /// rest by [`Self::from_f32`], which rounds alike.
    pub(crate) fn from_f32s(
        xs: &[f32],
        by: f32,
        out: &mut [Self],
    ) {
        assert_eq!(xs.len(), out.len()); // internal
        let out = Self::bits_mut(out);
        let done = if Self::cpu_serves() {
            8 * cpu::to_fp8s::<E, M>(
                xs.as_chunks::<8>().0,
                by,
                out.as_chunks_mut::<8>().0,
            )
        } else {
            0
        };

        for (b, &x) in out[done..].iter_mut().zip(&xs[done..]) {
            *b = Self::from_f32(x * by).0;
        }
    }

    /// The CPU's conversion of this format this build uses, if any.
    pub(crate) fn cpu_path() -> Option<&'static str> {
        cpu::path().filter(|_| Self::cpu_serves())
    }

    /// The CPU's conversion if it failed its check against the
    /// scalar code and is not used (never on healthy hardware).
    pub(crate) fn cpu_rejected() -> Option<&'static str> {
        cpu::path().filter(|_| !Self::cpu_serves())
    }

    /// `None` until the check has run in this process (a
    /// conversion, [`Self::cpu_path`] or [`Self::cpu_rejected`]
    /// runs it); then the latter's answer. It never runs the check
    /// itself.
    pub(crate) fn cpu_checked() -> Option<Option<&'static str>> {
        SERVES[Self::SLOT]
            .get()
            .map(|&serves| cpu::path().filter(|_| !serves))
    }

    /// Whether the CPU's conversion serves, resolved once per
    /// process: the CPU has it and it gave the scalar code's values
    /// on every code, and back.
    fn cpu_serves() -> bool {
        *SERVES[Self::SLOT].get_or_init(|| {
            cpu::path().is_some() && Self::cpu_agrees_with_scalar()
        })
    }

    /// `f32`s to check a conversion to codes on: every code's
    /// value, the ties between neighbours and the `f32`s either
    /// side of each, both signs; and zero, the underflow, the
    /// overflow, an infinity and a NaN.
    fn check_values() -> Vec<f32> {
        // The least code's value: 2^-6 for E3M4.
        let least = Self(1).to_f32();
        let mut xs = vec![
            0.0,
            least / 4.0,
            least / 8.0,
            f32::MIN_POSITIVE / 2.0,
            Self::MAX + 32.0 * least,
            Self::MAX + 64.0 * least,
            1e30,
            f32::INFINITY,
            f32::NAN,
        ];
        for b in 0..NAN - 1 {
            let x = Self(b).to_f32();
            let next = Self(b + 1).to_f32();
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

    /// Through [`cpu`], eight a step, against the scalar code, bit
    /// for bit (NaN for NaN), at two factors: every code to `f32`,
    /// and [`Self::check_values`] to codes.
    fn cpu_agrees_with_scalar() -> bool {
        let codes: Vec<u8> = (0..=u8::MAX).collect();
        let xs = Self::check_values();
        let mut read = vec![0f32; codes.len()];
        let mut back = vec![0u8; xs.len()];

        [1.0f32, 0.25].into_iter().all(|by| {
            let from = cpu::from_fp8s::<E, M>(
                codes.as_chunks().0,
                by,
                read.as_chunks_mut().0,
            );
            let to = cpu::to_fp8s::<E, M>(
                xs.as_chunks().0,
                by,
                back.as_chunks_mut().0,
            );

            8 * from == codes.len()
                && 8 * to == xs.len()
                && codes.iter().zip(&read).all(|(&b, x)| {
                    let want = Self(b).to_f32() * by;
                    x.to_bits() == want.to_bits()
                        || (x.is_nan() && want.is_nan())
                })
                && xs
                    .iter()
                    .zip(&back)
                    .all(|(&x, &b)| b == Self::from_f32(x * by).0)
        })
    }

    /// The `f32` this equals: every code but NaN is one exactly. A
    /// significand of `M + 1` bits (the implicit one unless the
    /// exponent is 0) times `2^(e - BIAS - M)`, a subnormal's `e`
    /// read as 1.
    pub(crate) fn to_f32(self) -> f32 {
        let b = self.0;
        if b & NAN == NAN {
            return f32::NAN;
        }
        let e = u32::from(b >> M) & Self::E_MASK;
        let m = u32::from(b) & Self::M_MASK;
        let sig = if e == 0 {
            m
        } else {
            Self::ONE | m
        };
        // Rebias to 127.
        let unit = f32::from_bits((e.max(1) + Self::STEP) << 23);
        let x = sig as f32 * unit;

        if b & 0x80 == 0 {
            x
        } else {
            -x
        }
    }

    /// The code nearest `x`, ties to even: past [`Self::MAX`] it is
    /// that, there being no infinity; NaN is the NaN code,
    /// unsigned.
    pub(crate) fn from_f32(x: f32) -> Self {
        if x.is_nan() {
            return Self(NAN);
        }
        let sign = ((x.to_bits() >> 24) & 0x80) as u8;
        let a = x.abs().min(Self::MAX);
        // The `f32`'s biased exponent, at least the least normal
        // value's: below it a code is subnormal, in the same steps.
        let exp = (a.to_bits() >> 23).max(Self::FLOOR);
        // `a` in its binade's steps, `2^-M` of its power of two:
        // `2^M` to twice that of them, the latter carrying into the
        // next binade; 0 to `2^M` below.
        let unit = f32::from_bits((Self::UNIT - exp) << 23);
        let steps = (a * unit).round_ties_even() as u32;

        Self(sign | (((exp - Self::FLOOR) << M) + steps) as u8)
    }
}

/// NEON (the aarch64 baseline), on little-endian targets only, eight
/// components a step, as many steps as both sides hold; each returns
/// the steps done.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod cpu {
    use std::arch::aarch64::*;

    use super::{FP8, NAN};

    pub(super) const BUILT: bool = true;

    pub(super) fn path() -> Option<&'static str> {
        Some("NEON")
    }

    pub(super) fn from_fp8s<const E: i32, const M: i32>(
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
                values::<E, M>(vmovl_u16(vget_low_u16(b)), by, o);
                values::<E, M>(vmovl_high_u16(b), by, o.add(4));
            }
            n += 1;
        }

        n
    }

    /// Four codes' values times `by`, stored at `out`:
    /// [`FP8::to_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// `out` is valid for writing four `f32`s.
    #[inline]
    unsafe fn values<const E: i32, const M: i32>(
        b: uint32x4_t,
        by: f32,
        out: *mut f32,
    ) {
        // SAFETY: NEON is baseline; the store is the caller's.
        unsafe {
            let e = vandq_u32(
                vshrq_n_u32::<M>(b),
                vdupq_n_u32(FP8::<E, M>::E_MASK),
            );
            let m = vandq_u32(b, vdupq_n_u32(FP8::<E, M>::M_MASK));
            // The implicit bit, where the exponent is not 0.
            let one = vandq_u32(
                vtstq_u32(e, e),
                vdupq_n_u32(FP8::<E, M>::ONE),
            );
            let sig = vcvtq_f32_u32(vorrq_u32(m, one));
            let exp = vmaxq_u32(e, vdupq_n_u32(1));
            let unit = vreinterpretq_f32_u32(vshlq_n_u32::<23>(
                vaddq_u32(exp, vdupq_n_u32(FP8::<E, M>::STEP)),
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

    pub(super) fn to_fp8s<const E: i32, const M: i32>(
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
                let low = vmovn_u32(codes::<E, M>(x, by));
                let high = vmovn_u32(codes::<E, M>(x.add(4), by));
                let b = vmovn_u16(vcombine_u16(low, high));
                vst1_u8(o.as_mut_ptr(), b);
            }
            n += 1;
        }

        n
    }

    /// The codes of the four `f32`s at `xs` times `by`:
    /// [`FP8::from_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// `xs` is valid for reading four `f32`s.
    #[inline]
    unsafe fn codes<const E: i32, const M: i32>(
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
            let a = vminq_f32(
                vabsq_f32(x),
                vdupq_n_f32(FP8::<E, M>::MAX),
            );
            let floor = vdupq_n_u32(FP8::<E, M>::FLOOR);
            let exp = vmaxq_u32(
                vshrq_n_u32::<23>(vreinterpretq_u32_f32(a)),
                floor,
            );
            let unit = vreinterpretq_f32_u32(vshlq_n_u32::<23>(
                vsubq_u32(vdupq_n_u32(FP8::<E, M>::UNIT), exp),
            ));
            // To nearest, ties to even.
            let steps = vcvtnq_u32_f32(vmulq_f32(a, unit));
            let code = vaddq_u32(
                vshlq_n_u32::<M>(vsubq_u32(exp, floor)),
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

    use super::{super::features, FP8, NAN};

    pub(super) const BUILT: bool = true;

    fn avx2() -> bool {
        features::has(super::FP8_CPU_NEEDS)
    }

    pub(super) fn path() -> Option<&'static str> {
        avx2().then_some("AVX2")
    }

    pub(super) fn from_fp8s<const E: i32, const M: i32>(
        bytes: &[[u8; 8]],
        by: f32,
        out: &mut [[f32; 8]],
    ) -> usize {
        if !avx2() {
            return 0;
        }

        // SAFETY: the feature is detected.
        unsafe { from_fp8s_avx2::<E, M>(bytes, by, out) }
    }

    pub(super) fn to_fp8s<const E: i32, const M: i32>(
        xs: &[[f32; 8]],
        by: f32,
        out: &mut [[u8; 8]],
    ) -> usize {
        if !avx2() {
            return 0;
        }

        // SAFETY: the feature is detected.
        unsafe { to_fp8s_avx2::<E, M>(xs, by, out) }
    }

    /// [`FP8::to_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn from_fp8s_avx2<const E: i32, const M: i32>(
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
                let set = |x: u32| _mm256_set1_epi32(x as i32);
                let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    b.as_ptr().cast(),
                ));
                let e = _mm256_and_si256(
                    _mm256_srli_epi32::<M>(b),
                    set(FP8::<E, M>::E_MASK),
                );
                let m = _mm256_and_si256(b, set(FP8::<E, M>::M_MASK));
                // The implicit bit, where the exponent is not 0.
                let one = _mm256_andnot_si256(
                    _mm256_cmpeq_epi32(e, _mm256_setzero_si256()),
                    set(FP8::<E, M>::ONE),
                );
                let sig = _mm256_cvtepi32_ps(_mm256_or_si256(m, one));
                let exp = _mm256_max_epu32(e, set(1));
                let unit =
                    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(
                        _mm256_add_epi32(exp, set(FP8::<E, M>::STEP)),
                    ));
                let nan = set(u32::from(NAN));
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

    /// [`FP8::from_f32`]'s steps, a lane each.
    ///
    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    unsafe fn to_fp8s_avx2<const E: i32, const M: i32>(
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
                let set = |x: u32| _mm256_set1_epi32(x as i32);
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
                    _mm256_set1_ps(FP8::<E, M>::MAX),
                );
                let floor = set(FP8::<E, M>::FLOOR);
                let exp = _mm256_max_epu32(
                    _mm256_srli_epi32::<23>(_mm256_castps_si256(a)),
                    floor,
                );
                let unit =
                    _mm256_castsi256_ps(_mm256_slli_epi32::<23>(
                        _mm256_sub_epi32(set(FP8::<E, M>::UNIT), exp),
                    ));
                // To nearest, ties to even: MXCSR's default.
                let steps =
                    _mm256_cvtps_epi32(_mm256_mul_ps(a, unit));
                let code = _mm256_add_epi32(
                    _mm256_slli_epi32::<M>(_mm256_sub_epi32(
                        exp, floor,
                    )),
                    steps,
                );
                // A NaN's lane held no code.
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
                let code = _mm256_blendv_epi8(
                    _mm256_or_si256(code, sign),
                    set(u32::from(NAN)),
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

/// No conversion by the CPU: [`FP8::to_f32`] and [`FP8::from_f32`] do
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

    pub(super) fn from_fp8s<const E: i32, const M: i32>(
        _: &[[u8; 8]],
        _: f32,
        _: &mut [[f32; 8]],
    ) -> usize {
        0
    }

    pub(super) fn to_fp8s<const E: i32, const M: i32>(
        _: &[[f32; 8]],
        _: f32,
        _: &mut [[u8; 8]],
    ) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `$body::<E, M>()` for every format there is, E3M4 and the
    /// paper's E4M3 among them.
    macro_rules! every_format {
        ($body:ident) => {
            $body::<2, 5>();
            $body::<3, 4>();
            $body::<4, 3>();
            $body::<5, 2>();
            $body::<6, 1>();
        };
    }

    /// The bias, by the definition.
    fn bias<const E: i32>() -> i32 {
        2i32.pow(E as u32 - 1) - 1
    }

    /// The definition, in `f64`:
    /// `(-1)^s x 2^(e - bias) x (1 + m / 2^M)`, or
    /// `2^(1 - bias) x m / 2^M` for `e = 0`; `None` for NaN.
    fn defined<const E: i32, const M: i32>(b: u8) -> Option<f64> {
        let s = if b & 0x80 == 0 {
            1.0
        } else {
            -1.0
        };
        let e = i32::from((b & 0x7f) >> M);
        let m = f64::from(b & 0x7f) % 2f64.powi(M) / 2f64.powi(M);
        let bias = bias::<E>();

        match (e, b & 0x7f) {
            (_, 0x7f) => None,
            (0, _) => Some(s * 2f64.powi(1 - bias) * m),
            _ => Some(s * 2f64.powi(e - bias) * (1.0 + m)),
        }
    }

    /// The code nearest `x` by the definition, every code tried: of
    /// two as near, the even one.
    fn nearest<const E: i32, const M: i32>(x: f32) -> u8 {
        let a = f64::from(x.abs());
        let mut best = (f64::INFINITY, 0u8);
        for b in 0..NAN {
            let off = (defined::<E, M>(b).expect("finite") - a).abs();
            if off < best.0 || (off == best.0 && b & 1 == 0) {
                best = (off, b);
            }
        }

        best.1 | ((x.to_bits() >> 24) & 0x80) as u8
    }

    #[test]
    fn every_code_reads_as_the_value_it_encodes() {
        fn reads<const E: i32, const M: i32>() {
            for b in 0..=u8::MAX {
                let got = FP8::<E, M>(b).to_f32();
                match defined::<E, M>(b) {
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
            assert_eq!(FP8::<E, M>(0x7e).to_f32(), FP8::<E, M>::MAX);
        }
        every_format!(reads);

        assert_eq!(E3M4::MAX, 30.0);
        assert_eq!(E3M4::from_bits(0x01).to_f32(), 2f32.powi(-6));
        assert_eq!(E3M4::from_bits(0x10).to_f32(), 0.25);
        // The paper's E4M3 (its table 1): the largest value, the
        // least normal one and the least.
        type E4M3 = FP8<4, 3>;
        assert_eq!(E4M3::MAX, 448.0);
        assert_eq!(E4M3::from_bits(0x08).to_f32(), 2f32.powi(-6));
        assert_eq!(E4M3::from_bits(0x01).to_f32(), 2f32.powi(-9));
    }

    #[test]
    fn every_code_survives_the_trip_through_f32() {
        fn survives<const E: i32, const M: i32>() {
            for b in 0..=u8::MAX {
                let x = FP8::<E, M>(b).to_f32();
                let back = FP8::<E, M>::from_f32(x).0;
                if x.is_nan() {
                    assert_eq!(back, NAN, "{b:#04x}");
                } else {
                    assert_eq!(back, b, "{b:#04x}");
                }
            }
        }
        every_format!(survives);
    }

    /// Against [`nearest`], the independent oracle: random `f32`s
    /// of every exponent a code spans, and every tie and near-tie.
    #[test]
    fn an_f32_rounds_to_the_nearest_code_ties_to_even() {
        fn rounds<const E: i32, const M: i32>() {
            let mut state = 0x5EEDu64;
            let mut next = || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 32) as u32
            };
            let mut xs = FP8::<E, M>::check_values();
            // From four binades under the least code to three past
            // the largest: 2^-10 to 2^7 for E3M4.
            let bias = bias::<E>() as u32;
            let (low, span) = (124 - bias - M as u32, 2 * bias + 12);
            for _ in 0..1 << 16 {
                let bits = next();
                let exp = low + (bits >> 23) % span;
                xs.push(f32::from_bits(
                    (bits & 0x807f_ffff) | (exp << 23),
                ));
            }

            for x in xs {
                let got = FP8::<E, M>::from_f32(x).0;
                if x.is_nan() {
                    assert_eq!(got, NAN);
                } else {
                    assert_eq!(
                        got,
                        nearest::<E, M>(x),
                        "{x:e} ({:#010x})",
                        x.to_bits()
                    );
                }
            }
        }
        every_format!(rounds);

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
            assert_eq!(E3M4::from_f32(x).0, b, "{x}");
        }
    }

    /// Rows through [`FP8::from_f32s`] and [`FP8::to_f32s`] at
    /// lengths that leave every tail, against the scalar code.
    #[test]
    fn a_row_converts_as_its_components_do_one_by_one() {
        fn converts<const E: i32, const M: i32>() {
            let xs = FP8::<E, M>::check_values();
            let codes: Vec<FP8<E, M>> =
                (0..=u8::MAX).map(FP8).collect();
            let same = |x: f32, want: f32| {
                x.to_bits() == want.to_bits()
                    || (x.is_nan() && want.is_nan())
            };

            for by in [1.0f32, 64.0, 0.001] {
                for len in (0..=17).chain([xs.len()]) {
                    let xs = &xs[xs.len() - len..];
                    let mut got = vec![FP8::<E, M>::default(); len];
                    FP8::from_f32s(xs, by, &mut got);
                    for (&x, &got) in xs.iter().zip(&got) {
                        assert_eq!(
                            got,
                            FP8::from_f32(x * by),
                            "{x:e}"
                        );
                    }
                }
                for len in (0..=17).chain([codes.len()]) {
                    let codes = &codes[codes.len() - len..];
                    let mut got = vec![0f32; len];
                    FP8::to_f32s(codes, by, &mut got);
                    for (&c, &x) in codes.iter().zip(&got) {
                        assert!(same(x, c.to_f32() * by), "{c:?}");
                    }
                }
            }
        }
        every_format!(converts);
    }

    /// A row's scale is a power of two that puts its largest
    /// magnitude in the widest binade held whole, whatever the
    /// row's own scale: [8, 16) for E3M4.
    #[test]
    fn a_scale_brings_the_largest_magnitude_into_the_top_binade() {
        fn scales<const E: i32, const M: i32>() {
            let bias = bias::<E>();
            let binade = 2f32.powi(bias)..2f32.powi(bias + 1);
            for top in [1.0f32, -0.9, 0.036, 30.0, 3e9, 1e-20] {
                let by =
                    FP8::<E, M>::scale(&[top / 3.0, top, -top / 2.0]);
                assert_eq!(by.to_bits() & 0x7f_ffff, 0, "{top}");
                assert!(binade.contains(&(top * by).abs()), "{top}");
                assert!(by.recip().is_normal(), "{top}");
            }
            // The largest `f32`s, a binade up, and a subnormal one:
            // the inverse stays normal.
            for top in
                [f32::MAX, 2f32.powi(127), 1.9 * 2f32.powi(126)]
            {
                assert_eq!(
                    FP8::<E, M>::scale(&[top]),
                    2f32.powi(bias - 126),
                    "{top:e}"
                );
            }
            assert_eq!(
                FP8::<E, M>::scale(&[f32::MIN_POSITIVE / 2.0]),
                2f32.powi(126)
            );
            for xs in [
                &[][..],
                &[0.0, -0.0],
                &[1.0, f32::INFINITY],
                &[1.0, f32::NAN],
            ] {
                assert_eq!(FP8::<E, M>::scale(xs), 1.0, "{xs:?}");
            }
        }
        every_format!(scales);

        assert!((8.0..16.0).contains(&(5.0 * E3M4::scale(&[5.0]))));
        assert_eq!(E3M4::scale(&[f32::MAX]), 2f32.powi(-123));
    }

    /// A scaled row comes back within half a step of each
    /// component, `2^-(M + 1)` of it, or of `2^(1 - 2 bias)` of the
    /// largest for a smaller one: a thirty-second, of 2^-5, for
    /// E3M4.
    #[test]
    fn a_scaled_row_comes_back_within_half_a_step() {
        fn comes_back<const E: i32, const M: i32>() {
            let normal = 2f32.powi(1 - 2 * bias::<E>());
            let half = 2f32.powi(-(M + 1));
            for scale in [1.0f32, 1e-6, 7e7] {
                let xs: Vec<f32> = (0..100)
                    .map(|i| {
                        let x = ((i * 37 % 101) as f32 - 50.0) / 50.0;
                        x * x * x * scale
                    })
                    .collect();
                let by = FP8::<E, M>::scale(&xs);
                let mut held = vec![FP8::<E, M>::default(); xs.len()];
                FP8::from_f32s(&xs, by, &mut held);
                let mut back = vec![0f32; xs.len()];
                FP8::to_f32s(&held, by.recip(), &mut back);
                let top = xs.iter().fold(0f32, |m, x| m.max(x.abs()));

                for (&x, &y) in xs.iter().zip(&back) {
                    let room = x.abs().max(top * normal) * half;
                    assert!((x - y).abs() <= room, "{x:e} as {y:e}");
                }
            }
        }
        every_format!(comes_back);
    }

    /// The largest `f32`s come back finite: a code rounded up to
    /// the next power of two would read back as infinity.
    #[test]
    fn the_largest_f32s_come_back_finite() {
        fn finite<const E: i32, const M: i32>() {
            // Between the last two mantissas, were the last a code.
            let tie = (2.0 - 2f32.powi(-(M + 1))) * 2f32.powi(127);
            for top in [
                f32::MAX,
                tie,
                f32::from_bits(tie.to_bits() - 1),
                2f32.powi(127),
                f32::from_bits(2f32.powi(127).to_bits() - 1),
            ] {
                let xs = [
                    top,
                    -top,
                    top / 3.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.5,
                ];
                let by = FP8::<E, M>::scale(&xs);
                let mut held = [FP8::<E, M>::default(); 9];
                FP8::from_f32s(&xs, by, &mut held);
                let mut back = [0f32; 9];
                FP8::to_f32s(&held, by.recip(), &mut back);
                assert!(
                    back.iter().all(|x| x.is_finite()),
                    "{top:e}"
                );
                // Within the format's half step, or the largest
                // value a code stops at: a step under 2.
                let off = (f64::from(back[0]) - f64::from(top)).abs();
                let room = f64::from(top) / (2f64.powi(M) - 1.0);
                assert!(off <= room, "{top:e}");
                assert_eq!(back[1], -back[0], "{top:e}");
            }
        }
        every_format!(finite);
    }

    /// Each format's check has a slot of its own: on a healthy
    /// CPU all resolve alike, so a shared one would not show.
    #[test]
    fn every_format_has_its_own_slot() {
        let slots = [
            FP8::<2, 5>::SLOT,
            FP8::<3, 4>::SLOT,
            FP8::<4, 3>::SLOT,
            FP8::<5, 2>::SLOT,
            FP8::<6, 1>::SLOT,
        ];
        assert!(slots.is_sorted_by(|a, b| a < b), "{slots:?}");
        assert!(slots.iter().all(|&s| s < SERVES.len()));
    }

    /// Where the CPU has the path, it passes its first-use check
    /// and serves; the doctor's accessors say so.
    #[test]
    fn the_cpu_path_passes_its_check() {
        fn passes<const E: i32, const M: i32>() {
            assert!(
                FP8::<E, M>::cpu_agrees_with_scalar()
                    || cpu::path().is_none()
            );
            assert_eq!(
                FP8::<E, M>::cpu_serves(),
                cpu::path().is_some()
            );
            assert_eq!(FP8::<E, M>::cpu_path(), cpu::path());
            assert_eq!(FP8::<E, M>::cpu_rejected(), None);
            assert_eq!(FP8::<E, M>::cpu_checked(), Some(None));
        }
        every_format!(passes);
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
                "no CPU path for FP8 here: the equivalence tests \
                 would compare the scalar code with itself"
            );
        }
    }
}
