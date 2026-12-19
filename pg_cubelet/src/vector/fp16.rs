//! IEEE 754-2008 binary16, [`FP16`]: `halfvec`'s component, to and
//! from `f32`, one at a time, and a row at a time by the CPU's own
//! conversion where it has one ([`cpu`]). No pgrx, so
//! `bench/vector/kernels` can include this file.

use std::sync::OnceLock;

/// A component's binary16 bits. A newtype: its `u16` is bits, not a
/// number. `Default` is +0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct FP16(u16);

/// Whether the CPU's conversion serves: [`FP16::cpu_serves`], once
/// resolved.
static SERVES: OnceLock<bool> = OnceLock::new();

/// Whether this build has a CPU conversion for this CPU family (the
/// CPU may still lack its features).
pub(crate) const FP16_CPU_BUILT: bool = cpu::BUILT;

/// The x86_64 features the CPU's conversion needs, for
/// `cubelet.doctor()` to name; its tests hold them in step with
/// [`cpu`]'s check.
pub(crate) const FP16_CPU_NEEDS: &[&str] = &["avx", "f16c"];

impl FP16 {
    pub(crate) const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub(crate) const fn to_bits(self) -> u16 {
        self.0
    }

    /// `held`'s bytes, native-endian, for as long as `held`.
    fn ne_bytes(held: &[Self]) -> &[u8] {
        // SAFETY: the `FP16`s' own bytes (each a transparent
        // `u16`); a `u8` needs no alignment.
        unsafe {
            std::slice::from_raw_parts(
                held.as_ptr().cast(),
                size_of_val(held),
            )
        }
    }

    /// `held`'s bits, for as long as `held`.
    fn bits_mut(held: &mut [Self]) -> &mut [u16] {
        // SAFETY: `FP16` is a transparent `u16`: the same size,
        // bits and alignment; and every `u16` is an `FP16`.
        unsafe {
            std::slice::from_raw_parts_mut(
                held.as_mut_ptr().cast(),
                held.len(),
            )
        }
    }

    /// The native-endian FP16s in `bytes`, at any alignment (a
    /// datum's), into `out`, which holds as many: eight at a time
    /// by the CPU (`fcvtl` on aarch64, F16C on x86_64), the rest by
    /// [`Self::to_f32`]. Both are exact; a signalling NaN may come
    /// out quiet.
    pub(crate) fn ne_bytes_to_f32s(
        bytes: &[u8],
        out: &mut [f32],
    ) {
        assert_eq!(bytes.len(), 2 * out.len()); // internal
        let done = if Self::cpu_serves() {
            8 * cpu::from_fp16s(
                bytes.as_chunks::<16>().0,
                out.as_chunks_mut::<8>().0,
            )
        } else {
            0
        };
        let (rest, _) = bytes[2 * done..].as_chunks::<2>();

        for (x, &b) in out[done..].iter_mut().zip(rest) {
            *x = Self(u16::from_ne_bytes(b)).to_f32();
        }
    }

    /// `held`'s values into `out`, which holds as many:
    /// [`Self::ne_bytes_to_f32s`] of its own bytes.
    pub(crate) fn to_f32s(
        held: &[Self],
        out: &mut [f32],
    ) {
        Self::ne_bytes_to_f32s(Self::ne_bytes(held), out);
    }

    /// `xs` to the nearest codes (ties to even) into `out`, which
    /// holds as many: eight at a time by the CPU (`fcvtn` on
    /// aarch64, F16C on x86_64), the rest by [`Self::from_f32`],
    /// which rounds alike. An FP16's own value comes back exact (a
    /// `halfvec` row); any other rounds.
    pub(crate) fn from_f32s(
        xs: &[f32],
        out: &mut [Self],
    ) {
        assert_eq!(xs.len(), out.len()); // internal
        let out = Self::bits_mut(out);
        let done = if Self::cpu_serves() {
            8 * cpu::to_fp16s(
                xs.as_chunks::<8>().0,
                out.as_chunks_mut::<8>().0,
            )
        } else {
            0
        };

        for (b, &x) in out[done..].iter_mut().zip(&xs[done..]) {
            *b = Self::from_f32(x).0;
        }
    }

    /// The CPU's conversion of FP16 this build uses, if any.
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
        SERVES.get().map(|&serves| cpu::path().filter(|_| !serves))
    }

    /// Whether the CPU's conversion serves, resolved once per
    /// process: the CPU has it and it gave the scalar code's values
    /// on every code that is not NaN, and back.
    fn cpu_serves() -> bool {
        *SERVES.get_or_init(|| {
            cpu::path().is_some() && Self::cpu_agrees_with_scalar()
        })
    }

    /// Through [`cpu`], eight a step, against the scalar code, bit
    /// for bit: every code that is not NaN to `f32`, and those
    /// `f32`s and ties and near-ties at every exponent a code spans
    /// to codes.
    fn cpu_agrees_with_scalar() -> bool {
        let mut codes: Vec<u16> = (0..=u16::MAX)
            .filter(|&b| !Self(b).to_f32().is_nan())
            .collect();
        // 63,490 of them: padded with zeros to whole steps, so the
        // last (-65504, -inf) are checked too.
        codes.resize(codes.len().next_multiple_of(8), 0);
        let bytes: Vec<u8> =
            codes.iter().flat_map(|b| b.to_ne_bytes()).collect();
        let mut xs = vec![0f32; codes.len()];
        let from = cpu::from_fp16s(
            bytes.as_chunks().0,
            xs.as_chunks_mut().0,
        );
        let read = 8 * from == codes.len()
            && codes.iter().zip(&xs).all(|(&b, x)| {
                x.to_bits() == Self(b).to_f32().to_bits()
            });
        for e in 90..=145u32 {
            for frac in [0x1000, 0x3000, 0x1001, 0xfff, 0x7f_f000] {
                xs.push(f32::from_bits((e << 23) | frac));
            }
        }
        xs.truncate(xs.len() / 8 * 8);
        let mut back = vec![0u16; xs.len()];
        let to =
            cpu::to_fp16s(xs.as_chunks().0, back.as_chunks_mut().0);

        read && 8 * to == xs.len()
            && xs
                .iter()
                .zip(&back)
                .all(|(&x, &b)| b == Self::from_f32(x).0)
    }

    /// The `f32` this equals: every code is one exactly (IEEE
    /// 754-2008, 3.6: 1 sign, 5 exponent bits biased by 15, 10
    /// fraction bits; exponent 0 is zero or subnormal, 31 infinity
    /// or NaN).
    pub(crate) fn to_f32(self) -> f32 {
        let b = self.0;
        let sign = u32::from(b & 0x8000) << 16;
        let exp = u32::from((b >> 10) & 0x1f);
        let frac = u32::from(b & 0x3ff);

        match exp {
            // Subnormal (or zero): `frac x 2^-24`, exact in an
            // `f32`.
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
            _ => f32::from_bits(
                sign | ((exp + 112) << 23) | (frac << 13),
            ),
        }
    }

    /// The code nearest `x`, ties to even, as IEEE 754's default
    /// rounding and the CPU's conversions have it: past 65504 by
    /// half a step, infinity; NaN stays NaN, quiet, its top
    /// fraction bits kept. An FP16's own value comes back exact.
    pub(crate) fn from_f32(x: f32) -> Self {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0xff {
            let nan = if frac == 0 {
                0
            } else {
                0x200 | (frac >> 13) as u16
            };

            return Self(sign | 0x7c00 | nan);
        }
        // The code's biased exponent.
        let e = exp - 127 + 15;
        if e >= 31 {
            return Self(sign | 0x7c00);
        }
        // Keep `kept` and round on the `rest` bits below it: a
        // carry out of the fraction steps the exponent, up to
        // infinity.
        let round = |kept: u32, rest: u32, half: u32| {
            let up = rest > half || (rest == half && kept & 1 == 1);
            kept + u32::from(up)
        };
        let b = if e >= 1 {
            let kept = ((e as u32) << 10) | (frac >> 13);
            round(kept, frac & 0x1fff, 0x1000)
        } else {
            // A subnormal code, `m x 2^-24`: the 24-bit significand
            // shifted right by `14 - e`; past 24 bits it is below
            // half the smallest subnormal and rounds to zero.
            let shift = (14 - e) as u32;
            if shift > 24 {
                0
            } else {
                let m = frac | 0x80_0000;
                round(
                    m >> shift,
                    m & ((1 << shift) - 1),
                    1 << (shift - 1),
                )
            }
        };

        Self(sign | b as u16)
    }
}

/// NEON (the aarch64 baseline), on little-endian targets only:
/// `fcvtl`/`fcvtl2` and `fcvtn`/`fcvtn2`, eight components a step,
/// as many steps as both sides hold; each returns the steps done.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod cpu {
    use std::arch::aarch64::*;

    pub(super) const BUILT: bool = true;

    pub(super) fn path() -> Option<&'static str> {
        Some("NEON")
    }

    pub(super) fn from_fp16s(
        bytes: &[[u8; 16]],
        out: &mut [[f32; 8]],
    ) -> usize {
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `b` holds the 16 bytes of 8
            // FP16s and `o` 8 `f32`s: the load and the two stores
            // stay inside them; `vld1q_u8` reads bytes, aligned
            // anywhere.
            unsafe {
                let h = vreinterpretq_u16_u8(vld1q_u8(b.as_ptr()));
                let low = vcvt_f32_f16(vreinterpret_f16_u16(
                    vget_low_u16(h),
                ));
                let high =
                    vcvt_high_f32_f16(vreinterpretq_f16_u16(h));
                vst1q_f32(o.as_mut_ptr(), low);
                vst1q_f32(o.as_mut_ptr().add(4), high);
            }
            n += 1;
        }

        n
    }

    pub(super) fn to_fp16s(
        xs: &[[f32; 8]],
        out: &mut [[u16; 8]],
    ) -> usize {
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: NEON is baseline. `x` holds 8 `f32`s and `o` 8
            // `u16`s: the two loads and the store stay inside them.
            unsafe {
                let low = vld1q_f32(x.as_ptr());
                let high = vld1q_f32(x.as_ptr().add(4));
                let h = vcvt_high_f16_f32(vcvt_f16_f32(low), high);
                vst1q_u16(o.as_mut_ptr(), vreinterpretq_u16_f16(h));
            }
            n += 1;
        }

        n
    }
}

/// F16C (every AVX2 CPU has it), where detected: `vcvtph2ps` and
/// `vcvtps2ph`, eight components a step, as many steps as both sides
/// hold; each returns the steps done.
#[cfg(target_arch = "x86_64")]
mod cpu {
    use std::arch::x86_64::*;

    pub(super) const BUILT: bool = true;

    fn f16c() -> bool {
        is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("f16c")
    }

    pub(super) fn path() -> Option<&'static str> {
        f16c().then_some("F16C")
    }

    pub(super) fn from_fp16s(
        bytes: &[[u8; 16]],
        out: &mut [[f32; 8]],
    ) -> usize {
        if !f16c() {
            return 0;
        }

        // SAFETY: both features detected.
        unsafe { from_fp16s_f16c(bytes, out) }
    }

    pub(super) fn to_fp16s(
        xs: &[[f32; 8]],
        out: &mut [[u16; 8]],
    ) -> usize {
        if !f16c() {
            return 0;
        }

        // SAFETY: both features detected.
        unsafe { to_fp16s_f16c(xs, out) }
    }

    /// # Safety
    /// The CPU has AVX and F16C.
    #[target_feature(enable = "avx,f16c")]
    unsafe fn from_fp16s_f16c(
        bytes: &[[u8; 16]],
        out: &mut [[f32; 8]],
    ) -> usize {
        let mut n = 0;
        for (b, o) in bytes.iter().zip(out.iter_mut()) {
            // SAFETY: `b` holds 16 bytes and `o` 8 `f32`s: the load
            // and the store stay inside them; `loadu` and `storeu`
            // take any alignment.
            unsafe {
                let h = _mm_loadu_si128(b.as_ptr().cast());
                _mm256_storeu_ps(o.as_mut_ptr(), _mm256_cvtph_ps(h));
            }
            n += 1;
        }

        n
    }

    /// # Safety
    /// The CPU has AVX and F16C.
    #[target_feature(enable = "avx,f16c")]
    unsafe fn to_fp16s_f16c(
        xs: &[[f32; 8]],
        out: &mut [[u16; 8]],
    ) -> usize {
        let mut n = 0;
        for (x, o) in xs.iter().zip(out.iter_mut()) {
            // SAFETY: `x` holds 8 `f32`s and `o` 8 `u16`s: the load
            // and the store stay inside them; `loadu` and `storeu`
            // take any alignment.
            unsafe {
                let x = _mm256_loadu_ps(x.as_ptr());
                let h =
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x);
                _mm_storeu_si128(o.as_mut_ptr().cast(), h);
            }
            n += 1;
        }

        n
    }
}

/// No conversion by the CPU: [`FP16::to_f32`] and
/// [`FP16::from_f32`] do every component.
#[cfg(not(any(
    all(target_arch = "aarch64", target_endian = "little"),
    target_arch = "x86_64"
)))]
mod cpu {
    pub(super) const BUILT: bool = false;

    pub(super) fn path() -> Option<&'static str> {
        None
    }

    pub(super) fn from_fp16s(
        _: &[[u8; 16]],
        _: &mut [[f32; 8]],
    ) -> usize {
        0
    }

    pub(super) fn to_fp16s(
        _: &[[f32; 8]],
        _: &mut [[u16; 8]],
    ) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code, at an odd byte offset as a short-header datum's,
    /// through [`FP16::ne_bytes_to_f32s`] at lengths that leave
    /// every tail, against [`FP16::to_f32`]: the same `f32`, or NaN
    /// for NaN.
    #[test]
    fn a_row_converts_as_its_components_do_one_by_one() {
        let mut buf = vec![0u8];
        buf.extend((0..=u16::MAX).flat_map(u16::to_ne_bytes));
        let all = &buf[1..];
        let check = |bytes: &[u8], got: &[f32]| {
            let (codes, _) = bytes.as_chunks::<2>();
            for (&b, &x) in codes.iter().zip(got) {
                let b = u16::from_ne_bytes(b);
                let want = FP16(b).to_f32();
                assert!(
                    x.to_bits() == want.to_bits()
                        || (x.is_nan() && want.is_nan()),
                    "{b:#06x}: {x} against {want}"
                );
            }
        };
        let mut out = vec![0f32; 1 << 16];
        FP16::ne_bytes_to_f32s(all, &mut out);
        check(all, &out);

        for len in 0..=17 {
            let bytes = &all[2 * 0x3bf0..][..2 * len];
            let mut out = vec![0f32; len];
            FP16::ne_bytes_to_f32s(bytes, &mut out);
            check(bytes, &out);
        }
    }

    /// Every code's value back to its code through
    /// [`FP16::from_f32s`], at lengths that leave every tail; and
    /// through [`FP16::to_f32s`] as from a datum's bytes.
    #[test]
    fn a_row_of_fp16_values_converts_back_to_its_codes() {
        let all: Vec<FP16> = (0..=u16::MAX).map(FP16).collect();
        let mut xs = vec![0f32; all.len()];
        FP16::to_f32s(&all, &mut xs);
        let check = |want: &[FP16], got: &[FP16]| {
            for (&w, &b) in want.iter().zip(got) {
                let nan = w.to_f32().is_nan();
                assert!(
                    b == w || (nan && b.to_f32().is_nan()),
                    "{w:?} came back {b:?}"
                );
            }
        };
        for (&b, &x) in all.iter().zip(&xs) {
            let want = b.to_f32();
            assert!(
                x.to_bits() == want.to_bits()
                    || (x.is_nan() && want.is_nan()),
                "{b:?}"
            );
        }
        let mut back = vec![FP16::default(); all.len()];
        FP16::from_f32s(&xs, &mut back);
        check(&all, &back);

        for len in 0..=17 {
            let mut back = vec![FP16::default(); len];
            FP16::from_f32s(&xs[0xbbf0..][..len], &mut back);
            check(&all[0xbbf0..][..len], &back);
        }
    }

    #[test]
    fn every_code_survives_the_trip_through_f32() {
        for b in 0..=u16::MAX {
            let x = FP16(b).to_f32();
            if x.is_nan() {
                assert!(
                    FP16::from_f32(x).to_f32().is_nan(),
                    "{b:#06x}"
                );
            } else {
                assert_eq!(FP16::from_f32(x).0, b, "{b:#06x}");
            }
        }
    }

    #[test]
    fn an_f32_rounds_to_the_nearest_code_ties_to_even() {
        for (x, b) in [
            (1.000_000_1f32, 0x3c00u16),
            // Half a step above 1: a tie, to the even 1.
            (1.0 + 2f32.powi(-11), 0x3c00),
            // Half a step above the next code: a tie, up to even.
            (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
            (1e-30, 0),
            (-1e-30, 0x8000),
            // Half the smallest subnormal: a tie, to zero.
            (2f32.powi(-25), 0),
            (1.5 * 2f32.powi(-25), 0x0001),
            (1e10, 0x7c00),
            (-1e10, 0xfc00),
            (65_519.0, 0x7bff),
            (65_520.0, 0x7c00),
        ] {
            assert_eq!(FP16::from_f32(x).0, b, "{x}");
        }
    }

    /// Where the CPU has the path, it passes its first-use check
    /// and serves; the doctor's accessors say so.
    #[test]
    fn the_cpu_path_passes_its_check() {
        assert!(
            FP16::cpu_agrees_with_scalar() || cpu::path().is_none()
        );
        assert_eq!(FP16::cpu_serves(), cpu::path().is_some());
        assert_eq!(FP16::cpu_path(), cpu::path());
        assert_eq!(FP16::cpu_rejected(), None);
        assert_eq!(FP16::cpu_checked(), Some(None));
    }

    /// On CI the CPU path must run, so the tests compare it, not
    /// the scalar code with itself: NEON on little-endian aarch64;
    /// F16C on x86_64, which every CI runner has.
    #[test]
    fn the_cpu_path_runs_on_ci() {
        let neon = cfg!(all(
            target_arch = "aarch64",
            target_endian = "little"
        ));

        if neon || std::env::var_os("CI").is_some() {
            assert!(
                cpu::path().is_some(),
                "no CPU path for FP16 here: the equivalence tests \
                 would compare the scalar code with itself"
            );
        }
    }

    /// The scalar rounding is the CPU's (`fcvtn`, F16C), the
    /// independent oracle: across every exponent, ties and NaN.
    #[test]
    fn scalar_rounding_matches_the_cpus() {
        let mut state = 0x5EEDu64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut xs: Vec<f32> =
            (0..1 << 20).map(|_| f32::from_bits(next())).collect();
        // Exact ties at every exponent a code spans.
        for e in 90..=145u32 {
            for frac in [0x1000, 0x3000, 0x7f_f000, 0x0, 0x1fff] {
                xs.push(f32::from_bits((e << 23) | frac));
            }
        }
        xs.truncate(xs.len() / 8 * 8);
        let mut cpu = vec![0u16; xs.len()];
        let steps =
            cpu::to_fp16s(xs.as_chunks().0, cpu.as_chunks_mut().0);
        if steps == 0 {
            return;
        }
        assert_eq!(8 * steps, xs.len());

        for (&x, &b) in xs.iter().zip(&cpu) {
            let scalar = FP16::from_f32(x);
            if x.is_nan() {
                assert!(scalar.to_f32().is_nan(), "{x}");
            } else {
                assert_eq!(
                    scalar.0,
                    b,
                    "{x:e} ({:#010x})",
                    x.to_bits()
                );
            }
        }
    }

    /// Against the definition, in `f64`: `(-1)^s x 2^(e - 15) x (1 +
    /// f / 1024)`, or `2^-14 x f / 1024` for `e = 0`.
    #[test]
    fn every_code_reads_as_the_value_it_encodes() {
        for b in 0..=u16::MAX {
            let s = if b & 0x8000 == 0 {
                1.0
            } else {
                -1.0
            };
            let e = i32::from((b >> 10) & 0x1f);
            let f = f64::from(b & 0x3ff) / 1024.0;
            let got = FP16(b).to_f32();
            match e {
                31 if f == 0.0 => {
                    assert_eq!(f64::from(got), s * f64::INFINITY)
                }
                31 => assert!(got.is_nan(), "{b:#06x}"),
                _ => {
                    let want = if e == 0 {
                        s * 2f64.powi(-14) * f
                    } else {
                        s * 2f64.powi(e - 15) * (1.0 + f)
                    };
                    assert_eq!(f64::from(got), want, "{b:#06x}");
                    assert_eq!(
                        got.is_sign_negative(),
                        b & 0x8000 != 0,
                        "{b:#06x}"
                    );
                }
            }
        }
    }
}
