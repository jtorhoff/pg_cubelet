//! pgvector's `vector` and `halfvec` datums: a varlena whose
//! payload is an `int16` dimension, an unused `int16`, then that many
//! `f32`s (`vector`) or IEEE 754-2008 binary16 halves (`halfvec`).
//! The payload's length tells them apart; a half is read as the
//! `f32` it equals ([`f16_to_f32`]), as pgvector's own `halfvec`
//! distances do.

use pgrx::prelude::*;

use crate::errors;

/// Payload bytes before the components.
const COMPONENTS_AT: usize = 4;

/// The components of a `vector` or `halfvec` datum, their count
/// checked against the varlena's length.
pub(crate) struct Components<'a> {
    bytes: &'a [u8],
    half: bool,
}

impl Components<'_> {
    pub(crate) fn dim(&self) -> usize {
        self.bytes.len()
            / if self.half {
                2
            } else {
                4
            }
    }

    /// Copies the components into `out`, which holds [`Self::dim`].
    pub(crate) fn copy_to(
        &self,
        out: &mut [f32],
    ) {
        assert_eq!(out.len(), self.dim()); // internal
        if self.half {
            let (halves, _) = self.bytes.as_chunks::<2>();
            for (x, &bytes) in out.iter_mut().zip(halves) {
                *x = f16_to_f32(u16::from_ne_bytes(bytes));
            }
        } else {
            let (words, _) = self.bytes.as_chunks::<4>();
            for (x, &bytes) in out.iter_mut().zip(words) {
                *x = f32::from_ne_bytes(bytes);
            }
        }
    }

    pub(crate) fn to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.dim()];
        self.copy_to(&mut out);
        out
    }
}

/// A `vector` value no pgvector wrote (another type's datum, or
/// corrupt data): what is wrong with it.
#[derive(Debug)]
pub(crate) struct Malformed(String);

impl Malformed {
    /// 22000 for `what` (the value's origin, e.g. "the vector at heap
    /// tuple (0,1)"); `hint` says where to fix it.
    pub(crate) fn raise(
        self,
        what: &str,
        hint: impl Into<String>,
    ) -> ! {
        errors::bad_data(format!(
            "pg_cubelet: {}",
            self.message(what)
        ))
        .hint(hint)
        .raise()
    }

    /// The message [`Self::raise`] raises, without its `pg_cubelet:`
    /// prefix, for a caller that reports it another way.
    pub(crate) fn message(
        &self,
        what: &str,
    ) -> String {
        format!("{what} is malformed: {}", self.0)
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

/// The components of a `vector` or `halfvec` payload. pgvector
/// writes `1..=16000` dimensions and exactly that many components; a
/// dimension the length does not hold would read past the
/// allocation.
fn components_of(
    payload: &[u8]
) -> Result<Components<'_>, Malformed> {
    let Some(header) = payload.get(..COMPONENTS_AT) else {
        return Err(Malformed(format!(
            "{} payload bytes",
            payload.len()
        )));
    };
    let dim = i16::from_ne_bytes([header[0], header[1]]);
    let bytes = &payload[COMPONENTS_AT..];
    let half = match usize::try_from(dim) {
        Ok(d) if d > 0 && bytes.len() == d * 4 => false,
        Ok(d) if d > 0 && bytes.len() == d * 2 => true,
        _ => {
            return Err(Malformed(format!(
                "dimension {dim} in {} payload bytes",
                payload.len()
            )));
        }
    };
    Ok(Components { bytes, half })
}

/// Runs `f` on the components of `d`, detoasted; a copy detoasting
/// made is freed after `f` returns. The caller raises a
/// [`Malformed`] with a hint naming where the value came from.
///
/// # Safety
/// `d` must be a non-NULL datum of a varlena type.
pub(crate) unsafe fn with_components<R>(
    d: pg_sys::Datum,
    f: impl FnOnce(Components<'_>) -> R,
) -> Result<R, Malformed> {
    let orig = d.cast_mut_ptr::<pg_sys::varlena>();
    // SAFETY: the caller's: `d` is a non-NULL varlena datum, so
    // detoasting it yields a complete, uncompressed varlena that
    // lives until it is freed below (or the memory context resets).
    unsafe {
        let v = pg_sys::pg_detoast_datum(orig);
        let payload = pgrx::varlena::varlena_to_byte_slice(v);
        let result = components_of(payload).map(f);
        if !std::ptr::eq(v, orig) {
            pg_sys::pfree(v.cast());
        }
        result
    }
}

/// The components of `d`.
///
/// # Safety
/// As [`with_components`].
pub(crate) unsafe fn parse(
    d: pg_sys::Datum
) -> Result<Vec<f32>, Malformed> {
    // SAFETY: the caller's.
    unsafe { with_components(d, |components| components.to_vec()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(
        dim: i16,
        components: &[f32],
    ) -> Vec<u8> {
        let mut bytes = dim.to_ne_bytes().to_vec();
        bytes.extend([0, 0]);
        for x in components {
            bytes.extend(x.to_ne_bytes());
        }
        bytes
    }

    #[test]
    fn a_well_formed_payload_yields_its_components() {
        let bytes = payload(3, &[1.0, -2.0, 0.5]);
        let components = components_of(&bytes).unwrap();
        assert_eq!(components.dim(), 3);
        assert_eq!(components.to_vec(), [1.0, -2.0, 0.5]);
    }

    #[test]
    fn a_dimension_the_length_does_not_hold_is_refused() {
        for bytes in [
            payload(4, &[1.0, 2.0, 3.0]),
            payload(5, &[1.0, 2.0, 3.0]),
            payload(0, &[]),
            payload(-1, &[]),
            vec![3, 0],
            vec![],
        ] {
            assert!(components_of(&bytes).is_err(), "{bytes:?}");
        }
        // Neither 4 nor 2 bytes a component.
        let mut odd = payload(4, &[]);
        odd.extend([0; 12]);
        assert!(components_of(&odd).is_err());
    }

    #[test]
    fn a_halfvec_payload_yields_its_halves_as_f32() {
        // 1.0, -2.0, 65504 (the largest half), 2^-24 (the smallest).
        let mut bytes = 4i16.to_ne_bytes().to_vec();
        bytes.extend([0, 0]);
        for h in [0x3c00u16, 0xc000, 0x7bff, 0x0001] {
            bytes.extend(h.to_ne_bytes());
        }
        let components = components_of(&bytes).unwrap();
        assert_eq!(components.dim(), 4);
        assert_eq!(
            components.to_vec(),
            [1.0, -2.0, 65504.0, 2f32.powi(-24)]
        );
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
