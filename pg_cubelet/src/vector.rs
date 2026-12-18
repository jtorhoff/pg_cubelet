//! pgvector's `vector` and `halfvec` datums: a varlena whose
//! payload is an `int16` dimension, an unused `int16`, then that many
//! `f32`s (`vector`) or IEEE 754-2008 binary16 halves (`halfvec`).
//! The caller says which its column is ([`indexes_halfvec`]), and
//! the payload's length must agree; a half is read as the
//! `f32` it equals ([`halves::f16_to_f32`]), as pgvector's own
//! `halfvec` distances do.

use pgrx::prelude::*;

use crate::errors;

mod e3m4;
mod halves;

pub(crate) use e3m4::{
    E3M4, E3M4_CPU_BUILT, E3M4_CPU_NEEDS, e3m4_cpu_checked,
    e3m4_cpu_path, e3m4_cpu_rejected, e3m4_scale, e3m4s_to_f32,
    f32_to_e3m4s,
};
pub(crate) use halves::{
    FP16, HALVES_CPU_BUILT, HALVES_CPU_NEEDS, f32_to_halves,
    halves_cpu_checked, halves_cpu_path, halves_cpu_rejected,
    fp16s_to_f32,
};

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
            halves::halves_to_f32(self.bytes, out);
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

    /// A `halfvec`'s halves where they lie, two bytes each, for a
    /// kernel that converts them itself (`engine::distance`'s
    /// `*_halves`). `None` for a `vector`, and where the CPU's
    /// conversion does not serve ([`halves_cpu_path`]): such a
    /// kernel converts with the CPU too.
    pub(crate) fn halves(&self) -> Option<&[u8]> {
        (self.half && halves_cpu_path().is_some())
            .then_some(self.bytes)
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

/// Whether index `index`'s vector column (its first) is a `halfvec`:
/// what [`parse`] and [`with_components`] take.
pub(crate) fn indexes_halfvec(index: pg_sys::Oid) -> bool {
    crate::pg::type_name(crate::pg::column_type(index, 1)).as_deref()
        == Some("halfvec")
}

/// The components of a `vector` payload, or a `halfvec` one for
/// `half`. pgvector writes `1..=16000` dimensions and exactly that
/// many components; a dimension the length does not hold would read
/// past the allocation, and the other type's length is corrupt.
fn components_of(
    payload: &[u8],
    half: bool,
) -> Result<Components<'_>, Malformed> {
    let Some(header) = payload.get(..COMPONENTS_AT) else {
        return Err(Malformed(format!(
            "{} payload bytes",
            payload.len()
        )));
    };
    let dim = i16::from_ne_bytes([header[0], header[1]]);
    let bytes = &payload[COMPONENTS_AT..];
    let width = if half {
        2
    } else {
        4
    };

    match usize::try_from(dim) {
        Ok(d) if d > 0 && bytes.len() == d * width => {
            Ok(Components { bytes, half })
        }
        _ => Err(Malformed(format!(
            "dimension {dim} in {} payload bytes",
            payload.len()
        ))),
    }
}

/// Runs `f` on the components of `d`, a `halfvec` for `half`
/// ([`indexes_halfvec`]), else a `vector`, detoasted; a copy
/// detoasting made is freed after `f` returns. The caller raises a
/// [`Malformed`] with a hint naming where the value came from.
///
/// # Safety
/// `d` must be a non-NULL datum of a varlena type.
pub(crate) unsafe fn with_components<R>(
    d: pg_sys::Datum,
    half: bool,
    f: impl FnOnce(Components<'_>) -> R,
) -> Result<R, Malformed> {
    let orig = d.cast_mut_ptr::<pg_sys::varlena>();

    // SAFETY: the caller's: `d` is a non-NULL varlena datum, so
    // detoasting it yields a complete, uncompressed varlena that
    // lives until it is freed below (or the memory context resets).
    unsafe {
        let v = pg_sys::pg_detoast_datum(orig);
        let payload = pgrx::varlena::varlena_to_byte_slice(v);
        let result = components_of(payload, half).map(f);
        if !std::ptr::eq(v, orig) {
            pg_sys::pfree(v.cast());
        }
        result
    }
}

/// The components of `d`, a `halfvec` for `half`.
///
/// # Safety
/// As [`with_components`].
pub(crate) unsafe fn parse(
    d: pg_sys::Datum,
    half: bool,
) -> Result<Vec<f32>, Malformed> {
    // SAFETY: the caller's.
    unsafe {
        with_components(d, half, |components| components.to_vec())
    }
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
        let components = components_of(&bytes, false).unwrap();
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
            for half in [false, true] {
                assert!(
                    components_of(&bytes, half).is_err(),
                    "{bytes:?}"
                );
            }
        }
        // 12 bytes: three `f32`s or six halves, not the other.
        let three = payload(3, &[1.0, 2.0, 3.0]);
        let mut six = payload(6, &[]);
        six.extend([0; 12]);
        assert!(components_of(&three, true).is_err());
        assert!(components_of(&six, false).is_err());
        assert_eq!(components_of(&six, true).unwrap().dim(), 6);
    }

    #[test]
    fn a_halfvec_payload_yields_its_halves_as_f32() {
        // 1.0, -2.0, 65504 (the largest half), 2^-24 (the smallest).
        let mut bytes = 4i16.to_ne_bytes().to_vec();
        bytes.extend([0, 0]);
        for h in [0x3c00u16, 0xc000, 0x7bff, 0x0001] {
            bytes.extend(h.to_ne_bytes());
        }
        let components = components_of(&bytes, true).unwrap();
        assert_eq!(components.dim(), 4);
        assert_eq!(
            components.to_vec(),
            [1.0, -2.0, 65504.0, 2f32.powi(-24)]
        );
    }

    /// Only a `halfvec` hands out its halves, and only where the
    /// CPU converts them: on every CI runner.
    #[test]
    fn only_a_halfvec_hands_out_its_halves() {
        let mut bytes = 2i16.to_ne_bytes().to_vec();
        bytes.extend([0, 0]);
        for h in [0x3c00u16, 0xc000] {
            bytes.extend(h.to_ne_bytes());
        }
        let half = components_of(&bytes, true).unwrap();
        if std::env::var_os("CI").is_some() {
            assert!(halves_cpu_path().is_some());
        }
        assert_eq!(
            half.halves(),
            halves_cpu_path().map(|_| &bytes[COMPONENTS_AT..])
        );
        let vector = payload(1, &[1.0]);
        let vector = components_of(&vector, false).unwrap();
        assert_eq!(vector.halves(), None);
    }
}
