//! pgvector's `vector` datum: a varlena whose payload is an `int16`
//! dimension, an unused `int16`, then that many `f32`s.

use pgrx::prelude::*;

use crate::errors;

/// Payload bytes before the components.
const COMPONENTS_AT: usize = 4;

/// The components of a `vector` datum, their count checked against
/// the varlena's length.
pub(crate) struct Components<'a>(&'a [u8]);

impl Components<'_> {
    pub(crate) fn dim(&self) -> usize {
        self.0.len() / 4
    }

    /// Copies the components into `out`, which holds [`Self::dim`].
    pub(crate) fn copy_to(
        &self,
        out: &mut [f32],
    ) {
        assert_eq!(out.len(), self.dim()); // internal
        let (words, _) = self.0.as_chunks::<4>();
        for (x, &bytes) in out.iter_mut().zip(words) {
            *x = f32::from_ne_bytes(bytes);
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

/// The component bytes of a `vector` payload. pgvector writes
/// `1..=16000` dimensions and exactly that many `f32`s; a dimension
/// the length does not hold would read past the allocation.
fn components_of(payload: &[u8]) -> Result<&[u8], Malformed> {
    let Some(header) = payload.get(..COMPONENTS_AT) else {
        return Err(Malformed(format!(
            "{} payload bytes",
            payload.len()
        )));
    };
    let dim = i16::from_ne_bytes([header[0], header[1]]);
    let components = &payload[COMPONENTS_AT..];
    if dim < 1 || components.len() != dim as usize * 4 {
        return Err(Malformed(format!(
            "dimension {dim} in {} payload bytes",
            payload.len()
        )));
    }
    Ok(components)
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
        let result = components_of(payload)
            .map(|components| f(Components(components)));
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
        let components = Components(components_of(&bytes).unwrap());
        assert_eq!(components.dim(), 3);
        assert_eq!(components.to_vec(), [1.0, -2.0, 0.5]);
    }

    #[test]
    fn a_dimension_the_length_does_not_hold_is_refused() {
        for bytes in [
            payload(4, &[1.0, 2.0, 3.0]),
            payload(2, &[1.0, 2.0, 3.0]),
            payload(0, &[]),
            payload(-1, &[]),
            vec![3, 0],
            vec![],
        ] {
            assert!(components_of(&bytes).is_err(), "{bytes:?}");
        }
        // A halfvec's payload: 2-byte components.
        let mut half = payload(4, &[]);
        half.extend([0; 8]);
        assert!(components_of(&half).is_err());
    }
}
