//! The filter column's on-disk kind and its datums' conversion to
//! the stored `i64` filter value.

use pgrx::prelude::*;

use super::buffer::Index;

/// One byte on disk (the metapage's `filter_kind` field): what a
/// filtered index's second key column stores per record. The int
/// kinds all store the raw value sign-extended to `i64` (so
/// cross-width equality is one integer compare), but the WIDTH is
/// still recorded — the small-N/flat scan path reads the filter
/// column back out of live heap tuples and must know how to
/// decode that datum. `Text` stores [`fnv1a64`] of the column's
/// bytes; hash equality is a candidate test, not a proof, so
/// text-filtered scans set `xs_recheck` (`scan` module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilterKind {
    None = 0,
    Int2 = 1,
    Int4 = 2,
    Int8 = 3,
    Text = 4,
}

impl FilterKind {
    pub(crate) fn from_u8(
        index: Index,
        v: u8,
    ) -> Self {
        match v {
            0 => FilterKind::None,
            1 => FilterKind::Int2,
            2 => FilterKind::Int4,
            3 => FilterKind::Int8,
            4 => FilterKind::Text,
            other => crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt metapage — unknown filter kind \
                 {other}"
            ),
        }
    }

    pub(crate) fn as_u8(self) -> u8 {
        self as u8
    }

    /// The kind of a column of type `oid`, or of the type a domain
    /// is over: its operator class is that type's. `None` for a type
    /// that cannot be filtered by. By OID: a type's name may be that
    /// of another in another schema.
    pub(crate) fn of_column(oid: pg_sys::Oid) -> Option<Self> {
        Self::from_type(crate::pg::base_type(oid))
    }

    /// The kind of a constant or an operator class's input of type
    /// `oid`, `None` for any other. For a column, which may be a
    /// domain: [`of_column`](Self::of_column).
    pub(crate) fn from_type(oid: pg_sys::Oid) -> Option<Self> {
        match oid {
            pg_sys::INT2OID => Some(FilterKind::Int2),
            pg_sys::INT4OID => Some(FilterKind::Int4),
            pg_sys::INT8OID => Some(FilterKind::Int8),
            pg_sys::TEXTOID | pg_sys::VARCHAROID => {
                Some(FilterKind::Text)
            }
            _ => None,
        }
    }

    /// Converts one non-NULL datum OF THIS KIND'S OWN TYPE to the
    /// stored `i64` filter value — used at build time (`build/`'s
    /// collect callback) and by the flat scan path's live-heap filter
    /// check; the scankey side (whose right-hand type can differ
    /// cross-type — e.g. `int8col = 5::int4`) goes through
    /// [`kind_for_subtype`] instead.
    ///
    /// # Safety
    /// `d` must be a valid, non-NULL datum of the Postgres type this
    /// kind was derived from (`am::ambuild`'s filter-column
    /// validation).
    pub(crate) unsafe fn datum_to_value(
        self,
        d: pg_sys::Datum,
    ) -> i64 {
        // SAFETY: the caller's: `d` is a non-NULL datum of this
        // kind's type.
        unsafe {
            match self {
                FilterKind::None => {
                    // internal
                    error!(
                        "pg_cubelet: filter value requested with no \
                         filter column — unreachable"
                    )
                }
                FilterKind::Int2 => i16::from_datum(d, false).expect(
                    "pg_cubelet: non-null int2 filter datum failed \
                     to convert",
                ) as i64,
                FilterKind::Int4 => i32::from_datum(d, false).expect(
                    "pg_cubelet: non-null int4 filter datum failed \
                     to convert",
                ) as i64,
                FilterKind::Int8 => i64::from_datum(d, false).expect(
                    "pg_cubelet: non-null int8 filter datum failed \
                     to convert",
                ),
                FilterKind::Text => hash_text_datum(d),
            }
        }
    }
}

/// [`fnv1a64`] over a text/varchar datum's (detoasted) bytes.
/// Postgres `text` cannot contain a NUL byte, so `text_to_cstring`'s
/// C-string round trip is lossless; the palloc'd copy is freed
/// immediately rather than left for context reset (a large build
/// hashes one of these per row).
unsafe fn hash_text_datum(d: pg_sys::Datum) -> i64 {
    // SAFETY: the caller's: `d` is a non-NULL text or varchar datum;
    // the C string is freed after its last use.
    unsafe {
        let detoasted = pg_sys::pg_detoast_datum(
            d.cast_mut_ptr::<pg_sys::varlena>(),
        );
        let cstr =
            pg_sys::text_to_cstring(detoasted as *const pg_sys::text);
        let hash = fnv1a64(std::ffi::CStr::from_ptr(cstr).to_bytes());
        pg_sys::pfree(cstr.cast::<std::ffi::c_void>());
        // If detoasting made a fresh copy, free that too (matches how
        // core code pairs PG_DETOAST_DATUM with PG_FREE_IF_COPY).
        if detoasted != d.cast_mut_ptr::<pg_sys::varlena>() {
            pg_sys::pfree(detoasted.cast::<std::ffi::c_void>());
        }
        hash
    }
}

/// Maps a scankey's right-hand type to the conversion its datum
/// needs. The operator family's cross-type members mean an int8
/// column's scankey can legitimately carry an int2/int4 right-hand
/// side (e.g. `int8col = 5` parses as `=(int8, int4)`); every int
/// width sign-extends into the same stored `i64` domain, so equality
/// survives the width mix.
pub(crate) fn kind_for_subtype(
    subtype: pg_sys::Oid,
    column_kind: FilterKind,
) -> FilterKind {
    if subtype == pg_sys::Oid::INVALID {
        return column_kind;
    }

    match subtype {
        pg_sys::INT2OID => FilterKind::Int2,
        pg_sys::INT4OID => FilterKind::Int4,
        pg_sys::INT8OID => FilterKind::Int8,
        pg_sys::TEXTOID | pg_sys::VARCHAROID => FilterKind::Text,
        // internal
        other => error!(
            "pg_cubelet: unsupported scankey right-hand type (oid \
             {}) for a pg_cubelet filter column",
            other.to_u32()
        ),
    }
}

/// FNV-1a 64: how text filter values are stored and compared.
/// **On-disk format**: a query's hash must match what `ambuild`
/// wrote, so never change it. Collisions only widen candidates; the
/// executor rechecks text matches (`xs_recheck`).
pub(crate) fn fnv1a64(bytes: &[u8]) -> i64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }

    hash as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a64_matches_published_test_vectors() {
        assert_eq!(fnv1a64(b"") as u64, 0xcbf29ce484222325);
        assert_eq!(fnv1a64(b"a") as u64, 0xaf63dc4c8601ec8c);
        assert_eq!(fnv1a64(b"foobar") as u64, 0x85944171f73967e8);
    }
}
