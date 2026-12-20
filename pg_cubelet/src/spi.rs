//! Reading the rows of the extension's own SPI queries. A column
//! such a query selects is there and of its type, so a miss is a
//! can't-happen internal error that names the column.

#![forbid(unsafe_code)]

use pgrx::{FromDatum, IntoDatum, spi::SpiHeapTupleData};

/// Column `name` of `row`; NULL is `None`.
pub(crate) fn opt<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> Option<T> {
    row.get_by_name(name).unwrap_or_else(|e| {
        // internal: the query selects `name` as a `T`.
        panic!("pg_cubelet: reading column {name}: {e}")
    })
}

/// Column `name` of `row`, which the query never leaves NULL.
pub(crate) fn col<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> T {
    opt(row, name).unwrap_or_else(|| {
        // internal: the query never leaves `name` NULL.
        panic!("pg_cubelet: column {name} is NULL")
    })
}
