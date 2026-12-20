//! The extension's own SQL: [`format_sql`] builds a statement that
//! takes a name, and [`col`]/[`opt`] read the rows of its queries.
//! A column such a query selects is there and of its type, so a miss
//! is a can't-happen internal error that names the column.

#![forbid(unsafe_code)]

use std::fmt::Display;

use pgrx::{
    FromDatum, IntoDatum,
    spi::{Spi, SpiHeapTupleData},
};

/// What Postgres's `format(template, args...)` returns, each arg
/// passed as a parameter: `%I` quotes a name, `%L` a value, and `%s`
/// takes only SQL that is itself a literal or this function's (the
/// query of an `EXPLAIN`). For SQL where no `$n` can go: a name, or
/// a statement that takes no parameters (DDL, `SET`, `REINDEX`).
/// Values in a statement that does take them stay `$n`.
#[track_caller]
pub(crate) fn format_sql(
    template: &'static str,
    args: &[&dyn Display],
) -> String {
    let args: Vec<String> =
        args.iter().map(|a| a.to_string()).collect();
    match Spi::get_one_with_args::<String>(
        "SELECT pg_catalog.format($1, VARIADIC $2::TEXT[])",
        &[template.into(), args.into()],
    ) {
        Ok(Some(sql)) => sql,
        // internal: a literal template and TEXT args.
        other => panic!("pg_cubelet: format({template}): {other:?}"),
    }
}

/// Column `name` of `row`; NULL is `None`. A panic names the
/// caller's line, so the query too.
#[track_caller]
pub(crate) fn opt<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> Option<T> {
    match row.get_by_name(name) {
        Ok(value) => value,
        // internal: the query selects `name` as a `T`.
        Err(e) => panic!("pg_cubelet: reading column {name}: {e}"),
    }
}

/// Column `name` of `row`, which the query never leaves NULL.
#[track_caller]
pub(crate) fn col<T: FromDatum + IntoDatum>(
    row: &SpiHeapTupleData,
    name: &str,
) -> T {
    match opt(row, name) {
        Some(value) => value,
        // internal: the query never leaves `name` NULL.
        None => panic!("pg_cubelet: column {name} is NULL"),
    }
}
