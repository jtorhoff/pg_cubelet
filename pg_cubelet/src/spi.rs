//! The extension's own SQL: [`format_sql`] builds a statement that
//! takes a name, and the SQL a message shows; [`read_one`] asks for
//! one value without a write; [`col`]/[`opt`] read the rows of its
//! queries. A column such a query selects is there
//! and of its type, so a miss is a can't-happen internal error that
//! names the column.

#![forbid(unsafe_code)]

use std::fmt::Display;

use pgrx::{
    FromDatum, IntoDatum,
    datum::DatumWithOid,
    spi::{Spi, SpiHeapTupleData, SpiResult},
};

use crate::pg;

/// What Postgres's `format(template, args...)` returns, each arg
/// passed as a parameter: `%I` quotes a name, `%L` a value, and `%s`
/// takes only SQL that is itself a literal or this function's (the
/// query of an `EXPLAIN`, the statements a HINT joins). For SQL
/// where no `$n` can go: a name, a statement that takes no
/// parameters (DDL, `SET`, `REINDEX`), the SQL a message shows.
/// Values in a statement that does take them stay `$n`. A template
/// takes only `%I`, `%L`, `%s` and `%%`, each conversion the next
/// arg.
#[track_caller]
pub(crate) fn format_sql(
    template: &'static str,
    args: &[&dyn Display],
) -> String {
    let wanted = placeholders(template);
    if wanted != args.len() {
        // internal: a template and its call site disagree.
        panic!(
            "pg_cubelet: format({template}) takes {wanted} args, not \
             {}",
            args.len()
        );
    }
    let args = args.iter().map(|a| a.to_string()).collect();
    match pg::format_text(template, args) {
        Some(sql) => sql,
        // internal: format() of a literal and TEXT args.
        None => {
            panic!("pg_cubelet: format({template}) returned nothing")
        }
    }
}

/// How many args `template` takes: one per `%I`, `%L` or `%s`,
/// each the next. `%%` is a literal `%`; no other conversion (a
/// `%n$` position, a flag, a width) is let in.
#[track_caller]
fn placeholders(template: &str) -> usize {
    let mut chars = template.chars();
    let mut count = 0;
    while let Some(c) = chars.next() {
        if c != '%' {
            continue;
        }
        let refused = match chars.next() {
            Some('%') => continue,
            Some('I' | 'L' | 's') => {
                count += 1;
                continue;
            }
            Some(other) => format!("%{other}"),
            None => "a % at its end".to_string(),
        };
        // internal: a template uses a conversion this refuses.
        panic!(
            "pg_cubelet: format({template}) takes only %I, %L, %s \
             and %%, not {refused}"
        );
    }

    count
}

/// The first column of `sql`'s first row, `None` for a NULL (no
/// row is an error), by read-only SPI: pgrx's `Spi::get_one` takes
/// an XID, which a hot standby cannot, so what a standby may call
/// asks here. Runs writable once the (sub)transaction has an XID.
pub(crate) fn read_one<T: FromDatum + IntoDatum>(
    sql: &str,
    args: &[DatumWithOid<'_>],
) -> SpiResult<Option<T>> {
    Spi::connect(|client| {
        client.select(sql, Some(1), args)?.first().get_one()
    })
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

#[cfg(test)]
mod tests {
    use super::placeholders;

    #[test]
    fn placeholders_count_each_conversion() {
        assert_eq!(placeholders("SELECT 1"), 0);
        assert_eq!(placeholders("%I.%I WHERE x = %L; %s"), 4);
        assert_eq!(placeholders("LIKE '%%x' AND id %% 3 = %L"), 1);
    }

    #[test]
    #[should_panic(expected = "takes only %I, %L, %s and %%, not %1")]
    fn placeholders_refuse_a_position() {
        placeholders("%1$I");
    }

    #[test]
    #[should_panic(expected = "and %%, not %-")]
    fn placeholders_refuse_a_width() {
        placeholders("%-10L");
    }

    #[test]
    #[should_panic(expected = "and %%, not a % at its end")]
    fn placeholders_refuse_a_trailing_percent() {
        placeholders("100%");
    }

    #[test]
    #[should_panic(expected = "and %%, not %é")]
    fn placeholders_name_a_refused_char_whole() {
        placeholders("%é");
    }
}
