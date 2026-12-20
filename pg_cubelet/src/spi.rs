//! The extension's own SQL: [`format_sql`] builds a statement that
//! takes a name, and the SQL a message shows; [`col`]/[`opt`] read
//! the rows of its queries. A column such a query selects is there
//! and of its type, so a miss is a can't-happen internal error that
//! names the column.

#![forbid(unsafe_code)]

use std::fmt::Display;

use pgrx::{FromDatum, IntoDatum, spi::SpiHeapTupleData};

use crate::pg;

/// What Postgres's `format(template, args...)` returns, each arg
/// passed as a parameter: `%I` quotes a name, `%L` a value, and `%s`
/// takes only SQL that is itself a literal or this function's (the
/// query of an `EXPLAIN`, the statements a HINT joins). For SQL
/// where no `$n` can go: a name, a statement that takes no
/// parameters (DDL, `SET`, `REINDEX`), the SQL a message shows.
/// Values in a statement that does take them stay `$n`.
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

/// How many args `template` takes, counted as Postgres's
/// `format()` takes them: a `%n$` names arg n, any other conversion
/// the one after the last taken, and a `*` width takes one too.
fn placeholders(template: &str) -> usize {
    let bytes = template.as_bytes();
    // A `%n$` position at `at`: n and where it ends.
    let position = |at: usize| {
        let digits = bytes[at..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        (digits > 0 && bytes.get(at + digits) == Some(&b'$')).then(
            || {
                let n: usize =
                    template[at..at + digits].parse().unwrap_or(0);

                (n, at + digits + 1)
            },
        )
    };
    let (mut last, mut highest, mut at) = (0, 0, 0);
    while at < bytes.len() {
        if bytes[at] != b'%' {
            at += 1;
            continue;
        }
        at += 1;
        if bytes.get(at) == Some(&b'%') {
            at += 1;
            continue;
        }
        let value = position(at).map(|(n, after)| {
            at = after;
            n
        });
        while bytes.get(at) == Some(&b'-') {
            at += 1;
        }
        if bytes.get(at) == Some(&b'*') {
            at += 1;
            let width = match position(at) {
                Some((n, after)) => {
                    at = after;
                    n
                }
                None => last + 1,
            };
            highest = highest.max(width);
            last = width;
        }
        while bytes.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        let arg = value.unwrap_or(last + 1);
        highest = highest.max(arg);
        last = arg;
        at += 1;
    }

    highest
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
    fn placeholders_count_each_or_the_highest_position() {
        assert_eq!(placeholders("SELECT 1"), 0);
        assert_eq!(placeholders("%I.%I WHERE x = %L; %s"), 4);
        assert_eq!(placeholders("LIKE '%%x' AND id %% 3 = %L"), 1);
        assert_eq!(placeholders("%1$I %2$L %1$I %3$s"), 3);
        assert_eq!(placeholders("%1$I.%I"), 2);
        assert_eq!(placeholders("%2$I, %I"), 3);
        assert_eq!(placeholders("%*s %-10L"), 3);
        assert_eq!(placeholders("%*2$s"), 3);
    }
}
