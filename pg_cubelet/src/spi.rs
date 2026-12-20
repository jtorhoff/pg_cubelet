//! The extension's own SQL: [`format_sql`] builds a statement that
//! takes a name, and the SQL a message shows; [`col`]/[`opt`] read
//! the rows of its queries. A column such a query selects is there
//! and of its type, so a miss is a can't-happen internal error that
//! names the column.

use std::{ffi::CStr, fmt::Display};

use pgrx::{FromDatum, IntoDatum, pg_sys, spi::SpiHeapTupleData};

/// What Postgres's `format(template, args...)` returns, each arg
/// passed as a parameter: `%I` quotes a name, `%L` a value, and `%s`
/// takes only SQL that is itself a literal or this function's (the
/// query of an `EXPLAIN`, the statements a HINT joins). For SQL
/// where no `$n` can go: a name, a statement that takes no
/// parameters (DDL, `SET`, `REINDEX`), the SQL a message shows.
/// Values in a statement that does take them stay `$n`.
///
/// Read-only SPI, not pgrx's `Spi::get_one_with_args`: that takes
/// an XID, which a scan's HINT on a hot standby cannot, and runs
/// writable once the transaction has one.
#[track_caller]
pub(crate) fn format_sql(
    template: &'static str,
    args: &[&dyn Display],
) -> String {
    let args: Vec<String> =
        args.iter().map(|a| a.to_string()).collect();
    let (Some(template_datum), Some(args_datum)) =
        (template.into_datum(), args.into_datum())
    else {
        // internal: TEXT and TEXT[] are never NULL datums.
        panic!("pg_cubelet: format({template}): no datum");
    };
    let mut types = [pg_sys::TEXTOID, pg_sys::TEXTARRAYOID];
    let values = [template_datum, args_datum];
    // SAFETY: SPI in a transaction (checked), connected and
    // finished here; the snapshot pushed is popped before the
    // finish. The result is copied out of SPI's memory before
    // `SPI_finish` frees it. An ERROR in between unwinds, and the
    // (sub)transaction's abort ends the connection and snapshot.
    let sql = unsafe {
        if !pg_sys::IsTransactionState() {
            // internal: messages and statements are made in one.
            panic!(
                "pg_cubelet: format({template}) outside a transaction"
            );
        }
        pg_sys::SPI_connect();
        let pushed = !pg_sys::ActiveSnapshotSet();
        if pushed {
            pg_sys::PushActiveSnapshot(
                pg_sys::GetTransactionSnapshot(),
            );
        }
        let rc = pg_sys::SPI_execute_with_args(
            c"SELECT pg_catalog.format($1, VARIADIC $2)".as_ptr(),
            2,
            types.as_mut_ptr(),
            values.as_ptr(),
            std::ptr::null(),
            true,
            1,
        );
        let table = pg_sys::SPI_tuptable;
        let text = (rc == pg_sys::SPI_OK_SELECT as i32
            && pg_sys::SPI_processed == 1
            && !table.is_null())
        .then(|| {
            let value = pg_sys::SPI_getvalue(
                *(*table).vals,
                (*table).tupdesc,
                1,
            );
            (!value.is_null()).then(|| {
                CStr::from_ptr(value).to_string_lossy().into_owned()
            })
        })
        .flatten();
        if pushed {
            pg_sys::PopActiveSnapshot();
        }
        pg_sys::SPI_finish();

        text
    };

    match sql {
        Some(sql) => sql,
        // internal: format() of a literal and TEXT args.
        None => {
            panic!("pg_cubelet: format({template}) returned nothing")
        }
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
