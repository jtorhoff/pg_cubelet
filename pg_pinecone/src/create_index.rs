//! `pinecone.create_index`: a native index on a vector column in one call, with the operator class
//! of the metric and the optional filter column.

use pgrx::{PgRelation, PgSqlErrorCode, prelude::*, spi::Spi};

use crate::{
    catalog,
    errors::{SqlError, invalid},
    local::metapage,
};

fn opclass_for_metric(metric: &str) -> &'static str {
    match metric {
        "cosine" => "vector_cosine_ops",
        "l2" => "vector_l2_ops",
        "ip" => "vector_ip_ops",
        other => invalid(format!(
            "pinecone.create_index: metric '{other}' is not supported"
        ))
        .hint("pass metric => 'cosine', 'l2', or 'ip'")
        .raise(),
    }
}

/// `filter_column`: an equality operator class has to exist for its type.
fn require_filter_column(relid: pg_sys::Oid, display: &str, column: &str) {
    let column_type = catalog::column_type(relid, column).unwrap_or_else(|| {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_UNDEFINED_COLUMN,
            format!("pinecone.create_index: filter column \"{column}\" not found on {display}"),
        )
        .raise()
    });
    if metapage::FilterKind::from_typname(&column_type).is_none() {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            format!(
                "pinecone.create_index: filter column \"{column}\" of {display} has type \
                 {column_type}"
            ),
        )
        .hint("a pg_pinecone filter column must be smallint, integer, bigint, text, or varchar")
        .raise();
    }
}

/// A safe, deterministic Postgres index-name default: `<table>_<col>_pinecone_idx`,
/// truncated to fit Postgres's 63-byte identifier limit (NAMEDATALEN - 1).
fn default_pg_index_name(table: &str, col: &str) -> String {
    let raw = format!("{table}_{col}_pinecone_idx");
    if raw.len() <= 63 {
        raw
    } else {
        raw.chars().take(63).collect()
    }
}

/// Implements `pinecone.create_index(tbl, col, metric, index_name, filter_column)`: `CREATE INDEX
/// ... USING pinecone (col <opclass>[, filter_column])`, as the caller. `filter_column` is the one
/// equality key a scan pushes down.
pub(crate) fn create_index(
    tbl: PgRelation,
    col: &str,
    metric: &str,
    index_name: Option<&str>,
    filter_column: Option<&str>,
) {
    let opclass = opclass_for_metric(metric);
    let relid = tbl.oid();
    let display = catalog::display_name(&tbl);

    let column_type = catalog::column_type(relid, col).unwrap_or_else(|| {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_UNDEFINED_COLUMN,
            format!("pinecone.create_index: column \"{col}\" not found on {display}"),
        )
        .raise()
    });
    if column_type != "vector" {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            format!(
                "pinecone.create_index: column \"{col}\" of {display} has type {column_type}, not vector"
            ),
        )
        .hint("pass a vector(n) column")
        .raise();
    }
    if let Some(column) = filter_column {
        require_filter_column(relid, &display, column);
    }
    let filter_key = filter_column
        .map(|c| format!(", {}", pgrx::spi::quote_identifier(c)))
        .unwrap_or_default();

    let schema = tbl.namespace().to_string();
    let table = tbl.name().to_string();
    let table_ident = pgrx::spi::quote_qualified_identifier(&schema, &table);
    let col_ident = pgrx::spi::quote_identifier(col);
    let name = index_name
        .map(str::to_string)
        .unwrap_or_else(|| default_pg_index_name(&table, col));
    let name_ident = pgrx::spi::quote_identifier(&name);

    // `tbl` must NOT still be open when the `CREATE INDEX` statement below
    // runs against the very same relation: Postgres's `CheckTableNotInUse`
    // refuses `CREATE INDEX`/most DDL on a relation this session itself still
    // has open (the `#[pg_extern]`-bound `PgRelation` argument holds it open
    // for as long as the value lives) — "cannot CREATE INDEX ... because it
    // is being used by active queries in this session". Every field this
    // function still needs from `tbl` is already extracted above; dropping it
    // here releases that hold before the DDL.
    drop(tbl);

    Spi::run(&format!(
        "CREATE INDEX {name_ident} ON {table_ident} USING pinecone ({col_ident} {opclass}{filter_key})"
    ))
    // internal
    .unwrap_or_else(|e| error!("pinecone.create_index: {e}"));
}
