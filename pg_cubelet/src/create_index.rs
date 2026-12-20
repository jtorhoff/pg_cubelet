//! `cubelet.create_index`: a native index on a vector column in one
//! call, with the operator class of the metric and the optional
//! filter column.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, PgSqlErrorCode, prelude::*, spi::Spi};

use crate::{
    am::build_checks::{self, bad_filter_type},
    catalog,
    errors::{SqlError, invalid, undefined_column},
    engine::filter::FilterKind,
};

/// The opclass for `metric` on a column of pgvector type `ty`.
fn opclass_for_metric(
    metric: &str,
    ty: &str,
) -> &'static str {
    if !crate::opclass::is_metric(metric) {
        invalid(format!(
            "cubelet.create_index: metric '{metric}' is not supported"
        ))
        .hint("pass metric => 'cosine', 'l2', or 'ip'")
        .raise();
    }

    crate::opclass::vector_opclass(ty, metric)
}

/// `filter_column`: an equality operator class has to exist for its
/// type. `table_ident` is the quoted name psql's `\d` takes.
fn require_filter_column(
    relid: pg_sys::Oid,
    display: &str,
    table_ident: &str,
    column: &str,
) {
    let column_type = catalog::column_type(relid, column)
        .unwrap_or_else(|| {
            missing_column(
                "filter column",
                column,
                display,
                table_ident,
            )
        });

    if FilterKind::from_typname(&column_type).is_none() {
        bad_filter_type(
            "cubelet.create_index",
            column,
            display,
            &column_type,
        )
        .raise();
    }
}

/// 42703 for `column` (`what`: a column or a filter column), which
/// is not on `display`; psql's `\d` lists `table_ident`'s columns.
fn missing_column(
    what: &str,
    column: &str,
    display: &str,
    table_ident: &str,
) -> ! {
    undefined_column(format!(
        "cubelet.create_index: {what} \"{column}\" not found on \
         {display}"
    ))
    .hint(crate::spi::format_sql(
        "\\d %s lists its columns",
        &[&table_ident],
    ))
    .raise()
}

/// A safe, deterministic Postgres index-name default:
/// `<table>_<col>_cubelet_idx`, truncated to fit Postgres's 63-byte
/// identifier limit (NAMEDATALEN - 1).
fn default_pg_index_name(
    table: &str,
    col: &str,
) -> String {
    let mut raw = format!("{table}_{col}_cubelet_idx");
    // Bytes, not chars: a multibyte name would still overflow. Cut on
    // a char boundary.
    let mut end = raw.len().min(63);
    while !raw.is_char_boundary(end) {
        end -= 1;
    }
    raw.truncate(end);

    raw
}

/// Implements `cubelet.create_index(tbl, col, metric, index_name,
/// filter_column)`: `CREATE INDEX ... USING cubelet (col <opclass>[,
/// filter_column])`, as the caller. `filter_column` is the one
/// equality key a scan pushes down.
pub(crate) fn create_index(
    tbl: PgRelation,
    col: &str,
    metric: &str,
    index_name: Option<&str>,
    filter_column: Option<&str>,
) {
    // Before the column's checks: the metric's error comes first.
    opclass_for_metric(metric, "vector");
    let relid = tbl.oid();
    let display = catalog::display_name(&tbl);
    let schema = tbl.namespace().to_string();
    let table = tbl.name().to_string();
    let table_ident =
        crate::spi::format_sql("%I.%I", &[&schema, &table]);

    let column_type = catalog::column_type(relid, col)
        .unwrap_or_else(|| {
            missing_column("column", col, &display, &table_ident)
        });
    if build_checks::component_bytes(&column_type).is_none() {
        build_checks::not_a_vector(
            "cubelet.create_index",
            col,
            &display,
            &column_type,
        )
        .hint("pass a vector(n) or halfvec(n) column")
        .raise();
    }
    let opclass = opclass_for_metric(metric, &column_type);
    if !crate::opclass::opclass_exists(opclass) {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_UNDEFINED_OBJECT,
            format!(
                "cubelet.create_index: operator class {opclass} \
                 for cubelet does not exist"
            ),
        )
        .hint(
            "run SELECT cubelet._install_opclasses() as a \
             superuser; SELECT * FROM cubelet.doctor() lists what \
             is missing",
        )
        .raise();
    }
    if let Some(column) = filter_column {
        require_filter_column(relid, &display, &table_ident, column);
    }
    let name = index_name
        .map(str::to_string)
        .unwrap_or_else(|| default_pg_index_name(&table, col));
    let sql = match filter_column {
        Some(filter) => crate::spi::format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (%I %I, %I)",
            &[&name, &schema, &table, &col, &opclass, &filter],
        ),
        None => crate::spi::format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (%I %I)",
            &[&name, &schema, &table, &col, &opclass],
        ),
    };

    // `CheckTableNotInUse` refuses DDL on a relation this session
    // holds open, and the `PgRelation` argument holds it: release it
    // first.
    drop(tbl);

    Spi::run(&sql)
        // internal
        .unwrap_or_else(|e| error!("cubelet.create_index: {e}"));
}

#[cfg(test)]
mod tests {
    use super::default_pg_index_name;

    #[test]
    fn default_name_fits_63_bytes_on_a_char_boundary() {
        assert_eq!(
            default_pg_index_name("t", "v"),
            "t_v_cubelet_idx"
        );
        // Byte 63 falls inside the last two-byte char: the cut moves
        // back to 62.
        let name = default_pg_index_name(
            &format!("aa{}", "я".repeat(31)),
            "v",
        );
        assert_eq!(name.len(), 62, "{name}");
    }
}
