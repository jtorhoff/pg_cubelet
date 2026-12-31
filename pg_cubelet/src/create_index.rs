//! `cubelet.create_index`: a native index on a vector column in one
//! call, with the operator class of the metric and the optional
//! filter column.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, PgSqlErrorCode, prelude::*, spi::Spi};

use crate::{
    am::build_checks::{self, bad_filter_type},
    catalog,
    errors::{SqlError, invalid, undefined_column},
    engine::{
        filter::{FilterKind, fnv1a64},
        metric::Metric,
    },
    opclass::{self, VectorType},
    pg,
    spi::format_sql,
};

/// The metric `cubelet.create_index` was passed as `name`.
fn metric_named(name: &str) -> Metric {
    opclass::metric_named(name).unwrap_or_else(|| {
        invalid(format_sql(
            "cubelet.create_index: metric %L is not supported",
            &[&name],
        ))
        .hint("pass metric => 'cosine', 'l2', or 'ip'")
        .raise()
    })
}

/// `filter_column`: an equality operator class has to exist for its
/// type. `table_ident` is the quoted name psql's `\d` takes.
fn require_filter_column(
    relid: pg_sys::Oid,
    display: &str,
    table_ident: &str,
    column: &str,
) {
    let Some(attribute) = pg::attribute_by_name(relid, column) else {
        missing_column("filter column", column, display, table_ident)
    };

    if FilterKind::of_column(attribute.type_oid).is_none() {
        bad_filter_type(
            "cubelet.create_index",
            column,
            display,
            &pg::type_name(attribute.type_oid).unwrap_or_default(),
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
        "cubelet.create_index: {what} {} not found on {display}",
        format_sql("%I", &[&column])
    ))
    .hint(format_sql("\\d %s lists its columns", &[&table_ident]))
    .raise()
}

/// A deterministic index-name default: `<table>_<col>_cubelet_idx`.
/// Past Postgres's 63 bytes (NAMEDATALEN - 1) the longer of table
/// and column is cut and a hash of both follows them: names that
/// differ only in what was cut stay apart, and none is the table's.
fn default_pg_index_name(
    table: &str,
    col: &str,
) -> String {
    const MAX: usize = 63;
    let whole = format!("{table}_{col}_cubelet_idx");
    // Bytes, not chars: a multibyte name would still overflow.
    if whole.len() <= MAX {
        return whole;
    }

    // No name holds a NUL.
    let hash = fnv1a64(format!("{table}\0{col}").as_bytes()) as u32;
    let suffix = format!("_{hash:08x}_cubelet_idx");
    // Less the `_` between the two.
    let room = MAX - suffix.len() - 1;
    let (mut table_len, mut col_len) = (table.len(), col.len());
    while table_len + col_len > room {
        if table_len > col_len {
            table_len -= 1;
        } else {
            col_len -= 1;
        }
    }
    let table = &table[..table.floor_char_boundary(table_len)];
    let col = &col[..col.floor_char_boundary(col_len)];

    format!("{table}_{col}{suffix}")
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
    let metric = metric_named(metric);
    let relid = tbl.oid();
    let display = catalog::display_name(&tbl);
    let schema = tbl.namespace().to_string();
    let table = tbl.name().to_string();
    let table_ident = format_sql("%I.%I", &[&schema, &table]);

    let Some(attribute) = pg::attribute_by_name(relid, col) else {
        missing_column("column", col, &display, &table_ident)
    };
    let Some(ty) = VectorType::of_column(attribute.type_oid) else {
        build_checks::not_a_vector(
            "cubelet.create_index",
            col,
            &display,
            &pg::type_name(attribute.type_oid).unwrap_or_default(),
        )
        .hint("pass a vector(n) or halfvec(n) column")
        .raise()
    };
    let opclass = opclass::vector_opclass(ty, metric);
    let ext_schema = catalog::extension_namespace();
    if !opclass::opclass_exists(&ext_schema, opclass) {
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
        Some(filter) => format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (%I %I.%I, %I)",
            &[
                &name,
                &schema,
                &table,
                &col,
                &ext_schema,
                &opclass,
                &filter,
            ],
        ),
        None => format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (%I %I.%I)",
            &[&name, &schema, &table, &col, &ext_schema, &opclass],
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
    fn a_default_name_that_fits_is_whole() {
        assert_eq!(
            default_pg_index_name("t", "v"),
            "t_v_cubelet_idx"
        );
        let table = "t".repeat(49);
        assert_eq!(
            default_pg_index_name(&table, "v"),
            format!("{table}_v_cubelet_idx")
        );
    }

    /// Pinned: a user may refer to the index by its default name.
    #[test]
    fn a_long_default_name_tells_its_table_and_column_apart() {
        let name = |table: &str| {
            default_pg_index_name(table, "description_embedding")
        };
        assert_eq!(
            name("customer_document_embeddings_2026_01"),
            concat!(
                "customer_document_emb_description_embeddin",
                "_8516cc01_cubelet_idx"
            )
        );
        assert_ne!(
            name("customer_document_embeddings_2026_01"),
            name("customer_document_embeddings_2026_02")
        );
    }

    /// 41 bytes are left for table and column; an odd cut falls
    /// inside a two-byte char and moves back.
    #[test]
    fn a_long_default_name_is_cut_on_a_char_boundary() {
        let long = "я".repeat(31);
        for (table, col, start) in [
            (long.as_str(), "vv", format!("{}_vv_", "я".repeat(19))),
            ("tt", long.as_str(), format!("tt_{}_", "я".repeat(19))),
        ] {
            let name = default_pg_index_name(table, col);
            assert!(name.starts_with(&start), "{name}");
            assert!(name.ends_with("_cubelet_idx"), "{name}");
            assert_eq!(name.len(), 62, "{name}");
        }
    }
}
