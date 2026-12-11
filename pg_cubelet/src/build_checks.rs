//! The checks `ambuild` runs before it builds: the index's shape
//! (one vector column of declared dimension, at most one filter
//! column, no expression, predicate or `CONCURRENTLY`), its operator
//! class, and advice on the vector column's storage.

#![forbid(unsafe_code)]

use pgrx::prelude::*;

use crate::{
    catalog,
    engine::{build::FilterSpec, filter::FilterKind, metric::Metric},
    errors::{self, SqlError},
};

/// What `CREATE INDEX` asked for, as `ambuild`'s `IndexInfo` holds
/// it.
pub(crate) struct Shape<'a> {
    /// The key columns' heap attnums (0 for an expression).
    pub(crate) key_columns: &'a [i16],
    /// A `WHERE` clause.
    pub(crate) partial: bool,
    /// `CONCURRENTLY`.
    pub(crate) concurrent: bool,
}

/// What the build needs from a shape that passed.
pub(crate) struct Checked {
    /// The vector column's heap attnum.
    pub(crate) attnum: i16,
    pub(crate) dimension: u32,
    pub(crate) metric: Metric,
    pub(crate) filter: Option<FilterSpec>,
}

/// Raises the exact failure for a shape the engine cannot build, and
/// notices when `STORAGE PLAIN` would make scans cheaper.
pub(crate) fn check(
    heap_relid: pg_sys::Oid,
    index_relid: pg_sys::Oid,
    shape: &Shape<'_>,
) -> Checked {
    // Composite-key shape: one vector column, then AT MOST one
    // filter column (`amcanmulticol`). `ii_NumIndexAttrs` equals
    // `ii_NumIndexKeyAttrs` here (`amcaninclude = false` rejects
    // INCLUDE columns before ambuild ever runs).
    let n_key_atts = shape.key_columns.len();
    if !(1..=2).contains(&n_key_atts) {
        errors::invalid(format!(
            "pg_cubelet: the pg_cubelet access method supports one \
             vector column plus at most one filter column, got \
             {n_key_atts} columns"
        ))
        .hint(
            "CREATE INDEX ... USING cubelet (embedding <opclass>[, \
             filter_column])",
        )
        .raise();
    }
    let attnum = shape.key_columns[0];
    if attnum <= 0 {
        errors::unsupported(
            "pg_cubelet: the pg_cubelet access method only supports \
             a plain indexed column, not an expression",
        )
        .hint("index a plain column, not an expression")
        .raise();
    }
    // Partial indexes: `ii_Predicate` is never evaluated — the
    // build and `aminsert` index every row regardless of
    // any `WHERE` clause — so a `CREATE INDEX ... WHERE
    // ...` would silently behave as a full index while
    // looking like a partial one. Rejected at DDL time.
    if shape.partial {
        errors::unsupported(
            "pg_cubelet: partial indexes (CREATE INDEX ... WHERE \
             ...) are not supported by the pg_cubelet access method",
        )
        .hint(
            "drop the WHERE clause: the predicate would never \
             actually be evaluated",
        )
        .raise();
    }

    let (schema, table) = catalog::resolve_table_name(heap_relid)
        .unwrap_or_else(|| {
            // internal
            error!(
                "pg_cubelet: could not resolve the indexed table's \
                 name"
            )
        });
    let display = format!("{schema}.{table}");

    let columns = catalog::all_columns(heap_relid);
    let column = columns
        .iter()
        .find(|c| c.attnum == attnum)
        .unwrap_or_else(|| {
            // internal
            error!(
                "pg_cubelet: indexed column not found on {display}"
            )
        });
    if column.type_name != "vector" {
        // The column-order hint only when the vector column is
        // the second one; a domain over vector, say,
        // is first and gets the general hint.
        let second_is_vector = n_key_atts == 2 && {
            let second = shape.key_columns[1];
            columns.iter().any(|c| {
                c.attnum == second && c.type_name == "vector"
            })
        };
        if second_is_vector {
            SqlError::new(
                PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
                format!(
                    "pg_cubelet: column \"{}\" of {display} has \
                     type {}, not vector",
                    column.name, column.type_name
                ),
            )
            .hint(
                "a pg_cubelet index's FIRST column must be the \
                 vector column; the filter column comes second",
            )
            .raise();
        }
        SqlError::new(
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            format!(
                "pg_cubelet: column \"{}\" of {display} has type \
                 {}, not vector",
                column.name, column.type_name
            ),
        )
        .hint(
            "index a vector(n) column, or ALTER TABLE ... ALTER \
             COLUMN ... TYPE vector(n) first",
        )
        .raise();
    }
    let dimension =
        catalog::vector_dimension(heap_relid, &column.name);
    if dimension <= 0 {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_INVALID_TABLE_DEFINITION,
            format!(
                "pg_cubelet: column \"{}\" of {display} has an \
                 undeclared vector dimension",
                column.name
            ),
        )
        .hint("declare it as vector(n), e.g. vector(1536)")
        .raise();
    }

    let opclass = catalog::index_first_opclass_name(index_relid)
        .unwrap_or_else(|| {
            // internal
            error!(
                "pg_cubelet: could not resolve {display}'s operator \
                 class"
            )
        });
    let metric = metric_for_opclass(&opclass);

    // `CREATE INDEX CONCURRENTLY`/`REINDEX ... CONCURRENTLY`
    // stays rejected — see `engine::vacuum`'s module docstring
    // ("the CIC/RIC decision") for the full verdict; briefly: (1)
    // a FLAT index stores no TIDs, so `validate_index`'s
    // enumerate-and-diff protocol degenerates — it would see zero
    // index TIDs, believe every heap row is missing, and
    // "re-insert" all of them (correct results only by accident
    // of the flat scan reading the heap, with the staleness
    // counter inflated to the whole table); (2) the
    // snapshot-window interplay between the k-means training set
    // and the catch-up inserts is unvalidated. Honest rejection
    // beats subtle corruption.
    if shape.concurrent {
        errors::unsupported(
            "pg_cubelet: CREATE INDEX CONCURRENTLY / REINDEX \
             CONCURRENTLY is not supported for a pg_cubelet index",
        )
        .hint("use a plain CREATE INDEX/REINDEX instead")
        .raise();
    }
    // The optional filter key column: validated at DDL time.
    let filter = validate_filter_column(
        heap_relid,
        shape.key_columns.get(1).copied(),
        &columns,
        &display,
    );
    notice_if_plain_storage_would_help(
        heap_relid,
        &schema,
        &table,
        &column.name,
        dimension as usize,
    );
    Checked {
        attnum,
        dimension: dimension as u32,
        metric,
        filter,
    }
}

/// Maps the exact opclass a `CREATE INDEX ... USING cubelet (col
/// <opclass>)` statement named to a metric
/// (`catalog::index_first_opclass_name`).
fn metric_for_opclass(
    opclass: &str
) -> crate::engine::metric::Metric {
    let metric = match opclass {
        "vector_cosine_ops" => "cosine",
        "vector_l2_ops" => "l2",
        "vector_ip_ops" => "ip",
        other => errors::unsupported(format!(
            "pg_cubelet: operator class '{other}' is not supported \
             by the pg_cubelet access method"
        ))
        .hint(
            "use vector_cosine_ops, vector_l2_ops, or vector_ip_ops",
        )
        .raise(),
    };
    crate::engine::metric::Metric::from_opclass_metric(metric)
}

/// Rejects a text/varchar filter column whose collation is
/// nondeterministic (`is_deterministic = false`, from
/// `pg_sys::get_collation_isdeterministic`) — see the call site in
/// [`validate_filter_column`] for why. Takes a plain bool so a
/// `#[pg_test]` can drive both outcomes: nondeterministic collations
/// need ICU, which the test Postgres is built without.
pub(crate) fn reject_nondeterministic_filter_collation(
    is_deterministic: bool,
    column: &str,
    display: &str,
) {
    if !is_deterministic {
        errors::unsupported(format!(
            "pg_cubelet: filter column \"{column}\" of {display} \
             uses a nondeterministic collation"
        ))
        .hint(
            "a pg_cubelet filter column's stored value is a hash of \
             its exact bytes, and nondeterministic collation \
             equality (\"equal but not byte-identical\", e.g. ICU \
             case/accent-insensitive) can never be honored by a \
             byte hash; use a deterministic collation (the default, \
             or any COLLATE without ICU's deterministic=false)",
        )
        .raise();
    }
}

/// The optional filter key (index column 2) of the index being built,
/// validated at DDL time with the exact failure named: a plain column
/// (no expression) of a supported equality-filterable type.
/// `f_attnum` is its heap attnum (`Some(0)` for an expression),
/// `None` for an index without one.
fn validate_filter_column(
    heap_relid: pg_sys::Oid,
    f_attnum: Option<i16>,
    columns: &[catalog::ColumnCatalog],
    display: &str,
) -> Option<crate::engine::build::FilterSpec> {
    let f_attnum = f_attnum?;
    if f_attnum <= 0 {
        errors::unsupported(
            "pg_cubelet: a pg_cubelet filter column must be a plain \
             column, not an expression",
        )
        .hint("index a plain column, not an expression")
        .raise();
    }
    let fcol = columns
        .iter()
        .find(|c| c.attnum == f_attnum)
        .unwrap_or_else(|| {
            // internal
            error!("pg_cubelet: filter column not found on {display}")
        });
    let kind = match fcol.type_name.as_str() {
        "int2" => FilterKind::Int2,
        "int4" => FilterKind::Int4,
        "int8" => FilterKind::Int8,
        "text" | "varchar" => {
            // A pg_cubelet filter column's stored value
            // is a hash of its exact bytes (`pages::fnv1a64`),
            // checked for equality against another hash. A
            // *nondeterministic* collation (ICU's `deterministic
            // = false`, e.g. case/accent-insensitive) can make
            // SQL `=` true for two byte-different strings —
            // semantics no byte hash can ever honor — so mode L's
            // "recall 1.0 by construction" guarantee and mode
            // H's in-loop filter would both silently drop rows
            // Postgres considers matches. Rejected here, at
            // CREATE INDEX time, rather than discovered as a
            // missing row later.
            let is_deterministic =
                crate::pg::collation_is_deterministic(
                    crate::pg::column_collation(heap_relid, f_attnum),
                );
            reject_nondeterministic_filter_collation(
                is_deterministic,
                &fcol.name,
                display,
            );
            FilterKind::Text
        }
        other => SqlError::new(
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            format!(
                "pg_cubelet: filter column \"{}\" of {display} has \
                 type {other}",
                fcol.name
            ),
        )
        .hint(
            "a pg_cubelet filter column must be smallint, integer, \
             bigint, text, or varchar",
        )
        .raise(),
    };
    Some(crate::engine::build::FilterSpec {
        heap_attnum: f_attnum,
        kind,
    })
}

const VECTOR_DATUM_HEADER_BYTES: usize = 8;
const PLAIN_ROW_BUDGET_BYTES: usize = 8_000;

/// The storage name to put in the notice when `STORAGE PLAIN` would
/// keep a `vector(dim)` column inline: the column is allowed out of
/// line (EXTENDED or EXTERNAL, pgvector's default), the datum is wide
/// enough to be moved there, and a PLAIN row still fits one page.
/// MAIN stays inline already.
fn plain_storage_advice(
    storage: char,
    dim: usize,
) -> Option<&'static str> {
    let name = match storage {
        'x' => "EXTENDED",
        'e' => "EXTERNAL",
        _ => return None,
    };
    let datum_bytes = VECTOR_DATUM_HEADER_BYTES + 4 * dim;
    (dim > crate::engine::cost::TOAST_DIM_THRESHOLD as usize
        && datum_bytes < PLAIN_ROW_BUDGET_BYTES)
        .then_some(name)
}

fn notice_if_plain_storage_would_help(
    relid: pg_sys::Oid,
    schema: &str,
    table: &str,
    column: &str,
    dimension: usize,
) {
    let Some(storage) = catalog::column_storage(relid, column)
        .and_then(|storage| plain_storage_advice(storage, dimension))
    else {
        return;
    };
    let table = pgrx::spi::quote_qualified_identifier(schema, table);
    let column = pgrx::spi::quote_identifier(column);
    pgrx::pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
        format!(
            "pg_cubelet: {table}.{column} is stored out of line \
             (STORAGE {storage}), so every rescored row costs a \
             TOAST fetch; keep the {}-byte vector inline with: \
             ALTER TABLE {table} ALTER COLUMN {column} SET STORAGE \
             PLAIN",
            VECTOR_DATUM_HEADER_BYTES + 4 * dimension
        ),
        pgrx::function_name!(),
    )
    .set_detail(
        "measured on an r6id.4xlarge at 1M x 768d: about 0.65 ms \
         less per 200-row rescore (2.96 to 2.29 ms per query at 20 \
         lists)",
    )
    .set_hint(format!(
        "existing rows move inline when the table is rewritten: \
         VACUUM FULL {table}. A row must fit one 8 KB page: about \
         2,000 dimensions at most, fewer next to other wide columns."
    ))
    .report(pgrx::PgLogLevel::NOTICE);
}

#[cfg(test)]
mod tests {
    use super::plain_storage_advice;

    #[test]
    fn external_and_extended_vectors_of_toasted_width_get_advice() {
        assert_eq!(plain_storage_advice('e', 768), Some("EXTERNAL"));
        assert_eq!(plain_storage_advice('x', 1536), Some("EXTENDED"));
    }

    #[test]
    fn plain_and_main_columns_get_none() {
        assert_eq!(plain_storage_advice('p', 768), None);
        assert_eq!(plain_storage_advice('m', 768), None);
    }

    #[test]
    fn a_vector_below_the_toast_threshold_is_inline_anyway() {
        assert_eq!(plain_storage_advice('e', 128), None);
        assert_eq!(plain_storage_advice('e', 500), None);
        assert_eq!(plain_storage_advice('e', 501), Some("EXTERNAL"));
    }

    #[test]
    fn a_vector_that_cannot_share_a_page_with_a_row_gets_none() {
        assert_eq!(plain_storage_advice('e', 1997), Some("EXTERNAL"));
        assert_eq!(plain_storage_advice('e', 1998), None);
        assert_eq!(plain_storage_advice('e', 3072), None);
    }
}
