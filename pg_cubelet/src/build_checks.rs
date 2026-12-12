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
    /// 4 for a `vector` column, 2 for a `halfvec` one.
    pub(crate) component_bytes: usize,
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
    // One vector column, then at most one filter column
    // (`amcaninclude = false` rejects INCLUDE before ambuild).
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
    // `ii_Predicate` is never evaluated: a partial index would
    // silently index every row.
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
    if component_bytes(&column.type_name).is_none() {
        // The column-order hint only when the vector column is
        // the second one; a domain over vector, say,
        // is first and gets the general hint.
        let second_is_vector = n_key_atts == 2 && {
            let second = shape.key_columns[1];
            columns.iter().any(|c| {
                c.attnum == second
                    && component_bytes(&c.type_name).is_some()
            })
        };
        if second_is_vector {
            SqlError::new(
                PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
                format!(
                    "pg_cubelet: column \"{}\" of {display} has \
                     type {}, not vector or halfvec",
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
                 {}, not vector or halfvec",
                column.name, column.type_name
            ),
        )
        .hint(
            "index a vector(n) or halfvec(n) column, or ALTER \
             TABLE ... ALTER COLUMN ... TYPE vector(n) first",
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
        .hint(format!(
            "declare it as {0}(n), e.g. {0}(1536)",
            column.type_name
        ))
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

    // Concurrent builds stay rejected (`engine::vacuum`'s module
    // docs).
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
    let component_bytes =
        component_bytes(&column.type_name).unwrap_or(4);
    notice_if_plain_storage_would_help(
        heap_relid,
        &schema,
        &table,
        &column.name,
        dimension as usize,
        component_bytes,
    );
    Checked {
        attnum,
        dimension: dimension as u32,
        component_bytes,
        metric,
        filter,
    }
}

/// Bytes per component of a column of pgvector type `type_name`:
/// `None` for a type the access method does not index.
pub(crate) fn component_bytes(type_name: &str) -> Option<usize> {
    match type_name {
        "vector" => Some(4),
        "halfvec" => Some(2),
        _ => None,
    }
}

/// Maps the exact opclass a `CREATE INDEX ... USING cubelet (col
/// <opclass>)` statement named to a metric
/// (`catalog::index_first_opclass_name`). Postgres has matched the
/// opclass's type to the column's.
fn metric_for_opclass(opclass: &str) -> Metric {
    let metric = match opclass {
        "vector_cosine_ops" | "halfvec_cosine_ops" => "cosine",
        "vector_l2_ops" | "halfvec_l2_ops" => "l2",
        "vector_ip_ops" | "halfvec_ip_ops" => "ip",
        other => errors::unsupported(format!(
            "pg_cubelet: operator class '{other}' is not supported \
             by the pg_cubelet access method"
        ))
        .hint(
            "use vector_cosine_ops, vector_l2_ops or vector_ip_ops \
             (halfvec_..._ops on a halfvec column)",
        )
        .raise(),
    };
    Metric::from_opclass_metric(metric)
}

/// Rejects a text/varchar filter column with a nondeterministic
/// collation (see [`validate_filter_column`]). Takes a plain bool so
/// a test can drive both outcomes: the test Postgres has no ICU.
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
) -> Option<FilterSpec> {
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
    let Some(kind) = FilterKind::from_typname(&fcol.type_name) else {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            format!(
                "pg_cubelet: filter column \"{}\" of {display} has \
                 type {}",
                fcol.name, fcol.type_name
            ),
        )
        .hint(
            "a pg_cubelet filter column must be smallint, integer, \
             bigint, text, or varchar",
        )
        .raise()
    };
    if kind == FilterKind::Text {
        // Text filter values are compared by byte hash; a
        // nondeterministic collation makes `=` true for
        // byte-different strings, so mode L and mode H would
        // drop rows Postgres considers matches.
        let is_deterministic = crate::pg::collation_is_deterministic(
            crate::pg::column_collation(heap_relid, f_attnum),
        );
        reject_nondeterministic_filter_collation(
            is_deterministic,
            &fcol.name,
            display,
        );
    }
    Some(FilterSpec {
        heap_attnum: f_attnum,
        kind,
    })
}

const VECTOR_DATUM_HEADER_BYTES: usize = 8;
const PLAIN_ROW_BUDGET_BYTES: usize = 8_000;

/// The storage name to put in the notice when `STORAGE PLAIN` would
/// keep a vector column of `datum_bytes` inline: the column is
/// allowed out of line (EXTENDED or EXTERNAL, pgvector's default),
/// the datum is wide enough to be moved there (a `vector` past
/// [`TOAST_DIM_THRESHOLD`] dimensions), and a PLAIN row still fits
/// one page. MAIN stays inline already.
///
/// [`TOAST_DIM_THRESHOLD`]: crate::engine::cost::TOAST_DIM_THRESHOLD
fn plain_storage_advice(
    storage: char,
    datum_bytes: usize,
) -> Option<&'static str> {
    let name = match storage {
        'x' => "EXTENDED",
        'e' => "EXTERNAL",
        _ => return None,
    };
    let toasted = VECTOR_DATUM_HEADER_BYTES
        + 4 * crate::engine::cost::TOAST_DIM_THRESHOLD as usize;
    (datum_bytes > toasted && datum_bytes < PLAIN_ROW_BUDGET_BYTES)
        .then_some(name)
}

/// A `vector(dim)` or `halfvec(dim)` datum's bytes.
fn datum_bytes(
    dim: usize,
    component_bytes: usize,
) -> usize {
    VECTOR_DATUM_HEADER_BYTES + component_bytes * dim
}

fn notice_if_plain_storage_would_help(
    relid: pg_sys::Oid,
    schema: &str,
    table: &str,
    column: &str,
    dimension: usize,
    component_bytes: usize,
) {
    let bytes = datum_bytes(dimension, component_bytes);
    let Some(storage) = catalog::column_storage(relid, column)
        .and_then(|storage| plain_storage_advice(storage, bytes))
    else {
        return;
    };
    let table = spi::quote_qualified_identifier(schema, table);
    let column = spi::quote_identifier(column);
    pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
        format!(
            "pg_cubelet: {table}.{column} is stored out of line \
             (STORAGE {storage}), so every rescored row costs a \
             TOAST fetch; keep the {}-byte vector inline with: \
             ALTER TABLE {table} ALTER COLUMN {column} SET STORAGE \
             PLAIN",
            bytes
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
         {} dimensions at most, fewer next to other wide columns.",
        if component_bytes == 2 {
            "4,000"
        } else {
            "2,000"
        }
    ))
    .report(PgLogLevel::NOTICE);
}

#[cfg(test)]
mod tests {
    use super::{datum_bytes, plain_storage_advice};

    fn advice(
        storage: char,
        dim: usize,
    ) -> Option<&'static str> {
        plain_storage_advice(storage, datum_bytes(dim, 4))
    }

    #[test]
    fn external_and_extended_vectors_of_toasted_width_get_advice() {
        assert_eq!(advice('e', 768), Some("EXTERNAL"));
        assert_eq!(advice('x', 1536), Some("EXTENDED"));
    }

    #[test]
    fn plain_and_main_columns_get_none() {
        assert_eq!(advice('p', 768), None);
        assert_eq!(advice('m', 768), None);
    }

    #[test]
    fn a_vector_below_the_toast_threshold_is_inline_anyway() {
        assert_eq!(advice('e', 128), None);
        assert_eq!(advice('e', 500), None);
        assert_eq!(advice('e', 501), Some("EXTERNAL"));
    }

    #[test]
    fn a_vector_that_cannot_share_a_page_with_a_row_gets_none() {
        assert_eq!(advice('e', 1997), Some("EXTERNAL"));
        assert_eq!(advice('e', 1998), None);
        assert_eq!(advice('e', 3072), None);
    }

    #[test]
    fn a_halfvec_is_toasted_and_fits_a_page_at_twice_the_dimensions()
    {
        let half =
            |dim| plain_storage_advice('e', datum_bytes(dim, 2));
        assert_eq!(half(768), None);
        assert_eq!(half(1000), None);
        assert_eq!(half(1001), Some("EXTERNAL"));
        assert_eq!(half(3072), Some("EXTERNAL"));
        assert_eq!(half(3996), None);
    }
}
