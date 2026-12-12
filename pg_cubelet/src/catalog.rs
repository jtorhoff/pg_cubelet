//! Catalog lookups shared by the access method,
//! `cubelet.create_index` and the maintenance surface, through the
//! syscache wrappers in `pg.rs`; only [`extension_version`] queries
//! over SPI (pg17 has no `pg_extension` syscache, and `extversion`
//! is a varlena field). Every identifier this
//! module hands back (schema/table/column names) came straight out of
//! `pg_catalog`, so callers may safely splice it into a dynamic SQL
//! string via `pgrx::spi::quote_identifier`/
//! `quote_qualified_identifier`.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*, spi::Spi};

use crate::pg;

/// One live (non-dropped) column of a table, as seen by
/// `pg_attribute`/`pg_type`.
#[derive(Clone)]
pub(crate) struct ColumnCatalog {
    pub(crate) name: String,
    pub(crate) attnum: i16,
    pub(crate) type_name: String,
}

/// A `schema.table` display name for error messages. Only meaningful
/// for a still-open `PgRelation` — [`display_name_of`] tolerates a
/// since-dropped relid.
pub(crate) fn display_name(tbl: &PgRelation) -> String {
    format!("{}.{}", tbl.namespace(), tbl.name())
}

/// Returns the namespace pgvector's `vector` type is installed into
/// (e.g. `"public"`), so callers can schema-qualify the type and its
/// operators.
pub(crate) fn pgvector_namespace() -> Result<String, String> {
    pg::extension_schema("vector")
        .and_then(pg::schema_name)
        .ok_or_else(|| {
            "pgvector is not installed in this database — run: \
             CREATE EXTENSION vector"
                .to_string()
        })
}

/// The installed version of extension `name` in the connected
/// database (from `pg_extension.extversion`), or `None` if it isn't
/// installed there at all. Used by the background worker
/// (`worker.rs`) both to skip a database that never got `CREATE
/// EXTENSION pg_cubelet` and to detect version skew between a
/// preloaded `.so` and a since-`ALTER EXTENSION UPDATE`d installed
/// version.
pub(crate) fn extension_version(name: &str) -> Option<String> {
    Spi::get_one_with_args::<String>(
        r#"
            SELECT (
                SELECT e.extversion::TEXT
                FROM pg_catalog.pg_extension AS e
                WHERE
                    e.extname = $1
            )
        "#,
        &[name.into()],
    )
    .expect("pg_cubelet: extension version query failed")
}

/// Every live column of `relid`, in `attnum` order.
pub(crate) fn all_columns(relid: pg_sys::Oid) -> Vec<ColumnCatalog> {
    pg::attributes(relid)
        .into_iter()
        .map(|attribute| ColumnCatalog {
            type_name: type_name(attribute.type_oid),
            name: attribute.name,
            attnum: attribute.attnum,
        })
        .collect()
}

/// The `typname` of a column's type, which exists while the column
/// does.
fn type_name(oid: pg_sys::Oid) -> String {
    pg::type_name(oid).unwrap_or_else(|| {
        // internal
        error!("pg_cubelet: cache lookup failed for type {oid:?}")
    })
}

/// The type of a single named live column, or `None` if `relid` has
/// no such column.
pub(crate) fn column_type(
    relid: pg_sys::Oid,
    column: &str,
) -> Option<String> {
    pg::attribute_by_name(relid, column)
        .map(|attribute| type_name(attribute.type_oid))
}

/// `column`'s `attstorage` letter: `p` plain, `e` external, `m` main,
/// `x` extended.
pub(crate) fn column_storage(
    relid: pg_sys::Oid,
    column: &str,
) -> Option<char> {
    pg::attribute_by_name(relid, column).map(|a| a.storage)
}

/// The declared `atttypmod` of `column`, i.e. its `vector` dimension
/// (`-1` when undeclared, e.g. a bare `vector` column with no `(n)`).
/// Panics if `column` doesn't exist — callers must already have
/// validated that via [`all_columns`] or [`column_type`].
pub(crate) fn vector_dimension(
    relid: pg_sys::Oid,
    column: &str,
) -> i32 {
    pg::attribute_by_name(relid, column)
        .expect(
            "pg_cubelet: column disappeared between its catalog \
             lookup and the dimension check",
        )
        .typmod
}

/// The opclass name attached to `index_relid`'s first (and, for
/// `pg_cubelet` access-method indexes, only) key column — used by
/// `build_checks::check` to derive the metric from the exact opclass
/// the `CREATE INDEX ... USING cubelet (col <opclass>)` statement
/// specified, keyed by the index's own oid, so it's unambiguous for
/// the one index `ambuild` is actually building.
pub(crate) fn index_first_opclass_name(
    index_relid: pg_sys::Oid
) -> Option<String> {
    pg::first_index_opclass_name(index_relid)
}

/// `schema.table` display text for a bare relid — [`display_name`]'s
/// counterpart for callers holding an oid rather than an open
/// `PgRelation` (falls back to `<dropped:OID>`).
pub(crate) fn display_name_of(relid: pg_sys::Oid) -> String {
    resolve_table_name(relid)
        .map(|(schema, table)| format!("{schema}.{table}"))
        .unwrap_or_else(|| format!("<dropped:{relid}>"))
}

/// Resolves a possibly-stale `relid` (the relation may have been
/// dropped since) to its current `(schema, table)` name, or `None` if
/// it no longer resolves. Never fails.
pub(crate) fn resolve_table_name(
    relid: pg_sys::Oid
) -> Option<(String, String)> {
    pg::relation_name(relid)
}

/// Whether `current_user` has been granted `SELECT` on `relid`: the
/// bar the read-only maintenance surface (`cubelet.index_drift`,
/// `index_calibration`) holds a caller to, since it reads the index
/// outside the executor's ACL check. `None` for a relation dropped
/// meanwhile.
pub(crate) fn has_select_privilege(
    relid: pg_sys::Oid
) -> Option<bool> {
    pg::can_select(relid)
}
