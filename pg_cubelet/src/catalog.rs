//! Catalog lookups shared by the access method,
//! `cubelet.create_index` and the maintenance surface, through
//! `pg.rs`'s syscache wrappers; only [`extension_version`] and
//! [`owner_name`] use SPI (no wrapper yet). Identifiers returned
//! come from `pg_catalog`; SQL takes them as `%I` args of
//! `spi::format_sql`.

#![forbid(unsafe_code)]

use pgrx::{PgRelation, prelude::*};

use crate::{pg, spi::read_one};

/// One live (non-dropped) column of a table, as seen by
/// `pg_attribute`/`pg_type`.
#[derive(Clone)]
pub(crate) struct ColumnCatalog {
    pub(crate) name: String,
    pub(crate) attnum: i16,
    pub(crate) type_oid: pg_sys::Oid,
    pub(crate) type_name: String,
    typmod: i32,
}

impl ColumnCatalog {
    /// The declared dimension of a vector column, its own or its
    /// domain's (`-1` when undeclared, e.g. a bare `vector` column
    /// with no `(n)`).
    pub(crate) fn vector_dimension(&self) -> i32 {
        pg::base_typmod(self.type_oid, self.typmod)
    }
}

/// A `schema.table` display name for error messages, quoted by
/// Postgres. Only meaningful for a still-open `PgRelation` —
/// [`display_name_of`] tolerates a since-dropped relid.
pub(crate) fn display_name(tbl: &PgRelation) -> String {
    crate::spi::format_sql("%I.%I", &[&tbl.namespace(), &tbl.name()])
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

/// The schema pg_cubelet is installed in, which holds its operator
/// classes; `CREATE EXTENSION`'s own script sees it too. A caller's
/// `search_path` may lack it.
pub(crate) fn extension_namespace() -> String {
    pg::extension_schema("pg_cubelet")
        .and_then(pg::schema_name)
        .unwrap_or_else(|| {
            // internal
            error!("pg_cubelet: the extension has no schema")
        })
}

/// The installed version of extension `name` in this database, `None`
/// if not installed.
pub(crate) fn extension_version(name: &str) -> Option<String> {
    read_one::<String>(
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

/// The name of the role that owns `relid`, `None` for a relation
/// dropped meanwhile.
pub(crate) fn owner_name(relid: pg_sys::Oid) -> Option<String> {
    read_one::<String>(
        r#"
            SELECT (
                SELECT pg_catalog.pg_get_userbyid(c.relowner)::TEXT
                FROM pg_catalog.pg_class AS c
                WHERE
                    c.oid = $1
            )
        "#,
        &[relid.into()],
    )
    .expect("pg_cubelet: the relation owner lookup failed")
}

/// Every live column of `relid`, in `attnum` order.
pub(crate) fn all_columns(relid: pg_sys::Oid) -> Vec<ColumnCatalog> {
    pg::attributes(relid)
        .into_iter()
        .map(|attribute| ColumnCatalog {
            type_oid: attribute.type_oid,
            type_name: type_name(attribute.type_oid),
            name: attribute.name,
            attnum: attribute.attnum,
            typmod: attribute.typmod,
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

/// `column`'s `attstorage` letter: `p` plain, `e` external, `m` main,
/// `x` extended.
pub(crate) fn column_storage(
    relid: pg_sys::Oid,
    column: &str,
) -> Option<char> {
    pg::attribute_by_name(relid, column).map(|a| a.storage)
}

/// The opclass of `index_relid`'s first key column, keyed by the
/// index's oid so it is the one `ambuild` is building.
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
        .map(|(schema, table)| {
            crate::errors::qualified(Some(&schema), &table)
        })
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
