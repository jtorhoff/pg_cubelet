//! Postgres-catalog introspection (via SPI, never raw `pg_sys`
//! catalog access) shared by the access method,
//! `cubelet.create_index` and the maintenance surface. Every
//! identifier this module hands back (schema/table/column names) came
//! straight out of `pg_catalog`, so callers may safely splice it into
//! a dynamic SQL string via
//! `pgrx::spi::quote_identifier`/`quote_qualified_identifier`.

use pgrx::{PgRelation, prelude::*, spi::Spi};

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
    // Scalar subquery so the statement yields one row (NULL when
    // pgvector is absent) rather than zero rows, which
    // `Spi::get_one` reports as an `InvalidPosition` error.
    Spi::get_one::<String>(
        r#"
            SELECT
                (
                    SELECT
                        n.nspname::text
                    FROM
                        pg_catalog.pg_extension e
                        JOIN pg_catalog.pg_namespace n ON n.oid =
                            e.extnamespace
                    WHERE
                        e.extname = 'vector')
        "#,
    )
    .expect("pg_cubelet: pgvector namespace query failed")
    .ok_or_else(|| {
        "pgvector is not installed in this database — run: CREATE \
         EXTENSION vector"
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
            SELECT
                (
                    SELECT
                        e.extversion::text
                    FROM
                        pg_catalog.pg_extension e
                    WHERE
                        e.extname = $1)
        "#,
        &[name.into()],
    )
    .expect("pg_cubelet: extension version query failed")
}

/// Every live column of `relid`, in `attnum` order.
pub(crate) fn all_columns(relid: pg_sys::Oid) -> Vec<ColumnCatalog> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        a.attname::text AS name,
                        a.attnum,
                        t.typname::text AS type_name
                    FROM
                        pg_catalog.pg_attribute a
                        JOIN pg_catalog.pg_type t ON t.oid =
                            a.atttypid
                    WHERE
                        a.attrelid = $1::oid
                        AND a.attnum > 0
                        AND NOT a.attisdropped
                    ORDER BY
                        a.attnum
                "#,
                None,
                &[relid.into()],
            )
            .expect("pg_cubelet: column catalog query failed")
            .map(|row| ColumnCatalog {
                name: text(&row, "name"),
                attnum: required(&row, "attnum"),
                type_name: text(&row, "type_name"),
            })
            .collect()
    })
}

/// The type of a single named live column, or `None` if `relid` has
/// no such column. A scalar subquery (rather than a bare `SELECT ...
/// WHERE ...`) always yields exactly one row (NULL on no match) —
/// `Spi::get_one_with_args` requires exactly one result row and
/// errors (`InvalidPosition`) on zero, which every "does this column
/// still exist" caller here relies on *not* happening.
pub(crate) fn column_type(
    relid: pg_sys::Oid,
    column: &str,
) -> Option<String> {
    Spi::get_one_with_args::<String>(
        r#"
            SELECT
                (
                    SELECT
                        t.typname::text
                    FROM
                        pg_catalog.pg_attribute a
                        JOIN pg_catalog.pg_type t ON t.oid =
                            a.atttypid
                    WHERE
                        a.attrelid = $1::oid
                        AND a.attname = $2
                        AND a.attnum > 0
                        AND NOT a.attisdropped)
        "#,
        &[relid.into(), column.into()],
    )
    .expect("pg_cubelet: column type query failed")
}

/// `column`'s `attstorage` letter: `p` plain, `e` external, `m` main,
/// `x` extended.
pub(crate) fn column_storage(
    relid: pg_sys::Oid,
    column: &str,
) -> Option<char> {
    Spi::get_one_with_args::<String>(
        r#"
            SELECT
                (
                    SELECT
                        a.attstorage::text
                    FROM
                        pg_catalog.pg_attribute a
                    WHERE
                        a.attrelid = $1::oid
                        AND a.attname = $2
                        AND a.attnum > 0
                        AND NOT a.attisdropped)
        "#,
        &[relid.into(), column.into()],
    )
    .expect("pg_cubelet: column storage query failed")
    .and_then(|storage| storage.chars().next())
}

/// The declared `atttypmod` of `column`, i.e. its `vector` dimension
/// (`-1` when undeclared, e.g. a bare `vector` column with no `(n)`).
/// Panics if `column` doesn't exist — callers must already have
/// validated that via [`all_columns`] or [`column_type`].
pub(crate) fn vector_dimension(
    relid: pg_sys::Oid,
    column: &str,
) -> i32 {
    Spi::get_one_with_args::<i32>(
        r#"
            SELECT
                a.atttypmod
            FROM
                pg_catalog.pg_attribute a
            WHERE
                a.attrelid = $1::oid
                AND a.attname = $2
                AND a.attnum > 0
                AND NOT a.attisdropped
        "#,
        &[relid.into(), column.into()],
    )
    .expect("pg_cubelet: vector dimension query failed")
    .expect(
        "pg_cubelet: column disappeared between its catalog lookup \
         and the dimension check",
    )
}

/// The opclass name attached to `index_relid`'s first (and, for
/// `pg_cubelet` access-method indexes, only) key column — used by
/// `am::ambuild` to derive the metric from the exact opclass the
/// `CREATE INDEX ... USING cubelet (col <opclass>)` statement
/// specified, keyed by the index's own oid, so it's unambiguous for
/// the one index `ambuild` is actually building.
pub(crate) fn index_first_opclass_name(
    index_relid: pg_sys::Oid
) -> Option<String> {
    Spi::get_one_with_args::<String>(
        // `indclass` (an `oidvector`) keeps its 0-based lower
        // bound even after casting to a plain `oid[]` — so the
        // first column is subscript `[0]`, not `[1]`.
        r#"
            SELECT
                (
                    SELECT
                        opc.opcname::text
                    FROM
                        pg_catalog.pg_index i
                        JOIN pg_catalog.pg_opclass opc ON opc.oid = (
                            i.indclass::oid[])[0]
                    WHERE
                        i.indexrelid = $1::oid)
        "#,
        &[index_relid.into()],
    )
    .expect("pg_cubelet: index opclass query failed")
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
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        n.nspname::text AS schema_name,
                        c.relname::text AS table_name
                    FROM
                        pg_catalog.pg_class c
                        JOIN pg_catalog.pg_namespace n ON n.oid =
                            c.relnamespace
                    WHERE
                        c.oid = $1::oid
                "#,
                None,
                &[relid.into()],
            )
            .expect("pg_cubelet: relation name query failed")
            .next()
            .map(|row| {
                (text(&row, "schema_name"), text(&row, "table_name"))
            })
    })
}

/// Whether `current_user` has been granted `SELECT` on `relid`: the
/// bar the read-only maintenance surface (`cubelet.index_drift`,
/// `index_calibration`) holds a caller to, since it reads the index
/// outside the executor's ACL check.
pub(crate) fn has_select_privilege(relid: pg_sys::Oid) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT
                pg_catalog.has_table_privilege(CURRENT_USER, $1::oid,
                    'SELECT')
        "#,
        &[relid.into()],
    )
    .expect("pg_cubelet: has_table_privilege query failed")
    .expect("pg_cubelet: has_table_privilege unexpectedly NULL")
}

/// Extracts a required, non-NULL column value, panicking (rather than
/// returning a wrong/empty result) if the query shape ever stops
/// matching — a bug in this module's own SQL, not a user-facing
/// error.
fn required<T: FromDatum + IntoDatum>(
    row: &pgrx::spi::SpiHeapTupleData<'_>,
    name: &str,
) -> T {
    row.get_by_name::<T, _>(name)
        .unwrap_or_else(|e| {
            panic!(
                "pg_cubelet: catalog column {name} query failed: {e}"
            )
        })
        .unwrap_or_else(|| {
            panic!(
                "pg_cubelet: catalog column {name} unexpectedly NULL"
            )
        })
}

fn text(
    row: &pgrx::spi::SpiHeapTupleData<'_>,
    name: &str,
) -> String {
    required(row, name)
}
