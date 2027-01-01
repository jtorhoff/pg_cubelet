//! The queries a build calibrates on, when the user names them:
//! `calibration_queries = 'schema.table'` or
//! `'schema.table(column)'`.
//!
//! A build draws up to 200 distinct queries of the table, seeded by
//! `seed`, in one statement run as the owner of the indexed table:
//! `index_build()` switches to that owner and restricts the search
//! path to `pg_catalog` (hence the schema in the name). The owner's
//! privileges are checked first, explicitly, so a rebuild a superuser
//! drives (REINDEX, the maintenance worker) never reads what the
//! owner cannot. The read runs in a
//! subtransaction that is rolled back: its locks end with the read
//! and any ERROR comes out as an answer.
//! The worker (its tests, calibrations and rebuilds) scans the
//! table instead ([`scan`]).
//!
//! A problem is an ERROR at CREATE INDEX. At a rebuild it is a
//! WARNING and the build calibrates on table rows instead: a REINDEX
//! must not fail because a table the owner dropped is gone. So it is
//! for a shadow test ([`Purpose`]), which draws them too.

use std::{
    collections::BTreeMap, ops::ControlFlow, panic::AssertUnwindSafe,
};

use pgrx::{
    PgSqlErrorCode,
    prelude::*,
    spi::{Spi, SpiClient},
};

use super::{
    calibrate::MIN_SAMPLES, metapage::QueriesSource,
    metric::first_non_finite, rng::SplitMix64,
};
use crate::{
    errors::{
        AS_ITS_OWNER, SqlError, bad_data, invalid, no_privilege,
        undefined_column, wrong_state, wrong_type,
    },
    guard::{self, Caught, sqlstate},
    vector::{Components, Malformed},
    spi::format_sql,
};

/// Fewer queries than this cannot calibrate (the floor of the row
/// sample).
pub(crate) const MIN_QUERIES: usize = MIN_SAMPLES;

/// A table of more rows than this is refused: a build's draw sorts
/// all of them (about 2 s for 100,000 768-d rows), and a few hundred
/// queries are all it uses. The planner's estimate refuses early; a
/// count up to the cap decides, as the estimate can be stale (a load
/// after the last ANALYZE) or absent (a view).
const MAX_ROWS: f32 = 100_000.0;

/// How long the read waits for a lock the table's indexes or TOAST
/// need, at most: a busy table is a problem to report, not a reason
/// to stall a rebuild that holds the indexed table.
const LOCK_WAIT_MS: i32 = 2_000;

/// `name` as Postgres quotes it, for a message.
fn quoted(name: &str) -> String {
    format_sql("%I", &[&name])
}

/// The message of a table of queries that cannot be used.
fn about(problem: impl std::fmt::Display) -> String {
    format!("pg_cubelet: calibration_queries: {problem}")
}

/// What the queries are drawn for: what a problem with them does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Purpose {
    /// `CREATE INDEX`: an ERROR.
    Create,
    /// A rebuild: a WARNING, and it calibrates on table rows.
    Rebuild,
    /// `cubelet.index_overread`'s shadow test (`engine::shadow`) of
    /// this index: a WARNING.
    Test(pg_sys::Oid),
    /// `cubelet.recalibrate` of this index: a WARNING, and it
    /// calibrates on table rows.
    Recalibrate(pg_sys::Oid),
    /// The maintenance worker's, a WARNING too. It scans a table's
    /// own rows ([`scan`]) and refuses the rest: SQL may run
    /// functions its owner wrote, a view's or those the planner
    /// evaluates (in an index, a statistics object, a CHECK). An
    /// index's owner has it read unasked, and no limit of time or
    /// catch of an error would keep such code from holding up or
    /// ending the worker, which serves every owner.
    WorkerTest(pg_sys::Oid),
    /// The worker's calibration (`maintain::recalibrate`), read as a
    /// test's: a WARNING, and the index keeps its probe count.
    WorkerCalibration(pg_sys::Oid),
    /// The worker's rebuild of an index of this table, read as a
    /// test's too: a WARNING, and it calibrates on table rows. The
    /// index is a copy during a `REINDEX CONCURRENTLY`, so the
    /// table is named.
    WorkerRebuild(pg_sys::Oid),
}

/// `index`'s name for a message and its SQL, quoted; `...` if it is
/// gone.
fn index_name(index: pg_sys::Oid) -> String {
    crate::pg::relation_name(index).map_or_else(
        || "...".to_string(),
        |(schema, name)| {
            crate::errors::qualified(Some(&schema), &name)
        },
    )
}

/// The ERROR, or a WARNING and [`Draw::Fallback`], by `purpose`.
fn report(
    error: SqlError,
    purpose: Purpose,
) -> Draw {
    let (instead, hint) = match purpose {
        Purpose::Create => error.raise(),
        Purpose::Rebuild => (
            "calibrating on table rows instead".to_string(),
            "ALTER INDEX ... RESET (calibration_queries) stops \
             this; fix or restore the table and REINDEX to \
             calibrate on it again."
                .to_string(),
        ),
        Purpose::WorkerRebuild(table) => (
            format!(
                "the index on {} being rebuilt is calibrated on \
                 table rows instead",
                crate::catalog::display_name_of(table)
            ),
            format!(
                "{} ALTER INDEX ... RESET (calibration_queries), \
                 for that index, stops this.",
                error
                    .hint
                    .as_deref()
                    .unwrap_or("Fix or restore the table.")
            ),
        ),
        Purpose::Recalibrate(index) => (
            "calibrating on table rows instead".to_string(),
            format!(
                "{} {}",
                error
                    .hint
                    .as_deref()
                    .unwrap_or("Fix or restore the table."),
                format_sql(
                    "Then run it again, or stop this: ALTER INDEX \
                     %s RESET (calibration_queries);",
                    &[&index_name(index)],
                )
            ),
        ),
        Purpose::WorkerCalibration(index) => {
            let index = index_name(index);
            (
                format!("{index} keeps its probe count"),
                format!(
                    "{} {}",
                    error
                        .hint
                        .as_deref()
                        .unwrap_or("Fix or restore the table."),
                    format_sql(
                        "The worker reads it again as rows come in; \
                         at once: SELECT * FROM \
                         cubelet.recalibrate(%L); on table rows \
                         instead: ALTER INDEX %s RESET \
                         (calibration_queries);",
                        &[&index, &index],
                    )
                ),
            )
        }
        Purpose::Test(index) | Purpose::WorkerTest(index) => {
            let index = index_name(index);
            let fix = error.hint.as_deref().unwrap_or(
                "Fix or restore the table: the next test uses it \
                 again.",
            );

            (
                format!(
                    "the test of the overread of {index} cannot use \
                     it"
                ),
                format!(
                    "{fix} {} stops this.",
                    format_sql(
                        "ALTER INDEX %s RESET (calibration_queries);",
                        &[&index],
                    )
                ),
            )
        }
    };
    crate::errors::Notice::new(format!(
        "{}; {instead}",
        error.message
    ))
    .hint(hint)
    .warning();

    Draw::Fallback
}

/// `schema.table` or `schema.table(column)`, as parsed from the
/// reloption.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Spec {
    pub(crate) schema: String,
    pub(crate) table: String,
    pub(crate) column: Option<String>,
}

/// `raw` cut at its first `(` outside double quotes (after an even
/// number of `"`: `""` inside them is two) into the name and what the
/// parentheses hold; `None` if they are not closed at the end.
fn split_column(raw: &str) -> Option<(&str, Option<&str>)> {
    let mut quotes = 0;
    let open = raw.find(|c| {
        quotes += usize::from(c == '"');

        c == '(' && quotes % 2 == 0
    });
    let Some(open) = open else {
        return Some((raw, None));
    };
    let column = raw[open + 1..].strip_suffix(')')?;

    Some((&raw[..open], Some(column)))
}

/// The `N` names [`crate::pg::parse_ident`] reads from `text`;
/// `None` if it refuses it, there are not `N` or one is not UTF-8
/// (in a database that is not).
fn identifiers<const N: usize>(text: &str) -> Option<[String; N]> {
    // Its ERROR (22023) is caught in a subtransaction; any other one
    // is raised.
    let names = guard::isolated_unless(
        || crate::pg::parse_ident(text),
        |caught| {
            caught.code
                != PgSqlErrorCode::ERRCODE_INVALID_PARAMETER_VALUE
        },
    )
    .ok()?;
    let names: Vec<String> = names
        .into_iter()
        .map(|name| String::from_utf8(name).ok())
        .collect::<Option<_>>()?;

    names.try_into().ok()
}

/// Parses the reloption: the schema is required because a build runs
/// with a restricted search path.
pub(crate) fn parse_spec(raw: &str) -> Result<Spec, String> {
    split_spec(raw).ok_or_else(|| {
        format_sql(
            "%L must be schema.table or schema.table(column)",
            &[&raw],
        )
    })
}

/// [`parse_spec`]'s parse, `None` if `raw` has another shape.
fn split_spec(raw: &str) -> Option<Spec> {
    // Trimmed as the stored option is when a build reads it.
    let (name, column) = split_column(raw.trim())?;
    let [schema, table] = identifiers(name)?;
    let column = match column {
        Some(column) => {
            let [column] = identifiers(column)?;

            Some(column)
        }
        None => None,
    };

    Some(Spec {
        schema,
        table,
        column,
    })
}

/// [`parse_spec`] with the error a user sees.
pub(crate) fn parse(raw: &str) -> Result<Spec, SqlError> {
    parse_spec(raw).map_err(|message| {
        invalid(about(message)).hint(
            "Name the schema: 'public.queries' or \
             'public.queries(embedding)'.",
        )
    })
}

/// A live column of the queries table.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Column {
    pub(crate) attnum: i16,
    pub(crate) name: String,
    /// For messages: `format_type` of the column's type.
    pub(crate) type_name: String,
    /// The dimension of a `vector(n)`, or of a domain over one, -1
    /// for a bare `vector`.
    pub(crate) typmod: i32,
    /// Whether the column has the indexed column's type, each a
    /// domain's base type (by oid, not just a type called `vector`:
    /// a domain or composite of that name may hand the read
    /// something else).
    pub(crate) is_vector: bool,
    /// Whether its own type is a domain.
    pub(crate) is_domain: bool,
}

fn describe(
    column: &Column,
    ty: &str,
) -> String {
    if column.typmod >= 0 {
        format!("{} {ty}({})", column.name, column.typmod)
    } else {
        format!("{} {ty}", column.name)
    }
}

/// The column the queries are read from: the one named, or the one
/// column of the indexed type `ty` (`vector` or `halfvec`) and
/// dimension (a bare one has no dimension to match, so it is only
/// ever named). A domain over the type counts only where no column
/// of the type itself has the dimension. `table` is quoted for a
/// message, and `quote` quotes a column's name for one.
pub(crate) fn choose_column<'a>(
    table: &str,
    columns: &'a [Column],
    wanted: Option<&str>,
    ty: &str,
    dim: u32,
    quote: fn(&str) -> String,
) -> Result<&'a Column, SqlError> {
    if let Some(wanted) = wanted {
        let column = columns
            .iter()
            .find(|c| c.name == wanted)
            .ok_or_else(|| {
                undefined_column(about(format!(
                    "table {table} has no column {}",
                    quote(wanted)
                )))
                .hint(format!(
                    "Name a {ty} column: 'schema.table(column)'."
                ))
            })?;
        if !column.is_vector {
            return Err(wrong_type(about(format!(
                "column {} of {table} has type {}, not \
                 {ty}({dim})",
                quote(wanted),
                column.type_name
            )))
            .hint(
                "The queries are embedded with the model of the \
                 indexed column.",
            ));
        }
        if column.typmod >= 0 && column.typmod != dim as i32 {
            return Err(wrong_type(about(format!(
                "column {} of {table} is {ty}({}), the indexed \
                 column is {ty}({dim})",
                quote(wanted),
                column.typmod
            )))
            .hint(
                "The queries are embedded with the model of the \
                 indexed column.",
            ));
        }

        return Ok(column);
    }
    let mut fits: Vec<&Column> = columns
        .iter()
        .filter(|c| c.is_vector && c.typmod == dim as i32)
        .collect();
    if fits.iter().any(|c| !c.is_domain) {
        fits.retain(|c| !c.is_domain);
    }

    match fits.as_slice() {
        [one] => Ok(one),
        [] => {
            let vectors: Vec<String> = columns
                .iter()
                .filter(|c| c.is_vector)
                .map(|c| describe(c, ty))
                .collect();
            if vectors.is_empty() {
                Err(undefined_column(about(format!(
                    "table {table} has no {ty} column"
                )))
                .hint(format!(
                    "Name a {ty} column: 'schema.table(column)'."
                )))
            } else {
                Err(wrong_type(about(format!(
                    "table {table} has no {ty}({dim}) column \
                     (its {ty} columns: {})",
                    vectors.join(", ")
                )))
                .hint(format!(
                    "Name a column: 'schema.table(column)'; a bare \
                     {ty} column can be named."
                )))
            }
        }
        many => {
            let names: Vec<String> =
                many.iter().map(|c| quote(&c.name)).collect();
            Err(SqlError::new(
                PgSqlErrorCode::ERRCODE_AMBIGUOUS_COLUMN,
                about(format!(
                    "table {table} has {} {ty}({dim}) columns \
                     ({})",
                    many.len(),
                    names.join(", ")
                )),
            )
            .hint(format!("Name one of them: {table}(column).")))
        }
    }
}

/// A query must have the index's dimension and finite components.
pub(crate) fn check_vector(
    table: &str,
    vector: &[f32],
    dim: usize,
) -> Result<(), SqlError> {
    if vector.len() != dim {
        return Err(wrong_type(about(format!(
            "a query in {table} has {} dimensions, the index \
             has {dim}",
            vector.len()
        )))
        .hint(
            "Embed the queries with the model of the indexed column.",
        ));
    }
    if let Some(at) = first_non_finite(vector) {
        let what = if vector[at].is_nan() {
            "NaN"
        } else {
            "Infinity"
        };

        return Err(bad_data(about(format!(
            "a query in {table} has a non-finite value ({what}) \
             in component {}",
            at + 1
        )))
        .hint("Remove the row, or re-embed it."));
    }

    Ok(())
}

/// The queries a build calibrates on, and the table they came from:
/// at least [`MIN_QUERIES`], each finite and of the index's
/// dimension, as only [`fetch`] makes them.
pub(crate) struct Drawn {
    /// `schema.table`, quoted as needed.
    table: String,
    vectors: Vec<Vec<f32>>,
}

impl Drawn {
    pub(crate) fn table(&self) -> &str {
        &self.table
    }

    pub(crate) fn vectors(&self) -> &[Vec<f32>] {
        &self.vectors
    }
}

/// What `calibration_queries` gives a build.
pub(crate) enum Draw {
    /// Not set: calibrate on table rows.
    Unset,
    /// Set but unusable at a rebuild or a test (a WARNING said why):
    /// use table rows.
    Fallback,
    Drawn(Drawn),
}

impl Draw {
    /// Where the calibration's queries come from.
    pub(crate) fn source(&self) -> QueriesSource {
        match self {
            Draw::Unset => QueriesSource::Rows,
            Draw::Fallback => QueriesSource::Fallback,
            Draw::Drawn(_) => QueriesSource::Table,
        }
    }

    pub(crate) fn into_drawn(self) -> Option<Drawn> {
        match self {
            Draw::Drawn(drawn) => Some(drawn),
            Draw::Unset | Draw::Fallback => None,
        }
    }
}

/// Errors that say nothing about the table: a cancel, a shutdown, a
/// deadlock, exhausted resources. A lock timeout is not one: `fetch`
/// sets it, and it means the table is busy.
fn is_interruption(caught: &Caught) -> bool {
    caught.code != PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE
        && (caught.transient
            || matches!(
                caught.code,
                PgSqlErrorCode::ERRCODE_ADMIN_SHUTDOWN
                    | PgSqlErrorCode::ERRCODE_CRASH_SHUTDOWN
            ))
}

/// Reads up to `limit` distinct queries of the table `raw` names, as
/// `owner`, the owner of the indexed table `heap_id`, would. A
/// problem is an ERROR or a WARNING and [`Draw::Fallback`], by
/// `purpose`; an interruption is raised either way.
// one arg per ambuild-resolved build input
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(
    raw: Option<&str>,
    heap_id: pg_sys::Oid,
    owner: pg_sys::Oid,
    heap_attnum: i16,
    dim: u32,
    seed: u64,
    limit: usize,
    purpose: Purpose,
) -> Draw {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty())
    else {
        return Draw::Unset;
    };
    let spec = match parse(raw) {
        Ok(spec) => spec,
        Err(error) => return report(error, purpose),
    };
    // Its base type, if a domain: the queries are read as one.
    let indexed_type = crate::pg::base_type(crate::pg::column_type(
        heap_id,
        heap_attnum,
    ));
    // An interruption says nothing about the table: it is raised
    // again as it was.
    let attempt = guard::rolled_back_caught_unless(
        AssertUnwindSafe(|| {
            // Its lookups only read, which a standby can: they see
            // no more than the snapshot they run under.
            crate::pg::with_new_snapshot(|| {
                fetch(
                    &spec,
                    owner,
                    heap_id,
                    indexed_type,
                    dim,
                    seed,
                    limit,
                    purpose,
                )
            })
        }),
        is_interruption,
    );

    match attempt {
        Ok(Ok(drawn)) => Draw::Drawn(drawn),
        Ok(Err(error)) => report(error, purpose),
        Err(caught) => {
            // A rebuild's WARNING reaches whoever ran it, not the
            // owner: the text of an error a view
            // raised stays in the server log.
            let name =
                format_sql("%I.%I", &[&spec.schema, &spec.table]);
            let message = if purpose != Purpose::Create {
                log!(
                    "pg_cubelet: calibration_queries: reading \
                     {name} failed: {}",
                    caught.message
                );
                format!(
                    "reading {name} failed with SQLSTATE {} \
                     (the server log has the message)",
                    sqlstate(caught.code)
                )
            } else {
                caught.message
            };
            let hint = if caught.code
                == PgSqlErrorCode::ERRCODE_INSUFFICIENT_PRIVILEGE
            {
                "Make the table readable to the owner of the indexed \
                 table, or leave calibration_queries out."
            } else {
                "Fix the table by that message, or leave \
                 calibration_queries out."
            };
            let error =
                SqlError::new(caught.code, about(message)).hint(hint);

            report(error, purpose)
        }
    }
}

fn grant_hint(
    grant: &str,
    role: &Option<String>,
) -> String {
    match role {
        Some(role) => format_sql("GRANT %s TO %I;", &[&grant, role]),
        None => format_sql(
            "GRANT %s to the indexed table's owner.",
            &[&grant],
        ),
    }
}

/// The catalog and privilege checks, the lock and the read, in that
/// order: nothing is locked or read that the owner of the indexed
/// table could not read.
// what `draw` takes, parsed and resolved
#[allow(clippy::too_many_arguments)]
fn fetch(
    spec: &Spec,
    owner: pg_sys::Oid,
    heap_id: pg_sys::Oid,
    indexed_type: pg_sys::Oid,
    dim: u32,
    seed: u64,
    limit: usize,
    purpose: Purpose,
) -> Result<Drawn, SqlError> {
    let heap_name = crate::catalog::display_name_of(heap_id);
    let name = format_sql("%I.%I", &[&spec.schema, &spec.table]);
    let role = crate::pg::role_name(owner);
    let who = role.as_deref().unwrap_or("an unknown role");
    let missing = || {
        SqlError::new(
            PgSqlErrorCode::ERRCODE_UNDEFINED_TABLE,
            about(format!("table {name} does not exist")),
        )
        .hint("Create the table, or leave calibration_queries out.")
    };
    let namespace =
        crate::pg::schema_oid(&spec.schema).ok_or_else(missing)?;
    let may_enter = || {
        let may_use_schema = crate::spi::read_one::<bool>(
            "SELECT pg_catalog.has_schema_privilege($1::OID, \
             $2::OID, 'USAGE')",
            &[owner.into(), namespace.into()],
        )
        .expect("pg_cubelet: has_schema_privilege failed")
        .unwrap_or(false);
        if may_use_schema {
            return Ok(());
        }

        Err(no_privilege(about(format!(
            "permission denied for schema {}: a build reads the \
             table as the owner of {heap_name} ({who})",
            quoted(&spec.schema)
        )))
        .hint(grant_hint(
            &format_sql("USAGE ON SCHEMA %I", &[&spec.schema]),
            &role,
        )))
    };
    may_enter()?;
    let relid = crate::pg::relation_oid(&spec.table, namespace)
        .ok_or_else(missing)?;
    if relid == heap_id {
        return Err(invalid(about(format!(
            "{name} is the indexed table itself: its rows are \
             the default sample, and as queries each would find \
             itself"
        )))
        .hint(
            "Name a table of queries that are not rows of the \
             indexed table.",
        ));
    }
    let kind = crate::pg::relation_kind(relid);
    if kind == 'f' {
        return Err(SqlError::new(
            PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
            about(format!(
                "{name} is a foreign table: a foreign server \
                 that does not answer would stall the build"
            )),
        )
        .hint(
            "Copy the queries into a local table or a materialized \
             view.",
        ));
    }
    if !"rpvm".contains(kind) {
        return Err(SqlError::new(
            PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
            about(format!("{name} is not a table or view")),
        )
        .hint(
            "Name a table or a materialized view that holds the \
             queries.",
        ));
    }
    let rows = crate::spi::read_one::<f32>(
        r#"
            SELECT (
                SELECT c.reltuples
                FROM pg_catalog.pg_class AS c
                WHERE
                    c.oid = $1::OID
            )
        "#,
        &[relid.into()],
    )
    .expect("pg_cubelet: reltuples query failed")
    // Dropped since its name was looked up.
    .ok_or_else(missing)?;
    let too_big = |rows: &str| {
        invalid(about(format!(
            "table {name} has {rows} rows: drawing the queries \
             sorts all of them, and a few hundred are enough"
        )))
        .hint(
            "Name a table or a materialized view of at most \
             100,000 queries.",
        )
    };
    if rows > MAX_ROWS {
        return Err(too_big(&format!("about {rows:.0}")));
    }
    let columns = columns_of(relid, indexed_type);
    let ty = crate::pg::type_name(indexed_type)
        .unwrap_or_else(|| "vector".to_string());
    let column = choose_column(
        &name,
        &columns,
        spec.column.as_deref(),
        &ty,
        dim,
        quoted,
    )?;
    let may_read = |column: &Column| {
        let may_select = crate::spi::read_one::<bool>(
            "SELECT pg_catalog.has_column_privilege($1::OID, \
             $2::OID, $3::SMALLINT, 'SELECT')",
            // By its place, by which a scan reads it.
            &[owner.into(), relid.into(), column.attnum.into()],
        )
        .expect("pg_cubelet: has_column_privilege failed")
        .unwrap_or(false);
        if may_select {
            return Ok(());
        }

        Err(no_privilege(about(format!(
            "permission denied for table {name}: a build reads \
             it as the owner of {heap_name} ({who})"
        )))
        .hint(grant_hint(
            &format_sql("SELECT ON %s", &[&name]),
            &role,
        )))
    };
    may_read(column)?;
    // No wait: a refresh that holds the table must not stall a
    // rebuild, which holds the indexed table's lock. The
    // subtransaction's rollback gives the lock back, and the timeout
    // with it.
    crate::spi::read_one::<String>(
        r#"
            SELECT pg_catalog.set_config('lock_timeout',
                (CASE WHEN s.setting::INTEGER = 0
                OR s.setting::INTEGER > $1 THEN $1
                ELSE s.setting::INTEGER END)::TEXT, TRUE)
            FROM pg_catalog.pg_settings AS s
            WHERE
                s.name = 'lock_timeout'
        "#,
        &[LOCK_WAIT_MS.into()],
    )
    .expect("pg_cubelet: setting lock_timeout failed");
    #[cfg(feature = "pg_test")]
    if let Some(before_lock) = TEST_BEFORE_LOCK.get() {
        before_lock();
    }
    if !crate::pg::try_lock_relation(
        relid,
        pg_sys::AccessShareLock as pg_sys::LOCKMODE,
    ) {
        return Err(SqlError::new(
            PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE,
            about(format!(
                "table {name} is locked by another transaction"
            )),
        )
        .hint("Retry once the other transaction has finished."));
    }
    // A table dropped or renamed before the lock was granted is not
    // the one that was checked.
    if crate::pg::relation_oid(&spec.table, namespace) != Some(relid)
    {
        return Err(missing());
    }
    // The worker's reads, and the index to name in a hint.
    let scanned_for = match purpose {
        Purpose::WorkerTest(index)
        | Purpose::WorkerCalibration(index) => Some(Some(index)),
        Purpose::WorkerRebuild(_) => Some(None),
        Purpose::Create
        | Purpose::Rebuild
        | Purpose::Test(_)
        | Purpose::Recalibrate(_) => None,
    };
    if let Some(index) = scanned_for {
        // Checked again under a snapshot taken after the lock: the
        // one before it may miss DDL committed since.
        return crate::pg::with_latest_snapshot(|| {
            may_enter()?;
            may_be_scanned(relid, &name, index)?;
            let columns = columns_of(relid, indexed_type);
            let column = choose_column(
                &name,
                &columns,
                spec.column.as_deref(),
                &ty,
                dim,
                quoted,
            )?;
            may_read(column)?;
            let vectors = scan(
                relid,
                &name,
                column,
                indexed_type,
                dim,
                seed,
                limit,
            )?
            .ok_or_else(|| {
                too_big(&format!("more than {MAX_ROWS:.0}"))
            })?;

            enough(name.clone(), &column.name, vectors)
        });
    }
    // The snapshot above predates the lock: it misses queries loaded
    // or refreshed since, where a new one sees them.
    crate::pg::with_new_snapshot(|| {
        // The estimate above is a fast refusal, not a pass: it is
        // stale after a load or absent for a view.
        if count_past_cap(spec, &column.name) {
            return Err(too_big(&format!("more than {MAX_ROWS:.0}")));
        }

        read(spec, &column.name, indexed_type, dim, seed, limit)
    })
}

/// The most a table of queries may take for [`scan`] to read it, as
/// NULLs and dead rows, which [`MAX_ROWS`] does not count, cost it
/// too: about a page for each of [`MAX_ROWS`] rows. Out-of-line
/// values come on top, but only of the index's dimension.
const MAX_SCANNED_BYTES: i64 = 800_000_000;

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: runs in [`fetch`] once the table is checked,
    /// before its lock.
    pub(crate) static TEST_BEFORE_LOCK:
        std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: in place of [`MAX_SCANNED_BYTES`].
    pub(crate) static TEST_MAX_BYTES: std::cell::Cell<Option<i64>> =
        const { std::cell::Cell::new(None) };
}

fn max_scanned_bytes() -> i64 {
    #[cfg(feature = "pg_test")]
    if let Some(bytes) = TEST_MAX_BYTES.get() {
        return bytes;
    }

    MAX_SCANNED_BYTES
}

/// Whether [`scan`] may read `relid`, called `name`: a table or a
/// filled materialized view, without row security or children, of
/// no more than [`MAX_SCANNED_BYTES`]. The hint of the first refusal
/// names the tested `index`, if there is one to name.
fn may_be_scanned(
    relid: pg_sys::Oid,
    name: &str,
    index: Option<pg_sys::Oid>,
) -> Result<(), SqlError> {
    let look_up = |client: &SpiClient<'_>| {
        let row = client
            .select(
                r#"
                    SELECT
                        c.relkind IN ('r', 'm')
                        AND NOT c.relrowsecurity
                        AND NOT EXISTS (
                            SELECT 1
                            FROM pg_catalog.pg_inherits AS i
                            WHERE
                                i.inhparent = c.oid
                        ) AS own,
                        c.relispopulated AS filled,
                        pg_catalog.pg_relation_size(c.oid) AS bytes
                    FROM pg_catalog.pg_class AS c
                    WHERE
                        c.oid = $1::OID
                "#,
                None,
                &[relid.into()],
            )
            .expect("pg_cubelet: the queries table's lookup failed")
            .next()?;

        Some((
            crate::spi::col::<bool>(&row, "own"),
            crate::spi::col::<bool>(&row, "filled"),
            // NULL for a relation without storage, a view.
            crate::spi::opt::<i64>(&row, "bytes").unwrap_or(0),
        ))
    };
    let (own, filled, bytes) =
        Spi::connect(look_up).unwrap_or((false, false, 0));
    if !own {
        return Err(SqlError::new(
            PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
            about(format!(
                "{name} is a view, or has row security, \
                 partitions or child tables: reading it may run its \
                 owner's code, which the maintenance worker does not"
            )),
        )
        .hint(format_sql(
            "Create a materialized view of the queries, as the \
             table's owner, and name it: ALTER INDEX %s SET \
             (calibration_queries = '<schema.materialized_view>');",
            &[&index.map_or_else(|| "...".to_string(), index_name)],
        )));
    }
    if !filled {
        return Err(wrong_state(about(format!(
            "materialized view {name} has not been populated"
        )))
        .hint(format_sql(
            "REFRESH MATERIALIZED VIEW %s;",
            &[&name],
        )));
    }
    if bytes > max_scanned_bytes() {
        return Err(invalid(about(format!(
            "table {name} takes {} MB, dead rows and NULLs \
             included: a few hundred queries are enough",
            bytes / 1_000_000
        )))
        .hint(format_sql(
            "Name a materialized view of a sample, or shrink the \
             table: VACUUM FULL %s;",
            &[&name],
        )));
    }

    Ok(())
}

/// [`read`]'s draw without SQL (the worker's), by another
/// hash, so not of the same queries: up to `limit` distinct vectors
/// of `column` of `relid`, which [`may_be_scanned`], those of the
/// least seeded hash of their components. `None` past [`MAX_ROWS`]
/// queries. Every row is checked, where [`read`] checks those drawn.
pub(crate) fn scan(
    relid: pg_sys::Oid,
    name: &str,
    column: &Column,
    indexed_type: pg_sys::Oid,
    dim: u32,
    seed: u64,
    limit: usize,
) -> Result<Option<Vec<Vec<f32>>>, SqlError> {
    let mut least: BTreeMap<u64, Vec<f32>> = BTreeMap::new();
    let mut rows = 0usize;
    let mut rejected = None;
    let each = |vector: Result<Components<'_>, Malformed>| {
        rows += 1;
        // The dimension first: a wrong one can be of 16,000, stored
        // out of line, where no limit counts it.
        let checked = vector
            .map_err(|malformed| {
                let what = format!("a query in {name}");

                bad_data(about(malformed.message(&what))).hint(
                    "Re-embed or delete the row (a materialized \
                         view's in its source, then refresh it).",
                )
            })
            .and_then(|vector| {
                if vector.dim() != dim as usize {
                    return Err(another_dim(
                        name,
                        &column.name,
                        indexed_type,
                        vector.dim(),
                        dim,
                    ));
                }

                Ok(vector.to_vec())
            });
        let vector = match checked {
            Ok(vector) => vector,
            Err(error) => {
                rejected = Some(error);

                return ControlFlow::Break(());
            }
        };
        least.insert(seeded_hash(&vector, seed), vector);
        if least.len() > limit {
            least.pop_last();
        }

        if rows as f32 > MAX_ROWS {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    let scanned = super::heap::scan_vectors(
        relid,
        column.attnum,
        indexed_type,
        each,
    );
    if !scanned {
        return Err(wrong_type(about(format!(
            "column {} of {name} changed type while it was \
             being read",
            quoted(&column.name)
        )))
        .hint("Retry."));
    }
    if let Some(error) = rejected {
        return Err(error);
    }
    if rows as f32 > MAX_ROWS {
        return Ok(None);
    }
    for vector in least.values() {
        check_vector(name, vector, dim as usize)?;
    }

    Ok(Some(least.into_values().collect()))
}

/// The refusal of a table for one row of `got` dimensions, which a
/// build passes over unless it draws it.
fn another_dim(
    name: &str,
    column: &str,
    ty: pg_sys::Oid,
    got: usize,
    dim: u32,
) -> SqlError {
    let namespace = crate::catalog::pgvector_namespace()
        .unwrap_or_else(|_| "public".to_string());
    let ty = crate::pg::type_name(ty)
        .unwrap_or_else(|| "vector".to_string());

    wrong_type(about(format!(
        "a query in {name} has {got} dimensions, the index has \
         {dim}: the maintenance worker reads every row, and one is \
         enough to refuse the table"
    )))
    // The cast makes pgvector's function the exact match, whatever
    // others there are for a domain over the type.
    .hint(format!(
        "Re-embed or delete such rows (a materialized view's in its \
         source, then refresh it). {AS_ITS_OWNER} {}",
        format_sql(
            "SELECT * FROM %s WHERE %I.vector_dims(%I::%I.%I) <> %L;",
            &[&name, &namespace, &column, &namespace, &ty, &dim],
        )
    ))
}

fn seeded_hash(
    vector: &[f32],
    seed: u64,
) -> u64 {
    vector.iter().fold(seed, |hash, x| {
        SplitMix64::new(hash ^ u64::from(x.to_bits())).next_u64()
    })
}

/// `vectors`, distinct ones of `column` of `table`, if they are
/// [`MIN_QUERIES`].
fn enough(
    table: String,
    column: &str,
    vectors: Vec<Vec<f32>>,
) -> Result<Drawn, SqlError> {
    if vectors.len() < MIN_QUERIES {
        return Err(invalid(about(format!(
            "table {table} has {} distinct queries in column {}: \
             calibration needs at least {MIN_QUERIES}",
            vectors.len(),
            quoted(column)
        )))
        .hint(
            "Add a few hundred real queries, embedded with the \
             model of the indexed column.",
        ));
    }

    Ok(Drawn { table, vectors })
}

/// Whether `spec`'s table holds more than [`MAX_ROWS`] queries in
/// `column`, reading no more rows than that.
fn count_past_cap(
    spec: &Spec,
    column: &str,
) -> bool {
    let sql = format_sql(
        r#"
            SELECT pg_catalog.count(*)
            FROM (
                SELECT 1
                FROM %I.%I
                WHERE
                    %I IS NOT NULL
                LIMIT $1
            ) AS s
        "#,
        &[&spec.schema, &spec.table, &column],
    );
    let counted = crate::spi::read_one::<i64>(
        &sql,
        &[(MAX_ROWS as i64 + 1).into()],
    )
    .expect("pg_cubelet: counting calibration_queries failed")
    .unwrap_or(0);

    counted as f32 > MAX_ROWS
}

fn columns_of(
    relid: pg_sys::Oid,
    indexed_type: pg_sys::Oid,
) -> Vec<Column> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        a.attnum,
                        a.attname::TEXT AS name,
                        pg_catalog.format_type(a.atttypid,
                            NULL) AS type_name,
                        a.atttypmod AS typmod,
                        a.atttypid AS type_oid
                    FROM pg_catalog.pg_attribute AS a
                    WHERE
                        a.attrelid = $1::OID
                        AND a.attnum > 0
                        AND NOT a.attisdropped
                    ORDER BY a.attnum
                "#,
                None,
                &[relid.into()],
            )
            .expect("pg_cubelet: column catalog query failed")
            .map(|row| {
                let ty: pg_sys::Oid =
                    crate::spi::col(&row, "type_oid");
                let typmod = crate::spi::col(&row, "typmod");
                let base = crate::pg::base_type(ty);

                Column {
                    attnum: crate::spi::col(&row, "attnum"),
                    name: crate::spi::col(&row, "name"),
                    type_name: crate::spi::col(&row, "type_name"),
                    typmod: crate::pg::base_typmod(ty, typmod),
                    is_vector: base == indexed_type,
                    is_domain: base != ty,
                }
            })
            .collect()
    })
}

/// Up to `limit` distinct queries, drawn by a seeded hash of their
/// text (not by place in the table, so any scan order and table size
/// draws the same ones; equal vectors hash equal and count once),
/// each checked.
fn read(
    spec: &Spec,
    column: &str,
    indexed_type: pg_sys::Oid,
    dim: u32,
    seed: u64,
    limit: usize,
) -> Result<Drawn, SqlError> {
    let half = crate::pg::type_name(indexed_type).as_deref()
        == Some("halfvec");
    let table = format_sql("%I.%I", &[&spec.schema, &spec.table]);
    let sql = format_sql(
        r#"
            SELECT
                d.q,
                d.h
            FROM (
                SELECT DISTINCT ON (s.h)
                    s.q,
                    s.h
                FROM (
                    SELECT
                        %I AS q,
                        pg_catalog.hashtextextended(
                            %I::PG_CATALOG.TEXT, $1) AS h
                    FROM %I.%I
                    WHERE
                        %I IS NOT NULL
                ) AS s
                ORDER BY s.h
            ) AS d
            ORDER BY d.h
            LIMIT $2
        "#,
        &[&column, &column, &spec.schema, &spec.table, &column],
    );
    let mut vectors = Vec::new();
    let mut rejected = None;
    Spi::connect(|client| {
        let mut rows = client
            .select(
                &sql,
                None,
                &[(seed as i64).into(), (limit as i64).into()],
            )
            .expect("pg_cubelet: reading calibration_queries failed");
        // The column was checked before the lock; what the statement
        // returns is what is parsed.
        let returned = rows
            .column_type_oid(1)
            .expect(
                "pg_cubelet: calibration_queries result type \
                 unreadable",
            )
            .value();
        if crate::pg::base_type(returned) != indexed_type {
            rejected = Some(
                wrong_type(about(format!(
                    "column {} of {table} changed type while it \
                     was being read",
                    quoted(column)
                )))
                .hint("Retry."),
            );

            return;
        }
        while rows.next().is_some() {
            let Some(datum) = rows.get_datum_by_ordinal(1).expect(
                "pg_cubelet: reading a calibration query failed",
            ) else {
                continue;
            };
            // SAFETY: a non-NULL value of the indexed column's type,
            // or a domain over it (checked above); `half` says which.
            let vector = match unsafe {
                crate::vector::parse(datum, half)
            } {
                Ok(vector) => vector,
                Err(malformed) => {
                    // Its dimension may match: the draw's own hash
                    // finds it, in a view too.
                    let hash = rows
                        .get::<i64>(2)
                        .expect("pg_cubelet: reading a query's hash")
                        // `hashtextextended` is strict; the value is
                        // not NULL.
                        .expect("pg_cubelet: a query's hash is NULL");
                    rejected = Some(
                        bad_data(about(malformed.message(&format!(
                            "a query in {table}"
                        ))))
                        .hint(format!(
                            "Re-embed or delete the row. \
                             {AS_ITS_OWNER} {}",
                            format_sql(
                                "SELECT * FROM %s WHERE pg_catalog.\
                                 hashtextextended(%I::pg_catalog.\
                                 text, %L) = %L;",
                                &[
                                    &table,
                                    &column,
                                    &(seed as i64),
                                    &hash,
                                ],
                            )
                        )),
                    );

                    return;
                }
            };
            if let Err(error) =
                check_vector(&table, &vector, dim as usize)
            {
                rejected = Some(error);

                return;
            }
            vectors.push(vector);
        }
    });
    if let Some(error) = rejected {
        return Err(error);
    }

    enough(table, column, vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A column's name as it is: `quoted` needs Postgres.
    fn bare(name: &str) -> String {
        name.to_string()
    }

    /// Every component counts, in its place, and so does the seed.
    #[test]
    fn a_query_is_drawn_by_all_of_it() {
        let hash = |v: [f32; 3], seed| seeded_hash(&v, seed);
        let one = hash([1.0, 2.0, 3.0], 7);
        assert_eq!(one, hash([1.0, 2.0, 3.0], 7));
        for (v, seed) in [
            ([1.0, 2.0, 3.0], 8),
            ([2.0, 1.0, 3.0], 7),
            ([1.0, 2.0, 3.5], 7),
            ([1.5, 2.0, 3.0], 7),
        ] {
            assert_ne!(one, hash(v, seed), "{v:?} {seed}");
        }
    }

    fn vector_column(
        name: &str,
        dim: i32,
    ) -> Column {
        Column {
            attnum: 1,
            name: name.into(),
            type_name: "vector".into(),
            typmod: dim,
            is_vector: true,
            is_domain: false,
        }
    }

    fn other_column(
        name: &str,
        type_name: &str,
    ) -> Column {
        Column {
            attnum: 1,
            name: name.into(),
            type_name: type_name.into(),
            typmod: -1,
            is_vector: false,
            is_domain: false,
        }
    }

    #[test]
    fn the_default_column_is_the_one_vector_column_of_the_indexed_dimension()
     {
        let columns = [
            other_column("id", "int8"),
            vector_column("raw", 1536),
            vector_column("embedding", 768),
            vector_column("loose", -1),
        ];
        assert_eq!(
            choose_column(
                "public.q", &columns, None, "vector", 768, bare
            )
            .unwrap()
            .name,
            "embedding"
        );
    }

    /// A domain is found where it is alone, two are ambiguous, and
    /// none stands in the way of a column of the type itself.
    #[test]
    fn a_domain_column_is_the_default_only_without_a_plain_one() {
        let domain = |name| Column {
            type_name: "emb".into(),
            is_domain: true,
            ..vector_column(name, 8)
        };
        let choose = |columns: &[Column]| {
            choose_column(
                "public.q", columns, None, "vector", 8, bare,
            )
            .map(|c| c.name.clone())
            .map_err(|problem| problem.code)
        };

        let mixed =
            [domain("made"), vector_column("plain", 8), domain("b")];
        assert_eq!(choose(&mixed), Ok("plain".to_string()));
        // A plain one of another dimension does not count.
        let alone = [vector_column("plain", 4), domain("made")];
        assert_eq!(choose(&alone), Ok("made".to_string()));
        assert_eq!(
            choose(&[domain("a"), domain("b")]),
            Err(PgSqlErrorCode::ERRCODE_AMBIGUOUS_COLUMN)
        );
    }

    #[test]
    fn two_columns_of_the_dimension_are_ambiguous_and_the_error_names_both()
     {
        let columns = [vector_column("a", 8), vector_column("b", 8)];
        let problem = choose_column(
            "public.q", &columns, None, "vector", 8, bare,
        )
        .unwrap_err();
        assert_eq!(
            problem.code,
            PgSqlErrorCode::ERRCODE_AMBIGUOUS_COLUMN
        );
        assert!(
            problem.message.contains("columns (a, b)"),
            "{problem:?}"
        );
        assert!(
            problem
                .hint
                .as_deref()
                .is_some_and(|hint| hint.contains("public.q(column)"))
        );
        assert_eq!(
            choose_column(
                "public.q",
                &columns,
                Some("b"),
                "vector",
                8,
                bare,
            )
            .unwrap()
            .name,
            "b"
        );
    }

    #[test]
    fn no_default_column_says_which_vector_columns_there_are() {
        let none =
            [other_column("id", "int8"), other_column("q", "text")];
        let problem =
            choose_column("public.q", &none, None, "vector", 8, bare)
                .unwrap_err();
        assert_eq!(
            problem.code,
            PgSqlErrorCode::ERRCODE_UNDEFINED_COLUMN
        );
        assert!(
            problem.message.contains("no vector column"),
            "{problem:?}"
        );

        let wrong = [
            vector_column("embedding", 1536),
            vector_column("loose", -1),
        ];
        let problem = choose_column(
            "public.q", &wrong, None, "vector", 8, bare,
        )
        .unwrap_err();
        assert_eq!(
            problem.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH
        );
        assert!(
            problem.message.contains("vector(8)")
                && problem.message.contains("embedding vector(1536)")
                && problem.message.contains("loose vector"),
            "{problem:?}"
        );
    }

    /// For a `halfvec` index a `vector` column is the wrong type, and
    /// the messages say which is right.
    #[test]
    fn a_halfvec_index_names_halfvec_columns() {
        let columns = [other_column("embedding", "vector")];
        let named = choose_column(
            "public.q",
            &columns,
            Some("embedding"),
            "halfvec",
            8,
            bare,
        )
        .unwrap_err();
        assert!(
            named.message.contains("type vector, not halfvec(8)"),
            "{named:?}"
        );
        let default = choose_column(
            "public.q", &columns, None, "halfvec", 8, bare,
        )
        .unwrap_err();
        assert!(
            default.message.contains("no halfvec column"),
            "{default:?}"
        );
    }

    #[test]
    fn a_type_that_is_only_called_vector_is_not_one() {
        let lookalike = [Column {
            attnum: 1,
            name: "q".into(),
            type_name: "vector".into(),
            typmod: -1,
            is_vector: false,
            is_domain: false,
        }];
        let named = choose_column(
            "public.q",
            &lookalike,
            Some("q"),
            "vector",
            8,
            bare,
        )
        .unwrap_err();
        assert_eq!(
            named.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH
        );
        let default = choose_column(
            "public.q", &lookalike, None, "vector", 8, bare,
        )
        .unwrap_err();
        assert_eq!(
            default.code,
            PgSqlErrorCode::ERRCODE_UNDEFINED_COLUMN
        );
    }

    #[test]
    fn a_named_column_must_exist_be_a_vector_and_fit_the_dimension() {
        let columns = [
            other_column("id", "int8"),
            other_column("arr", "_float4"),
            vector_column("embedding", 8),
            vector_column("big", 1536),
            vector_column("loose", -1),
        ];
        let pick = |name: &str| {
            choose_column(
                "public.q",
                &columns,
                Some(name),
                "vector",
                8,
                bare,
            )
        };
        assert_eq!(pick("embedding").unwrap().name, "embedding");
        assert_eq!(pick("loose").unwrap().name, "loose");

        let missing = pick("nope").unwrap_err();
        assert_eq!(
            missing.code,
            PgSqlErrorCode::ERRCODE_UNDEFINED_COLUMN
        );
        assert!(
            missing.message.contains("no column nope"),
            "{missing:?}"
        );

        let wrong_type = pick("arr").unwrap_err();
        assert_eq!(
            wrong_type.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH
        );
        assert!(
            wrong_type.message.contains("_float4"),
            "{wrong_type:?}"
        );

        let wrong_dim = pick("big").unwrap_err();
        assert_eq!(
            wrong_dim.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH
        );
        assert!(
            wrong_dim.message.contains("vector(1536)")
                && wrong_dim.message.contains("vector(8)"),
            "{wrong_dim:?}"
        );
    }

    #[test]
    fn a_query_must_have_the_dimension_and_finite_components() {
        assert!(
            check_vector("public.q", &[0.0, -1.5, 3.0e30], 3).is_ok()
        );

        let short =
            check_vector("public.q", &[1.0, 2.0], 3).unwrap_err();
        assert_eq!(
            short.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH
        );
        assert!(
            short.message.contains("2 dimensions")
                && short.message.contains("3"),
            "{short:?}"
        );

        for (value, name) in [
            (f32::NAN, "NaN"),
            (f32::INFINITY, "Infinity"),
            (f32::NEG_INFINITY, "Infinity"),
        ] {
            let bad = check_vector("public.q", &[1.0, value, 2.0], 3)
                .unwrap_err();
            assert_eq!(
                bad.code,
                PgSqlErrorCode::ERRCODE_DATA_EXCEPTION
            );
            assert!(
                bad.message.contains(name)
                    && bad.message.contains("component 2"),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn the_floor_is_the_row_samples() {
        assert_eq!(MIN_QUERIES, 50);
    }
}
