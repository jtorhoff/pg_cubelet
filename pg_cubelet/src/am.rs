//! `pg_cubelet` the access method: `CREATE INDEX ... USING cubelet
//! (col vector_cosine_ops[, filter_column])` builds a native RaBitQ
//! index (`local::*`) that serves `ORDER BY col <=> $1 LIMIT k`
//! plans, filtered by equality on the optional second key column.

use std::ffi::c_void;

use pgrx::{
    PgBox, PgMemoryContexts,
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    prelude::*,
    spi::{Spi, quote_identifier, quote_qualified_identifier},
};

use crate::local::metapage::{self, MetaPage};
use crate::{
    catalog,
    errors::{self, SqlError},
};

/// `SHOW cubelet.am_enabled`'s default — the AM planner-visibility
/// kill switch: when off, [`amcostestimate`] reports
/// [`pg_sys::disable_cost`] so the planner never picks a
/// `pg_cubelet`-AM index.
static AM_ENABLED: GucSetting<bool> = GucSetting::<bool>::new(true);

/// `cubelet.iterative_scan`: keep fetching past the first batch (the
/// next lists, `local::scan`) while the executor wants more rows.
/// `strict_order` drops rows that would arrive out of distance
/// order (so it may return fewer rows), `relaxed_order` keeps them.
/// `auto` (the boot value) returns `off`'s first batch and goes on as
/// `relaxed_order` only if the executor asks for more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PostgresGucEnum)]
pub(crate) enum IterativeScan {
    #[name = c"auto"]
    Auto,
    #[name = c"off"]
    Off,
    #[name = c"relaxed_order"]
    RelaxedOrder,
    #[name = c"strict_order"]
    StrictOrder,
}
static ITERATIVE_SCAN: GucSetting<IterativeScan> =
    GucSetting::<IterativeScan>::new(IterativeScan::Auto);

/// `SHOW cubelet.max_scan_tuples`'s default — the most exact-rescored
/// rows an iterative scan fetches before it ends quietly (see
/// `local::scan`).
static MAX_SCAN_TUPLES: GucSetting<i32> =
    GucSetting::<i32>::new(20_000);

pub(crate) fn iterative_scan() -> IterativeScan {
    ITERATIVE_SCAN.get()
}

/// `cubelet.max_scan_tuples`, always >= 1.
pub(crate) fn max_scan_tuples() -> u64 {
    MAX_SCAN_TUPLES.get() as u64
}

/// Registers this module's GUCs — called from the crate's `_PG_init`.
pub(crate) fn init_gucs() {
    GucRegistry::define_bool_guc(
        c"cubelet.am_enabled",
        c"Whether the planner may pick a pg_cubelet access-method \
          index. When off, amcostestimate reports disable_cost so \
          plans always fall back to a seqscan.",
        c"",
        &AM_ENABLED,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_enum_guc(
        c"cubelet.iterative_scan",
        c"Whether a pg_cubelet index scan keeps fetching past its \
          first batch while the executor still wants rows: auto \
          (returns off's first batch with the early stop and then \
          goes on as relaxed_order), off (one batch), relaxed_order \
          (ordered per batch) or strict_order (ordered, but may \
          return fewer rows).",
        c"Prefer relaxed_order and re-sort its few rows in a CTE for \
          exact order: strict_order drops every row closer than the \
          last one it returned and can rescore up to max_scan_tuples \
          rows for a handful of results.",
        &ITERATIVE_SCAN,
        GucContext::Userset,
        GucFlags::default(),
    );
    GucRegistry::define_int_guc(
        c"cubelet.max_scan_tuples",
        c"Exact-rescored rows an iterative pg_cubelet index scan may \
          fetch before it ends quietly: the first batch is never \
          cut, a later slice is cut to what the cap leaves.",
        c"",
        &MAX_SCAN_TUPLES,
        1,
        i32::MAX,
        GucContext::Userset,
        GucFlags::default(),
    );

    crate::local::options::init();
    crate::local::scan::init_gucs();
}

// ---------------------------------------------------------------------------
// Handler + DDL
// ---------------------------------------------------------------------------

// The handler takes a bare `internal` argument pgrx can't derive SQL
// for, so its CREATE FUNCTION/CREATE ACCESS METHOD text is supplied
// verbatim; the function is declared directly under the
// `pg_cubelet` schema (no `#[pg_schema]` nesting needed — that's a
// Rust-side convenience for auto-qualifying `#[pg_extern]`s, not a
// requirement here).
#[pg_extern(
    sql = r#"
CREATE FUNCTION cubelet._am_handler(internal) RETURNS index_am_handler
PARALLEL SAFE IMMUTABLE STRICT LANGUAGE c AS 'MODULE_PATHNAME',
    '@FUNCTION_NAME@';
CREATE ACCESS METHOD cubelet TYPE INDEX HANDLER cubelet._am_handler;
"#,
    requires = [cubelet]
)]
fn am_handler(
    _fcinfo: pg_sys::FunctionCallInfo
) -> PgBox<pg_sys::IndexAmRoutine> {
    let mut r = unsafe {
        PgBox::<pg_sys::IndexAmRoutine>::alloc_node(
            pg_sys::NodeTag::T_IndexAmRoutine,
        )
    };

    // Flags: `amcanorderbyop` + `amoptionalkey` is what lets a bare
    // `ORDER BY col <=> $1 LIMIT k` (no WHERE at all) pick this AM
    // up, first try. `amcanmulticol = true`: the composite filter key
    // — `CREATE INDEX ... USING cubelet (embedding <opclass>,
    // tenant_id)`; `ambuild` validates the shape (vector column
    // first, at most ONE filter column, of a supported type).
    // `amstrategies` stays 0 ("flexible" per the AM docs); the filter
    // opclasses in [`install_opclasses`] define strategy 1 =
    // equality, the only search strategy the AM understands.
    r.amstrategies = 0;
    r.amsupport = 0;
    r.amoptsprocnum = 0;
    r.amcanorder = false;
    r.amcanorderbyop = true;
    r.amcanbackward = false;
    r.amcanunique = false;
    r.amcanmulticol = true;
    r.amoptionalkey = true;
    r.amsearcharray = false;
    r.amsearchnulls = false;
    r.amstorage = false;
    r.amclusterable = false;
    r.ampredlocks = false;
    r.amcanparallel = false;
    r.amcanbuildparallel = false;
    r.amcaninclude = false;
    r.amusemaintenanceworkmem = false;
    r.amsummarizing = false;
    r.amparallelvacuumoptions = 0;
    r.amkeytype = pg_sys::InvalidOid;

    r.ambuild = Some(ambuild);
    r.ambuildempty = Some(ambuildempty);
    r.aminsert = Some(aminsert);
    r.aminsertcleanup = None;
    r.ambulkdelete = Some(ambulkdelete);
    r.amvacuumcleanup = Some(amvacuumcleanup);
    r.amcanreturn = None; // no index-only scans
    r.amcostestimate = Some(amcostestimate);
    r.amoptions = Some(amoptions);
    r.amproperty = None;
    r.ambuildphasename = None;
    r.amvalidate = Some(amvalidate);
    r.amadjustmembers = None;
    r.ambeginscan = Some(ambeginscan);
    r.amrescan = Some(amrescan);
    r.amgettuple = Some(amgettuple);
    r.amgetbitmap = None; // no bitmap scans
    r.amendscan = Some(amendscan);
    r.ammarkpos = None;
    r.amrestrpos = None;
    r.amestimateparallelscan = None;
    r.aminitparallelscan = None;
    r.amparallelrescan = None;

    r.into_pg_boxed()
}

/// Creates the AM-scoped `vector_{cosine,l2,ip}_ops` opclasses, plus
/// the DEFAULT equality opclasses for the one optional FILTER key
/// column a composite `USING cubelet (embedding <opclass>,
/// tenant_id)` index carries: `int2_ops`/`int4_ops`/`int8_ops` (one
/// shared `integer_ops` operator family, with the six cross-type `=`
/// operators added loose — btree's own pattern — so `int8col = 5` (an
/// `int4` literal) still matches an index qual) and `text_ops`
/// (`varchar` columns resolve to it too, via binary coercibility,
/// exactly as they do to btree's `text_ops`). All are DEFAULT
/// for their types under this AM, so the filter column needs no
/// explicit opclass in the `CREATE INDEX`. Strategy 1 = equality is
/// the only member — range strategies are out of scope and the scan
/// errors loudly on any other strategy number reaching it.
///
/// The vector opclasses' `FOR TYPE`/operator references must be
/// schema-qualified with wherever pgvector is actually installed
/// (`catalog::pgvector_namespace`) — unknown until install time, so
/// this runs as a plain SQL statement invoked from `extension_sql!`
/// (below) rather than being baked into a static DDL string.
///
/// Schema-qualified via custom `sql` (like [`am_handler`]) rather
/// than nesting inside the `pg_cubelet` `#[pg_schema] mod {}` in
/// `lib.rs`: that attribute only applies to an inline `mod {}`
/// physically present at its declaration site (a rustc limitation —
/// see the `pg_cubelet` module's own rustdoc), which this file, being
/// its own module, isn't.
///
/// `CREATE EXTENSION pg_cubelet` does not require pgvector (the
/// control file names no dependency), and this
/// `extension_sql!`-invoked call runs unconditionally during it, so a
/// missing pgvector degrades to a `WARNING` and a no-op (skipping
/// opclass creation), never an `ERROR` — otherwise installing
/// `pg_cubelet` before `vector` would become impossible. The remedy
/// (`CREATE EXTENSION vector; SELECT cubelet._install_opclasses();`)
/// is repeatable on demand once vector is installed, and an event
/// trigger runs it when `vector` is created after pg_cubelet (the
/// order `pg_restore` creates them in). Only what is missing is
/// created, so a second call is a no-op. What a call creates outside
/// the extension's own script joins the extension: a dump leaves it
/// out and a restore creates it again.
#[pg_extern(
    sql = "CREATE FUNCTION cubelet._install_opclasses() RETURNS void \
           LANGUAGE c AS 'MODULE_PATHNAME', '@FUNCTION_NAME@';",
    requires = [cubelet, am_handler]
)]
fn install_opclasses() {
    let mut made: Vec<&str> = Vec::new();
    let Ok(ns) = catalog::pgvector_namespace() else {
        warning!(
            "pg_cubelet: pgvector is not installed — the pg_cubelet \
             access method's opclasses were not created; once it \
             is, run CREATE EXTENSION vector; SELECT \
             cubelet._install_opclasses(); before CREATE INDEX ... \
             USING cubelet"
        );
        return;
    };
    let vector_type =
        quote_qualified_identifier(ns.as_str(), "vector");
    let ns_ident = quote_identifier(&ns);

    for (opclass, op) in [
        ("vector_cosine_ops", "<=>"),
        ("vector_l2_ops", "<->"),
        ("vector_ip_ops", "<#>"),
    ] {
        if opclass_exists(opclass) {
            continue;
        }
        Spi::run(&format!(
            "CREATE OPERATOR CLASS {opclass} FOR TYPE {vector_type} \
             USING cubelet AS OPERATOR 1 {ns_ident}.{op} \
             ({vector_type}, {vector_type}) FOR ORDER BY float_ops"
        ))
        .unwrap_or_else(|e| {
            // internal
            error!(
                "pg_cubelet: failed to create operator class \
                 {opclass}: {e}"
            )
        });
        made.push(opclass);
    }

    // Filter-column opclasses — pg_catalog types/operators only, no
    // pgvector qualification needed. One family for the three int
    // widths so the cross-type `=` operators below are usable as
    // index quals.
    let new_family = !opfamily_exists("integer_ops");
    if new_family {
        Spi::run("CREATE OPERATOR FAMILY integer_ops USING cubelet")
            .unwrap_or_else(|e| {
                // internal
                error!(
                    "pg_cubelet: failed to create operator family \
                     integer_ops: {e}"
                )
            });
        made.push("integer_ops");
    }
    for (opclass, ty) in [
        ("int2_ops", "int2"),
        ("int4_ops", "int4"),
        ("int8_ops", "int8"),
    ] {
        if opclass_exists(opclass) {
            continue;
        }
        Spi::run(&format!(
            "CREATE OPERATOR CLASS {opclass} DEFAULT FOR TYPE {ty} \
             USING cubelet FAMILY integer_ops AS OPERATOR 1 = \
             ({ty}, {ty})"
        ))
        .unwrap_or_else(|e| {
            // internal
            error!(
                "pg_cubelet: failed to create operator class \
                 {opclass}: {e}"
            )
        });
        made.push(opclass);
    }
    if new_family {
        Spi::run(
            "ALTER OPERATOR FAMILY integer_ops USING cubelet ADD \
             OPERATOR 1 = (int2, int4), OPERATOR 1 = (int2, int8), \
             OPERATOR 1 = (int4, int2), OPERATOR 1 = (int4, int8), \
             OPERATOR 1 = (int8, int2), OPERATOR 1 = (int8, int4)",
        )
        .unwrap_or_else(|e| {
            // internal
            error!(
                "pg_cubelet: failed to add cross-type integer \
                 operators: {e}"
            )
        });
    }
    if !opclass_exists("text_ops") {
        Spi::run(
            "CREATE OPERATOR CLASS text_ops DEFAULT FOR TYPE text \
             USING cubelet AS OPERATOR 1 = (text, text)",
        )
        .unwrap_or_else(|e| {
            // internal
            error!(
                "pg_cubelet: failed to create operator class \
                 text_ops: {e}"
            )
        });
        made.push("text_ops");
    }
    join_extension(&made);
}

fn opclass_exists(name: &str) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    pg_catalog.pg_opclass AS c
                JOIN
                    pg_catalog.pg_am AS a
                    ON a.oid = c.opcmethod
                WHERE
                    a.amname = 'cubelet'
                    AND c.opcname = $1
                    AND pg_catalog.pg_opclass_is_visible(c.oid)
            )
        "#,
        &[name.into()],
    )
    .expect("pg_cubelet: operator class lookup failed")
    .unwrap_or(false)
}

fn opfamily_exists(name: &str) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    pg_catalog.pg_opfamily AS f
                JOIN
                    pg_catalog.pg_am AS a
                    ON a.oid = f.opfmethod
                WHERE
                    a.amname = 'cubelet'
                    AND f.opfname = $1
                    AND pg_catalog.pg_opfamily_is_visible(f.oid)
            )
        "#,
        &[name.into()],
    )
    .expect("pg_cubelet: operator family lookup failed")
    .unwrap_or(false)
}

/// Makes the operator classes and families named `names` members of
/// the extension. The extension's own script does that for what it
/// creates; a call from anywhere else (the event trigger, the remedy
/// by hand) has to, or a dump would carry them and a restore would
/// meet them twice.
fn join_extension(names: &[&str]) {
    if names.is_empty() || crate::pg::creating_extension() {
        return;
    }
    let names: Vec<String> =
        names.iter().map(|name| name.to_string()).collect();
    let loose: Vec<(String, String, String)> = Spi::connect(
        |client| {
            client
                .select(
                    r#"
                        SELECT
                            'OPERATOR CLASS' AS kind,
                            n.nspname::TEXT AS schema,
                            c.opcname::TEXT AS name
                        FROM
                            pg_catalog.pg_opclass AS c
                        JOIN
                            pg_catalog.pg_am AS a
                            ON a.oid = c.opcmethod
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = c.opcnamespace
                        WHERE
                            a.amname = 'cubelet'
                            AND c.opcname = ANY ($1)
                            AND pg_catalog.pg_opclass_is_visible(
                                c.oid)
                            AND NOT EXISTS (
                                    SELECT 1
                                    FROM pg_catalog.pg_depend AS d
                                    WHERE
                                        d.classid =
                                        'pg_catalog.pg_opclass'::REGCLASS
                                        AND d.objid = c.oid
                                        AND d.deptype = 'e'
                                )
                        UNION ALL
                        SELECT
                            'OPERATOR FAMILY',
                            n.nspname::TEXT,
                            f.opfname::TEXT
                        FROM
                            pg_catalog.pg_opfamily AS f
                        JOIN
                            pg_catalog.pg_am AS a
                            ON a.oid = f.opfmethod
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = f.opfnamespace
                        WHERE
                            a.amname = 'cubelet'
                            AND f.opfname = ANY ($1)
                            AND pg_catalog.pg_opfamily_is_visible(
                                f.oid)
                            AND NOT EXISTS (
                                    SELECT 1
                                    FROM pg_catalog.pg_depend AS d
                                    WHERE
                                        d.classid =
                                        'pg_catalog.pg_opfamily'::REGCLASS
                                        AND d.objid = f.oid
                                        AND d.deptype = 'e'
                                )
                    "#,
                    None,
                    &[names.into()],
                )
                .expect(
                    "pg_cubelet: operator class membership query \
                     failed",
                )
                .map(|row| {
                    let text = |column: &str| {
                        row.get_by_name::<String, _>(column)
                            .expect(
                                "pg_cubelet: operator class \
                                 membership column",
                            )
                            .expect(
                                "pg_cubelet: operator class \
                                 membership column is NOT NULL",
                            )
                    };
                    (text("kind"), text("schema"), text("name"))
                })
                .collect()
        },
    );
    for (kind, schema, name) in loose {
        let object = quote_qualified_identifier(&schema, &name);
        Spi::run(&format!(
            "ALTER EXTENSION pg_cubelet ADD {kind} {object} USING \
             cubelet"
        ))
        .unwrap_or_else(|e| {
            // internal
            error!(
                "pg_cubelet: failed to add {kind} {object} to the \
                 extension: {e}"
            )
        });
    }
}

// An event trigger runs the opclass installation when `vector` is
// created after pg_cubelet, the order `pg_restore` uses (extensions
// in name order): the dump leaves the opclasses out (they
// are extension members) and the restore of an index that names one
// fails without them. `SECURITY DEFINER` because `CREATE EXTENSION
// vector` is open to a database owner and `CREATE OPERATOR CLASS` is
// not; a failure is a WARNING, never a failed `CREATE EXTENSION
// vector`. The opclasses go where `CREATE EXTENSION pg_cubelet` put
// them: its own schema.
extension_sql!(
    r#"
        CREATE FUNCTION cubelet._on_create_vector ()
            RETURNS event_trigger
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = pg_catalog, pg_temp
            AS $$
        DECLARE
            v_schema text;
        BEGIN
            IF NOT EXISTS (
                SELECT
                    1
                FROM
                    pg_event_trigger_ddl_commands ()
                WHERE
                    command_tag = 'CREATE EXTENSION'
                    AND object_identity = 'vector') THEN
                RETURN;
            END IF;
            SELECT
                n.nspname
            INTO
                v_schema
            FROM
                pg_extension e
                JOIN pg_namespace n ON n.oid = e.extnamespace
            WHERE
                e.extname = 'pg_cubelet';
            PERFORM
                set_config('search_path', quote_ident(v_schema) ||
                    ', pg_temp', TRUE);
            BEGIN
                PERFORM
                    cubelet._install_opclasses ();
            EXCEPTION
                WHEN OTHERS THEN
                    RAISE WARNING
                        'pg_cubelet: could not create the access '
                        'method opclasses (%) - run SELECT '
                        'cubelet._install_opclasses() as a superuser',
                        SQLERRM;
            END;
        END;

        $$;

        REVOKE EXECUTE ON FUNCTION cubelet._on_create_vector () FROM
            PUBLIC;

        CREATE EVENT TRIGGER pg_cubelet_on_create_vector ON
            ddl_command_end
            WHEN TAG IN ('CREATE EXTENSION')
                EXECUTE FUNCTION cubelet._on_create_vector ();
    "#,
    name = "pg_cubelet_am_create_vector",
    requires = [cubelet, install_opclasses],
);

extension_sql!(
    "SELECT cubelet._install_opclasses();",
    name = "pg_cubelet_am_opclasses",
    requires = [cubelet, am_handler, install_opclasses],
);

// ---------------------------------------------------------------------------
// pgvector `vector` datum <-> Vec<f32>
// ---------------------------------------------------------------------------

/// Parses a pgvector `vector` datum: varlena header (4B), int16 dim,
/// int16 unused, then `dim` `f32`s.
pub(crate) unsafe fn parse_vector(d: pg_sys::Datum) -> Vec<f32> {
    unsafe {
        let v = pg_sys::pg_detoast_datum(
            d.cast_mut_ptr::<pg_sys::varlena>(),
        );
        let base = v as *const u8;
        let dim = *(base.add(4) as *const i16) as usize;
        let data = base.add(8) as *const f32;
        (0..dim).map(|i| *data.add(i)).collect()
    }
}

// ---------------------------------------------------------------------------
// ambuild / ambuildempty
// ---------------------------------------------------------------------------

/// Maps the exact opclass a `CREATE INDEX ... USING cubelet (col
/// <opclass>)` statement named to a metric
/// (`catalog::index_first_opclass_name`).
fn metric_for_opclass(opclass: &str) -> crate::local::metric::Metric {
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
    crate::local::metric::Metric::from_opclass_metric(metric)
}

/// Rejects a text/varchar filter column whose collation is
/// nondeterministic (`is_deterministic = false`, from
/// `pg_sys::get_collation_isdeterministic`) — see the call site in
/// [`ambuild`] for why. Split out as a plain, pg_sys-free function so
/// a `#[pg_test]` can drive both outcomes directly with a synthetic
/// bool: this machine's Postgres build is configured `--without-icu`
/// (`pg_config --configure`), and nondeterministic collations are an
/// ICU-only feature (confirmed by hand: `CREATE COLLATION ...
/// (provider = libc, deterministic = false)` raises "nondeterministic
/// collations not supported with this provider" on this build) — so
/// no real nondeterministic collation can be created here to exercise
/// `get_collation_isdeterministic` end to end. The DDL-time code path
/// that calls this (`ambuild`) is instead covered end to end for the
/// deterministic (default-collation) case, which every existing
/// text-filter test already exercises.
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
unsafe fn validate_filter_column(
    heap: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
    columns: &[catalog::ColumnCatalog],
    display: &str,
) -> Option<crate::local::build::FilterSpec> {
    unsafe {
        if (*index_info).ii_NumIndexKeyAttrs != 2 {
            return None;
        }
        let f_attnum = (*index_info).ii_IndexAttrNumbers[1];
        if f_attnum <= 0 {
            errors::unsupported(
                "pg_cubelet: a pg_cubelet filter column must be a \
                 plain column, not an expression",
            )
            .hint("index a plain column, not an expression")
            .raise();
        }
        let fcol = columns
            .iter()
            .find(|c| c.attnum == f_attnum)
            .unwrap_or_else(|| {
                // internal
                error!(
                    "pg_cubelet: filter column not found on \
                     {display}"
                )
            });
        let kind = match fcol.type_name.as_str() {
            "int2" => metapage::FilterKind::Int2,
            "int4" => metapage::FilterKind::Int4,
            "int8" => metapage::FilterKind::Int8,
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
                let tupdesc = (*heap).rd_att;
                let atts = tupdesc_attrs(tupdesc);
                let attcollation =
                    atts[(f_attnum - 1) as usize].attcollation;
                let is_deterministic =
                    pg_sys::get_collation_isdeterministic(
                        attcollation,
                    );
                reject_nondeterministic_filter_collation(
                    is_deterministic,
                    &fcol.name,
                    display,
                );
                metapage::FilterKind::Text
            }
            other => SqlError::new(
                PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
                format!(
                    "pg_cubelet: filter column \"{}\" of {display} \
                     has type {other}",
                    fcol.name
                ),
            )
            .hint(
                "a pg_cubelet filter column must be smallint, \
                 integer, bigint, text, or varchar",
            )
            .raise(),
        };
        Some(crate::local::build::FilterSpec {
            heap_attnum: f_attnum,
            kind,
        })
    }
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
    (dim > crate::local::cost::TOAST_DIM_THRESHOLD as usize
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

/// Builds a native index (`local::build::ambuild_local`) after
/// checking the shape `CREATE INDEX` asked for: one vector column of
/// declared dimension, then at most one filter column.
#[pg_guard]
unsafe extern "C-unwind" fn ambuild(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
) -> *mut pg_sys::IndexBuildResult {
    unsafe {
        let heap_relid = (*heap).rd_id;
        let index_relid = (*index).rd_id;

        // Composite-key shape: one vector column, then AT MOST one
        // filter column (`amcanmulticol`). `ii_NumIndexAttrs` equals
        // `ii_NumIndexKeyAttrs` here (`amcaninclude = false` rejects
        // INCLUDE columns before ambuild ever runs).
        let n_key_atts = (*index_info).ii_NumIndexKeyAttrs;
        if !(1..=2).contains(&n_key_atts) {
            errors::invalid(format!(
                "pg_cubelet: the pg_cubelet access method supports \
                 one vector column plus at most one filter column, \
                 got {n_key_atts} columns"
            ))
            .hint(
                "CREATE INDEX ... USING cubelet (embedding \
                 <opclass>[, filter_column])",
            )
            .raise();
        }
        let attnum = (*index_info).ii_IndexAttrNumbers[0];
        if attnum <= 0 {
            errors::unsupported(
                "pg_cubelet: the pg_cubelet access method only \
                 supports a plain indexed column, not an expression",
            )
            .hint("index a plain column, not an expression")
            .raise();
        }
        // Partial indexes: `ii_Predicate` is never evaluated — the
        // build and `aminsert` index every row regardless of
        // any `WHERE` clause — so a `CREATE INDEX ... WHERE
        // ...` would silently behave as a full index while
        // looking like a partial one. Rejected at DDL time.
        if !(*index_info).ii_Predicate.is_null() {
            errors::unsupported(
                "pg_cubelet: partial indexes (CREATE INDEX ... \
                 WHERE ...) are not supported by the pg_cubelet \
                 access method",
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
                    "pg_cubelet: could not resolve the indexed \
                     table's name"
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
                    "pg_cubelet: indexed column not found on \
                     {display}"
                )
            });
        if column.type_name != "vector" {
            // The column-order hint only when the vector column is
            // the second one; a domain over vector, say,
            // is first and gets the general hint.
            let second_is_vector = n_key_atts == 2 && {
                let second = (*index_info).ii_IndexAttrNumbers[1];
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
                    "pg_cubelet: column \"{}\" of {display} has \
                     type {}, not vector",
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
                    "pg_cubelet: could not resolve {display}'s \
                     operator class"
                )
            });
        let metric = metric_for_opclass(&opclass);

        // `CREATE INDEX CONCURRENTLY`/`REINDEX ... CONCURRENTLY`
        // stays rejected — see `local::vacuum`'s module docstring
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
        if (*index_info).ii_Concurrent {
            errors::unsupported(
                "pg_cubelet: CREATE INDEX CONCURRENTLY / REINDEX \
                 CONCURRENTLY is not supported for a pg_cubelet \
                 index",
            )
            .hint("use a plain CREATE INDEX/REINDEX instead")
            .raise();
        }
        // The optional filter key column: validated at DDL time.
        let filter = validate_filter_column(
            heap, index_info, &columns, &display,
        );
        notice_if_plain_storage_would_help(
            heap_relid,
            &schema,
            &table,
            &column.name,
            dimension as usize,
        );
        let opts = crate::local::options::effective(
            crate::local::buffer::Index::from_raw(index),
        );
        let (heap_tuples, index_tuples) =
            crate::local::build::ambuild_local(
                heap,
                index,
                index_info,
                attnum,
                dimension as u32,
                metric,
                &opts,
                filter,
            );
        let res = pg_sys::palloc0(std::mem::size_of::<
            pg_sys::IndexBuildResult,
        >()) as *mut pg_sys::IndexBuildResult;
        (*res).heap_tuples = heap_tuples;
        (*res).index_tuples = index_tuples;
        res
    }
}

/// Postgres calls `ambuildempty` only for `UNLOGGED` indexes, to
/// populate their `INIT_FORKNUM` (which it copies over `MAIN_FORKNUM`
/// to reset the index after a crash restart) — `index.c`'s
/// `index_build` already `smgrcreate`s/`log_smgrcreate`s that fork
/// before calling this, exactly mirroring how it drives `ambuild`'s
/// own `MAIN_FORKNUM` write. Writing to `MAIN_FORKNUM` here (as this
/// used to, unconditionally) would leave an unlogged pg_cubelet-AM
/// index with an empty `INIT_FORKNUM`, so `CREATE INDEX` itself would
/// look fine but the index would silently revert to zero pages on the
/// next crash restart. Matches contrib/bloom's own `blbuildempty` ->
/// `BloomInitMetapage(index, INIT_FORKNUM)`.
///
/// Goes through [`metapage::write_init_fork_direct`], **never**
/// [`metapage::write`] — that function's own docstring is the
/// fix for a real bug this used to have: routing this write through
/// `GenericXLog` (as `write` does, for `MAIN_FORKNUM`) silently drops
/// its WAL record for exactly the unlogged relations `ambuildempty`
/// exists to serve, which corrupts every such index across the very
/// first crash after it's created.
#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    unsafe {
        // Mirrors whatever `ambuild` just wrote to `MAIN_FORKNUM`
        // (mode, metric, dimension, heap attnum — and the filter
        // column's identity: the reset image must remember WHICH
        // column filters this index even though, being flat, it
        // stores no per-record data) but reset to empty — an unlogged
        // relation's `INIT_FORKNUM` is what a crash restart copies
        // back over `MAIN_FORKNUM`, so it only needs to look like "
        // freshly built, empty", never to carry real cluster/list
        // data of its own.
        let meta = metapage::read(
            crate::local::buffer::Index::from_raw(index),
        );
        metapage::write_init_fork_direct(
            index,
            &MetaPage {
                is_flat: true, // reset to the trivial empty state
                n_lists: 0,
                rescore_multiplier: 0,
                calib_nprobe: 0,
                calib_pool: 0,
                calib_samples: 0,
                calib_reached: false,
                calib_recall: 0.0,
                calib_queries: metapage::QueriesSource::Rows,
                target_recall: 0.0,
                total_vectors: 0,
                seed: 0,
                centroid_dir_start: metapage::INVALID_BLOCK,
                stats_start: metapage::INVALID_BLOCK,
                inserted_since_build: 0,
                ..meta
            },
        );
    }
}

// ---------------------------------------------------------------------------
// aminsert
// ---------------------------------------------------------------------------

/// Appends the tuple to the index's own pages —
/// `local::insert::aminsert_local` (nearest-centroid append for a
/// clustered index; counter-only for the flat bootstrap, whose scan
/// path reads the heap directly). A `NULL` vector is a no-op: there
/// is no index record for this TID to store or, later, to delete —
/// matching the build's own NULL handling.
#[pg_guard]
// Postgres's aminsert_function C signature, not ours to shrink
#[allow(clippy::too_many_arguments)]
unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    heap_tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _check_unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _index_info: *mut pg_sys::IndexInfo,
) -> bool {
    unsafe {
        if *isnull {
            return false;
        }
        let meta = metapage::read(
            crate::local::buffer::Index::from_raw(index),
        );
        refuse_unservable(index, &meta);
        let decode = || {
            let vector = parse_vector(*values);
            let filter =
                (meta.has_filter() && !*isnull.add(1)).then(|| {
                    meta.filter_kind.datum_to_value(*values.add(1))
                });
            (vector, filter)
        };
        crate::local::insert::aminsert_local(
            crate::local::buffer::Index::from_raw(index),
            decode,
            pgrx::itemptr::item_pointer_get_both(*heap_tid),
            &meta,
        );
        false
    }
}

/// Raises `55000` for an index below format 3, whose codes this build
/// cannot extend (writes to its table fail until REINDEX: the
/// runbook's "native indexes are offline from the restart until
/// REINDEX").
unsafe fn refuse_unservable(
    index: pg_sys::Relation,
    meta: &MetaPage,
) {
    unsafe {
        if meta.needs_reindex() {
            metapage::refuse_old_format(
                crate::local::buffer::Index::from_raw(index),
                meta.stored(),
            );
        }
    }
}

/// `tupdesc`'s `FormData_pg_attribute` array; behind `compact_attrs`
/// since PG18.
unsafe fn tupdesc_attrs<'a>(
    tupdesc: pg_sys::TupleDesc
) -> &'a [pg_sys::FormData_pg_attribute] {
    unsafe {
        let natts = (*tupdesc).natts as usize;
        #[cfg(not(any(feature = "pg18", feature = "pg19")))]
        let attrs = (*tupdesc).attrs.as_slice(natts);
        #[cfg(any(feature = "pg18", feature = "pg19"))]
        let attrs = std::slice::from_raw_parts(
            (*tupdesc).compact_attrs.as_ptr().add(natts).cast(),
            natts,
        );
        attrs
    }
}

// ---------------------------------------------------------------------------
// ambulkdelete / amvacuumcleanup
// ---------------------------------------------------------------------------

/// Dead-tuple purge: `local::vacuum::ambulkdelete_local` sweeps the
/// list pages (see `local::vacuum`'s module docstring for the "stale
/// TID + heap truncation -> permanent ERROR" hazard this closes). An
/// index below format 3 is skipped with a WARNING (autovacuum must
/// not fail on it; REINDEX rebuilds it from the heap). A corrupt
/// metapage raises XX002, as for any corrupt index.
#[pg_guard]
unsafe extern "C-unwind" fn ambulkdelete(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
    callback: pg_sys::IndexBulkDeleteCallback,
    callback_state: *mut c_void,
) -> *mut pg_sys::IndexBulkDeleteResult {
    unsafe {
        let stats = ensure_stats(stats);
        let index = (*info).index;
        let meta = metapage::read(
            crate::local::buffer::Index::from_raw(index),
        );
        if meta.needs_reindex() {
            metapage::warn_old_format(
                crate::local::buffer::Index::from_raw(index),
                meta.stored(),
            );
            return stats;
        }
        // Should be unreachable in practice (Postgres always supplies
        // a real callback to `ambulkdelete` — only
        // `amvacuumcleanup`'s cleanup-only pass ever omits
        // one) — handled defensively rather than asserted,
        // since there is nothing to purge without one.
        let Some(callback_fn) = callback else {
            return stats;
        };
        let sweep = crate::local::vacuum::ambulkdelete_local(
            crate::local::buffer::Index::from_raw(index),
            &meta,
            guarded_callback(callback_fn, callback_state),
        );
        (*stats).num_index_tuples = sweep.live as f64;
        (*stats).tuples_removed = sweep.dead as f64;
        stats
    }
}

/// Postgres's bulk-delete `callback` as the sweep calls it: through
/// pgrx's FFI guard, so an ERROR inside unwinds through the sweep,
/// releasing its page, rather than longjmp-ing past it.
///
/// # Safety
/// `callback` and `state` are what Postgres handed `ambulkdelete`.
pub(crate) unsafe fn guarded_callback(
    callback: unsafe extern "C-unwind" fn(
        pg_sys::ItemPointer,
        *mut std::ffi::c_void,
    ) -> bool,
    state: *mut std::ffi::c_void,
) -> impl FnMut(pg_sys::ItemPointerData) -> bool {
    move |mut tid| unsafe {
        pg_sys::ffi::pg_guard_ffi_boundary(|| {
            callback(&mut tid, state)
        })
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
) -> *mut pg_sys::IndexBulkDeleteResult {
    unsafe {
        // Cleanup does nothing for any index but must say, once per
        // VACUUM, that it skips a native index below format 3
        // (never raising: `peek` reads block 0 without refusing).
        if let Some(format) = metapage::stale_native_format(
            crate::local::buffer::Index::from_raw((*info).index),
        ) {
            metapage::warn_old_format(
                crate::local::buffer::Index::from_raw((*info).index),
                format,
            );
        }
        ensure_stats(stats)
    }
}

unsafe fn ensure_stats(
    stats: *mut pg_sys::IndexBulkDeleteResult
) -> *mut pg_sys::IndexBulkDeleteResult {
    if stats.is_null() {
        unsafe {
            pg_sys::palloc0(std::mem::size_of::<
                pg_sys::IndexBulkDeleteResult,
            >()) as *mut pg_sys::IndexBulkDeleteResult
        }
    } else {
        stats
    }
}

// ---------------------------------------------------------------------------
// amcostestimate / amoptions / amvalidate
// ---------------------------------------------------------------------------

/// The planner's WARNING for an index this build cannot read (one
/// below format 3): once per backend and index (the planner asks for
/// a cost many times per statement).
unsafe fn warn_unservable_once(
    index: pg_sys::Relation,
    meta: &MetaPage,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<u32>> =
            RefCell::new(HashSet::new());
    }
    let first = WARNED.with_borrow_mut(|warned| {
        warned.insert(unsafe { (*index).rd_id }.to_u32())
    });
    if first {
        unsafe {
            metapage::warn_old_format(
                crate::local::buffer::Index::from_raw(index),
                meta.stored(),
            )
        }
    }
}

/// Cost estimate from `local::cost`'s model: the measured cost
/// structure (probe pages + near-free Hamming + the dominant
/// rescore-pool heap fetches, Mackert–Lohman-estimated). Flat
/// (small-N) indexes are deliberately priced ABOVE the equivalent
/// seqscan (see `local::cost`'s module docs) so tiny tables keep
/// seqscanning at `enable_seqscan = on` — the correct plan —
/// while a realistic clustered index wins the comparison on its own.
///
/// `cubelet.am_enabled = off` reports [`pg_sys::disable_cost`] (the
/// planner's standard "never pick this path" signal), and so does a
/// path with NO order-by operator: with `amcanmulticol` the planner
/// legitimately builds index paths whose only payload is the filter
/// column's equality clause — a pure `WHERE tenant_id = 5` with no
/// `ORDER BY` at all. This AM cannot serve that plan correctly (rows
/// whose VECTOR column is NULL are not in the index at all, so a
/// keys-only index scan would silently drop them — a wrong-results
/// bug, not a performance choice; a btree on the filter column is the
/// right tool). The `ambeginscan` orderby-count check remains as the
/// loud backstop if something (e.g. every other plan also disabled)
/// picks it anyway. A zero-block index relation (nothing valid to
/// read a metapage from) is disabled too, rather than guessed at.
///
/// Opens the index relation by oid to reach its metapage — the same
/// pattern pgvector's own `ivfflatcostestimate` uses to read its
/// `lists` count; cheap after the first call per relcache lifetime
/// (`local::cache`).
#[pg_guard]
// Postgres's amcostestimate_function C signature, not ours to shrink
#[allow(clippy::too_many_arguments)]
unsafe extern "C-unwind" fn amcostestimate(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    _loop_count: f64,
    index_startup_cost: *mut pg_sys::Cost,
    index_total_cost: *mut pg_sys::Cost,
    index_selectivity: *mut pg_sys::Selectivity,
    index_correlation: *mut f64,
    index_pages: *mut f64,
) {
    unsafe {
        *index_selectivity = 1.0;
        *index_correlation = 0.0;
        *index_pages = 0.0;

        let disable =
            |startup: *mut pg_sys::Cost, total: *mut pg_sys::Cost| {
                *startup = pg_sys::disable_cost;
                *total = pg_sys::disable_cost;
                // PG18 no longer adds `disable_cost` for `enable_* =
                // off`: it counts disabled nodes ahead of cost, so
                // only this keeps the path behind a disabled seqscan.
                #[cfg(any(feature = "pg18", feature = "pg19"))]
                {
                    (*path).path.disabled_nodes += 1;
                }
            };
        if !AM_ENABLED.get() || (*path).indexorderbys.is_null() {
            disable(index_startup_cost, index_total_cost);
            return;
        }

        let indexinfo = (*path).indexinfo;
        let index_relid = (*indexinfo).indexoid;
        let index_rel = pg_sys::index_open(
            index_relid,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        );
        let index_blocks = pg_sys::RelationGetNumberOfBlocksInFork(
            index_rel,
            pg_sys::ForkNumber::MAIN_FORKNUM,
        );
        if index_blocks == 0 {
            // No metapage to read (e.g. a mid-DDL state) — never
            // guess.
            pg_sys::index_close(
                index_rel,
                pg_sys::AccessShareLock as pg_sys::LOCKMODE,
            );
            disable(index_startup_cost, index_total_cost);
            return;
        }
        let meta = metapage::read(
            crate::local::buffer::Index::from_raw(index_rel),
        );
        // An index this build cannot read cannot serve a scan: the
        // disabled cost sends the planner to another path (a
        // seqscan), with one WARNING per backend and index. Only the
        // cost is disabled, not a PG18 `disabled_nodes`
        // count, so `enable_seqscan = off` still reaches
        // `ambeginscan` and its `55000`, as on PG17.
        if meta.needs_reindex() {
            warn_unservable_once(index_rel, &meta);
            pg_sys::index_close(
                index_rel,
                pg_sys::AccessShareLock as pg_sys::LOCKMODE,
            );
            *index_startup_cost = pg_sys::disable_cost;
            *index_total_cost = pg_sys::disable_cost;
            return;
        }
        // A pushed key (an `indexclauses` entry) scans with the 0.9.0
        // pool and the ramped lists.
        let pushed_key = !(*path).indexclauses.is_null();
        let planned = (pushed_key
            && meta.has_filter()
            && !meta.is_flat)
            .then(|| planned_key_value(path))
            .flatten()
            .map(|value| {
                crate::local::scan::planned_filtered_mode(
                    crate::local::buffer::Index::from_raw(index_rel),
                    &meta,
                    value,
                )
            });
        pg_sys::index_close(
            index_rel,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        );

        let costs = crate::local::cost::PlannerCosts::current();
        let rel = (*indexinfo).rel;
        let planner_rows = (*rel).tuples;
        let heap_pages = (*rel).pages as f64;
        let rows = if planner_rows > 0.0 {
            planner_rows
        } else {
            meta.total_vectors as f64
                + meta.inserted_since_build as f64
        };
        // Mode L reads every list and rescores every match.
        let (pool_rows, nprobe) = match planned {
            Some((true, fraction)) => {
                ((fraction * rows).ceil() as u32, meta.n_lists)
            }
            _ => crate::local::scan::planned_pool_and_nprobe(
                &meta, pushed_key,
            ),
        };
        if let Some((_, fraction)) = planned {
            *index_selectivity = fraction.clamp(0.0, 1.0);
        }
        let pool = crate::local::cost::rescore_pool(pool_rows, rows);
        // The planner's own Mackert–Lohman estimator — how many
        // physical page reads `pool` random heap fetches actually
        // cost, given cache effects (the same call
        // genericcostestimate makes).
        let rescore_pages_fetched = pg_sys::index_pages_fetched(
            pool,
            (*rel).pages,
            (*indexinfo).pages as f64,
            root,
        );
        let inputs = crate::local::cost::local_inputs(
            &meta,
            planner_rows,
            heap_pages,
            rescore_pages_fetched,
            pool_rows,
            nprobe,
        );
        let (startup, total, pages) =
            crate::local::cost::local_cost(&inputs, &costs);
        *index_startup_cost = startup;
        *index_total_cost = total;
        *index_pages = pages;
    }
}

/// The sketch value of a pushed key the planner can see: every index
/// clause compares the filter column with a non-NULL `Const` of one
/// value. `None` otherwise (a `Param` in a generic plan,
/// two different values), which keeps the key-blind price.
unsafe fn planned_key_value(
    path: *mut pg_sys::IndexPath
) -> Option<i64> {
    use crate::local::metapage::FilterKind;
    use pg_sys::NodeTag::{T_Const, T_OpExpr, T_RelabelType};
    use pg_sys::PgNode;
    use pgrx::PgList;
    let is_a = |node: *mut pg_sys::Node, tag| unsafe {
        pg_sys::Node::is_a_ptr(node, tag)
    };
    unsafe {
        let mut value = None;
        for clause in PgList::<pg_sys::IndexClause>::from_pg(
            (*path).indexclauses,
        )
        .iter_ptr()
        {
            for rinfo in PgList::<pg_sys::RestrictInfo>::from_pg(
                (*clause).indexquals,
            )
            .iter_ptr()
            {
                let expr = (*rinfo).clause.cast::<pg_sys::Node>();
                if !is_a(expr, T_OpExpr) {
                    return None;
                }
                let args = PgList::<pg_sys::Node>::from_pg(
                    (*expr.cast::<pg_sys::OpExpr>()).args,
                );
                let konst = args.iter_ptr().find_map(|mut arg| {
                    while is_a(arg, T_RelabelType) {
                        arg = (*arg.cast::<pg_sys::RelabelType>())
                            .arg
                            .cast();
                    }
                    is_a(arg, T_Const)
                        .then(|| arg.cast::<pg_sys::Const>())
                })?;
                if (*konst).constisnull {
                    return None;
                }
                let kind = match (*konst).consttype {
                    pg_sys::INT2OID => FilterKind::Int2,
                    pg_sys::INT4OID => FilterKind::Int4,
                    pg_sys::INT8OID => FilterKind::Int8,
                    pg_sys::TEXTOID | pg_sys::VARCHAROID => {
                        FilterKind::Text
                    }
                    _ => return None,
                };
                let v = kind.datum_to_value((*konst).constvalue);
                match value {
                    Some(prev) if prev != v => return None,
                    _ => value = Some(v),
                }
            }
        }
        value
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amoptions(
    reloptions: pg_sys::Datum,
    validate: bool,
) -> *mut pg_sys::bytea {
    unsafe { crate::local::options::amoptions(reloptions, validate) }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvalidate(
    _opclassoid: pg_sys::Oid
) -> bool {
    true
}

// ---------------------------------------------------------------------------
// Scan: ambeginscan / amrescan / amgettuple / amendscan
// ---------------------------------------------------------------------------

#[pg_guard]
unsafe extern "C-unwind" fn ambeginscan(
    index: pg_sys::Relation,
    nkeys: std::ffi::c_int,
    norderbys: std::ffi::c_int,
) -> pg_sys::IndexScanDesc {
    unsafe {
        // Exactly one ORDER BY operator, always — the vector
        // opclasses define a single ordering operator, and
        // `amcostestimate` disables every orderby-less path (see its
        // rustdoc: a keys-only scan would silently drop NULL-vector
        // rows), so the planner should never build a scan that trips
        // this. Checked here, once, at scan setup, rather than lazily
        // on the first `amgettuple` call — the loud backstop if a
        // plan with every alternative disabled picks this index
        // anyway.
        if norderbys != 1 {
            errors::unsupported(format!(
                "pg_cubelet: the pg_cubelet access method only \
                 supports plans with exactly one ORDER BY <column> \
                 <op> <vector> clause, got {norderbys}"
            ))
            .hint(
                "for a filtered query keep the ORDER BY and add the \
                 equality condition on the index's filter column",
            )
            .raise();
        }
        let scan =
            pg_sys::RelationGetIndexScan(index, nkeys, norderbys);
        // Forced or chosen, a scan of an index this build cannot read
        // is an error, not a wrong answer.
        refuse_unservable(
            index,
            &metapage::read(crate::local::buffer::Index::from_raw(
                index,
            )),
        );
        // A plain `Box::into_raw` would be invisible to Postgres's
        // memory-context machinery: a scan that errors out mid-way
        // rather than reaching `amendscan` would leak the
        // state for the rest of the backend's life.
        // `leak_and_drop_on_delete` instead registers a reset
        // callback on the context active right now (at most
        // query/portal lifetime) that runs the state's `Drop`
        // the moment that context is reset or deleted, on
        // *any* exit path. See `amendscan` below for why
        // it must not also free this.
        (*scan).opaque = PgMemoryContexts::CurrentMemoryContext
            .leak_and_drop_on_delete(
                crate::local::scan::LocalScanState::new(),
            ) as *mut c_void;
        scan
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amrescan(
    scan: pg_sys::IndexScanDesc,
    keys: pg_sys::ScanKey,
    _nkeys: std::ffi::c_int,
    orderbys: pg_sys::ScanKey,
    _norderbys: std::ffi::c_int,
) {
    unsafe {
        // The filter-column equality scankey arrives here — copied
        // into the scan's own keyData exactly like the orderbys
        // below, so a nested-loop rescan with fresh parameter values
        // re-filters correctly; `local::scan::extract_filter` decodes
        // it on the next amgettuple.
        if !keys.is_null() && (*scan).numberOfKeys > 0 {
            std::ptr::copy(
                keys,
                (*scan).keyData,
                (*scan).numberOfKeys as usize,
            );
        }
        if !orderbys.is_null() && (*scan).numberOfOrderBys > 0 {
            std::ptr::copy(
                orderbys,
                (*scan).orderByData,
                (*scan).numberOfOrderBys as usize,
            );
        }
        (*((*scan).opaque
            as *mut crate::local::scan::LocalScanState))
            .reset();
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amgettuple(
    scan: pg_sys::IndexScanDesc,
    _direction: pg_sys::ScanDirection::Type,
) -> bool {
    unsafe {
        let st = &mut *((*scan).opaque
            as *mut crate::local::scan::LocalScanState);
        crate::local::scan::amgettuple(scan, st)
    }
}

/// Deliberately does nothing: `ambeginscan` allocates the scan state
/// via `PgMemoryContexts::leak_and_drop_on_delete`, which already
/// drops it when the memory context it was allocated in is reset or
/// deleted — including on a mid-scan `ERROR` that skips this function
/// entirely. Also `Box::from_raw`-ing and dropping `(*scan).opaque`
/// here, on top of that, would double-free it once that same reset
/// callback later fires on the ordinary (non-error) path too.
#[pg_guard]
unsafe extern "C-unwind" fn amendscan(_scan: pg_sys::IndexScanDesc) {}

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
