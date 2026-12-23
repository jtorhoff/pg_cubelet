//! The access method's operator classes: created by `CREATE
//! EXTENSION pg_cubelet`, and again by an event trigger when pgvector
//! is installed after it.

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use crate::{catalog, engine::metric::Metric, spi::format_sql};

/// `CREATE OPERATOR CLASS` on a type in pgvector's schema, ordered
/// by `$op`. Its args: schema and name of the opclass and of the
/// type, the operator's schema, then schema and type for each
/// operand. No `%I` quotes an operator, so each has a template of
/// its own.
macro_rules! vector_opclass_ddl {
    ($op:literal) => {
        concat!(
            "CREATE OPERATOR CLASS %I.%I FOR TYPE %I.%I USING ",
            "cubelet AS OPERATOR 1 %I.",
            $op,
            " (%I.%I, %I.%I) FOR ORDER BY float_ops",
        )
    };
}

/// Creates the AM-scoped opclasses of [`VECTOR_OPCLASSES`] (the
/// `halfvec` ones where pgvector has the type, 0.7.0 on:
/// [`halfvec_type`]), plus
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
/// Schema-qualified via custom `sql` (like `am::am_handler`): the
/// `#[pg_schema] mod cubelet` in `lib.rs` takes only an inline `mod
/// {}`.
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
/// created, so a second call is a no-op. All go into the extension's
/// schema, whatever the caller's `search_path`. What a call creates
/// outside the extension's own script joins the extension: a dump
/// leaves it out and a restore creates it again.
#[pg_extern(
    sql = r#"
        CREATE FUNCTION cubelet._install_opclasses() RETURNS VOID
            LANGUAGE c
            AS 'MODULE_PATHNAME', '@FUNCTION_NAME@';
    "#,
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
    let schema = catalog::extension_namespace();
    let mut types = vec![VectorType::Vector];
    if halfvec_type(&ns) {
        types.push(VectorType::Halfvec);
    }
    for oc in
        VECTOR_OPCLASSES.iter().filter(|o| types.contains(&o.ty))
    {
        let opclass = oc.name;
        let ty = oc.ty.name();
        if opclass_exists(&schema, opclass) {
            continue;
        }
        // pgvector's distance operator for the metric.
        let template = match oc.metric {
            Metric::Cosine => vector_opclass_ddl!("<=>"),
            Metric::L2 => vector_opclass_ddl!("<->"),
            Metric::Ip => vector_opclass_ddl!("<#>"),
        };
        run_ddl(
            &format_sql(
                template,
                &[
                    &schema, &opclass, &ns, &ty, &ns, &ns, &ty, &ns,
                    &ty,
                ],
            ),
            &format!("create operator class {opclass}"),
        );
        made.push(opclass);
    }

    // Filter-column opclasses — pg_catalog types/operators only, no
    // pgvector qualification needed. One family for the three int
    // widths so the cross-type `=` operators below are usable as
    // index quals.
    let new_family = !opfamily_exists(&schema, "integer_ops");
    if new_family {
        run_ddl(
            &format_sql(
                "CREATE OPERATOR FAMILY %I.integer_ops USING cubelet",
                &[&schema],
            ),
            "create operator family integer_ops",
        );
        made.push("integer_ops");
    }
    for (opclass, ty) in [
        ("int2_ops", "int2"),
        ("int4_ops", "int4"),
        ("int8_ops", "int8"),
    ] {
        if opclass_exists(&schema, opclass) {
            continue;
        }
        run_ddl(
            &format_sql(
                "CREATE OPERATOR CLASS %I.%I DEFAULT FOR TYPE %I \
                 USING cubelet FAMILY %I.integer_ops AS OPERATOR 1 = \
                 (%I, %I)",
                &[&schema, &opclass, &ty, &schema, &ty, &ty],
            ),
            &format!("create operator class {opclass}"),
        );
        made.push(opclass);
    }
    if new_family {
        run_ddl(
            &format_sql(
                "ALTER OPERATOR FAMILY %I.integer_ops USING cubelet \
                 ADD OPERATOR 1 = (int2, int4), OPERATOR 1 = (int2, \
                 int8), OPERATOR 1 = (int4, int2), OPERATOR 1 = \
                 (int4, int8), OPERATOR 1 = (int8, int2), OPERATOR 1 \
                 = (int8, int4)",
                &[&schema],
            ),
            "add cross-type integer operators",
        );
    }
    if !opclass_exists(&schema, "text_ops") {
        run_ddl(
            &format_sql(
                "CREATE OPERATOR CLASS %I.text_ops DEFAULT FOR TYPE \
                 text USING cubelet AS OPERATOR 1 = (text, text)",
                &[&schema],
            ),
            "create operator class text_ops",
        );
        made.push("text_ops");
    }
    join_extension(&schema, &made);
}

/// Runs `sql`; a failure is an internal error, "failed to `what`".
fn run_ddl(
    sql: &str,
    what: &str,
) {
    Spi::run(sql).unwrap_or_else(|e| {
        // internal
        error!("pg_cubelet: failed to {what}: {e}")
    });
}

/// A pgvector type the access method indexes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorType {
    Vector,
    Halfvec,
}

impl VectorType {
    /// Its name in pgvector's schema.
    pub(crate) fn name(self) -> &'static str {
        match self {
            VectorType::Vector => "vector",
            VectorType::Halfvec => "halfvec",
        }
    }

    /// The one a column of type `oid` holds, itself or through a
    /// domain: a domain's operator class and datums are its base
    /// type's.
    pub(crate) fn of_column(oid: pg_sys::Oid) -> Option<Self> {
        let name = crate::pg::type_name(crate::pg::base_type(oid))?;

        Self::named(&name)
    }

    /// Bytes per component.
    pub(crate) fn component_bytes(self) -> usize {
        match self {
            VectorType::Vector => 4,
            VectorType::Halfvec => 2,
        }
    }

    /// The type named `name`, if it is one.
    fn named(name: &str) -> Option<Self> {
        [VectorType::Vector, VectorType::Halfvec]
            .into_iter()
            .find(|ty| ty.name() == name)
    }
}

/// A `cubelet` operator class over a pgvector type: its name, the
/// type and the metric.
pub(crate) struct VectorOpclass {
    pub(crate) name: &'static str,
    pub(crate) ty: VectorType,
    pub(crate) metric: Metric,
}

/// Every one: `vector`'s, then `halfvec`'s, each cosine, l2, ip.
pub(crate) const VECTOR_OPCLASSES: [VectorOpclass; 6] = [
    VectorOpclass {
        name: "vector_cosine_ops",
        ty: VectorType::Vector,
        metric: Metric::Cosine,
    },
    VectorOpclass {
        name: "vector_l2_ops",
        ty: VectorType::Vector,
        metric: Metric::L2,
    },
    VectorOpclass {
        name: "vector_ip_ops",
        ty: VectorType::Vector,
        metric: Metric::Ip,
    },
    VectorOpclass {
        name: "halfvec_cosine_ops",
        ty: VectorType::Halfvec,
        metric: Metric::Cosine,
    },
    VectorOpclass {
        name: "halfvec_l2_ops",
        ty: VectorType::Halfvec,
        metric: Metric::L2,
    },
    VectorOpclass {
        name: "halfvec_ip_ops",
        ty: VectorType::Halfvec,
        metric: Metric::Ip,
    },
];

/// The names of [`VECTOR_OPCLASSES`] over `ty`.
pub(crate) fn opclass_names(ty: VectorType) -> Vec<&'static str> {
    VECTOR_OPCLASSES
        .iter()
        .filter(|o| o.ty == ty)
        .map(|o| o.name)
        .collect()
}

/// The metric named `name` (`cosine`, `l2` or `ip`), if an
/// operator class has it.
pub(crate) fn metric_named(name: &str) -> Option<Metric> {
    VECTOR_OPCLASSES
        .iter()
        .map(|o| o.metric)
        .find(|m| m.name() == name)
}

/// The metric of operator class `name`, if it is one of
/// [`VECTOR_OPCLASSES`].
pub(crate) fn metric_of(name: &str) -> Option<Metric> {
    VECTOR_OPCLASSES
        .iter()
        .find(|o| o.name == name)
        .map(|o| o.metric)
}

/// The opclass for `metric` on `ty`.
pub(crate) fn vector_opclass(
    ty: VectorType,
    metric: Metric,
) -> &'static str {
    VECTOR_OPCLASSES
        .iter()
        .find(|o| o.ty == ty && o.metric == metric)
        .map(|o| o.name)
        .unwrap_or_else(|| {
            // internal
            error!(
                "pg_cubelet: no opclass for {} on {}",
                metric.name(),
                ty.name()
            )
        })
}

/// Whether pgvector, installed in `ns`, has `halfvec` (0.7.0 on).
pub(crate) fn halfvec_type(ns: &str) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    pg_catalog.pg_type AS t
                JOIN
                    pg_catalog.pg_namespace AS n
                    ON n.oid = t.typnamespace
                WHERE
                    n.nspname = $1
                    AND t.typname = 'halfvec'
            )
        "#,
        &[ns.into()],
    )
    .expect("pg_cubelet: halfvec type lookup failed")
    .unwrap_or(false)
}

/// Whether `cubelet` has an operator class `schema`.`name`.
pub(crate) fn opclass_exists(
    schema: &str,
    name: &str,
) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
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
                    AND n.nspname = $1
                    AND c.opcname = $2
            )
        "#,
        &[schema.into(), name.into()],
    )
    .expect("pg_cubelet: operator class lookup failed")
    .unwrap_or(false)
}

/// [`opclass_exists`] for an operator family.
fn opfamily_exists(
    schema: &str,
    name: &str,
) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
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
                    AND n.nspname = $1
                    AND f.opfname = $2
            )
        "#,
        &[schema.into(), name.into()],
    )
    .expect("pg_cubelet: operator family lookup failed")
    .unwrap_or(false)
}

/// Makes the operator classes and families named `names` in `schema`
/// members of the extension. The extension's own script does that
/// for what it creates; a call from anywhere else (the event
/// trigger, the remedy by hand) has to, or a dump would carry them
/// and a restore would meet them twice.
fn join_extension(
    schema: &str,
    names: &[&str],
) {
    if names.is_empty() || crate::pg::creating_extension() {
        return;
    }
    let names: Vec<String> =
        names.iter().map(|name| name.to_string()).collect();
    let loose: Vec<(String, String)> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        pg_catalog.format($2, n.nspname, c.opcname)
                            AS statement,
                        pg_catalog.format($3, n.nspname, c.opcname)
                            AS what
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
                        AND n.nspname = $6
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
                        pg_catalog.format($4, n.nspname, f.opfname),
                        pg_catalog.format($5, n.nspname, f.opfname)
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
                        AND n.nspname = $6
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
                &[
                    names.into(),
                    "ALTER EXTENSION pg_cubelet ADD OPERATOR CLASS \
                     %I.%I USING cubelet"
                        .into(),
                    "add operator class %I.%I".into(),
                    "ALTER EXTENSION pg_cubelet ADD OPERATOR FAMILY \
                     %I.%I USING cubelet"
                        .into(),
                    "add operator family %I.%I".into(),
                    schema.into(),
                ],
            )
            .expect(
                "pg_cubelet: operator class membership query \
                 failed",
            )
            .map(|row| {
                let text = |column: &str| {
                    crate::spi::col::<String>(&row, column)
                };
                (text("statement"), text("what"))
            })
            .collect()
    });

    for (statement, what) in loose {
        run_ddl(&statement, &format!("{what} to the extension"));
    }
}

// An event trigger runs the opclass installation when `vector` is
// created after pg_cubelet, the order `pg_restore` uses (extensions
// in name order): the dump leaves the opclasses out (they
// are extension members) and the restore of an index that names one
// fails without them. And when it is updated: 0.7.0 brings
// `halfvec`. `SECURITY DEFINER` because `CREATE EXTENSION
// vector` is open to a database owner and `CREATE OPERATOR CLASS` is
// not; a failure is a WARNING, never a failed `CREATE EXTENSION
// vector`. The opclasses go where `CREATE EXTENSION pg_cubelet` put
// them: its own schema.
extension_sql!(
    r#"
        CREATE FUNCTION cubelet._on_create_vector()
            RETURNS EVENT_TRIGGER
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
                    command_tag IN ('CREATE EXTENSION',
                        'ALTER EXTENSION')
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
                pg_catalog.set_config('search_path',
                    pg_catalog.format('%I, pg_temp', v_schema), TRUE);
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

        CREATE EVENT TRIGGER pg_cubelet_on_create_vector
            ON ddl_command_end
            WHEN TAG IN ('CREATE EXTENSION', 'ALTER EXTENSION')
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

#[cfg(test)]
mod tests {
    use super::{VECTOR_OPCLASSES, VectorType};
    use super::{metric_named, metric_of};
    use crate::engine::metric::Metric;

    /// Each row's name is its type and metric's: a typo in one row
    /// would create a wrong opclass.
    #[test]
    fn each_vector_opclass_is_named_by_its_metric() {
        for o in &VECTOR_OPCLASSES {
            assert_eq!(
                o.name,
                format!("{}_{}_ops", o.ty.name(), o.metric.name())
            );
            assert_eq!(metric_of(o.name), Some(o.metric));
        }
        assert_eq!(VECTOR_OPCLASSES.len(), 6);
    }

    /// `cubelet.create_index` finds its metric and column type by
    /// name.
    #[test]
    fn metric_and_type_names_round_trip() {
        for m in [Metric::L2, Metric::Cosine, Metric::Ip] {
            assert_eq!(metric_named(m.name()), Some(m));
        }
        assert_eq!(metric_named("dot"), None);
        for ty in [VectorType::Vector, VectorType::Halfvec] {
            assert_eq!(VectorType::named(ty.name()), Some(ty));
        }
        assert_eq!(VectorType::named("sparsevec"), None);
    }
}
