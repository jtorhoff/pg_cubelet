//! Implementation of `cubelet.doctor`: one row per install/health
//! check. Runs as the caller and never raises for something it can
//! report; what the caller cannot see is a `warn`, not a `fail`.

#![forbid(unsafe_code)]

use pgrx::{pg_sys, spi::Spi};

use crate::{
    gucs::{AUTO_MAINTAIN, WORKER_ENABLED},
    engine::metapage,
    worker,
};

/// `(check_name, status, detail, hint)`.
pub(crate) type DoctorRow = (String, String, String, Option<String>);

fn row(
    name: &str,
    status: &str,
    detail: String,
    hint: Option<&str>,
) -> DoctorRow {
    (
        name.to_string(),
        status.to_string(),
        detail,
        hint.map(str::to_string),
    )
}

fn ok(
    name: &str,
    detail: impl Into<String>,
) -> DoctorRow {
    row(name, "ok", detail.into(), None)
}

fn warn(
    name: &str,
    detail: impl Into<String>,
    hint: &str,
) -> DoctorRow {
    row(name, "warn", detail.into(), Some(hint))
}

fn fail(
    name: &str,
    detail: impl Into<String>,
    hint: &str,
) -> DoctorRow {
    row(name, "fail", detail.into(), Some(hint))
}

pub(crate) fn doctor() -> Vec<DoctorRow> {
    let mut rows = vec![version_check(
        env!("CARGO_PKG_VERSION"),
        extension_version("pg_cubelet"),
    )];

    let schedules = Schedules::read();
    let auto_maintain = AUTO_MAINTAIN.get();
    let wants_worker =
        auto_maintain && schedules.count.is_none_or(|n| n > 0);

    // `pg_settings` shows NULL where `current_setting` would raise
    // for a role without the grant.
    let preload = Spi::get_one::<String>(
        r#"
            SELECT setting
            FROM pg_catalog.pg_settings
            WHERE
                name = 'shared_preload_libraries'
        "#,
    )
    .ok()
    .flatten();
    let preloaded = preload.as_deref().map(is_preloaded);
    rows.push(preload_check(preloaded, wants_worker));
    let pgvector = extension_version("vector");
    let has_pgvector = pgvector.is_some();
    rows.push(pgvector_check(pgvector));
    let expected = expected_opclasses();
    rows.push(opclass_check(
        has_pgvector,
        &expected,
        missing_opclasses(&expected),
    ));

    let indexes = Indexes::read();
    rows.push(index_format_check(&indexes));
    rows.push(worker_check(
        worker::launcher_lock_held(),
        WORKER_ENABLED.get(),
        preloaded,
        wants_worker,
    ));
    rows.push(maintenance_check(&schedules, auto_maintain));
    rows.push(cpu_paths_check(&CpuPaths {
        scan: crate::engine::kernel::detect(),
        rejected: crate::engine::kernel::rejected(),
        halves: crate::vector::halves_cpu_path(),
        unorm8: crate::vector::unorm8_cpu_path(),
        simd_expected: cfg!(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_endian = "little")
        )),
    }));
    rows
}

/// The SIMD paths this backend's CPU runs.
struct CpuPaths<'a> {
    scan: crate::engine::kernel::Isa,
    /// Scan paths that disagreed with the scalar one at startup.
    rejected: &'a [crate::engine::kernel::Isa],
    /// `halfvec`'s conversion; `None`: one half at a time.
    halves: Option<&'static str>,
    /// `precision = f8unit`'s; `None`: one byte at a time.
    unorm8: Option<&'static str>,
    /// Whether this build has SIMD paths for its CPU family.
    simd_expected: bool,
}

/// `ok` with the paths; `warn` when a scan path disagreed with the
/// scalar one, or the CPU (or VM) hides the features a path needs,
/// so scans or builds take the slower scalar code (the answers are
/// the same).
fn cpu_paths_check(paths: &CpuPaths) -> DoctorRow {
    use crate::engine::kernel::Isa;
    let detail = format!(
        "scan: {:?}; halfvec conversion: {}; f8unit conversion: {}",
        paths.scan,
        paths.halves.unwrap_or("scalar"),
        paths.unorm8.unwrap_or("scalar"),
    );
    if !paths.rejected.is_empty() {
        return warn(
            "cpu_paths",
            format!(
                "{detail}; {:?} disagreed with the scalar path at \
                 startup and is not used",
                paths.rejected
            ),
            "the scalar path gives the answers; report the CPU model \
             (SELECT version() and /proc/cpuinfo) as a bug",
        );
    }
    let scalar = paths.scan == Isa::Scalar
        || paths.halves.is_none()
        || paths.unorm8.is_none();
    if paths.simd_expected && scalar {
        return warn(
            "cpu_paths",
            format!("{detail}: the CPU lacks a SIMD path's features"),
            "the answers are the same, only slower; on a VM, expose \
             the host CPU's AVX2, FMA and F16C (e.g. -cpu host)",
        );
    }
    ok("cpu_paths", detail)
}

fn extension_version(name: &str) -> Option<String> {
    Spi::get_one_with_args::<String>(
        r#"
            SELECT extversion
            FROM pg_catalog.pg_extension
            WHERE
                extname = $1
        "#,
        &[name.into()],
    )
    .ok()
    .flatten()
}

/// A mismatch is a `warn`, not an error: after a restart the new
/// library serves the old catalog.
fn version_check(
    library: &str,
    catalog: Option<String>,
) -> DoctorRow {
    match catalog {
        Some(catalog) if catalog == library => {
            ok("version", format!("library and catalog {library}"))
        }
        Some(catalog) => warn(
            "version",
            format!("library {library}, catalog {catalog}"),
            "run ALTER EXTENSION pg_cubelet UPDATE right after the \
             restart (runbook: After ALTER EXTENSION UPDATE)",
        ),
        None => warn(
            "version",
            format!(
                "library {library}; the installed catalog version \
                 could not be read"
            ),
            "SELECT extversion FROM pg_extension WHERE extname = \
             'pg_cubelet'",
        ),
    }
}

fn is_preloaded(setting: &str) -> bool {
    setting.split(',').any(|lib| {
        let lib = lib.trim().trim_matches('"');
        lib.strip_suffix(".so").unwrap_or(lib) == "pg_cubelet"
    })
}

/// Indexes work without the preload; only the background worker
/// (scheduled maintenance) needs it.
fn preload_check(
    preloaded: Option<bool>,
    wants_worker: bool,
) -> DoctorRow {
    match preloaded {
        Some(true) => {
            ok("shared_preload_libraries", "pg_cubelet is preloaded")
        }
        Some(false) if wants_worker => warn(
            "shared_preload_libraries",
            "pg_cubelet is not preloaded: no background worker, so \
             scheduled maintenance never runs",
            "add pg_cubelet to shared_preload_libraries in \
             postgresql.conf and restart",
        ),
        Some(false) => ok(
            "shared_preload_libraries",
            "pg_cubelet is not preloaded: indexes work, scheduled \
             maintenance would need the worker",
        ),
        None => warn(
            "shared_preload_libraries",
            "the setting is not visible to this role",
            "run as a superuser or a member of \
             pg_read_all_settings, or check postgresql.conf",
        ),
    }
}

fn pgvector_check(version: Option<String>) -> DoctorRow {
    match version {
        Some(version) => ok("pgvector", format!("vector {version}")),
        None => fail(
            "pgvector",
            "the vector extension is not installed in this database",
            "install pgvector (scripts/install-pgvector.sh) and run \
             CREATE EXTENSION vector",
        ),
    }
}

const VECTOR_OPCLASSES: [&str; 3] =
    ["vector_cosine_ops", "vector_l2_ops", "vector_ip_ops"];
const HALFVEC_OPCLASSES: [&str; 3] =
    ["halfvec_cosine_ops", "halfvec_l2_ops", "halfvec_ip_ops"];

/// The `vector` opclasses, and the `halfvec` ones where pgvector has
/// the type.
fn expected_opclasses() -> Vec<&'static str> {
    let mut expected = VECTOR_OPCLASSES.to_vec();
    if crate::catalog::pgvector_namespace()
        .is_ok_and(|ns| crate::opclass::halfvec_type(&ns))
    {
        expected.extend(HALFVEC_OPCLASSES);
    }
    expected
}

/// The vector operator classes of the access method that no schema
/// holds.
fn missing_opclasses(expected: &[&str]) -> Vec<String> {
    let present: Vec<String> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT DISTINCT c.opcname::TEXT AS name
                    FROM
                        pg_catalog.pg_opclass AS c
                    JOIN
                        pg_catalog.pg_am AS a
                        ON a.oid = c.opcmethod
                    WHERE
                        a.amname = 'cubelet'
                "#,
                None,
                &[],
            )
            .map(|rows| {
                rows.filter_map(|row| {
                    row.get_by_name::<String, _>("name")
                        .ok()
                        .flatten()
                })
                .collect()
            })
            .unwrap_or_default()
    });
    expected
        .iter()
        .filter(|name| !present.iter().any(|p| p == *name))
        .map(|name| name.to_string())
        .collect()
}

fn opclass_check(
    has_pgvector: bool,
    expected: &[&str],
    missing: Vec<String>,
) -> DoctorRow {
    if missing.is_empty() {
        return ok("operator_classes", expected.join(", "));
    }
    let detail = format!("missing: {}", missing.join(", "));
    // `vector` indexes still build: pgvector gained `halfvec` after
    // the opclasses were made.
    if missing
        .iter()
        .all(|m| HALFVEC_OPCLASSES.contains(&m.as_str()))
    {
        return warn(
            "operator_classes",
            detail,
            "run SELECT cubelet._install_opclasses() as a superuser \
             to index halfvec columns",
        );
    }
    if !has_pgvector {
        return fail(
            "operator_classes",
            detail,
            "CREATE EXTENSION vector creates them (an event trigger \
             runs cubelet._install_opclasses())",
        );
    }
    fail(
        "operator_classes",
        detail,
        "run SELECT cubelet._install_opclasses() as a superuser",
    )
}

/// The pg_cubelet indexes of this database this build cannot serve,
/// read from block 0 without waiting on a lock: an index a REINDEX
/// holds is counted `busy`, not waited for.
#[derive(Default)]
struct Indexes {
    total: usize,
    /// Below this build's format or page layout: what
    /// `cubelet.reindex_native_indexes()` rebuilds.
    stale: Vec<String>,
    /// Any other block 0 this build cannot read (a newer format, an
    /// unknown layout tag): offline until REINDEX.
    unreadable: Vec<String>,
    busy: Vec<String>,
}

impl Indexes {
    fn read() -> Self {
        let listed: Vec<(pg_sys::Oid, String)> =
            Spi::connect(|client| {
                client
                    .select(
                        r#"
                            SELECT
                                c.oid,
                                pg_catalog.quote_ident(n.nspname) ||
                                    '.' || pg_catalog.quote_ident(
                                    c.relname) AS name
                            FROM
                                pg_catalog.pg_class AS c
                            JOIN
                                pg_catalog.pg_namespace AS n
                                ON n.oid = c.relnamespace
                            JOIN
                                pg_catalog.pg_am AS a
                                ON a.oid = c.relam
                            WHERE
                                a.amname = 'cubelet'
                                AND c.relkind = 'i'
                            ORDER BY n.nspname, c.relname
                        "#,
                        None,
                        &[],
                    )
                    .map(|rows| {
                        rows.filter_map(|row| {
                            Some((
                                row.get_by_name::<pg_sys::Oid, _>(
                                    "oid",
                                )
                                .ok()
                                .flatten()?,
                                row.get_by_name::<String, _>("name")
                                    .ok()
                                    .flatten()?,
                            ))
                        })
                        .collect()
                    })
                    .unwrap_or_default()
            });
        let mut indexes = Indexes::default();
        const LOCK: pg_sys::LOCKMODE =
            pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        for (oid, name) in listed {
            if !crate::pg::try_lock_relation(oid, LOCK) {
                indexes.busy.push(name);
                continue;
            }
            // Dropped since the listing: not an index of this
            // database any more.
            let Some(open) = crate::engine::buffer::OpenIndex::open(
                oid,
                pg_sys::NoLock as pg_sys::LOCKMODE,
            ) else {
                crate::pg::unlock_relation(oid, LOCK);
                continue;
            };
            let peeked = metapage::peek(open.index());
            drop(open);
            indexes.total += 1;
            if peeked.is_some_and(|stored| stored.is_older()) {
                indexes.stale.push(name)
            } else if !metapage::describe_format(peeked).1 {
                indexes.unreadable.push(name)
            }
        }
        indexes
    }
}

fn index_format_check(indexes: &Indexes) -> DoctorRow {
    if !indexes.stale.is_empty() || !indexes.unreadable.is_empty() {
        let mut detail = Vec::new();
        let mut hint = Vec::new();
        if !indexes.stale.is_empty() {
            detail.push(format!(
                "offline until REINDEX (an older format or page \
                 layout): {}",
                indexes.stale.join(", ")
            ));
            hint.push(
                "SELECT * FROM cubelet.reindex_native_indexes() \
                 rebuilds the older ones (runbook: Upgrading)",
            );
        }
        if !indexes.unreadable.is_empty() {
            detail.push(format!(
                "offline until REINDEX (a block 0 this build cannot \
                 read): {}",
                indexes.unreadable.join(", ")
            ));
            hint.push("REINDEX INDEX each unreadable one");
        }
        return fail(
            "index_format",
            detail.join("; "),
            &hint.join("; "),
        );
    }
    if !indexes.busy.is_empty() {
        return warn(
            "index_format",
            format!(
                "locked, not checked: {}",
                indexes.busy.join(", ")
            ),
            "run cubelet.doctor() again once the REINDEX or DDL \
             holding them finishes",
        );
    }
    ok(
        "index_format",
        format!(
            "{} pg_cubelet index(es), all readable",
            indexes.total
        ),
    )
}

/// The worker runs scheduled maintenance only, so a stopped launcher
/// matters only once `cubelet.auto_maintain` is on with an index
/// scheduled.
fn worker_check(
    running: bool,
    enabled: bool,
    preloaded: Option<bool>,
    wants_worker: bool,
) -> DoctorRow {
    if running {
        return ok("worker", "launcher running");
    }
    let (detail, hint) = if !enabled {
        (
            "launcher not running: cubelet.worker_enabled is off",
            "ALTER SYSTEM SET cubelet.worker_enabled = on, then \
             SELECT pg_reload_conf()",
        )
    } else if preloaded == Some(false) {
        (
            "launcher not running: pg_cubelet is not preloaded",
            "add pg_cubelet to shared_preload_libraries and restart",
        )
    } else {
        (
            "launcher not running",
            "check the server log for the pg_cubelet launcher \
             (runbook: NO WORKER)",
        )
    };
    if wants_worker {
        warn(
            "worker",
            format!("{detail}; scheduled maintenance does not run"),
            hint,
        )
    } else {
        ok(
            "worker",
            format!(
                "{detail} (nothing needs it: no scheduled \
                 maintenance is due to run)"
            ),
        )
    }
}

/// `cubelet.index_maintenance`, as far as this role may read it.
#[derive(Default)]
struct Schedules {
    /// `None`: the role cannot read the table.
    count: Option<i64>,
    parked: Vec<String>,
}

impl Schedules {
    fn read() -> Self {
        let readable = Spi::get_one::<bool>(
            "SELECT pg_catalog.has_table_privilege('cubelet.\
             index_maintenance', 'SELECT')",
        )
        .ok()
        .flatten()
        .unwrap_or(false);
        if !readable {
            return Schedules::default();
        }
        let count = Spi::get_one::<i64>(
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
            "#,
        )
        .ok()
        .flatten();
        let parked = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT CASE WHEN EXISTS (
                            SELECT 1
                            FROM pg_catalog.pg_class AS c
                            WHERE
                                c.oid = m.index_relid
                        ) THEN m.index_relid::TEXT
                             ELSE '<dropped:' || m.index_relid::OID ||
                                 '>'
                         END AS name
                        FROM cubelet.index_maintenance AS m
                        WHERE
                            m.queue_parked
                        ORDER BY 1
                    "#,
                    None,
                    &[],
                )
                .map(|rows| {
                    rows.filter_map(|row| {
                        row.get_by_name::<String, _>("name")
                            .ok()
                            .flatten()
                    })
                    .collect()
                })
                .unwrap_or_default()
        });
        Schedules { count, parked }
    }
}

fn maintenance_check(
    schedules: &Schedules,
    auto_maintain: bool,
) -> DoctorRow {
    let Some(count) = schedules.count else {
        return warn(
            "maintenance",
            "cubelet.index_maintenance is not visible to this role",
            "run as a superuser, or GRANT SELECT ON \
             cubelet.index_maintenance to this role",
        );
    };
    if !schedules.parked.is_empty() {
        return fail(
            "maintenance",
            format!(
                "schedule parked: {}",
                schedules.parked.join(", ")
            ),
            "cubelet.maintenance_status() shows last_error; fix the \
             cause, then run cubelet.schedule_maintenance(idx) \
             again to clear the park",
        );
    }
    let auto = if auto_maintain {
        "on"
    } else {
        "off"
    };
    ok(
        "maintenance",
        format!(
            "{count} index(es) scheduled, none parked; \
             cubelet.auto_maintain is {auto}"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The paths in the detail; a rejected path or one a CPU hides
    /// warns, and a family without SIMD paths does not.
    #[test]
    fn cpu_paths_warn_when_a_path_falls_back() {
        use crate::engine::kernel::Isa;
        let paths =
            |scan, rejected: &'static [Isa], unorm8, expected| {
                CpuPaths {
                    scan,
                    rejected,
                    halves: Some("F16C"),
                    unorm8,
                    simd_expected: expected,
                }
            };
        let all = cpu_paths_check(&paths(
            Isa::Avx2,
            &[],
            Some("AVX2 + FMA"),
            true,
        ));
        assert_eq!(status_of(&all), "ok");
        assert!(all.2.contains("f8unit conversion: AVX2 + FMA"));
        let hidden =
            cpu_paths_check(&paths(Isa::Scalar, &[], None, true));
        assert_eq!(status_of(&hidden), "warn");
        assert!(
            hidden.3.as_deref().unwrap_or("").contains("-cpu host")
        );
        let rejected = cpu_paths_check(&paths(
            Isa::Scalar,
            &[Isa::Avx512],
            Some("AVX2 + FMA"),
            true,
        ));
        assert_eq!(status_of(&rejected), "warn");
        assert!(rejected.2.contains("Avx512"));
        let none =
            cpu_paths_check(&paths(Isa::Scalar, &[], None, false));
        assert_eq!(status_of(&none), "ok");
    }

    fn status_of(row: &DoctorRow) -> &str {
        &row.1
    }

    #[test]
    fn preload_list_is_read_like_postgres_writes_it() {
        assert!(is_preloaded("pg_cubelet"));
        assert!(is_preloaded("pg_stat_statements, pg_cubelet"));
        assert!(is_preloaded("\"pg_cubelet\",auto_explain"));
        assert!(is_preloaded("pg_cubelet.so"));
        assert!(!is_preloaded(""));
        assert!(!is_preloaded("pg_cubelet_other,cubelet"));
    }

    #[test]
    fn a_version_mismatch_or_unreadable_catalog_warns() {
        let same = version_check("0.14.0", Some("0.14.0".into()));
        assert_eq!(status_of(&same), "ok");
        let old = version_check("0.14.0", Some("0.13.0".into()));
        assert_eq!(status_of(&old), "warn");
        assert!(old.2.contains("0.13.0"), "{}", old.2);
        assert_eq!(status_of(&version_check("0.14.0", None)), "warn");
    }

    #[test]
    fn a_missing_preload_warns_only_when_maintenance_needs_the_worker()
     {
        assert_eq!(status_of(&preload_check(Some(true), true)), "ok");
        assert_eq!(
            status_of(&preload_check(Some(false), false)),
            "ok"
        );
        assert_eq!(
            status_of(&preload_check(Some(false), true)),
            "warn"
        );
        assert_eq!(status_of(&preload_check(None, false)), "warn");
    }

    #[test]
    fn a_stopped_launcher_warns_only_when_maintenance_needs_it() {
        assert_eq!(
            status_of(&worker_check(true, true, Some(true), true)),
            "ok"
        );
        assert_eq!(
            status_of(&worker_check(false, true, Some(true), false)),
            "ok"
        );
        let off = worker_check(false, false, Some(true), true);
        assert_eq!(status_of(&off), "warn");
        assert!(off.3.unwrap().contains("worker_enabled"));
        let not_preloaded =
            worker_check(false, true, Some(false), true);
        assert!(
            not_preloaded.2.contains("not preloaded"),
            "{not_preloaded:?}"
        );
    }

    #[test]
    fn missing_opclasses_fail_with_the_remedy_for_the_cause() {
        let all = [VECTOR_OPCLASSES, HALFVEC_OPCLASSES].concat();
        assert_eq!(
            status_of(&opclass_check(true, &all, vec![])),
            "ok"
        );
        let without_vector =
            opclass_check(false, &all, vec!["vector_l2_ops".into()]);
        assert_eq!(status_of(&without_vector), "fail");
        assert!(
            without_vector
                .3
                .unwrap()
                .contains("CREATE EXTENSION vector")
        );
        let with_vector =
            opclass_check(true, &all, vec!["vector_l2_ops".into()]);
        assert!(
            with_vector.3.unwrap().contains("_install_opclasses")
        );
        let without_halfvec = opclass_check(
            true,
            &all,
            HALFVEC_OPCLASSES.map(String::from).to_vec(),
        );
        assert_eq!(status_of(&without_halfvec), "warn");
        assert!(
            without_halfvec.3.unwrap().contains("_install_opclasses")
        );
    }

    #[test]
    fn unservable_indexes_fail_and_name_the_way_out() {
        let healthy = Indexes {
            total: 2,
            ..Indexes::default()
        };
        assert_eq!(status_of(&index_format_check(&healthy)), "ok");

        let stale = Indexes {
            stale: vec!["public.a".into()],
            busy: vec!["public.b".into()],
            ..Indexes::default()
        };
        let row = index_format_check(&stale);
        assert_eq!(status_of(&row), "fail");
        let hint = row.3.unwrap();
        assert!(
            hint.contains("reindex_native_indexes")
                && !hint.contains("REINDEX INDEX"),
            "{hint}"
        );

        let unreadable = Indexes {
            unreadable: vec!["public.c".into()],
            ..Indexes::default()
        };
        let row = index_format_check(&unreadable);
        assert_eq!(status_of(&row), "fail");
        assert!(row.2.contains("public.c"));
        let hint = row.3.unwrap();
        assert!(
            hint.contains("REINDEX INDEX")
                && !hint.contains("reindex_native_indexes"),
            "{hint}"
        );

        let busy = Indexes {
            busy: vec!["public.b".into()],
            ..Indexes::default()
        };
        assert_eq!(status_of(&index_format_check(&busy)), "warn");
    }

    #[test]
    fn a_parked_schedule_fails_and_an_unreadable_table_warns() {
        let parked = Schedules {
            count: Some(2),
            parked: vec!["public.idx".into()],
        };
        let row = maintenance_check(&parked, true);
        assert_eq!(status_of(&row), "fail");
        assert!(row.3.unwrap().contains("schedule_maintenance"));
        assert_eq!(
            status_of(&maintenance_check(
                &Schedules::default(),
                false
            )),
            "warn"
        );
        let healthy = Schedules {
            count: Some(0),
            parked: vec![],
        };
        assert!(
            maintenance_check(&healthy, false)
                .2
                .contains("auto_maintain is off")
        );
    }
}
