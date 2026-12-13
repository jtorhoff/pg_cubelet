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
    rows.push(cpu_paths_check(&CpuPaths::read()));
    rows
}

/// One SIMD path: what it serves, the path this backend runs (`None`:
/// the scalar code), and whether this build has one for the CPU
/// family (the CPU may still lack its features).
struct CpuPath {
    what: &'static str,
    name: Option<&'static str>,
    built: bool,
}

/// The SIMD paths this backend runs.
struct CpuPaths {
    /// The scan kernel, the exact distances, `halfvec`'s conversion
    /// and `precision = f8unit`'s.
    paths: Vec<CpuPath>,
    /// Paths that disagreed with the scalar one on their check in
    /// this backend, and are not used.
    rejected: Vec<&'static str>,
    /// The x86_64 features a path needs that the CPU lacks.
    missing: Vec<&'static str>,
    /// The CPU the library was built for, when that fixes the paths
    /// at build time (`target-cpu=x86-64-v3`): then a CPU without
    /// them cannot load it at all.
    built_for: Option<&'static str>,
}

impl CpuPaths {
    fn read() -> Self {
        use crate::engine::{distance::Kernel, kernel};
        let scan = kernel::detect();
        let distance = Kernel::best();
        let paths = vec![
            CpuPath {
                what: "scan",
                name: (scan != kernel::Isa::Scalar)
                    .then(|| scan.name()),
                built: kernel::SIMD_BUILT,
            },
            CpuPath {
                what: "distance",
                name: (distance != Kernel::Scalar)
                    .then(|| distance.label()),
                built: kernel::SIMD_BUILT,
            },
            CpuPath {
                what: "halfvec conversion",
                name: crate::vector::halves_cpu_path(),
                built: crate::vector::HALVES_CPU_BUILT,
            },
            CpuPath {
                what: "f8unit conversion",
                name: crate::vector::unorm8_cpu_path(),
                built: crate::vector::UNORM8_CPU_BUILT,
            },
        ];
        let rejected = kernel::rejected()
            .iter()
            .map(|isa| isa.name())
            .chain(Kernel::rejected().iter().map(|k| k.label()))
            .collect();
        Self {
            paths,
            rejected,
            missing: missing_x86_features(),
            built_for: cfg!(target_feature = "avx2")
                .then_some("x86-64-v3"),
        }
    }
}

/// The x86_64 features a SIMD path needs that this CPU lacks.
#[cfg(target_arch = "x86_64")]
fn missing_x86_features() -> Vec<&'static str> {
    [
        ("AVX", is_x86_feature_detected!("avx")),
        ("AVX2", is_x86_feature_detected!("avx2")),
        ("FMA", is_x86_feature_detected!("fma")),
        ("F16C", is_x86_feature_detected!("f16c")),
    ]
    .into_iter()
    .filter(|&(_, has)| !has)
    .map(|(name, _)| name)
    .collect()
}

#[cfg(not(target_arch = "x86_64"))]
fn missing_x86_features() -> Vec<&'static str> {
    Vec::new()
}

/// `ok` with the paths; `warn` when a path disagreed with the scalar
/// one on its check (the next one serves), or the CPU (or VM) hides
/// the features a built path needs, so that path takes the slower
/// scalar code: the answers are the same either way.
fn cpu_paths_check(paths: &CpuPaths) -> DoctorRow {
    let mut detail = paths
        .paths
        .iter()
        .map(|p| {
            format!("{}: {}", p.what, p.name.unwrap_or("scalar"))
        })
        .collect::<Vec<_>>()
        .join("; ");
    match paths.built_for {
        Some(cpu) => detail.push_str(&format!(
            "; built for {cpu}, so fixed at build time (a CPU \
             without its features cannot load the library)"
        )),
        None => detail.push_str("; chosen at runtime"),
    }
    let mut problems = Vec::new();
    let mut hints = Vec::new();
    if !paths.rejected.is_empty() {
        problems.push(format!(
            "{} failed the check against the scalar path in this \
             backend and {} not used",
            paths.rejected.join(", "),
            if paths.rejected.len() == 1 {
                "is"
            } else {
                "are"
            }
        ));
        hints.push(
            "the next path gives the answers; report SELECT \
             version() and the CPU model (/proc/cpuinfo on Linux) \
             as a bug"
                .to_string(),
        );
    }
    let fallen: Vec<&str> = paths
        .paths
        .iter()
        .filter(|p| p.built && p.name.is_none())
        .map(|p| p.what)
        .collect();
    if !fallen.is_empty() {
        let lacks = if paths.missing.is_empty() {
            String::new()
        } else {
            format!(": the CPU lacks {}", paths.missing.join(", "))
        };
        problems.push(format!(
            "{} {} the scalar code{lacks}",
            fallen.join(", "),
            if fallen.len() == 1 {
                "takes"
            } else {
                "take"
            }
        ));
        if !paths.missing.is_empty() {
            hints.push(format!(
                "the answers are the same, only slower; on a VM, \
                 expose the host CPU's {} (e.g. -cpu host)",
                paths.missing.join(", ")
            ));
        }
    }
    if problems.is_empty() {
        return ok("cpu_paths", detail);
    }
    row(
        "cpu_paths",
        "warn",
        format!("{detail}; {}", problems.join("; ")),
        Some(&hints.join("; ")),
    )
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

    /// x86_64 paths, all on unless the case says.
    fn x86(names: [Option<&'static str>; 4]) -> CpuPaths {
        let whats = [
            "scan",
            "distance",
            "halfvec conversion",
            "f8unit conversion",
        ];
        CpuPaths {
            paths: whats
                .into_iter()
                .zip(names)
                .map(|(what, name)| CpuPath {
                    what,
                    name,
                    built: true,
                })
                .collect(),
            rejected: Vec::new(),
            missing: Vec::new(),
            built_for: None,
        }
    }

    const ALL: [Option<&str>; 4] = [
        Some("AVX2"),
        Some("AVX2 + FMA"),
        Some("F16C"),
        Some("AVX2 + FMA"),
    ];

    /// Every path in the detail, and how it was chosen.
    #[test]
    fn cpu_paths_name_every_path() {
        let all = cpu_paths_check(&x86(ALL));
        assert_eq!(status_of(&all), "ok");
        for part in [
            "scan: AVX2",
            "distance: AVX2 + FMA",
            "halfvec conversion: F16C",
            "f8unit conversion: AVX2 + FMA",
            "chosen at runtime",
        ] {
            assert!(all.2.contains(part), "{part}: {all:?}");
        }
        let v3 = cpu_paths_check(&CpuPaths {
            built_for: Some("x86-64-v3"),
            ..x86(ALL)
        });
        assert_eq!(status_of(&v3), "ok");
        assert!(v3.2.contains("built for x86-64-v3"), "{v3:?}");
    }

    /// Each path the CPU falls back on warns alone, naming it and
    /// the features the CPU lacks; a family the build has no paths
    /// for does not.
    #[test]
    fn cpu_paths_warn_for_each_path_a_cpu_hides() {
        for i in 0..4 {
            let mut names = ALL;
            names[i] = None;
            let row = cpu_paths_check(&CpuPaths {
                missing: vec!["FMA"],
                ..x86(names)
            });
            assert_eq!(status_of(&row), "warn", "{row:?}");
            let what = x86(ALL).paths[i].what;
            assert!(
                row.2.contains(&format!(
                    "{what} takes the scalar code"
                )),
                "{row:?}"
            );
            assert!(row.2.contains("the CPU lacks FMA"), "{row:?}");
            let hint = row.3.as_deref().unwrap_or("");
            assert!(
                hint.contains("expose the host CPU's FMA"),
                "{hint}"
            );
        }
        let mut none = x86([None; 4]);
        for path in &mut none.paths {
            path.built = false;
        }
        assert_eq!(status_of(&cpu_paths_check(&none)), "ok");
    }

    /// A rejected path warns with its name and the hint to report it,
    /// alongside a path the CPU hides.
    #[test]
    fn cpu_paths_report_a_rejected_path_and_a_hidden_one() {
        let mut names = ALL;
        names[2] = None;
        let row = cpu_paths_check(&CpuPaths {
            rejected: vec!["AVX-512"],
            missing: vec!["F16C"],
            ..x86(names)
        });
        assert_eq!(status_of(&row), "warn");
        assert!(
            row.2.contains("AVX-512 failed the check"),
            "{row:?}"
        );
        assert!(
            row.2
                .contains("halfvec conversion takes the scalar code"),
            "{row:?}"
        );
        let hint = row.3.as_deref().unwrap_or("");
        assert!(hint.contains("report SELECT version()"), "{hint}");
        assert!(
            hint.contains("expose the host CPU's F16C"),
            "{hint}"
        );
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
