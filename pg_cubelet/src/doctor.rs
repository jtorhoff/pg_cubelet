//! Implementation of `cubelet.doctor`: one row per install/health
//! check. Runs as the caller and never raises for something it can
//! report; what the caller cannot see is a `warn`, not a `fail`.

#![forbid(unsafe_code)]

use pgrx::{pg_sys, spi::Spi};

use crate::{
    gucs::{AUTO_MAINTAIN, AUTO_REINDEX, WORKER_ENABLED},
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
    let indexes = Indexes::read();
    let auto_maintain = AUTO_MAINTAIN.get();
    let auto_reindex = AUTO_REINDEX.get();
    let wants_worker = auto_maintain
        && schedules.count.is_none_or(|n| n > 0)
        || auto_reindex
            && indexes.as_ref().map_or(true, |i| !i.stale.is_empty());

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

    let launcher = worker::launcher_lock_held();
    // Rebuilding once the extension is updated: until then the
    // worker idles (`worker_version().idle`).
    let rebuilding =
        auto_reindex && launcher && !worker::worker_version().2;
    let listed = indexes.as_ref().map_err(String::as_str);
    rows.push(index_format_check(listed, rebuilding));
    rows.push(calibration_check(listed));
    rows.push(worker_check(
        launcher,
        WORKER_ENABLED.get(),
        preloaded,
        wants_worker,
    ));
    rows.push(worker_slots_check(
        WORKER_ENABLED.get() && preloaded != Some(false),
        crate::pg::max_worker_processes(),
        crate::gucs::MAX_REBUILD_WORKERS.get(),
    ));
    rows.push(maintenance_check(&schedules, auto_maintain));
    rows.push(cpu_paths_check(&CpuPaths::read()));

    rows
}

/// What one SIMD path runs in this backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Runs {
    /// This build has no SIMD path for this CPU family.
    NotBuilt,
    /// This build has one, but the backend takes the scalar code.
    Scalar,
    Simd(&'static str),
}

impl Runs {
    fn of(
        built: bool,
        name: Option<&'static str>,
    ) -> Self {
        match (built, name) {
            (_, Some(name)) => Runs::Simd(name),
            (true, None) => Runs::Scalar,
            (false, None) => Runs::NotBuilt,
        }
    }
}

/// One SIMD path: what it serves and what it runs.
struct CpuPath {
    what: &'static str,
    runs: Runs,
    /// Its SIMD paths that disagreed with the scalar one on their
    /// check in this process, and are not used. A path on the
    /// scalar code that lacks no feature and rejected one is named
    /// by its rejection alone.
    rejected: Vec<&'static str>,
    /// The x86_64 features its narrowest SIMD path needs that this
    /// CPU lacks.
    lacks: Vec<&'static str>,
}

/// The SIMD paths this backend runs.
struct CpuPaths {
    /// The scan kernel, the exact distances (list ranking, rescore,
    /// exact scans, inserts, calibration, k-means' norms), k-means'
    /// assignment tile and the halves conversion (`halfvec` rows).
    paths: Vec<CpuPath>,
    chosen: Chosen,
}

/// How this build chooses the paths' SIMD, by CPU family.
#[derive(Debug, PartialEq, Eq)]
enum Chosen {
    /// x86_64: the features the build assumes, and the rest of
    /// those the paths check, which it checks at runtime. See
    /// [`runtime`].
    Runtime {
        assumed: Vec<&'static str>,
        at_runtime: Vec<&'static str>,
    },
    /// The SIMD every CPU of the family has (NEON on aarch64):
    /// nothing is checked at runtime.
    Baseline(&'static str),
    /// The family has no SIMD paths.
    Nothing,
}

/// An x86_64 feature that a build may assume or a path checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Feature {
    Sse42,
    Popcnt,
    Avx,
    Avx2,
    Fma,
    F16c,
    Avx512f,
    Avx512bw,
    Avx512vpopcntdq,
}

impl Feature {
    const ALL: [Feature; 9] = [
        Feature::Sse42,
        Feature::Popcnt,
        Feature::Avx,
        Feature::Avx2,
        Feature::Fma,
        Feature::F16c,
        Feature::Avx512f,
        Feature::Avx512bw,
        Feature::Avx512vpopcntdq,
    ];

    /// As the detail shows it. The detail joins names with ", ",
    /// so none may hold it (the pg_test splits on it).
    fn name(self) -> &'static str {
        match self {
            Feature::Sse42 => "SSE4.2",
            Feature::Popcnt => "POPCNT",
            Feature::Avx => "AVX",
            Feature::Avx2 => "AVX2",
            Feature::Fma => "FMA",
            Feature::F16c => "F16C",
            Feature::Avx512f => "AVX-512F",
            Feature::Avx512bw => "AVX-512BW",
            Feature::Avx512vpopcntdq => "AVX-512 VPOPCNTDQ",
        }
    }

    /// The feature `rust` names, as `target_feature` and
    /// `is_x86_feature_detected!` spell it.
    fn of(rust: &str) -> Feature {
        match rust {
            "sse4.2" => Feature::Sse42,
            "popcnt" => Feature::Popcnt,
            "avx" => Feature::Avx,
            "avx2" => Feature::Avx2,
            "fma" => Feature::Fma,
            "f16c" => Feature::F16c,
            "avx512f" => Feature::Avx512f,
            "avx512bw" => Feature::Avx512bw,
            "avx512vpopcntdq" => Feature::Avx512vpopcntdq,
            // internal
            _ => panic!("pg_cubelet: no doctor name for {rust}"),
        }
    }

    /// Whether the build assumes it (its target enables it).
    fn assumed(self) -> bool {
        match self {
            Feature::Sse42 => cfg!(target_feature = "sse4.2"),
            Feature::Popcnt => cfg!(target_feature = "popcnt"),
            Feature::Avx => cfg!(target_feature = "avx"),
            Feature::Avx2 => cfg!(target_feature = "avx2"),
            Feature::Fma => cfg!(target_feature = "fma"),
            Feature::F16c => cfg!(target_feature = "f16c"),
            Feature::Avx512f => cfg!(target_feature = "avx512f"),
            Feature::Avx512bw => cfg!(target_feature = "avx512bw"),
            Feature::Avx512vpopcntdq => {
                cfg!(target_feature = "avx512vpopcntdq")
            }
        }
    }

    /// Whether this CPU has it.
    #[cfg(target_arch = "x86_64")]
    fn present(self) -> bool {
        match self {
            Feature::Sse42 => is_x86_feature_detected!("sse4.2"),
            Feature::Popcnt => is_x86_feature_detected!("popcnt"),
            Feature::Avx => is_x86_feature_detected!("avx"),
            Feature::Avx2 => is_x86_feature_detected!("avx2"),
            Feature::Fma => is_x86_feature_detected!("fma"),
            Feature::F16c => is_x86_feature_detected!("f16c"),
            Feature::Avx512f => is_x86_feature_detected!("avx512f"),
            Feature::Avx512bw => {
                is_x86_feature_detected!("avx512bw")
            }
            Feature::Avx512vpopcntdq => {
                is_x86_feature_detected!("avx512vpopcntdq")
            }
        }
    }
}

/// What each path's narrowest SIMD path checks, as its module
/// exports it.
struct Needs {
    scan: &'static [&'static str],
    distance: &'static [&'static str],
    tile: &'static [&'static str],
    halves: &'static [&'static str],
}

impl Needs {
    fn read() -> Self {
        use crate::engine::{distance, kernel};
        // Distance's narrowest SIMD path. NEON, aarch64's baseline,
        // needs nothing.
        #[cfg(target_arch = "x86_64")]
        let distance = distance::Kernel::Avx2.needs();
        #[cfg(not(target_arch = "x86_64"))]
        let distance: &[&str] = &[];

        Needs {
            scan: kernel::needs(kernel::Isa::Avx2),
            distance,
            tile: distance::TILE_NEEDS,
            halves: crate::vector::HALVES_CPU_NEEDS,
        }
    }

    /// Every feature any path checks: these and the wider paths'.
    fn checked(&self) -> Vec<Feature> {
        use crate::engine::{distance::Kernel, kernel};
        let wider = Kernel::ALL
            .iter()
            .map(|k| k.needs())
            .chain([kernel::needs(kernel::Isa::Avx512)]);

        [self.scan, self.distance, self.tile, self.halves]
            .into_iter()
            .chain(wider)
            .flatten()
            .map(|rust| Feature::of(rust))
            .collect()
    }
}

impl CpuPaths {
    fn read() -> Self {
        use crate::engine::{distance, distance::Kernel, kernel};
        use crate::vector;
        let needs = Needs::read();
        let scan = kernel::detect();
        let best = Kernel::best();
        let simd = cfg!(any(
            target_arch = "x86_64",
            target_arch = "aarch64"
        ));
        let paths = vec![
            CpuPath {
                what: "scan",
                runs: Runs::of(
                    kernel::SIMD_BUILT,
                    (scan != kernel::Isa::Scalar)
                        .then(|| scan.name()),
                ),
                rejected: kernel::rejected()
                    .iter()
                    .map(|isa| isa.name())
                    .collect(),
                lacks: lacks(needs.scan),
            },
            CpuPath {
                what: "distance",
                runs: Runs::of(
                    Kernel::ALL.len() > 1,
                    (best != Kernel::Scalar).then(|| best.name()),
                ),
                rejected: Kernel::rejected()
                    .iter()
                    .map(|k| k.name())
                    .collect(),
                lacks: lacks(needs.distance),
            },
            CpuPath {
                what: "k-means",
                runs: Runs::of(simd, distance::dot_tile_path()),
                rejected: Vec::new(),
                lacks: lacks(needs.tile),
            },
            CpuPath {
                what: "f16 conversion",
                runs: Runs::of(
                    vector::HALVES_CPU_BUILT,
                    vector::halves_cpu_path(),
                ),
                rejected: vector::halves_cpu_rejected()
                    .into_iter()
                    .collect(),
                lacks: lacks(needs.halves),
            },
        ];
        let chosen = if cfg!(target_arch = "x86_64") {
            runtime(Feature::assumed, &needs.checked())
        } else if cfg!(target_arch = "aarch64") {
            Chosen::Baseline("NEON")
        } else {
            Chosen::Nothing
        };

        Self { paths, chosen }
    }
}

/// What an x86_64 build assumes, and which of the features the
/// paths check (`checked`) it leaves to runtime.
///
/// A build assumes every feature its target enables, and the
/// compiler may use them anywhere in the library. So a CPU without
/// one crashes Postgres. x86-64-v2 assumes SSE4.2 and POPCNT. v3
/// adds AVX, AVX2, FMA and F16C. v4 adds AVX-512F and AVX-512BW
/// (and CD, DQ and VL, which no path checks), but not AVX-512
/// VPOPCNTDQ. A check of an assumed feature folds to true; the
/// rest are made at runtime.
fn runtime(
    assumed: impl Fn(Feature) -> bool,
    checked: &[Feature],
) -> Chosen {
    let named = |keep: &dyn Fn(Feature) -> bool| {
        Feature::ALL
            .into_iter()
            .filter(|&f| keep(f))
            .map(Feature::name)
            .collect()
    };

    Chosen::Runtime {
        assumed: named(&|f| assumed(f)),
        at_runtime: named(&|f| checked.contains(&f) && !assumed(f)),
    }
}

/// Of the features `needs` names, those this CPU lacks.
#[cfg(target_arch = "x86_64")]
fn lacks(needs: &[&str]) -> Vec<&'static str> {
    needs
        .iter()
        .map(|rust| Feature::of(rust))
        .filter(|f| !f.present())
        .map(Feature::name)
        .collect()
}

#[cfg(not(target_arch = "x86_64"))]
fn lacks(_: &[&str]) -> Vec<&'static str> {
    Vec::new()
}

const REPORT_A_BUG: &str = "report SELECT version() and the CPU \
                            model (/proc/cpuinfo on Linux) as a bug";

/// `ok` with the paths; `warn` when a path disagreed with the scalar
/// one on its check (the next narrower one serves), or a built path
/// takes the slower scalar code: the CPU (or VM) hides its features,
/// or, with them present, a bug. The answers are the same either way.
fn cpu_paths_check(paths: &CpuPaths) -> DoctorRow {
    let mut detail = paths
        .paths
        .iter()
        .map(|p| match p.runs {
            Runs::Simd(name) => format!("{}: {name}", p.what),
            _ => format!("{}: scalar", p.what),
        })
        .collect::<Vec<_>>()
        .join("; ");
    match &paths.chosen {
        Chosen::Runtime {
            assumed,
            at_runtime,
        } => {
            if !assumed.is_empty() {
                detail.push_str(&format!(
                    "; built assuming at least {} (on a CPU without \
                     them the library crashes Postgres)",
                    assumed.join(", ")
                ));
            }
            if !at_runtime.is_empty() {
                detail.push_str(&format!(
                    "; features detected at runtime: {}",
                    at_runtime.join(", ")
                ));
            }
        }
        Chosen::Baseline(simd) => {
            detail
                .push_str(&format!("; {simd} is the CPU's baseline"));
        }
        Chosen::Nothing => {}
    }
    let mut problems = Vec::new();
    let mut hints = Vec::new();
    let rejected: Vec<String> = paths
        .paths
        .iter()
        .flat_map(|p| {
            p.rejected.iter().map(|r| format!("{} {r}", p.what))
        })
        .collect();
    if !rejected.is_empty() {
        problems.push(format!(
            "{} failed the check against the scalar path in this \
             process and {} not used",
            rejected.join(", "),
            if rejected.len() == 1 {
                "is"
            } else {
                "are"
            }
        ));
        hints.push(format!(
            "the next narrower path (scalar at worst) gives the \
             answers; {REPORT_A_BUG}"
        ));
    }
    // The fallen paths, grouped by the features they lack. One
    // whose features are present and whose SIMD paths all failed
    // their check is named above.
    let mut fallen: Vec<(&[&str], Vec<&str>)> = Vec::new();
    let unnamed = |p: &&CpuPath| {
        p.runs == Runs::Scalar
            && !(p.lacks.is_empty() && !p.rejected.is_empty())
    };
    for p in paths.paths.iter().filter(unnamed) {
        match fallen.iter_mut().find(|(l, _)| *l == &p.lacks[..]) {
            Some((_, whats)) => whats.push(p.what),
            None => fallen.push((&p.lacks, vec![p.what])),
        }
    }
    let mut missing: Vec<&str> = Vec::new();
    let mut unexplained = false;
    for (lacks, whats) in &fallen {
        let verb = if whats.len() == 1 {
            "takes"
        } else {
            "take"
        };
        let why = if lacks.is_empty() {
            unexplained = true;
            String::new()
        } else {
            format!(": the CPU lacks {}", lacks.join(", "))
        };
        problems.push(format!(
            "{} {verb} the scalar code{why}",
            whats.join(", ")
        ));
        for f in lacks.iter() {
            if !missing.contains(f) {
                missing.push(f);
            }
        }
    }
    if !missing.is_empty() {
        hints.push(format!(
            "the answers are the same, only slower; on a VM, expose \
             the host CPU's {} (e.g. -cpu host)",
            missing.join(", ")
        ));
    }
    if unexplained && rejected.is_empty() {
        hints.push(format!(
            "the CPU has the features: the answers are the same, \
             only slower; {REPORT_A_BUG}"
        ));
    }
    if problems.is_empty() {
        return ok("cpu_paths", detail);
    }
    debug_assert!(!hints.is_empty(), "a warn names its next step");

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
    /// Invalid and ready, of an older format: a leftover copy of a
    /// rebuild cut short, which the worker never rebuilds.
    stale_invalid: Vec<String>,
    /// Any other block 0 this build cannot read (a newer format, an
    /// unknown layout tag): offline until REINDEX.
    unreadable: Vec<String>,
    /// Clustered, on the uncalibrated defaults: its last build
    /// found too few live rows.
    uncalibrated: Vec<String>,
    /// Not checked for that: the caller may not `SELECT` from the
    /// table.
    calibration_unseen: Vec<String>,
    busy: Vec<String>,
}

/// An index [`Indexes::read`] lists.
#[derive(Debug)]
pub(crate) struct Listed {
    oid: pg_sys::Oid,
    /// `schema.index`, quoted.
    name: String,
    state: State,
}

/// What [`Listed`] says of an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Valid,
    /// Invalid, no build running.
    Invalid,
    /// Invalid, and a build the caller sees runs on its table: its
    /// copy.
    Building,
    /// Invalid, and a build the caller may not see runs: perhaps
    /// its copy.
    Unseen,
}

impl State {
    /// From `indisvalid` and the listing's two build columns.
    fn of(
        valid: bool,
        building: bool,
        unseen: bool,
    ) -> Self {
        match (valid, building, unseen) {
            (true, ..) => Self::Valid,
            (false, true, _) => Self::Building,
            (false, false, true) => Self::Unseen,
            (false, false, false) => Self::Invalid,
        }
    }
}

/// Runs the listing in a subtransaction: an ERROR (a lock timeout,
/// out of memory) becomes the failure `index_format` reports, so
/// the other rows still come. A cancel, which a statement timeout
/// is too, and a termination (57P01, 57P02, 57P04, 57P05; not
/// 57P03, which says only "try later") are raised again. On a
/// standby a recovery conflict ends the session here, as in any
/// subtransaction.
pub(crate) fn guarded(
    run: impl FnOnce() -> Result<Vec<Listed>, String>
    + std::panic::UnwindSafe
) -> Result<Vec<Listed>, String> {
    match crate::guard::isolated_unless(
        run,
        crate::guard::Caught::ends_the_call,
    ) {
        Ok(listed) => listed,
        Err(caught) => Err(format!(
            "{} (SQLSTATE {})",
            caught.message,
            crate::guard::sqlstate(caught.code)
        )),
    }
}

impl Indexes {
    /// `Err`: the catalog query failed, nothing is known.
    fn read() -> Result<Self, String> {
        let listed = guarded(|| {
            Spi::connect(|client| {
                client
                    .select(
                        r#"
                            WITH building AS (
                                SELECT p.relid
                                FROM
                                    pg_catalog
                                    .pg_stat_progress_create_index
                                    AS p
                                JOIN
                                    pg_catalog.pg_database AS d
                                    ON d.oid = p.datid
                                WHERE
                                    d.datname
                                    = pg_catalog.current_database()
                            )
                            SELECT
                                c.oid,
                                pg_catalog.quote_ident(n.nspname) ||
                                    '.' || pg_catalog.quote_ident(
                                    c.relname) AS name,
                                x.indisvalid,
                                -- A rebuild owns its invalid copy.
                                NOT x.indisvalid AND EXISTS (
                                    SELECT 1
                                    FROM building AS b
                                    WHERE b.relid = x.indrelid
                                ) AS building,
                                -- A build the caller may not see.
                                NOT x.indisvalid AND EXISTS (
                                    SELECT 1
                                    FROM building AS b
                                    WHERE b.relid IS NULL
                                ) AS unseen
                            FROM
                                pg_catalog.pg_class AS c
                            JOIN
                                pg_catalog.pg_namespace AS n
                                ON n.oid = c.relnamespace
                            JOIN
                                pg_catalog.pg_am AS a
                                ON a.oid = c.relam
                            JOIN
                                pg_catalog.pg_index AS x
                                ON x.indexrelid = c.oid
                            WHERE
                                a.amname = 'cubelet'
                                AND c.relkind = 'i'
                                -- A concurrent build's index has
                                -- no metapage until it is built; a
                                -- swapped-out copy is not ready.
                                AND (
                                    x.indisready
                                    OR NOT x.indisvalid
                                )
                            ORDER BY n.nspname, c.relname
                        "#,
                        None,
                        &[],
                    )
                    .map_err(|e| e.to_string())
                    .and_then(|rows| {
                        rows.map(|row| {
                            (|| {
                                let flag = |column: &str| {
                                    row.get_by_name::<bool, _>(column)
                                        .ok()
                                        .flatten()
                                };
                                let oid = row
                                    .get_by_name::<pg_sys::Oid, _>(
                                        "oid",
                                    )
                                    .ok()
                                    .flatten()?;

                                Some(Listed {
                                    oid,
                                    name: row
                                        .get_by_name::<String, _>(
                                            "name",
                                        )
                                        .ok()
                                        .flatten()?,
                                    state: State::of(
                                        flag("indisvalid")?,
                                        flag("building")?,
                                        flag("unseen")?,
                                    ),
                                })
                            })()
                            .ok_or_else(|| {
                                "a row could not be decoded"
                                    .to_owned()
                            })
                        })
                        .collect()
                    })
            })
        });
        let mut indexes = Indexes::default();
        const LOCK: pg_sys::LOCKMODE =
            pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        for Listed { oid, name, state } in listed? {
            if state == State::Building {
                continue;
            }
            let valid = state == State::Valid;
            // Perhaps that build's copy, which only its owner sees.
            if state == State::Unseen
                || !crate::pg::try_lock_relation(oid, LOCK)
            {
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
            // An unbuilt copy: nothing to read yet.
            if !valid && open.index().n_blocks() == 0 {
                drop(open);
                crate::pg::unlock_relation(oid, LOCK);
                continue;
            }
            let readable = metapage::describe_format(peeked).1;
            // The check `index_calibration` makes.
            let may_read = crate::catalog::has_select_privilege(
                open.index().table_oid(),
            ) == Some(true);
            let uncalibrated =
                may_read && metapage::peek_too_few_live(open.index());
            drop(open);
            indexes.total += 1;
            if peeked.is_some_and(|stored| stored.is_older()) {
                if valid {
                    indexes.stale.push(name)
                } else {
                    indexes.stale_invalid.push(name)
                }
            } else if !readable {
                indexes.unreadable.push(name)
            } else if !valid {
                // No scan uses it: its calibration is moot, and a
                // REINDEX of a leftover copy would keep it.
            } else if uncalibrated {
                indexes.uncalibrated.push(name)
            } else if !may_read {
                indexes.calibration_unseen.push(name)
            }
        }

        Ok(indexes)
    }
}

/// `rebuilding`: the worker rebuilds the stale indexes
/// (`cubelet.auto_reindex` on, launcher up, versions in step).
fn index_format_check(
    indexes: Result<&Indexes, &str>,
    rebuilding: bool,
) -> DoctorRow {
    let indexes = match indexes {
        Ok(indexes) => indexes,
        Err(message) => {
            return fail(
                "index_format",
                format!("listing the indexes failed: {message}"),
                "the cause is in this row; a lock timeout or low \
                 memory passes, so run cubelet.doctor() again, else \
                 fix what it names",
            );
        }
    };
    if !indexes.stale.is_empty()
        || !indexes.stale_invalid.is_empty()
        || !indexes.unreadable.is_empty()
    {
        let mut detail = Vec::new();
        let mut hint = Vec::new();
        if !indexes.stale.is_empty() && rebuilding {
            detail.push(format!(
                "offline until the worker rebuilds them \
                 (cubelet.auto_reindex; an older format or page \
                 layout): {}",
                indexes.stale.join(", ")
            ));
            hint.push(
                "pg_stat_progress_create_index shows the rebuild, \
                 which needs a free max_worker_processes slot; the \
                 server log names what it waits for and has a \
                 failure's WARNING; SELECT * FROM \
                 cubelet.reindex_native_indexes() rebuilds by hand \
                 (runbook: Upgrading)",
            );
        } else if !indexes.stale.is_empty() {
            detail.push(format!(
                "offline until REINDEX (an older format or page \
                 layout): {}",
                indexes.stale.join(", ")
            ));
            hint.push(
                "SELECT * FROM cubelet.reindex_native_indexes() \
                 rebuilds the older ones (runbook: Upgrading), or \
                 turn cubelet.auto_reindex on, with the worker up",
            );
        }
        if !indexes.stale_invalid.is_empty() {
            detail.push(format!(
                "invalid and of an older format (a rebuild's \
                 leftover copy): {}",
                indexes.stale_invalid.join(", ")
            ));
            hint.push(if rebuilding && !indexes.stale.is_empty() {
                "the worker drops the copy of an index it rebuilt; \
                 DROP INDEX CONCURRENTLY IF EXISTS one that stays"
            } else {
                "DROP INDEX CONCURRENTLY each one"
            });
        }
        if !indexes.unreadable.is_empty() {
            detail.push(format!(
                "offline until REINDEX (a block 0 this build cannot \
                 read): {}",
                indexes.unreadable.join(", ")
            ));
            hint.push("REINDEX INDEX each unreadable one");
        }
        let detail = detail.join("; ");
        let hint = hint.join("; ");
        // Only stale indexes the worker is rebuilding are in
        // progress, not failed; its leftover copies are dropped.
        if rebuilding
            && indexes.unreadable.is_empty()
            && (indexes.stale_invalid.is_empty()
                || !indexes.stale.is_empty())
        {
            return warn("index_format", detail, &hint);
        }

        return fail("index_format", detail, &hint);
    }
    if !indexes.busy.is_empty() {
        return warn(
            "index_format",
            format!(
                "locked or perhaps being built, not checked: {}",
                indexes.busy.join(", ")
            ),
            "run cubelet.doctor() again once the REINDEX, build or \
             DDL holding them finishes",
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

/// Warns of indexes their last build left on the uncalibrated
/// defaults: too few of the table's rows were live.
fn calibration_check(indexes: Result<&Indexes, &str>) -> DoctorRow {
    let Ok(indexes) = indexes else {
        return warn(
            "calibration",
            "not checked, listing the indexes failed",
            "see index_format",
        );
    };
    let mut detail = Vec::new();
    let mut hint = Vec::new();
    if !indexes.uncalibrated.is_empty() {
        detail.push(format!(
            "on the uncalibrated defaults, too few rows were live at \
             the last build: {}",
            indexes.uncalibrated.join(", ")
        ));
        hint.push(
            "VACUUM each one's table once older transactions end, \
             then REINDEX INDEX CONCURRENTLY it",
        );
    }
    if !indexes.calibration_unseen.is_empty() {
        detail.push(format!(
            "not checked, no SELECT on the table: {}",
            indexes.calibration_unseen.join(", ")
        ));
        hint.push(
            "run cubelet.doctor() as a role that can SELECT from the \
             unchecked ones' tables",
        );
    }
    if detail.is_empty() {
        return ok(
            "calibration",
            "no index was left uncalibrated for too few live rows",
        );
    }

    warn("calibration", detail.join("; "), &hint.join("; "))
}

/// The worker runs scheduled maintenance and the rebuilds of stale
/// indexes only, so a stopped launcher matters only while an index
/// is scheduled and `cubelet.auto_maintain` is on (the default), or
/// a stale one waits and `cubelet.auto_reindex` is on.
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
            format!(
                "{detail}; scheduled maintenance and the rebuilds \
                 of stale indexes do not run"
            ),
            hint,
        )
    } else {
        ok(
            "worker",
            format!(
                "{detail} (nothing needs it: no scheduled \
                 maintenance or stale index is waiting)"
            ),
        )
    }
}

/// Whether `max_worker_processes` (`max`) leaves a slot for a
/// database's worker beside the launcher's own and the `reserve`
/// (`cubelet.max_rebuild_workers`) it keeps for stale rebuilds.
/// Moot unless the `launcher` can run (enabled and preloaded).
fn worker_slots_check(
    launcher: bool,
    max: i32,
    reserve: i32,
) -> DoctorRow {
    let room = i64::from(max) - 1 - i64::from(reserve);
    if !launcher {
        return ok(
            "worker_slots",
            "not checked: the launcher does not run (see worker)",
        );
    }
    if room < 1 {
        return fail(
            "worker_slots",
            format!(
                "max_worker_processes {max} leaves no slot for a \
                 database's worker beside the launcher and the \
                 {reserve} kept for stale rebuilds \
                 (cubelet.max_rebuild_workers)"
            ),
            "raise max_worker_processes (a restart), or lower \
             cubelet.max_rebuild_workers (a reload)",
        );
    }

    ok(
        "worker_slots",
        format!(
            "max_worker_processes {max}: the launcher, {reserve} \
             kept for stale rebuilds and up to {room} databases' \
             workers, less what parallel queries and other \
             extensions use"
        ),
    )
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

    const WHATS: [&str; 4] =
        ["scan", "distance", "k-means", "f16 conversion"];

    /// x86_64 paths: `Some` runs that SIMD path, `None` falls back
    /// to the scalar code (lacking nothing unless the case says).
    fn x86(names: [Option<&'static str>; 4]) -> CpuPaths {
        CpuPaths {
            paths: WHATS
                .into_iter()
                .zip(names)
                .map(|(what, name)| CpuPath {
                    what,
                    runs: Runs::of(true, name),
                    rejected: Vec::new(),
                    lacks: Vec::new(),
                })
                .collect(),
            chosen: Chosen::Runtime {
                assumed: Vec::new(),
                at_runtime: vec![
                    "AVX",
                    "AVX2",
                    "FMA",
                    "F16C",
                    "AVX-512F",
                    "AVX-512BW",
                    "AVX-512 VPOPCNTDQ",
                ],
            },
        }
    }

    const ALL: [Option<&str>; 4] = [
        Some("AVX2"),
        Some("AVX2 + FMA"),
        Some("AVX2 + FMA"),
        Some("F16C"),
    ];

    fn parts(row: &DoctorRow) -> Vec<&str> {
        row.2.split("; ").collect()
    }

    fn hint_of(row: &DoctorRow) -> &str {
        row.3.as_deref().unwrap_or("")
    }

    /// The parts after the paths' of `chosen`'s detail.
    fn how(chosen: Chosen) -> Vec<String> {
        let row = cpu_paths_check(&CpuPaths { chosen, ..x86(ALL) });
        assert_eq!(status_of(&row), "ok", "{row:?}");

        parts(&row)[WHATS.len()..]
            .iter()
            .map(|p| p.to_string())
            .collect()
    }

    fn split(
        assumed: &[&'static str],
        at_runtime: &[&'static str],
    ) -> Chosen {
        Chosen::Runtime {
            assumed: assumed.to_vec(),
            at_runtime: at_runtime.to_vec(),
        }
    }

    const CRASHES: &str =
        " (on a CPU without them the library crashes Postgres)";

    /// Every path in the detail, then how the build chose them.
    #[test]
    fn cpu_paths_name_every_path() {
        let all = cpu_paths_check(&x86(ALL));
        assert_eq!(status_of(&all), "ok");
        assert_eq!(
            parts(&all),
            [
                "scan: AVX2",
                "distance: AVX2 + FMA",
                "k-means: AVX2 + FMA",
                "f16 conversion: F16C",
                "features detected at runtime: AVX, AVX2, FMA, F16C, \
                 AVX-512F, AVX-512BW, AVX-512 VPOPCNTDQ",
            ]
        );
        assert_eq!(
            how(split(
                &["SSE4.2", "POPCNT"],
                &["AVX", "AVX2", "FMA", "F16C", "AVX-512F"],
            )),
            [
                format!(
                    "built assuming at least SSE4.2, \
                     POPCNT{CRASHES}"
                ),
                "features detected at runtime: AVX, AVX2, FMA, F16C, \
                 AVX-512F"
                    .to_string(),
            ]
        );
        assert_eq!(
            how(split(
                &["AVX", "AVX2", "FMA", "F16C"],
                &["AVX-512F", "AVX-512BW", "AVX-512 VPOPCNTDQ"],
            )),
            [
                format!(
                    "built assuming at least AVX, AVX2, FMA, F16C\
                     {CRASHES}"
                ),
                "features detected at runtime: AVX-512F, AVX-512BW, \
                 AVX-512 VPOPCNTDQ"
                    .to_string(),
            ]
        );
        assert_eq!(
            how(split(
                &["AVX", "AVX-512F", "AVX-512BW"],
                &["AVX-512 VPOPCNTDQ"],
            )),
            [
                format!(
                    "built assuming at least AVX, AVX-512F, AVX-512BW\
                     {CRASHES}"
                ),
                "features detected at runtime: AVX-512 VPOPCNTDQ"
                    .to_string(),
            ]
        );
        // Everything assumed: nothing left to detect.
        assert_eq!(
            how(split(&["AVX", "AVX-512 VPOPCNTDQ"], &[])),
            [format!(
                "built assuming at least AVX, AVX-512 VPOPCNTDQ\
                 {CRASHES}"
            )]
        );
        // Nothing assumed, nothing checked: no part at all.
        assert!(how(split(&[], &[])).is_empty());
        assert_eq!(
            how(Chosen::Baseline("NEON")),
            ["NEON is the CPU's baseline"]
        );
        let mut neon = x86([Some("NEON"); 4]);
        neon.chosen = Chosen::Baseline("NEON");
        let arm = cpu_paths_check(&neon);
        assert_eq!(status_of(&arm), "ok");
        assert_eq!(
            parts(&arm),
            [
                "scan: NEON",
                "distance: NEON",
                "k-means: NEON",
                "f16 conversion: NEON",
                "NEON is the CPU's baseline",
            ]
        );
        let mut none = x86([None; 4]);
        none.chosen = Chosen::Nothing;
        for path in &mut none.paths {
            path.runs = Runs::NotBuilt;
        }
        let other = cpu_paths_check(&none);
        assert_eq!(status_of(&other), "ok");
        assert_eq!(
            parts(&other),
            [
                "scan: scalar",
                "distance: scalar",
                "k-means: scalar",
                "f16 conversion: scalar",
            ]
        );
    }

    /// The split of an x86_64 build's features, by target: each
    /// feature the target enables is assumed, and each other one a
    /// path checks is detected at runtime.
    #[test]
    fn runtime_splits_what_a_build_assumes() {
        use Feature::*;
        let checked = [
            Avx,
            Avx2,
            Fma,
            F16c,
            Avx512f,
            Avx512bw,
            Avx512vpopcntdq,
        ];
        let v2 = [Sse42, Popcnt];
        let v3 = [Sse42, Popcnt, Avx, Avx2, Fma, F16c];
        let v4 = [v3.as_slice(), &[Avx512f, Avx512bw]].concat();
        let all = Feature::ALL;
        let at =
            |on: &[Feature]| runtime(|f| on.contains(&f), &checked);
        assert_eq!(
            at(&[]),
            split(
                &[],
                &[
                    "AVX",
                    "AVX2",
                    "FMA",
                    "F16C",
                    "AVX-512F",
                    "AVX-512BW",
                    "AVX-512 VPOPCNTDQ"
                ]
            )
        );
        assert_eq!(
            at(&v2),
            split(
                &["SSE4.2", "POPCNT"],
                &[
                    "AVX",
                    "AVX2",
                    "FMA",
                    "F16C",
                    "AVX-512F",
                    "AVX-512BW",
                    "AVX-512 VPOPCNTDQ"
                ]
            )
        );
        assert_eq!(
            at(&v3),
            split(
                &["SSE4.2", "POPCNT", "AVX", "AVX2", "FMA", "F16C"],
                &["AVX-512F", "AVX-512BW", "AVX-512 VPOPCNTDQ"]
            )
        );
        assert_eq!(
            at(&v4),
            split(
                &[
                    "SSE4.2",
                    "POPCNT",
                    "AVX",
                    "AVX2",
                    "FMA",
                    "F16C",
                    "AVX-512F",
                    "AVX-512BW"
                ],
                &["AVX-512 VPOPCNTDQ"]
            )
        );
        // `target-cpu=icelake-server`: every feature.
        assert_eq!(at(&all), split(&all.map(Feature::name), &[]));
        // A feature no path checks shows only when assumed.
        assert_eq!(
            runtime(|_| false, &[Avx2, Avx2]),
            split(&[], &["AVX2"])
        );
    }

    /// Each gate checks the features its module exports for the
    /// doctor to name: on this CPU, the gate passes exactly when
    /// they are all present.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn each_gate_checks_the_features_it_names() {
        use crate::engine::{distance, distance::Kernel, kernel};
        let has = |needs: &[&str]| {
            needs.iter().all(|rust| Feature::of(rust).present())
        };
        for isa in [kernel::Isa::Avx2, kernel::Isa::Avx512] {
            assert_eq!(
                kernel::supported(isa),
                has(kernel::needs(isa)),
                "{isa:?}"
            );
        }
        for &k in Kernel::ALL {
            assert_eq!(k.supported(), has(k.needs()), "{k:?}");
        }
        assert_eq!(
            distance::dot_tile_path().is_some(),
            has(distance::TILE_NEEDS)
        );
        let built = |path: Option<&str>, rejected: Option<&str>| {
            path.is_some() || rejected.is_some()
        };
        assert_eq!(
            built(
                crate::vector::halves_cpu_path(),
                crate::vector::halves_cpu_rejected()
            ),
            has(crate::vector::HALVES_CPU_NEEDS)
        );
        // `Feature::of` panics on a name it lacks: every name the
        // modules export has a doctor name.
        Needs::read().checked();
    }

    /// `Feature::ALL` lists each feature once, in rank order. A new
    /// variant fails to compile here: list it in `ALL` too, or
    /// `cpu_paths` drops it unseen.
    #[test]
    fn feature_all_lists_each_feature_once() {
        let rank = |f: Feature| match f {
            Feature::Sse42 => 0,
            Feature::Popcnt => 1,
            Feature::Avx => 2,
            Feature::Avx2 => 3,
            Feature::Fma => 4,
            Feature::F16c => 5,
            Feature::Avx512f => 6,
            Feature::Avx512bw => 7,
            Feature::Avx512vpopcntdq => 8,
        };
        let ranks: Vec<usize> =
            Feature::ALL.iter().map(|&f| rank(f)).collect();
        assert_eq!(ranks, (0..9).collect::<Vec<_>>());
    }

    /// Each path the CPU falls back on warns alone, naming it and
    /// the features the CPU lacks; a family the build has no paths
    /// for does not.
    #[test]
    fn cpu_paths_warn_for_each_path_a_cpu_hides() {
        for (i, what) in WHATS.into_iter().enumerate() {
            let mut names = ALL;
            names[i] = None;
            let mut paths = x86(names);
            paths.paths[i].lacks = vec!["FMA"];
            let row = cpu_paths_check(&paths);
            assert_eq!(status_of(&row), "warn", "{row:?}");
            assert!(
                parts(&row).contains(
                    &format!(
                        "{what} takes the scalar code: the CPU \
                         lacks FMA"
                    )
                    .as_str()
                ),
                "{row:?}"
            );
            assert_eq!(
                hint_of(&row),
                "the answers are the same, only slower; on a VM, \
                 expose the host CPU's FMA (e.g. -cpu host)"
            );
        }
        let mut none = x86([None; 4]);
        for path in &mut none.paths {
            path.runs = Runs::NotBuilt;
            path.lacks = vec!["AVX2"];
        }
        assert_eq!(status_of(&cpu_paths_check(&none)), "ok");
    }

    /// A VM without AVX2: the paths that lack the same features warn
    /// together, and the hint names each feature once.
    #[test]
    fn cpu_paths_group_the_paths_a_vm_hides() {
        let mut paths = x86([None, None, None, Some("F16C")]);
        paths.paths[0].lacks = vec!["AVX2"];
        for i in [1, 2] {
            paths.paths[i].lacks = vec!["AVX2", "FMA"];
        }
        let row = cpu_paths_check(&paths);
        assert_eq!(status_of(&row), "warn");
        let parts = parts(&row);
        assert!(
            parts.contains(
                &"scan takes the scalar code: the CPU lacks AVX2"
            ),
            "{row:?}"
        );
        assert!(
            parts.contains(
                &"distance, k-means take the scalar code: the CPU \
                  lacks AVX2, FMA"
            ),
            "{row:?}"
        );
        assert!(
            hint_of(&row)
                .contains("expose the host CPU's AVX2, FMA ("),
            "{row:?}"
        );
    }

    /// Rejected paths warn with their path's name and the hint to
    /// report them, alongside a path the CPU hides.
    #[test]
    fn cpu_paths_report_rejected_paths_and_a_hidden_one() {
        let mut paths = x86([
            Some("AVX2"),
            Some("AVX2 + FMA"),
            Some("AVX2 + FMA"),
            None,
        ]);
        paths.paths[0].rejected = vec!["AVX-512"];
        paths.paths[3].lacks = vec!["F16C"];
        let one = cpu_paths_check(&paths);
        assert_eq!(status_of(&one), "warn");
        assert!(
            parts(&one).contains(
                &"scan AVX-512 failed the check against the scalar \
                  path in this process and is not used"
            ),
            "{one:?}"
        );
        assert!(
            parts(&one).contains(
                &"f16 conversion takes the scalar code: the CPU \
                  lacks F16C"
            ),
            "{one:?}"
        );
        let hint = hint_of(&one);
        assert!(hint.contains("report SELECT version()"), "{hint}");
        assert!(
            hint.contains("expose the host CPU's F16C"),
            "{hint}"
        );
        paths.paths[1].rejected = vec!["AVX-512"];
        let two = cpu_paths_check(&paths);
        assert!(
            two.2.contains(
                "scan AVX-512, distance AVX-512 failed the check \
                 against the scalar path in this process and are \
                 not used"
            ),
            "{two:?}"
        );
    }

    /// A path whose only SIMD path failed its check is named once,
    /// as rejected, not also as an unexplained fallback.
    #[test]
    fn cpu_paths_name_a_rejected_only_path_once() {
        let mut names = ALL;
        names[3] = None;
        let mut paths = x86(names);
        paths.paths[3].rejected = vec!["F16C"];
        let row = cpu_paths_check(&paths);
        assert_eq!(status_of(&row), "warn");
        assert!(
            parts(&row).contains(
                &"f16 conversion F16C failed the check against the \
                  scalar path in this process and is not used"
            ),
            "{row:?}"
        );
        assert!(!row.2.contains("takes the scalar code"), "{row:?}");
    }

    /// A built path on the scalar code with its features present and
    /// nothing rejected is a bug, and the hint says to report it.
    #[test]
    fn cpu_paths_report_an_unexplained_fallback() {
        let mut names = ALL;
        names[1] = None;
        let row = cpu_paths_check(&x86(names));
        assert_eq!(status_of(&row), "warn");
        assert!(
            parts(&row).contains(&"distance takes the scalar code"),
            "{row:?}"
        );
        assert!(
            hint_of(&row).contains("report SELECT version()"),
            "{row:?}"
        );
    }

    /// On CI every built path runs SIMD and none is rejected: the
    /// runners have AVX2, FMA and F16C, or NEON.
    #[test]
    fn cpu_paths_all_run_simd_on_ci() {
        if !cfg!(target_arch = "aarch64")
            && std::env::var_os("CI").is_none()
        {
            return;
        }
        let paths = CpuPaths::read();
        for p in &paths.paths {
            assert_ne!(p.runs, Runs::Scalar, "{}", p.what);
            assert!(p.rejected.is_empty(), "{}", p.what);
        }
        assert_eq!(status_of(&cpu_paths_check(&paths)), "ok");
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
    fn an_index_with_too_few_live_rows_warns() {
        let row = calibration_check(Ok(&Indexes::default()));
        assert_eq!(status_of(&row), "ok");
        let unseen = calibration_check(Ok(&Indexes {
            calibration_unseen: vec!["public.b".into()],
            ..Indexes::default()
        }));
        assert_eq!(status_of(&unseen), "warn");
        assert!(unseen.2.contains("not checked"), "{unseen:?}");
        assert!(unseen.2.contains("public.b"), "{unseen:?}");
        let row = calibration_check(Ok(&Indexes {
            uncalibrated: vec!["public.a".into()],
            ..Indexes::default()
        }));
        assert_eq!(status_of(&row), "warn");
        assert!(row.2.contains("public.a"), "{row:?}");
        let hint = row.3.unwrap();
        assert!(
            hint.contains("VACUUM")
                && hint.contains("REINDEX INDEX CONCURRENTLY"),
            "{hint}"
        );
        let both = calibration_check(Ok(&Indexes {
            uncalibrated: vec!["public.a".into()],
            calibration_unseen: vec!["public.b".into()],
            ..Indexes::default()
        }));
        assert!(
            both.2.contains("last build: public.a; not checked")
                && both.2.ends_with(": public.b"),
            "{both:?}"
        );
    }

    #[test]
    fn a_listed_index_is_building_before_unseen_and_valid_first() {
        assert_eq!(State::of(true, true, true), State::Valid);
        assert_eq!(State::of(false, true, true), State::Building);
        assert_eq!(State::of(false, false, true), State::Unseen);
        assert_eq!(State::of(false, false, false), State::Invalid);
    }

    #[test]
    fn worker_slots_fail_only_without_room_for_a_worker() {
        assert_eq!(status_of(&worker_slots_check(true, 8, 1)), "ok");
        assert_eq!(status_of(&worker_slots_check(true, 3, 1)), "ok");
        let row = worker_slots_check(true, 2, 1);
        assert_eq!(status_of(&row), "fail");
        assert!(row.3.unwrap().contains("max_rebuild_workers"));
        assert_eq!(
            status_of(&worker_slots_check(true, 8, 64)),
            "fail"
        );
        // No launcher: moot.
        assert_eq!(status_of(&worker_slots_check(false, 2, 1)), "ok");
    }

    #[test]
    fn unservable_indexes_fail_and_name_the_way_out() {
        let healthy = Indexes {
            total: 2,
            ..Indexes::default()
        };
        assert_eq!(
            status_of(&index_format_check(Ok(&healthy), false)),
            "ok"
        );

        let stale = Indexes {
            stale: vec!["public.a".into()],
            busy: vec!["public.b".into()],
            ..Indexes::default()
        };
        let row = index_format_check(Ok(&stale), false);
        assert_eq!(status_of(&row), "fail");
        let hint = row.3.unwrap();
        assert!(
            hint.contains("reindex_native_indexes")
                && !hint.contains("REINDEX INDEX"),
            "{hint}"
        );

        // The worker rebuilding them: a warn, naming where to watch
        // and the way by hand; an unreadable one still fails.
        let row = index_format_check(Ok(&stale), true);
        assert_eq!(status_of(&row), "warn");
        assert!(row.2.contains("cubelet.auto_reindex"), "{row:?}");
        assert!(
            row.3.unwrap().contains("reindex_native_indexes"),
            "the hint keeps the manual way"
        );
        let both = Indexes {
            unreadable: vec!["public.c".into()],
            ..Indexes {
                stale: vec!["public.a".into()],
                ..Indexes::default()
            }
        };
        assert_eq!(
            status_of(&index_format_check(Ok(&both), true)),
            "fail"
        );

        // With stale indexes in the worker's hands a leftover copy
        // is in progress too; with none it fails.
        let leftover = Indexes {
            stale: vec!["public.a".into()],
            stale_invalid: vec!["public.a_ccold".into()],
            ..Indexes::default()
        };
        let row = index_format_check(Ok(&leftover), true);
        assert_eq!(status_of(&row), "warn");
        let alone = Indexes {
            stale_invalid: vec!["public.a_ccold".into()],
            ..Indexes::default()
        };
        let row_alone = index_format_check(Ok(&alone), true);
        assert_eq!(status_of(&row_alone), "fail", "{row_alone:?}");
        assert!(
            row.2.contains("worker rebuilds")
                && row.2.contains("public.a_ccold"),
            "{row:?}"
        );
        let hint = row.3.unwrap();
        assert!(
            hint.contains("pg_stat_progress_create_index")
                && hint.contains("DROP INDEX CONCURRENTLY IF EXISTS"),
            "{hint}"
        );

        let failed = Err("boom");
        let row = index_format_check(failed, false);
        assert_eq!(status_of(&row), "fail");
        assert_eq!(status_of(&calibration_check(failed)), "warn");
        assert!(row.2.contains("boom"), "{row:?}");

        let unreadable = Indexes {
            unreadable: vec!["public.c".into()],
            ..Indexes::default()
        };
        let row = index_format_check(Ok(&unreadable), false);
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
        assert_eq!(
            status_of(&index_format_check(Ok(&busy), false)),
            "warn"
        );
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
