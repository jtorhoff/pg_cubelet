//! Implementation of `cubelet.doctor`: one row per install/health
//! check. Runs as the caller and never raises for something it can
//! report; what the caller cannot see is a `warn`, not a `fail`.

#![forbid(unsafe_code)]

use pgrx::{
    pg_sys,
    spi::{Spi, SpiResult, SpiTupleTable},
};

use crate::{
    catalog::extension_version,
    gucs::{AUTO_MAINTAIN, WORKER_ENABLED},
    engine::{
        features::Feature,
        metapage,
        shared::{self, SLOTS, Usage},
    },
    opclass::{VectorType, opclass_names},
    maintain::{FlatGrowth, Grown, flat_growth},
    spi::read_one,
    worker::{self, LeftOut, Trouble},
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
    crate::pg::with_safe_search_path(checks)
}

fn checks() -> Vec<DoctorRow> {
    let mut rows = vec![version_check(
        env!("CARGO_PKG_VERSION"),
        extension_version("pg_cubelet"),
    )];

    let schedules = Schedules::read();
    let indexes = Indexes::read();
    let outgrown: &[String] =
        indexes.as_ref().map_or(&[], |i| i.outgrown.as_slice());
    let auto_maintain = AUTO_MAINTAIN.get();
    // The rebuilds the worker leaves to the owners.
    let too_large: &[String] =
        indexes.as_ref().map_or(&[], |i| i.too_large.as_slice());
    let due = if auto_maintain {
        rebuilds_due(too_large, &schedules.due)
    } else {
        Vec::new()
    };
    // `None`: this role cannot see whether anything is scheduled.
    let needs_worker = if !auto_maintain {
        Some(false)
    } else if !outgrown.is_empty() {
        Some(true)
    } else {
        schedules.count.map(|n| n > 0)
    };
    let wants_worker = needs_worker.unwrap_or(true);

    // `pg_settings` shows NULL where `current_setting` would raise
    // for a role without the grant.
    let preload = read_one::<String>(
        r#"
            SELECT setting
            FROM pg_catalog.pg_settings
            WHERE
                name = 'shared_preload_libraries'
        "#,
        &[],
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

    rows.extend(listing_rows(&indexes));
    let running = launcher_running();
    let left_out = worker::left_out(&crate::pg::database_name());
    rows.push(match left_out {
        Some(left_out) if running => left_out_check(
            needs_worker,
            outgrown,
            &serve_hint(&left_out),
        ),
        None if running && let Some(trouble) = worker::trouble() => {
            trouble_check(trouble, wants_worker, outgrown)
        }
        _ => worker_check(
            running,
            WORKER_ENABLED.get(),
            preloaded,
            wants_worker,
            outgrown,
        ),
    });
    rows.push(maintenance_check(&schedules, auto_maintain, &due));
    rows.push(cpu_paths_check(&CpuPaths::read()));
    rows.push(shared_memory_check(shared::usage()));

    rows
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: has [`doctor`] see a running launcher, which the
    /// test cluster keeps off.
    pub(crate) static TEST_LAUNCHER_RUNS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

fn launcher_running() -> bool {
    #[cfg(feature = "pg_test")]
    if TEST_LAUNCHER_RUNS.get() {
        return true;
    }

    worker::launcher_lock_held()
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
    /// exact scans, inserts, calibration, k-means' norms), the
    /// dot-product tile (k-means' assignment, calibration's exact
    /// pass), the FP16 conversion (`halfvec` rows) and the E3M4
    /// conversion (a build's k-means sample).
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

impl CpuPaths {
    fn read() -> Self {
        use crate::engine::cpu_paths::PATHS;
        let paths = PATHS
            .iter()
            .map(|path| CpuPath {
                what: path.what,
                runs: Runs::of(path.built, (path.runs)()),
                rejected: (path.rejected)(),
                lacks: lacks((path.needs)()),
            })
            .collect();
        let chosen = if cfg!(target_arch = "x86_64") {
            runtime(Feature::assumed, &checked_features())
        } else if cfg!(target_arch = "aarch64") {
            Chosen::Baseline("NEON")
        } else {
            Chosen::Nothing
        };

        Self { paths, chosen }
    }
}

/// Every feature any path checks: the narrowest SIMD paths' and the
/// wider ones'.
fn checked_features() -> Vec<Feature> {
    use crate::engine::{cpu_paths::PATHS, distance::Kernel, kernel};
    let wider = Kernel::ALL
        .iter()
        .map(|k| k.cpu_needs())
        .chain([kernel::cpu_needs(kernel::Isa::Avx512)]);

    PATHS
        .iter()
        .map(|path| (path.needs)())
        .chain(wider)
        .flatten()
        .copied()
        .collect()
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
fn lacks(needs: &[Feature]) -> Vec<&'static str> {
    needs
        .iter()
        .copied()
        .filter(|f| !f.present())
        .map(Feature::name)
        .collect()
}

#[cfg(not(target_arch = "x86_64"))]
fn lacks(_: &[Feature]) -> Vec<&'static str> {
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

/// `Err`, with Postgres's error: not even the table of the shared
/// directories found memory.
fn shared_memory_check(usage: Result<Usage, String>) -> DoctorRow {
    let name = "shared_memory";
    let memory_hint = "give the server more shared memory (a \
                       container's /dev/shm: docker run \
                       --shm-size=1g) and restart it; until then \
                       searches answer the same, but each session \
                       holds its own copy";
    let usage = match usage {
        Ok(usage) => usage,
        Err(problem) => {
            return warn(
                name,
                format!(
                    "no dynamic shared memory for the centroid \
                     directories of large indexes: {problem}"
                ),
                memory_hint,
            );
        }
    };

    let shared = format!(
        "large centroid directories the sessions of this database \
         share: {}, {} MB",
        usage.directories,
        usage.bytes.div_ceil(1 << 20)
    );
    if usage.no_memory {
        return warn(
            name,
            format!(
                "{shared}; since the server started one found no \
                 dynamic shared memory"
            ),
            memory_hint,
        );
    }
    if usage.no_slot {
        return warn(
            name,
            format!(
                "{shared}; since the server started one found all \
                 {SLOTS} places taken"
            ),
            "close idle sessions, which keep the directories of the \
             indexes they used; without a place searches answer the \
             same, but each session holds its own copy. This warning \
             stays until the server restarts",
        );
    }
    if usage.no_segment {
        return warn(
            name,
            format!(
                "{shared}; since the server started one found all \
                 the shared memory segments of the server taken"
            ),
            "raise max_connections, which the number of segments \
             grows with, or run fewer parallel queries at a time; \
             without a segment searches answer the same, but each \
             session holds its own copy. This warning stays until \
             the server restarts",
        );
    }

    ok(name, shared)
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
            "run ALTER EXTENSION pg_cubelet UPDATE if the library is \
             the newer, else restart Postgres to load the new \
             library (runbook: After ALTER EXTENSION pg_cubelet \
             UPDATE)",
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

/// Whether `shared_preload_libraries` names pg_cubelet: alone or by a
/// path (`$libdir/pg_cubelet`), with the platform's suffix or not.
fn is_preloaded(setting: &str) -> bool {
    setting.split(',').any(|lib| {
        let lib = lib.trim().trim_matches('"');
        let file = lib.rsplit('/').next().unwrap_or(lib);
        let name = [".so", ".dylib", ".dll"]
            .iter()
            .find_map(|suffix| file.strip_suffix(suffix))
            .unwrap_or(file);

        name == "pg_cubelet"
    })
}

/// Indexes work without the preload; only the background worker
/// (maintenance) needs it.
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
             maintenance never runs",
            "add pg_cubelet to shared_preload_libraries in \
             postgresql.conf and restart",
        ),
        Some(false) => ok(
            "shared_preload_libraries",
            "pg_cubelet is not preloaded: indexes work, \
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

/// The `vector` opclasses, and the `halfvec` ones where pgvector has
/// the type.
fn expected_opclasses() -> Vec<&'static str> {
    let mut expected = opclass_names(VectorType::Vector);
    if crate::catalog::pgvector_namespace()
        .is_ok_and(|ns| crate::opclass::halfvec_type(&ns))
    {
        expected.extend(opclass_names(VectorType::Halfvec));
    }

    expected
}

/// The `expected` operator classes the extension's schema lacks.
fn missing_opclasses(expected: &[&str]) -> Vec<String> {
    let schema = crate::catalog::extension_namespace();

    expected
        .iter()
        .filter(|name| !crate::opclass::opclass_exists(&schema, name))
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
    if missing.iter().all(|m| {
        opclass_names(VectorType::Halfvec).contains(&m.as_str())
    }) {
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
    /// A block 0 this build cannot read (another format or page
    /// layout, an unknown layout tag): refused until REINDEX.
    unreadable: Vec<String>,
    /// Clustered, on the uncalibrated defaults: its last build
    /// found too few live rows.
    uncalibrated: Vec<String>,
    /// Not checked for that: the caller may not `SELECT` from the
    /// table.
    calibration_unseen: Vec<String>,
    busy: Vec<String>,
    /// Reading it raised: `index: message (SQLSTATE)`, and
    /// nothing more is known of it.
    failed: Vec<String>,
    /// Flat, valid, not temporary, grown to twice its
    /// `small_n_threshold` and of a table that holds lists by its
    /// statistics: the worker schedules it, or rebuilds it if
    /// scheduled.
    outgrown: Vec<String>,
    /// As those, but larger than the worker rebuilds.
    too_large: Vec<String>,
}

/// An index [`Indexes::read`] lists: its oid, quoted
/// `schema.index` and `indisvalid`.
pub(crate) type Listed = (pg_sys::Oid, String, bool);

/// Runs the listing in a subtransaction, rolled back: an ERROR (a
/// lock timeout, out of memory, a column that does not decode)
/// becomes the failure `index_format` reports, so the other rows
/// still come. A cancel, which a statement timeout is too, and a
/// termination are raised again.
pub(crate) fn guarded(
    run: impl FnOnce() -> Result<Vec<Listed>, String>
    + std::panic::UnwindSafe
) -> Result<Vec<Listed>, String> {
    match crate::guard::rolled_back_caught_unless(
        run,
        crate::guard::Caught::ends_the_call,
    ) {
        Ok(listed) => listed,
        Err(caught) => Err(described(&caught)),
    }
}

/// `caught`'s message and SQLSTATE, for a row's detail.
fn described(caught: &crate::guard::Caught) -> String {
    format!(
        "{} (SQLSTATE {})",
        caught.message,
        crate::guard::sqlstate(caught.code)
    )
}

impl Indexes {
    /// `Err`: listing the indexes failed, nothing is known.
    fn read() -> Result<Self, String> {
        let listed = guarded(|| {
            Spi::connect(|client| {
                client
                    .select(
                        r#"
                            SELECT
                                c.oid,
                                pg_catalog.format(
                                    '%I.%I', n.nspname, c.relname
                                ) AS name,
                                x.indisvalid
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
                                -- no metapage until it is ready.
                                AND x.indisready
                                -- Another session's temporary
                                -- index is not readable.
                                AND (
                                    c.relpersistence <> 't'
                                    OR c.relnamespace
                                    = pg_catalog.pg_my_temp_schema()
                                )
                            ORDER BY n.nspname, c.relname
                        "#,
                        None,
                        &[],
                    )
                    .map_err(|e| e.to_string())
                    .map(|rows| {
                        rows.map(|row| {
                            (
                                crate::spi::col(&row, "oid"),
                                crate::spi::col(&row, "name"),
                                crate::spi::col(&row, "indisvalid"),
                            )
                        })
                        .collect()
                    })
            })
        })?;
        let mut indexes = Indexes::default();
        for (oid, name, valid) in listed {
            // A block 0 that cannot be read at all (a checksum, the
            // disk) raises, as low memory may: that index's row
            // names the error, and the rest are still checked.
            let seen = crate::guard::rolled_back_caught_unless(
                move || Seen::of(oid, valid),
                crate::guard::Caught::ends_the_call,
            )
            .unwrap_or_else(|caught| {
                Seen::Failed(described(&caught))
            });
            let (readable, may_read, uncalibrated, outgrown) =
                match seen {
                    Seen::Busy => {
                        indexes.busy.push(name);
                        continue;
                    }
                    Seen::Gone => continue,
                    Seen::Failed(error) => {
                        indexes
                            .failed
                            .push(format!("{name}: {error}"));
                        continue;
                    }
                    Seen::Read {
                        readable,
                        may_read,
                        uncalibrated,
                        outgrown,
                    } => (readable, may_read, uncalibrated, outgrown),
                };
            indexes.total += 1;
            match outgrown {
                Some(Grown::Rebuild) => {
                    indexes.outgrown.push(name.clone())
                }
                Some(Grown::TooLarge) => {
                    indexes.too_large.push(name.clone())
                }
                None => {}
            }
            if !readable {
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

/// What [`Indexes::read`] finds of one listed index.
enum Seen {
    /// Locked against a read: not checked.
    Busy,
    /// Dropped since the listing: not an index of this database
    /// any more.
    Gone,
    /// Reading it raised this.
    Failed(String),
    Read {
        readable: bool,
        /// The check `index_calibration` makes.
        may_read: bool,
        uncalibrated: bool,
        /// What the worker schedules.
        outgrown: Option<Grown>,
    },
}

impl Seen {
    /// Reads block 0 of the index `oid`, under a lock the caller's
    /// rollback gives back. Never [`Seen::Failed`]: it raises.
    fn of(
        oid: pg_sys::Oid,
        valid: bool,
    ) -> Self {
        const LOCK: pg_sys::LOCKMODE =
            pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        if !crate::pg::try_lock_relation(oid, LOCK) {
            return Seen::Busy;
        }
        let Some(open) = crate::engine::buffer::OpenIndex::open(
            oid,
            pg_sys::NoLock as pg_sys::LOCKMODE,
        ) else {
            return Seen::Gone;
        };
        let readable = metapage::peek(open.index()).1;
        let may_read = crate::catalog::has_select_privilege(
            open.index().table_oid(),
        ) == Some(true);
        let uncalibrated =
            may_read && metapage::peek_too_few_live(open.index());
        let outgrown = (valid && !open.index().is_temporary())
            .then(|| flat_growth(open.index()))
            .flatten()
            .filter(|growth| growth.schedules())
            .and_then(FlatGrowth::grown)
            // It tells of the table's rows.
            .filter(|_| may_read);

        Seen::Read {
            readable,
            may_read,
            uncalibrated,
            outgrown,
        }
    }
}

/// The `index_format` and `calibration` rows of a listing.
fn listing_rows(indexes: &Result<Indexes, String>) -> [DoctorRow; 2] {
    let listed = indexes.as_ref().map_err(String::as_str);

    [index_format_check(listed), calibration_check(listed)]
}

fn index_format_check(indexes: Result<&Indexes, &str>) -> DoctorRow {
    let indexes = match indexes {
        Ok(indexes) => indexes,
        Err(message) => {
            return fail(
                "index_format",
                format!("listing the indexes failed: {message}"),
                "a lock timeout or low memory passes: run SELECT * \
                 FROM cubelet.doctor() again; else fix what the \
                 error names",
            );
        }
    };
    let mut detail = Vec::new();
    let mut hint = Vec::new();
    if !indexes.unreadable.is_empty() {
        detail.push(format!(
            "refused until REINDEX (a format, page layout or block 0 \
             this build cannot read): {}",
            indexes.unreadable.join(", ")
        ));
        hint.push("REINDEX INDEX each refused one");
    }
    if !indexes.failed.is_empty() {
        detail.push(format!(
            "not checked, the read failed: {}",
            indexes.failed.join("; ")
        ));
        hint.push(
            "a lock timeout or low memory passes: run SELECT * FROM \
             cubelet.doctor() again; REINDEX INDEX an index whose \
             error stays",
        );
    }
    if !detail.is_empty() {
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

/// Warns of indexes their last build left on the uncalibrated
/// defaults: too few of the table's rows were live, or most have a
/// zero vector, which is no query of a cosine index.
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
            "on the uncalibrated defaults, the last build found too \
             few live rows to calibrate on (for a cosine index, rows \
             whose vector is not zero): {}",
            indexes.uncalibrated.join(", ")
        ));
        hint.push(
            "VACUUM each one's table once older transactions end, \
             then REINDEX INDEX CONCURRENTLY it; where most rows \
             have a zero vector, give them another first",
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

/// The worker runs scheduled maintenance and rebuilds the flat
/// indexes that are `outgrown`, so a stopped launcher matters only
/// while there is either and `cubelet.auto_maintain` is on (the
/// default).
fn worker_check(
    running: bool,
    enabled: bool,
    preloaded: Option<bool>,
    wants_worker: bool,
    outgrown: &[String],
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
             (runbook: Scheduled maintenance does \
             not run)",
        )
    };

    if wants_worker {
        let stalled = stalled(outgrown);

        warn("worker", format!("{detail}; {stalled}"), hint)
    } else {
        ok("worker", format!("{detail} ({NOT_NEEDED})"))
    }
}

/// [`worker_check`] where a launcher runs, but this database's worker
/// has not started or has died ([`Trouble`]).
fn trouble_check(
    trouble: Trouble,
    wants_worker: bool,
    outgrown: &[String],
) -> DoctorRow {
    let (detail, hint) = match trouble {
        Trouble::NoSlot => (
            "launcher running, but no background worker slot has \
             been free for this database's worker",
            "raise max_worker_processes and restart, or set \
             cubelet.databases to the databases that have pg_cubelet",
        ),
        Trouble::CutOff => (
            "launcher running, but this database's last worker ended \
             in the middle of a round",
            "the server log says why; the launcher starts another, \
             so run SELECT * FROM cubelet.doctor() again in a minute",
        ),
    };
    if !wants_worker {
        return ok("worker", format!("{detail} ({NOT_NEEDED})"));
    }

    warn("worker", format!("{detail}; {}", stalled(outgrown)), hint)
}

const NOT_NEEDED: &str = "nothing needs it: no scheduled maintenance \
                          is due to run";

/// What does not run without a worker.
fn stalled(outgrown: &[String]) -> String {
    // With one outgrown, perhaps nothing is scheduled.
    if outgrown.is_empty() {
        return "scheduled maintenance does not run".to_owned();
    }

    format!(
        "maintenance does not run, and a flat index that outgrew \
         its small_n_threshold is not rebuilt ({})",
        outgrown.join(", ")
    )
}

/// [`worker_check`] where a launcher runs but `cubelet.databases`
/// leaves this database out, which may be meant: a warning only if
/// the database is known to need the worker (`None`: unknown).
fn left_out_check(
    needs_worker: Option<bool>,
    outgrown: &[String],
    hint: &str,
) -> DoctorRow {
    let detail = "launcher running, but cubelet.databases does not \
                  name this database";

    match needs_worker {
        Some(true) => {
            let stalled = stalled(outgrown);

            warn("worker", format!("{detail}; {stalled}"), hint)
        }
        Some(false) => {
            ok("worker", format!("{detail} ({NOT_NEEDED})"))
        }
        None => ok(
            "worker",
            format!(
                "{detail} (this role cannot see whether anything \
                 is scheduled)"
            ),
        ),
    }
}

/// How to have this database served.
fn serve_hint(left_out: &LeftOut) -> String {
    match left_out {
        LeftOut::Add(names) => crate::spi::format_sql(
            "ALTER SYSTEM SET cubelet.databases = %L, then SELECT \
             pg_reload_conf()",
            &[names],
        ),
        LeftOut::Unlistable => {
            "the list cannot hold this database's name (it has a \
             comma or an outer blank, or is not UTF-8); to serve \
             every database: ALTER SYSTEM SET cubelet.databases = \
             '', then SELECT pg_reload_conf()"
                .to_owned()
        }
    }
}

/// `cubelet.index_maintenance`, as far as this role may read it.
#[derive(Default)]
struct Schedules {
    /// Reading the table failed: nothing else is known.
    error: Option<String>,
    /// `None`: the role cannot read the table.
    count: Option<i64>,
    parked: Vec<String>,
    /// Those whose last check or rebuild failed, and that the worker
    /// tries again: quoted `schema.index`.
    failing: Vec<String>,
    /// Those the worker warned are due and that were not rebuilt
    /// since: quoted `schema.index`.
    due: Vec<String>,
    /// Whether `track_counts` is off, here or by the setting of a
    /// database or role: searches run up no debt.
    uncounted: bool,
}

impl Schedules {
    fn read() -> Self {
        Self::try_read().unwrap_or_else(|e| Schedules {
            error: Some(e.to_string()),
            ..Schedules::default()
        })
    }

    fn try_read() -> SpiResult<Self> {
        let readable = read_one::<bool>(
            "SELECT pg_catalog.has_table_privilege('cubelet.\
             index_maintenance', 'SELECT')",
            &[],
        )?
        .unwrap_or(false);
        if !readable {
            return Ok(Schedules::default());
        }
        let count = read_one::<i64>(
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
            "#,
            &[],
        )?;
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
                .map(names)
        })?;

        let failing = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            pg_catalog.format(
                                '%I.%I', n.nspname, c.relname
                            ) AS name
                        FROM
                            cubelet.index_maintenance AS m
                        JOIN
                            pg_catalog.pg_class AS c
                            ON c.oid = m.index_relid::OID
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = c.relnamespace
                        WHERE
                            m.last_error IS NOT NULL
                            AND NOT m.queue_parked
                        ORDER BY 1
                    "#,
                    None,
                    &[],
                )
                .map(names)
        })?;

        let due = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT
                            pg_catalog.format(
                                '%I.%I', n.nspname, c.relname
                            ) AS name
                        FROM
                            cubelet.index_maintenance AS m
                        JOIN
                            pg_catalog.pg_class AS c
                            ON c.oid = m.index_relid::OID
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = c.relnamespace
                        WHERE
                            m.warned_file = c.relfilenode
                        ORDER BY 1
                    "#,
                    None,
                    &[],
                )
                .map(names)
        })?;

        // A setting is stored as it was typed: `off`, `0`, `no`.
        let uncounted = read_one::<bool>(
            r#"
                SELECT
                    NOT pg_catalog.current_setting('track_counts')
                    ::BOOLEAN
                    OR EXISTS (
                        SELECT 1
                        FROM
                            pg_catalog.pg_db_role_setting AS s
                        CROSS JOIN
                            LATERAL pg_catalog.unnest(
                                s.setconfig
                            ) AS c(setting)
                        WHERE
                            s.setdatabase IN (
                                0::OID,
                                (
                                    SELECT d.oid
                                    FROM pg_catalog.pg_database AS d
                                    WHERE
                                        d.datname
                                        = CURRENT_CATALOG
                                )
                            )
                            AND CASE
                                WHEN pg_catalog.starts_with(
                                    c.setting,
                                    'track_counts='
                                )
                                    THEN NOT pg_catalog.split_part(
                                        c.setting,
                                        '=',
                                        2
                                    )::BOOLEAN
                                ELSE FALSE
                            END
                    )
            "#,
            &[],
        )?
        .unwrap_or(false);

        Ok(Schedules {
            error: None,
            count,
            parked,
            failing,
            due,
            uncounted,
        })
    }
}

/// The `name` column of `rows`.
fn names(rows: SpiTupleTable<'_>) -> Vec<String> {
    rows.map(|row| crate::spi::col(&row, "name")).collect()
}

/// The indexes whose rebuild the worker leaves to the owners: the
/// outgrown flat ones that are `too_large` and those it has `warned`
/// of, each once.
fn rebuilds_due(
    too_large: &[String],
    warned: &[String],
) -> Vec<String> {
    let mut due = [too_large, warned].concat();
    due.sort_unstable();
    due.dedup();

    due
}

/// The state of the schedules, and beside it what is `due`:
/// [`rebuilds_due`], where the worker leaves them.
fn maintenance_check(
    schedules: &Schedules,
    auto_maintain: bool,
    due: &[String],
) -> DoctorRow {
    let (check, status, mut detail, hint) =
        schedules_check(schedules, auto_maintain);
    if due.is_empty() {
        return (check, status, detail, hint);
    }
    detail.push_str(
        "; due for a rebuild, which the worker leaves to \
                     you (cubelet.auto_rebuild_at): ",
    );
    detail.push_str(&due.join(", "));
    let reindex = "REINDEX INDEX CONCURRENTLY each that is due";
    let hint = hint.map_or_else(
        || reindex.to_owned(),
        |hint| format!("{hint}; {reindex}"),
    );
    if status == "ok" {
        return warn("maintenance", detail, &hint);
    }

    (check, status, detail, Some(hint))
}

fn schedules_check(
    schedules: &Schedules,
    auto_maintain: bool,
) -> DoctorRow {
    if let Some(error) = &schedules.error {
        return warn(
            "maintenance",
            format!("not checked: {error}"),
            "run SELECT * FROM cubelet.doctor() again; if the error \
             stays, see the server log",
        );
    }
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
    if !schedules.failing.is_empty() {
        return warn(
            "maintenance",
            format!(
                "failed last, and tried again: {}",
                schedules.failing.join(", ")
            ),
            "SELECT * FROM cubelet.maintenance_status() shows \
             last_error and retry_after; a schedule that keeps \
             failing parks",
        );
    }
    if schedules.uncounted && count > 0 {
        return warn(
            "maintenance",
            format!(
                "{count} index(es) scheduled, but track_counts is \
                 off, for all or for some role: searches it leaves \
                 uncounted prompt no warning of a rebuild that pays"
            ),
            "ALTER SYSTEM SET track_counts = on, then SELECT \
             pg_reload_conf(); where pg_db_role_setting has it off, \
             ALTER ROLE or ALTER DATABASE ... RESET track_counts",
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

    const WHATS: [&str; 5] = [
        "scan",
        "distance",
        "k-means",
        "f16 conversion",
        "E3M4 conversion",
    ];

    #[test]
    fn shared_memory_warns_once_a_directory_found_none() {
        let usage = Usage {
            directories: 2,
            bytes: 100 << 20,
            ..Usage::default()
        };
        let row = shared_memory_check(Ok(usage));
        assert_eq!((row.1.as_str(), &row.3), ("ok", &None));
        assert!(row.2.ends_with("share: 2, 100 MB"), "{row:?}");

        let no_memory = Usage {
            no_memory: true,
            ..usage
        };
        let no_slot = Usage {
            no_slot: true,
            ..usage
        };
        let no_segment = Usage {
            no_segment: true,
            ..usage
        };
        let no_table = Err("out of tranches".to_string());
        for (usage, detail, hint) in [
            (Ok(no_memory), "no dynamic shared", "--shm-size"),
            (no_table, "out of tranches", "--shm-size"),
            (Ok(no_slot), "all 64 places", "until the server"),
            (Ok(no_segment), "segments", "max_connections"),
        ] {
            let row = shared_memory_check(usage);
            assert_eq!(row.1, "warn");
            assert!(row.2.contains(detail), "{row:?}");
            assert!(hint_of(&row).contains(hint), "{row:?}");
        }
    }

    /// Doctor's rows are `cpu_paths::PATHS`, in the order these
    /// tests name them.
    #[test]
    fn the_paths_are_the_five_doctor_names() {
        let whats = crate::engine::cpu_paths::PATHS.map(|p| p.what);
        assert_eq!(whats, WHATS);
    }

    /// x86_64 paths: `Some` runs that SIMD path, `None` falls back
    /// to the scalar code (lacking nothing unless the case says).
    fn x86(names: [Option<&'static str>; 5]) -> CpuPaths {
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

    const ALL: [Option<&str>; 5] = [
        Some("AVX2"),
        Some("AVX2 + FMA"),
        Some("AVX2 + FMA"),
        Some("F16C"),
        Some("AVX2"),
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
                "E3M4 conversion: AVX2",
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
        let mut neon = x86([Some("NEON"); 5]);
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
                "E3M4 conversion: NEON",
                "NEON is the CPU's baseline",
            ]
        );
        let mut none = x86([None; 5]);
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
                "E3M4 conversion: scalar",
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

    /// Each gate against the features its `#[target_feature]`
    /// kernels enable, spelled out here as literals rather than read
    /// from the lists the gates check: a list that drops or swaps a
    /// feature disagrees with them on a CPU without it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn each_gate_checks_the_features_its_kernels_enable() {
        use std::arch::is_x86_feature_detected as has;

        use crate::engine::{distance, distance::Kernel, kernel};
        use crate::vector::{E3M4, FP16};
        let (avx, avx2, fma) =
            (has!("avx"), has!("avx2"), has!("fma"));
        let f16c = has!("f16c");
        let avx512 = has!("avx512f")
            && has!("avx512bw")
            && has!("avx512vpopcntdq");
        assert_eq!(kernel::supported(kernel::Isa::Avx2), avx2);
        assert_eq!(
            kernel::supported(kernel::Isa::Avx512),
            avx2 && avx512
        );
        assert_eq!(Kernel::Avx2.supported(), avx2 && fma);
        assert_eq!(Kernel::Avx512.supported(), has!("avx512f"));
        assert_eq!(Kernel::Avx2.reads_fp16s(), avx2 && fma && f16c);
        assert_eq!(Kernel::Avx512.reads_fp16s(), has!("avx512f"));
        assert_eq!(distance::dot_tile_path().is_some(), avx2 && fma);
        // A conversion is built here when it is used or rejected.
        let built = |path: Option<&str>, rejected: Option<&str>| {
            path.is_some() || rejected.is_some()
        };
        assert_eq!(
            built(FP16::cpu_path(), FP16::cpu_rejected()),
            avx && f16c
        );
        assert_eq!(
            built(E3M4::cpu_path(), E3M4::cpu_rejected()),
            avx2
        );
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
        let mut none = x86([None; 5]);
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
        let mut paths = x86([None, None, None, Some("F16C"), None]);
        for i in [0, 4] {
            paths.paths[i].lacks = vec!["AVX2"];
        }
        for i in [1, 2] {
            paths.paths[i].lacks = vec!["AVX2", "FMA"];
        }
        let row = cpu_paths_check(&paths);
        assert_eq!(status_of(&row), "warn");
        let parts = parts(&row);
        assert!(
            parts.contains(
                &"scan, E3M4 conversion take the scalar code: the \
                  CPU lacks AVX2"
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
            Some("AVX2"),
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
        assert!(is_preloaded("$libdir/pg_cubelet"));
        assert!(is_preloaded("a, \"/usr/lib/pg_cubelet.dylib\""));
        assert!(!is_preloaded(""));
        assert!(!is_preloaded("/opt/pg_cubelet/other"));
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
            status_of(&worker_check(
                true,
                true,
                Some(true),
                true,
                &[]
            )),
            "ok"
        );
        assert_eq!(
            status_of(&worker_check(
                false,
                true,
                Some(true),
                false,
                &[]
            )),
            "ok"
        );
        let off = worker_check(false, false, Some(true), true, &[]);
        assert_eq!(status_of(&off), "warn");
        assert!(off.3.unwrap().contains("worker_enabled"));
        let not_preloaded =
            worker_check(false, true, Some(false), true, &[]);
        assert!(
            not_preloaded.2.contains("not preloaded"),
            "{not_preloaded:?}"
        );
    }

    /// Leaving a database out of `cubelet.databases` may be meant:
    /// only a known need of the worker makes it a warning.
    #[test]
    fn a_database_left_out_warns_only_if_it_needs_the_worker() {
        let warned = left_out_check(Some(true), &[], "list it");
        assert_eq!(status_of(&warned), "warn");
        assert!(warned.2.contains("cubelet.databases"), "{warned:?}");
        assert_eq!(hint_of(&warned), "list it");

        let unneeded = left_out_check(Some(false), &[], "list it");
        assert_eq!(status_of(&unneeded), "ok");
        let unseen = left_out_check(None, &[], "list it");
        assert_eq!(status_of(&unseen), "ok");
        assert!(unseen.2.contains("cannot see"), "{unseen:?}");
    }

    #[test]
    fn a_stopped_launcher_names_the_outgrown_flat_indexes() {
        let grown = ["public.grown_idx".to_owned()];
        let warned =
            worker_check(false, false, Some(true), true, &grown);
        assert_eq!(status_of(&warned), "warn");
        for said in ["public.grown_idx", "small_n_threshold"] {
            assert!(warned.2.contains(said), "{warned:?}");
        }
        // Perhaps nothing is scheduled.
        assert!(
            !warned.2.contains("scheduled maintenance"),
            "{warned:?}"
        );
        // `cubelet.auto_maintain` off: the worker would leave it.
        assert_eq!(
            status_of(&worker_check(
                false,
                false,
                Some(true),
                false,
                &grown
            )),
            "ok"
        );
    }

    #[test]
    fn missing_opclasses_fail_with_the_remedy_for_the_cause() {
        let all = [
            opclass_names(VectorType::Vector),
            opclass_names(VectorType::Halfvec),
        ]
        .concat();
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
            opclass_names(VectorType::Halfvec)
                .into_iter()
                .map(String::from)
                .collect(),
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
            both.2.contains("is not zero): public.a; not checked")
                && both.2.ends_with(": public.b"),
            "{both:?}"
        );
    }

    #[test]
    fn unservable_indexes_fail_and_name_the_way_out() {
        let healthy = Indexes {
            total: 2,
            ..Indexes::default()
        };
        assert_eq!(
            status_of(&index_format_check(Ok(&healthy))),
            "ok"
        );

        // Unreadable beats busy.
        let unreadable = Indexes {
            unreadable: vec!["public.c".into()],
            busy: vec!["public.b".into()],
            ..Indexes::default()
        };
        // A failed listing: both rows say so, neither passes.
        let [format, calibration] =
            listing_rows(&Err("boom".to_string()));
        assert_eq!(format.0, "index_format");
        assert_eq!(status_of(&format), "fail");
        assert!(format.2.contains("boom"), "{format:?}");
        assert!(
            format.3.as_deref().is_some_and(|hint| {
                hint.contains("SELECT * FROM cubelet.doctor()")
            }),
            "{format:?}"
        );
        assert_eq!(calibration.0, "calibration");
        assert_eq!(status_of(&calibration), "warn");

        let row = index_format_check(Ok(&unreadable));
        assert_eq!(status_of(&row), "fail");
        assert!(row.2.contains("public.c"));
        let hint = row.3.unwrap();
        assert!(hint.contains("REINDEX INDEX"), "{hint}");

        let busy = Indexes {
            busy: vec!["public.b".into()],
            ..Indexes::default()
        };
        assert_eq!(status_of(&index_format_check(Ok(&busy))), "warn");

        // A read that raised names its error, next to the
        // unreadable ones.
        let failed = Indexes {
            unreadable: vec!["public.c".into()],
            failed: vec!["public.d: boom (SQLSTATE 53200)".into()],
            ..Indexes::default()
        };
        let row = index_format_check(Ok(&failed));
        assert_eq!(status_of(&row), "fail");
        assert!(
            row.2.contains("public.c; not checked")
                && row.2.ends_with("public.d: boom (SQLSTATE 53200)"),
            "{row:?}"
        );
        let hint = row.3.unwrap();
        assert!(hint.contains("cubelet.doctor() again"), "{hint}");
    }

    #[test]
    fn a_parked_schedule_fails_and_an_unreadable_table_warns() {
        let parked = Schedules {
            count: Some(2),
            parked: vec!["public.idx".into()],
            ..Schedules::default()
        };
        let row = maintenance_check(&parked, true, &[]);
        assert_eq!(status_of(&row), "fail");
        assert!(row.3.unwrap().contains("schedule_maintenance"));
        assert_eq!(
            status_of(&maintenance_check(
                &Schedules::default(),
                false,
                &[]
            )),
            "warn"
        );
        let healthy = Schedules {
            count: Some(0),
            ..Schedules::default()
        };
        assert!(
            maintenance_check(&healthy, false, &[])
                .2
                .contains("auto_maintain is off")
        );
    }

    #[test]
    fn a_failing_schedule_and_a_failed_read_warn() {
        let failing = Schedules {
            count: Some(2),
            failing: vec!["public.idx".into()],
            ..Schedules::default()
        };
        let row = maintenance_check(&failing, true, &[]);
        assert_eq!(status_of(&row), "warn");
        assert!(row.2.contains("public.idx"), "{row:?}");
        assert!(row.3.unwrap().contains("maintenance_status()"));

        let failed = Schedules {
            error: Some("no such thing".into()),
            ..Schedules::default()
        };
        let row = maintenance_check(&failed, true, &[]);
        assert_eq!(status_of(&row), "warn");
        assert!(row.2.contains("no such thing"), "{row:?}");
    }

    #[test]
    fn a_worker_that_does_not_run_warns_beside_its_launcher() {
        for (trouble, said) in [
            (Trouble::NoSlot, "max_worker_processes"),
            (Trouble::CutOff, "server log"),
        ] {
            let row = trouble_check(trouble, true, &[]);
            assert_eq!(status_of(&row), "warn");
            assert!(hint_of(&row).contains(said), "{row:?}");
            let row = trouble_check(trouble, false, &[]);
            assert_eq!(status_of(&row), "ok");
        }
    }

    #[test]
    fn uncounted_searches_warn_once_an_index_is_scheduled() {
        for (count, status) in [(0, "ok"), (1, "warn")] {
            let schedules = Schedules {
                count: Some(count),
                uncounted: true,
                ..Schedules::default()
            };
            let row = maintenance_check(&schedules, true, &[]);
            assert_eq!(status_of(&row), status, "{row:?}");
        }
    }

    #[test]
    fn a_rebuild_left_to_the_owner_warns_once_an_index() {
        let names = |names: &[&str]| -> Vec<String> {
            names.iter().map(|n| (*n).to_owned()).collect()
        };
        let due = rebuilds_due(
            &names(&["public.flat", "public.both"]),
            &names(&["public.both", "public.debt"]),
        );
        assert_eq!(
            due,
            names(&["public.both", "public.debt", "public.flat"])
        );
        let schedules = Schedules {
            count: Some(2),
            ..Schedules::default()
        };
        let row = maintenance_check(&schedules, true, &due);
        assert_eq!(status_of(&row), "warn");
        assert!(row.2.contains("public.debt"), "{row:?}");
        assert!(row.3.unwrap().contains("REINDEX INDEX"));
        let row = maintenance_check(&schedules, true, &[]);
        assert_eq!(status_of(&row), "ok");
        // Beside what else there is to say.
        for (schedules, status, said) in [
            (Schedules::default(), "warn", "not visible"),
            (
                Schedules {
                    count: Some(2),
                    parked: vec!["public.idx".into()],
                    ..Schedules::default()
                },
                "fail",
                "parked",
            ),
            (
                Schedules {
                    count: Some(2),
                    uncounted: true,
                    ..Schedules::default()
                },
                "warn",
                "track_counts",
            ),
        ] {
            let row = maintenance_check(&schedules, true, &due);
            assert_eq!(status_of(&row), status);
            assert!(
                row.2.contains(said)
                    && row.2.contains("public.debt")
                    && row.3.as_ref().unwrap().contains("REINDEX"),
                "{row:?}"
            );
        }
    }
}
