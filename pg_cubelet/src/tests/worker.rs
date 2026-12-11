// ---- worker/launcher-advisory-lock test synchronization ----
//
// `worker_singleton_lock_guard_exits_when_already_held` and
// `worker_singleton_lock_guard_acquires_when_free` read or write
// the *same* cluster-wide
// `worker::WORKER_LOCK_MAGIC`/`worker::LAUNCHER_LOCK_MAGIC`
// advisory locks this crate's real code uses to detect "is a
// worker/ launcher running". `cargo pgrx test` runs `#[pg_test]`s
// in parallel by default, and each one is its own separate
// Postgres backend *process* — so a plain in-process
// `std::sync::Mutex` can't serialize these tests against each
// other; only a lock Postgres's own (genuinely cross-process)
// lock manager understands can. `TestSerializeGuard` is exactly
// that: a separate, dedicated advisory lock all of them hold for
// their entire lock-touching section, so at most one ever runs
// that section at a time.

/// Dedicated advisory-lock key for [`TestSerializeGuard`] —
/// distinct from `worker::WORKER_LOCK_MAGIC` itself (the lock
/// being tested/simulated here), so acquiring this one never
/// contends with whatever a test is about to do to *that* lock.
const TEST_SERIALIZE_LOCK_MAGIC: i64 = 0x4342_5453; // b"CBTS"

/// RAII guard for [`TEST_SERIALIZE_LOCK_MAGIC`]: blocks (a plain,
/// session-scoped `pg_advisory_lock` — not
/// `pg_try_advisory_lock`) until no other guard-holding test is
/// mid-flight, and releases on every exit path via `Drop` (which
/// still runs during a panic's unwind), rather than only after
/// every assertion in the guarded section happens to pass.
struct TestSerializeGuard;

impl TestSerializeGuard {
    fn acquire() -> Self {
        Spi::run(&format!(
            "SELECT pg_catalog.\
             pg_advisory_lock({TEST_SERIALIZE_LOCK_MAGIC})"
        ))
        .expect("acquire test-serialize lock");
        Self
    }
}

impl Drop for TestSerializeGuard {
    fn drop(&mut self) {
        // Best-effort: a failure releasing this must never mask
        // whatever the test itself was already panicking about.
        let _ = Spi::run(&format!(
            "SELECT pg_catalog.\
             pg_advisory_unlock({TEST_SERIALIZE_LOCK_MAGIC})"
        ));
    }
}

/// RAII guard for `worker::WORKER_LOCK_MAGIC` itself.
/// [`Self::acquire`] takes it directly via `pg_advisory_lock`
/// (bypassing `pg_try_advisory_lock`/
/// `worker::try_take_singleton_lock`) to simulate
/// "another worker already holds this database's lock"; for a
/// lock `try_take_singleton_lock` itself already took,
/// construct the guard directly (it's a unit struct) purely
/// for the `Drop`-based release. Released on every exit path
/// via `Drop` rather than a manual `pg_advisory_unlock` call
/// an earlier failed assertion could skip — this lock is
/// session-scoped, so unlike everything else these tests
/// touch, it doesn't roll back with the test's own transaction.
struct WorkerLockTestGuard;

impl WorkerLockTestGuard {
    fn acquire() -> Self {
        Spi::run(&format!(
            r#"
                SELECT pg_catalog.pg_advisory_lock({}, (
                    SELECT oid::INTEGER
                    FROM pg_catalog.pg_database
                    WHERE
                        datname = pg_catalog.current_database()
                ))
            "#,
            crate::worker::WORKER_LOCK_MAGIC
        ))
        .expect("acquire worker lock");
        Self
    }
}

impl Drop for WorkerLockTestGuard {
    fn drop(&mut self) {
        let _ = Spi::run(&format!(
            r#"
                SELECT pg_catalog.pg_advisory_unlock({}, (
                    SELECT oid::INTEGER
                    FROM pg_catalog.pg_database
                    WHERE
                        datname = pg_catalog.current_database()
                ))
            "#,
            crate::worker::WORKER_LOCK_MAGIC
        ));
    }
}

/// Single-worker guard: simulates another worker already holding
/// this database's advisory lock by taking it in this same
/// session first (see `worker::try_take_singleton_lock`'s rustdoc
/// for why a probe-then-acquire shape, not a bare re-acquire
/// attempt, is what makes this deterministic from one
/// `#[pg_test]` connection), then asserts the worker's own
/// startup guard fn refuses to run.
#[pg_test]
fn worker_singleton_lock_guard_exits_when_already_held() {
    let _serialize = TestSerializeGuard::acquire();
    let _worker_lock = WorkerLockTestGuard::acquire();

    assert!(
        !crate::worker::try_take_singleton_lock(),
        "guard must refuse to run while another backend holds the \
         lock"
    );
}

/// The other half of
/// [`worker_singleton_lock_guard_exits_when_already_held`]:
/// with nobody holding the lock, the guard both reports success
/// and actually takes it (so `worker::worker_lock_held` now
/// sees it granted).
#[pg_test]
fn worker_singleton_lock_guard_acquires_when_free() {
    let _serialize = TestSerializeGuard::acquire();
    assert!(
        crate::worker::try_take_singleton_lock(),
        "guard must succeed when nobody holds the lock"
    );
    // Already held by the `try_take_singleton_lock()` call above
    // — this guard only owns its (eventual) release.
    let _worker_lock = WorkerLockTestGuard;
    assert!(
        crate::worker::worker_lock_held(),
        "the lock this guard just took must now be visible as held"
    );
}

/// The worker version guard's skip path, driven as the worker
/// drives it (`worker::guarded` around the maintenance round)
/// with a forced mismatch: nothing is rebuilt, and the same round
/// with the real version rebuilds the drifted index.
#[pg_test]
fn worker_version_guard_skips_maintenance_while_the_versions_differ()
{
    install_am_opclasses();
    let table = "wvg_skip";
    build_local_index_with_drift(table, 1, 1000, 300);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.1)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let mut guard = crate::worker::VersionGuard::new();
    let (skipped, warnings) = capture_warnings(|| {
        crate::worker::guarded(
            &mut guard,
            "0.0.0-forced",
            crate::maintain::run_round,
        )
    });
    assert_eq!(
        skipped, None,
        "a version mismatch must skip the round"
    );
    assert!(
        warnings.iter().any(|w| w.contains("idle")),
        "warnings = {warnings:?}"
    );
    assert_eq!(
        drift_of(&index).0,
        300,
        "a skipped round rebuilds nothing"
    );

    let ran = crate::worker::guarded(
        &mut guard,
        env!("CARGO_PKG_VERSION"),
        crate::maintain::run_round,
    );
    assert_eq!(ran, Some(1), "matching versions run the round");
    assert_eq!(drift_of(&index).0, 0);
}

/// On a fresh install the library and the catalog agree, so the
/// worker does not idle. `worker_version()` is STABLE and
/// keeps the default PUBLIC `EXECUTE`.
#[pg_test]
fn worker_version_reports_matching_versions_on_a_fresh_install() {
    let (compiled, installed, idle) =
        Spi::get_three::<String, String, bool>(
            r#"
                SELECT
                    compiled,
                    installed,
                    idle
                FROM cubelet.worker_version()
            "#,
        )
        .expect("worker_version");
    assert_eq!(compiled.as_deref(), Some(env!("CARGO_PKG_VERSION")));
    assert_eq!(
        installed, compiled,
        "installed == compiled on a fresh install"
    );
    assert_eq!(idle, Some(false));

    let extversion = Spi::get_one::<String>(
        r#"
            SELECT extversion::TEXT
            FROM pg_catalog.pg_extension
            WHERE
                extname = 'pg_cubelet'
        "#,
    )
    .expect("extversion");
    assert_eq!(installed, extversion);

    let (volatility, public_execute) = Spi::get_two::<String, bool>(
        r#"
                SELECT
                    provolatile::TEXT,
                    proacl IS NULL
                FROM pg_catalog.pg_proc
                WHERE
                    oid = 'cubelet.worker_version()'::REGPROCEDURE
            "#,
    )
    .expect("pg_proc");
    assert_eq!(volatility.as_deref(), Some("s"));
    assert_eq!(public_execute, Some(true));
}
