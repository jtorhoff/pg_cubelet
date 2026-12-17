// ---- worker/launcher advisory-lock test synchronization ----
//
// The singleton-lock tests touch the same cluster-wide advisory locks
// the real worker uses, and `#[pg_test]`s run in parallel backends
// (processes), so `TestSerializeGuard` serializes them with a
// dedicated advisory lock.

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

/// RAII guard for `worker::WORKER_LOCK_MAGIC`. [`Self::acquire`]
/// takes it with `pg_advisory_lock` to simulate another worker; for a
/// lock `try_take_singleton_lock` took, construct the unit struct for
/// its release. Released in `Drop` because the lock is session-scoped
/// and doesn't roll back with the test.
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

/// Single-worker guard: holds this database's advisory lock in this
/// session first (see `worker::try_take_singleton_lock` for why that
/// is deterministic from one connection), then asserts the worker's
/// startup guard refuses to run.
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
    build_index_with_drift(table, 1, 1000, 300);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.1)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let mut guard = crate::worker::VersionGuard::new();
    let (skipped, warnings) = capture_warnings(|| {
        crate::worker::guarded(&mut guard, "0.0.0-forced", || {
            crate::maintain::run_round(&[])
        })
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
        || crate::maintain::run_round(&[]),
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

/// The launcher's slot count takes in the background workers (its
/// own process among them) and leaves out this client backend.
#[pg_test]
fn the_slot_count_takes_in_background_workers_only() {
    let in_use = crate::rebuilder::background_workers_in_use().others;
    let launchers = Spi::get_one::<i64>(
        "SELECT count(*) FROM pg_stat_activity WHERE backend_type = \
         'pg_cubelet launcher'",
    )
    .expect("count the launcher")
    .unwrap();
    assert!(in_use >= launchers, "{in_use} < {launchers}");
    let clients = Spi::get_one::<i64>(
        "SELECT count(*) FROM pg_stat_activity WHERE backend_type = \
         'client backend'",
    )
    .expect("count the clients")
    .unwrap();
    let all =
        Spi::get_one::<i64>("SELECT count(*) FROM pg_stat_activity")
            .expect("count all")
            .unwrap();
    assert!(in_use <= all - clients, "{in_use} {all} {clients}");
}
