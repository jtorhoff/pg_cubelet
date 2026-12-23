/// The worker's lock is its database's, held by one worker. SQL's
/// advisory locks are others, whatever their keys: neither one of
/// this database nor of another counts, or stops the lock.
#[pg_test]
fn the_workers_lock_is_not_sqls() {
    use crate::worker::{
        WORKER_LOCK_MAGIC, try_take_singleton_lock,
        worker_lock_held_for,
    };

    let here = crate::pg::current_database();
    let elsewhere = Spi::get_one::<pg_sys::Oid>(
        r#"
            SELECT oid
            FROM pg_database
            WHERE
                datname = 'template1'
        "#,
    )
    .expect("the other database")
    .unwrap();
    for database in [here, elsewhere] {
        Spi::run_with_args(
            "SELECT pg_advisory_lock($1, $2::INTEGER)",
            &[WORKER_LOCK_MAGIC.into(), database.into()],
        )
        .expect("a lock with the worker's keys");
        assert!(!worker_lock_held_for(database), "{database}");
    }

    assert!(try_take_singleton_lock(), "free");
    assert!(worker_lock_held_for(here));
    assert!(!worker_lock_held_for(elsewhere));
    assert!(!try_take_singleton_lock(), "taken");
    assert!(worker_lock_held_for(here), "and kept");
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
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    owe(&index);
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
