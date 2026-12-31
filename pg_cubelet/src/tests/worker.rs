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

/// Nor is the launcher's: a role that holds an advisory lock with its
/// key does not have `cubelet.doctor()` report it as running.
#[pg_test]
fn the_launchers_lock_is_not_sqls() {
    use crate::worker::{LAUNCHER_LOCK_MAGIC, launcher_lock_held};

    // The test cluster keeps the launcher off.
    assert!(!launcher_lock_held(), "free");
    Spi::run_with_args(
        "SELECT pg_advisory_lock($1, 0)",
        &[LAUNCHER_LOCK_MAGIC.into()],
    )
    .expect("a lock with the launcher's key");
    assert!(!launcher_lock_held(), "still free");
}

/// The databases the launcher serves: every one but the templates and
/// those that take no connections, or those `cubelet.databases`
/// names, a template too.
#[pg_test]
fn the_launcher_serves_the_databases_it_is_told_to() {
    let oid = |name: &str| {
        Spi::get_one_with_args::<pg_sys::Oid>(
            r#"
                SELECT oid
                FROM pg_database
                WHERE
                    datname = $1
            "#,
            &[name.into()],
        )
        .expect("a database's oid")
        .unwrap()
    };
    let [app, open, closed] =
        ["postgres", "template1", "template0"].map(oid);

    let all = crate::worker::scan_all_databases();
    assert!(all.contains(&app) && !all.contains(&open), "{all:?}");
    assert!(!all.contains(&closed), "{all:?}");

    let names = ["template1", "template0", "nope"].map(String::from);
    assert_eq!(crate::worker::explicit_databases(&names), [open]);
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
        skipped,
        Err(crate::worker::NotRun::Skipped),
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
    assert_eq!(ran, Ok(1), "matching versions run the round");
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

/// Without the extension the guard runs nothing, as the tables are
/// gone, and says so for the worker to exit.
#[pg_test]
fn a_round_without_the_extension_ends_the_worker() {
    Spi::run(
        r#"
            UPDATE pg_extension
            SET
                extname = 'gone'
            WHERE
                extname = 'pg_cubelet'
        "#,
    )
    .expect("hide the extension");
    let ran = crate::worker::guarded(
        &mut crate::worker::VersionGuard::new(),
        env!("CARGO_PKG_VERSION"),
        || panic!("a round without the extension"),
    );
    assert_eq!(ran, Err::<(), _>(crate::worker::NotRun::Gone));
}

/// The guard holds off a `DROP EXTENSION` while a check runs, whose
/// tables would go with it.
#[pg_test]
fn a_guarded_check_keeps_the_extension() {
    let held = crate::worker::guarded(
        &mut crate::worker::VersionGuard::new(),
        env!("CARGO_PKG_VERSION"),
        || {
            Spi::get_one::<i64>(
                r#"
                    SELECT COUNT(*)
                    FROM pg_locks
                    WHERE
                        pid = pg_backend_pid()
                        AND classid = 'pg_extension'::REGCLASS
                        AND mode = 'AccessShareLock'
                        AND locktype = 'object'
                "#,
            )
            .expect("this backend's locks")
        },
    );
    assert_eq!(held, Ok(Some(1)));
}

/// The launcher's reading of `pg_database`, which has no SQL, is
/// SQL's.
#[pg_test]
fn the_launcher_reads_the_databases_sql_shows() {
    let mut read: Vec<_> = crate::pg::databases()
        .into_iter()
        .map(|db| {
            (
                db.name.into_string().expect("an ASCII name"),
                db.oid,
                db.allows_connections,
                db.is_template,
            )
        })
        // Other tests create and drop theirs meanwhile.
        .filter(|(name, ..)| {
            ["postgres", "template0", "template1"]
                .contains(&name.as_str())
        })
        .collect();
    read.sort_by(|a, b| a.0.cmp(&b.0));
    let shown: Vec<_> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        datname::TEXT AS name,
                        oid,
                        datallowconn,
                        datistemplate
                    FROM pg_database
                    WHERE
                        datname IN ('postgres', 'template0',
                            'template1')
                    ORDER BY datname COLLATE "C"
                "#,
                None,
                &[],
            )
            .expect("pg_database")
            .map(|row| {
                (
                    crate::spi::col::<String>(&row, "name"),
                    crate::spi::col::<pg_sys::Oid>(&row, "oid"),
                    crate::spi::col::<bool>(&row, "datallowconn"),
                    crate::spi::col::<bool>(&row, "datistemplate"),
                )
            })
            .collect()
    });
    assert_eq!(shown.len(), 3);
    assert_eq!(read, shown);
}

/// A database that an interrupted `DROP DATABASE` left invalid gets
/// no worker, as it gets no autovacuum: each would end in a FATAL.
#[pg_test]
fn the_launcher_passes_over_an_invalid_database() {
    let here = dblink_conninfo();
    let db = "cubelet_half_dropped";
    dblink_exec(
        &here,
        &format_sql(
            "DROP DATABASE IF EXISTS %I WITH (FORCE)",
            &[&db],
        ),
    );
    dblink_exec(&here, &format_sql("CREATE DATABASE %I", &[&db]));
    let oid = Spi::get_one_with_args::<pg_sys::Oid>(
        r#"
            SELECT oid
            FROM pg_database
            WHERE
                datname = $1
        "#,
        &[db.into()],
    )
    .expect("the database oid")
    .unwrap();
    assert!(crate::worker::scan_all_databases().contains(&oid));
    // What `DROP DATABASE` commits before it removes the files.
    dblink_exec(
        &here,
        &format_sql(
            r#"
                UPDATE pg_database
                SET
                    datconnlimit = -2
                WHERE
                    datname = %L
            "#,
            &[&db],
        ),
    );
    assert!(!crate::worker::scan_all_databases().contains(&oid));
    assert!(
        crate::worker::explicit_databases(&[db.to_string()])
            .is_empty()
    );
    dblink_exec(&here, &format_sql("DROP DATABASE %I", &[&db]));
}

/// The launcher is in no database, so it needs none and keeps none
/// from being dropped; and Postgres starts it again after a
/// `pg_terminate_backend`.
#[pg_test]
fn a_terminated_launcher_comes_back() {
    let conninfo = dblink_conninfo();
    let running = r#"
        SELECT COUNT(*)
        FROM pg_stat_activity
        WHERE
            backend_type = 'pg_cubelet launcher'
            AND datid IS NULL
            AND pid <> %L
    "#;
    wait_until(&conninfo, running, &[&0]);
    let pid = dblink_i64(
        &conninfo,
        r#"
            SELECT pid
            FROM pg_stat_activity
            WHERE
                backend_type = 'pg_cubelet launcher'
        "#,
    );
    Spi::run_with_args(
        "SELECT pg_terminate_backend($1::INTEGER)",
        &[pid.into()],
    )
    .expect("terminate the launcher");
    wait_until(&conninfo, running, &[&pid]);
}

/// The launcher spawns workers for as long as the server runs: a
/// handle let go leaves no memory behind.
#[pg_test]
fn a_dropped_worker_handle_frees_its_memory() {
    // Without the extension: the worker exits at once.
    let elsewhere = Spi::get_one::<pg_sys::Oid>(
        r#"
            SELECT oid
            FROM pg_database
            WHERE
                datname = 'postgres'
        "#,
    )
    .expect("the other database")
    .unwrap();
    let used_after = |workers: usize| {
        for _ in 0..workers {
            crate::worker::start_test_rounds(elsewhere, 0)
                .wait_for_shutdown()
                .expect("the worker ended");
        }

        Spi::get_one::<i64>(
            r#"
                SELECT used_bytes
                FROM pg_backend_memory_contexts
                WHERE
                    name = 'TopMemoryContext'
            "#,
        )
        .expect("the memory in use")
        .unwrap()
    };
    // The first also allocates what the session keeps.
    used_after(1);
    let before = used_after(1);
    assert_eq!(used_after(5), before);
}
