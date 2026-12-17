fn doctor_rows() -> Vec<(String, String, String, Option<String>)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.doctor()
                "#,
                None,
                &[],
            )
            .expect("select from cubelet.doctor")
            .map(|row| {
                (
                    row.get_by_name::<String, _>("check_name")
                        .expect("get check_name")
                        .expect("check_name is NOT NULL"),
                    row.get_by_name::<String, _>("status")
                        .expect("get status")
                        .expect("status is NOT NULL"),
                    row.get_by_name::<String, _>("detail")
                        .expect("get detail")
                        .expect("detail is NOT NULL"),
                    row.get_by_name::<String, _>("hint")
                        .expect("get hint"),
                )
            })
            .collect()
    })
}

fn doctor_check(
    rows: &[(String, String, String, Option<String>)],
    name: &str,
) -> (String, String, Option<String>) {
    let row = rows
        .iter()
        .find(|row| row.0 == name)
        .unwrap_or_else(|| panic!("no {name} row in {rows:?}"));

    (row.1.clone(), row.2.clone(), row.3.clone())
}

/// The checks in their fixed order, all `ok` on a healthy install
/// (preloaded, pgvector and the opclasses present, nothing
/// scheduled).
#[pg_test]
fn doctor_reports_every_check_ok_on_a_healthy_install() {
    am_format_native("doctor_ok", false);
    let rows = doctor_rows();
    let names: Vec<_> =
        rows.iter().map(|row| row.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "version",
            "shared_preload_libraries",
            "pgvector",
            "operator_classes",
            "index_format",
            "calibration",
            "worker",
            "worker_slots",
            "maintenance",
            "cpu_paths",
        ]
    );

    for row in &rows {
        // Off CI, a CPU without a path's features may warn; not a
        // rejected path, nor a fallback with the features present
        // (both hint to report a bug). CI's runners have them all.
        let hint = row.3.as_deref().unwrap_or("");
        if row.0 == "cpu_paths"
            && std::env::var_os("CI").is_none()
            && row.2.contains("the CPU lacks")
            && !hint.contains("report SELECT version()")
        {
            continue;
        }
        assert_eq!(row.1, "ok", "{row:?}");
    }
}

/// `cpu_paths` names the paths this backend runs, each as its
/// module reports it, and on x86_64 each feature the build enables
/// as assumed and each other one a path checks as detected.
#[pg_test]
fn doctor_names_the_cpu_paths() {
    let (_, detail, _) = doctor_check(&doctor_rows(), "cpu_paths");
    let parts: Vec<&str> = detail.split("; ").collect();
    let scan = crate::engine::kernel::detect();
    let distance = crate::engine::distance::Kernel::best();
    let scalar =
        |path: Option<&'static str>| path.unwrap_or("scalar");
    let want = [
        format!("scan: {}", scan.name()),
        format!("distance: {}", distance.name()),
        format!(
            "k-means: {}",
            scalar(crate::engine::distance::dot_tile_path())
        ),
        format!(
            "f16 conversion: {}",
            scalar(crate::vector::halves_cpu_path())
        ),
    ];
    assert!(parts.len() > want.len(), "{detail}");
    assert_eq!(parts[..want.len()], want, "{detail}");
    let how = &parts[want.len()..];
    assert_eq!(
        how.contains(&"NEON is the CPU's baseline"),
        cfg!(target_arch = "aarch64"),
        "{detail}"
    );
    // A warn's problems follow these parts: find them by prefix.
    let part = |prefix: &str| {
        how.iter().find_map(|p| p.strip_prefix(prefix))
    };
    let assumed: Vec<&str> = part("built assuming at least ")
        .map(|rest| {
            rest.strip_suffix(
                " (on a CPU without them the library crashes \
                 Postgres)",
            )
            .unwrap_or_else(|| panic!("{detail}"))
            .split(", ")
            .collect()
        })
        .unwrap_or_default();
    let at_runtime: Vec<&str> =
        part("features detected at runtime: ")
            .map(|rest| rest.split(", ").collect())
            .unwrap_or_default();
    if !cfg!(target_arch = "x86_64") {
        assert!(assumed.is_empty() && at_runtime.is_empty());

        return;
    }
    // Each feature by its `target_feature`; the paths check all but
    // the first two.
    let built = [
        ("SSE4.2", cfg!(target_feature = "sse4.2")),
        ("POPCNT", cfg!(target_feature = "popcnt")),
        ("AVX", cfg!(target_feature = "avx")),
        ("AVX2", cfg!(target_feature = "avx2")),
        ("FMA", cfg!(target_feature = "fma")),
        ("F16C", cfg!(target_feature = "f16c")),
        ("AVX-512F", cfg!(target_feature = "avx512f")),
        ("AVX-512BW", cfg!(target_feature = "avx512bw")),
        (
            "AVX-512 VPOPCNTDQ",
            cfg!(target_feature = "avx512vpopcntdq"),
        ),
    ];
    let want_assumed: Vec<&str> = built
        .iter()
        .filter(|(_, on)| *on)
        .map(|(f, _)| *f)
        .collect();
    let want_at_runtime: Vec<&str> = built[2..]
        .iter()
        .filter(|(_, on)| !on)
        .map(|(f, _)| *f)
        .collect();
    assert_eq!(assumed, want_assumed, "{detail}");
    assert_eq!(at_runtime, want_at_runtime, "{detail}");
}

/// The index check names what this build cannot serve: an index
/// of an older format (`reindex_native_indexes` rebuilds it) and
/// one with a layout tag no build wrote (`REINDEX INDEX` it).
#[pg_test]
fn doctor_names_unreadable_indexes() {
    am_format_native("doctor_old", false);
    am_format_native("doctor_tag", false);
    am_format_set("doctor_old_idx", 2);
    am_format_write("doctor_tag_idx", 0, 99);
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "index_format");
    assert_eq!(status, "fail", "{detail}");
    assert!(
        detail.contains("public.doctor_old_idx")
            && detail.contains("public.doctor_tag_idx"),
        "{detail}"
    );
    let hint = hint.unwrap_or_default();
    assert!(
        hint.contains("reindex_native_indexes")
            && hint.contains("REINDEX INDEX"),
        "{hint}"
    );
}

/// With `cubelet.auto_maintain` on and an index scheduled, a
/// stopped launcher is a `warn` that says why; a parked
/// schedule is a `fail`.
#[pg_test]
fn doctor_flags_scheduled_maintenance_without_a_worker_and_a_parked_schedule()
 {
    am_format_native("doctor_maint", false);
    Spi::run(
        "SELECT cubelet.schedule_maintenance('doctor_maint_idx')",
    )
    .expect("schedule");
    Spi::run("SET cubelet.auto_maintain = off")
        .expect("disable auto_maintain");
    let (status, _, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(
        status, "ok",
        "auto_maintain is off: nothing needs the worker"
    );

    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "warn", "{detail}");
    assert!(
        detail.contains("cubelet.worker_enabled is off"),
        "{detail}"
    );
    assert!(hint.unwrap_or_default().contains("worker_enabled = on"));

    Spi::run(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
        "#,
    )
    .expect("park");
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "maintenance");
    assert_eq!(status, "fail", "{detail}");
    assert!(detail.contains("doctor_maint_idx"), "{detail}");
}

/// With a stale index, `index_format` is a `warn` only while the
/// worker rebuilds it (`cubelet.auto_reindex` on and the launcher
/// running), a `fail` with the manual hint otherwise; `worker`
/// warns while the launcher is down and a stale index waits, and
/// not with `cubelet.auto_reindex` off.
#[pg_test]
fn doctor_says_the_worker_rebuilds_a_stale_index_only_when_it_can() {
    am_format_native("doctor_reb", false);
    am_format_set("doctor_reb_idx", 2);
    Spi::run("SET cubelet.auto_maintain = off")
        .expect("nothing scheduled needs the worker");
    let checks = || {
        let rows = doctor_rows();

        (
            doctor_check(&rows, "index_format"),
            doctor_check(&rows, "worker"),
        )
    };

    let (format, worker) = checks();
    assert_eq!(format.0, "fail", "no launcher: {format:?}");
    assert_eq!(worker.0, "warn", "a stale index waits: {worker:?}");
    assert!(worker.1.contains("do not run"), "{worker:?}");

    let magic = crate::worker::LAUNCHER_LOCK_MAGIC;
    Spi::run(&format!("SELECT pg_advisory_lock({magic}, 0)"))
        .expect("stand in for the launcher");
    let (format, worker) = checks();
    assert_eq!(format.0, "warn", "the worker rebuilds: {format:?}");
    assert!(format.1.contains("cubelet.auto_reindex"), "{format:?}");
    assert_eq!(worker.0, "ok", "{worker:?}");

    Spi::run("SET cubelet.auto_reindex = off").expect("switch off");
    let (format, worker) = checks();
    assert_eq!(format.0, "fail", "auto_reindex off: {format:?}");
    assert!(
        format.2.unwrap_or_default().contains("auto_reindex"),
        "the hint names the setting"
    );
    assert_eq!(
        worker.0, "ok",
        "nothing needs the worker: {worker:?}"
    );
    Spi::run(&format!("SELECT pg_advisory_unlock({magic}, 0)"))
        .expect("release");
}

#[pg_test]
fn doctor_keeps_going_when_the_index_listing_raises() {
    Spi::run("CREATE TEMP TABLE listing_probe (x INT)")
        .expect("temp table");
    let listed = crate::doctor::guarded(|| {
        Spi::run("INSERT INTO listing_probe VALUES (1)")
            .expect("insert");
        crate::errors::error_with_code(
            PgSqlErrorCode::ERRCODE_DATA_EXCEPTION,
            "listing boom",
            None,
            None,
        )
    });
    let message = listed.unwrap_err();
    assert!(
        message.contains("listing boom") && message.contains("22000"),
        "{message}"
    );
    // The listing's writes are rolled back; the transaction lives.
    assert_eq!(
        Spi::get_one::<i64>("SELECT count(*) FROM listing_probe")
            .unwrap(),
        Some(0)
    );
}

#[pg_test]
fn doctor_raises_a_cancel_or_termination_during_the_listing() {
    for code in [
        PgSqlErrorCode::ERRCODE_QUERY_CANCELED,
        PgSqlErrorCode::ERRCODE_ADMIN_SHUTDOWN,
        PgSqlErrorCode::ERRCODE_IDLE_SESSION_TIMEOUT,
    ] {
        let outcome = crate::guard::rolled_back_caught(|| {
            crate::doctor::guarded(|| {
                crate::errors::error_with_code(
                    code,
                    "ended",
                    Some("the detail"),
                    Some("the hint"),
                )
            })
        });
        // Raised again whole.
        let raised = outcome.unwrap_err();
        assert_eq!(raised.code, code, "{code:?}");
        assert_eq!(raised.detail.as_deref(), Some("the detail"));
        assert_eq!(raised.hint.as_deref(), Some("the hint"));
    }
    // "Try later" is not an end: it is the listing's failure.
    let later = crate::doctor::guarded(|| {
        crate::errors::error_with_code(
            PgSqlErrorCode::ERRCODE_CANNOT_CONNECT_NOW,
            "later",
            None,
            None,
        )
    });
    assert!(later.is_err());
}

/// An invalid copy of an older format, as a cut-short rebuild
/// leaves, read from the real catalog: `index_format` fails and
/// names the copy and its DROP.
#[pg_test]
fn doctor_fails_on_a_leftover_copy_of_an_older_format() {
    am_format_native("doctor_left", false);
    dead_copy_of("doctor_left", "ccold");
    am_format_set("doctor_left_idx_ccold", 2);

    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "index_format");
    assert_eq!(status, "fail", "{detail}");
    assert!(
        detail.contains("leftover")
            && detail.contains("doctor_left_idx_ccold"),
        "{detail}"
    );
    assert!(
        hint.unwrap_or_default().contains("DROP INDEX CONCURRENTLY"),
        "the hint names the way out"
    );
}
