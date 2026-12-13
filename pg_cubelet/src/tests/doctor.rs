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
            "worker",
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
/// module reports it, and what the build assumes.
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
            "halfvec conversion: {}",
            scalar(crate::vector::halves_cpu_path())
        ),
        format!(
            "f8unit conversion: {}",
            scalar(crate::vector::unorm8_cpu_path())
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
    let assumes = cfg!(any(
        target_feature = "avx",
        target_feature = "avx2",
        target_feature = "fma",
        target_feature = "f16c"
    ));
    assert_eq!(
        how.iter()
            .any(|p| p.starts_with("built assuming at least ")),
        assumes,
        "{detail}"
    );
    // A warn's problems follow these parts: look for them, not at
    // the end. Only a build assuming every feature detects none.
    let detects = cfg!(all(
        target_arch = "x86_64",
        not(all(
            target_feature = "avx",
            target_feature = "avx2",
            target_feature = "fma",
            target_feature = "f16c",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vpopcntdq"
        ))
    ));
    assert_eq!(
        how.iter()
            .any(|p| p.starts_with("features detected at runtime: ")),
        detects,
        "{detail}"
    );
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
