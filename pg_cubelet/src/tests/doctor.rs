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
            "maintenance",
            "cpu_paths",
            "shared_memory",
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
            scalar(crate::vector::FP16::cpu_path())
        ),
        format!(
            "E3M4 conversion: {}",
            scalar(crate::vector::E3M4::cpu_path())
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
/// of an older or a newer format, of an older page layout, and one
/// with a layout tag no build wrote, each to `REINDEX INDEX`.
#[pg_test]
fn doctor_names_unreadable_indexes() {
    let unreadable = [
        ("doctor_old", 2),
        ("doctor_new", 4),
        ("doctor_layout", 3 | 2 << 8),
    ];
    for (table, word) in unreadable {
        am_format_native(table, false);
        am_format_set(&format!("{table}_idx"), word);
    }
    am_format_native("doctor_tag", false);
    am_format_write("doctor_tag_idx", 0, 99);
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "index_format");
    assert_eq!(status, "fail", "{detail}");
    for (table, _) in unreadable {
        assert!(detail.contains(&format_sql(
            "public.%I",
            &[&format!("{table}_idx")],
        )));
    }
    assert!(detail.contains("public.doctor_tag_idx"), "{detail}");
    let hint = hint.unwrap_or_default();
    assert!(hint.contains("REINDEX INDEX"), "{hint}");
}

/// A flat index grown to twice its `small_n_threshold`, of a table
/// whose statistics say a rebuild makes lists, needs the worker
/// as a scheduled one does: a stopped launcher is a `warn` that
/// names it.
#[pg_test]
fn doctor_flags_an_outgrown_flat_index_without_a_worker() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE doctor_grown (
                id BIGINT,
                embedding VECTOR(8)
            );

            CREATE INDEX doctor_grown_idx ON doctor_grown
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 10);

            INSERT INTO doctor_grown
            SELECT
                g,
                array_fill(g::REAL, ARRAY[8])::VECTOR(8)
            FROM GENERATE_SERIES(1, 19) AS g;

            ANALYZE doctor_grown
        "#,
    )
    .expect("a flat index");
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "ok", "19 rows: {detail}");

    // Outgrown as well, but its table was never counted: the
    // worker leaves it.
    Spi::run(
        r#"
            CREATE TABLE doctor_uncounted (
                id BIGINT,
                embedding VECTOR(8)
            );

            CREATE INDEX doctor_uncounted_idx ON doctor_uncounted
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 10);

            INSERT INTO doctor_uncounted
            SELECT
                g,
                array_fill(g::REAL, ARRAY[8])::VECTOR(8)
            FROM GENERATE_SERIES(1, 20) AS g
        "#,
    )
    .expect("a flat index without a row estimate");
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "ok", "no row estimate: {detail}");

    Spi::run(
        r#"
            INSERT INTO doctor_grown
            VALUES
                (20, array_fill(20::REAL, ARRAY[8])::VECTOR(8))
        "#,
    )
    .expect("the 20th row");
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "warn", "{detail}");
    assert!(detail.contains("doctor_grown_idx"), "{detail}");
    assert!(!detail.contains("doctor_uncounted"), "{detail}");

    // The worker would leave it: its rebuild would stay flat.
    Spi::run(
        "ALTER INDEX doctor_grown_idx SET (small_n_threshold = 100)",
    )
    .expect("a threshold");
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "ok", "kept flat: {detail}");
    Spi::run(
        "ALTER INDEX doctor_grown_idx RESET (small_n_threshold)",
    )
    .expect("the default threshold");
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "ok", "1,000 rows by default: {detail}");
    Spi::run(
        "ALTER INDEX doctor_grown_idx SET (small_n_threshold = 10)",
    )
    .expect("its threshold");

    // A role that may not read the table is not told, by a setting
    // of its own, how large the index is.
    run_sql(
        r#"
            CREATE ROLE doctor_prober;

            GRANT USAGE ON SCHEMA cubelet TO doctor_prober;

            GRANT SELECT ON cubelet.index_maintenance TO
                doctor_prober;

            SET cubelet.auto_rebuild_at = '9';

            SET ROLE doctor_prober
        "#,
    );
    let (_, detail, _) = doctor_check(&doctor_rows(), "maintenance");
    run_sql("RESET ROLE");
    assert!(!detail.contains("doctor_grown_idx"), "{detail}");
    let (_, detail, _) = doctor_check(&doctor_rows(), "maintenance");
    assert!(detail.contains("doctor_grown_idx"), "{detail}");

    // Left to the owner, it needs no worker, and `maintenance`
    // names it, and one the worker warned of until it is rebuilt.
    am_format_native("doctor_owes", false);
    run_sql("SET cubelet.auto_rebuild_at = ''");
    let rows = doctor_rows();
    let (status, detail, _) = doctor_check(&rows, "worker");
    assert_eq!(status, "ok", "left to the owner: {detail}");
    let (status, detail, hint) = doctor_check(&rows, "maintenance");
    assert_eq!(status, "warn", "{detail}");
    assert!(detail.contains("doctor_grown_idx"), "{detail}");
    assert!(!detail.contains("doctor_owes_idx"), "{detail}");
    let hint = hint.unwrap_or_default();
    assert!(hint.contains("REINDEX INDEX CONCURRENTLY"), "{hint}");
    run_sql("SELECT cubelet.schedule_maintenance('doctor_owes_idx')");
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                warned_file = pg_catalog.pg_relation_filenode(
                    index_relid)
        "#,
    );
    let (_, detail, _) = doctor_check(&doctor_rows(), "maintenance");
    assert!(detail.contains("doctor_owes_idx"), "{detail}");
    run_sql("REINDEX INDEX doctor_owes_idx");
    let (_, detail, _) = doctor_check(&doctor_rows(), "maintenance");
    assert!(!detail.contains("doctor_owes_idx"), "{detail}");
    run_sql("DELETE FROM cubelet.index_maintenance");

    Spi::run("SET cubelet.auto_maintain = off").expect("off");
    let rows = doctor_rows();
    for check in ["worker", "maintenance"] {
        let (status, detail, _) = doctor_check(&rows, check);
        assert_eq!(status, "ok", "off: {detail}");
    }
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

/// Searches are uncounted by the server's setting or a role's.
#[pg_test]
fn doctor_warns_that_searches_are_not_counted() {
    am_format_native("doctor_count", false);
    Spi::run(
        r#"
            SELECT cubelet.schedule_maintenance('doctor_count_idx');

            CREATE ROLE doctor_uncounted
        "#,
    )
    .expect("schedule");
    let status = || doctor_check(&doctor_rows(), "maintenance").0;
    assert_eq!(status(), "ok");

    Spi::run("SET track_counts = off").expect("off here");
    assert_eq!(status(), "warn");
    Spi::run("SET track_counts = on").expect("on here");
    Spi::run("ALTER ROLE doctor_uncounted SET track_counts = '0'")
        .expect("off for a role");
    assert_eq!(status(), "warn");
    Spi::run("ALTER ROLE doctor_uncounted SET track_counts = 'yes'")
        .expect("on for the role");
    assert_eq!(status(), "ok");

    let here = Spi::get_one::<String>("SELECT CURRENT_CATALOG::TEXT")
        .expect("the database")
        .unwrap();
    for (sql, want) in [
        ("ALTER DATABASE %I SET track_counts = off", "warn"),
        ("ALTER DATABASE %I RESET track_counts", "ok"),
    ] {
        Spi::run(&format_sql(sql, &[&here])).expect(sql);
        assert_eq!(status(), want, "{sql}");
    }
    Spi::run("ALTER DATABASE template1 SET track_counts = off")
        .expect("off in another database");
    assert_eq!(status(), "ok", "of no concern here");
}

#[pg_test]
fn doctor_keeps_going_when_the_index_listing_raises() {
    Spi::run(
        r#"
        CREATE TEMP TABLE listing_probe (
            x INTEGER
        )
    "#,
    )
    .expect("temp table");
    let listed = crate::doctor::guarded(|| {
        Spi::run(
            r#"
            INSERT INTO listing_probe
            VALUES
                (1)
        "#,
        )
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
    let message = later.unwrap_err();
    assert!(
        message.contains("later") && message.contains("57P03"),
        "{message}"
    );
    // A listing passes through as it came.
    let row = (pg_sys::Oid::from(1u32), "public.i".to_string(), true);
    assert_eq!(
        crate::doctor::guarded(|| Ok(vec![row.clone()])),
        Ok(vec![row])
    );
    assert_eq!(
        crate::doctor::guarded(|| Err("undecoded".to_string())),
        Err("undecoded".to_string())
    );
}

/// A listing column that does not decode, a bug, is reported as the
/// listing's failure, naming the column, not raised as an ERROR.
#[pg_test]
fn doctor_reports_a_listing_column_that_does_not_decode() {
    let listed = crate::doctor::guarded(|| {
        Spi::connect(|client| {
            let rows = client
                .select(
                    r#"
                        SELECT 1::INTEGER AS name
                    "#,
                    None,
                    &[],
                )
                .expect("select");

            Ok(rows
                .map(|row| {
                    (
                        pg_sys::Oid::from(1u32),
                        crate::spi::col(&row, "name"),
                        true,
                    )
                })
                .collect())
        })
    });
    let message = listed.unwrap_err();
    assert!(
        message.contains("column name") && message.contains("XX000"),
        "{message}"
    );
}

/// An index whose block 0 Postgres itself refuses to read (a torn
/// header here; a checksum or the disk likewise) is a failed
/// `index_format` row that names it and the error, not an ERROR
/// from `cubelet.doctor()`; the indexes after it are still read,
/// and no lock on them stays.
#[pg_test]
fn doctor_reports_an_index_whose_block_0_cannot_be_read() {
    use std::os::unix::fs::FileExt;

    Spi::run("CREATE EXTENSION IF NOT EXISTS pg_buffercache")
        .expect("create pg_buffercache");
    for table in ["doc_torn", "doc_torn_b"] {
        am_format_native(table, false);
        // Written out and out of the buffer pool: the next read is
        // from the file.
        let index = format!("{table}_idx");
        Spi::run_with_args(
            "SELECT pg_buffercache_evict_relation($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("evict the index");
        let path = Spi::get_one_with_args::<String>(
            "SELECT pg_relation_filepath($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("the index's file")
        .expect("a path");
        // `pd_lower`, `pd_upper` and `pd_special` of block 0: past
        // the page, whatever its checksum. A backend runs in the
        // data directory, which the path is relative to.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.write_all_at(&[0xFF; 6], 12))
            .expect("tear the header");
    }
    let read_locks = || {
        Spi::get_one::<i64>(
            r#"
                SELECT COUNT(*)
                FROM pg_locks
                WHERE
                    pid = pg_backend_pid()
                    AND mode = 'AccessShareLock'
                    AND relation IN ('doc_torn_idx'::REGCLASS,
                        'doc_torn_b_idx'::REGCLASS)
            "#,
        )
        .expect("count the locks")
        .unwrap()
    };
    let before = read_locks();

    let (status, detail) = Spi::get_two::<String, String>(
        r#"
            SELECT
                status,
                detail
            FROM cubelet.doctor()
            WHERE
                check_name = 'index_format'
        "#,
    )
    .expect("doctor must not raise");
    assert_eq!(status.as_deref(), Some("fail"), "{detail:?}");
    let detail = detail.expect("a detail");
    for names in ["doc_torn_idx: invalid page", "doc_torn_b_idx: "] {
        assert!(detail.contains(names), "{detail}");
    }
    assert!(detail.contains("SQLSTATE XX001"), "{detail}");
    assert_eq!(read_locks(), before, "the rollback gave them back");
}

/// A running launcher that `cubelet.databases` keeps from this
/// database is a warning once an index is scheduled, with the SQL
/// that adds the database.
#[pg_test]
fn doctor_warns_where_the_list_leaves_out_this_database() {
    install_am_opclasses();
    crate::doctor::TEST_LAUNCHER_RUNS.set(true);
    crate::worker::TEST_DATABASES.set(Some("other,it's".to_string()));
    let row = || {
        let (status, detail, hint) =
            doctor_check(&doctor_rows(), "worker");
        assert!(detail.contains("cubelet.databases"), "{detail}");

        (status, hint)
    };
    assert_eq!(row(), ("ok".to_string(), None), "nothing scheduled");

    build_index_with_drift("doc_left", 1, 1000, 0);
    run_sql("SELECT cubelet.schedule_maintenance('doc_left_idx')");
    run_sql("SET cubelet.auto_maintain = on");
    let hint = format_sql(
        "ALTER SYSTEM SET cubelet.databases = %L, then SELECT \
         pg_reload_conf()",
        &[&format!("other,it's,{}", crate::pg::database_name())],
    );
    assert_eq!(row(), ("warn".to_string(), Some(hint)));

    crate::worker::TEST_DATABASES.set(None);
    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(
        (status.as_str(), detail.as_str()),
        ("ok", "launcher running")
    );
    crate::doctor::TEST_LAUNCHER_RUNS.set(false);
}

/// A hot standby can assign no transaction id, and its searches
/// are among those to diagnose: what only reads takes none, in a
/// session that has none yet. pgrx's `Spi::get_one` takes one.
#[pg_test]
fn the_reading_functions_take_no_transaction_id() {
    let db = "cubelet_reads_no_xid";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "items", 200);
    dblink_exec(
        &conninfo,
        "CREATE INDEX items_idx ON items USING cubelet (embedding \
         vector_l2_ops)",
    );
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('items_idx'); END $d$",
    );
    for sql in [
        "DO $d$ BEGIN PERFORM * FROM cubelet.doctor(); IF \
         pg_catalog.pg_current_xact_id_if_assigned() IS NOT NULL \
         THEN RAISE EXCEPTION 'cubelet.doctor() took a transaction \
         id'; END IF; END $d$",
        "DO $d$ BEGIN PERFORM * FROM cubelet.worker_version(); IF \
         pg_catalog.pg_current_xact_id_if_assigned() IS NOT NULL \
         THEN RAISE EXCEPTION 'cubelet.worker_version() took a \
         transaction id'; END IF; END $d$",
        "DO $d$ BEGIN PERFORM * FROM cubelet.maintenance_status(); \
         IF pg_catalog.pg_current_xact_id_if_assigned() IS NOT NULL \
         THEN RAISE EXCEPTION 'cubelet.maintenance_status() took a \
         transaction id'; END IF; END $d$",
    ] {
        dblink_exec(&conninfo, sql);
    }

    split_drop_db(db);
}

/// Where pgvector is not installed, the install `doctor` is there to
/// diagnose, it still returns every row, and
/// `_install_opclasses()` warns and does nothing.
#[pg_test]
fn doctor_reports_a_database_without_pgvector() {
    let db = "cubelet_no_pgvector";
    let conninfo = concurrent_db(db);
    for sql in [
        "DROP EXTENSION pg_cubelet",
        "DROP EXTENSION vector",
        "CREATE EXTENSION pg_cubelet",
        "DO $d$ BEGIN PERFORM cubelet._install_opclasses(); END $d$",
    ] {
        dblink_exec(&conninfo, sql);
    }
    let failing = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.doctor()
            WHERE
                check_name IN ('pgvector', 'operator_classes')
                AND status = 'fail'
                AND hint LIKE '%CREATE EXTENSION vector%'
        "#,
    );
    let rows = dblink_i64(
        &conninfo,
        "SELECT COUNT(*) FROM cubelet.doctor()",
    );
    split_drop_db(db);
    assert_eq!((failing, rows), (2, 10));
}

/// Of a table the caller may not read, `doctor` does not say that its
/// index outgrew its threshold: that tells of the rows.
#[pg_test]
fn doctor_does_not_tell_of_an_unreadable_tables_growth() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE doctor_hidden (
                id BIGINT,
                embedding VECTOR(8)
            );

            CREATE INDEX doctor_hidden_idx ON doctor_hidden
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 10);

            INSERT INTO doctor_hidden
            SELECT
                g,
                array_fill(g::REAL, ARRAY[8])::VECTOR(8)
            FROM GENERATE_SERIES(1, 30) AS g;

            ANALYZE doctor_hidden;

            SET cubelet.auto_maintain = on;

            CREATE ROLE doctor_stranger;

            GRANT USAGE ON SCHEMA cubelet TO doctor_stranger
        "#,
    );
    let (_, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert!(detail.contains("doctor_hidden_idx"), "{detail}");

    run_sql("SET ROLE doctor_stranger");
    let (_, detail, _) = doctor_check(&doctor_rows(), "worker");
    run_sql("RESET ROLE");
    assert!(!detail.contains("doctor_hidden_idx"), "{detail}");
}

/// A schedule whose last check failed is named, and once it parked
/// by what parked it alone.
#[pg_test]
fn doctor_names_a_failing_schedule() {
    am_format_native("doctor_failing", false);
    run_sql(
        "SELECT cubelet.schedule_maintenance('doctor_failing_idx')",
    );
    let check = || doctor_check(&doctor_rows(), "maintenance");
    let tried_again = "and tried again";
    let (status, detail, _) = check();
    assert_eq!(status, "ok", "{detail}");

    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                last_error = 'a test''s'
        "#,
    );
    let (status, detail, _) = check();
    assert_eq!(status, "warn", "{detail}");
    assert!(detail.contains("public.doctor_failing_idx"), "{detail}");
    assert!(detail.contains(tried_again), "{detail}");

    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
        "#,
    );
    let (status, detail, _) = check();
    assert_eq!(status, "fail", "{detail}");
    assert!(!detail.contains(tried_again), "{detail}");
}
