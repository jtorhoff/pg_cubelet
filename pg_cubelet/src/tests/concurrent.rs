// ===================================================================
// CREATE INDEX CONCURRENTLY / REINDEX CONCURRENTLY.
// ===================================================================

/// A fresh database `db` for the concurrent builds, and a conninfo
/// to it.
/// A concurrent build waits out every older snapshot in its own
/// database, and this test's transaction holds one until it ends:
/// run in this database, through `dblink`, the build would wait on
/// the test that waits on it.
fn concurrent_db(db: &str) -> String {
    let here = dblink_conninfo();
    dblink_exec(
        &here,
        &format!("DROP DATABASE IF EXISTS {db} WITH (FORCE)"),
    );
    dblink_exec(&here, &format!("CREATE DATABASE {db}"));
    let there = here.replace(
        &format!(
            "dbname={}",
            Spi::get_one::<String>("SELECT current_database()::TEXT")
                .expect("current_database")
                .unwrap()
        ),
        &format!("dbname={db}"),
    );
    // A `pg_test` build's script also creates the test functions,
    // in the schema the test framework makes.
    assert_ne!(there, here, "a conninfo to {db}");
    dblink_exec(&there, "CREATE SCHEMA tests");
    dblink_exec(&there, "CREATE EXTENSION vector");
    dblink_exec(&there, "CREATE EXTENSION pg_cubelet");

    there
}

/// `sql`'s one `BIGINT` through `conninfo`.
fn dblink_i64(
    conninfo: &str,
    sql: &str,
) -> i64 {
    Spi::get_one::<i64>(&format!(
        "SELECT v FROM dblink('{conninfo}', $q${sql}$q$) AS t(v \
         BIGINT)"
    ))
    .unwrap_or_else(|e| panic!("dblink query {sql:?}: {e}"))
    .unwrap_or_else(|| panic!("dblink query {sql:?}: NULL"))
}

/// A `rows`-row table of 16-d vectors, ids `1..=rows`.
fn concurrent_table(
    conninfo: &str,
    table: &str,
    rows: i64,
) {
    dblink_exec(
        conninfo,
        &format!(
            "CREATE TABLE {table} AS SELECT g::BIGINT AS id, (SELECT \
             array_agg(sin(g * 0.37 + i * 1.3)::REAL) FROM \
             generate_series(1, 16) i)::VECTOR(16) AS embedding \
             FROM generate_series(1, {rows}) g"
        ),
    );
}

/// Waits until the concurrent build `cic` runs has ended or its
/// `pg_stat_progress_create_index` phase satisfies `phase`, a SQL
/// condition.
fn wait_for_build(
    conninfo: &str,
    phase: &str,
) {
    for _ in 0..6_000 {
        let busy =
            Spi::get_one::<i32>("SELECT dblink_is_busy('cic')")
                .expect("dblink_is_busy")
                .unwrap();
        if busy == 0
            || dblink_i64(
                conninfo,
                &format!(
                    "SELECT count(*) FROM \
                     pg_stat_progress_create_index WHERE command \
                     LIKE '%CONCURRENTLY' AND ({phase})"
                ),
            ) > 0
        {
            return;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("the concurrent build never reached {phase}");
}

/// `table`'s `batch`th 50 new rows, after its first `rows`.
fn insert_batch_sql(
    table: &str,
    rows: i64,
    batch: i64,
) -> String {
    let from = rows + 1 + batch * 50;

    format!(
        "INSERT INTO {table} SELECT g, (SELECT array_agg(cos(g * \
         0.11 + i)::REAL) FROM generate_series(1, 16) i)::VECTOR(16) \
         FROM generate_series({from}, {}) g",
        from + 49
    )
}

/// Inserts, updates and deletes rows of `table` from other
/// backends while `build` runs in its own, then waits for it. The
/// first batch is inserted in a transaction opened during the build
/// phase and held until the build waits for it: the index is not
/// ready while those rows are written, so only `validate_index`
/// can list them.
fn build_under_writes(
    conninfo: &str,
    table: &str,
    rows: i64,
    build: &str,
) {
    Spi::run(&format!(
        "SELECT dblink_connect('cic', '{conninfo}'), \
         dblink_connect('hold', '{conninfo}')"
    ))
    .expect("connect the builder and the holder");
    Spi::run(&format!(
        "SELECT dblink_send_query('cic', $q${build}$q$)"
    ))
    .expect("start the build");
    wait_for_build(
        conninfo,
        "phase NOT IN ('initializing', 'waiting for writers before \
         build')",
    );
    for sql in ["BEGIN".to_string(), insert_batch_sql(table, rows, 0)]
    {
        Spi::run(&format!("SELECT dblink_exec('hold', $q${sql}$q$)"))
            .expect("the held insert");
    }
    for batch in 0..4 {
        if batch > 0 {
            dblink_exec(
                conninfo,
                &insert_batch_sql(table, rows, batch),
            );
        }
        dblink_exec(
            conninfo,
            &format!(
                "UPDATE {table} SET embedding = embedding + \
                 array_fill(0.01, ARRAY[16])::VECTOR(16) WHERE id % \
                 97 = {batch}"
            ),
        );
        dblink_exec(
            conninfo,
            &format!("DELETE FROM {table} WHERE id % 89 = {batch}"),
        );
    }
    wait_for_build(
        conninfo,
        "phase LIKE 'waiting for%' AND phase <> 'waiting for writers \
         before build'",
    );
    Spi::run("SELECT dblink_exec('hold', 'COMMIT')")
        .expect("commit the held insert");
    let result = Spi::get_one::<String>(
        "SELECT r FROM dblink_get_result('cic') AS t(r TEXT)",
    );
    Spi::run(
        "SELECT dblink_disconnect('cic'), dblink_disconnect('hold')",
    )
    .expect("disconnect");
    result.unwrap_or_else(|e| panic!("{build}: {e}"));
}

/// After VACUUM, `index` lists each live row of `table` exactly
/// once, and no other TID.
fn assert_lists_every_row(
    conninfo: &str,
    table: &str,
    index: &str,
) {
    dblink_exec(conninfo, &format!("VACUUM {table}"));
    assert_eq!(
        dblink_i64(
            conninfo,
            &format!(
                "SELECT count(*) FROM pg_index WHERE indexrelid = \
                 '{index}'::REGCLASS AND indisvalid"
            )
        ),
        1,
        "{index} is valid"
    );
    let listed = format!(
        "SELECT unnest(tids) AS t FROM \
         cubelet._debug_list_pages('{index}')"
    );
    assert_eq!(
        dblink_i64(
            conninfo,
            &format!(
                "SELECT count(*) - count(DISTINCT t) FROM ({listed}) \
                 l"
            )
        ),
        0,
        "{index}: no TID listed twice"
    );
    assert_eq!(
        dblink_i64(
            conninfo,
            &format!(
                "SELECT count(*) FROM ({listed}) l FULL JOIN (SELECT \
                 ctid::TEXT AS t FROM {table}) h USING (t) WHERE l.t \
                 IS NULL OR h.t IS NULL"
            )
        ),
        0,
        "{index}: the listed TIDs are the live rows'"
    );
}

/// `index`'s drift counter stays within the rows written during its
/// build, the first `rows` built: 200 inserts, and each of 4
/// updates rewrites at most one row in 97. Re-inserting the table
/// would count every row.
fn assert_drift_within_writes(
    conninfo: &str,
    index: &str,
    rows: i64,
) {
    let drift = dblink_i64(
        conninfo,
        &format!(
            "SELECT inserted_since_build FROM \
             cubelet.index_drift('{index}')"
        ),
    );
    let written = 200 + 4 * ((rows + 200 + 96) / 97);
    assert!(
        drift <= written,
        "{index}: {drift} inserts since the build, at most the \
         {written} rows written during it"
    );
}

/// Each live row's own vector finds it through the index: the rows
/// written during the build included.
fn assert_finds_rows(
    conninfo: &str,
    table: &str,
    ids: &[i64],
) {
    for id in ids {
        let found = dblink_i64(
            conninfo,
            &format!(
                "SET enable_seqscan = off; SELECT id FROM {table} \
                 ORDER BY embedding <-> (SELECT embedding FROM \
                 {table} WHERE id = {id}) LIMIT 1"
            ),
        );
        assert_eq!(found, *id, "{table}: row {id} finds itself");
    }
}

/// A concurrent build under inserts, updates and deletes lists
/// every live row once, flat (below `small_n_threshold`) or
/// clustered, and so does a concurrent rebuild. `validate_index`
/// re-inserts only the rows written during the build: the drift
/// counter stays far below the index's size. A `maintenance_work_mem`
/// that holds less than the table streams it, in several scans.
#[pg_test]
fn concurrent_builds_list_every_live_row() {
    let conninfo = concurrent_db("cubelet_concurrent");
    let clustered = "small_n_threshold = 100, seed = 3";
    for (table, rows, with, mwm_kb) in [
        (
            "cic_flat",
            2_000,
            "small_n_threshold = 10000, seed = 3",
            65_536,
        ),
        ("cic_ivf", 20_000, clustered, 65_536),
        ("cic_stream", 20_000, clustered, 1_024),
    ] {
        concurrent_table(&conninfo, table, rows);
        // For the builder's connection, opened after this.
        dblink_exec(
            &conninfo,
            &format!(
                "ALTER DATABASE cubelet_concurrent SET \
                 maintenance_work_mem = {mwm_kb}"
            ),
        );
        assert_eq!(
            dblink_i64(
                &conninfo,
                r#"
                    SELECT setting::BIGINT
                    FROM pg_settings
                    WHERE
                        name = 'maintenance_work_mem'
                "#,
            ),
            mwm_kb
        );
        let bytes = dblink_i64(
            &conninfo,
            &format!("SELECT pg_table_size('{table}')"),
        );
        assert_eq!(
            bytes > mwm_kb * 1024 / 2,
            table == "cic_stream",
            "{table}: {bytes} bytes"
        );
        let index = format!("{table}_idx");
        build_under_writes(
            &conninfo,
            table,
            rows,
            &format!(
                "CREATE INDEX CONCURRENTLY {index} ON {table} USING \
                 cubelet (embedding vector_l2_ops) WITH ({with})"
            ),
        );
        assert_lists_every_row(&conninfo, table, &index);
        assert_finds_rows(
            &conninfo,
            table,
            &[5, rows, rows + 1, rows + 200],
        );
        assert_drift_within_writes(&conninfo, &index, rows);

        build_under_writes(
            &conninfo,
            table,
            rows + 200,
            &format!("REINDEX INDEX CONCURRENTLY {index}"),
        );
        assert_lists_every_row(&conninfo, table, &index);
        assert_finds_rows(
            &conninfo,
            table,
            &[rows + 201, rows + 400],
        );
        assert_drift_within_writes(&conninfo, &index, rows + 200);
    }
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent WITH (FORCE)",
    );
}

/// `REINDEX CONCURRENTLY` is a rebuild: `calibration_queries` naming
/// a table dropped since is a WARNING and the build calibrates on
/// table rows, as at a plain REINDEX, not an ERROR. `CREATE INDEX
/// CONCURRENTLY` is not: it fails, as a plain CREATE INDEX does.
#[pg_test]
fn a_concurrent_reindex_outlives_its_calibration_table() {
    let conninfo = concurrent_db("cubelet_concurrent_calib");
    concurrent_table(&conninfo, "cic_calib", 1_000);
    dblink_exec(
        &conninfo,
        "CREATE TABLE cic_queries AS SELECT embedding FROM cic_calib \
         WHERE id <= 300",
    );
    dblink_exec(
        &conninfo,
        "CREATE INDEX cic_calib_idx ON cic_calib USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         calibration_queries = 'public.cic_queries')",
    );
    dblink_exec(&conninfo, "DROP TABLE cic_queries");
    dblink_exec(
        &conninfo,
        "REINDEX INDEX CONCURRENTLY cic_calib_idx",
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_index WHERE indexrelid = \
             'cic_calib_idx'::REGCLASS AND indisvalid"
        ),
        1
    );
    let status = Spi::get_one::<String>(&format!(
        "SELECT dblink_exec('{conninfo}', $q$CREATE INDEX \
         CONCURRENTLY cic_calib_new ON cic_calib USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         calibration_queries = 'public.cic_queries')$q$, FALSE)"
    ))
    .expect("the CIC")
    .unwrap();
    assert_eq!(status, "ERROR", "a CIC is no rebuild");
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent_calib WITH (FORCE)",
    );
}

/// A build's hint names the index the user knows, not the copy a
/// `REINDEX CONCURRENTLY` builds.
#[pg_test]
fn a_copys_calibration_hint_names_the_index() {
    let db = "cubelet_concurrent_calib";
    let conninfo = concurrent_db(db);
    // 1,000 rows of 300 dimensions overflow the k-means sample's
    // room in 1 MB: every build says so, with the REINDEX.
    dblink_exec(
        &conninfo,
        "CREATE TABLE cic_calib AS SELECT g::BIGINT AS id, (SELECT \
         array_agg(sin(g * 0.37 + i * 1.3)::REAL) FROM \
         generate_series(1, 300) i)::VECTOR(300) AS embedding FROM \
         generate_series(1, 1000) g",
    );
    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET maintenance_work_mem = '1MB'"
        ),
    );
    // dblink logs the other end's NOTICEs, hints included.
    let hint_of = |sql: &str| {
        let (_, reports) =
            capture_reports(|| dblink_exec(&conninfo, sql));
        reports
            .iter()
            .map(|r| r.message.clone())
            .find(|m| m.contains("k-means trained on"))
            .unwrap_or_else(|| panic!("{sql}: {reports:?}"))
    };
    let rebuild = "REINDEX INDEX CONCURRENTLY public.cic_calib_idx";
    let create = hint_of(
        "CREATE INDEX CONCURRENTLY cic_calib_idx ON cic_calib USING \
         cubelet (embedding vector_cosine_ops) WITH \
         (small_n_threshold = 100)",
    );
    assert!(create.contains(rebuild), "{create}");
    let copy = hint_of("REINDEX INDEX CONCURRENTLY cic_calib_idx");
    assert!(copy.contains(rebuild), "{copy}");
    assert!(!copy.contains("_ccnew"), "{copy}");
    dblink_exec(
        &dblink_conninfo(),
        &format!("DROP DATABASE {db} WITH (FORCE)"),
    );
}

/// The hint for an index left uncalibrated by dead rows waits for
/// the COMMIT only when the build runs in a transaction block.
#[pg_test]
fn the_vacuum_hint_names_the_commit_only_in_a_block() {
    let db = "cubelet_concurrent_vacuum_hint";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "cic_dead", 2_000);
    // Its snapshot still sees the rows deleted below, so the builds
    // index them. It reads no table: its lock would block the DROP.
    Spi::run(&format!("SELECT dblink_connect('old', '{conninfo}')"))
        .expect("connect");
    dblink_exec("old", "BEGIN ISOLATION LEVEL REPEATABLE READ");
    dblink_i64("old", "SELECT 1");
    dblink_exec(&conninfo, "DELETE FROM cic_dead WHERE id > 400");
    let create = "CREATE INDEX cic_dead_idx ON cic_dead USING \
                  cubelet (embedding vector_l2_ops) WITH \
                  (small_n_threshold = 100)";
    for (sql, in_block) in [
        (create.to_string(), false),
        (format!("BEGIN; {create}; COMMIT"), true),
    ] {
        // dblink logs the other end's NOTICEs, hints included.
        let (_, reports) =
            capture_reports(|| dblink_exec(&conninfo, &sql));
        let said = reports
            .iter()
            .map(|r| &r.message)
            .find(|m| m.contains("not calibrated"))
            .unwrap_or_else(|| panic!("{sql}: {reports:?}"));
        assert!(
            said.contains("once older transactions end"),
            "{said}"
        );
        assert_eq!(said.contains("after COMMIT"), in_block, "{said}");
        dblink_exec(&conninfo, "DROP INDEX cic_dead_idx");
    }
    Spi::run("SELECT dblink_disconnect('old')").expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format!("DROP DATABASE {db} WITH (FORCE)"),
    );
}

/// A concurrent build that fails on a corrupt page leaves its index
/// invalid, which its hint rebuilds, and a `REINDEX CONCURRENTLY` its
/// copy, which the hint drops first. A plain REINDEX of an invalid
/// index stays plain, and a copy whose index is gone is rebuilt
/// itself. So for a name that needs quotes, and one Postgres cuts to
/// fit the copy's suffix.
#[pg_test]
fn a_failed_concurrent_builds_hint_rebuilds_the_index() {
    let db = "cubelet_concurrent_torn";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "cic_torn", 1_000);
    // One session: the page is torn in its backend.
    Spi::run(&format!("SELECT dblink_connect('torn', '{conninfo}')"))
        .expect("connect");
    let tear = |block: i32| {
        dblink_exec(
            "torn",
            &format!(
                "DO $$ BEGIN PERFORM tests.tear_list_page({block}, \
                 0); END $$"
            ),
        );
    };
    let refused = |sql: &str| {
        let error = sql_error(&format!(
            "SELECT dblink_exec('torn', $q${sql}$q$)"
        ));
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        error.hint.expect("a hint")
    };
    // How many of the table's indexes are valid, and are not.
    let indexes = || {
        let count = |valid: &str| {
            dblink_i64(
                &conninfo,
                &format!(
                    "SELECT count(*) FROM pg_index WHERE indrelid = \
                     'cic_torn'::regclass AND {valid}"
                ),
            )
        };
        (count("indisvalid"), count("NOT indisvalid"))
    };
    let long = "x".repeat(63);
    let cut = format!("{}_ccnew", &long[..57]);
    for (index, copy) in [
        ("cic_torn_idx", "cic_torn_idx_ccnew"),
        ("\"Cic Torn\"", "\"Cic Torn_ccnew\""),
        (&long, &cut),
    ] {
        let rebuild =
            format!("REINDEX INDEX CONCURRENTLY public.{index}");
        // The first list's head.
        tear(2);
        let hint = refused(&format!(
            "CREATE INDEX CONCURRENTLY {index} ON cic_torn USING \
             cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100)"
        ));
        assert_eq!(hint, rebuild);
        assert_eq!(indexes(), (0, 1), "the index, invalid");
        // A plain REINDEX of it is rebuilt the same way.
        tear(2);
        let plain = refused(&format!("REINDEX INDEX {index}"));
        assert_eq!(plain, format!("REINDEX INDEX public.{index}"));
        assert_eq!(indexes(), (0, 1), "the index, still invalid");
        // No list page: the hint's own statement works.
        tear(0);
        dblink_exec("torn", &hint);
        assert_eq!(indexes(), (1, 0), "the index, rebuilt");
        tear(2);
        let hint =
            refused(&format!("REINDEX INDEX CONCURRENTLY {index}"));
        let drop = format!(
            "DROP INDEX CONCURRENTLY IF EXISTS public.{copy}"
        );
        assert_eq!(hint, format!("{drop}; {rebuild}"));
        assert_eq!(indexes(), (1, 1), "the index and its copy");
        tear(0);
        let (drop, rebuild) = hint.split_once("; ").expect("two");
        dblink_exec("torn", drop);
        assert_eq!(indexes(), (1, 0), "the copy, dropped");
        dblink_exec("torn", rebuild);
        assert_eq!(indexes(), (1, 0), "the index, rebuilt");
        dblink_exec("torn", &format!("DROP INDEX {index}"));
        // A copy whose index is gone is rebuilt itself.
        tear(2);
        let hint = refused(&format!(
            "CREATE INDEX CONCURRENTLY {copy} ON cic_torn USING \
             cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100)"
        ));
        assert_eq!(
            hint,
            format!("REINDEX INDEX CONCURRENTLY public.{copy}")
        );
        dblink_exec("torn", &format!("DROP INDEX {copy}"));
    }
    Spi::run("SELECT dblink_disconnect('torn')").expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format!("DROP DATABASE {db} WITH (FORCE)"),
    );
}

/// `REPACK (CONCURRENTLY)` builds `<index>_repacknew` on its
/// transient table `pg_temp_<oid>`, and drops both: the hints name
/// the index and the table it copies. Made by hand here: REPACK waits
/// out every open transaction, this test's too. Like REPACK, it
/// copies the indexes in order, the primary key's first.
#[pg_test]
fn a_repack_copys_hints_name_the_index() {
    install_am_opclasses();
    run_sql(
        "CREATE SCHEMA \"Re Pack\"; SET search_path = \"Re Pack\", \
         public",
    );
    unit_table("repacked", 16, 1_000);
    // The first one's name begins the second's, as default names do.
    run_sql(
        "INSERT INTO repacked SELECT 5000, array_fill(1e-9::REAL, \
         ARRAY[16])::VECTOR(16); CREATE INDEX repacked_idx ON \
         repacked USING cubelet (embedding vector_cosine_ops); \
         CREATE INDEX repacked_idx1 ON repacked USING cubelet \
         (embedding vector_cosine_ops)",
    );
    let oid = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'repacked'::REGCLASS::OID",
    )
    .expect("the table's oid")
    .unwrap()
    .to_u32();
    let transient = format!("pg_temp_{oid}");
    let copy_table = |table: &str| {
        run_sql(&format!(
            "CREATE TABLE {table} AS TABLE repacked; ALTER TABLE \
             {table} ADD PRIMARY KEY (id)"
        ))
    };
    // 400 of its 1,001 rows live: not calibrated, and its hint ends
    // with the REINDEX.
    let few_live = |table: &str| {
        run_sql(&format!(
            r#"
                DELETE FROM {table}
                WHERE
                    id > 400
            "#
        ))
    };
    let reindex = |index: &str| {
        format!("REINDEX INDEX CONCURRENTLY \"Re Pack\".{index}")
    };
    let copy_index = |index: &str, table: &str| {
        format!(
            "CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_cosine_ops) WITH (small_n_threshold = \
             100)"
        )
    };
    // The hint of the report containing `part`.
    let hint_of = |sql: &str, part: &str| {
        let (_, reports) = capture_reports(|| run_sql(sql));
        reports
            .iter()
            .find(|r| r.message.contains(part))
            .unwrap_or_else(|| panic!("{sql}: {reports:?}"))
            .hint
            .clone()
    };

    copy_table(&transient);
    for index in ["repacked_idx", "repacked_idx1"] {
        let copy = format!("{index}_repacknew");
        // A corrupt page: the index copied is intact, the REPACK
        // is to run again.
        tear_list_page(2, 0);
        let error = sql_error(&copy_index(&copy, &transient));
        crate::engine::build::TEST_PAGE_ENTRIES.set(None);
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        assert_eq!(
            error.hint.as_deref(),
            Some("run the failed statement again")
        );
    }
    run_sql(&format!("DROP TABLE {transient}"));

    // Dead rows: their VACUUM and REINDEX too. The second copy is
    // told by its place after the first's.
    copy_table(&transient);
    few_live(&transient);
    for index in ["repacked_idx", "repacked_idx1"] {
        let hint = hint_of(
            &copy_index(&format!("{index}_repacknew"), &transient),
            "not calibrated",
        );
        assert!(
            hint.ends_with(&format!(
                "VACUUM \"Re Pack\".repacked; {}",
                reindex(index)
            )),
            "{hint}"
        );
    }
    run_sql(&format!("DROP TABLE {transient}"));

    // An index not named after the one at its place, or past the
    // original's last, is no copy of one: it keeps its own name.
    copy_table(&transient);
    few_live(&transient);
    for own in ["other_repacknew", "repacked_idx2", "past_repacknew"]
    {
        let hint =
            hint_of(&copy_index(own, &transient), "not calibrated");
        assert!(hint.ends_with(&reindex(own)), "{own}: {hint}");
    }
    run_sql(&format!("DROP TABLE {transient}"));

    // A table only named like REPACK's is the user's own: `<oid>` is
    // no relation, or one this backend has no such lock on (pg_am).
    for table in ["pg_temp_1", "pg_temp_2601"] {
        copy_table(table);
        few_live(table);
        let hint = hint_of(
            &copy_index("repacked_idx_repacknew", table),
            "not calibrated",
        );
        assert!(
            hint.ends_with(
                "REINDEX INDEX \"Re Pack\".repacked_idx_repacknew"
            ),
            "{table}: {hint}"
        );
        run_sql(&format!("DROP TABLE {table}"));
    }
    // Or one dropped in this transaction, which still locks it.
    copy_table(&transient);
    few_live(&transient);
    run_sql("DROP TABLE repacked");
    let hint = hint_of(
        &copy_index("gone_repacknew", &transient),
        "not calibrated",
    );
    assert!(
        hint.ends_with("REINDEX INDEX \"Re Pack\".gone_repacknew"),
        "{hint}"
    );
    run_sql("RESET search_path");
}

/// `REINDEX CONCURRENTLY` swaps in a copy under a new oid: the
/// schedule moves to it, for each index of a `REINDEX TABLE`. Two
/// indexes of one definition are ambiguous, and keep theirs.
#[pg_test]
fn a_concurrent_reindex_carries_the_schedule() {
    let conninfo = concurrent_db("cubelet_concurrent_sched");
    concurrent_table(&conninfo, "cic_sched", 1_000);
    for (index, opclass) in [
        ("cic_sched_l2", "vector_l2_ops"),
        ("cic_sched_cos", "vector_cosine_ops"),
    ] {
        dblink_exec(
            &conninfo,
            &format!(
                "CREATE INDEX {index} ON cic_sched USING cubelet \
                 (embedding {opclass}) WITH (small_n_threshold = \
                 100); DO $d$ BEGIN PERFORM \
                 cubelet.schedule_maintenance('{index}', 0.3); END \
                 $d$"
            ),
        );
    }
    let scheduled = |index: &str| {
        dblink_i64(
            &conninfo,
            &format!(
                "SELECT count(*) FROM cubelet.index_maintenance \
                 WHERE index_relid = '{index}'::REGCLASS AND \
                 drift_threshold = 0.3"
            ),
        )
    };
    let rows = || {
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance",
        )
    };

    dblink_exec(&conninfo, "REINDEX INDEX CONCURRENTLY cic_sched_l2");
    assert_eq!(scheduled("cic_sched_l2"), 1, "REINDEX INDEX");
    dblink_exec(&conninfo, "REINDEX TABLE CONCURRENTLY cic_sched");
    assert_eq!(
        (scheduled("cic_sched_l2"), scheduled("cic_sched_cos")),
        (1, 1),
        "REINDEX TABLE"
    );
    assert_eq!(rows(), 2, "no schedule left on a dropped oid");

    dblink_exec(
        &conninfo,
        "CREATE INDEX cic_sched_twin ON cic_sched USING cubelet \
         (embedding vector_cosine_ops) WITH (small_n_threshold = \
         100)",
    );
    // dblink re-raises a remote NOTICE as a LOG.
    let ((), notices) = capture_level(pg_sys::LOG, || {
        dblink_exec(
            &conninfo,
            "REINDEX INDEX CONCURRENTLY cic_sched_cos",
        )
    });
    assert_eq!(scheduled("cic_sched_cos"), 0, "ambiguous: not moved");
    let followed = |notices: &[String]| {
        notices.iter().any(|n| {
            n.contains("did not follow REINDEX CONCURRENTLY to")
                && n.contains("cic_sched_cos")
        })
    };
    assert!(
        followed(&notices),
        "the REINDEX says the schedule did not follow: {notices:?}"
    );
    // Unscheduled, the twin's REINDEX has nothing to say.
    let ((), notices) = capture_level(pg_sys::LOG, || {
        dblink_exec(
            &conninfo,
            "REINDEX INDEX CONCURRENTLY cic_sched_twin",
        )
    });
    assert!(
        !notices.iter().any(|n| n.contains("did not follow")),
        "{notices:?}"
    );
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent_sched WITH (FORCE)",
    );
}

/// `index`'s listed TIDs, as `ctid::text`, sorted.
fn listed_tids(index: &str) -> Vec<String> {
    Spi::get_one::<Vec<String>>(&format!(
        "SELECT coalesce(array_agg(t ORDER BY t), '{{}}') FROM \
         (SELECT unnest(tids) AS t FROM \
         cubelet._debug_list_pages('{index}')) l"
    ))
    .expect("list pages")
    .unwrap()
}

/// A flat index built on an empty table has a head for its one
/// chain: inserts append to it, of each metric (a zero centroid,
/// a cosine row encoded as its unit vector), and a sweep drops the
/// dead ones.
#[pg_test]
fn a_flat_index_lists_and_sweeps_its_rows() {
    install_am_opclasses();

    for opclass in
        ["vector_l2_ops", "vector_cosine_ops", "vector_ip_ops"]
    {
        let table =
            format!("flat_{}", &opclass[7..opclass.len() - 4]);
        let index = format!("{table}_idx");
        Spi::run(&format!(
            "CREATE TABLE {table} (id BIGINT, embedding VECTOR(8)); \
             CREATE INDEX {index} ON {table} USING cubelet \
             (embedding {opclass})"
        ))
        .expect("an empty flat index");
        let meta = index_meta(&index);
        assert!(meta.is_flat && meta.n_lists == 1, "{opclass}");
        Spi::run(&format!(
            "INSERT INTO {table} SELECT g, (SELECT array_agg(sin(g + \
             i)::REAL) FROM generate_series(1, 8) i)::VECTOR(8) FROM \
             generate_series(1, 5) g"
        ))
        .expect("insert");
        let heap_tids = |filter: &str| {
            Spi::get_one::<Vec<String>>(&format!(
                "SELECT array_agg(ctid::TEXT ORDER BY ctid::TEXT) \
                 FROM {table} {filter}"
            ))
            .expect("heap tids")
            .unwrap()
        };
        assert_eq!(listed_tids(&index), heap_tids(""), "{opclass}");

        let dead: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = ctid_map(&table)
            .into_iter()
            .filter(|(id, _)| id == "2" || id == "4")
            .map(|(_, ctid)| {
                let (block, offset) =
                    ctid.split_once(':').expect("block:offset");
                (block.parse().unwrap(), offset.parse().unwrap())
            })
            .collect();
        let sweep = {
            let open = open_index_oid(am_format_oid(&index));
            let rel = open.index();
            crate::engine::vacuum::bulk_delete(
                rel,
                &crate::engine::metapage::read(rel),
                crate::engine::vacuum::dead_set_predicate(dead),
            )
        };
        assert_eq!((sweep.live, sweep.dead), (3, 2), "{opclass}");
        assert_eq!(
            listed_tids(&index),
            heap_tids("WHERE id NOT IN (2, 4)"),
            "{opclass}"
        );
    }
}

/// Past twice `small_n_threshold` an insert into a flat index warns
/// to REINDEX, once a multiple, on the list's path too.
#[pg_test]
fn a_growing_flat_index_warns_to_reindex() {
    install_am_opclasses();
    Spi::run(
        "CREATE TABLE flat_grow (id BIGINT, embedding VECTOR(8)); \
         CREATE INDEX flat_grow_idx ON flat_grow USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10)",
    )
    .expect("an empty flat index");
    let (_, warnings) = capture_level(pg_sys::WARNING, || {
        Spi::run(
            "INSERT INTO flat_grow SELECT g, array_fill(g::REAL, \
             ARRAY[8])::VECTOR(8) FROM generate_series(1, 25) g",
        )
        .expect("insert");
    });
    let flat = warnings
        .iter()
        .filter(|m| m.contains("bootstrapped as a flat"))
        .count();
    assert_eq!(flat, 1, "{warnings:?}");
}

/// The reset image of an unlogged index has no list: an insert is
/// the counter bump alone and a sweep has nothing to drop. A
/// clustered metapage without lists is refused as corrupt.
#[pg_test]
fn a_listless_flat_index_counts_its_inserts() {
    install_am_opclasses();
    Spi::run(
        "CREATE TABLE flat_reset (id BIGINT, embedding VECTOR(8)); \
         INSERT INTO flat_reset SELECT g, array_fill(g::REAL, \
         ARRAY[8])::VECTOR(8) FROM generate_series(1, 3) g; CREATE \
         INDEX flat_reset_idx ON flat_reset USING cubelet (embedding \
         vector_l2_ops)",
    )
    .expect("a flat index");
    {
        let open = open_index_oid(am_format_oid("flat_reset_idx"));
        crate::engine::metapage::test_corrupt_n_lists(
            open.index(),
            0,
        );
    }
    Spi::run(
        "INSERT INTO flat_reset VALUES (4, array_fill(4::REAL, \
         ARRAY[8])::VECTOR(8))",
    )
    .expect("insert into the listless image");
    assert_eq!(
        Spi::get_one::<i64>(
            "SELECT inserted_since_build FROM \
             cubelet.index_drift('flat_reset_idx')"
        )
        .expect("drift"),
        Some(1)
    );
    assert!(listed_tids("flat_reset_idx").is_empty());
    let sweep = {
        let open = open_index_oid(am_format_oid("flat_reset_idx"));
        let rel = open.index();
        crate::engine::vacuum::bulk_delete(
            rel,
            &crate::engine::metapage::read(rel),
            |_| true,
        )
    };
    assert_eq!(sweep.dead, 0);

    Spi::run(
        "CREATE TABLE ivf_nolists (id BIGINT, embedding VECTOR(8)); \
         INSERT INTO ivf_nolists SELECT g, (SELECT \
         array_agg(sin(g + i)::REAL) FROM generate_series(1, 8) \
         i)::VECTOR(8) FROM generate_series(1, 300) g; CREATE INDEX \
         ivf_nolists_idx ON ivf_nolists USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    )
    .expect("a clustered index");
    let n_lists = {
        let open = open_index_oid(am_format_oid("ivf_nolists_idx"));
        let n = crate::engine::metapage::read(open.index()).n_lists;
        crate::engine::metapage::test_corrupt_n_lists(
            open.index(),
            0,
        );
        n
    };
    let error = sql_error(
        "INSERT INTO ivf_nolists VALUES (301, array_fill(1::REAL, \
         ARRAY[8])::VECTOR(8))",
    );
    assert!(
        error.message.contains("n_lists 0 for a clustered index"),
        "{error:?}"
    );

    // Lists but no head: a corrupt directory, not an internal error.
    {
        let open = open_index_oid(am_format_oid("ivf_nolists_idx"));
        let index = open.index();
        crate::engine::metapage::test_corrupt_n_lists(index, n_lists);
        let meta = crate::engine::metapage::read(index);
        for entry in 0..meta.n_lists as usize {
            crate::engine::build::test_overwrite_directory_entry(
                index,
                &meta,
                entry,
                &[0.0; 8],
                crate::engine::metapage::INVALID_BLOCK,
            );
        }
    }
    let error = sql_error(
        "INSERT INTO ivf_nolists VALUES (302, array_fill(1::REAL, \
         ARRAY[8])::VECTOR(8))",
    );
    assert!(
        error.message.contains("no list has a head page"),
        "{error:?}"
    );
    assert_ne!(error.sqlstate, "XX000", "{error:?}");

    // A flat index has one list.
    Spi::run(
        "CREATE TABLE flat_lists (id BIGINT, embedding VECTOR(8)); \
         INSERT INTO flat_lists SELECT g, (SELECT \
         array_agg(cos(g + i)::REAL) FROM generate_series(1, 8) \
         i)::VECTOR(8) FROM generate_series(1, 50) g; CREATE INDEX \
         flat_lists_idx ON flat_lists USING cubelet (embedding \
         vector_l2_ops)",
    )
    .expect("a flat index");
    {
        let open = open_index_oid(am_format_oid("flat_lists_idx"));
        crate::engine::metapage::test_corrupt_n_lists(
            open.index(),
            2,
        );
    }
    let error = sql_error(
        "INSERT INTO flat_lists VALUES (51, array_fill(1::REAL, \
         ARRAY[8])::VECTOR(8))",
    );
    assert!(
        error.message.contains("n_lists 2 for a flat index"),
        "{error:?}"
    );
}

/// A scratch database with `ric_idx`, a cubelet index on a
/// 1,000-row table `ric` that 200 more rows drifted past its
/// schedule's 0.05, and the worker's maintenance on; returns the
/// conninfo and the index oid. The table's owner, `<db>_owner`, is
/// no superuser: the worker rebuilds as that role.
fn drifted_schedule(db: &str) -> (String, i64) {
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "ric", 1_000);
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_idx ON ric USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..4 {
        dblink_exec(
            &conninfo,
            &insert_batch_sql("ric", 1_000, batch),
        );
    }
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_idx', 0.05); END $d$",
    );
    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.auto_maintain = on"
        ),
    );
    let here = dblink_conninfo();
    dblink_exec(&here, &format!("DROP ROLE IF EXISTS {db}_owner"));
    dblink_exec(&here, &format!("CREATE ROLE {db}_owner"));
    dblink_exec(
        &conninfo,
        &format!("ALTER TABLE ric OWNER TO {db}_owner"),
    );
    let oid =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");

    (conninfo, oid)
}

/// Drops the scratch database `db` and its owner role.
fn drop_scratch(db: &str) {
    let here = dblink_conninfo();
    dblink_exec(&here, &format!("DROP DATABASE {db} WITH (FORCE)"));
    dblink_exec(&here, &format!("DROP ROLE {db}_owner"));
}

/// The one schedule's row, keyed to `ric_idx` with the rebuild
/// recorded: 1, or 0.
fn rebuilt_schedule(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        "SELECT count(*) FROM cubelet.index_maintenance WHERE \
         index_relid = 'ric_idx'::REGCLASS AND attempts = 0 AND \
         last_maintained_at IS NOT NULL",
    )
}

/// The worker round of `db`, started; its pid.
fn start_round(
    db: &str
) -> (pgrx::bgworkers::DynamicBackgroundWorker, i32) {
    let dboid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT oid FROM pg_database WHERE datname = $1",
        &[db.into()],
    )
    .expect("the database oid")
    .unwrap();
    let worker = crate::worker::start_test_round(dboid);
    let pid = worker.wait_for_startup().expect("the round started");

    (worker, pid)
}

#[pg_test]
fn the_worker_rebuilds_concurrently_and_keeps_the_schedule() {
    let db = "cubelet_worker_ric";
    let (conninfo, before) = drifted_schedule(db);
    let oid =
        || dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    let after = oid();
    assert_ne!(after, before, "rebuilt as a copy: concurrently");
    assert_eq!(
        rebuilt_schedule(&conninfo),
        1,
        "the REINDEX trigger moved the schedule to the copy"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT inserted_since_build FROM \
             cubelet.index_drift('ric_idx')"
        ),
        0,
        "the copy counts no drift"
    );

    // A twin leaves the copy ambiguous to the REINDEX trigger: the
    // worker, which knows what it rebuilt, moves the schedule.
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_twin ON ric USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 4..8 {
        dblink_exec(
            &conninfo,
            &insert_batch_sql("ric", 1_000, batch),
        );
    }
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the second round ended");
    assert_ne!(oid(), after, "rebuilt again");
    assert_eq!(
        rebuilt_schedule(&conninfo),
        1,
        "the worker moved the schedule to the copy"
    );
    drop_scratch(db);
}

/// Opens a transaction on `ric_hold`, a connection to `conninfo`,
/// that runs `sql`: what holds the worker's rebuild.
fn hold(
    conninfo: &str,
    sql: &[&str],
) {
    Spi::run(&format!(
        "SELECT dblink_connect('ric_hold', '{conninfo}')"
    ))
    .expect("connect the holder");

    for sql in sql {
        Spi::run(&format!(
            "SELECT dblink_exec('ric_hold', $q${sql}$q$)"
        ))
        .expect("the holder's transaction");
    }
}

/// Ends [`hold`]'s transaction and connection.
fn release() {
    Spi::run(
        "SELECT dblink_exec('ric_hold', 'COMMIT'), \
         dblink_disconnect('ric_hold')",
    )
    .expect("release the holder");
}

/// [`hold`]'s snapshot, which holds a concurrent rebuild in its
/// last wait, its copy built.
const OLD_SNAPSHOT: [&str; 2] = [
    "BEGIN ISOLATION LEVEL REPEATABLE READ",
    "DO $d$ BEGIN PERFORM 1; END $d$",
];

/// Polls `count`, a query run through `conninfo` with `{pid}`
/// replaced by `pid`, until it counts a row.
fn wait_until(
    conninfo: &str,
    count: &str,
    pid: i32,
) {
    let count = count.replace("{pid}", &pid.to_string());
    for _ in 0..6_000 {
        if dblink_i64(conninfo, &count) > 0 {
            return;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("never true: {count}");
}

/// Counts a row while backend `{pid}` waits out [`OLD_SNAPSHOT`].
const WAITING_FOR_SNAPSHOTS: &str = "SELECT count(*) FROM \
     pg_stat_progress_create_index WHERE pid = {pid} AND phase = \
     'waiting for old snapshots'";

/// The backend of `conninfo`'s database that waits out
/// [`OLD_SNAPSHOT`], once one does: a round's REINDEX, or a stale
/// rebuild's child.
fn snapshot_waiter(conninfo: &str) -> i32 {
    for _ in 0..6_000 {
        let pid = dblink_i64(
            conninfo,
            "SELECT coalesce(max(p.pid), 0) FROM \
             pg_stat_progress_create_index AS p JOIN pg_database AS \
             d ON d.oid = p.datid WHERE d.datname = \
             current_database() AND p.phase = 'waiting for old \
             snapshots'",
        );
        if pid > 0 {
            return pid as i32;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("no rebuild waits for old snapshots");
}

/// A worker round of `db` whose rebuild fails: an older snapshot
/// holds it in its last wait, its copy built, until it is cancelled
/// there.
fn fail_a_round(
    db: &str,
    conninfo: &str,
) {
    hold(conninfo, &OLD_SNAPSHOT);
    let (worker, _) = start_round(db);
    let pid = snapshot_waiter(conninfo);
    Spi::run(&format!("SELECT pg_cancel_backend({pid})"))
        .expect("cancel the rebuild");
    release();
    worker.wait_for_shutdown().expect("the round ended");
}

/// Terminates `worker`, backend `pid`; whether it exits within
/// 30 s.
fn terminated_promptly(
    worker: &pgrx::bgworkers::DynamicBackgroundWorker,
    pid: i32,
) -> bool {
    Spi::run(&format!("SELECT pg_terminate_backend({pid})"))
        .expect("terminate the worker");

    ends_within_30s(worker)
}

/// Whether `worker` exits within 30 s.
fn ends_within_30s(
    worker: &pgrx::bgworkers::DynamicBackgroundWorker
) -> bool {
    for _ in 0..3_000 {
        if worker.pid().is_err() {
            return true;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }

    false
}

/// Invalid indexes on `ric`.
fn invalid_indexes(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        "SELECT count(*) FROM pg_index WHERE indrelid = \
         'ric'::REGCLASS AND NOT indisvalid",
    )
}

#[pg_test]
fn sigterm_ends_a_concurrent_rebuild_and_a_round_drops_its_copy() {
    let db = "cubelet_worker_ric_term";
    let (conninfo, before) = drifted_schedule(db);
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, pid);
    let exited = terminated_promptly(&worker, pid);
    release();
    assert!(exited, "the rebuild outlived a SIGTERM");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(invalid_indexes(&conninfo), 1, "its copy is left");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(invalid_indexes(&conninfo), 0, "the copy dropped");
    assert_ne!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "rebuilt"
    );
    assert_eq!(rebuilt_schedule(&conninfo), 1, "and recorded");
    drop_scratch(db);
}

#[pg_test]
fn sigterm_ends_a_plain_reindex() {
    let db = "cubelet_worker_ri_term";
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.maintain_concurrently = \
             off"
        ),
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ROW EXCLUSIVE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(
        &conninfo,
        "SELECT count(*) FROM pg_locks WHERE pid = {pid} AND NOT \
         granted",
        pid,
    );
    let exited = terminated_promptly(&worker, pid);
    release();
    assert!(exited, "the REINDEX outlived a SIGTERM");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             last_maintained_at IS NULL AND attempts = 0"
        ),
        1,
        "nothing recorded: the round's transaction aborted"
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "the next rebuilt");
    drop_scratch(db);
}

/// [`drifted_schedule`] with nothing due: its threshold is 1.
fn idle_schedule(db: &str) -> String {
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_idx', 1.0); END $d$",
    );

    conninfo
}

/// `ric_idx`'s definition, after `USING cubelet`.
const RIC_IDX: &str =
    "(embedding vector_l2_ops) WITH (small_n_threshold = 100)";

/// An invalid cubelet index `name` on `ric`, `spec` following
/// `USING cubelet`.
fn invalid_index(
    conninfo: &str,
    name: &str,
    spec: &str,
) {
    dblink_exec(
        conninfo,
        &format!(
            "CREATE INDEX {name} ON ric USING cubelet {spec}; UPDATE \
             pg_index SET indisvalid = FALSE WHERE indexrelid = \
             '{name}'::REGCLASS"
        ),
    );
}

/// Which of `names` are indexes, comma-separated.
fn existing(
    conninfo: &str,
    names: &[&str],
) -> String {
    let list = names
        .iter()
        .map(|n| format!("'{n}'"))
        .collect::<Vec<_>>()
        .join(", ");

    Spi::get_one::<String>(&format!(
        "SELECT v FROM dblink('{conninfo}', $q$SELECT \
         coalesce(string_agg(relname, ',' ORDER BY relname COLLATE \
         \"C\"), '') FROM pg_class WHERE relname IN \
         ({list})$q$) AS t(v TEXT)"
    ))
    .expect("the index names")
    .unwrap()
}

#[pg_test]
fn a_round_drops_only_dead_copies_of_scheduled_indexes() {
    let db = "cubelet_worker_dead";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    invalid_index(
        &conninfo,
        "ric_idx_ccnew1",
        "(embedding vector_l2_ops) WITH (small_n_threshold = 50)",
    );
    invalid_index(
        &conninfo,
        "ric_idx_ccnew3",
        "(embedding vector_ip_ops) WITH (small_n_threshold = 100)",
    );
    invalid_index(&conninfo, "ric_other_ccnew", RIC_IDX);
    // Its base, `ric`, only begins ric_idx's name.
    invalid_index(&conninfo, "ric_ccnew", RIC_IDX);
    dblink_exec(
        &conninfo,
        "ALTER TABLE ric ADD COLUMN e2 VECTOR(16); UPDATE ric SET \
         e2 = embedding",
    );
    invalid_index(
        &conninfo,
        "ric_idx_ccnew4",
        "(e2 vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    invalid_index(&conninfo, "ric_idx_ccold", RIC_IDX);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_idx_ccold', 1.0); END $d$",
    );
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_idx_ccnew2 ON ric USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    let all = [
        "ric_ccnew",
        "ric_idx_ccnew",
        "ric_idx_ccnew1",
        "ric_idx_ccnew2",
        "ric_idx_ccnew3",
        "ric_idx_ccnew4",
        "ric_idx_ccold",
        "ric_other_ccnew",
    ];
    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.auto_maintain = off"
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        existing(&conninfo, &all),
        all.join(","),
        "auto_maintain off: nothing dropped"
    );

    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.auto_maintain = on; \
             ALTER DATABASE {db} SET cubelet.maintain_concurrently \
             = off"
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        existing(&conninfo, &all),
        "ric_ccnew,ric_idx_ccnew1,ric_idx_ccnew2,ric_idx_ccnew3,\
         ric_idx_ccnew4,ric_idx_ccold,ric_other_ccnew",
        "only the dead copy of ric_idx's definition dropped: not one \
         of other options, operator class or column, a valid one, \
         a scheduled one or one of another name"
    );
    drop_scratch(db);
}

/// A `REINDEX TABLE CONCURRENTLY` reports its TOAST table once past
/// the table's own indexes, with their copies still invalid.
#[pg_test]
fn a_round_spares_a_copy_while_its_toast_table_builds() {
    let db = "cubelet_worker_toast";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    let toast_index = Spi::get_one::<String>(&format!(
        "SELECT v FROM dblink('{conninfo}', $q$SELECT \
         indexrelid::REGCLASS::TEXT FROM pg_index WHERE indrelid = \
         (SELECT reltoastrelid FROM pg_class WHERE relname = \
         'ric')$q$) AS t(v TEXT)"
    ))
    .expect("the TOAST index")
    .expect("ric has a TOAST table");
    hold(&conninfo, &OLD_SNAPSHOT);
    Spi::run(&format!(
        "SELECT dblink_connect('cic', '{conninfo}'), \
         dblink_send_query('cic', 'REINDEX INDEX CONCURRENTLY \
         {toast_index}')"
    ))
    .expect("start the TOAST REINDEX");
    wait_for_build(&conninfo, "phase = 'waiting for old snapshots'");
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    let kept = existing(&conninfo, &["ric_idx_ccnew"]);
    release();
    wait_for_build(&conninfo, "false");
    Spi::run(
        "SELECT r FROM dblink_get_result('cic') AS t(r TEXT); \
         SELECT dblink_disconnect('cic')",
    )
    .expect("the TOAST REINDEX ended");
    assert_eq!(kept, "ric_idx_ccnew", "kept during the build");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(invalid_indexes(&conninfo), 0, "then dropped");
    drop_scratch(db);
}

#[pg_test]
fn a_round_drops_the_clipped_dead_copy_of_a_long_name() {
    let db = "cubelet_worker_clip";
    let conninfo = idle_schedule(db);
    let long = format!("ric_idx_{}", "x".repeat(55));
    assert_eq!(long.len(), 63, "premise: the longest name");
    dblink_exec(
        &conninfo,
        &format!(
            "CREATE INDEX {long} ON ric USING cubelet {RIC_IDX}; DO \
             $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance('{long}', 1.0); END $d$"
        ),
    );
    // Postgres clips the base to fit the suffix in 63 bytes.
    let clipped = format!("{}_ccnew", &long[..57]);
    let other = format!("ric_idy_{}_ccnew", "x".repeat(49));
    invalid_index(&conninfo, &clipped, RIC_IDX);
    invalid_index(&conninfo, &other, RIC_IDX);
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        existing(&conninfo, &[&clipped, &other]),
        other,
        "the clipped copy dropped, not a long name of another base"
    );
    drop_scratch(db);
}

#[pg_test]
fn a_round_retries_a_drop_that_waits_too_long() {
    let db = "cubelet_worker_slow";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    // A reader the drop waits out.
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    let kept = existing(&conninfo, &["ric_idx_ccnew"]);
    release();
    assert!(ended, "the round waited out the reader");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(kept, "ric_idx_ccnew", "the drop gave up");

    // A longer lock_timeout is capped too.
    dblink_exec(
        &conninfo,
        &format!("ALTER DATABASE {db} SET lock_timeout = '10min'"),
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    release();
    assert!(ended, "the round waited out the reader, 10min");
    worker.wait_for_shutdown().expect("the round ended");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(invalid_indexes(&conninfo), 0, "then dropped");
    drop_scratch(db);
}

#[pg_test]
fn sigterm_ends_a_drop_of_a_dead_copy() {
    let db = "cubelet_worker_drop_term";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(
        &conninfo,
        "SELECT count(*) FROM pg_locks WHERE pid = {pid} AND NOT \
         granted",
        pid,
    );
    let exited = terminated_promptly(&worker, pid);
    release();
    assert!(exited, "the drop outlived a SIGTERM");
    worker.wait_for_shutdown().expect("the round ended");
    drop_scratch(db);
}

/// A build on the table itself: the drop would wait for it.
#[pg_test]
fn a_round_spares_a_copy_while_its_table_builds() {
    let db = "cubelet_worker_busy";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(&conninfo, &OLD_SNAPSHOT);
    Spi::run(&format!(
        "SELECT dblink_connect('cic', '{conninfo}'), \
         dblink_send_query('cic', 'CREATE INDEX CONCURRENTLY ric_x \
         ON ric USING cubelet {RIC_IDX}')"
    ))
    .expect("start the build");
    wait_for_build(&conninfo, "phase = 'waiting for old snapshots'");
    let (worker, pid) = start_round(db);
    let waits = format!(
        "SELECT count(*) FROM pg_locks WHERE pid = {pid} AND NOT \
         granted"
    );
    let mut waited = false;
    for _ in 0..3_000 {
        if worker.pid().is_err() {
            break;
        }
        waited |= dblink_i64(&conninfo, &waits) > 0;
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    let kept = existing(&conninfo, &["ric_idx_ccnew"]);
    release();
    worker.wait_for_shutdown().expect("the round ended");
    wait_for_build(&conninfo, "false");
    Spi::run(
        "SELECT r FROM dblink_get_result('cic') AS t(r TEXT); \
         SELECT dblink_disconnect('cic')",
    )
    .expect("the build ended");
    assert!(!waited, "the round tried to drop the copy");
    assert_eq!(kept, "ric_idx_ccnew", "kept during the build");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(
        existing(&conninfo, &["ric_idx_ccnew"]),
        "",
        "then dropped"
    );
    drop_scratch(db);
}

#[pg_test]
fn a_failed_worker_rebuild_drops_its_copy() {
    let db = "cubelet_worker_ric_fail";
    let (conninfo, before) = drifted_schedule(db);
    // An invalid index of the same definition the rebuild did not
    // leave: it stays.
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_idx_lookalike ON ric USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100); \
         UPDATE pg_index SET indisvalid = FALSE WHERE indexrelid = \
         'ric_idx_lookalike'::REGCLASS",
    );
    fail_a_round(db, &conninfo);

    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "the index was not replaced"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_index WHERE indrelid = \
             'ric'::REGCLASS"
        ),
        2,
        "the unfinished copy was dropped, the lookalike kept"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             attempts = 1 AND last_error LIKE '%canceling statement%'"
        ),
        1,
        "the failure was recorded"
    );
    drop_scratch(db);
}

#[pg_test]
fn with_maintain_concurrently_off_the_worker_reindexes_in_place() {
    let db = "cubelet_worker_ri";
    let (conninfo, before) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.maintain_concurrently = \
             off"
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");

    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "a plain REINDEX keeps the index"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             index_relid = 'ric_idx'::REGCLASS AND attempts = 0 AND \
             last_maintained_at IS NOT NULL"
        ),
        1,
        "the rebuild recorded"
    );
    drop_scratch(db);
}

/// A failed `REINDEX CONCURRENTLY` leaves its copy noted in the
/// backend; a later plain REINDEX of that copy must not move the
/// schedule onto it.
#[pg_test]
fn a_failed_concurrent_reindex_moves_no_schedule_later() {
    let db = "cubelet_concurrent_stale";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "stale", 1_000);
    dblink_exec(
        &conninfo,
        "CREATE INDEX stale_idx ON stale USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100); DO $d$ BEGIN \
         PERFORM cubelet.schedule_maintenance('stale_idx', 0.3); END \
         $d$",
    );
    Spi::run(&format!(
        "SELECT dblink_connect('stale_hold', '{conninfo}'), \
         dblink_connect('stale_ric', '{conninfo}')"
    ))
    .expect("connect");
    for sql in [
        "BEGIN ISOLATION LEVEL REPEATABLE READ",
        "DO $d$ BEGIN PERFORM 1; END $d$",
    ] {
        Spi::run(&format!(
            "SELECT dblink_exec('stale_hold', $q${sql}$q$)"
        ))
        .expect("the holder's snapshot");
    }
    Spi::run(
        "SELECT dblink_exec('stale_ric', 'SET statement_timeout = \
         2000')",
    )
    .expect("set the timeout");
    let status = Spi::get_one::<String>(
        "SELECT dblink_exec('stale_ric', 'REINDEX INDEX CONCURRENTLY \
         stale_idx', FALSE)",
    )
    .expect("the timed-out REINDEX")
    .unwrap();
    assert_eq!(status, "ERROR", "the REINDEX timed out");
    Spi::run("SELECT dblink_exec('stale_hold', 'COMMIT')")
        .expect("release the holder");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_class WHERE relname = \
             'stale_idx_ccnew'"
        ),
        1,
        "premise: the copy is left"
    );

    Spi::run(
        "SELECT dblink_exec('stale_ric', 'REINDEX INDEX \
         stale_idx_ccnew')",
    )
    .expect("reindex the copy");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             index_relid = 'stale_idx'::REGCLASS"
        ),
        1,
        "the schedule stays on the index"
    );
    Spi::run(
        "SELECT dblink_disconnect('stale_hold'), \
         dblink_disconnect('stale_ric')",
    )
    .expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format!("DROP DATABASE {db} WITH (FORCE)"),
    );
}

/// A `REINDEX CONCURRENTLY` that fails after its swap leaves the
/// schedule on `<index>_ccold`; the worker moves it to the index
/// that took the name, before the leftover is dropped.
#[pg_test]
fn a_schedule_left_on_ccold_moves_to_the_new_index() {
    let db = "cubelet_worker_ccold";
    let (conninfo, before) = drifted_schedule(db);
    // A lock on the table, no snapshot: the REINDEX waits for it
    // only after the swap, before marking the original dead, and is
    // cancelled there.
    Spi::run(&format!(
        "SELECT dblink_connect('ccold_hold', '{conninfo}'), \
         dblink_connect('ccold_ric', '{conninfo}')"
    ))
    .expect("connect");
    for sql in ["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"] {
        Spi::run(&format!(
            "SELECT dblink_exec('ccold_hold', $q${sql}$q$)"
        ))
        .expect("the holder's lock");
    }
    let pid = Spi::get_one::<i32>(
        "SELECT v FROM dblink('ccold_ric', 'SELECT \
         pg_backend_pid()') AS t(v INT)",
    )
    .expect("the REINDEX backend")
    .unwrap();
    Spi::run(
        "SELECT dblink_send_query('ccold_ric', 'REINDEX INDEX \
         CONCURRENTLY ric_idx')",
    )
    .expect("start the REINDEX");
    let waiting = format!(
        "SELECT count(*) FROM pg_stat_progress_create_index WHERE \
         pid = {pid} AND phase = 'waiting for readers before \
         marking dead'"
    );
    let mut reached = false;
    for _ in 0..6_000 {
        if dblink_i64(&conninfo, &waiting) > 0 {
            reached = true;
            break;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    assert!(reached, "the REINDEX never waited after its swap");
    Spi::run(&format!("SELECT pg_cancel_backend({pid})"))
        .expect("cancel the REINDEX");
    for _ in 0..6_000 {
        let busy =
            Spi::get_one::<i32>("SELECT dblink_is_busy('ccold_ric')")
                .expect("dblink_is_busy")
                .unwrap();
        if busy == 0 {
            break;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    Spi::run(
        "SELECT dblink_exec('ccold_hold', 'COMMIT'), \
         dblink_disconnect('ccold_hold'), \
         dblink_disconnect('ccold_ric')",
    )
    .expect("release the holder");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT 'ric_idx_ccold'::REGCLASS::OID"
        ),
        before,
        "premise: swapped, the original left as ric_idx_ccold"
    );
    let on = |index: &str| {
        dblink_i64(
            &conninfo,
            &format!(
                "SELECT count(*) FROM cubelet.index_maintenance \
                 WHERE index_relid = '{index}'::REGCLASS"
            ),
        )
    };
    assert_eq!(on("ric_idx_ccold"), 1, "premise: left behind");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(on("ric_idx"), 1, "moved to the new index");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_class WHERE relname = \
             'ric_idx_ccold'"
        ),
        0,
        "then ric_idx_ccold dropped"
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the second round ended");
    assert_eq!(on("ric_idx"), 1, "the second round kept it");
    drop_scratch(db);
}

/// A copy of a long index name has its name clipped to fit the
/// suffix: a failed rebuild finds and drops it all the same.
#[pg_test]
fn a_failed_rebuild_drops_the_clipped_copy_of_a_long_name() {
    let db = "cubelet_worker_long";
    let (conninfo, _) = drifted_schedule(db);
    let long = format!("ric_idx_{}", "x".repeat(52));
    assert_eq!(long.len(), 60);
    dblink_exec(
        &conninfo,
        &format!("ALTER INDEX ric_idx RENAME TO {long}"),
    );
    fail_a_round(db, &conninfo);
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_index WHERE indrelid = \
             'ric'::REGCLASS"
        ),
        1,
        "the clipped copy was dropped"
    );
    drop_scratch(db);
}

/// A concurrent build's index has no metapage until it is ready:
/// `cubelet.doctor()` does not call it unreadable meanwhile.
#[pg_test]
fn doctor_passes_over_an_index_still_being_built() {
    let db = "cubelet_doctor_cic";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "cic_doc", 1_000);
    // An open write holds the build before it starts.
    Spi::run(&format!(
        "SELECT dblink_connect('cic', '{conninfo}'), \
         dblink_connect('hold', '{conninfo}')"
    ))
    .expect("connect the builder and the holder");
    for sql in [
        "BEGIN",
        "INSERT INTO cic_doc SELECT 0, embedding FROM cic_doc \
         LIMIT 1",
    ] {
        Spi::run(&format!("SELECT dblink_exec('hold', $q${sql}$q$)"))
            .expect("the held insert");
    }
    Spi::run(
        "SELECT dblink_send_query('cic', 'CREATE INDEX CONCURRENTLY \
         cic_doc_idx ON cic_doc USING cubelet (embedding \
         vector_l2_ops)')",
    )
    .expect("start the build");
    wait_for_build(
        &conninfo,
        "phase = 'waiting for writers before build'",
    );
    let status = dblink_i64(
        &conninfo,
        "SELECT count(*) FROM cubelet.doctor() WHERE check_name = \
         'index_format' AND status = 'ok'",
    );
    Spi::run(
        "SELECT dblink_exec('hold', 'COMMIT'), \
         dblink_disconnect('hold')",
    )
    .expect("release the holder");
    wait_for_build(&conninfo, "false");
    Spi::run("SELECT dblink_disconnect('cic')").expect("disconnect");
    assert_eq!(status, 1, "the index being built is not unreadable");
    dblink_exec(
        &dblink_conninfo(),
        &format!("DROP DATABASE {db} WITH (FORCE)"),
    );
}

/// One failed rebuild does not end the round: the next due index,
/// of another owner, is rebuilt and keeps its schedule.
#[pg_test]
fn a_failed_rebuild_leaves_the_rest_of_the_round() {
    let db = "cubelet_worker_two";
    let (conninfo, before) = drifted_schedule(db);
    let blocked = format!("{db}_other");
    let here = dblink_conninfo();
    dblink_exec(&here, &format!("DROP ROLE IF EXISTS {blocked}"));
    dblink_exec(&here, &format!("CREATE ROLE {blocked}"));
    concurrent_table(&conninfo, "ric_b", 1_000);
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_b_idx ON ric_b USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..4 {
        dblink_exec(
            &conninfo,
            &insert_batch_sql("ric_b", 1_000, batch),
        );
    }
    dblink_exec(
        &conninfo,
        &format!(
            "DO $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance('ric_b_idx', 0.05); END \
             $d$; ALTER TABLE ric_b OWNER TO {blocked}"
        ),
    );
    // The REINDEX of ric_b waits for this lock, and times out.
    dblink_exec(
        &conninfo,
        &format!("ALTER DATABASE {db} SET lock_timeout = '500ms'"),
    );
    Spi::run(&format!(
        "SELECT dblink_connect('two_hold', '{conninfo}')"
    ))
    .expect("connect the holder");
    for sql in
        ["BEGIN", "LOCK TABLE ric_b IN SHARE UPDATE EXCLUSIVE MODE"]
    {
        Spi::run(&format!(
            "SELECT dblink_exec('two_hold', $q${sql}$q$)"
        ))
        .expect("the holder's lock");
    }
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    Spi::run(
        "SELECT dblink_exec('two_hold', 'COMMIT'), \
         dblink_disconnect('two_hold')",
    )
    .expect("release the holder");

    assert_ne!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "ric_idx rebuilt"
    );
    assert_eq!(
        rebuilt_schedule(&conninfo),
        1,
        "and its schedule kept"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             index_relid = 'ric_b_idx'::REGCLASS AND attempts = 1 \
             AND last_error LIKE '%lock timeout%'"
        ),
        1,
        "ric_b_idx's failure recorded"
    );
    drop_scratch(db);
    dblink_exec(&here, &format!("DROP ROLE {blocked}"));
}

/// `ric` with the unscheduled indexes `names`, each made stale (an
/// older format) as `tests.set_format_word` does, and one batch of
/// rows inserted afterwards, which the stale indexes skip.
fn stale_unscheduled(
    db: &str,
    names: &[&str],
) -> String {
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "ric", 1_000);
    for name in names {
        dblink_exec(
            &conninfo,
            &format!(
                "CREATE INDEX {name} ON ric USING cubelet {RIC_IDX}"
            ),
        );
        dblink_exec(
            &conninfo,
            &format!(
                "DO $d$ BEGIN PERFORM \
                 tests.set_format_word('{name}', 2); END $d$"
            ),
        );
    }
    dblink_exec(&conninfo, &insert_batch_sql("ric", 1_000, 0));
    // The table's owner is no superuser: the worker rebuilds as it.
    let here = dblink_conninfo();
    dblink_exec(&here, &format!("DROP ROLE IF EXISTS {db}_owner"));
    dblink_exec(&here, &format!("CREATE ROLE {db}_owner"));
    dblink_exec(
        &conninfo,
        &format!("ALTER TABLE ric OWNER TO {db}_owner"),
    );

    conninfo
}

/// `index_format(index)`'s `readable`, 1 or 0.
fn readable(
    conninfo: &str,
    index: &str,
) -> i64 {
    dblink_i64(
        conninfo,
        &format!(
            "SELECT readable::INT FROM \
             cubelet.index_format('{index}')"
        ),
    )
}

/// An unscheduled index of an older format is offline, writes to
/// its table go on (they skip it), and a worker round with
/// `cubelet.auto_reindex` rebuilds it concurrently, one index per
/// round, listing every row.
#[pg_test]
fn the_worker_rebuilds_a_stale_unscheduled_index_one_per_round() {
    let db = "cubelet_worker_stale";
    let conninfo = stale_unscheduled(db, &["ric_a", "ric_b"]);
    let oid = |name: &str| {
        dblink_i64(
            &conninfo,
            &format!("SELECT '{name}'::REGCLASS::OID"),
        )
    };
    let (a, b) = (oid("ric_a"), oid("ric_b"));
    assert_eq!(readable(&conninfo, "ric_a"), 0, "premise: stale");

    dblink_exec(
        &conninfo,
        &format!(
            "ALTER DATABASE {db} SET cubelet.auto_reindex = off"
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the idle round ended");
    assert_eq!(
        (oid("ric_a"), oid("ric_b")),
        (a, b),
        "off: untouched"
    );

    dblink_exec(
        &conninfo,
        &format!("ALTER DATABASE {db} RESET cubelet.auto_reindex"),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the first round ended");
    let rebuilt = [oid("ric_a") != a, oid("ric_b") != b];
    assert_eq!(
        rebuilt.iter().filter(|r| **r).count(),
        1,
        "one index at a time: {rebuilt:?}"
    );

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the second round ended");
    assert!(oid("ric_a") != a && oid("ric_b") != b);
    for name in ["ric_a", "ric_b"] {
        assert_eq!(readable(&conninfo, name), 1, "{name}");
        assert_eq!(
            dblink_i64(
                &conninfo,
                &format!(
                    "SELECT total FROM cubelet.index_drift('{name}')"
                )
            ),
            1_050,
            "{name} lists the rows written while it was stale"
        );
    }
    assert_eq!(invalid_indexes(&conninfo), 0);
    drop_scratch(db);
}

/// An invalid copy of an unscheduled stale index, as a cut-short
/// rebuild leaves, is dropped by the round that rebuilds the index;
/// a failed rebuild drops its own copy and the next round retries.
#[pg_test]
fn a_round_drops_the_dead_copy_of_a_stale_unscheduled_index() {
    let db = "cubelet_worker_stale_dead";
    let conninfo = stale_unscheduled(db, &["ric_idx"]);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    assert_eq!(invalid_indexes(&conninfo), 1, "premise: a copy");
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "rebuilt"
    );
    assert_eq!(readable(&conninfo, "ric_idx"), 1);
    assert_eq!(invalid_indexes(&conninfo), 0, "the copy dropped");
    drop_scratch(db);

    let db = "cubelet_worker_stale_fail";
    let conninfo = stale_unscheduled(db, &["ric_idx"]);
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    fail_a_round(db, &conninfo);
    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "not replaced"
    );
    assert_eq!(invalid_indexes(&conninfo), 0, "its copy dropped");
    assert_eq!(readable(&conninfo, "ric_idx"), 0, "still stale");

    // A new worker has no backoff: it tries again.
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(readable(&conninfo, "ric_idx"), 1);
    drop_scratch(db);
}

/// A scheduled index that is stale goes to the stale pass, which
/// rebuilds it once a round and records the outcome in its
/// schedule, a failure too.
#[pg_test]
fn a_scheduled_stale_index_is_rebuilt_by_the_stale_pass() {
    let db = "cubelet_worker_stale_due";
    let (conninfo, before) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM tests.set_format_word('ric_idx', 2); \
         END $d$",
    );
    fail_a_round(db, &conninfo);

    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "tried once, not again that round"
    );
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             attempts = 1"
        ),
        1,
        "one failed attempt, recorded"
    );

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(readable(&conninfo, "ric_idx"), 1, "rebuilt");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "and recorded");
    drop_scratch(db);
}

/// A rebuild cut short after its swap leaves the swapped-out
/// original, invalid and still of the older format: the round drops
/// it, though no stale index lists it.
#[pg_test]
fn a_round_drops_a_swapped_out_stale_copy() {
    let db = "cubelet_worker_stale_old";
    let conninfo = stale_unscheduled(db, &[]);
    dblink_exec(
        &conninfo,
        &format!(
            "CREATE INDEX ric_idx ON ric USING cubelet {RIC_IDX}"
        ),
    );
    invalid_index(&conninfo, "ric_idx_ccold", RIC_IDX);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         tests.set_format_word('ric_idx_ccold', 2); END $d$",
    );
    assert_eq!(invalid_indexes(&conninfo), 1, "premise: a copy");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(invalid_indexes(&conninfo), 0, "the copy dropped");
    assert_eq!(readable(&conninfo, "ric_idx"), 1, "the index stays");
    drop_scratch(db);
}

/// [`start_round`] that ends without waiting for its stale
/// rebuild's child.
fn start_detached_round(db: &str) {
    let dboid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT oid FROM pg_database WHERE datname = $1",
        &[db.into()],
    )
    .expect("the database oid")
    .unwrap();
    crate::worker::start_detached_test_round(dboid)
        .wait_for_shutdown()
        .expect("the round ended");
}

/// Waits until `index` is readable: its rebuild, in a child, ended.
fn wait_readable(
    conninfo: &str,
    index: &str,
) {
    for _ in 0..6_000 {
        if readable(conninfo, index) == 1 {
            return;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("{index} never rebuilt");
}

/// Whether backend `pid` ends within 30 s, as a fresh connection to
/// `conninfo` sees it: this transaction's view of
/// `pg_stat_activity` is a snapshot.
fn ends_in_30s(
    conninfo: &str,
    pid: i32,
) -> bool {
    for _ in 0..3_000 {
        let alive = dblink_i64(
            conninfo,
            &format!(
                "SELECT count(*) FROM pg_stat_activity WHERE pid = \
                 {pid}"
            ),
        );
        if alive == 0 {
            return true;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }

    false
}

/// A stale rebuild waits out an older transaction however long it
/// takes, a `lock_timeout` notwithstanding, in a child the round
/// leaves running; the rounds go on meanwhile and start no second
/// rebuild in the database.
#[pg_test]
fn a_stale_rebuild_outwaits_an_old_transaction_in_its_own_worker() {
    let db = "cubelet_worker_stale_wait";
    let conninfo = stale_unscheduled(db, &["ric_a", "ric_b"]);
    dblink_exec(
        &conninfo,
        &format!("ALTER DATABASE {db} SET lock_timeout = '500ms'"),
    );
    hold(&conninfo, &OLD_SNAPSHOT);
    start_detached_round(db);
    let child = snapshot_waiter(&conninfo);
    Spi::run("SELECT pg_sleep(2)").expect("sleep");
    assert_eq!(
        dblink_i64(
            &conninfo,
            &WAITING_FOR_SNAPSHOTS
                .replace("{pid}", &child.to_string())
        ),
        1,
        "still waiting, past lock_timeout"
    );
    assert_eq!(invalid_indexes(&conninfo), 1, "its copy, built");

    let (worker, _) = start_round(db);
    assert!(ends_within_30s(&worker), "a round goes on meanwhile");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_stat_progress_create_index \
             WHERE datname = current_database()"
        ),
        1,
        "one rebuild at a time"
    );
    assert_eq!(invalid_indexes(&conninfo), 1, "its copy is spared");
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM pg_stat_activity WHERE \
             backend_type = 'pg_cubelet rebuild'"
        ),
        1,
        "no second child"
    );

    let blockers = crate::rebuilder::blockers(child);
    assert_eq!(blockers.len(), 1, "{blockers:?}");
    assert!(
        blockers[0].1.contains("idle in transaction"),
        "{blockers:?}"
    );

    release();
    let rebuilt = || {
        readable(&conninfo, "ric_a") + readable(&conninfo, "ric_b")
    };
    for _ in 0..6_000 {
        if rebuilt() == 1 {
            break;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    assert!(ends_in_30s(&conninfo, child), "the child ended");
    assert_eq!(rebuilt(), 1, "the waiting one is rebuilt");
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the last round ended");
    assert_eq!(rebuilt(), 2, "then the other");
    assert_eq!(invalid_indexes(&conninfo), 0);
    drop_scratch(db);
}

/// A table another command keeps locked is skipped before anything
/// is built; the next round rebuilds its index.
#[pg_test]
fn a_stale_rebuild_skips_a_locked_table_without_building() {
    let db = "cubelet_worker_stale_locked";
    let conninfo = stale_unscheduled(db, &["ric_idx"]);
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN SHARE UPDATE EXCLUSIVE MODE"],
    );
    let (worker, _) = start_round(db);
    assert!(ends_within_30s(&worker), "skipped within the probe");
    release();
    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "not rebuilt"
    );
    assert_eq!(invalid_indexes(&conninfo), 0, "nothing built");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(readable(&conninfo, "ric_idx"), 1);
    drop_scratch(db);
}

/// A SIGTERM ends a stale rebuild's child at once; the next round
/// drops its copy and rebuilds the index.
#[pg_test]
fn sigterm_ends_a_stale_rebuild_and_a_round_drops_its_copy() {
    let db = "cubelet_worker_stale_term";
    let conninfo = stale_unscheduled(db, &["ric_idx"]);
    hold(&conninfo, &OLD_SNAPSHOT);
    start_detached_round(db);
    let child = snapshot_waiter(&conninfo);
    Spi::run(&format!("SELECT pg_terminate_backend({child})"))
        .expect("terminate the child");
    let exited = ends_in_30s(&conninfo, child);
    release();
    assert!(exited, "the rebuild outlived a SIGTERM");
    assert_eq!(invalid_indexes(&conninfo), 1, "its copy is left");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    wait_readable(&conninfo, "ric_idx");
    assert_eq!(invalid_indexes(&conninfo), 0, "the copy dropped");
    drop_scratch(db);
}

/// `cubelet.max_rebuild_workers` (1) holds across databases: while
/// one database's rebuild waits, another's waits its turn, then
/// rebuilds.
#[pg_test]
fn the_rebuild_cap_holds_across_databases() {
    let (a, b) = ("cubelet_worker_cap_a", "cubelet_worker_cap_b");
    let conninfo_a = stale_unscheduled(a, &["ric_idx"]);
    let conninfo_b = stale_unscheduled(b, &["ric_idx"]);
    hold(&conninfo_a, &OLD_SNAPSHOT);
    start_detached_round(a);
    let child = snapshot_waiter(&conninfo_a);

    let (worker, _) = start_round(b);
    assert!(ends_within_30s(&worker), "b's round goes on");
    assert_eq!(readable(&conninfo_b, "ric_idx"), 0, "b waits");
    assert_eq!(invalid_indexes(&conninfo_b), 0, "nothing built");
    assert_eq!(
        dblink_i64(
            &conninfo_b,
            "SELECT count(*) FROM pg_stat_activity WHERE \
             backend_type = 'pg_cubelet rebuild'"
        ),
        1,
        "one rebuild in the cluster"
    );

    release();
    wait_readable(&conninfo_a, "ric_idx");
    assert!(ends_in_30s(&conninfo_a, child), "a's child ended");
    let (worker, _) = start_round(b);
    worker.wait_for_shutdown().expect("b's next round ended");
    assert_eq!(readable(&conninfo_b, "ric_idx"), 1, "b's turn");
    drop_scratch(a);
    drop_scratch(b);
}
