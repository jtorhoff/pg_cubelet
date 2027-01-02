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
    concurrent_db_by(db, "CREATE DATABASE %I")
}

/// [`concurrent_db`] in LATIN1, whose text beyond ASCII is not
/// UTF-8.
fn latin1_db(db: &str) -> String {
    concurrent_db_by(
        db,
        "CREATE DATABASE %I ENCODING 'LATIN1' LOCALE 'C' TEMPLATE \
         template0",
    )
}

/// The extension installs in a database whose encoding refuses
/// UTF-8's bytes: its script is ASCII, comments included.
#[pg_test]
fn the_extension_installs_in_an_euc_jp_database() {
    let db = "cubelet_euc_jp";
    let conninfo = concurrent_db_by(
        db,
        "CREATE DATABASE %I ENCODING 'EUC_JP' LOCALE 'C' TEMPLATE \
         template0",
    );
    let installed = dblink_i64(
        &conninfo,
        "SELECT count(*) FROM pg_extension WHERE extname = \
         'pg_cubelet'",
    );
    assert_eq!(installed, 1);
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A vector column whose name is not UTF-8 in the database is
/// indexed, and rebuilt. The name is not in the statements: the
/// server logs them, and pgrx stops reading its log at a line that is
/// not UTF-8, which fails each later test that prints.
#[pg_test]
fn a_column_whose_name_is_not_utf_8_is_indexed() {
    let db = "cubelet_latin1_column";
    let conninfo = latin1_db(db);
    concurrent_table(&conninfo, "named", 300);
    dblink_exec(
        &conninfo,
        r#"
            DO $d$
            BEGIN
                EXECUTE format(
                    'ALTER TABLE named RENAME embedding TO %I',
                    chr(233)
                );
                EXECUTE format(
                    'CREATE INDEX named_idx ON named USING cubelet '
                        '(%I vector_l2_ops) WITH '
                        '(small_n_threshold = 100)',
                    chr(233)
                );
            END
            $d$
        "#,
    );
    dblink_exec(&conninfo, "REINDEX INDEX CONCURRENTLY named_idx");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

fn concurrent_db_by(
    db: &str,
    create: &'static str,
) -> String {
    let here = dblink_conninfo();
    dblink_exec(
        &here,
        &format_sql(
            "DROP DATABASE IF EXISTS %I WITH (FORCE)",
            &[&db],
        ),
    );
    dblink_exec(&here, &format_sql(create, &[&db]));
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
    Spi::get_one_with_args::<i64>(
        r#"
            SELECT v
            FROM dblink($1, $2) AS t(v BIGINT)
        "#,
        &[conninfo.into(), sql.into()],
    )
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
        &format_sql(
            "CREATE TABLE %I AS SELECT g::BIGINT AS id, (SELECT \
             array_agg(sin(g * 0.37 + i * 1.3)::REAL) FROM \
             generate_series(1, 16) i)::VECTOR(16) AS embedding FROM \
             generate_series(1, %L::INT) g",
            &[&table, &rows],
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
                &format_sql(
                    "SELECT count(*) FROM \
                     pg_stat_progress_create_index WHERE command \
                     LIKE '%%CONCURRENTLY' AND (%s)",
                    &[&phase],
                ),
            ) > 0
        {
            return;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("the concurrent build never reached {phase}");
}

/// [`wait_for_build`], of a build that has not ended.
fn wait_for_running_build(
    conninfo: &str,
    phase: &str,
) {
    wait_for_build(conninfo, phase);
    assert_eq!(
        Spi::get_one::<i32>("SELECT dblink_is_busy('cic')"),
        Ok(Some(1)),
        "the build ended before {phase}"
    );
}

/// `table`'s `batch`th 50 new rows, after its first `rows`.
fn insert_batch_sql(
    table: &str,
    rows: i64,
    batch: i64,
) -> String {
    let from = rows + 1 + batch * 50;

    format_sql(
        r#"
            INSERT INTO %I
            SELECT
                g,
                (
                SELECT ARRAY_AGG(cos(g * 0.11 + i)::REAL)
                FROM GENERATE_SERIES(1, 16) AS i
            )::VECTOR(16)
            FROM GENERATE_SERIES(%L::INTEGER, %L::INTEGER) AS g
        "#,
        &[&table, &from, &(from + 49)],
    )
}

/// Inserts, updates and deletes rows of `table` from other
/// backends while `build` runs in its own, then waits for it. The
/// first batch is inserted while the build waits for an earlier
/// writer, `gate`, its index in the catalog and not ready, in a
/// transaction held until the build waits for that too: neither its
/// scan nor an insert lists those rows, only `validate_index`.
fn build_under_writes(
    conninfo: &str,
    table: &str,
    rows: i64,
    build: &str,
) {
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('cic', $1),
                dblink_connect('hold', $1),
                dblink_connect('gate', $1)
        "#,
        &[conninfo.into()],
    )
    .expect("connect the builder and the holders");
    for sql in [
        "BEGIN".to_string(),
        format_sql("LOCK TABLE %I IN ROW EXCLUSIVE MODE", &[&table]),
    ] {
        Spi::run_with_args(
            "SELECT dblink_exec('gate', $1)",
            &[sql.into()],
        )
        .expect("shut the gate");
    }
    Spi::run_with_args(
        "SELECT dblink_send_query('cic', $1)",
        &[build.into()],
    )
    .expect("start the build");
    // It has listed the writers it waits for: no later one is.
    wait_for_running_build(
        conninfo,
        "phase = 'waiting for writers before build' AND \
         lockers_total > 0",
    );
    for sql in ["BEGIN".to_string(), insert_batch_sql(table, rows, 0)]
    {
        Spi::run_with_args(
            "SELECT dblink_exec('hold', $1)",
            &[sql.into()],
        )
        .expect("the held insert");
    }
    Spi::run(
        r#"
            SELECT
                dblink_exec('gate', 'COMMIT'),
                dblink_disconnect('gate')
        "#,
    )
    .expect("open the gate");
    for batch in 0..4 {
        if batch > 0 {
            dblink_exec(
                conninfo,
                &insert_batch_sql(table, rows, batch),
            );
        }
        dblink_exec(
            conninfo,
            &format_sql(
                "UPDATE %I SET embedding = embedding + \
                 array_fill(0.01, ARRAY[16])::VECTOR(16) WHERE id %% \
                 97 = %L",
                &[&table, &batch],
            ),
        );
        dblink_exec(
            conninfo,
            &format_sql(
                "DELETE FROM %I WHERE id %% 89 = %L",
                &[&table, &batch],
            ),
        );
    }
    wait_for_running_build(
        conninfo,
        "phase = 'waiting for writers before validation'",
    );
    Spi::run("SELECT dblink_exec('hold', 'COMMIT')")
        .expect("commit the held insert");
    let result = Spi::get_one::<String>(
        r#"
            SELECT r
            FROM dblink_get_result('cic') AS t(r TEXT)
        "#,
    );
    Spi::run(
        r#"
            SELECT
                dblink_disconnect('cic'),
                dblink_disconnect('hold')
        "#,
    )
    .expect("disconnect");
    result.unwrap_or_else(|e| panic!("{build}: {e}"));
}

/// VACUUMs `table` until no dead row is left in it. One VACUUM keeps
/// those that a snapshot in this database may see: an autovacuum's
/// ANALYZE of any table takes one, as old as the oldest transaction
/// in the cluster, another test's too. INDEX_CLEANUP, as a VACUUM
/// that finds few dead rows leaves them in the index.
fn vacuum_all_dead(
    conninfo: &str,
    table: &str,
) {
    for _ in 0..600 {
        dblink_exec(
            conninfo,
            &format_sql("VACUUM (INDEX_CLEANUP ON) %I", &[&table]),
        );
        let dead = dblink_i64(
            conninfo,
            &format_sql(
                "SELECT pg_stat_get_dead_tuples(%L::REGCLASS)",
                &[&table],
            ),
        );
        if dead == 0 {
            return;
        }
        Spi::run("SELECT pg_sleep(0.1)").expect("sleep");
    }
    panic!("{table}: VACUUM keeps finding dead rows it must leave");
}

/// Once its dead rows are gone, `index` lists each live row of
/// `table` exactly once, and no other TID. One that a VACUUM left
/// listed stays so: the next looks only for the rows it finds dead.
fn assert_lists_every_row(
    conninfo: &str,
    table: &str,
    index: &str,
) {
    vacuum_all_dead(conninfo, table);
    assert_eq!(
        dblink_i64(
            conninfo,
            &format_sql(
                "SELECT count(*) FROM pg_index WHERE indexrelid = \
                 %L::REGCLASS AND indisvalid",
                &[&index],
            )
        ),
        1,
        "{index} is valid"
    );
    let listed = format_sql(
        r#"
            SELECT UNNEST(tids) AS t
            FROM cubelet._debug_list_pages(%L)
        "#,
        &[&index],
    );
    assert_eq!(
        dblink_i64(
            conninfo,
            &format_sql(
                "SELECT count(*) - count(DISTINCT t) FROM (%s) l",
                &[&listed],
            )
        ),
        0,
        "{index}: no TID listed twice"
    );
    assert_eq!(
        dblink_i64(
            conninfo,
            &format_sql(
                "SELECT count(*) FROM (%s) l FULL JOIN (SELECT \
                 ctid::TEXT AS t FROM %I) h USING (t) WHERE l.t IS \
                 NULL OR h.t IS NULL",
                &[&listed, &table],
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
        &format_sql(
            r#"
                SELECT inserted_since_build
                FROM cubelet.index_drift(%L)
            "#,
            &[&index],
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
            &format_sql(
                r#"
                    SET enable_seqscan = off;

                    SELECT id
                    FROM %I
                    ORDER BY embedding <-> (
                                      SELECT embedding
                                      FROM %I
                                      WHERE
                                          id = %L
                                  )
                    LIMIT 1
                "#,
                &[&table, &table, id],
            ),
        );
        assert_eq!(found, *id, "{table}: row {id} finds itself");
    }
}

/// A concurrent build under inserts, updates and deletes lists
/// every live row once, flat (below `small_n_threshold`) or
/// clustered, and so does a concurrent rebuild. `validate_index`
/// re-inserts only the rows written during the build: the drift
/// counter stays far below the index's size. A
/// `cubelet.build_work_mem` that holds less than the table streams
/// it, in several scans.
#[pg_test]
fn concurrent_builds_list_every_live_row() {
    let conninfo = concurrent_db("cubelet_concurrent");
    // Each build's `small_n_threshold`: flat, or clustered.
    for (table, rows, threshold, memory_kb) in [
        ("cic_flat", 2_000, 10_000, 65_536),
        ("cic_ivf", 20_000, 100, 65_536),
        ("cic_stream", 20_000, 100, 1_024),
    ] {
        concurrent_table(&conninfo, table, rows);
        // For the builder's connection, opened after this.
        dblink_exec(
            &conninfo,
            &format_sql(
                "ALTER DATABASE cubelet_concurrent SET \
                 cubelet.build_work_mem = %L",
                &[&memory_kb],
            ),
        );
        assert_eq!(
            dblink_i64(
                &conninfo,
                r#"
                    SELECT setting::BIGINT
                    FROM pg_settings
                    WHERE
                        name = 'cubelet.build_work_mem'
                "#,
            ),
            memory_kb
        );
        let bytes = dblink_i64(
            &conninfo,
            &format_sql("SELECT pg_table_size(%L)", &[&table]),
        );
        assert_eq!(
            bytes > memory_kb * 1024 / 2,
            table == "cic_stream",
            "{table}: {bytes} bytes"
        );
        let index = format!("{table}_idx");
        build_under_writes(
            &conninfo,
            table,
            rows,
            &format_sql(
                "CREATE INDEX CONCURRENTLY %I ON %I USING cubelet \
                 (embedding vector_l2_ops) WITH (small_n_threshold = \
                 %L, seed = 3)",
                &[&index, &table, &threshold],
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
            &format_sql("REINDEX INDEX CONCURRENTLY %I", &[&index]),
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
    let status = Spi::get_one_with_args::<String>(
        "SELECT dblink_exec($1, $2, FALSE)",
        &[
            conninfo.as_str().into(),
            "CREATE INDEX CONCURRENTLY cic_calib_new ON cic_calib \
             USING cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100, calibration_queries = \
             'public.cic_queries')"
                .into(),
        ],
    )
    .expect("the CIC")
    .unwrap();
    assert_eq!(status, "ERROR", "a CIC is no rebuild");
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent_calib WITH (FORCE)",
    );
}

/// `REPACK (CONCURRENTLY)` is a rebuild too, though it builds its
/// copies as CREATE INDEX does, on its transient table: made by hand
/// here, as in [`a_repack_copys_hints_name_the_index`].
#[pg_test]
fn a_concurrent_repack_outlives_its_calibration_table() {
    install_am_opclasses();
    unit_table("repack_calib", 16, 1_000);
    let build = |index: &str, table: &str| {
        format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, \
             calibration_queries = 'public.repack_queries')",
            &[&index, &table],
        )
    };
    run_sql(
        "CREATE TABLE repack_queries AS SELECT embedding FROM \
         repack_calib WHERE id <= 300",
    );
    run_sql(&build("repack_calib_idx", "repack_calib"));
    run_sql("DROP TABLE repack_queries");
    let oid = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'repack_calib'::REGCLASS::OID",
    )
    .expect("the table's oid")
    .unwrap()
    .to_u32();
    let transient = format!("pg_temp_{oid}");
    run_fmt("CREATE TABLE %I AS TABLE repack_calib", &[&transient]);

    let copy = build("repack_calib_idx_repacknew", &transient);
    let (_, reports) = capture_reports(|| run_sql(&copy));
    assert!(
        reports.iter().any(|r| {
            r.message.contains("calibrating on table rows instead")
        }),
        "{reports:?}"
    );
    let error = sql_error(&build("repack_calib_new", "repack_calib"));
    assert_sql_error(&error, "42P01", &["does not exist"]);
}

/// A build's hint names the index the user knows, not the copy a
/// `REINDEX CONCURRENTLY` builds.
#[pg_test]
fn a_copys_calibration_hint_names_the_index() {
    let db = "cubelet_concurrent_calib";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "cic_calib", 1_000);
    // One session: its builds find the rows they counted gone, and
    // say so, with the REINDEX.
    Spi::run_with_args(
        "SELECT dblink_connect('gone', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect");
    dblink_exec(
        "gone",
        "DO $$ BEGIN PERFORM tests.keep_sample_rows(0); END $$",
    );
    // dblink logs the other end's NOTICEs, hints included.
    let hint_of = |sql: &str| {
        let (_, reports) =
            capture_reports(|| dblink_exec("gone", sql));
        reports
            .iter()
            .map(|r| r.message.clone())
            .find(|m| m.contains("the index is flat"))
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
    Spi::run("SELECT dblink_disconnect('gone')").expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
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
    Spi::run_with_args(
        "SELECT dblink_connect('old', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect");
    dblink_exec("old", "BEGIN ISOLATION LEVEL REPEATABLE READ");
    dblink_i64("old", "SELECT 1");
    dblink_exec(
        &conninfo,
        r#"
        DELETE FROM cic_dead
        WHERE
            id > 400
    "#,
    );
    let create = "CREATE INDEX cic_dead_idx ON cic_dead USING \
                  cubelet (embedding vector_l2_ops) WITH \
                  (small_n_threshold = 100)";
    for (sql, in_block) in [
        (create.to_string(), false),
        (format_sql("BEGIN; %s; COMMIT", &[&create]), true),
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
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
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
    Spi::run_with_args(
        "SELECT dblink_connect('torn', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect");
    let tear = |block: i32| {
        dblink_exec(
            "torn",
            &format_sql(
                "DO $$ BEGIN PERFORM tests.tear_list_page(%L, 0); \
                 END $$",
                &[&block],
            ),
        );
    };
    let refused = |sql: &str| {
        let error = error_of(|| {
            Spi::run_with_args(
                "SELECT dblink_exec('torn', $1)",
                &[sql.into()],
            )
            .expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
        });
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        error.hint.expect("a hint")
    };
    // How many of the table's indexes are valid, and are not.
    let indexes = || {
        let count = |valid: bool| {
            dblink_i64(
                &conninfo,
                &format_sql(
                    r#"
                        SELECT COUNT(*)
                        FROM pg_index
                        WHERE
                            indrelid = 'cic_torn'::REGCLASS
                            AND indisvalid = %L
                    "#,
                    &[&valid],
                ),
            )
        };
        (count(true), count(false))
    };
    let long = "x".repeat(63);
    let cut = format!("{}_ccnew", &long[..57]);
    for (index, copy) in [
        ("cic_torn_idx", "cic_torn_idx_ccnew"),
        ("Cic Torn", "Cic Torn_ccnew"),
        (&long, &cut),
    ] {
        let rebuild = format_sql(
            "REINDEX INDEX CONCURRENTLY public.%I",
            &[&index],
        );
        // The first list's head. Eight lists: calibration reads
        // only the lists its queries probe, and its one level of
        // eight probes them all. The seed keeps the runs alike.
        tear(3);
        let hint = refused(&format_sql(
            "CREATE INDEX CONCURRENTLY %I ON cic_torn USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, n_lists = 8, seed = 6)",
            &[&index],
        ));
        assert_eq!(hint, rebuild);
        assert_eq!(indexes(), (0, 1), "the index, invalid");
        // A plain REINDEX of it is rebuilt the same way.
        tear(3);
        let plain =
            refused(&format_sql("REINDEX INDEX %I", &[&index]));
        assert_eq!(
            plain,
            format_sql("REINDEX INDEX public.%I", &[&index])
        );
        assert_eq!(indexes(), (0, 1), "the index, still invalid");
        // No list page: the hint's own statement works.
        tear(0);
        dblink_exec("torn", &hint);
        assert_eq!(indexes(), (1, 0), "the index, rebuilt");
        tear(3);
        let hint = refused(&format_sql(
            "REINDEX INDEX CONCURRENTLY %I",
            &[&index],
        ));
        let drop = format_sql(
            "DROP INDEX CONCURRENTLY IF EXISTS public.%I",
            &[&copy],
        );
        assert_eq!(hint, format_sql("%s; %s", &[&drop, &rebuild]));
        assert_eq!(indexes(), (1, 1), "the index and its copy");
        tear(0);
        let (drop, rebuild) = hint.split_once("; ").expect("two");
        dblink_exec("torn", drop);
        assert_eq!(indexes(), (1, 0), "the copy, dropped");
        dblink_exec("torn", rebuild);
        assert_eq!(indexes(), (1, 0), "the index, rebuilt");
        dblink_exec("torn", &format_sql("DROP INDEX %I", &[&index]));
        // A copy whose index is gone is rebuilt itself.
        tear(3);
        let hint = refused(&format_sql(
            "CREATE INDEX CONCURRENTLY %I ON cic_torn USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, n_lists = 8, seed = 6)",
            &[&copy],
        ));
        assert_eq!(
            hint,
            format_sql(
                "REINDEX INDEX CONCURRENTLY public.%I",
                &[&copy],
            )
        );
        dblink_exec("torn", &format_sql("DROP INDEX %I", &[&copy]));
    }
    Spi::run("SELECT dblink_disconnect('torn')").expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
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
        r#"
            CREATE SCHEMA "Re Pack";

            SET search_path = "Re Pack", public
        "#,
    );
    unit_table("repacked", 16, 1_000);
    // The first one's name begins the second's, as default names do.
    run_sql(
        r#"
            INSERT INTO repacked
            SELECT
                5000,
                array_fill(1e-9::REAL, ARRAY[16])::VECTOR(16);

            CREATE INDEX repacked_idx ON repacked
                USING cubelet (embedding vector_cosine_ops);

            CREATE INDEX repacked_idx1 ON repacked
                USING cubelet (embedding vector_cosine_ops)
        "#,
    );
    let oid = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'repacked'::REGCLASS::OID",
    )
    .expect("the table's oid")
    .unwrap()
    .to_u32();
    let transient = format!("pg_temp_{oid}");
    let copy_table = |table: &str| {
        run_fmt(
            r#"
                CREATE TABLE %I AS TABLE repacked;

                ALTER TABLE %I ADD PRIMARY KEY (id)
            "#,
            &[&table, &table],
        )
    };
    // 400 of its 1,001 rows live: not calibrated, and its hint ends
    // with the REINDEX.
    let few_live = |table: &str| {
        run_fmt(
            r#"
                DELETE FROM %I
                WHERE
                    id > 400
            "#,
            &[&table],
        )
    };
    let reindex = |index: &str| {
        format_sql(
            "REINDEX INDEX CONCURRENTLY %I.%I",
            &[&"Re Pack", &index],
        )
    };
    // Eight lists: calibration's one level of eight probes them
    // all, the torn one too. The seed keeps the runs alike.
    let copy_index = |index: &str, table: &str| {
        format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_cosine_ops) WITH (small_n_threshold = 100, \
             n_lists = 8, seed = 6)",
            &[&index, &table],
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
        tear_list_page(3, 0);
        let error = sql_error(&copy_index(&copy, &transient));
        crate::engine::build::TEST_PAGE_ENTRIES.set(None);
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        assert_eq!(
            error.hint.as_deref(),
            Some("run the failed statement again")
        );
    }
    run_fmt("DROP TABLE %I", &[&transient]);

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
            hint.ends_with(&format_sql(
                "VACUUM %I.repacked; %s",
                &[&"Re Pack", &reindex(index)],
            )),
            "{hint}"
        );
    }
    run_fmt("DROP TABLE %I", &[&transient]);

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
    run_fmt("DROP TABLE %I", &[&transient]);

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
        run_fmt("DROP TABLE %I", &[&table]);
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
            &format_sql(
                r#"
                    CREATE INDEX %I ON cic_sched
                        USING cubelet (embedding %I) WITH
                        (small_n_threshold = 100);

                    DO $d$ BEGIN PERFORM
                        cubelet.schedule_maintenance(%L,
                        3); END $d$
                "#,
                &[&index, &opclass, &index],
            ),
        );
    }
    let scheduled = |index: &str| {
        dblink_i64(
            &conninfo,
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid = %L::REGCLASS
                        AND debt_threshold = 3
                "#,
                &[&index],
            ),
        )
    };
    let rows = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
            "#,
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
    // Its HINT schedules the rebuilt index at the same threshold.
    assert!(
        notices.iter().any(|n| n.contains(
            "Schedule the rebuilt index again: SELECT \
             cubelet.schedule_maintenance('public.cic_sched_cos', \
             '3')"
        )),
        "{notices:?}"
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
    Spi::get_one_with_args::<Vec<String>>(
        "SELECT coalesce(array_agg(t ORDER BY t), '{}') FROM \
         (SELECT unnest(tids) AS t FROM \
         cubelet._debug_list_pages($1::REGCLASS)) l",
        &[index.into()],
    )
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
        Spi::run(&format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT,
                    embedding VECTOR(8)
                );

                CREATE INDEX %I ON %I
                    USING cubelet (embedding %I)
            "#,
            &[&table, &index, &table, &opclass],
        ))
        .expect("an empty flat index");
        let meta = index_meta(&index);
        assert!(meta.is_flat() && meta.n_lists == 1, "{opclass}");
        Spi::run(&format_sql(
            r#"
                INSERT INTO %I
                SELECT
                    g,
                    (
                    SELECT ARRAY_AGG(sin(g + i)::REAL)
                    FROM GENERATE_SERIES(1, 8) AS i
                )::VECTOR(8)
                FROM GENERATE_SERIES(1, 5) AS g
            "#,
            &[&table],
        ))
        .expect("insert");
        let heap_tids = |filter: &str| {
            Spi::get_one::<Vec<String>>(&format_sql(
                "SELECT array_agg(ctid::TEXT ORDER BY ctid::TEXT) \
                 FROM %I %s",
                &[&table, &filter],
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

/// At twice `small_n_threshold` an insert into a flat index warns
/// to REINDEX, and at each doubling (20 and 40 rows here, not 30).
#[pg_test]
fn a_growing_flat_index_warns_to_reindex() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE flat_grow (
                id BIGINT,
                embedding VECTOR(8)
            );

            CREATE INDEX flat_grow_idx ON flat_grow
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 10)
        "#,
    )
    .expect("an empty flat index");
    let (_, warnings) = capture_hinted(|| {
        Spi::run(
            r#"
                INSERT INTO flat_grow
                SELECT
                    g,
                    array_fill(g::REAL, ARRAY[8])::VECTOR(8)
                FROM GENERATE_SERIES(1, 45) AS g
            "#,
        )
        .expect("insert");
    });
    let flat: Vec<_> = warnings
        .iter()
        .filter(|m| m.contains("bootstrapped as a flat"))
        .collect();
    assert_eq!(flat.len(), 2, "{warnings:?}");
    // What stops the worker's rebuild, and what to do without it.
    for said in ["cubelet.auto_maintain", "REINDEX INDEX"] {
        assert!(flat[0].contains(said), "{warnings:?}");
    }

    // No promise of a rebuild that does not come: at 80, 160 and
    // 320 rows.
    for (from, to, setting) in [
        (46, 80, "SET cubelet.auto_rebuild_at = ''"),
        (81, 160, "SET cubelet.auto_rebuild_at = '79'"),
        (
            161,
            320,
            "RESET cubelet.auto_rebuild_at; SET \
             cubelet.auto_maintain = off",
        ),
    ] {
        run_sql(setting);
        let (_, warnings) = capture_hinted(|| {
            Spi::run_with_args(
                r#"
                    INSERT INTO flat_grow
                    SELECT
                        g,
                        array_fill(g::REAL, ARRAY[8])::VECTOR(8)
                    FROM GENERATE_SERIES($1, $2) AS g
                "#,
                &[from.into(), to.into()],
            )
            .expect("insert more");
        });
        assert_eq!(warnings.len(), 1, "{setting}: {warnings:?}");
        assert!(
            warnings[0].contains("REINDEX INDEX")
                && !warnings[0].contains("worker"),
            "{setting}: {warnings:?}"
        );
    }
}

/// The warning goes by the rows built plus those inserted: 3 and
/// 5 make twice a threshold of 4, 3 and 13 four times.
#[pg_test]
fn a_flat_index_built_from_rows_warns_by_their_sum() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE flat_sum (
                id BIGINT,
                embedding VECTOR(8)
            );

            INSERT INTO flat_sum
            SELECT
                g,
                array_fill(g::REAL, ARRAY[8])::VECTOR(8)
            FROM GENERATE_SERIES(1, 3) AS g;

            CREATE INDEX flat_sum_idx ON flat_sum
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 4)
        "#,
    )
    .expect("a flat index of 3 rows");
    let warnings_of = |from: i32, to: i32| {
        let (_, warnings) = capture_level(pg_sys::WARNING, || {
            Spi::run_with_args(
                r#"
                    INSERT INTO flat_sum
                    SELECT
                        g,
                        array_fill(g::REAL, ARRAY[8])::VECTOR(8)
                    FROM GENERATE_SERIES($1, $2) AS g
                "#,
                &[from.into(), to.into()],
            )
            .expect("insert");
        });

        warnings
            .iter()
            .filter(|m| m.contains("bootstrapped as a flat"))
            .count()
    };
    assert_eq!(warnings_of(4, 7), 0, "7 rows");
    assert_eq!(warnings_of(8, 8), 1, "8 rows");

    assert_eq!(warnings_of(9, 15), 0, "15 rows");
    assert_eq!(warnings_of(16, 16), 1, "16 rows");
    assert_eq!(listed_tids("flat_sum_idx").len(), 16);
}

/// A metapage without lists is refused as corrupt, and so is a
/// directory without a list to insert into.
#[pg_test]
fn an_index_without_lists_is_refused() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE ivf_nolists (
                id BIGINT,
                embedding VECTOR(8)
            );

            INSERT INTO ivf_nolists
            SELECT
                g,
                (
                SELECT ARRAY_AGG(sin(g + i)::REAL)
                FROM GENERATE_SERIES(1, 8) AS i
            )::VECTOR(8)
            FROM GENERATE_SERIES(1, 300) AS g;

            CREATE INDEX ivf_nolists_idx ON ivf_nolists
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100)
        "#,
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
        r#"
            INSERT INTO ivf_nolists
            VALUES
                (301, array_fill(1::REAL, ARRAY[8])::VECTOR(8))
        "#,
    );
    assert!(error.message.contains("n_lists is 0"), "{error:?}");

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
        r#"
            INSERT INTO ivf_nolists
            VALUES
                (302, array_fill(1::REAL, ARRAY[8])::VECTOR(8))
        "#,
    );
    assert!(
        error.message.contains("no list has a head page"),
        "{error:?}"
    );
    assert_ne!(error.sqlstate, "XX000", "{error:?}");
}

/// A scratch database with `ric_idx`, a cubelet index on a
/// 1,000-row table `ric` that took 200 more rows and is due by its
/// debt, and the worker's maintenance on; returns the conninfo and
/// the index oid. The table's owner, `<db>_owner`, is
/// no superuser: the worker rebuilds as that role.
fn drifted_schedule(db: &str) -> (String, i64) {
    drifted_schedule_in(concurrent_db(db), db)
}

/// [`drifted_schedule`] in the new database `db`, by its conninfo.
fn drifted_schedule_in(
    conninfo: String,
    db: &str,
) -> (String, i64) {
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
         cubelet.schedule_maintenance('ric_idx'); END $d$",
    );
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = on",
            &[&db],
        ),
    );
    let here = dblink_conninfo();
    let owner = format!("{db}_owner");
    dblink_exec(
        &here,
        &format_sql("DROP ROLE IF EXISTS %I", &[&owner]),
    );
    dblink_exec(&here, &format_sql("CREATE ROLE %I", &[&owner]));
    dblink_exec(
        &conninfo,
        &format_sql("ALTER TABLE ric OWNER TO %I", &[&owner]),
    );
    let oid =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");

    (conninfo, oid)
}

/// Drops the scratch database `db` and its owner role.
fn drop_scratch(db: &str) {
    let here = dblink_conninfo();
    dblink_exec(
        &here,
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
    dblink_exec(
        &here,
        &format_sql("DROP ROLE %I", &[&format!("{db}_owner")]),
    );
}

/// The one schedule's row, keyed to `ric_idx` with the rebuild
/// recorded: 1, or 0.
fn rebuilt_schedule(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
            WHERE
                index_relid = 'ric_idx'::REGCLASS
                AND attempts = 0
                AND last_maintained_at IS NOT NULL
        "#,
    )
}

/// The worker round of `db`, started; its pid.
fn start_round(db: &str) -> (crate::worker::WorkerHandle, i32) {
    start_rounds(db, 1)
}

/// `rounds` of one worker of `db`, a moment apart.
fn start_rounds(
    db: &str,
    rounds: usize,
) -> (crate::worker::WorkerHandle, i32) {
    let dboid = Spi::get_one_with_args::<pg_sys::Oid>(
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
    let worker = crate::worker::start_test_rounds(dboid, rounds);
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
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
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

/// In a database that is not UTF-8, an index whose name is not ASCII
/// is rebuilt, its dead copy dropped, and an outgrown flat one
/// scheduled.
#[pg_test]
fn the_worker_takes_a_name_that_is_not_utf_8() {
    let db = "cubelet_worker_latin1";
    let (conninfo, before) = drifted_schedule_in(latin1_db(db), db);
    invalid_index(&conninfo, "ric_é_ccnew", RIC_IDX);
    concurrent_table(&conninfo, "grown", 50);
    dblink_exec(
        &conninfo,
        r#"
            ALTER INDEX ric_idx RENAME TO ric_é;

            CREATE INDEX grown_é ON grown
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100)
        "#,
    );
    for batch in 0..3 {
        dblink_exec(&conninfo, &insert_batch_sql("grown", 50, batch));
    }
    dblink_exec(&conninfo, "ANALYZE grown");
    a_round(db);

    let rebuilt = |index: &str| rebuilt_index(&conninfo, index);
    assert_ne!(
        dblink_i64(&conninfo, "SELECT 'ric_é'::REGCLASS::OID"),
        before,
        "rebuilt as a copy"
    );
    assert_eq!(rebuilt("ric_é"), 1, "and recorded");
    assert_eq!(invalid_indexes(&conninfo), 0, "the dead copy");
    assert_eq!(rebuilt("grown_é"), 1, "the flat one");
    drop_scratch(db);
}

/// Nor does an error message that is not ASCII end the worker there:
/// it is recorded, and `maintenance_status` shows it.
#[pg_test]
fn the_worker_records_an_error_that_is_not_utf_8() {
    let db = "cubelet_worker_latin1_error";
    let (conninfo, _) = drifted_schedule_in(latin1_db(db), db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE FUNCTION refuse() RETURNS EVENT_TRIGGER
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                RAISE EXCEPTION 'refusé';
            END
            $f$;

            CREATE EVENT TRIGGER refuse_reindex ON ddl_command_start
                WHEN TAG IN ('REINDEX')
                EXECUTE FUNCTION refuse()
        "#,
    );
    for (n, concurrently) in [(1, "on"), (2, "off")] {
        dblink_exec(
            &conninfo,
            &format_sql(
                "ALTER DATABASE %I SET cubelet.maintain_concurrently \
                 = %L",
                &[&db, &concurrently],
            ),
        );
        a_round(db);
        let shown = dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                FROM cubelet.maintenance_status()
                WHERE
                    last_error LIKE 'refus%'
            "#,
        );
        assert_eq!(shown, 1, "{concurrently}");
        assert_eq!(
            scheduled_where(
                &conninfo,
                &format_sql("attempts = %L", &[&n]),
            ),
            1,
            "{concurrently}"
        );
    }
    drop_scratch(db);
}

/// The worker schedules a flat index that inserts grew to twice its
/// `small_n_threshold` and rebuilds it concurrently into lists.
#[pg_test]
fn the_worker_rebuilds_an_outgrown_flat_index_concurrently() {
    let db = "cubelet_worker_flat";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "grown", 50);
    dblink_exec(
        &conninfo,
        "CREATE INDEX grown_idx ON grown USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..3 {
        dblink_exec(&conninfo, &insert_batch_sql("grown", 50, batch));
    }
    // The statistics the worker goes by.
    dblink_exec(&conninfo, "ANALYZE grown");
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = on",
            &[&db],
        ),
    );
    let oid =
        || dblink_i64(&conninfo, "SELECT 'grown_idx'::REGCLASS::OID");
    // A flat index reports no probe count.
    let lists = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(nprobe)
                FROM cubelet.index_calibration('grown_idx')
            "#,
        )
    };
    let before = oid();
    assert_eq!(lists(), 0, "200 rows under a threshold of 100");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(oid(), before, "rebuilt as a copy: concurrently");
    assert_eq!(lists(), 1);
    assert_eq!(
        dblink_i64(
            &conninfo,
            "SELECT count(*) FROM cubelet.index_maintenance WHERE \
             index_relid = 'grown_idx'::REGCLASS AND attempts = 0 \
             AND last_maintained_at IS NOT NULL",
        ),
        1,
        "scheduled, and the schedule moved to the copy"
    );
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A round does not wait for an index it cannot lock: it rebuilds
/// the other outgrown flat index, and the locked one once that is
/// free.
#[pg_test]
fn the_worker_passes_over_a_locked_outgrown_flat_index() {
    let db = "cubelet_worker_flat_locked";
    let conninfo = concurrent_db(db);
    for table in ["held", "free"] {
        concurrent_table(&conninfo, table, 50);
        dblink_exec(
            &conninfo,
            &format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100)",
                &[&format!("{table}_idx"), &table],
            ),
        );
        for batch in 0..3 {
            dblink_exec(
                &conninfo,
                &insert_batch_sql(table, 50, batch),
            );
        }
        // The statistics the worker goes by.
        dblink_exec(&conninfo, &format_sql("ANALYZE %I", &[&table]));
    }
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = on",
            &[&db],
        ),
    );
    let oid = |index: &str| {
        dblink_i64(
            &conninfo,
            &format_sql("SELECT %L::REGCLASS::OID", &[&index]),
        )
    };
    let scheduled = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
            "#,
        )
    };
    // Counts a row once the backend, its `%L`, is gone: a round
    // that waited for the lock would never end.
    let gone = "SELECT count(*) FROM (SELECT 1 WHERE NOT EXISTS \
                (SELECT FROM pg_stat_activity WHERE pid = %L)) AS \
                gone";
    let (held, free) = (oid("held_idx"), oid("free_idx"));
    // Its AccessExclusiveLock on the index, to be given back.
    hold(&conninfo, &["BEGIN", "DROP INDEX held_idx"]);

    let (worker, pid) = start_round(db);
    wait_until(&conninfo, gone, &[&pid]);
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(oid("free_idx"), free, "rebuilt");
    assert_eq!(oid("held_idx"), held, "passed over");
    assert_eq!(scheduled(), 1, "only the free one");

    Spi::run(
        r#"
            SELECT
                dblink_exec('ric_hold', 'ROLLBACK'),
                dblink_disconnect('ric_hold')
        "#,
    )
    .expect("release the holder");
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, gone, &[&pid]);
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(oid("held_idx"), held, "rebuilt once free");
    assert_eq!(scheduled(), 2);
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A plain REINDEX's round does not rebuild a flat index it finds
/// locked: the statement that holds it may be the `ALTER INDEX`
/// that keeps it flat, which a rebuild after a wait would miss. The
/// next round sees it.
#[pg_test]
fn the_worker_rebuilds_no_flat_index_it_found_locked() {
    let db = "cubelet_worker_flat_altered";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "kept", 50);
    dblink_exec(
        &conninfo,
        "CREATE INDEX kept_idx ON kept USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..3 {
        dblink_exec(&conninfo, &insert_batch_sql("kept", 50, batch));
    }
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                ANALYZE kept;

                DO $d$ BEGIN PERFORM
                    cubelet.schedule_maintenance('kept_idx'); END $d$;

                ALTER DATABASE %I SET cubelet.auto_maintain = on;

                ALTER DATABASE %I SET cubelet.maintain_concurrently
                    = off
            "#,
            &[&db, &db],
        ),
    );
    let file = || {
        dblink_i64(
            &conninfo,
            "SELECT pg_relation_filenode('kept_idx')::BIGINT",
        )
    };
    let before = file();
    hold(
        &conninfo,
        &[
            "BEGIN",
            "ALTER INDEX kept_idx SET (small_n_threshold = 1000)",
        ],
    );

    let checked = |was_checked: &str| {
        scheduled_where(
            &conninfo,
            &format_sql(
                "attempts = 0 AND last_maintained_at IS NULL AND \
                 (last_checked_at IS NOT NULL) = %L::BOOLEAN",
                &[&was_checked],
            ),
        )
    };
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    release();
    assert!(ended, "the round waited for the index");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(file(), before, "not rebuilt");
    assert_eq!(checked("false"), 1, "passed over");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(file(), before, "kept flat");
    assert_eq!(checked("true"), 1, "then checked");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// The insert that warns, and no other, asks the launcher for a
/// round in its database, where a round would schedule the index:
/// not without statistics, for a temporary index, with
/// `cubelet.auto_maintain` off or where the round only warns.
#[pg_test]
fn an_insert_that_warns_asks_for_a_round() {
    let db = "cubelet_worker_woken";
    let conninfo = concurrent_db(db);
    let dboid = Spi::get_one_with_args::<pg_sys::Oid>(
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
    let asked = || crate::worker::wake::wanted(dboid);
    let index = |table: &str| {
        format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100)",
            &[&format!("{table}_idx"), &table],
        )
    };
    let rows = |table: &str, from: i64, to: i64| {
        format_sql(
            r#"
                INSERT INTO %I
                SELECT
                    g,
                    (
                    SELECT ARRAY_AGG(cos(g * 0.11 + i)::REAL)
                    FROM GENERATE_SERIES(1, 16) AS i
                )::VECTOR(16)
                FROM GENERATE_SERIES(%L::INTEGER, %L::INTEGER) AS g
            "#,
            &[&table, &from, &to],
        )
    };

    // Without autovacuum the statistics are this test's to make.
    dblink_exec(
        &conninfo,
        &format_sql(
            "CREATE TABLE woken (id BIGINT, embedding VECTOR(16)) \
             WITH (autovacuum_enabled = off); %s; %s",
            &[&index("woken"), &rows("woken", 1, 200)],
        ),
    );
    assert!(!asked(), "200 rows of a table never analyzed");

    dblink_exec(
        &conninfo,
        &format_sql(
            "CREATE TEMP TABLE woken_temp (id BIGINT, embedding \
             VECTOR(16)); %s; %s; ANALYZE woken_temp; %s",
            &[
                &index("woken_temp"),
                &rows("woken_temp", 1, 150),
                &rows("woken_temp", 151, 200),
            ],
        ),
    );
    assert!(!asked(), "a temporary index");

    dblink_exec(
        &conninfo,
        &format_sql(
            "ANALYZE woken; SET cubelet.auto_maintain = off; %s",
            &[&rows("woken", 201, 400)],
        ),
    );
    assert!(!asked(), "cubelet.auto_maintain is off");

    dblink_exec(
        &conninfo,
        &format_sql(
            "SET cubelet.auto_rebuild_at = ''; %s",
            &[&rows("woken", 401, 800)],
        ),
    );
    assert!(!asked(), "cubelet.auto_rebuild_at is empty");

    dblink_exec(&conninfo, &rows("woken", 801, 1_599));
    assert!(!asked(), "1,599 rows: no warning");
    dblink_exec(&conninfo, &rows("woken", 1_600, 1_600));
    assert!(asked(), "its 1,600th row, 200 of them analyzed");

    crate::worker::wake::take(|_| false);
    dblink_exec(&conninfo, &rows("woken", 1_601, 1_601));
    assert!(!asked(), "1,601 rows: no warning");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// Opens a transaction on `ric_hold`, a connection to `conninfo`,
/// that runs `sql`: what holds the worker's rebuild.
fn hold(
    conninfo: &str,
    sql: &[&str],
) {
    Spi::run_with_args(
        "SELECT dblink_connect('ric_hold', $1)",
        &[conninfo.into()],
    )
    .expect("connect the holder");

    for sql in sql {
        Spi::run_with_args(
            "SELECT dblink_exec('ric_hold', $1)",
            &[(*sql).into()],
        )
        .expect("the holder's transaction");
    }
}

/// Ends [`hold`]'s transaction and connection.
fn release() {
    Spi::run(
        r#"
            SELECT
                dblink_exec('ric_hold', 'COMMIT'),
                dblink_disconnect('ric_hold')
        "#,
    )
    .expect("release the holder");
}

/// [`hold`]'s snapshot, which holds a concurrent rebuild in its
/// last wait, its copy built.
const OLD_SNAPSHOT: [&str; 2] = [
    "BEGIN ISOLATION LEVEL REPEATABLE READ",
    "DO $d$ BEGIN PERFORM 1; END $d$",
];

/// Polls `count`, a query run through `conninfo` with its `%L`
/// `pid`, until it counts a row.
fn wait_until(
    conninfo: &str,
    count: &'static str,
    args: &[&dyn Display],
) {
    let count = format_sql(count, args);
    // Each poll connects, so the time is limited and not the polls.
    let start = std::time::Instant::now();
    while start.elapsed().as_secs() < 60 {
        if dblink_i64(conninfo, &count) > 0 {
            return;
        }
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    panic!("never true: {count}");
}

/// Counts a row while backend `%L` waits out [`OLD_SNAPSHOT`].
const WAITING_FOR_SNAPSHOTS: &str = "SELECT count(*) FROM \
     pg_stat_progress_create_index WHERE pid = %L AND phase = \
     'waiting for old snapshots'";

/// Counts the locks backend `%L` waits for.
const WAITING_FOR_A_LOCK: &str = r#"
    SELECT COUNT(*)
    FROM pg_locks
    WHERE
        pid = %L
        AND NOT granted
"#;

/// Counts a row once index `%L` was checked.
const CHECKED: &str = r#"
    SELECT COUNT(*)
    FROM cubelet.index_maintenance
    WHERE
        last_checked_at IS NOT NULL
        AND index_relid = %L::REGCLASS
"#;

/// Counts a row once the rebuild of index `%L` is recorded.
const RECORDED: &str = r#"
    SELECT COUNT(*)
    FROM cubelet.index_maintenance
    WHERE
        last_maintained_at IS NOT NULL
        AND index_relid::OID = TO_REGCLASS(%L)
"#;

/// Counts a row once relation `%L` is dropped.
const DROPPED: &str = r#"
    SELECT COUNT(*)
    FROM (
        SELECT 1
        WHERE
            NOT EXISTS (
                    SELECT 1
                    FROM pg_class
                    WHERE
                        oid = %L
                )
    ) AS dropped
"#;

/// A worker round of `db` whose rebuild fails: an older snapshot
/// holds it in its last wait, its copy built, until it is cancelled
/// there.
fn fail_a_round(
    db: &str,
    conninfo: &str,
) {
    hold(conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    release();
    worker.wait_for_shutdown().expect("the round ended");
}

/// Terminates `worker`, backend `pid`; whether it exits within
/// 30 s.
fn terminated_promptly(
    worker: &crate::worker::WorkerHandle,
    pid: i32,
) -> bool {
    Spi::run_with_args(
        "SELECT pg_terminate_backend($1)",
        &[pid.into()],
    )
    .expect("terminate the worker");

    ends_within_30s(worker)
}

/// Whether `worker` exits within 30 s.
fn ends_within_30s(worker: &crate::worker::WorkerHandle) -> bool {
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
        r#"
            SELECT COUNT(*)
            FROM pg_index
            WHERE
                indrelid = 'ric'::REGCLASS
                AND NOT indisvalid
        "#,
    )
}

#[pg_test]
fn sigterm_ends_a_concurrent_rebuild_and_a_round_drops_its_copy() {
    let db = "cubelet_worker_ric_term";
    let (conninfo, before) = drifted_schedule(db);
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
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
        &format_sql(
            "ALTER DATABASE %I SET cubelet.maintain_concurrently = \
             off",
            &[&db],
        ),
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ROW EXCLUSIVE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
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
        "nothing recorded: the check's transaction aborted"
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "the next rebuilt");
    drop_scratch(db);
}

/// A round of `db` whose worker is terminated in the rebuild of
/// `ric_idx`, as if the rebuild had taken it down.
fn cut_a_rebuild_off(
    db: &str,
    conninfo: &str,
    concurrently: bool,
) {
    let (holds, waits) = if concurrently {
        (OLD_SNAPSHOT, WAITING_FOR_SNAPSHOTS)
    } else {
        (
            ["BEGIN", "LOCK TABLE ric IN ROW EXCLUSIVE MODE"],
            WAITING_FOR_A_LOCK,
        )
    };
    hold(conninfo, &holds);
    let (worker, pid) = start_round(db);
    wait_until(conninfo, waits, &[&pid]);
    let exited = terminated_promptly(&worker, pid);
    release();
    assert!(exited, "the rebuild outlived a SIGTERM");
    worker.wait_for_shutdown().expect("the round ended");
}

/// A rebuild that takes its worker or the server down records
/// nothing itself: the next round counts it. One is tried again at
/// once, two in a row wait, so it cannot crash the server in every
/// round.
fn a_rebuild_cut_off_twice_waits(
    db: &str,
    concurrently: bool,
) {
    let (conninfo, old_oid) = drifted_schedule(db);
    if !concurrently {
        dblink_exec(
            &conninfo,
            &format_sql(
                "ALTER DATABASE %I SET \
                 cubelet.maintain_concurrently = off",
                &[&db],
            ),
        );
    }
    let schedules =
        |condition: &str| scheduled_where(&conninfo, condition);
    let round = || {
        let (worker, _) = start_round(db);
        worker.wait_for_shutdown().expect("the round ended");
    };
    cut_a_rebuild_off(db, &conninfo, concurrently);
    assert_eq!(
        schedules("attempts = 0 AND rebuild_name = 'ric_idx'"),
        1,
        "noted, not counted yet"
    );
    cut_a_rebuild_off(db, &conninfo, concurrently);
    assert_eq!(
        schedules(
            "attempts = 1 AND retry_after IS NULL AND last_error \
             LIKE '%cut off%'"
        ),
        1,
        "the first counted, and tried again at once"
    );

    round();
    assert_eq!(
        schedules(
            "attempts = 2 AND rebuild_name IS NULL AND retry_after \
             > NOW() + INTERVAL '15 minutes'"
        ),
        1,
        "the second waits"
    );
    let filenode_sql =
        "SELECT pg_relation_filenode('ric_idx')::BIGINT";
    let old_filenode = dblink_i64(&conninfo, filenode_sql);
    let oid_sql = "SELECT 'ric_idx'::REGCLASS::OID";
    assert_eq!(
        dblink_i64(&conninfo, oid_sql),
        old_oid,
        "not rebuilt"
    );

    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                retry_after = NULL
        "#,
    );
    round();
    assert_ne!(
        dblink_i64(&conninfo, filenode_sql),
        old_filenode,
        "rebuilt after"
    );
    assert_eq!(rebuilt_schedule(&conninfo), 1, "and recorded");
    assert_eq!(schedules("rebuild_name IS NULL"), 1, "no note left");
    drop_scratch(db);
}

#[pg_test]
fn a_concurrent_rebuild_cut_off_twice_waits() {
    a_rebuild_cut_off_twice_waits("cubelet_worker_cut_ric", true);
}

#[pg_test]
fn a_plain_rebuild_cut_off_twice_waits() {
    a_rebuild_cut_off_twice_waits("cubelet_worker_cut_ri", false);
}

/// A plain rebuild that is noted and then passed over, as its table
/// is locked by then, was not cut off: its note goes, and the next
/// round counts no failure.
#[pg_test]
fn a_plain_rebuild_passed_over_is_not_cut_off() {
    let db = "cubelet_worker_passed";
    let (conninfo, before) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.maintain_concurrently = \
             off",
            &[&db],
        ),
    );
    // The note itself has another session, the worker's own by
    // `dblink`, lock the table until the worker exits.
    dblink_exec(&conninfo, "CREATE EXTENSION dblink");
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                CREATE FUNCTION public.lock_ric()
                    RETURNS TRIGGER
                    LANGUAGE plpgsql
                AS $f$
                BEGIN
                    PERFORM public.dblink_connect('locker', %L);
                    PERFORM public.dblink_exec('locker', 'BEGIN');
                    PERFORM public.dblink_exec('locker',
                        'LOCK TABLE public.ric IN ACCESS EXCLUSIVE'
                        ' MODE');
                    RETURN NEW;
                END;
                $f$
            "#,
            &[&conninfo],
        ),
    );
    dblink_exec(
        &conninfo,
        r#"
            CREATE TRIGGER lock_ric
                AFTER UPDATE OF rebuild_name
                ON cubelet.index_maintenance
                FOR EACH ROW
                WHEN (NEW.rebuild_name IS NOT NULL)
                EXECUTE FUNCTION public.lock_ric()
        "#,
    );
    let round = || {
        let (worker, _) = start_round(db);
        worker.wait_for_shutdown().expect("the round ended");
    };
    let file = "SELECT pg_relation_filenode('ric_idx')::BIGINT";
    let kept = dblink_i64(&conninfo, file);
    round();
    assert_eq!(dblink_i64(&conninfo, file), kept, "passed over");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "attempts = 0 AND rebuild_name IS NULL AND \
             last_error IS NULL AND last_maintained_at IS NULL"
        ),
        1,
        "neither a note nor a failure"
    );

    dblink_exec(
        &conninfo,
        "DROP TRIGGER lock_ric ON cubelet.index_maintenance",
    );
    round();
    assert_ne!(dblink_i64(&conninfo, file), kept, "then rebuilt");
    assert_eq!(rebuilt_schedule(&conninfo), 1);
    let oid = "SELECT 'ric_idx'::REGCLASS::OID";
    assert_eq!(dblink_i64(&conninfo, oid), before, "in place");
    drop_scratch(db);
}

/// [`drifted_schedule`] with a ledger not opened yet.
fn new_schedule(db: &str) -> String {
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                ledger_file = NULL,
                debt = 0,
                tested_inserted = NULL,
                tested_records = NULL
        "#,
    );

    conninfo
}

/// The schedules for which `filter` holds.
fn scheduled_where(
    conninfo: &str,
    filter: &str,
) -> i64 {
    dblink_i64(
        conninfo,
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
                WHERE
                    %s
            "#,
            &[&filter],
        ),
    )
}

/// A check that would wait for the table's lock (an open `ALTER
/// TABLE`) passes the index over, its failures so far still counted;
/// the next round checks it. `index_overread`, which holds the
/// index's lock by then, does not wait either.
#[pg_test]
fn a_round_passes_over_a_locked_table() {
    let db = "cubelet_worker_locked";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 3,
                last_error = 'earlier'
        "#,
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS EXCLUSIVE MODE"],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    // Waiting would be 55P03 too, but another message.
    let limited = format!("{conninfo} options='-c lock_timeout=10s'");
    let error = error_of(|| {
        dblink_i64(
            &limited,
            r#"
                SELECT records
                FROM cubelet.index_overread('ric_idx')
            "#,
        );
    });
    release();
    assert!(ended, "the round waited for the table");
    assert_sql_error(&error, "55P03", &["is locked"]);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "attempts = 3 AND last_error = 'earlier' \
             AND last_checked_at IS NULL AND ledger_file IS NULL"
        ),
        1,
        "passed over"
    );

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "attempts = 0 AND last_error IS NULL AND ledger_file IS \
             NOT NULL"
        ),
        1,
        "then checked"
    );
    drop_scratch(db);
}

/// [`new_schedule`], and a second one, of a later index `zzz_idx`.
fn two_schedules(db: &str) -> String {
    let conninfo = new_schedule(db);
    concurrent_table(&conninfo, "zzz", 1_000);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX zzz_idx ON zzz
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('zzz_idx');
            END $d$
        "#,
    );

    conninfo
}

/// [`two_schedules`], both due for a plain REINDEX, and a writer on
/// the table of one, `held`, for which that waits.
fn hold_a_rebuild(
    db: &str,
    held: &str,
) -> (String, crate::worker::WorkerHandle, i32) {
    let conninfo = two_schedules(db);
    for index in ["ric_idx", "zzz_idx"] {
        dblink_exec(&conninfo, &owe_sql(index));
    }
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.maintain_concurrently = \
             off",
            &[&db],
        ),
    );
    hold(
        &conninfo,
        &[
            "BEGIN",
            &format_sql(
                "LOCK TABLE %I IN ROW EXCLUSIVE MODE",
                &[&held],
            ),
        ],
    );
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);

    (conninfo, worker, pid)
}

/// The schedules of `index` that a rebuild was recorded for.
fn rebuilt_index(
    conninfo: &str,
    index: &str,
) -> i64 {
    scheduled_where(
        conninfo,
        &format_sql(
            "index_relid = %L::REGCLASS AND last_maintained_at IS \
             NOT NULL",
            &[&index],
        ),
    )
}

/// Each check commits by itself: while the second waits, what the
/// first recorded is there for all to see, and its locks are gone.
#[pg_test]
fn a_round_commits_each_check() {
    let db = "cubelet_worker_commits";
    let (conninfo, worker, pid) = hold_a_rebuild(db, "zzz");
    let recorded = rebuilt_index(&conninfo, "ric_idx");
    // Nor is the schedule of the one that waits locked:
    // `schedule_maintenance` could deadlock with its REINDEX.
    let free = dblink_i64(
        &conninfo,
        r#"
            WITH free AS (
                SELECT 1
                FROM cubelet.index_maintenance
                WHERE
                    index_relid = 'zzz_idx'::REGCLASS
                FOR UPDATE SKIP LOCKED
            )

            SELECT COUNT(*)
            FROM free
        "#,
    );
    let held = dblink_i64(
        &conninfo,
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM pg_locks
                WHERE
                    pid = %L
                    AND relation IN (
                        'ric'::REGCLASS, 'ric_idx'::REGCLASS
                    )
            "#,
            &[&pid],
        ),
    );
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!((recorded, held, free), (1, 0, 1));
    assert_eq!(rebuilt_index(&conninfo, "zzz_idx"), 1);
    drop_scratch(db);
}

/// The version guard is asked before each check: an extension
/// updated in mid-round is left alone from then on.
#[pg_test]
fn a_round_stops_at_another_version() {
    let db = "cubelet_worker_version";
    let (conninfo, worker, _) = hold_a_rebuild(db, "ric");
    dblink_exec(
        &conninfo,
        r#"
            UPDATE pg_extension
            SET
                extversion = '0.0.0'
            WHERE
                extname = 'pg_cubelet'
        "#,
    );
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        (
            rebuilt_index(&conninfo, "ric_idx"),
            rebuilt_index(&conninfo, "zzz_idx")
        ),
        (1, 0),
        "the check under way went on, the next did not"
    );
    drop_scratch(db);
}

/// Counts a row while backend `%L` naps in this database.
const NAPPING: &str = r#"
    SELECT COUNT(*)
    FROM pg_stat_activity
    WHERE
        pid = %L
        AND datname = CURRENT_DATABASE()
        AND wait_event_type = 'Extension'
"#;

/// A worker is ended for a `DROP DATABASE` of its database, without
/// `FORCE`, which it kept from running for as long as it napped.
#[pg_test]
fn a_worker_lets_its_database_be_dropped() {
    let db = "cubelet_worker_drop";
    let conninfo = concurrent_db(db);
    let (worker, pid) = start_rounds(db, 10_000);
    wait_until(&conninfo, NAPPING, &[&pid]);
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I", &[&db]),
    );
    worker.wait_for_shutdown().expect("the worker ended");
}

/// A `DROP EXTENSION` ends its worker at the next round. That it goes
/// without an ERROR, `scripts/docker-smoke.sh` checks in the log.
#[pg_test]
fn a_worker_exits_once_its_extension_is_dropped() {
    let db = "cubelet_worker_gone";
    let conninfo = concurrent_db(db);
    let (worker, pid) = start_rounds(db, 10_000);
    wait_until(&conninfo, NAPPING, &[&pid]);
    dblink_exec(&conninfo, "DROP EXTENSION pg_cubelet");
    assert!(ends_within_30s(&worker), "it goes on");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// The version guard is asked again after the concurrent rebuilds: an
/// extension updated during one has no dead copy dropped.
#[pg_test]
fn a_round_drops_no_copy_at_another_version() {
    let db = "cubelet_worker_late_version";
    let (conninfo, _) = drifted_schedule(db);
    let other =
        "(embedding vector_l2_ops) WITH (small_n_threshold = 200)";
    dblink_exec(
        &conninfo,
        &format_sql(
            "CREATE INDEX ric_two ON ric USING cubelet %s",
            &[&other],
        ),
    );
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_two'); END $d$",
    );
    invalid_index(&conninfo, "ric_two_ccnew", other);
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE pg_extension
            SET
                extversion = '0.0.0'
            WHERE
                extname = 'pg_cubelet'
        "#,
    );
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        existing(&conninfo, &["ric_two_ccnew"]),
        "ric_two_ccnew"
    );
    drop_scratch(db);
}

/// An open `schedule_maintenance`, of an index that has a schedule or
/// of an outgrown flat one that has none, holds up no other index:
/// the worker passes over what it holds.
#[pg_test]
fn an_open_schedule_holds_up_no_other_index() {
    let db = "cubelet_worker_open";
    let conninfo = two_schedules(db);
    concurrent_table(&conninfo, "flat", 50);
    dblink_exec(
        &conninfo,
        "CREATE INDEX flat_idx ON flat USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..4 {
        dblink_exec(&conninfo, &insert_batch_sql("flat", 50, batch));
    }
    dblink_exec(&conninfo, "ANALYZE flat");
    // Due: rebuilt, if it were checked.
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    hold(
        &conninfo,
        &[
            "BEGIN",
            "DO $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance('ric_idx'); PERFORM \
             cubelet.schedule_maintenance('flat_idx'); END $d$",
        ],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    let checked = |index: &str| {
        scheduled_where(
            &conninfo,
            &format_sql(
                "index_relid = %L::REGCLASS AND last_checked_at IS \
                 NOT NULL",
                &[&index],
            ),
        )
    };
    let during = (checked("ric_idx"), checked("zzz_idx"));
    release();
    assert!(ended, "the round waited for a schedule's row");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(during, (0, 1), "passed over, and the other checked");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(checked("ric_idx"), 1, "then checked");
    drop_scratch(db);
}

/// An index whose schedule was parked or opted out of rebuilds, or
/// whose owner rebuilt it, while the rebuilds before it ran, is
/// left out; and one whose schedule is held then.
#[pg_test]
fn a_rebuild_whose_reason_is_gone_is_left_out() {
    let db = "cubelet_worker_gone_reason";
    let conninfo = two_schedules(db);
    let file = || {
        dblink_i64(
            &conninfo,
            "SELECT pg_relation_filenode('zzz_idx')::BIGINT",
        )
    };
    for sql in [
        r#"
            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('zzz_idx',
                    'infinity');
            END $d$
        "#,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
            WHERE
                index_relid = 'zzz_idx'::REGCLASS
        "#,
        "REINDEX INDEX zzz_idx",
        "",
    ] {
        dblink_exec(
            &conninfo,
            "DO $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance('zzz_idx'); END $d$",
        );
        // Rounds go by oid, of which a rebuild gives a new one: this
        // one's is to be the later again.
        dblink_exec(&conninfo, "REINDEX INDEX CONCURRENTLY zzz_idx");
        for index in ["ric_idx", "zzz_idx"] {
            dblink_exec(&conninfo, &owe_sql(index));
        }
        // Holds the concurrent rebuild of the first in its last wait.
        hold(&conninfo, &OLD_SNAPSHOT);
        let (worker, pid) = start_round(db);
        wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
        if sql.is_empty() {
            open_schedule("zzz_idx", &conninfo);
        } else {
            dblink_exec(&conninfo, sql);
        }
        let before = file();
        release();
        let ended = ends_within_30s(&worker);
        if sql.is_empty() {
            close_schedule();
        }
        assert!(ended, "the round waited: {sql}");
        worker.wait_for_shutdown().expect("the round ended");
        assert_eq!(file(), before, "{sql}");
        assert_eq!(rebuilt_index(&conninfo, "zzz_idx"), 0, "{sql}");
    }
    assert_eq!(rebuilt_index(&conninfo, "ric_idx"), 1);
    drop_scratch(db);
}

/// The rebuild of an index that grew does not wait for its table's
/// lock (an open `ALTER TABLE`): the index is passed over, its
/// failures so far still counted.
#[pg_test]
fn a_grown_index_of_a_locked_table_is_passed_over() {
    let db = "cubelet_worker_grown_locked";
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 3,
                last_error = 'earlier'
        "#,
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS EXCLUSIVE MODE"],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    release();
    assert!(ended, "the round waited for the table");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "attempts = 3 AND last_error = 'earlier' AND \
             retry_after IS NULL AND last_checked_at IS NULL"
        ),
        1,
        "passed over"
    );

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(rebuilt_index(&conninfo, "ric_idx"), 1);
    drop_scratch(db);
}

/// The worker rebuilds an outgrown flat index whatever its
/// threshold.
#[pg_test]
fn the_worker_rebuilds_a_flat_index_at_an_infinite_threshold() {
    let db = "cubelet_worker_flat_never";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "grown", 50);
    dblink_exec(
        &conninfo,
        "CREATE INDEX grown_idx ON grown USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    for batch in 0..3 {
        dblink_exec(&conninfo, &insert_batch_sql("grown", 50, batch));
    }
    dblink_exec(
        &conninfo,
        r#"
            ANALYZE grown;

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('grown_idx',
                    'infinity');
            END $d$
        "#,
    );
    a_round(db);
    assert_eq!(rebuilt_index(&conninfo, "grown_idx"), 1);
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// Opens a transaction, on a connection of its own, that schedules
/// `index` and stays: [`close_schedule`] rolls it back.
fn open_schedule(
    index: &str,
    conninfo: &str,
) {
    Spi::run_with_args(
        "SELECT dblink_connect('ric_schedule', $1)",
        &[conninfo.into()],
    )
    .expect("connect the scheduler");
    for sql in [
        "BEGIN".to_string(),
        format_sql(
            "DO $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance(%L); END $d$",
            &[&index],
        ),
    ] {
        Spi::run_with_args(
            "SELECT dblink_exec('ric_schedule', $1)",
            &[sql.into()],
        )
        .expect("open a schedule");
    }
}

fn close_schedule() {
    Spi::run(
        r#"
            SELECT
                dblink_exec('ric_schedule', 'ROLLBACK'),
                dblink_disconnect('ric_schedule')
        "#,
    )
    .expect("close the schedule");
}

/// A schedule opened while its index is rebuilt: the worker neither
/// waits for it nor loses it, though the rebuild dropped the index it
/// is on. A later worker moves and records it once it can.
#[pg_test]
fn a_schedule_opened_during_the_rebuild_is_settled_later() {
    let db = "cubelet_worker_unsettled";
    let conninfo = two_schedules(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let oid =
        || dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    let before = oid();
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_rounds(db, 4);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
    open_schedule("ric_idx", &conninfo);
    release();
    // Another index is checked meanwhile, again and again.
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                last_checked_at = NULL
            WHERE
                index_relid = 'zzz_idx'::REGCLASS
        "#,
    );
    wait_until(&conninfo, CHECKED, &[&"zzz_idx"]);
    let (rebuilt, recorded) =
        (oid(), rebuilt_index(&conninfo, "ric_idx"));
    worker.wait_for_shutdown().expect("the rounds ended");
    assert_eq!(all_schedules(&conninfo), 2, "none purged");
    close_schedule();
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next worker ended");
    assert_ne!(rebuilt, before, "rebuilt");
    assert_eq!(recorded, 0, "not recorded while it was held");
    assert_eq!(rebuilt_index(&conninfo, "ric_idx"), 1, "then moved");
    assert_eq!(all_schedules(&conninfo), 2, "none lost");
    drop_scratch(db);
}

/// A schedule held at its rebuild's end follows an index renamed
/// before it is free, by the same worker, and beside a session that
/// may be running a REINDEX for all it shows.
#[pg_test]
fn a_renamed_copy_gets_its_unsettled_schedule() {
    let db = "cubelet_worker_renamed";
    let conninfo = two_schedules(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_rounds(db, 600);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
    open_schedule("ric_idx", &conninfo);
    release();
    wait_until(&conninfo, DROPPED, &[&before]);
    dblink_exec(&conninfo, "ALTER INDEX ric_idx RENAME TO ric_new");
    hold(&conninfo, &["SET track_activities = off"]);
    assert_eq!(
        rebuilt_index(&conninfo, "ric_new"),
        0,
        "not recorded while it is held"
    );
    close_schedule();
    wait_until(&conninfo, RECORDED, &[&"ric_new"]);
    release();
    worker.terminate().wait_for_shutdown().expect("it ended");
    assert_eq!(all_schedules(&conninfo), 2, "none lost");
    drop_scratch(db);
}

/// An index that takes the due one's name while its rebuild waits is
/// not rebuilt in its place: the worker would run what the owner has
/// that index compute. The due one is rebuilt in a later round, by
/// its new name.
#[pg_test]
fn a_rebuild_passes_over_an_index_that_took_the_name() {
    swap_names_under_a_rebuild("cubelet_worker_swapped", false);
}

/// Nor for an invalid one.
#[pg_test]
fn a_rebuild_of_an_invalid_index_passes_over_its_namesake() {
    swap_names_under_a_rebuild("cubelet_worker_swapinv", true);
}

/// A connection `ric_swap` to `conninfo`, for [`swap`].
fn connect_swapper(conninfo: &str) {
    Spi::run_with_args(
        "SELECT dblink_connect('ric_swap', $1)",
        &[conninfo.into()],
    )
    .expect("connect the swapper");
}

fn swap(sql: &str) {
    Spi::run_with_args(
        "SELECT dblink_exec('ric_swap', $1)",
        &[sql.into()],
    )
    .expect("swap the names");
}

fn disconnect_swapper() {
    Spi::run("SELECT dblink_disconnect('ric_swap')")
        .expect("disconnect the swapper");
}

/// The file of `index`, which a rebuild replaces.
fn file_of(
    conninfo: &str,
    index: &str,
) -> i64 {
    dblink_i64(
        conninfo,
        &format_sql("SELECT pg_relation_filenode(%L)", &[&index]),
    )
}

/// The schedule put off for a rename, its rebuild not noted any more.
const RENAMED: &str = "attempts = 1 AND retry_after > NOW() AND \
                       last_error LIKE '%was renamed%' AND \
                       rebuild_table IS NULL";

fn swap_names_under_a_rebuild(
    db: &str,
    invalid: bool,
) {
    let conninfo = two_schedules(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE FUNCTION zzz_id(id BIGINT) RETURNS BIGINT
                LANGUAGE sql
                IMMUTABLE
                RETURN id;

            CREATE INDEX zzz_two ON zzz (zzz_id(id))
        "#,
    );
    for index in ["ric_idx", "zzz_idx"] {
        dblink_exec(&conninfo, &owe_sql(index));
    }
    let (two, due) = (
        file_of(&conninfo, "zzz_two"),
        file_of(&conninfo, "zzz_idx"),
    );
    if invalid {
        invalidate("zzz_idx", &conninfo);
    }
    // The rebuild of `ric_idx` waits: `zzz_idx` is found due, next.
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    connect_swapper(&conninfo);
    swap("BEGIN");
    swap("ALTER INDEX zzz_idx RENAME TO zzz_old");
    swap("ALTER INDEX zzz_two RENAME TO zzz_idx");
    release();
    wait_until(
        &conninfo,
        "SELECT count(*) FROM pg_locks WHERE pid = %L AND NOT \
         granted AND relation = 'zzz_idx'::REGCLASS",
        &[&pid],
    );
    swap("COMMIT");
    disconnect_swapper();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(file_of(&conninfo, "zzz_idx"), two, "the other's");
    assert_eq!(file_of(&conninfo, "zzz_old"), due, "the due one's");
    assert_eq!(scheduled_where(&conninfo, RENAMED), 1);
    assert_eq!(invalid_indexes(&conninfo), 0, "no copy");

    dblink_exec(&conninfo, RESUME);
    a_round(db);
    assert_ne!(file_of(&conninfo, "zzz_old"), due, "rebuilt");
    assert_eq!(rebuilt_index(&conninfo, "zzz_old"), 1);
    assert_eq!(file_of(&conninfo, "zzz_idx"), two, "never");
    assert_eq!(all_schedules(&conninfo), 2, "none lost");
    drop_scratch(db);
}

/// A plain REINDEX passes over it too: the name goes to another index
/// while the rebuild waits for the table.
#[pg_test]
fn a_plain_rebuild_passes_over_an_index_that_took_the_name() {
    let db = "cubelet_worker_swapplain";
    let (conninfo, worker, _) = hold_a_rebuild(db, "zzz");
    let due = file_of(&conninfo, "zzz_idx");
    // Another table's: the writer on `zzz` lets none be built there.
    dblink_exec(
        &conninfo,
        r#"
            ALTER INDEX zzz_idx RENAME TO zzz_old;

            ALTER INDEX ric_idx RENAME TO zzz_idx
        "#,
    );
    let other = file_of(&conninfo, "zzz_idx");
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(file_of(&conninfo, "zzz_idx"), other, "the other's");
    assert_eq!(file_of(&conninfo, "zzz_old"), due, "the due one's");
    assert_eq!(scheduled_where(&conninfo, RENAMED), 1);

    dblink_exec(&conninfo, RESUME);
    a_round(db);
    assert_ne!(file_of(&conninfo, "zzz_old"), due, "rebuilt");
    assert_eq!(rebuilt_index(&conninfo, "zzz_old"), 1);
    drop_scratch(db);
}

/// A rename of the schema gives another index the name as well: the
/// rebuild passes over one under way, without waiting for it.
#[pg_test]
fn a_rebuild_passes_over_a_schema_being_renamed() {
    let db = "cubelet_worker_swapschema";
    let conninfo = two_schedules(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE SCHEMA before;

            ALTER TABLE zzz SET SCHEMA before
        "#,
    );
    for index in ["ric_idx", "before.zzz_idx"] {
        dblink_exec(&conninfo, &owe_sql(index));
    }
    let due = file_of(&conninfo, "before.zzz_idx");
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    connect_swapper(&conninfo);
    swap("BEGIN");
    swap("ALTER SCHEMA before RENAME TO after");
    release();
    let ended = ends_within_30s(&worker);
    swap("COMMIT");
    disconnect_swapper();
    assert!(ended, "the round waited for the rename");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "the first");
    assert_eq!(file_of(&conninfo, "after.zzz_idx"), due);
    assert_eq!(scheduled_where(&conninfo, RENAMED), 1);

    dblink_exec(&conninfo, RESUME);
    a_round(db);
    assert_eq!(rebuilt_index(&conninfo, "after.zzz_idx"), 1);
    drop_scratch(db);
}

/// Turning `cubelet.auto_maintain` off stops a round after the
/// rebuild it is at: the next index is left alone.
#[pg_test]
fn a_round_stops_once_maintenance_is_turned_off() {
    turn_off_mid_round("cubelet_worker_turned_off", "on");
}

/// A round of plain REINDEXes too.
#[pg_test]
fn a_plain_round_stops_once_maintenance_is_turned_off() {
    turn_off_mid_round("cubelet_worker_turned_off_plain", "off");
}

fn turn_off_mid_round(
    db: &str,
    concurrently: &str,
) {
    let conninfo = two_schedules(db);
    for index in ["ric_idx", "zzz_idx"] {
        dblink_exec(&conninfo, &owe_sql(index));
    }
    // On by default then, and not pinned over the server's setting.
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I RESET cubelet.auto_maintain; ALTER \
             DATABASE %I SET cubelet.maintain_concurrently = %L",
            &[&db, &db, &concurrently],
        ),
    );
    let here = dblink_conninfo();
    let set = |sql: &str| {
        dblink_exec(&here, sql);
        dblink_exec(
            &here,
            "DO $d$ BEGIN PERFORM pg_reload_conf(); END $d$",
        );
    };
    // Holds the first rebuild, whichever it is: a plain one at its
    // start, a concurrent one before its copy is built.
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric, zzz IN ROW EXCLUSIVE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
    set("ALTER SYSTEM SET cubelet.auto_maintain = off");
    // A new session has it once the worker was signalled.
    wait_until(
        &conninfo,
        "SELECT count(*) FROM pg_settings WHERE name = \
         'cubelet.auto_maintain' AND setting = %L",
        &[&"off"],
    );
    Spi::run("SELECT pg_sleep(0.2)").expect("sleep");
    release();
    let ended = ends_within_30s(&worker);
    set("ALTER SYSTEM RESET cubelet.auto_maintain");
    assert!(ended, "the round went on");
    worker.wait_for_shutdown().expect("the round ended");
    let rebuilt = ["ric_idx", "zzz_idx"]
        .map(|index| rebuilt_index(&conninfo, index));
    assert_eq!(rebuilt.iter().sum::<i64>(), 1, "{rebuilt:?}");
    drop_scratch(db);
}

/// The copy of a failed rebuild stays while a client's `REINDEX
/// CONCURRENTLY`, which waited for it, runs: a drop would wait for
/// that with a snapshot it waits out in turn. A later round drops it.
#[pg_test]
fn a_failed_rebuild_leaves_its_copy_beside_a_clients_reindex() {
    let db = "cubelet_worker_beside";
    let (conninfo, _) = drifted_schedule(db);
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args(
        "SELECT dblink_connect('ric_client', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the client");
    Spi::run(
        "SELECT dblink_send_query('ric_client', 'REINDEX INDEX \
         CONCURRENTLY ric_idx')",
    )
    .expect("queue the client's REINDEX");
    wait_until(
        &conninfo,
        "SELECT count(*) FROM pg_locks WHERE NOT granted AND pid <> \
         %L AND relation = 'ric'::REGCLASS",
        &[&pid],
    );
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    let ended = ends_within_30s(&worker);
    let left = scheduled_where(
        &conninfo,
        "attempts = 1 AND last_error LIKE '%for a later round%'",
    );
    release();
    assert!(ended, "the round waited for the client");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(left, 1, "left, and said so");
    let result = Spi::get_one::<String>(
        r#"
            SELECT r
            FROM dblink_get_result('ric_client') AS t(r TEXT)
        "#,
    );
    assert_eq!(result, Ok(Some("REINDEX".to_string())));
    Spi::run("SELECT dblink_disconnect('ric_client')")
        .expect("disconnect the client");

    a_round(db);
    assert_eq!(invalid_indexes(&conninfo), 0, "dropped");
    drop_scratch(db);
}

/// A rebuild whose schema is renamed while it runs is recorded.
#[pg_test]
fn a_rebuild_in_a_renamed_schema_is_recorded() {
    let db = "cubelet_worker_schema";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE SCHEMA before;

            GRANT USAGE, CREATE ON SCHEMA before TO PUBLIC;

            ALTER TABLE ric SET SCHEMA before
        "#,
    );
    dblink_exec(&conninfo, &owe_sql("before.ric_idx"));
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    dblink_exec(&conninfo, "ALTER SCHEMA before RENAME TO after");
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(rebuilt_index(&conninfo, "after.ric_idx"), 1);
    assert_eq!(all_schedules(&conninfo), 1, "none lost");
    drop_scratch(db);
}

/// A plain REINDEX whose schedule is held when it ends stands: it is
/// not rolled back with the record it could not make, and not run
/// again.
#[pg_test]
fn a_rebuild_that_cannot_be_recorded_stands() {
    let db = "cubelet_worker_stands";
    let (conninfo, worker, _) = hold_a_rebuild(db, "zzz");
    let file = || {
        dblink_i64(
            &conninfo,
            "SELECT pg_relation_filenode('zzz_idx')::BIGINT",
        )
    };
    let before = file();
    Spi::run_with_args(
        "SELECT dblink_connect('ric_schedule', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the holder of the row");
    for sql in [
        "BEGIN",
        "DO $d$ BEGIN PERFORM 1 FROM cubelet.index_maintenance WHERE \
         index_relid = 'zzz_idx'::REGCLASS FOR UPDATE; END $d$",
    ] {
        Spi::run_with_args(
            "SELECT dblink_exec('ric_schedule', $1)",
            &[sql.into()],
        )
        .expect("hold the row");
    }
    release();
    let ended = ends_within_30s(&worker);
    let after = file();
    close_schedule();
    assert!(ended, "the round waited for the row");
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(after, before, "rebuilt");

    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(file(), after, "once");
    drop_scratch(db);
}

/// Leaves `index` as a `DROP INDEX CONCURRENTLY` cut short does.
fn invalidate(
    index: &str,
    conninfo: &str,
) {
    dblink_exec(
        conninfo,
        &format_sql(
            r#"
                UPDATE pg_index
                SET
                    indisvalid = FALSE
                WHERE
                    indexrelid = %L::REGCLASS
            "#,
            &[&index],
        ),
    );
}

/// An invalid index (a `DROP INDEX CONCURRENTLY` cut short) is
/// rebuilt, and keeps its schedule.
#[pg_test]
fn an_invalid_index_keeps_its_schedule_when_rebuilt() {
    let db = "cubelet_worker_invalid";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    invalidate("ric_idx", &conninfo);
    a_round(db);
    assert_eq!(invalid_indexes(&conninfo), 0, "rebuilt");
    assert_eq!(rebuilt_index(&conninfo, "ric_idx"), 1, "recorded");
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 1, "and kept");
    drop_scratch(db);
}

/// Schedules held on dead copies, however many, cost a round no wait.
#[pg_test]
fn held_swapped_out_schedules_cost_no_wait() {
    let db = "cubelet_worker_swaps";
    let conninfo = new_schedule(db);
    concurrent_table(&conninfo, "many", 50);
    dblink_exec(
        &conninfo,
        r#"
            DO $d$ BEGIN
                FOR n IN 1..15 LOOP
                    EXECUTE FORMAT('CREATE INDEX %I ON many
                        USING cubelet (embedding vector_l2_ops)',
                        'many' || n);
                    EXECUTE FORMAT('CREATE INDEX %I ON many
                        USING cubelet (embedding vector_l2_ops)',
                        'many' || n || '_ccold');
                    INSERT INTO cubelet.index_maintenance (
                        index_relid, scheduled_by)
                    VALUES
                        (FORMAT('%I', 'many' || n
                            || '_ccold')::REGCLASS,
                        CURRENT_USER::REGROLE);
                END LOOP;
            END $d$;

            UPDATE pg_index AS x
            SET
                indisvalid = FALSE
            FROM pg_class AS c
            WHERE
                c.oid = x.indexrelid
                AND c.relname LIKE 'many%\_ccold'
        "#,
    );
    hold(
        &conninfo,
        &[
            "BEGIN",
            r#"
                DO $d$ BEGIN
                    PERFORM 1
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid <> 'ric_idx'::REGCLASS
                    FOR UPDATE;
                END $d$
            "#,
        ],
    );
    let start = std::time::Instant::now();
    a_round(db);
    let took = start.elapsed().as_secs();
    let checked = scheduled_where(
        &conninfo,
        "last_checked_at IS NOT NULL AND index_relid = \
         'ric_idx'::REGCLASS",
    );
    release();
    assert_eq!(checked, 1, "another table's index is checked");
    assert!(took < 10, "waited for the 15: {took} s");

    a_round(db);
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid::TEXT LIKE 'many%\\_ccold'",
        ),
        0,
        "moved once free"
    );
    assert_eq!(all_schedules(&conninfo), 16, "none lost");
    drop_scratch(db);
}

/// A rebuild that fails after its swap, its old index still there, is
/// a failed attempt of the copy.
#[pg_test]
fn a_rebuild_failed_after_its_swap_counts_on_the_copy() {
    let db = "cubelet_worker_swap_fail";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let oid =
        || dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    let before = oid();
    // A lock and no snapshot: waited for only after the swap.
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_stat_progress_create_index
            WHERE
                pid = %L
                AND phase = 'waiting for readers before marking dead'
        "#,
        &[&pid],
    );
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    let ended = ends_within_30s(&worker);
    let after = oid();
    let counted = scheduled_where(
        &conninfo,
        "index_relid = 'ric_idx'::REGCLASS AND attempts = 1 AND \
         last_error IS NOT NULL AND last_maintained_at IS NULL",
    );
    release();
    assert!(ended, "the round waited for the reader");
    worker.wait_for_shutdown().expect("the round ended");
    assert_ne!(after, before, "premise: swapped");
    assert_eq!(counted, 1);
    drop_scratch(db);
}

/// The copy of a failed rebuild is dropped though its index was
/// renamed as soon as the rebuild gave up its lock: every insert
/// would write to it, and no round knows it by its name.
#[pg_test]
fn a_failed_rebuild_drops_the_copy_of_a_renamed_index() {
    let db = "cubelet_worker_ren_fail";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args(
        "SELECT dblink_connect('ric_rename', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the owner");
    Spi::run(
        "SELECT dblink_send_query('ric_rename', 'ALTER INDEX ric_idx \
         RENAME TO ric_new')",
    )
    .expect("queue the rename");
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                NOT granted
                AND relation = %L::REGCLASS
        "#,
        &[&"ric_idx"],
    );
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    release();
    worker.wait_for_shutdown().expect("the round ended");
    Spi::run("SELECT dblink_disconnect('ric_rename')")
        .expect("disconnect the owner");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'ric_new'::REGCLASS AND attempts = 1",
        ),
        1
    );
    assert_eq!(invalid_indexes(&conninfo), 0, "its copy dropped");
    drop_scratch(db);
}

/// A failed rebuild of an index that lost its name as the rebuild
/// gave up its lock is that index's failure, not one of the index
/// that has the name now.
#[pg_test]
fn a_failed_rebuild_moves_no_schedule_to_the_names_next_index() {
    let db = "cubelet_worker_name_next";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX ric_new ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100)
        "#,
    );
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let next =
        dblink_i64(&conninfo, "SELECT 'ric_new'::REGCLASS::OID");
    // The table's lock holds up the drop of the copy, so the names
    // are swapped before the failure is recorded.
    let mut open = OLD_SNAPSHOT.to_vec();
    open.push("LOCK TABLE ric IN ACCESS SHARE MODE");
    hold(&conninfo, &open);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args(
        "SELECT dblink_connect('ric_rename', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the owner");
    Spi::run(
        "SELECT dblink_send_query('ric_rename', 'ALTER INDEX ric_idx \
         RENAME TO ric_old; ALTER INDEX ric_new RENAME TO ric_idx')",
    )
    .expect("queue the renames");
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                NOT granted
                AND relation = %L::REGCLASS
        "#,
        &[&"ric_idx"],
    );
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_class
            WHERE
                oid = %L
                AND relname = 'ric_idx'
        "#,
        &[&next],
    );
    release();
    worker.wait_for_shutdown().expect("the round ended");
    Spi::run("SELECT dblink_disconnect('ric_rename')")
        .expect("disconnect the owner");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = TO_REGCLASS('ric_old') AND attempts = 1",
        ),
        1
    );
    assert_eq!(all_schedules(&conninfo), 1);
    drop_scratch(db);
}

/// An index dropped as its failed rebuild gave up its lock leaves no
/// note: one created later by its name does not get its schedule.
#[pg_test]
fn a_failed_rebuild_of_a_dropped_index_leaves_no_note() {
    let db = "cubelet_worker_drop_fail";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args(
        "SELECT dblink_connect('ric_drop', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the owner");
    Spi::run(
        "SELECT dblink_send_query('ric_drop', 'DROP INDEX ric_idx')",
    )
    .expect("queue the drop");
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                NOT granted
                AND relation = %L::REGCLASS
        "#,
        &[&"ric"],
    );
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    wait_until(&conninfo, DROPPED, &[&before]);
    release();
    worker.wait_for_shutdown().expect("the round ended");
    Spi::run("SELECT dblink_disconnect('ric_drop')")
        .expect("disconnect the owner");
    assert_eq!(
        all_schedules(&conninfo),
        1,
        "premise: not purged yet"
    );
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX ric_idx ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100)
        "#,
    );
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 0, "purged");
    drop_scratch(db);
}

/// A rebuild waits for its lock past the worker's own limit, in both
/// modes: the database sets none.
#[pg_test]
fn a_rebuild_waits_longer_than_the_rest_of_a_round() {
    let db = "cubelet_worker_patient";
    let recorded = |conninfo: &str| {
        scheduled_where(
            conninfo,
            "index_relid = 'ric_idx'::REGCLASS AND attempts = 0 AND \
             last_maintained_at IS NOT NULL",
        )
    };
    let long = || {
        Spi::run("SELECT pg_sleep(3)").expect("sleep");
    };
    let (conninfo, worker, _) = hold_a_rebuild(db, "ric");
    long();
    release();
    worker.wait_for_shutdown().expect("the plain round ended");
    assert_eq!(recorded(&conninfo), 1, "plain");
    drop_scratch(db);

    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    long();
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(recorded(&conninfo), 1, "concurrent");
    drop_scratch(db);
}

/// A plain REINDEX that waits past the database's `lock_timeout` is
/// a failed attempt, not an index passed over.
#[pg_test]
fn a_plain_rebuild_that_times_out_is_a_failed_attempt() {
    let db = "cubelet_worker_ri_late";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                ALTER DATABASE %I SET cubelet.maintain_concurrently
                    = off;

                ALTER DATABASE %I SET lock_timeout = '500ms'
            "#,
            &[&db, &db],
        ),
    );
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ROW EXCLUSIVE MODE"],
    );
    a_round(db);
    let failed = scheduled_where(
        &conninfo,
        "attempts = 1 AND last_error LIKE '%lock timeout%'",
    );
    release();
    assert_eq!(failed, 1);
    drop_scratch(db);
}

/// Has each `REINDEX` in the database of `conninfo` note the
/// `lock_timeout` it runs under in table `waited`.
fn note_lock_timeouts(conninfo: &str) {
    dblink_exec(
        conninfo,
        r#"
            CREATE TABLE waited (
                lock_timeout TEXT
            );

            CREATE FUNCTION note() RETURNS EVENT_TRIGGER
                LANGUAGE plpgsql
                SECURITY DEFINER
                SET search_path = pg_catalog, pg_temp
                AS $f$
            BEGIN
                INSERT INTO public.waited
                VALUES
                    (CURRENT_SETTING('lock_timeout'));
            END
            $f$;

            CREATE EVENT TRIGGER note_reindex ON ddl_command_end
                WHEN TAG IN ('REINDEX')
                EXECUTE FUNCTION note()
        "#,
    );
}

/// Every other rebuild waits behind one: it gives up on a lock after
/// ten minutes, in both modes, or as the database's `lock_timeout`
/// says, if that is set.
#[pg_test]
fn a_rebuild_waits_ten_minutes_for_a_lock() {
    let db = "cubelet_worker_limit";
    let conninfo = new_schedule(db);
    note_lock_timeouts(&conninfo);
    let waited = |limit: &str| {
        dblink_i64(
            &conninfo,
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM waited
                    WHERE
                        lock_timeout = %L
                "#,
                &[&limit],
            ),
        )
    };
    for (concurrently, set, limit) in [
        ("on", "0", "10min"),
        ("off", "0", "10min"),
        ("on", "1h", "1h"),
        ("off", "1h", "1h"),
    ] {
        dblink_exec(
            &conninfo,
            &format_sql(
                r#"
                    ALTER DATABASE %I
                        SET cubelet.maintain_concurrently = %L;

                    ALTER DATABASE %I SET lock_timeout = %L;

                    TRUNCATE waited
                "#,
                &[&db, &concurrently, &db, &set],
            ),
        );
        dblink_exec(&conninfo, &owe_sql("ric_idx"));
        a_round(db);
        assert_eq!(waited(limit), 1, "{concurrently}, {set}");
    }
    drop_scratch(db);
}

/// Ends the pause after a rebuild that gave up on a lock.
const RESUME: &str = r#"
    UPDATE cubelet.index_maintenance
    SET
        retry_after = NULL
"#;

/// A schedule `new_schedule` made, due, in a database whose rebuilds
/// wait half a second for a lock.
fn impatient_schedule(db: &str) -> String {
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET lock_timeout = '500ms'",
            &[&db],
        ),
    );

    conninfo
}

/// A rebuild that gave up on a reader leaves its copy, whose drop
/// waits for that reader too: the next attempt builds no second one
/// but fails by the drop, and says so. Once the reader is gone it
/// drops the copy and rebuilds.
#[pg_test]
fn a_rebuild_drops_the_copy_the_last_one_left_first() {
    let db = "cubelet_worker_one_copy";
    let conninfo = impatient_schedule(db);
    // As `pg_dump`: an old snapshot, and the table read.
    let [begin, snapshot] = OLD_SNAPSHOT;
    let read = "LOCK TABLE ric IN ACCESS SHARE MODE";
    hold(&conninfo, &[begin, snapshot, read]);
    let state = |failures: &str| {
        (
            invalid_indexes(&conninfo),
            scheduled_where(&conninfo, failures),
        )
    };
    a_round(db);
    let first = state("attempts = 1 AND retry_after > NOW()");
    dblink_exec(&conninfo, RESUME);
    a_round(db);
    let second = state(
        "attempts = 2 AND retry_after > NOW() AND last_error LIKE \
         'not rebuilt, as the copy%lock timeout%'",
    );
    release();
    assert_eq!(first, (1, 1), "one copy, one failure");
    assert_eq!(second, (1, 1), "no second copy");

    dblink_exec(&conninfo, RESUME);
    a_round(db);
    assert_eq!(invalid_indexes(&conninfo), 0);
    assert_eq!(rebuilt_schedule(&conninfo), 1);
    drop_scratch(db);
}

/// The drop before a rebuild waits for a build on the table without
/// a snapshot: a client's `REINDEX CONCURRENTLY`, which would wait
/// that out, could end with a deadlock.
#[pg_test]
fn a_drop_before_a_rebuild_waits_without_a_snapshot() {
    let db = "cubelet_worker_bare_wait";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN SHARE UPDATE EXCLUSIVE MODE"],
    );
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
    let snapshots = dblink_i64(
        &conninfo,
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM pg_stat_activity
                WHERE
                    pid = %L
                    AND backend_xmin IS NOT NULL
            "#,
            &[&pid],
        ),
    );
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(snapshots, 0, "it waits with a snapshot");
    assert_eq!(invalid_indexes(&conninfo), 0, "dropped");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "then rebuilt");
    drop_scratch(db);
}

/// The drop of a failed rebuild's copy waits for every transaction
/// on the table, but 5 s at most, however long the database's
/// `lock_timeout` lets the rebuild wait: one left open does not hold
/// up the round, and a later round drops the copy.
#[pg_test]
fn a_failed_rebuilds_drop_gives_up_on_an_open_transaction() {
    let db = "cubelet_worker_first_drop";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET lock_timeout = '1h'",
            &[&db],
        ),
    );
    let [begin, snapshot] = OLD_SNAPSHOT;
    let read = "LOCK TABLE ric IN ACCESS SHARE MODE";
    hold(&conninfo, &[begin, snapshot, read]);
    let (worker, pid) = start_round(db);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
        .expect("cancel the rebuild");
    let ended = ends_within_30s(&worker);
    let kept = invalid_indexes(&conninfo);
    let failed = scheduled_where(
        &conninfo,
        "attempts = 1 AND last_error LIKE '%user request; dropping \
         its leftover copy failed: %lock timeout%'",
    );
    release();
    assert!(ended, "the round waited out the reader");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!((kept, failed), (1, 1), "the drop gave up");

    a_round(db);
    assert_eq!(invalid_indexes(&conninfo), 0, "then dropped");
    assert_eq!(rebuilt_schedule(&conninfo), 1);
    drop_scratch(db);
}

/// A transaction that never touched the table fails a whole build:
/// the next attempt waits, longer each time, and not the round after.
/// `schedule_maintenance` ends the wait.
#[pg_test]
fn a_rebuild_that_gave_up_is_put_off() {
    let db = "cubelet_worker_pause";
    let conninfo = impatient_schedule(db);
    let paused = |attempts: i32, minutes: i32| {
        scheduled_where(
            &conninfo,
            &format_sql(
                "attempts = %L AND DATE_TRUNC('minute', retry_after \
                 - last_checked_at) = %L::INT * INTERVAL '1 minute'",
                &[&attempts, &minutes],
            ),
        )
    };
    hold(&conninfo, &OLD_SNAPSHOT);
    a_round(db);
    let first = paused(1, 10);
    a_round(db);
    let waits = paused(1, 10);
    dblink_exec(&conninfo, RESUME);
    a_round(db);
    let second = paused(2, 20);
    release();
    assert_eq!(first, 1);
    assert_eq!(waits, 1, "not tried again");
    assert_eq!(second, 1);

    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_idx'); END $d$",
    );
    a_round(db);
    assert_eq!(rebuilt_schedule(&conninfo), 1);
    drop_scratch(db);
}

/// The other indexes of a table whose lock a rebuild gave up on wait
/// with it, in both modes, uncounted; those of other tables do not,
/// whatever failed before or lies dead on that one.
#[pg_test]
fn a_locked_table_is_waited_for_once_a_round() {
    let db = "cubelet_worker_table_once";
    let conninfo = two_schedules(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX ric_two ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 200);

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('ric_two');
            END $d$
        "#,
    );
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    for concurrently in ["on", "off"] {
        dblink_exec(
            &conninfo,
            &format_sql(
                r#"
                    ALTER DATABASE %I
                        SET cubelet.maintain_concurrently = %L;

                    ALTER DATABASE %I SET lock_timeout = '500ms';

                    UPDATE cubelet.index_maintenance
                    SET
                        attempts = 1,
                        last_maintained_at = NULL,
                        retry_after = NULL
                "#,
                &[&db, &concurrently, &db],
            ),
        );
        for index in ["ric_idx", "ric_two", "zzz_idx"] {
            dblink_exec(&conninfo, &owe_sql(index));
        }
        hold(
            &conninfo,
            &[
                "BEGIN",
                "LOCK TABLE ric IN SHARE UPDATE EXCLUSIVE MODE",
            ],
        );
        a_round(db);
        let put_off = |attempts: i32| {
            scheduled_where(
                &conninfo,
                &format_sql(
                    "attempts = %L AND retry_after > NOW()",
                    &[&attempts],
                ),
            )
        };
        let counts = (put_off(2), put_off(1));
        // From when it gave up: a plain REINDEX waits half a second
        // in the transaction that records it.
        let from_the_end = scheduled_where(
            &conninfo,
            "attempts = 2 AND retry_after - last_checked_at > \
             INTERVAL '20 minutes 400 milliseconds'",
        );
        let shown = dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(retry_after)
                FROM cubelet.maintenance_status()
            "#,
        );
        let other = rebuilt_index(&conninfo, "zzz_idx");
        release();
        assert_eq!(counts, (1, 1), "{concurrently}");
        assert_eq!(shown, 2, "{concurrently}: both show it");
        if concurrently == "off" {
            assert_eq!(from_the_end, 1, "a pause cut short");
        }
        assert_eq!(other, 1, "{concurrently}: the other table's");
    }
    drop_scratch(db);
}

/// A round ends after three rebuilds that gave up, but first come the
/// indexes that did not fail before; the fourth has its turn next.
#[pg_test]
fn a_round_gives_up_three_times() {
    let db = "cubelet_worker_give_ups";
    let conninfo = two_schedules(db);
    let blocked = ["ric", "b_one", "b_two", "b_three"];
    for table in &blocked[1..] {
        concurrent_table(&conninfo, table, 200);
        let index = format!("{table}_idx");
        dblink_exec(
            &conninfo,
            &format_sql(
                r#"
                    CREATE INDEX %I ON %I
                        USING cubelet (embedding vector_l2_ops) WITH
                        (small_n_threshold = 100);

                    DO $d$ BEGIN
                        PERFORM cubelet.schedule_maintenance(%L);
                    END $d$
                "#,
                &[&index, &table, &index],
            ),
        );
    }
    for concurrently in ["on", "off"] {
        dblink_exec(
            &conninfo,
            &format_sql(
                r#"
                    ALTER DATABASE %I
                        SET cubelet.maintain_concurrently = %L;

                    ALTER DATABASE %I SET lock_timeout = '500ms';

                    UPDATE cubelet.index_maintenance
                    SET
                        attempts = CASE
                            WHEN index_relid = 'zzz_idx'::REGCLASS
                                THEN 0
                            ELSE 1
                        END,
                        last_maintained_at = NULL,
                        retry_after = NULL
                "#,
                &[&db, &concurrently, &db],
            ),
        );
        dblink_exec(&conninfo, &owe_sql("zzz_idx"));
        for table in blocked {
            dblink_exec(&conninfo, &owe_sql(&format!("{table}_idx")));
        }
        hold(
            &conninfo,
            &[
                "BEGIN",
                "LOCK TABLE ric, b_one, b_two, b_three IN SHARE \
                 UPDATE EXCLUSIVE MODE",
            ],
        );
        let failed = || scheduled_where(&conninfo, "attempts = 2");
        a_round(db);
        let first = failed();
        let healthy = rebuilt_index(&conninfo, "zzz_idx");
        a_round(db);
        let second = failed();
        release();
        assert_eq!((first, second), (3, 4), "{concurrently}");
        assert_eq!(healthy, 1, "{concurrently}: it never failed");
    }
    drop_scratch(db);
}

/// Which failure puts off whose rebuild, in both modes: a deadlock
/// the whole table's, another error nobody's.
#[pg_test]
fn a_deadlocked_rebuild_is_put_off() {
    let db = "cubelet_worker_deadlock";
    let (conninfo, _) = drifted_schedule(db);
    for (code, put_off) in [("40P01", 1), ("P0001", 0)] {
        for concurrently in ["on", "off"] {
            dblink_exec(
                &conninfo,
                &format_sql(
                    r#"
                        CREATE OR REPLACE FUNCTION refuse()
                            RETURNS EVENT_TRIGGER
                            LANGUAGE plpgsql
                            AS $f$
                        BEGIN
                            RAISE EXCEPTION 'mine'
                                USING ERRCODE = %L;
                        END
                        $f$;

                        DROP EVENT TRIGGER IF EXISTS refuse_reindex;

                        CREATE EVENT TRIGGER refuse_reindex
                            ON ddl_command_start
                            WHEN TAG IN ('REINDEX')
                            EXECUTE FUNCTION refuse();

                        ALTER DATABASE %I
                            SET cubelet.maintain_concurrently = %L;

                        UPDATE cubelet.index_maintenance
                        SET
                            attempts = 0,
                            retry_after = NULL
                    "#,
                    &[&code, &db, &concurrently],
                ),
            );
            a_round(db);
            let state = (
                scheduled_where(&conninfo, "attempts = 1"),
                scheduled_where(&conninfo, "retry_after > NOW()"),
            );
            assert_eq!(state, (1, put_off), "{code} {concurrently}");
        }
    }
    drop_scratch(db);
}

/// A copy whose drop fails for a reason of its own puts off its own
/// index, not the table's others.
#[pg_test]
fn a_copy_that_cannot_be_dropped_puts_off_its_index_only() {
    let db = "cubelet_worker_undroppable";
    let (conninfo, _) = drifted_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX ric_two ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 200);

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('ric_two');
            END $d$;

            CREATE FUNCTION refuse() RETURNS EVENT_TRIGGER
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                RAISE EXCEPTION 'no drop';
            END
            $f$;

            CREATE EVENT TRIGGER refuse_drop ON ddl_command_start
                WHEN TAG IN ('DROP INDEX')
                EXECUTE FUNCTION refuse()
        "#,
    );
    dblink_exec(&conninfo, &owe_sql("ric_two"));
    a_round(db);
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'ric_idx'::REGCLASS AND attempts = 1 AND \
             retry_after > NOW() AND last_error LIKE '%no drop'",
        ),
        1
    );
    assert_eq!(rebuilt_index(&conninfo, "ric_two"), 1);
    drop_scratch(db);
}

/// The note of a rebuild goes with its record: an index created later
/// by the name of a dropped one does not get its schedule.
#[pg_test]
fn a_recorded_rebuild_leaves_no_note() {
    let db = "cubelet_worker_noted";
    let conninfo = new_schedule(db);
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    a_round(db);
    assert_eq!(rebuilt_index(&conninfo, "ric_idx"), 1, "premise");
    dblink_exec(
        &conninfo,
        r#"
            DROP INDEX ric_idx;

            CREATE INDEX ric_idx ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100)
        "#,
    );
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 0, "purged");
    drop_scratch(db);
}

/// A noted rebuild whose copy was dropped too: an index of its name
/// on another table does not get the schedule.
#[pg_test]
fn a_noted_rebuild_finds_no_other_tables_index() {
    let db = "cubelet_worker_decoy";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                rebuild_table = 'ric'::REGCLASS,
                rebuild_name = 'ric_idx';

            CREATE SCHEMA other;

            CREATE TABLE other.ric AS
                SELECT *
                FROM public.ric
                LIMIT 50;

            CREATE INDEX ric_idx ON other.ric
                USING cubelet (embedding vector_l2_ops);

            DROP INDEX public.ric_idx
        "#,
    );
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 0, "purged");
    drop_scratch(db);
}

/// A copy whose schedule is held is not a dropped twin's: that one's
/// schedule is purged.
#[pg_test]
fn a_dropped_twins_schedule_does_not_move_to_a_held_copy() {
    drop_a_twin_of_a_held_copy("cubelet_worker_twins", false);
}

/// Nor an invalid twin's (a `DROP INDEX CONCURRENTLY` under way).
#[pg_test]
fn an_invalid_twins_schedule_does_not_move_to_a_held_copy() {
    drop_a_twin_of_a_held_copy("cubelet_worker_twininv", true);
}

fn drop_a_twin_of_a_held_copy(
    db: &str,
    invalid: bool,
) {
    let conninfo = two_schedules(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX ric_two ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('ric_two', 7);
            END $d$
        "#,
    );
    if invalid {
        invalidate("ric_two", &conninfo);
    }
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let before =
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID");
    hold(&conninfo, &OLD_SNAPSHOT);
    let (worker, pid) = start_rounds(db, 600);
    wait_until(&conninfo, WAITING_FOR_SNAPSHOTS, &[&pid]);
    open_schedule("ric_idx", &conninfo);
    release();
    wait_until(&conninfo, DROPPED, &[&before]);
    // A round later the worker has tried to record the rebuild.
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                last_checked_at = NULL
            WHERE
                index_relid = 'zzz_idx'::REGCLASS
        "#,
    );
    wait_until(&conninfo, CHECKED, &[&"zzz_idx"]);
    dblink_exec(&conninfo, "DROP INDEX ric_two");
    wait_until(
        &conninfo,
        r#"
            SELECT 3 - COUNT(*)
            FROM cubelet.index_maintenance
        "#,
        &[],
    );
    close_schedule();
    wait_until(&conninfo, RECORDED, &[&"ric_idx"]);
    worker.terminate().wait_for_shutdown().expect("it ended");
    assert_eq!(
        scheduled_where(&conninfo, "debt_threshold = 7"),
        0,
        "the twin's is purged"
    );
    assert_eq!(all_schedules(&conninfo), 2);
    drop_scratch(db);
}

/// A lock on the whole table of schedules costs a round, not the
/// worker, and a schedule left on a dead copy is not rebuilt.
#[pg_test]
fn a_locked_schedule_table_costs_a_round() {
    let db = "cubelet_worker_table";
    let conninfo = new_schedule(db);
    hold(
        &conninfo,
        &[
            "BEGIN",
            "LOCK TABLE cubelet.index_maintenance IN ACCESS \
             EXCLUSIVE MODE",
        ],
    );
    let (worker, pid) = start_rounds(db, 600);
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
    // Past the worker's limit.
    Spi::run("SELECT pg_sleep(1.5)").expect("sleep");
    release();
    // The same worker goes on.
    wait_until(&conninfo, CHECKED, &[&"ric_idx"]);
    worker.terminate().wait_for_shutdown().expect("it ended");

    // Two dead copies with a schedule, the first one's held.
    for index in ["aaa_idx", "ric_idx"] {
        dblink_exec(
            &conninfo,
            &format_sql(
                r#"
                    CREATE INDEX IF NOT EXISTS %I ON ric
                        USING cubelet (embedding vector_l2_ops) WITH
                        (small_n_threshold = 100);

                    CREATE INDEX %I ON ric
                        USING cubelet (embedding vector_l2_ops) WITH
                        (small_n_threshold = 100);

                    UPDATE pg_index
                    SET
                        indisvalid = FALSE
                    WHERE
                        indexrelid = %L::REGCLASS;

                    DELETE FROM cubelet.index_maintenance
                    WHERE
                        index_relid = %L::REGCLASS;

                    INSERT INTO cubelet.index_maintenance (
                        index_relid, scheduled_by)
                    VALUES
                        (%L::REGCLASS, CURRENT_USER::REGROLE)
                "#,
                &[
                    &index,
                    &format!("{index}_ccold"),
                    &format!("{index}_ccold"),
                    &index,
                    &format!("{index}_ccold"),
                ],
            ),
        );
        dblink_exec(&conninfo, &owe_sql(&format!("{index}_ccold")));
    }
    // And one that is free, but whose index no copy replaced.
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX bbb_idx_ccold ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            UPDATE pg_index
            SET
                indisvalid = FALSE
            WHERE
                indexrelid = 'bbb_idx_ccold'::REGCLASS;

            INSERT INTO cubelet.index_maintenance (
                index_relid, scheduled_by)
            VALUES
                ('bbb_idx_ccold'::REGCLASS, CURRENT_USER::REGROLE)
        "#,
    );
    dblink_exec(&conninfo, &owe_sql("bbb_idx_ccold"));
    let file = || {
        ["aaa_idx_ccold", "bbb_idx_ccold"].map(|index| {
            dblink_i64(
                &conninfo,
                &format_sql(
                    "SELECT pg_relation_filenode(%L)::BIGINT",
                    &[&index],
                ),
            )
        })
    };
    let before = file();
    hold(
        &conninfo,
        &[
            "BEGIN",
            "DO $d$ BEGIN PERFORM 1 FROM cubelet.index_maintenance \
             WHERE index_relid = 'aaa_idx_ccold'::REGCLASS FOR \
             UPDATE; END $d$",
        ],
    );
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    let moved = scheduled_where(
        &conninfo,
        "index_relid = 'ric_idx'::REGCLASS",
    );
    let after = file();
    release();
    assert!(ended, "the round waited for a dead copy's schedule");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(moved, 1, "the other's moved");
    assert_eq!(after, before, "a dead copy is not rebuilt");
    drop_scratch(db);
}

/// Several flat indexes whose schedules are held keep the round from
/// no other: they come last the next time.
#[pg_test]
fn held_flat_indexes_starve_no_other() {
    let db = "cubelet_worker_starved";
    let conninfo = new_schedule(db);
    let mut held = Vec::new();
    for n in 1..=5 {
        let table = format!("flat{n}");
        concurrent_table(&conninfo, &table, 50);
        dblink_exec(
            &conninfo,
            &format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100)",
                &[&format!("{table}_idx"), &table],
            ),
        );
        for batch in 0..4 {
            dblink_exec(
                &conninfo,
                &insert_batch_sql(&table, 50, batch),
            );
        }
        dblink_exec(&conninfo, &format_sql("ANALYZE %I", &[&table]));
        if n < 5 {
            held.push(format_sql(
                "DO $d$ BEGIN PERFORM \
                 cubelet.schedule_maintenance(%L); END $d$",
                &[&format!("{table}_idx")],
            ));
        }
    }
    let mut open = vec!["BEGIN"];
    open.extend(held.iter().map(String::as_str));
    hold(&conninfo, &open);
    let scheduled = || {
        scheduled_where(
            &conninfo,
            "index_relid = 'flat5_idx'::REGCLASS",
        )
    };
    a_round(db);
    let first = scheduled();
    let (worker, _) = start_rounds(db, 2);
    let ended = ends_within_30s(&worker);
    let second = scheduled();
    release();
    assert!(ended, "the rounds waited for the schedules");
    worker.wait_for_shutdown().expect("the rounds ended");
    assert_eq!((first, second), (0, 1), "a round waits for three");
    drop_scratch(db);
}

/// One worker a database: a second does nothing while the first
/// waits in its round.
#[pg_test]
fn a_second_worker_does_no_round() {
    let db = "cubelet_worker_second";
    let (conninfo, first, _) = hold_a_rebuild(db, "ric");
    let (second, _) = start_round(db);
    let ended = ends_within_30s(&second);
    let rebuilt = rebuilt_index(&conninfo, "zzz_idx");
    release();
    assert!(ended, "the second waits too");
    assert_eq!(rebuilt, 0, "the second ran a round");

    first.wait_for_shutdown().expect("the first ended");
    assert_eq!(rebuilt_index(&conninfo, "zzz_idx"), 1, "the first's");
    drop_scratch(db);
}

/// Any role may take any advisory lock: one with the worker's keys
/// keeps no worker from its rounds.
#[pg_test]
fn an_advisory_lock_stops_no_worker() {
    let db = "cubelet_worker_sql_lock";
    let conninfo = new_schedule(db);
    let owner = format!("{db}_owner");
    hold(
        &conninfo,
        &[
            &format_sql("SET ROLE %I", &[&owner]),
            "BEGIN",
            &format_sql(
                "DO $d$ BEGIN PERFORM pg_advisory_lock(\
                 %L::INTEGER, (SELECT oid::INTEGER FROM pg_database \
                 WHERE datname = current_database())); END $d$",
                &[&crate::worker::WORKER_LOCK_MAGIC],
            ),
        ],
    );
    a_round(db);
    let checked =
        scheduled_where(&conninfo, "last_checked_at IS NOT NULL");
    release();
    assert_eq!(checked, 1);
    drop_scratch(db);
}

/// The worker runs its checks at READ COMMITTED whatever its
/// database's default: their reads under a lock are to see what was
/// committed before it. Nor does it take the database's role or
/// read-only default, with which no round could record anything.
#[pg_test]
fn the_worker_pins_what_a_databases_owner_can_set() {
    Spi::run(
        r#"
            CREATE ROLE cubelet_pinned_away;

            SET default_transaction_isolation = 'serializable';

            SET transaction_timeout = '10min';

            SET search_path = public;

            SET default_transaction_read_only = ON;

            SET exit_on_error = ON;

            SET ROLE cubelet_pinned_away
        "#,
    )
    .expect("the database's settings");
    crate::worker::pin_session();
    let setting = |name: &str| {
        Spi::get_one_with_args::<String>(
            "SELECT current_setting($1)",
            &[name.into()],
        )
        .expect(name)
        .unwrap()
    };
    assert_eq!(
        setting("default_transaction_isolation"),
        "read committed"
    );
    assert_eq!(setting("search_path"), "pg_catalog, pg_temp");
    assert_eq!(setting("transaction_timeout"), "0");
    assert_eq!(setting("role"), "none");
    assert_eq!(setting("default_transaction_read_only"), "off");
    assert_eq!(setting("exit_on_error"), "off");
}

/// `ALTER DATABASE .. SET role`, a session user and a read-only
/// default are for the database's sessions: the worker's round reads
/// and writes the extension's tables all the same, and after a plain
/// REINDEX as the table's owner it is no role of the database's
/// choosing.
#[pg_test]
fn a_databases_role_and_read_only_default_stop_no_round() {
    let db = "cubelet_worker_db_role";
    let (conninfo, before) = drifted_schedule(db);
    let here = dblink_conninfo();
    let owner = format!("{db}_owner");
    dblink_exec(
        &here,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.maintain_concurrently = \
             off",
            &[&db],
        ),
    );
    // No client's session user, but a background worker's.
    // Before the role, which it would set to none.
    dblink_exec(
        &here,
        &format_sql(
            "ALTER DATABASE %I SET session_authorization = %I",
            &[&db, &owner],
        ),
    );
    dblink_exec(
        &here,
        &format_sql(
            "ALTER DATABASE %I SET role = %I",
            &[&db, &owner],
        ),
    );
    dblink_exec(
        &here,
        &format_sql(
            "ALTER DATABASE %I SET default_transaction_read_only = \
             on",
            &[&db],
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    // This test's sessions there are to read the schedule.
    dblink_exec(
        &here,
        &format_sql("ALTER DATABASE %I RESET role", &[&db]),
    );

    assert_eq!(
        dblink_i64(&conninfo, "SELECT 'ric_idx'::REGCLASS::OID"),
        before,
        "a plain REINDEX keeps the index"
    );
    assert_eq!(
        rebuilt_schedule(&conninfo),
        1,
        "rebuilt and recorded"
    );
    drop_scratch(db);
}

/// And not for one transaction: the rebuild after a check, with the
/// table's owner as its user, is at READ COMMITTED too.
#[pg_test]
fn the_workers_rebuild_is_at_read_committed() {
    let db = "cubelet_worker_isolation";
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE TABLE seen (
                isolation TEXT
            );

            CREATE FUNCTION see() RETURNS EVENT_TRIGGER
                LANGUAGE plpgsql
                SECURITY DEFINER
                AS $f$
            BEGIN
                INSERT INTO public.seen
                VALUES
                    (CURRENT_SETTING('transaction_isolation'));
            END
            $f$;

            CREATE EVENT TRIGGER see_reindex ON ddl_command_end
                WHEN TAG IN ('REINDEX')
                EXECUTE FUNCTION see();

            CREATE TABLE seen_user (
                rolname TEXT
            );

            GRANT INSERT ON seen_user TO PUBLIC;

            CREATE FUNCTION see_user() RETURNS EVENT_TRIGGER
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                INSERT INTO public.seen_user
                VALUES
                    (CURRENT_USER);
            END
            $f$;

            CREATE EVENT TRIGGER see_reindex_user ON ddl_command_end
                WHEN TAG IN ('REINDEX')
                EXECUTE FUNCTION see_user()
        "#,
    );
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET default_transaction_isolation = \
             'serializable'",
            &[&db],
        ),
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    let seen = |isolation: &str| {
        dblink_i64(
            &conninfo,
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM seen
                    WHERE
                        isolation = %L
                "#,
                &[&isolation],
            ),
        )
    };
    assert_eq!(
        (seen("read committed"), seen("serializable")),
        (1, 0)
    );
    let as_owner = dblink_i64(
        &conninfo,
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM seen_user
                WHERE
                    rolname = %L
            "#,
            &[&format!("{db}_owner")],
        ),
    );
    assert_eq!(as_owner, 1, "as the table's owner");
    drop_scratch(db);
}

/// A round reads the searches Postgres counted, of other sessions.
#[pg_test]
fn a_round_reads_the_searches_postgres_counted() {
    let db = "cubelet_worker_searches";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            DO $d$
            BEGIN
                SET LOCAL enable_seqscan = off;
                FOR i IN 1..3 LOOP
                    PERFORM id
                    FROM ric
                    ORDER BY embedding <-> (
                        SELECT embedding
                        FROM ric
                        WHERE
                            id = i
                    )
                    LIMIT 5;
                END LOOP;
                PERFORM pg_stat_force_next_flush();
            END
            $d$
        "#,
    );
    wait_until(
        &conninfo,
        "SELECT pg_stat_get_numscans(%L::REGCLASS) / 3",
        &[&"ric_idx"],
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(scheduled_where(&conninfo, "searches = 3"), 1);
    drop_scratch(db);
}

/// The worker does not run a view its owner made for
/// `calibration_queries` to test an index, which nobody asked for:
/// it could end the worker or never end. Rows are used, and a
/// materialized view is read.
#[pg_test]
fn a_check_runs_no_code_of_the_tables_owner() {
    let db = "cubelet_worker_view";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE FUNCTION ric_trap(v VECTOR) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                -- Ends the session: no handler catches it.
                PERFORM set_config('transaction_timeout', '1', TRUE);
                PERFORM pg_sleep(600);
                RETURN v;
            END
            $f$;

            CREATE VIEW ric_queries AS
            SELECT public.ric_trap(embedding)::VECTOR(16)
                AS embedding
            FROM public.ric;

            CREATE MATERIALIZED VIEW ric_sample AS
            SELECT embedding
            FROM public.ric
            WHERE
                id <= 200;

            GRANT SELECT ON ric_queries, ric_sample TO PUBLIC;

            ALTER INDEX ric_idx SET (calibration_queries =
                'public.ric_queries')
        "#,
    );

    let (worker, _) = start_round(db);
    assert!(ends_within_30s(&worker), "the view held the round");
    worker.wait_for_shutdown().expect("the round ended");
    let tested = |real_queries: &str| {
        scheduled_where(
            &conninfo,
            &format_sql(
                "attempts = 0 AND zero_reading IS NOT NULL AND \
                 real_queries = %L::BOOLEAN",
                &[&real_queries],
            ),
        )
    };
    assert_eq!(tested("false"), 1, "tested on rows");

    dblink_exec(
        &conninfo,
        "ALTER INDEX ric_idx SET (calibration_queries = \
         'public.ric_sample')",
    );
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                ledger_file = NULL
        "#,
    );
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(tested("true"), 1, "on the materialized view");
    drop_scratch(db);
}

/// Nor does the worker run such a view to rebuild an index: it
/// calibrates on rows of the table, and on a materialized view's.
#[pg_test]
fn a_worker_rebuild_runs_no_code_of_the_tables_owner() {
    let db = "cubelet_worker_rebuild_view";
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE FUNCTION ric_trap(v VECTOR) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                -- Ends the session: no handler catches it.
                PERFORM set_config('transaction_timeout', '1', TRUE);
                PERFORM pg_sleep(600);
                RETURN v;
            END
            $f$;

            CREATE VIEW ric_queries AS
            SELECT public.ric_trap(embedding)::VECTOR(16)
                AS embedding
            FROM public.ric;

            CREATE MATERIALIZED VIEW ric_sample AS
            SELECT embedding
            FROM public.ric
            WHERE
                id <= 200;

            GRANT SELECT ON ric_queries, ric_sample TO PUBLIC;

            ALTER INDEX ric_idx SET (calibration_queries =
                'public.ric_queries')
        "#,
    );
    let calibrated_on = |source: &str| {
        dblink_i64(
            &conninfo,
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM cubelet.index_calibration('ric_idx')
                    WHERE
                        queries_source = %L
                "#,
                &[&source],
            ),
        )
    };

    let (worker, _) = start_round(db);
    assert!(ends_within_30s(&worker), "the view held the round");
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(rebuilt_schedule(&conninfo), 1, "rebuilt");
    assert_eq!(calibrated_on("fallback"), 1, "on rows");

    dblink_exec(
        &conninfo,
        "ALTER INDEX ric_idx SET (calibration_queries = \
         'public.ric_sample')",
    );
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the next round ended");
    assert_eq!(calibrated_on("table"), 1, "the materialized view");
    drop_scratch(db);
}

/// A plain REINDEX someone holds open has the index's lock: the
/// round passes over it without waiting, its failures still counted.
#[pg_test]
fn a_round_passes_over_a_locked_index() {
    let db = "cubelet_worker_locked_idx";
    let conninfo = new_schedule(db);
    dblink_exec(
        &conninfo,
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 3,
                last_error = 'earlier'
        "#,
    );
    hold(&conninfo, &["BEGIN", "REINDEX INDEX ric_idx"]);
    let (worker, _) = start_round(db);
    let ended = ends_within_30s(&worker);
    // Nor does the ledger, for a lock taken since the round looked.
    let passed_over = dblink_i64(
        &format!("{conninfo} options='-c lock_timeout=10s'"),
        r#"
            SELECT
                (cubelet._settle_debt('ric_idx'::REGCLASS)
                IS NULL)::INTEGER::BIGINT
        "#,
    );
    release();
    assert!(ended, "the round waited for the index");
    assert_eq!(passed_over, 1);
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(
        scheduled_where(
            &conninfo,
            "attempts = 3 AND last_error = 'earlier' \
             AND last_checked_at IS NULL"
        ),
        1
    );
    drop_scratch(db);
}

/// [`drifted_schedule`] with nothing due, whatever its debt.
fn idle_schedule(db: &str) -> String {
    let (conninfo, _) = drifted_schedule(db);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('ric_idx', \
         'infinity'); END $d$",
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
        &format_sql(
            "CREATE INDEX %I ON ric USING cubelet %s; UPDATE \
             pg_index SET indisvalid = FALSE WHERE indexrelid = \
             %L::REGCLASS",
            &[&name, &spec, &name],
        ),
    );
}

/// Which of `names` are indexes, comma-separated.
fn existing(
    conninfo: &str,
    names: &[&str],
) -> String {
    let names: Vec<String> =
        names.iter().map(|n| n.to_string()).collect();

    // The remote query, its names a literal: format()'s %L.
    Spi::get_one_with_args::<String>(
        r#"
            SELECT v
            FROM dblink($1,
                FORMAT($f$SELECT coalesce(string_agg(relname,
                ',' ORDER BY relname COLLATE "C"),
                '') FROM pg_class WHERE relname = ANY (%L::NAME[])$f$,
                $2::TEXT[])) AS t(v TEXT)
        "#,
        &[conninfo.into(), names.into()],
    )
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
        r#"
            ALTER TABLE ric ADD COLUMN e2 VECTOR(16);

            UPDATE ric
            SET
                e2 = embedding
        "#,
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
         cubelet.schedule_maintenance('ric_idx_ccold', \
         'infinity'); END $d$",
    );
    dblink_exec(
        &conninfo,
        "CREATE INDEX ric_idx_ccnew2 ON ric USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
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
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = off",
            &[&db],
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
        &format_sql(
            r#"
                ALTER DATABASE %I SET cubelet.auto_maintain = on;

                ALTER DATABASE %I SET cubelet.maintain_concurrently
                    = off
            "#,
            &[&db, &db],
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

/// A dead copy stays while another session has the lock of a build
/// on its table: the round does not wait for it, as a drop's wait
/// could end a client's `REINDEX CONCURRENTLY` with a deadlock.
#[pg_test]
fn a_round_leaves_a_dead_copy_beside_a_builds_lock() {
    let db = "cubelet_worker_dead_lock";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN SHARE UPDATE EXCLUSIVE MODE"],
    );
    let (worker, pid) = start_round(db);
    let waits = format_sql(
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                NOT granted
                AND pid = %L
        "#,
        &[&pid],
    );
    let mut waited = 0;
    while worker.pid().is_ok() {
        waited += dblink_i64(&conninfo, &waits);
        Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
    }
    release();
    worker.wait_for_shutdown().expect("the round ended");
    assert_eq!(waited, 0, "the round waited for the lock");
    assert_eq!(invalid_indexes(&conninfo), 1, "left");

    a_round(db);
    assert_eq!(invalid_indexes(&conninfo), 0, "dropped");
    drop_scratch(db);
}

/// A `REINDEX TABLE CONCURRENTLY` reports its TOAST table once past
/// the table's own indexes, with their copies still invalid.
#[pg_test]
fn a_round_spares_a_copy_while_its_toast_table_builds() {
    let db = "cubelet_worker_toast";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    let toast_index = Spi::get_one_with_args::<String>(
        r#"
            SELECT v
            FROM dblink($1, $2) AS t(v TEXT)
        "#,
        &[
            conninfo.as_str().into(),
            r#"
                SELECT relname::TEXT
                FROM pg_class
                WHERE
                    oid = (
                              SELECT indexrelid
                              FROM pg_index
                              WHERE
                                  indrelid = (
                                                 SELECT reltoastrelid
                                                 FROM pg_class
                                                 WHERE
                                                     relname = 'ric'
                                             )
                          )
            "#
            .into(),
        ],
    )
    .expect("the TOAST index")
    .expect("ric has a TOAST table");
    hold(&conninfo, &OLD_SNAPSHOT);
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('cic', $1),
                dblink_send_query('cic', $2)
        "#,
        &[
            conninfo.as_str().into(),
            format_sql(
                "REINDEX INDEX CONCURRENTLY pg_toast.%I",
                &[&toast_index],
            )
            .into(),
        ],
    )
    .expect("start the TOAST REINDEX");
    wait_for_build(&conninfo, "phase = 'waiting for old snapshots'");
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    let kept = existing(&conninfo, &["ric_idx_ccnew"]);
    release();
    wait_for_build(&conninfo, "false");
    Spi::run(
        r#"
            SELECT r
            FROM dblink_get_result('cic') AS t(r TEXT);

            SELECT dblink_disconnect('cic')
        "#,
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
        &format_sql(
            "CREATE INDEX %I ON ric USING cubelet %s; DO $d$ BEGIN \
             PERFORM cubelet.schedule_maintenance(%L, \
             'infinity'); END $d$",
            &[&long, &RIC_IDX, &long],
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

    crate::worker::test_end_pauses();

    // A longer lock_timeout is capped too.
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET lock_timeout = '10min'",
            &[&db],
        ),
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
    crate::worker::test_end_pauses();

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
    wait_until(&conninfo, WAITING_FOR_A_LOCK, &[&pid]);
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
    let conninfo = new_schedule(db);
    // Due: its rebuild leaves the copy, and waits for no build.
    dblink_exec(&conninfo, &owe_sql("ric_idx"));
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(&conninfo, &OLD_SNAPSHOT);
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('cic', $1),
                dblink_send_query('cic', $2)
        "#,
        &[
            conninfo.as_str().into(),
            format_sql(
                "CREATE INDEX CONCURRENTLY ric_x ON ric USING \
                 cubelet %s",
                &[&RIC_IDX],
            )
            .into(),
        ],
    )
    .expect("start the build");
    wait_for_build(&conninfo, "phase = 'waiting for old snapshots'");
    let (worker, pid) = start_round(db);
    let waits = format_sql(
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                pid = %L
                AND NOT granted
        "#,
        &[&pid],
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
    let passed_over =
        || scheduled_where(&conninfo, "attempts = 0 AND debt > 0");
    let concurrent = passed_over();
    let concurrently = |on: &str| {
        dblink_exec(
            &conninfo,
            &format_sql(
                "ALTER DATABASE %I SET cubelet.maintain_concurrently \
                 = %L",
                &[&db, &on],
            ),
        );
    };
    // Nor does a plain REINDEX wait, all writers behind it.
    concurrently("off");
    let (plain, _) = start_round(db);
    let ended = ends_within_30s(&plain);
    let plainly = passed_over();
    concurrently("on");
    release();
    assert!(ended, "a plain REINDEX waits for the build");
    worker.wait_for_shutdown().expect("the round ended");
    wait_for_build(&conninfo, "false");
    Spi::run(
        r#"
            SELECT r
            FROM dblink_get_result('cic') AS t(r TEXT);

            SELECT dblink_disconnect('cic')
        "#,
    )
    .expect("the build ended");
    assert!(!waited, "the round tried to drop the copy");
    assert_eq!(kept, "ric_idx_ccnew", "kept during the build");
    assert_eq!((concurrent, plainly), (1, 1), "none counted");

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
        r#"
            CREATE INDEX ric_idx_lookalike ON ric
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            UPDATE pg_index
            SET
                indisvalid = FALSE
            WHERE
                indexrelid = 'ric_idx_lookalike'::REGCLASS
        "#,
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
        &format_sql(
            "ALTER DATABASE %I SET cubelet.maintain_concurrently = \
             off",
            &[&db],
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
        r#"
            CREATE INDEX stale_idx ON stale
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            DO $d$ BEGIN PERFORM
                cubelet.schedule_maintenance('stale_idx',
                3); END $d$
        "#,
    );
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('stale_hold', $1),
                dblink_connect('stale_ric', $1)
        "#,
        &[conninfo.as_str().into()],
    )
    .expect("connect");
    for sql in [
        "BEGIN ISOLATION LEVEL REPEATABLE READ",
        "DO $d$ BEGIN PERFORM 1; END $d$",
    ] {
        Spi::run_with_args(
            "SELECT dblink_exec('stale_hold', $1)",
            &[sql.into()],
        )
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
        r#"
            SELECT
                dblink_disconnect('stale_hold'),
                dblink_disconnect('stale_ric')
        "#,
    )
    .expect("disconnect");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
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
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('ccold_hold', $1),
                dblink_connect('ccold_ric', $1)
        "#,
        &[conninfo.as_str().into()],
    )
    .expect("connect");
    for sql in ["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"] {
        Spi::run_with_args(
            "SELECT dblink_exec('ccold_hold', $1)",
            &[sql.into()],
        )
        .expect("the holder's lock");
    }
    let pid = Spi::get_one::<i32>(
        r#"
            SELECT v
            FROM dblink('ccold_ric',
                'SELECT pg_backend_pid()') AS t(v INTEGER)
        "#,
    )
    .expect("the REINDEX backend")
    .unwrap();
    Spi::run(
        "SELECT dblink_send_query('ccold_ric', 'REINDEX INDEX \
         CONCURRENTLY ric_idx')",
    )
    .expect("start the REINDEX");
    let waiting = format_sql(
        r#"
            SELECT COUNT(*)
            FROM pg_stat_progress_create_index
            WHERE
                pid = %L
                AND phase = 'waiting for readers before marking dead'
        "#,
        &[&pid],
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
    Spi::run_with_args("SELECT pg_cancel_backend($1)", &[pid.into()])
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
        r#"
            SELECT
                dblink_exec('ccold_hold', 'COMMIT'),
                dblink_disconnect('ccold_hold'),
                dblink_disconnect('ccold_ric')
        "#,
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
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid = %L::REGCLASS
                "#,
                &[&index],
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
        &format_sql("ALTER INDEX ric_idx RENAME TO %I", &[&long]),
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
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('cic', $1),
                dblink_connect('hold', $1)
        "#,
        &[conninfo.as_str().into()],
    )
    .expect("connect the builder and the holder");
    for sql in [
        "BEGIN",
        r#"
            INSERT INTO cic_doc
            SELECT
                0,
                embedding
            FROM cic_doc
            LIMIT 1
        "#,
    ] {
        Spi::run_with_args(
            "SELECT dblink_exec('hold', $1)",
            &[sql.into()],
        )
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
        r#"
            SELECT COUNT(*)
            FROM cubelet.doctor()
            WHERE
                check_name = 'index_format'
                AND status = 'ok'
        "#,
    );
    Spi::run(
        r#"
            SELECT
                dblink_exec('hold', 'COMMIT'),
                dblink_disconnect('hold')
        "#,
    )
    .expect("release the holder");
    wait_for_build(&conninfo, "false");
    Spi::run("SELECT dblink_disconnect('cic')").expect("disconnect");
    assert_eq!(status, 1, "the index being built is not unreadable");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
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
    dblink_exec(
        &here,
        &format_sql("DROP ROLE IF EXISTS %I", &[&blocked]),
    );
    dblink_exec(&here, &format_sql("CREATE ROLE %I", &[&blocked]));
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
        &format_sql(
            r#"
                DO $d$ BEGIN PERFORM
                    cubelet.schedule_maintenance('ric_b_idx');
                    END $d$;

                ALTER TABLE ric_b OWNER TO %I
            "#,
            &[&blocked],
        ),
    );
    dblink_exec(&conninfo, &owe_sql("ric_b_idx"));
    // The REINDEX of ric_b waits for this lock, and times out.
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET lock_timeout = '500ms'",
            &[&db],
        ),
    );
    Spi::run_with_args(
        "SELECT dblink_connect('two_hold', $1)",
        &[conninfo.as_str().into()],
    )
    .expect("connect the holder");
    for sql in
        ["BEGIN", "LOCK TABLE ric_b IN SHARE UPDATE EXCLUSIVE MODE"]
    {
        Spi::run_with_args(
            "SELECT dblink_exec('two_hold', $1)",
            &[sql.into()],
        )
        .expect("the holder's lock");
    }
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
    Spi::run(
        r#"
            SELECT
                dblink_exec('two_hold', 'COMMIT'),
                dblink_disconnect('two_hold')
        "#,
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
    dblink_exec(&here, &format_sql("DROP ROLE %I", &[&blocked]));
}

/// A scratch database `db` whose `gate_idx` is scheduled at a
/// growth threshold of 3,
/// and a `REINDEX INDEX CONCURRENTLY` of it on connection `cic`
/// that has dropped the index it copied and not yet moved the
/// schedule: an event trigger that fires before pg_cubelet's waits
/// there for [`release`].
fn a_reindex_held_before_its_carry(db: &str) -> String {
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "gate", 1_000);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX gate_idx ON gate
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            DO $d$ BEGIN PERFORM
                cubelet.schedule_maintenance('gate_idx', 3); END $d$
        "#,
    );
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = on",
            &[&db],
        ),
    );
    // Event triggers fire in name order.
    dblink_exec(
        &conninfo,
        "CREATE FUNCTION a_gate() RETURNS event_trigger LANGUAGE \
         plpgsql AS $f$ BEGIN PERFORM pg_advisory_lock(4242); \
         PERFORM pg_advisory_unlock(4242); END $f$; CREATE EVENT \
         TRIGGER a_gate ON ddl_command_end WHEN TAG IN ('REINDEX') \
         EXECUTE FUNCTION a_gate()",
    );
    hold(
        &conninfo,
        &["DO $d$ BEGIN PERFORM pg_advisory_lock(4242); END $d$"],
    );
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('cic', $1),
                dblink_send_query('cic',
                    'REINDEX INDEX CONCURRENTLY gate_idx')
        "#,
        &[conninfo.as_str().into()],
    )
    .expect("start the REINDEX");
    // In this database: another test's gate waits on the same key.
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM
                pg_locks AS l
            JOIN
                pg_database AS d
                ON d.oid = l.database
            WHERE
                l.locktype = 'advisory'
                AND l.objid = 4242
                AND NOT l.granted
                AND d.datname = current_database()
        "#,
        &[],
    );

    conninfo
}

/// Lets [`a_reindex_held_before_its_carry`]'s REINDEX end; an ERROR
/// of it is raised here.
fn end_the_held_reindex() {
    release();
    the_reindex_ends();
}

/// Waits for the REINDEX on `cic`, released: an ERROR of it is
/// raised here.
fn the_reindex_ends() {
    Spi::run(
        r#"
            SELECT r
            FROM dblink_get_result('cic') AS t(r TEXT);

            SELECT dblink_disconnect('cic')
        "#,
    )
    .expect("the REINDEX ended");
}

/// Every schedule of `conninfo`'s database, its index gone or not.
fn all_schedules(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
        "#,
    )
}

/// One worker round of `db`, to its end.
fn a_round(db: &str) {
    let (worker, _) = start_round(db);
    worker.wait_for_shutdown().expect("the round ended");
}

/// `gate_idx`'s schedules at `threshold`.
fn gate_schedules(
    conninfo: &str,
    threshold: f64,
) -> i64 {
    dblink_i64(
        conninfo,
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
                WHERE
                    index_relid = 'gate_idx'::REGCLASS
                    AND debt_threshold = %L
            "#,
            &[&threshold],
        ),
    )
}

/// A `REINDEX CONCURRENTLY` drops the index it copied before its
/// trigger moves the schedule, in another transaction: a worker
/// round in between leaves the schedule to it, and that of an
/// index dropped for good to the round after the REINDEX.
#[pg_test]
fn a_round_leaves_a_gone_schedule_to_a_running_reindex() {
    let db = "cubelet_carry_round";
    let conninfo = a_reindex_held_before_its_carry(db);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX gone_idx ON gate
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 200);

            DO $d$ BEGIN PERFORM
                cubelet.schedule_maintenance('gone_idx',
                3); END $d$;

            DROP INDEX gone_idx
        "#,
    );
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 2, "none purged yet");
    end_the_held_reindex();
    assert_eq!(
        gate_schedules(&conninfo, 3.0),
        1,
        "the schedule followed the REINDEX"
    );
    a_round(db);
    assert_eq!(
        (gate_schedules(&conninfo, 3.0), all_schedules(&conninfo)),
        (1, 1),
        "the dropped index's is purged once no REINDEX runs"
    );
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A copy scheduled before the REINDEX's trigger runs keeps its
/// own schedule, and the REINDEX succeeds.
#[pg_test]
fn a_reindex_carries_no_schedule_onto_a_scheduled_copy() {
    let db = "cubelet_carry_twice";
    let conninfo = a_reindex_held_before_its_carry(db);
    dblink_exec(
        &conninfo,
        "DO $d$ BEGIN PERFORM \
         cubelet.schedule_maintenance('gate_idx', 4); END $d$",
    );
    end_the_held_reindex();
    assert_eq!(
        (gate_schedules(&conninfo, 4.0), all_schedules(&conninfo)),
        (1, 2),
        "the copy's own schedule stands, the other is left"
    );
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// As above, the copy's schedule committed only while the trigger
/// waits for it.
#[pg_test]
fn a_reindex_carries_no_schedule_onto_a_copy_scheduled_meanwhile() {
    let db = "cubelet_carry_open";
    let conninfo = a_reindex_held_before_its_carry(db);
    Spi::run_with_args(
        r#"
            SELECT
                dblink_connect('sch', $1),
                dblink_exec('sch', 'BEGIN'),
                dblink_exec('sch', $2)
        "#,
        &[
            conninfo.as_str().into(),
            "DO $d$ BEGIN PERFORM \
             cubelet.schedule_maintenance('gate_idx', 4); END $d$"
                .into(),
        ],
    )
    .expect("schedule the copy, uncommitted");
    release();
    // The trigger's UPDATE waits for the open transaction.
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM
                pg_locks AS l
            JOIN
                pg_stat_activity AS a
                USING (pid)
            WHERE
                l.locktype = 'transactionid'
                AND NOT l.granted
                AND a.datname = current_database()
        "#,
        &[],
    );
    Spi::run(
        r#"
            SELECT
                dblink_exec('sch', 'COMMIT'),
                dblink_disconnect('sch')
        "#,
    )
    .expect("commit the copy's schedule");
    the_reindex_ends();
    assert_eq!(
        (gate_schedules(&conninfo, 4.0), all_schedules(&conninfo)),
        (1, 2),
        "the copy's own schedule stands, the other is left"
    );
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A session that shows no statement (`track_activities` off) may
/// be running a `REINDEX CONCURRENTLY`: a round purges nothing
/// beside it, and the round after it has gone does.
#[pg_test]
fn a_round_purges_nothing_beside_a_session_without_statements() {
    let db = "cubelet_purge_blind";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "blind", 1_000);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX blind_idx ON blind
                USING cubelet (embedding vector_l2_ops);

            DO $d$ BEGIN PERFORM
                cubelet.schedule_maintenance('blind_idx',
                3); END $d$;

            DROP INDEX blind_idx
        "#,
    );
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.auto_maintain = on",
            &[&db],
        ),
    );
    hold(&conninfo, &["SET track_activities = off"]);
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 1, "left beside it");
    release();
    // Its backend is gone, not only its connection.
    wait_until(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT 1
                WHERE
                    NOT EXISTS (
                            SELECT 1
                            FROM pg_stat_activity
                            WHERE
                                datname = current_database()
                                AND state = 'disabled'
                        )
            ) AS gone
        "#,
        &[],
    );
    a_round(db);
    assert_eq!(all_schedules(&conninfo), 0, "purged after it");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// The lookup of the index a copy copies leaves the build's
/// progress report, which a subtransaction's rollback would end:
/// a round reads it to spare a running build's copy.
#[pg_test]
fn the_copied_index_lookup_keeps_the_builds_progress() {
    use pg_sys::ProgressCommandType::{
        PROGRESS_COMMAND_CREATE_INDEX as CREATE,
    };

    let reports = || {
        // SAFETY: this backend's own status entry, which only it
        // writes.
        unsafe { (*pg_sys::MyBEEntry).st_progress_command == CREATE }
    };
    // SAFETY: this backend's own report, ended below.
    unsafe {
        pg_sys::pgstat_progress_start_command(
            CREATE,
            pg_sys::InvalidOid,
        );
    }
    assert!(reports(), "track_activities is on");
    crate::maintain::note_concurrent_copy(pg_sys::InvalidOid);
    let kept = reports();
    // SAFETY: as above.
    unsafe { pg_sys::pgstat_progress_end_command() };
    assert!(kept, "the lookup ended the build's progress report");
}

/// A cancel that lands in a copy's lookup of the index it copies
/// ends the `REINDEX CONCURRENTLY`: it is no failed lookup to warn
/// about and go on from.
#[pg_test]
fn a_cancel_in_the_copied_index_lookup_is_raised() {
    let caught = crate::guard::rolled_back_caught(|| {
        // SAFETY: this backend's own flags, as a cancel's signal
        // handler sets them: the lookup's first interrupt check
        // raises it.
        unsafe {
            pg_sys::QueryCancelPending = 1;
            pg_sys::InterruptPending = 1;
        }
        crate::maintain::note_concurrent_copy(pg_sys::InvalidOid);
    })
    .expect_err("the cancel is raised");
    assert_eq!(
        caught.code,
        PgSqlErrorCode::ERRCODE_QUERY_CANCELED,
        "message = {}",
        caught.message
    );
}

/// A copy's lookup that fails, here for a role that may not read
/// `pg_index`, warns that the schedule stays behind: the REINDEX
/// goes on.
#[pg_test]
fn a_failed_copied_index_lookup_warns() {
    run_sql("CREATE ROLE carry_no_catalog");
    run_sql("REVOKE SELECT ON pg_catalog.pg_index FROM PUBLIC");
    run_sql("SET ROLE carry_no_catalog");
    let (_, reports) = capture_reports(|| {
        crate::maintain::note_concurrent_copy(pg_sys::InvalidOid);
    });
    run_sql("RESET ROLE");
    let warnings: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.elevel == pg_sys::WARNING as i32)
        .collect();
    assert_eq!(warnings.len(), 1, "{reports:?}");
    let warning = warnings[0];
    assert_eq!(
        warning.message,
        "pg_cubelet: the copied index's maintenance schedule will \
         not move: permission denied for table pg_index"
    );
    assert_eq!(
        warning.hint,
        "if the index was scheduled, run \
         cubelet.schedule_maintenance(idx) on it again after the \
         REINDEX; cubelet.maintenance_status() lists the schedules"
    );
}

/// Another session's temporary index is none of
/// `cubelet.doctor()`'s: its pages are in that backend's own
/// buffers, and reading them raises.
#[pg_test]
fn doctor_passes_over_another_sessions_temporary_index() {
    let db = "cubelet_doctor_temp";
    let conninfo = concurrent_db(db);
    hold(
        &conninfo,
        &[
            r#"
                CREATE TEMP TABLE doc_temp (
                    id BIGINT,
                    embedding VECTOR(3)
                )
            "#,
            r#"
                INSERT INTO doc_temp
                VALUES
                    (1, '[1,2,3]')
            "#,
            "CREATE INDEX doc_temp_idx ON doc_temp USING cubelet \
             (embedding vector_l2_ops)",
        ],
    );
    // How many `index_format` rows read `indexes` indexes, all
    // readable.
    let reads = |indexes: u32| {
        format_sql(
            r#"
                SELECT COUNT(*)
                FROM cubelet.doctor()
                WHERE
                    check_name = 'index_format'
                    AND status = 'ok'
                    AND detail LIKE %L || ' pg_cubelet index(es)%%'
            "#,
            &[&indexes],
        )
    };
    let others = dblink_i64(&conninfo, &reads(0));
    let its_own = Spi::get_one_with_args::<i64>(
        r#"
            SELECT v
            FROM dblink('ric_hold', $1) AS t(v BIGINT)
        "#,
        &[reads(1).into()],
    )
    .expect("doctor in the index's session");
    release();
    assert_eq!(others, 1, "the other session's index is not listed");
    assert_eq!(its_own, Some(1), "its own session's is");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// `cubelet.maintenance_status()` lists a schedule of another
/// session's temporary index, whose pages only that session reads,
/// without its drift. `schedule_maintenance` makes no such schedule.
#[pg_test]
fn maintenance_status_lists_another_sessions_temporary_index() {
    let db = "cubelet_status_temp";
    let conninfo = concurrent_db(db);
    hold(
        &conninfo,
        &[
            r#"
                CREATE TEMPORARY TABLE st_temp (
                    embedding VECTOR(3)
                )
            "#,
            "CREATE INDEX st_temp_idx ON st_temp USING cubelet \
             (embedding vector_l2_ops)",
            r#"
                INSERT INTO cubelet.index_maintenance (index_relid,
                    debt_threshold, scheduled_by)
                VALUES
                    ('st_temp_idx'::REGCLASS, 1,
                        CURRENT_USER::REGROLE)
            "#,
        ],
    );
    let listed = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.maintenance_status()
            WHERE
                index_name = 'st_temp_idx'
                AND total IS NULL
        "#,
    );
    release();
    assert_eq!(listed, 1);
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// An index locked against a read (a `REINDEX` in an open
/// transaction here) is a warning that names it: `cubelet.doctor()`
/// neither waits for it nor passes it as read.
#[pg_test]
fn doctor_warns_of_an_index_locked_against_it() {
    let db = "cubelet_doctor_busy";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "doc_busy", 100);
    dblink_exec(
        &conninfo,
        "CREATE INDEX doc_busy_idx ON doc_busy USING cubelet \
         (embedding vector_l2_ops)",
    );
    hold(&conninfo, &["BEGIN", "REINDEX INDEX doc_busy_idx"]);
    let warned = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.doctor()
            WHERE
                check_name = 'index_format'
                AND status = 'warn'
                AND detail
                    = 'locked, not checked: public.doc_busy_idx'
        "#,
    );
    release();
    assert_eq!(warned, 1, "the locked index is named, unread");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A load not committed yet counts as new rows, and a calibration
/// cannot see them: the worker looks once more when the transactions
/// of that moment have ended, and not again.
#[pg_test]
fn a_calibration_during_a_load_is_repeated_after_it() {
    let db = "cubelet_worker_load";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "load", 3_000);
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX load_idx ON load
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 100);

            DO $d$ BEGIN
                PERFORM cubelet.schedule_maintenance('load_idx');
            END $d$
        "#,
    );
    let settle = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT cubelet._settle_debt('load_idx'::REGCLASS)
                    ::INT::BIGINT
            "#,
        );
    };
    let looks_again = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(calibrate_after)
                FROM cubelet.index_maintenance
            "#,
        )
    };
    // The records it counted in the lists.
    let counted = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COALESCE(calibrated_records, 0)
                FROM cubelet.index_maintenance
            "#,
        )
    };
    settle();
    assert_eq!((counted(), looks_again()), (0, 0), "no row is new");

    hold(
        &conninfo,
        &[
            "BEGIN",
            r#"
                INSERT INTO load
                SELECT
                    id + 3000,
                    embedding
                FROM load
                WHERE
                    id <= 1500
            "#,
        ],
    );
    settle();
    assert_eq!((counted(), looks_again()), (4_500, 1), "a third is");
    // More rows, too few to look for themselves.
    dblink_exec(
        &conninfo,
        "INSERT INTO load SELECT id + 9000, embedding FROM load \
         WHERE id <= 10",
    );
    settle();
    assert_eq!((counted(), looks_again()), (4_500, 1), "it runs on");
    release();

    // Other tests' transactions run on, in other databases.
    let ended = || {
        dblink_exec(
            &conninfo,
            r#"
                UPDATE cubelet.index_maintenance
                SET
                    calibrate_after = 0
            "#,
        );
    };
    ended();
    settle();
    assert_eq!((counted(), looks_again()), (4_510, 0), "looked");

    // Many dead rows are not a load: one more look, no third.
    dblink_exec(&conninfo, "DELETE FROM load WHERE id % 3 = 0");
    dblink_exec(
        &conninfo,
        "INSERT INTO load SELECT id + 20000, embedding FROM load \
         WHERE id <= 2250",
    );
    settle();
    let then = counted();
    assert_eq!(looks_again(), 1);
    dblink_exec(
        &conninfo,
        "INSERT INTO load SELECT id + 30000, embedding FROM load \
         WHERE id <= 10",
    );
    ended();
    settle();
    assert_eq!(looks_again(), 0);
    assert_eq!(counted(), then, "it saw too few to count from");
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// TEST-ONLY: runs a round's checks in this session, and says whether
/// that took a transaction id: 1, or 0.
#[pg_extern]
fn round_takes_an_xid() -> i64 {
    crate::maintain::due_round();

    // SAFETY: reads backend state.
    let xid = unsafe { pg_sys::GetTopTransactionIdIfAny() };

    i64::from(xid != pg_sys::InvalidTransactionId)
}

/// Nor does a round take a transaction id for an index that is due
/// and left to its owner, once it has warned of it.
#[pg_test]
fn an_idle_round_takes_no_transaction_id() {
    let db = "cubelet_worker_idle_xid";
    let (conninfo, _) = drifted_schedule(db);
    for _ in 0..3 {
        a_round(db);
    }
    let takes =
        || dblink_i64(&conninfo, "SELECT tests.round_takes_an_xid()");
    assert_eq!(takes(), 0, "nothing to do");

    dblink_exec(
        &conninfo,
        "UPDATE cubelet.index_maintenance SET debt = 10",
    );
    assert_eq!(takes(), 1, "premise: it warns");
    assert_eq!(takes(), 0, "warned of");
    drop_scratch(db);
}

/// A round that finds nothing to do writes nothing, and locks no
/// schedule's row: on an idle server each would take a transaction
/// id and WAL, every other second.
#[pg_test]
fn an_idle_round_writes_no_schedule() {
    let db = "cubelet_worker_idle";
    let (conninfo, _) = drifted_schedule(db);
    // Rebuilds it, then opens the new file's ledger and tests it.
    for _ in 0..3 {
        a_round(db);
    }
    let row = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT
                    xmin::TEXT::BIGINT * 1000000000
                    + xmax::TEXT::BIGINT
                FROM cubelet.index_maintenance
            "#,
        )
    };
    let before = row();
    a_round(db);
    assert_eq!(row(), before, "the row was written or locked");

    // What is news is written still.
    for stale in [
        "attempts = 1",
        "last_error = 'passed since'",
        "last_drift_fraction = 0.5",
        "last_checked_at = NOW() - INTERVAL '2 hours'",
    ] {
        dblink_exec(
            &conninfo,
            &format_sql(
                "UPDATE cubelet.index_maintenance SET %s",
                &[&stale],
            ),
        );
        a_round(db);
        assert_eq!(
            scheduled_where(
                &conninfo,
                "attempts = 0 AND last_error IS NULL AND \
                 last_drift_fraction = 0 AND last_checked_at > \
                 NOW() - INTERVAL '1 hour'",
            ),
            1,
            "{stale}"
        );
    }
    drop_scratch(db);
}

/// An ERROR no step of a check expects is that index's failure, and
/// counts: it ended the worker, whose successor began with the same
/// index and never came to the next.
#[pg_test]
fn a_check_that_raises_fails_its_index_alone() {
    let db = "cubelet_worker_broken";
    let conninfo = idle_schedule(db);
    dblink_exec(
        &conninfo,
        &format_sql(
            "CREATE INDEX zzz_idx ON ric USING cubelet %s; DO $d$ \
             BEGIN PERFORM cubelet.schedule_maintenance('zzz_idx', \
             'infinity'); END $d$; UPDATE cubelet.index_maintenance \
             SET last_checked_at = NULL",
            &[&RIC_IDX],
        ),
    );
    // Recording a check of the first index raises, a failure not.
    dblink_exec(
        &conninfo,
        r#"
            CREATE FUNCTION broken() RETURNS TRIGGER
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                RAISE EXCEPTION 'broken on purpose';
            END
            $f$;

            CREATE TRIGGER broken
                BEFORE UPDATE ON cubelet.index_maintenance
                FOR EACH ROW
                WHEN (NEW.index_relid = 'ric_idx'::REGCLASS
                    AND NEW.last_error IS NULL)
                EXECUTE FUNCTION broken()
        "#,
    );
    a_round(db);
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'ric_idx'::REGCLASS AND attempts = 1 AND \
             last_error = 'broken on purpose'",
        ),
        1,
        "counted"
    );
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'zzz_idx'::REGCLASS AND attempts = 0 AND \
             last_checked_at IS NOT NULL",
        ),
        1,
        "the next was checked"
    );

    // One that can pass is shown and not counted.
    dblink_exec(
        &conninfo,
        r#"
            CREATE OR REPLACE FUNCTION broken() RETURNS TRIGGER
                LANGUAGE plpgsql
                AS $f$
            BEGIN
                RAISE EXCEPTION 'full for now'
                    USING ERRCODE = 'disk_full';
            END
            $f$;

            UPDATE cubelet.index_maintenance
            SET
                attempts = 0,
                last_error = 'an older one',
                last_checked_at = NULL
        "#,
    );
    a_round(db);
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'ric_idx'::REGCLASS AND attempts = 0 AND \
             last_error = 'full for now'",
        ),
        1,
        "not counted"
    );
    assert_eq!(
        scheduled_where(
            &conninfo,
            "index_relid = 'zzz_idx'::REGCLASS AND last_error IS \
             NULL AND last_checked_at IS NOT NULL",
        ),
        1,
        "the next was checked"
    );
    drop_scratch(db);
}

/// A drop whose wait ran out is not tried again by the next rounds,
/// nor by the worker that follows one that exits idle: each try holds
/// them up for the whole wait.
#[pg_test]
fn a_blocked_drop_holds_up_one_round_only() {
    let db = "cubelet_worker_drop_pause";
    let conninfo = idle_schedule(db);
    invalid_index(&conninfo, "ric_idx_ccnew", RIC_IDX);
    hold(
        &conninfo,
        &["BEGIN", "LOCK TABLE ric IN ACCESS SHARE MODE"],
    );
    let began = std::time::Instant::now();
    for _ in 0..2 {
        let (worker, _) = start_rounds(db, 2);
        worker.wait_for_shutdown().expect("the rounds ended");
    }
    let took = began.elapsed().as_secs();
    release();
    assert_eq!(invalid_indexes(&conninfo), 1, "premise: blocked");
    assert!((4..10).contains(&took), "one wait of 5 s: {took} s");
    drop_scratch(db);
}

/// TEST-ONLY: whether a round finds `index`'s schedule held: 1, or 0.
#[pg_extern]
fn schedule_is_held(index: pg_sys::Oid) -> i64 {
    i64::from(crate::maintain::held_by_another(index))
}

/// A schedule that an open transaction changed in a savepoint it has
/// released, as a PL/pgSQL `EXCEPTION` block does, is held, though
/// the savepoint's own id is locked no more; and one it locked first.
#[pg_test]
fn a_schedule_written_in_a_savepoint_is_held() {
    let db = "cubelet_worker_savepoint";
    let conninfo = idle_schedule(db);
    let is_held = || {
        dblink_i64(
            &conninfo,
            "SELECT tests.schedule_is_held('ric_idx'::REGCLASS)",
        )
    };
    assert_eq!(is_held(), 0, "nobody's");

    let lock = "DO $d$ BEGIN PERFORM 1 FROM \
                cubelet.index_maintenance FOR SHARE; END $d$";
    let write = "UPDATE cubelet.index_maintenance SET attempts = 0";
    for sql in [
        &["BEGIN", write][..],
        &["BEGIN", "SAVEPOINT s", write, "RELEASE s"],
        // Two holders: a multixact.
        &["BEGIN", lock, "SAVEPOINT s", write, "RELEASE s"],
    ] {
        hold(&conninfo, sql);
        let held = is_held();
        release();
        assert_eq!(held, 1, "{sql:?}");
        assert_eq!(is_held(), 0, "committed: {sql:?}");
    }
    drop_scratch(db);
}

/// TEST-ONLY: `cubelet.doctor()`'s `worker` row as with a launcher
/// running: 1 if it says that the last worker was cut off, or 0.
#[pg_extern]
fn doctor_sees_a_round_cut_off() -> i64 {
    crate::doctor::TEST_LAUNCHER_RUNS.set(true);
    let (_, detail, _) = doctor_check(&doctor_rows(), "worker");
    crate::doctor::TEST_LAUNCHER_RUNS.set(false);

    i64::from(detail.contains("ended in the middle of a round"))
}

/// `cubelet.doctor()` says so of a worker that ended in the middle of
/// a round, until another ends one; not of one still in it.
#[pg_test]
fn doctor_tells_of_a_round_cut_off() {
    let db = "cubelet_worker_cut_off";
    let (conninfo, worker, pid) = hold_a_rebuild(db, "ric");
    let cut_off = || {
        dblink_i64(
            &conninfo,
            "SELECT tests.doctor_sees_a_round_cut_off()",
        )
    };
    assert_eq!(cut_off(), 0, "it runs");

    let ended = terminated_promptly(&worker, pid);
    let seen = cut_off();
    release();
    assert!(ended, "premise");
    assert_eq!(seen, 1);

    a_round(db);
    assert_eq!(cut_off(), 0, "another ended its round");
    drop_scratch(db);
}
