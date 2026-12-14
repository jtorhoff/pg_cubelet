// ===================================================================
// CREATE INDEX CONCURRENTLY / REINDEX CONCURRENTLY.
// ===================================================================

/// A fresh database for the concurrent builds, and a conninfo to it.
/// A concurrent build waits out every older snapshot in its own
/// database, and this test's transaction holds one until it ends:
/// run in this database, through `dblink`, the build would wait on
/// the test that waits on it.
fn concurrent_db() -> String {
    let here = dblink_conninfo();
    let db = "cubelet_concurrent";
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

/// Inserts, updates and deletes rows of `table` from other
/// backends while `build` runs in its own, then waits for it.
fn build_under_writes(
    conninfo: &str,
    table: &str,
    rows: i64,
    build: &str,
) {
    Spi::run(&format!("SELECT dblink_connect('cic', '{conninfo}')"))
        .expect("connect the builder");
    Spi::run(&format!(
        "SELECT dblink_send_query('cic', $q${build}$q$)"
    ))
    .expect("start the build");
    for batch in 0..4 {
        let from = rows + 1 + batch * 50;
        dblink_exec(
            conninfo,
            &format!(
                "INSERT INTO {table} SELECT g, (SELECT \
                 array_agg(cos(g * 0.11 + i)::REAL) FROM \
                 generate_series(1, 16) i)::VECTOR(16) FROM \
                 generate_series({from}, {}) g",
                from + 49
            ),
        );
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
    let result = Spi::get_one::<String>(
        "SELECT r FROM dblink_get_result('cic') AS t(r TEXT)",
    );
    Spi::run("SELECT dblink_disconnect('cic')")
        .expect("disconnect the builder");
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
/// counter stays far below the index's size.
#[pg_test]
fn concurrent_builds_list_every_live_row() {
    let conninfo = concurrent_db();
    for (table, rows, with) in [
        ("cic_flat", 2_000, "small_n_threshold = 10000, seed = 3"),
        ("cic_ivf", 20_000, "small_n_threshold = 100, seed = 3"),
    ] {
        concurrent_table(&conninfo, table, rows);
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
        let drift = dblink_i64(
            &conninfo,
            &format!(
                "SELECT inserted_since_build FROM \
                 cubelet.index_drift('{index}')"
            ),
        );
        // 200 inserts, and each of 4 updates rewrites at most one
        // row in 97: a re-insert of the table would be `rows`.
        let written = 200 + 4 * ((rows + 200 + 96) / 97);
        assert!(
            drift <= written,
            "{index}: {drift} inserts since the build, at most the \
             {written} rows written during it"
        );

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
    }
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent WITH (FORCE)",
    );
}

/// An empty table builds a flat index whose one chain has a head:
/// the first insert appends to it and VACUUM sweeps it.
#[pg_test]
fn an_empty_flat_index_lists_its_first_rows() {
    install_am_opclasses();
    Spi::run(
        "CREATE TABLE cic_empty (id BIGINT, embedding VECTOR(8)); \
         CREATE INDEX cic_empty_idx ON cic_empty USING cubelet \
         (embedding vector_l2_ops)",
    )
    .expect("an empty flat index");
    assert!(index_meta("cic_empty_idx").is_flat);
    Spi::run(
        "INSERT INTO cic_empty SELECT g, array_fill(g::REAL, \
         ARRAY[8])::VECTOR(8) FROM generate_series(1, 3) g",
    )
    .expect("insert");
    let listed = Spi::get_one::<i64>(
        "SELECT sum(n_records)::BIGINT FROM \
         cubelet._debug_list_pages('cic_empty_idx')",
    )
    .expect("list pages")
    .expect("a chain");
    assert_eq!(listed, 3);
}
