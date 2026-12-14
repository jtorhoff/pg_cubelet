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
/// counter stays far below the index's size.
#[pg_test]
fn concurrent_builds_list_every_live_row() {
    let conninfo = concurrent_db("cubelet_concurrent");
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
/// table rows, as at a plain REINDEX, not an ERROR.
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
    dblink_exec(
        &dblink_conninfo(),
        "DROP DATABASE cubelet_concurrent_calib WITH (FORCE)",
    );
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
    dblink_exec(
        &conninfo,
        "REINDEX INDEX CONCURRENTLY cic_sched_cos",
    );
    assert_eq!(scheduled("cic_sched_cos"), 0, "ambiguous: not moved");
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
    {
        let open = open_index_oid(am_format_oid("ivf_nolists_idx"));
        crate::engine::metapage::test_corrupt_n_lists(
            open.index(),
            0,
        );
    }
    let error = sql_error(
        "INSERT INTO ivf_nolists VALUES (301, array_fill(1::REAL, \
         ARRAY[8])::VECTOR(8))",
    );
    assert!(
        error.message.contains("n_lists 0 for a clustered index"),
        "{error:?}"
    );
}
