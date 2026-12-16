// =========================================================================
// The native engine (`engine::*`).
// =========================================================================

/// A `dblink` conninfo back at this cluster. `dblink_exec` runs SQL
/// in a new, autocommitting backend: a `#[pg_test]` body is one
/// transaction that is always rolled back, so only this makes state
/// visible to other backends (and runs `ALTER SYSTEM` outside a
/// transaction block).
fn dblink_conninfo() -> String {
    Spi::run("CREATE EXTENSION IF NOT EXISTS dblink")
        .expect("create dblink");
    let port = Spi::get_one::<String>("SHOW port")
        .expect("show port")
        .unwrap();
    let dbname =
        Spi::get_one::<String>("SELECT current_database()::TEXT")
            .expect("current_database")
            .unwrap();
    let user = Spi::get_one::<String>("SELECT CURRENT_USER::TEXT")
        .expect("current_user")
        .unwrap();
    format!("host=127.0.0.1 port={port} dbname={dbname} user={user}")
}

/// Runs `sql` to completion through [`dblink_conninfo`]'s
/// standalone, autocommitting connection — panics with `sql`
/// and the error on failure, so a broken fixture step is easy
/// to place.
fn dblink_exec(
    conninfo: &str,
    sql: &str,
) {
    Spi::run(&format!(
        "SELECT dblink_exec('{conninfo}', $ddl${sql}$ddl$)"
    ))
    .unwrap_or_else(|e| {
        panic!("dblink_exec failed for {sql:?}: {e}")
    });
}

#[pg_test]
fn am_build_and_scan_recall_smoke() {
    install_am_opclasses();
    let table = "am_recall_smoke";
    let dim = 64;
    let n = 10_000;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");

    let vectors = deterministic_clustered_vectors(42, n, dim, 20);
    bulk_insert_vectors(table, &vectors);

    // `seed` pinned so the recall bar doesn't re-roll per run (auto
    // seeds from the clock). n = 10_000 is the default
    // small_n_threshold, so this takes the IVF path.
    // rescore_multiplier = 10: in 20 tight clusters of 500 rows the
    // estimate can't rank inside a cluster, so the pool must hold
    // most of it (at 3, recall@10 is 0.805).
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (seed = 42, \
         rescore_multiplier = 10)"
    ))
    .expect("create pg_cubelet index");

    let num_queries = 20;
    let mut total_recall = 0.0;
    for qi in 0..num_queries {
        let query = &vectors[qi * (n / num_queries)];
        let exact: std::collections::HashSet<i64> =
            nearest_ids(table, query, 10, true).into_iter().collect();
        let approx: std::collections::HashSet<i64> =
            nearest_ids(table, query, 10, false)
                .into_iter()
                .collect();
        let hits = exact.intersection(&approx).count();
        total_recall += hits as f64 / 10.0;
    }
    let mean_recall = total_recall / num_queries as f64;
    assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
}

#[pg_test]
fn am_scan_results_are_sorted_by_true_distance() {
    install_am_opclasses();
    let table = "am_order_by_correctness";
    let dim = 32;
    let n = 5_000;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 15);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold = 100` forces the IVF path at n = 5000: the
    // default would take the trivially sorted exact bootstrap.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         seed = 7)"
    ))
    .expect("create pg_cubelet index");

    let query = &vectors[123];
    let sql = format!(
        r#"
            SELECT (embedding <-> '{}'::VECTOR) AS d
            FROM {table}
            ORDER BY embedding <-> '{}'::VECTOR
            LIMIT 50
        "#,
        vector_literal(query),
        vector_literal(query)
    );

    // Without it the planner seqscans this tiny table, which is
    // sorted regardless of the IVF rescore under test.
    Spi::run("SET enable_seqscan = OFF")
        .expect("SET enable_seqscan = off");
    let plan = explain_lines(&sql).join("\n");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "must use the pg_cubelet-AM index, not a seqscan: {plan}"
    );

    let distances: Vec<f64> = Spi::connect(|client| {
        client
            .select(&sql, None, &[])
            .expect("order-by-correctness query")
            .map(|row| {
                row.get_by_name::<f64, _>("d").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");

    assert!(!distances.is_empty());
    for pair in distances.windows(2) {
        assert!(
            pair[0] <= pair[1] + 1e-6,
            "results not sorted by true distance: {distances:?}"
        );
    }
}

#[pg_test]
fn am_small_n_bootstrap_is_exact() {
    install_am_opclasses();
    let table = "am_small_n_exact";
    let dim = 16;
    let n = 500; // below the default small_n_threshold (10_000)

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(99, n, dim, 8);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index");

    for qi in 0..10 {
        let query = &vectors[qi * 40];
        let exact = nearest_ids(table, query, 10, true);
        let approx = nearest_ids(table, query, 10, false);
        assert_eq!(
            exact, approx,
            "query {qi}: small-N bootstrap must be exact"
        );
    }
}

#[pg_test]
fn am_empty_table_scan_returns_nothing() {
    install_am_opclasses();
    let table = "am_empty";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#
    ))
    .expect("create table");
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index on an empty table");

    let count = Spi::get_one::<i64>(&format!(
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0,0,0,0,0,0,0,0]'::VECTOR
                LIMIT 10
            ) AS s
        "#
    ))
    .expect("empty-table scan query")
    .expect("count(*) is never NULL");
    assert_eq!(count, 0);
}

#[pg_test]
fn am_null_vectors_are_skipped() {
    install_am_opclasses();
    let table = "am_null_vectors";
    let dim = 8;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");

    let vectors = deterministic_clustered_vectors(5, 50, dim, 4);
    bulk_insert_vectors(table, &vectors);
    // A handful of NULL-embedding rows interspersed — must not
    // crash the build, and must never appear in a scan's results.
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (1001, NULL),
                (1002, NULL),
                (1003, NULL)
        "#
    ))
    .expect("insert null-vector rows");

    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index");

    let returned: Vec<i64> =
        nearest_ids(table, &vectors[0], 100, false);
    assert!(!returned.contains(&1001));
    assert!(!returned.contains(&1002));
    assert!(!returned.contains(&1003));
}

#[pg_test]
fn am_reindex_rebuilds_and_still_scans_correctly() {
    install_am_opclasses();
    let table = "am_reindex";
    let dim = 16;
    let n = 2_000;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(11, n, dim, 10);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index");

    Spi::run(&format!("REINDEX INDEX {table}_idx"))
        .expect("REINDEX a pg_cubelet index");

    let query = &vectors[7];
    let exact: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, true).into_iter().collect();
    let approx: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, false).into_iter().collect();
    // n=2000 is below the default small_n_threshold, so this
    // rebuilds as the exact bootstrap — recall must be
    // exactly 1.0 post-REINDEX.
    assert_eq!(exact, approx);
}

/// A query of the wrong dimension must raise pgvector's own
/// "different vector dimensions" error, not score garbage (the
/// kernels' length `debug_assert` compiles out in release) or overrun
/// fixed-size buffers. `small_n_threshold` below `n` exercises the
/// clustered path, the one with fixed-size per-record buffers.
#[pg_test]
fn am_query_dimension_mismatch_errors() {
    install_am_opclasses();
    let table = "am_query_dim_mismatch";
    let dim = 8;
    let n = 200;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10)"
    ))
    .expect("create pg_cubelet index");

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0.1, 0.2, 0.3]'::VECTOR
                LIMIT 5
            "#
        ))
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message =
        outcome.expect_err("expected a dimension-mismatch error");
    assert!(
        message.contains("different vector dimensions"),
        "message = {message}"
    );
    assert!(
        message.contains(&dim.to_string()) && message.contains('3'),
        "message = {message}"
    );
}

/// The cached directory (`engine::cache`) must not outlive a REINDEX.
/// Rebuilding identical data would hide a stale cache (same seed,
/// same bytes), so a third of the rows is deleted between the
/// cache-filling queries and the REINDEX. `scan_fraction = 1.0` and
/// an oversized pool make the scan exact, so the check is equality
/// with the seqscan.
#[pg_test]
fn am_dir_cache_reindex_staleness_canary() {
    install_am_opclasses();
    let table = "am_dir_cache_canary";
    let dim = 16;
    let n = 4_000;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         seed = 7, rescore_multiplier = 100)"
    ))
    .expect("create clustered index");

    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");

    let q = &vectors[3];
    let r1 = nearest_ids(table, q, 10, false);
    let r2 = nearest_ids(table, q, 10, false);
    assert_eq!(
        r1, r2,
        "repeated scans must agree (cache determinism)"
    );
    let exact_before = nearest_ids(table, q, 10, true);
    assert_eq!(r1, exact_before, "full-probe scan must be exact");

    // Change the data, then rebuild — the new index has different
    // centroids/list layout, so serving the old cached directory
    // would be observable below.
    Spi::run(&format!(
        r#"
            DELETE FROM {table}
            WHERE
                id % 3 = 0
        "#
    ))
    .expect("delete a third");
    Spi::run(&format!("REINDEX INDEX {table}_idx")).expect("REINDEX");

    let exact_after = nearest_ids(table, q, 10, true);
    let r3 = nearest_ids(table, q, 10, false);
    assert_eq!(
        r3, exact_after,
        "post-REINDEX scan must serve the NEW index (stale cached \
         directory?)"
    );

    Spi::run("RESET cubelet.scan_fraction")
        .expect("reset scan_fraction");
}

/// `metapage::write_init_fork_direct`: `ambuildempty` must write a
/// real metapage into an unlogged index's `INIT_FORKNUM`, the page
/// `ResetUnloggedRelations` copies over the main fork after a crash.
/// This can't reproduce the crash (the kill drill does), but it
/// checks the page lands, tagged correctly.
#[pg_test]
fn am_ambuildempty_writes_valid_init_fork_for_unlogged_table() {
    install_am_opclasses();
    let table = "am_unlogged_init_fork";
    let dim = 8;
    Spi::run(&format!(
        r#"
            CREATE UNLOGGED TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create unlogged table");
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index on an unlogged table");

    let init_size = Spi::get_one::<i64>(&format!(
        "SELECT pg_relation_size('{table}_idx'::REGCLASS, 'init')"
    ))
    .expect("init fork size query")
    .expect(
        "pg_relation_size is never NULL for an existing relation",
    );
    assert_eq!(
        init_size, 8192,
        "ambuildempty must write exactly one full page to \
         INIT_FORKNUM"
    );

    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    // The metapage tag is the first `u32` after `PageHeaderData` (24
    // bytes): decoded by hand to check the bytes on disk, not a
    // parse.
    let version_tag = Spi::get_one::<i64>(&format!(
        r#"
            SELECT get_byte(p, 24)::BIGINT + (get_byte(p,
                25)::BIGINT << 8) + (get_byte(p, 26)::BIGINT <<
                16) + (get_byte(p, 27)::BIGINT << 24)
            FROM get_raw_page('{table}_idx', 'init', 0) AS p
        "#
    ))
    .expect("version tag query")
    .expect("not null");
    assert_eq!(
        version_tag, 4,
        "init fork must hold a metapage, not a zero/garbage page"
    );
}

/// `engine::vacuum`: the sweep removes entries from the index's own
/// pages, not just hides them behind heap visibility. Calls
/// `bulk_delete` with a synthetic dead-TID predicate while the heap
/// rows stay live: afterwards the AM no longer finds a "dead" row by
/// its own vector (impossible once its entry is gone), while a
/// seqscan still does.
#[pg_test]
fn am_vacuum_sweep_removes_marked_dead_entries_from_list_pages() {
    install_am_opclasses();
    let table = "am_vacuum_sweep";
    let dim = 24;
    let n = 3_000;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold` forced well below `n` so this is the
    // clustered IVF path (list pages exist at all) — the
    // flat bootstrap has none to sweep (see
    // `engine::vacuum`'s own module docstring).
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         seed = 17)"
    ))
    .expect("create pg_cubelet index");

    // Every 100th row, marked dead below — scattered across the
    // dataset (not one list), so this also exercises the
    // sweep across multiple lists/pages in one VACUUM.
    let dead_ids: Vec<i64> = (1..=n as i64).step_by(100).collect();
    assert!(dead_ids.len() >= 10, "fixture sanity: {dead_ids:?}");

    // Baseline: each dead-marked row is still its own exact top-1
    // match through the AM (self-distance zero) before
    // the sweep runs.
    for &id in &dead_ids[..5] {
        let v = &vectors[(id - 1) as usize];
        let top1 = nearest_ids(table, v, 1, false);
        assert_eq!(
            top1,
            vec![id],
            "row {id} must be self-findable before the sweep"
        );
    }

    let ctids = ctid_map(table);
    let dead_set: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = dead_ids
        .iter()
        .map(|id| {
            let raw =
                ctids.get(&id.to_string()).expect("ctid for dead id");
            let (block, offset) =
                raw.split_once(':').expect("block:offset");
            (
                block.parse::<pg_sys::BlockNumber>().unwrap(),
                offset.parse::<pg_sys::OffsetNumber>().unwrap(),
            )
        })
        .collect();
    let expected_dead = dead_set.len() as u64;

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(
            !meta.is_flat,
            "fixture sanity: must be the clustered IVF path"
        );
        let stats = crate::engine::vacuum::bulk_delete(
            index,
            &meta,
            crate::engine::vacuum::dead_set_predicate(dead_set),
        );
        drop(index_open);
        stats
    };
    assert_eq!(
        sweep.dead, expected_dead,
        "sweep must drop exactly the marked TIDs"
    );
    assert_eq!(
        sweep.live,
        n as u64 - expected_dead,
        "every non-dead-marked record must survive the sweep"
    );

    // Post-sweep: a dead-marked row's own vector must no longer
    // surface it via the AM at all (not even a lower
    // rank) — its list-page entry is gone, so this isn't
    // a recall/approximation question.
    for &id in &dead_ids[..5] {
        let v = &vectors[(id - 1) as usize];
        let approx = nearest_ids(table, v, 25, false);
        assert!(
            !approx.contains(&id),
            "row {id}'s list-page entry must be gone after the \
             sweep, got {approx:?}"
        );
        // The heap row itself was never deleted — a forced
        // seqscan over the still-fully-live heap must
        // still find it, proving the difference above
        // is the index's own purge, not a vanished row.
        let exact = nearest_ids(table, v, 1, true);
        assert_eq!(
            exact,
            vec![id],
            "the heap row itself must still be fully live"
        );
    }

    // Sanity: surviving rows still serve normal ANN queries
    // correctly.
    let probe = &vectors[7];
    let exact: std::collections::HashSet<i64> =
        nearest_ids(table, probe, 10, true).into_iter().collect();
    let approx: std::collections::HashSet<i64> =
        nearest_ids(table, probe, 10, false).into_iter().collect();
    let hits = exact.intersection(&approx).count();
    assert!(
        hits >= 8,
        "surviving-row recall regressed after the sweep: {hits}/10"
    );
}

/// End-to-end counterpart to the test above: a real `VACUUM` through
/// `dblink` (this test's own transaction can't make its deletes
/// reclaimable), with Postgres deciding which TIDs are dead. It also
/// attempts heap truncation (`VACUUM (TRUNCATE true)` after deleting
/// the last rows), where a surviving stale TID would make later scans
/// ERROR; it asserts scans keep working and exclude the deleted rows,
/// not that truncation happened (timing-dependent).
///
/// `#[ignore]`d: `dblink` commits `CREATE EXTENSION vector` and the
/// table into the shared test database. Run alone with `cargo pgrx
/// test pg19 am_vacuum_after_tail_delete_keeps_scans_working --
/// --ignored --test-threads=1`, as CI's dblink step runs it; the
/// synthetic sweep test above runs in the suite.
#[pg_test]
#[ignore = "dblink's CREATE EXTENSION vector and its table genuinely \
            commit, staying in the shared test database for the rest \
            of the suite run — see this test's own rustdoc; run \
            standalone with --ignored --test-threads=1"]
fn am_vacuum_after_tail_delete_keeps_scans_working() {
    let conninfo = dblink_conninfo();
    let table = "am_vacuum_truncate";
    let dim = 8;
    let n = 2_000usize;

    dblink_exec(&conninfo, "CREATE EXTENSION IF NOT EXISTS vector");
    // Not `dblink_perform(.., "cubelet._install_opclasses()")`:
    // through `dblink` it commits, and a second install fails with
    // `duplicate_object`; swallowing exactly that keeps reruns
    // idempotent.
    dblink_exec(
        &conninfo,
        "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
         EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
    );
    // Cleans up a previous run on a reused cluster (cleanup can't
    // happen at the end, see below); runs before this session touches
    // `table`.
    dblink_exec(&conninfo, &format!("DROP TABLE IF EXISTS {table}"));
    dblink_exec(
        &conninfo,
        &format!(
            r#"
                CREATE TABLE {table} (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR({dim})
                )
            "#
        ),
    );

    let vectors = deterministic_clustered_vectors(53, n, dim, 8);
    let mut insert_sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors.iter().enumerate() {
        if i > 0 {
            insert_sql.push(',');
        }
        insert_sql.push_str(&format!(
            "({}, '{}'::vector)",
            i + 1,
            vector_literal(v)
        ));
    }
    dblink_exec(&conninfo, &insert_sql);

    dblink_exec(
        &conninfo,
        &format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, seed = 5)"
        ),
    );

    // Delete the physically-last quarter of the heap (freshly
    // bulk- loaded, so id order tracks heap block order)
    // — the candidate rows for `VACUUM (TRUNCATE true)`
    // to actually reclaim pages from.
    let tail_start = (n - n / 4) as i64;
    dblink_exec(
        &conninfo,
        &format!(
            r#"
                DELETE FROM {table}
                WHERE
                    id >= {tail_start}
            "#
        ),
    );

    // Refresh this session's snapshot so it doesn't hold back VACUUM.
    // Do not open the table from this session before the VACUUM: the
    // lock would last the whole test and block `VACUUM (TRUNCATE
    // true)`'s `AccessExclusiveLock` indefinitely.
    Spi::run("SELECT 1")
        .expect("refresh this session's own MVCC snapshot");
    dblink_exec(
        &conninfo,
        &format!("VACUUM ( TRUNCATE TRUE) {table}"),
    );

    // Scans keep working after VACUUM and exclude the deleted rows.
    let survivor_query = &vectors[3];
    let approx: Vec<i64> =
        nearest_ids(table, survivor_query, 20, false);
    assert!(
        !approx.is_empty(),
        "a post-VACUUM scan must still return live rows"
    );
    for id in approx {
        assert!(
            id < tail_start,
            "a post-VACUUM scan returned deleted row {id} \
             (tail_start={tail_start})"
        );
    }

    // No `DROP TABLE` here: this session's queries above hold
    // `AccessShareLock` until rollback, so a `dblink` drop would
    // self-deadlock. The table is dropped at the top instead.
}

/// The code width follows the dimension (`D` bits: padded to a
/// multiple of 64, at least 256): the metapage's `code_bits` (page
/// offset 24 + 20 = 44) reads 256 for a 128-d column, 768 for 768-d.
#[pg_test]
fn am_code_bits_follow_the_dimension() {
    install_am_opclasses();
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");

    let meta_code_bits = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT get_byte(p, 44)::BIGINT + (get_byte(p,
                    45)::BIGINT << 8) + (get_byte(p, 46)::BIGINT
                    << 16) + (get_byte(p, 47)::BIGINT << 24)
                FROM get_raw_page('{index}', 'main', 0) AS p
            "#
        ))
        .expect("code_bits query")
        .expect("not null")
    };

    let table_low = "am_code_bits_low";
    let dim_low = 128;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table_low} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim_low})
            )
        "#
    ))
    .expect("create low-dim table");
    let vectors_low =
        deterministic_clustered_vectors(71, 200, dim_low, 5);
    bulk_insert_vectors(table_low, &vectors_low);
    Spi::run(&format!(
        "CREATE INDEX {table_low}_idx ON {table_low} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10, \
         seed = 71)"
    ))
    .expect("create low-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_low}_idx")),
        256,
        "128d codes are padded to the 256-bit minimum"
    );

    let table_high = "am_code_bits_high";
    let dim_high = 768;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table_high} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim_high})
            )
        "#
    ))
    .expect("create high-dim table");
    let vectors_high =
        deterministic_clustered_vectors(72, 200, dim_high, 5);
    bulk_insert_vectors(table_high, &vectors_high);
    Spi::run(&format!(
        "CREATE INDEX {table_high}_idx ON {table_high} USING \
         cubelet (embedding vector_l2_ops) WITH (small_n_threshold \
         = 10, seed = 72)"
    ))
    .expect("create high-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_high}_idx")),
        768,
        "768d codes are 768 bits"
    );
}

/// The directory dimension cap (`pages::max_centroid_dimension`) is
/// checked at `ambuild` whatever the row count: this 5-row table
/// would otherwise build flat and only meet the cap at a later
/// REINDEX at scale.
#[pg_test]
fn am_dim_cap_rejected_even_for_a_flat_size_table() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_centroid_dimension();
    let dim = cap + 1;
    let table = "am_dim_cap_flat";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, 5, dim, 1);
    bulk_insert_vectors(table, &vectors);

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops)"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();
    let message = outcome.expect_err(
        "a dimension above the centroid-directory cap must be \
         rejected",
    );
    assert!(
        message.contains("supports at most")
            && message.contains(&cap.to_string()),
        "message = {message}"
    );
}

/// A column at exactly `max_centroid_dimension()` builds clustered
/// and scans; one past it is rejected naming the cap. Pins the cap on
/// 8KB pages (2038 = (8192 - 24 page header - 8 dir header - 8
/// list_head/list_count) / 4) so a layout change can't move it
/// silently.
#[pg_test]
fn am_dim_cap_exact_boundary() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_centroid_dimension();
    assert_eq!(cap, 2038, "documented cap on 8KB pages");

    let table = "am_dim_cap_exact";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({cap})
            )
        "#
    ))
    .expect("create cap-dim table");
    let vectors = deterministic_clustered_vectors(92, 20, cap, 2);
    bulk_insert_vectors(table, &vectors);
    // small_n_threshold below the row count: this must exercise
    // the real IVF path (a one-entry-per-page centroid
    // directory), not the flat bootstrap's one zero
    // centroid.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10, \
         seed = 92)"
    ))
    .expect("a cap-dim column must build a clustered index");
    let top1 = nearest_ids(table, &vectors[3], 1, false);
    assert_eq!(top1, vec![4], "cap-dim index must scan correctly");
    assert_eq!(last_scan_mode(), "h", "must be the clustered path");

    // One past the cap: rejected, naming the exact cap.
    let table2 = "am_dim_cap_exact_plus1";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table2} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({})
            )
        "#,
        cap + 1
    ))
    .expect("create cap+1 table");
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table2}_idx ON {table2} USING cubelet \
             (embedding vector_l2_ops)"
        ),
        &format!("supports at most {cap} dimensions"),
    );
}

/// A build logs its phases at DEBUG1, and nothing new at NOTICE.
#[pg_test]
fn build_logs_phases_at_debug1() {
    install_am_opclasses();
    let table = "build_phases";
    let dim = 16;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(3, 2_000, dim, 8),
    );

    let prefix = "pg_cubelet: build phases: ";
    let phase_lines = |elevel: u32, threshold: u32| {
        let (_, messages) = capture_level(elevel, || {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (small_n_threshold \
                 = {threshold}, seed = 3)"
            ))
            .expect("create index");
        });
        Spi::run(&format!("DROP INDEX {table}_idx"))
            .expect("drop index");
        messages
            .into_iter()
            .filter(|m| m.starts_with(prefix))
            .collect::<Vec<_>>()
    };
    let names = |line: &str| -> Vec<String> {
        line.trim_start_matches(prefix)
            .split(", ")
            .map(|part| part.split(' ').next().unwrap().to_string())
            .collect()
    };

    assert!(
        phase_lines(pg_sys::NOTICE, 100).is_empty(),
        "logged at NOTICE"
    );

    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let clustered = phase_lines(pg_sys::DEBUG1, 100);
    let flat = phase_lines(pg_sys::DEBUG1, 10_000);
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");

    assert_eq!(clustered.len(), 1, "{clustered:?}");
    assert_eq!(
        names(&clustered[0]),
        ["scan", "kmeans", "assign", "calibrate", "write"],
        "{clustered:?}"
    );
    assert_eq!(flat.len(), 1, "{flat:?}");
    assert_eq!(
        names(&flat[0]),
        ["scan", "assign", "write"],
        "{flat:?}"
    );
    #[cfg(target_os = "linux")]
    assert!(clustered[0].contains("s (RssAnon "), "{clustered:?}");
    #[cfg(target_os = "linux")]
    assert!(clustered[0].contains(" GB; peak "), "{clustered:?}");
}

/// Past its memory budget a build moves its vectors to a temporary
/// file; when what stays in memory passes it too, it says so in one
/// NOTICE, with a hint, and goes on.
#[pg_test]
fn build_notices_its_memory_budget_once() {
    install_am_opclasses();
    let table = "build_budget";
    let dim = 16;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(5, 1_000, dim, 4),
    );

    // 100 rows with their vectors spilled.
    let per_row = crate::engine::build::kept_bytes_per_row(dim);
    crate::engine::build::TEST_BUDGET_LIMIT.set(Some(100 * per_row));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops)"
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);

    let over: Vec<&LogReport> = reports
        .iter()
        .filter(|r| {
            r.elevel == pg_sys::NOTICE as i32
                && r.message.contains("passed its memory budget")
        })
        .collect();
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    assert_eq!(over.len(), 1, "{messages:?}");
    assert!(over[0].message.contains("at 101 rows"), "{messages:?}");
    assert!(
        over[0].hint.contains("partition the table"),
        "{}",
        over[0].hint
    );
}

/// A build past its memory budget reads its vectors back from a
/// temporary file and writes the same pages as one that held them:
/// k-means samples, assignment and calibration read the same rows.
#[pg_test]
fn a_spilled_build_writes_the_pages_a_held_build_does() {
    install_am_opclasses();
    let table = "build_spill";
    let dim = 24;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(11, 3_000, dim, 12),
    );
    Spi::run(&format!("UPDATE {table} SET tenant = id % 7"))
        .expect("set tenants");
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");

    let index = format!("{table}_idx");
    // Past the 24-byte page header: `pd_lsn` and `pd_checksum`
    // differ between builds.
    let pages = || -> String {
        Spi::get_one::<String>(&format!(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                    '{index}', b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(
                    0, pg_relation_size('{index}') / 8192 - 1
                ) AS b
            "#
        ))
        .expect("digest query")
        .expect("digest not NULL")
    };
    let spill_line = "vectors to a temporary file";
    let per_row = crate::engine::build::held_bytes_per_row(dim, 4);
    for columns in [
        "embedding vector_l2_ops",
        "embedding vector_cosine_ops, tenant",
    ] {
        let build = |limit: Option<u64>| -> (String, Vec<String>) {
            crate::engine::build::TEST_BUDGET_LIMIT.set(limit);
            let (_, messages) = capture_level(pg_sys::DEBUG1, || {
                Spi::run(&format!(
                    "CREATE INDEX {index} ON {table} USING cubelet \
                     ({columns}) WITH (small_n_threshold = 100, \
                     seed = 77)"
                ))
                .expect("create index");
            });
            crate::engine::build::TEST_BUDGET_LIMIT.set(None);
            let digest = pages();
            Spi::run(&format!("DROP INDEX {index}"))
                .expect("drop index");
            (digest, messages)
        };
        let (held, messages) = build(None);
        assert!(
            !messages.iter().any(|m| m.contains(spill_line)),
            "{columns}: {messages:?}"
        );
        // Rows 1-501 move to the file, later rows go straight in.
        let (spilled, messages) = build(Some(500 * per_row));
        assert!(
            messages.iter().any(|m| m.contains(spill_line)
                && m.contains("at 501 rows")),
            "{columns}: {messages:?}"
        );
        assert_eq!(spilled, held, "{columns}");
    }
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");
}

/// `table` of `n` clustered `vector(dim)` rows.
fn spill_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(17, n, dim, 6),
    );
}

/// The planner's estimate of `table`'s rows, for the build's
/// `temp_file_limit` check: as if last counted at `rows`.
fn set_row_estimate(
    table: &str,
    rows: u32,
) {
    Spi::run(&format!(
        r#"
            UPDATE pg_class
            SET
                reltuples = {rows},
                relpages = pg_relation_size('{table}') / 8192
            WHERE oid = '{table}'::REGCLASS
        "#
    ))
    .expect("set the estimate");
}

/// A spill the table's estimated rows show `temp_file_limit`
/// cannot hold is not tried: the build keeps its rows and its NOTICE
/// names the setting. One the estimate let through and the limit
/// stops is 53400 naming it, during the scan or at the last write.
#[pg_test]
fn a_spill_past_temp_file_limit_names_it_or_is_not_tried() {
    install_am_opclasses();
    let table = "spill_limit";
    let dim = 24;
    spill_table(table, dim, 3_000);
    let create = format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100)"
    );
    // 288,000 bytes of vectors; spills at row 501.
    let per_row = crate::engine::build::held_bytes_per_row(dim, 4);
    let with_limit = |limit: &str, f: &mut dyn FnMut()| {
        Spi::run(&format!("SET temp_file_limit = '{limit}'"))
            .expect("set limit");
        crate::engine::build::TEST_BUDGET_LIMIT
            .set(Some(500 * per_row));
        f();
        crate::engine::build::TEST_BUDGET_LIMIT.set(None);
        Spi::run("RESET temp_file_limit").expect("reset limit");
    };

    // Never counted: the estimate comes from the table's pages.
    let mut reports = Vec::new();
    with_limit("64kB", &mut || {
        reports = capture_reports(|| {
            Spi::run(&create).expect("create index");
        })
        .1;
    });
    Spi::run(&format!("DROP INDEX {table}_idx")).expect("drop");
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    let over: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.message.contains("passed its memory budget"))
        .collect();
    assert_eq!(over.len(), 1, "{messages:?}");
    assert!(over[0].message.contains("at 501 rows"), "{messages:?}");
    for part in ["temp_file_limit", "precision = f16"] {
        assert!(over[0].hint.contains(part), "{}", over[0].hint);
    }

    // A stale estimate lets the spill start. 64 kB stops it in the
    // scan; 280 kB, 35 full 8 kB blocks, only at the last write.
    set_row_estimate(table, 100);
    for limit in ["64kB", "280kB"] {
        let mut error = None;
        with_limit(limit, &mut || error = Some(sql_error(&create)));
        let error = error.expect("an error");
        assert_sql_error(
            &error,
            "53400",
            &["temporary file of vectors", "temp_file_limit"],
        );
        assert_sql_hint(&error, "SET temp_file_limit = -1");
        assert_sql_hint(&error, "precision = f16, 1 for f8unit");
    }
}

/// A build of a never-analyzed `table` of `n` `vector(dim)` rows,
/// spilling past `over` rows under `temp_file_limit = limit`: its
/// reports.
fn unanalyzed_spill_build(
    table: &str,
    dim: usize,
    n: usize,
    over: u64,
    limit: &str,
) -> Vec<LogReport> {
    spill_table(table, dim, n);
    let reltuples = Spi::get_one::<f32>(&format!(
        r#"
            SELECT reltuples
            FROM pg_class
            WHERE
                oid = '{table}'::REGCLASS
        "#
    ))
    .expect("reltuples")
    .expect("a row");
    assert!(reltuples < 0.0, "never analyzed: {reltuples}");

    Spi::run(&format!("SET temp_file_limit = '{limit}'"))
        .expect("set limit");
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let per_row = crate::engine::build::held_bytes_per_row(dim, 4);
    crate::engine::build::TEST_BUDGET_LIMIT.set(Some(over * per_row));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100)"
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");
    Spi::run("RESET temp_file_limit").expect("reset limit");
    reports
}

/// The planner overcounts the inline vectors of a table never
/// analyzed (it takes one to be 32 bytes wide), past the 16 MB
/// limit; the table's size caps that, so the spill is tried.
#[pg_test]
fn a_spill_check_caps_the_rows_of_a_table_never_analyzed() {
    install_am_opclasses();
    let reports = unanalyzed_spill_build(
        "spill_unanalyzed",
        384,
        2_000,
        500,
        "16MB",
    );
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    assert!(
        messages
            .iter()
            .any(|m| m.contains("vectors to a temporary file")
                && m.contains("at 501 rows")),
        "{messages:?}"
    );
    assert!(
        !reports.iter().any(|r| r.hint.contains("temp_file_limit")),
        "{messages:?}"
    );
}

/// Out-of-line vectors are in the TOAST table, not the heap: the cap
/// counts both, so a file past the limit is still not tried.
#[pg_test]
fn a_spill_check_counts_the_toast_table() {
    install_am_opclasses();
    // 300 x 6 KB vectors, a 1.8 MB file; the heap holds pointers.
    let reports = unanalyzed_spill_build(
        "spill_toasted",
        1536,
        300,
        20,
        "512kB",
    );
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    assert!(
        !messages
            .iter()
            .any(|m| m.contains("vectors to a temporary file")),
        "{messages:?}"
    );
    assert!(
        reports.iter().any(|r| r.message.contains("at 21 rows")
            && r.hint.contains("temp_file_limit")),
        "{messages:?}"
    );
}

/// A spilled build reads its k-means sample back into memory, and
/// counts it: past the budget, the NOTICE says so.
#[pg_test]
fn a_spilled_build_counts_its_k_means_sample() {
    install_am_opclasses();
    let table = "spill_sample";
    let dim = 24;
    let n = 3_000;
    spill_table(table, dim, n);
    // Fits what stays after the spill, not the sample on top.
    let kept = crate::engine::build::kept_bytes_per_row(dim);
    crate::engine::build::TEST_BUDGET_LIMIT
        .set(Some(n as u64 * kept + 1_000));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100)"
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    let over: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.message.contains("passed its memory budget"))
        .collect();
    assert_eq!(over.len(), 1, "{messages:?}");
    assert!(
        over[0].message.contains(&format!(
            "copying its k-means sample of {n} of its {n} rows"
        )),
        "{messages:?}"
    );
    assert!(
        over[0].hint.contains("precision = f16"),
        "{}",
        over[0].hint
    );
    assert!(
        over[0].hint.contains("partition the table"),
        "{}",
        over[0].hint
    );
}

/// Rows read back across the temporary file's 1 GB segments, one at
/// a time and in batches capped by bytes, are the rows written.
#[pg_test]
fn spilled_rows_read_back_across_file_segments() {
    use crate::engine::rows::Rows;
    let dim = 1_000;
    // Row `boundary` straddles the first 1 GB segment's end.
    let boundary = (1usize << 30) / (dim * 4);
    let n = boundary + 3;
    let mut spool = crate::engine::spill::Spool::new(
        dim,
        crate::engine::options::Precision::F32,
        false,
    );
    spool.spill();
    let row = |i: usize| {
        let mut v = vec![i as f32; dim];
        v[dim - 1] = -(i as f32);
        v
    };
    for i in 0..n {
        spool.push(&row(i));
    }
    let mut out = Vec::new();
    for i in [0, boundary - 1, boundary, boundary + 1, n - 1, 5] {
        spool.read(i, &mut out);
        assert_eq!(out, row(i), "row {i}");
    }
    let mut seen = 0;
    spool.for_each_batch(usize::MAX, &mut |batch| {
        assert!(batch.len() * dim * 4 <= 64 << 20, "{}", batch.len());
        for v in batch {
            assert_eq!(
                (v[0], v[dim - 1]),
                (seen as f32, -(seen as f32)),
                "row {seen}"
            );
            seen += 1;
        }
    });
    assert_eq!(seen, n);
}
