// =========================================================================
// The native engine (`engine::*`): the access method's basics.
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
    Spi::run_with_args(
        "SELECT dblink_exec($1, $2)",
        &[conninfo.into(), sql.into()],
    )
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

    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");

    let vectors = deterministic_clustered_vectors(42, n, dim, 20);
    bulk_insert_vectors(table, &vectors);

    // `seed` pinned so the recall bar doesn't re-roll per run (auto
    // seeds from the clock). n = 10_000 is past the default
    // small_n_threshold, so this takes the IVF path.
    // rescore_multiplier = 10: in 20 tight clusters of 500 rows the
    // estimate can't rank inside a cluster, so the pool must hold
    // most of it (at 3, recall@10 is 0.805).
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (seed = 42, rescore_multiplier = 10)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let mean_recall = self_row_recall(table, &vectors);
    assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
}

#[pg_test]
fn am_scan_results_are_sorted_by_true_distance() {
    install_am_opclasses();
    let table = "am_order_by_correctness";
    let dim = 32;
    let n = 5_000;

    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 15);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold = 100` forces the IVF path at n = 5000: the
    // default would take the trivially sorted exact bootstrap.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 7)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let query = &vectors[123];
    // A literal, not `$1`: `explain_lines` takes no arguments.
    let literal = vector_literal(query);
    let sql = format_sql(
        r#"
            SELECT (embedding <-> %L::VECTOR) AS d
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 50
        "#,
        &[&literal, &table, &literal],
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
    let n = 500; // below the default small_n_threshold (1_000)

    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(99, n, dim, 8);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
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

/// The default `small_n_threshold`: 999 rows build flat, 1,000 the
/// lists, calibrated.
#[pg_test]
fn a_thousand_rows_build_lists_by_default() {
    install_am_opclasses();
    for (n, flat) in [(999, true), (1_000, false)] {
        let table = format!("am_default_threshold_{n}");
        Spi::run(&format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(8)
                )
            "#,
            &[&table],
        ))
        .expect("create table");
        insert_random_vectors(&table, n, 8);
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create pg_cubelet index");
        let meta = index_meta(&format!("{table}_idx"));
        assert_eq!(meta.is_flat(), flat, "{n} rows");
        assert_eq!(meta.calibrated(), !flat, "{n} rows");
        assert_eq!(meta.small_n_threshold, 1_000);
    }
}

/// A flat index whose reloptions name no threshold (as one built
/// under the old default; here after a `RESET`) takes the default
/// at its next `REINDEX`.
#[pg_test]
fn a_reindex_takes_the_default_small_n_threshold() {
    install_am_opclasses();
    let table = "am_reset_threshold";
    let index = format!("{table}_idx");
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    insert_random_vectors(table, 1_000, 8);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10000)",
        &[&index, &table],
    ))
    .expect("create pg_cubelet index");
    let meta = index_meta(&index);
    assert!(meta.is_flat());
    assert_eq!(meta.small_n_threshold, 10_000);

    for sql in [
        format_sql(
            "ALTER INDEX %I RESET (small_n_threshold)",
            &[&index],
        ),
        format_sql("REINDEX INDEX %I", &[&index]),
    ] {
        Spi::run(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let meta = index_meta(&index);
    assert!(!meta.is_flat());
    assert_eq!(meta.small_n_threshold, 1_000);
}

#[pg_test]
fn am_empty_table_scan_returns_nothing() {
    install_am_opclasses();
    let table = "am_empty";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index on an empty table");

    let count = Spi::get_one::<i64>(&format_sql(
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[0,0,0,0,0,0,0,0]'::VECTOR
                LIMIT 10
            ) AS s
        "#,
        &[&table],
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");

    let vectors = deterministic_clustered_vectors(5, 50, dim, 4);
    bulk_insert_vectors(table, &vectors);
    // A handful of NULL-embedding rows interspersed — must not
    // crash the build, and must never appear in a scan's results.
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                (1001, NULL),
                (1002, NULL),
                (1003, NULL)
        "#,
        &[&table],
    ))
    .expect("insert null-vector rows");

    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let returned: Vec<i64> =
        nearest_ids(table, &vectors[0], 100, false);
    assert!(!returned.contains(&1001));
    assert!(!returned.contains(&1002));
    assert!(!returned.contains(&1003));
}

/// `ORDER BY v <op> NULL` orders by nothing and leaves no row out:
/// the index returns rows as a sequential scan does, probed or flat,
/// behind a filter key and as a join's inner side.
#[pg_test]
fn a_null_query_vector_leaves_no_row_out() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(311, 300, 8, 6);
    run_sql(
        r#"
            CREATE TABLE null_query (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#,
    );
    bulk_insert_vectors_with_tenant("null_query", &vectors, |i| {
        Some((i % 3).to_string())
    });
    run_sql("SET enable_seqscan = OFF");
    run_sql("SET enable_sort = OFF");
    // Two of the lists a batch: a scan of every row takes several.
    run_sql("SET cubelet.scan_fraction = 0.15");
    let count = |sql: &str| {
        let plan = explain_lines(sql).join("\n");
        assert!(plan.contains("null_query_idx"), "{plan}");

        Spi::get_one::<i64>(sql)
            .expect("count query")
            .expect("count is never NULL")
    };

    for (op, opclass) in [
        ("<->", "vector_l2_ops"),
        ("<=>", "vector_cosine_ops"),
        ("<#>", "vector_ip_ops"),
    ] {
        for (threshold, mode) in [(100, "h"), (1_000, "l")] {
            run_fmt(
                "CREATE INDEX null_query_idx ON null_query USING \
                 cubelet (embedding %I, tenant) WITH \
                 (small_n_threshold = %L, n_lists = 12, seed = 311)",
                &[&opclass, &threshold],
            );
            // No row has id -1: the query vector is NULL.
            for (scan, limit, want) in [
                ("auto", 5, 5),
                ("auto", 1_000, 300),
                ("strict_order", 1_000, 300),
            ] {
                run_fmt("SET cubelet.iterative_scan = %L", &[&scan]);
                let got = count(&format_sql(
                    r#"
                        SELECT COUNT(*)
                        FROM (
                            SELECT id
                            FROM null_query
                            ORDER BY embedding %s (
                                              SELECT embedding
                                              FROM null_query
                                              WHERE
                                                  id = - 1
                                          )
                            LIMIT %L
                        ) AS s
                    "#,
                    &[&op, &limit],
                ));
                assert_eq!(got, want, "{op} {mode} {scan} {limit}");
                assert_eq!(last_scan_mode(), mode, "{op}");
            }
            let filtered = count(&format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM (
                        SELECT id
                        FROM null_query
                        WHERE
                            tenant = 1
                        ORDER BY embedding %s (
                                          SELECT embedding
                                          FROM null_query
                                          WHERE
                                              id = - 1
                                      )
                        LIMIT 1000
                    ) AS s
                "#,
                &[&op],
            ));
            assert_eq!(filtered, 100, "{op} {mode}");
            let joined = count(&format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM
                        (
                        VALUES
                            (1),
                            (- 1),
                            (2)
                    ) AS q(id)
                    CROSS JOIN
                        LATERAL (
                        SELECT r.id
                        FROM null_query AS r
                        ORDER BY r.embedding %s (
                                            SELECT v.embedding
                                            FROM null_query AS v
                                            WHERE
                                                v.id = q.id
                                        )
                        LIMIT 3
                    ) AS s
                "#,
                &[&op],
            ));
            assert_eq!(joined, 9, "{op} {mode}");
            run_sql("DROP INDEX null_query_idx");
        }
    }
}

#[pg_test]
fn am_reindex_rebuilds_and_still_scans_correctly() {
    install_am_opclasses();
    let table = "am_reindex";
    let dim = 16;
    let n = 2_000;
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(11, n, dim, 10);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10000)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    Spi::run(&format_sql(
        "REINDEX INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("REINDEX a pg_cubelet index");

    let query = &vectors[7];
    let exact: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, true).into_iter().collect();
    let approx: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, false).into_iter().collect();
    // n=2000 is below the index's small_n_threshold, so this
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[0.1, 0.2, 0.3]'::VECTOR
                LIMIT 5
            "#,
            &[&table],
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 7, \
         rescore_multiplier = 100)",
        &[&format!("{table}_idx"), &table],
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
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id %% 3 = 0
        "#,
        &[&table],
    ))
    .expect("delete a third");
    Spi::run(&format_sql(
        "REINDEX INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("REINDEX");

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

/// Every page of `index`'s `fork` from `pd_lower` on: what a reader
/// of the page sees, without its LSN and checksum.
fn fork_pages(
    index: &str,
    fork: &str,
) -> Vec<Vec<u8>> {
    let bytes = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS, $2)",
        &[index.into(), fork.into()],
    )
    .expect("fork size query")
    .expect("an existing relation");

    (0..bytes / 8192)
        .map(|block| {
            let page = Spi::get_one_with_args::<Vec<u8>>(
                "SELECT get_raw_page($1, $2, $3)",
                &[index.into(), fork.into(), block.into()],
            )
            .expect("get_raw_page")
            .expect("a page");

            page[12..].to_vec()
        })
        .collect()
}

/// `ambuildempty` writes a whole empty index into an unlogged
/// index's `INIT_FORKNUM`, which `ResetUnloggedRelations` copies over
/// the main fork after a crash: page for page what a build on an
/// empty table writes, whatever the table held. (The kill drill does
/// the crash.)
#[pg_test]
fn an_init_fork_is_what_an_empty_table_builds() {
    install_am_opclasses();
    run_sql("CREATE EXTENSION IF NOT EXISTS pageinspect");
    for (name, rows, columns) in [
        ("plain", 0, "embedding vector_l2_ops"),
        ("plain", 700, "embedding vector_l2_ops"),
        ("keyed", 0, "embedding vector_cosine_ops, tenant"),
        ("keyed", 700, "embedding vector_cosine_ops, tenant"),
    ] {
        let mut forks = Vec::new();
        for (kind, fork, held) in
            [("empty", "main", 0), ("full", "init", rows)]
        {
            let table = format!("init_{name}_{rows}_{kind}");
            let index = format!("{table}_idx");
            run_fmt(
                r#"
                    CREATE UNLOGGED TABLE %I (
                        id BIGINT PRIMARY KEY,
                        embedding VECTOR(8),
                        tenant TEXT
                    )
                "#,
                &[&table],
            );
            run_fmt(
                r#"
                    INSERT INTO %I
                    SELECT
                        g,
                        (
                        SELECT ARRAY_AGG(sin(g * i)::REAL)
                        FROM GENERATE_SERIES(1, 8) AS i
                    )::VECTOR(8),
                        g %% 3
                    FROM GENERATE_SERIES(1, %L::BIGINT) AS g
                "#,
                &[&table, &held],
            );
            run_fmt(
                "CREATE INDEX %I ON %I USING cubelet (%s) WITH \
                 (small_n_threshold = 100, rescore_multiplier = 7, \
                 seed = 9)",
                &[&index, &table, &columns],
            );
            assert_eq!(index_meta(&index).is_flat(), held == 0);
            forks.push(fork_pages(&index, fork));
        }
        assert_eq!(forks[0].len(), forks[1].len(), "{name}, {rows}");
        assert!(forks[0] == forks[1], "{name}, {rows} rows");
    }
}

/// A crash resets an unlogged index to its init fork: an empty flat
/// index, which takes inserts, finds them and sweeps them. Here the
/// init fork's pages are copied over the main fork's, as the reset
/// does.
#[pg_test]
fn an_unlogged_index_serves_after_a_reset() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE EXTENSION IF NOT EXISTS pageinspect;

            CREATE UNLOGGED TABLE am_reset (
                id BIGINT,
                embedding VECTOR(4),
                tenant INTEGER
            );

            INSERT INTO am_reset
            SELECT
                g,
                ARRAY[g, 1, 2, 3]::VECTOR,
                g % 2
            FROM GENERATE_SERIES(1, 20) AS g;

            CREATE INDEX am_reset_idx ON am_reset
                USING cubelet (embedding vector_l2_ops, tenant) WITH
                (small_n_threshold = 10);
        "#,
    );
    assert!(!index_meta("am_reset_idx").is_flat());
    let init = fork_pages("am_reset_idx", "init");
    assert_eq!(
        init.len(),
        5,
        "metapage, stats, centers, directory, list"
    );
    {
        use crate::engine::buffer::{self, Image, Lock};
        let open = open_index_oid(am_format_oid("am_reset_idx"));
        let index = open.index();
        for (block, page) in init.iter().enumerate() {
            // `page` starts at `pd_lower`, 12 bytes into the header.
            let lower = u16::from_ne_bytes([page[0], page[1]]);
            let body = &page[12..usize::from(lower) - 12];
            let mut to = index.read(block as u32, Lock::Exclusive);
            buffer::write(
                index,
                [(&mut to, Image::Full)],
                |[image]| image.write_body(body),
            );
        }
        index.invalidate_relcache();
    }
    run_sql("DELETE FROM am_reset");
    let meta = index_meta("am_reset_idx");
    assert!(meta.is_flat() && meta.n_lists == 1);
    assert!(listed_tids("am_reset_idx").is_empty());
    let query = [0.0, 1.0, 0.0, 0.0];
    assert!(nearest_ids("am_reset", &query, 5, false).is_empty());
    run_sql(
        r#"
        INSERT INTO am_reset
        VALUES
            (101, '[0, 1, 0, 0]', 1),
            (102, '[0, 2, 0, 0]', 2),
            (103, '[0, 3, 0, 0]', 1)
    "#,
    );
    assert_eq!(
        nearest_ids("am_reset", &query, 5, false),
        [101, 102, 103]
    );
    assert_eq!(
        filtered_nearest_ids(
            "am_reset",
            "tenant = 1",
            &query,
            5,
            false
        ),
        [101, 103]
    );
    let sweep = {
        let open = open_index_oid(am_format_oid("am_reset_idx"));
        let index = open.index();
        crate::engine::vacuum::bulk_delete(
            index,
            &crate::engine::metapage::read(index),
            |_| true,
        )
    };
    assert_eq!((sweep.live, sweep.dead), (0, 3));
}

/// The metapage's padding byte is ignored: an index with another
/// value there scans and takes inserts as before.
#[pg_test]
fn a_nonzero_metapage_pad_is_ignored() {
    install_am_opclasses();
    stream_table("am_pad", 16, 600);
    run_sql(
        "CREATE INDEX am_pad_idx ON am_pad USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
    );
    let query = [9.0; 16];
    let before = nearest_ids("am_pad", &query, 10, false);
    {
        let open = open_index_oid(am_format_oid("am_pad_idx"));
        crate::engine::metapage::test_write_pad(open.index(), 0x32);
    }
    assert_eq!(nearest_ids("am_pad", &query, 10, false), before);
    run_sql(
        r#"
            INSERT INTO am_pad (id, embedding)
            VALUES
                (9999, array_fill(9::REAL, ARRAY[16])::VECTOR(16));
        "#,
    );
    assert_eq!(nearest_ids("am_pad", &query, 1, false), [9999]);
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

    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold` forced well below `n` so this is the
    // clustered IVF path (list pages exist at all) — the
    // flat bootstrap has none to sweep (see
    // `engine::vacuum`'s own module docstring).
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 17)",
        &[&format!("{table}_idx"), &table],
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

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(
            !meta.is_flat(),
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
    let recall = recall_of(
        &nearest_ids(table, probe, 10, true),
        &nearest_ids(table, probe, 10, false),
    );
    assert!(
        recall >= 0.8,
        "surviving-row recall regressed after the sweep: {recall}"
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
    dblink_exec(
        &conninfo,
        &format_sql("DROP TABLE IF EXISTS %I", &[&table]),
    );
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(%L)
                )
            "#,
            &[&table, &dim],
        ),
    );

    let vectors = deterministic_clustered_vectors(53, n, dim, 8);
    // The other backend takes no `$n`: the rows go in as one
    // `vector[]` literal, ids by their order.
    let elements: Vec<String> = vectors
        .iter()
        .map(|v| format!("\"{}\"", vector_literal(v)))
        .collect();
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                INSERT INTO %I (id, embedding)
                SELECT
                    u.id,
                    u.v
                FROM UNNEST(%L::VECTOR[]) WITH ORDINALITY AS u(v, id)
            "#,
            &[&table, &format!("{{{}}}", elements.join(","))],
        ),
    );

    dblink_exec(
        &conninfo,
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, seed = 5)",
            &[&format!("{table}_idx"), &table],
        ),
    );

    // Delete the physically-last quarter of the heap (freshly
    // bulk- loaded, so id order tracks heap block order)
    // — the candidate rows for `VACUUM (TRUNCATE true)`
    // to actually reclaim pages from.
    let tail_start = (n - n / 4) as i64;
    dblink_exec(
        &conninfo,
        &format_sql(
            r#"
                DELETE FROM %I
                WHERE
                    id >= %L
            "#,
            &[&table, &tail_start],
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
        &format_sql("VACUUM ( TRUNCATE TRUE) %I", &[&table]),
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
        Spi::get_one_with_args::<i64>(
            r#"
                SELECT get_byte(p, 44)::BIGINT + (get_byte(p,
                    45)::BIGINT << 8) + (get_byte(p,
                    46)::BIGINT << 16) + (get_byte(p,
                    47)::BIGINT << 24)
                FROM get_raw_page($1, 'main', 0) AS p
            "#,
            &[index.into()],
        )
        .expect("code_bits query")
        .expect("not null")
    };

    let table_low = "am_code_bits_low";
    let dim_low = 128;
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table_low, &dim_low],
    ))
    .expect("create low-dim table");
    let vectors_low =
        deterministic_clustered_vectors(71, 200, dim_low, 5);
    bulk_insert_vectors(table_low, &vectors_low);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 71)",
        &[&format!("{table_low}_idx"), &table_low],
    ))
    .expect("create low-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_low}_idx")),
        256,
        "128d codes are padded to the 256-bit minimum"
    );

    let table_high = "am_code_bits_high";
    let dim_high = 768;
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table_high, &dim_high],
    ))
    .expect("create high-dim table");
    let vectors_high =
        deterministic_clustered_vectors(72, 200, dim_high, 5);
    bulk_insert_vectors(table_high, &vectors_high);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 72)",
        &[&format!("{table_high}_idx"), &table_high],
    ))
    .expect("create high-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_high}_idx")),
        768,
        "768d codes are 768 bits"
    );
}

/// The dimension cap (`pages::max_dimension`) is
/// checked at `ambuild` whatever the row count: this 5-row table
/// would otherwise build flat and only meet the cap at a later
/// REINDEX at scale.
#[pg_test]
fn am_dim_cap_rejected_even_for_a_flat_size_table() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_dimension();
    let dim = cap + 1;
    let table = "am_dim_cap_flat";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, 5, dim, 1);
    bulk_insert_vectors(table, &vectors);

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();
    let message = outcome
        .expect_err("a dimension above the cap must be rejected");
    assert!(
        message.contains("supports at most")
            && message.contains(&cap.to_string()),
        "message = {message}"
    );
}

/// A column at exactly `max_dimension()` builds clustered
/// and scans; one past it is rejected naming the cap. Pins the cap on
/// 8KB pages (3776: 16 codes of 472 bytes, with 16 records' 29 bytes
/// and a 40-byte header, are the most in 8168) so a layout change
/// can't move it silently.
#[pg_test]
fn am_dim_cap_exact_boundary() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_dimension();
    assert_eq!(cap, 3776, "documented cap on 8KB pages");

    let table = "am_dim_cap_exact";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &cap],
    ))
    .expect("create cap-dim table");
    let vectors = deterministic_clustered_vectors(92, 20, cap, 2);
    bulk_insert_vectors(table, &vectors);
    // small_n_threshold below the row count: this must exercise
    // the real IVF path (a one-entry-per-page centroid
    // directory), not the flat bootstrap's one zero
    // centroid.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 92)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("a cap-dim column must build a clustered index");
    let top1 = nearest_ids(table, &vectors[3], 1, false);
    assert_eq!(top1, vec![4], "cap-dim index must scan correctly");
    assert_eq!(last_scan_mode(), "h", "must be the clustered path");

    // One past the cap: rejected, naming the exact cap.
    let table2 = "am_dim_cap_exact_plus1";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table2, &(cap + 1)],
    ))
    .expect("create cap+1 table");
    expect_ddl_error(
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops)",
            &[&format!("{table2}_idx"), &table2],
        ),
        &format!("supports at most {cap} dimensions"),
    );
}
