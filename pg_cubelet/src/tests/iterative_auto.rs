// =========================================================================
// `cubelet.iterative_scan = auto` (the default): a native index's
// first batch is exactly what `off` returns, and a `LIMIT`
// the first batch cannot fill is served by a `relaxed_order`
// continuation that leaves the rows already handed out aside.
// =========================================================================

/// `vectors` behind a native index at its calibrated defaults
/// (`index_with`: more reloptions).
fn auto_table(
    table: &str,
    vectors: &[Vec<f32>],
    index_with: &'static str,
) {
    let dim = vectors[0].len();
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    );
    insert_in_chunks(table, "id, embedding", vectors, |_| {
        String::new()
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (%s)",
        &[&format!("{table}_idx"), &table, &index_with],
    );
}

/// At the defaults a `LIMIT` above the rescore pool is filled
/// with the nearest rows: the pool is the calibrated 100-row
/// minimum and `off` cuts `LIMIT 200` and `LIMIT 1000` there.
#[pg_test]
fn am_iterative_scan_auto_fills_limit_200_and_1000_on_a_20k_index() {
    install_am_opclasses();
    let table = "am_auto_fill";
    // 6-d uniform rows: the estimate ranks them well at depth
    // (recall@200 reads 0.93). The pool is pinned to the
    // calibrated minimum so it stays below both LIMITs on any
    // CPU.
    let all = uniform_random_vectors(312, 20_030, 6);
    let (rows, queries) = all.split_at(20_000);
    auto_table(table, rows, "seed = 312, rescore_multiplier = 1");
    let meta = index_meta(&format!("{table}_idx"));
    let pool = meta.default_pool() as usize;
    assert_eq!(pool, 100, "premise: the pool is below both LIMITs");

    for k in [200usize, 1_000] {
        let (mut recall, mut off_recall, mut off_rows) =
            (0.0, 0.0, 0usize);
        for query in queries {
            let exact = nearest_ids(table, query, k, true);

            reset_iterative_scan();
            let got = nearest_ids(table, query, k, false);
            assert_eq!(
                got.len(),
                k,
                "LIMIT {k} is filled at the defaults"
            );
            let distinct: std::collections::HashSet<i64> =
                got.iter().copied().collect();
            assert_eq!(distinct.len(), k, "no row twice");
            let stats = scan_stats();
            assert!(stats.batches >= 2 && !stats.capped, "{stats:?}");
            assert!(
                stats.lists_probed as u32 > meta.default_nprobe(),
                "the continuation reads more lists than the first \
                 batch: {stats:?}"
            );
            recall += recall_of(&exact, &got);

            set_iterative_scan("off");
            let short = nearest_ids(table, query, k, false);
            assert!(
                short.len() <= pool,
                "off returns the rescored pool at most: {} rows",
                short.len()
            );
            off_rows += short.len();
            off_recall += recall_of(&exact, &short);
        }
        let c = queries.len() as f64;
        stat_line(&format!(
            "auto fill (20,000 x 6d, pool {pool}): LIMIT {k}: {k} \
             rows at the defaults, recall@{k} {:.3}; off {:.0} \
             rows, recall {:.3}",
            recall / c,
            off_rows as f64 / c,
            off_recall / c
        ));
        assert!(
            recall / c >= 0.9,
            "recall@{k} at the defaults: {}",
            recall / c
        );
    }
}

/// A query the first batch satisfies: the default's first batch is
/// `off`'s, so ids, distances and counters equal `off`'s (the pool is
/// pinned to the 100-row floor, so `rescored` agrees too), and it
/// reads the calibrated lists, not the uncalibrated count an explicit
/// `relaxed_order` starts with (about three times the time for a
/// `LIMIT 10` here).
#[pg_test]
fn am_iterative_scan_auto_limit_10_is_what_off_returns() {
    install_am_opclasses();
    let table = "am_auto_first";
    let (n, n_queries, components, dim) = (20_000, 20, 100, 128);
    let all = gaussian_mixture(
        13,
        n + n_queries,
        dim,
        components,
        SEPARATION_128D,
    );
    let (rows, queries) = all.split_at(n);
    auto_table(table, rows, "seed = 13, rescore_multiplier = 1");
    let meta = index_meta(&format!("{table}_idx"));
    assert_eq!(
        meta.default_pool(),
        100,
        "premise: the 100-row floor, where the early stop saves \
         nothing"
    );
    let calibrated = meta.default_nprobe() as i32;

    let run = |k: usize, query: &[f32]| {
        let found = ranked_rows(table, "true", query, k, false);
        (found, scan_stats(), scan_detail())
    };
    for query in queries {
        for k in [1usize, 10, 50, 100] {
            set_iterative_scan("off");
            let off = run(k, query);
            reset_iterative_scan();
            let auto = run(k, query);
            assert_eq!(
                auto, off,
                "LIMIT {k}: ids, order and counters are off's"
            );
            assert_eq!(auto.1.batches, 1, "LIMIT {k}: one batch");
            assert_eq!(
                auto.1.lists_probed, calibrated,
                "LIMIT {k}: the calibrated lists"
            );
        }
    }

    // With the whole pool rescored (`scan_prune = off`, a pool of
    // 300) the first batch is the pool: a `LIMIT` up to
    // it is one batch as well, and the ids are `off`'s.
    Spi::run("SET cubelet.scan_prune = OFF")
        .expect("rescore the whole pool");
    Spi::run("SET cubelet.rescore_multiplier = 3")
        .expect("a pool of 300");

    for query in queries.iter().take(5) {
        for k in [150usize, 300] {
            set_iterative_scan("off");
            let off = run(k, query);
            assert_eq!(
                off.0.len(),
                k,
                "premise: off rescores the whole pool"
            );
            reset_iterative_scan();
            let auto = run(k, query);
            assert_eq!(auto, off, "LIMIT {k} of a pool of 300");
            assert_eq!(auto.1.batches, 1);
        }
    }
}

/// 1 % of the rows behind a key pushed into the index: `LIMIT 10`
/// returns `off`'s rows and `LIMIT 100` is filled, at the
/// defaults and when the first batch is too small for it (ten
/// percent of the lists, a pool of 100), where `off` returns
/// less.
#[pg_test]
fn am_iterative_scan_auto_fills_limit_100_behind_a_one_percent_key() {
    let case = rq_case("unnormalised_128_l2");
    let data = tk::mixture(&case.spec, 20_000, 40, 0x17E8);
    let tenant = |id: i64| -> i64 {
        if id % 100 == 0 {
            7
        } else {
            id % 6
        }
    };
    let table = "rq_auto_key";
    rq_table(table, 128, ", tenant int4");
    rq_load(table, 1, &data.vectors, Some(&tenant));
    let index = rq_index(table, RQ_L2, ", tenant", "seed = 47");
    rq_assert_format_3(&index);
    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();

    Spi::run("SET cubelet.force_scan_mode = 'h'")
        .expect("1 % is mode L by default");
    rq_assert_uses_index(
        table,
        RQ_L2,
        "WHERE tenant = 7",
        &queries[0],
    );
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    let limit_100 = |query: &String| {
        let ids = rq_ids(&rq_query_sql(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            query,
            100,
        ));
        assert!(
            ids.iter().all(|id| id % 100 == 0),
            "only rows of the key come back"
        );
        (ids.len(), scan_stats().summary())
    };

    // The shipped defaults: lists, pool and mode as a user has
    // them.
    for query in &queries {
        let (rows, (_, _, capped)) = limit_100(query);
        assert!(
            rows == 100 && !capped,
            "defaults: {rows} rows, capped {capped}"
        );
    }
    assert_eq!(last_scan_mode(), "h");

    // A `LIMIT 10` the first batch satisfies is `off`'s top rows
    // from the same lists, scan phase included; the early stop
    // only rescores fewer of the pool (`off` rescores all of it).
    let limit_10 = |query: &String| {
        let ids = rq_ids(&rq_query_sql(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            query,
            10,
        ));
        (ids, scan_stats(), scan_detail())
    };
    for query in queries.iter().take(10) {
        set_iterative_scan("off");
        let off = limit_10(query);
        reset_iterative_scan();
        let auto = limit_10(query);
        assert_eq!(
            (&auto.0, &auto.2),
            (&off.0, &off.2),
            "ids, order, scan phase"
        );
        assert_eq!(
            (auto.1.batches, auto.1.lists_probed),
            (1, off.1.lists_probed)
        );
        assert!(
            auto.1.rescored <= off.1.rescored,
            "{:?} against {:?}",
            auto.1,
            off.1
        );
    }

    // A first batch that cannot fill it.
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("a small first batch");
    rq_set_pool(1);
    set_iterative_scan("off");
    for query in queries.iter().take(20) {
        let (rows, (batches, _, _)) = limit_100(query);
        assert!(
            rows < 100 && batches == 1,
            "off under-fills: {rows} rows"
        );
    }
    reset_iterative_scan();

    for query in queries.iter().take(20) {
        let (rows, (batches, rescored, capped)) = limit_100(query);
        assert!(
            rows == 100 && batches > 1 && rescored >= 100 && !capped,
            "the default probes further: {rows} rows, {batches} \
             batches, {rescored} rescored"
        );
    }
}

/// A `LIMIT` the first batch cannot fill gets the rest in a
/// continuation that never repeats a row of the first batch,
/// serves what `off` returned first, and counts every rescored
/// row against `cubelet.max_scan_tuples` (the first batch is
/// never cut, a later slice is).
#[pg_test]
fn am_iterative_scan_auto_continues_without_repeating_the_first_batch()
 {
    install_am_opclasses();
    let table = "am_auto_cont";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];

    set_iterative_scan("off");
    let off = ranked_rows(table, "true", query, 150, false);
    assert_eq!(off.len(), 100, "off stops at the rescore pool");

    reset_iterative_scan();
    let auto = ranked_rows(table, "true", query, 150, false);
    assert_eq!(auto.len(), 150, "the default fills LIMIT 150");
    assert_eq!(
        ids_of(&auto)[..100],
        ids_of(&off)[..],
        "the first batch is exactly what off returns"
    );
    let distinct: std::collections::HashSet<i64> =
        ids_of(&auto).into_iter().collect();
    assert_eq!(
        distinct.len(),
        150,
        "the continuation leaves the first batch out"
    );
    assert!(scan_stats().batches >= 2);

    let hundred = ranked_rows(table, "true", query, 100, false);
    assert_eq!(
        ids_of(&hundred),
        ids_of(&off),
        "LIMIT 100 is the first batch"
    );
    assert_eq!(scan_stats().batches, 1, "and needs no continuation");

    Spi::run("SET cubelet.max_scan_tuples = 120").expect("cap");
    let cut = ranked_rows(table, "true", query, 300, false);
    assert_eq!(
        cut.len(),
        120,
        "the first batch of 100 plus the 20 the cap leaves"
    );
    assert!(
        scan_stats().capped,
        "capped: the cap ended it, not the lists"
    );

    Spi::run("SET cubelet.max_scan_tuples = 50")
        .expect("cap below the first batch");
    let first = ranked_rows(table, "true", query, 300, false);
    assert_eq!(
        ids_of(&first),
        ids_of(&off),
        "the first batch is never cut"
    );
    assert!(scan_stats().capped);
}

/// The continuation leaves out every candidate the first batch
/// fetched, found or not: a row whose heap tuple is dead
/// (deleted, index entry not yet vacuumed) is not fetched again,
/// and does not count twice against `cubelet.max_scan_tuples`.
#[pg_test]
fn am_iterative_scan_auto_does_not_fetch_a_dead_candidate_of_the_first_batch_again()
 {
    install_am_opclasses();
    let table = "am_auto_dead";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];

    set_iterative_scan("off");
    let first =
        ids_of(&ranked_rows(table, "true", query, 100, false));
    assert_eq!(
        first.len(),
        100,
        "premise: the first batch holds the pool"
    );
    let dead = &first[..60];
    Spi::run_with_args(
        &format_sql(
            r#"
                DELETE FROM %I
                WHERE
                    id = ANY ($1)
            "#,
            &[&table],
        ),
        &[dead.to_vec().into()],
    )
    .expect("delete 60 rows of the first batch");
    let live = ids_of(&ranked_rows(table, "true", query, 100, false));
    assert_eq!(
        live,
        first[60..],
        "off: the 40 live rows of the same 100 candidates"
    );
    assert_eq!(
        scan_stats().rescored,
        100,
        "all 100 candidates were fetched"
    );

    reset_iterative_scan();
    let auto = ids_of(&ranked_rows(table, "true", query, 140, false));
    assert_eq!(auto.len(), 140, "the first batch's 40 and 100 more");
    assert_eq!(auto[..40], first[60..], "the first batch is off's");
    let distinct: std::collections::HashSet<i64> =
        auto.iter().copied().collect();
    assert_eq!(distinct.len(), 140, "no row twice");
    assert!(
        auto.iter().all(|id| !dead.contains(id)),
        "no deleted row"
    );
    let stats = scan_stats();
    assert_eq!(
        (stats.batches, stats.rescored),
        (2, 200),
        "the 60 dead candidates are fetched once, in the first \
         batch: {stats:?}"
    );
}

/// A first batch that admits nothing (the pushed key has no rows
/// in the nearest lists) does not exempt the next slice from
/// `cubelet.max_scan_tuples`: the first slice that finds rows is
/// cut to the cap, under `auto` and the explicit iterative modes.
#[pg_test]
fn am_iterative_scan_cap_holds_after_an_empty_first_batch() {
    let table = "am_iter_empty_first";
    let near = uniform_random_vectors(77, 2_000, 16);
    let far = uniform_random_vectors(78, 2_000, 16)
        .into_iter()
        .map(|v| v.into_iter().map(|x| x + 1_000.0).collect());
    let vectors: Vec<Vec<f32>> =
        near.into_iter().chain(far).collect();
    let tenant = |id: i64| -> i64 {
        if id > 2_000 && id % 4 == 0 {
            7
        } else {
            id % 6
        }
    };
    rq_table(table, 16, ", tenant int4");
    rq_load(table, 1, &vectors, Some(&tenant));
    let index = rq_index(
        table,
        RQ_L2,
        ", tenant",
        "seed = 77, n_lists = 20, small_n_threshold = 10",
    );
    rq_assert_format_3(&index);
    let query = rq_literal(&vectors[3]);
    let sql =
        rq_query_sql(table, RQ_L2, "WHERE tenant = 7", &query, 100);

    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("mode H");
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("two lists a step");
    rq_assert_uses_index(table, RQ_L2, "WHERE tenant = 7", &query);
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    set_iterative_scan("off");
    assert!(
        rq_ids(&sql).is_empty(),
        "premise: the nearest lists hold no row of the key"
    );

    Spi::run("SET cubelet.max_scan_tuples = 50")
        .expect("cap below the pool");
    for mode in ["auto", "relaxed_order"] {
        set_iterative_scan(mode);
        let ids = rq_ids(&sql);
        let ScanStats {
            rescored, capped, ..
        } = scan_stats();
        assert!(
            rescored <= 50 && capped && ids.len() <= 50,
            "{mode}: {} rows, {rescored} rescored, capped {capped}",
            ids.len()
        );
        assert!(!ids.is_empty(), "{mode}: the far lists are reached");
    }
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
}

/// A residual `WHERE` the index cannot push (1 in 333 rows) fills
/// a `LIMIT 10` at the defaults: the first batch holds a few
/// matches (`off` stops there), the continuation finds the rest.
#[pg_test]
fn am_iterative_scan_auto_fills_a_selective_residual_where() {
    install_am_opclasses();
    let table = "am_auto_residual";
    let (n, dim, n_clusters, n_tenants) = (8_000, 24, 20, 333);
    let vectors =
        deterministic_clustered_vectors(201, n, dim, n_clusters);
    build_residual_table(
        table,
        &vectors,
        n_tenants,
        "seed = 201, n_lists = 100",
    );
    assert_residual_plan_uses_index(
        table,
        "tenant = 7",
        &vectors[7],
        10,
    );

    let (mut recall, mut under_filled) = (0.0, 0);
    let queries =
        [11usize, 1_009, 2_003, 3_001, 4_999, 5_501, 6_607, 7_919];
    for &row in &queries {
        let where_sql =
            format_sql("tenant = %L", &[&((row + 100) % n_tenants)]);
        let query = &vectors[row];
        let exact =
            filtered_nearest_ids(table, &where_sql, query, 10, true);
        assert_eq!(
            exact.len(),
            10,
            "the fixture has at least 10 matches"
        );

        set_iterative_scan("off");
        under_filled += usize::from(
            filtered_nearest_ids(table, &where_sql, query, 10, false)
                .len()
                < 10,
        );

        reset_iterative_scan();
        let got =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            got.len(),
            10,
            "the default fills the LIMIT (query row {row})"
        );
        let stats = scan_stats();
        assert!(stats.batches > 1 && !stats.capped, "{stats:?}");
        recall += recall_of(&exact, &got);
    }
    assert!(under_filled > 0, "premise: off under-fills here");
    let mean = recall / queries.len() as f64;
    stat_line(&format!(
        "auto residual (8,000 x 24d, 1 in 333): off under-filled \
         {under_filled} of {} queries, default recall@10 {mean:.3}",
        queries.len()
    ));
    assert!(mean >= 0.9, "mean recall@10 = {mean}");
}

/// `auto` behind a residual `WHERE` (1 in 333 rows) with
/// `cubelet.max_scan_tuples` below the pool: the first batch
/// is never cut and nothing is rescored after it (`capped`); a
/// cap just above it cuts the continuation's first slice to
/// what is left. No error either way, and every row returned
/// still passes the `WHERE`.
#[pg_test]
fn am_iterative_scan_auto_behind_a_residual_where_ends_quietly_at_a_cap_below_the_pool()
 {
    install_am_opclasses();
    let table = "am_auto_resid_cap";
    let (n, dim, n_clusters, n_tenants) = (8_000, 24, 20, 333);
    let vectors =
        deterministic_clustered_vectors(201, n, dim, n_clusters);
    build_residual_table(
        table,
        &vectors,
        n_tenants,
        "seed = 201, n_lists = 100",
    );
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("a batch of 10 lists");
    Spi::run("SET cubelet.rescore_multiplier = 3")
        .expect("a pool of 300");
    Spi::run("SET cubelet.scan_prune = OFF")
        .expect("the first batch rescores the pool");
    assert_residual_plan_uses_index(
        table,
        "tenant = 7",
        &vectors[7],
        10,
    );

    let pool = 300;
    let mut under_filled = 0;
    for &row in
        &[11usize, 1_009, 2_003, 3_001, 4_999, 5_501, 6_607, 7_919]
    {
        let tenant = (row + 100) % n_tenants;
        let where_sql = format_sql("tenant = %L", &[&tenant]);
        let query = &vectors[row];
        let passes =
            |id: &i64| (*id as usize - 1) % n_tenants == tenant;

        // The default cap: the continuation fills the LIMIT.
        let rows =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(rows.len(), 10, "query row {row}");
        let ScanStats {
            batches,
            rescored,
            capped,
            ..
        } = scan_stats();
        assert!(
            batches > 1 && rescored > pool && !capped,
            "row {row}"
        );

        // Below the pool: the first batch, whole, and then the
        // cap.
        Spi::run("SET cubelet.max_scan_tuples = 50")
            .expect("a cap below the pool");
        let rows =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            scan_stats().summary(),
            (1, pool, true),
            "row {row}"
        );
        assert!(
            rows.len() <= 10 && rows.iter().all(passes),
            "row {row}: {rows:?}"
        );
        under_filled += usize::from(rows.len() < 10);

        // Just above it: the continuation's first slice is cut to
        // the 50 the cap leaves.
        Spi::run("SET cubelet.max_scan_tuples = 350")
            .expect("a cap above the pool");
        let rows =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        let ScanStats {
            batches,
            rescored,
            capped,
            ..
        } = scan_stats();
        assert!(
            batches > 1 && rescored == 350 && capped,
            "row {row}"
        );
        assert!(rows.iter().all(passes), "row {row}: {rows:?}");
        Spi::run("RESET cubelet.max_scan_tuples")
            .expect("default cap");
    }
    assert!(
        under_filled > 0,
        "premise: a cap below the pool leaves the LIMIT short"
    );
}

/// A rescan starts fresh whether or not the scan before it needed
/// its continuation: an inner scan that stopped inside its
/// first batch leaves nothing for the next outer row, and one
/// that went on does not hand its rows to the next.
#[pg_test]
fn am_iterative_scan_auto_rescans_start_fresh() {
    install_am_opclasses();
    let table = "am_auto_rescan";
    let vectors = build_pool_100_table(table);

    for limit in [10usize, 150] {
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let sql = format_sql(
            r#"
                SELECT
                    q.id AS k,
                    ARRAY (
                    SELECT t.id
                    FROM %I AS t
                    ORDER BY t.embedding <-> q.embedding
                    LIMIT %L
                ) AS ids
                FROM %I AS q
                WHERE
                    q.id IN (4, 1001, 2002, 3003)
                ORDER BY q.id
            "#,
            &[&table, &limit, &table],
        );
        let plan = explain_lines(&sql).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );
        let rows: Vec<(i64, Vec<i64>)> = Spi::connect(|client| {
            client
                .select(&sql, None, &[])
                .expect("nested loop query")
                .map(|row| {
                    (
                        row.get_by_name::<i64, _>("k")
                            .unwrap()
                            .unwrap(),
                        row.get_by_name::<Vec<i64>, _>("ids")
                            .unwrap()
                            .unwrap(),
                    )
                })
                .collect()
        });
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert_eq!(rows.len(), 4);
        for (id, ids) in rows {
            let fresh = ranked_rows(
                table,
                "true",
                &vectors[id as usize - 1],
                limit,
                false,
            );
            assert_eq!(
                ids.len(),
                limit,
                "LIMIT {limit}, outer row {id}"
            );
            assert_eq!(
                ids,
                ids_of(&fresh),
                "LIMIT {limit}, outer row {id}"
            );
        }
    }
}

fn relaxed_residual_rows_and_recall(
    table: &str,
    vectors: &[Vec<f32>],
    n_tenants: usize,
) -> (f64, f64) {
    set_iterative_scan("relaxed_order");
    let queries: Vec<usize> = (0..20).map(|q| q * 397 + 11).collect();
    let (mut rows, mut recall) = (0.0, 0.0);
    for &row in &queries {
        let where_sql =
            format_sql("tenant = %L", &[&((row + 100) % n_tenants)]);
        let exact = filtered_nearest_ids(
            table,
            &where_sql,
            &vectors[row],
            10,
            true,
        );
        let got = filtered_nearest_ids(
            table,
            &where_sql,
            &vectors[row],
            10,
            false,
        );
        rows += got.len() as f64;
        recall += recall_of(&exact, &got);
    }

    (rows / queries.len() as f64, recall / queries.len() as f64)
}

/// Defaults probe 40 of 100 lists (~3200 candidates) but rescore
/// a pool of 1000; the residual only runs after that cut.
#[pg_test]
fn am_iterative_scan_deepens_to_fill_the_limit_at_default_settings() {
    install_am_opclasses();
    let table = "am_iter_deep_clustered";
    let vectors = deterministic_clustered_vectors(201, 8_000, 24, 20);
    build_residual_table(
        table,
        &vectors,
        333,
        "seed = 201, n_lists = 100",
    );

    let (rows, recall) =
        relaxed_residual_rows_and_recall(table, &vectors, 333);
    eprintln!(
        "pg_cubelet: deepen, clustered, defaults: rows {rows}, \
         recall@10 {recall}"
    );
    assert_eq!(rows, 10.0, "relaxed_order must fill every LIMIT 10");
    assert!(recall >= 0.9, "mean recall@10 = {recall}");
    assert!(scan_stats().deepened >= 1, "{:?}", scan_stats());
}

/// The 24 matching rows lie anywhere, so at defaults (40 of 100
/// lists) recall is bounded by list coverage; with every list
/// probed only the estimate's ranking is left.
#[pg_test]
fn am_iterative_scan_deepens_on_uniform_data_too() {
    install_am_opclasses();
    let table = "am_iter_deep_uniform";
    let vectors = uniform_random_vectors(301, 8_000, 24);
    build_residual_table(
        table,
        &vectors,
        333,
        "seed = 201, n_lists = 100",
    );

    let (rows, recall) =
        relaxed_residual_rows_and_recall(table, &vectors, 333);
    eprintln!(
        "pg_cubelet: deepen, uniform, defaults: rows {rows}, \
         recall@10 {recall}"
    );
    assert_eq!(rows, 10.0, "relaxed_order must fill every LIMIT 10");
    assert!(scan_stats().deepened >= 1, "{:?}", scan_stats());

    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("set scan_fraction");
    // A 24-d column's code is padded to 256 bits, and with every
    // list probed only the ranking by estimate is left:
    // recall@10 here is 0.925 at a pool of 300 (0.870 on the
    // 64-bit code it had before the minimum width).
    Spi::run("SET cubelet.rescore_multiplier = 3")
        .expect("set rescore_multiplier");
    let (rows, recall) =
        relaxed_residual_rows_and_recall(table, &vectors, 333);
    eprintln!(
        "pg_cubelet: deepen, uniform, all lists: rows {rows}, \
         recall@10 {recall}"
    );
    assert_eq!(rows, 10.0, "relaxed_order must fill every LIMIT 10");
    assert!(recall >= 0.9, "mean recall@10 = {recall}");
}

/// Sets `scan_fraction` 0.1, so `build_pool_100_table` probes 7
/// of 64 lists, and lists that first set by exact distance:
/// an `off` scan with a pool big enough for all of them.
fn first_probed_set(
    table: &str,
    query: &[f32],
) -> Vec<(i64, f64)> {
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    Spi::run("SET cubelet.rescore_multiplier = 1000")
        .expect("set rescore_multiplier");
    set_iterative_scan("off");
    let set = ranked_rows(table, "true", query, 4_000, false);
    Spi::run("RESET cubelet.rescore_multiplier")
        .expect("reset rescore_multiplier");

    set
}

fn id_set(rows: &[(i64, f64)]) -> std::collections::BTreeSet<i64> {
    rows.iter().map(|(id, _)| *id).collect()
}

#[pg_test]
fn am_iterative_scan_exhausts_the_probed_lists_before_probing_more() {
    install_am_opclasses();
    let table = "am_iter_deep_first";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let first = first_probed_set(table, query);
    let c = first.len();
    assert!(
        (300..1_000).contains(&c),
        "premise: 7 lists hold {c} rows"
    );
    let slices = c.div_ceil(100) as i32;

    set_iterative_scan("relaxed_order");
    let rows = ranked_rows(table, "true", query, c, false);
    assert_eq!(
        id_set(&rows),
        id_set(&first),
        "LIMIT = the first set"
    );
    assert_eq!(
        scan_stats(),
        ScanStats {
            batches: slices,
            rescored: c as i64,
            capped: false,
            deepened: slices - 1,
            lists_probed: 7,
        }
    );

    let rows = ranked_rows(table, "true", query, c + 1, false);
    assert_eq!(
        id_set(&rows[..c]),
        id_set(&first),
        "the first set comes first"
    );
    assert!(
        !id_set(&first).contains(&rows[c].0),
        "row {} is new",
        c + 1
    );
    assert_eq!(
        scan_stats(),
        ScanStats {
            batches: slices + 1,
            rescored: c as i64 + 100,
            capped: false,
            deepened: slices - 1,
            lists_probed: 14,
        }
    );

    let all = ranked_rows(table, "true", query, 4_000, false);
    assert_eq!(id_set(&all).len(), 4_000, "every row exactly once");
    let stats = scan_stats();
    assert_eq!(
        (stats.rescored, stats.capped),
        (4_000, false),
        "{stats:?}"
    );
}

/// The residual passes the 30 farthest rows of the first set: the
/// bottom of its estimate ranking, still short of any new list.
#[pg_test]
fn am_iterative_scan_finds_a_deep_residual_match_without_probing_more_lists()
 {
    install_am_opclasses();
    let table = "am_iter_deep_residual";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let first = first_probed_set(table, query);
    let floor = first[first.len() - 31].1;
    let where_sql = format_sql(
        "embedding <-> %L::vector > %L",
        &[&vector_literal(query), &floor],
    );
    assert_residual_plan_uses_index(table, &where_sql, query, 5);

    set_iterative_scan("relaxed_order");
    let rows = ranked_rows(table, &where_sql, query, 5, false);
    assert_eq!(rows.len(), 5);
    assert!(
        id_set(&rows).is_subset(&id_set(&first)),
        "a list beyond the first set was probed: {rows:?}"
    );
    let stats = scan_stats();
    assert_eq!(stats.lists_probed, 7, "{stats:?}");
    assert!(stats.deepened >= 2, "{stats:?}");
    assert_eq!(stats.batches, stats.deepened + 1, "{stats:?}");
}

#[pg_test]
fn am_iterative_scan_cap_ends_the_scan_between_deepened_slices() {
    install_am_opclasses();
    let table = "am_iter_deep_cap";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let first = first_probed_set(table, query);
    assert!(first.len() > 200, "premise: {} rows", first.len());

    Spi::run("SET cubelet.max_scan_tuples = 150")
        .expect("set max_scan_tuples");

    for mode in ["relaxed_order", "strict_order"] {
        set_iterative_scan(mode);
        let rows = ranked_rows(table, "true", query, 1_000, false);
        assert!(
            id_set(&rows).is_subset(&id_set(&first)),
            "{mode}: a list beyond the first set was probed"
        );
        assert_eq!(
            scan_stats(),
            ScanStats {
                batches: 2,
                rescored: 150,
                capped: true,
                deepened: 1,
                lists_probed: 7,
            },
            "{mode}"
        );
    }
}

#[pg_test]
fn am_iterative_scan_deepens_under_a_pushed_key() {
    install_am_opclasses();
    let table = "am_iter_deep_key";
    let vectors = uniform_random_vectors(207, 4_000, 16);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16),
                tenant BIGINT
            )
        "#,
        &[&table],
    );
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 4).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 207, rescore_multiplier = 1)",
        &[&format!("{table}_idx"), &table],
    );
    set_iterative_scan("relaxed_order");

    let ids = filtered_nearest_ids(
        table,
        "tenant = 2",
        &vectors[5],
        300,
        false,
    );
    assert_eq!(last_scan_mode(), "h");
    assert_eq!(ids.len(), 300);
    assert!(ids.iter().all(|id| (id - 1) % 4 == 2), "only tenant 2");
    let distinct: std::collections::HashSet<i64> =
        ids.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        300,
        "lists are disjoint: no row twice"
    );
    let stats = scan_stats();
    assert_eq!(stats.lists_probed, 32, "{stats:?}");
    assert_eq!((stats.batches, stats.deepened), (3, 2), "{stats:?}");
}

#[pg_test]
fn am_iterative_scan_strict_order_stays_monotone_across_deepened_slices()
 {
    install_am_opclasses();
    let table = "am_iter_deep_strict";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");

    // A LIMIT above the 7 probed lists' rows: below it
    // strict_order refills from rows relaxed_order
    // returns too, as soon as the 256-bit codes rank well enough
    // that few rows are dropped.
    set_iterative_scan("relaxed_order");
    let relaxed = ranked_rows(table, "true", query, 4_000, false);
    set_iterative_scan("strict_order");
    let strict = ranked_rows(table, "true", query, 4_000, false);
    let stats = scan_stats();

    assert!(
        strict.windows(2).all(|p| p[0].1 <= p[1].1 + 1e-4),
        "strict_order must be monotone: {strict:?}"
    );
    assert!(
        relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
        "premise: slices overlap in distance"
    );
    assert!(
        strict.len() >= 100 && strict.len() < relaxed.len(),
        "strict {} rows vs relaxed {}",
        strict.len(),
        relaxed.len()
    );
    assert!(stats.deepened >= 1, "{stats:?}");
}

#[pg_test]
fn am_iterative_scan_rescan_discards_the_unserved_candidates() {
    install_am_opclasses();
    let table = "am_iter_deep_rescan";
    let vectors = build_pool_100_table(table);
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    set_iterative_scan("relaxed_order");

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let sql = format_sql(
        r#"
            SELECT
                q.id AS k,
                ARRAY (
                SELECT t.id
                FROM %I AS t
                ORDER BY t.embedding <-> q.embedding
                LIMIT 150
            ) AS ids
            FROM %I AS q
            WHERE
                q.id IN (4, 1001, 3001)
            ORDER BY q.id
        "#,
        &[&table, &table],
    );
    let plan = explain_lines(&sql).join("\n");
    assert!(plan.contains(&format!("{table}_idx")), "plan: {plan}");
    let rows: Vec<(i64, Vec<i64>)> = Spi::connect(|client| {
        client
            .select(&sql, None, &[])
            .expect("nested loop query")
            .map(|row| {
                (
                    row.get_by_name::<i64, _>("k").unwrap().unwrap(),
                    row.get_by_name::<Vec<i64>, _>("ids")
                        .unwrap()
                        .unwrap(),
                )
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");

    assert_eq!(rows.len(), 3);

    for (id, ids) in rows {
        let fresh = ranked_rows(
            table,
            "true",
            &vectors[id as usize - 1],
            150,
            false,
        );
        assert_eq!(ids, ids_of(&fresh), "query row {id}");
    }
}

/// m1, widen path: a pool as large as the first set makes batch 2
/// a freshly probed set. The cap cuts it to the rows it leaves.
#[pg_test]
fn am_iterative_scan_cap_cuts_a_widened_batch_to_the_rows_left() {
    install_am_opclasses();
    let table = "am_iter_cap_widen_slice";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let c = first_probed_set(table, query).len() as i64;
    Spi::run("SET cubelet.rescore_multiplier = 1000")
        .expect("set rescore_multiplier");
    run_fmt("SET cubelet.max_scan_tuples = %L", &[&(c + 50)]);
    set_iterative_scan("relaxed_order");

    let rows = ranked_rows(table, "true", query, 4_000, false);
    assert_eq!(
        rows.len() as i64,
        c + 50,
        "batch 1 = the first set, batch 2 = 50 rows"
    );
    assert_eq!(
        scan_stats(),
        ScanStats {
            batches: 2,
            rescored: c + 50,
            capped: true,
            deepened: 0,
            lists_probed: 14,
        }
    );
}

/// Pinned: the scan widens only after every candidate of the
/// probed lists is rescored, and the cap counts rescored
/// rows. A cap below the first set's size ends it before a
/// second list is read, so a residual whose matches lie in
/// unprobed lists finds nothing (at 1M rows the default cap
/// is that cap). A cap at the set's size lets it widen.
#[pg_test]
fn am_iterative_scan_cap_below_the_first_set_never_widens() {
    install_am_opclasses();
    let table = "am_iter_cap_no_widen";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let first = first_probed_set(table, query);
    let c = first.len() as i64;
    assert!(c > 250, "premise: the first set holds {c} rows");
    let in_first: Vec<String> =
        first.iter().map(|(id, _)| id.to_string()).collect();
    let where_sql = format_sql(
        "id <> ALL (%L::bigint[])",
        &[&format!("{{{}}}", in_first.join(","))],
    );
    assert_residual_plan_uses_index(table, &where_sql, query, 10);
    set_iterative_scan("relaxed_order");

    Spi::run("SET cubelet.max_scan_tuples = 150").expect("set cap");
    let rows = ranked_rows(table, &where_sql, query, 10, false);
    assert!(
        rows.is_empty(),
        "no match lies in the probed lists: {rows:?}"
    );
    let stats = scan_stats();
    assert!(stats.capped, "{stats:?}");
    assert_eq!(stats.lists_probed, 7, "never widens: {stats:?}");
    assert!(
        stats.rescored < c,
        "the cap ended it inside the first set: {stats:?}"
    );

    run_fmt("SET cubelet.max_scan_tuples = %L", &[&(c + 100)]);
    let rows = ranked_rows(table, &where_sql, query, 10, false);
    assert_eq!(
        rows.len(),
        10,
        "a cap at the set's size lets it widen"
    );
    let stats = scan_stats();
    assert!(!stats.capped && stats.lists_probed > 7, "{stats:?}");
}

/// `(id, distance)` rows of an arbitrary query selecting `id` and
/// `d`.
fn rows_of_sql(sql: &str) -> Vec<(i64, f64)> {
    Spi::connect(|client| {
        client
            .select(sql, None, &[])
            .expect("rows_of_sql query")
            .map(|row| {
                (
                    row.get_by_name::<i64, _>("id").unwrap().unwrap(),
                    row.get_by_name::<f64, _>("d").unwrap().unwrap(),
                )
            })
            .collect()
    })
}

/// `relaxed_order` is batch-wise for every plan node that
/// consumes the index order. An Incremental Sort (secondary
/// `ORDER BY` column) trusts it and emits a later batch's
/// rows out of order; `strict_order` stays monotone.
#[pg_test]
fn am_iterative_scan_order_consuming_nodes_see_the_batch_wise_order()
{
    install_am_opclasses();
    let table = "am_iter_incsort";
    let vectors = build_pool_100_table(table);
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    let q = vector_literal(&vectors[3]);
    let sql = format_sql(
        r#"
            SELECT
                id,
                embedding <-> %L::VECTOR AS d
            FROM %I
            ORDER BY embedding <-> %L::VECTOR, id
            LIMIT 250
        "#,
        &[&q, &table, &q],
    );
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&sql).join("\n");
    assert!(plan.contains("Incremental Sort"), "plan: {plan}");
    assert!(plan.contains(&format!("{table}_idx")), "plan: {plan}");

    set_iterative_scan("relaxed_order");
    let relaxed = rows_of_sql(&sql);
    assert_eq!(relaxed.len(), 250);
    assert!(
        relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
        "the Incremental Sort must pass the later batches' order \
         on: {relaxed:?}"
    );

    set_iterative_scan("strict_order");
    let strict = rows_of_sql(&sql);
    assert!(
        strict.len() >= 100,
        "batch 1 passes in full: {}",
        strict.len()
    );
    assert!(
        strict.windows(2).all(|p| p[0].1 <= p[1].1 + 1e-4),
        "strict_order must be monotone through the sort: {strict:?}"
    );
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
}

/// Pinned: on uniform data later slices mostly hold rows closer
/// than the last one served, so `strict_order` drops them and
/// rescores until the lists run out (here the whole table)
/// for the rows `off` already had. An early end loses rows on
/// clustered data (probe), so the bill stays and the docs
/// steer to `relaxed_order` plus a CTE re-sort.
#[pg_test]
fn am_iterative_scan_strict_order_pays_for_the_whole_table_on_uniform_data()
 {
    install_am_opclasses();
    let table = "am_iter_strict_burn";
    let n = 8_000;
    let vectors = uniform_random_vectors(301, n, 24);
    build_residual_table(
        table,
        &vectors,
        333,
        "seed = 201, n_lists = 100",
    );

    let queries: Vec<usize> = (0..20).map(|q| q * 397 + 11).collect();
    let (mut off_rows, mut relaxed_rows, mut strict_rows) = (0, 0, 0);
    for &row in &queries {
        let where_sql =
            format_sql("tenant = %L", &[&((row + 100) % 333)]);
        let query = &vectors[row];
        set_iterative_scan("off");
        off_rows +=
            filtered_nearest_ids(table, &where_sql, query, 10, false)
                .len();
        set_iterative_scan("relaxed_order");
        relaxed_rows +=
            filtered_nearest_ids(table, &where_sql, query, 10, false)
                .len();
        set_iterative_scan("strict_order");
        strict_rows +=
            filtered_nearest_ids(table, &where_sql, query, 10, false)
                .len();
        let stats = scan_stats();
        assert_eq!(
            (stats.rescored, stats.capped),
            (n as i64, false),
            "strict_order rescored the whole table: {stats:?}"
        );
    }
    assert_eq!(
        relaxed_rows,
        10 * queries.len(),
        "relaxed_order fills every LIMIT"
    );
    assert!(
        off_rows <= strict_rows
            && strict_rows < relaxed_rows * 7 / 10,
        "off {off_rows}, strict {strict_rows}, relaxed \
         {relaxed_rows} rows over {} queries",
        queries.len()
    );
}

/// m2: a probe step the pushed key empties (no record of the next
/// lists carries it) is an empty batch: counted, no heap
/// fetch, and the scan walks on to the lists that hold the
/// key's rows. Tenant 1 is the cluster farthest from the
/// query, so the nearest lists match nothing.
#[pg_test]
fn am_iterative_scan_walks_past_probe_steps_the_pushed_key_empties() {
    install_am_opclasses();
    let table = "am_iter_empty_step";
    let (n, dim, n_clusters) = (6_000, 24, 20);
    let vectors =
        deterministic_clustered_vectors(208, n, dim, n_clusters);
    let query = &vectors[0];
    let sq = |v: &[f32]| -> f32 {
        v.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum()
    };
    let far_cluster = (0..n)
        .max_by(|&a, &b| sq(&vectors[a]).total_cmp(&sq(&vectors[b])))
        .unwrap()
        % n_clusters;
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some(u8::from(i % n_clusters == far_cluster).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 208)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    Spi::run("SET cubelet.force_scan_mode = 'h'")
        .expect("force mode H");
    set_iterative_scan("relaxed_order");
    assert_filtered_plan_uses_index(table, "tenant = 1", query, 10);

    let ids =
        filtered_nearest_ids(table, "tenant = 1", query, 10, false);
    assert_eq!(last_scan_mode(), "h");
    assert_eq!(ids.len(), 10);
    let stats = scan_stats();
    assert!(
        stats.lists_probed >= 32,
        "the first steps match nothing: {stats:?}"
    );
    assert!(
        0 < stats.rescored && stats.rescored <= 300,
        "only the key's rows are rescored: {stats:?}"
    );
}

/// m4: `last_scan_stats()` belongs to the session. A scan zeroes
/// it on its first batch and every later batch of any scan
/// adds to it, so two scans in one statement report the one
/// that started last (in a nested loop its last inner rescan)
/// plus later batches of the other.
#[pg_test]
fn am_iterative_scan_stats_follow_the_scan_that_started_last() {
    install_am_opclasses();
    let (outer, inner) =
        ("am_iter_stats_outer", "am_iter_stats_inner");
    let vectors = build_pool_100_table(outer);
    build_pool_100_table(inner);
    set_iterative_scan("relaxed_order");
    let (q_outer, q_inner) = (&vectors[3], &vectors[5]);
    let (lit_outer, lit_inner) =
        (vector_literal(q_outer), vector_literal(q_inner));

    // Each scan alone: two batches for LIMIT 150 over a pool of
    // 100.
    ranked_rows(inner, "true", q_inner, 150, false);
    let inner_alone = scan_stats();
    ranked_rows(outer, "true", q_outer, 150, false);
    let outer_alone = scan_stats();
    assert_eq!((inner_alone.batches, outer_alone.batches), (2, 2));

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let run = |sql: &str| -> usize {
        let plan = explain_lines(sql).join("\n");
        assert!(
            plan.contains(&format!("{outer}_idx")),
            "plan: {plan}"
        );
        assert!(
            plan.contains(&format!("{inner}_idx")),
            "plan: {plan}"
        );
        Spi::connect(|client| {
            client.select(sql, None, &[]).expect("query").count()
        })
    };

    // Nested loop: the outer scan serves 3 rows from its first
    // batch and each of them rescans the inner one, which
    // resets the counters.
    let nested = format_sql(
        r#"
            SELECT
                o.id AS k,
                x.id AS id
            FROM
                (
                SELECT
                    id,
                    embedding
                FROM %I
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 3
            ) AS o
            CROSS JOIN
                LATERAL (
                SELECT i.id
                FROM %I AS i
                ORDER BY i.embedding <-> o.embedding
                LIMIT 150
            ) AS x
        "#,
        &[&outer, &lit_outer, &inner],
    );
    assert_eq!(run(&nested), 3 * 150);
    let nested_stats = scan_stats();
    let last_outer =
        ids_of(&ranked_rows(outer, "true", q_outer, 3, false))[2];
    ranked_rows(
        inner,
        "true",
        &vectors[last_outer as usize - 1],
        150,
        false,
    );
    assert_eq!(
        nested_stats,
        scan_stats(),
        "the last inner rescan, not the outer scan"
    );

    // An uncorrelated subquery runs once, on the first outer row,
    // between the outer scan's first and second batch:
    // the second adds to what the inner scan left.
    let interleaved = format_sql(
        r#"
            SELECT
                o.id AS id,
                (
                SELECT COUNT(*)
                FROM (
                    SELECT i.id
                    FROM %I AS i
                    ORDER BY i.embedding <-> %L::VECTOR
                    LIMIT 150
                ) AS s
            ) AS n
            FROM (
                SELECT id
                FROM %I
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 150
            ) AS o
        "#,
        &[&inner, &lit_inner, &outer, &lit_outer],
    );
    assert_eq!(run(&interleaved), 150);
    assert_eq!(
        scan_stats(),
        ScanStats {
            batches: inner_alone.batches + outer_alone.batches - 1,
            rescored: inner_alone.rescored + outer_alone.rescored
                - 100,
            capped: false,
            deepened: inner_alone.deepened + outer_alone.deepened,
            lists_probed: inner_alone.lists_probed,
        }
    );
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
}

/// `FETCH {how} FROM {cursor}`: the ids it returns (`how` is SQL,
/// so a literal).
fn fetch_ids(
    cursor: &str,
    how: &'static str,
) -> Vec<i64> {
    let sql = format_sql("FETCH %s FROM %I", &[&how, &cursor]);

    Spi::connect_mut(|client| {
        client
            .update(&sql, None, &[])
            .expect("fetch")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    })
}

/// An index sweep between two fetches of an open cursor: the
/// continuation holds heap TIDs and reads pages a sweep compacts in
/// place, so nothing may be skipped or served twice. A real VACUUM
/// can't purge a row the cursor's snapshot sees; this sweep is the
/// worst case.
#[pg_test]
fn am_iterative_scan_survives_an_index_sweep_between_fetches() {
    install_am_opclasses();
    let table = "am_iter_sweep";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let first = id_set(&first_probed_set(table, query));
    set_iterative_scan("relaxed_order");
    let all =
        id_set(&ranked_rows(table, "true", query, 4_000, false));
    assert_eq!(all.len(), 4_000);

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let sql = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
        "#,
        &[&table, &vector_literal(query)],
    );
    let plan = explain_lines(&sql).join("\n");
    assert!(plan.contains(&format!("{table}_idx")), "plan: {plan}");
    run_fmt("DECLARE c CURSOR FOR %s", &[&sql]);
    let served = fetch_ids("c", "100");
    assert_eq!(served.len(), 100, "batch 1 is served");

    let deleted: std::collections::BTreeSet<i64> =
        all.iter().copied().filter(|id| id % 5 == 0).collect();
    let ctids = ctid_map(table);
    let dead: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = deleted
        .iter()
        .map(|id| {
            let (block, offset) = ctids[&id.to_string()]
                .split_once(':')
                .expect("block:offset");
            (block.parse().unwrap(), offset.parse().unwrap())
        })
        .collect();
    run_fmt(
        r#"
            DELETE FROM %I
            WHERE
                id %% 5 = 0
        "#,
        &[&table],
    );
    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    let swept = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        let stats = crate::engine::vacuum::bulk_delete(
            index,
            &meta,
            crate::engine::vacuum::dead_set_predicate(dead),
        );
        drop(index_open);
        stats
    };
    assert_eq!(
        swept.dead,
        deleted.len() as u64,
        "the sweep dropped them all"
    );

    let rest = fetch_ids("c", "ALL");
    let union: Vec<i64> =
        served.iter().chain(&rest).copied().collect();
    let distinct: std::collections::BTreeSet<i64> =
        union.iter().copied().collect();
    assert_eq!(distinct.len(), union.len(), "no row served twice");
    let expected: std::collections::BTreeSet<i64> = all
        .iter()
        .copied()
        .filter(|id| !deleted.contains(id) || first.contains(id))
        .collect();
    assert_eq!(
        distinct, expected,
        "every surviving row, plus the deleted ones already probed \
         (the snapshot sees them)"
    );
    Spi::run("CLOSE c").expect("close cursor");
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
}

/// Missing test 2: an ERROR mid-continuation (the live `IvfCont`
/// is dropped by the memory-context callback, not
/// `amendscan`) leaves the next statement unaffected. The
/// qual raises on a batch-2 row, or the AM raises probing a
/// corrupt list of its second step.
fn recovers_from_an_error_mid_continuation(
    table: &str,
    mode: &str,
) {
    install_am_opclasses();
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    let q = vector_literal(query);
    let c = first_probed_set(table, query).len();
    set_iterative_scan(mode);
    let baseline = ranked_rows(table, "true", query, 4_000, false);
    assert_eq!(baseline.len(), 4_000);
    set_iterative_scan("off");
    let off = ranked_rows(table, "true", query, 100, false);
    set_iterative_scan(mode);
    assert_eq!(
        baseline[..100],
        off[..],
        "premise: batch 1 is what off returns"
    );

    // (1) The qual raises on a row served from batch 2.
    let boom_id = baseline[120].0;
    Spi::run(
        r#"
            CREATE FUNCTION am_iter_boom(bigint, bigint) RETURNS
                BOOLEAN
                LANGUAGE plpgsql
                AS $f$
            BEGIN IF $1 = $2 THEN RAISE EXCEPTION 'am_iter_boom';
                END IF; RETURN true; END
            $f$
        "#,
    )
    .expect("create function");
    assert_residual_plan_uses_index(
        table,
        &format_sql("am_iter_boom(id, %L)", &[&boom_id]),
        query,
        300,
    );
    let raising = format_sql(
        "DO $do$ BEGIN PERFORM id FROM %I WHERE am_iter_boom(id, %L) \
         ORDER BY embedding <-> %L::vector LIMIT 300; RAISE \
         EXCEPTION 'the qual did not raise'; EXCEPTION WHEN \
         raise_exception THEN IF SQLERRM <> 'am_iter_boom' THEN \
         RAISE; END IF; END $do$",
        &[&table, &boom_id, &q],
    );
    for _ in 0..3 {
        // `ranked_rows` turns the seqscan back on.
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        Spi::run(&raising)
            .expect("the DO block swallows the qual's error");
        assert_eq!(
            ranked_rows(table, "true", query, 4_000, false),
            baseline
        );
    }

    // (2) The AM raises: a row of the second set lives on a page
    // whose chain loops back to itself, so the widen step fails.
    let row_in_second_set = baseline[c + 10].0;
    let (blkno, next) = Spi::get_two_with_args::<i64, i64>(
        &format_sql(
            r#"
                SELECT
                    p.blkno,
                    p.next_blkno
                FROM cubelet._debug_list_pages($1::REGCLASS) AS p
                WHERE
                    (
                        SELECT ctid::TEXT
                        FROM %I
                        WHERE
                            id = $2
                    ) = ANY (p.tids)
            "#,
            &[&table],
        ),
        &[format!("{table}_idx").into(), row_in_second_set.into()],
    )
    .expect("page query");
    let (blkno, next) =
        (blkno.expect("page") as u32, next.expect("next"));
    let next = if next < 0 {
        crate::engine::metapage::INVALID_BLOCK
    } else {
        next as u32
    };
    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    let poke = |to: u32| {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        crate::engine::vacuum::test_set_next_block(index, blkno, to);
        drop(index_open);
    };
    poke(blkno);
    let corrupt = format_sql(
        "DO $do$ BEGIN PERFORM id FROM %I ORDER BY embedding <-> \
         %L::vector LIMIT 4000; RAISE EXCEPTION 'the scan did not \
         raise'; EXCEPTION WHEN OTHERS THEN IF SQLERRM NOT LIKE \
         '%%cyclic%%' THEN RAISE; END IF; END $do$",
        &[&table, &q],
    );
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    for _ in 0..3 {
        Spi::run(&corrupt)
            .expect("the DO block swallows the scan's error");
    }
    poke(next);
    assert_eq!(
        ranked_rows(table, "true", query, 4_000, false),
        baseline
    );
}

#[pg_test]
fn am_iterative_scan_recovers_from_an_error_mid_continuation() {
    recovers_from_an_error_mid_continuation(
        "am_iter_error",
        "relaxed_order",
    );
}

/// The same under `auto`, whose continuation starts over (a fresh
/// `IvfCont`) after the first batch.
#[pg_test]
fn am_iterative_scan_auto_recovers_from_an_error_mid_continuation() {
    recovers_from_an_error_mid_continuation(
        "am_iter_error_auto",
        "auto",
    );
}

/// A first batch that probed every list and fetched every row has
/// nothing left to find, so `auto` reads what `off` reads;
/// with a pool below the table, or lists left unprobed, it does go
/// on.
#[pg_test]
fn am_iterative_scan_auto_starts_no_continuation_after_a_whole_first_batch()
 {
    install_am_opclasses();
    let table = "am_auto_whole";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");
    Spi::run("SET cubelet.rescore_multiplier = 50")
        .expect("a pool above the 4,000 rows");
    Spi::run("SET cubelet.scan_prune = OFF")
        .expect("fetch the whole pool");

    for where_sql in ["true", "tenant = 3"] {
        let all =
            ranked_rows(table, where_sql, query, 5_000, true).len();
        set_iterative_scan("off");
        let off = ranked_rows(table, where_sql, query, 5_000, false);
        let off_stats = scan_stats();
        reset_iterative_scan();
        let auto = ranked_rows(table, where_sql, query, 5_000, false);
        assert_eq!(auto.len(), all, "{where_sql}: every row");
        assert_eq!(auto, off, "{where_sql}");
        assert_eq!(
            scan_stats(),
            off_stats,
            "{where_sql}: no second scan"
        );
    }

    Spi::run("SET cubelet.rescore_multiplier = 1")
        .expect("a pool below the table");
    set_iterative_scan("off");
    ranked_rows(table, "true", query, 5_000, false);
    let off_lists = scan_stats().lists_probed;
    reset_iterative_scan();
    assert_eq!(
        ranked_rows(table, "true", query, 5_000, false).len(),
        4_000
    );
    let stats = scan_stats();
    assert!(stats.lists_probed > off_lists, "{stats:?}");

    // Every row of the probed lists fetched, but not every list
    // probed.
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("leave lists unprobed");
    Spi::run("SET cubelet.rescore_multiplier = 50")
        .expect("a pool above the 4,000 rows");
    set_iterative_scan("off");
    let off = ranked_rows(table, "true", query, 5_000, false);
    assert!(off.len() < 4_000, "{} rows", off.len());
    let off_stats = scan_stats();
    assert_eq!(off_stats.rescored as usize, off.len());
    reset_iterative_scan();
    assert_eq!(
        ranked_rows(table, "true", query, 5_000, false).len(),
        4_000
    );
    let stats = scan_stats();
    assert!(stats.lists_probed > off_stats.lists_probed, "{stats:?}");
}

/// The same where most lists are empty: they are none left to probe.
#[pg_test]
fn am_iterative_scan_auto_counts_no_empty_list_as_left_to_probe() {
    install_am_opclasses();
    // Rows all alike fill one list, which takes the later ones too.
    let mut vectors = vec![vec![1.0; 8]; 200];
    vectors.extend(uniform_random_vectors(211, 100, 8));
    let case = SplitCase {
        built: 200,
        options: "n_lists = 8, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("am_auto_empty")
    };
    case.build(&vectors);
    assert_eq!(index_meta(&case.index()).n_lists, 8);
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");
    Spi::run("SET cubelet.rescore_multiplier = 50")
        .expect("a pool above the 300 rows");
    Spi::run("SET cubelet.scan_prune = OFF")
        .expect("fetch the whole pool");
    let query = &vectors[250];

    set_iterative_scan("off");
    let off = ranked_rows(case.table, "true", query, 500, false);
    let off_stats = scan_stats();
    reset_iterative_scan();
    let auto = ranked_rows(case.table, "true", query, 500, false);

    assert_eq!(off_stats.lists_probed, 1, "{off_stats:?}");
    assert_eq!(auto.len(), vectors.len());
    assert_eq!(auto, off);
    assert_eq!(scan_stats(), off_stats, "no second scan");
}

/// Missing test 3: cursor `FETCH` across a batch boundary, `MOVE`
/// and `SCROLL`. The AM cannot scan backward (`amcanbackward
/// = false`), so the planner puts a Material node on a
/// scrollable cursor and replays the stream.
#[pg_test]
fn am_iterative_scan_serves_cursor_fetch_move_and_scroll() {
    install_am_opclasses();
    let table = "am_iter_cursor";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");

    // `auto` serves the same stream through its continuation (the
    // first batch, then a relaxed_order scan that leaves it out).
    for mode in ["relaxed_order", "auto"] {
        set_iterative_scan(mode);
        let plain =
            ids_of(&ranked_rows(table, "true", query, 4_000, false));
        assert_eq!(plain.len(), 4_000, "{mode}");

        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let sql = format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> %L::VECTOR
            "#,
            &[&table, &vector_literal(query)],
        );
        let scroll_plan = explain_lines(&format_sql(
            "DECLARE c SCROLL CURSOR FOR %s",
            &[&sql],
        ))
        .join("\n");
        assert!(
            scroll_plan.contains("Materialize"),
            "plan: {scroll_plan}"
        );
        assert!(
            scroll_plan.contains(&format!("{table}_idx")),
            "plan: {scroll_plan}"
        );
        let forward_plan = explain_lines(&format_sql(
            "DECLARE c CURSOR FOR %s",
            &[&sql],
        ))
        .join("\n");
        assert!(
            !forward_plan.contains("Materialize"),
            "plan: {forward_plan}"
        );
        assert!(
            forward_plan.contains(&format!("{table}_idx")),
            "plan: {forward_plan}"
        );

        // Forward only: FETCH across the batch boundary (100),
        // MOVE, FETCH ALL.
        run_fmt("DECLARE f CURSOR FOR %s", &[&sql]);
        assert_eq!(fetch_ids("f", "150"), plain[..150]);
        Spi::run("MOVE FORWARD 20 IN f").expect("move");
        assert_eq!(fetch_ids("f", "10"), plain[170..180]);
        assert_eq!(fetch_ids("f", "ALL"), plain[180..]);

        // Scrollable: backward and absolute fetches replay the
        // same stream.
        run_fmt("DECLARE s SCROLL CURSOR FOR %s", &[&sql]);
        assert_eq!(fetch_ids("s", "150"), plain[..150]);
        let back: Vec<i64> =
            plain[99..149].iter().rev().copied().collect();
        assert_eq!(fetch_ids("s", "BACKWARD 50"), back);
        Spi::run("MOVE ABSOLUTE 0 IN s").expect("move to the start");
        assert_eq!(fetch_ids("s", "200"), plain[..200]);
        assert_eq!(fetch_ids("s", "ALL"), plain[200..]);
        let reversed: Vec<i64> =
            plain.iter().rev().copied().collect();
        assert_eq!(fetch_ids("s", "BACKWARD ALL"), reversed);
        Spi::run("CLOSE f").expect("close cursor");
        Spi::run("CLOSE s").expect("close scroll cursor");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
    }
}
