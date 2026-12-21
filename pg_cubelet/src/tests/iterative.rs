// =========================================================================
// Iterative scan (`cubelet.iterative_scan`,
// `cubelet.max_scan_tuples`, `cubelet.last_scan_stats()`):
// the native AM keeps probing past its first batch while the
// executor still wants rows (a residual qual, or a LIMIT
// above the rescore pool).
// =========================================================================

/// `auto` is the boot value: a native index reads it as an
/// `off`-sized first batch and a `relaxed_order` continuation
/// after it.
#[pg_test]
fn am_iterative_scan_gucs_default_auto_and_validate() {
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.iterative_scan")
            .expect("SHOW iterative_scan"),
        Some("auto".to_string())
    );
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.max_scan_tuples")
            .expect("SHOW max_scan_tuples"),
        Some("20000".to_string())
    );
    for mode in ["relaxed_order", "strict_order", "off", "auto"] {
        set_iterative_scan(mode);
        assert_eq!(
            Spi::get_one::<String>("SHOW cubelet.iterative_scan")
                .unwrap(),
            Some(mode.to_string())
        );
    }
    set_iterative_scan("off");
    reset_iterative_scan();
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.iterative_scan")
            .unwrap(),
        Some("auto".to_string()),
        "RESET returns to auto"
    );
    expect_ddl_error(
        "SET cubelet.iterative_scan = 'sideways'",
        "invalid value for parameter \"cubelet.iterative_scan\"",
    );
    expect_ddl_error(
        "SET cubelet.max_scan_tuples = 0",
        "0 is outside the valid range for parameter \
         \"cubelet.max_scan_tuples\"",
    );
    Spi::run("SET cubelet.max_scan_tuples = 1").expect("min is 1");
}

/// `last_scan_stats()` counts one batch per native scan (here
/// `off`), in mode H and mode L alike, and starts over with
/// every scan.
#[pg_test]
fn am_last_scan_stats_reports_one_batch_per_native_scan() {
    install_am_opclasses();
    let table = "am_scan_stats";
    let (n, dim, n_tenants) = (3_000, 16, 100);
    let vectors =
        deterministic_clustered_vectors(23, n, dim, n_tenants);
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
        Some((i % n_tenants).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 23)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    let lists = Spi::get_one_with_args::<i64>(
        r#"
            SELECT COUNT(DISTINCT list_idx)
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[format!("{table}_idx").into()],
    )
    .expect("list count query")
    .expect("count is never NULL");

    nearest_ids(table, &vectors[5], 10, false);
    assert_eq!(last_scan_mode(), "h");
    let ScanStats {
        batches,
        rescored,
        capped,
        ..
    } = scan_stats();
    assert!(batches == 1 && rescored >= 10 && !capped);
    let stats = scan_stats();
    let probed = i64::from(stats.lists_probed);
    assert!(
        stats.deepened == 0 && 0 < probed && probed < lists,
        "{stats:?}"
    );

    // 30 rows carry tenant 7: mode L rescores exactly those.
    filtered_nearest_ids(table, "tenant = 7", &vectors[7], 10, false);
    assert_eq!(last_scan_mode(), "l");
    assert_eq!(scan_stats().summary(), (1, 30, false));
    let stats = scan_stats();
    assert!(stats.deepened == 0, "{stats:?}");
    assert_eq!(
        i64::from(stats.lists_probed),
        lists,
        "mode L reads every list"
    );
}

/// Test 1: a residual qual passing ~0.3% of 8k rows. `off` hands
/// the executor one batch and under-fills `LIMIT 10`;
/// `relaxed_order` keeps probing the next lists until the
/// executor is satisfied. The probe fraction is pinned so a
/// batch (10 of 100 lists, ~800 rows) fits the rescore pool:
/// the pool cut is blind to the residual qual, so list
/// coverage is all that limits recall here.
#[pg_test]
fn am_iterative_scan_relaxed_fills_limit_under_a_selective_residual()
{
    install_am_opclasses();
    let table = "am_iter_residual";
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
        .expect("set scan_fraction");
    assert_residual_plan_uses_index(
        table,
        "tenant = 7",
        &vectors[7],
        10,
    );

    let mut total_recall = 0.0;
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
            "the fixture must have >= 10 matches"
        );

        set_iterative_scan("off");
        let off =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert!(
            off.len() < 10,
            "off must under-fill: {} rows",
            off.len()
        );
        assert_eq!(
            scan_stats().batches,
            1,
            "off scans exactly one batch"
        );

        set_iterative_scan("relaxed_order");
        let relaxed =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            relaxed.len(),
            10,
            "relaxed_order must fill the LIMIT"
        );
        let ScanStats {
            batches, capped, ..
        } = scan_stats();
        assert!(
            batches > 1,
            "relaxed_order must continue: {batches} batches"
        );
        assert!(!capped);
        total_recall += recall_of(&exact, &relaxed);
    }
    let mean_recall = total_recall / queries.len() as f64;
    eprintln!(
        "pg_cubelet: iterative relaxed_order mean recall@10 = \
         {mean_recall}"
    );
    assert!(mean_recall >= 0.9, "mean recall@10 = {mean_recall}");
}

/// Test 2: `strict_order` is ordered but lossy. Uniform random
/// vectors, so each batch overlaps the previous one in
/// distance: `relaxed_order` emits out of order,
/// `strict_order` drops the rows that would break the
/// order and never returns fewer rows than `off`.
#[pg_test]
fn am_iterative_scan_strict_order_is_monotone_but_lossy() {
    install_am_opclasses();
    let table = "am_iter_strict";
    let vectors = uniform_random_vectors(202, 6_000, 16);
    // tenant = 5: ~3% of rows
    build_residual_table(table, &vectors, 33, "seed = 202");
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    let (where_sql, query, k) = ("tenant = 5", &vectors[17], 100);

    set_iterative_scan("off");
    let off = ranked_rows(table, where_sql, query, k, false);
    set_iterative_scan("relaxed_order");
    let relaxed = ranked_rows(table, where_sql, query, k, false);
    set_iterative_scan("strict_order");
    let strict = ranked_rows(table, where_sql, query, k, false);
    assert!(
        scan_stats().batches > 1,
        "strict_order must continue too"
    );

    for pair in strict.windows(2) {
        assert!(
            pair[0].1 <= pair[1].1 + 1e-4,
            "strict_order must be monotone: {strict:?}"
        );
    }
    assert!(
        relaxed.windows(2).any(|p| p[0].1 > p[1].1 + 1e-4),
        "the fixture must make relaxed_order emit out of order: \
         {relaxed:?}"
    );
    assert!(
        strict.len() >= off.len(),
        "strict {} rows vs off {}",
        strict.len(),
        off.len()
    );
    let relaxed_ids: std::collections::HashSet<i64> =
        ids_of(&relaxed).into_iter().collect();
    assert!(
        ids_of(&strict).iter().all(|id| relaxed_ids.contains(id)),
        "strict_order only ever drops rows relaxed_order would emit"
    );
    assert!(
        strict.len() < relaxed.len(),
        "strict_order must drop out-of-order rows: strict {} vs \
         relaxed {}",
        strict.len(),
        relaxed.len()
    );
}

/// Test 3: a `LIMIT` above the rescore pool is filled by
/// continuation batches; the first batch is exactly what
/// `off` returns.
#[pg_test]
fn am_iterative_scan_fills_a_limit_above_the_rescore_pool() {
    install_am_opclasses();
    let table = "am_iter_pool";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];
    // Iterative scans default to the uncalibrated list count and
    // `off` to the calibrated one: pin both to 7 lists so the first
    // batch is `off`'s.
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");

    set_iterative_scan("off");
    let off = ranked_rows(table, "true", query, 150, false);
    assert_eq!(off.len(), 100, "off stops at the rescore pool");

    set_iterative_scan("relaxed_order");
    let relaxed = ranked_rows(table, "true", query, 150, false);
    assert_eq!(
        relaxed.len(),
        150,
        "relaxed_order must fill LIMIT 150"
    );
    assert_eq!(
        ids_of(&relaxed)[..100],
        ids_of(&off)[..],
        "the first batch is exactly what off returns"
    );
    let distinct: std::collections::HashSet<i64> =
        ids_of(&relaxed).into_iter().collect();
    assert_eq!(
        distinct.len(),
        150,
        "lists are disjoint: no row twice"
    );
    assert!(scan_stats().batches >= 2);
}

/// Test 4: `max_scan_tuples` counts rescored rows and is checked
/// between batches; hitting it ends the scan quietly (no
/// error) and says so in `last_scan_stats()`.
#[pg_test]
fn am_iterative_scan_max_scan_tuples_ends_the_scan_quietly() {
    install_am_opclasses();
    let table = "am_iter_cap";
    let vectors = build_pool_100_table(table);
    let query = &vectors[3];

    // 7 of 64 lists per batch: lists are left over when the cap
    // hits. Batch 2 is cut to the 50 rows the cap leaves,
    // so the total is the cap itself.
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("set scan_fraction");
    Spi::run("SET cubelet.max_scan_tuples = 150")
        .expect("set max_scan_tuples");
    for mode in ["relaxed_order", "strict_order"] {
        set_iterative_scan(mode);
        let rows = ranked_rows(table, "true", query, 1_000, false);
        assert_eq!(
            scan_stats().summary(),
            (2, 150, true),
            "{mode}: ends after batch 2"
        );
        assert!(rows.len() <= 150, "{mode}: {} rows", rows.len());
        if mode == "relaxed_order" {
            assert_eq!(rows.len(), 150);
        }
    }

    // Like pgvector, the cap never cuts the first batch.
    Spi::run("SET cubelet.max_scan_tuples = 1")
        .expect("set max_scan_tuples");
    set_iterative_scan("relaxed_order");
    let rows = ranked_rows(table, "true", query, 1_000, false);
    assert_eq!(rows.len(), 100);
    assert_eq!(scan_stats().summary(), (1, 100, true));

    // A cap the LIMIT never reaches is not reported as hit.
    Spi::run("RESET cubelet.max_scan_tuples")
        .expect("reset max_scan_tuples");
    let rows = ranked_rows(table, "true", query, 250, false);
    assert_eq!(rows.len(), 250);
    assert!(!scan_stats().capped);
}

/// Test 5: a rescan (nested loop, parameterised scan key or query
/// vector) starts fresh. Tenant 0 runs mode H and its first
/// batch fills the LIMIT, leaving lists unprobed; the next
/// execution (tenant 7, mode L) must not continue them.
#[pg_test]
fn am_iterative_scan_rescan_starts_fresh() {
    install_am_opclasses();
    let table = "am_iter_rescan";
    let vectors = deterministic_clustered_vectors(205, 6_000, 24, 20);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(24),
                tenant BIGINT,
                grp BIGINT GENERATED ALWAYS AS (id %% 50) STORED
            )
        "#,
        &[&table],
    );
    // tenant 0 = 20% of rows (mode H), tenants 1..=79 ~1% each
    // (mode L).
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        if i.is_multiple_of(5) {
            Some("0".to_string())
        } else {
            Some((1 + i % 79).to_string())
        }
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 205)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");
    set_iterative_scan("relaxed_order");

    let query = &vectors[42];
    let q = vector_literal(query);
    let h =
        filtered_nearest_ids(table, "tenant = 0", query, 200, false);
    assert_eq!(last_scan_mode(), "h");
    assert_eq!(h.len(), 200);
    assert_eq!(
        scan_stats().batches,
        1,
        "premise: batch 1 fills the LIMIT"
    );
    let l =
        filtered_nearest_ids(table, "tenant = 7", query, 200, false);
    assert_eq!(last_scan_mode(), "l");
    assert!(!l.is_empty() && l.len() < 200, "premise: mode L drains");

    let ids_per_row = |sql: &str| -> Vec<(i64, Vec<i64>)> {
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(sql).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx")),
            "plan: {plan}"
        );
        let rows = Spi::connect(|client| {
            client
                .select(sql, None, &[])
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
        rows
    };

    // Parameterised scan key: H, L, H, L on one scan descriptor.
    let rows = ids_per_row(&format_sql(
        r#"
            SELECT
                p.tenant AS k,
                ARRAY (
                SELECT t.id
                FROM %I AS t
                WHERE
                    t.tenant = p.tenant
                ORDER BY t.embedding <-> %L::VECTOR
                LIMIT 200
            ) AS ids
            FROM (
                VALUES
                    (0::BIGINT),
                    (7::BIGINT),
                    (0::BIGINT),
                    (7::BIGINT)
            ) AS p(tenant)
        "#,
        &[&table, &q],
    ));
    let got: Vec<&Vec<i64>> =
        rows.iter().map(|(_, ids)| ids).collect();
    assert_eq!(
        got,
        vec![&h, &l, &h, &l],
        "every execution must match a fresh scan"
    );

    // Parameterised query vector with a residual qual.
    let rows = ids_per_row(&format_sql(
        r#"
            SELECT
                q.id AS k,
                ARRAY (
                SELECT t.id
                FROM %I AS t
                WHERE
                    t.grp = 3
                ORDER BY t.embedding <-> q.embedding
                LIMIT 10
            ) AS ids
            FROM %I AS q
            WHERE
                q.id IN (43, 2001, 4003)
            ORDER BY q.id
        "#,
        &[&table, &table],
    ));
    assert_eq!(rows.len(), 3);

    for (id, ids) in rows {
        let fresh = ranked_rows(
            table,
            "grp = 3",
            &vectors[id as usize - 1],
            10,
            false,
        );
        assert_eq!(ids, ids_of(&fresh), "query row {id}");
    }
}

/// Test 6: a text key (hash match + executor recheck) with a
/// residual qual. A record whose stored hash collides with the
/// wanted label sits in a continuation batch; the executor
/// recheck must still drop it, and NULL labels never match.
#[pg_test]
fn am_iterative_scan_text_key_recheck_applies_to_every_batch() {
    install_am_opclasses();
    let table = "am_iter_text";
    let (n, dim) = (6_000, 24);
    let vectors = deterministic_clustered_vectors(206, n, dim, 20);
    let label = |i: usize| {
        (!i.is_multiple_of(13)).then(|| format!("lbl-{}", i % 5))
    };
    let grp = |i: usize| (i / 5) % 25;
    // `grp` is generated: an UPDATE before CREATE INDEX (same
    // transaction) would leave the dead row versions
    // indexed and eat rescore-pool slots.
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant TEXT,
                grp BIGINT GENERATED ALWAYS AS (((id - 1) / 5) %%
                    25) STORED
            )
        "#,
        &[&table, &dim],
    );
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        label(i).map(|l| l.to_string())
    });
    // rescore_multiplier = 10: the premise is two batches, the
    // first half of the lists whole and then the rest; at
    // the default pool of 300 the first half alone takes two.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 206, rescore_multiplier = 10)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create text-filtered index");
    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");

    let where_sql = "tenant = 'lbl-1' AND grp = 7";
    let query = &vectors[1];
    assert_filtered_plan_uses_index(table, where_sql, query, 100);
    let expected: std::collections::BTreeSet<i64> = (0..n)
        .filter(|&i| {
            label(i).as_deref() == Some("lbl-1") && grp(i) == 7
        })
        .map(|i| i as i64 + 1)
        .collect();

    // The row the index will claim is a 'lbl-1': it satisfies the
    // residual but its heap label is 'lbl-2', and it is the
    // farthest such row, so it lives in the lists probed last.
    let sq_dist = |a: &[f32]| {
        a.iter()
            .zip(query)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
    };
    let victim = (0..n)
        .filter(|&i| {
            label(i).as_deref() == Some("lbl-2") && grp(i) == 7
        })
        .max_by(|&a, &b| {
            sq_dist(&vectors[a]).total_cmp(&sq_dist(&vectors[b]))
        })
        .expect("fixture has lbl-2 rows with grp 7");
    let (block, offset) = ctid_map(table)[&(victim + 1).to_string()]
        .split_once(':')
        .map(|(b, o)| {
            (b.parse::<u32>().unwrap(), o.parse::<u16>().unwrap())
        })
        .expect("block:offset");
    let tid = crate::engine::heap::tid_of((block, offset));
    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        let hash = crate::engine::filter::fnv1a64(b"lbl-1");
        assert!(crate::engine::vacuum::test_overwrite_filter_value(
            index, &meta, tid, hash
        ));
        drop(index_open);
    }

    // `where_sql`, inline.
    let analyze = format_sql(
        "(ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) SELECT id \
         FROM %I WHERE tenant = 'lbl-1' AND grp = 7 ORDER BY \
         embedding <-> %L::vector LIMIT 100",
        &[&table, &vector_literal(query)],
    );
    let analyzed = || {
        Spi::run("SET enable_seqscan = OFF")
            .expect("set enable_seqscan off");
        let plan = explain_lines(&analyze).join("\n");
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        plan
    };

    set_iterative_scan("off");
    let plan = analyzed();
    let off =
        ids_of(&ranked_rows(table, where_sql, query, 100, false));
    assert_eq!(last_scan_mode(), "h");
    assert!(
        off.len() < expected.len(),
        "off probes half the lists only"
    );
    assert!(
        !plan.contains("Rows Removed by Index Recheck"),
        "premise: the colliding record is not in the first batch: \
         {plan}"
    );

    set_iterative_scan("relaxed_order");
    let relaxed =
        ids_of(&ranked_rows(table, where_sql, query, 100, false));
    assert_eq!(scan_stats().batches, 2);
    assert_eq!(
        relaxed
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<i64>>(),
        expected,
        "all and only the matching rows: no collision victim, no \
         NULL label"
    );
    let plan = analyzed();
    assert!(
        plan.contains("Rows Removed by Index Recheck: 1"),
        "the continuation batch must be rechecked by the executor: \
         {plan}"
    );
}

/// Test 7: mode L and the flat path are complete by construction;
/// both GUCs leave them untouched.
#[pg_test]
fn am_iterative_scan_mode_l_and_flat_ignore_the_gucs() {
    install_am_opclasses();

    // Mode L: 100 tenants = 1% each, tenant == generator cluster.
    let table = "am_iter_mode_l";
    let (n, dim, n_tenants) = (6_000, 24, 100);
    let vectors =
        deterministic_clustered_vectors(21, n, dim, n_tenants);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant INTEGER
            )
        "#,
        &[&table, &dim],
    );
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 21)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");
    for tenant in [0usize, 42, 99] {
        let where_sql = format_sql("tenant = %L", &[&tenant]);
        let query = &vectors[tenant + n_tenants];
        let mut runs = Vec::new();
        for mode in ["off", "auto", "relaxed_order", "strict_order"] {
            set_iterative_scan(mode);
            // LIMIT above the 60 matches: the executor asks for
            // more after mode L has drained.
            let rows =
                ranked_rows(table, &where_sql, query, 200, false);
            assert_eq!(last_scan_mode(), "l");
            assert_eq!(
                scan_stats().summary(),
                (1, rows.len() as i64, false),
                "{mode}"
            );
            runs.push(rows);
        }
        assert_eq!(runs[0].len(), 60);
        assert!(
            runs.iter().all(|r| *r == runs[0]),
            "tenant {tenant}: {runs:?}"
        );
    }

    // Flat: 300 rows sit below small_n_threshold, so every row is
    // scored.
    let table = "am_iter_flat";
    let vectors = deterministic_clustered_vectors(22, 300, 16, 6);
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
        Some((i % 10).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create flat index");
    let exact =
        ranked_rows(table, "tenant = 3", &vectors[3], 100, true);
    assert_eq!(exact.len(), 30);

    for mode in ["off", "auto", "relaxed_order", "strict_order"] {
        set_iterative_scan(mode);
        let rows =
            ranked_rows(table, "tenant = 3", &vectors[3], 100, false);
        assert_eq!(last_scan_mode(), "flat");
        assert_eq!(rows, exact, "{mode}");
        let ScanStats {
            batches, capped, ..
        } = scan_stats();
        assert!(batches == 1 && !capped, "{mode}");
    }
}

/// Test 8: the first batch is exactly what `off` returns, so a
/// plain `ORDER BY .. LIMIT` is unchanged (see also
/// `am_scan_results_are_sorted_by_true_distance`, which
/// runs under the default `auto`, whose first batch is
/// `off`'s whatever the lists).
#[pg_test]
fn am_iterative_scan_first_batch_is_identical_to_off() {
    install_am_opclasses();
    let table = "am_iter_first_batch";
    let vectors = deterministic_clustered_vectors(7, 5_000, 32, 15);
    // Iterative scans default to the uncalibrated list count and
    // `off` to the calibrated one, and the default pool is 300 rows:
    // the first batch is `off`'s when both probe the same lists
    // and `LIMIT 1000` fits the pool, so pin all three.
    build_residual_table(
        table,
        &vectors,
        10,
        "seed = 7, rescore_multiplier = 10",
    );
    Spi::run("SET cubelet.scan_fraction = 0.5")
        .expect("same lists on every path");
    let query = &vectors[123];
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 50
        "#,
        &[&table, &vector_literal(query)],
    ))
    .join("\n");
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    assert!(plan.contains(&format!("{table}_idx")), "plan: {plan}");

    // `off` rescores the whole pool whatever `scan_prune` says
    // (it stops `auto`'s first batch only), so a LIMIT of
    // the whole pool is met by the first batch.
    for (prune, limit) in
        [("off", 50), ("off", 1_000), ("on", 50), ("on", 1_000)]
    {
        Spi::run(&format_sql(
            "SET cubelet.scan_prune = %L",
            &[&prune],
        ))
        .expect("scan_prune");
        set_iterative_scan("off");
        let off = ranked_rows(table, "true", query, limit, false);
        assert_eq!(off.len(), limit);
        for mode in ["relaxed_order", "strict_order"] {
            set_iterative_scan(mode);
            let rows =
                ranked_rows(table, "true", query, limit, false);
            assert_eq!(
                rows, off,
                "{mode}, LIMIT {limit}, scan_prune {prune}"
            );
            assert_eq!(
                scan_stats().batches,
                1,
                "{mode}: the LIMIT is met by batch 1"
            );
        }
    }
}
