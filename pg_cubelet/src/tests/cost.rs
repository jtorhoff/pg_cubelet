// =========================================================================
// amcostestimate (`engine/cost.rs`): a realistic clustered index wins
// at enable_seqscan = on, and a tiny (flat) table still seqscans.
// =========================================================================

/// On a realistic clustered table the planner picks the index at
/// `enable_seqscan = on`. 50k x 16d with pool 200 (rescore_multiplier
/// = 2): the Mackert-Lohman-priced pool fetches sit well under the
/// seqscan + top-N sort estimate.
#[pg_test]
fn am_costestimate_planner_picks_clustered_index_at_enable_seqscan_on()
 {
    install_am_opclasses();
    let table = "am_cost_realistic";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#,
        &[&table],
    );
    insert_random_vectors(table, 50_000, 16);
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 1000, \
         rescore_multiplier = 2)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);

    // Deliberately NO `SET enable_seqscan = off` anywhere in this
    // test.
    let explain = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 10
        "#,
        &[&table, &format!("[{}]", vec!["0.5"; 16].join(","))],
    );
    let plan = explain_lines(&explain).join("\n");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "the planner must pick the clustered index without the \
         enable_seqscan crutch: {plan}"
    );
    assert!(
        !plan.contains("Seq Scan"),
        "no seqscan should appear in the winning plan: {plan}"
    );

    // The estimate prices the first batch, which is all a `LIMIT
    // 10` asks for, and does not read
    // `cubelet.iterative_scan`: pin that, so the `auto` default
    // cannot move a plan or its costs.
    set_iterative_scan("off");
    assert_eq!(
        explain_lines(&explain).join("\n"),
        plan,
        "the plan of a LIMIT 10 does not depend on \
         cubelet.iterative_scan"
    );
}

/// The other half of the same contract: a tiny (flat) table keeps
/// seqscanning at `enable_seqscan = on`. The index rescores every
/// row, a random fetch each, for what the seqscan reads in order.
#[pg_test]
fn am_costestimate_seqscan_still_wins_on_a_tiny_flat_table() {
    install_am_opclasses();
    let table = "am_cost_tiny";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#,
        &[&table],
    );
    insert_random_vectors(table, 500, 16);
    // Default small_n_threshold (1_000) -> 500 rows build FLAT.
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);

    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 10
        "#,
        &[&table, &format!("[{}]", vec!["0.5"; 16].join(","))],
    ))
    .join("\n");
    assert!(
        plan.contains("Seq Scan"),
        "a tiny flat table must still seqscan at enable_seqscan = \
         on: {plan}"
    );
    assert!(
        !plan.contains(&format!("{table}_idx")),
        "the flat index must not win the tiny-table cost \
         comparison: {plan}"
    );
}

/// A flat index is priced for the rescore of every row it may hold,
/// past the default pool too, and with a key its build never saw: the
/// index was made on an empty table, so its stats page puts every
/// key's share at 0. The seqscan wins either way, and at the
/// `random_page_cost` advised for SSDs.
#[pg_test]
fn am_costestimate_prices_a_grown_flat_index_for_every_row() {
    install_am_opclasses();
    let table = "am_cost_grown";
    let index = format!("{table}_idx");
    let (n, dim) = (1_500, 768);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT,
                embedding VECTOR(%L),
                tenant INTEGER
            )
        "#,
        &[&table, &dim],
    );
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant)",
        &[&index, &table],
    );
    let vectors = gaussian_mixture(79, n, dim, 16, SEPARATION_768D);
    insert_in_chunks(
        table,
        "id, embedding, tenant",
        &vectors,
        |_| ", 1".to_string(),
    );
    run_fmt("ANALYZE %I", &[&table]);
    let meta = index_meta(&index);
    assert!(meta.is_flat());
    for pushed_key in [false, true] {
        let plan = crate::engine::cost::plan(
            &meta, n as f64, pushed_key, None,
        );
        assert_eq!(plan.rescored_rows(), n as f64);
    }

    // Deliberately NO `SET enable_seqscan = off`.
    let q = vector_literal(&vectors[7]);
    for random_page_cost in ["4", "1.1"] {
        run_fmt("SET random_page_cost = %L", &[&random_page_cost]);
        for quals in ["", "WHERE tenant = 1"] {
            let plan = explain_lines(&format_sql(
                r#"
                    SELECT id
                    FROM %I
                    %s
                    ORDER BY embedding <-> %L::VECTOR
                    LIMIT 10
                "#,
                &[&table, &quals, &q],
            ))
            .join("\n");
            assert!(
                plan.contains("Seq Scan"),
                "{quals}, {random_page_cost}: {plan}"
            );
        }
    }
}

/// A seqscan of vectors stored out of line is priced without its
/// TOAST fetches, one per row: the planner must still pick the lists,
/// at default settings (#78: it ran the seqscan, 4 times slower at
/// 1,000 rows). The fewer rows the quals leave the seqscan to
/// detoast, the higher the index's estimate, and so with the
/// vectors NULL. No primary key: the vector index is then the only
/// index path.
#[pg_test]
fn am_costestimate_picks_the_lists_when_vectors_are_out_of_line() {
    install_am_opclasses();
    let table = "am_cost_out_of_line";
    let (n, dim) = (1_000, 768);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    );
    let vectors = gaussian_mixture(78, n, dim, 16, SEPARATION_768D);
    insert_in_chunks(table, "id, embedding", &vectors, |_| {
        String::new()
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    assert!(!index_meta(&format!("{table}_idx")).is_flat());
    let sizes = r#"
        SELECT
            pg_relation_size(oid) / 8192,
            pg_relation_size(reltoastrelid) / 8192
        FROM pg_class
        WHERE
            oid = $1::REGCLASS
    "#;
    let (heap_pages, toast_pages) =
        Spi::get_two_with_args::<i64, i64>(sizes, &[table.into()])
            .expect("relation sizes");
    let (heap_pages, toast_pages) =
        (heap_pages.expect("a heap"), toast_pages.expect("TOAST"));
    assert!(
        toast_pages > 10 * heap_pages,
        "premise: the vectors are in TOAST: heap {heap_pages}, \
         TOAST {toast_pages} pages"
    );

    // Deliberately NO `SET enable_seqscan = off`.
    let q = vector_literal(&vectors[7]);
    let explain = |quals: &str| {
        explain_lines(&format_sql(
            r#"
                SELECT id
                FROM %I
                %s
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 10
            "#,
            &[&table, &quals, &q],
        ))
    };
    let plan = explain("");
    let text = plan.join("\n");
    assert!(
        text.contains(&format!("{table}_idx"))
            && !text.contains("Seq Scan"),
        "the planner must pick the lists: {text}"
    );

    Spi::run("SET enable_seqscan = off").expect("index plans only");
    let startup = |quals: &str| index_scan_cost(&explain(quals)).0;
    // Half the rows by the histogram, 0.5 % by the default.
    let (all, half, few) = (
        startup(""),
        startup("WHERE id <= 500"),
        startup("WHERE id % 50 = 0"),
    );
    assert!(
        all < half && half < few,
        "a seqscan that detoasts fewer rows has less unpriced: all \
         {all}, half {half}, few {few}"
    );

    run_fmt(
        r#"
            UPDATE %I
            SET
                embedding = NULL
            WHERE
                id > 100
        "#,
        &[&table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    let nulls = startup("");
    assert!(
        nulls > half,
        "the seqscan detoasts no more vectors than the rescore: \
         {nulls}, with the vectors {all}"
    );
}

/// A seqscan behind a key detoasts every match, unpriced, and so
/// does the index: charged for that alone, and for a pool of 1,000
/// rows where 150 match, it lost to the slower seqscan (#15). Behind
/// a residual qual that leaves few rows to detoast the seqscan
/// still wins. At the `random_page_cost` advised for SSDs; the
/// padding makes the heap one worth not reading.
#[pg_test]
fn am_costestimate_picks_the_index_for_a_key_on_out_of_line_vectors()
{
    install_am_opclasses();
    let table = "am_cost_keyed_toast";
    let index = format!("{table}_idx");
    let (n, dim) = (3_000, 768);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT,
                embedding VECTOR(%L),
                tenant INTEGER,
                pad TEXT
            )
        "#,
        &[&table, &dim],
    );
    let vectors = gaussian_mixture(15, n, dim, 16, SEPARATION_768D);
    insert_in_chunks(
        table,
        "id, embedding, tenant, pad",
        &vectors,
        |i| {
            format_sql(
                ", %L, pg_catalog.repeat('x', 500)",
                &[&(i % 20)],
            )
        },
    );
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant)",
        &[&index, &table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    assert!(!index_meta(&index).is_flat());

    // Deliberately NO `SET enable_seqscan = off`.
    Spi::run("SET random_page_cost = 1.1").expect("set");
    let q = vector_literal(&vectors[7]);
    let plan = |quals: &str| {
        explain_lines(&format_sql(
            r#"
                SELECT id
                FROM %I
                WHERE
                    tenant = 7
                    %s
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 10
            "#,
            &[&table, &quals, &q],
        ))
        .join("\n")
    };
    let keyed = plan("");
    assert!(
        keyed.contains(&index) && keyed.contains("Index Cond"),
        "both detoast the matches: {keyed}"
    );
    // 0.5 % of the matches, by the planner's default.
    let residual = plan("AND id % 50 = 7");
    assert!(
        residual.contains("Seq Scan"),
        "the seqscan detoasts almost nothing: {residual}"
    );

    // A key the planner cannot see, by its own estimate of it.
    Spi::run("SET plan_cache_mode = force_generic_plan")
        .expect("keep the parameter");
    Spi::run("SET enable_seqscan = off").expect("index plans only");
    let startup = |quals: &str| {
        run_fmt(
            "PREPARE am_cost_keyed_q (int4) AS SELECT id FROM %I \
             WHERE tenant = $1 %s ORDER BY embedding <-> \
             %L::vector LIMIT 10",
            &[&table, &quals, &q],
        );
        let lines = explain_lines("EXECUTE am_cost_keyed_q (7)");
        Spi::run("DEALLOCATE am_cost_keyed_q").expect("deallocate");

        index_scan_cost(&lines).0
    };
    let (keyed, residual) = (startup(""), startup("AND id % 50 = 7"));
    assert!(
        keyed < residual / 2.0,
        "the seqscan detoasts all of the pool, or almost none of \
         it: {keyed}, {residual}"
    );
}

/// `(startup, total)` cost of the plan's index scan node
/// (`EXPLAIN`'s `cost=a..b`).
fn index_scan_cost(plan: &[String]) -> (f64, f64) {
    let line = plan
        .iter()
        .find(|line| line.contains("Index Scan using"))
        .unwrap_or_else(|| panic!("no index scan in {plan:?}"));
    let costs = line
        .split("cost=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .expect("a cost= in the plan line");
    let (startup, total) =
        costs.split_once("..").expect("startup..total");

    (
        startup.parse().expect("startup cost"),
        total.parse().expect("total cost"),
    )
}

/// The mode-H price of a pushed key: it rescores the fallback pool
/// (1,000 rows, here the key's 120) and probes the ramped lists, not
/// the index's calibrated pair, and the estimate prices that: the
/// index scan of the keyed query starts later than the unfiltered
/// one's on the same index.
#[pg_test]
fn am_costestimate_prices_a_pushed_key_scan_at_the_pool_and_lists_it_will_use()
 {
    install_am_opclasses();
    let table = "am_cost_pushed";
    let (n, dim, n_tenants) = (6_000, 16, 50);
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
    let vectors = deterministic_clustered_vectors(311, n, dim, 20);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 311)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);

    let meta = index_meta(&format!("{table}_idx"));
    assert!(
        meta.default_pool() < crate::engine::options::FALLBACK_POOL,
        "premise: the calibrated pool ({}) is below the fallback \
         pool a pushed key keeps",
        meta.default_pool()
    );

    Spi::run("SET enable_seqscan = OFF").expect("index plans only");
    Spi::run("SET cubelet.mode_l_threshold = 0.01")
        .expect("the 2 % key runs in mode H");
    let q = vector_literal(&vectors[7]);
    let plain = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 10
        "#,
        &[&table, &q],
    ));
    let keyed = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            WHERE
                tenant = 7
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 10
        "#,
        &[&table, &q],
    ));
    assert!(
        keyed.join("\n").contains("Index Cond"),
        "the key must be pushed into the index scan: {keyed:?}"
    );
    // Only the startup compares: the total also carries the
    // planner's heap charge, which now scales with the
    // key's estimated selectivity (2 % here) and so can fall
    // below the unfiltered scan's.
    let ((plain_startup, _), (keyed_startup, _)) =
        (index_scan_cost(&plain), index_scan_cost(&keyed));
    assert!(
        keyed_startup > plain_startup,
        "a pushed key scans its own pool over more lists: keyed \
         {keyed_startup}, unfiltered {plain_startup}"
    );
}

/// The planner prices the batch the scan runs under no session
/// override (`scan::plan::batch`), and keeps that price under a
/// `SET` the scan follows.
#[pg_test]
fn am_costestimate_prices_the_batch_an_unset_session_scans() {
    use crate::engine::{
        cache::Ranking,
        scan::plan::{Batch, For, batch},
    };

    install_am_opclasses();
    let table = "am_cost_batch";
    let (n, dim) = (3_000, 8);
    run_fmt(
        "CREATE TABLE %I (id BIGINT PRIMARY KEY, embedding \
         VECTOR(%L))",
        &[&table, &dim],
    );
    let vectors = deterministic_clustered_vectors(57, n, dim, 10);
    bulk_insert_vectors(table, &vectors);
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 57)",
        &[&format!("{table}_idx"), &table],
    );
    let meta = index_meta(&format!("{table}_idx"));
    assert!(!meta.is_flat(), "premise: a clustered index");
    let scan = For::Scan {
        n_lists: meta.n_lists as usize,
        iterative: false,
    };

    for filtered in [false, true] {
        let planned = batch(&meta, filtered, For::Planner);
        assert_eq!(batch(&meta, filtered, scan), planned);

        Spi::run("SET cubelet.rescore_multiplier = 7")
            .expect("a session pool");
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("a session probe count");
        let session = Batch {
            pool: 7 * crate::engine::options::ASSUMED_TOP_K,
            nprobe: meta.n_lists as usize,
            ranking: if filtered {
                Ranking::Every
            } else {
                Ranking::ByGroups
            },
        };
        assert_ne!(planned, session, "premise: the SET moves it");
        assert_eq!(batch(&meta, filtered, scan), session);
        assert_eq!(batch(&meta, filtered, For::Planner), planned);
        Spi::run("RESET cubelet.rescore_multiplier").expect("reset");
        Spi::run("RESET cubelet.scan_fraction").expect("reset");
    }

    // And through `amcostestimate`: the `SET`s move no price.
    run_fmt("ANALYZE %I", &[&table]);
    Spi::run("SET enable_seqscan = OFF").expect("index plans only");
    let q = vector_literal(&vectors[5]);
    let priced = || {
        index_scan_cost(&explain_lines(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 10
            "#,
            &[&table, &q],
        )))
    };
    let unset = priced();
    Spi::run("SET cubelet.rescore_multiplier = 7")
        .expect("a session pool");
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("a session probe count");
    assert_eq!(priced(), unset, "a SET sweep moved the plan's cost");
}

/// A key the planner cannot see (a generic plan's `Param`) is priced
/// in the mode `cubelet.force_scan_mode` runs it in: mode L rescores
/// every row it might match, above mode H's pool; unforced, as mode
/// H.
#[pg_test]
fn am_costestimate_prices_an_unseen_key_in_the_forced_mode() {
    install_am_opclasses();
    let table = "am_cost_forced";
    let (n, dim) = (4_000, 8);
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
    let vectors = deterministic_clustered_vectors(61, n, dim, 10);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 20).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 61)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    Spi::run("SET enable_seqscan = OFF").expect("index plans only");
    Spi::run("SET plan_cache_mode = force_generic_plan")
        .expect("keep the parameter");
    let q = vector_literal(&vectors[3]);
    // Prepared after each `SET`: a cached plan is not replanned.
    let startup = |mode: &str| {
        run_fmt("SET cubelet.force_scan_mode = %L", &[&mode]);
        run_fmt(
            "PREPARE am_cost_forced_q (int8) AS SELECT id FROM %I \
             WHERE tenant = $1 ORDER BY embedding <-> %L::vector \
             LIMIT 10",
            &[&table, &q],
        );
        let lines = explain_lines("EXECUTE am_cost_forced_q (1)");
        Spi::run("DEALLOCATE am_cost_forced_q").expect("deallocate");
        assert!(
            lines.join("\n").contains("Index Cond"),
            "the key is pushed: {lines:?}"
        );

        index_scan_cost(&lines).0
    };
    let (mode_l, mode_h) = (startup("l"), startup("h"));
    assert!(
        mode_l > mode_h,
        "a forced mode-L scan of an unseen key rescores every row: \
         L {mode_l}, H {mode_h}"
    );
    assert_eq!(
        startup("auto"),
        mode_h,
        "unforced, an unseen key matches every row: mode H"
    );
}

/// A constant key is priced by the mode its sketch estimate
/// routes it to: a mode-L key matching 2.5 % of the rows
/// rescores all of them and loses to the sequential scan, a
/// common key (mode H) keeps the index, and a generic plan's
/// `Param`, which the planner cannot see, keeps the key-blind
/// price and the index.
#[pg_test]
fn am_costestimate_prices_a_constant_key_by_its_selectivity() {
    install_am_opclasses();
    let table = "am_cost_selectivity";
    let (n, dim) = (100_000, 16);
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
    let vectors = deterministic_clustered_vectors(57, n, dim, 40);
    // Tenant 0: 50 %, tenant 1: 2.5 %, the rest over 400 tenants.
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        match i % 1000 {
            0..500 => Some("0".to_string()),
            500..525 => Some("1".to_string()),
            _ => Some((2 + i % 400).to_string()),
        }
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 1000, \
         rescore_multiplier = 2, seed = 57)",
        &[&format!("{table}_idx"), &table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("2.5 % routes to mode L");

    let q = vector_literal(&vectors[7]);
    let plan = |tenant: &str| {
        explain_lines(&format_sql(
            r#"
                SELECT id
                FROM %I
                WHERE
                    tenant = %L
                ORDER BY embedding <-> %L::VECTOR
                LIMIT 10
            "#,
            &[&table, &tenant, &q],
        ))
        .join("\n")
    };
    let index = format!("{table}_idx");
    let common = plan("0");
    assert!(
        common.contains(&index),
        "a common key keeps the index: {common}"
    );
    let many = plan("1");
    assert!(
        many.contains("Seq Scan") && !many.contains(&index),
        "a mode-L key of 2,500 rows rescores them all: the seqscan \
         is cheaper: {many}"
    );

    Spi::run("SET plan_cache_mode = force_generic_plan")
        .expect("keep the parameter");
    run_fmt(
        "PREPARE am_cost_selectivity_q (int8) AS SELECT id FROM %I \
         WHERE tenant = $1 ORDER BY embedding <-> %L::vector LIMIT \
         10",
        &[&table, &q],
    );
    let generic =
        explain_lines("EXECUTE am_cost_selectivity_q (1)").join("\n");
    assert!(
        generic.contains(&index),
        "a Param key keeps the key-blind price: {generic}"
    );
    Spi::run("DEALLOCATE am_cost_selectivity_q").expect("deallocate");
}

/// The scan takes one distance, but Postgres offers the index every
/// `ORDER BY` distance on its column: a path with two is disabled,
/// so the query sorts instead of failing.
#[pg_test]
fn am_costestimate_leaves_two_distances_to_a_sort() {
    let table = "am_cost_two_distances";
    let index = format!("{table}_idx");
    am_format_native(table, false);
    // So the index path would win, were it not disabled.
    Spi::run("SET enable_seqscan = off").expect("set");

    let one = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> '[1,2,3,4]'
            LIMIT 5
        "#,
        &[&table],
    ))
    .join("\n");
    assert!(one.contains(&index), "one distance: {one}");

    let two = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY
                embedding <-> '[1,2,3,4]',
                embedding <-> '[4,3,2,1]'
            LIMIT 5
        "#,
        &[&table],
    );
    let plan = explain_lines(&two).join("\n");
    assert!(!plan.contains(&index), "two distances: {plan}");

    // `+ 0` matches no operator class.
    let sorted = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY
                (embedding <-> '[1,2,3,4]') + 0,
                (embedding <-> '[4,3,2,1]') + 0
            LIMIT 5
        "#,
        &[&table],
    );
    let ids = rq_ids(&two);
    assert_eq!(ids.len(), 5);
    assert_eq!(ids, rq_ids(&sorted));
}

/// A scan of lists ends at `cubelet.max_scan_tuples` rows, so a
/// query that reads every row gets a sort, and every row, at default
/// planner settings, under a `LIMIT` too if something above the scan
/// reads all of it first. What stops early keeps the index: a
/// `LIMIT`, also a parameter's or the outer query's, and a cursor.
/// `enable_seqscan = off` still asks for the index.
#[pg_test]
fn am_costestimate_leaves_a_query_without_a_limit_to_a_sort() {
    install_am_opclasses();
    let table = "am_cost_no_limit";
    let index = format!("{table}_idx");
    let (n, dim) = (1_000, 768);
    run_fmt(
        "CREATE TABLE %I (id BIGINT, embedding VECTOR(%L))",
        &[&table, &dim],
    );
    let vectors = gaussian_mixture(78, n, dim, 16, SEPARATION_768D);
    insert_in_chunks(table, "id, embedding", &vectors, |_| {
        String::new()
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&index, &table],
    );
    run_fmt("ANALYZE %I", &[&table]);
    Spi::run("SET cubelet.max_scan_tuples = 100").expect("the cap");
    let q = vector_literal(&vectors[7]);
    let sorted = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> %L::VECTOR
        "#,
        &[&table, &q],
    );
    let ranked = format_sql(
        r#"
            SELECT RANK() OVER (ORDER BY embedding <-> %L::VECTOR)
            FROM %I
        "#,
        &[&q, &table],
    );
    let rows = |query: &str| {
        Spi::get_one::<i64>(&format_sql(
            "SELECT COUNT(*) FROM (%s OFFSET 0) AS q",
            &[&query],
        ))
        .expect("count")
        .expect("a count")
    };
    let uses_index = |statement: &str| {
        explain_lines(statement).join("\n").contains(&index)
    };

    // Read to its end under a LIMIT too: what sorts, aggregates or
    // looks ahead above the scan, and a hashed `IN`.
    let distance = format_sql("embedding <-> %L::VECTOR", &[&q]);
    for query in [
        format_sql(
            "SELECT id, RANK() OVER (ORDER BY %s) FROM %I ORDER BY \
             id LIMIT 1000",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT UNNEST(ids) FROM (SELECT ARRAY_AGG(id ORDER BY \
             %s) AS ids FROM %I LIMIT 1) AS a",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT GENERATE_SERIES(1, n) FROM (SELECT COUNT(*) \
             OVER () AS n FROM %I ORDER BY %s LIMIT 1) AS a",
            &[&table, &distance],
        ),
        format_sql(
            "SELECT DISTINCT id, RANK() OVER (ORDER BY %s) FROM %I \
             LIMIT 1000",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT id, RANK() OVER (ORDER BY %s) AS r FROM %I ORDER \
             BY r DESC LIMIT 1000",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT id FROM %I WHERE id IN (%s)",
            &[&table, &sorted],
        ),
        format_sql(
            "(%s) UNION (SELECT 1) ORDER BY id LIMIT 1000",
            &[&sorted],
        ),
        sorted.clone(),
        ranked.clone(),
    ] {
        assert!(!uses_index(&query), "{query}");
        assert_eq!(rows(&query), n as i64, "{query}");
    }
    run_sql("SET plan_cache_mode = force_generic_plan");
    run_fmt("PREPARE no_limit(BIGINT) AS %s LIMIT $1", &[&sorted]);
    for statement in [
        format_sql("%s LIMIT 10", &[&sorted]),
        format_sql("SELECT * FROM (%s) AS q LIMIT 10", &[&sorted]),
        format_sql("SELECT * FROM (%s) AS q LIMIT 10", &[&ranked]),
        // Hybrid search ranks its nearest rows by one of these.
        format_sql(
            "SELECT id, ROW_NUMBER() OVER (ORDER BY %s) AS r FROM \
             %I ORDER BY r LIMIT 10",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT * FROM (SELECT id, ROW_NUMBER() OVER (ORDER BY \
             %s) AS r FROM %I) AS q WHERE r <= 10",
            &[&distance, &table],
        ),
        format_sql(
            "SELECT id, ROW_NUMBER() OVER () FROM %I ORDER BY %s \
             LIMIT 10",
            &[&table, &distance],
        ),
        format_sql(
            "SELECT id, RANK() OVER (ORDER BY %s) FROM %I ORDER BY \
             %s LIMIT 10",
            &[&distance, &table, &distance],
        ),
        format_sql(
            "SELECT id FROM %I ORDER BY %s, id LIMIT 10",
            &[&table, &distance],
        ),
        format_sql("DECLARE c CURSOR FOR %s", &[&sorted]),
        "EXECUTE no_limit(10)".to_string(),
    ] {
        assert!(uses_index(&statement), "{statement}");
    }
    run_sql("SET enable_seqscan = off");
    assert!(uses_index(&sorted), "asked for");
    assert!(rows(&sorted) < n as i64, "premise: the scan is capped");
}

/// A mode L scan returns every match, so a query without a `LIMIT`
/// is priced as ever, above mode H's.
#[pg_test]
fn am_costestimate_prices_mode_l_without_a_limit() {
    install_am_opclasses();
    let table = "am_cost_all_l";
    let vectors = deterministic_clustered_vectors(61, 2_000, 8, 10);
    run_fmt(
        "CREATE TABLE %I (id BIGINT, embedding VECTOR(8), tenant \
         BIGINT)",
        &[&table],
    );
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 20).to_string())
    });
    run_fmt(
        "CREATE INDEX ON %I USING cubelet (embedding vector_l2_ops, \
         tenant) WITH (small_n_threshold = 100)",
        &[&table],
    );
    run_sql("SET enable_seqscan = off");
    let total = |mode: &str| {
        run_fmt("SET cubelet.force_scan_mode = %L", &[&mode]);
        let plan = explain_lines(&format_sql(
            "SELECT id FROM %I WHERE tenant = 1 ORDER BY embedding \
             <-> %L::VECTOR",
            &[&table, &vector_literal(&vectors[3])],
        ));

        index_scan_cost(&plan).1
    };

    assert!(total("l") < 1e6, "every match");
    assert!(total("h") > 1e9, "premise: a pool of them");
}

/// So does a flat index return every row.
#[pg_test]
fn am_costestimate_prices_a_flat_index_without_a_limit() {
    install_am_opclasses();
    unit_table("am_cost_flat_all", 16, 200);
    run_sql(
        r#"
            CREATE INDEX am_cost_flat_all_idx ON am_cost_flat_all
                USING cubelet (embedding vector_l2_ops);

            SET enable_seqscan = off
        "#,
    );
    let q = vec!["0.5"; 16].join(",");
    let plan = explain_lines(&format_sql(
        "SELECT id FROM am_cost_flat_all ORDER BY embedding <-> \
         %L::VECTOR",
        &[&format!("[{q}]")],
    ));
    let (_, total) = index_scan_cost(&plan);

    assert!(total < 1e6, "{plan:?}");
}
