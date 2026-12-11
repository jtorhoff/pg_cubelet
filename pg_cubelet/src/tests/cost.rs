// =========================================================================
// Mode-aware amcostestimate (`engine/cost.rs`) — the crutch
// removal. These are the two planner-behavior assertions:
// a realistic clustered local index wins at enable_seqscan = ON
// (no crutch), and a tiny (flat) table still seqscans — correct
// behavior.
// =========================================================================

/// The costing headline: on a realistic clustered table, the
/// planner picks the local pg_cubelet index at `enable_seqscan =
/// on` — the `enable_seqscan = off` crutch every earlier local
/// test needed is gone for this plan shape. 50k x 16d with a
/// modest rescore pool (rescore_multiplier = 2 -> pool 200): the
/// index's dominant cost term (Mackert-Lohman-priced random
/// fetches for the pool) sits well under the 50k-row seqscan +
/// top-N sort estimate.
#[pg_test]
fn am_costestimate_planner_picks_clustered_local_index_at_enable_seqscan_on()
 {
    install_am_opclasses();
    let table = "am_cost_realistic";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#
    ))
    .expect("create table");
    insert_random_vectors(table, 50_000, 16);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 1000, rescore_multiplier = 2)"
    ))
    .expect("create clustered local index");
    Spi::run(&format!("ANALYZE {table}")).expect("analyze");

    // Deliberately NO `SET enable_seqscan = off` anywhere in this
    // test.
    let explain = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '[{}]'::VECTOR
            LIMIT 10
        "#,
        vec!["0.5"; 16].join(",")
    );
    let plan = explain_lines(&explain).join("\n");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "the planner must pick the clustered local index without \
         the enable_seqscan crutch: {plan}"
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

/// The other half of the same contract: a tiny (flat/small-N
/// bootstrap) table keeps seqscanning at `enable_seqscan = on` —
/// the flat scan duplicates the seqscan's own work with no
/// early-exit advantage, so the correct plan is the seqscan, and
/// `engine::cost` prices the flat path above it by construction.
#[pg_test]
fn am_costestimate_seqscan_still_wins_on_a_tiny_flat_table() {
    install_am_opclasses();
    let table = "am_cost_tiny";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#
    ))
    .expect("create table");
    insert_random_vectors(table, 500, 16);
    // Default small_n_threshold (10_000) -> 500 rows build FLAT.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create flat local index");
    Spi::run(&format!("ANALYZE {table}")).expect("analyze");

    let plan = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '[{}]'::VECTOR
            LIMIT 10
        "#,
        vec!["0.5"; 16].join(",")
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

/// The mode-H price of a pushed key: it rescores the 0.9.0 pool
/// (1,000 rows) and probes the ramped lists, not the index's
/// calibrated pair, and the estimate prices that: the index scan
/// of the keyed query starts later than the unfiltered one's on
/// the same index.
#[pg_test]
fn am_costestimate_prices_a_pushed_key_scan_at_the_pool_and_lists_it_will_use()
 {
    install_am_opclasses();
    let table = "am_cost_pushed";
    let (n, dim, n_tenants) = (6_000, 16, 50);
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
    let vectors = deterministic_clustered_vectors(311, n, dim, 20);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 311)"
    ))
    .expect("create filtered native index");
    Spi::run(&format!("ANALYZE {table}")).expect("analyze");

    let meta = index_meta(&format!("{table}_idx"));
    assert!(
        meta.default_pool() < crate::engine::options::FALLBACK_POOL,
        "premise: the calibrated pool ({}) is below the 0.9.0 pool \
         a pushed key keeps",
        meta.default_pool()
    );

    Spi::run("SET enable_seqscan = OFF").expect("index plans only");
    Spi::run("SET cubelet.mode_l_threshold = 0.01")
        .expect("the 2 % key runs in mode H");
    let q = vector_literal(&vectors[7]);
    let plain = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{q}'::VECTOR
            LIMIT 10
        "#
    ));
    let keyed = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            WHERE
                tenant = 7
            ORDER BY embedding <-> '{q}'::VECTOR
            LIMIT 10
        "#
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
        "a pushed key scans a larger pool over more lists: keyed \
         {keyed_startup}, unfiltered {plain_startup}"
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
    let vectors = deterministic_clustered_vectors(57, n, dim, 40);
    // Tenant 0: 50 %, tenant 1: 2.5 %, the rest over 400 tenants.
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        match i % 1000 {
            0..500 => "0".to_string(),
            500..525 => "1".to_string(),
            _ => (2 + i % 400).to_string(),
        }
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 1000, rescore_multiplier = 2, seed = \
         57)"
    ))
    .expect("create filtered native index");
    Spi::run(&format!("ANALYZE {table}")).expect("analyze");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("2.5 % routes to mode L");

    let q = vector_literal(&vectors[7]);
    let plan = |tenant: &str| {
        explain_lines(&format!(
            r#"
                SELECT id
                FROM {table}
                WHERE
                    tenant = {tenant}
                ORDER BY embedding <-> '{q}'::VECTOR
                LIMIT 10
            "#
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
    Spi::run(&format!(
        "PREPARE am_cost_selectivity_q (int8) AS SELECT id FROM \
         {table} WHERE tenant = $1 ORDER BY embedding <-> \
         '{q}'::vector LIMIT 10"
    ))
    .expect("prepare");
    let generic =
        explain_lines("EXECUTE am_cost_selectivity_q (1)").join("\n");
    assert!(
        generic.contains(&index),
        "a Param key keeps the key-blind price: {generic}"
    );
    Spi::run("DEALLOCATE am_cost_selectivity_q").expect("deallocate");
}
