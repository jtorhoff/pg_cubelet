// =========================================================================
// Native engine quick wins: probe and pool defaults, and the
// STORAGE PLAIN notice.
// =========================================================================

type NoticeReport = LogReport;

/// `ORDER BY embedding <op> q LIMIT k` ids, from the pg_cubelet
/// index (`exact = false`) or the pgvector sequential scan
/// that is the ground truth (`exact = true`).
fn nearest_ids_by(
    table: &str,
    op: &str,
    query: &[f32],
    k: usize,
    exact: bool,
) -> Vec<i64> {
    Spi::run(if exact {
        "SET enable_seqscan = on"
    } else {
        "SET enable_seqscan = OFF"
    })
    .expect("set enable_seqscan");
    Spi::run(if exact {
        "SET cubelet.am_enabled = OFF"
    } else {
        "SET cubelet.am_enabled = on"
    })
    .expect("set cubelet.am_enabled");
    let ids = Spi::connect(|client| {
        client
            .select(
                &format!(
                    "SELECT id FROM {table} ORDER BY embedding {op} \
                     '{}'::vector LIMIT {k}",
                    vector_literal(query)
                ),
                None,
                &[],
            )
            .expect("nearest_ids_by query")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("restore cubelet.am_enabled");
    ids
}

struct ProbeRun {
    recall: f64,
    lists_probed: i32,
    rescored: i64,
}

fn probe_run(
    table: &str,
    op: &str,
    queries: &[Vec<f32>],
    truth: &[Vec<i64>],
) -> ProbeRun {
    let mut recall = 0.0;
    let mut last = (0, 0);
    for (query, exact) in queries.iter().zip(truth) {
        recall += recall_of(
            exact,
            &nearest_ids_by(table, op, query, 10, false),
        );
        let stats = scan_stats();
        last = (stats.lists_probed, stats.rescored);
    }
    ProbeRun {
        recall: recall / queries.len() as f64,
        lists_probed: last.0,
        rescored: last.1,
    }
}

/// Builds `table` (a Gaussian mixture of `n` rows) with a
/// default-options pg_cubelet index, then compares the
/// calibrated defaults with the 0.9.0 ones, which the GUCs
/// reproduce exactly: `scan_fraction = 4 / sqrt(n_lists)`,
/// `rescore_multiplier = 10` and `scan_prune = off`.
fn defaults_against_the_090_defaults(
    table: &str,
    dim: usize,
    opclass: &str,
    op: &str,
    separation: f32,
) -> (ProbeRun, ProbeRun) {
    install_am_opclasses();
    let (n, n_queries, components) = (20_000, 40, 64);
    let all = gaussian_mixture(
        7,
        n + n_queries,
        dim,
        components,
        separation,
    );
    let (rows, queries) = all.split_at(n);
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    insert_in_chunks(table, "id, embedding", rows, |_| String::new());
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding {opclass}) WITH (mode = 'local', seed = 42)"
    ))
    .expect("create local index");

    let meta = index_meta(&format!("{table}_idx"));
    assert!(meta.calibrated(), "20,000 rows are calibrated");
    assert_eq!(
        meta.rescore_multiplier, 0,
        "the pool is calibrated, not pinned"
    );
    let truth: Vec<Vec<i64>> = queries
        .iter()
        .map(|q| nearest_ids_by(table, op, q, 10, true))
        .collect();

    let new = probe_run(table, op, queries, &truth);
    Spi::run(&format!(
        "SET cubelet.scan_fraction = {}",
        4.0 / (meta.n_lists as f64).sqrt()
    ))
    .expect("0.9.0 scan_fraction");
    Spi::run("SET cubelet.rescore_multiplier = 10")
        .expect("0.9.0 rescore_multiplier");
    // 0.9.0 rescored the whole pool: the early stop is off for
    // the reproduction.
    Spi::run("SET cubelet.scan_prune = OFF")
        .expect("0.9.0 rescored the whole pool");
    let old = probe_run(table, op, queries, &truth);
    Spi::run("RESET cubelet.scan_fraction")
        .expect("reset scan_fraction");
    Spi::run("RESET cubelet.rescore_multiplier")
        .expect("reset rescore_multiplier");
    Spi::run("RESET cubelet.scan_prune").expect("reset scan_prune");

    eprintln!(
        "pg_cubelet: {dim}-d {op}: new defaults recall@10 {:.4} ({} \
         lists, {} rescored), 0.9.0 defaults {:.4} ({} lists, {} \
         rescored)",
        new.recall,
        new.lists_probed,
        new.rescored,
        old.recall,
        old.lists_probed,
        old.rescored
    );
    assert_eq!(new.lists_probed as u32, meta.calib_nprobe);
    assert_eq!(
        old.lists_probed as u32,
        crate::engine::options::legacy_nprobe(meta.n_lists)
    );
    assert!(
        new.rescored <= i64::from(meta.calib_pool),
        "{} rows",
        new.rescored
    );
    assert_eq!(old.rescored, 1000);
    let per_list = 20_000.0 / f64::from(meta.n_lists);
    assert!(
        crate::engine::calibrate::pair_cost(
            meta.calib_nprobe,
            meta.calib_pool,
            per_list
        ) < crate::engine::calibrate::pair_cost(
            old.lists_probed as u32,
            1000,
            per_list
        ),
        "the calibrated pair must cost less than the 0.9.0 constants"
    );
    (new, old)
}

#[pg_test]
fn am_local_calibrated_defaults_hold_recall_95_for_less_than_the_090_defaults_at_768d_cosine()
 {
    let (new, _old) = defaults_against_the_090_defaults(
        "am_defaults_768",
        768,
        "vector_cosine_ops",
        "<=>",
        SEPARATION_768D,
    );
    assert!(
        new.recall >= 0.95,
        "recall@10 at the new defaults = {}",
        new.recall
    );
}

#[pg_test]
fn am_local_calibrated_defaults_hold_recall_95_for_less_than_the_090_defaults_at_128d_l2()
 {
    let (new, _old) = defaults_against_the_090_defaults(
        "am_defaults_128",
        128,
        "vector_l2_ops",
        "<->",
        SEPARATION_128D,
    );
    assert!(
        new.recall >= 0.95,
        "recall@10 at the new defaults = {}",
        new.recall
    );
}

fn recall_over(
    table: &str,
    wheres: &[String],
    queries: &[Vec<f32>],
    truth: &[Vec<i64>],
    k: usize,
) -> f64 {
    let mut recall = 0.0;
    for ((where_sql, query), exact) in
        wheres.iter().zip(queries).zip(truth)
    {
        recall += recall_of(
            exact,
            &filtered_nearest_ids(table, where_sql, query, k, false),
        );
    }
    recall / queries.len() as f64
}

/// Mode H on a pushed, vector-correlated key (each tenant is
/// whole blobs), at 1 % and 10 % selectivity, half the
/// queries from inside their tenant's region and half from
/// outside it. The calibrated defaults do not reach a scan
/// with a pushed key: it keeps the 0.9.0 pool, so its answers
/// are exactly the ones `rescore_multiplier = 10` gives.
#[pg_test]
fn am_local_filtered_mode_h_keeps_the_090_pool_and_its_recall() {
    install_am_opclasses();
    let (n, n_queries, components, dim) = (20_000, 40, 100, 128);
    let all = gaussian_mixture(
        11,
        n + n_queries,
        dim,
        components,
        SEPARATION_128D,
    );
    let (rows, queries) = all.split_at(n);
    for (table, tenants) in
        [("am_filtered_1pct", 100usize), ("am_filtered_10pct", 10)]
    {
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
        insert_in_chunks(
            table,
            "id, embedding, tenant",
            rows,
            |row| format!(", {}", (row % components) % tenants),
        );
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant) WITH (mode = \
             'local', seed = 11)"
        ))
        .expect("create filtered local index");
        let meta = index_meta(&format!("{table}_idx"));
        assert_eq!(meta.rescore_multiplier, 0);
        assert!(meta.calibrated());

        let wheres: Vec<String> = (0..n_queries)
            .map(|qi| {
                let own = (n + qi) % components % tenants;
                let tenant = if qi % 2 == 0 {
                    own
                } else {
                    (own + 1 + qi % (tenants - 1)) % tenants
                };
                format!("tenant = {tenant}")
            })
            .collect();
        let truth: Vec<Vec<i64>> = wheres
            .iter()
            .zip(queries)
            .map(|(w, q)| filtered_nearest_ids(table, w, q, 10, true))
            .collect();

        assert_filtered_plan_uses_index(
            table,
            &wheres[0],
            &queries[0],
            10,
        );
        Spi::run("SET cubelet.force_scan_mode = 'h'")
            .expect("1% is mode L by default");
        let new = recall_over(table, &wheres, queries, &truth, 10);
        assert_eq!(last_scan_mode(), "h");
        Spi::run("SET cubelet.rescore_multiplier = 10")
            .expect("0.9.0 pool");
        let old = recall_over(table, &wheres, queries, &truth, 10);
        Spi::run("RESET cubelet.rescore_multiplier")
            .expect("reset pool");
        Spi::run("SET cubelet.force_scan_mode = 'auto'")
            .expect("reset mode");

        eprintln!(
            "pg_cubelet: mode H at {}% ({table}): recall@10 \
             {new:.4} at the default pool, {old:.4} at the 0.9.0 \
             pool",
            100 / tenants
        );
        assert_eq!(
            new, old,
            "{table}: a scan with a pushed key must rescore the \
             0.9.0 pool"
        );
    }
}

/// `LIMIT 100` behind a residual `WHERE` that passes 10 % of the
/// rows whichever blob they sit in, filled by
/// `relaxed_order`: the candidates of the first lists decide
/// which rows come back, so the iterative path keeps the
/// 0.9.0 probe count. The pool needs no such care, because the
/// scan deepens until the executor is satisfied.
#[pg_test]
fn am_local_iterative_scan_keeps_the_090_probe_count_when_filling_limit_100()
 {
    install_am_opclasses();
    let (n, n_queries, components, dim) = (20_000, 30, 100, 128);
    let all = gaussian_mixture(
        13,
        n + n_queries,
        dim,
        components,
        SEPARATION_128D,
    );
    let (rows, queries) = all.split_at(n);
    let table = "am_iterative_limit_100";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                grp BIGINT
            )
        "#
    ))
    .expect("create table");
    insert_in_chunks(table, "id, embedding, grp", rows, |row| {
        format!(", {}", (row / components) % 10)
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', seed = 13)"
    ))
    .expect("create local index");
    let meta = index_meta(&format!("{table}_idx"));
    let wheres: Vec<String> = (0..n_queries)
        .map(|qi| format!("grp = {}", qi % 10))
        .collect();
    let truth: Vec<Vec<i64>> = wheres
        .iter()
        .zip(queries)
        .map(|(w, q)| filtered_nearest_ids(table, w, q, 100, true))
        .collect();

    set_iterative_scan("relaxed_order");
    let new = recall_over(table, &wheres, queries, &truth, 100);
    let first_batch_lists = scan_stats().lists_probed as u32;
    assert_eq!(
        first_batch_lists,
        crate::engine::options::legacy_nprobe(meta.n_lists),
        "the first batch probes the 0.9.0 count of lists"
    );

    Spi::run(&format!(
        "SET cubelet.scan_fraction = {}",
        4.0 / (meta.n_lists as f64).sqrt()
    ))
    .expect("0.9.0 scan_fraction");
    Spi::run("SET cubelet.rescore_multiplier = 10")
        .expect("0.9.0 pool");
    let old = recall_over(table, &wheres, queries, &truth, 100);

    Spi::run(&format!(
        "SET cubelet.scan_fraction = {}",
        (f64::from(meta.default_nprobe()) - 0.5)
            / f64::from(meta.n_lists)
    ))
    .expect("calibrated scan_fraction");
    Spi::run("RESET cubelet.rescore_multiplier").expect("reset pool");
    let forced = recall_over(table, &wheres, queries, &truth, 100);
    Spi::run("RESET cubelet.scan_fraction").expect("reset");

    eprintln!(
        "pg_cubelet: iterative LIMIT 100 behind a 10% residual: \
         recall@100 {new:.4} at the shipped defaults, {old:.4} at \
         the 0.9.0 ones, {forced:.4} with the calibrated probe \
         count forced"
    );
    assert!(
        new + 0.02 >= old,
        "iterative scans lost recall: {new} against {old}"
    );
    assert!(
        forced + 0.05 < new,
        "the new probe count must cost this cell recall, or the \
         0.9.0 count is not needed: {forced} against {new}"
    );
}

fn capture_notice_reports<T>(
    f: impl FnOnce() -> T
) -> (T, Vec<NoticeReport>) {
    let (result, reports) = capture_reports(f);
    let notices = reports
        .into_iter()
        .filter(|r| r.elevel == pg_sys::NOTICE as i32)
        .collect();
    (result, notices)
}

fn plain_storage_notices(
    reports: &[NoticeReport]
) -> Vec<&NoticeReport> {
    reports
        .iter()
        .filter(|r| r.message.contains("SET STORAGE PLAIN"))
        .collect()
}

fn create_local_index_notices(
    table: &str,
    dim: usize,
    storage: Option<&str>,
) -> Vec<NoticeReport> {
    install_am_opclasses();
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    if let Some(storage) = storage {
        Spi::run(&format!(
            "ALTER TABLE {table} ALTER COLUMN embedding SET STORAGE \
             {storage}"
        ))
        .expect("set storage");
    }
    let (_, reports) = capture_notice_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_cosine_ops) WITH (mode = 'local')"
        ))
        .expect("create local index");
    });
    reports
}

#[pg_test]
fn am_local_build_notices_that_plain_storage_would_keep_the_vector_inline()
 {
    let table = "am_plain_notice";
    let reports = create_local_index_notices(table, 768, None);
    let notices = plain_storage_notices(&reports);
    assert_eq!(notices.len(), 1, "one notice, once per build");
    let notice = notices[0];
    assert!(
        notice.message.contains(&format!(
            "ALTER TABLE public.{table} ALTER COLUMN embedding SET \
             STORAGE PLAIN"
        )),
        "{}",
        notice.message
    );
    assert!(
        notice.message.contains("EXTERNAL"),
        "{}",
        notice.message
    );
    assert!(
        notice.detail.contains("0.65 ms")
            && notice.detail.contains("r6id.4xlarge"),
        "the measured effect, labelled as measured on the box: {}",
        notice.detail
    );
    assert!(
        notice.hint.contains(&format!("VACUUM FULL public.{table}")),
        "{}",
        notice.hint
    );
}

#[pg_test]
fn am_local_build_notice_names_extended_storage_too() {
    let reports = create_local_index_notices(
        "am_plain_notice_x",
        1536,
        Some("EXTENDED"),
    );
    let notices = plain_storage_notices(&reports);
    assert_eq!(notices.len(), 1);
    assert!(
        notices[0].message.contains("EXTENDED"),
        "{}",
        notices[0].message
    );
}

#[pg_test]
fn am_local_build_notice_is_silent_when_the_column_is_already_plain_or_main()
 {
    for (table, storage) in
        [("am_plain_quiet_p", "PLAIN"), ("am_plain_quiet_m", "MAIN")]
    {
        let reports =
            create_local_index_notices(table, 768, Some(storage));
        assert!(
            plain_storage_notices(&reports).is_empty(),
            "{storage}: {reports:?}",
            reports = reports
                .iter()
                .map(|r| &r.message)
                .collect::<Vec<_>>()
        );
    }
}

#[pg_test]
fn am_local_build_notice_is_silent_when_the_row_is_inline_anyway_or_cannot_be()
 {
    for (table, dim) in [
        ("am_plain_quiet_128", 128),
        ("am_plain_quiet_500", 500),
        ("am_plain_quiet_2000", 2000),
    ] {
        let reports = create_local_index_notices(table, dim, None);
        assert!(
            plain_storage_notices(&reports).is_empty(),
            "dim {dim}: {:?}",
            reports.iter().map(|r| &r.message).collect::<Vec<_>>()
        );
    }
}

#[pg_test]
fn create_index_native_emits_the_plain_storage_notice_once() {
    install_am_opclasses();
    let table = "am_plain_notice_ci";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(1024)
            )
        "#
    ))
    .expect("create table");
    let (_, reports) = capture_notice_reports(|| {
        Spi::run(&format!(
            "SELECT cubelet.create_index('{table}', 'embedding')"
        ))
        .expect("create_index");
    });
    assert_eq!(plain_storage_notices(&reports).len(), 1);
}

/// The opclass of `index`'s first column, and the definition of
/// its second (NULL without one).
fn create_index_shape(index: &str) -> (String, Option<String>) {
    let (opclass, filter) = Spi::get_two::<String, String>(&format!(
        r#"
                SELECT
                    o.opcname::TEXT,
                    pg_catalog.pg_get_indexdef(i.indexrelid, 2,
                        TRUE)
                FROM
                    pg_catalog.pg_index AS i
                JOIN
                    pg_catalog.pg_opclass AS o
                    ON o.oid = i.indclass[0]
                WHERE
                    i.indexrelid = '{index}'::REGCLASS
            "#
    ))
    .expect("index shape query");
    (
        opclass.expect("opclass is not NULL"),
        filter.filter(|f| !f.is_empty()),
    )
}

/// `cubelet.create_index(tbl, col)` builds a native cosine index
/// named `<table>_<col>_cubelet_idx`; `metric` picks the opclass,
/// `index_name` the name and `filter_column` the second key.
#[pg_test]
fn create_index_builds_a_native_index_with_the_metric_opclass_and_filter_key()
 {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE ci_t (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4),
                tenant INTEGER
            )
        "#,
    )
    .expect("create table");
    bulk_insert_vectors(
        "ci_t",
        &deterministic_clustered_vectors(5, 50, 4, 2),
    );

    Spi::run("SELECT cubelet.create_index('ci_t', 'embedding')")
        .expect("defaults");
    assert_eq!(
        create_index_shape("ci_t_embedding_cubelet_idx"),
        ("vector_cosine_ops".to_string(), None)
    );
    assert_eq!(
        am_format_of("ci_t_embedding_cubelet_idx"),
        (Some(3), true)
    );

    Spi::run(
        "SELECT cubelet.create_index('ci_t', 'embedding', 'l2', \
         'ci_l2')",
    )
    .expect("l2");
    assert_eq!(
        create_index_shape("ci_l2"),
        ("vector_l2_ops".to_string(), None)
    );

    Spi::run(
        "SELECT cubelet.create_index('ci_t', 'embedding', metric => \
         'ip', index_name => 'ci_ip', filter_column => 'tenant')",
    )
    .expect("ip with a filter column");
    assert_eq!(
        create_index_shape("ci_ip"),
        ("vector_ip_ops".to_string(), Some("tenant".to_string()))
    );
}

/// The refusals name what is wrong: an unknown metric, a missing
/// or non-vector column, and a filter column of a type no
/// filter opclass takes.
#[pg_test]
fn create_index_refuses_a_bad_metric_column_or_filter_column() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE ci_bad (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4),
                note JSONB
            )
        "#,
    )
    .expect("create table");
    for (sql, sqlstate, message, hint) in [
        (
            "SELECT cubelet.create_index('ci_bad', 'embedding', \
             'dotproduct')",
            "22023",
            "metric 'dotproduct' is not supported",
            Some("'cosine', 'l2', or 'ip'"),
        ),
        (
            "SELECT cubelet.create_index('ci_bad', 'missing')",
            "42703",
            "column \"missing\" not found",
            Some("lists its columns"),
        ),
        (
            "SELECT cubelet.create_index('ci_bad', 'id')",
            "42804",
            "has type int8, not vector",
            Some("vector(n)"),
        ),
        (
            "SELECT cubelet.create_index('ci_bad', 'embedding', \
             filter_column => 'note')",
            "42804",
            "has type jsonb",
            Some(
                "must be smallint, integer, bigint, text, or varchar",
            ),
        ),
    ] {
        let error = sql_error(sql);
        assert_sql_error(&error, sqlstate, &[message]);
        match hint {
            Some(hint) => assert_sql_hint(&error, hint),
            None => {
                assert_eq!(error.hint, None, "{sql}: {error:?}")
            }
        }
    }
}

/// The `\d` hint quotes a name that needs it, so psql can run it
/// as written.
#[pg_test]
fn create_index_missing_column_hint_quotes_the_table() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE "CI Items" (
                id BIGINT,
                embedding VECTOR(4),
                tenant INTEGER
            )
        "#,
    );
    for sql in [
        "SELECT cubelet.create_index('\"CI Items\"', 'missing')",
        "SELECT cubelet.create_index('\"CI Items\"', 'embedding', \
         filter_column => 'missing')",
    ] {
        let error = sql_error(sql);
        assert_sql_error(&error, "42703", &["\"missing\" not found"]);
        assert_sql_hint(
            &error,
            "\\d public.\"CI Items\" lists its columns",
        );
    }
}

/// `mode` takes `auto` and `local` only: anything else is 22023.
#[pg_test]
fn am_mode_reloption_refuses_an_unknown_value() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE am_mode_unknown (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
    )
    .expect("create table");
    let error = sql_error(
        "CREATE INDEX ON am_mode_unknown USING cubelet (embedding \
         vector_l2_ops) WITH (mode = 'ivf')",
    );
    assert_sql_error(
        &error,
        "22023",
        &["invalid value for enum option \"mode\": ivf"],
    );
}

#[pg_test]
fn reindex_after_the_advised_statement_is_silent() {
    let table = "am_plain_notice_reindex";
    let reports = create_local_index_notices(table, 768, None);
    assert_eq!(plain_storage_notices(&reports).len(), 1);
    Spi::run(&format!(
        "ALTER TABLE public.{table} ALTER COLUMN embedding SET \
         STORAGE PLAIN"
    ))
    .expect("advised statement");
    let (_, reports) = capture_notice_reports(|| {
        Spi::run(&format!("REINDEX INDEX {table}_idx"))
            .expect("reindex");
    });
    assert!(plain_storage_notices(&reports).is_empty(), "now PLAIN");
}
