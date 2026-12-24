// ---- calibrated defaults ----

fn calib_literals(queries: &[Vec<f32>]) -> Vec<String> {
    queries.iter().map(|q| rq_literal(q)).collect()
}

/// The recall of the index at its defaults against the exact
/// seqscan.
fn calib_measure(
    table: &str,
    metric: RqMetric,
    queries: &[Vec<f32>],
) -> f64 {
    Spi::run("SET cubelet.iterative_scan = 'off'")
        .expect("no iterative scan");
    let queries = calib_literals(queries);
    rq_assert_uses_index(table, metric, "", &queries[0]);
    let truth = rq_exact(table, metric, "", &queries, 10);

    pooled_recall(
        &truth,
        &rq_via_index(table, metric, "", &queries, 10),
    )
}

fn calib_assert_reaches_target(
    label: &str,
    table: &str,
    index: &str,
    metric: RqMetric,
    queries: &[Vec<f32>],
    rows: usize,
) -> CalibRow {
    let row = calib_of(index);
    let (nprobe, pool) = (row.calib_nprobe, row.calib_pool);
    assert_eq!(
        row.calib_samples as usize,
        crate::engine::calibrate::sample_size(rows),
        "{label}: {row:?}"
    );
    assert_eq!(row.calib_reached, Some(true), "{label}: {row:?}");
    assert!(
        f64::from(row.calib_recall.expect("calibrated"))
            >= 0.95 + crate::engine::calibrate::CALIB_OFFSET,
        "{label}: the sample reaches the target plus the offset: \
         {row:?}"
    );
    assert_eq!(
        (row.nprobe, row.pool),
        (nprobe, pool),
        "{label}: defaults are the calibration"
    );
    assert_eq!(row.target_recall, Some(0.95));
    let recall = calib_measure(table, metric, queries);
    eprintln!(
        "calibration {label}: probe {nprobe:?} pool {pool:?}, \
         sample recall {:?}, recall@10 on fresh queries {recall:.4}",
        row.calib_recall
    );
    assert!(
        recall >= 0.95 - CALIB_TOLERANCE,
        "{label}: recall@10 at the calibrated defaults is \
         {recall:.4} ({row:?})"
    );

    row
}

fn calib_rq_case(name: &str) {
    let case = rq_case(name);
    let n = 20_000;
    let data = tk::mixture(&case.spec, n, 200, case.data_seed);
    let table = format!("calib_{name}");
    rq_table(&table, case.spec.dim, "");
    rq_load(&table, 1, &data.vectors, None);
    let index = rq_index(
        &table,
        case.metric,
        "",
        &format_sql("seed = %L", &[&case.index_seed]),
    );
    calib_assert_reaches_target(
        name,
        &table,
        &index,
        case.metric,
        &data.queries,
        n,
    );
}

#[pg_test]
fn native_calib_reaches_the_target_on_mixture_768_cosine() {
    calib_rq_case("mixture_768_cosine");
}

#[pg_test]
fn native_calib_reaches_the_target_on_unnormalised_128_l2() {
    calib_rq_case("unnormalised_128_l2");
}

#[pg_test]
fn native_calib_reaches_the_target_on_offset_cluster_256_ip() {
    calib_rq_case("offset_cluster_256_ip");
}

#[pg_test]
fn native_calib_reaches_the_target_on_unnormalised_cosine_200() {
    calib_rq_case("unnormalised_cosine_200");
}

#[pg_test]
fn native_calib_reaches_the_target_on_common_offset_256_ip() {
    calib_rq_case("common_offset_256_ip");
}

fn calib_weak_mixture(dim: usize) -> tk::MixtureSpec {
    tk::MixtureSpec {
        dim,
        components: 50,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 4,
        factor_std: (0.3f64 / 4.0).sqrt(),
        noise_norm: 2.5,
        scale_range: None,
    }
}

fn calib_uniform(
    seed: u64,
    n: usize,
    dim: usize,
) -> Vec<Vec<f32>> {
    let mut rng = tk::Rng::new(seed);

    (0..n)
        .map(|_| (0..dim).map(|_| rng.uniform() as f32).collect())
        .collect()
}

#[pg_test]
fn native_calib_reaches_the_target_on_a_64d_set() {
    let n = 20_000;
    let data = tk::mixture(&calib_weak_mixture(64), n, 200, 0x64D);
    rq_table("calib_64d", 64, "");
    rq_load("calib_64d", 1, &data.vectors, None);
    let index = rq_index("calib_64d", RQ_L2, "", "seed = 64");
    calib_assert_reaches_target(
        "64-d",
        "calib_64d",
        &index,
        RQ_L2,
        &data.queries,
        n,
    );
}

#[pg_test]
fn native_calib_reaches_the_target_on_a_24d_set() {
    let n = 20_000;
    let vectors = calib_uniform(0x24D, n, 24);
    let queries = calib_uniform(0x24E, 200, 24);
    rq_table("calib_24d", 24, "");
    rq_load("calib_24d", 1, &vectors, None);
    let index = rq_index("calib_24d", RQ_L2, "", "seed = 24");
    calib_assert_reaches_target(
        "24-d",
        "calib_24d",
        &index,
        RQ_L2,
        &queries,
        n,
    );
}

fn calib_raw_u32(
    index: &str,
    offset: usize,
) -> u32 {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let bytes: Vec<u8> = Spi::get_one_with_args::<Vec<u8>>(
        "SELECT SUBSTR(get_raw_page($1, 'main', 0), $2, 4)",
        &[index.into(), (offset as i32 + 1).into()],
    )
    .expect("raw page bytes")
    .expect("not NULL");

    u32::from_le_bytes(bytes.try_into().expect("4 bytes"))
}

const PAGE_HEADER: usize = 24;

fn calib_code_bits(index: &str) -> u32 {
    calib_raw_u32(index, PAGE_HEADER + 20)
}

#[pg_test]
fn native_calib_min_code_width_64d_ranks_at_pool_300_like_a_wide_code()
 {
    let n = 20_000;
    let data = tk::mixture(&calib_weak_mixture(64), n, 200, 0x64D);
    rq_table("calib_w64", 64, "");
    rq_load("calib_w64", 1, &data.vectors, None);
    let index = rq_index("calib_w64", RQ_L2, "", "seed = 64");
    assert_eq!(
        calib_code_bits(&index),
        256,
        "a 64-d column gets 256-bit codes"
    );
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");
    Spi::run("SET cubelet.rescore_multiplier = 3").expect("pool 300");
    let recall = calib_measure("calib_w64", RQ_L2, &data.queries);
    eprintln!(
        "min code width, 64-d, pool 300, every list: recall@10 \
         {recall:.4}"
    );
    assert!(
        recall >= 0.95,
        "recall@10 at pool 300 over every list: {recall:.4}"
    );
}

#[pg_test]
fn native_calib_min_code_width_stored_codes_are_256_bits_up_to_256_dimensions()
 {
    install_am_opclasses();

    for (dim, bits, per_page) in [
        (8usize, 256u32, 150i32),
        (24, 256, 150),
        (64, 256, 150),
        (200, 256, 150),
        (256, 256, 150),
        (257, 320, 128),
    ] {
        let table = format!("calib_width_{dim}");
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(%L)
                )
            "#,
            &[&table, &dim],
        );
        bulk_insert_vectors(
            &table,
            &deterministic_clustered_vectors(5, 400, dim, 4),
        );
        let index = format!("{table}_idx");
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, seed = 5, \
             n_lists = 1)",
            &[&index, &table],
        ))
        .expect("create index");
        assert_eq!(calib_code_bits(&index), bits, "d = {dim}");
        let first_page = Spi::get_one_with_args::<i32>(
            r#"
                SELECT n_records
                FROM cubelet._debug_list_pages($1::REGCLASS)
                ORDER BY blkno
                LIMIT 1
            "#,
            &[index.as_str().into()],
        )
        .expect("list page query")
        .expect("one list page");
        assert_eq!(
            first_page, per_page,
            "d = {dim}: records on a full list page"
        );
    }
}

fn calib_clustered_table(
    table: &str,
    dim: usize,
    n: usize,
    seed: u64,
) -> tk::Mixture {
    let spec = tk::MixtureSpec {
        dim,
        components: 20,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 8,
        factor_std: (0.5f64 / 8.0).sqrt(),
        noise_norm: 0.6,
        scale_range: None,
    };
    let data = tk::mixture(&spec, n, 100, seed);
    rq_table(table, dim, "");
    rq_load(table, 1, &data.vectors, None);

    data
}

#[pg_test]
fn native_calib_is_deterministic_and_identical_for_any_build_parallelism()
 {
    calib_clustered_table("calib_det", 32, 6_000, 0xDE7);
    let build = |index: &str| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON calib_det USING cubelet (embedding \
             vector_l2_ops) WITH (seed = 42, small_n_threshold = \
             100)",
            &[&index],
        ))
        .expect("create index");
        calib_of(index)
    };
    let first = build("calib_det_a");
    assert!(first.calib_samples > 0, "{first:?}");
    assert_eq!(
        build("calib_det_b"),
        first,
        "two builds, one seed, one calibration"
    );
    for workers in [0, 1, 5] {
        Spi::run(&format_sql(
            "SET cubelet.build_parallelism = %L",
            &[&workers],
        ))
        .expect("set workers");
        Spi::run("REINDEX INDEX calib_det_a").expect("reindex");
        assert_eq!(
            calib_of("calib_det_a"),
            first,
            "{workers} build workers"
        );
    }
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let payload = |index: &str| {
        Spi::get_one_with_args::<Vec<u8>>(
            "SELECT SUBSTR(get_raw_page($1, 'main', 0), $2, 88)",
            &[index.into(), (PAGE_HEADER as i32 + 1).into()],
        )
        .expect("page")
        .expect("not NULL")
    };
    assert_eq!(
        payload("calib_det_a"),
        payload("calib_det_b"),
        "the metapage payloads are byte for byte equal"
    );
}

#[pg_test]
fn native_calib_samples_follow_the_rule_and_cost_less_than_the_build_at_300k_rows()
 {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE calib_300k (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
    )
    .expect("create table");
    Spi::run("SELECT setseed(0.42)").expect("seed random()");
    Spi::run(
        r#"
            INSERT INTO calib_300k
            SELECT
                g,
                ARRAY[c.x + random(), c.x - random(), c.y + random(),
                    c.y - random(), c.z + random(), c.z - random(),
                    c.w + random(), c.w - random()]::REAL[]::VECTOR
            FROM
                GENERATE_SERIES(1, 300000) AS g,
                LATERAL (
                SELECT
                    (g % 50) * 10.0 AS x,
                    ((g % 50) * 7 % 50) * 10.0 AS y,
                    ((g % 50) * 13 % 50) * 10.0 AS z,
                    ((g % 50) * 17 % 50) * 10.0 AS w
            ) AS c
        "#,
    )
    .expect("load 300k rows");
    // A target the first probe count reaches: the time is the
    // exact pass, which scales with the build's own
    // distance work whatever the CPU's popcount kernel costs.
    let started = std::time::Instant::now();
    let (_, notices) = capture_notices(|| {
        Spi::run(
            "CREATE INDEX calib_300k_idx ON calib_300k USING cubelet \
             (embedding vector_l2_ops) WITH (seed = 5, n_lists = \
             128, target_recall = 0.5)",
        )
        .expect("create index");
    });
    let build_seconds = started.elapsed().as_secs_f64();
    let row = calib_of("calib_300k_idx");
    assert_eq!(
        row.calib_samples as usize,
        crate::engine::calibrate::sample_size(300_000)
    );
    assert_eq!(row.calib_samples, 200);
    let notice = notices
        .iter()
        .find(|m| m.contains("sample queries"))
        .unwrap_or_else(|| {
            panic!("a NOTICE reports the calibration: {notices:?}")
        });
    let seconds: f64 = notice
        .rsplit('(')
        .next()
        .and_then(|tail| tail.strip_suffix(" s)"))
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            panic!("the NOTICE ends in its duration: {notice}")
        });
    eprintln!(
        "300k rows: build {build_seconds:.1} s, calibration \
         {seconds:.2} s: {notice}"
    );
    assert!(
        seconds < build_seconds,
        "calibration took {seconds:.2} s of a {build_seconds:.2} s \
         build"
    );
}

fn calib_scan_stats(
    table: &str,
    where_sql: &str,
    query: &[f32],
) -> (i32, i64) {
    let q = rq_literal(query);
    rq_via_index(
        table,
        RQ_L2,
        where_sql,
        std::slice::from_ref(&q),
        10,
    );
    let stats = scan_stats();

    (stats.lists_probed, stats.rescored)
}

#[pg_test]
fn native_calib_session_settings_and_the_reloption_win_over_the_calibration()
 {
    let data = calib_clustered_table("calib_ovr", 32, 8_000, 0x0E);
    let index = rq_index(
        "calib_ovr",
        RQ_L2,
        "",
        "seed = 9, small_n_threshold = 100",
    );
    let row = calib_of(&index);
    let (nprobe, pool) =
        (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
    let n_lists = index_meta(&index).n_lists as i32;
    let query = &data.queries[0];

    let (lists, rescored) = calib_scan_stats("calib_ovr", "", query);
    assert_eq!(lists, nprobe, "the calibrated probe count");
    assert!(
        (1..=i64::from(pool)).contains(&rescored),
        "{rescored} rows of a {pool} pool"
    );

    Spi::run("SET cubelet.scan_fraction = 0.5")
        .expect("scan_fraction");
    let (lists, _) = calib_scan_stats("calib_ovr", "", query);
    assert_eq!(
        (lists, nprobe == 45),
        (45, false),
        "half of {n_lists} lists wins"
    );
    Spi::run("RESET cubelet.scan_fraction").expect("reset");

    Spi::run("SET cubelet.scan_fraction = 1.0").expect("every list");
    Spi::run("SET cubelet.rescore_multiplier = 7").expect("pool 700");
    let (lists, rescored) = calib_scan_stats("calib_ovr", "", query);
    assert_eq!(lists, n_lists);
    assert!(
        (100..=700).contains(&rescored),
        "the pool is the cap: {rescored}"
    );
    // The pool in force shows as the rows rescored when the early
    // stop does not cut it.
    Spi::run("SET cubelet.scan_prune = OFF").expect("whole pool");
    assert_eq!(
        calib_scan_stats("calib_ovr", "", query),
        (n_lists, 700)
    );
    Spi::run("RESET cubelet.scan_prune").expect("reset");
    Spi::run("RESET cubelet.scan_fraction").expect("reset");
    Spi::run("RESET cubelet.rescore_multiplier").expect("reset");
    assert_eq!(
        calib_scan_stats("calib_ovr", "", query).0,
        nprobe,
        "back to the calibration"
    );

    Spi::run("DROP INDEX calib_ovr_idx").expect("drop");
    Spi::run(
        "CREATE INDEX calib_ovr_pinned ON calib_ovr USING cubelet \
         (embedding vector_l2_ops) WITH (seed = 9, small_n_threshold \
         = 100, rescore_multiplier = 4)",
    )
    .expect("create the pinned index");
    let pinned = calib_of("calib_ovr_pinned");
    assert_eq!(
        (pinned.pool, pinned.calib_pool),
        (Some(400), Some(400)),
        "{pinned:?}"
    );
    let (lists, rescored) = calib_scan_stats("calib_ovr", "", query);
    assert_eq!(
        Some(lists),
        pinned.calib_nprobe,
        "the probe count is calibrated for the pinned pool"
    );
    assert!((1..=400).contains(&rescored), "{rescored}");
}

fn calib_assert_matches_sql(index: &str) -> CalibRow {
    let row = calib_of(index);
    let meta = index_meta(index);
    assert_eq!(row.calib_nprobe, Some(meta.calib_nprobe as i32));
    assert_eq!(row.calib_pool, Some(meta.calib_pool as i32));
    assert_eq!(row.calib_samples, meta.calib_samples as i32);
    assert_eq!(row.calib_recall, Some(meta.calib_recall));
    assert_eq!(row.target_recall, Some(meta.target_recall));
    let at =
        |payload: usize| calib_raw_u32(index, PAGE_HEADER + payload);
    let words = [at(72), at(76), at(80)];
    assert_eq!(
        at(32) as i32,
        row.calib_nprobe.unwrap(),
        "the probe count sits where nprobe sat"
    );
    assert_eq!((words[0] & 0xFFFF) as i32, row.calib_pool.unwrap());
    assert_eq!((words[0] >> 16) as i32, row.calib_samples);
    assert_eq!(f32::from_bits(words[1]), row.calib_recall.unwrap());
    assert_eq!(f32::from_bits(words[2]), row.target_recall.unwrap());
    assert_eq!(
        i64::from(at(108)),
        current_format_word(),
        "the format word is where it was"
    );

    row
}

#[pg_test]
fn native_calib_metapage_round_trip_sql_columns_and_what_recalibrates()
 {
    let spec = tk::MixtureSpec {
        dim: 32,
        components: 20,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 8,
        factor_std: (0.5f64 / 8.0).sqrt(),
        noise_norm: 0.6,
        scale_range: None,
    };
    let data = tk::mixture(&spec, 6_000, 10, 0xA1);
    rq_table("calib_mp", 32, "");
    rq_load("calib_mp", 1, &data.vectors[..3_000], None);
    let index = rq_index(
        "calib_mp",
        RQ_L2,
        "",
        "seed = 3, small_n_threshold = 100",
    );
    let built = calib_assert_matches_sql(&index);
    assert_eq!(
        built.calib_samples as usize,
        crate::engine::calibrate::sample_size(3_000)
    );

    rq_load("calib_mp", 3_001, &data.vectors[3_000..], None);
    assert_eq!(
        calib_of(&index),
        built,
        "inserts after the build do not recalibrate"
    );
    Spi::run(&format_sql("REINDEX INDEX %I", &[&index]))
        .expect("reindex");
    let rebuilt = calib_assert_matches_sql(&index);
    assert_eq!(
        rebuilt.calib_samples as usize,
        crate::engine::calibrate::sample_size(6_000)
    );
    assert_ne!(
        rebuilt.calib_samples, built.calib_samples,
        "a rebuild recalibrates"
    );

    rq_table("calib_mp_key", 32, ", tenant int4");
    rq_load(
        "calib_mp_key",
        1,
        &data.vectors[..3_000],
        Some(&|id| id % 4),
    );
    let keyed = rq_index(
        "calib_mp_key",
        RQ_L2,
        ", tenant",
        "seed = 3, small_n_threshold = 100",
    );
    calib_assert_matches_sql(&keyed);
}

#[pg_test]
fn native_calib_flat_and_tiny_indexes_skip_and_report_the_fallback_defaults()
 {
    let flat_data =
        calib_clustered_table("calib_flat", 16, 300, 0xF1);
    let flat = rq_index("calib_flat", RQ_L2, "", "seed = 1");
    assert_eq!(
        calib_of(&flat),
        CalibRow {
            nprobe: None,
            pool: None,
            calib_nprobe: None,
            calib_pool: None,
            calib_recall: None,
            calib_samples: 0,
            target_recall: None,
            calib_reached: None,
        }
    );
    assert!(index_meta(&flat).is_flat());
    let q = rq_literal(&flat_data.queries[0]);
    let exact = rq_exact(
        "calib_flat",
        RQ_L2,
        "",
        std::slice::from_ref(&q),
        10,
    );
    let found = rq_via_index(
        "calib_flat",
        RQ_L2,
        "",
        std::slice::from_ref(&q),
        10,
    );
    assert_eq!(found, exact, "a flat index scans exactly");

    let tiny_data =
        calib_clustered_table("calib_tiny", 16, 400, 0xF2);
    let tiny = rq_index(
        "calib_tiny",
        RQ_L2,
        "",
        "seed = 1, small_n_threshold = 100",
    );
    let meta = index_meta(&tiny);
    assert!(!meta.is_flat());
    let row = calib_of(&tiny);
    let fallback =
        crate::engine::options::fallback_nprobe(meta.n_lists) as i32;
    assert_eq!(
        (row.calib_samples, row.calib_nprobe, row.calib_pool),
        (0, None, None)
    );
    assert_eq!(row.calib_reached, None);
    assert_eq!(
        (row.nprobe, row.pool, row.target_recall),
        (Some(fallback), Some(1000), Some(0.95))
    );
    let (lists, _) =
        calib_scan_stats("calib_tiny", "", &tiny_data.queries[0]);
    assert_eq!(
        lists, fallback,
        "an uncalibrated index probes the fallback count"
    );
}

#[pg_test]
fn native_calib_target_recall_is_validated_and_reported() {
    calib_clustered_table("calib_tv", 16, 1_500, 0x7A);
    let create = |value: &str| {
        format_sql(
            "CREATE INDEX calib_tv_idx ON calib_tv USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, seed = 2, target_recall = %L)",
            &[&value],
        )
    };
    for bad in
        ["0.49", "0", "1", "1.0", "0.9991", "-0.5", "100", "high"]
    {
        let error = sql_error(&create(bad));
        assert_sql_error(&error, "22023", &["target_recall"]);
    }
    for (value, shown) in
        [("0.5", 0.5f32), ("0.999", 0.999), ("0.9", 0.9)]
    {
        Spi::run(&create(value)).expect("a target in range");
        assert_eq!(
            calib_of("calib_tv_idx").target_recall,
            Some(shown),
            "{value}"
        );
        Spi::run("DROP INDEX calib_tv_idx").expect("drop");
    }
    Spi::run(&create("0.95")).expect("default value");
    let error = sql_error(
        "ALTER INDEX calib_tv_idx SET (target_recall = 1.5)",
    );
    assert_sql_error(&error, "22023", &["target_recall"]);
    Spi::run("ALTER INDEX calib_tv_idx SET (target_recall = 0.8)")
        .expect("alter");
    assert_eq!(
        calib_of("calib_tv_idx").target_recall,
        Some(0.95),
        "the target applies at the next build"
    );
    Spi::run("REINDEX INDEX calib_tv_idx").expect("reindex");
    assert_eq!(calib_of("calib_tv_idx").target_recall, Some(0.8));
}

#[pg_test]
fn native_calib_a_higher_target_costs_more_probes_and_rows() {
    let n = 8_000;
    rq_table("calib_tm", 24, "");
    rq_load("calib_tm", 1, &calib_uniform(0x7B, n, 24), None);
    let mut found = Vec::new();
    for target in ["0.80", "0.95", "0.99"] {
        Spi::run(&format_sql(
            "CREATE INDEX calib_tm_idx ON calib_tm USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, seed = 11, target_recall = %L)",
            &[&target],
        ))
        .expect("create index");
        let row = calib_of("calib_tm_idx");
        let per_list =
            n as f64 / f64::from(index_meta("calib_tm_idx").n_lists);
        let cost = crate::engine::calibrate::pair_cost(
            row.calib_nprobe.unwrap() as u32,
            row.calib_pool.unwrap() as u32,
            per_list,
        );
        eprintln!(
            "target {target}: probe {:?} pool {:?} recall {:?} cost \
             {cost:.0}",
            row.calib_nprobe, row.calib_pool, row.calib_recall
        );
        found.push((cost, row.calib_recall.unwrap()));
        Spi::run("DROP INDEX calib_tm_idx").expect("drop");
    }
    assert!(
        found[0].0 <= found[1].0 && found[1].0 <= found[2].0,
        "{found:?}"
    );
    assert!(
        found[0].0 < found[2].0,
        "a target of 0.99 must cost more than 0.80: {found:?}"
    );
    assert!(
        found[0].1 <= found[1].1 && found[1].1 <= found[2].1,
        "{found:?}"
    );
}

#[pg_test]
fn native_calib_a_pushed_key_rescores_the_fallback_pool_and_an_unfiltered_scan_the_calibrated_one()
 {
    let spec = tk::MixtureSpec {
        dim: 16,
        components: 20,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 8,
        factor_std: (0.5f64 / 8.0).sqrt(),
        noise_norm: 0.6,
        scale_range: None,
    };
    let data = tk::mixture(&spec, 12_000, 20, 0x4B);
    rq_table("calib_key", 16, ", tenant int4");
    rq_load("calib_key", 1, &data.vectors, Some(&|id| id % 2));
    let index = rq_index("calib_key", RQ_L2, ", tenant", "seed = 21");
    let row = calib_of(&index);
    let (nprobe, pool) =
        (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
    assert!(
        pool < 1000,
        "premise: a calibrated pool below the fallback one: {row:?}"
    );
    let query = &data.queries[0];

    let (lists, rescored) = calib_scan_stats("calib_key", "", query);
    assert_eq!(lists, nprobe);
    assert!(
        (1..=i64::from(pool)).contains(&rescored),
        "{rescored} rows of a {pool} pool"
    );

    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("mode H");
    // The pool in force shows as the rows rescored when the early
    // stop does not cut it.
    Spi::run("SET cubelet.scan_prune = OFF").expect("whole pool");
    let (_, rescored) =
        calib_scan_stats("calib_key", "WHERE tenant = 1", query);
    assert_eq!(last_scan_mode(), "h");
    assert_eq!(rescored, 1000, "a pushed key keeps the fallback");

    Spi::run("SET cubelet.rescore_multiplier = 2").expect("pool 200");
    let (_, rescored) =
        calib_scan_stats("calib_key", "WHERE tenant = 1", query);
    assert_eq!(
        rescored, 200,
        "the session setting wins over a pushed key's pool"
    );
    Spi::run("RESET cubelet.rescore_multiplier").expect("reset");

    Spi::run("DROP INDEX calib_key_idx").expect("drop");
    Spi::run(
        "CREATE INDEX calib_key_pinned ON calib_key USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (seed = 21, \
         rescore_multiplier = 3)",
    )
    .expect("create the pinned index");
    let (_, rescored) =
        calib_scan_stats("calib_key", "WHERE tenant = 1", query);
    assert_eq!(
        rescored, 300,
        "a pinned pool applies to a pushed key"
    );
}

#[pg_test]
fn native_calib_iterative_scans_keep_the_fallback_list_count() {
    let data = calib_clustered_table("calib_it", 32, 8_000, 0x17);
    let index = rq_index(
        "calib_it",
        RQ_L2,
        "",
        "seed = 31, small_n_threshold = 100",
    );
    let row = calib_of(&index);
    let n_lists = index_meta(&index).n_lists;
    let fallback =
        crate::engine::options::fallback_nprobe(n_lists) as i32;
    let nprobe = row.calib_nprobe.unwrap();
    assert!(
        nprobe < fallback,
        "premise: the calibrated count is below the fallback: \
         {row:?}"
    );

    assert_eq!(
        calib_scan_stats("calib_it", "", &data.queries[0]).0,
        nprobe
    );
    set_iterative_scan("relaxed_order");
    let q = rq_literal(&data.queries[0]);
    rq_via_index("calib_it", RQ_L2, "", std::slice::from_ref(&q), 10);
    assert_eq!(
        scan_stats().lists_probed,
        fallback,
        "an iterative scan's first batch"
    );
    set_iterative_scan("off");
    assert_eq!(
        calib_scan_stats("calib_it", "", &data.queries[0]).0,
        nprobe
    );
}

#[pg_test]
fn native_calib_sample_recall_is_the_recall_of_a_real_scan_of_the_same_rows()
 {
    let n = 6_000;
    let data = tk::mixture(&calib_weak_mixture(64), n, 10, 0xF1D);
    rq_table("calib_fid", 64, "");
    rq_load("calib_fid", 1, &data.vectors, None);
    let index = rq_index(
        "calib_fid",
        RQ_L2,
        "",
        "seed = 77, small_n_threshold = 100",
    );
    let row = calib_of(&index);
    let (nprobe, pool) =
        (row.calib_nprobe.unwrap(), row.calib_pool.unwrap());
    let n_lists = index_meta(&index).n_lists;
    let sample = crate::engine::calibrate::sample_rows(
        n,
        row.calib_samples as usize,
        77,
    );
    Spi::run("SET cubelet.iterative_scan = 'off'")
        .expect("no iterative scan");
    Spi::run(&format_sql(
        "SET cubelet.scan_fraction = %L",
        &[&((f64::from(nprobe) - 0.5) / f64::from(n_lists))],
    ))
    .expect("the calibrated probe count");
    Spi::run(&format_sql(
        "SET cubelet.rescore_multiplier = %L",
        &[&(pool / 100)],
    ))
    .expect("the pool");

    let queries: Vec<String> = sample
        .iter()
        .map(|&r| rq_literal(&data.vectors[r as usize]))
        .collect();
    let ids: Vec<i64> =
        sample.iter().map(|&r| i64::from(r) + 1).collect();
    let without_self = |found: Vec<Vec<i64>>| -> Vec<Vec<i64>> {
        found
            .into_iter()
            .zip(&ids)
            .map(|(rows, id)| {
                rows.into_iter()
                    .filter(|r| r != id)
                    .take(10)
                    .collect()
            })
            .collect()
    };
    let truth =
        without_self(rq_exact("calib_fid", RQ_L2, "", &queries, 11));
    let found = without_self(rq_via_index(
        "calib_fid",
        RQ_L2,
        "",
        &queries,
        11,
    ));
    let measured = pooled_recall(&truth, &found);
    eprintln!(
        "sample recall {:?}, the same rows through real scans \
         {measured:.4}",
        row.calib_recall
    );
    assert!(
        f64::from(row.calib_recall.unwrap()) < 1.0,
        "premise: the sample recall is not perfect: {row:?}"
    );
    assert!(
        (measured - f64::from(row.calib_recall.unwrap())).abs()
            <= 0.01,
        "calibration said {:?}, real scans of the same held-out \
         rows get {measured:.4}",
        row.calib_recall
    );
}

#[pg_test]
fn native_calib_reports_a_target_the_pinned_pool_cannot_reach() {
    rq_table("calib_hard", 32, "");
    rq_load("calib_hard", 1, &calib_uniform(0x8D, 5_000, 32), None);
    // Pool 100 misses 0.999 under some seeds' centroids only: the
    // first such seed, whatever trains the centroids.
    let (row, reports) = (1..=40)
        .find_map(|seed| {
            Spi::run("DROP INDEX IF EXISTS calib_hard_idx")
                .expect("drop index");
            let (_, reports) = capture_reports(|| {
                Spi::run(&format_sql(
                    "CREATE INDEX calib_hard_idx ON calib_hard USING \
                     cubelet (embedding vector_l2_ops) WITH \
                     (small_n_threshold = 100, seed = %L, \
                     rescore_multiplier = 1, target_recall = 0.999)",
                    &[&seed],
                ))
                .expect("create index");
            });
            let row = calib_of("calib_hard_idx");

            (row.calib_reached == Some(false))
                .then_some((row, reports))
        })
        .expect("a seed whose pool misses the target");
    assert_eq!(
        row.calib_pool,
        Some(100),
        "the pinned pool stays: {row:?}"
    );
    assert_eq!(row.calib_reached, Some(false), "{row:?}");
    // A NOTICE says the target was not reached, and that the pinned
    // pool is why.
    assert!(
        reports.iter().any(|r| {
            r.elevel == pg_sys::NOTICE as i32
                && r.message.contains("not reached")
                && r.hint.contains("rescore_multiplier pins the pool")
        }),
        "{reports:?}"
    );
    let q = rq_literal(&calib_uniform(0x8E, 1, 32)[0]);
    let found = rq_via_index(
        "calib_hard",
        RQ_L2,
        "",
        std::slice::from_ref(&q),
        10,
    );
    assert_eq!(found[0].len(), 10, "the index still answers");
}

#[pg_test]
fn native_calib_index_calibration_wants_a_pg_cubelet_index_and_select_on_its_table()
 {
    calib_clustered_table("calib_acl", 16, 700, 0xAC);
    let index = rq_index(
        "calib_acl",
        RQ_L2,
        "",
        "seed = 8, small_n_threshold = 100",
    );
    assert!(calib_of(&index).calib_samples > 0);

    let error = sql_error(
        r#"
            SELECT *
            FROM cubelet.index_calibration('calib_acl_pkey')
        "#,
    );
    assert!(
        error
            .message
            .contains("not a pg_cubelet access-method index"),
        "{error:?}"
    );

    Spi::run("CREATE ROLE calib_stranger").expect("create role");
    Spi::run("GRANT USAGE ON SCHEMA cubelet TO calib_stranger")
        .expect("grant schema usage");
    Spi::run("SET ROLE calib_stranger")
        .expect("become a stranger to the table");
    let error = error_of(|| {
        Spi::run_with_args(
            r#"
                SELECT *
                FROM cubelet.index_calibration($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        )
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
    });
    Spi::run("RESET ROLE").expect("back to the owner");
    assert!(
        error.message.contains("insufficient privilege"),
        "{error:?}"
    );
}

// ---- seed sweeps: the calibrated defaults on queries the build
// never saw ----

struct CalibSeedRun {
    seed: u32,
    row: CalibRow,
    fresh: f64,
}

/// The case built once per index seed (it moves the k-means
/// start, the rotation and the sample rows), the calibrated
/// defaults read on its 200 fresh queries.
fn calib_seed_runs(
    name: &str,
    seeds: &[u32],
) -> Vec<CalibSeedRun> {
    let case = rq_case(name);
    let data = tk::mixture(&case.spec, 20_000, 200, case.data_seed);
    let table = format!("calib_seed_{name}");
    rq_table(&table, case.spec.dim, "");
    rq_load(&table, 1, &data.vectors, None);
    Spi::run("SET cubelet.iterative_scan = 'off'")
        .expect("no iterative scan");
    let queries = calib_literals(&data.queries);
    let truth = rq_exact(&table, case.metric, "", &queries, 10);

    seeds
        .iter()
        .map(|&seed| {
            let index = rq_index(
                &table,
                case.metric,
                "",
                &format_sql("seed = %L", &[&seed]),
            );
            rq_assert_uses_index(
                &table,
                case.metric,
                "",
                &queries[0],
            );
            let row = calib_of(&index);
            let found =
                rq_via_index(&table, case.metric, "", &queries, 10);
            Spi::run(&format_sql("DROP INDEX %I", &[&index]))
                .expect("drop the index");
            CalibSeedRun {
                seed,
                row,
                fresh: pooled_recall(&truth, &found),
            }
        })
        .collect()
}

/// At least `reaching` builds read the target on fresh queries,
/// and the sample overstates what fresh queries read by less
/// than 0.01 at the median.
fn calib_assert_seed_sweep(
    label: &str,
    runs: &[CalibSeedRun],
    reaching: usize,
) {
    let report: String = runs
        .iter()
        .map(|r| {
            format!(
                "\n  seed {:>2}: probe {:?} pool {:?}, sample \
                 {:.4}, fresh {:.4}",
                r.seed,
                r.row.calib_nprobe,
                r.row.calib_pool,
                r.row.calib_recall.unwrap(),
                r.fresh
            )
        })
        .collect();
    let mut gaps: Vec<f64> = runs
        .iter()
        .map(|r| f64::from(r.row.calib_recall.unwrap()) - r.fresh)
        .collect();
    gaps.sort_by(f64::total_cmp);
    let median =
        (gaps[(gaps.len() - 1) / 2] + gaps[gaps.len() / 2]) / 2.0;
    let reached = runs.iter().filter(|r| r.fresh >= 0.95).count();
    eprintln!(
        "calibration seeds, {label}: {reached} of {} reach 0.95, \
         median gap {median:+.4}{report}",
        runs.len()
    );
    assert!(
        runs.iter().all(|r| r.row.calib_reached == Some(true)
            && f64::from(r.row.calib_recall.unwrap())
                >= 0.95 + crate::engine::calibrate::CALIB_OFFSET),
        "{label}: every build reaches the target plus the offset on \
         its sample:{report}"
    );
    assert!(
        reached >= reaching,
        "{label}: {reached} of {} builds read 0.95 on fresh \
         queries, want {reaching}:{report}",
        runs.len()
    );
    assert!(
        median < 0.01,
        "{label}: the sample overstates fresh queries by \
         {median:+.4} at the median:{report}"
    );
}

#[pg_test]
fn native_calib_seed_mixture_768_cosine_reaches_the_target_on_fresh_queries()
 {
    let seeds: Vec<u32> = (1..=10).collect();
    let runs = calib_seed_runs("mixture_768_cosine", &seeds);
    calib_assert_seed_sweep("mixture 768-d cosine", &runs, 9);
}

#[pg_test]
fn native_calib_seed_unnormalised_128_l2_reaches_the_target_on_fresh_queries()
 {
    let seeds: Vec<u32> = (1..=5).collect();
    let runs = calib_seed_runs("unnormalised_128_l2", &seeds);
    calib_assert_seed_sweep("unnormalised 128-d L2", &runs, 4);
}

/// `cubelet.recalibrate(index)`: the probe counts before and now,
/// the recall and whether it is the target.
fn recalibrated(
    index: &str
) -> (Option<i32>, Option<i32>, Option<f32>, Option<bool>) {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.recalibrate($1::REGCLASS)
                "#,
                None,
                &[index.into()],
            )
            .expect("recalibrate")
            .next()
            .expect("one row");

        (
            row.get_by_name("old_nprobe").unwrap(),
            row.get_by_name("nprobe").unwrap(),
            row.get_by_name("recall").unwrap(),
            row.get_by_name("reached").unwrap(),
        )
    })
}

/// A new `target_recall` holds without a REINDEX: scans at once
/// probe the lists it takes, their recall is what was measured, and
/// the lists, the pool and the drift count stay.
#[pg_test]
fn recalibrate_finds_the_probe_count_a_new_target_takes() {
    let n = 8_000;
    let table = "recal_target";
    let vectors = calib_uniform(0x4EC, n + 1_000, 16);
    let queries = calib_uniform(0x4ED, 100, 16);
    rq_table(table, 16, "");
    rq_load(table, 1, &vectors[..n], None);
    let index =
        rq_index(table, RQ_L2, "", "seed = 5, target_recall = 0.6");
    let built = calib_of(&index);
    rq_load(table, n as i64 + 1, &vectors[n..], None);
    let drift = drift_of(&index);
    // This backend's cached copy is to go.
    calib_scan_stats(table, "", &queries[0]);

    let set = |target: f64| {
        Spi::run(&format_sql(
            "ALTER INDEX %I SET (target_recall = %L)",
            &[&index, &target],
        ))
        .expect("alter index");
    };
    set(0.95);
    let (old, now, recall, reached) = recalibrated(&index);
    let more = now.expect("a probe count");
    assert_eq!((old, reached), (built.nprobe, Some(true)));
    assert!(more > old.unwrap() + 2, "{old:?}, then {more}");
    assert!(recall.unwrap() >= 0.95, "{recall:?}");
    let row = calib_of(&index);
    assert_eq!(
        (row.nprobe, row.calib_recall, row.target_recall),
        (now, recall, Some(0.95))
    );
    assert_eq!(row.calib_samples, 300);
    assert_eq!(row.pool, built.pool);
    assert_eq!(drift_of(&index), drift);

    let (probed, _) = calib_scan_stats(table, "", &queries[0]);
    assert_eq!(probed, more, "the next scan");
    let literals = calib_literals(&queries);
    let exact = rq_exact(table, RQ_L2, "", &literals, 10);
    let found = rq_via_index(table, RQ_L2, "", &literals, 10);
    let got = pooled_recall(&exact, &found);
    assert!(got >= 0.95 - CALIB_TOLERANCE, "recall {got}");

    // And down again.
    set(0.6);
    let (old, less, ..) = recalibrated(&index);
    assert_eq!(old, Some(more));
    assert!(less.unwrap() < more, "{more}, then {less:?}");
}

/// The count is measured with the lists there are, and stored for
/// those the build trained: once VACUUM has split some, a scan
/// probes what was measured, or a list or two more.
#[pg_test]
fn recalibrate_counts_the_lists_vacuum_split() {
    let table = "recal_split";
    let vectors = calib_uniform(0x4EE, 12_000, 16);
    rq_table(table, 16, "");
    rq_load(table, 1, &vectors[..2_000], None);
    let index = rq_index(table, RQ_L2, "", "seed = 5");
    rq_load(table, 2_001, &vectors[2_000..], None);
    vacuum_pass(&index, table, true);
    let meta = index_meta(&index);
    assert!(meta.n_lists > meta.built_lists, "no list was split");

    let (_, now, recall, reached) = recalibrated(&index);
    let now = now.expect("a probe count");
    assert_eq!(reached, Some(true));
    assert!(recall.unwrap() >= 0.95, "{recall:?}");
    let needed = {
        use crate::engine::{
            buffer::OpenIndex, heap::OpenTable, recalibrate::measure,
        };
        let oid = am_format_oid(&index);
        let heap = OpenTable::of_index_if_free(oid).expect("free");
        let open = OpenIndex::open_if_free(oid).expect("free");
        // This test's own snapshot is older than the rows.
        crate::pg::with_latest_snapshot(|| {
            measure(
                open.index(),
                heap.heap(),
                &index_meta(&index),
                0.95,
                None,
            )
        })
        .expect("measured")
        .found
        .nprobe as i32
    };
    assert!(
        (needed..=needed + 2).contains(&now),
        "{needed} lists needed, {now} probed"
    );
    let row = calib_of(&index);
    assert_eq!(row.nprobe, Some(now));
    assert!(row.calib_nprobe.unwrap() < now, "{row:?}");
    assert_eq!(index_meta(&index).n_lists, meta.n_lists);
    let (probed, _) = calib_scan_stats(table, "", &vectors[0]);
    assert_eq!(probed, now);
    // Another is of the same lists and rows.
    assert_eq!(
        recalibrated(&index),
        (Some(now), Some(now), recall, reached)
    );
}

/// It measures on `calibration_queries` where set, and says so when
/// it cannot.
#[pg_test]
fn recalibrate_draws_the_calibration_queries() {
    let table = "recal_queries";
    rq_table(table, 16, "");
    rq_load(table, 1, &calib_uniform(0x4EF, 4_000, 16), None);
    let index = rq_index(table, RQ_L2, "", "seed = 5");
    rq_table("recal_q", 16, "");
    rq_load("recal_q", 1, &calib_uniform(0x4F0, 120, 16), None);
    let source = || {
        Spi::get_two_with_args::<String, i32>(
            r#"
                SELECT
                    queries_source,
                    queries_count
                FROM cubelet.index_calibration($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        )
        .expect("index_calibration")
    };
    Spi::run(&format_sql(
        "ALTER INDEX %I SET (calibration_queries = 'public.recal_q')",
        &[&index],
    ))
    .expect("alter index");
    recalibrated(&index);
    assert_eq!(source(), (Some("table".into()), Some(120)));

    Spi::run("DROP TABLE recal_q").expect("drop the queries");
    let (_, warnings) = capture_warnings(|| recalibrated(&index));
    assert!(
        warnings.iter().any(|w| {
            w.contains("calibrating on table rows instead")
        }),
        "{warnings:?}"
    );
    assert_eq!(source(), (Some("fallback".into()), Some(0)));
}

/// A flat index has no probe count, and one of few rows keeps its
/// own; neither is an error, for a loop over every index.
#[pg_test]
fn recalibrate_leaves_what_it_cannot_measure() {
    calib_clustered_table("recal_flat", 16, 300, 0xF1);
    let flat = rq_index("recal_flat", RQ_L2, "", "seed = 1");
    let (got, notices) = capture_notices(|| recalibrated(&flat));
    assert_eq!(got, (None, None, None, None));
    assert!(
        notices.iter().any(|n| n.contains("it is flat")),
        "{notices:?}"
    );

    calib_clustered_table("recal_tiny", 16, 400, 0xF2);
    let tiny = rq_index(
        "recal_tiny",
        RQ_L2,
        "",
        "seed = 1, small_n_threshold = 100",
    );
    let before = calib_of(&tiny);
    let (got, notices) = capture_notices(|| recalibrated(&tiny));
    assert_eq!(got, (before.nprobe, before.nprobe, None, None));
    assert!(
        notices.iter().any(|n| n.contains("about 400 live rows")),
        "{notices:?}"
    );
    assert_eq!(calib_of(&tiny), before);
}

/// It writes the metapage, which a standby and a read-only
/// transaction must not.
#[pg_test]
fn recalibrate_refuses_a_read_only_transaction() {
    calib_clustered_table("recal_ro", 16, 1_500, 0xF3);
    let index = rq_index("recal_ro", RQ_L2, "", "seed = 1");
    Spi::run("SET TRANSACTION READ ONLY").expect("read only");
    let error = error_of(|| {
        recalibrated(&index);
    });
    assert_sql_error(&error, "25006", &["cubelet.recalibrate()"]);
}

/// An index built flat scans with a count that grows with its lists
/// until a rebuild calibrates it: a measured one would stay behind
/// as VACUUM splits more.
#[pg_test]
fn recalibrate_leaves_an_index_built_flat() {
    let table = "recal_grown";
    let vectors = calib_uniform(0x4F4, 6_000, 16);
    rq_table(table, 16, "");
    let index = rq_index(table, RQ_L2, "", "seed = 5");
    rq_load(table, 1, &vectors[..2_000], None);
    vacuum_pass(&index, table, true);
    let before = index_meta(&index);
    assert!(before.n_lists > 1, "no list was split");

    let (got, notices) = capture_notices(|| recalibrated(&index));
    let kept = Some(before.default_nprobe() as i32);
    assert_eq!(got, (kept, kept, None, None));
    assert!(
        notices.iter().any(|n| n.contains("only a rebuild")),
        "{notices:?}"
    );
    rq_load(table, 2_001, &vectors[2_000..], None);
    vacuum_pass(&index, table, true);
    let after = index_meta(&index);
    assert!(after.default_nprobe() > before.default_nprobe());
}

/// Rows deleted and not swept are in the lists and no neighbours: a
/// count measured on the few left would serve the next load.
#[pg_test]
fn recalibrate_needs_live_rows() {
    let table = "recal_gone";
    rq_table(table, 16, "");
    rq_load(table, 1, &calib_uniform(0x4F5, 4_000, 16), None);
    rq_table("recal_gone_q", 16, "");
    rq_load("recal_gone_q", 1, &calib_uniform(0x4F6, 100, 16), None);
    let index = rq_index(
        table,
        RQ_L2,
        "",
        "seed = 5, calibration_queries = 'public.recal_gone_q'",
    );
    let built = calib_of(&index);
    Spi::run("DELETE FROM recal_gone WHERE id > 200")
        .expect("delete");

    let (got, notices) = capture_notices(|| recalibrated(&index));
    assert_eq!(got, (built.nprobe, built.nprobe, None, None));
    assert!(
        notices.iter().any(|n| n.contains("live rows")),
        "{notices:?}"
    );
    assert_eq!(calib_of(&index), built);
}

/// A target the pool cannot reach is stored and said as missed.
#[pg_test]
fn recalibrate_says_when_the_target_is_out_of_reach() {
    let table = "recal_missed";
    let vectors = calib_uniform(0x4F7, 6_000, 64);
    rq_table(table, 64, "");
    rq_load(table, 1, &vectors[..4_000], None);
    let index = rq_index(
        table,
        RQ_L2,
        "",
        "seed = 5, rescore_multiplier = 1, target_recall = 0.999",
    );
    let (.., reached) = recalibrated(&index);
    assert_eq!(reached, Some(false));
    assert_eq!(calib_of(&index).calib_reached, Some(false));

    schedule_at(&index, "1");
    rq_load(table, 4_001, &vectors[4_000..], None);
    let (_, logged) =
        capture_level(pg_sys::LOG, crate::maintain::run_round);
    assert!(
        logged
            .iter()
            .any(|l| l.contains("short of its target_recall")),
        "{logged:?}"
    );
}

/// Past 256 lists the truth is a search of some, not of all: the
/// count found with it still holds against the exact neighbours.
#[pg_test]
fn recalibrate_measures_an_index_of_many_lists() {
    let table = "recal_many";
    let data = calib_clustered_table(table, 16, 12_000, 0x4F8);
    let index = rq_index(
        table,
        RQ_L2,
        "",
        "seed = 5, n_lists = 600, target_recall = 0.6",
    );
    Spi::run(&format_sql(
        "ALTER INDEX %I SET (target_recall = 0.95)",
        &[&index],
    ))
    .expect("alter index");
    let (old, now, _, reached) = recalibrated(&index);
    assert!(index_meta(&index).n_lists > 512);
    assert_eq!(reached, Some(true));
    assert!(now > old, "{old:?}, then {now:?}");

    let literals = calib_literals(&data.queries);
    let exact = rq_exact(table, RQ_L2, "", &literals, 10);
    let found = rq_via_index(table, RQ_L2, "", &literals, 10);
    let got = pooled_recall(&exact, &found);
    assert!(got >= 0.95 - CALIB_TOLERANCE, "recall {got}");
}

fn schedule_at(
    index: &str,
    threshold: &str,
) {
    Spi::run_with_args(
        r#"
            SELECT cubelet.schedule_maintenance($1::REGCLASS,
                $2::DOUBLE PRECISION)
        "#,
        &[index.into(), threshold.into()],
    )
    .expect("schedule");
}

/// The maintenance worker measures the count anew once a fifth of
/// the rows are new, and only then; not at a threshold of infinity.
#[pg_test]
fn a_round_recalibrates_after_a_fifth_of_new_rows() {
    let table = "recal_round";
    let vectors = calib_uniform(0x4F1, 6_500, 16);
    rq_table(table, 16, "");
    rq_load(table, 1, &vectors[..4_000], None);
    let index =
        rq_index(table, RQ_L2, "", "seed = 5, target_recall = 0.6");
    let built = calib_of(&index);
    schedule_at(&index, "infinity");
    Spi::run(&format_sql(
        "ALTER INDEX %I SET (target_recall = 0.95)",
        &[&index],
    ))
    .expect("alter index");
    // 1,000 of 5,000 rows are a fifth.
    rq_load(table, 4_001, &vectors[4_000..4_900], None);
    assert_eq!(crate::maintain::run_round(), 0);
    schedule_at(&index, "1");
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(calib_of(&index), built, "900 rows are no fifth");
    rq_load(table, 4_901, &vectors[4_900..5_000], None);
    schedule_at(&index, "infinity");
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(calib_of(&index), built, "infinity");

    schedule_at(&index, "1");
    let (_, logged) =
        capture_level(pg_sys::LOG, crate::maintain::run_round);
    let first = calib_of(&index);
    assert_eq!(first.target_recall, Some(0.95));
    assert!(first.nprobe > built.nprobe, "{first:?}");
    assert!(
        logged.iter().any(|l| l.contains("lists by default")),
        "{logged:?}"
    );
    assert_eq!(
        schedule_column(&index, "calibrated_records").as_deref(),
        Some("5000")
    );

    let generation = || index_meta(&index).generation;
    let then = generation();
    rq_load(table, 5_001, &vectors[5_000..6_200], None);
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(generation(), then, "1,200 of 6,200 are no fifth");
    rq_load(table, 6_201, &vectors[6_200..], None);
    assert_eq!(crate::maintain::run_round(), 0);
    assert_ne!(generation(), then, "1,500 of 6,500 are");
}

/// A round's time is spent on calibrations too, and one due for a
/// rebuild, which calibrates, is not measured before it.
#[pg_test]
fn a_calibration_waits_its_turn_and_not_before_a_rebuild() {
    use crate::maintain::TEST_TESTS_PER_ROUND;

    let table = "recal_turn";
    let vectors = calib_uniform(0x4F9, 6_000, 16);
    rq_table(table, 16, "");
    rq_load(table, 1, &vectors[..4_000], None);
    let index = rq_index(table, RQ_L2, "", "seed = 5");
    schedule_at(&index, "1");
    rq_load(table, 4_001, &vectors[4_000..], None);
    let generation = || index_meta(&index).generation;
    let then = generation();

    TEST_TESTS_PER_ROUND.set(Some(std::time::Duration::ZERO));
    crate::maintain::run_round();
    TEST_TESTS_PER_ROUND.set(None);
    assert_eq!(generation(), then, "no time left");
    assert_eq!(schedule_column(&index, "calibrated_inserted"), None);

    owe(&index);
    let due = Spi::get_one_with_args::<bool>(
        "SELECT cubelet._settle_debt($1::REGCLASS, FALSE)",
        &[index.as_str().into()],
    );
    assert_eq!(due, Ok(Some(true)));
    assert_eq!(generation(), then, "a rebuild is due");

    Spi::run(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                debt = 0
        "#,
    )
    .expect("forgive the debt");
    crate::maintain::run_round();
    assert_ne!(generation(), then, "its turn");
}

/// The worker measures on `calibration_queries` it can read. A
/// view's it does not: the index keeps its count, as rows of the
/// table would measure another, and that is said once.
#[pg_test]
fn a_round_calibrates_on_the_queries_or_not_at_all() {
    let table = "recal_view";
    let vectors = calib_uniform(0x4F2, 7_000, 16);
    rq_table(table, 16, "");
    rq_load(table, 1, &vectors[..4_000], None);
    rq_table("recal_vq", 16, "");
    rq_load("recal_vq", 1, &calib_uniform(0x4F3, 100, 16), None);
    let index = rq_index(
        table,
        RQ_L2,
        "",
        "seed = 5, calibration_queries = 'public.recal_vq'",
    );
    schedule_at(&index, "1");
    let generation = || index_meta(&index).generation;
    let built = generation();
    rq_load(table, 4_001, &vectors[4_000..5_100], None);
    crate::maintain::run_round();
    assert_ne!(generation(), built, "on the table's queries");
    assert_eq!(
        Spi::get_two_with_args::<String, i32>(
            r#"
                SELECT
                    queries_source,
                    queries_count
                FROM cubelet.index_calibration($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        ),
        Ok((Some("table".into()), Some(100)))
    );

    Spi::run(
        r#"
            CREATE VIEW recal_view_q AS
            SELECT embedding
            FROM recal_vq
        "#,
    )
    .expect("create view");
    Spi::run(&format_sql(
        "ALTER INDEX %I SET (calibration_queries = \
         'public.recal_view_q')",
        &[&index],
    ))
    .expect("alter index");
    rq_load(table, 5_101, &vectors[5_100..], None);
    let before = calib_of(&index);
    let kept = |warnings: Vec<String>| {
        warnings.iter().any(|w| w.contains("keeps its probe count"))
    };
    let (_, first) = capture_warnings(crate::maintain::run_round);
    assert!(kept(first), "said");
    let (_, again) = capture_warnings(crate::maintain::run_round);
    assert!(!kept(again), "and not each round");
    assert_eq!(calib_of(&index), before);
}
