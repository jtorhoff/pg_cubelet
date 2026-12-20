// ---- C7 parbuild: cubelet.build_parallelism
// (engine::kmeans/engine::build) ----

#[pg_test]
fn build_parallelism_guc_defaults_to_auto() {
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.build_parallelism")
            .expect("SHOW cubelet.build_parallelism"),
        Some("-1".to_string()),
        "the compiled-in boot value is the auto sentinel — \
         options::build_parallelism resolves -1 to half the cores \
         lazily, it never writes a resolved value back into the GUC"
    );
}

#[pg_test]
fn auto_build_parallelism_is_half_the_cores() {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    Spi::run("SET cubelet.build_parallelism = -1").expect("set auto");
    assert_eq!(
        crate::engine::options::build_parallelism(),
        cores / 2
    );
}

#[pg_test]
fn build_parallelism_guc_rejects_out_of_range_values() {
    for bad in ["-2", "1025"] {
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format_sql(
                "SET cubelet.build_parallelism = %L",
                &[&bad],
            ))
            .expect("should raise ERROR");
            Ok(())
        })
        .catch_others(|caught| Err(error_message(caught)))
        .execute();
        let message = outcome.expect_err(&format!(
            "build_parallelism = {bad} must be rejected"
        ));
        assert!(
            message.contains("out of range")
                || message.contains("outside the valid range"),
            "message = {message}"
        );
    }
}

/// Builds under `cubelet.build_parallelism` 0, 2 and 4 (same seed,
/// same heap, `DROP INDEX` + rebuild so TIDs can't differ) must give
/// byte-identical pages. Compares contents past the 24-byte page
/// header: `pd_lsn`/`pd_checksum` differ between builds.
#[pg_test]
fn am_build_parallelism_is_byte_identical_to_serial() {
    install_am_opclasses();
    let table = "am_parbuild_determinism";
    let dim = 48;
    let n = 12_000;
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    );
    let vectors = deterministic_clustered_vectors(4242, n, dim, 37);
    bulk_insert_vectors(table, &vectors);
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");

    let blocks = |index: &str| -> i64 {
        Spi::get_one_with_args::<i64>(
            "SELECT pg_relation_size($1::REGCLASS) / 8192",
            &[index.into()],
        )
        .expect("size query")
        .expect("not null")
    };
    let content_digest = |index: &str, nblocks: i64| -> String {
        Spi::get_one_with_args::<String>(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                    $1, b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(0, $2 - 1) AS b
            "#,
            &[index.into(), nblocks.into()],
        )
        .expect("digest query")
        .expect("digest NOT NULL")
    };

    let index = format!("{table}_idx");
    // n_lists pinned (not left auto) so every build below
    // clusters into the exact same number of lists regardless of
    // parallelism — n_lists's own default is a pure function of
    // row count anyway, but pinning it keeps this test's intent
    // (parallelism is the ONLY variable across builds) explicit.
    let create_index_sql = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 909, \
         n_lists = 41)",
        &[&index, &table],
    );

    let mut digests = Vec::new();
    // `1` included: one scoped worker thread is its own code path
    // (the parallel harness with a single chunk owner, distinct
    // from `0`'s serial fallback that never spawns at all) and
    // must land byte-identical too.
    for (i, parallelism) in [0, 1, 2, 4].into_iter().enumerate() {
        Spi::run(&format_sql(
            "SET cubelet.build_parallelism = %L",
            &[&parallelism],
        ))
        .expect("set build_parallelism");
        if i > 0 {
            Spi::run(&format_sql("DROP INDEX %I", &[&index]))
                .expect("drop index for rebuild");
        }
        Spi::run(&create_index_sql).expect("build index");
        let nblocks = blocks(&index);
        digests.push((
            parallelism,
            nblocks,
            content_digest(&index, nblocks),
        ));
    }
    Spi::run("RESET cubelet.build_parallelism")
        .expect("restore default");

    let (_, serial_blocks, serial_digest) = &digests[0];

    for (parallelism, nblocks, digest) in &digests[1..] {
        assert_eq!(
            nblocks, serial_blocks,
            "build_parallelism={parallelism} laid out a different \
             page count than serial"
        );
        assert_eq!(
            digest, serial_digest,
            "build_parallelism={parallelism} must produce \
             byte-identical index pages to the serial \
             (build_parallelism=0) build of the same (seed, data)"
        );
    }
}

/// A k-means sample that `cubelet.build_work_mem` holds a batch of
/// at a time trains the same centroids at any `build_parallelism`,
/// so the pages are the same too.
#[pg_test]
fn a_sample_in_batches_does_not_depend_on_the_parallelism() {
    install_am_opclasses();
    let table = "am_parbuild_small_mem";
    // More rows than 1 MB holds even as E3M4.
    stream_table(table, 32, 20_000);
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    Spi::run("SET cubelet.build_work_mem = '1MB'")
        .expect("set memory");
    let mut digests = Vec::new();
    for parallelism in [0, 1, 2, 4] {
        Spi::run(&format_sql(
            "SET cubelet.build_parallelism = %L",
            &[&parallelism],
        ))
        .expect("set build_parallelism");
        let index = format!("{table}_idx");
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100, \
                 seed = 909)",
                &[&index, &table],
            ))
            .expect("create index");
        });
        for said in ["in batches of", "held as E3M4"] {
            assert!(
                reports.iter().any(|r| r.message.contains(said)),
                "premise, a sample in batches as E3M4: {said}"
            );
        }
        digests.push(index_digest(&index));
        Spi::run(&format_sql("DROP INDEX %I", &[&index]))
            .expect("drop");
    }
    Spi::run("RESET cubelet.build_parallelism").expect("reset");
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
    assert!(digests.windows(2).all(|w| w[0] == w[1]), "{digests:?}");
}

/// The parallel build must also be correct: the recall bar of
/// `am_build_and_scan_recall_smoke`, at an explicit
/// `build_parallelism = 4` so the parallel path runs on any core
/// count.
#[pg_test]
fn am_parallel_build_recall_smoke() {
    install_am_opclasses();
    let table = "am_parbuild_recall_smoke";
    let dim = 64;
    let n = 10_000;

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    );
    let vectors = deterministic_clustered_vectors(4343, n, dim, 20);
    bulk_insert_vectors(table, &vectors);

    Spi::run("SET cubelet.build_parallelism = 4")
        .expect("force parallel build");
    // See `am_build_and_scan_recall_smoke`: tight clusters
    // need a large pool.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (seed = 43, rescore_multiplier = 10)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");
    Spi::run("RESET cubelet.build_parallelism")
        .expect("restore default");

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
