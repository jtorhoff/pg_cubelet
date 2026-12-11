// ---- C7 parbuild: cubelet.build_parallelism
// (engine::kmeans/engine::build) ----

#[pg_test]
fn build_parallelism_guc_defaults_to_auto() {
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.build_parallelism")
            .expect("SHOW cubelet.build_parallelism"),
        Some("-1".to_string()),
        "the compiled-in boot value is the auto sentinel — \
         options::build_parallelism resolves -1 to min(8, cores/2) \
         lazily, it never writes a resolved value back into the GUC"
    );
}

#[pg_test]
fn build_parallelism_guc_rejects_out_of_range_values() {
    for bad in ["-2", "1025"] {
        let outcome: Result<(), String> = PgTryBuilder::new(|| {
            Spi::run(&format!(
                "SET cubelet.build_parallelism = {bad}"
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

/// **THE determinism proof for `cubelet.build_parallelism`
/// (parbuild spec).** The SAME heap data — one table, `DROP
/// INDEX` + rebuild in place so heap TIDs can never be a source
/// of difference — indexed three times under the SAME seed but
/// different `cubelet.build_parallelism` settings (`0` = serial
/// fallback, `2`, `4`), must produce BYTE-IDENTICAL index pages:
/// `engine::kmeans`'s chunked reduction and `engine::build`'s
/// parallel row-assignment pass are both required to be invariant
/// under worker count (their own rustdocs). Compares every page's
/// CONTENT — bytes 25.. in 1-indexed `substring` terms, i.e.
/// skipping the standard 24-byte Postgres page header — rather
/// than the raw page: `pd_lsn`/`pd_checksum` legitimately differ
/// between separate `CREATE INDEX` WAL sequences even when the
/// indexed content itself is identical (the same offset-24
/// convention `am_local_bad_k_bits_reloption_errors`'s neighbor
/// test uses elsewhere in this file), so comparing raw header
/// bytes would manufacture a false failure.
#[pg_test]
fn am_local_build_parallelism_is_byte_identical_to_serial() {
    install_am_opclasses();
    let table = "am_parbuild_determinism";
    let dim = 48;
    let n = 12_000;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(4242, n, dim, 37);
    bulk_insert_vectors(table, &vectors);
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");

    let blocks = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            "SELECT pg_relation_size('{index}') / 8192"
        ))
        .expect("size query")
        .expect("not null")
    };
    let content_digest = |index: &str, nblocks: i64| -> String {
        Spi::get_one::<String>(&format!(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                    '{index}', b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(0, {nblocks} - 1) AS b
            "#
        ))
        .expect("digest query")
        .expect("digest NOT NULL")
    };

    let index = format!("{table}_idx");
    // n_lists pinned (not left auto) so every build below
    // clusters into the exact same number of lists regardless of
    // parallelism — n_lists's own default is a pure function of
    // row count anyway, but pinning it keeps this test's intent
    // (parallelism is the ONLY variable across builds) explicit.
    let create_index_sql = format!(
        "CREATE INDEX {index} ON {table} USING cubelet (embedding \
         vector_l2_ops) WITH (mode = 'local', small_n_threshold = \
         100, seed = 909, n_lists = 41)"
    );

    let mut digests = Vec::new();
    // `1` included: one scoped worker thread is its own code path
    // (the parallel harness with a single chunk owner, distinct
    // from `0`'s serial fallback that never spawns at all) and
    // must land byte-identical too.
    for (i, parallelism) in [0, 1, 2, 4].into_iter().enumerate() {
        Spi::run(&format!(
            "SET cubelet.build_parallelism = {parallelism}"
        ))
        .expect("set build_parallelism");
        if i > 0 {
            Spi::run(&format!("DROP INDEX {index}"))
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

/// Cheaper companion to the byte-identical-pages proof above: the
/// parallel build must still be a CORRECT index, not merely a
/// deterministic one — same recall bar as
/// `am_local_build_and_scan_recall_smoke`, built at
/// `cubelet.build_parallelism = 4` explicitly (rather than
/// whatever this machine's `auto` resolves to) so the
/// parallel code path is what's actually under test regardless of
/// core count.
#[pg_test]
fn am_local_parallel_build_recall_smoke() {
    install_am_opclasses();
    let table = "am_parbuild_recall_smoke";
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
    let vectors = deterministic_clustered_vectors(4343, n, dim, 20);
    bulk_insert_vectors(table, &vectors);

    Spi::run("SET cubelet.build_parallelism = 4")
        .expect("force parallel build");
    // See `am_local_build_and_scan_recall_smoke`: tight clusters
    // need the 0.9.0 pool.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', seed = 43, \
         rescore_multiplier = 10)"
    ))
    .expect("create local pg_cubelet index");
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
