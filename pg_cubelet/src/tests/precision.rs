// ---- precision: what the build holds each row as ----

/// `table (id, embedding vector(dim))` of `n` clustered unit
/// vectors.
fn unit_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    run_sql(&format!(
        "CREATE TABLE {table} (id BIGINT PRIMARY KEY, \
         embedding VECTOR({dim}))"
    ));
    let rows: Vec<Vec<f32>> =
        deterministic_clustered_vectors(29, n, dim, 8)
            .into_iter()
            .map(|v| {
                let norm =
                    v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / norm).collect()
            })
            .collect();
    bulk_insert_vectors(table, &rows);
}

/// The md5 of `index`'s pages past block 0 (its metapage, which
/// holds the precision and the calibration), past each page header.
fn pages_digest(index: &str) -> String {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    Spi::get_one::<String>(&format!(
        r#"
            SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                '{index}', b::INTEGER), 25), '' ORDER BY b))
            FROM GENERATE_SERIES(
                1, pg_relation_size('{index}') / 8192 - 1
            ) AS b
        "#
    ))
    .expect("digest query")
    .expect("digest not NULL")
}

/// Each precision's magic tag in the metapage, and its name in
/// `cubelet.index_calibration`; none given is `f32`.
#[pg_test]
fn precision_is_stored_in_the_metapage() {
    install_am_opclasses();
    unit_table("precision_tag", 16, 600);
    for (with, tag) in [
        ("", 0x32u8),
        ("WITH (precision = f32)", 0x32),
        ("WITH (precision = f16)", 0x16),
        ("WITH (precision = f8unit)", 0x08),
    ] {
        run_sql(&format!(
            "CREATE INDEX precision_tag_idx ON precision_tag USING \
             cubelet (embedding vector_cosine_ops) {with}"
        ));
        assert_eq!(
            index_meta("precision_tag_idx")
                .precision
                .map(|p| p.tag()),
            Some(tag),
            "{with}"
        );
        let shown = Spi::get_one::<String>(
            "SELECT build_precision FROM \
             cubelet.index_calibration('precision_tag_idx')",
        )
        .expect("index_calibration");
        let want = crate::engine::options::Precision::from_tag(tag)
            .map(|p| p.to_string());
        assert_eq!(shown, want, "{with}");
        run_sql("DROP INDEX precision_tag_idx");
    }
}

#[pg_test]
fn precision_refuses_a_value_it_does_not_know() {
    install_am_opclasses();
    unit_table("precision_bad", 4, 10);
    let error = sql_error(
        "CREATE INDEX ON precision_bad USING cubelet \
         (embedding vector_cosine_ops) WITH (precision = f64)",
    );
    assert_sql_error(&error, "22023", &["precision"]);
}

/// f8unit holds [-1, 1]: a component past it, beyond a normalized
/// vector's rounding, is refused naming the row, not clipped, at the
/// build and at an insert (a rebuild would refuse the row then).
#[pg_test]
fn an_f8_build_refuses_a_component_outside_the_unit_range() {
    install_am_opclasses();
    unit_table("precision_range", 4, 20);
    // A unit vector's rounding past 1 is held.
    run_sql(
        "INSERT INTO precision_range VALUES \
         (100, '[1.000001, 0, 0, 0]'), (101, '[-1, 0, 0, 0]')",
    );
    run_sql(
        "CREATE INDEX precision_range_ok ON precision_range USING \
         cubelet (embedding vector_l2_ops) WITH (precision = f8unit)",
    );
    // Flat (20 rows) and clustered alike refuse the insert.
    for with in ["", ", small_n_threshold = 10"] {
        run_sql(&format!(
            "DROP INDEX IF EXISTS precision_range_ok; \
             CREATE INDEX precision_range_ok ON precision_range \
             USING cubelet (embedding vector_l2_ops) WITH \
             (precision = f8unit{with})"
        ));
        let error = sql_error(
            "INSERT INTO precision_range VALUES \
             (102, '[0, 1.5, 0, 0]')",
        );
        assert_sql_error(
            &error,
            "22003",
            &["the inserted vector", "component 2 = 1.5", "f8unit"],
        );
        assert_sql_hint(&error, "l2_normalize");
        assert_sql_hint(&error, "SET (precision = f16)");
        // Inside [-1, 1] but no unit vector: its few codes would
        // be noise.
        let error = sql_error(
            "INSERT INTO precision_range VALUES \
             (102, '[0.5, 0, 0, 0]')",
        );
        assert_sql_error(
            &error,
            "22003",
            &["norm 0.500000, not the unit length", "f8unit"],
        );
    }
    // A row already there is refused by the build.
    run_sql(
        "DROP INDEX precision_range_ok; \
         INSERT INTO precision_range VALUES (102, '[0, 1.5, 0, 0]')",
    );
    let error = sql_error(
        "CREATE INDEX precision_range_ok ON precision_range USING \
         cubelet (embedding vector_l2_ops) WITH (precision = f8unit)",
    );
    assert_sql_error(
        &error,
        "22003",
        &["heap tuple", "component 2 = 1.5", "precision = f8unit"],
    );
    // The failed CREATE took the index with it: the hint creates
    // it again, f16.
    assert_sql_hint(
        &error,
        "CREATE INDEX precision_range_ok ON public.precision_range \
         USING cubelet (embedding public.vector_l2_ops) WITH \
         (\"precision\"=f16)",
    );
    let hint = error.hint.as_deref().unwrap_or_default();
    assert!(!hint.contains("ALTER INDEX"), "{error:?}");
    // f16 holds it.
    run_sql(
        "CREATE INDEX precision_range_ok ON precision_range USING \
         cubelet (embedding vector_l2_ops) WITH (precision = f16)",
    );
    // A REINDEX keeps the index: the hint alters it.
    run_sql(
        "ALTER INDEX precision_range_ok SET (precision = f8unit)",
    );
    let error = sql_error("REINDEX INDEX precision_range_ok");
    assert_sql_error(&error, "22003", &["component 2 = 1.5"]);
    assert_sql_hint(
        &error,
        "ALTER INDEX public.precision_range_ok SET (precision = \
         f16); REINDEX INDEX public.precision_range_ok",
    );
}

/// An insert is checked against the precision the index was built
/// with and the reloption, which the next rebuild uses: a narrowed
/// index refuses the row before its REINDEX, a widened one until
/// it, with a HINT naming the REINDEX unless the reloption refuses
/// the row too.
#[pg_test]
fn inserts_check_the_stricter_of_built_and_set_precision() {
    install_am_opclasses();
    unit_table("precision_set", 4, 20);
    let insert = |row: &str| {
        sql_error(&format!(
            "INSERT INTO precision_set VALUES (100, '{row}')"
        ))
    };
    // Flat (20 rows) and clustered alike.
    for with in ["", "small_n_threshold = 10"] {
        let with = if with.is_empty() {
            String::new()
        } else {
            format!("WITH ({with})")
        };
        run_sql(&format!(
            "DROP INDEX IF EXISTS precision_set_idx; \
             CREATE INDEX precision_set_idx ON precision_set \
             USING cubelet (embedding vector_l2_ops) {with}"
        ));
        run_sql(
            "ALTER INDEX precision_set_idx SET (precision = f8unit)",
        );
        let error = insert("[0, 1.5, 0, 0]");
        assert_sql_error(
            &error,
            "22003",
            &["the inserted vector", "precision = f8unit"],
        );
        assert_sql_hint(&error, "SET (precision = f16)");
        // Built f8unit, set f16: a row f16 refuses names it.
        run_sql(
            "REINDEX INDEX precision_set_idx; \
             ALTER INDEX precision_set_idx SET (precision = f16)",
        );
        let error = insert("[0, 7e4, 0, 0]");
        assert_sql_error(&error, "22003", &["precision = f16"]);
        assert_sql_hint(&error, "SET (precision = f32)");
        // One only the built f8unit refuses: the REINDEX lifts it.
        let error = insert("[0, 1.5, 0, 0]");
        assert_sql_error(
            &error,
            "22003",
            &[
                "precision = f8unit",
                "as built (precision = f16 applies at the next \
                 rebuild)",
            ],
        );
        assert_sql_hint(
            &error,
            "REINDEX INDEX public.precision_set_idx",
        );
        let hint = error.hint.as_deref().unwrap_or_default();
        assert!(!hint.contains("SET (precision"), "{error:?}");
        run_sql(
            "REINDEX INDEX precision_set_idx; \
             INSERT INTO precision_set VALUES \
             (100, '[0, 1.5, 0, 0]'); \
             DELETE FROM precision_set WHERE id = 100",
        );
    }
}

/// A precision byte of 0, from a build before the option, is an
/// `f32` index: no row is refused, and `build_precision` is NULL.
/// Any byte no build writes is a corrupt index, at insert too,
/// not an `f32` one that checks nothing.
#[pg_test]
fn a_precision_byte_of_zero_is_from_before_the_option() {
    install_am_opclasses();
    unit_table("precision_zero", 4, 20);
    run_sql(
        "CREATE INDEX precision_zero_idx ON precision_zero USING \
         cubelet (embedding vector_l2_ops) WITH \
         (small_n_threshold = 10)",
    );
    let write = |tag: u8| {
        let oid = Spi::get_one::<pg_sys::Oid>(
            "SELECT 'precision_zero_idx'::REGCLASS::OID",
        )
        .expect("index oid query")
        .expect("index oid not null");
        let open = open_index_oid(oid);
        crate::engine::metapage::test_write_precision(
            open.index(),
            tag,
        );
    };
    write(0);
    assert_eq!(index_meta("precision_zero_idx").precision, None);
    let shown = Spi::get_one::<String>(
        "SELECT build_precision FROM \
         cubelet.index_calibration('precision_zero_idx')",
    )
    .expect("index_calibration");
    assert_eq!(shown, None);
    run_sql(
        "INSERT INTO precision_zero VALUES (100, '[0, 1.5, 0, 0]')",
    );
    write(0x64);
    let error = sql_error(
        "INSERT INTO precision_zero VALUES (101, '[0, 1.5, 0, 0]')",
    );
    assert_sql_error(&error, "XX002", &["unknown precision tag"]);
}

/// f16 holds +-65504: past it a half is infinite, and the row is
/// refused rather than turned into one.
#[pg_test]
fn an_f16_build_refuses_a_component_past_the_half_range() {
    install_am_opclasses();
    unit_table("precision_wide", 4, 20);
    run_sql(
        "INSERT INTO precision_wide VALUES (100, '[65504, 0, 0, 0]')",
    );
    // Flat (20 rows) and clustered alike refuse the insert.
    for with in ["", ", small_n_threshold = 10"] {
        run_sql(&format!(
            "DROP INDEX IF EXISTS precision_wide_idx; \
             CREATE INDEX precision_wide_idx ON precision_wide \
             USING cubelet (embedding vector_l2_ops) WITH \
             (precision = f16{with})"
        ));
        let error = sql_error(
            "INSERT INTO precision_wide VALUES \
             (101, '[0, 0, -1e5, 0]')",
        );
        assert_sql_error(
            &error,
            "22003",
            &["component 3 = -100000", "precision = f16"],
        );
        assert_sql_hint(&error, "SET (precision = f32)");
    }
    run_sql(
        "DROP INDEX precision_wide_idx; \
         INSERT INTO precision_wide VALUES (101, '[0, 0, -1e5, 0]')",
    );
    let error = sql_error(
        "CREATE INDEX precision_wide_idx ON precision_wide USING \
         cubelet (embedding vector_l2_ops) WITH (precision = f16)",
    );
    assert_sql_error(&error, "22003", &["heap tuple"]);
    assert_sql_hint(&error, "WITH (\"precision\"=f32)");
}

/// On a `halfvec` column `f16` holds the column's own halves, as
/// `f32` does, so it writes the same pages. `f8unit` decodes the
/// halves, checks them, holds bytes and calibrates on the table's
/// `halfvec` rows fetched by TID; a non-unit insert is refused.
#[pg_test]
fn precision_on_a_halfvec_column() {
    install_am_opclasses();
    unit_table("precision_half_src", 16, 600);
    run_sql(
        "CREATE TABLE precision_half AS SELECT id, \
         embedding::halfvec(16) AS embedding FROM precision_half_src",
    );
    let build = |precision: &str| {
        run_sql(&format!(
            "CREATE INDEX precision_half_idx ON precision_half USING \
             cubelet (embedding halfvec_l2_ops) WITH \
             (small_n_threshold = 100, seed = 5, precision = \
             {precision})"
        ));
        let digest = pages_digest("precision_half_idx");
        let shown = Spi::get_one::<String>(
            "SELECT build_precision FROM \
             cubelet.index_calibration('precision_half_idx')",
        )
        .expect("index_calibration");
        let reached = Spi::get_one::<bool>(
            "SELECT calib_reached FROM \
             cubelet.index_calibration('precision_half_idx')",
        )
        .expect("index_calibration");
        (digest, shown, reached)
    };
    let f32 = build("f32");
    run_sql("DROP INDEX precision_half_idx");
    let f16 = build("f16");
    run_sql("DROP INDEX precision_half_idx");
    assert_eq!(f16.0, f32.0, "f16 holds the column's halves");
    assert_eq!(f16.1.as_deref(), Some("f16"));
    let f8 = build("f8unit");
    assert_eq!(f8.1.as_deref(), Some("f8unit"));
    assert!(f8.2.is_some(), "f8unit calibrated: {f8:?}");
    let error = sql_error(&format!(
        "INSERT INTO precision_half VALUES (9999, '[2{}]')",
        ", 0".repeat(15)
    ));
    assert_sql_error(&error, "22003", &["precision = f8unit"]);
}

/// A dead version the build still indexes (here the old one of a
/// row this transaction fixed with the HINT's UPDATE; elsewhere one
/// an older snapshot keeps) is clipped, not refused: no scan returns
/// it. Flat and clustered (calibrated) alike; live rows are still
/// refused.
#[pg_test]
fn a_reduced_precision_build_clips_a_dead_row() {
    install_am_opclasses();
    unit_table("precision_dead", 4, 300);
    // A new `id`, so the update is not HOT: the old version is
    // indexed under its own TID.
    run_sql(
        "INSERT INTO precision_dead VALUES (500, '[2, 0, 0, 0]'), \
         (501, '[0, 0, -1e5, 0]'); \
         UPDATE precision_dead SET id = id + 1000, embedding = \
         l2_normalize(embedding) WHERE id IN (500, 501)",
    );
    for (precision, with) in [
        ("f8unit", ""),
        ("f8unit", ", small_n_threshold = 100"),
        ("f16", ""),
        ("f16", ", small_n_threshold = 100"),
    ] {
        run_sql(&format!(
            "CREATE INDEX precision_dead_idx ON precision_dead USING \
             cubelet (embedding vector_l2_ops) WITH (precision = \
             {precision}{with}); \
             DROP INDEX precision_dead_idx"
        ));
    }
    run_sql(
        "INSERT INTO precision_dead VALUES (502, '[2, 0, 0, 0]')",
    );
    let error = sql_error(
        "CREATE INDEX precision_dead_idx ON precision_dead USING \
         cubelet (embedding vector_l2_ops) WITH (precision = f8unit)",
    );
    assert_sql_error(&error, "22003", &["heap tuple"]);
}

/// f16 and f8unit round the build's copy, not the table's: scanned
/// alike (every list, a 100-row pool, the index's plan checked),
/// their recall is no more than 4 hits (0.01) below the f32
/// build's, so rounding alone costs next to nothing. At its own
/// calibrated defaults each build reaches the target; those defaults
/// differ by build, so they are not compared. The rows are spread
/// over the sphere, unclustered: f8unit moves a 32-d row by about
/// 0.013, and in `unit_table`'s tight clusters neighbours are that
/// close, which a 100-row pool does not recover.
#[pg_test]
fn reduced_precision_builds_keep_recall() {
    install_am_opclasses();
    let table = "precision_recall";
    run_sql(&format!(
        "CREATE TABLE {table} (id BIGINT PRIMARY KEY, embedding \
         VECTOR(32))"
    ));
    let mut rng = crate::engine::rng::SplitMix64::new(31);
    let rows: Vec<Vec<f32>> = (0..3_000)
        .map(|_| {
            let v: Vec<f32> =
                (0..32).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.into_iter().map(|x| x / norm).collect()
        })
        .collect();
    bulk_insert_vectors(table, &rows);
    let queries: Vec<i64> = (1..=40).map(|i| i * 61).collect();
    let exact: Vec<Vec<i64>> = queries
        .iter()
        .map(|&q| nearest_by(table, "embedding", "<=>", q, 10, true))
        .collect();
    let mut recalls = Vec::new();
    for precision in ["f32", "f16", "f8unit"] {
        run_sql(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_cosine_ops) WITH (small_n_threshold = \
             100, seed = 7, precision = {precision})"
        ));
        let reached = Spi::get_one::<bool>(&format!(
            "SELECT calib_reached FROM \
             cubelet.index_calibration('{table}_idx')"
        ))
        .expect("index_calibration");
        assert_eq!(reached, Some(true), "{precision}: calibrated");
        run_sql(
            "SET cubelet.scan_fraction = 1.0; \
             SET cubelet.rescore_multiplier = 1",
        );
        let hits: usize = queries
            .iter()
            .zip(&exact)
            .map(|(&q, want)| {
                nearest_by(table, "embedding", "<=>", q, 10, false)
                    .iter()
                    .filter(|id| want.contains(id))
                    .count()
            })
            .sum();
        // The plan `nearest_by` scanned with is the index's, not a
        // sequential scan, whose answers would be exact.
        let plan =
            nearest_plan(table, "embedding", "<=>", 61, 10, false);
        assert!(
            plan.iter().any(|l| l.contains(&format!("{table}_idx"))),
            "{precision}: {plan:?}"
        );
        run_sql(
            "RESET cubelet.scan_fraction; \
             RESET cubelet.rescore_multiplier",
        );
        recalls.push((precision, hits as f64 / 400.0));
        run_sql(&format!("DROP INDEX {table}_idx"));
    }
    // Each read 1.0 on an M-series runner (2026-12-14): the margins
    // absorb the k-means a runner with another distance kernel
    // (AVX-512 or not) trains.
    let full = recalls[0].1;
    assert!(full >= 0.95, "{recalls:?}");
    for &(precision, recall) in &recalls[1..] {
        assert!(recall >= full - 0.01, "{precision}: {recalls:?}");
    }
}

/// A spilled f8unit or f16 build writes the pages a held one does:
/// the file holds the same bytes.
#[pg_test]
fn a_spilled_reduced_precision_build_writes_the_held_pages() {
    install_am_opclasses();
    let table = "precision_spill";
    let dim = 24;
    unit_table(table, dim, 3_000);
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let build = |precision: &str, limit: Option<u64>| {
        crate::engine::build::TEST_BUDGET_LIMIT.set(limit);
        let (_, messages) = capture_level(pg_sys::DEBUG1, || {
            run_sql(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (small_n_threshold = \
                 100, seed = 3, precision = {precision})"
            ));
        });
        crate::engine::build::TEST_BUDGET_LIMIT.set(None);
        let digest = pages_digest(&format!("{table}_idx"));
        run_sql(&format!("DROP INDEX {table}_idx"));
        let spilled = messages
            .iter()
            .any(|m| m.contains("vectors to a temporary file"));
        (digest, spilled)
    };
    for (precision, bytes) in [("f8unit", 1), ("f16", 2)] {
        let row =
            crate::engine::build::held_bytes_per_row(dim, bytes);
        let held = build(precision, None);
        let spilled = build(precision, Some(500 * row));
        assert_eq!(spilled, (held.0, true), "{precision}");
    }
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");
}

/// The budget counts an f8unit build's rows, and its k-means sample,
/// at one byte a component: room for that passes no NOTICE and
/// spills nothing (rows charged at more would spill quietly).
#[pg_test]
fn an_f8_build_counts_a_byte_a_component() {
    install_am_opclasses();
    let table = "precision_budget";
    let (dim, n) = (24, 3_000);
    unit_table(table, dim, n);
    let row = crate::engine::build::held_bytes_per_row(dim, 1);
    let sample = (n * dim) as u64;
    crate::engine::build::TEST_BUDGET_LIMIT
        .set(Some(n as u64 * row + sample + 1_000));
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let (_, reports) = capture_reports(|| {
        run_sql(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, precision = f8unit)"
        ));
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);
    let over: Vec<&str> = reports
        .iter()
        .map(|r| r.message.as_str())
        .filter(|m| {
            m.contains("passed its memory budget")
                || m.contains("vectors to a temporary file")
        })
        .collect();
    assert!(over.is_empty(), "{over:?}");
}

/// A rounded build ranks its calibration on the table's exact rows,
/// fetched by TID: old versions of rows updated in the same
/// transaction, which the build still indexes, are dead there, so
/// they are no sample query, and other rows are drawn in their place;
/// the recall agrees with the f32 build's within a sample's noise,
/// and a NOTICE says how many dead rows were left out. With nearly
/// every version dead it does not calibrate and says why, where the
/// f32 build, which reads its own copy, does.
#[pg_test]
fn an_f8unit_build_calibrates_on_the_tables_rows() {
    install_am_opclasses();
    // Samples, recall and NOTICE text and hints; `index`: the name
    // as created and as found (qualified where needed).
    let calibrated = |table: &str,
                      (index, found): (&str, &str),
                      precision: &str| {
        let (_, reports) = capture_reports(|| {
            run_sql(&format!(
                "CREATE INDEX {index} ON {table} USING cubelet \
                 (embedding vector_cosine_ops) WITH \
                 (small_n_threshold = 100, seed = 5, precision = \
                 {precision})"
            ))
        });
        let (samples, recall) = Spi::get_two::<i32, f32>(&format!(
            "SELECT calib_samples, calib_recall FROM \
             cubelet.index_calibration('{found}')"
        ))
        .expect("index_calibration");
        run_sql(&format!("DROP INDEX {found}"));
        let notices: Vec<String> = reports
            .into_iter()
            .filter(|r| r.elevel == pg_sys::NOTICE as i32)
            .map(|r| format!("{} HINT: {}", r.message, r.hint))
            .collect();
        (samples.unwrap_or(0), recall, notices)
    };
    let table = "precision_calib";
    unit_table(table, 32, 3_000);
    // A new `id`, so no update is HOT: each old version indexed.
    run_sql(&format!(
        "UPDATE {table} SET id = id + 1000000 WHERE id % 10 < 4"
    ));
    let index = ("precision_calib_idx", "precision_calib_idx");
    let (samples, recall, notices) =
        calibrated(table, index, "f8unit");
    let (all, full, f32_notices) = calibrated(table, index, "f32");
    assert!(
        !f32_notices.iter().any(|n| n.contains("dead rows")),
        "an f32 build reads its own copy: {f32_notices:?}"
    );
    assert_eq!(samples, all, "replaced to the full sample");
    let (recall, full) =
        (recall.expect("recall"), full.expect("recall"));
    assert!(
        (recall - full).abs() <= 0.05,
        "f8unit {recall}, f32 {full}"
    );
    assert!(
        notices.iter().any(|n| n.contains("dead rows")
            && n.contains("after COMMIT")
            && n.contains("VACUUM public.precision_calib;")),
        "{notices:?}"
    );
    // 600 live of 78,600 versions: about 24 live in the 3,200 tried,
    // well under the 50 needed. A schema and name that need quoting.
    run_sql("CREATE SCHEMA \"Dead Rows\"");
    let dead = "\"Dead Rows\".\"Mostly\"";
    unit_table(dead, 8, 600);
    for _ in 0..130 {
        run_sql(&format!("UPDATE {dead} SET id = id + 1000000"));
    }
    let create = |precision| {
        let index = ("mostly_idx", "\"Dead Rows\".mostly_idx");
        let (samples, _, notices) =
            calibrated(dead, index, precision);
        (samples, notices)
    };
    assert!(create("f32").0 > 0);
    let (samples, notices) = create("f8unit");
    let tried = crate::engine::calibrate::sample_size(78_600)
        * crate::engine::calibrate::SAMPLE_REDRAWS;
    assert_eq!(samples, 0);
    assert!(
        notices.iter().any(|n| n.contains("not calibrated")
            && n.contains(&format!(
                "of {tried} sampled rows are live, 50 needed"
            ))
            && n.contains("VACUUM \"Dead Rows\".\"Mostly\";")
            && n.contains("REINDEX INDEX \"Dead Rows\".mostly_idx")),
        "{notices:?}"
    );
}

/// An f16 cosine build on `vector` with a near-zero row has no bound
/// on its rounding: calibration reads every row and says why.
#[pg_test]
fn an_unbounded_rounding_reads_every_row_and_says_so() {
    install_am_opclasses();
    unit_table("precision_unbounded", 16, 1_000);
    run_sql(
        "INSERT INTO precision_unbounded SELECT 5000, \
         array_fill(1e-9::real, ARRAY[16])::vector",
    );
    let (_, notices) = capture_notices(|| {
        run_sql(
            "CREATE INDEX precision_unbounded_idx ON \
             precision_unbounded USING cubelet (embedding \
             vector_cosine_ops) WITH (small_n_threshold = 100, \
             precision = f16)",
        )
    });
    assert!(
        notices
            .iter()
            .any(|n| n.contains("read all 1001 rows by TID")
                && n.contains("near-zero")),
        "{notices:?}"
    );
}

/// Thousands of identical rows crowd every sample query's candidates
/// past their cap: calibration reads every row and says why.
#[pg_test]
fn crowded_candidates_read_every_row_and_say_so() {
    install_am_opclasses();
    run_sql(
        "CREATE TABLE precision_crowded (id BIGINT PRIMARY KEY, \
         embedding VECTOR(8))",
    );
    let one = vec![0.5f32, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0];
    let rows: Vec<Vec<f32>> = (0..9_000)
        .map(|i| {
            if i < 7_000 {
                one.clone()
            } else {
                let mut v = vec![0f32; 8];
                v[i % 8] = 1.0;
                v
            }
        })
        .collect();
    bulk_insert_vectors("precision_crowded", &rows);
    let (_, notices) = capture_notices(|| {
        run_sql(
            "CREATE INDEX precision_crowded_idx ON precision_crowded \
             USING cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100, precision = f8unit)",
        )
    });
    assert!(
        notices.iter().any(|n| n
            .contains("read all 9000 rows by TID")
            && n.contains(
                "more than 65536 candidates in its first round"
            )),
        "{notices:?}"
    );
}

/// A build holds other than the column's values at f8unit, and at f16
/// on a `vector` column: then alone the spool observes its rows.
#[pg_test]
fn a_spool_observes_unless_it_holds_the_columns_values() {
    use crate::engine::{
        options::Precision::{F8Unit, F16, F32},
        rows::Held,
        spill::Spool,
    };
    for (precision, half, held, rounded) in [
        (F32, false, Held::FP32, false),
        (F32, true, Held::FP16, false),
        (F16, false, Held::FP16, true),
        (F16, true, Held::FP16, false),
        (F8Unit, false, Held::FP8Unit, true),
        (F8Unit, true, Held::FP8Unit, true),
    ] {
        let spool = Spool::new(4, precision, half);
        assert_eq!(precision.held(half), held);
        assert_eq!(
            spool.rounding().is_some(),
            rounded,
            "{precision}, half {half}"
        );
    }
}

/// A spool observes the rows pushed before it spills and those after:
/// its rounding is that of its rows as read back, wherever the row
/// that strays most is.
#[pg_test]
fn a_spilled_spool_observes_every_row() {
    use crate::engine::{
        calibrate::Rounding, options::Precision, rows::Rows,
        spill::Spool,
    };
    for precision in [Precision::F16, Precision::F8Unit] {
        for strays in [3, 17] {
            for spill in [false, true] {
                let row = |i: usize| {
                    // 1 and -1 are held exactly.
                    if i == strays {
                        [0.3001, 0.7003]
                    } else {
                        [1.0, -1.0]
                    }
                };
                let mut spool = Spool::new(2, precision, false);
                for i in 0..20 {
                    if spill && i == 10 {
                        spool.spill();
                    }
                    spool.push(&row(i));
                }
                assert_eq!(spool.is_spilled(), spill);
                let mut want = Rounding::default();
                let mut back = Vec::new();
                for i in 0..20 {
                    spool.read(i, &mut back);
                    assert_eq!(back == row(i), i != strays);
                    want.observe(&row(i), &back);
                }
                assert_eq!(
                    spool.rounding(),
                    Some(want),
                    "{precision}, row {strays}, spilled {spill}"
                );
            }
        }
    }
}

/// A spilled spool's batches stop where they break, and read again
/// from the start after.
#[pg_test]
fn spilled_batches_stop_where_they_break() {
    use crate::engine::{options::Precision, rows::Rows, spill::Spool};
    use std::ops::ControlFlow;
    let mut spool = Spool::new(3, Precision::F8Unit, false);
    for i in 0..50 {
        spool.push(&[
            1.0,
            -1.0,
            if i % 2 == 0 {
                1.0
            } else {
                -1.0
            },
        ]);
    }
    spool.spill();
    assert!(spool.is_spilled());
    let mut batches = 0;
    spool.batches_while(7, &mut |_| {
        batches += 1;
        if batches == 3 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    assert_eq!(batches, 3);
    let mut seen = 0;
    spool.for_each_batch(7, &mut |b| {
        for v in b {
            let want = if seen % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            assert_eq!(
                v,
                &[1.0, -1.0, want].as_slice(),
                "row {seen}"
            );
            seen += 1;
        }
    });
    assert_eq!(seen, 50);
}

/// The hint names the SQL for how the index was being built: a
/// `CREATE INDEX`'s own statement, options kept, an `ALTER TABLE`
/// rebuild's `ALTER INDEX` first, an insert in the transaction that
/// created the index the `CREATE INDEX` too, and after a TRUNCATE
/// both.
#[pg_test]
fn the_precision_hint_fits_the_statement() {
    install_am_opclasses();
    unit_table("precision_hint", 8, 20);
    run_sql(
        "INSERT INTO precision_hint VALUES (100, '[3, 0, 0, 0, 4, \
         0, 0, 0]')",
    );
    let error = sql_error(
        "CREATE INDEX precision_hint_idx ON precision_hint USING \
         cubelet (embedding vector_l2_ops) WITH (seed = 5, \
         precision = 'F8Unit', small_n_threshold = 10)",
    );
    assert_sql_hint(
        &error,
        "WITH (seed='5', \"precision\"=f16, \
         small_n_threshold='10')",
    );
    // An insert in the CREATE's own transaction.
    unit_table("precision_hint_b", 8, 20);
    let error = sql_error(
        "CREATE INDEX precision_hint_b_idx ON precision_hint_b \
         USING cubelet (embedding vector_l2_ops) WITH (precision = \
         f8unit); INSERT INTO precision_hint_b VALUES (100, '[0, \
         2, 0, 0, 0, 0, 0, 0]')",
    );
    assert_sql_error(&error, "22003", &["the inserted vector"]);
    assert_sql_hint(&error, "CREATE INDEX precision_hint_b_idx");
    // Cut to 4 components, the unit rows are no unit vectors: the
    // ALTER TABLE's rebuild refuses them, and the old index is back.
    run_sql(
        "CREATE INDEX precision_hint_b_idx ON precision_hint_b \
         USING cubelet (embedding vector_l2_ops) WITH (precision = \
         f8unit)",
    );
    let alter = "ALTER TABLE precision_hint_b ALTER COLUMN embedding \
                 TYPE vector(4) USING subvector(embedding, 1, 4)";
    let error = sql_error(alter);
    assert_sql_error(&error, "22003", &["precision = f8unit"]);
    assert_sql_hint(
        &error,
        "ALTER INDEX public.precision_hint_b_idx SET (precision = \
         f16), then the ALTER TABLE again",
    );
    run_sql("ALTER INDEX precision_hint_b_idx SET (precision = f16)");
    run_sql(alter);
    // A TRUNCATE gives the table new storage as the rewrite did:
    // the hint names the CREATE INDEX too, which is what applies.
    unit_table("precision_hint_c", 8, 20);
    let error = sql_error(
        "TRUNCATE precision_hint_c; INSERT INTO precision_hint_c \
         VALUES (1, '[0, 2, 0, 0, 0, 0, 0, 0]'); CREATE INDEX \
         precision_hint_c_idx ON precision_hint_c USING cubelet \
         (embedding vector_l2_ops) WITH (precision = f8unit)",
    );
    assert_sql_error(&error, "22003", &["heap tuple"]);
    assert_sql_hint(
        &error,
        "CREATE INDEX precision_hint_c_idx ON \
         public.precision_hint_c USING cubelet (embedding \
         public.vector_l2_ops) WITH (\"precision\"=f16); or, if an \
         ALTER TABLE rebuilt it",
    );
}

/// Under SERIALIZABLE a rounded build's calibration, which fetches
/// rows of the table by TID, takes one predicate lock on the table,
/// not one a row (promoted to one a page).
///
/// `#[ignore]`d, as `am_vacuum_after_tail_delete_keeps_scans_working`
/// is: only rows another transaction committed take predicate locks,
/// so `dblink` commits `CREATE EXTENSION vector` and the table into
/// the shared test database. Run alone with `cargo pgrx test pg19
/// a_serializable_rounded_build_locks_the_table_once -- --ignored
/// --test-threads=1`, as CI's dblink step runs it.
#[pg_test]
#[ignore = "dblink's CREATE EXTENSION vector and its table genuinely \
            commit, staying in the shared test database for the rest \
            of the suite run — see this test's own rustdoc; run \
            standalone with --ignored --test-threads=1"]
fn a_serializable_rounded_build_locks_the_table_once() {
    let conninfo = dblink_conninfo();
    let table = "precision_serializable";
    dblink_exec(&conninfo, "CREATE EXTENSION IF NOT EXISTS vector");
    dblink_exec(
        &conninfo,
        "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
         EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
    );
    dblink_exec(&conninfo, &format!("DROP TABLE IF EXISTS {table}"));
    // About 15 pages: under the 32 a relation lock replaces.
    dblink_exec(
        &conninfo,
        &format!(
            "CREATE TABLE {table} AS SELECT g AS id, (SELECT \
             array_agg(sin(g * 0.37 + i * 1.3)::REAL) FROM \
             generate_series(1, 16) i)::VECTOR(16) AS embedding \
             FROM generate_series(1, 1000) g"
        ),
    );
    // One string, one transaction, rolled back as the connection
    // closes: the build, then its predicate locks on the table.
    let locks = Spi::get_two::<i64, i64>(&format!(
        "SELECT * FROM dblink('{conninfo}', $q$ BEGIN ISOLATION \
         LEVEL SERIALIZABLE; CREATE INDEX ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         precision = f16); SELECT count(*) FILTER (WHERE locktype \
         <> 'relation'), count(*) FILTER (WHERE locktype = \
         'relation') FROM pg_locks WHERE mode = 'SIReadLock' AND \
         pid = pg_backend_pid() AND relation = \
         '{table}'::REGCLASS $q$) AS t(finer BIGINT, whole BIGINT)"
    ))
    .expect("build through dblink");
    dblink_exec(&conninfo, &format!("DROP TABLE {table}"));
    assert_eq!(locks, (Some(0), Some(1)));
}
