// ---- precision: what a build holds its k-means sample as ----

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
/// `cubelet.index_calibration`; none given is `f32`. Flat (600 rows)
/// and clustered indexes alike.
#[pg_test]
fn precision_is_stored_in_the_metapage() {
    install_am_opclasses();
    unit_table("precision_tag", 16, 600);
    for (with, tag, flat) in [
        ("", 0x32u8, true),
        ("WITH (precision = f32)", 0x32, true),
        ("WITH (precision = f16)", 0x16, true),
        ("WITH (precision = f8unit)", 0x08, true),
        ("WITH (small_n_threshold = 100)", 0x32, false),
        (
            "WITH (small_n_threshold = 100, precision = f32)",
            0x32,
            false,
        ),
        (
            "WITH (small_n_threshold = 100, precision = f16)",
            0x16,
            false,
        ),
        (
            "WITH (small_n_threshold = 100, precision = f8unit)",
            0x08,
            false,
        ),
    ] {
        run_sql(&format!(
            "CREATE INDEX precision_tag_idx ON precision_tag USING \
             cubelet (embedding vector_cosine_ops) {with}"
        ));
        let meta = index_meta("precision_tag_idx");
        assert_eq!(meta.is_flat, flat, "{with}");
        assert_eq!(
            meta.precision.map(|p| p.tag()),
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
        // No UPDATE fixes a row the statement did not store.
        assert_sql_hint(&error, "write l2_normalize(..)");
        let hint = error.hint.as_deref().unwrap_or_default();
        assert!(!hint.contains("UPDATE"), "{error:?}");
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
    assert_sql_hint(&error, "UPDATE .. SET .. = l2_normalize(..)");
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
/// halves, checks them, holds its k-means sample as bytes and
/// calibrates; a non-unit insert is refused.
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
/// an older snapshot keeps) is indexed as it is, not refused: no
/// scan returns it. Flat and clustered alike; live rows are still
/// refused.
#[pg_test]
fn a_reduced_precision_build_indexes_a_dead_row_out_of_range() {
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

/// A streamed build checks the rows it reads as a held one does: a
/// flat one as it encodes, a clustered one from its k-means sample
/// on. A dead row out of range is indexed, a live one refused.
#[pg_test]
fn a_streamed_build_refuses_a_live_row_out_of_range_only() {
    install_am_opclasses();
    unit_table("precision_stream", 4, 300);
    // A new `id`, so the update is not HOT: the old version is
    // indexed under its own TID.
    run_sql(
        r#"
            INSERT INTO precision_stream
            VALUES
                (500, '[2, 0, 0, 0]'),
                (501, '[0, 0, -1e5, 0]');

            UPDATE precision_stream
            SET
                id = id + 1000,
                embedding = l2_normalize(embedding)
            WHERE
                id IN (500, 501);
        "#,
    );
    let create = |precision: &str, with: &str| {
        format!(
            "CREATE INDEX precision_stream_idx ON precision_stream \
             USING cubelet (embedding vector_l2_ops) WITH \
             (precision = {precision}{with})"
        )
    };
    let never_hold = &crate::engine::build::TEST_NEVER_HOLD;
    let layouts = ["", ", small_n_threshold = 100"];
    for precision in ["f8unit", "f16"] {
        for with in layouts {
            never_hold.set(true);
            run_sql(&create(precision, with));
            never_hold.set(false);
            let indexed = Spi::get_one::<i64>(
                r#"
                    SELECT reltuples::BIGINT
                    FROM pg_class
                    WHERE
                        relname = 'precision_stream_idx'
                "#,
            )
            .expect("reltuples");
            // 302 live rows and the 2 dead versions.
            assert_eq!(indexed, Some(304), "{precision}{with}");
            run_sql("DROP INDEX precision_stream_idx");
        }
    }
    // f16 holds the first row, so its refusal is the second's.
    for (precision, row, component) in [
        ("f8unit", "(502, '[0, 1.5, 0, 0]')", "component 2 = 1.5"),
        ("f16", "(503, '[0, 0, -1e5, 0]')", "component 3 = -100000"),
    ] {
        run_sql(&format!(
            r#"
                INSERT INTO precision_stream
                VALUES
                    {row}
            "#
        ));
        for with in layouts {
            never_hold.set(true);
            let error = sql_error(&create(precision, with));
            never_hold.set(false);
            assert_sql_error(
                &error,
                "22003",
                &["heap tuple", component],
            );
            assert_sql_hint(&error, "CREATE INDEX");
        }
    }
}

/// f16 and f8unit round only the k-means sample: scanned
/// alike (every list, a 100-row pool, the index's plan checked),
/// their recall is no more than 4 hits (0.01) below the f32
/// build's, so rounding alone costs next to nothing. At its own
/// calibrated defaults each build reaches the target, by its own
/// account and as measured here against a sequential scan; those
/// defaults differ by build, so they are not compared. Cosine and
/// inner product rank unit vectors alike. The rows are spread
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
    for (ops, op) in
        [("vector_cosine_ops", "<=>"), ("vector_ip_ops", "<#>")]
    {
        let exact: Vec<Vec<i64>> = queries
            .iter()
            .map(|&q| nearest_by(table, "embedding", op, q, 10, true))
            .collect();
        let recall = || {
            let hits: usize = queries
                .iter()
                .zip(&exact)
                .map(|(&q, want)| {
                    nearest_by(table, "embedding", op, q, 10, false)
                        .iter()
                        .filter(|id| want.contains(id))
                        .count()
                })
                .sum();
            hits as f64 / 400.0
        };
        let mut recalls = Vec::new();
        for precision in ["f32", "f16", "f8unit"] {
            run_sql(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding {ops}) WITH (small_n_threshold = 100, \
                 seed = 7, precision = {precision})"
            ));
            let calib = calib_of(&format!("{table}_idx"));
            assert_eq!(
                calib.calib_reached,
                Some(true),
                "{ops} {precision}: {calib:?}"
            );
            // The plan `nearest_by` scans with is the index's, not a
            // sequential scan, whose answers would be exact.
            let plan =
                nearest_plan(table, "embedding", op, 61, 10, false);
            assert!(
                plan.iter()
                    .any(|l| l.contains(&format!("{table}_idx"))),
                "{ops} {precision}: {plan:?}"
            );
            // The target is 0.95: the margin is the noise of 40
            // queries.
            let at_defaults = recall();
            assert!(
                at_defaults >= 0.9,
                "{ops} {precision}: {at_defaults} at {calib:?}"
            );
            run_sql(
                "SET cubelet.scan_fraction = 1.0; \
                 SET cubelet.rescore_multiplier = 1",
            );
            recalls.push((precision, recall()));
            run_sql(
                "RESET cubelet.scan_fraction; \
                 RESET cubelet.rescore_multiplier",
            );
            run_sql(&format!("DROP INDEX {table}_idx"));
        }
        // Each cosine one read 1.0 on an M-series runner
        // (2026-12-14): the margins absorb the k-means a runner with
        // another distance kernel (AVX-512 or not) trains.
        let full = recalls[0].1;
        assert!(full >= 0.95, "{ops}: {recalls:?}");
        for &(precision, recall) in &recalls[1..] {
            assert!(
                recall >= full - 0.01,
                "{ops} {precision}: {recalls:?}"
            );
        }
    }
}

/// A rounded build calibrates on the table's rows: old versions of
/// rows updated in the same transaction, which the build still
/// indexes, are candidates but no sample query or true neighbour,
/// and the recall agrees with the f32 build's within a sample's
/// noise, with no NOTICE about them. With fewer than 500 live rows
/// neither calibrates, and the NOTICE says why.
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
    for n in notices.iter().chain(&f32_notices) {
        assert!(!n.contains("dead"), "{n}");
    }
    assert_eq!(samples, all, "the full sample");
    let (recall, full) =
        (recall.expect("recall"), full.expect("recall"));
    assert!(
        (recall - full).abs() <= 0.05,
        "f8unit {recall}, f32 {full}"
    );
    // 400 live of 1,200 versions. A schema and name that need
    // quoting.
    run_sql("CREATE SCHEMA \"Dead Rows\"");
    let dead = "\"Dead Rows\".\"Mostly\"";
    unit_table(dead, 8, 400);
    for _ in 0..2 {
        run_sql(&format!("UPDATE {dead} SET id = id + 1000000"));
    }
    for precision in ["f32", "f8unit"] {
        let index = ("mostly_idx", "\"Dead Rows\".mostly_idx");
        let (samples, _, notices) =
            calibrated(dead, index, precision);
        assert_eq!(samples, 0, "{precision}");
        assert!(
            notices.iter().any(|n| n.contains(
                "not calibrated: 400 of the table's 1200 rows are \
                 live, 500 needed"
            ) && n
                .contains("VACUUM \"Dead Rows\".\"Mostly\";")
                && n.contains(
                    "REINDEX INDEX \"Dead Rows\".mostly_idx"
                )),
            "{precision}: {notices:?}"
        );
    }
}

/// In a background worker, whose NOTICEs no one sees, calibration's
/// fallback, too few live rows, is a WARNING. The index records it,
/// and the doctor warns of it.
#[pg_test]
fn calibration_fallbacks_are_warnings_in_a_worker() {
    /// Puts the backend's type back, on an ERROR too.
    struct Restore(pg_sys::BackendType::Type);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: a backend global, on this thread.
            unsafe { pg_sys::MyBackendType = self.0 };
        }
    }
    install_am_opclasses();
    unit_table("precision_worker_dead", 8, 400);
    for _ in 0..2 {
        run_sql("UPDATE precision_worker_dead SET id = id + 1000000");
    }
    let table = "precision_worker_dead";
    // SAFETY: a backend global, on this thread.
    let restore = Restore(unsafe { pg_sys::MyBackendType });
    // SAFETY: as above.
    unsafe {
        pg_sys::MyBackendType = pg_sys::BackendType::B_BG_WORKER;
    }
    let (_, warnings) = capture_warnings(|| {
        run_sql(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_cosine_ops) WITH (small_n_threshold \
             = 100, seed = 5, precision = f16)"
        ))
    });
    drop(restore);
    assert!(
        warnings.iter().any(|w| w.contains("not calibrated")),
        "{warnings:?}"
    );
    assert_eq!(
        fallback_of(&format!("{table}_idx")).as_deref(),
        Some("too_few_live")
    );
    // The index left uncalibrated warns, until a rebuild that
    // calibrates.
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "warn", "{detail}");
    assert!(
        detail.ends_with(": public.precision_worker_dead_idx"),
        "{detail}"
    );
    assert!(hint.is_some_and(|h| h.contains("VACUUM")));
    // As `index_calibration`, only for who may read the table.
    run_sql(
        "CREATE ROLE precision_stranger; GRANT USAGE ON SCHEMA \
         cubelet TO precision_stranger",
    );
    run_sql("SET ROLE precision_stranger");
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    run_sql("RESET ROLE");
    assert_eq!(status, "warn", "{detail}");
    assert!(
        detail.starts_with("not checked, no SELECT on the table: "),
        "{detail}"
    );
    // No scan uses an invalid index, such as a leftover copy.
    let set_valid = |valid: bool| {
        run_sql(&format!(
            "UPDATE pg_index SET indisvalid = {valid} WHERE \
             indexrelid = 'precision_worker_dead_idx'::REGCLASS"
        ))
    };
    set_valid(false);
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "ok", "{detail}");
    set_valid(true);
    // 200 more live rows: 600 of them.
    run_sql(
        r#"
            INSERT INTO precision_worker_dead
            SELECT
                id + 2000000,
                embedding
            FROM precision_worker_dead
            LIMIT 200;

            REINDEX INDEX precision_worker_dead_idx;
        "#,
    );
    assert_eq!(fallback_of("precision_worker_dead_idx"), None);
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "ok", "{detail}");
}

/// `calib_fallback` of `cubelet.index_calibration(index)`.
fn fallback_of(index: &str) -> Option<String> {
    Spi::get_one(&format!(
        "SELECT calib_fallback FROM \
         cubelet.index_calibration('{index}')"
    ))
    .expect("index_calibration")
}

/// f16 and f8unit builds write the same pages and calibrate the same
/// at every `cubelet.build_parallelism`, as f32 ones do
/// (`am_build_parallelism_is_byte_identical_to_serial`).
#[pg_test]
fn reduced_precision_builds_are_the_same_at_every_parallelism() {
    install_am_opclasses();
    let table = "precision_parallel";
    unit_table(table, 48, 12_000);
    for precision in ["f16", "f8unit"] {
        let mut built = Vec::new();
        for parallelism in [0, 1, 2, 4] {
            run_sql(&format!(
                "SET cubelet.build_parallelism = {parallelism}; \
                 CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (small_n_threshold = \
                 100, seed = 909, n_lists = 41, precision = \
                 {precision})"
            ));
            let calib = calib_of(&format!("{table}_idx"));
            assert!(calib.calib_samples > 0, "{calib:?}");
            built.push((
                parallelism,
                pages_digest(&format!("{table}_idx")),
                calib,
            ));
            run_sql(&format!("DROP INDEX {table}_idx"));
        }
        let (_, pages, calib) = &built[0];
        for (parallelism, p, c) in &built[1..] {
            assert_eq!(p, pages, "{precision}, {parallelism}");
            assert_eq!(c, calib, "{precision}, {parallelism}");
        }
    }
    run_sql("RESET cubelet.build_parallelism");
}

/// `calibration_queries` on a rounded build: the queries' truth is
/// ranked on the table's exact rows. It calibrates as the f32 build
/// does, the recall measured at its defaults agrees, and dead rows
/// cost no query and no NOTICE.
#[pg_test]
fn calibration_queries_rank_a_rounded_build_on_the_tables_rows() {
    install_am_opclasses();
    let table = "precision_calq";
    let data = tk::mixture(&calq_spec(16), 3_000, 150, 0xC5);
    let unit = |vectors: &[Vec<f32>]| -> Vec<Vec<f32>> {
        vectors.iter().map(|v| tk::unit_f32(v)).collect()
    };
    let queries = unit(&data.queries);
    rq_table(table, 16, "");
    rq_load(table, 1, &unit(&data.vectors), None);
    calq_queries_table(&format!("{table}_q"), 16, &queries);
    let index = format!("{table}_idx");
    let build = |precision: &str| {
        let (_, notices) = capture_notices(|| {
            run_sql(&format!(
                "CREATE INDEX {index} ON {table} USING cubelet \
                 (embedding vector_l2_ops) WITH (seed = 7, \
                 small_n_threshold = 100, precision = {precision}, \
                 calibration_queries = 'public.{table}_q')"
            ))
        });
        calq_is(&index, "table", 150);
        let calib = calib_of(&index);
        assert_eq!(calib.calib_samples, 150, "{precision}");
        assert_eq!(
            calib.calib_reached,
            Some(true),
            "{precision}: {calib:?}"
        );
        (calib, notices)
    };
    let exact: Vec<Vec<i64>> = queries
        .iter()
        .map(|q| nearest_ids(table, q, 10, true))
        .collect();
    let mut full = None;
    for precision in ["f32", "f16", "f8unit"] {
        let (calib, notices) = build(precision);
        assert!(
            !notices.iter().any(|n| n.contains("dead rows")),
            "{precision}: {notices:?}"
        );
        let told = f64::from(calib.calib_recall.expect("recall"));
        let full = *full.get_or_insert(told);
        assert!(
            (told - full).abs() <= 0.05,
            "{precision}: {told}, f32 {full}"
        );
        let hits: usize = queries
            .iter()
            .zip(&exact)
            .map(|(q, want)| {
                nearest_ids(table, q, 10, false)
                    .iter()
                    .filter(|id| want.contains(id))
                    .count()
            })
            .sum();
        let measured = hits as f64 / 1_500.0;
        assert!(
            (measured - told).abs() <= CALIB_TOLERANCE,
            "{precision}: measured {measured}, told {told}"
        );
        run_sql(&format!("DROP INDEX {index}"));
    }
    // A new `id`, so no update is HOT: each old version indexed.
    run_sql(&format!(
        "UPDATE {table} SET id = id + 1000000 WHERE id % 10 < 4"
    ));
    for precision in ["f16", "f8unit"] {
        let (_, notices) = build(precision);
        assert!(
            !notices.iter().any(|n| n.contains("dead")),
            "{precision}: {notices:?}"
        );
        run_sql(&format!("DROP INDEX {index}"));
    }
}

/// A crash resets an unlogged index to its init fork: an empty flat
/// index that still refuses what its precision does not hold. Here
/// the init fork's metapage is copied over the main fork's, as the
/// reset does.
#[pg_test]
fn an_unlogged_index_keeps_its_precision_through_a_reset() {
    install_am_opclasses();
    run_sql("CREATE EXTENSION IF NOT EXISTS pageinspect");
    for (precision, bad) in
        [("f16", "[0, 7e4, 0, 0]"), ("f8unit", "[0, 1.5, 0, 0]")]
    {
        let table = format!("precision_reset_{precision}");
        let index = format!("{table}_idx");
        run_sql(&format!(
            "CREATE UNLOGGED TABLE {table} (id BIGINT, embedding \
             VECTOR(4)); \
             INSERT INTO {table} SELECT g, \
             l2_normalize(ARRAY[g, 1, 2, 3]::vector) FROM \
             generate_series(1, 20) g; \
             CREATE INDEX {index} ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             10, precision = {precision})"
        ));
        assert!(!index_meta(&index).is_flat);
        let init = Spi::get_one::<Vec<u8>>(&format!(
            "SELECT get_raw_page('{index}', 'init', 0)"
        ))
        .expect("read the init fork")
        .expect("an init fork");
        // `pd_lower`: the payload's end, past the 24-byte header.
        let end =
            usize::from(u16::from_ne_bytes([init[12], init[13]]));
        {
            let open = open_index_oid(am_format_oid(&index));
            for (i, word) in
                init[24..end].as_chunks::<4>().0.iter().enumerate()
            {
                crate::engine::metapage::test_write_u32(
                    open.index(),
                    i * 4,
                    u32::from_ne_bytes(*word),
                );
            }
        }
        run_sql(&format!("DELETE FROM {table}"));
        let meta = index_meta(&index);
        assert!(meta.is_flat && meta.n_lists == 0);
        assert_eq!(
            meta.precision.map(|p| p.to_string()).as_deref(),
            Some(precision)
        );
        // Widened, so the refusal is the metapage's, not the
        // reloption's.
        run_sql(&format!(
            "ALTER INDEX {index} SET (precision = f32)"
        ));
        let error = sql_error(&format!(
            "INSERT INTO {table} VALUES (100, '{bad}')"
        ));
        assert_sql_error(
            &error,
            "22003",
            &[&format!("precision = {precision}"), "as built"],
        );
        run_sql(&format!(
            "INSERT INTO {table} VALUES (101, '[0, 1, 0, 0]')"
        ));
        assert_eq!(
            nearest_ids(&table, &[0.0, 1.0, 0.0, 0.0], 5, false),
            [101]
        );
    }
}

/// f8unit takes a norm within 1e-3 of 1 and no further, at the build
/// and at an insert alike. No component here is near 1, so the norm
/// alone decides.
#[pg_test]
fn f8unit_takes_a_norm_up_to_its_slack() {
    install_am_opclasses();
    unit_table("precision_norm", 4, 20);
    let row = |norm: f64| {
        let x = norm / 2.0;
        format!("[{x}, {x}, {x}, {x}]")
    };
    let create = "CREATE INDEX precision_norm_idx ON precision_norm \
                  USING cubelet (embedding vector_l2_ops) WITH \
                  (precision = f8unit)";
    run_sql(create);
    for (id, norm) in [(100, 0.99901), (101, 1.00099)] {
        run_sql(&format!(
            "INSERT INTO precision_norm VALUES ({id}, '{}'); \
             REINDEX INDEX precision_norm_idx",
            row(norm)
        ));
    }
    for norm in [0.99899, 1.00101] {
        let insert = format!(
            "INSERT INTO precision_norm VALUES (200, '{}')",
            row(norm)
        );
        let error = sql_error(&insert);
        assert_sql_error(
            &error,
            "22003",
            &["the inserted vector", "not the unit length"],
        );
        run_sql("DROP INDEX precision_norm_idx");
        // `sql_error` rolls the row back with the failed build.
        let error = sql_error(&format!("{insert}; {create}"));
        assert_sql_error(
            &error,
            "22003",
            &["heap tuple", "not the unit length"],
        );
        run_sql(create);
    }
}

/// What pgvector's `l2_normalize` returns is a unit vector to f8unit,
/// at the usual embedding sizes, whatever the input's length.
#[pg_test]
fn f8unit_takes_what_l2_normalize_returns() {
    install_am_opclasses();
    for dim in [768, 1536] {
        let table = format!("precision_normalized_{dim}");
        run_sql(&format!(
            "CREATE TABLE {table} (id BIGINT, embedding \
             VECTOR({dim}))"
        ));
        let fill = |from: i64, to: i64| {
            run_sql(&format!(
                "INSERT INTO {table} SELECT g, \
                 l2_normalize((SELECT array_agg((sin(g * 7919 + i * \
                 i) * 10.0 ^ (g % 7 - 3))::real ORDER BY i) FROM \
                 generate_series(1, {dim}) i)::vector) FROM \
                 generate_series({from}, {to}) g"
            ));
        };
        fill(1, 70);
        run_sql(&format!(
            "CREATE INDEX ON {table} USING cubelet (embedding \
             vector_cosine_ops) WITH (precision = f8unit)"
        ));
        fill(71, 140);
    }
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

/// An invalid index's hint. A `REINDEX CONCURRENTLY` leftover that
/// refuses an insert is dropped, whatever its index's state and
/// options, and by a lookup no operator on the `search_path` can
/// hijack; one whose index is gone is rebuilt itself; and a plain
/// REINDEX of an invalid index, which makes it valid, stays plain.
#[pg_test]
fn the_precision_hint_fits_an_invalid_index() {
    install_am_opclasses();
    unit_table("precision_left", 4, 20);
    run_sql(
        "CREATE FUNCTION hostile_eq (text[], text[]) RETURNS BOOLEAN \
         LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'hijacked'; \
         END $$; CREATE OPERATOR = (LEFTARG = text[], RIGHTARG = \
         text[], FUNCTION = hostile_eq)",
    );
    let insert = "INSERT INTO precision_left VALUES (100, '[0, 2, 0, \
                  0]')";
    let make_invalid = |index: &str| {
        run_sql(&format!(
            "UPDATE pg_index SET indisvalid = FALSE WHERE indexrelid \
             = '{index}'::REGCLASS"
        ))
    };
    run_sql(
        "CREATE INDEX precision_left_idx ON precision_left USING \
         cubelet (embedding vector_l2_ops)",
    );
    make_invalid("precision_left_idx");
    for copy in
        ["precision_left_idx_ccnew", "precision_left_idx_ccold"]
    {
        run_sql(&format!(
            "CREATE INDEX {copy} ON precision_left USING cubelet \
             (embedding vector_l2_ops) WITH (precision = f8unit)"
        ));
        make_invalid(copy);
        let error = sql_error(insert);
        assert_sql_error(&error, "22003", &["the inserted vector"]);
        assert_eq!(
            error.hint.as_deref(),
            Some(
                format!(
                    "write l2_normalize(..) of the vector instead, \
                     or DROP INDEX CONCURRENTLY IF EXISTS \
                     public.{copy}, then the insert again"
                )
                .as_str()
            )
        );
        // The same where only its REINDEX is pending.
        run_sql(&format!("ALTER INDEX {copy} SET (precision = f16)"));
        let error = sql_error(insert);
        assert_sql_error(&error, "22003", &["as built"]);
        assert_sql_hint(
            &error,
            &format!(
                "or DROP INDEX CONCURRENTLY IF EXISTS public.{copy}, \
                 then the insert again"
            ),
        );
        run_sql(&format!("DROP INDEX {copy}"));
    }
    run_sql(
        "DROP INDEX precision_left_idx; CREATE INDEX \
         precision_left_idx_ccnew ON precision_left USING cubelet \
         (embedding vector_l2_ops) WITH (precision = f8unit)",
    );
    make_invalid("precision_left_idx_ccnew");
    assert_sql_hint(
        &sql_error(insert),
        "or ALTER INDEX public.precision_left_idx_ccnew SET \
         (precision = f16); REINDEX INDEX CONCURRENTLY \
         public.precision_left_idx_ccnew",
    );

    run_sql(
        "ALTER INDEX precision_left_idx_ccnew RENAME TO \
         precision_left_idx; ALTER INDEX precision_left_idx RESET \
         (precision); REINDEX INDEX precision_left_idx",
    );
    run_sql(insert);
    run_sql(
        "ALTER INDEX precision_left_idx SET (precision = f8unit)",
    );
    make_invalid("precision_left_idx");
    assert_sql_hint(
        &sql_error("REINDEX INDEX precision_left_idx"),
        "or ALTER INDEX public.precision_left_idx SET (precision = \
         f16); REINDEX INDEX public.precision_left_idx",
    );
}

/// A partition's index is built by a statement on the partitioned
/// table, or by an ATTACH PARTITION: the hint names those, and each
/// remedy works.
#[pg_test]
fn the_precision_hint_fits_a_partition() {
    install_am_opclasses();
    run_sql(
        "CREATE TABLE precision_parted (id BIGINT, embedding \
         VECTOR(4)) PARTITION BY RANGE (id); CREATE TABLE \
         precision_parted_a PARTITION OF precision_parted FOR VALUES \
         FROM (0) TO (10); CREATE TABLE precision_parted_b (id \
         BIGINT, embedding VECTOR(4)); INSERT INTO precision_parted \
         VALUES (1, '[0, 2, 0, 0]'); INSERT INTO precision_parted_b \
         VALUES (11, '[0, 2, 0, 0]')",
    );
    let create = |precision: &str| {
        format!(
            "CREATE INDEX precision_parted_idx ON precision_parted \
             USING cubelet (embedding vector_l2_ops) WITH (precision \
             = {precision})"
        )
    };
    let error = sql_error(&create("f8unit"));
    assert_sql_error(&error, "22003", &["heap tuple (0,1)"]);
    assert_sql_hint(
        &error,
        "the CREATE INDEX on the partitioned table again, WITH \
         (precision = f16)",
    );
    run_sql(
        "UPDATE precision_parted SET embedding = \
         l2_normalize(embedding)",
    );
    run_sql(&create("f8unit"));
    let attach = "ALTER TABLE precision_parted ATTACH PARTITION \
                  precision_parted_b FOR VALUES FROM (10) TO (20)";
    let error = sql_error(attach);
    assert_sql_error(&error, "22003", &["heap tuple (0,1)"]);
    let hint = error.hint.clone().unwrap_or_default();
    let (_, rest) = hint
        .split_once("if an ATTACH PARTITION built it: ")
        .unwrap_or_else(|| panic!("{error:?}"));
    let (first, _) = rest
        .split_once(", then the ATTACH PARTITION again")
        .unwrap_or_else(|| panic!("{error:?}"));
    run_sql(first);
    run_sql(attach);
    // An index already there is altered itself.
    let error = sql_error(
        "INSERT INTO precision_parted VALUES (2, '[0, 2, 0, 0]')",
    );
    assert_sql_hint(
        &error,
        "ALTER INDEX public.precision_parted_a_embedding_idx SET \
         (precision = f16); REINDEX INDEX \
         public.precision_parted_a_embedding_idx",
    );
    // An ALTER TABLE rebuilds it with the partitioned index's
    // options: altering the partition's would not help.
    let alter = "ALTER TABLE precision_parted ALTER COLUMN embedding \
                 TYPE vector(2) USING subvector(embedding, 2, 2)";
    run_sql(
        "UPDATE precision_parted SET embedding = '[0.6, 0.8, 0, 0]'",
    );
    let error = sql_error(alter);
    assert_sql_error(&error, "22003", &["precision = f8unit"]);
    assert_sql_hint(
        &error,
        "DROP INDEX the partitioned table's index, run the ALTER \
         TABLE, then the CREATE INDEX again, WITH (precision = f16)",
    );
    run_sql("DROP INDEX precision_parted_idx");
    run_sql(alter);
    run_sql(&create("f16"));
}

/// The k-means sample is held at the build's precision, a `halfvec`'s
/// as halves: the smaller its rows, the more train in as much
/// memory.
#[pg_test]
fn a_smaller_precision_trains_k_means_on_more_rows() {
    install_am_opclasses();
    let (rows, dim, lists) = (12_000, 64, 20);
    unit_table("precision_sample", dim, rows);
    run_sql(&format!(
        "CREATE TABLE precision_sample_half AS SELECT id, \
         embedding::HALFVEC({dim}) AS embedding FROM \
         precision_sample; SET maintenance_work_mem = '1MB'"
    ));
    for (table, ops, precision, bytes) in [
        ("precision_sample", "vector_l2_ops", "f32", 4),
        ("precision_sample", "vector_l2_ops", "f16", 2),
        ("precision_sample", "vector_l2_ops", "f8unit", 1),
        ("precision_sample_half", "halfvec_l2_ops", "f32", 2),
    ] {
        let (_, notices) = capture_notices(|| {
            run_sql(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding {ops}) WITH (small_n_threshold = 100, \
                 seed = 5, n_lists = {lists}, precision = \
                 {precision})"
            ))
        });
        run_sql(&format!("DROP INDEX {table}_idx"));
        let want = crate::engine::kmeans::sample_size(
            rows,
            lists,
            dim,
            bytes,
            1 << 20,
        );
        assert!(want < rows, "{want}");
        let said = format!("k-means trained on {want} rows, not");
        assert!(
            notices.iter().any(|n| n.contains(&said)),
            "{table}, {precision}, {want}: {notices:?}"
        );
    }
    run_sql("RESET maintenance_work_mem");
}
