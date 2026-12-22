// =========================================================================
// Worker-driven maintenance for the engine
// (`maintain/`) — drift metric, schedule_maintenance, and
// auto_maintain-gated REINDEX. `crate::maintain::run_round` is
// called directly (Rust-internal — no SQL surface).
// =========================================================================

#[pg_test]
fn maintenance_index_drift_build_1000_insert_300() {
    install_am_opclasses();
    let table = "maint_drift_basic";
    build_index_with_drift(table, 1, 1000, 300);

    let (inserted, total, drift_fraction) =
        drift_of(&format!("{table}_idx"));
    assert_eq!(inserted, 300);
    assert_eq!(total, 1300);
    assert!(
        (drift_fraction - 300.0 / 1300.0).abs() < 1e-9,
        "drift_fraction = {drift_fraction}"
    );
    assert!((drift_fraction - 0.230769).abs() < 1e-5);
}

/// A metapage byte no build wrote (metric, filter kind) is
/// a corrupt index: XX002 with the REINDEX hint, never a bare
/// XX000.
#[pg_test]
fn an_unknown_metapage_byte_is_a_corrupt_index_with_a_reindex_hint() {
    type Write = fn(crate::engine::buffer::Index, u8);
    let cases: [(&str, Write, u8, &str); 2] = [
        (
            "meta_bad_metric",
            crate::engine::metapage::test_write_metric,
            9,
            "unknown metric code 9",
        ),
        (
            "meta_bad_filter",
            crate::engine::metapage::test_write_filter_kind,
            9,
            "unknown filter kind 9",
        ),
    ];

    for (table, write, byte, message) in cases {
        am_format_native(table, true);
        let index = format!("{table}_idx");
        {
            let rel_open = open_index_oid(am_format_oid(&index));
            let rel = rel_open.index();
            write(rel, byte);
            drop(rel_open);
        }
        let error = sql_error_with(
            r#"
                SELECT *
                FROM cubelet.index_drift($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        );
        assert_sql_error(&error, "XX002", &[message]);
        assert_sql_hint(&error, "REINDEX INDEX");
        assert_sql_hint(&error, &index);
    }
}

/// A metapage naming a filter column the index does not have is a
/// corrupt index on insert, not rows indexed with a NULL filter
/// value that filtered scans then miss.
#[pg_test]
fn an_insert_refuses_a_filter_column_the_index_lacks() {
    let vectors = am_format_native("meta_no_filter", false);
    let index = "meta_no_filter_idx";
    {
        let rel_open = open_index_oid(am_format_oid(index));
        // 2: an int4 filter column.
        crate::engine::metapage::test_write_filter_kind(
            rel_open.index(),
            2,
        );
    }
    let error = sql_error_with(
        r#"
            INSERT INTO meta_no_filter (id, embedding)
            VALUES
                (9000, $1::VECTOR)
        "#,
        &[vector_literal(&vectors[0]).into()],
    );
    assert_sql_error(
        &error,
        "XX002",
        &["a filter column on an index with no column for it"],
    );
    assert_sql_hint(&error, "REINDEX INDEX");
}

/// Whether `index` takes inserts (`pg_index.indisready`): while it
/// does not, a row goes into its table past `aminsert`.
fn set_index_ready(
    index: &str,
    ready: bool,
) {
    Spi::run_with_args(
        r#"
            UPDATE pg_index
            SET
                indisready = $1
            WHERE
                indexrelid = $2::REGCLASS
        "#,
        &[ready.into(), index.into()],
    )
    .unwrap_or_else(|e| panic!("set indisready of {index}: {e:?}"));
}

/// Row 100000, a 3-element vector, in `table`'s 4-d `embedding`,
/// past the index `{table}_idx`. Only a corrupt catalog lets a
/// 3-element vector into the column, and only an index that is not
/// ready for inserts lets the row past `aminsert`'s own dimension
/// check.
fn insert_a_row_of_another_dimension(table: &str) {
    Spi::run_with_args(
        r#"
            UPDATE pg_attribute
            SET
                atttypmod = - 1
            WHERE
                attrelid = $1::REGCLASS
                AND attname = 'embedding'
        "#,
        &[table.into()],
    )
    .unwrap_or_else(|e| panic!("atttypmod of {table}: {e:?}"));
    let index = format!("{table}_idx");
    set_index_ready(&index, false);
    run_fmt(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                (100000, '[1,2,3]')
        "#,
        &[&table],
    );
    set_index_ready(&index, true);
}

/// A heap row whose vector has another dimension than the index
/// is 22000, and the hint's ctid selects the row even after a
/// HOT update moved it off the index entry's TID.
#[pg_test]
fn a_heap_row_of_another_dimension_names_the_ctid_of_its_live_version()
 {
    let table = "heap_dim_mismatch";
    let vectors = am_format_native(table, false);
    let ctid = |id: i64| -> String {
        Spi::get_one_with_args::<String>(
            &format_sql(
                r#"
                    SELECT ctid::TEXT
                    FROM %I
                    WHERE
                        id = $1
                "#,
                &[&table],
            ),
            &[id.into()],
        )
        .expect("ctid query")
        .expect("row exists")
    };
    let index = format!("{table}_idx");
    run_fmt("ALTER TABLE %I ADD COLUMN note text", &[&table]);
    // Inserts leave half of each page free, so the HOT update
    // below fits beside the row.
    run_fmt("ALTER TABLE %I SET (fillfactor = 50)", &[&table]);
    insert_a_row_of_another_dimension(table);
    let root = ctid(100000);
    // HOT: `note` is not indexed (a non-HOT update would reach
    // `aminsert` and fail there).
    PgTryBuilder::new(|| {
        run_fmt(
            r#"
                UPDATE %I
                SET
                    note = 'moved'
                WHERE
                    id = 100000
            "#,
            &[&table],
        )
    })
    .catch_others(|caught| {
        panic!(
            "fixture: the update must be HOT, with room on the \
             page: {}",
            error_message(caught)
        )
    })
    .execute();
    let live = ctid(100000);
    assert_ne!(root, live, "the update wrote a new version");

    let tid_of = |text: &str| {
        let (block, offset) = text
            .trim_matches(|c| c == '(' || c == ')')
            .split_once(',')
            .expect("(block,offset)");
        crate::engine::heap::tid_of((
            block.parse().unwrap(),
            offset.parse().unwrap(),
        ))
    };
    {
        let rel_open = open_index_oid(am_format_oid(&index));
        let rel = rel_open.index();
        let meta = crate::engine::metapage::read(rel);
        assert!(crate::engine::vacuum::test_overwrite_tid(
            rel,
            &meta,
            tid_of(&ctid(1)),
            tid_of(&root)
        ));
        drop(rel_open);
    }

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let error = sql_error_with(
        &format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> $1::VECTOR
                LIMIT 1
            "#,
            &[&table],
        ),
        &[vector_literal(&vectors[0]).into()],
    );
    assert_sql_error(
        &error,
        "22000",
        &["has vector dimension 3, the index 4"],
    );
    let live_tid = live.trim_matches(|c| c == '(' || c == ')');
    assert_sql_hint(&error, &format!("ctid = '({live_tid})'"));
    let found = Spi::get_one_with_args::<i64>(
        &format_sql(
            r#"
                SELECT id
                FROM %I
                WHERE
                    ctid = $1::TID
            "#,
            &[&table],
        ),
        &[live.as_str().into()],
    );
    assert_eq!(
        found,
        Ok(Some(100000)),
        "the hint's ctid selects the row"
    );
}

/// A flat index's scan reads every heap row itself: one whose
/// vector has another dimension than the index is 22000 naming
/// its ctid there too, not scored on the components it has. A
/// `halfvec`'s FP16s are not read in place either.
#[pg_test]
fn a_flat_scan_refuses_a_heap_row_of_another_dimension() {
    install_am_opclasses();
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");

    for ty in ["vector", "halfvec"] {
        let table = format!("flat_dim_{ty}");
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding %I(4)
                )
            "#,
            &[&table, &ty],
        );
        run_fmt(
            r#"
                INSERT INTO %I (id, embedding)
                VALUES
                    (1, '[1,2,3,4]'),
                    (2, '[4,3,2,1]')
            "#,
            &[&table],
        );
        // Below the default threshold: flat.
        run_fmt(
            "CREATE INDEX %I ON %I USING cubelet (embedding %I)",
            &[
                &format!("{table}_idx"),
                &table,
                &format!("{ty}_l2_ops"),
            ],
        );
        insert_a_row_of_another_dimension(&table);

        let error = sql_error(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[1,2,3,4]'
                LIMIT 1
            "#,
            &[&table],
        ));
        assert_eq!(last_scan_mode(), "flat", "{ty}");
        assert_sql_error(
            &error,
            "22000",
            &["has vector dimension 3, the index 4"],
        );
        let ctid = Spi::get_one::<String>(&format_sql(
            r#"
                SELECT ctid::TEXT
                FROM %I
                WHERE
                    id = 100000
            "#,
            &[&table],
        ))
        .expect("ctid query")
        .expect("row exists");
        assert_sql_hint(&error, &format!("WHERE ctid = '{ctid}'"));
    }
}

/// A first column of no vector type (a filter type's operator class
/// is a default one) is 42804 with a hint naming the fix, not the
/// column order. So is no declared dimension, 42P16, and the hint
/// names the domain's base type.
#[pg_test]
fn ambuild_refuses_a_column_it_cannot_index_with_a_hint() {
    install_am_opclasses();
    run_sql("CREATE DOMAIN ambuild_bare AS HALFVEC");
    run_sql(
        r#"
            CREATE TABLE ambuild_refused (
                bare AMBUILD_BARE,
                tenant INTEGER
            )
        "#,
    );

    for (sql, sqlstate, message, hint) in [
        (
            "CREATE INDEX ON ambuild_refused USING cubelet (tenant)",
            "42804",
            "has type int4, not vector",
            "vector(n)",
        ),
        (
            "CREATE INDEX ON ambuild_refused USING cubelet (bare \
             halfvec_l2_ops)",
            "42P16",
            "undeclared vector dimension",
            "halfvec(n)",
        ),
    ] {
        let error = sql_error(sql);
        assert_sql_error(
            &error,
            sqlstate,
            &["pg_cubelet: ", message],
        );
        assert_sql_hint(&error, hint);
        assert!(
            !error
                .hint
                .as_deref()
                .unwrap_or_default()
                .contains("FIRST column"),
            "{error:?}"
        );
    }
}

/// A vector column changed to a domain over its type keeps the index
/// as it is, with no rebuild. It takes inserts and finds them, and is
/// built again, by REINDEX and by `create_index`, over a domain over
/// a domain too.
#[pg_test]
fn a_vector_column_made_a_domain_keeps_its_index() {
    install_am_opclasses();
    run_sql("CREATE SCHEMA vec_domains");
    // Named as the other type is, to be told apart by what it holds.
    run_sql("CREATE DOMAIN vec_domains.halfvec AS VECTOR(8)");
    run_sql("CREATE DOMAIN vec_domains.inner_half AS HALFVEC(8)");
    run_sql(
        "CREATE DOMAIN vec_domains.vector AS vec_domains.inner_half",
    );
    let vectors = gaussian_mixture(229, 600, 8, 10, 2.0);
    for (table, ty, domain, opclass) in [
        ("vec_dom", "VECTOR", "halfvec", "vector_l2_ops"),
        ("vec_dom_half", "HALFVEC", "vector", "halfvec_l2_ops"),
    ] {
        let index = format!("{table}_idx");
        // `ty` is one of the literals above.
        run_sql(&format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding %s(8)
                )
            "#,
            &[&table, &ty],
        ));
        insert_more_vectors(table, &vectors, 1, vectors.len());
        run_sql(&format_sql(
            r#"
                CREATE INDEX %I ON %I
                USING cubelet (embedding %I)
                WITH (small_n_threshold = 100)
            "#,
            &[&index, &table, &opclass],
        ));
        let file = || {
            Spi::get_one_with_args::<pg_sys::Oid>(
                "SELECT pg_relation_filenode($1::REGCLASS)",
                &[index.as_str().into()],
            )
            .expect("filenode")
        };
        let built = file();

        run_sql(&format_sql(
            "ALTER TABLE %I ALTER COLUMN embedding TYPE \
             vec_domains.%I",
            &[&table, &domain],
        ));

        assert_eq!(file(), built, "{table}: not rebuilt");
        insert_more_vectors(table, &vectors, 0, 1);
        let finds = |index: &str, when: &str| {
            let query = format_sql(
                r#"
                    SELECT id
                    FROM %I
                    ORDER BY embedding <-> %L::%s
                    LIMIT 1
                "#,
                &[&table, &vector_literal(&vectors[0]), &ty],
            );
            run_sql("SET enable_seqscan = off");
            let plan = explain_lines(&query);
            let found = Spi::get_one::<i64>(&query);
            run_sql("SET enable_seqscan = on");
            let scan = format!("Index Scan using {index}");
            assert!(
                plan.iter().any(|l| l.contains(&scan)),
                "{when}: {plan:?}"
            );
            assert_eq!(found, Ok(Some(1)), "{table}, {when}");
        };
        finds(&index, "after ALTER TABLE");

        run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
        assert_ne!(file(), built, "{table}: rebuilt");
        assert!(!index_meta(&index).is_flat, "{table}");
        assert_eq!(index_meta(&index).dim, 8, "{table}");
        finds(&index, "after REINDEX");

        run_sql(&format_sql("DROP INDEX %I", &[&index]));
        let made = format!("{table}_made");
        run_sql(&format_sql(
            r#"
                SELECT cubelet.create_index(
                    %L,
                    'embedding',
                    metric => 'l2',
                    index_name => %L
                )
            "#,
            &[&table, &made],
        ));
        finds(&made, "after create_index");
    }
}

/// An index on a domain column is calibrated on queries of the
/// domain's base type or of the domain itself, found by its type and
/// dimension or named; a domain of another dimension is refused.
#[pg_test]
fn a_domain_column_is_calibrated_on_queries_of_its_type() {
    install_am_opclasses();
    run_sql("CREATE DOMAIN calq_half AS HALFVEC(8)");
    run_sql("CREATE DOMAIN calq_other AS HALFVEC(4)");
    run_sql(
        r#"
            CREATE TABLE calq_domain (
                id BIGINT PRIMARY KEY,
                embedding CALQ_HALF
            )
        "#,
    );
    let vectors = gaussian_mixture(233, 2_000, 8, 10, 2.0);
    insert_more_vectors("calq_domain", &vectors, 0, vectors.len());
    run_sql(
        r#"
            CREATE TABLE calq_domain_q AS
            SELECT
                embedding::HALFVEC(8) AS plain,
                embedding AS made
            FROM calq_domain
            WHERE
                id <= 200
        "#,
    );
    run_sql(
        r#"
            CREATE VIEW calq_domain_only AS
            SELECT made
            FROM calq_domain_q
        "#,
    );
    run_sql("CREATE TABLE calq_domain_other (made CALQ_OTHER)");

    let build = |queries: &str| {
        format_sql(
            r#"
                CREATE INDEX calq_domain_idx ON calq_domain
                USING cubelet (embedding halfvec_l2_ops)
                WITH (
                    small_n_threshold = 100,
                    calibration_queries = %L
                )
            "#,
            &[&queries],
        )
    };
    for queries in [
        "public.calq_domain_q(plain)",
        "public.calq_domain_q(made)",
        // The plain one, not ambiguous.
        "public.calq_domain_q",
        "public.calq_domain_only",
    ] {
        run_sql(&build(queries));

        let meta = index_meta("calq_domain_idx");
        assert_eq!(
            meta.calib_queries,
            crate::engine::metapage::QueriesSource::Table,
            "{queries}"
        );
        run_sql("DROP INDEX calq_domain_idx");
    }
    let error = sql_error(&build("public.calq_domain_other(made)"));
    assert_sql_error(&error, "42804", &["halfvec(4)", "halfvec(8)"]);
}

#[pg_test]
fn maintenance_auto_maintain_on_reindexes_past_threshold_and_resets_drift()
 {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    let table = "maint_round_reindex";
    // Lists grown to 1.3 times the rows they were built of.
    build_index_with_drift(table, 2, 1000, 300);
    let index = format!("{table}_idx");
    assert!(!index_meta(&index).is_flat);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.2)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");

    let reindexed = crate::maintain::run_round();
    assert_eq!(
        reindexed, 1,
        "one scheduled index over threshold must be reindexed this \
         round"
    );

    let (inserted, total, drift_fraction) = drift_of(&index);
    assert_eq!(
        inserted, 0,
        "REINDEX must reset inserted_since_build"
    );
    assert_eq!(
        total, 1300,
        "REINDEX must recount the full current table"
    );
    assert_eq!(drift_fraction, 0.0);
}

/// `table`'s `from..=to`th rows, as [`build_index_with_drift`]
/// names its columns.
fn insert_rows(
    table: &str,
    from: i64,
    to: i64,
) {
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %I (id, embedding)
                SELECT
                    g,
                    (
                    SELECT ARRAY_AGG(cos(g * 0.11 + i)::REAL)
                    FROM GENERATE_SERIES(1, 4) AS i
                )::VECTOR(4)
                FROM GENERATE_SERIES($1, $2) AS g
            "#,
            &[&table],
        ),
        &[from.into(), to.into()],
    )
    .expect("insert rows");
}

/// A flat index `{table}_idx` on no rows, under a
/// `small_n_threshold` of 10.
fn empty_flat_index(
    table: &str,
    temporary: bool,
) {
    let sql = if temporary {
        "CREATE TEMP TABLE %I (id BIGINT, embedding VECTOR(4)); \
         CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10)"
    } else {
        "CREATE TABLE %I (id BIGINT, embedding VECTOR(4)); CREATE \
         INDEX %I ON %I USING cubelet (embedding vector_l2_ops) \
         WITH (small_n_threshold = 10)"
    };
    let index = format!("{table}_idx");
    Spi::run(&format_sql(sql, &[&table, &index, &table]))
        .expect("an empty flat index");
}

/// [`empty_flat_index`], grown by inserts to twice its threshold.
/// The table's statistics are the caller's to make (`ANALYZE`).
fn outgrown_flat_index(
    table: &str,
    temporary: bool,
) {
    empty_flat_index(table, temporary);
    insert_rows(table, 1, 20);
}

/// `cubelet.index_maintenance`'s rows that `filter` keeps: SQL,
/// a literal or [`format_sql`]'s.
fn schedules_where(filter: &str) -> i64 {
    Spi::get_one::<i64>(&format_sql(
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
            WHERE
                %s
        "#,
        &[&filter],
    ))
    .expect("count the schedules")
    .unwrap()
}

/// The statements of [`crate::maintain::due_round`]'s rebuilds.
fn due_statements() -> Vec<String> {
    crate::maintain::due_round()
        .iter()
        .map(|d| d.statement().to_string())
        .collect()
}

/// A round schedules a flat index that inserts grew to twice its
/// `small_n_threshold`, in its own role's name, and the rebuild
/// makes it lists. Not a row short of that, nor with
/// `cubelet.auto_maintain` off.
#[pg_test]
fn a_round_schedules_and_rebuilds_an_outgrown_flat_index() {
    install_am_opclasses();
    let table = "maint_outgrown";
    let index = format!("{table}_idx");
    // 500 rows build flat under the default threshold of 1,000.
    build_index_with_drift(table, 31, 500, 1_499);
    let owner = format!("{table}_owner");
    Spi::run(&format_sql(
        r#"
            CREATE ROLE %I;

            ALTER TABLE %I OWNER TO %I;

            ANALYZE %I
        "#,
        &[&owner, &table, &owner, &table],
    ))
    .expect("an owner and a row estimate");
    let schedules = || {
        schedules_where(&format_sql(
            "index_relid = %L::REGCLASS AND growth_threshold = 2.5 \
             AND misfit_threshold = 0.03 AND scheduled_by = \
             CURRENT_USER::REGROLE",
            &[&index],
        ))
    };
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert!(due_statements().is_empty(), "1,999 rows");
    assert_eq!(crate::maintain::run_round(), 0, "1,999 rows");
    assert_eq!(schedules(), 0, "1,999 rows");

    Spi::run(&format_sql(
        r#"
            INSERT INTO %I
            VALUES
                (2000, '[1, 2, 3, 4]')
        "#,
        &[&table],
    ))
    .expect("the 2,000th row");
    Spi::run("SET cubelet.auto_maintain = off").expect("off");
    assert!(due_statements().is_empty(), "off");
    assert_eq!(crate::maintain::run_round(), 0, "off");
    assert_eq!(schedules(), 0, "off");
    assert!(index_meta(&index).is_flat);

    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 1);
    assert_eq!(schedules(), 1);
    assert!(!index_meta(&index).is_flat);
    let (inserted, total, _) = drift_of(&index);
    assert_eq!((inserted, total), (0, 2_000));
    // Scheduled now, as any other.
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(schedules(), 1);
}

/// The insert counter also counts rows deleted since, and a rebuild
/// of a small table leaves its index flat. A round schedules a flat
/// index only once its table holds, by its statistics, the
/// threshold a rebuild builds under, which `ALTER INDEX` raises.
#[pg_test]
fn a_round_schedules_no_flat_index_that_would_stay_flat() {
    install_am_opclasses();
    for table in [
        "stay_uncounted",
        "stay_drained",
        "stay_raised",
        "stay_grown",
    ] {
        outgrown_flat_index(table, false);
    }
    Spi::run(
        r#"
            DELETE FROM stay_drained
            WHERE
                id > 5;

            ANALYZE stay_drained;

            ANALYZE stay_raised;

            ANALYZE stay_grown;

            ALTER INDEX stay_raised_idx SET (small_n_threshold = 100)
        "#,
    )
    .expect("row estimates of 5, 20 and 20, and a threshold");
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    let due = due_statements();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].ends_with(".stay_grown_idx"), "{due:?}");
    assert_eq!(schedules_where("TRUE"), 1, "only the grown one");
    assert_eq!(crate::maintain::run_round(), 1);
    assert_eq!(schedules_where("TRUE"), 1, "only the grown one");
    for flat in ["stay_uncounted", "stay_drained", "stay_raised"] {
        assert!(index_meta(&format!("{flat}_idx")).is_flat, "{flat}");
    }
    assert!(!index_meta("stay_grown_idx").is_flat);

    // Counted now.
    Spi::run("ANALYZE stay_uncounted").expect("a row estimate");
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("stay_uncounted_idx").is_flat);
}

/// Rolled-back inserts count for the index, and rows without a
/// vector for the table, but a rebuild finds neither. A round
/// schedules the index of a table that holds the threshold's worth
/// of vectors, where a rebuild makes lists, and not one a row short,
/// where it stays flat.
#[pg_test]
fn a_round_goes_by_the_rows_a_rebuild_finds() {
    install_am_opclasses();
    for (table, kept) in [("edge_at", 10), ("edge_below", 9)] {
        empty_flat_index(table, false);
        insert_rows(table, 1, kept);
        Spi::run(&format_sql(
            r#"
                DO $$ BEGIN INSERT INTO %I SELECT g,
                    array_fill(g::REAL,
                    ARRAY[4])::VECTOR(4) FROM generate_series(%L,
                    20) g; RAISE EXCEPTION 'undone'; EXCEPTION
                    WHEN raise_exception THEN NULL; END $$;

                INSERT INTO %I
                SELECT
                    g,
                    NULL
                FROM GENERATE_SERIES(101, 130) AS g;

                ANALYZE %I
            "#,
            &[&table, &(kept + 1), &table, &table],
        ))
        .expect("inserts rolled back, rows without a vector");
        let (inserted, ..) = drift_of(&format!("{table}_idx"));
        assert_eq!(inserted, 20, "{table}: 20 vectors inserted");
    }
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    assert_eq!(crate::maintain::run_round(), 1);
    assert_eq!(schedules_where("TRUE"), 1, "only the one at 10");
    assert!(!index_meta("edge_at_idx").is_flat);
    assert!(index_meta("edge_below_idx").is_flat);
    // As a rebuild by hand leaves it.
    Spi::run("REINDEX INDEX edge_below_idx").expect("reindex");
    assert!(index_meta("edge_below_idx").is_flat);
}

/// The worker's schedule is none for an index made invalid since
/// the round listed it (a `DROP INDEX CONCURRENTLY` under way), and
/// leaves one made meanwhile as it is.
#[pg_test]
fn the_workers_schedule_spares_an_invalid_or_scheduled_index() {
    install_am_opclasses();
    for table in ["late_invalid", "late_scheduled", "late_plain"] {
        outgrown_flat_index(table, false);
    }
    Spi::run(
        r#"
            UPDATE pg_catalog.pg_index
            SET
                indisvalid = FALSE
            WHERE
                indexrelid = 'late_invalid_idx'::REGCLASS;

            SELECT cubelet.schedule_maintenance('late_scheduled_idx',
                9)
        "#,
    )
    .expect("an invalid index and a schedule");
    let schedule = |index: &str| {
        crate::maintain::schedule_by_worker(am_format_oid(index))
    };

    assert_eq!(schedule("late_invalid_idx"), None);
    assert_eq!(schedule("late_scheduled_idx"), None);
    assert_eq!(schedules_where("growth_threshold = 9"), 1);
    assert_eq!(schedules_where("TRUE"), 1);
    let name = schedule("late_plain_idx").expect("scheduled");
    assert!(name.ends_with("late_plain_idx"), "{name}");
    assert_eq!(
        schedules_where(
            "index_relid = 'late_plain_idx'::REGCLASS AND \
             growth_threshold = 2.5 AND misfit_threshold = 0.03"
        ),
        1
    );
}

/// A rebuild that leaves a flat index flat changes nothing, and
/// its records have no centroid to fit. A round rebuilds a
/// scheduled one only once inserts have grown it to twice its
/// threshold, and not while the table's statistics say the
/// rebuild would stay flat; without statistics it goes by the
/// index's own count.
#[pg_test]
fn a_round_rebuilds_a_scheduled_flat_index_only_into_lists() {
    install_am_opclasses();
    empty_flat_index("wait_small", false);
    insert_rows("wait_small", 1, 19);
    let tables = [
        "wait_small",
        "wait_drained",
        "wait_uncounted",
        "wait_grown",
    ];
    for table in &tables[1..] {
        outgrown_flat_index(table, false);
    }
    Spi::run(
        r#"
            DELETE FROM wait_drained
            WHERE
                id > 5;

            ANALYZE wait_small;

            ANALYZE wait_drained;

            ANALYZE wait_grown
        "#,
    )
    .expect("statistics of 19, 5 and 20 rows");
    for table in tables {
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[format!("{table}_idx").into()],
        )
        .expect("schedule_maintenance");
    }
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    let mut due = due_statements();
    due.sort();
    assert_eq!(due.len(), 2, "{due:?}");
    assert!(due[0].ends_with(".wait_grown_idx"), "{due:?}");
    assert!(due[1].ends_with(".wait_uncounted_idx"), "{due:?}");
    // Checked, as one below its thresholds is, whatever its drift.
    assert_eq!(
        schedules_where(
            "last_checked_at IS NOT NULL AND attempts = 0 AND \
             last_drift_fraction > 0.2 AND last_maintained_at IS NULL"
        ),
        2
    );
    assert_eq!(crate::maintain::run_round(), 2);
    for (table, flat) in tables.iter().zip([true, true, false, false])
    {
        let index = format!("{table}_idx");
        assert_eq!(index_meta(&index).is_flat, flat, "{table}");
    }
    assert_eq!(drift_of("wait_small_idx").0, 19, "not rebuilt");

    insert_rows("wait_small", 20, 20);
    assert_eq!(crate::maintain::run_round(), 1, "its 20th row");
    assert!(!index_meta("wait_small_idx").is_flat);
}

/// Under a `small_n_threshold` of zero only a table without a live
/// row builds flat, and no insert warns. A round rebuilds that
/// index too, scheduled or found, once the table has rows.
#[pg_test]
fn a_round_rebuilds_a_flat_index_built_under_zero() {
    install_am_opclasses();
    for table in ["zero_scheduled", "zero_found"] {
        Spi::run(&format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT,
                    embedding VECTOR(4)
                );

                CREATE INDEX %I ON %I
                    USING cubelet (embedding vector_l2_ops) WITH
                    (small_n_threshold = 0)
            "#,
            &[&table, &format!("{table}_idx"), &table],
        ))
        .expect("an empty index");
        assert!(index_meta(&format!("{table}_idx")).is_flat);
        insert_rows(table, 1, 20);
    }
    Spi::run(
        r#"
            SELECT cubelet.schedule_maintenance('zero_scheduled_idx');

            ANALYZE zero_found
        "#,
    )
    .expect("a schedule, and statistics for the other");
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    assert_eq!(crate::maintain::run_round(), 2);
    assert!(!index_meta("zero_scheduled_idx").is_flat);
    assert!(!index_meta("zero_found_idx").is_flat);
    assert_eq!(schedules_where("TRUE"), 2);
}

/// A table whose rows are all dead builds flat however many they
/// are: past twice its threshold from its build. A round rebuilds
/// that index, which stays flat, only after the threshold's worth
/// of inserts, whatever its drift.
#[pg_test]
fn a_round_spaces_the_rebuilds_of_an_index_of_dead_rows() {
    install_am_opclasses();
    outgrown_flat_index("dead", false);
    Spi::run(
        r#"
            DELETE FROM dead;

            REINDEX INDEX dead_idx;

            SELECT cubelet.schedule_maintenance('dead_idx')
        "#,
    )
    .expect("an index of 20 dead rows, scheduled");
    assert!(index_meta("dead_idx").is_flat);
    assert_eq!(drift_of("dead_idx"), (0, 20, 0.0));
    let undone = |from: i64, to: i64| {
        Spi::run(&format_sql(
            "DO $$ BEGIN INSERT INTO dead SELECT g, \
             array_fill(g::REAL, ARRAY[4])::VECTOR(4) FROM \
             generate_series(%L::INT, %L::INT) g; RAISE EXCEPTION \
             'undone'; EXCEPTION WHEN raise_exception THEN NULL; END \
             $$",
            &[&from, &to],
        ))
        .expect("inserts rolled back");
    };
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    undone(21, 29);
    assert!(drift_of("dead_idx").2 > 0.2, "9 inserts on 20 rows");
    assert_eq!(crate::maintain::run_round(), 0, "9 inserts");
    undone(30, 30);
    assert_eq!(crate::maintain::run_round(), 1, "the 10th");
    assert!(index_meta("dead_idx").is_flat, "no live row");
    assert_eq!(drift_of("dead_idx").0, 0, "rebuilt");
}

/// A round remembers that an unscheduled index holds lists, until
/// a rebuild gives it another file: that can make it flat.
#[pg_test]
fn a_round_asks_a_rebuilt_index_again() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE asked (
                id BIGINT,
                embedding VECTOR(4)
            );

            CREATE INDEX asked_idx ON asked
                USING cubelet (embedding vector_l2_ops) WITH
                (small_n_threshold = 10)
        "#,
    )
    .expect("an empty index");
    insert_rows("asked", 1, 20);
    Spi::run("REINDEX INDEX asked_idx").expect("lists");
    assert!(!index_meta("asked_idx").is_flat);
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 0, "lists");

    Spi::run(
        r#"
            ALTER INDEX asked_idx SET (small_n_threshold = 30);

            REINDEX INDEX asked_idx
        "#,
    )
    .expect("flat, in another file");
    assert!(index_meta("asked_idx").is_flat);
    insert_rows("asked", 21, 60);
    Spi::run("ANALYZE asked").expect("a row estimate");
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("asked_idx").is_flat);
}

/// A round schedules no index it could not rebuild or read: not an
/// invalid one (a rebuild's copy), a temporary table's (the worker
/// reads none) or one of a format this build cannot read. Nor does
/// `cubelet.doctor()` name one.
#[pg_test]
fn a_round_passes_over_an_index_it_cannot_schedule() {
    install_am_opclasses();
    for table in ["pass_invalid", "pass_unreadable", "pass_plain"] {
        outgrown_flat_index(table, false);
    }
    outgrown_flat_index("pass_temp", true);
    Spi::run(
        r#"
            ANALYZE pass_invalid;

            ANALYZE pass_unreadable;

            ANALYZE pass_plain;

            ANALYZE pass_temp;

            UPDATE pg_catalog.pg_index
            SET
                indisvalid = FALSE
            WHERE
                indexrelid = 'pass_invalid_idx'::REGCLASS
        "#,
    )
    .expect("row estimates and an invalid index");
    am_format_set("pass_unreadable_idx", 1);
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    let (status, detail, _) = doctor_check(&doctor_rows(), "worker");
    assert_eq!(status, "warn", "{detail}");
    assert!(detail.contains("pass_plain_idx"), "{detail}");
    for passed in ["pass_invalid", "pass_unreadable", "pass_temp"] {
        assert!(!detail.contains(passed), "{detail}");
    }

    let due = due_statements();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].ends_with(".pass_plain_idx"), "{due:?}");
    let plain = "index_relid = 'pass_plain_idx'::REGCLASS";
    assert_eq!(schedules_where(plain), 1);
    assert_eq!(schedules_where("TRUE"), 1, "only the plain one");

    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("pass_plain_idx").is_flat);
    assert_eq!(schedules_where("TRUE"), 1, "only the plain one");
}

/// Scheduling an outgrown flat index changes no schedule there
/// is: one its owner scheduled keeps its thresholds, which a flat
/// index is rebuilt without, and a parked one stays parked. An
/// index of lists gets none.
#[pg_test]
fn a_round_schedules_only_an_unscheduled_flat_index() {
    install_am_opclasses();
    // Flat and outgrown, and lists grown to 1.3 times their build.
    build_index_with_drift("keep_high", 33, 500, 1_500);
    build_index_with_drift("keep_lists", 34, 1_000, 300);
    outgrown_flat_index("keep_parked", false);
    Spi::run(
        r#"
            ANALYZE keep_high;

            ANALYZE keep_lists;

            ANALYZE keep_parked;

            SELECT
                cubelet.schedule_maintenance('keep_high_idx', 9),
                cubelet.schedule_maintenance('keep_parked_idx');

            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
            WHERE
                index_relid = 'keep_parked_idx'::REGCLASS
        "#,
    )
    .expect("row estimates and two schedules, one parked");
    Spi::run("SET cubelet.auto_maintain = on").expect("on");

    let due = due_statements();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].ends_with(".keep_high_idx"), "{due:?}");
    assert_eq!(crate::maintain::run_round(), 1);
    assert_eq!(
        schedules_where(
            "index_relid = 'keep_high_idx'::REGCLASS AND \
             growth_threshold = 9 AND NOT queue_parked"
        ),
        1
    );
    assert_eq!(
        schedules_where(
            "index_relid = 'keep_parked_idx'::REGCLASS AND \
             queue_parked"
        ),
        1
    );
    assert_eq!(schedules_where("TRUE"), 2, "none for the lists");
    assert!(index_meta("keep_parked_idx").is_flat);
    for lists in ["keep_high_idx", "keep_lists_idx"] {
        assert!(!index_meta(lists).is_flat, "{lists}");
    }
}

#[pg_test]
fn maintenance_threshold_not_reached_skips_reindex() {
    install_am_opclasses();
    let table = "maint_threshold_not_met";
    // Grown to 1.3 times its build.
    build_index_with_drift(table, 4, 1000, 300);

    // A threshold above the growth: must not fire.
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.5)",
        &[format!("{table}_idx").into()],
    )
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let reindexed = crate::maintain::run_round();
    assert_eq!(
        reindexed, 0,
        "growth below threshold must not reindex"
    );

    let (inserted, ..) = drift_of(&format!("{table}_idx"));
    assert_eq!(
        inserted, 300,
        "an unfired schedule must leave the counter untouched"
    );
}

/// The concurrent round rebuilds nothing itself: it returns the
/// indexes due and records the checks that found nothing due, and
/// an index this build cannot read as a failure.
#[pg_test]
fn due_round_returns_what_is_due_and_records_the_rest() {
    install_am_opclasses();
    // Grown to 1.3 times its build each.
    for (table, seed, threshold) in [
        ("due_past", 11, 1.2),
        ("due_short", 12, 1.5),
        ("due_unreadable", 13, 1.5),
    ] {
        build_index_with_drift(table, seed, 1000, 300);
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS, $2)",
            &[format!("{table}_idx").into(), threshold.into()],
        )
        .expect("schedule_maintenance");
    }
    am_format_set("due_unreadable_idx", 1);
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let mut due: Vec<String> = crate::maintain::due_round()
        .iter()
        .map(|d| d.statement().to_string())
        .collect();
    due.sort();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].ends_with(".due_past_idx"), "{due:?}");
    for table in ["due_past", "due_short"] {
        let (inserted, ..) = drift_of(&format!("{table}_idx"));
        assert_eq!(inserted, 300, "{table}: nothing rebuilt");
    }
    let checked = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
            WHERE
                last_checked_at IS NOT NULL
                AND attempts = 0
        "#,
    )
    .expect("read the schedules")
    .unwrap();
    assert_eq!(checked, 1, "only the check below threshold recorded");
    let failed = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
            WHERE
                index_relid = 'due_unreadable_idx'::REGCLASS
                AND attempts = 1
                AND last_error LIKE '%REINDEX it%'
        "#,
    )
    .expect("read the schedules")
    .unwrap();
    assert_eq!(failed, 1, "the unreadable one is a failure");
}

/// Off, parked and gone: the concurrent round returns nothing.
#[pg_test]
fn due_round_skips_off_parked_and_gone_schedules() {
    install_am_opclasses();
    for (table, seed) in [("due_parked", 14), ("due_gone", 15)] {
        build_index_with_drift(table, seed, 1000, 300);
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.2)",
            &[format!("{table}_idx").into()],
        )
        .expect("schedule_maintenance");
    }
    Spi::run("SET cubelet.auto_maintain = off")
        .expect("disable auto_maintain");
    assert!(
        crate::maintain::due_round().is_empty(),
        "auto_maintain is off"
    );
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    Spi::run(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
            WHERE
                index_relid = 'due_parked_idx'::REGCLASS
        "#,
    )
    .expect("park");
    Spi::run("DROP INDEX due_gone_idx").expect("drop");
    assert!(crate::maintain::due_round().is_empty());
    let rows = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM cubelet.index_maintenance
        "#,
    )
    .expect("count the schedules")
    .unwrap();
    assert_eq!(rows, 1, "the gone index's schedule was purged");
}

#[pg_test]
fn maintenance_auto_maintain_off_never_fires() {
    install_am_opclasses();
    let table = "maint_auto_off";
    // Grown to 1.3 times its build.
    build_index_with_drift(table, 5, 1000, 300);

    // A threshold below the growth: would fire if enabled.
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.2)",
        &[format!("{table}_idx").into()],
    )
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = off")
        .expect("disable auto_maintain");

    let reindexed = crate::maintain::run_round();
    assert_eq!(reindexed, 0, "auto_maintain=off must never reindex");

    let (inserted, ..) = drift_of(&format!("{table}_idx"));
    assert_eq!(
        inserted, 300,
        "a gated-off round must leave the counter untouched"
    );
}

#[pg_test]
fn maintenance_repeated_failures_park_then_reschedule_clears_it() {
    install_am_opclasses();
    let schema = "maint_park_schema";
    let table = format!("{schema}.maint_park_case");
    let owner_role = "maint_park_owner";

    // The REINDEX runs as the table's owner, so to fail it for real
    // the owner must lack something: `USAGE` on the index's schema,
    // which a fresh schema doesn't grant (unlike `public`).
    Spi::run(&format_sql("CREATE SCHEMA %I", &[&schema]))
        .expect("create schema");
    Spi::run(&format_sql("CREATE ROLE %I", &[&owner_role]))
        .expect("create role");

    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I.maint_park_case (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
        &[&schema],
    ))
    .expect("create table");
    // Grown to 1.3 times its build.
    let vectors = deterministic_clustered_vectors(6, 1300, 4, 5);
    bulk_insert_vectors(&table, &vectors[..1000]);
    Spi::run(&format_sql(
        "CREATE INDEX maint_park_case_idx ON %I.maint_park_case \
         USING cubelet (embedding vector_l2_ops)",
        &[&schema],
    ))
    .expect("create pg_cubelet index");
    insert_more_vectors(&table, &vectors, 1000, 1300);
    let index = format!("{schema}.maint_park_case_idx");
    Spi::run(&format_sql(
        "ALTER TABLE %I.maint_park_case OWNER TO %I",
        &[&schema, &owner_role],
    ))
    .expect("transfer table ownership");

    // Scheduling itself is done by this (superuser) test
    // connection — ownership transfer doesn't change
    // who's ALLOWED to schedule (the ownership check
    // bypasses for superuser, same as REINDEX's
    // own rule), only who the REINDEX actually runs as.
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.2)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let max_attempts = Spi::get_one::<i32>(
        r#"
            SELECT
                current_setting('cubelet.maintenance_max_attempts')
                ::INTEGER
        "#,
    )
    .expect("read maintenance_max_attempts")
    .expect("maintenance_max_attempts is never NULL");

    for i in 0..max_attempts {
        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 0,
            "attempt {i}: an owner lacking schema USAGE must never \
             actually reindex"
        );
    }

    let (attempts, queue_parked, last_error) =
        Spi::connect(|client| {
            let mut rows = client
                .select(
                    r#"
                        SELECT
                            attempts,
                            queue_parked,
                            last_error
                        FROM cubelet.index_maintenance
                        WHERE
                            index_relid = $1::REGCLASS
                    "#,
                    None,
                    &[index.as_str().into()],
                )
                .expect("read maintenance row");
            let row = rows.next().expect("maintenance row exists");
            (
                row.get_by_name::<i32, _>("attempts")
                    .unwrap()
                    .unwrap(),
                row.get_by_name::<bool, _>("queue_parked")
                    .unwrap()
                    .unwrap(),
                row.get_by_name::<String, _>("last_error").unwrap(),
            )
        });
    assert!(
        queue_parked,
        "must park after {max_attempts} consecutive failures \
         (attempts={attempts})"
    );
    assert!(
        last_error
            .as_deref()
            .unwrap_or("")
            .to_lowercase()
            .contains("permission denied"),
        "last_error = {last_error:?}"
    );

    // A parked schedule is skipped even though growth still clears
    // the threshold — the poison escape valve, not a
    // silent infinite retry.
    let reindexed = crate::maintain::run_round();
    assert_eq!(reindexed, 0, "a parked schedule must be skipped");

    // The operator fixes the actual underlying problem (grants
    // the owner schema USAGE), then re-schedules — the
    // one retry hatch this module has — which clears the
    // park, and the next round succeeds.
    Spi::run(&format_sql(
        "GRANT USAGE ON SCHEMA %I TO %I",
        &[&schema, &owner_role],
    ))
    .expect("grant schema usage — fixes the real underlying problem");
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.2)",
        &[index.as_str().into()],
    )
    .expect("re-schedule clears the park");
    let reindexed = crate::maintain::run_round();
    assert_eq!(
        reindexed, 1,
        "re-scheduling must clear the park and let the next round \
         reindex"
    );

    Spi::run(&format_sql("DROP SCHEMA %I CASCADE", &[&schema]))
        .expect("drop schema (and its table)");
    Spi::run(&format_sql("DROP ROLE %I", &[&owner_role]))
        .expect("drop role");
}

/// `cubelet.index_fit(index)`'s four columns.
fn fit_of(
    index: &str
) -> (Option<i64>, Option<i64>, Option<f64>, f64) {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.index_fit($1::REGCLASS)
                "#,
                None,
                &[index.into()],
            )
            .expect("index_fit query");
        let row = rows.next().expect("index_fit returned a row");
        (
            row.get_by_name::<i64, _>("records").unwrap(),
            row.get_by_name::<i64, _>("built_records").unwrap(),
            row.get_by_name::<f64, _>("growth").unwrap(),
            row.get_by_name::<f64, _>("mean_residual")
                .unwrap()
                .unwrap_or(f64::NAN),
        )
    })
}

/// A schedule's `column`, as text.
fn schedule_column(
    index: &str,
    column: &str,
) -> Option<String> {
    Spi::get_one_with_args::<String>(
        &format_sql(
            r#"
                SELECT %I::TEXT
                FROM cubelet.index_maintenance
                WHERE
                    index_relid = $1::REGCLASS
            "#,
            &[&column],
        ),
        &[index.into()],
    )
    .expect("read the schedule")
}

/// The records of every list, the build's count, their ratio and
/// their mean squared distance to their centroid: each row's to
/// the nearest centroid, as the build and the insert assign it.
/// NULLs for a flat index.
#[pg_test]
fn index_fit_counts_the_records_and_their_distance() {
    install_am_opclasses();
    build_index_with_drift("fit_lists", 41, 1000, 300);
    let (records, built, growth, mean) = fit_of("fit_lists_idx");
    assert_eq!((records, built), (Some(1300), Some(1000)));
    assert_eq!(growth, Some(1.3));
    let open = open_index_oid(am_format_oid("fit_lists_idx"));
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let directory =
        crate::engine::scan::cached_directory(index, &meta);
    let vectors = deterministic_clustered_vectors(41, 1300, 4, 5);
    // An insert passes over the lists the build left empty.
    let nearest = |v: &[f32]| {
        (0..directory.n_entries())
            .filter(|&i| {
                directory.list_head(i)
                    != crate::engine::metapage::INVALID_BLOCK
            })
            .map(|i| {
                v.iter()
                    .zip(directory.centroid(i))
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let exact = vectors.iter().map(|v| nearest(v)).sum::<f64>()
        / vectors.len() as f64;
    assert!((mean - exact).abs() < 1e-4 * exact, "{mean} {exact}");

    empty_flat_index("fit_flat", false);
    insert_rows("fit_flat", 1, 5);
    let (records, built, growth, mean) = fit_of("fit_flat_idx");
    assert_eq!((records, built, growth), (None, None, None));
    assert!(mean.is_nan(), "NULL");
}

/// Rows unlike the built ones make an index due long before its
/// drift says much: here a 26th of the rows. The rebuild clears
/// the read, and the next round reads the new file's baseline.
#[pg_test]
fn a_round_rebuilds_lists_that_rows_unlike_the_built_ones_reached() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "misfit_far";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 42, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");
    let file = schedule_column(&index, "baseline_file");
    assert!(file.is_some(), "a baseline");
    assert_eq!(schedule_column(&index, "last_misfit"), None);

    // 40 rows far from every built cluster: a fiftieth of 1,000 is
    // 20, so the next round reads the lists again.
    let mut vectors = deterministic_clustered_vectors(42, 1000, 4, 5);
    vectors.extend(
        (0..40)
            .map(|i| vec![30.0 + i as f32 * 0.01, 30.0, 30.0, 30.0]),
    );
    insert_more_vectors(table, &vectors, 1000, 1040);
    let (.., drift) = drift_of(&index);
    assert!(drift < 0.05, "{drift}");
    assert_eq!(crate::maintain::run_round(), 1, "misfit");
    assert_eq!(drift_of(&index).0, 0, "rebuilt");
    assert_eq!(schedule_column(&index, "last_misfit"), None);

    assert_eq!(crate::maintain::run_round(), 0, "a new baseline");
    assert_ne!(schedule_column(&index, "baseline_file"), file);
    assert_eq!(schedule_column(&index, "last_misfit"), None);
    assert_eq!(
        schedule_column(&index, "measured_at_inserted").as_deref(),
        Some("0")
    );
}

/// A finite vector of huge components overflows its `f32`
/// distance to infinity. The mean leaves that record out, so the
/// row makes no index due and the reads after it stay finite.
#[pg_test]
fn a_round_passes_over_a_record_whose_distance_overflowed() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "misfit_huge";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 46, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");

    let mut vectors = deterministic_clustered_vectors(46, 1020, 4, 5);
    vectors[1000] = vec![1e20, 0.0, 0.0, 0.0];
    insert_more_vectors(table, &vectors, 1000, 1020);
    assert!(fit_of(&index).3.is_finite());
    assert_eq!(
        Spi::get_one_with_args::<i64>(
            "SELECT overflowed FROM cubelet.index_fit($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("index_fit"),
        Some(1)
    );
    for round in 0..2 {
        assert_eq!(crate::maintain::run_round(), 0, "round {round}");
    }
    let misfit: f64 = schedule_column(&index, "last_misfit")
        .expect("a misfit")
        .parse()
        .expect("a number");
    assert!(misfit.is_finite() && misfit < 0.03, "{misfit}");
}

/// Rows that each sit on their centroid give an index a baseline
/// of 0, which a rebuild of such rows leaves again: misfit stays
/// unmeasured there, and growth decides.
#[pg_test]
fn a_round_measures_no_misfit_from_a_baseline_of_zero() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    Spi::run(
        r#"
            CREATE TABLE misfit_zero (
                id BIGINT,
                embedding VECTOR(4)
            );

            INSERT INTO misfit_zero
            SELECT
                g,
                ARRAY_FILL((g % 5)::REAL, ARRAY[4])::VECTOR(4)
            FROM GENERATE_SERIES(1, 1000) AS g;

            CREATE INDEX misfit_zero_idx ON misfit_zero
                USING cubelet (embedding vector_l2_ops);

            SELECT cubelet.schedule_maintenance('misfit_zero_idx')
        "#,
    )
    .expect("an index of five points, scheduled");
    assert_eq!(fit_of("misfit_zero_idx").3, 0.0, "premise");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");
    assert_eq!(
        schedule_column("misfit_zero_idx", "baseline_residual")
            .as_deref(),
        Some("0")
    );

    Spi::run(
        r#"
            INSERT INTO misfit_zero
            SELECT
                g,
                ARRAY_FILL(0.5::REAL, ARRAY[4])::VECTOR(4)
            FROM GENERATE_SERIES(1001, 1020) AS g
        "#,
    )
    .expect("rows between the points");
    assert_eq!(crate::maintain::run_round(), 0, "no misfit");
    assert_eq!(
        schedule_column("misfit_zero_idx", "last_misfit"),
        None
    );
    assert!(
        schedule_column("misfit_zero_idx", "last_growth").is_some(),
        "measured"
    );
}

/// `'infinity'` turns the misfit trigger off: rows far from every
/// built cluster, which make an index due at the default, do not.
#[pg_test]
fn an_infinite_misfit_threshold_rebuilds_nothing() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "misfit_off";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 48, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 2.5, \
         'infinity')",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");

    let mut vectors = deterministic_clustered_vectors(48, 1000, 4, 5);
    vectors.extend(
        (0..40)
            .map(|i| vec![30.0 + i as f32 * 0.01, 30.0, 30.0, 30.0]),
    );
    insert_more_vectors(table, &vectors, 1000, 1040);
    assert_eq!(crate::maintain::run_round(), 0, "misfit is off");
    let misfit: f64 = schedule_column(&index, "last_misfit")
        .expect("a misfit")
        .parse()
        .expect("a number");
    assert!(misfit > 0.03, "past the default: {misfit}");
}

/// A schedule whose baseline went missing on the same file reads
/// the lists again and takes one.
#[pg_test]
fn a_round_reads_a_missing_baseline_again() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let index = "misfit_unset_idx";
    build_index_with_drift("misfit_unset", 49, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");
    let baseline = schedule_column(index, "baseline_residual");
    assert!(baseline.is_some());
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                baseline_residual = NULL
            WHERE
                index_relid = $1::REGCLASS
        "#,
        &[index.into()],
    )
    .expect("lose the baseline");

    assert_eq!(crate::maintain::run_round(), 0, "no insert since");
    assert_eq!(schedule_column(index, "baseline_residual"), baseline);
}

/// No finite vector encodes to a NaN distance: `index_fit` names
/// the page that holds one rather than leave it out of the mean.
#[pg_test]
fn index_fit_refuses_a_nan_distance() {
    install_am_opclasses();
    build_index_with_drift("fit_nan", 47, 1000, 0);
    let ctid = Spi::get_one::<String>(
        "SELECT ctid::TEXT FROM fit_nan WHERE id = 1",
    )
    .expect("ctid")
    .expect("a row");
    let (block, offset) = ctid
        .trim_matches(|c| c == '(' || c == ')')
        .split_once(',')
        .expect("(block,offset)");
    let tid = crate::engine::heap::tid_of((
        block.parse().unwrap(),
        offset.parse().unwrap(),
    ));
    {
        let open = open_index_oid(am_format_oid("fit_nan_idx"));
        let index = open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(crate::engine::vacuum::test_overwrite_rnorm(
            index,
            &meta,
            tid,
            f32::NAN
        ));
    }
    let error =
        sql_error("SELECT * FROM cubelet.index_fit('fit_nan_idx')");
    assert!(error.message.contains("is NaN"), "{error:?}");
}

/// The `built` rows `build_index_with_drift` writes from `seed`,
/// then `far` rows far from every one of its clusters.
fn far_rows(
    seed: u64,
    built: usize,
    far: usize,
) -> Vec<Vec<f32>> {
    let mut vectors =
        deterministic_clustered_vectors(seed, built, 4, 5);
    vectors.extend(
        (0..far)
            .map(|i| vec![30.0 + i as f32 * 0.01, 30.0, 30.0, 30.0]),
    );

    vectors
}

/// A `REINDEX` by hand gives the index a new file: the next round
/// takes its baseline, and the old file's misfit decides nothing.
#[pg_test]
fn a_round_takes_a_new_baseline_after_a_reindex_by_hand() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "rebaseline";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 50, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 2.5, \
         'infinity')",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");
    insert_more_vectors(table, &far_rows(50, 1000, 40), 1000, 1040);
    assert_eq!(crate::maintain::run_round(), 0, "misfit is off");
    let file = schedule_column(&index, "baseline_file");
    let residual = schedule_column(&index, "baseline_residual");
    assert!(schedule_column(&index, "last_misfit").is_some());

    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("misfit on");
    Spi::run("REINDEX INDEX rebaseline_idx").expect("reindex");
    assert_eq!(crate::maintain::run_round(), 0, "a new baseline");
    assert_ne!(schedule_column(&index, "baseline_file"), file);
    assert_ne!(
        schedule_column(&index, "baseline_residual"),
        residual
    );
    assert_eq!(schedule_column(&index, "last_misfit"), None);
}

/// The concurrent round finds misfit as the plain one does, and
/// records the baseline of an index it finds not due.
#[pg_test]
fn due_round_finds_an_index_due_by_misfit() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "due_misfit";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 51, 1000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, \
         'infinity', 0.03)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert!(crate::maintain::due_round().is_empty(), "the baseline");
    assert!(schedule_column(&index, "baseline_file").is_some());

    insert_more_vectors(table, &far_rows(51, 1000, 40), 1000, 1040);
    let due: Vec<String> = crate::maintain::due_round()
        .iter()
        .map(|d| d.statement().to_string())
        .collect();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].ends_with(".due_misfit_idx"), "{due:?}");
    assert_eq!(drift_of(&index).0, 40, "nothing rebuilt");
}

/// `index_fit` counts the records VACUUM has not swept, which a
/// scan reads too.
#[pg_test]
fn index_fit_counts_dead_records() {
    install_am_opclasses();
    build_index_with_drift("fit_dead", 52, 1000, 0);
    Spi::run("DELETE FROM fit_dead WHERE id <= 500").expect("delete");
    let (records, built, growth, _) = fit_of("fit_dead_idx");
    assert_eq!(
        (records, built, growth),
        (Some(1000), Some(1000), Some(1.0))
    );
}

/// With both thresholds at `'infinity'` a round neither reads the
/// lists nor rebuilds; the growth trigger alone fires again once
/// it is set.
#[pg_test]
fn infinite_thresholds_read_and_rebuild_nothing() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let index = "both_off_idx";
    build_index_with_drift("both_off", 53, 1000, 2000);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, \
         'infinity', 'infinity')",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "growth 3 is off");
    assert_eq!(
        schedule_column(index, "baseline_file"),
        None,
        "no read"
    );

    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 2.5, \
         'infinity')",
        &[index.into()],
    )
    .expect("growth on");
    assert_eq!(crate::maintain::run_round(), 1, "growth 3");
}

/// Scheduling again keeps the baseline: the build it was read
/// after is the same.
#[pg_test]
fn a_new_schedule_keeps_the_baseline() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let index = "keep_baseline_idx";
    build_index_with_drift("keep_baseline", 54, 1000, 0);
    let schedule = |growth: f64| {
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS, $2)",
            &[index.into(), growth.into()],
        )
        .expect("schedule_maintenance")
    };
    schedule(2.5);
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");
    let columns =
        ["baseline_file", "baseline_residual", "last_growth"];
    let before = columns.map(|c| schedule_column(index, c));
    schedule(4.0);
    assert_eq!(columns.map(|c| schedule_column(index, c)), before);
    assert!(before.iter().all(Option::is_some), "{before:?}");
}

/// A round that cannot read an index (a flat verdict to leave it,
/// as for one whose lock is busy) keeps the last read of its file,
/// which a failed rebuild is retried by.
#[pg_test]
fn an_attempt_that_reads_nothing_keeps_the_last_read() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let index = "kept_read_idx";
    build_index_with_drift("kept_read", 55, 1000, 300);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "growth 1.3");
    let growth = Spi::get_one_with_args::<f64>(
        r#"
            SELECT growth
            FROM cubelet._maintenance_attempt(
                    $1::REGCLASS::OID,
                    FALSE,
                    FALSE
                )
        "#,
        &[index.into()],
    )
    .expect("an attempt told to leave the index");
    assert_eq!(growth, Some(1.3));
}

/// A NaN distance fails the worker's attempt like any read that
/// raises: it counts towards parking, and names the page.
#[pg_test]
fn a_round_records_a_nan_distance_as_a_failed_attempt() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    build_index_with_drift("round_nan", 56, 1000, 0);
    let ctid = Spi::get_one::<String>(
        "SELECT ctid::TEXT FROM round_nan WHERE id = 1",
    )
    .expect("ctid")
    .expect("a row");
    let (block, offset) = ctid
        .trim_matches(|c| c == '(' || c == ')')
        .split_once(',')
        .expect("(block,offset)");
    {
        let open = open_index_oid(am_format_oid("round_nan_idx"));
        let index = open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(crate::engine::vacuum::test_overwrite_rnorm(
            index,
            &meta,
            crate::engine::heap::tid_of((
                block.parse().unwrap(),
                offset.parse().unwrap(),
            )),
            f32::NAN
        ));
    }
    Spi::run("SELECT cubelet.schedule_maintenance('round_nan_idx')")
        .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(
        schedules_where(
            "attempts = 1 AND last_error LIKE '%is NaN%'"
        ),
        1
    );
}

/// Rows like the built ones in place of some of them leave the
/// index as it is, though its drift is past the 0.2 a schedule's
/// threshold was before misfit.
#[pg_test]
fn a_round_leaves_lists_that_rows_like_the_built_ones_replaced() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "misfit_like";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 43, 4000, 0);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "the baseline");

    let vectors = deterministic_clustered_vectors(43, 5600, 4, 5);
    Spi::run("DELETE FROM misfit_like WHERE id <= 1600")
        .expect("delete");
    insert_more_vectors(table, &vectors, 4000, 5600);
    let (.., drift) = drift_of(&index);
    assert!(drift > 0.2, "{drift}");
    assert_eq!(crate::maintain::run_round(), 0, "rows alike");
    let misfit: f64 = schedule_column(&index, "last_misfit")
        .expect("a misfit")
        .parse()
        .expect("a number");
    assert!(misfit.abs() < 0.03, "{misfit}");
}

/// Growth makes an index due at its threshold. Inserts below a
/// fiftieth of the built rows since the last read leave that read
/// standing.
#[pg_test]
fn a_round_rebuilds_lists_grown_to_the_threshold() {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    let table = "grown";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 44, 1000, 1490);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "2.49");
    assert_eq!(
        schedule_column(&index, "measured_at_inserted").as_deref(),
        Some("1490")
    );

    let vectors = deterministic_clustered_vectors(44, 2520, 4, 5);
    insert_more_vectors(table, &vectors, 2490, 2509);
    assert_eq!(crate::maintain::run_round(), 0, "19 rows: not read");
    assert_eq!(
        schedule_column(&index, "measured_at_inserted").as_deref(),
        Some("1490")
    );
    insert_more_vectors(table, &vectors, 2509, 2510);
    assert_eq!(crate::maintain::run_round(), 1, "2.51");
    assert_eq!(fit_of(&index).2, Some(1.0));
}

/// One row a schedule: its thresholds, a fresh drift read, and
/// the growth and misfit of the last round's read, none before.
#[pg_test]
fn maintenance_status_reports_scheduled_indexes() {
    install_am_opclasses();
    let table = "maint_status_case";
    build_index_with_drift(table, 7, 1000, 300);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.5, \
         0.05)",
        &[format!("{table}_idx").into()],
    )
    .expect("schedule_maintenance");
    let status = || {
        Spi::connect(|client| {
            let mut rows = client
                .select(
                    r#"
                        SELECT *
                        FROM cubelet.maintenance_status()
                    "#,
                    None,
                    &[],
                )
                .expect("maintenance_status query");
            let row = rows
                .next()
                .expect("maintenance_status returned a row");
            let get =
                |name: &str| row.get_by_name::<f64, _>(name).unwrap();
            (
                row.get_by_name::<String, _>("index_name")
                    .unwrap()
                    .unwrap(),
                [get("growth_threshold"), get("misfit_threshold")],
                row.get_by_name::<i64, _>("inserted_since_build")
                    .unwrap(),
                row.get_by_name::<i64, _>("total").unwrap(),
                get("drift_fraction"),
                [get("growth"), get("misfit")],
                row.get_by_name::<bool, _>("queue_parked")
                    .unwrap()
                    .unwrap(),
            )
        })
    };

    let (
        index_name,
        thresholds,
        inserted,
        total,
        drift,
        read,
        parked,
    ) = status();
    assert_eq!(index_name, format!("{table}_idx"));
    assert_eq!(thresholds, [Some(1.5), Some(0.05)]);
    assert_eq!(inserted, Some(300));
    assert_eq!(total, Some(1300));
    assert!(drift.is_some_and(|f| (f - 0.230769).abs() < 1e-5));
    assert_eq!(read, [None, None], "not read yet");
    assert!(!parked);

    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 0, "below 1.5");
    let (.., [growth, misfit], _) = status();
    assert_eq!(growth, Some(1.3));
    assert_eq!(misfit, None, "the first read is the baseline");
}

/// A schedule left on an invalid `<index>_ccold` moves only to the
/// one valid, unscheduled index of its definition that took the
/// name, clipped or not.
#[pg_test]
fn a_ccold_schedule_moves_only_to_its_own_replacement() {
    install_am_opclasses();
    let long = format!("ccold_long_idx_{}", "x".repeat(45));
    assert_eq!(long.len(), 60);
    // (table, index, the replacement's opclass, the replacement
    // already scheduled, moves)
    let cases = [
        ("ccold_t1", "ccold_ok_idx", "vector_l2_ops", false, true),
        ("ccold_t2", "ccold_taken_idx", "vector_l2_ops", true, false),
        (
            "ccold_t3",
            "ccold_other_idx",
            "vector_cosine_ops",
            false,
            false,
        ),
        ("ccold_t4", long.as_str(), "vector_l2_ops", false, true),
    ];
    let mut olds = Vec::new();
    for (table, index, opclass, taken, _) in cases {
        build_index_with_drift(table, 21, 200, 1);
        // Postgres clips the name so `_ccold` fits in 63 bytes.
        let old = format!("{}_ccold", &index[..index.len().min(57)]);
        for sql in [
            format_sql(
                "ALTER INDEX %I RENAME TO %I",
                &[&format!("{table}_idx"), &index],
            ),
            format_sql(
                "SELECT cubelet.schedule_maintenance(%L)",
                &[&index],
            ),
            format_sql(
                "ALTER INDEX %I RENAME TO %I",
                &[&index, &old],
            ),
            format_sql(
                r#"
                    UPDATE pg_index
                    SET
                        indisvalid = FALSE
                    WHERE
                        indexrelid = %L::REGCLASS
                "#,
                &[&old],
            ),
            format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding %I)",
                &[&index, &table, &opclass],
            ),
        ] {
            Spi::run(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        if taken {
            Spi::run_with_args(
                "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
                &[index.into()],
            )
            .expect("schedule the replacement");
        }
        olds.push(old);
    }
    // Moved even with maintenance off: the user may drop `_ccold`.
    Spi::run("SET cubelet.auto_maintain = off").expect("off");
    crate::maintain::due_round();
    let keyed = |index: &str| {
        Spi::get_one_with_args::<i64>(
            r#"
                SELECT COUNT(*)
                FROM cubelet.index_maintenance
                WHERE
                    index_relid = $1::REGCLASS
            "#,
            &[index.into()],
        )
        .expect("count")
        .unwrap()
    };

    for ((_, index, _, taken, moves), old) in cases.iter().zip(&olds)
    {
        assert_eq!(keyed(old), i64::from(!moves), "{old}");
        assert_eq!(
            keyed(index),
            i64::from(*moves || *taken),
            "{index}"
        );
    }
}
