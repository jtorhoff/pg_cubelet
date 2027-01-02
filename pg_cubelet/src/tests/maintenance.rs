// ===================================================================
// Worker-driven maintenance for the engine
// (`maintain/`) — drift metric, schedule_maintenance, and
// auto_maintain-gated REINDEX. `crate::maintain::run_round` is
// called directly (Rust-internal — no SQL surface).
// ===================================================================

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

/// A round that cannot read an index without a schedule names it as
/// SQL takes it, for the REINDEX its WARNING asks for.
#[pg_test]
fn an_unread_index_is_named_as_sql_takes_it() {
    am_format_native("meta_named", true);
    run_sql(
        r#"
            ALTER INDEX meta_named_idx RENAME TO "Bad Idx";

            SET cubelet.auto_maintain = on
        "#,
    );
    crate::maintain::TEST_FAIL_ONCE.set(true);
    let (_, reports) = capture_reports(crate::maintain::run_round);
    let warning = reports
        .iter()
        .find(|r| r.message.contains("reading index"))
        .unwrap_or_else(|| panic!("{reports:?}"));

    assert!(
        warning.message.contains("index public.\"Bad Idx\" failed"),
        "{}",
        warning.message
    );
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

/// Points `{table}_idx`'s record of row `from` at row `to`, one it
/// was not built from.
fn point_record_at(
    table: &str,
    from: i64,
    to: i64,
) {
    let tid = |id: i64| {
        let ctid = Spi::get_one_with_args::<String>(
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
        .expect("row exists");
        let (block, offset) = ctid
            .trim_matches(|c| c == '(' || c == ')')
            .split_once(',')
            .expect("(block,offset)");

        crate::engine::heap::tid_of((
            block.parse().unwrap(),
            offset.parse().unwrap(),
        ))
    };
    let open = open_index_oid(am_format_oid(&format!("{table}_idx")));
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    assert!(crate::engine::vacuum::test_overwrite_tid(
        index,
        &meta,
        tid(from),
        tid(to)
    ));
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

/// A flat index's scan too refuses a row whose vector has another
/// dimension than the index: 22000 naming its ctid, not scored on
/// the components it has. A `halfvec`'s FP16s are not read in place
/// either.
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
        point_record_at(&table, 1, 100000);

        let error = sql_error(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[1,2,3,4]'
                LIMIT 1
            "#,
            &[&table],
        ));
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
        assert_sql_hint(
            &error,
            &format_sql("WHERE ctid = %L", &[&ctid]),
        );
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
        assert!(!index_meta(&index).is_flat(), "{table}");
        assert_eq!(index_meta(&index).dim, 8, "{table}");
        finds(&index, "after REINDEX");

        run_sql(&format_sql("DROP INDEX %I", &[&index]));
        let made = format!("{table}_made");
        Spi::run_with_args(
            r#"
                SELECT cubelet.create_index(
                    $1::REGCLASS,
                    'embedding',
                    metric => 'l2',
                    index_name => $2
                )
            "#,
            &[table.into(), made.as_str().into()],
        )
        .expect("create_index");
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
    build_index_with_drift(table, 2, 1000, 300);
    let index = format!("{table}_idx");
    assert!(!index_meta(&index).is_flat());
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    owe(&index);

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

/// A role whose name needs quotes schedules in its own name. Cast
/// to `REGROLE`, a name is read as SQL reads one: folded to lower
/// case, split at a dot, or taken for an oid.
#[pg_test]
fn schedule_maintenance_records_a_role_whose_name_needs_quotes() {
    install_am_opclasses();
    let table = "maint_quoted_role";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 37, 200, 0);
    for role in ["MaintFolded", "Maint Quoted.Role", "20270101"] {
        Spi::run(&format_sql(
            r#"
                CREATE ROLE %I SUPERUSER;

                SET ROLE %I
            "#,
            &[&role, &role],
        ))
        .expect("the role");
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("schedule_maintenance");
        Spi::run("RESET ROLE").expect("RESET ROLE");
        assert_eq!(
            schedules_where(&format_sql(
                "index_relid = %L::REGCLASS AND \
                 pg_catalog.pg_get_userbyid(scheduled_by) = %L",
                &[&index, &role],
            )),
            1,
            "scheduled by {role}"
        );
    }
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
            "index_relid = %L::REGCLASS AND debt_threshold = 1 AND \
             scheduled_by = CURRENT_USER::REGROLE",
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
    assert!(index_meta(&index).is_flat());

    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 1);
    assert_eq!(schedules(), 1);
    assert!(!index_meta(&index).is_flat());
    let (inserted, total, _) = drift_of(&index);
    assert_eq!((inserted, total), (0, 2_000));
    // Scheduled now, as any other.
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(schedules(), 1);
}

/// The WARNINGs of a round, of either kind of rebuild, that say an
/// index is due, each with its HINT. The round rebuilds none.
fn due_warnings(concurrently: bool) -> Vec<(String, String)> {
    let ((), reports) = capture_reports(|| {
        if concurrently {
            assert!(due_statements().is_empty());
        } else {
            assert_eq!(crate::maintain::run_round(), 0);
        }
    });

    reports
        .into_iter()
        .filter(|r| {
            r.elevel == pg_sys::WARNING as i32
                && r.message.contains("is due for a rebuild")
        })
        .map(|r| (r.message, r.hint))
        .collect()
}

/// Sets the debt of `index`'s schedule: one searches could run up.
fn set_debt(
    index: &str,
    debt: f64,
) {
    owe(index);
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                debt = $2
            WHERE
                index_relid = $1::REGCLASS
        "#,
        &[index.into(), debt.into()],
    )
    .expect("set the debt");
}

/// A round leaves an index whose searches ran up a debt as it is
/// and warns: once, and again when the debt has doubled, the index
/// is scheduled anew or its next file is due. It is still
/// recalibrated, as no rebuild does that.
#[pg_test]
fn an_index_in_debt_is_warned_of_and_not_rebuilt() {
    install_am_opclasses();
    let index = "warn_due_idx";
    build_index_with_drift("warn_due", 2, 1000, 300);
    let schedule = || {
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.into()],
        )
        .expect("schedule_maintenance")
    };
    schedule();
    assert!(due_warnings(true).is_empty(), "no debt yet");
    set_debt(index, 5.0);

    let warned = due_warnings(true);
    assert_eq!(warned.len(), 1, "{warned:?}");
    let (message, hint) = &warned[0];
    assert!(message.contains(index), "{message}");
    assert!(message.contains("read 5.0 rebuilds'"), "{message}");
    assert!(
        hint.contains("REINDEX INDEX CONCURRENTLY")
            && hint.contains(index),
        "{hint}"
    );
    assert_eq!(drift_of(index).0, 300, "not rebuilt");
    assert_eq!(
        schedules_where("calibrated_inserted = 300"),
        1,
        "300 of 1,300 rows are new"
    );
    assert!(due_warnings(true).is_empty(), "said");
    assert!(due_warnings(false).is_empty(), "said");

    set_debt(index, 9.9);
    assert!(due_warnings(false).is_empty(), "not twice the debt");
    set_debt(index, 10.0);
    assert_eq!(due_warnings(false).len(), 1, "twice the debt");
    assert!(due_warnings(false).is_empty(), "said");
    schedule();
    assert_eq!(due_warnings(false).len(), 1, "scheduled anew");

    run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
    assert!(due_warnings(false).is_empty(), "rebuilt");
    set_debt(index, 5.0);
    assert_eq!(due_warnings(false).len(), 1, "its next file");
}

/// A flat index larger than `cubelet.auto_rebuild_at` has the worker
/// rebuild is scheduled as ever, and warned of once.
#[pg_test]
fn an_outgrown_flat_index_past_the_sizes_is_warned_of() {
    install_am_opclasses();
    outgrown_flat_index("warn_grown", false);
    run_sql("ANALYZE warn_grown");
    // 20 rows: more than twice 9.
    run_sql("SET cubelet.auto_rebuild_at = '5, 9'");

    let warned = due_warnings(true);
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(warned[0].0.contains("warn_grown_idx"), "{warned:?}");
    assert!(index_meta("warn_grown_idx").is_flat());
    assert_eq!(
        schedules_where("index_relid = 'warn_grown_idx'::REGCLASS"),
        1
    );
    for concurrently in [true, false] {
        assert!(due_warnings(concurrently).is_empty(), "said");
    }

    run_sql("SET cubelet.auto_rebuild_at = '10'");
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("warn_grown_idx").is_flat());
}

/// A round rebuilds an index with lists once it has passed a size
/// and doubled, by the statistics too, searched or not: once a
/// size. One that passed the largest size by far it warns of.
#[pg_test]
fn a_round_rebuilds_an_index_that_grew_past_a_size() {
    install_am_opclasses();
    let index = "sized_idx";
    build_index_with_drift("sized", 71, 1000, 999);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    run_sql("ANALYZE sized");
    run_sql("SET cubelet.auto_rebuild_at = '1500, 3000'");
    assert_eq!(crate::maintain::run_round(), 0, "1,999 of 1,000");

    insert_rows("sized", 2_000, 2_001);
    assert_eq!(crate::maintain::run_round(), 0, "not in the stats");
    run_sql("ANALYZE sized; SET cubelet.auto_rebuild_at = '900'");
    assert_eq!(crate::maintain::run_round(), 0, "past no size");
    run_sql("SET cubelet.auto_rebuild_at = '1500, 3000'");
    let due = due_statements();
    assert_eq!(due.len(), 1, "{due:?}");
    assert!(due[0].contains(index), "{due:?}");
    assert_eq!(crate::maintain::run_round(), 1, "past 1,500");
    assert_eq!(drift_of(index).0, 0);
    assert_eq!(crate::maintain::run_round(), 0, "once");

    // Past 3,000, and more than twice that.
    insert_rows("sized", 2_002, 6_050);
    run_sql(
        r#"
            ANALYZE sized;

            UPDATE cubelet.index_maintenance
            SET
                ledger_file = NULL
        "#,
    );
    let warned = due_warnings(true);
    assert_eq!(warned.len(), 1, "{warned:?}");
    assert!(
        warned[0].0.contains("doubled since its last build"),
        "{warned:?}"
    );
    assert!(due_warnings(false).is_empty(), "said");
    assert_eq!(
        schedules_where("ledger_file IS NOT NULL"),
        1,
        "still tested"
    );

    // An infinite threshold opts out.
    run_sql("SET cubelet.auto_rebuild_at = '4000'");
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, \
         'infinity')",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 0, "opted out");
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.into()],
    )
    .expect("schedule_maintenance");
    assert_eq!(crate::maintain::run_round(), 1, "6,050 of 8,000");
}

/// An infinite threshold opts no outgrown flat index out.
#[pg_test]
fn an_outgrown_flat_index_is_rebuilt_at_an_infinite_threshold() {
    install_am_opclasses();
    outgrown_flat_index("flat_never", false);
    run_sql(
        "ANALYZE flat_never; SELECT \
         cubelet.schedule_maintenance('flat_never_idx', 'infinity')",
    );
    assert_eq!(due_statements().len(), 1);
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("flat_never_idx").is_flat());
}

/// Whether a flat index is too large goes by its rows, not by the
/// deleted ones it still counts.
#[pg_test]
fn deleted_rows_make_no_flat_index_too_large() {
    install_am_opclasses();
    outgrown_flat_index("flat_swept", false);
    insert_rows("flat_swept", 21, 30);
    run_sql("SET cubelet.auto_rebuild_at = '10'");
    run_sql("DELETE FROM flat_swept WHERE id > 18");
    run_sql("ANALYZE flat_swept");
    assert_eq!(crate::maintain::run_round(), 1, "18 of 30 rows");
}

/// While the rebuild of an index that grew waits after a failure,
/// the index is recalibrated, and the failures, by which the pause
/// grows, stand.
#[pg_test]
fn an_index_whose_rebuild_waits_is_still_looked_after() {
    install_am_opclasses();
    let index = "put_off_idx";
    build_index_with_drift("put_off", 73, 1000, 300);
    run_sql("SELECT cubelet.schedule_maintenance('put_off_idx')");
    owe(index);
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                attempts = 3,
                last_error = 'earlier',
                retry_after = NOW() + INTERVAL '1 hour'
        "#,
    );

    for concurrently in [true, false] {
        let warned = due_warnings(concurrently);
        assert!(warned.is_empty(), "to be rebuilt: {warned:?}");
    }

    assert_eq!(
        schedules_where(
            "calibrated_inserted = 300 AND attempts = 3 AND \
             last_error = 'earlier'"
        ),
        1
    );

    // Nor does a check that fails meanwhile count against it. A new
    // ledger has it test the index, which cannot be read.
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                tested_inserted = NULL
        "#,
    );
    split_with(am_format_oid(index), |index, meta| {
        crate::engine::split::test_set_entry_chain_id(
            index, meta, 0, 999_999,
        )
    });
    let (_, logged) = capture_level(pg_sys::LOG, || {
        for _ in 0..3 {
            assert_eq!(crate::maintain::run_round(), 0);
        }
    });
    let failed = logged
        .iter()
        .filter(|m| m.contains(index) && m.contains("failed: "))
        .count();
    assert_eq!(failed, 1, "said once: {logged:?}");
    assert_eq!(
        schedules_where("attempts = 3 AND last_error = 'earlier'"),
        1
    );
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
        assert!(
            index_meta(&format!("{flat}_idx")).is_flat(),
            "{flat}"
        );
    }
    assert!(!index_meta("stay_grown_idx").is_flat());

    // Counted now.
    Spi::run("ANALYZE stay_uncounted").expect("a row estimate");
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("stay_uncounted_idx").is_flat());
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
    assert!(!index_meta("edge_at_idx").is_flat());
    assert!(index_meta("edge_below_idx").is_flat());
    // As a rebuild by hand leaves it.
    Spi::run("REINDEX INDEX edge_below_idx").expect("reindex");
    assert!(index_meta("edge_below_idx").is_flat());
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
    assert_eq!(schedules_where("debt_threshold = 9"), 1);
    assert_eq!(schedules_where("TRUE"), 1);
    let name =
        schedule("late_plain_idx").expect("scheduled").to_string();
    assert!(name.ends_with("late_plain_idx"), "{name}");
    assert_eq!(
        schedules_where(
            "index_relid = 'late_plain_idx'::REGCLASS AND \
             debt_threshold = 1"
        ),
        1
    );
}

/// A rebuild that leaves a flat index flat changes nothing, and
/// its scans, exact, run up no debt. A round rebuilds a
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
    // Checked, as one below its threshold is, whatever its drift.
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
        assert_eq!(index_meta(&index).is_flat(), flat, "{table}");
    }
    assert_eq!(drift_of("wait_small_idx").0, 19, "not rebuilt");

    insert_rows("wait_small", 20, 20);
    assert_eq!(crate::maintain::run_round(), 1, "its 20th row");
    assert!(!index_meta("wait_small_idx").is_flat());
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
        assert!(index_meta(&format!("{table}_idx")).is_flat());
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
    assert!(!index_meta("zero_scheduled_idx").is_flat());
    assert!(!index_meta("zero_found_idx").is_flat());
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
    assert!(index_meta("dead_idx").is_flat());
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
    assert!(index_meta("dead_idx").is_flat(), "no live row");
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
    assert!(!index_meta("asked_idx").is_flat());
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 0, "lists");

    Spi::run(
        r#"
            ALTER INDEX asked_idx SET (small_n_threshold = 30);

            REINDEX INDEX asked_idx
        "#,
    )
    .expect("flat, in another file");
    assert!(index_meta("asked_idx").is_flat());
    insert_rows("asked", 21, 60);
    Spi::run("ANALYZE asked").expect("a row estimate");
    assert_eq!(crate::maintain::run_round(), 1);
    assert!(!index_meta("asked_idx").is_flat());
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
    assert!(!index_meta("pass_plain_idx").is_flat());
    assert_eq!(schedules_where("TRUE"), 1, "only the plain one");
}

/// A read that fails for a reason that passes is asked again.
#[pg_test]
fn a_round_asks_again_after_a_passing_failure() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    build_index_with_drift("asks_again", 65, 500, 1_500);
    run_sql("ANALYZE asks_again");
    crate::maintain::TEST_FAIL_ONCE.set(true);
    let (rebuilt, warnings) =
        capture_warnings(crate::maintain::run_round);
    assert_eq!(rebuilt, 0, "{warnings:?}");
    assert!(
        warnings.iter().any(|w| w.contains("fails once")),
        "{warnings:?}"
    );

    assert_eq!(crate::maintain::run_round(), 1, "asked again");
}

/// Scheduling an outgrown flat index changes no schedule there
/// is: one its owner scheduled keeps its threshold, which a flat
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
             debt_threshold = 9 AND NOT queue_parked"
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
    assert!(index_meta("keep_parked_idx").is_flat());
    for lists in ["keep_high_idx", "keep_lists_idx"] {
        assert!(!index_meta(lists).is_flat(), "{lists}");
    }
}

#[pg_test]
fn maintenance_threshold_not_reached_skips_reindex() {
    install_am_opclasses();
    let table = "maint_threshold_not_met";
    build_index_with_drift(table, 4, 1000, 300);

    // Nobody searched it: no debt, whatever was written.
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[format!("{table}_idx").into()],
    )
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let reindexed = crate::maintain::run_round();
    assert_eq!(reindexed, 0, "no debt must not reindex");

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
    for (table, seed) in
        [("due_past", 11), ("due_short", 12), ("due_unreadable", 13)]
    {
        build_index_with_drift(table, seed, 1000, 300);
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[format!("{table}_idx").into()],
        )
        .expect("schedule_maintenance");
    }
    owe("due_past_idx");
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
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[format!("{table}_idx").into()],
        )
        .expect("schedule_maintenance");
        owe(&format!("{table}_idx"));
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
    build_index_with_drift(table, 5, 1000, 300);

    // Would fire if enabled.
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[format!("{table}_idx").into()],
    )
    .expect("schedule_maintenance");
    owe(&format!("{table}_idx"));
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
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    owe(&index);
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

    // A parked schedule is skipped even though its debt still
    // stands — the poison escape valve, not a silent infinite
    // retry.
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
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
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

/// `cubelet.index_overread(index)`: its queries, their source and
/// the two counts of codes, with the excess.
fn overread_of(index: &str) -> (i32, String, [f64; 3]) {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.index_overread($1::REGCLASS)
                "#,
                None,
                &[index.into()],
            )
            .expect("index_overread query");
        let row = rows.next().expect("index_overread's row");
        let get = |name: &str| {
            row.get_by_name::<f64, _>(name).unwrap().unwrap()
        };

        (
            row.get_by_name::<i32, _>("queries").unwrap().unwrap(),
            row.get_by_name::<String, _>("queries_source")
                .unwrap()
                .unwrap(),
            [get("codes"), get("shadow_codes"), get("overread")],
        )
    })
}

/// A table of `built` rows about some centers, indexed, then
/// `shifted` rows about others: `id` up to `built` for the first.
fn shifted_index(
    table: &str,
    seed: u64,
    built: usize,
    shifted: usize,
) -> Vec<Vec<f32>> {
    run_sql(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#,
        &[&table],
    ));
    let mut vectors = gaussian_mixture(seed, built, 16, 40, 1.0);
    vectors.extend(
        gaussian_mixture(seed + 1, shifted, 16, 40, 1.0)
            .into_iter()
            .map(|v| v.into_iter().map(|x| x + 40.0).collect()),
    );
    insert_more_vectors(table, &vectors, 0, built);
    run_sql(&format_sql(
        r#"
            CREATE INDEX %I ON %I
            USING cubelet (embedding vector_l2_ops)
            WITH (small_n_threshold = 100, seed = 7)
        "#,
        &[&format!("{table}_idx"), &table],
    ));

    vectors
}

/// A fresh index reads about as much as its shadow, whose centroids
/// are worse; one whose lists took rows unlike the built ones reads
/// more, and a rebuild mends it. The rescore, the most of a search
/// of so small a table, dampens all three.
#[pg_test]
fn index_overread_tells_a_shifted_index_from_a_fresh_one() {
    install_am_opclasses();
    let table = "over_shift";
    let index = format!("{table}_idx");
    let vectors = shifted_index(table, 241, 4_000, 4_000);

    let (queries, source, [codes, shadow, fresh]) =
        overread_of(&index);
    assert_eq!((queries, source.as_str()), (300, "rows"));
    assert!(codes > 0.0 && shadow > 0.0, "{codes} {shadow}");
    assert!(fresh < 0.05, "fresh: {fresh}");
    assert_eq!(records_of(&index), Some(4_000));

    insert_more_vectors(table, &vectors, 4_000, 8_000);
    let (.., [.., shifted]) = overread_of(&index);
    assert!(shifted > fresh + 0.05, "{fresh}, then {shifted}");
    // A scan reads a deleted row's record until VACUUM sweeps it.
    run_sql(&format_sql("DELETE FROM %I WHERE id <= 100", &[&table]));
    assert_eq!(records_of(&index), Some(8_000));

    run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
    let (.., [.., rebuilt]) = overread_of(&index);
    assert!(rebuilt < 0.05, "rebuilt: {rebuilt}");
}

/// `cubelet.index_overread(index)`'s `records`.
fn records_of(index: &str) -> Option<i64> {
    Spi::get_one_with_args::<i64>(
        r#"
            SELECT records
            FROM cubelet.index_overread($1::REGCLASS)
        "#,
        &[index.into()],
    )
    .expect("index_overread")
}

/// The reading against scans: the codes they score, by the probe
/// count, until they have found 95% of the ten rows nearest by brute
/// force; and its excess against theirs over a rebuilt index. Once
/// VACUUM has split the lists the new rows filled: until then their
/// codes are poor (`engine::shadow`).
#[pg_test]
fn index_overread_reads_what_scans_do() {
    install_am_opclasses();
    let table = "over_oracle";
    let index = format!("{table}_idx");
    let rows = shifted_index(table, 291, 4_000, 4_000);
    insert_more_vectors(table, &rows, 4_000, 8_000);
    crate::am::test_vacuum_cleanup(am_format_oid(&index), true);
    // More of both mixtures: the first rows of a seed are the same.
    let mut queries =
        gaussian_mixture(291, 4_100, 16, 40, 1.0).split_off(4_000);
    queries.extend(
        gaussian_mixture(292, 4_100, 16, 40, 1.0)
            .split_off(4_000)
            .into_iter()
            .map(|v| v.into_iter().map(|x| x + 40.0).collect()),
    );
    run_sql(
        r#"
            CREATE TABLE over_oracle_q (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            );

            ALTER INDEX over_oracle_idx SET (calibration_queries =
                'public.over_oracle_q')
        "#,
    );
    insert_more_vectors("over_oracle_q", &queries, 0, queries.len());
    let nearest: Vec<Vec<i64>> = queries
        .iter()
        .map(|q| {
            let mut near: Vec<(f32, i64)> = rows
                .iter()
                .zip(1..)
                .map(|(row, id)| {
                    let square =
                        |(a, b): (&f32, &f32)| (a - b) * (a - b);

                    (row.iter().zip(q).map(square).sum(), id)
                })
                .collect();
            near.sort_by(|a, b| a.0.total_cmp(&b.0));

            near.into_iter().take(10).map(|(_, id)| id).collect()
        })
        .collect();
    // Codes a scan of `queries` scores to reach the target.
    let scanned = || {
        let lists = index_meta(&index).n_lists;
        let goal = 0.95 * 10.0 * queries.len() as f64;
        let (mut had, mut read) = (0.0, 0.0);
        for probes in 1..=lists {
            run_sql(&format_sql(
                "SET cubelet.scan_fraction = %L",
                &[&((f64::from(probes) - 0.5) / f64::from(lists))],
            ));
            let (mut have, mut codes) = (0.0, 0.0);
            for (q, near) in queries.iter().zip(&nearest) {
                let ids = nearest_ids(table, q, 10, false);
                have +=
                    ids.iter().filter(|id| near.contains(id)).count()
                        as f64;
                codes += Spi::get_one::<i64>(
                    r#"
                        SELECT scanned
                        FROM cubelet.last_scan_stats()
                    "#,
                )
                .expect("last_scan_stats")
                .unwrap() as f64;
            }
            if have >= goal {
                let part = (goal - had) / (have - had);

                return (read + part * (codes - read))
                    / queries.len() as f64;
            }
            (had, read) = (have, codes);
        }
        panic!("scans of every list miss the target");
    };
    run_sql("SET cubelet.iterative_scan = off");
    run_sql("SET cubelet.rescore_multiplier = 40");

    // The rebuild may pick another pool: both are held against this
    // index's.
    let rescore =
        100.0 * f64::from(index_meta(&index).default_pool());
    let (count, source, [here, shadow, shifted]) =
        overread_of(&index);
    assert_eq!((count, source.as_str()), (200, "table"));
    let here_scanned = scanned();
    run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
    let (.., [fresh, _, rebuilt]) = overread_of(&index);
    let fresh_scanned = scanned();

    let seen = format!(
        "read {here:.0} and {fresh:.0}, shadow {shadow:.0}, scanned \
         {here_scanned:.0} and {fresh_scanned:.0}, rescore \
         {rescore:.0}; {shifted:.3} and {rebuilt:.3}"
    );
    for (read, scanned) in
        [(here, here_scanned), (fresh, fresh_scanned)]
    {
        assert!((read / scanned - 1.0).abs() < 0.05, "{seen}");
    }
    // The shadow stands for the rebuilt index, its centroids worse.
    let worse = shadow / fresh_scanned;
    assert!((0.9..1.4).contains(&worse), "{worse:.2}; {seen}");
    let excess =
        (here_scanned - fresh_scanned) / (fresh_scanned + rescore);
    assert!(excess > 0.05, "premise: {excess:.3}; {seen}");
    assert!((shifted - excess).abs() < 0.03, "{excess:.3}; {seen}");
    assert!((-0.2..0.05).contains(&rebuilt), "{seen}");
}

/// An OID that names no `cubelet` index, as a dropped one's may
/// once it is reused, keeps no lock; an index's own goes with it.
/// Nor does a table dropped after it was looked up, whose open
/// gives none.
#[pg_test]
fn a_relation_that_is_no_cubelet_index_is_left_unlocked() {
    use crate::engine::{buffer::OpenIndex, heap::OpenTable};

    install_am_opclasses();
    shifted_index("lock_left", 293, 100, 0);
    run_sql(
        r#"
            CREATE TABLE lock_other (
                id BIGINT PRIMARY KEY
            )
        "#,
    );
    let oid = |name: &str| {
        Spi::get_one_with_args::<pg_sys::Oid>(
            "SELECT $1::REGCLASS::OID",
            &[name.into()],
        )
        .expect("an oid")
        .expect("a relation")
    };
    let held = |oid: pg_sys::Oid| {
        let lock = pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        // SAFETY: lock-manager calls by OID.
        unsafe {
            pg_sys::CheckRelationOidLockedByMe(oid, lock, false)
        }
    };
    let other = oid("lock_other_pkey");
    assert!(!held(other), "premise");
    assert!(OpenIndex::open_if_free(other).is_none());
    assert!(!held(other), "the lock was left");
    let gone = pg_sys::Oid::from(u32::MAX);
    assert!(OpenIndex::open_if_free(gone).is_none());
    assert!(!held(gone), "the lock on no relation was left");

    assert!(OpenTable::open_if_free(gone, gone).is_none());
    assert!(!held(gone), "the lock on no table was left");

    let index = oid("lock_left_idx");
    let before = held(index);
    let open = OpenIndex::open_if_free(index).expect("free");
    assert!(held(index));
    drop(open);
    assert_eq!(held(index), before);
}

/// The truth a test measures by: the rows a sequential scan finds,
/// in its order, without deleted ones, each in the list whose
/// centroid is nearest it.
#[pg_test]
fn the_overread_tests_neighbours_are_the_nearest() {
    use crate::engine::{
        buffer::OpenIndex, heap::OpenTable, metric::Metric,
        scan::cached_directory,
    };

    install_am_opclasses();
    let table = "over_truth";
    let index = format!("{table}_idx");
    let rows = shifted_index(table, 293, 2_000, 0);
    run_sql("DELETE FROM over_truth WHERE id % 7 = 0");
    let oid = am_format_oid(&index);
    let heap = OpenTable::of_index_if_free(oid).expect("free");
    let open = OpenIndex::open_if_free(oid).expect("free");
    let meta = index_meta(&index);
    let directory = cached_directory(open.index(), &meta);
    let ids: std::collections::HashMap<String, i64> = ctid_map(table)
        .into_iter()
        .map(|(id, tid)| (tid, id.parse().unwrap()))
        .collect();
    for query in rows.iter().step_by(97) {
        let nearest = |pool: usize| {
            // This test's own snapshot is older than the rows.
            crate::pg::with_latest_snapshot(|| {
                crate::engine::scan::nearest(
                    open.index(),
                    heap.heap(),
                    &meta,
                    &directory,
                    query,
                    &directory.ranked(Metric::L2, query),
                    pool,
                )
            })
        };
        let found = nearest(2_000);
        // A pool the lists overflow, each list held to the best of
        // those before it, keeps the best ten of the same.
        let few = nearest(400);
        assert!(few.len() <= 400);
        assert_eq!(few[..10], found[..10]);
        let got: Vec<i64> = found
            .iter()
            .take(10)
            .map(|(_, (block, offset), _)| {
                ids[&format!("{block}:{offset}")]
            })
            .collect();
        assert_eq!(got, nearest_ids(table, query, 10, true));
        for (&id, &(.., list)) in got.iter().zip(&found) {
            let row = &rows[id as usize - 1];
            let ranked = directory.ranked(Metric::L2, row);
            assert_eq!(list, ranked[0].0, "row {id}");
        }
    }
}

/// Rows deleted and not swept yet are in the lists, and not in a
/// sample.
#[pg_test]
fn index_overread_of_deleted_rows_cannot_tell() {
    install_am_opclasses();
    shifted_index("over_dead", 295, 4_000, 0);
    run_sql(
        r#"
            CREATE TABLE over_dead_q AS
            SELECT *
            FROM over_dead
            WHERE
                id <= 100;

            DELETE FROM over_dead
            WHERE
                id > 100
        "#,
    );
    let refused = |why: &str| {
        let (records, notices) =
            capture_notices(|| records_of("over_dead_idx"));
        assert_eq!(records, None, "{why}");
        assert!(
            notices.iter().any(|n| n.contains(why)),
            "{why}: {notices:?}"
        );
    };
    refused("queries could be read");
    run_sql(
        "ALTER INDEX over_dead_idx SET (calibration_queries = \
         'public.over_dead_q')",
    );
    refused("VACUUM the table if most of its rows are deleted");
}

/// A test's sample is sized by `cubelet.build_work_mem`.
#[pg_test]
fn a_tests_room_is_the_builds_memory() {
    run_sql("SET cubelet.build_work_mem = '96MB'");
    assert_eq!(crate::engine::shadow::room(768), 32_768);
}

/// The worker reads no queries for an index too small to test, which
/// could be many, all with one large table of them.
#[pg_test]
fn a_round_reads_no_queries_for_a_small_index() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    for (table, seed, rows, reads) in [
        ("small_few", 297, 499, false),
        ("small_enough", 299, 500, true),
    ] {
        shifted_index(table, seed, rows, 0);
        let index = format!("{table}_idx");
        run_sql(&format_sql(
            "ALTER INDEX %I SET (calibration_queries = \
             'public.no_such_table')",
            &[&index],
        ));
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("schedule_maintenance");
        let (_, warnings) =
            capture_warnings(crate::maintain::run_round);
        assert_eq!(
            warnings.iter().any(|w| w.contains("no_such_table")),
            reads,
            "{table}: {warnings:?}"
        );
        assert!(schedule_column(&index, "tested_records").is_some());
        run_sql("DELETE FROM cubelet.index_maintenance");
    }
}

/// Once a round's time for tests is spent an index waits for the next
/// one, and nothing is lost.
#[pg_test]
fn a_test_waits_for_the_next_round() {
    use crate::maintain::TEST_TESTS_PER_ROUND;

    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    shifted_index("turns", 301, 1_000, 0);
    run_sql("SELECT cubelet.schedule_maintenance('turns_idx')");
    let tested =
        || schedule_column("turns_idx", "tested_records").is_some();

    TEST_TESTS_PER_ROUND.set(Some(std::time::Duration::ZERO));
    crate::maintain::run_round();
    TEST_TESTS_PER_ROUND.set(None);
    assert!(!tested());
    assert_eq!(
        schedule_column("turns_idx", "last_error"),
        None,
        "checked, for the rest"
    );

    crate::maintain::run_round();
    assert!(tested());
}

/// The records a search reads and a rebuild costs are those the last
/// test counted, which VACUUM had swept, and those inserted since.
#[pg_test]
fn searches_are_charged_for_the_records_there_are() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let vectors = shifted_index("charge_rows", 303, 1_000, 500);
    run_sql("SELECT cubelet.schedule_maintenance('charge_rows_idx')");
    let searched = |n| crate::maintain::TEST_SEARCHES.set(Some(n));
    searched(0);
    crate::maintain::run_round();
    insert_more_vectors("charge_rows", &vectors, 1_000, 1_500);
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                overread = 0.5,
                tested_inserted = 200,
                tested_records = 700
        "#,
    );
    searched(100);
    // The searches ran at this count: the round measures it anew.
    let meta = index_meta("charge_rows_idx");
    crate::maintain::run_round();
    crate::maintain::TEST_SEARCHES.set(None);

    // 700 counted at 200 inserts, and 300 inserts since.
    let rows = 1_000.0;
    let search = f64::from(meta.default_nprobe()) * rows
        / f64::from(meta.n_lists)
        + 100.0 * f64::from(meta.default_pool());
    let want =
        100.0 * search / (rows * (4_000.0 + 8.0 * 16.0)) * 0.5 / 1.5;
    let debt: f64 = schedule_column("charge_rows_idx", "debt")
        .unwrap()
        .parse()
        .unwrap();
    assert!((debt / want - 1.0).abs() < 1e-9, "{debt}, not {want}");
}

/// A deadlock is another transaction in the way, like a lock not
/// given in time: the index is passed over, not failed.
#[pg_test]
fn a_check_that_deadlocks_is_passed_over() {
    install_am_opclasses();
    build_index_with_drift("deadlocked", 65, 200, 0);
    for (code, passed_over) in
        [("40P01", true), ("55P03", true), ("22012", false)]
    {
        run_sql(&format_sql(
            r#"
                CREATE OR REPLACE FUNCTION cubelet._settle_debt(
                    index OID) RETURNS BOOLEAN
                    LANGUAGE plpgsql
                    AS $$
                BEGIN
                    RAISE EXCEPTION 'mine' USING ERRCODE = %L;
                END
                $$
            "#,
            &[&code],
        ));
        let ended = Spi::get_one::<bool>(
            r#"
                SELECT due IS NULL
                FROM cubelet._maintenance_attempt(
                    'deadlocked_idx'::REGCLASS, TRUE, NULL, 0)
            "#,
        );
        assert_eq!(ended, Ok(Some(passed_over)), "{code}");
    }
}

/// A fresh cosine index reads as an L2 one does, whatever its rows'
/// lengths.
#[pg_test]
fn index_overread_of_a_cosine_index_ignores_lengths() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE over_cos (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#,
    );
    // Lengths over four orders of magnitude, in no order of place.
    let vectors: Vec<Vec<f32>> =
        gaussian_mixture(263, 4_000, 16, 40, 1.0)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let scale = 10f32.powi((i * 7 % 5) as i32 - 2);

                v.into_iter().map(|x| x * scale).collect()
            })
            .collect();
    insert_more_vectors("over_cos", &vectors, 0, 4_000);
    run_sql(
        r#"
            CREATE INDEX over_cos_idx ON over_cos
            USING cubelet (embedding vector_cosine_ops)
            WITH (small_n_threshold = 100, seed = 7)
        "#,
    );

    let (.., [codes, shadow, fresh]) = overread_of("over_cos_idx");

    assert!(fresh < 0.05, "{fresh}");
    assert!(codes > shadow / 2.0, "{codes} {shadow}");
}

/// NULLs where a test cannot tell, with a NOTICE saying why: a flat
/// index, a table of too few rows, and one with too many lists.
#[pg_test]
fn index_overread_is_null_where_it_cannot_tell() {
    install_am_opclasses();
    empty_flat_index("over_flat", false);
    insert_rows("over_flat", 1, 19);
    shifted_index("over_few", 243, 499, 1);
    assert!(!index_meta("over_few_idx").is_flat());
    shifted_index("over_lists", 245, 1_000, 0);
    run_sql("ALTER INDEX over_lists_idx SET (n_lists = 1000000)");
    for (index, why) in [
        ("over_flat_idx", "it is flat"),
        ("over_few_idx", "499 records"),
        ("over_lists_idx", "lower n_lists"),
    ] {
        let (records, notices) =
            capture_notices(|| records_of(index));
        assert_eq!(records, None, "{index}");
        assert!(
            notices.iter().any(|n| n.contains(why)),
            "{index}: {notices:?}"
        );
    }
}

/// The test reads `calibration_queries` as a build does: as the
/// table's owner, so a view's function gains nothing by running in
/// the worker, a superuser.
#[pg_test]
fn index_overread_reads_the_queries_as_the_owner() {
    install_am_opclasses();
    shifted_index("over_owned", 251, 2_000, 0);
    run_sql(
        r#"
            CREATE ROLE over_owner;

            CREATE ROLE over_other;

            GRANT over_other TO over_owner;

            CREATE FUNCTION over_guard(v VECTOR) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $$
            BEGIN
                IF CURRENT_USER <> 'over_owner' THEN
                    RAISE EXCEPTION 'run as %', CURRENT_USER;
                END IF;
                IF CURRENT_SETTING('search_path')
                    <> 'pg_catalog, pg_temp' THEN
                    RAISE EXCEPTION 'search_path is %',
                        CURRENT_SETTING('search_path');
                END IF;
                BEGIN
                    SET ROLE over_other;
                    RAISE EXCEPTION 'took another role';
                EXCEPTION
                    WHEN insufficient_privilege THEN
                        NULL;
                END;
                RETURN v;
            END $$;

            CREATE VIEW over_queries AS
            SELECT public.over_guard(embedding)::VECTOR(16)
                AS embedding
            FROM over_owned
            WHERE
                id <= 200;

            ALTER VIEW over_queries OWNER TO over_owner;

            ALTER TABLE over_owned OWNER TO over_owner;

            ALTER INDEX over_owned_idx SET (calibration_queries =
                'public.over_queries')
        "#,
    );

    let ((queries, source, _), warnings) =
        capture_warnings(|| overread_of("over_owned_idx"));

    assert_eq!(
        (queries, source.as_str()),
        (200, "table"),
        "{warnings:?}"
    );
    let user =
        Spi::get_one::<bool>("SELECT CURRENT_USER = SESSION_USER");
    assert_eq!(user, Ok(Some(true)), "the caller again");
}

/// The test reads `calibration_queries` in a session that has no
/// transaction id and takes none: a hot standby can assign none, and
/// would fall back to the table's rows.
#[pg_test]
fn index_overread_takes_no_transaction_id() {
    let db = "cubelet_overread_no_xid";
    let conninfo = concurrent_db(db);
    concurrent_table(&conninfo, "items", 2_000);
    dblink_exec(
        &conninfo,
        "CREATE TABLE queries AS SELECT embedding FROM items WHERE \
         id <= 300",
    );
    dblink_exec(
        &conninfo,
        "CREATE INDEX items_idx ON items USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 7, \
         calibration_queries = 'public.queries')",
    );
    dblink_exec(
        &conninfo,
        "DO $d$ DECLARE source TEXT; BEGIN SELECT queries_source \
         INTO source FROM cubelet.index_overread('items_idx'); IF \
         source IS DISTINCT FROM 'table' THEN RAISE EXCEPTION 'the \
         queries came from %', source; END IF; IF \
         pg_catalog.pg_current_xact_id_if_assigned() IS NOT NULL \
         THEN RAISE EXCEPTION 'cubelet.index_overread() took a \
         transaction id'; END IF; END $d$",
    );

    split_drop_db(db);
}

/// `idx_scan` counts each search once, a rescan too: what a round
/// charges.
#[pg_test]
fn a_search_is_counted_in_idx_scan() {
    install_am_opclasses();
    let vectors = build_index_with_drift("scan_count", 61, 1000, 0);
    let count = || {
        Spi::get_one::<i64>(
            "SELECT \
             pg_stat_get_xact_numscans('scan_count_idx'::REGCLASS)",
        )
        .expect("numscans")
        .unwrap()
    };
    run_sql("SET enable_seqscan = off");
    let before = count();
    Spi::run_with_args(
        r#"
            SELECT id
            FROM scan_count
            ORDER BY embedding <-> $1::VECTOR
            LIMIT 5
        "#,
        &[vector_literal(&vectors[0]).into()],
    )
    .expect("a search");
    assert_eq!(count(), before + 1);

    run_sql(
        r#"
            SELECT n.id
            FROM
                (
                SELECT embedding
                FROM scan_count
                WHERE
                    id <= 3
                OFFSET 0
            ) AS q
            CROSS JOIN
                LATERAL (
                SELECT id
                FROM scan_count
                ORDER BY embedding <-> q.embedding
                LIMIT 5
            ) AS n
        "#,
    );
    assert_eq!(count(), before + 4, "one a row");
    run_sql("SET enable_seqscan = on");
}

/// The searches of `index`, holding `rows` rows of 16 dimensions,
/// that read as much as a rebuild costs.
fn searches_a_rebuild(
    index: &str,
    rows: f64,
) -> f64 {
    let meta = index_meta(index);
    let codes = f64::from(meta.default_nprobe()) * rows
        / f64::from(meta.n_lists)
        + 100.0 * f64::from(meta.default_pool());

    rows * (4_000.0 + 8.0 * 16.0) / codes
}

/// Searches add up over rounds to the two rebuilds a test waits for.
#[pg_test]
fn searches_of_several_rounds_prompt_a_test() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "debt_steady_idx";
    let vectors = shifted_index("debt_steady", 269, 2_000, 1_000);
    run_sql("SELECT cubelet.schedule_maintenance('debt_steady_idx')");
    let searched = |n| crate::maintain::TEST_SEARCHES.set(Some(n));
    searched(0);
    assert_eq!(crate::maintain::run_round(), 0, "the zero");
    insert_more_vectors("debt_steady", &vectors, 2_000, 3_000);
    let rebuild = searches_a_rebuild(index, 3_000.0);

    for (rebuilds, tested) in [(1.2, "0"), (2.4, "1000")] {
        searched((rebuild * rebuilds) as i64);
        assert_eq!(crate::maintain::run_round(), 0);
        assert_eq!(
            schedule_column(index, "tested_inserted").as_deref(),
            Some(tested),
            "after {rebuilds} rebuilds"
        );
    }
    crate::maintain::TEST_SEARCHES.set(None);
}

/// Each schedule's own threshold decides, not one rebuild.
#[pg_test]
fn a_debt_is_due_at_the_schedules_threshold() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "debt_own_idx";
    build_index_with_drift("debt_own", 57, 1000, 0);
    run_sql("SELECT cubelet.schedule_maintenance('debt_own_idx', 3)");
    set_debt(index, 2.0);
    assert!(due_warnings(false).is_empty(), "2 of 3");

    run_sql(
        "SELECT cubelet.schedule_maintenance('debt_own_idx', 1.5)",
    );
    assert_eq!(due_warnings(false).len(), 1, "2 of 1.5");
}

/// Queries that cannot be read for once cost the ledger a reading,
/// not the zero they measured; the WARNING speaks of the test.
#[pg_test]
fn unreadable_queries_keep_the_zero() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "debt_queries_idx";
    let vectors = shifted_index("debt_queries", 271, 2_000, 1_000);
    run_sql(
        r#"
            CREATE TABLE debt_questions AS
            SELECT embedding
            FROM debt_queries
            WHERE
                id <= 300;

            ALTER INDEX debt_queries_idx SET (calibration_queries =
                'public.debt_questions');

            SELECT cubelet.schedule_maintenance('debt_queries_idx')
        "#,
    );
    let searched = |n| crate::maintain::TEST_SEARCHES.set(Some(n));
    searched(0);
    assert_eq!(crate::maintain::run_round(), 0, "the zero");
    let zero = schedule_column(index, "zero_reading");
    assert!(zero.is_some());
    insert_more_vectors("debt_queries", &vectors, 2_000, 3_000);
    run_sql("ALTER TABLE debt_questions RENAME TO debt_gone");

    searched(10_000_000);
    let (rebuilt, warnings) =
        capture_warnings(crate::maintain::run_round);

    assert_eq!(rebuilt, 0);
    assert!(
        warnings.iter().any(|w| w.contains(
            "the test of the overread of public.debt_queries_idx"
        )),
        "{warnings:?}"
    );
    let column = |name| schedule_column(index, name);
    assert_eq!(column("zero_reading"), zero);
    assert_eq!(column("real_queries").as_deref(), Some("true"));
    assert_eq!(column("tested_inserted").as_deref(), Some("0"));
    assert_eq!(column("untested").as_deref(), Some("0"), "put off");
    assert_eq!(column("put_off").as_deref(), Some("true"));
    let (_, source, _) = overread_of(index);
    assert_eq!(source, "fallback");

    // The put off test is remembered: gone for good, it seems.
    searched(20_000_000);
    assert_eq!(crate::maintain::run_round(), 0, "on rows");
    assert_eq!(column("tested_inserted").as_deref(), Some("1000"));
    assert_eq!(column("real_queries").as_deref(), Some("false"));
    assert_eq!(column("put_off").as_deref(), Some("false"));
    crate::maintain::TEST_SEARCHES.set(None);
}

/// The WARNINGs, each with its HINT, of a round that tests anew.
fn warnings_of_a_new_test() -> Vec<String> {
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                ledger_file = NULL
        "#,
    );
    let (_, reports) = capture_reports(crate::maintain::run_round);

    reports
        .into_iter()
        .filter(|r| r.elevel == pg_sys::WARNING as i32)
        .map(|r| format!("{} HINT {}", r.message, r.hint))
        .collect()
}

/// The worker's tests read a table's own rows without SQL, so they
/// run nothing the planner would evaluate; a view, a table with row
/// security and one with children are refused.
#[pg_test]
fn a_round_reads_queries_without_running_their_owners_code() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "plain_idx";
    shifted_index("plain", 275, 1_000, 0);
    run_sql(
        r#"
            CREATE TABLE plain_q (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            );

            INSERT INTO plain_q
            SELECT *
            FROM plain
            WHERE
                id <= 200;

            INSERT INTO plain_q
            VALUES
                (1000, NULL);

            CREATE VIEW plain_view AS
            SELECT *
            FROM plain_q;

            CREATE TABLE plain_part (
                id BIGINT,
                embedding VECTOR(16)
            )
            PARTITION BY RANGE (id);

            CREATE MATERIALIZED VIEW plain_sample AS
            SELECT *
            FROM plain_q;

            -- Raises where it is evaluated with the trap set.
            CREATE FUNCTION plain_f(i BIGINT) RETURNS BIGINT
                LANGUAGE plpgsql
                IMMUTABLE
                AS $$
            BEGIN
                IF CURRENT_SETTING('plain.trap', TRUE) = 'on' THEN
                    RAISE EXCEPTION 'evaluated';
                END IF;
                RETURN i;
            END
            $$;

            CREATE INDEX plain_x ON plain_q (public.plain_f(1));

            CREATE STATISTICS plain_s ON (public.plain_f(1) + id)
                FROM plain_q;

            ALTER TABLE plain_q
                ADD CHECK (public.plain_f(1) = 1);

            SELECT cubelet.schedule_maintenance('plain_idx');

            SET constraint_exclusion = on;

            SET plain.trap = 'on'
        "#,
    );
    let evaluated = sql_error(
        "SELECT id FROM plain_q WHERE embedding IS NOT NULL",
    );
    assert_eq!(evaluated.message, "evaluated", "premise");
    // Whether a round reads `queries`, and its WARNINGs.
    let read = |queries: &str| {
        run_sql(&format_sql(
            "ALTER INDEX plain_idx SET (calibration_queries = %L)",
            &[&format!("public.{queries}")],
        ));
        let warned = warnings_of_a_new_test();
        let real = schedule_column(index, "real_queries");

        (real.as_deref() == Some("true"), warned)
    };

    assert_eq!(read("plain_q"), (true, vec![]));
    assert_eq!(read("plain_sample"), (true, vec![]));
    let refused = |queries: &str, what: &str| {
        let (real, warned) = read(queries);
        assert!(!real, "{what}");
        assert!(
            warned.iter().any(|w| w.contains("owner's code")
                && w.contains(
                    "ALTER INDEX public.plain_idx SET \
                     (calibration_queries"
                )
                && w.contains(
                    "ALTER INDEX public.plain_idx RESET \
                     (calibration_queries);"
                )),
            "{what}: {warned:?}"
        );
    };
    refused("plain_view", "a view");
    // It has no storage to scan, and no children to give it away.
    refused("plain_part", "a partitioned table, no partitions");
    run_sql("ALTER TABLE plain_q ENABLE ROW LEVEL SECURITY");
    refused("plain_q", "row security");
    run_sql("ALTER TABLE plain_q DISABLE ROW LEVEL SECURITY");
    run_sql("CREATE TABLE plain_child () INHERITS (plain_q)");
    refused("plain_q", "a child table");
    run_sql("DROP TABLE plain_child");
    assert_eq!(read("plain_q"), (true, vec![]));

    // The same limits as the SQL read has.
    run_sql(
        r#"
            SET plain.trap = 'off';

            DELETE FROM plain_q
            WHERE
                id > 40;

            INSERT INTO plain_q
            SELECT
                id + 5000,
                embedding
            FROM plain_q
        "#,
    );
    let (real, warned) = read("plain_q");
    assert!(!real, "too few");
    assert!(warned[0].contains("40 distinct queries"), "{warned:?}");
}

/// What the worker's scan refuses beside views: each a WARNING that
/// says what to do, and rows are used.
#[pg_test]
fn a_round_refuses_queries_it_cannot_scan() {
    use crate::engine::calibration_queries::TEST_MAX_BYTES;
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    shifted_index("scanned", 281, 1_000, 0);
    run_sql(
        r#"
            CREATE MATERIALIZED VIEW scanned_empty AS
            SELECT embedding
            FROM scanned
            WITH NO DATA;

            CREATE TABLE scanned_dim AS
            SELECT ARRAY[id::REAL, 1]::VECTOR AS embedding
            FROM scanned;

            CREATE MATERIALIZED VIEW scanned_many AS
            SELECT ARRAY_FILL(g, ARRAY[16])::VECTOR(16) AS embedding
            FROM GENERATE_SERIES(1, 100001) AS g;

            CREATE TABLE scanned_big AS
            SELECT embedding
            FROM scanned;

            SELECT cubelet.schedule_maintenance('scanned_idx')
        "#,
    );
    let warned = |queries: &str| {
        run_sql(&format_sql(
            "ALTER INDEX scanned_idx SET (calibration_queries = %L)",
            &[&queries],
        ));
        let warnings = warnings_of_a_new_test();
        let real = schedule_column("scanned_idx", "real_queries");
        assert_eq!(real.as_deref(), Some("false"), "{queries}");

        warnings.concat()
    };

    let empty = warned("public.scanned_empty");
    assert!(empty.contains("has not been populated"), "{empty}");
    assert!(
        empty.contains(
            "HINT REFRESH MATERIALIZED VIEW public.scanned_empty;"
        ),
        "{empty}"
    );
    let dim = warned("public.scanned_dim(embedding)");
    assert!(dim.contains("worker reads every row"), "{dim}");
    let many = warned("public.scanned_many");
    assert!(many.contains("more than 100000 rows"), "{many}");
    TEST_MAX_BYTES.set(Some(8_192));
    let big = warned("public.scanned_big");
    TEST_MAX_BYTES.set(None);
    assert!(big.contains("dead rows and NULLs included"), "{big}");
    assert!(big.contains("VACUUM FULL public.scanned_big;"), "{big}");
}

/// The scan parses a column's bytes by its type: one that is not the
/// indexed type any more (altered before the lock) is not read.
#[pg_test]
fn a_scan_reads_no_column_of_another_type() {
    use crate::engine::calibration_queries as queries;
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE retyped (
                id BIGINT,
                embedding HALFVEC(8)
            );

            INSERT INTO retyped
            SELECT
                g,
                ARRAY_FILL(g, ARRAY[8])::HALFVEC(8)
            FROM GENERATE_SERIES(1, 60) AS g
        "#,
    );
    let oid = |sql: &'static str| {
        Spi::get_one::<pg_sys::Oid>(sql).expect(sql).unwrap()
    };
    let table = oid("SELECT 'retyped'::REGCLASS::OID");
    let vector = oid("SELECT 'VECTOR'::REGTYPE::OID");
    let halfvec = oid("SELECT 'HALFVEC'::REGTYPE::OID");
    let scan_of = |table, attnum, ty, dim, limit| {
        let column = queries::Column {
            attnum,
            name: "embedding".into(),
            type_name: String::new(),
            typmod: -1,
            is_vector: true,
            is_domain: false,
        };
        // The test's statement began before the rows were there.
        crate::pg::with_latest_snapshot(|| {
            queries::scan(
                table, "retyped", &column, ty, dim, 7, limit,
            )
        })
    };
    let scan = |attnum, ty, dim, limit| {
        scan_of(table, attnum, ty, dim, limit)
    };
    let int8 = oid("SELECT 'BIGINT'::REGTYPE::OID");

    // Another type, none (no such column), and one that is the
    // column's but no vector.
    for (attnum, ty) in
        [(1, vector), (2, vector), (3, vector), (1, int8)]
    {
        let error = scan(attnum, ty, 8, 100).unwrap_err();
        assert_eq!(
            error.code,
            PgSqlErrorCode::ERRCODE_DATATYPE_MISMATCH,
            "{error:?}"
        );
        assert!(error.message.contains("changed type"), "{error:?}");
    }
    let read = scan(2, halfvec, 8, 100).expect("its type").unwrap();
    assert_eq!(read.len(), 60);

    // Refused as they are read, shorter or longer: none is drawn to
    // be checked after.
    for dim in [4, 16] {
        let error = scan(2, halfvec, dim, 0).unwrap_err();
        assert!(
            error.message.contains(&format!(
                "has 8 dimensions, the index has {dim}: the \
                 maintenance worker reads every"
            )),
            "{error:?}"
        );
    }
    // A planted function that fits the domain better is not what the
    // hint runs.
    run_sql(
        r#"
            CREATE DOMAIN planted AS HALFVEC;

            CREATE FUNCTION vector_dims(planted) RETURNS INTEGER
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'planted';
            END
            $$;

            ALTER TABLE retyped
                ALTER COLUMN embedding TYPE PLANTED;

            CREATE VIEW reviewed AS
            SELECT *
            FROM retyped
        "#,
    );
    let hint = scan(2, halfvec, 4, 0).unwrap_err().hint.unwrap();
    let sql = &hint[hint.find("SELECT").expect("the SQL")..];
    let planted = sql_error(
        r#"
            SELECT vector_dims(embedding)
            FROM retyped
        "#,
    );
    assert_eq!(planted.message, "planted", "premise");
    let found = Spi::connect(|client| {
        client.select(sql, None, &[]).expect(sql).len()
    });
    assert_eq!(found, 60, "{hint}");
    assert!(hint.contains("not as a superuser"), "{hint}");

    // A fixed-length type of the name, whose value is no pointer.
    run_sql(
        r#"
            CREATE SCHEMA impostor;

            CREATE TYPE impostor.vector;

            CREATE FUNCTION impostor.vector_in(CSTRING)
                RETURNS impostor.vector
                LANGUAGE internal
                IMMUTABLE STRICT
                AS 'int4in';

            CREATE FUNCTION impostor.vector_out(impostor.vector)
                RETURNS CSTRING
                LANGUAGE internal
                IMMUTABLE STRICT
                AS 'int4out';

            CREATE TYPE impostor.vector (
                INPUT = impostor.vector_in,
                OUTPUT = impostor.vector_out,
                LIKE = INTEGER
            );

            CREATE TABLE impostors AS
            SELECT
                1 AS id,
                '7'::impostor.vector AS embedding
        "#,
    );
    let error = scan_of(
        oid("SELECT 'impostors'::REGCLASS::OID"),
        2,
        oid("SELECT 'impostor.vector'::REGTYPE::OID"),
        8,
        100,
    )
    .unwrap_err();
    assert!(error.message.contains("changed type"), "{error:?}");

    // No table's storage behind it.
    let table = oid("SELECT 'reviewed'::REGCLASS::OID");
    let error = scan_of(table, 2, halfvec, 8, 100).unwrap_err();
    assert!(error.message.contains("changed type"), "{error:?}");
}

/// The worker's scan reads a `halfvec` as one, and draws as many as
/// asked for, the same for a seed.
#[pg_test]
fn a_scan_draws_halfvec_queries_by_the_seed() {
    use crate::engine::calibration_queries::{Draw, Purpose, draw};
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE half_rows (
                embedding HALFVEC(8)
            );

            CREATE TABLE half_queries AS
            SELECT ARRAY[g, 0.5, -2, 0, 0, 0, 0, 1]::HALFVEC(8)
                AS embedding
            FROM GENERATE_SERIES(1, 200) AS g
        "#,
    );
    let heap =
        pgrx::PgRelation::open_with_name_and_share_lock("half_rows")
            .expect("heap");
    let owner = table_owner(heap.oid());
    let drawn = |seed| {
        let Draw::Drawn(drawn) = draw(
            Some("public.half_queries"),
            heap.oid(),
            owner,
            1,
            8,
            seed,
            60,
            Purpose::WorkerTest(heap.oid()),
        ) else {
            panic!("expected the table's queries");
        };

        drawn.vectors().to_vec()
    };

    let first = drawn(7);
    assert_eq!(first.len(), 60);
    for v in &first {
        assert_eq!(v[1..], [0.5, -2.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert!((1.0..=200.0).contains(&v[0]), "{v:?}");
    }
    assert_eq!(first, drawn(7));
    assert_ne!(first, drawn(8));

    run_sql(
        r#"
            CREATE DOMAIN half_question AS HALFVEC(8);

            ALTER TABLE half_queries
                ALTER COLUMN embedding TYPE HALF_QUESTION
        "#,
    );
    assert_eq!(first, drawn(7), "a domain over it");
}

/// An `n_lists` that would make a test cost more than a rebuild is
/// refused before a row is read.
#[pg_test]
fn index_overread_refuses_a_costly_test() {
    install_am_opclasses();
    shifted_index("over_costly", 283, 4_000, 0);
    run_sql("ALTER INDEX over_costly_idx SET (n_lists = 1500)");
    let (records, notices) =
        capture_notices(|| records_of("over_costly_idx"));
    assert_eq!(records, None);
    assert!(
        notices.iter().any(|n| n.contains("more than a test may")),
        "{notices:?}"
    );
    let (_, reports) =
        capture_reports(|| records_of("over_costly_idx"));
    let hint = "ALTER INDEX public.over_costly_idx SET (n_lists = \
                <fewer>); REINDEX INDEX CONCURRENTLY \
                public.over_costly_idx;";
    assert!(reports.iter().any(|r| r.hint == hint), "{hint}");
}

/// `pg_dump` leaves the schedules out: a restore loads the rows of
/// an extension's tables before it creates the indexes these name,
/// so it would fail on the first.
#[pg_test]
fn a_dump_leaves_the_schedules_out() {
    let dumped = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM pg_catalog.pg_extension AS e
            WHERE
                e.extname = 'pg_cubelet'
                AND e.extconfig IS NOT NULL
        "#,
    );
    assert_eq!(dumped, Ok(Some(0)));
}

/// A schedule whose OID is another kind of index's fails and parks,
/// where every round would pass over it unseen.
#[pg_test]
fn a_schedule_of_another_kind_of_index_fails() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    build_index_with_drift("other_kind", 63, 200, 0);
    run_sql(
        r#"
            CREATE INDEX other_btree ON other_kind (id);

            SELECT cubelet.schedule_maintenance('other_kind_idx');

            UPDATE cubelet.index_maintenance
            SET
                index_relid = 'other_btree'::REGCLASS
        "#,
    );

    assert_eq!(crate::maintain::run_round(), 0);

    let error = schedule_column("other_btree", "last_error");
    assert!(
        error
            .as_deref()
            .is_some_and(|e| e
                .contains("other_btree is not a pg_cubelet index")),
        "{error:?}"
    );
    let attempts = schedule_column("other_btree", "attempts");
    assert_eq!(attempts.as_deref(), Some("1"));
    let shown = Spi::get_one::<String>(
        r#"
            SELECT index_name
            FROM cubelet.maintenance_status()
        "#,
    );
    assert_eq!(shown, Ok(Some("other_btree".to_string())));
    // What it says to run ends the schedule.
    let error = error.unwrap();
    let at = error.find("DELETE FROM").expect("the statement");
    run_sql(&error[at..]);
    assert_eq!(schedules_where("TRUE"), 0);
}

/// A cancel raised in a round's own REINDEX, by a view of the
/// table's owner, is that index's failed attempt.
#[pg_test]
fn a_cancel_in_a_rebuild_is_a_failed_attempt() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    for (table, seed) in [("cancel_a", 277), ("cancel_b", 279)] {
        shifted_index(table, seed, 1_000, 0);
        let index = format!("{table}_idx");
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("schedule_maintenance");
        owe(&index);
    }
    run_sql(
        r#"
            CREATE FUNCTION cancel_f(v VECTOR) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'mine' USING ERRCODE = '57014';
            END
            $$;

            CREATE VIEW cancel_q AS
            SELECT public.cancel_f(embedding)::VECTOR(16)
                AS embedding
            FROM cancel_b;

            ALTER INDEX cancel_a_idx SET (calibration_queries =
                'public.cancel_q')
        "#,
    );

    assert_eq!(crate::maintain::run_round(), 1, "the other one");

    let error = schedule_column("cancel_a_idx", "last_error");
    assert_eq!(error.as_deref(), Some("mine"));
    let attempts = schedule_column("cancel_a_idx", "attempts");
    assert_eq!(attempts.as_deref(), Some("1"));
}

/// A round stores the debt it warns of, for the next one to go on
/// from.
#[pg_test]
fn a_due_round_stores_the_debt() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "due_debt_idx";
    build_index_with_drift("due_debt", 67, 1_000, 0);
    run_sql("SELECT cubelet.schedule_maintenance('due_debt_idx')");
    let searched = |n| crate::maintain::TEST_SEARCHES.set(Some(n));
    searched(0);
    assert!(crate::maintain::due_round().is_empty(), "the zero");
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                overread = 0.5
        "#,
    );

    searched(100_000_000);
    assert_eq!(due_warnings(true).len(), 1);

    let column = |name| schedule_column(index, name);
    let debt = || -> f64 { column("debt").unwrap().parse().unwrap() };
    assert!(debt() >= 1.0, "{}", debt());
    assert_eq!(column("searches").as_deref(), Some("100000000"));

    // After a failover the count is another server's.
    run_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                debt = 0,
                timeline = timeline + 1
        "#,
    );
    searched(900_000_000);
    assert!(crate::maintain::due_round().is_empty());
    assert_eq!(debt(), 0.0);
    assert_eq!(column("searches").as_deref(), Some("900000000"));
    crate::maintain::TEST_SEARCHES.set(None);
}

/// An index grown far past its build is sampled by the rows it has
/// now, not those it was built on.
#[pg_test]
fn index_overread_samples_a_much_grown_index() {
    install_am_opclasses();
    shifted_index("over_grown", 285, 500, 0);
    run_sql(
        r#"
            INSERT INTO over_grown
            SELECT
                g,
                (
                    SELECT ARRAY_AGG(RANDOM() * 10 + g % 40 + i * 0)
                    FROM GENERATE_SERIES(1, 16) AS i
                )::VECTOR(16)
            FROM GENERATE_SERIES(501, 66000) AS g
        "#,
    );
    let (records, notices) =
        capture_notices(|| records_of("over_grown_idx"));
    assert_eq!(records, Some(66_000), "{notices:?}");
}

/// The status of a ledger is of the file it was opened for.
#[pg_test]
fn the_status_forgets_the_debt_of_another_file() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    build_index_with_drift("status_file", 69, 1_000, 0);
    run_sql("SELECT cubelet.schedule_maintenance('status_file_idx')");
    assert_eq!(crate::maintain::run_round(), 0);
    let shown = || {
        let count = |column: &str| {
            Spi::get_one::<i64>(&format_sql(
                r#"
                    SELECT COUNT(%I)
                    FROM cubelet.maintenance_status()
                "#,
                &[&column],
            ))
            .expect("status")
            .unwrap()
        };

        (count("debt"), count("overread"))
    };
    assert_eq!(shown(), (1, 1));
    run_sql("REINDEX INDEX status_file_idx");
    assert_eq!(shown(), (0, 0));
}

/// A schedule deleted while its index is checked has no failure to
/// record.
#[pg_test]
fn a_failure_of_an_unscheduled_index_is_no_error() {
    install_am_opclasses();
    build_index_with_drift("failed_gone", 61, 200, 0);
    let index = am_format_oid("failed_gone_idx");
    crate::maintain::record_failure(index, "gone meanwhile");
    assert_eq!(schedules_where("TRUE"), 0);
}

/// An index no test can read shows no overread, not a healthy 0.
#[pg_test]
fn an_untestable_index_shows_no_overread() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    shifted_index("debt_lists", 273, 1_000, 0);
    run_sql(
        r#"
            ALTER INDEX debt_lists_idx SET (n_lists = 1000);

            SELECT cubelet.schedule_maintenance('debt_lists_idx')
        "#,
    );
    assert_eq!(crate::maintain::run_round(), 0);
    assert!(
        schedule_column("debt_lists_idx", "tested_records").is_some()
    );
    let shown = Spi::get_one::<bool>(
        r#"
            SELECT overread IS NULL AND last_error IS NULL
            FROM cubelet.maintenance_status()
        "#,
    );
    assert_eq!(shown, Ok(Some(true)));
}

/// With `track_counts` off no search is counted: a round says so, as
/// long as an index is scheduled, and once: other tests' rounds,
/// which count, share the mark and can clear it, but not each time.
#[pg_test]
fn a_round_warns_that_searches_are_not_counted() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    run_sql("SET track_counts = off");
    let warned = || {
        let (_, warnings) =
            capture_warnings(crate::maintain::run_round);

        warnings.iter().any(|w| w.contains("track_counts is off"))
    };
    assert!(!warned(), "nothing scheduled");
    build_index_with_drift("debt_uncounted", 59, 1000, 0);
    run_sql(
        "SELECT cubelet.schedule_maintenance('debt_uncounted_idx')",
    );
    assert!(warned());
    assert!((0..5).any(|_| !warned()), "said once");
    run_sql("SET track_counts = on");
    assert!(!warned());
    run_sql("SET track_counts = off");
    assert!(warned(), "off again");
}

/// The life of a schedule: a first round takes the zero, writes
/// alone owe nothing, searches of the shifted index run up a debt,
/// and the round that finds it past a rebuild's cost warns. The
/// rebuild opens another ledger.
#[pg_test]
fn searches_of_a_shifted_index_make_it_due() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let table = "debt_shift";
    let index = format!("{table}_idx");
    let vectors = shifted_index(table, 257, 4_000, 4_000);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("schedule_maintenance");
    let searched = |n| crate::maintain::TEST_SEARCHES.set(Some(n));
    let column = |name| schedule_column(&index, name);
    let number = |name| -> f64 {
        column(name).expect(name).parse().expect(name)
    };

    searched(1_000);
    assert_eq!(crate::maintain::run_round(), 0, "the zero");
    let file = column("ledger_file");
    assert!(number("zero_reading") < 0.05);
    assert_eq!(number("overread"), 0.0);

    insert_more_vectors(table, &vectors, 4_000, 8_000);
    assert_eq!(crate::maintain::run_round(), 0, "no search");
    assert_eq!(number("tested_inserted"), 0.0, "nor a test");

    searched(10_000_000);
    assert_eq!(crate::maintain::run_round(), 0, "tested now");
    assert_eq!(number("tested_inserted"), 4_000.0);
    assert!(number("overread") > 0.0);
    // The searches before the test were charged by the one before.
    assert_eq!(number("debt"), 0.0);
    // Averaged over two tests, past what rows of the table read
    // as noise.
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                overread = GREATEST(overread, 0.2)
            WHERE
                index_relid = $1::REGCLASS
        "#,
        &[index.as_str().into()],
    )
    .expect("an overread past the noise");

    assert_eq!(number("tested_records"), 8_000.0);
    let over = number("overread");
    searched(10_000_100);
    assert_eq!(crate::maintain::run_round(), 0, "100 more");
    let search = 1.0 / searches_a_rebuild(&index, 8_000.0);
    let owed = 100.0 * search * over / (1.0 + over);
    let debt = number("debt");
    assert!((debt / owed - 1.0).abs() < 1e-6, "{debt} for {owed}");

    searched(20_000_000);
    assert_eq!(due_warnings(false).len(), 1, "due");
    assert!(number("debt") >= 1.0);
    assert_eq!(column("ledger_file"), file);
    run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
    assert_eq!(crate::maintain::run_round(), 0, "a new zero");
    assert_eq!(number("debt"), 0.0);
    assert_ne!(column("ledger_file"), file);
    assert!(number("zero_reading") < 0.05);
    crate::maintain::TEST_SEARCHES.set(None);
}

/// A `REINDEX` by hand starts another ledger: the old file's debt
/// decides nothing.
#[pg_test]
fn a_reindex_by_hand_clears_the_debt() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "debt_hand_idx";
    build_index_with_drift("debt_hand", 50, 1000, 300);
    run_sql("SELECT cubelet.schedule_maintenance('debt_hand_idx')");
    owe(index);
    run_sql("REINDEX INDEX debt_hand_idx");
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(schedule_column(index, "debt").as_deref(), Some("0"));
}

/// `'infinity'`: a round neither tests nor rebuilds an index, however
/// it grew. Scheduled again within reach, it is rebuilt.
#[pg_test]
fn an_infinite_threshold_never_rebuilds() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    let index = "debt_never_idx";
    build_index_with_drift("debt_never", 53, 1000, 300);
    run_sql(
        "SELECT cubelet.schedule_maintenance('debt_never_idx', \
         'infinity')",
    );
    assert_eq!(crate::maintain::run_round(), 0);
    assert_eq!(schedule_column(index, "ledger_file"), None);
    owe(index);
    assert_eq!(crate::maintain::run_round(), 0, "never");

    run_sql("SELECT cubelet.schedule_maintenance('debt_never_idx')");
    assert_eq!(
        crate::maintain::run_round(),
        1,
        "no longer opted out"
    );
}

/// An error of the test is the attempt's: recorded, and the other
/// schedules go on.
#[pg_test]
fn a_failed_test_is_a_failed_attempt() {
    install_am_opclasses();
    run_sql("SET cubelet.auto_maintain = on");
    for (table, seed) in [("debt_bad", 55), ("debt_good", 56)] {
        build_index_with_drift(table, seed, 1000, 0);
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[format!("{table}_idx").into()],
        )
        .expect("schedule_maintenance");
    }
    split_with(am_format_oid("debt_bad_idx"), |index, meta| {
        crate::engine::split::test_set_entry_chain_id(
            index, meta, 0, 999_999,
        )
    });

    assert_eq!(crate::maintain::run_round(), 0);

    let error = schedule_column("debt_bad_idx", "last_error");
    assert!(
        error.as_deref().is_some_and(|e| e.contains("corrupt")),
        "{error:?}"
    );
    assert!(
        schedule_column("debt_good_idx", "zero_reading").is_some()
    );
}

/// One row a schedule: its threshold, a fresh drift read, and the
/// last round's debt, in rebuilds, and excess, none before.
#[pg_test]
fn maintenance_status_reports_scheduled_indexes() {
    install_am_opclasses();
    let table = "maint_status_case";
    let index = format!("{table}_idx");
    build_index_with_drift(table, 7, 1000, 300);
    Spi::run_with_args(
        "SELECT cubelet.schedule_maintenance($1::REGCLASS, 1.5)",
        &[index.as_str().into()],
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
                get("debt_threshold"),
                row.get_by_name::<i64, _>("inserted_since_build")
                    .unwrap(),
                row.get_by_name::<i64, _>("total").unwrap(),
                get("drift_fraction"),
                [get("debt"), get("overread")],
                row.get_by_name::<bool, _>("queue_parked")
                    .unwrap()
                    .unwrap(),
            )
        })
    };

    let (name, threshold, inserted, total, drift, read, parked) =
        status();
    assert_eq!(name, index);
    assert_eq!(threshold, Some(1.5));
    assert_eq!(inserted, Some(300));
    assert_eq!(total, Some(1300));
    assert!(drift.is_some_and(|f| (f - 0.230769).abs() < 1e-5));
    assert_eq!(read, [None, None], "no round yet");
    assert!(!parked);

    run_sql("SET cubelet.auto_maintain = on");
    assert_eq!(crate::maintain::run_round(), 0);
    let (.., [debt, overread], _) = status();
    assert_eq!(debt, Some(0.0));
    assert!(overread.is_some());
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                debt = 0.25
            WHERE
                index_relid = $1::REGCLASS
        "#,
        &[index.as_str().into()],
    )
    .expect("a debt");
    let (.., [debt, _], _) = status();
    assert_eq!(debt, Some(0.25));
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
        run_fmt(
            "ALTER INDEX %I RENAME TO %I",
            &[&format!("{table}_idx"), &index],
        );
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.into()],
        )
        .expect("schedule_maintenance");
        run_fmt("ALTER INDEX %I RENAME TO %I", &[&index, &old]);
        Spi::run_with_args(
            r#"
                UPDATE pg_index
                SET
                    indisvalid = FALSE
                WHERE
                    indexrelid = $1::REGCLASS
            "#,
            &[old.as_str().into()],
        )
        .expect("a dead copy");
        run_fmt(
            "CREATE INDEX %I ON %I USING cubelet (embedding %I)",
            &[&index, &table, &opclass],
        );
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

/// The worker cannot read a temporary table, so an index on one gets
/// no schedule.
#[pg_test]
fn a_temporary_index_is_not_scheduled() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TEMPORARY TABLE sched_temp (
                embedding VECTOR(3)
            );

            CREATE INDEX sched_temp_idx ON sched_temp
                USING cubelet (embedding vector_l2_ops)
        "#,
    );
    let error = sql_error(
        "SELECT cubelet.schedule_maintenance('sched_temp_idx')",
    );
    assert_sql_error(
        &error,
        "0A000",
        &["sched_temp_idx", "temporary table"],
    );
    assert_sql_hint(&error, "REINDEX INDEX pg_temp");
}

/// A schedule parks at `cubelet.maintenance_max_attempts` failures
/// in a row, whatever that is set to.
#[pg_test]
fn a_schedule_parks_at_the_attempts_set() {
    install_am_opclasses();
    build_index_with_drift("park_at", 48, 100, 0);
    run_sql("SELECT cubelet.schedule_maintenance('park_at_idx')");
    let oid = am_format_oid("park_at_idx");
    let parked = || {
        Spi::get_one::<bool>(
            r#"
                SELECT queue_parked
                FROM cubelet.index_maintenance
                WHERE
                    index_relid = 'park_at_idx'::REGCLASS
            "#,
        )
        .expect("the schedule")
        .unwrap()
    };
    for most in [1, 2] {
        run_fmt(
            "SET cubelet.maintenance_max_attempts = %L",
            &[&most],
        );
        for failure in 1..=most {
            assert!(!parked(), "{most}, before failure {failure}");
            crate::maintain::record_failure(oid, "a test's");
        }
        assert!(parked(), "{most}");
        run_sql("SELECT cubelet.schedule_maintenance('park_at_idx')");
    }
}

/// A partitioned table's own index has no pages: its partitions' are
/// built, searched and scheduled, and the error that refuses it says
/// where to find them.
#[pg_test]
fn a_partitioned_tables_indexes_are_its_partitions() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE parted (
                id BIGINT,
                embedding VECTOR(4)
            )
            PARTITION BY RANGE (id);

            CREATE TABLE parted_a PARTITION OF parted
                FOR VALUES FROM (1) TO (101);

            CREATE TABLE parted_b PARTITION OF parted
                FOR VALUES FROM (101) TO (1001)
        "#,
    );
    bulk_insert_vectors(
        "parted",
        &deterministic_clustered_vectors(49, 200, 4, 3),
    );
    run_sql(
        "CREATE INDEX parted_idx ON parted USING cubelet (embedding \
         vector_l2_ops)",
    );
    run_sql("SET enable_seqscan = off");
    let plan = explain_lines(
        "SELECT id FROM parted ORDER BY embedding <-> '[1,2,3,4]' \
         LIMIT 5",
    )
    .join("\n");
    run_sql("RESET enable_seqscan");
    for index in ["parted_a_embedding_idx", "parted_b_embedding_idx"]
    {
        assert!(plan.contains(index), "{index}: {plan}");
    }

    for sql in [
        "SELECT cubelet.schedule_maintenance('parted_idx')",
        "SELECT * FROM cubelet.index_drift('parted_idx')",
        "SELECT * FROM cubelet.index_format('parted_idx')",
    ] {
        let error = sql_error(sql);
        assert_sql_error(
            &error,
            "42809",
            &["index of a partitioned table"],
        );
        assert_sql_hint(&error, "pg_inherits");
    }
    run_sql(
        "SELECT \
         cubelet.schedule_maintenance('parted_a_embedding_idx')",
    );
}

/// An index whose counts cannot be read leaves the other schedules
/// readable, and its own.
#[pg_test]
fn maintenance_status_survives_an_unreadable_index() {
    install_am_opclasses();
    for (table, seed) in [("status_bad", 50), ("status_good", 51)] {
        build_index_with_drift(table, seed, 100, 3);
        run_fmt(
            "SELECT cubelet.schedule_maintenance(%L)",
            &[&format!("{table}_idx")],
        );
    }
    let open = open_index_oid(am_format_oid("status_bad_idx"));
    crate::engine::metapage::test_corrupt_n_lists(
        open.index(),
        u32::MAX,
    );
    drop(open);
    let rows = Spi::get_one::<String>(
        r#"
            SELECT STRING_AGG(index_name || ' '
                || COALESCE(inserted_since_build::TEXT, '-'), ', '
                ORDER BY index_name)
            FROM cubelet.maintenance_status()
            WHERE
                index_name ~ '^status_(bad|good)_idx$'
        "#,
    )
    .expect("the rows");
    assert_eq!(
        rows.as_deref(),
        Some("status_bad_idx -, status_good_idx 3")
    );
}

/// The planner takes the metapage's insert count of a table never
/// analyzed: a cached metapage reads it anew.
#[pg_test]
fn a_cached_metapage_counts_later_inserts() {
    use crate::engine::metapage;

    install_am_opclasses();
    build_index_with_drift("meta_count", 52, 100, 0);
    let open = open_index_oid(am_format_oid("meta_count_idx"));
    let count = || metapage::read(open.index()).inserted_since_build;
    assert_eq!(count(), 0);

    run_sql(
        r#"
            INSERT INTO meta_count
            SELECT
                1000 + g,
                '[1, 2, 3, 4]'
            FROM GENERATE_SERIES(1, 3) AS g
        "#,
    );
    assert_eq!(count(), 3);
}

/// Calibration bits no build writes are a corrupt metapage.
#[pg_test]
fn a_calibration_of_unknown_bits_is_refused() {
    install_am_opclasses();
    build_index_with_drift("meta_bits", 53, 100, 0);
    let oid = am_format_oid("meta_bits_idx");
    let error = error_of(move || {
        let open = open_index_oid(oid);
        crate::engine::metapage::test_corrupt_queries_source(
            open.index(),
        );
        drop(open);
        let open = open_index_oid(oid);
        crate::engine::metapage::read(open.index());
    });
    assert_sql_error(&error, "XX002", &["calibration word"]);
}
