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
        let error = sql_error(&format!(
            r#"
                SELECT *
                FROM cubelet.index_drift('{index}')
            "#
        ));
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
    let error = sql_error(&format!(
        "INSERT INTO meta_no_filter (id, embedding) VALUES (9000, \
         '{}'::VECTOR)",
        vector_literal(&vectors[0])
    ));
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
    let ready = if ready {
        "TRUE"
    } else {
        "FALSE"
    };
    run_sql(&format!(
        r#"
            UPDATE pg_index
            SET
                indisready = {ready}
            WHERE
                indexrelid = '{index}'::REGCLASS
        "#
    ));
}

/// Row 100000, a 3-element vector, in `table`'s 4-d `embedding`,
/// past the index `{table}_idx`. Only a corrupt catalog lets a
/// 3-element vector into the column, and only an index that is not
/// ready for inserts lets the row past `aminsert`'s own dimension
/// check.
fn insert_a_row_of_another_dimension(table: &str) {
    run_sql(&format!(
        r#"
            UPDATE pg_attribute
            SET
                atttypmod = - 1
            WHERE
                attrelid = '{table}'::REGCLASS
                AND attname = 'embedding'
        "#
    ));
    let index = format!("{table}_idx");
    set_index_ready(&index, false);
    run_sql(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (100000, '[1,2,3]')
        "#
    ));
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
        Spi::get_one::<String>(&format!(
            r#"
                SELECT ctid::TEXT
                FROM {table}
                WHERE
                    id = {id}
            "#
        ))
        .expect("ctid query")
        .expect("row exists")
    };
    let index = format!("{table}_idx");
    run_sql(&format!("ALTER TABLE {table} ADD COLUMN note text"));
    // Inserts leave half of each page free, so the HOT update
    // below fits beside the row.
    run_sql(&format!("ALTER TABLE {table} SET (fillfactor = 50)"));
    insert_a_row_of_another_dimension(table);
    let root = ctid(100000);
    // HOT: `note` is not indexed (a non-HOT update would reach
    // `aminsert` and fail there).
    PgTryBuilder::new(|| {
        run_sql(&format!(
            r#"
                UPDATE {table}
                SET
                    note = 'moved'
                WHERE
                    id = 100000
            "#
        ))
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
        crate::engine::scan::tid_of((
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
    let error = sql_error(&format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{}'
            LIMIT 1
        "#,
        vector_literal(&vectors[0])
    ));
    assert_sql_error(
        &error,
        "22000",
        &["has vector dimension 3, the index 4"],
    );
    let live_tid = live.trim_matches(|c| c == '(' || c == ')');
    assert_sql_hint(&error, &format!("ctid = '({live_tid})'"));
    let found = Spi::get_one::<i64>(&format!(
        r#"
            SELECT id
            FROM {table}
            WHERE
                ctid = '{live}'
        "#
    ));
    assert_eq!(
        found,
        Ok(Some(100000)),
        "the hint's ctid selects the row"
    );
}

/// A flat index's scan reads every heap row itself: one whose
/// vector has another dimension than the index is 22000 naming
/// its ctid there too, not scored on the components it has. A
/// `halfvec`'s halves are not read in place either.
#[pg_test]
fn a_flat_scan_refuses_a_heap_row_of_another_dimension() {
    install_am_opclasses();
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");

    for ty in ["vector", "halfvec"] {
        let table = format!("flat_dim_{ty}");
        let column = ty.to_uppercase();
        run_sql(&format!(
            r#"
                CREATE TABLE {table} (
                    id BIGINT PRIMARY KEY,
                    embedding {column}(4)
                )
            "#
        ));
        run_sql(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                VALUES
                    (1, '[1,2,3,4]'),
                    (2, '[4,3,2,1]')
            "#
        ));
        // Below the default threshold: flat.
        run_sql(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding {ty}_l2_ops)"
        ));
        insert_a_row_of_another_dimension(&table);

        let error = sql_error(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[1,2,3,4]'
                LIMIT 1
            "#
        ));
        assert_eq!(last_scan_mode(), "flat", "{ty}");
        assert_sql_error(
            &error,
            "22000",
            &["has vector dimension 3, the index 4"],
        );
        let ctid = Spi::get_one::<String>(&format!(
            r#"
                SELECT ctid::TEXT
                FROM {table}
                WHERE
                    id = 100000
            "#
        ))
        .expect("ctid query")
        .expect("row exists");
        assert_sql_hint(&error, &format!("WHERE ctid = '{ctid}'"));
    }
}

/// A column whose type is not `vector` itself (a domain over it
/// passes the opclass) is 42804 with a hint naming the fix.
#[pg_test]
fn ambuild_refuses_a_domain_over_vector_with_a_hint() {
    install_am_opclasses();
    run_sql("CREATE DOMAIN ambuild_vec AS VECTOR(4)");
    run_sql(
        r#"
            CREATE TABLE ambuild_domain (
                id BIGINT,
                embedding AMBUILD_VEC,
                tenant INTEGER
            )
        "#,
    );

    // With a filter column too: the domain is already first, so
    // the hint is not the column-order one.
    for key in ["", ", tenant"] {
        let error = sql_error(&format!(
            "CREATE INDEX ON ambuild_domain USING cubelet \
             (embedding vector_l2_ops{key})"
        ));
        assert_sql_error(
            &error,
            "42804",
            &["has type ambuild_vec, not vector"],
        );
        assert_sql_hint(&error, "vector(n)");
        assert!(
            !error
                .hint
                .as_deref()
                .unwrap_or_default()
                .contains("FIRST column"),
            "{key:?}: {error:?}"
        );
    }
}

#[pg_test]
fn maintenance_auto_maintain_on_reindexes_past_threshold_and_resets_drift()
 {
    install_am_opclasses();
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    // Lists, then a flat index: each drifts by ~0.23.
    for (table, n_build, n_extra, flat) in [
        ("maint_round_reindex", 1000, 300, false),
        ("maint_round_flat", 500, 150, true),
    ] {
        build_index_with_drift(table, 2, n_build, n_extra);
        let index = format!("{table}_idx");
        assert_eq!(index_meta(&index).is_flat, flat, "{table}");
        Spi::run(&format!(
            "SELECT cubelet.schedule_maintenance('{index}', 0.2)"
        ))
        .expect("schedule_maintenance");

        let reindexed = crate::maintain::run_round();
        assert_eq!(
            reindexed, 1,
            "{table}: one scheduled index over threshold must be \
             reindexed this round"
        );

        let (inserted, total, drift_fraction) = drift_of(&index);
        assert_eq!(
            inserted, 0,
            "{table}: REINDEX must reset inserted_since_build"
        );
        assert_eq!(
            total,
            (n_build + n_extra) as i64,
            "{table}: REINDEX must recount the full current table"
        );
        assert_eq!(drift_fraction, 0.0, "{table}");
        assert_eq!(index_meta(&index).is_flat, flat, "{table}");
    }
}

/// A round schedules a flat index that inserts grew to twice its
/// `small_n_threshold`, in its table owner's name, and the rebuild
/// makes it lists. Not a row short of that, nor with
/// `cubelet.auto_maintain` off.
#[pg_test]
fn a_round_schedules_and_rebuilds_an_outgrown_flat_index() {
    install_am_opclasses();
    let table = "maint_outgrown";
    let index = format!("{table}_idx");
    // 500 rows build flat under the default threshold of 1,000.
    build_index_with_drift(table, 31, 500, 1_499);
    Spi::run(&format!(
        "CREATE ROLE {table}_owner; ALTER TABLE {table} OWNER TO \
         {table}_owner"
    ))
    .expect("an owner");
    let schedules = || {
        Spi::get_one::<i64>(&format!(
            "SELECT COUNT(*) FROM cubelet.index_maintenance WHERE \
             index_relid = '{index}'::REGCLASS AND drift_threshold \
             = 0.2 AND scheduled_by = '{table}_owner'::REGROLE"
        ))
        .expect("count")
        .unwrap()
    };
    Spi::run("SET cubelet.auto_maintain = on").expect("on");
    assert_eq!(crate::maintain::run_round(), 0, "1,999 rows");
    assert_eq!(schedules(), 0, "1,999 rows");

    Spi::run(&format!(
        "INSERT INTO {table} VALUES (2000, '[1, 2, 3, 4]')"
    ))
    .expect("the 2,000th row");
    Spi::run("SET cubelet.auto_maintain = off").expect("off");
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

#[pg_test]
fn maintenance_threshold_not_reached_skips_reindex() {
    install_am_opclasses();
    let table = "maint_threshold_not_met";
    // drift ~0.2308
    build_index_with_drift(table, 4, 1000, 300);

    // Threshold ABOVE the actual drift — must not fire.
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.5)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let reindexed = crate::maintain::run_round();
    assert_eq!(
        reindexed, 0,
        "drift below threshold must not reindex"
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
    // drift ~0.2308 each
    for (table, seed, threshold) in [
        ("due_past", 11, 0.2),
        ("due_short", 12, 0.5),
        ("due_unreadable", 13, 0.5),
    ] {
        build_index_with_drift(table, seed, 1000, 300);
        Spi::run(&format!(
            "SELECT cubelet.schedule_maintenance('{table}_idx', \
             {threshold})"
        ))
        .expect("schedule_maintenance");
    }
    am_format_set("due_unreadable_idx", 1);
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let mut due: Vec<String> = crate::maintain::due_round()
        .iter()
        .map(|d| d.statement())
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
        Spi::run(&format!(
            "SELECT cubelet.schedule_maintenance('{table}_idx', 0.1)"
        ))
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
        "UPDATE cubelet.index_maintenance SET queue_parked = TRUE \
         WHERE index_relid = 'due_parked_idx'::REGCLASS",
    )
    .expect("park");
    Spi::run("DROP INDEX due_gone_idx").expect("drop");
    assert!(crate::maintain::due_round().is_empty());
    let rows = Spi::get_one::<i64>(
        "SELECT COUNT(*) FROM cubelet.index_maintenance",
    )
    .expect("count the schedules")
    .unwrap();
    assert_eq!(rows, 1, "the gone index's schedule was purged");
}

#[pg_test]
fn maintenance_auto_maintain_off_never_fires() {
    install_am_opclasses();
    let table = "maint_auto_off";
    // drift ~0.2308
    build_index_with_drift(table, 5, 1000, 300);

    // Threshold well below the actual drift — would fire if
    // enabled.
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.1)"
    ))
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
    Spi::run(&format!("CREATE SCHEMA {schema}"))
        .expect("create schema");
    Spi::run(&format!("CREATE ROLE {owner_role}"))
        .expect("create role");

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#
    ))
    .expect("create table");
    // drift ~0.2308
    let vectors = deterministic_clustered_vectors(6, 1300, 4, 5);
    bulk_insert_vectors(&table, &vectors[..1000]);
    Spi::run(&format!(
        "CREATE INDEX maint_park_case_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create pg_cubelet index");
    insert_more_vectors(&table, &vectors, 1000, 1300);
    let index = format!("{schema}.maint_park_case_idx");
    Spi::run(&format!("ALTER TABLE {table} OWNER TO {owner_role}"))
        .expect("transfer table ownership");

    // Scheduling itself is done by this (superuser) test
    // connection — ownership transfer doesn't change
    // who's ALLOWED to schedule (the ownership check
    // bypasses for superuser, same as REINDEX's
    // own rule), only who the REINDEX actually runs as.
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.1)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let max_attempts = Spi::get_one::<i32>(
        "SELECT current_setting('cubelet.maintenance_max_attempts'\
         )::INTEGER",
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
                    &format!(
                        r#"
                            SELECT
                                attempts,
                                queue_parked,
                                last_error
                            FROM cubelet.index_maintenance
                            WHERE
                                index_relid = '{index}'::REGCLASS
                        "#
                    ),
                    None,
                    &[],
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

    // A parked schedule is skipped even though drift still clears
    // the threshold — the poison escape valve, not a
    // silent infinite retry.
    let reindexed = crate::maintain::run_round();
    assert_eq!(reindexed, 0, "a parked schedule must be skipped");

    // The operator fixes the actual underlying problem (grants
    // the owner schema USAGE), then re-schedules — the
    // one retry hatch this module has — which clears the
    // park, and the next round succeeds.
    Spi::run(&format!(
        "GRANT USAGE ON SCHEMA {schema} TO {owner_role}"
    ))
    .expect("grant schema usage — fixes the real underlying problem");
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.1)"
    ))
    .expect("re-schedule clears the park");
    let reindexed = crate::maintain::run_round();
    assert_eq!(
        reindexed, 1,
        "re-scheduling must clear the park and let the next round \
         reindex"
    );

    Spi::run(&format!("DROP SCHEMA {schema} CASCADE"))
        .expect("drop schema (and its table)");
    Spi::run(&format!("DROP ROLE {owner_role}")).expect("drop role");
}

#[pg_test]
fn maintenance_status_reports_scheduled_indexes() {
    install_am_opclasses();
    let table = "maint_status_case";
    build_index_with_drift(table, 7, 1000, 300);
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.2)"
    ))
    .expect("schedule_maintenance");

    let (
        index_name,
        drift_threshold,
        inserted,
        total,
        drift_fraction,
        queue_parked,
    ) = Spi::connect(|client| {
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
        let row =
            rows.next().expect("maintenance_status returned a row");
        (
            row.get_by_name::<String, _>("index_name")
                .unwrap()
                .unwrap(),
            row.get_by_name::<f64, _>("drift_threshold")
                .unwrap()
                .unwrap(),
            row.get_by_name::<i64, _>("inserted_since_build")
                .unwrap(),
            row.get_by_name::<i64, _>("total").unwrap(),
            row.get_by_name::<f64, _>("drift_fraction").unwrap(),
            row.get_by_name::<bool, _>("queue_parked")
                .unwrap()
                .unwrap(),
        )
    });
    assert_eq!(index_name, format!("{table}_idx"));
    assert_eq!(drift_threshold, 0.2);
    assert_eq!(inserted, Some(300));
    assert_eq!(total, Some(1300));
    assert!(
        drift_fraction.is_some_and(|f| (f - 0.230769).abs() < 1e-5)
    );
    assert!(!queue_parked);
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
            format!("ALTER INDEX {table}_idx RENAME TO {index}"),
            format!("SELECT cubelet.schedule_maintenance('{index}')"),
            format!("ALTER INDEX {index} RENAME TO {old}"),
            format!(
                "UPDATE pg_index SET indisvalid = FALSE WHERE \
                 indexrelid = '{old}'::REGCLASS"
            ),
            format!(
                "CREATE INDEX {index} ON {table} USING cubelet \
                 (embedding {opclass})"
            ),
        ] {
            Spi::run(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        if taken {
            Spi::run(&format!(
                "SELECT cubelet.schedule_maintenance('{index}')"
            ))
            .expect("schedule the replacement");
        }
        olds.push(old);
    }
    // Moved even with maintenance off: the user may drop `_ccold`.
    Spi::run("SET cubelet.auto_maintain = off").expect("off");
    crate::maintain::due_round();
    let keyed = |index: &str| {
        Spi::get_one::<i64>(&format!(
            "SELECT COUNT(*) FROM cubelet.index_maintenance WHERE \
             index_relid = '{index}'::REGCLASS"
        ))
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
