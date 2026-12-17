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
    // Only a corrupt catalog lets a 3-element vector into the
    // column, and only an index that is not ready for
    // inserts lets the row past `aminsert`'s own dimension check.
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
    run_sql(&format!(
        r#"
            UPDATE pg_index
            SET
                indisready = FALSE
            WHERE
                indexrelid = '{index}'::REGCLASS
        "#
    ));
    run_sql(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (100000, '[1,2,3]')
        "#
    ));
    run_sql(&format!(
        r#"
            UPDATE pg_index
            SET
                indisready = TRUE
            WHERE
                indexrelid = '{index}'::REGCLASS
        "#
    ));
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
    let table = "maint_round_reindex";
    build_index_with_drift(table, 2, 1000, 300);

    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.2)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let reindexed = crate::maintain::run_round(&[]);
    assert_eq!(
        reindexed, 1,
        "one scheduled index over threshold must be reindexed this \
         round"
    );

    let (inserted, total, drift_fraction) =
        drift_of(&format!("{table}_idx"));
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

    let reindexed = crate::maintain::run_round(&[]);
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

/// A native index below format 3 is offline until rebuilt, so the
/// maintenance round counts it as fully drifted and rebuilds
/// it however little it has drifted.
#[pg_test]
fn maintenance_auto_maintain_rebuilds_an_offline_index_far_below_its_threshold()
 {
    install_am_opclasses();
    let table = "maint_offline";
    // drift ~0.2308
    build_index_with_drift(table, 7, 1000, 300);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.5)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    am_format_set(&index, 1);
    assert_eq!(
        am_format_of(&index),
        (Some(1), false),
        "premise: offline"
    );
    // With cubelet.auto_reindex on, the stale pass rebuilds it.
    Spi::run("SET cubelet.auto_reindex = on").expect("auto_reindex");
    assert_eq!(crate::maintain::run_round(&[]), 0, "left alone");
    assert_eq!(am_format_of(&index), (Some(1), false));
    Spi::run("SET cubelet.auto_reindex = off").expect("auto_reindex");

    let reindexed = crate::maintain::run_round(&[]);

    assert_eq!(
        reindexed, 1,
        "an offline index is rebuilt in the next round"
    );
    assert_eq!(am_format_of(&index), (Some(3), true));
    let (inserted, ..) = drift_of(&index);
    assert_eq!(inserted, 0, "the rebuild reset the counter");
    let parked = Spi::get_one::<bool>(&format!(
        r#"
            SELECT queue_parked
            FROM cubelet.index_maintenance
            WHERE
                index_relid = '{index}'::REGCLASS
        "#
    ))
    .expect("read the schedule")
    .expect("a schedule row");
    assert!(!parked, "the schedule is not parked");
}

/// The worker's listing of indexes to rebuild: only the stale ones
/// that are valid, ready and not temporary, scheduled or not; an
/// invalid stale one is a leftover.
#[pg_test]
fn stale_for_worker_lists_only_valid_stale_indexes() {
    install_am_opclasses();
    for table in ["sfw_stale", "sfw_fresh", "sfw_invalid"] {
        am_format_native(table, false);
    }
    am_format_set("sfw_stale_idx", 2);
    am_format_set("sfw_invalid_idx", 2);
    Spi::run(
        "UPDATE pg_index SET indisvalid = FALSE WHERE indexrelid = \
         'sfw_invalid_idx'::REGCLASS",
    )
    .expect("invalidate");
    Spi::run(
        "CREATE TEMP TABLE sfw_temp (id BIGINT, embedding VECTOR(4))",
    )
    .expect("temp table");
    Spi::run(
        "CREATE INDEX sfw_temp_idx ON sfw_temp USING cubelet \
         (embedding vector_l2_ops)",
    )
    .expect("temp index");
    am_format_set("sfw_temp_idx", 2);
    Spi::run(
        "UPDATE pg_index SET indisready = FALSE WHERE indexrelid = \
         'sfw_fresh_idx'::REGCLASS",
    )
    .expect("unready");
    am_format_set("sfw_fresh_idx", 2);

    assert_eq!(
        crate::maintain::reindex::stale_for_worker().found,
        [am_format_oid("sfw_stale_idx")],
        "a current-format, invalid, unready or temporary index is \
         no work"
    );
    assert_eq!(
        crate::maintain::reindex::stale_leftovers(),
        [am_format_oid("sfw_invalid_idx")],
        "the invalid one is a leftover"
    );
}

/// An invalid copy `{index}_ccnew` (or `_ccold`) of `table_idx`'s
/// definition, as a failed or cut-short REINDEX CONCURRENTLY leaves.
fn dead_copy_of(
    table: &str,
    suffix: &str,
) -> pg_sys::Oid {
    let copy = format!("{table}_idx_{suffix}");
    Spi::run(&format!(
        "CREATE INDEX {copy} ON {table} USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 91)"
    ))
    .expect("create the copy");
    Spi::run(&format!(
        "UPDATE pg_index SET indisvalid = FALSE WHERE indexrelid = \
         '{copy}'::REGCLASS"
    ))
    .expect("invalidate the copy");

    am_format_oid(&copy)
}

/// The dead copies `dead_copies` finds for the stale indexes the
/// worker rebuilds and the leftovers it drops, scheduled or not: a
/// copy of an index not in the list is none, and with
/// `cubelet.auto_maintain` off an unscheduled index's copy is found
/// only through the list.
#[pg_test]
fn dead_copies_include_those_of_stale_indexes_and_leftovers() {
    install_am_opclasses();
    for table in ["dc_stale", "dc_fresh", "dc_old"] {
        am_format_native(table, false);
    }
    dead_copy_of("dc_stale", "ccnew");
    dead_copy_of("dc_fresh", "ccnew");
    let leftover = dead_copy_of("dc_old", "ccold");
    am_format_set("dc_old_idx_ccold", 2);
    am_format_set("dc_stale_idx", 2);
    let stale = am_format_oid("dc_stale_idx");
    let found = |stale: &[pg_sys::Oid], leftovers: &[pg_sys::Oid]| {
        let mut found: Vec<String> =
            crate::maintain::dead_copies(stale, leftovers)
                .iter()
                .map(|copy| copy.statement())
                .collect();
        found.sort();

        found
    };

    for auto_maintain in ["off", "on"] {
        Spi::run(&format!(
            "SET cubelet.auto_maintain = {auto_maintain}"
        ))
        .expect("set auto_maintain");
        assert_eq!(
            found(&[], &[]),
            Vec::<String>::new(),
            "auto_maintain {auto_maintain}: nothing is scheduled, \
             and no index is named"
        );
        assert_eq!(
            found(&[stale], &[]),
            ["DROP INDEX CONCURRENTLY IF EXISTS \
              public.dc_stale_idx_ccnew"],
            "auto_maintain {auto_maintain}: the stale index's copy, \
             not the fresh index's"
        );
        assert_eq!(
            found(&[], &[leftover]),
            ["DROP INDEX CONCURRENTLY IF EXISTS \
              public.dc_old_idx_ccold"],
            "auto_maintain {auto_maintain}: the leftover"
        );
        // An oid that is no index of the copy's definition (the
        // index was replaced) matches nothing.
        assert!(
            found(&[pg_sys::Oid::from(1u32)], &[]).is_empty(),
            "auto_maintain {auto_maintain}"
        );
    }
}

/// The concurrent round rebuilds nothing itself: it returns the
/// indexes due, an offline one whatever its threshold, and records
/// the checks that found nothing due.
#[pg_test]
fn due_round_returns_what_is_due_and_records_the_rest() {
    install_am_opclasses();
    // drift ~0.2308 each
    for (table, seed, threshold) in [
        ("due_past", 11, 0.2),
        ("due_short", 12, 0.5),
        ("due_offline", 13, 0.5),
    ] {
        build_index_with_drift(table, seed, 1000, 300);
        Spi::run(&format!(
            "SELECT cubelet.schedule_maintenance('{table}_idx', \
             {threshold})"
        ))
        .expect("schedule_maintenance");
    }
    am_format_set("due_offline_idx", 1);
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    // With cubelet.auto_reindex on, the stale pass has the offline
    // one, and a busy table is left alone; neither is recorded.
    Spi::run("SET cubelet.auto_reindex = on").expect("auto_reindex");
    let busy = [Spi::get_one::<pg_sys::Oid>(
        "SELECT 'due_past'::REGCLASS::OID",
    )
    .expect("the table")
    .unwrap()];
    assert!(crate::maintain::due_round(&busy).is_empty());
    Spi::run("SET cubelet.auto_reindex = off").expect("auto_reindex");

    let mut due: Vec<String> = crate::maintain::due_round(&[])
        .iter()
        .map(|d| d.statement())
        .collect();
    due.sort();
    assert_eq!(due.len(), 2, "{due:?}");
    assert!(due[0].ends_with(".due_offline_idx"), "{due:?}");
    assert!(due[1].ends_with(".due_past_idx"), "{due:?}");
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
        crate::maintain::due_round(&[]).is_empty(),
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
    assert!(crate::maintain::due_round(&[]).is_empty());
    let rows = Spi::get_one::<i64>(
        "SELECT COUNT(*) FROM cubelet.index_maintenance",
    )
    .expect("count the schedules")
    .unwrap();
    assert_eq!(rows, 1, "the gone index's schedule was purged");
}

/// An older layout tag (tag 1 in test builds) has no counts to
/// read, so it reports drift 1 and the next round rebuilds it.
#[pg_test]
fn maintenance_auto_maintain_rebuilds_an_older_layout_tag() {
    install_am_opclasses();
    let table = "maint_older_tag";
    // drift ~0.0909, far below the threshold
    build_index_with_drift(table, 9, 1000, 100);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}', 0.5)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    am_format_write(&index, 0, 1);
    assert_eq!(
        am_format_of(&index),
        (Some(3), false),
        "premise: offline"
    );
    // On, the stale pass would rebuild it instead.
    Spi::run("SET cubelet.auto_reindex = off").expect("auto_reindex");

    let reindexed = crate::maintain::run_round(&[]);

    assert_eq!(reindexed, 1, "rebuilt in the next round");
    assert_eq!(am_format_of(&index), (Some(3), true));
}

/// The worker settles a child's index from the catalog: still
/// there, it was not rebuilt, and it waits out its retry delay while
/// the next is picked; gone, its failures are forgotten.
#[pg_test]
fn the_stale_pass_backs_off_an_index_its_child_did_not_rebuild() {
    install_am_opclasses();
    for table in ["sp_a", "sp_b"] {
        am_format_native(table, false);
        am_format_set(&format!("{table}_idx"), 2);
    }
    let (a, b) =
        (am_format_oid("sp_a_idx"), am_format_oid("sp_b_idx"));
    let mut backoff = crate::maintain::StaleBackoff::new();
    let pass = |finished, backoff: &mut _| {
        let found = crate::maintain::pick_stale(
            finished,
            backoff,
            crate::maintain::Then::Pick,
        );

        (found.pending, found.next.map(|due| due.index_relid()))
    };

    assert_eq!(pass(None, &mut backoff), (2, Some(a)));
    assert_eq!(
        pass(Some(a), &mut backoff),
        (2, Some(b)),
        "a's child left it: b goes next"
    );
    assert_eq!(backoff.failures(a), 1);
    Spi::run("DROP INDEX sp_b_idx").expect("drop");
    assert_eq!(
        pass(Some(b), &mut backoff),
        (1, None),
        "b gone; a waits out its delay"
    );
    assert_eq!(backoff.failures(b), 0);
    // Not asked to pick: the count only.
    let found = crate::maintain::pick_stale(
        None,
        &mut backoff,
        crate::maintain::Then::Count,
    );
    assert!(found.pending == 1 && found.next.is_none());
}

/// With `cubelet.auto_reindex` off, a child that ended stays
/// unsettled; on again, its index, still stale, is a failure.
#[pg_test]
fn an_ended_child_waits_for_auto_reindex_to_be_settled() {
    install_am_opclasses();
    am_format_native("sp_off", false);
    am_format_set("sp_off_idx", 2);
    let index = am_format_oid("sp_off_idx");
    let mut rebuilds = crate::rebuilder::StaleRebuilds::new();
    rebuilds.test_ended(index);

    Spi::run("SET cubelet.auto_reindex = off").expect("off");
    assert_eq!(rebuilds.pass(), 0, "nothing runs");
    assert_eq!(rebuilds.failures(index), 0, "not settled");

    Spi::run("SET cubelet.auto_reindex = on").expect("on");
    assert_eq!(rebuilds.pass(), 1, "it still waits");
    assert_eq!(rebuilds.failures(index), 1, "settled: a failure");
}

/// A busy table's index is left alone by the plain round too:
/// nothing rebuilt, nothing recorded.
#[pg_test]
fn a_round_leaves_a_busy_tables_index_alone() {
    install_am_opclasses();
    let table = "maint_busy";
    build_index_with_drift(table, 21, 1000, 300);
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.1)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let busy = [am_format_oid(table)];
    assert_eq!(crate::maintain::run_round(&busy), 0);
    assert_eq!(drift_of(&format!("{table}_idx")).0, 300);
    let checked = Spi::get_one::<i64>(
        "SELECT count(*) FROM cubelet.index_maintenance WHERE \
         last_checked_at IS NOT NULL",
    )
    .expect("read the schedule")
    .unwrap();
    assert_eq!(checked, 0, "nothing recorded");
    assert_eq!(crate::maintain::run_round(&[]), 1, "then rebuilt");
}

/// The same for the concurrent round, the default.
#[pg_test]
fn a_concurrent_round_leaves_a_busy_tables_index_alone() {
    install_am_opclasses();
    let table = "due_busy";
    build_index_with_drift(table, 22, 1000, 300);
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{table}_idx', 0.1)"
    ))
    .expect("schedule_maintenance");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");

    let busy = [am_format_oid(table)];
    assert!(crate::maintain::due_round(&busy).is_empty());
    let checked = Spi::get_one::<i64>(
        "SELECT count(*) FROM cubelet.index_maintenance WHERE \
         last_checked_at IS NOT NULL",
    )
    .expect("read the schedule")
    .unwrap();
    assert_eq!(checked, 0, "nothing recorded");
    assert_eq!(crate::maintain::due_round(&[]).len(), 1, "then due");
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

    let reindexed = crate::maintain::run_round(&[]);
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
        let reindexed = crate::maintain::run_round(&[]);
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
    let reindexed = crate::maintain::run_round(&[]);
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
    let reindexed = crate::maintain::run_round(&[]);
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
    crate::maintain::due_round(&[]);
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
