// ---- metapage format version (in-place upgrades) ----

/// The format word `index`'s `fork` stores on disk: the page
/// header (24 bytes), then the last word of the metapage
/// payload, little-endian.
fn am_format_stored(
    index: &str,
    fork: &str,
) -> i64 {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let at = 24 + crate::engine::metapage::FORMAT_OFFSET;

    Spi::get_one::<i64>(&format!(
        r#"
            SELECT get_byte(p, {at})::BIGINT + (get_byte(p,
                {})::BIGINT << 8) + (get_byte(p, {})::BIGINT <<
                16) + (get_byte(p, {})::BIGINT << 24)
            FROM get_raw_page('{index}', '{fork}', 0) AS p
        "#,
        at + 1,
        at + 2,
        at + 3
    ))
    .expect("format word query")
    .expect("format word is not NULL")
}

/// One `ambulkdelete` pass over `index` through Postgres's own
/// entry point (a real `VACUUM` cannot run in a test's
/// transaction), with a callback that kills nothing; with
/// `cleanup`, an `amvacuumcleanup` pass after it, as each cycle
/// of an autovacuum does.
fn vacuum_pass(
    index: &str,
    heap: &str,
    cleanup: bool,
) {
    unsafe extern "C-unwind" fn keep(
        _tid: *mut pg_sys::ItemPointerData,
        _state: *mut std::ffi::c_void,
    ) -> bool {
        false
    }
    const LOCK: pg_sys::LOCKMODE =
        pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;

    // SAFETY: opened and closed here under one lock; `info` is
    // zeroed but for the fields `index_bulk_delete` reads.
    unsafe {
        let index_rel =
            pg_sys::index_open(am_format_oid(index), LOCK);
        let heap_rel = pg_sys::table_open(am_format_oid(heap), LOCK);
        let mut info: pg_sys::IndexVacuumInfo = std::mem::zeroed();
        info.index = index_rel;
        info.heaprel = heap_rel;
        info.message_level = pg_sys::DEBUG1 as i32;
        let stats = pg_sys::index_bulk_delete(
            &mut info,
            std::ptr::null_mut(),
            Some(keep),
            std::ptr::null_mut(),
        );
        if cleanup {
            pg_sys::index_vacuum_cleanup(&mut info, stats);
        }
        pg_sys::table_close(heap_rel, LOCK);
        pg_sys::index_close(index_rel, LOCK);
    }
}

/// An index built by this release carries format 3: plain,
/// filtered, and the init fork of an unlogged one.
#[pg_test]
fn am_format_fresh_indexes_report_3() {
    for (table, filtered) in
        [("am_fmt_plain", false), ("am_fmt_filtered", true)]
    {
        am_format_native(table, filtered);
        let index = format!("{table}_idx");
        assert_eq!(am_format_of(&index), (Some(3), true), "{table}");
        assert_eq!(
            am_format_stored(&index, "main"),
            current_format_word(),
            "{table}"
        );
    }

    install_am_opclasses();
    Spi::run(
        r#"
            CREATE UNLOGGED TABLE am_fmt_unlogged (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
    )
    .expect("create unlogged table");
    Spi::run(
        "CREATE INDEX am_fmt_unlogged_idx ON am_fmt_unlogged USING \
         cubelet (embedding vector_l2_ops)",
    )
    .expect("create unlogged index");
    assert_eq!(
        am_format_stored("am_fmt_unlogged_idx", "init"),
        current_format_word()
    );
}

/// An index of an older format is refused, and REINDEX stamps the
/// current one; an insert before that keeps the word.
#[pg_test]
fn am_format_older_index_is_refused_until_reindex() {
    for (table, filtered) in
        [("am_fmt_zero", false), ("am_fmt_zero_f", true)]
    {
        let vectors = am_format_native(table, filtered);
        let index = format!("{table}_idx");
        let query = &vectors[7];

        // An insert bumps the counter in place, without touching
        // the word.
        let extra = vector_literal(&vectors[0]);
        let tenant = if filtered {
            ", 1"
        } else {
            ""
        };
        let columns = if filtered {
            ", tenant"
        } else {
            ""
        };
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding{columns})
                    VALUES (9000, '{extra}'::vector{tenant})
            "#
        ))
        .expect("insert into a format-3 index");
        vacuum_pass(&index, table, false);
        let before = nearest_ids(table, query, 10, false);
        assert!(!before.is_empty(), "{table}");

        am_format_set(&index, 2);
        assert_eq!(am_format_of(&index), (Some(2), false), "{table}");
        assert_eq!(am_format_stored(&index, "main"), 2, "{table}");

        let named = format!(
            "pg_cubelet index '{index}' has format version 2"
        );
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        let error = sql_error(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '{}'::VECTOR
                LIMIT 3
            "#,
            vector_literal(query)
        ));
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert_sql_error(
            &error,
            "55000",
            &[&named, "this build reads", "REINDEX it"],
        );

        Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
        assert_eq!(am_format_of(&index), (Some(3), true), "{table}");
        assert_eq!(
            am_format_stored(&index, "main"),
            current_format_word(),
            "{table}"
        );
        assert_eq!(
            nearest_ids(table, query, 10, false),
            before,
            "{table}: scan"
        );
    }
}

/// A newer format (4) is refused on scan, insert, vacuum and the
/// drift readers with 55000 and the REINDEX hint (a row with a NULL
/// vector, which has no index record, still inserts), `index_format`
/// still reports it, and REINDEX repairs the index.
#[pg_test]
fn am_format_newer_native_index_is_refused_until_reindex() {
    let table = "am_fmt_newer";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    let query = vector_literal(&vectors[7]);
    let before = nearest_ids(table, &vectors[7], 10, false);
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}')"
    ))
    .expect("schedule maintenance");

    am_format_set(&index, 4);
    assert_eq!(am_format_of(&index), (Some(4), false));

    let named =
        format!("pg_cubelet index '{index}' has format version 4");
    let refused = |error: SqlError| {
        assert_sql_error(
            &error,
            "55000",
            &[&named, "reads up to 3", "REINDEX it"],
        );
    };
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    refused(sql_error(&format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{query}'::VECTOR
            LIMIT 3
        "#
    )));
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    refused(sql_error(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9000, '{query}'::VECTOR)
        "#
    )));
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9001, NULL)
        "#
    ))
    .expect("a NULL vector reads no metapage");
    refused(error_of(|| vacuum_pass(&index, table, false)));
    refused(sql_error(&format!(
        r#"
            SELECT *
            FROM cubelet.index_drift('{index}')
        "#
    )));
    refused(sql_error(
        r#"
            SELECT *
            FROM cubelet.maintenance_status()
        "#,
    ));

    Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
    assert_eq!(am_format_of(&index), (Some(3), true));
    assert_eq!(nearest_ids(table, &vectors[7], 10, false), before);
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9000, '{query}'::VECTOR)
        "#
    ))
    .expect("insert after REINDEX");
}

/// A newer page layout is refused before any field is read: a
/// metric code the newer build added is 55000 "REINDEX it" at a
/// scan and an insert, not a corrupt index.
#[pg_test]
fn am_format_a_newer_layout_is_refused_before_its_fields_are_read() {
    let table = "am_fmt_newer_layout";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    am_format_set(&index, 3 | 4 << 8);
    // The metric, flat, filter-kind and pad bytes.
    am_format_write(&index, 4, 0xFF);
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    let error = sql_error(&format!(
        "SELECT id FROM {table} ORDER BY embedding <-> '{}'::VECTOR \
         LIMIT 3",
        vector_literal(&vectors[7])
    ));
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    let refused = |error: SqlError| {
        assert_sql_error(
            &error,
            "55000",
            &["format version 3 with page layout 4", "REINDEX it"],
        );
    };
    refused(error);
    refused(sql_error(&format!(
        "INSERT INTO {table} (id, embedding) VALUES (9000, \
         '{}'::VECTOR)",
        vector_literal(&vectors[7])
    )));
}

/// `(num_pages, estimated_count)` of one `ambulkdelete` pass over
/// `index` that kills nothing, and whether `amvacuumcleanup` without
/// one returns no stats.
fn vacuum_stats(
    index: &str,
    heap: &str,
) -> (u32, bool, bool) {
    unsafe extern "C-unwind" fn keep(
        _tid: *mut pg_sys::ItemPointerData,
        _state: *mut std::ffi::c_void,
    ) -> bool {
        false
    }
    const LOCK: pg_sys::LOCKMODE =
        pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;

    // SAFETY: as `vacuum_pass`.
    unsafe {
        let index_rel =
            pg_sys::index_open(am_format_oid(index), LOCK);
        let heap_rel = pg_sys::table_open(am_format_oid(heap), LOCK);
        let mut info: pg_sys::IndexVacuumInfo = std::mem::zeroed();
        info.index = index_rel;
        info.heaprel = heap_rel;
        info.message_level = pg_sys::DEBUG1 as i32;
        let stats = pg_sys::index_bulk_delete(
            &mut info,
            std::ptr::null_mut(),
            Some(keep),
            std::ptr::null_mut(),
        );
        let swept = ((*stats).num_pages, (*stats).estimated_count);
        let cleaned = pg_sys::index_vacuum_cleanup(
            &mut info,
            std::ptr::null_mut(),
        );
        pg_sys::table_close(heap_rel, LOCK);
        pg_sys::index_close(index_rel, LOCK);
        (swept.0, swept.1, cleaned.is_null())
    }
}

/// VACUUM keeps an index's `pg_class` statistics true: a sweep
/// reports the index's pages, a cleanup with no sweep reports
/// nothing, and an offline index's sweep is marked estimated (and
/// warns once, not again at cleanup).
#[pg_test]
fn am_format_vacuum_keeps_the_index_statistics() {
    let table = "am_fmt_vacstats";
    am_format_native(table, false);
    let index = format!("{table}_idx");
    let pages = Spi::get_one::<i64>(&format!(
        "SELECT pg_relation_size('{index}') / \
         current_setting('block_size')::int"
    ))
    .expect("size")
    .expect("a size");
    assert_eq!(
        vacuum_stats(&index, table),
        (pages as u32, false, true)
    );

    am_format_set(&index, 2);
    let (_, estimated, cleaned) = vacuum_stats(&index, table);
    assert!(estimated && cleaned);
    let (_, warnings) =
        capture_warnings(|| vacuum_pass(&index, table, true));
    assert_eq!(
        warnings.iter().filter(|w| w.contains(&index)).count(),
        1,
        "{warnings:?}"
    );
}

/// `index_format` takes a pg_cubelet index only, and reports a
/// block 0 it does not know as NULL.
#[pg_test]
fn am_format_index_format_rejects_other_relations_and_unknown_pages()
{
    am_format_native("am_fmt_misc", false);
    for relation in ["am_fmt_misc", "am_fmt_misc_pkey"] {
        let error = sql_error(&format!(
            r#"
                SELECT *
                FROM cubelet.index_format('{relation}')
            "#
        ));
        assert!(
            error.message.contains(relation)
                && error.message.contains(
                    "is not a pg_cubelet access-method index"
                ),
            "{error:?}"
        );
    }
    am_format_write("am_fmt_misc_idx", 0, 99);
    assert_eq!(am_format_of("am_fmt_misc_idx"), (None, false));
}

/// An older layout tag (tag 1 in test builds) reads as needing a
/// REINDEX, with no field decoded: scans refuse the index, inserts
/// skip it, the planner, VACUUM and the drift readers warn and go on
/// (counts NULL, drift 1), `doctor` lists it for
/// `reindex_native_indexes`, which rebuilds it.
#[pg_test]
fn am_format_an_older_layout_tag_needs_a_reindex() {
    let table = "am_fmt_tag1";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    let query = vector_literal(&vectors[7]);
    let before = nearest_ids(table, &vectors[7], 10, false);
    run_sql(&format!(
        "SELECT cubelet.schedule_maintenance('{index}')"
    ));
    am_format_write(&index, 0, 1);
    assert_eq!(am_format_of(&index), (Some(3), false));

    let refused = |error: SqlError| {
        assert_sql_error(
            &error,
            "55000",
            &[&format!(
                "pg_cubelet index '{index}' has older metapage \
                 layout 1"
            )],
        );
    };
    let sql = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{query}'::VECTOR
            LIMIT 3
        "#
    );
    let (_, warnings) = capture_warnings(|| explain_lines(&sql));
    nf_warns_to_reindex(&warnings, &index, "the planner");
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    refused(sql_error(&sql));
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    run_sql(&format!(
        "INSERT INTO {table} (id, embedding) VALUES (9000, \
         '{query}'::VECTOR)"
    ));
    assert_eq!(
        am_format_stored(&index, "main"),
        current_format_word() | 1 << 16,
        "the skip marked the older tag's index too"
    );
    run_sql(&format!(
        "INSERT INTO {table} (id, embedding) VALUES (9001, NULL)"
    ));
    let (_, warnings) =
        capture_warnings(|| vacuum_pass(&index, table, true));
    nf_warns_to_reindex(&warnings, &index, "VACUUM");
    let (_, estimated, cleaned) = vacuum_stats(&index, table);
    assert!(estimated && cleaned, "VACUUM keeps its statistics");

    let (calibration, warnings) = capture_warnings(|| {
        Spi::get_one::<bool>(&format!(
            "SELECT nprobe IS NULL AND pool IS NULL AND \
             calib_samples = 0 AND queries_count = 0 FROM \
             cubelet.index_calibration('{index}')"
        ))
    });
    assert_eq!(calibration.expect("index_calibration"), Some(true));
    nf_warns_to_reindex(&warnings, &index, "index_calibration");

    let no_drift = "inserted_since_build IS NULL AND total IS NULL \
                    AND drift_fraction = 1";
    let (drift, warnings) = capture_warnings(|| {
        Spi::get_one::<bool>(&format!(
            "SELECT {no_drift} FROM cubelet.index_drift('{index}')"
        ))
    });
    assert_eq!(drift.expect("index_drift"), Some(true));
    nf_warns_to_reindex(&warnings, &index, "index_drift");
    assert_eq!(
        Spi::get_one::<bool>(&format!(
            "SELECT bool_and({no_drift}) AND count(*) = 1 FROM \
             cubelet.maintenance_status()"
        ))
        .expect("maintenance_status"),
        Some(true)
    );
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "index_format");
    let hint = hint.unwrap_or_default();
    assert!(
        status == "fail"
            && detail.contains(&format!("public.{index}"))
            && hint.contains("reindex_native_indexes")
            && !hint.contains("REINDEX INDEX"),
        "{status}: {detail} / {hint}"
    );

    assert_eq!(
        reindex_rows(false),
        [(format!("public.{index}"), "rebuilt".to_string())]
    );
    assert_eq!(am_format_of(&index), (Some(3), true));
    // The row inserted meanwhile (9000) is a neighbour now.
    let after: Vec<_> = nearest_ids(table, &vectors[7], 11, false)
        .into_iter()
        .filter(|id| *id != 9000)
        .take(10)
        .collect();
    assert_eq!(after, before);
}

/// pg_pinecone's layout tags (2, 3) are unknown: refused like a
/// corrupt block 0, and not `reindex_native_indexes`' to rebuild.
#[pg_test]
fn am_format_pg_pinecone_layout_tags_are_unknown() {
    let table = "am_fmt_pinecone";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    let sql = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{}'::VECTOR
            LIMIT 3
        "#,
        vector_literal(&vectors[7])
    );

    for tag in [2, 3] {
        am_format_write(&index, 0, tag);
        assert_eq!(am_format_of(&index), (None, false), "tag {tag}");
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        let error = sql_error(&sql);
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert_sql_error(
            &error,
            "55000",
            &[&format!("index metapage has unknown version {tag}")],
        );
        assert!(reindex_rows(true).is_empty(), "tag {tag}");
    }
}

/// `cached_directory`'s own per-page bound
/// — a directory page whose on-page `n_entries` header claims
/// more entries than could ever physically fit must raise a
/// clean "corrupt" ERROR instead of copying past the page (or
/// the destination allocation)'s bounds.
#[pg_test]
fn scan_cached_directory_rejects_oversized_n_entries() {
    install_am_opclasses();
    let table = "scan_dir_corrupt_n_entries";
    let dim = 4;
    let n = 300;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(81, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10, \
         seed = 81)"
    ))
    .expect("create clustered pg_cubelet index");

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat, "fixture sanity: clustered build");
        crate::engine::scan::test_corrupt_directory_n_entries(
            index,
            meta.centroid_dir_start,
            u32::MAX / 2,
        );
        drop(index_open);
    }

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#
        ))
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "an oversized n_entries must raise a clean ERROR, not crash",
    );
    assert!(message.contains("corrupt"), "message = {message}");
}

/// The filter-stats page's bound: a header claiming more entries
/// than the writer ever stores must raise a clean "corrupt"
/// ERROR on a filtered scan, not size an allocation from it
/// (which aborts the backend where the OS refuses it).
#[pg_test]
fn scan_filter_stats_page_rejects_an_oversized_n_entries() {
    install_am_opclasses();
    let table = "scan_stats_corrupt_n_entries";
    let (dim, n, n_tenants) = (4, 600, 5);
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
    let vectors =
        deterministic_clustered_vectors(82, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (small_n_threshold \
         = 10, seed = 82)"
    ))
    .expect("create filtered clustered index");

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat, "fixture sanity: clustered build");
        assert_ne!(
            meta.stats_start,
            crate::engine::metapage::INVALID_BLOCK,
            "fixture sanity: a filtered index has a stats page"
        );
        crate::engine::stats::test_corrupt_n_entries(
            index,
            meta.stats_start,
            u32::MAX,
        );
        drop(index_open);
    }

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT id
                FROM {table}
                WHERE
                    tenant = 3
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#
        ))
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "an oversized n_entries must raise a clean ERROR",
    );
    assert!(
        message.contains("corrupt stats page")
            && message.contains("exceeds"),
        "message = {message}"
    );
}

/// A cyclic list-page chain (crafted by pointing a single-page
/// list's `next_block` back at itself) must raise a clean ERROR
/// naming the corruption, never hang the backend.
#[pg_test]
fn scan_list_chain_cycle_errors_cleanly_not_hang() {
    install_am_opclasses();
    let table = "scan_list_cycle_guard";
    let dim = 4;
    let n = 300;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(84, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10, \
         seed = 84, n_lists = 1)"
    ))
    .expect("create single-list clustered pg_cubelet index");

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat, "fixture sanity: clustered build");
        let heads =
            crate::engine::vacuum::read_list_heads(index, &meta);
        let head = heads[0];
        assert_ne!(
            head,
            crate::engine::metapage::INVALID_BLOCK,
            "fixture sanity: the single list must have records"
        );
        // Self-loop: the list's own (only) page points its
        // `next_block` back at itself.
        crate::engine::vacuum::test_set_next_block(index, head, head);
        drop(index_open);
    }

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#
        ))
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError (or hang)",
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "a cyclic list-page chain must raise a clean ERROR, not hang",
    );
    assert!(
        message.to_lowercase().contains("cyclic")
            || message.to_lowercase().contains("corrupt"),
        "message = {message}"
    );
}

/// A stored vector whose finite 1e20 components overflow to Inf in
/// our arithmetic (cosine: `Inf/Inf = NaN`) must abort neither a
/// clustered `CREATE INDEX` (k-means, final assign) nor a later
/// `INSERT`'s nearest-centroid append.
#[pg_test]
fn am_build_and_insert_tolerate_inf_overflow_vectors() {
    install_am_opclasses();
    let table = "am_nan_build";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(23, 200, dim, 4);
    bulk_insert_vectors(table, &vectors);
    // The poison row: finite f32 components whose squared
    // magnitude overflows f32 (1e20^2 = 1e40 > f32::MAX)
    // — same vector class as the query-side test.
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9001, '[1e20,1e20,1e20,1e20]')
        "#
    ))
    .expect("insert overflow row");

    // Clustered COSINE build: final assign runs nearest_centroid
    // over every row, the poison one included.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_cosine_ops) WITH (small_n_threshold = \
         10, seed = 23)"
    ))
    .expect(
        "clustered build over an Inf-overflow row must not panic",
    );

    // Insert path: aminsert's own nearest-centroid append on
    // another poison row — panic-free too.
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9002, '[-1e20,1e20,-1e20,1e20]')
        "#
    ))
    .expect("aminsert of an Inf-overflow row must not panic");

    // The index still answers a normal query.
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    let n: i64 = Spi::get_one(&format!(
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM {table}
                ORDER BY embedding <=> '{}'::VECTOR
                LIMIT 10
            ) AS s
        "#,
        vector_literal(&vectors[0])
    ))
    .expect("post-build scan")
    .expect("count NOT NULL");
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
    assert_eq!(n, 10, "the index must still serve normal queries");
}

/// A query vector engineered so the
/// RaBitQ distance ESTIMATE overflows to `Infinity -
/// Infinity` (NaN) for essentially every candidate must never
/// abort the scan — `nan_last` (not
/// `partial_cmp().expect(...)`) sorts a NaN candidate to
/// the "worse" end instead of panicking mid-sort/mid-selection.
#[pg_test]
fn scan_nan_estimated_distance_never_errors_the_scan() {
    install_am_opclasses();
    let table = "scan_nan_guard";
    let dim = 4;
    let n = 300;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(85, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 10, \
         seed = 85)"
    ))
    .expect("create clustered pg_cubelet index");

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    // `1e20` is a perfectly valid (finite) `f32` component
    // pgvector itself accepts — the overflow to
    // `Infinity` (and, downstream in `estimate_distance`'
    // s `Infinity - Infinity` L2 formula, to NaN) happens
    // entirely inside pg_cubelet's own arithmetic, on ordinary
    // SQL input, no page corruption needed.
    let ids: Vec<i64> = Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT id
                        FROM {table}
                        ORDER BY embedding <->
                            '[1e20,0,0,0]'::VECTOR
                        LIMIT 5
                    "#
                ),
                None,
                &[],
            )
            .expect("a NaN-inducing query must not error the scan")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    });
    assert!(!ids.is_empty(), "must still return some rows, not zero");
}

/// A row at a NaN distance (`inf - inf` in the dot product) comes
/// last from both exact scans: a flat index's and a selective
/// filter's. x86 gives that NaN a sign bit and aarch64 does not, and
/// inner product negates it, so one metric or the other has the
/// negative one `total_cmp` alone would put first.
#[pg_test]
fn exact_scans_return_a_row_at_a_nan_distance_last() {
    install_am_opclasses();
    let table = "exact_nan";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, 400, 4, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % 100).to_string()
    });
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding, tenant)
            VALUES
                (9001, '[1e20,-1e20,0,0]', 7)
        "#
    ))
    .expect("insert the overflowing row");
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    Spi::run("SET cubelet.force_scan_mode = 'l'").expect("mode l");

    for (ops, op) in
        [("vector_cosine_ops", "<=>"), ("vector_ip_ops", "<#>")]
    {
        for (small_n, filter, mode, rows) in [
            (10_000, "TRUE", "flat", 401),
            (10, "tenant = 7", "l", 5),
        ] {
            Spi::run(&format!(
                "CREATE INDEX {table}_idx ON {table} USING cubelet \
                 (embedding {ops}, tenant) WITH (small_n_threshold \
                 = {small_n}, seed = 91)"
            ))
            .expect("create index");
            let ids = Spi::get_one::<Vec<i64>>(&format!(
                r#"
                    SELECT ARRAY_AGG(id)
                    FROM (
                        SELECT id
                        FROM {table}
                        WHERE
                            {filter}
                        ORDER BY embedding {op}
                            '[1e20,1e20,0,0]'::VECTOR
                        LIMIT 500
                    ) AS s
                "#
            ))
            .expect("scan")
            .expect("rows");
            assert_eq!(last_scan_mode(), mode, "{ops}");
            assert_eq!(ids.len(), rows, "{ops}, mode {mode}");
            assert_eq!(ids.last(), Some(&9001), "{ops}, mode {mode}");
            Spi::run(&format!("DROP INDEX {table}_idx"))
                .expect("drop index");
        }
    }
}

// ---- format 3, and what a build that reads 3 does with older
// native indexes ----

fn nf_warns_to_reindex(
    warnings: &[String],
    index: &str,
    what: &str,
) {
    assert!(
        warnings
            .iter()
            .any(|w| w.contains(index) && w.contains("REINDEX")),
        "{what}: a WARNING naming '{index}' and REINDEX is \
         expected, got {warnings:?}"
    );
}

fn nf_refused(
    error: SqlError,
    index: &str,
    format: u32,
) {
    let named = format!(
        "pg_cubelet index '{index}' has format version {format}"
    );
    assert_sql_error(
        &error,
        "55000",
        &[&named, "this build reads", "REINDEX it"],
    );
}

/// An insert into the older-format `index` succeeds without
/// indexing the row, and the first one marks block 0 (bit 16 of the
/// format word, so a build before the flag refuses the index): the
/// format `index_format` reports stays. Afterwards `REINDEX` finds
/// the row in an index scan.
fn nf_insert_skips_then_reindex_finds(
    table: &str,
    index: &str,
    format: u32,
    query: &str,
) {
    let skipped = |expected: bool| {
        assert_eq!(
            am_format_stored(index, "main"),
            i64::from(format | u32::from(expected) << 16),
            "the skipped flag"
        );
    };
    skipped(false);
    for id in [9000, 9001] {
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                VALUES
                    ({id}, '{query}'::VECTOR)
            "#
        ))
        .expect("an insert into an older index is skipped");
        skipped(true);
    }
    assert_eq!(
        am_format_of(index),
        (Some(format as i32), false),
        "still offline, as the format it was"
    );
    let (_, warnings) =
        capture_warnings(|| vacuum_pass(index, table, true));
    nf_warns_to_reindex(
        &warnings,
        index,
        "VACUUM of a skipped index",
    );
    // Its WARNING is once per backend and index: not asserted.
    Spi::run(&format!(
        "SELECT * FROM cubelet.index_drift('{index}')"
    ))
    .expect("index_drift answers");

    Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
    assert_eq!(am_format_of(index), (Some(3), true));
    assert_eq!(
        am_format_stored(index, "main"),
        current_format_word()
    );
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    let found = Spi::get_one::<i64>(&format!(
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '{query}'::VECTOR
                LIMIT 10
            ) AS nearest
            WHERE
                id IN (9000, 9001)
        "#
    ))
    .expect("index scan after REINDEX")
    .expect("a count");
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    assert_eq!(found, 2, "the rebuild indexed the skipped rows");
}

/// A native clustered index below format 3 (forced through the
/// metapage word) is
/// refused per entry point, mode-aware: the planner walks away
/// with one WARNING, scans raise 55000 with the REINDEX text,
/// inserts skip it (`nf_insert_skips_then_reindex_finds`), VACUUM
/// warns and completes, `index_format` reports it without raising,
/// and REINDEX repairs it.
#[pg_test]
fn native_format_old_clustered_index_is_refused_per_entry_point_until_reindex()
 {
    let table = "nf_old";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    let query = vector_literal(&vectors[7]);
    let before = nearest_ids(table, &vectors[7], 10, false);
    assert_eq!(am_format_of(&index), (Some(3), true));
    Spi::run(&format!(
        "SELECT cubelet.schedule_maintenance('{index}')"
    ))
    .expect("schedule maintenance");

    am_format_set(&index, 2);
    assert_eq!(
        am_format_of(&index),
        (Some(2), false),
        "index_format reports it and does not raise"
    );

    let sql = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{query}'::VECTOR
            LIMIT 3
        "#
    );
    Spi::run("SET enable_seqscan = on").expect("default planner");
    let (_, warnings) = capture_warnings(|| explain_lines(&sql));
    nf_warns_to_reindex(&warnings, &index, "the planner");

    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    nf_refused(sql_error(&sql), &index, 2);
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    let (_, warnings) =
        capture_warnings(|| vacuum_pass(&index, table, true));
    nf_warns_to_reindex(&warnings, &index, "VACUUM");

    Spi::run(
        r#"
            SELECT *
            FROM cubelet.maintenance_status()
        "#,
    )
    .expect("maintenance_status skips an unreadable index");
    let (drift, warnings) = capture_warnings(|| {
        Spi::run(&format!(
            r#"
                SELECT *
                FROM cubelet.index_drift('{index}')
            "#
        ))
    });
    drift.expect("index_drift skips an unreadable index");
    nf_warns_to_reindex(&warnings, &index, "index_drift");

    nf_insert_skips_then_reindex_finds(table, &index, 2, &query);
    // The same neighbours, the two rows written meanwhile aside.
    let after: Vec<_> = nearest_ids(table, &vectors[7], 12, false)
        .into_iter()
        .filter(|id| ![9000, 9001].contains(id))
        .take(10)
        .collect();
    assert_eq!(after, before);
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9002, '{query}'::VECTOR)
        "#
    ))
    .expect("insert after REINDEX");
}

#[pg_test]
fn native_format_old_flat_index_is_refused_too() {
    install_am_opclasses();
    let table = "nf_flat";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(77, 100, 4, 5);
    bulk_insert_vectors(table, &vectors);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "CREATE INDEX {index} ON {table} USING cubelet (embedding \
         vector_l2_ops) WITH (seed = 77)"
    ))
    .expect("create flat native index");
    let is_flat = {
        let rel_open = open_index_oid(am_format_oid(&index));
        let rel = rel_open.index();
        let flat = crate::engine::metapage::read(rel).is_flat;
        drop(rel_open);
        flat
    };
    assert!(
        is_flat,
        "fixture: 100 rows stay below small_n_threshold"
    );
    assert_eq!(
        am_format_of(&index),
        (Some(3), true),
        "a flat index is format 3 too"
    );

    am_format_set(&index, 2);
    assert_eq!(am_format_of(&index), (Some(2), false));
    let query = vector_literal(&vectors[3]);
    let sql = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '{query}'::VECTOR
            LIMIT 3
        "#
    );
    let (_, warnings) = capture_warnings(|| explain_lines(&sql));
    nf_warns_to_reindex(&warnings, &index, "the planner");
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    nf_refused(sql_error(&sql), &index, 2);
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    nf_insert_skips_then_reindex_finds(table, &index, 2, &query);
    assert_eq!(nearest_ids(table, &vectors[3], 1, false).len(), 1);
}

/// Where the planner picks the index (50k x 16-d, as in
/// `am_costestimate_planner_picks_...`), an old native index
/// gets the disabled cost: the plan flips to a seqscan, with one
/// WARNING per backend.
#[pg_test]
fn native_format_planner_walks_away_from_an_old_index_where_it_would_win()
 {
    install_am_opclasses();
    let table = "nf_planner";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
        "#
    ))
    .expect("create table");
    insert_random_vectors(table, 50_000, 16);
    let index = format!("{table}_idx");
    Spi::run(&format!(
        "CREATE INDEX {index} ON {table} USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 1000, \
         rescore_multiplier = 2)"
    ))
    .expect("create clustered native index");
    Spi::run(&format!("ANALYZE {table}")).expect("analyze");
    assert_eq!(am_format_of(&index), (Some(3), true));
    let sql = format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY embedding <-> '[{}]'::VECTOR
            LIMIT 10
        "#,
        vec!["0.5"; 16].join(",")
    );
    let plan = explain_lines(&sql).join("\n");
    assert!(
        plan.contains(&index),
        "premise: a current index wins here: {plan}"
    );

    am_format_set(&index, 2);
    let (plan, warnings) = capture_warnings(|| explain_lines(&sql));
    let plan = plan.join("\n");
    assert!(
        plan.contains("Seq Scan") && !plan.contains(&index),
        "the planner must walk away from the old index: {plan}"
    );
    nf_warns_to_reindex(&warnings, &index, "the planner");
    let (_, again) = capture_warnings(|| explain_lines(&sql));
    assert!(
        !again.iter().any(|w| w.contains("REINDEX")),
        "one WARNING per backend: {again:?}"
    );
}

/// `cubelet.reindex_native_indexes()` (shipped in the upgrade
/// script) rebuilds every native-mode pg_cubelet index that
/// is below format 3 and leaves the rest alone.
#[pg_test]
fn native_format_reindex_native_indexes_repairs_the_old_ones_and_skips_the_rest()
 {
    let plain = am_format_native("nf_fix_plain", false);
    let filtered = am_format_native("nf_fix_filtered", true);
    let before_plain =
        nearest_ids("nf_fix_plain", &plain[5], 10, false);
    let before_filtered =
        nearest_ids("nf_fix_filtered", &filtered[5], 10, false);

    for index in ["nf_fix_plain_idx", "nf_fix_filtered_idx"] {
        am_format_set(index, 2);
    }
    assert_eq!(am_format_of("nf_fix_plain_idx"), (Some(2), false));
    assert_eq!(am_format_of("nf_fix_filtered_idx"), (Some(2), false));

    assert_eq!(
        reindex_rows(true),
        [
            (
                "public.nf_fix_filtered_idx".to_string(),
                "stale".to_string()
            ),
            (
                "public.nf_fix_plain_idx".to_string(),
                "stale".to_string()
            ),
        ],
        "a dry run lists the two old indexes"
    );
    assert_eq!(
        reindex_rows(false),
        [
            (
                "public.nf_fix_filtered_idx".to_string(),
                "rebuilt".to_string()
            ),
            (
                "public.nf_fix_plain_idx".to_string(),
                "rebuilt".to_string()
            ),
        ]
    );
    assert_eq!(am_format_of("nf_fix_plain_idx"), (Some(3), true));
    assert_eq!(am_format_of("nf_fix_filtered_idx"), (Some(3), true));
    assert_eq!(
        nearest_ids("nf_fix_plain", &plain[5], 10, false),
        before_plain
    );
    assert_eq!(
        nearest_ids("nf_fix_filtered", &filtered[5], 10, false),
        before_filtered
    );

    assert!(
        reindex_rows(false).is_empty(),
        "a second call finds nothing to do"
    );
    assert_eq!(am_format_of("nf_fix_plain_idx"), (Some(3), true));
}

/// The rebuilds follow the listing by minutes, so an index can be
/// gone by then: of three stale indexes the one dropped in
/// between is `skipped` and the other two are rebuilt, locks and
/// all, in the same call.
#[pg_test]
fn native_format_reindex_native_indexes_skips_an_index_dropped_after_the_listing()
 {
    use crate::maintain::reindex::Reindexed::{Rebuilt, Skipped};
    for table in ["nf_gone_a", "nf_gone_b", "nf_gone_c"] {
        am_format_native(table, false);
        am_format_set(&format!("{table}_idx"), 2);
    }
    let listed = crate::maintain::reindex::stale_native_indexes();
    let names: Vec<&str> =
        listed.iter().map(|name| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "public.nf_gone_a_idx",
            "public.nf_gone_b_idx",
            "public.nf_gone_c_idx"
        ]
    );
    Spi::run("DROP INDEX nf_gone_b_idx")
        .expect("dropped after the listing");

    let done = crate::maintain::reindex::rebuild_native_indexes(
        listed, false,
    );

    let done: Vec<(&str, _)> =
        done.iter().map(|(name, o)| (name.as_str(), *o)).collect();
    assert_eq!(
        done,
        [
            ("public.nf_gone_a_idx", Rebuilt),
            ("public.nf_gone_b_idx", Skipped),
            ("public.nf_gone_c_idx", Rebuilt),
        ]
    );
    assert_eq!(am_format_of("nf_gone_a_idx"), (Some(3), true));
    assert_eq!(am_format_of("nf_gone_c_idx"), (Some(3), true));
}

/// Only an index that is gone is skipped: any other failure
/// aborts the call, naming the index (here a name that is a
/// table, so REINDEX INDEX refuses it).
#[pg_test]
fn native_format_reindex_native_indexes_raises_what_is_not_a_vanished_index()
 {
    Spi::run(
        r#"
            CREATE TABLE nf_not_an_index (
                id INTEGER
            )
        "#,
    )
    .expect("create table");

    let name = crate::maintain::reindex::QuotedName::assume_quoted(
        "public.nf_not_an_index",
    );
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        crate::maintain::reindex::rebuild_native_indexes(
            vec![name.clone()],
            false,
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome
        .expect_err("not skipped: the name is not a vanished index");
    assert!(
        message
            .contains("REINDEX INDEX public.nf_not_an_index failed")
            && message.contains("is not an index"),
        "message = {message}"
    );
}

/// The helper rebuilds only what the caller could `REINDEX`: a
/// role that does not own the table lists and rebuilds
/// nothing, the owner rebuilds it.
#[pg_test]
fn native_format_reindex_native_indexes_is_owner_gated() {
    let table = "nf_owner";
    am_format_native(table, false);
    let index = format!("{table}_idx");
    am_format_set(&index, 2);
    Spi::run("CREATE ROLE nf_stranger").expect("create role");
    Spi::run("GRANT USAGE ON SCHEMA cubelet TO nf_stranger")
        .expect("grant schema usage");

    Spi::run("SET ROLE nf_stranger")
        .expect("become a stranger to the table");
    let listed = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM cubelet.reindex_native_indexes(TRUE)
        "#,
    )
    .expect("the stranger's dry run");
    let rebuilt = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM cubelet.reindex_native_indexes()
        "#,
    )
    .expect("the stranger's call");
    Spi::run("RESET ROLE").expect("back to the owner");
    assert_eq!(
        (listed, rebuilt),
        (Some(0), Some(0)),
        "a stranger sees and rebuilds nothing"
    );
    assert_eq!(
        am_format_of(&index),
        (Some(2), false),
        "still offline"
    );

    assert_eq!(
        reindex_rows(true),
        [(format!("public.{index}"), "stale".to_string())],
        "the owner's dry run"
    );
    assert_eq!(
        am_format_of(&index),
        (Some(2), false),
        "a dry run rebuilds nothing"
    );
    Spi::run("SELECT cubelet.reindex_native_indexes()")
        .expect("the owner rebuilds");
    assert_eq!(am_format_of(&index), (Some(3), true));
}

/// Only an older index is marked, and once: the flag means "older",
/// so a current index is never taken offline by it.
#[pg_test]
fn marking_skipped_inserts_marks_only_an_older_index_once() {
    am_format_native("mk_skip", false);
    let mark = || {
        let open = open_index_oid(am_format_oid("mk_skip_idx"));

        crate::engine::metapage::mark_inserts_skipped(open.index())
    };
    assert!(!mark(), "a current index is not marked");
    assert_eq!(
        am_format_stored("mk_skip_idx", "main"),
        current_format_word()
    );
    assert_eq!(am_format_of("mk_skip_idx"), (Some(3), true));

    am_format_set("mk_skip_idx", 2);
    assert!(mark(), "the first call marks");
    assert_eq!(am_format_stored("mk_skip_idx", "main"), 2 | 1 << 16);
    assert!(!mark(), "once");
    assert_eq!(am_format_of("mk_skip_idx"), (Some(2), false));
}

/// A block 0 whose `pd_lower` ends inside the format word is
/// refused as corrupt, not marked past it.
#[pg_test]
fn marking_skipped_inserts_refuses_a_short_pd_lower() {
    am_format_native("mk_short", false);
    am_format_set("mk_short_idx", 2);
    let oid = am_format_oid("mk_short_idx");
    {
        let open = open_index_oid(oid);
        // Halfway into the format word: a write zeroes what lies
        // above `pd_lower`, and the word's low half still reads 2.
        let lower = 24 + crate::engine::metapage::FORMAT_OFFSET + 2;
        crate::engine::insert::test_set_pd_lower(
            open.index(),
            0,
            lower as u16,
        );
    }
    let error = error_of(|| {
        let open = open_index_oid(oid);
        crate::engine::metapage::mark_inserts_skipped(open.index());
    });
    assert_sql_error(
        &error,
        "XX002",
        &["pd_lower ends before the format word"],
    );
}
