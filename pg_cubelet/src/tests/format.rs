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

    Spi::get_one_with_args::<i64>(
        r#"
            SELECT get_byte(p, $1)::BIGINT + (get_byte(p,
                $1 + 1)::BIGINT << 8) + (get_byte(p,
                $1 + 2)::BIGINT << 16) + (get_byte(p,
                $1 + 3)::BIGINT << 24)
            FROM get_raw_page($2, $3, 0) AS p
        "#,
        &[(at as i32).into(), index.into(), fork.into()],
    )
    .expect("format word query")
    .expect("format word is not NULL")
}

/// The ERROR `sql` raises with `args` as its `$n` (rolled back
/// afterwards), as [`sql_error`].
fn sql_error_with(
    sql: &str,
    args: &[pgrx::datum::DatumWithOid],
) -> SqlError {
    error_of(std::panic::AssertUnwindSafe(|| {
        Spi::run_with_args(sql, args).expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
    }))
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

/// An index of an older format (no release wrote one) is refused
/// like a newer one, by the planner too, and REINDEX stamps the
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
        let insert = if filtered {
            r#"
                INSERT INTO %I (id, embedding, tenant)
                    VALUES (9000, $1::vector, 1)
            "#
        } else {
            r#"
                INSERT INTO %I (id, embedding)
                    VALUES (9000, $1::vector)
            "#
        };
        Spi::run_with_args(
            &format_sql(insert, &[&table]),
            &[extra.as_str().into()],
        )
        .expect("insert into a format-3 index");
        vacuum_pass(&index, table, false);
        let before = nearest_ids(table, query, 10, false);
        assert!(!before.is_empty(), "{table}");

        am_format_set(&index, 2);
        assert_eq!(am_format_of(&index), (Some(2), false), "{table}");
        assert_eq!(am_format_stored(&index, "main"), 2, "{table}");

        let named = format!(
            "pg_cubelet index public.{index} has format version 2"
        );
        let sql = format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> $1::VECTOR
                LIMIT 3
            "#,
            &[&table],
        );
        let literal = vector_literal(query);
        for seqscan in ["on", "off"] {
            Spi::run(&format_sql(
                "SET enable_seqscan = %L",
                &[&seqscan],
            ))
            .expect("set enable_seqscan");
            assert_sql_error(
                &sql_error_with(&sql, &[literal.as_str().into()]),
                "55000",
                &[&named, "this build reads 3", "REINDEX it"],
            );
        }
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");

        Spi::run(&format_sql("REINDEX INDEX %I", &[&index]))
            .expect("REINDEX");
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

/// Any format or page layout but this build's, newer (4, layout 4
/// below) or older (2, layout 2), is refused at every entry point
/// with 55000 and a HINT naming the REINDEX: scan, insert (a NULL
/// vector, which has no index record, still inserts), VACUUM, the
/// drift, fit and calibration readers, scheduling and the page
/// lister.
/// `maintenance_status` still lists it, with NULL drift, beside a
/// readable index's drift (an unknown layout tag too);
/// `index_format` reports it, and REINDEX repairs the index.
#[pg_test]
fn am_format_another_format_is_refused_until_reindex() {
    let status_of = |index: &str| {
        Spi::get_two_with_args::<i64, f64>(
            r#"
                SELECT
                    inserted_since_build,
                    drift_fraction
                FROM cubelet.maintenance_status()
                WHERE
                    index_name LIKE '%' || $1
            "#,
            &[index.into()],
        )
        .expect("maintenance_status lists it")
    };
    am_format_native("am_fmt_other_ok", false);
    run_sql(
        "SELECT cubelet.schedule_maintenance('am_fmt_other_ok_idx')",
    );
    for (word, what) in [
        (4, "has format version 4 (this build reads 3)"),
        (2, "has format version 2 (this build reads 3)"),
        (
            3 | 2 << 8,
            "has format version 3 with page layout 2 (this build \
             reads layout 4)",
        ),
    ] {
        let table = format!("am_fmt_other_{word}");
        let vectors = am_format_native(&table, false);
        let index = format!("{table}_idx");
        let query = vector_literal(&vectors[7]);
        let before = nearest_ids(&table, &vectors[7], 10, false);
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[index.as_str().into()],
        )
        .expect("schedule_maintenance");

        am_format_set(&index, word);
        assert_eq!(
            am_format_of(&index),
            (Some((word & 0xFF) as i32), false),
            "{what}"
        );

        let named = format!("pg_cubelet index public.{index} {what}");
        let hint = format_sql("REINDEX INDEX public.%I", &[&index]);
        let refused = |error: SqlError| {
            assert_sql_error(
                &error,
                "55000",
                &[&named, "REINDEX it"],
            );
            assert_sql_hint(&error, &hint);
        };
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        let insert = format_sql(
            r#"
                INSERT INTO %I (id, embedding)
                VALUES
                    ($1, $2::VECTOR)
            "#,
            &[&table],
        );
        refused(sql_error_with(
            &format_sql(
                r#"
                    SELECT id
                    FROM %I
                    ORDER BY embedding <-> $1::VECTOR
                    LIMIT 3
                "#,
                &[&table],
            ),
            &[query.as_str().into()],
        ));
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        refused(sql_error_with(
            &insert,
            &[9000_i64.into(), query.as_str().into()],
        ));
        run_fmt(
            r#"
                INSERT INTO %I (id, embedding)
                VALUES
                    (9001, NULL)
            "#,
            &[&table],
        );
        refused(error_of(|| vacuum_pass(&index, &table, false)));
        for reader in [
            r#"
                SELECT *
                FROM cubelet.index_drift($1::REGCLASS)
            "#,
            r#"
                SELECT *
                FROM cubelet.index_overread($1::REGCLASS)
            "#,
            r#"
                SELECT *
                FROM cubelet.index_calibration($1::REGCLASS)
            "#,
            r#"
                SELECT *
                FROM cubelet.recalibrate($1::REGCLASS)
            "#,
            r#"
                SELECT *
                FROM cubelet.schedule_maintenance($1::REGCLASS)
            "#,
            r#"
                SELECT *
                FROM cubelet._debug_list_pages($1::REGCLASS)
            "#,
        ] {
            refused(sql_error_with(reader, &[index.as_str().into()]));
        }
        assert_eq!(status_of(&index), (None, None), "{what}");
        assert_eq!(
            status_of("am_fmt_other_ok_idx"),
            (Some(0), Some(0.0)),
            "the readable one beside it"
        );

        run_fmt("REINDEX INDEX %I", &[&index]);
        assert_eq!(am_format_of(&index), (Some(3), true));
        assert_eq!(
            nearest_ids(&table, &vectors[7], 10, false),
            before
        );
        Spi::run_with_args(
            &insert,
            &[9000_i64.into(), query.as_str().into()],
        )
        .unwrap_or_else(|e| panic!("{insert}: {e:?}"));
    }

    // A layout tag no build wrote: listed with NULL drift too.
    am_format_native("am_fmt_other_tag", false);
    run_sql(
        "SELECT cubelet.schedule_maintenance('am_fmt_other_tag_idx')",
    );
    am_format_write("am_fmt_other_tag_idx", 0, 99);
    assert_eq!(status_of("am_fmt_other_tag_idx"), (None, None));
}

/// A newer page layout is refused before any field is read: a
/// metric code the newer build added is 55000 "REINDEX it" at a
/// scan and an insert, not a corrupt index.
#[pg_test]
fn am_format_a_newer_layout_is_refused_before_its_fields_are_read() {
    let table = "am_fmt_newer_layout";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    am_format_set(&index, 3 | 5 << 8);
    // The metric, filter-kind and pad bytes.
    am_format_write(&index, 4, 0xFF);
    Spi::run("SET enable_seqscan = OFF").expect("force the index");
    let literal = vector_literal(&vectors[7]);
    let error = sql_error_with(
        &format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> $1::VECTOR
                LIMIT 3
            "#,
            &[&table],
        ),
        &[literal.as_str().into()],
    );
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    let refused = |error: SqlError| {
        assert_sql_error(
            &error,
            "55000",
            &["format version 3 with page layout 5", "REINDEX it"],
        );
    };
    refused(error);
    refused(sql_error_with(
        &format_sql(
            r#"
                INSERT INTO %I (id, embedding)
                VALUES
                    (9000, $1::VECTOR)
            "#,
            &[&table],
        ),
        &[literal.as_str().into()],
    ));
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
/// reports the index's pages and a cleanup with no sweep reports
/// nothing. An index of another format fails the sweep.
#[pg_test]
fn am_format_vacuum_keeps_the_index_statistics() {
    let table = "am_fmt_vacstats";
    am_format_native(table, false);
    let index = format!("{table}_idx");
    let pages = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / \
         current_setting('block_size')::INTEGER",
        &[index.as_str().into()],
    )
    .expect("size")
    .expect("a size");
    assert_eq!(
        vacuum_stats(&index, table),
        (pages as u32, false, true)
    );

    am_format_set(&index, 2);
    assert_sql_error(
        &error_of(|| vacuum_pass(&index, table, true)),
        "55000",
        &["has format version 2", "REINDEX it"],
    );
}

/// A VACUUM short of memory for its dead rows sweeps the index more
/// than once, over one set of stats: `tuples_removed` counts what
/// every sweep dropped, `num_index_tuples` what the last one left.
#[pg_test]
fn am_format_vacuum_adds_up_the_rows_its_sweeps_removed() {
    /// Dead: the row at line pointer `state` of each table page.
    unsafe extern "C-unwind" fn at_offset(
        tid: *mut pg_sys::ItemPointerData,
        state: *mut std::ffi::c_void,
    ) -> bool {
        // SAFETY: the sweep's TID, and the offset passed below.
        unsafe { (*tid).ip_posid == *state.cast::<u16>() }
    }
    const LOCK: pg_sys::LOCKMODE =
        pg_sys::RowExclusiveLock as pg_sys::LOCKMODE;

    let table = "am_fmt_vacsweeps";
    let rows = am_format_native(table, false).len() as f64;
    let pages = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM am_fmt_vacsweeps
            WHERE
                ctid::TEXT LIKE '%,1)'
        "#,
    )
    .expect("page count")
    .expect("a page count") as f64;

    // SAFETY: as `vacuum_pass`; the second sweep gets the stats of
    // the first, as from VACUUM.
    let swept = unsafe {
        let index_rel = pg_sys::index_open(
            am_format_oid("am_fmt_vacsweeps_idx"),
            LOCK,
        );
        let heap_rel = pg_sys::table_open(am_format_oid(table), LOCK);
        let mut info: pg_sys::IndexVacuumInfo = std::mem::zeroed();
        info.index = index_rel;
        info.heaprel = heap_rel;
        info.message_level = pg_sys::DEBUG1 as i32;
        let mut stats = std::ptr::null_mut();
        let swept = [1u16, 2].map(|mut offset| {
            stats = pg_sys::index_bulk_delete(
                &mut info,
                stats,
                Some(at_offset),
                (&raw mut offset).cast(),
            );

            ((*stats).tuples_removed, (*stats).num_index_tuples)
        });
        pg_sys::table_close(heap_rel, LOCK);
        pg_sys::index_close(index_rel, LOCK);
        swept
    };
    assert_eq!(
        swept,
        [(pages, rows - pages), (2.0 * pages, rows - 2.0 * pages)]
    );
}

/// `index_format` takes a pg_cubelet index only, and reports a
/// block 0 it does not know as NULL.
#[pg_test]
fn am_format_index_format_rejects_other_relations_and_unknown_pages()
{
    am_format_native("am_fmt_misc", false);
    for relation in ["am_fmt_misc", "am_fmt_misc_pkey"] {
        let error = sql_error_with(
            r#"
                SELECT *
                FROM cubelet.index_format($1::REGCLASS)
            "#,
            &[relation.into()],
        );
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

/// A layout tag other than 7 (pg_pinecone's 2 and 3, older ones no
/// release wrote) is unknown: refused like a corrupt block 0.
#[pg_test]
fn am_format_pg_pinecone_layout_tags_are_unknown() {
    let table = "am_fmt_pinecone";
    let vectors = am_format_native(table, false);
    let index = format!("{table}_idx");
    let sql = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> $1::VECTOR
            LIMIT 3
        "#,
        &[&table],
    );
    let literal = vector_literal(&vectors[7]);

    for tag in [1, 2, 3, 4, 5, 6] {
        am_format_write(&index, 0, tag);
        assert_eq!(am_format_of(&index), (None, false), "tag {tag}");
        Spi::run("SET enable_seqscan = OFF")
            .expect("force the index");
        let error = sql_error_with(&sql, &[literal.as_str().into()]);
        Spi::run("SET enable_seqscan = on")
            .expect("restore enable_seqscan");
        assert_sql_error(
            &error,
            "55000",
            &[&format!("index metapage has unknown version {tag}")],
        );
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(81, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 81)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create clustered pg_cubelet index");

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat(), "fixture sanity: clustered build");
        crate::engine::scan::test_corrupt_directory_n_entries(
            index,
            first_group_block(index, &meta),
            u32::MAX / 2,
        );
        drop(index_open);
    }

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#,
            &[&table],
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(82, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 10, seed = \
         82)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered clustered index");

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat(), "fixture sanity: clustered build");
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
        Spi::run(&format_sql(
            r#"
                SELECT id
                FROM %I
                WHERE
                    tenant = 3
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#,
            &[&table],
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(84, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 84, \
         n_lists = 1)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create single-list clustered pg_cubelet index");

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat(), "fixture sanity: clustered build");
        let heads = crate::engine::chain::Walker::new(index)
            .list_heads(&meta);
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
        Spi::run(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'::VECTOR
                LIMIT 5
            "#,
            &[&table],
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

/// A filtered index of one list over `table`, built: its OID.
fn one_list_filtered_index(
    table: &str,
    n_lists: u32,
) -> pg_sys::Oid {
    install_am_opclasses();
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                tenant INTEGER,
                embedding VECTOR(4)
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(85, 300, 4, 5);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 3).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 10, seed = \
         85, n_lists = %L)",
        &[&format!("{table}_idx"), &table, &n_lists],
    );
    run_sql("SET enable_seqscan = OFF");
    run_sql("SET cubelet.am_enabled = on");

    Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null")
}

/// Every walk of a list chain stops at a cycle with its own XX002,
/// naming the chain: the scan, mode L, an insert, VACUUM's sweep and
/// `_debug_list_pages`.
#[pg_test]
fn every_list_walk_raises_on_a_cyclic_chain() {
    let table = "every_walk_cycle";
    let index_oid = one_list_filtered_index(table, 1);
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat(), "fixture sanity: clustered build");
        let head = crate::engine::chain::Walker::new(index)
            .list_heads(&meta)[0];
        crate::engine::vacuum::test_set_next_block(index, head, head);
    }
    let cyclic = "list page chain exceeds the relation's own block \
                  count — cyclic or corrupt chain";

    let scan = sql_error(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'
            LIMIT 5
        "#,
        &[&table],
    ));
    assert_sql_error(&scan, "XX002", &[cyclic]);

    run_sql("SET cubelet.force_scan_mode = 'l'");
    let mode_l = sql_error(&format_sql(
        r#"
            SELECT id
            FROM %I
            WHERE
                tenant = 1
            ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'
            LIMIT 5
        "#,
        &[&table],
    ));
    run_sql("SET cubelet.force_scan_mode = 'auto'");
    assert_sql_error(&mode_l, "XX002", &[cyclic]);

    let insert = sql_error(&format_sql(
        r#"
            INSERT INTO %I
            VALUES
                (1000, 1, '[0.1,0.2,0.3,0.4]')
        "#,
        &[&table],
    ));
    assert_sql_error(&insert, "XX002", &[cyclic]);

    let sweep = error_of(move || {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        crate::engine::vacuum::bulk_delete(index, &meta, |_| false);
    });
    assert_sql_error(&sweep, "XX002", &[cyclic]);

    let cleanup = error_of(move || {
        crate::am::test_vacuum_cleanup(index_oid, false);
    });
    assert_sql_error(&cleanup, "XX002", &[cyclic]);

    let dump = sql_error_with(
        r#"
            SELECT COUNT(*)
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[format!("{table}_idx").into()],
    );
    assert_sql_error(&dump, "XX002", &["list page chain exceeds"]);
}

/// A directory whose pages claim more entries than the metapage's
/// `n_lists` is refused by a scan and by `_debug_list_pages`, which
/// both read the cached directory.
#[pg_test]
fn the_directory_walks_refuse_more_entries_than_n_lists() {
    let table = "dir_over_n_lists";
    let index_oid = one_list_filtered_index(table, 2);
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(!meta.is_flat(), "fixture sanity: clustered build");
        assert_eq!(meta.n_lists, 2, "fixture sanity: two lists");
        // One more than `n_lists`, well under a page's capacity, so
        // the page itself parses and the bound across pages fires.
        crate::engine::scan::test_corrupt_directory_n_entries(
            index,
            first_group_block(index, &meta),
            3,
        );
    }
    let over = "more entries across its pages than the metapage's \
                n_lists (2)";

    let scan = sql_error(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'
            LIMIT 5
        "#,
        &[&table],
    ));
    assert_sql_error(&scan, "XX002", &[over]);

    let dump = sql_error_with(
        r#"
            SELECT COUNT(*)
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[format!("{table}_idx").into()],
    );
    assert_sql_error(&dump, "XX002", &[over]);
}

/// Fewer entries than `n_lists`: a scan would pass lists over, and a
/// VACUUM would take their pages for unused.
#[pg_test]
fn the_directory_walks_refuse_fewer_entries_than_n_lists() {
    let table = "dir_under_n_lists";
    let index_oid = one_list_filtered_index(table, 2);
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        crate::engine::scan::test_corrupt_directory_n_entries(
            index,
            first_group_block(index, &meta),
            1,
        );
    }
    let under = "fewer entries across its pages than the metapage's \
                 n_lists (2)";

    let scan = sql_error(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> '[0.1,0.2,0.3,0.4]'
            LIMIT 5
        "#,
        &[&table],
    ));
    assert_sql_error(&scan, "XX002", &[under]);
    let sweep = error_of(|| {
        let open = open_index_oid(index_oid);
        let meta = crate::engine::metapage::read(open.index());
        crate::engine::vacuum::bulk_delete(
            open.index(),
            &meta,
            |_| false,
        );
    });
    assert_sql_error(&sweep, "XX002", &[under]);
    let cleanup = error_of(|| {
        crate::am::test_vacuum_cleanup(index_oid, true);
    });
    assert_sql_error(&cleanup, "XX002", &[under]);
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(23, 200, dim, 4);
    bulk_insert_vectors(table, &vectors);
    // The poison row: finite f32 components whose squared
    // magnitude overflows f32 (1e20^2 = 1e40 > f32::MAX)
    // — same vector class as the query-side test.
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                (9001, '[1e20,1e20,1e20,1e20]')
        "#,
        &[&table],
    ))
    .expect("insert overflow row");

    // Clustered COSINE build: final assign runs nearest_centroid
    // over every row, the poison one included.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_cosine_ops) WITH (small_n_threshold = 10, seed = 23)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect(
        "clustered build over an Inf-overflow row must not panic",
    );

    // Insert path: aminsert's own nearest-centroid append on
    // another poison row — panic-free too.
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                (9002, '[-1e20,1e20,-1e20,1e20]')
        "#,
        &[&table],
    ))
    .expect("aminsert of an Inf-overflow row must not panic");

    // The index still answers a normal query.
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    let n: i64 = Spi::get_one_with_args(
        &format_sql(
            r#"
                SELECT COUNT(*)
                FROM (
                    SELECT id
                    FROM %I
                    ORDER BY embedding <=> $1::VECTOR
                    LIMIT 10
                ) AS s
            "#,
            &[&table],
        ),
        &[vector_literal(&vectors[0]).into()],
    )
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(85, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 85)",
        &[&format!("{table}_idx"), &table],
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
    let sql = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> '[1e20,0,0,0]'::VECTOR
            LIMIT 5
        "#,
        &[&table],
    );
    let ids: Vec<i64> = Spi::connect(|client| {
        client
            .select(&sql, None, &[])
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
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4),
                tenant BIGINT
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, 400, 4, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 100).to_string())
    });
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, embedding, tenant)
            VALUES
                (9001, '[1e20,-1e20,0,0]', 7)
        "#,
        &[&table],
    ))
    .expect("insert the overflowing row");
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    Spi::run("SET cubelet.force_scan_mode = 'l'").expect("mode l");

    // The scan by the operator, which no `%I`/`%L` takes.
    macro_rules! nan_scan {
        ($op:literal) => {
            concat!(
                r#"
                    SELECT ARRAY_AGG(id)
                    FROM (
                        SELECT id
                        FROM %I
                        WHERE
                            %s
                        ORDER BY embedding "#,
                $op,
                r#"
                            '[1e20,1e20,0,0]'::VECTOR
                        LIMIT 500
                    ) AS s
                "#
            )
        };
    }
    for (ops, scan) in [
        ("vector_cosine_ops", nan_scan!("<=>")),
        ("vector_ip_ops", nan_scan!("<#>")),
    ] {
        for (small_n, filter, mode, rows) in
            [(10_000, "TRUE", "l", 401), (10, "tenant = 7", "l", 5)]
        {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding %I, \
                 tenant) WITH (small_n_threshold = %L, seed = 91)",
                &[&format!("{table}_idx"), &table, &ops, &small_n],
            ))
            .expect("create index");
            let ids = Spi::get_one::<Vec<i64>>(&format_sql(
                scan,
                &[&table, &filter],
            ))
            .expect("scan")
            .expect("rows");
            assert_eq!(last_scan_mode(), mode, "{ops}");
            assert_eq!(ids.len(), rows, "{ops}, mode {mode}");
            assert_eq!(ids.last(), Some(&9001), "{ops}, mode {mode}");
            Spi::run(&format_sql(
                "DROP INDEX %I",
                &[&format!("{table}_idx")],
            ))
            .expect("drop index");
        }
    }
}
