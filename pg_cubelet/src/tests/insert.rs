// =========================================================================
// aminsert (`engine::insert`).
// =========================================================================

/// The metapage's `inserted_since_build` counter, read raw off
/// block 0 via `pageinspect` (24-byte page header + the field's
/// offset in `engine::metapage`'s `MetaPageRaw`, 60).
fn meta_inserted_since_build(index: &str) -> i64 {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let off: i32 = 24 + 60;

    Spi::get_one_with_args::<i64>(
        r#"
            SELECT get_byte(p, $2)::BIGINT + (get_byte(p,
                $2 + 1)::BIGINT << 8) + (get_byte(p,
                $2 + 2)::BIGINT << 16) + (get_byte(p,
                $2 + 3)::BIGINT << 24)
            FROM get_raw_page($1, 'main', 0) AS p
        "#,
        &[index.into(), off.into()],
    )
    .expect("counter query")
    .expect("not null")
}

/// Inserted rows appear in scans of a clustered index, ranked exactly
/// (the tight clusters guarantee a row's own list is probed for its
/// own vector), and the staleness counter advances by the inserted
/// count.
#[pg_test]
fn am_insert_then_scan_finds_inserted_rows() {
    install_am_opclasses();
    let table = "am_insert_clustered";
    let dim = 24;
    let n = 6_000;
    let n_extra = 50;
    let n_clusters = 50;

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
    // One deterministic pool; rows 0..n build the index, rows
    // n..n+extra are inserted AFTER it exists (same generator, so
    // each inserted vector belongs to a real cluster).
    let vectors = deterministic_clustered_vectors(
        61,
        n + n_extra,
        dim,
        n_clusters,
    );
    bulk_insert_vectors(table, &vectors[..n]);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 61)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create clustered index");
    assert_eq!(meta_inserted_since_build(&format!("{table}_idx")), 0);

    let insert = format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                ($1, $2::VECTOR)
        "#,
        &[&table],
    );
    for (i, v) in vectors[n..].iter().enumerate() {
        Spi::run_with_args(
            &insert,
            &[((n + i + 1) as i64).into(), vector_literal(v).into()],
        )
        .expect("insert row through aminsert");
    }
    assert_eq!(
        meta_inserted_since_build(&format!("{table}_idx")),
        n_extra as i64,
        "every insert must bump the staleness counter exactly once"
    );

    // Every inserted row is its own exact top-1 through the index
    // (its vector's nearest list is its own cluster's,
    // which the probe ranks first; distance 0 wins the
    // exact rescore outright).
    for (i, v) in vectors[n..].iter().enumerate() {
        let id = (n + i + 1) as i64;
        let top1 = nearest_ids(table, v, 1, false);
        assert_eq!(
            top1,
            vec![id],
            "inserted row {id} must be self-findable"
        );
        assert_eq!(
            last_scan_mode(),
            "h",
            "clustered index must scan mode H"
        );
    }

    // Full-coverage determinism: with every list probed and an
    // oversized rescore pool, index top-10 == brute-force
    // top-10 exactly, for queries that hit inserted rows.
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe all lists");
    Spi::run("SET cubelet.rescore_multiplier = 1000")
        .expect("oversized pool");
    for v in vectors[n..].iter().step_by(10) {
        let exact = nearest_ids(table, v, 10, true);
        let approx = nearest_ids(table, v, 10, false);
        assert_eq!(exact, approx, "full-coverage scan must be exact");
    }
    Spi::run("RESET cubelet.scan_fraction").expect("reset fraction");
    Spi::run("RESET cubelet.rescore_multiplier")
        .expect("reset multiplier");
}

/// A NULL vector is skipped by `aminsert` (nothing to store —
/// matching the build path's own NULL handling), with no
/// error and no counter bump; scans keep working.
#[pg_test]
fn am_insert_null_vector_skipped() {
    install_am_opclasses();
    let table = "am_insert_null_vec";
    let dim = 8;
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
    let vectors = deterministic_clustered_vectors(62, 500, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 62)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create clustered index");

    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                (100000, NULL)
        "#,
        &[&table],
    ))
    .expect("NULL-vector insert must not error");
    assert_eq!(
        meta_inserted_since_build(&format!("{table}_idx")),
        0,
        "a skipped NULL-vector insert must not bump the counter"
    );
    let top1 = nearest_ids(table, &vectors[0], 1, false);
    assert_eq!(top1, vec![1], "scans unaffected by the NULL insert");
}

/// Inserts into a flat index join its one list, whose scans rescore
/// every row; the counter advances, and a
/// REINDEX past the threshold builds clustered with the counter
/// reset. (The WARNING's arithmetic is unit-tested in
/// `engine::insert`: warnings can't be captured here.)
#[pg_test]
fn am_insert_flat_mode_and_reindex_transition() {
    install_am_opclasses();
    let table = "am_insert_flat";
    let dim = 8;
    let threshold = 200;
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
    let vectors = deterministic_clustered_vectors(63, 500, dim, 5);
    // below threshold -> flat
    bulk_insert_vectors(table, &vectors[..100]);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = %L, seed = 63)",
        &[&format!("{table}_idx"), &table, &threshold],
    ))
    .expect("create flat index");
    let index = format!("{table}_idx");
    assert!(index_meta(&index).is_flat(), "must bootstrap flat");

    // Insert rows 101..500 — grows past the threshold (and past
    // 2x = 400, where the WARNING fires); scans stay
    // exact throughout.
    insert_literal_rows(
        table,
        101,
        vectors[100..].iter().map(|v| vector_literal(v)).collect(),
    )
    .expect("bulk insert through aminsert");
    assert_eq!(
        meta_inserted_since_build(&format!("{table}_idx")),
        400,
        "each of the 400 inserts must bump the counter"
    );
    for probe in [0usize, 150, 499] {
        let exact = nearest_ids(table, &vectors[probe], 10, true);
        let approx = nearest_ids(table, &vectors[probe], 10, false);
        assert_eq!(exact, approx, "flat scans are exact at any size");
        assert_eq!(scan_stats().rescored, 500);
    }

    // The documented transition: REINDEX converts to IVF (500 >=
    // 200) and resets the counter.
    Spi::run(&format_sql(
        "REINDEX INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("reindex");
    assert!(
        !index_meta(&index).built_flat(),
        "REINDEX past the threshold must build the clustered engine"
    );
    assert_eq!(
        meta_inserted_since_build(&format!("{table}_idx")),
        0,
        "REINDEX must reset the staleness counter"
    );
    let top1 = nearest_ids(table, &vectors[499], 1, false);
    assert_eq!(top1, vec![500], "post-REINDEX scans serve every row");
    assert_eq!(last_scan_mode(), "h");
}

/// A flat index returns rows a HOT update moved: the index lists the
/// chain's root and a scan finds the live version from there. (It
/// once read the table itself and returned the version's own TID,
/// which the executor skips.)
#[pg_test]
fn a_flat_index_returns_rows_after_a_hot_update() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE flat_hot (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(3),
                tenant INTEGER,
                note TEXT
            )
            WITH (fillfactor = 50);

            INSERT INTO flat_hot
            SELECT
                g,
                ARRAY[g, g, g]::VECTOR,
                g % 5,
                'a'
            FROM GENERATE_SERIES(1, 50) AS g;

            CREATE INDEX flat_hot_idx ON flat_hot
                USING cubelet (embedding vector_l2_ops, tenant);
        "#,
    );
    assert!(index_meta("flat_hot_idx").is_flat());
    let listed = listed_tids("flat_hot_idx");
    run_sql(
        r#"
            UPDATE flat_hot
            SET
                note = 'b'
            WHERE
                id % 2 = 0
        "#,
    );
    assert_eq!(
        listed_tids("flat_hot_idx"),
        listed,
        "fixture: every update must be HOT"
    );

    let query = [20.0; 3];
    for (where_sql, rows) in [("TRUE", 50), ("tenant = 0", 10)] {
        let exact = filtered_nearest_ids(
            "flat_hot", where_sql, &query, 100, true,
        );
        let found = filtered_nearest_ids(
            "flat_hot", where_sql, &query, 100, false,
        );
        // By the index: a sort over the primary key's scan would
        // find every row too.
        assert_eq!(last_scan_mode(), "l", "{where_sql}");
        assert_eq!(scan_stats().rescored, rows as i64, "{where_sql}");
        assert_eq!(found.len(), rows, "{where_sql}");
        assert_eq!(found[0], 20, "{where_sql}");
        assert_eq!(
            found.iter().collect::<std::collections::BTreeSet<_>>(),
            exact.iter().collect::<std::collections::BTreeSet<_>>(),
            "{where_sql}"
        );
    }
}

/// A flat index grown past the rescore pool stays exact, also where
/// its codes, taken against a zero centroid, tell nothing: rows far
/// from the origin. `cubelet.force_scan_mode = 'h'` does not send a
/// key there either.
#[pg_test]
fn a_flat_index_is_exact_past_the_pool_and_far_from_the_origin() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE flat_far (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(32),
                tenant INTEGER
            );

            CREATE INDEX flat_far_idx ON flat_far
                USING cubelet (embedding vector_l2_ops, tenant);
        "#,
    );
    let vectors: Vec<Vec<f32>> =
        deterministic_clustered_vectors(67, 2_500, 32, 20)
            .into_iter()
            .map(|v| v.into_iter().map(|x| 100.0 + x).collect())
            .collect();
    bulk_insert_vectors_with_tenant("flat_far", &vectors, |i| {
        Some((i % 2).to_string())
    });
    assert!(index_meta("flat_far_idx").is_flat());
    run_sql("SET cubelet.force_scan_mode = 'h'");

    for (where_sql, rows) in [("TRUE", 2_500), ("tenant = 1", 1_250)]
    {
        for query in [&vectors[7], &vectors[1_801]] {
            let exact = filtered_nearest_ids(
                "flat_far", where_sql, query, 10, true,
            );
            let found = filtered_nearest_ids(
                "flat_far", where_sql, query, 10, false,
            );
            assert_eq!(found, exact, "{where_sql}");
            assert_eq!(last_scan_mode(), "l", "{where_sql}");
            assert_eq!(scan_stats().rescored, rows, "{where_sql}");
        }
    }
}

/// The insert that warns a flat index outgrew `small_n_threshold`
/// hands its rows to the callback, for `aminsert` to ask the
/// worker's round; no other insert does.
#[pg_test]
fn the_insert_that_outgrows_a_flat_index_hands_over_its_rows() {
    install_am_opclasses();
    let table = "am_insert_outgrows";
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
    let vectors = deterministic_clustered_vectors(71, 200, dim, 5);
    bulk_insert_vectors(table, &vectors[..50]);
    let index = format!("{table}_idx");
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&index, &table],
    ))
    .expect("create flat index");
    let rel_open = open_index_oid(am_format_oid(&index));
    let rel = rel_open.index();
    let meta = crate::engine::metapage::read(rel);
    assert!(meta.is_flat(), "50 rows under a threshold of 100");
    let mut outgrown = Vec::new();
    for (i, vector) in vectors.iter().enumerate().skip(50) {
        crate::engine::insert::insert_row(
            rel,
            vector.clone(),
            None,
            (0, i as u16 + 1),
            &meta,
            |rows| {
                outgrown.push((i, rows));
                true
            },
        );
    }
    drop(rel_open);
    assert_eq!(
        outgrown,
        [(
            199,
            crate::engine::metapage::FlatRows {
                built: 50,
                inserted: 150,
                small_n_threshold: 100,
            }
        )],
        "only the insert at 200 rows, twice the threshold"
    );
}

/// The list pages that `body`'s inserts read, each with whether it
/// was locked exclusively.
fn insert_reads(
    body: impl FnOnce()
) -> Vec<(pg_sys::BlockNumber, bool)> {
    use crate::engine::insert::TEST_READS;

    TEST_READS.set(Some(Vec::new()));
    body();

    TEST_READS.take().expect("reads were noted")
}

/// `{table}_idx`, built on the empty table, then `rows` rows
/// inserted; the blocks of its one list, in chain order.
fn one_long_list(
    table: &str,
    vectors: &[Vec<f32>],
    rows: usize,
) -> Vec<pg_sys::BlockNumber> {
    install_am_opclasses();
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
        &[&table],
    );
    let index = format!("{table}_idx");
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&index, &table],
    );
    insert_more_vectors(table, vectors, 0, rows);

    let open = open_index_oid(am_format_oid(&index));
    let meta = crate::engine::metapage::read(open.index());

    crate::engine::vacuum::debug_list_pages(open.index(), &meta)
        .into_iter()
        .filter(|(list, ..)| *list == 0)
        .map(|(_, block, ..)| block as pg_sys::BlockNumber)
        .collect()
}

/// A load into one list reads a page a row, however long the list
/// grows: an insert starts at the page the last one ended on, also
/// when that one added it, not at the list's head.
#[pg_test]
fn a_load_does_not_walk_its_list_for_every_row() {
    let vectors = deterministic_clustered_vectors(83, 3_000, 8, 4);
    let mut blocks = Vec::new();
    let reads = insert_reads(|| {
        blocks = one_long_list("tail_load", &vectors, 3_000)
    });
    assert!(blocks.len() >= 20, "{} pages", blocks.len());
    assert!(
        reads.len() <= 3_000 + blocks.len(),
        "{} reads of {} pages for 3,000 rows",
        reads.len(),
        blocks.len()
    );
    assert_eq!(listed_tids("tail_load_idx").len(), 3_000);
}

/// An insert that walks the list from its head, as a session's first
/// does, locks no page but the last against readers.
#[pg_test]
fn an_insert_locks_only_the_tail_exclusively() {
    let vectors = deterministic_clustered_vectors(89, 1_001, 8, 4);
    let blocks = one_long_list("tail_locks", &vectors, 1_000);
    let (tail, rest) = blocks.split_last().expect("a list");
    assert!(rest.len() >= 5, "{blocks:?}");
    {
        let open = open_index_oid(am_format_oid("tail_locks_idx"));
        open.index().invalidate_relcache();
    }
    crate::pg::command_counter_increment();

    let reads = insert_reads(|| {
        insert_more_vectors("tail_locks", &vectors, 1_000, 1_001)
    });
    let mut want: Vec<_> = rest.iter().map(|&b| (b, false)).collect();
    // Seen to be the last, then locked to append.
    want.extend([(*tail, false), (*tail, true)]);
    assert_eq!(reads, want);
}

/// Another insert may add pages after a walk saw the tail and before
/// it locked it: the walk goes on to the new one, and no row of
/// either is lost.
#[pg_test]
fn an_insert_follows_a_tail_extended_before_it_is_locked() {
    let table = "tail_race";
    let vectors = deterministic_clustered_vectors(101, 801, 8, 4);
    let blocks = one_long_list(table, &vectors, 400);
    let seen = *blocks.last().expect("a list");
    {
        let open = open_index_oid(am_format_oid("tail_race_idx"));
        open.index().invalidate_relcache();
    }
    crate::pg::command_counter_increment();

    let others = vectors.clone();
    crate::engine::insert::TEST_BEFORE_TAIL_LOCK.set(Some(Box::new(
        move || insert_more_vectors("tail_race", &others, 401, 801),
    )));
    let reads = insert_reads(|| {
        insert_more_vectors(table, &vectors, 400, 401)
    });

    let relocked = reads
        .iter()
        .rposition(|&read| read == (seen, true))
        .expect("the page seen to be the tail, locked");
    assert!(
        reads.len() > relocked + 2,
        "it was the tail no more: {:?}",
        &reads[relocked..]
    );
    assert_eq!(listed_tids("tail_race_idx"), heap_tids(table));
}

/// The rows of `table`, as [`listed_tids`] gives an index's.
fn heap_tids(table: &str) -> Vec<String> {
    Spi::get_one::<Vec<String>>(&format_sql(
        r#"
            SELECT ARRAY_AGG(ctid::TEXT ORDER BY ctid::TEXT)
            FROM %I
        "#,
        &[&table],
    ))
    .expect("heap tids")
    .unwrap()
}

/// Where a list ended is a hint: an insert that finds more pages
/// after it walks on, and one that finds a page of another list, or
/// none of a list, starts over at the head.
#[pg_test]
fn an_insert_checks_where_it_last_saw_the_tail() {
    install_am_opclasses();
    let table = "tail_hints";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(97, 2_010, 8, 4);
    bulk_insert_vectors(table, &vectors[..2_000]);
    let index = format!("{table}_idx");
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (n_lists = 2, seed = 5)",
        &[&index, &table],
    );
    let oid = am_format_oid(&index);
    let with_directory = |f: &dyn Fn(
        &crate::engine::cache::Directory,
        &crate::engine::metapage::MetaPage,
    )| {
        let open = open_index_oid(oid);
        let meta = crate::engine::metapage::read(open.index());
        f(
            &crate::engine::scan::cached_directory(
                open.index(),
                &meta,
            ),
            &meta,
        );
    };
    let mut rows = 2_000;
    let mut insert = || {
        insert_more_vectors(table, &vectors, rows, rows + 1);
        rows += 1;
    };
    // Each list's head (behind its tail), the other's head, and a
    // directory page.
    for place in 0..3 {
        with_directory(&|directory, meta| {
            assert_eq!(directory.n_entries(), 2);
            for entry in 0..2 {
                let block = match place {
                    0 => directory.list_head(entry),
                    1 => directory.list_head(1 - entry),
                    _ => meta.centers_start,
                };
                directory.set_tail_hint(entry, block);
            }
        });
        insert();
        // The list it went to is known to its end again.
        with_directory(&|directory, meta| {
            let open = open_index_oid(oid);
            let pages = crate::engine::vacuum::debug_list_pages(
                open.index(),
                meta,
            );
            let known = (0..2)
                .filter(|&entry| {
                    let tail = pages
                        .iter()
                        .rfind(|(list, ..)| *list == entry as i32)
                        .map(|(_, block, ..)| *block as u32);

                    directory.tail_hint(entry) == tail
                })
                .count();
            assert_eq!(known, 1, "case {place}");
        });
    }
    assert_eq!(
        listed_tids(&index),
        heap_tids(table),
        "every row once"
    );
}

/// An index built flat counts as one once VACUUM has split its list:
/// the insert that takes it to twice its threshold still warns and
/// hands over its rows, as splits do not stand in for a rebuild.
#[pg_test]
fn an_index_built_flat_and_split_still_outgrows_its_threshold() {
    install_am_opclasses();
    let table = "am_insert_split_outgrows";
    let index = format!("{table}_idx");
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(73, 200, 8, 4);
    bulk_insert_vectors(table, &vectors[..50]);
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&index, &table],
    );
    insert_more_vectors(table, &vectors, 50, 199);
    let oid = am_format_oid(&index);
    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.splits > 0, "{done:?}");

    let open = open_index_oid(oid);
    let meta = crate::engine::metapage::read(open.index());
    assert!(meta.built_flat() && !meta.is_flat());
    let mut outgrown = Vec::new();
    let (_, warnings) = capture_level(pg_sys::WARNING, || {
        crate::engine::insert::insert_row(
            open.index(),
            vectors[199].clone(),
            None,
            (0, 200),
            &meta,
            |rows| {
                outgrown.push(rows);
                true
            },
        )
    });
    assert_eq!(
        outgrown,
        [crate::engine::metapage::FlatRows {
            built: 50,
            inserted: 150,
            small_n_threshold: 100,
        }]
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("bootstrapped as a flat")),
        "{warnings:?}"
    );
}

/// Chain extension: inserts past a list page's capacity must
/// extend the chain (the two-page GenericXLog record) and
/// stay fully scannable. `n_lists = 1` and d = 8 (one 256-bit
/// code, the narrowest) pin capacity analytically: one list
/// page holds 150 records on 8KB pages (blocks of 32 records:
/// 40 + 5 x 1,024 + 150 x 20 <= 8,168), so 100 build rows + 700
/// inserts (800 records, six pages) guarantees five extensions.
#[pg_test]
fn am_insert_chain_extension_stays_exact() {
    install_am_opclasses();
    let table = "am_insert_chain";
    let dim = 8;
    let n_build = 100;
    let n_insert = 700;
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
    let vectors = deterministic_clustered_vectors(
        64,
        n_build + n_insert,
        dim,
        4,
    );
    bulk_insert_vectors(table, &vectors[..n_build]);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 64, \
         n_lists = 1)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create 1-list index");

    let blocks = |index: &str| -> i64 {
        Spi::get_one_with_args::<i64>(
            "SELECT pg_relation_size($1::REGCLASS) / 8192",
            &[index.into()],
        )
        .expect("size query")
        .expect("not null")
    };
    // metapage + 1 center page + 1 directory page + 1 list page.
    assert_eq!(
        blocks(&format!("{table}_idx")),
        4,
        "pre-insert block count"
    );

    insert_literal_rows(
        table,
        n_build as i64 + 1,
        vectors[n_build..]
            .iter()
            .map(|v| vector_literal(v))
            .collect(),
    )
    .expect("bulk insert through aminsert");
    assert_eq!(
        blocks(&format!("{table}_idx")),
        9,
        "800 records at 150/page must have extended the chain by \
         exactly five pages"
    );

    // With one list there is nothing to probe-select — a
    // full-pool scan is exact by construction; verify
    // against brute force.
    Spi::run("SET cubelet.rescore_multiplier = 1000")
        .expect("oversized pool");
    for probe in [0usize, 99, 100, 500, 799] {
        let exact = nearest_ids(table, &vectors[probe], 10, true);
        let approx = nearest_ids(table, &vectors[probe], 10, false);
        assert_eq!(
            exact, approx,
            "probe {probe}: single-list scan must be exact"
        );
    }
    Spi::run("RESET cubelet.rescore_multiplier")
        .expect("reset multiplier");
}

/// Filtered (metapage v3) insert: the appended record carries the
/// filter value and NULL flag — inserted rows must honor equality
/// filters in both scan modes, and a NULL-filter-value insert
/// appears unfiltered but never matches an equality scankey.
#[pg_test]
fn am_insert_filtered_v3_pages() {
    install_am_opclasses();
    let table = "am_insert_filtered";
    let dim = 16;
    let n = 4_000;
    let n_tenants = 50; // 2% each
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant INTEGER
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(65, n + 3, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
        Some((i % n_tenants).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 65)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered index");

    // Three inserts: tenant 7, tenant 8, and a NULL tenant.
    let insert = format_sql(
        r#"
            INSERT INTO %I (id, embedding, tenant)
            VALUES
                ($1, $2::VECTOR, $3)
        "#,
        &[&table],
    );
    for (offset, tenant) in
        [(0usize, Some(7)), (1, Some(8)), (2, None)]
    {
        Spi::run_with_args(
            &insert,
            &[
                ((n + 1 + offset) as i64).into(),
                vector_literal(&vectors[n + offset]).into(),
                tenant.into(),
            ],
        )
        .expect("insert through aminsert");
    }
    let id7 = (n + 1) as i64;
    let id8 = (n + 2) as i64;
    let id_null = (n + 3) as i64;

    // Both scan modes must find each insert under its own filter
    // (each queried at its OWN vector, so mode H's probe reaches
    // its list — querying a tenant-8 row with a tenant-7 row's
    // vector would test probe coverage, not filter storage) and
    // never leak it under the other tenant's filter.
    for force in ["l", "h"] {
        Spi::run(&format_sql(
            "SET cubelet.force_scan_mode = %L",
            &[&force],
        ))
        .expect("force mode");
        let hits7 = filtered_nearest_ids(
            table,
            "tenant = 7",
            &vectors[n],
            5,
            false,
        );
        assert_eq!(last_scan_mode(), force);
        assert_eq!(
            hits7.first(),
            Some(&id7),
            "mode {force}: inserted tenant-7 row must top its own \
             filtered query"
        );
        let hits8 = filtered_nearest_ids(
            table,
            "tenant = 8",
            &vectors[n + 1],
            5,
            false,
        );
        assert_eq!(
            hits8.first(),
            Some(&id8),
            "mode {force}: inserted tenant-8 row must top its own \
             filtered query"
        );
        let leak = filtered_nearest_ids(
            table,
            "tenant = 8",
            &vectors[n],
            5,
            false,
        );
        assert!(
            !leak.contains(&id7),
            "mode {force}: tenant-7 insert must never match tenant \
             = 8"
        );
        assert!(
            !hits7.contains(&id_null)
                && !hits8.contains(&id_null)
                && !leak.contains(&id_null),
            "mode {force}: a NULL-tenant insert never matches an \
             equality filter"
        );
    }
    Spi::run("SET cubelet.force_scan_mode = 'auto'")
        .expect("restore force");

    // Unfiltered scans still see the NULL-tenant insert.
    let top1 = nearest_ids(table, &vectors[n + 2], 1, false);
    assert_eq!(
        top1,
        vec![id_null],
        "NULL-tenant insert must be fully indexed for unfiltered \
         scans"
    );
}

/// Insert -> delete -> VACUUM sweep -> scan interop: the sweep
/// must drop dead INSERTED records (which live on pages
/// `aminsert` wrote or extended, not just build-written ones)
/// exactly like build-time ones, and surviving inserted
/// records must keep scanning.
#[pg_test]
fn am_insert_then_vacuum_sweep_interop() {
    install_am_opclasses();
    let table = "am_insert_vacuum";
    let dim = 16;
    let n = 3_000;
    let n_extra = 40;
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
    let vectors =
        deterministic_clustered_vectors(66, n + n_extra, dim, 30);
    bulk_insert_vectors(table, &vectors[..n]);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 66)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create clustered index");
    let insert = format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            VALUES
                ($1, $2::VECTOR)
        "#,
        &[&table],
    );
    for (i, v) in vectors[n..].iter().enumerate() {
        Spi::run_with_args(
            &insert,
            &[((n + i + 1) as i64).into(), vector_literal(v).into()],
        )
        .expect("insert through aminsert");
    }

    // Kill half the inserted rows plus a few originals.
    let dead_ids: Vec<i64> = (1..=20i64)
        .map(|i| (n as i64) + i * 2) // every other inserted row
        .chain([5i64, 105, 205])
        .collect();
    let ctids = ctid_map(table);
    let dead_set: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = dead_ids
        .iter()
        .map(|id| {
            let raw =
                ctids.get(&id.to_string()).expect("ctid for dead id");
            let (block, offset) =
                raw.split_once(':').expect("block:offset");
            (block.parse().unwrap(), offset.parse().unwrap())
        })
        .collect();
    let expected_dead = dead_set.len() as u64;

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        let stats = crate::engine::vacuum::bulk_delete(
            index,
            &meta,
            crate::engine::vacuum::dead_set_predicate(dead_set),
        );
        drop(index_open);
        stats
    };
    assert_eq!(
        sweep.dead, expected_dead,
        "sweep must drop the marked TIDs"
    );
    assert_eq!(
        sweep.live,
        (n + n_extra) as u64 - expected_dead,
        "all other records (inserted ones included) must survive"
    );

    // Dead inserted rows are gone from the index; live inserted
    // rows (odd offsets) still self-find.
    for i in 1..=20i64 {
        let dead_id = n as i64 + i * 2;
        let v = &vectors[(dead_id - 1) as usize];
        let approx = nearest_ids(table, v, 25, false);
        assert!(
            !approx.contains(&dead_id),
            "swept inserted row {dead_id} must be gone from the \
             index"
        );
    }

    for i in [1i64, 3, 5, 21, 39] {
        let live_id = n as i64 + i;
        let v = &vectors[(live_id - 1) as usize];
        let top1 = nearest_ids(table, v, 1, false);
        assert_eq!(
            top1,
            vec![live_id],
            "live inserted row {live_id} must survive"
        );
    }
}

/// Stats staleness: mode selection folds uncounted inserts
/// into its denominator, so a value whose BUILD-time fraction
/// sits just above `cubelet.mode_l_threshold` (routing to
/// mode H) flips to mode L after enough inserts dilute the
/// estimate — the conservative, exactness-preserving
/// direction (`stats.rs`'s documented drift bound).
#[pg_test]
fn am_insert_staleness_biases_mode_selection_toward_l() {
    install_am_opclasses();
    let table = "am_insert_staleness";
    let dim = 8;
    let n = 3_000;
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
    // Tenant 0: exactly 120 rows = 4% of 3000 (> the 3% threshold
    // set below -> mode H); everyone else spread over
    // tenants 1..=28.
    let vectors =
        deterministic_clustered_vectors(67, n + 1_500, dim, 30);
    bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
        Some(
            if i < 120 {
                0
            } else {
                1 + (i % 28)
            }
            .to_string(),
        )
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 67)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create filtered index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("3% threshold");

    let query = &vectors[0];
    let _ =
        filtered_nearest_ids(table, "tenant = 0", query, 10, false);
    assert_eq!(
        last_scan_mode(),
        "h",
        "4% build-time fraction must route to mode H before inserts"
    );

    // 1500 inserts (none tenant 0): est = 120/(3000+1500) = 2.67%
    // < 3%.
    let literals: Vec<String> =
        vectors[n..].iter().map(|v| vector_literal(v)).collect();
    let tenants: Vec<i64> =
        (0..literals.len()).map(|i| 1 + (i % 28) as i64).collect();
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %I (id, embedding, tenant)
                SELECT
                    $1 + u.ord - 1,
                    u.v::VECTOR,
                    u.t
                FROM UNNEST($2::TEXT[],
                    $3::BIGINT[]) WITH ORDINALITY AS u(v, t, ord)
            "#,
            &[&table],
        ),
        &[(n as i64 + 1).into(), literals.into(), tenants.into()],
    )
    .expect("bulk insert through aminsert");

    let _ =
        filtered_nearest_ids(table, "tenant = 0", query, 10, false);
    assert_eq!(
        last_scan_mode(),
        "l",
        "uncounted inserts must dilute the estimate below the \
         threshold (toward mode L)"
    );
}

/// Empty lists, both halves: (1) `ivf_scan` drops empty lists before
/// `take(nprobe)`, so at nprobe = 1 an empty list ranked first
/// doesn't return nothing; (2) `insert_row` redirects an insert whose
/// nearest centroid heads an empty list to the nearest non-empty one,
/// where it is found. The empty list is made by directory surgery
/// (`build::test_overwrite_directory_entry`): no fixture makes one
/// strictly nearest deterministically. The surgery orphans entry 1's
/// records, so the assertions query near the synthetic centroid only.
#[pg_test]
fn am_empty_list_never_wastes_probe_slots_and_redirects_inserts() {
    install_am_opclasses();
    let table = "am_empty_list";
    let dim = 8;
    let n = 400;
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
    let vectors = deterministic_clustered_vectors(68, n, dim, 2);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 68, \
         n_lists = 2)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create 2-list index");

    // Surgery: entry 1 becomes an EMPTY list whose centroid sits
    // at a far-off point Q no real data is near —
    // strictly nearest for any query at Q.
    let q = vec![100.0f32; dim];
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
        assert_eq!(meta.n_lists, 2, "fixture sanity: two lists");
        crate::engine::build::test_overwrite_directory_entry(
            index,
            &meta,
            1,
            &q,
            crate::engine::metapage::INVALID_BLOCK,
        );
        drop(index_open);
    }

    // nprobe = 1 (ceil(0.0001 * 2) = 1): the single probe slot
    // must go to a NON-empty list even though the empty
    // entry ranks strictly first for a query at Q.
    Spi::run("SET cubelet.scan_fraction = 0.0001")
        .expect("nprobe = 1");
    let hits = nearest_ids(table, &q, 5, false);
    assert_eq!(last_scan_mode(), "h");
    assert!(
        !hits.is_empty(),
        "the only probe slot must be spent on a non-empty list, \
         never the empty one"
    );

    // Redirected insert: Q's nearest centroid is the empty entry,
    // so the insert must land in the nearest NON-empty
    // list — the same list the (fixed) scan probes first
    // for Q, so it's findable even at nprobe=1.
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %I (id, embedding)
                VALUES
                    (9001, $1::VECTOR)
            "#,
            &[&table],
        ),
        &[vector_literal(&q).into()],
    )
    .expect("insert near the empty list's centroid");
    let top1 = nearest_ids(table, &q, 1, false);
    assert_eq!(last_scan_mode(), "h");
    assert_eq!(
        top1,
        vec![9001],
        "the redirected insert must be findable at nprobe = 1"
    );
    Spi::run("RESET cubelet.scan_fraction").expect("reset fraction");
}
