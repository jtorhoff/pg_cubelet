// =========================================================================
// The native engine (`engine::*`).
// =========================================================================

/// A `dblink` conninfo string pointing back at this same test
/// cluster — `dblink_exec(conninfo, sql)` opens a brand-new
/// backend, runs `sql` in its own autocommitted statement,
/// and closes it. Needed because `pgrx-tests` wraps an
/// *entire* `#[pg_test]` body in one transaction
/// that's always rolled back client-side (win or lose) — so
/// nothing a test does through its own `Spi::run`/`Spi::get_one`
/// calls is *ever* visible to another backend, e.g. a real,
/// separately-spawned worker process. Routing setup through
/// `dblink_exec` instead gives genuinely committed,
/// cross-backend-visible state, and also sidesteps `ALTER SYSTEM
/// cannot run inside a transaction block` (a `dblink_exec` call
/// isn't inside one, from its own connection's point of view).
fn dblink_conninfo() -> String {
    Spi::run("CREATE EXTENSION IF NOT EXISTS dblink")
        .expect("create dblink");
    let port = Spi::get_one::<String>("SHOW port")
        .expect("show port")
        .unwrap();
    let dbname =
        Spi::get_one::<String>("SELECT current_database()::TEXT")
            .expect("current_database")
            .unwrap();
    let user = Spi::get_one::<String>("SELECT CURRENT_USER::TEXT")
        .expect("current_user")
        .unwrap();
    format!("host=127.0.0.1 port={port} dbname={dbname} user={user}")
}

/// Runs `sql` to completion through [`dblink_conninfo`]'s
/// standalone, autocommitting connection — panics with `sql`
/// and the error on failure, so a broken fixture step is easy
/// to place.
fn dblink_exec(
    conninfo: &str,
    sql: &str,
) {
    Spi::run(&format!(
        "SELECT dblink_exec('{conninfo}', $ddl${sql}$ddl$)"
    ))
    .unwrap_or_else(|e| {
        panic!("dblink_exec failed for {sql:?}: {e}")
    });
}

#[pg_test]
fn am_local_build_and_scan_recall_smoke() {
    install_am_opclasses();
    let table = "am_local_recall_smoke";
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

    let vectors = deterministic_clustered_vectors(42, n, dim, 20);
    bulk_insert_vectors(table, &vectors);

    // `seed` pinned: with the reloption's `0`/auto default the
    // projector/ k-means seed derives from wall clock +
    // index oid (`engine::build::derive_seed`), which
    // would make this recall bar re-roll per run.
    // n = 10_000 == the default small_n_threshold, so this build
    // takes the IVF path (`total < threshold` is false),
    // not the exact bootstrap — the recall bar below is a
    // real ANN measurement. rescore_multiplier = 10: in
    // 20 tight clusters of 500 rows the sketch cannot rank inside
    // a cluster, so the pool has to hold most of it; at
    // the default 3 this fixture's recall@10 is 0.805.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', seed = 42, \
         rescore_multiplier = 10)"
    ))
    .expect("create local pg_cubelet index");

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

#[pg_test]
fn am_local_scan_results_are_sorted_by_true_distance() {
    install_am_opclasses();
    let table = "am_local_order_by_correctness";
    let dim = 32;
    let n = 5_000;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 15);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold = 100` forces the IVF +
    // calibrated-Hamming + exact-rescore path at n = 5000 (the
    // default 10k threshold would route this through the
    // trivially-sorted exact bootstrap instead, and this test
    // exists precisely to pin the IVF path's ordering guarantee —
    // `engine::scan`'s full-pool rescore).
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 7)"
    ))
    .expect("create local pg_cubelet index");

    let query = &vectors[123];
    let sql = format!(
        r#"
            SELECT (embedding <-> '{}'::VECTOR) AS d
            FROM {table}
            ORDER BY embedding <-> '{}'::VECTOR
            LIMIT 50
        "#,
        vector_literal(query),
        vector_literal(query)
    );

    // `enable_seqscan = off` — without this, the planner's own
    // cost model (a tiny table vs. the AM's constant startup-cost
    // estimate — `am::amcostestimate`'s own rustdoc: "tiny tables
    // still seqscan") happily serves this via a plain seqscan +
    // sort instead, which is trivially, vacuously "sorted by true
    // distance" regardless of whether `engine::scan`'s IVF-mode
    // rescore logic (the actual thing under test) has any bugs at
    // all — this test would keep passing even if that logic were
    // completely broken. Verified via `EXPLAIN` that the
    // pg_cubelet-AM index path is the one actually exercised, not
    // just assumed.
    Spi::run("SET enable_seqscan = OFF")
        .expect("SET enable_seqscan = off");
    let plan = explain_lines(&sql).join("\n");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "must use the pg_cubelet-AM index, not a seqscan: {plan}"
    );

    let distances: Vec<f64> = Spi::connect(|client| {
        client
            .select(&sql, None, &[])
            .expect("order-by-correctness query")
            .map(|row| {
                row.get_by_name::<f64, _>("d").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");

    assert!(!distances.is_empty());
    for pair in distances.windows(2) {
        assert!(
            pair[0] <= pair[1] + 1e-6,
            "results not sorted by true distance: {distances:?}"
        );
    }
}

#[pg_test]
fn am_local_small_n_bootstrap_is_exact() {
    install_am_opclasses();
    let table = "am_local_small_n_exact";
    let dim = 16;
    let n = 500; // below the default small_n_threshold (10_000)

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(99, n, dim, 8);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    for qi in 0..10 {
        let query = &vectors[qi * 40];
        let exact = nearest_ids(table, query, 10, true);
        let approx = nearest_ids(table, query, 10, false);
        assert_eq!(
            exact, approx,
            "query {qi}: small-N bootstrap must be exact"
        );
    }
}

#[pg_test]
fn am_local_empty_table_scan_returns_nothing() {
    install_am_opclasses();
    let table = "am_local_empty";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#
    ))
    .expect("create table");
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index on an empty table");

    let count = Spi::get_one::<i64>(&format!(
        r#"
            SELECT COUNT(*)
            FROM (
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0,0,0,0,0,0,0,0]'::VECTOR
                LIMIT 10
            ) AS s
        "#
    ))
    .expect("empty-table scan query")
    .expect("count(*) is never NULL");
    assert_eq!(count, 0);
}

#[pg_test]
fn am_local_null_vectors_are_skipped() {
    install_am_opclasses();
    let table = "am_local_null_vectors";
    let dim = 8;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");

    let vectors = deterministic_clustered_vectors(5, 50, dim, 4);
    bulk_insert_vectors(table, &vectors);
    // A handful of NULL-embedding rows interspersed — must not
    // crash the build, and must never appear in a scan's results.
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (1001, NULL),
                (1002, NULL),
                (1003, NULL)
        "#
    ))
    .expect("insert null-vector rows");

    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    let returned: Vec<i64> =
        nearest_ids(table, &vectors[0], 100, false);
    assert!(!returned.contains(&1001));
    assert!(!returned.contains(&1002));
    assert!(!returned.contains(&1003));
}

#[pg_test]
fn am_local_reindex_rebuilds_and_still_scans_correctly() {
    install_am_opclasses();
    let table = "am_local_reindex";
    let dim = 16;
    let n = 2_000;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(11, n, dim, 10);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    Spi::run(&format!("REINDEX INDEX {table}_idx"))
        .expect("REINDEX a local-mode pg_cubelet index");

    let query = &vectors[7];
    let exact: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, true).into_iter().collect();
    let approx: std::collections::HashSet<i64> =
        nearest_ids(table, query, 10, false).into_iter().collect();
    // n=2000 is below the default small_n_threshold, so this
    // rebuilds as the exact bootstrap — recall must be
    // exactly 1.0 post-REINDEX.
    assert_eq!(exact, approx);
}

/// A query vector of the wrong dimension must raise a clear error
/// at scan time, not silently score garbage (the distance
/// kernels' `debug_assert_eq!(a.len(), b.len())` compiles out in
/// a release build, so the mismatch would otherwise truncate to
/// the shorter length) or panic deep in the projector's
/// fixed-size padding. Mirrors pgvector's own distance functions,
/// which raise the identical wording for this exact mistake
/// (confirmed against this machine's installed `vector.dylib`:
/// `strings vector.dylib | grep "different vector dim"` ->
/// `"different vector dimensions %d and %d"`).
/// `small_n_threshold` is set below `n` so this exercises the
/// clustered (`ivf_scan`) path, not just the flat bootstrap — the
/// dimension check sits above both in `amgettuple`, but the
/// clustered path is the one with fixed-size per-record buffers a
/// mismatched query could actually overrun.
#[pg_test]
fn am_local_query_dimension_mismatch_errors() {
    install_am_opclasses();
    let table = "am_local_query_dim_mismatch";
    let dim = 8;
    let n = 200;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10)"
    ))
    .expect("create local pg_cubelet index");

    Spi::run("SET enable_seqscan = OFF").expect("disable seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("enable pg_cubelet am");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT id
                FROM {table}
                ORDER BY embedding <-> '[0.1, 0.2, 0.3]'::VECTOR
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

    let message =
        outcome.expect_err("expected a dimension-mismatch error");
    assert!(
        message.contains("different vector dimensions"),
        "message = {message}"
    );
    assert!(
        message.contains(&dim.to_string()) && message.contains('3'),
        "message = {message}"
    );
}

/// Perf-fix regression guard (`engine::scan::cached_directory` —
/// the centroid directory now lives in `engine::cache` and is
/// read from pages only once per relcache lifetime): a stale
/// cache would be INDISTINGUISHABLE from a fresh one if the
/// data never changed (same seed -> byte-identical rebuild),
/// so this test deletes a third of the rows between the
/// cache-filling queries and the REINDEX — a stale
/// directory would then hold the OLD build's centroids and
/// list-head block numbers pointing into the NEW
/// relfilenode's different layout, producing wrong results
/// (or worse) instead of the exact answer. `scan_fraction =
/// 1.0` + an oversized rescore pool make the clustered
/// scan EXACT by construction (every list probed, every candidate
/// rescored), so "correct" is equality with the seqscan ground
/// truth, not a recall band.
#[pg_test]
fn am_local_dir_cache_reindex_staleness_canary() {
    install_am_opclasses();
    let table = "am_dir_cache_canary";
    let dim = 16;
    let n = 4_000;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(7, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 7, rescore_multiplier = \
         100)"
    ))
    .expect("create clustered local index");

    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");

    let q = &vectors[3];
    let r1 = nearest_ids(table, q, 10, false);
    let r2 = nearest_ids(table, q, 10, false);
    assert_eq!(
        r1, r2,
        "repeated scans must agree (cache determinism)"
    );
    let exact_before = nearest_ids(table, q, 10, true);
    assert_eq!(r1, exact_before, "full-probe scan must be exact");

    // Change the data, then rebuild — the new index has different
    // centroids/list layout, so serving the old cached directory
    // would be observable below.
    Spi::run(&format!(
        r#"
            DELETE FROM {table}
            WHERE
                id % 3 = 0
        "#
    ))
    .expect("delete a third");
    Spi::run(&format!("REINDEX INDEX {table}_idx")).expect("REINDEX");

    let exact_after = nearest_ids(table, q, 10, true);
    let r3 = nearest_ids(table, q, 10, false);
    assert_eq!(
        r3, exact_after,
        "post-REINDEX scan must serve the NEW index (stale cached \
         directory?)"
    );

    Spi::run("RESET cubelet.scan_fraction")
        .expect("reset scan_fraction");
}

/// `engine::metapage::write_init_fork_direct`: `ambuild- empty`
/// must populate an unlogged index's `INIT_FORKNUM` with a real,
/// byte-correct v2 metapage — not a zero/garbage page — because
/// that's the only thing `ResetUnloggedRelations` copies back
/// over `MAIN_FORKNUM` after a crash restart. A live `#[pg_test]`
/// can't reproduce the crash itself (that's the kill-drill's
/// territory — see this function's own module docstring), but it
/// CAN prove the write actually lands a full, correctly-tagged
/// page via the direct `ExtendBufferedRel`/ `MarkBufferDirty`/
/// `log_newpage_buffer` path (`write_init_fork_direct`'s actual
/// implementation; not an `smgrwrite`/`smgrimmedsync` path),
/// which is what a `GenericXLog`-routed write (the bug) would
/// have skipped the WAL-durability half of while still passing
/// this same in-session check — so this is a regression guard for
/// the code path, not a substitute for the crash drill.
#[pg_test]
fn am_local_ambuildempty_writes_valid_init_fork_for_unlogged_table() {
    install_am_opclasses();
    let table = "am_local_unlogged_init_fork";
    let dim = 8;
    Spi::run(&format!(
        r#"
            CREATE UNLOGGED TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create unlogged table");
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index on an unlogged table");

    let init_size = Spi::get_one::<i64>(&format!(
        "SELECT pg_relation_size('{table}_idx'::REGCLASS, 'init')"
    ))
    .expect("init fork size query")
    .expect(
        "pg_relation_size is never NULL for an existing relation",
    );
    assert_eq!(
        init_size, 8192,
        "ambuildempty must write exactly one full page to \
         INIT_FORKNUM"
    );

    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    // The metapage's `version: u32` field sits immediately after
    // `PageHeaderData` (24 bytes — `metapage::read`'s own rustdoc
    // notes this same constant), little-endian — decoding it by
    // hand here (rather than trusting a higher-level accessor) is
    // the point: it proves the exact bytes on disk, not just that
    // some Rust-side struct happened to parse successfully.
    let version_tag = Spi::get_one::<i64>(&format!(
        r#"
            SELECT get_byte(p, 24)::BIGINT + (get_byte(p,
                25)::BIGINT << 8) + (get_byte(p, 26)::BIGINT <<
                16) + (get_byte(p, 27)::BIGINT << 24)
            FROM get_raw_page('{table}_idx', 'init', 0) AS p
        "#
    ))
    .expect("version tag query")
    .expect("not null");
    assert_eq!(
        version_tag, 2,
        "init fork must hold a v2 metapage, not a zero/garbage page"
    );
}

/// `engine::vacuum`: direct, deterministic proof that
/// `ambulkdelete_local`'s list-page sweep actually removes
/// entries from the index's own pages — not just that heap-level
/// visibility hides them (the old no-op's accidental safety net).
/// This calls `engine::vacuum::ambulkdelete_local` straight from
/// Rust with a synthetic "these TIDs are dead" predicate,
/// deliberately WITHOUT ever deleting the underlying heap rows —
/// isolating "did the index purge its own on-disk entries" from
/// Postgres's own (unrelated, and already-covered-elsewhere)
/// dead-tuple determination. Proof it worked: after the sweep,
/// querying with a "dead"-marked row's own vector as the search
/// query no longer finds that row via the local-mode AM
/// (structurally impossible if its list-page entry is gone — not
/// a recall statistic), while a forced seqscan over the
/// still-fully-live heap still finds it.
#[pg_test]
fn am_local_vacuum_sweep_removes_marked_dead_entries_from_list_pages()
{
    install_am_opclasses();
    let table = "am_local_vacuum_sweep";
    let dim = 24;
    let n = 3_000;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(31, n, dim, 12);
    bulk_insert_vectors(table, &vectors);
    // `small_n_threshold` forced well below `n` so this is the
    // clustered IVF path (list pages exist at all) — the
    // flat bootstrap has none to sweep (see
    // `engine::vacuum`'s own module docstring).
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 17)"
    ))
    .expect("create local pg_cubelet index");

    // Every 100th row, marked dead below — scattered across the
    // dataset (not one list), so this also exercises the
    // sweep across multiple lists/pages in one VACUUM.
    let dead_ids: Vec<i64> = (1..=n as i64).step_by(100).collect();
    assert!(dead_ids.len() >= 10, "fixture sanity: {dead_ids:?}");

    // Baseline: each dead-marked row is still its own exact top-1
    // match through the AM (self-distance zero) before
    // the sweep runs.
    for &id in &dead_ids[..5] {
        let v = &vectors[(id - 1) as usize];
        let top1 = nearest_ids(table, v, 1, false);
        assert_eq!(
            top1,
            vec![id],
            "row {id} must be self-findable before the sweep"
        );
    }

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
            (
                block.parse::<pg_sys::BlockNumber>().unwrap(),
                offset.parse::<pg_sys::OffsetNumber>().unwrap(),
            )
        })
        .collect();
    let expected_dead = dead_set.len() as u64;

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(
            !meta.is_flat,
            "fixture sanity: must be the clustered IVF path"
        );
        let stats = crate::engine::vacuum::ambulkdelete_local(
            index,
            &meta,
            crate::engine::vacuum::dead_set_predicate(dead_set),
        );
        drop(index_open);
        stats
    };
    assert_eq!(
        sweep.dead, expected_dead,
        "sweep must drop exactly the marked TIDs"
    );
    assert_eq!(
        sweep.live,
        n as u64 - expected_dead,
        "every non-dead-marked record must survive the sweep"
    );

    // Post-sweep: a dead-marked row's own vector must no longer
    // surface it via the AM at all (not even a lower
    // rank) — its list-page entry is gone, so this isn't
    // a recall/approximation question.
    for &id in &dead_ids[..5] {
        let v = &vectors[(id - 1) as usize];
        let approx = nearest_ids(table, v, 25, false);
        assert!(
            !approx.contains(&id),
            "row {id}'s list-page entry must be gone after the \
             sweep, got {approx:?}"
        );
        // The heap row itself was never deleted — a forced
        // seqscan over the still-fully-live heap must
        // still find it, proving the difference above
        // is the index's own purge, not a vanished row.
        let exact = nearest_ids(table, v, 1, true);
        assert_eq!(
            exact,
            vec![id],
            "the heap row itself must still be fully live"
        );
    }

    // Sanity: surviving rows still serve normal ANN queries
    // correctly.
    let probe = &vectors[7];
    let exact: std::collections::HashSet<i64> =
        nearest_ids(table, probe, 10, true).into_iter().collect();
    let approx: std::collections::HashSet<i64> =
        nearest_ids(table, probe, 10, false).into_iter().collect();
    let hits = exact.intersection(&approx).count();
    assert!(
        hits >= 8,
        "surviving-row recall regressed after the sweep: {hits}/10"
    );
}

/// End-to-end counterpart to the test above: a REAL `VACUUM`,
/// triggered through `dblink` (a separate autocommitting
/// connection — needed because a `#[pg_test]`'s own enclosing
/// transaction can never see its own deletes as reclaimable),
/// proving the wiring from `am::ambulkdelete` through to
/// `engine::vacuum::ambulkdelete_local` works when POSTGRES ITSELF
/// decides which TIDs are dead, not a synthetic predicate. Also
/// attempts the heap-truncation case (`VACUUM (TRUNCATE true)`
/// after deleting the physically-last rows): pre-fix, a stale TID
/// surviving into a truncated heap makes any scan that later
/// probes it raise a hard `ERROR` from `table_index_fetch_tuple`
/// ("could not read block... it is out of range") — this asserts
/// queries keep working (and keep excluding the deleted rows)
/// after a real `VACUUM`, which is the property that actually
/// matters — whether truncation itself actually happened isn't
/// asserted (opportunistic/ lock-timing sensitive in general, and
/// this test's own session must avoid opening the table at all
/// before `VACUUM` runs — see the in-line comment on that below —
/// which also rules out an easy before/after `pg_relation_size`
/// comparison from here).
///
/// `#[ignore]`d because a `dblink`-based real-VACUUM test has
/// side effects a rolled-back `#[pg_test]` never has: unlike
/// every other test's own `install_am_opclasses()` /
/// `create_extension_vector()` call, `dblink`'s connection
/// genuinely COMMITS `CREATE EXTENSION vector` and its table,
/// leaving them in the shared test database for the rest of that
/// `cargo pgrx test` invocation. Run in
/// isolation: `cargo pgrx test pg17
/// am_local_vacuum_after_tail_delete_keeps_scans_working --
/// --ignored --test-threads=1`. The synthetic sweep test
/// above it is the always-run regression guard for this same
/// fix; this one is the real, end-to-end confirmation on demand.
#[pg_test]
#[ignore = "dblink's CREATE EXTENSION vector and its table genuinely \
            commit, staying in the shared test database for the rest \
            of the suite run — see this test's own rustdoc; run \
            standalone with --ignored --test-threads=1"]
fn am_local_vacuum_after_tail_delete_keeps_scans_working() {
    let conninfo = dblink_conninfo();
    let table = "am_local_vacuum_truncate";
    let dim = 8;
    let n = 2_000usize;

    dblink_exec(&conninfo, "CREATE EXTENSION IF NOT EXISTS vector");
    // NOT `dblink_perform(&conninfo,
    // "cubelet._install_opclasses()")` (the other `dblink`-based
    // AM tests' usual one-liner): unlike every OTHER
    // `#[pg_test]`'s in-session `install_am_opclasses()` call
    // (rolled back with the rest of that test's transaction, so
    // it never outlives it), a `dblink` call genuinely COMMITS —
    // `cubelet._install_opclasses()`'s own rustdoc already
    // documents that it errors if called a second time (`CREATE
    // OPERATOR CLASS` has no `IF NOT EXISTS`). Calling it
    // unconditionally here DID (confirmed empirically, running
    // the full suite) permanently install the opclasses in the
    // shared test database on this test's first run, breaking
    // every OTHER test that runs later in the same `cargo pgrx
    // test` invocation and calls `install_am_opclasses()` in its
    // own (never-committing) session. Swallowing exactly
    // `duplicate_object` makes this idempotent regardless of run
    // order — including a later re-run of this very test against
    // a reused cluster.
    dblink_exec(
        &conninfo,
        "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
         EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
    );
    // Defensive, not routine: cleans up a leftover from a
    // previous run against a reused test cluster (see this test's
    // trailing comment for why cleanup does NOT happen at the end
    // instead). Runs before this session has touched `table` at
    // all, so it can never hit the same lock-ordering hazard.
    dblink_exec(&conninfo, &format!("DROP TABLE IF EXISTS {table}"));
    dblink_exec(
        &conninfo,
        &format!(
            r#"
                CREATE TABLE {table} (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR({dim})
                )
            "#
        ),
    );

    let vectors = deterministic_clustered_vectors(53, n, dim, 8);
    let mut insert_sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors.iter().enumerate() {
        if i > 0 {
            insert_sql.push(',');
        }
        insert_sql.push_str(&format!(
            "({}, '{}'::vector)",
            i + 1,
            vector_literal(v)
        ));
    }
    dblink_exec(&conninfo, &insert_sql);

    dblink_exec(
        &conninfo,
        &format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 5)"
        ),
    );

    // Delete the physically-last quarter of the heap (freshly
    // bulk- loaded, so id order tracks heap block order)
    // — the candidate rows for `VACUUM (TRUNCATE true)`
    // to actually reclaim pages from.
    let tail_start = (n - n / 4) as i64;
    dblink_exec(
        &conninfo,
        &format!(
            r#"
                DELETE FROM {table}
                WHERE
                    id >= {tail_start}
            "#
        ),
    );

    // Refresh this session's own MVCC snapshot — without this,
    // this long-running test transaction's own snapshot could
    // still block VACUUM from reclaiming the rows just deleted on
    // a different connection. Deliberately NOT reading
    // `pg_relation_size`/anything else that would open the table
    // from THIS session before the `dblink` VACUUM below: doing
    // so takes a lock that's held for the rest of this test's
    // (long-lived, pgrx-tests-wrapped) transaction — long enough
    // to make `VACUUM (TRUNCATE true)`'s own brief
    // `AccessExclusiveLock` bid for the truncation step block
    // indefinitely (confirmed empirically: this test hung for
    // minutes until the pre-VACUUM size read was removed). Every
    // table access this test needs before VACUUM completes goes
    // through `dblink`'s own separate connection instead.
    Spi::run("SELECT 1")
        .expect("refresh this session's own MVCC snapshot");
    dblink_exec(
        &conninfo,
        &format!("VACUUM ( TRUNCATE TRUE) {table}"),
    );

    // The real assertion: scans keep working post-VACUUM (no
    // stale-TID heap-fetch ERROR) and correctly exclude
    // the deleted rows.
    let survivor_query = &vectors[3];
    let approx: Vec<i64> =
        nearest_ids(table, survivor_query, 20, false);
    assert!(
        !approx.is_empty(),
        "a post-VACUUM scan must still return live rows"
    );
    for id in approx {
        assert!(
            id < tail_start,
            "a post-VACUUM scan returned deleted row {id} \
             (tail_start={tail_start})"
        );
    }

    // Deliberately no `DROP TABLE` cleanup here: this session's
    // own `nearest_ids` queries just above hold `AccessShareLock`
    // on `table` for the rest of this test's (pgrx-tests-wrapped,
    // never committed until rollback) transaction — a
    // `dblink_exec` `DROP TABLE` at this point would need
    // `AccessExclusiveLock` and block waiting for a lock this
    // very session can't release until this function returns,
    // which can't happen until the blocked `dblink_exec` call
    // itself returns: a genuine self-deadlock (confirmed
    // empirically: this hung indefinitely with the drop left in).
    // The table is dropped defensively at the TOP of this test
    // instead (`DROP TABLE IF EXISTS`, before this session ever
    // touches it), so repeated runs against a reused test cluster
    // stay idempotent without ever taking this lock ordering.
}

// NOTE for both reloption-validation tests below: nothing (not
// even a catalog probe) runs after the `PgTryBuilder` catch —
// pgrx's `PgTryBuilder` (0.19, `pg_try.rs`) catches the error and
// `FlushErrorState()`s but opens NO subtransaction, so the
// enclosing test transaction's state after a caught DDL error is
// unusable for further SQL (empirically: earlier uncommitted work
// becomes invisible). Every pre-existing error-shape test in this
// file (e.g. `am_ambuild_dimension_mismatch_errors`) follows the
// same catch-assert-end pattern for the same reason.
#[pg_test]
fn am_local_invalid_mode_reloption_errors() {
    install_am_opclasses();
    let table = "am_local_bad_mode";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#
    ))
    .expect("create table");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = \
             'not_a_real_mode')"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();
    let message = outcome.expect_err(
        "an invalid mode value must be rejected at DDL time",
    );
    assert!(
        message.contains("invalid value") && message.contains("mode"),
        "message = {message}"
    );
}

#[pg_test]
fn am_local_bad_k_bits_reloption_errors() {
    install_am_opclasses();
    let table = "am_local_bad_k_bits";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#
    ))
    .expect("create table");

    // k_bits = 100 passes the reloption's own min/max bounds
    // (0..4096, 0 reserved for "auto") but violates the
    // byte-packing multiple-of-8 rule enforced by
    // `engine::options::amoptions`'s validate pass (a bare `k_bits
    // = 7` would instead hit Postgres's own out-of-bounds
    // check first).
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', k_bits \
             = 100)"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();
    let message = outcome
        .expect_err("k_bits not a multiple of 8 must be rejected");
    assert!(message.contains("multiple of 8"), "message = {message}");
}

/// Since 0.10 the code width follows the dimension (RaBitQ: `D`
/// bits, the dimension padded to a multiple of 64, at least 256)
/// and the `k_bits` reloption is ignored: the metapage's
/// `code_bits` field (the slot `k_bits` had: page offset 24
/// (header) + 20 = 44) reads 256 for a 128-d column, 768 for a
/// 768-d one, and still 768 when `k_bits = 256` is given.
#[pg_test]
fn am_local_code_bits_follow_the_dimension_and_ignore_k_bits() {
    install_am_opclasses();
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");

    let meta_code_bits = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT get_byte(p, 44)::BIGINT + (get_byte(p,
                    45)::BIGINT << 8) + (get_byte(p, 46)::BIGINT
                    << 16) + (get_byte(p, 47)::BIGINT << 24)
                FROM get_raw_page('{index}', 'main', 0) AS p
            "#
        ))
        .expect("code_bits query")
        .expect("not null")
    };

    let table_low = "am_code_bits_low";
    let dim_low = 128;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table_low} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim_low})
            )
        "#
    ))
    .expect("create low-dim table");
    let vectors_low =
        deterministic_clustered_vectors(71, 200, dim_low, 5);
    bulk_insert_vectors(table_low, &vectors_low);
    Spi::run(&format!(
        "CREATE INDEX {table_low}_idx ON {table_low} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10, seed = 71)"
    ))
    .expect("create low-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_low}_idx")),
        256,
        "128d codes are padded to the 256-bit minimum"
    );

    let table_high = "am_code_bits_high";
    let dim_high = 768;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table_high} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim_high})
            )
        "#
    ))
    .expect("create high-dim table");
    let vectors_high =
        deterministic_clustered_vectors(72, 200, dim_high, 5);
    bulk_insert_vectors(table_high, &vectors_high);
    Spi::run(&format!(
        "CREATE INDEX {table_high}_idx ON {table_high} USING \
         cubelet (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10, seed = 72)"
    ))
    .expect("create high-dim index");
    assert_eq!(
        meta_code_bits(&format!("{table_high}_idx")),
        768,
        "768d codes are 768 bits"
    );

    // An explicit `k_bits` is accepted and changes nothing.
    let table_explicit = "am_code_bits_explicit";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table_explicit} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim_high})
            )
        "#
    ))
    .expect("create explicit-k_bits table");
    bulk_insert_vectors(table_explicit, &vectors_high);
    Spi::run(&format!(
        "CREATE INDEX {table_explicit}_idx ON {table_explicit} \
         USING cubelet (embedding vector_l2_ops) WITH (mode = \
         'local', small_n_threshold = 10, seed = 72, k_bits = 256)"
    ))
    .expect("create explicit-k_bits index");
    assert_eq!(
        meta_code_bits(&format!("{table_explicit}_idx")),
        768,
        "k_bits is ignored: the codes are D bits"
    );
}

/// Part A quick win #3: the centroid-directory dimension cap is
/// now validated at `ambuild` entry REGARDLESS of row count —
/// see `engine::build::ambuild_local`'s entry check and
/// `engine::pages::max_centroid_dimension`'s docs for the actual
/// page-format-derived cap this asserts against (not a hardcoded
/// "~2000"). This fixture is only 5 rows — far below the default
/// `small_n_threshold` (10,000), so pre-fix it would have
/// silently bootstrapped FLAT and never reached the dim check
/// at all (the exact compat-run finding this closes:
/// a >cap-dim table that starts flat would only discover the
/// cap on some future REINDEX at scale).
#[pg_test]
fn am_local_dim_cap_rejected_even_for_a_flat_size_table() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_centroid_dimension();
    let dim = cap + 1;
    let table = "am_dim_cap_flat";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, 5, dim, 1);
    bulk_insert_vectors(table, &vectors);

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();
    let message = outcome.expect_err(
        "a dimension above the centroid-directory cap must be \
         rejected",
    );
    assert!(
        message.contains("supports at most")
            && message.contains(&cap.to_string()),
        "message = {message}"
    );
}

/// Cap-EXACT acceptance: a column at precisely
/// `max_centroid_dimension()` must BUILD — clustered, not just
/// flat — and scan; one past it is rejected naming the exact
/// cap. Also pins the cap's value on standard 8KB pages (2038
/// = (8192 - 24 page header - 8 dir header - 8
/// list_head/list_count) / 4 bytes per f32) so a layout
/// change that silently moves the boundary fails a test instead
/// of only drifting the docs.
#[pg_test]
fn am_local_dim_cap_exact_boundary() {
    install_am_opclasses();
    let cap = crate::engine::pages::max_centroid_dimension();
    assert_eq!(cap, 2038, "documented cap on 8KB pages");

    let table = "am_dim_cap_exact";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({cap})
            )
        "#
    ))
    .expect("create cap-dim table");
    let vectors = deterministic_clustered_vectors(92, 20, cap, 2);
    bulk_insert_vectors(table, &vectors);
    // small_n_threshold below the row count: this must exercise
    // the real IVF path (a one-entry-per-page centroid
    // directory), not the flat bootstrap that stores no
    // centroids at all.
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10, seed = 92)"
    ))
    .expect("a cap-dim column must build a clustered index");
    let top1 = nearest_ids(table, &vectors[3], 1, false);
    assert_eq!(top1, vec![4], "cap-dim index must scan correctly");
    assert_eq!(last_scan_mode(), "h", "must be the clustered path");

    // One past the cap: rejected, naming the exact cap.
    let table2 = "am_dim_cap_exact_plus1";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table2} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({})
            )
        "#,
        cap + 1
    ))
    .expect("create cap+1 table");
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table2}_idx ON {table2} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local')"
        ),
        &format!("supports at most {cap} dimensions"),
    );
}
