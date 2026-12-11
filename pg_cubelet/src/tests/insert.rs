// =========================================================================
// Local aminsert (`engine::insert`).
// =========================================================================

/// The metapage's `inserted_since_build` counter, read raw off
/// block 0 via `pageinspect` (24-byte page header + the field's
/// offset within the version's raw struct: 52 for v2, 60 for v3 —
/// `engine::metapage`'s `MetaPageV2Raw`/ `MetaPageV3Raw`).
fn meta_inserted_since_build(index: &str) -> i64 {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let version = Spi::get_one::<i64>(&format!(
        r#"
            SELECT get_byte(p, 24)::BIGINT
            FROM get_raw_page('{index}', 'main', 0) AS p
        "#
    ))
    .expect("version query")
    .expect("not null");
    let off = 24
        + if version == 3 {
            60
        } else {
            52
        };
    Spi::get_one::<i64>(&format!(
        r#"
            SELECT get_byte(p, {off})::BIGINT + (get_byte(p,
                {o1})::BIGINT << 8) + (get_byte(p, {o2})::BIGINT
                << 16) + (get_byte(p, {o3})::BIGINT << 24)
            FROM get_raw_page('{index}', 'main', 0) AS p
        "#,
        o1 = off + 1,
        o2 = off + 2,
        o3 = off + 3,
    ))
    .expect("counter query")
    .expect("not null")
}

/// Insert-then-scan recall on a CLUSTERED (IVF) index: inserted
/// rows must appear in index scans, correctly ranked (exact
/// heap rescore makes ranking exact by construction for any
/// candidate the probe reaches; the tight-cluster fixture
/// guarantees an inserted row's own list is probed for a
/// query at its own vector). Also asserts the stats-staleness
/// counter advanced by exactly the inserted row count.
#[pg_test]
fn am_local_insert_then_scan_finds_inserted_rows() {
    install_am_opclasses();
    let table = "am_insert_clustered";
    let dim = 24;
    let n = 6_000;
    let n_extra = 50;
    let n_clusters = 50;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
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
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 61)"
    ))
    .expect("create clustered local index");
    assert_eq!(meta_inserted_since_build(&format!("{table}_idx")), 0);

    for (i, v) in vectors[n..].iter().enumerate() {
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                VALUES
                    ({}, '{}'::VECTOR)
            "#,
            n + i + 1,
            vector_literal(v)
        ))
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
fn am_local_insert_null_vector_skipped() {
    install_am_opclasses();
    let table = "am_insert_null_vec";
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
    let vectors = deterministic_clustered_vectors(62, 500, dim, 5);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 62)"
    ))
    .expect("create clustered local index");

    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (100000, NULL)
        "#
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

/// Flat-mode insert (the honest v1 transition policy): a flat
/// index stores no per-record data, so inserted rows appear
/// in (exact) flat scans with zero index maintenance; the
/// counter still advances, and REINDEX past the threshold
/// converts to the clustered engine with the counter reset.
/// (The 2x-threshold WARNING's trigger arithmetic is
/// unit-tested in `engine::insert::tests` — warnings aren't
/// capturable from a `#[pg_test]`.)
#[pg_test]
fn am_local_insert_flat_mode_and_reindex_transition() {
    install_am_opclasses();
    let table = "am_insert_flat";
    let dim = 8;
    let threshold = 200;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(63, 500, dim, 5);
    // below threshold -> flat
    bulk_insert_vectors(table, &vectors[..100]);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = {threshold}, seed = 63)"
    ))
    .expect("create flat local index");
    let is_flat = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT get_byte(p, 30)::BIGINT
                FROM get_raw_page('{index}', 'main', 0) AS p
            "#
        ))
        .expect("is_flat query")
        .expect("not null")
    };
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    assert_eq!(
        is_flat(&format!("{table}_idx")),
        1,
        "must bootstrap flat"
    );

    // Insert rows 101..500 — grows past the threshold (and past
    // 2x = 400, where the WARNING fires); scans stay
    // exact throughout (the flat path reads the heap).
    let mut sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors[100..].iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector)",
            101 + i,
            vector_literal(v)
        ));
    }
    Spi::run(&sql).expect("bulk insert through aminsert");
    assert_eq!(
        meta_inserted_since_build(&format!("{table}_idx")),
        400,
        "each of the 400 inserts must bump the counter"
    );
    for probe in [0usize, 150, 499] {
        let exact = nearest_ids(table, &vectors[probe], 10, true);
        let approx = nearest_ids(table, &vectors[probe], 10, false);
        assert_eq!(exact, approx, "flat scans are exact at any size");
        assert_eq!(last_scan_mode(), "flat");
    }

    // The documented transition: REINDEX converts to IVF (500 >=
    // 200) and resets the counter.
    Spi::run(&format!("REINDEX INDEX {table}_idx")).expect("reindex");
    assert_eq!(
        is_flat(&format!("{table}_idx")),
        0,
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

/// Chain extension: inserts past a list page's capacity must
/// extend the chain (the two-page GenericXLog record) and
/// stay fully scannable. `n_lists = 1` and d = 8 (one 256-bit
/// code, the narrowest) pin capacity analytically: one list
/// page holds 150 records on 8KB pages (blocks of 32 records:
/// 40 + 5 x 1,024 + 150 x 20 <= 8,168), so 100 build rows + 700
/// inserts (800 records, six pages) guarantees five extensions.
#[pg_test]
fn am_local_insert_chain_extension_stays_exact() {
    install_am_opclasses();
    let table = "am_insert_chain";
    let dim = 8;
    let n_build = 100;
    let n_insert = 700;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(
        64,
        n_build + n_insert,
        dim,
        4,
    );
    bulk_insert_vectors(table, &vectors[..n_build]);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10, seed = 64, n_lists = 1)"
    ))
    .expect("create 1-list local index");

    let blocks = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            "SELECT pg_relation_size('{index}') / 8192"
        ))
        .expect("size query")
        .expect("not null")
    };
    // metapage + 1 directory page + 1 list page.
    assert_eq!(
        blocks(&format!("{table}_idx")),
        3,
        "pre-insert block count"
    );

    let mut sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors[n_build..].iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector)",
            n_build + 1 + i,
            vector_literal(v)
        ));
    }
    Spi::run(&sql).expect("bulk insert through aminsert");
    assert_eq!(
        blocks(&format!("{table}_idx")),
        8,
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
fn am_local_insert_filtered_v3_pages() {
    install_am_opclasses();
    let table = "am_insert_filtered";
    let dim = 16;
    let n = 4_000;
    let n_tenants = 50; // 2% each
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant INTEGER
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(65, n + 3, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 65)"
    ))
    .expect("create filtered local index");

    // Three inserts: tenant 7, tenant 8, and a NULL tenant.
    for (offset, tenant_sql) in [(0usize, "7"), (1, "8"), (2, "NULL")]
    {
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding, tenant)
                VALUES
                    ({}, '{}'::VECTOR, {})
            "#,
            n + 1 + offset,
            vector_literal(&vectors[n + offset]),
            tenant_sql
        ))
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
        Spi::run(&format!("SET cubelet.force_scan_mode = '{force}'"))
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
fn am_local_insert_then_vacuum_sweep_interop() {
    install_am_opclasses();
    let table = "am_insert_vacuum";
    let dim = 16;
    let n = 3_000;
    let n_extra = 40;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(66, n + n_extra, dim, 30);
    bulk_insert_vectors(table, &vectors[..n]);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 66)"
    ))
    .expect("create clustered local index");
    for (i, v) in vectors[n..].iter().enumerate() {
        Spi::run(&format!(
            r#"
                INSERT INTO {table} (id, embedding)
                VALUES
                    ({}, '{}'::VECTOR)
            "#,
            n + i + 1,
            vector_literal(v)
        ))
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

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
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
fn am_local_insert_staleness_biases_mode_selection_toward_l() {
    install_am_opclasses();
    let table = "am_insert_staleness";
    let dim = 8;
    let n = 3_000;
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
    // Tenant 0: exactly 120 rows = 4% of 3000 (> the 3% threshold
    // set below -> mode H); everyone else spread over
    // tenants 1..=28.
    let vectors =
        deterministic_clustered_vectors(67, n + 1_500, dim, 30);
    bulk_insert_vectors_with_tenant(table, &vectors[..n], |i| {
        if i < 120 {
            0
        } else {
            1 + (i % 28)
        }
        .to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 67)"
    ))
    .expect("create filtered local index");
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
    let mut sql = format!(
        "INSERT INTO {table} (id, embedding, tenant) VALUES "
    );
    for (i, v) in vectors[n..].iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector, {})",
            n + 1 + i,
            vector_literal(v),
            1 + (i % 28)
        ));
    }
    Spi::run(&sql).expect("bulk insert through aminsert");

    let _ =
        filtered_nearest_ids(table, "tenant = 0", query, 10, false);
    assert_eq!(
        last_scan_mode(),
        "l",
        "uncounted inserts must dilute the estimate below the \
         threshold (toward mode L)"
    );
}

/// Empty-list handling, both halves: (1) `ivf_scan` filters empty
/// lists BEFORE `take(nprobe)`, so a probe slot is never wasted
/// on a list with no records — pre-fix, an empty list whose
/// centroid ranked strictly first would eat the whole budget at
/// nprobe=1 and return NOTHING; (2) `aminsert_local` redirects an
/// insert whose nearest centroid heads an empty list to the
/// nearest NON-empty list, and the redirected record is findable.
/// The empty-list state is synthesized via
/// `build::test_overwrite_directory_entry` (directory surgery):
/// k-means only leaves a centroid memberless on
/// degenerate/tie-heavy inputs, and ties rank the non-empty twin
/// first — no black-box fixture makes the empty entry STRICTLY
/// nearest deterministically. The surgery orphans entry 1's
/// former records, so every assertion below queries near the
/// synthetic centroid only.
#[pg_test]
fn am_local_empty_list_never_wastes_probe_slots_and_redirects_inserts()
 {
    install_am_opclasses();
    let table = "am_empty_list";
    let dim = 8;
    let n = 400;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(68, n, dim, 2);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 68, n_lists = 2)"
    ))
    .expect("create 2-list local index");

    // Surgery: entry 1 becomes an EMPTY list whose centroid sits
    // at a far-off point Q no real data is near —
    // strictly nearest for any query at Q.
    let q = vec![100.0f32; dim];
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
    // entry ranks strictly first for a query at Q —
    // pre-fix this returned zero rows.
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
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            VALUES
                (9001, '{}'::VECTOR)
        "#,
        vector_literal(&q)
    ))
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
