// List splits in VACUUM's cleanup (`engine::split`).

/// `table(id, embedding VECTOR(dim))` with an index of `built` rows
/// of `vectors`, then the rest inserted: the lists the build sized
/// for `built` rows hold them all.
fn split_fixture(
    table: &str,
    vectors: &[Vec<f32>],
    built: usize,
) -> pg_sys::Oid {
    Spi::run(&format_sql(
        "CREATE TABLE %I (id BIGINT PRIMARY KEY, embedding \
         VECTOR(%L))",
        &[&table, &vectors[0].len()],
    ))
    .expect("create table");
    insert_more_vectors(table, vectors, 0, built);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 7)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create index");
    insert_more_vectors(table, vectors, built, vectors.len());

    Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid")
}

/// Every TID the lists hold, with repeats.
fn split_listed_tids(oid: pg_sys::Oid) -> Vec<String> {
    let open = open_index_oid(oid);
    let meta = crate::engine::metapage::read(open.index());

    crate::engine::vacuum::debug_list_pages(open.index(), &meta)
        .into_iter()
        .flat_map(|(_, _, _, _, tids)| tids)
        .collect()
}

/// The share of `queries`' exact ten nearest the index returns.
fn split_recall(
    table: &str,
    vectors: &[Vec<f32>],
    queries: impl Iterator<Item = usize>,
) -> f64 {
    let (mut hit, mut all) = (0, 0);
    for q in queries {
        let exact = nearest_ids(table, &vectors[q], 10, true);
        let found = nearest_ids(table, &vectors[q], 10, false);
        hit += exact.iter().filter(|id| found.contains(id)).count();
        all += exact.len();
    }

    hit as f64 / all as f64
}

#[pg_test]
fn vacuum_splits_grown_lists_and_keeps_every_row_once() {
    install_am_opclasses();
    let table = "split_grown";
    let vectors = deterministic_clustered_vectors(3, 4_000, 8, 40);
    let oid = split_fixture(table, &vectors, 500);
    let before = index_meta(&format!("{table}_idx"));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    let after = index_meta(&format!("{table}_idx"));
    assert!(done.splits > 0, "{done:?}");
    assert_eq!(
        after.n_lists,
        before.n_lists + done.splits,
        "a split adds one list"
    );
    assert_eq!(after.built_lists, before.n_lists);
    assert_ne!(after.generation, before.generation);
    assert!(!after.split_interrupted);
    assert_ne!(after.recycle_xid, 0, "the retired chains wait");
    let tids = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        tids.iter().collect();
    assert_eq!(tids.len(), vectors.len(), "every row once");
    assert_eq!(unique.len(), tids.len(), "no row twice");
    // Each list near the size a fresh build would give it.
    let bound = crate::engine::split::split_bound(
        vectors.len() as u64,
        before.total_vectors,
        before.n_lists,
    )
    .unwrap();
    let open = open_index_oid(oid);
    let pages =
        crate::engine::vacuum::debug_list_pages(open.index(), &after);
    drop(open);
    let mut per_list = std::collections::HashMap::new();
    for (list, _, _, n, _) in pages {
        *per_list.entry(list).or_insert(0) += n;
    }
    assert!(
        per_list.values().all(|&n| f64::from(n) <= bound),
        "a list over {bound}: {per_list:?}"
    );
    let recall =
        split_recall(table, &vectors, (0..4_000).step_by(97));
    assert!(recall >= 0.9, "recall@10 {recall}");

    // Nothing left to split: a second cleanup changes nothing.
    let again = crate::am::test_vacuum_cleanup(oid, false);
    assert_eq!(again.splits, 0, "{again:?}");
}

#[pg_test]
fn rows_inserted_after_a_split_are_found() {
    install_am_opclasses();
    let table = "split_then_insert";
    let vectors = deterministic_clustered_vectors(5, 3_000, 8, 30);
    let oid = split_fixture(table, &vectors[..2_000], 400);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);

    insert_more_vectors(table, &vectors, 2_000, 3_000);

    assert_eq!(split_listed_tids(oid).len(), 3_000);
    for id in (2_001..=3_000).step_by(50) {
        let v = &vectors[id - 1];
        assert_eq!(
            nearest_ids(table, v, 1, false),
            vec![id as i64],
            "row {id} finds itself"
        );
    }
}

/// The pages of the chains a split retired are written free once no
/// snapshot can read them, and inserts take them before extending.
#[pg_test]
fn retired_pages_are_freed_and_reused() {
    install_am_opclasses();
    let table = "split_reuse";
    let vectors = deterministic_clustered_vectors(9, 6_000, 8, 40);
    let oid = split_fixture(table, &vectors[..4_000], 500);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);

    let done = crate::am::test_vacuum_cleanup(oid, true);
    assert!(done.freed > 0, "{done:?}");
    assert_eq!(
        index_meta(&format!("{table}_idx")).recycle_xid,
        0,
        "the stamp is cleared"
    );
    let blocks = || {
        Spi::get_one_with_args::<i64>(
            "SELECT pg_relation_size($1::REGCLASS) / \
             current_setting('block_size')::BIGINT",
            &[format!("{table}_idx").into()],
        )
        .unwrap()
        .unwrap()
    };
    let size = blocks();

    insert_more_vectors(table, &vectors, 4_000, 4_400);

    assert_eq!(blocks(), size, "the inserts took freed pages");
    assert_eq!(split_listed_tids(oid).len(), 4_400);
    let recall =
        split_recall(table, &vectors, (0..4_400).step_by(89));
    assert!(recall >= 0.9, "recall@10 {recall}");
}

/// An insert passes over a sealed list, and a scan returns a row two
/// lists hold once.
#[pg_test]
fn a_sealed_list_takes_no_insert_and_a_copy_is_returned_once() {
    install_am_opclasses();
    let table = "split_sealed";
    let vectors = deterministic_clustered_vectors(11, 1_000, 8, 10);
    let oid = split_fixture(table, &vectors, 1_000);
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let directory =
        crate::engine::scan::cached_directory(index, &meta);
    let probe = &vectors[0];
    let home = (0..directory.n_entries())
        .min_by(|&a, &b| {
            let d = |i| {
                crate::engine::metric::exact_key(
                    crate::engine::metric::Metric::L2,
                    probe,
                    directory.centroid(i),
                )
            };
            d(a).total_cmp(&d(b))
        })
        .unwrap();
    crate::engine::split::test_seal(index, &meta, home, true);
    drop(open);

    // A copy of row 1 in its home list, inserted while it is sealed.
    Spi::run(&format_sql(
        "INSERT INTO %I VALUES (1001, %L)",
        &[&table, &vector_literal(probe)],
    ))
    .expect("insert near the sealed list");
    let open = open_index_oid(oid);
    let tail = crate::engine::split::test_tail_tids(
        open.index(),
        &meta,
        home,
    );
    drop(open);
    let ctid = Spi::get_one::<String>(&format_sql(
        "SELECT ctid::TEXT FROM %I WHERE id = 1001",
        &[&table],
    ))
    .unwrap()
    .unwrap();
    assert!(!tail.contains(&ctid), "the sealed list took the row");
    let mut two = nearest_ids(table, probe, 2, false);
    two.sort_unstable();
    assert_eq!(two, vec![1, 1001]);

    // Row 1001's record copied into its home list too, as a split
    // does before its publish: the scan returns it once.
    let open = open_index_oid(oid);
    crate::engine::split::test_seal(open.index(), &meta, home, false);
    crate::engine::split::test_copy_into(
        open.index(),
        &meta,
        home,
        &ctid,
        probe,
    );
    crate::engine::split::test_seal(open.index(), &meta, home, true);
    drop(open);
    let found = nearest_ids(table, probe, 5, false);
    assert_eq!(
        found.iter().filter(|&&id| id == 1001).count(),
        1,
        "{found:?}"
    );

    // VACUUM after an interrupted split: the copy and the seal go.
    let open = open_index_oid(oid);
    crate::engine::split::test_mark_interrupted(open.index());
    drop(open);
    crate::am::test_vacuum_cleanup(oid, false);
    let tids = split_listed_tids(oid);
    assert_eq!(tids.len(), 1_001, "the second copy is dropped");
    let meta = index_meta(&format!("{table}_idx"));
    assert!(!meta.split_interrupted);
    let open = open_index_oid(oid);
    // Too small to split: unsealed, so it takes inserts again.
    let unsealed = crate::engine::split::test_tail_tids(
        open.index(),
        &meta,
        home,
    );
    drop(open);
    assert!(!unsealed.is_empty());
}
