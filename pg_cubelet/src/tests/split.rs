// List splits in VACUUM's cleanup (`engine::split`).

/// A split fixture: `table(id, embedding VECTOR(dim)[, tenant
/// BIGINT])` indexed with `opclass` once `built` rows of `vectors`
/// are in, then the rest inserted, so the lists the build sized for
/// `built` rows hold them all. `tenant` gives row `i`'s filter value.
struct SplitCase<'a> {
    table: &'a str,
    opclass: &'a str,
    built: usize,
    tenant: Option<fn(usize) -> Option<i64>>,
    options: &'a str,
}

impl SplitCase<'_> {
    fn new(table: &str) -> SplitCase<'_> {
        SplitCase {
            table,
            opclass: "vector_l2_ops",
            built: 500,
            tenant: None,
            options: "small_n_threshold = 100, seed = 7",
        }
    }

    fn index(&self) -> String {
        format!("{}_idx", self.table)
    }

    /// Creates, loads and indexes the table; returns the index oid.
    fn build(
        &self,
        vectors: &[Vec<f32>],
    ) -> pg_sys::Oid {
        let column = if self.tenant.is_some() {
            ", tenant BIGINT"
        } else {
            ""
        };
        // `column` is one of two literals.
        Spi::run(&format_sql(
            "CREATE TABLE %I (id BIGINT PRIMARY KEY, embedding \
             VECTOR(%L)%s)",
            &[&self.table, &vectors[0].len(), &column],
        ))
        .expect("create table");
        self.insert(vectors, 0, self.built);
        let key = if self.tenant.is_some() {
            ", tenant"
        } else {
            ""
        };
        // `self.opclass` and `key` are literals; the options too.
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding %s%s) \
             WITH (%s)",
            &[
                &self.index(),
                &self.table,
                &self.opclass,
                &key,
                &self.options,
            ],
        ))
        .expect("create index");
        self.insert(vectors, self.built, vectors.len());

        split_oid(&self.index())
    }

    /// Rows `from..to` of `vectors`, ids from `from + 1`.
    fn insert(
        &self,
        vectors: &[Vec<f32>],
        from: usize,
        to: usize,
    ) {
        let Some(tenant) = self.tenant else {
            insert_more_vectors(self.table, vectors, from, to);

            return;
        };
        let ids: Vec<i64> = (from as i64 + 1..=to as i64).collect();
        let literals: Vec<String> = vectors[from..to]
            .iter()
            .map(|v| vector_literal(v))
            .collect();
        let tenants: Vec<Option<i64>> =
            (from..to).map(tenant).collect();
        Spi::run_with_args(
            &format_sql(
                r#"
                    INSERT INTO %I (id, embedding, tenant)
                    SELECT
                        u.id,
                        u.v::VECTOR,
                        u.t
                    FROM UNNEST(
                        $1::BIGINT[],
                        $2::TEXT[],
                        $3::BIGINT[]
                    ) AS u(id, v, t)
                "#,
                &[&self.table],
            ),
            &[ids.into(), literals.into(), tenants.into()],
        )
        .expect("insert rows with tenants");
    }
}

fn split_oid(index: &str) -> pg_sys::Oid {
    Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[index.into()],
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

/// The split state, read past the cache.
fn split_state(
    oid: pg_sys::Oid
) -> crate::engine::metapage::SplitState {
    let open = open_index_oid(oid);

    crate::engine::metapage::read_split_state(open.index())
}

/// Through the index, or (`exact`) a seqscan.
fn split_path(exact: bool) {
    let (seqscan, am) = if exact {
        ("on", "off")
    } else {
        ("off", "on")
    };
    Spi::run(&format_sql(
        "SET enable_seqscan = %L; SET cubelet.am_enabled = %L",
        &[&seqscan, &am],
    ))
    .expect("choose the path");
}

/// The ids of `table`'s `k` nearest rows to `query` by `op`, through
/// the index or (`exact`) a seqscan.
fn split_nearest(
    table: &str,
    op: &str,
    query: &[f32],
    k: usize,
    exact: bool,
) -> Vec<i64> {
    split_path(exact);
    // `op` is one of the opclasses' operators, a literal.
    let sql = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding %s $1::VECTOR
            LIMIT $2
        "#,
        &[&table, &op],
    );
    let ids = Spi::connect(|client| {
        client
            .select(
                &sql,
                None,
                &[vector_literal(query).into(), (k as i64).into()],
            )
            .expect("nearest query")
            .map(|row| row.get::<i64>(1).unwrap().unwrap())
            .collect()
    });
    split_path(false);
    Spi::run("SET enable_seqscan = on").expect("restore seqscan");

    ids
}

/// The share of `queries`' exact ten nearest by `op` the index
/// returns.
fn split_recall(
    table: &str,
    op: &str,
    vectors: &[Vec<f32>],
    queries: impl Iterator<Item = usize>,
) -> f64 {
    let (mut hit, mut all) = (0, 0);
    for q in queries {
        let exact = split_nearest(table, op, &vectors[q], 10, true);
        let found = split_nearest(table, op, &vectors[q], 10, false);
        hit += exact.iter().filter(|id| found.contains(id)).count();
        all += exact.len();
    }

    hit as f64 / all as f64
}

/// The rows of the longest list.
fn split_longest(oid: pg_sys::Oid) -> usize {
    let mut longest = 0;
    split_with(oid, |index, meta| {
        let mut rows = std::collections::HashMap::new();
        for (list, _, _, n, _) in
            crate::engine::vacuum::debug_list_pages(index, meta)
        {
            *rows.entry(list).or_insert(0) += n as usize;
        }
        longest = rows.into_values().max().unwrap_or(0);
    });

    longest
}

/// Splits, then checks every row is listed (twice at most until the
/// copies go), every list within the bound, recall, and that a
/// cleanup past the stamp leaves each row once. Returns the split's
/// outcome.
fn split_and_check(
    case: &SplitCase<'_>,
    op: &str,
    vectors: &[Vec<f32>],
) -> crate::engine::split::Outcome {
    let oid = case.build(vectors);
    let before = index_meta(&case.index());

    let done = crate::am::test_vacuum_cleanup(oid, false);
    let first = split_longest(oid);
    // A split's rows can grow a neighbour in the last round: the
    // next VACUUMs split it.
    let mut splits = done.splits;
    let settled = (0..3).any(|_| {
        let more = crate::am::test_vacuum_cleanup(oid, false).splits;
        splits += more;
        more == 0
    });
    assert!(settled, "still splitting after four VACUUMs");

    let after = index_meta(&case.index());
    assert!(done.splits > 0, "{done:?}");
    assert_eq!(after.n_lists, before.n_lists + splits);
    assert_eq!(after.built_lists, before.n_lists);
    assert_ne!(after.generation, before.generation);
    let state = split_state(oid);
    assert!(!state.interrupted);
    let waiting = state.waiting.expect("the retired chains wait");
    assert_eq!(
        waiting.copies,
        crate::engine::metapage::Copies::From(before.next_chain_id),
        "the first new chain of the VACUUM"
    );
    assert!(split_touched(oid) > 0, "neighbours marked");
    let tids = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        tids.iter().collect();
    assert_eq!(unique.len(), vectors.len(), "every row listed");
    let bound = crate::engine::split::split_bound(
        vectors.len() as u64,
        before.total_vectors,
        before.n_lists,
    )
    .unwrap();
    let (last, bound) = (split_longest(oid) as f64, bound.ceil());
    assert!(first as f64 <= 1.5 * bound, "{first} rows, {bound}");
    assert!(last <= bound, "a list of {last} rows over {bound}");
    if before.calibrated() {
        assert!(after.default_nprobe() >= before.default_nprobe());
    }
    let n = vectors.len();
    let recall =
        split_recall(case.table, op, vectors, (0..n).step_by(97));
    assert!(recall >= 0.9, "{}: recall@10 {recall}", case.opclass);

    // Past the stamp: the second copies go, and retired pages free.
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert_eq!(past.deduped as usize, tids.len() - unique.len());
    assert!(past.freed > 0, "{past:?}");
    let cleaned = split_state(oid);
    assert_eq!(cleaned.waiting, None);
    assert_eq!(cleaned.sweeps, state.sweeps + 1, "one cleanup");
    assert_eq!(split_touched(oid), 0, "the marks cleared");
    assert_eq!(split_listed_tids(oid).len(), vectors.len());

    done
}

#[pg_test]
fn vacuum_splits_grown_lists_and_keeps_every_row_once() {
    install_am_opclasses();
    // Overlapping clusters: rows sit between lists to move.
    let vectors = gaussian_mixture(3, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_grown");

    let done = split_and_check(&case, "<->", &vectors);

    assert!(done.moved > 0, "rows moved between lists: {done:?}");
    let again = crate::am::test_vacuum_cleanup(
        split_oid(&case.index()),
        false,
    );
    assert_eq!(again.splits, 0, "nothing left to split: {again:?}");
}

/// Cosine (vectors scaled apart, so unit ones differ from them) and
/// inner product (not unit) split as L2 does.
#[pg_test]
fn cosine_and_inner_product_indexes_split() {
    install_am_opclasses();
    let vectors: Vec<Vec<f32>> =
        deterministic_clustered_vectors(13, 4_000, 8, 40)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                let scale = 1.0 + (i % 7) as f32;
                v.into_iter().map(|x| x * scale).collect()
            })
            .collect();
    for (table, opclass, op) in [
        ("split_cosine", "vector_cosine_ops", "<=>"),
        ("split_ip", "vector_ip_ops", "<#>"),
    ] {
        let case = SplitCase {
            opclass,
            ..SplitCase::new(table)
        };
        split_and_check(&case, op, &vectors);
    }
}

/// A split keeps each row's filter value: mode L, exact, returns the
/// exact answer for a value and never a NULL row.
#[pg_test]
fn a_filtered_index_keeps_its_filter_values_through_a_split() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(17, 4_000, 8, 40);
    let case = SplitCase {
        tenant: Some(|i| (i % 9 != 0).then_some((i % 5) as i64)),
        ..SplitCase::new("split_filtered")
    };
    split_and_check(&case, "<->", &vectors);

    Spi::run("SET cubelet.force_scan_mode = 'l'").expect("mode L");
    let sql = format_sql(
        r#"
            SELECT array_agg(id ORDER BY id)
            FROM (
                SELECT id
                FROM %I
                WHERE
                    tenant = $1
                ORDER BY embedding <-> $2::VECTOR
                LIMIT 10
            ) AS t
        "#,
        &[&case.table],
    );
    for (tenant, q) in [(0i64, 11usize), (3, 1_207), (4, 3_333)] {
        let run = |exact: bool| {
            split_path(exact);
            Spi::get_one_with_args::<Vec<i64>>(
                &sql,
                &[tenant.into(), vector_literal(&vectors[q]).into()],
            )
            .unwrap()
            .unwrap()
        };
        assert_eq!(run(false), run(true), "tenant {tenant}");
    }
    split_path(false);
    Spi::run(
        "RESET cubelet.force_scan_mode; SET enable_seqscan = on",
    )
    .unwrap();
}

/// At 960 dimensions a directory page holds two entries: splits
/// append directory pages and replace entries on earlier ones, every
/// way a publish writes the directory.
#[pg_test]
fn splits_grow_a_directory_of_two_entries_a_page() {
    install_am_opclasses();
    assert_eq!(crate::engine::pages::dir_entries_per_page(960), 2);
    let vectors = deterministic_clustered_vectors(19, 1_600, 960, 16);
    let case = SplitCase {
        built: 200,
        ..SplitCase::new("split_wide")
    };

    let done = split_and_check(&case, "<->", &vectors);

    assert!(done.splits >= 4, "{done:?}");
}

#[pg_test]
fn rows_inserted_after_a_split_are_found() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(5, 3_000, 8, 30);
    let case = SplitCase {
        built: 400,
        ..SplitCase::new("split_then_insert")
    };
    let oid = case.build(&vectors[..2_000]);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);

    case.insert(&vectors, 2_000, 3_000);

    let listed: std::collections::HashSet<String> =
        split_listed_tids(oid).into_iter().collect();
    assert_eq!(listed.len(), 3_000);
    for id in (2_001..=3_000).step_by(50) {
        let v = &vectors[id - 1];
        assert_eq!(
            split_nearest(case.table, "<->", v, 1, false),
            vec![id as i64],
            "row {id} finds itself"
        );
    }
}

/// The pages a split retired are reused by inserts once freed.
#[pg_test]
fn retired_pages_are_freed_and_reused() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(9, 6_000, 8, 40);
    let case = SplitCase::new("split_reuse");
    let oid = case.build(&vectors[..4_000]);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);
    let done = crate::am::test_vacuum_cleanup(oid, true);
    assert!(done.freed > 0, "{done:?}");
    let blocks = || {
        Spi::get_one_with_args::<i64>(
            "SELECT pg_relation_size($1::REGCLASS) / \
             current_setting('block_size')::BIGINT",
            &[case.index().into()],
        )
        .unwrap()
        .unwrap()
    };
    let size = blocks();

    case.insert(&vectors, 4_000, 4_400);

    assert_eq!(blocks(), size, "the inserts took freed pages");
    assert_eq!(split_listed_tids(oid).len(), 4_400);
    let recall = split_recall(
        case.table,
        "<->",
        &vectors,
        (0..4_400).step_by(89),
    );
    assert!(recall >= 0.9, "recall@10 {recall}");
}

/// The entry nearest `probe`.
fn split_home(
    oid: pg_sys::Oid,
    probe: &[f32],
) -> usize {
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let directory =
        crate::engine::scan::cached_directory(index, &meta);
    let d = |i: usize| {
        crate::engine::metric::exact_key(
            crate::engine::metric::Metric::L2,
            probe,
            directory.centroid(i),
        )
    };

    (0..directory.n_entries())
        .min_by(|&a, &b| d(a).total_cmp(&d(b)))
        .unwrap()
}

/// Runs `f` on index `oid` and its metapage.
fn split_with(
    oid: pg_sys::Oid,
    f: impl FnOnce(
        crate::engine::buffer::Index,
        &crate::engine::metapage::MetaPage,
    ),
) {
    let open = open_index_oid(oid);
    let meta = crate::engine::metapage::read(open.index());
    f(open.index(), &meta);
}

/// An insert passes over a sealed list, a scan returns a row two
/// lists hold once, and after an interrupted split the copy goes
/// only once the stamp is past every snapshot.
#[pg_test]
fn a_sealed_list_takes_no_insert_and_a_copy_is_returned_once() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(11, 1_000, 8, 10);
    let case = SplitCase {
        built: 1_000,
        ..SplitCase::new("split_sealed")
    };
    let oid = case.build(&vectors);
    let probe = &vectors[0];
    let home = split_home(oid, probe);
    split_with(oid, |index, meta| {
        crate::engine::split::test_seal(index, meta, home, true)
    });

    Spi::run(&format_sql(
        "INSERT INTO %I VALUES (1001, %L)",
        &[&case.table, &vector_literal(probe)],
    ))
    .expect("insert near the sealed list");

    let ctid = Spi::get_one::<String>(&format_sql(
        "SELECT ctid::TEXT FROM %I WHERE id = 1001",
        &[&case.table],
    ))
    .unwrap()
    .unwrap();
    let mut tail = Vec::new();
    split_with(oid, |index, meta| {
        tail = crate::engine::split::test_tail_tids(index, meta, home)
    });
    assert!(!tail.contains(&ctid), "the sealed list took the row");
    let mut two = split_nearest(case.table, "<->", probe, 2, false);
    two.sort_unstable();
    assert_eq!(two, vec![1, 1001]);

    // Row 1001's record copied into its home list too, as a split
    // does: the scan returns it once.
    split_with(oid, |index, meta| {
        crate::engine::split::test_seal(index, meta, home, false);
        crate::engine::split::test_copy_into(
            index, meta, home, &ctid, probe,
        );
        crate::engine::split::test_seal(index, meta, home, true);
    });
    let found = split_nearest(case.table, "<->", probe, 5, false);
    assert_eq!(
        found.iter().filter(|&&id| id == 1001).count(),
        1,
        "{found:?}"
    );

    // An interrupted split: stamped, unsealed, the copy kept while a
    // snapshot could need it, then dropped.
    split_with(oid, |index, _| {
        crate::engine::split::test_mark_interrupted(index)
    });
    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.repaired, "{done:?}");
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert_eq!(
        state.waiting.map(|w| w.copies),
        Some(crate::engine::metapage::Copies::All)
    );
    let listed = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        listed.iter().collect();
    assert_eq!(unique.len(), 1_001);
    assert!(listed.len() > unique.len(), "the copy waits");
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert_eq!(past.deduped as usize, listed.len() - unique.len());
    assert_eq!(split_listed_tids(oid).len(), 1_001);
    // Split or unsealed: the home list takes inserts again.
    let home = split_home(oid, probe);
    Spi::run(&format_sql(
        "INSERT INTO %I VALUES (1002, %L)",
        &[&case.table, &vector_literal(probe)],
    ))
    .expect("insert near the unsealed list");
    let ctid = Spi::get_one::<String>(&format_sql(
        "SELECT ctid::TEXT FROM %I WHERE id = 1002",
        &[&case.table],
    ))
    .unwrap()
    .unwrap();
    split_with(oid, |index, meta| {
        tail = crate::engine::split::test_tail_tids(index, meta, home)
    });
    assert!(tail.contains(&ctid), "the list takes rows again");
}

/// With every list sealed an insert has nowhere to go: a retryable
/// 55P03, not a corrupt index.
#[pg_test]
fn an_insert_with_every_list_sealed_is_told_to_retry() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(23, 600, 8, 2);
    let case = SplitCase {
        built: 600,
        options: "n_lists = 2, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_all_sealed")
    };
    let oid = case.build(&vectors);
    split_with(oid, |index, meta| {
        for entry in 0..2 {
            crate::engine::split::test_seal(index, meta, entry, true);
        }
    });
    let insert = format_sql(
        "INSERT INTO %I VALUES (601, $1::VECTOR)",
        &[&case.table],
    );

    let error = error_of(|| {
        Spi::run_with_args(
            &insert,
            &[vector_literal(&vectors[0]).into()],
        )
        .expect("an ERROR, not an SpiError");
    });

    assert_sql_error(&error, "55P03", &["sealed for a split"]);
    assert_sql_hint(&error, "retry the statement");
}

/// A directory entry whose chain id its pages do not carry, with no
/// split since: a corrupt index to a scan and an insert alike.
#[pg_test]
fn a_chain_id_the_pages_do_not_carry_is_a_corrupt_index() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(29, 1_000, 8, 10);
    let case = SplitCase {
        built: 1_000,
        ..SplitCase::new("split_bad_chain")
    };
    let oid = case.build(&vectors);
    let probe = vector_literal(&vectors[0]);
    let home = split_home(oid, &vectors[0]);
    split_with(oid, |index, meta| {
        crate::engine::split::test_set_entry_chain_id(
            index, meta, home, 999_999,
        )
    });
    let scan = format_sql(
        "SELECT id FROM %I ORDER BY embedding <-> $1::VECTOR LIMIT 3",
        &[&case.table],
    );
    let insert = format_sql(
        "INSERT INTO %I VALUES (1001, $1::VECTOR)",
        &[&case.table],
    );

    Spi::run("SET enable_seqscan = off").unwrap();
    let scanned = error_of(|| {
        Spi::run_with_args(&scan, &[probe.as_str().into()])
            .expect("an ERROR, not an SpiError");
    });
    Spi::run("SET enable_seqscan = on").unwrap();
    let inserted = error_of(|| {
        Spi::run_with_args(&insert, &[probe.as_str().into()])
            .expect("an ERROR, not an SpiError");
    });

    assert_sql_error(&scanned, "XX002", &["999999"]);
    assert_sql_error(&inserted, "XX002", &["another chain id"]);
}

/// Heads of `oid` marked touched.
fn split_touched(oid: pg_sys::Oid) -> usize {
    let mut touched = 0;
    split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        touched = (0..directory.n_entries())
            .filter(|&e| {
                directory.list_head(e)
                    != crate::engine::metapage::INVALID_BLOCK
                    && crate::engine::split::test_head(index, meta, e)
                        .0
            })
            .count();
    });

    touched
}

/// The entry with the most rows.
fn split_largest(oid: pg_sys::Oid) -> usize {
    let mut largest = (0, 0);
    split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        for entry in 0..directory.n_entries() {
            let rows = crate::engine::split::test_tail_tids(
                index, meta, entry,
            )
            .len();
            if rows > largest.1 {
                largest = (entry, rows);
            }
        }
    });

    largest.0
}

/// An error in one list's split, once it sent rows to neighbours,
/// stops that split alone: the others go on; the failed list is
/// unsealed (it takes inserts), marked with its rows so it waits to
/// grow, and its copies are dropped past the stamp.
#[pg_test]
fn an_error_in_one_split_leaves_the_others_to_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(31, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_one_fails");
    let oid = case.build(&vectors);
    let failing = split_largest(oid);
    crate::engine::split::TEST_FAIL_SPLIT.set(Some(failing));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_eq!(done.failed.len(), 1, "{done:?}");
    assert_eq!(done.failed[0].0, failing);
    assert!(done.failed[0].1.message.contains("a test failed"));
    assert!(done.splits > 0, "the others split: {done:?}");
    assert!(done.repaired);
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.waiting.is_some());
    let mut tried = 0;
    split_with(oid, |index, meta| {
        tried =
            crate::engine::split::test_head(index, meta, failing).1;
    });
    assert!(tried > 0, "marked with its rows");
    // Unsealed: a row near it lands in it.
    let probe = &vectors[split_member(oid, failing)];
    Spi::run(&format_sql(
        "INSERT INTO %I VALUES (99999, %L)",
        &[&case.table, &vector_literal(probe)],
    ))
    .expect("insert near the failed list");
    let ctid = Spi::get_one::<String>(&format_sql(
        "SELECT ctid::TEXT FROM %I WHERE id = 99999",
        &[&case.table],
    ))
    .unwrap()
    .unwrap();
    let mut tail = Vec::new();
    split_with(oid, |index, meta| {
        tail =
            crate::engine::split::test_tail_tids(index, meta, failing)
    });
    assert!(tail.contains(&ctid), "the failed list takes rows");
    // Not grown: the next VACUUM does not try it again.
    let again = crate::am::test_vacuum_cleanup(oid, false);
    assert!(again.failed.is_empty(), "{again:?}");
    assert!(again.unsplit.waiting >= 1, "{again:?}");
    // Past the stamp every copy goes.
    crate::am::test_vacuum_cleanup(oid, true);
    let listed = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        listed.iter().collect();
    assert_eq!(unique.len(), vectors.len() + 1);
    assert_eq!(listed.len(), unique.len(), "no row listed twice");
}

/// The id of a row entry `entry` holds, less one: its vector's index.
fn split_member(
    oid: pg_sys::Oid,
    entry: usize,
) -> usize {
    let mut ctid = String::new();
    split_with(oid, |index, meta| {
        ctid =
            crate::engine::split::test_tail_tids(index, meta, entry)
                .swap_remove(0)
    });
    let index_name = Spi::get_one_with_args::<String>(
        "SELECT indrelid::REGCLASS::TEXT FROM pg_index WHERE \
         indexrelid = $1",
        &[oid.into()],
    )
    .unwrap()
    .unwrap();
    let id = Spi::get_one_with_args::<i64>(
        &format_sql(
            "SELECT id FROM %s WHERE ctid = $1::TID",
            &[&index_name],
        ),
        &[ctid.into()],
    )
    .unwrap()
    .unwrap();

    id as usize - 1
}

/// The cleanup drops all but one of a row a list holds three times.
#[pg_test]
fn the_cleanup_drops_a_row_a_list_holds_twice() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(37, 1_000, 8, 10);
    let case = SplitCase {
        built: 1_000,
        ..SplitCase::new("split_repeat")
    };
    let oid = case.build(&vectors);
    let home = split_home(oid, &vectors[0]);
    let ctid = Spi::get_one::<String>(&format_sql(
        "SELECT ctid::TEXT FROM %I WHERE id = 1",
        &[&case.table],
    ))
    .unwrap()
    .unwrap();
    split_with(oid, |index, meta| {
        for _ in 0..2 {
            crate::engine::split::test_copy_into(
                index,
                meta,
                home,
                &ctid,
                &vectors[0],
            );
        }
        crate::engine::split::test_mark_interrupted(index);
    });
    assert_eq!(split_listed_tids(oid).len(), 1_002);

    crate::am::test_vacuum_cleanup(oid, false);
    let past = crate::am::test_vacuum_cleanup(oid, true);

    assert_eq!(past.deduped, 2, "{past:?}");
    let listed = split_listed_tids(oid);
    assert_eq!(listed.len(), 1_000);
    assert_eq!(listed.iter().filter(|t| **t == ctid).count(), 1);
}

/// An insert that rewrites a tail VACUUM emptied keeps the head's
/// touched mark and `tried`: the cleanup's scope and the wait.
#[pg_test]
fn an_insert_into_an_emptied_head_keeps_its_marks() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(41, 1_000, 8, 10);
    let case = SplitCase {
        built: 1_000,
        ..SplitCase::new("split_emptied")
    };
    let oid = case.build(&vectors);
    let home = split_home(oid, &vectors[0]);
    let mut tids = Vec::new();
    split_with(oid, |index, meta| {
        tids =
            crate::engine::split::test_tail_tids(index, meta, home);
        crate::engine::split::test_mark_head(index, meta, home, 5);
    });
    assert!(tids.len() < 150, "one page: {}", tids.len());
    let dead: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = tids
        .iter()
        .map(|t| {
            let (b, o) = t
                .trim_matches(|c| c == '(' || c == ')')
                .split_once(',')
                .unwrap();
            (b.parse().unwrap(), o.parse().unwrap())
        })
        .collect();
    split_with(oid, |index, meta| {
        crate::engine::vacuum::bulk_delete(
            index,
            meta,
            crate::engine::vacuum::dead_set_predicate(dead),
        );
    });

    Spi::run(&format_sql(
        "INSERT INTO %I VALUES (5000, %L)",
        &[&case.table, &vector_literal(&vectors[0])],
    ))
    .expect("insert into the emptied list");

    let mut head = (false, 0);
    split_with(oid, |index, meta| {
        head = crate::engine::split::test_head(index, meta, home);
        assert_eq!(
            crate::engine::split::test_tail_tids(index, meta, home)
                .len(),
            1
        );
    });
    assert_eq!(head, (true, 5));
}

/// A chain written a page at a time: none for no record, one page up
/// to its capacity, the next linked from the record past it.
#[pg_test]
fn a_split_writes_chains_of_whole_pages() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(43, 400, 8, 4);
    let case = SplitCase {
        built: 400,
        ..SplitCase::new("split_writer")
    };
    let oid = case.build(&vectors);
    split_with(oid, |index, meta| {
        let full = crate::engine::pages::Geometry::new(
            meta.format,
            meta.code_bytes(),
            false,
        )
        .capacity;
        for (n, want) in [
            (0, vec![]),
            (1, vec![1]),
            (full, vec![full]),
            (full + 1, vec![full, 1]),
            (2 * full + 3, vec![full, full, 3]),
        ] {
            let pages = crate::engine::split::test_write_chain(
                index, meta, n,
            );
            assert_eq!(pages, want, "{n} records");
        }
    });
}

/// A list of more rows than `maintenance_work_mem` tracks is split
/// without its neighbours' rows, and says so.
#[pg_test]
fn a_list_past_the_memory_splits_without_its_neighbours_rows() {
    install_am_opclasses();
    let vectors = gaussian_mixture(47, 4_000, 8, 12, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 2, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_memory")
    };
    let oid = case.build(&vectors);
    Spi::run("SET maintenance_work_mem = '64kB'").unwrap();

    let done = crate::am::test_vacuum_cleanup(oid, false);
    crate::am::test_vacuum_cleanup(oid, true);

    Spi::run("RESET maintenance_work_mem").unwrap();
    assert!(done.splits > 0 && done.no_reassign > 0, "{done:?}");
    let listed = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        listed.iter().collect();
    assert_eq!(unique.len(), vectors.len());
    assert_eq!(listed.len(), unique.len(), "no row listed twice");
}

/// On a standby a scan of a directory older than a replayed cleanup
/// is cancelled (40001): where its lists lost copies, and where a
/// reused page is another chain's. On a primary neither can happen.
#[pg_test]
fn a_standby_scan_of_an_older_directory_is_cancelled() {
    install_am_opclasses();
    let vectors = gaussian_mixture(53, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_standby");
    let oid = case.build(&vectors);
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let old = crate::engine::scan::cached_directory(index, &meta);
    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.splits > 0, "{done:?}");
    crate::engine::scan::check_sweeps(index, &old);
    crate::am::test_vacuum_cleanup(oid, true);

    // A primary's cleanup waited for this directory's scans.
    crate::engine::scan::check_sweeps(index, &old);
    crate::pg::TEST_STANDBY.set(true);
    let swept = error_of(std::panic::AssertUnwindSafe(|| {
        crate::engine::scan::check_sweeps(index, &old)
    }));
    let now = crate::engine::metapage::read(index);
    let fresh = crate::engine::scan::cached_directory(index, &now);
    crate::engine::scan::check_sweeps(index, &fresh);
    let walker = crate::engine::chain::Walker::new(index);
    let geometry = walker.geometry(&meta);
    let retired = (0..old.n_entries())
        .find(|&e| old.chain(e).id != fresh.chain(e).id)
        .expect("a split list");
    let reused = error_of(std::panic::AssertUnwindSafe(|| {
        walker.chain_pages(old.chain(retired), &geometry, |_, _| ())
    }));
    crate::pg::TEST_STANDBY.set(false);

    for error in [swept, reused] {
        assert_sql_error(
            &error,
            "40001",
            &["changed under this scan"],
        );
        assert_sql_hint(&error, "hot_standby_feedback");
    }
}

/// The WARNING of a failed split keeps the error's SQLSTATE and says
/// when the list is tried again; the log line counts what was done.
#[pg_test]
fn the_report_names_the_error_and_counts_the_work() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(59, 400, 8, 4);
    let case = SplitCase {
        built: 400,
        ..SplitCase::new("split_report")
    };
    let oid = case.build(&vectors);
    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run("SELECT 1 / 0").unwrap()
    })
    .expect_err("a division by zero");
    let mut done = crate::engine::split::Outcome {
        splits: 3,
        ..Default::default()
    };
    done.unsplit.waiting = 2;
    done.failed.push((7, caught));

    let open = open_index_oid(oid);
    let ((), said) = capture_reports(|| {
        crate::am::report_maintenance(
            open.index(),
            &done,
            None,
            true,
        );
        crate::am::report_maintenance(
            open.index(),
            &Default::default(),
            None,
            true,
        );
    });
    drop(open);

    let said = format!("{said:?}");
    for part in [
        "the split of list 7 stopped",
        "SQLSTATE 22012",
        "once it has grown a quarter",
        "3 lists split",
        "2 not grown",
        "1 by an error",
    ] {
        assert!(said.contains(part), "lacks {part}: {said}");
    }
    assert_eq!(said.matches("lists split").count(), 1, "{said}");
}
