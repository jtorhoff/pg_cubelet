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
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(%L)
                    %s
                )
            "#,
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
            r#"
                CREATE INDEX %I ON %I
                USING cubelet (embedding %s %s)
                WITH (%s)
            "#,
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

/// `ctid::TEXT`'s block and offset.
fn split_tid(ctid: &str) -> (pg_sys::BlockNumber, u16) {
    let (block, offset) = ctid
        .trim_matches(|c| c == '(' || c == ')')
        .split_once(',')
        .unwrap();

    (block.parse().unwrap(), offset.parse().unwrap())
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
    split_with(oid, |index, meta| {
        crate::engine::vacuum::debug_list_pages(index, meta)
            .into_iter()
            .flat_map(|(_, _, _, _, tids)| tids)
            .collect()
    })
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
    split_path(false);
    let plan = Spi::connect(|client| {
        client
            .select(
                &format_sql(
                    r#"
                        EXPLAIN
                        SELECT id
                        FROM %I
                        ORDER BY embedding %s $1::VECTOR
                        LIMIT 10
                    "#,
                    &[&table, &op],
                ),
                None,
                &[vector_literal(&vectors[0]).into()],
            )
            .expect("explain")
            .map(|row| row.get::<String>(1).unwrap().unwrap())
            .collect::<String>()
    });
    assert!(plan.contains(&format!("{table}_idx")), "{plan}");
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
    split_with(oid, |index, meta| {
        let mut rows = std::collections::HashMap::new();
        for (list, _, _, n, _) in
            crate::engine::vacuum::debug_list_pages(index, meta)
        {
            *rows.entry(list).or_insert(0) += n as usize;
        }

        rows.into_values().max().unwrap_or(0)
    })
}

/// The rows the lists hold, each once.
fn split_rows(oid: pg_sys::Oid) -> usize {
    let tids = split_listed_tids(oid);
    let unique: std::collections::HashSet<&String> =
        tids.iter().collect();
    assert_eq!(unique.len(), tids.len(), "a row in two lists");

    tids.len()
}

/// Splits, then checks each row is in one list, a sample of them
/// encoded about the centroid the directory holds, every list within
/// the bound, the probe count, recall, and that a cleanup past the
/// stamp frees the retired pages and no row. Returns the split's
/// outcome.
fn split_and_check(
    case: &SplitCase<'_>,
    op: &str,
    vectors: &[Vec<f32>],
) -> crate::engine::split::Outcome {
    let oid = case.build(vectors);
    let before = index_meta(&case.index());

    let done = crate::am::test_vacuum_cleanup(oid, false);

    let after = index_meta(&case.index());
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.unsplit, Default::default(), "{done:?}");
    assert_eq!(after.n_lists, before.n_lists + done.splits);
    assert_eq!(after.built_lists, before.n_lists);
    assert_ne!(after.generation, before.generation);
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.recycle.is_some(), "the retired chains wait");
    assert_eq!(split_rows(oid), vectors.len(), "every row listed");
    let metric = [RQ_L2, RQ_COSINE, RQ_IP]
        .into_iter()
        .find(|metric| metric.opclass == case.opclass)
        .expect("one of the opclasses");
    rq_assert_pages_hold_reference_codes(
        &case.index(),
        case.table,
        metric,
        case.tenant.is_some(),
        100,
        &[],
    );
    let bound = crate::engine::split::split_bound(
        vectors.len() as u64,
        before.total_vectors,
        before.n_lists,
    )
    .unwrap();
    let longest = split_longest(oid);
    assert!(longest as f64 <= bound, "{longest} rows over {bound}");
    if before.calibrated() {
        assert!(after.default_nprobe() > before.default_nprobe());
    }
    let n = vectors.len();
    let recall =
        split_recall(case.table, op, vectors, (0..n).step_by(97));
    assert!(recall >= 0.9, "{}: recall@10 {recall}", case.opclass);

    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0 && past.splits == 0, "{past:?}");
    assert_eq!(split_state(oid).recycle, None);
    assert_eq!(split_rows(oid), vectors.len());

    done
}

#[pg_test]
fn vacuum_splits_grown_lists_and_keeps_every_row_once() {
    install_am_opclasses();
    let vectors = gaussian_mixture(3, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_grown");

    split_and_check(&case, "<->", &vectors);

    let meta = index_meta(&case.index());
    assert!(meta.calibrated(), "the probe count was compared");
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
    let all = deterministic_clustered_vectors(17, 4_400, 8, 40);
    let vectors = &all[..4_000];
    let case = SplitCase {
        tenant: Some(|i| (i % 9 != 0).then_some((i % 5) as i64)),
        ..SplitCase::new("split_filtered")
    };
    split_and_check(&case, "<->", vectors);

    let oid = split_oid(&case.index());
    Spi::run("SET cubelet.force_scan_mode = 'l'").expect("mode L");
    let sql = format_sql(
        r#"
            SELECT ARRAY_AGG(id ORDER BY id)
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
    let explain = format_sql("EXPLAIN %s", &[&sql]);
    let run = |tenant: i64, q: usize, exact: bool| {
        split_path(exact);
        let query = vector_literal(&vectors[q]);
        if !exact {
            let plan = Spi::connect(|client| {
                client
                    .select(
                        &explain,
                        None,
                        &[tenant.into(), query.as_str().into()],
                    )
                    .expect("explain")
                    .map(|row| row.get::<String>(1).unwrap().unwrap())
                    .collect::<String>()
            });
            assert!(plan.contains(&case.index()), "{plan}");
        }

        Spi::get_one_with_args::<Vec<i64>>(
            &sql,
            &[tenant.into(), query.into()],
        )
        .unwrap()
        .unwrap()
    };
    for (tenant, q) in [(0, 11), (3, 1_207), (4, 3_333)] {
        assert_eq!(
            run(tenant, q, false),
            run(tenant, q, true),
            "tenant {tenant}"
        );
    }
    // The mode picked by the filter statistics, whose page the reuse
    // left alone.
    Spi::run("RESET cubelet.force_scan_mode").unwrap();
    let blocks = open_index_oid(oid).index().n_blocks();
    case.insert(&all, 4_000, 4_400);
    assert_eq!(open_index_oid(oid).index().n_blocks(), blocks);
    for (tenant, q) in [(1, 21), (2, 2_222)] {
        let found = run(tenant, q, false);
        let exact = run(tenant, q, true);
        let hit = exact.iter().filter(|i| found.contains(i)).count();
        assert!(hit >= 9, "tenant {tenant}: {found:?} {exact:?}");
    }
    split_path(false);
    Spi::run(
        "RESET cubelet.force_scan_mode; SET enable_seqscan = on",
    )
    .unwrap();
}

/// At 1,408 dimensions a directory page holds two entries: splits
/// append directory pages and replace entries on earlier ones, every
/// way a publish writes the directory.
#[pg_test]
fn splits_grow_a_directory_of_two_entries_a_page() {
    install_am_opclasses();
    assert_eq!(crate::engine::pages::dir_entries_per_page(1_408), 2);
    let vectors =
        deterministic_clustered_vectors(19, 1_600, 1_408, 16);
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

    assert_eq!(split_rows(oid), 3_000);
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
    let blocks = || open_index_oid(oid).index().n_blocks();
    let size = blocks();

    case.insert(&vectors, 4_000, 4_400);

    assert_eq!(blocks(), size, "the inserts took freed pages");
    assert_eq!(split_rows(oid), 4_400);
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
fn split_with<T>(
    oid: pg_sys::Oid,
    f: impl FnOnce(
        crate::engine::buffer::Index,
        &crate::engine::metapage::MetaPage,
    ) -> T,
) -> T {
    let open = open_index_oid(oid);
    let meta = crate::engine::metapage::read(open.index());

    f(open.index(), &meta)
}

/// Inserts row `id` with `vector` and returns the entry of the list
/// that took it.
fn split_insert_one(
    case: &SplitCase<'_>,
    oid: pg_sys::Oid,
    id: i64,
    vector: &[f32],
) -> usize {
    let ctid = Spi::get_one_with_args::<String>(
        &format_sql(
            r#"
                INSERT INTO %I
                VALUES
                    ($1, $2::VECTOR)
                RETURNING ctid::TEXT
            "#,
            &[&case.table],
        ),
        &[id.into(), vector_literal(vector).into()],
    )
    .expect("insert a row")
    .unwrap();
    let entry = split_with(oid, |index, meta| {
        (0..meta.n_lists as usize).find(|&e| {
            crate::engine::split::test_tail_tids(index, meta, e)
                .contains(&ctid)
        })
    });

    entry.expect("a list took the row")
}

/// The seal a crash left, with no split published, stops no insert.
#[pg_test]
fn a_seal_with_no_split_published_takes_inserts() {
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
        crate::engine::split::test_seal(index, meta, home);
        crate::engine::split::test_mark_interrupted(index);
    });

    assert_eq!(split_insert_one(&case, oid, 1_001, probe), home);
    let mut two = split_nearest(case.table, "<->", probe, 2, false);
    two.sort_unstable();
    assert_eq!(two, vec![1, 1_001]);

    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.repaired, "{done:?}");
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert_eq!(state.recycle.is_some(), done.splits > 0, "{done:?}");
    assert_eq!(split_rows(oid), 1_001);
}

/// An insert that read the directory before a split published is
/// refused by the old chain, which no scan would read it from.
#[pg_test]
fn a_retired_chain_takes_no_insert() {
    install_am_opclasses();
    let vectors = gaussian_mixture(107, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_retired");
    let oid = case.build(&vectors);
    let largest = split_largest(oid);
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let old = crate::engine::scan::cached_directory(index, &meta)
        .chain(largest);

    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);

    let code = vec![0; meta.code_bytes()];
    let record = crate::engine::pages::ListRecord {
        code: std::borrow::Cow::Borrowed(&code),
        rnorm: 1.0,
        dot: 1.0,
        rc: 0.0,
        tid: (0, 1),
        fval: 0,
        fnull: false,
    };
    // Found from its head, or from the page an insert last ended on.
    for hint in [None, Some(old.head)] {
        let refused = crate::engine::insert::append_to_chain(
            index,
            old,
            hint,
            meta.format,
            meta.code_bytes(),
            meta.has_filter(),
            &record,
        );
        assert!(refused.is_err(), "{hint:?}");
    }
    assert_eq!(split_rows(oid), vectors.len());
}

/// A split published after an insert chose its list and before it
/// appends: the insert reads the directory again and the row goes to
/// a list of the new one, once.
#[pg_test]
fn an_insert_a_split_overtakes_is_placed_anew() {
    install_am_opclasses();
    let vectors = gaussian_mixture(139, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_overtakes");
    let oid = case.build(&vectors);
    let lists = index_meta(&case.index()).n_lists as usize;
    let largest = split_largest(oid);
    let (center, old) = split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        let center = directory.centroid(largest).to_vec();

        (center, directory.chain(largest).id)
    });
    let splits = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = splits.clone();
    crate::engine::insert::TEST_BEFORE_APPEND.set(Some(Box::new(
        move || {
            let done = crate::am::test_vacuum_cleanup(oid, false);
            assert!(done.failed.is_empty(), "{done:?}");
            seen.set(done.splits);
        },
    )));

    let counted = || {
        split_with(oid, |index, _| {
            crate::engine::metapage::read_inserted_count_fresh(index)
        })
    };
    let before = counted();

    let took = split_insert_one(&case, oid, 10_000, &center);

    assert!(splits.get() > 0);
    assert_eq!(counted(), before + 1, "one row, however often tried");
    let new = split_with(oid, |index, meta| {
        crate::engine::scan::cached_directory(index, meta)
            .chain(largest)
            .id
    });
    assert_ne!(new, old, "the chosen list was split");
    assert!(took == largest || took >= lists, "list {took}");
    assert_eq!(took, split_home(oid, &center));
    assert_eq!(split_rows(oid), vectors.len() + 1);
}

/// The centroid of list `entry`.
fn split_centroid(
    oid: pg_sys::Oid,
    entry: usize,
) -> Vec<f32> {
    split_with(oid, |index, meta| {
        crate::engine::scan::cached_directory(index, meta)
            .centroid(entry)
            .to_vec()
    })
}

/// Inserts `n` rows from id `from` on, each at the centroid of list
/// `entry`, so they go to it. Returns the centroid.
fn split_insert_into(
    table: &str,
    oid: pg_sys::Oid,
    entry: usize,
    from: i64,
    n: i64,
) -> Vec<f32> {
    let center = split_centroid(oid, entry);
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %I
                SELECT
                    g,
                    $1::VECTOR
                FROM GENERATE_SERIES($2, $3) AS g
            "#,
            &[&table],
        ),
        &[
            vector_literal(&center).into(),
            from.into(),
            (from + n - 1).into(),
        ],
    )
    .expect("insert into a list being split");

    center
}

/// Rows inserted while their list is split stay in it: each is in a
/// half, once, and a search finds it with the default pool.
#[pg_test]
fn rows_inserted_during_a_split_go_to_its_halves() {
    install_am_opclasses();
    let vectors = gaussian_mixture(109, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_catch_up");
    let oid = case.build(&vectors);
    let lists = index_meta(&case.index()).n_lists as usize;
    let largest = split_largest(oid);
    let center = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let seen = center.clone();
    // More than a page after the first round, a few after the second.
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            if entry != largest || !seen.borrow().is_empty() {
                if entry == largest && round == 1 {
                    split_insert_into(
                        "split_catch_up",
                        oid,
                        entry,
                        10_200,
                        3,
                    );
                }

                return;
            }
            *seen.borrow_mut() = split_insert_into(
                "split_catch_up",
                oid,
                entry,
                10_000,
                200,
            );
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.dead, 0, "{done:?}");
    assert_eq!(split_rows(oid), vectors.len() + 203);
    let late = Spi::get_one::<Vec<String>>(
        r#"
            SELECT ARRAY_AGG(ctid::TEXT)
            FROM split_catch_up
            WHERE
                id >= 10000
        "#,
    )
    .unwrap()
    .unwrap();
    assert_eq!(late.len(), 203);
    let mut found = 0;
    split_with(oid, |index, meta| {
        for entry in 0..meta.n_lists as usize {
            let tids = crate::engine::split::test_tail_tids(
                index, meta, entry,
            );
            let here = tids.iter().filter(|t| late.contains(t));
            let n = here.count();
            assert!(
                n == 0 || entry == largest || entry >= lists,
                "{n} rows in list {entry}, a neighbour"
            );
            found += n;
        }
    });
    assert_eq!(found, 203);
    let center = center.borrow();
    let near = split_nearest(case.table, "<->", &center, 10, false);
    assert!(near.iter().all(|id| *id >= 10_000), "{near:?}");
    split_path(false);
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM split_catch_up
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 10
        "#,
        &[&vector_literal(&center)],
    ));
    Spi::run("SET enable_seqscan = on").expect("restore seqscan");
    let scan = format!("Index Scan using {}", case.index());
    assert!(plan.iter().any(|l| l.contains(&scan)), "{plan:?}");
}

/// A round longer than the one before, but within a page: the split
/// is not behind, and goes on.
#[pg_test]
fn a_few_more_rows_than_the_last_round_do_not_stop_a_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(149, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_trickle");
    let oid = case.build(&vectors);
    let largest = split_largest(oid);
    let came = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = came.clone();
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            let n = match (seen.get(), round) {
                (0, 0) => 1,
                (1, 1) => 5,
                _ => return,
            };
            if entry == largest {
                let id = 10_000 + seen.get();
                split_insert_into("split_trickle", oid, entry, id, n);
                seen.set(seen.get() + n);
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(came.get(), 6);
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.unsplit.busy, 0, "{done:?}");
    assert_eq!(split_rows(oid), vectors.len() + 6);
}

/// A chain that grows past the index's size at the start of its walk
/// is no corrupt one: the walk reads the size again.
#[pg_test]
fn a_walk_goes_on_past_the_size_the_index_had() {
    install_am_opclasses();
    let vectors = gaussian_mixture(151, 400, 8, 10, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_walk")
    };
    let oid = case.build(&vectors);
    split_with(oid, |index, meta| {
        let chain =
            crate::engine::scan::cached_directory(index, meta)
                .chain(0);
        let walker = crate::engine::chain::Walker::new(index);
        let geometry = walker.geometry(meta);
        let blocks = index.n_blocks() as usize;
        split_insert_into("split_walk", oid, 0, 10_000, 1_500);

        let (mut pages, mut rows) = (0, 0);
        walker.chain_pages(chain, &geometry, |_, page| {
            pages += 1;
            rows += page.n;
        });

        assert!(pages > blocks + 1, "{pages} pages, {blocks} blocks");
        assert_eq!(rows, vectors.len() + 1_500);
    });
}

/// A list that grows, while it is copied, to more pages than the
/// index had: no corrupt chain. The round stops at the rows there
/// when it started, and a second one copies the others.
#[pg_test]
fn a_list_may_outgrow_the_index_while_it_is_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(127, 2_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_outgrown")
    };
    let oid = case.build(&vectors);
    crate::engine::split::TEST_MID_ROUND.set(Some(Box::new(
        move |entry, _| {
            split_insert_into(
                "split_outgrown",
                oid,
                entry,
                10_000,
                1_500,
            );
        },
    )));

    let last = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = last.clone();
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |_, round| seen.set(seen.get().max(round)),
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(last.get(), 1, "rounds past the first");
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.unsplit.busy, 0, "{done:?}");
    assert_eq!(split_rows(oid), vectors.len() + 1_500);
}

/// VACUUM emptied the list's last pages: the split reads on to its
/// tail, and does not take the list for one inserts keep ahead of.
#[pg_test]
fn a_list_that_ends_in_emptied_pages_splits() {
    install_am_opclasses();
    let vectors = gaussian_mixture(137, 2_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_empty_end")
    };
    let oid = case.build(&vectors);
    let mut dead = std::collections::HashSet::new();
    split_with(oid, |index, meta| {
        let pages =
            crate::engine::vacuum::debug_list_pages(index, meta);
        assert!(pages.len() > 4, "{} pages", pages.len());
        for (_, _, _, _, tids) in &pages[pages.len() - 2..] {
            dead.extend(tids.iter().map(|t| split_tid(t)));
        }
    });
    let gone = dead.len();
    split_with(oid, |index, meta| {
        crate::engine::vacuum::bulk_delete(
            index,
            meta,
            crate::engine::vacuum::dead_set_predicate(dead),
        );
    });

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.unsplit.busy, 0, "{done:?}");
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// More rows than the last round copied, and than a page holds: the
/// split gives up at once, not after every round.
#[pg_test]
fn a_split_that_falls_behind_gives_up() {
    install_am_opclasses();
    let vectors = gaussian_mixture(131, 1_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_behind")
    };
    let oid = case.build(&vectors);
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            let id = 10_000 * (round as i64 + 1);
            split_insert_into("split_behind", oid, entry, id, 1_100);
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!((done.splits, done.unsplit.busy), (0, 1), "{done:?}");
    assert_eq!(split_rows(oid), 1_000 + 1_100, "one round");
    // No split published, yet the pages it wrote wait to be freed.
    assert!(split_state(oid).recycle.is_some());
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0, "{past:?}");
}

/// A list that inserts keep ahead of stays whole and waits to grow;
/// the others split.
#[pg_test]
fn a_list_inserts_keep_ahead_of_is_left_whole() {
    install_am_opclasses();
    let vectors = gaussian_mixture(113, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_busy");
    let oid = case.build(&vectors);
    let largest = split_largest(oid);
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            if entry == largest {
                let id = 10_000 + round as i64;
                split_insert_into("split_busy", oid, entry, id, 1);
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(done.unsplit.busy, 1, "{done:?}");
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert!(split_tried(oid, largest) > 0);
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_rows(oid), vectors.len() + 100);
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() + 100);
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

/// The entry with the most rows.
fn split_largest(oid: pg_sys::Oid) -> usize {
    split_with(oid, |index, meta| {
        let mut largest = (0, 0);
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

        largest.0
    })
}

/// Entry `entry`'s row count when a split of it last came to nothing.
fn split_tried(
    oid: pg_sys::Oid,
    entry: usize,
) -> u32 {
    split_with(oid, |index, meta| {
        crate::engine::split::test_tried(index, meta, entry)
    })
}

/// An error in one list's split, its new chains written, stops that
/// split alone: the others go on; the failed list takes
/// inserts and is marked with its rows, so it waits to grow; the
/// chains it wrote are freed past the stamp.
#[pg_test]
fn an_error_in_one_split_leaves_the_others_to_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(31, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_one_fails");
    let oid = case.build(&vectors);
    let failing = split_largest(oid);
    let chain = split_chain(oid, failing);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((failing, PgSqlErrorCode::ERRCODE_DATA_CORRUPTED)));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_eq!(done.failed.len(), 1, "{done:?}");
    let failed = &done.failed[0];
    assert_eq!(failed.chain, chain);
    assert_eq!(failed.step, crate::engine::split::Step::Split);
    assert!(failed.caught.message.contains("a test failed"));
    assert!(done.splits > 0, "the others split: {done:?}");
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.recycle.is_some());
    assert_eq!(split_rows(oid), vectors.len());
    assert!(split_tried(oid, failing) > 0, "marked with its rows");
    // Its own centroid is nearest to itself.
    let center = split_centroid(oid, failing);
    assert_eq!(
        split_insert_one(&case, oid, 99_999, &center),
        failing,
        "still in use"
    );
    // Not grown: the next VACUUM does not try it again.
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.failed.is_empty(), "{past:?}");
    assert!(past.unsplit.waiting >= 1, "{past:?}");
    assert!(past.freed > 0, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() + 1);
}

/// A cancel ends the whole VACUUM, whatever list it met. The next one
/// finishes the work: the list is split, the chains written for it
/// are freed, and no row is lost.
#[pg_test]
fn the_vacuum_after_a_cancelled_one_repairs_and_splits() {
    install_am_opclasses();
    let vectors = gaussian_mixture(61, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_cancelled");
    let oid = case.build(&vectors);
    let first = split_largest(oid);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((first, PgSqlErrorCode::ERRCODE_QUERY_CANCELED)));

    let error = error_of(|| {
        crate::am::test_vacuum_cleanup(oid, false);
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_sql_error(&error, "57014", &["a test failed"]);
    let state = split_state(oid);
    assert!(state.interrupted);
    assert_eq!(state.recycle, None, "nothing was published");
    assert_eq!(split_rows(oid), vectors.len());

    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.repaired && done.splits > 0, "{done:?}");
    assert!(done.freed > 0, "no snapshot saw them: {done:?}");
    assert_eq!(done.unsplit, Default::default(), "{done:?}");
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_rows(oid), vectors.len());
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len());
}

/// An error cleaning up after a failed split: the split flag stays
/// set, and the next VACUUM frees the pages and splits the list.
#[pg_test]
fn a_failed_repair_is_left_to_the_next_vacuum() {
    install_am_opclasses();
    let vectors = gaussian_mixture(79, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_unrepaired");
    let oid = case.build(&vectors);
    let failing = split_largest(oid);
    let chain = split_chain(oid, failing);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((failing, PgSqlErrorCode::ERRCODE_DATA_CORRUPTED)));
    crate::engine::split::TEST_FAIL_REPAIR.set(true);

    let (done, said) = capture_reports(|| {
        crate::am::test_vacuum_cleanup(oid, false)
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    // Not marked, so neither WARNING says it waits.
    for part in
        ["the split of the list", "cleaning up after the list"]
    {
        let warned = split_said(&said, part);
        assert!(!warned.detail.contains("grown"), "{warned:?}");
    }
    crate::engine::split::TEST_FAIL_REPAIR.set(false);
    assert_eq!(
        split_steps(&done),
        [
            (chain, crate::engine::split::Step::Split),
            (chain, crate::engine::split::Step::Repair),
        ]
    );
    assert!(done.splits > 0, "the others split: {done:?}");
    assert!(split_state(oid).interrupted);
    let next = crate::am::test_vacuum_cleanup(oid, false);
    assert!(next.repaired && next.splits > 0, "{next:?}");
    assert!(next.freed > 0, "{next:?}");
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_rows(oid), vectors.len());
}

/// A corrupt chain id stops the maintenance before it frees a page:
/// the list whose id it was would look unused.
#[pg_test]
fn a_corrupt_chain_id_frees_no_page() {
    install_am_opclasses();
    let vectors = gaussian_mixture(83, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_bad_id");
    let oid = case.build(&vectors);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);
    let id_of = |entry| {
        split_with(oid, |index, meta| {
            crate::engine::scan::cached_directory(index, meta)
                .chain_id(entry)
        })
    };
    let own = id_of(1);
    let entries = index_meta(&case.index()).n_lists as usize;
    // A split list's old id.
    let unused = (1..split_state(oid).next_chain_id)
        .find(|&id| (0..entries).all(|e| id_of(e) != id))
        .expect("an id no entry names");
    let set = |id| {
        split_with(oid, |index, meta| {
            crate::engine::split::test_set_entry_chain_id(
                index, meta, 1, id,
            )
        });
        // The caches drop the directory between commands.
        Spi::run("SELECT 1").unwrap();
    };

    // Past every id, one the pages do not carry, another entry's.
    for (id, part) in [
        (999_999, "next_chain_id"),
        (unused, "corrupt list page"),
        (id_of(0), "another entry's or not its own"),
    ] {
        set(id);
        let error = error_of(|| {
            crate::am::test_vacuum_cleanup(oid, true);
        });
        assert_sql_error(&error, "XX002", &[part]);
        set(own);
        assert!(split_state(oid).recycle.is_some());
        assert_eq!(split_rows(oid), vectors.len());
    }
}

/// The rows a HOT update gave their vector before the index existed:
/// the index names the chain by its root, whose own version has no
/// vector, or another. A split reads the newest, of a row deleted
/// since too (an older snapshot may still see it).
#[pg_test]
fn a_split_reads_the_newest_version_of_a_hot_chain() {
    install_am_opclasses();
    let vectors = gaussian_mixture(67, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_hot");
    Spi::run(
        r#"
            CREATE TABLE split_hot (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8)
            )
            WITH (fillfactor = 40)
        "#,
    )
    .unwrap();
    case.insert(&vectors, 0, case.built);
    // The root versions: NULL, or a vector far from the row's own.
    Spi::run(
        r#"
            CREATE TEMPORARY TABLE split_hot_rows AS
            SELECT
                id,
                embedding
            FROM split_hot;

            TRUNCATE split_hot;

            INSERT INTO split_hot
            SELECT
                id,
                CASE WHEN id % 2 = 0 THEN embedding + embedding END
            FROM split_hot_rows
        "#,
    )
    .unwrap();
    let roots = Spi::get_one::<Vec<String>>(
        r#"
            SELECT ARRAY_AGG(ctid::TEXT ORDER BY id)
            FROM split_hot
        "#,
    )
    .unwrap()
    .unwrap();
    Spi::run(
        r#"
            UPDATE split_hot AS t
            SET
                embedding = r.embedding
            FROM split_hot_rows AS r
            WHERE
                r.id = t.id
        "#,
    )
    .unwrap();
    Spi::run(
        r#"
            CREATE INDEX split_hot_idx ON split_hot
            USING cubelet (embedding vector_l2_ops)
            WITH (small_n_threshold = 100, seed = 7)
        "#,
    )
    .unwrap();
    let oid = split_oid(&case.index());
    let rooted = split_listed_tids(oid);
    let live = Spi::get_one::<Vec<String>>(
        r#"
            SELECT ARRAY_AGG(ctid::TEXT)
            FROM split_hot
        "#,
    )
    .unwrap()
    .unwrap();
    let moved = rooted.iter().filter(|t| !live.contains(t)).count();
    assert!(moved > 400, "{moved} rows listed by another version");
    case.insert(&vectors, case.built, vectors.len());
    Spi::run(
        r#"
            DELETE FROM split_hot
            WHERE
                id <= 500
                AND id % 5 = 0
        "#,
    )
    .unwrap();
    // Live or deleted, a root leads to its row's last vector.
    crate::am::test_with_heap(oid, |_, heap| {
        let mut fetch = heap.fetch();
        for id in [1usize, 2, 5, 10, 495, 500] {
            let tid = split_tid(&roots[id - 1]);
            let read = fetch.split_read(
                crate::engine::heap::tid_of(tid),
                2,
                8,
            );
            let crate::engine::heap::SplitRead::Vector(v) = read
            else {
                panic!("row {id} is gone")
            };
            let want = &vectors[id - 1];
            // The literals were rounded.
            let near =
                v.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4);
            assert!(near, "row {id}: {v:?}, not {want:?}");
        }
    });
    assert_eq!(split_rows(oid), vectors.len());

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(done.dead, 0, "the deleted rows' tuples are there");
    assert_eq!(split_rows(oid), vectors.len());
    for id in (1..=500usize).filter(|id| id % 5 != 0).step_by(7) {
        assert_eq!(
            split_nearest(
                case.table,
                "<->",
                &vectors[id - 1],
                1,
                false
            ),
            vec![id as i64],
            "row {id} finds itself"
        );
    }
}

/// Rows alike: a half as long as its list was is not split again, nor
/// is a list 2-means finds one point in; both wait to grow.
#[pg_test]
fn a_list_of_one_vector_is_left_unsplit() {
    install_am_opclasses();
    let mut vectors = deterministic_clustered_vectors(71, 500, 8, 10);
    // Far from the others, so 2-means parts them from the rest.
    vectors.extend(std::iter::repeat_n(vec![100.0; 8], 2_000));
    let case = SplitCase::new("split_alike");
    let oid = case.build(&vectors);

    let first = crate::am::test_vacuum_cleanup(oid, false);

    assert_eq!(first.unsplit.not_shrunk, 1, "{first:?}");
    let alike = split_largest(oid);
    assert!(split_tried(oid, alike) >= 2_000);
    let again = crate::am::test_vacuum_cleanup(oid, false);
    assert_eq!((again.splits, again.unsplit.waiting), (0, 1));

    // As if it had grown a quarter since: tried, and cannot part.
    split_with(oid, |index, meta| {
        crate::engine::split::test_set_tried(index, meta, alike, 1)
    });
    let third = crate::am::test_vacuum_cleanup(oid, false);
    assert_eq!((third.splits, third.unsplit.unparted), (0, 1));
    assert!(split_tried(oid, alike) >= 2_000);
    assert_eq!(split_rows(oid), vectors.len());
    assert_eq!(
        split_insert_one(&case, oid, 9_999, &[100.0; 8]),
        alike,
        "still in use"
    );
}

/// An index of one list splits like any other.
#[pg_test]
fn an_index_of_one_list_splits() {
    install_am_opclasses();
    let vectors = gaussian_mixture(73, 2_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_one_list")
    };
    split_and_check(&case, "<->", &vectors);
}

/// An index built over rows all alike has one non-empty list, which
/// takes every later row whatever it holds: it splits.
#[pg_test]
fn an_index_with_one_list_in_use_splits() {
    install_am_opclasses();
    let mut vectors = vec![vec![1.0; 8]; 200];
    vectors.extend(deterministic_clustered_vectors(89, 2_000, 8, 10));
    let case = SplitCase {
        built: 200,
        options: "n_lists = 8, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_one_used")
    };
    let oid = case.build(&vectors);
    assert_eq!(index_meta(&case.index()).n_lists, 8);
    assert_eq!(split_longest(oid), vectors.len(), "one list");

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert!(split_longest(oid) < vectors.len());
    assert_eq!(split_rows(oid), vectors.len());

    // An empty entry of another id than the build gave it (0, no
    // chain's, or one taken since) may be a list whose head and id
    // were damaged: VACUUM must not free its pages.
    let taken = split_state(oid).next_chain_id;
    let mut empty = 0;
    split_with(oid, |index, meta| {
        crate::engine::split::test_write_chain(index, meta, 0);
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        empty = (0..directory.n_entries())
            .find(|&e| {
                directory.list_head(e)
                    == crate::engine::metapage::INVALID_BLOCK
            })
            .expect("an empty list");
    });
    for id in [0, taken] {
        split_with(oid, |index, meta| {
            crate::engine::split::test_set_entry_chain_id(
                index, meta, empty, id,
            )
        });
        // The caches drop the directory between commands.
        Spi::run("SELECT 1").unwrap();
        let error = error_of(|| {
            crate::am::test_vacuum_cleanup(oid, true);
        });
        let part = "another entry's or not its own";
        assert_sql_error(&error, "XX002", &[part]);
    }
}

/// An error marking a half that did not shrink is that half's alone:
/// the lists after it split, and it stays in use.
#[pg_test]
fn an_error_marking_a_half_leaves_the_others_to_split() {
    install_am_opclasses();
    let mut vectors = gaussian_mixture(97, 3_000, 8, 40, 2.0);
    // The largest list, so the first split.
    vectors.extend(std::iter::repeat_n(vec![100.0; 8], 3_000));
    let case = SplitCase::new("split_unmarked");
    let oid = case.build(&vectors);
    crate::engine::split::TEST_FAIL_MARK.set(true);

    let (done, said) = capture_reports(|| {
        crate::am::test_vacuum_cleanup(oid, false)
    });

    crate::engine::split::TEST_FAIL_MARK.set(false);
    split_said(&said, "to wait stopped");
    let alike = split_largest(oid);
    let chain = split_chain(oid, alike);
    assert_eq!(
        split_steps(&done),
        [(chain, crate::engine::split::Step::Mark)]
    );
    assert_eq!(done.unsplit.not_shrunk, 1, "{done:?}");
    assert!(done.splits > 1, "the others split: {done:?}");
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_tried(oid, alike), 0);
    assert_eq!(split_rows(oid), vectors.len());
    assert_eq!(
        split_insert_one(&case, oid, 9_999, &[100.0; 8]),
        alike,
        "still in use"
    );
}

/// The steps that failed, and of which chains' lists.
fn split_steps(
    done: &crate::engine::split::Outcome
) -> Vec<(u32, crate::engine::split::Step)> {
    done.failed.iter().map(|f| (f.chain, f.step)).collect()
}

/// The chain id of entry `entry`'s list.
fn split_chain(
    oid: pg_sys::Oid,
    entry: usize,
) -> u32 {
    split_with(oid, |index, meta| {
        crate::engine::scan::cached_directory(index, meta)
            .chain_id(entry)
    })
}

/// An error cleaning up after a split that came to nothing: the
/// others split, and the next VACUUM repairs it.
#[pg_test]
fn a_failed_repair_after_no_split_is_left_to_the_next_vacuum() {
    install_am_opclasses();
    let far = || std::iter::repeat_n(vec![100.0; 8], 100);
    // A list of one vector from the build on: 2-means cannot part it.
    let mut vectors = gaussian_mixture(101, 400, 8, 40, 2.0);
    vectors.extend(far());
    vectors.extend(gaussian_mixture(101, 3_000, 8, 40, 2.0));
    vectors.extend((0..20).flat_map(|_| far()));
    let case = SplitCase::new("split_nothing");
    let oid = case.build(&vectors);
    let alike = split_largest(oid);
    let chain = split_chain(oid, alike);
    crate::engine::split::TEST_FAIL_REPAIR.set(true);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_FAIL_REPAIR.set(false);
    assert_eq!(
        split_steps(&done),
        [
            (chain, crate::engine::split::Step::Split),
            (chain, crate::engine::split::Step::Repair),
        ]
    );
    assert!(done.splits > 0, "the others split: {done:?}");
    assert!(split_state(oid).interrupted);
    let next = crate::am::test_vacuum_cleanup(oid, false);
    assert!(next.repaired && next.failed.is_empty(), "{next:?}");
    assert_eq!(next.unsplit.unparted, 1, "{next:?}");
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_rows(oid), vectors.len());
}

/// A record whose TID can name no row is a corrupt index to a split
/// and a scan. A fetch that starts at `InvalidBlockNumber` has
/// Postgres lock a buffer it does not have, so neither may hand it
/// such a TID.
#[pg_test]
fn a_tid_that_names_no_row_is_a_corrupt_index() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(103, 1_000, 8, 10);
    let case = SplitCase {
        built: 1_000,
        ..SplitCase::new("split_bad_tid")
    };
    let oid = case.build(&vectors);
    let query = vector_literal(&vectors[0]);
    let scan = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <-> $1::VECTOR
            LIMIT 1000
        "#,
        &[&case.table],
    );

    for tid in [(u32::MAX, 1), (0, 0)] {
        let part = format!("heap tuple ({},{})", tid.0, tid.1);
        // The fetch's first, so on no page yet.
        let split = error_of(|| {
            crate::am::test_with_heap(oid, |_, heap| {
                heap.fetch().split_read(
                    crate::engine::heap::tid_of(tid),
                    2,
                    8,
                );
            });
        });
        assert_sql_error(&split, "XX002", &[&part]);
        assert_sql_hint(&split, "REINDEX INDEX");

        let own = split_tid(&split_listed_tids(oid)[0]);
        let overwrite = |from, to| {
            split_with(oid, |index, meta| {
                assert!(crate::engine::vacuum::test_overwrite_tid(
                    index,
                    meta,
                    crate::engine::heap::tid_of(from),
                    crate::engine::heap::tid_of(to),
                ))
            })
        };
        overwrite(own, tid);
        split_path(false);
        Spi::run("SET cubelet.scan_fraction = 1").unwrap();
        let scanned = error_of(|| {
            Spi::run_with_args(&scan, &[query.as_str().into()])
                .expect("an ERROR, not an SpiError");
        });
        assert_sql_error(&scanned, "XX002", &[&part]);
        overwrite(tid, own);
    }
    Spi::run("RESET cubelet.scan_fraction; SET enable_seqscan = on")
        .unwrap();
}

/// An insert that rewrites a tail VACUUM emptied keeps the head's
/// `tried`: the list still waits to grow.
#[pg_test]
fn an_insert_into_an_emptied_head_keeps_its_try() {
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
        crate::engine::split::test_set_tried(index, meta, home, 5);
    });
    assert!(tids.len() < 150, "one page: {}", tids.len());
    let dead: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = tids.iter().map(|t| split_tid(t)).collect();
    split_with(oid, |index, meta| {
        crate::engine::vacuum::bulk_delete(
            index,
            meta,
            crate::engine::vacuum::dead_set_predicate(dead),
        );
    });

    let took = split_insert_one(&case, oid, 5_000, &vectors[0]);

    assert_eq!(took, home);
    assert_eq!(split_tried(oid, home), 5);
    assert_eq!(split_rows(oid), 1_001 - tids.len());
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

/// A list of more rows than a VACUUM's memory holds is split by a
/// sample of them.
#[pg_test]
fn a_list_past_the_memory_is_split_by_a_sample() {
    install_am_opclasses();
    let vectors = gaussian_mixture(47, 4_000, 8, 12, 2.0);
    let case = SplitCase {
        built: 200,
        options: "n_lists = 2, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_memory")
    };
    let oid = case.build(&vectors);
    Spi::run("SET maintenance_work_mem = '64kB'").unwrap();
    let longest = split_longest(oid);
    // Half of 64 kB, in vectors of 8 floats and their headers.
    let cap = 32 * 1024 / (8 * 4 + 24);
    assert!(cap < longest, "{cap} rows sampled of {longest}");
    crate::engine::split::TEST_MAX_SAMPLE.set(0);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    Spi::run("RESET maintenance_work_mem").unwrap();
    let sampled = crate::engine::split::TEST_MAX_SAMPLE.get();
    assert!((1..=cap).contains(&sampled), "{sampled} over {cap}");
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(split_rows(oid), vectors.len());
}

/// A scan of a directory older than the reuse of its pages is
/// cancelled (40001): only a standby's can be, as nothing makes the
/// replay wait for it. Here the test's own directory plays it.
#[pg_test]
fn a_scan_of_a_directory_older_than_the_reuse_is_cancelled() {
    install_am_opclasses();
    let vectors = gaussian_mixture(53, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_standby");
    let oid = case.build(&vectors);
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let old = crate::engine::scan::cached_directory(index, &meta);
    let walker = crate::engine::chain::Walker::new(index);
    let geometry = walker.geometry(&meta);
    let rows = || {
        let mut rows = 0;
        for entry in 0..old.n_entries() {
            walker.chain_pages(
                old.chain(entry),
                &geometry,
                |_, p| rows += p.n,
            );
        }

        rows
    };
    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.splits > 0, "{done:?}");
    assert_eq!(rows(), vectors.len(), "the old chains are whole");

    crate::am::test_vacuum_cleanup(oid, true);

    let error = error_of(std::panic::AssertUnwindSafe(|| {
        rows();
    }));
    assert_sql_error(
        &error,
        "40001",
        &["index public.split_standby_idx changed under this scan"],
    );
    assert_sql_hint(&error, "hot_standby_feedback");
}

/// The ids `fetch` returns, through `ric_hold`.
fn split_fetch(fetch: &str) -> Vec<i64> {
    Spi::get_one_with_args::<Vec<i64>>(
        r#"
            SELECT ARRAY_AGG(id)
            FROM dblink('ric_hold', $1) AS t(id BIGINT)
        "#,
        &[fetch.into()],
    )
    .expect("fetch from the cursor")
    .unwrap_or_default()
}

/// Real VACUUMs, under a cursor another session holds open: they
/// split, but free no page the cursor's scan may still read, and it
/// goes on over the lists it started with, every row once. Once it
/// is closed, the pages are freed.
#[pg_test]
fn a_cursor_open_across_splits_reads_on_and_holds_their_pages() {
    let conninfo = split_db("cubelet_split_cursor", 500);
    dblink_exec(&conninfo, &split_rows_sql(501, 4_000));
    let lists = || split_lists(&conninfo);
    let free = || {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                FROM PG_FREESPACE('grown_idx')
                WHERE
                    avail > 0
            "#,
        )
    };
    let before = lists();
    hold(
        &conninfo,
        &[
            "BEGIN",
            "SET LOCAL enable_seqscan = off",
            "SET LOCAL enable_sort = off",
            // A list or two a batch, so most are read after.
            "SET LOCAL cubelet.iterative_scan = relaxed_order",
            "SET LOCAL cubelet.scan_fraction = 0.05",
            r#"
                DECLARE c CURSOR FOR
                SELECT id
                FROM grown
                ORDER BY embedding <-> (
                                  SELECT embedding
                                  FROM grown
                                  WHERE
                                      id = 77
                              )
            "#,
        ],
    );
    let mut fetched = split_fetch("FETCH 5 FROM c");
    assert!(fetched.contains(&77));

    dblink_exec(&conninfo, "VACUUM grown");
    assert!(lists() > before, "{before} lists, none split");
    // A transaction later, so only the cursor holds the stamp back.
    dblink_exec(&conninfo, &split_rows_sql(4_001, 4_001));
    dblink_exec(&conninfo, "VACUUM grown");
    assert_eq!(free(), 0, "the cursor may read the old chains");

    fetched.extend(split_fetch("FETCH 5000 FROM c"));
    let unique: std::collections::HashSet<&i64> =
        fetched.iter().collect();
    assert_eq!(unique.len(), fetched.len(), "a row returned twice");
    assert_eq!(fetched.len(), 4_000, "every row of its snapshot");
    release();

    dblink_exec(&conninfo, &split_rows_sql(4_002, 4_002));
    dblink_exec(&conninfo, "VACUUM grown");
    assert!(free() > 0, "the retired pages are free");
    assert_lists_every_row(&conninfo, "grown", "grown_idx");
    assert_finds_rows(&conninfo, "grown", &[1, 77, 2_345, 4_002]);
    split_drop_db("cubelet_split_cursor");
}

/// Other sessions insert, delete and search while a VACUUM splits:
/// no row is lost, doubled or missed.
#[pg_test]
fn inserts_and_searches_go_on_while_vacuum_splits() {
    let conninfo = split_db("cubelet_split_writes", 500);
    dblink_exec(&conninfo, &split_rows_sql(501, 20_000));
    Spi::run_with_args(
        "SELECT dblink_connect('vac', $1)",
        &[conninfo.as_str().into()],
    )
    .unwrap();
    // Slowed, so writes meet it whatever the machine.
    Spi::run(
        "SELECT dblink_exec('vac', 'SET vacuum_cost_delay = 1')",
    )
    .unwrap();
    let before = split_lists(&conninfo);
    let (mut next, mut during) = (20_001, 0);
    for _ in 0..3 {
        Spi::run("SELECT dblink_send_query('vac', 'VACUUM grown')")
            .unwrap();
        loop {
            dblink_exec(&conninfo, &split_rows_sql(next, next + 19));
            dblink_exec(
                &conninfo,
                &format_sql(
                    r#"
                        DELETE FROM grown
                        WHERE
                            id = %L
                    "#,
                    &[&(next - 10_000)],
                ),
            );
            for id in [next, next + 19] {
                assert_eq!(split_finds(&conninfo, id), id);
            }
            next += 20;
            let busy =
                Spi::get_one::<i32>("SELECT dblink_is_busy('vac')");
            if busy.unwrap() == Some(0) {
                break;
            }
            during += 1;
        }
        Spi::get_one::<String>(
            r#"
                SELECT r
                FROM dblink_get_result('vac') AS t(r TEXT)
            "#,
        )
        .expect("the VACUUM");
        // The end of the results, before the next query.
        Spi::run(
            r#"
                SELECT r
                FROM dblink_get_result('vac') AS t(r TEXT)
            "#,
        )
        .unwrap();
    }
    Spi::run("SELECT dblink_disconnect('vac')").unwrap();
    assert!(during > 0, "no write met a running VACUUM");
    let after = split_lists(&conninfo);
    assert!(after >= 2 * before, "{before} lists, then {after}");

    // Few rows are dead: VACUUM alone would leave them listed.
    dblink_exec(&conninfo, "VACUUM (INDEX_CLEANUP ON) grown");
    assert_lists_every_row(&conninfo, "grown", "grown_idx");
    split_drop_db("cubelet_split_writes");
}

/// The non-empty lists of `grown_idx`.
fn split_lists(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        r#"
            SELECT COUNT(DISTINCT list_idx)
            FROM cubelet._debug_list_pages('grown_idx')
        "#,
    )
}

/// A parallel VACUUM (two btrees make it one) runs our cleanup in
/// parallel mode, where Postgres refuses a fresh snapshot: the lists
/// split all the same.
#[pg_test]
fn a_parallel_vacuum_splits_lists() {
    let conninfo = split_db("cubelet_split_parallel", 500);
    dblink_exec(&conninfo, "CREATE INDEX ON grown (id)");
    dblink_exec(&conninfo, &split_rows_sql(501, 4_000));
    dblink_exec(
        &conninfo,
        "ALTER DATABASE cubelet_split_parallel SET \
         min_parallel_index_scan_size = 0",
    );
    let before = split_lists(&conninfo);

    dblink_exec(&conninfo, "VACUUM (PARALLEL 2) grown");

    let after = split_lists(&conninfo);
    assert!(after >= 2 * before, "{before} lists, then {after}");
    assert_lists_every_row(&conninfo, "grown", "grown_idx");
    split_drop_db("cubelet_split_parallel");
}

/// Rows deleted on few heap pages: VACUUM prunes their tuples and
/// leaves their index records. A split drops them; a list with too
/// few rows left is not split and keeps them.
#[pg_test]
fn a_split_drops_the_records_of_pruned_rows() {
    let conninfo = split_db("cubelet_split_pruned", 460);
    // A list of its own, from the build: far vectors, few enough
    // left below that only their number stops a split.
    let far = |from: i64, to: i64| {
        format_sql(
            r#"
                INSERT INTO grown
                SELECT
                    g,
                    ARRAY_FILL(
                        (90000 + g %% 40)::INTEGER,
                        ARRAY[16]
                    )::VECTOR(16)
                FROM GENERATE_SERIES(%L::BIGINT, %L::BIGINT) AS g
            "#,
            &[&from, &to],
        )
    };
    dblink_exec(&conninfo, &far(461, 500));
    dblink_exec(&conninfo, "REINDEX INDEX grown_idx");
    dblink_exec(&conninfo, &split_rows_sql(501, 30_000));
    dblink_exec(&conninfo, &far(30_001, 30_300));
    let before = split_lists(&conninfo);
    dblink_exec(
        &conninfo,
        r#"
            DELETE FROM grown
            WHERE
                id > 30000
                OR id BETWEEN 7001 AND 7040
        "#,
    );

    dblink_exec(&conninfo, "VACUUM grown");

    assert!(split_lists(&conninfo) > 2 * before);
    let count = |only: &str| {
        dblink_i64(
            &conninfo,
            &format_sql(
                r#"
                    SELECT COUNT(*)
                    FROM
                        (
                        SELECT UNNEST(tids) AS t
                        FROM cubelet._debug_list_pages('grown_idx')
                    ) AS l
                    FULL JOIN
                        (
                        SELECT ctid::TEXT AS t
                        FROM grown
                    ) AS h
                        USING (t)
                    WHERE
                        %s
                "#,
                &[&only],
            ),
        )
    };
    assert_eq!(count("l.t IS NULL"), 0, "a live row not listed");
    assert_eq!(count("h.t IS NULL"), 300, "the far list's alone");
    dblink_exec(&conninfo, "VACUUM (INDEX_CLEANUP ON) grown");
    assert_lists_every_row(&conninfo, "grown", "grown_idx");
    split_drop_db("cubelet_split_pruned");
}

/// A database `db` with `grown`: `rows` rows of [`split_rows_sql`],
/// then `grown_idx`. No autovacuum: the test's VACUUMs are the only.
fn split_db(
    db: &str,
    rows: i64,
) -> String {
    let conninfo = concurrent_db(db);
    dblink_exec(&conninfo, "CREATE EXTENSION pg_freespacemap");
    dblink_exec(
        &conninfo,
        r#"
            CREATE TABLE grown (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
            WITH (autovacuum_enabled = false)
        "#,
    );
    dblink_exec(&conninfo, &split_rows_sql(1, rows));
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX grown_idx ON grown
            USING cubelet (embedding vector_l2_ops)
            WITH (small_n_threshold = 100, seed = 7)
        "#,
    );

    conninfo
}

/// The nearest row of `grown` to row `id`, over every list: itself,
/// however the lists changed, unless it was lost.
fn split_finds(
    conninfo: &str,
    id: i64,
) -> i64 {
    dblink_i64(
        conninfo,
        &format_sql(
            r#"
                SET enable_seqscan = off;

                SET cubelet.scan_fraction = 1;

                SELECT id
                FROM grown
                ORDER BY embedding <-> (
                                  SELECT embedding
                                  FROM grown
                                  WHERE
                                      id = %L
                              )
                LIMIT 1
            "#,
            &[&id],
        ),
    )
}

/// Rows `from..=to` of `grown`, each vector its own.
fn split_rows_sql(
    from: i64,
    to: i64,
) -> String {
    format_sql(
        r#"
            INSERT INTO grown
            SELECT
                g,
                (
                SELECT ARRAY_AGG(HASHINT8EXTENDED(g, i) / 1E16)
                FROM GENERATE_SERIES(1, 16) AS i
            )::VECTOR(16)
            FROM GENERATE_SERIES(%L::BIGINT, %L::BIGINT) AS g
        "#,
        &[&from, &to],
    )
}

fn split_drop_db(db: &str) {
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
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
        compacted: 4,
        regrouped: Some(41),
        ..Default::default()
    };
    done.unsplit.waiting = 2;
    done.failed.push(crate::engine::split::Failure {
        chain: 7,
        step: crate::engine::split::Step::Split,
        waits: true,
        caught,
    });
    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run("SELECT 'a'::INTEGER").unwrap()
    })
    .expect_err("not an integer");
    done.failed.push(crate::engine::split::Failure {
        chain: 7,
        step: crate::engine::split::Step::Repair,
        waits: false,
        caught,
    });
    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run("SELECT 40000::SMALLINT").unwrap()
    })
    .expect_err("out of range");
    done.failed.push(crate::engine::split::Failure {
        chain: 9,
        step: crate::engine::split::Step::Mark,
        waits: false,
        caught,
    });

    let open = open_index_oid(oid);
    let ((), said) = capture_reports(|| {
        for failure in &done.failed {
            failure.warn(open.index());
        }
        crate::am::report_maintenance(open.index(), &done, None);
        crate::am::report_maintenance(
            open.index(),
            &Default::default(),
            None,
        );
    });
    drop(open);

    let said = format!("{said:?}");
    for part in [
        "index public.split_report_idx: the split of the list of \
         chain 7 stopped",
        "SQLSTATE 22012",
        "cubelet.doctor()",
        "cleaning up after the list of chain 7 stopped",
        "a later one frees the pages this one wrote",
        "SQLSTATE 22P02",
        "once it has grown a quarter",
        "index public.split_report_idx: 3 lists split",
        "4 sparse lists rewritten and 0 left for the next VACUUM",
        "2 not grown",
        "marking the list of chain 9 to wait stopped",
        "SQLSTATE 22003",
        "may try to split the list again",
        "1 by an error; the lists put in 41 new groups",
    ] {
        assert!(said.contains(part), "lacks {part}: {said}");
    }
    assert_eq!(said.matches("lists split").count(), 1, "{said}");
}

/// A real `VACUUM (VERBOSE)` reports the splits at LOG, for the
/// server log: its client sees the line only if it asks for that
/// level.
#[pg_test]
fn vacuum_verbose_reports_splits_in_the_server_log() {
    let conninfo = split_db("cubelet_split_verbose", 500);
    let logging_conninfo =
        format!("{conninfo} options='-c client_min_messages=log'");
    // What the client is sent, as `dblink` passes it on.
    let vacuum = |conninfo: &str| {
        let before = split_lists(conninfo);
        let ((), sent) = capture_reports(|| {
            dblink_exec(conninfo, "VACUUM (VERBOSE) grown")
        });
        let after = split_lists(conninfo);
        assert!(after > before, "{before} lists, none split");

        sent.into_iter().map(|r| r.message).collect::<Vec<_>>()
    };

    dblink_exec(&conninfo, &split_rows_sql(501, 4_000));
    let sent = vacuum(&conninfo);
    assert!(
        sent.iter().any(|m| m.contains("INFO:  ")),
        "no line of VERBOSE's own: {sent:?}"
    );
    assert!(
        !sent.iter().any(|m| m.contains("lists split")),
        "{sent:?}"
    );

    dblink_exec(&conninfo, &split_rows_sql(4_001, 16_000));
    let sent = vacuum(&logging_conninfo);
    let line = "LOG:  pg_cubelet: index public.grown_idx: ";
    assert!(
        sent.iter()
            .any(|m| m.contains(line) && m.contains("lists split")),
        "{sent:?}"
    );
    split_drop_db("cubelet_split_verbose");
}

/// The free space map may name a page in use, as after a crash: no
/// insert takes it.
#[pg_test]
fn a_page_in_use_is_not_taken_from_a_stale_free_space_map() {
    install_am_opclasses();
    let vectors = gaussian_mixture(157, 2_000, 8, 40, 2.0);
    let case = SplitCase::new("split_stale_map");
    let oid = case.build(&vectors);
    let largest = split_largest(oid);
    split_with(oid, |index, _| {
        // The directory's and every list's.
        for block in 1..index.n_blocks() {
            index.record_free_page(block);
        }
        index.vacuum_free_space_map();
    });

    split_insert_into("split_stale_map", oid, largest, 10_000, 1_500);

    assert_eq!(split_rows(oid), vectors.len() + 1_500);
    let near =
        split_nearest(case.table, "<->", &vectors[0], 1, false);
    assert_eq!(near, [1]);
}

/// A split published after a walk of the directory, or during it, so
/// that the walk meets more entries than the metapage it read counts:
/// the walk starts again, and gives the new one whole.
#[pg_test]
fn a_directory_a_split_moved_is_read_again() {
    install_am_opclasses();
    let vectors = gaussian_mixture(163, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_moved");
    let oid = case.build(&vectors);
    let old = index_meta(&case.index());
    crate::engine::scan::TEST_DIRECTORY_READ.set(Some(Box::new(
        move || {
            assert!(
                crate::am::test_vacuum_cleanup(oid, false).splits > 0
            );
        },
    )));

    let (entries, generation) = split_with(oid, |index, meta| {
        assert_eq!(meta.generation, old.generation);
        // Drops the cached directory.
        crate::engine::cache::put_meta(index, *meta);
        let directory =
            crate::engine::scan::cached_directory(index, meta);

        (directory.n_entries(), directory.chain(0).generation)
    });

    let new = index_meta(&case.index());
    assert!(new.n_lists > old.n_lists);
    assert_eq!(entries, new.n_lists as usize);
    assert_eq!(generation, new.generation);

    let entries = split_with(oid, |index, _| {
        // The metapage as it was, and no directory.
        crate::engine::cache::put_meta(index, old);

        crate::engine::scan::cached_directory(index, &old).n_entries()
    });
    assert_eq!(entries, new.n_lists as usize);
}

/// A flat index's one list stays whole while a rebuild would make one
/// list too: under `small_n_threshold` rows, by the option's value
/// now.
#[pg_test]
fn a_flat_index_that_a_rebuild_keeps_flat_is_not_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(167, 2_000, 8, 10, 2.0);
    for (table, options, altered) in [
        ("split_flat", "small_n_threshold = 10000, seed = 7", None),
        (
            "split_raised",
            "seed = 7",
            Some("small_n_threshold = 10000"),
        ),
    ] {
        let case = SplitCase {
            built: 200,
            options,
            ..SplitCase::new(table)
        };
        let oid = case.build(&vectors);
        if let Some(altered) = altered {
            // `altered` is a literal.
            run_fmt(
                "ALTER INDEX %I SET (%s)",
                &[&case.index(), &altered],
            );
        }
        let old = index_meta(&case.index());
        assert!(old.is_flat(), "{table}");

        let done = crate::am::test_vacuum_cleanup(oid, true);

        assert!(done.is_empty(), "{table}: {done:?}");
        let new = index_meta(&case.index());
        assert_eq!(
            (new.n_lists, new.generation),
            (1, old.generation),
            "{table}"
        );
        assert_eq!(split_rows(oid), vectors.len(), "{table}");
    }
}

/// VACUUM splits a flat index's list to about a rebuild's list size
/// once it holds `small_n_threshold` rows, and goes on as it grows.
/// The centroids are the data's from then on, so searches probe the
/// lists, here of rows far from the origin. The worker still finds
/// an index to rebuild.
#[pg_test]
fn a_grown_flat_index_is_split_into_lists() {
    install_am_opclasses();
    let vectors: Vec<Vec<f32>> =
        gaussian_mixture(179, 4_000, 16, 10, 2.0)
            .into_iter()
            .map(|v| v.into_iter().map(|x| 100.0 + x).collect())
            .collect();
    let case = SplitCase {
        built: 10,
        options: "seed = 7",
        ..SplitCase::new("split_grown_flat")
    };
    let index = case.index();
    let oid = case.build(&vectors[..2_000]);
    assert!(index_meta(&index).is_flat());
    let mut lists = 1;
    for rows in [2_000, 4_000] {
        if rows > 2_000 {
            case.insert(&vectors, 2_000, rows);
        }
        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert!(done.failed.is_empty(), "{done:?}");
        let meta = index_meta(&index);
        assert!(meta.n_lists > lists, "{rows} rows: {done:?}");
        lists = meta.n_lists;
        assert!(meta.built_flat() && !meta.is_flat());
        let bound = crate::engine::split::flat_split_bound(
            rows as u64,
            10,
            1_000,
            0,
        )
        .unwrap();
        let longest = split_longest(oid);
        // A half that hardly shrank waits, a little over the bound.
        assert!(
            longest as f64 <= 2.0 * bound,
            "{longest} over {bound}: {done:?}"
        );
        assert_eq!(split_rows(oid), rows, "every row listed");
        let recall = split_recall(
            case.table,
            "<->",
            &vectors[..rows],
            (0..rows).step_by(rows / 40),
        );
        assert!(recall >= 0.95, "{rows} rows: recall {recall}");
        assert_eq!(last_scan_mode(), "h");
    }
    // Priced as an index with lists: some of them, a pool of rows.
    let meta = index_meta(&index);
    let plan = crate::engine::cost::plan(&meta, 4_000.0, false, None);
    assert!(plan.nprobe < meta.n_lists, "{plan:?}");
    assert!(plan.pool < 4_000, "{plan:?}");
    // And tested as one.
    let codes = Spi::get_one_with_args::<f64>(
        "SELECT codes FROM cubelet.index_overread($1::REGCLASS)",
        &[index.as_str().into()],
    )
    .expect("index_overread");
    assert!(codes.is_some_and(|codes| codes > 0.0), "{codes:?}");
    let open = open_index_oid(oid);
    assert!(crate::maintain::flat_growth(open.index()).is_some());
}

/// Before it splits a flat index, VACUUM counts the filter values
/// anew: the build's few rows say nothing of the ones there are, and
/// every key would run mode L, priced as if it matched no row. Rows
/// that came since the count are in the estimate once, not twice.
#[pg_test]
fn a_split_flat_index_estimates_its_keys() {
    install_am_opclasses();
    let vectors = gaussian_mixture(181, 4_000, 16, 10, 2.0);
    let case = SplitCase {
        built: 10,
        // Ten rows without a tenant, then half in 1, 3 in 7, a tenth
        // NULL.
        tenant: Some(|i| match i {
            0..10 => None,
            500..503 => Some(7),
            _ if i % 10 == 0 => None,
            _ if i % 2 == 0 => Some(1),
            _ => Some(2),
        }),
        options: "seed = 7",
        ..SplitCase::new("split_flat_keys")
    };
    let index = case.index();
    let oid = case.build(&vectors[..2_000]);
    let planned = |tenant: i64| {
        let open = open_index_oid(oid);
        let index = open.index();
        let meta = crate::engine::metapage::read(index);
        let planned = crate::engine::scan::plan::filtered_mode(
            index,
            &meta,
            Some(tenant),
        );

        (format!("{:?}", planned.mode), planned.fraction)
    };
    for rows in [2_000, 4_000] {
        if rows > 2_000 {
            case.insert(&vectors, 2_000, rows);
            // Counted among all rows, not in its tenant's.
            let (_, fraction) = planned(1);
            assert!((fraction - 0.2).abs() < 0.02, "{fraction}");
        }
        let done = crate::am::test_vacuum_cleanup(oid, false);
        assert!(done.splits > 0, "{done:?}");
        assert!(!index_meta(&index).is_flat());

        let (mode, fraction) = planned(1);
        assert!((fraction - 0.4).abs() < 0.02, "{rows}: {fraction}");
        assert_eq!(mode, "H", "{rows} rows");
        let (mode, fraction) = planned(7);
        assert!((fraction - 3.0 / rows as f64).abs() < 1e-4);
        assert_eq!(mode, "L", "{rows} rows");
        // The planner sees the difference too.
        split_path(false);
        let cost = |tenant: i64| {
            index_scan_cost(&explain_lines(&format_sql(
                r#"
                    SELECT id
                    FROM %I
                    WHERE
                        tenant = %L
                    ORDER BY embedding <-> %L::VECTOR
                    LIMIT 3
                "#,
                &[
                    &case.table,
                    &tenant,
                    &vector_literal(&vectors[501]),
                ],
            )))
            .0
        };
        let (common, rare) = (cost(1), cost(7));
        assert!(common > rare, "{common} for half, {rare} for three");
        for (where_sql, mode) in
            [("tenant = 1", "h"), ("tenant = 7", "l")]
        {
            let exact = filtered_nearest_ids(
                case.table,
                where_sql,
                &vectors[501],
                3,
                true,
            );
            let found = filtered_nearest_ids(
                case.table,
                where_sql,
                &vectors[501],
                3,
                false,
            );
            assert_eq!(found, exact, "{rows}, {where_sql}");
            assert_eq!(last_scan_mode(), mode, "{rows}, {where_sql}");
        }
    }
}

/// Three tenants in turn.
fn split_tenant(i: usize) -> Option<i64> {
    Some(i as i64 % 3)
}

/// A count of the filter values that stops leaves a flat index its
/// one exact list, for the next VACUUM. One split before is split on:
/// searches go by the older count.
#[pg_test]
fn a_count_that_stops_holds_up_only_the_first_split() {
    install_am_opclasses();
    let vectors = gaussian_mixture(191, 9_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 10,
        tenant: Some(split_tenant),
        options: "seed = 7",
        ..SplitCase::new("split_count_stops")
    };
    let index = case.index();
    let oid = case.build(&vectors[..5_000]);
    // Room for fewer values than there are, and none on disk.
    run_sql("SET maintenance_work_mem = '64kB'");
    let stopped = |lists: u32| {
        run_sql("SET temp_file_limit = 0");
        let (done, reports) = capture_reports(|| {
            crate::am::test_vacuum_cleanup(oid, false)
        });
        run_sql("RESET temp_file_limit");
        let warning = reports
            .iter()
            .find(|r| {
                r.message
                    .contains("counting the filter values stopped")
            })
            .unwrap_or_else(|| panic!("no WARNING: {reports:?}"));
        assert!(
            warning.message.contains("temp_file_limit"),
            "{warning:?}"
        );
        assert!(
            warning.hint.contains("maintenance_work_mem"),
            "{warning:?}"
        );
        assert_eq!(done.splits > 0, lists > 1, "{done:?}");
        // The sort's memory went with its subtransaction.
        assert_eq!(
            Spi::get_one::<i64>(
                "SELECT count(*) FROM pg_backend_memory_contexts \
                 WHERE name LIKE 'TupleSort%'"
            ),
            Ok(Some(0))
        );

        warning.detail.clone()
    };

    let detail = stopped(1);
    assert!(detail.contains("keeps its one list"), "{detail}");
    assert!(index_meta(&index).is_flat());

    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.splits > 0, "{done:?}");
    let lists = index_meta(&index).n_lists;

    case.insert(&vectors, 5_000, 9_000);
    let detail = stopped(lists);
    assert!(detail.contains("split all the same"), "{detail}");
    assert!(index_meta(&index).n_lists > lists);
    assert_eq!(split_rows(oid), 9_000);
}

/// Rows that come while VACUUM counts the filter values are ones the
/// count missed: they shrink a key's share, never raise it.
#[pg_test]
fn rows_inserted_during_a_count_are_missed_not_lost() {
    install_am_opclasses();
    let vectors = gaussian_mixture(197, 4_500, 8, 10, 2.0);
    let case = SplitCase {
        built: 10,
        tenant: Some(|_| Some(1)),
        options: "seed = 7",
        ..SplitCase::new("split_count_races")
    };
    let oid = case.build(&vectors[..2_000]);
    // Leaves a stamp, which the next VACUUM asks about after it has
    // surveyed the lists and before it counts.
    let done = crate::am::test_vacuum_cleanup(oid, false);
    assert!(done.splits > 0, "{done:?}");
    case.insert(&vectors, 2_000, 4_000);

    let mut done = crate::engine::split::Outcome::default();
    let asked = std::cell::Cell::new(0);
    crate::am::test_with_heap(oid, |index, heap| {
        crate::engine::split::maintain_with(
            index,
            heap,
            |_| {
                asked.set(asked.get() + 1);
                case.insert(&vectors, 4_000, 4_500);

                false
            },
            &mut done,
        )
    });
    assert_eq!(asked.get(), 1, "premise: rows came once");
    assert!(done.splits > 0, "{done:?}");

    let planned = split_with(oid, |index, meta| {
        crate::engine::scan::plan::filtered_mode(index, meta, Some(1))
    });
    // 4,000 counted, 500 missed.
    assert!(
        (planned.fraction - 4_000.0 / 4_500.0).abs() < 1e-6,
        "{planned:?}"
    );
}

/// VACUUM writes its counts over a stats page only: not over a
/// damaged one, which stops the count, nor over another page.
#[pg_test]
fn a_count_is_written_over_a_stats_page_only() {
    use crate::engine::{metapage::STATS_BLOCK, stats};

    install_am_opclasses();
    let vectors = gaussian_mixture(193, 2_000, 8, 10, 2.0);
    let case = SplitCase {
        built: 10,
        tenant: Some(split_tenant),
        options: "seed = 7",
        ..SplitCase::new("split_bad_stats")
    };
    let index = case.index();
    let oid = case.build(&vectors);
    // The metapage, the directory and a list.
    for block in [0, 2, 3] {
        let error = error_of(|| {
            split_with(oid, |index, _| {
                let counts = stats::read(index, STATS_BLOCK);
                stats::rewrite(index, block, &counts);
            })
        });
        assert_sql_error(
            &error,
            "XX002",
            &[&format!("corrupt stats page at block {block}")],
        );
    }

    split_with(oid, |index, _| {
        stats::test_corrupt_n_entries(index, STATS_BLOCK, 999)
    });
    let (done, warnings) = capture_level(pg_sys::WARNING, || {
        crate::am::test_vacuum_cleanup(oid, false)
    });
    assert!(
        warnings.iter().any(|w| w.contains("corrupt stats page")),
        "{warnings:?}"
    );
    assert_eq!(done.splits, 0, "{done:?}");
    assert!(index_meta(&index).is_flat());
    let error = error_of(|| {
        split_with(oid, |index, _| {
            stats::read(index, STATS_BLOCK);
        })
    });
    assert_sql_error(&error, "XX002", &["n_entries 999"]);
}

/// An error out of the maintenance itself is a WARNING of the VACUUM,
/// whose transaction goes on.
#[pg_test]
fn an_error_in_the_maintenance_leaves_the_vacuum() {
    install_am_opclasses();
    let vectors = gaussian_mixture(173, 1_000, 8, 10, 2.0);
    let case = SplitCase::new("split_stopped");
    let oid = case.build(&vectors);
    // `next_chain_id`, in the payload, which the sweep before the
    // maintenance does not read.
    split_with(oid, |index, _| {
        crate::engine::metapage::test_write_u32(index, 88, 1)
    });

    let ((), said) = capture_reports(|| {
        vacuum_pass(&case.index(), case.table, true)
    });

    let warned = said
        .iter()
        .find(|r| r.message.contains("list maintenance stopped"))
        .unwrap_or_else(|| panic!("no WARNING: {said:?}"));
    assert!(warned.detail.contains("SQLSTATE XX002"), "{warned:?}");
    assert_eq!(Spi::get_one::<i32>("SELECT 1"), Ok(Some(1)));
}

/// An open cursor whose own session loads the split directory goes on
/// with the one it began with: each row once.
#[pg_test]
fn a_cursor_keeps_its_directory_when_its_session_reads_a_new_one() {
    install_am_opclasses();
    let vectors = gaussian_mixture(179, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_own_cursor");
    let oid = case.build(&vectors);
    split_path(false);
    Spi::run(
        "SET enable_sort = off; SET cubelet.iterative_scan = \
         relaxed_order; SET cubelet.scan_fraction = 0.05",
    )
    .expect("scan a list or two a batch");
    let ids = Spi::connect(|client| {
        let mut cursor = client.open_cursor(
            r#"
                SELECT id
                FROM split_own_cursor
                ORDER BY embedding <-> $1::VECTOR
            "#,
            &[vector_literal(&vectors[0]).into()],
        );
        let mut fetch = |n| -> Vec<i64> {
            cursor
                .fetch(n)
                .expect("fetch")
                .map(|row| row.get::<i64>(1).unwrap().unwrap())
                .collect()
        };
        let mut ids = fetch(5);
        let done = crate::am::test_vacuum_cleanup(oid, false);
        assert!(done.splits > 0, "{done:?}");
        split_with(oid, |index, meta| {
            crate::engine::scan::cached_directory(index, meta);
        });
        ids.extend(fetch(5_000));

        ids
    });
    Spi::run(
        "RESET enable_sort; RESET cubelet.iterative_scan; RESET \
         cubelet.scan_fraction; SET enable_seqscan = on",
    )
    .expect("restore the settings");

    let unique: std::collections::HashSet<&i64> =
        ids.iter().collect();
    assert_eq!(unique.len(), ids.len(), "a row returned twice");
    assert_eq!(ids.len(), vectors.len());
}

/// A directory page whose header is damaged is refused before a new
/// entry is put on it: with no room behind its entries, the record
/// would clear the memory after the page. The lists stay in use.
#[pg_test]
fn a_damaged_directory_page_takes_no_new_entry() {
    install_am_opclasses();
    let vectors = gaussian_mixture(181, 4_000, 8, 40, 2.0);
    for (table, lower) in
        [("split_no_room", false), ("split_short_page", true)]
    {
        let case = SplitCase::new(table);
        let oid = case.build(&vectors);
        let lists = index_meta(&case.index()).n_lists;
        let largest = split_largest(oid);
        let center = split_centroid(oid, largest);
        split_with(oid, |index, meta| {
            crate::engine::split::test_damage_directory(
                index, meta, lower,
            )
        });

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert_eq!(done.splits, 0, "{done:?}");
        assert!(!done.failed.is_empty());
        for failure in &done.failed {
            let code = crate::guard::sqlstate(failure.caught.code);
            assert_eq!(code, "XX002", "{failure:?}");
        }
        assert_eq!(index_meta(&case.index()).n_lists, lists);
        let took = split_insert_one(&case, oid, 9_999, &center);
        assert_eq!(took, largest);
        assert_eq!(split_rows(oid), vectors.len() + 1);
    }
}

/// ANALYZE calls the cleanup too, and splits nothing.
#[pg_test]
fn analyze_splits_no_list() {
    let conninfo = split_db("cubelet_split_analyze", 500);
    dblink_exec(&conninfo, &split_rows_sql(501, 4_000));
    let before = split_lists(&conninfo);

    dblink_exec(&conninfo, "ANALYZE grown");

    assert_eq!(split_lists(&conninfo), before);
    dblink_exec(&conninfo, "VACUUM grown");
    assert!(split_lists(&conninfo) > before);
    split_drop_db("cubelet_split_analyze");
}

/// A metapage that names another column than the index's is corrupt:
/// a row's number read as a vector would be a wild pointer.
#[pg_test]
fn a_damaged_column_number_is_a_corrupt_index() {
    install_am_opclasses();
    let vectors = gaussian_mixture(191, 600, 8, 10, 2.0);
    let case = SplitCase {
        tenant: Some(|i| Some(i as i64 % 3)),
        ..SplitCase::new("split_bad_column")
    };
    let oid = case.build(&vectors);
    split_path(false);
    let query = format_sql(
        r#"
            SELECT id
            FROM split_bad_column
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 1
        "#,
        &[&vector_literal(&vectors[0])],
    );
    for (filter, right, wrongs) in
        [(false, 2, [0, 1, -7]), (true, 3, [0, 2, 99])]
    {
        let set = |attnum| {
            split_with(oid, |index, _| {
                crate::engine::metapage::test_set_attnum(
                    index, filter, attnum,
                )
            })
        };
        for wrong in wrongs {
            set(wrong);
            let scan = sql_error(&query);
            assert_sql_error(&scan, "XX002", &["column"]);
            let vacuum = error_of(|| {
                crate::am::test_vacuum_cleanup(oid, false);
            });
            assert_sql_error(&vacuum, "XX002", &["column"]);
            // Not `split_with`: it reads the damaged metapage.
            let open = open_index_oid(oid);
            crate::engine::metapage::test_set_attnum(
                open.index(),
                filter,
                right,
            );
        }
    }
    Spi::run(&query).expect("the right columns");
    Spi::run("SET enable_seqscan = on").expect("restore seqscan");
}

/// A metapage that names another type than the filter column's is
/// corrupt: an integer read as a text would be a wild pointer.
#[pg_test]
fn a_damaged_filter_kind_is_a_corrupt_index() {
    install_am_opclasses();
    let vectors = gaussian_mixture(211, 600, 8, 10, 2.0);
    let case = SplitCase {
        tenant: Some(|i| Some(i as i64 % 3)),
        ..SplitCase::new("split_bad_kind")
    };
    let oid = case.build(&vectors);
    let insert = || {
        Spi::run_with_args(
            r#"
                INSERT INTO split_bad_kind (id, embedding, tenant)
                VALUES
                    (9999, $1::VECTOR, 1)
            "#,
            &[vector_literal(&vectors[0]).into()],
        )
    };
    let set = |kind| {
        let open = open_index_oid(oid);
        crate::engine::metapage::test_write_filter_kind(
            open.index(),
            kind,
        );
    };
    // `tenant` is a BIGINT, 3: none, an int4 and a text.
    for wrong in [0, 2, 4] {
        set(wrong);
        let error = error_of(|| {
            insert().expect("an ERROR, not an SpiError");
        });
        assert_sql_error(
            &error,
            "XX002",
            &["filter kind", "of type int8"],
        );
    }
    set(3);
    insert().expect("the right kind");
}

/// The nearest row of `table` to `vector` with `tenant` `value` is
/// `want`, by a scan of the index.
fn split_filter_finds(
    table: &str,
    value: &str,
    vector: &[f32],
    want: i64,
) {
    let query = format_sql(
        r#"
            SELECT id
            FROM %I
            WHERE
                tenant = %L
            ORDER BY embedding <-> %L::VECTOR
            LIMIT 1
        "#,
        &[&table, &value, &vector_literal(vector)],
    );
    split_path(false);
    let plan = explain_lines(&query);
    let found = Spi::get_one::<i64>(&query);
    Spi::run("SET enable_seqscan = on").expect("restore seqscan");
    let scan = format!("Index Scan using {table}_idx");
    assert!(plan.iter().any(|l| l.contains(&scan)), "{plan:?}");
    assert!(
        plan.iter().any(|l| l.contains("Index Cond: (")),
        "{plan:?}"
    );
    assert_eq!(found, Ok(Some(want)), "{table}");
}

/// An index on each type a filter column may have, a domain too, one
/// named as another type is: it takes inserts, finds them by the
/// filter, and is built again.
#[pg_test]
fn every_filter_type_builds_and_reads_back() {
    install_am_opclasses();
    run_sql("CREATE SCHEMA split_types");
    run_sql("CREATE DOMAIN split_types.int4 AS BIGINT");
    run_sql("CREATE DOMAIN split_types.name AS VARCHAR(20)");
    let vectors = gaussian_mixture(227, 600, 8, 10, 2.0);
    // Past 32 bits: a value cut to them would match no row.
    for (table, ty, value) in [
        ("split_int2", "SMALLINT", "7"),
        ("split_int4", "INTEGER", "70000"),
        ("split_int8", "BIGINT", "5000000001"),
        ("split_text", "TEXT", "seven"),
        ("split_varchar", "VARCHAR(20)", "seven"),
        ("split_dom_int", "split_types.int4", "5000000001"),
        ("split_dom_text", "split_types.name", "seven"),
    ] {
        // `ty` is one of the literals above.
        run_sql(&format_sql(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(8),
                    tenant %s
                )
            "#,
            &[&table, &ty],
        ));
        insert_more_vectors(table, &vectors, 0, vectors.len());
        // `ty` again: a TEXT argument is cast to the column's type.
        Spi::run_with_args(
            &format_sql(
                r#"
                    UPDATE %I
                    SET
                        tenant = $1::%s
                    WHERE
                        id %% 2 = 0
                "#,
                &[&table, &ty],
            ),
            &[value.into()],
        )
        .expect("a tenant for every other row");
        // Its check of the type, then the build's.
        Spi::run_with_args(
            r#"
                SELECT cubelet.create_index(
                    $1::REGCLASS,
                    'embedding',
                    metric => 'l2',
                    filter_column => 'tenant',
                    index_name => $2
                )
            "#,
            &[table.into(), format!("{table}_idx").into()],
        )
        .expect("create_index");
        let insert = |id: i64| {
            Spi::run_with_args(
                &format_sql(
                    r#"
                        INSERT INTO %I
                        VALUES
                            ($1, $2::VECTOR, $3::%s)
                    "#,
                    &[&table, &ty],
                ),
                &[
                    id.into(),
                    vector_literal(&vectors[0]).into(),
                    value.into(),
                ],
            )
            .expect("a row with a tenant")
        };
        insert(9_999);
        // Row 1 is as near, but has no `tenant`.
        split_filter_finds(table, value, &vectors[0], 9_999);

        // Flat so far; with lists, the build stores the values.
        let index = format!("{table}_idx");
        assert!(index_meta(&index).is_flat(), "{table}");
        run_sql(&format_sql(
            "ALTER INDEX %I SET (small_n_threshold = 100)",
            &[&index],
        ));
        run_sql(&format_sql("REINDEX INDEX %I", &[&index]));
        assert!(!index_meta(&index).is_flat(), "{table}");
        split_filter_finds(table, value, &vectors[0], 9_999);
        run_sql(&format_sql(
            "DELETE FROM %I WHERE id = 9999",
            &[&table],
        ));
        insert(10_000);
        split_filter_finds(table, value, &vectors[0], 10_000);
    }
}

/// A filter column changed to a domain over its type keeps the index
/// as it is, with no rebuild: still a healthy one, and REINDEX builds
/// it again.
#[pg_test]
fn a_filter_column_made_a_domain_keeps_its_index() {
    install_am_opclasses();
    let vectors = gaussian_mixture(223, 600, 8, 10, 2.0);
    let case = SplitCase {
        tenant: Some(|i| Some(i as i64 % 3)),
        ..SplitCase::new("split_domain")
    };
    let oid = case.build(&vectors);
    let file = split_with(oid, |index, _| index.relfilenode());

    Spi::run("CREATE DOMAIN split_tenant AS BIGINT")
        .expect("create domain");
    Spi::run(
        "ALTER TABLE split_domain ALTER COLUMN tenant TYPE \
         split_tenant",
    )
    .expect("change the type");

    let oid = split_oid(&case.index());
    let kept = split_with(oid, |index, _| index.relfilenode());
    assert_eq!(kept, file, "not rebuilt");
    Spi::run_with_args(
        r#"
            INSERT INTO split_domain (id, embedding, tenant)
            VALUES
                (9999, $1::VECTOR, 2)
        "#,
        &[vector_literal(&vectors[0]).into()],
    )
    .expect("insert");
    split_filter_finds("split_domain", "2", &vectors[0], 9_999);
    assert_eq!(split_rows(oid), vectors.len() + 1);

    Spi::run("REINDEX INDEX split_domain_idx").expect("reindex");
    split_filter_finds("split_domain", "2", &vectors[0], 9_999);
}

/// An error that is not the list's, a full disk, does not make it
/// wait: the next VACUUM splits it. The WARNING says so.
#[pg_test]
fn a_list_a_full_disk_stopped_is_split_by_the_next_vacuum() {
    install_am_opclasses();
    let vectors = gaussian_mixture(193, 1_000, 8, 10, 2.0);
    // One list: no other's split stamps the pages.
    let case = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_disk_full")
    };
    let oid = case.build(&vectors);
    let failing = split_largest(oid);
    let chain = split_chain(oid, failing);
    let rows = split_longest(oid);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((failing, PgSqlErrorCode::ERRCODE_DISK_FULL)));

    let (done, said) = capture_reports(|| {
        crate::am::test_vacuum_cleanup(oid, false)
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_eq!(
        split_steps(&done),
        [(chain, crate::engine::split::Step::Split)]
    );
    let warned = split_warning(&said);
    assert!(warned.detail.contains("the next VACUUM"), "{warned:?}");
    assert!(!warned.detail.contains("grown"), "{warned:?}");
    assert_eq!(split_tried(oid, failing), 0);
    assert_eq!(done.splits, 0, "{done:?}");
    assert!(split_state(oid).recycle.is_some());
    assert_eq!(split_longest(oid), rows);
    let next = crate::am::test_vacuum_cleanup(oid, true);
    assert!(next.freed > 0, "the stopped split's pages: {next:?}");
    assert!(next.splits > 0 && next.failed.is_empty(), "{next:?}");
    assert!(split_longest(oid) < rows);
    assert_eq!(split_rows(oid), vectors.len());
}

/// The WARNING of a split that stopped.
fn split_warning(said: &[LogReport]) -> &LogReport {
    split_said(said, "the split of the list")
}

/// The report whose message holds `part`.
fn split_said<'a>(
    said: &'a [LogReport],
    part: &str,
) -> &'a LogReport {
    said.iter()
        .find(|r| r.message.contains(part))
        .unwrap_or_else(|| panic!("no {part:?}: {said:?}"))
}

/// A cancel in a later list does not lose the WARNING of an earlier
/// one's error: that list now waits, and nothing else would say why.
#[pg_test]
fn a_cancel_keeps_the_warnings_before_it() {
    install_am_opclasses();
    let vectors = gaussian_mixture(197, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_warned");
    let oid = case.build(&vectors);
    // The largest is split first.
    let failing = split_largest(oid);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((failing, PgSqlErrorCode::ERRCODE_DATA_CORRUPTED)));
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, _| {
            if entry != failing {
                crate::errors::error_with_code(
                    PgSqlErrorCode::ERRCODE_QUERY_CANCELED,
                    "a test cancelled the VACUUM".to_string(),
                    None,
                    None,
                )
            }
        },
    )));

    let (error, said) = capture_reports(|| {
        error_of(|| {
            crate::am::test_vacuum_cleanup(oid, false);
        })
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    crate::engine::split::TEST_ROUND.set(None);
    assert_sql_error(&error, "57014", &["a test cancelled"]);
    let warned = split_warning(&said);
    assert!(warned.detail.contains("grown a quarter"), "{warned:?}");
    assert!(split_tried(oid, failing) > 0);
}

/// A failed split's rollback ends the backend's progress report: it
/// begins again, so `pg_stat_progress_vacuum` keeps the VACUUM.
#[pg_test]
fn a_failed_split_keeps_the_vacuums_progress() {
    use pg_sys::ProgressCommandType::PROGRESS_COMMAND_VACUUM;

    install_am_opclasses();
    let vectors = gaussian_mixture(199, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("split_progress");
    let oid = case.build(&vectors);
    crate::engine::split::TEST_FAIL_SPLIT.set(Some((
        split_largest(oid),
        PgSqlErrorCode::ERRCODE_DATA_CORRUPTED,
    )));
    // As a parallel VACUUM's worker does while the list is split.
    crate::engine::split::TEST_MID_ROUND.set(Some(Box::new(
        |_, _| {
            // SAFETY: this backend's own report.
            unsafe { pg_sys::pgstat_progress_update_param(4, 5) }
        },
    )));
    // SAFETY: this backend's own report, ended below.
    unsafe {
        pg_sys::pgstat_progress_start_command(
            PROGRESS_COMMAND_VACUUM,
            oid,
        );
        pg_sys::pgstat_progress_update_param(3, 77);
    }

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    // SAFETY: this backend's own status entry, which only it writes.
    let kept = unsafe {
        let entry = pg_sys::MyBEEntry;
        let kept = (
            (*entry).st_progress_command,
            (*entry).st_progress_command_target,
            (*entry).st_progress_param[3],
            (*entry).st_progress_param[4],
        );
        pg_sys::pgstat_progress_end_command();
        kept
    };
    assert_eq!(done.failed.len(), 1, "{done:?}");
    assert_eq!(kept, (PROGRESS_COMMAND_VACUUM, oid, 77, 5));
}

/// Each list's pages and rows, by entry.
fn split_sizes(oid: pg_sys::Oid) -> Vec<(usize, usize)> {
    split_with(oid, |index, meta| {
        let mut sizes = Vec::new();
        for (list, _, _, n, _) in
            crate::engine::vacuum::debug_list_pages(index, meta)
        {
            let list = list as usize;
            if sizes.len() <= list {
                sizes.resize(list + 1, (0, 0));
            }
            sizes[list].0 += 1;
            sizes[list].1 += n as usize;
        }

        sizes
    })
}

/// Deletes the rows `dead` picks, by their list and their place on
/// its page, and drops their records as a VACUUM of them does.
/// Returns how many.
fn split_delete(
    case: &SplitCase<'_>,
    oid: pg_sys::Oid,
    dead: impl Fn(usize, usize) -> bool,
) -> usize {
    let mut tids = Vec::new();
    split_with(oid, |index, meta| {
        for (list, _, _, _, on_page) in
            crate::engine::vacuum::debug_list_pages(index, meta)
        {
            tids.extend(
                on_page
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| dead(list as usize, *i))
                    .map(|(_, tid)| tid),
            );
        }
    });
    let gone: std::collections::HashSet<_> =
        tids.iter().map(|t| split_tid(t)).collect();
    Spi::run_with_args(
        &format_sql(
            r#"
                DELETE FROM %I
                WHERE
                    ctid = ANY($1::TEXT[]::TID[])
            "#,
            &[&case.table],
        ),
        &[tids.into()],
    )
    .expect("delete the rows");
    split_with(oid, |index, meta| {
        crate::engine::vacuum::bulk_delete(
            index,
            meta,
            crate::engine::vacuum::dead_set_predicate(gone.clone()),
        );
    });

    gone.len()
}

/// A fixture of two long lists, built with every row: none is ever
/// past its bound.
fn split_sparse_case(table: &str) -> SplitCase<'_> {
    SplitCase {
        built: 2_000,
        options: "n_lists = 2, small_n_threshold = 100, seed = 7",
        ..SplitCase::new(table)
    }
}

/// The records a list page of `oid` holds.
fn split_capacity(oid: pg_sys::Oid) -> usize {
    split_with(oid, |_, meta| {
        crate::engine::pages::Geometry::new(
            meta.format,
            meta.code_bytes(),
            false,
        )
        .capacity
    })
}

/// Lists most of whose rows a VACUUM dropped are copied onto full
/// pages: every row left is listed once with the code it had, the
/// old pages are freed past the stamp, and inserts take those.
#[pg_test]
fn a_sparse_list_is_rewritten_onto_full_pages() {
    install_am_opclasses();
    let vectors = gaussian_mixture(211, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse");
    let oid = case.build(&vectors);
    let full = split_capacity(oid);
    let long = split_sizes(oid);
    assert!(long.iter().all(|&(pages, _)| pages > 4), "{long:?}");
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let left = vectors.len() - gone;
    let mut kept = split_listed_tids(oid);
    assert_eq!(kept.len(), left);
    let blocks = || open_index_oid(oid).index().n_blocks();
    let before = index_meta(&case.index());

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert_eq!((done.compacted, done.splits), (2, 0), "{done:?}");
    assert!(done.failed.is_empty(), "{done:?}");
    let after = index_meta(&case.index());
    assert_ne!(after.generation, before.generation);
    assert_eq!(after.n_lists, before.n_lists);
    for (pages, rows) in split_sizes(oid) {
        assert_eq!(pages, rows.div_ceil(full), "{rows} rows");
    }
    let mut listed = split_listed_tids(oid);
    kept.sort();
    listed.sort();
    assert_eq!(listed, kept);
    rq_assert_pages_hold_reference_codes(
        &case.index(),
        case.table,
        RQ_L2,
        false,
        100,
        &[],
    );
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.recycle.is_some(), "the old chains wait");
    let recall = split_recall(
        case.table,
        "<->",
        &vectors,
        (0..vectors.len()).step_by(97),
    );
    assert!(recall >= 0.9, "recall@10 {recall}");

    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0 && past.compacted == 0, "{past:?}");
    let size = blocks();
    split_insert_into(case.table, oid, 0, 10_000, 3 * full as i64);
    assert_eq!(blocks(), size, "the inserts took freed pages");
    assert_eq!(split_rows(oid), left + 3 * full);
}

/// A list half full is left as it is; once a quarter full it is
/// rewritten, alone, and still waits to grow if it did.
#[pg_test]
fn a_list_half_full_is_not_rewritten() {
    install_am_opclasses();
    let vectors = gaussian_mixture(223, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_half");
    let oid = case.build(&vectors);
    let full = split_capacity(oid);
    let sizes = split_sizes(oid);
    assert!(sizes.iter().all(|&(pages, _)| pages > 4), "{sizes:?}");
    let every_other = |list: usize, i: usize| list == 0 && i % 2 == 1;
    let mut gone = split_delete(&case, oid, every_other);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.is_empty(), "{done:?}");
    assert_eq!(split_sizes(oid)[0].0, sizes[0].0);

    gone += split_delete(&case, oid, every_other);
    split_with(oid, |index, meta| {
        crate::engine::split::test_set_tried(index, meta, 0, 5);
    });
    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert_eq!(done.compacted, 1, "{done:?}");
    let now = split_sizes(oid);
    assert_eq!(now[0].0, now[0].1.div_ceil(full));
    assert_eq!(now[1], sizes[1]);
    assert_eq!(split_tried(oid, 0), 5);
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// Rows inserted into a list while it is rewritten are copied by the
/// next round: each is listed once, in the list they went to.
#[pg_test]
fn rows_inserted_during_a_rewrite_stay_in_the_list() {
    install_am_opclasses();
    let vectors = gaussian_mixture(227, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_insert");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let rounds = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = rounds.clone();
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            seen.set(seen.get().max(round));
            if round == 0 {
                let id = 10_000 + 10 * entry as i64;
                split_insert_into(
                    "split_sparse_insert",
                    oid,
                    entry,
                    id,
                    3,
                );
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(done.compacted, 2, "{done:?}");
    assert_eq!(rounds.get(), 1, "a round for the rows that came");
    assert_eq!(split_rows(oid), vectors.len() - gone + 6);
    let full = split_capacity(oid);
    for (pages, rows) in split_sizes(oid) {
        assert_eq!(pages, rows.div_ceil(full), "{rows} rows");
    }
    for entry in 0..2 {
        let near = split_nearest(
            case.table,
            "<->",
            &split_centroid(oid, entry),
            3,
            false,
        );
        let first = 10_000 + 10 * entry as i64;
        assert!(
            near.iter().all(|id| (first..first + 3).contains(id)),
            "list {entry}: {near:?}"
        );
    }
}

/// A list inserts keep ahead of is left as it is, with every row;
/// the pages its copy took are freed past the stamp, and the next
/// VACUUM rewrites it.
#[pg_test]
fn a_rewrite_inserts_keep_ahead_of_is_left_for_later() {
    install_am_opclasses();
    let vectors = gaussian_mixture(229, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_busy");
    let oid = case.build(&vectors);
    // The one sparse list: no other's publish stamps the pages.
    let gone =
        split_delete(&case, oid, |list, i| list == 0 && i % 8 != 0);
    let pages = split_sizes(oid);
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            let id = 10_000 + round as i64;
            split_insert_into("split_sparse_busy", oid, entry, id, 1);
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(
        (done.compacted, done.sparse_left),
        (0, 1),
        "{done:?}"
    );
    assert!(done.failed.is_empty(), "{done:?}");
    assert_eq!(split_sizes(oid)[0].0, pages[0].0, "as it was");
    assert_eq!(split_rows(oid), vectors.len() - gone + 100);
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.recycle.is_some());
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0, "{past:?}");
    assert_eq!(past.compacted, 1, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() - gone + 100);
}

/// A list all of whose rows are gone keeps one page, and takes the
/// rows that come.
#[pg_test]
fn a_list_emptied_whole_keeps_a_page_and_takes_inserts() {
    install_am_opclasses();
    let vectors = gaussian_mixture(233, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_empty");
    let oid = case.build(&vectors);
    let center = split_centroid(oid, 1);
    let gone = split_delete(&case, oid, |list, _| list == 1);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert_eq!(done.compacted, 1, "{done:?}");
    assert_eq!(split_sizes(oid)[1], (1, 0));
    assert_eq!(split_insert_one(&case, oid, 9_000, &center), 1);
    assert_eq!(split_sizes(oid)[1], (1, 1));
    assert_eq!(split_rows(oid), vectors.len() - gone + 1);
    let near = split_nearest(case.table, "<->", &center, 1, false);
    assert_eq!(near, [9_000]);
}

/// An error in one list's rewrite is a WARNING: the list stays as it
/// was, the others are rewritten, and the next VACUUM frees the
/// pages the copy took and rewrites the list.
#[pg_test]
fn an_error_in_one_rewrite_leaves_the_others() {
    install_am_opclasses();
    let vectors = gaussian_mixture(239, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_fails");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let pages = split_sizes(oid);
    let chain = split_chain(oid, 0);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((0, PgSqlErrorCode::ERRCODE_DATA_CORRUPTED)));

    let (done, said) = capture_reports(|| {
        crate::am::test_vacuum_cleanup(oid, false)
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_eq!(done.failed.len(), 1, "{done:?}");
    let failed = &done.failed[0];
    assert_eq!(failed.chain, chain);
    assert_eq!(failed.step, crate::engine::split::Step::Compact);
    assert_eq!(
        (done.compacted, done.sparse_left),
        (1, 1),
        "the other is rewritten: {done:?}"
    );
    let rewrite = format!(
        "the rewrite of the sparse list of chain {chain} stopped"
    );
    let warning = split_said(&said, &rewrite);
    assert!(
        warning.detail.starts_with(
            "SQLSTATE XX001; the VACUUM went on; the next VACUUM \
             tries again; it or a later one frees the pages this \
             one wrote."
        ),
        "{warning:?}"
    );
    assert_eq!(split_sizes(oid)[0].0, pages[0].0, "as it was");
    assert_eq!(split_rows(oid), vectors.len() - gone);
    let state = split_state(oid);
    assert!(!state.interrupted);
    assert!(state.recycle.is_some());

    let past = crate::am::test_vacuum_cleanup(oid, true);

    assert!(past.failed.is_empty(), "{past:?}");
    assert!(past.freed > 0 && past.compacted == 1, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// The list pages of `grown_idx`, the freed ones too.
fn split_blocks(conninfo: &str) -> i64 {
    dblink_i64(
        conninfo,
        r#"
            SELECT
                pg_relation_size('grown_idx')
                / current_setting('block_size')::BIGINT
        "#,
    )
}

/// Half the rows replaced, over and over, with a VACUUM each time:
/// inserts only append, so every round leaves emptied pages, which
/// the rewrites give back. The index stops growing, and lists each
/// row once.
#[pg_test]
fn an_index_whose_rows_are_replaced_stops_growing() {
    let conninfo = concurrent_db("cubelet_split_churn");
    dblink_exec(
        &conninfo,
        r#"
            CREATE TABLE grown (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16)
            )
            WITH (autovacuum_enabled = false)
        "#,
    );
    dblink_exec(&conninfo, &split_rows_sql(1, 4_000));
    dblink_exec(
        &conninfo,
        r#"
            CREATE INDEX grown_idx ON grown
            USING cubelet (embedding vector_l2_ops)
            WITH (n_lists = 4, small_n_threshold = 100, seed = 7)
        "#,
    );
    let built = split_blocks(&conninfo);
    let mut sizes = Vec::new();

    for round in 0..16i64 {
        let last = 4_000 + 2_000 * round;
        dblink_exec(
            &conninfo,
            &format_sql(
                "DELETE FROM grown WHERE id <= %L::BIGINT",
                &[&(last - 2_000)],
            ),
        );
        dblink_exec(
            &conninfo,
            &split_rows_sql(last + 1, last + 2_000),
        );
        dblink_exec(&conninfo, "VACUUM grown");
        sizes.push(split_blocks(&conninfo));
    }

    // Appended alone, the rows made it 8 times `built`:
    // a list is rewritten past twice its pages, and its old pages
    // stay until the VACUUM after.
    assert!(
        2 * sizes[15] <= 9 * built,
        "{built} pages, then {sizes:?}"
    );
    assert_eq!(split_lists(&conninfo), 4);
    assert_eq!(split_finds(&conninfo, 35_000), 35_000);
    assert_lists_every_row(&conninfo, "grown", "grown_idx");
    split_drop_db("cubelet_split_churn");
}

/// A rewrite that failed, the only one of its VACUUM: the next one
/// rewrites the list, whether or not it may free pages yet, and one
/// past the stamp frees the failed copy's and the old chain's.
#[pg_test]
fn a_failed_rewrite_alone_has_its_pages_freed() {
    install_am_opclasses();
    let vectors = gaussian_mixture(251, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_alone");
    let oid = case.build(&vectors);
    let gone =
        split_delete(&case, oid, |list, i| list == 0 && i % 8 != 0);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((0, PgSqlErrorCode::ERRCODE_DATA_CORRUPTED)));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_eq!(done.failed.len(), 1, "{done:?}");
    assert_eq!(
        (done.compacted, done.sparse_left),
        (0, 1),
        "{done:?}"
    );
    let state = split_state(oid);
    assert!(!state.interrupted);
    let stamp = state.recycle;
    assert!(stamp.is_some(), "the copy's pages wait");

    let next = crate::am::test_vacuum_cleanup(oid, false);

    assert!(next.failed.is_empty(), "{next:?}");
    assert_eq!(
        (next.compacted, next.sparse_left, next.freed),
        (1, 0, 0),
        "{next:?}"
    );
    assert_eq!(split_state(oid).recycle, stamp, "not moved");

    let past = crate::am::test_vacuum_cleanup(oid, true);

    assert!(past.freed > 0 && past.compacted == 0, "{past:?}");
    assert_eq!(split_state(oid).recycle, None);
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// A cancel in a rewrite ends the VACUUM with the flag set; the next
/// one frees the pages of the copy, which no snapshot saw, and
/// rewrites the list.
#[pg_test]
fn the_vacuum_after_a_cancelled_rewrite_repairs_and_rewrites() {
    install_am_opclasses();
    let vectors = gaussian_mixture(257, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_cancel");
    let oid = case.build(&vectors);
    let gone =
        split_delete(&case, oid, |list, i| list == 0 && i % 8 != 0);
    let pages = split_sizes(oid);
    crate::engine::split::TEST_FAIL_SPLIT
        .set(Some((0, PgSqlErrorCode::ERRCODE_QUERY_CANCELED)));

    let error = error_of(|| {
        crate::am::test_vacuum_cleanup(oid, false);
    });

    crate::engine::split::TEST_FAIL_SPLIT.set(None);
    assert_sql_error(&error, "57014", &["a test failed"]);
    let state = split_state(oid);
    assert!(state.interrupted);
    assert_eq!(state.recycle, None, "nothing was published");
    assert_eq!(split_sizes(oid), pages);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.repaired && done.freed > 0, "{done:?}");
    assert_eq!((done.compacted, done.sparse_left), (1, 0));
    let state = split_state(oid);
    assert!(!state.interrupted && state.recycle.is_some());
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0 && past.compacted == 0, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// A rewrite published after an insert chose its list and before it
/// appends: the old chain is sealed, so the insert reads the
/// directory again and the row goes to the new chain, once. The old
/// one takes no record after.
#[pg_test]
fn an_insert_a_rewrite_overtakes_goes_to_the_new_chain() {
    install_am_opclasses();
    let vectors = gaussian_mixture(263, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_overtakes");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let (center, old) = split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);

        (directory.centroid(0).to_vec(), directory.chain(0))
    });
    let rows = split_sizes(oid)[0].1;
    let rewritten = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = rewritten.clone();
    crate::engine::insert::TEST_BEFORE_APPEND.set(Some(Box::new(
        move || {
            let done = crate::am::test_vacuum_cleanup(oid, false);
            assert!(done.failed.is_empty(), "{done:?}");
            seen.set(done.compacted);
        },
    )));

    let took = split_insert_one(&case, oid, 10_000, &center);

    assert_eq!((rewritten.get(), took), (2, 0));
    assert_ne!(split_chain(oid, 0), old.id, "list 0 was rewritten");
    assert_eq!(split_sizes(oid)[0].1, rows + 1);
    assert_eq!(split_rows(oid), vectors.len() - gone + 1);
    let near = split_nearest(case.table, "<->", &center, 1, false);
    assert_eq!(near, [10_000]);
    split_with(oid, |index, meta| {
        let code = vec![0; meta.code_bytes()];
        let record = crate::engine::pages::ListRecord {
            code: std::borrow::Cow::Borrowed(&code),
            rnorm: 1.0,
            dot: 1.0,
            rc: 0.0,
            tid: (0, 1),
            fval: 0,
            fnull: false,
        };
        // Found from its head, or from the page an insert ended on.
        for hint in [None, Some(old.head)] {
            let refused = crate::engine::insert::append_to_chain(
                index,
                old,
                hint,
                meta.format,
                meta.code_bytes(),
                meta.has_filter(),
                &record,
            );
            assert!(refused.is_err(), "{hint:?}");
        }
    });
    assert_eq!(split_rows(oid), vectors.len() - gone + 1);
}

/// A list past its bound is split, sparse or not: the split fills
/// its halves' pages, and nothing is left to rewrite.
#[pg_test]
fn a_sparse_list_past_its_bound_is_split_not_rewritten() {
    install_am_opclasses();
    let vectors = gaussian_mixture(269, 8_000, 8, 40, 2.0);
    let case = SplitCase::new("split_sparse_grown");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 4 != 0);
    let full = split_capacity(oid);
    let sparse = |oid| {
        split_sizes(oid)
            .into_iter()
            .filter(|&(pages, rows)| {
                pages > 2 * rows.div_ceil(full).max(1)
            })
            .count()
    };
    let before = sparse(oid);
    assert!(before > 0, "{:?}", split_sizes(oid));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(
        (done.compacted, done.sparse_left),
        (0, 0),
        "{done:?}"
    );
    assert_eq!(sparse(oid), 0, "{:?}", split_sizes(oid));
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// A directory page that is damaged takes no rewrite's entry: the
/// list keeps its chain and takes inserts.
#[pg_test]
fn a_damaged_directory_page_takes_no_rewrite() {
    install_am_opclasses();
    let vectors = gaussian_mixture(271, 2_000, 8, 2, 2.0);
    for (table, lower) in [
        ("split_sparse_no_room", false),
        ("split_sparse_short", true),
    ] {
        let case = split_sparse_case(table);
        let oid = case.build(&vectors);
        let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
        let chains = [split_chain(oid, 0), split_chain(oid, 1)];
        let center = split_centroid(oid, 0);
        split_with(oid, |index, meta| {
            crate::engine::split::test_damage_directory(
                index, meta, lower,
            )
        });

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert_eq!(done.compacted, 0, "{done:?}");
        assert_eq!(done.failed.len(), 2, "{done:?}");
        for failure in &done.failed {
            let code = crate::guard::sqlstate(failure.caught.code);
            assert_eq!(code, "XX002", "{failure:?}");
        }
        assert_eq!(
            [split_chain(oid, 0), split_chain(oid, 1)],
            chains,
            "{table}"
        );
        let took = split_insert_one(&case, oid, 9_999, &center);
        assert_eq!(took, 0);
        assert_eq!(split_rows(oid), vectors.len() - gone + 1);
    }
}

/// No rewrite of a run is published before its last list is copied
/// and the rows that came meanwhile are: each publish has every
/// session read the directory again, and one after another, quicker
/// than that read, would hold searches up until the last.
#[pg_test]
fn rewrites_are_published_together() {
    install_am_opclasses();
    let vectors = gaussian_mixture(277, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_together");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let before = index_meta(&case.index()).generation;
    let copied = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let seen = copied.clone();
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            let now = split_with(oid, |_, meta| meta.generation);
            seen.borrow_mut().push((entry, round, now - before));
            if round == 0 {
                let id = 10_000 + entry as i64;
                split_insert_into(
                    "split_sparse_together",
                    oid,
                    entry,
                    id,
                    1,
                );
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(done.compacted, 2, "{done:?}");
    assert_eq!(
        *copied.borrow(),
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    );
    assert_eq!(index_meta(&case.index()).generation, before + 2);
    assert_eq!(split_rows(oid), vectors.len() - gone + 2);
}

/// More lists than a run holds are rewritten in several, with the
/// directory read between one's publishes and the next one's copies:
/// searches get theirs then too.
#[pg_test]
fn sparse_lists_are_rewritten_in_runs() {
    install_am_opclasses();
    let vectors = gaussian_mixture(283, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_runs");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let mut kept = split_listed_tids(oid);
    let before = index_meta(&case.index()).generation;
    let steps = std::rc::Rc::new(std::cell::RefCell::new(vec![]));
    let seen = steps.clone();
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, _| {
            let now = split_with(oid, |_, meta| meta.generation);
            seen.borrow_mut().push(("copied", entry, now - before));
        },
    )));
    let seen = steps.clone();
    crate::engine::split::TEST_BEFORE_PUBLISH.set(Some(Box::new(
        move |entry| {
            let seen = seen.clone();
            crate::engine::scan::TEST_DIRECTORY_READ.set(Some(
                Box::new(move || {
                    seen.borrow_mut().push(("read after", entry, 1));
                }),
            ));
        },
    )));
    crate::engine::split::TEST_TOGETHER.set(Some(1));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_TOGETHER.set(None);
    crate::engine::split::TEST_BEFORE_PUBLISH.set(None);
    crate::engine::split::TEST_ROUND.set(None);
    crate::engine::scan::TEST_DIRECTORY_READ.set(None);
    assert_eq!(done.compacted, 2, "{done:?}");
    assert_eq!(
        steps.borrow()[..3],
        [("copied", 0, 0), ("read after", 0, 1), ("copied", 1, 1)]
    );
    let full = split_capacity(oid);
    for (pages, rows) in split_sizes(oid) {
        assert_eq!(pages, rows.div_ceil(full), "{rows} rows");
    }
    let mut listed = split_listed_tids(oid);
    kept.sort();
    listed.sort();
    assert_eq!(listed, kept);
    assert_eq!(listed.len(), vectors.len() - gone);
}

/// A cancel between two publishes of a run: the list published stays
/// so, the other as it was. The next VACUUM frees the pages of its
/// copy, not those of the published one's old chain, and rewrites
/// it.
#[pg_test]
fn a_cancel_between_publishes_loses_no_list() {
    install_am_opclasses();
    let vectors = gaussian_mixture(293, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_half");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let pages = split_sizes(oid);
    let chains = [split_chain(oid, 0), split_chain(oid, 1)];
    crate::engine::split::TEST_BEFORE_PUBLISH.set(Some(Box::new(
        |entry| {
            if entry == 1 {
                crate::errors::error_with_code(
                    PgSqlErrorCode::ERRCODE_QUERY_CANCELED,
                    "a test cancelled the publish".to_string(),
                    None,
                    None,
                )
            }
        },
    )));

    let error = error_of(|| {
        crate::am::test_vacuum_cleanup(oid, false);
    });

    crate::engine::split::TEST_BEFORE_PUBLISH.set(None);
    assert_sql_error(&error, "57014", &["a test cancelled"]);
    let state = split_state(oid);
    assert!(state.interrupted && state.recycle.is_some());
    assert_ne!(split_chain(oid, 0), chains[0], "published");
    assert_eq!(split_chain(oid, 1), chains[1], "as it was");
    let stamp = state.recycle;
    let sizes = split_sizes(oid);
    assert!(sizes[0].0 < pages[0].0, "{sizes:?} from {pages:?}");
    assert_eq!(sizes[1], pages[1]);
    assert_eq!(split_rows(oid), vectors.len() - gone);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.repaired && done.failed.is_empty(), "{done:?}");
    assert_eq!((done.compacted, done.sparse_left), (1, 0));
    let full = split_capacity(oid);
    let copy = pages[1].1.div_ceil(full);
    assert_eq!(done.freed as usize, copy, "the copy's alone");
    // Its stamp made now: the cancel came before. Another test may
    // have taken a transaction id since.
    assert!(split_state(oid).recycle >= stamp, "still waits");
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert_eq!(past.freed as usize, pages[0].0 + pages[1].0);
    assert_eq!(past.compacted, 0, "{past:?}");
    assert_eq!(split_rows(oid), vectors.len() - gone);
}

/// A full disk, whether a copy or a publish meets it, stops the
/// rewrites with one WARNING: every list is as it was, and counted
/// as left. A VACUUM past the stamp frees the pages and rewrites
/// them.
#[pg_test]
fn a_full_disk_stops_the_rewrites() {
    install_am_opclasses();
    let vectors = gaussian_mixture(307, 2_000, 8, 2, 2.0);
    for (table, publish) in
        [("split_sparse_full", false), ("split_sparse_full_p", true)]
    {
        let case = split_sparse_case(table);
        let oid = case.build(&vectors);
        let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
        let pages = split_sizes(oid);
        if publish {
            crate::engine::split::TEST_BEFORE_PUBLISH.set(Some(
                Box::new(|_| {
                    crate::errors::error_with_code(
                        PgSqlErrorCode::ERRCODE_DISK_FULL,
                        "a test filled the disk".to_string(),
                        None,
                        None,
                    )
                }),
            ));
        } else {
            crate::engine::split::TEST_FAIL_SPLIT
                .set(Some((0, PgSqlErrorCode::ERRCODE_DISK_FULL)));
        }

        let done = crate::am::test_vacuum_cleanup(oid, false);

        crate::engine::split::TEST_BEFORE_PUBLISH.set(None);
        crate::engine::split::TEST_FAIL_SPLIT.set(None);
        assert_eq!(done.failed.len(), 1, "{table}: {done:?}");
        assert_eq!(
            (done.compacted, done.sparse_left),
            (0, 2),
            "{table}: {done:?}"
        );
        assert_eq!(split_sizes(oid), pages, "{table}: as they were");
        let state = split_state(oid);
        assert!(!state.interrupted && state.recycle.is_some());

        let past = crate::am::test_vacuum_cleanup(oid, true);

        assert!(past.freed > 0, "{table}: {past:?}");
        assert_eq!((past.compacted, past.sparse_left), (2, 0));
        assert_eq!(split_rows(oid), vectors.len() - gone);
    }
}

/// More rows each round than a page holds, and than the round before
/// copied: the rewrite gives up at the second catch-up of its
/// publish, not after every round.
#[pg_test]
fn a_rewrite_that_falls_behind_gives_up() {
    install_am_opclasses();
    let vectors = gaussian_mixture(311, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_behind");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let full = split_capacity(oid);
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            if entry == 0 {
                split_insert_into(
                    "split_sparse_behind",
                    oid,
                    entry,
                    100_000 * (round as i64 + 1),
                    ((round + 2) * full) as i64,
                );
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(
        (done.compacted, done.sparse_left),
        (1, 1),
        "{done:?}"
    );
    // After the copy, the two catch-ups before the publishes and the
    // publish's first.
    let came = (2 + 3 + 4 + 5) * full;
    assert_eq!(split_rows(oid), vectors.len() - gone + came);
}

/// Rows that came while the other lists had their turn do not stop a
/// rewrite, however many: more than a page holds and than the
/// catch-up before took.
#[pg_test]
fn rows_that_come_during_the_copies_do_not_stop_a_rewrite() {
    install_am_opclasses();
    let vectors = gaussian_mixture(281, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_sparse_burst");
    let oid = case.build(&vectors);
    let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
    let full = split_capacity(oid);
    let came = [1, 2 * full, 3 * full];
    crate::engine::split::TEST_ROUND.set(Some(Box::new(
        move |entry, round| {
            if entry == 0 && round < came.len() {
                split_insert_into(
                    "split_sparse_burst",
                    oid,
                    entry,
                    100_000 * (round as i64 + 1),
                    came[round] as i64,
                );
            }
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    crate::engine::split::TEST_ROUND.set(None);
    assert_eq!(
        (done.compacted, done.sparse_left),
        (2, 0),
        "{done:?}"
    );
    assert_eq!(
        split_rows(oid),
        vectors.len() - gone + came.iter().sum::<usize>()
    );
}

/// A full disk at the second list's copy: the first is published if
/// it is whole, and left, with no copy or WARNING more, if a row came
/// since.
#[pg_test]
fn a_full_disk_leaves_whole_copies_to_publish() {
    install_am_opclasses();
    let vectors = gaussian_mixture(313, 2_000, 8, 2, 2.0);
    for (table, came) in
        [("split_sparse_whole", 0), ("split_sparse_short", 1)]
    {
        let case = split_sparse_case(table);
        let oid = case.build(&vectors);
        let gone = split_delete(&case, oid, |_, i| i % 8 != 0);
        crate::engine::split::TEST_ROUND.set(Some(Box::new(
            move |entry, round| {
                assert_eq!(round, 0, "no catch-up");
                if entry == 0 {
                    split_insert_into(table, oid, 0, 10_000, came);
                }
            },
        )));
        crate::engine::split::TEST_FAIL_SPLIT
            .set(Some((1, PgSqlErrorCode::ERRCODE_DISK_FULL)));

        let done = crate::am::test_vacuum_cleanup(oid, false);

        crate::engine::split::TEST_FAIL_SPLIT.set(None);
        crate::engine::split::TEST_ROUND.set(None);
        assert_eq!(done.failed.len(), 1, "{table}: {done:?}");
        assert_eq!(
            (done.compacted, done.sparse_left),
            if came == 0 {
                (1, 1)
            } else {
                (0, 2)
            },
            "{table}: {done:?}"
        );
        assert!(split_state(oid).recycle.is_some());
        let rows = vectors.len() - gone + came as usize;
        assert_eq!(split_rows(oid), rows);

        let past = crate::am::test_vacuum_cleanup(oid, true);

        assert!(past.freed > 0, "{table}: {past:?}");
        assert_eq!(past.sparse_left, 0, "{table}: {past:?}");
        assert_eq!(split_rows(oid), rows);
    }
}

/// Makes list `entry` sparse again: rows from id `from` on, then most
/// of all it has deleted.
fn split_make_sparse(
    case: &SplitCase<'_>,
    oid: pg_sys::Oid,
    entry: usize,
    from: i64,
) {
    let rows = 6 * split_capacity(oid) as i64;
    split_insert_into(case.table, oid, entry, from, rows);
    split_delete(case, oid, |list, i| list == entry && i % 8 != 0);
}

/// Takes a transaction id, so that a stamp made next is a later one,
/// and returns the id after it.
fn split_next_xid() -> u64 {
    let before = crate::pg::next_full_xid();
    let _: Result<(), _> = crate::guard::rolled_back_caught(|| {
        run_sql("CREATE TABLE split_takes_an_xid ()");
    });
    let after = crate::pg::next_full_xid();
    assert!(after > before, "premise: {before}, then {after}");

    after
}

/// A VACUUM past the stamps older than `next`, and no later one.
fn split_vacuum_before(
    oid: pg_sys::Oid,
    next: u64,
) -> crate::engine::split::Outcome {
    crate::am::test_vacuum_cleanup_past(oid, |xid| xid < next)
}

/// A list is rewritten in each VACUUM, though a snapshot is always
/// older than the last one's stamp, and each old chain is freed once
/// its own stamp is past, whatever was retired since.
#[pg_test]
fn each_retired_chain_waits_for_its_own_snapshots() {
    install_am_opclasses();
    let vectors = gaussian_mixture(317, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_own_stamp");
    let oid = case.build(&vectors);
    let mut retired = Vec::new();
    let mut first = None;
    for round in 0..3 {
        split_make_sparse(&case, oid, 0, 10_000 * (round + 1));
        let pages = split_sizes(oid)[0].0;

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert_eq!(
            (done.compacted, done.sparse_left, done.freed),
            (1, 0, 0),
            "{round}: {done:?}"
        );
        retired.push((pages, split_next_xid()));
        let oldest = split_state(oid).recycle;
        assert_eq!(oldest, *first.get_or_insert(oldest), "{round}");
    }
    let rows = split_rows(oid);

    for (round, &(pages, next)) in retired.iter().enumerate() {
        let done = split_vacuum_before(oid, next);

        assert_eq!(done.freed as usize, pages, "{round}: {done:?}");
        let oldest = split_state(oid).recycle.map(|xid| xid.get());
        let last = round + 1 == retired.len();
        assert_eq!(oldest.is_none(), last, "{round}");
        assert!(oldest.is_none_or(|xid| xid >= next), "{round}");
        assert_eq!(split_rows(oid), rows);
    }
}

/// The blocks and chain ids of the pages that nothing names and that
/// are not free.
fn split_dead(oid: pg_sys::Oid) -> Vec<(pg_sys::BlockNumber, u32)> {
    use crate::engine::{buffer::Lock, pages};

    split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        let mut live: std::collections::HashSet<u32> =
            crate::engine::chain::Walker::new(index)
                .dir_blocks(meta)
                .iter()
                .map(|dir| dir.chain)
                .chain([meta.centers_chain])
                .collect();
        live.extend(
            (0..directory.n_entries()).map(|i| directory.chain_id(i)),
        );

        (1..index.n_blocks())
            .filter(|&block| block != meta.stats_start)
            .filter_map(|block| {
                let page = index.read(block, Lock::Share);
                let id = pages::chain_id_of(page.contents())?;
                let free = pages::is_free(page.used_contents());

                (!free && !live.contains(&id)).then_some((block, id))
            })
            .collect()
    })
}

/// An error at the stamp of a list just split or rewritten: that is
/// done, and the WARNING says so. A scan may read the old chain, so
/// the VACUUM that finds it stamps it, and only one past that frees
/// it. Of the later splits each has its stamp.
#[pg_test]
fn a_retired_chain_without_a_stamp_gets_one() {
    install_am_opclasses();
    let vectors = gaussian_mixture(331, 2_000, 8, 10, 2.0);
    let split = SplitCase {
        built: 200,
        options: "n_lists = 1, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("split_no_stamp_s")
    };
    for (case, splits) in [
        (split_sparse_case("split_no_stamp_r"), false),
        (split, true),
    ] {
        let oid = case.build(&vectors);
        if !splits {
            split_make_sparse(&case, oid, 0, 10_000);
        }
        let chain = split_chain(oid, 0);
        let pages = split_sizes(oid)[0].0;
        let rows = split_rows(oid);
        crate::engine::split::TEST_FAIL_RETIRE.set(true);

        let (done, said) = capture_reports(|| {
            crate::am::test_vacuum_cleanup(oid, false)
        });

        assert_eq!(
            split_steps(&done),
            [(chain, crate::engine::split::Step::Retire)]
        );
        let warned = split_said(&said, "stamping the old pages");
        assert!(
            warned.detail.contains("was split or rewritten"),
            "{warned:?}"
        );
        if splits {
            assert!(done.splits > 1, "{done:?}");
        } else {
            assert_eq!((done.compacted, done.sparse_left), (1, 0));
        }
        let next = split_next_xid();

        let done = split_vacuum_before(oid, next);

        assert_eq!(done.freed > 0, splits, "the others: {done:?}");
        let dead = split_dead(oid);
        assert!(dead.iter().all(|&(_, id)| id == chain), "{dead:?}");
        assert_eq!(dead.len(), pages);
        let oldest = split_state(oid).recycle.map(|xid| xid.get());
        assert!(oldest.is_some_and(|xid| xid >= next), "{oldest:?}");

        let past = crate::am::test_vacuum_cleanup(oid, true);

        assert_eq!(past.freed as usize, pages, "{past:?}");
        assert_eq!(split_state(oid).recycle, None);
        assert_eq!(split_rows(oid), rows);
    }
}

/// A damaged retired tail holds nothing up: a stamp of the future is
/// made anew, and a page that ends before its stamp goes as one
/// without.
#[pg_test]
fn a_damaged_stamp_does_not_wait_for_ever() {
    use crate::engine::{
        buffer::{self, Image, Lock},
        pages,
    };

    install_am_opclasses();
    let vectors = gaussian_mixture(347, 2_000, 8, 2, 2.0);
    for (table, short) in
        [("split_future", false), ("split_short_tail", true)]
    {
        let case = split_sparse_case(table);
        let oid = case.build(&vectors);
        split_make_sparse(&case, oid, 0, 10_000);
        let pages = split_sizes(oid)[0].0;
        crate::am::test_vacuum_cleanup(oid, false);
        let dead = split_dead(oid);
        assert_eq!(dead.len(), pages);
        split_with(oid, |index, _| {
            for &(block, _) in &dead {
                let mut page = index.read(block, Lock::Exclusive);
                if pages::retired_of(page.contents()).is_none() {
                    continue;
                }
                buffer::write(
                    index,
                    [(&mut page, Image::Delta)],
                    |[image]| {
                        let stamp = if short {
                            0
                        } else {
                            u64::MAX
                        };
                        pages::retire_in_place(
                            image.contents_mut(),
                            stamp,
                        );
                        if short {
                            image.set_lower(
                                pages::CONTENTS_OFFSET
                                    + pages::RETIRED_OFFSET,
                            );
                        }
                    },
                );
            }
        });
        let next = split_next_xid();

        let done = split_vacuum_before(oid, next);

        assert!(done.failed.is_empty(), "{done:?}");
        let freed = if short {
            pages
        } else {
            0
        };
        assert_eq!(done.freed as usize, freed, "{table}");
        let next = split_next_xid();
        let past = split_vacuum_before(oid, next);
        assert_eq!(past.freed as usize, pages - freed, "{table}");
        assert_eq!(split_state(oid).recycle, None);
    }
}

/// Free pages the free space map lost, as a crash has it, and one
/// that was only added to the file are found again, and taken before
/// the index grows.
#[pg_test]
fn free_pages_the_map_lost_are_found_again() {
    install_am_opclasses();
    let vectors = gaussian_mixture(349, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_lost_map");
    let oid = case.build(&vectors);
    split_make_sparse(&case, oid, 0, 10_000);
    crate::am::test_vacuum_cleanup(oid, false);
    let free = crate::am::test_vacuum_cleanup(oid, true).freed;
    assert!(free > 2, "premise: {free}");
    split_with(oid, |index, _| {
        let blocks = index.n_blocks();
        // Each taken from the map and let go unwritten; the last, for
        // want of more, new.
        for _ in 0..free {
            assert!(index.allocate().block() < blocks);
        }
        assert_eq!(index.allocate().block(), blocks);
        crate::engine::split::test_mark_interrupted(index);
    });

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert_eq!(done.freed, 1, "the new one: {done:?}");
    let blocks = || open_index_oid(oid).index().n_blocks();
    let before = blocks();
    let rows = free as i64 * split_capacity(oid) as i64;
    split_insert_into(case.table, oid, 0, 50_000, rows);
    assert_eq!(blocks(), before);
}

/// A free page that an insert takes as VACUUM looks at it stays the
/// insert's.
#[pg_test]
fn a_free_page_taken_meanwhile_is_not_freed() {
    install_am_opclasses();
    let vectors = gaussian_mixture(353, 2_000, 8, 2, 2.0);
    let case = split_sparse_case("split_taken");
    let oid = case.build(&vectors);
    split_make_sparse(&case, oid, 0, 10_000);
    crate::am::test_vacuum_cleanup(oid, false);
    let free = crate::am::test_vacuum_cleanup(oid, true).freed;
    assert!(free > 2, "premise: {free}");
    let taken = (i64::from(free) + 1) * split_capacity(oid) as i64;
    let rows = split_rows(oid) + taken as usize;
    split_with(oid, |index, _| {
        crate::engine::split::test_mark_interrupted(index)
    });
    // Every free page, so the one it looks at too.
    crate::engine::split::TEST_BEFORE_RECHECK.set(Some(Box::new(
        move || {
            split_insert_into("split_taken", oid, 0, 50_000, taken);
        },
    )));

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.repaired && done.failed.is_empty(), "{done:?}");
    assert_eq!(split_rows(oid), rows);
}

/// A seal that a failed publish left, on a page inserts went on from,
/// is not taken for the retired chain's stamp, whichever of the two
/// pages comes first in the index.
#[pg_test]
fn a_seal_inside_a_retired_chain_is_not_its_stamp() {
    install_am_opclasses();
    let vectors = gaussian_mixture(337, 2_000, 8, 2, 2.0);
    for (table, reused) in
        [("split_seal_before", false), ("split_seal_after", true)]
    {
        let case = split_sparse_case(table);
        let oid = case.build(&vectors);
        split_make_sparse(&case, oid, 0, 10_000);
        let mut pages = split_sizes(oid)[0].0;
        crate::am::test_vacuum_cleanup(oid, false);
        if reused {
            // The inserts take these, which come before the copy.
            crate::am::test_vacuum_cleanup(oid, true);
            pages = 0;
        }
        split_with(oid, |index, meta| {
            crate::engine::split::test_seal(index, meta, 0);
        });
        split_make_sparse(&case, oid, 0, 20_000);
        pages += split_sizes(oid)[0].0;
        let blocks: Vec<i64> = split_with(oid, |index, meta| {
            crate::engine::vacuum::debug_list_pages(index, meta)
                .into_iter()
                .filter(|page| page.0 == 0)
                .map(|page| page.1)
                .collect()
        });
        let (sealed, tail) = (blocks[0], blocks[blocks.len() - 1]);
        assert_eq!(sealed > tail, reused, "premise: {blocks:?}");
        let done = crate::am::test_vacuum_cleanup(oid, false);
        assert_eq!(done.compacted, 1, "{done:?}");
        let next = split_next_xid();
        // Has the next one look at the pages.
        split_with(oid, |index, _| {
            crate::engine::split::test_mark_interrupted(index)
        });

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert!(done.repaired && done.freed == 0, "{done:?}");
        let past = split_vacuum_before(oid, next);
        assert_eq!(past.freed as usize, pages, "no new stamp");
        assert_eq!(split_state(oid).recycle, None);
    }
}

/// A crash or a failover can lose the free space map, which is not
/// WAL-logged, and with it pages freed before: the next VACUUM finds
/// them.
#[pg_test]
fn a_vacuum_sees_by_itself_that_the_map_is_lost() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(10, 6_000, 8, 40);
    let case = SplitCase::new("split_lost_map");
    let oid = case.build(&vectors[..4_000]);
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);
    assert!(crate::am::test_vacuum_cleanup(oid, true).freed > 0);
    let open = open_index_oid(oid);
    let index = open.index();
    assert!(index.has_free_page(), "premise");
    index.test_lose_free_pages();
    assert!(!index.has_free_page(), "premise: lost");

    crate::am::test_vacuum_cleanup(oid, true);

    assert!(index.has_free_page(), "found again");
    let size = index.n_blocks();
    case.insert(&vectors, 4_000, 4_400);
    assert_eq!(index.n_blocks(), size, "the inserts took them");
}

/// Of a healthy index VACUUM does not think that pages were lost:
/// each that is not free is counted as used, so that it does not
/// read the whole index for them each time.
#[pg_test]
fn a_fresh_index_has_no_unused_page() {
    install_am_opclasses();
    let vectors = gaussian_mixture(54, 4_000, 8, 40, 2.0);
    for (table, tenant, groups) in [
        ("split_all_used", None, 1),
        (
            "split_all_used_by_groups",
            Some((|i| Some((i % 5) as i64)) as fn(usize) -> _),
            3,
        ),
    ] {
        let case = SplitCase {
            built: vectors.len(),
            tenant,
            ..SplitCase::new(table)
        };
        let oid = build_in_groups(&case, &vectors, groups);
        let open = open_index_oid(oid);
        assert_eq!(
            crate::engine::split::test_unused_pages(open.index()),
            0,
            "{table}"
        );
    }
}

/// A list that holds fewer records than a split has read of it is
/// corrupt, not a count below zero.
#[pg_test]
fn a_list_that_lost_records_under_a_split_is_corrupt() {
    install_am_opclasses();
    let vectors = gaussian_mixture(55, 1_000, 8, 10, 2.0);
    let oid = SplitCase::new("split_unread").build(&vectors);
    let error = error_of(move || {
        let open = open_index_oid(oid);
        crate::engine::split::test_unread(open.index(), 1_001);
    });
    assert_sql_error(&error, "XX002", &["fewer records"]);
}
