// =========================================================================
// The native engine's build (`engine::build`): memory, the k-means
// sample, the sorts, calibration's fallbacks.
// =========================================================================

/// A build logs its phases at DEBUG1, and nothing new at NOTICE.
#[pg_test]
fn build_logs_phases_at_debug1() {
    install_am_opclasses();
    let table = "build_phases";
    let dim = 16;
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
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(3, 2_000, dim, 8),
    );

    let prefix = "pg_cubelet: build phases: ";
    let phase_lines = |elevel: u32, threshold: u32| {
        let (_, messages) = capture_level(elevel, || {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = %L, seed = \
                 3)",
                &[&format!("{table}_idx"), &table, &threshold],
            ))
            .expect("create index");
        });
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop index");
        messages
            .into_iter()
            .filter(|m| m.starts_with(prefix))
            .collect::<Vec<_>>()
    };
    let names = |line: &str| -> Vec<String> {
        line.trim_start_matches(prefix)
            .split(", ")
            .map(|part| part.split(' ').next().unwrap().to_string())
            .collect()
    };

    assert!(
        phase_lines(pg_sys::NOTICE, 100).is_empty(),
        "logged at NOTICE"
    );

    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let clustered = phase_lines(pg_sys::DEBUG1, 100);
    let flat = phase_lines(pg_sys::DEBUG1, 10_000);
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");

    assert_eq!(clustered.len(), 1, "{clustered:?}");
    assert_eq!(
        names(&clustered[0]),
        ["count", "sample", "kmeans", "scan", "write", "calibrate"],
        "{clustered:?}"
    );
    assert_eq!(flat.len(), 1, "{flat:?}");
    assert_eq!(
        names(&flat[0]),
        ["count", "scan", "write"],
        "{flat:?}"
    );
    #[cfg(target_os = "linux")]
    assert!(clustered[0].contains("s (RssAnon "), "{clustered:?}");
    #[cfg(target_os = "linux")]
    assert!(clustered[0].contains(" GB; peak "), "{clustered:?}");
}

/// What `pg_stat_progress_create_index` said of one phase of a
/// build.
struct PhaseShown {
    name: String,
    /// `[blocks_total, blocks_done, tuples_total, tuples_done]` after
    /// each change.
    shown: Vec<[i64; 4]>,
}

impl PhaseShown {
    /// Its name and what it ended on.
    fn end(&self) -> (&str, [i64; 4]) {
        (&self.name, *self.shown.last().expect("a report"))
    }

    /// Whether it showed some of its blocks done, not yet all.
    fn blocks_partway(&self) -> bool {
        self.shown.iter().any(|&[all, n, ..]| 0 < n && n < all)
    }

    /// Whether it showed some of its rows done, not yet all.
    fn rows_partway(&self) -> bool {
        self.shown.iter().any(|&[.., all, n]| 0 < n && n < all)
    }
}

/// The phases, in order, of a build on `table`. The rows and blocks
/// done never fell in one nor passed their totals.
fn build_progress(
    table: &str,
    threshold: u32,
) -> Vec<PhaseShown> {
    crate::engine::build::TEST_PROGRESS.set(Some(Vec::new()));
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = %L, seed = 9)",
        &[&format!("{table}_idx"), &table, &threshold],
    );
    let log = crate::engine::build::TEST_PROGRESS.take().unwrap();
    run_fmt("DROP INDEX %I", &[&format!("{table}_idx")]);

    let mut phases: Vec<(i64, Vec<[i64; 4]>)> = Vec::new();
    for report in &log {
        let subphase =
            report.param(pg_sys::PROGRESS_CREATEIDX_SUBPHASE);
        let now = [
            pg_sys::PROGRESS_SCAN_BLOCKS_TOTAL,
            pg_sys::PROGRESS_SCAN_BLOCKS_DONE,
            pg_sys::PROGRESS_CREATEIDX_TUPLES_TOTAL,
            pg_sys::PROGRESS_CREATEIDX_TUPLES_DONE,
        ]
        .map(|param| report.param(param));
        assert!(now[1] <= now[0] && now[3] <= now[2], "{now:?}");
        match phases.last_mut() {
            Some((last, shown)) if *last == subphase => {
                let was = shown[shown.len() - 1];
                assert!(
                    was[1] <= now[1] && was[3] <= now[3],
                    "{was:?}, then {now:?}"
                );
                shown.push(now);
            }
            _ => phases.push((subphase, vec![now])),
        }
    }

    phases
        .into_iter()
        .map(|(subphase, shown)| PhaseShown {
            name: phase_name(subphase),
            shown,
        })
        .collect()
}

/// What `pg_stat_progress_create_index` calls `subphase`.
fn phase_name(subphase: i64) -> String {
    Spi::get_one_with_args::<String>(
        r#"
            SELECT pg_indexam_progress_phasename(oid, $1)
            FROM pg_am
            WHERE
                amname = 'cubelet'
        "#,
        &[subphase.into()],
    )
    .expect("the phase's name")
    .expect("a name")
}

/// What each of `phases` ended on.
fn ends(phases: &[PhaseShown]) -> Vec<(&str, [i64; 4])> {
    phases.iter().map(PhaseShown::end).collect()
}

/// A build shows each phase in `pg_stat_progress_create_index`, with
/// the blocks and rows it is through: some of them on its way and
/// all at its end, from a table held in memory and one read again,
/// a count of a few random blocks included.
#[pg_test]
fn a_build_reports_its_progress() {
    install_am_opclasses();
    let table = "build_progress";
    let n = 5_000;
    stream_table(table, 32, n as usize);
    let blocks = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192",
        &[table.into()],
    )
    .expect("the table's size")
    .unwrap();
    assert!(blocks > 20, "{blocks} blocks");

    assert_eq!(
        ends(&build_progress(table, 100)),
        [
            ("counting rows", [blocks, blocks, 0, 0]),
            ("sampling rows", [0, 0, n, n]),
            ("training k-means", [0, 0, n, n]),
            ("assigning and encoding rows", [0, 0, n, n]),
            ("writing index pages", [0, 0, n, n]),
            ("calibrating defaults", [0; 4]),
        ],
        "held"
    );
    assert_eq!(
        ends(&build_progress(table, 10_000)),
        [
            ("counting rows", [blocks, blocks, 0, 0]),
            ("assigning and encoding rows", [0, 0, n, n]),
            ("writing index pages", [0, 0, n, n]),
        ],
        "a flat index"
    );

    // Batches of about 1,500 rows, and the table is not held.
    Spi::run("SET cubelet.build_work_mem = '1MB'").expect("set");
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    let streamed = build_progress(table, 100);
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(10));
    let drawn = build_progress(table, 100);
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    assert_eq!(
        ends(&streamed),
        [
            ("counting rows", [blocks, blocks, 0, 0]),
            ("sampling rows", [blocks, blocks, n, n]),
            ("training k-means", [0, 0, n, n]),
            ("assigning and encoding rows", [blocks, blocks, n, n]),
            ("writing index pages", [0, 0, n, n]),
            ("calibrating defaults", [0; 4]),
        ],
        "streamed"
    );
    for phase in [&streamed[3], &streamed[4]] {
        assert!(phase.rows_partway(), "{}", phase.name);
    }

    let [.., seen] = drawn[1].end().1;
    assert!((1..n).contains(&seen), "{seen} rows drawn");
    assert_eq!(
        ends(&drawn[..3]),
        [
            ("counting rows", [10, 10, 0, 0]),
            ("sampling rows", [10, 10, seen, seen]),
            ("training k-means", [0, 0, seen, seen]),
        ]
    );
    assert!(drawn[0].blocks_partway(), "{:?}", drawn[0].shown);
}

/// K-means shows the rows of each batch as it is through with it;
/// the sample is of the live rows, the index of all.
#[pg_test]
fn a_build_reports_each_batch_of_its_sample() {
    install_am_opclasses();
    let table = "build_progress_batches";
    stream_table(table, 32, 5_000);
    run_fmt("DELETE FROM %I WHERE id <= 500", &[&table]);
    crate::engine::build::TEST_BATCH_ROWS.set(Some(2_000));
    let phases = build_progress(table, 100);
    crate::engine::build::TEST_BATCH_ROWS.set(None);

    let mut trained = phases[2].shown.clone();
    trained.dedup();
    assert_eq!(
        trained,
        [0, 2_000, 4_000, 4_500].map(|done| [0, 0, 4_500, done])
    );
    assert_eq!(
        [phases[1].end(), phases[3].end()],
        [
            ("sampling rows", [0, 0, 4_500, 4_500]),
            ("assigning and encoding rows", [0, 0, 5_000, 5_000]),
        ]
    );
}

/// Where the count's estimate falls short of the rows, their total
/// grows with those done. All but the last block or two hold one
/// row, which leaves no room for another; the count draws two.
#[pg_test]
fn a_builds_progress_outgrows_a_low_estimate() {
    install_am_opclasses();
    let table = "build_progress_low";
    run_fmt(
        r#"
            CREATE TABLE %I (
                embedding VECTOR(16),
                pad TEXT STORAGE PLAIN
            );

            INSERT INTO %I
            SELECT
                array_fill(g, ARRAY[16])::VECTOR(16),
                CASE WHEN g <= 400 THEN REPEAT('x', 8040) END
            FROM GENERATE_SERIES(1, 460) AS g
        "#,
        &[&table, &table],
    );
    let blocks = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192",
        &[table.into()],
    )
    .expect("the table's size")
    .unwrap();
    assert!((401..=402).contains(&blocks), "{blocks} blocks");
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(2));
    let phases = build_progress(table, 10_000);
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);

    let [_, encoded, _] = &phases[..] else {
        panic!("a flat index's phases: {:?}", ends(&phases));
    };
    let [_, _, estimate, _] = encoded.shown[0];
    assert_eq!(estimate, blocks, "premise: a row a block drawn");
    let (name, [_, _, total, done]) = encoded.end();
    assert_eq!(
        (name, total, done),
        ("assigning and encoding rows", 460, 460)
    );
}

/// `table` of `n` clustered `vector(dim)` rows and a `tenant`,
/// every row live.
fn stream_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT GENERATED ALWAYS AS (id %% 7) STORED
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(17, n, dim, 6),
    );
}

/// A build leaves the table its own row count, the rows without a
/// vector in it, and the index the rows it has: from a table held in
/// memory by the count, and from one read again. (Postgres stores
/// neither with autovacuum off.)
#[pg_test]
fn a_build_counts_the_rows_without_a_vector_as_the_tables() {
    install_am_opclasses();
    let reltuples = |relation: &str| {
        Spi::get_one_with_args::<f32>(
            r#"
                SELECT reltuples
                FROM pg_class
                WHERE
                    oid = $1::REGCLASS
            "#,
            &[relation.into()],
        )
        .expect("reltuples")
        .expect("a relation")
    };
    for (table, never_hold, options) in [
        ("count_held", false, "small_n_threshold = 100"),
        ("count_streamed", true, "small_n_threshold = 100"),
        ("count_flat", false, "small_n_threshold = 10000"),
    ] {
        stream_table(table, 8, 600);
        run_fmt(
            r#"
                INSERT INTO %I (id)
                SELECT g
                FROM GENERATE_SERIES(1001, 3400) AS g
            "#,
            &[&table],
        );
        let index = format!("{table}_idx");
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        // `options` is a literal.
        run_fmt(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (%s)",
            &[&index, &table, &options],
        );
        assert_eq!(reltuples(table), 3_000.0, "{table}");
        assert_eq!(reltuples(&index), 600.0, "{table}");
        run_fmt("ANALYZE %I", &[&table]);
        run_fmt("REINDEX INDEX %I", &[&index]);
        assert_eq!(reltuples(table), 3_000.0, "{table}, rebuilt");
        crate::engine::build::TEST_NEVER_HOLD.set(false);
    }
}

/// The md5 of `index`'s pages past their 24-byte headers
/// (`pd_lsn` and `pd_checksum` differ between builds).
fn index_digest(index: &str) -> String {
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");

    Spi::get_one_with_args::<String>(
        r#"
            SELECT md5(STRING_AGG(SUBSTRING(get_raw_page($1,
                b::INTEGER), 25), '' ORDER BY b))
            FROM GENERATE_SERIES(0,
                pg_relation_size($1::REGCLASS) / 8192 - 1) AS b
        "#,
        &[index.into()],
    )
    .expect("digest query")
    .expect("digest not NULL")
}

/// `(calib_samples, calib_fallback)` of `index`.
fn calibration_state(index: &str) -> (i32, Option<String>) {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        calib_samples,
                        calib_fallback
                    FROM cubelet.index_calibration($1::REGCLASS)
                "#,
                None,
                &[index.into()],
            )
            .expect("index_calibration")
            .next()
            .expect("one row");
        (
            row.get_by_name::<i32, _>("calib_samples")
                .unwrap()
                .unwrap_or(0),
            row.get_by_name::<String, _>("calib_fallback").unwrap(),
        )
    })
}

/// Builds `index` on `table` with `with`, returning its digest and
/// what it logged at DEBUG1 and above; drops it. `columns` and
/// `with` are SQL, so literals.
fn build_and_digest(
    table: &str,
    columns: &'static str,
    with: &'static str,
) -> (String, Vec<String>, (i32, Option<String>)) {
    let index = format!("{table}_idx");
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (%s) WITH (%s)",
        &[&index, &table, &columns, &with],
    );
    let (_, messages) = capture_level(pg_sys::DEBUG1, || {
        Spi::run(&create).expect("create index");
    });
    let digest = index_digest(&index);
    let state = calibration_state(&index);
    Spi::run(&format_sql("DROP INDEX %I", &[&index]))
        .expect("drop index");

    (digest, messages, state)
}

/// A build that streams the table (never holds it) writes the pages
/// a build that holds it does, at any parallelism, dead rows
/// (deleted by this transaction) included.
#[pg_test]
fn a_streamed_build_writes_the_pages_a_held_one_does() {
    install_am_opclasses();
    let table = "stream_held";
    stream_table(table, 32, 3_000);
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id %% 10 = 3
        "#,
        &[&table],
    ))
    .expect("delete");
    let mut digests = Vec::new();
    for never_hold in [false, true] {
        for parallelism in [1, 4] {
            Spi::run(&format_sql(
                "SET cubelet.build_parallelism = %L",
                &[&parallelism],
            ))
            .expect("set parallelism");
            crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
            let (digest, _, state) = build_and_digest(
                table,
                "embedding vector_l2_ops, tenant",
                "small_n_threshold = 100, seed = 77",
            );
            crate::engine::build::TEST_NEVER_HOLD.set(false);
            assert!(state.0 > 0, "calibrated: {state:?}");
            assert_eq!(state.1, None);
            digests.push(digest);
        }
    }
    Spi::run("RESET cubelet.build_parallelism").expect("reset");
    assert!(digests.windows(2).all(|w| w[0] == w[1]), "{digests:?}");
}

/// A sort that spills to disk writes the pages one in memory does,
/// and the DEBUG1 line says which it did.
#[pg_test]
fn a_spilled_sort_writes_the_pages_an_in_memory_one_does() {
    install_am_opclasses();
    let table = "stream_spill";
    stream_table(table, 32, 20_000);
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let mut runs = Vec::new();
    for memory in [Some(64u64 << 10), None] {
        crate::engine::build::TEST_SORT_MEMORY.set(memory);
        runs.push(build_and_digest(
            table,
            "embedding vector_cosine_ops, tenant",
            "small_n_threshold = 100, seed = 5",
        ));
        crate::engine::build::TEST_SORT_MEMORY.set(None);
    }
    Spi::run("RESET log_min_messages").expect("reset");
    let sort_line = |messages: &[String]| -> String {
        messages
            .iter()
            .find(|m| m.starts_with("pg_cubelet: build sort: "))
            .cloned()
            .unwrap_or_default()
    };
    assert!(
        sort_line(&runs[0].1).ends_with("on disk"),
        "{:?}",
        runs[0].1
    );
    assert!(
        sort_line(&runs[1].1).ends_with("in memory"),
        "{:?}",
        runs[1].1
    );
    assert_eq!(runs[0].0, runs[1].0);
}

/// A count that draws again from more blocks keeps only the center
/// of its last draw: a table of rows about an offset, drawn first
/// from 2 blocks and widened to every block, builds the pages a
/// count of every block does (a center that kept the earlier
/// draws' rows builds others). A count that holds the table
/// builds the same pages: it keeps the same rows.
#[pg_test]
fn a_count_drawn_again_keeps_the_center_of_its_last_draw() {
    install_am_opclasses();
    // Components of 100, give or take 1: a step of a row's own
    // E3M4 is 4, so the center decides the centroids.
    Spi::run(
        "CREATE TABLE center_redrawn AS SELECT g::BIGINT AS id, \
         (SELECT array_agg((100 + sin(g * 0.37 + i * 1.3))::REAL) \
         FROM generate_series(1, 32) i)::VECTOR(32) AS embedding \
         FROM generate_series(1, 3000) g",
    )
    .expect("create table");
    let build = || {
        build_and_digest(
            "center_redrawn",
            "embedding vector_l2_ops",
            "small_n_threshold = 100, seed = 4",
        )
        .0
    };
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    crate::engine::build::TEST_FIRST_DRAW.set(Some(2));
    let redrawn = build();
    crate::engine::build::TEST_FIRST_DRAW.set(None);
    let every = build();
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    let held = build();
    assert_eq!(redrawn, every);
    assert_eq!(held, every);
}

/// The center is of live rows only. Four fifths of the rows, of
/// components near 100,000, are deleted in this transaction:
/// counted in the center, they would put it there, E3M4 would
/// round the live rows (100, give or take 1) about the origin,
/// onto a few points, and k-means would leave copies of a
/// centroid. Streamed and held, the same pages.
#[pg_test]
fn the_center_is_of_live_rows_only() {
    install_am_opclasses();
    Spi::run(
        "CREATE TABLE center_dead AS SELECT g::BIGINT AS id, (SELECT \
         array_agg((CASE WHEN g % 5 = 0 THEN 100 ELSE 100000 END + \
         sin(g * 0.37 + i * 1.3))::REAL) FROM generate_series(1, 32) \
         i)::VECTOR(32) AS embedding FROM generate_series(1, 3000) g",
    )
    .expect("create table");
    Spi::run(
        r#"
            DELETE FROM center_dead
            WHERE
                id % 5 <> 0
        "#,
    )
    .expect("delete");
    let mut digests = Vec::new();
    for never_hold in [true, false] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        Spi::run(
            "CREATE INDEX center_dead_idx ON center_dead USING \
             cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100, seed = 4)",
        )
        .expect("create index");
        digests.push(index_digest("center_dead_idx"));
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let centroids = rq_decode("center_dead_idx", false).centroids;
        let mut bits: Vec<Vec<u32>> = centroids
            .iter()
            .map(|c| c.iter().map(|x| x.to_bits()).collect())
            .collect();
        let lists = bits.len();
        bits.sort_unstable();
        bits.dedup();
        assert_eq!(bits.len(), lists, "streamed {never_hold}");
        Spi::run("DROP INDEX center_dead_idx").expect("drop");
    }
    assert_eq!(digests[0], digests[1]);
}

/// A count from a few random blocks scales the table up: the lists
/// and calibration are sized for every row.
#[pg_test]
fn a_count_from_random_blocks_builds_and_calibrates() {
    install_am_opclasses();
    let table = "stream_count";
    stream_table(table, 32, 5_000);
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(10));
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 9)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create index");
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    let (samples, _) = calibration_state(&format!("{table}_idx"));
    assert!(samples > 0, "calibrated");
    let meta = {
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        crate::engine::metapage::read(open.index())
    };
    assert_eq!(meta.total_vectors, 5_000);
    // A table small enough to hold streams all the same once some
    // of its blocks are counted: they are no table to build from.
    Spi::run(&format_sql(
        "DROP INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("drop");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(10));
    let (_, messages) = capture_level(pg_sys::DEBUG1, || {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, seed = 9)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    Spi::run("RESET log_min_messages").expect("reset level");
    assert!(
        messages.iter().any(|m| m.contains("build streams")),
        "{messages:?}"
    );
    let open = open_index_oid(am_format_oid(&format!("{table}_idx")));
    let small = crate::engine::metapage::read(open.index());
    assert_eq!(small.total_vectors, 5_000);
    let want = crate::engine::kmeans::default_n_lists(5_000) as i32;

    for lists in [meta.n_lists as i32, small.n_lists as i32] {
        assert!(
            (lists - want).abs() * 4 <= want,
            "{lists} lists, {want} for every row"
        );
    }
}

/// A `cubelet.build_work_mem` too small for the k-means sample
/// trains on every row of it all the same, a batch that fits at a
/// time, without a warning, and still calibrates. A batch at its
/// least, 10 rows a list, is over so small a setting: a NOTICE
/// says so, and what to set.
/// `maintenance_work_mem` changes neither build. (1 MB: the test
/// build's minimum is 64 kB, not 64 MB.)
#[pg_test]
fn a_small_build_work_mem_trains_in_batches() {
    install_am_opclasses();
    let table = "stream_small_mem";
    stream_table(table, 64, 40_000);
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    Spi::run("SET cubelet.build_work_mem = '1MB'")
        .expect("set memory");
    Spi::run("SET maintenance_work_mem = '1GB'").expect("set mwm");
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (seed = 3)",
        &[&format!("{table}_idx"), &table],
    );
    let (_, reports) = capture_reports(|| {
        Spi::run(&create).expect("create index");
    });
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    let batches: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.message.contains("k-means trained on"))
        .collect();
    assert_eq!(batches.len(), 1, "{messages:?}");
    assert!(batches[0].elevel < pg_sys::NOTICE as i32);
    assert!(
        batches[0]
            .message
            .contains("trained on 40000 rows in batches of"),
        "{messages:?}"
    );
    let over: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.message.contains("the least batch"))
        .collect();
    assert_eq!(over.len(), 1, "{messages:?}");
    assert_eq!(over[0].elevel, pg_sys::NOTICE as i32);
    assert!(
        over[0]
            .message
            .ends_with("cubelet.build_work_mem (1 MB) leaves it"),
        "{messages:?}"
    );
    let hint = over[0].hint.as_str();
    assert!(
        hint.starts_with("SET cubelet.build_work_mem = '")
            && hint.ends_with(&format_sql(
                "REINDEX INDEX public.%I",
                &[&format!("{table}_idx")],
            )),
        "{hint}"
    );
    assert!(
        !reports.iter().any(|r| r.elevel >= pg_sys::WARNING as i32),
        "{messages:?}"
    );
    // The sort gets what is left of 1 MB: it writes runs to disk.
    assert!(
        messages
            .iter()
            .any(|m| m.starts_with("pg_cubelet: build sort: ")
                && m.ends_with("on disk")),
        "{messages:?}"
    );
    let (samples, _) = calibration_state(&format!("{table}_idx"));
    assert!(samples > 0, "calibrated");
    // In memory enough the sample is one batch.
    Spi::run(&format_sql(
        "DROP INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("drop");
    Spi::run("SET cubelet.build_work_mem = '64MB'")
        .expect("set memory");
    Spi::run("SET maintenance_work_mem = '1MB'").expect("set mwm");
    let (_, reports) = capture_reports(|| {
        Spi::run(&create).expect("create index");
    });
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET maintenance_work_mem").expect("reset mwm");
    Spi::run("RESET log_min_messages").expect("reset level");
    assert!(
        !reports.iter().any(|r| {
            r.message.contains("k-means trained on")
                || r.message.contains("the least batch")
        }),
        "one batch"
    );
}

/// A sample of 32 dimensions or more trains k-means on E3M4 bytes
/// with memory to spare, unit vectors, rows about a large offset
/// or not; one of 31 on its own values, a `vector`'s or a
/// `halfvec`'s.
#[pg_test]
fn a_sample_of_32_dimensions_trains_as_e3m4_whatever_the_memory() {
    install_am_opclasses();
    unit_table("e3m4_unit", 32, 3_000);
    stream_table("e3m4_wide", 32, 3_000);
    stream_table("e3m4_narrow", 31, 3_000);
    // Components of 100, give or take 1: a step of a row's own
    // E3M4 is 4.
    Spi::run(
        "CREATE TABLE e3m4_offset AS SELECT g::BIGINT AS id, (SELECT \
         array_agg((100 + sin(g * 0.37 + i * 1.3))::REAL) FROM \
         generate_series(1, 32) i)::VECTOR(32) AS embedding FROM \
         generate_series(1, 3000) g",
    )
    .expect("create table");
    for (half, from, dim) in [
        ("e3m4_half", "e3m4_wide", 32),
        ("e3m4_half31", "e3m4_narrow", 31),
    ] {
        Spi::run(&format_sql(
            "CREATE TABLE %I AS SELECT id, embedding::HALFVEC(%L) AS \
             embedding FROM %I",
            &[&half, &dim, &from],
        ))
        .expect("create halfvec table");
    }
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for (table, ops, e3m4) in [
        ("e3m4_unit", "vector_l2_ops", true),
        ("e3m4_wide", "vector_l2_ops", true),
        ("e3m4_offset", "vector_l2_ops", true),
        ("e3m4_narrow", "vector_l2_ops", false),
        ("e3m4_half", "halfvec_l2_ops", true),
        ("e3m4_half31", "halfvec_l2_ops", false),
    ] {
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding %I) \
                 WITH (small_n_threshold = 100, seed = 3)",
                &[&format!("{table}_idx"), &table, &ops],
            ))
            .expect("create index");
        });
        let messages: Vec<&str> =
            reports.iter().map(|r| r.message.as_str()).collect();
        assert!(
            !messages.iter().any(|m| m.contains("in batches of")),
            "premise, the sample is one batch: {messages:?}"
        );
        assert_eq!(
            messages.iter().any(|m| m.contains("held as E3M4")),
            e3m4,
            "{table}: {messages:?}"
        );
        assert_eq!(
            messages
                .iter()
                .any(|m| m.contains("held as the column's own")),
            !e3m4,
            "{table}: {messages:?}"
        );
    }
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// In little memory, rows about a large offset train on E3M4
/// bytes about the center, a `vector`'s or a `halfvec`'s: as many
/// of them a batch, as the build says.
#[pg_test]
fn a_sample_about_an_offset_trains_as_e3m4_in_little_memory() {
    install_am_opclasses();
    let (rows, dim, lists) = (12_000, 64, 20);
    // Components of 100, give or take 1: a step of a row's own
    // E3M4 is 4.
    Spi::run(&format_sql(
        "CREATE TABLE e3m4_refused AS SELECT g::BIGINT AS id, \
         (SELECT array_agg((100 + sin(g * 0.37 + i * 1.3))::REAL) \
         FROM generate_series(1, %L) i)::VECTOR(%L) AS embedding \
         FROM generate_series(1, %L) g",
        &[&dim, &dim, &rows],
    ))
    .expect("create table");
    Spi::run(&format_sql(
        "ALTER TABLE e3m4_refused ADD COLUMN h HALFVEC(%L)",
        &[&dim],
    ))
    .expect("add column");
    Spi::run(
        r#"
        UPDATE e3m4_refused
        SET
            h = embedding
    "#,
    )
    .expect("fill column");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    Spi::run("SET cubelet.build_work_mem = '1MB'")
        .expect("set memory");
    // 1 MB less the sort's eighth, 24 bytes a row of the draw
    // and the 20 centroids and their sums leaves 619,264 bytes,
    // 618,752 less the center and a row less it (2 x 64 x 4): a
    // row is 96 as E3M4.
    for (name, ops, own) in [
        ("embedding", "vector_l2_ops", 6_445),
        ("h", "halfvec_l2_ops", 6_445),
    ] {
        let column = format!("{name} {ops}");
        let create = format_sql(
            "CREATE INDEX e3m4_refused_idx ON e3m4_refused USING \
             cubelet (%I %I) WITH (small_n_threshold = 100, seed = \
             5, n_lists = %L)",
            &[&name, &ops, &lists],
        );
        let (_, reports) = capture_reports(|| {
            Spi::run(&create).expect("create index");
        });
        Spi::run("DROP INDEX e3m4_refused_idx").expect("drop");
        let messages: Vec<&str> =
            reports.iter().map(|r| r.message.as_str()).collect();
        let said = format!(
            "k-means trained on {rows} rows in batches of {own}"
        );
        assert!(
            messages.iter().any(|m| m.contains(&said)),
            "{column}, {said}: {messages:?}"
        );
        assert!(
            messages.iter().any(|m| m.contains("held as E3M4")),
            "{column}: {messages:?}"
        );
    }
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// A sample is one batch up to the rows the whole memory holds,
/// as E3M4 or as its own values, and in batches from one row
/// more. 1 MB less 20 centroids and their sums is 1,038,336
/// bytes: 10,810 rows of 96 bytes as E3M4 (less the center and a
/// row less it, 2 x 64 x 4), 3,656 of 284 as `f32`s.
#[pg_test]
fn a_sample_is_one_batch_up_to_what_the_memory_holds() {
    use crate::engine::build::TEST_OWN_SAMPLE;
    install_am_opclasses();
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    Spi::run("SET cubelet.build_work_mem = '1MB'")
        .expect("set memory");
    for (own, fits) in [(false, 10_810), (true, 3_656)] {
        TEST_OWN_SAMPLE.set(own);
        for (rows, batches) in [(fits, false), (fits + 1, true)] {
            let table = format!("one_batch_{rows}");
            unit_table(&table, 64, rows);
            let (_, reports) = capture_reports(|| {
                Spi::run(&format_sql(
                    "CREATE INDEX %I ON %I USING cubelet (embedding \
                     vector_l2_ops) WITH (small_n_threshold = 100, \
                     seed = 5, n_lists = 20)",
                    &[&format!("{table}_idx"), &table],
                ))
                .expect("create index");
            });
            let said = |what: &str| {
                reports.iter().any(|r| r.message.contains(what))
            };
            assert_eq!(said("held as E3M4"), !own, "{rows}");
            assert_eq!(
                said(&format!("trained on {rows} rows in batches")),
                batches,
                "{rows} rows, own values {own}"
            );
        }
    }
    TEST_OWN_SAMPLE.set(false);
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// A sample held as E3M4 trains centroids that recall as those of
/// its own values do: recall@100 behind a 10% filter at pinned scan
/// settings, the mean over four seeds, within 0.01.
#[pg_test]
fn an_e3m4_sample_recalls_as_its_own_values_do() {
    let (n, components, dim) = (20_000, 100, 128);
    let all = gaussian_mixture(
        13,
        n + 30,
        dim,
        components,
        SEPARATION_128D,
    );
    let (rows, queries) = all.split_at(n);
    e3m4_recalls_as_own_values(
        "e3m4_recall",
        rows,
        queries,
        &[None],
        false,
    );
}

/// So do rows about a common offset, 100 and 1,000 in the first
/// four dimensions, where a step of a row's own E3M4 is 4 at 100
/// against a noise of 1, the table in cluster order (its first
/// rows are one cluster's), in one batch and in batches of 2,000:
/// a batch read back from the sort is about the same center.
#[pg_test]
fn an_e3m4_sample_about_an_offset_recalls_as_its_own_values_do() {
    let (n, components, dim) = (20_000, 100, 128);
    let shift = |mut rows: Vec<Vec<f32>>| {
        for row in &mut rows {
            for (i, x) in row.iter_mut().enumerate() {
                *x += if i < 4 {
                    1_000.0
                } else {
                    100.0
                };
            }
        }

        rows
    };
    let all = shift(gaussian_mixture(
        13,
        n + 30,
        dim,
        components,
        SEPARATION_128D,
    ));
    let (rows, queries) = all.split_at(n);
    // Row `i` is of cluster `i % components`.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|i| i % components);
    let sorted: Vec<Vec<f32>> =
        order.iter().map(|&i| rows[i].clone()).collect();
    e3m4_recalls_as_own_values(
        "e3m4_offset_recall",
        &sorted,
        queries,
        &[None, Some(2_000)],
        false,
    );
}

/// So do rows about an offset among which one in a hundred is
/// 10,000 times as long: those pull the rows' mean far past the
/// offset, and E3M4 would round the rest away about it or the
/// origin.
#[pg_test]
fn an_e3m4_sample_with_huge_rows_recalls_as_its_own_values_do() {
    let n = 20_000;
    let mut all =
        gaussian_mixture(13, n + 30, 128, 100, SEPARATION_128D);
    // Of every cluster: row `i` is of cluster `i % 100`.
    for (i, row) in all.iter_mut().enumerate() {
        let by = if i < n && i % 101 == 0 {
            1e4
        } else {
            1.0
        };
        row.iter_mut().for_each(|x| *x = (*x + 400.0) * by);
    }
    let (rows, queries) = all.split_at(n);
    e3m4_recalls_as_own_values(
        "e3m4_huge_recall",
        rows,
        queries,
        &[None],
        false,
    );
}

/// So do rows in two groups far apart, for queries of the smaller,
/// about the origin: the center is in the larger, about which
/// E3M4 would round the smaller's rows onto each other.
#[pg_test]
fn an_e3m4_sample_of_two_groups_recalls_as_its_own_values_do() {
    let n = 20_000;
    let mut all =
        gaussian_mixture(13, n + 30, 128, 100, SEPARATION_128D);
    for (i, row) in all.iter_mut().enumerate() {
        // Seven in ten, of every cluster and `grp`.
        if i < n && i / 1_000 % 10 < 7 {
            row.iter_mut().for_each(|x| *x += 400.0);
        }
    }
    let (rows, queries) = all.split_at(n);
    e3m4_recalls_as_own_values(
        "e3m4_groups_recall",
        rows,
        queries,
        &[None],
        false,
    );
}

/// So do a cosine index's rows of norms 1,000 times apart, about
/// one direction. What is normalized is pinned by
/// [`an_e3m4_build_trains_as_its_rounded_sample_does`].
#[pg_test]
fn an_e3m4_cosine_sample_of_any_norms_recalls_as_its_own_values() {
    let n = 20_000;
    let mut all =
        gaussian_mixture(13, n + 30, 128, 100, SEPARATION_128D);
    for (i, row) in all.iter_mut().enumerate() {
        // Three in ten, of every cluster and `grp`.
        let by = if i < n && i / 1_000 % 10 < 3 {
            1e-3
        } else {
            1.0
        };
        row.iter_mut().for_each(|x| *x = (*x + 1.0) * by);
    }
    let (rows, queries) = all.split_at(n);
    e3m4_recalls_as_own_values(
        "e3m4_norms_recall",
        rows,
        queries,
        &[None],
        true,
    );
}

/// [`an_e3m4_sample_recalls_as_its_own_values_do`] of `rows` in
/// `table`, in that order, and `queries`, at each of `batches`
/// rows a batch (`None`: as the memory holds, one batch).
fn e3m4_recalls_as_own_values(
    table: &str,
    rows: &[Vec<f32>],
    queries: &[Vec<f32>],
    batches: &[Option<usize>],
    cosine: bool,
) {
    use crate::engine::build::{TEST_BATCH_ROWS, TEST_OWN_SAMPLE};
    install_am_opclasses();
    let (opclass, operator) = if cosine {
        ("vector_cosine_ops", "<=>")
    } else {
        ("vector_l2_ops", "<->")
    };
    let nearest = |w: &String, q: &Vec<f32>, exact| {
        filtered_nearest_ids_by(operator, table, w, q, 100, exact)
    };
    let (n_queries, components, dim) =
        (queries.len(), 100, rows[0].len());
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                grp BIGINT
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    // `extra` and `wheres` are SQL: ten of each, from `format_sql`.
    let grps: Vec<String> =
        (0..10).map(|g| format_sql(", %L", &[&g])).collect();
    insert_in_chunks(table, "id, embedding, grp", rows, |row| {
        grps[(row / components) % 10].clone()
    });
    let wheres: Vec<String> = (0..n_queries)
        .map(|qi| format_sql("grp = %L", &[&(qi % 10)]))
        .collect();
    let truth: Vec<Vec<i64>> = wheres
        .iter()
        .zip(queries)
        .map(|(w, q)| nearest(w, q, true))
        .collect();
    set_iterative_scan("relaxed_order");
    Spi::run("SET cubelet.rescore_multiplier = 10").expect("pool");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for &batch in batches {
        TEST_BATCH_ROWS.set(batch);
        let mut means = [0f64; 2];
        for (mean, own) in means.iter_mut().zip([true, false]) {
            TEST_OWN_SAMPLE.with(|c| c.set(own));
            for seed in 1..=4 {
                let (_, reports) = capture_reports(|| {
                    Spi::run(&format_sql(
                        "CREATE INDEX %I ON %I USING cubelet \
                         (embedding %I) WITH (seed = %L)",
                        &[
                            &format!("{table}_idx"),
                            &table,
                            &opclass,
                            &seed,
                        ],
                    ))
                    .expect("create index");
                });
                assert_eq!(
                    reports
                        .iter()
                        .any(|r| r.message.contains("held as E3M4")),
                    !own,
                    "premise, seed {seed}"
                );
                assert_eq!(
                    reports
                        .iter()
                        .any(|r| r.message.contains("in batches of")),
                    batch.is_some(),
                    "premise, seed {seed}, {batch:?}"
                );
                let meta = index_meta(&format!("{table}_idx"));
                Spi::run(&format_sql(
                    "SET cubelet.scan_fraction = %L",
                    &[&(4.0 / (meta.n_lists as f64).sqrt())],
                ))
                .expect("scan_fraction");
                let recalls =
                    wheres.iter().zip(queries).zip(&truth).map(
                        |((w, q), exact)| {
                            recall_of(exact, &nearest(w, q, false))
                        },
                    );
                *mean +=
                    recalls.sum::<f64>() / n_queries as f64 / 4.0;
                Spi::run(&format_sql(
                    "DROP INDEX %I",
                    &[&format!("{table}_idx")],
                ))
                .expect("drop");
            }
        }
        TEST_OWN_SAMPLE.with(|c| c.set(false));
        TEST_BATCH_ROWS.set(None);
        let [own, e3m4] = means;
        assert!(
            (own - e3m4).abs() <= 0.01,
            "recall@100 {own:.4} trained on own values, {e3m4:.4} on \
             E3M4, {batch:?}"
        );
        // Neither a scan of every row nor of the wrong lists.
        assert!(
            (0.4..0.95).contains(&own) && (0.4..0.95).contains(&e3m4),
            "premise, a selective scan: {own:.4}, {e3m4:.4}"
        );
    }
}

/// This backend's temporary files.
fn temp_files() -> i64 {
    Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM pg_ls_tmpdir()
            WHERE
                name LIKE 'pgsql_tmp' || pg_backend_pid() || '.%'
        "#,
    )
    .expect("pg_ls_tmpdir")
    .expect("a count")
}

/// A sample of several batches (Lloyd's iterations on the first,
/// a mini-batch step each later one, read back from the sort) trains
/// centroids that recall about as those of one batch of the same
/// rows do, held as E3M4 or as its own values: recall@100 behind a
/// 10% filter at pinned scan settings, the mean over two seeds,
/// within 0.02 below.
#[pg_test]
fn a_sample_in_batches_recalls_as_one_batch_does() {
    use crate::engine::build::{TEST_BATCH_ROWS, TEST_OWN_SAMPLE};
    install_am_opclasses();
    let (n, n_queries, components, dim) = (20_000, 30, 100, 128);
    let all = gaussian_mixture(
        13,
        n + n_queries,
        dim,
        components,
        SEPARATION_128D,
    );
    let (rows, queries) = all.split_at(n);
    let table = "batches_recall";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                grp BIGINT
            )
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    // `extra` and `wheres` are SQL: ten of each, from `format_sql`.
    let grps: Vec<String> =
        (0..10).map(|g| format_sql(", %L", &[&g])).collect();
    insert_in_chunks(table, "id, embedding, grp", rows, |row| {
        grps[(row / components) % 10].clone()
    });
    let wheres: Vec<String> = (0..n_queries)
        .map(|qi| format_sql("grp = %L", &[&(qi % 10)]))
        .collect();
    let truth: Vec<Vec<i64>> = wheres
        .iter()
        .zip(queries)
        .map(|(w, q)| filtered_nearest_ids(table, w, q, 100, true))
        .collect();
    set_iterative_scan("relaxed_order");
    Spi::run("SET cubelet.rescore_multiplier = 10").expect("pool");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    // Ten batches of 14 rows a list.
    let batch = 2_000;
    let mut means = [0f64; 3];
    for (mean, (batches, own)) in means.iter_mut().zip([
        (None, false),
        (Some(batch), false),
        (Some(batch), true),
    ]) {
        TEST_BATCH_ROWS.set(batches);
        TEST_OWN_SAMPLE.set(own);
        for seed in 1..=2 {
            let (_, reports) = capture_reports(|| {
                Spi::run(&format_sql(
                    "CREATE INDEX %I ON %I USING cubelet (embedding \
                     vector_l2_ops) WITH (seed = %L)",
                    &[&format!("{table}_idx"), &table, &seed],
                ))
                .expect("create index");
            });
            let said = |what: &str| {
                reports.iter().any(|r| r.message.contains(what))
            };
            assert_eq!(
                said(&format!(
                    "trained on {n} rows in batches of {batch}"
                )),
                batches.is_some(),
                "premise, seed {seed}"
            );
            assert_eq!(said("held as E3M4"), !own, "seed {seed}");
            let meta = index_meta(&format!("{table}_idx"));
            Spi::run(&format_sql(
                "SET cubelet.scan_fraction = %L",
                &[&(4.0 / (meta.n_lists as f64).sqrt())],
            ))
            .expect("scan_fraction");
            *mean +=
                recall_over(table, &wheres, queries, &truth, 100)
                    / 2.0;
            Spi::run(&format_sql(
                "DROP INDEX %I",
                &[&format!("{table}_idx")],
            ))
            .expect("drop");
        }
    }
    TEST_BATCH_ROWS.set(None);
    TEST_OWN_SAMPLE.set(false);
    Spi::run("RESET log_min_messages").expect("reset level");
    let [one, e3m4, own] = means;
    assert!(
        e3m4 >= one - 0.02 && own >= one - 0.02,
        "recall@100 {one:.4} trained on one batch, in batches \
         {e3m4:.4} as E3M4 and {own:.4} as own values"
    );
    // Neither a scan of every row nor of the wrong lists.
    assert!(
        means.iter().all(|m| (0.4..0.95).contains(m)),
        "premise, a selective scan: {means:?}"
    );
}

/// A build whose sample is in several batches leaves the centroids
/// that `KMeans::train_batches` gives the table's rows in the
/// sample's order, a batch at a time: each batch is read back from
/// the sort as it was drawn, and reaches the centroids. A `vector`
/// and a `halfvec` by L2 and by cosine, held as their own values,
/// or for a cosine index normalized, as `f32`s. So too where the
/// batches past the first are assigned by groups of lists, whatever
/// the parallelism.
#[pg_test]
fn a_build_in_batches_trains_as_its_batches_do() {
    use crate::engine::{
        build::{TEST_BATCH_ROWS, TEST_GROUPED_LISTS},
        distance,
        groups::{Grouping, MIN_LISTS, default_groups},
        kmeans::{KMeans, MAX_ITERATIONS, TrainConfig, draw_sample},
        metric::Metric,
        rows::{Held, MIN_E3M4_DIM, Sample},
    };
    install_am_opclasses();
    let (table, n, dim, batch, seed) =
        ("batches_oracle", 6_000, 24, 500, 5);
    // Enough that a row's nearest can lie in none of its groups.
    let lists = 400usize;
    assert!(dim < MIN_E3M4_DIM, "premise, own values");
    run_fmt(
        r#"
            CREATE TABLE batches_source (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&dim],
    );
    // Spread out: in tight clusters it never does.
    let mut rng = crate::engine::rng::SplitMix64::new(11);
    let spread: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.next_f32() - 0.5).collect())
        .collect();
    bulk_insert_vectors("batches_source", &spread);
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I AS SELECT id, embedding,
                embedding::HALFVEC(%L) AS h
                FROM batches_source ORDER BY id
        "#,
        &[&table, &dim],
    ))
    .expect("create table");
    let rows_of = |column: &str| -> Vec<Vec<f32>> {
        let sql = format_sql(
            r#"
                SELECT %I::REAL[] AS v
                FROM %I
                ORDER BY ctid
            "#,
            &[&column, &table],
        );
        Spi::connect(|client| {
            client
                .select(&sql, None, &[])
                .expect("rows")
                .map(|row| {
                    row.get_by_name::<Vec<f32>, _>("v")
                        .unwrap()
                        .unwrap()
                })
                .collect()
        })
    };
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for (column, ops, metric) in [
        ("embedding", "vector_l2_ops", Metric::L2),
        ("embedding", "vector_cosine_ops", Metric::Cosine),
        ("h", "halfvec_l2_ops", Metric::L2),
        ("h", "halfvec_cosine_ops", Metric::Cosine),
    ] {
        let mut rows = rows_of(column);
        assert_eq!(rows.len(), n, "{column}");
        if metric == Metric::Cosine {
            rows.iter_mut().for_each(|row| distance::normalize(row));
        }
        let trained = |grouped_from| {
            let (places, rng) = draw_sample(n, n, seed);
            let held = Held::native(ops == "halfvec_l2_ops");
            let mut batches = places.chunks(batch).map(|places| {
                let mut sample =
                    Sample::zeroed(held, dim, places.len());
                for (at, &place) in places.iter().enumerate() {
                    sample.set(at, &rows[place]);
                }

                sample
            });
            let mut first = batches.next().expect("a batch");
            KMeans::train_batches(
                &mut first,
                TrainConfig {
                    dim,
                    n_lists: lists as u32,
                    metric,
                    parallelism: 1,
                    iterations: MAX_ITERATIONS,
                    grouped_from,
                },
                rng,
                || {},
                |batch| match batches.next() {
                    Some(next) => {
                        *batch = next;
                        true
                    }
                    None => false,
                },
            )
            .centroids
        };
        assert!(
            trained(lists) != trained(MIN_LISTS),
            "premise, {column} {ops}"
        );
        for (grouped_from, parallelism) in
            [(MIN_LISTS, 0), (lists, 0), (lists, 3)]
        {
            Spi::run(&format_sql(
                "SET cubelet.build_parallelism = %L",
                &[&parallelism],
            ))
            .expect("set build_parallelism");
            TEST_BATCH_ROWS.set(Some(batch));
            TEST_GROUPED_LISTS.set(Some(grouped_from));
            let create = format_sql(
                "CREATE INDEX %I ON %I USING cubelet (%I %I) WITH \
                 (seed = %L, n_lists = %L)",
                &[
                    &format!("{table}_idx"),
                    &table,
                    &column,
                    &ops,
                    &seed,
                    &lists,
                ],
            );
            let (_, messages) = capture_level(pg_sys::DEBUG1, || {
                Spi::run(&create).expect("create index");
            });
            TEST_BATCH_ROWS.set(None);
            TEST_GROUPED_LISTS.set(None);
            let said =
                format!("trained on {n} rows in batches of {batch}");
            assert!(
                messages.iter().any(|m| m.contains(&said)),
                "premise, {column} {ops}: {messages:?}"
            );
            let built = rq_decode(&format!("{table}_idx"), false);
            let mut want = trained(grouped_from);
            if lists >= grouped_from {
                // The directory has them group by group.
                Grouping::cluster(
                    &mut want,
                    default_groups(lists),
                    metric,
                    seed,
                    1,
                    || {},
                );
            }
            assert!(
                built.centroids == as_stored(&want),
                "{column} {ops}, {grouped_from}, {parallelism}"
            );
            Spi::run(&format_sql(
                "DROP INDEX %I",
                &[&format!("{table}_idx")],
            ))
            .expect("drop");
        }
    }
    Spi::run("RESET cubelet.build_parallelism").expect("reset");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// A build over many lists keeps them in groups and puts each row in
/// the list its nearest groups give it, by L2 and by cosine, whatever
/// the parallelism, and some in another than the nearest; one of a
/// list too few puts every row in the nearest.
#[pg_test]
fn a_build_of_many_lists_assigns_by_groups() {
    use crate::engine::{
        build::TEST_GROUPED_LISTS,
        groups::{Grouping, Groups, SEARCHED},
        kmeans::KMeans,
        metric::Metric,
    };
    install_am_opclasses();
    let (table, n, dim, lists, seed) =
        ("grouped_lists", 4_000, 24, 400usize, 5);
    let index = format!("{table}_idx");
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&table, &dim],
    );
    // Spread out, so that a row's nearest list can lie in none of
    // its groups.
    let mut rng = crate::engine::rng::SplitMix64::new(11);
    let rows: Vec<Vec<f32>> = (0..n)
        .map(|_| (0..dim).map(|_| rng.next_f32() - 0.5).collect())
        .collect();
    bulk_insert_vectors(table, &rows);
    let rows = Spi::connect(|client| {
        client
            .select(
                &format_sql(
                    r#"
                        SELECT
                            ctid::TEXT AS at,
                            embedding::REAL[] AS v
                        FROM %I
                    "#,
                    &[&table],
                ),
                None,
                &[],
            )
            .expect("rows")
            .map(|row| {
                (
                    row.get_by_name::<String, _>("at")
                        .unwrap()
                        .unwrap(),
                    row.get_by_name::<Vec<f32>, _>("v")
                        .unwrap()
                        .unwrap(),
                )
            })
            .collect::<Vec<(String, Vec<f32>)>>()
    });
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for (ops, metric) in [
        ("vector_l2_ops", Metric::L2),
        ("vector_cosine_ops", Metric::Cosine),
    ] {
        for (parallelism, least) in
            [(0, lists), (3, lists), (3, lists + 1)]
        {
            let grouped = lists >= least;
            Spi::run(&format_sql(
                "SET cubelet.build_parallelism = %L",
                &[&parallelism],
            ))
            .expect("set build_parallelism");
            TEST_GROUPED_LISTS.set(Some(least));
            let create = format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding %I) \
                 WITH (seed = %L, n_lists = %L)",
                &[&index, &table, &ops, &seed, &lists],
            );
            let (_, messages) = capture_level(pg_sys::DEBUG1, || {
                Spi::run(&create).expect("create index");
            });
            TEST_GROUPED_LISTS.set(None);
            assert_eq!(
                messages
                    .iter()
                    .any(|m| m.contains("groups of lists")),
                grouped,
                "{ops}: {messages:?}"
            );
            let built = rq_decode(&index, false);
            let km = KMeans {
                centroids: built.centroids,
            };
            let vectors: Vec<&[f32]> =
                rows.iter().map(|r| r.1.as_slice()).collect();
            let mut nearest = vec![0; n];
            km.assign_rows(&vectors, metric, &mut nearest);
            let (centers, sizes): (Vec<_>, Vec<_>) =
                built.centers.into_iter().unzip();
            let want = if grouped {
                assert!(sizes.len() > 2 * SEARCHED, "{sizes:?}");
                let stored = Grouping { centers, sizes };
                let mut want = vec![0; n];
                Groups::of(&stored, &km.centroids, metric)
                    .assign_rows(&vectors, SEARCHED, &mut want);
                assert_ne!(want, nearest, "premise, {ops}");

                want
            } else {
                assert_eq!(sizes, [lists], "{ops}");

                nearest
            };
            let mut got: Vec<(String, usize)> = built
                .lists
                .iter()
                .enumerate()
                .flat_map(|(list, records)| {
                    records.iter().map(move |r| {
                        (format!("({},{})", r.tid.0, r.tid.1), list)
                    })
                })
                .collect();
            got.sort();
            let mut want: Vec<(String, usize)> =
                rows.iter().map(|r| r.0.clone()).zip(want).collect();
            want.sort();
            assert!(got == want, "{ops}, {parallelism}, {least}");
            Spi::run(&format_sql("DROP INDEX %I", &[&index]))
                .expect("drop");
        }
    }
    Spi::run("RESET cubelet.build_parallelism").expect("reset");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// A build whose sample is held as E3M4 leaves the centroids that
/// k-means gives the table's rows, in the sample's order, held so
/// about the median of the count's rows: both normalized for a
/// cosine index, neither for another. Rows of norms 10,000 times
/// apart, about an offset; a `vector` and a `halfvec`, held and
/// streamed.
#[pg_test]
fn an_e3m4_build_trains_as_its_rounded_sample_does() {
    use crate::engine::{
        build::TEST_NEVER_HOLD,
        distance,
        groups::MIN_LISTS,
        kmeans::{
            KMeans, MAX_ITERATIONS, TrainConfig, default_n_lists,
            draw_sample,
        },
        metric::Metric,
        rows::Sample,
        source::Reservoir,
    };
    install_am_opclasses();
    let (n, dim, seed) = (3_000, 32, 5);
    Spi::run(
        "CREATE TABLE e3m4_oracle AS SELECT id, embedding, \
         embedding::HALFVEC(32) AS h FROM (SELECT g::BIGINT AS id, \
         (SELECT array_agg(((2 + sin(g * 0.37 + i * 1.3)) * 10.0 ^ \
         (g % 5 - 2))::REAL) FROM generate_series(1, 32) \
         i)::VECTOR(32) AS embedding FROM generate_series(1, 3000) \
         g) s",
    )
    .expect("create table");
    for (column, ops, metric) in [
        ("embedding", "vector_l2_ops", Metric::L2),
        ("embedding", "vector_ip_ops", Metric::Ip),
        ("embedding", "vector_cosine_ops", Metric::Cosine),
        ("h", "halfvec_cosine_ops", Metric::Cosine),
    ] {
        let sql = format_sql(
            r#"
                SELECT %I::REAL[] AS v
                FROM e3m4_oracle
                ORDER BY ctid
            "#,
            &[&column],
        );
        let mut rows: Vec<Vec<f32>> = Spi::connect(|client| {
            client
                .select(&sql, None, &[])
                .expect("rows")
                .map(|row| {
                    row.get_by_name::<Vec<f32>, _>("v")
                        .unwrap()
                        .unwrap()
                })
                .collect()
        });
        if metric == Metric::Cosine {
            rows.iter_mut().for_each(|row| distance::normalize(row));
        }
        let mut kept = Reservoir::new(seed, dim, false);
        rows.iter().for_each(|row| kept.offer(|| row.clone()));
        let (places, _) = draw_sample(n, n, seed);
        let mut sample = Sample::about(kept.center(), n);
        for (place, &ordinal) in places.iter().enumerate() {
            sample.set(place, &rows[ordinal]);
        }
        let want = KMeans::train_sample(
            &sample,
            TrainConfig {
                dim,
                n_lists: default_n_lists(n),
                metric,
                parallelism: 1,
                iterations: MAX_ITERATIONS,
                grouped_from: MIN_LISTS,
            },
            draw_sample(n, n, seed).1,
        );
        for never_hold in [false, true] {
            TEST_NEVER_HOLD.set(never_hold);
            Spi::run(&format_sql(
                "CREATE INDEX e3m4_oracle_idx ON e3m4_oracle USING \
                 cubelet (%I %I) WITH (small_n_threshold = 100, \
                 seed = %L)",
                &[&column, &ops, &seed],
            ))
            .expect("create index");
            TEST_NEVER_HOLD.set(false);
            assert_eq!(
                rq_decode("e3m4_oracle_idx", false).centroids,
                as_stored(&want.centroids),
                "{column} {ops}, streamed {never_hold}"
            );
            Spi::run("DROP INDEX e3m4_oracle_idx").expect("drop");
        }
    }
}

/// A cancel that arrives while the sample's batches past the first
/// are read back is taken before the next one trains: 57014, no
/// temporary file of the sample's sort left, and no index.
#[pg_test]
fn a_cancel_between_batches_stops_the_build() {
    use crate::engine::build::{TEST_BATCH_ROWS, TEST_CANCEL_BATCHES};
    install_am_opclasses();
    let (table, n, batch) = ("batches_cancel", 20_000, 500);
    stream_table(table, 32, n);
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&format!("{table}_idx"), &table],
    );
    let trained =
        format!("k-means trained on {n} rows in batches of {batch}");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    // The sample's sort keeps an eighth: the rest is on disk.
    Spi::run("SET cubelet.build_work_mem = '1MB'")
        .expect("set memory");
    // Postgres logs each temporary file it removes.
    Spi::run("SET log_temp_files = 0").expect("log files");
    TEST_BATCH_ROWS.set(Some(batch));
    let (_, reports) = capture_reports(|| {
        Spi::run(&create).expect("create index");
    });
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    let at =
        |said: &str| messages.iter().position(|m| m.contains(said));
    assert!(
        at(&trained).is_some(),
        "premise, batches are read back: {messages:?}"
    );
    // The first file removed, before the records' sort is.
    assert!(
        at("temporary file")
            .is_some_and(|file| Some(file) < at("build sort:")),
        "premise, the sample's sort is on disk: {messages:?}"
    );
    Spi::run(&format_sql(
        "DROP INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("drop");
    TEST_CANCEL_BATCHES.set(true);
    let (error, reports) = capture_reports(|| sql_error(&create));
    TEST_BATCH_ROWS.set(None);
    TEST_CANCEL_BATCHES.set(false);
    Spi::run("RESET log_temp_files").expect("reset files");
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
    assert_eq!(error.sqlstate, "57014", "{error:?}");
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    assert!(
        !messages.iter().any(|m| m.contains(&trained)),
        "{messages:?}"
    );
    assert_eq!(temp_files(), 0);
    let index = Spi::get_one_with_args::<bool>(
        "SELECT to_regclass($1) IS NOT NULL",
        &[format!("{table}_idx").into()],
    )
    .expect("to_regclass")
    .expect("a bool");
    assert!(!index, "the cancelled build left an index");
}

/// A cancel that arrives while k-means trains on the sample's first
/// batch, which can take minutes and is the only one of a small
/// table, is taken there and not in a later phase: on one thread and
/// on several.
#[pg_test]
fn a_cancel_while_k_means_trains_stops_the_build() {
    use crate::engine::build::{
        TEST_CANCEL_TRAINING, TEST_PROGRESS, subphase_name,
    };
    install_am_opclasses();
    stream_table("training_cancel", 32, 2_000);
    for threads in [1, 2] {
        run_fmt("SET cubelet.build_parallelism = %L", &[&threads]);
        TEST_PROGRESS.set(Some(Vec::new()));
        TEST_CANCEL_TRAINING.set(true);
        let error = sql_error(
            "CREATE INDEX training_cancel_idx ON training_cancel \
             USING cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100)",
        );
        TEST_CANCEL_TRAINING.set(false);
        assert_eq!(error.sqlstate, "57014", "{threads}: {error:?}");
        let log = TEST_PROGRESS.take().unwrap();
        let last = log[log.len() - 1]
            .param(pg_sys::PROGRESS_CREATEIDX_SUBPHASE);
        assert_eq!(
            subphase_name(last),
            Some(c"training k-means"),
            "{threads}"
        );
    }
}

/// A cancel that arrives while a build puts its many lists in
/// groups, after k-means, is taken there and not in a later phase.
#[pg_test]
fn a_cancel_while_the_lists_are_grouped_stops_the_build() {
    use crate::engine::build::TEST_CANCEL_GROUPING;
    use crate::engine::build::TEST_GROUPED_LISTS;
    use crate::engine::build::{TEST_PROGRESS, subphase_name};
    install_am_opclasses();
    stream_table("grouping_cancel", 32, 2_000);
    for threads in [1, 2] {
        run_fmt("SET cubelet.build_parallelism = %L", &[&threads]);
        TEST_GROUPED_LISTS.set(Some(10));
        TEST_PROGRESS.set(Some(Vec::new()));
        TEST_CANCEL_GROUPING.set(true);
        let error = sql_error(
            "CREATE INDEX grouping_cancel_idx ON grouping_cancel \
             USING cubelet (embedding vector_l2_ops) WITH \
             (small_n_threshold = 100, n_lists = 40)",
        );
        TEST_CANCEL_GROUPING.set(false);
        TEST_GROUPED_LISTS.set(None);
        assert_eq!(error.sqlstate, "57014", "{threads}: {error:?}");
        // The lists are grouped before the next phase begins.
        let log = TEST_PROGRESS.take().unwrap();
        let last = log[log.len() - 1]
            .param(pg_sys::PROGRESS_CREATEIDX_SUBPHASE);
        assert_eq!(
            subphase_name(last),
            Some(c"training k-means"),
            "{threads}"
        );
    }
}

/// The sample rows `(trained on, asked)` of a build's NOTICE that
/// its k-means sample is short.
fn short_sample(message: &str) -> (usize, usize) {
    let words: Vec<&str> = message.split(' ').collect();
    let number = |at: usize| -> usize {
        words[at].trim_end_matches(':').parse().expect("a number")
    };

    (number(4), number(8))
}

/// A count from random blocks that hold fewer live rows than the
/// k-means sample asks trains on those and says so in a NOTICE,
/// with the sample rows a list in its hint; a count of every block
/// says nothing.
#[pg_test]
fn a_sample_short_of_the_rows_counted_says_so() {
    install_am_opclasses();
    let table = "stream_short_count";
    stream_table(table, 32, 5_000);
    let build = || -> Vec<LogReport> {
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100)",
                &[&format!("{table}_idx"), &table],
            ))
            .expect("create index");
        });

        reports
            .into_iter()
            .filter(|r| {
                r.message.contains("counted from random blocks")
            })
            .collect()
    };
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(10));
    let short = build();
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    assert_eq!(short.len(), 1, "{short:?}");
    assert_eq!(short[0].elevel, pg_sys::NOTICE as i32, "{short:?}");
    let (seen, want) = short_sample(&short[0].message);
    assert!(0 < seen && seen < want, "{short:?}");
    let lists = index_meta(&format!("{table}_idx")).n_lists as usize;
    assert!(lists < seen, "premise, no list clipped: {short:?}");
    let a_list = format!(
        "nothing to do: the index is built, its lists placed from \
         about {} sample rows each, not {},",
        seen / lists,
        want.div_ceil(lists)
    );
    assert!(short[0].hint.contains(&a_list), "{a_list}: {short:?}");
    Spi::run(&format_sql(
        "DROP INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("drop");
    let none = build();
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    assert!(none.is_empty(), "{none:?}");
}

/// Where the memory draws fewer sample rows than the count's
/// random blocks hold, the build says the one, not that the count
/// is short of what the sample asks.
#[pg_test]
fn a_sample_the_memory_cuts_short_blames_no_count() {
    install_am_opclasses();
    let (table, n) = ("stream_short_memory", 150_000);
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I AS SELECT g::BIGINT AS id, ARRAY[ sin(g),
                cos(g * 0.7), sin(g * 0.13),
                cos(g * 0.31) ]::REAL[]::VECTOR(4) AS embedding
                FROM generate_series(1, %L) AS g
        "#,
        &[&table, &n],
    ))
    .expect("create table");
    let blocks = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192",
        &[table.into()],
    )
    .expect("size")
    .expect("a size") as u32;
    // 8 MB draws 100,000 rows; 600 lists ask every row.
    Spi::run("SET cubelet.build_work_mem = '8MB'")
        .expect("set memory");
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(blocks / 5 * 4));
    let (_, notices) = capture_notices(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (n_lists = 600)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    let drawn: Vec<&String> = notices
        .iter()
        .filter(|m| m.contains("draws no more"))
        .collect();
    assert_eq!(drawn.len(), 1, "{notices:?}");
    // More rows were planned than the memory draws, and fewer
    // than the table's: the count stopped on its random blocks.
    let (full, planned) = short_sample(drawn[0]);
    assert_eq!(full, 100_000, "{notices:?}");
    assert!(full < planned && planned < n, "premise: {notices:?}");
    assert!(
        !notices
            .iter()
            .any(|m| m.contains("counted from random blocks")),
        "{notices:?}"
    );
}

/// A table that fits the memory but that the system has no memory
/// to hold is read a second time, with a NOTICE, and builds the
/// pages a held one does.
#[pg_test]
fn a_table_no_memory_holds_is_read_again_and_says_so() {
    install_am_opclasses();
    let table = "stream_no_memory";
    stream_table(table, 32, 3_000);
    let with = "small_n_threshold = 100, seed = 4";
    let columns = "embedding vector_l2_ops";
    let (held, _, _) = build_and_digest(table, columns, with);
    crate::engine::build::TEST_NO_HOLD_MEMORY.set(true);
    let (_, reports) = capture_reports(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (%s) WITH (%s)",
            &[&format!("{table}_idx"), &table, &columns, &with],
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_NO_HOLD_MEMORY.set(false);
    let said: Vec<&LogReport> = reports
        .iter()
        .filter(|r| r.message.contains("no memory to hold"))
        .collect();
    assert_eq!(said.len(), 1, "{reports:?}");
    assert_eq!(said[0].elevel, pg_sys::NOTICE as i32, "{said:?}");
    assert!(
        said[0].message.contains("reads the table a second time")
            && said[0].hint.starts_with("nothing to do")
            && said[0]
                .hint
                .contains("cubelet.build_work_mem is large enough"),
        "{said:?}"
    );
    assert_eq!(index_digest(&format!("{table}_idx")), held);
}

/// Memory the system refuses k-means is an ERROR of this build, with
/// what to change: left to the allocator it ends the backend, and
/// the server restarts every session. `n_lists` sets the size, not
/// `cubelet.build_work_mem`.
#[pg_test]
fn a_build_k_means_has_no_memory_for_fails_alone() {
    install_am_opclasses();
    let table = "kmeans_no_memory";
    stream_table(table, 32, 3_000);
    let refused = |hook: &'static std::thread::LocalKey<
        std::cell::Cell<bool>,
    >| {
        hook.set(true);
        let error = error_of(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100, \
                 n_lists = 40)",
                &[&format!("{table}_idx"), &table],
            ))
            .expect("an ERROR, not an SpiError");
        });
        hook.set(false);

        error
    };
    let error = refused(&crate::engine::build::TEST_NO_SAMPLE_MEMORY);
    assert_sql_error(
        &error,
        "53200",
        &["out of memory for the rows k-means trains on"],
    );
    assert_sql_hint(&error, "lower cubelet.build_work_mem");
    let error = refused(&crate::engine::build::TEST_NO_KMEANS_MEMORY);
    assert_sql_error(
        &error,
        "53200",
        &["out of memory for k-means", "40 lists of 32 dimensions"],
    );
    let hint = error.hint.as_deref().unwrap_or_default();
    assert!(
        hint.starts_with("free memory, or build fewer lists")
            && hint.contains("then run the failed statement again"),
        "{error:?}"
    );
}

/// A cosine index finds unit rows and rows of other lengths alike,
/// built or inserted, for a unit query and for the same query at
/// another length: the rows the exact scan gives.
#[pg_test]
fn a_cosine_index_finds_unit_and_scaled_vectors_alike() {
    install_am_opclasses();
    let (table, n, built, dim, k) =
        ("cosine_units", 3_000, 2_500, 32, 10);
    let unit = |v: &[f32]| -> Vec<f32> {
        let norm = v
            .iter()
            .map(|x| f64::from(*x).powi(2))
            .sum::<f64>()
            .sqrt();
        v.iter().map(|x| (f64::from(*x) / norm) as f32).collect()
    };
    // Every digit: `vector_literal`'s six would leave no unit vector.
    let literal = |v: &[f32]| {
        let parts: Vec<String> =
            v.iter().map(|x| x.to_string()).collect();
        format!("[{}]", parts.join(","))
    };
    let data = deterministic_clustered_vectors(23, n + 20, dim, 12);
    // Every other row a unit vector, the rest 0.01 to 100 long,
    // none of them 1.
    let rows: Vec<Vec<f32>> = data[..n]
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scale = if i % 2 == 0 {
                1.0
            } else {
                [0.01, 0.1, 10.0, 100.0][i / 2 % 4]
            };
            unit(v).iter().map(|x| x * scale).collect()
        })
        .collect();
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
    let insert_sql = format_sql(
        r#"
            INSERT INTO %I (id, embedding)
            SELECT
                id,
                v::VECTOR
            FROM UNNEST($1::BIGINT[], $2::TEXT[]) AS u(id, v)
        "#,
        &[&table],
    );
    let insert = |from: usize, to: usize| {
        let ids: Vec<i64> =
            (from..to).map(|i| i as i64 + 1).collect();
        let values: Vec<String> =
            (from..to).map(|i| literal(&rows[i])).collect();
        Spi::run_with_args(&insert_sql, &[ids.into(), values.into()])
            .expect("insert");
    };
    insert(0, built);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_cosine_ops) WITH (small_n_threshold = 100, seed = 9)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create index");
    insert(built, n);
    Spi::run("SET cubelet.scan_fraction = 1.0").expect("every list");
    Spi::run("SET enable_seqscan = off").expect("set enable_seqscan");
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <=> %L
            LIMIT %L
        "#,
        &[&table, &literal(&unit(&data[n])), &k],
    ))
    .join("\n");
    assert!(
        plan.contains(&format!("Index Scan using {table}_idx")),
        "premise, the index is scanned: {plan}"
    );
    let nearest = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY embedding <=> $1::VECTOR
            LIMIT $2
        "#,
        &[&table],
    );
    let ids = |query: &[f32], exact: bool| -> Vec<i64> {
        let (seqscan, am) = if exact {
            ("on", "off")
        } else {
            ("off", "on")
        };
        Spi::run(&format_sql("SET enable_seqscan = %L", &[&seqscan]))
            .expect("set enable_seqscan");
        Spi::run(&format_sql("SET cubelet.am_enabled = %L", &[&am]))
            .expect("set am_enabled");
        let mut ids: Vec<i64> = Spi::connect(|client| {
            client
                .select(
                    &nearest,
                    None,
                    &[literal(query).into(), (k as i64).into()],
                )
                .expect("nearest")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        ids.sort_unstable();

        ids
    };
    let (mut hits, mut scaled_rows, mut inserted) = (0, 0, 0);
    for query in &data[n..] {
        let query = unit(query);
        let longer: Vec<f32> =
            query.iter().map(|x| x * 37.5).collect();
        let truth = ids(&query, true);
        let found = ids(&query, false);
        assert_eq!(found, ids(&longer, false), "a query's length");
        hits += found.iter().filter(|id| truth.contains(id)).count();
        scaled_rows +=
            found.iter().filter(|&&id| id % 2 == 0).count();
        inserted +=
            found.iter().filter(|&&id| id > built as i64).count();
    }
    Spi::run("RESET cubelet.scan_fraction").expect("reset");
    Spi::run("RESET enable_seqscan").expect("reset");
    Spi::run("RESET cubelet.am_enabled").expect("reset");
    assert!(
        hits >= 19 * k,
        "{hits} of {} exact neighbours found",
        20 * k
    );
    assert!(
        scaled_rows > 0 && inserted > 0,
        "premise: {scaled_rows} scaled and {inserted} inserted \
         rows among the neighbours"
    );
}

/// A concurrent build's table that lost the rows of the sample's
/// first batch since the count trains on the next batch: the index
/// is clustered on the rows left.
#[pg_test]
fn a_first_batch_that_lost_its_rows_trains_on_the_next() {
    use crate::engine::build::{TEST_BATCH_ROWS, TEST_KEEP_ROWS};
    use crate::engine::kmeans::draw_sample;
    install_am_opclasses();
    let (table, n, batch, keep) = ("batches_lost", 6_000, 500, 40);
    stream_table(table, 32, n);
    // The sample is every row; a seed whose first batch holds none
    // of the first `keep`.
    let seed = (1..10_000u64)
        .find(|&seed| {
            draw_sample(n, n, seed).0[..batch]
                .iter()
                .all(|&ordinal| ordinal >= keep)
        })
        .expect("a seed");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    TEST_BATCH_ROWS.set(Some(batch));
    TEST_KEEP_ROWS.set(Some(keep));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, seed = \
             %L)",
            &[&format!("{table}_idx"), &table, &seed],
        ))
        .expect("create index");
    });
    TEST_BATCH_ROWS.set(None);
    TEST_KEEP_ROWS.set(None);
    Spi::run("RESET log_min_messages").expect("reset level");
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    // The rows left, read back from the sort.
    let said =
        format!("trained on {keep} rows in batches of {batch}");
    assert!(
        messages.iter().any(|m| m.contains(&said)),
        "{messages:?}"
    );
    let meta = index_meta(&format!("{table}_idx"));
    assert!(!meta.is_flat(), "{messages:?}");
    // A centroid a row left: no more.
    assert_eq!(meta.n_lists as usize, keep);
}

/// A sort that passes `temp_file_limit` is 53400 naming it, and
/// leaves no file behind.
#[pg_test]
fn the_sort_stops_at_temp_file_limit_with_a_hint() {
    install_am_opclasses();
    let table = "stream_limit";
    stream_table(table, 32, 20_000);
    Spi::run("SET temp_file_limit = '100kB'").expect("set limit");
    crate::engine::build::TEST_SORT_MEMORY.set(Some(64 << 10));
    let error = sql_error(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&format!("{table}_idx"), &table],
    ));
    crate::engine::build::TEST_SORT_MEMORY.set(None);
    Spi::run("RESET temp_file_limit").expect("reset limit");
    assert_eq!(temp_files(), 0);
    // A build goes on.
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("a build after the stopped one");
    assert_sql_error(
        &error,
        "53400",
        &["sort stopped", "temp_file_limit"],
    );
    assert_sql_hint(&error, "SET temp_file_limit = -1");
}

/// Fewer than 500 live rows in a clustered table: not calibrated,
/// with a NOTICE that says how many are live.
#[pg_test]
fn too_few_live_rows_leave_the_index_uncalibrated() {
    install_am_opclasses();
    let table = "stream_few_live";
    stream_table(table, 16, 2_000);
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id > 400
        "#,
        &[&table],
    ))
    .expect("delete");
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&format!("{table}_idx"), &table],
    );
    let (_, notices) = capture_notices(|| {
        Spi::run(&create).expect("create index");
    });
    assert!(
        notices.iter().any(|n| n.contains(
            "not calibrated: 400 of the table's 2000 rows are live"
        )),
        "{notices:?}"
    );
    assert_eq!(
        calibration_state(&format!("{table}_idx")),
        (0, Some("too_few_live".to_string()))
    );
}

/// The NOTICE's hint quotes a schema and table that need it.
#[pg_test]
fn the_too_few_live_hint_quotes_names() {
    install_am_opclasses();
    run_sql("CREATE SCHEMA \"Dead Rows\"");
    // Raw names: `unit_table` quotes each part.
    unit_table("Dead Rows.Mostly", 8, 400);
    // 400 live of 1,200 versions: each update's old one is indexed.
    for _ in 0..2 {
        run_sql(
            r#"
                UPDATE "Dead Rows"."Mostly"
                SET
                    id = id + 1000000
            "#,
        );
    }
    let (_, reports) = capture_reports(|| {
        run_sql(
            r#"
                CREATE INDEX mostly_idx ON "Dead Rows"."Mostly"
                    USING cubelet (embedding vector_l2_ops) WITH
                    (small_n_threshold = 100);
            "#,
        )
    });
    let notice = reports
        .iter()
        .find(|r| {
            r.elevel == pg_sys::NOTICE as i32
                && r.message.contains("not calibrated")
        })
        .expect("a NOTICE");
    assert!(
        notice.message.contains(
            "400 of the table's 1200 rows are live, 500 needed"
        ),
        "{notice:?}"
    );
    assert!(
        notice.hint.contains("VACUUM \"Dead Rows\".\"Mostly\";")
            && notice
                .hint
                .contains("REINDEX INDEX \"Dead Rows\".mostly_idx"),
        "{notice:?}"
    );
}

/// In a background worker, whose NOTICEs no one sees, calibration's
/// fallback, too few live rows, is a WARNING. The index records it,
/// and the doctor warns of it.
#[pg_test]
fn calibration_fallbacks_are_warnings_in_a_worker() {
    /// Puts the backend's type back, on an ERROR too.
    struct Restore(pg_sys::BackendType::Type);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: a backend global, on this thread.
            unsafe { pg_sys::MyBackendType = self.0 };
        }
    }
    install_am_opclasses();
    unit_table("worker_dead", 8, 400);
    for _ in 0..2 {
        run_sql(
            r#"
            UPDATE worker_dead
            SET
                id = id + 1000000
        "#,
        );
    }
    let table = "worker_dead";
    // SAFETY: a backend global, on this thread.
    let restore = Restore(unsafe { pg_sys::MyBackendType });
    // SAFETY: as above.
    unsafe {
        pg_sys::MyBackendType = pg_sys::BackendType::B_BG_WORKER;
    }
    let (_, warnings) = capture_warnings(|| {
        run_sql(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_cosine_ops) WITH (small_n_threshold = 100, seed \
             = 5)",
            &[&format!("{table}_idx"), &table],
        ))
    });
    drop(restore);
    assert!(
        warnings.iter().any(|w| w.contains("not calibrated")),
        "{warnings:?}"
    );
    assert_eq!(
        fallback_of(&format!("{table}_idx")).as_deref(),
        Some("too_few_live")
    );
    // The index left uncalibrated warns, until a rebuild that
    // calibrates.
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "warn", "{detail}");
    assert!(detail.ends_with(": public.worker_dead_idx"), "{detail}");
    assert!(hint.is_some_and(|h| h.contains("VACUUM")));
    // As `index_calibration`, only for who may read the table.
    run_sql(
        r#"
            CREATE ROLE calib_stranger;

            GRANT USAGE ON SCHEMA cubelet TO calib_stranger;
        "#,
    );
    run_sql("SET ROLE calib_stranger");
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    run_sql("RESET ROLE");
    assert_eq!(status, "warn", "{detail}");
    assert!(
        detail.starts_with("not checked, no SELECT on the table: "),
        "{detail}"
    );
    // No scan uses an invalid index, such as a leftover copy.
    let set_valid = |valid: bool| {
        Spi::run_with_args(
            r#"
                UPDATE pg_index
                SET
                    indisvalid = $1
                WHERE
                    indexrelid = 'worker_dead_idx'::REGCLASS
            "#,
            &[valid.into()],
        )
        .expect("set indisvalid")
    };
    set_valid(false);
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "ok", "{detail}");
    set_valid(true);
    // 200 more live rows: 600 of them.
    run_sql(
        r#"
            INSERT INTO worker_dead
            SELECT
                id + 2000000,
                embedding
            FROM worker_dead
            LIMIT 200;

            REINDEX INDEX worker_dead_idx;
        "#,
    );
    assert_eq!(fallback_of("worker_dead_idx"), None);
    let (status, detail, _) =
        doctor_check(&doctor_rows(), "calibration");
    assert_eq!(status, "ok", "{detail}");
}

/// `calib_fallback` of `cubelet.index_calibration(index)`.
fn fallback_of(index: &str) -> Option<String> {
    Spi::get_one_with_args(
        r#"
            SELECT calib_fallback
            FROM cubelet.index_calibration($1::REGCLASS);
        "#,
        &[index.into()],
    )
    .expect("index_calibration")
}

/// Dead rows are indexed, and the index calibrated without a NOTICE
/// about them.
#[pg_test]
fn an_index_with_dead_rows_is_calibrated_without_a_notice() {
    install_am_opclasses();
    let table = "stream_dead";
    stream_table(table, 16, 3_000);
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id %% 3 = 0
        "#,
        &[&table],
    ))
    .expect("delete");
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100)",
        &[&format!("{table}_idx"), &table],
    );
    let (_, notices) = capture_notices(|| {
        Spi::run(&create).expect("create index");
    });
    assert!(
        !notices.iter().any(|n| n.contains("dead")),
        "{notices:?}"
    );
    let (samples, fallback) =
        calibration_state(&format!("{table}_idx"));
    assert!(samples > 0, "calibrated");
    assert_eq!(fallback, None);
    // The 1,000 dead rows are indexed too.
    let meta = {
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        crate::engine::metapage::read(open.index())
    };
    assert_eq!(meta.total_vectors, 3_000);
}

/// A held build whose rows pass its limit streams from there, and
/// writes the pages a build that held them all does.
#[pg_test]
fn a_held_build_past_its_limit_writes_the_held_pages() {
    install_am_opclasses();
    let table = "stream_overflow";
    stream_table(table, 32, 3_000);
    let with = "small_n_threshold = 100, seed = 21";
    let columns = "embedding vector_l2_ops, tenant";
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    let holds = |m: &[String]| {
        m.iter().any(|l| l.contains("build holds the table's rows"))
    };
    let (held, messages, _) = build_and_digest(table, columns, with);
    assert!(holds(&messages), "{messages:?}");
    // 500 rows' worth.
    let row = crate::engine::source::Batch::row_bytes(32);
    crate::engine::build::TEST_HOLD_LIMIT.set(Some(500 * row));
    let (overflowed, reports) = capture_reports(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (%s) WITH (%s)",
            &[&format!("{table}_idx"), &table, &columns, &with],
        ))
        .expect("create index");

        index_digest(&format!("{table}_idx"))
    });
    crate::engine::build::TEST_HOLD_LIMIT.set(None);
    Spi::run("RESET log_min_messages").expect("reset level");
    let messages: Vec<&str> =
        reports.iter().map(|r| r.message.as_str()).collect();
    assert!(
        messages.iter().any(|l| l.contains("build streams")),
        "{messages:?}"
    );
    // A held build past its limit streams: the system refused
    // no memory, so no NOTICE.
    assert!(
        !messages.iter().any(|m| m.contains("no memory to hold")),
        "{messages:?}"
    );
    assert_eq!(overflowed, held);
}

/// NULL vectors (skipped) and NULL filter values (indexed, never
/// matching) build the same pages held, streamed and spilled.
#[pg_test]
fn nulls_build_the_same_pages_held_streamed_and_spilled() {
    install_am_opclasses();
    let table = "stream_nulls";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(32),
                tenant BIGINT
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(23, 3_000, 32, 6),
    );
    Spi::run(&format_sql(
        r#"
            UPDATE %I
            SET
                tenant = id %% 7
            WHERE
                id %% 5 <> 0;

            INSERT INTO %I
            SELECT
                id + 100000,
                NULL,
                id %% 3
            FROM %I
            WHERE
                id <= 200;
        "#,
        &[&table, &table, &table],
    ))
    .expect("nulls");
    let with = "small_n_threshold = 100, seed = 8";
    let columns = "embedding vector_cosine_ops, tenant";
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    let mut digests = Vec::new();
    for (never_hold, memory, path, sort) in [
        (false, None, "build holds", "in memory"),
        (true, None, "build streams", "in memory"),
        (true, Some(64u64 << 10), "build streams", "on disk"),
    ] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        crate::engine::build::TEST_SORT_MEMORY.set(memory);
        let (digest, messages, _) =
            build_and_digest(table, columns, with);
        crate::engine::build::TEST_SORT_MEMORY.set(None);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let said =
            |part: &str| messages.iter().any(|m| m.contains(part));
        assert!(said(path) && said(sort), "{messages:?}");
        // Every row with a vector, NULL filter values and the
        // UPDATE's 2,400 dead versions included; no NULL vector.
        assert!(said("build sort: 5400 records"), "{messages:?}");
        digests.push(digest);
    }
    Spi::run("RESET log_min_messages").expect("reset level");
    assert!(digests.windows(2).all(|w| w[0] == w[1]), "{digests:?}");
}

/// 499 live rows of a clustered table leave it uncalibrated, 500
/// calibrate.
#[pg_test]
fn five_hundred_live_rows_calibrate_and_499_do_not() {
    install_am_opclasses();
    let table = "stream_boundary";
    stream_table(table, 16, 1_000);
    let build = || {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
        let state = calibration_state(&format!("{table}_idx"));
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
        state
    };
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id > 500
        "#,
        &[&table],
    ))
    .expect("delete");
    let (samples, fallback) = build();
    assert!(samples > 0 && fallback.is_none(), "{fallback:?}");
    Spi::run(&format_sql(
        r#"
            DELETE FROM %I
            WHERE
                id = 500
        "#,
        &[&table],
    ))
    .expect("delete");
    assert_eq!(build(), (0, Some("too_few_live".to_string())));
}

/// A build whose rows are gone by the sample pass (a concurrent
/// build's table emptied after the count) builds a flat index of
/// what its scan finds, and says so, naming `calibration_queries`
/// when it was set.
#[pg_test]
fn a_build_whose_rows_are_gone_by_the_sample_is_flat() {
    install_am_opclasses();
    let table = "stream_gone";
    stream_table(table, 32, 2_000);
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I AS SELECT embedding FROM %I
                WHERE id <= 100
        "#,
        &[&format!("{table}_q"), &table],
    ))
    .expect("query table");

    for (never_hold, with, lost) in [
        (false, "", false),
        (true, "", false),
        (
            false,
            ", calibration_queries = 'public.stream_gone_q'",
            true,
        ),
    ] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        crate::engine::build::TEST_KEEP_ROWS.set(Some(0));
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet \
                 (embedding vector_l2_ops) WITH \
                 (small_n_threshold = 100%s)",
                &[&format!("{table}_idx"), &table, &with],
            ))
            .expect("create index");
        });
        crate::engine::build::TEST_KEEP_ROWS.set(None);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let flat: Vec<&LogReport> = reports
            .iter()
            .filter(|r| r.message.contains("the index is flat"))
            .collect();
        assert_eq!(flat.len(), 1, "{with}");
        assert_eq!(
            flat[0]
                .message
                .ends_with("calibration_queries is not used"),
            lost,
            "{}",
            flat[0].message
        );
        assert!(flat[0].hint.contains("REINDEX"), "{}", flat[0].hint);
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        let meta = crate::engine::metapage::read(open.index());
        drop(open);
        assert!(meta.is_flat());
        assert_eq!(meta.n_lists, 1);
        assert_eq!(meta.total_vectors, 2_000);
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
}

/// A build that trained its lists and then finds no row to put in
/// them (a concurrent build's table emptied after the sample) is
/// flat: with lists of no page, every later insert would fail.
#[pg_test]
fn a_build_whose_rows_are_gone_by_the_scan_takes_inserts() {
    install_am_opclasses();
    let table = "stream_emptied";
    let index = "stream_emptied_idx";
    stream_table(table, 32, 2_000);
    for columns in
        ["embedding vector_l2_ops", "embedding vector_l2_ops, tenant"]
    {
        crate::engine::build::TEST_NEVER_HOLD.set(true);
        crate::engine::build::TEST_NO_ROWS.set(true);
        let (_, reports) = capture_reports(|| {
            run_fmt(
                "CREATE INDEX %I ON %I USING cubelet (%s) WITH \
                 (small_n_threshold = 100)",
                &[&index, &table, &columns],
            );
        });
        crate::engine::build::TEST_NO_ROWS.set(false);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let flat: Vec<&LogReport> = reports
            .iter()
            .filter(|r| r.message.contains("the index is flat"))
            .collect();
        assert_eq!(flat.len(), 1, "{columns}");
        assert!(flat[0].hint.contains("REINDEX"), "{}", flat[0].hint);
        let meta = index_meta(index);
        assert!(meta.is_flat() && meta.built_flat());
        assert_eq!((meta.n_lists, meta.total_vectors), (1, 0));

        run_fmt(
            r#"
                INSERT INTO %I (id, embedding)
                SELECT
                    id + 10000,
                    embedding
                FROM %I
                WHERE
                    id <= 5
            "#,
            &[&table, &table],
        );
        let vectors = deterministic_clustered_vectors(17, 5, 32, 6);
        let mut found = nearest_ids(table, &vectors[0], 10, false);
        found.sort_unstable();
        assert_eq!(found, [10_001, 10_002, 10_003, 10_004, 10_005]);
        run_fmt("DROP INDEX %I", &[&index]);
        run_fmt(
            r#"
                DELETE FROM %I
                WHERE
                    id > 10000
            "#,
            &[&table],
        );
    }
}

/// The ids of `table`'s `k` rows nearest `query` by `<=>`, through
/// its index.
fn cosine_ids(
    table: &str,
    query: &str,
    k: usize,
) -> Vec<i64> {
    run_sql("SET enable_seqscan = OFF");
    let sql = format_sql(
        r#"
            SELECT id
            FROM %I
            ORDER BY v <=> %L
            LIMIT %L
        "#,
        &[&table, &query, &k],
    );
    let plan = explain_lines(&sql).join("\n");
    assert!(plan.contains("Index Scan"), "{plan}");

    rq_ids(&sql)
}

/// A cosine index leaves zero vectors out, as pgvector's do: `<=>`
/// is NaN for them, so a sort by it has them last, and none may take
/// the place of a row further than 1.
#[pg_test]
fn a_cosine_index_leaves_zero_vectors_out() {
    install_am_opclasses();
    assert_eq!(
        Spi::get_one::<bool>(
            "SELECT '[0,0]'::VECTOR <=> '[1,0]' = 'NaN'"
        ),
        Ok(Some(true)),
        "premise: pgvector's distance"
    );
    for (table, ty, opclass) in [
        ("zero_vector", "vector", "vector_cosine_ops"),
        ("zero_halfvec", "halfvec", "halfvec_cosine_ops"),
    ] {
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT,
                    v %I(2)
                )
            "#,
            &[&table, &ty],
        );
        run_fmt(
            r#"
                INSERT INTO %I
                VALUES
                    (1, '[1,0]'),
                    (2, '[-1,0]'),
                    (3, '[0,0]')
            "#,
            &[&table],
        );
        let index = format!("{table}_idx");
        run_fmt(
            "CREATE INDEX %I ON %I USING cubelet (v %I)",
            &[&index, &table, &opclass],
        );
        assert_eq!(index_meta(&index).total_vectors, 2);
        run_fmt(
            r#"
                INSERT INTO %I
                VALUES
                    (4, '[0,0]'),
                    (5, '[-1,1]')
            "#,
            &[&table],
        );
        assert_eq!(meta_inserted_since_build(&index), 1);
        assert_eq!(cosine_ids(table, "[1,0]", 3), [1, 5, 2]);
        // As a sort of the whole table has them, up to the NaNs.
        run_sql("SET enable_indexscan = OFF");
        run_sql("SET enable_seqscan = on");
        let sorted = rq_ids(&format_sql(
            r#"
                SELECT id
                FROM %I
                ORDER BY v <=> '[1,0]'
                LIMIT 3
            "#,
            &[&table],
        ));
        run_sql("RESET enable_indexscan");
        run_sql("RESET enable_seqscan");
        assert_eq!(sorted, [1, 5, 2]);
    }
}

/// With lists: zero vectors are in none, whether the build holds the
/// table or reads it again, and calibration does without them. A
/// table of nothing else leaves the index flat, and says why.
#[pg_test]
fn a_clustered_cosine_index_leaves_zero_vectors_out() {
    install_am_opclasses();
    let table = "zero_lists";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT,
                v VECTOR(32)
            )
        "#,
        &[&table],
    );
    let mut vectors =
        deterministic_clustered_vectors(23, 2_000, 32, 6);
    for v in vectors.iter_mut().step_by(4) {
        v.fill(0.0);
    }
    insert_in_chunks(table, "id, v", &vectors, |_| String::new());

    run_sql("SET log_min_messages = debug1");
    let mut digests = Vec::new();
    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        let (digest, messages, state) = build_and_digest(
            table,
            "v vector_cosine_ops",
            "small_n_threshold = 100, seed = 5",
        );
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        assert!(
            messages
                .iter()
                .any(|m| m.contains("build sort: 1500 records")),
            "{messages:?}"
        );
        assert!(state.0 > 0 && state.1.is_none(), "{state:?}");
        digests.push(digest);
    }
    run_sql("RESET log_min_messages");
    assert_eq!(digests[0], digests[1]);

    run_fmt(
        "CREATE INDEX zero_lists_idx ON %I USING cubelet (v \
         vector_cosine_ops) WITH (small_n_threshold = 100, seed = 5)",
        &[&table],
    );
    assert!(!index_meta("zero_lists_idx").is_flat());
    set_iterative_scan("relaxed_order");
    let found =
        cosine_ids(table, &vector_literal(&vectors[1]), 2_000);
    reset_iterative_scan();
    assert_eq!(found.len(), 1_500);
    assert!(found.iter().all(|id| id % 4 != 1), "{found:?}");

    run_fmt(
        r#"
            UPDATE %I
            SET
                v = v - v
        "#,
        &[&table],
    );
    let (_, reports) =
        capture_reports(|| run_sql("REINDEX INDEX zero_lists_idx"));
    // The dead versions, which an older snapshot may still read, are
    // no sample's.
    assert!(
        reports.iter().any(|r| r.message.contains("zero vectors")),
        "{:?}",
        reports.iter().map(|r| &r.message).collect::<Vec<_>>()
    );
    assert!(index_meta("zero_lists_idx").is_flat());
}

/// A cosine index's filter statistics are of the rows it holds: of a
/// zero vector's row neither the value nor a NULL.
#[pg_test]
fn a_cosine_index_counts_no_filter_value_of_a_zero_vector() {
    install_am_opclasses();
    let table = "zero_filter";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT,
                embedding VECTOR(32),
                tenant BIGINT
            )
        "#,
        &[&table],
    );
    let mut vectors =
        deterministic_clustered_vectors(29, 2_000, 32, 6);
    for v in vectors.iter_mut().step_by(4) {
        v.fill(0.0);
    }
    // A zero vector's tenant is NULL or its own.
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        match i % 8 {
            0 => None,
            4 => Some((10_000 + i).to_string()),
            odd => Some((odd % 2).to_string()),
        }
    });

    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        run_fmt(
            "CREATE INDEX zero_filter_idx ON %I USING cubelet \
             (embedding vector_cosine_ops, tenant) WITH \
             (small_n_threshold = 100)",
            &[&table],
        );
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let open = open_index_oid(am_format_oid("zero_filter_idx"));
        let meta = crate::engine::metapage::read(open.index());
        let mut stats = crate::engine::stats::read(
            open.index(),
            meta.stats_start,
        );
        drop(open);
        stats.entries.sort_unstable();
        // Of each 8 rows 2 and 6 have tenant 0, the odd ones 1.
        assert_eq!(stats.entries, [(0, 500), (1, 1_000)]);
        assert_eq!((stats.null_count, stats.total), (0, 1_500));
        run_sql("DROP INDEX zero_filter_idx");
    }
}

/// A cosine table of zero vectors falls flat at each rebuild, which
/// reads all of it: the next is due after inserts of a tenth of its
/// rows, whatever its threshold, and not after a few, rolled back
/// or not. Another index keeps its threshold.
#[pg_test]
fn a_cosine_index_fallen_flat_is_not_due_after_a_few_inserts() {
    install_am_opclasses();
    let table = "zero_due";
    stream_table(table, 32, 300);
    run_fmt(
        r#"
            CREATE TABLE %I AS
            SELECT
                id,
                (embedding - embedding)::VECTOR(32) AS embedding
            FROM %I
        "#,
        &[&"zero_all", &table],
    );
    run_sql("ANALYZE zero_all");
    run_sql(
        "CREATE INDEX zero_all_idx ON zero_all USING cubelet \
         (embedding vector_cosine_ops) WITH (small_n_threshold = 1)",
    );
    let meta = index_meta("zero_all_idx");
    assert!(meta.built_flat());
    assert_eq!((meta.total_vectors, meta.small_n_threshold), (0, 30));
    let due = |rows: usize| {
        for _ in 0..rows {
            run_fmt(
                r#"
                    INSERT INTO zero_all
                    SELECT
                        id,
                        embedding
                    FROM %I
                    LIMIT 1
                "#,
                &[&table],
            );
        }
        let open = open_index_oid(am_format_oid("zero_all_idx"));

        crate::maintain::flat_growth(open.index())
            .expect("a flat index")
            .schedules()
    };
    assert!(!due(10), "a few inserts");
    assert!(!due(49), "one short of twice a tenth");
    assert!(due(1), "twice a tenth");

    for (opclass, due_from) in
        [("vector_cosine_ops", 30), ("vector_l2_ops", 1)]
    {
        // The sample finds no row, the scan all 300.
        crate::engine::build::TEST_KEEP_ROWS.set(Some(0));
        run_fmt(
            "CREATE INDEX zero_due_idx ON %I USING cubelet \
             (embedding %I) WITH (small_n_threshold = 1)",
            &[&table, &opclass],
        );
        crate::engine::build::TEST_KEEP_ROWS.set(None);
        let meta = index_meta("zero_due_idx");
        assert!(meta.built_flat());
        assert_eq!(meta.total_vectors, 300);
        assert_eq!(meta.small_n_threshold, due_from, "{opclass}");
        run_sql("DROP INDEX zero_due_idx");
    }
}

/// A build that still trains k-means but finds fewer than 50 of its
/// sample rows live (a concurrent build's table lost the others
/// after the count) is clustered, uncalibrated, and says so.
#[pg_test]
fn a_build_with_too_few_sample_rows_left_is_not_calibrated() {
    install_am_opclasses();
    let table = "stream_few_left";
    stream_table(table, 32, 3_000);
    let sample = crate::engine::calibrate::sample_size(3_000);
    // The sample's places among the 1,000 rows kept.
    let left =
        crate::engine::calibrate::sample_rows(3_000, sample, 15)
            .into_iter()
            .filter(|&row| row < 1_000)
            .count();

    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        crate::engine::build::TEST_KEEP_ROWS.set(Some(1_000));
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops) WITH (small_n_threshold = 100, seed \
                 = 15)",
                &[&format!("{table}_idx"), &table],
            ))
            .expect("create index");
        });
        crate::engine::build::TEST_KEEP_ROWS.set(None);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let said: Vec<&LogReport> = reports
            .iter()
            .filter(|r| r.message.contains("not calibrated"))
            .collect();
        assert_eq!(said.len(), 1, "{reports:?}");
        assert!(
            said[0].message.contains(&format!(
                "not calibrated: {left} of {sample} sample rows were"
            )),
            "{}",
            said[0].message
        );
        assert!(said[0].hint.contains("VACUUM"), "{}", said[0].hint);
        assert_eq!(
            calibration_state(&format!("{table}_idx")),
            (0, Some("too_few_live".to_string()))
        );
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        let meta = crate::engine::metapage::read(open.index());
        drop(open);
        assert!(!meta.is_flat() && meta.n_lists > 1);
        assert_eq!(meta.total_vectors, 3_000);
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
}

/// A sample that lost rows since the count still calibrates down to
/// 50 of them, on the ones left.
#[pg_test]
fn a_build_with_fifty_sample_rows_left_is_calibrated() {
    install_am_opclasses();
    let table = "stream_enough_left";
    stream_table(table, 32, 6_000);
    let sample = crate::engine::calibrate::sample_size(6_000);
    assert!(sample > 51, "{sample}");
    let rows =
        crate::engine::calibrate::sample_rows(6_000, sample, 15);

    for (never_hold, left) in
        [(false, 50), (true, 50), (false, 51), (true, 51)]
    {
        // Up to the last sample row that stays.
        let keep = rows[left - 1] as usize + 1;
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        crate::engine::build::TEST_KEEP_ROWS.set(Some(keep));
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, seed = \
             15)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
        crate::engine::build::TEST_KEEP_ROWS.set(None);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        assert_eq!(
            calibration_state(&format!("{table}_idx")),
            (left as i32, None)
        );
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
}

/// A pass over random blocks is one sequential scan to
/// `pg_stat_all_tables`, however many runs of blocks it reads.
#[pg_test]
fn a_pass_over_random_blocks_counts_as_one_scan() {
    install_am_opclasses();
    let table = "stream_scans";
    stream_table(table, 32, 5_000);
    let scans = || {
        Spi::get_one_with_args::<i64>(
            "SELECT pg_stat_get_xact_numscans($1::REGCLASS)",
            &[table.into()],
        )
        .expect("numscans")
        .expect("a count")
    };
    let before = scans();
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(10));
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 9)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create index");
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    // The count, the sample and the scan.
    assert_eq!(scans() - before, 3);
}

/// A filtered build in 1 MB, its two sorts sharing what is left,
/// writes the pages one in 64 MB does. The k-means sample fits both.
#[pg_test]
fn a_filtered_build_in_little_memory_writes_the_same_pages() {
    install_am_opclasses();
    let table = "stream_small_filter";
    stream_table(table, 16, 9_000);
    let mut digests = Vec::new();
    for memory in ["1MB", "64MB"] {
        Spi::run(&format_sql(
            "SET cubelet.build_work_mem = %L",
            &[&memory],
        ))
        .expect("set memory");
        let (_, warnings) = capture_warnings(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (embedding \
                 vector_l2_ops, tenant) WITH (small_n_threshold = \
                 100, seed = 6)",
                &[&format!("{table}_idx"), &table],
            ))
            .expect("create index");
        });
        assert!(
            !warnings.iter().any(|n| n.contains("k-means trained")),
            "{memory}: {warnings:?}"
        );
        digests.push(index_digest(&format!("{table}_idx")));
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    assert_eq!(digests[0], digests[1]);
}

/// A list page that comes back from disk changed, unreadable or with
/// rows missing, stops calibration with the corrupt-index error
/// every reader raises. It names the block, and what to run: the
/// failed CREATE INDEX left no index to REINDEX.
#[pg_test]
fn a_page_corrupted_before_calibration_is_a_corrupt_index() {
    install_am_opclasses();
    let table = "stream_torn";
    stream_table(table, 32, 2_000);
    // Four lists of several pages: the last block is no list's head.
    let create = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, seed = 2, \
         n_lists = 4)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run(&create).expect("create index");
    let last = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192 - 1",
        &[format!("{table}_idx").into()],
    )
    .expect("size")
    .expect("a size") as u32;
    let refused = |sql: &str, entries: u32| {
        crate::engine::build::TEST_PAGE_ENTRIES
            .set(Some((last, entries)));
        let error = sql_error(sql);
        crate::engine::build::TEST_PAGE_ENTRIES.set(None);
        let block = format!("corrupt list page at block {last} ");
        assert_sql_error(&error, "XX002", &[&block]);
        error
    };
    let reindex =
        format_sql("REINDEX INDEX %I", &[&format!("{table}_idx")]);
    let error = refused(&reindex, 0);
    assert!(error.message.contains("0 rows, not"), "{error:?}");
    assert_sql_hint(
        &error,
        &format_sql(
            "REINDEX INDEX public.%I",
            &[&format!("{table}_idx")],
        ),
    );
    Spi::run(&format_sql(
        "DROP INDEX %I",
        &[&format!("{table}_idx")],
    ))
    .expect("drop");

    for entries in [0, u32::MAX] {
        let error = refused(&create, entries);
        assert_sql_hint(&error, "(if a CREATE INDEX: CREATE INDEX");
        // The count is checked on a page that parses.
        let said = if entries == 0 {
            "0 rows, not"
        } else {
            "exceeds this page's capacity"
        };
        assert!(error.message.contains(said), "{error:?}");
    }
}

/// TEST-ONLY: a backend's [`TEST_KEEP_ROWS`], for tests that build
/// through `dblink`.
///
/// [`TEST_KEEP_ROWS`]: crate::engine::build::TEST_KEEP_ROWS
#[pg_extern]
fn keep_sample_rows(rows: i32) {
    crate::engine::build::TEST_KEEP_ROWS.set(Some(rows as usize));
}

/// TEST-ONLY: a backend's [`TEST_PAGE_ENTRIES`], for tests that build
/// through `dblink`.
///
/// [`TEST_PAGE_ENTRIES`]: crate::engine::build::TEST_PAGE_ENTRIES
#[pg_extern]
fn tear_list_page(
    block: i32,
    entries: i32,
) {
    crate::engine::build::TEST_PAGE_ENTRIES
        .set(Some((block as u32, entries as u32)));
}

/// The hint of a build that failed on a corrupt page holds for what
/// made the index: a CREATE INDEX, also on a table the same
/// (sub)transaction truncated, an ALTER TABLE that rebuilds the index
/// with or without the table, and a partition's, which is not created
/// by itself; a REINDEX, and an ALTER TABLE or CLUSTER that rewrites
/// the table and reindexes the index it has. Run again on good pages,
/// each statement works.
#[pg_test]
fn a_failed_builds_hint_names_what_to_run_again() {
    install_am_opclasses();
    stream_table("torn_rows", 32, 2_000);
    run_sql(
        r#"
            CREATE TABLE torn_text AS SELECT id, embedding,
                (id % 7)::TEXT AS tag FROM torn_rows;

            CREATE INDEX torn_text_idx ON torn_text
                USING cubelet (embedding vector_l2_ops,
                tag) WITH (small_n_threshold = 100, n_lists = 8,
                seed = 6);

            CREATE INDEX torn_text_id ON torn_text (id);

            CREATE TABLE torn_new (
                id BIGINT,
                embedding VECTOR(32)
            );

            CREATE TABLE torn_part (
                id BIGINT,
                embedding VECTOR(32)
            )
            PARTITION BY RANGE (id);

            CREATE TABLE torn_part_1 PARTITION OF torn_part
            FOR VALUES FROM (0) TO (100000);

            INSERT INTO torn_part
            SELECT
                id,
                embedding
            FROM torn_rows;
        "#,
    );
    let again = "run the failed statement again";
    // The first list's head: past the metapage, any stats page and
    // the directory's two. Eight lists: calibration reads only the
    // lists its queries probe, and its one level of eight probes
    // them all. The seed keeps the runs alike.
    for (block, sql, index) in [
        (
            3,
            "CREATE INDEX torn_rows_idx ON torn_rows USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, n_lists = 8, seed = 6)",
            Some("torn_rows_idx"),
        ),
        (
            3,
            r#"
                TRUNCATE torn_new;

                INSERT INTO torn_new
                SELECT
                    id,
                    embedding
                FROM torn_rows;

                CREATE INDEX torn_new_idx ON torn_new
                    USING cubelet (embedding vector_l2_ops) WITH
                    (small_n_threshold = 100, n_lists = 8, seed = 6)
            "#,
            Some("torn_new_idx"),
        ),
        (
            4,
            "ALTER TABLE torn_text ALTER COLUMN tag TYPE TEXT \
             COLLATE \"C\"",
            Some("torn_text_idx"),
        ),
        (
            4,
            "ALTER TABLE torn_text ALTER COLUMN tag TYPE TEXT \
             COLLATE \"C\" USING tag || 'x'",
            Some("torn_text_idx"),
        ),
        (
            3,
            "CREATE INDEX torn_part_idx ON torn_part USING cubelet \
             (embedding vector_l2_ops) WITH (small_n_threshold = \
             100, n_lists = 8, seed = 6)",
            None,
        ),
    ] {
        tear_list_page(block, 0);
        let error = sql_error(sql);
        crate::engine::build::TEST_PAGE_ENTRIES.set(None);
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        run_sql(sql);
        let want = match index {
            Some(index) => {
                // Every name qualified, as the hint's are.
                run_sql("SET search_path = pg_catalog");
                let definition = Spi::get_one_with_args::<String>(
                    "SELECT pg_get_indexdef($1::REGCLASS)",
                    &[format_sql("public.%I", &[&index]).into()],
                )
                .expect("pg_get_indexdef")
                .expect("a definition");
                run_sql("RESET search_path");
                format!("{again} (if a CREATE INDEX: {definition})")
            }
            None => again.to_string(),
        };
        assert_eq!(error.hint, Some(want), "{sql}");
    }
    let reindex = "REINDEX INDEX public.torn_text_idx";
    let rewritten = format!("{again} (if a REINDEX: {reindex})");

    for (sql, want) in [
        (reindex, reindex),
        // `id` is not in the index.
        (
            "ALTER TABLE torn_text ALTER COLUMN id TYPE INTEGER",
            rewritten.as_str(),
        ),
        ("CLUSTER torn_text USING torn_text_id", &rewritten),
    ] {
        tear_list_page(4, 0);
        let error = sql_error(sql);
        crate::engine::build::TEST_PAGE_ENTRIES.set(None);
        assert_sql_error(&error, "XX002", &["0 rows, not"]);
        run_sql(sql);
        assert_eq!(error.hint.as_deref(), Some(want), "{sql}");
    }
}

/// `pg_stat_progress_create_index` shows the count and its scan of
/// the table, whether the build holds the rows it reads or streams
/// the table again. A view of queries looks right after it.
#[pg_test]
fn the_progress_view_shows_the_count() {
    install_am_opclasses();
    let table = "stream_progress";
    stream_table(table, 32, 2_000);
    Spi::run(&format_sql(
        r#"
            CREATE FUNCTION public.note_progress() RETURNS BOOLEAN
                LANGUAGE plpgsql
                AS $$
            BEGIN
                PERFORM pg_stat_clear_snapshot();
                RAISE NOTICE '%%', (
                    SELECT
                        phase || ', ' || blocks_done || ' of '
                            || blocks_total
                    FROM pg_stat_progress_create_index
                    WHERE pid = pg_backend_pid()
                );
                RETURN TRUE;
            END
            $$;

            CREATE VIEW public.%I AS
            SELECT embedding
            FROM public.%I
            WHERE
                id <= 100
                AND (SELECT public.note_progress());
        "#,
        &[&format!("{table}_q"), &table],
    ))
    .expect("a view that reports");
    let blocks = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192",
        &[table.into()],
    )
    .expect("size")
    .expect("a size");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = notice").expect("set level");
    let want = format!(
        "building index: counting rows, {blocks} of {blocks}"
    );
    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        let create = format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, \
             calibration_queries = %L)",
            &[
                &format!("{table}_idx"),
                &table,
                &format_sql("public.%I", &[&format!("{table}_q")]),
            ],
        );
        let (_, reports) = capture_reports(|| {
            Spi::run(&create).expect("create index");
        });
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        assert!(
            reports.iter().any(|r| r.message == want),
            "{want}: {reports:?}"
        );
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// A count whose first random blocks hold too few live rows for the
/// sample draws more, here up to every block, and builds the pages
/// a build that held the table does.
#[pg_test]
fn a_short_count_widens_to_every_block() {
    install_am_opclasses();
    let table = "stream_widen";
    stream_table(table, 32, 5_000);
    let blocks = Spi::get_one_with_args::<i64>(
        "SELECT pg_relation_size($1::REGCLASS) / 8192",
        &[table.into()],
    )
    .expect("size")
    .expect("a size");
    let with = "small_n_threshold = 100, seed = 4";
    let columns = "embedding vector_l2_ops";
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    let (held, messages, _) = build_and_digest(table, columns, with);
    assert!(
        messages.iter().any(|m| m.contains("build holds the table")),
        "{messages:?}"
    );
    crate::engine::build::TEST_NEVER_HOLD.set(true);
    // Read alone, the first block is short: 1 of them.
    crate::engine::build::TEST_COUNT_BLOCKS.set(Some(1));
    let (_, short, _) = build_and_digest(table, columns, with);
    crate::engine::build::TEST_COUNT_BLOCKS.set(None);
    let one =
        format!("pg_cubelet: build count read 1 of {blocks} blocks");
    assert!(short.contains(&one), "{one}: {short:?}");
    crate::engine::build::TEST_FIRST_DRAW.set(Some(1));
    let (widened, messages, state) =
        build_and_digest(table, columns, with);
    crate::engine::build::TEST_FIRST_DRAW.set(None);
    crate::engine::build::TEST_NEVER_HOLD.set(false);
    Spi::run("RESET log_min_messages").expect("reset level");
    let read = format!(
        "pg_cubelet: build count read {blocks} of {blocks} blocks"
    );
    assert!(messages.contains(&read), "{read}: {messages:?}");
    assert!(
        messages
            .iter()
            .any(|m| m.contains("build streams the table")),
        "{messages:?}"
    );
    assert!(state.0 > 0, "calibrated: {state:?}");
    assert_eq!(widened, held);
}

/// A streamed build of HOT-updated rows indexes each chain once, by
/// its root, as a held build does.
#[pg_test]
fn a_streamed_build_of_hot_chains_writes_the_held_pages() {
    install_am_opclasses();
    let table = "stream_hot";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(32),
                tenant BIGINT GENERATED ALWAYS AS (id %% 7) STORED
            )
            WITH (fillfactor = 50)
        "#,
        &[&table],
    ))
    .expect("create table");
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(29, 3_000, 32, 6),
    );
    Spi::run(&format_sql(
        r#"
            UPDATE %I
            SET
                embedding = embedding + embedding
            WHERE
                id %% 4 = 0
        "#,
        &[&table],
    ))
    .expect("update");
    let hot = Spi::get_one_with_args::<i64>(
        "SELECT pg_stat_get_xact_tuples_hot_updated($1::REGCLASS)",
        &[table.into()],
    )
    .expect("hot")
    .expect("a count");
    assert!(hot > 0, "no HOT update");
    let with = "small_n_threshold = 100, seed = 12";
    let columns = "embedding vector_l2_ops, tenant";
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    let mut digests = Vec::new();
    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        let (digest, messages, _) =
            build_and_digest(table, columns, with);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        // One entry a chain: its updated versions are not indexed.
        assert!(
            messages
                .iter()
                .any(|m| m.contains("build sort: 3000 records")),
            "{messages:?}"
        );
        digests.push(digest);
    }
    Spi::run("RESET log_min_messages").expect("reset level");
    assert_eq!(digests[0], digests[1]);
}

/// `cubelet.build_work_mem` decides whether a build holds the table:
/// one that fits half of it is held, a larger one streamed. (1 MB:
/// the test build's minimum is 64 kB, not 64 MB.)
#[pg_test]
fn build_work_mem_decides_whether_a_build_holds() {
    install_am_opclasses();
    let table = "stream_mem";
    stream_table(table, 32, 20_000);
    let with = "small_n_threshold = 100, seed = 6";
    let columns = "embedding vector_l2_ops";
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for (memory, said) in [
        ("64MB", "build holds the table's rows"),
        ("1MB", "build streams the table's rows"),
    ] {
        Spi::run(&format_sql(
            "SET cubelet.build_work_mem = %L",
            &[&memory],
        ))
        .expect("set memory");
        let (_, reports) = capture_reports(|| {
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (%s) WITH (%s)",
                &[&format!("{table}_idx"), &table, &columns, &with],
            ))
            .expect("create index");
        });
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
        let messages: Vec<&str> =
            reports.iter().map(|r| r.message.as_str()).collect();
        assert!(
            messages.iter().any(|m| m.contains(said)),
            "{memory}: {messages:?}"
        );
    }
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// `cubelet.build_work_mem` is 256 MB unless set, takes a unit and
/// any size an integer setting does, and refuses less than its
/// minimum: 64 MB, and 64 kB in this build
/// (`gucs::MIN_BUILD_WORK_MEM`).
#[pg_test]
fn build_work_mem_is_256_mb_and_has_only_a_minimum() {
    let show = || {
        Spi::get_one::<String>("SHOW cubelet.build_work_mem")
            .expect("show")
            .expect("a value")
    };
    // In a subtransaction: the test goes on after it.
    let refused = |value: String| {
        let error = sql_error(&format_sql(
            "SET cubelet.build_work_mem = %L",
            &[&value],
        ));
        assert_sql_error(
            &error,
            "22023",
            &["outside the valid range"],
        );
    };
    assert_eq!(show(), "256MB");
    Spi::run("SET cubelet.build_work_mem = '64GB'").expect("set");
    assert_eq!(show(), "64GB");
    Spi::run("SET cubelet.build_work_mem = '2147483647kB'")
        .expect("set");
    assert_eq!(show(), "2147483647kB");
    let least = crate::gucs::MIN_BUILD_WORK_MEM;
    Spi::run(&format_sql(
        "SET cubelet.build_work_mem = %L",
        &[&least],
    ))
    .expect("set");
    refused(format!("{}kB", least - 1));
    assert_eq!(show(), format!("{least}kB"));
    Spi::run("RESET cubelet.build_work_mem").expect("reset");
}

/// A build under the most the setting takes sizes its batches and
/// sorts without overflow, and calibrates.
#[pg_test]
fn a_build_takes_the_largest_build_work_mem() {
    install_am_opclasses();
    let table = "stream_most_mem";
    stream_table(table, 16, 3_000);
    Spi::run("SET cubelet.build_work_mem = '2147483647kB'")
        .expect("set memory");
    let (_, warnings) = capture_warnings(|| {
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (seed = 3)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
    });
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    assert!(warnings.is_empty(), "{warnings:?}");
    let (samples, _) = calibration_state(&format!("{table}_idx"));
    assert!(samples > 0, "calibrated");
}

/// Whether a build holds the table counts its TOAST pages: one in
/// memory that its rows would fit and its pages do not, streams.
#[pg_test]
fn a_tables_toast_counts_toward_holding_it() {
    install_am_opclasses();
    let (table, dim, n) = ("stream_toast", 800, 1_000);
    stream_table(table, dim, n);
    let size = |sql: &str| {
        Spi::get_one_with_args::<i64>(sql, &[table.into()])
            .expect("size")
            .expect("a size")
    };
    let heap = size("SELECT pg_relation_size($1::REGCLASS)");
    let toast = size(
        r#"
            SELECT pg_relation_size(reltoastrelid)
            FROM pg_class
            WHERE
                oid = $1::REGCLASS
        "#,
    );
    let rows = n as i64
        * crate::engine::source::Batch::row_bytes(dim) as i64;
    // Between the rows and the pages, so that a build that took the
    // table for its heap alone would hold every row.
    let half = (rows + heap + toast) / 2;
    assert!(
        heap < half && rows < half && half < heap + toast,
        "heap {heap}, TOAST {toast}, rows {rows}"
    );
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    Spi::run(&format_sql(
        "SET cubelet.build_work_mem = %L",
        &[&(2 * half / 1024)],
    ))
    .expect("set memory");
    let (_, messages, _) = build_and_digest(
        table,
        "embedding vector_l2_ops",
        "small_n_threshold = 100, seed = 6",
    );
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
    assert!(
        messages.iter().any(|m| m.contains("build streams")),
        "{messages:?}"
    );
}

/// A `halfvec` table's rows take twice its bytes as a batch's
/// `f32`s: with three times the table's bytes a `vector` build
/// holds its rows and a `halfvec` one streams.
#[pg_test]
fn a_halfvec_build_holds_half_the_table_a_vector_one_does() {
    install_am_opclasses();
    stream_table("stream_full", 32, 20_000);
    Spi::run(
        r#"
            CREATE TABLE stream_half AS SELECT id,
                embedding::HALFVEC(32) AS embedding FROM stream_full
        "#,
    )
    .expect("halfvec table");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1").expect("set level");
    for (table, columns, said) in [
        ("stream_full", "embedding vector_l2_ops", "build holds"),
        ("stream_half", "embedding halfvec_l2_ops", "build streams"),
    ] {
        let kb = Spi::get_one_with_args::<i64>(
            "SELECT pg_table_size($1::REGCLASS) * 3 / 1024",
            &[table.into()],
        )
        .expect("size")
        .expect("a size");
        Spi::run(&format_sql(
            "SET cubelet.build_work_mem = %L",
            &[&kb],
        ))
        .expect("set memory");
        let (_, messages, _) = build_and_digest(
            table,
            columns,
            "small_n_threshold = 100, seed = 6",
        );
        assert!(
            messages.iter().any(|m| m.contains(said)),
            "{table}, {kb} kB: {messages:?}"
        );
    }
    Spi::run("RESET cubelet.build_work_mem").expect("reset memory");
    Spi::run("RESET log_min_messages").expect("reset level");
}

/// Dead rows are in neither sample nor truth, held or streamed. Each
/// live row has 30 dead copies: as neighbours they would be found at
/// once, but as candidates they crowd the live ones out of a pool
/// of 100. The dead rows far off would draw a centroid: they come
/// before the live ones, as the sample counts rows in scan order.
#[pg_test]
fn dead_rows_are_no_sample_and_no_neighbours() {
    install_am_opclasses();
    let table = "stream_crowd";
    stream_table("stream_crowd_seed", 16, 600);
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I AS
            SELECT
                100000 + g AS id,
                ARRAY_FILL(1000 + g %% 7, ARRAY[16])::VECTOR(16)
                    AS embedding
            FROM GENERATE_SERIES(1, 2000) AS g;

            INSERT INTO %I
            SELECT
                l.id + 1000 * g,
                l.embedding
            FROM
                stream_crowd_seed AS l,
                GENERATE_SERIES(0, 30) AS g;

            DELETE FROM %I
            WHERE
                id NOT BETWEEN 30001 AND 30600;
        "#,
        &[&table, &table, &table],
    ))
    .expect("dead rows");

    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 100, \
             rescore_multiplier = 1, seed = 2)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        // A scan caches the directory.
        let query = deterministic_clustered_vectors(17, 1, 16, 6);
        nearest_ids(table, &query[0], 1, false);
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        let meta = crate::engine::metapage::read(open.index());
        assert_eq!(meta.total_vectors, 600 * 31 + 2_000);
        assert!(meta.calib_samples > 0, "calibrated");
        assert!(
            meta.calib_recall < 0.5,
            "never held {never_hold}: recall {}",
            meta.calib_recall
        );
        let directory = crate::engine::cache::directory(
            open.index(),
            meta.generation,
        )
        .expect("a cached directory");
        for i in 0..directory.n_entries() {
            let far = directory.centroid(i)[0];
            assert!(
                far.abs() < 500.0,
                "never held {never_hold}: centroid {i} at {far}"
            );
        }
        drop(open);
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
}

/// The stats page counts every filter value as `GROUP BY` does, the
/// `BIGINT` extremes, negative ones and NULLs included, from a sort
/// in memory and one on disk.
#[pg_test]
fn the_stats_page_counts_negative_and_extreme_values() {
    install_am_opclasses();
    let table = "stream_i64";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    let literal = |v: i64| Some(v.to_string());
    let literals: Vec<Option<String>> =
        (0..40).map(|k| literal(k - 20)).collect();
    bulk_insert_vectors_with_tenant(
        table,
        &deterministic_clustered_vectors(31, 20_000, 8, 6),
        |i| match i % 11 {
            0 => literal(i64::MIN),
            1 | 2 => literal(i64::MAX),
            3 => None,
            4 => literal(-1),
            _ => literals[i % 40].clone(),
        },
    );
    let group_by = format_sql(
        r#"
            SELECT
                tenant,
                COUNT(*) AS n
            FROM %I
            WHERE
                tenant IS NOT NULL
            GROUP BY tenant
        "#,
        &[&table],
    );
    let mut want: Vec<(i64, u32)> = Spi::connect(|client| {
        client
            .select(&group_by, None, &[])
            .expect("group by")
            .map(|row| {
                let tenant: i64 =
                    row.get_by_name("tenant").unwrap().unwrap();
                let n: i64 = row.get_by_name("n").unwrap().unwrap();
                (tenant, n as u32)
            })
            .collect()
    });
    want.sort_unstable();
    assert_eq!(want[0].0, i64::MIN);
    assert_eq!(want[want.len() - 1].0, i64::MAX);
    let nulls = 20_000 - want.iter().map(|v| v.1).sum::<u32>();
    assert!(nulls > 0);

    for memory in [None, Some(64u64 << 10)] {
        crate::engine::build::TEST_NEVER_HOLD.set(true);
        crate::engine::build::TEST_SORT_MEMORY.set(memory);
        Spi::run(&format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops, tenant) WITH (small_n_threshold = 100)",
            &[&format!("{table}_idx"), &table],
        ))
        .expect("create index");
        crate::engine::build::TEST_SORT_MEMORY.set(None);
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        let open =
            open_index_oid(am_format_oid(&format!("{table}_idx")));
        let meta = crate::engine::metapage::read(open.index());
        let mut stats = crate::engine::stats::read(
            open.index(),
            meta.stats_start,
        );
        stats.entries.sort_unstable();
        assert_eq!(stats.entries, want, "{memory:?}");
        assert_eq!(stats.null_count, nulls);
        assert_eq!(stats.total, 20_000);
        assert_eq!(stats.residual_count, 0);
        drop(open);
        Spi::run(&format_sql(
            "DROP INDEX %I",
            &[&format!("{table}_idx")],
        ))
        .expect("drop");
    }
}

/// Sample rows put in any order are read back by place, each its
/// own bytes, from memory or from temporary files, which go with
/// the sort.
#[pg_test]
fn sample_rows_are_read_back_by_place() {
    use crate::engine::{
        kmeans::Sample as _,
        rows::{Held, Sample},
        sorter::SampleRows,
    };
    let (dim, n) = (8, 5_000u32);
    let row = |place: u32| -> Vec<f32> {
        (0..dim).map(|d| (place * 8 + d) as f32 / 64.0).collect()
    };
    // About a center off the origin, as a build's E3M4 is.
    let center: Vec<f32> =
        (0..dim).map(|d| 40.0 + d as f32).collect();
    for mut one in [
        Sample::zeroed(Held::FP32, dim as usize, 1),
        Sample::zeroed(Held::FP16, dim as usize, 1),
        Sample::about(center.into(), 1),
    ] {
        let held = one.held();
        let mut back = one.like(1);
        let mut read = vec![0.0; dim as usize];
        let mut put = read.clone();
        for memory in [64u64 << 10, 64 << 20] {
            let mut rows = SampleRows::new(&one, memory);
            // No stretch of places in order.
            for i in 0..n {
                let place = i * 2_003 % n;
                one.set(0, &row(place));
                rows.put(place, &one);
            }
            rows.finish();
            assert_eq!(
                temp_files() > 0,
                memory < 1 << 20,
                "{held:?}"
            );
            for place in 0..n {
                one.set(0, &row(place));
                assert!(
                    rows.next_into(&mut back, 0),
                    "{held:?}, place {place}"
                );
                assert_eq!(
                    back.row(0, &mut read),
                    one.row(0, &mut put),
                    "{held:?}, place {place}"
                );
            }
            assert!(!rows.next_into(&mut back, 0));
            drop(rows);
            assert_eq!(temp_files(), 0);
        }
        let mut none = SampleRows::new(&one, 64 << 10);
        none.finish();
        assert!(!none.next_into(&mut back, 0));
    }
}

/// Sample rows are put and read back held as the sample they were
/// made from, about its center, the one `Arc`: a row or a batch
/// about another, of equal values or not, or of another form,
/// panics; rows of no center pass.
#[pg_test]
fn sample_rows_refuse_a_row_about_another_center() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use crate::engine::{
        rows::{Held, Sample},
        sorter::SampleRows,
    };
    let refused = |f: &mut dyn FnMut()| -> String {
        let caught = catch_unwind(AssertUnwindSafe(f))
            .expect_err("a sample about another center");

        caught
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                caught.downcast_ref::<&str>().map(|s| s.to_string())
            })
            .unwrap_or_default()
    };
    let center =
        || -> std::sync::Arc<[f32]> { vec![100.0; 8].into() };
    let a = Sample::about(center(), 1);
    // Equal values, another `Arc`.
    let b = Sample::about(center(), 1);
    let said = refused(&mut || {
        let mut rows = SampleRows::new(&a, 64 << 10);
        rows.put(0, &b);
    });
    assert!(said.contains("a spilled row's center"), "{said}");
    let said = refused(&mut || {
        let mut rows = SampleRows::new(&a, 64 << 10);
        rows.put(0, &a);
        rows.finish();
        rows.next_into(&mut b.like(1), 0);
    });
    assert!(said.contains("a spilled row's center"), "{said}");
    // Of another form: FP16s against `f32`s, put or read.
    let f32s = Sample::zeroed(Held::FP32, 8, 1);
    let f16s = Sample::zeroed(Held::FP16, 8, 1);
    let said = refused(&mut || {
        SampleRows::new(&f32s, 64 << 10).put(0, &f16s);
    });
    assert!(said.contains("a spilled row's form"), "{said}");
    let said = refused(&mut || {
        let mut rows = SampleRows::new(&f32s, 64 << 10);
        rows.put(0, &f32s);
        rows.finish();
        rows.next_into(&mut f16s.like(1), 0);
    });
    assert!(said.contains("a spilled row's form"), "{said}");
    let mut rows = SampleRows::new(&f32s, 64 << 10);
    rows.put(0, &Sample::zeroed(Held::FP32, 8, 1));
    rows.finish();
    assert!(rows.next_into(&mut f32s.like(1), 0));
}

/// The sample rows' sort stops at `temp_file_limit` as the
/// records' does.
#[pg_test]
fn the_sample_rows_sort_stops_at_temp_file_limit() {
    use crate::engine::{
        rows::{Held, Sample},
        sorter::SampleRows,
    };
    Spi::run("SET temp_file_limit = '100kB'").expect("set limit");
    let error = error_of(|| {
        let one = Sample::zeroed(Held::FP32, 32, 1);
        let mut rows = SampleRows::new(&one, 64 << 10);
        for place in 0..20_000u32 {
            rows.put(place, &one);
        }
        rows.finish();
    });
    Spi::run("RESET temp_file_limit").expect("reset limit");
    assert_eq!(temp_files(), 0);
    assert_sql_error(
        &error,
        "53400",
        &["sort stopped", "temp_file_limit"],
    );
    assert_sql_hint(
        &error,
        "the k-means sample past its first batch",
    );
}

/// The filter values' sort stops at `temp_file_limit` as the
/// records' does.
#[pg_test]
fn the_filter_values_sort_stops_at_temp_file_limit() {
    Spi::run("SET temp_file_limit = '100kB'").expect("set limit");
    let error = error_of(|| {
        let mut values = crate::engine::sorter::Values::new(
            64 << 10,
            crate::engine::sorter::User::Build,
        );
        values.put((0..200_000).rev());
        values.finish();
    });
    Spi::run("RESET temp_file_limit").expect("reset limit");
    assert_eq!(temp_files(), 0);
    assert_sql_error(
        &error,
        "53400",
        &["sort stopped", "temp_file_limit"],
    );
    assert_sql_hint(&error, "SET temp_file_limit = -1");
}

/// A build warns where the centroids' rounding blurs the lists: rows
/// far from the origin for the lists' width, or with one component
/// far larger than the rest, even where that puts every row in one
/// list, all as far from its centroid. Not for rows near the origin.
#[pg_test]
fn a_build_warns_of_lists_far_from_the_origin_for_their_width() {
    install_am_opclasses();
    let near = deterministic_clustered_vectors(401, 1_000, 16, 8);
    let moved = |by: &dyn Fn(usize) -> f32| -> Vec<Vec<f32>> {
        let shift = |(i, x): (usize, &f32)| x + by(i);

        near.iter()
            .map(|v| v.iter().enumerate().map(shift).collect())
            .collect()
    };
    let all = moved(&|_| 100_000.0);
    let one = moved(&|i| {
        if i == 0 {
            1_000_000.0
        } else {
            0.0
        }
    });
    let unit: Vec<Vec<f32>> =
        deterministic_clustered_vectors(409, 1_000, 768, 8)
            .iter()
            .map(|v| tk::unit_f32(v))
            .collect();
    let blurred: Vec<Vec<f32>> = unit
        .iter()
        .map(|v| v.iter().copied().chain([10_000.0]).collect())
        .collect();
    for (table, vectors, warned) in [
        ("far_near", &near, false),
        ("far_unit", &unit, false),
        ("far_all", &all, true),
        ("far_one", &one, true),
        ("far_blurred", &blurred, true),
    ] {
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(%L)
                )
            "#,
            &[&table, &vectors[0].len()],
        );
        bulk_insert_vectors(table, vectors);
        let index = format!("{table}_idx");

        let (_, warnings) = capture_warnings(|| {
            run_fmt(
                r#"
                    CREATE INDEX %I ON %I
                    USING cubelet (embedding vector_l2_ops)
                    WITH (
                        n_lists = 8,
                        small_n_threshold = 100,
                        seed = 7
                    )
                "#,
                &[&index, &table],
            )
        });

        let far: Vec<&String> = warnings
            .iter()
            .filter(|w| w.contains("far from the origin"))
            .collect();
        assert_eq!(
            far.len(),
            usize::from(warned),
            "{table}: {far:?}"
        );
        if table == "far_blurred" {
            let longest = split_longest(split_oid(&index));
            assert_eq!(longest, 1_000, "premise: one list has all");
        }
    }
}
