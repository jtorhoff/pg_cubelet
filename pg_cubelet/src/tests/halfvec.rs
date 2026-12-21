// ---- halfvec columns: halfvec_{cosine,l2,ip}_ops ----

/// `f` under the settings that pick the path `nearest_by` scans
/// with: the index (`exact = false`) or a seqscan, reset after.
fn on_path<T>(
    exact: bool,
    f: impl FnOnce() -> T,
) -> T {
    Spi::run(if exact {
        r#"
            SET enable_seqscan = on;

            SET cubelet.am_enabled = off
        "#
    } else {
        r#"
            SET enable_seqscan = off;

            SET cubelet.am_enabled = on
        "#
    })
    .expect("set the path");
    let out = f();
    Spi::run(
        r#"
        RESET enable_seqscan;

        RESET cubelet.am_enabled
    "#,
    )
    .expect("reset the path");

    out
}

/// A `match` over the ORDER BY operator `$op`, which no `%I` or
/// `%L` can stand for: the template with it between `$before`
/// and `$after`.
macro_rules! halfvec_by_op {
    ($op:expr, $before:literal, $after:literal $(,)?) => {
        match $op {
            "<->" => concat!($before, "<->", $after),
            "<=>" => concat!($before, "<=>", $after),
            "<#>" => concat!($before, "<#>", $after),
            other => panic!("no ORDER BY operator {other}"),
        }
    };
}

/// The query `nearest_by` runs: `$1` the row, `$2` the LIMIT.
fn nearest_sql(
    table: &str,
    column: &str,
    op: &str,
) -> String {
    let template = halfvec_by_op!(
        op,
        "SELECT id FROM %I ORDER BY %I ",
        " (SELECT %I FROM %I WHERE id = $1) LIMIT $2",
    );

    format_sql(template, &[&table, &column, &column, &table])
}

/// The ids of `table`'s `k` nearest rows to row `of`'s `column` by
/// `op`: through the index (`exact = false`) or a seqscan.
fn nearest_by(
    table: &str,
    column: &str,
    op: &str,
    of: i64,
    k: usize,
    exact: bool,
) -> Vec<i64> {
    on_path(exact, || {
        Spi::connect(|client| {
            client
                .select(
                    &nearest_sql(table, column, op),
                    None,
                    &[of.into(), (k as i64).into()],
                )
                .expect("nearest query")
                .map(|row| row.get::<i64>(1).unwrap().unwrap())
                .collect()
        })
    })
}

/// The query for tenant 3's 10 nearest rows to row `of`'s `column`
/// by `op`, the row as a literal.
fn tenant_nearest_sql(
    table: &str,
    column: &str,
    op: &str,
    of: i64,
) -> String {
    let query = Spi::get_one_with_args::<String>(
        &format_sql(
            r#"
                SELECT %I::TEXT
                FROM %I
                WHERE
                    id = $1
            "#,
            &[&column, &table],
        ),
        &[of.into()],
    )
    .expect("query row")
    .expect("a row");
    // A literal, not `$1`: `EXPLAIN` takes no parameters.
    let template = halfvec_by_op!(
        op,
        "SELECT id FROM %I WHERE tenant = 3 ORDER BY %I ",
        " %L LIMIT 10",
    );

    format_sql(template, &[&table, &column, &query])
}

/// `id`, `embedding vector(dim)` and `h halfvec(dim)` holding the
/// same values, rounded to FP16s, plus a `tenant`. One `INSERT`: an
/// `UPDATE` would leave old versions a `CREATE INDEX` in the same
/// transaction still indexes.
fn halfvec_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    let src = format!("{table}_src");
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&src, &dim],
    ))
    .expect("create source");
    bulk_insert_vectors(
        &src,
        &deterministic_clustered_vectors(5, n, dim, 12),
    );
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I AS
            SELECT
                id,
                embedding::HALFVEC::VECTOR(%L) AS embedding,
                embedding::HALFVEC(%L) AS h,
                id %% 5 AS tenant
            FROM %I
            ORDER BY id
        "#,
        &[&table, &dim, &dim, &src],
    ))
    .expect("create table");
}

/// The rows read from their FP16s in place so far, in this
/// backend (`heap::TEST_FP16S_READ`).
fn fp16s_read() -> u64 {
    crate::engine::heap::TEST_FP16S_READ
        .load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a halfvec row is read in place here: on CI it is
/// (`vector`'s and `distance`'s tests).
fn reads_in_place() -> bool {
    crate::vector::FP16::cpu_path().is_some()
        && crate::engine::distance::Kernel::best().reads_fp16s()
}

/// A halfvec component reads as pgvector's own cast to `vector`
/// reads it: the cast is the oracle, subnormals and the largest
/// half included.
#[pg_test]
fn a_halfvec_datum_reads_as_pgvector_casts_it() {
    create_extension_vector();
    let literal = "[1e-7, -6e-5, 65504, -0.333, 3.14159, 1e-5, 0, \
                   -0.0, 1.5e-6, 2049, 0.1]";
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        $1::HALFVEC,
                        $1::HALFVEC::VECTOR::REAL[]
                "#,
                None,
                &[literal.into()],
            )
            .expect("select")
            .first();
        let half = row
            .get_datum_by_ordinal(1)
            .expect("halfvec")
            .expect("not NULL");
        let cast = row
            .get::<Vec<f32>>(2)
            .expect("real[]")
            .expect("not NULL");
        // SAFETY: a halfvec datum, a varlena, live in this SPI
        // connection.
        let read = unsafe { crate::vector::parse(half, true) }
            .expect("a halfvec parses");
        assert_eq!(read.len(), 11);
        for (got, want) in read.iter().zip(&cast) {
            assert_eq!(got.to_bits(), want.to_bits(), "{read:?}");
        }
    });
}

/// A halfvec index returns what a vector index on the same values
/// returns, flat and clustered, filtered or not, for each metric:
/// the build and the rescore read the same `f32`s. It also reaches
/// the exact seqscan's recall bar.
#[pg_test]
fn a_halfvec_index_answers_as_a_vector_index_on_its_values() {
    install_am_opclasses();
    let table = "halfvec_vs_vector";
    let dim = 32;
    halfvec_table(table, dim, 3_000);

    for (metric, op) in
        [("l2", "<->"), ("cosine", "<=>"), ("ip", "<#>")]
    {
        for (threshold, filter) in
            [(10_000, ""), (100, ""), (100, ", tenant")]
        {
            let answers = |column: &str, ty: &str| {
                let create = match filter {
                    "" => {
                        "CREATE INDEX %I ON %I USING cubelet (%I \
                         %I) WITH (small_n_threshold = %L, seed = 9, \
                         rescore_multiplier = 10)"
                    }
                    ", tenant" => {
                        "CREATE INDEX %I ON %I USING cubelet (%I \
                         %I, tenant) WITH (small_n_threshold = %L, \
                         seed = 9, rescore_multiplier = 10)"
                    }
                    other => panic!("no filter {other}"),
                };
                Spi::run(&format_sql(
                    create,
                    &[
                        &format!("{table}_idx"),
                        &table,
                        &column,
                        &format!("{ty}_{metric}_ops"),
                        &threshold,
                    ],
                ))
                .expect("create index");
                let ids: Vec<Vec<i64>> = (1..=20)
                    .map(|q| {
                        nearest_by(
                            table,
                            column,
                            op,
                            q * 101,
                            10,
                            false,
                        )
                    })
                    .collect();
                Spi::run(&format_sql(
                    "DROP INDEX %I",
                    &[&format!("{table}_idx")],
                ))
                .expect("drop index");
                ids
            };
            let half = answers("h", "halfvec");
            let full = answers("embedding", "vector");
            let case = format!("{metric}, {threshold}{filter}");
            assert_eq!(half, full, "{case}");
            let hits: usize = (1..=20)
                .zip(&half)
                .map(|(q, got)| {
                    let exact =
                        nearest_by(table, "h", op, q * 101, 10, true);
                    got.iter().filter(|id| exact.contains(id)).count()
                })
                .sum();
            assert!(hits >= 180, "{case}: recall@10 {hits}/200");
        }
    }
}

/// The rescore reads a halfvec row's FP16s where they lie
/// (`distance`'s `*_fp16s`): at a dimension that leaves every
/// kernel a tail, a clustered halfvec index still answers a
/// filtered query as a vector index on the same values, in mode H
/// and in mode L (each has its rescore), for each metric. The
/// copy gives the same answers, so the rows read in place are
/// counted.
#[pg_test]
fn a_halfvec_rescore_reads_a_dimension_with_a_tail() {
    install_am_opclasses();
    let table = "halfvec_tail";
    halfvec_table(table, 37, 2_000);
    for (metric, op) in
        [("l2", "<->"), ("cosine", "<=>"), ("ip", "<#>")]
    {
        for mode in ["h", "l"] {
            let answers = |column: &str, ty: &str| {
                Spi::run(&format_sql(
                    "CREATE INDEX %I ON %I USING cubelet (%I %I, \
                     tenant) WITH (small_n_threshold = 100, seed = \
                     9, rescore_multiplier = 10)",
                    &[
                        &format!("{table}_idx"),
                        &table,
                        &column,
                        &format!("{ty}_{metric}_ops"),
                    ],
                ))
                .expect("create index");
                Spi::run(&format_sql(
                    "SET cubelet.force_scan_mode = %L",
                    &[&mode],
                ))
                .expect("force the mode");
                let before = fp16s_read();
                let ids: Vec<Vec<i64>> = on_path(false, || {
                    let plan = explain_lines(&tenant_nearest_sql(
                        table, column, op, 97,
                    ))
                    .join("\n");
                    // In the index, the filter with it (so mode
                    // H filters too).
                    assert!(
                        plan.contains(&format!("{table}_idx"))
                            && plan.contains("Index Cond"),
                        "{plan}"
                    );

                    (1..=20)
                        .map(|q| {
                            rq_ids(&tenant_nearest_sql(
                                table,
                                column,
                                op,
                                q * 97,
                            ))
                        })
                        .collect()
                });
                // The scans ran in the index, on the mode's path.
                assert_eq!(last_scan_mode(), mode);
                assert!(
                    ids.iter().all(|ids| ids.len() == 10),
                    "{ids:?}"
                );
                // Every row returned was rescored: a halfvec's
                // from its FP16s in place, a vector's never.
                let read = fp16s_read() - before;
                if ty == "halfvec" && reads_in_place() {
                    assert!(read >= 200, "{read} read in place");
                } else {
                    assert_eq!(read, 0);
                }
                Spi::run("RESET cubelet.force_scan_mode")
                    .expect("reset the mode");
                Spi::run(&format_sql(
                    "DROP INDEX %I",
                    &[&format!("{table}_idx")],
                ))
                .expect("drop index");

                ids
            };
            assert_eq!(
                answers("h", "halfvec"),
                answers("embedding", "vector"),
                "{metric}, mode {mode}"
            );
        }
    }
}

/// A flat index's exact scan reads a halfvec row's FP16s where
/// they lie, as the rescore does: at a dimension that leaves every
/// kernel a tail, a flat halfvec index answers as a flat vector
/// index on the same values, filtered or not, for each metric,
/// and as pgvector's seqscan. The copy gives the same answers, so
/// the rows read in place are counted: every row a query's filter
/// passes.
#[pg_test]
fn a_flat_halfvec_scan_reads_a_dimension_with_a_tail() {
    install_am_opclasses();
    let table = "halfvec_flat_tail";
    let (rows, queries) = (500, 20);
    halfvec_table(table, 37, rows);
    // A query scores every row, tenant 3's every fifth.
    let scored = ((rows + rows / 5) * queries) as u64;

    for (metric, op) in
        [("l2", "<->"), ("cosine", "<=>"), ("ip", "<#>")]
    {
        // Each query row's answers, then its tenant's.
        let answers = |column: &str, ty: &str| {
            // Below the default threshold: flat.
            Spi::run(&format_sql(
                "CREATE INDEX %I ON %I USING cubelet (%I %I, tenant)",
                &[
                    &format!("{table}_idx"),
                    &table,
                    &column,
                    &format!("{ty}_{metric}_ops"),
                ],
            ))
            .expect("create index");
            let before = fp16s_read();
            let of = |q: i64| q * 23;
            let all: Vec<Vec<i64>> = (1..=queries as i64)
                .map(|q| {
                    nearest_by(table, column, op, of(q), 10, false)
                })
                .collect();
            let tenant: Vec<Vec<i64>> = on_path(false, || {
                (1..=queries as i64)
                    .map(|q| {
                        rq_ids(&tenant_nearest_sql(
                            table,
                            column,
                            op,
                            of(q),
                        ))
                    })
                    .collect()
            });
            assert_eq!(last_scan_mode(), "flat");
            assert!(
                tenant.iter().all(|ids| {
                    ids.len() == 10
                        && ids.iter().all(|id| id % 5 == 3)
                }),
                "{tenant:?}"
            );
            // A halfvec row is scored from its FP16s in place, a
            // vector row never; a row the filter drops is not
            // scored.
            let read = fp16s_read() - before;
            if ty == "halfvec" && reads_in_place() {
                assert_eq!(read, scored);
            } else {
                assert_eq!(read, 0);
            }
            Spi::run(&format_sql(
                "DROP INDEX %I",
                &[&format!("{table}_idx")],
            ))
            .expect("drop index");

            (all, tenant)
        };
        let half = answers("h", "halfvec");
        assert_eq!(half, answers("embedding", "vector"), "{metric}");
        // pgvector's seqscan is the oracle, but for a tie at the
        // cut: its 9 nearest are in, and no row past its 11.
        for (q, got) in (1..=queries as i64).zip(&half.0) {
            let exact = nearest_by(table, "h", op, q * 23, 11, true);
            assert!(
                exact[..9].iter().all(|id| got.contains(id))
                    && got.iter().all(|id| exact.contains(id)),
                "{metric}, row {}: {got:?}, exact {exact:?}",
                q * 23
            );
        }
    }
}

/// A row inserted into a halfvec index is found, and
/// `cubelet.create_index` picks the halfvec opclass.
#[pg_test]
fn a_halfvec_index_takes_inserts_and_create_index_picks_its_opclass()
{
    install_am_opclasses();
    let table = "halfvec_insert";
    halfvec_table(table, 16, 2_000);
    Spi::run_with_args(
        "SELECT cubelet.create_index($1::REGCLASS, 'h', 'l2', \
         filter_column => 'tenant')",
        &[table.into()],
    )
    .expect("create_index");
    let def = Spi::get_one_with_args::<String>(
        r#"
            SELECT indexdef
            FROM pg_indexes
            WHERE
                tablename = $1
                AND indexdef LIKE '%cubelet%'
        "#,
        &[table.into()],
    )
    .expect("indexdef")
    .expect("an index");
    assert!(def.contains("halfvec_l2_ops"), "{def}");
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I (id, h, tenant)
            SELECT
                100000,
                ('[' || array_to_string(array_fill(7, ARRAY[16]),
                    ',') || ']')::HALFVEC,
                1
        "#,
        &[&table],
    ))
    .expect("insert");
    assert_eq!(
        nearest_by(table, "h", "<->", 100_000, 1, false),
        [100_000]
    );
}

/// A halfvec column is named for what it is: a halfvec index needs
/// its own opclass, which a `vector` opclass is not.
#[pg_test]
fn a_vector_opclass_on_a_halfvec_column_is_refused() {
    install_am_opclasses();
    let table = "halfvec_wrong_opclass";
    halfvec_table(table, 8, 50);
    let message = sql_error(&format_sql(
        "CREATE INDEX ON %I USING cubelet (h vector_l2_ops)",
        &[&table],
    ))
    .message;
    assert!(
        message.contains("does not accept data type halfvec"),
        "{message}"
    );
}

/// `cubelet.create_index` on a `halfvec` column whose opclass is
/// missing (pgvector gained `halfvec` but the install failed) names
/// the remedy.
#[pg_test]
fn create_index_names_the_install_when_a_halfvec_opclass_is_missing()
{
    install_am_opclasses();
    let table = "halfvec_no_opclass";
    halfvec_table(table, 8, 50);
    run_sql(
        "ALTER EXTENSION pg_cubelet DROP OPERATOR CLASS \
         halfvec_l2_ops USING cubelet",
    );
    run_sql("DROP OPERATOR CLASS halfvec_l2_ops USING cubelet");
    let error = error_of(|| {
        Spi::run_with_args(
            "SELECT cubelet.create_index($1::REGCLASS, 'h', 'l2')",
            &[table.into()],
        )
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
    });
    assert_sql_error(&error, "42704", &["halfvec_l2_ops"]);
    assert_sql_hint(&error, "cubelet._install_opclasses()");
}

/// A build of a halfvec column, held or streamed, loses nothing:
/// past block 0 (which names the heap column) its pages are a vector
/// index's on the same values.
#[pg_test]
fn a_halfvec_build_holds_fp16s_and_writes_a_vector_builds_pages() {
    install_am_opclasses();
    let table = "halfvec_pages";
    let dim = 24;
    halfvec_table(table, dim, 3_000);
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let index = format!("{table}_idx");
    // `tenant`: a second key column.
    let pages = |column: &str,
                 opclass: &str,
                 tenant: bool,
                 never_hold: bool| {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        let create = if tenant {
            "CREATE INDEX %I ON %I USING cubelet (%I %I, tenant) \
             WITH (small_n_threshold = 100, seed = 3)"
        } else {
            "CREATE INDEX %I ON %I USING cubelet (%I %I) WITH \
             (small_n_threshold = 100, seed = 3)"
        };
        Spi::run(&format_sql(
            create,
            &[&index, &table, &column, &opclass],
        ))
        .expect("create index");
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        // Past the 24-byte page header: `pd_lsn` and `pd_checksum`
        // differ between builds.
        let digest = Spi::get_one_with_args::<String>(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page($1,
                    b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(1,
                    pg_relation_size($1::REGCLASS) / 8192 - 1) AS b
            "#,
            &[index.as_str().into()],
        )
        .expect("digest query")
        .expect("digest not NULL");
        Spi::run(&format_sql("DROP INDEX %I", &[&index]))
            .expect("drop index");
        digest
    };

    for metric in ["l2", "cosine", "ip"] {
        let vector = format!("vector_{metric}_ops");
        let half = format!("halfvec_{metric}_ops");
        let full = pages("embedding", &vector, false, false);
        let held = pages("h", &half, false, false);
        let streamed = pages("h", &half, true, true);
        let filtered = pages("embedding", &vector, true, false);
        assert_eq!(held, full, "{metric}");
        assert_eq!(streamed, filtered, "{metric}");
    }
}

/// A sample of 32 dimensions or more is held as E3M4 bytes, so
/// where the column's own values (a `vector`'s `f32`s, a
/// `halfvec`'s FP16s) do not all fit, more rows a batch train in
/// as much memory, the same number for either column.
#[pg_test]
fn a_sample_that_does_not_fit_trains_on_more_rows_as_e3m4() {
    install_am_opclasses();
    let (rows, dim, lists) = (12_000, 64, 20);
    unit_table("halfvec_sample_src", dim, rows);
    run_fmt(
        r#"
            CREATE TABLE halfvec_sample AS SELECT embedding,
                embedding::HALFVEC(%L) AS h FROM halfvec_sample_src;

            SET cubelet.build_work_mem = '1MB';

            -- `emit_log_hook` sees only what passes it.
            SET log_min_messages = debug1;
        "#,
        &[&dim],
    );
    // 1 MB less the sort's eighth, 24 bytes a row of the draw
    // and the 20 centroids and their sums leaves 619,264 bytes,
    // 618,752 less the center and a row less it (2 x 64 x 4): a
    // row is 96 as E3M4, where a `vector`'s own is 284 and a
    // `halfvec`'s 156.
    let want = 6_445;
    for (column, opclass) in
        [("embedding", "vector_l2_ops"), ("h", "halfvec_l2_ops")]
    {
        let (_, reports) = capture_reports(|| {
            run_fmt(
                "CREATE INDEX halfvec_sample_idx ON halfvec_sample \
                 USING cubelet (%I %I) WITH (small_n_threshold = \
                 100, seed = 5, n_lists = %L)",
                &[&column, &opclass, &lists],
            )
        });
        run_sql("DROP INDEX halfvec_sample_idx");
        let said = format!(
            "k-means trained on {rows} rows in batches of {want}"
        );
        assert!(
            reports.iter().any(|r| r.message.contains(&said)),
            "{column} {opclass}, {want}: {reports:?}"
        );
    }
    run_sql(
        r#"
        RESET cubelet.build_work_mem;

        RESET log_min_messages
    "#,
    );
}
