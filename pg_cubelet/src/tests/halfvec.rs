// ---- halfvec columns: halfvec_{cosine,l2,ip}_ops ----

/// `f` under the settings that pick the path `nearest_by` scans
/// with: the index (`exact = false`) or a seqscan, reset after.
fn on_path<T>(
    exact: bool,
    f: impl FnOnce() -> T,
) -> T {
    Spi::run(&format!(
        "SET enable_seqscan = {0}; SET cubelet.am_enabled = {1}",
        if exact {
            "on"
        } else {
            "off"
        },
        if exact {
            "off"
        } else {
            "on"
        },
    ))
    .expect("set the path");
    let out = f();
    Spi::run("RESET enable_seqscan; RESET cubelet.am_enabled")
        .expect("reset the path");
    out
}

/// The query `nearest_by` runs.
fn nearest_sql(
    table: &str,
    column: &str,
    op: &str,
    of: i64,
    k: usize,
) -> String {
    format!(
        r#"
            SELECT id
            FROM {table}
            ORDER BY
                {column} {op} (
                    SELECT {column}
                    FROM {table}
                    WHERE id = {of}
                )
            LIMIT {k}
        "#
    )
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
                    &nearest_sql(table, column, op, of, k),
                    None,
                    &[],
                )
                .expect("nearest query")
                .map(|row| row.get::<i64>(1).unwrap().unwrap())
                .collect()
        })
    })
}

/// The `EXPLAIN` plan of the query `nearest_by` runs, on its path.
fn nearest_plan(
    table: &str,
    column: &str,
    op: &str,
    of: i64,
    k: usize,
    exact: bool,
) -> Vec<String> {
    on_path(exact, || {
        explain_lines(&nearest_sql(table, column, op, of, k))
    })
}

/// `id`, `embedding vector(dim)` and `h halfvec(dim)` holding the
/// same values, rounded to halves, plus a `tenant`. One `INSERT`: an
/// `UPDATE` would leave old versions a `CREATE INDEX` in the same
/// transaction still indexes.
fn halfvec_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    Spi::run(&format!(
        r#"
            CREATE TABLE {table}_src (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create source");
    bulk_insert_vectors(
        &format!("{table}_src"),
        &deterministic_clustered_vectors(5, n, dim, 12),
    );
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} AS
            SELECT
                id,
                embedding::HALFVEC::VECTOR({dim}) AS embedding,
                embedding::HALFVEC({dim}) AS h,
                id % 5 AS tenant
            FROM {table}_src
            ORDER BY id
        "#
    ))
    .expect("create table");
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
                &format!(
                    "SELECT '{literal}'::HALFVEC, \
                     '{literal}'::HALFVEC::VECTOR::REAL[]"
                ),
                None,
                &[],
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
                Spi::run(&format!(
                    "CREATE INDEX {table}_idx ON {table} USING \
                     cubelet ({column} {ty}_{metric}_ops{filter}) \
                     WITH (small_n_threshold = {threshold}, seed = \
                     9, rescore_multiplier = 10)"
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
                Spi::run(&format!("DROP INDEX {table}_idx"))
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

/// A row inserted into a halfvec index is found, and
/// `cubelet.create_index` picks the halfvec opclass.
#[pg_test]
fn a_halfvec_index_takes_inserts_and_create_index_picks_its_opclass()
{
    install_am_opclasses();
    let table = "halfvec_insert";
    halfvec_table(table, 16, 2_000);
    Spi::run(&format!(
        "SELECT cubelet.create_index('{table}', 'h', 'l2', \
         filter_column => 'tenant')"
    ))
    .expect("create_index");
    let def = Spi::get_one::<String>(&format!(
        "SELECT indexdef FROM pg_indexes WHERE tablename = '{table}' \
         AND indexdef LIKE '%cubelet%'"
    ))
    .expect("indexdef")
    .expect("an index");
    assert!(def.contains("halfvec_l2_ops"), "{def}");
    Spi::run(&format!(
        "INSERT INTO {table} (id, h, tenant) SELECT 100000, \
         ('[' || array_to_string(array_fill(7, ARRAY[16]), ',') || \
         ']')::HALFVEC, 1"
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
    let message = sql_error(&format!(
        "CREATE INDEX ON {table} USING cubelet (h vector_l2_ops)"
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
    let error = sql_error(&format!(
        "SELECT cubelet.create_index('{table}', 'h', 'l2')"
    ));
    assert_sql_error(&error, "42704", &["halfvec_l2_ops"]);
    assert_sql_hint(&error, "cubelet._install_opclasses()");
}

/// A build holds a halfvec column's rows as halves, in memory and
/// spilled, and loses nothing: past block 0 (which names the heap
/// column) its pages are a vector index's on the same values.
#[pg_test]
fn a_halfvec_build_holds_halves_and_writes_a_vector_builds_pages() {
    install_am_opclasses();
    let table = "halfvec_pages";
    let dim = 24;
    halfvec_table(table, dim, 3_000);
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    // `emit_log_hook` sees only what passes `log_min_messages`.
    Spi::run("SET log_min_messages = debug1")
        .expect("set log_min_messages");
    let index = format!("{table}_idx");
    let pages = |columns: &str, limit: Option<u64>| {
        crate::engine::build::TEST_BUDGET_LIMIT.set(limit);
        let (_, messages) = capture_level(pg_sys::DEBUG1, || {
            Spi::run(&format!(
                "CREATE INDEX {index} ON {table} USING cubelet \
                 ({columns}) WITH (small_n_threshold = 100, seed = 3)"
            ))
            .expect("create index");
        });
        crate::engine::build::TEST_BUDGET_LIMIT.set(None);
        // Past the 24-byte page header: `pd_lsn` and `pd_checksum`
        // differ between builds.
        let digest = Spi::get_one::<String>(&format!(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                    '{index}', b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(
                    1, pg_relation_size('{index}') / 8192 - 1
                ) AS b
            "#
        ))
        .expect("digest query")
        .expect("digest not NULL");
        Spi::run(&format!("DROP INDEX {index}")).expect("drop index");
        let spilled = messages
            .iter()
            .any(|m| m.contains("vectors to a temporary file"));
        (digest, spilled)
    };
    let half_row = crate::engine::build::held_bytes_per_row(dim, 2);
    for metric in ["l2", "cosine", "ip"] {
        let full =
            pages(&format!("embedding vector_{metric}_ops"), None);
        let held = pages(&format!("h halfvec_{metric}_ops"), None);
        let spilled = pages(
            &format!("h halfvec_{metric}_ops, tenant"),
            Some(500 * half_row),
        );
        let filtered = pages(
            &format!("embedding vector_{metric}_ops, tenant"),
            None,
        );
        assert_eq!(held, (full.0.clone(), false), "{metric}");
        assert_eq!(spilled, (filtered.0, true), "{metric}");
    }
    Spi::run("RESET log_min_messages")
        .expect("reset log_min_messages");
}

/// A `halfvec` build held in memory copies its k-means sample out,
/// and the copy counts against the budget.
#[pg_test]
fn a_halfvec_build_counts_its_k_means_sample() {
    install_am_opclasses();
    let table = "halfvec_sample";
    let dim = 24;
    let n = 3_000;
    halfvec_table(table, dim, n);
    // Fits the rows as halves, not the sample on top.
    let half_row = crate::engine::build::held_bytes_per_row(dim, 2);
    crate::engine::build::TEST_BUDGET_LIMIT
        .set(Some(n as u64 * half_row + 1_000));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (h halfvec_l2_ops) WITH (small_n_threshold = 100)"
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);
    let over: Vec<&str> = reports
        .iter()
        .map(|r| r.message.as_str())
        .filter(|m| m.contains("passed its memory budget"))
        .collect();
    assert_eq!(over.len(), 1, "{over:?}");
    assert!(
        over[0].contains(&format!(
            "copying its k-means sample of {n} of its {n} rows"
        )),
        "{over:?}"
    );
}

/// The copy is of halves: a budget with room for the rows and their
/// sample at 2 bytes a component is not passed.
#[pg_test]
fn a_halfvec_build_holds_its_k_means_sample_as_halves() {
    install_am_opclasses();
    let table = "halfvec_sample_halves";
    let dim = 24;
    let n = 3_000;
    halfvec_table(table, dim, n);
    let half_row = crate::engine::build::held_bytes_per_row(dim, 2);
    let sample = (n * dim * 2) as u64;
    crate::engine::build::TEST_BUDGET_LIMIT
        .set(Some(n as u64 * half_row + sample + 1_000));
    let (_, reports) = capture_reports(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (h halfvec_l2_ops) WITH (small_n_threshold = 100)"
        ))
        .expect("create index");
    });
    crate::engine::build::TEST_BUDGET_LIMIT.set(None);
    let over: Vec<&str> = reports
        .iter()
        .map(|r| r.message.as_str())
        .filter(|m| m.contains("passed its memory budget"))
        .collect();
    assert!(over.is_empty(), "{over:?}");
}
