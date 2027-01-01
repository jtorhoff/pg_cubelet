// ---- calibration_queries: calibrate on a table of real queries
// ----

fn table_owner(relid: pg_sys::Oid) -> pg_sys::Oid {
    Spi::get_one_with_args::<pg_sys::Oid>(
        r#"
            SELECT relowner
            FROM pg_catalog.pg_class
            WHERE
                oid = $1
        "#,
        &[relid.into()],
    )
    .expect("relowner")
    .expect("a table")
}

fn calq_spec(dim: usize) -> tk::MixtureSpec {
    tk::MixtureSpec {
        dim,
        components: 20,
        centre_norm: 1.0,
        offset_norm: 0.0,
        offset_components: 0,
        rank: 8,
        factor_std: (0.5f64 / 8.0).sqrt(),
        noise_norm: 0.6,
        scale_range: None,
    }
}

/// `(schema, table)` of `name`, `public` when unqualified: each
/// goes into `%I`.
fn calq_split(name: &str) -> (&str, &str) {
    name.split_once('.').unwrap_or(("public", name))
}

/// `name(id serial, embedding vector(dim))` holding `vectors`.
fn calq_queries_table(
    name: &str,
    dim: usize,
    vectors: &[Vec<f32>],
) {
    let (schema, table) = calq_split(name);
    run_fmt(
        r#"
            CREATE TABLE %I.%I (
                id SERIAL PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&schema, &table, &dim],
    );
    let insert = format_sql(
        r#"
            INSERT INTO %I.%I (embedding)
            SELECT v::VECTOR
            FROM UNNEST($1::TEXT[]) AS v
        "#,
        &[&schema, &table],
    );

    for chunk in vectors.chunks(250) {
        let values: Vec<String> =
            chunk.iter().map(|v| rq_literal(v)).collect();
        Spi::run_with_args(&insert, &[values.into()])
            .expect("load the queries");
    }
}

/// `table`: `n` clustered rows; `{table}_q`: `n_queries` queries
/// drawn like them.
fn calq_tables(
    table: &str,
    dim: usize,
    n: usize,
    n_queries: usize,
    seed: u64,
) -> tk::Mixture {
    let data = tk::mixture(&calq_spec(dim), n, n_queries, seed);
    rq_table(table, dim, "");
    rq_load(table, 1, &data.vectors, None);
    calq_queries_table(&format!("{table}_q"), dim, &data.queries);

    data
}

/// `CREATE INDEX` on `table` with `calibration_queries = queries`
/// (nothing when `None`).
fn calq_create_sql(
    index: &str,
    table: &str,
    queries: Option<&str>,
) -> String {
    let (schema, table) = calq_split(table);

    match queries {
        Some(q) => format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (embedding \
             vector_l2_ops) WITH (seed = 7, small_n_threshold = 100, \
             calibration_queries = %L)",
            &[&index, &schema, &table, &q],
        ),
        None => format_sql(
            "CREATE INDEX %I ON %I.%I USING cubelet (embedding \
             vector_l2_ops) WITH (seed = 7, small_n_threshold = 100)",
            &[&index, &schema, &table],
        ),
    }
}

fn calq_create(
    index: &str,
    table: &str,
    queries: Option<&str>,
) {
    Spi::run(&calq_create_sql(index, table, queries))
        .expect("create the index");
}

/// `(queries_source, queries_count)` of
/// `cubelet.index_calibration(index)`.
fn calq_source_of(index: &str) -> (Option<String>, i32) {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        queries_source,
                        queries_count
                    FROM cubelet.index_calibration($1::REGCLASS)
                "#,
                None,
                &[index.into()],
            )
            .expect("index_calibration")
            .next()
            .expect("one row");
        (
            row.get_by_name::<String, _>("queries_source").unwrap(),
            row.get_by_name::<i32, _>("queries_count")
                .unwrap()
                .unwrap(),
        )
    })
}

fn calq_is(
    index: &str,
    source: &str,
    count: i32,
) {
    assert_eq!(
        calq_source_of(index),
        (Some(source.to_string()), count),
        "{index}"
    );
}

#[pg_test]
fn native_calib_queries_are_drawn_from_the_named_table() {
    calq_tables("calq_basic", 16, 1_500, 300, 0xC0);
    calq_create("calq_basic_rows", "calq_basic", None);
    calq_is("calq_basic_rows", "rows", 0);
    let from_rows = calib_of("calq_basic_rows");
    assert_eq!(
        from_rows.calib_samples as usize,
        crate::engine::calibrate::sample_size(1_500)
    );

    let (_, notices) = capture_notices(|| {
        calq_create(
            "calq_basic_a",
            "calq_basic",
            Some("public.calq_basic_q"),
        );
    });
    let first = calib_of("calq_basic_a");
    assert_eq!(
        first.calib_samples, 200,
        "up to 200 of 300 queries: {first:?}"
    );
    assert_eq!(first.calib_reached, Some(true), "{first:?}");
    assert_eq!(first.target_recall, Some(0.95));
    calq_is("calq_basic_a", "table", 200);
    assert!(
        notices.iter().any(|m| m.contains("reached")
            && m.contains("on 200 queries of public.calq_basic_q")),
        "the NOTICE says what the pair was measured on: {notices:?}"
    );

    calq_create(
        "calq_basic_b",
        "calq_basic",
        Some("public.calq_basic_q"),
    );
    assert_eq!(
        calib_of("calq_basic_b"),
        first,
        "one seed, one table, one calibration"
    );
    Spi::run("REINDEX INDEX calq_basic_a").expect("reindex");
    assert_eq!(
        calib_of("calq_basic_a"),
        first,
        "a rebuild draws the same queries"
    );
    calq_is("calq_basic_a", "table", 200);

    let shifted: Vec<Vec<f32>> =
        tk::mixture(&calq_spec(16), 10, 300, 0xC0)
            .queries
            .iter()
            .map(|q| q.iter().map(|x| x + 0.75).collect())
            .collect();
    calq_queries_table("calq_basic_shifted", 16, &shifted);
    calq_create(
        "calq_basic_s",
        "calq_basic",
        Some("public.calq_basic_shifted"),
    );
    let moved = calib_of("calq_basic_s");
    assert_eq!(moved.calib_samples, 200, "{moved:?}");
    assert_ne!(
        (moved.calib_nprobe, moved.calib_recall),
        (first.calib_nprobe, first.calib_recall),
        "queries away from the rows are what the build measured: \
         {moved:?} vs {first:?}"
    );
    calq_queries_table(
        "calq_basic_few",
        16,
        &tk::mixture(&calq_spec(16), 10, 120, 0xC2).queries,
    );
    calq_create(
        "calq_basic_c",
        "calq_basic",
        Some("public.calq_basic_few"),
    );
    let few = calib_of("calq_basic_c");
    assert_eq!(
        few.calib_samples, 120,
        "all of a table below 200: {few:?}"
    );
    calq_is("calq_basic_c", "table", 120);
}

/// A build that streams the table calibrates on the named queries as
/// one that holds it does: the same pages.
#[pg_test]
fn native_calib_queries_calibrate_a_streamed_build_the_same() {
    calq_tables("calq_stream", 16, 1_500, 300, 0xC5);
    let mut built = Vec::new();
    for never_hold in [false, true] {
        crate::engine::build::TEST_NEVER_HOLD.set(never_hold);
        calq_create(
            "calq_stream_idx",
            "calq_stream",
            Some("public.calq_stream_q"),
        );
        crate::engine::build::TEST_NEVER_HOLD.set(false);
        calq_is("calq_stream_idx", "table", 200);
        assert_eq!(calib_of("calq_stream_idx").calib_samples, 200);
        built.push(index_digest("calq_stream_idx"));
        Spi::run("DROP INDEX calq_stream_idx").expect("drop");
    }
    assert_eq!(built[0], built[1]);
}

/// A build goes on reporting its progress once it has read the
/// queries, in a subtransaction whose rollback ends the report, as
/// does that of an EXCEPTION block in a view's function: a round
/// spares a running build's copy by it.
#[pg_test]
fn native_calib_queries_leave_the_builds_progress_report() {
    calq_tables("calq_progress", 16, 1_500, 300, 0xC6);
    run_sql(
        r#"
            CREATE FUNCTION calq_caught(v VECTOR) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $$
            BEGIN
                BEGIN
                    RAISE EXCEPTION 'caught';
                EXCEPTION
                    WHEN OTHERS THEN
                        NULL;
                END;
                RETURN v;
            END $$;

            CREATE VIEW calq_progress_v AS
            SELECT public.calq_caught(embedding)::VECTOR(16)
                AS embedding
            FROM calq_progress_q
        "#,
    );

    for queries in
        ["public.calq_progress_q", "public.calq_progress_v"]
    {
        crate::engine::build::TEST_PROGRESS.set(Some(Vec::new()));
        calq_create(
            "calq_progress_idx",
            "calq_progress",
            Some(queries),
        );
        let log = crate::engine::build::TEST_PROGRESS.take().unwrap();
        calq_is("calq_progress_idx", "table", 200);
        run_sql("DROP INDEX calq_progress_idx");
        let subphase = log
            .last()
            .expect("a report")
            .param(pg_sys::PROGRESS_CREATEIDX_SUBPHASE);
        assert_eq!(
            phase_name(subphase),
            "calibrating defaults",
            "{queries}"
        );
    }
}

/// The queries are read under a snapshot of their own, not the
/// statement's, which is as old as the build: those another session
/// committed since are read, and those it commits between the
/// table's checks and its lock.
#[pg_test]
fn native_calib_queries_committed_meanwhile_are_read() {
    use crate::engine::calibration_queries::{
        Draw, Purpose, TEST_BEFORE_LOCK, draw,
    };
    // Autocommitted by a session of its own, which has no `vector`
    // type: this transaction made it. Only read here, the conninfo
    // looked up once, before the draw: after a statement that may
    // write, each takes a snapshot of its own.
    fn elsewhere(sql: &str) {
        static HERE: std::sync::OnceLock<String> =
            std::sync::OnceLock::new();
        let here = HERE.get_or_init(dblink_conninfo).as_str();
        crate::spi::read_one::<String>(
            "SELECT dblink_exec($1, $2)",
            &[here.into(), sql.into()],
        )
        .expect("dblink_exec");
    }
    fn more_queries() {
        elsewhere(
            r#"
                INSERT INTO calq_late_q
                SELECT (
                    SELECT ARRAY_AGG(sin(g * 0.37 + i * 1.3)::REAL)
                    FROM GENERATE_SERIES(1, 16) AS i
                )
                FROM GENERATE_SERIES(61, 120) AS g
            "#,
        );
    }
    rq_table("calq_late", 16, "");
    let heap =
        pgrx::PgRelation::open_with_name_and_share_lock("calq_late")
            .expect("heap");
    let owner = table_owner(heap.oid());
    elsewhere("DROP TABLE IF EXISTS calq_late_q");
    elsewhere(
        r#"
            CREATE TABLE calq_late_q AS
            SELECT (
                SELECT ARRAY_AGG(sin(g * 0.37 + i * 1.3)::REAL)
                FROM GENERATE_SERIES(1, 16) AS i
            ) AS embedding
            FROM GENERATE_SERIES(1, 60) AS g
        "#,
    );

    TEST_BEFORE_LOCK.set(Some(more_queries));
    // Rolled back for the view's lock on the table, which would
    // keep the other session from dropping it.
    let drawn = crate::guard::rolled_back_caught(
        std::panic::AssertUnwindSafe(|| {
            run_sql(
                r#"
                    CREATE VIEW calq_late_v AS
                    SELECT embedding::VECTOR(16) AS embedding
                    FROM calq_late_q
                "#,
            );

            draw(
                Some("public.calq_late_v"),
                heap.oid(),
                owner,
                2,
                16,
                7,
                200,
                Purpose::Create,
            )
        }),
    );
    TEST_BEFORE_LOCK.set(None);
    elsewhere("DROP TABLE calq_late_q");

    let Ok(Draw::Drawn(drawn)) = drawn else {
        panic!("expected the view's queries");
    };
    assert_eq!(drawn.vectors().len(), 120);
}

/// A view that locks the rows it reads is refused: the queries are
/// only read, as a standby must.
#[pg_test]
fn native_calib_queries_refuse_a_view_that_locks_rows() {
    calq_tables("calq_locking", 16, 1_500, 120, 0xC7);
    run_sql(
        r#"
            CREATE VIEW calq_locking_v AS
            SELECT embedding
            FROM calq_locking_q
            FOR SHARE
        "#,
    );

    let error = error_of(|| {
        calq_create(
            "calq_locking_idx",
            "calq_locking",
            Some("public.calq_locking_v"),
        );
    });

    assert_sql_error(
        &error,
        "0A000",
        &["calibration_queries", "FOR SHARE"],
    );
}

#[pg_test]
fn native_calib_queries_name_forms_and_the_default_column() {
    let data = calq_tables("calq_forms", 16, 1_200, 120, 0xC1);
    let default_form = "public.calq_forms_q";
    calq_create("calq_forms_a", "calq_forms", Some(default_form));
    let want = calib_of("calq_forms_a");
    calq_is("calq_forms_a", "table", 120);
    for (n, form) in [
        "public.calq_forms_q(embedding)",
        " Public . Calq_Forms_Q ( Embedding ) ",
        "\"public\".\"calq_forms_q\"(\"embedding\")",
    ]
    .into_iter()
    .enumerate()
    {
        let index = format!("calq_forms_f{n}");
        calq_create(&index, "calq_forms", Some(form));
        assert_eq!(calib_of(&index), want, "{form:?}");
    }
    Spi::run(
        "CREATE INDEX calq_forms_bare ON calq_forms USING cubelet \
         (embedding vector_l2_ops) WITH (seed = 7, small_n_threshold \
         = 100, calibration_queries = public.calq_forms_q)",
    )
    .expect("an unquoted name is accepted");
    assert_eq!(calib_of("calq_forms_bare"), want);

    Spi::run(
        r#"
            CREATE TABLE "Calq Mixed" (
                "Id" SERIAL PRIMARY KEY,
                "Emb" VECTOR(16)
            )
        "#,
    )
    .expect("create a mixed-case table");
    let values: Vec<String> =
        data.queries.iter().map(|v| rq_literal(v)).collect();
    Spi::run_with_args(
        r#"
            INSERT INTO "Calq Mixed" ("Emb")
            SELECT v::VECTOR
            FROM UNNEST($1::TEXT[]) AS v
        "#,
        &[values.into()],
    )
    .expect("load");
    calq_create(
        "calq_forms_quoted",
        "calq_forms",
        Some("public.\"Calq Mixed\"(\"Emb\")"),
    );
    assert_eq!(
        calib_of("calq_forms_quoted"),
        want,
        "the same queries"
    );

    Spi::run(
        r#"
            CREATE TABLE calq_two (
                id SERIAL PRIMARY KEY,
                a VECTOR(16),
                b VECTOR(16),
                c VECTOR(8)
            )
        "#,
    )
    .expect("create a table with two matching columns");
    let (full, short): (Vec<String>, Vec<String>) = data
        .queries
        .iter()
        .map(|v| (rq_literal(v), rq_literal(&v[..8])))
        .unzip();
    Spi::run_with_args(
        r#"
            INSERT INTO calq_two (a, b, c)
            SELECT
                x::VECTOR,
                x::VECTOR,
                y::VECTOR
            FROM UNNEST($1::TEXT[], $2::TEXT[]) AS u(x, y)
        "#,
        &[full.into(), short.into()],
    )
    .expect("load");
    let error = sql_error(&calq_create_sql(
        "calq_forms_ambiguous",
        "calq_forms",
        Some("public.calq_two"),
    ));
    assert_sql_error(
        &error,
        "42702",
        &["2 vector(16) columns (a, b)"],
    );
    assert_sql_hint(&error, "public.calq_two(column)");
    calq_create(
        "calq_forms_b",
        "calq_forms",
        Some("public.calq_two(b)"),
    );
    assert_eq!(calib_of("calq_forms_b"), want);
    let error = sql_error(&calq_create_sql(
        "calq_forms_c",
        "calq_forms",
        Some("public.calq_two(c)"),
    ));
    assert_sql_error(&error, "42804", &["vector(8)", "vector(16)"]);
}

fn calq_name(
    schema: &str,
    table: &str,
    column: Option<&str>,
) -> crate::engine::calibration_queries::Spec {
    crate::engine::calibration_queries::Spec {
        schema: schema.into(),
        table: table.into(),
        column: column.map(Into::into),
    }
}

#[pg_test]
fn native_calib_queries_a_name_is_schema_dot_table_and_a_column() {
    use crate::engine::calibration_queries::parse_spec;

    for (raw, want) in [
        ("public.queries", calq_name("public", "queries", None)),
        (
            "public.queries(embedding)",
            calq_name("public", "queries", Some("embedding")),
        ),
        (
            "  public . queries ( embedding )  ",
            calq_name("public", "queries", Some("embedding")),
        ),
        (
            "Public.Real_Queries(Emb1)",
            calq_name("public", "real_queries", Some("emb1")),
        ),
        ("app.q_1$x", calq_name("app", "q_1$x", None)),
        (
            "\"My Schema\".\"Q \"\"x\"\"\"(\"Emb\")",
            calq_name("My Schema", "Q \"x\"", Some("Emb")),
        ),
        ("\"a.b\".\"c(d)\"", calq_name("a.b", "c(d)", None)),
        ("s.t(\"A B\")", calq_name("s", "t", Some("A B"))),
        ("s.t(\")\")", calq_name("s", "t", Some(")"))),
        // Postgres's rules: a non-ASCII character is a letter
        // (U+00A0 too, which is no blank), left as it is.
        ("\u{c4}pp.Q\u{c4}", calq_name("\u{c4}pp", "q\u{c4}", None)),
        (
            "public\u{a0}.queries",
            calq_name("public\u{a0}", "queries", None),
        ),
        // The value's ends are trimmed, as the stored option is.
        (
            "\u{a0}public.queries\u{a0}",
            calq_name("public", "queries", None),
        ),
        (
            "public.\tqueries\n(\temb\r\n)",
            calq_name("public", "queries", Some("emb")),
        ),
        ("\"a(b\".\"c\"(d)", calq_name("a(b", "c", Some("d"))),
        ("s.\"x\"\"\"(a)", calq_name("s", "x\"", Some("a"))),
    ] {
        assert_eq!(parse_spec(raw), Ok(want), "{raw:?}");
    }
    // Not truncated to NAMEDATALEN - 1, as before.
    let long = "q".repeat(70);
    assert_eq!(
        parse_spec(&format!("public.{long}({long})")),
        Ok(calq_name("public", &long, Some(&long))),
    );
}

#[pg_test]
fn native_calib_queries_any_other_name_is_refused_with_its_shape() {
    use crate::engine::calibration_queries::parse_spec;

    for raw in [
        "",
        "   ",
        "queries",
        "queries(embedding)",
        "a.b.c",
        "public.",
        ".queries",
        "public.queries(",
        "public.queries()",
        "public.queries(a, b)",
        "public.queries(a)(b)",
        "public.queries(a(b))",
        "public.queries\"(a)",
        "public.queries(a.b)",
        "public.queries) ",
        "public.queries embedding",
        "public.\"queries",
        "public.\"queries(a)",
        "public.\"\"",
        "public.q-1",
        "public.1q",
        "public.$q",
        "public.q;drop table t",
    ] {
        let error = parse_spec(raw).expect_err(raw);
        assert!(error.contains("schema.table"), "{raw:?}: {error}");
    }
}

#[pg_test]
fn native_calib_queries_are_refused_at_create_index_with_a_plain_message()
 {
    let data = calq_tables("calq_err", 16, 1_000, 80, 0xC3);
    let refused = |queries: &str, sqlstate: &str, parts: &[&str]| {
        let error = sql_error(&calq_create_sql(
            "calq_err_idx",
            "calq_err",
            Some(queries),
        ));
        assert_sql_error(&error, sqlstate, parts);
        assert!(
            error
                .message
                .starts_with("pg_cubelet: calibration_queries"),
            "{error:?}"
        );
    };
    refused(
        "public.calq_nope",
        "42P01",
        &["table public.calq_nope does not exist"],
    );
    refused("nosuch.calq_err_q", "42P01", &["does not exist"]);
    refused(
        "public.calq_err_q(nope)",
        "42703",
        &["has no column nope"],
    );
    refused("calq_err_q", "22023", &["must be schema.table"]);
    refused(
        "public.calq_err_q(a,b)",
        "22023",
        &["must be schema.table"],
    );
    refused(
        "public.calq_err_q_pkey",
        "42809",
        &["is not a table or view"],
    );

    Spi::run(
        r#"
            CREATE TABLE calq_err_text (
                id SERIAL PRIMARY KEY,
                body TEXT
            )
        "#,
    )
    .expect("table");
    refused("public.calq_err_text", "42703", &["no vector column"]);
    refused(
        "public.calq_err_text(body)",
        "42804",
        &["has type text, not vector(16)"],
    );
    Spi::run(
        r#"
            CREATE TABLE calq_err_arr (
                id SERIAL PRIMARY KEY,
                embedding REAL[]
            )
        "#,
    )
    .expect("table");
    refused("public.calq_err_arr", "42703", &["no vector column"]);

    Spi::run(
        r#"
            CREATE TABLE calq_err_dim (
                id SERIAL PRIMARY KEY,
                embedding VECTOR(8)
            )
        "#,
    )
    .expect("table");
    refused(
        "public.calq_err_dim",
        "42804",
        &["no vector(16) column", "embedding vector(8)"],
    );
    refused(
        "public.calq_err_dim(embedding)",
        "42804",
        &["is vector(8)", "indexed column is vector(16)"],
    );

    calq_queries_table("calq_err_few", 16, &data.queries[..30]);
    refused(
        "public.calq_err_few",
        "22023",
        &["30 distinct queries", "at least 50"],
    );
    Spi::run(
        r#"
            CREATE TABLE calq_err_empty (
                embedding VECTOR(16)
            )
        "#,
    )
    .expect("table");
    refused(
        "public.calq_err_empty",
        "22023",
        &["0 distinct queries"],
    );
    Spi::run(
        r#"
            CREATE TABLE calq_err_nulls (
                embedding VECTOR(16)
            )
        "#,
    )
    .expect("table");
    Spi::run(
        r#"
            INSERT INTO calq_err_nulls
            SELECT NULL
            FROM GENERATE_SERIES(1, 90)
        "#,
    )
    .expect("rows of NULL");
    refused(
        "public.calq_err_nulls",
        "22023",
        &["0 distinct queries"],
    );

    Spi::run(
        r#"
            CREATE TABLE calq_err_mixed (
                embedding VECTOR
            )
        "#,
    )
    .expect("table");
    let rows: Vec<String> =
        data.queries[..60].iter().map(|v| rq_literal(v)).collect();
    Spi::run_with_args(
        r#"
            INSERT INTO calq_err_mixed
            SELECT v::VECTOR
            FROM UNNEST($1::TEXT[]) AS v
        "#,
        &[rows.into()],
    )
    .expect("load");
    Spi::run_with_args(
        r#"
            INSERT INTO calq_err_mixed
            VALUES
                ($1::VECTOR)
        "#,
        &[rq_literal(&data.queries[0][..8]).into()],
    )
    .expect("one query of another dimension");
    refused(
        "public.calq_err_mixed(embedding)",
        "42804",
        &["has 8 dimensions", "index has 16"],
    );
    refused(
        "public.calq_err_mixed",
        "42804",
        &["no vector(16) column"],
    );

    Spi::run(
        r#"
            CREATE VIEW calq_err_view AS
            SELECT embedding
            FROM calq_err_q
            WHERE
                id > 10
        "#,
    )
    .expect("view");
    calq_create(
        "calq_err_ok",
        "calq_err",
        Some("public.calq_err_view"),
    );
    calq_is("calq_err_ok", "table", 70);

    let rows = calib_of("calq_err_ok");
    assert_eq!(rows.calib_samples, 70, "{rows:?}");

    refused(
        "public.calq_err(embedding)",
        "22023",
        &["is the indexed table itself"],
    );
    calq_queries_table("calq_err_big", 16, &data.queries[..60]);
    Spi::run(
        r#"
            UPDATE pg_class
            SET
                reltuples = 250000
            WHERE
                oid = 'public.calq_err_big'::REGCLASS
        "#,
    )
    .expect("pretend the table is large");
    refused("public.calq_err_big", "22023", &["about 250000 rows"]);
    Spi::run(
        r#"
            CREATE TABLE calq_err_fresh (
                embedding VECTOR(16)
            )
        "#,
    )
    .expect("table");
    Spi::run(
        r#"
            INSERT INTO calq_err_fresh
            SELECT pg_catalog.array_fill(i::REAL, ARRAY[16])::VECTOR
            FROM GENERATE_SERIES(1, 100001) AS i
        "#,
    )
    .expect("load past the cap");
    assert_eq!(
        Spi::get_one::<f32>(
            r#"
                SELECT reltuples
                FROM pg_class
                WHERE
                    oid = 'public.calq_err_fresh'::REGCLASS
            "#
        ),
        Ok(Some(-1.0)),
        "premise: a table never vacuumed or analyzed has no estimate"
    );
    refused(
        "public.calq_err_fresh",
        "22023",
        &["more than 100000 rows"],
    );
    // A stale estimate (10 rows at the last ANALYZE, a load
    // since) does not pass the cap.
    Spi::run(
        r#"
            CREATE TABLE calq_err_stale (
                embedding VECTOR(16)
            )
        "#,
    )
    .expect("table");
    Spi::run(
        r#"
            INSERT INTO calq_err_stale
            SELECT pg_catalog.array_fill(i::REAL, ARRAY[16])::VECTOR
            FROM GENERATE_SERIES(1, 10) AS i
        "#,
    )
    .expect("a few rows");
    Spi::run("ANALYZE calq_err_stale").expect("analyze");
    Spi::run(
        r#"
            INSERT INTO calq_err_stale
            SELECT pg_catalog.array_fill(i::REAL, ARRAY[16])::VECTOR
            FROM GENERATE_SERIES(11, 100001) AS i
        "#,
    )
    .expect("load past the cap");
    assert_eq!(
        Spi::get_one::<f32>(
            r#"
                SELECT reltuples
                FROM pg_class
                WHERE
                    oid = 'public.calq_err_stale'::REGCLASS
            "#
        ),
        Ok(Some(10.0)),
        "premise: the estimate is stale"
    );
    refused(
        "public.calq_err_stale",
        "22023",
        &["more than 100000 rows"],
    );

    // A foreign table is refused before anything is read from it.
    Spi::run("CREATE FOREIGN DATA WRAPPER calq_err_fdw")
        .expect("a wrapper with no handler");
    Spi::run(
        "CREATE SERVER calq_err_srv FOREIGN DATA WRAPPER \
         calq_err_fdw",
    )
    .expect("server");
    Spi::run(
        r#"
            CREATE FOREIGN TABLE calq_err_foreign (
                embedding VECTOR(16)
            )
            SERVER calq_err_srv
        "#,
    )
    .expect("foreign table");
    refused(
        "public.calq_err_foreign",
        "42809",
        &["is a foreign table"],
    );

    // ALTER INDEX ... SET checks the shape only: the table is
    // read at the next rebuild.
    let error = sql_error(
        "ALTER INDEX calq_err_ok SET (calibration_queries = \
         'queries')",
    );
    assert_sql_error(&error, "22023", &["must be schema.table"]);
    Spi::run(
        "ALTER INDEX calq_err_ok SET (calibration_queries = \
         'public.not_yet')",
    )
    .expect("a name that does not exist yet is accepted");
}

#[pg_test]
fn native_calib_queries_a_rebuild_falls_back_to_rows_with_a_warning()
{
    calq_tables("calq_fb", 16, 1_200, 100, 0xC4);
    let queries = tk::mixture(&calq_spec(16), 10, 100, 0xC4).queries;
    calq_create("calq_fb_idx", "calq_fb", Some("public.calq_fb_q"));
    calq_is("calq_fb_idx", "table", 100);
    let rows_samples =
        crate::engine::calibrate::sample_size(1_200) as i32;
    let reindexed = |why: &str, want_warning: &str| {
        let (_, warnings) = capture_warnings(|| {
            Spi::run("REINDEX INDEX calq_fb_idx")
                .expect("a REINDEX never fails for this");
        });
        assert!(
            warnings.iter().any(|w| w
                .contains("calibrating on table rows instead")
                && w.contains(want_warning)),
            "{why}: {warnings:?}"
        );
        calq_is("calq_fb_idx", "fallback", 0);
        assert_eq!(
            calib_of("calq_fb_idx").calib_samples,
            rows_samples,
            "{why}"
        );
        let q = rq_literal(&queries[0]);
        let found = rq_via_index(
            "calq_fb",
            RQ_L2,
            "",
            std::slice::from_ref(&q),
            10,
        );
        assert_eq!(found[0].len(), 10, "{why}: the index answers");
    };

    Spi::run("DROP TABLE calq_fb_q").expect("drop");
    reindexed("dropped", "does not exist");
    calq_queries_table("calq_fb_q", 16, &queries);
    Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
    calq_is("calq_fb_idx", "table", 100);

    Spi::run("ALTER TABLE calq_fb_q RENAME TO calq_fb_gone")
        .expect("rename");
    reindexed("renamed", "does not exist");
    Spi::run("ALTER TABLE calq_fb_gone RENAME TO calq_fb_q")
        .expect("rename back");

    Spi::run("CREATE TABLE calq_fb_side AS SELECT * FROM calq_fb_q")
        .expect("copy");
    Spi::run("DELETE FROM calq_fb_q").expect("empty");
    reindexed("emptied", "0 distinct queries");
    Spi::run(
        r#"
            INSERT INTO calq_fb_q (embedding)
            SELECT embedding
            FROM calq_fb_side
            LIMIT 20
        "#,
    )
    .expect("too few");
    reindexed("too few", "20 distinct queries");
    Spi::run("DELETE FROM calq_fb_q").expect("empty again");
    Spi::run(
        r#"
            INSERT INTO calq_fb_q (embedding)
            SELECT embedding
            FROM calq_fb_side
        "#,
    )
    .expect("restored");
    Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
    calq_is("calq_fb_idx", "table", 100);

    // CLUSTER rebuilds the index the same way, and the same rule
    // holds.
    Spi::run("DROP TABLE calq_fb_q").expect("drop");
    let (_, warnings) = capture_warnings(|| {
        Spi::run("CLUSTER calq_fb USING calq_fb_pkey")
            .expect("CLUSTER never fails for this");
    });
    assert!(
        warnings.iter().any(|w| w.contains("does not exist")),
        "{warnings:?}"
    );
    calq_is("calq_fb_idx", "fallback", 0);
    calq_queries_table("calq_fb_q", 16, &queries);
    Spi::run("REINDEX INDEX calq_fb_idx").expect("reindex");
    calq_is("calq_fb_idx", "table", 100);
    Spi::run("DROP TABLE calq_fb_q").expect("drop");
    let (_, warnings) = capture_warnings(|| {
        Spi::run("REINDEX TABLE calq_fb")
            .expect("REINDEX TABLE never fails for this");
    });
    assert!(
        warnings.iter().any(|w| w.contains("does not exist")),
        "{warnings:?}"
    );
    calq_is("calq_fb_idx", "fallback", 0);

    // The same statements at CREATE INDEX are errors: nothing to
    // fall back from.
    let error = sql_error(&calq_create_sql(
        "calq_fb_new",
        "calq_fb",
        Some("public.calq_fb_q"),
    ));
    assert_sql_error(&error, "42P01", &["does not exist"]);

    // An error raised while reading (a view's function) reaches
    // the rebuild's runner as its SQLSTATE only: the text
    // is the owner's, and goes to the server log.
    calq_queries_table("calq_fb_q", 16, &queries);
    Spi::run(
        r#"
            CREATE FUNCTION calq_fb_boom(v vector) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $$
            BEGIN RAISE EXCEPTION 'SECRET-TEXT-FROM-VIEW'; END
            $$
        "#,
    )
    .expect("function");
    Spi::run(
        r#"
            CREATE VIEW calq_fb_view AS
            SELECT calq_fb_boom(embedding)::VECTOR(16) AS embedding
            FROM calq_fb_q
        "#,
    )
    .expect("view");
    Spi::run(
        "ALTER INDEX calq_fb_idx SET (calibration_queries = \
         'public.calq_fb_view')",
    )
    .expect("set");
    let (_, reports) = capture_reports(|| {
        Spi::run("REINDEX INDEX calq_fb_idx")
            .expect("a REINDEX never fails for this");
    });
    let report = reports
        .iter()
        .find(|r| {
            r.elevel == pg_sys::WARNING as i32
                && r.message
                    .contains("calibrating on table rows instead")
        })
        .unwrap_or_else(|| panic!("{reports:?}"));
    let warning = &report.message;
    assert!(
        warning.contains("SQLSTATE P0001")
            && !warning.contains("SECRET-TEXT"),
        "{warning}"
    );
    assert!(
        report.hint.contains("RESET (calibration_queries)"),
        "{report:?}"
    );
    calq_is("calq_fb_idx", "fallback", 0);
    let error = sql_error(&calq_create_sql(
        "calq_fb_new",
        "calq_fb",
        Some("public.calq_fb_view"),
    ));
    assert_sql_error(&error, "P0001", &["SECRET-TEXT-FROM-VIEW"]);
    assert_sql_hint(&error, "Fix the table by that message");

    // An interruption (here a deadlock) is not about the table:
    // raised as caught, without the hint, at a rebuild too.
    Spi::run(
        r#"
            CREATE FUNCTION calq_fb_deadlock(v vector) RETURNS VECTOR
                LANGUAGE plpgsql
                AS $$
            BEGIN RAISE EXCEPTION 'calq deadlock' USING ERRCODE =
                '40P01', DETAIL = 'calq lock detail'; END
            $$
        "#,
    )
    .expect("function");
    Spi::run(
        r#"
            CREATE VIEW calq_fb_dl_view AS
            SELECT calq_fb_deadlock(embedding)::VECTOR(16) AS
                embedding
            FROM calq_fb_q
        "#,
    )
    .expect("view");
    let interrupted = |error: SqlError| {
        assert_sql_error(&error, "40P01", &["calq deadlock"]);
        assert_eq!(
            error.detail.as_deref(),
            Some("calq lock detail"),
            "{error:?}"
        );
        assert!(
            !error.message.contains("calibration_queries")
                && error.hint.is_none(),
            "{error:?}"
        );
    };
    interrupted(sql_error(&calq_create_sql(
        "calq_fb_new",
        "calq_fb",
        Some("public.calq_fb_dl_view"),
    )));
    Spi::run(
        "ALTER INDEX calq_fb_idx SET (calibration_queries = \
         'public.calq_fb_dl_view')",
    )
    .expect("set");
    interrupted(sql_error("REINDEX INDEX calq_fb_idx"));

    // A view that raises `code` while it is read.
    let raising_view = |view: &str, code: &str| {
        run_fmt(
            r#"
                CREATE FUNCTION %I(v vector) RETURNS VECTOR
                    LANGUAGE plpgsql
                    AS $$
                BEGIN RAISE EXCEPTION %L USING ERRCODE =
                    %L; END
                $$
            "#,
            &[&format!("{view}_f"), &format!("calq {code}"), &code],
        );
        run_fmt(
            r#"
                CREATE VIEW %I AS
                SELECT %I(embedding)::VECTOR(16) AS embedding
                FROM calq_fb_q
            "#,
            &[&view, &format!("{view}_f")],
        );
    };

    // A cancelled statement is an interruption too.
    raising_view("calq_fb_cancel", "57014");
    let error = sql_error(&calq_create_sql(
        "calq_fb_new",
        "calq_fb",
        Some("public.calq_fb_cancel"),
    ));
    assert_sql_error(&error, "57014", &["calq 57014"]);
    assert!(error.hint.is_none(), "{error:?}");

    // A lock the read could not get is about the table: a rebuild
    // falls back, CREATE INDEX refuses with the hint.
    raising_view("calq_fb_locked", "55P03");
    Spi::run(
        "ALTER INDEX calq_fb_idx SET (calibration_queries = \
         'public.calq_fb_locked')",
    )
    .expect("set");
    let (_, warnings) = capture_warnings(|| {
        Spi::run("REINDEX INDEX calq_fb_idx")
            .expect("a busy table falls back");
    });
    assert!(
        warnings.iter().any(|w| w.contains("SQLSTATE 55P03")
            && w.contains("calibrating on table rows instead")),
        "{warnings:?}"
    );
    calq_is("calq_fb_idx", "fallback", 0);
    let error = sql_error(&calq_create_sql(
        "calq_fb_new",
        "calq_fb",
        Some("public.calq_fb_locked"),
    ));
    assert_sql_error(&error, "55P03", &["calq 55P03"]);
    assert_sql_hint(&error, "Fix the table by that message");
}

#[pg_test]
fn native_calib_queries_source_columns_alter_index_and_flat_or_tiny_tables()
 {
    calq_tables("calq_alt", 16, 1_200, 100, 0xC5);
    calq_create("calq_alt_idx", "calq_alt", None);
    calq_is("calq_alt_idx", "rows", 0);

    Spi::run(
        "ALTER INDEX calq_alt_idx SET (calibration_queries = \
         'public.calq_alt_q')",
    )
    .expect("set");
    calq_is("calq_alt_idx", "rows", 0);
    let options = Spi::get_one::<String>(
        r#"
            SELECT array_to_string(reloptions, ',')
            FROM pg_class
            WHERE
                relname = 'calq_alt_idx'
        "#,
    )
    .expect("reloptions")
    .expect("not NULL");
    assert!(
        options.contains("calibration_queries=public.calq_alt_q"),
        "{options}"
    );
    Spi::run("REINDEX INDEX calq_alt_idx")
        .expect("reindex applies it");
    calq_is("calq_alt_idx", "table", 100);

    Spi::run("ALTER INDEX calq_alt_idx RESET (calibration_queries)")
        .expect("reset");
    calq_is("calq_alt_idx", "table", 100);
    Spi::run("REINDEX INDEX calq_alt_idx").expect("reindex");
    calq_is("calq_alt_idx", "rows", 0);

    let (_, notices) = capture_notices(|| {
        let sql = "CREATE INDEX calq_alt_flat ON calq_alt USING \
                   cubelet (embedding vector_l2_ops) WITH (seed = 7, \
                   small_n_threshold = 2000, calibration_queries = \
                   'public.calq_alt_q')";
        Spi::run(sql).expect("a flat index");
    });
    assert!(
        notices
            .iter()
            .any(|m| m.contains("calibration_queries is not used")
                && m.contains("flat")),
        "{notices:?}"
    );
    assert_eq!(calq_source_of("calq_alt_flat"), (None, 0));

    // Flat because every row is dead, not for being few.
    calq_tables("calq_dead", 16, 400, 100, 0xC7);
    Spi::run("DELETE FROM calq_dead").expect("delete");
    let (_, notices) = capture_notices(|| {
        calq_create(
            "calq_dead_idx",
            "calq_dead",
            Some("public.calq_dead_q"),
        );
    });
    assert!(
        notices.iter().any(|m| m
            .contains("flat (none of the table's 400 rows is live)")),
        "{notices:?}"
    );

    calq_tables("calq_tiny", 16, 400, 100, 0xC6);
    let (_, notices) = capture_notices(|| {
        calq_create(
            "calq_tiny_idx",
            "calq_tiny",
            Some("public.calq_tiny_q"),
        );
    });
    assert!(
        notices
            .iter()
            .any(|m| m.contains("calibration_queries is not used")
                && m.contains("at least 500")),
        "{notices:?}"
    );
    assert_eq!(calq_source_of("calq_tiny_idx"), (None, 0));

    // A rebuild of an index that is not calibrated reads nothing
    // and says nothing, whatever has become of the table.
    // (TRUNCATE is not tried: a table created in this transaction
    // has its indexes rebuilt in place by plain
    // `index_build`, which does not mark a rebuild.)
    Spi::run("DROP TABLE calq_tiny_q").expect("drop");

    for statement in
        ["REINDEX INDEX calq_tiny_idx", "REINDEX TABLE calq_tiny"]
    {
        let (_, warnings) = capture_warnings(|| {
            Spi::run(statement).expect("the rebuild");
        });
        assert!(warnings.is_empty(), "{statement}: {warnings:?}");
        let (_, notices) = capture_notices(|| {
            Spi::run(statement).expect("the rebuild");
        });
        assert!(
            notices
                .iter()
                .all(|m| !m.contains("calibration_queries")),
            "{statement}: {notices:?}"
        );
    }
}

#[pg_test]
fn native_calib_queries_reloption_survives_the_ddl_dump_emits() {
    calq_tables("calq_dump", 16, 1_200, 100, 0xC7);
    calq_create(
        "calq_dump_idx",
        "calq_dump",
        Some("public.calq_dump_q(embedding)"),
    );
    let definition = Spi::get_one::<String>(
        "SELECT pg_get_indexdef('calq_dump_idx'::REGCLASS)",
    )
    .expect("indexdef")
    .expect("not NULL");
    assert!(
        definition.contains(
            "calibration_queries='public.calq_dump_q(embedding)'"
        ),
        "{definition}"
    );
    let want = calib_of("calq_dump_idx");
    Spi::run("DROP INDEX calq_dump_idx").expect("drop");
    Spi::run(&definition)
        .expect("the dumped definition restores the index");
    assert_eq!(
        calib_of("calq_dump_idx"),
        want,
        "rebuilt from the same table"
    );
    calq_is("calq_dump_idx", "table", 100);
}

/// A build reads the queries table as the owner of the indexed
/// table, whoever runs it.
#[pg_test]
fn native_calib_queries_are_read_as_the_table_owner_and_never_as_the_session()
 {
    install_am_opclasses();
    let owner = "calq_owner";
    run_fmt("CREATE ROLE %I", &[&owner]);
    run_fmt("CREATE SCHEMA calq_own AUTHORIZATION %I", &[&owner]);
    let data = tk::mixture(&calq_spec(8), 700, 100, 0xC8);
    rq_table("calq_own.t", 8, "");
    rq_load("calq_own.t", 1, &data.vectors, None);
    run_fmt("ALTER TABLE calq_own.t OWNER TO %I", &[&owner]);
    calq_queries_table("public.calq_acl_q", 8, &data.queries);
    let create = || {
        calq_create_sql(
            "t_idx",
            "calq_own.t",
            Some("public.calq_acl_q"),
        )
    };

    // 1. The owner has no SELECT on the queries table: CREATE INDEX
    //    is a permission error.
    run_fmt("SET ROLE %I", &[&owner]);
    let error = sql_error(&create());
    Spi::run("RESET ROLE").expect("back");
    assert_sql_error(
        &error,
        "42501",
        &[
            "permission denied for table public.calq_acl_q:",
            "calq_owner",
        ],
    );
    assert_sql_hint(
        &error,
        "GRANT SELECT ON public.calq_acl_q TO calq_owner",
    );

    // 2. SELECT on the one column is enough.
    run_fmt(
        "GRANT SELECT (embedding) ON public.calq_acl_q TO %I",
        &[&owner],
    );
    run_fmt("SET ROLE %I", &[&owner]);
    Spi::run(&create()).expect("the owner reads the column");
    Spi::run("RESET ROLE").expect("back");
    calq_is("calq_own.t_idx", "table", 100);

    // 3. A superuser's REINDEX runs as the owner, who has lost the
    //    privilege: a WARNING and rows.
    run_fmt(
        "REVOKE SELECT (embedding) ON public.calq_acl_q FROM %I",
        &[&owner],
    );
    let (_, warnings) = capture_warnings(|| {
        Spi::run("REINDEX INDEX calq_own.t_idx")
            .expect("the REINDEX does not fail");
    });
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("permission denied for table")
                && w.contains("calibrating on table rows instead")),
        "{warnings:?}"
    );
    calq_is("calq_own.t_idx", "fallback", 0);

    // 4. And through the maintenance worker's round, which switches
    //    to the owner itself.
    run_fmt("GRANT SELECT ON public.calq_acl_q TO %I", &[&owner]);
    Spi::run("REINDEX INDEX calq_own.t_idx").expect("reindex");
    calq_is("calq_own.t_idx", "table", 100);
    run_fmt("REVOKE SELECT ON public.calq_acl_q FROM %I", &[&owner]);
    let more = tk::mixture(&calq_spec(8), 400, 0, 0xC9).vectors;
    rq_load("calq_own.t", 701, &more, None);
    Spi::run("SELECT cubelet.schedule_maintenance('calq_own.t_idx')")
        .expect("schedule");
    owe("calq_own.t_idx");
    Spi::run("SET cubelet.auto_maintain = on")
        .expect("enable auto_maintain");
    assert_eq!(
        crate::maintain::run_round(),
        1,
        "the round rebuilt the index"
    );
    calq_is("calq_own.t_idx", "fallback", 0);

    // 5. With the privilege back, the same rebuild reads the table
    //    again.
    run_fmt("GRANT SELECT ON public.calq_acl_q TO %I", &[&owner]);
    Spi::run("REINDEX INDEX calq_own.t_idx").expect("reindex");
    calq_is("calq_own.t_idx", "table", 100);

    // 7a. Row-level security applies to the owner: a policy that
    // shows it 30 rows leaves too few.
    Spi::run(
        "ALTER TABLE public.calq_acl_q ENABLE ROW LEVEL SECURITY",
    )
    .expect("rls");
    Spi::run(
        "CREATE POLICY calq_few ON public.calq_acl_q FOR SELECT \
         USING (id <= 30)",
    )
    .expect("policy");
    let error = sql_error(&calq_create_sql(
        "t_rls",
        "calq_own.t",
        Some("public.calq_acl_q"),
    ));
    assert_sql_error(&error, "22023", &["30 distinct queries"]);

    // 7. No USAGE on the queries table's schema is the same refusal,
    //    one level up.
    Spi::run("CREATE SCHEMA calq_hidden").expect("schema");
    Spi::run(
        r#"
            CREATE TABLE calq_hidden.q (
                embedding VECTOR(8)
            )
        "#,
    )
    .expect("table");
    run_fmt("GRANT SELECT ON calq_hidden.q TO %I", &[&owner]);
    let error = sql_error(&calq_create_sql(
        "t_hidden",
        "calq_own.t",
        Some("calq_hidden.q"),
    ));
    assert_sql_error(
        &error,
        "42501",
        &["permission denied for schema calq_hidden:"],
    );
}

/// The explicit check, with no `index_build` around it to switch
/// users: the session is a superuser who can read the queries
/// table, the table's owner cannot, and the owner is the one that
/// counts.
#[pg_test]
fn native_calib_queries_draw_checks_the_owner_and_not_the_current_user()
 {
    use crate::engine::calibration_queries::{Draw, Purpose, draw};
    install_am_opclasses();
    Spi::run("CREATE ROLE calq_lonely").expect("create role");
    let data = tk::mixture(&calq_spec(8), 700, 80, 0xCA);
    rq_table("calq_lonely_t", 8, "");
    Spi::run("ALTER TABLE calq_lonely_t OWNER TO calq_lonely")
        .expect("owner");
    calq_queries_table("calq_lonely_q", 8, &data.queries);
    let session = Spi::get_one::<bool>(
        "SELECT current_setting('is_superuser') = 'on'",
    )
    .expect("is_superuser")
    .expect("not NULL");
    assert!(session, "premise: the session reads anything");

    let heap = pgrx::PgRelation::open_with_name_and_share_lock(
        "calq_lonely_t",
    )
    .expect("heap");
    let owner = table_owner(heap.oid());
    let call = |raw: Option<&str>, purpose: Purpose| {
        draw(raw, heap.oid(), owner, 2, 8, 7, 200, purpose)
    };
    let (fell_back, warnings) = capture_warnings(|| {
        matches!(
            call(Some("public.calq_lonely_q"), Purpose::Rebuild),
            Draw::Fallback
        )
    });
    assert!(
        fell_back,
        "the owner cannot read it, whoever the session is"
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("permission denied for table")
                && w.contains("calq_lonely")),
        "{warnings:?}"
    );
    let (_, warnings) = capture_warnings(|| {
        call(
            Some("public.calq_lonely_q"),
            Purpose::WorkerRebuild(heap.oid()),
        );
    });
    assert!(
        warnings.iter().any(|w| w.contains(
            "the index on public.calq_lonely_t being rebuilt"
        )),
        "{warnings:?}"
    );
    let error = error_of(std::panic::AssertUnwindSafe(|| {
        call(Some("public.calq_lonely_q"), Purpose::Create);
    }));
    assert_sql_error(
        &error,
        "42501",
        &["permission denied for table"],
    );

    Spi::run("GRANT SELECT ON calq_lonely_q TO calq_lonely")
        .expect("grant");
    match call(Some("public.calq_lonely_q"), Purpose::Create) {
        Draw::Drawn(drawn) => {
            assert_eq!(
                drawn.vectors().len(),
                80,
                "with the privilege the table is read"
            );
            assert_eq!(drawn.table(), "public.calq_lonely_q");
        }
        _ => panic!("expected the table's queries"),
    }
    assert!(matches!(call(None, Purpose::Create), Draw::Unset));
    assert!(matches!(call(Some("  "), Purpose::Create), Draw::Unset));
}

/// A column whose type is only called `vector` (a domain in
/// another schema) would hand the read something that is not
/// a pgvector value: refused before anything is read.
#[pg_test]
fn native_calib_queries_a_type_called_vector_is_not_the_vector_type()
{
    calq_tables("calq_evil", 16, 600, 10, 0xCB);
    Spi::run("CREATE SCHEMA evil_int").expect("schema");
    Spi::run("CREATE DOMAIN evil_int.vector AS INTEGER")
        .expect("domain over int4");
    Spi::run(
        r#"
            CREATE TABLE evil_int.q (
                embedding EVIL_INT.VECTOR
            )
        "#,
    )
    .expect("table");
    Spi::run(
        r#"
            INSERT INTO evil_int.q
            SELECT g
            FROM GENERATE_SERIES(1, 120) AS g
        "#,
    )
    .expect("rows");
    Spi::run("CREATE SCHEMA evil_bytea").expect("schema");
    Spi::run("CREATE DOMAIN evil_bytea.vector AS BYTEA")
        .expect("domain over bytea");
    Spi::run(
        r#"
            CREATE TABLE evil_bytea.q (
                embedding EVIL_BYTEA.VECTOR
            )
        "#,
    )
    .expect("table");
    Spi::run(
        r#"
            INSERT INTO evil_bytea.q
            SELECT '\x0400000008000000'::BYTEA
            FROM GENERATE_SERIES(1, 120)
        "#,
    )
    .expect("rows");

    for (table, ty) in [
        ("evil_int.q", "evil_int.vector"),
        ("evil_bytea.q", "evil_bytea.vector"),
    ] {
        let named = sql_error(&calq_create_sql(
            "calq_evil_idx",
            "calq_evil",
            Some(&format!("{table}(embedding)")),
        ));
        assert_sql_error(
            &named,
            "42804",
            &[&format!("has type {ty}, not vector(16)")],
        );
        let default = sql_error(&calq_create_sql(
            "calq_evil_idx",
            "calq_evil",
            Some(table),
        ));
        assert_sql_error(&default, "42703", &["no vector column"]);
    }
}

/// A malformed query of the indexed dimension (so no width check
/// finds it) is refused, and the hint's SQL finds that row.
#[pg_test]
fn native_calib_queries_a_malformed_query_is_found_by_its_hint() {
    calq_tables("calq_bad", 16, 1_000, 60, 0xC7);
    Spi::run(
        r#"
        CREATE TABLE calq_bad_v (
            embedding VECTOR
        )
    "#,
    )
    .expect("table");
    run_sql(
        r#"
            INSERT INTO calq_bad_v
            SELECT embedding
            FROM calq_bad_q
        "#,
    );
    let vector = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'vector'::PG_CATALOG.REGTYPE::PG_CATALOG.OID",
    )
    .expect("vector oid")
    .expect("pgvector");
    // SAFETY: a palloc'd, 4-byte-header varlena of 20 `f32`s whose
    // dimension word says 16: pgvector's output reads 16 of them.
    let datum = unsafe {
        let len = 4 + 4 + 20 * 4;
        let v = pg_sys::palloc0(len).cast::<pg_sys::varlena>();
        pg_sys::SET_VARSIZE!(v, len as i32);
        v.cast::<u8>().add(4).cast::<i16>().write(16);
        pg_sys::Datum::from(v)
    };
    Spi::run_with_args(
        r#"
            INSERT INTO calq_bad_v
            VALUES
                ($1)
        "#,
        // SAFETY: a varlena datum of the type named.
        &[unsafe { pgrx::datum::DatumWithOid::new(datum, vector) }],
    )
    .expect("store the malformed query");

    let error = sql_error(&calq_create_sql(
        "calq_bad_idx",
        "calq_bad",
        Some("public.calq_bad_v(embedding)"),
    ));
    assert_sql_error(&error, "22000", &["is malformed"]);
    let hint = error.hint.expect("a hint");
    let query = hint
        .split_once(": ")
        .map(|(_, sql)| sql)
        .expect("the hint names SQL");
    // The hint's own SQL, run as it is: its rows are the count.
    let found = Spi::connect(|client| {
        client.select(query, None, &[]).expect("run the hint").len()
    });
    assert_eq!(found, 1, "{hint}");
}

/// Equal queries count once: a query log with repeats is not a
/// few queries counted many times.
#[pg_test]
fn native_calib_queries_repeated_queries_count_once() {
    calq_tables("calq_dup", 16, 800, 60, 0xCC);
    let distinct = tk::mixture(&calq_spec(16), 10, 60, 0xCC).queries;
    let repeated: Vec<Vec<f32>> =
        (0..3).flat_map(|_| distinct.clone()).collect();
    calq_queries_table("calq_dup_log", 16, &repeated);
    calq_create(
        "calq_dup_idx",
        "calq_dup",
        Some("public.calq_dup_log"),
    );
    calq_is("calq_dup_idx", "table", 60);
    assert_eq!(calib_of("calq_dup_idx").calib_samples, 60);

    let five: Vec<Vec<f32>> =
        (0..300).map(|i| distinct[i % 5].clone()).collect();
    calq_queries_table("calq_dup_five", 16, &five);
    let error = sql_error(&calq_create_sql(
        "calq_dup_idx5",
        "calq_dup",
        Some("public.calq_dup_five"),
    ));
    assert_sql_error(
        &error,
        "22023",
        &["5 distinct queries", "at least 50"],
    );
}

/// 1,024-d vectors are stored out of line: the datum read through
/// SPI is a TOAST pointer. The drawn vectors are the stored
/// ones, bit for bit, and the read leaves no lock behind.
#[pg_test]
fn native_calib_queries_vectors_arrive_intact_and_the_lock_ends_with_the_read()
 {
    use crate::engine::calibration_queries::{Draw, Purpose, draw};
    let dim = 1_024;
    let data = tk::mixture(&calq_spec(dim), 10, 120, 0xCD);
    rq_table("calq_wide", dim, "");
    // No serial column: its sequence leaves a share lock on the
    // table in the creating transaction.
    run_fmt(
        r#"
            CREATE TABLE calq_wide_q (
                embedding VECTOR(%L)
            )
        "#,
        &[&dim],
    );
    for chunk in data.queries.chunks(60) {
        let values: Vec<String> =
            chunk.iter().map(|v| rq_literal(v)).collect();
        Spi::run_with_args(
            r#"
                INSERT INTO calq_wide_q
                SELECT v::VECTOR
                FROM UNNEST($1::TEXT[]) AS v
            "#,
            &[values.into()],
        )
        .expect("rows");
    }
    let share_locks = || {
        Spi::get_one::<i64>(
            r#"
                SELECT COUNT(*)
                FROM pg_locks
                WHERE
                    relation = 'calq_wide_q'::REGCLASS
                    AND pid = pg_backend_pid()
                    AND mode = 'AccessShareLock'
            "#,
        )
        .expect("pg_locks")
        .expect("count")
    };
    assert_eq!(
        share_locks(),
        0,
        "premise: nothing holds a share lock yet"
    );
    let heap =
        pgrx::PgRelation::open_with_name_and_share_lock("calq_wide")
            .expect("heap");
    let owner = table_owner(heap.oid());
    let drawn = match draw(
        Some("public.calq_wide_q"),
        heap.oid(),
        owner,
        2,
        dim as u32,
        7,
        200,
        Purpose::Create,
    ) {
        Draw::Drawn(drawn) => drawn,
        _ => panic!("expected the table's queries"),
    };
    assert_eq!(
        share_locks(),
        0,
        "the subtransaction gave the read's lock back"
    );

    let bits = |v: &[f32]| {
        v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
    };
    let mut want: Vec<Vec<u32>> = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT embedding::REAL[] AS v
                    FROM calq_wide_q
                "#,
                None,
                &[],
            )
            .expect("stored vectors")
            .map(|row| {
                let v: Vec<f32> =
                    row.get_by_name("v").unwrap().unwrap();
                bits(&v)
            })
            .collect()
    });
    let mut got: Vec<Vec<u32>> =
        drawn.vectors().iter().map(|v| bits(v)).collect();
    got.sort();
    want.sort();
    assert_eq!(got.len(), 120);
    assert_eq!(got, want, "all 120 queries, bit for bit");
    let toasted = Spi::get_one::<bool>(
        "SELECT pg_total_relation_size('calq_wide_q'::REGCLASS) > \
         pg_relation_size('calq_wide_q'::REGCLASS) + 8192",
    )
    .expect("size")
    .expect("not NULL");
    assert!(toasted, "premise: the vectors are out of line");
}
