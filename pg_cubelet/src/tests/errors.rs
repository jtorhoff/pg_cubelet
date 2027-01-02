// ---- real SQLSTATEs and HINTs ----
//
// Every user-facing error carries the SQLSTATE of its class and
// the fix as the HINT (`errors::SqlError`); the
// internal-error rule is in docs/contributing.md#errors.

#[pg_test]
fn am_errors_carry_sqlstate_and_hint() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE err_am (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(2)
            )
        "#,
    )
    .expect("create table");

    let error = sql_error(
        "CREATE INDEX err_am_partial ON err_am USING cubelet ( \
         embedding vector_l2_ops) WHERE id > 0",
    );
    assert_sql_error(&error, "0A000", &["partial indexes"]);
    assert_sql_hint(&error, "WHERE");
}

/// An operator class of the access method that is not one of
/// `opclass::VECTOR_OPCLASSES` has no metric: the build refuses it.
#[pg_test]
fn an_opclass_outside_the_table_is_refused() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE OPERATOR CLASS err_custom_ops FOR TYPE vector
                USING cubelet AS
                OPERATOR 1 <=> (vector, vector) FOR ORDER BY
                    float_ops;

            CREATE TABLE err_custom (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(2)
            )
        "#,
    )
    .expect("create opclass and table");

    let error = sql_error(
        "CREATE INDEX err_custom_idx ON err_custom USING cubelet ( \
         embedding err_custom_ops)",
    );
    assert_sql_error(
        &error,
        "0A000",
        &["class err_custom_ops is not"],
    );
    assert_sql_hint(&error, "vector_cosine_ops");
}

#[pg_test]
fn native_index_errors_carry_sqlstate_and_hint() {
    install_am_opclasses();
    let dim = crate::engine::pages::max_dimension() + 1;
    run_fmt(
        r#"
            CREATE TABLE err_native_wide (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&dim],
    );
    let error = sql_error(
        "CREATE INDEX err_native_wide_idx ON err_native_wide USING \
         cubelet (embedding vector_l2_ops)",
    );
    assert_sql_error(&error, "54000", &["supports at most"]);
    assert_sql_hint(&error, "reduce the dimension");
}

#[pg_test]
fn maintain_errors_carry_sqlstate_and_hint() {
    install_am_opclasses();
    Spi::run(
        r#"
            CREATE TABLE err_maint (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(2)
            );

            CREATE INDEX err_maint_idx ON err_maint
                USING cubelet (embedding vector_l2_ops)
        "#,
    )
    .expect("create an index");

    let error = sql_error(
        r#"
            SELECT *
            FROM cubelet.index_drift('err_maint_pkey'::REGCLASS)
        "#,
    );
    assert_sql_error(
        &error,
        "42809",
        &["not a pg_cubelet access-method index"],
    );
    assert_sql_hint(&error, "a.amname = 'cubelet'");

    for sql in [
        "SELECT cubelet.schedule_maintenance('err_maint_idx', 0)",
        "SELECT cubelet.schedule_maintenance('err_maint_idx', -1)",
        "SELECT cubelet.schedule_maintenance('err_maint_idx', 'NaN')",
    ] {
        let error = sql_error(sql);
        assert_sql_error(&error, "22023", &["debt_threshold"]);
        assert_sql_hint(&error, "err_maint_idx', 1)");
    }
}

/// A `vector` datum whose dimension its length does not hold is
/// refused, not read past the allocation, by both readers.
#[pg_test]
fn a_malformed_vector_datum_is_refused() {
    let datum = |dim: i16| {
        // SAFETY: a palloc'd, 4-byte-header varlena of three `f32`s
        // after its dimension and unused words.
        unsafe {
            let len = 4 + 4 + 3 * 4;
            let v = pg_sys::palloc0(len).cast::<pg_sys::varlena>();
            pg_sys::SET_VARSIZE!(v, len as i32);
            v.cast::<u8>().add(4).cast::<i16>().write(dim);
            pg_sys::Datum::from(v)
        }
    };

    // SAFETY: varlena datums (above).
    unsafe {
        assert_eq!(
            crate::vector::parse(datum(3), false).unwrap(),
            [0.0; 3]
        );
        // 6: the length of six FP16s, not three `f32`s.
        for dim in [4, 6, 2, 0, -1, i16::MAX] {
            let malformed = crate::vector::parse(datum(dim), false)
                .expect_err("a malformed vector parses");
            assert!(
                malformed
                    .message("v")
                    .contains(&format!("dimension {dim}")),
                "{malformed:?}"
            );
            assert!(
                crate::vector::with_components(
                    datum(dim),
                    false,
                    |_| ()
                )
                .is_err()
            );
        }
        let error = error_of(|| {
            let _ = crate::vector::parse(datum(4), false)
                .unwrap_or_else(|m| m.raise("the vector", "fix it"));
        });
        assert_sql_error(
            &error,
            "22000",
            &["the vector is malformed"],
        );
        assert_sql_hint(&error, "fix it");

        // A row's malformed vector names the SQL to find it.
        run_sql(
            r#"
            CREATE TABLE err_malformed (
                id INTEGER
            )
        "#,
        );
        let table = crate::pg::relation_oid(
            "err_malformed",
            crate::pg::schema_oid("public").expect("public"),
        )
        .expect("table");
        let tid = *pgrx::itemptr::new_item_pointer(0, 1);
        let error = error_of(|| {
            let malformed =
                crate::vector::parse(datum(4), false).unwrap_err();
            crate::engine::heap::malformed_at(table, tid, malformed);
        });
        assert_sql_error(
            &error,
            "22000",
            &["heap tuple (0,1) of public.err_malformed is \
               malformed"],
        );
        assert_sql_hint(
            &error,
            "SELECT * FROM public.err_malformed WHERE ctid = '(0,1)'",
        );
    }
}

/// A malformed vector reaching the build, an insert, the rescore
/// or a scan's query is 22000 with a hint naming the SQL, not a
/// read past the value.
#[pg_test]
fn a_malformed_vector_is_refused_by_build_insert_and_query() {
    install_am_opclasses();
    // SAFETY: a palloc'd, 4-byte-header varlena of 5 `f32`s whose
    // dimension word says 4: pgvector reads 4 of them, this
    // extension refuses the length.
    let datum = unsafe {
        let len = 4 + 4 + 5 * 4;
        let v = pg_sys::palloc0(len).cast::<pg_sys::varlena>();
        pg_sys::SET_VARSIZE!(v, len as i32);
        v.cast::<u8>().add(4).cast::<i16>().write(4);
        pg_sys::Datum::from(v)
    };
    let vector = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'vector'::PG_CATALOG.REGTYPE::PG_CATALOG.OID",
    )
    .expect("vector oid")
    .expect("pgvector");
    let with_datum = move |sql: &str| {
        Spi::run_with_args(
            sql,
            // SAFETY: a varlena datum of the type named.
            &[unsafe {
                pgrx::datum::DatumWithOid::new(datum, vector)
            }],
        )
    };
    // A build includes rows its own transaction deleted: the build's
    // table keeps the malformed row, the other is indexed clean.
    let vectors = deterministic_clustered_vectors(25, 50, 4, 3);
    for table in ["err_mv_build", "err_mv"] {
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(4)
                )
            "#,
            &[&table],
        );
        bulk_insert_vectors(table, &vectors);
    }
    let create = |table: &str| {
        format_sql(
            "CREATE INDEX ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 10)",
            &[&table],
        )
    };

    with_datum(
        r#"
        INSERT INTO err_mv_build
        VALUES
            (999, $1)
    "#,
    )
    .expect("store the malformed vector");
    let error = sql_error(&create("err_mv_build"));
    assert_sql_error(
        &error,
        "22000",
        &[
            "the vector at heap tuple",
            "of public.err_mv_build is malformed",
        ],
    );
    // The hint's SQL selects the row.
    let hint_selects = |error: &SqlError, id: i64| {
        let hint = error.hint.clone().unwrap_or_default();
        let (_, row) =
            hint.split_once(": ").expect("the hint names SQL");
        // The hint's own `SELECT *`, run as is: `id` comes first.
        assert_eq!(Spi::get_one::<i64>(row), Ok(Some(id)), "{hint}");
    };
    hint_selects(&error, 999);

    run_sql(&create("err_mv"));
    let error = error_of(|| {
        with_datum(
            r#"
            INSERT INTO err_mv
            VALUES
                (998, $1)
        "#,
        )
        .expect("should raise");
    });
    assert_sql_error(
        &error,
        "22000",
        &["the inserted vector is malformed"],
    );
    assert_sql_hint(&error, "INSERT INTO public.err_mv");

    // The rescore names the row too: one stored past `aminsert` (the
    // index not ready), under another's record.
    run_sql(
        r#"
            CREATE TABLE err_mv_flat (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
    );
    bulk_insert_vectors("err_mv_flat", &vectors);
    run_sql(
        "CREATE INDEX err_mv_flat_idx ON err_mv_flat USING cubelet \
         (embedding vector_l2_ops)",
    );
    set_index_ready("err_mv_flat_idx", false);
    with_datum(
        r#"
        INSERT INTO err_mv_flat
        VALUES
            (997, $1)
    "#,
    )
    .expect("store the malformed vector");
    set_index_ready("err_mv_flat_idx", true);
    point_record_at("err_mv_flat", 1, 997);
    run_sql("SET enable_seqscan = off");
    let error = sql_error(
        r#"
            SELECT id
            FROM err_mv_flat
            ORDER BY embedding <-> '[1,2,3,4]'
            LIMIT 1
        "#,
    );
    assert_sql_error(
        &error,
        "22000",
        &[
            "the vector at heap tuple",
            "of public.err_mv_flat is malformed",
        ],
    );
    hint_selects(&error, 997);

    let error = error_of(|| {
        with_datum(
            r#"
                SELECT id
                FROM err_mv
                ORDER BY embedding <-> $1
                LIMIT 1
            "#,
        )
        .expect("should raise");
    });
    run_sql("SET enable_seqscan = on");
    assert_sql_error(
        &error,
        "22000",
        &["the query vector is malformed"],
    );
    assert_sql_hint(&error, "'[1,2,3]'::vector");
}

/// The build's memory HINT: a SET and the rebuild in a client, the
/// server-wide setting for the worker's build.
#[pg_test]
fn the_memory_hint_sets_what_the_batch_needs() {
    let mb = 1u64 << 20;
    assert_eq!(
        crate::engine::build::memory_hint(
            100 * mb + 1,
            true,
            "REINDEX INDEX i"
        ),
        "SET cubelet.build_work_mem = '101MB'; REINDEX INDEX i"
    );
    assert_eq!(
        crate::engine::build::memory_hint(
            mb,
            false,
            "REINDEX INDEX i"
        ),
        "ALTER SYSTEM SET cubelet.build_work_mem = '1MB'; SELECT \
         pg_reload_conf(); then, in a new session: REINDEX INDEX i"
    );
}

/// The VACUUM HINT waits for COMMIT inside a transaction block,
/// and only for older transactions outside one.
#[pg_test]
fn the_vacuum_hint_waits_for_the_commit_in_a_block() {
    use crate::engine::build::vacuum_hint;

    assert_eq!(
        vacuum_hint(true, "s.t", "REINDEX INDEX s.i"),
        "after COMMIT, once older transactions end: VACUUM s.t; \
         REINDEX INDEX s.i"
    );
    assert_eq!(
        vacuum_hint(false, "s.t", "REINDEX INDEX s.i"),
        "once older transactions end: VACUUM s.t; REINDEX INDEX \
         s.i"
    );
}

/// `format_sql` quotes a name only where it must and every value,
/// and refuses a call that gives a template the wrong number of
/// args.
#[pg_test]
fn format_sql_quotes_each_name_and_value() {
    assert_eq!(format_sql("SELECT 1", &[]), "SELECT 1");
    assert_eq!(
        format_sql(
            "%I.%I = %L, %I, %I, %I, %I",
            &[
                &"Odd Schema",
                &"a\"b",
                &"it's",
                &"plain",
                &"Mixed",
                &"select",
                &"émbed",
            ],
        ),
        "\"Odd Schema\".\"a\"\"b\" = 'it''s', plain, \"Mixed\", \
         \"select\", \"émbed\""
    );
    assert_eq!(
        format_sql("%I %L %%", &[&"x y", &"x y"]),
        "\"x y\" 'x y' %"
    );
}

#[pg_test(error = "pg_cubelet: format(%I) takes 1 args, not 2")]
fn format_sql_refuses_an_arg_the_template_lacks() {
    format_sql("%I", &[&"a", &"b"]);
}

/// A HINT on a hot standby can take no XID: `format_sql` runs
/// read-only, where pgrx's `Spi::get_one_with_args` takes one.
#[pg_test]
fn format_sql_takes_no_transaction_id() {
    // SAFETY: reads backend state.
    let xid = || unsafe { pg_sys::GetTopTransactionIdIfAny() };
    assert_eq!(xid(), pg_sys::InvalidTransactionId, "none yet");
    format_sql("%I", &[&"a"]);
    assert_eq!(xid(), pg_sys::InvalidTransactionId, "none taken");
    Spi::get_one_with_args::<i32>("SELECT $1", &[1.into()])
        .expect("select");
    assert_ne!(
        xid(),
        pg_sys::InvalidTransactionId,
        "pgrx's takes one"
    );
}

/// With no active snapshot (a worker between statements),
/// `format_sql` pushes one for its query and pops it again.
#[pg_test]
fn format_sql_runs_with_no_active_snapshot() {
    let mut held = Vec::new();
    // SAFETY: each active snapshot is registered before it is
    // popped, so popping frees none, and each is pushed back, in
    // order, before it is unregistered.
    unsafe {
        while pg_sys::ActiveSnapshotSet() {
            let snapshot =
                pg_sys::RegisterSnapshot(pg_sys::GetActiveSnapshot());
            pg_sys::PopActiveSnapshot();
            held.push(snapshot);
        }
    }
    let sql = format_sql("%I", &[&"No Snapshot"]);
    // SAFETY: reads backend state.
    let left = unsafe { pg_sys::ActiveSnapshotSet() };
    // SAFETY: as above, in reverse.
    unsafe {
        for &snapshot in held.iter().rev() {
            pg_sys::PushActiveSnapshot(snapshot);
            pg_sys::UnregisterSnapshot(snapshot);
        }
    }
    assert_eq!(sql, "\"No Snapshot\"");
    assert!(!left, "the snapshot format_sql pushed is popped");
    assert!(!held.is_empty(), "the test ran with none");
}

/// A name that needs quotes is shown as Postgres quotes it, after
/// its schema: a message puts no quotes of its own around one.
#[pg_test]
fn messages_quote_names_as_postgres_does() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE "Err Quoted" (
                id BIGINT PRIMARY KEY,
                "A Text" TEXT,
                "A Date" DATE,
                "A Vec" VECTOR,
                "A Dim" VECTOR(2)
            );

            CREATE INDEX "Err Quoted Idx" ON "Err Quoted" (id);

            CREATE INDEX "Err Quoted Vec" ON "Err Quoted"
            USING cubelet ("A Dim" vector_l2_ops);

            CREATE ROLE err_quoted_other;

            GRANT USAGE ON SCHEMA cubelet TO err_quoted_other
        "#,
    );
    let create = |column: &'static str| {
        error_of(move || {
            Spi::run_with_args(
                "SELECT cubelet.create_index($1::REGCLASS, $2)",
                &[r#""Err Quoted""#.into(), column.into()],
            )
            .expect("an ERROR, not an SpiError");
        })
    };
    assert_sql_error(
        &create("A Text"),
        "42804",
        &[r#"column "A Text" of public."Err Quoted" has type text"#],
    );
    assert_sql_error(
        &create("No Col"),
        "42703",
        &[r#"column "No Col" not found on public."Err Quoted""#],
    );
    let error = error_of(|| {
        Spi::run_with_args(
            r#"
                SELECT cubelet.create_index(
                    $1::REGCLASS,
                    'A Dim',
                    filter_column => 'A Date'
                )
            "#,
            &[r#""Err Quoted""#.into()],
        )
        .expect("an ERROR, not an SpiError");
    });
    assert_sql_error(
        &error,
        "42804",
        &[r#"filter column "A Date" of public."Err Quoted" has"#],
    );
    let error = sql_error(
        r#"
            CREATE INDEX ON "Err Quoted"
            USING cubelet ("A Vec" vector_l2_ops)
        "#,
    );
    assert_sql_error(
        &error,
        "42P16",
        &[r#"column "A Vec" of public."Err Quoted" has an"#],
    );
    let error = sql_error(
        r#"SELECT * FROM cubelet.index_format('"Err Quoted Idx"')"#,
    );
    assert_sql_error(
        &error,
        "42809",
        &[r#"public."Err Quoted Idx" is not a pg_cubelet"#],
    );
    run_sql("SET ROLE err_quoted_other");
    let owner = Spi::get_one::<String>("SELECT SESSION_USER::TEXT")
        .expect("the owner")
        .unwrap();
    for (sql, part, remedy) in [
        (
            r#"
                SELECT
                    cubelet.schedule_maintenance('"Err Quoted Vec"')
            "#,
            "must own the table of",
            format_sql("SET ROLE %I", &[&owner]),
        ),
        (
            r#"SELECT cubelet.index_drift('"Err Quoted Vec"')"#,
            "SELECT on the table of",
            "GRANT SELECT ON public.\"Err Quoted\" TO \
             err_quoted_other"
                .to_string(),
        ),
    ] {
        let error = sql_error(sql);
        assert_sql_hint(&error, &remedy);
        assert_sql_error(
            &error,
            "42501",
            &[part, r#"of public."Err Quoted Vec""#],
        );
    }
    run_sql("RESET ROLE");
}

/// pgvector's own way to index a cast, an expression, is refused as
/// the vector column, with the plain column to index instead.
#[pg_test]
fn an_expression_is_refused_as_the_vector_column() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE err_expr (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(3)
            )
        "#,
    );
    let error = sql_error(
        "CREATE INDEX ON err_expr USING cubelet \
         ((embedding::HALFVEC(3)) halfvec_l2_ops)",
    );
    assert_sql_error(&error, "0A000", &["plain indexed column"]);
    assert!(error.hint.is_some(), "{error:?}");
}

/// A NaN, which pgvector's input refuses, is refused by a build, an
/// insert and a query too: it would spoil a centroid, or the order
/// of a scan.
#[pg_test]
fn a_nan_component_is_refused_by_build_insert_and_query() {
    install_am_opclasses();
    // SAFETY: a palloc'd, 4-byte-header varlena of 4 `f32`s, as
    // pgvector lays a `vector(4)` out.
    let datum = unsafe {
        let len = 4 + 4 + 4 * 4;
        let v = pg_sys::palloc0(len).cast::<pg_sys::varlena>();
        pg_sys::SET_VARSIZE!(v, len as i32);
        v.cast::<u8>().add(4).cast::<i16>().write(4);
        v.cast::<u8>().add(8).cast::<f32>().add(2).write(f32::NAN);
        pg_sys::Datum::from(v)
    };
    let vector = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'vector'::PG_CATALOG.REGTYPE::PG_CATALOG.OID",
    )
    .expect("vector oid")
    .expect("pgvector");
    let with_datum = move |sql: &str| {
        Spi::run_with_args(
            sql,
            // SAFETY: a varlena datum of the type named.
            &[unsafe {
                pgrx::datum::DatumWithOid::new(datum, vector)
            }],
        )
    };
    let vectors = deterministic_clustered_vectors(27, 50, 4, 3);
    for table in ["err_nan_build", "err_nan"] {
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(4)
                )
            "#,
            &[&table],
        );
        bulk_insert_vectors(table, &vectors);
    }
    let create = |table: &str| {
        format_sql(
            "CREATE INDEX ON %I USING cubelet (embedding \
             vector_l2_ops) WITH (small_n_threshold = 10)",
            &[&table],
        )
    };

    with_datum(
        r#"
            INSERT INTO err_nan_build
            VALUES
                (999, $1)
        "#,
    )
    .expect("store the NaN");
    let error = sql_error(&create("err_nan_build"));
    assert_sql_error(
        &error,
        "22000",
        &["the vector at heap tuple", "non-finite"],
    );

    run_sql(&create("err_nan"));
    let error = error_of(|| {
        with_datum(
            r#"
                INSERT INTO err_nan
                VALUES
                    (999, $1)
            "#,
        )
        .expect("should raise");
    });
    assert_sql_error(&error, "22000", &["non-finite"]);

    run_sql("SET enable_seqscan = off");
    let error = error_of(|| {
        with_datum(
            r#"
                SELECT id
                FROM err_nan
                ORDER BY embedding <-> $1
                LIMIT 1
            "#,
        )
        .expect("should raise");
    });
    run_sql("SET enable_seqscan = on");
    assert_sql_error(
        &error,
        "22000",
        &["the query vector", "non-finite"],
    );
}
