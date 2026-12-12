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

    // `k_bits` is not a reloption since 0.1.0.
    let error = sql_error(
        "CREATE INDEX err_am_bits ON err_am USING cubelet \
         (embedding vector_l2_ops) WITH (k_bits = 512)",
    );
    assert_sql_error(
        &error,
        "22023",
        &["unrecognized parameter \"k_bits\""],
    );
}

#[pg_test]
fn native_index_errors_carry_sqlstate_and_hint() {
    install_am_opclasses();
    let dim = crate::engine::pages::max_centroid_dimension() + 1;
    Spi::run(&format!(
        r#"
            CREATE TABLE err_native_wide (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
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

            CREATE INDEX err_maint_idx ON err_maint USING cubelet
                (embedding vector_l2_ops)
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
    assert_sql_hint(&error, "USING cubelet");

    let error = sql_error(
        "SELECT cubelet.schedule_maintenance('err_maint_idx'\
         ::REGCLASS, drift_threshold => 2)",
    );
    assert_sql_error(&error, "22023", &["drift_threshold"]);
    assert_sql_hint(&error, "between 0");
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
        assert_eq!(crate::vector::parse(datum(3)).unwrap(), [0.0; 3]);
        for dim in [4, 2, 0, -1, i16::MAX] {
            let malformed = crate::vector::parse(datum(dim))
                .expect_err("a malformed vector parses");
            assert!(
                malformed
                    .message("v")
                    .contains(&format!("dimension {dim}")),
                "{malformed:?}"
            );
            assert!(
                crate::vector::with_components(datum(dim), |_| ())
                    .is_err()
            );
        }
        let error = error_of(|| {
            let _ = crate::vector::parse(datum(4))
                .unwrap_or_else(|m| m.raise("the vector", "fix it"));
        });
        assert_sql_error(
            &error,
            "22000",
            &["the vector is malformed"],
        );
        assert_sql_hint(&error, "fix it");

        // A row's malformed vector names the SQL to find it.
        run_sql("CREATE TABLE err_malformed (id int)");
        let table = crate::pg::relation_oid(
            "err_malformed",
            crate::pg::schema_oid("public").expect("public"),
        )
        .expect("table");
        let tid = *pgrx::itemptr::new_item_pointer(0, 1);
        let error = error_of(|| {
            let malformed =
                crate::vector::parse(datum(4)).unwrap_err();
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
