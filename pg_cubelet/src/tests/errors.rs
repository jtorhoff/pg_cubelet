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
         embedding vector_l2_ops) WITH (mode = 'local') WHERE id > 0",
    );
    assert_sql_error(&error, "0A000", &["partial indexes"]);
    assert_sql_hint(&error, "WHERE");

    let error = sql_error(
        "CREATE INDEX err_am_bits ON err_am USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', k_bits = \
         100)",
    );
    assert_sql_error(&error, "22023", &["multiple of 8"]);
    assert_sql_hint(&error, "multiple of 8");
}

#[pg_test]
fn native_index_errors_carry_sqlstate_and_hint() {
    install_am_opclasses();
    let dim = crate::local::pages::max_centroid_dimension() + 1;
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
         cubelet (embedding vector_l2_ops) WITH (mode = 'local')",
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
                (embedding vector_l2_ops) WITH (mode = 'local')
        "#,
    )
    .expect("create a local index");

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
