// =========================================================================
// Security: schedule_maintenance
// ownership, cached_directory/read_list_heads corruption bounds,
// chain cycle guards, index_drift/_debug_local_list_pages
// infoleak, NaN poisoning.
// =========================================================================

/// Only the table owner (or a superuser) may schedule maintenance
/// on an index — a non-owner's attempt must error. NOTE: nothing
/// (not even a catalog probe) runs after the `PgTryBuilder` catch
/// — see the reloption-validation tests' shared note on why
/// (`am_local_invalid_mode_reloption_errors` et al.) — so the
/// `SET ROLE` happens BEFORE entering the try, and the test ends
/// right after asserting on the message.
#[pg_test]
fn maintenance_schedule_maintenance_requires_table_ownership() {
    install_am_opclasses();
    let table = "maint_owner_guard";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(20, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    let role = "maint_non_owner";
    Spi::run(&format!("CREATE ROLE {role}")).expect("create role");
    Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
        .expect("grant schema usage");

    Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "SELECT cubelet.schedule_maintenance('{table}_idx')"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "a non-owner must not be able to schedule maintenance",
    );
    assert!(message.contains("must own"), "message = {message}");
}

/// Neither engine evaluates `ii_Predicate` anywhere, so a partial
/// pg_cubelet index would silently behave as a full one —
/// rejected outright at `CREATE INDEX` time. NOTE: nothing runs
/// after the `PgTryBuilder` catch (see the note above).
#[pg_test]
fn am_ambuild_rejects_partial_index() {
    install_am_opclasses();
    let table = "am_partial_index_guard";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(21, 50, dim, 3);
    bulk_insert_vectors(table, &vectors);

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local') WHERE \
             id > 10"
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "a partial pg_cubelet index must be rejected at CREATE INDEX",
    );
    assert!(message.contains("partial index"), "message = {message}");
}

/// `index_drift` computes straight from the
/// metapage buffer, entirely outside SQL's own ACL machinery —
/// without its own `SELECT`-privilege check it would leak an
/// approximate row count/drift fraction to any caller with
/// bare `EXECUTE` (PUBLIC by default), regardless of whether
/// they can read the table itself. NOTE: nothing runs after
/// the `PgTryBuilder` catch (see the note above) — the
/// "granting SELECT then works" half is a separate test.
#[pg_test]
fn maintenance_index_drift_requires_select_privilege() {
    install_am_opclasses();
    let table = "maint_drift_acl_guard";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(22, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    let role = "maint_drift_no_select";
    Spi::run(&format!("CREATE ROLE {role}")).expect("create role");
    Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
        .expect("grant schema usage");
    // Deliberately no grant on `table` itself.

    Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT *
                FROM cubelet.index_drift('{table}_idx')
            "#
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "index_drift must require SELECT on the underlying table",
    );
    assert!(
        message.contains("insufficient privilege"),
        "message = {message}"
    );
}

/// The other half of the test above: granting `SELECT` (no
/// ownership needed) is enough for `index_drift` to succeed — a
/// separate test/connection from the rejection case above
/// since nothing may run after a `PgTryBuilder`-caught error
/// in the SAME test.
#[pg_test]
fn maintenance_index_drift_succeeds_with_select_privilege() {
    install_am_opclasses();
    let table = "maint_drift_select_ok";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(23, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create local pg_cubelet index");

    let role = "maint_drift_with_select";
    Spi::run(&format!("CREATE ROLE {role}")).expect("create role");
    Spi::run(&format!("GRANT USAGE ON SCHEMA cubelet TO {role}"))
        .expect("grant schema usage");
    Spi::run(&format!("GRANT SELECT ON {table} TO {role}"))
        .expect("grant select");

    Spi::run(&format!("SET ROLE {role}")).expect("SET ROLE");
    let (inserted, total, drift_fraction) = Spi::connect(|client| {
        let mut rows = client
            .select(
                &format!(
                    r#"
                            SELECT *
                            FROM cubelet.index_drift(
                                '{table}_idx')
                        "#
                ),
                None,
                &[],
            )
            .expect("index_drift must succeed with SELECT granted");
        let row = rows.next().expect("index_drift returned a row");
        (
            row.get_by_name::<i64, _>("inserted_since_build")
                .unwrap()
                .unwrap(),
            row.get_by_name::<i64, _>("total").unwrap().unwrap(),
            row.get_by_name::<f64, _>("drift_fraction")
                .unwrap()
                .unwrap(),
        )
    });
    Spi::run("RESET ROLE").expect("RESET ROLE");

    assert_eq!(inserted, 0, "no post-build inserts happened");
    assert_eq!(total, 100);
    assert_eq!(drift_fraction, 0.0);
}

/// `_debug_local_list_pages` used to read
/// block 0 of WHATEVER relation it was pointed at and interpret
/// it as a metapage — for a non-pg_cubelet relation that's a
/// plain heap page, producing an "unknown version N" error
/// that echoed 4 raw bytes of that page back to the caller.
/// It must now reject any non-pg_cubelet-AM
/// relation outright, before ever reading a page.
#[pg_test]
fn debug_local_list_pages_rejects_non_pg_cubelet_relation() {
    let table = "debug_pages_non_pg_cubelet_guard";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY
            )
        "#
    ))
    .expect("create table");
    Spi::run(&format!(
        r#"
            INSERT INTO {table}
            VALUES
                (1)
        "#
    ))
    .expect("insert one row");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT *
                FROM cubelet._debug_local_list_pages('{table}')
            "#
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "must reject a plain (non-pg_cubelet-AM) relation",
    );
    assert!(
        message.contains("is not a pg_cubelet access-method index"),
        "message = {message}"
    );
}

/// `metapage::read`'s own defense-in-depth
/// bound on `n_lists` (`validate_untrusted_fields`) — a corrupt
/// on-disk value above the `n_lists` reloption's own ceiling
/// must raise a clean "corrupt metapage" error, not silently
/// drive a downstream allocation/loop with a bogus count.
#[pg_test]
fn metapage_read_rejects_corrupt_n_lists() {
    install_am_opclasses();
    let table = "metapage_corrupt_n_lists";
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(83, 50, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local', \
         small_n_threshold = 10, seed = 83)"
    ))
    .expect("create clustered local pg_cubelet index");

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        // Well above MAX_N_LISTS (1_000_000).
        crate::engine::metapage::test_corrupt_n_lists(
            index, 5_000_000,
        );
        drop(index_open);
    }

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&format!(
            r#"
                SELECT *
                FROM cubelet.index_drift('{table}_idx')
            "#
        ))
        .expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome
        .expect_err("a corrupt n_lists must raise a clean ERROR");
    assert!(
        message.contains("corrupt metapage"),
        "message = {message}"
    );
}
