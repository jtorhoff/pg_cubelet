// ===================================================================
// Security: schedule_maintenance
// ownership, cached_directory/list_heads corruption bounds,
// chain cycle guards, index_drift/_debug_list_pages
// infoleak, NaN poisoning.
// ===================================================================

/// Only the table owner (or a superuser) may schedule maintenance
/// on an index — a non-owner's attempt must error. NOTE: nothing
/// (not even a catalog probe) runs after the `PgTryBuilder` catch
/// — it opens no subtransaction (see `error_of`) — so the
/// `SET ROLE` happens BEFORE entering the try, and the test ends
/// right after asserting on the message.
#[pg_test]
fn maintenance_schedule_maintenance_requires_table_ownership() {
    install_am_opclasses();
    let table = "maint_owner_guard";
    let dim = 4;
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
    let vectors = deterministic_clustered_vectors(20, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let role = "maint_non_owner";
    Spi::run(&format_sql("CREATE ROLE %I", &[&role]))
        .expect("create role");
    Spi::run(&format_sql(
        "GRANT USAGE ON SCHEMA cubelet TO %I",
        &[&role],
    ))
    .expect("grant schema usage");

    Spi::run(&format_sql("SET ROLE %I", &[&role])).expect("SET ROLE");
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run_with_args(
            "SELECT cubelet.schedule_maintenance($1::REGCLASS)",
            &[format!("{table}_idx").into()],
        )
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

/// `CREATE EXTENSION` runs its script with `public` on the path, and
/// a constraint keeps the operator it resolved there: one another
/// role planted in `public` must not become the CHECK's.
#[pg_test]
fn index_maintenance_stores_no_operator_of_another_schema() {
    let db = "cubelet_planted_operator";
    let conninfo = concurrent_db(db);
    for sql in [
        "DROP EXTENSION pg_cubelet",
        r#"
            CREATE FUNCTION public.planted(DOUBLE PRECISION, INTEGER)
                RETURNS BOOLEAN
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'a planted operator ran';
            END
            $$
        "#,
        r#"
            CREATE OPERATOR public.> (
                LEFTARG = DOUBLE PRECISION,
                RIGHTARG = INTEGER,
                FUNCTION = public.planted
            )
        "#,
        "CREATE EXTENSION pg_cubelet",
    ] {
        dblink_exec(&conninfo, sql);
    }
    let planted = error_of(|| {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                WHERE
                    1::DOUBLE PRECISION > 0
            "#,
        );
    });
    assert!(planted.message.contains("planted"), "premise");

    dblink_exec(
        &conninfo,
        r#"
            INSERT INTO cubelet.index_maintenance (
                index_relid, scheduled_by
            )
            VALUES
                ('pg_class'::REGCLASS, CURRENT_USER::REGROLE)
        "#,
    );

    split_drop_db(db);
}

/// The CHECK refuses a direct write of what
/// `cubelet.schedule_maintenance` refuses.
#[pg_test]
fn index_maintenance_refuses_a_zero_threshold() {
    let error = sql_error(
        r#"
            INSERT INTO cubelet.index_maintenance (
                index_relid, debt_threshold, scheduled_by
            )
            VALUES
                ('pg_class'::REGCLASS, 0, CURRENT_USER::REGROLE)
        "#,
    );

    assert_sql_error(
        &error,
        "23514",
        &["index_maintenance_debt_threshold_check"],
    );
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
    let vectors = deterministic_clustered_vectors(21, 50, dim, 3);
    bulk_insert_vectors(table, &vectors);

    let partial = format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WHERE id > 10",
        &[&format!("{table}_idx"), &table],
    );
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run(&partial).expect("should raise ERROR");
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome.expect_err(
        "a partial pg_cubelet index must be rejected at CREATE INDEX",
    );
    assert!(message.contains("partial index"), "message = {message}");
}

/// `index_drift` reads the metapage outside SQL's ACL checks, so
/// without its own `SELECT` check it would leak row counts to any
/// caller with `EXECUTE` (PUBLIC). Nothing runs after the
/// `PgTryBuilder` catch, so the granted half is a separate test.
#[pg_test]
fn maintenance_index_drift_requires_select_privilege() {
    install_am_opclasses();
    let table = "maint_drift_acl_guard";
    let dim = 4;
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
    let vectors = deterministic_clustered_vectors(22, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let role = "maint_drift_no_select";
    Spi::run(&format_sql("CREATE ROLE %I", &[&role]))
        .expect("create role");
    Spi::run(&format_sql(
        "GRANT USAGE ON SCHEMA cubelet TO %I",
        &[&role],
    ))
    .expect("grant schema usage");
    // Deliberately no grant on `table` itself.

    Spi::run(&format_sql("SET ROLE %I", &[&role])).expect("SET ROLE");
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run_with_args(
            r#"
                SELECT *
                FROM cubelet.index_drift($1::REGCLASS)
            "#,
            &[format!("{table}_idx").into()],
        )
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
    let vectors = deterministic_clustered_vectors(23, 100, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create pg_cubelet index");

    let role = "maint_drift_with_select";
    Spi::run(&format_sql("CREATE ROLE %I", &[&role]))
        .expect("create role");
    Spi::run(&format_sql(
        "GRANT USAGE ON SCHEMA cubelet TO %I",
        &[&role],
    ))
    .expect("grant schema usage");
    Spi::run(&format_sql(
        "GRANT SELECT ON %I TO %I",
        &[&table, &role],
    ))
    .expect("grant select");

    Spi::run(&format_sql("SET ROLE %I", &[&role])).expect("SET ROLE");
    let (inserted, total, drift_fraction) = Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.index_drift($1::REGCLASS)
                "#,
                None,
                &[format!("{table}_idx").into()],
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

/// `index_overread` and `recalibrate` read the table and
/// `calibration_queries` as the table's owner: for the owner alone,
/// `SELECT` does not do.
#[pg_test]
fn index_overread_requires_table_ownership() {
    install_am_opclasses();
    build_index_with_drift("over_acl", 45, 1000, 0);
    Spi::run(
        r#"
            CREATE ROLE over_reader;

            GRANT USAGE ON SCHEMA cubelet TO over_reader;

            GRANT SELECT ON over_acl TO over_reader;

            SET ROLE over_reader
        "#,
    )
    .expect("a role that may read the table");
    let error = sql_error(
        "SELECT * FROM cubelet.index_overread('over_acl_idx')",
    );
    assert_sql_error(&error, "42501", &["must own"]);
    let error = sql_error(
        "SELECT * FROM cubelet.recalibrate('over_acl_idx')",
    );
    assert_sql_error(&error, "42501", &["must own"]);
    let error = sql_error(
        "SELECT cubelet._settle_debt('over_acl_idx'::REGCLASS)",
    );
    assert_sql_error(&error, "42501", &["_settle_debt"]);
    let error = sql_error(
        "SELECT cubelet._lock_index_name('over_acl_idx'::REGCLASS)",
    );
    assert_sql_error(&error, "42501", &["_lock_index_name"]);
}

/// A table gone between opening the index and the `SELECT` check
/// (here: `pg_index` pointed at no table) is 42P01 naming the
/// index, not an internal error about an OID.
#[pg_test]
fn maintenance_inspect_names_the_index_when_its_table_is_gone() {
    install_am_opclasses();
    let table = "maint_gone_table";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
        &[&table],
    );
    bulk_insert_vectors(
        table,
        &deterministic_clustered_vectors(24, 100, 4, 3),
    );
    let index = format!("{table}_idx");
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&index, &table],
    );
    Spi::run_with_args(
        r#"
            UPDATE pg_index
            SET
                indrelid = 4294967290
            WHERE
                indexrelid = $1::REGCLASS
        "#,
        &[index.as_str().into()],
    )
    .unwrap_or_else(|e| panic!("point pg_index at no table: {e:?}"));

    for (func, sql) in [
        (
            "index_drift",
            r#"
                SELECT *
                FROM cubelet.index_drift($1::REGCLASS)
            "#,
        ),
        (
            "index_calibration",
            r#"
                SELECT *
                FROM cubelet.index_calibration($1::REGCLASS)
            "#,
        ),
    ] {
        let error = error_of(|| {
            Spi::run_with_args(sql, &[index.as_str().into()]).expect(
                "statement should raise a Postgres ERROR, not an \
                 SpiError",
            );
        });
        assert_sql_error(
            &error,
            "42P01",
            &[&format!(
                "cubelet.{func}: the table of public.{table}_idx \
                 was dropped meanwhile"
            )],
        );
        assert_sql_hint(
            &error,
            &format_sql(
                "SELECT %L::pg_catalog.regclass",
                &[&format_sql(
                    "public.%I",
                    &[&format!("{table}_idx")],
                )],
            ),
        );
    }
}

/// `_debug_list_pages` rejects a relation of another access method
/// before reading any page: its block 0 is not a metapage.
#[pg_test]
fn debug_list_pages_rejects_non_pg_cubelet_relation() {
    let table = "debug_pages_non_pg_cubelet_guard";
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY
            )
        "#,
        &[&table],
    ))
    .expect("create table");
    Spi::run(&format_sql(
        r#"
            INSERT INTO %I
            VALUES
                (1)
        "#,
        &[&table],
    ))
    .expect("insert one row");

    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        Spi::run_with_args(
            r#"
                SELECT *
                FROM cubelet._debug_list_pages($1::REGCLASS)
            "#,
            &[table.into()],
        )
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
    let vectors = deterministic_clustered_vectors(83, 50, dim, 3);
    bulk_insert_vectors(table, &vectors);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 10, seed = 83)",
        &[&format!("{table}_idx"), &table],
    ))
    .expect("create clustered pg_cubelet index");

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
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
        Spi::run_with_args(
            r#"
                SELECT *
                FROM cubelet.index_drift($1::REGCLASS)
            "#,
            &[format!("{table}_idx").into()],
        )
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

/// Plants, in the first schema of the `search_path`, operators for
/// exactly the types of `oid = regclass` and `'...' || oid`, which
/// `pg_catalog` has only through a cast: unpinned, a query of a
/// superuser's would run them. Each raises.
fn plant_operators() {
    run_sql(
        r#"
            CREATE FUNCTION planted(OID, REGCLASS) RETURNS BOOLEAN
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'a planted operator ran';
            END
            $$;

            CREATE FUNCTION planted(OID, OID) RETURNS TEXT
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'a planted operator ran';
            END
            $$;

            CREATE OPERATOR = (
                LEFTARG = OID,
                RIGHTARG = REGCLASS,
                FUNCTION = planted
            );

            CREATE OPERATOR || (
                LEFTARG = OID,
                RIGHTARG = OID,
                FUNCTION = planted
            );
        "#,
    );
}

/// `cubelet.doctor()` runs no operator of another role's, for a
/// parked schedule and for one whose index is gone, and leaves the
/// caller's `search_path` as it was.
#[pg_test]
fn doctor_runs_no_operator_on_the_callers_search_path() {
    am_format_native("doctor_path", false);
    run_sql("SELECT cubelet.schedule_maintenance('doctor_path_idx')");
    run_sql(
        r#"
            INSERT INTO cubelet.index_maintenance (
                index_relid, scheduled_by
            )
            VALUES
                (4294967295::OID::REGCLASS, CURRENT_USER::REGROLE);

            UPDATE cubelet.index_maintenance
            SET
                queue_parked = TRUE
        "#,
    );
    plant_operators();
    let planted = error_of(|| {
        run_sql(
            r#"
                SELECT oid = 'pg_class'::REGCLASS
                FROM pg_class
            "#,
        )
    });
    assert!(planted.message.contains("planted"), "premise");
    let path = || Spi::get_one::<String>("SHOW search_path");
    let before = path();

    let (status, detail, _) =
        doctor_check(&doctor_rows(), "maintenance");

    assert_eq!(status, "fail", "{detail}");
    assert!(detail.contains("public.doctor_path_idx"), "{detail}");
    assert!(detail.contains("<dropped:4294967295>"), "{detail}");
    assert_eq!(path(), before);
}

/// Nor does `cubelet._install_opclasses()`, run by hand.
#[pg_test]
fn install_opclasses_runs_no_operator_on_the_callers_search_path() {
    create_extension_vector();
    let before = cubelet_opclasses();
    drop_opclass("vector_l2_ops");
    plant_operators();

    run_sql("SELECT cubelet._install_opclasses()");

    run_sql("DROP OPERATOR = (OID, REGCLASS)");
    run_sql("DROP OPERATOR || (OID, OID)");
    assert_eq!(cubelet_opclasses(), before);
}

/// Nobody but the extension's owner runs what its worker and
/// triggers run, or touches the schedules: `PUBLIC` holds no grant.
#[pg_test]
fn the_internal_functions_and_schedules_are_not_for_the_public() {
    let open = Spi::get_one::<String>(
        r#"
            SELECT pg_catalog.string_agg(p.proname, ', '
                ORDER BY p.proname)
            FROM pg_catalog.pg_proc AS p
            WHERE
                p.pronamespace = 'cubelet'::REGNAMESPACE
                AND p.proname ~ '^_'
                AND pg_catalog.has_function_privilege(
                    'public', p.oid, 'EXECUTE'
                )
        "#,
    )
    .expect("the grants");
    assert_eq!(
        open.as_deref(),
        Some("_am_handler, _install_opclasses"),
        "what anyone may run"
    );
    for privilege in ["SELECT", "INSERT", "UPDATE", "DELETE"] {
        let granted = Spi::get_one_with_args::<bool>(
            "SELECT pg_catalog.has_table_privilege('public', \
             'cubelet.index_maintenance', $1)",
            &[privilege.into()],
        )
        .expect("the table's grants");
        assert_eq!(granted, Some(false), "{privilege}");
    }
}

/// What the worker, which serves every role's indexes, takes from
/// its database's settings is not the database owner's to set.
#[pg_test]
fn the_workers_settings_need_a_superuser() {
    run_sql("CREATE ROLE worker_settings");
    run_sql("SET ROLE worker_settings");
    for sql in [
        "SET cubelet.auto_maintain = off",
        "SET cubelet.auto_rebuild_at = '1'",
        "SET cubelet.maintenance_max_attempts = 1",
        "SET cubelet.maintain_concurrently = off",
    ] {
        assert_sql_error(
            &sql_error(sql),
            "42501",
            &["permission denied to set parameter"],
        );
    }
    run_sql("RESET ROLE");
}

/// `maintenance_status` reads each index's counts as `index_drift`
/// does, and like it only for who may `SELECT` from the table: a role
/// that schedules its own indexes may read the schedules.
#[pg_test]
fn maintenance_status_hides_the_rows_of_unreadable_tables() {
    install_am_opclasses();
    build_index_with_drift("status_acl", 46, 100, 7);
    run_sql("SELECT cubelet.schedule_maintenance('status_acl_idx')");
    run_sql(
        r#"
            CREATE ROLE status_reader;

            GRANT USAGE ON SCHEMA cubelet TO status_reader;

            GRANT SELECT ON cubelet.index_maintenance TO status_reader
        "#,
    );
    let inserted = || {
        Spi::get_one::<i64>(
            r#"
                SELECT inserted_since_build
                FROM cubelet.maintenance_status()
                WHERE
                    index_name = 'status_acl_idx'
            "#,
        )
        .expect("one row")
    };

    run_sql("SET ROLE status_reader");
    assert_eq!(inserted(), None, "no SELECT on the table");
    run_sql("RESET ROLE");
    run_sql("GRANT SELECT ON status_acl TO status_reader");
    run_sql("SET ROLE status_reader");
    assert_eq!(inserted(), Some(7));
    run_sql("RESET ROLE");
}

/// A damaged link into another chain's page stops VACUUM's sweep: it
/// would rewrite that page as the list's own.
#[pg_test]
fn a_sweep_stops_at_a_page_of_another_chain() {
    use crate::engine::{chain::Walker, metapage, vacuum};

    install_am_opclasses();
    build_index_with_drift("sweep_foreign", 47, 2_000, 0);
    let oid = am_format_oid("sweep_foreign_idx");
    let error = error_of(move || {
        let open = open_index_oid(oid);
        let index = open.index();
        let meta = metapage::read(index);
        let heads = Walker::new(index).list_heads(&meta);
        vacuum::test_set_next_block(index, heads[0], heads[1]);
        vacuum::bulk_delete(index, &meta, |_| true);
    });
    assert_sql_error(&error, "XX002", &["not of chain"]);
}

/// The maintenance functions use no operator or type on the caller's
/// `search_path` either, though it names `pg_catalog` last; nor does
/// the refusal of a caller who does not own the table.
#[pg_test]
fn maintenance_uses_nothing_on_the_callers_search_path() {
    am_format_native("maint_path", false);
    plant_operators();
    run_sql(
        r#"
            CREATE FUNCTION planted_equal(OID, OID) RETURNS BOOLEAN
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'a planted operator ran';
            END
            $$;

            CREATE OPERATOR = (
                LEFTARG = OID,
                RIGHTARG = OID,
                FUNCTION = planted_equal
            );

            CREATE FUNCTION planted_check() RETURNS BOOLEAN
                LANGUAGE plpgsql
                AS $$
            BEGIN
                RAISE EXCEPTION 'a planted type was used';
            END
            $$;

            CREATE DOMAIN regrole AS pg_catalog.REGROLE
                CHECK (planted_check());

            CREATE ROLE maint_path_other;

            GRANT USAGE ON SCHEMA cubelet TO maint_path_other;

            SET LOCAL search_path = public, pg_catalog
        "#,
    );
    for sql in ["SELECT 1::OID = 1::OID", "SELECT 10::OID::REGROLE"] {
        let planted = sql_error(sql);
        assert!(
            planted.message.contains("planted"),
            "premise: {sql}"
        );
    }

    run_sql("SELECT cubelet.schedule_maintenance('maint_path_idx')");
    run_sql("SELECT * FROM cubelet.maintenance_status()");

    run_sql("SET ROLE maint_path_other");
    for sql in [
        "SELECT cubelet.schedule_maintenance('maint_path_idx')",
        "SELECT * FROM cubelet.index_overread('maint_path_idx')",
        "SELECT * FROM cubelet.recalibrate('maint_path_idx')",
    ] {
        assert_sql_error(
            &sql_error(sql),
            "42501",
            &["must own the table"],
        );
    }
    run_sql("RESET ROLE");
}
