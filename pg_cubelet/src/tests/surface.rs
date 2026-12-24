#[pg_test]
fn public_objects_carry_a_comment() {
    // Every non-underscore function and relation in schema
    // cubelet: comments.rs plus the upgrade script.
    let missing = Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT kind || ' ' || name AS object
                    FROM (
                        SELECT
                            'function' AS kind,
                            p.oid::REGPROCEDURE::TEXT AS name,
                            obj_description(p.oid,
                                'pg_proc') AS comment
                        FROM
                            pg_catalog.pg_proc AS p
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = p.pronamespace
                        WHERE
                            n.nspname = 'cubelet'
                            AND LEFT(p.proname, 1) <> '_'
                        UNION ALL
                        SELECT
                            'relation',
                            c.relname::TEXT,
                            obj_description(c.oid, 'pg_class')
                        FROM
                            pg_catalog.pg_class AS c
                        JOIN
                            pg_catalog.pg_namespace AS n
                            ON n.oid = c.relnamespace
                        WHERE
                            n.nspname = 'cubelet'
                            AND c.relkind IN ('r', 'v', 'm')
                            AND LEFT(c.relname, 1) <> '_'
                    ) AS o
                    WHERE
                        COALESCE(btrim(comment), '') = ''
                    ORDER BY 1
                "#,
                None,
                &[],
            )
            .expect("select uncommented objects")
            .map(|row| {
                row.get_by_name::<String, _>("object")
                    .expect("get object")
                    .expect("object is NOT NULL")
            })
            .collect::<Vec<_>>()
    });
    assert!(
        missing.is_empty(),
        "public objects without a COMMENT (add one to comments.rs \
         and the upgrade script): {missing:?}"
    );
    let doctor = Spi::get_one::<String>(
        "SELECT obj_description('cubelet.doctor()'::REGPROCEDURE, \
         'pg_proc')",
    )
    .expect("obj_description")
    .expect("doctor has a comment");
    assert!(doctor.starts_with("Setup and health check"), "{doctor}");
    let commented = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM
                pg_catalog.pg_description AS d
            JOIN
                pg_catalog.pg_proc AS p
                ON p.oid = d.objoid
                AND d.classoid = 'pg_catalog.pg_proc'::REGCLASS
            JOIN
                pg_catalog.pg_namespace AS n
                ON n.oid = p.pronamespace
            WHERE
                n.nspname = 'cubelet'
        "#,
    )
    .expect("count")
    .expect("count is NOT NULL");
    assert!(
        commented >= 10,
        "{commented} commented functions in schema cubelet"
    );
    // Gone with the degraded mode of older formats.
    assert_eq!(
        Spi::get_one::<bool>(
            "SELECT to_regproc('cubelet.reindex_native_indexes') \
             IS NULL"
        ),
        Ok(Some(true))
    );
}

#[pg_test]
fn guc_defaults() {
    assert_eq!(
        Spi::get_one::<String>(
            "SHOW cubelet.maintenance_max_attempts"
        )
        .expect("SHOW maintenance_max_attempts"),
        Some("10".to_string())
    );
    // `worker_enabled` defaults to `true`, but the test cluster boots
    // it `off` (`pg_test::postgresql_conf_options`); this checks the
    // override took.
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.worker_enabled")
            .expect("SHOW worker_enabled"),
        Some("off".to_string())
    );
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.worker_naptime_ms")
            .expect("SHOW worker_naptime_ms"),
        Some("2000".to_string())
    );
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.databases")
            .expect("SHOW databases"),
        Some(String::new())
    );

    for guc in ["auto_maintain", "maintain_concurrently"] {
        assert_eq!(
            Spi::get_one_with_args::<String>(
                "SELECT pg_catalog.current_setting($1)",
                &[format!("cubelet.{guc}").into()],
            )
            .expect("SHOW"),
            Some("on".to_string()),
            "cubelet.{guc}"
        );
    }
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.auto_rebuild_at")
            .expect("SHOW auto_rebuild_at"),
        Some("100000, 1000000".to_string())
    );
}

/// `cubelet.auto_rebuild_at` takes a list of row counts, or none.
#[pg_test]
fn auto_rebuild_at_takes_sizes_only() {
    for list in ["50000", " 1 ,2", ""] {
        run_sql(&format_sql(
            "SET cubelet.auto_rebuild_at = %L",
            &[&list],
        ));
    }
    let error = sql_error("SET cubelet.auto_rebuild_at = '100k'");
    assert_eq!(error.sqlstate, "22023", "{error:?}");
    assert!(
        error.detail.as_deref().is_some_and(|d| d.contains("row")),
        "{error:?}"
    );
}

/// Only the worker reads `cubelet.maintain_concurrently`: a
/// database owner must not make it block writes to other roles'
/// tables.
#[pg_test]
fn maintain_concurrently_is_superuser_only() {
    Spi::run("CREATE ROLE guc_non_superuser").expect("create role");
    let error = error_of(|| {
        Spi::run("SET ROLE guc_non_superuser").expect("SET ROLE");
        Spi::run("SET cubelet.maintain_concurrently = off")
            .expect("should raise ERROR");
    });
    assert_eq!(error.sqlstate, "42501", "{error:?}");
}
