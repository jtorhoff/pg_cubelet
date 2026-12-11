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
                            obj_description(p.oid, 'pg_proc') AS
                                comment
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
        commented >= 11,
        "{commented} commented functions in schema cubelet"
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
    // `cubelet.worker_naptime_ms`/`cubelet.databases` reflect
    // their coded defaults (2000/'') — nothing in
    // `postgresql_conf_options` overrides
    // either. `cubelet.worker_enabled`'s coded default is `true`,
    // but this test cluster's own conf pins it `off` (see
    // `pg_test::postgresql_conf_options`'s rustdoc) so the
    // launcher never races these deterministic tests —
    // this asserts *that* override took, not the GUC's
    // own compiled-in default.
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
}
