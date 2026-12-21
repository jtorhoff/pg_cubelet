// ---- opclasses: restore order, repeated installs ----

/// `pg_restore` creates `pg_cubelet` before `vector`: the
/// opclasses must appear when `vector` arrives, or the dump's
/// `CREATE INDEX ... USING cubelet (embedding vector_cosine_ops)`
/// fails. They belong to the extension, so a dump leaves them out
/// and the next restore creates them again instead of meeting
/// them twice.
#[pg_test]
fn opclasses_appear_when_vector_is_created_after_pg_cubelet() {
    run_sql("DROP EXTENSION IF EXISTS vector CASCADE");
    run_sql("CREATE EXTENSION vector");

    run_sql(
        r#"
            CREATE TABLE part_c7_restore (
                id BIGINT PRIMARY KEY,
                tenant_id BIGINT NOT NULL,
                embedding VECTOR(2)
            )
        "#,
    );
    for opclass in
        ["vector_cosine_ops", "vector_l2_ops", "vector_ip_ops"]
    {
        run_fmt(
            "CREATE INDEX ON part_c7_restore USING cubelet \
             (embedding %I, tenant_id)",
            &[&opclass],
        );
    }
    let loose = Spi::get_one::<i64>(
        r#"
            SELECT COUNT(*)
            FROM
                pg_opclass AS c
            JOIN
                pg_am AS a
                ON a.oid = c.opcmethod
            WHERE
                a.amname = 'cubelet'
                AND NOT EXISTS (
                        SELECT 1
                        FROM pg_depend AS d
                        WHERE
                            d.classid = 'pg_opclass'::REGCLASS
                            AND d.objid = c.oid
                            AND d.deptype = 'e'
                    )
        "#,
    );
    assert_eq!(
        loose,
        Ok(Some(0)),
        "an opclass outside the extension would be dumped"
    );
}

/// The manual remedy can run again: only what is missing is
/// created.
#[pg_test]
fn install_opclasses_runs_twice() {
    create_extension_vector();
    // Every cubelet opclass and opfamily by OID, schema and name:
    // a drop and re-create, or a copy in another schema,
    // changes it.
    let catalog = || {
        Spi::get_one::<String>(
            r#"
                SELECT STRING_AGG(k, ',' ORDER BY k)
                FROM (
                    SELECT FORMAT('c:%s:%s.%s', c.oid,
                        c.opcnamespace::REGNAMESPACE, c.opcname) AS k
                    FROM
                        pg_opclass AS c
                    JOIN
                        pg_am AS a
                        ON a.oid = c.opcmethod
                    WHERE
                        a.amname = 'cubelet'
                    UNION ALL
                    SELECT FORMAT('f:%s:%s.%s', f.oid,
                        f.opfnamespace::REGNAMESPACE, f.opfname)
                    FROM
                        pg_opfamily AS f
                    JOIN
                        pg_am AS a
                        ON a.oid = f.opfmethod
                    WHERE
                        a.amname = 'cubelet'
                ) AS s
            "#,
        )
        .expect("read the cubelet opclasses")
        .unwrap_or_default()
    };
    // `CREATE EXTENSION vector` installed them already: take one
    // away so the first run has something to create.
    let has_l2_opclass = |catalog: &str| {
        catalog.split(',').any(|k| {
            k.starts_with("c:") && k.ends_with(".vector_l2_ops")
        })
    };
    let before = catalog();
    run_sql(
        "ALTER EXTENSION pg_cubelet DROP OPERATOR CLASS \
         vector_l2_ops USING cubelet",
    );
    run_sql("DROP OPERATOR CLASS vector_l2_ops USING cubelet");
    assert!(!has_l2_opclass(&catalog()), "dropped");

    run_sql("SELECT cubelet._install_opclasses()");
    let once = catalog();
    assert!(has_l2_opclass(&once), "re-created: {once}");
    assert_ne!(once, before, "re-created under a new OID");
    run_sql("SELECT cubelet._install_opclasses()");
    assert_eq!(catalog(), once, "the second run must create nothing");
}

/// Each vector opclass orders by pgvector's operator for its
/// metric: a swapped one would order by the wrong distance.
#[pg_test]
fn vector_opclasses_order_by_their_metrics_operator() {
    create_extension_vector();
    let pairs = Spi::get_one::<String>(
        r#"
            SELECT STRING_AGG(k, ',' ORDER BY k)
            FROM (
                SELECT c.opcname || ' ' || o.oprname AS k
                FROM
                    pg_opclass AS c
                JOIN
                    pg_am AS a
                    ON a.oid = c.opcmethod
                JOIN
                    pg_type AS t
                    ON t.oid = c.opcintype
                JOIN
                    pg_amop AS m
                    ON m.amopfamily = c.opcfamily
                    AND m.amopstrategy = 1
                JOIN
                    pg_operator AS o
                    ON o.oid = m.amopopr
                WHERE
                    a.amname = 'cubelet'
                    AND t.typname IN ('vector', 'halfvec')
            ) AS s
        "#,
    );
    assert_eq!(
        pairs.ok().flatten().as_deref(),
        Some(concat!(
            "halfvec_cosine_ops <=>,halfvec_ip_ops <#>,",
            "halfvec_l2_ops <->,vector_cosine_ops <=>,",
            "vector_ip_ops <#>,vector_l2_ops <->",
        ))
    );
}

/// An `ALTER EXTENSION vector`, such as the update to 0.7.0 that
/// brings `halfvec`, installs what is missing. The test server has
/// one pgvector version: an `ADD` stands in for the `UPDATE`.
#[pg_test]
fn opclasses_appear_when_vector_is_altered() {
    create_extension_vector();
    let has_opclass = || {
        Spi::get_one::<bool>(
            r#"
                SELECT EXISTS (
                    SELECT 1
                    FROM
                        pg_opclass AS c
                    JOIN
                        pg_am AS a
                        ON a.oid = c.opcmethod
                    WHERE
                        a.amname = 'cubelet'
                        AND c.opcname = 'halfvec_l2_ops'
                )
            "#,
        )
        .expect("look up the opclass")
        .unwrap_or(false)
    };
    run_sql(
        "ALTER EXTENSION pg_cubelet DROP OPERATOR CLASS \
         halfvec_l2_ops USING cubelet",
    );
    run_sql("DROP OPERATOR CLASS halfvec_l2_ops USING cubelet");
    assert!(!has_opclass(), "dropped");

    run_sql(
        r#"
            CREATE FUNCTION altered_vector() RETURNS INTEGER
                LANGUAGE sql
                AS 'SELECT 1'
        "#,
    );
    run_sql("ALTER EXTENSION vector ADD FUNCTION altered_vector ()");
    assert!(has_opclass(), "re-created");
}
