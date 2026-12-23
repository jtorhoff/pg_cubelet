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

/// Every cubelet operator class and family, with its schema and
/// whether it belongs to the extension.
fn cubelet_opclasses() -> Vec<String> {
    Spi::get_one::<Vec<String>>(
        r#"
            SELECT ARRAY_AGG(FORMAT('%s %s %s', o.type, o.identity,
                d.objid IS NOT NULL) ORDER BY o.type, o.identity)
            FROM
                (
                SELECT
                    'pg_opclass'::REGCLASS AS classid,
                    oid,
                    opcmethod AS am
                FROM pg_opclass
                UNION ALL
                SELECT
                    'pg_opfamily'::REGCLASS,
                    oid,
                    opfmethod
                FROM pg_opfamily
            ) AS c
            JOIN
                pg_am AS a
                ON a.oid = c.am
            CROSS JOIN
                LATERAL pg_identify_object(c.classid, c.oid, 0) AS o
            LEFT JOIN
                pg_depend AS d
                ON d.classid = c.classid
                AND d.objid = c.oid
                AND d.deptype = 'e'
            WHERE
                a.amname = 'cubelet'
        "#,
    )
    .expect("read the cubelet opclasses")
    .expect("there are some")
}

/// Drops operator class `name`, a member of the extension.
fn drop_opclass(name: &str) {
    for template in [
        "ALTER EXTENSION pg_cubelet DROP OPERATOR CLASS %I USING \
         cubelet",
        "DROP OPERATOR CLASS %I USING cubelet",
    ] {
        run_fmt(template, &[&name]);
    }
}

/// The remedy run by a superuser whose `search_path` lacks the
/// extension's schema creates what is missing there, not in their
/// first schema, and nothing twice.
#[pg_test]
fn install_opclasses_creates_them_in_the_extensions_schema() {
    create_extension_vector();
    let before = cubelet_opclasses();
    for opclass in [
        "vector_l2_ops",
        "int2_ops",
        "int4_ops",
        "int8_ops",
        "text_ops",
    ] {
        drop_opclass(opclass);
    }
    for sql in [
        "ALTER EXTENSION pg_cubelet DROP OPERATOR FAMILY \
         integer_ops USING cubelet",
        "DROP OPERATOR FAMILY integer_ops USING cubelet",
        "CREATE SCHEMA elsewhere",
        "SET LOCAL search_path = elsewhere",
    ] {
        run_sql(sql);
    }
    assert_ne!(cubelet_opclasses(), before, "dropped");

    run_sql("SELECT cubelet._install_opclasses()");
    assert_eq!(cubelet_opclasses(), before);
    run_sql("SELECT cubelet._install_opclasses()");
    assert_eq!(cubelet_opclasses(), before);
}

/// `cubelet.create_index` finds its operator class when the
/// extension's schema is not on the caller's `search_path`.
#[pg_test]
fn create_index_needs_no_search_path_to_the_extension() {
    create_extension_vector();
    for sql in [
        "CREATE SCHEMA app",
        r#"
            CREATE TABLE app.items (
                id BIGINT PRIMARY KEY,
                embedding public.VECTOR(4),
                tenant INTEGER
            )
        "#,
        "SET LOCAL search_path = app",
        "SELECT cubelet.create_index('items', 'embedding', \
         filter_column => 'tenant')",
    ] {
        run_sql(sql);
    }
    assert_eq!(
        create_index_shape("app.items_embedding_cubelet_idx"),
        ("vector_cosine_ops".to_string(), Some("tenant".to_string()))
    );
}

/// The same with the extension installed in a schema of its own, on
/// nobody's `search_path`, and pgvector after it.
#[pg_test]
fn the_extension_works_from_a_schema_of_its_own() {
    let db = "cubelet_own_schema";
    let conninfo = concurrent_db(db);
    for sql in [
        "DROP EXTENSION pg_cubelet",
        "DROP EXTENSION vector",
        "CREATE SCHEMA ext",
        "CREATE EXTENSION pg_cubelet SCHEMA ext",
        "CREATE EXTENSION vector",
        r#"
            CREATE TABLE items (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(4)
            )
        "#,
        "DO $$ BEGIN PERFORM cubelet.create_index('items', \
         'embedding'); END $$",
    ] {
        dblink_exec(&conninfo, sql);
    }
    let elsewhere = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM
                pg_opclass AS c
            JOIN
                pg_am AS a
                ON a.oid = c.opcmethod
            WHERE
                a.amname = 'cubelet'
                AND c.opcnamespace <> 'ext'::REGNAMESPACE
        "#,
    );
    let not_ok = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM cubelet.doctor()
            WHERE
                check_name = 'operator_classes'
                AND status <> 'ok'
        "#,
    );
    split_drop_db(db);
    assert_eq!((elsewhere, not_ok), (0, 0));
}

/// The doctor looks where `cubelet.create_index` does: an operator
/// class of that name in another schema is no substitute. The remedy
/// leaves that one out of the extension.
#[pg_test]
fn doctor_misses_an_opclass_outside_the_extensions_schema() {
    create_extension_vector();
    drop_opclass("vector_l2_ops");
    run_sql("CREATE SCHEMA elsewhere");
    run_sql(
        "CREATE OPERATOR CLASS elsewhere.vector_l2_ops FOR TYPE \
         vector USING cubelet AS OPERATOR 1 <-> (vector, vector) FOR \
         ORDER BY float_ops",
    );

    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "operator_classes");
    assert_eq!(
        (status.as_str(), detail.as_str()),
        ("fail", "missing: vector_l2_ops")
    );
    assert!(
        hint.is_some_and(|h| h.contains("_install_opclasses()")),
        "names the remedy"
    );

    run_sql("SELECT cubelet._install_opclasses()");
    let all = cubelet_opclasses();
    for (schema, member) in [("public", "t"), ("elsewhere", "f")] {
        for kind in ["class", "family"] {
            let object = format!(
                "operator {kind} {schema}.vector_l2_ops USING \
                 cubelet {member}"
            );
            assert!(all.contains(&object), "{object}: {all:?}");
        }
    }
}

/// The default index name of a long table name keeps the column and
/// the suffix, so the table's own name is not taken again and two
/// columns get two names.
#[pg_test]
fn create_index_names_the_indexes_of_a_long_table_apart() {
    create_extension_vector();
    let table = "t".repeat(63);
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                title_embedding VECTOR(4),
                body_embedding VECTOR(4)
            )
        "#,
        &[&table],
    );
    for column in ["title_embedding", "body_embedding"] {
        Spi::run_with_args(
            "SELECT cubelet.create_index($1::REGCLASS, $2)",
            &[table.as_str().into(), column.into()],
        )
        .expect("create the index");
    }

    let names = Spi::get_one_with_args::<Vec<String>>(
        r#"
            SELECT ARRAY_AGG(c.relname::TEXT ORDER BY c.relname)
            FROM
                pg_index AS i
            JOIN
                pg_class AS c
                ON c.oid = i.indexrelid
            WHERE
                i.indrelid = $1::REGCLASS
                AND NOT i.indisprimary
        "#,
        &[table.as_str().into()],
    )
    .expect("read the index names")
    .expect("two indexes");
    assert_eq!(names.len(), 2, "{names:?}");
    assert!(names[0].contains("t_title_embedding_"), "{names:?}");
    assert!(names[1].contains("t_body_embedding_"), "{names:?}");
}
