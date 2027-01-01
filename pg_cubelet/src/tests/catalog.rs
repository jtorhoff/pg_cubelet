// ---- catalog lookups (syscache) ----

/// A dropped column is skipped, not the end of the table: the lookups
/// and a build see the columns after it.
#[pg_test]
fn catalog_lookups_skip_a_dropped_column() {
    install_am_opclasses();
    run_sql(
        r#"
            CREATE TABLE cat_drop (
                id INTEGER,
                gone TEXT,
                label TEXT,
                embedding VECTOR(3)
            )
        "#,
    );
    run_sql("ALTER TABLE cat_drop DROP COLUMN gone");
    let relid = crate::pg::relation_oid(
        "cat_drop",
        crate::pg::schema_oid("public").expect("public"),
    )
    .expect("table");

    let columns: Vec<_> = crate::catalog::all_columns(relid)
        .into_iter()
        .map(|c| (c.name, c.attnum, c.type_name))
        .collect();
    assert_eq!(
        columns,
        [
            ("id".to_string(), 1, "int4".to_string()),
            ("label".to_string(), 3, "text".to_string()),
            ("embedding".to_string(), 4, "vector".to_string()),
        ]
    );
    assert!(crate::pg::attribute_by_name(relid, "gone").is_none());
    // The dropped column's row survives under this name.
    let dropped = "........pg.dropped.2........";
    assert!(crate::pg::attribute_by_name(relid, dropped).is_none());
    assert_eq!(crate::catalog::column_storage(relid, dropped), None);
    assert!(crate::pg::attribute_by_name(relid, "ctid").is_none());
    let columns = crate::catalog::all_columns(relid);
    assert_eq!(columns[2].vector_dimension(), 3);
    let storage = Spi::get_one::<String>(
        r#"
            SELECT attstorage::TEXT
            FROM pg_attribute
            WHERE
                attrelid = 'cat_drop'::REGCLASS
                AND attname = 'embedding'
        "#,
    )
    .expect("attstorage")
    .and_then(|s| s.chars().next());
    assert_eq!(
        crate::catalog::column_storage(relid, "embedding"),
        storage
    );
    assert_eq!(
        crate::catalog::resolve_table_name(relid),
        Some(("public".to_string(), "cat_drop".to_string()))
    );
    assert_eq!(
        crate::catalog::has_select_privilege(relid),
        Some(true)
    );
    assert!(crate::catalog::pgvector_namespace().is_ok());

    run_sql(
        r#"
            INSERT INTO cat_drop
            SELECT
                i,
                'a',
                ARRAY[i, 1, 2]::REAL[]::VECTOR
            FROM GENERATE_SERIES(1, 20) AS i
        "#,
    );
    run_sql(
        "CREATE INDEX cat_drop_idx ON cat_drop USING cubelet \
         (embedding vector_l2_ops, label)",
    );
    let index = crate::pg::relation_oid(
        "cat_drop_idx",
        crate::pg::schema_oid("public").expect("public"),
    )
    .expect("index");
    assert_eq!(
        crate::catalog::index_first_opclass_name(index).as_deref(),
        Some("vector_l2_ops")
    );
    assert_eq!(crate::catalog::index_first_opclass_name(relid), None);

    run_sql("CREATE ROLE cat_reader");
    run_sql("SET ROLE cat_reader");
    let readable = crate::catalog::has_select_privilege(relid);
    run_sql("RESET ROLE");
    assert_eq!(readable, Some(false));
    run_sql("GRANT SELECT ON cat_drop TO cat_reader");
    run_sql("SET ROLE cat_reader");
    let readable = crate::catalog::has_select_privilege(relid);
    run_sql("RESET ROLE");
    assert_eq!(readable, Some(true));

    run_sql("DROP TABLE cat_drop");
    assert_eq!(crate::catalog::resolve_table_name(relid), None);
    assert_eq!(crate::catalog::has_select_privilege(relid), None);
}
