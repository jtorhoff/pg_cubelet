// =========================================================================
// Composite filter key + two-mode filtered scan. Ground truth is
// brute-force SQL over pgvector's operator (a forced seqscan), never
// a second Rust distance implementation.
// =========================================================================

/// DDL-shape validation: each unsupported layout must
/// fail at `CREATE INDEX` time with an explicit, remedy-naming
/// error — never build a wrong index silently.
#[pg_test]
fn am_filtered_ddl_validation_errors() {
    install_am_opclasses();
    let table = "am_filtered_ddl";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT,
                region INTEGER,
                flag BOOLEAN
            )
        "#,
        &[&table],
    );

    // More than one filter column.
    expect_ddl_error(
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops, tenant, region)",
            &[&format!("{table}_i1"), &table],
        ),
        "at most one filter column",
    );
    // Filter column first / vector column not first.
    expect_ddl_error(
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (tenant, embedding \
             vector_l2_ops)",
            &[&format!("{table}_i2"), &table],
        ),
        "FIRST column must be the vector column",
    );
    // Expression instead of a plain filter column.
    expect_ddl_error(
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops, (tenant + 1))",
            &[&format!("{table}_i3"), &table],
        ),
        "not an expression",
    );
    // Unsupported filter type: bool has no pg_cubelet opclass at
    // all, so Postgres's own opclass resolution produces
    // the clear error before ambuild ever runs (ambuild's
    // own type check remains as the backstop for exotic
    // binary-coercible/custom-opclass cases).
    expect_ddl_error(
        &format_sql(
            "CREATE INDEX %I ON %I USING cubelet (embedding \
             vector_l2_ops, flag)",
            &[&format!("{table}_i4"), &table],
        ),
        "no default operator class",
    );
}

/// A text filter matches exact bytes, so the collation the index
/// gives its column must be deterministic, whatever the table's is:
/// the planner takes the index for a filter in the index's
/// collation. In a UTF-8 database of its own: the nondeterministic
/// ones are ICU's.
#[pg_test]
fn the_filter_check_reads_the_index_collation() {
    let db = "cubelet_filter_collation";
    let conninfo = concurrent_db_by(
        db,
        "CREATE DATABASE %I ENCODING 'UTF8' LOCALE 'C' TEMPLATE \
         template0",
    );
    dblink_exec(
        &conninfo,
        r#"
            CREATE COLLATION ci (provider = icu,
                locale = 'und-u-ks-level2', deterministic = false);

            CREATE TABLE coll (
                id BIGINT,
                plain TEXT,
                folded TEXT COLLATE ci,
                embedding VECTOR(2)
            );

            INSERT INTO coll
            SELECT
                g,
                tag,
                tag,
                ARRAY[g, 1]::VECTOR
            FROM
                GENERATE_SERIES(1, 300) AS g
            CROSS JOIN
                LATERAL (
                    SELECT (ARRAY['Acme', 'ACME', 'acme'])[1 + g % 3]
                ) AS t(tag)
        "#,
    );

    // By the index's own collation, or by the column's it takes.
    for (column, key) in
        [("plain", "plain COLLATE ci"), ("folded", "folded")]
    {
        let create = format_sql(
            "CREATE INDEX ON coll USING cubelet (embedding \
             vector_l2_ops, %s)",
            &[&key],
        );
        let there = conninfo.clone();
        let error = error_of(move || dblink_exec(&there, &create));
        assert_sql_error(
            &error,
            "0A000",
            &[
                &format!("filter column {column} of public.coll"),
                "nondeterministic collation",
            ],
        );
        assert_sql_hint(&error, "COLLATE \"C\"");
    }

    dblink_exec(
        &conninfo,
        "CREATE INDEX coll_idx ON coll USING cubelet (embedding \
         vector_l2_ops, folded COLLATE \"C\")",
    );
    let search = r#"
        SELECT id
        FROM coll
        WHERE
            folded = 'acme' COLLATE "C"
        ORDER BY embedding <-> '[1,1]'
        LIMIT 1000
    "#;
    let count_lines = |sql: String, pattern: &str| {
        Spi::get_one_with_args::<i64>(
            r#"
                SELECT COUNT(*)
                FROM dblink($1, $2) AS t(line TEXT)
                WHERE
                    line LIKE $3
            "#,
            &[conninfo.as_str().into(), sql.into(), pattern.into()],
        )
        .expect("the remote query")
        .unwrap()
    };
    let force_index = "SET enable_seqscan = off";
    let explain =
        format_sql("%s; EXPLAIN %s", &[&force_index, &search]);
    assert_eq!(count_lines(explain, "%Index Cond: (folded = %"), 1);
    let found = format_sql("%s; %s", &[&force_index, &search]);
    assert_eq!(
        count_lines(found, "%"),
        100,
        "those of the same bytes"
    );
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// Filtered or not, a build writes the one metapage layout (tag
/// 8), never pg_pinecone's 2 or 3 or a development build's 4 to
/// 7.
#[pg_test]
fn am_metapage_tag_is_8_filtered_or_not() {
    install_am_opclasses();
    let table = "am_filtered_meta_ver";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(3, 60, 8, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 4).to_string())
    });

    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_plain"), &table],
    );
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant)",
        &[&format!("{table}_filt"), &table],
    );

    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let version_of = |index: &str| -> i64 {
        Spi::get_one_with_args::<i64>(
            r#"
                SELECT get_byte(p, 24)::BIGINT + (get_byte(p,
                    25)::BIGINT << 8) + (get_byte(p,
                    26)::BIGINT << 16) + (get_byte(p,
                    27)::BIGINT << 24)
                FROM get_raw_page($1, 'main', 0) AS p
            "#,
            &[index.into()],
        )
        .expect("version tag query")
        .expect("not null")
    };
    assert_eq!(version_of(&format!("{table}_plain")), 8);
    assert_eq!(version_of(&format!("{table}_filt")), 8);
}

/// Mode L end-to-end (recall 1.0 by construction at ~1%
/// selectivity), on the HARD correlated construction: tenant ==
/// generator cluster, so each tenant's rows live in exactly one
/// vector cluster — the case where graph/probe engines strand and
/// the filter-first exact mode must win. Also covers the
/// cross-type scankey path (`int4` column, `::int8` literal).
#[pg_test]
fn am_filtered_mode_l_is_exact_at_low_selectivity() {
    install_am_opclasses();
    let table = "am_filtered_mode_l";
    let dim = 24;
    let n = 6_000;
    // == n_clusters -> 1% selectivity, fully correlated
    let n_tenants = 100;

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant INTEGER
            )
        "#,
        &[&table, &dim],
    );
    let vectors =
        deterministic_clustered_vectors(21, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 21)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    assert_filtered_plan_uses_index(
        table,
        "tenant = 7",
        &vectors[7],
        10,
    );

    for tenant in [0usize, 7, 42, 99] {
        // a row OF this tenant's cluster
        let query = &vectors[tenant + n_tenants];
        let where_sql = format_sql("tenant = %L", &[&tenant]);
        let exact =
            filtered_nearest_ids(table, &where_sql, query, 10, true);
        let approx =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            exact, approx,
            "tenant {tenant}: mode L must be exact (recall 1.0), \
             including order"
        );
        assert_eq!(
            last_scan_mode(),
            "l",
            "1% selectivity must route to mode L"
        );
    }

    // Cross-type scankey: an int8 literal against the int4 column
    // still reaches the index as an Index Cond (the
    // operator family's loose cross-type members) and
    // matches the same rows.
    assert_filtered_plan_uses_index(
        table,
        "tenant = 7::int8",
        &vectors[7],
        10,
    );
    let exact = filtered_nearest_ids(
        table,
        "tenant = 7::int8",
        &vectors[107],
        10,
        true,
    );
    let approx = filtered_nearest_ids(
        table,
        "tenant = 7::int8",
        &vectors[107],
        10,
        false,
    );
    assert_eq!(
        exact, approx,
        "cross-type equality must filter identically"
    );
}

/// Mode H end-to-end at mid selectivity (spec: recall >= 0.9 at
/// 20%+ on easy data), correlated construction (each tenant =
/// 4 whole clusters).
#[pg_test]
fn am_filtered_mode_h_recall_at_mid_selectivity() {
    install_am_opclasses();
    let table = "am_filtered_mode_h";
    let dim = 24;
    let n = 8_000;
    let n_clusters = 20;
    let n_tenants = 5; // tenant = cluster % 5 -> 20% selectivity

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors =
        deterministic_clustered_vectors(33, n, dim, n_clusters);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some(((i % n_clusters) % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 33)",
        &[&format!("{table}_idx"), &table],
    );

    assert_filtered_plan_uses_index(
        table,
        "tenant = 2",
        &vectors[2],
        10,
    );

    let num_queries = 10;
    let mut total_recall = 0.0;
    for qi in 0..num_queries {
        let row = qi * (n / num_queries) + 3;
        let tenant = (row % n_clusters) % n_tenants;
        let query = &vectors[row];
        let where_sql = format_sql("tenant = %L", &[&tenant]);
        let exact: std::collections::HashSet<i64> =
            filtered_nearest_ids(table, &where_sql, query, 10, true)
                .into_iter()
                .collect();
        let approx: std::collections::HashSet<i64> =
            filtered_nearest_ids(table, &where_sql, query, 10, false)
                .into_iter()
                .collect();
        assert_eq!(
            last_scan_mode(),
            "h",
            "20% selectivity must route to mode H"
        );
        total_recall +=
            exact.intersection(&approx).count() as f64 / 10.0;
    }
    let mean_recall = total_recall / num_queries as f64;
    // Visible under `--nocapture` — the measured number behind
    // the bar, for benchmark bookkeeping.
    eprintln!(
        "pg_cubelet: filtered mode-H mean recall@10 = {mean_recall}"
    );
    assert!(
        mean_recall >= 0.9,
        "filtered mode-H mean recall@10 = {mean_recall}"
    );
}

/// `scan::plan::batch`: a filtered mode-H scan's default probe
/// fraction ramps above the unfiltered `4/sqrt(n_lists)`, and must
/// recall no worse than that fraction (pinned via
/// `cubelet.scan_fraction`); on this fixture, better.
///
/// Uses [`uniform_random_vectors`], not the correlated fixture:
/// this measures the nprobe/recall curve, not the filter pushdown.
/// `tenant` is a round-robin tag, enough to reach mode H.
#[pg_test]
fn am_filtered_scan_fraction_ramp_improves_recall() {
    install_am_opclasses();
    let table = "am_fraction_ramp";
    let dim = 24;
    let n = 4_000;
    // 20% selectivity per tenant -> mode H.
    let n_tenants = 5;
    // Finer than the auto `ceil(sqrt(4000))` lists, like the sweep
    // the ramp is based on.
    let n_lists: u32 = 400;

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors = uniform_random_vectors(101, n, dim);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 101, n_lists = %L)",
        &[&format!("{table}_idx"), &table, &n_lists],
    );

    // The unfiltered default at this `n_lists`.
    let old_fraction = 4.0 / (n_lists as f64).sqrt();

    // Force H so the comparison is apples-to-apples regardless of
    // the selectivity estimator's exact fraction (20% is
    // comfortably above the 0.01 default threshold anyway).
    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");

    let measure_recall = |fraction_override: Option<f64>| -> f64 {
        run_fmt(
            "SET cubelet.scan_fraction = %L",
            &[&fraction_override.unwrap_or(0.0)],
        );
        let num_queries = 8;
        let mut total_recall = 0.0;
        for qi in 0..num_queries {
            let row = qi * (n / num_queries) + 5;
            let tenant = row % n_tenants;
            let query = &vectors[row];
            let where_sql = format_sql("tenant = %L", &[&tenant]);
            let exact: std::collections::HashSet<i64> =
                filtered_nearest_ids(
                    table, &where_sql, query, 10, true,
                )
                .into_iter()
                .collect();
            let approx: std::collections::HashSet<i64> =
                filtered_nearest_ids(
                    table, &where_sql, query, 10, false,
                )
                .into_iter()
                .collect();
            assert_eq!(
                last_scan_mode(),
                "h",
                "must exercise mode H at this fraction"
            );
            total_recall +=
                exact.intersection(&approx).count() as f64 / 10.0;
        }
        total_recall / num_queries as f64
    };

    let recall_old_default = measure_recall(Some(old_fraction));
    // 0.0 = no override = today's real default
    let recall_new_default = measure_recall(None);

    Spi::run("RESET cubelet.scan_fraction")
        .expect("reset scan_fraction");
    Spi::run("SET cubelet.force_scan_mode = 'auto'")
        .expect("restore force_scan_mode");

    eprintln!(
        "pg_cubelet: scan_fraction ramp — old default \
         ({old_fraction:.4}) recall@10 = {recall_old_default}, new \
         default (ramped) recall@10 = {recall_new_default}"
    );
    assert!(
        recall_new_default >= recall_old_default,
        "the ramped default must recall at least as well as the old \
         unfiltered-tuned default: old={recall_old_default}, \
         new={recall_new_default}"
    );
    assert!(
        recall_new_default > recall_old_default,
        "expected a REAL improvement on this harder fixture, not \
         just a tie: old={recall_old_default}, \
         new={recall_new_default}"
    );
}

/// `cubelet.force_scan_mode` takes `auto`, `l` or `h` in any case,
/// and refuses anything else at `SET`, not at the next scan.
#[pg_test]
fn am_force_scan_mode_is_checked_at_set() {
    run_sql("SET cubelet.force_scan_mode = 'L'");
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.force_scan_mode"),
        Ok(Some("l".to_string()))
    );
    let error = sql_error("SET cubelet.force_scan_mode = 'x'");
    assert_sql_error(&error, "22023", &["cubelet.force_scan_mode"]);
    assert_sql_hint(&error, "auto, l, h");
    run_sql("RESET cubelet.force_scan_mode");
}

/// The mode boundary is the `cubelet.mode_l_threshold` GUC, and
/// `cubelet.force_scan_mode` overrides the estimator outright
/// (the documented fallback if the stats sketch misleads) —
/// both observable via `cubelet.last_scan_mode()`.
#[pg_test]
fn am_filtered_mode_boundary_and_force_override() {
    install_am_opclasses();
    let table = "am_filtered_boundary";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 5; // 20% each

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors = deterministic_clustered_vectors(44, n, dim, 15);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 44)",
        &[&format!("{table}_idx"), &table],
    );

    let query = &vectors[123];
    let run = |k: usize| {
        let _ = filtered_nearest_ids(
            table,
            "tenant = 3",
            query,
            k,
            false,
        );
    };

    // Default threshold (0.01) vs a 20% tenant: mode H.
    run(10);
    assert_eq!(last_scan_mode(), "h");

    // Threshold above the true fraction: mode L.
    Spi::run("SET cubelet.mode_l_threshold = 0.5")
        .expect("set threshold");
    run(10);
    assert_eq!(
        last_scan_mode(),
        "l",
        "raising the threshold must flip to L"
    );
    Spi::run("RESET cubelet.mode_l_threshold")
        .expect("restore threshold");

    // Forced modes win regardless of the estimate/threshold.
    Spi::run("SET cubelet.force_scan_mode = 'l'").expect("force l");
    run(10);
    assert_eq!(last_scan_mode(), "l");
    // Forced L is the exact mode — results must equal ground
    // truth even at 20% selectivity.
    let exact =
        filtered_nearest_ids(table, "tenant = 3", query, 10, true);
    Spi::run("SET cubelet.force_scan_mode = 'l'")
        .expect("force l again");
    let forced_l =
        filtered_nearest_ids(table, "tenant = 3", query, 10, false);
    assert_eq!(exact, forced_l, "forced mode L must be exact");

    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");
    Spi::run("SET cubelet.mode_l_threshold = 1.0")
        .expect("threshold that would say L");
    run(10);
    assert_eq!(
        last_scan_mode(),
        "h",
        "force_scan_mode must beat the threshold"
    );
    Spi::run("SET cubelet.force_scan_mode = 'auto'")
        .expect("restore force");
    Spi::run("RESET cubelet.mode_l_threshold")
        .expect("restore threshold");
}

/// Text filter values are stored as hashes, so matches are candidates
/// until the executor rechecks the qual (`xs_recheck`). With values
/// duplicated across rows (a real FNV collision can't be built) the
/// recheck must pass everything through and never leak another
/// tenant's row.
#[pg_test]
fn am_filtered_text_filter_matches_exactly_with_recheck() {
    install_am_opclasses();
    let table = "am_filtered_text";
    let dim = 16;
    let n = 4_000;
    let n_tenants = 50; // 2% each

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant TEXT
            )
        "#,
        &[&table, &dim],
    );
    let vectors =
        deterministic_clustered_vectors(55, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some(format!("tenant-{}", i % n_tenants))
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 55)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    assert_filtered_plan_uses_index(
        table,
        "tenant = 'tenant-7'",
        &vectors[7],
        10,
    );

    for t in [0usize, 7, 49] {
        let where_sql =
            format_sql("tenant = %L", &[&format!("tenant-{t}")]);
        let query = &vectors[t + n_tenants];
        let exact =
            filtered_nearest_ids(table, &where_sql, query, 10, true);
        let approx =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            exact, approx,
            "tenant-{t}: text mode L must be exact"
        );
        assert_eq!(last_scan_mode(), "l");
    }

    // Mode H with a text filter: approximate recall, but the hash
    // match
    // + executor recheck must still never return a wrong-tenant row.
    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");
    let approx = filtered_nearest_ids(
        table,
        "tenant = 'tenant-7'",
        &vectors[57],
        25,
        false,
    );
    assert_eq!(last_scan_mode(), "h");
    Spi::run("SET cubelet.force_scan_mode = 'auto'")
        .expect("restore force");
    assert!(!approx.is_empty(), "mode H must find same-tenant rows");

    for id in &approx {
        let tenant: String = Spi::get_one_with_args::<String>(
            &format_sql(
                r#"
                    SELECT tenant
                    FROM %I
                    WHERE
                        id = $1
                "#,
                &[&table],
            ),
            &[(*id).into()],
        )
        .expect("tenant lookup")
        .expect("tenant not null");
        assert_eq!(
            tenant, "tenant-7",
            "row {id} leaked through the text filter"
        );
    }
}

/// NULL filter values: never match an equality scankey (SQL
/// semantics), but the rows stay fully indexed and searchable
/// without a filter.
#[pg_test]
fn am_filtered_null_filter_values() {
    install_am_opclasses();
    let table = "am_filtered_nulls";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 50;

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors =
        deterministic_clustered_vectors(66, n, dim, n_tenants);
    // Every 10th row has a NULL tenant.
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        if i % 10 == 0 {
            None
        } else {
            Some((i % n_tenants).to_string())
        }
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 66)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    // Filtered: exact match against ground truth (which excludes
    // NULLs by SQL semantics) in both modes.
    let query = &vectors[57]; // tenant 7 (57 % 10 != 0)
    let exact =
        filtered_nearest_ids(table, "tenant = 7", query, 10, true);
    let approx =
        filtered_nearest_ids(table, "tenant = 7", query, 10, false);
    assert_eq!(exact, approx, "NULL tenants must never match mode L");
    assert_eq!(last_scan_mode(), "l");
    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");
    let approx_h =
        filtered_nearest_ids(table, "tenant = 7", query, 25, false);
    Spi::run("SET cubelet.force_scan_mode = 'auto'")
        .expect("restore force");
    let null_ids: std::collections::HashSet<i64> = (0..n as i64)
        .filter(|i| i % 10 == 0)
        .map(|i| i + 1)
        .collect();
    assert!(
        approx_h.iter().all(|id| !null_ids.contains(id)),
        "NULL tenants must never match mode H either"
    );

    // Unfiltered search on the same index: a NULL-tenant row is
    // still indexed and findable (its own vector's top-1
    // is itself).
    let null_row = 40usize; // id 41, tenant NULL
    let top1 = nearest_ids(table, &vectors[null_row], 1, false);
    assert_eq!(
        top1,
        vec![null_row as i64 + 1],
        "a NULL-tenant row must stay searchable without a filter"
    );
}

/// A filter key that is NULL only when the scan starts matches no
/// row: read as the number 0, it would return tenant 0's rows, which
/// nothing checks again.
#[pg_test]
fn a_filter_key_null_at_run_time_matches_no_row() {
    install_am_opclasses();
    let table = "null_key";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(16),
                tenant BIGINT
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(67, 1_000, 16, 5);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % 5 != 4).then(|| (i % 5).to_string())
    });
    run_fmt(
        "CREATE INDEX null_key_idx ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100)",
        &[&table],
    );
    run_fmt(
        r#"
            PREPARE by_tenant (BIGINT) AS
            SELECT id
            FROM %I
            WHERE
                tenant = $1
            ORDER BY embedding <-> %L
            LIMIT 10
        "#,
        &[&table, &vector_literal(&vectors[0])],
    );
    run_sql("SET plan_cache_mode = force_generic_plan");
    run_sql("SET enable_seqscan = OFF");
    let subquery = format_sql(
        r#"
            SELECT id
            FROM %I
            WHERE
                tenant = (SELECT NULL::BIGINT)
            ORDER BY embedding <-> %L
            LIMIT 10
        "#,
        &[&table, &vector_literal(&vectors[0])],
    );

    for mode in ["l", "h"] {
        run_fmt("SET cubelet.force_scan_mode = %L", &[&mode]);
        for (sql, rows) in [
            ("EXECUTE by_tenant(0)", 10),
            ("EXECUTE by_tenant(NULL)", 0),
            (&subquery, 0),
        ] {
            let plan = explain_lines(sql).join("\n");
            assert!(plan.contains("null_key_idx"), "{plan}");
            assert_eq!(rq_ids(sql).len(), rows, "{mode}: {sql}");
        }
    }
}

/// A flat index with a filter column is exact: its list keeps the
/// filter values, and every match is rescored.
#[pg_test]
fn am_filtered_flat_bootstrap_is_exact() {
    install_am_opclasses();
    let table = "am_filtered_flat";
    let dim = 12;
    let n = 400; // below the default small_n_threshold

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors = deterministic_clustered_vectors(77, n, dim, 8);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        if i % 20 == 0 {
            None
        } else {
            Some((i % 10).to_string())
        }
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant)",
        &[&format!("{table}_idx"), &table],
    );

    assert_filtered_plan_uses_index(
        table,
        "tenant = 3",
        &vectors[3],
        10,
    );

    for t in [1usize, 3, 9] {
        let query = &vectors[t + 10];
        let where_sql = format_sql("tenant = %L", &[&t]);
        let exact =
            filtered_nearest_ids(table, &where_sql, query, 10, true);
        let approx =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            exact, approx,
            "tenant {t}: flat filtered scan must be exact"
        );
        assert_eq!(last_scan_mode(), "l");
    }

    // Without a key the NULL tenants' rows are there too.
    let mut all = nearest_ids(table, &vectors[0], n, false);
    assert_eq!(last_scan_mode(), "l");
    all.sort_unstable();
    assert_eq!(all, (1..=n as i64).collect::<Vec<_>>());
}

/// VACUUM's list-page sweep on format-v3 pages: surviving records
/// must keep their filter values byte-identical (a compaction
/// that shifted the filter arrays out of step with the TIDs
/// would silently misfilter every later scan), dead records
/// must stop matching.
#[pg_test]
fn am_filtered_vacuum_sweep_preserves_filter_values() {
    install_am_opclasses();
    let table = "am_filtered_vacuum";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 50;

    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&table, &dim],
    );
    let vectors =
        deterministic_clustered_vectors(88, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 88)",
        &[&format!("{table}_idx"), &table],
    );
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    // Mark every 100th row dead (ids 1, 101, ...), WITHOUT
    // deleting the heap rows — isolating the index's own
    // purge exactly like
    // `am_vacuum_sweep_removes_marked_dead_entries_from_list_pages`.
    let dead_ids: Vec<i64> = (1..=n as i64).step_by(100).collect();
    let ctids = ctid_map(table);
    let dead_set: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = dead_ids
        .iter()
        .map(|id| {
            let raw =
                ctids.get(&id.to_string()).expect("ctid for dead id");
            let (block, offset) =
                raw.split_once(':').expect("block:offset");
            (
                block.parse::<pg_sys::BlockNumber>().unwrap(),
                offset.parse::<pg_sys::OffsetNumber>().unwrap(),
            )
        })
        .collect();
    let expected_dead = dead_set.len() as u64;

    let index_oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[format!("{table}_idx").into()],
    )
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(
            !meta.is_flat(),
            "fixture sanity: clustered path required"
        );
        assert!(
            meta.has_filter(),
            "fixture sanity: filtered index required"
        );
        let stats = crate::engine::vacuum::bulk_delete(
            index,
            &meta,
            crate::engine::vacuum::dead_set_predicate(dead_set),
        );
        drop(index_open);
        stats
    };
    assert_eq!(sweep.dead, expected_dead);
    assert_eq!(sweep.live, n as u64 - expected_dead);

    // Dead id 101 (tenant 0): its own vector no longer surfaces
    // it via the filtered scan; surviving tenant-0 rows
    // still filter exactly.
    let dead_row = 100usize; // id 101, tenant 100 % 50 = 0
    let approx = filtered_nearest_ids(
        table,
        "tenant = 0",
        &vectors[dead_row],
        25,
        false,
    );
    assert_eq!(last_scan_mode(), "l");
    assert!(
        !approx.contains(&101),
        "swept entry must be gone from filtered results: {approx:?}"
    );
    assert!(
        approx.iter().all(|id| (*id - 1) % n_tenants as i64 == 0),
        "every surviving result must still carry tenant 0: \
         {approx:?}"
    );
    // And a live tenant-0 row is still its own filtered top-1.
    // id 151, tenant 0, not in the dead set
    let live_row = 150usize;
    let top1 = filtered_nearest_ids(
        table,
        "tenant = 0",
        &vectors[live_row],
        1,
        false,
    );
    assert_eq!(top1, vec![live_row as i64 + 1]);
}

/// A pure equality query (no ORDER BY) must never be served — or
/// errored — by a pg_cubelet index: `amcostestimate` disables
/// orderby-less paths (rows with a NULL vector aren't in the
/// index, so a keys-only index scan would silently lose
/// them), leaving the planner on the seqscan
/// even when `enable_seqscan = off` makes both paths penalized.
#[pg_test]
fn am_filtered_keys_only_query_never_uses_the_pg_cubelet_index() {
    install_am_opclasses();
    let table = "am_filtered_keys_only";
    run_fmt(
        r#"
            CREATE TABLE %I (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#,
        &[&table],
    );
    let vectors = deterministic_clustered_vectors(99, 200, 8, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        Some((i % 4).to_string())
    });
    // The row a keys-only pg_cubelet scan would silently lose:
    // NULL vector, matching tenant.
    run_fmt(
        r#"
            INSERT INTO %I (id, embedding, tenant)
            VALUES
                (9001, NULL, 3)
        "#,
        &[&table],
    );
    run_fmt(
        "CREATE INDEX %I ON %I USING cubelet (embedding \
         vector_l2_ops, tenant) WITH (small_n_threshold = 100, seed \
         = 99)",
        &[&format!("{table}_idx"), &table],
    );

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %I
            WHERE
                tenant = 3
        "#,
        &[&table],
    ))
    .join("\n");
    assert!(
        !plan.contains(&format!("{table}_idx")),
        "a keys-only plan must not use the pg_cubelet index: {plan}"
    );
    let ids: Vec<i64> = Spi::connect(|client| {
        client
            .select(
                &format_sql(
                    r#"
                        SELECT id
                        FROM %I
                        WHERE
                            tenant = 3
                        ORDER BY id
                    "#,
                    &[&table],
                ),
                None,
                &[],
            )
            .expect("keys-only query")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    assert!(
        ids.contains(&9001),
        "the NULL-vector row must survive a keys-only query: {ids:?}"
    );
}

/// The unfiltered path through a FILTERED index behaves
/// exactly like an unfiltered one: filter arrays are skipped,
/// never read, and recall matches the unfiltered baseline on
/// the same data/seed.
#[pg_test]
fn am_filtered_index_unfiltered_scan_matches_plain_index() {
    install_am_opclasses();
    let dim = 24;
    let n = 5_000;
    let vectors = deterministic_clustered_vectors(111, n, dim, 20);

    let mk = |table: &str, with_filter: bool| {
        run_fmt(
            r#"
                CREATE TABLE %I (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR(%L),
                    tenant BIGINT
                )
            "#,
            &[&table, &dim],
        );
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            Some((i % 10).to_string())
        });
        let cols = if with_filter {
            "(embedding vector_l2_ops, tenant)"
        } else {
            "(embedding vector_l2_ops)"
        };
        run_fmt(
            "CREATE INDEX %I ON %I USING cubelet \
             %s WITH (small_n_threshold = 100, seed = 111)",
            &[&format!("{table}_idx"), &table, &cols],
        );
    };
    mk("am_unfilt_plain", false);
    mk("am_unfilt_filt", true);

    // Same seed + same data -> identical projector/k-means state,
    // so an UNFILTERED query must return the identical
    // result set through both indexes (the filter arrays
    // change record layout, never membership or scoring).
    for qi in [5usize, 1234, 4321] {
        let a =
            nearest_ids("am_unfilt_plain", &vectors[qi], 10, false);
        assert_eq!(last_scan_mode(), "h");
        let b =
            nearest_ids("am_unfilt_filt", &vectors[qi], 10, false);
        assert_eq!(last_scan_mode(), "h");
        assert_eq!(
            a, b,
            "unfiltered scans must be identical across \
             plain/filtered indexes"
        );
    }
}
