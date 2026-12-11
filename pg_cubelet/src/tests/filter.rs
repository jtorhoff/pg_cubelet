// =========================================================================
// Composite filter key + two-mode filtered scan.
// Ground truth throughout is brute-force SQL over pgvector's own
// operator (`WHERE <filter> ORDER BY embedding <-> q LIMIT k`
// as a forced seqscan), never a second Rust distance
// implementation.
// =========================================================================

/// DDL-shape validation: each unsupported layout must
/// fail at `CREATE INDEX` time with an explicit, remedy-naming
/// error — never build a wrong index silently.
#[pg_test]
fn am_local_filtered_ddl_validation_errors() {
    install_am_opclasses();
    let table = "am_filtered_ddl";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT,
                region INTEGER,
                flag BOOLEAN
            )
        "#
    ))
    .expect("create table");

    // More than one filter column.
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table}_i1 ON {table} USING cubelet \
             (embedding vector_l2_ops, tenant, region) WITH (mode = \
             'local')"
        ),
        "at most one filter column",
    );
    // Filter column first / vector column not first.
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table}_i2 ON {table} USING cubelet \
             (tenant, embedding vector_l2_ops) WITH (mode = 'local')"
        ),
        "FIRST column must be the vector column",
    );
    // Expression instead of a plain filter column.
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table}_i3 ON {table} USING cubelet \
             (embedding vector_l2_ops, (tenant + 1)) WITH (mode = \
             'local')"
        ),
        "not an expression",
    );
    // Unsupported filter type: bool has no pg_cubelet opclass at
    // all, so Postgres's own opclass resolution produces
    // the clear error before ambuild ever runs (ambuild's
    // own type check remains as the backstop for exotic
    // binary-coercible/custom-opclass cases).
    expect_ddl_error(
        &format!(
            "CREATE INDEX {table}_i4 ON {table} USING cubelet \
             (embedding vector_l2_ops, flag) WITH (mode = 'local')"
        ),
        "no default operator class",
    );
}

/// `build_checks::reject_nondeterministic_filter_collation`: a
/// text/varchar filter column's collation must be deterministic,
/// because the stored value is a hash of its exact bytes
/// (`pages::fnv1a64`) — see the function's own rustdoc for
/// why. This machine's Postgres build is `--without-icu`
/// (`pg_config --configure`), and Postgres only supports
/// nondeterministic collations via ICU (confirmed by
/// hand: `CREATE COLLATION x (provider = libc, locale = 'C',
/// deterministic = false)` raises "nondeterministic collations
/// not supported with this provider" here) — so no real
/// nondeterministic collation exists to drive `ambuild`'s DDL
/// path end to end on this machine. Two-part fallback per the
/// gate: (1) the deterministic ("C-collation-accepts") case
/// already runs end to end through real `CREATE INDEX` DDL in
/// every other text-filter test in this file
/// (e.g. `am_local_filtered_text_filter_matches_exactly_with_recheck`,
/// which uses `text`'s default — deterministic — collation and
/// must keep succeeding); (2) this test drives the rejection
/// function directly with a synthetic `is_deterministic`
/// bool, exercising the exact code path `ambuild` calls
/// without needing a real ICU collation.
#[pg_test]
fn am_ambuild_rejects_nondeterministic_filter_collation() {
    // The accepting (deterministic) case must not raise.
    crate::build_checks::reject_nondeterministic_filter_collation(
        true, "tenant", "public.t",
    );

    // The rejecting (nondeterministic) case must raise, naming
    // the column and the reason.
    let outcome: Result<(), String> = PgTryBuilder::new(|| {
        crate::build_checks::reject_nondeterministic_filter_collation(
            false, "tenant", "public.t",
        );
        Ok(())
    })
    .catch_others(|caught| Err(error_message(caught)))
    .execute();

    let message = outcome
        .expect_err("expected a nondeterministic-collation error");
    assert!(message.contains("tenant"), "message = {message}");
    assert!(
        message.contains("nondeterministic collation"),
        "message = {message}"
    );
}

/// The filter check reads the column's own collation from the
/// catalog, the one the byte hash must honor.
#[pg_test]
fn the_filter_check_reads_the_column_collation() {
    Spi::run(
        r#"
            CREATE TABLE coll_t (
                plain TEXT,
                c TEXT COLLATE "C"
            )
        "#,
    )
    .expect("create table");
    let relid =
        Spi::get_one::<pg_sys::Oid>("SELECT 'coll_t'::regclass::oid")
            .expect("oid")
            .expect("an oid");
    let collation =
        |attnum| crate::pg::column_collation(relid, attnum);
    assert_eq!(collation(1), pg_sys::DEFAULT_COLLATION_OID);
    assert_eq!(collation(2), pg_sys::C_COLLATION_OID);
    assert!(crate::pg::collation_is_deterministic(collation(2)));
}

/// Unfiltered indexes must keep writing metapage v2 —
/// byte-compatibility with earlier indexes is a live-format
/// guarantee, not a fossil-reader one (v2 IS still what
/// unfiltered builds produce, so every earlier index file
/// keeps working with zero REINDEX and the unfiltered path
/// can't drift). Filtered builds get v3.
#[pg_test]
fn am_local_filtered_metapage_version_split() {
    install_am_opclasses();
    let table = "am_filtered_meta_ver";
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(3, 60, 8, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % 4).to_string()
    });

    Spi::run(&format!(
        "CREATE INDEX {table}_plain ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (mode = 'local')"
    ))
    .expect("create unfiltered index");
    Spi::run(&format!(
        "CREATE INDEX {table}_filt ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local')"
    ))
    .expect("create filtered index");

    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let version_of = |index: &str| -> i64 {
        Spi::get_one::<i64>(&format!(
            r#"
                SELECT get_byte(p, 24)::BIGINT + (get_byte(p,
                    25)::BIGINT << 8) + (get_byte(p, 26)::BIGINT
                    << 16) + (get_byte(p, 27)::BIGINT << 24)
                FROM get_raw_page('{index}', 'main', 0) AS p
            "#
        ))
        .expect("version tag query")
        .expect("not null")
    };
    assert_eq!(
        version_of(&format!("{table}_plain")),
        2,
        "unfiltered builds must stay byte-identical v2"
    );
    assert_eq!(
        version_of(&format!("{table}_filt")),
        3,
        "filtered builds must bump to v3"
    );
}

/// Mode L end-to-end (recall 1.0 by construction at ~1%
/// selectivity), on the HARD correlated construction: tenant ==
/// generator cluster, so each tenant's rows live in exactly one
/// vector cluster — the case where graph/probe engines strand and
/// the filter-first exact mode must win. Also covers the
/// cross-type scankey path (`int4` column, `::int8` literal).
#[pg_test]
fn am_local_filtered_mode_l_is_exact_at_low_selectivity() {
    install_am_opclasses();
    let table = "am_filtered_mode_l";
    let dim = 24;
    let n = 6_000;
    // == n_clusters -> 1% selectivity, fully correlated
    let n_tenants = 100;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant INTEGER
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(21, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 21)"
    ))
    .expect("create filtered local index");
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
        let where_sql = format!("tenant = {tenant}");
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
fn am_local_filtered_mode_h_recall_at_mid_selectivity() {
    install_am_opclasses();
    let table = "am_filtered_mode_h";
    let dim = 24;
    let n = 8_000;
    let n_clusters = 20;
    let n_tenants = 5; // tenant = cluster % 5 -> 20% selectivity

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(33, n, dim, n_clusters);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        ((i % n_clusters) % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 33)"
    ))
    .expect("create filtered local index");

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
        let where_sql = format!("tenant = {tenant}");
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

/// `scan::params::effective_nprobe`: a filtered mode-H scan's DEFAULT
/// probe fraction (no `cubelet.scan_fraction` override at all)
/// now ramps above the unfiltered `4/sqrt(n_lists)` baseline.
/// Compares recall at the OLD fraction (reproduced via an
/// explicit `cubelet.scan_fraction` override — the pre-fix
/// behavior) against the actual shipped default (no override) on
/// the identical fixture/query set: the new default must never
/// recall worse, and — on this fixture — measurably better.
///
/// Uses [`uniform_random_vectors`], not the "correlated"
/// generator ([`deterministic_clustered_vectors`]) every other
/// filtered test in this file shares — see that function's own
/// docs for why: this test is exercising the nprobe/recall CURVE
/// itself (a property of how spread-out true nearest neighbors
/// are relative to probed lists), not the
/// filter-pushdown/selectivity story the correlated fixture
/// exists for and the other filtered tests already cover end to
/// end. `tenant` is a plain round-robin tag here, uncorrelated
/// with vector value — enough to reach mode H, nothing more.
#[pg_test]
fn am_local_filtered_scan_fraction_ramp_improves_recall() {
    install_am_opclasses();
    let table = "am_fraction_ramp";
    let dim = 24;
    let n = 4_000;
    // 20% selectivity per tenant -> mode H, round-robin
    // (uncorrelated
    let n_tenants = 5;
    // with vector value — see uniform_random_vectors' own docs
    // for why this fixture needs no cluster/tenant correlation to
    // be meaningful: it's exercising the nprobe/recall curve
    // itself, not the filter pushdown story the OTHER filtered
    // tests already cover). An explicit `n_lists`, well above
    // `kmeans::default_n_lists`'s `ceil(sqrt(4000))` (~63) auto
    // value — a finer partition than the auto default is what the
    // C1 production-scale sweep this ramp is based on actually
    // used.
    let n_lists: u32 = 400;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = uniform_random_vectors(101, n, dim);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 101, n_lists = {n_lists})"
    ))
    .expect("create filtered local index");

    // Reproduces precisely what pre-fix
    // `resolve_nprobe`/`effective_nprobe` would have used
    // as the (unramped) default at this `n_lists`.
    let old_fraction = 4.0 / (n_lists as f64).sqrt();

    // Force H so the comparison is apples-to-apples regardless of
    // the selectivity estimator's exact fraction (20% is
    // comfortably above the 0.01 default threshold anyway).
    Spi::run("SET cubelet.force_scan_mode = 'h'").expect("force h");

    let measure_recall = |fraction_override: Option<f64>| -> f64 {
        Spi::run(&format!(
            "SET cubelet.scan_fraction = {}",
            fraction_override.unwrap_or(0.0)
        ))
        .expect("set scan_fraction");
        let num_queries = 8;
        let mut total_recall = 0.0;
        for qi in 0..num_queries {
            let row = qi * (n / num_queries) + 5;
            let tenant = row % n_tenants;
            let query = &vectors[row];
            let where_sql = format!("tenant = {tenant}");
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

/// The mode boundary is the `cubelet.mode_l_threshold` GUC, and
/// `cubelet.force_scan_mode` overrides the estimator outright
/// (the documented fallback if the stats sketch misleads) —
/// both observable via `cubelet.last_scan_mode()`.
#[pg_test]
fn am_local_filtered_mode_boundary_and_force_override() {
    install_am_opclasses();
    let table = "am_filtered_boundary";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 5; // 20% each

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(44, n, dim, 15);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 44)"
    ))
    .expect("create filtered local index");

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

/// Text filter columns: values are stored as 64-bit hashes, so
/// matches are candidates until the executor re-checks the
/// original qual against the heap tuple (`xs_recheck = true`
/// — the documented text-recheck design). With duplicated
/// values across many rows (the collision-free analogue — a
/// true FNV-1a64 collision isn't constructible in a test) the
/// recheck must pass everything through unchanged and never
/// leak a wrong-tenant row.
#[pg_test]
fn am_local_filtered_text_filter_matches_exactly_with_recheck() {
    install_am_opclasses();
    let table = "am_filtered_text";
    let dim = 16;
    let n = 4_000;
    let n_tenants = 50; // 2% each

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant TEXT
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(55, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        format!("'tenant-{}'", i % n_tenants)
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 55)"
    ))
    .expect("create text-filtered local index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    assert_filtered_plan_uses_index(
        table,
        "tenant = 'tenant-7'",
        &vectors[7],
        10,
    );

    for t in [0usize, 7, 49] {
        let where_sql = format!("tenant = 'tenant-{t}'");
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
        let tenant: String = Spi::get_one::<String>(&format!(
            r#"
                SELECT tenant
                FROM {table}
                WHERE
                    id = {id}
            "#
        ))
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
fn am_local_filtered_null_filter_values() {
    install_am_opclasses();
    let table = "am_filtered_nulls";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 50;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(66, n, dim, n_tenants);
    // Every 10th row has a NULL tenant.
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        if i % 10 == 0 {
            "NULL".to_string()
        } else {
            (i % n_tenants).to_string()
        }
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 66)"
    ))
    .expect("create filtered local index");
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

/// The small-N flat bootstrap with a filter column: exact by
/// construction (it reads the filter column straight off live
/// heap tuples), reported as mode 'flat'.
#[pg_test]
fn am_local_filtered_flat_bootstrap_is_exact() {
    install_am_opclasses();
    let table = "am_filtered_flat";
    let dim = 12;
    let n = 400; // below the default small_n_threshold

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(77, n, dim, 8);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        if i % 20 == 0 {
            "NULL".to_string()
        } else {
            (i % 10).to_string()
        }
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local')"
    ))
    .expect("create flat filtered local index");

    assert_filtered_plan_uses_index(
        table,
        "tenant = 3",
        &vectors[3],
        10,
    );
    for t in [1usize, 3, 9] {
        let query = &vectors[t + 10];
        let where_sql = format!("tenant = {t}");
        let exact =
            filtered_nearest_ids(table, &where_sql, query, 10, true);
        let approx =
            filtered_nearest_ids(table, &where_sql, query, 10, false);
        assert_eq!(
            exact, approx,
            "tenant {t}: flat filtered scan must be exact"
        );
        assert_eq!(last_scan_mode(), "flat");
    }
}

/// VACUUM's list-page sweep on format-v3 pages: surviving records
/// must keep their filter values byte-identical (a compaction
/// that shifted the filter arrays out of step with the TIDs
/// would silently misfilter every later scan), dead records
/// must stop matching.
#[pg_test]
fn am_local_filtered_vacuum_sweep_preserves_filter_values() {
    install_am_opclasses();
    let table = "am_filtered_vacuum";
    let dim = 16;
    let n = 3_000;
    let n_tenants = 50;

    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors =
        deterministic_clustered_vectors(88, n, dim, n_tenants);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 88)"
    ))
    .expect("create filtered local index");
    Spi::run("SET cubelet.mode_l_threshold = 0.03")
        .expect("1-2% keys: mode L");

    // Mark every 100th row dead (ids 1, 101, ...), WITHOUT
    // deleting the heap rows — isolating the index's own
    // purge exactly like
    // `am_local_vacuum_sweep_removes_marked_dead_entries_from_list_pages`.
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

    let index_oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{table}_idx'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    let sweep = {
        let index_open = open_index_oid(index_oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        assert!(
            !meta.is_flat,
            "fixture sanity: clustered path required"
        );
        assert!(
            meta.has_filter(),
            "fixture sanity: filtered index required"
        );
        let stats = crate::engine::vacuum::ambulkdelete_local(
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
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(8),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(99, 200, 8, 4);
    bulk_insert_vectors_with_tenant(table, &vectors, |i| {
        (i % 4).to_string()
    });
    // The row a keys-only pg_cubelet scan would silently lose:
    // NULL vector, matching tenant.
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding, tenant)
            VALUES
                (9001, NULL, 3)
        "#
    ))
    .expect("insert null-vector row");
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops, tenant) WITH (mode = 'local', \
         small_n_threshold = 100, seed = 99)"
    ))
    .expect("create filtered local index");

    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            WHERE
                tenant = 3
        "#
    ))
    .join("\n");
    assert!(
        !plan.contains(&format!("{table}_idx")),
        "a keys-only plan must not use the pg_cubelet index: {plan}"
    );
    let ids: Vec<i64> = Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT id
                        FROM {table}
                        WHERE
                            tenant = 3
                        ORDER BY id
                    "#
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
fn am_local_filtered_index_unfiltered_scan_matches_plain_index() {
    install_am_opclasses();
    let dim = 24;
    let n = 5_000;
    let vectors = deterministic_clustered_vectors(111, n, dim, 20);

    let mk = |table: &str, with_filter: bool| {
        Spi::run(&format!(
            r#"
                CREATE TABLE {table} (
                    id BIGINT PRIMARY KEY,
                    embedding VECTOR({dim}),
                    tenant BIGINT
                )
            "#
        ))
        .expect("create table");
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 10).to_string()
        });
        let cols = if with_filter {
            "(embedding vector_l2_ops, tenant)"
        } else {
            "(embedding vector_l2_ops)"
        };
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING cubelet \
             {cols} WITH (mode = 'local', small_n_threshold = 100, \
             seed = 111)"
        ))
        .expect("create local index");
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
