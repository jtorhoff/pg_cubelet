// =========================================================================
// RaBitQ quantiser: recall, on-disk codes and format refusal. The
// math these pin lives in `engine::{rotation, rabitq,
// kernel}`, the f64 oracle in `engine::testkit`.
// =========================================================================

/// Recall of the index at pool 200 and 1,000 against the exact
/// seqscan, and against the exact-estimator ceiling: the same
/// index with a pool larger than any probed set
/// (`rescore_multiplier = 1000`), so every scanned record is
/// rescored exactly and only the probed lists limit it.
fn rq_recall_case(name: &str) {
    let case = rq_case(name);
    let (n, n_queries) = (20_000, 200);
    let data = tk::mixture(&case.spec, n, n_queries, case.data_seed);
    let table = format!("rq_recall_{name}");
    rq_table(&table, case.spec.dim, "");
    rq_load(&table, 1, &data.vectors, None);
    let index = rq_index(
        &table,
        case.metric,
        "",
        &format!("seed = {}", case.index_seed),
    );
    rq_assert_format_3(&index);
    Spi::run("SET cubelet.iterative_scan = 'off'")
        .expect("no iterative scan");
    let n_lists = f64::from(index_meta(&index).n_lists);
    Spi::run(&format!(
        "SET cubelet.scan_fraction = {}",
        (RQ_PROBED_LISTS - 0.5) / n_lists
    ))
    .expect(
        "probe the lists these thresholds were set at, not the \
         calibrated count",
    );

    let literals = |queries: &[Vec<f32>]| -> Vec<String> {
        queries.iter().map(|q| rq_literal(q)).collect()
    };
    for kind in case.queries {
        let (label, queries, floor_only) = match kind {
            RqQueries::DataLike => {
                ("data-like queries", data.queries.clone(), false)
            }
            RqQueries::UnitScaled => (
                "data-like queries scaled to unit norm",
                data.queries
                    .iter()
                    .take(100)
                    .map(|q| tk::unit_f32(q))
                    .collect(),
                false,
            ),
            RqQueries::Mixed => (
                "data-like and unit-norm queries interleaved",
                data.queries
                    .iter()
                    .take(100)
                    .enumerate()
                    .map(|(i, q)| {
                        if i % 2 == 0 {
                            q.clone()
                        } else {
                            tk::unit_f32(q)
                        }
                    })
                    .collect(),
                false,
            ),
            RqQueries::IsotropicUnit => {
                let mut rng = tk::Rng::new(case.data_seed ^ 0xFA4);
                (
                    "isotropic unit queries",
                    (0..100)
                        .map(|_| tk::to_f32(&rng.unit(case.spec.dim)))
                        .collect(),
                    true,
                )
            }
        };
        rq_check_recall(
            &format!("{name}, {label}"),
            &table,
            case.metric,
            &literals(&queries),
            floor_only,
        );
    }
}

fn rq_check_recall(
    label: &str,
    table: &str,
    metric: RqMetric,
    queries: &[String],
    floor_only: bool,
) {
    rq_assert_uses_index(table, metric, "", &queries[0]);
    let truth = rq_exact(table, metric, "", queries, 10);
    if floor_only {
        rq_set_pool(10);
        let recall_1000 = rq_recall(
            &rq_via_index(table, metric, "", queries, 10),
            &truth,
        );
        eprintln!("rabitq {label}: pool 1000 {recall_1000:.4}");
        assert!(
            recall_1000 >= 0.97,
            "{label}: recall@10 at pool 1000 is {recall_1000:.4}"
        );
        return;
    }

    let ceiling_queries = 40;
    rq_set_pool(1000);
    let ceiling_found = rq_via_index(
        table,
        metric,
        "",
        &queries[..ceiling_queries],
        10,
    );
    let ceiling =
        rq_recall(&ceiling_found, &truth[..ceiling_queries]);
    rq_set_pool(2);
    let pool_200 = rq_via_index(table, metric, "", queries, 10);
    let (recall_200, recall_200_on_ceiling_queries) = (
        rq_recall(&pool_200, &truth),
        rq_recall(
            &pool_200[..ceiling_queries],
            &truth[..ceiling_queries],
        ),
    );
    rq_set_pool(10);
    let recall_1000 = rq_recall(
        &rq_via_index(table, metric, "", queries, 10),
        &truth,
    );
    eprintln!(
        "rabitq {label}: exact-estimator ceiling {ceiling:.4}, pool \
         200 {recall_200:.4} (same queries as the ceiling \
         {recall_200_on_ceiling_queries:.4}), pool 1000 \
         {recall_1000:.4}"
    );

    assert!(
        ceiling >= 0.99,
        "{label}: the probed lists must hold the neighbours \
         (ceiling {ceiling:.4})"
    );
    assert!(
        recall_200_on_ceiling_queries >= 0.98 * ceiling,
        "{label}: pool 200 reaches \
         {recall_200_on_ceiling_queries:.4} of the {ceiling:.4} an \
         exact estimator gets on the same lists"
    );
    assert!(
        recall_200 >= 0.95,
        "{label}: recall@10 at pool 200 is {recall_200:.4}"
    );
    assert!(
        recall_1000 >= 0.99,
        "{label}: recall@10 at pool 1000 is {recall_1000:.4}"
    );
}

#[pg_test]
fn rabitq_recall_mixture_768_cosine() {
    rq_recall_case("mixture_768_cosine");
}

#[pg_test]
fn rabitq_recall_unnormalised_128_l2() {
    rq_recall_case("unnormalised_128_l2");
}

#[pg_test]
fn rabitq_recall_offset_cluster_256_ip() {
    rq_recall_case("offset_cluster_256_ip");
}

#[pg_test]
fn rabitq_recall_unnormalised_cosine_200() {
    rq_recall_case("unnormalised_cosine_200");
}

#[pg_test]
fn rabitq_recall_common_offset_256_ip() {
    rq_recall_case("common_offset_256_ip");
}

/// What a fresh build of each metric stores, for unnormalised
/// vectors with a norm spread (cosine must encode `x / |x|`)
/// and a dimension that is not a multiple of 64.
fn rq_pages_case(
    metric: RqMetric,
    table: &str,
) {
    let spec = tk::MixtureSpec {
        dim: 100,
        components: 12,
        centre_norm: 2.0,
        offset_norm: if metric.engine
            == crate::engine::metric::Metric::Ip
        {
            10.0
        } else {
            3.0
        },
        offset_components: 0,
        rank: 8,
        factor_std: 0.4,
        noise_norm: 0.8,
        scale_range: Some((0.05, 20.0)),
    };
    let data = tk::mixture(&spec, 2_400, 1, 0xDA7A);
    rq_table(table, spec.dim, "");
    rq_load(table, 1, &data.vectors, None);
    let index = rq_index(
        table,
        metric,
        "",
        "small_n_threshold = 100, seed = 31",
    );
    let pages = rq_assert_pages_hold_reference_codes(
        &index,
        table,
        metric,
        false,
        250,
        &[],
    );
    let non_empty =
        pages.lists.iter().filter(|l| !l.is_empty()).count();
    assert!(non_empty > 10, "clustered into several lists");
}

#[pg_test]
fn rabitq_pages_hold_the_reference_codes_for_l2() {
    rq_pages_case(RQ_L2, "rq_pages_l2");
}

#[pg_test]
fn rabitq_pages_hold_the_reference_codes_for_ip_with_an_offset() {
    rq_pages_case(RQ_IP, "rq_pages_ip");
}

#[pg_test]
fn rabitq_pages_hold_the_reference_codes_for_cosine_of_unnormalised_vectors()
 {
    rq_pages_case(RQ_COSINE, "rq_pages_cosine");
}

/// Rows inserted after the build are encoded against their own
/// nearest centroid (and, for cosine, as unit vectors) and
/// found as well as rows the build placed.
#[pg_test]
fn rabitq_inserted_rows_reach_recall_parity_with_built_rows() {
    let (built, total) = (9_000usize, 12_000usize);
    let case = rq_case("unnormalised_cosine_200");
    let data = tk::mixture(&case.spec, total, 200, 0x1_5E47);
    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();

    // `small_n_threshold` below the 9,000 built rows: the default
    // (10,000) would leave the insert index flat, which
    // keeps no records to insert into.
    rq_table("rq_all", 200, "");
    rq_load("rq_all", 1, &data.vectors, None);
    let all_index = rq_index(
        "rq_all",
        RQ_COSINE,
        "",
        "seed = 41, small_n_threshold = 1000",
    );
    rq_assert_format_3(&all_index);

    rq_table("rq_ins", 200, "");
    rq_load("rq_ins", 1, &data.vectors[..built], None);
    let ins_index = rq_index(
        "rq_ins",
        RQ_COSINE,
        "",
        "seed = 41, small_n_threshold = 1000",
    );
    rq_assert_format_3(&ins_index);
    rq_load("rq_ins", built as i64 + 1, &data.vectors[built..], None);
    assert_eq!(
        am_format_of(&ins_index),
        (Some(3), true),
        "inserts keep the format"
    );

    let inserted_ids: Vec<i64> =
        (total as i64 - 59..=total as i64).collect();
    rq_assert_pages_hold_reference_codes(
        &ins_index,
        "rq_ins",
        RQ_COSINE,
        false,
        150,
        &inserted_ids,
    );

    let truth = rq_exact("rq_all", RQ_COSINE, "", &queries, 10);
    let mut recalls = Vec::new();
    for table in ["rq_all", "rq_ins"] {
        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("iterative off");
        rq_set_pool(2);
        recalls.push(rq_recall(
            &rq_via_index(table, RQ_COSINE, "", &queries, 10),
            &truth,
        ));
    }
    eprintln!(
        "rabitq insert parity: built together {:.4}, 3,000 inserted \
         {:.4}",
        recalls[0], recalls[1]
    );
    assert!(recalls[0] >= 0.95, "built together: {:.4}", recalls[0]);
    assert!(
        recalls[1] >= 0.95 && recalls[1] >= recalls[0] - 0.02,
        "inserted: {:.4} vs built {:.4}",
        recalls[1],
        recalls[0]
    );

    let own_vectors: Vec<String> = data.vectors[built..]
        .iter()
        .step_by(30)
        .map(|v| rq_literal(v))
        .collect();
    let found =
        rq_via_index("rq_ins", RQ_COSINE, "", &own_vectors, 1);
    let own_ids: Vec<i64> =
        (built as i64 + 1..=total as i64).step_by(30).collect();
    let hits = found
        .iter()
        .zip(&own_ids)
        .filter(|(f, id)| f.first() == Some(*id))
        .count();
    assert!(
        hits * 100 >= own_ids.len() * 99,
        "an inserted row finds itself: {hits}/{}",
        own_ids.len()
    );
}

/// Rows inserted into an inner-product index land in their
/// L2-nearest list (`Metric::partition`), not the largest-norm
/// one: an f64 oracle over the stored centroids.
#[pg_test]
fn rabitq_inserts_into_an_ip_index_take_the_l2_nearest_list() {
    let (built, total) = (9_000usize, 12_000usize);
    let case = rq_case("common_offset_256_ip");
    let data = tk::mixture(&case.spec, total, 1, case.data_seed);
    rq_table("rq_ip_ins", case.spec.dim, "");
    rq_load("rq_ip_ins", 1, &data.vectors[..built], None);
    let index = rq_index(
        "rq_ip_ins",
        RQ_IP,
        "",
        "seed = 41, small_n_threshold = 1000",
    );
    rq_load(
        "rq_ip_ins",
        built as i64 + 1,
        &data.vectors[built..],
        None,
    );

    let pages = rq_decode(&index, false);
    let tids = rq_tid_ids("rq_ip_ins");
    let l2 = |x: &[f32], c: &[f32]| -> f64 {
        x.iter()
            .zip(c)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum()
    };
    let mut checked = 0;
    for (list, records) in pages.lists.iter().enumerate() {
        for record in
            records.iter().filter(|r| tids[&r.tid] > built as i64)
        {
            let x = &data.vectors[tids[&record.tid] as usize - 1];
            let best = (pages.lists.iter().zip(&pages.centroids))
                .filter(|(l, _)| !l.is_empty())
                .map(|(_, c)| l2(x, c))
                .fold(f64::INFINITY, f64::min);
            let got = l2(x, &pages.centroids[list]);
            assert!(
                got <= best * (1.0 + 1e-4),
                "list {list} at {got}, the nearest at {best}"
            );
            checked += 1;
        }
    }
    assert_eq!(
        checked,
        total - built,
        "every inserted row is checked"
    );
}

/// A 1 % filter correlated with the data (one cluster's every
/// fifth row) served by mode H on the new codes fills the
/// LIMIT with the exact filtered neighbours, and the
/// filter arrays sit where the layout says.
#[pg_test]
fn rabitq_filtered_mode_h_with_a_one_percent_correlated_filter_fills_the_limit()
 {
    let case = rq_case("unnormalised_128_l2");
    let data = tk::mixture(&case.spec, 20_000, 2_000, case.data_seed);
    let tenant = |id: i64| -> i64 {
        if data.vector_component[id as usize - 1] == 3 && id % 5 == 0
        {
            7
        } else {
            id % 6
        }
    };
    let matching =
        (1..=20_000i64).filter(|id| tenant(*id) == 7).count();
    assert!(
        (150..=250).contains(&matching),
        "fixture: {matching} rows match (1 % of 20,000)"
    );

    let table = "rq_filtered";
    rq_table(table, 128, ", tenant int4");
    rq_load(table, 1, &data.vectors, Some(&tenant));
    let index = rq_index(table, RQ_L2, ", tenant", "seed = 43");
    rq_assert_format_3(&index);

    let pages = rq_assert_pages_hold_reference_codes(
        &index,
        table,
        RQ_L2,
        true,
        150,
        &[],
    );
    let tids = rq_tid_ids(table);
    for record in pages.lists.iter().flatten() {
        let id = tids[&record.tid];
        assert!(
            !record.fnull && record.fval == tenant(id),
            "id {id}: stored filter value {} / null {}",
            record.fval,
            record.fnull
        );
    }

    let queries: Vec<String> = data
        .queries
        .iter()
        .zip(&data.query_component)
        .filter(|(_, c)| **c == 3)
        .take(60)
        .map(|(q, _)| rq_literal(q))
        .collect();
    assert!(
        queries.len() >= 40,
        "fixture: {} queries from the filtered cluster",
        queries.len()
    );
    let truth =
        rq_exact(table, RQ_L2, "WHERE tenant = 7", &queries, 10);
    assert!(
        truth.iter().all(|ids| ids.len() == 10),
        "fixture: at least 10 matches"
    );

    Spi::run("SET cubelet.force_scan_mode = 'h'")
        .expect("force mode H");
    Spi::run("SET cubelet.iterative_scan = 'relaxed_order'")
        .expect("relaxed order");
    for (multiplier, floor) in [(2, 0.95), (1, 0.95)] {
        rq_set_pool(multiplier);
        rq_assert_uses_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries[0],
        );
        let found = rq_via_index(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            &queries,
            10,
        );
        assert_eq!(last_scan_mode(), "h");
        assert!(
            found.iter().all(|ids| ids.len() == 10),
            "pool {}: the LIMIT must be filled",
            multiplier * 100
        );
        let recall = rq_recall(&found, &truth);
        assert!(
            recall >= floor,
            "pool {}: filtered recall@10 {recall:.4}",
            multiplier * 100
        );
    }

    Spi::run("SET cubelet.force_scan_mode = 'l'")
        .expect("force mode L");
    let exact_mode =
        rq_via_index(table, RQ_L2, "WHERE tenant = 7", &queries, 10);
    assert_eq!(last_scan_mode(), "l");
    assert_eq!(
        exact_mode, truth,
        "mode L reads the filter arrays of the list pages and is \
         exact"
    );
}

/// The iterative scan keeps probing on the new codes until a
/// LIMIT above anything the first batch can supply is filled,
/// for a filter pushed into the index and for a residual qual.
#[pg_test]
fn rabitq_iterative_scan_fills_limit_100_under_a_one_percent_filter()
{
    let case = rq_case("unnormalised_128_l2");
    let data = tk::mixture(&case.spec, 20_000, 40, 0x17E8);
    let tenant = |id: i64| -> i64 {
        if id % 100 == 0 {
            7
        } else {
            id % 6
        }
    };
    let table = "rq_iterative";
    rq_table(table, 128, ", tenant int4");
    rq_load(table, 1, &data.vectors, Some(&tenant));
    let pushed = rq_index(table, RQ_L2, ", tenant", "seed = 47");
    rq_assert_format_3(&pushed);
    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();

    Spi::run("SET cubelet.force_scan_mode = 'h'")
        .expect("force mode H");
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("a small first batch");
    rq_set_pool(1);
    rq_assert_uses_index(
        table,
        RQ_L2,
        "WHERE tenant = 7",
        &queries[0],
    );
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    for iterative in ["off", "relaxed_order"] {
        set_iterative_scan(iterative);
        let mut stats = Vec::new();
        for query in queries.iter().take(20) {
            let ids = rq_ids(&rq_query_sql(
                table,
                RQ_L2,
                "WHERE tenant = 7",
                query,
                100,
            ));
            stats.push((ids.len(), last_scan_stats()));
            assert!(
                ids.iter().all(|id| id % 100 == 0),
                "{iterative}: only rows of the filter come back"
            );
        }
        if iterative == "off" {
            assert!(
                stats
                    .iter()
                    .all(|(rows, (batches, _, _))| *rows < 100
                        && *batches == 1),
                "off under-fills: {stats:?}"
            );
        } else {
            assert!(
                stats.iter().all(
                    |(rows, (batches, rescored, capped))| *rows
                        == 100
                        && *batches > 1
                        && *rescored >= 100
                        && !*capped
                ),
                "relaxed_order fills the LIMIT by probing further: \
                 {stats:?}"
            );
        }
    }

    // The same on an index without the key: the qual is the
    // executor's, the scan still deepens.
    Spi::run(&format!("DROP INDEX {pushed}"))
        .expect("drop pushed index");
    let plain = rq_index(table, RQ_L2, "", "seed = 47");
    rq_assert_format_3(&plain);
    Spi::run("RESET cubelet.scan_fraction").expect("default probes");
    Spi::run("SET cubelet.max_scan_tuples = 100000")
        .expect("room to deepen");
    set_iterative_scan("relaxed_order");
    rq_set_pool(10);
    rq_assert_uses_index(
        table,
        RQ_L2,
        "WHERE tenant = 7",
        &queries[0],
    );
    for query in queries.iter().take(4) {
        Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
        let ids = rq_ids(&rq_query_sql(
            table,
            RQ_L2,
            "WHERE tenant = 7",
            query,
            100,
        ));
        assert_eq!(
            ids.len(),
            100,
            "residual qual: the LIMIT is filled"
        );
        assert!(last_scan_stats().0 > 1);
    }
}

/// A sweep after deletes compacts every page-local array
/// together: afterwards each surviving record still carries
/// the code, norms and filter value of its own heap row.
#[pg_test]
fn rabitq_vacuum_sweep_keeps_the_page_arrays_aligned() {
    let (n, dim) = (3_000usize, 100usize);
    rq_native_table(
        "rq_vacuum",
        RQ_L2,
        dim,
        n,
        0x5A5A,
        Some(&|id| id % 9),
    );
    let index = rq_index(
        "rq_vacuum",
        RQ_L2,
        ", tenant",
        "small_n_threshold = 100, seed = 53",
    );
    rq_assert_format_3(&index);
    rq_assert_pages_hold_reference_codes(
        &index,
        "rq_vacuum",
        RQ_L2,
        true,
        n,
        &[],
    );

    let ctids = ctid_map("rq_vacuum");
    let dead_ids: Vec<i64> = (1..=n as i64)
        .filter(|id| id % 7 == 0 || *id > n as i64 - 40)
        .collect();
    let dead_set: std::collections::HashSet<(
        pg_sys::BlockNumber,
        pg_sys::OffsetNumber,
    )> = dead_ids
        .iter()
        .map(|id| {
            let (block, offset) = ctids[&id.to_string()]
                .split_once(':')
                .expect("block:offset");
            (block.parse().unwrap(), offset.parse().unwrap())
        })
        .collect();
    let sweep = {
        let rel_open = open_index_oid(am_format_oid(&index));
        let rel = rel_open.index();
        let meta = crate::engine::metapage::read(rel);
        let stats = crate::engine::vacuum::ambulkdelete_local(
            rel,
            &meta,
            crate::engine::vacuum::dead_set_predicate(
                dead_set.clone(),
            ),
        );
        drop(rel_open);
        stats
    };
    assert_eq!(sweep.dead, dead_ids.len() as u64);
    assert_eq!(sweep.live, (n - dead_ids.len()) as u64);

    let pages = rq_decode(&index, true);
    let tids = rq_tid_ids("rq_vacuum");
    let oracle = tk::oracle_rotation(pages.seed, pages.dim);
    let sqrt_d = (oracle.dp as f64).sqrt();
    let mut survivors = 0;
    for (list, records) in pages.lists.iter().enumerate() {
        for record in records {
            let id = tids[&record.tid];
            assert!(
                !dead_set.contains(&(record.tid.0, record.tid.1)),
                "id {id} survived the sweep"
            );
            assert_eq!(
                record.fval,
                id % 9,
                "id {id}: filter value moved with its record"
            );
            let stored = vector_of("rq_vacuum", id, "embedding")
                .expect("stored vector");
            let want = tk::oracle_encode(
                &oracle,
                &stored,
                &pages.centroids[list],
            );
            for bit in 0..oracle.dp {
                if want.rotated[bit].abs() * sqrt_d >= 1e-3 {
                    assert_eq!(
                        tk::oracle_bit(&record.bits, bit),
                        tk::oracle_bit(&want.bits, bit),
                        "id {id}: bit {bit} after the sweep"
                    );
                }
            }
            assert!(
                (record.rnorm as f64 - want.rnorm).abs()
                    <= 1e-5 * want.rnorm,
                "id {id}: rnorm"
            );
            assert!(
                (record.dot as f64 - want.dot).abs() <= 1e-5,
                "id {id}: dot"
            );
            assert!(
                (record.rc as f64 - want.rc).abs()
                    <= 1e-4 * (1.0 + want.rc.abs()),
                "id {id}: rc"
            );
            survivors += 1;
        }
    }
    assert_eq!(survivors, n - dead_ids.len());
}

/// The build's thread count changes nothing in the pages, and the
/// pages hold the codes.
#[pg_test]
fn rabitq_codes_are_identical_across_build_parallelism() {
    let (n, dim) = (6_000usize, 100usize);
    rq_native_table("rq_par", RQ_L2, dim, n, 0xFA57, None);
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let digest = |index: &str| -> (i64, String) {
        let blocks = Spi::get_one::<i64>(&format!(
            "SELECT pg_relation_size('{index}') / 8192"
        ))
        .expect("size")
        .expect("not null");
        let md5 = Spi::get_one::<String>(&format!(
            r#"
                SELECT md5(STRING_AGG(SUBSTRING(get_raw_page(
                    '{index}', b::INTEGER), 25), '' ORDER BY b))
                FROM GENERATE_SERIES(0, {blocks} - 1) AS b
            "#
        ))
        .expect("digest")
        .expect("digest not null");
        (blocks, md5)
    };
    let mut digests = Vec::new();
    for (i, parallelism) in [0, 1, 4].into_iter().enumerate() {
        Spi::run(&format!(
            "SET cubelet.build_parallelism = {parallelism}"
        ))
        .expect("parallelism");
        if i > 0 {
            Spi::run("DROP INDEX rq_par_idx").expect("drop");
        }
        let index = rq_index(
            "rq_par",
            RQ_L2,
            "",
            "small_n_threshold = 100, n_lists = 37, seed = 59",
        );
        if i == 0 {
            rq_assert_pages_hold_reference_codes(
                &index,
                "rq_par",
                RQ_L2,
                false,
                200,
                &[],
            );
        }
        digests.push((parallelism, digest(&index)));
    }
    Spi::run("RESET cubelet.build_parallelism").expect("restore");
    for (parallelism, d) in &digests[1..] {
        assert_eq!(
            d, &digests[0].1,
            "build_parallelism = {parallelism} must produce the \
             serial build's pages"
        );
    }
}

/// `k_bits` stays a registered reloption (existing indexes carry
/// it): accepted with a NOTICE and ignored, the codes are `D`
/// bits whatever it says.
#[pg_test]
fn rabitq_k_bits_reloption_is_accepted_with_a_notice_and_ignored() {
    let (n, dim) = (1_500usize, 100usize);
    let data =
        rq_native_table("rq_kbits", RQ_L2, dim, n, 0xB175, None);
    let (_, notices) = capture_notices(|| {
        Spi::run(
            "CREATE INDEX rq_kbits_idx ON rq_kbits USING cubelet \
             (embedding vector_l2_ops) WITH (mode = 'local', \
             small_n_threshold = 100, seed = 61, k_bits = 512)",
        )
        .expect("k_bits is still accepted at CREATE INDEX");
    });
    assert!(
        notices.iter().any(|m| m.contains("k_bits")
            && m.to_lowercase().contains("ignored")),
        "a NOTICE must say k_bits is ignored: {notices:?}"
    );
    rq_assert_format_3("rq_kbits_idx");
    let pages = rq_assert_pages_hold_reference_codes(
        "rq_kbits_idx",
        "rq_kbits",
        RQ_L2,
        false,
        100,
        &[],
    );
    assert_eq!(
        pages
            .lists
            .iter()
            .flatten()
            .next()
            .expect("a record")
            .bits
            .len()
            * 8,
        32,
        "D = 256 bits (100 dimensions, the minimum) = 32 bytes, not \
         k_bits = 512"
    );

    Spi::run("ALTER INDEX rq_kbits_idx SET (k_bits = 256)")
        .expect("k_bits can still be altered");
    Spi::run("REINDEX INDEX rq_kbits_idx")
        .expect("REINDEX with k_bits set");
    rq_assert_format_3("rq_kbits_idx");
    let query = rq_literal(&data.queries[0]);
    let exact = rq_exact(
        "rq_kbits",
        RQ_L2,
        "",
        std::slice::from_ref(&query),
        10,
    );
    rq_set_pool(10);
    let found = rq_via_index("rq_kbits", RQ_L2, "", &[query], 10);
    assert!(
        rq_recall(&found, &exact) >= 0.5,
        "the index still answers after REINDEX"
    );
}

/// A REINDEX with a different seed rebuilds the rotation and the
/// centroids: a backend that scanned the old index must not
/// keep scoring against its cached state.
#[pg_test]
fn rabitq_reindex_with_a_new_seed_refreshes_the_cached_rotation_state()
 {
    let (n, dim) = (3_000usize, 100usize);
    let data =
        rq_native_table("rq_reseed", RQ_COSINE, dim, n, 0x5EED, None);
    let index = rq_index(
        "rq_reseed",
        RQ_COSINE,
        "",
        "small_n_threshold = 100, seed = 5",
    );
    rq_assert_format_3(&index);
    let queries: Vec<String> = data
        .queries
        .iter()
        .take(60)
        .map(|q| rq_literal(q))
        .collect();
    let truth = rq_exact("rq_reseed", RQ_COSINE, "", &queries, 10);
    rq_set_pool(2);
    let before = rq_recall(
        &rq_via_index("rq_reseed", RQ_COSINE, "", &queries, 10),
        &truth,
    );
    assert!(before >= 0.9, "seed 5: recall@10 {before:.4}");
    assert_eq!(rq_decode(&index, false).seed, 5);

    Spi::run(&format!("ALTER INDEX {index} SET (seed = 6)"))
        .expect("new seed");
    Spi::run(&format!("REINDEX INDEX {index}")).expect("REINDEX");
    rq_assert_format_3(&index);
    assert_eq!(
        rq_decode(&index, false).seed,
        6,
        "the rebuilt pages carry the new seed"
    );
    let after = rq_recall(
        &rq_via_index("rq_reseed", RQ_COSINE, "", &queries, 10),
        &truth,
    );
    assert!(
        after >= 0.9,
        "seed 6 in the same backend: recall@10 {after:.4}"
    );
}

/// The widest column the native engine takes (a centroid must fit
/// one page: 2,038 dimensions, D = 2,048, 256-byte codes)
/// builds, stores the reference codes and answers.
#[pg_test]
fn rabitq_max_dimension_builds_and_scans() {
    install_am_opclasses();
    let dim = crate::engine::pages::max_centroid_dimension();
    assert!(
        dim > 2000,
        "the page-derived cap this test is named after: {dim}"
    );
    let table = "rq_maxdim";
    // Not `rq_table`: a 2,037-d row cannot be STORAGE PLAIN, the
    // vector is TOASTed.
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let spec = tk::MixtureSpec {
        dim,
        components: 8,
        centre_norm: 2.0,
        offset_norm: 3.0,
        offset_components: 0,
        rank: 8,
        factor_std: 0.4,
        noise_norm: 0.8,
        scale_range: None,
    };
    let data = tk::mixture(&spec, 800, 40, 0x2037);
    rq_load(table, 1, &data.vectors, None);
    let index = rq_index(
        table,
        RQ_L2,
        "",
        "small_n_threshold = 100, seed = 2037",
    );
    let pages = rq_assert_pages_hold_reference_codes(
        &index,
        table,
        RQ_L2,
        false,
        60,
        &[],
    );
    assert_eq!(
        pages
            .lists
            .iter()
            .flatten()
            .next()
            .expect("a record")
            .bits
            .len(),
        2048 / 64,
        "D = 2,048 bits"
    );

    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();
    let truth = rq_exact(table, RQ_L2, "", &queries, 10);
    Spi::run("SET cubelet.iterative_scan = 'off'")
        .expect("no iterative scan");
    rq_set_pool(10);
    let recall = rq_recall(
        &rq_via_index(table, RQ_L2, "", &queries, 10),
        &truth,
    );
    assert!(
        recall >= 0.95,
        "recall@10 at {dim} dimensions: {recall:.4}"
    );
}

/// A list page's code blocks are handed to the kernels in place
/// (never copied), each block starting on a cache line of
/// Postgres's page buffer: the rows of a 64-lane block are 64
/// bytes.
#[pg_test]
fn rabitq_list_pages_hand_out_their_codes_in_place() {
    let (n, dim) = (600usize, 100usize);
    rq_native_table(
        "rq_inplace",
        RQ_L2,
        dim,
        n,
        0x1A1ACE,
        Some(&|id| id % 4),
    );
    let index = rq_index(
        "rq_inplace",
        RQ_L2,
        ", tenant",
        "small_n_threshold = 100, seed = 71",
    );
    rq_assert_format_3(&index);
    let mut seen = 0;
    {
        let rel_open = open_index_oid(am_format_oid(&index));
        let rel = rel_open.index();
        let meta = crate::engine::metapage::read(rel);
        let idx = rel;
        for head in crate::engine::vacuum::read_list_heads(idx, &meta)
        {
            if head == crate::engine::metapage::INVALID_BLOCK {
                continue;
            }
            let held =
                idx.read(head, crate::engine::buffer::Lock::Share);
            let buf = held.contents();
            let page = crate::engine::pages::ListPage::parse(
                buf,
                meta.code_bytes(),
                meta.has_filter(),
            )
            .expect("a well-formed list page");
            assert!(page.n > 0, "a list head page holds records");
            for b in 0..page.n_blocks() {
                let rows = page.block_rows(b);
                assert_eq!(
                    rows.len(),
                    page.lanes() * meta.code_bytes()
                );
                assert!(
                    (rows.as_ptr() as usize).is_multiple_of(64),
                    "block {b} of page {head} starts on a cache \
                     line: {:p}",
                    rows.as_ptr()
                );
                assert!(
                    buf.as_ptr_range().contains(&rows.as_ptr()),
                    "the rows of block {b} borrow the page buffer"
                );
            }
            seen += 1;
        }
        drop(rel_open);
    }
    assert!(seen > 10, "several lists were checked: {seen}");
}
