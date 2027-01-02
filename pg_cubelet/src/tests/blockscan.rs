// ---- blocked scan and error-bound early stop ----

const RQ_FOUR_SETS: [&str; 4] = [
    "mixture_768_cosine",
    "unnormalised_128_l2",
    "offset_cluster_256_ip",
    "unnormalised_cosine_200",
];

struct Built {
    case: RqCase,
    data: tk::Mixture,
    table: String,
    index: String,
    queries: Vec<String>,
}

/// One of the recall sets (20,000 rows, 200 data-like queries)
/// with a native index, scans in `auto`: only its first batch
/// stops early (an explicit `off` rescores the whole pool).
fn rq_built(name: &str) -> Built {
    let case = rq_case(name);
    let data = tk::mixture(&case.spec, 20_000, 200, case.data_seed);
    let table = format!("rq_p2_{name}");
    rq_table(&table, case.spec.dim, "");
    rq_load(&table, 1, &data.vectors, None);
    let index = rq_index(
        &table,
        case.metric,
        "",
        &format_sql("seed = %L", &[&case.index_seed]),
    );
    rq_assert_format_3(&index);
    set_iterative_scan("auto");
    let queries =
        data.queries.iter().map(|q| rq_literal(q)).collect();

    Built {
        case,
        data,
        table,
        index,
        queries,
    }
}

/// Probe exactly `lists` lists (the fraction rounds up to that
/// many).
fn rq_probe_lists(
    index: &str,
    lists: f64,
) {
    let n_lists = f64::from(index_meta(index).n_lists);
    Spi::run(&format_sql(
        "SET cubelet.scan_fraction = %L",
        &[&((lists - 0.5) / n_lists)],
    ))
    .expect("probe a fixed list count");
}

fn rq_prune(on: bool) {
    Spi::run(if on {
        "SET cubelet.scan_prune = on"
    } else {
        "SET cubelet.scan_prune = off"
    })
    .expect("set scan_prune");
}

/// The index's answers to `queries` (behind `where_sql`) and the
/// rows each scan rescored.
fn rq_run_where(
    table: &str,
    metric: RqMetric,
    where_sql: &str,
    queries: &[String],
    k: usize,
) -> (Vec<Vec<i64>>, Vec<i64>) {
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    let (mut ids, mut rescored) = (Vec::new(), Vec::new());
    for q in queries {
        ids.push(rq_ids(&rq_query_sql(
            table, metric, where_sql, q, k,
        )));
        rescored.push(scan_stats().rescored);
    }
    Spi::run("SET enable_seqscan = on").expect("seqscan on");

    (ids, rescored)
}

/// The index's answers to the set's queries and the rows each
/// scan rescored.
fn rq_run(
    b: &Built,
    k: usize,
) -> (Vec<Vec<i64>>, Vec<i64>) {
    rq_run_where(&b.table, b.case.metric, "", &b.queries, k)
}

/// The pruned scan returns the ids of the unpruned one at the
/// same lists and pool, query by query: its bound never drops
/// a candidate of the top `LIMIT`. The `LIMIT` is a third of the
/// rank the bound is taken at (`k` = a tenth of the pool): the
/// bound at the very rank served is a probabilistic
/// statement, not tested for identity here.
fn native_prune_case(name: &str) {
    // `auto` (see `rq_built`): its first batch stops early, an
    // explicit `off` rescores the pool.
    let b = rq_built(name);
    rq_assert_uses_index(&b.table, b.case.metric, "", &b.queries[0]);
    let truth = rq_exact(&b.table, b.case.metric, "", &b.queries, 10);

    rq_probe_lists(&b.index, RQ_PROBED_LISTS);
    let (mut off_total, mut on_total) = (0i64, 0i64);
    for (multiplier, limit) in [(3, 10), (5, 10), (10, 10), (10, 30)]
    {
        rq_set_pool(multiplier);
        rq_prune(false);
        let (off, off_rescored) = rq_run(&b, limit);
        rq_prune(true);
        let (on, on_rescored) = rq_run(&b, limit);
        assert_eq!(
            on,
            off,
            "{name}: pool {}, LIMIT {limit}: the pruned scan \
             returns the unpruned scan's ids",
            multiplier * 100
        );
        for (q, (a, o)) in
            on_rescored.iter().zip(&off_rescored).enumerate()
        {
            assert!(
                a <= o,
                "{name}: query {q} rescored {a} pruned, {o} unpruned"
            );
            assert!(
                *a >= 100.min(multiplier as i64 * 100).min(*o),
                "{name}: query {q}: the floor of 100 rows is \
                 rescored, got {a}"
            );
            assert!(
                *o <= multiplier as i64 * 100,
                "the pool is the cap"
            );
        }
        off_total += off_rescored.iter().sum::<i64>();
        on_total += on_rescored.iter().sum::<i64>();
        stat_line(&format!(
            "native_prune {name}: pool {} (k {}), LIMIT {limit}: \
             mean rows rescored {:.1} pruned, {:.1} unpruned",
            multiplier * 100,
            (multiplier * 10).max(10),
            on_rescored.iter().sum::<i64>() as f64
                / on_rescored.len() as f64,
            off_rescored.iter().sum::<i64>() as f64
                / off_rescored.len() as f64
        ));
    }
    eprintln!(
        "native_prune {name}: rows rescored over 800 scans \
         {on_total} pruned, {off_total} unpruned"
    );
    assert!(on_total <= off_total);

    rq_set_pool(3);
    rq_prune(true);
    let (rows, rescored) = rq_run(&b, 100);
    assert!(
        rows.iter().all(|ids| ids.len() == 100),
        "{name}: a LIMIT of 100 is filled at a pool of 300"
    );
    assert!(
        rescored.iter().all(|&r| r <= 300),
        "{name}: by the first batch alone, no continuation: \
         {rescored:?}"
    );

    Spi::run("RESET cubelet.scan_fraction")
        .expect("calibrated lists");
    Spi::run("RESET cubelet.rescore_multiplier")
        .expect("calibrated pool");
    rq_prune(false);
    let (off, off_rescored) = rq_run(&b, 10);
    rq_prune(true);
    let (on, on_rescored) = rq_run(&b, 10);
    assert_eq!(
        on, off,
        "{name}: identical ids at the calibrated defaults"
    );
    let (recall_on, recall_off) =
        (pooled_recall(&truth, &on), pooled_recall(&truth, &off));
    let mean =
        |v: &[i64]| v.iter().sum::<i64>() as f64 / v.len() as f64;
    let calibrated = calib_of(&b.index);
    stat_line(&format!(
        "native_prune {name}: calibrated (nprobe {:?}, pool {:?}): \
         rows rescored {:.1} pruned, {:.1} unpruned; recall@10 \
         {recall_on:.4} pruned, {recall_off:.4} unpruned",
        calibrated.nprobe,
        calibrated.pool,
        mean(&on_rescored),
        mean(&off_rescored)
    ));
    assert!(recall_on >= recall_off);
    assert!(
        recall_on >= 0.95 - CALIB_TOLERANCE,
        "{name}: {recall_on:.4}"
    );
    let _ = &b.data;
}

#[pg_test]
fn native_prune_matches_the_unpruned_scan_on_mixture_768_cosine() {
    native_prune_case(RQ_FOUR_SETS[0]);
}

#[pg_test]
fn native_prune_matches_the_unpruned_scan_on_unnormalised_128_l2() {
    native_prune_case(RQ_FOUR_SETS[1]);
}

#[pg_test]
fn native_prune_matches_the_unpruned_scan_on_offset_cluster_256_ip() {
    native_prune_case(RQ_FOUR_SETS[2]);
}

#[pg_test]
fn native_prune_matches_the_unpruned_scan_on_unnormalised_cosine_200()
{
    native_prune_case(RQ_FOUR_SETS[3]);
}

#[pg_test]
fn native_prune_stops_early_where_the_bound_allows_and_the_pool_is_the_cap()
 {
    // `auto` (see `rq_built`): its first batch stops early, an
    // explicit `off` rescores the pool.
    let b = rq_built("offset_cluster_256_ip");
    rq_probe_lists(&b.index, RQ_PROBED_LISTS);
    rq_set_pool(3);
    let query = &b.queries[0];
    let sql = rq_query_sql(&b.table, b.case.metric, "", query, 10);
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");

    rq_prune(false);
    assert_eq!(rq_ids(&sql).len(), 10);
    let (off, off_detail) = (scan_stats(), scan_detail());
    assert_eq!(
        off.rescored, 300,
        "unpruned rescores the whole pool: {off:?}"
    );
    assert_eq!(off.lists_probed, 25);
    assert!(
        off_detail.0 >= off_detail.1 && off_detail.1 >= 300,
        "scanned {} >= admitted {} >= the pool",
        off_detail.0,
        off_detail.1
    );
    assert!(
        off_detail.2 > 0,
        "blocks past the admission bound are skipped: {off_detail:?}"
    );

    rq_prune(true);
    assert_eq!(rq_ids(&sql).len(), 10);
    let (on, on_detail) = (scan_stats(), scan_detail());
    assert_eq!(
        on_detail, off_detail,
        "the scan phase does not depend on the early stop"
    );
    assert!(
        (100..=300).contains(&on.rescored) && on.rescored < 300,
        "pruned rescores between the floor and the pool, fewer on \
         this set: {on:?}"
    );
    assert_eq!((on.batches, on.deepened, on.capped), (1, 0, false));

    set_iterative_scan("off");
    assert_eq!(rq_ids(&sql).len(), 10);
    assert_eq!(
        scan_stats().rescored,
        300,
        "an explicit off rescores the whole pool, scan_prune on"
    );
    set_iterative_scan("auto");

    rq_set_pool(1);
    assert_eq!(rq_ids(&sql).len(), 10);
    assert_eq!(
        scan_stats().rescored,
        100,
        "a pool of 100 is also the floor"
    );
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
}

/// An explicit `off` rescores the whole pool; only
/// `auto`'s first batch stops early. Behind a residual
/// `WHERE` the index cannot push (1 % pass), the pruned batch
/// left the executor a third of the pool to filter.
#[pg_test]
fn native_prune_explicit_off_rescores_the_whole_pool_behind_a_residual_where()
 {
    let case = rq_case("offset_cluster_256_ip");
    let data = tk::mixture(&case.spec, 20_000, 30, 0x2B01);
    let (table, residual, pool) =
        ("rq_p2b_resid", "WHERE tenant = 7", 1_000i64);
    rq_table(table, case.spec.dim, ", tenant int4");
    rq_load(table, 1, &data.vectors, Some(&|id: i64| id % 100));
    let index = rq_index(
        table,
        case.metric,
        "",
        &format_sql("seed = %L", &[&case.index_seed]),
    );
    rq_assert_format_3(&index);
    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();
    rq_assert_uses_index(table, case.metric, residual, &queries[0]);
    let truth = rq_exact(table, case.metric, residual, &queries, 10);
    rq_probe_lists(&index, RQ_PROBED_LISTS);
    rq_set_pool(10);

    let mean =
        |v: &[i64]| v.iter().sum::<i64>() as f64 / v.len() as f64;
    let mean_rows = |r: &[Vec<i64>]| {
        r.iter().map(Vec::len).sum::<usize>() as f64 / r.len() as f64
    };
    set_iterative_scan("auto");
    let (_, auto_rescored) =
        rq_run_where(table, case.metric, "", &queries, 10);
    assert!(
        mean(&auto_rescored) < 0.7 * pool as f64,
        "premise: auto's first batch stops early on this set: {:.0} \
         of {pool} rescored",
        mean(&auto_rescored)
    );

    set_iterative_scan("off");
    rq_prune(true);
    let (rows, rescored) =
        rq_run_where(table, case.metric, residual, &queries, 10);
    rq_prune(false);
    let (whole, whole_rescored) =
        rq_run_where(table, case.metric, residual, &queries, 10);
    let (recall, whole_recall) =
        (pooled_recall(&truth, &rows), pooled_recall(&truth, &whole));
    stat_line(&format!(
        "native_prune off behind a 1 % residual (20,000 x 256d, \
         pool {pool}, LIMIT 10): recall {recall:.3} ({:.1} rows, \
         {:.0} rescored), scan_prune = off {whole_recall:.3} ({:.1} \
         rows, {:.0} rescored)",
        mean_rows(&rows),
        mean(&rescored),
        mean_rows(&whole),
        mean(&whole_rescored)
    ));
    assert!(
        whole_rescored.iter().all(|&r| r == pool),
        "premise: scan_prune = off rescores the pool: \
         {whole_rescored:?}"
    );
    assert!(
        rescored.iter().all(|&r| r == pool),
        "off rescores the whole pool: {rescored:?}"
    );
    assert_eq!(rows, whole, "the rows scan_prune = off returns");
    assert!(
        recall >= whole_recall && mean_rows(&whole) >= 5.0,
        "recall {recall:.3} against {whole_recall:.3}, {:.1} rows",
        mean_rows(&whole)
    );
}

/// At a pool of 300 `auto` and `off` return the same `LIMIT 10`
/// ids (the certified top 30 agree), `auto` rescoring fewer rows;
/// `off` serves `LIMIT 100` from all 300, not a pruned subset.
#[pg_test]
fn native_prune_auto_stops_early_with_offs_top_10_and_off_serves_limit_100_from_the_pool()
 {
    let b = rq_built("offset_cluster_256_ip");
    rq_probe_lists(&b.index, RQ_PROBED_LISTS);
    rq_set_pool(3);
    let run = |mode: &str, prune: bool, limit: usize| {
        set_iterative_scan(mode);
        rq_prune(prune);
        rq_run(&b, limit)
    };

    let (off, off_rescored) = run("off", true, 10);
    let (auto, auto_rescored) = run("auto", true, 10);
    stat_line(&format!(
        "native_prune LIMIT 10, pool 300 (20,000 x 256d): mean rows \
         rescored {:.1} auto, {:.1} off",
        auto_rescored.iter().sum::<i64>() as f64
            / auto_rescored.len() as f64,
        off_rescored.iter().sum::<i64>() as f64
            / off_rescored.len() as f64
    ));
    assert_eq!(
        auto, off,
        "LIMIT 10: auto's first batch holds off's top 10"
    );
    assert!(
        off_rescored.iter().all(|&r| r == 300),
        "off rescores the pool: {off_rescored:?}"
    );
    assert!(
        auto_rescored.iter().all(|&r| r <= 300)
            && auto_rescored.iter().sum::<i64>()
                < off_rescored.iter().sum::<i64>(),
        "auto stops early where the bound allows: {auto_rescored:?}"
    );

    let (off, off_rescored) = run("off", true, 100);
    let (whole, _) = run("off", false, 100);
    assert!(
        off.iter().all(|ids| ids.len() == 100),
        "LIMIT 100 is filled from a pool of 300"
    );
    assert!(
        off_rescored.iter().all(|&r| r == 300),
        "off rescores the pool: {off_rescored:?}"
    );
    assert_eq!(
        off, whole,
        "the ids of the whole pool, not of a pruned subset"
    );
}

/// `LIMIT 100` at a pool of 200 to 500 under `auto`: the first
/// batch alone fills it (the floor), its first `k` ranks (`k`
/// = a tenth of the pool) are the pool's exact top `k` and the
/// ranks after them are rows the walk fetched, in the order
/// the whole pool gives (`off` rescores all of it). Beyond `k` it
/// is not the pool's top 100 that is promised. The bound is
/// probabilistic at rank `k` itself (as in
/// `native_prune_case`): a third of `k` is exact for every query,
/// `k` for all but one in 60.
#[pg_test]
fn native_prune_limit_100_fills_certifies_the_pools_top_k_and_orders_the_rest_exactly()
 {
    let b = rq_built("offset_cluster_256_ip");
    rq_probe_lists(&b.index, RQ_PROBED_LISTS);
    let queries = &b.queries[..60];
    let run = |mode: &str, limit: usize| {
        set_iterative_scan(mode);
        rq_run_where(&b.table, b.case.metric, "", queries, limit)
    };
    for multiplier in [2usize, 3, 5] {
        let (pool, k) = (multiplier * 100, (multiplier * 10).max(10));
        rq_set_pool(multiplier as i32);
        let (whole, whole_rescored) = run("off", pool);
        assert!(
            whole.iter().all(|ids| ids.len() == pool)
                && whole_rescored.iter().all(|&r| r == pool as i64),
            "premise: off returns the whole pool of {pool}: \
             {whole_rescored:?}"
        );
        let (auto, auto_rescored) = run("auto", 100);

        let (mut differing, mut short_of_top_k) = (0, 0);
        for (q, (ids, pool_ids)) in
            auto.iter().zip(&whole).enumerate()
        {
            assert_eq!(
                ids.len(),
                100,
                "pool {pool}, query {q}: the batch is filled"
            );
            assert_eq!(
                ids[..k / 3],
                pool_ids[..k / 3],
                "pool {pool}, query {q}: ranks 1..={} are the \
                 pool's exact top",
                k / 3
            );
            short_of_top_k += usize::from(ids[..k] != pool_ids[..k]);
            let mut from = 0;
            for id in ids {
                let at = pool_ids[from..]
                    .iter()
                    .position(|p| p == id)
                    .unwrap_or_else(|| {
                        panic!(
                            "pool {pool}, query {q}: row {id} is \
                             not a row of the pool, or is out of \
                             its order"
                        )
                    });
                from += at + 1;
            }
            differing += usize::from(ids[..] != pool_ids[..100]);
            let rescored = auto_rescored[q];
            assert!(
                (100..=pool as i64).contains(&rescored),
                "pool {pool}, query {q}: the first batch alone, \
                 floor to pool: {rescored}"
            );
        }
        assert!(
            short_of_top_k <= 1,
            "pool {pool}: {short_of_top_k} of {} queries lost a row \
             of the pool's top {k}",
            queries.len()
        );
        assert!(
            auto_rescored.iter().sum::<i64>()
                < whole_rescored.iter().sum::<i64>(),
            "premise: the early stop fires at pool {pool}"
        );
        stat_line(&format!(
            "native_prune LIMIT 100, pool {pool} (k {k}): \
             {differing} of {} queries return other rows than the \
             pool's top 100, {short_of_top_k} lost one of its top \
             {k} (mean rows rescored {:.1} of {pool})",
            queries.len(),
            auto_rescored.iter().sum::<i64>() as f64
                / auto_rescored.len() as f64
        ));
    }
    set_iterative_scan("auto");
}

/// Heap rows deleted but not yet vacuumed keep their index
/// entries: candidates that fetch nothing. They must not
/// count towards the rows a `LIMIT` of up to 100 was promised,
/// with the early stop on or off: half of the rows gone, the
/// pool of 300 still holds 100 live ones.
#[pg_test]
fn native_prune_rows_the_heap_no_longer_has_do_not_count_towards_the_floor()
 {
    let (n, dim) = (6_000usize, 128usize);
    let data =
        rq_native_table("prune_dead", RQ_L2, dim, n, 0xDEAD, None);
    let index = rq_index(
        "prune_dead",
        RQ_L2,
        "",
        "n_lists = 6, small_n_threshold = 10, seed = 8",
    );
    rq_assert_format_3(&index);
    Spi::run(
        r#"
            DELETE FROM prune_dead
            WHERE
                id % 2 = 0
        "#,
    )
    .expect("delete half the rows");
    Spi::run("SET cubelet.scan_fraction = 1.0").expect("every list");
    rq_set_pool(3);
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    for on in [false, true] {
        rq_prune(on);
        for (q, query) in data.queries.iter().take(20).enumerate() {
            let ids = rq_ids(&rq_query_sql(
                "prune_dead",
                RQ_L2,
                "",
                &rq_literal(query),
                100,
            ));
            assert_eq!(
                ids.len(),
                100,
                "prune {on}, query {q}: the LIMIT is filled"
            );
            assert!(
                ids.iter().all(|id| id % 2 == 1),
                "only live rows"
            );
            assert_eq!(
                scan_stats().batches,
                1,
                "prune {on}, query {q}: by the first batch alone"
            );
        }
    }
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
}

#[pg_test]
fn native_prune_gucs_default_on_and_validate() {
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.scan_prune")
            .unwrap()
            .unwrap(),
        "on"
    );
    rq_prune(false);
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.scan_prune")
            .unwrap()
            .unwrap(),
        "off"
    );
    Spi::run("RESET cubelet.scan_prune").expect("reset");
    assert_eq!(
        Spi::get_one::<String>("SHOW cubelet.scan_prune")
            .unwrap()
            .unwrap(),
        "on"
    );
    let error = sql_error("SET cubelet.scan_prune = 'sometimes'");
    assert!(error.message.contains("scan_prune"), "{error:?}");
}

/// An iterative scan never stops its rescore early: a batch
/// returned short would hand the candidates it left out over
/// after farther rows (and `strict_order` would drop them).
/// Behind a 1 % and a 10 % key it rescores the same rows and
/// returns the same ids with `scan_prune` on as
/// off, and fills `LIMIT 100` either way. `auto`, whose first batch
/// does stop early, shows that these batches are large enough to.
#[pg_test]
fn native_prune_iterative_scan_fills_limit_100_with_the_ids_of_the_unpruned_scan()
 {
    let case = rq_case("unnormalised_128_l2");
    let data = tk::mixture(&case.spec, 20_000, 40, 0x17E9);
    let tenant = |id: i64| -> i64 {
        if id % 100 == 0 {
            7
        } else if id % 10 == 1 {
            8
        } else {
            id % 6
        }
    };
    let table = "rq_p2_iter";
    rq_table(table, 128, ", tenant int4");
    rq_load(table, 1, &data.vectors, Some(&tenant));
    let index = rq_index(table, RQ_L2, ", tenant", "seed = 47");
    rq_assert_format_3(&index);
    let queries: Vec<String> =
        data.queries.iter().map(|q| rq_literal(q)).collect();

    Spi::run("SET cubelet.force_scan_mode = 'h'")
        .expect("force mode H");
    Spi::run("SET cubelet.scan_fraction = 0.1")
        .expect("a small first batch");
    rq_set_pool(2);
    rq_assert_uses_index(
        table,
        RQ_L2,
        "WHERE tenant = 7",
        &queries[0],
    );
    Spi::run("SET enable_seqscan = OFF").expect("index scans only");
    set_iterative_scan("auto");
    let first_batch = |on: bool| {
        rq_prune(on);
        rq_ids(&rq_query_sql(
            table,
            RQ_L2,
            "WHERE tenant = 8",
            &queries[0],
            10,
        ));

        scan_stats().rescored
    };
    let (pruned, whole) = (first_batch(true), first_batch(false));
    assert!(pruned < whole, "premise: {pruned} of {whole}");

    for (order, key, share) in [
        ("relaxed_order", 7, "1 %"),
        ("relaxed_order", 8, "10 %"),
        ("strict_order", 8, "10 %"),
    ] {
        set_iterative_scan(order);
        let where_sql = format_sql("WHERE tenant = %L", &[&key]);
        let run = |on: bool| -> Vec<(Vec<i64>, i64)> {
            rq_prune(on);
            queries
                .iter()
                .take(20)
                .map(|q| {
                    let ids = rq_ids(&rq_query_sql(
                        table, RQ_L2, &where_sql, q, 100,
                    ));
                    (ids, scan_stats().rescored)
                })
                .collect()
        };
        let (off, on) = (run(false), run(true));
        for (q, (a, b)) in on.iter().zip(&off).enumerate() {
            assert_eq!(
                a.0.len(),
                100,
                "{share} key, query {q}: the LIMIT is filled"
            );
            assert_eq!(
                a.0, b.0,
                "{share} key, query {q}: the ids of the unpruned \
                 scan"
            );
            assert_eq!(
                a.1, b.1,
                "{share} key, query {q}: an iterative scan rescores \
                 whole batches, the early stop is not applied"
            );
        }
    }
}

/// Every page's blocks hold what the documented layout says, at
/// the narrow code (blocks of 32, 150 records a page) and at
/// 768 dimensions (blocks of 64, 64 a page), for a list that ends
/// in a partial block and for one that spans several pages;
/// and a scan reads them back.
#[pg_test]
fn native_block_layout_65_and_1000_records() {
    for (dim, lanes, per_page) in
        [(100usize, 32usize, 150usize), (768, 64, 64)]
    {
        let code_bytes = tk::padded(dim) / 8;
        assert_eq!(
            rq_block_geometry(code_bytes, false),
            (lanes, per_page),
            "the layout rule at {dim} dimensions"
        );
        for total in [65usize, 1_000] {
            let table = format!("blk_layout_{dim}_{total}");
            rq_native_table(
                &table,
                RQ_L2,
                dim,
                total,
                0xB10C + total as u64,
                None,
            );
            let index = rq_index(
                &table,
                RQ_L2,
                "",
                "n_lists = 1, small_n_threshold = 10, seed = 5",
            );
            rq_assert_format_3(&index);
            let counts: Vec<i32> = Spi::get_one_with_args(
                r#"
                    SELECT ARRAY_AGG(n_records ORDER BY blkno)
                    FROM cubelet._debug_list_pages($1::REGCLASS)
                "#,
                &[index.as_str().into()],
            )
            .expect("page counts")
            .expect("the list has pages");
            let mut want = vec![per_page as i32; total / per_page];
            if total % per_page > 0 {
                want.push((total % per_page) as i32);
            }
            assert_eq!(counts, want, "dim {dim}, {total} records");
            rq_assert_pages_hold_reference_codes(
                &index,
                &table,
                RQ_L2,
                false,
                150,
                &[],
            );

            Spi::run("SET cubelet.scan_fraction = 1.0")
                .expect("probe the list");
            rq_set_pool(10);
            let queries: Vec<String> = (1..=20i64)
                .map(|id| {
                    rq_literal(
                        &vector_of(&table, id * 3, "embedding")
                            .expect("a stored row"),
                    )
                })
                .collect();
            let truth = rq_exact(&table, RQ_L2, "", &queries, 10);
            for on in [false, true] {
                rq_prune(on);
                assert_eq!(
                    rq_via_index(&table, RQ_L2, "", &queries, 10),
                    truth,
                    "dim {dim}, {total} records, prune {on}: every \
                     row is rescored or provably out"
                );
            }
        }
    }
}

/// Dropping records leaves partial blocks and pages: the sweep
/// rebuilds each page's blocks and every array stays aligned
/// with its record.
#[pg_test]
fn native_block_vacuum_compaction_keeps_blocks_valid() {
    let (n, dim) = (1_000usize, 100usize);
    rq_native_table("blk_vac", RQ_L2, dim, n, 0xBAC, None);
    let index = rq_index(
        "blk_vac",
        RQ_L2,
        "",
        "n_lists = 3, small_n_threshold = 10, seed = 6",
    );
    rq_assert_format_3(&index);
    let page_counts = || -> Vec<i32> {
        Spi::get_one_with_args(
            r#"
                SELECT ARRAY_AGG(n_records ORDER BY list_idx, blkno)
                FROM cubelet._debug_list_pages($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        )
        .expect("page counts")
        .expect("pages")
    };
    let ctids = ctid_map("blk_vac");
    // The heap rows go in SQL (the test transaction cannot
    // VACUUM) and the index sweep is run on their TIDs,
    // as VACUUM's `ambulkdelete` would.
    // `select` picks the rows' ids.
    let drop_rows = |select: &str| {
        let ids: Vec<i64> = Spi::connect(|client| {
            client
                .select(select, None, &[])
                .expect("select the rows to drop")
                .map(|row| {
                    row.get_by_name::<i64, _>("id").unwrap().unwrap()
                })
                .collect()
        });
        let dead_set: std::collections::HashSet<(
            pg_sys::BlockNumber,
            pg_sys::OffsetNumber,
        )> = ids
            .iter()
            .map(|id| {
                let (block, offset) = ctids[&id.to_string()]
                    .split_once(':')
                    .expect("block:offset");
                (block.parse().unwrap(), offset.parse().unwrap())
            })
            .collect();
        Spi::run_with_args(
            r#"
                DELETE FROM blk_vac
                WHERE
                    id = ANY ($1)
            "#,
            &[ids.clone().into()],
        )
        .expect("delete");
        let sweep = {
            let rel_open = open_index_oid(am_format_oid(&index));
            let rel = rel_open.index();
            let meta = crate::engine::metapage::read(rel);
            let stats = crate::engine::vacuum::bulk_delete(
                rel,
                &meta,
                crate::engine::vacuum::dead_set_predicate(dead_set),
            );
            drop(rel_open);
            stats
        };
        assert_eq!(sweep.dead, ids.len() as u64);
        ids.len()
    };
    let live = |sql: &str| -> i64 {
        Spi::get_one(sql).expect("count").expect("a count")
    };
    let before = page_counts();

    let dropped = drop_rows(
        r#"
            SELECT id
            FROM blk_vac
            WHERE
                id % 3 = 0
        "#,
    );
    let pages = rq_assert_pages_hold_reference_codes(
        &index,
        "blk_vac",
        RQ_L2,
        false,
        300,
        &[],
    );
    assert_eq!(
        pages.lists.iter().map(Vec::len).sum::<usize>(),
        n - dropped
    );
    assert_eq!(
        page_counts().iter().sum::<i32>() as usize,
        n - dropped,
        "{before:?}"
    );

    drop_rows(
        r#"
            SELECT id
            FROM blk_vac
            WHERE
                id <= 800
                AND id % 17 <> 0
        "#,
    );
    let pages = rq_assert_pages_hold_reference_codes(
        &index,
        "blk_vac",
        RQ_L2,
        false,
        300,
        &[],
    );
    let remaining = live(
        r#"
            SELECT COUNT(*)
            FROM blk_vac
        "#,
    );
    assert_eq!(
        pages.lists.iter().map(Vec::len).sum::<usize>() as i64,
        remaining
    );
    assert!(
        page_counts().iter().any(|n| *n > 0 && *n < 32),
        "a page is left with less than one block: {:?}",
        page_counts()
    );

    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe every list");
    rq_set_pool(10);
    let queries: Vec<String> = [850i64, 901, 998, 17, 34]
        .iter()
        .map(|id| {
            rq_literal(
                &vector_of("blk_vac", *id, "embedding")
                    .expect("a stored row"),
            )
        })
        .collect();
    let truth = rq_exact("blk_vac", RQ_L2, "", &queries, 10);

    for on in [false, true] {
        rq_prune(on);
        assert_eq!(
            rq_via_index("blk_vac", RQ_L2, "", &queries, 10),
            truth,
            "prune {on}"
        );
    }
}

/// An insert appends to the last block of the tail page, opens
/// the next block at a multiple of the block width and the
/// next page at the page's capacity; every record stays decodable
/// and findable.
#[pg_test]
fn native_block_insert_into_the_tail_block() {
    let (dim, built, total) = (100usize, 60usize, 170usize);
    let spec = tk::MixtureSpec {
        dim,
        components: 14,
        centre_norm: 2.0,
        offset_norm: 3.0,
        offset_components: 0,
        rank: 8,
        factor_std: 0.4,
        noise_norm: 0.8,
        scale_range: None,
    };
    let data = tk::mixture(&spec, total, 10, 0x1A5E);
    rq_table("blk_ins", dim, "");
    rq_load("blk_ins", 1, &data.vectors[..built], None);
    let index = rq_index(
        "blk_ins",
        RQ_L2,
        "",
        "n_lists = 1, small_n_threshold = 10, seed = 7",
    );
    rq_assert_format_3(&index);
    Spi::run("SET cubelet.scan_fraction = 1.0")
        .expect("probe the list");
    rq_set_pool(10);

    for id in built + 1..=total {
        rq_load(
            "blk_ins",
            id as i64,
            &data.vectors[id - 1..id],
            None,
        );
        if [61, 64, 65, 96, 97, 128, 129, 150, 151, 170].contains(&id)
        {
            let counts: Vec<i32> = Spi::get_one_with_args(
                r#"
                    SELECT ARRAY_AGG(n_records ORDER BY blkno)
                    FROM cubelet._debug_list_pages($1::REGCLASS)
                "#,
                &[index.as_str().into()],
            )
            .expect("page counts")
            .expect("pages");
            let want: Vec<i32> = if id <= 150 {
                vec![id as i32]
            } else {
                vec![150, id as i32 - 150]
            };
            assert_eq!(counts, want, "after inserting row {id}");
            let pages = rq_assert_pages_hold_reference_codes(
                &index,
                "blk_ins",
                RQ_L2,
                false,
                400,
                &[],
            );
            assert_eq!(
                pages.lists[0].len(),
                id,
                "every row has its record"
            );
            let own = rq_literal(&data.vectors[id - 1]);
            for on in [false, true] {
                rq_prune(on);
                let found = rq_via_index(
                    "blk_ins",
                    RQ_L2,
                    "",
                    std::slice::from_ref(&own),
                    1,
                );
                assert_eq!(
                    found,
                    vec![vec![id as i64]],
                    "row {id} finds itself, prune {on}"
                );
            }
        }
    }
}

/// The rotation is built once per relcache lifetime, for inserts
/// and the directory alike, and again after an invalidation.
#[pg_test]
fn the_rotation_is_cached_until_an_invalidation() {
    use crate::engine::scan::{cached_directory, cached_rotation};
    am_format_native("rot_cached", false);
    let open = open_index_oid(am_format_oid("rot_cached_idx"));
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    let first = cached_rotation(index, &meta);
    assert!(
        std::rc::Rc::ptr_eq(&first, &cached_rotation(index, &meta)),
        "built once"
    );
    let directory = cached_directory(index, &meta);
    assert!(
        std::rc::Rc::ptr_eq(&first, &cached_rotation(index, &meta)),
        "the directory's read kept it"
    );
    assert_eq!(
        vec![directory.rotated(0)],
        as_stored(&[first.apply(directory.centroid(0))]),
        "the rotation of this index"
    );

    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    let meta = crate::engine::metapage::read(index);
    let fresh = cached_rotation(index, &meta);
    assert!(!std::rc::Rc::ptr_eq(&first, &fresh), "built again");
    assert_eq!(
        first.apply(directory.centroid(0)),
        fresh.apply(directory.centroid(0))
    );
}

/// A directory a scan holds stays readable across an
/// invalidation processed meanwhile: the invalidation evicts the
/// cache entry, the scan's reference keeps its directory, and the
/// next read builds an equal one.
#[pg_test]
fn a_held_directory_outlives_an_invalidation() {
    am_format_native("dir_held", false);
    let open = open_index_oid(am_format_oid("dir_held_idx"));
    let index = open.index();
    let meta = crate::engine::metapage::read(index);
    assert!(!meta.is_flat(), "fixture sanity: clustered build");
    let held = crate::engine::scan::cached_directory(index, &meta);

    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    assert!(
        !crate::engine::cache::is_cached(index.oid()),
        "the invalidation evicted the cache"
    );

    let fresh = crate::engine::scan::cached_directory(index, &meta);
    assert!(!std::rc::Rc::ptr_eq(&held, &fresh), "a new read");
    assert_eq!(held.n_entries(), fresh.n_entries());
    for i in 0..held.n_entries() {
        assert_eq!(held.centroid(i), fresh.centroid(i), "entry {i}");
        assert_eq!(held.rotated(i), fresh.rotated(i), "entry {i}");
        assert_eq!(
            held.list_head(i),
            fresh.list_head(i),
            "entry {i}"
        );
    }
    drop(open);
}

/// A relcache invalidation between `aminsert`'s metapage read and
/// its directory read evicts the cached metapage (a TOAST fetch
/// takes its lock afresh and processes pending invalidations, so
/// decoding a TOASTed vector there can): the insert reads block 0
/// again and lands its record.
#[pg_test]
fn an_insert_whose_metapage_cache_is_freed_midway_still_lands() {
    let dim = 8usize;
    rq_table("amcache_freed", dim, "");
    let rows: Vec<Vec<f32>> = (0..40)
        .map(|i| {
            (0..dim).map(|j| ((i * 7 + j * 3) % 11) as f32).collect()
        })
        .collect();
    rq_load("amcache_freed", 1, &rows, None);
    let index = rq_index(
        "amcache_freed",
        RQ_L2,
        "",
        "n_lists = 2, small_n_threshold = 10, seed = 7",
    );
    let records = || -> i64 {
        Spi::get_one_with_args(
            r#"
                SELECT SUM(n_records)::BIGINT
                FROM cubelet._debug_list_pages($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        )
        .expect("record count")
        .expect("records")
    };
    let before = records();
    let (block, offset): (i64, i64) = {
        let ctid: String = Spi::get_one(
            r#"
                SELECT ctid::TEXT
                FROM amcache_freed
                WHERE
                    id = 1
            "#,
        )
        .expect("ctid")
        .expect("a ctid");
        let (b, o) = ctid
            .trim_matches(|c| c == '(' || c == ')')
            .split_once(',')
            .expect("(block,offset)");
        (b.parse().expect("block"), o.parse().expect("offset"))
    };
    let rel_open = open_index_oid(am_format_oid(&index));
    let rel = rel_open.index();
    let meta = crate::engine::metapage::read(rel);
    assert!(!meta.is_flat(), "a clustered index reads the directory");
    rel.invalidate_relcache();
    crate::pg::command_counter_increment();
    assert!(
        !crate::engine::cache::is_cached(rel.oid()),
        "the invalidation evicted the cache"
    );
    crate::engine::insert::insert_row(
        rel,
        rows[0].clone(),
        None,
        (block as u32, offset as u16),
        &meta,
        |rows| panic!("a clustered index outgrew nothing: {rows:?}"),
    );
    drop(rel_open);
    assert_eq!(records(), before + 1, "the insert landed its record");
}

/// An insert into a tail page that already holds records writes
/// the record's slots in place (page layout 2 on): it logs about
/// a record's bytes for the list page, not an image of it.
#[pg_test]
fn an_insert_into_a_tail_page_logs_its_record_not_the_page() {
    let (dim, built, tries) = (100usize, 100usize, 3usize);
    let spec = tk::MixtureSpec {
        dim,
        components: 14,
        centre_norm: 2.0,
        offset_norm: 3.0,
        offset_components: 0,
        rank: 8,
        factor_std: 0.4,
        noise_norm: 0.8,
        scale_range: None,
    };
    let data = tk::mixture(&spec, built + tries, 10, 0x1A5E);
    rq_table("wal_ins", dim, "");
    rq_load("wal_ins", 1, &data.vectors[..built], None);
    let index = rq_index(
        "wal_ins",
        RQ_L2,
        "",
        "n_lists = 1, small_n_threshold = 10, seed = 7",
    );
    Spi::run("CREATE EXTENSION IF NOT EXISTS pg_walinspect")
        .expect("pg_walinspect");
    let scalar = |sql: &str| -> String {
        Spi::get_one::<String>(sql)
            .expect("a query")
            .expect("a value")
    };
    // The list page's own WAL, data and full images apart: only
    // this index's blocks past the metapage, so neither
    // the heap row nor another backend's WAL counts. A checkpoint
    // between two changes of a page logs a full image of
    // it, whatever the layout: then try again.
    let mut logged = Vec::new();
    for try_no in 0..tries {
        let id = built + 1 + try_no;
        let start =
            scalar("SELECT pg_current_wal_insert_lsn()::TEXT");
        rq_load(
            "wal_ins",
            id as i64,
            &data.vectors[id - 1..id],
            None,
        );
        // Flushes the WAL so far: pg_walinspect reads up to the
        // flush position.
        Spi::run("SELECT pg_switch_wal()").expect("switch wal");
        let (data_bytes, image_bytes): (i64, i64) = {
            let row = Spi::get_one_with_args::<String>(
                r#"
                    SELECT COALESCE(SUM(block_data_length),
                        0) || ',' || COALESCE(SUM(block_fpi_length),
                        0)
                    FROM pg_get_wal_block_info($1::PG_LSN,
                        pg_current_wal_flush_lsn(), FALSE)
                    WHERE
                        relfilenode
                            = pg_relation_filenode($2::REGCLASS)
                        AND relblocknumber <> 0
                "#,
                &[start.as_str().into(), index.as_str().into()],
            )
            .expect("a query")
            .expect("a value");
            let (d, i) = row.split_once(',').expect("two sums");
            (d.parse().expect("bytes"), i.parse().expect("bytes"))
        };
        logged.push((data_bytes, image_bytes));
        if image_bytes == 0 {
            break;
        }
    }
    let counts: Vec<i32> = Spi::get_one_with_args(
        r#"
            SELECT ARRAY_AGG(n_records ORDER BY blkno)
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[index.as_str().into()],
    )
    .expect("page counts")
    .expect("pages");
    assert_eq!(
        counts,
        vec![(built + logged.len()) as i32],
        "every row on the one list page"
    );
    // An image of the page would be ~8 KB (its arrays span the
    // page); the record's slots, its code's 32 bytes 32
    // apart in their block, take a few hundred.
    let &(data_bytes, image_bytes) =
        logged.last().expect("an insert");
    assert!(
        image_bytes == 0 && data_bytes < 1024,
        "inserts into a page of {built} records logged (data, \
         image) bytes {logged:?}"
    );
}

/// An in-place append refuses a list page whose `pd_lower` ends
/// before its arrays: generic WAL would zero the record's
/// slots above it, so the row would be lost with no error.
#[pg_test]
fn an_insert_into_a_list_page_whose_header_ends_before_its_arrays_is_a_corrupt_index()
 {
    let dim = 8usize;
    rq_table("short_lower", dim, "");
    let rows: Vec<Vec<f32>> = (0..40)
        .map(|i| {
            (0..dim).map(|j| ((i * 7 + j * 3) % 11) as f32).collect()
        })
        .collect();
    rq_load("short_lower", 1, &rows, None);
    let index = rq_index(
        "short_lower",
        RQ_L2,
        "",
        "n_lists = 1, small_n_threshold = 10, seed = 7",
    );
    let block: i64 = Spi::get_one_with_args(
        r#"
            SELECT blkno::BIGINT
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[index.as_str().into()],
    )
    .expect("the list page")
    .expect("a block");
    {
        let rel_open = open_index_oid(am_format_oid(&index));
        let rel = rel_open.index();
        // The page header and the list header only.
        crate::engine::insert::test_set_pd_lower(
            rel,
            block as u32,
            24 + crate::engine::pages::LIST_HEADER_SIZE as u16,
        );
        drop(rel_open);
    }
    let error = error_of(|| {
        Spi::run_with_args(
            r#"
                INSERT INTO short_lower
                VALUES
                    (41, $1::VECTOR)
            "#,
            &[rq_literal(&rows[0]).into()],
        )
        .expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
    });
    assert_sql_error(
        &error,
        "XX002",
        &["pd_lower 52 ends before its arrays"],
    );
    assert_sql_hint(&error, "REINDEX INDEX");
}

/// A logged edit above a page's `pd_lower` is refused: generic
/// WAL zeroes those bytes when the record finishes, so the
/// edit would vanish with no error. Here the first array
/// bytes of a list page whose `pd_lower` ends at its header.
#[pg_test]
fn a_logged_edit_above_pd_lower_is_refused_not_lost() {
    let dim = 8usize;
    rq_table("edit_lower", dim, "");
    let rows: Vec<Vec<f32>> = (0..40)
        .map(|i| {
            (0..dim).map(|j| ((i * 5 + j * 3) % 13) as f32).collect()
        })
        .collect();
    rq_load("edit_lower", 1, &rows, None);
    let index = rq_index(
        "edit_lower",
        RQ_L2,
        "",
        "n_lists = 1, small_n_threshold = 10, seed = 7",
    );
    let block: i64 = Spi::get_one_with_args(
        r#"
            SELECT blkno::BIGINT
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[index.as_str().into()],
    )
    .expect("the list page")
    .expect("a block");
    let block = block as u32;
    let open = open_index_oid(am_format_oid(&index));
    let idx = open.index();
    // The page header and the list header only.
    crate::engine::insert::test_set_pd_lower(idx, block, 24 + 8);

    // The rollback releases the page the unwind leaves locked.
    let outcome = crate::guard::rolled_back_caught(|| {
        use crate::engine::buffer::{self, Image, Lock};
        let mut page = idx.read(block, Lock::Exclusive);
        buffer::write(idx, [(&mut page, Image::Delta)], |[image]| {
            image.contents_mut()[8..12].fill(0xAB)
        });
    });
    let message = outcome
        .expect_err("an edit above pd_lower must not pass")
        .message;
    assert!(
        message.contains("out of range for slice of length 8"),
        "message = {message}"
    );
    drop(open);
}

/// An insert that extends a full tail whose `pd_lower` ends
/// inside its header is a corrupt-index error, not an internal
/// one: the link word it would write lies above `pd_lower`.
#[pg_test]
fn an_insert_past_a_full_tail_cut_at_its_header_is_corrupt() {
    let dim = 8usize;
    rq_table("full_tail", dim, "");
    let row = |i: usize| -> Vec<f32> {
        (0..dim).map(|j| ((i * 5 + j * 3) % 13) as f32).collect()
    };
    rq_load(
        "full_tail",
        1,
        &(0..40).map(row).collect::<Vec<_>>(),
        None,
    );
    let index = rq_index(
        "full_tail",
        RQ_L2,
        "",
        "n_lists = 1, small_n_threshold = 10, seed = 7",
    );
    let open = open_index_oid(am_format_oid(&index));
    let idx = open.index();
    let meta = crate::engine::metapage::read(idx);
    let capacity = crate::engine::pages::Geometry::new(
        meta.format,
        meta.code_bytes(),
        false,
    )
    .capacity;
    // Fill the single list's tail to capacity.
    let held = 40usize;
    assert!(held < capacity, "premise: one page holds the build");
    let more: Vec<Vec<f32>> = (held..capacity).map(row).collect();
    rq_load("full_tail", held as i64 + 1, &more, None);
    let (block, n): (i64, i32) = Spi::get_two_with_args(
        r#"
            SELECT
                blkno::BIGINT,
                n_records
            FROM cubelet._debug_list_pages($1::REGCLASS)
        "#,
        &[index.as_str().into()],
    )
    .map(|(b, n)| (b.expect("a block"), n.expect("a count")))
    .expect("the list page");
    assert_eq!(n as usize, capacity, "premise: the tail is full");
    idx.read(block as u32, crate::engine::buffer::Lock::Exclusive)
        .damage_lower(24 + 2);
    drop(open);

    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run_with_args(
            r#"
                INSERT INTO full_tail
                VALUES
                    ($1, $2::VECTOR)
            "#,
            &[
                (capacity as i64 + 1).into(),
                vector_literal(&row(capacity)).into(),
            ],
        )
    })
    .expect_err("the insert must refuse the tail");
    assert_eq!(
        caught.code,
        PgSqlErrorCode::ERRCODE_INDEX_CORRUPTED,
        "message = {}",
        caught.message
    );
    assert!(
        caught.message.contains("ends inside its header"),
        "message = {}",
        caught.message
    );
}

/// An ERROR inside VACUUM's bulk-delete callback (C code, which
/// longjmps) unwinds through the sweep, which holds a page
/// exclusively: the error is caught here rather than jumping
/// past these frames, and the held page is left to the abort,
/// not released after Postgres reset the interrupt holdoff.
#[pg_test]
fn an_error_in_the_bulk_delete_callback_unwinds_through_the_sweep() {
    unsafe extern "C-unwind" {
        // Declared here, unguarded, unlike `pg_sys::palloc`: its
        // ERROR longjmps, as a C callback's would.
        #[link_name = "palloc"]
        fn raw_palloc(size: usize) -> *mut std::ffi::c_void;
    }
    unsafe extern "C-unwind" fn failing(
        _: pg_sys::ItemPointer,
        _: *mut std::ffi::c_void,
    ) -> bool {
        // Above `MaxAllocSize`: "invalid memory alloc request
        // size".
        // SAFETY: deliberately raises: a request above
        // `MaxAllocSize` never allocates.
        unsafe { raw_palloc(usize::MAX) };

        false
    }

    am_format_native("bulk_cb_error", false);
    let open = open_index_oid(am_format_oid("bulk_cb_error_idx"));
    let idx = open.index();
    let meta = crate::engine::metapage::read(idx);

    // The rollback releases the page the unwind leaves locked.
    let outcome = crate::guard::rolled_back_caught(
        std::panic::AssertUnwindSafe(|| {
            // SAFETY: `failing` ignores its state.
            let is_dead = unsafe {
                crate::am::guarded_callback(
                    failing,
                    std::ptr::null_mut(),
                )
            };
            crate::engine::vacuum::bulk_delete(idx, &meta, is_dead);
        }),
    );
    let message = outcome
        .expect_err("the callback's ERROR must surface")
        .message;
    assert!(
        message.contains("invalid memory alloc request size"),
        "message = {message}"
    );
    drop(open);
}

/// An insert whose metapage is shorter than its payload is a
/// corrupt-index error naming the REINDEX, not an internal
/// error raised with the metapage locked.
#[pg_test]
fn an_insert_past_a_short_metapage_is_a_corrupt_index_error() {
    am_format_native("short_meta", false);
    let open = open_index_oid(am_format_oid("short_meta_idx"));
    // Cached before the damage, so the insert gets as far as the
    // counter: the record zeroes the payload above `pd_lower`.
    crate::engine::metapage::read(open.index());
    // The page header and the version tag only.
    crate::engine::insert::test_set_pd_lower(open.index(), 0, 24 + 4);
    drop(open);
    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run(
            r#"
                INSERT INTO short_meta
                VALUES
                    (100000, '[1,2,3,4]')
            "#,
        )
    })
    .expect_err("the insert must refuse the metapage");
    assert_eq!(
        caught.code,
        PgSqlErrorCode::ERRCODE_INDEX_CORRUPTED,
        "message = {}",
        caught.message
    );
    assert!(
        caught.message.contains("short of its"),
        "message = {}",
        caught.message
    );
}

/// An insert past a metapage whose `pd_lower` points past the page
/// is a corrupt-index error: generic WAL would copy the page back
/// over the shared buffers after it.
#[pg_test]
fn an_insert_past_a_metapage_lower_beyond_the_page_is_corrupt() {
    am_format_native("long_meta", false);
    let open = open_index_oid(am_format_oid("long_meta_idx"));
    open.index()
        .read(0, crate::engine::buffer::Lock::Exclusive)
        .damage_lower(9000);
    drop(open);
    let caught = crate::guard::rolled_back_caught(|| {
        Spi::run(
            r#"
            INSERT INTO long_meta
            VALUES
                (100000, '[1,2,3,4]')
        "#,
        )
    })
    .expect_err("the insert must refuse the metapage");
    assert_eq!(
        caught.code,
        PgSqlErrorCode::ERRCODE_INDEX_CORRUPTED,
        "message = {}",
        caught.message
    );
    assert!(
        caught.message.contains("pd_lower 9000"),
        "message = {}",
        caught.message
    );
}

/// A write to a page whose header bounds are out of order raises
/// with its pages unlocked, the good one too: the error's HINT
/// reads the catalogs, which may wait on a lock.
#[pg_test]
fn a_write_to_a_page_of_bad_bounds_raises_it_unlocked() {
    use crate::engine::buffer::{self, Image, Lock};

    am_format_native("bad_bounds", false);
    let open = open_index_oid(am_format_oid("bad_bounds_idx"));
    assert!(open.index().n_blocks() > 1, "two pages to write");
    let locked = crate::guard::rolled_back_caught(
        std::panic::AssertUnwindSafe(|| {
            let mut good = open.index().read(1, Lock::Exclusive);
            let mut bad = open.index().read(0, Lock::Exclusive);
            bad.damage_lower(9000);
            let raised = PgTryBuilder::new(
                std::panic::AssertUnwindSafe(|| {
                    buffer::write(
                        open.index(),
                        [
                            (&mut good, Image::Delta),
                            (&mut bad, Image::Delta),
                        ],
                        |_| (),
                    );
                    false
                }),
            )
            .catch_others(|_| true)
            .execute();
            assert!(raised, "the write must refuse the page");

            // Their drops only unpin them.
            [good.locked_by_me(), bad.locked_by_me()]
        }),
    )
    .expect("the ERROR is caught inside");
    assert_eq!(
        locked, [false; 2],
        "the pages are unlocked when the error is raised"
    );
}

/// A table's OID (a dropped index's, reused) opens as no
/// cubelet index rather than raising.
#[pg_test]
fn a_table_opens_as_no_index() {
    Spi::run(
        r#"
        CREATE TABLE open_not_index (
            id INTEGER
        )
    "#,
    )
    .expect("create table");
    let oid = Spi::get_one::<pg_sys::Oid>(
        "SELECT 'open_not_index'::REGCLASS::OID",
    )
    .expect("oid")
    .expect("an oid");
    assert!(
        crate::engine::buffer::OpenIndex::open(
            oid,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        )
        .is_none()
    );
}

/// The REINDEX hint names an index whose schema is gone without
/// an empty qualifier.
#[pg_test]
fn the_reindex_hint_survives_a_missing_schema() {
    assert_eq!(
        crate::errors::reindex_command(Some("s"), "Idx"),
        r#"REINDEX INDEX s."Idx""#
    );
    assert_eq!(
        crate::errors::reindex_command(None, "Idx"),
        r#"REINDEX INDEX "Idx""#
    );
}

/// The whole scan against a record-major model: the pages
/// decoded, every record scored with the calibration's
/// scorer, the best `pool` of the nearest lists rescored with
/// exact distances.
#[pg_test]
fn native_block_scan_matches_the_record_major_reference() {
    use crate::engine::{
        kernel::Kernel, metric::exact_distance, rotation::Rotation,
        scorer::Scorer,
    };

    for name in [
        "unnormalised_128_l2",
        "unnormalised_cosine_200",
        "offset_cluster_256_ip",
    ] {
        let case = rq_case(name);
        let data = tk::mixture(
            &case.spec,
            3_000,
            40,
            case.data_seed ^ 0x5CA9,
        );
        let table = format!("blk_ref_{name}");
        rq_table(&table, case.spec.dim, "");
        rq_load(&table, 1, &data.vectors, None);
        let index = rq_index(
            &table,
            case.metric,
            "",
            &format_sql(
                "seed = %L, small_n_threshold = 100",
                &[&case.index_seed],
            ),
        );
        rq_assert_format_3(&index);
        let pages = rq_decode(&index, false);
        let tids = rq_tid_ids(&table);
        let rotation = Rotation::new(pages.seed, pages.dim);
        let rotated: Vec<Vec<f32>> = pages
            .centroids
            .iter()
            .map(|c| rotation.apply(c))
            .collect();
        let (nprobe, pool) = (10usize, 200usize);

        let mut reference: Vec<Vec<i64>> = Vec::new();
        for q in &data.queries {
            let mut ranked: Vec<(usize, f32)> =
                (0..pages.lists.len())
                    .filter(|l| !pages.lists[*l].is_empty())
                    .map(|l| {
                        (
                            l,
                            exact_distance(
                                case.metric.engine,
                                q,
                                &pages.centroids[l],
                            ),
                        )
                    })
                    .collect();
            ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
            let mut scorer = Scorer::build(
                case.metric.engine,
                pages.seed,
                Kernel::detect(),
                &rotation,
                q,
            )
            .with_planes();
            let mut cands: Vec<(f32, (u32, u16))> = Vec::new();
            for &(list, _) in ranked.iter().take(nprobe) {
                scorer.prepare(
                    list as u32,
                    &pages.centroids[list],
                    &rotated[list],
                );
                for r in &pages.lists[list] {
                    cands.push((
                        scorer.key(&r.bits, r.dot, r.rnorm, r.rc),
                        r.tid,
                    ));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut exact: Vec<(f32, i64)> = cands
                .iter()
                .take(pool)
                .map(|(_, tid)| {
                    let id = tids[tid];
                    (
                        exact_distance(
                            case.metric.engine,
                            q,
                            &data.vectors[id as usize - 1],
                        ),
                        id,
                    )
                })
                .collect();
            exact.sort_by(|a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
            });
            reference
                .push(exact.iter().take(10).map(|e| e.1).collect());
        }

        Spi::run("SET cubelet.iterative_scan = 'off'")
            .expect("no iterative scan");
        let n_lists = f64::from(index_meta(&index).n_lists);
        Spi::run(&format_sql(
            "SET cubelet.scan_fraction = %L",
            &[&((nprobe as f64 - 0.5) / n_lists)],
        ))
        .expect("fixed lists");
        rq_set_pool((pool / 100) as i32);
        rq_prune(false);
        let queries: Vec<String> =
            data.queries.iter().map(|q| rq_literal(q)).collect();
        let found =
            rq_via_index(&table, case.metric, "", &queries, 10);
        assert_eq!(
            found, reference,
            "{name}: the scan equals the record-major model"
        );
    }
}

/// Codes too wide for 64 records on a page use blocks of 32
/// (1,536 dimensions) and 16 (2,000): the same layout,
/// decoded, scanned and pruned correctly.
#[pg_test]
fn native_block_wide_codes_use_narrower_blocks() {
    for (dim, lanes, per_page) in
        [(1_536usize, 32usize, 32usize), (2_000, 16, 16)]
    {
        let code_bytes = tk::padded(dim) / 8;
        assert_eq!(
            rq_block_geometry(code_bytes, false),
            (lanes, per_page),
            "{dim}-d"
        );
        let table = format!("blk_wide_{dim}");
        let data = rq_native_table(
            &table,
            RQ_L2,
            dim,
            400,
            0x71DE + dim as u64,
            None,
        );
        let index = rq_index(
            &table,
            RQ_L2,
            "",
            "n_lists = 4, small_n_threshold = 50, seed = 3",
        );
        rq_assert_format_3(&index);
        let max_page: i32 = Spi::get_one_with_args(
            r#"
                SELECT MAX(n_records)
                FROM cubelet._debug_list_pages($1::REGCLASS)
            "#,
            &[index.as_str().into()],
        )
        .expect("page counts")
        .expect("pages");
        assert_eq!(
            max_page as usize, per_page,
            "{dim}-d: full pages hold {per_page}"
        );
        rq_assert_pages_hold_reference_codes(
            &index,
            &table,
            RQ_L2,
            false,
            100,
            &[],
        );

        // `auto`: its first batch is the one that stops early (an
        // explicit `off` rescores the pool).
        set_iterative_scan("auto");
        Spi::run("SET cubelet.scan_fraction = 1.0")
            .expect("every list");
        rq_set_pool(10);
        let queries: Vec<String> = data
            .queries
            .iter()
            .take(20)
            .map(|q| rq_literal(q))
            .collect();
        let truth = rq_exact(&table, RQ_L2, "", &queries, 10);
        for on in [false, true] {
            rq_prune(on);
            let found = rq_via_index(&table, RQ_L2, "", &queries, 10);
            assert_eq!(found, truth, "{dim}-d, prune {on}");
        }
    }
}

/// The rows read-ahead took so far, in this backend
/// (`heap::TEST_READ_AHEAD`).
fn read_ahead_rows() -> u64 {
    crate::engine::heap::TEST_READ_AHEAD
        .load(std::sync::atomic::Ordering::Relaxed)
}

/// Every scan asks for the pages of the rows it will rescore, all
/// but the first row's, and for none with
/// `effective_io_concurrency` at 0, the tablespace's before the
/// session's. The answers are the same.
#[pg_test]
fn a_scan_reads_ahead_in_the_table() {
    install_am_opclasses();
    let table = "read_ahead";
    halfvec_table(table, 32, 2_000);
    // `off` rescores its whole pool: none is asked for in vain.
    set_iterative_scan("off");
    for (threshold, mode) in [(10_000, "l"), (100, "h"), (100, "l")] {
        Spi::run(&format_sql(
            "CREATE INDEX read_ahead_idx ON %I USING cubelet \
             (embedding vector_l2_ops, tenant) WITH \
             (small_n_threshold = %L, seed = 9)",
            &[&table, &threshold],
        ))
        .expect("create index");
        Spi::run(&format_sql(
            "SET cubelet.force_scan_mode = %L",
            &[&mode],
        ))
        .expect("force the mode");
        for filtered in [false, true] {
            let case = format!("{threshold}, {mode}, {filtered}");
            let scan = || {
                let before = read_ahead_rows();
                let ids = if filtered {
                    let sql = tenant_nearest_sql(
                        table,
                        "embedding",
                        "<->",
                        97,
                    );
                    on_path(false, || rq_ids(&sql))
                } else {
                    nearest_by(
                        table,
                        "embedding",
                        "<->",
                        97,
                        10,
                        false,
                    )
                };
                assert_eq!(ids.len(), 10, "{case}");

                (
                    ids,
                    read_ahead_rows() - before,
                    scan_stats().rescored,
                )
            };
            Spi::run("SET effective_io_concurrency = 0")
                .expect("no read-ahead");
            let (plain, none, _) = scan();
            assert_eq!(none, 0, "{case}");
            Spi::run("SET effective_io_concurrency = 16")
                .expect("read ahead");
            let (ids, ahead, rescored) = scan();
            assert_eq!(ids, plain, "{case}");
            assert!(rescored >= 100, "{case}: {rescored}");
            assert_eq!(ahead, rescored as u64 - 1, "{case}");
            Spi::run(
                "ALTER TABLESPACE pg_default SET \
                 (effective_io_concurrency = 0)",
            )
            .expect("none in the tablespace");
            assert_eq!(scan().1, 0, "{case}: the tablespace's");
            Spi::run(
                "ALTER TABLESPACE pg_default RESET \
                 (effective_io_concurrency)",
            )
            .expect("reset the tablespace");
        }
        Spi::run("DROP INDEX read_ahead_idx").expect("drop index");
    }
}

/// A row past the table's end, as a corrupt index names one, is not
/// asked for and raises nothing: `PrefetchBuffer` would for a block
/// in a segment file that is not there.
#[pg_test]
fn read_ahead_leaves_out_a_row_past_the_tables_end() {
    use crate::engine::heap::{OpenTable, tid_of};

    install_am_opclasses();
    halfvec_table("ahead_end", 32, 500);
    Spi::run(
        "CREATE INDEX ahead_end_idx ON ahead_end USING cubelet \
         (embedding vector_l2_ops)",
    )
    .expect("create index");
    Spi::run("SET effective_io_concurrency = 16")
        .expect("read ahead");
    let n_blocks = Spi::get_one::<i64>(
        "SELECT pg_relation_size('ahead_end') / \
         current_setting('block_size')::BIGINT",
    )
    .expect("size")
    .expect("a size") as u32;
    let open =
        OpenTable::of_index_if_free(am_format_oid("ahead_end_idx"))
            .expect("the table is free");
    let mut ahead = open.heap().read_ahead();
    for (block, want) in [
        (n_blocks - 1, 1),
        (n_blocks, 0),
        (u32::MAX - 1, 0),
        (pg_sys::InvalidBlockNumber, 0),
    ] {
        let before = read_ahead_rows();
        ahead.prefetch(tid_of((block, 1)));
        assert_eq!(read_ahead_rows() - before, want, "{block}");
    }
}
