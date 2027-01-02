use super::*;
use crate::engine::{
    kernel::Kernel,
    metapage::Format,
    pages::{Geometry, ListBody, ListRecord, SCALAR_SIZE},
    rabitq::{
        Code, encode, estimate_bits, key_from_parts, lo_from_parts,
        prepare_query,
    },
    rotation::{Rotation, padded_dim},
    testkit::Rng,
};
use std::borrow::Cow;
use std::collections::HashSet;

const SEED: u64 = 0x5EED_0004;

fn cand(
    i: usize,
    est: f32,
    lo: f32,
) -> Candidate {
    Candidate {
        tid: (i as u32, 1),
        est,
        lo,
    }
}

/// `n` candidates with exact distances `d`, estimates off by up
/// to `noise` and a bound that is valid by construction (`lo
/// <= exact`), sorted by estimate.
fn synthetic(
    rng: &mut Rng,
    n: usize,
    noise: f64,
    slack: f64,
) -> (Vec<Candidate>, Vec<f32>) {
    let mut rows: Vec<(f32, f32, f32)> = (0..n)
        .map(|_| {
            let d = 1.0 + rng.normal() * 0.2;
            let est = d + noise * rng.normal();
            let lo = d - slack * rng.uniform();
            (est as f32, lo as f32, d as f32)
        })
        .collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let cands = rows
        .iter()
        .enumerate()
        .map(|(i, r)| cand(i, r.0, r.1))
        .collect();

    (cands, rows.iter().map(|r| r.2).collect())
}

/// [`super::rescore_progressive`] with no read-ahead.
fn rescore_progressive(
    cands: &[Candidate],
    plan: &Plan,
    prune: bool,
    exact: &mut impl FnMut(&Candidate) -> Option<f32>,
) -> Outcome {
    super::rescore_progressive(
        cands,
        plan,
        prune,
        0,
        &mut |_| panic!("no read-ahead"),
        exact,
    )
}

fn top_ids(
    found: &[(usize, f32)],
    k: usize,
) -> Vec<usize> {
    let mut v = found.to_vec();
    v.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut ids: Vec<usize> = v.iter().take(k).map(|x| x.0).collect();
    ids.sort_unstable();

    ids
}

#[test]
fn the_plan_follows_the_pool_and_never_fetches_more_than_it_holds() {
    for (cap, floor_rows, k, floor) in [
        (100, 100, 10, 100),
        (200, 100, 20, 100),
        (300, 100, 30, 100),
        (1000, 100, 100, 100),
        (50, 100, 10, 50),
        (5000, 100, 500, 100),
    ] {
        let plan = Plan::for_pool(cap, floor_rows);
        assert_eq!(
            (plan.k, plan.floor, plan.batch),
            (k, floor, RESCORE_BATCH),
            "pool {cap}"
        );
    }
}

/// Announcing changes no outcome. A row is announced once, before
/// its fetch and at most `window` places ahead, and past the floor
/// only once there is a bound; without pruning every row but the
/// first is, exactly `window` places ahead.
#[test]
fn rows_are_announced_ahead_of_their_fetch() {
    use std::cell::{Cell, RefCell};

    let mut rng = Rng::new(7);
    let mut stopped = false;
    for (n, prune) in
        [(0, true), (1, true), (150, false), (600, true)]
    {
        let (cands, exact) = synthetic(&mut rng, n, 0.05, 0.1);
        let plan = Plan::for_pool(n.max(1), 100);
        let plain =
            rescore_progressive(&cands, &plan, prune, &mut |c| {
                Some(exact[c.tid.0 as usize])
            });
        stopped |= plain.fetched.len() < n;
        for window in [1, 16, 1_000] {
            let announced = RefCell::new(Vec::new());
            let at = Cell::new(None);
            let out = super::rescore_progressive(
                &cands,
                &plan,
                prune,
                window,
                &mut |c| {
                    let i = c.tid.0 as usize;
                    assert!(Some(i) > at.get(), "{i} is fetched");
                    // No bound before the first batch is through.
                    assert!(
                        !prune
                            || i < plan.floor
                            || at.get() >= Some(plan.batch - 1),
                        "{i} announced without a bound"
                    );
                    announced.borrow_mut().push(i);
                },
                &mut |c| {
                    let i = c.tid.0 as usize;
                    at.set(Some(i));
                    let last = announced.borrow().last().copied();
                    assert!(last.is_none_or(|a| a <= i + window));
                    if !prune {
                        let lead = (i + window).min(n - 1);
                        assert_eq!(last, Some(lead), "at {i}");
                    }

                    Some(exact[i])
                },
            );
            assert_eq!(out, plain, "{n}, window {window}");
            let announced = announced.into_inner();
            assert!(announced.is_sorted_by(|a, b| a < b));
            if !prune {
                assert_eq!(announced, (1..n).collect::<Vec<_>>());
            }
        }
    }
    assert!(stopped, "a walk that stops early was tried");
}

#[test]
fn a_plain_fetch_announces_its_rows_a_window_ahead() {
    use std::cell::RefCell;

    for n in [0, 1, 2, 40] {
        let rows: Vec<usize> = (0..n).collect();
        for window in [0, 1, 16, 1_000] {
            let announced = RefCell::new(Vec::new());
            let mut fetched = Vec::new();
            fetch_all(
                &rows,
                window,
                &mut |i| announced.borrow_mut().push(i),
                &mut |i| {
                    let lead = (i + window).min(n - 1);
                    let want = if window == 0 {
                        0
                    } else {
                        lead
                    };
                    assert_eq!(announced.borrow().len(), want);
                    fetched.push(i);
                },
            );
            assert_eq!(fetched, rows);
            let announced = announced.into_inner();
            if window > 0 && n > 0 {
                assert_eq!(announced, rows[1..]);
            } else {
                assert!(announced.is_empty());
            }
        }
    }
}

#[test]
fn with_pruning_off_every_candidate_is_fetched_in_estimate_order() {
    let mut rng = Rng::new(1);
    let (cands, exact) = synthetic(&mut rng, 150, 0.1, 0.05);
    let out = rescore_progressive(
        &cands,
        &Plan::for_pool(150, 100),
        false,
        &mut |c| Some(exact[c.tid.0 as usize]),
    );
    assert_eq!(out.fetched, (0..150).collect::<Vec<_>>());
    assert_eq!(out.found.len(), 150);
}

/// The soundness argument, executed: when `lo <= exact` for every
/// candidate, a candidate left unfetched has `lo >= tau` and
/// so cannot be among the best k, whatever the estimates did.
#[test]
fn a_valid_bound_never_loses_a_top_k_candidate() {
    let mut rng = Rng::new(2);
    let mut pruned_somewhere = false;
    for round in 0..400 {
        let n = [1, 5, 50, 120, 300][round % 5];
        let (noise, slack) =
            [(0.02, 0.01), (0.1, 0.05), (0.3, 0.2)][round % 3];
        let (cands, exact) = synthetic(&mut rng, n, noise, slack);
        let plan = Plan {
            k: [1, 3, 10, 30][round % 4],
            floor: [0, 5, 100][round % 3],
            batch: [1, 7, 32][round % 3],
        };
        let out =
            rescore_progressive(&cands, &plan, true, &mut |c| {
                Some(exact[c.tid.0 as usize])
            });
        let all: Vec<(usize, f32)> =
            exact.iter().copied().enumerate().collect();
        assert_eq!(
            top_ids(&out.found, plan.k),
            top_ids(&all, plan.k),
            "round {round}, n {n}, {plan:?}"
        );
        assert!(
            out.fetched.len() >= plan.floor.min(n),
            "round {round}: the floor is fetched"
        );
        assert!(
            out.fetched.windows(2).all(|w| w[0] < w[1]),
            "estimate order"
        );
        pruned_somewhere |= out.fetched.len() < n;
    }
    assert!(
        pruned_somewhere,
        "the instances must exercise the early stop"
    );
}

#[test]
fn a_tight_bound_stops_right_after_the_floor() {
    let cands: Vec<Candidate> = (0..300)
        .map(|i| cand(i, i as f32, i as f32 - 0.5))
        .collect();
    let plan = Plan {
        k: 10,
        floor: 20,
        batch: 8,
    };
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(c.est)
    });
    assert_eq!(out.fetched, (0..20).collect::<Vec<_>>());
    let plan = Plan {
        k: 10,
        floor: 0,
        batch: 8,
    };
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(c.est)
    });
    assert_eq!(
        out.fetched.len(),
        16,
        "tau is known after two batches, 16 >= k"
    );
    assert_eq!(top_ids(&out.found, 10), (0..10).collect::<Vec<_>>());
}

#[test]
fn fewer_than_k_exact_keys_leave_tau_infinite_and_everything_is_fetched()
 {
    let mut rng = Rng::new(3);
    let (cands, exact) = synthetic(&mut rng, 40, 0.05, 0.02);
    let plan = Plan {
        k: 50,
        floor: 0,
        batch: 8,
    };
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(exact[c.tid.0 as usize])
    });
    assert_eq!(out.fetched.len(), 40);
    let plan = Plan {
        k: 10,
        floor: 0,
        batch: 8,
    };
    let gone: HashSet<u32> = (0..40).step_by(2).collect();
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        (!gone.contains(&c.tid.0)).then(|| exact[c.tid.0 as usize])
    });
    assert!(
        out.found
            .iter()
            .all(|(i, _)| !gone.contains(&cands[*i].tid.0))
    );
    assert!(
        out.fetched.len() >= out.found.len() && out.found.len() >= 10
    );
}

#[test]
fn a_nan_bound_is_never_pruned_and_a_nan_exact_key_never_tightens_tau()
 {
    let mut cands: Vec<Candidate> = (0..200)
        .map(|i| cand(i, i as f32, i as f32 - 0.5))
        .collect();
    cands[150].lo = f32::NAN;
    let plan = Plan {
        k: 10,
        floor: 0,
        batch: 8,
    };
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(c.est)
    });
    assert!(out.fetched.contains(&150), "the NaN bound is fetched");
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(if c.tid.0 < 5 {
            f32::NAN
        } else {
            c.est
        })
    });
    assert_eq!(
        top_ids(&out.found, 10),
        (5..15).collect::<Vec<_>>(),
        "NaN keys sort last"
    );
}

#[test]
fn a_nan_among_the_k_best_leaves_tau_infinite_so_the_walk_goes_on() {
    let cands: Vec<Candidate> = (0..300)
        .map(|i| cand(i, i as f32, i as f32 - 0.5))
        .collect();
    let plan = Plan {
        k: 10,
        floor: 0,
        batch: 32,
    };
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(if c.tid.0 < 295 {
            f32::NAN
        } else {
            c.est
        })
    });
    assert_eq!(
        out.fetched.len(),
        300,
        "fewer than k real keys bound nothing"
    );
    assert_eq!(top_ids(&out.found, 5), vec![295, 296, 297, 298, 299]);
}

/// x86 arithmetic makes a NaN with the sign bit set (`inf - inf`,
/// `0 * inf`), which `total_cmp` orders before every number;
/// Rust leaves the sign of a NaN unspecified.
const NEGATIVE_NAN: u32 = 0xFFC0_0000;

#[test]
fn a_nan_exact_key_of_either_sign_bounds_nothing() {
    for nan in [f32::NAN, f32::from_bits(NEGATIVE_NAN)] {
        assert!(nan.is_nan());
        let cands: Vec<Candidate> = (0..200)
            .map(|i| cand(i, i as f32, i as f32 - 0.5))
            .collect();
        let plan = Plan {
            k: 10,
            floor: 0,
            batch: 1,
        };
        let out =
            rescore_progressive(&cands, &plan, true, &mut |c| {
                Some(if c.tid.0 < 5 {
                    nan
                } else {
                    c.est
                })
            });
        let real: Vec<usize> = out
            .found
            .iter()
            .filter(|(_, key)| !key.is_nan())
            .map(|(i, _)| *i)
            .collect();
        assert_eq!(
            real,
            (5..15).collect::<Vec<_>>(),
            "the ten best real keys, NaN sign bit {}",
            nan.is_sign_negative()
        );
    }
}

#[test]
fn a_nan_estimate_of_either_sign_is_the_first_candidate_to_go() {
    for nan in [f32::NAN, f32::from_bits(NEGATIVE_NAN)] {
        let mut buf = CandBuf::best(2);
        for (i, est) in [nan, nan, 1.0, 2.0].into_iter().enumerate() {
            buf.push(cand(i, est, 0.0));
        }
        buf.trim_if_full();
        let mut kept: Vec<u32> =
            buf.into_candidates().iter().map(|c| c.tid.0).collect();
        kept.sort_unstable();
        assert_eq!(
            kept,
            vec![2, 3],
            "NaN sign bit {}",
            nan.is_sign_negative()
        );
    }
}

#[test]
fn nan_last_puts_a_nan_of_either_sign_after_infinity() {
    let mut v = [
        f32::NAN,
        2.0,
        f32::from_bits(NEGATIVE_NAN),
        f32::INFINITY,
        -1.0,
        f32::NEG_INFINITY,
    ];
    v.sort_by(|a, b| nan_last(*a, *b));
    assert_eq!(
        &v[..4],
        &[f32::NEG_INFINITY, -1.0, 2.0, f32::INFINITY]
    );
    assert!(v[4].is_nan() && v[5].is_nan());
}

/// The floor is rows found, not candidates fetched: dead heap
/// rows among the first candidates must not end the walk
/// short of the rows a `LIMIT` of up to 100 was promised.
#[test]
fn the_floor_counts_rows_found_not_candidates_fetched() {
    let cands: Vec<Candidate> = (0..300)
        .map(|i| cand(i, i as f32, i as f32 - 0.5))
        .collect();
    let plan = Plan::for_pool(300, 100);
    assert_eq!((plan.k, plan.floor), (30, 100));
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        let i = c.tid.0 as usize;
        (i >= 100 || i.is_multiple_of(2)).then_some(c.est)
    });
    assert!(
        out.found.len() >= 100,
        "{} rows found, {} fetched",
        out.found.len(),
        out.fetched.len()
    );
}

#[test]
fn an_empty_slice_and_a_zero_batch_are_handled() {
    let plan = Plan {
        k: 10,
        floor: 5,
        batch: 0,
    };
    assert_eq!(
        rescore_progressive(&[], &plan, true, &mut |_| Some(0.0)),
        Outcome::default()
    );
    let cands: Vec<Candidate> =
        (0..5).map(|i| cand(i, i as f32, 0.0)).collect();
    let out = rescore_progressive(&cands, &plan, true, &mut |c| {
        Some(c.est)
    });
    assert_eq!(out.fetched.len(), 5);
}

#[test]
fn a_bounded_buffer_keeps_the_best_cap_by_estimate_whatever_the_arrival_order()
 {
    let mut rng = Rng::new(4);

    for cap in [1usize, 7, 100, 300] {
        let ests: Vec<f32> =
            (0..3_000).map(|_| rng.uniform() as f32).collect();
        let mut buf = CandBuf::best(cap);
        let mut theta_before = f32::INFINITY;
        for (chunk_no, chunk) in ests.chunks(64).enumerate() {
            for (j, e) in chunk.iter().enumerate() {
                if admitted(*e, buf.theta()) {
                    buf.push(cand(
                        chunk_no * 64 + j,
                        *e,
                        f32::NEG_INFINITY,
                    ));
                }
            }
            buf.trim_if_full();
            assert!(
                buf.theta() <= theta_before,
                "theta only tightens"
            );
            theta_before = buf.theta();
            assert!(
                buf.len() < 2 * cap + 64,
                "the buffer stays near its cap"
            );
        }
        let mut kept = buf.into_candidates();
        kept.sort_by(|a, b| a.est.total_cmp(&b.est));
        let mut all = ests.clone();
        all.sort_by(f32::total_cmp);
        assert_eq!(
            kept.iter().map(|c| c.est).collect::<Vec<_>>(),
            all[..cap.min(all.len())].to_vec(),
            "cap {cap}"
        );
    }
}

#[test]
fn an_unbounded_buffer_keeps_everything_and_admits_every_estimate_including_nan()
 {
    let mut buf = CandBuf::unbounded();
    for i in 0..1_000 {
        let e = if i == 500 {
            f32::NAN
        } else {
            i as f32
        };
        assert!(admitted(e, buf.theta()), "unbounded admits {e}");
        buf.push(cand(i, e, 0.0));
        buf.trim_if_full();
    }
    assert_eq!(buf.into_candidates().len(), 1_000);
    let mut bounded = CandBuf::best(2);
    for i in 0..4 {
        bounded.push(cand(i, i as f32, 0.0));
    }
    bounded.trim_if_full();
    assert_eq!(bounded.theta(), 1.0);
    let nan = f32::from_bits(0x7fc0_0000);
    assert!(
        nan.is_nan() && admitted(nan, bounded.theta()),
        "a NaN key is still admitted"
    );
}

struct Records {
    codes: Vec<Code>,
    tids: Vec<(u32, u16)>,
    fvals: Vec<i64>,
    fnulls: Vec<bool>,
}

fn records(
    rng: &mut Rng,
    rot: &Rotation,
    c: &[f32],
    n: usize,
) -> Records {
    let d = rot.dim();
    let codes = (0..n)
        .map(|_| {
            let x: Vec<f32> = c
                .iter()
                .map(|v| v + 0.4 * rng.normal() as f32)
                .collect();
            debug_assert_eq!(x.len(), d);
            encode(rot, &x, c)
        })
        .collect();

    Records {
        codes,
        tids: (0..n)
            .map(|i| (10_000 + i as u32 / 7, (i % 7) as u16 + 1))
            .collect(),
        fvals: (0..n).map(|i| (i % 10) as i64 - 3).collect(),
        fnulls: (0..n).map(|i| i % 13 == 5).collect(),
    }
}

#[repr(align(64))]
struct Page([u8; 8192]);

/// The pages of one list: `capacity` records each.
fn pages_of(
    r: &Records,
    has_filter: bool,
) -> Vec<Box<Page>> {
    let code_bytes = r.codes[0].bits.len() * 8;
    let cap = Geometry::new(Format::CURRENT, code_bytes, has_filter)
        .capacity;

    (0..r.codes.len())
        .step_by(cap)
        .map(|start| {
            let end = (start + cap).min(r.codes.len());
            let mut body = ListBody::with_capacity(
                &Geometry::new(
                    Format::CURRENT,
                    code_bytes,
                    has_filter,
                ),
                end - start,
            );
            for i in start..end {
                let code = &r.codes[i];
                body.push(&ListRecord {
                    code: Cow::Owned(
                        code.bits
                            .iter()
                            .flat_map(|w| w.to_le_bytes())
                            .collect(),
                    ),
                    rnorm: code.rnorm,
                    dot: code.dot,
                    rc: code.rc,
                    tid: r.tids[i],
                    fval: if has_filter {
                        r.fvals[i]
                    } else {
                        0
                    },
                    fnull: has_filter && r.fnulls[i],
                });
            }
            let bytes = body.finish(0, 1);
            let mut page = Box::new(Page([0; 8192]));
            page.0[..bytes.len()].copy_from_slice(&bytes);
            page
        })
        .collect()
}

struct Setup {
    r: Records,
    prep: QueryPrep,
    metric: Metric,
    dp: usize,
    rows: Vec<(f32, f32)>,
}

fn setup(
    rng: &mut Rng,
    d: usize,
    n: usize,
    metric: Metric,
) -> Setup {
    let rot = Rotation::new(SEED, d);
    let c: Vec<f32> =
        (0..d).map(|_| 3.0 * rng.normal() as f32).collect();
    let r = records(rng, &rot, &c, n);
    let q: Vec<f32> = c
        .iter()
        .map(|v| 0.9 * v + 0.2 * rng.normal() as f32)
        .collect();
    let prep = prepare_query(
        metric,
        &q,
        &rot.apply(&q),
        &c,
        &rot.apply(&c),
        SEED,
        3,
    );
    let kernel = Kernel::detect();
    let rows = r
        .codes
        .iter()
        .map(|code| {
            let (e, err) =
                estimate_bits(kernel, &prep, &code.bits, code.dot);
            (
                key_from_parts(metric, &prep, code.rnorm, code.rc, e),
                lo_from_parts(
                    metric,
                    &prep,
                    code.rnorm,
                    code.rc,
                    e,
                    rabitq::PRUNE_MARGIN * err,
                ),
            )
        })
        .collect();

    Setup {
        r,
        prep,
        metric,
        dp: padded_dim(d),
        rows,
    }
}

fn scan_all(
    s: &Setup,
    has_filter: bool,
    filter: Option<(i64, i64)>,
    mut buf: CandBuf,
    with_lo: bool,
) -> (Vec<Candidate>, ScanCounters) {
    let code_bytes = s.dp / 8;
    let scoring = Scoring {
        kernel: Kernel::detect(),
        prep: &s.prep,
        metric: s.metric,
        dp: s.dp,
        with_lo,
    };
    let mut counters = ScanCounters::default();
    for page in pages_of(&s.r, has_filter) {
        let parsed = ListPage::parse(
            &page.0[..8168],
            Format::CURRENT,
            code_bytes,
            has_filter,
        )
        .expect("page");
        scan_page(&parsed, &scoring, filter, &mut buf, &mut counters);
    }

    (buf.into_candidates(), counters)
}

use crate::engine::pages::ListPage;
use crate::engine::rabitq;

#[test]
fn scanning_pages_scores_every_record_like_the_record_major_path() {
    let mut rng = Rng::new(5);

    for (d, metric) in [
        (100, Metric::L2),
        (768, Metric::Cosine),
        (200, Metric::Ip),
        (1536, Metric::L2),
    ] {
        let cap =
            Geometry::new(Format::CURRENT, padded_dim(d) / 8, false)
                .capacity;
        for n in [1, 31, 63, 64, 65, cap, cap + 1, 2 * cap + 5] {
            let s = setup(&mut rng, d, n, metric);
            let (cands, counters) =
                scan_all(&s, false, None, CandBuf::unbounded(), true);
            assert_eq!(cands.len(), n, "d = {d}, n = {n}");
            let mut by_tid = std::collections::HashMap::new();
            for c in &cands {
                assert!(
                    by_tid.insert(c.tid, *c).is_none(),
                    "{:?} twice",
                    c.tid
                );
            }
            for i in 0..n {
                let got = by_tid[&s.r.tids[i]];
                assert_eq!(
                    got.est.to_bits(),
                    s.rows[i].0.to_bits(),
                    "est of record {i}, d = {d}"
                );
                assert_eq!(
                    got.lo.to_bits(),
                    s.rows[i].1.to_bits(),
                    "lo of record {i}, d = {d}"
                );
            }
            assert_eq!(
                counters,
                ScanCounters {
                    scanned: n as u64,
                    admitted: n as u64,
                    blocks_skipped: 0
                }
            );
        }
    }
}

#[test]
fn without_a_bound_the_candidates_carry_minus_infinity() {
    let mut rng = Rng::new(6);
    let s = setup(&mut rng, 200, 100, Metric::Ip);
    let (cands, _) =
        scan_all(&s, false, None, CandBuf::unbounded(), false);
    assert!(cands.iter().all(|c| c.lo == f32::NEG_INFINITY));
    assert_eq!(cands.len(), 100);
}

#[test]
fn a_pushed_filter_scores_only_the_records_that_pass_it_and_skips_empty_blocks()
 {
    let mut rng = Rng::new(7);
    let s = setup(&mut rng, 768, 300, Metric::L2);

    for (lo, hi) in
        [(i64::MIN, i64::MAX), (0, 0), (-3, -2), (6, 99), (50, 60)]
    {
        let (cands, counters) = scan_all(
            &s,
            true,
            Some((lo, hi)),
            CandBuf::unbounded(),
            true,
        );
        let want: HashSet<(u32, u16)> = (0..300)
            .filter(|&i| {
                !s.r.fnulls[i]
                    && lo <= s.r.fvals[i]
                    && s.r.fvals[i] <= hi
            })
            .map(|i| s.r.tids[i])
            .collect();
        let got: HashSet<(u32, u16)> =
            cands.iter().map(|c| c.tid).collect();
        assert_eq!(got, want, "filter {lo}..={hi}");
        assert_eq!(counters.scanned, want.len() as u64);
        assert_eq!(counters.admitted, want.len() as u64);
        if want.is_empty() {
            let blocks: u64 = pages_of(&s.r, true)
                .iter()
                .map(|p| {
                    ListPage::parse(
                        &p.0[..8168],
                        Format::CURRENT,
                        96,
                        true,
                    )
                    .unwrap()
                    .n_blocks() as u64
                })
                .sum();
            assert_eq!(
                counters.blocks_skipped, blocks,
                "no block is scored"
            );
        }
    }
}

#[test]
fn a_bounded_buffer_ends_with_the_best_estimates_of_everything_scanned()
 {
    let mut rng = Rng::new(8);

    for cap in [10usize, 64, 100] {
        let s = setup(&mut rng, 256, 2_500, Metric::Cosine);
        let (mut cands, counters) =
            scan_all(&s, false, None, CandBuf::best(cap), true);
        assert_eq!(cands.len(), cap);
        cands.sort_by(|a, b| a.est.total_cmp(&b.est));
        let mut all: Vec<(f32, (u32, u16))> = s
            .rows
            .iter()
            .zip(&s.r.tids)
            .map(|(r, t)| (r.0, *t))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert_eq!(
            cands.iter().map(|c| c.tid).collect::<Vec<_>>(),
            all[..cap].iter().map(|x| x.1).collect::<Vec<_>>(),
            "cap {cap}"
        );
        assert_eq!(counters.scanned, 2_500);
        assert!(
            counters.admitted < counters.scanned
                && counters.blocks_skipped > 0,
            "{counters:?}: the admission bound must skip work"
        );
    }
}

#[test]
fn the_scalar_arrays_are_native_values_per_block() {
    let mut rng = Rng::new(9);
    let s = setup(&mut rng, 256, 70, Metric::L2);
    let pages = pages_of(&s.r, false);
    let page = ListPage::parse(
        &pages[0].0[..8168],
        Format::CURRENT,
        32,
        false,
    )
    .unwrap();
    let mut scalars = BlockScalars::new();
    page.block_scalars(0, &mut scalars);
    for (i, code) in
        s.r.codes.iter().take(page.lanes().min(70)).enumerate()
    {
        assert_eq!(scalars.rnorm[i].to_bits(), code.rnorm.to_bits());
        assert_eq!(scalars.dot[i].to_bits(), code.dot.to_bits());
        assert_eq!(scalars.rc[i].to_bits(), code.rc.to_bits());
    }
    assert_eq!(SCALAR_SIZE, 4);
}

/// `page_keys` gives every record's estimate, in record order, as
/// the record-major path scores it, filtered pages included.
#[test]
fn page_keys_are_every_records_estimate_in_order() {
    let mut rng = Rng::new(8);

    for (d, metric) in [(100, Metric::L2), (768, Metric::Cosine)] {
        for has_filter in [false, true] {
            let cap = Geometry::new(
                Format::CURRENT,
                padded_dim(d) / 8,
                has_filter,
            )
            .capacity;
            for n in [1, 64, 65, cap + 3] {
                let s = setup(&mut rng, d, n, metric);
                let scoring = Scoring {
                    kernel: Kernel::detect(),
                    prep: &s.prep,
                    metric: s.metric,
                    dp: s.dp,
                    with_lo: false,
                };
                let (mut all, mut keys) = (Vec::new(), Vec::new());
                for page in pages_of(&s.r, has_filter) {
                    let parsed = ListPage::parse(
                        &page.0[..8168],
                        Format::CURRENT,
                        s.dp / 8,
                        has_filter,
                    )
                    .expect("page");
                    page_keys(&parsed, &scoring, &mut keys);
                    assert_eq!(keys.len(), parsed.n);
                    all.extend_from_slice(&keys);
                }
                let want: Vec<u32> =
                    s.rows.iter().map(|r| r.0.to_bits()).collect();
                let got: Vec<u32> =
                    all.iter().map(|k| k.to_bits()).collect();
                assert_eq!(got, want, "d = {d}, n = {n}");
            }
        }
    }
}
