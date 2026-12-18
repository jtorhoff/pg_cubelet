use super::*;
use crate::engine::{
    kernel::Isa,
    rotation::{Rotation, padded_dim},
    testkit::{Rng, norm64, to_f32, to_f64},
};

const SEED: u64 = 0x5EED_0003;

fn vector(
    rng: &mut Rng,
    d: usize,
    norm: f64,
) -> Vec<f32> {
    to_f32(&rng.unit(d).iter().map(|x| x * norm).collect::<Vec<_>>())
}

fn levels(prep: &QueryPrep) -> Vec<u32> {
    let bit = |plane: &[u64], i: usize| {
        (plane[i / 64] >> (i % 64) & 1) as u32
    };

    (0..prep.planes[0].len() * 64)
        .map(|i| (0..4).map(|j| bit(&prep.planes[j], i) << j).sum())
        .collect()
}

#[test]
fn prepare_query_into_on_a_dirty_prep_equals_a_fresh_one() {
    let mut rng = Rng::new(11);
    let mut reused = QueryPrep::with_planes(64);
    // as a scan holds it: the tables alone
    let mut bare = QueryPrep::new(64);
    let mut forms = [false; 2];

    for (round, d) in
        [100usize, 768, 65, 100, 1024].into_iter().enumerate()
    {
        let rot = Rotation::new(SEED, d);
        let c = vector(&mut rng, d, 6.0);
        let ptc = rot.apply(&c);
        let near: Vec<f32> = c
            .iter()
            .map(|v| 0.8 * v + 0.05 * rng.normal() as f32)
            .collect();
        let far = vector(&mut rng, d, 0.3);
        let constant = vec![2.0f32; d];
        let queries = [&near, &far, &c, &vec![0.0f32; d], &constant];
        for (n, q) in queries.into_iter().enumerate() {
            for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
                let ptq = if n == 4 {
                    vec![0.25f32; padded_dim(d)]
                } else {
                    rot.apply(q)
                };
                let list = (round * 10 + n) as u32;
                prepare_query_into(
                    &mut reused,
                    metric,
                    q,
                    &ptq,
                    &c,
                    &ptc,
                    SEED,
                    list,
                );
                prepare_query_into(
                    &mut bare, metric, q, &ptq, &c, &ptc, SEED, list,
                );
                let fresh = prepare_query(
                    metric, q, &ptq, &c, &ptc, SEED, list,
                );
                assert_eq!(
                    reused, fresh,
                    "d = {d}, query {n}, {metric:?}"
                );
                let fresh_bare = QueryPrep {
                    planes: Default::default(),
                    ..fresh
                };
                assert_eq!(
                    bare, fresh_bare,
                    "d = {d}, query {n}, {metric:?}: no planes"
                );
                forms[usize::from(bare.centred)] = true;
            }
        }
    }
    assert_eq!(forms, [true; 2], "both forms were swept");
}

#[test]
fn a_prep_with_no_step_zeroes_the_tables_it_held() {
    let d = 200;
    let dp = padded_dim(d);
    let mut rng = Rng::new(16);
    let rot = Rotation::new(SEED, d);
    let c = vector(&mut rng, d, 6.0);
    let q = vector(&mut rng, d, 3.0);
    let (ptc, ptq) = (rot.apply(&c), rot.apply(&q));
    let zero = vec![0.0f32; dp];
    let constant = vec![0.25f32; dp];
    // a range below 15 / f32::MAX: no finite scale
    let mut tiny = zero.clone();
    tiny[5] = 1e-39;
    let no_step = [
        ("gnorm = 0", &c, &ptc, &ptc),
        ("a constant q'", &q, &constant, &zero),
        ("no finite scale", &q, &tiny, &zero),
    ];

    for (what, q_flat, ptq_flat, ptc_flat) in no_step {
        for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
            for planes in [false, true] {
                let mut prep = if planes {
                    QueryPrep::with_planes(dp)
                } else {
                    QueryPrep::new(dp)
                };
                prepare_query_into(
                    &mut prep, metric, &q, &ptq, &c, &ptc, SEED, 1,
                );
                assert!(prep.s_q > 0 && prep.lut.contains(&15));
                prepare_query_into(
                    &mut prep, metric, q_flat, ptq_flat, &c,
                    ptc_flat, SEED, 2,
                );
                let label = format!("{what}, {metric:?}, {planes}");
                assert!(prep.lut.iter().all(|e| *e == 0), "{label}");
                assert_eq!(
                    (prep.s_q, prep.delta),
                    (0, 0.0),
                    "{label}"
                );
                let words = if planes {
                    dp / 64
                } else {
                    0
                };
                for plane in &prep.planes {
                    assert_eq!(plane, &vec![0u64; words], "{label}");
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "plane")]
fn estimate_bits_refuses_a_prep_without_planes() {
    let d = 64;
    let mut rng = Rng::new(17);
    let rot = Rotation::new(SEED, d);
    let (c, q) = (vector(&mut rng, d, 6.0), vector(&mut rng, d, 3.0));
    let mut prep = QueryPrep::new(padded_dim(d));
    prepare_query_into(
        &mut prep,
        Metric::L2,
        &q,
        &rot.apply(&q),
        &c,
        &rot.apply(&c),
        SEED,
        0,
    );
    let code = encode(&rot, &q, &c);
    estimate_bits(Kernel::detect(), &prep, &code.bits, code.dot);
}

#[test]
fn a_table_entry_sums_the_levels_its_nibble_selects() {
    let mut rng = Rng::new(13);

    for round in 0..2000 {
        let mut levels = [0u8; 64];
        for level in &mut levels {
            *level = match round {
                0 => 15,
                1 => 0,
                _ => rng.below(16) as u8,
            };
        }
        let mut lut = [0xAAu8; 256];
        build_lut_word(&levels, &mut lut);
        for (g, table) in lut.as_chunks::<16>().0.iter().enumerate() {
            for (v, entry) in table.iter().enumerate() {
                let want: u8 = (0..4)
                    .filter(|i| v >> i & 1 == 1)
                    .map(|i| levels[4 * g + i])
                    .sum();
                assert_eq!(
                    *entry, want,
                    "round {round}, group {g}, entry {v}"
                );
            }
        }
    }
}

#[test]
fn a_level_is_the_clamped_floor_on_either_path() {
    let mut rng = Rng::new(14);
    let mut xs = vec![
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        1e-40,
        -1e-40,
        -0.0,
        -0.5,
        -1.0,
        255.5,
        256.0,
        8_388_608.0,
        1e30,
        -1e30,
    ];
    for k in 0..=17 {
        let k = k as f32;
        xs.extend([k.next_down(), k, k.next_up(), k + 0.5]);
    }
    xs.extend(
        (0..200_000).map(|_| (rng.uniform() * 18.0 - 1.0) as f32),
    );
    for x in xs {
        // the definition: a saturating cast
        let capped = x.min(15.0);
        let want = capped as u8;
        assert_eq!(level_of(x), want, "{x:e}");
        assert_eq!(
            floor_by_rounding(capped.max(0.0)),
            want,
            "{x:e}, by rounding"
        );
    }

    for k in 0..256 {
        let k = k as f32;
        for t in [k, k.next_up(), k + 0.5, (k + 1.0).next_down()] {
            assert_eq!(floor_by_rounding(t), t as u8, "{t:e}");
        }
    }
}

#[test]
fn min_max_skips_nans_at_any_length() {
    let mut rng = Rng::new(15);
    let awkward = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        0.0,
        -0.0,
    ];
    // `==` on the pairs: a zero of either sign, and never a NaN
    let range = |values: &mut dyn Iterator<Item = f32>| {
        values
            .filter(|v| !v.is_nan())
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| {
                (l.min(v), h.max(v))
            })
    };

    for round in 0..4000 {
        let n = [0, 1, 31, 32, 33, 63, 64, 65, 100, 256][round % 10];
        let mut a: Vec<f32> =
            (0..n).map(|_| rng.normal() as f32).collect();
        let mut b: Vec<f32> =
            (0..n).map(|_| rng.normal() as f32).collect();
        if n > 0 {
            for k in 0..round % 4 {
                a[rng.below(n)] = awkward[(round + k) % 8];
                b[rng.below(n)] = awkward[(round / 4 + k) % 8];
            }
            if round % 97 == 0 {
                a.fill(f32::NAN);
            }
        }
        assert_eq!(
            min_max(&a),
            range(&mut a.iter().copied()),
            "round {round}, {n} values"
        );
        assert_eq!(
            min_max_diff(&a, &b),
            range(&mut a.iter().zip(&b).map(|(x, y)| x - y)),
            "round {round}, {n} differences"
        );
    }
}

#[test]
fn encode_into_with_reused_buffers_equals_encode() {
    let mut rng = Rng::new(12);
    let mut scratch = EncodeScratch::default();
    let mut code = Code {
        bits: Vec::new(),
        rnorm: f32::NAN,
        dot: f32::NAN,
        rc: f32::NAN,
    };

    for d in [100usize, 768, 65, 100] {
        let rot = Rotation::new(SEED, d);
        let c = vector(&mut rng, d, 3.0);
        let near: Vec<f32> =
            c.iter().map(|v| v + 0.3 * rng.normal() as f32).collect();
        for x in [&near, &c, &vector(&mut rng, d, 2.0)] {
            encode_into(&rot, x, &c, &mut scratch, &mut code);
            assert_eq!(code, encode(&rot, x, &c), "d = {d}");
        }
    }
}

#[test]
fn estimate_bits_on_every_supported_path_equals_estimate() {
    let mut rng = Rng::new(13);
    let d = 200;
    let rot = Rotation::new(SEED, d);
    let c = vector(&mut rng, d, 4.0);
    let q: Vec<f32> = c
        .iter()
        .map(|v| 0.9 * v + 0.1 * rng.normal() as f32)
        .collect();
    let prep = prepare_query(
        Metric::Ip,
        &q,
        &rot.apply(&q),
        &c,
        &rot.apply(&c),
        SEED,
        3,
    );

    for _ in 0..50 {
        let x: Vec<f32> =
            c.iter().map(|v| v + 0.4 * rng.normal() as f32).collect();
        let code = encode(&rot, &x, &c);
        let want = estimate(&prep, &code);
        for kernel in [Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Neon]
            .into_iter()
            .filter_map(Kernel::new)
        {
            assert_eq!(
                estimate_bits(kernel, &prep, &code.bits, code.dot),
                want,
                "{kernel:?}"
            );
        }
    }
}

#[test]
fn key_from_parts_is_key_without_the_code() {
    let mut rng = Rng::new(15);

    for d in [100usize, 768] {
        let rot = Rotation::new(SEED, d);
        let c = vector(&mut rng, d, 4.0);
        let near: Vec<f32> = c
            .iter()
            .map(|v| 0.9 * v + 0.1 * rng.normal() as f32)
            .collect();
        let far = vector(&mut rng, d, 0.4);
        for q in [&near, &far] {
            for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
                let prep = prepare_query(
                    metric,
                    q,
                    &rot.apply(q),
                    &c,
                    &rot.apply(&c),
                    SEED,
                    5,
                );
                for _ in 0..20 {
                    let x: Vec<f32> = c
                        .iter()
                        .map(|v| v + 0.4 * rng.normal() as f32)
                        .collect();
                    let code = encode(&rot, &x, &c);
                    let (est, err) = estimate(&prep, &code);
                    for e in [est, est + err, 0.0] {
                        assert_eq!(
                            key(metric, &prep, &code, e),
                            key_from_parts(
                                metric, &prep, code.rnorm, code.rc, e
                            ),
                            "d = {d}, {metric:?}"
                        );
                    }
                }
            }
        }
    }
}

/// `rows[j * lanes + r]` = byte `j` of record `r`'s code; dead
/// lanes stay zero.
fn interleave(
    codes: &[&Code],
    lanes: usize,
) -> Vec<u8> {
    let code_bytes = codes[0].bits.len() * 8;
    let mut rows = vec![0u8; code_bytes * lanes];
    for (r, code) in codes.iter().enumerate() {
        for j in 0..code_bytes {
            rows[j * lanes + r] =
                code.bits[j / 8].to_le_bytes()[j % 8];
        }
    }

    rows
}

struct Fixture {
    rot: Rotation,
    c: Vec<f32>,
    codes: Vec<Code>,
    queries: Vec<Vec<f32>>,
}

fn fixture(
    rng: &mut Rng,
    d: usize,
    n: usize,
) -> Fixture {
    let rot = Rotation::new(SEED, d);
    let c = vector(rng, d, 4.0);
    let codes = (0..n)
        .map(|_| {
            let x: Vec<f32> = c
                .iter()
                .map(|v| v + 0.4 * rng.normal() as f32)
                .collect();
            encode(&rot, &x, &c)
        })
        .collect();
    let near: Vec<f32> = c
        .iter()
        .map(|v| 0.9 * v + 0.1 * rng.normal() as f32)
        .collect();
    let queries = vec![
        near,
        vector(rng, d, 0.4),
        vec![0.0; d],
        vec![1.5; d],
        c.clone(),
    ];

    Fixture {
        rot,
        c,
        codes,
        queries,
    }
}

#[test]
fn the_tables_give_the_plane_counts_for_every_metric_width_and_query()
{
    let mut rng = Rng::new(31);
    let kernel = Kernel::detect();

    for d in [100usize, 200, 768, 1024] {
        let f = fixture(&mut rng, d, 70);
        let ptc = f.rot.apply(&f.c);
        for q in &f.queries {
            for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
                let prep = prepare_query(
                    metric,
                    q,
                    &f.rot.apply(q),
                    &f.c,
                    &ptc,
                    SEED,
                    9,
                );
                assert_eq!(prep.lut.len(), 4 * padded_dim(d));
                assert!(
                    prep.lut.iter().all(|e| *e <= 60),
                    "four levels of at most 15 per entry"
                );
                let [p0, p1, p2, p3] = &prep.planes;
                for lanes in [16usize, 32, 64] {
                    for chunk in f.codes.chunks(lanes) {
                        let refs: Vec<&Code> = chunk.iter().collect();
                        let rows = interleave(&refs, lanes);
                        let mut acc = [0u32; 64];
                        kernel.acc_block(
                            &prep.lut, &rows, lanes, &mut acc,
                        );
                        for (r, code) in chunk.iter().enumerate() {
                            let c = kernel.and_popcount_4(
                                &code.bits,
                                &[p0, p1, p2, p3],
                            );
                            let want =
                                c[0] + 2 * c[1] + 4 * c[2] + 8 * c[3];
                            assert_eq!(
                                acc[r], want,
                                "d = {d}, {metric:?}, {lanes} \
                                 lanes, lane {r}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn score_block_is_bit_identical_to_the_record_major_path() {
    let mut rng = Rng::new(32);
    let kernel = Kernel::detect();
    let degenerate = [0.0f32, f32::NAN, 1e-4, 1.0, 0.5, 2.0];

    for d in [100usize, 768] {
        let f = fixture(&mut rng, d, 64);
        let ptc = f.rot.apply(&f.c);
        let dp = padded_dim(d);
        for q in &f.queries {
            for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
                let prep = prepare_query(
                    metric,
                    q,
                    &f.rot.apply(q),
                    &f.c,
                    &ptc,
                    SEED,
                    4,
                );
                let lanes = 64;
                let refs: Vec<&Code> = f.codes.iter().collect();
                let rows = interleave(&refs, lanes);
                let mut acc = [0u32; 64];
                kernel.acc_block(&prep.lut, &rows, lanes, &mut acc);
                let live = 61;
                let pb: Vec<u16> = f.codes[..live]
                    .iter()
                    .map(|c| {
                        c.bits
                            .iter()
                            .map(|w| w.count_ones())
                            .sum::<u32>()
                            as u16
                    })
                    .collect();
                let mut dot: Vec<f32> =
                    f.codes[..live].iter().map(|c| c.dot).collect();
                let mut rnorm: Vec<f32> =
                    f.codes[..live].iter().map(|c| c.rnorm).collect();
                let rc: Vec<f32> =
                    f.codes[..live].iter().map(|c| c.rc).collect();
                for (i, v) in degenerate.iter().enumerate() {
                    dot[7 * i + 3] = *v;
                }
                rnorm[1] = 0.0;
                for margin in [1.0, PRUNE_MARGIN] {
                    let (mut est, mut lo) =
                        (vec![0.0f32; live], vec![0.0f32; live]);
                    let input = BlockInput {
                        acc: &acc[..live],
                        pb: &pb,
                        dot: &dot,
                        rnorm: &rnorm,
                        rc: &rc,
                    };
                    score_block(
                        metric,
                        &prep,
                        dp,
                        margin,
                        &input,
                        &mut est,
                        Some(&mut lo),
                    );
                    let mut est_only = vec![0.0f32; live];
                    score_block(
                        metric,
                        &prep,
                        dp,
                        margin,
                        &input,
                        &mut est_only,
                        None,
                    );
                    for i in 0..live {
                        let (e, err) = estimate_bits(
                            kernel,
                            &prep,
                            &f.codes[i].bits,
                            dot[i],
                        );
                        let key = key_from_parts(
                            metric, &prep, rnorm[i], rc[i], e,
                        );
                        let bound = lo_from_parts(
                            metric,
                            &prep,
                            rnorm[i],
                            rc[i],
                            e,
                            margin * err,
                        );
                        let label = format!(
                            "d = {d}, {metric:?}, margin \
                             {margin}, lane {i}, dot {}",
                            dot[i]
                        );
                        assert_eq!(
                            est[i].to_bits(),
                            key.to_bits(),
                            "est: {label}"
                        );
                        assert_eq!(
                            lo[i].to_bits(),
                            bound.to_bits(),
                            "lo: {label}"
                        );
                        assert_eq!(
                            est_only[i].to_bits(),
                            key.to_bits(),
                            "est only: {label}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn a_wider_margin_never_raises_the_bound_and_the_bound_never_exceeds_the_key()
 {
    let mut rng = Rng::new(33);
    let kernel = Kernel::detect();
    let f = fixture(&mut rng, 200, 64);
    let ptc = f.rot.apply(&f.c);

    for q in &f.queries {
        for metric in [Metric::L2, Metric::Ip, Metric::Cosine] {
            let prep = prepare_query(
                metric,
                q,
                &f.rot.apply(q),
                &f.c,
                &ptc,
                SEED,
                2,
            );
            for code in &f.codes {
                let (e, err) = estimate_bits(
                    kernel, &prep, &code.bits, code.dot,
                );
                let key = key(metric, &prep, code, e);
                let narrow = lo(metric, &prep, code, e, err);
                let wide =
                    lo(metric, &prep, code, e, PRUNE_MARGIN * err);
                assert!(
                    wide <= narrow && narrow <= key,
                    "{metric:?}: {wide} {narrow} {key}"
                );
                if metric == Metric::L2 {
                    assert!(wide >= 0.0);
                }
            }
        }
    }
}

#[test]
fn query_rounding_is_unbiased_over_lists() {
    let (d, lists) = (128usize, 2_000u32);
    let mut rng = Rng::new(14);
    let rot = Rotation::new(SEED, d);
    let c = vector(&mut rng, d, 1.0);
    let q = vector(&mut rng, d, 1.0);
    let (ptq, ptc) = (rot.apply(&q), rot.apply(&c));
    let g: Vec<f64> = q
        .iter()
        .zip(&c)
        .map(|(a, b)| f64::from(*a) - f64::from(*b))
        .collect();
    let gnorm = norm64(&g);
    let target: Vec<f64> = to_f64(&ptq)
        .iter()
        .zip(to_f64(&ptc))
        .map(|(a, b)| (a - b) / gnorm)
        .collect();
    let mut sums = vec![0.0f64; target.len()];
    let mut delta = 0.0;
    for list in 0..lists {
        let prep =
            prepare_query(Metric::L2, &q, &ptq, &c, &ptc, SEED, list);
        delta = f64::from(prep.delta);
        for (sum, level) in sums.iter_mut().zip(levels(&prep)) {
            *sum += f64::from(prep.v_l) + delta * f64::from(level);
        }
    }
    let errors: Vec<f64> = sums
        .iter()
        .zip(&target)
        .map(|(sum, t)| (sum / f64::from(lists) - t) / delta)
        .collect();
    let worst = errors.iter().fold(0.0f64, |m, e| m.max(e.abs()));
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    assert!(worst <= 0.06, "a coordinate is biased by {worst} steps");
    assert!(mean.abs() <= 0.006, "the mean bias is {mean} steps");
}
