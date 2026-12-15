//! Exact f32 distance kernels of pg_cubelet
//! (`pg_cubelet/src/engine/distance.rs`, included verbatim):
//! ns per distance for every path this CPU has, against the 0.9.0
//! sequential loops. `cargo run --release --bin distance -- [--dim
//! 768] [--cpu N] [--quick]` prints Markdown. Then prototypes of
//! faster centroid ranking (`src/batch.rs`), which the extension does
//! not use, on the same centroids and on the first few of them.

#[path = "../../../../../pg_cubelet/src/engine/distance.rs"]
mod distance;
#[path = "../batch.rs"]
mod batch;
#[path = "../../../../../pg_cubelet/src/vector/halves.rs"]
#[allow(dead_code)]
mod halves;

use distance::Kernel;
use std::hint::black_box;
use std::time::Instant;

const CENTROIDS: usize = 1_000;
/// Few enough for an L2 cache: 307 KB at 768-d.
const FEW_CENTROIDS: usize = 100;

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (((z ^ (z >> 31)) >> 40) as u32) as f32 / (1u32 << 23) as f32
            - 1.0
    }

    fn vector(
        &mut self,
        n: usize,
    ) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Op {
    L2Sq,
    Dot,
    Cosine,
}

impl Op {
    const ALL: [Op; 3] = [Op::L2Sq, Op::Dot, Op::Cosine];

    fn name(self) -> &'static str {
        match self {
            Op::L2Sq => "l2_sq",
            Op::Dot => "dot",
            Op::Cosine => "cosine",
        }
    }
}

fn sequential_dot(
    a: &[f32],
    b: &[f32],
) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn sequential(
    op: Op,
    a: &[f32],
    b: &[f32],
) -> f32 {
    match op {
        Op::L2Sq => {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        }
        Op::Dot => sequential_dot(a, b),
        Op::Cosine => {
            let denom = sequential_dot(a, a).sqrt()
                * sequential_dot(b, b).sqrt();
            if denom == 0.0 {
                1.0
            } else {
                1.0 - sequential_dot(a, b) / denom
            }
        }
    }
}

fn oracle(
    op: Op,
    a: &[f32],
    b: &[f32],
) -> f64 {
    let dot = |x: &[f32], y: &[f32]| -> f64 {
        x.iter().zip(y).map(|(&p, &q)| p as f64 * q as f64).sum()
    };
    match op {
        Op::L2Sq => a
            .iter()
            .zip(b)
            .map(|(&p, &q)| (p as f64 - q as f64).powi(2))
            .sum(),
        Op::Dot => dot(a, b),
        Op::Cosine => {
            1.0 - dot(a, b) / (dot(a, a).sqrt() * dot(b, b).sqrt())
        }
    }
}

fn kernel_call(
    kernel: Kernel,
    op: Op,
    a: &[f32],
    b: &[f32],
) -> f32 {
    match op {
        Op::L2Sq => kernel.l2_sq(a, b),
        Op::Dot => kernel.dot(a, b),
        Op::Cosine => kernel.cosine(a, b),
    }
}

fn dispatched(
    op: Op,
    a: &[f32],
    b: &[f32],
) -> f32 {
    match op {
        Op::L2Sq => distance::l2_sq(a, b),
        Op::Dot => distance::dot(a, b),
        Op::Cosine => distance::cosine(a, b),
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn ns_per_distance(
    quick: bool,
    per_rep: usize,
    mut f: impl FnMut() -> f32,
) -> f64 {
    let (min_ms, trials) = if quick {
        (5, 3)
    } else {
        (30, 7)
    };
    let mut sink = f();
    let mut reps = 1usize;
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            sink += black_box(f());
        }
        if t.elapsed().as_millis() >= min_ms {
            break;
        }
        reps *= 2;
    }
    let samples = (0..trials)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                sink += black_box(f());
            }
            t.elapsed().as_nanos() as f64 / (reps * per_rep) as f64
        })
        .collect();
    black_box(sink);
    median(samples)
}

struct Inputs {
    a: Vec<f32>,
    b: Vec<f32>,
    centroids: Vec<f32>,
    dim: usize,
}

impl Inputs {
    fn l1(
        &self,
        f: impl Fn(&[f32], &[f32]) -> f32,
        quick: bool,
    ) -> f64 {
        ns_per_distance(quick, 1, || {
            f(black_box(&self.a), black_box(&self.b))
        })
    }

    fn stream(
        &self,
        f: impl Fn(&[f32], &[f32]) -> f32,
        quick: bool,
    ) -> f64 {
        ns_per_distance(quick, CENTROIDS, || {
            let q = black_box(&self.a);
            let mut sum = 0.0;
            for c in self.centroids.chunks_exact(self.dim) {
                sum += f(q, c);
            }
            sum
        })
    }
}

fn check(
    op: Op,
    got: f32,
    a: &[f32],
    b: &[f32],
    what: &str,
) {
    let want = oracle(op, a, b);
    let scale = if op == Op::Cosine {
        1.0
    } else {
        want.abs().max(1.0)
    };
    assert!(
        (got as f64 - want).abs() <= 1e-4 * scale,
        "{what} {}: got {got}, want {want}",
        op.name()
    );
}

#[cfg(target_os = "linux")]
fn pin(cpu: usize) {
    extern "C" {
        fn sched_setaffinity(
            pid: i32,
            cpusetsize: usize,
            mask: *const u64,
        ) -> i32;
    }
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1 << (cpu % 64);
    assert_eq!(
        unsafe { sched_setaffinity(0, 128, mask.as_ptr()) },
        0,
        "sched_setaffinity({cpu}) failed"
    );
}

#[cfg(not(target_os = "linux"))]
fn pin(_cpu: usize) {
    eprintln!("--cpu is ignored: no thread pinning on this OS");
}

fn cpu_model() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        if let Some(line) =
            text.lines().find(|l| l.starts_with("model name"))
        {
            return line
                .split(':')
                .nth(1)
                .unwrap_or("")
                .trim()
                .to_string();
        }
    }
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| {
            String::from_utf8_lossy(&o.stdout).trim().to_string()
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let quick = flag("--quick");
    let dim: usize = value("--dim")
        .map_or(768, |v| v.parse().expect("--dim takes a number"));
    if let Some(cpu) = value("--cpu") {
        pin(cpu.parse().expect("--cpu takes a core number"));
    }

    let mut rng = Rng(0xD157_A9CE);
    let inputs = Inputs {
        a: rng.vector(dim),
        b: rng.vector(dim),
        centroids: rng.vector(dim * CENTROIDS),
        dim,
    };

    let (supported, missing): (Vec<Kernel>, Vec<Kernel>) =
        Kernel::ALL.iter().partition(|k| k.supported());
    println!(
        "## Exact f32 distance, {dim}-d: ns per distance (median of \
         {} trials)\n",
        if quick {
            3
        } else {
            7
        }
    );
    println!(
        "CPU: {}; paths here: {}; best: {}",
        cpu_model(),
        supported
            .iter()
            .map(|k| k.name())
            .collect::<Vec<_>>()
            .join(", "),
        Kernel::best().name()
    );
    if !missing.is_empty() {
        println!(
            "Paths compiled for this architecture but not supported \
             by this CPU (skipped): {}",
            missing
                .iter()
                .map(|k| k.name())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    println!(
        "\nEvery variant is checked against an f64 oracle before it \
         is timed. `L1 pair`: one {dim}-d pair, back to back; \
         `{CENTROIDS} vectors`: one query against {CENTROIDS} \
         vectors ({:.1} MB, the centroid ranking of one query).\n",
        (CENTROIDS * dim * 4) as f64 / 1e6
    );
    println!(
        "| path | op | L1 pair | {CENTROIDS} vectors | speedup (L1 \
         pair) |"
    );
    println!("|---|---|---|---|---|");

    for op in Op::ALL {
        let base = inputs.l1(|a, b| sequential(op, a, b), quick);
        check(
            op,
            sequential(op, &inputs.a, &inputs.b),
            &inputs.a,
            &inputs.b,
            "sequential",
        );
        println!(
            "| 0.9.0 sequential f32 | {} | {base:.1} | {:.1} | 1.0x \
             |",
            op.name(),
            inputs.stream(|a, b| sequential(op, a, b), quick)
        );
        for &kernel in &supported {
            check(
                op,
                kernel_call(kernel, op, &inputs.a, &inputs.b),
                &inputs.a,
                &inputs.b,
                kernel.name(),
            );
            let l1 = inputs
                .l1(|a, b| kernel_call(kernel, op, a, b), quick);
            let stream = inputs
                .stream(|a, b| kernel_call(kernel, op, a, b), quick);
            println!(
                "| {} | {} | {l1:.1} | {stream:.1} | {:.1}x |",
                kernel.name(),
                op.name(),
                base / l1
            );
        }
        let l1 = inputs.l1(|a, b| dispatched(op, a, b), quick);
        println!(
            "| dispatched (`distance::{}`) | {} | {l1:.1} | {:.1} | \
             {:.1}x |",
            match op {
                Op::L2Sq => "l2_sq",
                Op::Dot => "dot",
                Op::Cosine => "cosine",
            },
            op.name(),
            inputs.stream(|a, b| dispatched(op, a, b), quick),
            base / l1
        );
    }
    prototypes(&inputs, quick);
    let few = Inputs {
        centroids: inputs.centroids[..dim * FEW_CENTROIDS].to_vec(),
        ..inputs
    };
    prototypes(&few, quick);
}

/// A way to score one query against every centroid, in order: the
/// squared distance for L2, the dot product (not negated) and the
/// cosine distance.
type Rank<'a> = Box<dyn Fn(&[f32], &mut [f32]) + 'a>;

fn one_by_one<'a>(
    inputs: &'a Inputs,
    f: impl Fn(&[f32], &[f32]) -> f32 + 'a,
) -> Rank<'a> {
    Box::new(move |q, out| {
        let cs = inputs.centroids.chunks_exact(inputs.dim);
        for (o, c) in out.iter_mut().zip(cs) {
            *o = f(q, c);
        }
    })
}

/// `key(i, value)` of `f`'s value for each centroid `i`.
fn by_four<'a, C>(
    centroids: &'a [C],
    f: impl Fn(&[f32], [&[C]; 4]) -> [f32; 4] + 'a,
    key: impl Fn(&[f32]) -> Box<dyn Fn(usize, f32) -> f32 + 'a> + 'a,
) -> Rank<'a> {
    Box::new(move |q, out| {
        let (key, dim) = (key(q), q.len());
        assert_eq!(out.len() % 4, 0);
        for (i, o) in
            out.as_chunks_mut::<4>().0.iter_mut().enumerate()
        {
            let at = |j: usize| {
                let from = (4 * i + j) * dim;
                &centroids[from..from + dim]
            };
            let got = f(q, [at(0), at(1), at(2), at(3)]);
            for (j, (o, v)) in o.iter_mut().zip(got).enumerate() {
                *o = key(4 * i + j, v);
            }
        }
    })
}

/// Cosine distance from `(a.b, a.a, b.b)`.
fn cosine_of((ab, aa, bb): (f32, f32, f32)) -> f32 {
    let denom = aa.sqrt() * bb.sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - ab / denom
    }
}

/// The centroids held at 2 bytes a component.
struct Halves {
    held: Vec<halves::FP16>,
    /// What `held` stands for.
    rounded: Vec<f32>,
    /// `rounded`'s squared norms.
    sq: Vec<f32>,
}

impl Halves {
    fn of(inputs: &Inputs) -> Self {
        let n = inputs.centroids.len();
        let mut held = vec![halves::FP16::default(); n];
        halves::f32_to_halves(&inputs.centroids, &mut held);
        let mut rounded = vec![0f32; n];
        halves::fp16s_to_f32(&held, &mut rounded);
        let sq = squared_norms(&rounded, inputs.dim);
        Halves { held, rounded, sq }
    }
}

fn squared_norms(
    vectors: &[f32],
    dim: usize,
) -> Vec<f32> {
    vectors
        .chunks_exact(dim)
        .map(|c| distance::dot(c, c))
        .collect()
}

/// One path's prototypes: (op, how, whether on halves, ranking).
macro_rules! path {
    ($inputs:expr, $sq:expr, $halves:expr, $path:ident) => {{
        let (inputs, sq): (&Inputs, &[f32]) = ($inputs, $sq);
        let halves: &Halves = $halves;
        let cs = &inputs.centroids[..];
        let four = |q: &[f32], cs: [&[f32]; 4]| {
            // SAFETY: the caller checked the path's features.
            unsafe { batch::$path::four::<f32, false, 2>(q, cs) }
        };
        let four_l2 = |q: &[f32], cs: [&[f32]; 4]| {
            // SAFETY: as above.
            unsafe { batch::$path::four::<f32, true, 2>(q, cs) }
        };
        let half = |q: &[f32], cs: [&[halves::FP16]; 4]| {
            // SAFETY: as above.
            unsafe { batch::$path::four::<_, false, 2>(q, cs) }
        };
        let half_l2 = |q: &[f32], cs: [&[halves::FP16]; 4]| {
            // SAFETY: as above.
            unsafe { batch::$path::four::<_, true, 2>(q, cs) }
        };
        let plain = |_: &[f32]| -> Box<dyn Fn(usize, f32) -> f32> {
            Box::new(|_, v| v)
        };
        macro_rules! cosine {
            ($u:literal) => {
                one_by_one(inputs, |a, b| {
                    // SAFETY: as above.
                    cosine_of(unsafe {
                        batch::$path::dot3::<true, $u>(a, b)
                    })
                })
            };
        }
        let rows: Vec<(Op, &str, bool, Rank)> = vec![
            (
                Op::L2Sq,
                "4 at a time, direct",
                false,
                by_four(cs, four_l2, plain),
            ),
            (
                Op::L2Sq,
                "4 at a time, dot and stored norms",
                false,
                by_four(cs, four, move |q| {
                    let qq = distance::dot(q, q);
                    // Rounding can take it below 0 near a centroid.
                    Box::new(move |i, v| {
                        (qq + sq[i] - 2.0 * v).max(0.0)
                    })
                }),
            ),
            (
                Op::L2Sq,
                "halves, 4 at a time, direct",
                true,
                by_four(&halves.held, half_l2, plain),
            ),
            (Op::Dot, "4 at a time", false, by_four(cs, four, plain)),
            (
                Op::Dot,
                "halves, 4 at a time",
                true,
                by_four(&halves.held, half, plain),
            ),
            (Op::Cosine, "2 accumulators", false, cosine!(2)),
            (Op::Cosine, "3 accumulators", false, cosine!(3)),
            (Op::Cosine, "4 accumulators", false, cosine!(4)),
            (
                Op::Cosine,
                "query norm once, 4 accumulators",
                false,
                Box::new(move |q, out| {
                    let aa = distance::dot(q, q);
                    let cs =
                        inputs.centroids.chunks_exact(inputs.dim);
                    for (o, c) in out.iter_mut().zip(cs) {
                        // SAFETY: as above.
                        let (ab, _, bb) = unsafe {
                            batch::$path::dot3::<false, 4>(q, c)
                        };
                        *o = cosine_of((ab, aa, bb));
                    }
                }),
            ),
            (
                Op::Cosine,
                "4 at a time, stored norms",
                false,
                by_four(cs, four, move |q| {
                    let qq = distance::dot(q, q);
                    Box::new(move |i, v| cosine_of((v, qq, sq[i])))
                }),
            ),
            (
                Op::Cosine,
                "halves, 4 at a time, stored norms",
                true,
                by_four(&halves.held, half, move |q| {
                    let qq = distance::dot(q, q);
                    let sq = &halves.sq;
                    Box::new(move |i, v| cosine_of((v, qq, sq[i])))
                }),
            ),
        ];
        rows
    }};
}

/// `got`'s error, relative to the value (cosine: absolute).
fn error(
    op: Op,
    got: f32,
    a: &[f32],
    b: &[f32],
) -> f64 {
    let want = oracle(op, a, b);
    let scale = if op == Op::Cosine {
        1.0
    } else {
        want.abs()
    };
    (got as f64 - want).abs() / scale
}

/// The largest difference a component of the query near a centroid.
const NEAR: f32 = 0.01;

fn prototypes(
    inputs: &Inputs,
    quick: bool,
) {
    let n = inputs.centroids.len() / inputs.dim;
    println!(
        "\n## Prototypes: ranking {n} centroids ({:.1} MB), {}-d: \
         ns per centroid\n",
        (inputs.centroids.len() * 4) as f64 / 1e6,
        inputs.dim
    );
    println!(
        "Not in the extension. `one at a time`: the extension's \
         one-pair kernel on that path; a scan ranks its centroids so \
         on the CPU's best path (then takes L2's square root). \
         `error`: the largest against an f64 oracle, relative to the \
         value (cosine: absolute). `error near`: the same over \
         100 queries, each {NEAR} a component or less from its \
         centroid, where L2 from norms cancels. `halves`: the \
         centroids rounded to `f16`, half the bytes; their errors \
         are against the unrounded ones.\n"
    );
    println!(
        "| path | op | how | ns | speedup | error | error near |"
    );
    println!("|---|---|---|---|---|---|---|");
    // 100 centroids, evenly spread, and a query near each.
    let near: Vec<(usize, Vec<f32>)> = inputs
        .centroids
        .chunks_exact(inputs.dim)
        .enumerate()
        .step_by((n / 100).max(1))
        .map(|(i, c)| {
            let noise = inputs.b.iter().cycle().skip(i);
            let q = c.iter().zip(noise).map(|(c, n)| c + NEAR * n);
            (i, q.collect())
        })
        .collect();
    let sq = squared_norms(&inputs.centroids, inputs.dim);
    let halves = Halves::of(inputs);
    // Every CPU with AVX2 has it; the `avx2` prototypes need it.
    #[cfg(target_arch = "x86_64")]
    assert!(is_x86_feature_detected!("f16c"), "no F16C");
    for &kernel in Kernel::ALL.iter().filter(|k| k.supported()) {
        let rows = match kernel {
            Kernel::Scalar => continue,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => path!(inputs, &sq, &halves, avx2),
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx512 => path!(inputs, &sq, &halves, avx512),
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => path!(inputs, &sq, &halves, neon),
        };
        for op in Op::ALL {
            let now = one_by_one(inputs, move |a, b| {
                kernel_call(kernel, op, a, b)
            });
            let mut base = None;
            let mine = rows.iter().filter(|r| r.0 == op);
            for (how, half, rank) in
                std::iter::once(("one at a time", false, &now)).chain(
                    mine.map(|(_, how, half, rank)| {
                        (*how, *half, rank)
                    }),
                )
            {
                let mut out = vec![0f32; n];
                rank(&inputs.a, &mut out);
                let mut worst = 0f64;
                let cs = inputs.centroids.chunks_exact(inputs.dim);
                let held = if half {
                    &halves.rounded
                } else {
                    &inputs.centroids
                };
                let held = held.chunks_exact(inputs.dim);
                for ((&got, c), held) in out.iter().zip(cs).zip(held)
                {
                    check(op, got, &inputs.a, held, how);
                    worst = worst.max(error(op, got, &inputs.a, c));
                }
                // Only reported: L2 from norms may be far off here.
                let mut worst_near = 0f64;
                for (i, q) in &near {
                    rank(q, &mut out);
                    let c = &inputs.centroids[i * inputs.dim..]
                        [..inputs.dim];
                    worst_near =
                        worst_near.max(error(op, out[*i], q, c));
                }
                let ns = ns_per_distance(quick, n, || {
                    rank(black_box(&inputs.a), &mut out);
                    black_box(&out)[0]
                });
                let base = *base.get_or_insert(ns);
                println!(
                    "| {} | {} | {how} | {ns:.1} | {:.2}x | \
                     {worst:.0e} | {worst_near:.0e} |",
                    kernel.name(),
                    op.name(),
                    base / ns
                );
            }
        }
    }
}
