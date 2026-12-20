//! A k-means sample row to and from E3M4 bytes, as a build holds
//! and reads it: ns per row for pg_cubelet's `E3M4::from_f32s`
//! and `E3M4::to_f32s` (`pg_cubelet/src/vector/fp8.rs`, included
//! verbatim: NEON on aarch64, AVX2 on x86_64) against its
//! one-by-one `E3M4::from_f32` and `E3M4::to_f32` loops. The compiler
//! may vectorize those loops itself (it does on aarch64): the gain
//! is then over its code, not over scalar code. `cargo run
//! --release --bin e3m4 -- [--dim 768] [--cpu N] [--quick]` prints
//! Markdown.
//!
//! Every path is checked against the definition of E3M4 before it
//! is timed: every code read, and the nearest code to each code's
//! value, to the ties between neighbours and to the `f32`s either
//! side of each.

// Only the doctor reads its `name`s, `ALL` and `assumed`.
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/features.rs"]
mod features;
#[path = "../../../../../pg_cubelet/src/vector/fp8.rs"]
#[allow(dead_code)]
mod fp8;

use fp8::E3M4;
use std::hint::black_box;
use std::time::Instant;

/// Rows per streamed pass: 4,096 x 768-d `f32`s is 12.6 MB, past L2.
const ROWS: usize = 4_096;

/// The value E3M4 `b` encodes, from its definition in `f64`: the
/// oracle. `None` for NaN.
fn oracle(b: u8) -> Option<f64> {
    let sign = if b & 0x80 == 0 {
        1.0
    } else {
        -1.0
    };
    let exp = i32::from((b >> 4) & 7);
    let frac = f64::from(b & 0xf) / 16.0;

    match (exp, b & 0xf) {
        (7, 15) => None,
        (0, _) => Some(sign * 2f64.powi(-2) * frac),
        _ => Some(sign * 2f64.powi(exp - 3) * (1.0 + frac)),
    }
}

/// The code nearest `x` by [`oracle`], every code tried: of two as
/// near, the even one.
fn nearest(x: f32) -> u8 {
    let a = f64::from(x.abs());
    let mut best = (f64::INFINITY, 0u8);
    for b in 0..0x7f {
        let off = (oracle(b).expect("finite") - a).abs();
        if off < best.0 || (off == best.0 && b & 1 == 0) {
            best = (off, b);
        }
    }

    best.1 | ((x.to_bits() >> 24) & 0x80) as u8
}

type Decode = fn(&[E3M4], f32, &mut [f32]);
type Encode = fn(&[f32], f32, &mut [E3M4]);

fn decode_one_by_one(
    held: &[E3M4],
    by: f32,
    out: &mut [f32],
) {
    for (x, c) in out.iter_mut().zip(held) {
        *x = c.to_f32() * by;
    }
}

fn encode_one_by_one(
    xs: &[f32],
    by: f32,
    out: &mut [E3M4],
) {
    for (b, &x) in out.iter_mut().zip(xs) {
        *b = E3M4::from_f32(x * by);
    }
}

/// Every code through `decode`, against [`oracle`] times a power of
/// two: equal, or both NaN.
fn check_decode(
    name: &str,
    decode: Decode,
) {
    let codes: Vec<E3M4> =
        (0..=u8::MAX).map(E3M4::from_bits).collect();
    let mut out = vec![0f32; codes.len()];

    for by in [1.0f32, 0.25] {
        decode(&codes, by, &mut out);
        for (c, &got) in codes.iter().zip(&out) {
            let b = c.to_bits();
            let same = match oracle(b) {
                None => got.is_nan(),
                Some(want) => {
                    f64::from(got) == want * f64::from(by)
                        && got.is_sign_negative() == (b & 0x80 != 0)
                }
            };
            assert!(same, "{name}: {b:#04x} times {by} gave {got}");
        }
    }
}

/// Each code's value, the tie with the next code and the `f32`s
/// either side of it, both signs, through `encode`: the code
/// [`nearest`] gives.
fn check_encode(
    name: &str,
    encode: Encode,
) {
    let mut xs = Vec::new();
    for b in 0..0x7e {
        let x = E3M4::from_bits(b).to_f32();
        let next = E3M4::from_bits(b + 1).to_f32();
        let tie = (x + next) / 2.0;
        let bits = tie.to_bits();
        let near =
            [f32::from_bits(bits - 1), f32::from_bits(bits + 1)];
        xs.extend([x, next, tie, near[0], near[1]]);
    }
    let negated: Vec<f32> = xs.iter().map(|x| -x).collect();
    xs.extend(negated);
    let mut out = vec![E3M4::default(); xs.len()];
    encode(&xs, 1.0, &mut out);

    for (&x, got) in xs.iter().zip(&out) {
        let (got, want) = (got.to_bits(), nearest(x));
        assert_eq!(got, want, "{name}: {x:e} gave {got:#04x}");
    }
}

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1), as an embedding's components roughly are.
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);

        (((z ^ (z >> 31)) >> 40) as u32) as f32 / (1u32 << 23) as f32
            - 1.0
    }
}

/// Median ns per row over `trials` of `convert(row)`: `hot`
/// converts row 0 again and again (in L1), else each pass streams
/// all [`ROWS`].
fn time(
    hot: bool,
    trials: usize,
    mut convert: impl FnMut(usize),
) -> f64 {
    let passes = if hot {
        ROWS * 8
    } else {
        8
    };
    let mut samples: Vec<f64> = (0..trials)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..passes {
                if hot {
                    convert(black_box(0));
                } else {
                    for r in 0..ROWS {
                        convert(black_box(r));
                    }
                }
            }
            let n = if hot {
                passes
            } else {
                passes * ROWS
            };
            start.elapsed().as_nanos() as f64 / n as f64
        })
        .collect();
    samples.sort_by(f64::total_cmp);

    samples[trials / 2]
}

/// Prints `measured` (name, L1, stream) as a table against the
/// stream figure of its first row, the one-by-one loop.
fn table(measured: &[(String, f64, f64)]) {
    let base = measured[0].2;
    println!(
        "| path | L1 | stream | per 100k rows | vs one by one |"
    );
    println!("|---|---|---|---|---|");

    for (name, l1, stream) in measured {
        // ns a row x 1e5 rows = 0.1 ms.
        println!(
            "| {name} | {l1:.0} | {stream:.0} | {:.1} ms | {:.1}x |",
            stream / 10.0,
            base / stream
        );
    }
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
                .into();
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
        .unwrap_or_else(|| "unknown".into())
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let trials = if flag("--quick") {
        3
    } else {
        9
    };
    let dim: usize = value("--dim")
        .map_or(768, |v| v.parse().expect("--dim takes a number"));
    if let Some(cpu) = value("--cpu") {
        pin(cpu.parse().expect("--cpu takes a core number"));
    }
    // What the row conversions run here, as the doctor names it.
    let path = E3M4::cpu_path().unwrap_or("one by one");
    let decodes: [(String, Decode); 2] = [
        ("one by one (`E3M4::to_f32`)".into(), decode_one_by_one),
        (format!("`E3M4::to_f32s`: {path}"), E3M4::to_f32s),
    ];
    let encodes: [(String, Encode); 2] = [
        ("one by one (`E3M4::from_f32`)".into(), encode_one_by_one),
        (format!("`E3M4::from_f32s`: {path}"), E3M4::from_f32s),
    ];
    for (name, decode) in &decodes {
        check_decode(name, *decode);
    }
    for (name, encode) in &encodes {
        check_encode(name, *encode);
    }

    // Each row at its own scale, as the sample holds it.
    let mut rng = Rng(0xE3_A4);
    let values: Vec<f32> =
        (0..ROWS * dim).map(|_| rng.unit()).collect();
    let scales: Vec<f32> =
        values.chunks_exact(dim).map(E3M4::scale).collect();
    let mut codes = vec![E3M4::default(); ROWS * dim];
    for ((row, &by), held) in values
        .chunks_exact(dim)
        .zip(&scales)
        .zip(codes.chunks_exact_mut(dim))
    {
        E3M4::from_f32s(row, by, held);
    }

    println!(
        "## A sample row to E3M4 bytes, {dim}-d: ns per row (median \
         of {trials} trials)\n"
    );
    println!(
        "CPU: {}. As a build holds a k-means sample row: every \
         path gave the nearest code by the definition to each \
         code's value, tie and near-tie. `L1`: one row again and \
         again; `stream`: {ROWS} rows ({:.1} MB of `f32`s) per pass. \
         `per 100k rows`: the stream figure for a full sample. \
         The compiler may vectorize the one-by-one loops itself: \
         the gain is then over its code, not over scalar code.\n",
        cpu_model(),
        (ROWS * dim * 4) as f64 / 1e6
    );
    let mut held = vec![E3M4::default(); dim];
    let measured: Vec<(String, f64, f64)> = encodes
        .iter()
        .map(|(name, encode)| {
            let mut step = |r: usize| {
                encode(
                    &values[r * dim..][..dim],
                    scales[r],
                    &mut held,
                );
                black_box(&mut held);
            };
            let l1 = time(true, trials, &mut step);
            let stream = time(false, trials, &mut step);
            (name.clone(), l1, stream)
        })
        .collect();
    table(&measured);

    println!(
        "\n## E3M4 bytes to a sample row, {dim}-d: ns per row \
         (median of {trials} trials)\n"
    );
    println!(
        "As k-means reads a row, once a pass. Every path matched \
         the definition on all 256 codes.\n"
    );
    let mut out = vec![0f32; dim];
    let measured: Vec<(String, f64, f64)> = decodes
        .iter()
        .map(|(name, decode)| {
            let mut step = |r: usize| {
                let by = scales[r].recip();
                decode(&codes[r * dim..][..dim], by, &mut out);
                black_box(&mut out);
            };
            let l1 = time(true, trials, &mut step);
            let stream = time(false, trials, &mut step);
            (name.clone(), l1, stream)
        })
        .collect();
    table(&measured);
}
