//! `precision = f8unit`'s byte encode and decode, as a build runs
//! them per row (the held copy, and reading it back): ns per row for
//! pg_cubelet's `f32s_to_unorm8` / `unorm8_to_f32s`
//! (`pg_cubelet/src/vector/unorm8.rs`, included verbatim: NEON on
//! little-endian aarch64, AVX2 and FMA on x86_64 where the CPU has
//! them) against the scalar loop the build ran before, which LLVM
//! vectorizes on its own. `cargo run --release --bin unorm8 --
//! [--dim 768] [--cpu N] [--quick]` prints Markdown. On x86_64 the
//! crate builds for x86-64-v3 (`.cargo/config.toml`), so it needs an
//! AVX2 CPU, and its scalar loop is built for one too.
//!
//! Before timing, the encode is checked against the scalar one on
//! every `f32` bit pattern (`--quick`: every 251st), and the decode
//! on every byte.

#[path = "../../../../../pg_cubelet/src/vector/unorm8.rs"]
#[allow(dead_code)]
mod unorm8;

use std::hint::black_box;
use std::time::Instant;

use unorm8::{f32s_to_unorm8, unorm8_to_f32s, FP8Unit};

/// Rows per streamed pass: 4,096 x 768-d is 12.6 MB of `f32`s, past
/// most per-core L2s; the decode's input, 3.1 MB of bytes, fits an
/// Apple L2.
const ROWS: usize = 4_096;

fn encode_scalar(
    xs: &[f32],
    out: &mut [FP8Unit],
) {
    for (o, &x) in out.iter_mut().zip(xs) {
        *o = FP8Unit::encode(x);
    }
}

fn decode_scalar(
    held: &[FP8Unit],
    out: &mut [f32],
) {
    for (x, &b) in out.iter_mut().zip(held) {
        *x = b.decode();
    }
}

/// What the dispatched functions run here.
fn cpu_path() -> &'static str {
    unorm8::unorm8_cpu_path().unwrap_or("none: the scalar loop")
}

/// Every `step`th `f32` bit pattern through both encodes, in blocks:
/// the same bytes. Returns the patterns checked.
fn check_encode(step: u64) -> u64 {
    const BLOCK: usize = 1 << 20;
    let mut xs = Vec::with_capacity(BLOCK);
    let (mut want, mut got) = (
        vec![FP8Unit::default(); BLOCK],
        vec![FP8Unit::default(); BLOCK],
    );
    let mut checked = 0;
    let mut bits = 0u64;
    while bits <= u64::from(u32::MAX) {
        xs.clear();
        while xs.len() < BLOCK && bits <= u64::from(u32::MAX) {
            xs.push(f32::from_bits(bits as u32));
            bits += step;
        }
        let n = xs.len();
        encode_scalar(&xs, &mut want[..n]);
        f32s_to_unorm8(&xs, &mut got[..n]);
        if want[..n] != got[..n] {
            let i = (0..n).find(|&i| want[i] != got[i]).unwrap();
            panic!(
                "{:#010x} ({:e}): scalar {:?}, cpu {:?}",
                xs[i].to_bits(),
                xs[i],
                want[i],
                got[i]
            );
        }
        checked += n as u64;
    }
    checked
}

/// Every byte through both decodes: the same bits.
fn check_decode() {
    let all: Vec<FP8Unit> = (0..=255u8).map(FP8Unit).collect();
    let (mut want, mut got) = (vec![0f32; 256], vec![0f32; 256]);
    decode_scalar(&all, &mut want);
    unorm8_to_f32s(&all, &mut got);
    for b in 0..256 {
        assert_eq!(want[b].to_bits(), got[b].to_bits(), "byte {b}");
    }
}

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1), f8unit's range: the paths are branch-free,
    /// so their time does not depend on the value.
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        (((z ^ (z >> 31)) >> 40) as u32) as f32 / (1u32 << 23) as f32
            - 1.0
    }
}

/// Median ns per row over `trials`: `hot` converts row 0 again and
/// again (in L1), else each pass streams all [`ROWS`].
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
    let quick = flag("--quick");
    let trials = if quick {
        3
    } else {
        9
    };
    let dim: usize = value("--dim")
        .map_or(768, |v| v.parse().expect("--dim takes a number"));
    if let Some(cpu) = value("--cpu") {
        pin(cpu.parse().expect("--cpu takes a core number"));
    }

    let started = Instant::now();
    let checked = check_encode(if quick {
        251
    } else {
        1
    });
    check_decode();
    let check_s = started.elapsed().as_secs_f64();

    let mut rng = Rng(0x0F8_0517);
    let floats: Vec<f32> =
        (0..ROWS * dim).map(|_| rng.unit()).collect();
    let mut bytes = vec![FP8Unit::default(); ROWS * dim];
    encode_scalar(&floats, &mut bytes);
    let (mut held, mut out) =
        (vec![FP8Unit::default(); dim], vec![0f32; dim]);

    println!(
        "## `f8unit` encode and decode, {dim}-d: ns per row (median \
         of {trials} trials)\n"
    );
    println!(
        "CPU: {}; dispatched path: {}. The encode matched the scalar \
         one on {checked} `f32` bit patterns{} and the decode on all \
         256 bytes ({check_s:.1} s). `L1`: one row again and again; \
         `stream`: {ROWS} rows per pass ({:.1} MB of `f32`s for the \
         encode, {:.1} MB of bytes for the decode).\n",
        cpu_model(),
        cpu_path(),
        if checked > u64::from(u32::MAX) {
            " (all)"
        } else {
            ""
        },
        (ROWS * dim * 4) as f64 / 1e6,
        (ROWS * dim) as f64 / 1e6
    );
    println!("| step | path | L1 | stream | vs scalar |");
    println!("|---|---|---|---|---|");
    let row = |r: usize| r * dim..(r + 1) * dim;
    let enc_scalar = (
        time(true, trials, |r| {
            encode_scalar(&floats[row(r)], &mut held)
        }),
        time(false, trials, |r| {
            encode_scalar(&floats[row(r)], &mut held)
        }),
    );
    let enc_cpu = (
        time(true, trials, |r| {
            f32s_to_unorm8(&floats[row(r)], &mut held)
        }),
        time(false, trials, |r| {
            f32s_to_unorm8(&floats[row(r)], &mut held)
        }),
    );
    let dec_scalar = (
        time(true, trials, |r| {
            decode_scalar(&bytes[row(r)], &mut out)
        }),
        time(false, trials, |r| {
            decode_scalar(&bytes[row(r)], &mut out)
        }),
    );
    let dec_cpu = (
        time(true, trials, |r| {
            unorm8_to_f32s(&bytes[row(r)], &mut out)
        }),
        time(false, trials, |r| {
            unorm8_to_f32s(&bytes[row(r)], &mut out)
        }),
    );
    black_box((&held, &out));
    for (step, name, (l1, stream), base) in [
        ("encode", "scalar loop", enc_scalar, enc_scalar.1),
        ("encode", cpu_path(), enc_cpu, enc_scalar.1),
        ("decode", "scalar loop", dec_scalar, dec_scalar.1),
        ("decode", cpu_path(), dec_cpu, dec_scalar.1),
    ] {
        println!(
            "| {step} | {name} | {l1:.0} | {stream:.0} | {:.2}x |",
            base / stream
        );
    }
}
