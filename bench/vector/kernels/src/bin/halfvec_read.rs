//! Reading a `halfvec` datum's components into `f32`s, as
//! `Components::copy_to` does per row in a build's heap scan, and
//! in a rescore or a flat scan whose kernel reads no FP16s: ns per
//! row for pg_cubelet's `FP16::ne_bytes_to_f32s`
//! (`pg_cubelet/src/vector/fp16.rs`, included verbatim: the CPU's
//! conversion, `fcvtl` on aarch64 or F16C on x86_64), its one-by-one
//! `FP16::to_f32` loop, and a branch-free scalar loop LLVM can
//! vectorize, against a `vector` row's plain copy. Then the step a
//! rescore and a flat scan share, a row's exact distance to the
//! query: that copy and the `f32` kernel against the kernel reading
//! the FP16s where they lie (`pg_cubelet/src/engine/distance.rs`,
//! included verbatim). `cargo run --release --bin halfvec_read --
//! [--dim 768] [--cpu N] [--quick]` prints Markdown.
//!
//! Every path is checked against the definition of binary16 on all
//! 65,536 patterns before it is timed. Rows start 5 bytes into their
//! buffer, as a short-header datum's components do: unaligned.

#[path = "../../../../../pg_cubelet/src/engine/distance.rs"]
mod distance;
// Only the doctor reads its `name`s, `ALL` and `assumed`.
#[allow(dead_code)]
#[path = "../../../../../pg_cubelet/src/engine/features.rs"]
mod features;
#[path = "../../../../../pg_cubelet/src/vector/fp16.rs"]
#[allow(dead_code)]
mod fp16;

use fp16::FP16;
use std::hint::black_box;
use std::time::Instant;

/// Rows per streamed pass: 4,096 x 768-d FP16s is 6.3 MB, past L2.
const ROWS: usize = 4_096;
/// A short varlena header (1 byte) and pgvector's dim and unused
/// `int16`s.
const PAYLOAD_AT: usize = 5;

/// Branch-free: the FP16's exponent and fraction moved to an `f32`'s
/// places read as `2^-112` times the FP16 (a subnormal FP16 as an
/// `f32` subnormal), so one multiply by `2^112` rebiases both,
/// exactly. Infinity and NaN (exponent 31) are selected after.
/// Wrong under denormals-are-zero, which neither Postgres nor Rust
/// sets.
fn branchless_fp16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let mag = u32::from(h & 0x7fff) << 13;
    let scaled = f32::from_bits(mag) * f32::from_bits(0x7780_0000);
    let bits = if mag >= 0x0f80_0000 {
        mag | 0x7f80_0000
    } else {
        scaled.to_bits()
    };

    f32::from_bits(bits | sign)
}

/// The value binary16 `h` encodes, from IEEE 754-2008 3.6 in `f64`:
/// the oracle.
fn oracle(h: u16) -> f64 {
    let sign = if h & 0x8000 == 0 {
        1.0
    } else {
        -1.0
    };
    let exp = i32::from((h >> 10) & 0x1f);
    let frac = f64::from(h & 0x3ff);

    sign * match exp {
        0 => frac / 1024.0 * 2f64.powi(-14),
        31 if frac == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        e => (1.0 + frac / 1024.0) * 2f64.powi(e - 15),
    }
}

fn vector_copy(
    bytes: &[u8],
    out: &mut [f32],
) {
    let (words, _) = bytes.as_chunks::<4>();

    for (x, &w) in out.iter_mut().zip(words) {
        *x = f32::from_ne_bytes(w);
    }
}

fn one_by_one(
    bytes: &[u8],
    out: &mut [f32],
) {
    let (fp16s, _) = bytes.as_chunks::<2>();

    for (x, &h) in out.iter_mut().zip(fp16s) {
        *x = FP16::from_bits(u16::from_ne_bytes(h)).to_f32();
    }
}

fn branchless(
    bytes: &[u8],
    out: &mut [f32],
) {
    let (fp16s, _) = bytes.as_chunks::<2>();

    for (x, &h) in out.iter_mut().zip(fp16s) {
        *x = branchless_fp16_to_f32(u16::from_ne_bytes(h));
    }
}

fn dispatched(
    bytes: &[u8],
    out: &mut [f32],
) {
    FP16::ne_bytes_to_f32s(bytes, out);
}

/// What `FP16::ne_bytes_to_f32s` runs here.
const CPU_PATH: &str = if cfg!(target_arch = "aarch64") {
    "`FP16::ne_bytes_to_f32s`: NEON `fcvtl`"
} else if cfg!(target_arch = "x86_64") {
    "`FP16::ne_bytes_to_f32s`: F16C, if the CPU has it"
} else {
    "`FP16::ne_bytes_to_f32s`: one by one"
};

/// What `FP16::from_f32s` runs here.
const ENCODE_PATH: &str = if cfg!(target_arch = "aarch64") {
    "`FP16::from_f32s`: NEON `fcvtn`"
} else if cfg!(target_arch = "x86_64") {
    "`FP16::from_f32s`: F16C, if the CPU has it"
} else {
    "`FP16::from_f32s`: one by one"
};

type Convert = fn(&[u8], &mut [f32]);

/// Every FP16 pattern through `convert`, against [`oracle`]: equal,
/// or both NaN.
fn check(
    name: &str,
    convert: Convert,
) {
    let mut buf = vec![0u8; PAYLOAD_AT];
    buf.extend((0..=u16::MAX).flat_map(u16::to_ne_bytes));
    let mut out = vec![0f32; 1 << 16];
    convert(&buf[PAYLOAD_AT..], &mut out);

    for (h, &got) in out.iter().enumerate() {
        let want = oracle(h as u16);
        assert!(
            (want.is_nan() && got.is_nan())
                || (f64::from(got) == want
                    && got.is_sign_negative()
                        == want.is_sign_negative()),
            "{name}: {h:#06x} gave {got}, want {want}"
        );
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

/// The FP16 nearest `x` below it in magnitude (truncation: any FP16
/// will do for timing).
fn to_fp16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    let h = if exp >= 113 {
        (((exp - 112) as u16) << 10) | (frac >> 13) as u16
    } else if exp >= 103 {
        ((frac | 0x80_0000) >> (126 - exp)) as u16
    } else {
        0
    };

    sign | h
}

/// `ROWS` rows of `dim` components, each `bytes_per` wide, every
/// row's payload `PAYLOAD_AT` bytes past an 8-aligned start.
struct Rows {
    buf: Vec<u8>,
    stride: usize,
    len: usize,
}

impl Rows {
    fn new(
        dim: usize,
        half: bool,
        rng: &mut Rng,
    ) -> Rows {
        let len = dim
            * if half {
                2
            } else {
                4
            };
        let stride = (PAYLOAD_AT + len).next_multiple_of(8);
        let mut buf = vec![0u8; stride * ROWS];
        for r in 0..ROWS {
            let row = &mut buf[r * stride + PAYLOAD_AT..][..len];
            for c in 0..dim {
                let x = rng.unit();
                if half {
                    row[2 * c..][..2]
                        .copy_from_slice(&to_fp16(x).to_ne_bytes());
                } else {
                    row[4 * c..][..4]
                        .copy_from_slice(&x.to_ne_bytes());
                }
            }
        }

        Rows { buf, stride, len }
    }

    fn row(
        &self,
        r: usize,
    ) -> &[u8] {
        &self.buf[r * self.stride + PAYLOAD_AT..][..self.len]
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
/// stream figure of row `base`.
fn table(
    measured: &[(&str, f64, f64)],
    base: usize,
) {
    let base = measured[base].2;
    println!("| path | L1 | stream | per 1M rows | vs one by one |");
    println!("|---|---|---|---|---|");

    for &(name, l1, stream) in measured {
        // ns a row x 1e6 rows = ms.
        println!(
            "| {name} | {l1:.0} | {stream:.0} | {stream:.0} ms | \
             {:.1}x |",
            base / stream
        );
    }
}

type Encode = fn(&[f32], &mut [FP16]);

fn encode_one_by_one(
    xs: &[f32],
    out: &mut [FP16],
) {
    for (h, &x) in out.iter_mut().zip(xs) {
        *h = FP16::from_f32(x);
    }
}

fn encode_dispatched(
    xs: &[f32],
    out: &mut [FP16],
) {
    FP16::from_f32s(xs, out);
}

/// Every FP16's value through `encode` gives back its FP16 (a NaN,
/// some NaN).
fn check_encode(
    name: &str,
    encode: Encode,
) {
    let xs: Vec<f32> = (0..=u16::MAX)
        .map(|b| FP16::from_bits(b).to_f32())
        .collect();
    let mut out = vec![FP16::default(); xs.len()];
    encode(&xs, &mut out);

    for (h, (&got, &x)) in out.iter().zip(&xs).enumerate() {
        assert!(
            got.to_bits() == h as u16
                || (x.is_nan() && got.to_f32().is_nan()),
            "{name}: {h:#06x} came back {:#06x}",
            got.to_bits()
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

    let paths: [(&str, Convert); 3] = [
        ("one by one (`FP16::to_f32`)", one_by_one),
        ("branch-free scalar", branchless),
        (CPU_PATH, dispatched),
    ];
    for &(name, convert) in &paths {
        check(name, convert);
    }

    let mut rng = Rng(0xD157_A9CE);
    let fp16s = Rows::new(dim, true, &mut rng);
    let floats = Rows::new(dim, false, &mut rng);
    let mut out = vec![0f32; dim];

    println!(
        "## A `halfvec` row's FP16s to `f32`s, {dim}-d: ns per row \
         (median of {trials} trials)\n"
    );
    println!(
        "CPU: {}. Every path matched the binary16 definition on all \
         65,536 patterns. `L1`: one row again and again; `stream`: \
         {ROWS} rows ({:.1} MB of FP16s) per pass. `per 1M rows`: \
         the stream figure for a million-row build scan.\n",
        cpu_model(),
        (ROWS * dim * 2) as f64 / 1e6
    );
    let mut measured: Vec<(&str, f64, f64)> = Vec::new();
    let mut measure = |name, rows: &Rows, convert: Convert| {
        let mut step = |r: usize| {
            convert(rows.row(r), &mut out);
            black_box(&mut out);
        };
        let l1 = time(true, trials, &mut step);
        let stream = time(false, trials, &mut step);
        measured.push((name, l1, stream));
    };
    measure("`vector` copy (for scale)", &floats, vector_copy);
    for &(name, convert) in &paths {
        measure(name, &fp16s, convert);
    }
    // `paths[0]`, the one-by-one loop.
    table(&measured, 1);

    // The build's other direction: each row it holds as FP16s.
    let encodes: [(&str, Encode); 2] = [
        ("one by one (`FP16::from_f32`)", encode_one_by_one),
        (ENCODE_PATH, encode_dispatched),
    ];
    for &(name, encode) in &encodes {
        check_encode(name, encode);
    }
    let values: Vec<f32> = (0..ROWS)
        .flat_map(|r| {
            let row = fp16s.row(r);
            let (h, _) = row.as_chunks::<2>();
            h.iter()
                .map(|&h| {
                    FP16::from_bits(u16::from_ne_bytes(h)).to_f32()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut held = vec![FP16::default(); dim];
    println!(
        "\n## `f32`s to a `halfvec` row's FP16s, {dim}-d: ns per row \
         (median of {trials} trials)\n"
    );
    println!(
        "As the build holds a `halfvec` row. Every path gave back \
         each of the 65,536 FP16s from its value.\n"
    );
    let measured: Vec<(&str, f64, f64)> = encodes
        .iter()
        .map(|&(name, encode)| {
            let mut step = |r: usize| {
                encode(&values[r * dim..][..dim], &mut held);
                black_box(&mut held);
            };
            let l1 = time(true, trials, &mut step);
            let stream = time(false, trials, &mut step);
            (name, l1, stream)
        })
        .collect();
    table(&measured, 0);

    let query: Vec<f32> = (0..dim).map(|_| rng.unit()).collect();
    rescore_step(trials, &fp16s, &query);
}

type Plain = fn(&[f32], &[f32]) -> f32;
type InPlace = fn(&[f32], &[u8]) -> Option<f32>;

/// The rescore's step for a `halfvec` row, its exact distance to
/// `query`: the copy into a scratch and the `f32` kernel, against
/// the kernel reading the FP16s where they lie. Prints a table.
fn rescore_step(
    trials: usize,
    rows: &Rows,
    query: &[f32],
) {
    let ops: [(&str, Plain, InPlace); 3] = [
        ("l2_sq", distance::l2_sq, distance::l2_sq_fp16s),
        ("dot", distance::dot, distance::dot_fp16s),
        ("cosine", distance::cosine, distance::cosine_fp16s),
    ];
    let dim = query.len();
    let mut scratch = vec![0f32; dim];
    println!(
        "\n## A `halfvec` row's exact distance, {dim}-d: ns per row \
         (median of {trials} trials)\n"
    );
    println!(
        "As the rescore scores a row against the query; distance \
         kernel: {}. `copied`: `FP16::ne_bytes_to_f32s` into a \
         scratch, then the `f32` kernel. `in place`: the kernel \
         reads the FP16s where they lie, to the same bits (checked \
         on every row).\n",
        distance::Kernel::best().name()
    );
    println!("| op | path | L1 | stream | vs copied |");
    println!("|---|---|---|---|---|");

    for (name, plain, in_place) in ops {
        let mut copied = |r: usize| {
            FP16::ne_bytes_to_f32s(rows.row(r), &mut scratch);
            plain(query, &scratch)
        };
        let in_place = |r: usize| in_place(query, rows.row(r));
        for r in 0..ROWS {
            if let Some(got) = in_place(r) {
                assert_eq!(
                    got.to_bits(),
                    copied(r).to_bits(),
                    "{name} row {r}"
                );
            }
        }
        let mut step = |r: usize| {
            black_box(copied(r));
        };
        let l1 = time(true, trials, &mut step);
        let stream = time(false, trials, &mut step);
        println!(
            "| {name} | copied | {l1:.1} | {stream:.1} | 1.0x |"
        );
        if in_place(0).is_none() {
            println!(
                "| {name} | in place | - | - | this CPU's kernel \
                 reads no FP16s |"
            );
            continue;
        }
        let mut step = |r: usize| {
            black_box(in_place(r));
        };
        let l1 = time(true, trials, &mut step);
        let fused = time(false, trials, &mut step);
        println!(
            "| {name} | in place | {l1:.1} | {fused:.1} | {:.1}x |",
            stream / fused
        );
    }
}
