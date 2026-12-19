//! Standalone kernel microbench. `cargo run --release -- [--cpu N]
//! [--quick]` prints Markdown. A: Hamming over 1,024-bit sketches as
//! `pinegres` 0.9.0 (pg_pinecone's predecessor) scanned them, through
//! a frozen copy of its dispatch. B: 1-bit code x 4-bit query planes
//! at 768-d (scalar, AVX2, AVX-512; record-major and 64-code blocks).
//! C: read roofline and a core-frequency probe. Every variant is
//! checked against the scalar reference before it is timed.
//! x86-64 only: on another architecture it says so and times
//! nothing, so CI runs the same steps on each.

#[cfg(target_arch = "x86_64")]
mod x86;

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::main();
    #[cfg(not(target_arch = "x86_64"))]
    println!("kernels: x86-64 only, nothing timed on this CPU");
}
