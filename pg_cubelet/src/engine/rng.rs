//! A tiny deterministic PRNG for everything the engine must
//! regenerate from the metapage `seed` (the rotation, the query
//! rounding offsets, k-means sampling): neither the rotation nor the
//! sample is stored, so codes are only meaningful against what the
//! seed regenerates.
//!
//! [SplitMix64](https://prng.di.unimi.it/splitmix64.c) (Steele, Lea,
//! Flood 2014) instead of `rand`: ~15 lines, no dependencies to keep
//! in step with pgrx's, and enough quality for random signs, a
//! Fisher–Yates shuffle and Floyd's sampling (Bentley & Floyd, "A
//! sample of brilliance", CACM 1987).

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

/// Domain-separation constants for [`SplitMix64::for_domain`].
/// `SplitMix64::new` doesn't hash its seed, so two consumers seeded
/// from the same `seed` would draw lock-step correlated sequences.
pub(crate) mod domain {
    // ASCII-ish "KMEANS_1"
    pub(crate) const KMEANS: u64 = 0x4B4D45414E535F31;
    /// The RaBitQ rotation's stream (`rotation.rs`): on-disk format,
    /// like `fnv1a64` — an index's codes are only meaningful
    /// against the rotation this constant and the seed regenerate.
    /// ASCII "ROTATION".
    pub(crate) const ROTATION: u64 = 0x524F544154494F4E;
    /// The query rounding offsets of `rabitq::prepare_query_into`:
    /// not on-disk format (they decide which of two neighbouring
    /// 4-bit levels a query coordinate rounds to), so ranks can
    /// differ between builds that change it. ASCII "ROUNDING".
    pub(crate) const ROUNDING: u64 = 0x524F_554E_4449_4E47;
    /// The sample queries of the build-time calibration
    /// (`calibrate.rs`): not on-disk format, they decide which
    /// rows stand in for queries. ASCII "CALIBRAT".
    pub(crate) const CALIBRATION: u64 = 0x4341_4C49_4252_4154;
    /// Which blocks a build's count reads when it does not read
    /// them all (`source.rs`). ASCII "BLOCKS__".
    pub(crate) const BLOCKS: u64 = 0x424C_4F43_4B53_5F5F;
}

/// A SplitMix64 generator, seeded once and then advanced via
/// [`next_u64`](Self::next_u64).
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// [`new`](Self::new) with one of [`domain`]'s constants XORed
    /// in: required for everything seeded from the index-wide `seed`.
    pub(crate) fn for_domain(
        seed: u64,
        domain: u64,
    ) -> Self {
        Self::new(seed ^ domain)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);

        z ^ (z >> 31)
    }

    /// A uniform `f32` in `[0, 1)`, for test data.
    #[allow(dead_code)]
    pub(crate) fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa is all an f32 can represent anyway.
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A pseudo-random `{-1.0, +1.0}` sign, each with probability 1/2
    /// — the rotation's random-sign diagonals (Ailon–Chazelle
    /// 2006).
    pub(crate) fn next_sign(&mut self) -> f32 {
        if self.next_u64() & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }

    /// A uniform index in `0..bound` (`bound > 0`), via Lemire's
    /// rejection-free bias reduction.
    pub(crate) fn next_bounded(
        &mut self,
        bound: u32,
    ) -> u32 {
        // 64-bit widening keeps the modulo bias low enough for our
        // use (all `bound`s here are at most a few million —
        // sample sizes/dimensions).
        (((self.next_u64() >> 32) * bound as u64) >> 32) as u32
    }

    /// `count` distinct indices in `0..rows`, ascending, by Floyd's
    /// algorithm: memory in `count`, not `rows`. Row numbers are
    /// `u32`s, so `rows` is at most `u32::MAX`.
    pub(crate) fn distinct(
        &mut self,
        rows: usize,
        count: usize,
    ) -> Vec<u32> {
        debug_assert!(rows <= u32::MAX as usize, "{rows} rows");
        let count = count.min(rows);
        let mut chosen = BTreeSet::new();
        for j in rows - count..rows {
            let t = self.next_bounded(j as u32 + 1);
            if !chosen.insert(t) {
                chosen.insert(j as u32);
            }
        }

        chosen.into_iter().collect()
    }

    /// Fisher–Yates shuffle of the *entire* slice.
    pub(crate) fn shuffle<T>(
        &mut self,
        slice: &mut [T],
    ) {
        for i in (1..slice.len()).rev() {
            let j = self.next_bounded(i as u32 + 1) as usize;
            slice.swap(i, j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_given_same_seed() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);

        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn domain_separation_decorrelates_same_seed() {
        // The exact bug scenario: consumers fed the SAME metapage
        // `seed` value — must no longer draw identical sequences.
        let draws = |domain: u64| -> Vec<u64> {
            let mut rng = SplitMix64::for_domain(42, domain);
            (0..10).map(|_| rng.next_u64()).collect()
        };
        let all = [
            draws(domain::KMEANS),
            draws(domain::ROTATION),
            draws(domain::ROUNDING),
            draws(domain::CALIBRATION),
            draws(domain::BLOCKS),
        ];

        for i in 0..all.len() {
            for j in i + 1..all.len() {
                assert_ne!(all[i], all[j], "domains {i} and {j}");
            }
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = SplitMix64::new(1);
        let mut b = SplitMix64::new(2);
        let seq_a: Vec<u64> = (0..10).map(|_| a.next_u64()).collect();
        let seq_b: Vec<u64> = (0..10).map(|_| b.next_u64()).collect();
        assert_ne!(seq_a, seq_b);
    }

    #[test]
    fn next_bounded_stays_in_range() {
        let mut rng = SplitMix64::new(7);

        for _ in 0..10_000 {
            let v = rng.next_bounded(17);
            assert!(v < 17);
        }
    }

    #[test]
    fn shuffle_is_a_permutation() {
        let mut rng = SplitMix64::new(99);
        let mut v: Vec<usize> = (0..256).collect();
        rng.shuffle(&mut v);
        let mut sorted = v.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..256).collect::<Vec<_>>());
    }

    #[test]
    fn distinct_clamps_to_the_rows_and_stays_in_range() {
        let mut rng = SplitMix64::new(5);
        assert!(rng.distinct(0, 0).is_empty());
        assert!(rng.distinct(5, 0).is_empty());
        assert_eq!(rng.distinct(3, 10), [0, 1, 2]);
        let top = rng.distinct(u32::MAX as usize, 3);
        assert_eq!(top.len(), 3);
        assert!(top.windows(2).all(|w| w[0] < w[1]));
        assert!(top.iter().all(|&r| r < u32::MAX));
    }

    #[test]
    fn next_f32_in_unit_range() {
        let mut rng = SplitMix64::new(3);

        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "v = {v}");
        }
    }
}
