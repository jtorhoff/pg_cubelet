//! A tiny deterministic PRNG for everything the engine must
//! regenerate from the metapage `seed` (the rotation, the query
//! rounding offsets, k-means sampling): neither the rotation nor the
//! sample is stored, so codes are only meaningful against what the
//! seed regenerates.
//!
//! SplitMix64 (Steele, Lea & Flood, "Fast Splittable Pseudorandom
//! Number Generators", OOPSLA 2014: the golden gamma and
//! `mix64variant13`) instead of `rand`: ~15 lines, no dependencies
//! to keep in step with pgrx's, and enough quality for random signs,
//! a Fisher–Yates shuffle and Floyd's sampling (Bentley & Floyd, "A
//! sample of brilliance", CACM 1987). Bounded draws are Lemire's
//! ("Fast Random Integer Generation in an Interval", ACM TOMACS
//! 2019), unbiased; the rotation's shuffle keeps the biased ones it
//! was built with ([`SplitMix64::shuffle_multiply_shift`]).
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

/// Domain-separation constants for [`SplitMix64::for_domain`].
/// `SplitMix64::new` doesn't hash its seed, so two consumers seeded
/// from the same `seed` would draw lock-step correlated sequences.
pub(crate) mod domain {
    /// The k-means sample (`kmeans.rs`), the shadow test's too
    /// (`shadow.rs`): not on-disk format. ASCII "KMEANS__".
    pub(crate) const KMEANS: u64 = 0x4B_4D_45_41_4E_53_5F_5F;
    /// The RaBitQ rotation's stream (`rotation.rs`): on-disk format,
    /// like `fnv1a64` — an index's codes are only meaningful
    /// against the rotation this constant and the seed regenerate.
    /// ASCII "ROTATION".
    pub(crate) const ROTATION: u64 = 0x52_4F_54_41_54_49_4F_4E;
    /// The query rounding offsets of `rabitq::prepare_query_into`:
    /// not on-disk format (they decide which of two neighbouring
    /// 4-bit levels a query coordinate rounds to), so ranks can
    /// differ between builds that change it. ASCII "ROUNDING".
    pub(crate) const ROUNDING: u64 = 0x52_4F_55_4E_44_49_4E_47;
    /// The sample queries of the calibration, a build's
    /// (`calibrate.rs`) and a later one (`recalibrate.rs`): not
    /// on-disk format, they decide which
    /// rows stand in for queries. ASCII "CALIBRAT".
    pub(crate) const CALIBRATION: u64 = 0x43_41_4C_49_42_52_41_54;
    /// The rows that stand in for sample queries a cosine index
    /// leaves out (`source.rs`). ASCII "SPAREROW".
    pub(crate) const SPARES: u64 = 0x53_50_41_52_45_52_4F_57;
    /// Which blocks a build's count reads when it does not read
    /// them all (`source.rs`). ASCII "BLOCKS__".
    pub(crate) const BLOCKS: u64 = 0x42_4C_4F_43_4B_53_5F_5F;
    /// The rows a build's count keeps for the k-means sample's
    /// center (`source.rs`). ASCII "CENTER__".
    pub(crate) const CENTER: u64 = 0x43_45_4E_54_45_52_5F_5F;
    /// A list split's 2-means seeding (`split.rs`), XORed with the
    /// split list's chain id too: not on-disk format. ASCII
    /// "SPLIT___".
    pub(crate) const SPLIT: u64 = 0x53_50_4C_49_54_5F_5F_5F;
    /// The shadow test's sample (`shadow.rs`): not on-disk format.
    /// ASCII "SHADOW__".
    pub(crate) const SHADOW: u64 = 0x53_48_41_44_4F_57_5F_5F;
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

    /// A uniform index in `0..bound` (`bound > 0`): Lemire's
    /// multiply-shift, redrawn while the product's low half is
    /// below `2^32 mod bound`, which leaves each index the same
    /// number of draws. That is rare (at most `bound / 2^32` of
    /// draws), and only then is the modulo taken.
    pub(crate) fn next_bounded(
        &mut self,
        bound: u32,
    ) -> u32 {
        debug_assert!(bound > 0, "a bound of 0");
        let mut m = self.product(bound);
        if (m as u32) < bound {
            let least = bound.wrapping_neg() % bound;
            while (m as u32) < least {
                m = self.product(bound);
            }
        }

        (m >> 32) as u32
    }

    /// A draw's top 32 bits times `bound`: its top half is the
    /// multiply-shift index in `0..bound`.
    fn product(
        &mut self,
        bound: u32,
    ) -> u64 {
        (self.next_u64() >> 32) * u64::from(bound)
    }

    /// `count` distinct indices in `0..rows`, ascending, by Floyd's
    /// algorithm: memory in `count`, not `rows` (10 to 16 bytes an
    /// index while drawn, the table's and the result's; 4 after).
    /// Row numbers are `u32`s, so `rows` is at most `u32::MAX`.
    pub(crate) fn distinct(
        &mut self,
        rows: usize,
        count: usize,
    ) -> Vec<u32> {
        assert!(rows <= u32::MAX as usize, "{rows} rows"); // internal
        let count = count.min(rows);
        let mut chosen = Chosen::new(count);
        let mut out = Vec::with_capacity(count);
        for j in rows - count..rows {
            let t = self.next_bounded(j as u32 + 1);
            let pick = if chosen.insert(t) {
                t
            } else {
                // Every index chosen so far is below `j`.
                let fresh = chosen.insert(j as u32);
                debug_assert!(fresh, "{j} chosen twice");
                j as u32
            };
            out.push(pick);
        }
        out.sort_unstable();

        out
    }

    /// Fisher–Yates shuffle of the *entire* slice: not for what is
    /// stored or regenerated from a stored seed, as this shuffle's
    /// draws changed once (to unbiased) and may again. The
    /// rotation takes [`Self::shuffle_multiply_shift`].
    pub(crate) fn shuffle<T>(
        &mut self,
        slice: &mut [T],
    ) {
        for i in (1..slice.len()).rev() {
            let j = self.next_bounded(i as u32 + 1) as usize;
            slice.swap(i, j);
        }
    }

    /// [`shuffle`](Self::shuffle) by the multiply-shift index
    /// alone, never redrawn: an index's odds off by about
    /// `len / 2^32`, for a `len` far below `2^32`. The
    /// rotation's (on-disk format: an index's codes hold only
    /// against the rotation its seed regenerates), so it stays.
    pub(crate) fn shuffle_multiply_shift<T>(
        &mut self,
        slice: &mut [T],
    ) {
        for i in (1..slice.len()).rev() {
            let j = (self.product(i as u32 + 1) >> 32) as usize;
            slice.swap(i, j);
        }
    }
}

/// The indices [`SplitMix64::distinct`] has chosen: open
/// addressing with linear probing (Knuth, TAOCP vol. 3, 6.4) at a
/// load of at most 2/3, by Fibonacci hashing's top bits. An index
/// is below `u32::MAX`, which marks a free slot.
struct Chosen {
    slots: Vec<u32>,
    shift: u32,
    /// Indices held, at most the `count` the table was made for:
    /// past it, a probe could find no free slot.
    held: usize,
    count: usize,
}

impl Chosen {
    const FREE: u32 = u32::MAX;

    fn new(count: usize) -> Self {
        let len = (count * 3).div_ceil(2).next_power_of_two().max(2);

        Chosen {
            slots: vec![Self::FREE; len],
            shift: 64 - len.trailing_zeros(),
            held: 0,
            count,
        }
    }

    /// Adds `index`; whether it was not there yet.
    fn insert(
        &mut self,
        index: u32,
    ) -> bool {
        debug_assert!(index != Self::FREE);
        let mask = self.slots.len() - 1;
        let hash =
            u64::from(index).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut at = (hash >> self.shift) as usize;

        loop {
            match self.slots[at] {
                Self::FREE => {
                    debug_assert!(self.held < self.count);
                    self.held += 1;
                    self.slots[at] = index;

                    return true;
                }
                held if held == index => return false,
                _ => at = (at + 1) & mask,
            }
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
            draws(domain::SPLIT),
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

    /// At a bound of `3 * 2^30`, of every 4 draws multiply-shift
    /// gives 2 to the index divisible by 3 and 1 to each of the
    /// other two, so that index comes up half the time, not a
    /// third.
    #[test]
    fn bounded_draws_are_unbiased_where_multiply_shift_is_not() {
        let bound = 3u32 << 30;
        let thirds = |draw: &mut dyn FnMut() -> u32| {
            let n = 30_000;
            let zero =
                (0..n).filter(|_| draw().is_multiple_of(3)).count();

            zero as f64 / n as f64
        };
        let mut rng = SplitMix64::new(11);
        let fair = thirds(&mut || rng.next_bounded(bound));
        assert!((fair - 1.0 / 3.0).abs() < 0.02, "{fair}");
        let mut rng = SplitMix64::new(11);
        let biased =
            thirds(&mut || (rng.product(bound) >> 32) as u32);
        assert!((biased - 0.5).abs() < 0.02, "{biased}");
    }

    /// The rotation's shuffle swaps by the multiply-shift index of
    /// each draw, as it always has.
    #[test]
    fn the_rotations_shuffle_is_multiply_shift() {
        let mut v: Vec<u32> = (0..300).collect();
        SplitMix64::new(4).shuffle_multiply_shift(&mut v);
        let mut rng = SplitMix64::new(4);
        let mut w: Vec<u32> = (0..300).collect();
        for i in (1..w.len()).rev() {
            let x = rng.next_u64() >> 32;
            w.swap(i, ((x * (i as u64 + 1)) >> 32) as usize);
        }
        assert_eq!(v, w);
    }

    /// The same set as Floyd's algorithm over a `BTreeSet`, the
    /// same draws.
    #[test]
    fn distinct_is_floyds_sample() {
        for (rows, count, seed) in
            [(10, 10, 1), (1_000, 7, 2), (100_000, 30_000, 3)]
        {
            let mut rng = SplitMix64::new(seed);
            let mut chosen = std::collections::BTreeSet::new();
            for j in rows - count..rows {
                let t = rng.next_bounded(j as u32 + 1);
                if !chosen.insert(t) {
                    chosen.insert(j as u32);
                }
            }
            let floyd: Vec<u32> = chosen.into_iter().collect();
            assert_eq!(
                SplitMix64::new(seed).distinct(rows, count),
                floyd
            );
        }
    }

    /// Each of 10 rows is in a sample of 3 three times in ten.
    #[test]
    fn distinct_is_uniform() {
        let mut rng = SplitMix64::new(8);
        let mut hits = [0u32; 10];
        let draws = 30_000;
        for _ in 0..draws {
            for i in rng.distinct(10, 3) {
                hits[i as usize] += 1;
            }
        }
        for h in hits {
            let share = f64::from(h) / f64::from(draws);
            assert!((share - 0.3).abs() < 0.015, "{hits:?}");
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

    /// Past `u32::MAX` rows, `j as u32 + 1` would overflow:
    /// refused in release too.
    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "rows")]
    fn distinct_refuses_more_rows_than_a_u32_holds() {
        SplitMix64::new(1).distinct(u32::MAX as usize + 1, 0);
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
