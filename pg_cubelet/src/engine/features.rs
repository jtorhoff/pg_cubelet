//! The x86_64 CPU features the SIMD paths check. Each path checks
//! its exported list ([`has`]), the list `cubelet.doctor()` shows;
//! the distance kernel's preference and FP16 reads add one feature
//! each to theirs. No pgrx, so `bench/vector/kernels` can include
//! this file.

#![forbid(unsafe_code)]

/// An x86_64 feature that a build may assume or a path checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Feature {
    Sse42,
    Popcnt,
    Avx,
    Avx2,
    Fma,
    F16c,
    Avx512f,
    Avx512bw,
    Avx512vpopcntdq,
}

impl Feature {
    pub(crate) const ALL: [Feature; 9] = [
        Feature::Sse42,
        Feature::Popcnt,
        Feature::Avx,
        Feature::Avx2,
        Feature::Fma,
        Feature::F16c,
        Feature::Avx512f,
        Feature::Avx512bw,
        Feature::Avx512vpopcntdq,
    ];

    /// As the detail shows it. The detail joins names with ", ",
    /// so none may hold it (the pg_test splits on it).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Feature::Sse42 => "SSE4.2",
            Feature::Popcnt => "POPCNT",
            Feature::Avx => "AVX",
            Feature::Avx2 => "AVX2",
            Feature::Fma => "FMA",
            Feature::F16c => "F16C",
            Feature::Avx512f => "AVX-512F",
            Feature::Avx512bw => "AVX-512BW",
            Feature::Avx512vpopcntdq => "AVX-512 VPOPCNTDQ",
        }
    }

    /// Whether the build assumes it (its target enables it).
    pub(crate) fn assumed(self) -> bool {
        match self {
            Feature::Sse42 => cfg!(target_feature = "sse4.2"),
            Feature::Popcnt => cfg!(target_feature = "popcnt"),
            Feature::Avx => cfg!(target_feature = "avx"),
            Feature::Avx2 => cfg!(target_feature = "avx2"),
            Feature::Fma => cfg!(target_feature = "fma"),
            Feature::F16c => cfg!(target_feature = "f16c"),
            Feature::Avx512f => cfg!(target_feature = "avx512f"),
            Feature::Avx512bw => cfg!(target_feature = "avx512bw"),
            Feature::Avx512vpopcntdq => {
                cfg!(target_feature = "avx512vpopcntdq")
            }
        }
    }

    /// Whether this CPU has it.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn present(self) -> bool {
        match self {
            Feature::Sse42 => is_x86_feature_detected!("sse4.2"),
            Feature::Popcnt => is_x86_feature_detected!("popcnt"),
            Feature::Avx => is_x86_feature_detected!("avx"),
            Feature::Avx2 => is_x86_feature_detected!("avx2"),
            Feature::Fma => is_x86_feature_detected!("fma"),
            Feature::F16c => is_x86_feature_detected!("f16c"),
            Feature::Avx512f => is_x86_feature_detected!("avx512f"),
            Feature::Avx512bw => {
                is_x86_feature_detected!("avx512bw")
            }
            Feature::Avx512vpopcntdq => {
                is_x86_feature_detected!("avx512vpopcntdq")
            }
        }
    }
}

/// Whether this CPU has every feature of `needs`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn has(needs: &[Feature]) -> bool {
    needs.iter().all(|&f| f.present())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `Feature::ALL` lists each feature once, in rank order. A new
    /// variant fails to compile here: list it in `ALL` too, or
    /// `cubelet.doctor()` drops it unseen.
    #[test]
    fn feature_all_lists_each_feature_once() {
        let rank = |f: Feature| match f {
            Feature::Sse42 => 0,
            Feature::Popcnt => 1,
            Feature::Avx => 2,
            Feature::Avx2 => 3,
            Feature::Fma => 4,
            Feature::F16c => 5,
            Feature::Avx512f => 6,
            Feature::Avx512bw => 7,
            Feature::Avx512vpopcntdq => 8,
        };
        let ranks: Vec<usize> =
            Feature::ALL.iter().map(|&f| rank(f)).collect();
        assert_eq!(ranks, (0..9).collect::<Vec<_>>());
    }
}
