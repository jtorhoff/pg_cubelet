//! Exact distance/similarity math shared by k-means training and
//! exact-rescore.
//! Sign/scale conventions match pgvector's own operators exactly (not
//! just "some sensible distance") since the tests compare the
//! engine's output order/values against `ORDER BY col <-> $1` etc.
//! run straight through pgvector:
//! - `vector_l2_ops` (`<->`): Euclidean distance,
//!   `sqrt(sum((a_i-b_i)^2))`.
//! - `vector_cosine_ops` (`<=>`): *cosine distance*, `1 -
//!   cosine_similarity`.
//! - `vector_ip_ops` (`<#>`): *negative* inner product, `-(a . b)` —
//!   pgvector's own choice, so that ascending order (closest first)
//!   still means "smallest value first" like the other two.
//!
//! One exception: the cosine distance of a zero vector is 1 here, so
//! that lists rank, and NaN (last) in pgvector. No row meets it: a
//! cosine index holds no zero vector ([`Metric::indexes`]).

#![forbid(unsafe_code)]

use super::distance;

/// The three opclasses `am::build_checks::metric_for_opclass` maps to
/// — plain `u8` on disk (the metapage's `metric` field), not a bare
/// `String`, so the metapage has a fixed-width, allocation-free
/// representation like every other field in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Metric {
    L2 = 0,
    Cosine = 1,
    Ip = 2,
}

impl Metric {
    /// The name `cubelet.create_index` takes and an operator
    /// class's name carries.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Metric::L2 => "l2",
            Metric::Cosine => "cosine",
            Metric::Ip => "ip",
        }
    }

    /// Round-trips through the metapage's `u8` encoding; `None` for a
    /// byte no build wrote (the metapage reader raises it as a
    /// corrupt index).
    pub(crate) fn try_from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Metric::L2),
            1 => Some(Metric::Cosine),
            2 => Some(Metric::Ip),
            _ => None,
        }
    }

    pub(crate) fn as_u8(self) -> u8 {
        self as u8
    }

    /// The metric rows are clustered into IVF lists by. Inner product
    /// isn't a distance (the largest-norm centroid wins most
    /// rows), so it partitions by L2; probing still ranks by `q·c`.
    /// A simpler variant of Auvolat et al., "Clustering is Efficient
    /// for Approximate MIPS" (arXiv:1507.05910, 2015), who
    /// cluster after reducing MIPS to cosine search.
    pub(crate) fn partition(self) -> Self {
        match self {
            Metric::Ip => Metric::L2,
            m => m,
        }
    }

    /// Whether an index holds a row of `vector`. A cosine index
    /// leaves out a zero vector (one whose squares vanish, too), as
    /// pgvector's indexes do: it has no cosine distance.
    pub(crate) fn indexes(
        self,
        vector: &[f32],
    ) -> bool {
        self != Metric::Cosine || distance::dot(vector, vector) != 0.0
    }
}

pub(crate) fn l2_norm(a: &[f32]) -> f32 {
    distance::dot(a, a).sqrt()
}

/// The exact distance `am::build_checks::metric_for_opclass`'s metric
/// would compute for `a`/`b` — used for k-means assignment (which
/// needs *a* distance, exact or not) and exact-rescore (which needs
/// *the* distance pgvector's own operator would return, since tests
/// compare against it directly).
pub(crate) fn exact_distance(
    metric: Metric,
    a: &[f32],
    b: &[f32],
) -> f32 {
    key_to_distance(metric, exact_key(metric, a, b))
}

/// The exact distance in the units of the RaBitQ keys:
/// [`exact_distance`] but squared for L2, so the scan can compare it
/// with a key.
pub(crate) fn exact_key(
    metric: Metric,
    a: &[f32],
    b: &[f32],
) -> f32 {
    match metric {
        Metric::L2 => distance::l2_sq(a, b),
        Metric::Cosine => distance::cosine(a, b),
        Metric::Ip => -distance::dot(a, b),
    }
}

/// [`exact_key`] of `a` and a `halfvec` row read where it lies:
/// `fp16s` holds its native-endian binary16s, two bytes a
/// component, aligned anywhere. The same bits as [`exact_key`] on
/// the `f32`s the FP16s equal, without the copy. `None` where the
/// distance kernel reads no FP16s: the caller converts the row and
/// calls [`exact_key`].
pub(crate) fn exact_key_fp16s(
    metric: Metric,
    a: &[f32],
    fp16s: &[u8],
) -> Option<f32> {
    match metric {
        Metric::L2 => distance::l2_sq_fp16s(a, fp16s),
        Metric::Cosine => distance::cosine_fp16s(a, fp16s),
        Metric::Ip => distance::dot_fp16s(a, fp16s).map(|d| -d),
    }
}

/// [`exact_key`] back to the distance pgvector's operator returns.
pub(crate) fn key_to_distance(
    metric: Metric,
    key: f32,
) -> f32 {
    match metric {
        Metric::L2 => key.sqrt(),
        Metric::Cosine | Metric::Ip => key,
    }
}

/// `v` as the index partitions, encodes and scores it: for cosine
/// scaled to unit length, where it has a direction
/// ([`distance::normalize`]; the exact rescore decides the rest).
pub(crate) fn in_index_space(
    metric: Metric,
    mut v: Vec<f32>,
) -> Vec<f32> {
    if metric == Metric::Cosine {
        distance::normalize(&mut v);
    }

    v
}

/// The position of the first NaN or infinite component of `v`: the
/// native engine encodes and scores finite vectors only (pgvector
/// never stores any other), so a caller raises on `Some`.
pub(crate) fn first_non_finite(v: &[f32]) -> Option<usize> {
    v.iter().position(|x| !x.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_matches_hand_computation() {
        let a = [1.0, 2.0, 3.0];
        let b = [4.0, 6.0, 3.0];
        // sqrt(9 + 16 + 0) = 5
        assert!(
            (exact_distance(Metric::L2, &a, &b) - 5.0).abs() < 1e-6
        );
    }

    #[test]
    fn cosine_distance_zero_for_identical_direction() {
        let a = [1.0, 2.0, 3.0];
        // same direction, different magnitude
        let b = [2.0, 4.0, 6.0];
        assert!(exact_distance(Metric::Cosine, &a, &b).abs() < 1e-5);
    }

    #[test]
    fn cosine_distance_two_for_opposite_direction() {
        let a = [1.0, 0.0];
        let b = [-1.0, 0.0];
        assert!(
            (exact_distance(Metric::Cosine, &a, &b) - 2.0).abs()
                < 1e-6
        );
    }

    #[test]
    fn ip_is_negative_dot() {
        let a = [1.0, 2.0];
        let b = [3.0, 4.0];
        assert!(
            (exact_distance(Metric::Ip, &a, &b) - (-11.0)).abs()
                < 1e-6
        );
    }

    #[test]
    fn only_cosine_vectors_are_scaled() {
        let row = || vec![30.0, 0.0, -40.0];
        let unit = in_index_space(Metric::Cosine, row());
        for (got, want) in unit.iter().zip([0.6f32, 0.0, -0.8]) {
            assert!((got - want).abs() < 1e-6, "{unit:?}");
        }
        for metric in [Metric::L2, Metric::Ip] {
            assert_eq!(in_index_space(metric, row()), row());
        }
    }

    #[test]
    fn non_finite_components_are_found_by_position() {
        assert_eq!(first_non_finite(&[1.0, 2.0, 3.0]), None);
        assert_eq!(first_non_finite(&[1.0, f32::NAN, 3.0]), Some(1));
        assert_eq!(
            first_non_finite(&[f32::INFINITY, f32::NAN]),
            Some(0)
        );
        assert_eq!(
            first_non_finite(&[1.0, f32::NEG_INFINITY]),
            Some(1)
        );
        assert_eq!(first_non_finite(&[]), None);
    }

    fn lcg_vector(
        seed: u64,
        n: usize,
    ) -> Vec<f32> {
        let mut x = seed;

        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 40) as u32) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn oracle(
        metric: Metric,
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        let dot: f64 =
            a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();

        match metric {
            Metric::L2 => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
                .sum::<f64>()
                .sqrt(),
            Metric::Cosine => {
                let na: f64 =
                    a.iter().map(|&x| x as f64 * x as f64).sum();
                let nb: f64 =
                    b.iter().map(|&y| y as f64 * y as f64).sum();
                1.0 - dot / (na.sqrt() * nb.sqrt())
            }
            Metric::Ip => -dot,
        }
    }

    #[test]
    fn exact_distance_matches_the_f64_oracle_for_every_metric() {
        for (i, &dim) in
            [3usize, 64, 128, 768, 1536].iter().enumerate()
        {
            let a = lcg_vector(11 + i as u64, dim);
            let b = lcg_vector(97 + i as u64, dim);
            for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
                let got = exact_distance(metric, &a, &b) as f64;
                let want = oracle(metric, &a, &b);
                let scale = want.abs().max(1.0);
                assert!(
                    (got - want).abs() <= 1e-5 * scale,
                    "{metric:?} dim {dim}: got {got}, want {want}"
                );
            }
        }
    }

    /// A `halfvec` row's key is the key of the `f32`s its FP16s
    /// equal, for every metric (inner product's sign too), at a
    /// length that leaves every kernel a tail.
    #[test]
    fn exact_key_fp16s_is_exact_key_of_the_fp16s_values() {
        // Values an FP16 holds, and their binary16 bits.
        const FP16S: [(f32, u16); 7] = [
            (0.5, 0x3800),
            (-1.5, 0xbe00),
            (2.0, 0x4000),
            (1.0, 0x3c00),
            (-0.25, 0xb400),
            (0.0, 0x0000),
            (0.75, 0x3a00),
        ];
        let dim = 45;
        let a = lcg_vector(21, dim);
        let row = (0..dim).map(|i| FP16S[i % FP16S.len()]);
        let b: Vec<f32> = row.clone().map(|(x, _)| x).collect();
        let fp16s: Vec<u8> =
            row.flat_map(|(_, h)| h.to_ne_bytes()).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let want = exact_key(metric, &a, &b);
            match exact_key_fp16s(metric, &a, &fp16s) {
                Some(got) => assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "{metric:?}: {got}, want {want}"
                ),
                // A CPU whose kernel reads no FP16s: none on CI.
                None => assert!(
                    std::env::var_os("CI").is_none(),
                    "{metric:?}: no FP16s path on CI"
                ),
            }
        }
    }

    #[test]
    fn l2_norm_matches_the_oracle() {
        for dim in [1usize, 17, 768, 2000] {
            let a = lcg_vector(5, dim);
            let want = a
                .iter()
                .map(|&x| x as f64 * x as f64)
                .sum::<f64>()
                .sqrt();
            assert!(
                (l2_norm(&a) as f64 - want).abs() <= 1e-5 * want,
                "dim {dim}"
            );
        }
    }

    #[test]
    fn only_a_cosine_index_leaves_a_zero_vector_out() {
        let mut v = vec![0.0; 40];
        assert!(!Metric::Cosine.indexes(&v));
        assert!(Metric::L2.indexes(&v) && Metric::Ip.indexes(&v));
        // Its square vanishes, and with it the distance.
        v[39] = 1e-30;
        assert!(!Metric::Cosine.indexes(&v));
        v[39] = -1e-3;
        assert!(Metric::Cosine.indexes(&v));
    }

    #[test]
    fn cosine_of_a_zero_vector_is_one_not_nan() {
        let v = lcg_vector(3, 40);
        assert_eq!(
            exact_distance(Metric::Cosine, &[0.0; 40], &v),
            1.0
        );
        assert_eq!(
            exact_distance(Metric::Cosine, &v, &[0.0; 40]),
            1.0
        );
    }

    #[test]
    fn metric_u8_round_trips() {
        for m in [Metric::L2, Metric::Cosine, Metric::Ip] {
            assert_eq!(Metric::try_from_u8(m.as_u8()), Some(m));
        }
        assert_eq!(Metric::try_from_u8(3), None);
    }
}
