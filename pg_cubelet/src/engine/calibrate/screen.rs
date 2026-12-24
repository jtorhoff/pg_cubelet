//! The exact pass's filter: a lower bound of every pair's distance
//! from tiled dot products ([`distance::dot_rows`]), so that only
//! the pairs that may be a query and a neighbour are ranked by
//! [`exact_distance`](super::exact_distance), whose value alone
//! decides.

#![forbid(unsafe_code)]

use super::Query;
use crate::engine::{distance, metric::Metric};

/// Squared norms a cosine is bounded for: outside, a product may
/// have underflowed, or that of two norms overflow.
const COSINE_SQUARES: std::ops::RangeInclusive<f32> = 1e-30..=1e30;

/// The queries, with what a bound needs of each.
pub(super) struct Screen<'a> {
    metric: Metric,
    vectors: Vec<&'a [f32]>,
    terms: Vec<Terms>,
    /// Twice a key's error per unit of its scale: once for the key,
    /// once for the exact distance it is held against.
    slack: f32,
}

#[derive(Clone, Copy)]
struct Terms {
    /// `|v|^2`.
    square: f32,
    /// `|v|`, raised so that a scale made of it covers what squares
    /// and products lose to underflow.
    norm: f32,
    /// `1 / |v|`, NaN outside [`COSINE_SQUARES`].
    inverse: f32,
}

impl Terms {
    fn of(v: &[f32]) -> Terms {
        let square = distance::dot(v, v);

        Terms {
            square,
            norm: (square + f32::MIN_POSITIVE).sqrt(),
            inverse: if COSINE_SQUARES.contains(&square) {
                1.0 / square.sqrt()
            } else {
                f32::NAN
            },
        }
    }
}

impl<'a> Screen<'a> {
    pub(super) fn new(
        metric: Metric,
        queries: &[Query<'a>],
    ) -> Screen<'a> {
        let vectors: Vec<&[f32]> =
            queries.iter().map(|q| q.vector).collect();
        let dim = vectors.first().map_or(0, |v| v.len());

        Screen {
            metric,
            terms: vectors.iter().map(|v| Terms::of(v)).collect(),
            vectors,
            slack: 2.0 * distance::key_error_per_scale(dim),
        }
    }

    /// `dist` in the units of [`Self::bounds`].
    pub(super) fn key(
        &self,
        dist: f32,
    ) -> f32 {
        match self.metric {
            Metric::L2 => dist * dist,
            Metric::Cosine | Metric::Ip => dist,
        }
    }

    /// Each row's bounds, one a query, to `each` with the row's
    /// place: where a bound is above [`Self::key`] of some distance,
    /// so is the row's exact distance. A bound that rounding or
    /// overflow leaves unknown is NaN or minus infinity, above
    /// nothing.
    pub(super) fn bounds(
        &self,
        rows: &[&[f32]],
        mut each: impl FnMut(usize, &[f32]),
    ) {
        let dot = |_, dot| dot;
        distance::dot_rows(rows, &self.vectors, dot, |at, dots| {
            let x = Terms::of(rows[at]);
            for (dot, q) in dots.iter_mut().zip(&self.terms) {
                *dot = match self.metric {
                    Metric::L2 => {
                        let scale = (q.norm + x.norm).powi(2);
                        (q.square + x.square - 2.0 * *dot)
                            - self.slack * scale
                    }
                    Metric::Cosine => {
                        1.0 - *dot * q.inverse * x.inverse
                            - self.slack
                    }
                    Metric::Ip => {
                        -*dot - self.slack * (q.norm * x.norm)
                    }
                };
                // Sums in another order may have stayed finite.
                if *dot == f32::INFINITY {
                    *dot = f32::NAN;
                }
            }
            each(at, dots);
        });
    }
}
