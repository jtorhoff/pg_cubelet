//! A query's RaBitQ estimator state, shared by the scan, the build's
//! calibration and the tests: no Postgres state, so calibration
//! runs it on worker threads.

#![forbid(unsafe_code)]

use super::{
    blockscan::Scoring,
    kernel::Kernel,
    metric::{Metric, normalise_into},
    rabitq::{self, QueryPrep},
    rotation::Rotation,
};

/// The estimator's per-scan state: the query as the metric scores it,
/// its rotation, the kernel and one reusable [`QueryPrep`]. Built
/// once per scan; [`prepare`](Self::prepare) refills the prep for
/// each probed list. Owned (nothing points into the relcache), so an
/// iterative scan can keep it between `amgettuple` calls.
pub(crate) struct Scorer {
    metric: Metric,
    seed: u64,
    kernel: Kernel,
    /// `q`, or `q / |q|` for cosine (the unit vector the codes are
    /// scored against).
    q: Vec<f32>,
    /// `P^T q`, once per scan.
    ptq: Vec<f32>,
    prep: QueryPrep,
}

impl Scorer {
    /// The estimator state for a finite `query` against an index of
    /// this `metric` and `seed`, whose `rotation` the caller
    /// built once. It reads no Postgres state, so the build's
    /// calibration scores its sample queries with it on worker
    /// threads: the same arithmetic as a scan's.
    pub(crate) fn build(
        metric: Metric,
        seed: u64,
        kernel: Kernel,
        rotation: &Rotation,
        query: &[f32],
    ) -> Scorer {
        let q = if metric == Metric::Cosine {
            let mut unit = Vec::new();
            normalise_into(query, &mut unit);
            unit
        } else {
            query.to_vec()
        };
        let ptq = rotation.apply(&q);

        Scorer {
            metric,
            seed,
            kernel,
            q,
            ptq,
            prep: QueryPrep::new(rotation.padded()),
        }
    }

    /// Fills the prep for list number `list`, whose centroid is `c`
    /// (rotated: `ptc`): the form with the smaller error scale
    /// for IP and cosine, the centred one for L2.
    pub(crate) fn prepare(
        &mut self,
        list: u32,
        c: &[f32],
        ptc: &[f32],
    ) {
        rabitq::prepare_query_into(
            &mut self.prep,
            self.metric,
            &self.q,
            &self.ptq,
            c,
            ptc,
            self.seed,
            list,
        );
    }

    /// With the planes [`key`](Self::key) reads; a scan scores by
    /// the tables alone. Before the first
    /// [`prepare`](Self::prepare): the prep starts over.
    #[cfg(feature = "pg_test")]
    pub(crate) fn with_planes(mut self) -> Scorer {
        self.prep = QueryPrep::with_planes(self.ptq.len());

        self
    }

    /// How a page's blocks are scored against the list last
    /// [`prepare`](Self::prepare)d; `with_lo` computes the
    /// pruning bound too.
    pub(crate) fn scoring(
        &self,
        with_lo: bool,
    ) -> Scoring<'_> {
        Scoring {
            kernel: self.kernel,
            prep: &self.prep,
            metric: self.metric,
            dp: self.ptq.len(),
            with_lo,
        }
    }

    /// The key (estimated distance, ascending is better) of one
    /// stored record, against the list
    /// last [`prepare`](Self::prepare)d: `code` is its `D / 64`
    /// words, `dot`, `rnorm` and `rc` its stored scalars. What a
    /// scan's block scoring gives the record, here from the planes:
    /// the scorer must be made [`with_planes`](Self::with_planes).
    #[cfg(feature = "pg_test")]
    #[inline]
    pub(crate) fn key(
        &self,
        code: &[u64],
        dot: f32,
        rnorm: f32,
        rc: f32,
    ) -> f32 {
        let (est, _err) =
            rabitq::estimate_bits(self.kernel, &self.prep, code, dot);

        rabitq::key_from_parts(
            self.metric,
            &self.prep,
            rnorm,
            rc,
            est,
        )
    }
}
