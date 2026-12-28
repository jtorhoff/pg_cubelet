//! `amgettuple`: the IVF probe scan and the two-mode filtered scan.
//! Each path computes its whole batch on
//! the first call and streams a sorted `Vec`; under
//! `cubelet.iterative_scan` a mode-H scan computes further batches on
//! demand ("Iterative scan").
//!
//! ## Exact rescore in the AM, not `xs_recheckorderby`
//!
//! The executor's reorder queue needs every returned order-by value
//! to be a lower bound of the true distance. The RaBitQ estimate
//! (`rabitq::estimate_bits`) is unbiased with an error bound, so it
//! can land on either side: passing it as `xs_orderbyvals` could
//! return rows out of order. The candidate pool is rescored with
//! exact distances before anything is returned, and the result is
//! served with `xs_recheckorderby = false`, as pgvector's AMs do.
//!
//! ## A batch never grows
//!
//! `amgettuple` cannot see the `LIMIT`, and a returned row cannot be
//! taken back. Probing more lists or rescoring deeper mid-batch could
//! find a closer row after a farther one was returned, so a batch
//! fixes its candidate pool first: `nprobe` lists, every record
//! scored by its estimate, the best `pool` rescored from the heap,
//! sorted, streamed. Under `iterative_scan = off` a `LIMIT` above the
//! pool gets fewer rows, never wrongly ordered ones, like `ivfflat`
//! with too few `probes`.
//! [`ASSUMED_TOP_K`](super::options::ASSUMED_TOP_K) stands in for
//! the unknown `LIMIT`.
//!
//! ## Which lists come first
//!
//! An unfiltered `off` scan and `auto`'s first batch take the lists
//! of the nearest groups first (`engine::cache`'s
//! `Ranking::ByGroups`): fewer centroids to compare, and calibration
//! counts what that misses. Every other scan ranks them all.
//!
//! ## Early stop (`cubelet.scan_prune`)
//!
//! The pool is a cap. The first batch of `auto` rescores candidates
//! in estimate order, 32 at a time, and stops when no unseen
//! candidate's lower bound (estimate + 2 x err; the estimator's
//! 1.9-sigma bound loses true neighbours) is below the k-th best
//! exact key, k = max(10, pool / 10); it fills at least `min(pool,
//! ASSUMED_TOP_K)` rows. Only that batch stops early
//! ([`plan::early_stop`]): a later batch returned short would hand
//! its left-out candidates over after farther rows.
//! [`super::blockscan`] has the loop.
//!
//! ## Iterative scan (`cubelet.iterative_scan`)
//!
//! A residual `WHERE` or a `LIMIT` above the pool leaves the executor
//! asking for more after the first batch.
//!
//! `auto` serves `off`'s first batch (calibrated lists, early stop)
//! and keeps the query, the pushed key and which candidates it
//! fetched.
//! If the executor asks for more, its `Restart` starts a
//! `relaxed_order` scan from the nearest lists, leaving out those
//! candidates. The batch kept only its best `pool`, so the lists are
//! probed again. A batch that probed and fetched everything starts
//! none.
//!
//! `relaxed_order`/`strict_order`: `IvfCont` keeps the ranked
//! lists and the estimate-ranked candidates of the lists probed so
//! far. Each drained batch rescores the next pool-sized slice
//! (deepen: a residual runs after the pool cut, so its rows can sit
//! below it), and only when none are left probes the next `nprobe`
//! lists (widen; lists are disjoint). The first batch is `off`'s
//! where both probe the same lists: past 64 groups `off` ranks them
//! by groups, these modes every one ([`plan::batch`]).
//!
//! Order holds per batch only (`relaxed_order`); `strict_order` drops
//! rows closer than the last one returned (an exact version needs
//! per-list distance bounds, a format change).
//! `cubelet.max_scan_tuples` caps rescored rows after the first
//! batch; hitting it, or running out, ends the scan quietly
//! (`cubelet.last_scan_stats()` says which). Mode L returns every
//! qualifying row and ignores this.
//!
//! ## Filtered scans
//!
//! With an equality key on the filter column ([`filter`]), a
//! clustered index picks by estimated selectivity (the
//! [`super::stats`] sketch) against `cubelet.mode_l_threshold`, or
//! `cubelet.force_scan_mode`:
//!
//! - **Mode L** (selective): walk every list page for records whose
//!   stored filter value matches, rescore all of them. Recall 1.0:
//!   the candidates are the qualifying rows. It reads every code page
//!   but only matching heap rows.
//! - **Mode H**: the IVF probe, testing each record's filter value
//!   before scoring it.
//!
//! Text filters store a 64-bit hash (`filter::fnv1a64`), so a match
//! only nominates a row: those scans set `xs_recheck` and the
//! executor drops collisions. A NULL filter value never matches. The
//! mode run is logged at DEBUG1 and reported by
//! `cubelet.last_scan_mode()`.
//!
//! Scans without a filter key never read the filter arrays.
//!
//! ## Flat indexes
//!
//! Every scan of a flat index (`MetaPage::is_flat`: one list at a
//! zero centroid, `build`'s module docs) is mode L's, key or not:
//! exact at any size. Codes against no centroid of the data's rank
//! nothing where the data is far from the origin (recall@10 0.08 at
//! 8,000 rows). Once VACUUM has split the list (`engine::split`), the
//! halves' centroids are the data's, and the index is probed as any
//! other.

mod directory;
mod exact;
mod filter;
mod ivf;
mod last_scan;
pub(crate) mod plan;

pub(crate) use self::{
    directory::{cached_directory, cached_rotation},
    ivf::nearest,
    last_scan::{last_scan_mode_name, last_scan_stats},
};
#[cfg(feature = "pg_test")]
pub(crate) use self::directory::{
    TEST_DIRECTORY_READ, TEST_PATIENCE,
    test_corrupt_directory_n_entries,
};

use pgrx::prelude::*;

use crate::engine::{
    buffer::Index,
    cpu_paths,
    filter::{FilterKind, kind_for_subtype},
    heap::Heap,
    metapage::{self, MetaPage},
};

use self::exact::mode_l_scan;
use self::filter::{FilterState, extract_filter};
use self::ivf::{More, ivf_first_batch};
use self::last_scan::{
    ScanPath, record_scan_batch, record_scan_mode, reset_scan_stats,
};
use self::plan::ScanMode;

pub(crate) fn scan_prune() -> bool {
    crate::gucs::SCAN_PRUNE.get()
}

pub(crate) fn iterative_scan() -> crate::gucs::IterativeScan {
    crate::gucs::ITERATIVE_SCAN.get()
}

/// `cubelet.max_scan_tuples`, always >= 1.
pub(crate) fn max_scan_tuples() -> u64 {
    crate::gucs::MAX_SCAN_TUPLES.get() as u64
}

pub(crate) struct ScanState {
    /// `(heap TID, exact distance)` ascending: the whole answer, or
    /// an iterative scan's latest batch. Computed by each rescan's
    /// first `amgettuple`.
    results: Option<Vec<(pg_sys::ItemPointerData, f32)>>,
    cursor: usize,
    /// True exactly for text-hash filters.
    recheck: bool,
    /// An iterative mode-H scan's continuation, or what `auto`
    /// needs to go on as `relaxed_order`; `None` under `off`, on the
    /// complete paths and once over.
    more: Option<More>,
}

impl ScanState {
    pub(crate) fn new() -> Self {
        ScanState {
            results: None,
            cursor: 0,
            recheck: false,
            more: None,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = ScanState::new();
    }

    /// Whether the next call computes the scan's first batch.
    pub(crate) fn starts(&self) -> bool {
        self.results.is_none()
    }

    /// Whether the executor must recheck returned rows: a text-hash
    /// match is a candidate, not a proof.
    pub(crate) fn recheck(&self) -> bool {
        self.recheck
    }
}

/// The scan descriptor `amgettuple` gets, as safe views.
pub(crate) struct Scan<'a> {
    index: Index<'a>,
    heap: Heap<'a>,
    keys: &'a [pg_sys::ScanKeyData],
    order_by: &'a pg_sys::ScanKeyData,
}

/// The filter column's attribute number in the index, after the
/// vector.
const FILTER_ATTNO: pg_sys::AttrNumber = 2;
/// The filter opclasses' one strategy, equality (`opclass.rs`'s
/// `OPERATOR 1`).
const EQUALITY_STRATEGY: pg_sys::StrategyNumber = 1;

impl<'a> Scan<'a> {
    /// # Safety
    /// `scan` is the descriptor Postgres handed `amgettuple`, with
    /// the one ORDER BY key `ambeginscan` requires, valid for `'a`.
    pub(crate) unsafe fn from_raw(
        scan: pg_sys::IndexScanDesc
    ) -> Self {
        // SAFETY: the caller's.
        unsafe {
            let nkeys = (*scan).numberOfKeys as usize;
            Scan {
                index: Index::from_raw((*scan).indexRelation),
                heap: Heap::from_raw(
                    (*scan).heapRelation,
                    (*(*scan).indexRelation).rd_id,
                    (*scan).xs_snapshot,
                ),
                keys: if nkeys == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts((*scan).keyData, nkeys)
                },
                order_by: &*(*scan).orderByData,
            }
        }
    }

    /// The filter keys' values in the index's stored form, `None` for
    /// `= NULL` ([`filter::extract_filter`] combines them). The AM
    /// advertises only equality on its filter column, so any other
    /// key breaks the planner contract.
    fn filter_keys(
        &self,
        meta: &MetaPage,
    ) -> Vec<Option<i64>> {
        if !self.keys.is_empty() && !meta.has_filter() {
            // internal
            error!(
                "pg_cubelet: scan keys supplied for a pg_cubelet \
                 index with no filter column — should be unreachable"
            );
        }

        self.keys
            .iter()
            .map(|key| {
                if key.sk_attno != FILTER_ATTNO
                    || key.sk_strategy != EQUALITY_STRATEGY
                {
                    // internal
                    error!(
                        "pg_cubelet: unexpected scan key (attno {}, \
                         strategy {}) — the pg_cubelet access method \
                         only supports equality on its filter column",
                        key.sk_attno, key.sk_strategy
                    );
                }
                if key.sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
                    return None;
                }
                let kind = kind_for_subtype(
                    key.sk_subtype,
                    meta.filter_kind,
                );
                // SAFETY: a key's argument is of its subtype, which
                // `kind_for_subtype` mapped (the opfamily's
                // operators).
                Some(unsafe { kind.datum_to_value(key.sk_argument) })
            })
            .collect()
    }

    /// The query vector, `None` for NULL (which matches nothing).
    fn query(&self) -> Option<Vec<f32>> {
        (self.order_by.sk_flags & pg_sys::SK_ISNULL as i32 == 0).then(
            || {
                let half =
                    crate::vector::indexes_halfvec(self.index.oid());
                // SAFETY: the opclass's ordering operator takes the
                // index's column type, `half` says which.
                unsafe {
                    crate::vector::parse(
                        self.order_by.sk_argument,
                        half,
                    )
                }
                .unwrap_or_else(|malformed| {
                    let ty = if half {
                        "halfvec"
                    } else {
                        "vector"
                    };
                    malformed.raise(
                        "the query vector",
                        format!(
                            "pass the query as a {ty}, e.g. \
                             '[1,2,3]'::{ty}"
                        ),
                    )
                })
            },
        )
    }
}

/// The `amgettuple` body (module docs): the next heap TID, `None`
/// when the scan is over.
pub(crate) fn amgettuple(
    scan: &Scan<'_>,
    state: &mut ScanState,
) -> Option<pg_sys::ItemPointerData> {
    if state.results.is_none() {
        state.more = None;
        reset_scan_stats();
        let results = match scan.query() {
            // A NULL query vector matches nothing.
            None => Vec::new(),
            Some(query) => {
                // Every scan path uses the distance kernel (mode L
                // through `heap`'s `exact_key`), not only IVF's.
                cpu_paths::report_rejected_paths();
                let (index, heap) = (scan.index, scan.heap);
                let meta = metapage::read(index);
                // The scan paths index per-record data by `meta.dim`
                // unchecked (the kernels' length asserts are
                // debug-only), so a query of another dimension must
                // fail here; pgvector's operators raise the same
                // message.
                if query.len() != meta.dim as usize {
                    crate::errors::bad_data(format!(
                        "pg_cubelet: different vector dimensions {} \
                         and {}",
                        meta.dim,
                        query.len()
                    ))
                    .hint(format!(
                        "pass a query vector of {} elements",
                        meta.dim
                    ))
                    .raise();
                }
                let filter = extract_filter(
                    &scan.filter_keys(&meta),
                    meta.filter_kind == FilterKind::Text,
                );
                state.recheck = matches!(
                    filter,
                    FilterState::Match(p) if p.recheck
                );

                match &filter {
                    FilterState::None if meta.is_flat() => {
                        record_scan_mode(ScanPath::L);
                        let rows = mode_l_scan(
                            index, heap, &meta, &query, None,
                        );
                        record_scan_batch(rows.len() as u64);
                        rows
                    }
                    FilterState::None => {
                        record_scan_mode(ScanPath::H);
                        let (rows, more) = ivf_first_batch(
                            index, heap, &meta, query, None,
                        );
                        state.more = more;
                        rows
                    }
                    FilterState::MatchNothing => {
                        // Nothing can match; recorded as L, the exact
                        // mode.
                        record_scan_mode(ScanPath::L);
                        Vec::new()
                    }
                    FilterState::Match(pred) => {
                        let planned = plan::filtered_mode(
                            index,
                            &meta,
                            pred.point(),
                        );
                        planned.log(&meta);
                        match planned.mode {
                            ScanMode::L => {
                                record_scan_mode(ScanPath::L);
                                let rows = mode_l_scan(
                                    index,
                                    heap,
                                    &meta,
                                    &query,
                                    Some(pred),
                                );
                                record_scan_batch(rows.len() as u64);
                                rows
                            }
                            ScanMode::H => {
                                record_scan_mode(ScanPath::H);
                                let pred = Some(*pred);
                                let (rows, more) = ivf_first_batch(
                                    index, heap, &meta, query, pred,
                                );
                                state.more = more;
                                rows
                            }
                        }
                    }
                }
            }
        };
        state.results = Some(results);
        state.cursor = 0;
    }

    loop {
        let results =
            state.results.as_ref().expect("just populated above");
        if state.cursor < results.len() {
            let (tid, _dist) = results[state.cursor];
            state.cursor += 1;

            return Some(tid);
        }
        // The executor wants more: an iterative scan goes on (a batch
        // may be empty), anything else is over.
        let batch = next_iterative_batch(scan, state)?;
        state.results = Some(batch);
        state.cursor = 0;
    }
}

/// The next iterative batch, `None` when over (everything rescored
/// and probed, or `cubelet.max_scan_tuples` reached). An `auto`
/// scan's first call starts its `relaxed_order` continuation.
fn next_iterative_batch(
    scan: &Scan<'_>,
    state: &mut ScanState,
) -> Option<Vec<(pg_sys::ItemPointerData, f32)>> {
    let (batch, more) =
        state.more.take()?.next(scan.index, scan.heap)?;
    state.more = Some(more);

    Some(batch)
}
