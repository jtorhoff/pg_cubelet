//! `amcostestimate`'s model, in the planner's own cost units so it
//! compares against its seqscan estimate.
//!
//! ## The scan
//! Shaped on the measured cost structure (the code pass cheap, the
//! heap rescore dominant):
//! - Directory and probed list pages: `seq_page_cost` each, sized
//!   with `pages`'s layout math: the directory entries the scan
//!   compares, the list pages of the lists it probes.
//! - Code pass: `probed_tuples * cpu_operator_cost *`
//!   [`CODE_OP_FACTOR`].
//! - Exact rescore: `pool` random heap fetches (the index's pool; the
//!   fallback pool behind a pushed key, at most its estimated
//!   matches), priced via Mackert–Lohman (`index_pages_fetched`, as
//!   `genericcostestimate` does) times `random_page_cost`, times
//!   [`TOAST_FETCH_PAGES`] when the vector is stored out of line
//!   (less what a seqscan detoasts too, below).
//! - Per-candidate CPU: `pool × (cpu_operator_cost +
//!   cpu_tuple_cost)`.
//!
//! ## Out-of-line vectors
//! The planner prices a seqscan on the heap's own pages: the detoast
//! of every row its sort reads is free. An AM cannot raise that
//! estimate, so the index's own is lowered, which keeps the
//! comparison between the two:
//! - The detoasts both make are left out of it
//!   ([`shared_detoasts`]).
//! - For those the seqscan makes beyond the pool it is scaled by the
//!   share of the seqscan's work the planner prices
//!   ([`seqscan_priced_share`]); a scan that rescores every row the
//!   seqscan would detoast (mode L) is not scaled.
//!
//! Insert cost is not part of `amcostestimate`; see `engine::insert`.

#![forbid(unsafe_code)]

use super::{
    cache::Ranking,
    groups,
    metapage::{Format, MetaPage},
    pages::{self, Geometry},
    scan::plan::{Batch, For, PlannedFilter, ScanMode, batch},
};

/// Fraction of one `cpu_operator_cost` a single code estimate costs
/// relative to a full-precision distance eval — cheap (the heap
/// rescore dominates), priced > 0 so probing more of a huge index
/// still registers as work.
const CODE_OP_FACTOR: f64 = 0.25;

/// Heap pages per rescore candidate when the vector column is TOASTed
/// (typstorage = EXTERNAL, datum > ~2KB — dims above ~500):
/// toast-index lookup + ~2 chunk pages. Inline vectors
/// cost 1.0 (the tuple's own heap page).
const TOAST_FETCH_PAGES: f64 = 3.0;

/// Postgres's `TOAST_TUPLE_THRESHOLD` is ~2KB: a `vector(d)` datum
/// (`8 + 4d` bytes) past 500 dimensions, a `halfvec(d)` (`8 + 2d`)
/// past 1,000. A wider datum's rescore fetch pays the TOAST path.
pub(crate) const TOASTED_DATUM_BYTES: usize = datum_bytes(500, 4);

/// A `vector(dim)` or `halfvec(dim)` datum's bytes: a varlena
/// header, the dimension and the components.
pub(crate) const fn datum_bytes(
    dim: usize,
    component_bytes: usize,
) -> usize {
    8 + component_bytes * dim
}

/// The planner cost GUCs, captured once so the math is pure and
/// testable without a backend.
pub(crate) struct PlannerCosts {
    pub(crate) seq_page: f64,
    pub(crate) random_page: f64,
    pub(crate) cpu_tuple: f64,
    pub(crate) cpu_index_tuple: f64,
    pub(crate) cpu_operator: f64,
}

/// Everything the cost math needs, resolved by `am::amcostestimate`.
pub(crate) struct CostInputs {
    /// Planner's row estimate for the heap (falls back to the
    /// metapage's `total_vectors` when the planner has none).
    pub(crate) rows: f64,
    /// The share of the rows, 0 to 1, that pass the path's quals
    /// ([`qualifying_fraction`]): what a seqscan detoasts for its
    /// sort. Not [`Plan::selectivity`], the pushed key's alone.
    pub(crate) qualifying_fraction: f64,
    /// The share of the rows whose vector is NULL
    /// (`pg_statistic.stanullfrac`, 0 before an ANALYZE): they have
    /// nothing in TOAST.
    pub(crate) null_fraction: f64,
    /// Heap relation size in pages (planner's `RelOptInfo.pages`).
    pub(crate) heap_pages: f64,
    pub(crate) dim: u32,
    /// Bytes per component of the indexed column: 4 for `vector`, 2
    /// for `halfvec`.
    pub(crate) component_bytes: u32,
    /// The width of a stored code in bits (`D`).
    pub(crate) code_bits: u32,
    /// The index has a filter column: its list records carry the
    /// value and a NULL flag.
    pub(crate) has_filter: bool,
    pub(crate) n_lists: u32,
    /// The groups the lists are in, and of how many the scan ranks
    /// the lists.
    pub(crate) n_groups: u32,
    pub(crate) ranked_groups: u32,
    pub(crate) nprobe: u32,
    /// The share of the rows, 0 to 1, that match the pushed key, 1
    /// without one: the rescored rows are drawn from these. The
    /// planner's estimate, as [`Self::qualifying_fraction`] is; not
    /// [`Plan::selectivity`], the sketch's.
    pub(crate) key_fraction: f64,
    /// Rows the scan rescores (`scan::plan::batch`).
    pub(crate) pool: u32,
    /// Mackert–Lohman estimate for `pool` heap fetches, computed by
    /// the caller (it needs the `PlannerInfo`).
    pub(crate) rescore_pages_fetched: f64,
    /// Usable bytes per index page
    /// (`metapage::usable_page_bytes()`).
    pub(crate) usable_page_bytes: f64,
    /// The index's format, which lays its list pages out.
    pub(crate) format: Format,
}

/// The exact-rescore pool the scan will build, capped by the row
/// count: the pool can't exceed the data.
pub(crate) fn rescore_pool(
    pool: u32,
    rows: f64,
) -> f64 {
    f64::from(pool).min(rows.max(0.0))
}

/// Records on one list page: the layout's own capacity, not a
/// bytes-per-record quotient (which overstates it).
fn records_per_page(inputs: &CostInputs) -> f64 {
    let code_bytes = inputs.code_bits as usize / 8;
    let usable = inputs.usable_page_bytes as usize;

    Geometry::within(
        inputs.format,
        code_bytes,
        inputs.has_filter,
        usable,
    )
    .capacity
    .max(1) as f64
}

/// The indexed column's [`datum_bytes`].
fn column_datum_bytes(inputs: &CostInputs) -> usize {
    datum_bytes(inputs.dim as usize, inputs.component_bytes as usize)
}

/// What the planner charges a seqscan of the heap: its pages, and a
/// tuple and a distance a row.
fn seqscan_cost(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> f64 {
    inputs.heap_pages * costs.seq_page
        + inputs.rows * (costs.cpu_operator + costs.cpu_tuple)
}

/// Rows with a vector.
fn vectors(inputs: &CostInputs) -> f64 {
    inputs.rows * (1.0 - inputs.null_fraction).clamp(0.0, 1.0)
}

/// The vectors' pages beyond the heap's own: TOAST pages, none when
/// the vectors are inline or `STORAGE PLAIN` keeps them in the heap.
fn toast_pages(inputs: &CostInputs) -> f64 {
    let datum_bytes = column_datum_bytes(inputs);
    if datum_bytes <= TOASTED_DATUM_BYTES {
        return 0.0;
    }
    let datum_pages = vectors(inputs) * datum_bytes as f64
        / inputs.usable_page_bytes;

    (datum_pages - inputs.heap_pages).max(0.0)
}

/// What the rescore's TOAST fetches cost, beside its heap fetches.
fn rescore_detoasts(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> f64 {
    if column_datum_bytes(inputs) <= TOASTED_DATUM_BYTES {
        return 0.0;
    }

    inputs.rescore_pages_fetched
        * (TOAST_FETCH_PAGES - 1.0)
        * costs.random_page
}

/// The part of [`rescore_detoasts`] that the seqscan makes as well,
/// for which the planner charges it nothing: the rescored rows that
/// pass all the quals. Those match the pushed key already, so
/// without a residual qual it is all of them.
///
/// None for a scan that rescores the whole table (a flat index): it
/// does the seqscan's work and reads its lists too, and would win by
/// the sort, which the planner prices above the seqscan and
/// [`own_work`] leaves out.
fn shared_detoasts(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> f64 {
    let whole_table = f64::from(inputs.pool) >= inputs.rows;
    if whole_table || toast_pages(inputs) <= 0.0 {
        return 0.0;
    }
    let shared = if inputs.key_fraction > 0.0 {
        (inputs.qualifying_fraction / inputs.key_fraction)
            .clamp(0.0, 1.0)
    } else {
        1.0
    };

    rescore_detoasts(inputs, costs) * shared
}

/// The share of a seqscan's work that the planner prices: 1 unless
/// the vectors are stored out of line. The seqscan reads their
/// [`toast_pages`] for every qualifying row and the planner counts
/// none, `seq_page_cost` each here. The rescore detoasts its pool
/// too, so only the seqscan's fetches beyond the pool count: the
/// whole pool, though behind a residual qual only some of it is
/// shared ([`shared_detoasts`]). That leans to the seqscan where the
/// index may need batches past the first, which nothing prices.
///
/// `index × share < seqscan_cost` exactly when `index < seqscan_cost
/// + unpriced`. The planner's sort above the seqscan is in neither,
/// which leans to the index by `unpriced × sort / seqscan_cost`.
fn seqscan_priced_share(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> f64 {
    let vectors = vectors(inputs);
    let beyond_pool = (vectors * inputs.qualifying_fraction
        - rescore_pool(inputs.pool, inputs.rows))
    .max(0.0);
    let unpriced = toast_pages(inputs) * beyond_pool
        / vectors.max(1.0)
        * costs.seq_page;
    if unpriced <= 0.0 {
        return 1.0;
    }
    let priced = seqscan_cost(inputs, costs);

    priced / (priced + unpriced)
}

/// `(startup_cost, total_cost, index_pages)` for a scan (module
/// docs).
pub(crate) fn estimate(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> (f64, f64, f64) {
    let (startup, total, pages) = own_work(inputs, costs);
    let shared = shared_detoasts(inputs, costs);
    let share = seqscan_priced_share(inputs, costs);

    ((startup - shared) * share, (total - shared) * share, pages)
}

/// [`estimate`] of all the scan does, before the seqscan's unpriced
/// detoasts lower it.
fn own_work(
    inputs: &CostInputs,
    costs: &PlannerCosts,
) -> (f64, f64, f64) {
    let n_lists = inputs.n_lists.max(1) as f64;
    let probe_frac = (inputs.nprobe as f64 / n_lists).clamp(0.0, 1.0);
    let probed_tuples = inputs.rows * probe_frac;

    let dir_pages = ranked_dir_pages(inputs);

    let probed_list_pages =
        (probed_tuples / records_per_page(inputs)).ceil();

    let pool = rescore_pool(inputs.pool, inputs.rows);

    let startup = dir_pages * costs.seq_page
        + probed_list_pages * costs.seq_page
        + probed_tuples * costs.cpu_operator * CODE_OP_FACTOR
        + inputs.rescore_pages_fetched * costs.random_page
        + rescore_detoasts(inputs, costs)
        + pool * (costs.cpu_operator + costs.cpu_tuple);
    let total = startup + pool * costs.cpu_index_tuple;

    (startup, total, dir_pages + probed_list_pages)
}

/// The pages of the directory whose centroids a scan compares, of
/// groups all alike: those of the groups it ranks the lists of, and
/// the centers', if it compares them.
fn ranked_dir_pages(inputs: &CostInputs) -> f64 {
    let pages_of = |entries: u32| {
        pages::dir_page_count_within(
            entries as usize,
            inputs.dim as usize,
            inputs.usable_page_bytes as usize,
        ) as f64
    };
    let n_groups = inputs.n_groups.max(1);
    let list_pages = f64::from(inputs.ranked_groups)
        * pages_of(inputs.n_lists.div_ceil(n_groups));

    if inputs.ranked_groups < n_groups {
        pages_of(n_groups) + list_pages
    } else {
        list_pages
    }
}

/// What a scan of a path will do, as far as pricing goes.
#[derive(Debug, PartialEq)]
pub(crate) struct Plan {
    /// The planner's row estimate, or the metapage's count.
    pub(crate) rows: f64,
    /// Rows the scan rescores (`pool`, or every match in mode L).
    pub(crate) pool: u32,
    pub(crate) nprobe: u32,
    /// The groups whose lists it ranks.
    pub(crate) ranked_groups: u32,
    /// The fraction of rows the path returns: the sketch's estimate
    /// for a planned key, else 1.
    pub(crate) selectivity: f64,
}

/// The [`Plan`] for a path on `meta`. `planned` is what a pushed key
/// gets ([`super::scan::plan::filtered_mode`]): mode L reads every
/// list and rescores every match; otherwise the scan's own pool and
/// probe count ([`batch`]), the pool no more than the matches, as
/// the key is tested before a row can enter it.
///
/// A flat index is priced as rescoring every row, key or not: the
/// stats page was drawn from the few rows its build saw, and its
/// estimate errs low (for an index made on an empty table, 0).
pub(crate) fn plan(
    meta: &MetaPage,
    planner_rows: f64,
    pushed_key: bool,
    planned: Option<PlannedFilter>,
) -> Plan {
    let rows = rows(meta, planner_rows);
    let matches =
        |fraction: f64| (fraction.min(1.0) * rows).ceil() as u32;
    let (pool, nprobe, ranking) = match planned {
        _ if meta.is_flat() => {
            (rows.ceil() as u32, meta.n_lists, Ranking::Every)
        }
        Some(PlannedFilter {
            mode: ScanMode::L,
            fraction,
        }) => (matches(fraction), meta.n_lists, Ranking::Every),
        _ => {
            let Batch {
                pool,
                nprobe,
                ranking,
            } = batch(meta, pushed_key, For::Planner);
            let pool_cap =
                planned.map_or(u32::MAX, |key| matches(key.fraction));

            ((pool as u32).min(pool_cap), nprobe as u32, ranking)
        }
    };

    Plan {
        rows,
        pool,
        nprobe,
        ranked_groups: match ranking {
            Ranking::Every => meta.n_groups,
            Ranking::ByGroups => {
                meta.n_groups.min(groups::RANKED as u32)
            }
        },
        selectivity: planned
            .map_or(1.0, |planned| planned.fraction.clamp(0.0, 1.0)),
    }
}

impl Plan {
    /// [`rescore_pool`]: `pool` capped by the row count.
    pub(crate) fn rescored_rows(&self) -> f64 {
        rescore_pool(self.pool, self.rows)
    }
}

/// The planner's row estimate, or the metapage's count when it has
/// none.
fn rows(
    meta: &MetaPage,
    planner_rows: f64,
) -> f64 {
    if planner_rows > 0.0 {
        planner_rows
    } else {
        meta.total_vectors as f64 + meta.inserted_since_build as f64
    }
}

/// The heap as the planner sees it, for [`inputs`].
pub(crate) struct Heap {
    /// Its size in pages (`RelOptInfo.pages`).
    pub(crate) pages: f64,
    /// [`qualifying_fraction`] of the path.
    pub(crate) qualifying_fraction: f64,
    /// The share of its rows that match the path's pushed key, 1
    /// without one.
    pub(crate) key_fraction: f64,
    /// The share of its rows whose vector is NULL
    /// (`pg_statistic.stanullfrac`), 0 before an ANALYZE.
    pub(crate) null_fraction: f64,
}

/// The share of a table's `tuples` that pass a path's quals, of
/// which the planner expects `path_rows`: 1 when it has no tuple
/// count.
pub(crate) fn qualifying_fraction(
    tuples: f64,
    path_rows: f64,
) -> f64 {
    if tuples > 0.0 {
        (path_rows / tuples).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Resolves [`CostInputs`] for `plan`; kept beside the math so the
/// field lists can't drift.
pub(crate) fn inputs(
    meta: &MetaPage,
    plan: &Plan,
    component_bytes: u32,
    heap: &Heap,
    rescore_pages_fetched: f64,
) -> CostInputs {
    let Plan {
        rows,
        pool,
        nprobe,
        ranked_groups,
        ..
    } = *plan;

    CostInputs {
        rows,
        qualifying_fraction: heap.qualifying_fraction,
        null_fraction: heap.null_fraction,
        heap_pages: heap.pages,
        dim: meta.dim,
        component_bytes,
        code_bits: meta.code_bits,
        has_filter: meta.has_filter(),
        n_lists: meta.n_lists,
        n_groups: meta.n_groups,
        ranked_groups,
        nprobe,
        key_fraction: heap.key_fraction,
        pool,
        rescore_pages_fetched,
        usable_page_bytes: super::metapage::usable_page_bytes()
            as f64,
        format: meta.format,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::options::{FALLBACK_POOL, fallback_nprobe};
    use crate::engine::pages::list_entries_per_page;
    use crate::engine::rotation::padded_dim;

    fn default_costs() -> PlannerCosts {
        PlannerCosts {
            seq_page: 1.0,
            random_page: 4.0,
            cpu_tuple: 0.01,
            cpu_index_tuple: 0.005,
            cpu_operator: 0.0025,
        }
    }

    /// Seqscan + top-N sort estimate in the same units, for the
    /// relative assertions below — mirrors the planner's own
    /// structure closely enough for a coarse cross-check (pages +
    /// per-tuple CPU + distance evals + top-N comparison term).
    fn seqscan_equivalent(
        rows: f64,
        heap_pages: f64,
        costs: &PlannerCosts,
    ) -> f64 {
        heap_pages * costs.seq_page
            + rows * (costs.cpu_tuple + costs.cpu_operator)
            // top-10 sort comparisons
            + 2.0 * costs.cpu_operator * rows * (2.0f64 * 10.0).log2()
    }

    /// A filtered seqscan + top-N: the planner scans and quals every
    /// row but sorts only the `matches`.
    fn filtered_seqscan_equivalent(
        rows: f64,
        heap_pages: f64,
        matches: f64,
        costs: &PlannerCosts,
    ) -> f64 {
        heap_pages * costs.seq_page
            + rows * (costs.cpu_tuple + costs.cpu_operator)
            + 2.0
                * costs.cpu_operator
                * matches
                * (2.0f64 * 10.0).log2()
    }

    #[test]
    fn clustered_index_beats_seqscan_on_a_realistic_table() {
        // 50k rows x 16d, rm=2 — the planner test's own fixture
        // shape.
        let costs = default_costs();
        let inputs = CostInputs {
            rows: 50_000.0,
            qualifying_fraction: 1.0,
            null_fraction: 0.0,
            heap_pages: 620.0,
            dim: 16,
            component_bytes: 4,
            code_bits: 512,
            has_filter: false,
            n_lists: 224,
            n_groups: 1,
            ranked_groups: 1,
            nprobe: 16,
            key_fraction: 1.0,
            pool: 200,
            // Mackert–Lohman for 200 fetches over 620 pages
            rescore_pages_fetched: 180.0,
            usable_page_bytes: 8168.0,
            format: Format::CURRENT,
        };
        let (_startup, total, _pages) = estimate(&inputs, &costs);
        let seq = seqscan_equivalent(
            inputs.rows,
            inputs.heap_pages,
            &costs,
        );
        assert!(
            total < seq * 0.8,
            "clustered index must clearly beat seqscan at 50k rows: \
             index={total:.0} seq={seq:.0}"
        );
    }

    /// A flat index rescores every row, a random fetch a heap page:
    /// the seqscan reads those pages in order.
    #[test]
    fn a_flat_index_loses_to_the_seqscan() {
        let costs = default_costs();
        for (rows, heap_pages) in
            [(500.0, 7.0), (900.0, 450.0), (50_000.0, 620.0)]
        {
            let inputs = CostInputs {
                rows,
                qualifying_fraction: 1.0,
                null_fraction: 0.0,
                heap_pages,
                dim: 16,
                component_bytes: 4,
                code_bits: 512,
                has_filter: false,
                n_lists: 1,
                n_groups: 1,
                ranked_groups: 1,
                nprobe: 1,
                key_fraction: 1.0,
                pool: rows as u32,
                rescore_pages_fetched: heap_pages,
                usable_page_bytes: 8168.0,
                format: Format::CURRENT,
            };
            let (_startup, total, _pages) = estimate(&inputs, &costs);
            let seq = seqscan_equivalent(rows, heap_pages, &costs);
            assert!(
                total > seq,
                "{rows} rows: index={total:.0} seq={seq:.0}"
            );
        }
    }

    #[test]
    fn toast_multiplier_prices_wide_dims_higher() {
        let costs = default_costs();
        let mk = |dim: u32, component_bytes: u32| CostInputs {
            rows: 100_000.0,
            qualifying_fraction: 1.0,
            null_fraction: 0.0,
            heap_pages: 5_000.0,
            dim,
            component_bytes,
            code_bits: 1024,
            has_filter: false,
            n_lists: 317,
            n_groups: 1,
            ranked_groups: 1,
            nprobe: 25,
            key_fraction: 1.0,
            pool: 300,
            rescore_pages_fetched: 900.0,
            usable_page_bytes: 8168.0,
            format: Format::CURRENT,
        };
        // Before the seqscan's share scales it: one heap size for
        // every width here.
        let cost = |dim, bytes| own_work(&mk(dim, bytes), &costs).1;
        let (narrow, wide) = (cost(128, 4), cost(768, 4));
        assert!(
            wide > narrow,
            "a TOASTed (768d) rescore pool must cost more than an \
             inline (128d) one: wide={wide:.0} narrow={narrow:.0}"
        );
        // A halfvec datum is half as wide: inline to 1,000
        // dimensions. Centroids are f32 either way.
        assert!(cost(768, 2) < wide, "halfvec(768) is inline");
        assert!(cost(1000, 2) < cost(1000, 4), "halfvec(1000) too");
        assert_eq!(cost(1001, 2), cost(1001, 4), "both TOASTed");
    }

    fn million_by_768(
        nprobe: u32,
        pool: u32,
    ) -> CostInputs {
        let pooled = rescore_pool(pool, 1_000_000.0);

        CostInputs {
            rows: 1_000_000.0,
            qualifying_fraction: 1.0,
            null_fraction: 0.0,
            heap_pages: 7_600.0,
            dim: 768,
            component_bytes: 4,
            code_bits: 1024,
            has_filter: false,
            n_lists: 1000,
            n_groups: 1,
            ranked_groups: 1,
            nprobe,
            key_fraction: 1.0,
            pool,
            rescore_pages_fetched: pooled * 0.9,
            usable_page_bytes: 8168.0,
            format: Format::CURRENT,
        }
    }

    #[test]
    fn a_calibrated_pair_prices_below_the_fallback_at_1m_x_768d() {
        let costs = default_costs();
        let calibrated = million_by_768(16, 200);
        let fallback =
            million_by_768(fallback_nprobe(1000), FALLBACK_POOL);
        let (cal_startup, cal_total, cal_pages) =
            estimate(&calibrated, &costs);
        let (fb_startup, fb_total, fb_pages) =
            estimate(&fallback, &costs);
        assert!(
            cal_total < 0.5 * fb_total,
            "calibrated={cal_total:.0} fallback={fb_total:.0}"
        );
        assert!(cal_startup < fb_startup);
        assert!(
            cal_pages < fb_pages,
            "calibrated={cal_pages} fallback={fb_pages}"
        );
    }

    /// What `amcostestimate` prices a mode-L key at 1M x 768-d: it
    /// reads every list and rescores every match, so a 1 % key
    /// (10,000 TOASTed fetches) costs more than the filtered seqscan,
    /// as measured (33 ms against 17 to 20 ms).
    #[test]
    fn a_one_percent_mode_l_key_loses_to_the_filtered_seqscan_at_1m_x_768d()
     {
        let costs = default_costs();
        let heap_pages: f64 = 7_600.0;
        let fetched = |n: f64| {
            (2.0 * heap_pages * n / (2.0 * heap_pages + n))
                .min(heap_pages)
        };
        let keyed = CostInputs {
            has_filter: true,
            qualifying_fraction: 0.01,
            key_fraction: 0.01,
            rescore_pages_fetched: fetched(10_000.0),
            ..million_by_768(1000, 10_000)
        };
        let seqscan = filtered_seqscan_equivalent(
            1_000_000.0,
            heap_pages,
            10_000.0,
            &costs,
        );
        let mode_l = estimate(&keyed, &costs).1;
        assert!(
            mode_l > seqscan,
            "mode L {mode_l:.0}, seqscan {seqscan:.0}"
        );
    }

    #[test]
    fn cost_grows_with_the_probe_count_and_with_the_pool() {
        let costs = default_costs();
        let at = |nprobe, pool| {
            estimate(&million_by_768(nprobe, pool), &costs).1
        };
        assert!(at(26, 300) < at(52, 300));
        assert!(at(26, 300) < at(26, 600));
    }

    /// A 768-d `vector` table as the planner sees it (measured for
    /// #78): the vectors in TOAST, 135 rows a heap page, pool 100.
    fn out_of_line_768(
        rows: f64,
        heap_pages: f64,
        n_lists: u32,
        nprobe: u32,
    ) -> CostInputs {
        // Mackert–Lohman for 100 fetches while the heap fits the
        // cache.
        let fetched = (2.0 * heap_pages * 100.0
            / (2.0 * heap_pages + 100.0))
            .min(heap_pages);

        CostInputs {
            rows,
            qualifying_fraction: 1.0,
            null_fraction: 0.0,
            heap_pages,
            dim: 768,
            component_bytes: 4,
            code_bits: 1024,
            has_filter: false,
            n_lists,
            n_groups: 1,
            ranked_groups: 1,
            nprobe,
            key_fraction: 1.0,
            pool: 100,
            rescore_pages_fetched: fetched,
            usable_page_bytes: 8168.0,
            format: Format::CURRENT,
        }
    }

    /// The rescore's TOAST fetches at [`default_costs`]: two random
    /// pages a heap page it fetches.
    fn pool_detoasts(inputs: &CostInputs) -> f64 {
        inputs.rescore_pages_fetched * 2.0 * 4.0
    }

    /// The planner priced these seqscans, which detoast every row,
    /// under the lists that answer many times faster (#78). Startup
    /// and total drop the pool's TOAST fetches, which the seqscan
    /// makes too, and scale alike, by the seqscan's price over that
    /// plus the TOAST pages of the rows beyond the pool; the index's
    /// pages do not.
    #[test]
    fn a_clustered_index_beats_the_seqscan_of_out_of_line_vectors() {
        let costs = default_costs();
        for (rows, heap_pages, n_lists, nprobe) in [
            (1_000.0, 8.0, 32, 16),
            (10_000.0, 74.0, 100, 8),
            (20_000.0, 148.0, 142, 8),
        ] {
            let inputs =
                out_of_line_768(rows, heap_pages, n_lists, nprobe);
            let seq = seqscan_equivalent(rows, heap_pages, &costs);
            let unscaled = own_work(&inputs, &costs);
            assert!(
                unscaled.1 > seq,
                "premise at {rows} rows: the seqscan is priced \
                 under the index's own work: index={:.0} \
                 seq={seq:.0}",
                unscaled.1
            );
            let (startup, total, pages) = estimate(&inputs, &costs);
            assert!(
                total < seq,
                "{rows} rows: index={total:.0} seq={seq:.0}"
            );

            let priced = heap_pages + rows * (0.01 + 0.0025);
            let unpriced = (rows * 3080.0 / 8168.0 - heap_pages)
                * (rows - 100.0)
                / rows;
            let share = priced / (priced + unpriced);
            let shared = pool_detoasts(&inputs);
            let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * b;
            assert!(
                near(startup, (unscaled.0 - shared) * share),
                "{rows}"
            );
            assert!(
                near(total, (unscaled.1 - shared) * share),
                "{rows}"
            );
            assert_eq!(pages, unscaled.2);
        }
    }

    /// Only TOAST pages are unpriced: the same vectors inline
    /// (`STORAGE PLAIN`, two to a heap page), a `halfvec` of the
    /// same dimension and a `vector(500)`, the widest datum that
    /// stays inline, keep the model's own price.
    #[test]
    fn inline_vectors_keep_their_price() {
        let costs = default_costs();
        let unscaled = |inputs: &CostInputs| {
            estimate(inputs, &costs) == own_work(inputs, &costs)
        };
        assert!(unscaled(&out_of_line_768(
            10_000.0, 5_000.0, 100, 8
        )));
        let few_pages = || out_of_line_768(10_000.0, 74.0, 100, 8);
        assert!(unscaled(&CostInputs {
            component_bytes: 2,
            ..few_pages()
        }));
        let dim = |dim| CostInputs { dim, ..few_pages() };
        assert!(unscaled(&dim(500)));
        assert!(!unscaled(&dim(501)));
    }

    /// A seqscan detoasts only the rows that pass the quals: the
    /// fewer they are, the less of its work is unpriced, beyond the
    /// rescore's pool (100 rows) and of it. The pool of a scan
    /// without a pushed key is drawn from all rows, so its share
    /// that the seqscan detoasts too is the quals'.
    #[test]
    fn a_filter_leaves_fewer_detoasts_unpriced() {
        let costs = default_costs();
        let table = || out_of_line_768(20_000.0, 148.0, 142, 8);
        let qualifying = |qualifying_fraction| {
            let inputs = CostInputs {
                qualifying_fraction,
                ..table()
            };

            estimate(&inputs, &costs).1
        };
        let own = own_work(&table(), &costs).1;
        let without = |shared| own - pool_detoasts(&table()) * shared;
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9 * b;
        assert!(qualifying(1.0) < qualifying(0.01));
        // 200 rows: the TOAST pages of the 100 beyond the pool.
        let priced = 148.0 + 20_000.0 * (0.01 + 0.0025);
        let unpriced =
            (20_000.0 * 3080.0 / 8168.0 - 148.0) * 100.0 / 20_000.0;
        let share = priced / (priced + unpriced);
        assert!(near(qualifying(0.01), without(0.01) * share));
        assert!(near(qualifying(0.004), without(0.004)));
        assert_eq!(qualifying(0.0), own);
    }

    /// A scan that rescores every match (mode L) detoasts what the
    /// filtered seqscan does: neither is charged for it. At 1M x
    /// 768-d a 30 % key still loses to the seqscan, by its heap
    /// fetches and list pages.
    #[test]
    fn a_scan_that_rescores_every_match_drops_its_detoasts() {
        let costs = default_costs();
        let heap_pages = 7_600.0;
        let keyed = CostInputs {
            has_filter: true,
            qualifying_fraction: 0.3,
            key_fraction: 0.3,
            // Mackert–Lohman's cap: every heap page.
            rescore_pages_fetched: heap_pages,
            ..million_by_768(1000, 300_000)
        };
        let mode_l = estimate(&keyed, &costs).1;
        let own = own_work(&keyed, &costs).1;
        assert_eq!(mode_l, own - pool_detoasts(&keyed));
        let seqscan = filtered_seqscan_equivalent(
            1_000_000.0,
            heap_pages,
            300_000.0,
            &costs,
        );
        assert!(
            mode_l > seqscan,
            "mode L {mode_l:.0}, seqscan {seqscan:.0}"
        );
    }

    /// The index drops no more than its own detoasts, whatever the
    /// two estimates: rounding can put the quals' above the key's.
    #[test]
    fn no_more_detoasts_are_shared_than_the_rescore_makes() {
        let costs = default_costs();
        let keyed = |key_fraction| CostInputs {
            qualifying_fraction: 0.004,
            key_fraction,
            ..out_of_line_768(20_000.0, 148.0, 142, 8)
        };
        let own = own_work(&keyed(0.004), &costs).1;
        let all = own - pool_detoasts(&keyed(0.004));
        for key_fraction in [0.004, 0.001, 0.0] {
            assert_eq!(estimate(&keyed(key_fraction), &costs).1, all);
        }
    }

    /// A flat index does the seqscan's detoasts and more: it keeps
    /// its price, and loses at a low `random_page_cost` too.
    #[test]
    fn a_flat_index_of_out_of_line_vectors_loses_to_the_seqscan() {
        for random_page in [1.1, 4.0] {
            let costs = PlannerCosts {
                random_page,
                ..default_costs()
            };
            for (rows, heap_pages) in [(500.0, 4.0), (1_500.0, 11.0)]
            {
                let flat = CostInputs {
                    pool: rows as u32,
                    rescore_pages_fetched: heap_pages,
                    ..out_of_line_768(rows, heap_pages, 1, 1)
                };
                let index = estimate(&flat, &costs);
                assert_eq!(index, own_work(&flat, &costs));
                let seq =
                    seqscan_equivalent(rows, heap_pages, &costs);
                assert!(
                    index.1 > seq,
                    "{rows} rows at {random_page}: index={:.0} \
                     seq={seq:.0}",
                    index.1
                );
            }
        }
    }

    /// #15's table: 50,000 x 768-d behind a pushed 1.1 % key, mode H
    /// over half the lists, at `random_page_cost = 1.1`, where the
    /// index is the faster. Behind a residual qual that leaves a
    /// tenth of the matches the seqscan detoasts only those, and
    /// wins.
    #[test]
    fn a_pushed_key_beats_the_seqscan_that_detoasts_its_matches() {
        let costs = PlannerCosts {
            random_page: 1.1,
            ..default_costs()
        };
        let (rows, heap_pages, matches) = (50_000.0, 369.0, 550.0);
        let keyed = |residual: f64| CostInputs {
            has_filter: true,
            qualifying_fraction: matches * residual / rows,
            key_fraction: matches / rows,
            pool: matches as u32,
            rescore_pages_fetched: 2.0 * heap_pages * matches
                / (2.0 * heap_pages + matches),
            ..out_of_line_768(rows, heap_pages, 224, 112)
        };
        let seqscan = |matches| {
            filtered_seqscan_equivalent(
                rows, heap_pages, matches, &costs,
            )
        };
        let index = estimate(&keyed(1.0), &costs).1;
        assert!(
            index < seqscan(matches),
            "index {index:.0}, seqscan {:.0}",
            seqscan(matches)
        );
        let residual = estimate(&keyed(0.1), &costs).1;
        assert!(
            residual > seqscan(matches * 0.1),
            "index {residual:.0}, seqscan {:.0}",
            seqscan(matches * 0.1)
        );
    }

    /// A row whose vector is NULL has nothing in TOAST for the
    /// seqscan to fetch: of 20,000 rows, nine NULLs in ten leave the
    /// TOAST pages of 2,000 vectors, less the pool's.
    #[test]
    fn null_vectors_leave_no_detoasts_unpriced() {
        let costs = default_costs();
        let table = || out_of_line_768(20_000.0, 148.0, 142, 8);
        let nulls = |null_fraction| {
            let inputs = CostInputs {
                null_fraction,
                ..table()
            };

            estimate(&inputs, &costs).1
        };
        let own = own_work(&table(), &costs).1;
        let shared = pool_detoasts(&table());
        let priced = 148.0 + 20_000.0 * (0.01 + 0.0025);
        let unpriced = (2_000.0 * 3080.0 / 8168.0 - 148.0)
            * (2_000.0 - 100.0)
            / 2_000.0;
        let share = priced / (priced + unpriced);
        assert!(
            (nulls(0.9) - (own - shared) * share).abs() < 1e-9 * own
        );
        assert!(nulls(0.0) < nulls(0.9));
        assert_eq!(nulls(1.0), own);
    }

    /// No rows, no vectors: nothing divides by them.
    #[test]
    fn an_empty_table_of_wide_vectors_prices_finite() {
        let costs = default_costs();
        let empty = out_of_line_768(0.0, 0.0, 1, 1);
        let (startup, total, _) = estimate(&empty, &costs);
        assert!(startup.is_finite() && total.is_finite());
        assert_eq!(
            estimate(&empty, &costs),
            own_work(&empty, &costs)
        );
    }

    /// The path's rows over the table's, within 0 to 1; all of them
    /// when the planner has no tuple count.
    #[test]
    fn the_qualifying_fraction_is_of_the_planners_tuples() {
        assert_eq!(qualifying_fraction(1_000.0, 5.0), 0.005);
        assert_eq!(qualifying_fraction(100.0, 200.0), 1.0);
        assert_eq!(qualifying_fraction(100.0, -3.0), 0.0);
        assert_eq!(qualifying_fraction(0.0, 5.0), 1.0);
        assert_eq!(qualifying_fraction(-1.0, 5.0), 1.0);
    }

    #[test]
    fn rescore_pool_caps_at_row_count() {
        assert_eq!(rescore_pool(1000, 50.0), 50.0);
        assert_eq!(rescore_pool(1000, 1e9), 1000.0);
    }

    /// A list page holds what the layout says (blocks of codes, then
    /// the per-record arrays), not a bytes-per-record quotient.
    #[test]
    fn a_page_holds_what_the_list_layout_holds_at_768_and_1024_dimensions()
     {
        for dim in [768u32, 1024] {
            let code_bits = padded_dim(dim as usize) as u32;
            for has_filter in [false, true] {
                let inputs = CostInputs {
                    dim,
                    component_bytes: 4,
                    code_bits,
                    has_filter,
                    ..million_by_768(16, 200)
                };
                let layout = list_entries_per_page(
                    Format::CURRENT,
                    code_bits as usize / 8,
                    has_filter,
                );
                assert_eq!(
                    records_per_page(&inputs),
                    layout as f64,
                    "{dim}d, filter {has_filter}"
                );

                // The directory and probed pages the estimate
                // reports are the layout's, too: a 12-byte page
                // header, then entries of two bytes a dimension, a
                // scale, a list head and a chain id, five a page
                // at 768 dimensions and three at 1024.
                let (_, _, pages) =
                    estimate(&inputs, &default_costs());
                let probed = inputs.rows * f64::from(inputs.nprobe)
                    / f64::from(inputs.n_lists);
                let per_dir_page = (8168 - 12) / (dim * 2 + 12);
                assert_eq!(
                    per_dir_page,
                    if dim == 768 {
                        5
                    } else {
                        3
                    }
                );
                let dir =
                    f64::from(inputs.n_lists.div_ceil(per_dir_page));
                assert_eq!(
                    pages,
                    dir + (probed / layout as f64).ceil(),
                    "{dim}d, filter {has_filter}"
                );
            }
        }
    }

    /// The heap's facts reach the math as they are, beside the
    /// plan's.
    #[test]
    fn the_inputs_carry_the_heap_and_the_plan() {
        let meta = crate::engine::metapage::sample(128);
        let plan = plan(&meta, 50_000.0, false, None);
        let heap = Heap {
            pages: 620.0,
            qualifying_fraction: 0.25,
            key_fraction: 0.75,
            null_fraction: 0.5,
        };
        let inputs = inputs(&meta, &plan, 4, &heap, 180.0);
        assert_eq!(inputs.rows, 50_000.0);
        assert_eq!(inputs.heap_pages, 620.0);
        assert_eq!(inputs.qualifying_fraction, 0.25);
        assert_eq!(inputs.key_fraction, 0.75);
        assert_eq!(inputs.null_fraction, 0.5);
        assert_eq!(inputs.rescore_pages_fetched, 180.0);
        assert_eq!((inputs.pool, inputs.nprobe), (200, 5));
    }

    /// The plan follows the path: the calibrated pair unfiltered, the
    /// fallback pool behind a pushed key, every list and every match
    /// in mode L; the metapage's count stands in for missing planner
    /// rows.
    #[test]
    fn the_plan_follows_the_path() {
        let meta = crate::engine::metapage::sample(128);
        let unfiltered = plan(&meta, 50_000.0, false, None);
        assert_eq!(
            unfiltered,
            Plan {
                rows: 50_000.0,
                pool: 200,
                nprobe: 5,
                ranked_groups: 1,
                selectivity: 1.0,
            }
        );
        let planned =
            |mode, fraction| Some(PlannedFilter { mode, fraction });
        let keyed =
            plan(&meta, 50_000.0, true, planned(ScanMode::H, 0.2));
        assert_eq!(keyed.pool, FALLBACK_POOL);
        assert_eq!(keyed.selectivity, 0.2);
        // A key of fewer matches fills no pool.
        let rare =
            plan(&meta, 50_000.0, true, planned(ScanMode::H, 0.011));
        assert_eq!(rare.pool, 550);
        let mode_l =
            plan(&meta, 50_000.0, true, planned(ScanMode::L, 0.001));
        assert_eq!((mode_l.pool, mode_l.nprobe), (50, meta.n_lists));
        assert_eq!(mode_l.selectivity, 0.001);
        // No planner rows: the metapage's 1,000 cap the pool.
        let empty = plan(&meta, 0.0, true, planned(ScanMode::H, 1.5));
        assert_eq!(empty.rescored_rows(), 1000.0);
        assert_eq!(empty.selectivity, 1.0);
        // Of many groups an unfiltered scan ranks the nearest.
        let mut grouped = meta;
        grouped.n_groups = 200;
        let ranked = |pushed_key, planned| {
            plan(&grouped, 50_000.0, pushed_key, planned)
                .ranked_groups
        };
        assert_eq!(ranked(false, None), 64);
        assert_eq!(ranked(true, planned(ScanMode::H, 0.2)), 200);
        assert_eq!(ranked(true, planned(ScanMode::L, 0.001)), 200);
    }

    /// Five 768-d entries a page: 40 pages of centers and 64 of 200
    /// groups' share of 2,000, or all of those.
    #[test]
    fn a_scan_by_groups_is_charged_the_pages_it_compares() {
        let pages = |ranked_groups| {
            ranked_dir_pages(&CostInputs {
                n_lists: 10_000,
                n_groups: 200,
                ranked_groups,
                ..million_by_768(26, 300)
            })
        };
        assert_eq!(pages(64), 40.0 + 64.0 * 10.0);
        assert_eq!(pages(200), 2_000.0);
        // One group: its last page alone is partly filled.
        let one = CostInputs {
            n_lists: 1_001,
            ..million_by_768(26, 300)
        };
        assert_eq!(ranked_dir_pages(&one), 201.0);

        // The estimate charges them, from the plan's groups.
        let mut meta = crate::engine::metapage::sample(768);
        (meta.n_lists, meta.n_groups) = (10_000, 200);
        let heap = Heap {
            pages: 10_000.0,
            qualifying_fraction: 1.0,
            key_fraction: 1.0,
            null_fraction: 0.0,
        };
        let priced = |plan: Plan| {
            let by_groups = inputs(&meta, &plan, 4, &heap, 90.0);
            let every = CostInputs {
                ranked_groups: 200,
                ..by_groups
            };

            estimate(&every, &default_costs()).2
                - estimate(&by_groups, &default_costs()).2
        };
        assert_eq!(priced(plan(&meta, 1e6, false, None)), 1_320.0);
    }
}
