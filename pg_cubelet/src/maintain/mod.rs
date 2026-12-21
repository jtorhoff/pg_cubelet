//! Index maintenance: reading an index's state ([`inspect`]) and the
//! worker-driven schedule: a threshold-gated `REINDEX INDEX`, of
//! scheduled indexes only (a round schedules an outgrown flat index
//! itself, [`outgrown`]).
//!
//! The schedule is `cubelet.index_maintenance` ([`table`]), set
//! and read through [`api`]. A round ([`round`]) reindexes in a
//! function or picks what [`concurrent`] rebuilds. After a
//! `REINDEX CONCURRENTLY`, [`carry`] moves the schedule to the
//! copy, and [`leftovers`] cleans up after a failed one.
//!
//! ## Flat indexes
//! A flat index scores every row, and an insert cannot rebuild it
//! (`engine::insert`). Once inserts have grown one to twice its
//! `small_n_threshold`, a round schedules it at the default
//! thresholds and the same round rebuilds it into lists, and it
//! stays scheduled.
//!
//! Only where the table's statistics say that the rebuild makes
//! lists ([`FlatGrowth`]): the insert counter also counts rows
//! deleted or rolled back since, so a small table can reach it,
//! and a rebuild that leaves the index flat changes nothing. For
//! the same reason a round rebuilds a scheduled flat index, whose
//! records have no centroid to fit, only from twice its threshold,
//! and not against the statistics: the thresholds do not apply.
//!
//! ## Schedule
//! `cubelet.index_maintenance` is keyed by the index oid. Each round
//! the worker calls [`due_round`] and rebuilds what it returns
//! `CONCURRENTLY` ([`concurrent`]); with
//! `cubelet.maintain_concurrently` off it calls [`run_round`], whose
//! plain REINDEX runs in a function, where CONCURRENTLY cannot, so
//! it blocks writes. Then it drops the dead copies of scheduled
//! indexes a failed or cut-short `REINDEX CONCURRENTLY` left
//! ([`drop_dead_copies`]).
//!
//! ## Triggers
//! A clustered index is due once [`index_fit`] (`engine::fit`)
//! shows either of what costs a scan (measured on wiki_dpr and
//! SIFT against a fresh build of the same rows):
//! - **Growth**, records per row the build wrote, reaches
//!   `growth_threshold` (2.5): the lists keep the build's count and
//!   lengthen, which costs nothing to twice the rows and 7% more
//!   read at 2.5 times.
//! - **Misfit**, the rise of the records' mean squared distance to
//!   their centroid over the baseline, reaches `misfit_threshold`
//!   (0.03): rows unlike the built ones, which cost recall and
//!   reads early (8 to 16% after a tenth of the rows). It is about
//!   the share of such rows times how much farther they sit.
//!   Rows like the built ones leave it near 0, however many
//!   replace them.
//!
//! The baseline is the first read of the index's file (its
//! `relfilenode`, which every rebuild changes), so an index
//! scheduled long after its build measures from then. A baseline
//! of 0, every record on its centroid, measures no misfit: a
//! rebuild of those rows leaves it 0 again, so growth decides. A build's
//! k-means fits its own rows, which therefore sit closer than
//! rows it never saw, by about 3 / (rows a list it trained on):
//! below about 10,000 rows, rows like the built ones reach the
//! misfit threshold once they are about half the index, where a
//! rebuild takes milliseconds.
//!
//! A read takes every list page, so a round reads again only
//! after a rebuild or once inserts moved a fiftieth of the built
//! rows; between reads the last one stands. Deletes alone do not
//! prompt one.
//!
//! [`index_drift`]'s `inserted_since_build / (total_vectors +
//! inserted_since_build)` is reported, not a trigger: an `UPDATE`
//! counts as an insert, and a delete not at all.

//! ## Failure handling
//! Each attempt runs in `cubelet._maintenance_attempt`, whose
//! plpgsql `EXCEPTION` block is a subtransaction: a Rust-level
//! `PgTryBuilder` catch would leave the round's transaction unusable
//! for its own bookkeeping (see `error_of` in `tests/support.rs`).
//! A concurrent rebuild runs in transactions of its own, so its
//! failure is recorded in the next one.
//! `cubelet.maintenance_max_attempts` consecutive failures park the
//! schedule; `schedule_maintenance` again unparks it. A schedule
//! whose index is gone is purged with a WARNING.

#![forbid(unsafe_code)]

mod api;
mod carry;
mod concurrent;
mod inspect;
mod leftovers;
mod outgrown;
mod round;
mod table;

pub(crate) use self::{
    api::{maintenance_status, schedule_maintenance},
    carry::{note_concurrent_copy, take_concurrent_copies},
    concurrent::{drop_dead_copies, rebuild_all},
    inspect::{
        index_calibration, index_drift, index_fit, index_format,
    },
    round::{due_round, run_round},
};
#[cfg(feature = "pg_test")]
pub(crate) use self::table::schedule_by_worker;

use pgrx::{PgRelation, prelude::*};

use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        insert::flat_outgrown,
        metapage::{self, FlatRows},
        options,
    },
    errors, pg,
};

/// 42809: `idx` is not a pg_cubelet access-method index.
fn not_am_index(message: String) -> ! {
    errors::SqlError::new(
        PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
        message,
    )
    .hint("CREATE INDEX ... USING cubelet first")
    .raise()
}

pub(super) const ACCESS_SHARE: pg_sys::LOCKMODE =
    pg_sys::AccessShareLock as pg_sys::LOCKMODE;

/// `idx` under `AccessShareLock`; errors naming `func` unless it is a
/// pg_cubelet index, rather than silently doing nothing.
pub(super) fn open_native(
    idx: &PgRelation,
    func: &str,
) -> OpenIndex {
    idx.is_index()
        .then(|| OpenIndex::open(idx.oid(), ACCESS_SHARE))
        .flatten()
        .unwrap_or_else(|| {
            not_am_index(format!(
                "{func}: \"{}\" is not a pg_cubelet access-method \
                 index",
                idx.name()
            ))
        })
}

/// [`open_native`] and the metapage; 55000 for an index this build
/// cannot read.
pub(super) fn require_native_index(
    idx: &PgRelation,
    func: &'static str,
) -> (OpenIndex, metapage::MetaPage) {
    let open = open_native(idx, func);
    let meta = metapage::read(open.index());

    (open, meta)
}

/// A flat index's rows against the threshold a rebuild builds
/// under, by two counts that err differently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlatGrowth {
    /// By the rows the index counts, also those deleted or rolled
    /// back since ([`outgrew`]).
    outgrown: bool,
    /// By the table's statistics, which can be stale: whether it
    /// holds the threshold's worth of vectors ([`holds_lists`]).
    counted: Option<bool>,
}

impl FlatGrowth {
    /// Whether a round schedules the index, which nobody asked it
    /// to: only on both counts.
    pub(crate) fn schedules(self) -> bool {
        self.outgrown && self.counted == Some(true)
    }

    /// Whether a round rebuilds the index once it is scheduled and
    /// due: not before the first count, which keeps rebuilds that
    /// stay flat a threshold's worth of inserts apart whatever the
    /// statistics say, nor against the second.
    pub(crate) fn rebuilds(self) -> bool {
        self.outgrown && self.counted != Some(false)
    }
}

/// `None` unless `index` is a flat index this build reads.
pub(crate) fn flat_growth(index: Index) -> Option<FlatGrowth> {
    metapage::peek_flat_rows(index).map(|rows| growth_of(index, rows))
}

/// [`flat_growth`] of a flat index that has `rows`.
fn growth_of(
    index: Index,
    rows: FlatRows,
) -> FlatGrowth {
    let rebuilds_under = options::effective(index).small_n_threshold;
    let table = index.table_oid();

    FlatGrowth {
        outgrown: outgrew(rows, rebuilds_under),
        counted: holds_lists(
            pg::row_estimate(table),
            pg::null_fraction(table, index.vector_attnum()),
            rebuilds_under,
        ),
    }
}

/// Asks for a round now (`wake`) if one could schedule `index`, a
/// flat index that has `rows`: the insert that warns calls this,
/// so the rebuild its warning promises does not wait for the
/// worker's nap or respawn. An index with a schedule of its own
/// is not told apart: its round may rebuild nothing.
pub(crate) fn wake_for_outgrown(
    index: Index,
    rows: FlatRows,
) {
    if crate::gucs::AUTO_MAINTAIN.get()
        && !index.is_temporary()
        && growth_of(index, rows).schedules()
    {
        crate::worker::wake::request_round();
    }
}

/// Whether inserts grew a flat index to twice the threshold it was
/// built under, where an insert first warns, and to the one a
/// rebuild builds under. At least that first threshold's worth of
/// them: an index built flat from dead rows alone is past both
/// from its build. A zero threshold, under which only a table
/// without a live row builds flat, counts as one.
fn outgrew(
    rows: FlatRows,
    rebuilds_under: u32,
) -> bool {
    let built_under = rows.small_n_threshold.max(1);
    let now = u64::from(rows.built) + u64::from(rows.inserted);

    rows.inserted >= built_under
        && flat_outgrown(now, built_under)
        && now >= u64::from(rebuilds_under)
}

/// Whether a table of about `rows` rows, the fraction `nulls` of
/// them without a vector, which a build passes over, holds enough
/// for a build under `small_n_threshold` to make lists
/// (`build::plan_calibration`). `None` without a row count. A
/// column without statistics (`SET STATISTICS 0` keeps none) counts
/// as all vectors: the index's own count still spaces the rebuilds.
fn holds_lists(
    rows: Option<f64>,
    nulls: Option<f64>,
    small_n_threshold: u32,
) -> Option<bool> {
    let vectors = rows? * (1.0 - nulls.unwrap_or(0.0));

    Some(vectors >= 1.0 && vectors >= f64::from(small_n_threshold))
}

/// [`Drift`] with `total = total_vectors + inserted` and
/// `fraction = inserted / total`. Pure, for plain `#[test]`s.
fn drift_from_counts(
    total_vectors: u32,
    inserted_since_build: u32,
) -> Drift {
    let inserted = inserted_since_build as i64;
    let total = total_vectors as i64 + inserted;
    let fraction = if total == 0 {
        0.0
    } else {
        inserted as f64 / total as f64
    };

    Drift {
        inserted,
        total,
        fraction,
    }
}

/// How far inserts have moved an index from its build: the rows
/// inserted since, all rows, and their ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Drift {
    pub(super) inserted: i64,
    pub(super) total: i64,
    pub(super) fraction: f64,
}

pub(super) fn compute_drift(
    index: Index,
    meta: &metapage::MetaPage,
) -> Drift {
    let inserted = metapage::read_inserted_count_fresh(index);

    drift_from_counts(meta.total_vectors, inserted)
}

#[cfg(test)]
mod tests {
    use super::{
        Drift, FlatGrowth, FlatRows, drift_from_counts, holds_lists,
        outgrew,
    };

    #[test]
    fn a_table_holds_lists_by_its_rows_with_a_vector() {
        let holds = |rows, nulls| holds_lists(rows, nulls, 1_000);
        assert_eq!(holds(Some(1_000.0), Some(0.0)), Some(true));
        assert_eq!(holds(Some(999.0), Some(0.0)), Some(false));
        assert_eq!(holds(Some(4_000.0), Some(0.75)), Some(true));
        assert_eq!(holds(Some(5_000.0), Some(0.9)), Some(false));
        // Never counted; a column that keeps no statistics.
        assert_eq!(holds(None, None), None);
        assert_eq!(holds(None, Some(0.0)), None);
        assert_eq!(holds(Some(1_000.0), None), Some(true));
        assert_eq!(holds(Some(999.0), None), Some(false));
        // No rows build flat under any threshold.
        assert_eq!(holds_lists(Some(1.0), Some(0.0), 0), Some(true));
        assert_eq!(holds_lists(Some(0.0), Some(0.0), 0), Some(false));
    }

    #[test]
    fn a_flat_index_outgrows_by_its_inserts() {
        let rows = |built, inserted, small_n_threshold| FlatRows {
            built,
            inserted,
            small_n_threshold,
        };
        // Twice the threshold it was built under.
        assert!(!outgrew(rows(40, 159, 100), 100));
        assert!(outgrew(rows(40, 160, 100), 100));
        // And the one a rebuild builds under.
        assert!(!outgrew(rows(40, 160, 100), 201));
        assert!(outgrew(rows(40, 160, 100), 200));
        // Built from dead rows alone: twice it before any insert.
        assert!(!outgrew(rows(2_000, 999, 1_000), 1_000));
        assert!(outgrew(rows(2_000, 1_000, 1_000), 1_000));
        // A zero threshold counts as one.
        assert!(!outgrew(rows(0, 1, 0), 0));
        assert!(outgrew(rows(0, 2, 0), 0));
        assert!(!outgrew(rows(5, 0, 0), 0));
    }

    #[test]
    fn a_round_schedules_on_both_counts_and_rebuilds_on_the_first() {
        let growth =
            |outgrown, counted| FlatGrowth { outgrown, counted };
        assert!(growth(true, Some(true)).schedules());
        assert!(!growth(true, None).schedules());
        assert!(!growth(true, Some(false)).schedules());
        assert!(!growth(false, Some(true)).schedules());

        assert!(growth(true, Some(true)).rebuilds());
        assert!(growth(true, None).rebuilds());
        assert!(!growth(true, Some(false)).rebuilds());
        assert!(!growth(false, Some(true)).rebuilds());
    }

    fn counted(
        inserted: i64,
        total: i64,
        fraction: f64,
    ) -> Drift {
        Drift {
            inserted,
            total,
            fraction,
        }
    }

    #[test]
    fn drift_from_counts_build_1000_insert_300() {
        let drift = drift_from_counts(1000, 300);
        assert_eq!(drift.inserted, 300);
        assert_eq!(drift.total, 1300);
        assert!(
            (drift.fraction - 300.0 / 1300.0).abs() < 1e-9,
            "drift_fraction = {}",
            drift.fraction
        );
        assert!((drift.fraction - 0.230769).abs() < 1e-5);
    }

    #[test]
    fn drift_from_counts_no_inserts_is_zero_drift() {
        assert_eq!(drift_from_counts(1000, 0), counted(0, 1000, 0.0));
    }

    #[test]
    fn drift_from_counts_empty_index_is_zero_drift_not_nan() {
        // An empty index must not divide by zero.
        assert_eq!(drift_from_counts(0, 0), counted(0, 0, 0.0));
    }

    #[test]
    fn drift_from_counts_all_inserted_is_full_drift() {
        // An index built empty and filled by inserts keeps
        // `total_vectors` 0: drift is 1.0.
        assert_eq!(drift_from_counts(0, 500), counted(500, 500, 1.0));
    }
}
