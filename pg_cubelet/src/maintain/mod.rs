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
//! ## Locks
//! One worker serves every owner of its database, so it waits for
//! no one's transaction long. It asks for the locks of an index and
//! its table without waiting, and for every other a second at most
//! (`worker::join` sets `lock_timeout`): what another transaction
//! has in the way is passed over ([`round::unless_held`]), said once
//! in the log, and asked again the next round. Only a rebuild itself
//! waits, ten minutes or as its database is set to, and the drops
//! of its copies a few seconds ([`concurrent`]). One that gave up
//! is tried again after a pause, longer each time (`table::put_off`).
//!
//! ## Text
//! A database need not be UTF-8, and pgrx raises on reading other
//! text into a `String`, which ends the worker. So it reads a name,
//! a statement or a message as a `DbText`, or a name to show by
//! `pg::relation_name`.
//!
//! ## Flat indexes
//! An index built flat, on too few rows to cluster, has one list and
//! no calibration (`MetaPage::built_flat`). VACUUM splits the list as
//! it grows (`engine::split`), into worse lists than a rebuild makes
//! and with uncalibrated defaults. So once inserts have grown one to
//! twice its `small_n_threshold`, split or not, a round schedules it
//! at the default threshold and the same round rebuilds it, and it
//! stays scheduled.
//!
//! Only where the table's statistics say that the rebuild makes
//! lists ([`FlatGrowth`]): the insert counter also counts rows
//! deleted or rolled back since, so a small table can reach it,
//! and a rebuild that leaves the index flat changes nothing. For
//! the same reason a round rebuilds a scheduled flat index only from
//! twice its threshold, and not against the statistics, whatever its
//! searches read: it runs up no debt.
//!
//! ## Schedule
//! `cubelet.index_maintenance` is keyed by the index oid. Each round
//! the worker checks each schedule ([`begin_round`], [`check`]) and
//! rebuilds the due indexes `CONCURRENTLY` ([`concurrent`]); with
//! `cubelet.maintain_concurrently` off the check itself runs a plain
//! REINDEX, in a function, where CONCURRENTLY cannot run, so it
//! blocks writes. Then it drops the dead copies of scheduled
//! indexes a failed or cut-short `REINDEX CONCURRENTLY` left
//! ([`drop_copies`]).
//!
//! ## Trigger
//! A round rebuilds by size: a flat index as above, and one with
//! lists as it grows past a size of `cubelet.auto_rebuild_at`
//! ([`list_growth`]). It rebuilds none much larger than those
//! ([`Grown::TooLarge`]), nor one that is due because its searches
//! have read as much in excess of a fresh index's as a rebuild
//! costs ([`debt`]): of both it warns (`table::warn_due`), and the
//! owner picks the time. [`index_drift`] is reported, not a trigger:
//! an update counts there as a new row.
//!
//! Between rebuilds a check measures the probe count anew as rows
//! come in ([`recalibrate`]).
//!
//! ## Failure handling
//! Each attempt runs in `cubelet._maintenance_attempt`, whose
//! plpgsql `EXCEPTION` block is a subtransaction: a Rust-level
//! `PgTryBuilder` catch would leave the check's transaction unusable
//! for its own bookkeeping (see `error_of` in `tests/support.rs`).
//! A concurrent rebuild runs in transactions of its own, so its
//! failure is recorded in the next one. A rebuild of either kind is
//! noted before it starts: one that ended with the worker or the
//! server counts as a failure too (`concurrent::begin_rebuild`).
//! `cubelet.maintenance_max_attempts` consecutive failures park the
//! schedule; `schedule_maintenance` again unparks it. A schedule
//! whose index is gone is purged with a WARNING.

#![forbid(unsafe_code)]

mod api;
mod carry;
mod concurrent;
mod debt;
mod inspect;
mod leftovers;
mod outgrown;
mod recalibrate;
mod round;
mod table;

pub(crate) use self::{
    api::{maintenance_status, schedule_maintenance},
    carry::{note_concurrent_copy, take_concurrent_copies},
    concurrent::{
        all_dead, begin_rebuild, drop_copies, end_rebuild,
        rebuild_all,
    },
    debt::settle_debt,
    inspect::{
        index_calibration, index_drift, index_format, index_overread,
    },
    recalibrate::recalibrate,
    round::{
        Checked, begin_round, check, contained, record_broken,
        unless_held,
    },
};
#[cfg(feature = "pg_test")]
pub(crate) use self::{
    debt::{TEST_SEARCHES, TEST_TESTS_PER_ROUND},
    round::{due_round, run_round},
    table::{held_by_another, record_failure, schedule_by_worker},
};

use pgrx::{PgRelation, prelude::*};

use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        insert::flat_outgrown,
        metapage::{self, FlatRows},
        options,
    },
    errors,
    gucs::RebuildSizes,
    pg,
};

/// 42809: `idx` is no pg_cubelet access-method index, or one of a
/// partitioned table, which has no pages: those are its partitions'.
fn not_am_index(
    idx: &PgRelation,
    func: &str,
) -> ! {
    let name = crate::spi::format_sql(
        "%I.%I",
        &[&idx.namespace(), &idx.name()],
    );
    let wrong = |what: &str| {
        errors::SqlError::new(
            PgSqlErrorCode::ERRCODE_WRONG_OBJECT_TYPE,
            format!("{func}: {name} {what}"),
        )
    };
    if pg::relation_kind(idx.oid()) == 'I' {
        wrong(
            "is the index of a partitioned table, which holds no \
             rows itself",
        )
        .hint(crate::spi::format_sql(
            "name the index of a partition: SELECT \
             inhrelid::pg_catalog.regclass FROM \
             pg_catalog.pg_inherits WHERE inhparent = \
             %L::pg_catalog.regclass",
            &[&name],
        ))
        .raise()
    }

    wrong("is not a pg_cubelet access-method index")
        .hint(
            "name one of: SELECT c.oid::pg_catalog.regclass FROM \
             pg_catalog.pg_class AS c JOIN pg_catalog.pg_am AS a ON \
             a.oid = c.relam WHERE a.amname = 'cubelet'",
        )
        .raise()
}

/// Rebuilds that give up on a lock after which a round starts no
/// more: each may have kept every other table's waiting for minutes.
/// Those not reached come in the next round, before any that failed.
pub(crate) const GIVE_UPS_PER_ROUND: u32 = 3;

pub(super) const ACCESS_SHARE: pg_sys::LOCKMODE =
    pg_sys::AccessShareLock as pg_sys::LOCKMODE;

/// `idx` under `AccessShareLock`; errors naming `func` unless it is a
/// pg_cubelet index, rather than silently doing nothing.
pub(crate) fn open_native(
    idx: &PgRelation,
    func: &str,
) -> OpenIndex {
    idx.is_index()
        .then(|| OpenIndex::open(idx.oid(), ACCESS_SHARE))
        .flatten()
        .unwrap_or_else(|| not_am_index(idx, func))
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
    /// Whether the worker rebuilds an index of its size
    /// ([`RebuildSizes::allow`]).
    allowed: bool,
}

/// An index that grew to where a rebuild is due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Grown {
    Rebuild,
    /// Larger than the worker rebuilds: the owner's to do.
    TooLarge,
}

impl Grown {
    fn of(allowed: bool) -> Self {
        if allowed {
            Grown::Rebuild
        } else {
            Grown::TooLarge
        }
    }
}

impl FlatGrowth {
    /// Whether a round schedules the index, which nobody asked it
    /// to: only on both counts.
    pub(crate) fn schedules(self) -> bool {
        self.outgrown && self.counted == Some(true)
    }

    /// Whether the index is due for a rebuild once scheduled: not
    /// before the first count, which keeps rebuilds that stay flat a
    /// threshold's worth of inserts apart whatever the statistics
    /// say, nor against the second.
    pub(crate) fn grown(self) -> Option<Grown> {
        (self.outgrown && self.counted != Some(false))
            .then(|| Grown::of(self.allowed))
    }

    /// Whether a round schedules the index and rebuilds it too.
    pub(crate) fn rebuilds_unasked(self) -> bool {
        self.schedules() && self.allowed
    }
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: whether the next [`flat_growth`] fails, for a
    /// reason that passes.
    pub(crate) static TEST_FAIL_ONCE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// `None` unless `index` is a flat index this build reads.
pub(crate) fn flat_growth(index: Index) -> Option<FlatGrowth> {
    #[cfg(feature = "pg_test")]
    if TEST_FAIL_ONCE.take() {
        errors::SqlError::new(
            PgSqlErrorCode::ERRCODE_IO_ERROR,
            "a read that fails once",
        )
        .raise()
    }

    metapage::peek_flat_rows(index).map(|rows| growth_of(index, rows))
}

/// [`flat_growth`] of a flat index that has `rows`.
fn growth_of(
    index: Index,
    rows: FlatRows,
) -> FlatGrowth {
    let rebuilds_under = options::effective(index).small_n_threshold;
    let vectors = vectors_by_statistics(index);
    let now = u64::from(rows.built) + u64::from(rows.inserted);

    FlatGrowth {
        outgrown: outgrew(rows, rebuilds_under),
        counted: vectors.map(|v| holds_lists(v, rebuilds_under)),
        allowed: RebuildSizes::current().allow(rows_read(
            now,
            vectors,
            nulls_known(index),
        )),
    }
}

/// Whether the statistics tell how many of the column's rows are
/// NULL: else [`vectors_by_statistics`] counts those as vectors.
fn nulls_known(index: Index) -> bool {
    pg::null_fraction(index.table_oid(), index.vector_attnum())
        .is_some()
}

/// The rows of `index`'s table with a vector, by its statistics.
/// `None` without a row count. A column without statistics (`SET
/// STATISTICS 0` keeps none) counts as all vectors: the index's own
/// count still spaces the rebuilds.
fn vectors_by_statistics(index: Index) -> Option<f64> {
    let table = index.table_oid();
    let nulls = pg::null_fraction(table, index.vector_attnum());

    pg::row_estimate(table)
        .map(|rows| rows * (1.0 - nulls.unwrap_or(0.0)))
}

/// The rows an index holds: those it `counted`, among them rows
/// deleted or rolled back since, or fewer by the statistics.
fn rows_held(
    counted: u64,
    vectors: Option<f64>,
) -> u64 {
    vectors.map_or(counted, |vectors| counted.min(vectors as u64))
}

/// The rows whose vectors a rebuild reads of an index that `counted`
/// its own: by the statistics, the zero vectors too that a cosine
/// index leaves out. Without `nulls_known`, [`rows_held`]: a column
/// of NULLs is read for nothing.
fn rows_read(
    counted: u64,
    vectors: Option<f64>,
    nulls_known: bool,
) -> u64 {
    match vectors {
        Some(vectors) if nulls_known => vectors as u64,
        _ => rows_held(counted, vectors),
    }
}

/// Whether `index`, built with lists, has grown past a size of
/// `cubelet.auto_rebuild_at` since ([`RebuildSizes::passed`]).
fn list_growth(
    index: Index,
    meta: &metapage::MetaPage,
) -> Option<Grown> {
    #[cfg(feature = "pg_test")]
    if test_marked(index) {
        return Some(Grown::Rebuild);
    }
    let sizes = RebuildSizes::current();
    let built = u64::from(meta.total_vectors);
    let inserted =
        u64::from(metapage::read_inserted_count_fresh(index));
    let counted = built + inserted;
    let vectors = vectors_by_statistics(index);

    sizes.passed(built, rows_held(counted, vectors)).then(|| {
        let read = rows_read(counted, vectors, nulls_known(index));

        Grown::of(sizes.allow(read))
    })
}

/// TEST-ONLY: whether `tests::owe` marked this file of `index` as one
/// that grew past a size, which takes a large table.
#[cfg(feature = "pg_test")]
fn test_marked(index: Index) -> bool {
    // Read-only, as a round of nothing takes no transaction id; with
    // a snapshot that sees what the test wrote.
    pg::with_new_snapshot(|| {
        crate::spi::read_one::<bool>(
            r#"
                SELECT EXISTS (
                    SELECT 1
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid::OID = $1
                        AND ledger_file = $2
                        AND debt = 1E18
                )
            "#,
            &[index.oid().into(), index.relfilenode().into()],
        )
    })
    .expect("the test's mark")
    .unwrap()
}

/// Asks for a round now (`wake`) if one could schedule `index`, a
/// flat index that has `rows`: the insert that warns calls this,
/// so the rebuild its warning promises does not wait for the
/// worker's nap or respawn. An index with a schedule of its own
/// is not told apart: its round may rebuild nothing. Returns whether
/// the worker rebuilds an index of its size, once the statistics
/// have caught up.
pub(crate) fn wake_for_outgrown(
    index: Index,
    rows: FlatRows,
) -> bool {
    if !crate::gucs::AUTO_MAINTAIN.get() || index.is_temporary() {
        return false;
    }
    let growth = growth_of(index, rows);
    if growth.rebuilds_unasked() {
        crate::worker::wake::request_round();
    }

    growth.allowed
}

/// Whether inserts grew a flat index to twice the threshold its
/// metapage has, where an insert first warns, and to the one a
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

/// Whether a table of about `vectors` rows with a vector (a build
/// passes over the others) holds enough for a build under
/// `small_n_threshold` to make lists (`build::plan_calibration`).
fn holds_lists(
    vectors: f64,
    small_n_threshold: u32,
) -> bool {
    vectors >= 1.0 && vectors >= f64::from(small_n_threshold)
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
        Drift, FlatGrowth, FlatRows, Grown, drift_from_counts,
        holds_lists, outgrew, rows_held, rows_read,
    };

    #[test]
    fn a_table_holds_lists_by_its_rows_with_a_vector() {
        assert!(holds_lists(1_000.0, 1_000));
        assert!(!holds_lists(999.0, 1_000));
        // No rows build flat under any threshold.
        assert!(holds_lists(1.0, 0));
        assert!(!holds_lists(0.0, 0));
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
        let growth = |outgrown, counted| FlatGrowth {
            outgrown,
            counted,
            allowed: true,
        };
        let rebuild = Some(Grown::Rebuild);
        assert!(growth(true, Some(true)).schedules());
        assert!(!growth(true, None).schedules());
        assert!(!growth(true, Some(false)).schedules());
        assert!(!growth(false, Some(true)).schedules());

        assert_eq!(growth(true, Some(true)).grown(), rebuild);
        assert_eq!(growth(true, None).grown(), rebuild);
        assert_eq!(growth(true, Some(false)).grown(), None);
        assert_eq!(growth(false, Some(true)).grown(), None);

        // Too large to rebuild, it is scheduled to be warned of.
        let large = FlatGrowth {
            allowed: false,
            ..growth(true, Some(true))
        };
        assert_eq!(large.grown(), Some(Grown::TooLarge));
        assert!(large.schedules() && !large.rebuilds_unasked());
        assert!(growth(true, Some(true)).rebuilds_unasked());
    }

    /// Deleted rows are in the index's count until its next build.
    #[test]
    fn an_index_holds_no_more_rows_than_the_statistics_say() {
        assert_eq!(rows_held(100, None), 100);
        assert_eq!(rows_held(100, Some(40.5)), 40);
        assert_eq!(rows_held(100, Some(400.0)), 100);
        // Zero vectors, say, which a rebuild reads all the same.
        assert_eq!(rows_read(100, Some(400.0), true), 400);
        assert_eq!(rows_read(100, Some(40.5), true), 40);
        // Or NULLs, which it does not.
        assert_eq!(rows_read(100, Some(400.0), false), 100);
        assert_eq!(rows_read(100, None, false), 100);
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
