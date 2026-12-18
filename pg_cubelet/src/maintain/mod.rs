//! Index maintenance: reading an index's state ([`inspect`]) and the
//! worker-driven schedule ([`schedule`]): a threshold-gated
//! `REINDEX INDEX`, of scheduled indexes only.
//!
//! ## Outgrown flat indexes
//! A flat index scores every row, and an insert cannot rebuild it
//! (`engine::insert`). Once inserts have grown one to twice its
//! `small_n_threshold`, a round schedules it at the default drift
//! threshold, which its drift is past by then: the same round
//! rebuilds it into lists, and it stays scheduled.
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
//! ## Drift
//! [`index_drift`] works on any pg_cubelet index:
//! `inserted_since_build / (total_vectors + inserted_since_build)`,
//! the counter read fresh (`metapage::read_inserted_count_fresh`:
//! inserts never invalidate the cached metapage).
//!
//! The counter can overcount (an aborted insert's bump survives, see
//! `engine::insert`). That errs towards maintaining sooner, and the
//! REINDEX it triggers resets it, so no separate recount is kept.
//!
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

mod carry;
mod concurrent;
mod inspect;
mod schedule;

pub(crate) use self::{
    carry::{note_concurrent_copy, take_concurrent_copies},
    concurrent::{drop_dead_copies, rebuild_all},
    inspect::{index_calibration, index_drift, index_format},
    schedule::{
        due_round, maintenance_status, run_round,
        schedule_maintenance,
    },
};

use pgrx::{PgRelation, prelude::*};

use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        metapage,
    },
    errors,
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
    use super::{Drift, drift_from_counts};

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
