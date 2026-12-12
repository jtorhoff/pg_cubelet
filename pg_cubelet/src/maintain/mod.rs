//! Index maintenance: reading an index's state ([`inspect`]),
//! rebuilding indexes of an older format ([`reindex`]) and the
//! worker-driven schedule ([`schedule`]), an opt-in, threshold-gated
//! `REINDEX INDEX` (blocking; CIC/RIC stays rejected, see
//! `engine::vacuum`).
//!
//! ## Schedule
//! `cubelet.index_maintenance` is keyed by the index oid; the worker
//! calls [`run_round`] once per round.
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
//! `cubelet.maintenance_max_attempts` consecutive failures park the
//! schedule; `schedule_maintenance` again unparks it. A schedule
//! whose index is gone is purged with a WARNING.

#![forbid(unsafe_code)]

mod inspect;
pub(crate) mod reindex;
mod schedule;

pub(crate) use self::{
    inspect::{index_calibration, index_drift, index_format},
    reindex::reindex_native_indexes,
    schedule::{maintenance_status, run_round, schedule_maintenance},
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

/// [`open_native`] and the metapage, warning if the index is offline.
pub(super) fn require_native_index(
    idx: &PgRelation,
    func: &'static str,
) -> (OpenIndex, metapage::MetaPage) {
    let open = open_native(idx, func);
    let meta = metapage::read(open.index());
    warn_if_offline(open.index(), &meta, func);
    (open, meta)
}

/// An offline index (older format) still gets answers, with a
/// WARNING; once per backend, index and `site`, since the worker asks
/// every round.
pub(super) fn warn_if_offline(
    index: Index,
    meta: &metapage::MetaPage,
    site: &'static str,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<(u32, &'static str)>> =
            RefCell::new(HashSet::new());
    }
    if meta.needs_reindex()
        && WARNED.with_borrow_mut(|w| {
            w.insert((index.oid().to_u32(), site))
        })
    {
        metapage::warn_old_format(index, meta.stored());
    }
}

/// `(inserted, total, inserted / total)` with `total = total_vectors
/// + inserted`. Pure, for plain `#[test]`s.
fn drift_from_counts(
    total_vectors: u32,
    inserted_since_build: u32,
) -> (i64, i64, f64) {
    let inserted = inserted_since_build as i64;
    let total = total_vectors as i64 + inserted;
    let drift_fraction = if total == 0 {
        0.0
    } else {
        inserted as f64 / total as f64
    };
    (inserted, total, drift_fraction)
}

pub(super) fn compute_drift(
    index: Index,
    meta: &metapage::MetaPage,
) -> (i64, i64, f64) {
    let inserted = metapage::read_inserted_count_fresh(index);
    drift_from_counts(meta.total_vectors, inserted)
}

#[cfg(test)]
mod tests {
    use super::drift_from_counts;

    #[test]
    fn drift_from_counts_build_1000_insert_300() {
        let (inserted, total, drift_fraction) =
            drift_from_counts(1000, 300);
        assert_eq!(inserted, 300);
        assert_eq!(total, 1300);
        assert!(
            (drift_fraction - 300.0 / 1300.0).abs() < 1e-9,
            "drift_fraction = {drift_fraction}"
        );
        assert!((drift_fraction - 0.230769).abs() < 1e-5);
    }

    #[test]
    fn drift_from_counts_no_inserts_is_zero_drift() {
        assert_eq!(drift_from_counts(1000, 0), (0, 1000, 0.0));
    }

    #[test]
    fn drift_from_counts_empty_index_is_zero_drift_not_nan() {
        // An empty index must not divide by zero.
        assert_eq!(drift_from_counts(0, 0), (0, 0, 0.0));
    }

    #[test]
    fn drift_from_counts_all_inserted_is_full_drift() {
        // An index built empty and filled by inserts keeps
        // `total_vectors` 0: drift is 1.0.
        assert_eq!(drift_from_counts(0, 500), (500, 500, 1.0));
    }
}
