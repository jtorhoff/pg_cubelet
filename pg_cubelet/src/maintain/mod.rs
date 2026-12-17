//! Index maintenance: reading an index's state ([`inspect`]),
//! rebuilding indexes of an older format ([`reindex`]) and the
//! worker-driven schedule ([`schedule`]): a threshold-gated
//! `REINDEX INDEX`, of scheduled indexes only, and the rebuilds of
//! indexes of an older format ([`pick_stale`]).
//!
//! ## Schedule
//! `cubelet.index_maintenance` is keyed by the index oid. Each round
//! the worker calls [`due_round`] and rebuilds what it returns
//! `CONCURRENTLY` ([`concurrent`]); with
//! `cubelet.maintain_concurrently` off it calls [`run_round`], whose
//! plain REINDEX runs in a function, where CONCURRENTLY cannot, so
//! it blocks writes. Then it drops the dead copies of scheduled
//! and, with `cubelet.auto_reindex`, stale indexes a failed or
//! cut-short `REINDEX CONCURRENTLY` left ([`drop_dead_copies`]).
//!
//! ## Stale indexes
//! With `cubelet.auto_reindex` on, the worker also rebuilds every
//! index of an older on-disk format, scheduled or not: it picks one
//! ([`pick_stale`]) and a background worker of its own
//! (`crate::rebuilder`) runs its `REINDEX INDEX CONCURRENTLY`
//! ([`rebuild_stale_in_child`]), one at a time per database, while
//! the rounds go on and leave its table alone. Inserts skip such an
//! index meanwhile (`engine::metapage`).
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
pub(crate) mod reindex;
mod schedule;

#[cfg(feature = "pg_test")]
pub(crate) use self::schedule::dead_copies;
pub(crate) use self::{
    carry::{note_concurrent_copy, take_concurrent_copies},
    concurrent::{
        StaleBackoff, Then, drop_dead_copies, pick_stale,
        rebuild_all, rebuild_stale_in_child,
    },
    inspect::{index_calibration, index_drift, index_format},
    reindex::reindex_native_indexes,
    schedule::{
        Due, due_round, maintenance_status, run_round,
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

/// What these readers get from block 0: the metapage, or for an
/// older layout tag only what it stores
/// (`metapage::read_or_older_tag`).
pub(super) type Meta = Result<metapage::MetaPage, metapage::OlderTag>;

/// [`open_native`] and the metapage, warning if the index is offline.
pub(super) fn require_native_index(
    idx: &PgRelation,
    func: &'static str,
) -> (OpenIndex, Meta) {
    let open = open_native(idx, func);
    let meta = metapage::read_or_older_tag(open.index());
    warn_if_offline(open.index(), &meta, func);

    (open, meta)
}

/// An offline index (older format) still gets answers, with a
/// WARNING; once per backend, index and `site`, since the worker asks
/// every round.
pub(super) fn warn_if_offline(
    index: Index,
    meta: &Meta,
    site: &'static str,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<(u32, &'static str)>> =
            RefCell::new(HashSet::new());
    }
    let stored = match meta {
        Ok(meta) => meta.stored(),
        Err(older) => older.stored(),
    };

    if stored.is_older()
        && WARNED.with_borrow_mut(|w| {
            w.insert((index.oid().to_u32(), site))
        })
    {
        metapage::warn_old_format(index, stored);
    }
}

/// [`Drift::Counted`] with `total = total_vectors + inserted` and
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

    Drift::Counted {
        inserted,
        total,
        fraction,
    }
}

/// How far inserts have moved an index from its build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Drift {
    /// An older layout tag: no count is decoded, and drift 1.0 so
    /// that scheduled maintenance rebuilds it whatever its threshold.
    OlderTag,
    Counted {
        inserted: i64,
        total: i64,
        fraction: f64,
    },
}

impl Drift {
    /// `(inserted_since_build, total, drift_fraction)` as SQL
    /// reports them.
    pub(super) fn columns(self) -> (Option<i64>, Option<i64>, f64) {
        match self {
            Self::OlderTag => (None, None, 1.0),
            Self::Counted {
                inserted,
                total,
                fraction,
            } => (Some(inserted), Some(total), fraction),
        }
    }
}

pub(super) fn compute_drift(
    index: Index,
    meta: &Meta,
) -> Drift {
    let Ok(meta) = meta else {
        return Drift::OlderTag;
    };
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
        Drift::Counted {
            inserted,
            total,
            fraction,
        }
    }

    #[test]
    fn drift_from_counts_build_1000_insert_300() {
        let (Some(inserted), Some(total), drift_fraction) =
            drift_from_counts(1000, 300).columns()
        else {
            panic!("counted drift has counts");
        };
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

    #[test]
    fn drift_columns_are_null_counts_and_full_drift_for_an_older_tag()
    {
        assert_eq!(Drift::OlderTag.columns(), (None, None, 1.0));
        assert_eq!(
            counted(3, 10, 0.3).columns(),
            (Some(3), Some(10), 0.3)
        );
    }
}
