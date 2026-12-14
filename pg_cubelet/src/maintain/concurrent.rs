//! The worker's `REINDEX CONCURRENTLY`, the default
//! (`cubelet.maintain_concurrently`). It cannot run in a function
//! or a transaction, so the round only picks the indexes due
//! ([`super::schedule::due_round`]); after it commits, the worker
//! rebuilds each as a client's top-level statement would run
//! (`crate::top_level`), which also fires the REINDEX trigger that
//! carries the schedule (`super::carry`).
//!
//! A failed rebuild leaves its copy behind, invalid but still
//! written to: [`rebuild_all`] drops it, or every retry would add
//! one.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::bgworkers::BackgroundWorker;

use super::schedule::{self, Due};
use crate::top_level::run_top_level;

/// Rebuilds each index of `due`; returns how many succeeded. Call
/// it outside a transaction.
pub(crate) fn rebuild_all(due: Vec<Due>) -> u32 {
    due.iter().map(|d| u32::from(rebuild(d))).sum()
}

fn rebuild(due: &Due) -> bool {
    let failure = run_top_level(&due.statement(), due.owner)
        .err()
        .map(|caught| {
            let mut message = caught.message;
            for drop in in_transaction(|| schedule::leftovers(due)) {
                if let Err(e) = run_top_level(&drop, due.owner) {
                    message.push_str(&format!(
                        "; dropping its leftover copy failed: {}",
                        e.message
                    ));
                }
            }
            message
        });
    in_transaction(|| schedule::settle(due, failure.as_deref()));
    failure.is_none()
}

fn in_transaction<R>(body: impl FnOnce() -> R) -> R {
    BackgroundWorker::transaction(AssertUnwindSafe(body))
}
