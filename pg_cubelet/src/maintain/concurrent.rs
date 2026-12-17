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
//! one. [`drop_dead_copies`] drops any other dead copy of a
//! scheduled index (a shutdown's, a client's) after each round's
//! rebuilds.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{bgworkers::BackgroundWorker, prelude::*, spi::Spi};

use super::schedule::{self, Due};
use crate::{guard, top_level::run_top_level};

/// Rebuilds each index of `due`; returns how many succeeded. Call
/// it outside a transaction.
pub(crate) fn rebuild_all(due: Vec<Due>) -> u32 {
    due.iter().map(|d| u32::from(rebuild(d))).sum()
}

/// The longest a drop waits for a lock, in ms: it waits out every
/// transaction on the table, and one left open must not hold up
/// the worker's rounds.
const DROP_LOCK_WAIT_MS: i32 = 5_000;

/// Failed drops after which a round drops no more: a table's owner
/// could otherwise add [`DROP_LOCK_WAIT_MS`] to every round per
/// copy, delaying every other table's rebuilds.
const DROP_FAILURES_PER_ROUND: u32 = 3;

/// Drops the dead copies of the scheduled indexes
/// ([`schedule::dead_copies`]), each waiting at most
/// [`DROP_LOCK_WAIT_MS`] for a lock. A failed drop is a WARNING,
/// retried next round, and skips its table's other copies. Call it
/// outside a transaction; an ERROR outside a drop ends the worker,
/// so `lock_timeout` needs no reset on that path.
pub(crate) fn drop_dead_copies() {
    let dead = BackgroundWorker::transaction(schedule::dead_copies);
    if dead.is_empty() {
        return;
    }
    BackgroundWorker::transaction(|| {
        Spi::run(&format!(
            r#"
                SELECT
                    pg_catalog.set_config(
                        'lock_timeout',
                        (
                            CASE
                                WHEN
                                    s.setting::INTEGER = 0
                                    OR s.setting::INTEGER
                                    > {DROP_LOCK_WAIT_MS}
                                    THEN {DROP_LOCK_WAIT_MS}
                                ELSE s.setting::INTEGER
                            END
                        )::TEXT,
                        FALSE
                    )
                FROM pg_catalog.pg_settings AS s
                WHERE
                    s.name = 'lock_timeout'
            "#
        ))
        .expect("pg_cubelet: capping lock_timeout failed")
    });
    let mut failed: Vec<pg_sys::Oid> = Vec::new();
    for copy in dead {
        if failed.len() as u32 >= DROP_FAILURES_PER_ROUND {
            break;
        }
        if failed.contains(&copy.table()) {
            continue;
        }
        let drop = copy.statement();
        if let Err(e) = run_top_level(&drop, copy.owner()) {
            warning!(
                "pg_cubelet: dropping a dead index copy failed: {}; \
                 the next round retries, or run {drop} as the \
                 table's owner",
                e.message
            );
            failed.push(copy.table());
        }
    }
    // RESET, not the old value: that would pin it as a session
    // SET, which a reload of the configuration does not change.
    BackgroundWorker::transaction(|| {
        Spi::run("RESET lock_timeout")
            .expect("pg_cubelet: resetting lock_timeout failed")
    });
}

fn rebuild(due: &Due) -> bool {
    let failure = run_top_level(&due.statement(), due.owner())
        .err()
        .map(|caught| {
            let mut message = caught.message;
            let drops =
                match bookkeeping(due, || schedule::leftovers(due)) {
                    Ok(drops) => drops,
                    Err(e) => {
                        message.push_str(&format!(
                        "; looking up its leftover copy failed: {e}"
                    ));
                        Vec::new()
                    }
                };
            for drop in drops {
                if let Err(e) = run_top_level(&drop, due.owner()) {
                    warning!(
                        "pg_cubelet: the failed rebuild's copy is \
                         left: {}; run {drop} as the table's owner",
                        e.message
                    );
                    message.push_str(&format!(
                        "; dropping its leftover copy failed: {}",
                        e.message
                    ));
                }
            }
            message
        });
    // Unrecorded, a failing rebuild would never park: retry once,
    // as a failure.
    if let Err(e) =
        bookkeeping(due, || schedule::settle(due, failure.as_deref()))
    {
        let message = match &failure {
            Some(f) => format!("{f}; recording it failed: {e}"),
            None => format!("recording the rebuild failed: {e}"),
        };
        if bookkeeping(due, || schedule::settle(due, Some(&message)))
            .is_err()
        {
            warning!(
                "pg_cubelet: {} is not recorded, so its schedule \
                 will neither count it nor park: {message}; \
                 cubelet.maintenance_status() shows the schedule, \
                 cubelet.doctor() the setup",
                due.statement()
            );
        }

        return false;
    }

    failure.is_none()
}

/// Runs `body` in a transaction of its own; an ERROR in it is a
/// WARNING and its message, so one index's bookkeeping cannot end
/// the round.
fn bookkeeping<R>(
    due: &Due,
    body: impl FnOnce() -> R,
) -> Result<R, String> {
    BackgroundWorker::transaction(AssertUnwindSafe(|| {
        guard::isolated(AssertUnwindSafe(body))
    }))
    .map_err(|caught| {
        warning!(
            "pg_cubelet: maintenance bookkeeping for {} failed: {}",
            due.statement(),
            caught.message
        );
        caught.message
    })
}
