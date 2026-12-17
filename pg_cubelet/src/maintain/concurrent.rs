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

use std::{
    collections::HashMap,
    panic::AssertUnwindSafe,
    time::{Duration, Instant},
};

use pgrx::{bgworkers::BackgroundWorker, prelude::*, spi::Spi};

use super::{
    reindex,
    schedule::{self, Due},
};
use crate::{guard, top_level::run_top_level};

/// Rebuilds each index of `due`; returns how many succeeded. Call
/// it outside a transaction.
pub(crate) fn rebuild_all(due: Vec<Due>) -> u32 {
    due.iter().map(|d| u32::from(rebuild(d).is_ok())).sum()
}

/// The first retry delay of a stale index whose rebuild failed; it
/// doubles per failure, up to [`MAX_RETRY`].
const FIRST_RETRY: Duration = Duration::from_secs(60);
const MAX_RETRY: Duration = Duration::from_secs(3600);

/// Stale indexes whose rebuild failed, with their failures and when
/// the worker tries them again: a rebuild that cannot succeed must
/// not be retried every naptime, each try waiting out the table's
/// transactions.
pub(crate) struct StaleBackoff {
    failed: HashMap<pg_sys::Oid, (u32, Instant)>,
}

impl StaleBackoff {
    pub(crate) fn new() -> Self {
        Self {
            failed: HashMap::new(),
        }
    }

    fn waiting(
        &self,
        index: pg_sys::Oid,
    ) -> bool {
        self.failed
            .get(&index)
            .is_some_and(|(_, retry_at)| Instant::now() < *retry_at)
    }

    /// Records a failure; the delay before the next try.
    fn failed(
        &mut self,
        index: pg_sys::Oid,
    ) -> Duration {
        let failures = self.failed.get(&index).map_or(0, |f| f.0) + 1;
        let delay = FIRST_RETRY
            .saturating_mul(1 << (failures - 1).min(16))
            .min(MAX_RETRY);
        self.failed
            .insert(index, (failures, Instant::now() + delay));

        delay
    }
}

/// Rebuilds one index of an older format that `tried` (this round's
/// due rebuilds) did not, with `REINDEX INDEX CONCURRENTLY` as its
/// table's owner: at most one per round, so a database rebuilds one
/// at a time and the worker sees its signals between rebuilds. A
/// failure is a WARNING and a [`StaleBackoff`] delay. Returns the
/// stale indexes still waiting plus the one rebuilt, so a worker with
/// work does not idle-exit. Call it outside a
/// transaction, with `cubelet.auto_reindex` on.
pub(crate) fn rebuild_stale(
    tried: &[pg_sys::Oid],
    backoff: &mut StaleBackoff,
) -> u32 {
    let listed =
        BackgroundWorker::transaction(reindex::stale_for_worker);
    backoff.failed.retain(|index, _| listed.contains(index));
    let mut pending = listed.len() as u32;
    for index in listed {
        if tried.contains(&index) || backoff.waiting(index) {
            continue;
        }
        let due =
            BackgroundWorker::transaction(AssertUnwindSafe(|| {
                schedule::due(index)
            }));
        // Dropped since the listing.
        let Some(due) = due else {
            pending -= 1;
            continue;
        };
        match rebuild(&due) {
            Ok(()) => {
                backoff.failed.remove(&index);

                return pending;
            }
            Err(message) => {
                let delay = backoff.failed(index);
                warning!(
                    "pg_cubelet: rebuilding the stale index {} \
                     failed: {message}; the next try is in {} s, or \
                     run {} as the table's owner, or SELECT * FROM \
                     cubelet.reindex_native_indexes()",
                    due.qualified(),
                    delay.as_secs(),
                    due.statement()
                );

                return pending;
            }
        }
    }

    pending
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
    let dead = BackgroundWorker::transaction(|| {
        let stale = if crate::gucs::AUTO_REINDEX.get() {
            reindex::stale_for_worker()
        } else {
            Vec::new()
        };

        schedule::dead_copies(&stale)
    });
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

/// Rebuilds `due`'s index, drops what a failure leaves and records
/// the outcome in its schedule, if it has one. `Err`: why it failed.
fn rebuild(due: &Due) -> Result<(), String> {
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

        return Err(message);
    }

    failure.map_or(Ok(()), Err)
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
