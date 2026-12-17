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
//! scheduled index, or of a stale one (`cubelet.auto_reindex`), a
//! shutdown's or a client's, before the round's stale rebuild.
//! [`rebuild_stale`] rebuilds an index of an older format the same
//! way, always `CONCURRENTLY`, whatever
//! `cubelet.maintain_concurrently` says.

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
        let delay = retry_delay(failures);
        self.failed
            .insert(index, (failures, Instant::now() + delay));

        delay
    }

    /// Forgets the indexes that `listed` no longer holds.
    fn retain_listed(
        &mut self,
        listed: &[pg_sys::Oid],
    ) {
        self.failed.retain(|index, _| listed.contains(index));
    }

    /// `index` was rebuilt: its failures are history.
    fn succeeded(
        &mut self,
        index: pg_sys::Oid,
    ) {
        self.failed.remove(&index);
    }
}

/// The wait after `failures` failures in a row: [`FIRST_RETRY`],
/// doubling, up to [`MAX_RETRY`].
fn retry_delay(failures: u32) -> Duration {
    FIRST_RETRY
        .saturating_mul(1 << (failures - 1).min(16))
        .min(MAX_RETRY)
}

/// The longest a stale rebuild waits for a lock or for the
/// transactions on its table, in ms. Without a limit a transaction
/// left open on the table (or a `LOCK TABLE`) holds the worker, and
/// every other table's rebuilds, for as long as it lasts. Past it
/// the rebuild fails, into [`StaleBackoff`].
const STALE_LOCK_WAIT_MS: i32 = 300_000;

/// Rebuilds one index of an older format that `tried` (this round's
/// due rebuilds) did not, with `REINDEX INDEX CONCURRENTLY` as its
/// table's owner, waiting at most [`STALE_LOCK_WAIT_MS`] for a lock:
/// at most one per round, so a database rebuilds one at a time and
/// the worker sees its signals between rebuilds. A failure is a
/// WARNING and a [`StaleBackoff`] delay; a rebuild a client
/// cancelled is a LOG and no delay. Returns how many stale indexes
/// were listed and still exist, the one rebuilt included: with
/// some waiting, the worker does not idle-exit. Call it outside a
/// transaction, with `cubelet.auto_reindex` on.
pub(crate) fn rebuild_stale(
    tried: &[pg_sys::Oid],
    backoff: &mut StaleBackoff,
) -> u32 {
    let listed =
        BackgroundWorker::transaction(reindex::stale_for_worker);
    backoff.retain_listed(&listed);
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
        cap_lock_timeout(STALE_LOCK_WAIT_MS);
        let outcome = rebuild(&due);
        reset_lock_timeout();
        match outcome {
            Ok(()) => backoff.succeeded(index),
            Err(failed) if failed.cancelled => log!(
                "pg_cubelet: rebuilding the stale index {} was \
                 cancelled; the next round tries again",
                due.qualified()
            ),
            Err(failed) => {
                let delay = backoff.failed(index);
                warning!(
                    "pg_cubelet: rebuilding the stale index {} \
                     failed: {}; the next try is in {} s, or run {} \
                     as the table's owner, or SELECT * FROM \
                     cubelet.reindex_native_indexes()",
                    due.qualified(),
                    failed.message,
                    delay.as_secs(),
                    due.statement()
                );
            }
        }

        return pending;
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

/// Drops the dead copies of the scheduled and the stale indexes
/// ([`schedule::dead_copies`]), each waiting at most
/// [`DROP_LOCK_WAIT_MS`] for a lock. A failed drop is a WARNING,
/// retried next round, and skips its table's other copies. Call it
/// outside a transaction; an ERROR outside a drop ends the worker,
/// so `lock_timeout` needs no reset on that path.
pub(crate) fn drop_dead_copies() {
    let dead = BackgroundWorker::transaction(|| {
        let (stale, leftovers) = if crate::gucs::AUTO_REINDEX.get() {
            (reindex::stale_for_worker(), reindex::stale_leftovers())
        } else {
            (Vec::new(), Vec::new())
        };

        schedule::dead_copies(&stale, &leftovers)
    });
    if dead.is_empty() {
        return;
    }
    cap_lock_timeout(DROP_LOCK_WAIT_MS);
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
    reset_lock_timeout();
}

/// Caps this session's `lock_timeout` at `limit_ms`: a smaller
/// setting stays. [`reset_lock_timeout`] ends it. Call it outside a
/// transaction.
fn cap_lock_timeout(limit_ms: i32) {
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
                                    > {limit_ms}
                                    THEN {limit_ms}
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
}

/// RESET, not the old value: that would pin it as a session SET,
/// which a reload of the configuration does not change.
fn reset_lock_timeout() {
    BackgroundWorker::transaction(|| {
        Spi::run("RESET lock_timeout")
            .expect("pg_cubelet: resetting lock_timeout failed")
    });
}

/// Why a rebuild failed.
struct Failed {
    message: String,
    /// A client cancelled it (`pg_cancel_backend`): no defect of the
    /// index. A `statement_timeout` is not that.
    cancelled: bool,
}

/// Rebuilds `due`'s index, drops what a failure leaves and records
/// the outcome in its schedule, if it has one.
fn rebuild(due: &Due) -> Result<(), Failed> {
    let failure = run_top_level(&due.statement(), due.owner())
        .err()
        .map(|caught| {
            let cancelled = caught.code
                == PgSqlErrorCode::ERRCODE_QUERY_CANCELED
                && caught.message.contains("user request");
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
            Failed { message, cancelled }
        });
    // Unrecorded, a failing rebuild would never park: retry once,
    // as a failure.
    if let Err(e) = bookkeeping(due, || {
        schedule::settle(
            due,
            failure.as_ref().map(|f| f.message.as_str()),
        )
    }) {
        let message = match &failure {
            Some(f) => {
                format!("{}; recording it failed: {e}", f.message)
            }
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

        return Err(Failed {
            message,
            cancelled: false,
        });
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_delay_doubles_from_a_minute_up_to_an_hour() {
        let secs: Vec<u64> = (1..=8)
            .map(|failures| retry_delay(failures).as_secs())
            .collect();
        assert_eq!(secs, [60, 120, 240, 480, 960, 1920, 3600, 3600]);
        // No overflow however long it has failed.
        assert_eq!(retry_delay(100), MAX_RETRY);
        assert_eq!(retry_delay(u32::MAX), MAX_RETRY);
    }

    #[test]
    fn a_failed_index_waits_until_it_succeeds_or_is_gone() {
        let (a, b) =
            (pg_sys::Oid::from(1u32), pg_sys::Oid::from(2u32));
        let mut backoff = StaleBackoff::new();
        assert!(!backoff.waiting(a));

        assert_eq!(backoff.failed(a), FIRST_RETRY);
        assert!(backoff.waiting(a) && !backoff.waiting(b));
        assert_eq!(backoff.failed(a), FIRST_RETRY * 2);

        // Rebuilt: a later failure starts again.
        backoff.succeeded(a);
        assert!(!backoff.waiting(a));
        assert_eq!(backoff.failed(a), FIRST_RETRY);

        // Gone from the listing (rebuilt by hand, dropped).
        backoff.failed(b);
        backoff.retain_listed(&[b]);
        assert!(!backoff.waiting(a) && backoff.waiting(b));
        assert_eq!(backoff.failed(a), FIRST_RETRY);
    }
}
