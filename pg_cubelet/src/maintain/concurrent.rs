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
//! An index of an older format is rebuilt the same way, always
//! `CONCURRENTLY`, whatever `cubelet.maintain_concurrently` says,
//! but in a background worker of its own (`crate::rebuilder`), as
//! it waits for older transactions without a limit: the worker
//! [`pick_stale`]s, the child runs [`rebuild_stale_in_child`].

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

    /// How many times in a row `index`'s rebuild failed.
    pub(crate) fn failures(
        &self,
        index: pg_sys::Oid,
    ) -> u32 {
        self.failed.get(&index).map_or(0, |f| f.0)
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

/// The longest a stale rebuild waits for its locks before it
/// starts, in ms: a table locked by another command is skipped
/// into [`StaleBackoff`] before anything is built.
const STALE_LOCK_PROBE_MS: i32 = 5_000;

/// The parent's half of the stale pass: records how `finished`, the
/// index the last child rebuilt, ended (its oid still there: it
/// failed; a rebuild swaps in a new one), then picks the next stale
/// index outside its retry delay. Returns how many stale indexes
/// are listed, which keeps the worker from an idle exit, and the
/// pick. Call it in a transaction, with `cubelet.auto_reindex` on.
pub(crate) fn pick_stale(
    finished: Option<pg_sys::Oid>,
    backoff: &mut StaleBackoff,
) -> (u32, Option<Due>) {
    if let Some(index) = finished {
        if schedule::due(index).is_some() {
            backoff.failed(index);
        } else {
            backoff.succeeded(index);
        }
    }
    let listed = reindex::stale_for_worker();
    backoff.retain_listed(&listed);
    let pending = listed.len() as u32;
    let pick = listed
        .into_iter()
        .filter(|index| !backoff.waiting(*index))
        .find_map(schedule::due);

    (pending, pick)
}

/// The child's half: rebuilds `index` with `REINDEX INDEX
/// CONCURRENTLY` as its table's owner, after `failures` failed
/// tries. Its locks are waited for at most [`STALE_LOCK_PROBE_MS`];
/// then nothing caps the wait for older transactions, which would
/// throw the built copy away. A skip or a failure is a WARNING
/// with the retry delay the parent then records. Call it outside a
/// transaction.
pub(crate) fn rebuild_stale_in_child(
    index: pg_sys::Oid,
    failures: u32,
) {
    let due = BackgroundWorker::transaction(AssertUnwindSafe(|| {
        schedule::due(index)
    }));
    // Dropped since the parent picked it.
    let Some(due) = due else {
        return;
    };
    let delay = retry_delay(failures.saturating_add(1)).as_secs();
    if let Err(message) = probe_locks(&due) {
        warning!(
            "pg_cubelet: the stale index {} was not rebuilt: \
             another command holds its table ({message}); the next \
             try is in {delay} s",
            due.qualified()
        );

        return;
    }
    BackgroundWorker::transaction(|| {
        Spi::run(
            "SELECT pg_catalog.set_config('lock_timeout', '0', \
             FALSE)",
        )
        .expect("pg_cubelet: clearing lock_timeout failed")
    });
    if let Err(failed) = rebuild(&due) {
        warning!(
            "pg_cubelet: rebuilding the stale index {} failed: {}; \
             the next try is in {delay} s, or run {} as the table's \
             owner, or SELECT * FROM \
             cubelet.reindex_native_indexes()",
            due.qualified(),
            failed.message,
            due.statement()
        );
    }
}

/// Takes the locks `due`'s REINDEX starts with, waiting at most
/// [`STALE_LOCK_PROBE_MS`], and gives them back. A waiter, not
/// `NOWAIT`: autovacuum cancels itself for one. A cancel or a
/// termination is raised again.
fn probe_locks(due: &Due) -> Result<(), String> {
    const LOCK: pg_sys::LOCKMODE =
        pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;

    BackgroundWorker::transaction(AssertUnwindSafe(|| {
        guard::isolated_unless(
            || {
                Spi::run(&format!(
                    "SET LOCAL lock_timeout = {STALE_LOCK_PROBE_MS}"
                ))
                .expect("pg_cubelet: setting lock_timeout failed");
                crate::pg::lock_relation(due.table(), LOCK);
                crate::pg::lock_relation(due.index_relid(), LOCK);
            },
            guard::Caught::ends_the_call,
        )
    }))
    .map_err(|caught| caught.message)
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
/// [`DROP_LOCK_WAIT_MS`] for a lock, but none on a table in `busy`,
/// whose stale rebuild drops its own. A failed drop is a WARNING,
/// retried next round, and skips its table's other copies. Call it
/// outside a transaction; an ERROR outside a drop ends the worker,
/// so `lock_timeout` needs no reset on that path.
pub(crate) fn drop_dead_copies(busy: &[pg_sys::Oid]) {
    let mut dead = BackgroundWorker::transaction(|| {
        let (stale, leftovers) = if crate::gucs::AUTO_REINDEX.get() {
            (reindex::stale_for_worker(), reindex::stale_leftovers())
        } else {
            (Vec::new(), Vec::new())
        };

        schedule::dead_copies(&stale, &leftovers)
    });
    dead.retain(|copy| !busy.contains(&copy.table()));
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
}

/// Rebuilds `due`'s index, drops what a failure leaves and records
/// the outcome in its schedule, if it has one.
fn rebuild(due: &Due) -> Result<(), Failed> {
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
            Failed { message }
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

        return Err(Failed { message });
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
