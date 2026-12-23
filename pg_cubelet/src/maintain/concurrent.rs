//! The worker's `REINDEX CONCURRENTLY`, the default
//! (`cubelet.maintain_concurrently`). It cannot run in a function
//! or a transaction, so the round's checks only pick the indexes due
//! ([`super::round::check`]); after them, each committed, the worker
//! rebuilds each as a client's top-level statement would run
//! (`crate::worker::top_level`), and then moves its schedule to the
//! copy ([`super::round::settle`]).
//!
//! A failed rebuild leaves its copy behind, invalid but still
//! written to: [`rebuild_all`] drops it, or every retry would add
//! one. [`drop_dead_copies`] drops any other dead copy of a
//! scheduled index (a shutdown's, a client's) after each round's
//! rebuilds.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{bgworkers::BackgroundWorker, prelude::*, spi::Spi};

use super::{
    carry,
    leftovers::{self, DeadCopy, dead_copies},
    round::{self, Due, is_contention, note_held, unless_held},
    table,
};
use crate::{
    guard::{self, Caught},
    worker::{limit_lock_waits, top_level::run_top_level},
};

/// Rebuilds each index of `due`; returns how many succeeded. Call
/// it outside a transaction.
pub(crate) fn rebuild_all(due: Vec<Due>) -> u32 {
    due.into_iter().map(|d| u32::from(rebuild(d))).sum()
}

/// Runs `body` with the `lock_timeout` the database is set to, capped
/// at `cap_ms` if given, and then the worker's own again. Call it
/// outside a transaction; an ERROR in `body` ends the worker.
fn with_lock_timeout<T>(
    cap_ms: Option<i32>,
    body: impl FnOnce() -> T,
) -> T {
    BackgroundWorker::transaction(|| {
        Spi::run("RESET lock_timeout")
            .expect("pg_cubelet: resetting lock_timeout failed");
        let Some(cap_ms) = cap_ms else {
            return;
        };
        Spi::run_with_args(
            r#"
                SELECT pg_catalog.set_config('lock_timeout',
                    (CASE WHEN s.setting::INTEGER = 0
                    OR s.setting::INTEGER > $1 THEN $1
                    ELSE s.setting::INTEGER END)::TEXT, FALSE)
                FROM pg_catalog.pg_settings AS s
                WHERE
                    s.name = 'lock_timeout'
            "#,
            &[cap_ms.into()],
        )
        .expect("pg_cubelet: capping lock_timeout failed")
    });
    let out = body();
    BackgroundWorker::transaction(limit_lock_waits);

    out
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
/// ([`dead_copies`]), each waiting at most
/// [`DROP_LOCK_WAIT_MS`] for a lock. A failed drop is a WARNING,
/// retried next round, and skips its table's other copies. Call it
/// outside a transaction.
pub(crate) fn drop_dead_copies() {
    let dead = BackgroundWorker::transaction(|| {
        unless_held(None, dead_copies)
    })
    .unwrap_or_default();
    if dead.is_empty() {
        return;
    }
    with_lock_timeout(Some(DROP_LOCK_WAIT_MS), || drop_each(dead));
}

fn drop_each(dead: Vec<DeadCopy>) {
    let mut failed: Vec<pg_sys::Oid> = Vec::new();
    for copy in dead {
        if failed.len() as u32 >= DROP_FAILURES_PER_ROUND {
            break;
        }
        if failed.contains(&copy.table()) {
            continue;
        }
        let drop = copy.statement();
        if let Err(e) = run_top_level(drop, copy.owner()) {
            warning!(
                "pg_cubelet: dropping a dead index copy failed: {}; \
                 the next round retries, or run {drop} as the \
                 table's owner",
                e.message
            );
            failed.push(copy.table());
        }
    }
}

fn rebuild(due: Due) -> bool {
    // `bookkeeping` reports an error: the next round asks.
    let goes_on = bookkeeping(&due, || {
        let still_due = round::still_due(&due);
        if still_due {
            table::note_rebuild(
                due.index_relid,
                Some((due.table_relid, &due.name)),
            );
        }

        still_due
    });
    if !goes_on.unwrap_or(false) {
        return false;
    }
    let failure = with_lock_timeout(None, || {
        run_top_level(due.statement(), due.owner())
    })
    .err()
    .map(|caught| {
        let mut message = caught.message;
        with_lock_timeout(Some(DROP_LOCK_WAIT_MS), || {
            drop_leftovers(&due, &mut message)
        });

        message
    });

    settle(due, failure)
}

/// Drops the copies the failed rebuild of `due` left, and adds to its
/// `message` what comes of it.
fn drop_leftovers(
    due: &Due,
    message: &mut String,
) {
    let drops = match bookkeeping(due, || leftovers::leftovers(due)) {
        Ok(drops) => drops,
        Err(e) => {
            message.push_str(&format!(
                "; looking up its leftover copy failed: {}",
                e.message
            ));

            return;
        }
    };
    for drop in drops {
        if let Err(e) = run_top_level(&drop, due.owner()) {
            warning!(
                "pg_cubelet: the failed rebuild's copy is left: {}; \
                 a later round drops it, or run {drop} as the \
                 table's owner",
                e.message
            );
            message.push_str(&format!(
                "; dropping its leftover copy failed: {}",
                e.message
            ));
        }
    }
}

/// Records how the rebuild of `due` ended (`failure`: its message)
/// and moves its schedule to the copy. True for a rebuild that
/// succeeded. While another transaction holds the schedule nothing is
/// recorded, and a failure is only in the server log. After a success
/// a later round, of this worker or the next, finds the index gone
/// and the note of its rebuild (`table::purge_gone`).
fn settle(
    due: Due,
    failure: Option<String>,
) -> bool {
    let settled = |failure: Option<&str>| {
        bookkeeping(&due, || round::settle(&due, failure))
    };
    let succeeded = failure.is_none();
    let Err(e) = settled(failure.as_deref()) else {
        carry::recorded(due.index_relid);
        settle_other(&due);

        return succeeded;
    };
    if is_contention(e.code) {
        return succeeded;
    }
    // Unrecorded, a failing rebuild would never park: retry once, as
    // a failure.
    let message = match &failure {
        Some(f) => format!("{f}; recording it failed: {}", e.message),
        None => {
            format!("recording the rebuild failed: {}", e.message)
        }
    };
    if settled(Some(&message)).is_err() {
        warning!(
            "pg_cubelet: {} is not recorded, so its schedule will \
             neither count it nor park: {message}; \
             cubelet.maintenance_status() shows the schedule, \
             cubelet.doctor() the setup",
            due.statement()
        );
    }

    false
}

/// Moves the schedule of an index that the REINDEX for `due` rebuilt
/// in its place, having its name by then. Now and not in the next
/// round: only this worker knows the copy.
fn settle_other(due: &Due) {
    let Some(other) = carry::last_copied() else {
        return;
    };
    // An ERROR is reported, and the next round asks.
    let _ = bookkeeping(due, || {
        if crate::pg::relation_name(other).is_some() {
            return;
        }
        if table::held_by_another(other) {
            note_held(Some(other), "its schedule is locked");

            return;
        }
        unless_held(Some(other), || table::purge_gone(other));
    });
}

/// Runs `body` in a transaction of its own; an ERROR in it comes back
/// with a WARNING, or a line once if another transaction was in the
/// way, so one index's bookkeeping cannot end the round.
fn bookkeeping<R>(
    due: &Due,
    body: impl FnOnce() -> R,
) -> Result<R, Caught> {
    BackgroundWorker::transaction(AssertUnwindSafe(|| {
        guard::isolated(AssertUnwindSafe(body))
            .inspect_err(|caught| report(due, caught))
    }))
}

fn report(
    due: &Due,
    caught: &Caught,
) {
    if is_contention(caught.code) {
        note_held(Some(due.index_relid), &caught.message);

        return;
    }
    warning!(
        "pg_cubelet: maintenance bookkeeping for {} failed: {}",
        due.statement(),
        caught.message
    );
}
