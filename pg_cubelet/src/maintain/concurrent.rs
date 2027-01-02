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
//! one; while another session has a lock on the table in its way
//! (a build, a VACUUM) it is left to a later round.
//! [`drop_copies`] drops any other dead copy of a scheduled index (a
//! shutdown's, a client's) after each round's rebuilds.

#![forbid(unsafe_code)]

use std::{panic::AssertUnwindSafe, time::Duration};

use pgrx::{bgworkers::BackgroundWorker, prelude::*, spi::Spi};

use super::{
    GIVE_UPS_PER_ROUND, carry,
    leftovers::{self, DeadCopy, dead_copies, is_building},
    round::{
        self, BUILDING, Due, freed, is_contention, newly_held,
        note_held,
    },
    table::{self, Failure, Pause},
};
use crate::{
    errors::Notice,
    guard::{self, Caught},
    pg::{self, DbText},
    worker::{
        drops_paused, limit_lock_waits, pause_drops,
        top_level::run_top_level_if,
    },
};

/// Rebuilds the indexes of `due`, those that failed before last, up
/// to [`GIVE_UPS_PER_ROUND`] and while `goes_on` says so; returns how
/// many succeeded. Call it outside a transaction.
pub(crate) fn rebuild_all(
    mut due: Vec<Due>,
    goes_on: impl Fn() -> bool,
) -> u32 {
    due.sort_by_key(|due| due.attempts);
    let (mut rebuilt, mut give_ups) = (0, 0);
    for due in due {
        if !goes_on() {
            break;
        }
        match rebuild(due) {
            Ended::Rebuilt => rebuilt += 1,
            Ended::GaveUp => give_ups += 1,
            Ended::Otherwise => {}
        }
        if give_ups >= GIVE_UPS_PER_ROUND {
            break;
        }
    }

    rebuilt
}

/// How one [`rebuild`] ended.
enum Ended {
    Rebuilt,
    /// Another transaction was in its way.
    GaveUp,
    /// Left out, or failed for another reason.
    Otherwise,
}

/// Runs `body` with the `lock_timeout` the database is set to, or
/// `limit_ms` if it sets none or, with `capped`, a longer one, and
/// then the worker's own again. Call it outside a transaction; an
/// ERROR in `body` ends the worker.
fn with_lock_timeout<T>(
    limit_ms: i32,
    capped: bool,
    body: impl FnOnce() -> T,
) -> T {
    BackgroundWorker::transaction(|| {
        Spi::run("RESET lock_timeout")
            .expect("pg_cubelet: resetting lock_timeout failed");
        Spi::run_with_args(
            r#"
                SELECT pg_catalog.set_config('lock_timeout',
                    (CASE WHEN s.setting::INTEGER = 0
                    OR ($2 AND s.setting::INTEGER > $1) THEN $1
                    ELSE s.setting::INTEGER END)::TEXT, FALSE)
                FROM pg_catalog.pg_settings AS s
                WHERE
                    s.name = 'lock_timeout'
            "#,
            &[limit_ms.into(), capped.into()],
        )
        .expect("pg_cubelet: limiting lock_timeout failed")
    });
    let out = body();
    BackgroundWorker::transaction(limit_lock_waits);

    out
}

/// How long a rebuild waits for a lock, in ms, where the database
/// sets no `lock_timeout`: every other rebuild waits behind it, and
/// a transaction left open would stop them all. Long, as giving up
/// throws its work away.
pub(super) const REBUILD_LOCK_WAIT_MS: i32 = 10 * 60 * 1_000;

/// The longest a drop waits for a lock, in ms: it waits out every
/// transaction on the table, and one left open must not hold up
/// the worker's rounds.
const DROP_LOCK_WAIT_MS: i32 = 5_000;

/// Failed drops after which a round drops no more: a table's owner
/// could otherwise add [`DROP_LOCK_WAIT_MS`] to every round per
/// copy, delaying every other table's rebuilds.
const DROP_FAILURES_PER_ROUND: u32 = 3;

/// How long a round drops no copy of a table whose last drop's wait
/// ran out: the transaction in its way is a long one, and each try
/// adds [`DROP_LOCK_WAIT_MS`] to a round. As long as a rebuild that
/// failed once waits.
const DROP_PAUSE: Duration = Duration::from_secs(10 * 60);

/// Every scheduled index's [`dead_copies`], for [`drop_copies`].
pub(crate) fn all_dead() -> Vec<DeadCopy> {
    dead_copies(None)
}

/// Drops the copies `dead`, each waiting at most
/// [`DROP_LOCK_WAIT_MS`] for a lock. A failed drop is a WARNING,
/// retried next round, and skips its table's other copies. One whose
/// wait ran out is retried after [`DROP_PAUSE`], by this worker or
/// another; one that [`drop_if_free`] passes over, said once, is left
/// to the next round. Call it outside a transaction.
pub(crate) fn drop_copies(mut dead: Vec<DeadCopy>) {
    dead.retain(|copy| !drops_paused(copy.table(), DROP_PAUSE));
    if dead.is_empty() {
        return;
    }
    with_lock_timeout(DROP_LOCK_WAIT_MS, true, || drop_each(dead));
}

fn drop_each(dead: Vec<DeadCopy>) {
    let mut failed: Vec<pg_sys::Oid> = Vec::new();
    for copy in dead {
        if failed.len() as u32 >= DROP_FAILURES_PER_ROUND {
            break;
        }
        let table = copy.table();
        if failed.contains(&table) {
            continue;
        }
        let drop = copy.statement();
        match drop_if_free(drop, copy.owner(), table) {
            Ok(true) => freed(table),
            Ok(false) => {
                if newly_held(Some(table)) {
                    log!(
                        "pg_cubelet: a dead index copy is left to a \
                         later round, as {LOCKED}; or {}",
                        by_hand(drop)
                    );
                }
            }
            Err(e) => {
                failed.push(table);
                if in_the_way(&e) == Pause::None {
                    Notice::new(format!(
                        "pg_cubelet: dropping a dead index copy \
                         failed: {}",
                        e.message
                    ))
                    .hint(format!(
                        "the next round retries, or {}",
                        by_hand(drop)
                    ))
                    .warning();
                    continue;
                }
                pause_drops(table, DROP_PAUSE);
                log!(
                    "pg_cubelet: a dead index copy is not dropped \
                     yet, as another transaction is in the way: {}; \
                     tried again in {} minutes, or {}",
                    e.message,
                    DROP_PAUSE.as_secs() / 60,
                    by_hand(drop)
                );
            }
        }
    }
}

/// The lock of a `DROP INDEX CONCURRENTLY` on its table, which a
/// build, a VACUUM and an ANALYZE take too. The statement would wait
/// for it with a snapshot, which a client's `REINDEX CONCURRENTLY`
/// that has the lock waits out in turn: a deadlock, which may end
/// the client's. So each drop here takes it first.
const DROP_LOCK: pg_sys::LOCKMODE =
    pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;

/// Why [`drop_if_free`] did not run.
const LOCKED: &str = "another session has, or waits for, a lock on \
                      the table that is in the way of the drop (a \
                      build's, a VACUUM's or an ALTER TABLE's, say)";

/// Runs `drop`, of a copy on `table`, as `owner`, if no other
/// session has, or waits for, a lock that conflicts with its
/// [`DROP_LOCK`]. Whether it ran.
fn drop_if_free(
    drop: &DbText,
    owner: pg_sys::Oid,
    table: pg_sys::Oid,
) -> Result<bool, Caught> {
    run_top_level_if(drop, owner, || {
        pg::try_lock_relation(table, DROP_LOCK)
    })
}

/// How to run `drop`: with a name that is not UTF-8 it would show
/// another.
fn by_hand(drop: &DbText) -> String {
    if drop.is_shown_whole() {
        return format!("run {drop} as the table's owner");
    }

    "drop it as the table's owner: SELECT \
     indexrelid::pg_catalog.regclass FROM pg_catalog.pg_index WHERE \
     NOT indisvalid lists the invalid indexes"
        .to_string()
}

/// Notes that `due` is being rebuilt, committed before the rebuild
/// starts: one that ends the worker or the server records nothing
/// itself. False if it is not to be rebuilt now.
///
/// A note found here is such a rebuild's, and counts as a failed
/// attempt. The first in a row is tried again at once, as a
/// shutdown leaves the same note; from the second on the rebuild
/// waits, longer each time, and parks in the end
/// (`cubelet.maintenance_max_attempts`): one that takes the server
/// down must not do so in every round.
pub(crate) fn begin_rebuild(due: &Due) -> bool {
    let begun = bookkeeping(due, || {
        if !round::still_due(due) {
            return false;
        }
        if is_building(due.index_relid) {
            note_held(Some(due.index_relid), BUILDING);

            return false;
        }
        if table::is_noted(due.index_relid) {
            let failure = Failure {
                message: CUT_OFF.to_string(),
                pause: if due.attempts > 0 {
                    Pause::Index
                } else {
                    Pause::None
                },
            };
            table::log_failure(due.index_relid, &failure.message);
            table::count_failure(due.index_relid, &failure);
            if !round::still_due(due) {
                return false;
            }
        }
        table::note_rebuild(
            due.index_relid,
            Some((due.table_relid, &due.name)),
        );

        true
    });

    // `bookkeeping` reports an error: the next round asks.
    begun.unwrap_or(false)
}

const CUT_OFF: &str = "its last rebuild was cut off: the worker or \
                       the server stopped while it ran, or its end \
                       could not be recorded; the server log says \
                       which";

/// Clears the note of [`begin_rebuild`] where `due`'s rebuild was not
/// cut off and nothing else records its end: after the check that ran
/// or left a plain REINDEX, and where a concurrent one never began.
pub(crate) fn end_rebuild(due: &Due) {
    // An ERROR is reported; the note then counts as one cut off.
    let _ = bookkeeping(due, || {
        table::note_rebuild(due.index_relid, None);
    });
}

fn rebuild(due: Due) -> Ended {
    if !begin_rebuild(&due) {
        return Ended::Otherwise;
    }
    let Ok(copies) =
        bookkeeping(&due, || dead_copies(Some(due.index_relid)))
    else {
        end_rebuild(&due);

        return Ended::Otherwise;
    };
    let failure =
        drop_first(&copies).and_then(|()| reindex(&due)).err();
    let gave_up =
        failure.as_ref().is_some_and(|f| f.pause == Pause::Table);

    if settle(due, failure) {
        Ended::Rebuilt
    } else if gave_up {
        Ended::GaveUp
    } else {
        Ended::Otherwise
    }
}

/// Drops the `copies` an earlier rebuild of an index left before the
/// next one: what keeps one from its drop is likely in the way of
/// the rebuild too, and each that fails would leave another copy as
/// large as the index. So it waits for the [`DROP_LOCK`].
fn drop_first(copies: &[DeadCopy]) -> Result<(), Failure> {
    if copies.is_empty() {
        return Ok(());
    }

    with_lock_timeout(DROP_LOCK_WAIT_MS, true, || {
        copies.iter().try_for_each(|copy| {
            run_top_level_if(copy.statement(), copy.owner(), || {
                pg::lock_relation(copy.table(), DROP_LOCK);

                true
            })
            .map(|_| ())
        })
    })
    .map_err(|caught| Failure {
        message: format!(
            "not rebuilt, as the copy that a failed rebuild left \
             cannot be dropped: {}",
            caught.message
        ),
        // A drop that fails for a reason of its own keeps no other
        // index from its rebuild.
        pause: match in_the_way(&caught) {
            Pause::None => Pause::Index,
            pause => pause,
        },
    })
}

/// [`Pause::Table`] where `caught` says that another transaction was
/// in the way: a wait that ran out, or a deadlock.
fn in_the_way(caught: &Caught) -> Pause {
    if matches!(
        caught.code,
        PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE
            | PgSqlErrorCode::ERRCODE_T_R_DEADLOCK_DETECTED
    ) {
        Pause::Table
    } else {
        Pause::None
    }
}

/// Runs `due`'s REINDEX if its name is still its own, checked under
/// locks that keep it: the statement looks the name up, and another
/// index the owner gave it would run what that indexes, the owner's
/// functions, in the worker. A rename is a [`Pause::Table`]: the
/// wait for its lock may have been as long as any, and passed over
/// for free it could hold up every round.
fn reindex(due: &Due) -> Result<(), Failure> {
    let ran = with_lock_timeout(REBUILD_LOCK_WAIT_MS, false, || {
        run_top_level_if(due.statement(), due.owner(), || {
            round::keep_name(due)
        })
    });
    let caught = match ran {
        Ok(true) => return Ok(()),
        Ok(false) => {
            return Err(Failure {
                message: RENAMED.to_string(),
                pause: Pause::Table,
            });
        }
        Err(caught) => caught,
    };
    let pause = in_the_way(&caught);
    let mut message = caught.message;
    with_lock_timeout(DROP_LOCK_WAIT_MS, true, || {
        drop_leftovers(due, &mut message)
    });

    Err(Failure { message, pause })
}

/// `_maintenance_attempt` says the same.
const RENAMED: &str = "not rebuilt, as the index or its schema was \
                       renamed, or the index dropped, before the \
                       rebuild had its locks";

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
        match drop_if_free(&drop, due.owner(), due.table_relid) {
            Ok(true) => {}
            Ok(false) => {
                message.push_str(&format!(
                    "; its leftover copy is for a later round to \
                     drop, as {LOCKED}"
                ));

                return;
            }
            Err(e) => {
                Notice::new(format!(
                    "pg_cubelet: the failed rebuild's copy is left: \
                     {}",
                    e.message
                ))
                .hint(format!(
                    "a later round drops it, or {}",
                    by_hand(&drop)
                ))
                .warning();
                message.push_str(&format!(
                    "; dropping its leftover copy failed: {}",
                    e.message
                ));
            }
        }
    }
}

/// Records how the rebuild of `due` ended (`failure`: why it failed)
/// and moves its schedule to the copy. True for a rebuild that
/// succeeded. While another transaction holds the schedule nothing is
/// recorded, and a failure is only in the server log. After a success
/// a later round, of this worker or the next, finds the index gone
/// and the note of its rebuild (`table::purge_gone`).
fn settle(
    due: Due,
    failure: Option<Failure>,
) -> bool {
    let settled = |failure: Option<&Failure>| {
        bookkeeping(&due, || round::settle(&due, failure))
    };
    let succeeded = failure.is_none();
    let Err(e) = settled(failure.as_ref()) else {
        carry::recorded(due.index_relid);

        return succeeded;
    };
    if is_contention(e.code) {
        return succeeded;
    }
    // Unrecorded, a failing rebuild would never park: retry once, as
    // a failure.
    let message = match &failure {
        Some(f) => format!(
            "{}; recording it failed: {}",
            f.message, e.message
        ),
        None => {
            format!("recording the rebuild failed: {}", e.message)
        }
    };
    let failure = Failure {
        message,
        pause: failure.map_or(Pause::None, |f| f.pause),
    };
    if settled(Some(&failure)).is_err() {
        Notice::new(format!(
            "pg_cubelet: {} is not recorded, so its schedule will \
             neither count it nor park: {}",
            due.statement(),
            failure.message
        ))
        .hint(SEE_STATUS)
        .warning();
    }

    false
}

/// Where a schedule and the setup show.
const SEE_STATUS: &str = "SELECT * FROM cubelet.maintenance_status() \
                          shows the schedule, SELECT * FROM \
                          cubelet.doctor() the setup";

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
    Notice::new(format!(
        "pg_cubelet: maintenance bookkeeping for {} failed: {}",
        due.statement(),
        caught.message
    ))
    .hint(SEE_STATUS)
    .warning();
}

#[cfg(test)]
mod tests {
    use super::{DbText, by_hand};

    #[test]
    fn a_name_that_does_not_show_is_not_offered_to_run() {
        let whole = by_hand(&DbText::of(b"DROP INDEX a"));
        assert!(whole.contains("run DROP INDEX a as"), "{whole}");

        let cut = by_hand(&DbText::of(b"DROP INDEX \xe9"));
        assert!(!cut.contains("DROP INDEX"), "{cut}");
        assert!(cut.contains("NOT indisvalid"), "{cut}");
    }
}
