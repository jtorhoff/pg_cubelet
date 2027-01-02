//! One worker round: [`begin_round`], then a [`check`] of each
//! scheduled index in a transaction of its own, so none holds the
//! locks of another. A check runs a plain REINDEX itself; the
//! worker's `REINDEX CONCURRENTLY` (`super::concurrent`) follows the
//! checks, and [`settle`] records it.

#![forbid(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::panic::AssertUnwindSafe;

use pgrx::{prelude::*, spi::Spi};

use super::{
    Grown,
    carry::kept_copy,
    debt::begin_tests,
    leftovers::{is_building, move_schedule, swapped_out},
    outgrown::{
        Found, Verdict, WAITS_PER_ROUND, schedule_outgrown, verdict,
    },
    table::{
        Attempt, Failure, Outcome, Pause, Why, attempt, candidates,
        count_failure, held_by_another, is_exempt, is_put_off,
        log_failure, move_to_copy, note_rebuild, note_transient,
        purge_gone, record_failure, record_success, warn_due,
    },
};
use crate::{
    guard::{self, Caught},
    pg::DbText,
    spi::format_sql,
    worker::wake,
};

thread_local! {
    /// The indexes (`None`: the round itself), and the tables of
    /// dead copies, passed over because another transaction held
    /// what they need, each with when it last was, counted by
    /// [`TIMES`]: said once.
    static HELD: RefCell<HashMap<Option<pg_sys::Oid>, u64>> =
        RefCell::new(HashMap::new());
    static TIMES: Cell<u64> = const { Cell::new(0) };
    /// The indexes whose checks fail while their rebuild waits, each
    /// said once ([`check`]).
    static FAILING: RefCell<HashSet<pg_sys::Oid>> =
        RefCell::new(HashSet::new());
}

/// Whether another transaction is in the way: the worker waits a
/// second for a lock (`worker::join`), or the other one scheduled the
/// index first. A later round finds it out of the way.
pub(super) fn is_contention(code: PgSqlErrorCode) -> bool {
    matches!(
        code,
        PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE
            | PgSqlErrorCode::ERRCODE_T_R_DEADLOCK_DETECTED
            | PgSqlErrorCode::ERRCODE_UNIQUE_VIOLATION
    )
}

/// Runs `body`, which works on `index` or on a round's own part:
/// rolled back and `None` if another transaction is in the way
/// ([`is_contention`]). One worker serves every owner of the
/// database, so it goes on with the rest.
pub(crate) fn unless_held<T>(
    index: Option<pg_sys::Oid>,
    body: impl FnOnce() -> T,
) -> Option<T> {
    let done =
        guard::isolated_unless(AssertUnwindSafe(body), |caught| {
            !is_contention(caught.code)
        });
    match &done {
        Err(caught) => note_held(index, &caught.message),
        // An index is freed where its check got through.
        Ok(_) if index.is_none() => {
            HELD.with_borrow_mut(|held| held.remove(&None));
        }
        Ok(_) => {}
    }

    done.ok()
}

/// Runs `body`, a step on `index` alone, whose ERROR must not end
/// the worker: that would leave it unrecorded, and the next worker
/// would begin with the same index, never reaching the later ones.
/// Rolled back and `Ok(None)` if another transaction is in the way
/// ([`is_contention`]); any other ERROR is `Err`, for
/// [`record_broken`]. A cancel or a termination is raised.
pub(crate) fn contained<T>(
    index: pg_sys::Oid,
    body: impl FnOnce() -> T,
) -> Result<Option<T>, Caught> {
    match guard::isolated_unless(
        AssertUnwindSafe(body),
        Caught::ends_the_call,
    ) {
        Ok(done) => Ok(Some(done)),
        Err(caught) if is_contention(caught.code) => {
            note_held(Some(index), &caught.message);

            Ok(None)
        }
        Err(caught) => Err(caught),
    }
}

/// Records the ERROR that ended a check of `index` ([`contained`]),
/// in another transaction: as a failed attempt, or shown only if it
/// can pass.
pub(crate) fn record_broken(
    index: pg_sys::Oid,
    caught: &Caught,
) {
    if caught.transient {
        note_transient(index, &caught.message);
    } else {
        record_failure(index, &caught.message);
    }
}

/// Notes that `key` is passed over, until it is [`freed`]; whether
/// that is new, and so to be said.
pub(super) fn newly_held(key: Option<pg_sys::Oid>) -> bool {
    TIMES.set(TIMES.get() + 1);

    HELD.with_borrow_mut(|held| held.insert(key, TIMES.get()))
        .is_none()
}

/// Logs once that `index` is passed over, until it is [`freed`].
pub(super) fn note_held(
    index: Option<pg_sys::Oid>,
    why: &str,
) {
    if !newly_held(index) {
        return;
    }
    let what = index.map_or_else(
        || "a maintenance round".to_string(),
        |index| {
            let name = crate::pg::relation_name(index).map_or_else(
                || format!("oid {index}"),
                |(schema, name)| {
                    crate::errors::qualified(Some(&schema), &name)
                },
            );

            format!("maintenance of index {name}")
        },
    );
    log!(
        "pg_cubelet: {what} is passed over while another transaction \
         is in its way: {why}. The oldest ones: SELECT pid, \
         xact_start, state, query FROM pg_catalog.pg_stat_activity \
         WHERE xact_start IS NOT NULL ORDER BY xact_start; and \
         the prepared ones: SELECT * FROM \
         pg_catalog.pg_prepared_xacts ORDER BY prepared;"
    );
}

/// When `index` was last passed over, 0 if it is not.
pub(super) fn last_held(index: pg_sys::Oid) -> u64 {
    HELD.with_borrow(|held| {
        held.get(&Some(index)).copied().unwrap_or(0)
    })
}

pub(super) fn freed(index: pg_sys::Oid) {
    HELD.with_borrow_mut(|held| held.remove(&Some(index)));
}

/// Why an index is passed over beside a build ([`is_building`]).
pub(super) const BUILDING: &str = "an index build runs on its table";

/// What a round does first: the indexes for it to [`check`], each in
/// a transaction of its own. None while `cubelet.auto_maintain` is
/// off, but for the schedules of [`swapped_out`] indexes.
pub(crate) fn begin_round() -> Vec<pg_sys::Oid> {
    // Even with maintenance off: a schedule left on `_ccold` is
    // purged once that is dropped.
    move_swapped_out();
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }
    schedule_outgrown();
    let mut scheduled = candidates();
    begin_tests(&mut scheduled);
    if !scheduled.is_empty() {
        warn_uncounted();
    }

    scheduled
}

/// Moves the schedules of [`swapped_out`] indexes, each by itself:
/// one that is held keeps no other, and costs no wait. What still
/// waits (a lock taken in between, the copy scheduled in an open
/// transaction) does so a few times a round, like
/// [`schedule_outgrown`].
fn move_swapped_out() {
    let mut swapped = swapped_out();
    swapped.sort_by_key(|&(old, _)| last_held(old));
    let mut waits = 0;
    for (old, new) in swapped {
        if held_by_another(old) {
            note_held(Some(old), "its schedule is locked");
            continue;
        }
        if unless_held(Some(old), || move_schedule(old, new))
            .is_some()
        {
            freed(old);
            continue;
        }
        waits += 1;
        if waits >= WAITS_PER_ROUND {
            break;
        }
    }
}

/// Once per database, until it is back on: a WARNING that
/// `track_counts` is off, so that no search runs up a debt. A role's
/// own setting does not show here (`cubelet.doctor()` warns of it).
fn warn_uncounted() {
    if !wake::newly_uncounted(crate::pg::counts_searches()) {
        return;
    }
    crate::errors::Notice::new(
        "pg_cubelet: track_counts is off: searches are not counted, \
         so scheduled maintenance finds no index due by them",
    )
    .hint(format!(
        "{} Where a role's own setting has it off: ALTER ROLE ... \
         RESET track_counts.",
        format_sql(
            "ALTER SYSTEM SET track_counts = on; SELECT \
             pg_reload_conf(); ALTER DATABASE %I RESET \
             track_counts; SELECT * FROM cubelet.doctor();",
            &[&crate::pg::database_name()],
        )
    ))
    .warning();
}

/// What [`check`] leaves to do for an index.
pub(crate) enum Checked {
    Nothing,
    /// Rebuilt by the check.
    Rebuilt,
    /// The check's rebuild gave up on a lock
    /// ([`super::GIVE_UPS_PER_ROUND`]).
    GaveUp,
    /// Due, for [`super::rebuild_all`] once the check's transaction
    /// has committed.
    Due(Due),
}

/// Checks one scheduled index and records how that went, a
/// concurrent rebuild apart ([`settle`]). A plain REINDEX, if
/// `rebuild`, of one that grew to be due; of any other that is due
/// a WARNING ([`warn_due`]).
pub(crate) fn check(
    index_relid: pg_sys::Oid,
    rebuild: bool,
) -> Checked {
    if held_by_another(index_relid) {
        note_held(Some(index_relid), "its schedule is locked");

        return Checked::Nothing;
    }
    let Verdict { flat, grown, drift } = match verdict(index_relid) {
        Ok(Found::Read(read)) => read,
        // Passed over: a later round asks again.
        Ok(Found::Locked) => {
            note_held(
                Some(index_relid),
                "the index or its table is locked",
            );

            return Checked::Nothing;
        }
        Ok(Found::NotOurs) => {
            match crate::pg::relation_name(index_relid) {
                None => purge_gone(index_relid),
                Some((schema, name)) => {
                    let name = crate::errors::qualified(
                        Some(&schema),
                        &name,
                    );
                    record_failure(
                        index_relid,
                        &format_sql(
                            "pg_cubelet: %s is not a pg_cubelet \
                             index: DELETE FROM \
                             cubelet.index_maintenance WHERE \
                             index_relid = %L::pg_catalog.regclass;",
                            &[&name, &name],
                        ),
                    );
                }
            }

            return Checked::Nothing;
        }
        Err(message) => {
            record_failure(index_relid, &message);

            return Checked::Nothing;
        }
    };
    let grown = grown.filter(|_| flat || !is_exempt(index_relid));
    let rebuilds = grown == Some(Grown::Rebuild);
    let put_off = is_put_off(index_relid);
    let waits = rebuilds && put_off;
    let rebuild = rebuild && rebuilds && !put_off;
    // A concurrent rebuild asks when its turn comes.
    let building = rebuild && is_building(index_relid);
    // One with lists keeps its ledger, and is recalibrated, until
    // its rebuild comes.
    let due_by_growth = if flat {
        Some(grown.is_some())
    } else {
        (rebuilds && !put_off).then_some(true)
    };
    match attempt(index_relid, rebuild && !building, due_by_growth) {
        Attempt::Gone => purge_gone(index_relid),
        // Not a failure of the rebuild that waits, which would park
        // it: ten rounds take less than its pause.
        Attempt::Failed(failure) if waits => {
            let first = FAILING.with_borrow_mut(|failing| {
                failing.insert(index_relid)
            });
            if first {
                log_failure(index_relid, &failure.message);
            }
        }
        Attempt::Failed(failure) => {
            log_failure(index_relid, &failure.message);
            count_failure(index_relid, &failure);
            if failure.pause == Pause::Table {
                return Checked::GaveUp;
            }
        }
        Attempt::PassedOver(why) => {
            note_held(Some(index_relid), &why);

            return Checked::Nothing;
        }
        Attempt::Checked(outcome) => match outcome {
            // Its failures stand, by which the pause doubles.
            Outcome::NotDue | Outcome::Due if waits => {
                FAILING.with_borrow_mut(|failing| {
                    failing.remove(&index_relid)
                });
            }
            Outcome::NotDue => {
                record_success(index_relid, false, drift);
                if grown.is_some() {
                    warn_due(index_relid, Why::Size);
                }
            }
            Outcome::Rebuilt => {
                // Held by now: the rebuild stands, unrecorded, and
                // the next round opens the new file's ledger.
                let recorded = unless_held(Some(index_relid), || {
                    record_success(index_relid, true, drift)
                });
                if recorded.is_some() {
                    freed(index_relid);
                } else {
                    log!(
                        "pg_cubelet: that index was rebuilt; only \
                         its last_maintained_at is not updated"
                    );
                }

                return Checked::Rebuilt;
            }
            Outcome::Due if !rebuilds => {
                record_success(index_relid, false, drift);
                let why = if flat {
                    Why::Flat
                } else {
                    Why::Debt
                };
                warn_due(index_relid, why);
            }
            Outcome::Due if building => {
                note_held(Some(index_relid), BUILDING);

                return Checked::Nothing;
            }
            Outcome::Due => match due(index_relid, flat) {
                Some(due) => return Checked::Due(due),
                None => purge_gone(index_relid),
            },
        },
    }

    freed(index_relid);

    Checked::Nothing
}

/// TEST-ONLY: the checks of a concurrent round, in the test's own
/// transaction: the indexes due.
#[cfg(feature = "pg_test")]
pub(crate) fn due_round() -> Vec<Due> {
    begin_round()
        .into_iter()
        .filter_map(|index| match check(index, false) {
            Checked::Due(due) => Some(due),
            Checked::Nothing | Checked::Rebuilt | Checked::GaveUp => {
                None
            }
        })
        .collect()
}

/// TEST-ONLY: a round of plain REINDEXes in the test's own
/// transaction; how many it ran.
#[cfg(feature = "pg_test")]
pub(crate) fn run_round() -> u32 {
    begin_round()
        .into_iter()
        .map(|index| {
            u32::from(matches!(check(index, true), Checked::Rebuilt))
        })
        .sum()
}

/// An index that is due, for a `REINDEX CONCURRENTLY` once its
/// check has committed (`super::concurrent`).
pub(crate) struct Due {
    pub(super) index_relid: pg_sys::Oid,
    /// `schema.index`, quoted.
    pub(super) qualified: DbText,
    /// Its `REINDEX INDEX CONCURRENTLY`.
    statement: DbText,
    /// The index's own name, which its leftover copies extend.
    pub(super) name: DbText,
    /// The table's owner, as whom the rebuild runs.
    owner: pg_sys::Oid,
    pub(super) table_relid: pg_sys::Oid,
    /// Its failures in a row.
    pub(super) attempts: i32,
    /// Its file when it was found due, and whether it was built
    /// flat: [`still_due`].
    file: pg_sys::Oid,
    flat: bool,
    /// The table's invalid indexes before the rebuild: none of them
    /// is its leftover.
    pub(super) invalid_before: Vec<pg_sys::Oid>,
}

impl Due {
    pub(crate) fn owner(&self) -> pg_sys::Oid {
        self.owner
    }

    pub(crate) fn statement(&self) -> &DbText {
        &self.statement
    }
}

/// Reads what [`Due`] needs of `index_relid`; `None` if it is gone.
fn due(
    index_relid: pg_sys::Oid,
    flat: bool,
) -> Option<Due> {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        pg_catalog.format(
                            '%I.%I',
                            n.nspname,
                            c.relname
                        ) AS qualified,
                        pg_catalog.format(
                            'REINDEX INDEX CONCURRENTLY %I.%I',
                            n.nspname,
                            c.relname
                        ) AS statement,
                        c.relname::TEXT AS name,
                        t.relowner AS owner,
                        x.indrelid AS table_relid,
                        m.attempts,
                        c.relfilenode,
                        ARRAY (
                        SELECT i.indexrelid
                        FROM pg_catalog.pg_index AS i
                        WHERE
                            i.indrelid = x.indrelid
                            AND NOT i.indisvalid
                    ) AS invalid_before
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_namespace AS n
                        ON n.oid = c.relnamespace
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    JOIN
                        pg_catalog.pg_class AS t
                        ON t.oid = x.indrelid
                    JOIN
                        cubelet.index_maintenance AS m
                        ON m.index_relid::OID = c.oid
                    WHERE
                        c.oid = $1
                "#,
                None,
                &[index_relid.into()],
            )
            .expect("pg_cubelet: due index lookup failed")
            .next()?;
        let get = |name: &str| -> pg_sys::Oid {
            crate::spi::col(&row, name)
        };
        Some(Due {
            index_relid,
            owner: get("owner"),
            table_relid: get("table_relid"),
            attempts: crate::spi::col(&row, "attempts"),
            file: get("relfilenode"),
            flat,
            qualified: crate::spi::col(&row, "qualified"),
            statement: crate::spi::col(&row, "statement"),
            name: crate::spi::col(&row, "name"),
            invalid_before: crate::spi::col(&row, "invalid_before"),
        })
    })
}

/// Whether `due` is to be rebuilt still, when its turn comes: the
/// rebuilds before it can take hours, in which its owner may have
/// rebuilt it, opted one with lists out ([`is_exempt`]) or ended its
/// schedule, or one on its table was put off. Not either while
/// another transaction holds the schedule, in which the rebuild could
/// not be recorded.
pub(super) fn still_due(due: &Due) -> bool {
    if held_by_another(due.index_relid) {
        note_held(Some(due.index_relid), "its schedule is locked");

        return false;
    }

    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    cubelet.index_maintenance AS m
                JOIN
                    pg_catalog.pg_class AS c
                    ON c.oid = m.index_relid::OID
                WHERE
                    c.oid = $1
                    AND c.relfilenode = $2
                    AND NOT m.queue_parked
                    AND (m.retry_after IS NULL
                        OR m.retry_after <= NOW())
                    AND ($3 OR m.debt_threshold < 'Infinity')
            )
        "#,
        &[due.index_relid.into(), due.file.into(), due.flat.into()],
    )
    .expect("pg_cubelet: the due index's schedule lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Locks `due`'s index, its table and its schema as the first
/// transaction of its REINDEX CONCURRENTLY does, and says whether
/// the name that looks up is still the index's. Call it in that
/// transaction, without a snapshot: it waits for the locks.
pub(super) fn keep_name(due: &Due) -> bool {
    let lock = pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;
    let locked = crate::pg::lock_index_name(
        (due.index_relid, lock),
        (due.table_relid, lock),
    );
    if !locked {
        return false;
    }

    crate::pg::with_new_snapshot(|| {
        Spi::get_one_with_args::<bool>(
            r#"
                SELECT COALESCE(
                    pg_catalog.to_regclass($1)::OID = $2,
                    FALSE
                )
            "#,
            &[due.qualified.clone().into(), due.index_relid.into()],
        )
    })
    .expect("pg_cubelet: the due index's name lookup failed")
    .expect("pg_cubelet: COALESCE is NULL")
}

/// Records how `due`'s rebuild ended, on the copy if that replaced
/// the index.
pub(super) fn settle(
    due: &Due,
    failure: Option<&Failure>,
) {
    // Before anything that may wait: a held schedule rolls back the
    // record, and the log is then all there is of the failure.
    if let Some(failure) = failure {
        log_failure(due.index_relid, &failure.message);
    }
    let copy = move_to_copy(due.index_relid, false);
    let keyed = copy.unwrap_or(due.index_relid);
    if crate::pg::relation_name(keyed).is_none() {
        // For `purge_gone`. Dropped and not replaced, its note goes:
        // an index that has its name now is another.
        if failure.is_some() || kept_copy(keyed).is_none() {
            note_rebuild(keyed, None);
        }

        return;
    }

    match (failure, copy) {
        (Some(failure), _) => count_failure(keyed, failure),
        (None, Some(copy)) => record_success(copy, true, 0.0),
        (None, None) => record_failure(
            keyed,
            "its REINDEX CONCURRENTLY ended without a copy in its \
             place",
        ),
    }
}
