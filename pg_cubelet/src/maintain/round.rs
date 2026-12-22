//! One worker round: [`begin_round`], then a [`check`] of each
//! scheduled index in a transaction of its own, so none holds the
//! locks of another. A check runs a plain REINDEX itself; the
//! worker's `REINDEX CONCURRENTLY` (`super::concurrent`) follows the
//! checks, and [`settle`] records it.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{prelude::*, spi::Spi};

use super::{
    leftovers::rekey_swapped_out,
    outgrown::{FlatVerdict, Found, schedule_outgrown, verdict},
    table::{
        Attempt, Outcome, attempt, candidates, held_by_another,
        purge_gone, record_failure, record_success,
    },
};
use crate::{guard, spi::format_sql, worker::wake};

/// What a round does first: the indexes for it to [`check`], each in
/// a transaction of its own. None while `cubelet.auto_maintain` is
/// off, but for [`rekey_swapped_out`].
pub(crate) fn begin_round() -> Vec<pg_sys::Oid> {
    // Even with maintenance off: a schedule left on `_ccold` is
    // purged once that is dropped.
    without_waiting(rekey_swapped_out);
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }
    schedule_outgrown();
    let scheduled = candidates();
    if !scheduled.is_empty() {
        warn_uncounted();
    }

    scheduled
}

/// Runs `body`, which writes schedules, rolled back and `None` if it
/// waits over a second for a lock: an open
/// `cubelet.schedule_maintenance` is not to hold up the round.
pub(super) fn without_waiting<T>(
    body: impl FnOnce() -> T
) -> Option<T> {
    guard::isolated_unless(
        AssertUnwindSafe(|| {
            Spi::run("SET LOCAL lock_timeout = '1s'").expect(
                "pg_cubelet: capping a round's lock_timeout failed",
            );

            body()
        }),
        |caught| {
            caught.code != PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE
        },
    )
    .ok()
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
         so scheduled maintenance rebuilds no index for them",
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
    /// Due, for [`super::rebuild_all`] once the check's transaction
    /// has committed.
    Due(Due),
}

/// Checks one scheduled index and records how that went, a rebuild
/// apart ([`settle`]). A plain REINDEX of a due one if `rebuild`.
pub(crate) fn check(
    index_relid: pg_sys::Oid,
    rebuild: bool,
) -> Checked {
    if held_by_another(index_relid) {
        return Checked::Nothing;
    }
    let (flat, drift) = match verdict(index_relid) {
        Ok(Found::Read(read)) => read,
        // Passed over: a later round asks again.
        Ok(Found::Locked) => return Checked::Nothing,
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
                             index (schedules are restored by name): \
                             DELETE FROM cubelet.index_maintenance \
                             WHERE index_relid = \
                             %L::pg_catalog.regclass;",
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
    match attempt(index_relid, rebuild, flat) {
        Attempt::Gone => purge_gone(index_relid),
        Attempt::Failed(message) => {
            record_failure(index_relid, &message)
        }
        Attempt::PassedOver => {}
        Attempt::Checked(outcome) => match outcome {
            Outcome::NotDue => {
                record_success(index_relid, false, drift)
            }
            Outcome::Rebuilt => {
                record_success(index_relid, true, drift);

                return Checked::Rebuilt;
            }
            Outcome::Due => match due(index_relid, flat) {
                Some(due) => return Checked::Due(due),
                None => purge_gone(index_relid),
            },
        },
    }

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
            Checked::Nothing | Checked::Rebuilt => None,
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
    index_relid: pg_sys::Oid,
    /// `schema.index`, quoted.
    pub(super) qualified: String,
    /// Its `REINDEX INDEX CONCURRENTLY`.
    statement: String,
    /// The index's own name, which its leftover copies extend.
    pub(super) name: String,
    /// The table's owner, as whom the rebuild runs.
    owner: pg_sys::Oid,
    pub(super) table_relid: pg_sys::Oid,
    relam: pg_sys::Oid,
    /// Its file when it was found due, and whether by its debt (else
    /// a flat index's growth): [`still_due`].
    file: pg_sys::Oid,
    by_debt: bool,
    /// The table's invalid indexes before the rebuild: none of them
    /// is its leftover.
    pub(super) invalid_before: Vec<pg_sys::Oid>,
}

impl Due {
    pub(crate) fn owner(&self) -> pg_sys::Oid {
        self.owner
    }

    pub(crate) fn statement(&self) -> &str {
        &self.statement
    }
}

/// Reads what [`Due`] needs of `index_relid`; `None` if it is gone.
fn due(
    index_relid: pg_sys::Oid,
    flat: FlatVerdict,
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
                        c.relam,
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
            relam: get("relam"),
            file: get("relfilenode"),
            by_debt: flat == FlatVerdict::Lists,
            qualified: crate::spi::col(&row, "qualified"),
            statement: crate::spi::col(&row, "statement"),
            name: crate::spi::col(&row, "name"),
            invalid_before: crate::spi::col(&row, "invalid_before"),
        })
    })
}

/// Whether `due` is to be rebuilt still, when its turn comes: the
/// rebuilds before it can take hours, in which its owner may have
/// rebuilt it, raised its threshold or ended its schedule.
pub(super) fn still_due(due: &Due) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM cubelet.index_maintenance AS m
                JOIN
                    pg_catalog.pg_class AS c
                    ON c.oid = m.index_relid::OID
                WHERE
                    c.oid = $1
                    AND c.relfilenode = $2
                    AND NOT m.queue_parked
                    AND (NOT $3 OR m.debt >= m.debt_threshold)
            )
        "#,
        &[
            due.index_relid.into(),
            due.file.into(),
            due.by_debt.into(),
        ],
    )
    .expect("pg_cubelet: the due index's schedule lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Records how `due`'s rebuild ended (`failure`: its message). A
/// rebuild that swapped the copy in moves the schedule to it, unless
/// the REINDEX trigger already did (`super::carry`).
pub(super) fn settle(
    due: &Due,
    failure: Option<&str>,
) {
    let current = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT pg_catalog.to_regclass($1)::OID",
        &[due.qualified.as_str().into()],
    )
    .expect("pg_cubelet: rebuilt index lookup failed")
    .unwrap_or(due.index_relid);
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                index_relid = $2::OID::REGCLASS
            WHERE
                index_relid::OID = $1
                AND NOT EXISTS (
                        SELECT 1
                        FROM pg_catalog.pg_class
                        WHERE
                            oid = $1
                    )
                AND NOT EXISTS (
                        SELECT 1
                        FROM cubelet.index_maintenance
                        WHERE
                            index_relid::OID = $2
                    )
                -- The copy, not a stranger that took its name.
                AND EXISTS (
                    SELECT 1
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    WHERE
                        c.oid = $2
                        AND x.indrelid = $3
                        AND c.relam = $4
                )
        "#,
        &[
            due.index_relid.into(),
            current.into(),
            due.table_relid.into(),
            due.relam.into(),
        ],
    )
    .expect("pg_cubelet: rebuilt schedule move failed");
    // Unscheduled meanwhile: nothing to record.
    let Some(keyed) = Spi::get_one_with_args::<pg_sys::Oid>(
        r#"
            SELECT (
                SELECT index_relid::OID
                FROM cubelet.index_maintenance
                WHERE
                    index_relid::OID IN ($1, $2)
                ORDER BY index_relid::OID = $2 DESC
                LIMIT 1
            )
        "#,
        &[due.index_relid.into(), current.into()],
    )
    .expect("pg_cubelet: rebuilt schedule lookup failed") else {
        return;
    };

    match failure {
        None => record_success(keyed, true, 0.0),
        Some(message) => record_failure(keyed, message),
    }
}
