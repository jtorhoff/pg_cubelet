//! One worker round: [`run_round`] with a plain REINDEX, or
//! [`due_round`] and [`settle`] around the worker's `REINDEX
//! CONCURRENTLY` (`super::concurrent`).

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use super::{
    leftovers::rekey_swapped_out,
    outgrown::{flat_due, schedule_outgrown},
    table::{
        Attempt, Measured, Outcome, attempt, candidates, purge_gone,
        record_failure, record_success,
    },
};

/// One worker round; only [`rekey_swapped_out`] while
/// `cubelet.auto_maintain` is off.
/// Returns how many indexes were REINDEXed.
pub(crate) fn run_round() -> u32 {
    // Even with maintenance off: a schedule left on `_ccold` is
    // purged once that is dropped.
    rekey_swapped_out();
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return 0;
    }
    schedule_outgrown();
    let mut reindexed = 0u32;
    for index_relid in candidates() {
        let flat = match flat_due(index_relid) {
            Ok(flat) => flat,
            Err(message) => {
                record_failure(index_relid, &message);
                continue;
            }
        };
        match attempt(index_relid, true, flat) {
            Attempt::Gone => purge_gone(index_relid),
            Attempt::Failed(message) => {
                record_failure(index_relid, &message)
            }
            Attempt::Checked {
                outcome,
                drift,
                measured,
            } => {
                let rebuilt = outcome == Outcome::Rebuilt;
                record_success(
                    index_relid,
                    rebuilt,
                    drift,
                    &measured,
                );
                reindexed += u32::from(rebuilt);
            }
        }
    }

    reindexed
}

/// An index that reached a threshold, for a `REINDEX CONCURRENTLY`
/// after the round commits (`super::concurrent`).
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
fn due(index_relid: pg_sys::Oid) -> Option<Due> {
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
            qualified: crate::spi::col(&row, "qualified"),
            statement: crate::spi::col(&row, "statement"),
            name: crate::spi::col(&row, "name"),
            invalid_before: crate::spi::col(&row, "invalid_before"),
        })
    })
}

/// [`run_round`] for `cubelet.maintain_concurrently`: records the
/// checks that found nothing due and returns the indexes due, which
/// [`settle`] records after their rebuild.
pub(crate) fn due_round() -> Vec<Due> {
    rekey_swapped_out();
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }
    schedule_outgrown();
    let mut due_now = Vec::new();
    for index_relid in candidates() {
        let flat = match flat_due(index_relid) {
            Ok(flat) => flat,
            Err(message) => {
                record_failure(index_relid, &message);
                continue;
            }
        };
        match attempt(index_relid, false, flat) {
            Attempt::Gone => purge_gone(index_relid),
            Attempt::Failed(message) => {
                record_failure(index_relid, &message)
            }
            Attempt::Checked {
                outcome: Outcome::NotDue,
                drift,
                measured,
            } => record_success(index_relid, false, drift, &measured),
            Attempt::Checked { .. } => match due(index_relid) {
                Some(d) => due_now.push(d),
                None => purge_gone(index_relid),
            },
        }
    }

    due_now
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
        None => record_success(keyed, true, 0.0, &Measured::Nothing),
        Some(message) => record_failure(keyed, message),
    }
}
