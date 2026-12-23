//! Carries a maintenance schedule over `REINDEX CONCURRENTLY`, which
//! swaps in a copy of the index under a new oid and drops the old
//! one: `cubelet.index_maintenance` is keyed by oid, so the worker
//! would purge the schedule as gone.
//!
//! The copy's build ([`note_concurrent_copy`]) finds the index it
//! copies, the one valid index of its table with its definition,
//! and keeps the pair in the backend. Once the REINDEX has
//! succeeded, a `ddl_command_end` trigger moves the schedule of
//! each copied index it dropped to the copy; a REINDEX that fails
//! moves nothing. Every REINDEX drains the pairs. Two indexes of
//! one definition on a table are ambiguous: neither schedule is
//! moved, and the trigger raises a NOTICE to a client whose REINDEX
//! replaced a scheduled one (the worker settles its own rebuild,
//! `round::settle`). A copy scheduled since its swap keeps its
//! own schedule.

#![forbid(unsafe_code)]

use std::cell::RefCell;

use pgrx::{prelude::*, spi::Spi};

thread_local! {
    /// `(copied, copy, ambiguous)` index oids noted since the last
    /// trigger; ambiguous: one of several candidates.
    static COPIES: RefCell<Vec<(pg_sys::Oid, pg_sys::Oid, bool)>> =
        const { RefCell::new(Vec::new()) };

    /// The worker's: the copy each rebuild not yet recorded built
    /// and the indexes it may have copied. An oid outlasts a
    /// rename, unlike the name the schedule notes for the next
    /// worker. And the REINDEX looks its name up again after a wait
    /// for a lock, so it can copy another index than it was for.
    static KEPT: RefCell<Vec<(pg_sys::Oid, Vec<pg_sys::Oid>)>> =
        const { RefCell::new(Vec::new()) };
}

/// The worker's copy that replaced `index`, which is gone or invalid.
pub(super) fn kept_copy(index: pg_sys::Oid) -> Option<pg_sys::Oid> {
    KEPT.with_borrow(|kept| {
        kept.iter()
            .rev()
            .find(|(_, copied)| copied.contains(&index))
            .map(|(copy, _)| *copy)
    })
}

/// Leaves the worker's last copy only the indexes that a rebuild
/// can have replaced: not a valid one, its twin.
pub(super) fn rule_out_twins() {
    KEPT.with_borrow_mut(|kept| {
        if let Some((_, copied)) = kept.last_mut() {
            copied.retain(|index| !super::table::is_valid(*index));
        }
    });
}

/// The rebuild of `index` is recorded: its copy is not needed.
pub(super) fn recorded(index: pg_sys::Oid) {
    let copy = kept_copy(index);
    KEPT.with_borrow_mut(|kept| {
        kept.retain(|(c, copied)| {
            Some(*c) != copy && !copied.is_empty()
        });
    });
}

/// The other valid indexes of `$1`'s table with its definition:
/// the candidates for the index it copies.
const COPIED_SQL: &str = r#"
    SELECT o.indexrelid
    FROM
        pg_catalog.pg_index AS n
    JOIN
        pg_catalog.pg_class AS nc
        ON nc.oid = n.indexrelid
    JOIN
        pg_catalog.pg_index AS o
        ON o.indrelid = n.indrelid
        AND o.indexrelid <> n.indexrelid
    JOIN
        pg_catalog.pg_class AS oc
        ON oc.oid = o.indexrelid
    WHERE
        n.indexrelid = $1
        AND o.indisvalid
        AND oc.relam = nc.relam
        AND o.indkey::TEXT = n.indkey::TEXT
        AND o.indclass::TEXT = n.indclass::TEXT
        AND o.indcollation::TEXT = n.indcollation::TEXT
        AND o.indoption::TEXT = n.indoption::TEXT
        AND oc.reloptions IS NOT DISTINCT FROM nc.reloptions
"#;

/// The candidates for the index `copy` copies, by `COPIED_SQL`.
fn copied_indexes(copy: pg_sys::Oid) -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        client
            .select(COPIED_SQL, None, &[copy.into()])
            .expect("pg_cubelet: the copied index lookup failed")
            .filter_map(|row| {
                row.get::<pg_sys::Oid>(1)
                    .expect("pg_cubelet: the copied index's oid")
            })
            .collect()
    })
}

/// Notes the index `copy`, built by `REINDEX CONCURRENTLY`, as the
/// copy of its table's valid index of the same definition, or as
/// an ambiguous copy of each of several.
pub(crate) fn note_concurrent_copy(copy: pg_sys::Oid) {
    // Best effort: the REINDEX goes on without it, but for a
    // cancel or a termination, which are the REINDEX's to obey.
    // Committed, not rolled back, which would end the build's
    // progress report: `dead_copies` reads it.
    let found = crate::guard::isolated_unless(
        move || copied_indexes(copy),
        crate::guard::Caught::ends_the_call,
    );
    let twins = match found {
        Ok(twins) => twins,
        Err(caught) => {
            crate::errors::Notice::new(format!(
                "pg_cubelet: the copied index's maintenance schedule \
                 will not move: {}",
                caught.message
            ))
            .hint(
                "if the index was scheduled, run \
                 cubelet.schedule_maintenance(idx) on it again after \
                 the REINDEX; cubelet.maintenance_status() lists the \
                 schedules",
            )
            .warning();

            return;
        }
    };
    // The worker moves its own rebuild's schedule (`round::settle`),
    // and not here: a trigger would wait for a schedule another
    // transaction holds as long as the rebuild waits for its locks.
    if crate::worker::is_this_process() {
        KEPT.with_borrow_mut(|kept| kept.push((copy, twins)));

        return;
    }
    let ambiguous = twins.len() > 1;
    // An ambiguous pair is only for a client's NOTICE.
    if ambiguous && !crate::pg::is_client_backend() {
        return;
    }
    COPIES.with_borrow_mut(|copies| {
        copies.extend(
            twins.into_iter().map(|copied| (copied, copy, ambiguous)),
        )
    });
}

/// The `(copied, copy, ambiguous)` pairs noted since the last call,
/// cleared.
pub(crate) fn take_concurrent_copies()
-> Vec<(pg_sys::Oid, pg_sys::Oid, bool)> {
    COPIES.with_borrow_mut(std::mem::take)
}

extension_sql!(
    r#"
        CREATE FUNCTION cubelet._carry_schedules()
            RETURNS EVENT_TRIGGER
            LANGUAGE plpgsql
            SECURITY DEFINER
            SET search_path = pg_catalog, pg_temp
            AS $$
        DECLARE
            v_old oid[];
            v_new oid[];
            v_ambiguous boolean[];
            v_rebuilt text[];
            v_threshold double precision;
        BEGIN
            -- Drained whole first: stale pairs (a REINDEX that
            -- failed) must not outlive this statement.
            SELECT
                ARRAY_AGG(old_relid),
                ARRAY_AGG(new_relid),
                ARRAY_AGG(ambiguous)
            INTO
                v_old,
                v_new,
                v_ambiguous
            FROM cubelet._take_concurrent_copies();
            -- Only a REINDEX CONCURRENTLY drops the copied index.
            FOR v_i IN 1..COALESCE(CARDINALITY(v_old), 0)
            LOOP
                BEGIN
                    UPDATE cubelet.index_maintenance AS m
                    SET
                        index_relid = v_new[v_i]
                    WHERE
                        m.index_relid::OID = v_old[v_i]
                        AND NOT v_ambiguous[v_i]
                        AND EXISTS (
                            SELECT 1
                            FROM pg_event_trigger_ddl_commands() AS d
                            WHERE
                                d.objid = v_new[v_i]
                        )
                        AND NOT EXISTS (
                            SELECT 1
                            FROM pg_catalog.pg_class
                            WHERE
                                oid = v_old[v_i]
                        );
                EXCEPTION
                    -- A copy scheduled since its swap, even in a
                    -- transaction that commits only now, keeps its
                    -- own schedule: the copied index's stays, to
                    -- be purged.
                    WHEN unique_violation THEN
                        RAISE NOTICE USING
                            MESSAGE = 'pg_cubelet: '
                                || v_new[v_i]::REGCLASS::TEXT
                                || ' keeps the maintenance '
                                || 'schedule it was given during '
                                || 'its REINDEX CONCURRENTLY, not '
                                || 'the replaced index''s';
                END;
            END LOOP;
            -- A scheduled index one of several copies replaced: its
            -- schedule stays behind, to be purged.
            FOR v_rebuilt, v_threshold IN
                SELECT
                    ARRAY_AGG(DISTINCT c.new_relid::REGCLASS::TEXT),
                    m.debt_threshold
                FROM
                    UNNEST(v_old, v_new, v_ambiguous)
                        AS c(old_relid, new_relid, ambiguous)
                JOIN
                    pg_event_trigger_ddl_commands() AS d
                    ON d.objid = c.new_relid
                JOIN
                    cubelet.index_maintenance AS m
                    ON m.index_relid::OID = c.old_relid
                WHERE
                    c.ambiguous
                    AND NOT EXISTS (
                        SELECT 1
                        FROM pg_catalog.pg_class
                        WHERE
                            oid = c.old_relid
                    )
                GROUP BY
                    c.old_relid,
                    m.debt_threshold
            LOOP
                RAISE NOTICE USING
                    MESSAGE = 'pg_cubelet: the table has another '
                        || 'index of the same definition, so the '
                        || 'maintenance schedule did not follow '
                        || 'REINDEX CONCURRENTLY to '
                        || ARRAY_TO_STRING(v_rebuilt, ' or '),
                    HINT = CASE
                        WHEN CARDINALITY(v_rebuilt) = 1
                            THEN pg_catalog.format(
                                'Schedule the rebuilt index again: '
                                    || 'SELECT cubelet.'
                                    || 'schedule_maintenance(%L, %L)',
                                v_rebuilt[1],
                                v_threshold
                            )
                        ELSE pg_catalog.format(
                            'Schedule the rebuilt index again: '
                                || 'SELECT cubelet.'
                                || 'schedule_maintenance('
                                || '''<index>'', %L)',
                            v_threshold
                        )
                    END;
            END LOOP;
        END;
        $$;

        REVOKE EXECUTE ON FUNCTION cubelet._carry_schedules () FROM
            PUBLIC;

        REVOKE EXECUTE ON FUNCTION cubelet._take_concurrent_copies ()
            FROM PUBLIC;

        CREATE EVENT TRIGGER pg_cubelet_on_reindex ON ddl_command_end
            WHEN TAG IN ('REINDEX')
            EXECUTE FUNCTION cubelet._carry_schedules ();
    "#,
    name = "pg_cubelet_carry_schedules",
    requires = [
        cubelet,
        "pg_cubelet_index_maintenance",
        _take_concurrent_copies
    ],
);
