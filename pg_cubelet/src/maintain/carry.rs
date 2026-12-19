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
//! `schedule::settle`).

#![forbid(unsafe_code)]

use std::cell::RefCell;

use pgrx::{prelude::*, spi::Spi};

thread_local! {
    /// `(copied, copy, ambiguous)` index oids noted since the last
    /// trigger; ambiguous: one of several candidates.
    static COPIES: RefCell<Vec<(pg_sys::Oid, pg_sys::Oid, bool)>> =
        const { RefCell::new(Vec::new()) };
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

/// Notes the index `copy`, built by `REINDEX CONCURRENTLY`, as the
/// copy of its table's valid index of the same definition, or as
/// an ambiguous copy of each of several.
pub(crate) fn note_concurrent_copy(copy: pg_sys::Oid) {
    // Best effort: the REINDEX goes on without it, but for a
    // cancel or a termination, which are the REINDEX's to obey.
    let found = crate::guard::rolled_back_caught_unless(
        move || {
            Spi::connect(|client| {
                client
                    .select(COPIED_SQL, None, &[copy.into()])
                    .expect(
                        "pg_cubelet: the copied index lookup failed",
                    )
                    .filter_map(|row| {
                        row.get::<pg_sys::Oid>(1).expect(
                            "pg_cubelet: the copied index's oid",
                        )
                    })
                    .collect::<Vec<pg_sys::Oid>>()
            })
        },
        crate::guard::Caught::ends_the_call,
    );
    let twins = match found {
        Ok(twins) => twins,
        Err(caught) => {
            pg_sys::panic::ErrorReport::new(
                PgSqlErrorCode::ERRCODE_WARNING,
                format!(
                    "pg_cubelet: the copied index's maintenance \
                     schedule will not move: {}",
                    caught.message
                ),
                pgrx::function_name!(),
            )
            .set_hint(
                "if the index was scheduled, run \
                 cubelet.schedule_maintenance(idx) on it again after \
                 the REINDEX; cubelet.maintenance_status() lists the \
                 schedules",
            )
            .report(PgLogLevel::WARNING);

            return;
        }
    };
    let ambiguous = twins.len() > 1;
    // The worker moves its own rebuild's schedule (`settle`): an
    // ambiguous pair would only tell it to.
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
        CREATE FUNCTION cubelet._carry_schedules ()
            RETURNS event_trigger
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
            -- A copy scheduled since its swap keeps its own
            -- schedule: the copied index's stays, to be purged.
            UPDATE cubelet.index_maintenance AS m
            SET
                index_relid = c.new_relid
            FROM
                UNNEST(v_old, v_new, v_ambiguous)
                    AS c(old_relid, new_relid, ambiguous)
            JOIN
                pg_event_trigger_ddl_commands() AS d
                ON d.objid = c.new_relid
            WHERE
                m.index_relid::OID = c.old_relid
                AND NOT c.ambiguous
                AND NOT EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_class
                    WHERE
                        oid = c.old_relid
                )
                AND NOT EXISTS (
                    SELECT 1
                    FROM cubelet.index_maintenance AS s
                    WHERE
                        s.index_relid::OID = c.new_relid
                );
            -- A scheduled index one of several copies replaced: its
            -- schedule stays behind, to be purged.
            FOR v_rebuilt, v_threshold IN
                SELECT
                    ARRAY_AGG(DISTINCT c.new_relid::REGCLASS::TEXT),
                    m.drift_threshold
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
                GROUP BY c.old_relid, m.drift_threshold
            LOOP
                RAISE NOTICE USING
                    MESSAGE = 'pg_cubelet: the table has another '
                        || 'index of the same definition, so the '
                        || 'maintenance schedule did not follow '
                        || 'REINDEX CONCURRENTLY to '
                        || ARRAY_TO_STRING(v_rebuilt, ' or '),
                    HINT = FORMAT(
                        'Schedule the rebuilt index again: SELECT '
                            || 'cubelet.schedule_maintenance(%s, %s)',
                        CASE
                            WHEN CARDINALITY(v_rebuilt) = 1
                                THEN QUOTE_LITERAL(v_rebuilt[1])
                            ELSE '''<index>'''
                        END,
                        v_threshold
                    );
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
