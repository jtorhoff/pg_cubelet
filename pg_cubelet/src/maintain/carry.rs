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
//! moved.

#![forbid(unsafe_code)]

use std::cell::RefCell;

use pgrx::{prelude::*, spi::Spi};

thread_local! {
    /// `(copied, copy)` index oids noted since the last trigger.
    static COPIES: RefCell<Vec<(pg_sys::Oid, pg_sys::Oid)>> =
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
/// copy of its table's one valid index of the same definition.
pub(crate) fn note_concurrent_copy(copy: pg_sys::Oid) {
    // Best effort: the REINDEX goes on without it.
    let found = crate::guard::isolated(move || {
        Spi::connect(|client| {
            client
                .select(COPIED_SQL, None, &[copy.into()])
                .expect("pg_cubelet: the copied index lookup failed")
                .filter_map(|row| {
                    row.get::<pg_sys::Oid>(1)
                        .expect("pg_cubelet: the copied index's oid")
                })
                .collect::<Vec<pg_sys::Oid>>()
        })
    });
    let twins = match found {
        Ok(twins) => twins,
        Err(caught) => {
            warning!(
                "pg_cubelet: the copied index's maintenance schedule \
                 will not move: {}",
                caught.message
            );
            return;
        }
    };
    if let [copied] = twins[..] {
        COPIES.with_borrow_mut(|copies| copies.push((copied, copy)));
    }
}

/// The `(copied, copy)` pairs noted since the last call, cleared.
pub(crate) fn take_concurrent_copies()
-> Vec<(pg_sys::Oid, pg_sys::Oid)> {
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
        BEGIN
            -- Drained whole first: stale pairs (a REINDEX that
            -- failed) must not outlive this statement.
            SELECT
                ARRAY_AGG(old_relid),
                ARRAY_AGG(new_relid)
            INTO
                v_old,
                v_new
            FROM cubelet._take_concurrent_copies();
            -- Only a REINDEX CONCURRENTLY drops the copied index.
            UPDATE cubelet.index_maintenance AS m
            SET
                index_relid = c.new_relid
            FROM
                UNNEST(v_old, v_new) AS c(old_relid, new_relid)
            JOIN
                pg_event_trigger_ddl_commands() AS d
                ON d.objid = c.new_relid
            WHERE
                m.index_relid::OID = c.old_relid
                AND NOT EXISTS (
                    SELECT 1
                    FROM pg_catalog.pg_class
                    WHERE
                        oid = c.old_relid
                );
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
