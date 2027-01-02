//! What a failed or cut-short `REINDEX CONCURRENTLY` leaves: a
//! schedule on the swapped-out original ([`swapped_out`]),
//! its rebuild's copies ([`leftovers`]) and any other dead copy of
//! a scheduled index ([`dead_copies`]).

#![forbid(unsafe_code)]

use pgrx::{prelude::*, spi::Spi};

use super::round::Due;
use crate::pg::DbText;

/// Each schedule left on an invalid `<index>_ccold`, with the index
/// that took its name: a `REINDEX CONCURRENTLY` that failed after its
/// swap keeps the schedule on the swapped-out original, and dropping
/// that would purge it. Only the one valid, unscheduled index of the
/// same table and definition that has the original name (a prefix of
/// it, the name clipped, when long); with none or several, it stays.
pub(super) fn swapped_out() -> Vec<(pg_sys::Oid, pg_sys::Oid)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    WITH old AS (
                        SELECT
                            x.indexrelid,
                            x.indrelid,
                            x.indkey,
                            x.indclass,
                            x.indcollation,
                            x.indoption,
                            x.indexprs,
                            x.indpred,
                            c.relnamespace,
                            c.relam,
                            c.reloptions,
                            OCTET_LENGTH(c.relname) AS name_bytes,
                            SUBSTRING(c.relname
                                FROM '^(.*)_ccold[0-9]{0,9}$') AS base
                        FROM
                            cubelet.index_maintenance AS m
                        JOIN
                            pg_catalog.pg_index AS x
                            ON x.indexrelid = m.index_relid::OID
                        JOIN
                            pg_catalog.pg_class AS c
                            ON c.oid = x.indexrelid
                        WHERE
                            NOT x.indisvalid
                    ),
                    pair AS (
                        SELECT
                            o.indexrelid AS old_relid,
                            MIN(n.indexrelid) AS new_relid
                        FROM
                            old AS o
                        JOIN
                            pg_catalog.pg_index AS n
                            ON n.indrelid = o.indrelid
                        JOIN
                            pg_catalog.pg_class AS nc
                            ON nc.oid = n.indexrelid
                        WHERE
                            n.indisvalid
                            AND nc.relnamespace = o.relnamespace
                            AND STARTS_WITH(nc.relname, o.base)
                            -- Postgres clips a long name to fit
                            -- the suffix.
                            AND (nc.relname = o.base
                                OR o.name_bytes >= 60)
                            AND nc.relam = o.relam
                            AND n.indkey::TEXT = o.indkey::TEXT
                            AND n.indclass::TEXT = o.indclass::TEXT
                            AND n.indcollation::TEXT
                                = o.indcollation::TEXT
                            AND n.indoption::TEXT = o.indoption::TEXT
                            AND nc.reloptions IS NOT DISTINCT
                                FROM o.reloptions
                            AND n.indexprs::TEXT IS NOT DISTINCT
                                FROM o.indexprs::TEXT
                            AND n.indpred::TEXT IS NOT DISTINCT
                                FROM o.indpred::TEXT
                            AND NOT EXISTS (
                                    SELECT 1
                                    FROM cubelet.index_maintenance
                                    WHERE
                                        index_relid::OID
                                            = n.indexrelid
                                )
                        GROUP BY o.indexrelid
                        HAVING
                            COUNT(*) = 1
                    )

                    SELECT
                        p.old_relid,
                        p.new_relid
                    FROM pair AS p
                    WHERE
                        NOT EXISTS (
                                SELECT 1
                                FROM pair AS q
                                WHERE
                                    q.new_relid = p.new_relid
                                    AND q.old_relid <> p.old_relid
                            )
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: swapped-out schedule lookup failed")
            .map(|row| {
                (
                    crate::spi::col(&row, "old_relid"),
                    crate::spi::col(&row, "new_relid"),
                )
            })
            .collect()
    })
}

/// Moves the schedule of `old` to `new`, which replaced it in a
/// `REINDEX CONCURRENTLY` ([`swapped_out`], `table::move_to_copy`).
pub(super) fn move_schedule(
    old: pg_sys::Oid,
    new: pg_sys::Oid,
) {
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                index_relid = $2::OID::REGCLASS
            WHERE
                index_relid::OID = $1
        "#,
        &[old.into(), new.into()],
    )
    .expect("pg_cubelet: swapped-out schedule move failed");
    let name = |index| {
        crate::pg::relation_name(index).map_or_else(
            || format!("oid {index}"),
            |(schema, name)| {
                crate::errors::qualified(Some(&schema), &name)
            },
        )
    };
    log!(
        "pg_cubelet: maintenance schedule moved from {} to {}, which \
         replaced it in a REINDEX CONCURRENTLY",
        name(old),
        name(new)
    );
}

/// `DROP INDEX CONCURRENTLY` for each copy a failed rebuild of
/// `due` left behind: an invalid `<index>_ccnew` (unfinished) or
/// `_ccold` (swapped out) of its exact definition that was not
/// there before. A user's own concurrent build is never one.
pub(super) fn leftovers(due: &Due) -> Vec<DbText> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT DISTINCT
                        pg_catalog.format(
                            'DROP INDEX CONCURRENTLY %I.%I',
                            ln.nspname,
                            lc.relname
                        )
                    FROM
                        pg_catalog.pg_index AS n
                    JOIN
                        pg_catalog.pg_class AS nc
                        ON nc.oid = n.indexrelid
                    JOIN
                        pg_catalog.pg_index AS l
                        ON l.indrelid = n.indrelid
                        AND l.indexrelid <> n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS lc
                        ON lc.oid = l.indexrelid
                    JOIN
                        pg_catalog.pg_namespace AS ln
                        ON ln.oid = lc.relnamespace
                    CROSS JOIN LATERAL (
                        SELECT
                            SUBSTRING(
                                lc.relname
                                FROM '^(.*)_cc(new|old)[0-9]{0,9}$'
                            ) AS base
                    ) AS b
                    WHERE
                        -- The index and its copy by oid too: a
                        -- rename since leaves neither the name.
                        n.indexrelid IN (
                            pg_catalog.to_regclass($1)::OID, $5, $6
                        )
                        AND n.indrelid = $2
                        AND NOT l.indisvalid
                        AND l.indexrelid <> ALL ($3)
                        AND STARTS_WITH($4, b.base)
                        -- Postgres clips a long name to fit the
                        -- suffix.
                        AND (b.base = $4
                            OR OCTET_LENGTH(lc.relname) >= 60)
                        AND lc.relam = nc.relam
                        AND l.indkey::TEXT = n.indkey::TEXT
                        AND l.indclass::TEXT = n.indclass::TEXT
                        AND l.indcollation::TEXT
                            = n.indcollation::TEXT
                        AND l.indoption::TEXT = n.indoption::TEXT
                        AND lc.reloptions IS NOT DISTINCT
                            FROM nc.reloptions
                        AND l.indexprs::TEXT IS NOT DISTINCT
                            FROM n.indexprs::TEXT
                        AND l.indpred::TEXT IS NOT DISTINCT
                            FROM n.indpred::TEXT
                "#,
                None,
                &[
                    due.qualified.clone().into(),
                    due.table_relid.into(),
                    due.invalid_before.clone().into(),
                    due.name.clone().into(),
                    due.index_relid.into(),
                    super::carry::kept_copy(due.index_relid).into(),
                ],
            )
            .expect("pg_cubelet: rebuild leftover lookup failed")
            .filter_map(|row| {
                row.get::<DbText>(1)
                    .expect("pg_cubelet: rebuild leftover drop")
            })
            .collect()
    })
}

/// Whether an index build runs on `index`'s table, of which a
/// client's `REINDEX CONCURRENTLY` is one: a rebuild would wait for
/// it, and its copy is not dead.
pub(super) fn is_building(index: pg_sys::Oid) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    pg_catalog.pg_stat_progress_create_index AS p
                JOIN
                    pg_catalog.pg_class AS t
                    ON p.relid IN (t.oid, t.reltoastrelid)
                JOIN
                    pg_catalog.pg_index AS x
                    ON x.indrelid = t.oid
                WHERE
                    p.datname = pg_catalog.current_database()
                    AND x.indexrelid = $1
            )
        "#,
        &[index.into()],
    )
    .expect("pg_cubelet: the running build lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// Whether another session holds, or waits for, the lock on `table`
/// of a `REINDEX CONCURRENTLY` or `CREATE INDEX CONCURRENTLY` (a
/// VACUUM's and an ANALYZE's too). A `DROP INDEX CONCURRENTLY` would
/// wait for it with a snapshot that the build waits out in turn: a
/// deadlock, which may end the build. Unlike [`is_building`], it
/// finds one that only waited for the worker's lock and reports no
/// progress yet.
pub(super) fn may_be_building(table: pg_sys::Oid) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM
                    pg_catalog.pg_locks AS l
                JOIN
                    pg_catalog.pg_database AS d
                    ON d.oid = l.database
                WHERE
                    d.datname = pg_catalog.current_database()
                    AND l.locktype = 'relation'
                    AND l.relation = $1
                    AND l.mode = 'ShareUpdateExclusiveLock'
                    AND l.pid <> pg_catalog.pg_backend_pid()
            )
        "#,
        &[table.into()],
    )
    .expect("pg_cubelet: the table's lock lookup failed")
    .expect("pg_cubelet: EXISTS is NULL")
}

/// A dead copy of a scheduled index, which [`dead_copies`] found.
pub(crate) struct DeadCopy {
    /// Its `DROP INDEX CONCURRENTLY IF EXISTS` (`IF EXISTS`: a
    /// client may drop it first).
    statement: DbText,
    /// The table's owner, as whom the drop runs.
    owner: pg_sys::Oid,
    table: pg_sys::Oid,
}

impl DeadCopy {
    pub(super) fn owner(&self) -> pg_sys::Oid {
        self.owner
    }

    pub(super) fn table(&self) -> pg_sys::Oid {
        self.table
    }

    pub(super) fn statement(&self) -> &DbText {
        &self.statement
    }
}

/// The dead copies of the scheduled indexes: each invalid
/// `<index>_ccnew` or `_ccold` of a valid scheduled index's exact
/// definition, itself unscheduled. A rebuild a shutdown cut short
/// leaves one, as does anyone's failed `REINDEX CONCURRENTLY`;
/// Postgres's docs say to drop it. Skips a table with an index
/// build running, which may be the copy's own. Only those `of` one
/// index, if given. Empty while `cubelet.auto_maintain` is off.
pub(super) fn dead_copies(of: Option<pg_sys::Oid>) -> Vec<DeadCopy> {
    if !crate::gucs::AUTO_MAINTAIN.get() {
        return Vec::new();
    }

    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        pg_catalog.format(
                            'DROP INDEX CONCURRENTLY IF EXISTS %I.%I',
                            ln.nspname,
                            lc.relname
                        ) AS statement,
                        t.relowner AS owner,
                        n.indrelid AS table_relid
                    FROM
                        cubelet.index_maintenance AS m
                    JOIN
                        pg_catalog.pg_index AS n
                        ON n.indexrelid = m.index_relid::OID
                    JOIN
                        pg_catalog.pg_class AS nc
                        ON nc.oid = n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS t
                        ON t.oid = n.indrelid
                    JOIN
                        pg_catalog.pg_index AS l
                        ON l.indrelid = n.indrelid
                        AND l.indexrelid <> n.indexrelid
                    JOIN
                        pg_catalog.pg_class AS lc
                        ON lc.oid = l.indexrelid
                    JOIN
                        pg_catalog.pg_namespace AS ln
                        ON ln.oid = lc.relnamespace
                    CROSS JOIN LATERAL (
                        SELECT
                            SUBSTRING(
                                lc.relname
                                FROM '^(.*)_cc(new|old)[0-9]{0,9}$'
                            ) AS base
                    ) AS b
                    WHERE
                        n.indisvalid
                        AND ($1 IS NULL OR n.indexrelid = $1)
                        AND NOT l.indisvalid
                        AND STARTS_WITH(nc.relname, b.base)
                        -- Postgres clips a long name to fit the
                        -- suffix.
                        AND (b.base = nc.relname
                            OR OCTET_LENGTH(lc.relname) >= 60)
                        AND lc.relam = nc.relam
                        AND l.indkey::TEXT = n.indkey::TEXT
                        AND l.indclass::TEXT = n.indclass::TEXT
                        AND l.indcollation::TEXT
                            = n.indcollation::TEXT
                        AND l.indoption::TEXT = n.indoption::TEXT
                        AND lc.reloptions IS NOT DISTINCT
                            FROM nc.reloptions
                        AND l.indexprs::TEXT IS NOT DISTINCT
                            FROM n.indexprs::TEXT
                        AND l.indpred::TEXT IS NOT DISTINCT
                            FROM n.indpred::TEXT
                        AND NOT EXISTS (
                            SELECT 1
                            FROM cubelet.index_maintenance
                            WHERE
                                index_relid::OID = l.indexrelid
                        )
                        -- A build in progress may be the copy's: a
                        -- REINDEX TABLE reports the TOAST table once
                        -- past its indexes.
                        AND NOT EXISTS (
                            SELECT 1
                            FROM
                                pg_catalog
                                .pg_stat_progress_create_index AS p
                            JOIN
                                pg_catalog.pg_database AS d
                                ON d.oid = p.datid
                            WHERE
                                d.datname
                                    = pg_catalog.current_database()
                                AND p.relid IN (n.indrelid,
                                    t.reltoastrelid)
                        )
                    ORDER BY ln.nspname, lc.relname
                "#,
                None,
                &[of.into()],
            )
            .expect("pg_cubelet: dead copy lookup failed")
            .map(|row| DeadCopy {
                statement: crate::spi::col(&row, "statement"),
                owner: crate::spi::col(&row, "owner"),
                table: crate::spi::col(&row, "table_relid"),
            })
            .collect()
    })
}
