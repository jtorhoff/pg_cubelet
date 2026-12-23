//! Flat indexes a round schedules itself, and those whose rebuild
//! waits (module docs of `maintain`, "Flat indexes").

#![forbid(unsafe_code)]

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    panic::UnwindSafe,
};

use pgrx::{prelude::*, spi::Spi};

use super::{
    ACCESS_SHARE, compute_drift, flat_growth,
    round::{freed, is_contention, last_held, unless_held},
    table::schedule_by_worker,
};
use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        metapage,
    },
    guard, pg,
};

/// The valid pg_cubelet indexes without a schedule, each with its
/// file (`relfilenode`): those [`schedule_outgrown`] asks.
fn unscheduled() -> Vec<(pg_sys::Oid, pg_sys::Oid)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        c.oid AS index_relid,
                        c.relfilenode
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_am AS a
                        ON a.oid = c.relam
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    WHERE
                        a.amname = 'cubelet'
                        AND c.relkind = 'i'
                        -- Another session's temporary table is
                        -- not readable.
                        AND c.relpersistence <> 't'
                        -- No copy of a rebuild, unfinished or
                        -- dead.
                        AND x.indisvalid
                        AND NOT EXISTS (
                                SELECT 1
                                FROM cubelet.index_maintenance AS m
                                WHERE
                                    m.index_relid::OID = c.oid
                            )
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: unscheduled index listing failed")
            .map(|row| {
                let oid = |column: &str| {
                    crate::spi::col::<pg_sys::Oid>(&row, column)
                };

                (oid("index_relid"), oid("relfilenode"))
            })
            .collect()
    })
}

/// What [`asked`] found of an index.
pub(super) enum Found<T> {
    /// A lock on it would make the read wait (a `REINDEX` holds its
    /// to the end): the next round asks again.
    Locked,
    /// Gone, or no pg_cubelet index.
    NotOurs,
    Read(T),
}

/// What `ask` reads of the pg_cubelet index `index_relid`.
/// The rollback gives the lock back, so a round holds one at a
/// time, and an ERROR stays this index's.
fn asked<T>(
    index_relid: pg_sys::Oid,
    raise: impl Fn(&guard::Caught) -> bool,
    ask: impl FnOnce(Index) -> T + UnwindSafe,
) -> Result<Found<T>, guard::Caught> {
    const NO_LOCK: pg_sys::LOCKMODE =
        pg_sys::NoLock as pg_sys::LOCKMODE;

    guard::rolled_back_caught_unless(
        move || {
            if !pg::try_lock_relation(index_relid, ACCESS_SHARE) {
                return Found::Locked;
            }

            OpenIndex::open(index_relid, NO_LOCK)
                .map_or(Found::NotOurs, |open| {
                    Found::Read(ask(open.index()))
                })
        },
        raise,
    )
}

/// What [`schedule_outgrown`] found of an index last time.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// Nothing to ask while it keeps this file: it was built with
    /// lists, which only a rebuild changes, or cannot be read.
    Settled(pg_sys::Oid),
    /// Its read failed for a reason that can pass: asked again,
    /// reported once.
    Failing,
}

thread_local! {
    /// The unscheduled indexes [`schedule_outgrown`] has an answer
    /// for: a round passes over those settled in their current file.
    static ASKED: RefCell<HashMap<pg_sys::Oid, Asked>> =
        RefCell::new(HashMap::new());
}

/// Whether to schedule `index_relid`, an unscheduled index in
/// `file`: flat, grown by inserts to twice its `small_n_threshold`,
/// and of a table that holds lists by its statistics
/// ([`super::FlatGrowth::schedules`]).
fn outgrown(
    index_relid: pg_sys::Oid,
    file: pg_sys::Oid,
) -> bool {
    let before =
        ASKED.with_borrow(|asked| asked.get(&index_relid).copied());
    if before == Some(Asked::Settled(file)) {
        return false;
    }
    let answer = |answer: Option<Asked>| {
        ASKED.with_borrow_mut(|asked| match answer {
            Some(answer) => asked.insert(index_relid, answer),
            None => asked.remove(&index_relid),
        });
    };

    match asked(
        index_relid,
        guard::Caught::ends_the_call,
        flat_growth,
    ) {
        Ok(Found::Locked | Found::NotOurs) => false,
        Ok(Found::Read(None)) => {
            answer(Some(Asked::Settled(file)));

            false
        }
        Ok(Found::Read(Some(growth))) => {
            answer(None);

            growth.schedules()
        }
        Err(caught) => {
            // Once for a streak of failures that can pass.
            if before != Some(Asked::Failing) || !caught.transient {
                let name = pg::relation_name(index_relid)
                    .map_or_else(
                        || format!("oid {index_relid}"),
                        |(schema, name)| format!("{schema}.{name}"),
                    );
                warning!(
                    "pg_cubelet: reading index {name} failed \
                     (SQLSTATE {}: {}), so the worker cannot tell \
                     whether it is a flat index to schedule; \
                     REINDEX it if the error stays",
                    guard::sqlstate(caught.code),
                    caught.message
                );
            }
            answer(Some(if caught.transient {
                Asked::Failing
            } else {
                Asked::Settled(file)
            }));

            false
        }
    }
}

/// Schedules a round waits for (`worker::join`'s `lock_timeout`
/// each), at most.
pub(super) const WAITS_PER_ROUND: u32 = 3;

/// Schedules each unscheduled flat index that inserts grew to twice
/// its `small_n_threshold`, where an insert first warns, if its
/// table holds lists by its statistics: at the default threshold,
/// in the name of the round's role. This round finds it due
/// ([`verdict`]).
pub(super) fn schedule_outgrown() {
    let unscheduled = unscheduled();
    ASKED.with_borrow_mut(|asked| {
        let listed: HashSet<_> =
            unscheduled.iter().map(|(index, _)| *index).collect();
        asked.retain(|index, _| listed.contains(index));
    });
    // Those another transaction was scheduling come last, the one
    // tried longest ago first: a round waits for a few only, which
    // must not be the same each time.
    let mut unscheduled = unscheduled;
    unscheduled.sort_by_key(|&(index, _)| last_held(index));
    let mut waits = 0;
    for (index_relid, file) in unscheduled {
        if !outgrown(index_relid, file) {
            continue;
        }
        let Some(scheduled) = unless_held(Some(index_relid), || {
            schedule_by_worker(index_relid)
        }) else {
            waits += 1;
            if waits >= WAITS_PER_ROUND {
                break;
            }
            continue;
        };
        freed(index_relid);
        if let Some(name) = scheduled {
            log!(
                "pg_cubelet: flat index {name} has grown to twice \
                 its small_n_threshold: scheduled for maintenance \
                 at the default threshold, as \
                 cubelet.schedule_maintenance would, and rebuilt \
                 into lists"
            );
        }
    }
}

/// What a round tells an attempt of an index
/// (`_maintenance_attempt`'s `p_flat_due`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlatVerdict {
    /// It was built with lists: its search debt decides.
    Lists,
    /// Built flat, split since or not, and to be rebuilt
    /// ([`super::FlatGrowth::rebuilds`]).
    Rebuild,
    /// A flat index left as it is: a rebuild that leaves it flat
    /// changes nothing.
    Leave,
}

impl FlatVerdict {
    /// As `p_flat_due` takes it: `NULL` for one built with lists.
    pub(super) fn flat_due(self) -> Option<bool> {
        match self {
            FlatVerdict::Lists => None,
            FlatVerdict::Rebuild => Some(true),
            FlatVerdict::Leave => Some(false),
        }
    }
}

/// [`FlatVerdict`] of `index_relid` and its drift, read under one
/// lock it does not wait for; or the message of a read that raised,
/// for the round to record as a failed attempt. Raises it if another
/// transaction was in the way ([`unless_held`]).
pub(super) fn verdict(
    index_relid: pg_sys::Oid
) -> Result<Found<(FlatVerdict, f64)>, String> {
    let raise = |caught: &guard::Caught| {
        caught.ends_the_call() || is_contention(caught.code)
    };

    asked(index_relid, raise, |index| {
        let drift = compute_drift(index, &metapage::read(index));
        let verdict = match flat_growth(index) {
            None => FlatVerdict::Lists,
            Some(growth) if growth.rebuilds() => FlatVerdict::Rebuild,
            Some(_) => FlatVerdict::Leave,
        };

        (verdict, drift.fraction)
    })
    .map_err(|caught| caught.message)
}
