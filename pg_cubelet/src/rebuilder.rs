//! A stale index's rebuild in a background worker of its own
//! ([`pg_cubelet_rebuild_main`]): its `REINDEX INDEX CONCURRENTLY`
//! waits for older transactions as long as they last, and the
//! database's worker ([`StaleRebuilds`]) goes on with its rounds
//! meanwhile, leaving the child's table alone. One child at a time
//! per database: it holds the [`REBUILD_LOCK_MAGIC`] advisory lock,
//! which outlives a worker that dies. The worker learns the outcome
//! from the catalog (`crate::maintain::pick_stale`) and, once the
//! child has waited on a lock for [`WAIT_WARN`], names what it
//! waits for in a WARNING.

use std::{
    panic::AssertUnwindSafe,
    time::{Duration, Instant},
};

use pgrx::{
    bgworkers::{
        BackgroundWorker, BackgroundWorkerBuilder,
        BackgroundWorkerStatus, DynamicBackgroundWorker,
        SignalWakeFlags,
    },
    prelude::*,
    spi::Spi,
};

use crate::maintain::{Due, StaleBackoff};

/// First key of the advisory lock a stale rebuild's child holds;
/// the second is the database oid.
pub(crate) const REBUILD_LOCK_MAGIC: i32 = 0x4342_5242; // b"CBRB"

/// How long the child waits on a lock before the worker names what
/// it waits for.
const WAIT_WARN: Duration = Duration::from_secs(300);

/// The child running a stale rebuild.
struct InFlight {
    handle: DynamicBackgroundWorker,
    index: pg_sys::Oid,
    table: pg_sys::Oid,
    /// `schema.index`, quoted.
    qualified: String,
    watch: WaitWatch,
}

/// The worker's side of the stale rebuilds: their retry delays, the
/// child in flight and the index of the one that ended.
pub(crate) struct StaleRebuilds {
    backoff: StaleBackoff,
    child: Option<InFlight>,
    /// The index whose child stopped, for the next pass to settle.
    finished: Option<pg_sys::Oid>,
    /// A WARNING for a missing slot went out since the last spawn.
    no_slot_warned: bool,
}

impl StaleRebuilds {
    pub(crate) fn new() -> Self {
        Self {
            backoff: StaleBackoff::new(),
            child: None,
            finished: None,
            no_slot_warned: false,
        }
    }

    /// Lets go of a child that stopped; [`Self::pass`] settles it.
    pub(crate) fn reap(&mut self) {
        let stopped = self.child.as_ref().is_some_and(|child| {
            matches!(
                child.handle.pid(),
                Err(BackgroundWorkerStatus::Stopped
                    | BackgroundWorkerStatus::PostmasterDied)
            )
        });
        if stopped {
            self.finished =
                self.child.take().map(|child| child.index);
        }
    }

    /// The tables a stale rebuild runs on: the child's, and the one
    /// the lock's holder reports building, a child whose worker
    /// died. Call it in a transaction.
    pub(crate) fn busy_tables(&self) -> Vec<pg_sys::Oid> {
        let mut busy: Vec<pg_sys::Oid> = Spi::connect(|client| {
            client
                .select(
                    r#"
                        SELECT p.relid
                        FROM
                            pg_catalog.pg_stat_progress_create_index
                            AS p
                        JOIN
                            pg_catalog.pg_locks AS l
                            ON l.pid = p.pid
                        WHERE
                            l.locktype = 'advisory'
                            AND l.granted
                            AND l.objsubid = 2
                            AND l.classid = $1
                            AND l.objid = $2::INTEGER
                            AND p.relid IS NOT NULL
                    "#,
                    None,
                    &[
                        REBUILD_LOCK_MAGIC.into(),
                        crate::pg::current_database().into(),
                    ],
                )
                .expect("pg_cubelet: busy table lookup failed")
                .filter_map(|row| {
                    row.get::<pg_sys::Oid>(1)
                        .expect("pg_cubelet: busy table column")
                })
                .collect()
        });
        busy.extend(self.child.as_ref().map(|child| child.table));

        busy
    }

    /// The round's stale pass: settles the child that ended, picks
    /// the next stale index and starts its child, or watches the one
    /// in flight. `pick`: `cubelet.auto_reindex` is on. Returns the
    /// stale indexes waiting, a running child counted, which keeps
    /// the worker from an idle exit. Call it in a transaction.
    pub(crate) fn pass(
        &mut self,
        pick: bool,
    ) -> u32 {
        let finished = self.finished.take();
        let (pending, due) = if pick {
            crate::maintain::pick_stale(finished, &mut self.backoff)
        } else {
            (0, None)
        };
        if let Some(child) = &mut self.child {
            child.monitor();

            return pending.max(1);
        }
        let Some(due) = due else {
            return pending;
        };
        // A child whose worker died still runs.
        if rebuild_lock_held() {
            return pending.max(1);
        }
        self.spawn(&due);

        pending
    }

    /// Starts the child rebuilding `due`'s index. Without a free
    /// `max_worker_processes` slot, a WARNING, once until a child
    /// starts again; the next round retries.
    fn spawn(
        &mut self,
        due: &Due,
    ) {
        let index = due.index_relid();
        let failures = self.backoff.failures(index);
        let builder = BackgroundWorkerBuilder::new(&format!(
            "pg_cubelet rebuild (index {index})"
        ))
        .set_type("pg_cubelet rebuild")
        .set_function("pg_cubelet_rebuild_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(None)
        .set_argument(Some(pg_sys::Datum::from(
            crate::pg::current_database(),
        )))
        .set_extra(&encode_extra(index, failures))
        // SAFETY: a backend global, set at startup.
        .set_notify_pid(unsafe { pg_sys::MyProcPid });
        match crate::worker::load_in_top_context(builder) {
            Ok(handle) => {
                self.no_slot_warned = false;
                self.child = Some(InFlight {
                    handle,
                    index,
                    table: due.table(),
                    qualified: due.qualified().to_string(),
                    watch: WaitWatch::default(),
                });
            }
            Err(()) if !self.no_slot_warned => {
                self.no_slot_warned = true;
                warning!(
                    "pg_cubelet: no background worker slot for the \
                     rebuild of the stale index {}; the next round \
                     retries; raise max_worker_processes (runbook: \
                     Upgrading)",
                    due.qualified()
                );
            }
            Err(()) => {}
        }
    }

    /// Ends the child (`cubelet.worker_enabled` off, the extension
    /// gone); the next worker drops the copy it leaves.
    pub(crate) fn terminate(&mut self) {
        if let Some(child) = self.child.take() {
            child.handle.terminate();
        }
    }

    /// Waits for the child to end: the test round's.
    #[cfg(feature = "pg_test")]
    pub(crate) fn wait(&mut self) {
        if let Some(child) = self.child.take() {
            let _ = child.handle.wait_for_shutdown();
        }
    }
}

impl InFlight {
    /// A WARNING once the child has waited on a lock for
    /// [`WAIT_WARN`], naming what it waits for, again only when
    /// that changes.
    fn monitor(&mut self) {
        let Ok(pid) = self.handle.pid() else {
            return;
        };
        let waiting = Spi::get_one_with_args::<bool>(
            r#"
                SELECT a.wait_event_type = 'Lock'
                FROM pg_catalog.pg_stat_activity AS a
                WHERE
                    a.pid = $1
            "#,
            &[pid.into()],
        )
        .expect("pg_cubelet: reading the rebuild's wait failed")
        .unwrap_or(false);
        let now = Instant::now();
        if !self.watch.waited_long(waiting, now) {
            return;
        }
        let blockers = blockers(pid);
        let pids = blockers.iter().map(|(pid, _)| *pid).collect();
        if !self.watch.blockers_changed(pids) {
            return;
        }
        let named: Vec<&str> =
            blockers.iter().map(|(_, what)| what.as_str()).collect();
        warning!(
            "pg_cubelet: the rebuild of the stale index {} has \
             waited {} min for {}; it goes on when they end: SELECT \
             pg_terminate_backend(<pid>) ends one, or SELECT \
             pg_cancel_backend({pid}) gives the rebuild up until its \
             next try",
            self.qualified,
            self.watch.waited(now).as_secs() / 60,
            named.join(", ")
        );
    }
}

/// The backends `pid` waits for, each with a description.
pub(crate) fn blockers(pid: i32) -> Vec<(i32, String)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        a.pid,
                        pg_catalog.format(
                            'pid %s (%s, %s, %s, open %s)',
                            a.pid,
                            a.usename,
                            a.application_name,
                            a.state,
                            pg_catalog.date_trunc(
                                'second',
                                pg_catalog.now() - a.xact_start
                            )
                        )
                    FROM pg_catalog.pg_stat_activity AS a
                    WHERE
                        a.pid = ANY (pg_catalog.pg_blocking_pids($1))
                    ORDER BY a.pid
                "#,
                None,
                &[pid.into()],
            )
            .expect(
                "pg_cubelet: reading the rebuild's blockers failed",
            )
            .filter_map(|row| {
                Some((
                    row.get::<i32>(1)
                        .expect("pg_cubelet: blocker pid column")?,
                    row.get::<String>(2)
                        .expect("pg_cubelet: blocker column")?,
                ))
            })
            .collect()
    })
}

/// Whether a child holds this database's rebuild lock. Call it in a
/// transaction.
fn rebuild_lock_held() -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM pg_catalog.pg_locks
                WHERE
                    locktype = 'advisory'
                    AND granted
                    AND objsubid = 2
                    AND classid = $1
                    AND objid = $2::INTEGER
            )
        "#,
        &[
            REBUILD_LOCK_MAGIC.into(),
            crate::pg::current_database().into(),
        ],
    )
    .expect("pg_cubelet: rebuild lock probe failed")
    .expect("pg_cubelet: EXISTS unexpectedly NULL")
}

/// The child's `bgw_extra`: the index and its failures so far.
fn encode_extra(
    index: pg_sys::Oid,
    failures: u32,
) -> String {
    format!("{} {failures}", index.to_u32())
}

/// [`encode_extra`]'s inverse; `None` for anything else.
fn decode_extra(extra: &str) -> Option<(pg_sys::Oid, u32)> {
    let (index, failures) = extra.split_once(' ')?;

    Some((
        pg_sys::Oid::from(index.parse::<u32>().ok()?),
        failures.parse().ok()?,
    ))
}

/// How long the child has waited on a lock, as the worker's rounds
/// see it, and whom the last WARNING named.
#[derive(Default)]
struct WaitWatch {
    since: Option<Instant>,
    warned: Vec<i32>,
}

impl WaitWatch {
    /// Whether the child, `waiting` now, has waited for
    /// [`WAIT_WARN`]; a round that finds it not waiting starts over.
    fn waited_long(
        &mut self,
        waiting: bool,
        now: Instant,
    ) -> bool {
        if !waiting {
            *self = Self::default();

            return false;
        }

        now.duration_since(*self.since.get_or_insert(now))
            >= WAIT_WARN
    }

    fn waited(
        &self,
        now: Instant,
    ) -> Duration {
        self.since.map_or(Duration::ZERO, |since| now - since)
    }

    /// Whether `blockers` are others than the last WARNING named;
    /// none is no news.
    fn blockers_changed(
        &mut self,
        mut blockers: Vec<i32>,
    ) -> bool {
        blockers.sort_unstable();
        if blockers.is_empty() || blockers == self.warned {
            return false;
        }
        self.warned = blockers;

        true
    }
}

/// Whether this database's rebuild lock was free and is now this
/// session's, held until it exits.
fn take_rebuild_lock() -> bool {
    Spi::get_one_with_args::<bool>(
        "SELECT pg_catalog.pg_try_advisory_lock($1, $2::INTEGER)",
        &[
            REBUILD_LOCK_MAGIC.into(),
            crate::pg::current_database().into(),
        ],
    )
    .expect("pg_cubelet: rebuild lock attempt failed")
    .expect("pg_cubelet: pg_try_advisory_lock unexpectedly NULL")
}

/// The child: in database `arg`, rebuilds the index its
/// `bgw_extra` names ([`encode_extra`]), then exits. A SIGTERM ends
/// it at its next interrupt check, as a client backend's.
// `no_mangle` + `pub`: Postgres `dlsym`s the entry point by name.
#[unsafe(no_mangle)]
#[pg_guard]
pub extern "C-unwind" fn pg_cubelet_rebuild_main(arg: pg_sys::Datum) {
    let dboid = pg_sys::Oid::from(arg.value() as u32);
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );
    crate::worker::use_backend_die();
    let Some((index, failures)) =
        decode_extra(BackgroundWorker::get_extra())
    else {
        warning!("pg_cubelet rebuild: no index to rebuild");

        return;
    };
    BackgroundWorker::connect_worker_to_spi_by_oid(Some(dboid), None);
    let ready =
        BackgroundWorker::transaction(AssertUnwindSafe(|| {
            crate::worker::pin_search_path();
            let (_, installed, idle) =
                crate::worker::worker_version();

            installed.is_some() && !idle && take_rebuild_lock()
        }));
    if ready {
        crate::maintain::rebuild_stale_in_child(index, failures);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_extra_round_trips_and_rejects_anything_else() {
        let index = pg_sys::Oid::from(16_384u32);
        assert_eq!(
            decode_extra(&encode_extra(index, 3)),
            Some((index, 3))
        );
        for bad in ["", "16384", "x 1", "16384 y", "detach"] {
            assert_eq!(decode_extra(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_wait_warns_after_the_threshold_once_per_blocker_set() {
        let start = Instant::now();
        let mut watch = WaitWatch::default();
        assert!(!watch.waited_long(true, start));
        let later = start + WAIT_WARN;
        assert!(watch.waited_long(true, later));
        assert_eq!(watch.waited(later), WAIT_WARN);
        assert!(watch.blockers_changed(vec![7, 3]));
        assert!(!watch.blockers_changed(vec![3, 7]), "same set");
        assert!(watch.blockers_changed(vec![3]), "one ended");
        assert!(!watch.blockers_changed(Vec::new()), "none");

        // A round that finds it not waiting starts over.
        assert!(!watch.waited_long(false, later));
        assert!(!watch.waited_long(true, later));
        assert!(watch.blockers_changed(vec![3]), "warned again");
    }
}
