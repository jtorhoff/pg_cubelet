//! A stale index's rebuild in a background worker of its own
//! ([`pg_cubelet_rebuild_main`], `backend_type`
//! [`REBUILD_BACKEND`]): its `REINDEX INDEX CONCURRENTLY` waits for
//! older transactions as long as they last, and the database's
//! worker ([`StaleRebuilds`]) goes on with its rounds meanwhile,
//! leaving the child's table alone. One child at a time per
//! database, and at most `cubelet.max_rebuild_workers` across the
//! cluster, for which the launcher keeps slots free: the worker
//! counts the rebuild backends, which no SQL session can pass for,
//! a child whose worker died included. The worker learns the
//! outcome from the catalog (`crate::maintain::pick_stale`) and,
//! once the child has waited on a lock for [`WAIT_WARN`], names
//! what it waits for in a WARNING.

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

use crate::{
    gucs::MAX_REBUILD_WORKERS,
    maintain::{Due, StaleBackoff, Then},
};

/// The children's `backend_type` (`bgw_type`).
pub(crate) const REBUILD_BACKEND: &str = "pg_cubelet rebuild";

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

/// The worker's child.
enum Child {
    Idle,
    Running(InFlight),
    /// It stopped; the next [`StaleRebuilds::pass`] settles how its
    /// index's rebuild ended.
    Ended(pg_sys::Oid),
}

/// The worker's side of the stale rebuilds: their retry delays and
/// its child.
pub(crate) struct StaleRebuilds {
    backoff: StaleBackoff,
    child: Child,
    /// A WARNING for a missing slot went out since the last spawn.
    no_slot_warned: bool,
    /// A LOG that the cap holds a rebuild back went out since the
    /// last spawn.
    cap_logged: bool,
}

impl StaleRebuilds {
    pub(crate) fn new() -> Self {
        Self {
            backoff: StaleBackoff::new(),
            child: Child::Idle,
            no_slot_warned: false,
            cap_logged: false,
        }
    }

    /// Lets go of a child that stopped; [`Self::pass`] settles it.
    pub(crate) fn reap(&mut self) {
        let Child::Running(child) = &self.child else {
            return;
        };
        if matches!(
            child.handle.pid(),
            Err(BackgroundWorkerStatus::Stopped
                | BackgroundWorkerStatus::PostmasterDied)
        ) {
            self.child = Child::Ended(child.index);
        }
    }

    /// The tables a stale rebuild runs on in this database: its
    /// child's, and the one a child whose worker died reports
    /// building. Call it in a transaction.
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
                            pg_catalog.pg_stat_activity AS a
                            ON a.pid = p.pid
                        WHERE
                            a.backend_type = $1
                            AND p.datid = $2
                            AND p.relid IS NOT NULL
                    "#,
                    None,
                    &[
                        REBUILD_BACKEND.into(),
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
        if let Child::Running(child) = &self.child {
            busy.push(child.table);
        }

        busy
    }

    /// The round's stale pass: settles the child that ended, picks
    /// the next stale index and starts its child, or watches the one
    /// running. With `cubelet.auto_reindex` off, an ended child is
    /// forgotten: it may have ended for that, a skip and no failure.
    /// Returns the stale indexes waiting, a running
    /// child counted, which keeps the worker from an idle exit. Call
    /// it in a transaction.
    pub(crate) fn pass(&mut self) -> u32 {
        let running = match &mut self.child {
            Child::Running(child) => {
                child.monitor();
                true
            }
            Child::Idle | Child::Ended(_) => false,
        };
        if !crate::gucs::AUTO_REINDEX.get() {
            if !running {
                self.child = Child::Idle;
            }

            return u32::from(running);
        }
        let finished =
            match std::mem::replace(&mut self.child, Child::Idle) {
                Child::Ended(index) => Some(index),
                other => {
                    self.child = other;
                    None
                }
            };
        let found = crate::maintain::pick_stale(
            finished,
            &mut self.backoff,
            if running {
                Then::Count
            } else {
                Then::Pick
            },
        );
        if running {
            return found.pending.max(1);
        }
        let Some(due) = found.next else {
            return found.pending;
        };
        let others = rebuild_backends(Among::All);
        match may_start(others, MAX_REBUILD_WORKERS.get()) {
            Ok(()) => {
                self.cap_logged = false;
                self.spawn(&due);
            }
            // A child whose worker died still runs here.
            Err(Refusal::ThisDatabase) => {
                return found.pending.max(1);
            }
            Err(why) if !self.cap_logged => {
                // Its turn comes once another database's ends.
                self.cap_logged = true;
                log!(
                    "pg_cubelet: the rebuild of the stale index {} \
                     waits its turn: {why}",
                    due.qualified()
                );
            }
            Err(_) => {}
        }

        found.pending
    }

    /// Starts the child rebuilding `due`'s index. Without a free
    /// `max_worker_processes` slot, despite the launcher's reserve,
    /// a WARNING, once until a child starts again; the next round
    /// retries.
    fn spawn(
        &mut self,
        due: &Due,
    ) {
        let index = due.index_relid();
        let builder = BackgroundWorkerBuilder::new(&format!(
            "pg_cubelet rebuild (index {index})"
        ))
        .set_type(REBUILD_BACKEND)
        .set_function("pg_cubelet_rebuild_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(None)
        .set_argument(Some(pg_sys::Datum::from(
            crate::pg::current_database(),
        )))
        .set_extra(&index.to_u32().to_string())
        .set_notify_pid(crate::pg::my_proc_pid());
        match crate::worker::load_in_top_context(builder) {
            Ok(handle) => {
                self.no_slot_warned = false;
                self.child = Child::Running(InFlight {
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
                    "pg_cubelet: no free background worker slot for \
                     the rebuild of the stale index {}, though the \
                     launcher keeps {} free \
                     (cubelet.max_rebuild_workers): other processes \
                     use them; the next round retries; raise \
                     max_worker_processes (SELECT * FROM \
                     cubelet.doctor() shows the slots)",
                    due.qualified(),
                    MAX_REBUILD_WORKERS.get()
                );
            }
            Err(()) => {}
        }
    }

    /// Ends the child (`cubelet.worker_enabled` off, the extension
    /// gone); the next worker drops the copy it leaves.
    pub(crate) fn terminate(&mut self) {
        if let Child::Running(child) =
            std::mem::replace(&mut self.child, Child::Idle)
        {
            child.handle.terminate();
        }
    }

    /// As if a child had rebuilt `index` and ended.
    #[cfg(feature = "pg_test")]
    pub(crate) fn test_ended(
        &mut self,
        index: pg_sys::Oid,
    ) {
        self.child = Child::Ended(index);
    }

    /// Whether no child runs or waits to be settled.
    #[cfg(feature = "pg_test")]
    pub(crate) fn idle(&self) -> bool {
        matches!(self.child, Child::Idle)
    }

    /// How many times in a row `index`'s rebuild failed.
    #[cfg(feature = "pg_test")]
    pub(crate) fn failures(
        &self,
        index: pg_sys::Oid,
    ) -> u32 {
        self.backoff.failures(index)
    }

    /// Waits for the child to end: the test round's.
    #[cfg(feature = "pg_test")]
    pub(crate) fn wait(&mut self) {
        if let Child::Running(child) =
            std::mem::replace(&mut self.child, Child::Idle)
        {
            let _ = child.handle.wait_for_shutdown();
        }
    }
}

/// The rebuild backends other than this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Others {
    /// How many count against `cubelet.max_rebuild_workers`.
    counted: i32,
    /// One runs in this database.
    here: bool,
}

/// Why a rebuild may not start yet.
#[derive(Debug, PartialEq, Eq)]
enum Refusal {
    /// Another rebuild runs in this database.
    ThisDatabase,
    /// `counted` others run, at `cap`
    /// (`cubelet.max_rebuild_workers`).
    Cap { counted: i32, cap: i32 },
}

impl std::fmt::Display for Refusal {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match self {
            Self::ThisDatabase => {
                f.write_str("another rebuild runs in this database")
            }
            Self::Cap { counted, cap } => write!(
                f,
                "{counted} other rebuilds run, \
                 cubelet.max_rebuild_workers is {cap}"
            ),
        }
    }
}

/// Whether a rebuild may start beside `others` under `cap`
/// (`cubelet.max_rebuild_workers`).
fn may_start(
    others: Others,
    cap: i32,
) -> Result<(), Refusal> {
    if others.here {
        return Err(Refusal::ThisDatabase);
    }
    if others.counted >= cap {
        return Err(Refusal::Cap {
            counted: others.counted,
            cap,
        });
    }

    Ok(())
}

/// The `application_name` of a child past its turn.
const PAST_TURN: &str = "rebuilding";

/// Which other rebuild backends [`rebuild_backends`] counts.
#[derive(Clone, Copy)]
enum Among {
    /// All: the worker's, before it starts a child.
    All,
    /// Those that started before this child, and later ones past
    /// their turn ([`PAST_TURN`]): of two starting at once, the
    /// later waits for the earlier, never both for each other.
    Ahead,
    /// Only those that started before it: its check once it marked
    /// itself past its turn, for an earlier one that showed in
    /// `pg_stat_activity` too late for both checks to see the
    /// other.
    Earlier,
}

/// The other rebuild backends ([`Others`]) `among`. One that has
/// waited on a lock for [`WAIT_WARN`] (`pg_locks.waitstart`) counts
/// no more: an open transaction in one database must not hold up
/// the others'. Call it in a transaction.
fn rebuild_backends(among: Among) -> Others {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        (
                            COUNT(*) FILTER (
                                WHERE
                                    NOT EXISTS (
                                        SELECT 1
                                        FROM pg_catalog.pg_locks AS l
                                        WHERE
                                            l.pid = a.pid
                                            AND NOT l.granted
                                            AND l.waitstart
                                            < pg_catalog.now()
                                            - $3::INTERVAL
                                    )
                            )
                        )::INTEGER AS counted,
                        COALESCE(BOOL_OR(a.datid = $2), FALSE) AS here
                    FROM pg_catalog.pg_stat_activity AS a
                    WHERE
                        a.backend_type = $1
                        AND a.pid <> pg_catalog.pg_backend_pid()
                        AND (
                            NOT $4
                            OR ($5 AND a.application_name = $6)
                            OR (a.backend_start, a.pid) < (
                                SELECT s.backend_start, s.pid
                                FROM pg_catalog.pg_stat_activity AS s
                                WHERE
                                    s.pid
                                    = pg_catalog.pg_backend_pid()
                            )
                        )
                "#,
                None,
                &[
                    REBUILD_BACKEND.into(),
                    crate::pg::current_database().into(),
                    format!("{} seconds", WAIT_WARN.as_secs()).into(),
                    (!matches!(among, Among::All)).into(),
                    matches!(among, Among::Ahead).into(),
                    PAST_TURN.into(),
                ],
            )
            .expect("pg_cubelet: counting the rebuilds failed")
            .first();

        Others {
            counted: row
                .get::<i32>(1)
                .expect("pg_cubelet: rebuild count column")
                .unwrap_or(0),
            here: row
                .get::<bool>(2)
                .expect("pg_cubelet: rebuild here column")
                .unwrap_or(false),
        }
    })
}

/// Whether the launcher may start one more database's worker while
/// `slots` of `max` (`max_worker_processes`) are taken: it keeps
/// `reserve` (`cubelet.max_rebuild_workers`) of them for stale
/// rebuilds, more while more run, as children stuck on a lock do
/// not count against the cap.
pub(crate) fn room_for_worker(
    slots: Slots,
    reserve: i32,
    max: i32,
) -> bool {
    slots.others + 1 + slots.rebuilds.max(i64::from(reserve))
        <= i64::from(max)
}

/// The `max_worker_processes` slots in use.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Slots {
    /// By stale rebuilds.
    pub(crate) rebuilds: i64,
    /// By every other background worker.
    pub(crate) others: i64,
}

/// The slots in use ([`Slots`]): every background worker
/// `pg_stat_activity` shows (the launcher, the databases' workers,
/// stale rebuilds, parallel workers, other extensions'), told apart
/// from the processes that take no slot by their `backend_type`.
/// Call it in a transaction.
pub(crate) fn background_workers_in_use() -> Slots {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        COUNT(*) FILTER (
                            WHERE a.backend_type = $1
                        ) AS rebuilds,
                        COUNT(*) FILTER (
                            WHERE a.backend_type <> $1
                        ) AS others
                    FROM pg_catalog.pg_stat_activity AS a
                    WHERE
                        a.backend_type NOT IN (
                            'archiver',
                            'autovacuum launcher',
                            'autovacuum worker',
                            'background writer',
                            'checkpointer',
                            'client backend',
                            'dead-end client backend',
                            'io worker',
                            'slotsync worker',
                            'standalone backend',
                            'startup',
                            'walreceiver',
                            'walsender',
                            'walsummarizer',
                            'walwriter'
                        )
                "#,
                None,
                &[REBUILD_BACKEND.into()],
            )
            .expect("pg_cubelet: counting background workers failed")
            .first();
        let count = |column: usize| {
            row.get::<i64>(column)
                .expect("pg_cubelet: slot count column")
                .unwrap_or(0)
        };

        Slots {
            rebuilds: count(1),
            others: count(2),
        }
    })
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
        let Some(waited) =
            self.watch.observe(waiting, Instant::now())
        else {
            return;
        };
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
            waited.as_secs() / 60,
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

/// How long the child has waited on a lock, as the worker's rounds
/// see it, and whom the last WARNING named.
#[derive(Default)]
struct WaitWatch {
    since: Option<Instant>,
    warned: Vec<i32>,
}

impl WaitWatch {
    /// Notes whether the child is `waiting` now; how long it has,
    /// once that is [`WAIT_WARN`] or more. A round that finds it not
    /// waiting starts over.
    fn observe(
        &mut self,
        waiting: bool,
        now: Instant,
    ) -> Option<Duration> {
        if !waiting {
            *self = Self::default();

            return None;
        }
        let waited = now - *self.since.get_or_insert(now);

        (waited >= WAIT_WARN).then_some(waited)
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

/// The child: in database `arg`, rebuilds the index whose oid its
/// `bgw_extra` holds, then exits. A SIGTERM ends it at its next
/// interrupt check, as a client backend's. Each early exit says
/// why in the server log; the worker then records a failure.
// `no_mangle` + `pub`: Postgres `dlsym`s the entry point by name.
#[unsafe(no_mangle)]
#[pg_guard]
pub extern "C-unwind" fn pg_cubelet_rebuild_main(arg: pg_sys::Datum) {
    let dboid = pg_sys::Oid::from(arg.value() as u32);
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );
    crate::worker::use_backend_die();
    let extra = BackgroundWorker::get_extra();
    let Ok(index) = extra.parse::<u32>().map(pg_sys::Oid::from)
    else {
        warning!(
            "pg_cubelet rebuild: bgw_extra {extra:?} names no index"
        );

        return;
    };
    BackgroundWorker::connect_worker_to_spi_by_oid(Some(dboid), None);
    let blocked =
        BackgroundWorker::transaction(AssertUnwindSafe(|| {
            crate::worker::pin_search_path();
            let (compiled, installed, idle) =
                crate::worker::worker_version();
            match installed {
                None => {
                    Some("pg_cubelet is not installed".to_string())
                }
                Some(installed) if idle => Some(format!(
                    "the extension is {installed}, this library \
                     {compiled}"
                )),
                Some(_) => None,
            }
        }));
    if let Some(why) = blocked {
        warning!(
            "pg_cubelet rebuild: index {} not rebuilt: {why}",
            index.to_u32()
        );

        return;
    }
    // Two children starting at once: the later waits its turn;
    // exiting early would be recorded as a failure.
    let mut announced = false;
    loop {
        if BackgroundWorker::sighup_received() {
            crate::pg::reload_config();
        }
        let Err(why) = take_turn() else {
            break;
        };
        if !announced {
            announced = true;
            log!(
                "pg_cubelet rebuild: index {} waits its turn: {why}",
                index.to_u32()
            );
        }
        // `false`: the postmaster died; a SIGTERM ends it at the
        // interrupt check inside.
        if !BackgroundWorker::wait_latch(Some(TURN_POLL)) {
            return;
        }
    }
    crate::maintain::rebuild_stale_in_child(index);
}

/// Whether this child's turn has come: under the cap, alone in its
/// database. Marked past its turn ([`PAST_TURN`]) before it checks
/// the earlier ones again, so of two that missed each other in
/// `pg_stat_activity` one sees the other.
fn take_turn() -> Result<(), Refusal> {
    let check = |among| {
        BackgroundWorker::transaction(|| {
            may_start(
                rebuild_backends(among),
                MAX_REBUILD_WORKERS.get(),
            )
        })
    };
    let name = |value: &str| {
        BackgroundWorker::transaction(|| {
            Spi::run_with_args(
                "SELECT pg_catalog.set_config('application_name', \
                 $1, FALSE)",
                &[value.into()],
            )
            .expect("pg_cubelet: setting application_name failed")
        })
    };
    check(Among::Ahead)?;
    name(PAST_TURN);
    let again = check(Among::Earlier);
    if again.is_err() {
        name("");
    }

    again
}

/// How often a child that waits its turn looks again.
const TURN_POLL: Duration = Duration::from_secs(1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wait_warns_after_the_threshold_once_per_blocker_set() {
        let start = Instant::now();
        let mut watch = WaitWatch::default();
        assert_eq!(watch.observe(true, start), None);
        let later = start + WAIT_WARN;
        assert_eq!(watch.observe(true, later), Some(WAIT_WARN));
        assert!(watch.blockers_changed(vec![7, 3]));
        assert!(!watch.blockers_changed(vec![3, 7]), "same set");
        assert!(watch.blockers_changed(vec![3]), "one ended");
        assert!(!watch.blockers_changed(Vec::new()), "none");

        // A round that finds it not waiting starts over.
        assert_eq!(watch.observe(false, later), None);
        assert_eq!(watch.observe(true, later), None);
        assert!(watch.blockers_changed(vec![3]), "warned again");
    }

    #[test]
    fn a_rebuild_starts_only_alone_here_and_under_the_cap() {
        let others = |counted, here| Others { counted, here };
        assert_eq!(may_start(others(0, false), 1), Ok(()));
        assert_eq!(may_start(others(1, false), 2), Ok(()));
        assert!(may_start(others(1, false), 1).is_err(), "cap");
        assert!(may_start(others(2, false), 1).is_err());
        assert_eq!(
            may_start(others(0, true), 4),
            Err(Refusal::ThisDatabase)
        );
        assert_eq!(
            may_start(others(2, false), 2),
            Err(Refusal::Cap { counted: 2, cap: 2 })
        );
    }

    #[test]
    fn the_launcher_keeps_the_rebuild_slots_free() {
        let slots = |others, rebuilds| Slots { rebuilds, others };
        // 8 slots, 1 kept: a 7th worker only while 6 run.
        assert!(room_for_worker(slots(6, 0), 1, 8));
        assert!(room_for_worker(slots(6, 1), 1, 8), "in the reserve");
        assert!(!room_for_worker(slots(7, 0), 1, 8));
        assert!(!room_for_worker(slots(5, 0), 3, 8));
        assert!(!room_for_worker(slots(0, 0), 64, 8));
        // Two rebuilds past a cap of 1, one stuck on a lock.
        assert!(!room_for_worker(slots(6, 2), 1, 8));
        assert!(room_for_worker(slots(5, 2), 1, 8));
        assert!(
            !room_for_worker(slots(i64::MAX - 70, 0), 64, 8),
            "no overflow"
        );
    }
}
