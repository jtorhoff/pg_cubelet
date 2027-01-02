//! Round requests: a backend asks for a maintenance round in its
//! database now, which the worker would start only after its nap,
//! or the launcher after the respawn cooldown (`worker`).
//!
//! A table of database oids in shared memory, so only with the
//! library preloaded, as the launcher is. A backend marks its
//! database and sets the launcher's latch ([`request_round`]); the
//! launcher's tick takes the marks ([`take`]) and wakes or spawns
//! those databases' workers.
//!
//! A request can be lost (a full table, a worker on its way out or
//! one the launcher does not track, a launcher restarting) or wait
//! (`cubelet.worker_enabled` off, a second ask within one nap):
//! the worker's own rounds find the same work, later.

use std::{
    collections::HashSet,
    sync::atomic::{
        AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use pgrx::{PGRXSharedMemory, PgAtomic, pg_shmem_init, pg_sys};

/// Databases that can wait for one tick of the launcher.
const SLOTS: usize = 32;

/// The requests; every field an atomic, so no lock.
struct Requests {
    /// The launcher's pid; 0 before its first start.
    launcher: AtomicI32,
    /// The databases that want a round.
    wanted: Marks,
    /// The databases whose log says that `track_counts` is off: kept
    /// here, as an idle worker exits and another takes its place.
    uncounted: Marks,
    /// The databases that have waited long for a worker slot
    /// (`worker::SlotWaits`), as the launcher last found.
    no_slot: Marks,
    /// The databases a worker has begun a round in and not ended
    /// one: with no worker there, its last round was cut off.
    in_round: Marks,
    /// The tables whose dead copies wait for their next drop
    /// (`maintain::concurrent`): longer than an idle worker lives.
    pauses: Pauses,
}

/// A table whose next drop waits.
struct Pause {
    /// The database's oid above the table's; 0: free.
    table: AtomicU64,
    /// Until when, in seconds since the epoch.
    until: AtomicU64,
}

type Pauses = [Pause; SLOTS];

const fn no_pauses() -> Pauses {
    [const {
        Pause {
            table: AtomicU64::new(0),
            until: AtomicU64::new(0),
        }
    }; SLOTS]
}

/// Has `table` wait until `until`, `now` being before. Not with each
/// slot taken by another that waits: it is then tried again sooner.
fn pause_until(
    pauses: &Pauses,
    table: u64,
    now: u64,
    until: u64,
) {
    for pause in pauses {
        let held = pause.table.load(Ordering::Acquire);
        let is_free = held == table
            || pause.until.load(Ordering::Acquire) <= now;
        // One worker serves a database, but another database's may
        // take the slot meanwhile.
        if is_free
            && pause
                .table
                .compare_exchange(
                    held,
                    table,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            pause.until.store(until, Ordering::Release);

            return;
        }
    }
}

/// Whether `table` waits at `now`, for `most` seconds at the most: a
/// clock set back does not make it longer.
fn is_waiting(
    pauses: &Pauses,
    table: u64,
    now: u64,
    most: u64,
) -> bool {
    pauses.iter().any(|pause| {
        let until = pause.until.load(Ordering::Acquire);

        pause.table.load(Ordering::Acquire) == table
            && now < until
            && until - now <= most
    })
}

/// The oids of databases; 0: free.
type Marks = [AtomicU32; SLOTS];

const fn no_marks() -> Marks {
    [const { AtomicU32::new(0) }; SLOTS]
}

/// Marks `database`: whether that is new, `None` if no slot is free.
fn mark(
    marks: &Marks,
    database: pg_sys::Oid,
) -> Option<bool> {
    let database = database.to_u32();
    let marked =
        |slot: &AtomicU32| slot.load(Ordering::Acquire) == database;
    if marks.iter().any(marked) {
        return Some(false);
    }

    for slot in marks {
        match slot.compare_exchange(
            0,
            database,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(true),
            // Another backend marked it meanwhile.
            Err(held) if held == database => return Some(false),
            Err(_) => {}
        }
    }

    None
}

/// Whether `database` is marked.
fn is_marked(
    marks: &Marks,
    database: pg_sys::Oid,
) -> bool {
    marks
        .iter()
        .any(|slot| slot.load(Ordering::Acquire) == database.to_u32())
}

/// Has `marks` hold `databases` and no other, as far as they fit.
fn mark_only(
    marks: &Marks,
    databases: &[pg_sys::Oid],
) {
    for slot in marks {
        let marked = pg_sys::Oid::from(slot.load(Ordering::Acquire));
        if !databases.contains(&marked) {
            unmark(marks, marked);
        }
    }
    for &database in databases {
        mark(marks, database);
    }
}

/// Clears `database`'s mark; whether there was one.
fn unmark(
    marks: &Marks,
    database: pg_sys::Oid,
) -> bool {
    marks.iter().any(|slot| {
        slot.compare_exchange(
            database.to_u32(),
            0,
            Ordering::AcqRel,
            Ordering::Relaxed,
        )
        .is_ok()
    })
}

// SAFETY: atomics only, no pointer: the same in every process.
unsafe impl PGRXSharedMemory for Requests {}

impl Requests {
    const fn new() -> Self {
        Self {
            launcher: AtomicI32::new(0),
            wanted: no_marks(),
            uncounted: no_marks(),
            no_slot: no_marks(),
            in_round: no_marks(),
            pauses: no_pauses(),
        }
    }

    /// Marks `database`. `false` if it was marked or no slot is
    /// free: nothing new to tell the launcher.
    fn want(
        &self,
        database: pg_sys::Oid,
    ) -> bool {
        mark(&self.wanted, database) == Some(true)
    }

    /// The marked databases, their marks cleared. Those to `keep`
    /// are left out and stay marked, so that asking for them again
    /// tells the launcher nothing.
    fn take(
        &self,
        keep: impl Fn(pg_sys::Oid) -> bool,
    ) -> HashSet<pg_sys::Oid> {
        let mut asked = HashSet::new();
        for slot in &self.wanted {
            let marked = slot.load(Ordering::Acquire);
            if marked == 0 {
                continue;
            }
            let database = pg_sys::Oid::from(marked);
            if !keep(database)
                && slot
                    .compare_exchange(
                        marked,
                        0,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    )
                    .is_ok()
            {
                asked.insert(database);
            }
        }

        asked
    }
}

// SAFETY: no other shared memory has this name.
static REQUESTS: PgAtomic<Requests> =
    unsafe { PgAtomic::new(c"pg_cubelet round requests") };

/// Whether this process has [`REQUESTS`]: set where the postmaster
/// makes it, and inherited.
static ATTACHED: AtomicBool = AtomicBool::new(false);

/// Asks Postgres for [`REQUESTS`]. Only while
/// `shared_preload_libraries` is loaded: later no shared memory is
/// given out.
pub(crate) fn init() {
    pg_shmem_init!(
        REQUESTS = {
            ATTACHED.store(true, Ordering::Release);
            Requests::new()
        }
    );
}

fn requests() -> Option<&'static Requests> {
    ATTACHED.load(Ordering::Acquire).then(|| REQUESTS.get())
}

/// Asks the launcher for a round in this database. Nothing without
/// the preload: then no launcher runs either.
pub(crate) fn request_round() {
    let Some(requests) = requests() else {
        return;
    };
    if requests.want(crate::pg::current_database()) {
        crate::pg::set_latch(
            requests.launcher.load(Ordering::Acquire),
        );
    }
}

/// Whether to say that this database's searches are not `counted`:
/// they are not, and it was not said since they last were.
pub(crate) fn newly_uncounted(counted: bool) -> bool {
    // Without the preload no worker runs, and a process of its own
    // remembers for itself.
    static HERE: Marks = no_marks();
    let marks = requests().map_or(&HERE, |r| &r.uncounted);

    newly(marks, crate::pg::current_database(), counted)
}

/// [`newly_uncounted`] of `database` by `marks`. With no slot free
/// (a dropped database keeps its own) it is said each time: better
/// than not at all.
fn newly(
    marks: &Marks,
    database: pg_sys::Oid,
    counted: bool,
) -> bool {
    if counted {
        unmark(marks, database);

        return false;
    }

    mark(marks, database).unwrap_or(true)
}

/// The databases that have waited long for a worker slot are now
/// `databases`: the launcher's, each tick.
pub(super) fn publish_no_slot(databases: &[pg_sys::Oid]) {
    if let Some(requests) = requests() {
        mark_only(&requests.no_slot, databases);
    }
}

/// This database's worker begins a round, or has ended one.
pub(super) fn note_round(begins: bool) {
    let Some(requests) = requests() else {
        return;
    };
    let database = crate::pg::current_database();
    if begins {
        mark(&requests.in_round, database);
    } else {
        unmark(&requests.in_round, database);
    }
}

/// Without the preload no worker runs, and a process of its own
/// remembers for itself.
fn pauses() -> &'static Pauses {
    static HERE: Pauses = no_pauses();

    requests().map_or(&HERE, |requests| &requests.pauses)
}

fn in_this_database(table: pg_sys::Oid) -> u64 {
    u64::from(crate::pg::current_database().to_u32()) << 32
        | u64::from(table.to_u32())
}

fn seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Has the drops of the dead copies of `table` wait for `time`,
/// whichever worker comes to them.
pub(crate) fn pause_drops(
    table: pg_sys::Oid,
    time: Duration,
) {
    let now = seconds();
    pause_until(
        pauses(),
        in_this_database(table),
        now,
        now + time.as_secs(),
    );
}

/// Whether `table` waits by [`pause_drops`] of `time`.
pub(crate) fn drops_paused(
    table: pg_sys::Oid,
    time: Duration,
) -> bool {
    is_waiting(
        pauses(),
        in_this_database(table),
        seconds(),
        time.as_secs(),
    )
}

/// TEST-ONLY: ends every pause, as their time does.
#[cfg(feature = "pg_test")]
pub(crate) fn test_end_pauses() {
    for pause in pauses() {
        pause.until.store(0, Ordering::Release);
    }
}

/// Why this database's maintenance does not run though the launcher
/// does, as `cubelet.doctor()` tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Trouble {
    /// No background worker slot is free for its worker.
    NoSlot,
    /// Its last worker ended in the middle of a round.
    CutOff,
}

/// This database's [`Trouble`], `None` too without the preload.
pub(crate) fn trouble() -> Option<Trouble> {
    let requests = requests()?;
    let database = crate::pg::current_database();
    if is_marked(&requests.no_slot, database) {
        return Some(Trouble::NoSlot);
    }

    (is_marked(&requests.in_round, database)
        && !super::worker_lock_held_for(database))
    .then_some(Trouble::CutOff)
}

/// The launcher has started: [`request_round`] wakes this process.
pub(crate) fn launcher_started() {
    if let Some(requests) = requests() {
        requests
            .launcher
            .store(crate::pg::my_pid(), Ordering::Release);
    }
}

/// The databases asked for since the last call but those to `keep`,
/// which stay asked for.
pub(crate) fn take(
    keep: impl Fn(pg_sys::Oid) -> bool
) -> HashSet<pg_sys::Oid> {
    requests()
        .map_or_else(HashSet::new, |requests| requests.take(keep))
}

/// TEST-ONLY: whether `database` waits for the launcher, which
/// takes no request while `cubelet.worker_enabled` is off.
#[cfg(feature = "pg_test")]
pub(crate) fn wanted(database: pg_sys::Oid) -> bool {
    requests()
        .is_some_and(|requests| is_marked(&requests.wanted, database))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use pgrx::pg_sys::Oid;

    use super::{
        Requests, SLOTS, is_marked, is_waiting, mark, mark_only,
        newly, no_marks, no_pauses, pause_until,
    };

    fn db(oid: u32) -> Oid {
        Oid::from(oid)
    }

    #[test]
    fn a_database_is_marked_once_and_taken_once() {
        let requests = Requests::new();
        assert!(requests.want(db(5)));
        assert!(!requests.want(db(5)), "already marked");
        assert!(requests.want(db(16_384)));
        assert_eq!(
            requests.take(|_| false),
            HashSet::from([db(5), db(16_384)])
        );
        assert!(requests.take(|_| false).is_empty());
        assert!(requests.want(db(5)), "free again");
    }

    /// What bounds the launcher's ticks: a database it keeps is
    /// marked, so asking again tells it nothing.
    #[test]
    fn a_kept_database_stays_marked() {
        let requests = Requests::new();
        assert!(requests.want(db(5)));
        assert!(requests.want(db(6)));
        assert_eq!(
            requests.take(|database| database == db(5)),
            HashSet::from([db(6)])
        );
        assert!(!requests.want(db(5)), "kept");
        assert!(requests.want(db(6)), "taken");
        assert_eq!(
            requests.take(|_| false),
            HashSet::from([db(5), db(6)])
        );
    }

    /// Said once a database, whichever worker asks, until its
    /// searches count again.
    #[test]
    fn uncounted_searches_are_said_once() {
        let marks = no_marks();
        assert!(!newly(&marks, db(5), true), "counted");
        assert!(newly(&marks, db(5), false));
        assert!(!newly(&marks, db(5), false), "said");
        assert!(newly(&marks, db(6), false), "another database");
        assert!(!newly(&marks, db(5), true));
        assert!(newly(&marks, db(5), false), "off again");
        assert!(!newly(&marks, db(6), false), "untouched");

        for database in 7..=SLOTS as u32 + 4 {
            assert!(newly(&marks, db(database), false));
        }
        assert!(newly(&marks, db(99), false));
        assert!(newly(&marks, db(99), false), "no slot: each time");
    }

    #[test]
    fn a_table_waits_until_its_pause_is_over() {
        let pauses = no_pauses();
        let waits = |table, now| is_waiting(&pauses, table, now, 600);
        pause_until(&pauses, 7, 1_000, 1_600);
        assert!(waits(7, 1_000) && waits(7, 1_599));
        assert!(!waits(7, 1_600), "over");
        assert!(!waits(8, 1_000), "another table");
        assert!(!waits(7, 900), "the clock was set back");

        // Anew in the same slot, and the others' are left.
        pause_until(&pauses, 7, 1_600, 2_200);
        for table in 100..100 + SLOTS as u64 {
            pause_until(&pauses, table, 1_700, 2_300);
        }
        assert!(waits(7, 1_700) && waits(100, 1_700));
        let last = 99 + SLOTS as u64;
        assert!(!waits(last, 1_700), "no slot for it");
        pause_until(&pauses, last, 2_200, 2_800);
        assert!(waits(last, 2_200) && !waits(7, 2_200));
    }

    #[test]
    fn a_tick_replaces_the_marks_of_the_last() {
        let marks = no_marks();
        mark(&marks, db(5));
        mark_only(&marks, &[db(6), db(7)]);
        assert!(!is_marked(&marks, db(5)));
        assert!(is_marked(&marks, db(6)) && is_marked(&marks, db(7)));

        mark_only(&marks, &[]);
        assert!(!is_marked(&marks, db(6)));
    }

    #[test]
    fn a_full_table_drops_the_request() {
        let requests = Requests::new();
        for database in 1..=SLOTS as u32 {
            assert!(requests.want(db(database)));
        }
        assert!(!requests.want(db(SLOTS as u32 + 1)));
        assert_eq!(requests.take(|_| false).len(), SLOTS);
        assert!(requests.want(db(SLOTS as u32 + 1)));
    }

    /// Not preloaded: no shared memory, and nothing reaches for it.
    #[test]
    fn nothing_is_asked_without_the_preload() {
        assert!(super::requests().is_none());
        assert!(super::take(|_| false).is_empty());
    }
}
