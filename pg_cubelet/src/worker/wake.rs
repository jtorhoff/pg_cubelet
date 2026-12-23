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
    sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering},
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
    requests().is_some_and(|requests| {
        requests.wanted.iter().any(|slot| {
            slot.load(Ordering::Acquire) == database.to_u32()
        })
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use pgrx::pg_sys::Oid;

    use super::{Requests, SLOTS, newly, no_marks};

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
