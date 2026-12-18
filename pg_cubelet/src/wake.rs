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
//! (`cubelet.worker_enabled` off, the launcher's gap between two
//! asked rounds): the worker's own rounds find the same work,
//! later.

use std::{
    collections::HashSet,
    sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering},
};

use pgrx::{PGRXSharedMemory, PgAtomic, pg_shmem_init, pg_sys};

/// Databases that can wait for one tick of the launcher.
const SLOTS: usize = 32;

/// What the launcher's tick finds asked for ([`take`]).
#[derive(Default)]
pub(crate) struct Asked {
    /// The databases to serve now, their marks cleared.
    pub now: HashSet<pg_sys::Oid>,
    /// Whether a database stays marked, to serve later.
    pub later: bool,
}

/// The requests; every field an atomic, so no lock.
struct Requests {
    /// The launcher's pid; 0 before its first start.
    launcher: AtomicI32,
    /// The oids of the databases that want a round; 0: free.
    wanted: [AtomicU32; SLOTS],
}

// SAFETY: atomics only, no pointer: the same in every process.
unsafe impl PGRXSharedMemory for Requests {}

impl Requests {
    const fn new() -> Self {
        Self {
            launcher: AtomicI32::new(0),
            wanted: [const { AtomicU32::new(0) }; SLOTS],
        }
    }

    /// Marks `database`. `false` if it was marked or no slot is
    /// free: nothing new to tell the launcher.
    fn want(
        &self,
        database: pg_sys::Oid,
    ) -> bool {
        let database = database.to_u32();
        let marked = |slot: &AtomicU32| {
            slot.load(Ordering::Acquire) == database
        };
        if self.wanted.iter().any(marked) {
            return false;
        }

        for slot in &self.wanted {
            match slot.compare_exchange(
                0,
                database,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                // Another backend marked it meanwhile.
                Err(held) if held == database => return false,
                Err(_) => {}
            }
        }

        false
    }

    /// The marked databases. Those to `keep` stay marked, so that
    /// asking for them again tells the launcher nothing.
    fn take(
        &self,
        keep: impl Fn(pg_sys::Oid) -> bool,
    ) -> Asked {
        let mut asked = Asked::default();
        for slot in &self.wanted {
            let marked = slot.load(Ordering::Acquire);
            if marked == 0 {
                continue;
            }
            let database = pg_sys::Oid::from(marked);
            if keep(database) {
                asked.later = true;
            } else if slot
                .compare_exchange(
                    marked,
                    0,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                asked.now.insert(database);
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
pub(crate) fn take(keep: impl Fn(pg_sys::Oid) -> bool) -> Asked {
    requests()
        .map_or_else(Asked::default, |requests| requests.take(keep))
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

    use super::{Requests, SLOTS};

    fn db(oid: u32) -> Oid {
        Oid::from(oid)
    }

    #[test]
    fn a_database_is_marked_once_and_taken_once() {
        let requests = Requests::new();
        assert!(requests.want(db(5)));
        assert!(!requests.want(db(5)), "already marked");
        assert!(requests.want(db(16_384)));
        let asked = requests.take(|_| false);
        assert_eq!(asked.now, HashSet::from([db(5), db(16_384)]));
        assert!(!asked.later);
        assert!(requests.take(|_| false).now.is_empty());
        assert!(requests.want(db(5)), "free again");
    }

    /// What bounds the launcher's ticks: a database it keeps is
    /// marked, so asking again tells it nothing.
    #[test]
    fn a_kept_database_stays_marked() {
        let requests = Requests::new();
        assert!(requests.want(db(5)));
        assert!(requests.want(db(6)));
        let asked = requests.take(|database| database == db(5));
        assert_eq!(asked.now, HashSet::from([db(6)]));
        assert!(asked.later);
        assert!(!requests.want(db(5)), "kept");
        assert!(requests.want(db(6)), "taken");
        let asked = requests.take(|_| false);
        assert_eq!(asked.now, HashSet::from([db(5), db(6)]));
        assert!(!asked.later);
    }

    #[test]
    fn a_full_table_drops_the_request() {
        let requests = Requests::new();
        for database in 1..=SLOTS as u32 {
            assert!(requests.want(db(database)));
        }
        assert!(!requests.want(db(SLOTS as u32 + 1)));
        assert_eq!(requests.take(|_| false).now.len(), SLOTS);
        assert!(requests.want(db(SLOTS as u32 + 1)));
    }

    /// Not preloaded: no shared memory, and nothing reaches for it.
    #[test]
    fn nothing_is_asked_without_the_preload() {
        assert!(super::requests().is_none());
        let asked = super::take(|_| false);
        assert!(asked.now.is_empty() && !asked.later);
    }
}
