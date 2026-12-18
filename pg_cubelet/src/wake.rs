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
//! A request can be lost (a full table, a worker on its way out, a
//! launcher restarting): the worker's own rounds find the same
//! work, later.

use std::{
    collections::HashSet,
    sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering},
};

use pgrx::{PGRXSharedMemory, PgAtomic, pg_shmem_init, pg_sys};

/// Databases that can wait for one tick of the launcher.
const SLOTS: usize = 32;

/// The requests; every field an atomic, so no lock.
pub(crate) struct Requests {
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
        database: u32,
    ) -> bool {
        let marked = |slot: &AtomicU32| {
            slot.load(Ordering::Acquire) == database
        };
        if self.wanted.iter().any(marked) {
            return false;
        }

        self.wanted.iter().any(|slot| {
            slot.compare_exchange(
                0,
                database,
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
        })
    }

    /// The marked databases, their marks cleared.
    fn take(&self) -> HashSet<u32> {
        self.wanted
            .iter()
            .map(|slot| slot.swap(0, Ordering::AcqRel))
            .filter(|&database| database != 0)
            .collect()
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
    let database = crate::pg::current_database().to_u32();
    if requests.want(database) {
        wake(requests.launcher.load(Ordering::Acquire));
    }
}

/// Ends the latch wait of backend `pid`, if there is one. A pid
/// that another backend took over wakes that one for nothing.
pub(crate) fn wake(pid: i32) {
    // SAFETY: null (also for pid 0) or a `PGPROC`, which shared
    // memory keeps for the server's life; any process may set its
    // latch.
    unsafe {
        let proc = pg_sys::BackendPidGetProc(pid);
        if !proc.is_null() {
            pg_sys::SetLatch(&raw mut (*proc).procLatch);
        }
    }
}

/// The launcher has started: [`request_round`] wakes this process.
pub(crate) fn launcher_started() {
    if let Some(requests) = requests() {
        // SAFETY: reads a backend global.
        let pid = unsafe { pg_sys::MyProcPid };
        requests.launcher.store(pid, Ordering::Release);
    }
}

/// The databases asked for since the last call.
pub(crate) fn take() -> HashSet<pg_sys::Oid> {
    requests().map_or_else(HashSet::new, |requests| {
        requests.take().into_iter().map(pg_sys::Oid::from).collect()
    })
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

    use super::{Requests, SLOTS};

    #[test]
    fn a_database_is_marked_once_and_taken_once() {
        let requests = Requests::new();
        assert!(requests.want(5));
        assert!(!requests.want(5), "already marked");
        assert!(requests.want(16_384));
        assert_eq!(requests.take(), HashSet::from([5, 16_384]));
        assert!(requests.take().is_empty());
        assert!(requests.want(5), "free again");
    }

    #[test]
    fn a_full_table_drops_the_request() {
        let requests = Requests::new();
        for database in 1..=SLOTS as u32 {
            assert!(requests.want(database));
        }
        assert!(!requests.want(SLOTS as u32 + 1));
        assert_eq!(requests.take().len(), SLOTS);
        assert!(requests.want(SLOTS as u32 + 1));
    }
}
