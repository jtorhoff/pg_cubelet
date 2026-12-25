//! Centroid directories in shared memory: one copy of an index's for
//! every session that uses it, in place of one in each
//! (`engine::cache`), which at 10,000 lists of 768 dimensions is
//! 62 MB.
//!
//! A copy is a dynamic shared memory segment of its own, written by
//! the session that read the directory and never changed once
//! [`Words::share`]d. A split, new groups, a recalibration or a
//! rebuild make another.
//! Postgres counts the sessions that map a segment and removes it
//! with the last, so a scan keeps the copy it began with, a dropped
//! index leaves nothing behind, and a session that dies is not
//! counted on.
//!
//! A small table, itself a named segment (so no preload is needed),
//! says which segment holds which directory. Its [`SLOTS`] also bound
//! the segments taken: they are few in a server, and parallel queries
//! need them too. A session counts itself in a slot while it maps
//! the slot's segment, by a callback of the segment's detach that
//! runs at a session's exit too.
//!
//! Sharing is never needed: with the table full, or no shared memory
//! to be had, as with a container's small `/dev/shm`, a session
//! reads a copy of its own (`cubelet.doctor` tells). The copies stay
//! while idle sessions map them, and Postgres fails a parallel query
//! that finds no room, so they take only a part ([`most_bytes`]).

use std::{
    cell::{RefCell, UnsafeCell},
    ffi::CStr,
    panic::UnwindSafe,
    ptr::NonNull,
    rc::{Rc, Weak},
    sync::atomic::{AtomicBool, AtomicPtr, Ordering},
};

use pgrx::pg_sys;

use super::{
    buffer::Index,
    cache::{Shape, Words},
};
use crate::guard::{Caught, caught};

/// Ends in the version of [`Table`] and of a segment's contents:
/// without the preload, sessions of two versions of this library can
/// run at once.
const TABLE_NAME: &CStr = c"pg_cubelet directories 1";

/// The most segments in use at a time, over all indexes: as many as
/// Postgres has beside the five a connection
/// (`PG_DYNSHMEM_FIXED_SLOTS`).
pub(crate) const SLOTS: usize = 64;

/// The least directory to share, in bytes: smaller ones cost little
/// in every session, and a segment is worth more.
const LEAST_BYTES: usize = 1 << 20;

/// Which directory a segment holds. The shape is there so that a
/// segment is never read past its end, whatever the rest says.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    /// The index's tablespace, database and relfilenode.
    file: [u32; 3],
    generation: u32,
    dim: u32,
    lists: u32,
    groups: u32,
}

impl Key {
    fn of(
        index: Index,
        shape: &Shape,
        generation: u32,
    ) -> Self {
        Key {
            file: index.file(),
            generation,
            dim: shape.dim as u32,
            lists: shape.lists as u32,
            groups: shape.groups as u32,
        }
    }
}

/// All zeros is a free one.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Slot {
    key: Key,
    segment: pg_sys::dsm_handle,
    bytes: u64,
    /// Those that map the segment, or are about to; 0: the slot is
    /// free.
    sessions: u32,
    /// Whether the directory is whole, for others to map.
    shared: bool,
}

/// The slot whose segment holds `key`'s directory.
fn slot_of(
    slots: &[Slot],
    key: &Key,
) -> Option<usize> {
    slots.iter().position(|slot| {
        slot.sessions > 0 && slot.shared && slot.key == *key
    })
}

/// Why a directory is not shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    NoMemory,
    NoSlot,
}

/// Takes a free slot for the calling session to fill, if the
/// directories then take no more than `most` bytes.
fn claim(
    slots: &mut [Slot],
    key: Key,
    bytes: usize,
    most: u64,
) -> Result<usize, Refused> {
    let taken = |slot: &&Slot| slot.sessions > 0;
    let held: u64 =
        slots.iter().filter(taken).map(|slot| slot.bytes).sum();
    if held.saturating_add(bytes as u64) > most {
        return Err(Refused::NoMemory);
    }
    let at = slots
        .iter()
        .position(|slot| slot.sessions == 0)
        .ok_or(Refused::NoSlot)?;
    slots[at] = Slot {
        key,
        segment: pg_sys::DSM_HANDLE_INVALID,
        bytes: bytes as u64,
        sessions: 1,
        shared: false,
    };

    Ok(at)
}

/// The most the directories take together: half of where Postgres has
/// its segments on Linux, `/dev/shm` and before it what
/// `min_dynamic_shared_memory` sets aside. The rest is for others.
fn most_bytes() -> u64 {
    #[cfg(feature = "pg_test")]
    if let Some(most) = TEST_MOST.get() {
        return most;
    }

    // SAFETY: settings, fixed at the server's start.
    let (kind, set_aside_mb) = unsafe {
        (
            pg_sys::dynamic_shared_memory_type,
            pg_sys::min_dynamic_shared_memory,
        )
    };
    if !cfg!(target_os = "linux")
        || kind != pg_sys::DSM_IMPL_POSIX as i32
    {
        return u64::MAX;
    }

    let set_aside = u64::from(set_aside_mb.unsigned_abs()) << 20;

    filesystem_bytes(c"/dev/shm")
        .map_or(u64::MAX, |all| all.saturating_add(set_aside) / 2)
}

/// The size of the filesystem at `path`; `None` if it has no limit.
fn filesystem_bytes(path: &CStr) -> Option<u64> {
    // SAFETY: plain integers, for which zeros are values; `statvfs`
    // writes them and reads a NUL-terminated path.
    let stat = unsafe {
        let mut stat: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(path.as_ptr(), &mut stat) != 0 {
            return None;
        }

        stat
    };
    // Of other widths on other systems.
    let (blocks, size): (u64, u64) =
        (stat.f_blocks as _, stat.f_frsize as _);

    Some(blocks.saturating_mul(size)).filter(|&bytes| bytes > 0)
}

/// Has no session find a directory of `file` anymore.
fn forget_file(
    slots: &mut [Slot],
    file: [u32; 3],
) {
    for slot in slots.iter_mut().filter(|s| s.key.file == file) {
        slot.shared = false;
    }
}

#[repr(C)]
struct Table {
    lock: UnsafeCell<pg_sys::LWLock>,
    /// Whether a directory found no shared memory since the server
    /// started, and whether one found no slot.
    no_memory: AtomicBool,
    no_slot: AtomicBool,
    /// Behind `lock`.
    slots: UnsafeCell<[Slot; SLOTS]>,
}

impl Table {
    /// Runs `f` on the slots, no other session at them. An error in
    /// `f` leaves the lock to the abort, as for C code.
    fn with_slots<T>(
        &self,
        f: impl FnOnce(&mut [Slot; SLOTS]) -> T,
    ) -> T {
        // SAFETY: `init_table` made the lock; whoever holds it has
        // the slots alone, and no `f` comes back here.
        unsafe {
            pg_sys::LWLockAcquire(
                self.lock.get(),
                pg_sys::LWLockMode::LW_EXCLUSIVE,
            );
            let result = f(&mut *self.slots.get());
            pg_sys::LWLockRelease(self.lock.get());

            result
        }
    }

    /// Notes for `cubelet.doctor` that a directory is not shared.
    fn refuse(
        &self,
        why: Refused,
        problem: &str,
    ) {
        pgrx::debug1!(
            "pg_cubelet: the centroid directory of an index is not \
             shared: {why:?}, {problem}"
        );
        #[cfg(feature = "pg_test")]
        if TEST_BYTES.get().is_some() || TEST_MOST.get().is_some() {
            return TEST_REFUSED.set(true);
        }

        match why {
            Refused::NoMemory => &self.no_memory,
            Refused::NoSlot => &self.no_slot,
        }
        .store(true, Ordering::Relaxed);
    }
}

/// Makes the [`Table`] in new shared memory. Guarded, as Postgres
/// calls it: it raises once the server is out of tranche ids.
#[pgrx::pg_guard]
unsafe extern "C-unwind" fn init_table(
    at: *mut std::ffi::c_void,
    _arg: *mut std::ffi::c_void,
) {
    let table = at.cast::<Table>();

    // SAFETY: Postgres hands over `size_of::<Table>()` bytes of a
    // new segment, which no other session sees yet. Zeros are free
    // slots.
    unsafe {
        table.write_bytes(0, 1);
        pg_sys::LWLockInitialize(
            (*table).lock.get(),
            pg_sys::LWLockNewTrancheId(TABLE_NAME.as_ptr()),
        );
    }
}

/// The table, which stays mapped for the session once found.
static TABLE: AtomicPtr<Table> = AtomicPtr::new(std::ptr::null_mut());

fn table() -> Option<&'static Table> {
    if TABLE.load(Ordering::Relaxed).is_null() {
        let made = contained(|| {
            let mut found = false;

            // SAFETY: `init_table` fits the size asked for.
            unsafe {
                pg_sys::GetNamedDSMSegment(
                    TABLE_NAME.as_ptr(),
                    size_of::<Table>(),
                    Some(init_table),
                    &mut found,
                    std::ptr::null_mut(),
                )
            }
        });
        match made {
            Ok(table) => TABLE.store(table.cast(), Ordering::Relaxed),
            Err(caught) => {
                pgrx::debug1!(
                    "pg_cubelet: no shared memory for the table of \
                     centroid directories: {}",
                    caught.message
                );

                return None;
            }
        }
    }

    // SAFETY: a whole `Table` (`init_table`), mapped until the
    // session's exit.
    unsafe { TABLE.load(Ordering::Relaxed).as_ref() }
}

/// Runs `make`, which only asks Postgres for shared memory, and hands
/// an ERROR back, without the subtransaction that takes elsewhere
/// (`crate::guard`): a scan may be anywhere. All such a call can
/// leave behind is given back here: segments not pinned, and
/// lightweight locks, of which the callers hold none. It cannot be a
/// cancel: Postgres checks for none in there.
fn contained<T>(
    make: impl FnOnce() -> T + UnwindSafe
) -> Result<T, Caught> {
    use pg_sys::ResourceReleasePhase::{
        RESOURCE_RELEASE_AFTER_LOCKS, RESOURCE_RELEASE_BEFORE_LOCKS,
        RESOURCE_RELEASE_LOCKS,
    };

    // SAFETY: backend globals, put back below on this thread, and a
    // resource owner that lives for this call.
    unsafe {
        let context = pg_sys::CurrentMemoryContext;
        let outer = pg_sys::CurrentResourceOwner;
        let owner = pg_sys::ResourceOwnerCreate(
            outer,
            c"pg_cubelet shared memory".as_ptr(),
        );
        pg_sys::CurrentResourceOwner = owner;
        let made = caught(make);
        pg_sys::MemoryContextSwitchTo(context);
        if made.is_err() {
            pg_sys::LWLockReleaseAll();
        }
        for phase in [
            RESOURCE_RELEASE_BEFORE_LOCKS,
            RESOURCE_RELEASE_LOCKS,
            RESOURCE_RELEASE_AFTER_LOCKS,
        ] {
            pg_sys::ResourceOwnerRelease(owner, phase, false, false);
        }
        pg_sys::CurrentResourceOwner = outer;
        pg_sys::ResourceOwnerDelete(owner);

        made
    }
}

/// A segment this session maps, until dropped.
struct Mapping {
    segment: pg_sys::dsm_handle,
    slot: usize,
    /// `values` `f32`s, then `numbers` `u32`s.
    start: NonNull<u32>,
    values: usize,
    numbers: usize,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the session's own list of its segments. At its exit
        // Postgres has detached them all before the last directory
        // is dropped: then there is none to find.
        unsafe {
            let segment = pg_sys::dsm_find_mapping(self.segment);
            if !segment.is_null() {
                pg_sys::dsm_detach(segment);
            }
        }
    }
}

thread_local! {
    /// The segments this session maps: Postgres maps none twice, and
    /// a scan can hold one the cache has let go of.
    static MAPPED: RefCell<Vec<Weak<Mapping>>> =
        const { RefCell::new(Vec::new()) };
}

/// This session's mapping of `segment`, if it has one.
fn mapped(segment: pg_sys::dsm_handle) -> Option<Rc<Mapping>> {
    MAPPED.with_borrow(|mapped| {
        mapped
            .iter()
            .filter_map(Weak::upgrade)
            .find(|mapping| mapping.segment == segment)
    })
}

/// Counts this session out of slot `slot`, whose segment it detaches.
#[pgrx::pg_guard]
unsafe extern "C-unwind" fn left(
    _segment: *mut pg_sys::dsm_segment,
    slot: pg_sys::Datum,
) {
    if let Some(table) = table() {
        table.with_slots(|slots| slots[slot.value()].sessions -= 1);
    }
}

/// Maps the segment `get` makes or attaches (null: none to be had),
/// for a directory of `shape`, until the [`Mapping`] is dropped. The
/// session is counted in `slot` already, and out again on an `Err`:
/// with Postgres's error, if it raised one.
fn map(
    table: &Table,
    slot: usize,
    shape: &Shape,
    get: impl FnOnce() -> *mut pg_sys::dsm_segment + UnwindSafe,
) -> Result<Rc<Mapping>, Option<String>> {
    let (values, numbers) = shape.words().unwrap_or_default();
    let bytes = shape.bytes().unwrap_or(usize::MAX);
    let got = contained(|| {
        let segment = get();
        // SAFETY: attached, if not null, until `contained` lets it
        // go: a pin keeps it past that, and past the statement's end.
        // `left` takes the slot it is given.
        unsafe {
            if segment.is_null()
                || pg_sys::dsm_segment_map_length(segment) < bytes
            {
                return None;
            }
            let start = pg_sys::dsm_segment_address(segment);
            let start = NonNull::new(start.cast())?;
            pg_sys::on_dsm_detach(
                segment,
                Some(left),
                pg_sys::Datum::from(slot),
            );
            pg_sys::dsm_pin_mapping(segment);

            Some((pg_sys::dsm_segment_handle(segment), start))
        }
    });
    let problem = match got {
        Ok(Some((segment, start))) => {
            let mapping = Rc::new(Mapping {
                segment,
                slot,
                start,
                values,
                numbers,
            });
            MAPPED.with_borrow_mut(|mapped| {
                mapped.retain(|m| m.strong_count() > 0);
                mapped.push(Rc::downgrade(&mapping));
            });

            return Ok(mapping);
        }
        Ok(None) => None,
        Err(caught) => Some(caught.message),
    };
    table.with_slots(|slots| slots[slot].sessions -= 1);

    Err(problem)
}

/// A directory's memory in a shared segment.
pub(crate) struct Segment {
    mapping: Rc<Mapping>,
    /// This session writes it, and no other finds it yet.
    filling: bool,
}

impl Words for Segment {
    fn read(&self) -> (&[f32], &[u32]) {
        let Mapping {
            start,
            values,
            numbers,
            ..
        } = *self.mapping;

        // SAFETY: a segment at least that long (`map`), aligned to a
        // page, of words any bits of which are values, and written
        // by none but `fill`, which borrows it alone.
        unsafe {
            (
                std::slice::from_raw_parts(
                    start.as_ptr().cast(),
                    values,
                ),
                std::slice::from_raw_parts(
                    start.as_ptr().add(values),
                    numbers,
                ),
            )
        }
    }

    fn fill(&mut self) -> (&mut [f32], &mut [u32]) {
        assert!(
            self.filling,
            "pg_cubelet: a shared directory is not written"
        ); // internal
        let Mapping {
            start,
            values,
            numbers,
            ..
        } = *self.mapping;

        // SAFETY: as `read`; while `filling` no other session and no
        // other `Segment` has it (`slot_of`).
        unsafe {
            (
                std::slice::from_raw_parts_mut(
                    start.as_ptr().cast(),
                    values,
                ),
                std::slice::from_raw_parts_mut(
                    start.as_ptr().add(values),
                    numbers,
                ),
            )
        }
    }

    fn share(&mut self) {
        self.filling = false;
        if let Some(table) = table() {
            table.with_slots(|slots| {
                slots[self.mapping.slot].shared = true;
            });
        }
    }
}

/// Whether a directory of `shape` goes into shared memory.
pub(crate) fn is_worth(
    index: Index,
    shape: &Shape,
) -> bool {
    !index.is_temporary()
        && shape.bytes().is_some_and(|bytes| bytes >= LEAST_BYTES)
}

/// The shared directory of `index` at `generation`, if there is one.
pub(crate) fn find(
    index: Index,
    shape: &Shape,
    generation: u32,
) -> Option<Segment> {
    let table = table()?;
    let key = Key::of(index, shape, generation);
    let (slot, segment, held) = table.with_slots(|slots| {
        let at = slot_of(slots, &key)?;
        let segment = slots[at].segment;
        // One mapping counts once.
        let held = mapped(segment);
        if held.is_none() {
            slots[at].sessions += 1;
        }

        Some((at, segment, held))
    })?;
    let mapping = match held {
        Some(mapping) => mapping,
        // The last other session may have left since: then the
        // segment is gone, and there is none to attach.
        // SAFETY: not attached yet, which Postgres would refuse.
        None => map(table, slot, shape, || unsafe {
            pg_sys::dsm_attach(segment)
        })
        .map_err(|problem| {
            if let Some(problem) = problem {
                table.refuse(Refused::NoMemory, &problem);
            }
        })
        .ok()?,
    };

    Some(Segment {
        mapping,
        filling: false,
    })
}

/// Shared memory for the directory of `index` at `generation`, of
/// any contents, which others find once it is [`Words::share`]d.
/// `None` if there is none to be had.
pub(crate) fn create(
    index: Index,
    shape: &Shape,
    generation: u32,
) -> Option<Segment> {
    let table = table()?;
    let bytes = shape.bytes()?;
    let key = Key::of(index, shape, generation);
    let most = most_bytes();
    let slot = table
        .with_slots(|slots| claim(slots, key, bytes, most))
        .map_err(|why| {
            let problem = format!(
                "{SLOTS} directories and {most} bytes are the most"
            );
            table.refuse(why, &problem);
        })
        .ok()?;
    #[cfg(feature = "pg_test")]
    let bytes = TEST_BYTES.get().unwrap_or(bytes);

    // SAFETY: a plain call; null if there are too many segments.
    let made = map(table, slot, shape, || unsafe {
        pg_sys::dsm_create(
            bytes,
            pg_sys::DSM_CREATE_NULL_IF_MAXSEGMENTS as i32,
        )
    });
    match made {
        Ok(mapping) => {
            table.with_slots(|slots| {
                slots[slot].segment = mapping.segment;
            });

            Some(Segment {
                mapping,
                filling: true,
            })
        }
        Err(problem) => {
            let problem = problem.as_deref();
            table.refuse(
                Refused::NoMemory,
                problem.unwrap_or("too many segments"),
            );

            None
        }
    }
}

/// Forgets the directories of `index`'s file, which a build is about
/// to write: a `TRUNCATE` in the transaction that made the table
/// builds in the same file again, from the first generation on.
pub(crate) fn forget(index: Index) {
    if index.is_temporary() {
        return;
    }
    if let Some(table) = table() {
        table.with_slots(|slots| forget_file(slots, index.file()));
    }
}

/// What `cubelet.doctor` tells of the server's shared directories.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// Of the caller's database: what others use is not for every
    /// role to see.
    pub(crate) directories: usize,
    pub(crate) bytes: u64,
    /// As in [`Table`], of any database.
    pub(crate) no_memory: bool,
    pub(crate) no_slot: bool,
}

/// `None` if not even the table found shared memory.
pub(crate) fn usage() -> Option<Usage> {
    let table = table()?;
    let mut usage = Usage {
        no_memory: table.no_memory.load(Ordering::Relaxed),
        no_slot: table.no_slot.load(Ordering::Relaxed),
        ..Usage::default()
    };
    #[cfg(feature = "pg_test")]
    {
        usage.no_memory |= TEST_REFUSED.get();
    }
    let database = crate::pg::current_database().to_u32();
    table.with_slots(|slots| {
        for slot in slots.iter().filter(|slot| {
            slot.sessions > 0 && slot.key.file[1] == database
        }) {
            usage.directories += 1;
            usage.bytes += slot.bytes;
        }
    });

    Some(usage)
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the bytes [`create`] asks Postgres for.
    pub(crate) static TEST_BYTES: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: [`most_bytes`].
    pub(crate) static TEST_MOST: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: whether a directory was refused under one of the
    /// two, which other tests' sessions should not see.
    pub(crate) static TEST_REFUSED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// TEST-ONLY: the generation and the sessions of each segment of
/// `index`'s file, and whether others find it.
#[cfg(feature = "pg_test")]
pub(crate) fn test_slots(index: Index) -> Vec<(u32, u32, bool)> {
    let mut found = Vec::new();
    table().expect("shared memory").with_slots(|slots| {
        found.extend(
            slots
                .iter()
                .filter(|slot| {
                    slot.sessions > 0 && slot.key.file == index.file()
                })
                .map(|slot| {
                    (slot.key.generation, slot.sessions, slot.shared)
                }),
        );
    });

    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const FREE: Slot = Slot {
        key: key(0, 0),
        segment: 0,
        bytes: 0,
        sessions: 0,
        shared: false,
    };

    const fn key(
        file: u32,
        generation: u32,
    ) -> Key {
        Key {
            file: [1, 2, file],
            generation,
            dim: 3,
            lists: 4,
            groups: 1,
        }
    }

    #[test]
    fn a_directory_is_found_once_whole_until_the_last_leaves() {
        let mut slots = [FREE; 3];
        let at = claim(&mut slots, key(7, 1), 10, 1_000).unwrap();
        assert_eq!(slot_of(&slots, &key(7, 1)), None, "not whole");

        slots[at].shared = true;
        assert_eq!(slot_of(&slots, &key(7, 1)), Some(at));
        assert_eq!(slot_of(&slots, &key(7, 2)), None);
        assert_eq!(slot_of(&slots, &key(8, 1)), None);
        let wider = Key {
            dim: 4,
            ..key(7, 1)
        };
        assert_eq!(slot_of(&slots, &wider), None, "another shape");

        slots[at].sessions -= 1;
        assert_eq!(slot_of(&slots, &key(7, 1)), None, "left");
    }

    #[test]
    fn a_full_table_has_room_again_once_one_is_left() {
        let mut slots = [FREE; 2];
        assert_eq!(claim(&mut slots, key(1, 1), 10, 1_000), Ok(0));
        assert_eq!(claim(&mut slots, key(1, 2), 10, 1_000), Ok(1));
        assert_eq!(
            claim(&mut slots, key(1, 3), 10, 1_000),
            Err(Refused::NoSlot)
        );

        slots[0].sessions = 0;
        slots[0].shared = true;
        assert_eq!(claim(&mut slots, key(1, 3), 10, 1_000), Ok(0));
        assert!(!slots[0].shared, "not the last one's");
    }

    #[test]
    fn a_forgotten_file_keeps_its_slots_but_is_not_found() {
        let mut slots = [FREE; 3];
        for (file, generation) in [(1, 1), (1, 2), (2, 1)] {
            let key = key(file, generation);
            let at = claim(&mut slots, key, 10, 1_000).unwrap();
            slots[at].shared = true;
        }

        forget_file(&mut slots, key(1, 0).file);

        assert_eq!(slot_of(&slots, &key(1, 1)), None);
        assert_eq!(slot_of(&slots, &key(1, 2)), None);
        assert_eq!(slot_of(&slots, &key(2, 1)), Some(2));
        assert_eq!(
            claim(&mut slots, key(3, 1), 10, 1_000),
            Err(Refused::NoSlot)
        );
    }

    /// The bytes of the slots in use count, not of the left.
    #[test]
    fn the_directories_take_no_more_than_their_part() {
        let mut slots = [FREE; 4];
        assert_eq!(claim(&mut slots, key(1, 1), 60, 100), Ok(0));
        let refused = Err(Refused::NoMemory);
        assert_eq!(claim(&mut slots, key(2, 1), 41, 100), refused);
        assert_eq!(claim(&mut slots, key(2, 1), 40, 100), Ok(1));

        slots[0].sessions = 0;
        assert_eq!(claim(&mut slots, key(3, 1), 60, 100), Ok(0));
    }

    #[test]
    fn a_filesystem_has_a_size() {
        assert!(filesystem_bytes(c"/").unwrap() > 1 << 20);
        assert_eq!(filesystem_bytes(c"/no such path"), None);
    }
}
