//! Centroid directories in shared memory: one copy of an index's for
//! every session that uses it, in place of one in each
//! (`engine::cache`), which at 10,000 lists of 768 dimensions is
//! 47 MB.
//!
//! A copy is a dynamic shared memory segment of its own, written by
//! the session that read the directory and never changed once
//! [`Words::share`]d. A split, a rewrite, new groups, a
//! recalibration or a rebuild make another.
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
    mem::offset_of,
    panic::{AssertUnwindSafe, UnwindSafe},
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
const TABLE_NAME: &CStr = c"pg_cubelet directories 4";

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
    /// Whether a session is writing it, and has not shared it yet.
    filling: bool,
}

// Sessions of two versions map one table: a change here is a new
// version in `TABLE_NAME`.
const _: () = assert!(
    size_of::<Key>() == 28
        && offset_of!(Key, generation) == 12
        && size_of::<Slot>() == 48
        && offset_of!(Slot, segment) == 28
        && offset_of!(Slot, bytes) == 32
        && offset_of!(Slot, sessions) == 40
        && offset_of!(Slot, shared) == 44
        && offset_of!(Slot, filling) == 45
        && SLOTS == 64
);

/// The slot whose segment holds the latest directory of index file
/// `file` and dimension `dim`, of generation `since` or a later one.
fn slot_of(
    slots: &[Slot],
    file: [u32; 3],
    dim: u32,
    since: u32,
) -> Option<usize> {
    // Generations wrap.
    let after = |slot: &Slot| slot.key.generation.wrapping_sub(since);

    slots
        .iter()
        .enumerate()
        .filter(|(_, slot)| {
            slot.sessions > 0
                && slot.shared
                && slot.key.file == file
                && slot.key.dim == dim
                && after(slot) < u32::MAX / 2
        })
        .max_by_key(|(_, slot)| after(slot))
        .map(|(at, _)| at)
}

/// Why a directory is not shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// The system has none left, or the directories their part.
    NoMemory,
    NoSlot,
    /// The server has all the segments it can.
    NoSegment,
    /// Not even the [`Table`] is to be had.
    NoTable,
    /// Another session is writing it, or takes too long to.
    Unread,
}

/// A directory that is not shared, to [`report`](Self::report).
#[must_use = "nobody is told"]
pub(crate) struct Refusal {
    why: Refused,
    problem: String,
}

impl Refusal {
    /// The session that reads the directory for all does not get
    /// done.
    pub(crate) fn unread() -> Self {
        Refusal {
            why: Refused::Unread,
            problem: "another session is still reading it".into(),
        }
    }

    /// Whether the directory may be shared soon, by the session that
    /// reads it.
    pub(crate) fn is_unread(&self) -> bool {
        self.why == Refused::Unread
    }

    /// Says why a directory is not shared, and flags it for
    /// `cubelet.doctor` where no memory, slot or segment is left: at
    /// LOG the first time since the server's start, or the session's
    /// for the other reasons, else at DEBUG1. Not under a lock others
    /// wait for: it may go to the client, which may not read.
    pub(crate) fn report(self) {
        let Refusal { why, problem } = self;
        let message = format!(
            "pg_cubelet: the centroid directory of an index is not \
             shared, so this session holds its own copy: {problem}"
        );

        if first_time(why) {
            pgrx::log!("{message}");
        } else {
            pgrx::debug1!("{message}");
        }
    }
}

/// Sets `why`'s flag; whether it was not set.
fn first_time(why: Refused) -> bool {
    static NO_TABLE: AtomicBool = AtomicBool::new(false);
    static UNREAD: AtomicBool = AtomicBool::new(false);

    #[cfg(feature = "pg_test")]
    if TEST_BYTES.get().is_some() || TEST_MOST.get().is_some() {
        return !TEST_REFUSED.replace(true);
    }
    let table = table().ok();
    let flag = match (why, table) {
        (Refused::Unread, _) => &UNREAD,
        (Refused::NoTable, _) | (_, None) => &NO_TABLE,
        (Refused::NoMemory, Some(table)) => &table.no_memory,
        (Refused::NoSlot, Some(table)) => &table.no_slot,
        (Refused::NoSegment, Some(table)) => &table.no_segment,
    };

    !flag.swap(true, Ordering::Relaxed)
}

/// Takes a free slot for the calling session to fill, if the
/// directories then take no more than `most` bytes. Not where
/// another session fills one with the same directory: the lock that
/// has one session read it (`Index::try_lock_directory_load`) does
/// not part the workers of a parallel query.
fn claim(
    slots: &mut [Slot],
    key: Key,
    bytes: usize,
    most: u64,
) -> Result<usize, Refused> {
    let taken = |slot: &&Slot| slot.sessions > 0;
    if slots
        .iter()
        .filter(taken)
        .any(|slot| slot.filling && slot.key == key)
    {
        return Err(Refused::Unread);
    }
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
        filling: true,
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

    part_of(filesystem_bytes(c"/dev/shm"), set_aside_mb)
}

/// The directories' part of a filesystem of `filesystem` bytes, if it
/// has a limit, and `set_aside_mb` MB beside it.
fn part_of(
    filesystem: Option<u64>,
    set_aside_mb: i32,
) -> u64 {
    let set_aside = u64::from(set_aside_mb.unsigned_abs()) << 20;

    filesystem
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

/// How many directories the sessions of `database` share, and their
/// bytes.
fn used_by(
    slots: &[Slot],
    database: u32,
) -> (usize, u64) {
    slots
        .iter()
        .filter(|s| s.sessions > 0 && s.key.file[1] == database)
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.bytes))
}

#[repr(C)]
struct Table {
    lock: UnsafeCell<pg_sys::LWLock>,
    /// Whether, since the server started, a directory found no shared
    /// memory, no slot, or no segment.
    no_memory: AtomicBool,
    no_slot: AtomicBool,
    no_segment: AtomicBool,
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

/// `Err` with Postgres's error, where it has no memory for it.
fn table() -> Result<&'static Table, String> {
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
            Err(caught) => return Err(caught.message),
        }
    }

    // SAFETY: a whole `Table` (`init_table`), mapped until the
    // session's exit.
    unsafe { TABLE.load(Ordering::Relaxed).as_ref() }
        .ok_or_else(|| "no address".to_string())
}

/// [`table`], for a directory to share.
fn table_to_share() -> Result<&'static Table, Refusal> {
    table().map_err(|problem| Refusal {
        why: Refused::NoTable,
        problem,
    })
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
        // Every lightweight and buffer lock holds interrupts off.
        debug_assert!(
            pg_sys::InterruptHoldoffCount == 0,
            "a lock is held, which an error would let go of"
        );
        let context = pg_sys::CurrentMemoryContext;
        let outer = pg_sys::CurrentResourceOwner;
        // It allocates: an ERROR here is handed back too, as the
        // caller has counted itself in a slot.
        let owner = caught(AssertUnwindSafe(|| {
            pg_sys::ResourceOwnerCreate(
                outer,
                c"pg_cubelet shared memory".as_ptr(),
            )
        }));
        let owner = match owner {
            Ok(owner) => owner,
            Err(error) => {
                pg_sys::MemoryContextSwitchTo(context);

                return Err(error);
            }
        };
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
    if let Ok(table) = table() {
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
        if let Ok(table) = table() {
            table.with_slots(|slots| {
                let slot = &mut slots[self.mapping.slot];
                slot.shared = true;
                slot.filling = false;
            });
        }
    }

    fn is_shared(&self) -> bool {
        true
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

/// The latest shared directory of `index`, of generation `since` or a
/// later one, if there is one, with its shape and generation. `like`
/// has the index's dimension.
pub(crate) fn find(
    index: Index,
    like: &Shape,
    since: u32,
) -> Result<Option<(Segment, Shape, u32)>, Refusal> {
    let table = table_to_share()?;
    let file = index.file();
    let found = table.with_slots(|slots| {
        let at = slot_of(slots, file, like.dim as u32, since)?;
        let segment = slots[at].segment;
        // One mapping counts once.
        let held = mapped(segment);
        if held.is_none() {
            slots[at].sessions += 1;
        }

        Some((at, slots[at].key, segment, held))
    });
    let Some((slot, key, segment, held)) = found else {
        return Ok(None);
    };
    let shape = Shape {
        lists: key.lists as usize,
        groups: key.groups as usize,
        ..*like
    };
    let mapping = match held {
        Some(mapping) => mapping,
        // SAFETY: not attached yet, which Postgres would refuse.
        None => match map(table, slot, &shape, || unsafe {
            pg_sys::dsm_attach(segment)
        }) {
            Ok(mapping) => mapping,
            // The last other session has left since, and the segment
            // with it.
            Err(None) => return Ok(None),
            Err(Some(problem)) => {
                return Err(Refusal {
                    why: Refused::NoMemory,
                    problem,
                });
            }
        },
    };

    let segment = Segment {
        mapping,
        filling: false,
    };

    Ok(Some((segment, shape, key.generation)))
}

/// Shared memory for the directory of `index` at `generation`, of
/// any contents, which others find once it is [`Words::share`]d.
pub(crate) fn create(
    index: Index,
    shape: &Shape,
    generation: u32,
) -> Result<Segment, Refusal> {
    let table = table_to_share()?;
    // Past any memory where it overflows.
    let bytes = shape.bytes().unwrap_or(usize::MAX);
    let key = Key::of(index, shape, generation);
    let most = most_bytes();
    let slot = table
        .with_slots(|slots| {
            #[cfg(feature = "pg_test")]
            let most = test_most(slots, &key, most);

            claim(slots, key, bytes, most)
        })
        .map_err(|why| match why {
            Refused::Unread => Refusal::unread(),
            _ => Refusal {
                why,
                problem: format!(
                    "{SLOTS} directories and {most} bytes are the \
                     most"
                ),
            },
        })?;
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

            Ok(Segment {
                mapping,
                filling: true,
            })
        }
        Err(Some(problem)) => Err(Refusal {
            why: Refused::NoMemory,
            problem,
        }),
        Err(None) => Err(Refusal {
            why: Refused::NoSegment,
            problem: "the server has all the shared memory segments \
                      it can"
                .into(),
        }),
    }
}

/// Forgets the directories of `index`'s file, which a build is about
/// to write: a `TRUNCATE` in the transaction that made the table
/// builds in the same file again, from the first generation on.
pub(crate) fn forget(index: Index) {
    if index.is_temporary() {
        return;
    }
    if let Ok(table) = table() {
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
    pub(crate) no_segment: bool,
}

/// `Err` with Postgres's error if not even the table found shared
/// memory.
pub(crate) fn usage() -> Result<Usage, String> {
    let table = table()?;
    let database = crate::pg::current_database().to_u32();
    let (directories, bytes) =
        table.with_slots(|slots| used_by(slots, database));
    let no_memory = table.no_memory.load(Ordering::Relaxed);
    #[cfg(feature = "pg_test")]
    let no_memory = no_memory || TEST_REFUSED.get();

    Ok(Usage {
        directories,
        bytes,
        no_memory,
        no_slot: table.no_slot.load(Ordering::Relaxed),
        no_segment: table.no_segment.load(Ordering::Relaxed),
    })
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the bytes [`create`] asks Postgres for.
    pub(crate) static TEST_BYTES: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: [`most_bytes`], for the index at hand
    /// ([`test_most`]).
    pub(crate) static TEST_MOST: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: whether a directory was refused under one of the
    /// two, which other tests' sessions should not see.
    pub(crate) static TEST_REFUSED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// TEST-ONLY: `most`, or with [`TEST_MOST`] set that much for
/// `key`'s file alone, whatever other tests' sessions hold.
#[cfg(feature = "pg_test")]
fn test_most(
    slots: &[Slot],
    key: &Key,
    most: u64,
) -> u64 {
    if TEST_MOST.get().is_none() {
        return most;
    }
    let others =
        |slot: &&Slot| slot.sessions > 0 && slot.key.file != key.file;

    slots
        .iter()
        .filter(others)
        .fold(most, |most, slot| most.saturating_add(slot.bytes))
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
        filling: false,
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

    fn found(
        slots: &[Slot],
        file: u32,
        since: u32,
    ) -> Option<usize> {
        let Key { file, dim, .. } = key(file, since);

        slot_of(slots, file, dim, since)
    }

    #[test]
    fn a_directory_is_found_once_whole_until_the_last_leaves() {
        let mut slots = [FREE; 3];
        let at = claim(&mut slots, key(7, 1), 10, 1_000).unwrap();
        assert_eq!(found(&slots, 7, 1), None, "not whole");

        slots[at].shared = true;
        assert_eq!(found(&slots, 7, 1), Some(at));
        assert_eq!(found(&slots, 7, 2), None);
        assert_eq!(found(&slots, 8, 1), None);
        let wider = slot_of(&slots, key(7, 1).file, 4, 1);
        assert_eq!(wider, None, "another dimension");

        slots[at].sessions -= 1;
        assert_eq!(found(&slots, 7, 1), None, "left");
    }

    /// The workers of a parallel query pass the lock that has one
    /// session read a directory: the second is turned away.
    #[test]
    fn a_directory_is_filled_by_one_session_at_a_time() {
        let mut slots = [FREE; 3];
        let at = claim(&mut slots, key(7, 1), 10, 1_000).unwrap();
        let second = claim(&mut slots, key(7, 1), 10, 1_000);
        assert_eq!(second, Err(Refused::Unread));
        let other = claim(&mut slots, key(7, 2), 10, 1_000);
        assert!(other.is_ok(), "another generation: {other:?}");

        // Gone before it was done.
        slots[at].sessions = 0;
        assert!(claim(&mut slots, key(7, 1), 10, 1_000).is_ok());
    }

    /// Any since the one asked for will do, the latest best, across
    /// the wrap too.
    #[test]
    fn the_latest_directory_since_is_found() {
        let mut slots = [FREE; 4];
        for generation in [u32::MAX, 1, 0] {
            let key = key(7, generation);
            let at = claim(&mut slots, key, 10, 1_000).unwrap();
            slots[at].shared = true;
        }
        for since in [u32::MAX - 1, u32::MAX, 0, 1] {
            assert_eq!(found(&slots, 7, since), Some(1), "{since}");
        }
        assert_eq!(found(&slots, 7, 2), None);
        slots[1].shared = false;
        assert_eq!(found(&slots, 7, u32::MAX), Some(2));
        assert_eq!(found(&slots, 7, 1), None);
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

        assert_eq!(found(&slots, 1, 1), None);
        assert_eq!(found(&slots, 1, 2), None);
        assert_eq!(found(&slots, 2, 1), Some(2));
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

    /// Of a database's directories, not the others': any role may
    /// ask.
    #[test]
    fn a_database_uses_its_own_directories() {
        let mut slots = [FREE; 4];
        let other = Key {
            file: [1, 9, 3],
            ..key(3, 1)
        };
        for (key, bytes) in
            [(key(1, 1), 10), (key(2, 1), 20), (other, 40)]
        {
            claim(&mut slots, key, bytes, 1_000).unwrap();
        }

        assert_eq!(used_by(&slots, 2), (2, 30));
        assert_eq!(used_by(&slots, 9), (1, 40));
        assert_eq!(used_by(&slots, 1), (0, 0), "no tablespace");
        slots[0].sessions = 0;
        assert_eq!(used_by(&slots, 2), (1, 20), "one left");
    }

    /// Half of the filesystem and what is set aside beside it.
    #[test]
    fn the_directories_part_is_half() {
        let mb = 1 << 20;
        assert_eq!(part_of(Some(64 * mb), 0), 32 * mb);
        assert_eq!(part_of(Some(64 * mb), 100), 82 * mb);
        assert_eq!(part_of(None, 100), u64::MAX, "no limit");
        assert_eq!(part_of(Some(u64::MAX), 1), u64::MAX / 2);
    }

    #[test]
    fn a_filesystem_has_a_size() {
        assert!(filesystem_bytes(c"/").unwrap() > 1 << 20);
        assert_eq!(filesystem_bytes(c"/no such path"), None);
    }
}
