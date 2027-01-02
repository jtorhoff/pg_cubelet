//! Safe access to an index's pages: the one module that pins, locks
//! and WAL-logs them, through GenericXLog but for
//! [`append_to_init_fork`]'s pages.
//!
//! An [`Index`] is made `unsafe`ly where Postgres hands over the
//! relation (the access-method callbacks), or safely from an
//! [`OpenIndex`] (the SQL functions, the tests); everything below
//! reads and writes pages through it without `unsafe`. A [`PageBuf`]
//! is a pinned, locked page that unlocks and unpins on drop; an error
//! leaves it to the transaction abort, as for C code ([`try_write`]
//! unlocks its pages before its own corrupt-page error). [`write`]
//! and [`try_write`] change pages through one GenericXLog record: the
//! closure edits the pages' working copies, which are applied and
//! logged together when it returns (`Ok`), and discarded on `Err` or
//! a panic.

use std::marker::PhantomData;

use pgrx::{PgList, pg_sys};

use super::{metapage, pages};

/// XX002 for a page of `$index` the reader cannot trust:
/// [`Index::corrupt`] with a `format!` message.
macro_rules! corrupt {
    ($index:expr, $($arg:tt)+) => {
        $crate::engine::buffer::Index::corrupt(
            $index,
            format!($($arg)+),
        )
    };
}
pub(crate) use corrupt;

/// Free space map lookups [`Index::allocate`] tries before it
/// extends the relation.
const ALLOCATE_TRIES: usize = 8;

/// An open `cubelet` index the caller holds a lock on, for `'rel`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Index<'rel> {
    rel: pg_sys::Relation,
    _rel: PhantomData<&'rel pg_sys::RelationData>,
}

/// The oids of `table`'s indexes, invalid ones included, in order.
/// `table` is an open relation ([`Index::with_table`] gives one).
fn index_list(table: pg_sys::Relation) -> Vec<pg_sys::Oid> {
    // SAFETY: an open relation (above); the list is a palloc'd copy,
    // freed with the memory context.
    unsafe {
        let list = pg_sys::RelationGetIndexList(table);
        PgList::<pg_sys::Oid>::from_pg(list).iter_oid().collect()
    }
}

/// The name of relation `oid`, `None` if it is gone.
fn rel_name(oid: pg_sys::Oid) -> Option<String> {
    // SAFETY: NULL or a palloc'd NUL-terminated copy, freed with the
    // memory context.
    unsafe {
        let name = pg_sys::get_rel_name(oid);
        (!name.is_null()).then(|| {
            std::ffi::CStr::from_ptr(name)
                .to_string_lossy()
                .into_owned()
        })
    }
}

impl<'rel> Index<'rel> {
    /// # Safety
    /// `rel` is an open `cubelet` index that stays open, under a
    /// lock, for `'rel`.
    pub(crate) unsafe fn from_raw(rel: pg_sys::Relation) -> Self {
        Index {
            rel,
            _rel: PhantomData,
        }
    }

    pub(crate) fn oid(self) -> pg_sys::Oid {
        // SAFETY: an open relation (`from_raw`).
        unsafe { (*self.rel).rd_id }
    }

    /// Whether the index was created in the current
    /// (sub)transaction, as by a `CREATE INDEX`, or an `ALTER TABLE`
    /// rebuilding it: an error then takes it away. A REINDEX, or an
    /// insert in a later (sub)transaction, keeps it.
    pub(crate) fn created_in_this_subxact(self) -> bool {
        // SAFETY: an open relation (`from_raw`).
        let created = unsafe { (*self.rel).rd_createSubid };

        // SAFETY: plain backend state.
        created == unsafe { pg_sys::GetCurrentSubTransactionId() }
    }

    /// `pg_index.indisvalid`: false while a concurrent build runs,
    /// and after one failed.
    pub(crate) fn is_valid(self) -> bool {
        // SAFETY: an open index's `rd_index`.
        unsafe { (*(*self.rel).rd_index).indisvalid }
    }

    /// Whether it is a partition of a partitioned table's index.
    pub(crate) fn is_partition(self) -> bool {
        // SAFETY: an open relation's `rd_rel`.
        unsafe { (*(*self.rel).rd_rel).relispartition }
    }

    /// Runs `f` on the index's table's relcache entry, opened around
    /// the call (an error in `f` leaves it to the abort to close).
    fn with_table<R>(
        self,
        f: impl FnOnce(pg_sys::Relation) -> R,
    ) -> R {
        self.with_locked(self.table_oid(), f)
    }

    /// [`Self::with_table`] on [`Self::known_table`].
    fn with_known_table<R>(
        self,
        f: impl FnOnce(pg_sys::Relation) -> R,
    ) -> R {
        self.with_locked(self.known_table(), f)
    }

    /// [`Self::with_table`] on `table`: the index's own or another
    /// this backend holds a lock on.
    fn with_locked<R>(
        self,
        table: pg_sys::Oid,
        f: impl FnOnce(pg_sys::Relation) -> R,
    ) -> R {
        // SAFETY: the index's table is open and locked by whoever
        // opened the index, and any other exists and is locked
        // (above), so the relcache entry is there, valid for the
        // call, and is closed again.
        unsafe {
            let table = pg_sys::RelationIdGetRelation(table);
            if table.is_null() {
                // internal: the caller holds the table open.
                pgrx::error!(
                    "pg_cubelet: no relation for the table of \
                     index {}",
                    self.oid().to_u32()
                );
            }
            let r = f(table);
            pg_sys::RelationClose(table);
            r
        }
    }

    /// Whether the index's table got new storage in the current
    /// (sub)transaction: an `ALTER TABLE`, `VACUUM FULL` or
    /// `CLUSTER` rewriting it, or a `TRUNCATE`.
    pub(crate) fn table_rewritten_in_this_subxact(self) -> bool {
        // SAFETY: plain backend state.
        let now = unsafe { pg_sys::GetCurrentSubTransactionId() };

        self.with_table(|table| {
            // SAFETY: an open relation.
            unsafe { (*table).rd_newRelfilelocatorSubid == now }
        })
    }

    /// The table the user knows: the index's own, or for an index of
    /// REPACK's transient table, `pg_temp_<oid>`, the one copied. A
    /// user may name a table so too: the lock REPACK holds on `<oid>`
    /// tells (and its kind: a dropped table stays locked).
    fn known_table(self) -> pg_sys::Oid {
        let own = self.table_oid();
        let name = self.with_table(|table| {
            // SAFETY: an open relation's NUL-terminated name.
            unsafe {
                std::ffi::CStr::from_ptr(
                    (*(*table).rd_rel).relname.data.as_ptr(),
                )
                .to_string_lossy()
                .into_owned()
            }
        });
        let copied = name
            .strip_prefix("pg_temp_")
            .and_then(|oid| oid.parse::<u32>().ok())
            .map(pg_sys::Oid::from)
            .filter(|&oid| {
                let lock = pg_sys::ShareUpdateExclusiveLock;
                // SAFETY: looks in this backend's lock table and the
                // catalog cache.
                unsafe {
                    pg_sys::CheckRelationOidLockedByMe(
                        oid,
                        lock as pg_sys::LOCKMODE,
                        true,
                    ) && pg_sys::get_rel_relkind(oid) as u8
                        == pg_sys::RELKIND_RELATION
                }
            });

        copied.unwrap_or(own)
    }

    /// Whether a `REPACK (CONCURRENTLY)` is building it for its
    /// transient table. It is gone at the end, its pages moved to
    /// the index it copies.
    pub(crate) fn is_repack_copy(self) -> bool {
        self.known_table() != self.table_oid()
    }

    /// The name of the index that REPACK's copy
    /// ([`Self::is_repack_copy`]) is of, by its place: REPACK copies
    /// the table's indexes in list order (`build_new_indexes`).
    pub(crate) fn repacked(self) -> Option<String> {
        let place = self
            .with_table(index_list)
            .into_iter()
            .position(|oid| oid == self.oid())?;
        let indexes = self.with_known_table(index_list);

        rel_name(*indexes.get(place)?)
    }

    /// The names of the other indexes of its table, invalid ones
    /// included. From the relcache, with no SQL to run under the
    /// caller's `search_path`.
    pub(crate) fn sibling_names(self) -> Vec<String> {
        self.with_table(index_list)
            .into_iter()
            .filter(|&oid| oid != self.oid())
            .filter_map(rel_name)
            .collect()
    }

    /// The OID of the index's table.
    pub(crate) fn table_oid(self) -> pg_sys::Oid {
        // SAFETY: an open index's `rd_index`.
        unsafe { (*(*self.rel).rd_index).indrelid }
    }

    /// The index's table's name for SQL (for REPACK's copy, the table
    /// copied), schema-qualified (the open table holds its schema;
    /// unqualified were it gone).
    pub(crate) fn table_sql_name(self) -> String {
        let (schema, name) = self.with_known_table(|table| {
            // SAFETY: an open relation's `rd_rel` and its
            // NUL-terminated name; `get_namespace_name` gives a
            // palloc'd copy, or NULL for a schema gone.
            unsafe {
                let rel = (*table).rd_rel;
                let name = std::ffi::CStr::from_ptr(
                    (*rel).relname.data.as_ptr(),
                )
                .to_string_lossy()
                .into_owned();
                let schema =
                    pg_sys::get_namespace_name((*rel).relnamespace);
                let schema = (!schema.is_null()).then(|| {
                    let copy = std::ffi::CStr::from_ptr(schema)
                        .to_string_lossy()
                        .into_owned();
                    pg_sys::pfree(schema.cast());
                    copy
                });
                (schema, name)
            }
        });

        crate::errors::qualified(schema.as_deref(), &name)
    }

    /// The `CREATE INDEX` statement of the index, as
    /// `pg_get_indexdef` spells it.
    pub(crate) fn definition(self) -> String {
        // SAFETY: an open index, in the catalog this transaction
        // sees; a palloc'd, NUL-terminated string back.
        unsafe {
            let def = pg_sys::pg_get_indexdef_string(self.oid());
            let copy = std::ffi::CStr::from_ptr(def)
                .to_string_lossy()
                .into_owned();
            pg_sys::pfree(def.cast());
            copy
        }
    }

    /// The index's current relfilenode: a rebuild changes it.
    pub(crate) fn relfilenode(self) -> pg_sys::RelFileNumber {
        // SAFETY: an open relation (`from_raw`).
        unsafe { (*self.rel).rd_locator.relNumber }
    }

    /// The tablespace, database and relfilenode of the index's file,
    /// which no other index of the server has.
    pub(crate) fn file(self) -> [u32; 3] {
        // SAFETY: an open relation (`from_raw`).
        let file = unsafe { (*self.rel).rd_locator };

        [
            file.spcOid.to_u32(),
            file.dbOid.to_u32(),
            file.relNumber.to_u32(),
        ]
    }

    /// The right to read the centroid directory for the others too
    /// (`scan::directory`); `None` while another session has it, but
    /// for the workers of one parallel query, whose locks do not
    /// conflict (`shared::create` turns the second away). The
    /// heavyweight lock of block 0, which nothing else takes and an
    /// error gives back. Nobody may queue for it: Postgres cancels
    /// an autovacuum others wait for, and `lock_timeout` would fail
    /// a search. Not under a page's lock.
    pub(crate) fn try_lock_directory_load(
        self
    ) -> Option<LoadLock<'rel>> {
        // SAFETY: an open relation (`from_raw`).
        let locked = unsafe {
            pg_sys::ConditionalLockPage(self.rel, 0, LoadLock::MODE)
        };

        // Lazily: a dropped one unlocks.
        locked.then(|| LoadLock(self))
    }

    /// The index's schema name; `None` for a schema dropped
    /// meanwhile.
    pub(crate) fn schema(self) -> Option<String> {
        // SAFETY: an open relation's `rd_rel`; `get_namespace_name`
        // returns a palloc'd copy, or NULL for a schema dropped
        // meanwhile.
        unsafe {
            let name = pg_sys::get_namespace_name(
                (*(*self.rel).rd_rel).relnamespace,
            );
            if name.is_null() {
                return None;
            }
            let copy = std::ffi::CStr::from_ptr(name)
                .to_string_lossy()
                .into_owned();
            pg_sys::pfree(name.cast());
            Some(copy)
        }
    }

    /// `REINDEX INDEX <name>` for this index, the HINT of every
    /// unreadable-index error.
    pub(crate) fn reindex_hint(self) -> String {
        crate::errors::reindex_command(
            self.schema().as_deref(),
            &self.name(),
        )
    }

    /// XX002 for a page of this index the reader cannot trust.
    pub(crate) fn corrupt(
        self,
        message: String,
    ) -> ! {
        crate::errors::corrupt_index(message)
            .hint(self.reindex_hint())
            .raise()
    }

    /// The index's name for a message: schema-qualified, quoted by
    /// Postgres.
    pub(crate) fn qualified_name(self) -> String {
        crate::errors::qualified(
            self.schema().as_deref(),
            &self.name(),
        )
    }

    /// The index's name, unqualified.
    pub(crate) fn name(self) -> String {
        // SAFETY: an open relation's `rd_rel` and its NUL-terminated
        // name.
        unsafe {
            std::ffi::CStr::from_ptr(
                (*(*self.rel).rd_rel).relname.data.as_ptr(),
            )
        }
        .to_string_lossy()
        .into_owned()
    }

    /// The table column that holds the vectors: the first key
    /// column (`am::ambuild`).
    pub(crate) fn vector_attnum(self) -> i16 {
        // SAFETY: an open index's `rd_index`, of at least one key
        // column.
        unsafe {
            (*(*self.rel).rd_index).indkey.values.as_ptr().read()
        }
    }

    /// The table column of the filter, the second key column, and the
    /// type its operator class takes, if any. The column's own type
    /// may be another with the same datums: a varchar, or a domain
    /// `ALTER TABLE` gave it without a rebuild of the index.
    pub(crate) fn filter_column(self) -> Option<(i16, pg_sys::Oid)> {
        // SAFETY: an open index's `rd_index`; `indkey` and
        // `rd_opcintype` hold its `indnkeyatts` key columns.
        unsafe {
            let index = (*self.rel).rd_index;

            ((*index).indnkeyatts > 1).then(|| {
                (
                    (*index).indkey.values.as_ptr().add(1).read(),
                    (*self.rel).rd_opcintype.add(1).read(),
                )
            })
        }
    }

    /// Whether it is a temporary table's: only its backend reads
    /// it.
    pub(crate) fn is_temporary(self) -> bool {
        // SAFETY: an open relation's `rd_rel`.
        let persistence =
            unsafe { (*(*self.rel).rd_rel).relpersistence };

        crate::pg::char_byte(persistence)
            == pg_sys::RELPERSISTENCE_TEMP
    }

    /// The relation's block count (main fork).
    pub(crate) fn n_blocks(self) -> pg_sys::BlockNumber {
        // SAFETY: an open relation (`from_raw`).
        unsafe {
            pg_sys::RelationGetNumberOfBlocksInFork(
                self.rel,
                pg_sys::ForkNumber::MAIN_FORKNUM,
            )
        }
    }

    /// Page `block`, pinned and locked. Postgres raises for a block
    /// past the end.
    pub(crate) fn read(
        self,
        block: pg_sys::BlockNumber,
        lock: Lock,
    ) -> PageBuf {
        // SAFETY: an open relation (`from_raw`); the buffer is
        // pinned before it is locked, and `PageBuf` releases both.
        unsafe {
            let buffer = pg_sys::ReadBufferExtended(
                self.rel,
                pg_sys::ForkNumber::MAIN_FORKNUM,
                block,
                pg_sys::ReadBufferMode::RBM_NORMAL,
                std::ptr::null_mut(),
            );
            pg_sys::LockBuffer(buffer, lock.mode() as _);
            PageBuf::new(buffer, lock)
        }
    }

    /// A page for a list or directory chain, both of whose readers
    /// check a page's chain id, locked exclusively: write it whole
    /// with [`Image::Full`]. A page VACUUM freed (`engine::split`)
    /// if the free space map has one this backend can lock at once
    /// and that is still new or carries the free signature
    /// (`pages::is_free`), else [`extend`](Self::extend).
    /// The conditional lock, as nbtree's `_bt_allocbuf`: the caller
    /// may hold a tail page, and a page the map names stale may be
    /// in use.
    pub(crate) fn allocate(self) -> PageBuf {
        // Pages another backend held the lock of: still free,
        // perhaps, so they go back in the map the lookup took them
        // from, after it, or it would hand them out again.
        let mut held = Vec::new();
        let mut found = None;
        for _ in 0..ALLOCATE_TRIES {
            // SAFETY: an open relation (`from_raw`).
            let block = unsafe { pg_sys::GetFreeIndexPage(self.rel) };
            if block == pg_sys::InvalidBlockNumber {
                break;
            }
            match self.try_read_exclusive(block) {
                Some(page)
                    if page.is_new()
                        || pages::is_free(page.used_contents()) =>
                {
                    found = Some(page);
                    break;
                }
                // In use again: the map was stale.
                Some(_) => {}
                None => held.push(block),
            }
        }
        for block in held {
            self.record_free_page(block);
        }

        found.unwrap_or_else(|| self.extend())
    }

    /// Page `block`, pinned and locked exclusively if no other
    /// backend holds its lock; `None` (and no pin) if one does.
    pub(crate) fn try_read_exclusive(
        self,
        block: pg_sys::BlockNumber,
    ) -> Option<PageBuf> {
        // SAFETY: an open relation (`from_raw`); the buffer is
        // pinned before the lock is tried, and released or handed
        // to `PageBuf`, which releases both.
        unsafe {
            let buffer = pg_sys::ReadBufferExtended(
                self.rel,
                pg_sys::ForkNumber::MAIN_FORKNUM,
                block,
                pg_sys::ReadBufferMode::RBM_NORMAL,
                std::ptr::null_mut(),
            );
            if pg_sys::ConditionalLockBuffer(buffer) {
                Some(PageBuf::new(buffer, Lock::Exclusive))
            } else {
                pg_sys::ReleaseBuffer(buffer);

                None
            }
        }
    }

    /// Records `block` as free in the free space map, for
    /// [`allocate`](Self::allocate).
    pub(crate) fn record_free_page(
        self,
        block: pg_sys::BlockNumber,
    ) {
        // SAFETY: an open relation (`from_raw`).
        unsafe { pg_sys::RecordFreeIndexPage(self.rel, block) }
    }

    /// Whether the free space map names a page, which stays in it.
    pub(crate) fn has_free_page(self) -> bool {
        // SAFETY: an open relation (`from_raw`). Half a page is what
        // `RecordFreeIndexPage` and `GetFreeIndexPage` go by.
        let block = unsafe {
            pg_sys::GetPageWithFreeSpace(
                self.rel,
                pg_sys::BLCKSZ as usize / 2,
            )
        };

        block != pg_sys::InvalidBlockNumber
    }

    /// TEST-ONLY: takes every page out of the free space map, which
    /// a crash or a failover can lose.
    #[cfg(feature = "pg_test")]
    pub(crate) fn test_lose_free_pages(self) {
        // SAFETY: an open relation (`from_raw`).
        while unsafe { pg_sys::GetFreeIndexPage(self.rel) }
            != pg_sys::InvalidBlockNumber
        {}
    }

    /// Updates the free space map's upper levels after
    /// [`record_free_page`](Self::record_free_page)s, so searches
    /// find them.
    pub(crate) fn vacuum_free_space_map(self) {
        // SAFETY: an open relation (`from_raw`).
        unsafe { pg_sys::IndexFreeSpaceMapVacuum(self.rel) }
    }

    /// A new page at the end of the relation, locked exclusively and
    /// not yet initialized: write it with [`Image::Full`]. Takes the
    /// relation extension lock around the block number, so
    /// concurrent extenders (inserts into different lists) never get
    /// the same block.
    pub(crate) fn extend(self) -> PageBuf {
        // SAFETY: the extension lock serializes extenders.
        unsafe { self.extend_with(0) }
    }

    /// As [`extend`](Self::extend) without the extension lock, as
    /// `P_NEW` does: for `ambuild`, which writes every page in block
    /// order.
    ///
    /// # Safety
    /// No other backend extends the relation meanwhile: a new index
    /// under `CREATE INDEX`'s lock, or under `CONCURRENTLY`, where
    /// inserts reach the index only once it is marked ready, after
    /// `ambuild`, and VACUUM's lock conflicts with the build's.
    pub(crate) unsafe fn extend_unshared(self) -> PageBuf {
        // SAFETY: the caller's: no other backend extends the
        // relation.
        unsafe {
            self.extend_with(
                pg_sys::ExtendBufferedFlags::EB_SKIP_EXTENSION_LOCK,
            )
        }
    }

    /// # Safety
    /// As [`extend_unshared`](Self::extend_unshared) if `flags` skips
    /// the extension lock.
    unsafe fn extend_with(
        self,
        flags: pg_sys::ExtendBufferedFlags::Type,
    ) -> PageBuf {
        // SAFETY: an open relation (`from_raw`); `EB_LOCK_FIRST`
        // returns the buffer pinned and exclusively locked.
        unsafe {
            let bmr = pg_sys::BufferManagerRelation {
                rel: self.rel,
                smgr: std::ptr::null_mut(),
                relpersistence: 0,
            };
            let buffer = pg_sys::ExtendBufferedRel(
                bmr,
                pg_sys::ForkNumber::MAIN_FORKNUM,
                std::ptr::null_mut(),
                pg_sys::ExtendBufferedFlags::EB_LOCK_FIRST | flags,
            );
            PageBuf::new(buffer, Lock::Exclusive)
        }
    }

    /// TEST-ONLY: makes every backend drop its relcache entry (and so
    /// its cached metapage and directory) for this index: after a
    /// page edit the cached copy would not show it.
    #[cfg(feature = "pg_test")]
    pub(crate) fn invalidate_relcache(self) {
        // SAFETY: an open relation (`from_raw`).
        unsafe {
            pg_sys::CacheInvalidateRelcacheByRelid((*self.rel).rd_id)
        }
    }
}

impl From<Index<'_>> for pg_sys::Relation {
    fn from(index: Index<'_>) -> Self {
        index.rel
    }
}

/// A `cubelet` index opened by OID under a lock; closed, and the
/// lock released, on drop.
pub(crate) struct OpenIndex {
    rel: pg_sys::Relation,
    lock: pg_sys::LOCKMODE,
}

impl OpenIndex {
    /// Opens `oid` under `lock`: `None` unless it is a `cubelet`
    /// index (a dropped index's OID may name a table now).
    pub(crate) fn open(
        oid: pg_sys::Oid,
        lock: pg_sys::LOCKMODE,
    ) -> Option<Self> {
        // SAFETY: `try_relation_open` takes any OID; an open
        // relation's `rd_rel` is valid.
        unsafe {
            let rel = pg_sys::try_relation_open(oid, lock);
            if rel.is_null() {
                return None;
            }
            let opened = OpenIndex { rel, lock };
            let cubelet =
                pg_sys::get_am_oid(c"cubelet".as_ptr(), false);
            let form = *(*rel).rd_rel;
            (crate::pg::char_byte(form.relkind)
                == pg_sys::RELKIND_INDEX
                && form.relam == cubelet)
                .then_some(opened)
        }
    }

    /// [`Self::open`] under `AccessShareLock`, and `None` too while
    /// another's lock would make it wait.
    pub(crate) fn open_if_free(oid: pg_sys::Oid) -> Option<Self> {
        let lock = pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        if !crate::pg::try_lock_relation(oid, lock) {
            return None;
        }
        let no_lock = pg_sys::NoLock as pg_sys::LOCKMODE;
        let Some(mut open) = Self::open(oid, no_lock) else {
            crate::pg::unlock_relation(oid, lock);

            return None;
        };
        // Taken above: `drop` releases it.
        open.lock = lock;

        Some(open)
    }

    pub(crate) fn index(&self) -> Index<'_> {
        // SAFETY: a `cubelet` index, open while `self` is borrowed.
        unsafe { Index::from_raw(self.rel) }
    }
}

impl Drop for OpenIndex {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // The abort closes it.
            return;
        }

        // SAFETY: opened by `open`.
        unsafe { pg_sys::relation_close(self.rel, self.lock) }
    }
}

/// [`Index::try_lock_directory_load`]'s, released on drop.
pub(crate) struct LoadLock<'rel>(Index<'rel>);

impl LoadLock<'_> {
    const MODE: pg_sys::LOCKMODE =
        pg_sys::ExclusiveLock as pg_sys::LOCKMODE;
}

impl Drop for LoadLock<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // The abort releases it.
            return;
        }

        // SAFETY: taken by `try_lock_directory_load`.
        unsafe { pg_sys::UnlockPage(self.0.rel, 0, Self::MODE) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lock {
    Share,
    Exclusive,
}

impl Lock {
    fn mode(self) -> i32 {
        match self {
            Lock::Share => pg_sys::BUFFER_LOCK_SHARE as i32,
            Lock::Exclusive => pg_sys::BUFFER_LOCK_EXCLUSIVE as i32,
        }
    }
}

/// A pinned, locked page of an [`Index`]; unlocked and unpinned on
/// drop, but for unwinding from an error, when the (sub)transaction
/// abort releases it. Drop it before raising a corrupt-index error:
/// the error's HINT reads the catalogs, which may wait on a lock, and
/// must not do so under a buffer lock.
pub(crate) struct PageBuf {
    buffer: pg_sys::Buffer,
    lock: Lock,
    /// False once [`try_write`] gave the lock back to raise.
    locked: bool,
    /// Buffers belong to this backend: not `Send`.
    _local: PhantomData<*const ()>,
}

impl PageBuf {
    fn new(
        buffer: pg_sys::Buffer,
        lock: Lock,
    ) -> Self {
        PageBuf {
            buffer,
            lock,
            locked: true,
            _local: PhantomData,
        }
    }

    /// Sets `pd_lower` with no WAL record, as on-disk damage would:
    /// a logged write zeroes the bytes it cuts off.
    #[cfg(feature = "pg_test")]
    pub(crate) fn damage_lower(
        &mut self,
        lower: u16,
    ) {
        assert_eq!(self.lock, Lock::Exclusive);

        // SAFETY: a pinned buffer, locked exclusively.
        unsafe {
            (*self.page().cast::<pg_sys::PageHeaderData>())
                .pd_lower = lower;
            pg_sys::MarkBufferDirty(self.buffer);
        }
    }

    /// Whether this backend holds the page's lock.
    #[cfg(feature = "pg_test")]
    pub(crate) fn locked_by_me(&self) -> bool {
        // SAFETY: a pinned buffer.
        unsafe { pg_sys::BufferIsLockedByMe(self.buffer) }
    }

    /// Gives the lock back, the pin kept, for an error raised next:
    /// its HINT reads the catalogs.
    fn unlock_to_raise(&mut self) {
        if !std::mem::take(&mut self.locked) {
            return;
        }
        // SAFETY: pinned, and locked until here.
        unsafe {
            pg_sys::LockBuffer(
                self.buffer,
                pg_sys::BUFFER_LOCK_UNLOCK as _,
            );
        }
    }

    pub(crate) fn block(&self) -> pg_sys::BlockNumber {
        // SAFETY: a pinned buffer.
        unsafe { pg_sys::BufferGetBlockNumber(self.buffer) }
    }

    fn page(&self) -> pg_sys::Page {
        debug_assert!(self.locked, "read after its unlock to raise");

        // SAFETY: a pinned buffer.
        unsafe { pg_sys::BufferGetPage(self.buffer) }
    }

    /// The page's body after its header:
    /// [`metapage::usable_page_bytes`] bytes.
    pub(crate) fn contents(&self) -> &[u8] {
        // SAFETY: the buffer stays pinned and locked while `self` is
        // borrowed, and the body is that many bytes of the page.
        unsafe { contents_of(self.page()) }
    }

    /// [`contents`](Self::contents) up to `pd_lower`: the bytes a
    /// [`PageImage::contents_mut`] edit can reach.
    pub(crate) fn used_contents(&self) -> &[u8] {
        let used =
            self.lower().saturating_sub(pages::CONTENTS_OFFSET);
        let contents = self.contents();

        &contents[..used.min(contents.len())]
    }

    /// What is wrong with the header's bounds, if anything: generic
    /// WAL copies a page back by them, so they must lie in order
    /// inside the page (as `PageHeaderIsValid` checks on a read).
    pub(crate) fn bounds_problem(&self) -> Option<String> {
        // SAFETY: as `contents`.
        let (lower, upper, special) = unsafe {
            let header =
                &*self.page().cast::<pg_sys::PageHeaderData>();
            (header.pd_lower, header.pd_upper, header.pd_special)
        };

        (lower > upper
            || upper > special
            || u32::from(special) > pg_sys::BLCKSZ)
            .then(|| {
                format!(
                    "pd_lower {lower}, pd_upper {upper}, pd_special \
                     {special} are out of order or past the page"
                )
            })
    }

    /// Whether the page was never initialized (`PageIsNew`): an
    /// extension a crash cut short.
    pub(crate) fn is_new(&self) -> bool {
        // SAFETY: as `contents`.
        unsafe {
            (*self.page().cast::<pg_sys::PageHeaderData>()).pd_upper
                == 0
        }
    }

    /// The header's `pd_lower`: where the page's used bytes end.
    pub(crate) fn lower(&self) -> usize {
        // SAFETY: as `contents`.
        unsafe {
            (*(self.page() as *const pg_sys::PageHeaderData)).pd_lower
                as usize
        }
    }
}

impl Drop for PageBuf {
    fn drop(&mut self) {
        // A Postgres ERROR has reset the interrupt holdoff the
        // release would resume (an assertion, or an underflow).
        if std::thread::panicking() {
            return;
        }

        // SAFETY: pinned since `new`, and locked unless
        // `unlock_to_raise` says not.
        unsafe {
            if self.locked {
                pg_sys::UnlockReleaseBuffer(self.buffer)
            } else {
                pg_sys::ReleaseBuffer(self.buffer)
            }
        }
    }
}

/// How a page enters a [`write`] record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Image {
    /// Logs the bytes that change: an in-place edit.
    Delta,
    /// Logs the whole page: a new or rewritten one.
    Full,
}

/// A page's working copy inside a [`write`] record.
pub(crate) struct PageImage {
    page: pg_sys::Page,
    _local: PhantomData<*const ()>,
}

impl PageImage {
    /// The working copy's body up to `pd_lower`: the record zeroes
    /// the bytes above it, so an edit there would vanish unreported.
    /// [`try_write`] refuses a `pd_lower` past the page.
    pub(crate) fn contents_mut(&mut self) -> &mut [u8] {
        let used =
            self.lower().saturating_sub(pages::CONTENTS_OFFSET);
        let whole = self.whole_mut();
        let used = used.min(whole.len());

        &mut whole[..used]
    }

    fn whole_mut(&mut self) -> &mut [u8] {
        // SAFETY: the copy lives until the record finishes or
        // aborts, after the closure that borrows `self` returns.
        unsafe { contents_of_mut(self.page) }
    }

    /// Initializes the page and writes `body` at the start of its
    /// contents, `pd_lower` just past it.
    pub(crate) fn write_body(
        &mut self,
        body: &[u8],
    ) {
        assert!(
            body.len() <= metapage::usable_page_bytes(),
            "pg_cubelet: page body of {} bytes does not fit",
            body.len()
        ); // internal
        // SAFETY: a full working copy of `BLCKSZ` bytes.
        unsafe {
            pg_sys::PageInit(self.page, pg_sys::BLCKSZ as usize, 0);
        }
        self.whole_mut()[..body.len()].copy_from_slice(body);
        let lower = self.lower() + body.len();
        self.set_lower(lower);
    }

    pub(crate) fn lower(&self) -> usize {
        // SAFETY: as `contents_mut`.
        unsafe {
            (*(self.page as *const pg_sys::PageHeaderData)).pd_lower
                as usize
        }
    }

    pub(crate) fn upper(&self) -> usize {
        // SAFETY: as `contents_mut`.
        unsafe {
            (*(self.page as *const pg_sys::PageHeaderData)).pd_upper
                as usize
        }
    }

    /// TEST-ONLY: a header whose free space ends at `upper`.
    #[cfg(feature = "pg_test")]
    pub(crate) fn set_upper(
        &mut self,
        upper: u16,
    ) {
        // SAFETY: as `contents_mut`.
        unsafe {
            (*self.page.cast::<pg_sys::PageHeaderData>()).pd_upper =
                upper;
        }
    }

    pub(crate) fn set_lower(
        &mut self,
        lower: usize,
    ) {
        let lower = u16::try_from(lower).unwrap_or_else(|_| {
            panic!("pg_cubelet: pd_lower {lower} out of range") // internal
        });

        // SAFETY: as `contents_mut`.
        unsafe {
            (*self.page.cast::<pg_sys::PageHeaderData>()).pd_lower =
                lower;
        }
    }
}

/// Appends a page holding `body` to `index`'s `INIT_FORKNUM`
/// (`ambuildempty`).
///
/// Not through `GenericXLog`: `GenericXLogFinish` emits WAL only if
/// `RelationNeedsWAL`, which is false for an unlogged relation, while
/// the init fork is what `ResetUnloggedRelations` copies over the
/// main fork after a crash. Unlogged, a crash before the next
/// checkpoint leaves a zero page there and the index unreadable for
/// good. So, as core GIN's `ginbuildempty`: `ExtendBufferedRel`
/// (locked; `EB_SKIP_EXTENSION_LOCK` under `CREATE INDEX`'s exclusive
/// lock), the body written in the shared buffer, then
/// `MarkBufferDirty` and `log_newpage_buffer` inside a critical
/// section (it asserts one). The checkpointer flushes the buffer like
/// any other.
///
/// # Safety
/// Only from `ambuildempty`, whose exclusive lock stands in for the
/// skipped extension lock.
pub(crate) unsafe fn append_to_init_fork(
    index: Index,
    body: &[u8],
) {
    // Before the buffer is locked: nothing that can panic runs while
    // it is held unguarded.
    assert!(
        body.len() <= metapage::usable_page_bytes(),
        "pg_cubelet: page body of {} bytes does not fit",
        body.len()
    ); // internal
    // SAFETY: the caller's (`ambuildempty`'s lock); the page is
    // pinned and locked from `ExtendBufferedRel` to
    // `UnlockReleaseBuffer`, and `body` fits its contents.
    unsafe {
        let bmr = pg_sys::BufferManagerRelation {
            rel: index.into(),
            smgr: std::ptr::null_mut(),
            relpersistence: 0,
        };
        let buffer = pg_sys::ExtendBufferedRel(
            bmr,
            pg_sys::ForkNumber::INIT_FORKNUM,
            std::ptr::null_mut(),
            pg_sys::ExtendBufferedFlags::EB_LOCK_FIRST
                | pg_sys::ExtendBufferedFlags::EB_SKIP_EXTENSION_LOCK,
        );
        let page = pg_sys::BufferGetPage(buffer);
        pg_sys::PageInit(page, pg_sys::BLCKSZ as usize, 0);
        std::ptr::copy_nonoverlapping(
            body.as_ptr(),
            pg_sys::PageGetContents(page).cast::<u8>(),
            body.len(),
        );
        (*page.cast::<pg_sys::PageHeaderData>()).pd_lower +=
            body.len() as u16;

        // `START_CRIT_SECTION`/`END_CRIT_SECTION` are macros pgrx
        // does not bind; they only bump `CritSectionCount`.
        pg_sys::CritSectionCount += 1;
        pg_sys::MarkBufferDirty(buffer);
        pg_sys::log_newpage_buffer(buffer, true);
        pg_sys::CritSectionCount -= 1;

        pg_sys::UnlockReleaseBuffer(buffer);
    }
}

/// Changes `pages` through one GenericXLog record of `index`: `edit`
/// changes their working copies, which are applied and logged at
/// once when it returns (a reader sees all or none), and discarded if
/// it panics. Every page must be locked exclusively.
pub(crate) fn write<const N: usize, T>(
    index: Index,
    pages: [(&mut PageBuf, Image); N],
    edit: impl FnOnce(&mut [PageImage; N]) -> T,
) -> T {
    match try_write(index, pages, |images| {
        Ok::<_, std::convert::Infallible>(edit(images))
    }) {
        Ok(out) => out,
        Err(never) => match never {},
    }
}

/// As [`write`], but an `Err` from `edit` discards the changes.
pub(crate) fn try_write<const N: usize, T, E>(
    index: Index,
    mut pages: [(&mut PageBuf, Image); N],
    edit: impl FnOnce(&mut [PageImage; N]) -> Result<T, E>,
) -> Result<T, E> {
    struct Record(*mut pg_sys::GenericXLogState);
    impl Drop for Record {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: started and neither finished nor aborted.
                unsafe { pg_sys::GenericXLogAbort(self.0) }
            }
        }
    }

    // Past the page, the copy back writes over shared memory.
    let bad = pages.iter().find_map(|(buf, _)| {
        buf.bounds_problem().map(|problem| (buf.block(), problem))
    });
    if let Some((block, problem)) = bad {
        for (buf, _) in &mut pages {
            buf.unlock_to_raise();
        }
        corrupt!(
            index,
            "pg_cubelet: corrupt page at block {block} — {problem}"
        );
    }

    // SAFETY: an open relation (`Index::from_raw`).
    let mut record =
        Record(unsafe { pg_sys::GenericXLogStart(index.rel) });
    let mut images = pages.map(|(buf, image)| {
        assert!(
            buf.lock == Lock::Exclusive,
            "pg_cubelet: a logged page must be locked exclusively"
        ); // internal
        let flags = match image {
            Image::Delta => 0,
            Image::Full => pg_sys::GENERIC_XLOG_FULL_IMAGE as i32,
        };
        // SAFETY: a started record and an exclusively locked buffer
        // that `pages` keeps borrowed until the record ends.
        let page = unsafe {
            pg_sys::GenericXLogRegisterBuffer(
                record.0, buf.buffer, flags,
            )
        };
        PageImage {
            page,
            _local: PhantomData,
        }
    });
    let out = edit(&mut images)?;
    let state =
        std::mem::replace(&mut record.0, std::ptr::null_mut());
    // SAFETY: started and not yet finished; `record` no longer owns
    // it, so an error inside does not abort it twice.
    unsafe { pg_sys::GenericXLogFinish(state) };

    Ok(out)
}

/// # Safety
/// `page` is a whole page that stays valid while the slice is used.
unsafe fn contents_of<'a>(page: pg_sys::Page) -> &'a [u8] {
    // SAFETY: the caller's: a whole page, valid while the slice
    // lives; its body is that many bytes.
    unsafe {
        std::slice::from_raw_parts(
            pg_sys::PageGetContents(page) as *const u8,
            metapage::usable_page_bytes(),
        )
    }
}

/// # Safety
/// As [`contents_of`], and nothing else refers to the page's body
/// while the slice is used.
unsafe fn contents_of_mut<'a>(page: pg_sys::Page) -> &'a mut [u8] {
    // SAFETY: as `contents_of`, and the caller's exclusive access.
    unsafe {
        std::slice::from_raw_parts_mut(
            pg_sys::PageGetContents(page).cast::<u8>(),
            metapage::usable_page_bytes(),
        )
    }
}
