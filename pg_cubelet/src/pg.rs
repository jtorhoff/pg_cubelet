//! Safe wrappers for the Postgres C functions and globals this crate
//! uses that are sound for any argument: each takes plain values,
//! raises on its own errors and returns no pointer into Postgres
//! memory.

use std::ffi::{CStr, CString};

use pgrx::{
    guc::{GucContext, GucFlags, GucRegistry, GucSetting},
    pg_sys,
};

use crate::gucs::RebuildSizes;

/// The calling role (`GetUserId`).
pub(crate) fn current_user() -> pg_sys::Oid {
    // SAFETY: reads a backend global.
    unsafe { pg_sys::GetUserId() }
}

/// The current database (`MyDatabaseId`).
pub(crate) fn current_database() -> pg_sys::Oid {
    // SAFETY: reads a backend global.
    unsafe { pg_sys::MyDatabaseId }
}

/// This database's name.
pub(crate) fn database_name() -> String {
    // SAFETY: a catalog lookup by OID returning a palloc'd copy or
    // null.
    unsafe {
        take_cstring(pg_sys::get_database_name(current_database()))
    }
    .unwrap_or_default()
}

/// The WAL timeline this server writes, another one after a
/// failover; 0 on a standby, which writes none.
pub(crate) fn timeline() -> i64 {
    // SAFETY: read shared state; past recovery, as Postgres asserts.
    unsafe {
        if pg_sys::RecoveryInProgress() {
            0
        } else {
            i64::from(pg_sys::GetWALInsertionTimeLine())
        }
    }
}

/// 25006 naming `command` in a read-only transaction, as every one
/// on a standby is.
pub(crate) fn refuse_read_only(command: &CStr) {
    // SAFETY: reads transaction state; copies the name if it raises.
    unsafe { pg_sys::PreventCommandIfReadOnly(command.as_ptr()) }
}

/// This process's pid (`MyProcPid`).
pub(crate) fn my_pid() -> i32 {
    // SAFETY: reads a backend global.
    unsafe { pg_sys::MyProcPid }
}

/// `max_worker_processes`: the server's background worker slots.
pub(crate) fn max_worker_processes() -> i32 {
    // SAFETY: reads a setting, fixed while the server runs.
    unsafe { pg_sys::max_worker_processes }
}

/// Ends the latch wait of backend `pid`, if there is one. A pid
/// that another backend took over wakes that one for nothing.
pub(crate) fn set_latch(pid: i32) {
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

/// The next full transaction id, as a `u64`: what VACUUM stamps a
/// retired list with, and the metapage when pages begin to wait
/// (`engine::split`, `engine::regroup`).
pub(crate) fn next_full_xid() -> u64 {
    // SAFETY: reads shared state under its own lock.
    unsafe { pg_sys::ReadNextFullTransactionId().value }
}

/// The memory a VACUUM may use, in bytes: `autovacuum_work_mem` in an
/// autovacuum worker if set, else `maintenance_work_mem`, as
/// Postgres's own index cleanups take it.
pub(crate) fn vacuum_work_mem_bytes() -> usize {
    // SAFETY: reads backend globals (GUCs, in kB).
    let kb = unsafe {
        let own = pg_sys::autovacuum_work_mem;
        if pg_sys::MyBackendType
            == pg_sys::BackendType::B_AUTOVAC_WORKER
            && own != -1
        {
            own
        } else {
            pg_sys::maintenance_work_mem
        }
    };

    usize::try_from(kb).unwrap_or(0).saturating_mul(1024)
}

/// Whether a `CREATE EXTENSION` or `ALTER EXTENSION UPDATE` script is
/// running.
pub(crate) fn creating_extension() -> bool {
    // SAFETY: reads a backend global.
    unsafe { pg_sys::creating_extension }
}

/// The table `index` is on; Postgres raises if it is not an index.
pub(crate) fn index_table(index: pg_sys::Oid) -> pg_sys::Oid {
    // SAFETY: a syscache lookup by OID.
    unsafe { pg_sys::IndexGetRelation(index, false) }
}

/// [`index_table`], `None` if the index is gone.
pub(crate) fn find_index_table(
    index: pg_sys::Oid
) -> Option<pg_sys::Oid> {
    // SAFETY: a syscache lookup by OID.
    let table = unsafe { pg_sys::IndexGetRelation(index, true) };

    (table != pg_sys::InvalidOid).then_some(table)
}

/// Whether `reindex_index` is rebuilding `index` (REINDEX, VACUUM
/// FULL, CLUSTER, TRUNCATE).
pub(crate) fn reindex_is_processing(index: pg_sys::Oid) -> bool {
    // SAFETY: reads backend state.
    unsafe { pg_sys::ReindexIsProcessingIndex(index) }
}

/// Whether this is a client's backend (not a background worker).
pub(crate) fn is_client_backend() -> bool {
    // SAFETY: reads backend state.
    unsafe { pg_sys::MyBackendType == pg_sys::BackendType::B_BACKEND }
}

/// Whether this backend reports a `CREATE INDEX CONCURRENTLY` in
/// `pg_stat_progress_create_index`. `REINDEX CONCURRENTLY` reports
/// itself; with `track_activities` off (superuser-only) nothing is
/// reported and this is false.
pub(crate) fn reports_create_index_concurrently() -> bool {
    use pg_sys::{
        PROGRESS_CREATEIDX_COMMAND as COMMAND,
        PROGRESS_CREATEIDX_COMMAND_CREATE_CONCURRENTLY as CIC,
        ProgressCommandType::PROGRESS_COMMAND_CREATE_INDEX as CREATE,
    };

    // SAFETY: this backend's own status entry, which only it writes;
    // null before the entry exists.
    unsafe {
        let entry = pg_sys::MyBEEntry;
        !entry.is_null()
            && (*entry).st_progress_command == CREATE
            && (*entry).st_progress_param[COMMAND as usize]
                == i64::from(CIC)
    }
}

/// Counts a search of the open relation `index`
/// (`pg_stat_all_indexes.idx_scan`): what `pgstat_count_index_scan`,
/// a macro, does.
///
/// # Safety
/// `index` is an open index.
pub(crate) unsafe fn count_index_scan(index: pg_sys::Relation) {
    // SAFETY: the caller's open index; `pgstat_info` is null or this
    // backend's own pending counts.
    unsafe {
        if (*index).pgstat_info.is_null() {
            if !(*index).pgstat_enabled {
                return;
            }
            pg_sys::pgstat_assoc_relation(index);
        }
        (*(*index).pgstat_info).counts.numscans += 1;
    }
}

/// Runs `body` with `search_path` set to `pg_catalog, pg_temp`. For
/// a function a superuser calls: an operator another role made in
/// a schema on the caller's path, for exactly the types of one of our
/// queries, would run in place of the built-in one.
pub(crate) fn with_safe_search_path<T>(
    body: impl FnOnce() -> T
) -> T {
    // SAFETY: backend state, set back below; an error in `body` has
    // the (sub)transaction's abort set it back.
    let nest = unsafe {
        let nest = pg_sys::NewGUCNestLevel();
        pg_sys::RestrictSearchPath();

        nest
    };
    let out = body();
    // SAFETY: as above.
    unsafe { pg_sys::AtEOXact_GUC(false, nest) };

    out
}

/// Runs `body` as `owner` under the restrictions a build puts on
/// what it calls (`index_build`): the worker is a superuser, and
/// `body` may run a view's functions.
pub(crate) fn as_table_owner<T>(
    owner: pg_sys::Oid,
    body: impl FnOnce() -> T,
) -> T {
    let (mut user, mut context) = (pg_sys::InvalidOid, 0);
    // SAFETY: backend state, set back below; an error in `body` has
    // the (sub)transaction's abort set it back.
    unsafe {
        pg_sys::GetUserIdAndSecContext(&mut user, &mut context);
        pg_sys::SetUserIdAndSecContext(
            owner,
            context | pg_sys::SECURITY_RESTRICTED_OPERATION as i32,
        );
    }
    let out = with_safe_search_path(body);
    // SAFETY: as above.
    unsafe { pg_sys::SetUserIdAndSecContext(user, context) };

    out
}

/// Whether a client's transaction block is open.
pub(crate) fn is_transaction_block() -> bool {
    // SAFETY: plain backend state.
    unsafe { pg_sys::IsTransactionBlock() }
}

/// Whether this backend sees searches counted (`track_counts`).
pub(crate) fn counts_searches() -> bool {
    // SAFETY: reads a GUC's variable.
    unsafe { pg_sys::pgstat_track_counts }
}

/// Runs `body` under a snapshot taken now: what it reads of a
/// relation locked just before is no older than the lock. After an
/// ERROR the (sub)transaction's abort drops the snapshot.
pub(crate) fn with_latest_snapshot<T>(body: impl FnOnce() -> T) -> T {
    // SAFETY: pushed and popped in pairs.
    unsafe {
        pg_sys::PushActiveSnapshot(pg_sys::GetLatestSnapshot())
    };
    let out = body();
    // SAFETY: as above.
    unsafe { pg_sys::PopActiveSnapshot() };

    out
}

/// Runs `body` under the snapshot a statement begun now would take:
/// it sees what the transaction did so far, and what others
/// committed where its isolation level lets a new statement. SPI
/// that only reads, as a standby's must, sees the running
/// statement's snapshot otherwise. After an ERROR as
/// [`with_latest_snapshot`].
pub(crate) fn with_new_snapshot<T>(body: impl FnOnce() -> T) -> T {
    // SAFETY: what SPI does before a statement that may write, less
    // the transaction id; pushed and popped in pairs.
    unsafe {
        pg_sys::CommandCounterIncrement();
        pg_sys::PushActiveSnapshot(pg_sys::GetTransactionSnapshot());
    }
    let out = body();
    // SAFETY: as above.
    unsafe { pg_sys::PopActiveSnapshot() };

    out
}

/// Sets the `values`, each at its parameter (`PROGRESS_*`), of this
/// backend's command progress report. Does nothing with
/// `track_activities` off.
pub(crate) fn update_progress<const N: usize>(
    values: [(u32, i64); N]
) {
    let params = values.map(|(param, _)| {
        assert!(
            param < pg_sys::PGSTAT_NUM_PROGRESS_PARAM,
            "pg_cubelet: no progress parameter {param}"
        ); // internal

        param as i32
    });
    let values = values.map(|(_, value)| value);

    // SAFETY: writes this backend's own entry, at parameters it has;
    // both arrays are `N` long.
    unsafe {
        pg_sys::pgstat_progress_update_multi_param(
            N as i32,
            params.as_ptr(),
            values.as_ptr(),
        );
    }
}

/// This backend's command progress report (`pg_stat_progress_*`), to
/// begin again after a subtransaction's rollback, which ends it.
pub(crate) struct Progress {
    command: pg_sys::ProgressCommandType::Type,
    target: pg_sys::Oid,
    params: [i64; pg_sys::PGSTAT_NUM_PROGRESS_PARAM as usize],
}

impl Progress {
    /// The report now, `None` if there is none.
    pub(crate) fn now() -> Option<Self> {
        use pg_sys::ProgressCommandType::PROGRESS_COMMAND_INVALID;

        // SAFETY: as `reports_create_index_concurrently`.
        unsafe {
            let entry = pg_sys::MyBEEntry;

            (!entry.is_null()
                && (*entry).st_progress_command
                    != PROGRESS_COMMAND_INVALID)
                .then(|| Progress {
                    command: (*entry).st_progress_command,
                    target: (*entry).st_progress_command_target,
                    params: (*entry).st_progress_param,
                })
        }
    }

    /// TEST-ONLY: the value at `param` (`PROGRESS_*`).
    #[cfg(feature = "pg_test")]
    pub(crate) fn param(
        &self,
        param: u32,
    ) -> i64 {
        self.params[param as usize]
    }

    pub(crate) fn begin_again(&self) {
        let at: [i32; pg_sys::PGSTAT_NUM_PROGRESS_PARAM as usize] =
            std::array::from_fn(|i| i as i32);

        // SAFETY: writes this backend's own entry; `at` and `params`
        // are that many long.
        unsafe {
            pg_sys::pgstat_progress_start_command(
                self.command,
                self.target,
            );
            pg_sys::pgstat_progress_update_multi_param(
                at.len() as i32,
                at.as_ptr(),
                self.params.as_ptr(),
            );
        }
    }
}

/// `rel`'s blocks, its main fork's.
///
/// # Safety
/// `rel` is an open table.
pub(crate) unsafe fn heap_blocks(rel: pg_sys::Relation) -> u32 {
    // SAFETY: the caller's open table.
    unsafe {
        pg_sys::RelationGetNumberOfBlocksInFork(
            rel,
            pg_sys::ForkNumber::MAIN_FORKNUM,
        )
    }
}

/// `rel`'s pages and its TOAST table's, in bytes.
///
/// # Safety
/// `rel` is an open table.
pub(crate) unsafe fn table_bytes(rel: pg_sys::Relation) -> u64 {
    let blocks = |rel: pg_sys::Relation| {
        // SAFETY: an open relation.
        let n = unsafe {
            pg_sys::RelationGetNumberOfBlocksInFork(
                rel,
                pg_sys::ForkNumber::MAIN_FORKNUM,
            )
        };
        u64::from(n)
    };
    // SAFETY: the caller's open table.
    let toast = unsafe { (*(*rel).rd_rel).reltoastrelid };
    let mut total = blocks(rel);
    if toast != pg_sys::InvalidOid {
        let lock = pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        // SAFETY: the open table's TOAST table, closed here.
        unsafe {
            let toast = pg_sys::relation_open(toast, lock);
            total += blocks(toast);
            pg_sys::relation_close(toast, lock);
        }
    }

    total * u64::from(pg_sys::BLCKSZ)
}

/// Whether `role` owns relation `relid`, or is a member of its owner
/// or superuser (`object_ownercheck`).
pub(crate) fn owns_relation(
    relid: pg_sys::Oid,
    role: pg_sys::Oid,
) -> bool {
    // SAFETY: a syscache lookup by OIDs.
    unsafe {
        pg_sys::object_ownercheck(
            pg_sys::RelationRelationId,
            relid,
            role,
        )
    }
}

/// The role that owns relation `relid`, `None` for one dropped
/// meanwhile.
pub(crate) fn relation_owner(
    relid: pg_sys::Oid
) -> Option<pg_sys::Oid> {
    // SAFETY: a syscache lookup by OID; the owner is copied before
    // the tuple is released.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(
            pg_sys::SysCacheIdentifier::RELOID as _,
            pg_sys::Datum::from(relid),
        );
        if tuple.is_null() {
            return None;
        }
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_class>();
        let owner = form.relowner;
        pg_sys::ReleaseSysCache(tuple);
        Some(owner)
    }
}

/// Whether another transaction that still runs has locked or changed
/// the row at `row` of `table`. Reads only: to lock the row, and so
/// find out, takes a transaction id. `false` if `table` is not a
/// heap or has no row there.
pub(crate) fn is_row_held(
    table: pg_sys::Oid,
    row: pg_sys::ItemPointerData,
) -> bool {
    let mut tuple = pg_sys::HeapTupleData {
        t_self: row,
        ..Default::default()
    };
    // SAFETY: the relation is open and locked and, as checked, a
    // heap; `heap_fetch` checks the TID, and returns true with the
    // buffer pinned. The header is read under the buffer's lock, as
    // its two fields change together.
    let (xmax, infomask) = unsafe {
        let lock = pg_sys::AccessShareLock as pg_sys::LOCKMODE;
        let rel = pg_sys::table_open(table, lock);
        let mut buffer = pg_sys::InvalidBuffer as pg_sys::Buffer;
        let found = (*(*rel).rd_rel).relam
            == pg_sys::HEAP_TABLE_AM_OID
            && pg_sys::heap_fetch(
                rel,
                &raw mut pg_sys::SnapshotAnyData,
                &raw mut tuple,
                &raw mut buffer,
                false,
            );
        let header = found.then(|| {
            pg_sys::LockBuffer(
                buffer,
                pg_sys::BufferLockMode::BUFFER_LOCK_SHARE,
            );
            let header = &*tuple.t_data;
            let read = (
                header.t_choice.t_heap.t_xmax,
                u32::from(header.t_infomask),
            );
            pg_sys::UnlockReleaseBuffer(buffer);

            read
        });
        pg_sys::table_close(rel, lock);
        match header {
            Some(read) => read,
            None => return false,
        }
    };
    if infomask & pg_sys::HEAP_XMAX_INVALID != 0 {
        return false;
    }
    if infomask & pg_sys::HEAP_XMAX_IS_MULTI == 0 {
        return is_anothers_running(xmax);
    }

    // SAFETY: a multixact the row names, so not yet truncated;
    // `members` is a palloc'd array of the length returned, unset if
    // that is not above 0.
    unsafe {
        let mut members = std::ptr::null_mut();
        let n = pg_sys::GetMultiXactIdMembers(
            xmax,
            &raw mut members,
            false,
            infomask & pg_sys::HEAP_XMAX_LOCK_ONLY != 0,
        );
        let Ok(n @ 1..) = usize::try_from(n) else {
            return false;
        };
        let held = std::slice::from_raw_parts(members, n)
            .iter()
            .any(|member| is_anothers_running(member.xid));
        pg_sys::pfree(members.cast());

        held
    }
}

/// Whether `xid` is of a transaction still running, or of a
/// subtransaction of one, and not this one's. Not by `pg_locks`: a
/// subtransaction gives back the lock on its id when it ends, and its
/// parent goes on.
fn is_anothers_running(xid: pg_sys::TransactionId) -> bool {
    // SAFETY: reads backend and shared state, for any id.
    unsafe {
        pg_sys::TransactionIdIsInProgress(xid)
            && !pg_sys::TransactionIdIsCurrentTransactionId(xid)
    }
}

/// The type of column `attnum` of `relid`, `InvalidOid` if none.
pub(crate) fn column_type(
    relid: pg_sys::Oid,
    attnum: i16,
) -> pg_sys::Oid {
    // SAFETY: a syscache lookup.
    unsafe { pg_sys::get_atttype(relid, attnum) }
}

/// The type under a domain, through domains over domains; `oid`
/// itself if it is no domain.
pub(crate) fn base_type(oid: pg_sys::Oid) -> pg_sys::Oid {
    // SAFETY: syscache lookups.
    unsafe { pg_sys::getBaseType(oid) }
}

/// The type modifier of a column of type `oid` declared with
/// `typmod`: a domain's is the one it was made with.
pub(crate) fn base_typmod(
    oid: pg_sys::Oid,
    typmod: i32,
) -> i32 {
    let mut base = typmod;
    // SAFETY: syscache lookups into a local. A domain takes no
    // modifier of its own, so `typmod` is -1 for one, as Postgres
    // asserts.
    unsafe { pg_sys::getBaseTypeAndTypmod(oid, &mut base) };

    base
}

/// Column `attnum`'s collation in `relid`, a table or an index;
/// Postgres raises if there is no such column.
pub(crate) fn column_collation(
    relid: pg_sys::Oid,
    attnum: i16,
) -> pg_sys::Oid {
    let (mut typid, mut typmod, mut collation) =
        (pg_sys::InvalidOid, 0, pg_sys::InvalidOid);
    // SAFETY: a syscache lookup into three locals.
    unsafe {
        pg_sys::get_atttypetypmodcoll(
            relid,
            attnum,
            &mut typid,
            &mut typmod,
            &mut collation,
        )
    };

    collation
}

/// Whether `collation` compares by bytes; Postgres raises for an
/// unknown OID.
pub(crate) fn collation_is_deterministic(
    collation: pg_sys::Oid
) -> bool {
    // SAFETY: a syscache lookup by OID.
    unsafe { pg_sys::get_collation_isdeterministic(collation) }
}

/// The OID of schema `name`, `None` if none (or the name holds a
/// NUL).
pub(crate) fn schema_oid(name: &str) -> Option<pg_sys::Oid> {
    let name = CString::new(name).ok()?;
    // SAFETY: a NUL-terminated name; `missing_ok`.
    let oid =
        unsafe { pg_sys::get_namespace_oid(name.as_ptr(), true) };

    (oid != pg_sys::InvalidOid).then_some(oid)
}

/// The OID of relation `name` in schema `namespace`, `None` if none
/// (or the name holds a NUL).
pub(crate) fn relation_oid(
    name: &str,
    namespace: pg_sys::Oid,
) -> Option<pg_sys::Oid> {
    let name = CString::new(name).ok()?;
    // SAFETY: a NUL-terminated name.
    let oid = unsafe {
        pg_sys::get_relname_relid(name.as_ptr(), namespace)
    };

    (oid != pg_sys::InvalidOid).then_some(oid)
}

/// A live (not dropped) user column, from the `pg_attribute`
/// syscache.
pub(crate) struct Attribute {
    pub(crate) name: String,
    pub(crate) attnum: i16,
    pub(crate) type_oid: pg_sys::Oid,
    pub(crate) typmod: i32,
    /// `attstorage`: `p` plain, `e` external, `m` main, `x`
    /// extended.
    pub(crate) storage: char,
}

/// A `c_char` as its byte: `c_char` is `i8` on x86_64 and `u8` on
/// aarch64-linux, where an `as u8` is a no-op clippy refuses.
pub(crate) fn char_byte(c: std::ffi::c_char) -> u8 {
    c.to_ne_bytes()[0]
}

/// A `NameData` as text.
fn name_of(name: &pg_sys::NameData) -> String {
    let bytes = name.data.map(char_byte);

    CStr::from_bytes_until_nul(&bytes)
        .expect("pg_cubelet: a NameData is NUL-terminated") // internal
        .to_string_lossy()
        .into_owned()
}

/// The attribute a `pg_attribute` syscache tuple holds, `None` for
/// no tuple, a dropped column or a system column; releases the tuple.
///
/// # Safety
/// `tuple` is null or a `pg_attribute` syscache tuple.
unsafe fn attribute_of(
    tuple: pg_sys::HeapTuple
) -> Option<Attribute> {
    if tuple.is_null() {
        return None;
    }

    // SAFETY: the caller's: a `pg_attribute` tuple, released after
    // its fields are copied.
    unsafe {
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_attribute>();
        let attribute =
            (!form.attisdropped && form.attnum > 0).then(|| {
                Attribute {
                    name: name_of(&form.attname),
                    attnum: form.attnum,
                    type_oid: form.atttypid,
                    typmod: form.atttypmod,
                    storage: char_byte(form.attstorage).into(),
                }
            });
        pg_sys::ReleaseSysCache(tuple);
        attribute
    }
}

/// Column `name` of `relid`, `None` if it has none (or the name holds
/// a NUL).
pub(crate) fn attribute_by_name(
    relid: pg_sys::Oid,
    name: &str,
) -> Option<Attribute> {
    let name = CString::new(name).ok()?;

    // SAFETY: a syscache lookup with a NUL-terminated name.
    unsafe {
        attribute_of(pg_sys::SearchSysCacheAttName(
            relid,
            name.as_ptr(),
        ))
    }
}

/// Every live user column of `relid`, in `attnum` order.
pub(crate) fn attributes(relid: pg_sys::Oid) -> Vec<Attribute> {
    let mut out = Vec::new();
    for attnum in 1..=i16::MAX {
        // SAFETY: a syscache lookup by (relid, attnum); the tuple is
        // checked for null before it is read.
        let tuple = unsafe {
            pg_sys::SearchSysCache2(
                pg_sys::SysCacheIdentifier::ATTNUM as _,
                pg_sys::Datum::from(relid),
                pg_sys::Datum::from(attnum),
            )
        };
        // A dropped column keeps its row; the first missing number is
        // past the last column.
        if tuple.is_null() {
            break;
        }
        // SAFETY: a `pg_attribute` syscache tuple.
        out.extend(unsafe { attribute_of(tuple) });
    }

    out
}

/// The `typname` of type `oid`, `None` if none.
pub(crate) fn type_name(oid: pg_sys::Oid) -> Option<String> {
    // SAFETY: a syscache lookup by OID; the name is copied before the
    // tuple is released.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(
            pg_sys::SysCacheIdentifier::TYPEOID as _,
            pg_sys::Datum::from(oid),
        );
        if tuple.is_null() {
            return None;
        }
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_type>();
        let name = name_of(&form.typname);
        pg_sys::ReleaseSysCache(tuple);
        Some(name)
    }
}

/// `relid`'s row estimate (`pg_class.reltuples`): `None` before a
/// VACUUM, an ANALYZE or an index build first counts its rows, or
/// if it is gone.
pub(crate) fn row_estimate(relid: pg_sys::Oid) -> Option<f64> {
    // SAFETY: a syscache lookup by OID; the estimate is copied before
    // the tuple is released.
    unsafe {
        let tuple = pg_sys::SearchSysCache1(
            pg_sys::SysCacheIdentifier::RELOID as _,
            pg_sys::Datum::from(relid),
        );
        if tuple.is_null() {
            return None;
        }
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_class>();
        let rows = form.reltuples;
        pg_sys::ReleaseSysCache(tuple);
        (rows >= 0.0).then_some(f64::from(rows))
    }
}

/// The fraction of `relid`'s column `attnum` that is NULL
/// (`pg_statistic.stanullfrac`): `None` before an ANALYZE, or for a
/// column it keeps no statistics of.
pub(crate) fn null_fraction(
    relid: pg_sys::Oid,
    attnum: i16,
) -> Option<f64> {
    // SAFETY: a syscache lookup by (relid, attnum, not inherited);
    // the fraction is copied before the tuple is released.
    unsafe {
        let tuple = pg_sys::SearchSysCache3(
            pg_sys::SysCacheIdentifier::STATRELATTINH as _,
            pg_sys::Datum::from(relid),
            pg_sys::Datum::from(attnum),
            pg_sys::Datum::from(false),
        );
        if tuple.is_null() {
            return None;
        }
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_statistic>();
        let fraction = form.stanullfrac;
        pg_sys::ReleaseSysCache(tuple);
        Some(f64::from(fraction))
    }
}

/// The name of the operator class of index `index`'s first column,
/// `None` if `index` is not an index.
pub(crate) fn first_index_opclass_name(
    index: pg_sys::Oid
) -> Option<String> {
    // SAFETY: syscache lookups by OID, column 1 (every index has
    // one); the name is copied before the tuple is released.
    unsafe {
        let opclass = pg_sys::get_index_column_opclass(index, 1);
        let tuple = pg_sys::SearchSysCache1(
            pg_sys::SysCacheIdentifier::CLAOID as _,
            pg_sys::Datum::from(opclass),
        );
        if tuple.is_null() {
            return None;
        }
        let form = &*pg_sys::GETSTRUCT!(tuple)
            .get()
            .cast::<pg_sys::FormData_pg_opclass>();
        let name = name_of(&form.opcname);
        pg_sys::ReleaseSysCache(tuple);
        Some(name)
    }
}

/// A palloc'd C string as text, freed; `None` for null.
///
/// # Safety
/// `name` is null or a palloc'd NUL-terminated string.
unsafe fn take_cstring(
    name: *mut std::ffi::c_char
) -> Option<String> {
    if name.is_null() {
        return None;
    }

    // SAFETY: the caller's.
    unsafe {
        let copy =
            CStr::from_ptr(name).to_string_lossy().into_owned();
        pg_sys::pfree(name.cast());
        Some(copy)
    }
}

/// Text in the database's encoding, whose name or statement goes
/// back to Postgres as it came: pgrx raises where it reads what is
/// not UTF-8 into a `String`. Shows such bytes as U+FFFD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DbText(CString);

impl DbText {
    pub(crate) fn as_c_str(&self) -> &CStr {
        &self.0
    }

    /// Whether it shows as it is, for someone to copy.
    pub(crate) fn is_shown_whole(&self) -> bool {
        self.0.to_str().is_ok()
    }

    #[cfg(test)]
    pub(crate) fn of(bytes: &[u8]) -> Self {
        Self(CString::new(bytes).expect("no NUL"))
    }
}

impl std::fmt::Display for DbText {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        f.write_str(&self.0.to_string_lossy())
    }
}

impl pgrx::FromDatum for DbText {
    unsafe fn from_polymorphic_datum(
        datum: pg_sys::Datum,
        is_null: bool,
        typoid: pg_sys::Oid,
    ) -> Option<Self> {
        // SAFETY: the caller's; `text` is laid out as `bytea`, and
        // the bytes are copied.
        let bytes = unsafe {
            <&[u8]>::from_polymorphic_datum(datum, is_null, typoid)
        }?;

        Some(Self(
            CString::new(bytes).expect("pg_cubelet: NUL in a text"),
        ))
    }
}

impl pgrx::IntoDatum for DbText {
    fn into_datum(self) -> Option<pg_sys::Datum> {
        // Laid out as `text`.
        self.0.as_bytes().into_datum()
    }

    fn type_oid() -> pg_sys::Oid {
        pg_sys::TEXTOID
    }
}

/// `text` as the database can hold it: UTF-8 bytes in another
/// encoding are other characters or none, and pgrx raises on reading
/// them back, so there each that is not ASCII is a `?`.
pub(crate) fn storable(text: &str) -> std::borrow::Cow<'_, str> {
    use pg_sys::pg_enc::{PG_SQL_ASCII, PG_UTF8};

    // SAFETY: reads a backend global.
    let encoding = unsafe { pg_sys::GetDatabaseEncoding() };
    if text.is_ascii()
        || [PG_UTF8, PG_SQL_ASCII].contains(&(encoding as _))
    {
        return text.into();
    }

    text.replace(|c: char| !c.is_ascii(), "?").into()
}

/// The name of schema `namespace`, `None` if none.
pub(crate) fn schema_name(namespace: pg_sys::Oid) -> Option<String> {
    // SAFETY: a syscache lookup by OID returning a palloc'd copy or
    // null.
    unsafe { take_cstring(pg_sys::get_namespace_name(namespace)) }
}

/// Registers `cubelet.auto_rebuild_at`, `Suset` like the worker's
/// other settings (`crate::gucs`), with a check of
/// its value: Postgres refuses one that is no list of sizes (22023),
/// in a configuration file too.
pub(crate) fn define_rebuild_sizes_guc(
    name: &'static CStr,
    short: &'static CStr,
    long: &'static CStr,
    setting: &'static GucSetting<Option<CString>>,
) {
    // SAFETY: the hook is of the type Postgres calls.
    unsafe {
        GucRegistry::define_string_guc_with_hooks(
            name,
            short,
            long,
            setting,
            GucContext::Suset,
            GucFlags::default(),
            Some(check_rebuild_sizes),
            None,
            None,
        )
    }
}

/// The check hook of [`define_rebuild_sizes_guc`].
///
/// # Safety
/// Called by Postgres: `newval` points at the new value, null or
/// NUL-terminated.
#[pgrx::pg_guard]
unsafe extern "C-unwind" fn check_rebuild_sizes(
    newval: *mut *mut std::ffi::c_char,
    _extra: *mut *mut std::ffi::c_void,
    _source: pg_sys::GucSource::Type,
) -> bool {
    // SAFETY: the caller's.
    let list = unsafe {
        let list = *newval;
        if list.is_null() {
            return true;
        }

        CStr::from_ptr(list)
    };
    let valid = list
        .to_str()
        .is_ok_and(|list| RebuildSizes::parse(list).is_some());
    if !valid {
        // SAFETY: a backend global Postgres reads after a refusal,
        // set to a copy in its error context, as GUC_check_errdetail
        // does.
        unsafe {
            pg_sys::GUC_check_errdetail_string =
                pg_sys::MemoryContextStrdup(
                    pg_sys::ErrorContext,
                    c"It takes row counts above 0, separated by \
                      commas, or nothing."
                        .as_ptr(),
                );
        }
    }

    valid
}

/// `relid`'s `(schema, name)`, `None` for a relation dropped
/// meanwhile.
pub(crate) fn relation_name(
    relid: pg_sys::Oid
) -> Option<(String, String)> {
    // SAFETY: syscache lookups by OID returning a palloc'd copy or
    // null.
    let name = unsafe { take_cstring(pg_sys::get_rel_name(relid)) }?;
    // SAFETY: a syscache lookup by OID.
    let namespace = unsafe { pg_sys::get_rel_namespace(relid) };

    Some((schema_name(namespace)?, name))
}

/// The schema extension `name` is installed in, `None` if it is not
/// installed (or the name holds a NUL).
pub(crate) fn extension_schema(name: &str) -> Option<pg_sys::Oid> {
    let name = CString::new(name).ok()?;
    // SAFETY: a NUL-terminated name; `missing_ok`.
    let extension =
        unsafe { pg_sys::get_extension_oid(name.as_ptr(), true) };
    if extension == pg_sys::InvalidOid {
        return None;
    }
    // SAFETY: a catalog lookup by OID.
    let schema = unsafe { pg_sys::get_extension_schema(extension) };

    (schema != pg_sys::InvalidOid).then_some(schema)
}

/// Keeps extension `name` from being dropped until the transaction
/// ends, waiting for a `DROP EXTENSION` under way. `false` if it is
/// not installed. What is looked up after this is the extension's as
/// it now is.
pub(crate) fn lock_extension(name: &CStr) -> bool {
    // SAFETY: a NUL-terminated name; `missing_ok`.
    let find =
        || unsafe { pg_sys::get_extension_oid(name.as_ptr(), true) };
    let extension = find();
    if extension == pg_sys::InvalidOid {
        return false;
    }
    // SAFETY: a lock-manager call by OID, which `DROP EXTENSION`
    // takes exclusively.
    unsafe {
        pg_sys::LockDatabaseObject(
            pg_sys::ExtensionRelationId,
            extension,
            0,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        );
    }

    // Dropped while this waited?
    find() == extension
}

/// Whether the calling role may `SELECT` from `relid`, `None` for a
/// relation dropped meanwhile.
pub(crate) fn can_select(relid: pg_sys::Oid) -> Option<bool> {
    let mut is_missing = false;
    // SAFETY: an ACL check by OID; `is_missing` makes a missing
    // relation a result, not an error.
    let result = unsafe {
        pg_sys::pg_class_aclcheck_ext(
            relid,
            pg_sys::GetUserId(),
            pg_sys::ACL_SELECT as pg_sys::AclMode,
            &mut is_missing,
        )
    };

    (!is_missing).then_some(result == pg_sys::AclResult::ACLCHECK_OK)
}

/// The `relkind` of `relid` (`'\0'` if none).
pub(crate) fn relation_kind(relid: pg_sys::Oid) -> char {
    // SAFETY: a syscache lookup by OID.
    let kind = unsafe { pg_sys::get_rel_relkind(relid) };

    char_byte(kind).into()
}

/// Takes `lock` on `relid` if it is free now (to the end of the
/// transaction).
pub(crate) fn try_lock_relation(
    relid: pg_sys::Oid,
    lock: pg_sys::LOCKMODE,
) -> bool {
    // SAFETY: a lock-manager call by OID.
    unsafe { pg_sys::ConditionalLockRelationOid(relid, lock) }
}

/// Gives back `lock` on `relid`, which [`try_lock_relation`] took.
pub(crate) fn unlock_relation(
    relid: pg_sys::Oid,
    lock: pg_sys::LOCKMODE,
) {
    // SAFETY: a lock-manager call by OID.
    unsafe { pg_sys::UnlockRelationOid(relid, lock) }
}

/// Takes `lock` on `relid`, waiting for it (to the end of the
/// transaction).
pub(crate) fn lock_relation(
    relid: pg_sys::Oid,
    lock: pg_sys::LOCKMODE,
) {
    // SAFETY: a lock-manager call by OID.
    unsafe { pg_sys::LockRelationOid(relid, lock) }
}

/// Takes `index_lock` on `index` and `table_lock` on its `table` to
/// the end of the transaction, and keeps its schema from a rename:
/// by oid, so its name, checked after this, stays. Waits for the
/// table, then the index, as a REINDEX does, and takes no snapshot
/// before that: a concurrent build would wait for it in turn.
/// `false` if the index is gone or its schema is being renamed.
pub(crate) fn lock_index_name(
    (index, index_lock): (pg_sys::Oid, pg_sys::LOCKMODE),
    (table, table_lock): (pg_sys::Oid, pg_sys::LOCKMODE),
) -> bool {
    // SAFETY: lock-manager calls and a syscache lookup by OID. A
    // rename takes a lock on the schema that conflicts with any.
    unsafe {
        pg_sys::LockRelationOid(table, table_lock);
        pg_sys::LockRelationOid(index, index_lock);
        let schema = pg_sys::get_rel_namespace(index);

        schema != pg_sys::InvalidOid
            && pg_sys::ConditionalLockDatabaseObject(
                pg_sys::NamespaceRelationId,
                schema,
                0,
                pg_sys::AccessShareLock as pg_sys::LOCKMODE,
            )
    }
}

/// The last field of the tag of a lock only this library takes: SQL's
/// advisory locks have 1 or 2 there. `pg_locks.objsubid` shows it.
pub(crate) const PRIVATE_LOCK: i16 = 3;

const PRIVATE_LOCK_MODE: pg_sys::LOCKMODE =
    pg_sys::ExclusiveLock as pg_sys::LOCKMODE;

fn private_lock_tag(
    database: pg_sys::Oid,
    key: i32,
) -> pg_sys::LOCKTAG {
    pg_sys::LOCKTAG {
        locktag_field1: database.to_u32(),
        locktag_field2: key.cast_unsigned(),
        locktag_field3: 0,
        locktag_field4: PRIVATE_LOCK.cast_unsigned(),
        locktag_type: pg_sys::LockTagType::LOCKTAG_ADVISORY as u8,
        locktag_lockmethodid: pg_sys::USER_LOCKMETHOD as u8,
    }
}

/// Takes the private lock `key` of this process's database (0 with
/// none) for the session, if it is free: `false` if a backend has
/// it, this one too.
pub(crate) fn try_private_lock(key: i32) -> bool {
    use pg_sys::LockAcquireResult::{
        LOCKACQUIRE_ALREADY_HELD, LOCKACQUIRE_OK,
    };

    let tag = private_lock_tag(current_database(), key);
    // SAFETY: a lock-manager call with a whole tag, without waiting.
    match unsafe {
        pg_sys::LockAcquire(&tag, PRIVATE_LOCK_MODE, true, true)
    } {
        LOCKACQUIRE_OK => true,
        LOCKACQUIRE_ALREADY_HELD => {
            // Gives back what the call just added.
            release_private_lock(key);

            false
        }
        _ => false,
    }
}

/// Releases [`try_private_lock`]'s lock `key`.
pub(crate) fn release_private_lock(key: i32) {
    let tag = private_lock_tag(current_database(), key);
    // SAFETY: a lock-manager call with a whole tag; of a lock that
    // is not held it only warns.
    unsafe { pg_sys::LockRelease(&tag, PRIVATE_LOCK_MODE, true) };
}

/// Whether a backend has the private lock `key` of `database` (0 for
/// a process with none). From what `pg_locks` shows, without SQL, as
/// the launcher has no database to run it in.
pub(crate) fn private_lock_held(
    database: pg_sys::Oid,
    key: i32,
) -> bool {
    let want = private_lock_tag(database, key);
    let fields = |tag: &pg_sys::LOCKTAG| {
        (
            tag.locktag_field1,
            tag.locktag_field2,
            tag.locktag_field3,
            tag.locktag_field4,
            tag.locktag_type,
            tag.locktag_lockmethodid,
        )
    };

    // SAFETY: a palloc'd copy of the lock table, `nelements` long
    // and never null, freed once read.
    unsafe {
        let data = pg_sys::GetLockStatusData();
        let locks = std::slice::from_raw_parts(
            (*data).locks,
            (*data).nelements as usize,
        );
        let is_held = locks.iter().any(|lock| {
            lock.holdMask != 0
                && fields(&lock.locktag) == fields(&want)
        });
        pg_sys::pfree((*data).locks.cast());
        pg_sys::pfree(data.cast());

        is_held
    }
}

/// A row of `pg_database`.
pub(crate) struct Database {
    pub(crate) oid: pg_sys::Oid,
    /// In whatever encoding it was created in.
    pub(crate) name: CString,
    /// `datallowconn`, and not one an interrupted `DROP DATABASE`
    /// left invalid, which refuses every connection too.
    pub(crate) allows_connections: bool,
    pub(crate) is_template: bool,
}

/// The cluster's databases, read without SQL, as a process with no
/// database has none. Call it in a transaction.
pub(crate) fn databases() -> Vec<Database> {
    let lock = pg_sys::AccessShareLock as pg_sys::LOCKMODE;
    let mut found = Vec::new();
    // SAFETY: a scan of a shared catalog, whose tuples are
    // `pg_database` rows, valid until the next one is fetched.
    unsafe {
        let rel =
            pg_sys::table_open(pg_sys::DatabaseRelationId, lock);
        let scan = pg_sys::table_beginscan_catalog(
            rel,
            0,
            std::ptr::null_mut(),
        );
        loop {
            let tuple = pg_sys::heap_getnext(
                scan,
                pg_sys::ScanDirection::ForwardScanDirection,
            );
            if tuple.is_null() {
                break;
            }
            let form = &*pg_sys::GETSTRUCT!(tuple)
                .get()
                .cast::<pg_sys::FormData_pg_database>();
            found.push(Database {
                oid: form.oid,
                name: CStr::from_ptr(form.datname.data.as_ptr())
                    .to_owned(),
                allows_connections: form.datallowconn
                    && form.datconnlimit
                        != pg_sys::DATCONNLIMIT_INVALID_DB,
                is_template: form.datistemplate,
            });
        }
        pg_sys::table_endscan(scan);
        pg_sys::table_close(rel, lock);
    }

    found
}

/// Ends this process with exit status `code`, as Postgres's own
/// processes end; does not return.
pub(crate) fn exit_process(code: i32) {
    // SAFETY: runs the exit callbacks, then `exit`.
    unsafe { pg_sys::proc_exit(code) }
}

/// Rereads the configuration files, as on SIGHUP.
pub(crate) fn reload_config() {
    // SAFETY: takes no pointers; a process's main loop runs it.
    unsafe {
        pg_sys::ProcessConfigFile(pg_sys::GucContext::PGC_SIGHUP)
    }
}

/// `role`'s name, `None` for a role dropped meanwhile.
pub(crate) fn role_name(role: pg_sys::Oid) -> Option<String> {
    // SAFETY: a syscache lookup with `noerr`, returning a palloc'd
    // copy or null.
    unsafe { take_cstring(pg_sys::GetUserNameFromId(role, true)) }
}

/// `vacuum_delay_point()`: sleeps when `vacuum_cost_delay` is set and
/// the cost of the pages read and dirtied so far reaches
/// `vacuum_cost_limit` (a no-op outside VACUUM).
pub(crate) fn vacuum_delay() {
    // SAFETY: checks backend globals; may sleep or raise on cancel.
    unsafe {
        pg_sys::vacuum_delay_point(false);
    }
}

/// Sleeps for `time`, or until the backend's latch is set. Takes no
/// cancel itself: check for one after.
pub(crate) fn nap(time: std::time::Duration) {
    let events = pg_sys::WL_LATCH_SET
        | pg_sys::WL_TIMEOUT
        | pg_sys::WL_EXIT_ON_PM_DEATH;
    // SAFETY: the backend's own latch.
    unsafe {
        pg_sys::WaitLatch(
            pg_sys::MyLatch,
            events as i32,
            time.as_millis() as std::ffi::c_long,
            pg_sys::PG_WAIT_EXTENSION,
        );
        pg_sys::ResetLatch(pg_sys::MyLatch);
    }
}

/// Reserves the `cubelet.` GUC prefix: `SET cubelet.<typo>` raises
/// instead of creating a placeholder.
pub(crate) fn reserve_guc_prefix() {
    // SAFETY: a static NUL-terminated prefix.
    unsafe { pg_sys::MarkGUCPrefixReserved(c"cubelet".as_ptr()) }
}

/// Whether `shared_preload_libraries` is being loaded.
pub(crate) fn preloading() -> bool {
    // SAFETY: reads a backend global.
    unsafe { pg_sys::process_shared_preload_libraries_in_progress }
}

/// Whether pg_upgrade started this server (`-b`).
pub(crate) fn binary_upgrade() -> bool {
    // SAFETY: reads a backend global, set as the command line is
    // parsed, before any library loads.
    unsafe { pg_sys::IsBinaryUpgrade }
}

/// Makes this transaction's earlier commands visible to later ones.
#[cfg(feature = "pg_test")]
pub(crate) fn command_counter_increment() {
    // SAFETY: what each statement boundary runs.
    unsafe { pg_sys::CommandCounterIncrement() }
}

/// `format(template, VARIADIC args)` by read-only SPI: pgrx's
/// `Spi::get_one_with_args` takes an XID, which a scan's HINT on a
/// hot standby cannot, and runs writable once the transaction has
/// one. Pushes a snapshot if none is active. `None` outside a
/// transaction or for no row.
pub(crate) fn format_text(
    template: &'static str,
    args: Vec<String>,
) -> Option<String> {
    use pgrx::IntoDatum;

    let (Some(template), Some(args)) =
        (template.into_datum(), args.into_datum())
    else {
        return None;
    };
    let mut types = [pg_sys::TEXTOID, pg_sys::TEXTARRAYOID];
    let values = [template, args];
    // SAFETY: SPI in a transaction (checked), connected and
    // finished here; the datums are of the types given; the snapshot
    // pushed is popped before the finish; the result is copied out
    // of SPI's memory before `SPI_finish` frees it. An ERROR in
    // between unwinds, and the (sub)transaction's abort ends the
    // connection and the snapshot.
    unsafe {
        if !pg_sys::IsTransactionState() {
            return None;
        }
        pg_sys::SPI_connect();
        let pushed = !pg_sys::ActiveSnapshotSet();
        if pushed {
            pg_sys::PushActiveSnapshot(
                pg_sys::GetTransactionSnapshot(),
            );
        }
        let rc = pg_sys::SPI_execute_with_args(
            c"SELECT pg_catalog.format($1, VARIADIC $2)".as_ptr(),
            2,
            types.as_mut_ptr(),
            values.as_ptr(),
            std::ptr::null(),
            true,
            1,
        );
        let table = pg_sys::SPI_tuptable;
        let text = (rc == pg_sys::SPI_OK_SELECT as i32
            && pg_sys::SPI_processed == 1
            && !table.is_null())
        .then(|| {
            let value = pg_sys::SPI_getvalue(
                *(*table).vals,
                (*table).tupdesc,
                1,
            );
            (!value.is_null()).then(|| {
                CStr::from_ptr(value).to_string_lossy().into_owned()
            })
        })
        .flatten();
        if pushed {
            pg_sys::PopActiveSnapshot();
        }
        pg_sys::SPI_finish();

        text
    }
}

/// The names `pg_catalog.parse_ident(text, strict => true)` reads
/// from `text`, in the database's encoding: quoted, or bare and
/// folded to lower case, as in SQL. Raises 22023 if `text` is not a
/// dotted name.
pub(crate) fn parse_ident(text: &str) -> Vec<Vec<u8>> {
    use pgrx::IntoDatum;

    // SAFETY: `parse_ident` takes a non-null `text` and `bool` and
    // returns a `text[]` it built; the names are copied out while
    // the array is alive.
    let names = unsafe {
        pgrx::direct_function_call::<pgrx::Array<&[u8]>>(
            pg_sys::parse_ident,
            &[text.into_datum(), true.into_datum()],
        )
    };
    let Some(names) = names else {
        return Vec::new();
    };

    names.iter().flatten().map(<[u8]>::to_vec).collect()
}
