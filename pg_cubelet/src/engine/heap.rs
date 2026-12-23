//! Safe access to the indexed table's rows: fetches by TID (the
//! rescore), a sequential scan (a flat index's exact scan) and the
//! build's scan ([`build_scan`]). A
//! [`Heap`] is made `unsafe`ly where Postgres hands over the scan;
//! [`Fetch`] and [`SeqScan`] end their scan and drop their slot on
//! drop, but for unwinding from an error, when the transaction abort
//! does.
//!
//! The column readers take attribute numbers from the metapage, which
//! the build checked against the table: the vector column is a
//! pgvector `vector` or `halfvec` (the index's own column type,
//! [`crate::vector::indexes_halfvec`]), the filter column of its
//! [`FilterKind`]. A column's type cannot change under an index
//! without rebuilding it.

use std::{marker::PhantomData, ops::ControlFlow};
#[cfg(feature = "pg_test")]
use std::sync::atomic::{AtomicU64, Ordering};

use pgrx::pg_sys;

use super::buffer::{OpenIndex, corrupt};
use super::filter::FilterKind;
use super::metric::{Metric, exact_key, exact_key_fp16s};
use crate::{
    errors::AS_ITS_OWNER, opclass::VectorType, spi::format_sql,
    vector::Components,
};

/// The indexed table, the index's OID and the scan's snapshot, for
/// `'scan`.
#[derive(Clone, Copy)]
pub(crate) struct Heap<'scan> {
    rel: pg_sys::Relation,
    index: pg_sys::Oid,
    snapshot: pg_sys::Snapshot,
    _scan: PhantomData<&'scan pg_sys::RelationData>,
}

const ACCESS_SHARE: pg_sys::LOCKMODE =
    pg_sys::AccessShareLock as pg_sys::LOCKMODE;

/// The table of a `cubelet` index, opened under `AccessShareLock` to
/// be read by the active snapshot; closed, the lock released, on
/// drop.
pub(crate) struct OpenTable {
    rel: pg_sys::Relation,
    index: pg_sys::Oid,
}

impl OpenTable {
    /// Opens the table of index `index`, or `None`: while another's
    /// lock on it would make this wait, or if either is gone. DDL
    /// locks the table before the index.
    pub(crate) fn of_index_if_free(
        index: pg_sys::Oid
    ) -> Option<Self> {
        let table = crate::pg::find_index_table(index)?;
        if !crate::pg::try_lock_relation(table, ACCESS_SHARE) {
            return None;
        }
        // SAFETY: `try_table_open` takes any OID; the lock is taken,
        // and `drop` releases it.
        let rel = unsafe {
            pg_sys::try_table_open(
                table,
                pg_sys::NoLock as pg_sys::LOCKMODE,
            )
        };

        (!rel.is_null()).then_some(OpenTable { rel, index })
    }

    pub(crate) fn owner(&self) -> pg_sys::Oid {
        // SAFETY: an open relation's `rd_rel`.
        unsafe { (*(*self.rel).rd_rel).relowner }
    }

    pub(crate) fn heap(&self) -> Heap<'_> {
        // SAFETY: the index's table, open and locked while `self` is
        // borrowed; the active snapshot is the statement's, which
        // outlives the borrow.
        unsafe {
            Heap::from_raw(
                self.rel,
                self.index,
                pg_sys::GetActiveSnapshot(),
            )
        }
    }
}

impl Drop for OpenTable {
    fn drop(&mut self) {
        if std::thread::panicking() {
            // The abort closes it.
            return;
        }

        // SAFETY: opened by `of_index_if_free`.
        unsafe { pg_sys::table_close(self.rel, ACCESS_SHARE) }
    }
}

/// Hands `each` the vectors in column `attnum` of the rows of `table`
/// the active snapshot sees, NULLs left out, until it breaks. A plain
/// scan: no planner and no function but pgvector's own type `ty`, a
/// `vector` or `halfvec`. False, and nothing read, unless `table` is
/// a table or materialized view and its column is of `ty` or a domain
/// over it: checked here, under a lock of the scan's own, as the
/// bytes are parsed by it. Panics without an active snapshot.
pub(crate) fn scan_vectors(
    table: pg_sys::Oid,
    attnum: i16,
    ty: pg_sys::Oid,
    mut each: impl FnMut(
        Result<Components<'_>, crate::vector::Malformed>,
    ) -> ControlFlow<()>,
) -> bool {
    let Some(vector_type) = VectorType::of_column(ty) else {
        return false;
    };
    // `of_column` goes by the name: what is parsed is a varlena.
    // SAFETY: a syscache lookup by OID.
    if unsafe { pg_sys::get_typlen(ty) } != -1 {
        return false;
    }
    let half = vector_type == VectorType::Halfvec;
    // SAFETY: reads backend state.
    assert!(unsafe { pg_sys::ActiveSnapshotSet() }); // internal
    // SAFETY: `try_table_open` takes any OID.
    let rel = unsafe { pg_sys::try_table_open(table, ACCESS_SHARE) };
    if rel.is_null() {
        return false;
    }
    // SAFETY: an open relation's `rd_rel`.
    let kind =
        unsafe { crate::pg::char_byte((*(*rel).rd_rel).relkind) };
    let column = crate::pg::column_type(table, attnum);
    // A dropped column has no type.
    let scannable = matches!(kind, b'r' | b'm')
        && column != pg_sys::InvalidOid
        && crate::pg::base_type(column) == ty;
    if scannable {
        // SAFETY: a relation with a table's storage, open and locked,
        // and its column's type, checked above under that lock; the
        // scan and the slot are ended below, or by the abort after an
        // ERROR.
        unsafe {
            let scan = pg_sys::table_beginscan(
                rel,
                pg_sys::GetActiveSnapshot(),
                0,
                std::ptr::null_mut(),
                pg_sys::ScanOptions::SO_NONE,
            );
            let slot =
                pg_sys::table_slot_create(rel, std::ptr::null_mut());
            while pg_sys::table_scan_getnextslot(
                scan,
                pg_sys::ScanDirection::ForwardScanDirection,
                slot,
            ) {
                pgrx::check_for_interrupts();
                let mut null = true;
                let datum = pg_sys::slot_getattr(
                    slot,
                    attnum as i32,
                    &mut null,
                );
                if null {
                    continue;
                }
                // `Err` before `each` has run, so it runs once.
                let flow = match crate::vector::with_components(
                    datum,
                    half,
                    |v| each(Ok(v)),
                ) {
                    Ok(flow) => flow,
                    Err(malformed) => each(Err(malformed)),
                };
                if flow.is_break() {
                    break;
                }
            }
            pg_sys::ExecDropSingleTupleTableSlot(slot);
            pg_sys::table_endscan(scan);
        }
    }
    // SAFETY: opened above.
    unsafe { pg_sys::table_close(rel, ACCESS_SHARE) };

    scannable
}

impl<'scan> Heap<'scan> {
    /// # Safety
    /// `rel` is the open, locked table `cubelet` index `index` is
    /// on, and `snapshot` a registered or static snapshot, both for
    /// `'scan`.
    pub(crate) unsafe fn from_raw(
        rel: pg_sys::Relation,
        index: pg_sys::Oid,
        snapshot: pg_sys::Snapshot,
    ) -> Self {
        Heap {
            rel,
            index,
            snapshot,
            _scan: PhantomData,
        }
    }

    /// Whether no snapshot that can still read the table is older
    /// than the full transaction id `fxid`
    /// (`GlobalVisCheckRemovableFullXid`): pages a split retired at
    /// `fxid` are no longer read by any scan (`engine::split`).
    pub(crate) fn xid_removable(
        self,
        fxid: u64,
    ) -> bool {
        // SAFETY: an open relation (`from_raw`).
        unsafe {
            pg_sys::GlobalVisCheckRemovableFullXid(
                self.rel,
                pg_sys::FullTransactionId { value: fxid },
            )
        }
    }

    /// `tid` as a list page holds it, for a fetch: XX002 unless it
    /// can name a row. Postgres does not check: a fetch that has read
    /// no page yet takes `InvalidBlockNumber` for the page it is on
    /// and locks a buffer it does not have. Any other block past the
    /// table's end is its own error.
    fn checked(
        self,
        tid: pg_sys::ItemPointerData,
    ) -> pg_sys::ItemPointerData {
        let (block, offset) =
            pgrx::itemptr::item_pointer_get_both(tid);
        if block != pg_sys::InvalidBlockNumber && offset != 0 {
            return tid;
        }
        let lock = pg_sys::NoLock as pg_sys::LOCKMODE;
        let Some(open) = OpenIndex::open(self.index, lock) else {
            // internal: the table's lock keeps it (`from_raw`).
            pgrx::error!("pg_cubelet: the scan's index is gone")
        };

        corrupt!(
            open.index(),
            "pg_cubelet: corrupt list page — a record names heap \
             tuple ({block},{offset})"
        )
    }

    /// The table's schema-qualified, quoted name, for a message.
    pub(crate) fn qualified_name(self) -> String {
        // SAFETY: an open relation (`from_raw`).
        let rel = unsafe { pgrx::PgRelation::from_pg(self.rel) };

        format_sql("%I.%I", &[&rel.namespace(), &rel.name()])
    }

    /// A fetch of rows by TID.
    pub(crate) fn fetch(self) -> Fetch<'scan> {
        // SAFETY: an open table (`from_raw`); `Fetch` ends both.
        unsafe {
            // `SO_NONE`: no extra scan options.
            let fetch = pg_sys::table_index_fetch_begin(
                self.rel,
                pg_sys::ScanOptions::SO_NONE,
            );
            Fetch {
                heap: self,
                half: crate::vector::indexes_halfvec(self.index),
                fetch,
                slot: pg_sys::table_slot_create(
                    self.rel,
                    std::ptr::null_mut(),
                ),
                _local: PhantomData,
            }
        }
    }

    /// A sequential scan of the table's visible rows, reading the
    /// vector column (`vector_attnum`) and the filter column, if any.
    pub(crate) fn seq_scan(
        self,
        vector_attnum: i16,
        filter: Option<(i16, FilterKind)>,
    ) -> SeqScan<'scan> {
        // SAFETY: an open table and a registered or static snapshot
        // (`from_raw`); `SeqScan` ends both.
        unsafe {
            let scan = pg_sys::table_beginscan(
                self.rel,
                self.snapshot,
                0,
                std::ptr::null_mut(),
                pg_sys::ScanOptions::SO_NONE,
            );
            SeqScan {
                scan,
                table: (*self.rel).rd_id,
                half: crate::vector::indexes_halfvec(self.index),
                vector_attnum,
                filter,
                slot: pg_sys::table_slot_create(
                    self.rel,
                    std::ptr::null_mut(),
                ),
                _heap: PhantomData,
            }
        }
    }
}

/// Test-only: the rows whose key [`key_of`] read from their FP16s
/// in place, in this backend. The copy gives the same bits, so no
/// answer tells the two apart.
#[cfg(feature = "pg_test")]
pub(crate) static TEST_FP16S_READ: AtomicU64 = AtomicU64::new(0);

/// The exact key ([`exact_key`]) of `query` and a row's vector,
/// `components`. A `halfvec`'s FP16s are read where they lie if the
/// distance kernel can ([`exact_key_fp16s`]); otherwise (a `vector`,
/// or no such kernel) the row is copied into `scratch`, of `query`'s
/// length, first: the same bits either way. `Err` is the row's
/// dimension where it is not `query`'s: the kernels' length asserts
/// are debug-only.
fn key_of(
    components: &Components<'_>,
    metric: Metric,
    query: &[f32],
    scratch: &mut [f32],
) -> Result<f32, usize> {
    debug_assert_eq!(query.len(), scratch.len());
    if components.dim() != query.len() {
        return Err(components.dim());
    }
    let in_place = components
        .fp16s()
        .and_then(|fp16s| exact_key_fp16s(metric, query, fp16s));
    #[cfg(feature = "pg_test")]
    TEST_FP16S_READ
        .fetch_add(u64::from(in_place.is_some()), Ordering::Relaxed);

    Ok(in_place.unwrap_or_else(|| {
        components.copy_to(scratch);
        exact_key(metric, query, scratch)
    }))
}

/// The message for a malformed vector in `row`.
fn malformed_vector(
    row: &str,
    malformed: &crate::vector::Malformed,
) -> String {
    format!(
        "pg_cubelet: {}",
        malformed.message(&format!("the vector at {row}"))
    )
}

/// The message for a vector of `dim` components in `row`, under an
/// index of `index_dim`.
fn another_dimension(
    row: &str,
    dim: usize,
    index_dim: usize,
) -> String {
    format!(
        "pg_cubelet: {row} has vector dimension {dim}, the index \
         {index_dim}"
    )
}

/// What [`Fetch::split_read`] found.
pub(crate) enum SplitRead {
    Vector(Vec<f32>),
    /// No version with a vector is left: the record is dead to
    /// everyone.
    Gone,
}

/// Rows of a [`Heap`] by TID: an index fetch and its slot.
pub(crate) struct Fetch<'scan> {
    heap: Heap<'scan>,
    /// The vector column is a `halfvec`.
    half: bool,
    fetch: *mut pg_sys::IndexFetchTableData,
    slot: *mut pg_sys::TupleTableSlot,
    _local: PhantomData<*const ()>,
}

impl Fetch<'_> {
    /// The exact key ([`key_of`]) of `query` and the vector column
    /// (`attnum`) of the row at `tid`, its version visible to the
    /// snapshot: `None` if no version is visible or the vector is
    /// NULL. Allocates nothing that outlives the call: `scratch` is
    /// the caller's, and a detoasted copy is freed at once (the
    /// rescore fetches a pool of rows per batch). A vector of
    /// another dimension than `query` is 22000 naming the row.
    pub(crate) fn exact_key(
        &mut self,
        tid: pg_sys::ItemPointerData,
        attnum: i16,
        metric: Metric,
        query: &[f32],
        scratch: &mut [f32],
    ) -> Option<f32> {
        let mut found_tid = self.heap.checked(tid);
        // SAFETY: a live fetch and slot (`Heap::fetch`), the scan's
        // snapshot, a TID of a valid block (`Heap::checked`); the
        // datum is a `vector` (module docs), detoasted before its
        // header is read.
        let key = unsafe {
            let (mut call_again, mut all_dead) = (false, false);
            if !pg_sys::table_index_fetch_tuple(
                self.fetch,
                &mut found_tid,
                self.heap.snapshot,
                self.slot,
                &mut call_again,
                &mut all_dead,
            ) {
                return None;
            }
            let mut isnull = false;
            let datum = pg_sys::slot_getattr(
                self.slot,
                attnum as i32,
                &mut isnull,
            );
            if isnull {
                return None;
            }
            crate::vector::with_components(
                datum,
                self.half,
                |components| {
                    key_of(&components, metric, query, scratch)
                        .unwrap_or_else(|dim| {
                            self.bad_row(found_tid, |row| {
                                another_dimension(
                                    row,
                                    dim,
                                    query.len(),
                                )
                            })
                        })
                },
            )
            .unwrap_or_else(|malformed| {
                self.bad_row(found_tid, |row| {
                    malformed_vector(row, &malformed)
                })
            })
        };

        Some(key)
    }

    /// The vector (`attnum`) of the row at `tid`, its version visible
    /// to the snapshot: `None` as [`exact_key`](Self::exact_key).
    pub(crate) fn visible(
        &mut self,
        tid: pg_sys::ItemPointerData,
        attnum: i16,
        dim: usize,
    ) -> Option<Vec<f32>> {
        let mut found = self.heap.checked(tid);
        let snapshot = self.heap.snapshot;
        if !self.version(&mut found, snapshot, &mut false) {
            return None;
        }

        match self.split_vector(found, attnum, dim) {
            SplitRead::Vector(vector) => Some(vector),
            SplitRead::Gone => None,
        }
    }

    /// The vector (`attnum`) a split (`engine::split`) encodes anew
    /// for the record of `tid`: of the version live now, else (an
    /// insert in progress, a row deleted since a snapshot still open)
    /// of the newest version of its HOT chain that has one. Not just
    /// any version: where the chain is older than the index
    /// (`indcheckxmin`), an old one can hold another vector or NULL.
    /// Not by an MVCC snapshot: a parallel VACUUM may take none. A
    /// deleted version's out-of-line value may be gone already
    /// (VACUUM of the TOAST table): an error (XX001). A malformed
    /// vector, or one of another dimension than `dim`, is 22000
    /// naming the row.
    pub(crate) fn split_read(
        &mut self,
        tid: pg_sys::ItemPointerData,
        attnum: i16,
        dim: usize,
    ) -> SplitRead {
        let live = &raw mut pg_sys::SnapshotSelfData;
        let any = &raw mut pg_sys::SnapshotAnyData;
        let tid = self.heap.checked(tid);
        let (mut again, mut found) = (false, tid);
        if self.version(&mut found, live, &mut again)
            && self.column(attnum).is_some()
        {
            return self.split_vector(found, attnum, dim);
        }
        let (mut again, mut at, mut newest) = (false, tid, None);
        while self.version(&mut at, any, &mut again) {
            if self.column(attnum).is_some() {
                newest = Some(at);
            }
        }
        let Some(mut found) = newest else {
            return SplitRead::Gone;
        };
        // SAFETY: the open table, a static snapshot and a live slot.
        let still = unsafe {
            pg_sys::table_tuple_fetch_row_version(
                self.heap.rel,
                &mut found,
                any,
                self.slot,
            )
        };
        if !still {
            // Pruned since: dead to everyone.
            return SplitRead::Gone;
        }

        self.split_vector(found, attnum, dim)
    }

    /// Puts the next version of the HOT chain at `tid`, a
    /// [`Heap::checked`] one, that `snapshot` sees in the slot, `tid`
    /// its place.
    /// `again` is false for the first and Postgres's to keep between
    /// calls. (An MVCC snapshot starts over each time: call once.)
    fn version(
        &mut self,
        tid: &mut pg_sys::ItemPointerData,
        snapshot: pg_sys::Snapshot,
        again: &mut bool,
    ) -> bool {
        // SAFETY: a live fetch and slot (`Heap::fetch`), the heap's
        // or a static snapshot and a TID of a valid block (above).
        unsafe {
            pg_sys::table_index_fetch_tuple(
                self.fetch,
                tid,
                snapshot,
                self.slot,
                again,
                std::ptr::null_mut(),
            )
        }
    }

    /// The slot's column `attnum`, `None` if NULL.
    fn column(
        &mut self,
        attnum: i16,
    ) -> Option<pg_sys::Datum> {
        let mut isnull = false;
        // SAFETY: the slot holds a row; `attnum` is a column of the
        // index's (`metapage::read` checks it).
        let datum = unsafe {
            pg_sys::slot_getattr(
                self.slot,
                attnum as i32,
                &mut isnull,
            )
        };

        (!isnull).then_some(datum)
    }

    /// The slot's vector, the row at `found`.
    fn split_vector(
        &mut self,
        found: pg_sys::ItemPointerData,
        attnum: i16,
        dim: usize,
    ) -> SplitRead {
        let Some(datum) = self.column(attnum) else {
            return SplitRead::Gone;
        };
        // SAFETY: a `vector` datum (module docs) of the slot's row,
        // detoasted before its header is read.
        let vector =
            unsafe { crate::vector::parse(datum, self.half) }
                .unwrap_or_else(|malformed| {
                    self.bad_row(found, |row| {
                        malformed_vector(row, &malformed)
                    })
                });
        if vector.len() != dim {
            self.bad_row(found, |row| {
                another_dimension(row, vector.len(), dim)
            })
        }

        SplitRead::Vector(vector)
    }

    /// 22000 for a heap vector no index could hold: a dimension
    /// other than the index's (typmod-enforced) or a malformed value
    /// is corrupt data, not a deleted row. `message` gets the row's
    /// name. The row is at fault, not the index, so the hint names
    /// the row: the version found, not the HOT chain's root, whose
    /// ctid may name no row.
    fn bad_row(
        &self,
        found: pg_sys::ItemPointerData,
        message: impl FnOnce(&str) -> String,
    ) -> ! {
        let table = self.heap.qualified_name();
        let (block, offset) =
            pgrx::itemptr::item_pointer_get_both(found);

        crate::errors::bad_data(message(&format!(
            "heap tuple ({block},{offset}) of {table}"
        )))
        .hint(format!(
            "inspect the row (its ctid as of this statement; an \
             update since moves it). {AS_ITS_OWNER} {}",
            format_sql(
                "SELECT * FROM %s WHERE ctid = %L;",
                &[&table, &format!("({block},{offset})")],
            )
        ))
        .raise()
    }
}

impl Drop for Fetch<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }

        // SAFETY: made by `Heap::fetch`, ended once.
        unsafe {
            pg_sys::ExecDropSingleTupleTableSlot(self.slot);
            pg_sys::table_index_fetch_end(self.fetch);
        }
    }
}

/// A sequential scan of a [`Heap`] and its slot.
pub(crate) struct SeqScan<'scan> {
    scan: pg_sys::TableScanDesc,
    table: pg_sys::Oid,
    half: bool,
    vector_attnum: i16,
    filter: Option<(i16, FilterKind)>,
    slot: *mut pg_sys::TupleTableSlot,
    _heap: PhantomData<Heap<'scan>>,
}

impl SeqScan<'_> {
    /// The next visible row, valid until the next call.
    pub(crate) fn next(&mut self) -> Option<IndexRow<'_>> {
        // SAFETY: a live scan and slot (`Heap::seq_scan`).
        let found = unsafe {
            pg_sys::table_scan_getnextslot(
                self.scan,
                pg_sys::ScanDirection::ForwardScanDirection,
                self.slot,
            )
        };
        if !found {
            return None;
        }
        let mut values = [pg_sys::Datum::null(); 2];
        let mut isnull = [true; 2];
        let columns = [
            Some(self.vector_attnum),
            self.filter.map(|(attnum, _)| attnum),
        ];
        for (at, attnum) in columns.into_iter().enumerate() {
            if let Some(attnum) = attnum {
                // SAFETY: the slot holds a row; Postgres raises for a
                // column it does not have.
                values[at] = unsafe {
                    pg_sys::slot_getattr(
                        self.slot,
                        attnum as i32,
                        &mut isnull[at],
                    )
                };
            }
        }

        // SAFETY: the columns the index was built on (module docs),
        // valid until the next call.
        Some(unsafe {
            IndexRow::from_raw(
                self.table,
                (*self.slot).tts_tid,
                &values,
                &isnull,
                self.filter.map(|(_, kind)| kind),
                self.half,
            )
        })
    }
}

impl Drop for SeqScan<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }

        // SAFETY: made by `Heap::seq_scan`, ended once.
        unsafe {
            pg_sys::ExecDropSingleTupleTableSlot(self.slot);
            pg_sys::table_endscan(self.scan);
        }
    }
}

/// The index's columns of one heap row: the vector, then the
/// filter column if the index has one. The build's scan, a
/// [`SeqScan`] and `aminsert` hand one over; the Datums stay valid
/// for `'a`.
pub(crate) struct IndexRow<'a> {
    table: pg_sys::Oid,
    tid: pg_sys::ItemPointerData,
    values: [pg_sys::Datum; 2],
    isnull: [bool; 2],
    filter: Option<FilterKind>,
    half: bool,
    _row: PhantomData<&'a ()>,
}

impl IndexRow<'_> {
    /// `values` and `isnull` hold the vector column and, with
    /// `filter` (never `Some(FilterKind::None)`), the filter column.
    ///
    /// # Safety
    /// A non-NULL `values[0]` is a `halfvec` Datum for `half`, else a
    /// `vector` one, and a non-NULL `values[1]` one of `filter`'s
    /// type, both valid for `'a`.
    pub(crate) unsafe fn from_raw(
        table: pg_sys::Oid,
        tid: pg_sys::ItemPointerData,
        values: &[pg_sys::Datum],
        isnull: &[bool],
        filter: Option<FilterKind>,
        half: bool,
    ) -> Self {
        let columns = if filter.is_some() {
            2
        } else {
            1
        };
        // internal: every caller sizes the slices by the index's
        // columns, and `aminsert` refuses a metapage that disagrees.
        assert!(
            values.len() >= columns
                && isnull.len() >= columns
                && filter != Some(FilterKind::None),
            "pg_cubelet: an index row of {} columns for {filter:?}",
            values.len().min(isnull.len())
        );
        let mut row = IndexRow {
            table,
            tid,
            values: [pg_sys::Datum::null(); 2],
            isnull: [true; 2],
            filter,
            half,
            _row: PhantomData,
        };
        row.values[..columns].copy_from_slice(&values[..columns]);
        row.isnull[..columns].copy_from_slice(&isnull[..columns]);

        row
    }

    pub(crate) fn tid(&self) -> pg_sys::ItemPointerData {
        self.tid
    }

    /// Whether the vector is not NULL, without reading it.
    pub(crate) fn has_vector(&self) -> bool {
        !self.isnull[0]
    }

    /// The vector, `None` if NULL; a malformed one is 22000 naming
    /// the row ([`malformed_at`]).
    pub(crate) fn vector(&self) -> Option<Vec<f32>> {
        self.vector_or_else(|malformed| {
            malformed_at(self.table, self.tid, malformed)
        })
    }

    /// [`vector`](Self::vector) with the caller's error for a
    /// malformed one.
    pub(crate) fn vector_or_else(
        &self,
        malformed: impl FnOnce(crate::vector::Malformed) -> !,
    ) -> Option<Vec<f32>> {
        (!self.isnull[0]).then(|| {
            // SAFETY: a Datum of the type `half` says (`from_raw`).
            unsafe { crate::vector::parse(self.values[0], self.half) }
                .unwrap_or_else(|m| malformed(m))
        })
    }

    /// The exact key ([`key_of`]) of `query` and the vector, `None`
    /// if NULL. A malformed vector, or one of another dimension
    /// than `query`, is 22000 naming the row.
    pub(crate) fn exact_key(
        &self,
        metric: Metric,
        query: &[f32],
        scratch: &mut [f32],
    ) -> Option<f32> {
        (!self.isnull[0]).then(|| {
            // SAFETY: a Datum of the type `half` says (`from_raw`).
            unsafe {
                crate::vector::with_components(
                    self.values[0],
                    self.half,
                    |components| {
                        key_of(&components, metric, query, scratch)
                            .unwrap_or_else(|dim| {
                                bad_vector_at(
                                    self.table,
                                    self.tid,
                                    |row| {
                                        another_dimension(
                                            row,
                                            dim,
                                            query.len(),
                                        )
                                    },
                                )
                            })
                    },
                )
            }
            .unwrap_or_else(|malformed| {
                malformed_at(self.table, self.tid, malformed)
            })
        })
    }

    /// The filter column as the index stores it, `None` if NULL or
    /// the index has none.
    pub(crate) fn filter_value(&self) -> Option<i64> {
        let kind = self.filter?;

        (!self.isnull[1]).then(|| {
            // SAFETY: a Datum of `kind`'s type (`from_raw`).
            unsafe { kind.datum_to_value(self.values[1]) }
        })
    }
}

/// 22000 for the vector in the row at `tid` of `table`; `message`
/// gets the row's name.
fn bad_vector_at(
    table: pg_sys::Oid,
    tid: pg_sys::ItemPointerData,
    message: impl FnOnce(&str) -> String,
) -> ! {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
    let tid = format!("({block},{offset})");
    let Some((schema, name)) = crate::pg::relation_name(table) else {
        let table = table.to_u32();

        crate::errors::bad_data(message(&format!(
            "heap tuple {tid} of relation {table}"
        )))
        .hint(format!(
            "inspect the row at ctid {tid} of relation {table}, then \
             fix or delete it"
        ))
        .raise()
    };
    let table = format_sql("%I.%I", &[&schema, &name]);

    crate::errors::bad_data(message(&format!(
        "heap tuple {tid} of {table}"
    )))
    .hint(format!(
        "inspect the row, then fix or delete it. {AS_ITS_OWNER} {}",
        format_sql(
            "SELECT * FROM %s WHERE ctid = %L;",
            &[&table, &tid],
        )
    ))
    .raise()
}

/// 22000 for a malformed vector in the row at `tid` of `table`.
pub(crate) fn malformed_at(
    table: pg_sys::Oid,
    tid: pg_sys::ItemPointerData,
    malformed: crate::vector::Malformed,
) -> ! {
    bad_vector_at(table, tid, |row| malformed_vector(row, &malformed))
}

type EachRow<'a> = &'a mut dyn FnMut(IndexRow<'_>, bool);

/// What [`build_scan`] reads.
#[derive(Clone, Copy)]
pub(crate) enum ScanRange {
    /// Every block, in any order (a synchronized scan may start
    /// mid-table), reported to `pg_stat_progress_create_index`.
    Table,
    /// Every block, in block order, reported as `Table` is if
    /// `progress`.
    InOrder { progress: bool },
    /// `count` blocks from `start`, in block order, unreported. A
    /// pass of many such scans counts as one in `seq_scan`
    /// (`pg_stat_all_tables`): its `first`.
    Blocks { start: u32, count: u32, first: bool },
}

/// Runs the build's heap scan (`table_index_build_range_scan`) over
/// `range`, handing `each` every row it indexes and whether that row
/// is alive: a dead one (an older snapshot may still see it, or this
/// transaction deleted it) is indexed too, but no new scan returns
/// it.
///
/// # Safety
/// `heap`, `index` and `info` are what Postgres handed `ambuild`,
/// `filter` the kind of the index's filter column, if any, and
/// `half` whether its vector column is a `halfvec`
/// (`am::build_checks::check`).
pub(crate) unsafe fn build_scan(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    info: *mut pg_sys::IndexInfo,
    filter: Option<FilterKind>,
    half: bool,
    range: ScanRange,
    mut each: impl FnMut(IndexRow<'_>, bool),
) {
    struct State<'a> {
        each: EachRow<'a>,
        table: pg_sys::Oid,
        columns: usize,
        filter: Option<FilterKind>,
        half: bool,
    }

    #[pgrx::pg_guard]
    unsafe extern "C-unwind" fn callback(
        _index: pg_sys::Relation,
        tid: pg_sys::ItemPointer,
        values: *mut pg_sys::Datum,
        isnull: *mut bool,
        tuple_is_alive: bool,
        state: *mut std::ffi::c_void,
    ) {
        // SAFETY: `state` is the `State` below; Postgres passes one
        // value and null flag per index column, of the columns'
        // types.
        unsafe {
            let state = &mut *state.cast::<State<'_>>();
            (state.each)(
                IndexRow::from_raw(
                    state.table,
                    *tid,
                    std::slice::from_raw_parts(values, state.columns),
                    std::slice::from_raw_parts(isnull, state.columns),
                    state.filter,
                    state.half,
                ),
                tuple_is_alive,
            );
        }
    }

    // SAFETY: the caller's; `state` outlives the scan.
    unsafe {
        let mut state = State {
            each: &mut each,
            table: (*heap).rd_id,
            columns: (*info).ii_NumIndexAttrs as usize,
            filter,
            half,
        };
        // `Table` passes what `table_index_build_scan` does; a range
        // needs `allow_sync` off. `anyvisible` is off: a concurrent
        // build asserts it.
        let (sync, progress, start, count) = match range {
            ScanRange::Table => {
                (true, true, 0, pg_sys::InvalidBlockNumber)
            }
            ScanRange::InOrder { progress } => {
                (false, progress, 0, pg_sys::InvalidBlockNumber)
            }
            ScanRange::Blocks { start, count, .. } => {
                (false, false, start, count)
            }
        };
        pg_sys::table_index_build_range_scan(
            heap,
            index,
            info,
            sync,
            false,
            progress,
            start,
            count,
            Some(callback),
            (&mut state as *mut State<'_>).cast::<std::ffi::c_void>(),
            std::ptr::null_mut(),
        );
        if matches!(range, ScanRange::Blocks { first: false, .. }) {
            // Null with `track_counts` off.
            if let Some(stats) = (*heap).pgstat_info.as_mut() {
                stats.counts.numscans -= 1;
            }
        }
    }
}

/// A stored `(block, offset)` as the executor's TID.
pub(crate) fn tid_of(
    (block, offset): (u32, u16)
) -> pg_sys::ItemPointerData {
    // `ItemPointerSet`'s stores.
    pg_sys::ItemPointerData {
        ip_blkid: pg_sys::BlockIdData {
            bi_hi: (block >> 16) as u16,
            bi_lo: block as u16,
        },
        ip_posid: offset,
    }
}
