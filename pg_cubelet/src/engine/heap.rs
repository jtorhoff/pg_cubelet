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
//! pgvector `vector`, the filter column of its [`FilterKind`]. A
//! column's type cannot change under an index without rebuilding it.

use std::marker::PhantomData;

use pgrx::pg_sys;

use super::filter::FilterKind;

/// The indexed table and the scan's snapshot, for `'scan`.
#[derive(Clone, Copy)]
pub(crate) struct Heap<'scan> {
    rel: pg_sys::Relation,
    snapshot: pg_sys::Snapshot,
    _scan: PhantomData<&'scan pg_sys::RelationData>,
}

impl<'scan> Heap<'scan> {
    /// # Safety
    /// `rel` is the open, locked table a `cubelet` index is on, and
    /// `snapshot` a registered snapshot, both for `'scan`.
    pub(crate) unsafe fn from_raw(
        rel: pg_sys::Relation,
        snapshot: pg_sys::Snapshot,
    ) -> Self {
        Heap {
            rel,
            snapshot,
            _scan: PhantomData,
        }
    }

    /// The table's schema-qualified, quoted name, for a message.
    pub(crate) fn qualified_name(self) -> String {
        // SAFETY: an open relation (`from_raw`).
        let rel = unsafe { pgrx::PgRelation::from_pg(self.rel) };
        pgrx::spi::quote_qualified_identifier(
            rel.namespace(),
            rel.name(),
        )
    }

    /// A fetch of rows by TID.
    pub(crate) fn fetch(self) -> Fetch<'scan> {
        // SAFETY: an open table (`from_raw`); `Fetch` ends both.
        unsafe {
            #[cfg(not(feature = "pg19"))]
            let fetch = pg_sys::table_index_fetch_begin(self.rel);
            // PG19 adds a `ScanOptions` mask; `SO_NONE` keeps the
            // pre-19 behaviour.
            #[cfg(feature = "pg19")]
            let fetch = pg_sys::table_index_fetch_begin(
                self.rel,
                pg_sys::ScanOptions::SO_NONE,
            );
            Fetch {
                heap: self,
                fetch,
                slot: pg_sys::table_slot_create(
                    self.rel,
                    std::ptr::null_mut(),
                ),
                _local: PhantomData,
            }
        }
    }

    /// A sequential scan of the table's visible rows.
    pub(crate) fn seq_scan(self) -> SeqScan<'scan> {
        // SAFETY: an open table and a registered snapshot
        // (`from_raw`); `SeqScan` ends both.
        unsafe {
            #[cfg(not(feature = "pg19"))]
            let scan = pg_sys::table_beginscan(
                self.rel,
                self.snapshot,
                0,
                std::ptr::null_mut(),
            );
            #[cfg(feature = "pg19")]
            let scan = pg_sys::table_beginscan(
                self.rel,
                self.snapshot,
                0,
                std::ptr::null_mut(),
                pg_sys::ScanOptions::SO_NONE,
            );
            SeqScan {
                scan,
                slot: pg_sys::table_slot_create(
                    self.rel,
                    std::ptr::null_mut(),
                ),
                _heap: PhantomData,
            }
        }
    }
}

/// Rows of a [`Heap`] by TID: an index fetch and its slot.
pub(crate) struct Fetch<'scan> {
    heap: Heap<'scan>,
    fetch: *mut pg_sys::IndexFetchTableData,
    slot: *mut pg_sys::TupleTableSlot,
    _local: PhantomData<*const ()>,
}

impl Fetch<'_> {
    /// Copies the vector column (`attnum`) of the row at `tid`, its
    /// version visible to the snapshot, into `out`: `false` if no
    /// version is visible or the vector is NULL. Allocates nothing
    /// that outlives the call: a detoasted copy is freed at once (the
    /// rescore fetches a pool of rows per batch). A vector of another
    /// dimension than `out` is 22000 naming the row.
    pub(crate) fn vector_into(
        &mut self,
        tid: pg_sys::ItemPointerData,
        attnum: i16,
        out: &mut [f32],
    ) -> bool {
        let mut found_tid = tid;
        // SAFETY: a live fetch and slot (`Heap::fetch`), the scan's
        // snapshot; the datum is a `vector` (module docs), detoasted
        // before its header is read.
        unsafe {
            let (mut call_again, mut all_dead) = (false, false);
            if !pg_sys::table_index_fetch_tuple(
                self.fetch,
                &mut found_tid,
                self.heap.snapshot,
                self.slot,
                &mut call_again,
                &mut all_dead,
            ) {
                return false;
            }
            let mut isnull = false;
            let datum = pg_sys::slot_getattr(
                self.slot,
                attnum as i32,
                &mut isnull,
            );
            if isnull {
                return false;
            }
            crate::vector::with_components(datum, |components| {
                if components.dim() != out.len() {
                    self.bad_row(found_tid, |row| {
                        format!(
                            "pg_cubelet: {row} has vector dimension \
                             {}, the index {}",
                            components.dim(),
                            out.len()
                        )
                    });
                }
                components.copy_to(out);
            })
            .unwrap_or_else(|malformed| {
                self.bad_row(found_tid, |row| {
                    format!(
                        "pg_cubelet: {}",
                        malformed
                            .message(&format!("the vector of {row}"))
                    )
                })
            });
        }
        true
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
             update since moves it): SELECT * FROM {table} WHERE \
             ctid = '({block},{offset})'"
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
    slot: *mut pg_sys::TupleTableSlot,
    _heap: PhantomData<Heap<'scan>>,
}

impl SeqScan<'_> {
    /// The next visible row, valid until the next call.
    pub(crate) fn next(&mut self) -> Option<Row<'_>> {
        // SAFETY: a live scan and slot (`Heap::seq_scan`).
        let found = unsafe {
            pg_sys::table_scan_getnextslot(
                self.scan,
                pg_sys::ScanDirection::ForwardScanDirection,
                self.slot,
            )
        };
        found.then_some(Row {
            slot: self.slot,
            _scan: PhantomData,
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

/// The row a [`SeqScan`] stands on.
pub(crate) struct Row<'a> {
    slot: *mut pg_sys::TupleTableSlot,
    _scan: PhantomData<&'a mut ()>,
}

impl Row<'_> {
    pub(crate) fn tid(&self) -> pg_sys::ItemPointerData {
        // SAFETY: the slot holds a row (`SeqScan::next`).
        unsafe { (*self.slot).tts_tid }
    }

    fn attr(
        &self,
        attnum: i16,
    ) -> Option<pg_sys::Datum> {
        let mut isnull = false;
        // SAFETY: the slot holds a row; Postgres raises for a column
        // it does not have.
        let datum = unsafe {
            pg_sys::slot_getattr(
                self.slot,
                attnum as i32,
                &mut isnull,
            )
        };
        (!isnull).then_some(datum)
    }

    /// The vector column (`attnum`), `None` if NULL.
    pub(crate) fn vector(
        &self,
        attnum: i16,
    ) -> Option<Vec<f32>> {
        self.attr(attnum).map(|datum| {
            // SAFETY: the vector column holds a `vector` (module
            // docs).
            unsafe { crate::vector::parse(datum) }.unwrap_or_else(
                |malformed| {
                    // SAFETY: the slot holds a row (`SeqScan::next`).
                    let table = unsafe { (*self.slot).tts_tableOid };
                    malformed_at(table, self.tid(), malformed)
                },
            )
        })
    }

    /// The filter column (`attnum`, of `kind`) as the index stores
    /// it, `None` if NULL.
    pub(crate) fn filter_value(
        &self,
        attnum: i16,
        kind: FilterKind,
    ) -> Option<i64> {
        // SAFETY: the filter column is of `kind` (module docs).
        self.attr(attnum)
            .map(|datum| unsafe { kind.datum_to_value(datum) })
    }
}

/// One row the build's scan hands over: the index columns' values,
/// the vector first, then the optional filter column.
pub(crate) struct BuildRow<'a> {
    table: pg_sys::Oid,
    tid: pg_sys::ItemPointerData,
    values: &'a [pg_sys::Datum],
    isnull: &'a [bool],
}

impl BuildRow<'_> {
    pub(crate) fn tid(&self) -> pg_sys::ItemPointerData {
        self.tid
    }

    fn column(
        &self,
        at: usize,
    ) -> Option<pg_sys::Datum> {
        (!self.isnull[at]).then(|| self.values[at])
    }

    /// The vector, `None` if NULL.
    pub(crate) fn vector(&self) -> Option<Vec<f32>> {
        self.column(0).map(|datum| {
            // SAFETY: index column 1 is a `vector` (`am::ambuild`).
            unsafe { crate::vector::parse(datum) }.unwrap_or_else(
                |malformed| {
                    malformed_at(self.table, self.tid, malformed)
                },
            )
        })
    }

    /// The filter column (of `kind`) as the index stores it, `None`
    /// if NULL.
    pub(crate) fn filter_value(
        &self,
        kind: FilterKind,
    ) -> Option<i64> {
        // SAFETY: index column 2 is of `kind` (`am::ambuild`).
        self.column(1)
            .map(|datum| unsafe { kind.datum_to_value(datum) })
    }
}

/// 22000 for a malformed vector in the row at `tid` of `table`.
pub(crate) fn malformed_at(
    table: pg_sys::Oid,
    tid: pg_sys::ItemPointerData,
    malformed: crate::vector::Malformed,
) -> ! {
    let (block, offset) = pgrx::itemptr::item_pointer_get_both(tid);
    let table = crate::pg::relation_name(table).map_or_else(
        || format!("relation {}", table.to_u32()),
        |(schema, name)| {
            pgrx::spi::quote_qualified_identifier(schema, name)
        },
    );
    malformed.raise(
        &format!(
            "the vector at heap tuple ({block},{offset}) of {table}"
        ),
        format!(
            "inspect the row, then fix or delete it: SELECT * FROM \
             {table} WHERE ctid = '({block},{offset})'"
        ),
    )
}

type EachRow<'a> = &'a mut dyn FnMut(BuildRow<'_>);

/// Runs the build's heap scan (`table_index_build_scan`), handing
/// each live row to `each`.
///
/// # Safety
/// `heap`, `index` and `info` are what Postgres handed `ambuild`.
pub(crate) unsafe fn build_scan(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    info: *mut pg_sys::IndexInfo,
    mut each: impl FnMut(BuildRow<'_>),
) {
    struct State<'a> {
        each: EachRow<'a>,
        table: pg_sys::Oid,
        columns: usize,
    }

    #[pgrx::pg_guard]
    unsafe extern "C-unwind" fn callback(
        _index: pg_sys::Relation,
        tid: pg_sys::ItemPointer,
        values: *mut pg_sys::Datum,
        isnull: *mut bool,
        _tuple_is_alive: bool,
        state: *mut std::ffi::c_void,
    ) {
        // SAFETY: `state` is the `State` below; Postgres passes one
        // value and null flag per index column.
        unsafe {
            let state = &mut *(state as *mut State<'_>);
            (state.each)(BuildRow {
                table: state.table,
                tid: *tid,
                values: std::slice::from_raw_parts(
                    values,
                    state.columns,
                ),
                isnull: std::slice::from_raw_parts(
                    isnull,
                    state.columns,
                ),
            });
        }
    }

    // SAFETY: the caller's; `state` outlives the scan.
    unsafe {
        let mut state = State {
            each: &mut each,
            table: (*heap).rd_id,
            columns: (*info).ii_NumIndexAttrs as usize,
        };
        pg_sys::table_index_build_scan(
            heap,
            index,
            info,
            true,
            true,
            Some(callback),
            &mut state as *mut State<'_> as *mut std::ffi::c_void,
            std::ptr::null_mut(),
        );
    }
}
