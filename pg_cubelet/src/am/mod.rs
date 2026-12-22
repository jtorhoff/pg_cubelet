//! `pg_cubelet` the access method: `CREATE INDEX ... USING cubelet
//! (col vector_cosine_ops[, filter_column])` builds a native RaBitQ
//! index (`engine::*`) that serves `ORDER BY col <=> $1 LIMIT k`
//! plans, filtered by equality on the optional second key column.

use std::ffi::c_void;

pub(crate) mod build_checks;
mod cost;

use pgrx::{PgBox, PgMemoryContexts, prelude::*};

use crate::engine::{
    split::{MIN_LISTS, Outcome, Step},
    buffer::Index,
    heap::IndexRow,
    metapage::{self, MetaPage},
};
use crate::{errors, guard::Caught, spi::format_sql};

// The handler takes `internal`, which pgrx cannot derive SQL for, so
// its `CREATE FUNCTION`/`CREATE ACCESS METHOD` text is given
// verbatim.
#[pg_extern(
    sql = r#"
    CREATE FUNCTION cubelet._am_handler(internal) RETURNS
        INDEX_AM_HANDLER
        PARALLEL SAFE
        IMMUTABLE
        STRICT
        LANGUAGE c
        AS 'MODULE_PATHNAME',
        '@FUNCTION_NAME@';

    CREATE ACCESS METHOD cubelet TYPE INDEX HANDLER
        cubelet._am_handler;
"#,
    requires = [cubelet]
)]
fn am_handler(
    _fcinfo: pg_sys::FunctionCallInfo
) -> PgBox<pg_sys::IndexAmRoutine> {
    // SAFETY: a node of the size and tag Postgres expects.
    let mut r = unsafe {
        PgBox::<pg_sys::IndexAmRoutine>::alloc_node(
            pg_sys::NodeTag::T_IndexAmRoutine,
        )
    };

    // `amcanorderbyop` + `amoptionalkey`: a bare `ORDER BY col <=> $1
    // LIMIT k` can use the index. `amcanmulticol`: the optional
    // filter key column (`ambuild` checks the shape).
    // `amstrategies = 0` (flexible): the filter opclasses define
    // strategy 1, equality, the only one the AM understands.
    r.amstrategies = 0;
    r.amsupport = 0;
    r.amoptsprocnum = 0;
    r.amcanorder = false;
    r.amcanorderbyop = true;
    r.amcanbackward = false;
    r.amcanunique = false;
    r.amcanmulticol = true;
    r.amoptionalkey = true;
    r.amsearcharray = false;
    r.amsearchnulls = false;
    r.amstorage = false;
    r.amclusterable = false;
    r.ampredlocks = false;
    r.amcanparallel = false;
    r.amcanbuildparallel = false;
    r.amcaninclude = false;
    r.amusemaintenanceworkmem = false;
    r.amsummarizing = false;
    r.amparallelvacuumoptions = 0;
    r.amkeytype = pg_sys::InvalidOid;

    r.ambuild = Some(ambuild);
    r.ambuildempty = Some(ambuildempty);
    r.aminsert = Some(aminsert);
    r.aminsertcleanup = None;
    r.ambulkdelete = Some(ambulkdelete);
    r.amvacuumcleanup = Some(amvacuumcleanup);
    r.amcanreturn = None; // no index-only scans
    r.amcostestimate = Some(cost::amcostestimate);
    r.amoptions = Some(amoptions);
    r.amproperty = None;
    r.ambuildphasename = None;
    r.amvalidate = Some(amvalidate);
    r.amadjustmembers = None;
    r.ambeginscan = Some(ambeginscan);
    r.amrescan = Some(amrescan);
    r.amgettuple = Some(amgettuple);
    r.amgetbitmap = None; // no bitmap scans
    r.amendscan = Some(amendscan);
    r.ammarkpos = None;
    r.amrestrpos = None;
    r.amestimateparallelscan = None;
    r.aminitparallelscan = None;
    r.amparallelrescan = None;

    r.into_pg_boxed()
}

/// Builds a native index (`engine::build::build_index`) after
/// checking the shape `CREATE INDEX` asked for: one vector column of
/// declared dimension, then at most one filter column.
#[pg_guard]
unsafe extern "C-unwind" fn ambuild(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
) -> *mut pg_sys::IndexBuildResult {
    // SAFETY: Postgres hands `ambuild` the open, locked table and
    // index and their `IndexInfo`.
    unsafe {
        let info = &*index_info;
        let n_key_atts =
            usize::try_from(info.ii_NumIndexKeyAttrs).unwrap_or(0);
        let checked = build_checks::check(
            (*heap).rd_id,
            (*index).rd_id,
            &build_checks::Shape {
                key_columns: &info.ii_IndexAttrNumbers[..n_key_atts
                    .min(info.ii_IndexAttrNumbers.len())],
                partial: !info.ii_Predicate.is_null(),
            },
        );
        let copy_oid = (*index).rd_id;
        let opts =
            crate::engine::options::effective(Index::from_raw(index));
        let (heap_tuples, index_tuples) =
            crate::engine::build::build_index(
                heap,
                index,
                index_info,
                checked.attnum,
                checked.dimension,
                checked.component_bytes == 2,
                checked.metric,
                &opts,
                checked.filter,
                // The REINDEX trigger moves the copied index's
                // schedule to this copy (`maintain::carry`).
                || crate::maintain::note_concurrent_copy(copy_oid),
            );
        // The build may have run the f16 conversion's first check.
        crate::engine::cpu_paths::report_rejected_paths();
        let res =
            pg_sys::palloc0(size_of::<pg_sys::IndexBuildResult>())
                .cast::<pg_sys::IndexBuildResult>();
        (*res).heap_tuples = heap_tuples;
        (*res).index_tuples = index_tuples;
        res
    }
}

/// `ambuildempty` (unlogged indexes only) fills `INIT_FORKNUM`, which
/// a crash restart copies over the main fork; writing the main fork
/// here would leave the reset image empty. Through
/// [`metapage::write_init_fork_direct`], never [`metapage::write`]:
/// `GenericXLog` skips WAL for an unlogged relation, so the init fork
/// would not survive a crash.
#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    // SAFETY: Postgres hands `ambuildempty` the new index, open and
    // exclusively locked.
    unsafe {
        // The reset image is the built index's metapage (metric,
        // dimension, heap attnum, filter column) as an empty
        // flat index.
        let idx = Index::from_raw(index);
        // Refuses a page this build does not read; `..meta` below
        // keeps the format it read.
        let meta = metapage::read(idx);
        metapage::write_init_fork_direct(
            idx,
            &MetaPage {
                is_flat: true, // reset to the trivial empty state
                n_lists: 0,
                rescore_multiplier: 0,
                calib_nprobe: 0,
                calib_pool: 0,
                calib_samples: 0,
                calib_reached: false,
                calib_recall: 0.0,
                calib_queries: metapage::QueriesSource::Rows,
                calib_fallback: metapage::Fallback::None,
                target_recall: 0.0,
                total_vectors: 0,
                seed: 0,
                centroid_dir_start: metapage::INVALID_BLOCK,
                stats_start: metapage::INVALID_BLOCK,
                inserted_since_build: 0,
                generation: 0,
                built_lists: 0,
                ..meta
            },
        );
    }
}

/// Appends the row (`engine::insert::insert_row`). A NULL vector has
/// no index record, as in the build.
#[pg_guard]
// Postgres's aminsert_function C signature, not ours to shrink
#[allow(clippy::too_many_arguments)]
unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    heap_tid: pg_sys::ItemPointer,
    heap: pg_sys::Relation,
    _check_unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _index_info: *mut pg_sys::IndexInfo,
) -> bool {
    // SAFETY: Postgres hands `aminsert` the open index and one value
    // and null flag per index column, of the columns' types.
    unsafe {
        // A NULL vector has nothing to read the metapage for.
        if *isnull {
            return false;
        }
        let idx = Index::from_raw(index);
        let meta = metapage::read(idx);
        let columns = (*(*index).rd_att).natts as usize;
        if meta.has_filter() && columns < 2 {
            crate::engine::buffer::corrupt!(
                idx,
                "pg_cubelet: corrupt metapage — a filter column \
                 on an index with no column for it"
            );
        }
        let half = crate::vector::indexes_halfvec((*index).rd_id);
        let row = IndexRow::from_raw(
            (*heap).rd_id,
            *heap_tid,
            std::slice::from_raw_parts(values, columns),
            std::slice::from_raw_parts(isnull, columns),
            meta.filter(),
            half,
        );
        let decode = || {
            let Some(vector) = row.vector_or_else(|malformed| {
                let ty = if half {
                    "halfvec"
                } else {
                    "vector"
                };
                let hint = match crate::pg::relation_name(
                    (*heap).rd_id,
                ) {
                    Some((schema, name)) => format_sql(
                        "insert a pgvector value, e.g. INSERT INTO \
                         %I.%I (...) VALUES ('[1,2,3]'::%I)",
                        &[&schema, &name, &ty],
                    ),
                    None => format_sql(
                        "insert a pgvector value, e.g. INSERT INTO \
                         the table (...) VALUES ('[1,2,3]'::%I)",
                        &[&ty],
                    ),
                };
                malformed.raise("the inserted vector", hint)
            }) else {
                unreachable!("a NULL vector returned above")
            };
            (vector, row.filter_value())
        };
        crate::engine::insert::insert_row(
            idx,
            decode,
            pgrx::itemptr::item_pointer_get_both(*heap_tid),
            &meta,
            // A flat index past its threshold: the worker's round
            // may rebuild it.
            |rows| crate::maintain::wake_for_outgrown(idx, rows),
        );
        // The insert may have run the f16 conversion's first check.
        crate::engine::cpu_paths::report_rejected_paths();
        false
    }
}

/// Dead-tuple purge (`engine::vacuum::bulk_delete`; see there for why
/// it must run). An index this build cannot read raises 55000, a
/// corrupt metapage XX002.
#[pg_guard]
unsafe extern "C-unwind" fn ambulkdelete(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
    callback: pg_sys::IndexBulkDeleteCallback,
    callback_state: *mut c_void,
) -> *mut pg_sys::IndexBulkDeleteResult {
    // SAFETY: Postgres hands `ambulkdelete` its vacuum info, its
    // stats or NULL, and its callback with that callback's state.
    unsafe {
        let stats = ensure_stats(stats);
        let index = Index::from_raw((*info).index);
        let meta = metapage::read(index);
        // Postgres always passes a callback here (only cleanup omits
        // it); without one there is nothing to purge.
        let Some(callback_fn) = callback else {
            return stats;
        };
        let sweep = crate::engine::vacuum::bulk_delete(
            index,
            &meta,
            guarded_callback(callback_fn, callback_state),
        );
        (*stats).num_pages = index.n_blocks();
        (*stats).num_index_tuples = sweep.live as f64;
        (*stats).tuples_removed = sweep.dead as f64;
        stats
    }
}

/// Postgres's bulk-delete `callback` as the sweep calls it: through
/// pgrx's FFI guard, so an ERROR inside unwinds through the sweep
/// rather than longjmp-ing past its frames; the abort releases the
/// page it holds.
///
/// # Safety
/// `callback` and `state` are what Postgres handed `ambulkdelete`.
pub(crate) unsafe fn guarded_callback(
    callback: unsafe extern "C-unwind" fn(
        pg_sys::ItemPointer,
        *mut c_void,
    ) -> bool,
    state: *mut c_void,
) -> impl FnMut(pg_sys::ItemPointerData) -> bool {
    // SAFETY: the caller's: `callback` and `state` are Postgres's
    // pair.
    move |mut tid| unsafe {
        pg_sys::ffi::pg_guard_ffi_boundary(|| {
            callback(&mut tid, state)
        })
    }
}

/// List splits and the reuse of retired pages
/// (`engine::split::maintain`); nothing under `ANALYZE` alone. NULL
/// `stats` (no bulk-delete ran) keeps the index's statistics.
#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
) -> *mut pg_sys::IndexBulkDeleteResult {
    // SAFETY: Postgres hands `amvacuumcleanup` its vacuum info, the
    // index and its table open and locked for the call;
    // `SnapshotAnyData` is a static snapshot that needs no
    // registration.
    unsafe {
        if (*info).analyze_only || (*info).heaprel.is_null() {
            return stats;
        }
        let index = Index::from_raw((*info).index);
        let heap = crate::engine::heap::Heap::from_raw(
            (*info).heaprel,
            index.oid(),
            &raw mut pg_sys::SnapshotAnyData,
        );
        // An error stops the maintenance, not the VACUUM, which must
        // go on to advance `relfrozenxid`; each split runs in its
        // own subtransaction too (`engine::split`). A cancel or a
        // termination still ends the VACUUM. What was done before an
        // error stays on the pages: `done` outlives it.
        let mut done = Outcome::default();
        let stopped = crate::guard::isolated_unless(
            std::panic::AssertUnwindSafe(|| {
                crate::engine::split::maintain(index, heap, &mut done)
            }),
            |caught| caught.ends_the_call(),
        )
        .err();
        let verbose = (*info).message_level >= pg_sys::INFO as i32;
        report_maintenance(index, &done, stopped.as_ref(), verbose);

        stats
    }
}

/// The WARNINGs of the errors a cleanup went on after, and the log
/// line of one that did something: INFO under `VACUUM (VERBOSE)`,
/// else LOG, so the server log shows autovacuum's.
pub(crate) fn report_maintenance(
    index: Index,
    done: &Outcome,
    stopped: Option<&Caught>,
    verbose: bool,
) {
    for failure in &done.failed {
        let entry = failure.entry;
        let (what, next) = match failure.step {
            Step::Split => (
                format!("the split of list {entry} stopped"),
                "the list is tried again once it has grown a quarter",
            ),
            Step::Mark => (
                format!("marking list {entry} to wait stopped"),
                "the next VACUUM may try to split the list again",
            ),
            Step::Repair => (
                format!("list {entry} was left as the split left it"),
                "it may take no inserts until the next VACUUM \
                 repairs it",
            ),
        };
        warn_of(index, &what, next, &failure.caught);
    }
    if let Some(caught) = stopped {
        let next = "the next VACUUM tries again";
        warn_of(index, "list maintenance stopped", next, caught);
    }
    if done.is_empty() && stopped.is_none() {
        return;
    }
    let left = &done.unsplit;
    let errors =
        done.failed.iter().filter(|f| f.step == Step::Split).count();
    let line = format!(
        "pg_cubelet: index {}: {} lists split, {} dead rows \
         dropped, {} pages freed; {} halves nearly as long as their \
         list; left unsplit: {} with too few rows, {} whose rows \
         2-means cannot part, {} not grown a quarter since a split \
         came to nothing, {} in an index of fewer than {MIN_LISTS} \
         non-empty lists, {} at the list ceiling, {} by \
         an error{}{}",
        index.qualified_name(),
        done.splits,
        done.dead,
        done.freed,
        left.not_shrunk,
        left.too_few,
        left.unparted,
        left.waiting,
        left.few_lists,
        left.full,
        errors,
        if done.repaired {
            "; cleaned up after an interrupted VACUUM"
        } else {
            ""
        },
        if stopped.is_some() {
            "; stopped early"
        } else {
            ""
        }
    );
    if verbose {
        info!("{line}");
    } else {
        log!("{line}");
    }
}

/// A WARNING of an error the VACUUM went on after: its SQLSTATE and
/// DETAIL, what comes `next`, and its own HINT, else where to look if
/// it comes back.
fn warn_of(
    index: Index,
    what: &str,
    next: &str,
    caught: &Caught,
) {
    let detail = caught
        .detail
        .as_ref()
        .map_or(String::new(), |detail| format!(" {detail}"));
    let hint = caught.hint.clone().unwrap_or_else(|| {
        format!(
            "if it comes back: SELECT * FROM cubelet.doctor(), or {}",
            index.reindex_hint()
        )
    });

    errors::Notice::new(format!(
        "pg_cubelet: index {}: {what}: {}",
        index.qualified_name(),
        caught.message
    ))
    .detail(format!(
        "SQLSTATE {}; the VACUUM went on; {next}.{detail}",
        crate::guard::sqlstate(caught.code)
    ))
    .hint(hint)
    .warning();
}

/// TEST-ONLY: `amvacuumcleanup`'s body on index `oid`, in the
/// test's transaction. `removable` stands in for the horizon test of
/// the recycle stamp, which the test's own snapshot holds back.
#[cfg(feature = "pg_test")]
pub(crate) fn test_vacuum_cleanup(
    oid: pg_sys::Oid,
    removable: bool,
) -> Outcome {
    let mut done = Outcome::default();
    test_with_heap(oid, |index, heap| {
        crate::engine::split::maintain_with(
            index,
            heap,
            |_| removable,
            &mut done,
        )
    });

    done
}

/// TEST-ONLY: runs `f` on index `oid` and its table, locked as VACUUM
/// locks them.
#[cfg(feature = "pg_test")]
pub(crate) fn test_with_heap(
    oid: pg_sys::Oid,
    f: impl FnOnce(Index, crate::engine::heap::Heap),
) {
    let lock = pg_sys::ShareUpdateExclusiveLock as pg_sys::LOCKMODE;
    // SAFETY: the relations are opened and closed here, locked for
    // the call; `SnapshotAnyData` needs no registration.
    unsafe {
        let table_oid = pg_sys::IndexGetRelation(oid, false);
        let table = pg_sys::table_open(table_oid, lock);
        let rel = pg_sys::index_open(oid, lock);
        let heap = crate::engine::heap::Heap::from_raw(
            table,
            oid,
            &raw mut pg_sys::SnapshotAnyData,
        );
        f(Index::from_raw(rel), heap);
        pg_sys::index_close(rel, lock);
        pg_sys::table_close(table, lock);
    }
}

unsafe fn ensure_stats(
    stats: *mut pg_sys::IndexBulkDeleteResult
) -> *mut pg_sys::IndexBulkDeleteResult {
    if stats.is_null() {
        // SAFETY: a zeroed allocation of the struct's size.
        unsafe {
            pg_sys::palloc0(
                size_of::<pg_sys::IndexBulkDeleteResult>(),
            )
            .cast::<pg_sys::IndexBulkDeleteResult>()
        }
    } else {
        stats
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amoptions(
    reloptions: pg_sys::Datum,
    validate: bool,
) -> *mut pg_sys::bytea {
    // SAFETY: what Postgres handed `amoptions`.
    unsafe { crate::engine::options::amoptions(reloptions, validate) }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvalidate(
    _opclassoid: pg_sys::Oid
) -> bool {
    true
}

#[pg_guard]
unsafe extern "C-unwind" fn ambeginscan(
    index: pg_sys::Relation,
    nkeys: std::ffi::c_int,
    norderbys: std::ffi::c_int,
) -> pg_sys::IndexScanDesc {
    // SAFETY: Postgres hands `ambeginscan` the open, locked index.
    unsafe {
        // Exactly one ORDER BY operator: the opclasses define one,
        // and `amcostestimate` disables order-by-less paths.
        // This is the error if a plan with every alternative
        // disabled picks one anyway.
        if norderbys != 1 {
            errors::unsupported(format!(
                "pg_cubelet: the pg_cubelet access method only \
                 supports plans with exactly one ORDER BY <column> \
                 <op> <vector> clause, got {norderbys}"
            ))
            .hint(
                "for a filtered query keep the ORDER BY and add the \
                 equality condition on the index's filter column",
            )
            .raise();
        }
        let scan =
            pg_sys::RelationGetIndexScan(index, nkeys, norderbys);
        // Forced or chosen, a scan of an index this build cannot
        // read is an error, not a wrong answer.
        metapage::read(Index::from_raw(index));
        // Tied to the current memory context so the state is dropped
        // on any exit, including an error that skips
        // `amendscan` (which therefore must not free it).
        (*scan).opaque = PgMemoryContexts::CurrentMemoryContext
            .leak_and_drop_on_delete(
                crate::engine::scan::ScanState::new(),
            )
            .cast::<c_void>();
        scan
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amrescan(
    scan: pg_sys::IndexScanDesc,
    keys: pg_sys::ScanKey,
    _nkeys: std::ffi::c_int,
    orderbys: pg_sys::ScanKey,
    _norderbys: std::ffi::c_int,
) {
    // SAFETY: Postgres hands `amrescan` the scan `ambeginscan` made
    // and key arrays as long as its key counts.
    unsafe {
        // Copied into the scan's own `keyData` like the order-bys, so
        // a nested-loop rescan with new parameters
        // re-filters; `engine::scan::filter::extract_filter`
        // decodes it.
        if !keys.is_null() && (*scan).numberOfKeys > 0 {
            std::ptr::copy(
                keys,
                (*scan).keyData,
                (*scan).numberOfKeys as usize,
            );
        }
        if !orderbys.is_null() && (*scan).numberOfOrderBys > 0 {
            std::ptr::copy(
                orderbys,
                (*scan).orderByData,
                (*scan).numberOfOrderBys as usize,
            );
        }
        (*(*scan).opaque.cast::<crate::engine::scan::ScanState>())
            .reset();
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amgettuple(
    scan: pg_sys::IndexScanDesc,
    _direction: pg_sys::ScanDirection::Type,
) -> bool {
    // SAFETY: the scan `ambeginscan` made, whose `opaque` is its
    // `ScanState`.
    unsafe {
        let st = &mut *(*scan)
            .opaque
            .cast::<crate::engine::scan::ScanState>();
        let view = crate::engine::scan::Scan::from_raw(scan);
        let Some(tid) = crate::engine::scan::amgettuple(&view, st)
        else {
            return false;
        };
        (*scan).xs_heaptid = tid;
        (*scan).xs_recheck = st.recheck();
        // No order-by values to reorder against: the scan's own order
        // is exact (`engine::scan`).
        (*scan).xs_recheckorderby = false;
        true
    }
}

/// Does nothing: `ambeginscan`'s `leak_and_drop_on_delete` drops the
/// state when its memory context goes, error or not; freeing it here
/// too would double-free.
#[pg_guard]
unsafe extern "C-unwind" fn amendscan(_scan: pg_sys::IndexScanDesc) {}
