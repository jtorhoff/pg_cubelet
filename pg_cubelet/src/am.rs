//! `pg_cubelet` the access method: `CREATE INDEX ... USING cubelet
//! (col vector_cosine_ops[, filter_column])` builds a native RaBitQ
//! index (`engine::*`) that serves `ORDER BY col <=> $1 LIMIT k`
//! plans, filtered by equality on the optional second key column.

use std::ffi::c_void;

use pgrx::{PgBox, PgMemoryContexts, prelude::*};

use crate::engine::{
    buffer::{Index, OpenIndex},
    filter::FilterKind,
    metapage::{self, MetaPage},
};
use crate::{
    build_checks, errors,
    gucs::{self, IterativeScan},
};

pub(crate) fn iterative_scan() -> IterativeScan {
    gucs::ITERATIVE_SCAN.get()
}

/// `cubelet.max_scan_tuples`, always >= 1.
pub(crate) fn max_scan_tuples() -> u64 {
    gucs::MAX_SCAN_TUPLES.get() as u64
}

// The handler takes `internal`, which pgrx cannot derive SQL for, so
// its `CREATE FUNCTION`/`CREATE ACCESS METHOD` text is given
// verbatim.
#[pg_extern(
    sql = r#"
CREATE FUNCTION cubelet._am_handler(internal) RETURNS index_am_handler
PARALLEL SAFE IMMUTABLE STRICT LANGUAGE c AS 'MODULE_PATHNAME',
    '@FUNCTION_NAME@';
CREATE ACCESS METHOD cubelet TYPE INDEX HANDLER cubelet._am_handler;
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
    r.amcostestimate = Some(amcostestimate);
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
                concurrent: info.ii_Concurrent,
            },
        );
        let opts =
            crate::engine::options::effective(Index::from_raw(index));
        let (heap_tuples, index_tuples) =
            crate::engine::build::build_index(
                heap,
                index,
                index_info,
                checked.attnum,
                checked.dimension,
                checked.metric,
                &opts,
                checked.filter,
            );
        let res = pg_sys::palloc0(std::mem::size_of::<
            pg_sys::IndexBuildResult,
        >()) as *mut pg_sys::IndexBuildResult;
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
                target_recall: 0.0,
                total_vectors: 0,
                seed: 0,
                centroid_dir_start: metapage::INVALID_BLOCK,
                stats_start: metapage::INVALID_BLOCK,
                inserted_since_build: 0,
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
    // and null flag per index column.
    unsafe {
        if *isnull {
            return false;
        }
        let idx = Index::from_raw(index);
        let meta = metapage::read(idx);
        refuse_unservable(idx, &meta);
        let decode = || {
            let vector = crate::vector::parse(*values)
                .unwrap_or_else(|malformed| {
                    let table = crate::pg::relation_name(
                        (*heap).rd_id,
                    )
                    .map_or_else(
                        || "the table".to_string(),
                        |(schema, name)| {
                            pgrx::spi::quote_qualified_identifier(
                                schema, name,
                            )
                        },
                    );
                    malformed.raise(
                        "the inserted vector",
                        format!(
                            "insert a pgvector value, e.g. INSERT \
                             INTO {table} (...) VALUES \
                             ('[1,2,3]'::vector)"
                        ),
                    )
                });
            let filter =
                (meta.has_filter() && !*isnull.add(1)).then(|| {
                    meta.filter_kind.datum_to_value(*values.add(1))
                });
            (vector, filter)
        };
        crate::engine::insert::insert_row(
            idx,
            decode,
            pgrx::itemptr::item_pointer_get_both(*heap_tid),
            &meta,
        );
        false
    }
}

/// Raises `55000` for an index of an older format: inserts into its
/// table fail until REINDEX.
fn refuse_unservable(
    index: Index,
    meta: &MetaPage,
) {
    if meta.needs_reindex() {
        metapage::refuse_old_format(index, meta.stored());
    }
}

/// Dead-tuple purge (`engine::vacuum::bulk_delete`; see there for why
/// it must run). An index of an older format is skipped with a
/// WARNING (autovacuum must not fail on it); a corrupt metapage
/// raises XX002.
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
        if meta.needs_reindex() {
            metapage::warn_old_format(index, meta.stored());
            return stats;
        }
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
        *mut std::ffi::c_void,
    ) -> bool,
    state: *mut std::ffi::c_void,
) -> impl FnMut(pg_sys::ItemPointerData) -> bool {
    // SAFETY: the caller's: `callback` and `state` are Postgres's
    // pair.
    move |mut tid| unsafe {
        pg_sys::ffi::pg_guard_ffi_boundary(|| {
            callback(&mut tid, state)
        })
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
) -> *mut pg_sys::IndexBulkDeleteResult {
    // SAFETY: Postgres hands `amvacuumcleanup` its vacuum info and
    // its stats or NULL.
    unsafe {
        // Cleanup does nothing, but says once per VACUUM that it
        // skips an offline index (`peek` never raises).
        let index = Index::from_raw((*info).index);
        if let Some(format) = metapage::stale_native_format(index) {
            metapage::warn_old_format(index, format);
        }
        ensure_stats(stats)
    }
}

unsafe fn ensure_stats(
    stats: *mut pg_sys::IndexBulkDeleteResult
) -> *mut pg_sys::IndexBulkDeleteResult {
    if stats.is_null() {
        // SAFETY: a zeroed allocation of the struct's size.
        unsafe {
            pg_sys::palloc0(std::mem::size_of::<
                pg_sys::IndexBulkDeleteResult,
            >()) as *mut pg_sys::IndexBulkDeleteResult
        }
    } else {
        stats
    }
}

/// The planner's WARNING for an offline index: once per backend and
/// index (the planner asks many times per statement).
fn warn_unservable_once(
    index: Index,
    meta: &MetaPage,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<u32>> =
            RefCell::new(HashSet::new());
    }
    let first = WARNED.with_borrow_mut(|warned| {
        warned.insert(index.oid().to_u32())
    });
    if first {
        metapage::warn_old_format(index, meta.stored())
    }
}

/// Cost from `engine::cost`'s model: probed pages, scoring and the
/// rescore's heap fetches (Mackert–Lohman). A flat index is priced
/// above a seqscan so tiny tables seqscan (`engine::cost`).
///
/// [`pg_sys::disable_cost`] for `cubelet.am_enabled = off`, a
/// zero-block index, and a path without an order-by operator: with
/// `amcanmulticol` the planner builds paths for a bare `WHERE
/// tenant = 5`, which this index cannot serve (rows with a NULL
/// vector are not in it; a keys-only scan would drop them).
/// `ambeginscan` refuses such a scan if every other path is disabled
/// too.
#[pg_guard]
// Postgres's amcostestimate_function C signature, not ours to shrink
#[allow(clippy::too_many_arguments)]
unsafe extern "C-unwind" fn amcostestimate(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    _loop_count: f64,
    index_startup_cost: *mut pg_sys::Cost,
    index_total_cost: *mut pg_sys::Cost,
    index_selectivity: *mut pg_sys::Selectivity,
    index_correlation: *mut f64,
    index_pages: *mut f64,
) {
    // SAFETY: Postgres hands `amcostestimate` its planner state and
    // output pointers.
    unsafe {
        *index_selectivity = 1.0;
        *index_correlation = 0.0;
        *index_pages = 0.0;

        let disable =
            |startup: *mut pg_sys::Cost, total: *mut pg_sys::Cost| {
                *startup = pg_sys::disable_cost;
                *total = pg_sys::disable_cost;
                // PG18 counts disabled nodes ahead of cost instead of
                // adding `disable_cost` for `enable_*
                // = off`: only this keeps the path behind
                // a disabled seqscan.
                #[cfg(any(feature = "pg18", feature = "pg19"))]
                {
                    (*path).path.disabled_nodes += 1;
                }
            };
        if !gucs::AM_ENABLED.get() || (*path).indexorderbys.is_null()
        {
            disable(index_startup_cost, index_total_cost);
            return;
        }

        let indexinfo = (*path).indexinfo;
        let index_relid = (*indexinfo).indexoid;
        let Some(open) = OpenIndex::open(
            index_relid,
            pg_sys::AccessShareLock as pg_sys::LOCKMODE,
        ) else {
            disable(index_startup_cost, index_total_cost);
            return;
        };
        let index = open.index();
        if index.n_blocks() == 0 {
            // No metapage yet (mid-DDL): never guess.
            disable(index_startup_cost, index_total_cost);
            return;
        }
        let meta = metapage::read(index);
        // An offline index is priced out, with one WARNING per
        // backend and index. Only the cost: with
        // `enable_seqscan = off` a scan still
        // reaches `ambeginscan`'s `55000`, as on PG17.
        if meta.needs_reindex() {
            warn_unservable_once(index, &meta);
            *index_startup_cost = pg_sys::disable_cost;
            *index_total_cost = pg_sys::disable_cost;
            return;
        }
        // A pushed key scans with the fallback pool and the ramped
        // lists.
        let pushed_key = !(*path).indexclauses.is_null();
        let planned =
            (pushed_key && meta.has_filter() && !meta.is_flat)
                .then(|| planned_key_value(path))
                .flatten()
                .map(|value| {
                    crate::engine::scan::planned_filtered_mode(
                        index, &meta, value,
                    )
                });
        drop(open);

        let costs = crate::pg::planner_costs();
        let rel = (*indexinfo).rel;
        let planner_rows = (*rel).tuples;
        let heap_pages = (*rel).pages as f64;
        let rows = if planner_rows > 0.0 {
            planner_rows
        } else {
            meta.total_vectors as f64
                + meta.inserted_since_build as f64
        };
        // Mode L reads every list and rescores every match.
        let (pool_rows, nprobe) = match planned {
            Some((true, fraction)) => {
                ((fraction * rows).ceil() as u32, meta.n_lists)
            }
            _ => crate::engine::scan::planned_pool_and_nprobe(
                &meta, pushed_key,
            ),
        };
        if let Some((_, fraction)) = planned {
            *index_selectivity = fraction.clamp(0.0, 1.0);
        }
        let pool = crate::engine::cost::rescore_pool(pool_rows, rows);
        // How many page reads `pool` random heap fetches cost with
        // caching, as `genericcostestimate` estimates.
        let rescore_pages_fetched = pg_sys::index_pages_fetched(
            pool,
            (*rel).pages,
            (*indexinfo).pages as f64,
            root,
        );
        let inputs = crate::engine::cost::inputs(
            &meta,
            planner_rows,
            heap_pages,
            rescore_pages_fetched,
            pool_rows,
            nprobe,
        );
        let (startup, total, pages) =
            crate::engine::cost::estimate(&inputs, &costs);
        *index_startup_cost = startup;
        *index_total_cost = total;
        *index_pages = pages;
    }
}

/// The key value the planner can see, for the sketch: every clause
/// compares the filter column with one non-NULL `Const`. `None`
/// otherwise (a generic plan's `Param`, two values), which prices the
/// scan key-blind.
unsafe fn planned_key_value(
    path: *mut pg_sys::IndexPath
) -> Option<i64> {
    use pg_sys::NodeTag::{T_Const, T_OpExpr, T_RelabelType};
    use pg_sys::PgNode;
    use pgrx::PgList;
    // SAFETY: `node` comes from the planner's clause lists.
    let is_a = |node: *mut pg_sys::Node, tag| unsafe {
        pg_sys::Node::is_a_ptr(node, tag)
    };
    // SAFETY: the caller's: `path` is the planner's index path.
    unsafe {
        let mut value = None;
        for clause in PgList::<pg_sys::IndexClause>::from_pg(
            (*path).indexclauses,
        )
        .iter_ptr()
        {
            for rinfo in PgList::<pg_sys::RestrictInfo>::from_pg(
                (*clause).indexquals,
            )
            .iter_ptr()
            {
                let expr = (*rinfo).clause.cast::<pg_sys::Node>();
                if !is_a(expr, T_OpExpr) {
                    return None;
                }
                let args = PgList::<pg_sys::Node>::from_pg(
                    (*expr.cast::<pg_sys::OpExpr>()).args,
                );
                let konst = args.iter_ptr().find_map(|mut arg| {
                    while is_a(arg, T_RelabelType) {
                        arg = (*arg.cast::<pg_sys::RelabelType>())
                            .arg
                            .cast();
                    }
                    is_a(arg, T_Const)
                        .then(|| arg.cast::<pg_sys::Const>())
                })?;
                if (*konst).constisnull {
                    return None;
                }
                let kind = match (*konst).consttype {
                    pg_sys::INT2OID => FilterKind::Int2,
                    pg_sys::INT4OID => FilterKind::Int4,
                    pg_sys::INT8OID => FilterKind::Int8,
                    pg_sys::TEXTOID | pg_sys::VARCHAROID => {
                        FilterKind::Text
                    }
                    _ => return None,
                };
                let v = kind.datum_to_value((*konst).constvalue);
                match value {
                    Some(prev) if prev != v => return None,
                    _ => value = Some(v),
                }
            }
        }
        value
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
        // Forced or chosen, a scan of an offline index is an error,
        // not a wrong answer.
        let idx = Index::from_raw(index);
        refuse_unservable(idx, &metapage::read(idx));
        // Tied to the current memory context so the state is dropped
        // on any exit, including an error that skips
        // `amendscan` (which therefore must not free it).
        (*scan).opaque = PgMemoryContexts::CurrentMemoryContext
            .leak_and_drop_on_delete(
                crate::engine::scan::ScanState::new(),
            ) as *mut c_void;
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
        (*((*scan).opaque as *mut crate::engine::scan::ScanState))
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
        let st = &mut *((*scan).opaque
            as *mut crate::engine::scan::ScanState);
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
