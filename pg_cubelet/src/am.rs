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

// ---------------------------------------------------------------------------
// Handler
// ---------------------------------------------------------------------------

// The handler takes a bare `internal` argument pgrx can't derive SQL
// for, so its CREATE FUNCTION/CREATE ACCESS METHOD text is supplied
// verbatim; the function is declared directly under the
// `pg_cubelet` schema (no `#[pg_schema]` nesting needed — that's a
// Rust-side convenience for auto-qualifying `#[pg_extern]`s, not a
// requirement here).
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

    // Flags: `amcanorderbyop` + `amoptionalkey` is what lets a bare
    // `ORDER BY col <=> $1 LIMIT k` (no WHERE at all) pick this AM
    // up, first try. `amcanmulticol = true`: the composite filter key
    // — `CREATE INDEX ... USING cubelet (embedding <opclass>,
    // tenant_id)`; `ambuild` validates the shape (vector column
    // first, at most ONE filter column, of a supported type).
    // `amstrategies` stays 0 ("flexible" per the AM docs); the filter
    // opclasses in `opclass::install_opclasses` define strategy 1 =
    // equality, the only search strategy the AM understands.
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

// ---------------------------------------------------------------------------
// ambuild / ambuildempty
// ---------------------------------------------------------------------------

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

/// Postgres calls `ambuildempty` only for `UNLOGGED` indexes, to
/// populate their `INIT_FORKNUM` (which it copies over `MAIN_FORKNUM`
/// to reset the index after a crash restart) — `index.c`'s
/// `index_build` already `smgrcreate`s/`log_smgrcreate`s that fork
/// before calling this, exactly mirroring how it drives `ambuild`'s
/// own `MAIN_FORKNUM` write. Writing to `MAIN_FORKNUM` here would
/// leave an unlogged index with an empty `INIT_FORKNUM`, reverting it
/// to zero pages on the next crash restart. Matches contrib/bloom's
/// own `blbuildempty` -> `BloomInitMetapage(index, INIT_FORKNUM)`.
///
/// Goes through [`metapage::write_init_fork_direct`], **never**
/// [`metapage::write`]: `GenericXLog` (as `write` uses, for
/// `MAIN_FORKNUM`) drops the WAL record of an unlogged relation, the
/// only kind `ambuildempty` serves, so the index would be corrupt
/// after the first crash.
#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    // SAFETY: Postgres hands `ambuildempty` the new index, open and
    // exclusively locked.
    unsafe {
        // Mirrors whatever `ambuild` just wrote to `MAIN_FORKNUM`
        // (mode, metric, dimension, heap attnum — and the filter
        // column's identity: the reset image must remember WHICH
        // column filters this index even though, being flat, it
        // stores no per-record data) but reset to empty — an unlogged
        // relation's `INIT_FORKNUM` is what a crash restart copies
        // back over `MAIN_FORKNUM`, so it only needs to look like "
        // freshly built, empty", never to carry real cluster/list
        // data of its own.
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

// ---------------------------------------------------------------------------
// aminsert
// ---------------------------------------------------------------------------

/// Appends the tuple to the index's own pages —
/// `engine::insert::insert_row` (nearest-centroid append for a
/// clustered index; counter-only for the flat bootstrap, whose scan
/// path reads the heap directly). A `NULL` vector is a no-op: there
/// is no index record for this TID to store or, later, to delete —
/// matching the build's own NULL handling.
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

/// Raises `55000` for an index below format 3, whose codes this build
/// cannot extend (writes to its table fail until REINDEX: the
/// runbook's "native indexes are offline from the restart until
/// REINDEX").
fn refuse_unservable(
    index: Index,
    meta: &MetaPage,
) {
    if meta.needs_reindex() {
        metapage::refuse_old_format(index, meta.stored());
    }
}

// ---------------------------------------------------------------------------
// ambulkdelete / amvacuumcleanup
// ---------------------------------------------------------------------------

/// Dead-tuple purge: `engine::vacuum::bulk_delete` sweeps the
/// list pages (see `engine::vacuum`'s module docstring for the "stale
/// TID + heap truncation -> permanent ERROR" hazard this closes). An
/// index below format 3 is skipped with a WARNING (autovacuum must
/// not fail on it; REINDEX rebuilds it from the heap). A corrupt
/// metapage raises XX002, as for any corrupt index.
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
        // Should be unreachable in practice (Postgres always supplies
        // a real callback to `ambulkdelete` — only
        // `amvacuumcleanup`'s cleanup-only pass ever omits
        // one) — handled defensively rather than asserted,
        // since there is nothing to purge without one.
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
        // Cleanup does nothing for any index but must say, once per
        // VACUUM, that it skips a native index below format 3
        // (never raising: `peek` reads block 0 without refusing).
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

// ---------------------------------------------------------------------------
// amcostestimate / amoptions / amvalidate
// ---------------------------------------------------------------------------

/// The planner's WARNING for an index this build cannot read (one
/// below format 3): once per backend and index (the planner asks for
/// a cost many times per statement).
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

/// Cost estimate from `engine::cost`'s model: the measured cost
/// structure (probe pages + near-free Hamming + the dominant
/// rescore-pool heap fetches, Mackert–Lohman-estimated). Flat
/// (small-N) indexes are deliberately priced ABOVE the equivalent
/// seqscan (see `engine::cost`'s module docs) so tiny tables keep
/// seqscanning at `enable_seqscan = on` — the correct plan —
/// while a realistic clustered index wins the comparison on its own.
///
/// `cubelet.am_enabled = off` reports [`pg_sys::disable_cost`] (the
/// planner's standard "never pick this path" signal), and so does a
/// path with NO order-by operator: with `amcanmulticol` the planner
/// legitimately builds index paths whose only payload is the filter
/// column's equality clause — a pure `WHERE tenant_id = 5` with no
/// `ORDER BY` at all. This AM cannot serve that plan correctly (rows
/// whose VECTOR column is NULL are not in the index at all, so a
/// keys-only index scan would silently drop them — a wrong-results
/// bug, not a performance choice; a btree on the filter column is the
/// right tool). The `ambeginscan` orderby-count check remains as the
/// loud backstop if something (e.g. every other plan also disabled)
/// picks it anyway. A zero-block index relation (nothing valid to
/// read a metapage from) is disabled too, rather than guessed at.
///
/// Opens the index relation by oid to reach its metapage — the same
/// pattern pgvector's own `ivfflatcostestimate` uses to read its
/// `lists` count; cheap after the first call per relcache lifetime
/// (`engine::cache`).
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
                // PG18 no longer adds `disable_cost` for `enable_* =
                // off`: it counts disabled nodes ahead of cost, so
                // only this keeps the path behind a disabled seqscan.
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
            // No metapage to read (e.g. a mid-DDL state) — never
            // guess.
            disable(index_startup_cost, index_total_cost);
            return;
        }
        let meta = metapage::read(index);
        // An index this build cannot read cannot serve a scan: the
        // disabled cost sends the planner to another path (a
        // seqscan), with one WARNING per backend and index. Only the
        // cost is disabled, not a PG18 `disabled_nodes`
        // count, so `enable_seqscan = off` still reaches
        // `ambeginscan` and its `55000`, as on PG17.
        if meta.needs_reindex() {
            warn_unservable_once(index, &meta);
            *index_startup_cost = pg_sys::disable_cost;
            *index_total_cost = pg_sys::disable_cost;
            return;
        }
        // A pushed key (an `indexclauses` entry) scans with the 0.9.0
        // pool and the ramped lists.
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
        // The planner's own Mackert–Lohman estimator — how many
        // physical page reads `pool` random heap fetches actually
        // cost, given cache effects (the same call
        // genericcostestimate makes).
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

/// The sketch value of a pushed key the planner can see: every index
/// clause compares the filter column with a non-NULL `Const` of one
/// value. `None` otherwise (a `Param` in a generic plan,
/// two different values), which keeps the key-blind price.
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

// ---------------------------------------------------------------------------
// Scan: ambeginscan / amrescan / amgettuple / amendscan
// ---------------------------------------------------------------------------

#[pg_guard]
unsafe extern "C-unwind" fn ambeginscan(
    index: pg_sys::Relation,
    nkeys: std::ffi::c_int,
    norderbys: std::ffi::c_int,
) -> pg_sys::IndexScanDesc {
    // SAFETY: Postgres hands `ambeginscan` the open, locked index.
    unsafe {
        // Exactly one ORDER BY operator, always — the vector
        // opclasses define a single ordering operator, and
        // `amcostestimate` disables every orderby-less path (see its
        // rustdoc: a keys-only scan would silently drop NULL-vector
        // rows), so the planner should never build a scan that trips
        // this. Checked here, once, at scan setup, rather than lazily
        // on the first `amgettuple` call — the loud backstop if a
        // plan with every alternative disabled picks this index
        // anyway.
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
        // Forced or chosen, a scan of an index this build cannot read
        // is an error, not a wrong answer.
        let idx = Index::from_raw(index);
        refuse_unservable(idx, &metapage::read(idx));
        // A plain `Box::into_raw` would be invisible to Postgres's
        // memory-context machinery: a scan that errors out mid-way
        // rather than reaching `amendscan` would leak the
        // state for the rest of the backend's life.
        // `leak_and_drop_on_delete` instead registers a reset
        // callback on the context active right now (at most
        // query/portal lifetime) that runs the state's `Drop`
        // the moment that context is reset or deleted, on
        // *any* exit path. See `amendscan` below for why
        // it must not also free this.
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
        // The filter-column equality scankey arrives here — copied
        // into the scan's own keyData exactly like the orderbys
        // below, so a nested-loop rescan with fresh parameter values
        // re-filters correctly;
        // `engine::scan::filter::extract_filter` decodes it
        // on the next amgettuple.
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
        // The scan never hands Postgres an order-by value to reorder
        // against: its own sort is exact for whatever subset it
        // returns (`engine::scan`'s module docstring).
        (*scan).xs_recheckorderby = false;
        true
    }
}

/// Deliberately does nothing: `ambeginscan` allocates the scan state
/// via `PgMemoryContexts::leak_and_drop_on_delete`, which already
/// drops it when the memory context it was allocated in is reset or
/// deleted — including on a mid-scan `ERROR` that skips this function
/// entirely. Also `Box::from_raw`-ing and dropping `(*scan).opaque`
/// here, on top of that, would double-free it once that same reset
/// callback later fires on the ordinary (non-error) path too.
#[pg_guard]
unsafe extern "C-unwind" fn amendscan(_scan: pg_sys::IndexScanDesc) {}
