//! `amcostestimate`: reads the planner's path into a [`PlannedPath`],
//! prices it ([`price`], safe) and writes the result back.

use pgrx::prelude::*;

use crate::engine::{
    buffer::OpenIndex, cost::PlannerCosts, filter::FilterKind,
    metapage, scan::plan::ScanMode,
};
use crate::gucs;

/// What `amcostestimate` needs of the planner's index path, read
/// once; [`PlannedPath::key_value`] and
/// [`PlannedPath::pages_fetched`] go back to the planner's state,
/// which `'a` keeps it from outliving.
pub(super) struct PlannedPath<'a> {
    planner: std::marker::PhantomData<&'a pg_sys::PlannerInfo>,
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    /// The path has exactly one order-by operator. Without one it is
    /// a bare `WHERE tenant = 5`, which this index cannot serve (rows
    /// with a NULL vector are not in it); with two it is an `ORDER
    /// BY` of two distances, and a scan takes one.
    one_order_by: bool,
    index_oid: pg_sys::Oid,
    /// The path pushes a key on the filter column.
    pushed_key: bool,
    /// [`stops_early`].
    stops_early: bool,
    planner_rows: f64,
    /// The share of the table's rows the planner expects to pass the
    /// path's quals, a join clause it pushes included.
    qualifying_fraction: f64,
    heap_pages: pg_sys::BlockNumber,
    index_pages: f64,
}

impl<'a> PlannedPath<'a> {
    /// # Safety
    /// `root` and `path` are what Postgres handed `amcostestimate`,
    /// valid for `'a`.
    unsafe fn from_raw(
        root: *mut pg_sys::PlannerInfo,
        path: *mut pg_sys::IndexPath,
    ) -> Self {
        // SAFETY: the caller's.
        unsafe {
            let indexinfo = (*path).indexinfo;
            let rel = (*indexinfo).rel;
            let pushed_key = !(*path).indexclauses.is_null();
            PlannedPath {
                planner: std::marker::PhantomData,
                root,
                path,
                one_order_by: pg_sys::list_length(
                    (*path).indexorderbys,
                ) == 1,
                index_oid: (*indexinfo).indexoid,
                pushed_key,
                stops_early: stops_early(root),
                planner_rows: (*rel).tuples,
                // `cost_index` sets the path's rows first.
                qualifying_fraction:
                    crate::engine::cost::qualifying_fraction(
                        (*rel).tuples,
                        (*path).path.rows,
                    ),
                heap_pages: (*rel).pages,
                index_pages: (*indexinfo).pages as f64,
            }
        }
    }

    /// The pushed key's value when the planner can see it
    /// ([`planned_key_value`]); walked only for a path that can use
    /// it, as the planner asks many times per statement.
    fn key_value(&self) -> Option<i64> {
        // SAFETY: the planner's path `from_raw` was handed, alive for
        // the `amcostestimate` call.
        self.pushed_key
            .then(|| unsafe { planned_key_value(self.path) })
            .flatten()
    }

    /// The share of the table's rows the planner expects to match
    /// the pushed key, 1 without one: by its own statistics, as
    /// [`Self::qualifying_fraction`] is, so the two compare. A
    /// generic plan's `Param` has one too.
    fn key_fraction(&self) -> f64 {
        if !self.pushed_key {
            return 1.0;
        }

        // SAFETY: the planner state `from_raw` was handed, alive for
        // the `amcostestimate` call; the clauses are the path's own.
        unsafe {
            pg_sys::clauselist_selectivity(
                self.root,
                pg_sys::get_quals_from_indexclauses(
                    (*self.path).indexclauses,
                ),
                (*(*(*self.path).indexinfo).rel).relid as i32,
                pg_sys::JoinType::JOIN_INNER,
                std::ptr::null_mut(),
            )
        }
    }

    /// Page reads `fetches` random heap fetches cost with caching, as
    /// `genericcostestimate` estimates (Mackert–Lohman).
    fn pages_fetched(
        &self,
        fetches: f64,
    ) -> f64 {
        // SAFETY: the planner state `from_raw` was handed, alive for
        // the `amcostestimate` call.
        unsafe {
            pg_sys::index_pages_fetched(
                fetches,
                self.heap_pages,
                self.index_pages,
                self.root,
            )
        }
    }
}

/// What [`price`] decided.
#[derive(Debug, PartialEq)]
pub(super) enum Priced {
    /// Never pick this path (`disable_cost` and a disabled node).
    Disabled,
    Cost {
        startup: f64,
        total: f64,
        pages: f64,
        selectivity: f64,
    },
}

/// Bytes per component of `index`'s column: 2 for `halfvec`, else
/// 4 (`vector`).
fn indexed_component_bytes(index: pg_sys::Oid) -> u32 {
    if crate::vector::indexes_halfvec(index) {
        2
    } else {
        4
    }
}

/// Cost from `engine::cost`'s model: probed pages, scoring and the
/// rescore's heap fetches (Mackert–Lohman), lowered where a seqscan's
/// detoasts go unpriced (`engine::cost`).
///
/// A scan of lists ends before the table does
/// (`cubelet.max_scan_tuples`, or its one batch), so for a query
/// that does not stop first ([`stops_early`]) it costs more than any
/// sort. Not disabled: `enable_seqscan = off` still picks it. A flat
/// index and mode L return every match.
///
/// Disabled for `cubelet.am_enabled = off`, a zero-block index and a
/// path without exactly one order-by operator; `ambeginscan` refuses
/// such a scan if every other path is disabled too.
fn price(path: &PlannedPath<'_>) -> Priced {
    if !gucs::AM_ENABLED.get() || !path.one_order_by {
        return Priced::Disabled;
    }
    let Some(open) = OpenIndex::open(
        path.index_oid,
        pg_sys::AccessShareLock as pg_sys::LOCKMODE,
    ) else {
        return Priced::Disabled;
    };
    let index = open.index();
    if index.n_blocks() == 0 {
        // No metapage yet (mid-DDL): never guess.
        return Priced::Disabled;
    }
    let meta = metapage::read(index);
    let null_fraction = crate::pg::null_fraction(
        index.table_oid(),
        index.vector_attnum(),
    )
    .unwrap_or(0.0);
    // An unseen key is priced as matching every row, in the mode
    // the scan runs. A flat index needs no estimate (`cost::plan`).
    let planned =
        (path.pushed_key && meta.has_filter() && !meta.is_flat())
            .then(|| {
                crate::engine::scan::plan::filtered_mode(
                    index,
                    &meta,
                    path.key_value(),
                )
            });
    drop(open);

    let plan = crate::engine::cost::plan(
        &meta,
        path.planner_rows,
        path.pushed_key,
        planned,
    );
    let inputs = crate::engine::cost::inputs(
        &meta,
        &plan,
        indexed_component_bytes(path.index_oid),
        &crate::engine::cost::Heap {
            pages: path.heap_pages as f64,
            qualifying_fraction: path.qualifying_fraction,
            key_fraction: path.key_fraction(),
            null_fraction,
        },
        path.pages_fetched(plan.rescored_rows()),
    );
    let (startup, mut total, pages) =
        crate::engine::cost::estimate(&inputs, &planner_costs());
    let returns_every_match = meta.is_flat()
        || planned.is_some_and(|key| key.mode == ScanMode::L);
    if !path.stops_early && !returns_every_match {
        // SAFETY: reads a backend global.
        total += unsafe { pg_sys::disable_cost };
    }

    Priced::Cost {
        startup,
        total,
        pages,
        selectivity: plan.selectivity,
    }
}

/// The planner's cost GUCs.
fn planner_costs() -> PlannerCosts {
    // SAFETY: reads backend globals.
    unsafe {
        PlannerCosts {
            seq_page: pg_sys::seq_page_cost,
            random_page: pg_sys::random_page_cost,
            cpu_tuple: pg_sys::cpu_tuple_cost,
            cpu_index_tuple: pg_sys::cpu_index_tuple_cost,
            cpu_operator: pg_sys::cpu_operator_cost,
        }
    }
}

#[pg_guard]
// Postgres's amcostestimate_function C signature, not ours to shrink
#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "C-unwind" fn amcostestimate(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    _loop_count: f64,
    index_startup_cost: *mut pg_sys::Cost,
    index_total_cost: *mut pg_sys::Cost,
    index_selectivity: *mut pg_sys::Selectivity,
    index_correlation: *mut f64,
    index_pages: *mut f64,
) {
    // SAFETY: Postgres hands `amcostestimate` its planner state.
    let planned = unsafe { PlannedPath::from_raw(root, path) };
    let priced = price(&planned);

    // SAFETY: Postgres hands `amcostestimate` its output pointers and
    // path.
    unsafe {
        *index_selectivity = 1.0;
        *index_correlation = 0.0;
        *index_pages = 0.0;
        match priced {
            Priced::Disabled => {
                *index_startup_cost = pg_sys::disable_cost;
                *index_total_cost = pg_sys::disable_cost;
                // The planner counts disabled nodes ahead of cost:
                // only this keeps the path behind a disabled seqscan.
                (*path).path.disabled_nodes += 1;
            }
            Priced::Cost {
                startup,
                total,
                pages,
                selectivity,
            } => {
                *index_startup_cost = startup;
                *index_total_cost = total;
                *index_pages = pages;
                *index_selectivity = selectivity;
            }
        }
    }
}

/// Whether the query takes the scan's first rows and stops: it has a
/// `LIMIT` (a parameter's too), an outer query's that the planner
/// passes down, or a cursor, and nothing between that and the scan
/// reads all of its input first; or it filters on a window's running
/// rank. In doubt `false`, which costs time and no rows.
///
/// # Safety
/// `root` is the planner's state of a query with an index path.
unsafe fn stops_early(root: *mut pg_sys::PlannerInfo) -> bool {
    // What `make_subplan` plans `IN`, `ANY` and `ALL` for, though a
    // hashed one is read to its end.
    const ANY_SUBLINK_FRACTION: f64 = 0.5;

    // SAFETY: the caller's; the lists are the planner's own.
    unsafe {
        if stops_by_rank(&*(*root).parse) {
            return true;
        }
        let fraction = (*root).tuple_fraction;
        if fraction <= 0.0 || reads_all_first(root) {
            return false;
        }

        // Without a `LIMIT` of its own the fraction is from outside.
        // The planner passes down none through a join, a sort, a
        // `DISTINCT`, an aggregate or a CTE.
        let mut level = root;
        while (*(*level).parse).limitCount.is_null() {
            let outer = (*level).parent_root;
            if outer.is_null() {
                break;
            }
            let query = &*(*outer).parse;
            if fraction == ANY_SUBLINK_FRACTION
                || query.hasWindowFuncs
                || !query.setOperations.is_null()
            {
                return false;
            }
            level = outer;
        }

        true
    }
}

/// Whether an aggregate, a window or a sort of `root`'s query level
/// reads every row of an index path before it returns one.
///
/// # Safety
/// As [`stops_early`].
unsafe fn reads_all_first(root: *mut pg_sys::PlannerInfo) -> bool {
    // SAFETY: the caller's; the lists are the planner's own.
    unsafe {
        let query = &*(*root).parse;
        let grouped = !query.groupClause.is_null();
        if !query.groupingSets.is_null()
            || query.hasAggs && !grouped
            || query.hasWindowFuncs
                && (grouped || window_reads_ahead(query))
        {
            return true;
        }
        if !grouped && !query.hasWindowFuncs {
            return false;
        }
        if !query.distinctClause.is_null() {
            return true;
        }
        let input = if grouped {
            (*root).group_pathkeys
        } else {
            (*root).window_pathkeys
        };
        if input.is_null() {
            // A window without an order keeps the result's.
            return false;
        }

        // The scan's order is the groups' or the window's: another
        // one for the result is a sort above them. One that only
        // begins alike is an incremental sort, and the window's own
        // rank begins with the scan's first rows.
        let first = |keys: *mut pg_sys::List| {
            pgrx::PgList::<pg_sys::PathKey>::from_pg(keys).head()
        };

        first((*root).sort_pathkeys).is_some_and(|key| {
            Some(key) != first(input)
                && !(query.hasWindowFuncs && is_rank(query, key))
        })
    }
}

/// Whether `query`'s windows need more than the rows up to the one
/// they are at: a frame to the end of the partition, as without an
/// `ORDER BY` unless it goes by rows, or a second window, which may
/// sort again.
///
/// # Safety
/// `query` has a window function and is the planner's.
unsafe fn window_reads_ahead(query: &pg_sys::Query) -> bool {
    // SAFETY: the caller's.
    unsafe { sole_window(query) }.is_none_or(|window| {
        let frame = window.frameOptions as u32;

        frame & pg_sys::FRAMEOPTION_END_UNBOUNDED_FOLLOWING != 0
            || window.orderClause.is_null()
                && frame & pg_sys::FRAMEOPTION_ROWS == 0
    })
}

/// `query`'s window if it has no other.
///
/// # Safety
/// `query` is the planner's.
unsafe fn sole_window(
    query: &pg_sys::Query
) -> Option<&pg_sys::WindowClause> {
    // SAFETY: the caller's: a list of window clauses, which live as
    // long as the query.
    unsafe {
        let windows = pgrx::PgList::<pg_sys::WindowClause>::from_pg(
            query.windowClause,
        );

        (windows.len() == 1)
            .then(|| windows.head().map(|window| &*window))
            .flatten()
    }
}

/// Whether `key` orders by the rank `query`'s sole window gives its
/// rows, ascending: the rows in the window's own order.
///
/// # Safety
/// `query` and `key` are the planner's.
unsafe fn is_rank(
    query: &pg_sys::Query,
    key: *mut pg_sys::PathKey,
) -> bool {
    const RANKS: [u32; 3] = [
        pg_sys::F_ROW_NUMBER,
        pg_sys::F_RANK_,
        pg_sys::F_DENSE_RANK_,
    ];

    // SAFETY: the caller's; a sort key's class has the expression it
    // was made of.
    unsafe {
        let whole = sole_window(query)
            .is_some_and(|window| window.partitionClause.is_null());
        let ascends =
            (*key).pk_cmptype == pg_sys::CompareType::COMPARE_LT;
        let members =
            pgrx::PgList::<pg_sys::EquivalenceMember>::from_pg(
                (*(*key).pk_eclass).ec_members,
            );

        whole
            && ascends
            && members.iter_ptr().any(|member| {
                window_func((*member).em_expr.cast()).is_some_and(
                    |func| RANKS.contains(&func.winfnoid.to_u32()),
                )
            })
    }
}

/// Whether `query`'s sole window stops at a row: an outer query's
/// `rank <= 10`, which Postgres hands down to it. It gives a window
/// one only for what rises or falls along it.
///
/// # Safety
/// `query` is the planner's.
unsafe fn stops_by_rank(query: &pg_sys::Query) -> bool {
    // SAFETY: the caller's.
    unsafe {
        sole_window(query)
            .is_some_and(|window| window.partitionClause.is_null())
            && !query.hasAggs
            && query.groupClause.is_null()
            && pgrx::PgList::<pg_sys::TargetEntry>::from_pg(
                query.targetList,
            )
            .iter_ptr()
            .any(|entry| {
                window_func((*entry).expr.cast())
                    .is_some_and(|func| !func.runCondition.is_null())
            })
    }
}

/// `node` as a window function's call.
///
/// # Safety
/// `node` is null or a planner's node.
unsafe fn window_func<'a>(
    node: *mut pg_sys::Node
) -> Option<&'a pg_sys::WindowFunc> {
    use pg_sys::PgNode;

    // SAFETY: the caller's; the tag says what it is.
    unsafe {
        (!node.is_null()
            && pg_sys::Node::is_a_ptr(
                node,
                pg_sys::NodeTag::T_WindowFunc,
            ))
        .then(|| &*node.cast::<pg_sys::WindowFunc>())
    }
}

/// The key value the planner can see, for the sketch: every clause
/// compares the filter column with one non-NULL `Const`. `None`
/// otherwise (a generic plan's `Param`, two values), which prices the
/// key as matching every row.
///
/// # Safety
/// `path` is the planner's index path.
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
                let kind = FilterKind::from_type((*konst).consttype)?;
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
