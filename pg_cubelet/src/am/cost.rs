//! `amcostestimate`: reads the planner's path into a [`PlannedPath`],
//! prices it ([`price`], safe) and writes the result back.

use pgrx::prelude::*;

use crate::engine::{
    buffer::OpenIndex, cost::PlannerCosts, filter::FilterKind,
    metapage,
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
    let (startup, total, pages) =
        crate::engine::cost::estimate(&inputs, &planner_costs());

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
