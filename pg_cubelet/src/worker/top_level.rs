//! Statements the worker runs as a client's top-level statement
//! would run, outside any function or transaction block: its route
//! to `REINDEX CONCURRENTLY` (`maintain::concurrent`).

use std::panic::AssertUnwindSafe;

use pgrx::{PgList, pg_sys};

use crate::{
    guard::{self, Caught},
    pg::DbText,
};

/// Runs the utility statement `sql` as `role` the way
/// `exec_simple_query` runs a client's: in an unnamed portal,
/// outside a transaction block, so `CONCURRENTLY` works and event
/// triggers fire. Call it outside a transaction. An ERROR comes
/// back as `Err`, its transaction aborted.
pub(crate) fn run_top_level(
    sql: &DbText,
    role: pg_sys::Oid,
) -> Result<(), Caught> {
    run_top_level_if(sql, role, || true).map(|_| ())
}

/// [`run_top_level`] if `ready`, which runs as the worker in the
/// statement's first transaction: what it locks, the statement finds
/// so. It has no snapshot yet. Whether the statement ran.
pub(crate) fn run_top_level_if(
    sql: &DbText,
    role: pg_sys::Oid,
    ready: impl FnOnce() -> bool,
) -> Result<bool, Caught> {
    let sql = sql.as_c_str();
    let mut user = pg_sys::InvalidOid;
    let mut security = 0;
    // SAFETY: reads backend globals and creates a context under
    // `TopMemoryContext`, deleted below.
    let context = unsafe {
        pg_sys::GetUserIdAndSecContext(&mut user, &mut security);
        pg_sys::AllocSetContextCreateInternal(
            pg_sys::TopMemoryContext,
            c"pg_cubelet top-level statement".as_ptr(),
            pg_sys::ALLOCSET_DEFAULT_MINSIZE as usize,
            pg_sys::ALLOCSET_DEFAULT_INITSIZE as usize,
            pg_sys::ALLOCSET_DEFAULT_MAXSIZE as usize,
        )
    };
    let outcome = guard::caught(AssertUnwindSafe(|| {
        // SAFETY: `exec_simple_query`'s steps. The plan lives in
        // `context` (its `MessageContext`), which outlasts the
        // transactions a CONCURRENTLY statement commits, as does
        // the active portal.
        unsafe {
            pg_sys::SetCurrentStatementStartTimestamp();
            pg_sys::StartTransactionCommand();
            pg_sys::MemoryContextSwitchTo(context);
            pg_sys::pgstat_report_activity(
                pg_sys::BackendState::STATE_RUNNING,
                sql.as_ptr(),
            );
            if !ready() {
                pg_sys::CommitTransactionCommand();

                return false;
            }
            // As `SET ROLE` would: a security flag must not span
            // the transactions the statement starts.
            pg_sys::SetUserIdAndSecContext(role, security);
            let parsed = pg_sys::pg_parse_query(sql.as_ptr());
            let raw = PgList::<pg_sys::RawStmt>::from_pg(parsed)
                .get_ptr(0)
                .expect("pg_cubelet: no statement parsed");
            let tag = pg_sys::CreateCommandTag((*raw).stmt);
            let queries = pg_sys::pg_analyze_and_rewrite_fixedparams(
                raw,
                sql.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            );
            let plans = pg_sys::pg_plan_queries(
                queries,
                sql.as_ptr(),
                pg_sys::CURSOR_OPT_PARALLEL_OK as i32,
                std::ptr::null_mut(),
            );
            let portal =
                pg_sys::CreatePortal(c"".as_ptr(), true, true);
            (*portal).visible = false;
            pg_sys::PortalDefineQuery(
                portal,
                std::ptr::null(),
                sql.as_ptr(),
                tag,
                plans,
                std::ptr::null_mut(),
            );
            pg_sys::PortalStart(
                portal,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            );
            let none = pg_sys::CreateDestReceiver(
                pg_sys::CommandDest::DestNone,
            );
            pg_sys::PortalRun(
                portal,
                pg_sys::FETCH_ALL as std::ffi::c_long,
                true,
                none,
                none,
                std::ptr::null_mut(),
            );
            pg_sys::PortalDrop(portal, false);
            pg_sys::SetUserIdAndSecContext(user, security);
            pg_sys::CommitTransactionCommand();

            true
        }
    }));
    // SAFETY: ends whichever transaction the ERROR interrupted and,
    // as `PostgresMain` does, drops the portal an abort keeps once
    // the statement has committed (it points into `context`). Then
    // restores the identity: the abort restores the one that
    // transaction began with, which may be `role`.
    unsafe {
        if outcome.is_err() {
            pg_sys::AbortCurrentTransaction();
            pg_sys::PortalErrorCleanup();
            pg_sys::SetUserIdAndSecContext(user, security);
        }
        pg_sys::pgstat_report_activity(
            pg_sys::BackendState::STATE_IDLE,
            std::ptr::null(),
        );
        pg_sys::MemoryContextSwitchTo(pg_sys::TopMemoryContext);
        pg_sys::MemoryContextDelete(context);
    }

    outcome
}
