use pgrx::PgSqlErrorCode;

/// Raises a Postgres ERROR with an explicit SQLSTATE and optional DETAIL/HINT:
/// `error!()` is always XX000, and `ereport!()` takes a DETAIL but no HINT.
pub(crate) fn error_with_code(
    code: PgSqlErrorCode,
    message: impl Into<String>,
    detail: Option<&str>,
    hint: Option<&str>,
) -> ! {
    let mut report =
        pgrx::pg_sys::panic::ErrorReport::new(code, message.into(), pgrx::function_name!());
    if let Some(detail) = detail {
        report = report.set_detail(detail);
    }
    if let Some(hint) = hint {
        report = report.set_hint(hint);
    }
    report.report(pgrx::PgLogLevel::ERROR);
    unreachable!()
}
