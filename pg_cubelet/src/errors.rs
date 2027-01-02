#![forbid(unsafe_code)]

use pgrx::PgSqlErrorCode;

use crate::spi::format_sql;

/// A Postgres ERROR with a real SQLSTATE: the message says what is
/// wrong, the HINT the next SQL to run. `error!()` (XX000) is for
/// can't-happen internal errors only.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use = "raise it: .raise()"]
pub(crate) struct SqlError {
    pub(crate) code: PgSqlErrorCode,
    pub(crate) message: String,
    pub(crate) detail: Option<String>,
    pub(crate) hint: Option<String>,
}

impl SqlError {
    pub(crate) fn new(
        code: PgSqlErrorCode,
        message: impl Into<String>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            detail: None,
            hint: None,
        }
    }

    pub(crate) fn hint(
        mut self,
        hint: impl Into<String>,
    ) -> Self {
        self.hint = Some(hint.into());

        self
    }

    pub(crate) fn raise(self) -> ! {
        error_with_code(
            self.code,
            self.message,
            self.detail.as_deref(),
            self.hint.as_deref(),
        )
    }
}

macro_rules! shorthand {
    ($($(#[$doc:meta])* $name:ident => $code:ident,)*) => {$(
        $(#[$doc])*
        pub(crate) fn $name(message: impl Into<String>) -> SqlError {
            SqlError::new(PgSqlErrorCode::$code, message)
        }
    )*};
}

shorthand! {
    /// 22023: bad argument value, shape or unknown name.
    invalid => ERRCODE_INVALID_PARAMETER_VALUE,
    /// 22000: vector content (non-finite component, dimension
    /// mismatch).
    bad_data => ERRCODE_DATA_EXCEPTION,
    /// 55000: indexed, but in the wrong state.
    wrong_state => ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
    /// 42703: a column the call names is not on the table.
    undefined_column => ERRCODE_UNDEFINED_COLUMN,
    /// 42804: a column of a type the index cannot take.
    wrong_type => ERRCODE_DATATYPE_MISMATCH,
    /// 0A000: a combination pg_cubelet refuses by design.
    unsupported => ERRCODE_FEATURE_NOT_SUPPORTED,
    /// 42501: must own, missing privilege.
    no_privilege => ERRCODE_INSUFFICIENT_PRIVILEGE,
    /// 54000: dimension or row-count caps.
    limit => ERRCODE_PROGRAM_LIMIT_EXCEEDED,
    /// XX002: a native index page the reader cannot trust.
    corrupt_index => ERRCODE_INDEX_CORRUPTED,
}

/// Before a hint's SQL that reads a user's table: its owner may have
/// put a view in its place, whose functions run as the reader.
pub(crate) const AS_ITS_OWNER: &str =
    "Connect as the table's owner, not as a superuser, and run:";

/// `REINDEX INDEX` of `name`, qualified unless the schema is gone.
pub(crate) fn reindex_command(
    schema: Option<&str>,
    name: &str,
) -> String {
    format_sql("REINDEX INDEX %s", &[&qualified(schema, name)])
}

/// `name`, qualified by `schema` if given, quoted for SQL by
/// Postgres.
pub(crate) fn qualified(
    schema: Option<&str>,
    name: &str,
) -> String {
    match schema {
        Some(schema) => format_sql("%I.%I", &[&schema, &name]),
        None => format_sql("%I", &[&name]),
    }
}

/// A NOTICE or WARNING, with an optional DETAIL and HINT: what a
/// build or a DDL step tells the user without failing.
#[must_use = "send it: .notice(), .warning() or .notice_or_warning()"]
pub(crate) struct Notice {
    message: String,
    detail: Option<String>,
    hint: Option<String>,
}

impl Notice {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            detail: None,
            hint: None,
        }
    }

    pub(crate) fn detail(
        mut self,
        detail: impl Into<String>,
    ) -> Self {
        self.detail = Some(detail.into());

        self
    }

    pub(crate) fn hint(
        mut self,
        hint: impl Into<String>,
    ) -> Self {
        self.hint = Some(hint.into());

        self
    }

    /// A NOTICE (00000).
    pub(crate) fn notice(self) {
        self.report(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            pgrx::PgLogLevel::NOTICE,
        );
    }

    /// A WARNING (01000).
    pub(crate) fn warning(self) {
        self.report(
            PgSqlErrorCode::ERRCODE_WARNING,
            pgrx::PgLogLevel::WARNING,
        );
    }

    /// A NOTICE to a client, a WARNING in any other backend (the
    /// `auto_maintain` worker): no client sees a NOTICE there, and
    /// the default `log_min_messages` drops it.
    pub(crate) fn notice_or_warning(self) {
        if crate::pg::is_client_backend() {
            self.notice();
        } else {
            self.warning();
        }
    }

    fn report(
        self,
        code: PgSqlErrorCode,
        level: pgrx::PgLogLevel,
    ) {
        let mut report = pgrx::pg_sys::panic::ErrorReport::new(
            code,
            self.message,
            pgrx::function_name!(),
        );
        if let Some(detail) = self.detail {
            report = report.set_detail(detail);
        }
        if let Some(hint) = self.hint {
            report = report.set_hint(hint);
        }
        report.report(level);
    }
}

/// Raises a Postgres ERROR with an explicit SQLSTATE and optional
/// DETAIL/HINT; see [`SqlError`]: `error!()` is always XX000, and
/// `ereport!()` takes a DETAIL but no HINT.
pub(crate) fn error_with_code(
    code: PgSqlErrorCode,
    message: impl Into<String>,
    detail: Option<&str>,
    hint: Option<&str>,
) -> ! {
    let mut report = pgrx::pg_sys::panic::ErrorReport::new(
        code,
        message.into(),
        pgrx::function_name!(),
    );
    if let Some(detail) = detail {
        report = report.set_detail(detail);
    }
    if let Some(hint) = hint {
        report = report.set_hint(hint);
    }
    report.report(pgrx::PgLogLevel::ERROR);

    unreachable!()
}
