#![forbid(unsafe_code)]

use pgrx::PgSqlErrorCode;

use crate::engine::buffer::Index;

/// A Postgres ERROR with a real SQLSTATE: the message says what is
/// wrong, the HINT the next SQL to run. `error!()` (XX000) is for
/// can't-happen internal errors only.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// 22003: a component outside what `precision` holds.
    out_of_range => ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE,
    /// 55000: indexed, but in the wrong state.
    wrong_state => ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
    /// 0A000: a combination pg_cubelet refuses by design.
    unsupported => ERRCODE_FEATURE_NOT_SUPPORTED,
    /// 42501: must own, missing privilege.
    no_privilege => ERRCODE_INSUFFICIENT_PRIVILEGE,
    /// 54000: dimension or row-count caps.
    limit => ERRCODE_PROGRAM_LIMIT_EXCEEDED,
    /// XX002: a native index page the reader cannot trust.
    corrupt_index => ERRCODE_INDEX_CORRUPTED,
}

/// `REINDEX INDEX <name>` for `index`, the HINT of every
/// unreadable-index error.
pub(crate) fn reindex_hint(index: Index) -> String {
    reindex_command(index.schema().as_deref(), &index.name())
}

/// `REINDEX INDEX` of `name`, qualified unless the schema is gone.
pub(crate) fn reindex_command(
    schema: Option<&str>,
    name: &str,
) -> String {
    format!("REINDEX INDEX {}", qualified(schema, name))
}

/// `index`'s name for SQL, qualified unless the schema is gone.
pub(crate) fn index_sql_name(index: Index) -> String {
    qualified(index.schema().as_deref(), &index.name())
}

/// `name`, qualified by `schema` if given, quoted for SQL.
pub(crate) fn qualified(
    schema: Option<&str>,
    name: &str,
) -> String {
    match schema {
        Some(schema) => {
            pgrx::spi::quote_qualified_identifier(schema, name)
        }
        None => pgrx::spi::quote_identifier(name),
    }
}

/// XX002 for a native index page the reader cannot trust.
pub(crate) fn corrupt_index_error(
    index: Index,
    message: String,
) -> ! {
    corrupt_index(message).hint(reindex_hint(index)).raise()
}

macro_rules! corrupt {
    ($index:expr, $($arg:tt)+) => {
        $crate::errors::corrupt_index_error($index, format!($($arg)+))
    };
}
pub(crate) use corrupt;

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
