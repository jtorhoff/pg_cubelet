//! Subtransactions around SQL whose ERROR must not take the
//! surrounding transaction down: the maintenance steps
//! (`crate::maintain`), the build's read of a `calibration_queries`
//! table and the `parse_ident` of its name
//! (`engine::calibration_queries`) and `cubelet.doctor`'s index
//! listing.
//! [`isolated`] confines an ERROR to its step ([`isolated_unless`]:
//! or raises it again); [`rolled_back_caught`] runs one read, gives
//! its locks back and hands an ERROR back as an answer
//! ([`rolled_back_caught_unless`]: or raises it again).
//! [`caught`] only catches: the caller rolls back the transaction, or
//! a subtransaction around it.

use std::panic::UnwindSafe;

use pgrx::{
    PgSqlErrorCode, PgTryBuilder, pg_sys,
    pg_sys::submodules::panic::CaughtError,
};

/// A Postgres ERROR (or panic) caught at a subtransaction boundary.
#[derive(Debug, Clone)]
pub(crate) struct Caught {
    pub(crate) message: String,
    /// Whether the same step can succeed later without anyone
    /// changing anything.
    pub(crate) transient: bool,
    pub(crate) code: PgSqlErrorCode,
    pub(crate) hint: Option<String>,
    pub(crate) detail: Option<String>,
}

/// The five-character SQLSTATE of `code`.
pub(crate) fn sqlstate(code: PgSqlErrorCode) -> String {
    let packed = code as i32;
    let digit = |at: u32| {
        (((packed >> (6 * at)) & 0x3F) as u8 + b'0') as char
    };

    (0..5).map(digit).collect()
}

/// [`Caught::ends_the_call`] by SQLSTATE.
fn ends_the_call(sqlstate: &str) -> bool {
    sqlstate == "57014"
        || (sqlstate.starts_with("57P") && sqlstate != "57P03")
}

/// Deadlocks and serialization failures (class 40), exhausted
/// resources (class 53), I/O and system errors (class 58), connection
/// errors (class 08), a lock that was not available (55P03),
/// a cancelled statement (57014) and a server that cannot accept work
/// now (57P03) say nothing about the data.
fn is_transient(sqlstate: &str) -> bool {
    ["08", "40", "53", "58"]
        .iter()
        .any(|class| sqlstate.starts_with(class))
        || matches!(sqlstate, "55P03" | "57014" | "57P03")
}

impl Caught {
    fn new(error: &CaughtError) -> Self {
        let report = match error {
            CaughtError::PostgresError(e)
            | CaughtError::ErrorReport(e)
            | CaughtError::RustPanic { ereport: e, .. } => e,
        };

        let code = report.sql_error_code();

        Self {
            message: report.message().to_string(),
            transient: is_transient(&sqlstate(code)),
            code,
            hint: report.hint().map(str::to_string),
            detail: report.detail().map(str::to_string),
        }
    }

    /// A cancel, which a statement timeout is too, or a termination
    /// (57P01, 57P02, 57P04, 57P05; not 57P03, which says only "try
    /// later"): an error that ends the call, not a step's failure.
    pub(crate) fn ends_the_call(&self) -> bool {
        ends_the_call(&sqlstate(self.code))
    }
}

struct Frame {
    context: pg_sys::MemoryContext,
    owner: pg_sys::ResourceOwner,
}

/// Starts a subtransaction like plpgsql does for a `BEGIN ...
/// EXCEPTION` block.
fn begin() -> Frame {
    // SAFETY: backend globals, and a subtransaction `end` closes on
    // this thread.
    unsafe {
        let frame = Frame {
            context: pg_sys::CurrentMemoryContext,
            owner: pg_sys::CurrentResourceOwner,
        };
        pg_sys::BeginInternalSubTransaction(std::ptr::null());
        // The body's allocations belong in the caller's context, not
        // the subtransaction's.
        pg_sys::MemoryContextSwitchTo(frame.context);
        frame
    }
}

fn end(
    frame: Frame,
    commit: bool,
) {
    // SAFETY: closes the subtransaction `begin` opened, restoring its
    // context and resource owner.
    unsafe {
        if commit {
            pg_sys::ReleaseCurrentSubTransaction();
        } else {
            pg_sys::RollbackAndReleaseCurrentSubTransaction();
        }
        pg_sys::MemoryContextSwitchTo(frame.context);
        pg_sys::CurrentResourceOwner = frame.owner;
    }
}

/// Runs `body` in a subtransaction. An ERROR inside rolls everything
/// `body` wrote back and comes out as `Err`; otherwise the
/// subtransaction commits into the surrounding transaction.
pub(crate) fn isolated<T>(
    body: impl FnOnce() -> T + UnwindSafe
) -> Result<T, Caught> {
    let frame = begin();
    let result = caught(body);
    end(frame, result.is_ok());

    result
}

/// Runs `body`, which must only read, in a subtransaction that is
/// always rolled back, which releases the locks it took (a
/// statement's locks otherwise live to the end of the transaction).
/// An ERROR comes out as `Err` after the rollback; nothing is raised.
#[cfg(feature = "pg_test")]
pub(crate) fn rolled_back_caught<T>(
    body: impl FnOnce() -> T + UnwindSafe
) -> Result<T, Caught> {
    let frame = begin();
    let result = caught(body);
    end(frame, false);

    result
}

/// Runs `body` and hands an ERROR back as `Err`, with no
/// subtransaction of its own: after one the caller must roll back
/// the transaction, or a subtransaction around the call.
pub(crate) fn caught<T>(
    body: impl FnOnce() -> T + UnwindSafe
) -> Result<T, Caught> {
    PgTryBuilder::new(|| Ok(body()))
        .catch_others(|caught| Err(Caught::new(&caught)))
        .execute()
}

/// [`rolled_back_caught`], except that an ERROR `raise` picks is
/// raised again after the rollback, unchanged: its detail, hint and
/// context included. In a build or a VACUUM the progress report,
/// which a rollback ends, begins again.
pub(crate) fn rolled_back_caught_unless<T>(
    body: impl FnOnce() -> T + UnwindSafe,
    raise: impl Fn(&Caught) -> bool,
) -> Result<T, Caught> {
    caught_unless(body, raise, false)
}

/// [`isolated`], except that an ERROR `raise` picks is raised again
/// after the rollback, unchanged. For a build or a VACUUM: a rollback
/// ends its progress report (`AbortSubTransaction`), a commit does
/// not, and a report that was ended begins again.
pub(crate) fn isolated_unless<T>(
    body: impl FnOnce() -> T + UnwindSafe,
    raise: impl Fn(&Caught) -> bool,
) -> Result<T, Caught> {
    caught_unless(body, raise, true)
}

/// Runs `body` in a subtransaction that commits only if `commit`
/// and `body` raised nothing; an ERROR `raise` picks is raised
/// again after the rollback.
fn caught_unless<T>(
    body: impl FnOnce() -> T + UnwindSafe,
    raise: impl Fn(&Caught) -> bool,
    commit: bool,
) -> Result<T, Caught> {
    // A rollback ends the report: this one, or one in `body` (a
    // function's EXCEPTION block), which leaves only the one before.
    let before = crate::pg::Progress::now();
    let frame = begin();
    let result = PgTryBuilder::new(|| Ok(body()))
        .catch_others(|error| Err(Box::new(error)))
        .execute();
    // As late as this: a parallel VACUUM's workers count in it too.
    let progress = crate::pg::Progress::now().or(before);
    end(frame, commit && result.is_ok());
    let result = result.map_err(|error| {
        let caught = Caught::new(&error);
        if raise(&caught) {
            (*error).rethrow();
        }

        caught
    });
    if crate::pg::Progress::now().is_none()
        && let Some(progress) = progress
    {
        progress.begin_again();
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_cancel_or_a_termination_ends_the_call() {
        for ends in ["57014", "57P01", "57P02", "57P04", "57P05"] {
            assert!(ends_the_call(ends), "{ends}");
        }
        for goes_on in
            ["57P03", "57000", "40001", "22000", "55P03", "XX000"]
        {
            assert!(!ends_the_call(goes_on), "{goes_on}");
        }
    }

    #[test]
    fn the_classes_that_say_nothing_about_the_data_are_transient() {
        for transient in [
            "40001", "40P01", "53200", "53300", "55P03", "57014",
            "57P03", "58030", "58P01", "08006",
        ] {
            assert!(is_transient(transient), "{transient}");
        }

        for permanent in [
            "22003", "22P02", "42703", "42P01", "XX000", "23505",
            "57P01",
        ] {
            assert!(!is_transient(permanent), "{permanent}");
        }
    }

    #[test]
    fn a_sqlstate_unpacks_to_its_five_characters() {
        assert_eq!(
            sqlstate(
                PgSqlErrorCode::ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE
            ),
            "22003"
        );
        assert_eq!(
            sqlstate(PgSqlErrorCode::ERRCODE_T_R_DEADLOCK_DETECTED),
            "40P01"
        );
        assert_eq!(
            sqlstate(PgSqlErrorCode::ERRCODE_INTERNAL_ERROR),
            "XX000"
        );
    }
}
