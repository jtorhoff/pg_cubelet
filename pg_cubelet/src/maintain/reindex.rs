//! `cubelet.reindex_native_indexes`: rebuilding the indexes of an
//! older on-disk format.

#![forbid(unsafe_code)]

use std::panic::AssertUnwindSafe;

use pgrx::{prelude::*, spi::Spi};

use super::ACCESS_SHARE;
use crate::{
    engine::{buffer::OpenIndex, metapage},
    errors, guard, pg,
};

/// What `cubelet.reindex_native_indexes` did with one index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reindexed {
    /// Older than this build reads (a dry run reports only that).
    Stale,
    Rebuilt,
    /// Gone since the listing (dropped, renamed, or its schema
    /// dropped).
    Skipped,
}

impl Reindexed {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Stale => "stale",
            Self::Rebuilt => "rebuilt",
            Self::Skipped => "skipped",
        }
    }
}

/// A schema-qualified index name quoted by `quote_ident`, safe to
/// splice into `REINDEX INDEX`; only [`stale_native_indexes`] makes
/// one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QuotedName(String);

impl QuotedName {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// Takes `name` as already quoted.
    #[cfg(feature = "pg_test")]
    pub(crate) fn assume_quoted(name: &str) -> Self {
        Self(name.to_string())
    }
}

/// Implements `cubelet.reindex_native_indexes`: `REINDEX INDEX` of
/// each index of an older format whose table the caller may REINDEX,
/// as the caller, so each is the statement the caller could type.
pub(crate) fn reindex_native_indexes(
    dry_run: bool
) -> Vec<(String, Reindexed)> {
    rebuild_native_indexes(stale_native_indexes(), dry_run)
}

/// The indexes [`reindex_native_indexes`] would rebuild, in name
/// order. Rebuilds follow by minutes, so one can be gone by then.
pub(crate) fn stale_native_indexes() -> Vec<QuotedName> {
    let candidates = native_indexes(Listing::All);

    let caller = pg::current_user();
    let mut listed = Vec::new();
    for (oid, name) in candidates {
        // Same bar as REINDEX itself: ownership of the table, not of
        // the index.
        if !pg::try_index_table(oid)
            .is_some_and(|table| pg::owns_relation(table, caller))
        {
            continue;
        }
        let stale =
            OpenIndex::open(oid, ACCESS_SHARE).is_some_and(|open| {
                metapage::stale_native_format(open.index()).is_some()
            });
        if stale {
            listed.push(name);
        }
    }

    listed
}

/// The indexes the worker rebuilds without being asked
/// (`cubelet.auto_reindex`): any owner's, in name order, of an older
/// format. Skips what a rebuild cannot or need not replace: an
/// invalid or unfinished index (a leftover copy), a temporary one,
/// and one under an `AccessExclusiveLock` (a REINDEX or DDL), which
/// it does not wait for but lists apart ([`Stale::locked`]).
pub(crate) fn stale_for_worker() -> Stale {
    stale_of(Listing::Valid)
}

/// The invalid indexes of an older format that are not
/// temporary: the swapped-out original a `REINDEX CONCURRENTLY`
/// cut short after its swap leaves (`<index>_ccold`), which
/// `schedule::dead_copies` drops once a valid index of its
/// definition replaced it.
pub(crate) fn stale_leftovers() -> Vec<pg_sys::Oid> {
    stale_of(Listing::Invalid).found
}

/// What [`stale_of`] found.
pub(crate) struct Stale {
    /// The indexes of an older format, in name order.
    pub(crate) found: Vec<pg_sys::Oid>,
    /// Indexes it could not read for a lock another command holds,
    /// with their names.
    pub(crate) locked: Vec<(pg_sys::Oid, String)>,
}

/// The indexes of `listing` whose block 0 is of an older format. An
/// index whose block 0 cannot be read is a WARNING and skipped, so
/// one corrupt index does not end the worker's every round; a
/// cancel or a termination is raised again.
fn stale_of(listing: Listing) -> Stale {
    let mut stale = Stale {
        found: Vec::new(),
        locked: Vec::new(),
    };
    for (oid, name) in native_indexes(listing) {
        match peek_stale(oid) {
            None => {
                stale.locked.push((oid, name.as_str().to_string()))
            }
            Some(Ok(true)) => stale.found.push(oid),
            Some(Ok(false)) => {}
            Some(Err(caught)) => {
                warn_unreadable(oid, &name, &caught.message)
            }
        }
    }

    stale
}

/// Whether `index` is still of an older format; `None` if another
/// command locks it or its block 0 cannot be read. A dropped index
/// is not.
pub(crate) fn still_stale(index: pg_sys::Oid) -> Option<bool> {
    peek_stale(index)?.ok()
}

/// Whether `oid`'s block 0 is of an older format, read without
/// waiting on a lock: `None` if another command holds one. A cancel
/// or a termination is raised again.
fn peek_stale(
    oid: pg_sys::Oid
) -> Option<Result<bool, guard::Caught>> {
    const LOCK: pg_sys::LOCKMODE = ACCESS_SHARE;
    if !pg::try_lock_relation(oid, LOCK) {
        return None;
    }
    let peeked = guard::isolated_unless(
        AssertUnwindSafe(|| {
            OpenIndex::open(oid, pg_sys::NoLock as pg_sys::LOCKMODE)
                .is_some_and(|open| {
                    metapage::stale_native_format(open.index())
                        .is_some()
                })
        }),
        guard::Caught::ends_the_call,
    );
    pg::unlock_relation(oid, LOCK);

    Some(peeked)
}

/// A WARNING that `name`'s format cannot be read, once per backend
/// and index: the worker asks every round, several times.
fn warn_unreadable(
    oid: pg_sys::Oid,
    name: &QuotedName,
    message: &str,
) {
    use std::{cell::RefCell, collections::HashSet};
    thread_local! {
        static WARNED: RefCell<HashSet<u32>> =
            RefCell::new(HashSet::new());
    }
    if WARNED.with_borrow_mut(|w| w.insert(oid.to_u32())) {
        warning!(
            "pg_cubelet: reading the format of {} failed: {message}; \
             skipped (cubelet.doctor() lists it)",
            name.as_str()
        );
    }
}

/// Which indexes [`native_indexes`] lists.
#[derive(Clone, Copy)]
enum Listing {
    /// Every one.
    All,
    /// Valid, ready and not temporary: what a rebuild replaces.
    Valid,
    /// Invalid and not temporary: a leftover copy.
    Invalid,
}

impl Listing {
    /// The `indisvalid` listed, `None` for either.
    fn valid(self) -> Option<bool> {
        match self {
            Self::All => None,
            Self::Valid => Some(true),
            Self::Invalid => Some(false),
        }
    }
}

/// Every pg_cubelet index of `listing` with its quoted name, in name
/// order.
fn native_indexes(
    listing: Listing
) -> Vec<(pg_sys::Oid, QuotedName)> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT
                        c.oid,
                        pg_catalog.quote_ident(n.nspname) || '.'
                            || pg_catalog.quote_ident(c.relname)
                            AS name
                    FROM
                        pg_catalog.pg_class AS c
                    JOIN
                        pg_catalog.pg_namespace AS n
                        ON n.oid = c.relnamespace
                    JOIN
                        pg_catalog.pg_am AS a
                        ON a.oid = c.relam
                    JOIN
                        pg_catalog.pg_index AS x
                        ON x.indexrelid = c.oid
                    WHERE
                        a.amname = 'cubelet'
                        AND c.relkind = 'i'
                        AND (
                            $1::BOOLEAN IS NULL
                            OR (
                                -- An unready copy may be empty:
                                -- `peek` skips it, once locked.
                                (x.indisready OR NOT x.indisvalid)
                                AND c.relpersistence <> 't'
                                AND x.indisvalid = $1
                            )
                        )
                    ORDER BY n.nspname, c.relname
                "#,
                None,
                &[listing.valid().into()],
            )
            .expect(
                "pg_cubelet: reindex_native_indexes catalog query \
                 failed",
            )
            .map(|row| {
                (
                    row.get_by_name::<pg_sys::Oid, _>("oid")
                        .expect(
                            "pg_cubelet: reindex_native_indexes oid \
                             read failed",
                        )
                        .expect(
                            "pg_cubelet: pg_class.oid is never NULL",
                        ),
                    QuotedName(
                        row.get_by_name::<String, _>("name")
                            .expect(
                                "pg_cubelet: \
                                 reindex_native_indexes name read \
                                 failed",
                            )
                            .expect(
                                "pg_cubelet: a quoted name is never \
                                 NULL",
                            ),
                    ),
                )
            })
            .collect()
    })
}

/// Rebuilds `names` in order, each in a subtransaction: an index that
/// is gone is `skipped` and costs only itself; any other error aborts
/// the call. Postgres keeps a committed subtransaction's locks to the
/// end of the statement's transaction, so every rebuilt index stays
/// locked until the call returns.
pub(crate) fn rebuild_native_indexes(
    names: Vec<QuotedName>,
    dry_run: bool,
) -> Vec<(String, Reindexed)> {
    let outcome = |name: &str| {
        if dry_run {
            return Reindexed::Stale;
        }
        let rebuilt = guard::isolated(AssertUnwindSafe(|| {
            Spi::run(&format!("REINDEX INDEX {name}"))
        }));
        match rebuilt {
            Ok(Ok(())) => Reindexed::Rebuilt,
            Ok(Err(e)) => {
                // internal
                error!(
                    "cubelet.reindex_native_indexes: REINDEX INDEX \
                     {name} failed: {e}"
                )
            }
            Err(gone) if gone.names_a_missing_relation() => {
                Reindexed::Skipped
            }
            Err(caught) => errors::error_with_code(
                caught.code,
                format!(
                    "cubelet.reindex_native_indexes: REINDEX INDEX \
                     {name} failed: {}",
                    caught.message
                ),
                None,
                None,
            ),
        }
    };

    names
        .into_iter()
        .map(|name| {
            let done = outcome(name.as_str());
            (name.0, done)
        })
        .collect()
}
