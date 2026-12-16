//! The SQL that rebuilds an index, for the HINTs and NOTICEs about
//! it. `CREATE INDEX CONCURRENTLY` and `REINDEX CONCURRENTLY` build
//! an index not yet valid, and the second a copy (`<index>_ccnew`)
//! that it swaps in and whose place the old index takes as
//! `<index>_ccold`. `REPACK (CONCURRENTLY)` builds a valid copy
//! (`<index>_repacknew`) on a transient table. The SQL names the
//! index the user knows and keeps `CONCURRENTLY`.

#![forbid(unsafe_code)]

use super::{buffer::Index, options::Precision};
use crate::errors::qualified;

/// How to rebuild an index, its names quoted for SQL.
pub(crate) struct Rebuild {
    name: String,
    concurrently: bool,
    /// The index itself, when it is a `REINDEX CONCURRENTLY` copy of
    /// `name`.
    copy: Option<String>,
}

impl Rebuild {
    /// How to rebuild `index`, or the index it is a copy of; a copy
    /// whose index is gone is rebuilt itself.
    pub(crate) fn of(index: Index) -> Rebuild {
        let own = index.name();
        let schema = index.schema();
        if index.is_repack_copy() {
            let of = index
                .repacked()
                .filter(|of| is_repack_name(&own, of));
            return Rebuild {
                name: qualified(
                    schema.as_deref(),
                    of.as_ref().unwrap_or(&own),
                ),
                concurrently: true,
                copy: None,
            };
        }
        let name = qualified(schema.as_deref(), &own);
        // Built or being rebuilt by a plain statement: the same
        // again. (A plain REINDEX also makes an invalid index valid.)
        if index.is_valid()
            || crate::pg::reindex_is_processing(index.oid())
        {
            return Rebuild {
                name,
                concurrently: false,
                copy: None,
            };
        }
        let copied = copy_stem(&own)
            .and_then(|_| pick_copied(&own, index.sibling_names()));
        match copied {
            Some(copied) => Rebuild {
                name: qualified(schema.as_deref(), &copied),
                concurrently: true,
                copy: Some(name),
            },
            None => Rebuild {
                name,
                concurrently: true,
                copy: None,
            },
        }
    }

    pub(crate) fn reindex(&self) -> String {
        let how = if self.concurrently {
            "CONCURRENTLY "
        } else {
            ""
        };
        format!("REINDEX INDEX {how}{}", self.name)
    }

    /// Sets `precision`, then rebuilds.
    pub(crate) fn at_precision(
        &self,
        precision: Precision,
    ) -> String {
        format!(
            "ALTER INDEX {} SET (precision = {precision}); {}",
            self.name,
            self.reindex()
        )
    }

    /// [`Self::at_precision`] after a failed build, whose copy is
    /// dropped first.
    pub(crate) fn retry_at_precision(
        &self,
        precision: Precision,
    ) -> String {
        let sql = self.at_precision(precision);
        match self.drop_copy() {
            Some(drop) => format!("{drop}; {sql}"),
            None => sql,
        }
    }

    /// Drops the copy, if it is one (`IF EXISTS`: the worker drops
    /// those its own rebuilds leave).
    pub(crate) fn drop_copy(&self) -> Option<String> {
        self.copy.as_ref().map(|copy| {
            format!("DROP INDEX CONCURRENTLY IF EXISTS {copy}")
        })
    }
}

/// Whether REPACK would name its copy of index `of` `copy`: `of`,
/// cut to fit, then `_repacknew` and perhaps a number.
fn is_repack_name(
    copy: &str,
    of: &str,
) -> bool {
    copy.rsplit_once("_repacknew").is_some_and(|(stem, n)| {
        of.starts_with(stem) && n.bytes().all(|b| b.is_ascii_digit())
    })
}

/// `name` without the `_ccnew` or `_ccold`, and the number after it,
/// that Postgres names a copy with.
fn copy_stem(name: &str) -> Option<&str> {
    ["_ccnew", "_ccold"].into_iter().find_map(|suffix| {
        let (stem, n) = name.rsplit_once(suffix)?;
        n.bytes().all(|b| b.is_ascii_digit()).then_some(stem)
    })
}

/// The one of `names` that `copy` is named after: its stem, or the
/// only one the stem begins if Postgres may have cut it to fit (63
/// bytes, less for a multibyte character).
fn pick_copied(
    copy: &str,
    names: Vec<String>,
) -> Option<String> {
    let stem = copy_stem(copy)?;
    if names.iter().any(|n| n == stem) {
        return Some(stem.to_string());
    }
    let mut cut = names.into_iter().filter(|n| {
        copy.len() >= 60
            && n.starts_with(stem)
            && copy_stem(n).is_none()
    });
    let only = cut.next()?;
    cut.next().is_none().then_some(only)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A copy is matched by its exact stem, by a prefix only if its
    /// name is long enough to have been cut, and never by a guess
    /// between two.
    #[test]
    fn a_copy_is_matched_by_the_name_it_was_given() {
        let pick = |copy: &str, names: &[&str]| {
            pick_copied(
                copy,
                names.iter().map(|n| n.to_string()).collect(),
            )
        };
        let a = Some("a".to_string());
        assert_eq!(pick("a_ccnew", &["ab", "a"]), a);
        assert_eq!(pick("a_ccnew12", &["a"]), a);
        assert_eq!(pick("a_ccold", &["a"]), a);
        assert_eq!(pick("a_ccnew", &["ab"]), None);
        assert_eq!(pick("a_ccnewer", &["a"]), None);
        assert_eq!(pick("a_idx", &["a"]), None);
        assert!(is_repack_name("a_repacknew1", "a"));
        assert!(!is_repack_name("a_repacknew", "b"));
        assert!(!is_repack_name("a_repacknewer", "a"));
        assert!(!is_repack_name("a", "a"));
        assert!(is_repack_name(
            "a_repacknew_repacknew",
            "a_repacknew"
        ));
        let long = "x".repeat(63);
        let cut = format!("{}_repacknew", &long[..53]);
        assert!(is_repack_name(&cut, &long));
        let cut = format!("{}_ccnew", &long[..57]);
        assert_eq!(pick(&cut, &[&long, "a"]), Some(long.clone()));
        let other = format!("{}_ccold", &long[..57]);
        assert_eq!(pick(&cut, &[&long, &other]), Some(long.clone()));
        let twin = format!("{}y", &long[..62]);
        assert_eq!(pick(&cut, &[&long, &twin]), None);
        // Cut between characters, short of 63 bytes.
        for (letter, kept) in [("\u{e9}", 28), ("\u{1f600}", 14)] {
            let wide = letter.repeat(63 / letter.len());
            let cut = format!("{}_ccnew", letter.repeat(kept));
            assert!((60..63).contains(&cut.len()), "{}", cut.len());
            assert_eq!(pick(&cut, &[&wide, "a"]), Some(wide.clone()));
        }
    }
}
