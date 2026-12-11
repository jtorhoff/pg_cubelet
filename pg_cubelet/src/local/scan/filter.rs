//! The filter column's scan keys, decoded into a [`Predicate`].

use pgrx::prelude::*;

use crate::local::metapage::{FilterKind, MetaPage};

/// Inclusive `i64` interval over a record's stored filter value;
/// equality is `lo == hi`. `recheck`: the stored value is a text
/// hash, so the executor must re-evaluate the original qual on each
/// fetched tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Predicate {
    pub(super) lo: i64,
    pub(super) hi: i64,
    pub(super) recheck: bool,
}

impl Predicate {
    fn eq(
        value: i64,
        recheck: bool,
    ) -> Self {
        Predicate {
            lo: value,
            hi: value,
            recheck,
        }
    }

    /// `None` when `lo > hi`: nothing can match.
    fn between(
        lo: i64,
        hi: i64,
        recheck: bool,
    ) -> Option<Self> {
        (lo <= hi).then_some(Predicate { lo, hi, recheck })
    }

    /// `None` at `i64::MAX`: `> MAX` matches nothing.
    #[allow(dead_code)] // groundwork: no range scan key is pushed yet
    fn greater_than(
        value: i64,
        recheck: bool,
    ) -> Option<Self> {
        Predicate::between(value.checked_add(1)?, i64::MAX, recheck)
    }

    /// `None` at `i64::MIN`: `< MIN` matches nothing.
    #[allow(dead_code)] // see `greater_than`
    fn less_than(
        value: i64,
        recheck: bool,
    ) -> Option<Self> {
        Predicate::between(i64::MIN, value.checked_sub(1)?, recheck)
    }

    #[inline]
    pub(super) fn matches(
        &self,
        v: i64,
    ) -> bool {
        self.lo <= v && v <= self.hi
    }

    /// The single value an equality matches (what the selectivity
    /// sketch can estimate), `None` for a wider interval.
    pub(super) fn point(&self) -> Option<i64> {
        (self.lo == self.hi).then_some(self.lo)
    }

    /// Both predicates at once; `None` when nothing can match.
    fn intersect(
        self,
        other: Self,
    ) -> Option<Self> {
        Predicate::between(
            self.lo.max(other.lo),
            self.hi.min(other.hi),
            self.recheck || other.recheck,
        )
    }
}

/// The decoded per-scan filter, from `amrescan`'s scankeys.
pub(super) enum FilterState {
    /// No scankey — an unfiltered scan (the only possibility on an
    /// index with no filter column).
    None,
    /// `filter_col = <value>`: match records whose stored filter
    /// value satisfies the predicate (`recheck`: see [`Predicate`]).
    Match(Predicate),
    /// Structurally unsatisfiable keys (`= NULL`, or two conflicting
    /// equalities) — return nothing, exactly.
    MatchNothing,
}

/// Maps a scankey's right-hand type to the conversion its datum
/// needs. The operator family's cross-type members mean an int8
/// column's scankey can legitimately carry an int2/int4 right-hand
/// side (e.g. `int8col = 5` parses as `=(int8, int4)`); every int
/// width sign-extends into the same stored `i64` domain, so equality
/// survives the width mix.
pub(crate) fn kind_for_subtype(
    subtype: pg_sys::Oid,
    column_kind: FilterKind,
) -> FilterKind {
    if subtype == pg_sys::Oid::INVALID {
        return column_kind;
    }
    match subtype {
        pg_sys::INT2OID => FilterKind::Int2,
        pg_sys::INT4OID => FilterKind::Int4,
        pg_sys::INT8OID => FilterKind::Int8,
        pg_sys::TEXTOID | pg_sys::VARCHAROID => FilterKind::Text,
        // internal
        other => error!(
            "pg_cubelet: unsupported scankey right-hand type (oid \
             {}) for a pg_cubelet filter column",
            other.to_u32()
        ),
    }
}

/// Decodes the scan's filter scankeys (if any) into a
/// [`FilterState`]. The AM only ever advertises equality (strategy 1)
/// on key column 2, so anything else here is a planner-contract
/// violation worth a loud error, not a silent skip.
pub(super) fn extract_filter(
    keys: &[pg_sys::ScanKeyData],
    meta: &MetaPage,
) -> FilterState {
    if keys.is_empty() {
        return FilterState::None;
    }
    if !meta.has_filter() {
        // internal
        error!(
            "pg_cubelet: scan keys supplied for a pg_cubelet index \
             with no filter column — should be unreachable"
        );
    }
    let mut pred: Option<Predicate> = None;
    for key in keys {
        if key.sk_attno != 2 || key.sk_strategy != 1 {
            // internal
            error!(
                "pg_cubelet: unexpected scan key (attno {}, \
                 strategy {}) — the pg_cubelet access method only \
                 supports equality on its filter column",
                key.sk_attno, key.sk_strategy
            );
        }
        if key.sk_flags & pg_sys::SK_ISNULL as i32 != 0 {
            // `col = NULL` is never true — normally folded away
            // by the planner before it ever
            // reaches an AM, handled here for the
            // paths (e.g. prepared-statement params) that aren't.
            return FilterState::MatchNothing;
        }
        let kind = kind_for_subtype(key.sk_subtype, meta.filter_kind);
        // SAFETY: a key's argument is of its subtype, which
        // `kind_for_subtype` mapped (the opfamily's operators).
        let v = unsafe { kind.datum_to_value(key.sk_argument) };
        let key_pred =
            Predicate::eq(v, meta.filter_kind == FilterKind::Text);
        pred = match pred {
            None => Some(key_pred),
            // Two equality keys with different values (`x = 1 AND
            // x = 2`) can both be pushed; their
            // conjunction matches nothing.
            Some(prev) => match prev.intersect(key_pred) {
                Some(both) => Some(both),
                None => return FilterState::MatchNothing,
            },
        };
    }
    FilterState::Match(
        pred.expect("nkeys > 0 always sets a predicate"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equality_matches_only_its_value() {
        let p = Predicate::eq(7, false);
        assert!(p.matches(7));
        assert!(!p.matches(6) && !p.matches(8));
        assert_eq!(p.point(), Some(7));
        assert!(!p.recheck);
        assert!(Predicate::eq(7, true).recheck);
    }

    #[test]
    fn equality_holds_at_the_i64_extremes() {
        for v in [i64::MIN, -1, 0, 1, i64::MAX] {
            let p = Predicate::eq(v, false);
            assert!(p.matches(v), "{v}");
            assert_eq!(p.point(), Some(v));
        }
        assert!(!Predicate::eq(i64::MAX, false).matches(i64::MIN));
    }

    #[test]
    fn bounds_are_inclusive() {
        let p = Predicate::between(-3, 5, false).unwrap();
        for v in [-3, 0, 5] {
            assert!(p.matches(v), "{v}");
        }
        for v in [-4, 6, i64::MIN, i64::MAX] {
            assert!(!p.matches(v), "{v}");
        }
        assert_eq!(p.point(), None);
        assert_eq!(
            Predicate::between(5, 5, false),
            Some(Predicate::eq(5, false))
        );
        assert_eq!(Predicate::between(6, 5, false), None);
        let all =
            Predicate::between(i64::MIN, i64::MAX, false).unwrap();
        assert!(
            all.matches(i64::MIN)
                && all.matches(0)
                && all.matches(i64::MAX)
        );
    }

    #[test]
    fn strict_bounds_saturate_to_nothing_at_the_extremes() {
        assert_eq!(Predicate::greater_than(i64::MAX, false), None);
        assert_eq!(Predicate::less_than(i64::MIN, false), None);
        let gt =
            Predicate::greater_than(i64::MAX - 1, false).unwrap();
        assert!(gt.matches(i64::MAX) && !gt.matches(i64::MAX - 1));
        let lt = Predicate::less_than(i64::MIN + 1, false).unwrap();
        assert!(lt.matches(i64::MIN) && !lt.matches(i64::MIN + 1));
        let gt0 = Predicate::greater_than(0, false).unwrap();
        assert!(gt0.matches(1) && !gt0.matches(0));
    }

    #[test]
    fn intersection_narrows_or_proves_nothing_matches() {
        let a = Predicate::between(0, 10, false).unwrap();
        let b = Predicate::between(5, 20, false).unwrap();
        assert_eq!(a.intersect(b), Predicate::between(5, 10, false));
        assert_eq!(a.intersect(b), b.intersect(a));
        // `x = 1 AND x = 2`, and disjoint ranges: nothing can match.
        assert_eq!(
            Predicate::eq(1, false)
                .intersect(Predicate::eq(2, false)),
            None
        );
        assert_eq!(
            a.intersect(Predicate::between(11, 12, false).unwrap()),
            None
        );
        assert_eq!(
            Predicate::eq(1, false)
                .intersect(Predicate::eq(1, false)),
            Some(Predicate::eq(1, false))
        );
        // The recheck flag survives a merge.
        let hashed = Predicate::eq(4, true);
        assert!(
            hashed
                .intersect(Predicate::eq(4, false))
                .unwrap()
                .recheck
        );
        assert!(
            Predicate::eq(4, false)
                .intersect(hashed)
                .unwrap()
                .recheck
        );
    }
}
