//! The filter column's scan keys, combined into a [`Predicate`].

#![forbid(unsafe_code)]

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

/// Combines the scan's equality keys on the filter column into a
/// [`FilterState`]. `keys` holds each key's stored-form value, `None`
/// for `= NULL` ([`super::Scan::filter_keys`] decodes them); `text`:
/// the values are text hashes, so the executor rechecks.
pub(super) fn extract_filter(
    keys: &[Option<i64>],
    text: bool,
) -> FilterState {
    let mut pred: Option<Predicate> = None;
    for &key in keys {
        // `col = NULL` is never true: normally folded away by the
        // planner, but a prepared statement's parameter can carry it.
        let Some(value) = key else {
            return FilterState::MatchNothing;
        };
        let key_pred = Predicate::eq(value, text);
        pred = match pred {
            None => Some(key_pred),
            // `x = 1 AND x = 2` can both be pushed: nothing matches.
            Some(prev) => match prev.intersect(key_pred) {
                Some(both) => Some(both),
                None => return FilterState::MatchNothing,
            },
        };
    }

    pred.map_or(FilterState::None, FilterState::Match)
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

    #[test]
    fn keys_combine_into_one_predicate() {
        assert!(matches!(
            extract_filter(&[], false),
            FilterState::None
        ));
        assert!(matches!(
            extract_filter(&[Some(3)], false),
            FilterState::Match(p) if p == Predicate::eq(3, false)
        ));
        assert!(matches!(
            extract_filter(&[Some(3), Some(3)], true),
            FilterState::Match(p) if p == Predicate::eq(3, true)
        ));

        // Conflicting equalities and `= NULL` match nothing.
        for keys in
            [&[Some(3), Some(4)][..], &[None], &[Some(3), None]]
        {
            assert!(matches!(
                extract_filter(keys, false),
                FilterState::MatchNothing
            ));
        }
    }
}
