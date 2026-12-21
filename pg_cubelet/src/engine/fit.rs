//! How well a clustered index's records fit their lists: their
//! count and mean squared distance to their list's centroid, read
//! from the records' stored `rnorm` (`rabitq`: `|x - c|`).
//!
//! A round compares the mean against the one it read after the
//! index's last build (`maintain`, "Triggers"). Rows a build's
//! k-means never saw sit farther from their centroid, and the
//! estimator's error grows with that distance (`rabitq`'s
//! `prepare`), so a mean above the build's is rows that fit
//! their lists badly: recall falls and a scan reads more to keep
//! it. Rows like the built ones leave it where it was.

#![forbid(unsafe_code)]

use super::{
    buffer::Index,
    chain::{Chain, Walker},
    metapage::MetaPage,
};

/// What [`measure`] read of a clustered index's list pages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fit {
    /// Records in the lists, the dead ones VACUUM has not swept
    /// yet among them: a scan reads those too.
    pub(crate) records: u64,
    /// Their mean squared distance to their centroid, 0 without a
    /// record.
    pub(crate) mean_residual: f64,
}

impl Fit {
    /// `records` per row the build wrote: how far the lists have
    /// grown since. `None` for an index built empty.
    pub(crate) fn growth(
        self,
        built: u32,
    ) -> Option<f64> {
        (built > 0).then(|| self.records as f64 / f64::from(built))
    }
}

/// [`Fit`] of `index` from every list page, share-locked one at a
/// time; `None` for a flat index or a listless reset image, whose
/// records have no centroid.
pub(crate) fn measure(
    index: Index,
    meta: &MetaPage,
) -> Option<Fit> {
    if meta.is_flat || meta.n_lists == 0 {
        return None;
    }
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let mut records = 0u64;
    let mut sum = 0f64;
    for (list, head) in
        walker.list_heads(meta).into_iter().enumerate()
    {
        walker.list_pages(
            head,
            &geometry,
            Chain::NumberedList(list),
            |_, page| {
                records += page.n as u64;
                sum += (0..page.n)
                    .map(|i| f64::from(page.rnorm(i)).powi(2))
                    .sum::<f64>();
            },
        );
    }
    let mean_residual = if records == 0 {
        0.0
    } else {
        sum / records as f64
    };

    Some(Fit {
        records,
        mean_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::Fit;

    #[test]
    fn growth_is_records_per_built_row() {
        let fit = Fit {
            records: 2_500,
            mean_residual: 1.0,
        };
        assert_eq!(fit.growth(1_000), Some(2.5));
        assert_eq!(fit.growth(0), None);
    }
}
