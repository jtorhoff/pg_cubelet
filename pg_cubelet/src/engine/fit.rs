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
    buffer::{Index, corrupt},
    chain::{Chain, Walker},
    metapage::MetaPage,
};

/// What [`measure`] read of a clustered index's list pages.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Fit {
    /// Records in the lists, the dead ones VACUUM has not swept
    /// yet among them: a scan reads those too.
    pub(crate) records: u64,
    /// Records whose distance overflowed `f32` (a finite vector of
    /// huge components): left out of the mean, which one such row
    /// would make infinite for good.
    pub(crate) overflowed: u64,
    /// The other records' mean squared distance to their centroid,
    /// 0 without one.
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
/// records have no centroid. A NaN distance, which no finite
/// vector encodes to, is a corrupt index.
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
    let mut residuals = Residuals::default();
    for (list, head) in
        walker.list_heads(meta).into_iter().enumerate()
    {
        let mut nan = None;
        walker.list_pages(
            head,
            &geometry,
            Chain::NumberedList(list),
            |block, page| {
                records += page.n as u64;
                for i in 0..page.n {
                    let rnorm = page.rnorm(i);
                    if rnorm.is_nan() {
                        nan.get_or_insert((block, i));
                    }
                    residuals.add(rnorm);
                }
            },
        );
        // Raised with no page held: the HINT runs SPI.
        if let Some((block, i)) = nan {
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 record {i}'s distance to its centroid is NaN"
            )
        }
    }

    Some(Fit {
        records,
        overflowed: residuals.overflowed,
        mean_residual: residuals.mean(),
    })
}

/// The finite `rnorm`s' squares, summed in `f64`, where the
/// square of any finite `f32` is finite.
#[derive(Default)]
struct Residuals {
    n: u64,
    overflowed: u64,
    sum: f64,
}

impl Residuals {
    fn add(
        &mut self,
        rnorm: f32,
    ) {
        if rnorm.is_finite() {
            self.n += 1;
            self.sum += f64::from(rnorm).powi(2);
        } else {
            self.overflowed += 1;
        }
    }

    /// 0 without a finite one.
    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Fit, Residuals};

    #[test]
    fn growth_is_records_per_built_row() {
        let fit = Fit {
            records: 2_500,
            overflowed: 0,
            mean_residual: 1.0,
        };
        assert_eq!(fit.growth(1_000), Some(2.5));
        assert_eq!(fit.growth(0), None);
    }

    #[test]
    fn the_mean_counts_what_overflowed_apart() {
        let mut residuals = Residuals::default();
        assert_eq!(residuals.mean(), 0.0);
        for rnorm in
            [1.0, f32::INFINITY, 3.0, f32::INFINITY, f32::MAX]
        {
            residuals.add(rnorm);
        }
        let max = f64::from(f32::MAX).powi(2);
        assert!(max.is_finite());
        assert_eq!(residuals.mean(), (1.0 + 9.0 + max) / 3.0);
        assert_eq!(residuals.overflowed, 2);
    }
}
