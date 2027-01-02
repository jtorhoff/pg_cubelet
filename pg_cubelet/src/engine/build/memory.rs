//! How the build divides `cubelet.build_work_mem`: the held rows,
//! a batch, the k-means sample's draw and its sort, and the
//! records' sorts; and the setting a short build asks for.

#![forbid(unsafe_code)]

use crate::{
    engine::{kmeans::MAX_BATCH_ROWS, source::Batch},
    spi::format_sql,
};

/// Rows per assign-and-encode batch.
const ASSIGN_BATCH_ROWS: usize = 65_536;

/// Bytes of vectors a batch holds at most.
const BATCH_BYTES: u64 = 64 << 20;

/// Bytes a row of the k-means sample takes while it is drawn: its
/// place and its row number, both ways (`Sampler`).
pub(super) const DRAW_BYTES: u64 = 3 * size_of::<usize>() as u64;

/// How the k-means sample is trained on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Batches {
    /// At once.
    One,
    /// The first batch, then those a sort holds meanwhile.
    Several,
}

/// Most a build holds, `cubelet.build_work_mem`, and how its parts
/// divide it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Budget(u64);

impl Budget {
    /// A `cubelet.build_work_mem` of `kb`.
    pub(super) const fn of_kb(kb: i32) -> Self {
        Budget(kb as u64 * 1024)
    }

    pub(super) const fn bytes(self) -> u64 {
        self.0
    }

    /// Rows a batch of `dim` holds: at most [`BATCH_BYTES`] and a
    /// quarter of the budget, at most [`ASSIGN_BATCH_ROWS`].
    pub(super) fn batch_rows(
        self,
        dim: usize,
    ) -> usize {
        let bytes =
            BATCH_BYTES.min(self.0 / 4) / Batch::row_bytes(dim);

        usize::try_from(bytes)
            .unwrap_or(usize::MAX)
            .clamp(1, ASSIGN_BATCH_ROWS)
    }

    /// Whether a table of `table_bytes` is held: its rows, twice
    /// the table's bytes for a `halfvec` (`half`: batches are
    /// `f32`s), take at most half the budget.
    pub(super) fn holds(
        self,
        table_bytes: u64,
        half: bool,
    ) -> bool {
        table_bytes * (1 + u64::from(half)) <= self.0 / 2
    }

    /// The bytes the records' sort and the filter values' take:
    /// what the budget leaves besides `held` bytes of rows, a batch
    /// with its codes and the centroids, at least 1 MB; an eighth
    /// for the values.
    pub(super) fn sorts(
        self,
        held: u64,
        batch_rows: usize,
        dim: usize,
        n_lists: usize,
        code_bytes: usize,
        has_filter: bool,
    ) -> (u64, u64) {
        let batch = batch_rows as u64
            * (Batch::row_bytes(dim) + code_bytes as u64 + 16);
        let centroids = (n_lists * dim * size_of::<f32>()) as u64;
        let left = self
            .0
            .saturating_sub(held)
            .saturating_sub(batch)
            .saturating_sub(centroids)
            .max(1 << 20);
        let values = if has_filter {
            left / 8
        } else {
            0
        };

        (left - values, values)
    }

    /// The most rows of the k-means sample the budget draws: those
    /// whose draw takes a quarter of it, at least a batch.
    pub(super) fn most_sample(self) -> usize {
        usize::try_from(self.0 / 4 / DRAW_BYTES)
            .unwrap_or(usize::MAX)
            .max(MAX_BATCH_ROWS)
    }

    /// The memory of the sort that holds the k-means sample past
    /// its first batch: an eighth of the budget, at most
    /// [`BATCH_BYTES`].
    pub(super) fn spill(self) -> u64 {
        (self.0 / 8).min(BATCH_BYTES)
    }

    /// What a sample of `full` rows leaves of the budget for a
    /// batch: all of it where one batch of the column's own values
    /// holds the sample, else less the draw and the later batches'
    /// sort.
    pub(super) fn batch(
        self,
        full: usize,
        batches: Batches,
    ) -> u64 {
        match batches {
            Batches::One => self.0,
            Batches::Several => self
                .0
                .saturating_sub(self.spill())
                .saturating_sub(full as u64 * DRAW_BYTES),
        }
    }
}

/// The least memory whose batch ([`Budget::batch`]) is `batch`
/// bytes, beside the draw of `full` rows where the sample is in
/// several batches.
pub(super) fn memory_for(
    batch: u64,
    full: usize,
    batches: Batches,
) -> u64 {
    if batches == Batches::One {
        return batch;
    }
    let rest = batch + full as u64 * DRAW_BYTES;

    (rest + BATCH_BYTES).min((rest * 8).div_ceil(7))
}

/// The SQL that builds again with `need` bytes of memory. No
/// session's SET reaches a build that is no `client`'s (the
/// `auto_maintain` worker's).
pub(crate) fn memory_hint(
    need: u64,
    client: bool,
    reindex: &str,
) -> String {
    let memory = format!("{}MB", need.div_ceil(1 << 20));

    if client {
        format_sql(
            "SET cubelet.build_work_mem = %L; %s",
            &[&memory, &reindex],
        )
    } else {
        // A session open since before may not have it yet.
        format_sql(
            "ALTER SYSTEM SET cubelet.build_work_mem = %L; SELECT \
             pg_reload_conf(); then, in a new session: %s",
            &[&memory, &reindex],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table is held up to half the memory, a `halfvec` one up to
    /// a quarter.
    #[test]
    fn a_table_is_held_up_to_half_the_memory() {
        assert!(Budget(1_000).holds(500, false));
        assert!(!Budget(1_000).holds(501, false));
        assert!(Budget(1_000).holds(250, true));
        assert!(!Budget(1_000).holds(251, true));
    }

    /// A sample of one batch leaves a batch all the memory; a
    /// larger one less its sort's eighth, at most 64 MB, and 24
    /// bytes a row of the draw.
    #[test]
    fn a_batch_leaves_room_for_the_later_batches() {
        let (mb, gb) = (1u64 << 20, 1u64 << 30);
        assert_eq!(Budget(gb).batch(100_000, Batches::One), gb);
        assert_eq!(
            Budget(gb).batch(2_500_000, Batches::Several),
            gb - 64 * mb - 60_000_000
        );
        assert_eq!(
            Budget(128 * mb).batch(250_000, Batches::Several),
            112 * mb - 6_000_000
        );
        assert_eq!(Budget(mb).batch(1_000_000, Batches::Several), 0);
    }

    /// The draw takes at most a quarter of the memory, so a batch
    /// keeps five eighths; a batch's rows are always drawn.
    #[test]
    fn the_draw_takes_a_quarter_of_the_memory() {
        let mb = 1u64 << 20;
        assert_eq!(Budget(64 * mb).most_sample(), 699_050);
        assert_eq!(Budget(256 * mb).most_sample(), 2_796_202);
        assert_eq!(Budget(mb).most_sample(), MAX_BATCH_ROWS);
        for memory in [64 * mb, 256 * mb, 1 << 41] {
            let left = Budget(memory).batch(
                Budget(memory).most_sample(),
                Batches::Several,
            );
            assert!(left >= memory / 8 * 5);
        }
    }

    /// The memory a hint names leaves its batch the bytes asked.
    #[test]
    fn the_memory_hinted_holds_the_batch() {
        let mb = 1u64 << 20;
        assert_eq!(
            memory_for(100 * mb, 250_000, Batches::One),
            100 * mb
        );
        for (batch, full) in
            [(10 * mb, 150_000), (800 * mb, 2_500_000)]
        {
            let need = memory_for(batch, full, Batches::Several);
            assert!(
                Budget(need).batch(full, Batches::Several) >= batch
            );
            assert!(
                Budget(need - mb).batch(full, Batches::Several)
                    < batch
            );
        }
    }

    /// A build holds the setting's kB, up to the 2 TB an integer
    /// setting takes.
    #[test]
    fn a_build_holds_the_settings_kilobytes() {
        assert_eq!(Budget::of_kb(64 << 10).bytes(), 64 << 20);
        let most =
            Budget::of_kb(crate::gucs::MAX_BUILD_WORK_MEM).bytes();
        assert_eq!(most, (1 << 41) - 1024);
    }

    /// The sorts take what the rest of the build leaves of the
    /// memory, at least 1 MB, an eighth of it for filter values.
    #[test]
    fn the_sorts_fit_what_the_build_leaves() {
        let mb = 1u64 << 20;
        // A batch of 1,000 rows and 100 centroids at 768-d.
        let rest = 1_000 * (3_096 + 96 + 16) + 100 * 768 * 4;
        assert_eq!(Batch::row_bytes(768), 3_096);
        for held in [0, 20 * mb] {
            let (records, values) = Budget(64 * mb)
                .sorts(held, 1_000, 768, 100, 96, true);
            assert_eq!(records + values + held + rest, 64 * mb);
            assert_eq!(values, (records + values) / 8);
            assert_eq!(
                Budget(64 * mb)
                    .sorts(held, 1_000, 768, 100, 96, false),
                (records + values, 0)
            );
        }
        // Nothing left: the floor.
        assert_eq!(
            Budget(mb).sorts(mb, 1_000, 768, 100, 96, true),
            (mb - mb / 8, mb / 8)
        );
    }

    /// A batch holds at most 64 MB of vectors and a quarter of the
    /// memory, at least a row, at most 65,536 rows.
    #[test]
    fn a_batch_fits_its_share_of_the_memory() {
        assert_eq!(
            Budget(4 << 30).batch_rows(768),
            (64 << 20) / 3_096
        );
        assert_eq!(
            Budget(64 << 20).batch_rows(768),
            (16 << 20) / 3_096
        );
        assert_eq!(Budget(4 << 30).batch_rows(2), ASSIGN_BATCH_ROWS);
        assert_eq!(Budget(0).batch_rows(1 << 24), 1);
    }
}
