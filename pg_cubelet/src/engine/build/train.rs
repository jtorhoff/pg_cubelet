//! The `sample` and `kmeans` phases: the k-means sample drawn by
//! place among the live rows, then trained a batch at a time.

// `pg_test`-only: the own-sample hook below reads it.
#[cfg(feature = "pg_test")]
use std::cell::Cell;

use pgrx::prelude::*;

use crate::engine::{
    calibrate,
    heap::{IndexRow, ScanRange},
    kmeans::{self, KMeans},
    rebuild::Rebuild,
    rows::{Fit, Held, Sample},
    sorter::SampleRows,
    source::{HeldRows, Sampler, Spill},
};

use super::{
    BuildCtx, Counted, Plan, Trained,
    hooks::{test_batch_rows, test_cancel_batches, test_keep_rows},
    memory::{batch_memory, most_sample, spill_memory},
    phases::{Phases, SCAN_SAMPLE_ROWS},
    report::{
        report_fallback, report_short_count, report_short_memory,
    },
};
// `pg_test`-only, as `Cell` above.
#[cfg(feature = "pg_test")]
use super::hooks::TEST_OWN_SAMPLE;

/// Sample, then k-means. A flat index, planned so or because the
/// counted rows were gone by the sample, gets one zero centroid.
pub(super) fn train(
    ctx: &BuildCtx,
    counted: &Counted,
    plan: &Plan,
    held: Option<&HeldRows>,
    phases: &mut Phases,
) -> Trained {
    let (km, found) = if plan.planned_flat {
        (None, Vec::new())
    } else {
        sample_and_train(ctx, counted, plan, held, phases)
    };
    let is_flat = km.is_none();
    let km = km.unwrap_or_else(|| KMeans {
        centroids: vec![vec![0.0; ctx.dim_n]],
    });

    Trained { km, found, is_flat }
}

/// The clustered half of [`train`]: `None` for the centroids if the
/// table lost every row.
fn sample_and_train(
    ctx: &BuildCtx,
    counted: &Counted,
    plan: &Plan,
    held: Option<&HeldRows>,
    phases: &mut Phases,
) -> (Option<KMeans>, Vec<(calibrate::Tid, Vec<f32>)>) {
    let dim_n = ctx.dim_n;
    let live = counted.live as usize;
    let n_lists = if ctx.opts.n_lists == 0 {
        kmeans::default_n_lists(counted.rows as usize)
    } else {
        ctx.opts.n_lists
    };
    let seen = counted.count.live_seen as usize;
    let planned = kmeans::full_sample(seen, n_lists);
    let full = planned.min(most_sample(ctx.memory));
    let fit = batch_fit(ctx, seen, n_lists, full);
    let (places, rng) = kmeans::draw_sample(seen, full, ctx.seed);
    let query_rows = if plan.calibrating && plan.drawn.is_none() {
        let n = calibrate::sample_size(live).min(seen);
        calibrate::sample_rows(seen, n, ctx.seed)
    } else {
        Vec::new()
    };
    let mut sampler = Sampler::new(places, query_rows, fit, dim_n);
    #[cfg(feature = "pg_test")]
    if TEST_OWN_SAMPLE.with(Cell::get) {
        sampler = sampler.unprobed();
    }
    let mut later =
        LaterBatches::new(dim_n, spill_memory(ctx.memory));
    let (mut sample, found) = loop {
        let mut spill =
            |place: usize, one: &Sample| later.put(place, one);
        fill_sampler(
            ctx,
            counted,
            held,
            &mut sampler,
            &mut spill,
            phases,
        );
        match sampler.finish(&mut spill) {
            Ok(filled) => break filled,
            // The table's first rows settled it, and are unlike
            // the rest. Once: own values are not rounded.
            Err(own) => {
                debug1!(
                    "pg_cubelet: E3M4 rounds the k-means sample \
                     away: it is read again"
                );
                later = LaterBatches::new(
                    dim_n,
                    spill_memory(ctx.memory),
                );
                sampler = *own;
            }
        }
    };
    later.finish();
    let held_as = sample.held();
    if fit.rounds() {
        debug1!(
            "pg_cubelet: the k-means sample is held as {}",
            match held_as {
                Held::FP8E3M4 => "E3M4",
                Held::FP32 | Held::FP16 => "the column's own values",
            }
        );
    }
    phases.end("sample");
    // The batches past the first, each read in the first's place.
    let batch_rows = fit.rows(held_as).max(1);
    let in_batches = later.any();
    let mut next = |batch: &mut Sample| later.next(batch, batch_rows);
    // A first batch that lost its every row leaves the next first.
    if sample.rows() == 0 && !next(&mut sample) {
        // A concurrent build's table lost every row.
        let lost = if plan.drawn.is_some() {
            ", and calibration_queries is not used"
        } else {
            ""
        };
        report_fallback(
            format!(
                "pg_cubelet: the index is flat: the {seen} live \
                 rows counted were gone when the build sampled \
                 them{lost}"
            ),
            format!(
                "once the table has its rows: {}",
                Rebuild::of(ctx.idx).reindex()
            ),
        );

        return (None, found);
    }
    // A draw the memory cuts short has its own NOTICE.
    let want = kmeans::full_sample(live, n_lists)
        .min(most_sample(ctx.memory));
    if seen < want {
        report_short_count(seen, want, live, n_lists);
    }
    let available = if in_batches {
        batch_memory(ctx.memory, full, false)
    } else {
        ctx.memory
    };
    let batch_bytes = kmeans::batch_bytes(
        seen,
        n_lists,
        dim_n,
        held_as.row_bytes(dim_n),
        batch_rows.min(full),
    );
    report_short_memory(
        ctx,
        (full, planned),
        (batch_bytes, available),
        in_batches,
    );
    let mut trained = sample.rows();
    let km = KMeans::train_batches(
        &mut sample,
        dim_n,
        n_lists,
        ctx.metric,
        rng,
        ctx.parallelism,
        kmeans::MAX_ITERATIONS,
        |batch| {
            phases.sample();
            let more = next(batch);
            if more {
                trained += batch.rows();
            }

            more
        },
    );
    if in_batches {
        debug1!(
            "pg_cubelet: k-means trained on {trained} rows in \
             batches of {batch_rows}"
        );
    }
    drop(sample);
    // Its temporary files go before the records' sort starts.
    drop(later);
    phases.end("kmeans");

    (Some(km), found)
}

/// The k-means sample's rows past its first batch: put into a sort
/// by place as the sampler offers them, then read back a batch at a
/// time in the first batch's place.
struct LaterBatches {
    /// From the first row put, held as it is.
    rows: Option<SampleRows>,
    dim: usize,
    memory: u64,
}

impl LaterBatches {
    fn new(
        dim: usize,
        memory: u64,
    ) -> Self {
        LaterBatches {
            rows: None,
            dim,
            memory,
        }
    }

    /// Puts `one`, the sample's row at `place`.
    fn put(
        &mut self,
        place: usize,
        one: &Sample,
    ) {
        let (dim, memory) = (self.dim, self.memory);
        let rows = self.rows.get_or_insert_with(|| {
            SampleRows::new(one.held(), dim, memory)
        });
        // Below `ROWS_PER_LIST` rows for each of `MAX_BATCH_ROWS`
        // lists.
        let place =
            u32::try_from(place).expect("a sample row's place");
        rows.put(place, one);
    }

    /// Whether the sample has rows past its first batch.
    fn any(&self) -> bool {
        self.rows.is_some()
    }

    /// Ends the puts: the rows read back from here.
    fn finish(&mut self) {
        if let Some(rows) = self.rows.as_mut() {
            rows.finish();
        }
    }

    /// Reads the next batch, at most `size` rows, into `batch`;
    /// whether it got any. A cancel is taken between batches.
    fn next(
        &mut self,
        batch: &mut Sample,
        size: usize,
    ) -> bool {
        let Some(rows) = self.rows.as_mut() else {
            return false;
        };
        test_cancel_batches();
        check_for_interrupts();
        batch.resize(size);
        let mut n = 0;
        while n < size && rows.next_into(batch, n) {
            n += 1;
        }
        batch.resize(n);

        n > 0
    }
}

/// The rows of a batch of the k-means sample of `full` rows that
/// the build's memory holds ([`batch_memory`]).
fn batch_fit(
    ctx: &BuildCtx,
    seen: usize,
    n_lists: u32,
    full: usize,
) -> Fit {
    let of =
        |memory| Fit::of(ctx.half, seen, n_lists, ctx.dim_n, memory);
    let whole = of(ctx.memory);
    let mut fit =
        of(batch_memory(ctx.memory, full, full <= whole.own()));
    // One batch as E3M4 too, where that holds the sample.
    if whole.holds_as_e3m4(full) {
        fit = fit.with_e3m4_of(whole);
    }
    if let Some(rows) = test_batch_rows() {
        fit = fit.capped(rows);
    }

    fit
}

/// Offers the live rows to `sampler`, from the held table or a
/// second read of the counted blocks.
fn fill_sampler(
    ctx: &BuildCtx,
    counted: &Counted,
    held: Option<&HeldRows>,
    sampler: &mut Sampler,
    spill: Spill,
    phases: &Phases,
) {
    let keep = test_keep_rows().unwrap_or(usize::MAX);
    let mut offered = 0usize;
    if let Some(held) = held {
        for batch in held.batches() {
            for (row, v) in batch.rows().iter().zip(batch.vectors()) {
                if row.alive && offered < keep {
                    offered += 1;
                    sampler.offer(row.tid, || v.to_vec(), spill);
                }
            }
        }

        return;
    }
    let mut each = |row: IndexRow<'_>, alive: bool| {
        if offered >= keep || !alive || !row.has_vector() {
            return;
        }
        offered += 1;
        if offered.is_multiple_of(SCAN_SAMPLE_ROWS) {
            phases.sample();
        }
        let tid = pgrx::itemptr::item_pointer_get_both(row.tid());
        sampler.offer(
            tid,
            || ctx.read(&row, true).expect("a row with a vector").1,
            spill,
        );
    };

    match &counted.chosen {
        None => ctx
            .scan(ScanRange::InOrder { progress: false }, &mut each),
        Some(chosen) => ctx.scan_chosen(chosen, &mut each),
    }
}
