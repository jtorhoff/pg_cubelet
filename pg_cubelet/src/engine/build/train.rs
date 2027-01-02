//! The `sample` and `kmeans` phases: the k-means sample drawn by
//! place among the live rows, then trained a batch at a time.

#![forbid(unsafe_code)]

use pgrx::prelude::*;

use crate::engine::{
    calibrate,
    groups::{self, Grouping},
    heap::{IndexRow, ScanRange},
    kmeans::{self, KMeans, TrainConfig},
    metric::Metric,
    pages::Packed,
    rows::{Fit, Held, Sample},
    sorter::SampleRows,
    source::{HeldRows, Sampler, SpillSink},
};

use super::{
    BuildCtx, Counted, Plan, Trained,
    hooks::{
        grouped_from, test_batch_rows, test_cancel_batches,
        test_cancel_grouping, test_cancel_training,
        test_directory_groups, test_keep_rows, test_no_kmeans_memory,
        test_no_sample_memory, test_own_sample,
    },
    memory::Batches,
    phases::{Phase, Phases, SCAN_SAMPLE_ROWS},
    report::{
        Shortfall, report_no_rows, report_short_count,
        report_short_memory, retry_hint,
    },
};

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

    let fell_flat = km.is_none() && !plan.planned_flat;

    trained(ctx, counted, km, found, fell_flat)
}

/// What a build planned with lists writes a flat index with.
pub(super) fn fallen_flat(
    ctx: &BuildCtx,
    counted: &Counted,
) -> Trained {
    trained(ctx, counted, None, Vec::new(), true)
}

/// The threshold to store for a cosine index that fell flat, and
/// would each time while nearly all of the table's `rows` have a
/// zero vector: a tenth of those the build read, so that the inserts
/// between two such rebuilds are in proportion to what one reads. By
/// the rows the index holds it could be due after every insert.
fn fallen_threshold(
    small_n_threshold: u32,
    rows: u64,
) -> u32 {
    let tenth = u32::try_from(rows / 10).unwrap_or(u32::MAX);

    small_n_threshold.max(tenth)
}

/// `km`'s lists in their groups, as the pages hold them; `None` for
/// a flat index. `fell_flat`: it was planned with lists.
fn trained(
    ctx: &BuildCtx,
    counted: &Counted,
    km: Option<KMeans>,
    found: Vec<(calibrate::Tid, Vec<f32>)>,
    fell_flat: bool,
) -> Trained {
    let is_flat = km.is_none();
    let threshold = ctx.opts.small_n_threshold;
    let mut km = km.unwrap_or_else(|| KMeans {
        centroids: vec![vec![0.0; ctx.dim_n]],
    });
    let mut grouping = group_lists(ctx, &mut km);
    let centroids = rounded(&mut km.centroids);
    let centers = rounded(&mut grouping.centers);

    Trained {
        km,
        grouping,
        centroids,
        centers,
        found,
        is_flat,
        small_n_threshold: if fell_flat
            && ctx.metric == Metric::Cosine
        {
            fallen_threshold(threshold, counted.rows)
        } else {
            threshold
        },
    }
}

/// `vectors` packed, and left as every reader of the pages will have
/// them: rows are assigned to those and encoded about them.
fn rounded(vectors: &mut [Vec<f32>]) -> Vec<Packed> {
    vectors
        .iter_mut()
        .map(|vector| {
            let packed = Packed::of(vector);
            *vector = packed.vector();

            packed
        })
        .collect()
}

/// The groups the directory keeps the lists in, and `km`'s lists put
/// in their order: one where rows are not assigned by groups.
fn group_lists(
    ctx: &BuildCtx,
    km: &mut KMeans,
) -> Grouping {
    let n_lists = km.centroids.len();
    let sizes = test_directory_groups(n_lists).or_else(|| {
        (n_lists < grouped_from()).then(|| vec![n_lists])
    });
    if let Some(sizes) = sizes {
        return Grouping::cut(&km.centroids, sizes, ctx.metric);
    }

    Grouping::cluster(
        &mut km.centroids,
        groups::default_groups(n_lists),
        ctx.metric,
        ctx.seed,
        ctx.parallelism,
        || {
            test_cancel_grouping();
            check_for_interrupts();
        },
    )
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
    phases.begin(Phase::Sample, counted.count.live_seen);
    let dim_n = ctx.dim_n;
    let live = counted.live as usize;
    let n_lists = if ctx.opts.n_lists == 0 {
        kmeans::default_n_lists(counted.rows as usize)
    } else {
        ctx.opts.n_lists
    };
    let seen = counted.count.live_seen as usize;
    let planned = kmeans::full_sample(seen, n_lists);
    let full = planned.min(ctx.memory.most_sample());
    let fit = batch_fit(ctx, seen, n_lists, full);
    let (places, rng) = kmeans::draw_sample(seen, full, ctx.seed);
    let query_rows = if plan.calibrating && plan.drawn.is_none() {
        let n = calibrate::sample_size(live).min(seen);
        calibrate::sample_rows(seen, n, ctx.seed)
    } else {
        Vec::new()
    };
    let empty = if fit.rounds() && !test_own_sample() {
        assert_eq!(counted.center.len(), dim_n, "pg_cubelet: center");
        Sample::about(counted.center.clone(), 0)
    } else {
        Sample::zeroed(fit.native(), dim_n, 0)
    };
    let unit = ctx.metric == Metric::Cosine;
    let lists = kmeans::batch_lists(seen, n_lists);
    let mut sampler =
        Sampler::try_new(places, query_rows, fit, empty, unit)
            .filter(|_| !test_no_sample_memory())
            .unwrap_or_else(|| no_sample_memory(ctx))
            .with_spares(seen, ctx.seed);
    let mut later = LaterBatches::new(ctx.memory.spill());
    fill_sampler(
        ctx,
        counted,
        held,
        &mut sampler,
        &mut later,
        phases,
    );
    let (mut sample, found) = sampler.finish();
    later.finish();
    let held_as = sample.held();
    debug1!(
        "pg_cubelet: the k-means sample is held as {}",
        match held_as {
            Held::FP8E3M4 => "E3M4",
            Held::FP32 | Held::FP16 => "the column's own values",
        }
    );
    phases.end();
    // The batches past the first, each read in the first's place.
    let batch_rows = fit.rows(held_as).max(1);
    let batches = later.batches();
    let mut next = |batch: &mut Sample| later.next(batch, batch_rows);
    // A first batch that lost its every row leaves the next first.
    if sample.rows() == 0 && !next(&mut sample) {
        // A concurrent build's table lost every row, or a cosine
        // index's holds none but zero vectors.
        report_no_rows(ctx, plan, seen as u64, "sampled");

        return (None, found);
    }
    // A draw the memory cuts short has its own NOTICE.
    let want = kmeans::full_sample(live, n_lists)
        .min(ctx.memory.most_sample());
    if seen < want {
        report_short_count(seen, want, live, n_lists);
    }
    let batch_bytes = kmeans::batch_bytes(
        seen,
        n_lists,
        dim_n,
        held_as.row_bytes(dim_n),
        batch_rows.min(full),
    );
    report_short_memory(
        ctx,
        &Shortfall {
            drawn: full,
            planned,
            batch_bytes,
            batches,
        },
    );
    phases.begin(Phase::Kmeans, full as u64);
    let mut trained = sample.rows();
    let km = KMeans::try_train_batches(
        &mut sample,
        TrainConfig {
            dim: dim_n,
            n_lists,
            metric: ctx.metric,
            parallelism: ctx.parallelism,
            iterations: kmeans::MAX_ITERATIONS,
            grouped_from: grouped_from(),
        },
        rng,
        || {
            test_cancel_training();
            check_for_interrupts();
        },
        |batch| {
            phases.sample();
            phases.report_rows(trained as u64);
            let more = next(batch);
            if more {
                trained += batch.rows();
            }

            more
        },
    )
    .filter(|_| !test_no_kmeans_memory())
    .unwrap_or_else(|| no_memory(ctx, lists));
    if batches == Batches::Several {
        debug1!(
            "pg_cubelet: k-means trained on {trained} rows in \
             batches of {batch_rows}"
        );
    }
    drop(sample);
    // Its temporary files go before the records' sort starts.
    drop(later);
    phases.end();

    (Some(km), found)
}

/// The system refused the memory for the first batch of k-means'
/// sample, which `cubelet.build_work_mem` sizes, down to 10 rows a
/// list. An ERROR: an allocation that cannot fail would have ended
/// the backend, and every other session with it.
fn no_sample_memory(ctx: &BuildCtx) -> ! {
    crate::errors::SqlError::new(
        PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY,
        "pg_cubelet: out of memory for the rows k-means trains on",
    )
    .hint(format!(
        "free memory, lower cubelet.build_work_mem, or build fewer \
         lists (n_lists), then {}",
        retry_hint(ctx.idx)
    ))
    .raise()
}

/// The system refused the memory k-means works in. `n_lists` sets
/// its size, whatever `cubelet.build_work_mem`. An ERROR, as
/// [`no_sample_memory`].
fn no_memory(
    ctx: &BuildCtx,
    lists: usize,
) -> ! {
    let need = kmeans::scratch_bytes(lists, ctx.dim_n);

    crate::errors::SqlError::new(
        PgSqlErrorCode::ERRCODE_OUT_OF_MEMORY,
        format!(
            "pg_cubelet: out of memory for k-means: {lists} lists \
             of {} dimensions take it {} MB, besides the sample",
            ctx.dim_n,
            need.div_ceil(1 << 20)
        ),
    )
    .hint(format!(
        "free memory, or build fewer lists (n_lists, 0 for the \
         square root of the row count), then {}",
        retry_hint(ctx.idx)
    ))
    .raise()
}

/// The k-means sample's rows past its first batch: put into a sort
/// by place as the sampler offers them, then read back a batch at a
/// time in the first batch's place.
struct LaterBatches {
    /// Made from the first row put: every row is held as that one
    /// is, about its center.
    rows: Option<SampleRows>,
    memory: u64,
}

impl LaterBatches {
    fn new(memory: u64) -> Self {
        LaterBatches { rows: None, memory }
    }

    /// `Several` once a row is put: one past the first batch.
    fn batches(&self) -> Batches {
        if self.rows.is_some() {
            Batches::Several
        } else {
            Batches::One
        }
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

impl SpillSink for LaterBatches {
    fn put(
        &mut self,
        place: usize,
        row: &Sample,
    ) {
        let rows = self
            .rows
            .get_or_insert_with(|| SampleRows::new(row, self.memory));
        // Below `ROWS_PER_LIST` rows for each of `MAX_BATCH_ROWS`
        // lists.
        let place =
            u32::try_from(place).expect("a sample row's place");
        rows.put(place, row);
    }
}

/// The rows of a batch of the k-means sample of `full` rows that
/// the build's memory holds ([`Budget::batch`]).
///
/// [`Budget::batch`]: super::memory::Budget::batch
fn batch_fit(
    ctx: &BuildCtx,
    seen: usize,
    n_lists: u32,
    full: usize,
) -> Fit {
    // A row normalized for cosine is no longer of FP16s: as `f32`s
    // a `halfvec` trains as a `vector` of its values does.
    let half = ctx.half && ctx.metric != Metric::Cosine;
    let of = |memory| Fit::of(half, seen, n_lists, ctx.dim_n, memory);
    let whole = of(ctx.memory.bytes());
    let batches = if full <= whole.own() {
        Batches::One
    } else {
        Batches::Several
    };
    let mut fit = of(ctx.memory.batch(full, batches));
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
    later: &mut LaterBatches,
    phases: &Phases,
) {
    let keep = test_keep_rows().unwrap_or(usize::MAX);
    let mut offered = 0usize;
    if let Some(held) = held {
        for batch in held.batches() {
            for (row, v) in batch.rows().iter().zip(batch.vectors()) {
                if row.alive && offered < keep {
                    offered += 1;
                    sampler.offer(row.tid, || v.to_vec(), later);
                }
            }
            phases.report_rows(offered as u64);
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
            phases.report_rows(offered as u64);
        }
        let tid = pgrx::itemptr::item_pointer_get_both(row.tid());
        sampler.offer(
            tid,
            || ctx.read(&row, true).expect("a row with a vector").1,
            later,
        );
    };

    match &counted.chosen {
        None => {
            ctx.scan(ScanRange::InOrder, &mut each);
        }
        Some(chosen) => ctx.scan_chosen(chosen, &mut each),
    }
    phases.report_rows(offered as u64);
}

#[cfg(test)]
mod tests {
    use super::fallen_threshold;

    #[test]
    fn a_fallen_flat_index_waits_for_a_tenth_of_what_it_read() {
        assert_eq!(fallen_threshold(1, 2_000_000), 200_000);
        assert_eq!(fallen_threshold(1_000, 5_000), 1_000);
        assert_eq!(fallen_threshold(0, 9), 0);
        assert_eq!(fallen_threshold(1, u64::MAX), u32::MAX);
    }
}
