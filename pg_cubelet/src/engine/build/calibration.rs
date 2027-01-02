//! Whether the build calibrates, on which queries, and the
//! `calibrate` phase on the written lists.

#![forbid(unsafe_code)]

// `pg_test`-only: the torn-page hook below reads it.
#[cfg(feature = "pg_test")]
use std::cell::Cell;

use pgrx::prelude::*;

use crate::errors::Notice;

use crate::engine::{
    buffer::{self, Index},
    calibrate,
    calibration_queries::{self, Drawn, Purpose},
    metapage::{self, Fallback, QueriesSource},
    metric::Metric,
    options::ASSUMED_TOP_K,
    rebuild::Rebuild,
};

use super::{
    BuildCtx, Counted, Plan, Trained, Written,
    phases::{Phase, Phases},
    report::{
        report_calibration, report_fallback, retry_hint, vacuum_hint,
    },
};
// `pg_test`-only, as `Cell` above.
#[cfg(feature = "pg_test")]
use super::hooks::TEST_PAGE_ENTRIES;

/// The lists as the build wrote them: each one's pages are
/// consecutive from its head (`write::write_lists`).
struct WrittenLists<'a> {
    index: Index<'a>,
    heads: &'a [u32],
    pages: Vec<u32>,
}

impl calibrate::ListPages for WrittenLists<'_> {
    fn count(
        &self,
        list: u32,
    ) -> u32 {
        self.pages[list as usize]
    }

    fn read(
        &self,
        list: u32,
        page: u32,
        out: &mut Vec<u8>,
    ) {
        assert!(
            page < self.pages[list as usize],
            "pg_cubelet: a page past list {list}'s chain"
        );
        let block = self.heads[list as usize] + page;
        let page = self.index.read(block, buffer::Lock::Share);
        #[cfg(feature = "pg_test")]
        let at = out.len();
        out.extend_from_slice(page.contents());

        #[cfg(feature = "pg_test")]
        if let Some((torn, n)) = TEST_PAGE_ENTRIES.with(Cell::get)
            && torn == block
        {
            out[at + 4..at + 8].copy_from_slice(&n.to_le_bytes());
        }
    }

    fn corrupt(
        &self,
        list: u32,
        page: Option<u32>,
        problem: &str,
    ) -> ! {
        let head = self.heads[list as usize];
        let place = match page {
            Some(page) => format!("page at block {}", head + page),
            None => format!("pages from block {head}"),
        };

        crate::errors::corrupt_index(format!(
            "pg_cubelet: corrupt list {place} — {problem}"
        ))
        .hint(retry_hint(self.index))
        .raise()
    }
}

/// Plans flat or clustered, and whether to calibrate; [`train`] can
/// still find the index flat. Says when `calibration_queries` goes
/// unused. Draws its sample before k-means, so a table of queries
/// that cannot be used fails a CREATE INDEX early.
///
/// [`train`]: super::train::train
pub(super) fn plan_calibration(
    ctx: &BuildCtx,
    counted: &Counted,
) -> Plan {
    let opts = ctx.opts;
    let (rows, live) = (counted.rows, counted.live);
    let is_flat = rows == 0
        || rows < u64::from(opts.small_n_threshold)
        || live == 0;
    if is_flat && opts.calibration_queries.is_some() && !ctx.rebuild {
        let why = if rows > 0 && live == 0 {
            format!("none of the table's {rows} rows is live")
        } else {
            format!(
                "{rows} rows, fewer than small_n_threshold = {}",
                opts.small_n_threshold
            )
        };
        Notice::new(format!(
            "pg_cubelet: calibration_queries is not used: the index \
             is flat ({why})"
        ))
        .notice();
    }
    let calibrating = !is_flat && live >= calibrate::MIN_ROWS as u64;
    let (drawn, queries_source) = if !calibrating {
        if !is_flat
            && opts.calibration_queries.is_some()
            && !ctx.rebuild
        {
            Notice::new(format!(
                "pg_cubelet: calibration_queries is not used: \
                 calibrating needs at least {} live rows, the table \
                 has {live}",
                calibrate::MIN_ROWS
            ))
            .notice();
        }
        (None, QueriesSource::Rows)
    } else {
        let draw = calibration_queries::draw(
            opts.calibration_queries.as_deref(),
            ctx.heap_id,
            ctx.owner,
            ctx.heap_attnum,
            ctx.dim,
            ctx.seed,
            calibrate::query_sample_size(live as usize),
            // The worker's REINDEX runs no code of the table's
            // owner to read them, as its tests run none.
            if !ctx.rebuild {
                Purpose::Create
            } else if crate::worker::is_this_process() {
                Purpose::WorkerRebuild(ctx.heap_id)
            } else {
                Purpose::Rebuild
            },
        );
        let source = draw.source();
        (draw.into_drawn(), source)
    };

    Plan {
        planned_flat: is_flat,
        calibrating,
        drawn,
        queries_source,
    }
}

/// Whether the build calibrates, decided once [`train`] has its
/// sample: the one answer the pass, the write and the `calibrate`
/// phase all read.
///
/// [`train`]: super::train::train
pub(super) enum Calibration<'a> {
    /// On the written lists, with these queries.
    Run(Vec<calibrate::Query<'a>>),
    /// Not calibrated, for the metapage's reason.
    Skip(Fallback),
}

impl<'a> Calibration<'a> {
    /// The queries the exact pass keeps distances for.
    pub(super) fn queries(&self) -> &[calibrate::Query<'a>] {
        match self {
            Calibration::Run(queries) => queries,
            Calibration::Skip(_) => &[],
        }
    }

    /// Why the metapage says the index is not calibrated.
    pub(super) fn fallback(&self) -> Fallback {
        match self {
            Calibration::Run(_) => Fallback::None,
            Calibration::Skip(fallback) => *fallback,
        }
    }
}

/// Runs calibration if the plan calls for it, the index is still
/// clustered and the sample kept [`calibrate::MIN_SAMPLES`]
/// queries; else skips it, saying why where that needs saying
/// ([`fallback`]).
pub(super) fn decide_calibration<'a>(
    ctx: &BuildCtx,
    counted: &Counted,
    plan: &'a Plan,
    trained: &'a Trained,
) -> Calibration<'a> {
    let queries =
        calibration_rows(plan.drawn.as_ref(), &trained.found);
    if plan.calibrating
        && !trained.is_flat
        && queries.len() >= calibrate::MIN_SAMPLES
    {
        return Calibration::Run(queries);
    }

    Calibration::Skip(fallback(ctx, counted, trained, &queries))
}

/// The queries calibration runs: the drawn table's, else the rows
/// the sampler kept (each leaves itself out).
fn calibration_rows<'a>(
    drawn: Option<&'a Drawn>,
    found: &'a [(calibrate::Tid, Vec<f32>)],
) -> Vec<calibrate::Query<'a>> {
    match drawn {
        Some(drawn) => {
            let vectors: Vec<&[f32]> =
                drawn.vectors().iter().map(Vec::as_slice).collect();
            calibrate::external_queries(&vectors)
        }
        None => found
            .iter()
            .map(|(tid, vector)| calibrate::Query {
                vector,
                leave_out: Some(*tid),
            })
            .collect(),
    }
}

/// Why an index [`decide_calibration`] does not calibrate goes
/// uncalibrated: none for a flat one or one of too few rows, else
/// too few live rows, which it says.
fn fallback(
    ctx: &BuildCtx,
    counted: &Counted,
    trained: &Trained,
    queries: &[calibrate::Query],
) -> Fallback {
    let (rows, live) = (counted.rows, counted.live);
    if trained.is_flat || rows < calibrate::MIN_ROWS as u64 {
        return Fallback::None;
    }
    let block = crate::pg::is_transaction_block();
    let mut hint = vacuum_hint(
        block,
        &ctx.idx.table_sql_name(),
        &Rebuild::of(ctx.idx).reindex(),
    );
    // `calibration_queries::draw` refuses fewer than `MIN_SAMPLES`:
    // only row queries fall short.
    let message = if live < calibrate::MIN_ROWS as u64 {
        format!(
            "pg_cubelet: not calibrated: {live} of the table's \
             {rows} rows are live, {} needed; the rest are dead \
             (updated or deleted, not yet vacuumed), and the \
             index takes the uncalibrated defaults",
            calibrate::MIN_ROWS
        )
    } else {
        let and_not_zero = if ctx.metric == Metric::Cosine {
            " and not zero vectors"
        } else {
            ""
        };
        if ctx.metric == Metric::Cosine {
            hint.push_str(
                ". VACUUM does not help where most of the rows \
                 have a zero vector: give them another first",
            );
        }
        format!(
            "pg_cubelet: not calibrated: {} of {} sample rows \
             were still live{} when the build read them, {} \
             needed, and the index takes the uncalibrated \
             defaults",
            queries.len(),
            calibrate::sample_size(live as usize),
            and_not_zero,
            calibrate::MIN_SAMPLES
        )
    };
    report_fallback(message, hint);

    Fallback::TooFewLive
}

/// Calibrate on the written lists, then write the metapage again.
pub(super) fn calibrate_written(
    ctx: &BuildCtx,
    written: Written,
    pass: calibrate::ExactPass,
    trained: &Trained,
    queries: &[calibrate::Query],
    plan: &Plan,
    phases: &mut Phases,
) {
    // Its work is per probe count and pool, not per row.
    phases.begin(Phase::Calibrate, 0);
    let Written {
        mut meta,
        heads,
        pages,
        counts,
        ..
    } = written;
    let opts = ctx.opts;
    let started = std::time::Instant::now();
    let lists = WrittenLists {
        index: ctx.idx,
        heads: &heads,
        pages,
    };
    let built = calibrate::Built {
        metric: ctx.metric,
        seed: ctx.seed,
        kernel: crate::engine::cpu_paths::kernel_for_scan(),
        dim: ctx.dim_n,
        has_filter: ctx.has_filter(),
        centroids: &trained.km.centroids,
        grouping: &trained.grouping,
        counts: &counts,
        pages: &lists,
    };
    let pinned_pool = (opts.rescore_multiplier > 0)
        .then(|| opts.rescore_multiplier * ASSUMED_TOP_K as u32);
    let settings = calibrate::Settings {
        target: opts.target_recall,
        pinned_pool,
        workers: ctx.parallelism,
    };
    let interrupt = || {
        check_for_interrupts();
        phases.sample();
    };
    let outcome = calibrate::calibrate(
        &built,
        &settings,
        queries,
        pass.finish(),
        &interrupt,
    );
    report_calibration(
        &outcome,
        opts,
        trained.km.centroids.len(),
        plan.drawn.as_ref(),
        pinned_pool.is_some(),
        started.elapsed().as_secs_f64(),
    );
    meta.calib_nprobe = outcome.nprobe;
    meta.calib_pool = outcome.pool;
    meta.calib_samples = outcome.samples;
    meta.calib_reached = outcome.reached;
    meta.calib_recall = outcome.recall as f32;
    meta.calib_queries = plan.queries_source;
    metapage::rewrite(ctx.idx, &meta);
    phases.end();
}
