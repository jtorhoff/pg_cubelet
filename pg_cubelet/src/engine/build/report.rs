//! What the build tells the user: the NOTICEs and WARNINGs of a
//! fallback, a short sample or lists far from the origin,
//! calibration's result, and the hints that name the SQL to run next.

#![forbid(unsafe_code)]

use crate::engine::{
    buffer::Index,
    calibrate,
    calibration_queries::Drawn,
    kmeans,
    metric::{Metric, l2_norm},
    options::Options,
    rebuild::Rebuild,
};
use crate::{errors::Notice, spi::format_sql};

use super::{
    BuildCtx, Plan,
    memory::{Batches, DRAW_BYTES, memory_for, memory_hint},
};

/// Says that a build fell back
/// ([`Notice::notice_or_warning`]).
pub(super) fn report_fallback(
    message: String,
    hint: String,
) {
    Notice::new(message).hint(hint).notice_or_warning();
}

/// Says that the build, planned with lists, is flat: when it
/// `verb` them ("sampled", "read"), the table's `seen` live rows
/// held none for the index.
pub(super) fn report_no_rows(
    ctx: &BuildCtx,
    plan: &Plan,
    seen: u64,
    verb: &str,
) {
    let gone = if ctx.metric == Metric::Cosine {
        "gone, or zero vectors, which a cosine index leaves out,"
    } else {
        "gone"
    };
    let lost = if plan.drawn.is_some() {
        ", and calibration_queries is not used"
    } else {
        ""
    };
    report_fallback(
        format!(
            "pg_cubelet: the index is flat: the {seen} live rows \
             counted were {gone} when the build {verb} them{lost}"
        ),
        format!(
            "once the table has its rows: {}",
            Rebuild::of(ctx.idx).reindex()
        ),
    );
}

/// Says that the system refused the memory a held table takes
/// (within the setting): the build reads the table again. The
/// index is the same, the build slower.
pub(super) fn report_no_hold_memory() {
    report_fallback(
        "pg_cubelet: the system has no memory to hold the table's \
         rows: the build reads the table a second time"
            .to_string(),
        "nothing to do: the index is the same, only its build \
         slower. cubelet.build_work_mem is large enough to hold \
         the table, but the system had no memory free for it"
            .to_string(),
    );
}

/// Says that the count's random blocks held fewer live rows
/// (`seen`) than the k-means sample of the table's `live` rows
/// asks (`want`, for `n_lists` lists): it is of those rows. No
/// setting reads more blocks.
pub(super) fn report_short_count(
    seen: usize,
    want: usize,
    live: usize,
    n_lists: u32,
) {
    let (seen_a_list, want_a_list) =
        rows_a_list(seen, want, live, n_lists);
    report_fallback(
        format!(
            "pg_cubelet: k-means trains on {seen} sample rows, not \
             {want}: the table's rows were counted from random \
             blocks, which hold no more live rows"
        ),
        format!(
            "nothing to do: the index is built, its lists placed \
             from about {seen_a_list} sample rows each, not \
             {want_a_list}, which can cost a scan some speed at \
             a given recall"
        ),
    );
}

/// Sample rows a list: `seen` and `want` over the lists a batch
/// trains ([`kmeans::batch_lists`]), not `n_lists`. `want` is the
/// sample the table's `live` rows ask; it rounds up, so a short
/// sample never reads as the full one.
fn rows_a_list(
    seen: usize,
    want: usize,
    live: usize,
    n_lists: u32,
) -> (usize, usize) {
    (
        seen / kmeans::batch_lists(seen, n_lists),
        want.div_ceil(kmeans::batch_lists(live, n_lists)),
    )
}

/// A list whose centroid is this many times as far from the origin
/// as from its rows is far: what the centroid's rounding is off by
/// (`pages::Packed`) is then a sixth of that distance typically, and
/// at worst all of it.
const FAR: f64 = 1_000.0;

/// The share of the rows in far lists that is worth a WARNING, in
/// percent.
const FAR_ROWS: u64 = 10;

/// The rows in far lists ([`FAR`]), in percent of all, if they are
/// worth a WARNING ([`FAR_ROWS`]). `widths` are the lists' rows' mean
/// distances from the centroid. A list of one row is not far: its
/// centroid is the row but for the rounding, whatever its place.
/// Copies of a vector count, for their distances look like those of
/// different rows that rounding put in one list.
fn far_rows(
    centroids: &[Vec<f32>],
    counts: &[u32],
    widths: &[f64],
) -> Option<u64> {
    let rows = |n: &u32| u64::from(*n);
    let far: u64 = centroids
        .iter()
        .zip(counts)
        .zip(widths)
        .filter(|((centroid, n), width)| {
            **n > 1 && f64::from(l2_norm(centroid)) > FAR * **width
        })
        .map(|((_, n), _)| rows(n))
        .sum();
    let all: u64 = counts.iter().map(rows).sum();
    let percent = 100 * far / all.max(1);

    (percent >= FAR_ROWS).then_some(percent)
}

/// Warns if many rows are in lists far from the origin for their
/// width: rounded, their centroids blur into each other.
pub(super) fn report_far_lists(
    centroids: &[Vec<f32>],
    counts: &[u32],
    widths: &[f64],
) {
    let Some(far) = far_rows(centroids, counts, widths) else {
        return;
    };

    Notice::new(format!(
        "pg_cubelet: {far}% of the rows are in lists over {FAR} \
         times as far from the origin as from their own rows: the \
         index rounds their centroids too coarsely, and searches can \
         miss near rows"
    ))
    .hint(
        "leave components far larger than the rest, such as an id or \
         a timestamp, out of the vectors; for L2 distance, \
         subtracting the column's average from every row and query \
         also helps. If that many rows are copies of a few \
         vectors, nothing is wrong",
    )
    .warning();
}

/// What builds `index` after its build failed: the statement that
/// made it, which the error undoes, or the rebuild, once any copy it
/// leaves is dropped. A CREATE INDEX and an ALTER TABLE that rebuilds
/// the index (after which the old one is back) look alike here: the
/// hint holds for both. So do, on a table with new storage, a REINDEX
/// and the ALTER TABLE, VACUUM FULL or CLUSTER that rewrote it. A
/// REPACK's copy goes with the error: only the statement is named.
pub(super) fn retry_hint(index: Index) -> String {
    let again = "run the failed statement again";
    if index.is_repack_copy() {
        return again.to_string();
    }
    if !index.created_in_this_subxact() {
        let rebuild = Rebuild::of(index);
        let sql = match rebuild.drop_copy() {
            Some(drop) => {
                format_sql("%s; %s", &[&drop, &rebuild.reindex()])
            }
            None => rebuild.reindex(),
        };
        // A REINDEX alone would not redo what rewrote the table.
        if index.table_rewritten_in_this_subxact() {
            return format!("{again} (if a REINDEX: {sql})");
        }

        return sql;
    }
    // Not its definition: a statement on the partitioned table, or an
    // ATTACH PARTITION, made it.
    if index.is_partition() {
        return again.to_string();
    }

    format!("{again} (if a CREATE INDEX: {})", index.definition())
}

/// What the k-means sample takes of the build's memory, which can
/// fall short of it twice: of the rows drawn, and of a batch.
pub(super) struct Shortfall {
    /// Rows drawn, at most [`Budget::most_sample`].
    ///
    /// [`Budget::most_sample`]: super::memory::Budget::most_sample
    pub(super) drawn: usize,
    /// Rows a build of enough memory draws.
    pub(super) planned: usize,
    /// Bytes of a batch, of [`kmeans::MIN_ROWS_PER_LIST`] rows a
    /// list at least.
    pub(super) batch_bytes: u64,
    pub(super) batches: Batches,
}

/// Says where the memory is too little for the k-means sample, if
/// it is: for the rows `planned`, or for a batch.
pub(super) fn report_short_memory(
    ctx: &BuildCtx,
    short: &Shortfall,
) {
    let &Shortfall {
        drawn,
        planned,
        batch_bytes: batch,
        batches,
    } = short;
    let available = ctx.memory.batch(drawn, batches);
    const MB: u64 = 1 << 20;
    let reindex = Rebuild::of(ctx.idx).reindex();
    let client = crate::pg::is_client_backend();
    let setting = ctx.memory.bytes() / MB;
    let short_draw = drawn < planned;
    let short_batch = batch > available;
    // One setting for both: the draw of all `planned` rows, and
    // a batch beside it.
    let mut need = 0;
    if short_draw {
        need = 4 * planned as u64 * DRAW_BYTES;
    }
    if short_batch {
        need = need.max(memory_for(batch, planned, batches));
    }
    if short_draw {
        report_fallback(
            format!(
                "pg_cubelet: k-means trains on {drawn} sample rows, \
                 not {planned}: cubelet.build_work_mem ({setting} \
                 MB) draws no more"
            ),
            memory_hint(need, client, &reindex),
        );
    }
    if short_batch {
        report_fallback(
            format!(
                "pg_cubelet: the least batch of the k-means sample \
                 takes {} MB, {} MB more than \
                 cubelet.build_work_mem ({setting} MB) leaves it",
                batch.div_ceil(MB),
                (batch - available).div_ceil(MB)
            ),
            memory_hint(need, client, &reindex),
        );
    }
}

/// Says what calibration chose in a NOTICE.
pub(super) fn report_calibration(
    outcome: &calibrate::Outcome,
    opts: &Options,
    n_lists: usize,
    drawn: Option<&Drawn>,
    pinned: bool,
    seconds: f64,
) {
    let target = opts.target_recall;
    let sample = match drawn {
        Some(drawn) => {
            format!(
                "{} queries of {}",
                outcome.samples,
                drawn.table()
            )
        }
        None => format!("{} sample queries", outcome.samples),
    };

    if outcome.reached {
        Notice::new(format!(
            "pg_cubelet: calibrated for recall@10 {target}: probing \
             {} of {n_lists} lists and rescoring {} rows reached \
             {:.3} on {sample} ({seconds:.2} s)",
            outcome.nprobe, outcome.pool, outcome.recall
        ))
        .notice();
    } else {
        let hint = if pinned {
            "rescore_multiplier pins the pool: unset it to let the \
             build raise the pool, or lower target_recall"
        } else {
            "lower target_recall, or set cubelet.scan_fraction and \
             cubelet.rescore_multiplier by hand"
        };
        Notice::new(format!(
            "pg_cubelet: recall@10 {target} not reached on \
             {sample}: the best pair, probing {} of {n_lists} lists \
             and rescoring {} rows, reached {:.3} ({seconds:.2} s)",
            outcome.nprobe, outcome.pool, outcome.recall
        ))
        .hint(hint)
        .notice();
    }
}

/// The SQL that clears dead rows and calibrates on the rest: they
/// are removable once older transactions end, and this one if
/// `block` (a transaction block).
pub(crate) fn vacuum_hint(
    block: bool,
    table: &str,
    reindex: &str,
) -> String {
    let after = if block {
        "after COMMIT, once older transactions end"
    } else {
        "once older transactions end"
    };

    let sql = format_sql("VACUUM %s; %s", &[&table, &reindex]);

    format!("{after}: {sql}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The share is of rows, whatever the lists they are in, and
    /// warns from a tenth on; a flat index's centroid is the origin,
    /// so never far.
    #[test]
    fn a_tenth_of_the_rows_in_far_lists_is_worth_a_warning() {
        let far = vec![3_000.0, 4_000.0];
        let centroids =
            [far.clone(), far, vec![3.0, 4.0], vec![0.0; 2]];
        let share = |counts: [u32; 4], width| {
            far_rows(&centroids, &counts, &[width, width, 1.0, 1.0])
        };

        assert_eq!(share([9, 0, 80, 11], 4.9), None);
        assert_eq!(share([10, 0, 80, 10], 4.9), Some(10));
        assert_eq!(share([5, 5, 80, 10], 4.9), Some(10), "together");
        assert_eq!(share([30, 30, 30, 10], 5.1), None);
        assert_eq!(share([0; 4], 4.9), None);
    }

    /// Rows all at one distance from the centroid, as where rounding
    /// put every row in one list, are warned of; a row alone in its
    /// list is not.
    #[test]
    fn rows_all_as_far_from_the_centroid_are_warned_of() {
        let centroids = vec![vec![1.0]; 2];
        let rounding = [1.6e-4; 2];

        assert_eq!(
            far_rows(&centroids, &[500, 500], &rounding),
            Some(100)
        );
        assert_eq!(far_rows(&centroids, &[1, 1], &rounding), None);
    }

    /// The rows a list are the sample over the lists a batch
    /// trains (at most 100,000, at most the rows seen); the want
    /// figure rounds up, so a sample a few rows short still shows
    /// the lesser figure.
    #[test]
    fn rows_a_list_are_of_the_lists_a_batch_trains() {
        // 200,000 lists asked: a batch trains 100,000.
        assert_eq!(
            rows_a_list(150_000, 1_000_000, 1_000_000, 200_000),
            (1, 10)
        );
        // 1,000 lists asked of 50 rows seen: 50 lists.
        assert_eq!(rows_a_list(50, 5_000, 5_000, 1_000), (1, 5));
        assert_eq!(
            rows_a_list(2_780_000, 2_796_202, 5_000_000, 20_000),
            (139, 140)
        );
        assert_eq!(
            rows_a_list(2_500_000, 5_000_000, 5_000_000, 20_000),
            (125, 250)
        );
    }
}
