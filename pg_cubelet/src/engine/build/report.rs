//! What the build tells the user: the NOTICEs and WARNINGs of a
//! fallback or a short sample, calibration's result, and the hints
//! that name the SQL to run next.

use pgrx::prelude::*;

use crate::engine::{
    buffer::Index, calibrate, calibration_queries::Drawn, kmeans,
    metric::l2_norm, options::Options, rebuild::Rebuild,
};
use crate::{errors::Notice, spi::format_sql};

use super::{
    BuildCtx,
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

/// Rows this close to a list's nearest, as a share of its distance,
/// count as its copies.
const COPIES: f32 = 1e-3;

/// How far a list's rows are from its centroid, without the copies of
/// one vector that lie nearest: at the centroid but for its rounding,
/// they would make any list narrow, and there is nothing to tell
/// apart in them. (A cosine index's copies can differ in their last
/// bits.)
#[derive(Clone, Debug)]
pub(super) struct Width {
    /// The least distance, of `copies` rows about as near, `near`
    /// the sum of theirs.
    least: f32,
    copies: u64,
    near: f64,
    /// The other rows, and the sum of their distances.
    rows: u64,
    sum: f64,
}

impl Default for Width {
    fn default() -> Self {
        Width {
            least: f32::INFINITY,
            copies: 0,
            near: 0.0,
            rows: 0,
            sum: 0.0,
        }
    }
}

impl Width {
    /// A row `distance` from the centroid.
    pub(super) fn add(
        &mut self,
        distance: f32,
    ) {
        if distance > self.least * (1.0 + COPIES) {
            self.rows += 1;
            self.sum += f64::from(distance);

            return;
        }
        if distance * (1.0 + COPIES) < self.least {
            self.rows += self.copies;
            self.sum += self.near;
            (self.copies, self.near) = (0, 0.0);
        }
        self.least = self.least.min(distance);
        self.copies += 1;
        self.near += f64::from(distance);
    }

    /// Whether the rows lie [`FAR`] nearer to `centroid` than it to
    /// the origin, on average.
    fn is_far(
        &self,
        centroid: &[f32],
    ) -> bool {
        f64::from(l2_norm(centroid)) * self.rows as f64
            > FAR * self.sum
    }
}

/// The rows in far lists ([`FAR`]), in percent of the index's
/// `total`, if they are worth a WARNING ([`FAR_ROWS`]).
fn far_rows(
    centroids: &[Vec<f32>],
    total: u64,
    widths: &[Width],
) -> Option<u64> {
    let far: u64 = centroids
        .iter()
        .zip(widths)
        .filter(|(centroid, width)| width.is_far(centroid))
        .map(|(_, width)| width.rows)
        .sum();
    let percent = 100 * far / total.max(1);

    (percent >= FAR_ROWS).then_some(percent)
}

/// Warns if many rows are in lists far from the origin for their
/// width: rounded, their centroids blur into each other.
pub(super) fn report_far_lists(
    centroids: &[Vec<f32>],
    total: u64,
    widths: &[Width],
) {
    let Some(far) = far_rows(centroids, total, widths) else {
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
         also helps",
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
        notice!(
            "pg_cubelet: calibrated for recall@10 {target}: probing \
             {} of {n_lists} lists and rescoring {} rows reached \
             {:.3} on {sample} ({seconds:.2} s)",
            outcome.nprobe,
            outcome.pool,
            outcome.recall
        );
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

    fn width(distances: impl IntoIterator<Item = f32>) -> Width {
        let mut width = Width::default();
        for distance in distances {
            width.add(distance);
        }

        width
    }

    /// The share counts rows, not lists, and warns from a tenth on; a
    /// flat index's centroid is the origin, so never far.
    #[test]
    fn a_tenth_of_the_rows_in_far_lists_is_worth_a_warning() {
        let centroids =
            [vec![3_000.0, 4_000.0], vec![3.0, 4.0], vec![0.0; 2]];
        // A nearest row, which counts as its own copies, and `n`.
        let list = |n, at: f32| {
            width([at / 2.0].into_iter().chain(vec![at; n]))
        };
        let far = |n, at| {
            let widths = [list(n, at), list(50, 1.0), list(9, 1.0)];

            far_rows(&centroids, 100, &widths)
        };

        assert_eq!(far(9, 4.9), None);
        assert_eq!(far(10, 4.9), Some(10));
        assert_eq!(far(30, 4.9), Some(30));
        assert_eq!(far(30, 5.1), None);
        assert_eq!(far_rows(&centroids, 0, &[]), None);
    }

    /// Copies of a vector at the centroid say nothing of the list's
    /// width, whichever rows come first; nor is a list of nothing
    /// else far.
    #[test]
    fn copies_do_not_make_a_list_narrow() {
        let centroid = [1.0];
        // Rounding puts the copies a 6,000th from the centroid, the
        // last bits of a normalized one a little apart.
        let copies =
            |n: usize| (0..n).map(|i| [1.6e-4, 1.600_01e-4][i % 2]);

        assert!(!width(copies(1_000)).is_far(&centroid));
        for mut rows in [
            copies(1_000).chain([0.6]).collect::<Vec<f32>>(),
            copies(1_000).chain(vec![0.6; 9]).collect(),
        ] {
            assert!(!width(rows.iter().copied()).is_far(&centroid));
            rows.reverse();
            assert!(!width(rows).is_far(&centroid));
        }
        let narrow = (0..1_000).map(|i| 1e-4 + i as f32 * 1e-6);
        assert!(width(narrow).is_far(&centroid), "no copies");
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
