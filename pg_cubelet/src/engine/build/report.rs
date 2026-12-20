//! What the build tells the user: the NOTICEs and WARNINGs of a
//! fallback or a short sample, calibration's result, and the hints
//! that name the SQL to run next.

use pgrx::prelude::*;

use crate::engine::{
    buffer::Index, calibrate, calibration_queries::Drawn, kmeans,
    options::Options, rebuild::Rebuild,
};

use super::{
    BuildCtx,
    memory::{DRAW_BYTES, memory_for, memory_hint},
};

/// Says that a build fell back: a NOTICE to a
/// client, a WARNING in any other backend (the `auto_maintain`
/// worker): no client sees a NOTICE there, and the default
/// `log_min_messages` drops it.
pub(super) fn report_fallback(
    message: String,
    hint: String,
) {
    if crate::pg::is_client_backend() {
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            message,
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    } else {
        report_warning(message, hint);
    }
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

/// A WARNING with a hint.
fn report_warning(
    message: String,
    hint: String,
) {
    pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_WARNING,
        message,
        pgrx::function_name!(),
    )
    .set_hint(hint)
    .report(PgLogLevel::WARNING);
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
            Some(drop) => format!("{drop}; {}", rebuild.reindex()),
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

/// Says where the memory is too little for the k-means sample:
/// it draws `full` rows of the `planned` ([`most_sample`]), or a
/// least batch ([`kmeans::MIN_ROWS_PER_LIST`]) of `batch` bytes
/// is over the `available`.
///
/// [`most_sample`]: super::memory::most_sample
pub(super) fn report_short_memory(
    ctx: &BuildCtx,
    (full, planned): (usize, usize),
    (batch, available): (u64, u64),
    in_batches: bool,
) {
    const MB: u64 = 1 << 20;
    let reindex = Rebuild::of(ctx.idx).reindex();
    let client = crate::pg::is_client_backend();
    let setting = ctx.memory / MB;
    let short_draw = full < planned;
    let short_batch = batch > available;
    // One setting for both: the draw of all `planned` rows, and
    // a batch beside it.
    let mut need = 0;
    if short_draw {
        need = 4 * planned as u64 * DRAW_BYTES;
    }
    if short_batch {
        need = need.max(memory_for(batch, planned, in_batches));
    }
    if short_draw {
        report_fallback(
            format!(
                "pg_cubelet: k-means trains on {full} sample rows, \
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
        pg_sys::panic::ErrorReport::new(
            PgSqlErrorCode::ERRCODE_SUCCESSFUL_COMPLETION,
            format!(
                "pg_cubelet: recall@10 {target} not reached on \
                 {sample}: the best pair, probing {} of {n_lists} \
                 lists and rescoring {} rows, reached {:.3} \
                 ({seconds:.2} s)",
                outcome.nprobe, outcome.pool, outcome.recall
            ),
            pgrx::function_name!(),
        )
        .set_hint(hint)
        .report(PgLogLevel::NOTICE);
    }
}

/// The SQL that clears dead rows and calibrates on the rest: they
/// are removable once older transactions end, and this one if
/// `block` (a transaction block).
pub(super) fn vacuum_hint(
    block: bool,
    table: &str,
    reindex: &str,
) -> String {
    let after = if block {
        "after COMMIT, once older transactions end"
    } else {
        "once older transactions end"
    };

    format!("{after}: VACUUM {table}; {reindex}")
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The hint waits for COMMIT inside a transaction block, and
    /// only for older transactions outside one.
    #[test]
    fn the_vacuum_hint_waits_for_the_commit_in_a_block() {
        assert_eq!(
            vacuum_hint(true, "s.t", "REINDEX INDEX s.i"),
            "after COMMIT, once older transactions end: VACUUM s.t; \
             REINDEX INDEX s.i"
        );
        assert_eq!(
            vacuum_hint(false, "s.t", "REINDEX INDEX s.i"),
            "once older transactions end: VACUUM s.t; REINDEX INDEX \
             s.i"
        );
    }
}
