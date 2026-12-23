//! The `count` phase: rows and live rows, from every block or
//! random ones, and the k-means sample's center; a table that fits
//! half the memory is held here.

use pgrx::prelude::*;

use crate::engine::{
    heap::{IndexRow, ScanRange},
    kmeans::MAX_BATCH_ROWS,
    metric::Metric,
    source::{
        COUNT_BLOCKS, Count, HeldRows, Push, Reservoir, draw_blocks,
    },
};

use super::{
    BuildCtx, Counted, RowCount, check_rows,
    hooks::{
        never_hold, test_count_blocks, test_first_draw,
        test_hold_limit, test_no_hold_memory,
    },
    phases::{Phases, SCAN_SAMPLE_ROWS},
    report::report_no_hold_memory,
};

/// How many random blocks a count of a table of `blocks` reads
/// first: `None`, every block, for a held table or one of at most
/// [`COUNT_BLOCKS`].
fn first_draw(
    hold: bool,
    blocks: u32,
) -> Option<u32> {
    (!hold && blocks > COUNT_BLOCKS).then_some(COUNT_BLOCKS)
}

/// Most random blocks a count reads: past them it reads every block.
/// A draw is held in memory, and a scan starts at each run of it.
const MAX_DRAW: u32 = 4 * COUNT_BLOCKS;

/// After a count of `n` random blocks of `blocks`: `None` to keep
/// it, else the next draw (`Some(None)`: every block). A count that
/// looks flat (fewer than `threshold` rows, or none live) or saw
/// fewer live rows than a batch of the k-means sample draws four
/// times the blocks, up to [`MAX_DRAW`]. The sample's later batches
/// widen no count: they are of the rows seen, however few (a
/// `STORAGE PLAIN` column's rows a block are), and the build says
/// so ([`report_short_count`]).
///
/// [`report_short_count`]: super::report::report_short_count
fn next_draw(
    n: u32,
    blocks: u32,
    (rows, live, live_seen): (u64, u64, u64),
    threshold: u32,
) -> Option<Option<u32>> {
    let looks_flat = rows < u64::from(threshold) || live == 0;
    let enough = live_seen >= live.min(MAX_BATCH_ROWS as u64);
    if !looks_flat && enough {
        return None;
    }
    let more = n.saturating_mul(4);

    Some((more < blocks && more <= MAX_DRAW).then_some(more))
}

/// The `count` phase: rows with a vector and live rows, from every
/// block or from random ones, and the median of some live rows at
/// random; a table that fits half the memory is read and held,
/// returned for the later phases with its live rows, and never read
/// again.
pub(super) fn count_rows(
    ctx: &BuildCtx,
    phases: &mut Phases,
) -> (Counted, Option<(HeldRows, f64)>) {
    // SAFETY: `ambuild` holds the table open and locked.
    let table_bytes = unsafe { crate::pg::table_bytes(ctx.heap) };
    // SAFETY: as above.
    let blocks = unsafe { crate::pg::heap_blocks(ctx.heap) };
    let hold =
        !never_hold() && ctx.memory.holds(table_bytes, ctx.half);
    let mut draw = test_count_blocks()
        .or(test_first_draw())
        .or(first_draw(hold, blocks));
    let (counted, held) = loop {
        let chosen = draw
            .filter(|&n| n < blocks)
            .map(|n| draw_blocks(blocks, n, ctx.seed));
        let mut count = Count::default();
        let unit = ctx.metric == Metric::Cosine;
        let mut kept = Reservoir::new(ctx.seed, ctx.dim_n, unit);
        // Rows of some blocks are no table to build from.
        let mut held = (hold && chosen.is_none()).then(|| {
            let limit =
                test_hold_limit().unwrap_or(ctx.memory.bytes() / 2);
            HeldRows::new(ctx.dim_n, ctx.batch_rows, limit)
        });
        // A held table is not read again.
        let progress = held.is_some();
        let mut each = |row: IndexRow<'_>, alive: bool| {
            if !row.has_vector() {
                return;
            }
            count.add(alive);
            if count.rows_seen.is_multiple_of(SCAN_SAMPLE_ROWS as u64)
            {
                phases.sample();
            }
            let Some(rows) = held.as_mut() else {
                if alive {
                    kept.offer(|| {
                        ctx.read(&row, true)
                            .expect("a row with a vector")
                            .1
                    });
                }

                return;
            };
            let (entry, vector) =
                ctx.read(&row, alive).expect("a row with a vector");
            if alive {
                kept.offer(|| vector.clone());
            }
            let pushed = if test_no_hold_memory() {
                Push::NoMemory
            } else {
                rows.push(entry, &vector)
            };
            match pushed {
                Push::Held => {}
                Push::OverLimit => held = None,
                Push::NoMemory => {
                    report_no_hold_memory();
                    held = None;
                }
            }
        };
        let heap_rows = match &chosen {
            None => {
                let range = ScanRange::InOrder { progress };

                Some(ctx.scan(range, &mut each))
            }
            Some(chosen) => {
                ctx.scan_chosen(chosen, &mut each);

                None
            }
        };
        let held = held.zip(heap_rows);
        let read_blocks =
            chosen.as_ref().map_or(blocks, |c| c.len() as u32);
        let (rows, live) = count.table(read_blocks, blocks);
        let next = match (&chosen, draw) {
            (Some(_), Some(n)) if test_count_blocks().is_none() => {
                next_draw(
                    n,
                    blocks,
                    (rows, live, count.live_seen),
                    ctx.opts.small_n_threshold,
                )
            }
            _ => None,
        };
        if let Some(more) = next {
            draw = more;
            continue;
        }
        break (
            Counted {
                count,
                chosen,
                rows,
                live,
                center: kept.center(),
            },
            held,
        );
    };
    phases.end("count");
    debug1!(
        "pg_cubelet: build count read {} of {blocks} blocks",
        counted.chosen.as_ref().map_or(blocks, |c| c.len() as u32)
    );
    match &held {
        Some((rows, _)) => debug1!(
            "pg_cubelet: build holds the table's rows ({} bytes)",
            rows.bytes()
        ),
        None => debug1!("pg_cubelet: build streams the table's rows"),
    }

    let kind = if counted.chosen.is_none() {
        RowCount::Exact
    } else {
        RowCount::Estimate
    };
    check_rows(counted.rows, kind);

    (counted, held)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A held table is counted whole, a streamed one from random
    /// blocks past `COUNT_BLOCKS`.
    #[test]
    fn a_count_draws_blocks_only_of_a_large_streamed_table() {
        let max = COUNT_BLOCKS;

        for (hold, blocks, want) in [
            (false, 0, None),
            (false, max, None),
            (false, max + 1, Some(max)),
            (false, u32::MAX, Some(max)),
            (true, max + 1, None),
        ] {
            assert_eq!(first_draw(hold, blocks), want, "{blocks}");
        }
    }

    /// A random count widens fourfold while it looks flat or saw
    /// fewer live rows than a batch of the sample, up to every
    /// block.
    #[test]
    fn a_count_widens_until_it_sees_a_batch() {
        let enough = (500_000, 400_000, 100_000);
        assert_eq!(next_draw(10, 1_000, enough, 10_000), None);
        // Too few live rows seen.
        let short = (500_000, 400_000, 99_999);
        assert_eq!(
            next_draw(10, 1_000, short, 10_000),
            Some(Some(40))
        );
        // Flat-looking: below the threshold, or nothing live.
        let small = (9_999, 9_999, 9_999);
        assert_eq!(
            next_draw(10, 1_000, small, 10_000),
            Some(Some(40))
        );
        let dead = (500_000, 0, 0);
        assert_eq!(
            next_draw(10, 1_000, dead, 10_000),
            Some(Some(40))
        );
        // Four times past the table: every block.
        assert_eq!(next_draw(250, 1_000, short, 10_000), Some(None));
        // Past the most blocks drawn: every block.
        let max = u32::MAX;
        assert_eq!(
            next_draw(COUNT_BLOCKS, max, short, 10_000),
            Some(Some(MAX_DRAW))
        );
        assert_eq!(
            next_draw(MAX_DRAW, max, short, 10_000),
            Some(None)
        );
        // A table below a batch: every live row is enough.
        let few = (50_000, 30_000, 30_000);
        assert_eq!(next_draw(10, 1_000, few, 10_000), None);
    }
}
