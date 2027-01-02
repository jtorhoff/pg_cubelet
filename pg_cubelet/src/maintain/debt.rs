//! When a rebuild pays: a scheduled index's search debt. The worker
//! warns of it and leaves the rebuild to the owner, who knows when
//! the server can take it; it rebuilds by size only
//! ([`super::Grown`]).
//!
//! What a rebuild saves is the codes its scans no longer read, so
//! that is what makes one due. Each round adds the searches since the
//! last one times what each read in excess, and the index is due
//! once that debt reaches `debt_threshold` times a rebuild's own
//! work ([`rebuild_codes`]). An index nobody searches never is, nor
//! one that reads no more than a fresh one, however much was
//! written. At a threshold of 1 this is rent-or-buy: searches and
//! rebuilds together cost at most about twice what the best moments
//! for a rebuild, known ahead, would (Karlin, Manasse, Rudolph and
//! Sleator, "Competitive Snoopy Caching", Algorithmica 1988).
//! Clean-room from the paper: no code from any proprietary or
//! third-party implementation.
//!
//! The excess is [`shadow`]'s reading less the one taken right after
//! the build, which stands for 0. A reading costs 5 to 11% of a
//! rebuild and is noisy, so a round takes one only after searches
//! that cost [`TEST_AFTER`] rebuilds and once a tenth of the rows
//! are new, averages it with the ones before and charges nothing
//! for a small one ([`Ledger::charged`]).
//!
//! Every search in `idx_scan` is charged as one that probes lists.
//! One that reads every list for a selective filter (mode L), which
//! no rebuild speeds up, is too: Postgres keeps one count.
//!
//! A round also measures the probe count anew once a fifth of the
//! rows are new since that was last done ([`recalibrate`]), whether
//! anything searched or not: recall falls with rows of new topics,
//! by about 0.3 points for each tenth of them and up to 0.7
//! (wiki_dpr, SIFT), and no debt shows it. A build keeps 1 to 2
//! points above its target. Rows not committed yet are counted
//! but cannot be measured, so it looks once more when the
//! transactions of that moment have ended.
//!
//! Work is counted in scanned codes, as calibration counts it, and
//! kept in rebuilds of the table as it was when it was done: the
//! rows counted between two tests rise with every update.

#![forbid(unsafe_code)]

#[cfg(feature = "pg_test")]
use std::cell::Cell;
use std::{
    cell::RefCell,
    time::{Duration, Instant},
};

use pgrx::{prelude::*, spi::Spi};

use super::recalibrate::{Recalibrated, measure_anew};
use crate::{
    engine::{
        buffer::{Index, OpenIndex},
        calibrate::RESCORE_COST,
        calibration_queries::{self, Purpose},
        heap::OpenTable,
        metapage::{self, MetaPage, QueriesSource},
        options,
        recalibrate::{self, Unmeasurable},
        shadow::{self, Reading, Untestable, rebuild_codes},
    },
    pg,
};

/// Search work, in rebuilds, between two tests.
const TEST_AFTER: f64 = 2.0;
/// The share of the rows new since the last test that makes another
/// worthwhile.
const CHANGED: f64 = 0.1;
/// The share of the rows new since the probe count was measured that
/// has it measured anew.
const OUTDATED: f64 = 0.2;
/// At most this share of new rows leaves a first reading a fresh
/// index's.
const FRESH_SHARE: f64 = 0.05;
/// Excess below this is noise: a reading strays by about 0.05 with
/// real queries, and by about 0.08 with rows of the table.
const NOISE: f64 = 0.05;
const NOISE_OF_ROWS: f64 = 0.10;

/// What the tests and calibrations of a round may take together:
/// once they have, the rest wait for the next round, first in turn
/// there. A round rebuilds what is due only after its checks, so the
/// many indexes of one owner, each with a costly table of queries,
/// would hold up every other's.
const TESTS_PER_ROUND: Duration = Duration::from_secs(60);

/// Whose turn it is to be tested.
struct Turns {
    spent: Duration,
    /// Those put off, the longest first.
    waiting: Vec<pg_sys::Oid>,
}

impl Turns {
    /// A new round, whose checks go through `scheduled`: those that
    /// wait come first.
    fn begin(
        &mut self,
        scheduled: &mut [pg_sys::Oid],
    ) {
        self.spent = Duration::ZERO;
        self.waiting.retain(|index| scheduled.contains(index));
        scheduled.sort_by_key(|index| {
            self.waiting
                .iter()
                .position(|waits| waits == index)
                .unwrap_or(usize::MAX)
        });
    }

    /// Whether `index` is tested in this round, or waits.
    fn takes(
        &mut self,
        index: pg_sys::Oid,
        most: Duration,
    ) -> bool {
        let takes = self.spent < most;
        if takes {
            self.waiting.retain(|waits| *waits != index);
        } else if !self.waiting.contains(&index) {
            self.waiting.push(index);
        }

        takes
    }
}

thread_local! {
    static TURNS: RefCell<Turns> = const {
        RefCell::new(Turns {
            spent: Duration::ZERO,
            waiting: Vec::new(),
        })
    };
}

/// Takes the time from then on off the round's, when dropped: a test
/// that raises spends it too.
struct Spends(Instant);

impl Drop for Spends {
    fn drop(&mut self) {
        let spent = self.0.elapsed();
        TURNS.with_borrow_mut(|turns| turns.spent += spent);
    }
}

/// Begins a round's tests ([`TESTS_PER_ROUND`]), and puts the
/// `scheduled` indexes that wait for one first.
pub(super) fn begin_tests(scheduled: &mut [pg_sys::Oid]) {
    TURNS.with_borrow_mut(|turns| turns.begin(scheduled));
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: in place of [`TESTS_PER_ROUND`].
    pub(crate) static TEST_TESTS_PER_ROUND: Cell<Option<Duration>> =
        const { Cell::new(None) };
}

fn tests_per_round() -> Duration {
    #[cfg(feature = "pg_test")]
    if let Some(most) = TEST_TESTS_PER_ROUND.get() {
        return most;
    }

    TESTS_PER_ROUND
}

/// What an index serves and holds, as a round finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Load {
    /// `idx_scan`.
    searches: i64,
    /// Rows inserted since the build.
    inserted: i64,
    rows: f64,
    /// Codes a search reads, its rescore among them.
    search: f64,
    /// Codes a rebuild costs.
    rebuild: f64,
}

/// A schedule's account of one build of its index.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Ledger {
    /// `idx_scan` when it was last brought up to date.
    searches: i64,
    /// Read in excess since the build, in rebuilds.
    debt: f64,
    /// Read since the last test, in rebuilds.
    untested: f64,
    /// The reading that stands for no excess.
    zero: Option<f64>,
    /// The excess, averaged over the tests.
    overread: f64,
    /// Whether the tests ran on `calibration_queries`.
    real_queries: bool,
    /// Whether the last test was put off: they could not be read.
    put_off: bool,
    /// The WAL timeline `searches` was counted on.
    timeline: i64,
    /// Rows inserted since the build, and records in the lists, at
    /// the last test; `None` before one.
    tested: Option<(i64, i64)>,
    /// The same when a round last measured the probe count; `None`
    /// while it is the build's.
    calibrated: Option<(i64, i64)>,
    /// The full transaction id every running transaction must have
    /// reached for the probe count to be measured once more: what it
    /// needed was in the way of one ([`calibrate_into`]).
    again_after: Option<i64>,
}

impl Ledger {
    /// An index's first round, or its first of a new build.
    fn opened(
        searches: i64,
        timeline: i64,
    ) -> Self {
        Ledger {
            searches,
            timeline,
            ..Ledger::default()
        }
    }

    /// After a failover the count is another server's, of searches
    /// from before this build too: it starts from here.
    fn count_from(
        &mut self,
        searches: i64,
        timeline: i64,
    ) {
        if self.timeline != timeline {
            self.searches = searches;
            self.timeline = timeline;
        }
    }

    /// The excess the next searches are charged with.
    fn charged(&self) -> f64 {
        let noise = if self.real_queries {
            NOISE
        } else {
            NOISE_OF_ROWS
        };

        if self.overread >= noise {
            self.overread
        } else {
            0.0
        }
    }

    /// Charges the searches since the last round.
    fn charge(
        &mut self,
        load: &Load,
    ) {
        // A count that fell was reset (`pg_stat_reset`, a crash).
        let new = if load.searches >= self.searches {
            load.searches - self.searches
        } else {
            load.searches
        };
        self.searches = load.searches;
        let read = new as f64 * load.search / load.rebuild;
        let over = self.charged();
        // `read` is the work with the excess in it.
        self.debt += read * over / (1.0 + over);
        self.untested += read;
    }

    /// Whether this round tests the index.
    fn wants_test(
        &self,
        load: &Load,
    ) -> bool {
        let Some((inserted, _)) = self.tested else {
            return true;
        };
        let new = (load.inserted - inserted) as f64;

        self.untested >= TEST_AFTER && new >= CHANGED * load.rows
    }

    /// The latest count of the records: rows inserted since the
    /// build by then, and the records. Of two at one count of
    /// inserts the lesser is the later: VACUUM only sweeps.
    fn counted(&self) -> Option<(i64, i64)> {
        [self.tested, self.calibrated]
            .into_iter()
            .flatten()
            .max_by_key(|&(inserted, records)| (inserted, -records))
    }

    /// Whether this round measures the probe count anew.
    fn wants_calibration(
        &self,
        load: &Load,
    ) -> bool {
        let then = self.calibrated.map_or(0, |(then, _)| then);

        (load.inserted - then) as f64 >= OUTDATED * load.rows
    }

    /// Queries that read the zero cannot be read now: puts the test
    /// off until as many searches again, rather than lose the zero
    /// to rows of the table. Once: false the second time in a row,
    /// when they may be gone for good.
    fn puts_off(&mut self) -> bool {
        if !self.real_queries || self.put_off {
            return false;
        }
        self.untested = 0.0;
        self.put_off = true;

        true
    }

    /// Takes a test's `reading`: `None` where it could not tell, and
    /// the last one stands.
    fn take(
        &mut self,
        reading: Option<Reading>,
        real_queries: bool,
        load: &Load,
    ) {
        self.untested = 0.0;
        self.put_off = false;
        let records = reading.map_or(load.rows as i64, |reading| {
            reading.records as i64
        });
        self.tested = Some((load.inserted, records));
        let Some(reading) = reading else {
            return;
        };
        // Queries of another kind read another zero, and another
        // excess.
        if self.real_queries != real_queries {
            self.zero = None;
            self.overread = 0.0;
            self.real_queries = real_queries;
        }
        let fresh = load.inserted as f64 <= FRESH_SHARE * load.rows;
        // Not fresh: this first reading is of the excess itself, with
        // no earlier one to average.
        if self.zero.is_none() && !fresh {
            self.zero = Some(shadow::FRESH);
            self.overread = reading.overread - shadow::FRESH;

            return;
        }
        let zero = *self.zero.get_or_insert(reading.overread);
        self.overread =
            f64::midpoint(self.overread, reading.overread - zero);
    }
}

/// A schedule's stored ledger, with the index file it is of.
struct Stored {
    threshold: f64,
    file: Option<pg_sys::Oid>,
    ledger: Ledger,
}

fn stored(index_relid: pg_sys::Oid) -> Option<Stored> {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        debt_threshold,
                        ledger_file,
                        searches,
                        debt,
                        untested,
                        zero_reading,
                        overread,
                        real_queries,
                        put_off,
                        timeline,
                        tested_inserted,
                        tested_records,
                        calibrated_inserted,
                        calibrated_records,
                        calibrate_after
                    FROM cubelet.index_maintenance
                    WHERE
                        index_relid::OID = $1
                "#,
                None,
                &[index_relid.into()],
            )
            .expect("pg_cubelet: reading a search ledger failed")
            .next()?;
        let inserted = crate::spi::opt(&row, "tested_inserted");
        let records = crate::spi::opt(&row, "tested_records");
        let calibrated = crate::spi::opt(&row, "calibrated_inserted")
            .zip(crate::spi::opt(&row, "calibrated_records"));

        Some(Stored {
            threshold: crate::spi::col(&row, "debt_threshold"),
            file: crate::spi::opt(&row, "ledger_file"),
            ledger: Ledger {
                searches: crate::spi::col(&row, "searches"),
                debt: crate::spi::col(&row, "debt"),
                untested: crate::spi::col(&row, "untested"),
                zero: crate::spi::opt(&row, "zero_reading"),
                overread: crate::spi::col(&row, "overread"),
                real_queries: crate::spi::col(&row, "real_queries"),
                put_off: crate::spi::col(&row, "put_off"),
                timeline: crate::spi::col(&row, "timeline"),
                tested: inserted.zip(records),
                calibrated,
                again_after: crate::spi::opt(&row, "calibrate_after"),
            },
        })
    })
}

fn store(
    index_relid: pg_sys::Oid,
    file: pg_sys::Oid,
    ledger: &Ledger,
) {
    Spi::run_with_args(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                ledger_file = $2,
                searches = $3,
                debt = $4,
                untested = $5,
                zero_reading = $6,
                overread = $7,
                real_queries = $8,
                tested_inserted = $9,
                tested_records = $10,
                put_off = $11,
                timeline = $12,
                calibrated_inserted = $13,
                calibrated_records = $14,
                calibrate_after = $15
            WHERE
                index_relid::OID = $1
        "#,
        &[
            index_relid.into(),
            file.into(),
            ledger.searches.into(),
            ledger.debt.into(),
            ledger.untested.into(),
            ledger.zero.into(),
            ledger.overread.into(),
            ledger.real_queries.into(),
            ledger.tested.map(|(inserted, _)| inserted).into(),
            ledger.tested.map(|(_, records)| records).into(),
            ledger.put_off.into(),
            ledger.timeline.into(),
            ledger.calibrated.map(|(inserted, _)| inserted).into(),
            ledger.calibrated.map(|(_, records)| records).into(),
            ledger.again_after.into(),
        ],
    )
    .expect("pg_cubelet: storing a search ledger failed");
}

/// Implements `cubelet._settle_debt`, for the worker's attempt:
/// brings `index_relid`'s ledger up to date, testing the index and
/// measuring its probe count anew if it is time, and says whether a
/// rebuild is due. False with no schedule and at a threshold of
/// infinity, which nothing reaches. `None`, and nothing changed,
/// while a lock on the table or the index would make it wait: a
/// later round charges the searches.
pub(crate) fn settle_debt(index_relid: pg_sys::Oid) -> Option<bool> {
    let Some(stored) = stored(index_relid) else {
        return Some(false);
    };
    if stored.threshold.is_infinite() {
        return Some(false);
    }
    // The table first, as DDL locks them.
    let table = OpenTable::of_index_if_free(index_relid)?;
    let open = OpenIndex::open_if_free(index_relid)?;
    let index = open.index();
    let meta = metapage::read(index);
    let file = index.relfilenode();
    let searches = searches(index_relid);
    // A build starts a new ledger.
    let before = (stored.file == Some(file)).then_some(stored.ledger);
    let mut ledger = before
        .unwrap_or_else(|| Ledger::opened(searches, pg::timeline()));
    ledger.count_from(searches, pg::timeline());
    let load = load(index, &meta, searches, ledger.counted());
    ledger.charge(&load);
    let tests = ledger.wants_test(&load);
    let outdated = ledger.wants_calibration(&load);
    let once_more = ledger
        .again_after
        .is_some_and(|xid| oldest_running_xid() >= xid);
    let calibrates = outdated || once_more;
    let its_turn = (tests || calibrates)
        && TURNS.with_borrow_mut(|turns| {
            turns.takes(index_relid, tests_per_round())
        });
    let _spends = its_turn.then(|| Spends(Instant::now()));
    if its_turn && tests {
        test_into(&mut ledger, &load, &table, index, &meta);
    }
    let due = ledger.debt >= stored.threshold;
    if its_turn && calibrates {
        calibrate_into(
            &mut ledger,
            &load,
            &table,
            index,
            &meta,
            outdated,
        );
    }
    // A round that changed nothing writes nothing: an idle server's
    // WAL stays quiet.
    if before != Some(ledger) {
        store(index_relid, file, &ledger);
    }

    Some(due)
}

/// Tests `index` into its `ledger`.
fn test_into(
    ledger: &mut Ledger,
    load: &Load,
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
) {
    if let Some(why) = shadow::refused(index, meta) {
        log_untestable(index, why);
        ledger.take(None, false, load);

        return;
    }
    let (queries, source) = draw_queries(
        table,
        index,
        meta,
        Purpose::WorkerTest(index.oid()),
    );
    if source == QueriesSource::Fallback && ledger.puts_off() {
        return;
    }
    let reading = measure(table, index, meta, queries);
    if let Err(why) = reading {
        log_untestable(index, why);
    }
    let real_queries = source == QueriesSource::Table;
    ledger.take(reading.ok(), real_queries, load);
}

/// Measures the probe count of `index` anew. Kept where its
/// `calibration_queries` cannot be read: rows of the table would
/// measure another, and mostly a lower one.
///
/// Those, or many of the new rows, may be out of reach only until
/// another transaction ends (a refresh of the queries, a load): it
/// looks once more after all of now have. Once: not again after a
/// look that is no longer `outdated`, or a table with many dead rows
/// would have it look every round. Such a second look counts the
/// rows as measured only if it saw them: the next comes a fifth
/// after the first.
fn calibrate_into(
    ledger: &mut Ledger,
    load: &Load,
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
    outdated: bool,
) {
    ledger.again_after = None;
    let running = pg::next_full_xid() as i64;
    let seen = calibrate(load, table, index, meta);
    if let Some(records) = seen.records.filter(|_| !seen.partly) {
        ledger.calibrated = Some((load.inserted, records));
    } else if outdated {
        let records = seen.records.unwrap_or(load.rows as i64);
        ledger.calibrated = Some((load.inserted, records));
        ledger.again_after = seen.partly.then_some(running);
    }
}

/// What [`calibrate`] saw of an index.
struct Seen {
    /// The records in its lists, where it was measured.
    records: Option<i64>,
    /// Whether a transaction may have been in the way of the rest.
    partly: bool,
}

/// [`calibrate_into`]'s look, said in the log.
fn calibrate(
    load: &Load,
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
) -> Seen {
    let name = quoted_name(index);
    let kept = |why: Unmeasurable| {
        log!("pg_cubelet: index {name} keeps its probe count: {why}")
    };
    let why = recalibrate::refused(index, meta, Some(load.rows));
    if let Some(why) = why {
        kept(why);

        return Seen {
            records: None,
            partly: false,
        };
    }
    let (queries, source) = draw_queries(
        table,
        index,
        meta,
        Purpose::WorkerCalibration(index.oid()),
    );
    let nothing = Seen {
        records: None,
        partly: true,
    };
    if source == QueriesSource::Fallback {
        return nothing;
    }

    match measure_anew(table, index, meta, queries, source) {
        Ok(new) => {
            log_recalibrated(&name, &new);

            Seen {
                records: Some(new.measured.records as i64),
                partly: new.measured.unseen,
            }
        }
        Err(why) => {
            kept(why);

            nothing
        }
    }
}

/// Says a count that changed, or that misses its target.
fn log_recalibrated(
    name: &str,
    new: &Recalibrated,
) {
    let found = &new.measured.found;
    if new.nprobe == new.old && found.reached {
        return;
    }
    let missed = if found.reached {
        String::new()
    } else {
        format!(", short of its target_recall of {}", new.target)
    };
    log!(
        "pg_cubelet: index {name} now probes {} lists by default, \
         {} before: recall@10 {:.3} on {} queries{missed}",
        new.nprobe,
        new.old,
        found.recall,
        found.samples
    );
}

/// The oldest transaction still running, as a full id.
fn oldest_running_xid() -> i64 {
    crate::spi::read_one::<i64>(
        r#"
            SELECT
                pg_catalog.pg_snapshot_xmin(
                    pg_catalog.pg_current_snapshot()
                )::TEXT::BIGINT
        "#,
        &[],
    )
    .expect("pg_cubelet: reading the oldest transaction failed")
    .expect("pg_cubelet: a snapshot has an xmin")
}

fn log_untestable(
    index: Index,
    why: Untestable,
) {
    let index = quoted_name(index);
    log!(
        "pg_cubelet: index {index} cannot be tested for overread, so \
         its last reading stands, or none: {why}. {}",
        why.remedy(&index).unwrap_or_default()
    );
}

/// `index`'s schema-qualified name, quoted, for the log.
fn quoted_name(index: Index) -> String {
    let (schema, name) =
        pg::relation_name(index.oid()).unwrap_or_default();

    crate::spi::format_sql("%I.%I", &[&schema, &name])
}

/// `idx_scan`: every search of the index, this server's alone (a
/// standby counts its own).
fn searches(index_relid: pg_sys::Oid) -> i64 {
    #[cfg(feature = "pg_test")]
    if let Some(searches) = TEST_SEARCHES.get() {
        return searches;
    }

    crate::spi::read_one::<i64>(
        "SELECT pg_catalog.pg_stat_get_numscans($1)",
        &[index_relid.into()],
    )
    .expect("pg_cubelet: reading idx_scan failed")
    .unwrap_or(0)
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the searches a round finds: Postgres reports them
    /// after the transaction a test runs in.
    pub(crate) static TEST_SEARCHES: Cell<Option<i64>> =
        const { Cell::new(None) };
}

fn load(
    index: Index,
    meta: &MetaPage,
    searches: i64,
    counted: Option<(i64, i64)>,
) -> Load {
    let inserted =
        i64::from(metapage::read_inserted_count_fresh(index));
    // The build's rows and every insert since, or what was last
    // counted, which VACUUM had swept, and those since.
    let rows = match counted {
        Some((then, records)) => records + (inserted - then).max(0),
        None => i64::from(meta.total_vectors) + inserted,
    }
    .max(1) as f64;
    let per_list = rows / f64::from(meta.n_lists.max(1));

    Load {
        searches,
        inserted,
        rows,
        search: f64::from(meta.default_nprobe()) * per_list
            + RESCORE_COST * f64::from(meta.default_pool()),
        rebuild: rebuild_codes(rows, meta.dim),
    }
}

/// The `calibration_queries` of `index`, drawn as the table's owner
/// for `purpose` ([`Purpose::WorkerTest`] reads less). `None` without
/// any, and, with a WARNING, for unusable ones
/// ([`QueriesSource::Fallback`]).
pub(super) fn draw_queries(
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
    purpose: Purpose,
) -> (Option<Vec<Vec<f32>>>, QueriesSource) {
    let opts = options::effective(index);
    let owner = table.owner();
    let drawn = pg::as_table_owner(owner, || {
        calibration_queries::draw(
            opts.calibration_queries.as_deref(),
            index.table_oid(),
            owner,
            meta.heap_attnum,
            meta.dim,
            meta.seed,
            shadow::QUERIES,
            purpose,
        )
    });
    let source = drawn.source();
    let queries =
        drawn.into_drawn().map(|drawn| drawn.vectors().to_vec());

    (queries, source)
}

/// The shadow test of `index` on `queries`, or on rows of `table`.
pub(super) fn measure(
    table: &OpenTable,
    index: Index,
    meta: &MetaPage,
    queries: Option<Vec<Vec<f32>>>,
) -> Result<Reading, Untestable> {
    let opts = options::effective(index);

    shadow::measure(index, table.heap(), meta, &opts, queries)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Once the minute is spent the rest wait, and come first in the
    /// next round, the one that waits longest before the others.
    #[test]
    fn indexes_wait_their_turn_to_be_tested() {
        let [a, b, c] = [1, 2, 3].map(pg_sys::Oid::from);
        let most = Duration::from_secs(60);
        let mut turns = Turns {
            spent: Duration::ZERO,
            waiting: Vec::new(),
        };
        let mut round = [a, b, c];
        turns.begin(&mut round);
        assert!(turns.takes(a, most));
        turns.spent += Duration::from_secs(61);
        assert!(!turns.takes(c, most));
        assert!(!turns.takes(b, most));

        turns.begin(&mut round);
        assert_eq!(round, [c, b, a]);
        assert!(turns.takes(c, most));
        turns.spent += Duration::from_secs(61);
        assert!(!turns.takes(b, most));
        assert!(!turns.takes(a, most));

        let mut round = [a, b, c];
        turns.begin(&mut round);
        assert_eq!(round, [b, a, c]);

        // One unscheduled meanwhile waits no longer.
        let mut round = [a, c];
        turns.begin(&mut round);
        assert_eq!(turns.waiting, [a]);
    }

    /// 1,000 rows of 768 dimensions: a rebuild is 1,000 searches.
    const LOAD: Load = Load {
        searches: 0,
        inserted: 0,
        rows: 1_000.0,
        search: 10_000.0,
        rebuild: 10_000_000.0,
    };

    fn at(
        searches: i64,
        inserted: i64,
    ) -> Load {
        Load {
            searches,
            inserted,
            ..LOAD
        }
    }

    fn reading(overread: f64) -> Option<Reading> {
        Some(Reading {
            records: 1_000,
            queries: 300,
            codes: 0.0,
            shadow_codes: 0.0,
            overread,
        })
    }

    fn close(
        a: f64,
        b: f64,
    ) -> bool {
        (a - b).abs() < 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn a_rebuild_costs_what_was_measured() {
        for (dim, low, high) in
            [(768, 9_083.0, 10_433.0), (128, 4_115.0, 4_811.0)]
        {
            let row = rebuild_codes(1.0, dim);
            assert!(
                row > 0.95 * low && row < 1.05 * high,
                "{dim}: {row}"
            );
        }
    }

    /// The first reading is the zero: a fresh index owes nothing,
    /// however often it is searched.
    #[test]
    fn a_fresh_index_runs_up_no_debt() {
        let mut ledger = Ledger::opened(500, 1);
        assert!(ledger.wants_test(&at(500, 0)));
        ledger.take(reading(-0.12), true, &at(500, 0));
        assert_eq!(ledger.zero, Some(-0.12));

        ledger.charge(&at(1_000_000, 0));

        assert_eq!((ledger.debt, ledger.charged()), (0.0, 0.0));
        assert_eq!(ledger.searches, 1_000_000);
        // No row is new: nothing to test.
        assert!(!ledger.wants_test(&at(1_000_000, 99)));
        assert!(ledger.wants_test(&at(1_000_000, 100)));
    }

    /// Searches at an excess of a quarter: a fifth of what they read
    /// is debt, so a rebuild is due after five times its work.
    #[test]
    fn searches_run_up_their_excess() {
        let mut ledger = Ledger::opened(0, 1);
        ledger.take(reading(-0.10), true, &at(0, 0));
        // Averaged with the 0 before it.
        ledger.take(reading(0.40), true, &at(0, 200));
        assert!(close(ledger.overread, 0.25), "{ledger:?}");

        ledger.charge(&at(4_999, 200));
        assert!(ledger.debt < 1.0, "{ledger:?}");
        ledger.charge(&at(5_000, 200));
        assert!(close(ledger.debt, 1.0), "{ledger:?}");
        // No search, no debt.
        ledger.charge(&at(5_000, 900));
        assert!(close(ledger.debt, 1.0), "{ledger:?}");
    }

    /// A fifth of the rows, searched or not, since the build or the
    /// last one.
    #[test]
    fn a_calibration_waits_for_new_rows_alone() {
        let mut ledger = Ledger::opened(0, 1);
        assert!(!ledger.wants_calibration(&at(9_999, 199)));
        assert!(ledger.wants_calibration(&at(0, 200)));
        ledger.calibrated = Some((200, 1_000));
        assert!(!ledger.wants_calibration(&at(0, 399)));
        assert!(ledger.wants_calibration(&at(0, 400)));
    }

    /// Whichever counted the records last says how many there are.
    #[test]
    fn the_latest_count_of_the_records_stands() {
        let mut ledger = Ledger::opened(0, 1);
        assert_eq!(ledger.counted(), None);
        ledger.calibrated = Some((500, 1_000));
        assert_eq!(ledger.counted(), Some((500, 1_000)));
        ledger.tested = Some((200, 9_000));
        assert_eq!(ledger.counted(), Some((500, 1_000)));
        ledger.tested = Some((700, 1_100));
        assert_eq!(ledger.counted(), Some((700, 1_100)));
        // The estimate a look that measured nothing leaves.
        ledger.calibrated = Some((700, 9_000));
        assert_eq!(ledger.counted(), Some((700, 1_100)));
    }

    #[test]
    fn a_test_waits_for_search_work_and_new_rows() {
        let mut ledger = Ledger::opened(0, 1);
        ledger.take(reading(-0.10), true, &at(0, 0));
        ledger.charge(&at(1_999, 500));
        assert!(!ledger.wants_test(&at(1_999, 500)));
        ledger.charge(&at(2_000, 500));
        assert!(ledger.wants_test(&at(2_000, 500)));
        ledger.take(reading(-0.10), true, &at(2_000, 500));
        assert!(!ledger.wants_test(&at(2_000, 900)), "tested");
    }

    /// Rows of the table read a shift worse, and stray more.
    #[test]
    fn a_small_excess_is_noise() {
        for (real, small, large) in
            [(true, 0.04, 0.06), (false, 0.09, 0.11)]
        {
            let mut ledger = Ledger {
                real_queries: real,
                overread: small,
                ..Ledger::default()
            };
            assert_eq!(ledger.charged(), 0.0, "{real}");
            ledger.overread = large;
            assert_eq!(ledger.charged(), large, "{real}");
        }
    }

    /// An index scheduled long after its build has no reading of it.
    #[test]
    fn a_late_first_reading_is_held_to_the_usual_zero() {
        let mut ledger = Ledger::opened(0, 1);
        ledger.take(reading(0.10), true, &at(0, 51));
        assert_eq!(ledger.zero, Some(shadow::FRESH));
        // Whole: no reading of 0 went before it.
        assert!(close(ledger.overread, 0.20), "{ledger:?}");
        ledger.take(reading(0.00), true, &at(0, 200));
        assert!(close(ledger.overread, 0.15), "then averaged");

        let mut early = Ledger::opened(0, 1);
        early.take(reading(0.10), true, &at(0, 50));
        assert_eq!(early.zero, Some(0.10));
    }

    /// `pg_stat_reset`: the count starts again, and the searches it
    /// shows are new ones.
    #[test]
    fn a_reset_count_loses_no_debt() {
        let mut ledger = Ledger {
            searches: 1_000,
            debt: 7.0,
            overread: 0.25,
            real_queries: true,
            ..Ledger::default()
        };
        ledger.charge(&at(10, 0));
        assert_eq!(ledger.searches, 10);
        // Ten searches of a thousandth, a fifth of each in excess.
        assert!(close(ledger.debt, 7.0 + 0.002), "{ledger:?}");
    }

    /// Updates counted as rows until a test counts them make both a
    /// search and a rebuild look larger: the debt they were charged
    /// at stands when the count falls back.
    #[test]
    fn a_debt_outlives_the_count_it_was_charged_at() {
        let mut ledger = Ledger {
            overread: 0.25,
            real_queries: true,
            ..Ledger::default()
        };
        let inflated = Load {
            rows: 11_000.0,
            search: 110_000.0,
            rebuild: 110_000_000.0,
            ..at(500, 10_000)
        };
        ledger.charge(&inflated);
        assert!(close(ledger.debt, 0.1), "{ledger:?}");
        ledger.charge(&at(500, 10_000));
        assert!(close(ledger.debt, 0.1), "{ledger:?}");
    }

    /// A failover: the new server's count, of its searches as a
    /// standby, is no news; those after it are.
    #[test]
    fn another_servers_count_is_not_charged() {
        let mut ledger = Ledger {
            overread: 0.25,
            real_queries: true,
            ..Ledger::opened(1_000, 1)
        };
        for (searches, timeline, debt) in
            [(100_000, 2, 0.0), (105_000, 2, 1.0), (105_000, 3, 1.0)]
        {
            ledger.count_from(searches, timeline);
            ledger.charge(&at(searches, 0));
            assert!(close(ledger.debt, debt), "{ledger:?}");
        }
    }

    /// A test that cannot tell leaves the excess, and is not run
    /// again at once; queries of another kind start another zero.
    #[test]
    fn a_reading_replaces_only_what_it_measured() {
        let mut ledger = Ledger::opened(0, 1);
        ledger.take(reading(-0.10), true, &at(0, 0));
        ledger.take(reading(0.30), true, &at(0, 200));
        let before = ledger.overread;
        ledger.take(None, true, &at(0, 400));
        assert_eq!(ledger.overread, before);
        assert_eq!(ledger.tested, Some((400, 1_000)));

        ledger.take(reading(0.10), false, &at(0, 600));
        assert_eq!(ledger.zero, Some(shadow::FRESH));
        assert!(!ledger.real_queries);
        assert!(close(ledger.overread, 0.20), "{ledger:?}");
    }

    /// Queries that cannot be read now cost a test its reading, not
    /// the ledger its zero; it waits for as many searches again.
    #[test]
    fn a_test_put_off_keeps_the_zero() {
        let mut ledger = Ledger::opened(0, 1);
        ledger.take(reading(-0.02), true, &at(0, 0));
        ledger.charge(&at(2_000, 500));
        assert!(ledger.wants_test(&at(2_000, 500)));
        assert!(ledger.puts_off());
        assert_eq!(ledger.zero, Some(-0.02));
        assert!(!ledger.wants_test(&at(2_000, 500)));
        ledger.charge(&at(4_000, 500));
        assert!(ledger.wants_test(&at(4_000, 500)));
        assert!(!ledger.puts_off(), "gone for good: rows it is");

        ledger.take(reading(-0.02), true, &at(4_000, 500));
        assert!(ledger.puts_off(), "read in between");
        // Rows read the zero: nothing to lose.
        ledger.take(reading(-0.05), false, &at(4_000, 500));
        assert!(!ledger.puts_off());
    }
}
