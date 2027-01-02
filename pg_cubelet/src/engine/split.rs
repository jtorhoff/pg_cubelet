//! List splits, run by `amvacuumcleanup`: an index's lists stay near
//! the size a build would give its rows, instead of growing until a
//! REINDEX. The split of SPFresh's LIRE protocol (Xu et al.,
//! "SPFresh: Incremental In-Place Update for Billion-Scale Vector
//! Search", SOSP 2023), without its reassignment of neighbours' rows:
//! 2-means (Lloyd's, seeded by k-means++: Arthur & Vassilvitskii,
//! "k-means++: The Advantages of Careful Seeding", SODA 2007) parts
//! a list grown past a bound in two. Clean-room from the papers: no
//! code from any proprietary or third-party implementation.
//!
//! ## When
//! A build of `n` rows into `L` lists has `n / L` rows a list, and
//! the default `L = sqrt(n)` gives a fresh build of `n'` rows
//! `sqrt(n n') / L`: a list over [`SPLIT_FACTOR`] times that is
//! split. Simulated on SIFT1M and wiki_dpr at up to 4x growth and
//! with topics the build never saw, splits kept the scan cost at
//! matched recall within -4..+10% of a fresh build, where the
//! unsplit index paid +6..+50%.
//!
//! An index built flat (`MetaPage::built_flat`) has one list, split
//! once it holds `small_n_threshold` rows as if the index had been
//! built with that many ([`flat_split_bound`]). Halving one list
//! again and again parts the rows worse than k-means does: at 20,000
//! rows loaded at once, a search read about three times a fresh
//! build's records for recall@10 0.95, where the whole list is far
//! more. So the maintenance worker rebuilds such an index all the
//! same (`maintain::outgrown`). A filtered one has its filter values
//! counted anew before each VACUUM's splits
//! ([`count_filter_values`]).
//!
//! ## How, for list `l`
//! 1. 2-means on a sample of `l`'s rows, read from the heap
//!    (`heap::Fetch::split_read`), into centroids `c1` and `c2`.
//! 2. Take two chain ids in the metapage, then stream `l`'s rows into
//!    chain `A` (nearer `c1`) or `B`, encoded anew, on pages nothing
//!    names. A row with no tuple left is dead and dropped. No buffer
//!    lock is held between rows ([`ChainWriter`]): the VACUUM stays
//!    cancellable.
//! 3. Catch up: inserts append to `l` all the while, and only append,
//!    so the rows past the last one read are the new ones. Copy them
//!    in rounds, each of the rows there when it starts, until `l`'s
//!    tail, locked exclusively, holds none. A list that inserts keep
//!    ahead of ([`MAX_ROUNDS`], or a round longer than both the one
//!    before and a page) stays whole.
//! 4. Publish under that lock: set the `SEALED` flag on the tail,
//!    then, in one WAL record, entry `l` becomes `(c1, A)`, a new
//!    last entry of its group (`pages`) `(c2, B)`, and the metapage
//!    counts the list and moves its generation. An insert that
//!    waited for the lock finds the seal and the generation moved,
//!    and reads the directory again (`engine::insert`).
//! 5. Stamp the tail ("Page reuse").
//!
//! A directory read before 4 names `l`'s old chain, one read after it
//! `A` and `B`: each row is in one list of any directory. A scan
//! keeps the directory it has, and one that began before 4 may take
//! an old one that is shared (`scan::directory`). The old chain's
//! pages stay as they were until they are reused.
//!
//! ## Sparse lists
//! Inserts only append (`engine::insert`) and VACUUM empties a page
//! where it is (`engine::vacuum`): under updates a list's chain
//! grows while its rows do not, and every probe of it reads the
//! emptied pages. A list whose chain holds over [`SPARSE_FACTOR`]
//! times the pages its rows fill is copied into a new chain, its
//! records as they are (the centroid stays, and no heap row is
//! read), by 2 and 3; in 4 its entry takes the new chain and the
//! metapage moves its generation, and 5 follows. A list
//! past its bound is split instead, which fills its pages too.
//!
//! A session keeps a directory it read only if no list was published
//! meanwhile, and a rewrite takes less than that read: lists
//! rewritten one after another would hold searches and inserts up
//! until the last. So they are rewritten in runs of [`TOGETHER`]: all
//! of a run are copied (2, 3), and only then published (4), one right
//! after another. VACUUM reads the directory before the next run, so
//! the others get theirs too.
//!
//! After an error that is not the list's (a full disk) VACUUM copies
//! no more, and publishes only the copies no row came after.
//!
//! ## Page reuse
//! After 4 no entry names `l`'s old chain, but a scan that read the
//! old directory may still read it. So 5 stamps the sealed tail with
//! the next full transaction id, as nbtree does a deleted page: the
//! scan took its snapshot before, and the chain's pages are reused
//! once no snapshot is as old. A chain waits for its own stamp alone,
//! whatever is retired after it.
//!
//! The metapage keeps the oldest stamp. A VACUUM past it reads every
//! page ([`recycle`]), writes those it may free
//! (`pages::free_page_body`) and records them in the free space map,
//! where `Index::allocate` finds them. A page is dead when its chain
//! id is no list's and none of the directory's own: only this module
//! and `engine::regroup` write chains of new ids, and inserts extend
//! only chains an entry names. A dead chain without a sealed page has
//! no stamp, and goes with the first VACUUM that reads the pages: it
//! was never published, so no scan read it, or it was the
//! directory's, whose readers look whether the generation moved. An
//! interrupted VACUUM has the next one read them, whatever waits.
//! Nothing holds a standby's queries against a stamp (but
//! `hot_standby_feedback`): a scan checks every page's chain id
//! (`chain::Walker::chain_pages`) and is cancelled where a reused
//! page carries another.
//!
//! ## Interruption
//! Until 4 nothing names the new chains, so a split that stops leaves
//! `l` whole. The metapage's split flag is set before the first split
//! or rewrite and cleared after the last: a crash or a cancel between
//! leaves at most unnamed pages, which the next VACUUM frees. One
//! between 4 and 5 leaves a retired chain without a stamp, which the
//! next VACUUM gives it. One between 4's seal and its record also
//! leaves the seal: if the generation has not moved, inserts go on
//! appending, and if another list's publish moved it, they do once
//! they read the directory again. A cancel before a run is published
//! loses its copies.
//!
//! Each split or rewrite runs in a subtransaction of its own, and
//! `amvacuumcleanup` runs the whole in one: an error is a WARNING,
//! and the other lists and the VACUUM go on. A list whose split came
//! to nothing (an error, too few rows, rows alike, a half left empty,
//! inserts it could not catch up with) keeps its row count on its
//! head and is not tried again until it has grown a quarter; so does
//! a half past the bound and nearly as long as its list was. After an
//! error that is not the list's (`Caught::transient`: a full disk)
//! the next VACUUM tries it again.

#![forbid(unsafe_code)]

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    num::NonZeroU64,
};

// The test failure point's.
#[cfg(feature = "pg_test")]
use std::cell::Cell;

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock, PageBuf, PageImage, corrupt},
    cache::Directory,
    chain::{
        Chain, ChainRef, DirBlock, Walker, place_of, read_chain_page,
    },
    heap::{Heap, SplitRead, tid_of},
    metapage::{self, INVALID_BLOCK, MetaPage, SplitFields},
    metric::{Metric, exact_key, in_index_space},
    options::{self, MAX_N_LISTS},
    pages::{self, Geometry, ListBody, ListPage, ListRecord, Packed},
    rabitq,
    regroup::regroup,
    rng::{SplitMix64, domain},
    rotation::Rotation,
    scan::{cached_directory, cached_rotation},
    shadow::lists_for,
    sorter::{User, Values},
    stats::{self, FilterStats},
};
use crate::{errors::Notice, guard::Caught};

/// How far past a fresh build's list size a list grows before it is
/// split (module docs): its halves then hold about 0.75 of it.
pub(crate) const SPLIT_FACTOR: f64 = 1.5;
/// Lloyd iterations of a split's 2-means.
const ITERATIONS: usize = 10;
/// Runs of 2-means a split picks the best of.
const RESTARTS: usize = 4;
/// A list of fewer rows is not split, whatever the bound: its halves
/// would be too small to estimate centroids from.
const MIN_SPLIT_ROWS: usize = 64;
/// Rounds of a split's catch-up before it gives up. A row takes less
/// to copy than to insert, so a few usually do.
const MAX_ROUNDS: usize = 100;
/// A half past the bound is split again in the same VACUUM only below
/// this share of the list it came from.
const SHRINK: f64 = 0.9;
/// The sparse lists rewritten in one run (module docs): the more, the
/// longer the wait at its end, the fewer, the more often it comes.
const TOGETHER: usize = 4_096;
/// A list is rewritten once its chain holds more than this many
/// times the pages its rows fill (module docs, "Sparse lists"): a
/// row is copied once for as many rows deleted. With the old chain,
/// which stays until the VACUUM after, the list pages come to about
/// this plus one times a fresh index's.
const SPARSE_FACTOR: usize = 2;

/// What one VACUUM's [`maintain`] did, for its log line.
#[derive(Debug, Default)]
pub(crate) struct Outcome {
    pub(crate) splits: u32,
    /// Rows of split lists with no heap tuple left: dropped.
    pub(crate) dead: u64,
    /// Pages written free for reuse.
    pub(crate) freed: u32,
    /// Sparse lists rewritten onto full pages.
    pub(crate) compacted: u32,
    /// Sparse lists left as they were: inserts kept ahead of the
    /// copy, or an error stopped it.
    pub(crate) sparse_left: u32,
    /// The groups the lists were put in anew (`engine::regroup`).
    pub(crate) regrouped: Option<u32>,
    /// Lists past the bound left unsplit, by why.
    pub(crate) unsplit: Unsplit,
    /// A VACUUM a crash or a cancel cut short was cleaned up after.
    pub(crate) repaired: bool,
    /// Lists an error stopped: the others went on.
    pub(crate) failed: Vec<Failure>,
}

/// An error [`maintain`] went on after.
#[derive(Debug)]
pub(crate) struct Failure {
    /// The list's chain id when it failed.
    pub(crate) chain: u32,
    pub(crate) step: Step,
    /// Whether the list waits to grow before it is split again, not
    /// just for the next VACUUM.
    pub(crate) waits: bool,
    pub(crate) caught: Caught,
}

impl Failure {
    /// The WARNING of it.
    pub(crate) fn warn(
        &self,
        index: Index,
    ) {
        let chain = self.chain;
        let what = match self.step {
            Step::Split => {
                format!(
                    "the split of the list of chain {chain} stopped"
                )
            }
            Step::Mark => {
                format!(
                    "marking the list of chain {chain} to wait \
                     stopped"
                )
            }
            Step::Repair => {
                format!(
                    "cleaning up after the list of chain {chain} \
                     stopped"
                )
            }
            Step::Compact => {
                format!(
                    "the rewrite of the sparse list of chain \
                     {chain} stopped"
                )
            }
            Step::Retire => {
                format!(
                    "stamping the old pages of the list of chain \
                     {chain} stopped"
                )
            }
        };
        let next = match (self.waits, self.step) {
            (true, _) => {
                "the list is tried again once it has grown a quarter"
            }
            (false, Step::Split | Step::Mark) => {
                "the next VACUUM may try to split the list again"
            }
            (false, Step::Repair) => {
                "the next VACUUM may try the list again; a later \
                 one frees the pages this one wrote"
            }
            (false, Step::Compact) => {
                "the next VACUUM tries again; it or a later one \
                 frees the pages this one wrote"
            }
            (false, Step::Retire) => {
                "the list was split or rewritten; a later VACUUM \
                 stamps its old pages, and one after that frees them"
            }
        };
        warn_of(index, &what, next, &self.caught);
    }
}

/// What a [`Failure`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Split,
    /// Marking the list to wait after its split came to nothing, or
    /// having the pages it wrote looked for.
    Repair,
    /// Marking a half nearly as long as its list, for it to wait.
    Mark,
    /// Rewriting a sparse list.
    Compact,
    /// Stamping a retired chain.
    Retire,
}

/// A WARNING of an error the VACUUM went on after: its SQLSTATE and
/// DETAIL, what comes `next`, and its own HINT, else where to look if
/// it comes back.
pub(crate) fn warn_of(
    index: Index,
    what: &str,
    next: &str,
    caught: &Caught,
) {
    let detail = caught
        .detail
        .as_ref()
        .map_or(String::new(), |detail| format!(" {detail}"));
    let hint = caught.hint.clone().unwrap_or_else(|| {
        format!(
            "if it comes back: SELECT * FROM cubelet.doctor(), or {}",
            index.reindex_hint()
        )
    });

    Notice::new(format!(
        "pg_cubelet: index {}: {what}: {}",
        index.qualified_name(),
        caught.message
    ))
    .detail(format!(
        "SQLSTATE {}; the VACUUM went on; {next}.{detail}",
        crate::guard::sqlstate(caught.code)
    ))
    .hint(hint)
    .warning();
}

/// Lists past the bound a VACUUM left unsplit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unsplit {
    /// Too few rows left.
    pub(crate) too_few: u32,
    /// Rows 2-means cannot part (all alike), or a half left empty.
    pub(crate) unparted: u32,
    /// Split, but a half stayed nearly as long as the list was.
    pub(crate) not_shrunk: u32,
    /// Not grown since a split of it came to nothing.
    pub(crate) waiting: u32,
    /// Inserts kept ahead of the copy.
    pub(crate) busy: u32,
    /// At `MAX_N_LISTS`.
    pub(crate) full: u32,
}

impl Outcome {
    /// Warns of `failure` at once, as a cancel later in the VACUUM
    /// would lose it, and counts it.
    fn fail(
        &mut self,
        index: Index,
        failure: Failure,
    ) {
        failure.warn(index);
        self.failed.push(failure);
    }

    /// Nothing done and nothing wrong: no log line. Every field, so
    /// a new one cannot be left out.
    pub(crate) fn is_empty(&self) -> bool {
        let Outcome {
            splits,
            dead,
            freed,
            compacted,
            sparse_left,
            regrouped,
            unsplit,
            repaired,
            failed,
        } = self;

        *splits == 0
            && *dead == 0
            && *freed == 0
            && *compacted == 0
            && *sparse_left == 0
            && regrouped.is_none()
            && *unsplit == Unsplit::default()
            && !repaired
            && failed.is_empty()
    }
}

/// The rows a list must exceed to be split: [`SPLIT_FACTOR`] times
/// `sqrt(rows * built_rows) / built_lists` (module docs). `None`
/// without a build to scale from.
pub(crate) fn split_bound(
    rows: u64,
    built_rows: u32,
    built_lists: u32,
) -> Option<f64> {
    if built_rows == 0 || built_lists == 0 {
        return None;
    }
    let fresh = (rows as f64 * f64::from(built_rows)).sqrt()
        / f64::from(built_lists);

    Some((SPLIT_FACTOR * fresh).max(MIN_SPLIT_ROWS as f64))
}

/// [`split_bound`] of an index built flat, whose build made no lists
/// to scale from: as if it had been built on `small_n_threshold`
/// rows, or on its own if there were more (all dead). `None` below
/// `small_n_threshold` rows, where a rebuild makes one list too.
pub(crate) fn flat_split_bound(
    rows: u64,
    built_rows: u32,
    small_n_threshold: u32,
    n_lists: u32,
) -> Option<f64> {
    if rows < u64::from(small_n_threshold.max(1)) {
        return None;
    }
    let base = built_rows.max(small_n_threshold).max(1);
    let lists = lists_for(base as usize, n_lists);

    split_bound(rows, base, lists as u32)
}

/// `amvacuumcleanup`'s list maintenance (module docs): walks every
/// list; past the oldest stamp, after an interrupted VACUUM, or once
/// the free space map has lost the free pages, reuses dead pages;
/// then splits each list past its bound ([`split_bound`],
/// [`flat_split_bound`]), largest first; then rewrites the sparse
/// lists left; then groups the lists anew if they have outgrown their
/// groups (`engine::regroup`). What it did goes to `outcome`, which
/// outlives an error.
pub(crate) fn maintain(
    index: Index,
    heap: Heap,
    outcome: &mut Outcome,
) {
    maintain_with(
        index,
        heap,
        |fxid| heap.xid_removable(fxid),
        outcome,
    )
}

/// [`maintain`] with `removable` deciding whether a stamp is past
/// every snapshot: a test's own transaction holds it back.
pub(crate) fn maintain_with(
    index: Index,
    heap: Heap,
    removable: impl Fn(u64) -> bool,
    outcome: &mut Outcome,
) {
    let meta = metapage::read(index);
    let state = metapage::read_split_state(index);
    // Before the survey: a row that comes meanwhile is one the count
    // of the filter values missed, not one it has.
    let inserted = metapage::read_inserted_count_fresh(index);
    // Before it too: a page an insert adds meanwhile is no lost one.
    let n_blocks = index.n_blocks() as usize;
    // First: `recycle` trusts the chain ids this checks.
    let Survey {
        lists,
        sparse,
        pages,
    } = survey(index, &meta);
    let past = state.recycle.is_some_and(|x| removable(x.get()));
    // The free space map is not WAL-logged: a crash or a failover
    // can lose it, and with it the free pages.
    let lost = state.recycle.is_none()
        && unused_pages(&meta, pages, n_blocks) > 0
        && !index.has_free_page();
    if past || state.interrupted || lost {
        let (freed, oldest) = recycle(index, &meta, &removable);
        outcome.freed = freed;
        edit_meta(index, |fields| fields.wait_for(oldest));
    }
    outcome.repaired = state.interrupted;
    let rows: u64 = lists.iter().map(|l| l.rows as u64).sum();
    let bound = if meta.built_flat() {
        let opts = options::effective(index);
        flat_split_bound(
            rows,
            meta.total_vectors,
            opts.small_n_threshold,
            opts.n_lists,
        )
    } else {
        split_bound(rows, meta.total_vectors, meta.built_lists)
    }
    .unwrap_or(f64::INFINITY);
    let mut queue = due(&lists, bound, &mut outcome.unsplit);
    if !queue.is_empty()
        && meta.built_flat()
        && meta.has_filter()
        && !recounted(index, &meta, &lists, inserted)
        && meta.is_flat()
    {
        // The build's counts say nothing: better one exact list.
        queue.clear();
    }
    let writing = !queue.is_empty() || !sparse.is_empty();
    if writing {
        set_running(index, true);
        if !split_all(index, heap, queue, bound, outcome)
            || !compact_all(index, &sparse, outcome)
        {
            // The flag stays: the next VACUUM repairs.
            return;
        }
    }
    if writing || state.interrupted {
        set_running(index, false);
    }
    outcome.regrouped = regroup_lists(index);
}

/// [`regroup`] in a subtransaction of its own. An error is a WARNING:
/// the lists keep their groups, and the pages written wait
/// for a VACUUM to free.
fn regroup_lists(index: Index) -> Option<u32> {
    let caught = match isolated(|| regroup(index)) {
        Ok(regrouped) => {
            if regrouped.is_some() {
                set_running(index, false);
            }

            return regrouped;
        }
        Err(caught) => caught,
    };
    warn_of(
        index,
        "grouping the lists anew stopped",
        "the lists keep their groups; the next VACUUM tries again",
        &caught,
    );
    // An error here ends the maintenance with the split flag set: the
    // next VACUUM repairs.
    wait(index);
    set_running(index, false);

    None
}

/// [`count_filter_values`] in a subtransaction of its own. An error
/// is a WARNING, and false.
fn recounted(
    index: Index,
    meta: &MetaPage,
    lists: &[Pending],
    inserted: u32,
) -> bool {
    let counted = isolated(|| {
        count_filter_values(index, meta, lists, inserted)
    });
    if let Err(caught) = &counted {
        let next = if meta.is_flat() {
            "the index keeps its one list, which every search reads \
             whole, until a VACUUM can count them"
        } else {
            "the lists are split all the same, and searches go by \
             the last count"
        };
        warn_of(
            index,
            "counting the filter values stopped",
            next,
            caught,
        );
    }

    counted.is_ok()
}

/// Filter values handed to the sort at a time.
const VALUES_BATCH: usize = 1024;

/// Counts the filter values of the records in `lists` anew into the
/// stats page (`engine::stats`), before a split makes scans go by it.
/// An index built flat was built on too few rows to tell its keys'
/// shares, and a key counted as rare runs mode L, priced as next to
/// nothing, however many rows it matches. `inserted` is the insert
/// counter from before `lists` were surveyed.
fn count_filter_values(
    index: Index,
    meta: &MetaPage,
    lists: &[Pending],
    inserted: u32,
) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    let memory = crate::pg::vacuum_work_mem_bytes() as u64 / 2;
    let mut values = Values::new(memory, User::Vacuum);
    let mut batch = Vec::with_capacity(VALUES_BATCH);
    let mut nulls = 0;
    let rows: HashMap<u32, usize> =
        lists.iter().map(|list| (list.chain, list.rows)).collect();
    for entry in 0..directory.n_entries() {
        let chain = directory.chain(entry);
        let Some(&rows) = rows.get(&chain.id) else {
            continue;
        };
        let start = Cursor::start(chain);
        walk_records(
            index,
            chain,
            &geometry,
            start,
            rows,
            crate::pg::vacuum_delay,
            |record| {
                if record.fnull {
                    nulls += 1;

                    return;
                }
                batch.push(record.fval);
                if batch.len() == VALUES_BATCH {
                    values.put(batch.drain(..));
                }
            },
        );
    }
    values.put(batch.into_iter());
    values.finish();
    let stats = FilterStats {
        inserted,
        ..FilterStats::from_sorted(
            std::iter::from_fn(|| values.next()),
            nulls,
        )
    };

    stats::rewrite(index, meta.stats_start, &stats);
}

/// Splits the lists of `queue`, largest first, and their halves still
/// past `bound`. False if pages may be left that no VACUUM would
/// look for.
fn split_all(
    index: Index,
    heap: Heap,
    mut queue: Vec<Pending>,
    bound: f64,
    outcome: &mut Outcome,
) -> bool {
    let mut noted = true;
    queue.sort_unstable();
    while let Some(list) = queue.pop() {
        check_for_interrupts();
        let chain = list.chain;
        if metapage::read_split_state(index).n_lists >= MAX_N_LISTS {
            outcome.unsplit.full = queue.len() as u32 + 1;
            Notice::new(format!(
                "pg_cubelet: index {} has the most lists an \
                 index holds ({MAX_N_LISTS}): no more are split",
                index.qualified_name()
            ))
            .hint(format!(
                "to even its lists out, run {}",
                index.reindex_hint()
            ))
            .warning();
            break;
        }
        // Its own subtransaction: an error in one list (a heap row
        // it cannot read) leaves the others to split.
        let ended = isolated(|| {
            let ended = split(index, heap, chain);
            if let Ended::Nothing { list, wrote, .. } = &ended {
                came_to_nothing(index, list, *wrote);
            }

            ended
        });
        match ended {
            Ok(Ended::Split { halves, dead, tail }) => {
                retire_all(index, &[(chain, tail)], outcome);
                // With the rows that came during the split.
                let parent =
                    halves[0].rows + halves[1].rows + dead as usize;
                outcome.splits += 1;
                outcome.dead += dead;
                for half in halves {
                    if half.rows as f64 <= bound {
                        continue;
                    }
                    if shrank(&half, parent) {
                        queue.push(half);
                    } else {
                        outcome.unsplit.not_shrunk += 1;
                        let marked = isolated(|| {
                            #[cfg(feature = "pg_test")]
                            test_mark_failure_point();
                            let meta = metapage::read(index);
                            set_tried(index, &meta, &half)
                        });
                        if let Err(caught) = marked {
                            let failure = Failure {
                                chain: half.chain,
                                step: Step::Mark,
                                waits: false,
                                caught,
                            };
                            outcome.fail(index, failure);
                        }
                    }
                }
                queue.sort_unstable();
            }
            Ok(Ended::Nothing {
                why: Why::TooFew, ..
            }) => outcome.unsplit.too_few += 1,
            Ok(Ended::Nothing {
                why: Why::Unparted, ..
            }) => outcome.unsplit.unparted += 1,
            Ok(Ended::Nothing { why: Why::Busy, .. }) => {
                outcome.unsplit.busy += 1
            }
            Err(caught) => {
                // A full disk or the like is not the list's: it does
                // not wait to grow.
                let waits = !caught.transient;
                // First: the WARNING says when it is next tried.
                let repaired = isolated(|| {
                    if waits {
                        came_to_nothing(index, &list, true)
                    } else {
                        wait(index)
                    }
                });
                let failure = Failure {
                    chain,
                    step: Step::Split,
                    waits: waits && repaired.is_ok(),
                    caught,
                };
                outcome.fail(index, failure);
                if let Err(caught) = repaired {
                    noted = false;
                    let failure = Failure {
                        chain,
                        step: Step::Repair,
                        waits: false,
                        caught,
                    };
                    outcome.fail(index, failure);
                }
            }
        }
    }

    noted
}

/// Runs `body` in a subtransaction of its own; a cancel or a
/// termination is raised again.
fn isolated<T>(body: impl FnOnce() -> T) -> Result<T, Caught> {
    crate::guard::isolated_unless(
        std::panic::AssertUnwindSafe(body),
        |caught| caught.ends_the_call(),
    )
}

/// Whether `half` holds less than [`SHRINK`] of the `parent` rows its
/// list had: a split that made no progress is not repeated.
fn shrank(
    half: &Pending,
    parent: usize,
) -> bool {
    (half.rows as f64) < SHRINK * parent as f64
}

/// The lists of `lists` to split: those past `bound` that have grown
/// past their last try; the others past it count as waiting.
fn due(
    lists: &[Pending],
    bound: f64,
    unsplit: &mut Unsplit,
) -> Vec<Pending> {
    let (due, waiting): (Vec<Pending>, Vec<Pending>) = lists
        .iter()
        .filter(|l| l.rows as f64 > bound)
        .partition(|l| l.grown());
    unsplit.waiting = waiting.len() as u32;

    due
}

/// After a split of `list` that came to nothing: its head keeps its
/// rows, so it waits to grow, and has a later VACUUM free the pages
/// it `wrote`.
fn came_to_nothing(
    index: Index,
    list: &Pending,
    wrote: bool,
) {
    #[cfg(feature = "pg_test")]
    if TEST_FAIL_REPAIR.get() {
        crate::errors::bad_data("a test failed the repair").raise()
    }
    let meta = metapage::read(index);
    set_tried(index, &meta, list);
    if wrote {
        wait(index);
    }
}

/// A list [`survey`] found, or a half to split again. Ordered by
/// rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    rows: usize,
    /// Its chain's id: a split of another list can move its number.
    chain: u32,
    /// Its rows when a split of it last came to nothing, 0 for none.
    tried: u32,
}

impl Pending {
    /// Never tried, or grown a quarter since: a split that came to
    /// nothing is not repeated on the same rows.
    fn grown(&self) -> bool {
        self.tried == 0
            || self.rows as u64 * 4 >= u64::from(self.tried) * 5
    }
}

/// What [`survey`] found.
struct Survey {
    /// Each list with a head.
    lists: Vec<Pending>,
    /// The chain ids of those that are [`sparse`].
    sparse: Vec<u32>,
    /// The pages of the lists and of the directory.
    pages: usize,
}

/// Whether a list of `rows` rows on `pages` pages of `capacity`
/// records is rewritten (module docs, "Sparse lists"). One without
/// a row keeps a page: a list never loses its head.
fn sparse(
    rows: usize,
    pages: usize,
    capacity: usize,
) -> bool {
    pages > SPARSE_FACTOR * rows.div_ceil(capacity.max(1)).max(1)
}

/// How many of `n_blocks` pages are free: not block 0, the filter
/// statistics' or one of the `listed` ([`Survey::pages`]).
fn unused_pages(
    meta: &MetaPage,
    listed: usize,
    n_blocks: usize,
) -> usize {
    let meta_pages = 1 + usize::from(meta.has_filter());

    n_blocks.saturating_sub(listed + meta_pages)
}

/// Each list with a head. Raises where the metapage's next chain id
/// is not past every chain's (a new one could take a live one's id),
/// and where [`recycle`] could free pages in use: one chain id named
/// twice, or an empty entry of an id the build gave no list (only a
/// split or a rewrite changes an entry's id, and none empties one).
fn survey(
    index: Index,
    meta: &MetaPage,
) -> Survey {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let next = metapage::read_split_state(index).next_chain_id;
    let blocks = walker.dir_blocks(meta);
    let own = directory_chains(meta, &blocks);
    let top = (0..directory.n_entries())
        .map(|i| directory.chain_id(i))
        .chain(own.iter().copied())
        .max()
        .unwrap_or(0);
    if next <= top {
        corrupt!(
            index,
            "pg_cubelet: corrupt metapage — next_chain_id {next} is \
             not past the directory's chain id {top}"
        );
    }
    // One list where the build made none.
    let built = 1..=meta.built_lists.max(1);
    let mut seen = own;
    for entry in 0..directory.n_entries() {
        let id = directory.chain_id(entry);
        let empty = directory.list_head(entry) == INVALID_BLOCK;
        if !seen.insert(id) || (empty && !built.contains(&id)) {
            corrupt!(
                index,
                "pg_cubelet: corrupt centroid directory — \
                 entry {entry} names chain {id}, another entry's or \
                 not its own"
            );
        }
    }

    let mut found = Survey {
        lists: Vec::new(),
        sparse: Vec::new(),
        pages: blocks.len()
            + (meta.n_groups as usize).div_ceil(
                pages::dir_entries_per_page(meta.dim as usize),
            ),
    };
    for entry in 0..directory.n_entries() {
        if directory.list_head(entry) == INVALID_BLOCK {
            continue;
        }
        let chain = directory.chain(entry);
        let (mut rows, mut tried, mut pages) = (0, 0, 0);
        let mut hops = walker.hops(Chain::List);
        let mut block = chain.head;
        while block != INVALID_BLOCK {
            hops.step();
            let page =
                read_chain_page(index, chain.id, block, Lock::Share);
            let (page, (n, waits, next)) =
                parsed(index, page, &geometry, |page| {
                    (page.n, page.tried, page.next_block)
                });
            // No lock is held through a cost delay.
            drop(page);
            if block == chain.head {
                tried = waits;
            }
            rows += n;
            pages += 1;
            block = next;
            crate::pg::vacuum_delay();
        }
        found.pages += pages;
        if sparse(rows, pages, geometry.capacity) {
            found.sparse.push(chain.id);
        }
        found.lists.push(Pending {
            rows,
            chain: chain.id,
            tried,
        });
    }

    found
}

/// How many of `chains` an entry still names: a split replaced the
/// others.
fn still_listed(
    index: Index,
    chains: &[u32],
) -> u32 {
    if chains.is_empty() {
        return 0;
    }
    let directory = cached_directory(index, &metapage::read(index));

    chains
        .iter()
        .filter(|&&chain| directory.entry_of(chain).is_some())
        .count() as u32
}

/// Rewrites the lists of `chains` that no split has replaced, each
/// onto full pages, in runs of [`TOGETHER`] (module docs, "Sparse
/// lists"). False as [`split_all`].
fn compact_all(
    index: Index,
    chains: &[u32],
    outcome: &mut Outcome,
) -> bool {
    let mut noted = true;
    // An error that is not the list's: the next would meet it too.
    let mut stopped = false;
    let mut unreached = Vec::new();
    for run in chains.chunks(together()) {
        if stopped {
            unreached.extend_from_slice(run);
            continue;
        }
        // Once a run, not once a list: a rewrite moves the
        // generation, but changes no entry but its own, and no
        // directory page's place. And before each run, for the
        // searches to have read it too.
        let meta = metapage::read(index);
        let directory = cached_directory(index, &meta);
        let dir = Walker::new(index).dir_blocks(&meta);
        let mut copies = Vec::with_capacity(run.len());
        for (at, &chain) in run.iter().enumerate() {
            check_for_interrupts();
            // Its own subtransaction, as a split's.
            match isolated(|| copy(index, &meta, &directory, chain)) {
                Ok(Some(copied)) => copies.push(copied),
                // Split meanwhile.
                Ok(None) => {}
                Err(caught) => {
                    stopped = caught.transient;
                    noted &= left(index, chain, caught, outcome);
                }
            }
            if stopped {
                unreached.extend_from_slice(&run[at + 1..]);
                break;
            }
        }
        // The rows that came during the copies, then the few that
        // came during that: searches wait for what is left to copy
        // once the first list is published.
        let paces: [fn(); 2] =
            [crate::pg::vacuum_delay, check_for_interrupts];
        for pace in paces {
            copies.retain_mut(|copied| {
                if stopped {
                    return true;
                }
                check_for_interrupts();
                let chain = copied.chain.id;
                let Err(caught) =
                    isolated(|| catch_up(index, copied, None, pace))
                else {
                    return true;
                };
                stopped = caught.transient;
                noted &= left(index, chain, caught, outcome);

                false
            });
        }
        // Past an error, only what needs no more copies.
        let more = !stopped;
        let mut failed = false;
        let mut retired = Vec::with_capacity(copies.len());
        for mut copied in copies {
            check_for_interrupts();
            let chain = copied.chain.id;
            if failed {
                // Its pages wait with the failed one's.
                unreached.push(chain);
                continue;
            }
            let ended = isolated(|| {
                let tail = publish_copy(
                    index,
                    &meta,
                    &dir,
                    &mut copied,
                    more,
                );
                if tail.is_none() {
                    // Its pages wait.
                    wait(index);
                }

                tail
            });
            match ended {
                Ok(Some(tail)) => {
                    outcome.compacted += 1;
                    retired.push((chain, tail));
                }
                // Rows still came: the next VACUUM looks again.
                Ok(None) => outcome.sparse_left += 1,
                Err(caught) => {
                    failed = caught.transient;
                    stopped |= failed;
                    noted &= left(index, chain, caught, outcome);
                }
            }
        }
        // Not between the publishes: searches wait for the last.
        retire_all(index, &retired, outcome);
    }
    outcome.sparse_left += still_listed(index, &unreached);

    noted
}

/// [`TOGETHER`], or a test's.
fn together() -> usize {
    #[cfg(feature = "pg_test")]
    if let Some(lists) = TEST_TOGETHER.get() {
        return lists;
    }

    TOGETHER
}

/// Has the pages of the rewrite of the list of chain `chain`, which
/// `caught` stopped, looked for, and reports it. False as
/// [`split_all`].
fn left(
    index: Index,
    chain: u32,
    caught: Caught,
    outcome: &mut Outcome,
) -> bool {
    outcome.sparse_left += 1;
    let repaired = isolated(|| wait(index));
    let failure = Failure {
        chain,
        step: Step::Compact,
        waits: false,
        caught,
    };
    outcome.fail(index, failure);
    let Err(caught) = repaired else {
        return true;
    };
    let failure = Failure {
        chain,
        step: Step::Repair,
        waits: false,
        caught,
    };
    outcome.fail(index, failure);

    false
}

/// A sparse list copied into a chain that no entry names yet.
struct Copied<'a> {
    entry: usize,
    /// The list's own.
    chain: ChainRef,
    writer: ChainWriter<'a>,
    written: Written,
    /// How far it was copied, and in how many rounds.
    end: Cursor,
    rounds: usize,
    /// Its head's.
    tried: u32,
}

/// Copies the list of chain `chain` into a new chain of full pages;
/// `None`, nothing written, if no entry names `chain` any more: this
/// VACUUM split the list. `meta` and `directory` are as the splits
/// left them.
fn copy<'a>(
    index: Index<'a>,
    meta: &MetaPage,
    directory: &Directory,
    chain: u32,
) -> Option<Copied<'a>> {
    let entry = directory.entry_of(chain)?;
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let chain = directory.chain(entry);
    let (mut rows, mut tried) = (0, 0);
    walker.chain_pages(chain, &geometry, |block, page| {
        rows += page.n;
        if block == chain.head {
            tried = page.tried;
        }
    });
    let id =
        edit_meta_result(index, |fields| fields.reserve_chain_ids(1));
    let mut writer = ChainWriter::new(index, &geometry, id);
    let end = walk_records(
        index,
        chain,
        &geometry,
        Cursor::start(chain),
        rows,
        crate::pg::vacuum_delay,
        |record| writer.push(record),
    );
    let written = writer.save_any();
    writer.rest();
    #[cfg(feature = "pg_test")]
    test_after_round(entry, 0);

    Some(Copied {
        entry,
        chain,
        writer,
        written,
        end,
        rounds: 1,
        tried,
    })
}

/// Copies the rows that came since `copied` was and returns how many;
/// `None`, nothing copied, after [`MAX_ROUNDS`], or for more than
/// `most` and than a page holds.
fn catch_up(
    index: Index,
    copied: &mut Copied<'_>,
    most: Option<usize>,
    pace: impl Fn(),
) -> Option<usize> {
    let (chain, end) = (copied.chain, copied.end);
    let geometry = copied.writer.geometry;
    let came = end.unread(index, chain, &geometry);
    if copied.rounds == MAX_ROUNDS
        || most.is_some_and(|n| came > geometry.capacity.max(n))
    {
        return None;
    }
    let _round = copied.rounds;
    copied.rounds += 1;
    if came == 0 {
        return Some(0);
    }
    let writer = &mut copied.writer;
    writer.resume();
    copied.end = walk_records(
        index,
        chain,
        &geometry,
        end,
        came,
        pace,
        |record| writer.push(record),
    );
    copied.written = writer.save_any();
    writer.rest();
    #[cfg(feature = "pg_test")]
    test_after_round(copied.entry, _round);

    Some(came)
}

/// Gives `copied`'s entry the new chain, once it holds the rows that
/// came since, and returns the old one's tail. `None`, its pages
/// named by nothing, if inserts keep ahead, or if rows came and
/// `more` allows no further copies.
/// `dir` is the directory's pages. With no cost delay: searches wait
/// for the run's last list.
fn publish_copy(
    index: Index,
    meta: &MetaPage,
    dir: &[DirBlock],
    copied: &mut Copied<'_>,
    more: bool,
) -> Option<pg_sys::BlockNumber> {
    #[cfg(feature = "pg_test")]
    test_before_publish(copied.entry);
    let (entry, chain) = (copied.entry, copied.chain);
    let geometry = copied.writer.geometry;
    // The first catch-up tells nothing of inserts that keep ahead:
    // its rows came while other lists had their turn.
    let mut last = None;
    loop {
        let end = copied.end;
        let whole = || end.tail_if_read(index, chain, &geometry);
        let written = &copied.written;
        let tail = republish(index, meta, dir, entry, written, whole);
        if tail.is_some() {
            carry_tried(index, written, copied.tried);

            return tail;
        }
        if !more {
            return None;
        }
        let came =
            catch_up(index, copied, last, check_for_interrupts)?;
        last = Some(came);
    }
}

/// Marks the head of the chain `written`, now its list's, as the old
/// head was: a list whose split came to nothing still waits to grow.
fn carry_tried(
    index: Index,
    written: &Written,
    tried: u32,
) {
    if tried == 0 {
        return;
    }
    let mut head = index.read(written.head, Lock::Exclusive);
    buffer::write(index, [(&mut head, Image::Delta)], |[image]| {
        pages::set_tried_in_place(image.contents_mut(), tried)
    });
}

/// How a [`split`] ended, but in an error.
enum Ended {
    /// Published: the halves, the dead rows dropped, and the old
    /// chain's tail.
    Split {
        halves: [Pending; 2],
        dead: u64,
        tail: pg_sys::BlockNumber,
    },
    /// `list` is whole ([`came_to_nothing`]). `wrote`: new pages were
    /// written.
    Nothing {
        list: Pending,
        why: Why,
        wrote: bool,
    },
}

/// Why a [`split`] came to nothing.
enum Why {
    /// Too few live rows.
    TooFew,
    /// Rows 2-means cannot part, or a half left empty.
    Unparted,
    /// Inserts kept ahead of the copy.
    Busy,
}

/// `directory`'s entry of the list of chain `chain`: only VACUUM
/// takes one out of the directory.
fn entry_of(
    index: Index,
    directory: &Directory,
    chain: u32,
) -> usize {
    directory.entry_of(chain).unwrap_or_else(|| {
        corrupt!(
            index,
            "pg_cubelet: corrupt centroid directory — no entry names \
             chain {chain}"
        )
    })
}

/// Splits the list of chain `chain` (module docs), or leaves it
/// whole.
fn split(
    index: Index,
    heap: Heap,
    chain: u32,
) -> Ended {
    let meta = metapage::read(index);
    let directory = cached_directory(index, &meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(&meta);
    let entry = entry_of(index, &directory, chain);
    let chain = directory.chain(entry);

    // 1.
    let mut rows = 0;
    walker.chain_pages(chain, &geometry, |_, page| rows += page.n);
    let list = Pending {
        rows,
        chain: chain.id,
        tried: 0,
    };
    let nothing = |why, wrote| Ended::Nothing { list, why, wrote };
    let mut fetch = heap.fetch();
    let mut read = |record: &ListRecord<'_>| {
        check_for_interrupts();

        match fetch.split_read(
            tid_of(record.tid),
            meta.heap_attnum,
            meta.dim as usize,
        ) {
            SplitRead::Vector(x) => {
                Some(in_index_space(meta.metric, x))
            }
            SplitRead::Gone => None,
        }
    };
    let stride = rows.div_ceil(sample_cap(meta.dim as usize)).max(1);
    let mut sample = Vec::new();
    let mut at = 0usize;
    let start = Cursor::start(chain);
    walk_records(
        index,
        chain,
        &geometry,
        start,
        rows,
        crate::pg::vacuum_delay,
        |record| {
            if at.is_multiple_of(stride) {
                sample.extend(read(record));
            }
            at += 1;
        },
    );
    #[cfg(feature = "pg_test")]
    TEST_MAX_SAMPLE.set(TEST_MAX_SAMPLE.get().max(sample.len()));
    if sample.len() * stride < MIN_SPLIT_ROWS {
        return nothing(Why::TooFew, false);
    }
    let seed = SplitMix64::for_domain(
        meta.seed ^ u64::from(chain.id),
        domain::SPLIT,
    );
    let parted = two_means(&sample, meta.metric, seed, &mut || {
        check_for_interrupts()
    });
    drop(sample);
    let Some(parted) = parted else {
        return nothing(Why::Unparted, false);
    };
    // The rows are divided and encoded by what the entries will read
    // as.
    let packed = parted.each_ref().map(|c| Packed::of(c));
    let centroids = packed.each_ref().map(Packed::vector);

    // 2.
    let first =
        edit_meta_result(index, |fields| fields.reserve_chain_ids(2));
    let rotation = cached_rotation(index, &meta);
    let dir = walker.dir_blocks(&meta);
    let mut writers = [first, first + 1]
        .map(|id| ChainWriter::new(index, &geometry, id));
    let mut dead = 0;
    let mut end = Cursor::start(chain);
    // 3: the first round copies the list, the others what came since.
    let mut unread = rows;
    for _round in 0..MAX_ROUNDS {
        end = walk_records(
            index,
            chain,
            &geometry,
            end,
            unread,
            crate::pg::vacuum_delay,
            |record| {
                #[cfg(feature = "pg_test")]
                test_during_round(entry, _round);
                let Some(x) = read(record) else {
                    dead += 1;

                    return;
                };
                let half = nearer(&x, &centroids);
                writers[half].push(&encoded(
                    &rotation,
                    &x,
                    &centroids[half],
                    record,
                ));
            },
        );
        let saved = writers.each_ref().map(ChainWriter::save);
        #[cfg(feature = "pg_test")]
        test_after_round(entry, _round);
        let [Some(kept), Some(added)] = saved else {
            return nothing(Why::Unparted, true);
        };
        let written = [kept, added];

        // 4.
        let whole = || end.tail_if_read(index, chain, &geometry);
        let published = publish(
            index, &meta, &dir, entry, &packed, &written, whole,
        );
        let Some(tail) = published else {
            let came = end.unread(index, chain, &geometry);
            if came > unread.max(geometry.capacity) {
                break;
            }
            unread = came;
            continue;
        };

        return Ended::Split {
            halves: written.map(|half| Pending {
                rows: half.rows,
                chain: half.id,
                tried: 0,
            }),
            dead,
            tail,
        };
    }

    nothing(Why::Busy, true)
}

/// The most rows a split's 2-means samples: half of the memory a
/// VACUUM may use in vectors of `dim`, at least a few times
/// [`MIN_SPLIT_ROWS`].
fn sample_cap(dim: usize) -> usize {
    let per_row = dim * size_of::<f32>() + size_of::<Vec<f32>>();

    (crate::pg::vacuum_work_mem_bytes() / 2 / per_row)
        .max(4 * MIN_SPLIT_ROWS)
}

/// The squared L2 distance the split decides by: the partition
/// metric of every opclass (`Metric::partition`; for cosine, unit
/// vectors and unit centroids rank alike by it).
fn sq(
    a: &[f32],
    b: &[f32],
) -> f32 {
    exact_key(Metric::L2, a, b)
}

/// Two centroids of `rows`: the best of [`RESTARTS`] runs of
/// [`lloyd`], one whose smaller half holds at least `1 - SHRINK` of
/// the rows before one that peels off a few outliers (the list would
/// stay as long as it was), then by the least squared error. `None`
/// if every run left a half without rows.
fn two_means(
    rows: &[Vec<f32>],
    metric: Metric,
    mut rng: SplitMix64,
    tick: &mut impl FnMut(),
) -> Option<[Vec<f32>; 2]> {
    let least = (1.0 - SHRINK) * rows.len() as f64;
    let mut best: Option<(bool, f64, [Vec<f32>; 2])> = None;
    for _ in 0..RESTARTS {
        let Some(run) = lloyd(rows, metric, &mut rng, tick) else {
            continue;
        };
        let lopsided = (run.smaller as f64) < least;
        let better = best.as_ref().is_none_or(|(l, error, _)| {
            (lopsided, run.error) < (*l, *error)
        });
        if better {
            best = Some((lopsided, run.error, run.centroids));
        }
    }

    best.map(|(_, _, centroids)| centroids)
}

/// One run of [`lloyd`].
struct Run {
    centroids: [Vec<f32>; 2],
    /// Rows of the smaller half, and the rows' summed squared
    /// distance to their centroid, at the last assignment.
    smaller: usize,
    error: f64,
}

/// Two centroids of `rows` by Lloyd's algorithm from a k-means++
/// seeding (Arthur & Vassilvitskii, SODA 2007), renormalized for
/// cosine as the build's (`kmeans`); `None` if one is left without
/// rows. `tick` runs once a pass (a cancel check).
fn lloyd(
    rows: &[Vec<f32>],
    metric: Metric,
    rng: &mut SplitMix64,
    tick: &mut impl FnMut(),
) -> Option<Run> {
    if rows.len() < 2 {
        return None;
    }
    let first = rng.next_bounded(rows.len() as u32) as usize;
    let mut c1 = rows[first].clone();
    let weights: Vec<f64> =
        rows.iter().map(|r| f64::from(sq(r, &c1))).collect();
    let total: f64 = weights.iter().sum();
    if total.is_nan() || total <= 0.0 {
        // Every row at one point.
        return None;
    }
    let mut at = rng.next_u64() as f64 / u64::MAX as f64 * total;
    let second = weights
        .iter()
        .position(|&w| {
            at -= w;
            at <= 0.0
        })
        .unwrap_or(rows.len() - 1);
    let mut c2 = rows[second].clone();
    let (mut smaller, mut error) = (0, f64::INFINITY);

    for _ in 0..ITERATIONS {
        tick();
        let dim = c1.len();
        let (mut s1, mut s2) = (vec![0f64; dim], vec![0f64; dim]);
        let (mut n1, mut n2) = (0usize, 0usize);
        error = 0.0;
        for row in rows {
            let (d1, d2) = (sq(row, &c1), sq(row, &c2));
            error += f64::from(d1.min(d2));
            let (sum, n) = if d1 <= d2 {
                (&mut s1, &mut n1)
            } else {
                (&mut s2, &mut n2)
            };
            for (s, &v) in sum.iter_mut().zip(row) {
                *s += f64::from(v);
            }
            *n += 1;
        }
        if n1 == 0 || n2 == 0 {
            return None;
        }
        smaller = n1.min(n2);
        let mean = |sum: &[f64], n: usize| -> Vec<f32> {
            let c =
                sum.iter().map(|s| (s / n as f64) as f32).collect();

            in_index_space(metric, c)
        };
        let (next1, next2) = (mean(&s1, n1), mean(&s2, n2));
        if next1 == c1 && next2 == c2 {
            break;
        }
        (c1, c2) = (next1, next2);
    }

    Some(Run {
        centroids: [c1, c2],
        smaller,
        error,
    })
}

/// The nearer of `centroids` to `x`: 0 or 1.
fn nearer(
    x: &[f32],
    centroids: &[Vec<f32>; 2],
) -> usize {
    usize::from(sq(x, &centroids[1]) < sq(x, &centroids[0]))
}

/// `record` with its own copy of the code.
fn owned(record: ListRecord<'_>) -> ListRecord<'static> {
    ListRecord {
        code: Cow::Owned(record.code.into_owned()),
        ..record
    }
}

/// `record`'s row, `x`, encoded against `centroid`: its TID and
/// filter value kept.
fn encoded(
    rotation: &Rotation,
    x: &[f32],
    centroid: &[f32],
    record: &ListRecord<'_>,
) -> ListRecord<'static> {
    let code = rabitq::encode(rotation, x, centroid);

    ListRecord {
        code: Cow::Owned(
            code.bits.iter().flat_map(|w| w.to_le_bytes()).collect(),
        ),
        rnorm: code.rnorm,
        dot: code.dot,
        rc: code.rc,
        tid: record.tid,
        fval: record.fval,
        fnull: record.fnull,
    }
}

/// How far a list's records were read: `read` of page `block`, and
/// every page before it.
#[derive(Clone, Copy)]
struct Cursor {
    block: pg_sys::BlockNumber,
    read: usize,
}

impl Cursor {
    fn start(chain: ChainRef) -> Self {
        Cursor {
            block: chain.head,
            read: 0,
        }
    }

    /// The records past it now.
    fn unread(
        self,
        index: Index,
        chain: ChainRef,
        geometry: &Geometry,
    ) -> usize {
        let rest = ChainRef {
            head: self.block,
            ..chain
        };
        let mut rows = 0;
        Walker::new(index)
            .chain_pages(rest, geometry, |_, page| rows += page.n);

        rows.checked_sub(self.read).unwrap_or_else(|| {
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {} — it \
                 holds fewer records than were read",
                self.block
            )
        })
    }

    /// `chain`'s tail, locked exclusively, if every record was read:
    /// none can come while the lock is held.
    fn tail_if_read(
        self,
        index: Index,
        chain: ChainRef,
        geometry: &Geometry,
    ) -> Option<PageBuf> {
        let page = read_chain_page(
            index,
            chain.id,
            self.block,
            Lock::Exclusive,
        );
        let (page, all) = parsed(index, page, geometry, |page| {
            page.next_block == INVALID_BLOCK && page.n == self.read
        });

        all.then_some(page)
    }
}

/// Hands `each` the records of `chain` past `from`, at most `most`, a
/// page's copied out under its lock and the lock given back first:
/// `each` may read the heap and write pages. Returns where it
/// stopped, never on a page read whole that has a next one: VACUUM
/// may have emptied the last ones. `most` is what the chain held:
/// inserts append meanwhile, and a walk to its end might chase them
/// for as long as they come. `pace` runs after each page: VACUUM's
/// cost delay, or a check for a cancel.
fn walk_records(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    from: Cursor,
    most: usize,
    pace: impl Fn(),
    mut each: impl FnMut(&ListRecord<'static>),
) -> Cursor {
    let mut hops = Walker::new(index).hops(Chain::List);
    let (mut at, mut left) = (from, most);
    while at.block != INVALID_BLOCK {
        hops.step();
        let page =
            read_chain_page(index, chain.id, at.block, Lock::Share);
        let (page, (records, n, next)) =
            parsed(index, page, geometry, |list_page| {
                let records: Vec<_> = (at.read..list_page.n)
                    .take(left)
                    .map(|i| owned(list_page.record(i)))
                    .collect();

                (records, list_page.n, list_page.next_block)
            });
        drop(page);
        at.read += records.len();
        left -= records.len();
        records.iter().for_each(&mut each);
        pace();
        if at.read < n || next == INVALID_BLOCK {
            break;
        }
        at = Cursor {
            block: next,
            read: 0,
        };
    }

    at
}

/// A new chain written forward. Records gather in memory a page at
/// a time; a page is taken at once (`Index::allocate`) and written
/// with the chain's id and no record, then let go, so no lock is
/// held between records (a heap read, another list's page, a cost
/// delay in between). It is written again whole, linked to its
/// successor, when that is taken (or at [`save`](Self::save)).
/// The id keeps it from looking free; no entry names the chain yet:
/// nothing else reads it.
struct ChainWriter<'a> {
    index: Index<'a>,
    geometry: Geometry,
    id: u32,
    /// The head and the page the gathered records go to, once the
    /// first record came.
    pages: Option<Taken>,
    body: ListBody,
    on_page: usize,
    rows: usize,
}

/// A [`ChainWriter`]'s head and current page.
#[derive(Clone, Copy)]
struct Taken {
    head: pg_sys::BlockNumber,
    current: pg_sys::BlockNumber,
}

/// The chain a [`ChainWriter`] wrote, of at least one row.
struct Written {
    id: u32,
    head: pg_sys::BlockNumber,
    rows: usize,
}

impl<'a> ChainWriter<'a> {
    fn new(
        index: Index<'a>,
        geometry: &Geometry,
        id: u32,
    ) -> Self {
        ChainWriter {
            index,
            geometry: *geometry,
            id,
            pages: None,
            body: ListBody::with_capacity(
                geometry,
                geometry.capacity,
            ),
            on_page: 0,
            rows: 0,
        }
    }

    fn push(
        &mut self,
        record: &ListRecord<'_>,
    ) {
        match self.pages {
            None => {
                let block = self.claim();
                self.pages = Some(Taken {
                    head: block,
                    current: block,
                });
            }
            Some(taken) if self.on_page == self.geometry.capacity => {
                let next = self.claim();
                self.flush(taken.current, next);
                self.pages = Some(Taken {
                    current: next,
                    ..taken
                });
            }
            Some(_) => {}
        }
        self.body.push(record);
        self.on_page += 1;
        self.rows += 1;
    }

    /// A page for the chain, written empty with its id and let go.
    fn claim(&self) -> pg_sys::BlockNumber {
        let empty = ListBody::with_capacity(&self.geometry, 0)
            .finish(INVALID_BLOCK, self.id);
        let mut page = self.index.allocate();
        buffer::write(
            self.index,
            [(&mut page, Image::Full)],
            |[i]| i.write_body(&empty),
        );

        page.block()
    }

    /// Writes the gathered records over page `block`, linked to
    /// `next`, and gathers anew.
    fn flush(
        &mut self,
        block: pg_sys::BlockNumber,
        next: pg_sys::BlockNumber,
    ) {
        let fresh = ListBody::with_capacity(
            &self.geometry,
            self.geometry.capacity,
        );
        let body = std::mem::replace(&mut self.body, fresh);
        self.on_page = 0;
        self.put(block, &body.finish(next, self.id));
    }

    fn put(
        &self,
        block: pg_sys::BlockNumber,
        body: &[u8],
    ) {
        let mut page = self.index.read(block, Lock::Exclusive);
        buffer::write(
            self.index,
            [(&mut page, Image::Full)],
            |[i]| i.write_body(body),
        );
    }

    /// The chain so far, every record on its pages; more may follow.
    /// `None` for no record.
    fn save(&self) -> Option<Written> {
        let taken = self.pages?;
        let body = self.body.clone();
        self.put(taken.current, &body.finish(INVALID_BLOCK, self.id));

        Some(Written {
            id: self.id,
            head: taken.head,
            rows: self.rows,
        })
    }

    /// Lets go of the memory of a chain [`save`](Self::save)d, until
    /// [`resume`](Self::resume).
    fn rest(&mut self) {
        self.body = ListBody::with_capacity(&self.geometry, 0);
    }

    /// Takes the last page's records up again, for more to follow.
    fn resume(&mut self) {
        let taken = self.pages.expect("pg_cubelet: a chain saved");
        let page = read_chain_page(
            self.index,
            self.id,
            taken.current,
            Lock::Share,
        );
        let mut body = ListBody::with_capacity(
            &self.geometry,
            self.geometry.capacity,
        );
        parsed(self.index, page, &self.geometry, |page| {
            for i in 0..page.n {
                body.push(&page.record(i));
            }
        });
        self.body = body;
    }

    /// [`save`](Self::save), with an empty head for no record: a
    /// list keeps one, and the records to come go on it.
    fn save_any(&mut self) -> Written {
        if self.pages.is_none() {
            let block = self.claim();
            self.pages = Some(Taken {
                head: block,
                current: block,
            });
        }

        self.save().expect("pg_cubelet: a chain with a head")
    }
}

/// Records on the head of `list` its rows, as a split of it came to
/// nothing (`pages` module docs).
fn set_tried(
    index: Index,
    meta: &MetaPage,
    list: &Pending,
) {
    let directory = cached_directory(index, meta);
    let chain =
        directory.chain(entry_of(index, &directory, list.chain));
    let mut head =
        read_chain_page(index, chain.id, chain.head, Lock::Exclusive);
    let rows = u32::try_from(list.rows).unwrap_or(u32::MAX).max(1);
    buffer::write(index, [(&mut head, Image::Delta)], |[image]| {
        pages::set_tried_in_place(image.contents_mut(), rows)
    });
}

/// What `f` makes of `page`, parsed, and the page; a corrupt one is
/// let go before the error (`PageBuf`).
fn parsed<T>(
    index: Index,
    page: PageBuf,
    geometry: &Geometry,
    f: impl FnOnce(&ListPage<'_>) -> T,
) -> (PageBuf, T) {
    let out = ListPage::parse_with(page.contents(), geometry)
        .map(|list_page| f(&list_page));
    match out {
        Ok(out) => (page, out),
        Err(problem) => {
            let block = page.block();
            drop(page);
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 {problem}"
            )
        }
    }
}

/// Step 4 (module docs): entry `entry` becomes `centroids[0]` and
/// `written[0]`, a new last entry of its group the other half, and
/// the metapage counts them, in one WAL record; the old list's seal
/// is a record of its own before it. The group's center page is left
/// alone: it names the group's first page. Returns the old list's
/// tail, for step 5, or `None`, with nothing written, if `whole`
/// gives none (rows are still unread). The locks: the old list's
/// tail, held throughout, then a fresh directory page (if the group's
/// last is full) that nothing names, then the metapage, then the
/// group's pages in chain order; a scan takes the metapage and a
/// directory page one at a time.
fn publish(
    index: Index,
    meta: &MetaPage,
    blocks: &[DirBlock],
    entry: usize,
    centroids: &[Packed; 2],
    written: &[Written; 2],
    whole: impl FnOnce() -> Option<PageBuf>,
) -> Option<pg_sys::BlockNumber> {
    let dim = meta.dim as usize;
    let per_page = pages::dir_entries_per_page(dim);
    let Some((home, slot)) = place_of(blocks, entry) else {
        corrupt!(
            index,
            "pg_cubelet: corrupt centroid directory — no entry \
             {entry}"
        )
    };
    let last = blocks
        .iter()
        .rposition(|d| d.chain == home.chain)
        .expect("the home page is of its group");
    let entries: usize = blocks.iter().map(|d| d.n_entries).sum();
    let last = &blocks[last];
    let first_new = written[0].id;
    let [kept, added] = [0, 1].map(|i| {
        let half = &written[i];

        pages::dir_entry(&centroids[i], half.head, half.id)
    });
    let counted = |image: &mut PageImage| {
        metapage::edit_on_page(image.contents_mut(), |fields| {
            fields.publish(
                entries,
                first_new,
                crate::pg::next_full_xid(),
            )
        })
        .and_then(|published| published)
    };
    let ends =
        |image: &PageImage, dir: &DirBlock| dir_ends(image, dir, dim);

    // From here to the record no insert appends to the list. The lock
    // order is an insert's: a list's tail, then block 0.
    let mut old = whole()?;
    buffer::write(index, [(&mut old, Image::Delta)], |[image]| {
        pages::seal_in_place(image.contents_mut())
    });
    let mut fresh =
        (last.n_entries == per_page).then(|| index.extend());
    // The last page gains the new entry, or the link to its page.
    let append = |image: &mut PageImage, fresh: Option<u32>| {
        if let Some(block) = fresh {
            pages::set_dir_next(image.contents_mut(), block);

            return;
        }
        image.set_lower(image.lower() + added.len());
        let body = image.contents_mut();
        pages::put_dir_entry(body, last.n_entries, &added);
        pages::set_dir_count(body, last.n_entries + 1);
    };
    let keep = |image: &mut PageImage| {
        pages::put_dir_entry(image.contents_mut(), slot, &kept)
    };
    let fresh_block = fresh.as_ref().map(PageBuf::block);
    let fresh_body = pages::dir_page_body(
        INVALID_BLOCK,
        last.chain,
        std::slice::from_ref(&added),
    );
    let mut head = index.read(0, Lock::Exclusive);
    let mut other = (home.block != last.block)
        .then(|| index.read(home.block, Lock::Exclusive));
    let mut tail = index.read(last.block, Lock::Exclusive);
    let (delta, full) = (Image::Delta, Image::Full);
    // `try_write` would raise it with the list's tail still locked.
    let bad = [Some(&head), other.as_ref(), Some(&tail)]
        .into_iter()
        .flatten()
        .find_map(PageBuf::bounds_problem);
    let done: Result<(), String> =
        match (other.as_mut(), fresh.as_mut()) {
            _ if bad.is_some() => Err(bad.unwrap_or_default()),
            (None, None) => buffer::try_write(
                index,
                [(&mut head, delta), (&mut tail, delta)],
                |[m, l]| {
                    ends(l, last)?;
                    counted(m)?;
                    keep(l);
                    append(l, None);

                    Ok(())
                },
            ),
            (Some(other), None) => buffer::try_write(
                index,
                [
                    (&mut head, delta),
                    (other, delta),
                    (&mut tail, delta),
                ],
                |[m, h, l]| {
                    ends(h, home)?;
                    ends(l, last)?;
                    counted(m)?;
                    keep(h);
                    append(l, None);

                    Ok(())
                },
            ),
            (None, Some(fresh)) => buffer::try_write(
                index,
                [
                    (&mut head, delta),
                    (&mut tail, delta),
                    (fresh, full),
                ],
                |[m, l, f]| {
                    ends(l, last)?;
                    counted(m)?;
                    keep(l);
                    append(l, fresh_block);
                    f.write_body(&fresh_body);

                    Ok(())
                },
            ),
            (Some(other), Some(fresh)) => buffer::try_write(
                index,
                [
                    (&mut head, delta),
                    (other, delta),
                    (&mut tail, delta),
                    (fresh, full),
                ],
                |[m, h, l, f]| {
                    ends(h, home)?;
                    ends(l, last)?;
                    counted(m)?;
                    keep(h);
                    append(l, fresh_block);
                    f.write_body(&fresh_body);

                    Ok(())
                },
            ),
        };
    if let Err(problem) = done {
        drop((head, other, tail, fresh, old));
        corrupt!(index, "pg_cubelet: corrupt index — {problem}");
    }

    Some(old.block())
}

/// A directory page must end where its entries do: an edit reaches no
/// byte past `pd_lower`, and a new entry moves it by one entry. It
/// must also be free up to its end, as every page is written: the
/// record clears `pd_lower..pd_upper`, and a `pd_lower` moved past
/// `pd_upper` has it clear the memory after the page.
fn dir_ends(
    image: &PageImage,
    dir: &DirBlock,
    dim: usize,
) -> Result<(), String> {
    let want = pages::CONTENTS_OFFSET
        + pages::dir_used_bytes(dir.n_entries, dim);
    let (lower, upper) = (image.lower(), image.upper());
    let end = pg_sys::BLCKSZ as usize;

    (lower == want && upper == end).then_some(()).ok_or_else(|| {
        format!(
            "directory page {} is free from {lower} to {upper}, its \
             {} entries leave {want} to {end}",
            dir.block, dir.n_entries
        )
    })
}

/// [`publish`] for a list rewritten (module docs, "Sparse lists"):
/// entry `entry` keeps its centroid and takes the chain `written`,
/// and the metapage moves its generation, in one WAL record; the old
/// chain's seal is a record of its own before it. Returns as
/// [`publish`]. The locks, in [`publish`]'s order: the old list's
/// tail, held throughout, then the metapage, then the entry's page.
fn republish(
    index: Index,
    meta: &MetaPage,
    blocks: &[DirBlock],
    entry: usize,
    written: &Written,
    whole: impl FnOnce() -> Option<PageBuf>,
) -> Option<pg_sys::BlockNumber> {
    let dim = meta.dim as usize;
    let Some((home, slot)) = place_of(blocks, entry) else {
        corrupt!(
            index,
            "pg_cubelet: corrupt centroid directory — no entry \
             {entry}"
        )
    };
    // From here to the record no insert appends to the list.
    let mut old = whole()?;
    buffer::write(index, [(&mut old, Image::Delta)], |[image]| {
        pages::seal_in_place(image.contents_mut())
    });
    let mut head = index.read(0, Lock::Exclusive);
    let mut page = index.read(home.block, Lock::Exclusive);
    // `try_write` would raise it with the list's tail still locked.
    let bad =
        [&head, &page].into_iter().find_map(PageBuf::bounds_problem);
    let done: Result<(), String> = match bad {
        Some(problem) => Err(problem),
        None => buffer::try_write(
            index,
            [(&mut head, Image::Delta), (&mut page, Image::Delta)],
            |[m, h]| {
                dir_ends(h, home, dim)?;
                metapage::edit_on_page(m.contents_mut(), |fields| {
                    fields.republish(
                        written.id,
                        crate::pg::next_full_xid(),
                    )
                })
                .and_then(|published| published)?;
                pages::set_dir_entry_chain(
                    h.contents_mut(),
                    slot,
                    dim,
                    written.head,
                    written.id,
                );

                Ok(())
            },
        ),
    };
    if let Err(problem) = done {
        drop((head, page, old));
        corrupt!(index, "pg_cubelet: corrupt index — {problem}");
    }

    Some(old.block())
}

/// Stamps the chain sealed at block `tail`, which a publish retired:
/// a scan that read the old directory took its snapshot before now.
/// Returns the stamp.
fn retire(
    index: Index,
    tail: pg_sys::BlockNumber,
) -> u64 {
    #[cfg(feature = "pg_test")]
    if TEST_FAIL_RETIRE.take() {
        crate::errors::bad_data("a test failed the stamp").raise()
    }
    let fxid = crate::pg::next_full_xid();
    let mut page = index.read(tail, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        pages::retire_in_place(image.contents_mut(), fxid)
    });

    fxid
}

/// Step 5 (module docs) for the chains just retired, each its id and
/// tail. After an error the rest have no stamp either: [`recycle`]
/// gives them one.
fn retire_all(
    index: Index,
    chains: &[(u32, pg_sys::BlockNumber)],
    outcome: &mut Outcome,
) {
    for &(chain, tail) in chains {
        check_for_interrupts();
        let Err(caught) = isolated(|| retire(index, tail)) else {
            continue;
        };
        let failure = Failure {
            chain,
            step: Step::Retire,
            waits: false,
            caught,
        };
        outcome.fail(index, failure);

        return;
    }
}

/// Has a later VACUUM look for pages nothing names, to free.
fn wait(index: Index) {
    let fxid = crate::pg::next_full_xid();
    edit_meta(index, |fields| fields.wait_from(fxid));
}

/// Sets or clears the metapage's split flag, set while a VACUUM
/// writes pages nothing names yet, one record.
pub(super) fn set_running(
    index: Index,
    running: bool,
) {
    edit_meta(index, |fields| fields.set_split_running(running));
}

pub(super) fn edit_meta(
    index: Index,
    edit: impl FnOnce(&mut SplitFields<'_>),
) {
    edit_meta_result(index, |fields| {
        edit(fields);
        Ok::<(), String>(())
    })
}

/// Changes the metapage's split fields in one record; an `Err` from
/// `edit` (nothing written) is a corrupt metapage.
pub(super) fn edit_meta_result<T>(
    index: Index,
    edit: impl FnOnce(&mut SplitFields<'_>) -> Result<T, String>,
) -> T {
    let mut page = index.read(0, Lock::Exclusive);
    let edited = buffer::try_write(
        index,
        [(&mut page, Image::Delta)],
        |[image]| {
            metapage::edit_on_page(image.contents_mut(), edit)
                .and_then(|out| out)
        },
    );
    match edited {
        Ok(out) => out,
        Err(problem) => {
            drop(page);
            corrupt!(
                index,
                "pg_cubelet: corrupt metapage — {problem}"
            )
        }
    }
}

/// The chain ids of the directory's own pages, `blocks` and the
/// center pages.
fn directory_chains(
    meta: &MetaPage,
    blocks: &[DirBlock],
) -> HashSet<u32> {
    blocks
        .iter()
        .map(|dir| dir.chain)
        .chain([meta.centers_chain])
        .collect()
}

/// What [`recycle`] makes of a page.
enum Use {
    /// A list's, the directory's or the statistics'.
    Live,
    /// Reusable already.
    Free,
    /// Of a chain that nothing names, its id, and on a sealed tail
    /// the stamp of the chain's retirement, 0 where it got none.
    Dead(u32, Option<u64>),
}

/// Writes free and records in the free space map every page no list
/// and no part of the directory owns, by its chain id, but those of
/// the retired chains whose stamp is not `removable` (module docs,
/// "Page reuse"). Returns the pages freed and the oldest stamp left.
fn recycle(
    index: Index,
    meta: &MetaPage,
    removable: &impl Fn(u64) -> bool,
) -> (u32, Option<NonZeroU64>) {
    let directory = cached_directory(index, meta);
    let blocks = Walker::new(index).dir_blocks(meta);
    let mut live = directory_chains(meta, &blocks);
    live.extend(
        (0..directory.n_entries()).map(|i| directory.chain_id(i)),
    );
    let use_of = |page: &PageBuf| {
        if page.is_new() || pages::is_free(page.used_contents()) {
            return Use::Free;
        }

        match pages::chain_id_of(page.contents()) {
            // A damaged page may end before its stamp: as unsealed.
            Some(id) if !live.contains(&id) => {
                Use::Dead(id, pages::retired_of(page.used_contents()))
            }
            _ => Use::Live,
        }
    };
    let mut dead = Vec::new();
    // Of each retired chain, its sealed page of the latest stamp: an
    // error between a seal and its publish leaves one with none.
    let mut retired: HashMap<u32, (u64, pg_sys::BlockNumber)> =
        HashMap::new();
    let mut freed = 0;
    for block in 1..index.n_blocks() {
        // The one other page without a chain id, block 0 aside.
        if block == meta.stats_start {
            continue;
        }
        check_for_interrupts();
        crate::pg::vacuum_delay();
        match use_of(&index.read(block, Lock::Share)) {
            Use::Live => continue,
            Use::Dead(chain, stamp) => {
                dead.push((block, chain));
                if let Some(stamp) = stamp {
                    let found = retired
                        .entry(chain)
                        .or_insert((stamp, block));
                    *found = (*found).max((stamp, block));
                }
                continue;
            }
            Use::Free => {}
        }
        #[cfg(feature = "pg_test")]
        if let Some(run) = TEST_BEFORE_RECHECK.take() {
            run();
        }
        let page = index.read(block, Lock::Exclusive);
        // Again under the exclusive lock: an insert may have taken
        // it from the free space map since.
        if matches!(use_of(&page), Use::Free) {
            freed += u32::from(page.is_new());
            free(index, page);
        }
    }
    let now = crate::pg::next_full_xid();
    retired.retain(|_, (stamp, tail)| {
        // None, after an error or a crash, or a damaged one: a stamp
        // of the future would wait for ever.
        if *stamp == 0 || *stamp > now {
            *stamp = retire(index, *tail);
        }

        !removable(*stamp)
    });
    for (block, chain) in dead {
        if retired.contains_key(&chain) {
            continue;
        }
        check_for_interrupts();
        crate::pg::vacuum_delay();
        free(index, index.read(block, Lock::Exclusive));
        freed += 1;
    }
    index.vacuum_free_space_map();
    let oldest = retired.values().map(|(stamp, _)| *stamp).min();

    (freed, oldest.and_then(NonZeroU64::new))
}

/// Writes `page` free, if it is not, and records it in the free space
/// map.
fn free(
    index: Index,
    mut page: PageBuf,
) {
    let block = page.block();
    if page.is_new() || !pages::is_free(page.used_contents()) {
        let body = pages::free_page_body();
        buffer::write(
            index,
            [(&mut page, Image::Full)],
            |[image]| image.write_body(&body),
        );
    }
    drop(page);
    index.record_free_page(block);
}

/// TEST-ONLY: [`TEST_FAIL_SPLIT`]'s entry and SQLSTATE.
#[cfg(feature = "pg_test")]
type FailSplit = (usize, PgSqlErrorCode);

/// TEST-ONLY: a [`TEST_ROUND`], given the entry and the round.
#[cfg(feature = "pg_test")]
type OnRound = Box<dyn Fn(usize, usize)>;

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the entry whose split raises once its new chains
    /// are written, and with what.
    pub(crate) static TEST_FAIL_SPLIT: Cell<Option<FailSplit>> =
        const { Cell::new(None) };
    /// TEST-ONLY: [`came_to_nothing`] raises.
    pub(crate) static TEST_FAIL_REPAIR: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: runs after each round of a split's copy.
    pub(crate) static TEST_ROUND: Cell<Option<OnRound>> =
        const { Cell::new(None) };
    /// TEST-ONLY: [`TOGETHER`].
    pub(crate) static TEST_TOGETHER: Cell<Option<usize>> =
        const { Cell::new(None) };
    /// TEST-ONLY: runs before a rewritten list, by its entry, is
    /// published.
    pub(crate) static TEST_BEFORE_PUBLISH: Cell<Option<OnPublish>> =
        const { Cell::new(None) };
    /// TEST-ONLY: runs once, at the first row a split copies.
    pub(crate) static TEST_MID_ROUND: Cell<Option<OnRound>> =
        const { Cell::new(None) };
    /// TEST-ONLY: the next stamp of a retired chain raises.
    pub(crate) static TEST_FAIL_RETIRE: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: runs once, between [`recycle`]'s two looks at a
    /// free page.
    pub(crate) static TEST_BEFORE_RECHECK:
        Cell<Option<Box<dyn FnOnce()>>> = const { Cell::new(None) };
    /// TEST-ONLY: marking a half to wait raises.
    pub(crate) static TEST_FAIL_MARK: Cell<bool> =
        const { Cell::new(false) };
    /// TEST-ONLY: the most rows a split sampled.
    pub(crate) static TEST_MAX_SAMPLE: Cell<usize> =
        const { Cell::new(0) };
}

/// TEST-ONLY: a [`TEST_BEFORE_PUBLISH`], given the entry.
#[cfg(feature = "pg_test")]
type OnPublish = Box<dyn Fn(usize)>;

#[cfg(feature = "pg_test")]
fn test_before_publish(entry: usize) {
    if let Some(run) = TEST_BEFORE_PUBLISH.take() {
        run(entry);
        TEST_BEFORE_PUBLISH.set(Some(run));
    }
}

#[cfg(feature = "pg_test")]
fn test_mark_failure_point() {
    if TEST_FAIL_MARK.get() {
        crate::errors::bad_data("a test failed the mark").raise()
    }
}

/// TEST-ONLY: a row is being copied.
#[cfg(feature = "pg_test")]
fn test_during_round(
    entry: usize,
    round: usize,
) {
    if let Some(insert) = TEST_MID_ROUND.take() {
        insert(entry, round);
    }
}

/// TEST-ONLY: round `round` of the split of list `entry` was copied.
#[cfg(feature = "pg_test")]
fn test_after_round(
    entry: usize,
    round: usize,
) {
    if let Some(insert) = TEST_ROUND.take() {
        insert(entry, round);
        TEST_ROUND.set(Some(insert));
    }
    if let Some((failing, code)) = TEST_FAIL_SPLIT.get()
        && failing == entry
    {
        crate::errors::error_with_code(
            code,
            format!("a test failed the split of list {entry}"),
            None,
            None,
        )
    }
}

/// TEST-ONLY: ends the free space of the first directory page at its
/// `pd_lower`, or (`lower`) moves that back a byte: damage a publish
/// must refuse.
#[cfg(feature = "pg_test")]
pub(crate) fn test_damage_directory(
    index: Index,
    meta: &MetaPage,
    lower: bool,
) {
    let first = Walker::new(index).dir_blocks(meta)[0].block;
    let mut page = index.read(first, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        let at = image.lower();
        if lower {
            image.set_lower(at - 1);
        } else {
            image.set_upper(at as u16);
        }
    });
}

/// TEST-ONLY: seals entry `entry`'s one-page list, as a crash between
/// the seal and the publish leaves it.
#[cfg(feature = "pg_test")]
pub(crate) fn test_seal(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) {
    let chain = cached_directory(index, meta).chain(entry);
    let mut page =
        read_chain_page(index, chain.id, chain.head, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        pages::seal_in_place(image.contents_mut())
    });
}

/// TEST-ONLY: the TIDs of entry `entry`'s list, as `ctid::text`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_tail_tids(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) -> Vec<String> {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let mut out = Vec::new();
    walker.chain_pages(
        directory.chain(entry),
        &geometry,
        |_, page| {
            out.extend((0..page.n).map(|i| {
                let (block, offset) = page.tid(i);
                format!("({block},{offset})")
            }))
        },
    );

    out
}

/// TEST-ONLY: entry `entry`'s `tried` (`pages` module docs).
#[cfg(feature = "pg_test")]
pub(crate) fn test_tried(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) -> u32 {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    let chain = directory.chain(entry);
    let head =
        read_chain_page(index, chain.id, chain.head, Lock::Share);

    parsed(index, head, &geometry, |page| page.tried).1
}

/// TEST-ONLY: sets entry `entry`'s `tried`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_set_tried(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    rows: usize,
) {
    let list = Pending {
        rows,
        chain: cached_directory(index, meta).chain_id(entry),
        tried: 0,
    };
    set_tried(index, meta, &list);
}

/// TEST-ONLY: writes `n` copies of entry 0's first record through a
/// [`ChainWriter`] and returns the records of each page of the chain.
#[cfg(feature = "pg_test")]
pub(crate) fn test_write_chain(
    index: Index,
    meta: &MetaPage,
    n: usize,
) -> Vec<usize> {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let id = edit_meta_result(index, |f| f.reserve_chain_ids(1));
    let mut writer = ChainWriter::new(index, &geometry, id);
    let chain = directory.chain(0);
    let start = Cursor::start(chain);
    walk_records(
        index,
        chain,
        &geometry,
        start,
        1,
        crate::pg::vacuum_delay,
        |record| {
            for _ in 0..n {
                writer.push(record);
            }
        },
    );
    let Some(written) = writer.save() else {
        assert_eq!(n, 0);

        return Vec::new();
    };
    assert_eq!((written.id, written.rows), (id, n));
    let chain = ChainRef {
        head: written.head,
        id,
        generation: meta.generation,
    };
    let mut pages = Vec::new();
    walker.chain_pages(chain, &geometry, |_, p| pages.push(p.n));

    pages
}

/// TEST-ONLY: [`unused_pages`] of `index`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_unused_pages(index: Index) -> usize {
    let meta = metapage::read(index);
    let n_blocks = index.n_blocks() as usize;

    unused_pages(&meta, survey(index, &meta).pages, n_blocks)
}

/// TEST-ONLY: the records of entry 0's list past the first `read`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_unread(
    index: Index,
    read: usize,
) -> usize {
    let meta = metapage::read(index);
    let chain = cached_directory(index, &meta).chain(0);
    let cursor = Cursor {
        read,
        ..Cursor::start(chain)
    };
    let geometry = Walker::new(index).geometry(&meta);

    cursor.unread(index, chain, &geometry)
}

/// TEST-ONLY: sets the metapage's split flag, as a split that did not
/// finish leaves it.
#[cfg(feature = "pg_test")]
pub(crate) fn test_mark_interrupted(index: Index) {
    set_running(index, true);
}

/// TEST-ONLY: overwrites entry `entry`'s chain id in the directory,
/// as a corrupt one would read.
#[cfg(feature = "pg_test")]
pub(crate) fn test_set_entry_chain_id(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    chain_id: u32,
) {
    let dim = meta.dim as usize;
    let blocks = Walker::new(index).dir_blocks(meta);
    let (dir, slot) = place_of(&blocks, entry).expect("an entry");
    let at = pages::DIR_HEADER_SIZE
        + slot * pages::dir_entry_size(dim)
        + Packed::size(dim)
        + 4;
    let mut page = index.read(dir.block, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        image.contents_mut()[at..at + 4]
            .copy_from_slice(&chain_id.to_le_bytes())
    });
    drop(page);
    index.invalidate_relcache();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_index_is_split_as_if_built_at_its_threshold() {
        let bound = |rows, built_rows, n_lists| {
            flat_split_bound(rows, built_rows, 1_024, n_lists)
        };
        // A rebuild keeps one list.
        assert_eq!(bound(1_023, 0, 0), None);
        assert_eq!(flat_split_bound(0, 0, 0, 0), None);
        assert_eq!(bound(1_024, 0, 0), Some(64.0));
        // A rebuild of 10,000 rows makes 100 lists of 100.
        assert_eq!(bound(10_000, 0, 0), Some(SPLIT_FACTOR * 100.0));
        // `n_lists` set: that many at the threshold, more later at
        // the same pace, one included.
        assert_eq!(bound(4_096, 0, 16), Some(SPLIT_FACTOR * 128.0));
        assert_eq!(bound(4_096, 0, 1), Some(SPLIT_FACTOR * 2_048.0));
        // Built on more rows, all dead.
        assert_eq!(bound(4_096, 4_096, 1), Some(6_144.0));
    }

    #[test]
    fn the_bound_is_a_fresh_builds_list_size_times_the_factor() {
        assert_eq!(split_bound(1, 0, 10), None);
        assert_eq!(split_bound(1, 10, 0), None);
        // 10,000 rows built into 100 lists, grown to 40,000: a fresh
        // build has 200 lists of 200.
        let bound = split_bound(40_000, 10_000, 100).unwrap();
        assert!((bound - SPLIT_FACTOR * 200.0).abs() < 1e-9);
        // Unchanged rows: the built lists' size.
        let bound = split_bound(10_000, 10_000, 100).unwrap();
        assert!((bound - SPLIT_FACTOR * 100.0).abs() < 1e-9);
        // Never below the smallest list worth splitting.
        assert_eq!(
            split_bound(100, 100, 50),
            Some(MIN_SPLIT_ROWS as f64)
        );
    }

    fn parts(
        points: &[[f32; 2]],
        metric: Metric,
        seed: u64,
    ) -> Option<[Vec<f32>; 2]> {
        let rows: Vec<Vec<f32>> =
            points.iter().map(|p| p.to_vec()).collect();

        two_means(&rows, metric, SplitMix64::new(seed), &mut || ())
    }

    #[test]
    fn two_means_parts_two_clouds() {
        let mut points = Vec::new();
        for i in 0..50 {
            let t = i as f32 * 0.01;
            points.push([-5.0 + t, t]);
            points.push([5.0 - t, -t]);
        }
        for seed in 0..8 {
            let [c1, c2] = parts(&points, Metric::L2, seed).unwrap();
            assert!(
                c1[0].signum() != c2[0].signum()
                    && c1[0].abs() > 4.0
                    && c2[0].abs() > 4.0,
                "seed {seed}: {c1:?} {c2:?}"
            );
        }
    }

    /// Two far outliers beside two clouds: the clouds are parted, not
    /// the outliers peeled off, for most seeds.
    #[test]
    fn two_means_parts_the_clouds_not_the_outliers() {
        let mut points = Vec::new();
        for i in 0..50 {
            let t = i as f32 * 0.01;
            points.push([-5.0 + t, t]);
            points.push([5.0 - t, -t]);
        }
        points.push([0.0, 60.0]);
        points.push([0.0, 61.0]);
        let mut parted = 0;
        for seed in 0..20 {
            let [c1, c2] = parts(&points, Metric::L2, seed).unwrap();
            let left = points
                .iter()
                .filter(|p| sq(&p[..], &c1) <= sq(&p[..], &c2))
                .count();
            parted += usize::from(left.min(102 - left) > 10);
        }
        assert!(parted >= 15, "{parted} of 20 seeds");
    }

    #[test]
    fn two_means_refuses_one_point() {
        assert!(parts(&[[1.0, 2.0]; 80], Metric::L2, 3).is_none());
        assert!(parts(&[[1.0, 2.0]], Metric::L2, 3).is_none());
    }

    #[test]
    fn cosine_halves_are_unit() {
        let mut points = Vec::new();
        for i in 0..40 {
            let a = i as f32 * 0.01;
            points.push([a.cos(), a.sin()]);
            points.push([-(a.cos()), a.sin()]);
        }
        let [c1, c2] = parts(&points, Metric::Cosine, 1).unwrap();
        for c in [c1, c2] {
            let n = (c[0] * c[0] + c[1] * c[1]).sqrt();
            assert!((n - 1.0).abs() < 1e-5, "{c:?}");
        }
    }

    fn list(
        rows: usize,
        chain: u32,
        tried: u32,
    ) -> Pending {
        Pending { rows, chain, tried }
    }

    #[test]
    fn a_half_as_long_as_its_list_is_not_split_again() {
        assert!(shrank(&list(899, 1, 0), 1_000));
        assert!(!shrank(&list(900, 1, 0), 1_000));
    }

    /// A list whose split came to nothing waits until it has grown a
    /// quarter.
    #[test]
    fn a_list_tried_without_result_waits_to_grow() {
        assert!(list(1_000, 7, 0).grown());
        assert!(!list(1_249, 7, 1_000).grown());
        assert!(list(1_250, 7, 1_000).grown());

        let mut unsplit = Unsplit::default();
        let lists = [
            list(1_000, 1, 1_000),
            list(1_000, 2, 0),
            list(100, 3, 0),
            list(2_000, 4, 1_000),
        ];
        let due: Vec<u32> = due(&lists, 100.0, &mut unsplit)
            .iter()
            .map(|l| l.chain)
            .collect();
        assert_eq!(due, [2, 4], "past the bound and grown");
        assert_eq!(unsplit.waiting, 1);
    }

    /// A list is sparse past twice the pages its rows fill; one
    /// without a row keeps a page, and is sparse past two.
    #[test]
    fn a_list_is_sparse_past_twice_its_rows_pages() {
        assert!(!sparse(640, 10, 64));
        assert!(!sparse(640, 20, 64));
        assert!(sparse(640, 21, 64));
        assert!(!sparse(641, 22, 64));
        assert!(!sparse(1, 2, 64));
        assert!(sparse(1, 3, 64));
        assert!(!sparse(0, 2, 64));
        assert!(sparse(0, 3, 64));
    }

    /// Any field set makes an outcome worth a log line.
    #[test]
    fn an_outcome_is_empty_only_with_nothing_in_it() {
        assert!(Outcome::default().is_empty());
        let each: [fn(&mut Outcome); 7] = [
            |o| o.splits = 1,
            |o| o.dead = 1,
            |o| o.freed = 1,
            |o| o.compacted = 1,
            |o| o.sparse_left = 1,
            |o| o.unsplit.waiting = 1,
            |o| o.repaired = true,
        ];
        for set in each {
            let mut outcome = Outcome::default();
            set(&mut outcome);
            assert!(!outcome.is_empty(), "{outcome:?}");
        }
    }
}
