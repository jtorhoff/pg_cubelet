//! List splits, run by `amvacuumcleanup`: an index's lists stay near
//! the size a build would give its rows, instead of growing until a
//! REINDEX. Clean-room from the paper: SPFresh's LIRE protocol (Xu
//! et al., "SPFresh: Incremental In-Place Update for Billion-Scale
//! Vector Search", SOSP 2023): a list grown past a bound is split by
//! 2-means, and rows of its nearest lists closer to a new centroid
//! move there.
//!
//! ## When
//! A build of `n` rows into `L` lists has `n / L` rows a list, and
//! the default `L = sqrt(n)` gives a fresh build of `n'` rows
//! `sqrt(n n') / L`: a list over [`SPLIT_FACTOR`] times that is
//! split. Simulated on SIFT1M and wiki_dpr at up to 4x growth and
//! with topics the build never saw, splits with [`NEIGHBOURS`]
//! neighbours kept the scan cost at matched recall within -4..+6%
//! of a fresh build, where the unsplit index paid +19..+50%. An
//! index of fewer than [`MIN_LISTS`] lists is not split: inserts
//! need a list that is not sealed.
//!
//! ## How, for list `l`
//! 1. Seal: the `SEALED` flag on `l`'s tail. An insert that meets it
//!    appends to the nearest unsealed list (`engine::insert`), so
//!    `l`'s records are frozen.
//! 2. 2-means on a sample of `l`'s rows, read from the heap (any
//!    version, `SnapshotAny`), into centroids `c1` and `c2`. Mark
//!    the [`NEIGHBOURS`] lists nearest `l` touched (their heads):
//!    rows move to and from them.
//! 3. Take two chain ids in the metapage, then stream `l`'s rows:
//!    each goes to the nearest of `c1`, `c2` and the [`NEIGHBOURS`]
//!    centroids nearest `l`'s. A row for a half is written to that
//!    half's new chain (`A` or `B`, on pages nothing names); one for
//!    a neighbour is appended to its chain, but only once both
//!    halves hold a row: a split that would leave one empty stops
//!    having sent nothing. A pruned row is dead and dropped. No
//!    buffer lock is held between rows ([`ChainWriter`]): the VACUUM
//!    stays cancellable.
//! 4. A neighbour's row closer to `c1` or `c2` than to its own
//!    centroid is copied to that half: its code bounds that distance
//!    (the scan's pruning bound, `blockscan`), and only a row the
//!    bound does not rule out is read from the heap and measured.
//!    Left out where `l`'s TIDs, held to copy no row twice, are past
//!    `maintenance_work_mem`.
//! 5. Publish, in one WAL record: entry `l` becomes `(c1, A)`, a new
//!    last entry `(c2, B)`, and the metapage counts the list, moves
//!    its generation and stamps the retirement.
//!
//! No row goes missing for any scan: each row is in a chain the
//! directory the scan read names, before and after 5. A row copied in
//! 4 is in two lists until the stamp is past every snapshot, so a
//! scan of the old directory still finds it in its neighbour; the
//! first VACUUM past the stamp drops the copy farther from its
//! centroid ([`dedupe`]), reading only the new lists and the touched
//! ones (every list after a crash). Scans drop a second copy by TID
//! meanwhile (`scan::ivf`, `scan::exact`). A scan keeps the directory
//! it read (`metapage::read` reloads one of another generation). On a
//! standby nothing holds the cleanup back for a query of an older
//! directory: the cleanup counts itself in the metapage, and such a
//! scan, having read its lists, is cancelled if the count moved
//! (`scan::directory::check_sweeps`).
//!
//! ## Page reuse
//! After 5 no entry names `l`'s old chain. Its pages are reused once
//! no snapshot is older than the stamp, the next full transaction id
//! read under the metapage's lock in 5 (a scan that read the old
//! generation took its snapshot before), as nbtree reuses deleted
//! pages: the first VACUUM past it writes them free
//! (`pages::free_page_body`) and records them in the free space map,
//! where `Index::allocate` finds them for list chains. A page is
//! reused when its chain id is no entry's: only this module writes
//! chains of new ids, and inserts extend only chains an entry names.
//! Nothing holds a standby's queries against the stamp (but
//! `hot_standby_feedback`): there a scan checks every page's chain
//! id (`chain::Walker::chain_pages`) and is cancelled where a reused
//! page carries another.
//!
//! ## Interruption
//! The metapage's split flag is set before the first seal and
//! cleared after the last split. A crash between leaves at most a
//! sealed list (split first, or unsealed), pages of a chain never
//! published (its ids were taken: reused as retired ones) and rows in
//! two lists. The next VACUUM stamps what it left, and the one past
//! that stamp drops every second copy.
//!
//! Each split runs in a subtransaction of its own, and
//! `amvacuumcleanup` runs the whole in one: an error is a WARNING
//! naming its SQLSTATE, and the other lists and the VACUUM go on. A
//! list whose split came to nothing (an error, too few rows, rows
//! alike, a half left empty) is unsealed, what it left is stamped,
//! and its head keeps its row count: it is not tried again until it
//! has grown a quarter, or each VACUUM would leave the same copies.

#![forbid(unsafe_code)]

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

// The test failure point's.
#[cfg(feature = "pg_test")]
use std::cell::Cell;

use pgrx::prelude::*;

use super::{
    blockscan::{self, CandBuf, ScanCounters, nan_last},
    buffer::{self, Image, Index, Lock, PageBuf, corrupt},
    cache::Directory,
    chain::{Chain, ChainRef, Walker},
    cpu_paths::kernel_for_scan,
    distance,
    heap::{Heap, SplitRead, tid_of},
    insert::{Refused, append_to_chain},
    metapage::{self, Copies, INVALID_BLOCK, MetaPage, SplitFields},
    metric::{Metric, exact_key},
    options::MAX_N_LISTS,
    pages::{
        self, Geometry, ListBody, ListPage, ListRecord, PageFlags,
    },
    rabitq,
    rng::{SplitMix64, domain},
    rotation::Rotation,
    scan::{cached_directory, cached_rotation},
    scorer::Scorer,
    sorter::Bytes,
    vacuum::{SweepStats, sweep_chain},
};

/// How far past a fresh build's list size a list grows before it is
/// split (module docs): its halves then hold about 0.75 of it.
pub(crate) const SPLIT_FACTOR: f64 = 1.5;
/// The lists nearest a split one whose rows may move into its halves,
/// and its rows into them (module docs).
pub(crate) const NEIGHBOURS: usize = 4;
/// Lloyd iterations of a split's 2-means.
const ITERATIONS: usize = 10;
/// A list of fewer rows is not split, whatever the bound: its halves
/// would be too small to estimate centroids from.
const MIN_SPLIT_ROWS: usize = 64;
/// The fewest non-empty lists an index is split with: one is sealed
/// while it splits, and an insert needs another.
pub(crate) const MIN_LISTS: usize = 2;
/// Runs of 2-means a split picks the best of.
const RESTARTS: usize = 4;
/// A half is split again in the same VACUUM only below this share of
/// the list it came from.
const SHRINK: f64 = 0.9;
/// Surveys of the lists one VACUUM splits by: a split's rows for a
/// neighbour can grow it past the bound, which the next finds.
const ROUNDS: usize = 3;
/// Bytes a split spends on a TID of its list it holds (step 4).
const HELD_ENTRY_BYTES: usize = 48;

/// What one VACUUM's [`maintain`] did, for its log line.
#[derive(Debug, Default)]
pub(crate) struct Outcome {
    pub(crate) splits: u32,
    /// Rows a split list sent to a neighbour, and rows of neighbours
    /// copied into a split's halves; a split that stopped included.
    pub(crate) moved: u64,
    /// Rows of a split list whose heap tuple was gone: dropped.
    pub(crate) dead: u64,
    /// Second copies dropped, once past the stamp.
    pub(crate) deduped: u64,
    /// Pages written free for reuse.
    pub(crate) freed: u32,
    /// Splits that left out step 4 (module docs): the list held more
    /// rows than `maintenance_work_mem` tracks.
    pub(crate) no_reassign: u32,
    /// Lists past the bound left unsplit, by why.
    pub(crate) unsplit: Unsplit,
    /// A split a crash cut short was stamped for repair, or one that
    /// stopped (an error, a half left empty) for its cleanup.
    pub(crate) repaired: bool,
    /// Splits an error stopped, with the entry and the error; the
    /// others went on. A failed repair of one is here too.
    pub(crate) failed: Vec<(usize, crate::guard::Caught)>,
}

/// Lists past the bound a VACUUM left unsplit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unsplit {
    /// Too few live rows.
    pub(crate) too_few: u32,
    /// Rows 2-means cannot part (all alike).
    pub(crate) unparted: u32,
    /// A half left empty once rows went to neighbours.
    pub(crate) empty_half: u32,
    /// An index of fewer than [`MIN_LISTS`] lists.
    pub(crate) few_lists: u32,
    /// At `MAX_N_LISTS`.
    pub(crate) full: u32,
    /// Not grown since a split of it came to nothing.
    pub(crate) waiting: u32,
}

impl Outcome {
    /// Nothing done and nothing wrong: no log line. Every field, so
    /// a new one cannot be left out.
    pub(crate) fn is_empty(&self) -> bool {
        let Outcome {
            splits,
            moved,
            dead,
            deduped,
            freed,
            no_reassign,
            unsplit,
            repaired,
            failed,
        } = self;

        *splits == 0
            && *moved == 0
            && *dead == 0
            && *deduped == 0
            && *freed == 0
            && *no_reassign == 0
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

/// `amvacuumcleanup`'s list maintenance (module docs): past the
/// stamp, drops second copies and reuses retired pages; stamps an
/// interrupted split for repair; then splits each sealed list and
/// each list past [`split_bound`], largest first. `heap` reads rows
/// under `SnapshotAny`.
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

/// [`maintain`] with `removable` deciding whether the stamp is past
/// every snapshot: a test's own transaction holds it back. What it
/// did goes to `outcome`, which outlives an error.
pub(crate) fn maintain_with(
    index: Index,
    heap: Heap,
    removable: impl Fn(u64) -> bool,
    outcome: &mut Outcome,
) {
    let meta = metapage::read(index);
    if meta.is_flat || meta.n_lists == 0 {
        return;
    }
    let state = metapage::read_split_state(index);
    if let Some(waiting) = state.waiting
        && removable(waiting.stamp.get())
    {
        outcome.deduped = dedupe(index, &meta, waiting.copies);
        outcome.freed = recycle(index, &meta);
        edit_meta(index, |fields| fields.clear_recycle());
    }
    if state.interrupted {
        outcome.repaired = true;
        edit_meta(index, |fields| {
            fields.repair(crate::pg::next_full_xid())
        });
    }

    let lists = survey(index, &meta);
    let rows: u64 = lists.iter().map(|l| l.rows as u64).sum();
    let bound =
        split_bound(rows, meta.total_vectors, meta.built_lists)
            .unwrap_or(f64::INFINITY);
    // Lists this VACUUM leaves unsplit: not tried again.
    let mut left = HashSet::new();
    let mut queue = due(&lists, bound, &mut left, outcome);
    if queue.is_empty() {
        if state.interrupted {
            set_running(index, false);
        }

        return;
    }
    if lists.len() < MIN_LISTS {
        warning!(
            "pg_cubelet: index \"{}\" has fewer than {MIN_LISTS} \
             lists: its lists past the split bound stay unsplit, as \
             an insert needs a list that is not sealed",
            index.name()
        );
    }

    set_running(index, true);
    // A failed repair leaves the split flag set: the next VACUUM
    // repairs as after a crash.
    let mut unrepaired = false;
    for round in 0..ROUNDS {
        if round > 0 {
            // A split's rows for a neighbour may have grown it past
            // the bound.
            let meta = metapage::read(index);
            queue =
                due(&survey(index, &meta), bound, &mut left, outcome);
        }
        // Sealed first, then largest: `pop` takes the greatest.
        queue.sort_unstable();
        while let Some(pending) = queue.pop() {
            check_for_interrupts();
            let entry = pending.entry;
            left.insert(entry);
            let meta = metapage::read(index);
            let full = metapage::read_split_state(index).n_lists
                >= MAX_N_LISTS;
            if full || lists.len() < MIN_LISTS {
                if full && outcome.unsplit.full == 0 {
                    warning!(
                        "pg_cubelet: index \"{}\" has the most \
                         lists an index holds ({MAX_N_LISTS}): its \
                         lists past the split bound stay unsplit",
                        index.name()
                    );
                }
                if full {
                    outcome.unsplit.full += 1;
                } else {
                    outcome.unsplit.few_lists += 1;
                }
                unseal_entry(index, &meta, entry);
                continue;
            }
            // Its own subtransaction: an error in one list (a heap
            // row it cannot read) leaves the others to split. What
            // it moved stays on the pages, and in `tally`.
            let mut tally = Tally::default();
            let tried = crate::guard::isolated_unless(
                std::panic::AssertUnwindSafe(|| {
                    split(index, heap, entry, &mut tally)
                }),
                |caught| caught.ends_the_call(),
            );
            outcome.moved += tally.moved;
            let end = match tried {
                Ok(end) => end,
                Err(caught) => {
                    outcome.failed.push((entry, caught));
                    // Unsealed, marked tried and stamped: its copies
                    // wait among the lists it marked touched.
                    let repaired = crate::guard::isolated_unless(
                        std::panic::AssertUnwindSafe(|| {
                            came_to_nothing(index, &meta, entry, true)
                        }),
                        |caught| caught.ends_the_call(),
                    );
                    match repaired {
                        Ok(()) => outcome.repaired = true,
                        Err(caught) => {
                            unrepaired = true;
                            outcome.failed.push((entry, caught));
                        }
                    }
                    continue;
                }
            };
            match end {
                Ended::Split(halves) => {
                    outcome.splits += 1;
                    outcome.dead += tally.dead;
                    if tally.no_reassign {
                        outcome.no_reassign += 1;
                    }
                    let again = requeue(halves, pending.rows, bound);
                    // A later round may split a half again, once a
                    // neighbour's split sent it rows, but not one
                    // past the bound that did not shrink.
                    for half in halves {
                        if half.rows as f64 > bound
                            && !again.contains(&half)
                        {
                            left.insert(half.entry);
                        } else {
                            left.remove(&half.entry);
                        }
                    }
                    queue.extend(again);
                    queue.sort_unstable();
                }
                Ended::TooFew => outcome.unsplit.too_few += 1,
                Ended::Unparted => outcome.unsplit.unparted += 1,
                Ended::EmptyHalf => {
                    outcome.unsplit.empty_half += 1;
                    outcome.repaired = true;
                }
            }
        }
    }
    if !unrepaired {
        set_running(index, false);
    }
}

/// The halves of a list of `parent` rows split again in the same
/// VACUUM: those past `bound` that shrank below [`SHRINK`] of it, so
/// a split that made no progress is not repeated.
fn requeue(
    halves: [Pending; 2],
    parent: usize,
    bound: f64,
) -> Vec<Pending> {
    halves
        .into_iter()
        .filter(|h| {
            h.rows as f64 > bound
                && (h.rows as f64) < SHRINK * parent as f64
        })
        .collect()
}

/// The lists of `lists` a VACUUM splits now: sealed ones, and those
/// past `bound` but in `left` that have grown past their last try
/// (the others count as waiting and join `left`).
fn due(
    lists: &[Pending],
    bound: f64,
    left: &mut HashSet<usize>,
    outcome: &mut Outcome,
) -> Vec<Pending> {
    let mut due = Vec::new();
    for l in lists {
        if left.contains(&l.entry)
            || !(l.sealed || l.rows as f64 > bound)
        {
            continue;
        }
        // A sealed list is split, or unsealed, whatever came before.
        if !l.sealed && !l.grown() {
            outcome.unsplit.waiting += 1;
            left.insert(l.entry);
            continue;
        }
        due.push(*l);
    }

    due
}

/// After a split that came to nothing (an error, a half left empty,
/// too few rows, rows it could not part): `l` marked with its rows,
/// so it waits to grow, and unsealed; where it `wrote` (pages, rows
/// for neighbours), those stamped for the cleanup.
fn came_to_nothing(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    wrote: bool,
) {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let chain = directory.chain(entry);
    let mut rows = 0usize;
    walker.chain_pages(chain, &geometry, |_, page| rows += page.n);
    set_tried(index, chain, rows);
    if wrote {
        let stamp = crate::pg::next_full_xid();
        edit_meta(index, |fields| fields.stopped(stamp));
    }
    set_seal(index, chain, &geometry, false);
}

/// A list waiting for [`maintain`], or one [`survey`] found. Ordered
/// sealed first, then by rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    /// Its tail is sealed: a split did not finish.
    sealed: bool,
    rows: usize,
    entry: usize,
    /// Its rows when a split of it last came to nothing, 0 for none.
    tried: u32,
}

impl Pending {
    /// Grown a quarter past its last try, or never tried: a split
    /// that came to nothing is not repeated on the same rows.
    fn grown(&self) -> bool {
        self.tried == 0
            || self.rows as u64 * 4 >= u64::from(self.tried) * 5
    }
}

/// Each non-empty list's rows and whether it is sealed. Raises where
/// the metapage's next chain id is not past every entry's: a new
/// chain could take a live list's id.
fn survey(
    index: Index,
    meta: &MetaPage,
) -> Vec<Pending> {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let next = metapage::read_split_state(index).next_chain_id;
    let top = (0..directory.n_entries())
        .map(|i| directory.chain_id(i))
        .max()
        .unwrap_or(0);
    if next <= top {
        corrupt!(
            index,
            "pg_cubelet: corrupt metapage — next_chain_id {next} is \
             not past the directory's chain id {top}"
        );
    }

    (0..directory.n_entries())
        .filter(|&entry| directory.list_head(entry) != INVALID_BLOCK)
        .map(|entry| {
            let chain = directory.chain(entry);
            let (mut rows, mut sealed, mut tried) = (0, false, 0);
            walker.chain_pages(chain, &geometry, |block, page| {
                if block == chain.head {
                    tried = page.tried;
                }
                rows += page.n;
                sealed =
                    page.next_block == INVALID_BLOCK && page.sealed();
            });
            crate::pg::vacuum_delay();

            Pending {
                sealed,
                rows,
                entry,
                tried,
            }
        })
        .collect()
}

/// One half of a split list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Half {
    A,
    B,
}

impl Half {
    fn at(self) -> usize {
        match self {
            Half::A => 0,
            Half::B => 1,
        }
    }
}

/// Where a split sends a row of its list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dest {
    Half(Half),
    /// The neighbour's directory entry.
    Neighbour(usize),
}

/// How a [`split`] ended, but in an error.
enum Ended {
    /// Published: the halves, as [`Pending`] lists.
    Split([Pending; 2]),
    /// Unsealed, marked tried, untouched: too few live rows ...
    TooFew,
    /// ... or rows 2-means cannot part.
    Unparted,
    /// Unsealed and marked tried once a half was left empty, its
    /// pages stamped. No row went to a neighbour: those wait until
    /// both halves hold one.
    EmptyHalf,
}

/// What a [`split`] did on the way, kept when it stops: the rows it
/// moved, the dead ones it dropped (counted only if it published),
/// and whether it left out step 4.
#[derive(Default)]
struct Tally {
    moved: u64,
    dead: u64,
    no_reassign: bool,
}

/// Splits entry `entry`'s list (module docs), counting into `tally`.
/// No buffer lock is held across a heap read or a page of another
/// list: a VACUUM stays cancellable throughout.
fn split(
    index: Index,
    heap: Heap,
    entry: usize,
    tally: &mut Tally,
) -> Ended {
    let meta = metapage::read(index);
    let directory = cached_directory(index, &meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(&meta);
    let chain = directory.chain(entry);
    let dim = meta.dim as usize;

    // 1-2.
    set_seal(index, chain, &geometry, true);
    let mut rows = 0;
    walker.chain_pages(chain, &geometry, |_, page| rows += page.n);
    let stride = rows.div_ceil(sample_cap(dim)).max(1);
    let mut fetch = heap.fetch();
    let mut sample = Vec::new();
    let mut at = 0usize;
    // `l`'s TIDs, within a budget: a list split again in one VACUUM
    // holds copies of rows its neighbours still have, which 4 must
    // not copy in again. Past the budget 4 is left out.
    let budget =
        crate::pg::maintenance_work_mem_bytes() / HELD_ENTRY_BYTES;
    let mut held: Option<HashSet<(u32, u16)>> =
        (rows <= budget).then(HashSet::new);
    walk_records(index, chain, &geometry, |records| {
        for record in records {
            if let Some(held) = held.as_mut() {
                held.insert(record.tid);
            }
            at += 1;
            if !(at - 1).is_multiple_of(stride) {
                continue;
            }
            check_for_interrupts();
            if let SplitRead::Vector(x) = fetch.split_read(
                tid_of(record.tid),
                meta.heap_attnum,
                dim,
            ) {
                sample.push(in_index_space(meta.metric, x));
            }
        }
    });
    if sample.len() * stride < MIN_SPLIT_ROWS {
        came_to_nothing(index, &meta, entry, false);

        return Ended::TooFew;
    }
    let seed = SplitMix64::for_domain(
        meta.seed ^ u64::from(chain.id),
        domain::SPLIT,
    );
    let parted = two_means(&sample, meta.metric, seed, &mut || {
        check_for_interrupts()
    });
    drop(sample);
    let Some(halves) = parted else {
        came_to_nothing(index, &meta, entry, false);

        return Ended::Unparted;
    };
    let neighbours =
        nearest_entries(&directory, directory.centroid(entry), entry);
    // Before a row moves to or from one: the copy cleanup reads the
    // lists so marked.
    for &neighbour in &neighbours {
        mark_touched(index, directory.chain(neighbour), &geometry);
    }

    // 3.
    let first =
        edit_meta_result(index, |fields| fields.reserve_chain_ids(2));
    let rotation = cached_rotation(index, &meta);
    let mut writers = [
        ChainWriter::new(index, &geometry, first),
        ChainWriter::new(index, &geometry, first + 1),
    ];
    walk_records(index, chain, &geometry, |records| {
        for record in records {
            check_for_interrupts();
            let x = match fetch.split_read(
                tid_of(record.tid),
                meta.heap_attnum,
                dim,
            ) {
                SplitRead::Vector(x) => {
                    in_index_space(meta.metric, x)
                }
                SplitRead::Gone => {
                    tally.dead += 1;
                    continue;
                }
            };
            // A row for a neighbour waits for both halves to hold
            // one: a split that leaves a half empty must not have
            // sent rows anywhere.
            let started = writers.iter().all(|w| w.rows() > 0);
            let half =
                match assign(&x, &halves, &neighbours, &directory) {
                    Dest::Half(half) => half,
                    Dest::Neighbour(_) if !started => {
                        nearer(&x, &halves)
                    }
                    Dest::Neighbour(neighbour) => {
                        let centroid = directory.centroid(neighbour);
                        let moved =
                            encoded(&rotation, &x, centroid, record);
                        match append_to_chain(
                            index,
                            directory.chain(neighbour),
                            meta.format,
                            meta.code_bytes(),
                            meta.has_filter(),
                            &moved,
                        ) {
                            Ok(()) => {
                                tally.moved += 1;
                                continue;
                            }
                            // Sealed by a split that did not finish.
                            Err(Refused::Sealed) => {
                                nearer(&x, &halves)
                            }
                            Err(Refused::Retired) => corrupt!(
                                index,
                                "pg_cubelet: corrupt index — list \
                             {neighbour}'s chain carries another \
                             chain id"
                            ),
                        }
                    }
                };
            let centroid = &halves[half.at()];
            writers[half.at()]
                .push(&encoded(&rotation, &x, centroid, record));
        }
    });
    #[cfg(feature = "pg_test")]
    if TEST_FAIL_SPLIT.get() == Some(entry) {
        // internal: a test's failure point, past step 3.
        error!("pg_cubelet: a test failed the split of list {entry}");
    }

    // 4.
    let movers = match held.as_ref() {
        Some(_) => &neighbours[..],
        None => {
            tally.no_reassign = true;

            &[][..]
        }
    };
    for &neighbour in movers {
        closer_rows(
            index,
            &meta,
            &directory,
            neighbour,
            &halves,
            &mut |tid| match fetch.split_read(
                tid_of(tid),
                meta.heap_attnum,
                dim,
            ) {
                SplitRead::Vector(x) => {
                    Some(in_index_space(meta.metric, x))
                }
                SplitRead::Gone => None,
            },
            &mut |half, x, record| {
                if let Some(held) = held.as_mut()
                    && !held.insert(record.tid)
                {
                    return;
                }
                let centroid = &halves[half.at()];
                writers[half.at()]
                    .push(&encoded(&rotation, &x, centroid, &record));
                tally.moved += 1;
            },
        );
    }
    drop(fetch);

    let [a, b] = writers.map(ChainWriter::finish);
    if a.rows == 0 || b.rows == 0 {
        // Their pages carry ids no entry names: reused once stamped.
        came_to_nothing(index, &meta, entry, true);

        return Ended::EmptyHalf;
    }

    // 5.
    let new_entry = publish(
        index,
        &meta,
        entry,
        [
            NewList {
                centroid: &halves[0],
                head: a.head,
                id: first,
            },
            NewList {
                centroid: &halves[1],
                head: b.head,
                id: first + 1,
            },
        ],
    );

    Ended::Split([
        Pending {
            sealed: false,
            rows: a.rows,
            entry,
            tried: 0,
        },
        Pending {
            sealed: false,
            rows: b.rows,
            entry: new_entry,
            tried: 0,
        },
    ])
}

/// The most rows a split's 2-means samples: half of
/// `maintenance_work_mem` in vectors of `dim`, at least a few times
/// [`MIN_SPLIT_ROWS`].
fn sample_cap(dim: usize) -> usize {
    let per_row = dim * size_of::<f32>() + size_of::<Vec<f32>>();

    (crate::pg::maintenance_work_mem_bytes() / 2 / per_row)
        .max(4 * MIN_SPLIT_ROWS)
}

/// `x` as the index encodes it: unit for cosine.
fn in_index_space(
    metric: Metric,
    mut x: Vec<f32>,
) -> Vec<f32> {
    if metric == Metric::Cosine {
        distance::normalize(&mut x);
    }

    x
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
            let mut c: Vec<f32> =
                sum.iter().map(|s| (s / n as f64) as f32).collect();
            if metric == Metric::Cosine {
                distance::normalize(&mut c);
            }

            c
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

/// The [`NEIGHBOURS`] non-empty entries but `entry` whose centroids
/// are nearest `centroid`, nearest first.
fn nearest_entries(
    directory: &Directory,
    centroid: &[f32],
    entry: usize,
) -> Vec<usize> {
    let mut near: Vec<(f32, usize)> = (0..directory.n_entries())
        .filter(|&i| {
            i != entry && directory.list_head(i) != INVALID_BLOCK
        })
        .map(|i| (sq(centroid, directory.centroid(i)), i))
        .collect();
    near.sort_by(|a, b| nan_last(a.0, b.0).then(a.1.cmp(&b.1)));
    near.truncate(NEIGHBOURS);

    near.into_iter().map(|(_, i)| i).collect()
}

/// The half nearer `x`.
fn nearer(
    x: &[f32],
    halves: &[Vec<f32>; 2],
) -> Half {
    if sq(x, &halves[0]) <= sq(x, &halves[1]) {
        Half::A
    } else {
        Half::B
    }
}

/// Where a row of the split list goes (module docs, 3): a neighbour
/// strictly nearer than both halves, else the nearer half.
fn assign(
    x: &[f32],
    halves: &[Vec<f32>; 2],
    neighbours: &[usize],
    directory: &Directory,
) -> Dest {
    let half = nearer(x, halves);
    let own = sq(x, &halves[half.at()]);

    neighbours
        .iter()
        .map(|&e| (sq(x, directory.centroid(e)), e))
        .filter(|(d, _)| *d < own)
        .min_by(|a, b| nan_last(a.0, b.0))
        .map_or(Dest::Half(half), |(_, e)| Dest::Neighbour(e))
}

/// Hands `sink` the rows of neighbour `neighbour` nearer one of
/// `halves` than to its own centroid (module docs, 4): the half, the
/// vector and the record. A record's code bounds its distance to a
/// half from below; only a record whose bound is under its own
/// distance (`rnorm`, exact) is read by `vector` (`None`: dead, left
/// where it is) and measured. A page at a time, the lock given back
/// before the heap is read: nothing but one page's candidates is
/// held.
fn closer_rows(
    index: Index,
    meta: &MetaPage,
    directory: &Directory,
    neighbour: usize,
    halves: &[Vec<f32>; 2],
    vector: &mut impl FnMut((u32, u16)) -> Option<Vec<f32>>,
    sink: &mut impl FnMut(Half, Vec<f32>, ListRecord<'static>),
) {
    let geometry = Walker::new(index).geometry(meta);
    let rotation = cached_rotation(index, meta);
    let kernel = kernel_for_scan();
    let own = directory.centroid(neighbour);
    let scorers: Vec<Scorer> = halves
        .iter()
        .map(|c| {
            let mut scorer = Scorer::build(
                Metric::L2,
                meta.seed,
                kernel,
                &rotation,
                c,
            );
            scorer.prepare(
                neighbour as u32,
                own,
                directory.rotated(neighbour),
            );
            scorer
        })
        .collect();
    walk_pages(
        index,
        directory.chain(neighbour),
        &geometry,
        |page| {
            let mut lo: HashMap<(u32, u16), f32> = HashMap::new();
            for scorer in &scorers {
                let mut buf = CandBuf::unbounded();
                let mut counters = ScanCounters::default();
                blockscan::scan_page(
                    page,
                    &scorer.scoring(true),
                    None,
                    &mut buf,
                    &mut counters,
                );
                for c in buf.into_candidates() {
                    let bound = lo.entry(c.tid).or_insert(c.lo);
                    *bound = bound.min(c.lo);
                }
            }

            (0..page.n)
                .filter(|&i| {
                    let rnorm = page.rnorm(i);
                    // A NaN bound rules nothing out.
                    lo.get(&page.tid(i)).is_some_and(|&b| {
                        b.is_nan() || b < rnorm * rnorm
                    })
                })
                .map(|i| owned(page.record(i)))
                .collect::<Vec<_>>()
        },
        |candidates| {
            for record in candidates {
                check_for_interrupts();
                let Some(x) = vector(record.tid) else {
                    continue;
                };
                let half = nearer(&x, halves);
                if sq(&x, &halves[half.at()]) < sq(&x, own) {
                    sink(half, x, record);
                }
            }
        },
    );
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

/// Page `block` of `chain`, locked; corrupt unless it carries the
/// chain's id.
fn read_chain_page(
    index: Index,
    chain: ChainRef,
    block: pg_sys::BlockNumber,
    lock: Lock,
) -> PageBuf {
    let page = index.read(block, lock);
    if pages::chain_id_of(page.contents()) != Some(chain.id) {
        drop(page);
        corrupt!(
            index,
            "pg_cubelet: corrupt list page at block {block} — \
             not of chain {}",
            chain.id
        );
    }

    page
}

/// Walks chain `chain` a page at a time: `under_lock` sees the page
/// share-locked, `after` gets what it returned once the lock is given
/// back, so it may read the heap and write pages. The pages must
/// carry the chain's id.
fn walk_pages<T>(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    mut under_lock: impl FnMut(&ListPage<'_>) -> T,
    mut after: impl FnMut(T),
) {
    let mut hops = Walker::new(index).hops(Chain::List);
    let mut block = chain.head;
    while block != INVALID_BLOCK {
        hops.step();
        let page = read_chain_page(index, chain, block, Lock::Share);
        let (taken, next) = {
            let list_page = parse(index, &page, block, geometry);
            (under_lock(&list_page), list_page.next_block)
        };
        drop(page);
        after(taken);
        crate::pg::vacuum_delay();
        block = next;
    }
}

/// [`walk_pages`] handing each page's records to `each`.
fn walk_records(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    mut each: impl FnMut(&[ListRecord<'static>]),
) {
    walk_pages(
        index,
        chain,
        geometry,
        |page| (0..page.n).map(|i| owned(page.record(i))).collect(),
        |records: Vec<_>| each(&records),
    );
}

/// A new chain written forward. Records gather in memory a page at
/// a time; a page is taken at once (`Index::allocate`) and written
/// with the chain's id and no record, then let go, so no lock is
/// held between records (a heap read, another list's page, a cost
/// delay in between). It is written again whole, linked to its
/// successor, when that is taken (or at [`finish`](Self::finish)).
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

/// What a [`ChainWriter`] wrote.
struct Written {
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

    fn rows(&self) -> usize {
        self.rows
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
    /// `next`.
    fn flush(
        &mut self,
        block: pg_sys::BlockNumber,
        next: pg_sys::BlockNumber,
    ) {
        let fresh = ListBody::with_capacity(
            &self.geometry,
            self.geometry.capacity,
        );
        let body = std::mem::replace(&mut self.body, fresh)
            .finish(next, self.id);
        self.on_page = 0;
        let mut page = self.index.read(block, Lock::Exclusive);
        buffer::write(
            self.index,
            [(&mut page, Image::Full)],
            |[i]| i.write_body(&body),
        );
    }

    fn finish(mut self) -> Written {
        let Some(taken) = self.pages else {
            return Written {
                head: INVALID_BLOCK,
                rows: 0,
            };
        };
        self.flush(taken.current, INVALID_BLOCK);

        Written {
            head: taken.head,
            rows: self.rows,
        }
    }
}

/// The flags of the head of `chain`, its id checked.
fn head_flags(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    lock: Lock,
) -> (PageBuf, PageFlags) {
    let head = read_chain_page(index, chain, chain.head, lock);
    let flags = parse(index, &head, chain.head, geometry).flags();

    (head, flags)
}

/// Sets the head of `chain`'s flags to `flags` (its lock exclusive).
fn write_flags(
    index: Index,
    head: &mut PageBuf,
    flags: PageFlags,
) {
    buffer::write(index, [(head, Image::Delta)], |[image]| {
        pages::set_flags_in_place(image.contents_mut(), flags)
    });
}

/// Marks the head of `chain` touched (`pages::PageFlags`): a split
/// copies rows from or to the list, so the copy cleanup reads it.
fn mark_touched(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
) {
    let (mut head, had) =
        head_flags(index, chain, geometry, Lock::Exclusive);
    if !had.touched() {
        write_flags(index, &mut head, had.with_touched(true));
    }
}

/// Whether the head of `chain` is marked touched.
fn is_touched(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
) -> bool {
    head_flags(index, chain, geometry, Lock::Share).1.touched()
}

/// Clears the head of `chain`'s touched mark: its copies are gone.
fn clear_touched(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
) {
    let (mut head, had) =
        head_flags(index, chain, geometry, Lock::Exclusive);
    if had.touched() {
        write_flags(index, &mut head, had.with_touched(false));
    }
}

/// Records on the head of `chain` the `rows` its list had when a
/// split of it came to nothing (`pages` module docs).
fn set_tried(
    index: Index,
    chain: ChainRef,
    rows: usize,
) {
    let mut head =
        read_chain_page(index, chain, chain.head, Lock::Exclusive);
    let rows = u32::try_from(rows).unwrap_or(u32::MAX).max(1);
    buffer::write(index, [(&mut head, Image::Delta)], |[image]| {
        pages::set_tried_in_place(image.contents_mut(), rows)
    });
}

/// Walks the chain to its tail, locked exclusively as an insert does,
/// and sets (`seal`) or clears the seal there.
fn set_seal(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    seal: bool,
) {
    let mut hops = Walker::new(index).hops(Chain::List);
    let mut block = chain.head;
    loop {
        hops.step();
        let mut tail =
            read_chain_page(index, chain, block, Lock::Exclusive);
        let (next, had) = {
            let page = parse(index, &tail, block, geometry);
            (page.next_block, page.flags())
        };
        if next != INVALID_BLOCK {
            block = next;
            continue;
        }
        let flags = had.with_sealed(seal);
        if flags != had {
            buffer::write(
                index,
                [(&mut tail, Image::Delta)],
                |[image]| {
                    pages::set_flags_in_place(
                        image.contents_mut(),
                        flags,
                    )
                },
            );
        }

        return;
    }
}

/// Clears an entry's seal: a list left unsplit.
fn unseal_entry(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    set_seal(index, directory.chain(entry), &geometry, false);
}

fn parse<'a>(
    index: Index,
    page: &'a PageBuf,
    block: pg_sys::BlockNumber,
    geometry: &Geometry,
) -> ListPage<'a> {
    match ListPage::parse_with(page.contents(), geometry) {
        Ok(list_page) => list_page,
        Err(problem) => corrupt!(
            index,
            "pg_cubelet: corrupt list page at block {block} — \
             {problem}"
        ),
    }
}

/// A directory page's block and entry count, in chain order.
struct DirBlock {
    block: pg_sys::BlockNumber,
    n_entries: usize,
}

/// The directory's pages.
fn dir_blocks(
    index: Index,
    meta: &MetaPage,
) -> Vec<DirBlock> {
    let mut out = Vec::new();
    let mut hops = Walker::new(index).hops(Chain::Directory);
    let mut block = meta.centroid_dir_start;
    while block != INVALID_BLOCK {
        hops.step();
        let page = index.read(block, Lock::Share);
        let (next, n_entries) = match pages::DirPage::parse(
            page.contents(),
            meta.dim as usize,
        ) {
            Ok(dir) => (dir.next_block, dir.n_entries),
            Err(problem) => {
                drop(page);
                corrupt!(
                    index,
                    "pg_cubelet: corrupt directory page at block \
                     {block} — {problem}"
                )
            }
        };
        out.push(DirBlock { block, n_entries });
        block = next;
    }

    out
}

/// A half's new list, for [`publish`].
struct NewList<'a> {
    centroid: &'a [f32],
    head: pg_sys::BlockNumber,
    id: u32,
}

/// Step 5 (module docs): entry `entry` becomes `halves[0]`, a new
/// last entry `halves[1]`, and the metapage counts them, in one WAL
/// record. Returns the new entry. The locks: a fresh directory page
/// (if the last is full) that nothing names, then the metapage, then
/// the directory pages in chain order; a scan takes the metapage and
/// a directory page one at a time.
fn publish(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    halves: [NewList<'_>; 2],
) -> usize {
    let dim = meta.dim as usize;
    let per_page = pages::dir_entries_per_page(dim);
    let blocks = dir_blocks(index, meta);
    let (mut seen, mut home) = (0, None);
    for (p, dir) in blocks.iter().enumerate() {
        if home.is_none() && entry < seen + dir.n_entries {
            home = Some((p, entry - seen));
        }
        seen += dir.n_entries;
    }
    let (Some((home_page, slot)), Some(last)) = (home, blocks.last())
    else {
        corrupt!(
            index,
            "pg_cubelet: corrupt centroid directory — no entry \
             {entry}"
        )
    };
    let new_entry = seen;
    let first_new = halves[0].id;
    let [kept, added] =
        halves.map(|h| pages::dir_entry(h.centroid, h.head, h.id));
    let on_last = home_page + 1 == blocks.len();
    let room = last.n_entries < per_page;
    // The last page must end where its entries do: `grow` moves its
    // `pd_lower` by one entry, and the record copies it back by it.
    let last_lower = pages::CONTENTS_OFFSET
        + pages::dir_used_bytes(last.n_entries, dim);
    let stamp = |contents: &mut [u8]| {
        metapage::edit_on_page(contents, |fields| {
            fields.publish(
                new_entry,
                first_new,
                crate::pg::next_full_xid(),
            )
        })
        .and_then(|published| published)
    };
    let check_last = |image: &buffer::PageImage| {
        if image.lower() == last_lower {
            Ok(())
        } else {
            Err(format!(
                "directory page {} ends at {}, its {} entries at \
                 {last_lower}",
                last.block,
                image.lower(),
                last.n_entries
            ))
        }
    };
    let grow = |image: &mut buffer::PageImage| {
        image.set_lower(last_lower + added.len());
        let body = image.contents_mut();
        pages::put_dir_entry(body, last.n_entries, &added);
        pages::set_dir_count(body, last.n_entries + 1);
    };

    let fresh_body = pages::dir_page_body(
        INVALID_BLOCK,
        std::slice::from_ref(&added),
    );
    // A directory page is never a reused one (`Index::allocate`).
    let mut fresh = (!room).then(|| index.extend());
    let fresh_block =
        fresh.as_ref().map_or(INVALID_BLOCK, |p| p.block());
    let mut meta_page = index.read(0, Lock::Exclusive);
    let mut home = (!on_last).then(|| {
        index.read(blocks[home_page].block, Lock::Exclusive)
    });
    let mut last_page = index.read(last.block, Lock::Exclusive);
    let done: Result<(), String> =
        match (home.as_mut(), fresh.as_mut()) {
            (None, None) => buffer::try_write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut last_page, Image::Delta),
                ],
                |[m, l]| {
                    check_last(l)?;
                    stamp(m.contents_mut())?;
                    grow(l);
                    pages::put_dir_entry(
                        l.contents_mut(),
                        slot,
                        &kept,
                    );
                    Ok(())
                },
            ),
            (Some(h), None) => buffer::try_write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (h, Image::Delta),
                    (&mut last_page, Image::Delta),
                ],
                |[m, h, l]| {
                    check_last(l)?;
                    stamp(m.contents_mut())?;
                    pages::put_dir_entry(
                        h.contents_mut(),
                        slot,
                        &kept,
                    );
                    grow(l);
                    Ok(())
                },
            ),
            (None, Some(f)) => buffer::try_write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut last_page, Image::Delta),
                    (f, Image::Full),
                ],
                |[m, l, f]| {
                    stamp(m.contents_mut())?;
                    let body = l.contents_mut();
                    pages::put_dir_entry(body, slot, &kept);
                    pages::set_dir_next(body, fresh_block);
                    f.write_body(&fresh_body);
                    Ok(())
                },
            ),
            (Some(h), Some(f)) => buffer::try_write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (h, Image::Delta),
                    (&mut last_page, Image::Delta),
                    (f, Image::Full),
                ],
                |[m, h, l, f]| {
                    stamp(m.contents_mut())?;
                    pages::put_dir_entry(
                        h.contents_mut(),
                        slot,
                        &kept,
                    );
                    pages::set_dir_next(
                        l.contents_mut(),
                        fresh_block,
                    );
                    f.write_body(&fresh_body);
                    Ok(())
                },
            ),
        };
    if let Err(problem) = done {
        drop((meta_page, home, last_page, fresh));
        corrupt!(index, "pg_cubelet: corrupt index — {problem}");
    }

    new_entry
}

/// Sets or clears the metapage's split flag, one record.
fn set_running(
    index: Index,
    running: bool,
) {
    edit_meta(index, |fields| fields.set_split_running(running));
}

fn edit_meta(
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
fn edit_meta_result<T>(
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

/// Bytes of a [`dedupe`] copy record: TID (block, offset) and entry
/// big-endian, so they sort by TID then entry, then `rnorm`.
const COPY_BYTES: usize = 4 + 2 + 4 + 4;
/// Bytes of a [`dedupe`] drop record: entry and TID big-endian, so
/// they sort by entry, then whether one copy stays in that list.
const DROP_BYTES: usize = 4 + 4 + 2 + 1;

/// Drops the second copies splits left (module docs): of every row
/// two lists hold, the copy farther from its list's centroid, and of
/// one a list holds twice, all but one. Every copy is in a list
/// `copies` covers or one marked touched: those alone are read,
/// once, into a sort by TID (on disk past `maintenance_work_mem`);
/// a merge pass picks the drops, which a second sort hands out a
/// list at a time. The sweep counter moves first, for standby scans
/// of an older directory (`scan::directory::check_sweeps`). Returns
/// the copies dropped.
fn dedupe(
    index: Index,
    meta: &MetaPage,
    copies: Copies,
) -> u64 {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let memory = crate::pg::maintenance_work_mem_bytes() as u64;
    let scope: Vec<usize> = (0..directory.n_entries())
        .filter(|&e| {
            directory.list_head(e) != INVALID_BLOCK
                && (copies.covers(directory.chain_id(e))
                    || is_touched(
                        index,
                        directory.chain(e),
                        &geometry,
                    ))
        })
        .collect();

    let mut sorted = Bytes::new(COPY_BYTES, memory);
    let mut record = [0u8; COPY_BYTES];
    for &e in &scope {
        walker.chain_pages(
            directory.chain(e),
            &geometry,
            |_, page| {
                for i in 0..page.n {
                    let (block, offset) = page.tid(i);
                    record[..4].copy_from_slice(&block.to_be_bytes());
                    record[4..6]
                        .copy_from_slice(&offset.to_be_bytes());
                    record[6..10]
                        .copy_from_slice(&(e as u32).to_be_bytes());
                    record[10..].copy_from_slice(
                        &page.rnorm(i).to_le_bytes(),
                    );
                    sorted.put(&record);
                }
            },
        );
        crate::pg::vacuum_delay();
    }
    sorted.finish();

    // One TID's copies at a time: keep the nearest, drop the rest.
    let mut drops = Bytes::new(DROP_BYTES, memory);
    let mut group: Vec<(u32, f32)> = Vec::new();
    let mut tid = None;
    let mut flush = |tid: (u32, u16), group: &mut Vec<(u32, f32)>| {
        if group.len() > 1 {
            let keep = group
                .iter()
                .min_by(|a, b| nan_last(a.1, b.1).then(a.0.cmp(&b.0)))
                .map(|&(e, _)| e)
                .expect("a group of copies"); // internal
            let mut entries: Vec<u32> =
                group.iter().map(|&(e, _)| e).collect();
            entries.sort_unstable();
            entries.dedup();
            for e in entries {
                let mut drop = [0u8; DROP_BYTES];
                drop[..4].copy_from_slice(&e.to_be_bytes());
                drop[4..8].copy_from_slice(&tid.0.to_be_bytes());
                drop[8..10].copy_from_slice(&tid.1.to_be_bytes());
                // In the kept list one copy stays.
                drop[10] = u8::from(e == keep);
                let n = group.iter().filter(|g| g.0 == e).count();
                if e != keep || n > 1 {
                    drops.put(&drop);
                }
            }
        }
        group.clear();
    };
    while let Some(bytes) = sorted.next() {
        let at = (
            u32::from_be_bytes(bytes[..4].try_into().unwrap()),
            u16::from_be_bytes(bytes[4..6].try_into().unwrap()),
        );
        let entry =
            u32::from_be_bytes(bytes[6..10].try_into().unwrap());
        let rnorm =
            f32::from_le_bytes(bytes[10..].try_into().unwrap());
        if tid != Some(at) {
            if let Some(tid) = tid {
                flush(tid, &mut group);
            }
            tid = Some(at);
        }
        group.push((entry, rnorm));
    }
    if let Some(tid) = tid {
        flush(tid, &mut group);
    }
    drop(sorted);
    drops.finish();

    edit_meta(index, |fields| fields.begin_sweep());
    let mut stats = SweepStats { live: 0, dead: 0 };
    // One list's drops at a time: what it drops whole, and what it
    // keeps one copy of.
    let mut list: Option<u32> = None;
    let (mut all, mut once) = (HashSet::new(), HashSet::new());
    let mut sweep =
        |e: u32,
         all: &mut HashSet<(u32, u16)>,
         once: &mut HashSet<(u32, u16)>| {
            let mut seen = HashSet::new();
            sweep_chain(
                &walker,
                directory.list_head(e as usize),
                &geometry,
                &mut |tid| {
                    let tid =
                        pgrx::itemptr::item_pointer_get_both(tid);

                    all.contains(&tid)
                        || once.contains(&tid) && !seen.insert(tid)
                },
                &mut stats,
            );
            all.clear();
            once.clear();
        };
    while let Some(bytes) = drops.next() {
        let e = u32::from_be_bytes(bytes[..4].try_into().unwrap());
        let tid = (
            u32::from_be_bytes(bytes[4..8].try_into().unwrap()),
            u16::from_be_bytes(bytes[8..10].try_into().unwrap()),
        );
        if list != Some(e) {
            if let Some(previous) = list {
                sweep(previous, &mut all, &mut once);
            }
            list = Some(e);
        }
        if bytes[10] == 1 {
            once.insert(tid);
        } else {
            all.insert(tid);
        }
    }
    if let Some(previous) = list {
        sweep(previous, &mut all, &mut once);
    }
    for &e in &scope {
        clear_touched(index, directory.chain(e), &geometry);
    }

    stats.dead
}

/// Writes free and records in the free space map every page no chain
/// the directory names owns (module docs, "Page reuse"). Returns the
/// pages freed.
fn recycle(
    index: Index,
    meta: &MetaPage,
) -> u32 {
    let directory = cached_directory(index, meta);
    let live: HashSet<u32> = (0..directory.n_entries())
        .map(|i| directory.chain_id(i))
        .collect();
    let mut fixed: HashSet<pg_sys::BlockNumber> =
        dir_blocks(index, meta)
            .into_iter()
            .map(|d| d.block)
            .collect();
    fixed.insert(0);
    if meta.stats_start != INVALID_BLOCK {
        fixed.insert(meta.stats_start);
    }
    let free_body = pages::free_page_body();
    let reusable = |page: &PageBuf| {
        page.is_new()
            || pages::is_free(page.used_contents())
            || pages::chain_id_of(page.contents())
                .is_some_and(|id| !live.contains(&id))
    };
    let mut freed = 0;
    for block in 1..index.n_blocks() {
        if fixed.contains(&block) {
            continue;
        }
        check_for_interrupts();
        crate::pg::vacuum_delay();
        if !reusable(&index.read(block, Lock::Share)) {
            continue;
        }
        let mut page = index.read(block, Lock::Exclusive);
        // Again under the exclusive lock: an insert may have taken
        // a free page from the free space map since.
        if !reusable(&page) {
            continue;
        }
        if page.is_new() || !pages::is_free(page.used_contents()) {
            buffer::write(
                index,
                [(&mut page, Image::Full)],
                |[image]| image.write_body(&free_body),
            );
            freed += 1;
        }
        drop(page);
        index.record_free_page(block);
    }
    index.vacuum_free_space_map();

    freed
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the entry whose split raises, once step 3 sent its
    /// rows (the seal, touched marks, pages and appends all made).
    pub(crate) static TEST_FAIL_SPLIT: Cell<Option<usize>> =
        const { Cell::new(None) };
}

/// TEST-ONLY: seals or unseals entry `entry`'s list.
#[cfg(feature = "pg_test")]
pub(crate) fn test_seal(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    seal: bool,
) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    set_seal(index, directory.chain(entry), &geometry, seal);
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

/// TEST-ONLY: appends a record of `x` at heap TID `ctid` (`(b,o)`) to
/// entry `entry`'s list, as a split's copy before its publish.
#[cfg(feature = "pg_test")]
pub(crate) fn test_copy_into(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    ctid: &str,
    x: &[f32],
) {
    let (block, offset) = ctid
        .trim_matches(|c| c == '(' || c == ')')
        .split_once(',')
        .expect("a ctid");
    let directory = cached_directory(index, meta);
    let rotation = cached_rotation(index, meta);
    let template = ListRecord {
        code: Cow::Owned(Vec::new()),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
        tid: (block.parse().unwrap(), offset.parse().unwrap()),
        fval: 0,
        fnull: false,
    };
    let record =
        encoded(&rotation, x, directory.centroid(entry), &template);
    let appended = append_to_chain(
        index,
        directory.chain(entry),
        meta.format,
        meta.code_bytes(),
        meta.has_filter(),
        &record,
    );
    assert!(appended.is_ok(), "the list took the copy");
}

/// TEST-ONLY: entry `entry`'s head: whether it is marked touched,
/// and its `tried`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_head(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) -> (bool, u32) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    let chain = directory.chain(entry);
    let head = read_chain_page(index, chain, chain.head, Lock::Share);
    let page = parse(index, &head, chain.head, &geometry);

    (page.flags().touched(), page.tried)
}

/// TEST-ONLY: marks entry `entry`'s head touched and sets its
/// `tried`.
#[cfg(feature = "pg_test")]
pub(crate) fn test_mark_head(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    tried: usize,
) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    let chain = directory.chain(entry);
    mark_touched(index, chain, &geometry);
    set_tried(index, chain, tried);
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
    let geometry = Walker::new(index).geometry(meta);
    let id = edit_meta_result(index, |f| f.reserve_chain_ids(1));
    let mut writer = ChainWriter::new(index, &geometry, id);
    let mut template = None;
    walk_records(index, directory.chain(0), &geometry, |records| {
        template.get_or_insert_with(|| {
            owned(ListRecord {
                code: records[0].code.clone(),
                ..records[0]
            })
        });
    });
    let template = template.expect("a record in list 0");
    for _ in 0..n {
        writer.push(&template);
    }
    let written = writer.finish();
    assert_eq!(written.rows, n);
    let mut pages = Vec::new();
    let chain = ChainRef {
        head: written.head,
        id,
        generation: meta.generation,
    };
    walk_records(index, chain, &geometry, |r| pages.push(r.len()));

    pages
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
    let per_page = pages::dir_entries_per_page(dim);
    let block = dir_blocks(index, meta)[entry / per_page].block;
    let at = pages::DIR_HEADER_SIZE
        + (entry % per_page) * pages::dir_entry_size(dim)
        + dim * 4
        + 4;
    let mut page = index.read(block, Lock::Exclusive);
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
    /// the outliers peeled off, whatever row seeds the first run.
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

    fn pending(
        sealed: bool,
        rows: usize,
        entry: usize,
    ) -> Pending {
        Pending {
            sealed,
            rows,
            entry,
            tried: 0,
        }
    }

    #[test]
    fn pending_lists_go_sealed_first_then_largest() {
        let mut queue = vec![
            pending(false, 900, 1),
            pending(true, 10, 2),
            pending(false, 1_000, 3),
        ];
        queue.sort_unstable();
        let order: Vec<usize> = std::iter::from_fn(|| queue.pop())
            .map(|p| p.entry)
            .collect();
        assert_eq!(order, [2, 3, 1]);
    }

    /// A half goes back on the queue only past the bound and below
    /// `SHRINK` of its list: a split that made no progress is not
    /// repeated.
    #[test]
    fn only_a_half_that_shrank_past_the_bound_is_split_again() {
        let halves = [pending(false, 890, 1), pending(false, 110, 2)];
        let again: Vec<usize> = requeue(halves, 1_000, 100.0)
            .iter()
            .map(|p| p.entry)
            .collect();
        assert_eq!(again, [1, 2]);
        // 900 of 1,000 is not below 0.9 of it.
        let halves = [pending(false, 900, 1), pending(false, 100, 2)];
        assert!(requeue(halves, 1_000, 100.0).is_empty());
        // At the bound: not past it.
        let halves = [pending(false, 500, 1), pending(false, 500, 2)];
        assert!(requeue(halves, 1_000, 500.0).is_empty());
    }

    /// A list whose split came to nothing waits until it has grown a
    /// quarter; a sealed one is due whatever its last try.
    #[test]
    fn a_list_tried_without_result_waits_to_grow() {
        let tried = |rows, tried| Pending {
            tried,
            ..pending(false, rows, 7)
        };
        assert!(tried(1_000, 0).grown());
        assert!(!tried(1_000, 1_000).grown());
        assert!(!tried(1_249, 1_000).grown());
        assert!(tried(1_250, 1_000).grown());

        let mut outcome = Outcome::default();
        let mut left = HashSet::new();
        let lists = [
            tried(1_000, 1_000),
            Pending {
                sealed: true,
                entry: 6,
                ..tried(1_000, 1_000)
            },
            pending(false, 1_000, 8),
            pending(false, 10, 9),
        ];
        let due = due(&lists, 100.0, &mut left, &mut outcome);
        assert_eq!(due.len(), 2, "{due:?}");
        assert!(due[0].entry == 6 && due[1].entry == 8);
        assert_eq!(outcome.unsplit.waiting, 1);
        assert!(left.contains(&7));
    }

    /// Any field set makes an outcome worth a log line.
    #[test]
    fn an_outcome_is_empty_only_with_nothing_in_it() {
        assert!(Outcome::default().is_empty());
        let each: [fn(&mut Outcome); 7] = [
            |o| o.splits = 1,
            |o| o.dead = 1,
            |o| o.deduped = 1,
            |o| o.no_reassign = 1,
            |o| o.unsplit.waiting = 1,
            |o| o.unsplit.few_lists = 1,
            |o| o.repaired = true,
        ];
        for set in each {
            let mut outcome = Outcome::default();
            set(&mut outcome);
            assert!(!outcome.is_empty(), "{outcome:?}");
        }
    }
}
