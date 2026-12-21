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
//!    a neighbour is appended to its chain now. A pruned row is dead
//!    and dropped. No buffer lock is held between rows
//!    ([`ChainWriter`]): the VACUUM stays cancellable.
//! 4. A neighbour's row closer to `c1` or `c2` than to its own
//!    centroid is copied to that half: its code bounds that distance
//!    (the scan's pruning bound, `blockscan`), and only a row the
//!    bound does not rule out is read from the heap and measured.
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
//! ones. Scans drop a second copy by TID meanwhile (`scan::ivf`,
//! `scan::exact`). A scan keeps the directory it read
//! (`metapage::read` reloads one of another generation). On a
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
//! cleared after the last publish. An error or a crash between leaves
//! at most a sealed list (split first, or unsealed), pages of a chain
//! never published (its ids were taken: reused as retired ones) and
//! rows in two lists. The next VACUUM stamps what it left, and the
//! one past that stamp drops every second copy. Each split runs in a
//! subtransaction of its own, and `amvacuumcleanup` runs the whole in
//! one: an error is a WARNING naming its SQLSTATE, the failed list is
//! unsealed and stamped, and the rest go on, the VACUUM too.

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
    metapage::{self, INVALID_BLOCK, MetaPage, SplitFields},
    metric::{Metric, exact_key},
    options::MAX_N_LISTS,
    pages::{self, Geometry, ListBody, ListPage, ListRecord},
    rabitq,
    rng::{SplitMix64, domain},
    rotation::Rotation,
    scan::{cached_directory, cached_rotation},
    scorer::Scorer,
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
/// A half is split again in the same VACUUM only below this share of
/// the list it came from.
const SHRINK: f64 = 0.9;
/// Surveys of the lists one VACUUM splits by: a split's rows for a
/// neighbour can grow it past the bound, which the next finds.
const ROUNDS: usize = 3;
/// The fewest TIDs a [`dedupe`] pass holds, whatever
/// `maintenance_work_mem` says.
const MIN_DEDUPE_ENTRIES: usize = 4_096;
/// Bytes a [`dedupe`] pass spends on a TID: its map entry.
const DEDUPE_ENTRY_BYTES: usize = 48;

/// What one VACUUM's [`maintain`] did, for its log line.
#[derive(Debug, Default)]
pub(crate) struct Outcome {
    pub(crate) splits: u32,
    /// Rows a split list sent to a neighbour, and rows of neighbours
    /// copied into a split's halves.
    pub(crate) moved: u64,
    /// Rows of a split list whose heap tuple was gone: dropped.
    pub(crate) dead: u64,
    /// Second copies dropped, once past the stamp.
    pub(crate) deduped: u64,
    /// Pages written free for reuse.
    pub(crate) freed: u32,
    /// Lists past the bound left unsplit: too few live rows, ...
    pub(crate) too_few: u32,
    /// ... rows 2-means cannot part (all alike), ...
    pub(crate) unparted: u32,
    /// ... a half left empty once rows went to neighbours, ...
    pub(crate) empty_half: u32,
    /// ... an index of fewer than [`MIN_LISTS`] lists, ...
    pub(crate) few_lists: u32,
    /// ... or at `MAX_N_LISTS`.
    pub(crate) full: u32,
    /// An interrupted or abandoned split was stamped for repair.
    pub(crate) repaired: bool,
    /// Splits an error stopped, with the entry and the error: the
    /// others went on.
    pub(crate) failed: Vec<(usize, crate::guard::Caught)>,
}

impl Outcome {
    /// Nothing done and nothing wrong: no log line.
    pub(crate) fn is_empty(&self) -> bool {
        self.splits == 0
            && self.moved == 0
            && self.dead == 0
            && self.deduped == 0
            && self.freed == 0
            && self.too_few + self.unparted + self.empty_half == 0
            && self.few_lists + self.full == 0
            && !self.repaired
            && self.failed.is_empty()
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
    if let Some(stamp) = state.recycle
        && removable(stamp.get())
    {
        if let Some(from) = state.pending_from {
            outcome.deduped = dedupe(index, &meta, from);
        }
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
    let due =
        |lists: &[Pending], left: &HashSet<usize>| -> Vec<Pending> {
            lists
                .iter()
                .filter(|l| {
                    (l.sealed || l.rows as f64 > bound)
                        && !left.contains(&l.entry)
                })
                .copied()
                .collect()
        };
    let mut queue = due(&lists, &HashSet::new());
    if queue.is_empty() {
        if state.interrupted {
            set_running(index, false);
        }

        return;
    }

    set_running(index, true);
    // Lists this VACUUM leaves unsplit: not tried again.
    let mut left = HashSet::new();
    for round in 0..ROUNDS {
        if round > 0 {
            // A split's rows for a neighbour may have grown it past
            // the bound.
            let meta = metapage::read(index);
            queue = due(&survey(index, &meta), &left);
        }
        // Sealed first, then largest: `pop` takes the greatest.
        queue.sort_unstable();
        while let Some(pending) = queue.pop() {
            check_for_interrupts();
            let entry = pending.entry;
            let meta = metapage::read(index);
            let full = metapage::read_split_state(index).n_lists
                >= MAX_N_LISTS;
            if full || lists.len() < MIN_LISTS {
                if full && outcome.full == 0 {
                    warning!(
                        "pg_cubelet: index \"{}\" has the most \
                         lists an index holds ({MAX_N_LISTS}): its \
                         lists past the split bound stay unsplit",
                        index.name()
                    );
                }
                if full {
                    outcome.full += 1;
                } else {
                    outcome.few_lists += 1;
                }
                left.insert(entry);
                unseal_entry(index, &meta, entry);
                continue;
            }
            // Its own subtransaction: an error in one list (a heap
            // row it cannot read) leaves the others to split.
            let tried = crate::guard::isolated_unless(
                std::panic::AssertUnwindSafe(|| {
                    split(index, heap, entry)
                }),
                |caught| caught.ends_the_call(),
            );
            let (end, tally) = match tried {
                Ok(done) => done,
                Err(caught) => {
                    left.insert(entry);
                    outcome.failed.push((entry, caught));
                    outcome.repaired = true;
                    // Its seal, pages and appends wait for repair.
                    let _ = crate::guard::isolated_unless(
                        std::panic::AssertUnwindSafe(|| {
                            let stamp = crate::pg::next_full_xid();
                            edit_meta(index, |f| f.repair(stamp));
                            unseal_entry(index, &meta, entry);
                        }),
                        |caught| caught.ends_the_call(),
                    );
                    continue;
                }
            };
            outcome.moved += tally.moved;
            match end {
                Ended::Split(halves) => {
                    outcome.splits += 1;
                    outcome.dead += tally.dead;
                    // Again only if it shrank: a split that made no
                    // progress is not repeated.
                    let shrank = |h: &Pending| {
                        (h.rows as f64) < SHRINK * pending.rows as f64
                    };
                    queue.extend(halves.into_iter().filter(|h| {
                        h.rows as f64 > bound && shrank(h)
                    }));
                    queue.sort_unstable();
                    continue;
                }
                Ended::TooFew => outcome.too_few += 1,
                Ended::Unparted => outcome.unparted += 1,
                Ended::EmptyHalf => {
                    outcome.empty_half += 1;
                    outcome.repaired = true;
                }
            }
            left.insert(entry);
        }
    }
    set_running(index, false);
}

/// A list waiting for [`maintain`], or one [`survey`] found. Ordered
/// sealed first, then by rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    /// Its tail is sealed: a split did not finish.
    sealed: bool,
    rows: usize,
    entry: usize,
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
            let (mut rows, mut sealed) = (0, false);
            walker.chain_pages(
                directory.chain(entry),
                &geometry,
                |_, page| {
                    rows += page.n;
                    sealed = page.next_block == INVALID_BLOCK
                        && page.sealed();
                },
            );
            crate::pg::vacuum_delay();

            Pending {
                sealed,
                rows,
                entry,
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

/// A list near a split one.
struct Neighbour {
    entry: usize,
}

/// Where a split sends a row of its list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dest {
    Half(Half),
    /// Position in the neighbour list.
    Neighbour(usize),
}

/// How a [`split`] ended, but in an error.
enum Ended {
    /// Published: the halves, as [`Pending`] lists.
    Split([Pending; 2]),
    /// Unsealed, untouched: too few live rows ...
    TooFew,
    /// ... or rows 2-means cannot part.
    Unparted,
    /// Unsealed once rows went to neighbours and a half was left
    /// empty: stamped for repair (those rows are in two lists).
    EmptyHalf,
}

/// The rows a [`split`] moved, and the dead ones it dropped (only
/// if it published).
#[derive(Default)]
struct Tally {
    moved: u64,
    dead: u64,
}

/// Splits entry `entry`'s list (module docs). No buffer lock is held
/// across a heap read or a page of another list: a VACUUM stays
/// cancellable throughout.
fn split(
    index: Index,
    heap: Heap,
    entry: usize,
) -> (Ended, Tally) {
    #[cfg(feature = "pg_test")]
    if TEST_FAIL_SPLIT.get() == Some(entry) {
        // internal: a test's failure point.
        error!("pg_cubelet: a test failed the split of list {entry}");
    }
    let mut tally = Tally::default();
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
        crate::pg::maintenance_work_mem_bytes() / DEDUPE_ENTRY_BYTES;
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
        set_seal(index, chain, &geometry, false);

        return (Ended::TooFew, tally);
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
        set_seal(index, chain, &geometry, false);

        return (Ended::Unparted, tally);
    };
    let neighbours: Vec<Neighbour> =
        nearest_entries(&directory, directory.centroid(entry), entry)
            .into_iter()
            .map(|entry| Neighbour { entry })
            .collect();
    // Before a row moves to or from one: the copy cleanup reads the
    // lists so marked.
    for neighbour in &neighbours {
        mark_touched(
            index,
            directory.chain(neighbour.entry),
            &geometry,
        );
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
            let half =
                match assign(&x, &halves, &neighbours, &directory) {
                    Dest::Half(half) => half,
                    Dest::Neighbour(n) => {
                        let neighbour = neighbours[n].entry;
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

    // 4.
    let mut held = held.unwrap_or_default();
    let movers = if held.is_empty() {
        &[][..]
    } else {
        &neighbours[..]
    };
    for neighbour in movers.iter().map(|n| n.entry) {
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
                if !held.insert(record.tid) {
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
        // A row `l` sent to a neighbour is in both now.
        set_seal(index, chain, &geometry, false);
        edit_meta(index, |fields| {
            fields.repair(crate::pg::next_full_xid())
        });

        return (Ended::EmptyHalf, tally);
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
    let halves = [
        Pending {
            sealed: false,
            rows: a.rows,
            entry,
        },
        Pending {
            sealed: false,
            rows: b.rows,
            entry: new_entry,
        },
    ];

    (Ended::Split(halves), tally)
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

/// Two centroids of `rows` by Lloyd's algorithm from a k-means++
/// seeding (Arthur & Vassilvitskii, SODA 2007), renormalized for
/// cosine as the build's (`kmeans`); `None` if one is left without
/// rows. `tick` runs once a pass (a cancel check).
fn two_means(
    rows: &[Vec<f32>],
    metric: Metric,
    mut rng: SplitMix64,
    tick: &mut impl FnMut(),
) -> Option<[Vec<f32>; 2]> {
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

    for _ in 0..ITERATIONS {
        tick();
        let dim = c1.len();
        let (mut s1, mut s2) = (vec![0f64; dim], vec![0f64; dim]);
        let (mut n1, mut n2) = (0usize, 0usize);
        for row in rows {
            let (sum, n) = if sq(row, &c1) <= sq(row, &c2) {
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

    Some([c1, c2])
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
    neighbours: &[Neighbour],
    directory: &Directory,
) -> Dest {
    let half = nearer(x, halves);
    let own = sq(x, &halves[half.at()]);

    neighbours
        .iter()
        .enumerate()
        .map(|(n, e)| (sq(x, directory.centroid(e.entry)), n))
        .filter(|(d, _)| *d < own)
        .min_by(|a, b| nan_last(a.0, b.0))
        .map_or(Dest::Half(half), |(_, n)| Dest::Neighbour(n))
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
        let page = index.read(block, Lock::Share);
        if pages::chain_id_of(page.contents()) != Some(chain.id) {
            drop(page);
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 not of chain {}",
                chain.id
            );
        }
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
    head: pg_sys::BlockNumber,
    /// The page the gathered records go to, once taken.
    current: Option<pg_sys::BlockNumber>,
    body: ListBody,
    on_page: usize,
    rows: usize,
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
            head: INVALID_BLOCK,
            current: None,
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
        match self.current {
            None => {
                let block = self.claim();
                self.head = block;
                self.current = Some(block);
            }
            Some(_) if self.on_page == self.geometry.capacity => {
                let next = self.claim();
                self.flush(next);
                self.current = Some(next);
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

    /// Writes the gathered records over the current page, linked to
    /// `next`.
    fn flush(
        &mut self,
        next: pg_sys::BlockNumber,
    ) {
        let fresh = ListBody::with_capacity(
            &self.geometry,
            self.geometry.capacity,
        );
        let body = std::mem::replace(&mut self.body, fresh)
            .finish(next, self.id);
        self.on_page = 0;
        if let Some(block) = self.current {
            let mut page = self.index.read(block, Lock::Exclusive);
            buffer::write(
                self.index,
                [(&mut page, Image::Full)],
                |[i]| i.write_body(&body),
            );
        }
    }

    fn finish(mut self) -> Written {
        self.flush(INVALID_BLOCK);

        Written {
            head: self.head,
            rows: self.rows,
        }
    }
}

/// Marks the head of `chain` touched (`pages::PageFlags`): a split
/// copies rows from or to the list, so the copy cleanup reads it.
fn mark_touched(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
) {
    let mut head = index.read(chain.head, Lock::Exclusive);
    if pages::chain_id_of(head.contents()) != Some(chain.id) {
        drop(head);
        corrupt!(
            index,
            "pg_cubelet: corrupt list page at block {} — not of \
             chain {}",
            chain.head,
            chain.id
        );
    }
    let had = parse(index, &head, chain.head, geometry).flags();
    if had.touched() {
        return;
    }
    buffer::write(index, [(&mut head, Image::Delta)], |[image]| {
        pages::set_flags_in_place(
            image.contents_mut(),
            had.with_touched(true),
        )
    });
}

/// Whether the head of `chain` is marked touched; clears the mark
/// when `clear`.
fn touched(
    index: Index,
    chain: ChainRef,
    geometry: &Geometry,
    clear: bool,
) -> bool {
    let lock = if clear {
        Lock::Exclusive
    } else {
        Lock::Share
    };
    let mut head = index.read(chain.head, lock);
    if pages::chain_id_of(head.contents()) != Some(chain.id) {
        drop(head);
        corrupt!(
            index,
            "pg_cubelet: corrupt list page at block {} — not of \
             chain {}",
            chain.head,
            chain.id
        );
    }
    let had = parse(index, &head, chain.head, geometry).flags();
    if clear && had.touched() {
        buffer::write(
            index,
            [(&mut head, Image::Delta)],
            |[image]| {
                pages::set_flags_in_place(
                    image.contents_mut(),
                    had.with_touched(false),
                )
            },
        );
    }

    had.touched()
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
        let mut tail = index.read(block, Lock::Exclusive);
        if pages::chain_id_of(tail.contents()) != Some(chain.id) {
            drop(tail);
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 not of chain {}",
                chain.id
            );
        }
        let (next, had) = {
            let page = parse(index, &tail, block, geometry);
            (page.next_block, page.flags())
        };
        if next != INVALID_BLOCK {
            block = next;
            continue;
        }
        let flags = had.with_sealed(seal);
        if flags == had {
            return;
        }
        buffer::write(
            index,
            [(&mut tail, Image::Delta)],
            |[image]| {
                pages::set_flags_in_place(image.contents_mut(), flags)
            },
        );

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

/// Which of `parts` partitions a TID is in, spread by a SplitMix64
/// step.
fn part_of(
    tid: (u32, u16),
    parts: usize,
) -> usize {
    let mut rng =
        SplitMix64::new(u64::from(tid.0) << 16 | u64::from(tid.1));

    (rng.next_u64() % parts as u64) as usize
}

/// Drops the second copies splits left (module docs): of every row
/// two lists hold, the copy farther from its list's centroid, and of
/// one a list holds twice, the second. Every copy is in a list of
/// chain id `from` or later, or one marked touched: those alone are
/// read, in passes over partitions of their TIDs, each within
/// `maintenance_work_mem`. The sweep counter moves first, for
/// standby scans of an older directory
/// (`scan::directory::check_sweeps`). Returns the copies dropped.
fn dedupe(
    index: Index,
    meta: &MetaPage,
    from: u32,
) -> u64 {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let scope: Vec<usize> = (0..directory.n_entries())
        .filter(|&e| {
            directory.list_head(e) != INVALID_BLOCK
                && (directory.chain_id(e) >= from
                    || touched(
                        index,
                        directory.chain(e),
                        &geometry,
                        false,
                    ))
        })
        .collect();
    let mut rows = 0usize;
    for &e in &scope {
        walker.chain_pages(
            directory.chain(e),
            &geometry,
            |_, page| rows += page.n,
        );
    }
    edit_meta(index, |fields| fields.begin_sweep());
    let budget = (crate::pg::maintenance_work_mem_bytes()
        / DEDUPE_ENTRY_BYTES)
        .max(MIN_DEDUPE_ENTRIES);
    let parts = rows.div_ceil(budget).max(1);
    let mut stats = SweepStats { live: 0, dead: 0 };
    for part in 0..parts {
        // TID -> (entry, rnorm) of the copy kept so far.
        let mut kept: HashMap<(u32, u16), (usize, f32)> =
            HashMap::new();
        let mut drop_from: HashMap<usize, HashSet<(u32, u16)>> =
            HashMap::new();
        // TIDs a list holds twice.
        let mut twice: HashMap<usize, HashSet<(u32, u16)>> =
            HashMap::new();
        for &e in &scope {
            walker.chain_pages(
                directory.chain(e),
                &geometry,
                |_, page| {
                    for i in 0..page.n {
                        let tid = page.tid(i);
                        if part_of(tid, parts) != part {
                            continue;
                        }
                        let rnorm = page.rnorm(i);
                        let Some(&(other, theirs)) = kept.get(&tid)
                        else {
                            kept.insert(tid, (e, rnorm));
                            continue;
                        };
                        if other == e {
                            twice.entry(e).or_default().insert(tid);
                        } else if rnorm < theirs {
                            kept.insert(tid, (e, rnorm));
                            drop_from
                                .entry(other)
                                .or_default()
                                .insert(tid);
                        } else {
                            drop_from
                                .entry(e)
                                .or_default()
                                .insert(tid);
                        }
                    }
                },
            );
            crate::pg::vacuum_delay();
        }
        let none = HashSet::new();
        let entries: HashSet<usize> =
            drop_from.keys().chain(twice.keys()).copied().collect();
        for entry in entries {
            let dropped = drop_from.get(&entry).unwrap_or(&none);
            let doubled = twice.get(&entry).unwrap_or(&none);
            let mut seen = HashSet::new();
            sweep_chain(
                &walker,
                directory.list_head(entry),
                &geometry,
                &mut |tid| {
                    let tid =
                        pgrx::itemptr::item_pointer_get_both(tid);
                    let elsewhere = dropped.contains(&tid)
                        && kept
                            .get(&tid)
                            .is_some_and(|&(e, _)| e != entry);

                    elsewhere
                        || doubled.contains(&tid) && !seen.insert(tid)
                },
                &mut stats,
            );
        }
    }
    for &e in &scope {
        touched(index, directory.chain(e), &geometry, true);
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
    /// TEST-ONLY: the entry whose split raises, after its seal.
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

    #[test]
    fn pending_lists_go_sealed_first_then_largest() {
        let mut queue = vec![
            Pending {
                sealed: false,
                rows: 900,
                entry: 1,
            },
            Pending {
                sealed: true,
                rows: 10,
                entry: 2,
            },
            Pending {
                sealed: false,
                rows: 1_000,
                entry: 3,
            },
        ];
        queue.sort_unstable();
        let order: Vec<usize> = std::iter::from_fn(|| queue.pop())
            .map(|p| p.entry)
            .collect();
        assert_eq!(order, [2, 3, 1]);
    }

    #[test]
    fn tids_spread_over_every_part_and_land_in_one() {
        let parts = 7;
        let mut seen = vec![0; parts];
        for block in 0..200u32 {
            for offset in 1..20u16 {
                let p = part_of((block, offset), parts);
                assert_eq!(p, part_of((block, offset), parts));
                seen[p] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 400), "{seen:?}");
    }
}
