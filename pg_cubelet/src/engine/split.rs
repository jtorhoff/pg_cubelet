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
//! of a fresh build, where the unsplit index paid +19..+50%.
//!
//! ## How, for list `l`
//! 1. Seal: [`pages::SEALED`] on `l`'s tail. An insert that meets it
//!    appends to the nearest unsealed list (`engine::insert`), so
//!    `l`'s records are frozen.
//! 2. Read `l`'s rows from the heap (any version, `SnapshotAny`; a
//!    pruned row is dead and dropped) and 2-means them into `c1` and
//!    `c2`.
//! 3. Each row of `l` goes to the nearest of `c1`, `c2` and the
//!    [`NEIGHBOURS`] centroids nearest `l`'s; one bound for a
//!    neighbour is appended to that chain now.
//! 4. A neighbour's row closer to `c1` or `c2` than to its own
//!    centroid moves: its code bounds that distance (the scan's
//!    pruning bound, `blockscan`), and only a row the bound does not
//!    rule out is read from the heap and measured.
//! 5. Write chains `A` (`c1`) and `B` (`c2`) on pages nothing names.
//! 6. Publish, in one WAL record: entry `l` becomes `(c1, A)`, a new
//!    last entry `(c2, B)`, and the metapage counts the list and the
//!    chain ids, moves its generation and stamps the retirement.
//! 7. Drop the rows that moved in from their neighbours
//!    (`vacuum::sweep_chain`).
//!
//! No row goes missing: at every step each row is in a chain the
//! directory names, and from 3 to 7 a moved one is in two. Scans
//! drop the second copy by TID (`scan::ivf`, `scan::exact`). A scan
//! keeps the directory it read (`metapage::read` reloads one of
//! another generation), and the pages it walks stay as they were
//! until they are reused.
//!
//! ## Page reuse
//! After 6 no entry names `l`'s old chain. Its pages are reused once
//! no snapshot is older than the stamp, the next full transaction id
//! read under the metapage's lock in 6 (a scan that read the old
//! generation took its snapshot before), as nbtree reuses deleted
//! pages: the first VACUUM past it writes them [`pages::FREE`] and
//! records them in the free space map, where `Index::allocate` finds
//! them. A page is reused when its chain id is no entry's: only this
//! module writes chains of new ids, and inserts extend only chains an
//! entry names. Nothing holds a standby's queries against the stamp
//! (but `hot_standby_feedback`): there a scan checks every page's
//! chain id (`chain::Walker::chain_pages`) and is cancelled where a
//! reused page carries another.
//!
//! ## Interruption
//! The metapage's split flag is set before the first seal and
//! cleared after the last sweep. An error or a crash between leaves
//! at most a sealed list (split again, or unsealed), pages of a chain
//! never published (reused as retired ones, after a stamp the repair
//! writes) and rows in two lists (the copy farther from its centroid
//! is dropped).

#![forbid(unsafe_code)]

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    rc::Rc,
};

use pgrx::prelude::*;

use super::{
    blockscan::{self, CandBuf, ScanCounters},
    buffer::{self, Image, Index, Lock, PageBuf, corrupt},
    cache::Directory,
    chain::{Chain, Walker},
    cpu_paths::kernel_for_scan,
    distance,
    heap::{Heap, tid_of},
    insert::{Refused, append_to_chain},
    metapage::{self, INVALID_BLOCK, MetaPage},
    metric::{Metric, exact_key},
    options::MAX_N_LISTS,
    pages::{self, Geometry, ListBody, ListPage, ListRecord},
    rabitq,
    rng::{SplitMix64, domain},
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

/// What one VACUUM's [`maintain`] did, for its log line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub(crate) splits: u32,
    /// Rows of neighbours that moved into a split's halves, and of a
    /// split list that moved to a neighbour.
    pub(crate) moved: u64,
    /// Pages written free for reuse.
    pub(crate) freed: u32,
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

/// `amvacuumcleanup`'s list maintenance (module docs): reuses the
/// pages of chains retired before every running snapshot, repairs an
/// interrupted split, then splits each list past [`split_bound`],
/// largest first. `heap` reads rows under `SnapshotAny`.
pub(crate) fn maintain(
    index: Index,
    heap: Heap,
) -> Outcome {
    maintain_with(index, heap, |fxid| heap.xid_removable(fxid))
}

/// [`maintain`] with `removable` deciding whether the stamp is past
/// every snapshot: a test's own transaction holds it back.
pub(crate) fn maintain_with(
    index: Index,
    heap: Heap,
    removable: impl Fn(u64) -> bool,
) -> Outcome {
    let mut outcome = Outcome::default();
    let meta = metapage::read(index);
    if meta.is_flat || meta.n_lists == 0 {
        return outcome;
    }
    if meta.recycle_xid != 0 && removable(meta.recycle_xid) {
        outcome.freed = recycle(index, &meta);
    }
    let lists = survey(index, &meta);
    let rows: u64 = lists.iter().map(|l| l.rows as u64).sum();
    let Some(bound) =
        split_bound(rows, meta.total_vectors, meta.built_lists)
    else {
        return outcome;
    };
    let mut queue: Vec<(usize, usize)> = lists
        .iter()
        .filter(|l| l.sealed || l.rows as f64 > bound)
        .map(|l| (l.rows, l.entry))
        .collect();
    if queue.is_empty() && !meta.split_interrupted {
        return outcome;
    }

    set_running(index, true);
    if meta.split_interrupted {
        outcome.moved += drop_duplicates(index, &meta);
        stamp_orphans(index);
    }
    // Largest last: `pop` takes it first.
    queue.sort_unstable();
    while let Some((_, entry)) = queue.pop() {
        check_for_interrupts();
        let meta = metapage::read(index);
        if meta.n_lists >= MAX_N_LISTS {
            unseal_entry(index, &meta, entry);
            continue;
        }
        let Some(halves) = split(index, heap, entry, &mut outcome)
        else {
            continue;
        };
        for (entry, rows) in halves {
            if rows as f64 > bound {
                queue.push((rows, entry));
            }
        }
        queue.sort_unstable();
    }
    set_running(index, false);

    outcome
}

/// One list as [`survey`] found it.
struct Surveyed {
    entry: usize,
    rows: usize,
    /// Its tail is [`pages::SEALED`]: a split did not finish.
    sealed: bool,
}

/// Each non-empty list's rows and whether it is sealed.
fn survey(
    index: Index,
    meta: &MetaPage,
) -> Vec<Surveyed> {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);

    (0..directory.n_entries())
        .filter(|&entry| directory.list_head(entry) != INVALID_BLOCK)
        .map(|entry| {
            let (mut rows, mut sealed) = (0, false);
            walker.chain_pages(
                directory.list_head(entry),
                directory.chain_id(entry),
                &geometry,
                |_, page| {
                    rows += page.n;
                    sealed = page.next_block == INVALID_BLOCK
                        && page.sealed();
                },
            );
            crate::pg::vacuum_delay();

            Surveyed {
                entry,
                rows,
                sealed,
            }
        })
        .collect()
}

/// A record read back for a split: what its new record keeps.
#[derive(Clone, Copy)]
struct Held {
    tid: (u32, u16),
    fval: i64,
    fnull: bool,
}

impl Held {
    fn of(
        page: &ListPage<'_>,
        i: usize,
    ) -> Held {
        let record = page.record(i);

        Held {
            tid: record.tid,
            fval: record.fval,
            fnull: record.fnull,
        }
    }
}

/// A row on its way to a new home: the record's kept fields and the
/// vector (unit for cosine, as encoded).
struct Row {
    held: Held,
    x: Vec<f32>,
}

/// Where a split sends a row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dest {
    A,
    B,
    /// Position in the neighbour list.
    Neighbour(usize),
}

/// Splits entry `entry`'s list (module docs) and returns the two
/// halves' entries and rows, `None` (the list unsealed) when it
/// cannot be split: too few rows left, or rows 2-means cannot part.
fn split(
    index: Index,
    heap: Heap,
    entry: usize,
    outcome: &mut Outcome,
) -> Option<[(usize, usize); 2]> {
    let meta = metapage::read(index);
    let directory = cached_directory(index, &meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(&meta);
    let (head, chain_id) =
        (directory.list_head(entry), directory.chain_id(entry));
    let dim = meta.dim as usize;

    // 1-2.
    set_seal(index, head, chain_id, &geometry, true);
    let mut held = Vec::new();
    walker.chain_pages(head, chain_id, &geometry, |_, page| {
        held.extend((0..page.n).map(|i| Held::of(page, i)));
    });
    let mut fetch = heap.fetch();
    let rows: Vec<Row> = held
        .into_iter()
        .filter_map(|held| {
            check_for_interrupts();
            let x = fetch.vector(
                tid_of(held.tid),
                meta.heap_attnum,
                dim,
            )?;

            Some(Row {
                held,
                x: in_index_space(meta.metric, x),
            })
        })
        .collect();
    let seed = SplitMix64::for_domain(
        meta.seed ^ u64::from(chain_id),
        domain::SPLIT,
    );
    let parted = (rows.len() >= MIN_SPLIT_ROWS)
        .then(|| two_means(&rows, meta.metric, seed))
        .flatten();
    let Some((c1, c2)) = parted else {
        set_seal(index, head, chain_id, &geometry, false);

        return None;
    };

    // 3.
    let neighbours =
        nearest_entries(&directory, directory.centroid(entry), entry);
    let mut dests =
        assign_split_rows(&rows, &c1, &c2, &neighbours, &directory);

    // 4.
    let mut incoming: Vec<(Dest, Row)> = Vec::new();
    let mut moved_out: Vec<HashSet<(u32, u16)>> =
        vec![HashSet::new(); neighbours.len()];
    let mut holds: Vec<HashSet<(u32, u16)>> = Vec::new();
    for (n, &neighbour) in neighbours.iter().enumerate() {
        let Closer { found, held } = closer_rows(
            index,
            &meta,
            &directory,
            neighbour,
            [&c1, &c2],
            &mut |tid| {
                fetch.vector(tid_of(tid), meta.heap_attnum, dim)
            },
        );
        for (dest, row) in found {
            moved_out[n].insert(row.held.tid);
            incoming.push((dest, row));
        }
        holds.push(held);
    }
    drop(fetch);

    let rotation = cached_rotation(index, &meta);
    // Rows of `l` bound for a neighbour go there now (3); one the
    // neighbour refuses (sealed) stays in a half.
    for (row, dest) in rows.iter().zip(dests.iter_mut()) {
        let Dest::Neighbour(n) = *dest else {
            continue;
        };
        let neighbour = neighbours[n];
        if holds[n].contains(&row.held.tid) {
            // An interrupted split's append.
            continue;
        }
        let centroid = directory.centroid(neighbour);
        let code = rabitq::encode(&rotation, &row.x, centroid);
        let bytes = code_bytes(&code);
        let record = record_of(&row.held, &code, &bytes);
        match append_to_chain(
            index,
            directory.list_head(neighbour),
            directory.chain_id(neighbour),
            meta.format,
            meta.code_bytes(),
            meta.has_filter(),
            &record,
        ) {
            Ok(()) => outcome.moved += 1,
            Err(Refused::Sealed | Refused::Retired) => {
                *dest = nearer_half(&row.x, &c1, &c2);
            }
        }
    }

    // 5.
    let mut halves: [Vec<ListRecord<'static>>; 2] =
        [Vec::new(), Vec::new()];
    let in_l = rows
        .iter()
        .zip(&dests)
        .filter(|(_, d)| matches!(d, Dest::A | Dest::B));
    for (row, &dest) in
        in_l.chain(incoming.iter().map(|(d, r)| (r, d)))
    {
        let (half, centroid) = match dest {
            Dest::A => (0, &c1),
            _ => (1, &c2),
        };
        let code = rabitq::encode(&rotation, &row.x, centroid);
        let bytes = code_bytes(&code);
        let record = record_of(&row.held, &code, &bytes);
        halves[half].push(ListRecord {
            code: Cow::Owned(bytes.clone()),
            ..record
        });
    }
    if halves.iter().any(Vec::is_empty) {
        // Only if every row of a half left for a neighbour, which
        // `assign_split_rows` prevents.
        // internal
        error!("pg_cubelet: a list split left a half empty");
    }
    let ids = [meta.next_chain_id, meta.next_chain_id + 1];
    let heads = [
        write_chain(index, &geometry, ids[0], &halves[0]),
        write_chain(index, &geometry, ids[1], &halves[1]),
    ];

    // 6.
    let new_entry = publish(
        index,
        &meta,
        entry,
        [(&c1, heads[0], ids[0]), (&c2, heads[1], ids[1])],
    );
    outcome.splits += 1;

    // 7.
    for (n, moved) in moved_out.iter().enumerate() {
        if moved.is_empty() {
            continue;
        }
        let neighbour = neighbours[n];
        let mut stats = SweepStats { live: 0, dead: 0 };
        sweep_chain(
            &walker,
            directory.list_head(neighbour),
            &geometry,
            &mut |tid| {
                moved.contains(&pgrx::itemptr::item_pointer_get_both(
                    tid,
                ))
            },
            &mut stats,
        );
        outcome.moved += stats.dead;
    }

    Some([(entry, halves[0].len()), (new_entry, halves[1].len())])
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
/// rows.
fn two_means(
    rows: &[Row],
    metric: Metric,
    mut rng: SplitMix64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let first = rng.next_bounded(rows.len() as u32) as usize;
    let mut c1 = rows[first].x.clone();
    let weights: Vec<f64> =
        rows.iter().map(|r| f64::from(sq(&r.x, &c1))).collect();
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
    let mut c2 = rows[second].x.clone();

    // Ten passes over one list: milliseconds, no cancel check (and
    // none of Postgres in the unit tests).
    for _ in 0..ITERATIONS {
        let dim = c1.len();
        let (mut s1, mut s2) = (vec![0f64; dim], vec![0f64; dim]);
        let (mut n1, mut n2) = (0usize, 0usize);
        for row in rows {
            let (sum, n) = if sq(&row.x, &c1) <= sq(&row.x, &c2) {
                (&mut s1, &mut n1)
            } else {
                (&mut s2, &mut n2)
            };
            for (s, &v) in sum.iter_mut().zip(&row.x) {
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

    Some((c1, c2))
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
    near.sort_by(|a, b| {
        blockscan::nan_last(a.0, b.0).then(a.1.cmp(&b.1))
    });
    near.truncate(NEIGHBOURS);

    near.into_iter().map(|(_, i)| i).collect()
}

/// The half nearer `x`.
fn nearer_half(
    x: &[f32],
    c1: &[f32],
    c2: &[f32],
) -> Dest {
    if sq(x, c1) <= sq(x, c2) {
        Dest::A
    } else {
        Dest::B
    }
}

/// Where each row of the split list goes (module docs, 3): the
/// nearest of the halves and the neighbours, but a half keeps at
/// least one row.
fn assign_split_rows(
    rows: &[Row],
    c1: &[f32],
    c2: &[f32],
    neighbours: &[usize],
    directory: &Directory,
) -> Vec<Dest> {
    let mut dests: Vec<Dest> = rows
        .iter()
        .map(|row| {
            let half = nearer_half(&row.x, c1, c2);
            let own = sq(
                &row.x,
                if half == Dest::A {
                    c1
                } else {
                    c2
                },
            );
            neighbours
                .iter()
                .enumerate()
                .map(|(n, &e)| (sq(&row.x, directory.centroid(e)), n))
                .filter(|(d, _)| *d < own)
                .min_by(|a, b| blockscan::nan_last(a.0, b.0))
                .map_or(half, |(_, n)| Dest::Neighbour(n))
        })
        .collect();
    for half in [Dest::A, Dest::B] {
        if !dests.contains(&half) {
            for (dest, row) in dests.iter_mut().zip(rows) {
                if nearer_half(&row.x, c1, c2) == half {
                    *dest = half;
                }
            }
        }
    }

    dests
}

/// What [`closer_rows`] found in a neighbour.
struct Closer {
    /// The rows that move, and the half each goes to.
    found: Vec<(Dest, Row)>,
    /// Every TID the neighbour holds.
    held: HashSet<(u32, u16)>,
}

/// The rows of neighbour `neighbour` nearer one of `halves` than to
/// its own centroid (module docs, 4), with the half each goes to,
/// and the TIDs the neighbour holds. A record's code bounds its
/// distance to a half from below; only a record whose bound is under
/// its own distance (`rnorm`, exact) is read by `vector` and
/// measured.
fn closer_rows(
    index: Index,
    meta: &MetaPage,
    directory: &Directory,
    neighbour: usize,
    halves: [&[f32]; 2],
    vector: &mut impl FnMut((u32, u16)) -> Option<Vec<f32>>,
) -> Closer {
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    let rotation = cached_rotation(index, meta);
    let kernel = kernel_for_scan();
    let own = directory.centroid(neighbour);
    let scorers = halves.map(|c| {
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
    });
    let mut bounds: HashMap<(u32, u16), f32> = HashMap::new();
    let mut records: HashMap<(u32, u16), (Held, f32)> =
        HashMap::new();
    walker.chain_pages(
        directory.list_head(neighbour),
        directory.chain_id(neighbour),
        &geometry,
        |_, page| {
            for i in 0..page.n {
                let held = Held::of(page, i);
                records.insert(held.tid, (held, page.rnorm(i)));
            }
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
                    let lo = bounds.entry(c.tid).or_insert(c.lo);
                    *lo = lo.min(c.lo);
                }
            }
        },
    );

    let mut found = Vec::new();
    for (&tid, &lo) in &bounds {
        let Some(&(held, rnorm)) = records.get(&tid) else {
            continue;
        };
        // A NaN bound rules nothing out.
        if lo >= rnorm * rnorm {
            continue;
        }
        check_for_interrupts();
        let Some(x) = vector(tid) else {
            continue;
        };
        let x = in_index_space(meta.metric, x);
        let here = sq(&x, own);
        let (d1, d2) = (sq(&x, halves[0]), sq(&x, halves[1]));
        if d1.min(d2) < here {
            let dest = if d1 <= d2 {
                Dest::A
            } else {
                Dest::B
            };
            found.push((dest, Row { held, x }));
        }
    }
    // Deterministic order: the chains' records follow it.
    found.sort_by_key(|(_, row)| row.held.tid);

    Closer {
        found,
        held: records.into_keys().collect(),
    }
}

fn code_bytes(code: &rabitq::Code) -> Vec<u8> {
    code.bits.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn record_of<'a>(
    held: &Held,
    code: &rabitq::Code,
    bytes: &'a [u8],
) -> ListRecord<'a> {
    ListRecord {
        code: Cow::Borrowed(bytes),
        rnorm: code.rnorm,
        dot: code.dot,
        rc: code.rc,
        tid: held.tid,
        fval: held.fval,
        fnull: held.fnull,
    }
}

/// Writes `records` as a new chain of id `chain_id` on pages
/// [`Index::allocate`] gives, last page first so each is written
/// once, and returns its head. No entry names the chain yet: nothing
/// reads it.
fn write_chain(
    index: Index,
    geometry: &Geometry,
    chain_id: u32,
    records: &[ListRecord<'_>],
) -> pg_sys::BlockNumber {
    let mut next = INVALID_BLOCK;
    for chunk in records.chunks(geometry.capacity).rev() {
        check_for_interrupts();
        let mut body = ListBody::with_capacity(geometry, chunk.len());
        for record in chunk {
            body.push(record);
        }
        let body = body.finish(next, chain_id);
        let mut page = index.allocate();
        buffer::write(
            index,
            [(&mut page, Image::Full)],
            |[image]| image.write_body(&body),
        );
        next = page.block();
    }

    next
}

/// Walks the chain from `head` to its tail, locked exclusively as an
/// insert does, and sets (`seal`) or clears [`pages::SEALED`] there.
fn set_seal(
    index: Index,
    head: pg_sys::BlockNumber,
    chain_id: u32,
    geometry: &Geometry,
    seal: bool,
) {
    let mut hops = Walker::new(index).hops(Chain::List);
    let mut block = head;
    loop {
        hops.step();
        let mut tail = index.read(block, Lock::Exclusive);
        let (found, next, had) = {
            let page = parse(index, &tail, block, geometry);
            (page.chain_id, page.next_block, page.flags)
        };
        if found != chain_id {
            drop(tail);
            corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 chain id {found}, the directory names {chain_id}"
            );
        }
        if next != INVALID_BLOCK {
            block = next;
            continue;
        }
        let flags = if seal {
            had | pages::SEALED
        } else {
            had & !pages::SEALED
        };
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

/// Clears an entry's seal: a list the index has no room to split.
fn unseal_entry(
    index: Index,
    meta: &MetaPage,
    entry: usize,
) {
    let directory = cached_directory(index, meta);
    let geometry = Walker::new(index).geometry(meta);
    set_seal(
        index,
        directory.list_head(entry),
        directory.chain_id(entry),
        &geometry,
        false,
    );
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
        let dir = match pages::DirPage::parse(
            page.contents(),
            meta.dim as usize,
        ) {
            Ok(dir) => dir,
            Err(problem) => corrupt!(
                index,
                "pg_cubelet: corrupt directory page at block {block} \
                 — {problem}"
            ),
        };
        out.push(DirBlock {
            block,
            n_entries: dir.n_entries,
        });
        block = dir.next_block;
    }

    out
}

/// Entry bytes: the centroid's little-endian `f32`s, the head and the
/// chain id.
fn entry_bytes(
    centroid: &[f32],
    head: pg_sys::BlockNumber,
    chain_id: u32,
) -> Vec<u8> {
    let mut out: Vec<u8> =
        centroid.iter().flat_map(|f| f.to_le_bytes()).collect();
    out.extend_from_slice(&head.to_le_bytes());
    out.extend_from_slice(&chain_id.to_le_bytes());

    out
}

/// Writes `bytes` over entry `slot` of a directory page image.
fn put_entry(
    contents: &mut [u8],
    slot: usize,
    bytes: &[u8],
) {
    let at = pages::DIR_HEADER_SIZE + slot * bytes.len();
    contents[at..at + bytes.len()].copy_from_slice(bytes);
}

/// Step 6 (module docs): entry `entry` becomes `halves[0]`, a new
/// last entry `halves[1]`, and the metapage counts them, in one WAL
/// record. Returns the new entry. The locks: a fresh directory page
/// (if the last is full) that nothing names, then the metapage, then
/// the directory pages in chain order; a scan takes the metapage and
/// a directory page one at a time.
fn publish(
    index: Index,
    meta: &MetaPage,
    entry: usize,
    halves: [(&[f32], pg_sys::BlockNumber, u32); 2],
) -> usize {
    let dim = meta.dim as usize;
    let per_page = pages::dir_entries_per_page(dim);
    let blocks = dir_blocks(index, meta);
    let (mut seen, mut home) = (0, None);
    for (p, dir) in blocks.iter().enumerate() {
        if entry < seen + dir.n_entries && home.is_none() {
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
    let replaced = entry_bytes(halves[0].0, halves[0].1, halves[0].2);
    let appended = entry_bytes(halves[1].0, halves[1].1, halves[1].2);
    let on_last = home_page + 1 == blocks.len();
    let last_slot = last.n_entries;
    let stamp = |contents: &mut [u8]| {
        let edited = metapage::edit_on_page(contents, |fields| {
            debug_assert_eq!(fields.n_lists() as usize, new_entry);
            debug_assert_eq!(fields.next_chain_id(), halves[0].2);
            fields.publish(2, crate::pg::next_full_xid());
        });
        if let Err(problem) = edited {
            // internal: `dir_blocks` read this page's format.
            error!("pg_cubelet: corrupt metapage — {problem}");
        }
    };
    let set_count = |contents: &mut [u8], n: usize| {
        contents[4..8].copy_from_slice(&(n as u32).to_le_bytes());
    };

    if last_slot < per_page {
        let mut meta_page = index.read(0, Lock::Exclusive);
        if on_last {
            let mut last_page =
                index.read(last.block, Lock::Exclusive);
            buffer::write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut last_page, Image::Delta),
                ],
                |[m, l]| {
                    stamp(m.contents_mut());
                    let body = grow(l, &appended);
                    put_entry(body, slot, &replaced);
                    put_entry(body, last_slot, &appended);
                    set_count(body, last_slot + 1);
                },
            );
        } else {
            // Chain order: the home page before the last.
            let mut home =
                index.read(blocks[home_page].block, Lock::Exclusive);
            let mut last_page =
                index.read(last.block, Lock::Exclusive);
            buffer::write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut home, Image::Delta),
                    (&mut last_page, Image::Delta),
                ],
                |[m, h, l]| {
                    stamp(m.contents_mut());
                    put_entry(h.contents_mut(), slot, &replaced);
                    let body = grow(l, &appended);
                    put_entry(body, last_slot, &appended);
                    set_count(body, last_slot + 1);
                },
            );
        }
    } else {
        let mut fresh = index.allocate();
        let fresh_block = fresh.block();
        let mut first = Vec::with_capacity(
            pages::DIR_HEADER_SIZE + appended.len(),
        );
        first.extend_from_slice(&INVALID_BLOCK.to_le_bytes());
        first.extend_from_slice(&1u32.to_le_bytes());
        first.extend_from_slice(&appended);
        let mut meta_page = index.read(0, Lock::Exclusive);
        let link = |contents: &mut [u8]| {
            contents[..4].copy_from_slice(&fresh_block.to_le_bytes());
        };
        if on_last {
            let mut last_page =
                index.read(last.block, Lock::Exclusive);
            buffer::write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut last_page, Image::Delta),
                    (&mut fresh, Image::Full),
                ],
                |[m, l, f]| {
                    stamp(m.contents_mut());
                    put_entry(l.contents_mut(), slot, &replaced);
                    link(l.contents_mut());
                    f.write_body(&first);
                },
            );
        } else {
            let mut home =
                index.read(blocks[home_page].block, Lock::Exclusive);
            let mut last_page =
                index.read(last.block, Lock::Exclusive);
            buffer::write(
                index,
                [
                    (&mut meta_page, Image::Delta),
                    (&mut home, Image::Delta),
                    (&mut last_page, Image::Delta),
                    (&mut fresh, Image::Full),
                ],
                |[m, h, l, f]| {
                    stamp(m.contents_mut());
                    put_entry(h.contents_mut(), slot, &replaced);
                    link(l.contents_mut());
                    f.write_body(&first);
                },
            );
        }
    }

    new_entry
}

/// The body of directory page image `page` with room for one more
/// entry of `entry.len()` bytes: `pd_lower` moved past it.
fn grow<'a>(
    page: &'a mut buffer::PageImage,
    entry: &[u8],
) -> &'a mut [u8] {
    let lower = page.lower() + entry.len();
    page.set_lower(lower);

    page.contents_mut()
}

/// Sets or clears the metapage's split flag, one record.
fn set_running(
    index: Index,
    running: bool,
) {
    edit_meta(index, |fields| fields.set_split_running(running));
}

/// After an interrupted split: a stamp for the pages it may have
/// written, unless one is pending.
fn stamp_orphans(index: Index) {
    edit_meta(index, |fields| {
        fields.stamp_if_none(crate::pg::next_full_xid())
    });
}

fn edit_meta(
    index: Index,
    edit: impl FnOnce(&mut metapage::SplitFields<'_>),
) {
    let mut page = index.read(0, Lock::Exclusive);
    let edited = buffer::write(
        index,
        [(&mut page, Image::Delta)],
        |[image]| metapage::edit_on_page(image.contents_mut(), edit),
    );
    if let Err(problem) = edited {
        drop(page);
        corrupt!(index, "pg_cubelet: corrupt metapage — {problem}");
    }
}

/// After an interrupted split: drops every row's second copy, the one
/// farther from its list's centroid (module docs), and returns how
/// many.
fn drop_duplicates(
    index: Index,
    meta: &MetaPage,
) -> u64 {
    let directory = cached_directory(index, meta);
    let walker = Walker::new(index);
    let geometry = walker.geometry(meta);
    // TID -> (entry, rnorm) of the copy kept so far.
    let mut kept: HashMap<(u32, u16), (usize, f32)> = HashMap::new();
    let mut drop_from: HashMap<usize, HashSet<(u32, u16)>> =
        HashMap::new();
    for entry in 0..directory.n_entries() {
        let head = directory.list_head(entry);
        if head == INVALID_BLOCK {
            continue;
        }
        walker.chain_pages(
            head,
            directory.chain_id(entry),
            &geometry,
            |_, page| {
                for i in 0..page.n {
                    let (tid, rnorm) = (page.tid(i), page.rnorm(i));
                    match kept.insert(tid, (entry, rnorm)) {
                        None => {}
                        Some((other, theirs)) if theirs <= rnorm => {
                            kept.insert(tid, (other, theirs));
                            drop_from
                                .entry(entry)
                                .or_default()
                                .insert(tid);
                        }
                        Some((other, _)) => {
                            drop_from
                                .entry(other)
                                .or_default()
                                .insert(tid);
                        }
                    }
                }
            },
        );
    }

    let mut stats = SweepStats { live: 0, dead: 0 };
    for (entry, tids) in &drop_from {
        // A TID dropped from `entry` is kept elsewhere: only the
        // copies `kept` does not name go.
        sweep_chain(
            &walker,
            directory.list_head(*entry),
            &geometry,
            &mut |tid| {
                let tid = pgrx::itemptr::item_pointer_get_both(tid);
                tids.contains(&tid)
                    && kept
                        .get(&tid)
                        .is_some_and(|&(e, _)| e != *entry)
            },
            &mut stats,
        );
    }

    stats.dead
}

/// Writes free and records in the free space map every page no chain
/// the directory names owns (module docs, "Page reuse"), then clears
/// the stamp. Returns the pages freed.
fn recycle(
    index: Index,
    meta: &MetaPage,
) -> u32 {
    let directory: Rc<Directory> = cached_directory(index, meta);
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
    let mut freed = 0;
    for block in 1..index.n_blocks() {
        if fixed.contains(&block) {
            continue;
        }
        check_for_interrupts();
        crate::pg::vacuum_delay();
        let reusable = |page: &PageBuf| {
            page.is_new()
                || pages::is_free(page.contents())
                || page.contents().len() >= pages::LIST_HEADER_SIZE
                    && !live.contains(&pages::read_u32(
                        page.contents(),
                        pages::CHAIN_ID_OFFSET,
                    ))
        };
        if !reusable(&index.read(block, Lock::Share)) {
            continue;
        }
        let mut page = index.read(block, Lock::Exclusive);
        // Under the exclusive lock: nothing makes a page live but
        // this VACUUM, yet the check is cheap.
        if !reusable(&page) {
            continue;
        }
        if !pages::is_free(page.contents()) || page.is_new() {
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
    edit_meta(index, |fields| fields.clear_recycle());

    freed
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
    set_seal(
        index,
        directory.list_head(entry),
        directory.chain_id(entry),
        &geometry,
        seal,
    );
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
        directory.list_head(entry),
        directory.chain_id(entry),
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
    let held = Held {
        tid: (block.parse().unwrap(), offset.parse().unwrap()),
        fval: 0,
        fnull: false,
    };
    let directory = cached_directory(index, meta);
    let rotation = cached_rotation(index, meta);
    let code =
        rabitq::encode(&rotation, x, directory.centroid(entry));
    let bytes = code_bytes(&code);
    let appended = append_to_chain(
        index,
        directory.list_head(entry),
        directory.chain_id(entry),
        meta.format,
        meta.code_bytes(),
        meta.has_filter(),
        &record_of(&held, &code, &bytes),
    );
    assert!(appended.is_ok(), "the list took the copy");
}

/// TEST-ONLY: sets the metapage's split flag, as a split that did not
/// finish leaves it.
#[cfg(feature = "pg_test")]
pub(crate) fn test_mark_interrupted(index: Index) {
    set_running(index, true);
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

    fn rows(points: &[[f32; 2]]) -> Vec<Row> {
        points
            .iter()
            .enumerate()
            .map(|(i, p)| Row {
                held: Held {
                    tid: (i as u32, 1),
                    fval: 0,
                    fnull: false,
                },
                x: p.to_vec(),
            })
            .collect()
    }

    #[test]
    fn two_means_parts_two_clouds() {
        let mut points = Vec::new();
        for i in 0..50 {
            let t = i as f32 * 0.01;
            points.push([-5.0 + t, t]);
            points.push([5.0 - t, -t]);
        }
        let rows = rows(&points);
        for seed in 0..8 {
            let (c1, c2) =
                two_means(&rows, Metric::L2, SplitMix64::new(seed))
                    .unwrap();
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
        let rows = rows(&[[1.0, 2.0]; 80]);
        assert!(
            two_means(&rows, Metric::L2, SplitMix64::new(3))
                .is_none()
        );
    }

    #[test]
    fn cosine_halves_are_unit() {
        let mut points = Vec::new();
        for i in 0..40 {
            let a = i as f32 * 0.01;
            points.push([a.cos(), a.sin()]);
            points.push([-(a.cos()), a.sin()]);
        }
        let (c1, c2) = two_means(
            &rows(&points),
            Metric::Cosine,
            SplitMix64::new(1),
        )
        .unwrap();
        for c in [c1, c2] {
            let n = (c[0] * c[0] + c[1] * c[1]).sqrt();
            assert!((n - 1.0).abs() < 1e-5, "{c:?}");
        }
    }
}
