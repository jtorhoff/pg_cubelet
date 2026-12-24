//! The backend's cache of each index's metapage, centroid directory
//! and rotation: read or built once per relcache lifetime and
//! metapage generation (a split reloads the directory; the rotation
//! survives), not once per call.
//!
//! Owned by Rust and refcounted, so nothing a scan holds can dangle:
//! an invalidation processed mid-scan (the first lock a backend takes
//! on a relation, a TOAST fetch among them) only drops the map's
//! reference. Entries go with the relcache entry they shadow: a
//! relcache callback evicts them, and each is keyed to its
//! relfilenode besides, so a rebuild is never served the old
//! directory.
//!
//! Staleness: the metapage and the directory change through a
//! rebuild, which swaps the relfilenode, and a split
//! (`engine::split`), which bumps the metapage's generation in the
//! record that changes the directory, as a new calibration does
//! (`engine::recalibrate`): `metapage::read` checks that
//! word on every call and replaces the entry, directory and all, when
//! it moved. VACUUM rewrites list records in place, and `aminsert`
//! appends to list chains and never touches the directory on disk; in
//! the cached one it keeps where each list ended, a hint it checks
//! ([`Directory::tail_hint`]). The rotation is a function of the
//! metapage's seed and dimension, so a new generation keeps it. The
//! one metapage field inserts do change, `inserted_since_build`, is
//! advisory through this cache ([`MetaPage::inserted_since_build`]).

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use pgrx::pg_sys;

use super::{
    blockscan::nan_last,
    buffer::Index,
    chain::ChainRef,
    distance,
    metapage::{INVALID_BLOCK, MetaPage},
    metric::{Metric, exact_distance, l2_norm},
    rotation::Rotation,
};

/// An index's centroid directory: per entry the centroid, its norm,
/// its list's first block and chain id, and the rotated centroid `P^T
/// c` the per-list query prep subtracts.
pub(crate) struct Directory {
    dim: usize,
    padded: usize,
    centroids: Vec<f32>,
    /// Each centroid's Euclidean norm.
    norms: Vec<f32>,
    heads: Vec<u32>,
    chains: Vec<u32>,
    rotated: Vec<f32>,
    /// Each list's last page as this backend's last insert into it
    /// left it, `INVALID_BLOCK` before one: where the next starts
    /// (`engine::insert`). Others may have extended the list since.
    tails: Vec<Cell<pg_sys::BlockNumber>>,
    /// The metapage generation it was read at, which its
    /// [`ChainRef`]s carry.
    generation: u32,
}

impl Directory {
    /// An empty directory with room for `n` entries, to be read at
    /// metapage generation `generation`; `Err` rather than an abort
    /// when the allocator refuses.
    pub(crate) fn try_with_capacity(
        dim: usize,
        padded: usize,
        n: usize,
        generation: u32,
    ) -> Result<Self, std::collections::TryReserveError> {
        let mut directory = Directory {
            dim,
            padded,
            centroids: Vec::new(),
            norms: Vec::new(),
            heads: Vec::new(),
            chains: Vec::new(),
            rotated: Vec::new(),
            tails: Vec::new(),
            generation,
        };
        directory.centroids.try_reserve_exact(n * dim)?;
        directory.norms.try_reserve_exact(n)?;
        directory.heads.try_reserve_exact(n)?;
        directory.chains.try_reserve_exact(n)?;
        directory.rotated.try_reserve_exact(n * padded)?;
        directory.tails.try_reserve_exact(n)?;

        Ok(directory)
    }

    pub(crate) fn push(
        &mut self,
        centroid: impl IntoIterator<Item = f32>,
        head: u32,
        chain_id: u32,
        rotate: impl FnOnce(&[f32], &mut [f32]),
    ) {
        let at = self.centroids.len();
        self.centroids.extend(centroid);
        assert_eq!(
            self.centroids.len() - at,
            self.dim,
            "pg_cubelet: a directory entry of another dimension"
        ); // internal
        self.norms.push(l2_norm(&self.centroids[at..]));
        self.heads.push(head);
        self.chains.push(chain_id);
        self.tails.push(Cell::new(INVALID_BLOCK));
        let to = self.rotated.len();
        self.rotated.resize(to + self.padded, 0.0);
        rotate(&self.centroids[at..], &mut self.rotated[to..]);
    }

    pub(crate) fn n_entries(&self) -> usize {
        self.heads.len()
    }

    pub(crate) fn centroid(
        &self,
        i: usize,
    ) -> &[f32] {
        &self.centroids[i * self.dim..(i + 1) * self.dim]
    }

    /// Entry `i`'s rotated centroid, `D` floats.
    pub(crate) fn rotated(
        &self,
        i: usize,
    ) -> &[f32] {
        &self.rotated[i * self.padded..(i + 1) * self.padded]
    }

    /// The first block of entry `i`'s list, `INVALID_BLOCK` if empty.
    pub(crate) fn list_head(
        &self,
        i: usize,
    ) -> pg_sys::BlockNumber {
        self.heads[i]
    }

    /// How many entries have a non-empty list.
    pub(crate) fn n_live(&self) -> usize {
        self.heads.iter().filter(|&&h| h != INVALID_BLOCK).count()
    }

    /// The chain id entry `i`'s pages carry (`pages` module docs).
    pub(crate) fn chain_id(
        &self,
        i: usize,
    ) -> u32 {
        self.chains[i]
    }

    /// The last page of entry `i`'s list when this backend last
    /// inserted there.
    pub(crate) fn tail_hint(
        &self,
        i: usize,
    ) -> Option<pg_sys::BlockNumber> {
        let block = self.tails[i].get();

        (block != INVALID_BLOCK).then_some(block)
    }

    pub(crate) fn set_tail_hint(
        &self,
        i: usize,
        block: pg_sys::BlockNumber,
    ) {
        self.tails[i].set(block);
    }

    /// Entry `i`'s chain.
    pub(crate) fn chain(
        &self,
        i: usize,
    ) -> ChainRef {
        ChainRef {
            head: self.heads[i],
            id: self.chains[i],
            generation: self.generation,
        }
    }

    /// The entries with a non-empty list and their distance to
    /// `query`, nearest first (ties by entry, a NaN last). Empty
    /// lists go before ranking: a probe slot spent on one returns
    /// nothing, and at `nprobe = 1` would return no rows at all.
    pub(crate) fn ranked(
        &self,
        metric: Metric,
        query: &[f32],
    ) -> Vec<(usize, f32)> {
        self.ranked_first(metric, query, usize::MAX)
    }

    /// The first `keep` of [`ranked`](Self::ranked). Only those are
    /// sorted: a scan probes few of an index's lists, and sorting
    /// them all takes longer than the distances at 128 dimensions.
    pub(crate) fn ranked_first(
        &self,
        metric: Metric,
        query: &[f32],
        keep: usize,
    ) -> Vec<(usize, f32)> {
        let live: Vec<usize> = (0..self.n_entries())
            .filter(|&i| self.list_head(i) != INVALID_BLOCK)
            .collect();
        let mut ranked: Vec<(usize, f32)> =
            Vec::with_capacity(live.len());
        match metric {
            // The query is loaded once for four centroids, and no
            // norm is recomputed.
            Metric::Cosine => {
                let norm = l2_norm(query);
                for four in live.chunks(4) {
                    // A short last chunk repeats its last entry.
                    let cs = std::array::from_fn(|j| {
                        self.centroid(four[j.min(four.len() - 1)])
                    });
                    let dots = distance::dot_four(query, cs);
                    for (&i, ab) in four.iter().zip(dots) {
                        let d = distance::cosine_from(
                            ab,
                            norm,
                            self.norms[i],
                        );
                        ranked.push((i, d));
                    }
                }
            }
            Metric::L2 | Metric::Ip => {
                ranked.extend(live.iter().map(|&i| {
                    let c = self.centroid(i);
                    (i, exact_distance(metric, query, c))
                }));
            }
        }
        // A total order, so the cut keeps what a whole sort would.
        let nearer = |a: &(usize, f32), b: &(usize, f32)| {
            nan_last(a.1, b.1).then(a.0.cmp(&b.0))
        };
        if keep < ranked.len() {
            ranked.select_nth_unstable_by(keep, nearer);
            ranked.truncate(keep);
        }
        ranked.sort_unstable_by(nearer);

        ranked
    }

    /// The entry with a non-empty list nearest to `vector` by
    /// [`exact_distance`] under `metric`'s [`Metric::partition`]
    /// (ties to the lower entry; one at a NaN distance only if
    /// every one is), found fast; `None` if every list is empty.
    /// Keys come four centroids at a time
    /// ([`distance::dot_four`]): `|c|^2 - 2 x.c` for L2 and
    /// `-x.c / |c|` for cosine, the distance's order for one
    /// vector. A key's rounding grows with `|c|^2`, not with the
    /// distance, so a key is only a filter, as in k-means'
    /// assignment: every entry whose key, less twice its error
    /// bound, is within the best key plus twice its own, and any
    /// non-finite one, is ranked by the exact distance. Usually
    /// that is one entry. The bounds assume no underflow: a cosine
    /// key of a norm below [`TINY_NORM`] filters nothing, and an L2
    /// bound has a floor above any sum of subnormal terms.
    pub(crate) fn nearest(
        &self,
        metric: Metric,
        vector: &[f32],
    ) -> Option<usize> {
        let metric = metric.partition();
        let live: Vec<usize> = (0..self.n_entries())
            .filter(|&i| self.list_head(i) != INVALID_BLOCK)
            .collect();
        let per_scale = distance::key_error_per_scale(self.dim);
        let xn = l2_norm(vector);
        let cosine_err = if xn >= TINY_NORM {
            per_scale * xn
        } else {
            f32::INFINITY
        };
        // Each live entry's key and error bound.
        let mut keys: Vec<(f32, f32)> =
            Vec::with_capacity(live.len());
        for four in live.chunks(4) {
            // A short last chunk repeats its last entry.
            let cs = std::array::from_fn(|j| {
                self.centroid(four[j.min(four.len() - 1)])
            });
            let dots = distance::dot_four(vector, cs);
            for (&i, dot) in four.iter().zip(dots) {
                let n = self.norms[i];
                keys.push(match metric {
                    Metric::Cosine if n >= TINY_NORM => {
                        (-dot / n, cosine_err)
                    }
                    // Always a candidate.
                    Metric::Cosine => (f32::NAN, 0.0),
                    _ => (
                        n * n - 2.0 * dot,
                        per_scale * (xn + n).powi(2)
                            + f32::MIN_POSITIVE,
                    ),
                });
            }
        }
        let upper = keys
            .iter()
            .map(|(key, err)| key + 2.0 * err)
            .filter(|u| u.is_finite())
            .fold(f32::INFINITY, f32::min);
        // A NaN bound is a candidate too.
        let mut candidates = live
            .iter()
            .zip(&keys)
            .filter(|(_, (key, err))| {
                let lo = key - 2.0 * err;
                lo.is_nan() || lo <= upper
            })
            .map(|(&i, _)| i);
        let first = candidates.next()?;
        let Some(second) = candidates.next() else {
            return Some(first);
        };

        let mut best: Option<(usize, f32)> = None;
        for i in [first, second].into_iter().chain(candidates) {
            let d = exact_distance(metric, vector, self.centroid(i));
            if best.is_none_or(|(_, b)| nan_last(d, b).is_lt()) {
                best = Some((i, d));
            }
        }

        best.map(|(i, _)| i)
    }
}

/// A norm below this has a square near the subnormals, where a
/// dot product's rounding is no longer a share of its scale.
const TINY_NORM: f32 = 1e-15;

struct Entry {
    relfilenode: pg_sys::RelFileNumber,
    meta: MetaPage,
    directory: Option<Rc<Directory>>,
    rotation: Option<Rc<Rotation>>,
}

thread_local! {
    static CACHE: RefCell<HashMap<pg_sys::Oid, Entry>> =
        RefCell::new(HashMap::new());
    /// Set when an invalidation found the map borrowed: the next
    /// access drops everything.
    static FLUSH: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` on the map. Nothing in here calls into Postgres, so no
/// invalidation can arrive while it is borrowed.
fn with_cache<T>(
    f: impl FnOnce(&mut HashMap<pg_sys::Oid, Entry>) -> T
) -> T {
    CACHE.with_borrow_mut(|cache| {
        if FLUSH.replace(false) {
            cache.clear();
        }
        f(cache)
    })
}

/// `index`'s entry, if it is of the current relfilenode.
fn live(
    cache: &mut HashMap<pg_sys::Oid, Entry>,
    oid: pg_sys::Oid,
    relfilenode: pg_sys::RelFileNumber,
) -> Option<&mut Entry> {
    cache
        .get_mut(&oid)
        .filter(|entry| entry.relfilenode == relfilenode)
}

pub(crate) fn meta(index: Index) -> Option<MetaPage> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());

    with_cache(|cache| live(cache, oid, relfilenode).map(|e| e.meta))
}

/// Caches `meta` for `index`, dropping the directory of an older
/// generation, and the rotation too of an older relfilenode.
pub(crate) fn put_meta(
    index: Index,
    meta: MetaPage,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        let rotation = live(cache, oid, relfilenode)
            .and_then(|entry| entry.rotation.take());
        cache.insert(
            oid,
            Entry {
                relfilenode,
                meta,
                directory: None,
                rotation,
            },
        )
    });
}

/// `index`'s directory of metapage generation `generation` or a
/// later one, if cached.
pub(crate) fn directory(
    index: Index,
    generation: u32,
) -> Option<Rc<Directory>> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());

    with_cache(|cache| {
        live(cache, oid, relfilenode)
            .filter(|entry| {
                entry.meta.generation.wrapping_sub(generation)
                    < u32::MAX / 2
            })
            .and_then(|entry| entry.directory.clone())
    })
}

/// Caches `directory` with `index`'s metapage entry, if that is
/// still there and of the generation the directory was read at (an
/// invalidation or a newer metapage may have replaced it while the
/// directory was read).
pub(crate) fn put_directory(
    index: Index,
    directory: Rc<Directory>,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        if let Some(entry) = live(cache, oid, relfilenode)
            && entry.meta.generation == directory.generation
        {
            entry.directory = Some(directory);
        }
    });
}

pub(crate) fn rotation(index: Index) -> Option<Rc<Rotation>> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());

    with_cache(|cache| {
        live(cache, oid, relfilenode)
            .and_then(|entry| entry.rotation.clone())
    })
}

/// Caches `rotation` as [`put_directory`] does a directory.
pub(crate) fn put_rotation(
    index: Index,
    rotation: Rc<Rotation>,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        if let Some(entry) = live(cache, oid, relfilenode) {
            entry.rotation = Some(rotation);
        }
    });
}

/// TEST-ONLY: whether anything is cached for `oid`.
#[cfg(feature = "pg_test")]
pub(crate) fn is_cached(oid: pg_sys::Oid) -> bool {
    with_cache(|cache| cache.contains_key(&oid))
}

/// Registers the eviction callback; once per backend (`_PG_init`).
pub(crate) fn init() {
    // SAFETY: `evict` matches `RelcacheCallbackFunction` and lives as
    // long as the library.
    unsafe {
        pg_sys::CacheRegisterRelcacheCallback(
            Some(evict),
            pg_sys::Datum::from(0),
        )
    }
}

/// The relcache callback: drops `relid`'s entry, or every entry for
/// `InvalidOid` (a cache reset). Must not raise.
unsafe extern "C-unwind" fn evict(
    _arg: pg_sys::Datum,
    relid: pg_sys::Oid,
) {
    // `try_with`: past the thread-locals' teardown at exit there is
    // nothing left to evict, and a panic here would abort.
    let evicted =
        CACHE.try_with(|cache| match cache.try_borrow_mut() {
            Ok(mut cache) => {
                if relid == pg_sys::InvalidOid {
                    cache.clear();
                } else {
                    cache.remove(&relid);
                }
                true
            }
            Err(_) => false,
        });

    if evicted == Ok(false) {
        let _ = FLUSH.try_with(|flush| flush.set(true));
    }
}

#[cfg(test)]
mod tests {
    use super::{Directory, INVALID_BLOCK, nan_last};
    use crate::engine::metric::{Metric, exact_distance};

    #[test]
    fn a_directory_too_large_to_allocate_is_an_error() {
        // 2^60 floats: past `isize::MAX` bytes, refused up front.
        assert!(
            Directory::try_with_capacity(
                1 << 20,
                1 << 20,
                1 << 40,
                0
            )
            .is_err()
        );
        assert!(Directory::try_with_capacity(8, 64, 4, 0).is_ok());
    }

    fn directory(
        centroids: &[Vec<f32>],
        empty: &[usize],
    ) -> Directory {
        let dim = centroids[0].len();
        let mut directory =
            Directory::try_with_capacity(dim, 64, centroids.len(), 0)
                .unwrap();
        for (i, c) in centroids.iter().enumerate() {
            let head = if empty.contains(&i) {
                INVALID_BLOCK
            } else {
                i as u32
            };
            directory.push(c.iter().copied(), head, 1, |_, _| ());
        }

        directory
    }

    /// Centroids of many norms, spread in direction.
    fn centroids(n: usize) -> Vec<Vec<f32>> {
        (0..n)
            .map(|i| {
                (0..19)
                    .map(|j| {
                        let x = ((i * 37 + j * 101) % 97) as f32;
                        (x / 48.0 - 1.0) * (1 + i % 5) as f32
                    })
                    .collect()
            })
            .collect()
    }

    /// Every count of live lists mod 4, with empty ones between.
    #[test]
    fn ranked_orders_the_live_lists_by_exact_distance() {
        let query: Vec<f32> =
            (0..19).map(|j| (j as f32 * 0.7).sin()).collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for n in 1..=13 {
                let centroids = centroids(n);
                let empty = [2, 5, 6];
                let got = directory(&centroids, &empty)
                    .ranked(metric, &query);
                let mut want: Vec<(usize, f32)> = (0..n)
                    .filter(|i| !empty.contains(i))
                    .map(|i| {
                        let c = &centroids[i];
                        (i, exact_distance(metric, &query, c))
                    })
                    .collect();
                want.sort_by(|a, b| a.1.total_cmp(&b.1));
                let order = |r: &[(usize, f32)]| -> Vec<usize> {
                    r.iter().map(|&(i, _)| i).collect()
                };
                assert_eq!(
                    order(&got),
                    order(&want),
                    "{metric:?}, {n} lists"
                );
                for ((_, g), (_, w)) in got.iter().zip(&want) {
                    assert!(
                        (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                        "{metric:?}, {n} lists: {g} for {w}"
                    );
                }
            }
        }
    }

    /// As `exact_distance` has it: a zero vector is at distance 1
    /// from everything, and a NaN ranks last.
    #[test]
    fn ranked_cosine_of_zero_and_overflowing_vectors() {
        let centroids = vec![
            vec![f32::MAX; 4],
            vec![0.0; 4],
            vec![1.0; 4],
            vec![-1.0; 4],
        ];
        let directory = directory(&centroids, &[]);
        let got = directory.ranked(Metric::Cosine, &[1.0; 4]);
        let order: Vec<usize> = got.iter().map(|r| r.0).collect();
        assert_eq!(order, [2, 1, 3, 0]);
        assert_eq!(got[1].1, 1.0);
        assert!(got[3].1.is_nan());
        assert!(
            directory
                .ranked(Metric::Cosine, &[0.0; 4])
                .iter()
                .take(3)
                .all(|r| r.1 == 1.0)
        );
    }

    /// Ties, NaNs of either sign and empty lists among them, cut at
    /// every place.
    #[test]
    fn ranked_first_is_the_start_of_the_whole_ranking() {
        let mut centroids = centroids(11);
        // Ties, and NaNs that tie, on both sides of some cuts.
        centroids.extend_from_within(..6);
        centroids.push(vec![f32::NAN; 19]);
        centroids.push(vec![-f32::NAN; 19]);
        centroids.push(vec![f32::NAN; 19]);
        let directory = directory(&centroids, &[2, 7, 12]);
        let query: Vec<f32> =
            (0..19).map(|j| (j as f32 * 0.7).sin()).collect();
        // By bits: a NaN is not equal to itself.
        let bits = |r: &[(usize, f32)]| -> Vec<(usize, u32)> {
            r.iter().map(|&(i, d)| (i, d.to_bits())).collect()
        };

        assert_eq!(directory.n_live(), 17);
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            // The sort `ranked` is documented as, spelled out.
            let mut whole = directory.ranked(metric, &query);
            whole.sort_by_key(|r| r.0);
            whole.sort_by(|a, b| nan_last(a.1, b.1));
            assert_eq!(whole.len(), 17);
            for keep in (0..=18).chain([usize::MAX]) {
                let got =
                    directory.ranked_first(metric, &query, keep);
                assert_eq!(
                    bits(&got),
                    bits(&whole[..keep.min(17)]),
                    "{metric:?}, the first {keep}"
                );
            }
        }
    }

    /// What `nearest` must find: the first live entry at the least
    /// exact distance, a NaN last.
    fn nearest_one_by_one(
        centroids: &[Vec<f32>],
        empty: &[usize],
        metric: Metric,
        vector: &[f32],
    ) -> Option<usize> {
        let mut best: Option<(usize, f32)> = None;
        for (i, c) in centroids.iter().enumerate() {
            let d = exact_distance(metric, vector, c);
            let nearer = best.is_none_or(|(_, b)| {
                match (d.is_nan(), b.is_nan()) {
                    (false, true) => true,
                    (true, false) => false,
                    _ => d.total_cmp(&b).is_lt(),
                }
            });
            if !empty.contains(&i) && nearer {
                best = Some((i, d));
            }
        }

        best.map(|(i, _)| i)
    }

    /// Pseudo-random centroids of `dim` dimensions about `offset`,
    /// every seventh a copy of the one before it (a tie).
    fn scattered(
        n: usize,
        dim: usize,
        offset: f32,
    ) -> Vec<Vec<f32>> {
        let mut state = 0x9E37_79B9u32;
        let mut next = move || {
            state = state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        let mut out: Vec<Vec<f32>> = Vec::new();
        for i in 0..n {
            let c = match out.last() {
                Some(last) if i % 7 == 6 => last.clone(),
                _ => (0..dim).map(|_| offset + next()).collect(),
            };
            out.push(c);
        }

        out
    }

    /// Each metric and the one its lists are placed by, written
    /// out: an inner product's lists are L2's.
    const PARTITIONS: [(Metric, Metric); 3] = [
        (Metric::L2, Metric::L2),
        (Metric::Cosine, Metric::Cosine),
        (Metric::Ip, Metric::L2),
    ];

    /// Every count of live lists mod 4, ties, empty lists, and
    /// data far from the origin, where the keys round by more than
    /// the distances differ. By each metric's partition
    /// ([`PARTITIONS`]).
    #[test]
    fn nearest_is_the_one_by_one_nearest() {
        for (metric, by) in PARTITIONS {
            for dim in [3, 40, 157] {
                for offset in [0.0, 30.0, 1000.0] {
                    for n in [1, 2, 3, 4, 5, 8, 13, 66] {
                        let centroids = scattered(n, dim, offset);
                        let empty: &[usize] = if n > 7 {
                            &[0, 2, 5, 6]
                        } else {
                            &[]
                        };
                        let directory = directory(&centroids, empty);
                        // Near each centroid, and a centroid itself.
                        for at in 0..n {
                            let mut v = centroids[at].clone();
                            for bump in [0.0, 0.3, -0.7] {
                                v[at % dim] += bump;
                                assert_eq!(
                                    directory.nearest(metric, &v),
                                    nearest_one_by_one(
                                        &centroids, empty, by, &v
                                    ),
                                    "{metric:?}, {dim}-d about \
                                     {offset}, {n} lists, at {at} \
                                     + {bump}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Zero and overflowing centroids and vectors, and NaN
    /// distances: whatever the keys make of them, the exact
    /// distance decides.
    #[test]
    fn nearest_of_zero_and_overflowing_vectors() {
        let centroids = vec![
            vec![f32::MAX; 4],
            vec![0.0; 4],
            vec![3e19; 4],
            vec![1.0, 2.0, 3.0, 4.0],
            vec![-1.0; 4],
            vec![f32::NAN; 4],
            vec![0.0; 4],
            vec![1e-21, 2e-21, -1e-21, 3e-21],
            vec![1e-30, 0.0, 0.0, 1e-30],
        ];
        let vectors = [
            [0.0; 4],
            [1.0; 4],
            [-2.0, 1.0, 0.0, 0.5],
            [3e19; 4],
            [2.9e19, 3e19, 3e19, 3.1e19],
            [f32::MAX; 4],
            // Squared norms that underflow, to zero and not quite.
            [1e-30; 4],
            [1e-21, 0.0, -2e-21, 1e-22],
        ];
        for (metric, by) in PARTITIONS {
            for empty in [&[][..], &[1], &[3, 4], &[0, 1, 2, 3, 4]] {
                let directory = directory(&centroids, empty);
                for v in &vectors {
                    assert_eq!(
                        directory.nearest(metric, v),
                        nearest_one_by_one(&centroids, empty, by, v),
                        "{metric:?}, empty {empty:?}, {v:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn nearest_of_no_live_list_is_none() {
        let centroids = scattered(5, 8, 0.0);
        let directory = directory(&centroids, &[0, 1, 2, 3, 4]);
        assert_eq!(directory.nearest(Metric::L2, &[0.5; 8]), None);
    }

    /// x86 arithmetic makes NaNs with the sign bit set, which
    /// `total_cmp` alone would rank first.
    #[test]
    fn ranked_puts_a_nan_of_either_sign_last() {
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for nan in [f32::NAN, -f32::NAN] {
                let centroids =
                    [vec![nan; 4], vec![1.0; 4], vec![2.0; 4]];
                let got = directory(&centroids, &[])
                    .ranked(metric, &[1.0; 4]);
                assert_eq!(got[2].0, 0, "{metric:?}: {got:?}");
                assert!(got[2].1.is_nan());
            }
        }
    }

    /// Enough of them that an unstable sort would reorder some.
    #[test]
    fn ranked_keeps_tied_lists_in_entry_order() {
        let centroids: Vec<Vec<f32>> = (0..101)
            .map(|i| vec![1.0, (i % 3) as f32, 0.5])
            .collect();

        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            let got = directory(&centroids, &[])
                .ranked(metric, &[1.0, 0.0, 0.0]);
            assert!(
                got.windows(2).all(|w| w[0].1 < w[1].1
                    || (w[0].1 == w[1].1 && w[0].0 < w[1].0)),
                "{metric:?}: {got:?}"
            );
        }
    }
}
