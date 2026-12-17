//! The backend's cache of each index's metapage and centroid
//! directory: read once per relcache lifetime, not once per call.
//!
//! Owned by Rust and refcounted, so nothing a scan holds can dangle:
//! an invalidation processed mid-scan (the first lock a backend takes
//! on a relation, a TOAST fetch among them) only drops the map's
//! reference. Entries go with the relcache entry they shadow: a
//! relcache callback evicts them, and each is keyed to its
//! relfilenode besides, so a rebuild is never served the old
//! directory.
//!
//! Staleness: the metapage and the directory change only through a
//! rebuild (VACUUM rewrites list records in place, `aminsert`
//! appends to list chains and never touches the directory), and a
//! rebuild swaps the relfilenode. The one metapage field inserts do
//! change, `inserted_since_build`, is advisory through this cache
//! ([`MetaPage::inserted_since_build`]).

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use pgrx::pg_sys;

use super::{
    blockscan::nan_last,
    buffer::Index,
    distance,
    metapage::{INVALID_BLOCK, MetaPage},
    metric::{Metric, exact_distance, l2_norm},
};

/// An index's centroid directory: per entry the centroid, its norm,
/// its list's first block and the rotated centroid `P^T c` the
/// per-list query prep subtracts.
pub(crate) struct Directory {
    dim: usize,
    padded: usize,
    centroids: Vec<f32>,
    /// Each centroid's Euclidean norm.
    norms: Vec<f32>,
    heads: Vec<u32>,
    rotated: Vec<f32>,
}

impl Directory {
    /// An empty directory of room for `n` entries.
    /// Room for `n` entries; `Err` rather than an abort when the
    /// allocator refuses.
    pub(crate) fn try_with_capacity(
        dim: usize,
        padded: usize,
        n: usize,
    ) -> Result<Self, std::collections::TryReserveError> {
        let mut directory = Directory {
            dim,
            padded,
            centroids: Vec::new(),
            norms: Vec::new(),
            heads: Vec::new(),
            rotated: Vec::new(),
        };
        directory.centroids.try_reserve_exact(n * dim)?;
        directory.norms.try_reserve_exact(n)?;
        directory.heads.try_reserve_exact(n)?;
        directory.rotated.try_reserve_exact(n * padded)?;

        Ok(directory)
    }

    pub(crate) fn push(
        &mut self,
        centroid: impl IntoIterator<Item = f32>,
        head: u32,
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

    /// The entries with a non-empty list and their distance to
    /// `query`, nearest first (ties by entry, a NaN last). Empty
    /// lists go before ranking: a probe slot spent on one returns
    /// nothing, and at `nprobe = 1` would return no rows at all.
    pub(crate) fn ranked(
        &self,
        metric: Metric,
        query: &[f32],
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
        ranked.sort_by(|a, b| nan_last(a.1, b.1));

        ranked
    }
}

struct Entry {
    relfilenode: pg_sys::RelFileNumber,
    meta: MetaPage,
    directory: Option<Rc<Directory>>,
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

/// Caches `meta` for `index`, dropping a directory of an older
/// relfilenode.
pub(crate) fn put_meta(
    index: Index,
    meta: MetaPage,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        cache.insert(
            oid,
            Entry {
                relfilenode,
                meta,
                directory: None,
            },
        )
    });
}

pub(crate) fn directory(index: Index) -> Option<Rc<Directory>> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());

    with_cache(|cache| {
        live(cache, oid, relfilenode)
            .and_then(|entry| entry.directory.clone())
    })
}

/// Caches `directory` with `index`'s metapage entry, if that is still
/// there (an invalidation may have dropped it while the directory was
/// read).
pub(crate) fn put_directory(
    index: Index,
    directory: Rc<Directory>,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        if let Some(entry) = live(cache, oid, relfilenode) {
            entry.directory = Some(directory);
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
    use super::{Directory, INVALID_BLOCK};
    use crate::engine::metric::{Metric, exact_distance};

    #[test]
    fn a_directory_too_large_to_allocate_is_an_error() {
        // 2^60 floats: past `isize::MAX` bytes, refused up front.
        assert!(
            Directory::try_with_capacity(1 << 20, 1 << 20, 1 << 40)
                .is_err()
        );
        assert!(Directory::try_with_capacity(8, 64, 4).is_ok());
    }

    fn directory(
        centroids: &[Vec<f32>],
        empty: &[usize],
    ) -> Directory {
        let dim = centroids[0].len();
        let mut directory =
            Directory::try_with_capacity(dim, 64, centroids.len())
                .unwrap();
        for (i, c) in centroids.iter().enumerate() {
            let head = if empty.contains(&i) {
                INVALID_BLOCK
            } else {
                i as u32
            };
            directory.push(c.iter().copied(), head, |_, _| ());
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
