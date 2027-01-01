//! The backend's cache of each index's metapage, centroid directory
//! and rotation: read or built once per relcache lifetime and
//! metapage generation (a split, a rewrite or new groups reload the
//! directory; the rotation survives), not once per call.
//!
//! Owned by Rust and refcounted, so nothing a scan holds can dangle:
//! an invalidation processed mid-scan (the first lock a backend takes
//! on a relation, a TOAST fetch among them) only drops the map's
//! reference. Entries go with the relcache entry they shadow: a
//! relcache callback evicts them, and each is keyed to its
//! relfilenode besides, so a rebuild is never served the old
//! directory. A large directory is in memory the sessions share
//! (`engine::shared`), and this cache holds this session's mapping
//! of it.
//!
//! Staleness: the metapage and the directory change through a
//! rebuild, which swaps the relfilenode, and a split or a rewrite
//! (`engine::split`) or new groups (`engine::regroup`), which bump
//! the metapage's generation in the record that changes the
//! directory, as a new calibration does (`engine::recalibrate`):
//! `metapage::read` checks that word on every call and replaces the
//! entry when it moved, and keeps the directory only for the next one
//! to copy from. VACUUM rewrites list records in place, and
//! `aminsert` appends to list chains and never touches the directory
//! on disk; in the cached one it keeps where each list ended, a hint
//! it checks ([`Directory::tail_hint`]).
//! The rotation is a function of the metapage's seed and dimension,
//! so a new generation keeps it. The one metapage field inserts do
//! change, `inserted_since_build`, is
//! advisory through this cache ([`MetaPage::inserted_since_build`]).

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ops::Range,
    rc::Rc,
};

use pgrx::pg_sys;

use super::{
    blockscan::nan_last,
    buffer::Index,
    chain::ChainRef,
    distance, groups,
    metapage::{INVALID_BLOCK, MetaPage},
    metric::{Metric, exact_distance, l2_norm},
    pages::{Packed, unpacked_by},
    rotation::Rotation,
};

/// Which lists come first in a query's ranking
/// ([`Directory::ranked_first`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ranking {
    /// The nearest, every list compared.
    Every,
    /// Those of the [`groups::RANKED`] nearest groups, nearest first,
    /// then the others. A scan that wants no more lists than the
    /// first hold compares no others. The order does not depend on
    /// how many it wants, so calibration can take what a small probe
    /// count reads for the start of what a larger one does.
    ByGroups,
}

/// The groups [`Ranking::ByGroups`] ranks first.
pub(crate) fn ranked_groups() -> usize {
    #[cfg(feature = "pg_test")]
    if let Some(groups) = TEST_RANKED_GROUPS.with(Cell::get) {
        return groups;
    }

    groups::RANKED
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: [`ranked_groups`], for an index of few groups.
    pub(crate) static TEST_RANKED_GROUPS: Cell<Option<usize>> =
        const { Cell::new(None) };
}

/// The first `keep` of `found`, nearest first (ties by number, a NaN
/// last). Only those are sorted: a scan probes few of an index's
/// lists, and sorting them all takes longer than the distances at 128
/// dimensions.
pub(crate) fn nearest_first(
    mut found: Vec<(usize, f32)>,
    keep: usize,
) -> Vec<(usize, f32)> {
    // A total order, so the cut keeps what a whole sort would.
    let nearer = |a: &(usize, f32), b: &(usize, f32)| {
        nan_last(a.1, b.1).then(a.0.cmp(&b.0))
    };
    if keep < found.len() {
        found.select_nth_unstable_by(keep, nearer);
        found.truncate(keep);
    }
    found.sort_unstable_by(nearer);

    found
}

/// How much a [`Directory`] holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) dim: usize,
    /// The floats of a rotated centroid.
    pub(crate) padded: usize,
    pub(crate) lists: usize,
    pub(crate) groups: usize,
}

impl Shape {
    /// The `f32`s and the `u32`s a directory takes ([`Places`]);
    /// `None` past `usize`.
    pub(crate) fn words(&self) -> Option<(usize, usize)> {
        // The centroid, its norm and its rotated copy's scale.
        let values_each = self.dim.checked_add(2)?;
        let lists = values_each.checked_mul(self.lists)?;
        let groups =
            self.dim.checked_add(1)?.checked_mul(self.groups)?;
        // The first block, chain id and rotated centroid.
        let numbers_each = self.rotated_words().checked_add(2)?;
        let numbers = numbers_each
            .checked_mul(self.lists)?
            .checked_add(self.groups)?;

        Some((lists.checked_add(groups)?, numbers))
    }

    /// The `u32`s a rotated centroid's E3M4s take, two a float.
    fn rotated_words(&self) -> usize {
        self.padded.div_ceil(2)
    }

    pub(crate) fn bytes(&self) -> Option<usize> {
        let (values, numbers) = self.words()?;

        values.checked_add(numbers)?.checked_mul(size_of::<u32>())
    }

    fn places(&self) -> Places {
        let Shape {
            dim, lists, groups, ..
        } = *self;
        let center_norms = groups * dim;
        let centroids = center_norms + groups;
        let norms = centroids + lists * dim;

        Places {
            center_norms,
            centroids,
            norms,
            scales: norms + lists,
            heads: groups,
            chains: groups + lists,
            rotated: groups + 2 * lists,
        }
    }
}

/// Where a [`Directory`]'s arrays begin: among the `f32`s the
/// centers, their norms, the centroids, their norms and the rotated
/// centroids' scales; among the `u32`s each group's first entry, each
/// list's first block and chain id, then the rotated centroids' E3M4s
/// ([`Packed`]). Not to change without the name of
/// `engine::shared`'s table (`a_segments_layout_is_its_tables`).
struct Places {
    center_norms: usize,
    centroids: usize,
    norms: usize,
    scales: usize,
    heads: usize,
    chains: usize,
    rotated: usize,
}

/// A [`Directory`]'s memory: [`Shape::words`] `f32`s and `u32`s, of
/// any value at first. A trait, so that a unit test links without the
/// Postgres calls behind the shared kind.
pub(crate) trait Words {
    fn read(&self) -> (&[f32], &[u32]);

    /// To write, before [`share`](Self::share).
    fn fill(&mut self) -> (&mut [f32], &mut [u32]);

    /// The directory is whole: other sessions may have it.
    fn share(&mut self);

    /// Whether it is in shared memory.
    fn is_shared(&self) -> bool;
}

/// Memory of this session's own.
struct Private {
    values: Vec<f32>,
    numbers: Vec<u32>,
}

impl Private {
    /// `None` when the allocator refuses.
    fn new(shape: &Shape) -> Option<Self> {
        let (n_values, n_numbers) = shape.words()?;
        let mut words = Private {
            values: Vec::new(),
            numbers: Vec::new(),
        };
        words.values.try_reserve_exact(n_values).ok()?;
        words.numbers.try_reserve_exact(n_numbers).ok()?;
        words.values.resize(n_values, 0.0);
        words.numbers.resize(n_numbers, 0);

        Some(words)
    }
}

impl Words for Private {
    fn read(&self) -> (&[f32], &[u32]) {
        (&self.values, &self.numbers)
    }

    fn fill(&mut self) -> (&mut [f32], &mut [u32]) {
        (&mut self.values, &mut self.numbers)
    }

    fn share(&mut self) {}

    fn is_shared(&self) -> bool {
        false
    }
}

/// Vectors of one dimension and their Euclidean norms.
struct Vectors<'a> {
    dim: usize,
    values: &'a [f32],
    norms: &'a [f32],
}

impl<'a> Vectors<'a> {
    fn at(
        &self,
        i: usize,
    ) -> &'a [f32] {
        &self.values[i * self.dim..(i + 1) * self.dim]
    }

    /// The distance to `query` of each of `among`.
    fn distances(
        &self,
        metric: Metric,
        query: &[f32],
        among: &[usize],
    ) -> Vec<(usize, f32)> {
        if metric != Metric::Cosine {
            return among
                .iter()
                .map(|&i| {
                    (i, exact_distance(metric, query, self.at(i)))
                })
                .collect();
        }
        // The query is loaded once for four vectors, and no norm is
        // recomputed.
        let norm = l2_norm(query);
        let mut found = Vec::with_capacity(among.len());
        for four in among.chunks(4) {
            // A short last chunk repeats its last entry.
            let vs = std::array::from_fn(|j| {
                self.at(four[j.min(four.len() - 1)])
            });
            let dots = distance::dot_four(query, vs);
            for (&i, ab) in four.iter().zip(dots) {
                let d =
                    distance::cosine_from(ab, norm, self.norms[i]);
                found.push((i, d));
            }
        }

        found
    }
}

/// Writes `vector` to `to`, which it fills, and its norm to `norm`.
fn put_vector(
    vector: impl IntoIterator<Item = f32>,
    to: &mut [f32],
    norm: &mut f32,
) {
    let mut vector = vector.into_iter();
    for slot in to.iter_mut() {
        *slot = vector.next().expect(
            "pg_cubelet: a directory entry of another dimension",
        ); // internal
    }
    assert!(
        vector.next().is_none(),
        "pg_cubelet: a directory entry of another dimension"
    ); // internal
    *norm = l2_norm(to);
}

/// An index's centroid directory: per entry the centroid, its norm,
/// its list's first block and chain id, and the rotated centroid `P^T
/// c` the per-list query prep subtracts, as E3M4s; and the groups
/// the entries lie in, a center and a first entry each.
pub(crate) struct Directory {
    shape: Shape,
    words: Box<dyn Words>,
    /// Of `shape.lists`, those pushed.
    entries: usize,
    /// Of `shape.groups`, the centers pushed and the groups opened.
    centers: usize,
    opened: usize,
    /// Each list's last page as this backend's last insert into it
    /// left it, `INVALID_BLOCK` before one: where the next starts
    /// (`engine::insert`). Others may have extended the list since.
    tails: Vec<Cell<pg_sys::BlockNumber>>,
    /// The metapage generation it was read at, which its
    /// [`ChainRef`]s carry.
    generation: u32,
}

impl Directory {
    /// An empty directory with room for `shape` in this session's
    /// memory, to be read at metapage generation `generation`; `None`
    /// rather than an abort when the allocator refuses.
    pub(crate) fn private(
        shape: Shape,
        generation: u32,
    ) -> Option<Self> {
        #[cfg(feature = "pg_test")]
        if TEST_NO_MEMORY.take() {
            return None;
        }
        let words = Private::new(&shape)?;

        Directory::empty(shape, Box::new(words), generation)
    }

    /// An empty directory in `words`, of `shape`; `None` as
    /// [`private`](Self::private).
    pub(crate) fn empty(
        shape: Shape,
        words: Box<dyn Words>,
        generation: u32,
    ) -> Option<Self> {
        let mut tails = Vec::new();
        tails.try_reserve_exact(shape.lists).ok()?;
        tails.resize(shape.lists, Cell::new(INVALID_BLOCK));

        Some(Directory {
            shape,
            words,
            entries: 0,
            centers: 0,
            opened: 0,
            tails,
            generation,
        })
    }

    /// The directory another session read into `words`; `None` as
    /// [`private`](Self::private).
    pub(crate) fn whole(
        shape: Shape,
        words: Box<dyn Words>,
        generation: u32,
    ) -> Option<Self> {
        Some(Directory {
            entries: shape.lists,
            centers: shape.groups,
            opened: shape.groups,
            ..Directory::empty(shape, words, generation)?
        })
    }

    /// Lets other sessions have it, if its memory is shared: every
    /// entry and group is pushed.
    pub(crate) fn share(&mut self) {
        assert!(
            self.entries == self.shape.lists
                && self.opened == self.shape.groups,
            "pg_cubelet: a directory shared before it is whole"
        ); // internal
        self.words.share();
    }

    /// Whether it takes shared memory.
    pub(crate) fn is_shared(&self) -> bool {
        self.words.is_shared()
    }

    /// The next group's center.
    pub(crate) fn push_center(
        &mut self,
        center: impl IntoIterator<Item = f32>,
    ) {
        let (dim, i) = (self.shape.dim, self.centers);
        let places = self.shape.places();
        let (values, _) = self.words.fill();
        let (centers, rest) =
            values.split_at_mut(places.center_norms);
        put_vector(
            center,
            &mut centers[i * dim..(i + 1) * dim],
            &mut rest[i],
        );
        self.centers += 1;
    }

    /// Begins the next group, of the centers pushed: the entries
    /// pushed from here on are its.
    pub(crate) fn open_group(&mut self) {
        assert!(
            self.opened < self.centers,
            "pg_cubelet: a group without a center"
        ); // internal
        self.words.fill().1[self.opened] = self.entries as u32;
        self.opened += 1;
    }

    /// Entry `j` of `old`, a directory of the same dimension, as the
    /// next one.
    pub(crate) fn push_from(
        &mut self,
        old: &Directory,
        j: usize,
    ) {
        let i = self.entries;
        let Shape { dim, lists, .. } = self.shape;
        assert!(
            i < lists && dim == old.shape.dim,
            "pg_cubelet: a directory entry without a place"
        ); // internal
        let words = self.shape.rotated_words();
        let (to, from) = (self.shape.places(), old.shape.places());
        let (values, numbers) = self.words.fill();
        let (old_values, old_numbers) = old.words.read();
        values[to.centroids + i * dim..][..dim].copy_from_slice(
            &old_values[from.centroids + j * dim..][..dim],
        );
        values[to.norms + i] = old_values[from.norms + j];
        values[to.scales + i] = old_values[from.scales + j];
        numbers[to.rotated + i * words..][..words].copy_from_slice(
            &old_numbers[from.rotated + j * words..][..words],
        );
        numbers[to.heads + i] = old_numbers[from.heads + j];
        numbers[to.chains + i] = old_numbers[from.chains + j];
        self.entries += 1;
    }

    pub(crate) fn push(
        &mut self,
        centroid: impl IntoIterator<Item = f32>,
        head: u32,
        chain_id: u32,
        rotate: impl FnOnce(&[f32], &mut [f32]),
    ) {
        let i = self.entries;
        assert!(
            i < self.shape.lists,
            "pg_cubelet: a directory of more lists than it has room \
             for"
        ); // internal
        let Shape { dim, padded, .. } = self.shape;
        let words = self.shape.rotated_words();
        let places = self.shape.places();
        let (values, numbers) = self.words.fill();
        let (before, scales) = values.split_at_mut(places.scales);
        let (vectors, norms) = before.split_at_mut(places.norms);
        let centroid_to =
            &mut vectors[places.centroids + i * dim..][..dim];
        put_vector(centroid, centroid_to, &mut norms[i]);
        let mut rotated = vec![0.0; padded];
        rotate(centroid_to, &mut rotated);
        let packed = Packed::of(&rotated);
        let (codes, scale) = packed.parts();
        scales[i] = scale;
        let to = &mut numbers[places.rotated + i * words..][..words];
        for (to, codes) in to.iter_mut().zip(codes.as_chunks().0) {
            *to = u32::from_ne_bytes(*codes);
        }
        numbers[places.heads + i] = head;
        numbers[places.chains + i] = chain_id;
        self.entries += 1;
    }

    fn centroids(&self) -> Vectors<'_> {
        let places = self.shape.places();
        let (values, _) = self.words.read();

        Vectors {
            dim: self.shape.dim,
            values: &values[places.centroids..places.norms],
            norms: &values[places.norms..places.scales],
        }
    }

    fn centers(&self) -> Vectors<'_> {
        let places = self.shape.places();
        let (values, _) = self.words.read();

        Vectors {
            dim: self.shape.dim,
            values: &values[..places.center_norms],
            norms: &values[places.center_norms..places.centroids],
        }
    }

    /// Each group's first entry.
    fn starts(&self) -> &[u32] {
        &self.words.read().1[..self.opened]
    }

    /// Each entry's list's first block.
    fn heads(&self) -> &[u32] {
        let from = self.shape.places().heads;

        &self.words.read().1[from..from + self.entries]
    }

    pub(crate) fn n_entries(&self) -> usize {
        self.entries
    }

    /// How many entries each group has.
    pub(crate) fn group_sizes(&self) -> Vec<usize> {
        (0..self.opened)
            .map(|group| self.entries_of(group).len())
            .collect()
    }

    /// Group `group`'s entries.
    fn entries_of(
        &self,
        group: usize,
    ) -> Range<usize> {
        let starts = self.starts();
        let end = starts.get(group + 1).map(|&end| end as usize);

        starts[group] as usize..end.unwrap_or(self.entries)
    }

    pub(crate) fn centroid(
        &self,
        i: usize,
    ) -> &[f32] {
        self.centroids().at(i)
    }

    /// Entry `i`'s rotated centroid, `D` floats, typically a 6,000th
    /// of its length off (`pages::Packed`): far less than the query's
    /// own rounding (`rabitq::prepare_query`), unless the list is far
    /// from the origin for its width.
    pub(crate) fn rotated(
        &self,
        i: usize,
    ) -> Vec<f32> {
        let words = self.shape.rotated_words();
        let places = self.shape.places();
        let (values, numbers) = self.words.read();
        let codes = &numbers[places.rotated + i * words..][..words];
        // SAFETY: any four bytes of a `u32` are `u8`s, as `push`
        // wrote them.
        let (_, codes, _) = unsafe { codes.align_to::<u8>() };

        unpacked_by(codes, values[places.scales + i])
    }

    /// The first block of entry `i`'s list, `INVALID_BLOCK` if empty.
    pub(crate) fn list_head(
        &self,
        i: usize,
    ) -> pg_sys::BlockNumber {
        self.heads()[i]
    }

    /// How many entries have a non-empty list.
    pub(crate) fn n_live(&self) -> usize {
        self.heads().iter().filter(|&&h| h != INVALID_BLOCK).count()
    }

    /// The chain id entry `i`'s pages carry (`pages` module docs).
    pub(crate) fn chain_id(
        &self,
        i: usize,
    ) -> u32 {
        self.words.read().1[self.shape.places().chains + i]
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

    /// The entry whose list's chain has id `id`.
    pub(crate) fn entry_of(
        &self,
        id: u32,
    ) -> Option<usize> {
        let from = self.shape.places().chains;

        self.words.read().1[from..from + self.entries]
            .iter()
            .position(|&chain| chain == id)
    }

    /// Entry `i`'s chain.
    pub(crate) fn chain(
        &self,
        i: usize,
    ) -> ChainRef {
        ChainRef {
            head: self.list_head(i),
            id: self.chain_id(i),
            generation: self.generation,
        }
    }

    /// Every entry with a non-empty list and its distance to
    /// `query`, nearest first.
    pub(crate) fn ranked(
        &self,
        metric: Metric,
        query: &[f32],
    ) -> Vec<(usize, f32)> {
        self.ranked_first(Ranking::Every, metric, query, usize::MAX)
    }

    /// The first `keep` entries with a non-empty list in `ranking`'s
    /// order, and their distance to `query`. Empty lists go before
    /// ranking: a probe slot spent on one returns nothing, and at
    /// `nprobe = 1` would return no rows at all.
    pub(crate) fn ranked_first(
        &self,
        ranking: Ranking,
        metric: Metric,
        query: &[f32],
        keep: usize,
    ) -> Vec<(usize, f32)> {
        let n_groups = match ranking {
            Ranking::Every => usize::MAX,
            Ranking::ByGroups => ranked_groups(),
        };

        self.ranked_from(n_groups, metric, query, keep)
    }

    /// [`ranked_first`](Self::ranked_first) with the lists of the
    /// `n_groups` nearest groups first.
    fn ranked_from(
        &self,
        n_groups: usize,
        metric: Metric,
        query: &[f32],
        keep: usize,
    ) -> Vec<(usize, f32)> {
        let rank = |lists: Vec<usize>, keep| {
            nearest_first(
                self.centroids().distances(metric, query, &lists),
                keep,
            )
        };
        let Some((near, far)) =
            self.nearest_groups(n_groups, metric, query)
        else {
            return rank(self.live(0..self.n_entries()), keep);
        };
        let mut ranked = rank(self.live_in(&near), keep);
        let missing = keep.saturating_sub(ranked.len());
        if missing > 0 {
            ranked.extend(rank(self.live_in(&far), missing));
        }

        ranked
    }

    /// The `n` groups with the centers nearest to `query`, and the
    /// others; `None` where that is every group.
    fn nearest_groups(
        &self,
        n: usize,
        metric: Metric,
        query: &[f32],
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        if self.opened <= n {
            return None;
        }
        let groups: Vec<usize> = (0..self.opened).collect();
        let near: Vec<usize> = nearest_first(
            self.centers().distances(metric, query, &groups),
            n,
        )
        .into_iter()
        .map(|(group, _)| group)
        .collect();
        let far = groups
            .into_iter()
            .filter(|group| !near.contains(group))
            .collect();

        Some((near, far))
    }

    /// The entries of `among` with a non-empty list.
    fn live(
        &self,
        among: impl Iterator<Item = usize>,
    ) -> Vec<usize> {
        let heads = self.heads();

        among.filter(|&i| heads[i] != INVALID_BLOCK).collect()
    }

    /// Those of `groups`.
    fn live_in(
        &self,
        groups: &[usize],
    ) -> Vec<usize> {
        self.live(groups.iter().flat_map(|&g| self.entries_of(g)))
    }

    /// The list a row goes to: the nearest
    /// ([`nearest_of`](Self::nearest_of)) of its
    /// [`groups::SEARCHED`] nearest groups, as a build assigns it.
    /// `None` if every list is empty.
    pub(crate) fn nearest(
        &self,
        metric: Metric,
        vector: &[f32],
    ) -> Option<usize> {
        let partition = metric.partition();
        let lists = self
            .nearest_groups(groups::SEARCHED, partition, vector)
            .map(|(mut near, _)| {
                // A tie goes to the lower list, as a build's.
                near.sort_unstable();

                self.live_in(&near)
            })
            .filter(|lists| !lists.is_empty())
            .unwrap_or_else(|| self.live(0..self.n_entries()));

        self.nearest_of(lists, metric, vector)
    }

    /// The entry of `live` nearest to `vector` by
    /// [`exact_distance`] under `metric`'s [`Metric::partition`]
    /// (ties to the first; one at a NaN distance only if every one
    /// is), found fast; `None` if there is none.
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
    fn nearest_of(
        &self,
        live: Vec<usize>,
        metric: Metric,
        vector: &[f32],
    ) -> Option<usize> {
        let metric = metric.partition();
        let centroids = self.centroids();
        let per_scale = distance::key_error_per_scale(centroids.dim);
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
                centroids.at(four[j.min(four.len() - 1)])
            });
            let dots = distance::dot_four(vector, cs);
            for (&i, dot) in four.iter().zip(dots) {
                let n = centroids.norms[i];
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
            let d = exact_distance(metric, vector, centroids.at(i));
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
    /// One of another generation, most of which the next has too
    /// ([`take_previous`]).
    previous: Option<Rc<Directory>>,
    rotation: Option<Rc<Rotation>>,
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: the allocator refuses the next
    /// [`Directory::private`].
    pub(crate) static TEST_NO_MEMORY: Cell<bool> =
        const { Cell::new(false) };
}

thread_local! {
    static CACHE: RefCell<HashMap<pg_sys::Oid, Entry>> =
        RefCell::new(HashMap::new());
    /// Set when an invalidation found the map borrowed: the next
    /// access drops everything.
    static FLUSH: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` on the map. Nothing in here calls into Postgres, so no
/// invalidation can arrive while it is borrowed, but the detach of a
/// shared directory let go of, which takes none in.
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

/// Caches `meta` for `index`. The directory of an older generation
/// is the previous one then; of an older relfilenode it goes, with
/// the rotation.
pub(crate) fn put_meta(
    index: Index,
    meta: MetaPage,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        let (previous, rotation) = live(cache, oid, relfilenode)
            .map_or((None, None), |old| {
                (
                    old.directory.take().or(old.previous.take()),
                    old.rotation.take(),
                )
            });
        cache.insert(
            oid,
            Entry {
                relfilenode,
                meta,
                directory: None,
                previous,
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
/// still there (an invalidation may have come while the directory was
/// read); as the previous one if the metapage's generation is
/// another: it moved since, or the directory was shared before.
pub(crate) fn put_directory(
    index: Index,
    directory: Rc<Directory>,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        let Some(entry) = live(cache, oid, relfilenode) else {
            return;
        };
        if entry.meta.generation == directory.generation {
            entry.directory = Some(directory);
        } else {
            entry.previous = Some(directory);
        }
    });
}

/// `index`'s directory of another generation, no longer cached.
pub(crate) fn take_previous(index: Index) -> Option<Rc<Directory>> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());

    with_cache(|cache| {
        live(cache, oid, relfilenode)
            .and_then(|entry| entry.previous.take())
    })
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
/// `InvalidOid` (a cache reset). Must not raise: the detach of a
/// shared directory only warns.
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
    use super::{
        Directory, INVALID_BLOCK, Places, Ranking, Shape, nan_last,
    };
    use crate::engine::{
        groups::SEARCHED,
        metric::{Metric, exact_distance},
    };

    /// One group: not opened, it is not there.
    fn shape(
        dim: usize,
        padded: usize,
        lists: usize,
    ) -> Shape {
        Shape {
            dim,
            padded,
            lists,
            groups: 1,
        }
    }

    /// Sessions of two versions of the library can share a segment.
    #[test]
    fn a_segments_layout_is_its_tables() {
        let shape = Shape {
            dim: 3,
            padded: 4,
            lists: 5,
            groups: 2,
        };
        let Places {
            center_norms,
            centroids,
            norms,
            scales,
            heads,
            chains,
            rotated,
        } = shape.places();

        assert_eq!(
            [center_norms, centroids, norms, scales],
            [6, 8, 23, 28],
            "give engine::shared's TABLE_NAME a new version"
        );
        assert_eq!(
            [heads, chains, rotated],
            [2, 7, 12],
            "give engine::shared's TABLE_NAME a new version"
        );
        assert_eq!(shape.words(), Some((33, 22)), "to the last word");
    }

    #[test]
    fn a_directory_too_large_to_allocate_is_an_error() {
        // 2^60 floats: past `isize::MAX` bytes, refused up front.
        assert!(
            Directory::private(shape(1 << 20, 1 << 20, 1 << 40), 0)
                .is_none()
        );
        // Past `usize`.
        assert!(
            Directory::private(shape(1 << 32, 64, 1 << 32), 0)
                .is_none()
        );
        assert!(Directory::private(shape(8, 64, 4), 0).is_some());
    }

    fn directory(
        centroids: &[Vec<f32>],
        empty: &[usize],
    ) -> Directory {
        let dim = centroids[0].len();
        let mut directory =
            Directory::private(shape(dim, 64, centroids.len()), 0)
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
                let got = directory.ranked_first(
                    Ranking::Every,
                    metric,
                    &query,
                    keep,
                );
                assert_eq!(
                    bits(&got),
                    bits(&whole[..keep.min(17)]),
                    "{metric:?}, the first {keep}"
                );
            }
        }
    }

    /// [`directory`] with the entries in groups of `sizes`, each
    /// about its first centroid.
    fn in_groups(
        centroids: &[Vec<f32>],
        empty: &[usize],
        sizes: &[usize],
    ) -> Directory {
        let whole = directory(centroids, empty);
        let dim = centroids[0].len();
        let shape = Shape {
            groups: sizes.len(),
            ..shape(dim, 64, centroids.len())
        };
        let mut grouped = Directory::private(shape, 0).unwrap();
        let mut entries = 0..centroids.len();
        for &size in sizes {
            grouped.push_center(
                centroids[entries.start].iter().copied(),
            );
            grouped.open_group();
            for i in entries.by_ref().take(size) {
                grouped.push(
                    centroids[i].iter().copied(),
                    whole.list_head(i),
                    1,
                    |_, _| (),
                );
            }
        }
        assert_eq!(entries.len(), 0, "every entry is in a group");

        grouped
    }

    /// The groups of `sizes` by the exact distance of their centers
    /// ([`in_groups`]) to `query`, ties to the lower.
    fn groups_by_distance(
        centroids: &[Vec<f32>],
        sizes: &[usize],
        metric: Metric,
        query: &[f32],
    ) -> Vec<std::ops::Range<usize>> {
        let mut end = 0;
        let mut groups: Vec<_> = sizes
            .iter()
            .map(|size| {
                let start = end;
                end += size;
                let d =
                    exact_distance(metric, query, &centroids[start]);

                (d, start..end)
            })
            .collect();
        groups.sort_by(|a, b| nan_last(a.0, b.0));

        groups.into_iter().map(|(_, lists)| lists).collect()
    }

    /// The lists of the nearest groups by distance, then the others
    /// by distance, cut at every place: against the two sorts it
    /// stands for. The nearest group of the second query is empty.
    #[test]
    fn a_ranking_by_groups_has_the_nearest_groups_lists_first() {
        let centroids = centroids(41);
        let sizes = [1, 7, 2, 9, 3, 6, 8, 5];
        let empty = [0, 9, 30, 31, 40];
        let grouped = in_groups(&centroids, &empty, &sizes);
        let mut other = 0;
        for (metric, at) in [
            (Metric::L2, 12),
            (Metric::Cosine, 12),
            (Metric::Ip, 12),
            (Metric::L2, 0),
        ] {
            let query: Vec<f32> =
                centroids[at].iter().map(|x| x + 0.01).collect();
            let by_group = groups_by_distance(
                &centroids, &sizes, metric, &query,
            );
            let every = grouped.ranked(metric, &query);
            for groups in [1, 3, 7, 8, 9] {
                let first: Vec<usize> = by_group
                    .iter()
                    .take(groups)
                    .cloned()
                    .flatten()
                    .collect();
                let (near, far): (Vec<_>, Vec<_>) = every
                    .iter()
                    .copied()
                    .partition(|r| first.contains(&r.0));
                let want = [near, far].concat();
                other += usize::from(want != every);
                for keep in (0..=want.len()).chain([usize::MAX]) {
                    assert_eq!(
                        grouped.ranked_from(
                            groups, metric, &query, keep
                        ),
                        want[..keep.min(want.len())],
                        "{metric:?}, {groups} groups, first {keep}"
                    );
                }
            }
        }
        assert!(other > 6, "premise: another order {other} times");
    }

    /// A row goes to the nearest list of its nearest groups, though
    /// another is nearer; if those are all empty, to the nearest.
    #[test]
    fn nearest_is_among_the_nearest_groups() {
        let n = 3 * (SEARCHED + 9);
        let sizes = vec![3; SEARCHED + 9];
        let centroids = scattered(n, 24, 0.0);
        let rows = scattered(200, 24, 0.1);
        let mut elsewhere = 0;
        for (metric, by) in PARTITIONS {
            let grouped = in_groups(&centroids, &[4, 5], &sizes);
            for row in &rows {
                let first: Vec<usize> =
                    groups_by_distance(&centroids, &sizes, by, row)
                        .into_iter()
                        .take(SEARCHED)
                        .flatten()
                        .collect();
                let outside: Vec<usize> = (0..n)
                    .filter(|l| !first.contains(l))
                    .chain([4, 5])
                    .collect();
                let want =
                    nearest_one_by_one(&centroids, &outside, by, row);
                assert_eq!(grouped.nearest(metric, row), want);
                let every =
                    nearest_one_by_one(&centroids, &[4, 5], by, row);
                elsewhere += usize::from(want != every);
            }
            let live = n - 1;
            let empty: Vec<usize> = (0..live).collect();
            let one = in_groups(&centroids, &empty, &sizes);
            assert_eq!(
                one.nearest(metric, &centroids[0]),
                Some(live)
            );
        }
        assert!(elsewhere > 0, "premise: some rows miss the nearest");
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
