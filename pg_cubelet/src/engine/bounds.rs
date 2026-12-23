//! Lloyd's assignment without the comparisons that cannot change
//! it: the lists, to the bit, that comparing every centroid gives.
//! A row keeps one number, a lower bound of its distance to every
//! centroid but its own (Hamerly, "Making k-means Even Faster", SDM
//! 2010). By the triangle inequality a centroid that drifted less
//! than the bound exceeds the row's distance to its own is no
//! nearer than that. Hamerly tests the largest drift, for every
//! centroid at once, which almost never passes: with some ten rows
//! a list a few centroids move far in every iteration. Most soon
//! stand still, though, so the centroids are put in the order of
//! their drift, and a row is compared with those that drifted far
//! enough for it, the first few (of the moved ones only, as
//! Kaukoranta, Fränti and Nevalainen do, "A Fast Exact GLA Based on
//! Code Vector Activity Detection", IEEE Trans. Image Processing
//! 2000). A bound a centroid (Elkan, ICML 2003) would skip more,
//! but takes 4 GB for 100,000 rows and 10,000 lists.
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use std::thread;

use super::{
    distance,
    kmeans::{BLOCK_ROWS, Keyed, Sample},
    metric::{Metric, exact_distance},
};

/// Rows put in the order of their reach at a time: enough that
/// those of a block reach about as far, and little memory a worker.
const SORTED_ROWS: usize = 8_192;

/// More than what underflow in a sum of squares takes off a
/// distance.
const TINY: f64 = 1e-16;

/// The distance the bounds are kept in, one that has the triangle
/// inequality: for L2 the distance itself, for cosine the chord
/// between the unit vectors, `sqrt(2 (1 - cos))`. In `f64`, each
/// moved by more than the `f32` distance it comes from can be off,
/// the bounds' own rounding included.
#[derive(Clone, Copy)]
struct Chord {
    metric: Metric,
    /// At least four times the relative error of a sum of `dim`
    /// squares, twice the error of a cosine
    /// ([`distance::key_error_per_scale`]).
    err: f64,
}

impl Chord {
    fn new(
        metric: Metric,
        dim: usize,
    ) -> Self {
        Chord {
            metric: metric.partition(),
            err: f64::from(distance::key_error_per_scale(dim)),
        }
    }

    /// A centroid farther than this has a greater exact distance
    /// than `d`.
    fn most(
        self,
        d: f32,
    ) -> f64 {
        let d = f64::from(d);

        match self.metric {
            Metric::Cosine => (2.0 * (d + self.err)).sqrt(),
            _ => d * (1.0 + 2.0 * self.err) + TINY,
        }
    }

    /// A centroid of exact distance `d` or more is at least this
    /// far. An overflowed `d` says nothing.
    fn least(
        self,
        d: f32,
    ) -> f64 {
        if !d.is_finite() {
            return f64::NEG_INFINITY;
        }
        let d = f64::from(d);

        match self.metric {
            Metric::Cosine => (2.0 * (d - self.err)).max(0.0).sqrt(),
            _ => d * (1.0 - self.err) - TINY,
        }
    }

    /// Whether `row`'s distances bound anything. A cosine has no
    /// such error where the row's squared norm is near overflow or
    /// underflow, and none of a zero row.
    fn bounds(
        self,
        row: &[f32],
    ) -> bool {
        self.metric != Metric::Cosine
            || (1e-20..1e20).contains(&distance::dot(row, row))
    }

    /// The most a centroid moved, from `old` to `new`: infinite
    /// where that is not known.
    fn drift(
        self,
        old: &[f32],
        new: &[f32],
    ) -> f64 {
        let cosine = self.metric == Metric::Cosine;
        // K-means normalizes a cosine index's centroids, but for
        // one without a direction.
        let unit = |c: &[f32]| {
            let off = f64::from(distance::dot(c, c)) - 1.0;

            off.abs() <= self.err
        };
        if cosine && !(unit(old) && unit(new)) {
            return f64::INFINITY;
        }
        if old == new {
            return 0.0;
        }
        let d = f64::from(exact_distance(Metric::L2, old, new));
        // Each end is off the unit sphere by at most `err`.
        let off = if cosine {
            2.0 * self.err
        } else {
            0.0
        };
        let most = d * (1.0 + self.err) + off + TINY;

        if most.is_finite() {
            most
        } else {
            f64::INFINITY
        }
    }
}

/// What Lloyd's iterations keep from one assignment to the next.
pub(super) struct Bounds {
    chord: Chord,
    /// A row's least distance to every centroid but its own, before
    /// the drift since.
    least: Vec<f64>,
    /// How far each centroid moved since.
    drift: Vec<f64>,
}

impl Bounds {
    /// Nothing known of `rows` rows and `lists` centroids: the first
    /// assignment compares every centroid.
    pub(super) fn new(
        metric: Metric,
        dim: usize,
        rows: usize,
        lists: usize,
    ) -> Self {
        Bounds {
            chord: Chord::new(metric, dim),
            least: vec![f64::NEG_INFINITY; rows],
            drift: vec![f64::INFINITY; lists],
        }
    }

    /// Centroid `list` moved from `old` to `new`, once an
    /// assignment.
    pub(super) fn moved(
        &mut self,
        list: usize,
        old: &[f32],
        new: &[f32],
    ) {
        self.drift[list] = self.chord.drift(old, new);
    }

    /// Moves each of `sample`'s rows from its list in `assignment`
    /// to that of its nearest of `centroids`, by exact distance,
    /// ties to the lower list ([`Keyed::nearest_rows`]). Whether any
    /// row moved. A row's list and bound depend on no other row, so
    /// any split across threads gives the same.
    pub(super) fn assign<S: Sample + ?Sized>(
        &mut self,
        assignment: &mut [usize],
        sample: &S,
        centroids: &[Vec<f32>],
        dim: usize,
        parallelism: usize,
    ) -> bool {
        assert_eq!(assignment.len(), self.least.len()); // internal
        let mut order: Vec<usize> = (0..centroids.len()).collect();
        order.sort_by(|&a, &b| {
            self.drift[b].total_cmp(&self.drift[a])
        });
        let moved = Moved {
            chord: self.chord,
            drift: order.iter().map(|&c| self.drift[c]).collect(),
            keyed: Keyed::new(
                order.iter().map(|&c| &centroids[c][..]).collect(),
                self.chord.metric,
            ),
            order,
            centroids,
        };
        if parallelism <= 1 {
            return moved.assign(
                assignment,
                &mut self.least,
                sample,
                0,
                dim,
            );
        }
        let share = assignment.len().div_ceil(parallelism).max(1);

        thread::scope(|scope| {
            let workers: Vec<_> = assignment
                .chunks_mut(share)
                .zip(self.least.chunks_mut(share))
                .enumerate()
                .map(|(w, (lists, least))| {
                    let moved = &moved;
                    scope.spawn(move || {
                        moved.assign(
                            lists,
                            least,
                            sample,
                            w * share,
                            dim,
                        )
                    })
                })
                .collect();
            // Every worker is joined: no short circuit.
            workers.into_iter().fold(false, |any, worker| {
                any | worker.join().expect(
                    "pg_cubelet: k-means worker thread panicked",
                )
            })
        })
    }
}

/// The centroids, those that moved farthest first.
struct Moved<'a> {
    chord: Chord,
    /// Descending.
    drift: Vec<f64>,
    /// The list of each place in `drift` and `keyed`.
    order: Vec<usize>,
    keyed: Keyed<&'a [f32]>,
    /// By list.
    centroids: &'a [Vec<f32>],
}

/// A row to compare with the first `reach` centroids.
struct Reach {
    row: usize,
    reach: usize,
    /// The row's exact distance to its own centroid.
    own: f32,
}

impl Moved<'_> {
    /// How many centroids can be nearer than one at exact distance
    /// `own` to a row whose other centroids were `least` away.
    fn reach(
        &self,
        own: f32,
        least: f64,
    ) -> usize {
        let slack = least - self.chord.most(own);

        if slack.is_nan() {
            self.drift.len()
        } else {
            self.drift.partition_point(|&d| d >= slack)
        }
    }

    /// [`Bounds::assign`] for the rows from `first` on.
    fn assign<S: Sample + ?Sized>(
        &self,
        assignment: &mut [usize],
        least: &mut [f64],
        sample: &S,
        first: usize,
        dim: usize,
    ) -> bool {
        let mut any = false;
        let mut bufs: [Vec<f32>; BLOCK_ROWS] =
            std::array::from_fn(|_| vec![0f32; dim]);
        let mut left: Vec<Reach> = Vec::new();

        for (w, (lists, least)) in assignment
            .chunks_mut(SORTED_ROWS)
            .zip(least.chunks_mut(SORTED_ROWS))
            .enumerate()
        {
            let first = first + w * SORTED_ROWS;
            left.clear();
            for (at, (&list, least)) in
                lists.iter().zip(&mut *least).enumerate()
            {
                let row = sample.row(first + at, &mut bufs[0]);
                if !self.chord.bounds(row) {
                    *least = f64::NEG_INFINITY;
                }
                let own = self.exact(row, list);
                let reach = self.reach(own, *least);
                if reach == 0 {
                    *least -= self.drift[0];
                } else {
                    left.push(Reach {
                        row: at,
                        reach,
                        own,
                    });
                }
            }
            left.sort_by_key(|r| std::cmp::Reverse(r.reach));
            for block in left.chunks(BLOCK_ROWS) {
                let rows: Vec<&[f32]> = block
                    .iter()
                    .zip(&mut bufs)
                    .map(|(r, buf)| sample.row(first + r.row, buf))
                    .collect();
                any |= self.compare(&rows, block, lists, least);
            }
        }

        any
    }

    /// Moves the rows of `block` to their nearest centroids, each
    /// compared with its reach. Whether any row moved.
    fn compare(
        &self,
        rows: &[&[f32]],
        block: &[Reach],
        lists: &mut [usize],
        least: &mut [f64],
    ) -> bool {
        let mut any = false;
        let farthest = block[0].reach;

        self.keyed.each_keys(rows, farthest, |at, keys| {
            let Reach { row, reach, own } = block[at];
            let was = lists[row];
            let mut nearest = (own, was);
            let mut next: Option<f32> = None;
            keys.two_nearest(reach, |c| {
                let list = self.order[c];
                if list == was {
                    return;
                }
                let d = self.exact(rows[at], list);
                let nearer = d
                    .total_cmp(&nearest.0)
                    .then(list.cmp(&nearest.1))
                    .is_lt();
                let farther = if nearer {
                    std::mem::replace(&mut nearest, (d, list)).0
                } else {
                    d
                };
                next = Some(next.map_or(farther, |n| n.min(farther)));
            });
            any |= nearest.1 != was;
            lists[row] = nearest.1;
            // Those compared, then those that were not.
            let compared =
                next.map_or(f64::INFINITY, |d| self.chord.least(d));
            least[row] = match self.drift.get(reach) {
                Some(drift) => compared.min(least[row] - drift),
                None => compared,
            };
        });

        any
    }

    /// The exact distance of `row` to `list`'s centroid, NaN last.
    fn exact(
        &self,
        row: &[f32],
        list: usize,
    ) -> f32 {
        super::kmeans::nan_last(exact_distance(
            self.chord.metric,
            row,
            &self.centroids[list],
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{kmeans::KMeans, rng::SplitMix64};

    const METRICS: [Metric; 3] =
        [Metric::L2, Metric::Cosine, Metric::Ip];

    fn random_rows(
        rng: &mut SplitMix64,
        n: usize,
        dim: usize,
        offset: f32,
    ) -> Vec<Vec<f32>> {
        (0..n)
            .map(|_| {
                (0..dim)
                    .map(|_| rng.next_f32() * 2.0 - 1.0 + offset)
                    .collect()
            })
            .collect()
    }

    fn refs(rows: &[Vec<f32>]) -> Vec<&[f32]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    /// Each row's nearest centroid by exact distances, one by one.
    fn nearest(
        rows: &[Vec<f32>],
        centroids: &[Vec<f32>],
        metric: Metric,
    ) -> Vec<usize> {
        let km = KMeans {
            centroids: centroids.to_vec(),
        };

        rows.iter().map(|row| km.assign(row, metric)).collect()
    }

    /// The bounds' distance in `f64`.
    fn chord(
        metric: Metric,
        a: &[f32],
        b: &[f32],
    ) -> f64 {
        let norm = |v: &[f32]| {
            v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
        };
        let (na, nb) = match metric.partition() {
            Metric::Cosine => (norm(a).sqrt(), norm(b).sqrt()),
            _ => (1.0, 1.0),
        };

        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                (f64::from(x) / na - f64::from(y) / nb).powi(2)
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Centroids that stand still, creep, jump, come to lie on
    /// another or lose their direction: after each move every row is
    /// in the list exact distances pick, and no other centroid is
    /// nearer than its bound. Near the origin and far from it, with
    /// rows that are zero, repeated or overflow.
    #[test]
    fn a_row_is_always_in_its_nearest_list() {
        let (n, k, dim) = (700, 60, 20);
        for (offset, metric) in [0.0, 1000.0]
            .into_iter()
            .flat_map(|o| METRICS.into_iter().map(move |m| (o, m)))
        {
            let mut rng = SplitMix64::new(3);
            let mut rows = random_rows(&mut rng, n, dim, offset);
            rows.push(vec![0.0; dim]);
            rows.push(vec![1e19; dim]);
            rows.push(vec![1e-22; dim]);
            rows.push(rows[0].clone());
            let mut centroids = rows[..k].to_vec();
            if metric == Metric::Cosine {
                centroids
                    .iter_mut()
                    .for_each(|c| distance::normalize(c));
            }
            let mut bounds = Bounds::new(metric, dim, rows.len(), k);
            let mut lists = vec![0; rows.len()];
            let (mut any, mut none) = (0, 0);
            for turn in 0..40 {
                let before = lists.clone();
                let moved = bounds.assign(
                    &mut lists,
                    refs(&rows).as_slice(),
                    &centroids,
                    dim,
                    turn % 4,
                );
                let what = format!("{metric:?} {offset} {turn}");
                assert_eq!(
                    lists,
                    nearest(&rows, &centroids, metric),
                    "{what}"
                );
                assert_eq!(moved, lists != before, "{what}");
                *(if moved {
                    &mut any
                } else {
                    &mut none
                }) += 1;
                for ((row, &list), &least) in
                    rows[..n].iter().zip(&lists).zip(&bounds.least)
                {
                    for (c, centroid) in centroids.iter().enumerate()
                    {
                        let zero = centroid.iter().all(|&x| x == 0.0);
                        if c != list
                            && !(zero && metric == Metric::Cosine)
                        {
                            let d = chord(metric, row, centroid);
                            assert!(
                                least <= d,
                                "{what}: {least} {d}"
                            );
                        }
                    }
                }
                for c in 0..k {
                    let old = centroids[c].clone();
                    let other = rng.next_bounded(k as u32) as usize;
                    let step = match rng.next_bounded(40) {
                        0 => 1.0,
                        1..5 => 0.05,
                        5..10 => 1e-6,
                        10 => {
                            centroids[c] = centroids[other].clone();
                            0.0
                        }
                        11 if turn % 8 == 0 => {
                            centroids[c].fill(0.0);
                            0.0
                        }
                        _ => 0.0,
                    };
                    if step > 0.0 {
                        for x in &mut centroids[c] {
                            *x += step * (rng.next_f32() - 0.5);
                        }
                        if metric == Metric::Cosine {
                            distance::normalize(&mut centroids[c]);
                        }
                    }
                    bounds.moved(c, &old, &centroids[c]);
                }
                // A turn in ten nothing moves.
                if turn % 10 == 9 {
                    bounds.assign(
                        &mut lists,
                        refs(&rows).as_slice(),
                        &centroids,
                        dim,
                        0,
                    );
                    for (c, centroid) in centroids.iter().enumerate()
                    {
                        bounds.moved(c, centroid, centroid);
                    }
                }
            }
            assert!(any > 5 && none > 2, "premise: {any} {none}");
        }
    }

    /// Centroids said not to have moved are not compared: the rows
    /// stay, wherever the centroids are. One said to have moved
    /// far is, and draws its rows.
    #[test]
    fn a_row_is_compared_with_moved_centroids_only() {
        let mut rng = SplitMix64::new(5);
        let rows = random_rows(&mut rng, 500, 16, 0.0);
        let first = random_rows(&mut rng, 20, 16, 0.0);
        let mut bounds = Bounds::new(Metric::L2, 16, 500, 20);
        let mut lists = vec![0; 500];
        let rows = refs(&rows);
        bounds.assign(&mut lists, rows.as_slice(), &first, 16, 0);
        let before = lists.clone();
        for (c, centroid) in first.iter().enumerate() {
            bounds.moved(c, centroid, centroid);
        }
        let mut near = first.clone();
        near[7] = rows[0].to_vec();
        assert_ne!(before[0], 7, "premise");
        bounds.assign(&mut lists, rows.as_slice(), &near, 16, 0);
        assert_eq!(lists[0], before[0], "compared an unmoved one");
        bounds.moved(7, &first[7], &near[7]);
        bounds.assign(&mut lists, rows.as_slice(), &near, 16, 0);
        assert_eq!(lists[0], 7);
    }

    /// A zero centroid is at cosine distance 1 of every row, not at
    /// a place it can drift from: given a direction, it is compared.
    #[test]
    fn a_zero_centroid_given_a_direction_is_compared() {
        let row = [1.0f32, 0.0];
        let rows = [&row[..]];
        let mut centroids = vec![vec![0.995, 0.0998], vec![0.0; 2]];
        distance::normalize(&mut centroids[0]);
        let mut bounds = Bounds::new(Metric::Cosine, 2, 1, 2);
        let mut lists = [0];
        let sample = rows.as_slice();
        bounds.assign(&mut lists, sample, &centroids, 2, 0);
        assert_eq!(lists, [0], "premise");
        bounds.moved(0, &centroids[0], &centroids[0]);
        bounds.moved(1, &[0.0; 2], &row);
        centroids[1] = row.to_vec();
        bounds.assign(&mut lists, sample, &centroids, 2, 0);
        assert_eq!(lists, [1]);
    }

    /// Of one centroid nothing is second.
    #[test]
    fn one_centroid_takes_every_row() {
        let mut rng = SplitMix64::new(6);
        let rows = random_rows(&mut rng, 30, 8, 0.0);
        let rows = refs(&rows);
        for metric in METRICS {
            let mut centroids = vec![rows[0].to_vec()];
            let mut bounds = Bounds::new(metric, 8, 30, 1);
            let mut lists = vec![0; 30];
            for _ in 0..3 {
                assert!(!bounds.assign(
                    &mut lists,
                    rows.as_slice(),
                    &centroids,
                    8,
                    2
                ));
                let old = centroids[0].clone();
                centroids[0][1] += 0.5;
                bounds.moved(0, &old, &centroids[0]);
            }
            assert_eq!(lists, [0; 30]);
        }
    }
}
