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

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, RecvTimeoutError},
    },
    thread,
    time::Duration,
};

use super::{
    distance::{self, BLOCK_ROWS},
    kmeans::{Keyed, Sample, nan_as_inf},
    metric::{Metric, exact_distance},
};

/// Rows put in the order of their reach at a time: enough that
/// those of a block reach about as far, and little memory a worker.
const SORTED_ROWS: usize = 8_192;

/// How often the thread that waits for the others `tick`s.
const TICK_EVERY: Duration = Duration::from_millis(50);

/// Has the workers stop once dropped, by a `tick` that unwinds too.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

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
    dim: usize,
    /// Each row's list.
    lists: Vec<usize>,
    /// A row's least distance to every centroid but its own, before
    /// the drift since.
    least: Vec<f64>,
    /// How far each centroid moved since: infinite until
    /// [`Moves::moved`] says, so that one left out is compared.
    drift: Vec<f64>,
}

/// Where the centroids' moves after an assignment go.
pub(super) struct Moves<'a> {
    chord: Chord,
    drift: &'a mut [f64],
}

impl Moves<'_> {
    /// Centroid `list` moved from `old` to `new`, once an
    /// assignment.
    pub(super) fn moved(
        &mut self,
        list: usize,
        old: &[f32],
        new: &[f32],
    ) {
        debug_assert!(self.drift[list] == f64::INFINITY);
        self.drift[list] = self.chord.drift(old, new);
    }
}

impl Bounds {
    /// Nothing known of `rows` rows, all in the first list, and
    /// `lists` centroids: the first assignment compares every one.
    pub(super) fn new(
        metric: Metric,
        dim: usize,
        rows: usize,
        lists: usize,
    ) -> Self {
        Bounds {
            chord: Chord::new(metric, dim),
            dim,
            lists: vec![0; rows],
            least: vec![f64::NEG_INFINITY; rows],
            drift: vec![f64::INFINITY; lists],
        }
    }

    /// Each row's list, and where to say how the centroids move
    /// before the next assignment.
    pub(super) fn lists_and_moves(
        &mut self
    ) -> (&[usize], Moves<'_>) {
        let moves = Moves {
            chord: self.chord,
            drift: &mut self.drift,
        };

        (&self.lists, moves)
    }

    /// Moves each of `sample`'s rows, the same every time, to the
    /// list of its nearest of `centroids`, by exact distance, ties
    /// to the lower list ([`Keyed::nearest_rows`]). Whether any row
    /// moved. A row's list and bound depend on no other row, so any
    /// split across threads gives the same. `tick` runs before each
    /// block of rows; with threads, which may not call it, every
    /// [`TICK_EVERY`] on this one. They stop where it unwinds.
    pub(super) fn assign<S: Sample + ?Sized>(
        &mut self,
        sample: &S,
        centroids: &[impl AsRef<[f32]>],
        parallelism: usize,
        mut tick: impl FnMut(),
    ) -> bool {
        assert_eq!(sample.len(), self.lists.len()); // internal
        assert_eq!(centroids.len(), self.drift.len()); // internal
        let dim = self.dim;
        let centroids: Vec<&[f32]> =
            centroids.iter().map(AsRef::as_ref).collect();
        let mut order: Vec<usize> = (0..centroids.len()).collect();
        order.sort_by(|&a, &b| {
            self.drift[b].total_cmp(&self.drift[a])
        });
        let moved = Moved {
            chord: self.chord,
            drift: order.iter().map(|&c| self.drift[c]).collect(),
            keyed: Keyed::new(
                order.iter().map(|&c| centroids[c]).collect(),
                self.chord.metric,
            ),
            order,
            centroids,
        };
        self.drift.fill(f64::INFINITY);
        if parallelism <= 1 {
            return moved.assign(
                &mut self.lists,
                &mut self.least,
                sample,
                0,
                dim,
                || {
                    tick();

                    true
                },
            );
        }
        tick();
        let stop = AtomicBool::new(false);
        let share = self.lists.len().div_ceil(parallelism).max(1);

        thread::scope(|scope| {
            let stops = StopOnDrop(&stop);
            // Nothing is sent: it closes once every worker is done.
            let (running, done) = mpsc::channel::<()>();
            let workers: Vec<_> = self
                .lists
                .chunks_mut(share)
                .zip(self.least.chunks_mut(share))
                .enumerate()
                .map(|(w, (lists, least))| {
                    let (moved, stop) = (&moved, &stop);
                    let running = running.clone();
                    scope.spawn(move || {
                        let _running = running;
                        moved.assign(
                            lists,
                            least,
                            sample,
                            w * share,
                            dim,
                            || !stop.load(Ordering::Relaxed),
                        )
                    })
                })
                .collect();
            drop(running);
            while done.recv_timeout(TICK_EVERY)
                == Err(RecvTimeoutError::Timeout)
            {
                tick();
            }
            // Before the drop: nothing was stopped.
            std::mem::forget(stops);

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
    centroids: Vec<&'a [f32]>,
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

    /// [`Bounds::assign`] for the rows from `first` on, as long as
    /// `goes_on` says so, asked before each block.
    fn assign<S: Sample + ?Sized>(
        &self,
        assignment: &mut [usize],
        least: &mut [f64],
        sample: &S,
        first: usize,
        dim: usize,
        mut goes_on: impl FnMut() -> bool,
    ) -> bool {
        let mut any_moved = false;
        let mut bufs: [Vec<f32>; BLOCK_ROWS] =
            std::array::from_fn(|_| vec![0f32; dim]);
        let mut unsettled: Vec<Reach> = Vec::new();

        for (w, (lists, least)) in assignment
            .chunks_mut(SORTED_ROWS)
            .zip(least.chunks_mut(SORTED_ROWS))
            .enumerate()
        {
            if !goes_on() {
                break;
            }
            let first = first + w * SORTED_ROWS;
            unsettled.clear();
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
                    unsettled.push(Reach {
                        row: at,
                        reach,
                        own,
                    });
                }
            }
            unsettled.sort_by_key(|r| std::cmp::Reverse(r.reach));
            for block in unsettled.chunks(BLOCK_ROWS) {
                if !goes_on() {
                    break;
                }
                let rows: Vec<&[f32]> = block
                    .iter()
                    .zip(&mut bufs)
                    .map(|(r, buf)| sample.row(first + r.row, buf))
                    .collect();
                any_moved |= self.compare(&rows, block, lists, least);
            }
        }

        any_moved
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
        let mut any_moved = false;
        let farthest = block[0].reach;

        self.keyed.each_keys(rows, farthest, |at, keys| {
            let Reach { row, reach, own } = block[at];
            #[cfg(test)]
            tests::COMPARED.set(tests::COMPARED.get() + reach);
            let was = lists[row];
            let mut nearest = (own, was);
            let mut runner_up: Option<f32> = None;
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
                runner_up = Some(
                    runner_up.map_or(farther, |d| d.min(farther)),
                );
            });
            any_moved |= nearest.1 != was;
            lists[row] = nearest.1;
            // Those compared, then those that were not.
            let compared = runner_up
                .map_or(f64::INFINITY, |d| self.chord.least(d));
            least[row] = match self.drift.get(reach) {
                Some(drift) => compared.min(least[row] - drift),
                None => compared,
            };
        });

        any_moved
    }

    /// The exact distance of `row` to `list`'s centroid, NaN last.
    fn exact(
        &self,
        row: &[f32],
        list: usize,
    ) -> f32 {
        nan_as_inf(exact_distance(
            self.chord.metric,
            row,
            self.centroids[list],
        ))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::engine::{
        kmeans::KMeans,
        rng::SplitMix64,
        testkit::{random_rows_from, refs},
    };

    thread_local! {
        /// Centroids this thread compared rows with.
        pub(crate) static COMPARED: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    const METRICS: [Metric; 3] =
        [Metric::L2, Metric::Cosine, Metric::Ip];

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

    /// `bounds` told that `from` became `to`.
    fn move_all(
        bounds: &mut Bounds,
        from: &[Vec<f32>],
        to: &[Vec<f32>],
    ) {
        let (_, mut moves) = bounds.lists_and_moves();
        for (c, (old, new)) in from.iter().zip(to).enumerate() {
            moves.moved(c, old, new);
        }
    }

    /// The bounds hold in `f64`: a drift is no less than the way
    /// moved, and a distance as computed no farther off than its
    /// margins.
    #[test]
    fn no_margin_is_less_than_the_rounding() {
        let mut rng = SplitMix64::new(8);
        for (metric, dim) in [Metric::L2, Metric::Cosine]
            .into_iter()
            .flat_map(|m| [2, 7, 100, 768].map(move |dim| (m, dim)))
        {
            let measure = Chord::new(metric, dim);
            for i in 0..2_000 {
                let mut pair =
                    random_rows_from(&mut rng, 2, dim, 0.0);
                if i % 2 == 0 {
                    let near = 1e-3 * rng.next_f32();
                    for d in 0..dim {
                        pair[1][d] = pair[0][d] + near * pair[1][d];
                    }
                }
                if metric == Metric::Cosine {
                    pair.iter_mut()
                        .for_each(|v| distance::normalize(v));
                }
                let (a, b) = (&pair[0], &pair[1]);
                let is = chord(metric, a, b);
                let d = exact_distance(metric, a, b);
                let what = format!("{metric:?} {dim}: {is}");
                assert!(measure.drift(a, b) >= is, "{what}");
                assert!(measure.least(d) <= is, "{what}");
                assert!(measure.most(d) >= is, "{what}");
            }
        }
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
            let mut rows = random_rows_from(&mut rng, n, dim, offset);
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
            let (mut any, mut none) = (0, 0);
            for turn in 0..40 {
                let before = bounds.lists.clone();
                let moved = bounds.assign(
                    refs(&rows).as_slice(),
                    &centroids,
                    turn % 4,
                    || (),
                );
                let lists = bounds.lists.clone();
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
                let old = centroids.clone();
                for c in 0..k {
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
                }
                move_all(&mut bounds, &old, &centroids);
                // A turn in ten nothing moves.
                if turn % 10 == 9 {
                    bounds.assign(
                        refs(&rows).as_slice(),
                        &centroids,
                        0,
                        || (),
                    );
                    move_all(&mut bounds, &centroids, &centroids);
                }
            }
            assert!(any > 5 && none > 2, "premise: {any} {none}");
        }
    }

    /// A `tick` that unwinds while the workers compare is not held
    /// up until they are done, which here takes many seconds.
    #[test]
    fn a_tick_stops_the_workers() {
        let mut rng = SplitMix64::new(11);
        let rows = random_rows_from(&mut rng, 20_000, 64, 0.0);
        let centroids = rows.clone();
        let sample = refs(&rows);
        let mut bounds =
            Bounds::new(Metric::L2, 64, rows.len(), rows.len());
        let (mut ticks, began) = (0, std::time::Instant::now());
        let assigned = std::panic::catch_unwind(
            std::panic::AssertUnwindSafe(|| {
                bounds.assign(
                    sample.as_slice(),
                    &centroids,
                    2,
                    || {
                        ticks += 1;
                        // The first is before they start.
                        assert!(ticks < 2, "cancelled");
                    },
                )
            }),
        );
        let took = began.elapsed();
        assert!(assigned.is_err(), "premise: done before a tick");
        assert!(took < TICK_EVERY * 20, "{took:?}");
    }

    /// Rows past the first [`SORTED_ROWS`], of a worker and of the
    /// sample, get their own lists.
    #[test]
    fn every_window_of_rows_is_assigned() {
        let mut rng = SplitMix64::new(9);
        let n = 2 * SORTED_ROWS + 500;
        let rows = random_rows_from(&mut rng, n, 4, 0.0);
        let mut centroids = rows[..30].to_vec();
        for parallelism in [0, 3] {
            let mut bounds = Bounds::new(Metric::L2, 4, n, 30);
            for _ in 0..4 {
                let sample = refs(&rows);
                bounds.assign(
                    sample.as_slice(),
                    &centroids,
                    parallelism,
                    || (),
                );
                let want = nearest(&rows, &centroids, Metric::L2);
                assert!(bounds.lists == want, "{parallelism}");
                let old = centroids.clone();
                for c in centroids.iter_mut().step_by(5) {
                    c[0] += 0.2 * (rng.next_f32() - 0.5);
                }
                move_all(&mut bounds, &old, &centroids);
            }
        }
    }

    /// Centroids said not to have moved are not compared: the rows
    /// stay, wherever the centroids are. One said to have moved
    /// far, or of which nothing is said, draws its rows.
    #[test]
    fn a_row_is_compared_with_moved_centroids_only() {
        for metric in [Metric::L2, Metric::Cosine] {
            let mut rng = SplitMix64::new(5);
            let mut rows = random_rows_from(&mut rng, 500, 16, 0.0);
            let mut first = random_rows_from(&mut rng, 20, 16, 0.0);
            if metric == Metric::Cosine {
                rows.iter_mut()
                    .chain(&mut first)
                    .for_each(|v| distance::normalize(v));
            }
            let mut near = first.clone();
            near[7] = rows[0].clone();
            let sample = refs(&rows);
            let sample = sample.as_slice();
            let mut bounds = Bounds::new(metric, 16, 500, 20);
            bounds.assign(sample, &first, 0, || ());
            let before = bounds.lists[0];
            assert_ne!(before, 7, "premise");

            move_all(&mut bounds, &first, &first);
            COMPARED.set(0);
            bounds.assign(sample, &first, 0, || ());
            assert_eq!(COMPARED.get(), 0, "{metric:?}");
            move_all(&mut bounds, &first, &first);
            bounds.assign(sample, &near, 0, || ());
            assert_eq!(bounds.lists[0], before, "{metric:?}");
            move_all(&mut bounds, &first, &near);
            bounds.assign(sample, &near, 0, || ());
            assert_eq!(bounds.lists[0], 7, "{metric:?}");

            let mut bounds = Bounds::new(metric, 16, 500, 20);
            bounds.assign(sample, &first, 0, || ());
            bounds.assign(sample, &near, 0, || ());
            assert_eq!(bounds.lists[0], 7, "{metric:?}, not told");
        }
    }

    /// One row, first nearest the first centroid, then the second as
    /// it moves through `path`.
    fn follows(
        metric: Metric,
        row: [f32; 2],
        first: [f32; 2],
        path: &[[f32; 2]],
    ) {
        let rows = [&row[..]];
        let sample = rows.as_slice();
        let mut centroids = vec![first.to_vec(), path[0].to_vec()];
        let mut bounds = Bounds::new(metric, 2, 1, 2);
        bounds.assign(sample, &centroids, 0, || ());
        assert_eq!(bounds.lists, [0], "premise");
        for at in &path[1..] {
            let old = centroids.clone();
            centroids[1] = at.to_vec();
            move_all(&mut bounds, &old, &centroids);
            bounds.assign(sample, &centroids, 0, || ());
            let want = nearest(&[row.to_vec()], &centroids, metric);
            assert_eq!(bounds.lists, want, "{at:?}");
        }
        assert_eq!(bounds.lists, [1], "premise");
    }

    /// A zero centroid is at cosine distance 1 of every row, not at
    /// a place it can drift from: given a direction, it is compared.
    #[test]
    fn a_zero_centroid_given_a_direction_is_compared() {
        follows(
            Metric::Cosine,
            [1.0, 0.0],
            [0.995, 0.099_874_92],
            &[[0.0, 0.0], [1.0, 0.0]],
        );
    }

    /// A centroid whose distance overflowed is no known way off: it
    /// comes near in moves that each have a distance.
    #[test]
    fn a_centroid_comes_back_from_overflow() {
        follows(
            Metric::L2,
            [0.0, 0.0],
            [1.0, 0.0],
            &[[3e19, 0.0], [1.5e19, 0.0], [0.5, 0.0]],
        );
    }

    /// The square of a row this small loses a third of itself, and
    /// its cosines are too large by a fifth: they bound nothing.
    #[test]
    fn a_row_whose_norm_underflows_is_compared_with_all() {
        follows(
            Metric::Cosine,
            [4.5e-23, 0.0],
            [0.8, 0.6],
            &[[0.0, 1.0], [0.85, 0.526_782_7]],
        );
    }

    /// Of one centroid nothing is second.
    #[test]
    fn one_centroid_takes_every_row() {
        let mut rng = SplitMix64::new(6);
        let rows = random_rows_from(&mut rng, 30, 8, 0.0);
        let rows = refs(&rows);
        for metric in METRICS {
            let mut centroids = vec![rows[0].to_vec()];
            let mut bounds = Bounds::new(metric, 8, 30, 1);
            for _ in 0..3 {
                assert!(!bounds.assign(
                    rows.as_slice(),
                    &centroids,
                    2,
                    || (),
                ));
                let old = centroids.clone();
                centroids[0][1] += 0.5;
                move_all(&mut bounds, &old, &centroids);
            }
            assert_eq!(bounds.lists, [0; 30]);
        }
    }
}
