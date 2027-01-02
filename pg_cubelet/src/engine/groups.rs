//! The assign pass over many lists, the build's of every row and a
//! mini-batch step's: the centroids are clustered into groups
//! themselves, and a row is compared with those of its nearest
//! groups only, not with every one. The coarse quantizer's own
//! inverted file, a two-level k-means tree searched in several
//! branches (Nistér and Stewénius, "Scalable Recognition with a
//! Vocabulary Tree", CVPR 2006; Muja and Lowe, "Scalable Nearest
//! Neighbor Algorithms for High Dimensional Data", PAMI 2014). A
//! row whose nearest centroid lies in none of its groups goes to
//! the nearest one that does.
//!
//! From [`MIN_LISTS`] lists on an index keeps the build's groups in
//! its directory ([`Grouping`]), where inserts and scans use them
//! (`engine::cache`). VACUUM makes them anew once the index has
//! [`outgrown`] them (`engine::regroup`).
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use std::ops::Range;

use super::{
    kmeans::{
        KMeans, Keyed, MAX_ITERATIONS, TrainConfig, draw_sample,
    },
    metric::{Metric, in_index_space},
};

/// Fewest lists assigned by groups: below, every centroid is
/// compared. The automatic count of a million rows. Measured
/// (`bench/vector/kernels`' `groups`, M1, 4 threads, three seeds;
/// SIFT 128-d and wiki_dpr 768-d): no faster at 500 lists, 1.6
/// times at 1,000, 2.1 at 1,500 and 2.5 at 2,000, where the pass
/// was most of a build of 4M rows. A scan read at most 0.3% more
/// rows at recall@10 0.95 at 1,000 lists and 1.1% at 2,000.
pub(crate) const MIN_LISTS: usize = 1_000;

/// Groups whose lists a row is compared with. Measured
/// (`bench/vector/kernels`' `groups`: 1M rows of MiniLM 384-d in
/// 10,000 lists and 200 groups, three seeds, over every list): 16
/// groups take a seventh of the time, 1.5% of the rows get another
/// list, and a scan reads 1.9% more rows (0.2 to 4.4) at recall@10
/// 0.95; 8 groups 4.8% more, 32 1.1%.
pub(crate) const SEARCHED: usize = 16;

/// Groups whose lists a scan ranks before any other's
/// (`engine::cache`'s `Ranking`). Of `2 sqrt(lists)` groups, on
/// SIFT1M and wiki_dpr 768-d at 10,000 and 40,000 lists, 64 read at
/// most 0.3% more codes for recall@10 0.95 than ranking every list;
/// 32 read 1% to 13% more.
pub(crate) const RANKED: usize = 64;

/// How many times a new grouping's even [`company`] an index's own
/// may reach before VACUUM makes new groups ([`outgrown`]). Simulated
/// (SIFT1M and wiki_dpr 768-d in 2,500 to 9,500 lists, 1.3 to 7
/// times the built rows, of old topics and new): old groups cost no
/// recall, a search reads as many codes as with new ones within 2%,
/// but compares more lists, at 2 about 1.2 (SIFT1M) to 1.5
/// (wiki_dpr) times as many. New groups come to 1.1 to 1.3.
const OUTGROWN: f64 = 2.0;

/// The most of the old [`company`] that new groups may leave to be
/// worth their pages: some centroids do not part better.
const WORTH: f64 = 0.75;

/// Rows bucketed by group at a time: enough that a group's share
/// fills whole tiles, and little memory a worker.
const BUCKET_ROWS: usize = 8_192;

/// `2 sqrt(lists)` groups, of about `sqrt(lists) / 2` lists.
pub(crate) fn default_groups(n_lists: usize) -> u32 {
    (2.0 * (n_lists as f64).sqrt()).ceil() as u32
}

/// The lists in a list's group, itself included, on average over the
/// lists: what each group searched adds to a query's comparisons,
/// where queries lie as the lists do. A crowded group counts by the
/// lists it holds, so one of few hardly does.
fn company(sizes: &[usize]) -> f64 {
    let lists: usize = sizes.iter().sum();
    let pairs: f64 = sizes.iter().map(|&n| (n as f64).powi(2)).sum();

    pairs / lists.max(1) as f64
}

/// Whether an index with groups of `sizes` lists has outgrown them:
/// it has `grouped_from` lists (a build's: [`MIN_LISTS`]), and its
/// [`company`] is [`OUTGROWN`] times a new grouping's even one.
pub(crate) fn outgrown(
    sizes: &[usize],
    grouped_from: usize,
) -> bool {
    let lists: usize = sizes.iter().sum();
    let even = lists as f64 / f64::from(default_groups(lists));

    lists >= grouped_from && company(sizes) >= OUTGROWN * even
}

/// Whether groups of `new` sizes are worth writing in place of the
/// `old`.
pub(crate) fn worthwhile(
    new: &[usize],
    old: &[usize],
) -> bool {
    company(new) <= WORTH * company(old)
}

/// How an index's lists lie in groups: the lists of one after those
/// of another, none empty.
pub(crate) struct Grouping {
    /// One a group.
    pub(crate) centers: Vec<Vec<f32>>,
    /// How many lists each group has.
    pub(crate) sizes: Vec<usize>,
}

impl Grouping {
    /// `centroids` clustered in about `n_groups` groups, as
    /// [`Groups::new`] does, and put in their order. `tick`:
    /// [`clusters`]'.
    pub(crate) fn cluster(
        centroids: &mut Vec<Vec<f32>>,
        n_groups: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
        tick: impl FnMut(),
    ) -> Grouping {
        let (centers, lists) = clusters(
            &refs(centroids),
            n_groups,
            metric,
            seed,
            parallelism,
            tick,
        );
        let sizes = lists.iter().map(Vec::len).collect();
        *centroids = lists
            .into_iter()
            .flatten()
            .map(|list| std::mem::take(&mut centroids[list]))
            .collect();

        Grouping { centers, sizes }
    }

    /// `centroids` as they come, in groups of `sizes`: each center
    /// the mean of its lists' centroids, unit for cosine as they
    /// are.
    pub(crate) fn cut(
        centroids: &[Vec<f32>],
        sizes: Vec<usize>,
        metric: Metric,
    ) -> Grouping {
        let mut rest = centroids;
        let centers = sizes
            .iter()
            .map(|&size| {
                let (group, others) = rest.split_at(size);
                rest = others;

                in_index_space(metric, mean(group))
            })
            .collect();

        Grouping { centers, sizes }
    }

    /// Each group's lists.
    // The lifetime is for `bench/vector/kernels`, of edition 2021.
    pub(crate) fn lists(
        &self
    ) -> impl Iterator<Item = Range<usize>> + '_ {
        let mut end = 0;

        self.sizes.iter().map(move |size| {
            let start = end;
            end += size;

            start..end
        })
    }
}

fn mean(vectors: &[Vec<f32>]) -> Vec<f32> {
    let n = vectors.len() as f64;

    (0..vectors[0].len())
        .map(|j| {
            let sum: f64 =
                vectors.iter().map(|v| f64::from(v[j])).sum();

            (sum / n) as f32
        })
        .collect()
}

fn refs(vectors: &[Vec<f32>]) -> Vec<&[f32]> {
    vectors.iter().map(Vec::as_slice).collect()
}

/// `centroids` clustered in about `n_groups` groups: the centers,
/// and each one's lists, ascending. `parallelism` changes no group
/// ([`TrainConfig::parallelism`]). `tick` (a cancel check) runs
/// before each pass over the centroids and, without threads, every
/// few thousand of them: a million lists take minutes.
pub(crate) fn clusters(
    centroids: &[&[f32]],
    n_groups: u32,
    metric: Metric,
    seed: u64,
    parallelism: usize,
    mut tick: impl FnMut(),
) -> (Vec<Vec<f32>>, Vec<Vec<usize>>) {
    let metric = metric.partition();
    let k = centroids.len();
    let (places, rng) = draw_sample(k, k, seed);
    let mut sample: Vec<&[f32]> =
        places.iter().map(|&c| centroids[c]).collect();
    let top = KMeans::train_batches(
        &mut sample,
        TrainConfig {
            dim: centroids[0].len(),
            n_lists: n_groups,
            metric,
            parallelism,
            iterations: MAX_ITERATIONS,
            grouped_from: MIN_LISTS,
        },
        rng,
        &mut tick,
        |_| false,
    );
    let mut group_of = vec![0usize; k];
    for (some, groups) in centroids
        .chunks(BUCKET_ROWS)
        .zip(group_of.chunks_mut(BUCKET_ROWS))
    {
        tick();
        top.assign_rows(some, metric, groups);
    }
    let mut lists = vec![Vec::new(); top.centroids.len()];
    for (list, &group) in group_of.iter().enumerate() {
        lists[group].push(list);
    }

    // An empty group has nothing to compare a row with, and would
    // take a place among its nearest.
    top.centroids
        .into_iter()
        .zip(lists)
        .filter(|(_, lists)| !lists.is_empty())
        .unzip()
}

/// The lists whose centroids lie nearest one center.
struct Group<'a> {
    /// Ascending.
    lists: Vec<usize>,
    centroids: Keyed<&'a [f32]>,
}

/// The centroids of an index in groups.
pub(crate) struct Groups<'a> {
    centers: Keyed<Vec<f32>>,
    /// One a center.
    groups: Vec<Group<'a>>,
}

impl<'a> Groups<'a> {
    /// `centroids` in about `n_groups` groups. `parallelism`
    /// changes no group.
    // tests and `bench/vector/kernels`
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(
        centroids: &'a [impl AsRef<[f32]>],
        n_groups: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
    ) -> Self {
        Self::ticking(
            centroids,
            n_groups,
            metric,
            seed,
            parallelism,
            &mut || {},
        )
    }

    /// [`new`](Self::new) with [`clusters`]' `tick`: a `dyn`, as
    /// k-means and grouping call each other, and a generic one
    /// would instantiate without end.
    pub(crate) fn ticking(
        centroids: &'a [impl AsRef<[f32]>],
        n_groups: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
        tick: &mut dyn FnMut(),
    ) -> Self {
        let centroids: Vec<&[f32]> =
            centroids.iter().map(AsRef::as_ref).collect();
        let (centers, lists) = clusters(
            &centroids,
            n_groups,
            metric,
            seed,
            parallelism,
            tick,
        );

        Groups::with(centers, lists, &centroids, metric)
    }

    /// The groups of `grouping`, whose lists `centroids` are.
    pub(crate) fn of(
        grouping: &Grouping,
        centroids: &'a [Vec<f32>],
        metric: Metric,
    ) -> Self {
        let lists = grouping.lists().map(Iterator::collect).collect();

        Groups::with(
            grouping.centers.clone(),
            lists,
            &refs(centroids),
            metric,
        )
    }

    fn with(
        centers: Vec<Vec<f32>>,
        lists: Vec<Vec<usize>>,
        centroids: &[&'a [f32]],
        metric: Metric,
    ) -> Self {
        let groups = lists
            .into_iter()
            .map(|lists| {
                let centroids = Keyed::new(
                    lists.iter().map(|&l| centroids[l]).collect(),
                    metric,
                );

                Group { lists, centroids }
            })
            .collect();

        Groups {
            centers: Keyed::new(centers, metric),
            groups,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.groups.len()
    }

    /// Each of `rows`' nearest list among those of its `searched`
    /// nearest groups into `out`: by exact distance, ties to the
    /// lower list, so over every group what
    /// [`KMeans::assign_rows`] picks. A row's list does not depend
    /// on the rows beside it.
    pub(crate) fn assign_rows(
        &self,
        rows: &[&[f32]],
        searched: usize,
        out: &mut [usize],
    ) {
        assert_eq!(rows.len(), out.len()); // internal
        let mut buckets = vec![Vec::new(); self.groups.len()];
        let mut members: Vec<&[f32]> = Vec::new();
        let mut nearest = Vec::new();

        for (rows, out) in
            rows.chunks(BUCKET_ROWS).zip(out.chunks_mut(BUCKET_ROWS))
        {
            self.centers.nearest_n_rows(
                rows,
                searched,
                |row, near| {
                    for &g in near {
                        buckets[g].push(row);
                    }
                },
            );
            let mut best =
                vec![(f32::INFINITY, usize::MAX); rows.len()];
            for (bucket, group) in
                buckets.iter_mut().zip(&self.groups)
            {
                members.clear();
                members.extend(bucket.iter().map(|&row| rows[row]));
                nearest.clear();
                nearest.resize(bucket.len(), 0);
                group.centroids.nearest_rows(&members, &mut nearest);
                for (&row, &at) in bucket.iter().zip(&nearest) {
                    let d = group.centroids.exact(rows[row], at);
                    let (least, list) = best[row];
                    let found = group.lists[at];
                    if d.total_cmp(&least)
                        .then(found.cmp(&list))
                        .is_lt()
                    {
                        best[row] = (d, found);
                    }
                }
                bucket.clear();
            }
            for (slot, (_, list)) in out.iter_mut().zip(best) {
                *slot = list;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        metric::exact_distance,
        testkit::{random_rows, refs},
    };

    const METRICS: [Metric; 3] =
        [Metric::L2, Metric::Cosine, Metric::Ip];

    /// The nearest of `among` by exact distance, ties to the lower.
    fn nearest(
        metric: Metric,
        row: &[f32],
        centroids: &[Vec<f32>],
        among: impl Iterator<Item = usize>,
    ) -> Vec<usize> {
        let mut ranked: Vec<(f32, usize)> = among
            .map(|c| {
                let d = exact_distance(
                    metric.partition(),
                    row,
                    &centroids[c],
                );

                // NaN last, whatever its sign bit.
                (
                    if d.is_nan() {
                        f32::INFINITY
                    } else {
                        d
                    },
                    c,
                )
            })
            .collect();
        ranked
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        ranked.into_iter().map(|r| r.1).collect()
    }

    /// `groups`' lists, a group each.
    fn lists_of(groups: &Groups<'_>) -> Vec<Vec<usize>> {
        groups.groups.iter().map(|g| g.lists.clone()).collect()
    }

    /// The centers [`Groups::new`] trains and leaves, one a group.
    fn centers_of(groups: &Groups<'_>) -> Vec<Vec<f32>> {
        groups.centers.centroids().to_vec()
    }

    /// The groups a build makes are not outgrown while their lists
    /// double; one group is from the first lists a build would
    /// group, and crowded ones by the lists they hold.
    #[test]
    fn groups_are_outgrown_by_the_lists_beside_a_list() {
        let outgrown = |sizes: &[usize]| outgrown(sizes, MIN_LISTS);
        assert!(!outgrown(&[999]));
        assert!(outgrown(&[1_000]));
        // 10,000 lists in the 200 groups a build makes.
        let even = vec![50; 200];
        assert!(!outgrown(&even));
        let grown = |times: usize| vec![50 * times; 200];
        assert!(!outgrown(&grown(3)));
        // Four times the lists have twice the groups.
        assert!(outgrown(&grown(4)));
        // Ten times the average, but few of the lists.
        let mut one = even.clone();
        one[0] = 500;
        assert!(!outgrown(&one));
        // A sixth of the groups with most of the lists.
        let crowded: Vec<usize> = (0..200)
            .map(|g| {
                if g < 33 {
                    250
                } else {
                    10
                }
            })
            .collect();
        assert!(outgrown(&crowded));
        assert!(worthwhile(&even, &crowded));
        assert!(!worthwhile(&crowded, &crowded));
        assert!(!worthwhile(&[4, 4], &[5, 5]));
        assert!(worthwhile(&[3, 3, 3], &[5, 4]));
    }

    /// The clustering asks for a cancel before each of its passes.
    #[test]
    fn clustering_ticks_before_every_pass() {
        let centroids = random_rows(14, 90, 20, 0.0);
        let mut ticks = 0;
        clusters(&refs(&centroids), 12, Metric::L2, 3, 0, || {
            ticks += 1
        });
        // An iteration at least, and the last assignment; an
        // iteration ticks on its way too.
        assert!(ticks >= 2, "{ticks}");
    }

    /// A pass over many centroids asks for a cancel on its way too,
    /// and gives the groups that one chunk after another does.
    #[test]
    fn clustering_ticks_during_a_long_pass() {
        let centroids = random_rows(15, 2 * BUCKET_ROWS + 1, 4, 0.0);
        let refs = refs(&centroids);
        let mut ticks = 0;
        let (centers, lists) =
            clusters(&refs, 3, Metric::L2, 3, 0, || ticks += 1);

        // Three a pass at least, of two passes at least.
        assert!(ticks >= 6, "{ticks}");
        let km = KMeans { centroids: centers };
        for (group, lists) in lists.iter().enumerate() {
            for &list in lists.iter().step_by(97) {
                let nearest = km.assign(refs[list], Metric::L2);
                assert_eq!(nearest, group, "list {list}");
            }
        }
    }

    /// Every list is in the group of its exact nearest center, and
    /// no other.
    #[test]
    fn a_list_is_in_the_group_of_its_nearest_center() {
        for offset in [0.0, 1000.0] {
            let km = KMeans {
                centroids: random_rows(7, 90, 20, offset),
            };
            for metric in METRICS {
                let groups =
                    Groups::new(&km.centroids, 12, metric, 3, 1);
                let centers = centers_of(&groups);
                assert!(centers.len() > 6, "premise, {metric:?}");
                let mut found = 0;
                for (g, lists) in
                    lists_of(&groups).into_iter().enumerate()
                {
                    for l in lists {
                        let near = nearest(
                            metric,
                            &km.centroids[l],
                            &centers,
                            0..centers.len(),
                        );
                        assert_eq!(near[0], g, "{metric:?} {offset}");
                        found += 1;
                    }
                }
                assert_eq!(found, 90, "{metric:?} {offset}");
            }
        }
    }

    /// A grouping has the groups [`Groups::new`] makes, their lists
    /// put one group after another, and assigns rows the same.
    #[test]
    fn a_grouping_puts_its_lists_group_by_group() {
        let rows = random_rows(12, 300, 20, 0.0);
        let before = random_rows(13, 90, 20, 0.0);
        for metric in METRICS {
            let groups = Groups::new(&before, 12, metric, 3, 1);
            let order = lists_of(&groups).concat();
            assert!(!order.is_sorted(), "premise, {metric:?}");
            let mut after = before.clone();
            let grouping = Grouping::cluster(
                &mut after,
                12,
                metric,
                3,
                1,
                || {},
            );

            assert_eq!(grouping.centers, centers_of(&groups));
            assert!(
                after.iter().eq(order.iter().map(|&l| &before[l]))
            );
            let lists: Vec<Vec<usize>> =
                grouping.lists().map(Iterator::collect).collect();
            assert_eq!(lists.concat(), (0..90).collect::<Vec<_>>());
            let of = Groups::of(&grouping, &after, metric);
            let (mut old, mut new) = (vec![0; 300], vec![0; 300]);
            groups.assign_rows(&refs(&rows), 4, &mut old);
            of.assign_rows(&refs(&rows), 4, &mut new);
            assert!(
                old.iter().eq(new.iter().map(|&l| &order[l])),
                "{metric:?}"
            );
        }
    }

    /// Rows past one bucketing of [`BUCKET_ROWS`] are assigned as
    /// those of the first.
    #[test]
    fn rows_past_the_first_bucketing_get_their_own_lists() {
        let rows = random_rows(8, 2 * BUCKET_ROWS + 5, 8, 0.0);
        let km = KMeans {
            centroids: random_rows(9, 40, 8, 0.0),
        };
        let groups = Groups::new(&km.centroids, 8, Metric::L2, 3, 1);
        let (mut all, mut grouped) =
            (vec![0; rows.len()], vec![0; rows.len()]);
        km.assign_rows(&refs(&rows), Metric::L2, &mut all);
        groups.assign_rows(&refs(&rows), groups.len(), &mut grouped);
        assert!(grouped == all);

        let last = &rows[rows.len() - 7..];
        let (mut alone, mut beside) =
            (vec![0; 7], vec![0; rows.len()]);
        groups.assign_rows(&refs(last), 2, &mut alone);
        groups.assign_rows(&refs(&rows), 2, &mut beside);
        assert_eq!(alone, beside[rows.len() - 7..]);
    }

    /// Equal centroids, as of a table of few distinct vectors: no
    /// group is left empty, more groups are searched than there
    /// are, and a tie goes to the lower list.
    #[test]
    fn equal_centroids_leave_no_empty_group() {
        let distinct = random_rows(10, 3, 20, 0.0);
        let km = KMeans {
            centroids: (0..90)
                .map(|c| distinct[c % 3].clone())
                .collect(),
        };
        let rows = random_rows(11, 50, 20, 0.0);
        for metric in METRICS {
            let groups = Groups::new(&km.centroids, 12, metric, 3, 1);
            assert!(groups.len() <= 3, "{metric:?}");
            let (mut all, mut grouped) = (vec![0; 50], vec![0; 50]);
            km.assign_rows(&refs(&rows), metric, &mut all);
            groups.assign_rows(&refs(&rows), SEARCHED, &mut grouped);
            assert_eq!(grouped, all, "{metric:?}");
            assert!(all.iter().all(|&l| l < 3), "{metric:?}");
        }
    }

    /// Every list is in one group, and searching every group finds
    /// what comparing every centroid does: near the origin, far
    /// from it, and for rows whose distances overflow.
    #[test]
    fn every_group_searched_is_every_list_compared() {
        for offset in [0.0, 1000.0] {
            let mut rows = random_rows(1, 203, 20, offset);
            rows.push(vec![1e19; 20]);
            rows.push(vec![0.0; 20]);
            let km = KMeans {
                centroids: random_rows(2, 90, 20, offset),
            };
            for metric in METRICS {
                let groups =
                    Groups::new(&km.centroids, 12, metric, 3, 1);
                let mut lists = lists_of(&groups).concat();
                lists.sort_unstable();
                assert!(lists.into_iter().eq(0..90), "{metric:?}");
                let (mut all, mut grouped) =
                    (vec![0; rows.len()], vec![0; rows.len()]);
                km.assign_rows(&refs(&rows), metric, &mut all);
                groups.assign_rows(
                    &refs(&rows),
                    groups.len(),
                    &mut grouped,
                );
                assert_eq!(grouped, all, "{metric:?} {offset}");
            }
        }
    }

    /// Fewer groups searched: a row gets the nearest list of its
    /// exact nearest groups, beside any rows.
    #[test]
    fn a_row_gets_the_nearest_list_of_its_nearest_groups() {
        for offset in [0.0, 1000.0] {
            let mut rows = random_rows(4, 101, 20, offset);
            // Every distance overflows, or none tells apart.
            rows.push(vec![1e19; 20]);
            rows.push(vec![0.0; 20]);
            let km = KMeans {
                centroids: random_rows(5, 90, 20, offset),
            };
            for metric in METRICS {
                let groups =
                    Groups::new(&km.centroids, 12, metric, 3, 1);
                let centers = centers_of(&groups);
                for searched in [1, 3] {
                    let mut got = vec![0; rows.len()];
                    groups.assign_rows(
                        &refs(&rows),
                        searched,
                        &mut got,
                    );
                    for (row, &list) in rows.iter().zip(&got) {
                        let near = nearest(
                            metric,
                            row,
                            &centers,
                            0..centers.len(),
                        );
                        let among = near[..searched]
                            .iter()
                            .flat_map(|&g| &groups.groups[g].lists)
                            .copied();
                        let want = nearest(
                            metric,
                            row,
                            &km.centroids,
                            among,
                        )[0];
                        assert_eq!(list, want, "{metric:?} {offset}");
                        let mut alone = [0];
                        groups.assign_rows(
                            &[row],
                            searched,
                            &mut alone,
                        );
                        assert_eq!(alone[0], list, "{metric:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn parallelism_changes_no_group() {
        let km = KMeans {
            centroids: random_rows(6, 300, 20, 0.0),
        };
        let lists = |parallelism| -> Vec<Vec<usize>> {
            lists_of(&Groups::new(
                &km.centroids,
                35,
                Metric::L2,
                9,
                parallelism,
            ))
        };

        assert_eq!(lists(4), lists(0));
    }
}
