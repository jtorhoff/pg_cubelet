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
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use super::{
    kmeans::{KMeans, Keyed, draw_sample},
    metric::Metric,
};

/// Fewest lists assigned by groups: below, every centroid is
/// compared. The automatic count of 16M rows. Measured (M1, 4
/// threads; SIFT 128-d, MiniLM 384-d, wiki_dpr 768-d): 4 times
/// faster at 4,000 lists, 2.5 times at 2,000, where the pass is
/// short.
pub(crate) const MIN_LISTS: usize = 4_000;

/// Groups whose lists a row is compared with. Measured
/// (`bench/vector/kernels`' `groups`: 1M rows of MiniLM 384-d in
/// 10,000 lists and 200 groups, three seeds, over every list): 16
/// groups take a seventh of the time, 1.5% of the rows get another
/// list, and a scan reads 1.9% more rows (0.2 to 4.4) at recall@10
/// 0.95; 8 groups 4.8% more, 32 1.1%.
pub(crate) const SEARCHED: usize = 16;

/// Rows bucketed by group at a time: enough that a group's share
/// fills whole tiles, and little memory a worker.
const BUCKET_ROWS: usize = 8_192;

/// `2 sqrt(lists)` groups, of about `sqrt(lists) / 2` lists.
pub(crate) fn default_groups(n_lists: usize) -> u32 {
    (2.0 * (n_lists as f64).sqrt()).ceil() as u32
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
    /// changes no group ([`KMeans::train_sample`]).
    pub(crate) fn new(
        centroids: &'a [Vec<f32>],
        n_groups: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
    ) -> Self {
        let metric = metric.partition();
        let k = centroids.len();
        let (places, rng) = draw_sample(k, k, seed);
        let sample: Vec<&[f32]> =
            places.iter().map(|&c| centroids[c].as_slice()).collect();
        let top = KMeans::train_sample(
            sample.as_slice(),
            centroids[0].len(),
            n_groups,
            metric,
            rng,
            parallelism,
        );
        let all: Vec<&[f32]> =
            centroids.iter().map(Vec::as_slice).collect();
        let mut group_of = vec![0usize; k];
        top.assign_rows(&all, metric, &mut group_of);
        let mut lists = vec![Vec::new(); top.centroids.len()];
        for (list, &group) in group_of.iter().enumerate() {
            lists[group].push(list);
        }
        // An empty group has nothing to compare a row with, and
        // would take a place among its nearest.
        let (centers, groups): (Vec<_>, Vec<_>) = top
            .centroids
            .into_iter()
            .zip(lists)
            .filter(|(_, lists)| !lists.is_empty())
            .map(|(center, lists)| {
                let centroids = Keyed::new(
                    lists.iter().map(|&l| all[l]).collect(),
                    metric,
                );

                (center, Group { lists, centroids })
            })
            .unzip();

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
    use crate::engine::{metric::exact_distance, rng::SplitMix64};

    const METRICS: [Metric; 3] =
        [Metric::L2, Metric::Cosine, Metric::Ip];

    /// `n` random rows about `offset`.
    fn random_rows(
        seed: u64,
        n: usize,
        dim: usize,
        offset: f32,
    ) -> Vec<Vec<f32>> {
        let mut rng = SplitMix64::new(seed);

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
