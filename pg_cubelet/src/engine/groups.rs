//! The build's assign pass over many lists: the centroids are
//! clustered into groups themselves, and a row is compared with
//! those of its nearest groups only, not with every one. The
//! coarse quantizer's own inverted file, a two-level k-means tree
//! searched in several branches (Nistér and Stewénius, "Scalable
//! Recognition with a Vocabulary Tree", CVPR 2006; Muja and Lowe,
//! "Scalable Nearest Neighbor Algorithms for High Dimensional
//! Data", PAMI 2014). A row whose nearest centroid lies in none of
//! its groups goes to the nearest one that does.
//! Clean-room from the papers: no code from any proprietary or
//! third-party implementation.

#![forbid(unsafe_code)]

use super::{
    kmeans::{
        CentroidTerms, KMeans, centroid_terms, draw_sample, nan_last,
        nearest_n_rows, nearest_rows,
    },
    metric::{Metric, exact_distance},
};

/// Fewest lists assigned by groups: below, every centroid is
/// compared. The automatic count of 16M rows. Measured (M1, 4
/// threads; SIFT 128-d, MiniLM 384-d, wiki_dpr 768-d): 4 times
/// faster at 4,000 lists, 2.5 times at 2,000, where the pass is
/// short.
pub(crate) const MIN_LISTS: usize = 4_000;

/// Groups whose lists a row is compared with. Measured on 1M rows of
/// MiniLM 384-d in 10,000 lists, 200 groups, over every list: 16
/// groups take a seventh of the time, 1.6% of the rows get another
/// list, and a scan reads 0.6% more rows at recall@10 0.95; 8 take
/// a thirteenth, and read 5.6% more.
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
    centroids: Vec<&'a [f32]>,
    terms: CentroidTerms,
}

/// The centroids of an index in groups.
pub(crate) struct Groups<'a> {
    centers: Vec<Vec<f32>>,
    terms: CentroidTerms,
    groups: Vec<Group<'a>>,
    metric: Metric,
}

impl<'a> Groups<'a> {
    /// `km`'s centroids in about `n_groups` groups. `parallelism`
    /// changes no group ([`KMeans::train_sample`]).
    pub(crate) fn new(
        km: &'a KMeans,
        n_groups: u32,
        metric: Metric,
        seed: u64,
        parallelism: usize,
    ) -> Self {
        let metric = metric.partition();
        let k = km.centroids.len();
        let (places, rng) = draw_sample(k, k, seed);
        let sample: Vec<&[f32]> = places
            .iter()
            .map(|&c| km.centroids[c].as_slice())
            .collect();
        let top = KMeans::train_sample(
            sample.as_slice(),
            km.centroids[0].len(),
            n_groups,
            metric,
            rng,
            parallelism,
        );
        let all: Vec<&[f32]> =
            km.centroids.iter().map(Vec::as_slice).collect();
        let mut group_of = vec![0usize; k];
        top.assign_rows(&all, metric, &mut group_of);
        let mut lists = vec![Vec::new(); top.centroids.len()];
        for (list, &group) in group_of.iter().enumerate() {
            lists[group].push(list);
        }
        // An empty group would take a place among a row's nearest.
        let (centers, groups): (Vec<_>, Vec<_>) = top
            .centroids
            .into_iter()
            .zip(lists)
            .filter(|(_, lists)| !lists.is_empty())
            .map(|(center, lists)| {
                let centroids: Vec<&[f32]> =
                    lists.iter().map(|&l| all[l]).collect();
                let terms = centroid_terms(&centroids, metric);

                (
                    center,
                    Group {
                        lists,
                        centroids,
                        terms,
                    },
                )
            })
            .unzip();

        Groups {
            terms: centroid_terms(&centers, metric),
            centers,
            groups,
            metric,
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
            nearest_n_rows(
                rows,
                &self.centers,
                &self.terms,
                self.metric,
                searched,
                |row, groups| {
                    for &g in groups {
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
                nearest_rows(
                    &members,
                    &group.centroids,
                    &group.terms,
                    self.metric,
                    &mut nearest,
                );
                for (&row, &at) in bucket.iter().zip(&nearest) {
                    let d = nan_last(exact_distance(
                        self.metric,
                        rows[row],
                        group.centroids[at],
                    ));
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
    use crate::engine::rng::SplitMix64;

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

                (nan_last(d), c)
            })
            .collect();
        ranked
            .sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

        ranked.into_iter().map(|r| r.1).collect()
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
                let groups = Groups::new(&km, 12, metric, 3, 1);
                let mut lists: Vec<usize> = groups
                    .groups
                    .iter()
                    .flat_map(|g| g.lists.iter().copied())
                    .collect();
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
            let rows = random_rows(4, 101, 20, offset);
            let km = KMeans {
                centroids: random_rows(5, 90, 20, offset),
            };
            for metric in METRICS {
                let groups = Groups::new(&km, 12, metric, 3, 1);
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
                            &groups.centers,
                            0..groups.len(),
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
            Groups::new(&km, 35, Metric::L2, 9, parallelism)
                .groups
                .into_iter()
                .map(|g| g.lists)
                .collect()
        };

        assert_eq!(lists(4), lists(0));
    }
}
