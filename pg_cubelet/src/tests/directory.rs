// The centroid directory's two levels: center pages, and the pages of
// each group of lists (`engine::pages` module docs). Builds of few
// lists write one group; these cut the lists into several.

/// Builds `case` with its directory cut into `groups` groups.
fn build_in_groups(
    case: &SplitCase<'_>,
    vectors: &[Vec<f32>],
    groups: usize,
) -> pg_sys::Oid {
    use crate::engine::build::TEST_DIRECTORY_GROUPS;

    TEST_DIRECTORY_GROUPS.set(Some(groups));
    let oid = case.build(vectors);
    TEST_DIRECTORY_GROUPS.set(None);
    assert_eq!(index_meta(&case.index()).n_groups, groups as u32);

    oid
}

/// The chain ids of each group's lists, group by group, and the
/// entries on each group's pages.
fn directory_groups(
    oid: pg_sys::Oid
) -> (Vec<Vec<u32>>, Vec<Vec<usize>>) {
    split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);
        let blocks =
            crate::engine::chain::Walker::new(index).dir_blocks(meta);
        let mut entries = 0..directory.n_entries();
        let (mut lists, mut pages) = (Vec::new(), Vec::new());
        for group in blocks.chunk_by(|a, b| a.chain == b.chain) {
            let sizes: Vec<usize> =
                group.iter().map(|page| page.n_entries).collect();
            lists.push(
                entries
                    .by_ref()
                    .take(sizes.iter().sum())
                    .map(|entry| directory.chain_id(entry))
                    .collect(),
            );
            pages.push(sizes);
        }
        assert_eq!(entries.len(), 0, "every entry is in a group");

        (lists, pages)
    })
}

/// The same lists in one group or in several, up to one a list on
/// four center pages: the pages' bytes hold the same lists in the
/// same order, and a search finds the same rows.
#[pg_test]
fn a_directory_in_groups_reads_as_one_in_one_group() {
    install_am_opclasses();
    let vectors =
        deterministic_clustered_vectors(311, 1_000, 1_408, 8);
    let mut one = None;
    assert_eq!(crate::engine::pages::dir_entries_per_page(1_408), 2);
    for groups in [1, 3, 8] {
        let table = format!("dir_groups_{groups}");
        let case = SplitCase {
            built: 1_000,
            options: "n_lists = 8, seed = 7",
            ..SplitCase::new(&table)
        };
        let oid = build_in_groups(&case, &vectors, groups);

        let (lists, pages) = directory_groups(oid);
        assert_eq!(lists.concat(), (1..=8).collect::<Vec<u32>>());
        assert_eq!(pages.len(), groups);
        assert_eq!(
            split_state(oid).next_chain_id,
            10 + groups as u32
        );
        let decoded = rq_decode(&case.index(), false);
        let rows: Vec<usize> =
            decoded.lists.iter().map(Vec::len).collect();
        let near: Vec<Vec<i64>> = (0..1_000)
            .step_by(191)
            .map(|q| {
                split_nearest(
                    table.as_str(),
                    "<->",
                    &vectors[q],
                    10,
                    false,
                )
            })
            .collect();
        let read = (decoded.centroids, rows, near);
        assert_eq!(&read, one.get_or_insert(read.clone()));
    }
}

/// A center page's entry holds the mean of its group's centroids,
/// unit for cosine.
#[pg_test]
fn the_center_pages_hold_each_groups_center() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(347, 1_000, 8, 8);
    for (table, opclass, unit) in [
        ("dir_centers_l2", "vector_l2_ops", false),
        ("dir_centers_cos", "vector_cosine_ops", true),
    ] {
        let case = SplitCase {
            opclass,
            built: 1_000,
            options: "n_lists = 8, seed = 7",
            ..SplitCase::new(table)
        };
        build_in_groups(&case, &vectors, 3);

        let decoded = rq_decode(&case.index(), false);

        let sizes: Vec<usize> =
            decoded.centers.iter().map(|c| c.1).collect();
        assert_eq!(sizes, [2, 3, 3]);
        let mut lists = decoded.centroids.iter();
        for (center, n) in &decoded.centers {
            let mut want = vec![0f64; 8];
            for centroid in lists.by_ref().take(*n) {
                for (sum, &x) in want.iter_mut().zip(centroid) {
                    *sum += f64::from(x) / *n as f64;
                }
            }
            if unit {
                let norm =
                    want.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!(norm < 0.999, "premise: not unit by itself");
                want.iter_mut().for_each(|x| *x /= norm);
            }
            for (&got, want) in center.iter().zip(want) {
                assert!(
                    // Both are rounded, of components up to 10.
                    (f64::from(got) - want).abs() < 0.01,
                    "{opclass}: {center:?}, {want}"
                );
            }
        }
    }
}

/// Empty lists keep the ids the build gave them while splits in the
/// group before move their numbers: a sound index to later VACUUMs.
#[pg_test]
fn empty_lists_moved_by_a_split_are_sound() {
    install_am_opclasses();
    // Rows all alike fill the first list, which takes every later
    // one.
    let mut vectors = vec![vec![1.0; 8]; 200];
    vectors
        .extend(deterministic_clustered_vectors(349, 2_000, 8, 10));
    let case = SplitCase {
        built: 200,
        options: "n_lists = 8, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("dir_empty")
    };
    let oid = build_in_groups(&case, &vectors, 2);

    let done = crate::am::test_vacuum_cleanup(oid, false);

    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    let moved = split_with(oid, |index, meta| {
        let directory =
            crate::engine::scan::cached_directory(index, meta);

        (0..directory.n_entries())
            .filter(|&entry| {
                directory.list_head(entry)
                    == crate::engine::metapage::INVALID_BLOCK
                    && directory.chain_id(entry) != entry as u32 + 1
            })
            .count()
    });
    assert_eq!(moved, 4, "the second group's lists");
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0 && past.failed.is_empty(), "{past:?}");
    assert_eq!(split_rows(oid), vectors.len());
}

/// A next chain id the directory's own pages carry: a split would
/// give it to a list.
#[pg_test]
fn a_next_chain_id_of_the_directorys_is_refused() {
    install_am_opclasses();
    let vectors = gaussian_mixture(353, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("dir_next_id");
    let oid = build_in_groups(&case, &vectors, 2);
    split_with(oid, |index, meta| {
        assert!(meta.n_lists < meta.centers_chain);
        // `next_chain_id`, in the payload.
        crate::engine::metapage::test_write_u32(
            index,
            88,
            meta.centers_chain,
        );
    });
    let stored = index_meta(&case.index()).centers_chain;
    assert_eq!(split_state(oid).next_chain_id, stored);

    let error = error_of(|| {
        crate::am::test_vacuum_cleanup(oid, false);
    });

    assert_sql_error(&error, "XX002", &["next_chain_id"]);
}

/// Lists of a first, a middle and the last group outgrow the bound in
/// turn: their halves stay in the group, on the page of the old entry
/// and at the end of the group's chain, the other groups' pages are
/// left as they are, and the entries after them move up. At two
/// entries a page and three splits a group or more, a publish finds
/// the group's last page full and with room, and the old entry on it
/// and before it.
#[pg_test]
fn a_split_stays_in_its_lists_group() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(313, 600, 1_408, 6);
    let case = SplitCase {
        built: 600,
        options: "n_lists = 6, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("dir_split")
    };
    let oid = build_in_groups(&case, &vectors, 3);
    // Lists k-means left past the bound, which only rises from here.
    crate::am::test_vacuum_cleanup(oid, false);
    let mut next = 1_000;
    let mut splits = [0; 3];

    for round in 0..6 {
        let group = [0, 2, 1][round % 3];
        let (lists, pages) = directory_groups(oid);
        // The group's first list grows, whose entry is on its first
        // page.
        let entry = lists[..group].iter().map(Vec::len).sum();
        let center = split_centroid(oid, entry);
        let grown = 400 << (round / 3);
        for (row, noise) in
            uniform_random_vectors(400 + round as u64, grown, 1_408)
                .into_iter()
                .enumerate()
        {
            let near: Vec<f32> = center
                .iter()
                .zip(noise)
                .map(|(c, x)| c + (x - 0.5) * 0.02)
                .collect();
            Spi::run_with_args(
                r#"
                    INSERT INTO dir_split
                    VALUES
                        ($1, $2::VECTOR)
                "#,
                &[
                    (next + row as i64).into(),
                    vector_literal(&near).into(),
                ],
            )
            .expect("insert a row");
        }
        next += grown as i64;
        let rows = split_rows(oid);

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert!(
            done.splits > 0 && done.failed.is_empty(),
            "{done:?}"
        );
        assert_eq!(done.unsplit, Default::default(), "{done:?}");
        assert_eq!(split_rows(oid), rows, "every row listed");
        let (now, now_pages) = directory_groups(oid);
        for g in (0..3).filter(|&g| g != group) {
            assert_eq!(now[g], lists[g], "round {round}, group {g}");
            assert_eq!(now_pages[g], pages[g], "round {round}");
        }
        assert_eq!(
            now[group].len(),
            lists[group].len() + done.splits as usize,
            "round {round}"
        );
        assert!(!now[group].contains(&lists[group][0]));
        splits[group] += done.splits;

        // The directory's own pages are none of the freed.
        let past = crate::am::test_vacuum_cleanup(oid, true);
        assert!(past.freed > 0 && past.failed.is_empty(), "{past:?}");
        assert_eq!(directory_groups(oid), (now, now_pages));
        assert_eq!(split_rows(oid), rows);
    }
    assert!(splits.iter().all(|&n| n >= 3), "{splits:?}");
}

/// Several lists of different groups split in one VACUUM: each split
/// moves the numbers of the lists still to split.
#[pg_test]
fn one_vacuum_splits_lists_of_every_group() {
    use crate::engine::build::TEST_DIRECTORY_GROUPS;

    install_am_opclasses();
    let vectors = gaussian_mixture(317, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("dir_queue");
    TEST_DIRECTORY_GROUPS.set(Some(5));

    let done = split_and_check(&case, "<->", &vectors);

    TEST_DIRECTORY_GROUPS.set(None);
    let meta = index_meta(&case.index());
    assert_eq!(meta.n_groups, 5);
    let (lists, _) = directory_groups(split_oid(&case.index()));
    let split = lists
        .iter()
        .filter(|group| {
            group.iter().any(|&id| id > meta.centers_chain)
        })
        .count();
    assert!(split > 1 && done.splits > 5, "{lists:?}");
}

/// A walk that meets a page of another chain, as one of an old
/// directory's reused would be: with the metapage moved on it starts
/// again, and with it unmoved the index is corrupt.
#[pg_test]
fn a_directory_page_of_another_chain_is_not_read() {
    install_am_opclasses();
    let vectors = gaussian_mixture(331, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("dir_other_chain");
    let oid = build_in_groups(&case, &vectors, 2);
    let old = index_meta(&case.index());
    assert!(crate::am::test_vacuum_cleanup(oid, false).splits > 0);
    let new = index_meta(&case.index());

    let entries = split_with(oid, |index, meta| {
        // An old metapage, whose center page is now a list's.
        let list_page =
            crate::engine::scan::cached_directory(index, meta)
                .list_head(0);
        let stale = crate::engine::metapage::MetaPage {
            centers_start: list_page,
            ..old
        };
        crate::engine::cache::put_meta(index, stale);

        crate::engine::scan::cached_directory(index, &stale)
            .n_entries()
    });
    assert_eq!(entries, new.n_lists as usize);

    let error = error_of(|| {
        split_with(oid, |index, meta| {
            let list_page =
                crate::engine::scan::cached_directory(index, meta)
                    .list_head(0);
            let wrong = crate::engine::metapage::MetaPage {
                centers_start: list_page,
                ..*meta
            };
            crate::engine::chain::Walker::new(index)
                .list_heads(&wrong);
        })
    });
    assert_sql_error(
        &error,
        "XX002",
        &["corrupt centroid directory", "has chain id"],
    );
}

/// Center pages of more or fewer groups than the metapage counts, to
/// every walk.
#[pg_test]
fn the_directory_walks_refuse_another_number_of_groups() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(337, 1_000, 8, 8);
    let case = SplitCase {
        built: 1_000,
        options: "n_lists = 8, seed = 7",
        ..SplitCase::new("dir_group_count")
    };
    let oid = build_in_groups(&case, &vectors, 3);
    for (stored, part) in [
        (4, "more entries across its center pages"),
        (2, "fewer entries across its center pages"),
    ] {
        split_with(oid, |index, meta| {
            crate::engine::scan::test_corrupt_directory_n_entries(
                index,
                meta.centers_start,
                stored,
            )
        });
        // The caches drop the directory between commands.
        Spi::run("SELECT 1").unwrap();
        let count = "than the metapage's n_groups (3)";
        let read = error_of(|| {
            split_rows(oid);
        });
        assert_sql_error(&read, "XX002", &[part, count]);
        let cleanup = error_of(|| {
            crate::am::test_vacuum_cleanup(oid, true);
        });
        assert_sql_error(&cleanup, "XX002", &[part, count]);
    }
}

/// A copy of a row goes to the list the build gave the row, by its
/// nearest groups, also where another list is nearer.
#[pg_test]
fn an_insert_goes_to_the_list_a_build_gives() {
    use crate::engine::{build::TEST_GROUPED_LISTS, metric::Metric};

    install_am_opclasses();
    let (n, lists) = (4_000, 400);
    // Spread out, so that a row's nearest list can lie in none of
    // its groups.
    let mut vectors = uniform_random_vectors(359, n, 24);
    vectors.extend_from_within(..500);
    for (table, opclass, metric) in [
        ("dir_insert_l2", "vector_l2_ops", Metric::L2),
        ("dir_insert_cos", "vector_cosine_ops", Metric::Cosine),
    ] {
        let case = SplitCase {
            opclass,
            built: n,
            options: "n_lists = 400, seed = 7",
            ..SplitCase::new(table)
        };
        TEST_GROUPED_LISTS.set(Some(lists));
        let oid = case.build(&vectors);
        TEST_GROUPED_LISTS.set(None);

        let ids = ids_by_ctid(table);
        let mut list_of = vec![usize::MAX; vectors.len() + 1];
        let mut farther = 0;
        split_with(oid, |index, meta| {
            assert!(meta.n_groups > 32, "{}", meta.n_groups);
            let directory =
                crate::engine::scan::cached_directory(index, meta);
            for list in 0..directory.n_entries() {
                for tid in crate::engine::split::test_tail_tids(
                    index, meta, list,
                ) {
                    list_of[ids[&ctid_to_id(&tid)] as usize] = list;
                }
            }
            for id in 1..=500 {
                let ranked =
                    directory.ranked(metric, &vectors[id - 1]);
                farther += usize::from(ranked[0].0 != list_of[id]);
            }
        });
        for id in 1..=500 {
            assert_eq!(
                list_of[n + id],
                list_of[id],
                "{opclass}, row {id}"
            );
        }
        assert!(farther > 0, "premise: some have a nearer list");
    }
}

/// Each row's id by its ctid.
fn ids_by_ctid(
    table: &str
) -> std::collections::HashMap<String, i64> {
    ctid_map(table)
        .into_iter()
        .map(|(id, tid)| (tid, id.parse().unwrap()))
        .collect()
}

/// The ids of the rows in the first `keep` lists of a ranking.
fn ids_ranked(
    oid: pg_sys::Oid,
    table: &str,
    ranking: crate::engine::cache::Ranking,
    query: &[f32],
    keep: usize,
) -> Vec<i64> {
    let ids = ids_by_ctid(table);
    let mut found: Vec<i64> = split_with(oid, |index, meta| {
        crate::engine::scan::cached_directory(index, meta)
            .ranked_first(ranking, meta.metric, query, keep)
            .into_iter()
            .flat_map(|(list, _)| {
                crate::engine::split::test_tail_tids(
                    index, meta, list,
                )
            })
            .map(|tid| ids[&ctid_to_id(&tid)])
            .collect()
    });
    found.sort_unstable();

    found
}

/// Only an unfiltered scan's first batch takes the nearest groups'
/// lists first: a filtered one takes the nearest lists, and so does
/// an iterative one, `auto`'s second included.
#[pg_test]
fn only_an_unfiltered_first_batch_ranks_by_groups() {
    use crate::engine::{
        build::TEST_DIRECTORY_GROUPS,
        cache::{Ranking, TEST_RANKED_GROUPS},
    };

    install_am_opclasses();
    let vectors = uniform_random_vectors(367, 2_000, 8);
    let case = SplitCase {
        built: 2_000,
        tenant: Some(|_| Some(1)),
        options: "n_lists = 40, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("dir_ranked")
    };
    TEST_DIRECTORY_GROUPS.set(Some(8));
    let oid = case.build(&vectors);
    TEST_DIRECTORY_GROUPS.set(None);
    TEST_RANKED_GROUPS.set(Some(1));
    // Four lists, and every row of them.
    run_sql(
        r#"
            SET cubelet.scan_fraction = 0.1;

            SET cubelet.rescore_multiplier = 100;

            SET cubelet.scan_prune = OFF;

            SET cubelet.force_scan_mode = 'h';
        "#,
    );
    let query = vectors
        .iter()
        .find(|query| {
            let first = |ranking| {
                ids_ranked(oid, case.table, ranking, query, 1)
            };

            first(Ranking::Every) != first(Ranking::ByGroups)
        })
        .expect("a query whose nearest list is in another group");
    let lists =
        |ranking| ids_ranked(oid, case.table, ranking, query, 4);
    let scan = |filter: &str, limit| {
        let rows =
            ranked_rows(case.table, filter, query, limit, false);
        let mut ids: Vec<i64> = rows.iter().map(|r| r.0).collect();
        ids.sort_unstable();

        ids
    };

    set_iterative_scan("off");
    assert_eq!(scan("true", 2_000), lists(Ranking::ByGroups));
    assert_eq!(scan("tenant = 1", 2_000), lists(Ranking::Every));
    reset_iterative_scan();
    let all: Vec<i64> = (1..=2_000).collect();
    assert_eq!(
        scan("true", 2_000),
        all,
        "auto goes on to every list"
    );
    set_iterative_scan("relaxed_order");
    let nearest = ranked_rows(case.table, "true", query, 1, true);
    let found = ranked_rows(case.table, "true", query, 1, false);
    assert_eq!(found, nearest, "in the nearest list");
    assert_eq!(scan("true", 2_000), all);
    reset_iterative_scan();
    TEST_RANKED_GROUPS.set(None);
}

/// A build's calibration and a later one count what a ranking by
/// groups misses: with one group ranked first they probe more lists.
#[pg_test]
fn calibrations_count_what_the_groups_miss() {
    use crate::engine::cache::TEST_RANKED_GROUPS;

    install_am_opclasses();
    // The sixteen lists of a group are any lists, as the test cuts
    // them, so most of the first ones are far.
    let vectors = uniform_random_vectors(373, 4_000, 16);
    let case = |table| SplitCase {
        built: 4_000,
        options: "n_lists = 64, small_n_threshold = 100, seed = 7",
        ..SplitCase::new(table)
    };
    let (every, by_groups) =
        (case("dir_calib_every"), case("dir_calib_groups"));

    build_in_groups(&every, &vectors, 4);
    TEST_RANKED_GROUPS.set(Some(1));
    build_in_groups(&by_groups, &vectors, 4);

    let probes = |case: &SplitCase<'_>| {
        let meta = index_meta(&case.index());
        assert!(meta.calibrated());

        meta.default_nprobe()
    };
    let before = probes(&every);
    assert!(probes(&by_groups) > before, "{before}");
    Spi::run_with_args(
        r#"
            SELECT *
            FROM cubelet.recalibrate($1::REGCLASS)
        "#,
        &[every.index().into()],
    )
    .expect("recalibrate");
    TEST_RANKED_GROUPS.set(None);
    assert_eq!(index_meta(&every.index()).n_groups, 4);
    assert!(probes(&every) > before, "{before}");
}

/// A group on several directory pages, two entries each, is ranked as
/// one: the first half of the lists probed is the nearer group's,
/// told from the pages' bytes.
#[pg_test]
fn a_group_of_several_pages_is_ranked_whole() {
    use crate::engine::{
        build::TEST_DIRECTORY_GROUPS,
        cache::TEST_RANKED_GROUPS,
        metric::{Metric, exact_distance},
    };

    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(379, 800, 1_408, 8);
    assert_eq!(crate::engine::pages::dir_entries_per_page(1_408), 2);
    let case = SplitCase {
        built: 800,
        options: "n_lists = 8, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("dir_wide_groups")
    };
    TEST_DIRECTORY_GROUPS.set(Some(2));
    case.build(&vectors);
    TEST_DIRECTORY_GROUPS.set(None);
    let decoded = rq_decode(&case.index(), false);
    let ids = ids_by_ctid(case.table);
    let nearest = |to: &[Vec<f32>], query: &[f32]| -> Vec<usize> {
        let d =
            |i: &usize| exact_distance(Metric::L2, query, &to[*i]);
        let mut order: Vec<usize> = (0..to.len()).collect();
        order.sort_by(|a, b| d(a).total_cmp(&d(b)));

        order
    };
    let centers: Vec<Vec<f32>> =
        decoded.centers.iter().map(|c| c.0.clone()).collect();
    assert_eq!((centers.len(), decoded.centers[0].1), (2, 4));
    run_sql(
        r#"
            SET cubelet.scan_fraction = 0.5;

            SET cubelet.rescore_multiplier = 100;
        "#,
    );
    set_iterative_scan("off");
    TEST_RANKED_GROUPS.set(Some(1));
    let mut other = 0;

    for query in vectors.iter().step_by(97) {
        let group = nearest(&centers, query)[0];
        let lists = 4 * group..4 * (group + 1);
        let every = &nearest(&decoded.centroids, query)[..4];
        other +=
            usize::from(every.iter().any(|l| !lists.contains(l)));
        let mut want: Vec<i64> = decoded.lists[lists]
            .iter()
            .flatten()
            .map(|r| ids[&format!("{}:{}", r.tid.0, r.tid.1)])
            .collect();
        want.sort_unstable();
        let mut got: Vec<i64> =
            ranked_rows(case.table, "true", query, 800, false)
                .into_iter()
                .map(|row| row.0)
                .collect();
        got.sort_unstable();
        assert_eq!(got, want);
    }
    TEST_RANKED_GROUPS.set(None);
    reset_iterative_scan();
    assert!(other > 0, "premise: a nearer list in the other group");
}

/// A center whose group has no page is a corrupt index: the groups
/// after it would be taken for it.
#[pg_test]
fn a_group_without_a_page_is_refused() {
    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(383, 1_000, 8, 8);
    let case = SplitCase {
        built: 1_000,
        options: "n_lists = 8, seed = 7",
        ..SplitCase::new("dir_no_page")
    };
    let oid = build_in_groups(&case, &vectors, 3);
    split_with(oid, |index, meta| {
        use crate::engine::{
            buffer::{self, Image, Lock},
            metapage::INVALID_BLOCK,
            pages::DIR_HEADER_SIZE,
        };
        let mut page =
            index.read(meta.centers_start, Lock::Exclusive);
        // The first center's list head, past its 8 components and
        // their scale.
        let at = DIR_HEADER_SIZE + 2 * 8 + 4;
        buffer::write(
            index,
            [(&mut page, Image::Delta)],
            |[image]| {
                image.contents_mut()[at..at + 4]
                    .copy_from_slice(&INVALID_BLOCK.to_le_bytes())
            },
        );
        drop(page);
        index.invalidate_relcache();
    });
    // The caches drop the directory between commands.
    Spi::run("SELECT 1").unwrap();

    let error = error_of(|| {
        split_rows(oid);
    });

    assert_sql_error(&error, "XX002", &["has no page"]);
}

/// A center page that names one group twice is a corrupt index, not
/// one group less or a group's lists twice, though the lists add up.
#[pg_test]
fn a_group_named_twice_is_refused() {
    use crate::engine::{
        buffer::{self, Image, Lock},
        pages::DIR_HEADER_SIZE,
    };

    install_am_opclasses();
    let vectors = deterministic_clustered_vectors(389, 1_000, 8, 8);
    for (table, group) in [("dir_twice", 1), ("dir_twice_apart", 2)] {
        let case = SplitCase {
            built: 1_000,
            options: "n_lists = 8, seed = 7",
            ..SplitCase::new(table)
        };
        let oid = build_in_groups(&case, &vectors, 4);
        let (lists, _) = directory_groups(oid);
        assert!(lists.iter().all(|l| l.len() == 2), "premise");
        split_with(oid, |index, meta| {
            let mut page =
                index.read(meta.centers_start, Lock::Exclusive);
            // A center's 8 components and scale, first block and
            // chain id.
            let entry = 2 * 8 + 3 * 4;
            let first = DIR_HEADER_SIZE + 2 * 8 + 4;
            buffer::write(
                index,
                [(&mut page, Image::Delta)],
                |[image]| {
                    image.contents_mut().copy_within(
                        first..first + 8,
                        first + group * entry,
                    )
                },
            );
            drop(page);
            index.invalidate_relcache();
        });
        // The caches drop the directory between commands.
        Spi::run("SELECT 1").unwrap();

        let error = error_of(|| {
            split_rows(oid);
        });

        assert_sql_error(&error, "XX002", &["is named twice"]);
    }
}
