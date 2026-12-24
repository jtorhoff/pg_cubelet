// The centroid directory's two levels: center pages, and the pages of
// each group of lists (`engine::pages` module docs). Builds write one
// group; these cut the lists into several.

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
        for group in blocks.chunk_by(|a, b| a.group == b.group) {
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
    let vectors = deterministic_clustered_vectors(311, 1_000, 960, 8);
    let mut one = None;
    // Two entries a page.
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
/// unit for cosine. Nothing reads it yet, but indexes keep it.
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
                    (f64::from(got) - want).abs() < 1e-5,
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
    let vectors = deterministic_clustered_vectors(313, 600, 960, 6);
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
            uniform_random_vectors(400 + round as u64, grown, 960)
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
