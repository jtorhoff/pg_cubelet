// Groups of lists VACUUM makes anew (`engine::regroup`).

/// A cleanup under which an index of `lists` lists or more can
/// outgrow its groups.
fn regroup_from(
    lists: usize,
    oid: pg_sys::Oid,
    removable: bool,
) -> crate::engine::split::Outcome {
    use crate::engine::build::TEST_GROUPED_LISTS;

    TEST_GROUPED_LISTS.set(Some(lists));
    let done = crate::am::test_vacuum_cleanup(oid, removable);
    TEST_GROUPED_LISTS.set(None);

    done
}

/// The blocks of the directory's own pages.
fn directory_blocks(
    oid: pg_sys::Oid
) -> std::collections::HashSet<pg_sys::BlockNumber> {
    let (chains, blocks) = split_with(oid, |index, meta| {
        let blocks =
            crate::engine::chain::Walker::new(index).dir_blocks(meta);

        (
            meta.centers_chain,
            blocks.iter().map(|b| b.block).collect::<Vec<_>>(),
        )
    });
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let index = Spi::get_one_with_args::<String>(
        "SELECT $1::REGCLASS::TEXT",
        &[oid.into()],
    )
    .unwrap()
    .unwrap();
    let mut out: std::collections::HashSet<_> =
        blocks.into_iter().collect();
    let mut block = index_meta(&index).centers_start;
    while block != crate::engine::metapage::INVALID_BLOCK {
        let page = rq_page(&index, block);
        let at = |at: usize| {
            u32::from_le_bytes(page[at..at + 4].try_into().unwrap())
        };
        assert_eq!(at(24 + 8), chains, "a center page");
        assert!(out.insert(block));
        block = at(24);
    }

    out
}

/// Each list of `index` lies in the group whose center is nearest to
/// its centroid, by every distance compared, and no group is empty.
/// Returns the groups' sizes.
fn assert_lists_are_with_their_centers(index: &str) -> Vec<usize> {
    let decoded = rq_decode(index, false);
    let distance = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum()
    };
    let mut lists = decoded.centroids.iter();
    for (g, (own, n)) in decoded.centers.iter().enumerate() {
        assert!(*n > 0, "group {g}");
        for centroid in lists.by_ref().take(*n) {
            let least = decoded
                .centers
                .iter()
                .map(|(center, _)| distance(center, centroid))
                .fold(f64::INFINITY, f64::min);
            let own = distance(own, centroid);
            assert!(own <= least + 1e-5, "group {g}: {own}, {least}");
        }
    }
    assert_eq!(lists.len(), 0);

    decoded.centers.iter().map(|c| c.1).collect()
}

/// An index of one group that has the lists for more gets them, each
/// list as it was: with one entry a list page to hold and with many,
/// for L2 and for unit centroids. The old directory's pages, and no
/// other, are freed past the stamp; the next VACUUMs keep the groups.
#[pg_test]
fn vacuum_groups_the_lists_of_an_outgrown_index() {
    install_am_opclasses();
    for (table, opclass, op, dim) in [
        ("regroup_l2", "vector_l2_ops", "<->", 8),
        ("regroup_cos", "vector_cosine_ops", "<=>", 8),
        ("regroup_wide", "vector_l2_ops", "<->", 960),
    ] {
        let vectors = gaussian_mixture(401, 1_200, dim, 30, 2.0);
        let case = SplitCase {
            opclass,
            built: vectors.len(),
            options: "n_lists = 60, seed = 7",
            ..SplitCase::new(table)
        };
        let oid = case.build(&vectors);
        // Lists k-means left past the bound.
        let first = crate::am::test_vacuum_cleanup(oid, false);
        assert_eq!(first.regrouped, None, "premise: few lists");
        crate::am::test_vacuum_cleanup(oid, true);
        let old = index_meta(&case.index());
        let old_blocks = directory_blocks(oid);
        let lists = |oid| {
            split_with(oid, |index, meta| {
                let directory = crate::engine::scan::cached_directory(
                    index, meta,
                );
                let mut lists: Vec<_> = (0..directory.n_entries())
                    .map(|i| {
                        let bits: Vec<u32> = directory
                            .centroid(i)
                            .iter()
                            .map(|x| x.to_bits())
                            .collect();

                        (
                            directory.chain_id(i),
                            directory.list_head(i),
                            bits,
                        )
                    })
                    .collect();
                lists.sort_unstable();

                lists
            })
        };
        let near = || -> Vec<Vec<i64>> {
            (0..vectors.len())
                .step_by(97)
                .map(|q| {
                    split_nearest(table, op, &vectors[q], 10, false)
                })
                .collect()
        };
        let (old_lists, old_near) = (lists(oid), near());

        // Too few lists by one, then enough.
        let n_lists = old.n_lists as usize;
        let few = regroup_from(n_lists + 1, oid, false);
        assert!(few.is_empty(), "{few:?}");
        let done = regroup_from(n_lists, oid, false);

        let new = index_meta(&case.index());
        assert_eq!(done.regrouped, Some(new.n_groups), "{done:?}");
        assert_eq!((old.n_groups, done.splits), (1, 0));
        assert!((8..=16).contains(&new.n_groups), "{new:?}");
        assert_ne!(new.generation, old.generation);
        assert_eq!(lists(oid), old_lists, "{table}: no list changed");
        let sizes =
            assert_lists_are_with_their_centers(&case.index());
        assert_eq!(sizes.iter().sum::<usize>(), n_lists);
        assert_eq!(near(), old_near, "{table}");
        let state = split_state(oid);
        assert!(!state.interrupted && state.recycle.is_some());
        assert!(state.next_chain_id > new.centers_chain);

        let past = regroup_from(n_lists, oid, true);
        assert_eq!(past.freed as usize, old_blocks.len(), "{past:?}");
        assert_eq!(past.regrouped, None, "the groups are kept");
        assert!(directory_blocks(oid).is_disjoint(&old_blocks));
        assert_eq!(split_rows(oid), vectors.len());
        assert_eq!(near(), old_near, "{table}, freed");
        assert!(regroup_from(n_lists, oid, true).is_empty());
    }
}

/// The limit a build groups lists from is VACUUM's: 1,000 lists.
#[pg_test]
fn vacuum_groups_a_thousand_lists() {
    install_am_opclasses();
    let vectors = uniform_random_vectors(409, 4_000, 8);
    for (table, lists, n_groups) in [
        ("regroup_999", 999, None),
        ("regroup_1000", 1_000, Some(64)),
    ] {
        let options = format!("n_lists = {lists}, seed = 7");
        let case = SplitCase {
            built: vectors.len(),
            options: &options,
            ..SplitCase::new(table)
        };
        let oid = build_in_groups(&case, &vectors, 1);

        let done = crate::am::test_vacuum_cleanup(oid, false);

        assert_eq!(done.splits, 0, "premise: {done:?}");
        assert_eq!(done.regrouped.is_some(), n_groups.is_some());
        if let Some(most) = n_groups {
            assert!(done.regrouped > Some(most / 2), "{done:?}");
            assert!(done.regrouped <= Some(most), "{done:?}");
        }
    }
}

/// Splits that bring the lists a build groups: the same VACUUM
/// groups them, halves included, and frees no page of theirs later.
#[pg_test]
fn one_vacuum_splits_lists_and_then_groups_them() {
    install_am_opclasses();
    let vectors = gaussian_mixture(419, 4_000, 8, 40, 2.0);
    let case = SplitCase::new("regroup_split");
    let oid = case.build(&vectors);
    let built = index_meta(&case.index());

    let done = regroup_from(built.n_lists as usize + 1, oid, false);

    let meta = index_meta(&case.index());
    assert!(done.splits > 0 && done.failed.is_empty(), "{done:?}");
    assert_eq!(meta.n_lists, built.n_lists + done.splits);
    assert_eq!(done.regrouped, Some(meta.n_groups), "{done:?}");
    assert!(meta.n_groups > 4, "{meta:?}");
    assert_lists_are_with_their_centers(&case.index());
    assert!(!split_state(oid).interrupted);
    assert_eq!(split_rows(oid), vectors.len());
    let past = crate::am::test_vacuum_cleanup(oid, true);
    assert!(past.freed > 0 && past.failed.is_empty(), "{past:?}");
    assert_eq!(split_rows(oid), vectors.len());
    let recall = split_recall(
        case.table,
        "<->",
        &vectors,
        (0..vectors.len()).step_by(97),
    );
    assert!(recall >= 0.9, "recall@10 {recall}");
}

/// A row inserted while the new groups are written, and one whose
/// insert chose its list in the old directory and appends once the
/// new is published, are found.
#[pg_test]
fn inserts_go_on_while_the_lists_are_grouped() {
    install_am_opclasses();
    let vectors = gaussian_mixture(421, 1_200, 8, 30, 2.0);
    let case = SplitCase {
        built: vectors.len(),
        options: "n_lists = 60, seed = 7",
        ..SplitCase::new("regroup_inserts")
    };
    let oid = case.build(&vectors);
    crate::am::test_vacuum_cleanup(oid, false);
    let insert = |id: i64, vector: &[f32]| {
        Spi::run_with_args(
            r#"
                INSERT INTO regroup_inserts
                VALUES
                    ($1, $2::VECTOR)
            "#,
            &[id.into(), vector_literal(vector).into()],
        )
        .expect("insert a row");
    };
    let (during, across) =
        (split_centroid(oid, 3), split_centroid(oid, 41));

    // The insert's own append sets off the VACUUM, in the middle of
    // which another insert runs.
    let row = during.clone();
    crate::engine::regroup::TEST_AFTER_GROUP
        .set(Some(Box::new(move || insert(8_001, &row))));
    crate::engine::insert::TEST_BEFORE_APPEND.set(Some(Box::new(
        move || {
            let done = regroup_from(60, oid, false);
            assert!(done.regrouped.is_some(), "{done:?}");
        },
    )));
    insert(8_002, &across);

    assert!(
        crate::engine::regroup::TEST_AFTER_GROUP.take().is_none(),
        "premise: a row came during it"
    );
    assert!(index_meta(&case.index()).n_groups > 1);
    assert_eq!(split_rows(oid), vectors.len() + 2);
    for (id, row) in [(8_001, during), (8_002, across)] {
        let near = split_nearest(case.table, "<->", &row, 1, false);
        assert_eq!(near, [id]);
    }
}

/// A walk of the old directory as the new one is published, and its
/// pages reused, reads the new.
#[pg_test]
fn a_walk_of_the_directory_across_new_groups_starts_again() {
    install_am_opclasses();
    let vectors = gaussian_mixture(431, 1_200, 8, 30, 2.0);
    let case = SplitCase {
        built: vectors.len(),
        options: "n_lists = 60, seed = 7",
        ..SplitCase::new("regroup_walk")
    };
    let oid = case.build(&vectors);
    let old = index_meta(&case.index());
    crate::engine::scan::TEST_DIRECTORY_READ.set(Some(Box::new(
        move || {
            assert!(regroup_from(60, oid, false).regrouped.is_some());
        },
    )));
    let read = |meta| {
        split_with(oid, |index, _| {
            // The metapage as it was, and no directory.
            crate::engine::cache::put_meta(index, meta);
            let directory =
                crate::engine::scan::cached_directory(index, &meta);

            (directory.group_sizes(), directory.chain(0).generation)
        })
    };

    let (sizes, generation) = read(old);

    let new = index_meta(&case.index());
    assert_eq!(sizes.len(), new.n_groups as usize);
    assert_eq!(generation, new.generation);
    assert!(regroup_from(60, oid, true).freed > 0);
    assert_eq!(read(old), (sizes, generation), "the pages freed");
}

/// The pages of the index that carry a chain id neither a list nor
/// the directory has.
fn unnamed_pages(oid: pg_sys::Oid) -> usize {
    let named = directory_blocks(oid);
    let (lists, blocks, stats) = split_with(oid, |index, meta| {
        (
            crate::engine::vacuum::debug_list_pages(index, meta)
                .into_iter()
                .map(|(_, block, _, _, _)| block as u32)
                .collect::<std::collections::HashSet<_>>(),
            index.n_blocks(),
            meta.stats_start,
        )
    });

    (1..blocks)
        .filter(|b| {
            *b != stats && !named.contains(b) && !lists.contains(b)
        })
        .count()
}

/// An error once some of the new pages are written: a WARNING, the
/// lists keep their groups, the next VACUUM groups them and a later
/// one frees every page left. A cancel ends the VACUUM, and the next
/// one cleans up after it as well.
#[pg_test]
fn a_stopped_grouping_is_left_to_the_next_vacuum() {
    install_am_opclasses();
    let vectors = gaussian_mixture(433, 1_200, 8, 30, 2.0);
    for (table, code, cancelled) in [
        (
            "regroup_fails",
            PgSqlErrorCode::ERRCODE_DATA_CORRUPTED,
            false,
        ),
        (
            "regroup_cancelled",
            PgSqlErrorCode::ERRCODE_QUERY_CANCELED,
            true,
        ),
    ] {
        let case = SplitCase {
            built: vectors.len(),
            options: "n_lists = 60, seed = 7",
            ..SplitCase::new(table)
        };
        let oid = case.build(&vectors);
        crate::am::test_vacuum_cleanup(oid, false);
        crate::am::test_vacuum_cleanup(oid, true);
        let old = index_meta(&case.index());
        let groups = directory_groups(oid);
        let free = unnamed_pages(oid);
        crate::engine::regroup::TEST_AFTER_GROUP.set(Some(Box::new(
            move || {
                crate::errors::error_with_code(
                    code,
                    "a test failed the grouping".to_string(),
                    None,
                    None,
                )
            },
        )));

        if cancelled {
            let error = error_of(|| {
                regroup_from(60, oid, false);
            });
            crate::engine::build::TEST_GROUPED_LISTS.set(None);
            assert_sql_error(&error, "57014", &["a test failed"]);
            assert_eq!(split_state(oid).recycle, None);
        } else {
            let (done, said) =
                capture_reports(|| regroup_from(60, oid, false));
            assert!(done.is_empty(), "{done:?}");
            let warned = split_said(&said, "grouping the lists anew");
            assert!(warned.message.contains("a test failed"));
            let detail = &warned.detail;
            assert!(detail.contains("XX001"), "{warned:?}");
            assert!(detail.contains("keep their groups"));
            assert!(split_state(oid).recycle.is_some(), "stamped");
        }

        assert_eq!(split_state(oid).interrupted, cancelled);
        let kept = index_meta(&case.index());
        assert_eq!(kept.generation, old.generation, "{table}");
        assert_eq!(directory_groups(oid), groups, "{table}");
        assert!(unnamed_pages(oid) > 0, "premise: pages written");
        let next = regroup_from(60, oid, false);
        assert!(next.regrouped.is_some(), "{next:?}");
        assert_eq!(next.repaired, cancelled);
        assert!(!split_state(oid).interrupted);
        let past = crate::am::test_vacuum_cleanup(oid, true);
        assert_eq!(
            past.freed as usize + free,
            unnamed_pages(oid),
            "{table}: every page left is free"
        );
        assert_eq!(split_rows(oid), vectors.len());
    }
}

/// Lists no grouping parts, all their centroids alike, keep the
/// group they have, and nothing is written.
#[pg_test]
fn lists_that_do_not_part_are_not_grouped_again() {
    install_am_opclasses();
    let vectors = vec![vec![1.0; 8]; 200];
    let case = SplitCase {
        built: 200,
        options: "n_lists = 40, small_n_threshold = 100, seed = 7",
        ..SplitCase::new("regroup_alike")
    };
    let oid = case.build(&vectors);
    // The one list with rows is not split: the rows are alike.
    crate::am::test_vacuum_cleanup(oid, false);
    let old = index_meta(&case.index());
    let state = split_state(oid);
    assert_eq!((old.n_lists, old.n_groups), (40, 1));

    let done = regroup_from(40, oid, false);

    assert_eq!(done.regrouped, None, "{done:?}");
    assert_eq!(index_meta(&case.index()).generation, old.generation);
    assert_eq!(split_state(oid), state);
}
