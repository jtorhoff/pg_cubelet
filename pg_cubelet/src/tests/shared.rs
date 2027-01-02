// Centroid directories in shared memory (`engine::shared`).

/// A table of 1,000 rows of 1,000-d in 200 lists: a directory of
/// 1.2 MB, past the least that is shared.
fn shared_table_sql(table: &str) -> String {
    format_sql(
        r#"
            CREATE TABLE %I AS
            SELECT
                g::BIGINT AS id,
                (
                    SELECT
                        ARRAY_AGG(SIN(g * 0.37 + i * (g %% 7))::REAL)
                    FROM GENERATE_SERIES(1, 1000) AS i
                )::VECTOR(1000) AS embedding
            FROM GENERATE_SERIES(1, 1000) AS g;
            CREATE INDEX %I ON %I
            USING cubelet (embedding vector_l2_ops)
            WITH (n_lists = 200, small_n_threshold = 100);
        "#,
        &[&table, &format!("{table}_idx"), &table],
    )
}

/// [`shared_table_sql`]'s index in this backend's transaction.
fn shared_index(table: &str) -> pg_sys::Oid {
    Spi::run(&shared_table_sql(table)).expect("build");

    am_format_oid(&format!("{table}_idx"))
}

/// [`directory_contents`], by entry.
type DirectoryContents = Vec<(Vec<u32>, Vec<u32>, u32, u32)>;

/// Everything a directory says of its entries, floats by bits.
fn directory_contents(
    directory: &crate::engine::cache::Directory
) -> DirectoryContents {
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect();

    (0..directory.n_entries())
        .map(|i| {
            (
                bits(directory.centroid(i)),
                bits(&directory.rotated(i)),
                directory.list_head(i),
                directory.chain_id(i),
            )
        })
        .collect()
}

/// TEST-ONLY: the segments that hold a directory of `index`, for the
/// tests with several sessions.
#[pg_extern]
fn shared_directories(
    index: pgrx::PgRelation
) -> TableIterator<
    'static,
    (
        name!(generation, i32),
        name!(sessions, i32),
        name!(shared, bool),
    ),
> {
    let open = open_index_oid(index.oid());
    let slots = crate::engine::shared::test_slots(open.index());

    TableIterator::new(slots.into_iter().map(
        |(generation, sessions, shared)| {
            (generation as i32, sessions as i32, shared)
        },
    ))
}

/// A large directory is in a segment, holds what a private one does
/// to the bit, and is let go of with its last holder. A session maps
/// a segment once, though the cache let go of it in between.
#[pg_test]
fn a_large_directory_is_shared_until_its_last_holder_is_gone() {
    use crate::engine::{
        cache::is_cached,
        metapage,
        scan::cached_directory,
        shared::{TEST_BYTES, TEST_MOST, test_slots, usage},
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_held"));
    let index = open.index();
    let meta = metapage::read(index);
    let generation = meta.generation;
    let evict = || {
        index.invalidate_relcache();
        crate::pg::command_counter_increment();
        assert!(!is_cached(index.oid()));
        metapage::read(index);
    };
    evict();
    assert_eq!(test_slots(index), []);

    let held = cached_directory(index, &meta);
    assert_eq!(test_slots(index), [(generation, 1, true)]);
    let at = held.centroid(0).as_ptr();
    evict();
    let again = cached_directory(index, &meta);
    assert_eq!(again.centroid(0).as_ptr(), at, "the same memory");
    assert_eq!(test_slots(index), [(generation, 1, true)]);
    let contents = directory_contents(&held);
    assert_eq!(contents, directory_contents(&again));
    // Other tests' too.
    let used = usage().expect("shared memory");
    assert!(used.directories >= 1 && used.bytes > 1_200_000);
    drop((held, again));
    evict();
    assert_eq!(test_slots(index), [], "let go of");

    // Refused: more than any system gives, and more than the
    // directories' part.
    for (bytes, most) in [(Some(1 << 60), None), (None, Some(1000))] {
        TEST_BYTES.set(bytes);
        TEST_MOST.set(most);
        let private = cached_directory(index, &meta);
        TEST_BYTES.set(None);
        TEST_MOST.set(None);
        assert_eq!(test_slots(index), []);
        assert_eq!(contents, directory_contents(&private));
        assert_eq!(private.group_sizes(), [200]);
        drop(private);
        evict();
    }
}

/// The groups of a shared directory are a private one's, for the
/// session that read it and for one that found it: their sizes, the
/// lists a scan ranks first and the list an insert takes.
#[pg_test]
fn a_shared_directory_ranks_by_its_groups() {
    use crate::engine::{
        build::TEST_DIRECTORY_GROUPS,
        cache::{Directory, Ranking, TEST_RANKED_GROUPS},
        metapage,
        metric::Metric,
        scan::cached_directory,
        shared::{TEST_MOST, test_slots},
    };

    install_am_opclasses();
    // More than the 16 an insert looks in.
    TEST_DIRECTORY_GROUPS.set(Some(30));
    let open = open_index_oid(shared_index("shared_groups"));
    TEST_DIRECTORY_GROUPS.set(None);
    let index = open.index();
    let meta = metapage::read(index);
    assert_eq!((meta.n_groups, meta.n_lists), (30, 200), "premise");
    let evict = || {
        index.invalidate_relcache();
        crate::pg::command_counter_increment();
        metapage::read(index);
    };
    evict();
    TEST_MOST.set(Some(0));
    let private = cached_directory(index, &meta);
    TEST_MOST.set(None);
    assert_eq!(test_slots(index), [], "premise: its own copy");
    evict();
    let read = cached_directory(index, &meta);
    evict();
    let found = cached_directory(index, &meta);
    assert_eq!(test_slots(index), [(meta.generation, 1, true)]);

    TEST_RANKED_GROUPS.set(Some(1));
    let said = |directory: &Directory| {
        (0..private.n_entries())
            .map(|list| {
                // Beside each list, so not a tie.
                let query: Vec<f32> = private
                    .centroid(list)
                    .iter()
                    .enumerate()
                    .map(|(i, x)| x + (i % 5) as f32 * 0.01)
                    .collect();
                let ranked = |ranking| {
                    directory.ranked_first(
                        ranking,
                        Metric::L2,
                        &query,
                        20,
                    )
                };

                (
                    ranked(Ranking::ByGroups),
                    ranked(Ranking::Every),
                    directory.nearest(Metric::L2, &query),
                )
            })
            .collect::<Vec<_>>()
    };
    let want = said(&private);
    let differ =
        want.iter().any(|(groups, every, _)| groups != every);
    assert!(differ, "premise: the groups matter");
    for directory in [&read, &found] {
        assert_eq!(directory.group_sizes(), private.group_sizes());
        assert!(said(directory) == want);
    }
    TEST_RANKED_GROUPS.set(None);
}

/// A directory that changes while it is read is read again: others
/// find the new one only, and the segment begun is given back before
/// the wait for the changes to end.
#[pg_test]
fn a_directory_that_changes_while_it_is_read_is_not_shared() {
    use crate::engine::{
        metapage,
        scan::{TEST_DIRECTORY_READ, TEST_NAP, cached_directory},
        shared::test_slots,
    };

    install_am_opclasses();
    let oid = shared_index("shared_race");
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = metapage::read(index);
    TEST_DIRECTORY_READ.set(Some(Box::new(move || {
        let open = open_index_oid(oid);
        let index = open.index();
        let filling = test_slots(index);
        assert_eq!(filling, [(meta.generation, 1, false)]);
        metapage::test_bump_generation(index);
    })));
    let napped = std::rc::Rc::new(std::cell::Cell::new(false));
    let naps = napped.clone();
    TEST_NAP.set(Some(Box::new(move || {
        let open = open_index_oid(oid);
        assert_eq!(test_slots(open.index()), []);
        naps.set(true);
    })));

    let directory = cached_directory(index, &meta);

    assert!(napped.get());
    assert_eq!(test_slots(index), [(meta.generation + 1, 1, true)]);
    assert_eq!(directory.n_entries(), 200);
}

/// An error while a directory is read into shared memory gives back
/// the segment and the lock that keeps others waiting.
#[pg_test]
fn a_corrupt_directory_leaves_no_segment_and_no_lock() {
    use crate::engine::{
        metapage,
        scan::{cached_directory, test_corrupt_directory_n_entries},
        shared::test_slots,
    };

    install_am_opclasses();
    let oid = shared_index("shared_corrupt");
    let open = open_index_oid(oid);
    let index = open.index();
    let meta = metapage::read(index);
    let block = first_group_block(index, &meta);
    test_corrupt_directory_n_entries(index, block, u32::MAX / 2);

    let read = crate::guard::isolated(move || {
        let open = open_index_oid(oid);

        cached_directory(open.index(), &meta).n_entries()
    });

    let message = read.expect_err("corrupt").message;
    assert!(message.contains("corrupt"), "{message}");
    assert_eq!(test_slots(index), []);
    let locks = Spi::get_one_with_args::<i64>(
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                locktype = 'page'
                AND relation = $1
        "#,
        &[oid.into()],
    );
    assert_eq!(locks, Ok(Some(0)));
}

/// A list count the index has no pages for is corrupt, not a reason
/// to take the memory for it.
#[pg_test]
fn a_list_count_past_the_indexs_pages_is_refused() {
    use crate::engine::{metapage, scan::cached_directory, shared};

    install_am_opclasses();
    let oid = shared_index("shared_count");
    {
        let open = open_index_oid(oid);
        metapage::test_corrupt_n_lists(open.index(), 1_000_000);
    }

    let read = crate::guard::isolated(move || {
        let open = open_index_oid(oid);
        let meta = metapage::read(open.index());

        cached_directory(open.index(), &meta).n_entries()
    });

    let message = read.expect_err("corrupt").message;
    assert!(message.contains("more pages than"), "{message}");
    let open = open_index_oid(oid);
    assert_eq!(shared::test_slots(open.index()), []);
}

/// A small directory costs little in each session: no segment.
#[pg_test]
fn a_small_directory_is_not_shared() {
    use crate::engine::{
        metapage, scan::cached_directory, shared::test_slots,
    };

    am_format_native("shared_small", false);
    let open = open_index_oid(am_format_oid("shared_small_idx"));
    let index = open.index();

    let directory = cached_directory(index, &metapage::read(index));

    assert!(directory.n_entries() > 1, "premise");
    assert_eq!(test_slots(index), []);
}

/// Without shared memory a search answers from a private copy. It
/// says so once in the server log, and to `cubelet.doctor()`.
#[pg_test]
fn a_search_without_shared_memory_answers_and_doctor_tells() {
    use crate::engine::shared::{TEST_BYTES, test_slots};

    install_am_opclasses();
    let oid = shared_index("shared_refused");
    let nearest = || {
        Spi::get_one::<Vec<i64>>(
            r#"
                SELECT ARRAY_AGG(id)
                FROM (
                    SELECT id
                    FROM shared_refused
                    ORDER BY embedding <-> (
                                      SELECT embedding
                                      FROM shared_refused
                                      WHERE
                                          id = 17
                                  )
                    LIMIT 10
                ) AS nearest
            "#,
        )
        .expect("search")
        .expect("rows")
    };
    Spi::run("SET LOCAL enable_seqscan = off").expect("set");
    let shared = nearest();
    let open = open_index_oid(oid);
    assert_eq!(test_slots(open.index()).len(), 1, "premise");
    open.index().invalidate_relcache();
    crate::pg::command_counter_increment();
    assert_eq!(test_slots(open.index()), []);

    TEST_BYTES.set(Some(1 << 60));
    for times in [1, 0] {
        let (private, reports) = capture_reports(nearest);
        assert_eq!(private, shared);
        assert_eq!(test_slots(open.index()), []);
        let loud: Vec<_> = reports
            .iter()
            .filter(|r| r.elevel >= pg_sys::LOG as i32)
            .collect();
        assert_eq!(loud.len(), times, "{loud:?}");
        for report in loud {
            assert_eq!(report.elevel, pg_sys::LOG as i32);
            assert!(report.message.contains("is not shared"));
        }
        open.index().invalidate_relcache();
        crate::pg::command_counter_increment();
    }
    TEST_BYTES.set(None);
    let (status, detail, hint) =
        doctor_check(&doctor_rows(), "shared_memory");
    assert_eq!(status, "warn");
    assert!(detail.contains("one found no dynamic"), "{detail}");
    assert!(hint.unwrap().contains("--shm-size"));
}

/// A directory of a new generation takes a segment of its own: who
/// holds the old one keeps it.
#[pg_test]
fn a_new_generation_is_shared_beside_the_one_a_scan_holds() {
    use crate::engine::{
        metapage, scan::cached_directory, shared::test_slots,
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_moved"));
    let index = open.index();
    let meta = metapage::read(index);
    let old = cached_directory(index, &meta);
    let contents = directory_contents(&old);

    metapage::test_bump_generation(index);
    let moved = metapage::read(index);
    assert_eq!(moved.generation, meta.generation + 1);
    let new = cached_directory(index, &moved);

    assert_ne!(
        new.centroid(0).as_ptr(),
        old.centroid(0).as_ptr(),
        "a segment of its own"
    );
    let mut slots = test_slots(index);
    slots.sort_unstable();
    assert_eq!(
        slots,
        [(meta.generation, 1, true), (moved.generation, 1, true)]
    );
    assert_eq!(contents, directory_contents(&old));
    drop(old);
    assert_eq!(test_slots(index), [(moved.generation, 1, true)]);
}

/// [`directory_contents`], the groups, and the order and distances of
/// a cosine search, which go by the norms.
fn directory_says(
    directory: &crate::engine::cache::Directory
) -> (DirectoryContents, Vec<usize>, Vec<(usize, u32)>) {
    let ranked = directory
        .ranked(
            crate::engine::metric::Metric::Cosine,
            directory.centroid(0),
        )
        .into_iter()
        .map(|(entry, distance)| (entry, distance.to_bits()))
        .collect();

    (
        directory_contents(directory),
        directory.group_sizes(),
        ranked,
    )
}

/// A session that waits while a VACUUM splits lists and groups them
/// anew takes the directory shared meanwhile, though outdated since:
/// whole, of its own shape and generation. It gave its old one's
/// memory up for that, and copies from what it got the next time.
#[pg_test]
fn a_waiting_session_takes_a_directory_outdated_since() {
    use crate::engine::{
        metapage,
        scan::{
            TEST_LOAD_BUSY, TEST_NAP, TEST_ROTATED, cached_directory,
        },
        shared::test_slots,
    };

    install_am_opclasses();
    let table = "shared_since";
    let oid = shared_index(table);
    split_insert_into(table, oid, 0, 10_000, 200);
    let open = open_index_oid(oid);
    let index = open.index();
    cached_directory(index, &metapage::read(index));
    metapage::test_bump_generation(index);
    let asked = metapage::read(index);
    let held = std::rc::Rc::new(std::cell::RefCell::new(None));
    let hold = held.clone();
    TEST_LOAD_BUSY.set(true);
    TEST_NAP.set(Some(Box::new(move || {
        let open = open_index_oid(oid);
        let index = open.index();
        assert_eq!(test_slots(index), [], "its old one given up");
        TEST_LOAD_BUSY.set(false);
        metapage::test_bump_generation(index);
        let now = metapage::read(index);
        hold.replace(Some(cached_directory(index, &now)));
        let done = regroup_from(200, oid, false);
        assert!(done.splits > 0, "{done:?}");
        assert!(done.regrouped.is_some(), "{done:?}");
        // Only the one held is left, as another session's would be.
        index.invalidate_relcache();
        crate::pg::command_counter_increment();
        assert_eq!(test_slots(index).len(), 1);
        TEST_LOAD_BUSY.set(true);
    })));

    let got = cached_directory(index, &asked);

    TEST_LOAD_BUSY.set(false);
    let held = held.take().expect("the session napped");
    let now = metapage::read(index);
    let generation = got.chain(0).generation;
    assert_eq!(generation, held.chain(0).generation);
    assert_eq!(generation, asked.generation + 1);
    assert!(now.generation > generation, "outdated");
    assert_eq!(got.n_entries(), asked.n_lists as usize);
    assert!(now.n_lists > asked.n_lists, "premise");
    assert_eq!(got.group_sizes().len(), asked.n_groups as usize);
    assert_ne!(now.n_groups, asked.n_groups, "premise");
    assert_eq!(got.centroid(0).as_ptr(), held.centroid(0).as_ptr());
    assert!(directory_says(&got) == directory_says(&held));

    TEST_ROTATED.set(0);
    let new = cached_directory(index, &now);
    assert_eq!(new.chain(0).generation, now.generation);
    let chains = |directory: &crate::engine::cache::Directory| {
        (0..directory.n_entries())
            .map(|i| directory.chain_id(i))
            .collect::<std::collections::HashSet<u32>>()
    };
    let split = chains(&new).difference(&chains(&got)).count();
    assert!(split > 0, "premise");
    assert_eq!(TEST_ROTATED.get(), split, "the rest copied");
}

/// The next generation's directory takes the entries whose lists are
/// the same from the last one read, and is what a session without
/// that reads, to the bit. Also where there is shared memory for one
/// at a time only: then it is read whole.
#[pg_test]
fn a_new_generation_copies_what_did_not_change() {
    use crate::engine::{
        metapage,
        scan::{TEST_ROTATED, cached_directory},
        shared::{TEST_MOST, test_slots},
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_reused"));
    let index = open.index();
    let read = || {
        TEST_ROTATED.set(0);
        let directory =
            cached_directory(index, &metapage::read(index));

        (directory_says(&directory), TEST_ROTATED.get())
    };
    let (whole, rotated) = read();
    assert_eq!(rotated, 200);
    for (room, want) in [(u64::MAX, 0), (2_000_000, 200)] {
        // One generation goes by unread.
        metapage::test_bump_generation(index);
        metapage::read(index);
        metapage::test_bump_generation(index);
        TEST_MOST.set(Some(room));
        let (copied, rotated) = read();
        TEST_MOST.set(None);

        assert!(copied == whole, "{room}");
        assert_eq!(rotated, want, "{room}");
        let now = metapage::read(index).generation;
        assert_eq!(test_slots(index), [(now, 1, true)], "{room}");
    }
}

/// New groups put the lists in another order: each entry is copied
/// from where it was.
#[pg_test]
fn new_groups_have_every_entry_copied_to_its_place() {
    use crate::engine::{
        metapage,
        scan::{TEST_ROTATED, cached_directory},
    };

    install_am_opclasses();
    let vectors = gaussian_mixture(457, 1_200, 8, 30, 2.0);
    let case = SplitCase {
        built: vectors.len(),
        options: "n_lists = 60, seed = 7",
        ..SplitCase::new("shared_regroup")
    };
    let oid = case.build(&vectors);
    // Lists k-means left past the bound.
    crate::am::test_vacuum_cleanup(oid, false);
    let open = open_index_oid(oid);
    let index = open.index();
    let read = || {
        TEST_ROTATED.set(0);
        let directory =
            cached_directory(index, &metapage::read(index));
        let chains: Vec<u32> = (0..directory.n_entries())
            .map(|i| directory.chain_id(i))
            .collect();

        (directory_says(&directory), chains, TEST_ROTATED.get())
    };
    let (_, before, _) = read();
    assert!(regroup_from(60, oid, false).regrouped.is_some());

    let (copied, after, rotated) = read();

    assert_eq!(rotated, 0);
    assert_ne!(after, before, "premise: another order");
    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    let (whole, _, rotated) = read();
    assert_eq!(rotated, after.len(), "nothing to copy from");
    assert!(copied == whole);
}

/// A damaged page that gives an entry another list's chain id has the
/// centroid read from it all the same, not copied from that list's.
#[pg_test]
fn a_damaged_chain_id_copies_no_other_centroid() {
    use crate::engine::{
        metapage,
        scan::{TEST_ROTATED, cached_directory},
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_damaged"));
    let index = open.index();
    let meta = metapage::read(index);
    let old = cached_directory(index, &meta);
    let other = old.chain_id(1);
    crate::engine::split::test_set_entry_chain_id(
        index, &meta, 0, other,
    );
    metapage::test_bump_generation(index);
    TEST_ROTATED.set(0);

    let new = cached_directory(index, &metapage::read(index));

    assert_eq!(new.chain_id(0), other, "premise");
    assert_eq!(new.centroid(0), old.centroid(0));
    assert_ne!(new.centroid(0), old.centroid(1), "premise");
    assert_eq!(TEST_ROTATED.get(), 1);
}

/// A read that a publish outdates stops early, and the next begins
/// once the generation stays.
#[pg_test]
fn an_outdated_read_stops_and_waits_for_the_last_publish() {
    use crate::engine::{
        metapage,
        scan::{
            TEST_DIRECTORY_READ, TEST_NAP, TEST_ROTATED,
            cached_directory,
        },
    };

    install_am_opclasses();
    // Not shared, so that the metapage it was given is the one read.
    Spi::run("SET LOCAL search_path = pg_temp, public").expect("set");
    let open = open_index_oid(shared_index("shared_stops"));
    let index = open.index();
    assert!(index.is_temporary(), "premise");
    let old = metapage::read(index);
    metapage::test_bump_generation(index);

    let directory = cached_directory(index, &old);

    let generation = old.generation + 1;
    assert_eq!(directory.chain(0).generation, generation);
    let rotated = TEST_ROTATED.replace(0);
    assert!((200..300).contains(&rotated), "{rotated}");

    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    let oid = index.oid();
    let bump = move || {
        let open = open_index_oid(oid);
        metapage::test_bump_generation(open.index());
    };
    TEST_DIRECTORY_READ.set(Some(Box::new(bump)));
    TEST_NAP.set(Some(Box::new(move || {
        bump();
        TEST_NAP.set(Some(Box::new(bump)));
    })));

    let directory = cached_directory(index, &metapage::read(index));

    assert_eq!(directory.chain(0).generation, generation + 3);
    assert_eq!(TEST_ROTATED.get(), 400, "two reads, not three");
}

/// A session with a copy of its own, as there is no shared memory,
/// has its next one copied from that, also once it waited for another
/// session. Without the memory for both it gives the old one up.
#[pg_test]
fn a_private_directory_is_copied_from_the_last_one() {
    use crate::engine::{
        cache::TEST_NO_MEMORY,
        metapage,
        scan::{
            TEST_LOAD_BUSY, TEST_NAP, TEST_ROTATED, cached_directory,
        },
        shared::{TEST_BYTES, test_slots},
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_private"));
    let index = open.index();
    TEST_BYTES.set(Some(1 << 60));
    let old = directory_contents(&cached_directory(
        index,
        &metapage::read(index),
    ));
    for (busy, no_memory, want) in
        [(false, false, 0), (true, false, 0), (false, true, 200)]
    {
        let case = format!("busy {busy}, no memory {no_memory}");
        metapage::test_bump_generation(index);
        TEST_ROTATED.set(0);
        TEST_LOAD_BUSY.set(busy);
        TEST_NAP.set(Some(Box::new(|| TEST_LOAD_BUSY.set(false))));
        TEST_NO_MEMORY.set(no_memory);

        let new = cached_directory(index, &metapage::read(index));

        assert_eq!(TEST_NAP.take().is_none(), busy, "{case}");
        assert!(!TEST_NO_MEMORY.get(), "{case}");
        assert_eq!(TEST_ROTATED.get(), want, "{case}");
        assert!(directory_contents(&new) == old, "{case}");
        assert!(!new.is_shared(), "{case}");
        assert_eq!(test_slots(index), [], "{case}");
    }
    TEST_BYTES.set(None);
}

/// VACUUM's own reads after each split rotate the new halves'
/// centroids alone.
#[pg_test]
fn a_split_has_two_centroids_rotated() {
    use crate::engine::{
        metapage,
        scan::{TEST_ROTATED, cached_directory},
    };

    install_am_opclasses();
    let table = "shared_split";
    let oid = shared_index(table);
    split_insert_into(table, oid, 0, 10_000, 200);
    let open = open_index_oid(oid);
    cached_directory(open.index(), &metapage::read(open.index()));
    TEST_ROTATED.set(0);

    let done = crate::am::test_vacuum_cleanup(oid, false);
    cached_directory(open.index(), &metapage::read(open.index()));

    assert!(done.splits > 0, "{done:?}");
    assert_eq!(TEST_ROTATED.get(), 2 * done.splits as usize);
}

/// A walk ends soon after a publish, not with the last page; one that
/// does not watch goes on.
#[pg_test]
fn a_walk_ends_once_the_generation_moved() {
    use crate::engine::{
        chain::{Misread, Walker},
        metapage,
    };

    install_am_opclasses();
    let open = open_index_oid(shared_index("shared_walk"));
    let index = open.index();
    let meta = metapage::read(index);
    let walk = |walker: Walker<'_>| {
        let mut pages = 0;
        let ended = walker.dir_pages(&meta, |_, _, _| pages += 1);

        (ended, pages)
    };
    let (ended, all) = walk(Walker::new(index));
    assert_eq!(ended, Ok(()));
    assert!(all > 32, "premise: {all} pages");
    let watching = || Walker::new(index).watching(meta.generation);
    assert_eq!(walk(watching()), (Ok(()), all));

    metapage::test_bump_generation(index);

    let (ended, pages) = walk(watching());
    assert_eq!(ended, Err(Misread::Moved));
    assert!(pages <= 16, "{pages} pages");
    assert_eq!(walk(Walker::new(index)), (Ok(()), all));
}

/// A `TRUNCATE` in the transaction that made the table builds in the
/// same file: nothing finds the directory from before.
#[pg_test]
fn a_build_in_the_same_file_forgets_its_shared_directory() {
    use crate::engine::{
        metapage, scan::cached_directory, shared::test_slots,
    };

    install_am_opclasses();
    let oid = shared_index("shared_truncated");
    let open = open_index_oid(oid);
    let file = open.index().file();
    let meta = metapage::read(open.index());
    let held = cached_directory(open.index(), &meta);
    // A `TRUNCATE` wants the table to itself.
    drop(open);

    Spi::run("TRUNCATE shared_truncated").expect("truncate");

    let open = open_index_oid(oid);
    assert_eq!(open.index().file(), file, "premise: the same file");
    assert_eq!(
        test_slots(open.index()),
        [(meta.generation, 1, false)]
    );
    drop(held);
    assert_eq!(test_slots(open.index()), []);
}

/// A temporary table's index is its session's alone.
#[pg_test]
fn a_temporary_indexs_directory_is_not_shared() {
    use crate::engine::{
        metapage, scan::cached_directory, shared::test_slots,
    };

    install_am_opclasses();
    Spi::run("SET LOCAL search_path = pg_temp, public").expect("set");
    let open = open_index_oid(shared_index("shared_temp"));
    let index = open.index();
    assert!(index.is_temporary(), "premise");

    let directory = cached_directory(index, &metapage::read(index));

    assert_eq!(directory.n_entries(), 200);
    assert_eq!(test_slots(index), []);
}

/// TEST-ONLY: keeps other sessions from reading the directory of
/// `index` until this transaction ends, as a slow read would.
#[pg_extern]
fn hold_directory_load(index: pgrx::PgRelation) {
    let open = open_index_oid(index.oid());
    std::mem::forget(
        open.index().try_lock_directory_load().expect("the lock"),
    );
}

/// TEST-ONLY: this session waits `ms` for one that reads a directory.
#[pg_extern]
fn wait_for_directories(ms: i32) {
    crate::engine::scan::TEST_PATIENCE
        .set(Some(std::time::Duration::from_millis(ms as u64)));
}

/// TEST-ONLY: the lists, groups and generation of `index`.
#[pg_extern]
fn directory_shape(index: pgrx::PgRelation) -> Vec<i32> {
    split_with(index.oid(), |_, meta| {
        [meta.n_lists, meta.n_groups, meta.generation]
            .map(|n| n as i32)
            .to_vec()
    })
}

/// Sessions that want a directory at the same time read it once and
/// map one segment, which goes with the last of them, a session's
/// exit included.
#[pg_test]
fn sessions_share_one_directory_until_the_last_exits() {
    let db = "cubelet_shared_directory";
    let conninfo = concurrent_db(db);
    dblink_exec(&conninfo, &shared_table_sql("shared_all"));
    let sessions = ["shared_a", "shared_b", "shared_c", "shared_d"];
    for session in sessions.into_iter().chain(["shared_hold"]) {
        Spi::run_with_args(
            "SELECT dblink_connect($1, $2)",
            &[session.into(), conninfo.as_str().into()],
        )
        .expect("connect");
    }
    for session in sessions {
        // A cursor with more to come holds its directory, whatever
        // the cache lets go of meanwhile.
        dblink_exec(
            session,
            r#"
                SET enable_seqscan = off;
                SET enable_sort = off;
                SET cubelet.iterative_scan = relaxed_order;
                SET cubelet.scan_fraction = 0.05;
                BEGIN;
                DECLARE near CURSOR FOR
                SELECT id
                FROM shared_all
                ORDER BY
                    embedding <-> (
                        SELECT embedding
                        FROM shared_all
                        WHERE id = 17
                    )
            "#,
        );
    }
    // The segments, by a session that maps none.
    let slots = || {
        Spi::get_one_with_args::<String>(
            r#"
                SELECT v
                FROM DBLINK($1, $2) AS t(v TEXT)
            "#,
            &[
                conninfo.as_str().into(),
                r#"
                    SELECT STRING_AGG(sessions || ' ' || shared, ', ')
                    FROM tests.shared_directories('shared_all_idx')
                "#
                .into(),
            ],
        )
        .expect("slots")
    };
    let wait_for = |what: &str, done: &dyn Fn() -> bool| {
        for _ in 0..3_000 {
            if done() {
                return;
            }
            Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
        }
        panic!("never: {what}; the segments: {:?}", slots());
    };
    assert_eq!(slots(), None);

    // All four are at it before the first can read.
    dblink_exec(
        "shared_hold",
        r#"
            BEGIN;
            DO $$
                BEGIN
                    PERFORM
                        tests.hold_directory_load('shared_all_idx');
                END
            $$
        "#,
    );
    for session in sessions {
        Spi::run_with_args(
            "SELECT dblink_send_query($1, 'FETCH 5 FROM near')",
            &[session.into()],
        )
        .expect("send");
    }
    wait_for("four sessions wait", &|| {
        dblink_i64(
            &conninfo,
            r#"
                SELECT COUNT(*)
                FROM pg_stat_activity
                WHERE
                    datname = CURRENT_DATABASE()
                    AND wait_event_type = 'Extension'
            "#,
        ) == 4
    });
    assert_eq!(slots(), None, "nobody reads yet");
    // An autovacuum that has the lock is cancelled for a queue.
    let queued = dblink_i64(
        &conninfo,
        r#"
            SELECT COUNT(*)
            FROM pg_locks
            WHERE
                relation = 'shared_all_idx'::REGCLASS
                AND NOT granted
        "#,
    );
    assert_eq!(queued, 0, "in no lock's queue");
    dblink_exec("shared_hold", "COMMIT");
    let found = sessions.map(|session| {
        Spi::get_one_with_args::<Vec<i64>>(
            r#"
                SELECT ARRAY_AGG(id)
                FROM DBLINK_GET_RESULT($1) AS t(id BIGINT)
            "#,
            &[session.into()],
        )
        .expect("result")
        .expect("rows")
    });

    assert_eq!(found[0].len(), 5);
    assert_eq!(found[0][0], 17);
    assert!(found.iter().all(|ids| *ids == found[0]), "{found:?}");
    assert_eq!(slots().as_deref(), Some("4 true"), "one segment");

    for (session, left) in sessions.into_iter().zip([
        Some("3 true"),
        Some("2 true"),
        Some("1 true"),
        None,
    ]) {
        Spi::run_with_args(
            "SELECT dblink_disconnect($1)",
            &[session.into()],
        )
        .expect("disconnect");
        // The session exits in its own time.
        wait_for(session, &|| slots().as_deref() == left);
    }
    dblink_exec(
        &dblink_conninfo(),
        &format_sql("DROP DATABASE %I WITH (FORCE)", &[&db]),
    );
}

/// A session does not wait for ever for the one that reads the
/// directory, nor fail by its `lock_timeout`: it reads its own copy.
#[pg_test]
fn a_session_out_of_patience_reads_its_own_directory() {
    let db = "cubelet_shared_patience";
    let conninfo = concurrent_db(db);
    dblink_exec(&conninfo, &shared_table_sql("shared_slow"));
    hold(
        &conninfo,
        &[
            "BEGIN",
            r#"
                DO $$
                    BEGIN
                        PERFORM
                            tests.hold_directory_load(
                                'shared_slow_idx'
                            );
                    END
                $$
            "#,
        ],
    );

    let found = dblink_i64(
        &conninfo,
        r#"
            SET lock_timeout = '10ms';

            SET enable_seqscan = off;

            DO $$
                BEGIN
                    PERFORM tests.wait_for_directories(300);
                END
            $$;

            SELECT id
            FROM shared_slow
            ORDER BY embedding <-> (
                              SELECT embedding
                              FROM shared_slow
                              WHERE
                                  id = 17
                          )
            LIMIT 1
        "#,
    );

    assert_eq!(found, 17);
    release();
    split_drop_db(db);
}

/// Rows `from..=to` of `crowd`, close together, but not so close that
/// a split parts them from their list's other rows only.
fn crowd_sql(
    from: i64,
    to: i64,
) -> String {
    format_sql(
        r#"
            INSERT INTO crowd
            SELECT
                g,
                (
                SELECT ARRAY_AGG(50 + HASHINT8EXTENDED(g, i) / 1E17)
                FROM GENERATE_SERIES(1, 160) AS i
            )::VECTOR(160)
            FROM GENERATE_SERIES(%L::BIGINT, %L::BIGINT) AS g
        "#,
        &[&from, &to],
    )
}

/// Real VACUUMs that split lists and then group them anew, while two
/// sessions hold the shared directory from before: a cursor reads on
/// over the lists it began with, an insert goes by the new directory,
/// and the old one is gone with its last holder.
#[pg_test]
fn vacuum_groups_the_lists_under_a_shared_directory() {
    let db = "cubelet_shared_regroup";
    let conninfo = concurrent_db(db);
    // One list short of the groups a build makes. The rows inserted
    // lie together, so they crowd one list.
    dblink_exec(
        &conninfo,
        r#"
            CREATE TABLE crowd (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(160)
            )
            WITH (autovacuum_enabled = false);

            INSERT INTO crowd
            SELECT
                g,
                (
                    SELECT ARRAY_AGG(HASHINT8EXTENDED(g, i) / 1E16)
                    FROM GENERATE_SERIES(1, 160) AS i
                )::VECTOR(160)
            FROM GENERATE_SERIES(1, 4000) AS g;

            CREATE INDEX crowd_idx ON crowd
            USING cubelet (embedding vector_l2_ops)
            WITH (n_lists = 999, small_n_threshold = 100, seed = 7);
        "#,
    );
    let shape = || {
        Spi::get_one_with_args::<Vec<i32>>(
            r#"
                SELECT v
                FROM DBLINK($1, $2) AS t(v INTEGER[])
            "#,
            &[
                conninfo.as_str().into(),
                "SELECT tests.directory_shape('crowd_idx')".into(),
            ],
        )
        .expect("shape")
        .expect("a shape")
    };
    // Of each segment the generation and the sessions.
    let slots = || {
        Spi::get_one_with_args::<String>(
            r#"
                SELECT v
                FROM DBLINK($1, $2) AS t(v TEXT)
            "#,
            &[
                conninfo.as_str().into(),
                r#"
                    SELECT
                        STRING_AGG(
                            generation || ':' || sessions,
                            ' '
                            ORDER BY generation
                        )
                    FROM tests.shared_directories('crowd_idx')
                "#
                .into(),
            ],
        )
        .expect("slots")
        .unwrap_or_default()
    };
    // A session gone exits in its own time.
    let settled = |what: &str, want: &str| {
        for _ in 0..1_000 {
            if slots() == want {
                return;
            }
            Spi::run("SELECT pg_sleep(0.01)").expect("sleep");
        }
        panic!("{what}: not {want}: {}", slots());
    };
    let ids = |session: &str, sql: &str| {
        Spi::get_one_with_args::<Vec<i64>>(
            r#"
                SELECT ARRAY_AGG(id)
                FROM DBLINK($1, $2) AS t(id BIGINT)
            "#,
            &[session.into(), sql.into()],
        )
        .expect("ids")
        .unwrap_or_default()
    };
    let before = shape();
    assert_eq!(before[..2], [999, 1], "premise: one group");
    let holders = ["crowd_a", "crowd_b"];
    for holder in holders {
        Spi::run_with_args(
            "SELECT dblink_connect($1, $2)",
            &[holder.into(), conninfo.as_str().into()],
        )
        .expect("connect");
        dblink_exec(
            holder,
            r#"
                SET enable_seqscan = off;
                SET enable_sort = off;
                SET cubelet.iterative_scan = relaxed_order;
                SET cubelet.scan_fraction = 0.05;
                BEGIN;
                DECLARE near CURSOR FOR
                SELECT id
                FROM crowd
                ORDER BY
                    embedding <-> (
                        SELECT embedding
                        FROM crowd
                        WHERE id = 17
                    )
            "#,
        );
    }
    let mut fetched = ids("crowd_a", "FETCH 5 FROM near");
    assert_eq!(ids("crowd_b", "FETCH 5 FROM near"), fetched);
    settled("both hold the first", &format!("{}:2", before[2]));

    dblink_exec(&conninfo, &crowd_sql(4_001, 6_000));
    dblink_exec(&conninfo, "VACUUM crowd");
    let after = shape();
    assert!(after[0] >= 1_000, "lists split: {after:?}");
    assert!(after[1] > 30, "and grouped: {after:?}");
    settled("neither let go", &format!("{}:2", before[2]));
    dblink_exec(&conninfo, "VACUUM crowd");

    fetched.extend(ids("crowd_a", "FETCH ALL FROM near"));
    let seen = fetched.len();
    fetched.sort_unstable();
    fetched.dedup();
    assert_eq!(seen, fetched.len(), "a row twice");
    let old: Vec<i64> = (1..=4_000).collect();
    assert!(fetched == old, "{seen} rows of its snapshot");
    dblink_exec("crowd_b", &crowd_sql(6_001, 6_001));
    for holder in holders {
        dblink_exec(holder, "COMMIT");
    }
    for holder in holders {
        let nearest = r#"
            SELECT id
            FROM crowd
            ORDER BY embedding <-> (
                              SELECT embedding
                              FROM crowd
                              WHERE
                                  id = 6001
                          )
            LIMIT 1
        "#;
        assert_eq!(ids(holder, nearest), [6_001]);
    }
    settled("the new for both", &format!("{}:2", shape()[2]));

    // Past the cursors, so the old pages are reused.
    dblink_exec(&conninfo, &crowd_sql(6_002, 6_002));
    dblink_exec(&conninfo, "VACUUM crowd");
    dblink_exec(&conninfo, &crowd_sql(6_003, 6_500));
    assert_lists_every_row(&conninfo, "crowd", "crowd_idx");
    // Whether a row is lost, not whether few lists find it.
    dblink_exec(
        &conninfo,
        &format_sql(
            "ALTER DATABASE %I SET cubelet.scan_fraction = 1",
            &[&db],
        ),
    );
    assert_finds_rows(
        &conninfo,
        "crowd",
        &[1, 17, 3_999, 4_001, 6_000, 6_001, 6_002, 6_500],
    );
    for holder in holders {
        Spi::run_with_args(
            "SELECT dblink_disconnect($1)",
            &[holder.into()],
        )
        .expect("disconnect");
    }
    split_drop_db(db);
}

/// A directory the allocator refuses, with no older one to give up,
/// is an ERROR with a way out, and leaves no slot and no lock behind:
/// the next scan reads it.
#[pg_test]
fn a_refused_directory_is_an_error_that_leaves_nothing() {
    use crate::engine::{
        cache::{TEST_NO_MEMORY, is_cached},
        metapage,
        scan::cached_directory,
        shared::{TEST_BYTES, test_slots},
    };

    install_am_opclasses();
    let oid = shared_index("shared_refused");
    let open = open_index_oid(oid);
    let index = open.index();
    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    assert!(!is_cached(oid), "premise: no older one");
    TEST_BYTES.set(Some(1 << 60));
    TEST_NO_MEMORY.set(true);
    let error = error_of(move || {
        let open = open_index_oid(oid);
        let index = open.index();
        cached_directory(index, &metapage::read(index));
    });
    TEST_BYTES.set(None);
    assert_sql_error(
        &error,
        "53200",
        &["out of memory for the centroid directory"],
    );
    assert_sql_hint(&error, "REINDEX INDEX");
    assert_sql_hint(&error, "SET (n_lists = '100')");

    assert_eq!(test_slots(index), []);
    let directory = cached_directory(index, &metapage::read(index));
    assert!(directory.is_shared(), "the lock is free");
}

/// A worker of the same parallel query passes the lock that has one
/// session read a directory. It waits for the one that fills a slot
/// all the same, and takes that directory.
#[pg_test]
fn a_directory_being_filled_is_waited_for() {
    use crate::engine::{
        cache::Shape,
        metapage, rotation,
        scan::{TEST_NAP, cached_directory},
        shared::{self, test_slots},
    };

    install_am_opclasses();
    let oid = shared_index("shared_filling");
    let open = open_index_oid(oid);
    let index = open.index();
    index.invalidate_relcache();
    crate::pg::command_counter_increment();
    let meta = metapage::read(index);
    let shape = Shape {
        dim: 1000,
        padded: rotation::padded_dim(1000),
        lists: meta.n_lists as usize,
        groups: meta.n_groups as usize,
    };
    let filling = shared::create(index, &shape, meta.generation)
        .unwrap_or_else(|_| panic!("a segment"));
    assert_eq!(test_slots(index), [(meta.generation, 1, false)]);
    // Gone as this session naps: then it reads the directory itself.
    TEST_NAP.set(Some(Box::new(move || drop(filling))));

    let directory = cached_directory(index, &meta);

    assert!(TEST_NAP.take().is_none(), "it napped");
    assert!(directory.is_shared());
    assert_eq!(test_slots(index), [(meta.generation, 1, true)]);
}
