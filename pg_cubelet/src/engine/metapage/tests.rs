use super::*;

fn payload(
    tag: u32,
    format_word: u32,
) -> [u8; FORMAT_OFFSET + 4] {
    let mut page = [0u8; FORMAT_OFFSET + 4];
    page[..4].copy_from_slice(&tag.to_ne_bytes());
    page[FORMAT_OFFSET..].copy_from_slice(&format_word.to_ne_bytes());

    page
}

#[test]
fn the_format_word_is_the_low_byte() {
    for (word, format) in
        [(0, 0), (1, 1), (3, 3), (0x203, 3), (u32::MAX, u32::MAX)]
    {
        let page = payload(META_TAG, word);
        assert_eq!(format_of(&page, META_TAG), Some(format));
    }
}

/// An older tag (tag 1 in test builds) reads as older whatever its
/// format word says, never as newer.
#[test]
fn an_older_tag_reads_as_needing_a_reindex() {
    assert_eq!(OLDER_TAGS, [1]);
    for &tag in OLDER_TAGS {
        for word in [0, 3, 0x103, Stored::CURRENT.word(), 0x303, 4] {
            let stored = stored_of(&payload(tag, word), tag)
                .expect("an older tag is known");
            assert!(
                stored.is_older() && !stored.is_newer(),
                "{stored:?}"
            );
            assert!(!describe_format(Some(stored)).1);
        }
    }
    assert_eq!(
        old_format_message(
            "docs_idx",
            Stored {
                tag: 1,
                ..Stored::CURRENT
            }
        ),
        "pg_cubelet index 'docs_idx' has older metapage layout 1 \
         (this build reads 4): REINDEX it"
    );
}

/// pg_pinecone's tags 2 and 3 are unknown, like any tag no build of
/// this extension lists.
#[test]
fn an_unknown_tag_has_no_format() {
    for tag in [0, 2, 3, 5, u32::MAX] {
        let page = payload(tag, 2);
        assert_eq!(format_of(&page, tag), None);
    }
}

#[test]
fn this_build_writes_format_3() {
    assert_eq!(FORMAT_VERSION, 3);
}

fn at(
    format: u32,
    layout: u32,
) -> Stored {
    Stored {
        tag: META_TAG,
        format,
        layout,
        skipped: false,
    }
}

/// Bit 16 marks an older index an insert skipped: it stays older,
/// never newer, so this build still rebuilds it, while a build
/// without the flag reads the word as a newer format.
#[test]
fn a_skipped_flag_keeps_an_older_index_older() {
    for old in [at(1, 0), at(2, 0), at(3, 0), at(3, 2)] {
        let flagged = Stored {
            skipped: true,
            ..old
        };
        assert_eq!(flagged.word(), old.word() | 1 << 16);
        let read = Stored::from_word(META_TAG, flagged.word());
        assert_eq!(read, flagged);
        assert!(read.is_older() && !read.is_newer(), "{read:?}");
        assert!(read.inserts_skipped());
        assert_eq!(
            describe_format(Some(read)),
            (Some(old.format as i32), false)
        );
        // What a build before the flag decodes.
        assert!(flagged.word() > 0xFFFF);
    }
    // Only the flag is known above 16 bits.
    assert!(
        Stored::from_word(META_TAG, 0x3_0003).is_newer()
            && !Stored::from_word(META_TAG, 0x3_0003).is_older()
    );
    assert!(!Stored::CURRENT.inserts_skipped());
}

#[test]
fn only_an_index_below_this_format_needs_a_reindex() {
    assert!(at(1, 0).is_older(), "at 1");
    assert!(at(2, 0).is_older(), "at 2");
    assert!(!Stored::CURRENT.is_older());
}

#[test]
fn the_layout_rides_in_the_second_byte_of_the_format_word() {
    assert_eq!(Stored::CURRENT, at(3, LAYOUT_VERSION));
    assert_eq!(Stored::CURRENT.word(), 3 | 3 << 8);
    for (word, format, layout) in [
        (0, 0, 0),
        (1, 1, 0),
        (2, 2, 0),
        (3, 3, 0),
        (0x103, 3, 1),
        (0x203, 3, 2),
        (0x303, 3, 3),
        (0x2_0003, 0x2_0003, 0),
        (u32::MAX, u32::MAX, 0),
    ] {
        assert_eq!(
            Stored::from_word(META_TAG, word),
            at(format, layout),
            "{word:#x}"
        );
    }

    for stored in
        [Stored::CURRENT, at(3, 0), at(3, 2), at(2, 0), at(3, 4)]
    {
        assert_eq!(
            Stored::from_word(META_TAG, stored.word()),
            stored
        );
    }
}

#[test]
fn a_native_index_of_an_older_page_layout_needs_a_reindex_a_newer_one_is_not_readable()
 {
    // Layout 0: record-major pages; 1: arrays packed to the
    // page's record count; 2: a flat index without its list.
    for old_layout in [at(3, 0), at(3, 1), at(3, 2)] {
        assert!(old_layout.is_older() && !old_layout.is_newer());
    }
    assert!(at(3, 4).is_newer() && !at(3, 4).is_older());
    assert!(
        at(4, 0).is_newer()
            && !at(3, 3).is_newer()
            && !at(3, 3).is_older()
    );
    assert!(!meta(3, 8).needs_reindex());
    assert!(
        MetaPage {
            layout: 0,
            ..meta(3, 8)
        }
        .needs_reindex()
    );
}

#[test]
fn describe_format_reads_only_an_index_of_this_format_and_layout() {
    for (stored, described) in [
        (at(2, 0), (Some(2), false)),
        (Stored::CURRENT, (Some(3), true)),
        (at(4, 0), (Some(4), false)),
        (at(u32::MAX, 0), (Some(i32::MAX), false)),
        (at(3, 1), (Some(3), false)),
        (at(3, 2), (Some(3), false)),
        (at(3, 4), (Some(3), false)),
    ] {
        assert_eq!(
            describe_format(Some(stored)),
            described,
            "{stored:?}"
        );
    }
    assert_eq!(describe_format(None), (None, false));
}

#[test]
fn calibration_words_round_trip() {
    for (pool, samples, reached, recall, target) in [
        (100, 50, true, 0.95_f32, 0.95_f32),
        (2000, 200, false, 0.9873, 0.999),
        (65_535, 2_047, true, 1.0, 0.5),
        (300, 133, false, 0.0, 0.0),
    ] {
        let words =
            pack_calibration(pool, samples, reached, recall, target);
        assert_eq!(
            unpack_calibration(words),
            (pool, samples, reached, recall, target)
        );
    }
    assert_eq!(
        pack_calibration(100, 50, true, 0.0, 0.0)[0],
        100 | 50 << 16
    );
    assert_eq!(
        pack_calibration(100, 50, false, 0.0, 0.0)[0],
        100 | 50 << 16 | 1 << 31
    );
    assert_eq!(pack_calibration(0, 0, false, 0.0, 0.0), [0, 0, 0]);
    assert_eq!(unpack_calibration([0; 3]), (0, 0, false, 0.0, 0.0));
}

#[test]
fn the_queries_source_rides_in_two_bits_above_the_sample_count() {
    let base = pack_calibration(100, 200, true, 0.97, 0.95);
    assert_eq!(base[0], 100 | 200 << 16, "no source reads as rows");
    assert_eq!(queries_source_in(base), QueriesSource::Rows);
    for (source, bits) in [
        (QueriesSource::Rows, 0),
        (QueriesSource::Table, 1),
        (QueriesSource::Fallback, 2),
    ] {
        let words = with_queries_source(base, source);
        assert_eq!(words[0], base[0] | bits << 29, "{source:?}");
        assert_eq!(words[1..], base[1..]);
        assert_eq!(queries_source_in(words), source);
        assert_eq!(
            unpack_calibration(words),
            (100, 200, true, 0.97, 0.95)
        );
        assert_eq!(
            with_queries_source(words, QueriesSource::Rows),
            base
        );
    }
    let not_reached = with_queries_source(
        pack_calibration(2000, 2_047, false, 0.9, 0.95),
        QueriesSource::Table,
    );
    assert_eq!(
        unpack_calibration(not_reached),
        (2000, 2_047, false, 0.9, 0.95)
    );
    assert_eq!(queries_source_in(not_reached), QueriesSource::Table);
    assert_eq!(
        queries_source_in([0b11 << 29, 0, 0]),
        QueriesSource::Rows,
        "an unknown source reads as rows"
    );
    assert_eq!(
        [
            QueriesSource::Rows,
            QueriesSource::Table,
            QueriesSource::Fallback
        ]
        .map(QueriesSource::as_str),
        ["rows", "table", "fallback"]
    );
}

#[test]
fn the_defaults_are_the_calibrated_pair_the_reloption_or_the_fallback()
 {
    let calibrated = meta(3, 128);
    assert!(calibrated.calibrated());
    assert_eq!(
        (calibrated.default_nprobe(), calibrated.default_pool()),
        (5, 200)
    );

    let pinned = MetaPage {
        rescore_multiplier: 5,
        ..calibrated
    };
    assert_eq!(
        (pinned.default_nprobe(), pinned.default_pool()),
        (5, 500)
    );

    let uncalibrated = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        ..calibrated
    };
    assert!(!uncalibrated.calibrated());
    assert_eq!(
        uncalibrated.default_nprobe(),
        10,
        "every list of a 10-list index"
    );
    let wide = MetaPage {
        n_lists: 100,
        ..uncalibrated
    };
    assert_eq!(wide.default_nprobe(), 40, "ceil(4 sqrt(100)) lists");
    assert_eq!(uncalibrated.default_pool(), 1000);
    let pinned_uncalibrated = MetaPage {
        rescore_multiplier: 2,
        ..uncalibrated
    };
    assert_eq!(pinned_uncalibrated.default_pool(), 200);

    let flat = MetaPage {
        n_lists: 0,
        ..uncalibrated
    };
    assert_eq!(flat.default_nprobe(), 0);
}

#[test]
fn a_corrupt_calibration_is_refused_and_every_calibration_this_build_writes_passes()
 {
    let good = meta(3, 128);
    assert_eq!(untrusted_field_problem(&good), None);
    let none = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        ..good
    };
    assert_eq!(untrusted_field_problem(&none), None);
    for tweak in [
        |m: &mut MetaPage| m.calib_nprobe = 11,
        |m: &mut MetaPage| m.calib_pool = 0,
        |m: &mut MetaPage| m.calib_samples = 0,
        |m: &mut MetaPage| m.calib_recall = 1.5,
        |m: &mut MetaPage| m.calib_recall = f32::NAN,
        |m: &mut MetaPage| m.target_recall = -0.1,
        |m: &mut MetaPage| m.target_recall = f32::INFINITY,
    ] {
        let mut bad = good;
        tweak(&mut bad);
        assert!(untrusted_field_problem(&bad).is_some(), "{bad:?}");
    }

    for tweak in [
        |m: &mut MetaPage| m.calib_nprobe = 5,
        |m: &mut MetaPage| m.calib_pool = 100,
        |m: &mut MetaPage| m.calib_samples = 7,
        |m: &mut MetaPage| m.calib_reached = true,
    ] {
        let mut bad = none;
        tweak(&mut bad);
        assert!(untrusted_field_problem(&bad).is_some(), "{bad:?}");
    }
}

pub(super) fn meta(
    format: u32,
    dim: u32,
) -> MetaPage {
    let (rotation_rounds, bq_bits, code_bits) = native_codec(dim);

    MetaPage {
        tag: META_TAG,
        metric: Metric::L2,
        is_flat: false,
        heap_attnum: 1,
        dim,
        n_lists: 10,
        format,
        layout: if format >= FORMAT_VERSION {
            LAYOUT_VERSION
        } else {
            0
        },
        rotation_rounds,
        bq_bits,
        code_bits,
        rescore_multiplier: 0,
        small_n_threshold: 100,
        calib_nprobe: 5,
        calib_pool: 200,
        calib_samples: 100,
        calib_reached: true,
        calib_recall: 0.96,
        calib_queries: QueriesSource::Rows,
        calib_fallback: Fallback::None,
        target_recall: 0.95,
        total_vectors: 1000,
        seed: 7,
        centroid_dir_start: 1,
        filter_kind: FilterKind::None,
        filter_heap_attnum: 0,
        stats_start: INVALID_BLOCK,
        inserted_since_build: 0,
    }
}

#[test]
fn a_page_of_this_format_must_carry_this_builds_codec() {
    for dim in [1, 8, 64, 65, 768, 2037] {
        let good = meta(3, dim);
        assert_eq!(untrusted_field_problem(&good), None, "d = {dim}");
        assert_eq!(good.code_bytes() * 8, good.code_bits as usize);
        for tweak in [
            |m: &mut MetaPage| m.rotation_rounds = 3,
            |m: &mut MetaPage| m.bq_bits = 1,
            |m: &mut MetaPage| m.code_bits += 64,
            |m: &mut MetaPage| m.code_bits = 0,
        ] {
            let mut bad = good;
            tweak(&mut bad);
            let problem = untrusted_field_problem(&bad)
                .expect("a codec mismatch is refused");
            assert!(problem.contains("codec fields"), "{problem}");
        }
    }
    let mut no_dim = meta(3, 8);
    no_dim.dim = 0;
    no_dim.code_bits = 0;
    assert!(untrusted_field_problem(&no_dim).is_some());
}

/// The codec check is this format's: an older one is refused
/// by format, not as corrupt.
#[test]
fn an_older_format_is_not_held_to_this_codec() {
    let mut old = meta(2, 128);
    (old.rotation_rounds, old.bq_bits, old.code_bits) = (0, 0, 512);
    assert_eq!(untrusted_field_problem(&old), None);
    assert!(old.needs_reindex());
}

#[test]
fn dimension_and_list_bounds_still_apply() {
    let mut m = meta(3, 8);
    m.n_lists = super::super::options::MAX_N_LISTS + 1;
    assert!(untrusted_field_problem(&m).unwrap().contains("n_lists"));
    let mut m = meta(3, 8);
    m.dim = super::super::pages::max_centroid_dimension() as u32 + 1;
    assert!(untrusted_field_problem(&m).unwrap().contains("dim"));
}

#[test]
fn the_refusal_text_names_the_index_the_format_and_reindex() {
    let text = old_format_message("docs_idx", at(2, 0));
    assert_eq!(
        text,
        "pg_cubelet index 'docs_idx' has format version 2 (this \
         build reads 3): REINDEX it"
    );
    assert_eq!(
        old_format_message("docs_idx", at(3, 0)),
        "pg_cubelet index 'docs_idx' has format version 3 with \
         page layout 0 (this build reads layout 3): REINDEX it"
    );
    assert_eq!(
        old_format_message("docs_idx", at(3, 1)),
        "pg_cubelet index 'docs_idx' has format version 3 with \
         page layout 1 (this build reads layout 3): REINDEX it"
    );
}

#[test]
fn needs_reindex_follows_the_stored_format() {
    assert!(meta(2, 8).needs_reindex());
    assert!(meta(1, 8).needs_reindex());
    assert!(!meta(3, 8).needs_reindex());
}
#[test]
fn the_report_shows_the_defaults_in_force_and_what_the_build_measured()
 {
    let calibrated = meta(3, 128);
    assert_eq!(
        calibrated.calibration_report(),
        CalibrationReport {
            nprobe: Some(5),
            pool: Some(200),
            calib_nprobe: Some(5),
            calib_pool: Some(200),
            calib_recall: Some(0.96),
            calib_samples: 100,
            target_recall: Some(0.95),
            calib_reached: Some(true),
            queries_source: Some("rows"),
            queries_count: 0,
            fallback: None,
        }
    );

    let skipped = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        ..calibrated
    };
    let report = MetaPage {
        n_lists: 100,
        ..skipped
    }
    .calibration_report();
    assert_eq!(
        (report.nprobe, report.pool),
        (Some(40), Some(1000)),
        "the fallback defaults"
    );
    assert_eq!(
        (
            report.calib_nprobe,
            report.calib_pool,
            report.calib_recall,
            report.calib_samples
        ),
        (None, None, None, 0)
    );
    assert_eq!(report.target_recall, Some(0.95));

    let pinned = MetaPage {
        rescore_multiplier: 5,
        ..calibrated
    };
    assert_eq!(pinned.calibration_report().pool, Some(500));
    assert_eq!(pinned.calibration_report().calib_pool, Some(200));

    let best_effort = MetaPage {
        calib_reached: false,
        calib_recall: 0.9,
        ..calibrated
    };
    assert_eq!(
        best_effort.calibration_report().calib_reached,
        Some(false)
    );
    assert_eq!(skipped.calibration_report().calib_reached, None);
}

#[test]
fn the_report_names_where_the_queries_came_from_and_how_many_were_drawn()
 {
    let calibrated = meta(3, 128);
    for (source, label, count) in [
        (QueriesSource::Rows, "rows", 0),
        (QueriesSource::Table, "table", 100),
        (QueriesSource::Fallback, "fallback", 0),
    ] {
        let report = MetaPage {
            calib_queries: source,
            ..calibrated
        }
        .calibration_report();
        assert_eq!(
            (report.queries_source, report.queries_count),
            (Some(label), count),
            "{source:?}"
        );
    }
    let unmeasured = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        ..calibrated
    };
    let report = unmeasured.calibration_report();
    assert_eq!(
        (report.queries_source, report.queries_count),
        (None, 0)
    );
}

#[test]
fn a_queries_source_without_a_calibration_is_a_partly_set_one() {
    let none = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        ..meta(3, 128)
    };
    assert_eq!(untrusted_field_problem(&none), None);
    for source in [QueriesSource::Table, QueriesSource::Fallback] {
        let bad = MetaPage {
            calib_queries: source,
            ..none
        };
        assert!(
            untrusted_field_problem(&bad).is_some(),
            "{source:?}"
        );
    }
    let with_table = MetaPage {
        calib_queries: QueriesSource::Table,
        ..meta(3, 128)
    };
    assert_eq!(untrusted_field_problem(&with_table), None);
}

#[test]
fn the_report_is_empty_for_a_flat_and_an_old_index() {
    let calibrated = meta(3, 128);
    let empty = CalibrationReport {
        nprobe: None,
        pool: None,
        calib_nprobe: None,
        calib_pool: None,
        calib_recall: None,
        calib_samples: 0,
        target_recall: None,
        calib_reached: None,
        queries_source: None,
        queries_count: 0,
        fallback: None,
    };
    let flat = MetaPage {
        is_flat: true,
        n_lists: 0,
        ..calibrated
    };
    let old = MetaPage {
        format: 2,
        ..calibrated
    };

    for page in [flat, old] {
        assert_eq!(page.calibration_report(), empty, "{page:?}");
    }
}

/// Each fallback survives the payload beside the widest values of
/// its word, is reported by name for an index that serves the
/// defaults, and is corrupt where no build writes it.
#[test]
fn a_fallback_is_stored_and_reported() {
    let calibrated = MetaPage {
        calib_pool: 0xFFFF,
        calib_samples: super::super::calibrate::MAX_SAMPLES as u32,
        calib_reached: false,
        calib_queries: QueriesSource::Fallback,
        calib_fallback: Fallback::None,
        ..meta(3, 128)
    };
    let skipped = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_fallback: Fallback::TooFewLive,
        ..meta(3, 128)
    };
    for (page, name) in
        [(calibrated, None), (skipped, Some("too_few_live"))]
    {
        let raw = MetaPageRaw::decode(&payload_of(&page));
        let words = [
            raw.calib_pool_samples,
            raw.calib_recall_bits,
            raw.target_recall_bits,
        ];
        assert_eq!(fallback_in(words), page.calib_fallback);
        assert_eq!(queries_source_in(words), page.calib_queries);
        let (pool, samples, reached, ..) = unpack_calibration(words);
        assert_eq!(
            (pool, samples, reached),
            (page.calib_pool, page.calib_samples, false)
        );
        assert_eq!(untrusted_field_problem(&page), None);
        assert_eq!(page.calibration_report().fallback, name);
        let flat = MetaPage {
            is_flat: true,
            ..page
        };
        assert_eq!(flat.calibration_report().fallback, None);
    }
    let bad = MetaPage {
        calib_fallback: Fallback::TooFewLive,
        ..calibrated
    };
    assert!(untrusted_field_problem(&bad).is_some(), "{bad:?}");
    // Bits 2, a value no build writes now, read as none.
    assert_eq!(Fallback::from_bits(2), Fallback::None);
}

/// The doctor's peek: only a clustered index of this format whose
/// build did not calibrate, whatever a flat or older page's bits say.
#[test]
fn only_a_readable_clustered_index_reads_as_uncalibrated() {
    let skipped = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_fallback: Fallback::TooFewLive,
        ..meta(3, 128)
    };
    assert!(too_few_live_in(&payload_of(&skipped)));
    let flat = MetaPage {
        is_flat: true,
        ..skipped
    };
    assert!(!too_few_live_in(&payload_of(&flat)));
    assert!(!too_few_live_in(&payload_of(&meta(3, 128))));
    let mut older = payload_of(&skipped);
    older[FORMAT_OFFSET..].copy_from_slice(&2u32.to_ne_bytes());
    assert!(!too_few_live_in(&older));
    let mut unknown = payload_of(&skipped);
    unknown[..4].copy_from_slice(&99u32.to_ne_bytes());
    assert!(!too_few_live_in(&unknown));
}
