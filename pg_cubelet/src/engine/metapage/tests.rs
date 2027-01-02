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
        assert_eq!(format_of(&page), Some(format));
    }
}

/// Any tag but this build's is unknown.
#[test]
fn an_unknown_tag_has_no_format() {
    for tag in [0, 2, 3, 4, 5, 6, 7, 8, 10, u32::MAX] {
        let page = payload(tag, 2);
        assert_eq!(format_of(&page), None);
    }
}

/// Only a page of this tag, format and page layout yields fields:
/// the ones its build wrote.
#[test]
fn decode_reads_fields_only_of_this_format_and_layout() {
    let meta = meta(128);
    let written = payload_of(&meta);
    let Decoded::Readable(Format::V3, raw) = decode(&written) else {
        panic!("this build's page does not decode as format 3");
    };
    assert_eq!(raw, MetaPageRaw::decode(&written));
    assert_eq!(decode(&written).stored(), Some(at(3, 5)));
    for stored in [at(2, 0), at(3, 0), at(3, 4), at(3, 6), at(4, 0)] {
        let mut page = written;
        page[FORMAT_OFFSET..]
            .copy_from_slice(&stored.word().to_ne_bytes());
        assert!(
            matches!(
                decode(&page),
                Decoded::Unreadable(s) if s == stored
            ),
            "{stored:?}"
        );
    }
    for tag in [0, 2, 3, 4, 5, 6, 7, 8, 10, u32::MAX] {
        let mut page = written;
        page[..4].copy_from_slice(&tag.to_ne_bytes());
        assert!(
            matches!(
                decode(&page),
                Decoded::UnknownTag(t) if t == tag
            ),
            "tag {tag}"
        );
    }
}

/// The insert counter sits at byte 60 of a page of this format,
/// and is refused in any other page.
#[test]
fn only_a_whole_page_of_this_format_has_a_counter() {
    let written = payload_of(&meta(128));
    assert_eq!(counter_offset(&written), Ok(60));
    // A body past the payload: `pd_lower` beyond it.
    let mut longer = written.to_vec();
    longer.extend_from_slice(&[0; 8]);
    assert_eq!(counter_offset(&longer), Ok(60));
    for len in [0, 4, 64, PAYLOAD_LEN - 1] {
        assert!(counter_offset(&written[..len]).is_err(), "{len}");
    }
    let mut older = written;
    older[FORMAT_OFFSET..].copy_from_slice(&2u32.to_ne_bytes());
    assert!(counter_offset(&older).is_err());
    for tag in [2u32, 3, 99] {
        let mut page = written;
        page[..4].copy_from_slice(&tag.to_ne_bytes());
        assert!(counter_offset(&page).is_err(), "tag {tag}");
    }
}

/// The format a page is read in is the one written back: a rewrite
/// keeps an older index's format.
#[test]
fn every_format_decodes_as_itself_and_writes_its_word() {
    for format in Format::ALL {
        let written = payload_of(&MetaPage {
            format,
            ..meta(128)
        });
        let Decoded::Readable(read, raw) = decode(&written) else {
            panic!("{format:?} does not decode");
        };
        assert_eq!(read, format);
        assert_eq!(raw.format_version, format.word());
        assert_eq!(
            decode(&written).stored(),
            Some(Stored::from_word(META_TAG, format.word()))
        );
    }
}

#[test]
fn this_build_writes_format_3() {
    assert_eq!(FORMAT_VERSION, 3);
    assert_eq!(
        Format::CURRENT.word(),
        FORMAT_VERSION | LAYOUT_VERSION << 8
    );
}

fn at(
    format: u32,
    layout: u32,
) -> Stored {
    Stored {
        tag: META_TAG,
        format,
        layout,
    }
}

#[test]
fn the_layout_rides_in_the_second_byte_of_the_format_word() {
    assert_eq!(
        Stored::from_word(META_TAG, Format::V3.word()),
        at(3, 5)
    );
    for (word, format, layout) in [
        (0, 0, 0),
        (1, 1, 0),
        (2, 2, 0),
        (3, 3, 0),
        (0x103, 3, 1),
        (0x203, 3, 2),
        (0x303, 3, 3),
        (0x1_0003, 0x1_0003, 0),
        (u32::MAX, u32::MAX, 0),
    ] {
        assert_eq!(
            Stored::from_word(META_TAG, word),
            at(format, layout),
            "{word:#x}"
        );
    }

    for stored in [at(3, 3), at(3, 0), at(3, 2), at(2, 0), at(3, 5)] {
        assert_eq!(
            Stored::from_word(META_TAG, stored.word()),
            stored
        );
    }
}

/// The doctor's, the worker's and `cubelet.index_format`'s answer:
/// readable only in this format and page layout.
#[test]
fn peek_reads_only_an_index_of_this_format_and_layout() {
    let written = payload_of(&meta(128));
    for (word, described) in [
        (at(2, 0).word(), (Some(2), false)),
        (Format::V3.word(), (Some(3), true)),
        (at(4, 0).word(), (Some(4), false)),
        (u32::MAX, (Some(i32::MAX), false)),
        (at(3, 1).word(), (Some(3), false)),
        (at(3, 2).word(), (Some(3), false)),
        (at(3, 4).word(), (Some(3), false)),
        (at(3, 6).word(), (Some(3), false)),
    ] {
        let mut page = written;
        page[FORMAT_OFFSET..].copy_from_slice(&word.to_ne_bytes());
        assert_eq!(describe(&decode(&page)), described, "{word:#x}");
    }
    let mut unknown = written;
    unknown[..4].copy_from_slice(&99u32.to_ne_bytes());
    assert_eq!(describe(&decode(&unknown)), (None, false));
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
    assert_eq!(queries_source_in(base), Some(QueriesSource::Rows));
    for (source, bits) in [
        (QueriesSource::Rows, 0),
        (QueriesSource::Table, 1),
        (QueriesSource::Fallback, 2),
    ] {
        let words = with_queries_source(base, source);
        assert_eq!(words[0], base[0] | bits << 29, "{source:?}");
        assert_eq!(words[1..], base[1..]);
        assert_eq!(queries_source_in(words), Some(source));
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
    assert_eq!(
        queries_source_in(not_reached),
        Some(QueriesSource::Table)
    );
    assert_eq!(
        queries_source_in([0b11 << 29, 0, 0]),
        None,
        "no build writes it: corrupt"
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
    let calibrated = meta(128);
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
}

#[test]
fn a_corrupt_calibration_is_refused_and_every_calibration_this_build_writes_passes()
 {
    let good = meta(128);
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

pub(super) fn meta(dim: u32) -> MetaPage {
    let (rotation_rounds, bq_bits, code_bits) = native_codec(dim);

    MetaPage {
        format: Format::CURRENT,
        metric: Metric::L2,
        heap_attnum: 1,
        dim,
        n_lists: 10,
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
        centers_start: 1,
        // After the lists' and the one group's.
        centers_chain: 12,
        n_groups: 1,
        filter_kind: FilterKind::None,
        filter_heap_attnum: 0,
        stats_start: INVALID_BLOCK,
        inserted_since_build: 0,
        generation: 3,
        built_lists: 10,
    }
}

#[test]
fn a_page_of_this_format_must_carry_this_builds_codec() {
    for dim in [1, 8, 64, 65, 768, 2037, 3776] {
        let good = meta(dim);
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
    let mut no_dim = meta(8);
    no_dim.dim = 0;
    no_dim.code_bits = 0;
    assert!(untrusted_field_problem(&no_dim).is_some());
}

#[test]
fn dimension_and_list_bounds_still_apply() {
    let mut m = meta(8);
    m.n_lists = super::super::options::MAX_N_LISTS + 1;
    assert!(untrusted_field_problem(&m).unwrap().contains("n_lists"));
    let mut m = meta(8);
    m.dim = super::super::pages::max_dimension() as u32 + 1;
    assert!(untrusted_field_problem(&m).unwrap().contains("dim"));
    for (n_groups, fine) in [(0, false), (10, true), (11, false)] {
        let mut m = meta(8);
        m.n_groups = n_groups;
        let problem = untrusted_field_problem(&m);
        assert_eq!(problem.is_none(), fine, "{problem:?}");
        assert!(problem.is_none_or(|p| p.contains("n_groups")));
    }
}

/// Over the reloption's maximum, a stored multiplier means a damaged
/// page: its pool could overflow.
#[test]
fn a_rescore_multiplier_no_build_stores_is_corrupt() {
    let mut m = meta(8);
    m.rescore_multiplier = MAX_RESCORE_MULTIPLIER;
    assert_eq!(untrusted_field_problem(&m), None);
    assert_eq!(m.default_pool(), 100_000);
    for damaged in [MAX_RESCORE_MULTIPLIER + 1, u32::MAX] {
        m.rescore_multiplier = damaged;
        let problem = untrusted_field_problem(&m).unwrap();
        assert!(problem.contains("rescore_multiplier"), "{problem}");
    }
}

#[test]
fn the_refusal_text_names_the_index_the_format_and_reindex() {
    let text = format_message("docs_idx", at(2, 0));
    assert_eq!(
        text,
        "pg_cubelet index docs_idx has format version 2 (this \
         build reads 3): REINDEX it"
    );
    assert_eq!(
        format_message("docs_idx", at(3, 0)),
        "pg_cubelet index docs_idx has format version 3 with \
         page layout 0 (this build reads layout 5): REINDEX it"
    );
    assert_eq!(
        format_message("docs_idx", at(3, 1)),
        "pg_cubelet index docs_idx has format version 3 with \
         page layout 1 (this build reads layout 5): REINDEX it"
    );
    assert_eq!(
        format_message("docs_idx", at(4, 0)),
        "pg_cubelet index docs_idx has format version 4 (this \
         build reads 3): REINDEX it"
    );
}

#[test]
fn the_refusal_text_lists_every_format_and_layout_read() {
    let readable = [(3, 3), (4, 1), (4, 2)];
    assert_eq!(
        refusal_text("docs_idx", at(5, 0), &readable),
        "pg_cubelet index docs_idx has format version 5 (this \
         build reads 3 and 4): REINDEX it"
    );
    assert_eq!(
        refusal_text("docs_idx", at(4, 0), &readable),
        "pg_cubelet index docs_idx has format version 4 with \
         page layout 0 (this build reads layout 1 and 2): \
         REINDEX it"
    );
    assert_eq!(
        refusal_text("docs_idx", at(5, 0), &[(4, 1), (3, 3), (4, 2)]),
        "pg_cubelet index docs_idx has format version 5 (this \
         build reads 3 and 4): REINDEX it"
    );
    assert_eq!(
        refusal_text("docs_idx", at(4, 0), &[(4, 2), (3, 3), (4, 1)]),
        "pg_cubelet index docs_idx has format version 4 with \
         page layout 0 (this build reads layout 1 and 2): \
         REINDEX it"
    );
    assert_eq!(listed(&[2, 3, 4]), "2, 3 and 4");
}

#[test]
fn the_report_shows_the_defaults_in_force_and_what_the_build_measured()
 {
    let calibrated = meta(128);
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
    let calibrated = meta(128);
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
        ..meta(128)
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
        ..meta(128)
    };
    assert_eq!(untrusted_field_problem(&with_table), None);
}

#[test]
fn the_report_is_empty_for_a_flat_index() {
    let calibrated = meta(128);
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
        n_lists: 1,
        built_lists: 0,
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        ..calibrated
    };
    assert!(flat.is_flat());
    let split = MetaPage { n_lists: 7, ..flat };

    assert_eq!(flat.calibration_report(), empty);
    // Split: the uncalibrated defaults.
    assert_eq!(
        split.calibration_report(),
        CalibrationReport {
            nprobe: Some(7),
            pool: Some(1000),
            target_recall: Some(0.95),
            ..empty
        }
    );
}

/// Every index has a list, an empty one too.
#[test]
fn an_index_without_a_list_is_corrupt() {
    let page = MetaPage {
        n_lists: 0,
        ..meta(128)
    };
    assert_eq!(
        untrusted_field_problem(&page).as_deref(),
        Some("n_lists is 0")
    );
}

/// The stats page is where a build puts it, or there is none: VACUUM
/// writes over it, and must not over another page.
#[test]
fn a_stats_page_out_of_its_place_is_corrupt() {
    let plain = meta(128);
    let keyed = MetaPage {
        filter_kind: FilterKind::Int4,
        filter_heap_attnum: 2,
        stats_start: STATS_BLOCK,
        ..plain
    };
    for good in [plain, keyed] {
        assert_eq!(stats_place_problem(&good), None);
        for stats_start in [0, 1, 2, 7, INVALID_BLOCK] {
            let page = MetaPage {
                stats_start,
                ..good
            };
            assert_eq!(
                stats_place_problem(&page).is_some(),
                stats_start != good.stats_start,
                "{stats_start}"
            );
        }
    }
}

/// Flat: one list no build trained. A split leaves it built flat; a
/// trained single list (`n_lists = 1`) is neither.
#[test]
fn an_index_is_flat_until_its_one_list_is_split() {
    let of = |built_lists, n_lists| {
        let page = MetaPage {
            built_lists,
            n_lists,
            ..meta(128)
        };

        (page.built_flat(), page.is_flat())
    };
    assert_eq!(of(0, 1), (true, true));
    assert_eq!(of(0, 2), (true, false));
    assert_eq!(of(1, 1), (false, false));
    assert_eq!(of(18, 18), (false, false));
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
        ..meta(128)
    };
    let skipped = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_fallback: Fallback::TooFewLive,
        ..meta(128)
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
        assert_eq!(fallback_in(words), Some(page.calib_fallback));
        assert_eq!(
            queries_source_in(words),
            Some(page.calib_queries)
        );
        let (pool, samples, reached, ..) = unpack_calibration(words);
        assert_eq!(
            (pool, samples, reached),
            (page.calib_pool, page.calib_samples, false)
        );
        assert_eq!(untrusted_field_problem(&page), None);
        assert_eq!(page.calibration_report().fallback, name);
    }
    let bad = MetaPage {
        calib_fallback: Fallback::TooFewLive,
        ..calibrated
    };
    assert!(untrusted_field_problem(&bad).is_some(), "{bad:?}");
    // Values no build writes: corrupt.
    assert_eq!([2, 3].map(Fallback::from_bits), [None; 2]);
}

/// The doctor's peek: only an index of this format whose build did
/// not calibrate, whatever an older page's bits say.
#[test]
fn only_a_readable_index_reads_as_uncalibrated() {
    let skipped = MetaPage {
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_fallback: Fallback::TooFewLive,
        ..meta(128)
    };
    assert!(too_few_live_in(&payload_of(&skipped)));
    assert!(!too_few_live_in(&payload_of(&meta(128))));
    let mut older = payload_of(&skipped);
    older[FORMAT_OFFSET..].copy_from_slice(&2u32.to_ne_bytes());
    assert!(!too_few_live_in(&older));
    let mut unknown = payload_of(&skipped);
    unknown[..4].copy_from_slice(&99u32.to_ne_bytes());
    assert!(!too_few_live_in(&unknown));
}

/// The worker's peek: an index of this format built flat, split
/// since or not, its rows the built ones and those inserted since.
#[test]
fn only_a_readable_flat_index_reads_its_rows() {
    let flat = MetaPage {
        n_lists: 1,
        built_lists: 0,
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        small_n_threshold: 100,
        total_vectors: 40,
        inserted_since_build: 160,
        ..meta(128)
    };
    assert_eq!(
        flat_rows_in(&payload_of(&flat)),
        Some(FlatRows {
            built: 40,
            inserted: 160,
            small_n_threshold: 100,
        })
    );
    let split = MetaPage { n_lists: 7, ..flat };
    assert_eq!(
        flat_rows_in(&payload_of(&split)),
        flat_rows_in(&payload_of(&flat))
    );
    for clustered in [
        meta(128),
        MetaPage {
            built_lists: 1,
            ..flat
        },
    ] {
        assert_eq!(flat_rows_in(&payload_of(&clustered)), None);
    }
    let mut older = payload_of(&flat);
    older[FORMAT_OFFSET..].copy_from_slice(&2u32.to_ne_bytes());
    assert_eq!(flat_rows_in(&older), None);
    let mut unknown = payload_of(&flat);
    unknown[..4].copy_from_slice(&99u32.to_ne_bytes());
    assert_eq!(flat_rows_in(&unknown), None);
}

/// The calibrated probe count grows with the square root of the
/// lists past the build's, never past the lists.
#[test]
fn the_probe_count_scales_with_the_root_of_the_list_growth() {
    // No base, or no growth: as calibrated.
    assert_eq!(scaled_nprobe(10, 0, 400), 10);
    assert_eq!(scaled_nprobe(10, 100, 100), 10);
    assert_eq!(scaled_nprobe(10, 100, 50), 10);
    // 4x the lists: 2x the probes; 2x: ceil(10 * 1.414...).
    assert_eq!(scaled_nprobe(10, 100, 400), 20);
    assert_eq!(scaled_nprobe(10, 100, 200), 15);
    // Just past the build, probing every list stays within one of
    // every list.
    assert_eq!(scaled_nprobe(100, 100, 101), 101);
    assert_eq!(scaled_nprobe(100, 100, 102), 101);
}

/// A rewrite takes its fields from the build, not the split state,
/// which the page alone knows.
#[test]
fn a_rewrite_keeps_the_split_fields() {
    let mut old = MetaPageRaw::decode(&payload_of(&meta(128)));
    old.generation = 7;
    old.next_chain_id = 1_000;
    old.recycle_xid = 99;
    old.split_state = SPLIT_RUNNING;
    let calibrated = MetaPage {
        calib_nprobe: 3,
        ..meta(128)
    };

    let new = MetaPageRaw::decode(&payload_over(
        &old.encode(),
        &calibrated,
    ));

    assert_eq!(new.calib_nprobe, 3);
    old.calib_nprobe = 3;
    assert_eq!(new, old);
}

/// The first pages to wait set the stamp, and no later ones move it:
/// a VACUUM past it leaves the oldest there still is.
#[test]
fn the_oldest_stamp_stays_until_the_pages_are_looked_at() {
    let mut raw = MetaPageRaw::decode(&payload_of(&meta(128)));
    let stamp = |raw: &MetaPageRaw| {
        split_state_of(raw).recycle.map(|x| x.get())
    };
    assert_eq!(stamp(&raw), None);
    assert_eq!(raw.next_chain_id, raw.centers_chain + 1);

    let first = SplitFields(&mut raw).reserve_chain_ids(2).unwrap();
    assert_eq!((first, raw.next_chain_id), (13, 15));
    SplitFields(&mut raw).set_split_running(true);
    SplitFields(&mut raw).keep_groups();
    assert!(split_state_of(&raw).keeps_groups);
    SplitFields(&mut raw).publish(10, first, 90).unwrap();
    assert_eq!((raw.n_lists, raw.generation), (11, 4));
    let state = split_state_of(&raw);
    assert!(state.interrupted && !state.keeps_groups);
    assert_eq!(stamp(&raw), Some(90));
    SplitFields(&mut raw).wait_from(95);
    let next = SplitFields(&mut raw).reserve_chain_ids(2).unwrap();
    SplitFields(&mut raw).republish(next, 96).unwrap();
    assert_eq!(stamp(&raw), Some(90));
    SplitFields(&mut raw).wait_for(NonZeroU64::new(95));
    assert_eq!(stamp(&raw), Some(95));
    SplitFields(&mut raw).wait_for(None);
    assert_eq!(stamp(&raw), None);
    SplitFields(&mut raw).wait_from(97);
    assert_eq!(stamp(&raw), Some(97));
    // One of the future is replaced: it would never be past.
    raw.recycle_xid = u64::MAX;
    SplitFields(&mut raw).wait_from(98);
    assert_eq!(stamp(&raw), Some(98));
}

/// A publish refuses a directory of another length and a chain id
/// never reserved, and changes nothing; ids never wrap.
#[test]
fn a_publish_that_does_not_match_changes_nothing() {
    let mut raw = MetaPageRaw::decode(&payload_of(&meta(128)));
    let before = raw;
    assert!(SplitFields(&mut raw).publish(9, 5, 90).is_err());
    assert!(SplitFields(&mut raw).publish(10, 13, 90).is_err());
    assert_eq!(raw, before);
    raw.next_chain_id = u32::MAX;
    assert!(SplitFields(&mut raw).reserve_chain_ids(1).is_err());
    assert_eq!(raw.next_chain_id, u32::MAX);
}

/// A rewrite's publish moves the generation, sets the stamp, and
/// changes no count; it refuses a chain id never reserved and changes
/// nothing.
#[test]
fn a_rewrites_publish_keeps_the_lists() {
    let mut raw = MetaPageRaw::decode(&payload_of(&meta(128)));
    let before = raw;
    assert!(SplitFields(&mut raw).republish(13, 90).is_err());
    assert_eq!(raw, before);
    let id = SplitFields(&mut raw).reserve_chain_ids(1).unwrap();
    SplitFields(&mut raw).republish(id, 90).unwrap();
    assert_eq!(
        (raw.n_lists, raw.generation),
        (before.n_lists, before.generation + 1)
    );
    let stamp = split_state_of(&raw).recycle.map(|x| x.get());
    assert_eq!(stamp, Some(90));
}

/// New groups replace the center pages, move the generation and
/// stamp the old; a directory of another length, no group or more
/// than lists, and a chain id never reserved change nothing.
#[test]
fn new_groups_are_published_only_for_the_lists_there_are() {
    let mut raw = MetaPageRaw::decode(&payload_of(&meta(128)));
    let first = SplitFields(&mut raw).reserve_chain_ids(4).unwrap();
    let before = raw;
    for (lists, groups, chain) in [
        (9, 3, first),
        (10, 0, first),
        (10, 11, first),
        (10, 3, first + 4),
    ] {
        let published = SplitFields(&mut raw).publish_groups(
            lists,
            groups,
            (77, chain),
            90,
        );
        assert!(published.is_err(), "{lists} {groups} {chain}");
        assert_eq!(raw, before);
    }

    SplitFields(&mut raw)
        .publish_groups(10, 3, (77, first + 3), 90)
        .unwrap();

    let want = MetaPageRaw {
        centers_start: 77,
        centers_chain: first + 3,
        n_groups: 3,
        generation: before.generation + 1,
        recycle_xid: 90,
        ..before
    };
    assert_eq!(raw, want);
}

/// The count stored for a measured one gives it back, or a probe or
/// two more, at the lists it was measured with.
#[test]
fn a_measured_probe_count_survives_the_scaling() {
    for (built, now) in
        [(100, 100), (317, 480), (224, 446), (100, 1_600), (0, 90)]
    {
        for measured in 1..=60u32.min(now) {
            let stored = unscaled_nprobe(measured, built, now);
            let used = scaled_nprobe(stored, built, now);
            let ratio = f64::from(now) / f64::from(built.max(1));
            let step = if built == 0 {
                1.0
            } else {
                ratio.sqrt().ceil()
            };
            assert!(stored >= 1 && stored <= measured);
            assert!(
                used >= measured
                    && f64::from(used - measured) <= step,
                "{measured} of {now}, built {built}: {used}"
            );
        }
    }
}
