//! The metapage's bytes: the v2 and v3 payload structs and their
//! codec. What the fields mean, and which builds read which, is in
//! the parent module.

pub(super) const META_VERSION_V2: u32 = 2;
pub(super) const META_VERSION_V3: u32 = 3;

/// Offset of the `format_version` word in the metapage payload: the
/// last of its 88 bytes, in v2 and v3.
pub(crate) const FORMAT_OFFSET: usize = 84;

/// The v2 on-disk payload, `repr(C)` for a stable byte layout — still
/// the live write format for unfiltered indexes (parent module docs).
/// `_reserved` gives headroom to add fields without a version bump as
/// long as they fit in the padding AND change no other page's layout;
/// filter support fails the second condition (list pages grow
/// per-record arrays), hence v3. `inserted_since_build` is exactly
/// such a padding-scavenged addition: one `u32` taken out of
/// `_reserved`, which every earlier build wrote as zero — so an
/// earlier physical index reads back as "zero inserts since
/// build", which is true, with no version bump and no REINDEX.
#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct MetaPageV2Raw {
    pub(super) version: u32,
    pub(super) mode: u8,
    pub(super) metric: u8,
    pub(super) is_flat: u8,
    pub(super) _pad0: u8,
    /// Which `heap`'s attribute number holds the indexed vector
    /// column — needed at scan time (exact-rescore, small-N
    /// bootstrap) to pull the raw vector back out of a heap tuple.
    pub(super) heap_attnum: i32,
    pub(super) dim: u32,
    pub(super) n_lists: u32,
    /// Formats 1 and 2: the FJLT code width (the `k_bits` reloption,
    /// resolved). Format 3: `D`, the RaBitQ code width (the
    /// dimension padded to 64, at least 256).
    pub(super) code_bits: u32,
    pub(super) rescore_multiplier: u32,
    pub(super) small_n_threshold: u32,
    /// Format 3: the probe count the build calibrated
    /// (`engine::calibrate`), 0 when it did not.
    pub(super) calib_nprobe: u32,
    pub(super) total_vectors: u32,
    pub(super) seed: u64,
    /// First block of the centroid directory page chain, or
    /// [`INVALID_BLOCK`](super::INVALID_BLOCK) when `is_flat` (no
    /// clustering at all).
    pub(super) centroid_dir_start: u32,
    /// Rows appended by local `aminsert` since the last `ambuild` —
    /// the stats-staleness counter (the "appended-since-build" drift
    /// metric). Updated in place via
    /// [`bump_inserted_on_page`](super::bump_inserted_on_page), read
    /// fresh via
    /// [`read_inserted_count_fresh`](super::read_inserted_count_fresh)
    /// — never maintained through the cached view, which goes stale
    /// the moment anyone inserts.
    pub(super) inserted_since_build: u32,
    /// Format 3: the RaBitQ rotation's round count (0 below format
    /// 3).
    pub(super) rotation_rounds: u32,
    /// Format 3: bits per query coordinate of the estimator (0 below
    /// format 3).
    pub(super) bq_bits: u32,
    /// Format 3, from `calib_pool_samples` on: the calibration's
    /// pool (low 16 bits), sample count (the next 13), queries
    /// source (the two above,
    /// [`QueriesSource`](super::QueriesSource); the top bit is set
    /// when the target was not reached), the sample recall and
    /// the target as `f32` bits; zero when there is none.
    pub(super) calib_pool_samples: u32,
    pub(super) calib_recall_bits: u32,
    pub(super) target_recall_bits: u32,
    /// Sized so the struct has NO tail padding (56 param bytes, 28
    /// reserved and the 4-byte `format_version` make 88, a multiple
    /// of the u64-driven 8-byte alignment): `write` copies the whole
    /// struct into a WAL-logged page, and tail padding would be
    /// uninitialized stack bytes leaking to disk.
    pub(super) _reserved: [u32; 2],
    /// The index format (parent module docs): zero in a 0.9 page,
    /// which reads as 1.
    pub(super) format_version: u32,
}

/// The v3 on-disk payload: v2's fields plus the filter column's
/// metadata. Field-for-field identical to [`MetaPageV2Raw`] through
/// `centroid_dir_start` except that v2's `_pad0` byte now carries
/// `filter_kind` (safe: v2 always wrote it as `0`, which is
/// `FilterKind::None`); the three new trailing fields take 12 bytes
/// out of v2's reserved block, keeping the same 88-byte,
/// tail-padding-free total.
#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct MetaPageV3Raw {
    pub(super) version: u32,
    pub(super) mode: u8,
    pub(super) metric: u8,
    pub(super) is_flat: u8,
    pub(super) filter_kind: u8,
    pub(super) heap_attnum: i32,
    pub(super) dim: u32,
    pub(super) n_lists: u32,
    /// As [`MetaPageV2Raw::code_bits`].
    pub(super) code_bits: u32,
    pub(super) rescore_multiplier: u32,
    pub(super) small_n_threshold: u32,
    pub(super) calib_nprobe: u32,
    pub(super) total_vectors: u32,
    pub(super) seed: u64,
    pub(super) centroid_dir_start: u32,
    /// The filter column's HEAP attribute number (index key column
    /// 2).
    pub(super) filter_heap_attnum: i32,
    /// Block of the single filter-stats page
    /// ([`crate::engine::stats`]), or
    /// [`INVALID_BLOCK`](super::INVALID_BLOCK) for a
    /// flat (small-N bootstrap) filtered index, which has no
    /// list pages to mode-select over and therefore no stats.
    pub(super) stats_start: u32,
    /// See [`MetaPageV2Raw::inserted_since_build`] — same
    /// reserved-scavenged addition (earlier v3 builds wrote this
    /// word as zero).
    pub(super) inserted_since_build: u32,
    /// As [`MetaPageV2Raw::rotation_rounds`].
    pub(super) rotation_rounds: u32,
    /// As [`MetaPageV2Raw::bq_bits`].
    pub(super) bq_bits: u32,
    /// As [`MetaPageV2Raw::calib_pool_samples`] and the two words
    /// after it.
    pub(super) calib_pool_samples: u32,
    pub(super) calib_recall_bits: u32,
    pub(super) target_recall_bits: u32,
    /// As [`MetaPageV2Raw::format_version`], at the same offset.
    pub(super) format_version: u32,
}

const _: () = {
    assert!(
        std::mem::offset_of!(MetaPageV2Raw, format_version)
            == FORMAT_OFFSET
    );
    assert!(
        std::mem::offset_of!(MetaPageV3Raw, format_version)
            == FORMAT_OFFSET
    );
    assert!(
        std::mem::size_of::<MetaPageV2Raw>() == FORMAT_OFFSET + 4
    );
    assert!(
        std::mem::size_of::<MetaPageV3Raw>() == FORMAT_OFFSET + 4
    );
};

/// A metapage payload's bytes: both layouts are this long.
pub(super) const PAYLOAD_LEN: usize = FORMAT_OFFSET + 4;
pub(super) type Payload = [u8; PAYLOAD_LEN];

/// A payload field's native-endian bytes (the layouts are what a
/// `repr(C)` struct held in memory).
trait Field: Sized {
    fn get(bytes: &[u8]) -> Self;
    fn put(
        &self,
        bytes: &mut [u8],
    );
}

macro_rules! int_field {
    ($($ty:ty),*) => {$(
        impl Field for $ty {
            fn get(bytes: &[u8]) -> Self {
                const N: usize = std::mem::size_of::<$ty>();
                <$ty>::from_ne_bytes(
                    bytes[..N].try_into().expect("field bytes"),
                )
            }
            fn put(&self, bytes: &mut [u8]) {
                bytes[..std::mem::size_of::<$ty>()]
                    .copy_from_slice(&self.to_ne_bytes());
            }
        }
    )*};
}
int_field!(u8, u32, i32, u64);

impl<const N: usize> Field for [u32; N] {
    fn get(bytes: &[u8]) -> Self {
        std::array::from_fn(|i| u32::get(&bytes[4 * i..]))
    }
    fn put(
        &self,
        bytes: &mut [u8],
    ) {
        for (i, word) in self.iter().enumerate() {
            word.put(&mut bytes[4 * i..]);
        }
    }
}

/// `decode`/`encode` between a payload layout and its bytes, field by
/// field at each field's `repr(C)` offset; every field is named, as
/// `decode`'s struct literal enforces.
macro_rules! payload_codec {
    ($ty:ident { $($field:ident),* $(,)? }) => {
        impl $ty {
            pub(super) fn decode(payload: &Payload) -> Self {
                const {
                    assert!(std::mem::size_of::<$ty>() == PAYLOAD_LEN)
                };
                Self {
                    $($field: Field::get(
                        &payload[std::mem::offset_of!($ty, $field)..],
                    ),)*
                }
            }

            pub(super) fn encode(&self) -> Payload {
                let mut payload = [0u8; PAYLOAD_LEN];
                $(self.$field.put(
                    &mut payload[std::mem::offset_of!($ty, $field)..],
                );)*
                payload
            }
        }
    };
}

payload_codec!(MetaPageV2Raw {
    version,
    mode,
    metric,
    is_flat,
    _pad0,
    heap_attnum,
    dim,
    n_lists,
    code_bits,
    rescore_multiplier,
    small_n_threshold,
    calib_nprobe,
    total_vectors,
    seed,
    centroid_dir_start,
    inserted_since_build,
    rotation_rounds,
    bq_bits,
    calib_pool_samples,
    calib_recall_bits,
    target_recall_bits,
    _reserved,
    format_version,
});

payload_codec!(MetaPageV3Raw {
    version,
    mode,
    metric,
    is_flat,
    filter_kind,
    heap_attnum,
    dim,
    n_lists,
    code_bits,
    rescore_multiplier,
    small_n_threshold,
    calib_nprobe,
    total_vectors,
    seed,
    centroid_dir_start,
    filter_heap_attnum,
    stats_start,
    inserted_since_build,
    rotation_rounds,
    bq_bits,
    calib_pool_samples,
    calib_recall_bits,
    target_recall_bits,
    format_version,
});

/// The payload's layout tag, its first word.
pub(super) fn tag_of(payload: &Payload) -> u32 {
    word_at(payload, 0)
}

pub(super) fn word_at(
    payload: &Payload,
    at: usize,
) -> u32 {
    u32::from_ne_bytes(
        payload[at..at + 4].try_into().expect("four bytes"), /* internal */
    )
}

/// Where `inserted_since_build` sits in a metapage body cut at
/// `pd_lower` (`PageBuf::used_contents`), or what is wrong
/// with the page. Version-dispatched like [`read`](super::read): v2
/// and v3 store the field at different offsets (the raw structs
/// above).
pub(crate) fn counter_offset(
    contents: &[u8]
) -> Result<usize, String> {
    let tag = contents.get(..4).map(|w| {
        u32::from_ne_bytes(w.try_into().expect("four bytes"))
    });
    let at = match tag {
        Some(META_VERSION_V2) => {
            std::mem::offset_of!(MetaPageV2Raw, inserted_since_build)
        }
        Some(META_VERSION_V3) => {
            std::mem::offset_of!(MetaPageV3Raw, inserted_since_build)
        }
        Some(other) => {
            return Err(format!("unknown metapage version {other}"));
        }
        None => return Err("the metapage is empty".into()),
    };
    if contents.len() < at + 4 {
        return Err(format!(
            "the metapage ends at byte {} before its insert counter",
            contents.len()
        ));
    }
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every v3 field at its hand-counted `repr(C)` offset, and back.
    #[test]
    fn the_v3_codec_puts_each_field_at_its_offset() {
        let raw = MetaPageV3Raw {
            version: META_VERSION_V3,
            mode: 1,
            metric: 2,
            is_flat: 3,
            filter_kind: 4,
            heap_attnum: -5,
            dim: 6,
            n_lists: 7,
            code_bits: 8,
            rescore_multiplier: 9,
            small_n_threshold: 10,
            calib_nprobe: 11,
            total_vectors: 12,
            seed: 0x0102_0304_0506_0708,
            centroid_dir_start: 13,
            filter_heap_attnum: 14,
            stats_start: 15,
            inserted_since_build: 16,
            rotation_rounds: 17,
            bq_bits: 18,
            calib_pool_samples: 19,
            calib_recall_bits: 20,
            target_recall_bits: 21,
            format_version: 22,
        };
        let bytes = raw.encode();
        let word = |at: usize| word_at(&bytes, at);
        assert_eq!(word(0), META_VERSION_V3);
        assert_eq!(bytes[4..8], [1, 2, 3, 4]);
        assert_eq!(word(8) as i32, -5);
        let words = [12, 16, 20, 24, 28, 32, 36];
        for (at, want) in words.into_iter().zip(6..) {
            assert_eq!(word(at), want, "offset {at}");
        }
        assert_eq!(
            u64::from_ne_bytes(bytes[40..48].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
        for (at, want) in (48..=84).step_by(4).zip(13..) {
            assert_eq!(word(at), want, "offset {at}");
        }
        assert_eq!(MetaPageV3Raw::decode(&bytes), raw);
    }

    /// The v2 codec writes the reserved words and reads them back.
    #[test]
    fn the_v2_codec_round_trips() {
        let mut bytes = [0u8; PAYLOAD_LEN];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = i as u8;
        }
        assert_eq!(MetaPageV2Raw::decode(&bytes).encode(), bytes);
    }

    #[test]
    fn the_codec_fields_sit_in_reserved_space_and_the_old_code_width_slot()
     {
        // Both layouts keep their size and every old field's offset;
        // `code_bits` is the old `k_bits` slot (offset 20 in
        // both), the new rounds/bq words are the first reserved ones.
        assert_eq!(std::mem::size_of::<MetaPageV2Raw>(), 88);
        assert_eq!(std::mem::size_of::<MetaPageV3Raw>(), 88);
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, code_bits),
            20
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, code_bits),
            20
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, inserted_since_build),
            52
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, rotation_rounds),
            56
        );
        assert_eq!(std::mem::offset_of!(MetaPageV2Raw, bq_bits), 60);
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, inserted_since_build),
            60
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, rotation_rounds),
            64
        );
        assert_eq!(std::mem::offset_of!(MetaPageV3Raw, bq_bits), 68);
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, format_version),
            FORMAT_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, format_version),
            FORMAT_OFFSET
        );
    }

    #[test]
    fn the_calibration_sits_in_the_old_probe_count_slot_and_the_reserved_words()
     {
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, calib_nprobe),
            32
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, calib_nprobe),
            32
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, calib_pool_samples),
            64
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, calib_recall_bits),
            68
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV2Raw, target_recall_bits),
            72
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, calib_pool_samples),
            72
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, calib_recall_bits),
            76
        );
        assert_eq!(
            std::mem::offset_of!(MetaPageV3Raw, target_recall_bits),
            80
        );
    }
}
