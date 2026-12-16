//! The metapage's bytes: the payload struct and its codec. What the
//! fields mean is in the parent module.

/// The payload's layout tag, its first word.
pub(super) const META_TAG: u32 = 4;
/// Layout tags older than [`META_TAG`] that read as needing a
/// REINDEX, with no other field decoded. None yet: a tag bump lists
/// the tag it replaces here. Any other tag (pg_pinecone's 2 and 3) is
/// unknown.
#[cfg(not(any(test, feature = "pg_test")))]
pub(super) const OLDER_TAGS: &[u32] = &[];
/// Tests stand tag 1 in for an older tag, so the path stays
/// exercised.
#[cfg(any(test, feature = "pg_test"))]
pub(super) const OLDER_TAGS: &[u32] = &[1];

/// Offset of the `format_version` word in the metapage payload: the
/// last of its 88 bytes.
pub(crate) const FORMAT_OFFSET: usize = 84;

/// The on-disk payload, `repr(C)` for a stable byte layout. An
/// unfiltered index stores [`FilterKind::None`](
/// crate::engine::filter::FilterKind::None), filter attnum 0 and no
/// stats page.
#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(super) struct MetaPageRaw {
    pub(super) tag: u32,
    pub(super) metric: u8,
    pub(super) is_flat: u8,
    pub(super) filter_kind: u8,
    /// [`Precision::tag`](crate::engine::options::Precision::tag):
    /// what the build held its k-means sample as (`_pad0`, zero,
    /// before the option: no known tag). Any other byte is refused
    /// as corrupt (`metapage::precision_of`): inserts check rows
    /// against it.
    pub(super) precision: u8,
    /// The heap attnum of the vector column: rescoring reads the
    /// vector back from the heap.
    pub(super) heap_attnum: i32,
    pub(super) dim: u32,
    pub(super) n_lists: u32,
    /// `D`, the RaBitQ code width (the dimension padded to 64, at
    /// least 256).
    pub(super) code_bits: u32,
    pub(super) rescore_multiplier: u32,
    pub(super) small_n_threshold: u32,
    /// The probe count the build calibrated (`engine::calibrate`), 0
    /// when it did not.
    pub(super) calib_nprobe: u32,
    pub(super) total_vectors: u32,
    pub(super) seed: u64,
    /// First block of the centroid directory page chain, or
    /// [`INVALID_BLOCK`](super::INVALID_BLOCK) when `n_lists` is 0
    /// (an unlogged index's reset image, `am::ambuildempty`).
    pub(super) centroid_dir_start: u32,
    /// The filter column's HEAP attribute number (index key column
    /// 2), 0 without one.
    pub(super) filter_heap_attnum: i32,
    /// Block of the filter-stats page ([`crate::engine::stats`]), or
    /// [`INVALID_BLOCK`](super::INVALID_BLOCK) without one
    /// (unfiltered, or an unlogged index's reset image).
    pub(super) stats_start: u32,
    /// Rows appended by `aminsert` since the build, the drift
    /// counter. Updated in place ([`bump_inserted_on_page`](
    /// super::bump_inserted_on_page)) and read fresh
    /// ([`read_inserted_count_fresh`](super::read_inserted_count_fresh)):
    /// the cached copy goes stale at the first insert.
    pub(super) inserted_since_build: u32,
    /// The RaBitQ rotation's round count.
    pub(super) rotation_rounds: u32,
    /// Bits per query coordinate of the estimator.
    pub(super) bq_bits: u32,
    /// The calibration's pool (low 16 bits), sample count (the next
    /// 11), [`Fallback`](super::Fallback) (two), queries source (two,
    /// [`QueriesSource`](super::QueriesSource); the top bit is set
    /// when the target was not reached), the sample recall and the
    /// target as `f32` bits; zero when there is none.
    pub(super) calib_pool_samples: u32,
    pub(super) calib_recall_bits: u32,
    pub(super) target_recall_bits: u32,
    /// The index format (parent module docs). Last, so the struct
    /// has no tail padding.
    pub(super) format_version: u32,
}

const _: () = {
    assert!(
        std::mem::offset_of!(MetaPageRaw, format_version)
            == FORMAT_OFFSET
    );
    assert!(size_of::<MetaPageRaw>() == FORMAT_OFFSET + 4);
};

/// A metapage payload's bytes.
pub(super) const PAYLOAD_LEN: usize = FORMAT_OFFSET + 4;
pub(super) type Payload = [u8; PAYLOAD_LEN];

/// A payload field's native-endian bytes (the layout is what a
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

/// `decode`/`encode` between the payload layout and its bytes, field
/// by field at each field's `repr(C)` offset; every field is named,
/// as `decode`'s struct literal enforces.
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

payload_codec!(MetaPageRaw {
    tag,
    metric,
    is_flat,
    filter_kind,
    precision,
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
/// with the page.
pub(crate) fn counter_offset(
    contents: &[u8]
) -> Result<usize, String> {
    let tag = contents.get(..4).map(|w| {
        u32::from_ne_bytes(w.try_into().expect("four bytes"))
    });
    let at = match tag {
        Some(META_TAG) => {
            std::mem::offset_of!(MetaPageRaw, inserted_since_build)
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

    /// Every field at its hand-counted `repr(C)` offset, and back.
    #[test]
    fn the_codec_puts_each_field_at_its_offset() {
        let raw = MetaPageRaw {
            tag: META_TAG,
            metric: 1,
            is_flat: 2,
            filter_kind: 3,
            precision: 4,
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
        assert_eq!(word(0), META_TAG);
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
        assert_eq!(MetaPageRaw::decode(&bytes), raw);
        assert_eq!(
            counter_offset(&bytes),
            Ok(60),
            "the insert counter"
        );
    }

    #[test]
    fn a_page_of_another_tag_has_no_counter() {
        for tag in [2u32, 3, 99] {
            let mut bytes = [0u8; PAYLOAD_LEN];
            bytes[..4].copy_from_slice(&tag.to_ne_bytes());
            assert!(counter_offset(&bytes).is_err(), "tag {tag}");
        }
        assert!(counter_offset(&[]).is_err());
    }
}
