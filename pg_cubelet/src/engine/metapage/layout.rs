//! The metapage's bytes: the payload struct and its codec. What the
//! fields mean is in the parent module.

#![forbid(unsafe_code)]

/// The payload's layout tag, its first word. 9: directory pages have
/// a flags word.
pub(super) const META_TAG: u32 = 9;
/// Offset of the `format_version` word in the metapage payload: the
/// last of its 120 bytes.
pub(crate) const FORMAT_OFFSET: usize = 116;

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
    pub(super) filter_kind: u8,
    /// Padding: written as zero, ignored on read; may be nonzero in
    /// older indexes.
    pub(super) _pad0: u16,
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
    /// The probe count calibrated (`engine::calibrate`,
    /// `engine::recalibrate`), as for `built_lists` lists; 0 when
    /// none was.
    pub(super) calib_nprobe: u32,
    pub(super) total_vectors: u32,
    pub(super) seed: u64,
    /// First block of the centroid directory's center pages
    /// (`crate::engine::pages`).
    pub(super) centers_start: u32,
    /// The filter column's HEAP attribute number (index key column
    /// 2), 0 without one.
    pub(super) filter_heap_attnum: i32,
    /// Block of the filter-stats page ([`crate::engine::stats`]), or
    /// [`INVALID_BLOCK`](super::INVALID_BLOCK) without one
    /// (unfiltered).
    pub(super) stats_start: u32,
    /// Rows appended by `aminsert` since the build, the drift
    /// counter, which also paces the maintenance worker's reads of
    /// the lists. Updated in place ([`bump_inserted_on_page`](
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
    /// Bumped by each change to the directory after the build (a
    /// split or a rewrite, `engine::split`, or new groups,
    /// `engine::regroup`) and by a new calibration
    /// (`engine::recalibrate`): caches of an older one reload.
    pub(super) generation: u32,
    /// The chain id the next new chain gets; a build numbers its
    /// lists `1..=n_lists`, then its groups, then the center pages.
    pub(super) next_chain_id: u32,
    /// The lists the build trained, the base of the calibrated probe
    /// count and of the splits; 0 if it had too few rows to cluster
    /// and made one untrained list (`MetaPage::built_flat`).
    pub(super) built_lists: u32,
    /// The next full transaction id when the oldest of the pages that
    /// wait for reuse began to (a split's or a rewrite's retired
    /// chain, an old directory, or chains never published), 0 when
    /// none wait: once no snapshot is older, a VACUUM looks at them
    /// all (`engine::split`, "Page reuse").
    pub(super) recycle_xid: u64,
    /// Bit 0: a VACUUM began to split or rewrite lists or to group
    /// them anew and has not finished. Bit 1: groups made anew came
    /// to nothing, and no list was split since.
    pub(super) split_state: u32,
    /// The chain id of the center pages.
    pub(super) centers_chain: u32,
    /// The groups the directory's lists are in: the entries of the
    /// center pages.
    pub(super) n_groups: u32,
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
int_field!(u8, u16, u32, i32, u64);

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
    filter_kind,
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
    centers_start,
    filter_heap_attnum,
    stats_start,
    inserted_since_build,
    rotation_rounds,
    bq_bits,
    calib_pool_samples,
    calib_recall_bits,
    target_recall_bits,
    generation,
    next_chain_id,
    built_lists,
    recycle_xid,
    split_state,
    centers_chain,
    n_groups,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every field at its hand-counted `repr(C)` offset, and back.
    #[test]
    fn the_codec_puts_each_field_at_its_offset() {
        let raw = MetaPageRaw {
            tag: META_TAG,
            metric: 1,
            filter_kind: 3,
            _pad0: 4,
            heap_attnum: -5,
            dim: 6,
            n_lists: 7,
            code_bits: 8,
            rescore_multiplier: 9,
            small_n_threshold: 10,
            calib_nprobe: 11,
            total_vectors: 12,
            seed: 0x0102_0304_0506_0708,
            centers_start: 13,
            filter_heap_attnum: 14,
            stats_start: 15,
            inserted_since_build: 16,
            rotation_rounds: 17,
            bq_bits: 18,
            calib_pool_samples: 19,
            calib_recall_bits: 20,
            target_recall_bits: 21,
            generation: 22,
            next_chain_id: 23,
            built_lists: 24,
            recycle_xid: 0x1112_1314_1516_1718,
            split_state: 25,
            centers_chain: 26,
            n_groups: 27,
            format_version: 28,
        };
        let bytes = raw.encode();
        let word = |at: usize| word_at(&bytes, at);
        assert_eq!(word(0), META_TAG);
        assert_eq!(bytes[4..6], [1, 3]);
        assert_eq!(bytes[6..8], 4u16.to_ne_bytes());
        assert_eq!(word(8) as i32, -5);
        let words = [12, 16, 20, 24, 28, 32, 36];
        for (at, want) in words.into_iter().zip(6..) {
            assert_eq!(word(at), want, "offset {at}");
        }
        assert_eq!(
            u64::from_ne_bytes(bytes[40..48].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
        for (at, want) in (48..=92).step_by(4).zip(13..) {
            assert_eq!(word(at), want, "offset {at}");
        }
        assert_eq!(
            u64::from_ne_bytes(bytes[96..104].try_into().unwrap()),
            0x1112_1314_1516_1718
        );
        let last = [104, 108, 112, 116].map(word);
        assert_eq!(last, [25, 26, 27, 28]);
        assert_eq!(MetaPageRaw::decode(&bytes), raw);
    }
}
