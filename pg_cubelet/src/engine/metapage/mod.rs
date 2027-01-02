//! The metapage: block 0 of every pg_cubelet-AM index relation,
//! carrying the engine params and the filter column's metadata the
//! two-mode filtered scan needs.
//!
//! **The layout tag is checked first**: a metapage's first 4 bytes
//! are a `u32` tag, and only [`MetaPageRaw`] (`layout`, tag 9) is
//! decoded. Any other tag (a development build's, a corrupt page) is
//! a clear `ERROR` naming REINDEX rather than a guess.
//!
//! ## Format version
//!
//! The payload ends in a `format_version` word ([`FORMAT_OFFSET`])
//! that versions the whole index, list pages included: a later
//! on-disk change bumps it. This build writes [`FORMAT_VERSION`] (3:
//! RaBitQ codes, `pages`) and reads only that: [`read`] refuses any
//! other format with `55000` and "REINDEX it" before it interprets a
//! field. A newer one is a downgrade's; no release wrote an older
//! one. A later format keeps reading and writing every older one a
//! release wrote (docs/contributing.md): [`decode`] is the one place
//! a page's tag and format word are read, and [`MetaPage::format`]
//! carries what it found to the list page code (`pages::Geometry`,
//! whose `layout` matches on it). Only a build
//! (`CREATE INDEX`, `REINDEX`) stamps the word:
//! the in-place page update ([`bump_inserted_on_page`]) keeps what
//! it read, so an upgrade rewrites no index.
//!
//! The word's second byte is the **list page layout**
//! ([`LAYOUT_VERSION`]) within the format, refused like the format
//! when it is not this build's.
//!
//! The payload also carries the codec (`code_bits`: `D`, the
//! dimension padded to 64 and to at least 256; `rotation_rounds`;
//! `bq_bits`, bits per query coordinate) and the build's calibration
//! (`engine::calibrate`): the probe count, the pool, the sample
//! count, whether the target was reached, where the sample's queries
//! came from ([`QueriesSource`]), the sample recall and the target.
//! Zero when nothing was calibrated (a flat index, a table below
//! `calibrate::MIN_ROWS`).

use std::num::NonZeroU64;

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock},
    filter::FilterKind,
    metric::Metric,
    options::MAX_RESCORE_MULTIPLIER,
};

mod layout;

pub(crate) use self::layout::FORMAT_OFFSET;
use self::layout::{
    META_TAG, MetaPageRaw, PAYLOAD_LEN, Payload, tag_of, word_at,
};

/// The metric byte, raised as a corrupt index when no build wrote it.
fn metric_of(
    index: Index,
    v: u8,
) -> Metric {
    Metric::try_from_u8(v).unwrap_or_else(|| {
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — unknown metric code {v}"
        )
    })
}

/// `pg_sys::InvalidBlockNumber`: the on-disk "no block" for
/// `centers_start`, `stats_start` and a list chain's
/// `next_block`.
pub(crate) const INVALID_BLOCK: u32 = 0xFFFFFFFF;

/// The block of a filtered index's stats page: every build's second.
pub(crate) const STATS_BLOCK: u32 = 1;

/// The index format this build writes and the newest it reads (module
/// docs, "Format version").
pub(crate) const FORMAT_VERSION: u32 = 3;
/// The list page layout this build writes and reads within format 3
/// (module docs): the second byte of the format word. 5: a retired
/// list's tail carries its stamp.
pub(crate) const LAYOUT_VERSION: u32 = 5;

// The constants name what `Format::CURRENT` writes.
const _: () = assert!(
    Format::CURRENT.parts().0 == FORMAT_VERSION
        && Format::CURRENT.parts().1 == LAYOUT_VERSION
);

/// The index format a [`MetaPage`] was read in: which list page
/// layout its readers and writers use. One variant per format this
/// build reads, kept once a release wrote it (docs/contributing.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Format {
    /// Format 3, page layout 5: what pg_cubelet 0.1.0 writes.
    V3,
}

impl Format {
    /// What a build writes.
    pub(crate) const CURRENT: Format = Format::V3;
    /// Every format this build reads, where [`decode`] looks a page
    /// up and what the 55000 refusal lists.
    const ALL: [Format; 1] = [Format::V3];

    /// The `(format, layout)` numbers a page of this format stores.
    /// Literal, not `FORMAT_VERSION`: a bump must not relabel an
    /// older format.
    const fn parts(self) -> (u32, u32) {
        match self {
            Format::V3 => (3, 5),
        }
    }

    /// The format a page's numbers name, if this build reads it.
    fn of(stored: Stored) -> Option<Format> {
        Format::ALL
            .into_iter()
            .find(|f| f.parts() == (stored.format, stored.layout))
    }

    /// The format word a page of this format stores.
    pub(crate) fn word(self) -> u32 {
        let (format, layout) = self.parts();

        format | layout << 8
    }
}

/// What block 0 says: its layout tag, and from the format word the
/// format version and, within it, the list page layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stored {
    tag: u32,
    format: u32,
    layout: u32,
}

impl Stored {
    /// The low byte of `word` is the format, the next the layout. A
    /// word above 16 bits is none this build wrote: it reads as that
    /// format number, which is newer than any this build knows.
    pub(crate) fn from_word(
        tag: u32,
        word: u32,
    ) -> Stored {
        if word > 0xFFFF {
            Stored {
                tag,
                format: word,
                layout: 0,
            }
        } else {
            Stored {
                tag,
                format: word & 0xFF,
                layout: word >> 8,
            }
        }
    }

    pub(crate) fn word(self) -> u32 {
        self.format | self.layout << 8
    }
}

/// Block 0's payload, copied under a share lock so parsing, and any
/// error it raises, runs with the buffer released.
fn read_payload(index: Index) -> Payload {
    let page = index.read(0, Lock::Share);

    page.contents()[..PAYLOAD_LEN]
        .try_into()
        .expect("a page holds a metapage payload") // internal
}

/// What block 0's payload holds, decided once by [`decode`]. The
/// metapage's fields are the tag's, whatever the format: a
/// reader that depends on the format matches the [`Format`].
enum Decoded {
    /// A layout tag this build does not know: a development build's,
    /// a corrupt page.
    UnknownTag(u32),
    /// This tag in a format or page layout this build does not read:
    /// a newer one (a downgrade's) or one only a development build
    /// wrote. No field is read: its codes may be unknown here.
    Unreadable(Stored),
    /// A format this build reads.
    Readable(Format, MetaPageRaw),
}

/// The tag, then the format word, then the fields (module docs).
fn decode(payload: &Payload) -> Decoded {
    let tag = tag_of(payload);
    if tag != META_TAG {
        return Decoded::UnknownTag(tag);
    }
    let stored =
        Stored::from_word(tag, word_at(payload, FORMAT_OFFSET));

    match Format::of(stored) {
        Some(format) => {
            Decoded::Readable(format, MetaPageRaw::decode(payload))
        }
        None => Decoded::Unreadable(stored),
    }
}

impl Decoded {
    /// What the page says about its format ([`peek`]); `None` for an
    /// unknown tag.
    fn stored(&self) -> Option<Stored> {
        match self {
            Decoded::UnknownTag(_) => None,
            Decoded::Unreadable(stored) => Some(*stored),
            Decoded::Readable(format, _) => {
                Some(Stored::from_word(META_TAG, format.word()))
            }
        }
    }
}

/// The parsed metapage, what [`read`] returns and [`write`] takes.
/// `Copy`, so the cache hands out values, not borrows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetaPage {
    /// The format the index was built in, kept until a `REINDEX`:
    /// only a build sets it, a rewrite keeps what [`read`] gave.
    pub(crate) format: Format,
    pub(crate) metric: Metric,
    pub(crate) heap_attnum: i16,
    pub(crate) dim: u32,
    pub(crate) n_lists: u32,
    /// RaBitQ codec: `rotation_rounds` (4), `bq_bits` (4) and
    /// `code_bits` (`D`).
    pub(crate) rotation_rounds: u32,
    pub(crate) bq_bits: u32,
    pub(crate) code_bits: u32,
    /// The `rescore_multiplier` reloption as given: `0` = not set.
    pub(crate) rescore_multiplier: u32,
    /// The reloption at the build, which it was built flat under; of
    /// a cosine index that fell flat at least a tenth of the table's
    /// rows (`engine::build`).
    pub(crate) small_n_threshold: u32,
    /// What the build's calibration found (`engine::calibrate`), or
    /// `engine::recalibrate` since: the probe count for
    /// [`Self::built_lists`], the pool in rows, the number of sample
    /// queries and their recall@10, and the `target_recall` it aimed
    /// at. All zero for a flat index and a table too small to
    /// calibrate.
    pub(crate) calib_nprobe: u32,
    pub(crate) calib_pool: u32,
    pub(crate) calib_samples: u32,
    /// Whether a pair reached the target (see
    /// `calibrate::MARGIN_SIGMAS`): `false` for a best effort
    /// and when nothing was measured.
    pub(crate) calib_reached: bool,
    pub(crate) calib_recall: f32,
    /// Where the calibration's queries came from;
    /// [`QueriesSource::Rows`] when nothing was calibrated.
    pub(crate) calib_queries: QueriesSource,
    /// Why the build did not calibrate; a flat build's is
    /// [`Fallback::None`].
    pub(crate) calib_fallback: Fallback,
    pub(crate) target_recall: f32,
    /// Rows at build time: the base of the drift, of the bound past
    /// which VACUUM splits a list and of a flat index's growth.
    pub(crate) total_vectors: u32,
    pub(crate) seed: u64,
    /// The center pages' first block, their chain id, and how many
    /// groups they name (`super::pages`).
    pub(crate) centers_start: pg_sys::BlockNumber,
    pub(crate) centers_chain: u32,
    pub(crate) n_groups: u32,
    /// [`FilterKind::None`] for an unfiltered index.
    pub(crate) filter_kind: FilterKind,
    pub(crate) filter_heap_attnum: i16,
    pub(crate) stats_start: pg_sys::BlockNumber,
    /// Rows appended by `aminsert` since the last build, as of the
    /// [`read`] that returned this, which takes the word from block 0
    /// each time (inserts never invalidate the relcache). Later:
    /// [`read_inserted_count_fresh`] or [`bump_inserted_on_page`]'s
    /// return value.
    pub(crate) inserted_since_build: u32,
    /// Bumped by each directory change since the build (a split's
    /// or a rewrite's publish, new groups') and by
    /// [`set_calibration`]: [`read`]
    /// reloads a cached copy of another.
    pub(crate) generation: u32,
    /// The lists the build trained, 0 for one too small to cluster
    /// ([`MetaPage::built_flat`]): the base
    /// [`MetaPage::default_nprobe`] scales the calibrated probe count
    /// from.
    pub(crate) built_lists: u32,
}

/// What VACUUM's splits (`engine::split`) and new groups
/// (`engine::regroup`) keep in the metapage beside the directory,
/// read fresh from block 0 ([`read_split_state`]): most changes to
/// these do not move the generation, so the cached [`MetaPage`] does
/// not follow them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitState {
    pub(crate) n_lists: u32,
    pub(crate) next_chain_id: u32,
    /// The oldest stamp of the pages no list names: once every
    /// snapshot is past it, a VACUUM looks which it can free. `None`
    /// when none wait.
    pub(crate) recycle: Option<NonZeroU64>,
    /// A VACUUM began to split or rewrite lists or to group them
    /// anew and did not finish (a crash, a cancel, pages it could
    /// not record as waiting).
    pub(crate) interrupted: bool,
    /// New groups of the lists there are were not worth writing
    /// (`engine::regroup`).
    pub(crate) keeps_groups: bool,
}

impl MetaPage {
    pub(crate) fn has_filter(&self) -> bool {
        self.filter_kind != FilterKind::None
    }

    /// The filter column's kind; `None` for an unfiltered index,
    /// never `Some(FilterKind::None)`.
    pub(crate) fn filter(&self) -> Option<FilterKind> {
        self.has_filter().then_some(self.filter_kind)
    }

    /// `D / 8`: bytes of one stored code.
    pub(crate) fn code_bytes(&self) -> usize {
        super::pages::code_bytes(self.dim as usize)
    }
}

/// Where a build's calibration queries came from
/// (`calibration_queries`; two bits of the first calibration word).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueriesSource {
    /// Rows of the indexed table (the default).
    Rows = 0,
    /// A sample of the table named by `calibration_queries`.
    Table = 1,
    /// `calibration_queries` was set but could not be read at a
    /// rebuild: rows were used.
    Fallback = 2,
}

impl QueriesSource {
    /// `None` for bits no build writes.
    fn from_bits(bits: u32) -> Option<QueriesSource> {
        match bits {
            0 => Some(QueriesSource::Rows),
            1 => Some(QueriesSource::Table),
            2 => Some(QueriesSource::Fallback),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            QueriesSource::Rows => "rows",
            QueriesSource::Table => "table",
            QueriesSource::Fallback => "fallback",
        }
    }
}

/// Why a clustered build did not calibrate, two bits of the first
/// calibration word. Zero, [`Fallback::None`], in an index built
/// before it was recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fallback {
    None = 0,
    /// Too few live rows: not calibrated.
    TooFewLive = 1,
}

impl Fallback {
    /// `None` for bits no build writes.
    fn from_bits(bits: u32) -> Option<Fallback> {
        match bits {
            0 => Some(Fallback::None),
            1 => Some(Fallback::TooFewLive),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> Option<&'static str> {
        match self {
            Fallback::None => None,
            Fallback::TooFewLive => Some("too_few_live"),
        }
    }
}

const SAMPLES_SHIFT: u32 = 16;
/// The sample count's width: [`FALLBACK_SHIFT`] sits above it (a
/// sample is at most `calibrate::MAX_SAMPLES`, 200).
const SAMPLES_MASK: u32 = 0x7FF;
const FALLBACK_SHIFT: u32 = 27;
const QUERIES_SHIFT: u32 = 29;
const NOT_REACHED_BIT: u32 = 1 << 31;
const _: () =
    assert!(super::calibrate::MAX_SAMPLES as u32 <= SAMPLES_MASK);
// Each field starts where the one below it ends.
const _: () = assert!(
    SAMPLES_SHIFT + SAMPLES_MASK.count_ones() == FALLBACK_SHIFT
        && FALLBACK_SHIFT + 2 == QUERIES_SHIFT
        && NOT_REACHED_BIT == 1 << (QUERIES_SHIFT + 2)
);

/// The calibration's words as the metapage stores them: the pool in
/// the low 16 bits of the first, the sample count in the next 11, the
/// fallback and the queries source in two each above them (zero until
/// [`with_fallback`] and [`with_queries_source`]) and a set
/// top bit for a target not reached, then the sample recall and the
/// target as `f32` bits.
pub(crate) fn pack_calibration(
    pool: u32,
    samples: u32,
    reached: bool,
    recall: f32,
    target: f32,
) -> [u32; 3] {
    debug_assert!(pool <= 0xFFFF && samples <= SAMPLES_MASK);

    [
        pool.min(0xFFFF)
            | samples.min(SAMPLES_MASK) << SAMPLES_SHIFT
            | if !reached && samples > 0 {
                NOT_REACHED_BIT
            } else {
                0
            },
        recall.to_bits(),
        target.to_bits(),
    ]
}

/// `words` with the queries `source` set.
pub(crate) fn with_queries_source(
    mut words: [u32; 3],
    source: QueriesSource,
) -> [u32; 3] {
    words[0] = words[0] & !(0b11 << QUERIES_SHIFT)
        | (source as u32) << QUERIES_SHIFT;

    words
}

/// `words` with `fallback` set.
fn with_fallback(
    mut words: [u32; 3],
    fallback: Fallback,
) -> [u32; 3] {
    words[0] = words[0] & !(0b11 << FALLBACK_SHIFT)
        | (fallback as u32) << FALLBACK_SHIFT;

    words
}

/// [`pack_calibration`] backwards: `(pool, samples, reached, recall,
/// target)`; `reached` is false when nothing was measured.
pub(crate) fn unpack_calibration(
    words: [u32; 3]
) -> (u32, u32, bool, f32, f32) {
    let samples = words[0] >> SAMPLES_SHIFT & SAMPLES_MASK;

    (
        words[0] & 0xFFFF,
        samples,
        samples > 0 && words[0] & NOT_REACHED_BIT == 0,
        f32::from_bits(words[1]),
        f32::from_bits(words[2]),
    )
}

/// The queries source in the first calibration word.
fn queries_source_in(words: [u32; 3]) -> Option<QueriesSource> {
    QueriesSource::from_bits(words[0] >> QUERIES_SHIFT & 0b11)
}

/// The fallback in the first calibration word.
fn fallback_in(words: [u32; 3]) -> Option<Fallback> {
    Fallback::from_bits(words[0] >> FALLBACK_SHIFT & 0b11)
}

/// The probe count for `now` lists, calibrated at `built`: it grows
/// with the square root of the list count (as simulated for
/// `engine::split`), at most `now`.
pub(crate) fn scaled_nprobe(
    calibrated: u32,
    built: u32,
    now: u32,
) -> u32 {
    if built == 0 || now <= built {
        return calibrated;
    }
    let ratio = (f64::from(now) / f64::from(built)).sqrt();

    ((f64::from(calibrated) * ratio).ceil() as u32).min(now)
}

/// The probe count to store for `measured` to be what
/// [`scaled_nprobe`] gives for `now` lists, or the least above it
/// that it can give: a probe or two.
pub(crate) fn unscaled_nprobe(
    measured: u32,
    built: u32,
    now: u32,
) -> u32 {
    (1..=measured)
        .find(|&n| scaled_nprobe(n, built, now) >= measured)
        .unwrap_or(measured)
}

impl MetaPage {
    /// Whether a build calibrated the defaults (a flat index and a
    /// table below [`super::calibrate::MIN_ROWS`] have none).
    pub(crate) fn calibrated(&self) -> bool {
        self.calib_samples > 0 && self.calib_nprobe > 0
    }

    /// The build trained no list: it had too few rows to cluster
    /// (under `small_n_threshold`, or none live) and made one with a
    /// zero centroid. VACUUM splits it once it has grown
    /// (`engine::split`), and the maintenance worker rebuilds the
    /// index (`maintain::outgrown`).
    pub(crate) fn built_flat(&self) -> bool {
        self.built_lists == 0
    }

    /// [`built_flat`](Self::built_flat) and not split since: every
    /// scan rescores the whole list (`engine::scan`).
    pub(crate) fn is_flat(&self) -> bool {
        self.n_lists == 1 && self.built_flat()
    }

    /// Lists an unfiltered scan probes when no session setting says
    /// otherwise.
    pub(crate) fn default_nprobe(&self) -> u32 {
        if self.calibrated() {
            scaled_nprobe(
                self.calib_nprobe,
                self.built_lists,
                self.n_lists,
            )
        } else {
            super::options::fallback_nprobe(self.n_lists)
        }
    }

    /// Rows an unfiltered scan rescores when no session setting says
    /// otherwise: the reloption, else the calibrated pool, else
    /// [`super::options::FALLBACK_POOL`].
    pub(crate) fn default_pool(&self) -> u32 {
        if self.rescore_multiplier > 0 {
            self.rescore_multiplier
                * super::options::ASSUMED_TOP_K as u32
        } else if self.calibrated() && self.calib_pool > 0 {
            self.calib_pool
        } else {
            super::options::FALLBACK_POOL
        }
    }
}

/// What `cubelet.index_calibration` reports. `nprobe` and `pool` are
/// the defaults a scan uses (`None` where none apply: a flat index,
/// one that needs a REINDEX); the `calib_` fields are what the build
/// or the last recalibration measured, `None` and a zero sample count
/// when nothing was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CalibrationReport {
    pub(crate) nprobe: Option<i32>,
    pub(crate) pool: Option<i32>,
    pub(crate) calib_nprobe: Option<i32>,
    pub(crate) calib_pool: Option<i32>,
    pub(crate) calib_recall: Option<f32>,
    pub(crate) calib_samples: i32,
    pub(crate) target_recall: Option<f32>,
    pub(crate) calib_reached: Option<bool>,
    /// `rows`, `table` or `fallback` (see [`QueriesSource`]); `None`
    /// when nothing was measured.
    pub(crate) queries_source: Option<&'static str>,
    /// Queries drawn from the `calibration_queries` table: the
    /// sample when `queries_source` is `table`, else 0.
    pub(crate) queries_count: i32,
    /// `too_few_live` (see [`Fallback`]).
    pub(crate) fallback: Option<&'static str>,
}

impl MetaPage {
    pub(crate) fn calibration_report(&self) -> CalibrationReport {
        let serves_defaults = !self.is_flat();
        let measured = serves_defaults && self.calibrated();

        CalibrationReport {
            nprobe: serves_defaults
                .then(|| self.default_nprobe() as i32),
            pool: serves_defaults.then(|| self.default_pool() as i32),
            calib_nprobe: measured
                .then_some(self.calib_nprobe as i32),
            calib_pool: measured.then_some(self.calib_pool as i32),
            calib_recall: measured.then_some(self.calib_recall),
            calib_samples: if measured {
                self.calib_samples as i32
            } else {
                0
            },
            target_recall: (serves_defaults
                && self.target_recall > 0.0)
                .then_some(self.target_recall),
            calib_reached: measured.then_some(self.calib_reached),
            queries_source: measured
                .then_some(self.calib_queries.as_str()),
            queries_count: if measured
                && self.calib_queries == QueriesSource::Table
            {
                self.calib_samples as i32
            } else {
                0
            },
            fallback: serves_defaults
                .then(|| self.calib_fallback.as_str())
                .flatten(),
        }
    }
}

/// The codec fields of an index over `dim` dimensions:
/// `(rotation_rounds, bq_bits, code_bits)`.
pub(crate) fn native_codec(dim: u32) -> (u32, u32, u32) {
    (
        super::rotation::ROUNDS as u32,
        super::rabitq::QUERY_BITS,
        super::pages::code_bits(dim as usize) as u32,
    )
}

/// Reads and validates block 0 (module docs). Cached per relcache
/// lifetime ([`super::cache`]) and generation: a split, a rewrite,
/// new groups or a new calibration bump [`MetaPage::generation`], so
/// each call reads that word fresh (one share-locked page) and
/// decodes the page again only when it moved. A format or page layout
/// other than this build's raises 55000.
pub(crate) fn read(index: Index) -> MetaPage {
    let payload = read_payload(index);
    if let Some(meta) = super::cache::meta(index)
        && generation_in(&payload) == Some(meta.generation)
    {
        return MetaPage {
            inserted_since_build: word_at(
                &payload,
                std::mem::offset_of!(
                    MetaPageRaw,
                    inserted_since_build
                ),
            ),
            ..meta
        };
    }

    let (format, raw) = match decode(&payload) {
        Decoded::Readable(format, raw) => (format, raw),
        Decoded::Unreadable(stored) => refuse_format(index, stored),
        Decoded::UnknownTag(tag) => {
            crate::errors::wrong_state(format!(
                "pg_cubelet: index metapage has unknown version {tag}"
            ))
            .hint(format!(
                "this index was built by an incompatible \
                 pg_cubelet version; {}",
                index.reindex_hint()
            ))
            .raise();
        }
    };
    let result = from_raw(index, format, raw);

    // Every reader trusts `dim`, `n_lists` and the codec for
    // sizes and offsets; a corrupt page (`n_lists = u32::MAX`)
    // must fail here, the one place they all pass, not as an
    // out-of-bounds access later.
    validate_untrusted_fields(index, &result);

    super::cache::put_meta(index, result);

    result
}

/// The generation word of a payload of this tag.
fn generation_in(payload: &Payload) -> Option<u32> {
    let at = std::mem::offset_of!(MetaPageRaw, generation);

    (tag_of(payload) == META_TAG).then(|| word_at(payload, at))
}

/// The generation in block 0 now, past the cache: whether a directory
/// read, or one being read, is outdated.
pub(crate) fn read_generation_fresh(index: Index) -> Option<u32> {
    generation_in(&read_payload(index))
}

/// The fields of a page of `format`, before
/// [`validate_untrusted_fields`].
fn from_raw(
    index: Index,
    format: Format,
    raw: MetaPageRaw,
) -> MetaPage {
    let calibration = [
        raw.calib_pool_samples,
        raw.calib_recall_bits,
        raw.target_recall_bits,
    ];
    let (
        calib_pool,
        calib_samples,
        calib_reached,
        calib_recall,
        target_recall,
    ) = unpack_calibration(calibration);
    let (Some(calib_queries), Some(calib_fallback)) =
        (queries_source_in(calibration), fallback_in(calibration))
    else {
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — calibration word {:#x}",
            raw.calib_pool_samples
        )
    };

    MetaPage {
        format,
        metric: metric_of(index, raw.metric),
        heap_attnum: raw.heap_attnum as i16,
        dim: raw.dim,
        n_lists: raw.n_lists,
        rotation_rounds: raw.rotation_rounds,
        bq_bits: raw.bq_bits,
        code_bits: raw.code_bits,
        rescore_multiplier: raw.rescore_multiplier,
        small_n_threshold: raw.small_n_threshold,
        calib_nprobe: raw.calib_nprobe,
        calib_pool,
        calib_samples,
        calib_reached,
        calib_recall,
        calib_queries,
        calib_fallback,
        target_recall,
        total_vectors: raw.total_vectors,
        seed: raw.seed,
        centers_start: raw.centers_start,
        centers_chain: raw.centers_chain,
        n_groups: raw.n_groups,
        filter_kind: FilterKind::from_u8(index, raw.filter_kind),
        filter_heap_attnum: raw.filter_heap_attnum as i16,
        stats_start: raw.stats_start,
        inserted_since_build: raw.inserted_since_build,
        generation: raw.generation,
        built_lists: raw.built_lists,
    }
}

fn split_state_of(raw: &MetaPageRaw) -> SplitState {
    SplitState {
        n_lists: raw.n_lists,
        next_chain_id: raw.next_chain_id,
        recycle: NonZeroU64::new(raw.recycle_xid),
        interrupted: raw.split_state & SPLIT_RUNNING != 0,
        keeps_groups: raw.split_state & KEEPS_GROUPS != 0,
    }
}

/// The split state in block 0 now, past the cache ([`SplitState`]).
/// Callers [`read`] first, which raised for a page this build does
/// not read.
pub(crate) fn read_split_state(index: Index) -> SplitState {
    match decode(&read_payload(index)) {
        Decoded::Readable(_, raw) => split_state_of(&raw),
        // internal
        Decoded::Unreadable(_) | Decoded::UnknownTag(_) => error!(
            "pg_cubelet: no split state in a metapage this build \
             does not read"
        ),
    }
}

/// `split_state`'s bit for splits or new groups that a VACUUM began
/// and has not finished.
const SPLIT_RUNNING: u32 = 1;
/// `split_state`'s bit for lists that keep the groups they have.
const KEEPS_GROUPS: u32 = 2;

/// Raises a corrupt index for a field outside what a build writes
/// (see the call site).
fn validate_untrusted_fields(
    index: Index,
    meta: &MetaPage,
) {
    let problem = untrusted_field_problem(meta)
        .or_else(|| column_problem(index, meta))
        .or_else(|| stats_place_problem(meta));
    if let Some(problem) = problem {
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — {problem}"
        );
    }
}

/// What is wrong with `meta`'s table columns, if anything: Postgres
/// reads a row's column by them unchecked, and a datum of another
/// column or type would be taken for a vector or a text.
fn column_problem(
    index: Index,
    meta: &MetaPage,
) -> Option<String> {
    let want = index.vector_attnum();
    if meta.heap_attnum != want {
        return Some(format!(
            "vector column {}, the index is on {want}",
            meta.heap_attnum
        ));
    }
    let Some((want, ty)) = index.filter_column() else {
        return meta.has_filter().then(|| {
            "a filter column on an index with no column for it"
                .to_string()
        });
    };
    if meta.filter_heap_attnum != want {
        return Some(format!(
            "filter column {}, the index's is {want}",
            meta.filter_heap_attnum
        ));
    }

    (FilterKind::from_type(ty) != Some(meta.filter_kind)).then(|| {
        format!(
            "filter kind {:?} for a column of type {}",
            meta.filter_kind,
            crate::pg::type_name(ty).unwrap_or_default()
        )
    })
}

/// What is wrong with the stats page's place, if anything: VACUUM
/// writes over it (`stats::rewrite`). Asked once the filter column is
/// known to be the index's.
fn stats_place_problem(meta: &MetaPage) -> Option<String> {
    match (meta.has_filter(), meta.stats_start) {
        (true, STATS_BLOCK) | (false, INVALID_BLOCK) => None,
        (true, INVALID_BLOCK) => {
            Some("no stats page for the filter column".to_string())
        }
        (true, at) => Some(format!(
            "the stats page at block {at}, not {STATS_BLOCK}"
        )),
        (false, at) => Some(format!(
            "a stats page at block {at} without a filter column"
        )),
    }
}

/// What is wrong with `meta`'s bounded fields, if anything.
fn untrusted_field_problem(meta: &MetaPage) -> Option<String> {
    let max_dim = super::pages::max_dimension() as u32;
    if meta.dim > max_dim {
        return Some(format!(
            "dim {} exceeds the maximum dimension {max_dim}",
            meta.dim
        ));
    }
    if meta.n_lists > super::options::MAX_N_LISTS {
        return Some(format!(
            "n_lists {} exceeds the maximum {}",
            meta.n_lists,
            super::options::MAX_N_LISTS
        ));
    }
    // Every index has a list, an empty one too.
    if meta.n_lists == 0 {
        return Some("n_lists is 0".to_string());
    }
    // No group is empty.
    if meta.n_groups == 0 || meta.n_groups > meta.n_lists {
        return Some(format!(
            "n_groups {} is not within 1..={}, the lists",
            meta.n_groups, meta.n_lists
        ));
    }
    if meta.rescore_multiplier > MAX_RESCORE_MULTIPLIER {
        return Some(format!(
            "rescore_multiplier {} exceeds the maximum \
             {MAX_RESCORE_MULTIPLIER}",
            meta.rescore_multiplier
        ));
    }
    // Any other codec would have the readers slice codes of the wrong
    // width.
    let want = native_codec(meta.dim);
    let have = (meta.rotation_rounds, meta.bq_bits, meta.code_bits);
    if meta.dim == 0 || have != want {
        return Some(format!(
            "codec fields (rotation_rounds, bq_bits, code_bits) are \
             {have:?} for dim {}, this build writes {want:?}",
            meta.dim
        ));
    }

    calibration_problem(meta)
}

/// What is wrong with the calibration words: they are zero together
/// or describe a pair this build could have found (a probe count
/// within the lists, a pool, a recall and a target in `0..=1`).
fn calibration_problem(meta: &MetaPage) -> Option<String> {
    let unit = |x: f32| x.is_finite() && (0.0..=1.0).contains(&x);
    if !unit(meta.calib_recall) || !unit(meta.target_recall) {
        return Some(format!(
            "calibration recall {} or target {} is not within 0..=1",
            meta.calib_recall, meta.target_recall
        ));
    }
    if meta.calib_nprobe > meta.n_lists {
        return Some(format!(
            "calibrated probe count {} exceeds n_lists {}",
            meta.calib_nprobe, meta.n_lists
        ));
    }
    let none = meta.calib_nprobe == 0;
    if none != (meta.calib_pool == 0)
        || none != (meta.calib_samples == 0)
        || (none
            && (meta.calib_reached
                || meta.calib_queries != QueriesSource::Rows))
        || (!none && meta.calib_fallback == Fallback::TooFewLive)
    {
        return Some(format!(
            "calibration (probes {}, pool {}, samples {}) is only \
             partly set",
            meta.calib_nprobe, meta.calib_pool, meta.calib_samples
        ));
    }

    None
}

#[cfg(test)]
fn format_of(payload: &Payload) -> Option<u32> {
    decode(payload).stored().map(|stored| stored.format)
}

/// Raises the `55000` refusal of an index in a format or page layout
/// this build does not read.
fn refuse_format(
    index: Index,
    stored: Stored,
) -> ! {
    let name = index.qualified_name();

    crate::errors::error_with_code(
        PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
        format_message(&name, stored),
        None,
        Some(&index.reindex_hint()),
    )
}

/// The refusal text of an index in a format or page layout this
/// build does not read; `name` as Postgres quotes it.
pub(crate) fn format_message(
    name: &str,
    stored: Stored,
) -> String {
    refusal_text(name, stored, &Format::ALL.map(Format::parts))
}

/// [`format_message`] for a build that reads the `(format, layout)`
/// pairs `readable`: a known format names its layouts, another
/// format the formats.
fn refusal_text(
    name: &str,
    stored: Stored,
    readable: &[(u32, u32)],
) -> String {
    let mut layouts: Vec<u32> = readable
        .iter()
        .filter(|(format, _)| *format == stored.format)
        .map(|(_, layout)| *layout)
        .collect();
    layouts.sort_unstable();
    let what = if layouts.is_empty() {
        let mut formats: Vec<u32> =
            readable.iter().map(|(format, _)| *format).collect();
        formats.sort_unstable();
        formats.dedup();
        format!(
            "format version {} (this build reads {})",
            stored.format,
            listed(&formats)
        )
    } else {
        format!(
            "format version {} with page layout {} (this build \
             reads layout {})",
            stored.format,
            stored.layout,
            listed(&layouts)
        )
    };

    format!("pg_cubelet index {name} has {what}: REINDEX it")
}

/// `3`, `3 and 4`, `2, 3 and 4`.
fn listed(numbers: &[u32]) -> String {
    let words: Vec<String> =
        numbers.iter().map(u32::to_string).collect();
    match words.split_last() {
        Some((last, rest)) if !rest.is_empty() => {
            format!("{} and {last}", rest.join(", "))
        }
        _ => words.concat(),
    }
}

/// `(format_version, readable)` of block 0 of `index`, read fresh:
/// no cache, no refusal (what `cubelet.index_format` reports).
/// Readable only in this build's format and page layout; no format
/// without a block 0 or for a layout tag this build does not know.
pub(crate) fn peek(index: Index) -> (Option<i32>, bool) {
    if index.n_blocks() == 0 {
        return (None, false);
    }

    describe(&decode(&read_payload(index)))
}

/// [`peek`]'s answer for a decoded page.
fn describe(decoded: &Decoded) -> (Option<i32>, bool) {
    let readable = match decoded {
        Decoded::Readable(..) => true,
        Decoded::Unreadable(_) | Decoded::UnknownTag(_) => false,
    };
    let format = decoded.stored().map(|stored| {
        i32::try_from(stored.format).unwrap_or(i32::MAX)
    });

    (format, readable)
}

/// Whether the last build of `index` found too few live rows to
/// calibrate. Read as [`peek`] does, so a corrupt page raises
/// nothing.
pub(crate) fn peek_too_few_live(index: Index) -> bool {
    index.n_blocks() > 0 && too_few_live_in(&read_payload(index))
}

/// False for a page of another format or tag.
fn too_few_live_in(payload: &Payload) -> bool {
    let raw = match decode(payload) {
        Decoded::Readable(_, raw) => raw,
        Decoded::Unreadable(_) | Decoded::UnknownTag(_) => {
            return false;
        }
    };

    fallback_in([raw.calib_pool_samples, 0, 0])
        == Some(Fallback::TooFewLive)
}

/// The rows of an index built flat ([`MetaPage::built_flat`]) and its
/// [`MetaPage::small_n_threshold`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlatRows {
    pub built: u32,
    /// Since the build; rolled-back inserts count too.
    pub inserted: u32,
    pub small_n_threshold: u32,
}

/// The [`FlatRows`] of an index built flat; `None` for another. Read
/// as [`peek`] does, so a corrupt page raises nothing: the
/// maintenance worker asks every index (`maintain::outgrown`).
pub(crate) fn peek_flat_rows(index: Index) -> Option<FlatRows> {
    if index.n_blocks() == 0 {
        return None;
    }

    flat_rows_in(&read_payload(index))
}

/// `None` too for a page of another format or tag.
fn flat_rows_in(payload: &Payload) -> Option<FlatRows> {
    let raw = match decode(payload) {
        Decoded::Readable(_, raw) => raw,
        Decoded::Unreadable(_) | Decoded::UnknownTag(_) => {
            return None;
        }
    };

    // As `MetaPage::built_flat`.
    (raw.built_lists == 0).then_some(FlatRows {
        built: raw.total_vectors,
        inserted: raw.inserted_since_build,
        small_n_threshold: raw.small_n_threshold,
    })
}

/// A ceiling on the links of any page chain in `index`: its block
/// count plus one. Chain walkers use it so a corrupt, cyclic
/// `next_block` raises instead of spinning.
pub(crate) fn max_chain_hops(index: Index) -> u64 {
    index.n_blocks() as u64 + 1
}

/// A fresh metapage's payload, for both [`write`] and [`body`], so
/// the two can't drift.
fn payload_of(meta: &MetaPage) -> Payload {
    let calibration = with_queries_source(
        pack_calibration(
            meta.calib_pool,
            meta.calib_samples,
            meta.calib_reached,
            meta.calib_recall,
            meta.target_recall,
        ),
        meta.calib_queries,
    );
    let calibration = with_fallback(calibration, meta.calib_fallback);

    MetaPageRaw {
        tag: META_TAG,
        metric: meta.metric.as_u8(),
        filter_kind: meta.filter_kind.as_u8(),
        _pad0: 0,
        heap_attnum: meta.heap_attnum as i32,
        dim: meta.dim,
        n_lists: meta.n_lists,
        code_bits: meta.code_bits,
        rescore_multiplier: meta.rescore_multiplier,
        small_n_threshold: meta.small_n_threshold,
        calib_nprobe: meta.calib_nprobe,
        total_vectors: meta.total_vectors,
        seed: meta.seed,
        centers_start: meta.centers_start,
        filter_heap_attnum: meta.filter_heap_attnum as i32,
        stats_start: meta.stats_start,
        inserted_since_build: meta.inserted_since_build,
        rotation_rounds: meta.rotation_rounds,
        bq_bits: meta.bq_bits,
        calib_pool_samples: calibration[0],
        calib_recall_bits: calibration[1],
        target_recall_bits: calibration[2],
        generation: meta.generation,
        // Past the center pages', the last a build gives.
        next_chain_id: meta.centers_chain + 1,
        built_lists: meta.built_lists,
        recycle_xid: 0,
        split_state: 0,
        centers_chain: meta.centers_chain,
        n_groups: meta.n_groups,
        format_version: meta.format.word(),
    }
    .encode()
}

/// A fresh metapage's page body, for an unlogged index's init fork
/// (`engine::build::empty_index`).
pub(crate) fn body(meta: &MetaPage) -> Vec<u8> {
    payload_of(meta).to_vec()
}

/// Writes a fresh metapage as block 0 of the main fork; `ambuild`'s
/// first page write (build order is fixed, see `engine::build`).
pub(crate) fn write(
    index: Index,
    meta: &MetaPage,
) {
    let payload = payload_of(meta);
    // SAFETY: `ambuild` is the only caller, on a new relation no
    // other backend writes until the build marks it ready
    // (`buffer::Index::extend_unshared`).
    let mut page = unsafe { index.extend_unshared() };
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(&payload)
    });
}

/// `meta`'s payload with the split fields of `old`: [`MetaPage`] does
/// not carry them, or may hold an older value.
fn payload_over(
    old: &Payload,
    meta: &MetaPage,
) -> Payload {
    let old = MetaPageRaw::decode(old);

    MetaPageRaw {
        generation: old.generation,
        next_chain_id: old.next_chain_id,
        recycle_xid: old.recycle_xid,
        split_state: old.split_state,
        ..MetaPageRaw::decode(&payload_of(meta))
    }
    .encode()
}

/// Writes `meta` over block 0, which [`write`] made: the build's
/// last write, once calibration has read the lists.
pub(crate) fn rewrite(
    index: Index,
    meta: &MetaPage,
) {
    let mut page = index.read(0, Lock::Exclusive);
    let old = page.contents()[..PAYLOAD_LEN]
        .try_into()
        .expect("a page holds a metapage payload"); // internal
    let payload = payload_over(old, meta);
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(&payload)
    });
}

/// TEST-ONLY: overwrites the metapage's vector column number, or
/// (`filter`) its filter column's, as a damaged page would read.
#[cfg(feature = "pg_test")]
pub(crate) fn test_set_attnum(
    index: Index,
    filter: bool,
    attnum: i32,
) {
    let mut page = index.read(0, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        let at = if filter {
            std::mem::offset_of!(MetaPageRaw, filter_heap_attnum)
        } else {
            std::mem::offset_of!(MetaPageRaw, heap_attnum)
        };
        image.contents_mut()[at..at + 4]
            .copy_from_slice(&attnum.to_ne_bytes())
    });
    drop(page);
    index.invalidate_relcache();
}

/// Usable bytes of a page after `PageInit(page, BLCKSZ, 0)`, what
/// every page layout budgets against.
pub(crate) fn usable_page_bytes() -> usize {
    pg_sys::BLCKSZ as usize - size_of::<pg_sys::PageHeaderData>()
}

/// TEST-ONLY: overwrites `n_lists` on disk, past the reloption's
/// bound, to craft the corruption [`validate_untrusted_fields`]
/// catches.
#[cfg(feature = "pg_test")]
pub(crate) fn test_corrupt_n_lists(
    index: Index,
    value: u32,
) {
    test_write_bytes(
        index,
        std::mem::offset_of!(MetaPageRaw, n_lists),
        &value.to_ne_bytes(),
    )
}

/// TEST-ONLY: sets the bits of the calibration's queries source to
/// ones no build writes.
#[cfg(feature = "pg_test")]
pub(crate) fn test_corrupt_queries_source(index: Index) {
    test_write_u32(
        index,
        std::mem::offset_of!(MetaPageRaw, calib_pool_samples),
        0b11 << QUERIES_SHIFT,
    )
}

/// TEST-ONLY: overwrites the `u32` at `offset` of the payload
/// (`FORMAT_OFFSET`: the format word; 0: the layout tag) and
/// invalidates the relcache.
#[cfg(feature = "pg_test")]
pub(crate) fn test_write_u32(
    index: Index,
    offset: usize,
    value: u32,
) {
    test_write_bytes(index, offset, &value.to_ne_bytes())
}

/// TEST-ONLY: moves the generation, as a change of the directory
/// does, and changes nothing else.
#[cfg(feature = "pg_test")]
pub(crate) fn test_bump_generation(index: Index) {
    let generation = read(index).generation;

    test_write_u32(
        index,
        std::mem::offset_of!(MetaPageRaw, generation),
        generation + 1,
    )
}

/// TEST-ONLY: stores `code` as the metric byte.
#[cfg(feature = "pg_test")]
pub(crate) fn test_write_metric(
    index: Index,
    code: u8,
) {
    test_write_bytes(
        index,
        std::mem::offset_of!(MetaPageRaw, metric),
        &[code],
    )
}

/// TEST-ONLY: stores `byte` in the padding.
#[cfg(feature = "pg_test")]
pub(crate) fn test_write_pad(
    index: Index,
    byte: u8,
) {
    test_write_bytes(
        index,
        std::mem::offset_of!(MetaPageRaw, _pad0),
        &[byte],
    )
}

/// TEST-ONLY: stores `code` as the filter-kind byte.
#[cfg(feature = "pg_test")]
pub(crate) fn test_write_filter_kind(
    index: Index,
    code: u8,
) {
    test_write_bytes(
        index,
        std::mem::offset_of!(MetaPageRaw, filter_kind),
        &[code],
    )
}

#[cfg(feature = "pg_test")]
fn test_write_bytes(
    index: Index,
    offset: usize,
    bytes: &[u8],
) {
    let mut page = index.read(0, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        image.contents_mut()[offset..offset + bytes.len()]
            .copy_from_slice(bytes)
    });
    drop(page);
    index.invalidate_relcache();
}

/// Where `inserted_since_build` sits in a metapage body cut at
/// `pd_lower` (`PageBuf::used_contents`), or what is wrong with the
/// page: [`decode`] reads it as [`read`] does, so the counter is
/// bumped only in a page of this build's format.
pub(crate) fn counter_offset(
    contents: &[u8]
) -> Result<usize, String> {
    let Some(payload) = contents
        .get(..PAYLOAD_LEN)
        .and_then(|bytes| <&Payload>::try_from(bytes).ok())
    else {
        return Err(format!(
            "the metapage ends at byte {}, short of its \
             {PAYLOAD_LEN}-byte payload",
            contents.len()
        ));
    };

    match decode(payload) {
        Decoded::Readable(..) => Ok(std::mem::offset_of!(
            MetaPageRaw,
            inserted_since_build
        )),
        Decoded::Unreadable(stored) => Err(format!(
            "format word {:#x}, which this build does not read",
            stored.word()
        )),
        Decoded::UnknownTag(tag) => {
            Err(format!("unknown metapage version {tag}"))
        }
    }
}

/// Increments `inserted_since_build` at `at` ([`counter_offset`]) in
/// `contents`, a registered GenericXLog image of the metapage held
/// exclusively (the lock serializes concurrent inserters). Never
/// through the cached [`MetaPage`], which would turn every insert
/// into "cached value + 1". Returns the new count.
pub(crate) fn bump_inserted_on_page(
    contents: &mut [u8],
    at: usize,
) -> u32 {
    let word = &mut contents[at..at + 4];
    let count =
        u32::from_ne_bytes((&*word).try_into().expect("four bytes"))
            .saturating_add(1);
    word.copy_from_slice(&count.to_ne_bytes());

    count
}

/// The fields of a metapage image's payload VACUUM (`engine::split`,
/// `engine::regroup`) changes in place, through [`edit_on_page`].
/// Only [`publish`](Self::publish), [`republish`](Self::republish)
/// and [`publish_groups`](Self::publish_groups) move the generation:
/// the others leave the directory as it was.
pub(crate) struct SplitFields<'a>(&'a mut MetaPageRaw);

impl SplitFields<'_> {
    /// Takes `n` chain ids for chains about to be written and returns
    /// the first, before any page carries them: an unpublished
    /// chain's id is never handed out again. `Err` where the ids
    /// would wrap.
    pub(crate) fn reserve_chain_ids(
        &mut self,
        n: u32,
    ) -> Result<u32, String> {
        let first = self.0.next_chain_id;
        self.0.next_chain_id =
            first.checked_add(n).ok_or_else(|| {
                format!("next_chain_id {first} has no {n} ids left")
            })?;

        Ok(first)
    }

    /// The publish of a split: one more list, a new generation, and a
    /// chain that waits from `recycle_xid`. `Err` (nothing changed)
    /// where the directory the caller grew does not match: `entries`
    /// entries before it grew, at the ceiling of lists, or a
    /// chain id (`first_new`) never reserved.
    pub(crate) fn publish(
        &mut self,
        entries: usize,
        first_new: u32,
        recycle_xid: u64,
    ) -> Result<(), String> {
        let lists = self.0.n_lists;
        if lists as usize != entries
            || lists >= super::options::MAX_N_LISTS
            || first_new >= self.0.next_chain_id
        {
            return Err(format!(
                "n_lists {lists} and next_chain_id {} for a \
                 directory of {entries} entries and new chain \
                 {first_new}",
                self.0.next_chain_id
            ));
        }
        self.0.n_lists += 1;
        // New centroids may part better.
        self.0.split_state &= !KEEPS_GROUPS;
        self.0.generation = self.0.generation.wrapping_add(1);
        self.wait_from(recycle_xid);

        Ok(())
    }

    /// The publish of a list rewritten (`engine::split`, "Sparse
    /// lists"): as many lists, their centroids as they were, a new
    /// generation, and a chain that waits from `recycle_xid`. `Err`
    /// (nothing changed) where its chain id was never reserved.
    pub(crate) fn republish(
        &mut self,
        new_chain: u32,
        recycle_xid: u64,
    ) -> Result<(), String> {
        if new_chain >= self.0.next_chain_id {
            return Err(format!(
                "next_chain_id {} for a list rewritten as chain \
                 {new_chain}",
                self.0.next_chain_id
            ));
        }
        self.0.generation = self.0.generation.wrapping_add(1);
        self.wait_from(recycle_xid);

        Ok(())
    }

    /// The publish of new groups (`engine::regroup`): the center
    /// pages, `centers`' first block and chain id, a new generation,
    /// and an old directory that waits from `recycle_xid`. `Err`
    /// (nothing changed) where they are not groups of this many lists
    /// or their chain id was never reserved.
    pub(crate) fn publish_groups(
        &mut self,
        n_lists: usize,
        n_groups: u32,
        centers: (u32, u32),
        recycle_xid: u64,
    ) -> Result<(), String> {
        let lists = self.0.n_lists;
        let (start, chain) = centers;
        if lists as usize != n_lists
            || !(1..=lists).contains(&n_groups)
            || chain >= self.0.next_chain_id
        {
            return Err(format!(
                "n_lists {lists} and next_chain_id {} for a \
                 directory of {n_lists} entries in {n_groups} \
                 groups and center chain {chain}",
                self.0.next_chain_id
            ));
        }
        self.0.centers_start = start;
        self.0.centers_chain = chain;
        self.0.n_groups = n_groups;
        self.0.generation = self.0.generation.wrapping_add(1);
        self.wait_from(recycle_xid);

        Ok(())
    }

    /// Pages no list names wait from `recycle_xid`, the next full
    /// transaction id, unless some wait already: a VACUUM past the
    /// oldest looks at each chain's own stamp, and moving this one
    /// would only put that off. One of the future is damaged, or
    /// older than a `pg_resetwal`, and would wait for ever.
    pub(crate) fn wait_from(
        &mut self,
        recycle_xid: u64,
    ) {
        if !(1..=recycle_xid).contains(&self.0.recycle_xid) {
            self.0.recycle_xid = recycle_xid;
        }
    }

    /// The pages that wait were looked at: `oldest` is the oldest
    /// stamp left, `None` for none.
    pub(crate) fn wait_for(
        &mut self,
        oldest: Option<NonZeroU64>,
    ) {
        self.0.recycle_xid = oldest.map_or(0, NonZeroU64::get);
    }

    /// New groups came to nothing: none are tried before the next
    /// split.
    pub(crate) fn keep_groups(&mut self) {
        self.0.split_state |= KEEPS_GROUPS;
    }

    pub(crate) fn set_split_running(
        &mut self,
        running: bool,
    ) {
        if running {
            self.0.split_state |= SPLIT_RUNNING;
        } else {
            self.0.split_state &= !SPLIT_RUNNING;
        }
    }
}

/// Stores what `engine::recalibrate` found, `nprobe` as counted for
/// `n_lists` lists, at the pool the build measured if it did. The
/// generation moves with it, so that every backend's next scan reads
/// the metapage again. Like any page edit it outlives a rollback.
pub(crate) fn set_calibration(
    index: Index,
    n_lists: u32,
    found: &super::calibrate::Outcome,
    target: f64,
    source: QueriesSource,
) {
    let mut page = index.read(0, Lock::Exclusive);
    let edited = buffer::try_write(
        index,
        [(&mut page, Image::Delta)],
        |[image]| {
            edit_raw(image.contents_mut(), |raw| {
                let pool = match raw.calib_pool_samples & 0xFFFF {
                    0 => found.pool,
                    built => built,
                };
                let words = with_queries_source(
                    pack_calibration(
                        pool,
                        found.samples,
                        found.reached,
                        found.recall as f32,
                        target as f32,
                    ),
                    source,
                );
                raw.calib_nprobe = unscaled_nprobe(
                    found.nprobe,
                    raw.built_lists,
                    n_lists,
                );
                raw.calib_pool_samples = words[0];
                raw.calib_recall_bits = words[1];
                raw.target_recall_bits = words[2];
                raw.generation = raw.generation.wrapping_add(1);
            })
        },
    );
    if let Err(problem) = edited {
        drop(page);
        crate::engine::buffer::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — {problem}"
        );
    }
}

/// Changes the split fields of the metapage whose image `contents`
/// is (a registered GenericXLog image, block 0 held exclusively). The
/// payload is decoded as [`read`] does, so only a page of this
/// build's format is changed.
pub(crate) fn edit_on_page<T>(
    contents: &mut [u8],
    edit: impl FnOnce(&mut SplitFields<'_>) -> T,
) -> Result<T, String> {
    edit_raw(contents, |raw| edit(&mut SplitFields(raw)))
}

fn edit_raw<T>(
    contents: &mut [u8],
    edit: impl FnOnce(&mut MetaPageRaw) -> T,
) -> Result<T, String> {
    let at = counter_offset(contents)?;
    debug_assert_eq!(
        at,
        std::mem::offset_of!(MetaPageRaw, inserted_since_build)
    );
    let payload: &mut Payload = (&mut contents[..PAYLOAD_LEN])
        .try_into()
        .expect("counter_offset checked the length"); // internal
    let Decoded::Readable(_, mut raw) = decode(payload) else {
        unreachable!("counter_offset decoded it") // internal
    };
    let out = edit(&mut raw);
    *payload = raw.encode();

    Ok(out)
}

/// The current `inserted_since_build`, read from block 0 past the
/// cache (see [`MetaPage::inserted_since_build`]). One page read,
/// for the filtered scan's mode selection, which reads the stats
/// page uncached anyway, and the drift readers.
pub(crate) fn read_inserted_count_fresh(index: Index) -> u32 {
    match decode(&read_payload(index)) {
        Decoded::Readable(_, raw) => raw.inserted_since_build,
        // Callers `read` first, which raised for any other page.
        // internal
        Decoded::Unreadable(stored) => error!(
            "pg_cubelet: no inserted count in a metapage of format \
             word {:#x}",
            stored.word()
        ),
        // internal
        Decoded::UnknownTag(tag) => error!(
            "pg_cubelet: no inserted count in metapage layout {tag}"
        ),
    }
}

/// A calibrated, clustered L2 metapage of `dim` dimensions (10 lists,
/// 1,000 rows), for other modules' tests.
#[cfg(test)]
pub(crate) fn sample(dim: u32) -> MetaPage {
    tests::meta(dim)
}

#[cfg(test)]
mod tests;
