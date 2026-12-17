//! The metapage: block 0 of every pg_cubelet-AM index relation,
//! carrying the engine params and the filter column's metadata the
//! two-mode filtered scan needs.
//!
//! **The layout tag is checked first**: a metapage's first 4 bytes
//! are a `u32` tag, and only [`MetaPageRaw`] (`layout`, tag 4) is
//! decoded. An older tag ([`OLDER_TAGS`]; none yet) reads as needing
//! a REINDEX with no other field decoded, like an older format.
//! Anything else — pg_pinecone's tags 2 and 3, a corrupt page — is a
//! clear `ERROR` naming REINDEX rather than a guess.
//!
//! ## Format version
//!
//! The payload ends in a `format_version` word ([`FORMAT_OFFSET`])
//! that versions the whole index, list pages included: a later
//! on-disk change bumps it. This build writes [`FORMAT_VERSION`] (3:
//! RaBitQ codes, `pages`). [`read`] refuses a *newer* format with
//! `55000` and "REINDEX it" before it interprets a field. An *older*
//! one holds pages this build cannot read. [`read`] still returns it
//! ([`MetaPage::needs_reindex`]) and each entry point decides: the
//! planner walks away, scans raise `55000`, inserts skip it, VACUUM
//! and the maintenance readers warn ([`refuse_old_format`],
//! [`warn_old_format`]), until REINDEX writes the current format.
//! Only a build (`CREATE INDEX`, `REINDEX`) stamps the format; the
//! one exception is bit 16, which an insert sets when it first skips
//! an older index ([`mark_inserts_skipped`]), so writes go on until
//! the worker's `REINDEX CONCURRENTLY` replaces it. A build that
//! predates the flag reads such a word as a newer format and refuses
//! the index, rather than serve it with rows missing. The in-place page
//! update ([`bump_inserted_on_page`]) keeps what it read, so an
//! upgrade rewrites no index.
//!
//! The word's second byte is the **list page layout**
//! ([`LAYOUT_VERSION`]) within the format: an index of an older
//! layout is refused like an older format (REINDEX), a newer one like
//! a newer format.
//!
//! The payload also carries the codec (`code_bits`: `D`, the
//! dimension padded to 64 and to at least 256; `rotation_rounds`;
//! `bq_bits`, bits per query coordinate) and the build's calibration
//! (`engine::calibrate`): the probe count, the pool, the sample
//! count, whether the target was reached, where the sample's queries
//! came from ([`QueriesSource`]), the sample recall and the target.
//! Zero when nothing was calibrated (a flat index, a table below
//! `calibrate::MIN_ROWS`).

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock},
    filter::FilterKind,
    metric::Metric,
};

mod layout;

pub(crate) use self::layout::{FORMAT_OFFSET, counter_offset};
use self::layout::{
    META_TAG, MetaPageRaw, PAYLOAD_LEN, OLDER_TAGS, Payload, tag_of,
    word_at,
};

/// The metric byte, raised as a corrupt index when no build wrote it.
fn metric_of(
    index: Index,
    v: u8,
) -> Metric {
    Metric::try_from_u8(v).unwrap_or_else(|| {
        crate::errors::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — unknown metric code {v}"
        )
    })
}

/// `pg_sys::InvalidBlockNumber`: the on-disk "no block" for
/// `centroid_dir_start`, `stats_start` and a list chain's
/// `next_block`.
pub(crate) const INVALID_BLOCK: u32 = 0xFFFFFFFF;

/// The index format this build writes and the newest it reads (module
/// docs, "Format version").
pub(crate) const FORMAT_VERSION: u32 = 3;
/// The list page layout this build writes and reads within format 3
/// (module docs): the second byte of the format word. 3: a flat
/// index's one list holds its TIDs.
pub(crate) const LAYOUT_VERSION: u32 = 3;
/// Bit 16 of the format word, set on an older index once an insert
/// skipped it (module docs). A build that predates the flag reads a
/// word above 16 bits as a newer format and refuses the index.
const INSERTS_SKIPPED: u32 = 1 << 16;

/// What block 0 says: its layout tag, and from the format word the
/// format version and, within it, the list page layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stored {
    tag: u32,
    format: u32,
    layout: u32,
    /// [`INSERTS_SKIPPED`]: an insert skipped the index.
    skipped: bool,
}

/// What block 0 of an index of an older layout tag stores: only
/// [`read_or_older_tag`] makes one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OlderTag(Stored);

impl OlderTag {
    pub(crate) fn stored(self) -> Stored {
        self.0
    }
}

impl Stored {
    pub(crate) fn tag(self) -> u32 {
        self.tag
    }

    pub(crate) const CURRENT: Stored = Stored {
        tag: META_TAG,
        format: FORMAT_VERSION,
        layout: LAYOUT_VERSION,
        skipped: false,
    };

    /// The low byte of `word` is the format, the next the layout,
    /// and [`INSERTS_SKIPPED`] the flag. Any other bit above 16
    /// is none this build wrote: the word reads as that format
    /// number, which is newer than any this build knows.
    pub(crate) fn from_word(
        tag: u32,
        word: u32,
    ) -> Stored {
        let known = word & !INSERTS_SKIPPED;
        if known > 0xFFFF {
            Stored {
                tag,
                format: word,
                layout: 0,
                skipped: false,
            }
        } else {
            Stored {
                tag,
                format: known & 0xFF,
                layout: known >> 8,
                skipped: word & INSERTS_SKIPPED != 0,
            }
        }
    }

    /// A metapage of an older layout tag ([`OLDER_TAGS`]).
    pub(crate) fn has_older_tag(self) -> bool {
        OLDER_TAGS.contains(&self.tag)
    }

    pub(crate) fn word(self) -> u32 {
        self.format
            | self.layout << 8
            | if self.skipped {
                INSERTS_SKIPPED
            } else {
                0
            }
    }

    /// Whether an insert skipped this (older) index.
    pub(crate) fn inserts_skipped(self) -> bool {
        self.skipped
    }

    /// Older than this build reads: an older layout tag, an older
    /// format, the format's own older page layout, or an index
    /// that skipped inserts.
    pub(crate) fn is_older(self) -> bool {
        self.has_older_tag()
            || self.skipped
            || self.format < FORMAT_VERSION
            || (self.format == FORMAT_VERSION
                && self.layout < LAYOUT_VERSION)
    }

    /// Newer than this build reads.
    pub(crate) fn is_newer(self) -> bool {
        !self.has_older_tag()
            && (self.format > FORMAT_VERSION
                || (self.format == FORMAT_VERSION
                    && self.layout > LAYOUT_VERSION))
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

/// The parsed metapage, what [`read`] returns and [`write`] takes.
/// `Copy`, so the cache hands out values, not borrows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MetaPage {
    pub(crate) metric: Metric,
    pub(crate) is_flat: bool,
    pub(crate) heap_attnum: i16,
    pub(crate) dim: u32,
    pub(crate) n_lists: u32,
    /// Block 0's layout tag, format and page layout as read; a
    /// writer's values are ignored: every build stamps
    /// [`Stored::CURRENT`].
    pub(crate) tag: u32,
    pub(crate) format: u32,
    /// The list page layout within the format (the format word's
    /// second byte; module docs).
    pub(crate) layout: u32,
    /// RaBitQ codec: `rotation_rounds` (4), `bq_bits` (4) and
    /// `code_bits` (`D`).
    pub(crate) rotation_rounds: u32,
    pub(crate) bq_bits: u32,
    pub(crate) code_bits: u32,
    /// The `rescore_multiplier` reloption as given: `0` = not set.
    pub(crate) rescore_multiplier: u32,
    pub(crate) small_n_threshold: u32,
    /// What the build's calibration found (`engine::calibrate`): the
    /// probe count, the pool in rows, the number of sample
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
    /// Why the build did not calibrate; a flat index's is
    /// [`Fallback::None`].
    pub(crate) calib_fallback: Fallback,
    pub(crate) target_recall: f32,
    /// Rows at build time: the drift base, reported by the flat
    /// VACUUM.
    pub(crate) total_vectors: u32,
    pub(crate) seed: u64,
    pub(crate) centroid_dir_start: pg_sys::BlockNumber,
    /// [`FilterKind::None`] for an unfiltered index.
    pub(crate) filter_kind: FilterKind,
    pub(crate) filter_heap_attnum: i16,
    pub(crate) stats_start: pg_sys::BlockNumber,
    /// Rows appended by `aminsert` since the last build. Stale in the
    /// cached copy (inserts never invalidate the relcache): current
    /// readers use [`read_inserted_count_fresh`] or
    /// [`bump_inserted_on_page`]'s return value.
    pub(crate) inserted_since_build: u32,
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

    /// An index of an older format or page layout: its pages are
    /// ones this build cannot read, so it is offline until REINDEX.
    pub(crate) fn needs_reindex(&self) -> bool {
        self.stored().is_older()
    }

    pub(crate) fn stored(&self) -> Stored {
        Stored {
            tag: self.tag,
            format: self.format,
            layout: self.layout,
            skipped: false,
        }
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
    fn from_bits(bits: u32) -> QueriesSource {
        match bits {
            1 => QueriesSource::Table,
            2 => QueriesSource::Fallback,
            _ => QueriesSource::Rows,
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
    fn from_bits(bits: u32) -> Fallback {
        match bits {
            1 => Fallback::TooFewLive,
            _ => Fallback::None,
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
fn queries_source_in(words: [u32; 3]) -> QueriesSource {
    QueriesSource::from_bits(words[0] >> QUERIES_SHIFT & 0b11)
}

/// The fallback in the first calibration word.
fn fallback_in(words: [u32; 3]) -> Fallback {
    Fallback::from_bits(words[0] >> FALLBACK_SHIFT & 0b11)
}

impl MetaPage {
    /// Whether a build calibrated the defaults (a flat index and a
    /// table below [`super::calibrate::MIN_ROWS`] have none).
    pub(crate) fn calibrated(&self) -> bool {
        self.calib_samples > 0 && self.calib_nprobe > 0
    }

    /// Lists an unfiltered scan probes when no session setting says
    /// otherwise; `0` for a flat index.
    pub(crate) fn default_nprobe(&self) -> u32 {
        if self.n_lists == 0 {
            0
        } else if self.calibrated() {
            self.calib_nprobe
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
                * super::scan::ASSUMED_TOP_K as u32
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
/// measured, `None` and a zero sample count when it measured nothing.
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

impl CalibrationReport {
    /// Nothing in force, nothing measured: an older layout tag.
    pub(crate) const NONE: CalibrationReport = CalibrationReport {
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
}

impl MetaPage {
    pub(crate) fn calibration_report(&self) -> CalibrationReport {
        let serves_defaults = !self.is_flat && !self.needs_reindex();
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
/// lifetime ([`super::cache`]): only a rebuild changes it. An older
/// layout tag raises 55000 ([`refuse_old_format`]); a reader that
/// answers for an offline index uses [`read_or_older_tag`].
pub(crate) fn read(index: Index) -> MetaPage {
    read_or_older_tag(index).unwrap_or_else(|older| {
        refuse_old_format(index, older.stored())
    })
}

/// [`read`], or for an older layout tag `Err` with what block 0
/// stores: no other field of it is decoded, so there is no
/// [`MetaPage`] to misread. Not cached: such an index is rebuilt, not
/// read.
pub(crate) fn read_or_older_tag(
    index: Index
) -> Result<MetaPage, OlderTag> {
    if let Some(meta) = super::cache::meta(index) {
        return Ok(meta);
    }

    {
        let payload = read_payload(index);
        let version = tag_of(&payload);
        let stored = stored_of(&payload, version)
            .unwrap_or(Stored::from_word(version, 0));
        if stored.has_older_tag() {
            return Err(OlderTag(stored));
        }
        // A newer format or page layout is refused before any field
        // is read: its codes may be ones this build does not know.
        if stored.is_newer() {
            refuse_format(index, stored);
        }

        let result = match version {
            META_TAG => {
                let raw = MetaPageRaw::decode(&payload);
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
                MetaPage {
                    tag: META_TAG,
                    metric: metric_of(index, raw.metric),
                    is_flat: raw.is_flat != 0,
                    heap_attnum: raw.heap_attnum as i16,
                    dim: raw.dim,
                    n_lists: raw.n_lists,
                    format: stored.format,
                    layout: stored.layout,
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
                    calib_queries: queries_source_in(calibration),
                    calib_fallback: fallback_in(calibration),
                    target_recall,
                    total_vectors: raw.total_vectors,
                    seed: raw.seed,
                    centroid_dir_start: raw.centroid_dir_start,
                    filter_kind: FilterKind::from_u8(
                        index,
                        raw.filter_kind,
                    ),
                    filter_heap_attnum: raw.filter_heap_attnum as i16,
                    stats_start: raw.stats_start,
                    inserted_since_build: raw.inserted_since_build,
                }
            }
            other => {
                crate::errors::wrong_state(format!(
                    "pg_cubelet: index metapage has unknown version \
                     {other}"
                ))
                .hint(format!(
                    "this index was built by an incompatible \
                     pg_cubelet version; {}",
                    crate::errors::reindex_hint(index)
                ))
                .raise();
            }
        };

        // Every reader trusts `dim`, `n_lists` and the codec for
        // sizes and offsets; a corrupt page (`n_lists = u32::MAX`)
        // must fail here, the one place they all pass, not as an
        // out-of-bounds access later.
        validate_untrusted_fields(index, &result);

        super::cache::put_meta(index, result);
        Ok(result)
    }
}

/// Raises a corrupt index for a field outside what a build writes
/// (see the call site). Only a flat index may have no lists (an
/// unlogged index's reset image).
fn validate_untrusted_fields(
    index: Index,
    meta: &MetaPage,
) {
    if let Some(problem) = untrusted_field_problem(meta) {
        crate::errors::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — {problem}"
        );
    }
}

/// What is wrong with `meta`'s bounded fields, if anything.
fn untrusted_field_problem(meta: &MetaPage) -> Option<String> {
    let max_dim = super::pages::max_centroid_dimension() as u32;
    if meta.dim > max_dim {
        return Some(format!(
            "dim {} exceeds the maximum centroid dimension {max_dim}",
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
    // A clustered index has lists, a flat one its one list (or none:
    // an unlogged index's reset image, `am::ambuildempty`). Inserts
    // and VACUUM pick their path by `n_lists`.
    if meta.format == FORMAT_VERSION
        && (meta.is_flat && meta.n_lists > 1
            || !meta.is_flat && meta.n_lists == 0)
    {
        return Some(format!(
            "n_lists {} for a {} index",
            meta.n_lists,
            if meta.is_flat {
                "flat"
            } else {
                "clustered"
            }
        ));
    }
    // Any other codec would have the readers slice codes of the wrong
    // width.
    if meta.format == FORMAT_VERSION {
        let want = native_codec(meta.dim);
        let have =
            (meta.rotation_rounds, meta.bq_bits, meta.code_bits);
        if meta.dim == 0 || have != want {
            return Some(format!(
                "codec fields (rotation_rounds, bq_bits, code_bits) \
                 are {have:?} for dim {}, this build writes {want:?}",
                meta.dim
            ));
        }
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

/// What a metapage whose layout tag is `tag` and payload `payload`
/// stores ([`Stored::from_word`]; the older layouts kept the
/// format word at the same offset). `None` for a tag this build does
/// not know.
fn stored_of(
    payload: &Payload,
    tag: u32,
) -> Option<Stored> {
    (tag == META_TAG || OLDER_TAGS.contains(&tag)).then(|| {
        Stored::from_word(tag, word_at(payload, FORMAT_OFFSET))
    })
}

#[cfg(test)]
fn format_of(
    payload: &Payload,
    tag: u32,
) -> Option<u32> {
    stored_of(payload, tag).map(|stored| stored.format)
}

/// Raises the `55000` refusal of an index in a format or page layout
/// newer than this build's.
fn refuse_format(
    index: Index,
    stored: Stored,
) -> ! {
    let name = index.name();
    let what = if stored.format > FORMAT_VERSION {
        format!(
            "format version {} (this build reads up to \
             {FORMAT_VERSION})",
            stored.format
        )
    } else {
        format!(
            "format version {} with page layout {} (this build \
             reads up to layout {LAYOUT_VERSION})",
            stored.format, stored.layout
        )
    };

    crate::errors::error_with_code(
        PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
        format!("pg_cubelet index '{name}' has {what}: REINDEX it"),
        None,
        None,
    )
}

/// The refusal text of an index older than this build reads
/// (format or page layout), as an error and as a warning.
pub(crate) fn old_format_message(
    name: &str,
    stored: Stored,
) -> String {
    if stored.has_older_tag() {
        format!(
            "pg_cubelet index '{name}' has older metapage layout \
             {} (this build reads {META_TAG}): REINDEX it",
            stored.tag
        )
    } else if stored.skipped {
        format!(
            "pg_cubelet index '{name}' is of an older format and \
             skipped inserts (format version {} with page layout \
             {}, this build reads {FORMAT_VERSION} with layout \
             {LAYOUT_VERSION}): REINDEX it",
            stored.format, stored.layout
        )
    } else if stored.format < FORMAT_VERSION {
        format!(
            "pg_cubelet index '{name}' has format version {} (this \
             build reads {FORMAT_VERSION}): REINDEX it",
            stored.format
        )
    } else {
        format!(
            "pg_cubelet index '{name}' has format version {} with \
             page layout {} (this build reads layout \
             {LAYOUT_VERSION}): REINDEX it",
            stored.format, stored.layout
        )
    }
}

const OLD_FORMAT_HINT: &str = "indexes built by an older format \
     or page layout are offline until REINDEX; the worker rebuilds \
     them (cubelet.auto_reindex), or run \
     cubelet.reindex_native_indexes()";

/// Raises `55000` for an index older than this build reads: its
/// pages are in a layout this build cannot read (scans, inserts and
/// the engine switch refuse it). `stored` is [`MetaPage::stored`].
pub(crate) fn refuse_old_format(
    index: Index,
    stored: Stored,
) -> ! {
    let name = index.name();

    crate::errors::error_with_code(
        PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
        old_format_message(&name, stored),
        None,
        Some(OLD_FORMAT_HINT),
    )
}

/// The same as a `WARNING`, for the callers that skip the index
/// instead of failing (VACUUM, the maintenance readers, the planner).
pub(crate) fn warn_old_format(
    index: Index,
    stored: Stored,
) {
    let name = index.name();
    pg_sys::panic::ErrorReport::new(
        PgSqlErrorCode::ERRCODE_OBJECT_NOT_IN_PREREQUISITE_STATE,
        old_format_message(&name, stored),
        pgrx::function_name!(),
    )
    .set_hint(OLD_FORMAT_HINT)
    .report(PgLogLevel::WARNING);
}

/// The stored format of `index` if it is older than this build reads,
/// without raising (VACUUM's cleanup must not fail on an index it
/// skips).
pub(crate) fn stale_native_format(index: Index) -> Option<Stored> {
    let stored = peek(index)?;

    stored.is_older().then_some(stored)
}

/// Sets [`INSERTS_SKIPPED`] in `index`'s format word, once: the
/// first insert that skips an older index (`am::aminsert`); `true`
/// if this call set it. Only an older index is marked: the flag
/// means "older", so one of the current format is never taken
/// offline, however the call came to be. WAL-logged as a delta of
/// block 0, which no reader caches past its relcache entry, so no
/// invalidation.
pub(crate) fn mark_inserts_skipped(index: Index) -> bool {
    if peek(index).is_none_or(|stored| {
        stored.inserts_skipped() || !stored.is_older()
    }) {
        return false;
    }
    let at = FORMAT_OFFSET;
    let mut page = index.read(0, Lock::Exclusive);
    let payload: Payload = page.contents()[..PAYLOAD_LEN]
        .try_into()
        .expect("a page holds a metapage payload"); // internal
    // Re-checked under the lock: a rebuild or another insert may
    // have come first.
    let marked =
        stored_of(&payload, tag_of(&payload)).is_some_and(|stored| {
            stored.is_older() && !stored.inserts_skipped()
        });
    if !marked {
        return false;
    }
    let word = word_at(&payload, at);
    // The edit reaches only up to `pd_lower`.
    if page.used_contents().len() < at + 4 {
        drop(page);
        crate::errors::corrupt!(
            index,
            "pg_cubelet: corrupt metapage — pd_lower ends before \
             the format word"
        )
    }
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        image.contents_mut()[at..at + 4]
            .copy_from_slice(&(word | INSERTS_SKIPPED).to_ne_bytes())
    });

    true
}

/// What block 0 of `index` says about its format, read fresh: no
/// cache, no refusal (what `cubelet.index_format` reports). `None`:
/// no block 0, or a layout tag this build does not know.
pub(crate) fn peek(index: Index) -> Option<Stored> {
    if index.n_blocks() == 0 {
        return None;
    }
    let payload = read_payload(index);

    stored_of(&payload, tag_of(&payload))
}

/// Whether the last build of `index` found too few live rows to
/// calibrate. Read as [`peek`] does, so a corrupt page raises
/// nothing.
pub(crate) fn peek_too_few_live(index: Index) -> bool {
    index.n_blocks() > 0 && too_few_live_in(&read_payload(index))
}

/// False for a flat index, and for a page [`describe_format`] calls
/// unreadable.
fn too_few_live_in(payload: &Payload) -> bool {
    if !describe_format(stored_of(payload, tag_of(payload))).1 {
        return false;
    }
    let raw = MetaPageRaw::decode(payload);

    raw.is_flat == 0
        && fallback_in([raw.calib_pool_samples, 0, 0])
            == Fallback::TooFewLive
}

/// `(format_version, readable)` as `cubelet.index_format` reports a
/// [`peek`] result: readable only for an index of this build's format
/// and page layout, not for an older or newer one.
pub(crate) fn describe_format(
    peeked: Option<Stored>
) -> (Option<i32>, bool) {
    match peeked {
        Some(stored) => (
            Some(i32::try_from(stored.format).unwrap_or(i32::MAX)),
            !stored.is_older() && !stored.is_newer(),
        ),
        None => (None, false),
    }
}

/// A ceiling on the links of any page chain in `index`: its block
/// count plus one. Chain walkers use it so a corrupt, cyclic
/// `next_block` raises instead of spinning.
pub(crate) fn max_chain_hops(index: Index) -> u64 {
    index.n_blocks() as u64 + 1
}

/// A fresh metapage's payload, for both [`write`] and
/// [`write_init_fork_direct`], so the two can't drift.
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
        is_flat: meta.is_flat as u8,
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
        centroid_dir_start: meta.centroid_dir_start,
        filter_heap_attnum: meta.filter_heap_attnum as i32,
        stats_start: meta.stats_start,
        inserted_since_build: meta.inserted_since_build,
        rotation_rounds: meta.rotation_rounds,
        bq_bits: meta.bq_bits,
        calib_pool_samples: calibration[0],
        calib_recall_bits: calibration[1],
        target_recall_bits: calibration[2],
        format_version: Stored::CURRENT.word(),
    }
    .encode()
}

/// Writes a fresh metapage as block 0 of the main fork; `ambuild`'s
/// first page write (build order is fixed, see `engine::build`).
/// `INIT_FORKNUM` goes through [`write_init_fork_direct`].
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

/// Writes `meta` over block 0, which [`write`] made: the build's
/// last write, once calibration has read the lists.
pub(crate) fn rewrite(
    index: Index,
    meta: &MetaPage,
) {
    let payload = payload_of(meta);
    let mut page = index.read(0, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(&payload)
    });
}

/// Writes a fresh metapage as block 0 of `INIT_FORKNUM`
/// (`ambuildempty`).
///
/// Not through `GenericXLog`: `GenericXLogFinish` emits WAL only if
/// `RelationNeedsWAL`, which is false for an unlogged relation, while
/// the init fork is what `ResetUnloggedRelations` copies over the
/// main fork after a crash. Unlogged, a crash before the next
/// checkpoint leaves a zero page there and the index unreadable for
/// good. So, as core GIN's `ginbuildempty`: `ExtendBufferedRel`
/// (locked; `EB_SKIP_EXTENSION_LOCK` under `CREATE INDEX`'s exclusive
/// lock), the payload written in the shared buffer, then
/// `MarkBufferDirty` and `log_newpage_buffer` inside a critical
/// section (it asserts one). The checkpointer flushes the buffer like
/// any other.
///
/// # Safety
/// Only from `ambuildempty`, whose exclusive lock stands in for the
/// skipped extension lock.
pub(crate) unsafe fn write_init_fork_direct(
    index: Index,
    meta: &MetaPage,
) {
    // SAFETY: the caller's (`ambuildempty`'s lock); the page is
    // pinned and locked from `ExtendBufferedRel` to
    // `UnlockReleaseBuffer`, and the payload fits its body.
    unsafe {
        let bmr = pg_sys::BufferManagerRelation {
            rel: index.into(),
            smgr: std::ptr::null_mut(),
            relpersistence: 0,
        };
        // Built before the buffer is locked: nothing that can panic
        // runs while it is held unguarded.
        let payload = payload_of(meta);
        let buffer = pg_sys::ExtendBufferedRel(
            bmr,
            pg_sys::ForkNumber::INIT_FORKNUM,
            std::ptr::null_mut(),
            pg_sys::ExtendBufferedFlags::EB_LOCK_FIRST
                | pg_sys::ExtendBufferedFlags::EB_SKIP_EXTENSION_LOCK,
        );
        let page = pg_sys::BufferGetPage(buffer);
        pg_sys::PageInit(page, pg_sys::BLCKSZ as usize, 0);
        std::ptr::copy_nonoverlapping(
            payload.as_ptr(),
            pg_sys::PageGetContents(page).cast::<u8>(),
            PAYLOAD_LEN,
        );
        (*page.cast::<pg_sys::PageHeaderData>()).pd_lower +=
            PAYLOAD_LEN as u16;

        // `START_CRIT_SECTION`/`END_CRIT_SECTION` are macros pgrx
        // does not bind; they only bump `CritSectionCount`.
        pg_sys::CritSectionCount += 1;
        pg_sys::MarkBufferDirty(buffer);
        pg_sys::log_newpage_buffer(buffer, true);
        pg_sys::CritSectionCount -= 1;

        pg_sys::UnlockReleaseBuffer(buffer);
    }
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

/// The current `inserted_since_build`, read from block 0 past the
/// cache (see [`MetaPage::inserted_since_build`]). One page read,
/// for the filtered scan's mode selection, which reads the stats
/// page uncached anyway, and the drift readers.
pub(crate) fn read_inserted_count_fresh(index: Index) -> u32 {
    let payload = read_payload(index);

    match tag_of(&payload) {
        META_TAG => {
            MetaPageRaw::decode(&payload).inserted_since_build
        }
        // Callers check `needs_reindex` first: `read` raised for an
        // unknown tag, and an older tag's counter is not decoded.
        // internal
        other => error!(
            "pg_cubelet: no inserted count in metapage layout {other}"
        ),
    }
}

/// A calibrated, clustered L2 metapage of `dim` dimensions (10 lists,
/// 1,000 rows), for other modules' tests.
#[cfg(test)]
pub(crate) fn sample(dim: u32) -> MetaPage {
    tests::meta(FORMAT_VERSION, dim)
}

#[cfg(test)]
mod tests;
