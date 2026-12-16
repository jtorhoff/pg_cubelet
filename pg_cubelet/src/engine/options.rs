//! `CREATE INDEX ... USING cubelet (...) WITH (...)` reloptions,
//! registered with Postgres's reloptions machinery (as bloom and
//! pgvector do) so Postgres validates types and bounds itself.
//!
//! [`build_parallelism`] reads a GUC instead: a build's thread count
//! leaves no trace on disk or in results, so a session `SET` is the
//! right surface.

use std::sync::OnceLock;

use pgrx::prelude::*;

use super::buffer::Index;
use super::rebuild::Rebuild;
use super::rows::Held;

/// The parsed, defaulted reloptions every build and scan reads, via
/// [`effective`].
pub(crate) struct Options {
    /// `0` means "auto: `ceil(sqrt(row_count))`" — resolved by
    /// `engine::build`, which is the only place that knows
    /// `row_count`.
    pub(crate) n_lists: u32,
    /// `0` = not set: the build calibrates the pool
    /// (`engine::calibrate`).
    pub(crate) rescore_multiplier: u32,
    pub(crate) small_n_threshold: u32,
    /// `0` means "auto-derive at build time" — see `engine::build`'s
    /// seed resolution.
    pub(crate) seed: u32,
    /// The recall@10 the build calibrates the probe count and pool
    /// for.
    pub(crate) target_recall: f64,
    /// `schema.table` or `schema.table(column)`: real queries to
    /// calibrate on instead of table rows
    /// (`crate::calibration_queries`); `None` when not set.
    pub(crate) calibration_queries: Option<String>,
    /// What the build holds each row as.
    pub(crate) precision: Precision,
}

/// `precision`: what a build holds each row as while it builds. `f16`
/// and `f8unit` round the build's copy, never the table's: the
/// rescore and calibration's truth read the table, so they trade
/// only the centroids' and the codes' accuracy for build memory (4,
/// 2 or 1 bytes a component).
///
/// Ordered by strictness: each holds a subset of the rows the one
/// before it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Precision {
    /// The column's own: `f32`s, a `halfvec`'s halves.
    F32,
    /// Halves, rounded to nearest.
    F16,
    /// One byte a component, an 8-bit UNORM over [-1, 1]
    /// ([`FP8Unit`](super::rows::FP8Unit)): unit vectors only, others
    /// refused.
    F8Unit,
}

/// The row [`Precision::check_row`] refuses.
#[derive(Clone, Copy)]
pub(crate) enum CheckedRow {
    /// A statement's: it is not stored if refused. Also one REPACK
    /// replays into its copy ([`Index::is_repack_copy`]), whose
    /// statement has committed.
    Inserted,
    /// One a build found in the table, at this heap tuple: in its
    /// scan, or after it for a concurrent build.
    Stored((pg_sys::BlockNumber, pg_sys::OffsetNumber)),
}

impl Precision {
    /// The next one that holds more, `None` for `f32`.
    pub(crate) fn wider(self) -> Option<Precision> {
        match self {
            Precision::F32 => None,
            Precision::F16 => Some(Precision::F32),
            Precision::F8Unit => Some(Precision::F16),
        }
    }

    /// The metapage's byte for it, a magic tag that reads as its
    /// width in hex.
    pub(crate) fn tag(self) -> u8 {
        match self {
            Precision::F32 => 0x32,
            Precision::F16 => 0x16,
            Precision::F8Unit => 0x08,
        }
    }

    /// `None` for a byte no build of this version writes.
    pub(crate) fn from_tag(tag: u8) -> Option<Precision> {
        Self::ALL.into_iter().find(|p| p.tag() == tag)
    }

    pub(crate) const ALL: [Precision; 3] =
        [Precision::F32, Precision::F16, Precision::F8Unit];

    /// The option's value, as `CREATE INDEX .. WITH (precision = ..)`
    /// spells it ([`Display`](std::fmt::Display) writes it).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
            Precision::F8Unit => "f8unit",
        }
    }

    /// What a build holds a row of the column as (`half`: a
    /// `halfvec`'s).
    pub(crate) fn held(
        self,
        half: bool,
    ) -> Held {
        match self {
            Precision::F32 => Held::native(half),
            Precision::F16 => Held::FP16,
            Precision::F8Unit => Held::FP8Unit,
        }
    }

    /// The largest component magnitude it holds, `None` for any:
    /// f8unit's 1 (and the rounding a unit vector's `x / |x|` can
    /// leave), f16's 65504 (past it a half is infinite).
    fn bound(self) -> Option<f32> {
        match self {
            Precision::F32 => None,
            Precision::F16 => Some(65504.0),
            Precision::F8Unit => Some(1.0 + 1e-5),
        }
    }

    /// Clamps `vector` into what this precision holds: for a dead row
    /// the build indexes but no scan returns (`check_row` is for the
    /// rows a scan can).
    pub(crate) fn clip(
        self,
        vector: &mut [f32],
    ) {
        if let Some(bound) = self.bound() {
            for x in vector {
                *x = x.clamp(-bound, bound);
            }
        }
    }

    /// Raises 22003 for `vector` (`row`'s) if a component is past
    /// what this precision holds, or for f8unit if it is no unit
    /// vector (its norm off 1 by more than [`F8_NORM_SLACK`]: a short
    /// row would round to a few codes, a long one can pass ±1). Such
    /// a row is refused, not clipped or made infinite, at the build
    /// and at an insert alike (a rebuild would refuse the row then).
    /// The HINT ends with the SQL that widens `index` ([`widen`]);
    /// with `pending`, a wider reloption the index was not yet
    /// rebuilt with (and that holds the row), the `REINDEX` that
    /// applies it.
    pub(crate) fn check_row(
        self,
        vector: &[f32],
        row: CheckedRow,
        index: Index,
        pending: Option<Precision>,
    ) {
        let Some(bound) = self.bound() else {
            return;
        };
        let at = vector.iter().position(|x| x.abs() > bound);
        let norm = (self == Precision::F8Unit)
            .then(|| {
                vector
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    .sqrt()
            })
            .filter(|n| (n - 1.0).abs() > F8_NORM_SLACK);
        if at.is_none() && norm.is_none() {
            return;
        }
        let Some(wider) = self.wider() else {
            return;
        };
        let range = match self {
            Precision::F8Unit => "[-1, 1]",
            _ => "+-65504",
        };
        let stored = "store normalized vectors (UPDATE .. SET .. = \
                      l2_normalize(..)), or ";
        let (what, normalize) = match row {
            // REPACK's replay: the statement has committed, and this
            // tuple goes with the transient table.
            CheckedRow::Inserted if index.is_repack_copy() => (
                "a vector written during the REPACK".to_string(),
                stored,
            ),
            CheckedRow::Inserted => (
                "the inserted vector".to_string(),
                "write l2_normalize(..) of the vector instead, or ",
            ),
            CheckedRow::Stored((block, offset)) => (
                format!(
                    "the vector at heap tuple ({block},{offset})"
                ),
                stored,
            ),
        };
        let normalize = if self == Precision::F8Unit {
            normalize
        } else {
            ""
        };
        let problem = match at {
            Some(at) => format!(
                "component {} = {}, outside the {range}",
                at + 1,
                vector[at]
            ),
            None => format!(
                "norm {:.6}, not the unit length",
                norm.unwrap_or_default()
            ),
        };
        let (built, remedy) = match pending {
            Some(set) => (
                format!(
                    ", as built (precision = {set} applies at the \
                     next rebuild)"
                ),
                as_set(index, row),
            ),
            None => (String::new(), widen(index, wider, row)),
        };
        crate::errors::out_of_range(format!(
            "pg_cubelet: {what} has {problem} that precision = \
             {self} holds{built}"
        ))
        .hint(format!("{normalize}{remedy}"))
        .raise();
    }
}

/// The SQL that lifts the precision `index` was built with, once
/// the reloption no longer asks for it: its REINDEX, or for an
/// insert a leftover copy refuses, the copy's DROP.
fn as_set(
    index: Index,
    row: CheckedRow,
) -> String {
    let rebuild = Rebuild::of(index);
    match (row, rebuild.drop_copy()) {
        (CheckedRow::Inserted, Some(drop)) => {
            format!("{drop}, then the insert again")
        }
        _ => rebuild.reindex(),
    }
}

/// The SQL that gives `index` precision `wider`. An index created
/// in this (sub)transaction goes with the error: a `CREATE INDEX`'s
/// is created again with it. One whose table also got new storage
/// here may instead be an `ALTER TABLE`'s rebuild, which a TRUNCATE
/// looks like: that one is altered before the `ALTER TABLE` runs
/// again, and the hint names both. A partition's came with the
/// `CREATE INDEX` on the partitioned table, or an `ATTACH PARTITION`,
/// which takes an index the partition already has. A leftover
/// `REINDEX CONCURRENTLY` copy that refuses an insert is dropped: if
/// its index refuses the row too, that one's hint widens it. Any
/// other is altered and rebuilt ([`Rebuild`]).
fn widen(
    index: Index,
    wider: Precision,
    row: CheckedRow,
) -> String {
    // REPACK's copy is new too, but no CREATE INDEX made it.
    if index.is_repack_copy() || !index.created_in_this_subxact() {
        let rebuild = Rebuild::of(index);
        return match (row, rebuild.drop_copy()) {
            (CheckedRow::Inserted, Some(drop)) => {
                format!("{drop}, then the insert again")
            }
            _ => rebuild.retry_at_precision(wider),
        };
    }
    let create = with_precision(&index.definition(), wider)
        .unwrap_or_else(|| {
            format!(
                "the CREATE INDEX again, WITH (precision = {wider})"
            )
        });
    if index.is_partition() {
        let hint = format!(
            "the CREATE INDEX on the partitioned table again, WITH \
             (precision = {wider}); or, if an ATTACH PARTITION \
             built it: {create}, then the ATTACH PARTITION again"
        );
        if !index.table_rewritten_in_this_subxact() {
            return hint;
        }
        // An ALTER TABLE's rebuild takes the partitioned index's
        // options, which no ALTER INDEX changes.
        return format!(
            "{hint}; or, if an ALTER TABLE rebuilt it: DROP INDEX \
             the partitioned table's index, run the ALTER TABLE, \
             then the CREATE INDEX again, WITH (precision = {wider})"
        );
    }
    if index.table_rewritten_in_this_subxact() {
        return format!(
            "{create}; or, if an ALTER TABLE rebuilt it: ALTER INDEX \
             {} SET (precision = {wider}), then the ALTER TABLE \
             again",
            crate::errors::index_sql_name(index)
        );
    }
    create
}

/// `def`, a `pg_get_indexdef`, with its precision option set to
/// `wider`: the option is in the one `WITH (..)` before any `WHERE`,
/// its name quoted (a keyword) or not. Without one (reset since the
/// build), it is added there, or in a `WITH (..)` of its own before
/// any `TABLESPACE` or `WHERE`. Text inside quotes (names, values)
/// is never taken for either; `None` if the shape is not that.
fn with_precision(
    def: &str,
    wider: Precision,
) -> Option<String> {
    let bare = outside_quotes(def);
    let find = |pat: &str, from: usize, to: usize| {
        def[from..to]
            .match_indices(pat)
            .map(|(at, _)| from + at)
            .filter(|&at| bare[at..at + pat.len()].iter().all(|&b| b))
            .collect::<Vec<usize>>()
    };
    let head = find(" WHERE ", 0, def.len())
        .first()
        .copied()
        .unwrap_or(def.len());
    let option = format!("\"precision\"={wider}");
    let with = match find(" WITH (", 0, head)[..] {
        [] => {
            let at = find(" TABLESPACE ", 0, head)
                .first()
                .copied()
                .unwrap_or(head);
            return Some(format!(
                "{} WITH ({option}){}",
                &def[..at],
                &def[at..]
            ));
        }
        [with] => with,
        _ => return None,
    };
    let options = with + " WITH (".len();
    let close = *find(")", options, head).first()?;
    let starts: Vec<usize> = std::iter::once(options)
        .chain(
            find(", ", options, close).into_iter().map(|at| at + 2),
        )
        .collect();
    let ends: Vec<usize> = starts
        .iter()
        .skip(1)
        .map(|&at| at - 2)
        .chain(std::iter::once(close))
        .collect();
    for (&at, &end) in starts.iter().zip(&ends) {
        for name in ["\"precision\"=", "precision="] {
            if def[at..end].starts_with(name) {
                let value = at + name.len();
                return Some(format!(
                    "{}{wider}{}",
                    &def[..value],
                    &def[end..]
                ));
            }
        }
    }
    Some(format!("{}{option}, {}", &def[..options], &def[options..]))
}

/// Per byte of `def`, whether it is outside `"..."` and `'...'`
/// (a doubled quote inside one escapes it); the quotes are inside.
fn outside_quotes(def: &str) -> Vec<bool> {
    let bytes = def.as_bytes();
    let mut out = vec![true; bytes.len()];
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if q != b'"' && q != b'\'' {
            i += 1;
            continue;
        }
        out[i] = false;
        i += 1;
        while i < bytes.len() {
            out[i] = false;
            if bytes[i] == q {
                if bytes.get(i + 1) == Some(&q) {
                    out[i + 1] = false;
                    i += 2;
                    continue;
                }
                i += 1;
                break;
            }
            i += 1;
        }
    }
    out
}

/// The option's value, as `CREATE INDEX .. WITH (precision = ..)`
/// spells it.
impl std::fmt::Display for Precision {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// How far from 1 an f8unit row's norm may be: `f32` rounding of `x /
/// |x|` leaves far less.
const F8_NORM_SLACK: f64 = 1e-3;

/// `build_reloptions`'s wire struct: `repr(C)`, `vl_len_` first, as
/// `rd_options` requires. `calibration_queries`, the one text option,
/// holds the offset of the string `build_reloptions` appends (0 = not
/// set; [`string_option`]).
#[repr(C)]
#[derive(Clone, Copy)]
struct PgCubeletOptionsRaw {
    vl_len_: i32,
    n_lists: i32,
    rescore_multiplier: i32,
    small_n_threshold: i32,
    seed: i32,
    calibration_queries: i32,
    /// [`Precision::tag`], the enum option's value.
    precision: i32,
    target_recall: f64,
}

const DEFAULT_N_LISTS: i32 = 0; // auto
/// `0` = not set: the pool is calibrated at build time, or
/// [`FALLBACK_POOL`] when it is not.
const DEFAULT_RESCORE_MULTIPLIER: i32 = 0;
/// The uncalibrated pool (`rescore_multiplier` 10), kept for the
/// scans calibration does not cover and for indexes it skipped.
pub(crate) const FALLBACK_POOL: u32 = 1_000;
pub(crate) const DEFAULT_TARGET_RECALL: f64 = 0.95;
pub(crate) const MIN_TARGET_RECALL: f64 = 0.5;
pub(crate) const MAX_TARGET_RECALL: f64 = 0.999;
const DEFAULT_SMALL_N_THRESHOLD: i32 = 10_000;
const DEFAULT_SEED: i32 = 0; // auto-derive

/// `n_lists`'s reloption ceiling, shared with
/// `metapage::validate_untrusted_fields` so a metapage claiming more
/// is caught as corrupt.
pub(crate) const MAX_N_LISTS: u32 = 1_000_000;

/// `ceil(4 * sqrt(n_lists))` lists: what iterative scans probe and
/// what an index without a calibration falls back to.
pub(crate) fn fallback_nprobe(n_lists: u32) -> u32 {
    probe_count(4.0, n_lists)
}

fn probe_count(
    coefficient: f64,
    n_lists: u32,
) -> u32 {
    let n = f64::from(n_lists);
    (((coefficient / n.sqrt()) * n).ceil() as u32)
        .clamp(1, n_lists.max(1))
}

static RELOPT_KIND: OnceLock<pg_sys::relopt_kind::Type> =
    OnceLock::new();

/// Registers `pg_cubelet`'s AM reloptions kind and fields — called
/// once from `_PG_init`, as `add_reloption_kind`/`add_*_reloption`
/// require.
pub(crate) fn init() {
    // SAFETY: registration at preload with static or leaked strings,
    // as `add_*_reloption` requires.
    unsafe {
        let kind = pg_sys::add_reloption_kind();

        pg_sys::add_int_reloption(
            kind,
            c"n_lists".as_ptr(),
            c"Number of IVF lists (0 = auto: ceil(sqrt(row count)) \
              at build time)."
                .as_ptr(),
            DEFAULT_N_LISTS,
            0,
            MAX_N_LISTS as i32,
            pg_sys::AccessExclusiveLock as i32,
        );
        pg_sys::add_int_reloption(
            kind,
            c"rescore_multiplier".as_ptr(),
            c"Exact-rescore candidate pool size, as a multiple of \
              the assumed top-k (0 = calibrate it at build time for \
              target_recall)."
                .as_ptr(),
            DEFAULT_RESCORE_MULTIPLIER,
            0,
            1000,
            pg_sys::AccessExclusiveLock as i32,
        );
        pg_sys::add_real_reloption(
            kind,
            c"target_recall".as_ptr(),
            c"recall@10 the build calibrates the default probe count \
              and rescore pool for."
                .as_ptr(),
            DEFAULT_TARGET_RECALL,
            MIN_TARGET_RECALL,
            MAX_TARGET_RECALL,
            pg_sys::AccessExclusiveLock as i32,
        );
        pg_sys::add_int_reloption(
            kind,
            c"small_n_threshold".as_ptr(),
            c"Row-count threshold below which the index bootstraps \
              as an exact flat scan instead of clustering."
                .as_ptr(),
            DEFAULT_SMALL_N_THRESHOLD,
            0,
            100_000_000,
            pg_sys::AccessExclusiveLock as i32,
        );
        pg_sys::add_int_reloption(
            kind,
            c"seed".as_ptr(),
            c"Random seed of the RaBitQ rotation and of k-means (0 = \
              auto-derive at build time)."
                .as_ptr(),
            DEFAULT_SEED,
            0,
            i32::MAX,
            pg_sys::AccessExclusiveLock as i32,
        );
        pg_sys::add_string_reloption(
            kind,
            c"calibration_queries".as_ptr(),
            c"Table of real queries ('schema.table' or \
              'schema.table(column)') the build calibrates the probe \
              count and rescore pool on, instead of table rows; read \
              at the next CREATE INDEX or REINDEX."
                .as_ptr(),
            std::ptr::null(),
            Some(validate_calibration_queries),
            pg_sys::AccessExclusiveLock as i32,
        );

        // `add_enum_reloption` keeps the members, names and detail:
        // leaked, built once at preload.
        let leaked = |text: String| {
            std::ffi::CString::new(text)
                .expect("no NUL in a precision name")
                .into_raw()
                .cast_const()
        };
        let precisions: &'static mut [pg_sys::relopt_enum_elt_def] =
            Precision::ALL
                .map(|p| pg_sys::relopt_enum_elt_def {
                    string_val: leaked(p.to_string()),
                    symbol_val: i32::from(p.tag()),
                })
                .into_iter()
                // The list ends at a null name.
                .chain([pg_sys::relopt_enum_elt_def {
                    string_val: std::ptr::null(),
                    symbol_val: 0,
                }])
                .collect::<Vec<_>>()
                .leak();
        let names: Vec<String> =
            Precision::ALL.map(|p| format!("\"{p}\"")).to_vec();
        let detail =
            leaked(format!("Valid values are {}.", names.join(", ")));
        pg_sys::add_enum_reloption(
            kind,
            c"precision".as_ptr(),
            c"What the build holds each row as: f32 (the column's \
              own), f16 or f8unit (unit vectors only); read at the \
              next CREATE INDEX or REINDEX."
                .as_ptr(),
            precisions.as_mut_ptr(),
            i32::from(Precision::F32.tag()),
            detail,
            pg_sys::AccessExclusiveLock as i32,
        );

        RELOPT_KIND.set(kind).unwrap_or_else(|_| {
            // internal
            error!(
                "pg_cubelet: engine::options::init called more than \
                 once"
            )
        });
    }
}

/// The worker-thread count for one ambuild. `-1` (auto) is resolved
/// here, not stored, so `SHOW` keeps saying auto; `0` (serial) passes
/// through.
pub(crate) fn build_parallelism() -> usize {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    resolve_parallelism(crate::gucs::BUILD_PARALLELISM.get(), cores)
}

/// [`build_parallelism`] for a `configured` setting on `cores`.
fn resolve_parallelism(
    configured: i32,
    cores: usize,
) -> usize {
    if configured < 0 {
        // Half the cores; 0 on one core, serial.
        cores / 2
    } else {
        // An explicit setting is capped at the core count too:
        // oversubscribing the memory-bound loops only adds churn.
        // Output is byte-identical for any thread count
        // (`tests/build_parallelism.rs`).
        (configured as usize).min(cores)
    }
}

/// `calibration_queries`'s check at DDL time (`CREATE INDEX ...
/// WITH`, `ALTER INDEX ... SET`): the shape only, as the table may
/// not exist yet and `SET` takes effect at the next rebuild. Postgres
/// also calls it with the default, `NULL`, when the option is
/// registered.
#[pg_guard]
unsafe extern "C-unwind" fn validate_calibration_queries(
    value: *const std::ffi::c_char
) {
    if value.is_null() {
        return;
    }
    let text =
        // SAFETY: Postgres passes a NUL-terminated option value.
        unsafe { std::ffi::CStr::from_ptr(value) }.to_string_lossy();
    if !text.trim().is_empty()
        && let Err(problem) = crate::calibration_queries::parse(&text)
    {
        problem.error();
    }
}

/// The text option stored `offset` bytes into the options struct at
/// `base` (0 = not set); blank is not set either.
unsafe fn string_option(
    base: *const u8,
    offset: i32,
) -> Option<String> {
    if offset <= 0 {
        return None;
    }
    // SAFETY: the caller's: `base` is a `build_reloptions` struct,
    // whose string options are NUL-terminated at their offsets.
    let text = unsafe {
        std::ffi::CStr::from_ptr(base.add(offset as usize).cast())
    }
    .to_string_lossy()
    .trim()
    .to_string();
    (!text.is_empty()).then_some(text)
}

/// `amoptions`'s body: always a defaults-filled `bytea*`, never
/// `NULL`, like `build_reloptions`.
pub(crate) unsafe fn amoptions(
    reloptions: pg_sys::Datum,
    validate: bool,
) -> *mut pg_sys::bytea {
    const TAB: &[pg_sys::relopt_parse_elt] = &[
        pg_sys::relopt_parse_elt {
            optname: c"n_lists".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_INT,
            offset: std::mem::offset_of!(PgCubeletOptionsRaw, n_lists)
                as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"rescore_multiplier".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_INT,
            offset: std::mem::offset_of!(
                PgCubeletOptionsRaw,
                rescore_multiplier
            ) as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"small_n_threshold".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_INT,
            offset: std::mem::offset_of!(
                PgCubeletOptionsRaw,
                small_n_threshold
            ) as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"seed".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_INT,
            offset: std::mem::offset_of!(PgCubeletOptionsRaw, seed)
                as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"calibration_queries".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_STRING,
            offset: std::mem::offset_of!(
                PgCubeletOptionsRaw,
                calibration_queries
            ) as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"precision".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_ENUM,
            offset: std::mem::offset_of!(
                PgCubeletOptionsRaw,
                precision
            ) as i32,
        },
        pg_sys::relopt_parse_elt {
            optname: c"target_recall".as_ptr(),
            opttype: pg_sys::relopt_type::RELOPT_TYPE_REAL,
            offset: std::mem::offset_of!(
                PgCubeletOptionsRaw,
                target_recall
            ) as i32,
        },
    ];

    let kind = *RELOPT_KIND
        .get()
        .expect("pg_cubelet: engine::options::init not called");
    // SAFETY: what Postgres handed `amoptions`; `TAB` describes
    // `PgCubeletOptionsRaw`.
    unsafe {
        pg_sys::build_reloptions(
            reloptions,
            validate,
            kind,
            size_of::<PgCubeletOptionsRaw>(),
            TAB.as_ptr(),
            TAB.len() as i32,
        )
        .cast::<pg_sys::bytea>()
    }
}

/// `index`'s `precision` reloption alone, for the insert path:
/// [`effective`] copies `calibration_queries` too.
pub(crate) fn precision(index: Index) -> Precision {
    let rel = pg_sys::Relation::from(index);
    // SAFETY: an open relation (`Index`); `rd_options` is null or the
    // struct `amoptions` built.
    let raw = unsafe {
        let ptr = (*rel).rd_options as *const PgCubeletOptionsRaw;
        if ptr.is_null() {
            return Precision::F32;
        }
        std::ptr::read_unaligned(ptr).precision
    };
    // Postgres allows only the members' values.
    Precision::from_tag(raw as u8).unwrap_or_else(|| {
        // internal
        error!("pg_cubelet: unknown precision reloption value {raw}")
    })
}

/// Reads `index`'s parsed reloptions (`rd_options`) into an
/// [`Options`]; defaults if it is null, which the relcache, not this
/// module, guarantees against.
pub(crate) fn effective(index: Index) -> Options {
    let rel = pg_sys::Relation::from(index);
    // SAFETY: an open relation (`Index`); `rd_options` is null or the
    // struct `amoptions` built.
    unsafe {
        let ptr = (*rel).rd_options as *const PgCubeletOptionsRaw;
        if ptr.is_null() {
            return Options {
                n_lists: DEFAULT_N_LISTS as u32,
                rescore_multiplier: DEFAULT_RESCORE_MULTIPLIER as u32,
                small_n_threshold: DEFAULT_SMALL_N_THRESHOLD as u32,
                seed: DEFAULT_SEED as u32,
                target_recall: DEFAULT_TARGET_RECALL,
                calibration_queries: None,
                precision: Precision::F32,
            };
        }
        let raw = std::ptr::read_unaligned(ptr);
        Options {
            n_lists: raw.n_lists as u32,
            rescore_multiplier: raw.rescore_multiplier as u32,
            small_n_threshold: raw.small_n_threshold as u32,
            seed: raw.seed as u32,
            target_recall: raw.target_recall,
            calibration_queries: string_option(
                ptr.cast(),
                raw.calibration_queries,
            ),
            precision: precision(index),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::scan::ASSUMED_TOP_K;

    /// The option is found quoted or not, first, between or last,
    /// with a quoted value, and before a `WHERE` or tablespace;
    /// without one (reset since the build) it is added, to the
    /// options or in a `WITH` of its own. Quoted names and values
    /// that look like the structure are left alone.
    #[test]
    fn with_precision_sets_the_option_alone() {
        let head = "CREATE INDEX i ON public.t USING cubelet (v \
                    public.vector_l2_ops)";
        for (rest, want) in [
            (
                " WITH (\"precision\"=f8unit)",
                " WITH (\"precision\"=f16)",
            ),
            (" WITH (precision=f8unit)", " WITH (precision=f16)"),
            (
                " WITH (seed='5', \"precision\"='F8Unit', \
                 small_n_threshold='10')",
                " WITH (seed='5', \"precision\"=f16, \
                 small_n_threshold='10')",
            ),
            (
                " WITH (seed='5', \"precision\"=f8unit) TABLESPACE x",
                " WITH (seed='5', \"precision\"=f16) TABLESPACE x",
            ),
            (
                " WITH (\"precision\"=f8unit) WHERE (n = ' WITH (')",
                " WITH (\"precision\"=f16) WHERE (n = ' WITH (')",
            ),
            (
                " WITH (seed='5', x_precision=1)",
                " WITH (\"precision\"=f16, seed='5', x_precision=1)",
            ),
            ("", " WITH (\"precision\"=f16)"),
            (
                " TABLESPACE x WHERE (n)",
                " WITH (\"precision\"=f16) TABLESPACE x WHERE (n)",
            ),
            (
                " WITH (calibration_queries='a, precision=b', \
                 \"precision\"=f8unit)",
                " WITH (calibration_queries='a, precision=b', \
                 \"precision\"=f16)",
            ),
            (
                " WITH (calibration_queries='it''s, \
                 \"precision\"=x')",
                " WITH (\"precision\"=f16, \
                 calibration_queries='it''s, \"precision\"=x')",
            ),
        ] {
            assert_eq!(
                with_precision(
                    &format!("{head}{rest}"),
                    Precision::F16
                ),
                Some(format!("{head}{want}")),
                "{rest}"
            );
        }
        // Names that look like the structure.
        for (def, want) in [
            (
                "CREATE INDEX \"i WHERE x\" ON public.t USING \
                 cubelet (v public.vector_l2_ops) WITH \
                 (\"precision\"=f8unit)",
                "CREATE INDEX \"i WHERE x\" ON public.t USING \
                 cubelet (v public.vector_l2_ops) WITH \
                 (\"precision\"=f16)",
            ),
            (
                "CREATE INDEX i ON public.\"t WITH (a\" USING \
                 cubelet (v public.vector_l2_ops)",
                "CREATE INDEX i ON public.\"t WITH (a\" USING \
                 cubelet (v public.vector_l2_ops) WITH \
                 (\"precision\"=f16)",
            ),
            (
                "CREATE INDEX \"a \"\" TABLESPACE b\" ON public.t \
                 USING cubelet (v public.vector_l2_ops)",
                "CREATE INDEX \"a \"\" TABLESPACE b\" ON public.t \
                 USING cubelet (v public.vector_l2_ops) WITH \
                 (\"precision\"=f16)",
            ),
        ] {
            assert_eq!(
                with_precision(def, Precision::F16).as_deref(),
                Some(want),
                "{def}"
            );
        }
        // Two option lists: not a definition this reads.
        assert_eq!(
            with_precision(
                &format!("{head} WITH (a=1) WITH (b=2)"),
                Precision::F16
            ),
            None
        );
    }

    #[test]
    fn fallback_probe_count_is_ceil_4_sqrt_n_lists() {
        for n in 1..=20_000u32 {
            let lists = 4.0 / f64::from(n).sqrt() * f64::from(n);
            let expected = (lists.ceil() as u32).clamp(1, n);
            assert_eq!(fallback_nprobe(n), expected, "n_lists {n}");
        }
        assert_eq!(fallback_nprobe(100), 40);
        assert_eq!(fallback_nprobe(1000), 127);
    }

    /// Auto is half the cores, uncapped (0, serial, on one core); a
    /// setting is capped at the core count.
    #[test]
    fn parallelism_resolves_auto_to_half_the_cores() {
        for (configured, cores, want) in [
            (-1, 1, 0),
            (-1, 8, 4),
            (-1, 64, 32),
            (-1, 96, 48),
            (0, 64, 0),
            (12, 64, 12),
            (128, 64, 64),
        ] {
            assert_eq!(
                resolve_parallelism(configured, cores),
                want,
                "{configured} on {cores} cores"
            );
        }
    }

    #[test]
    fn the_fallback_pool_is_ten_times_the_assumed_top_k() {
        assert_eq!(FALLBACK_POOL as usize, 10 * ASSUMED_TOP_K);
    }

    #[test]
    fn the_pool_is_calibrated_unless_the_reloption_is_set() {
        assert_eq!(DEFAULT_RESCORE_MULTIPLIER, 0);
    }

    /// Every precision's tag reads back as it; 0 (from before the
    /// option, see `metapage::precision_of`) and any other byte are
    /// none.
    #[test]
    fn precision_tags_round_trip() {
        for p in Precision::ALL {
            assert_eq!(Precision::from_tag(p.tag()), Some(p));
        }
        assert_eq!(Precision::from_tag(0), None);
        assert_eq!(Precision::from_tag(0x64), None);
    }

    #[test]
    fn the_target_recall_range_holds_its_default() {
        assert_eq!(
            (
                MIN_TARGET_RECALL,
                DEFAULT_TARGET_RECALL,
                MAX_TARGET_RECALL
            ),
            (0.5, 0.95, 0.999)
        );
    }
}
