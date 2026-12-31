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
    /// (`super::calibration_queries`); `None` when not set.
    pub(crate) calibration_queries: Option<String>,
}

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
    target_recall: f64,
}

const DEFAULT_N_LISTS: i32 = 0; // auto
/// `0` = not set: the pool is calibrated at build time, or
/// [`FALLBACK_POOL`] when it is not.
const DEFAULT_RESCORE_MULTIPLIER: i32 = 0;
/// The largest `rescore_multiplier` a build stores; the metapage's
/// reader refuses a larger one, which could overflow the pool.
pub(crate) const MAX_RESCORE_MULTIPLIER: u32 = 1_000;
/// The uncalibrated pool (`rescore_multiplier` 10), kept for the
/// scans calibration does not cover and for indexes it skipped.
pub(crate) const FALLBACK_POOL: u32 = 1_000;
/// The scan can't learn the query's `LIMIT` (no `IndexAmRoutine`
/// hook), so the pool is `rescore_multiplier * ASSUMED_TOP_K`, the
/// largest `LIMIT` tuned for full pool resolution. A `LIMIT` up to
/// the pool is filled in exact order among the rows rescored (under
/// `auto`'s first batch the early stop certifies only the top `k =
/// max(10, pool / 10)`). Past the pool, `off` under-returns rather
/// than misordering; `auto` goes on.
pub(crate) const ASSUMED_TOP_K: usize = 100;
pub(crate) const DEFAULT_TARGET_RECALL: f64 = 0.95;
pub(crate) const MIN_TARGET_RECALL: f64 = 0.5;
pub(crate) const MAX_TARGET_RECALL: f64 = 0.999;
/// From about here the lists answer faster than a scan of every
/// row (768-d: the scan ahead at 300 rows, the lists at 1,000).
const DEFAULT_SMALL_N_THRESHOLD: i32 = 1_000;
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
            MAX_RESCORE_MULTIPLIER as i32,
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
              by every build, recalibration and overread test."
                .as_ptr(),
            std::ptr::null(),
            Some(validate_calibration_queries),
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
/// not exist yet: the next build, recalibration or overread test
/// reads it. Postgres also calls it with the default, `NULL`, when
/// the option is registered.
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
        && let Err(error) = super::calibration_queries::parse(&text)
    {
        error.raise();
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
