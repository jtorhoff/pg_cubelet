//! The native vector engine: ambuild / amgettuple / small-N exact
//! bootstrap. Everything under this module runs entirely inside the
//! index relation's own pages; `am` is the access-method shell
//! that calls into it.
//!
//! Module map:
//! - [`metapage`]: block 0's on-disk format + version-gated
//!   read/write.
//! - [`options`]: `WITH (...)` reloptions.
//! - [`metric`]: exact distance math.
//! - [`features`]: the x86_64 CPU features the SIMD paths check.
//! - [`distance`]: the SIMD f32 kernels (L2, dot, cosine) `metric`
//!   calls.
//! - [`rng`]: the deterministic generator behind the rotation, the
//!   query rounding and k-means.
//! - [`kmeans`]: sample-based IVF training.
//! - [`bounds`]: k-means' assignment without the comparisons that
//!   cannot change it.
//! - [`groups`]: the assign pass over many lists, by groups of
//!   their centroids.
//! - [`rows`]: the k-means sample, held as the column's type or
//!   as E3M4 bytes.
//! - [`source`]: the build's passes over the table: the blocks and
//!   rows counted, the rows held, the samples drawn.
//! - [`sorter`]: the build's external sorts (`tuplesort`), of its
//!   records and filter values, and of the k-means sample past
//!   its first batch.
//! - [`buffer`]: safe page access — pinned, locked pages released on
//!   drop, and GenericXLog records.
//! - [`cache`]: the backend's refcounted cache of each index's
//!   metapage, centroid directory and rotation.
//! - [`shared`]: the memory of large centroid directories, one copy
//!   for every session.
//! - [`heap`]: safe access to the indexed table's rows — fetches by
//!   TID for the rescore and the build's scan.
//! - [`chain`]: the walks along a list's page chain and the
//!   centroid directory's, with their cancel and cycle guards.
//! - [`pages`]: shared on-disk layout math for the centroid-directory
//!   and list pages (used by `build`, `scan`, and `vacuum`).
//! - [`stats`]: the per-index filter-value sketch feeding the
//!   two-mode filtered scan's cardinality estimate.
//! - [`filter`]: the filter column's kinds and stored values.
//! - [`build`]: `ambuild`'s body, a module per phase.
//! - [`vacuum`]: `ambulkdelete`'s sweep of dead TIDs.
//! - [`rebuild`]: the SQL that rebuilds an index, for HINTs.
//! - [`calibration_queries`]: the `calibration_queries` reloption:
//!   its table spec parsed, and the query rows drawn from it.
//! - [`calibrate`]: the build-time sample that picks the default
//!   probe count and rescore pool for a recall target.
//! - [`recalibrate`]: the probe count measured anew, without a
//!   rebuild.
//! - [`blockscan`]: the block scan of a list page and the error-bound
//!   early stop of the rescore (pure functions: no Postgres).
//! - [`scan`]: `amgettuple`'s body (mode-H IVF probe scored by RaBitQ
//!   codes and mode-L filter-first exact scan).
//! - [`insert`]: `aminsert`'s body (nearest-centroid append, a flat
//!   index's growth warning, stats-staleness counter).
//! - [`split`]: `amvacuumcleanup`'s list splits and the reuse of
//!   the pages they retire.
//! - [`regroup`]: the lists' groups made anew after the splits.
//! - [`shadow`]: how much more a scan reads than after a rebuild,
//!   by a small sample clustered as a build would.
//! - [`cost`]: `amcostestimate` math.
//! - [`cpu_paths`]: the backend's popcount kernel, and the log line
//!   for a SIMD path that failed its self-check.
//! - [`scorer`]: a query's RaBitQ estimator state, for the scan and
//!   the build's calibration.
//! - [`rotation`] / [`rabitq`] / [`kernel`]: the RaBitQ quantiser —
//!   random orthonormal rotation, `D`-bit codes with an unbiased
//!   distance estimator and error bound, and the block-table
//!   (FastScan-style) and popcount kernels that evaluate it.

pub(crate) mod blockscan;
pub(crate) mod bounds;
pub(crate) mod buffer;
pub(crate) mod build;
pub(crate) mod cache;
pub(crate) mod calibrate;
pub(crate) mod calibration_queries;
pub(crate) mod chain;
pub(crate) mod cost;
pub(crate) mod cpu_paths;
pub(crate) mod distance;
pub(crate) mod features;
pub(crate) mod filter;
pub(crate) mod groups;
pub(crate) mod heap;
pub(crate) mod insert;
pub(crate) mod kernel;
pub(crate) mod kmeans;
pub(crate) mod metapage;
pub(crate) mod metric;
pub(crate) mod options;
pub(crate) mod pages;
pub(crate) mod rabitq;
pub(crate) mod rebuild;
pub(crate) mod recalibrate;
pub(crate) mod regroup;
pub(crate) mod rng;
pub(crate) mod rotation;
pub(crate) mod rows;
pub(crate) mod scan;
pub(crate) mod scorer;
pub(crate) mod sorter;
pub(crate) mod source;
pub(crate) mod shadow;
pub(crate) mod shared;
pub(crate) mod split;
pub(crate) mod stats;
#[cfg(any(test, feature = "pg_test"))]
pub(crate) mod testkit;
pub(crate) mod vacuum;
