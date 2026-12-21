//! The SIMD paths this backend runs, and the log line for any whose
//! startup self-check against the scalar path failed.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use super::{
    distance,
    features::Feature,
    kernel::{self, Kernel},
};
use crate::vector::{E3M4, FP16};

/// Whether asking a path what it rejected may run its check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Check {
    /// Run it if it has not run (doctor).
    Run,
    /// Only a check this process ran: the log must not make a
    /// backend that never converts run a conversion's check.
    IfRun,
}

/// One SIMD path the library picks at runtime: what it serves, and
/// how to ask it.
pub(crate) struct SimdPath {
    pub(crate) what: &'static str,
    /// Whether this build has SIMD code for it on this CPU family.
    pub(crate) built: bool,
    /// The SIMD path it runs, `None` for the scalar code.
    pub(crate) runs: fn() -> Option<&'static str>,
    /// Its SIMD paths that disagreed with the scalar one on their
    /// check, and are not used; `None` for a check [`Check::IfRun`]
    /// finds not yet run.
    pub(crate) rejected: fn(Check) -> Option<Vec<&'static str>>,
    /// The x86_64 features its narrowest SIMD path needs.
    pub(crate) needs: fn() -> &'static [Feature],
}

/// Every SIMD path, in the order doctor lists them: the scan
/// kernel, the exact distances, k-means' assignment tile, the FP16
/// conversion (`halfvec` rows) and the E3M4 one (a build's k-means
/// sample).
pub(crate) const PATHS: [SimdPath; 5] = [
    SimdPath {
        what: "scan",
        built: kernel::SCAN_CPU_BUILT,
        runs: || {
            let isa = kernel::detect();
            (isa != kernel::Isa::Scalar).then(|| isa.name())
        },
        rejected: |_| {
            Some(
                kernel::rejected().iter().map(|i| i.name()).collect(),
            )
        },
        needs: || kernel::cpu_needs(kernel::Isa::Avx2),
    },
    SimdPath {
        what: "distance",
        built: distance::DISTANCE_CPU_BUILT,
        runs: || {
            let best = distance::Kernel::best();
            (best != distance::Kernel::Scalar).then(|| best.name())
        },
        rejected: |_| {
            Some(
                distance::Kernel::rejected()
                    .iter()
                    .map(|k| k.name())
                    .collect(),
            )
        },
        needs: distance_needs,
    },
    SimdPath {
        what: "k-means",
        built: distance::TILE_CPU_BUILT,
        runs: distance::dot_tile_path,
        rejected: |_| Some(Vec::new()),
        needs: || distance::TILE_CPU_NEEDS,
    },
    SimdPath {
        what: "f16 conversion",
        built: crate::vector::FP16_CPU_BUILT,
        runs: FP16::cpu_path,
        rejected: |check| match check {
            Check::Run => {
                Some(FP16::cpu_rejected().into_iter().collect())
            }
            Check::IfRun => {
                FP16::cpu_checked().map(|r| r.into_iter().collect())
            }
        },
        needs: || crate::vector::FP16_CPU_NEEDS,
    },
    SimdPath {
        what: "E3M4 conversion",
        built: crate::vector::FP8_CPU_BUILT,
        runs: E3M4::cpu_path,
        rejected: |check| match check {
            Check::Run => {
                Some(E3M4::cpu_rejected().into_iter().collect())
            }
            Check::IfRun => {
                E3M4::cpu_checked().map(|r| r.into_iter().collect())
            }
        },
        needs: || crate::vector::FP8_CPU_NEEDS,
    },
];

/// Distance's narrowest SIMD path's features. NEON, aarch64's
/// baseline, needs nothing.
fn distance_needs() -> &'static [Feature] {
    #[cfg(target_arch = "x86_64")]
    let needs = distance::Kernel::Avx2.cpu_needs();
    #[cfg(not(target_arch = "x86_64"))]
    let needs: &[Feature] = &[];

    needs
}

/// The popcount kernel of this backend. It also logs the rejected
/// paths ([`report_rejected_paths`]), so main thread only.
pub(crate) fn kernel_for_scan() -> Kernel {
    report_rejected_paths();

    Kernel::detect()
}

/// Logs once per backend any SIMD path that failed its check
/// against the scalar one (none on healthy hardware). Index scans,
/// IVF builds (calibration) and inserts call it, and builds and
/// inserts again once done. The f16 and E3M4 conversions check
/// themselves when first used and are not checked here
/// ([`Check::IfRun`]): most backends never convert, and one that
/// did is reported by the next call.
/// Main thread only (`pgrx::log!`).
pub(crate) fn report_rejected_paths() {
    static REPORTED: [AtomicBool; PATHS.len()] =
        [const { AtomicBool::new(false) }; PATHS.len()];
    let mut rejected = Vec::new();
    for (path, reported) in PATHS.iter().zip(&REPORTED) {
        if let Some(names) =
            to_report(reported, || (path.rejected)(Check::IfRun))
        {
            rejected
                .extend(names.into_iter().map(|n| (path.what, n)));
        }
    }

    for line in rejection_lines(&rejected) {
        pgrx::log!("{line}");
    }
}

/// A path's rejections to log, once: `checked` gives `None` until
/// its check has run, then the paths it rejected. `reported` is set
/// by the first answer, so `checked` is not asked again (plain
/// loads on the insert path once all are reported). The check runs
/// before the flag is taken: one that panics leaves it for the next
/// call.
fn to_report(
    reported: &AtomicBool,
    checked: impl FnOnce() -> Option<Vec<&'static str>>,
) -> Option<Vec<&'static str>> {
    if reported.load(Ordering::Relaxed) {
        return None;
    }
    let rejected = checked()?;
    if reported.swap(true, Ordering::Relaxed) {
        return None;
    }

    Some(rejected)
}

/// The log line of each rejected `(what, name)` path.
fn rejection_lines(rejected: &[(&str, &str)]) -> Vec<String> {
    rejected
        .iter()
        .map(|(what, name)| {
            format!(
                "pg_cubelet: the {name} {what} path disagrees with \
                 the scalar one and is not used"
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A path is reported once its check has run, once: not
    /// before, not again, and asked no more once answered.
    #[test]
    fn a_path_is_reported_once_checked_and_once() {
        let reported = AtomicBool::new(false);
        let asked = &std::cell::Cell::new(0);
        let checked = |answer| {
            move || {
                asked.set(asked.get() + 1);
                answer
            }
        };
        assert_eq!(to_report(&reported, checked(None)), None);
        let rejected = Some(vec!["F16C"]);
        assert_eq!(
            to_report(&reported, checked(rejected.clone())),
            Some(vec!["F16C"])
        );
        assert_eq!(to_report(&reported, checked(rejected)), None);
        assert_eq!(asked.get(), 2);
        let passed = AtomicBool::new(false);
        assert_eq!(
            to_report(&passed, checked(Some(Vec::new()))),
            Some(Vec::new())
        );
        assert!(passed.load(Ordering::Relaxed));
    }

    /// One line a rejected path, naming it and what it serves; none
    /// on healthy hardware.
    #[test]
    fn rejected_paths_log_a_line_each() {
        assert!(rejection_lines(&[]).is_empty());
        assert_eq!(
            rejection_lines(&[
                ("scan", "AVX-512"),
                ("f16 conversion", "F16C"),
            ]),
            [
                "pg_cubelet: the AVX-512 scan path disagrees with \
                 the scalar one and is not used",
                "pg_cubelet: the F16C f16 conversion path disagrees \
                 with the scalar one and is not used",
            ]
        );
    }
}
