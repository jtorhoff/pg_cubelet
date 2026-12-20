//! The SIMD paths this backend runs, and the log line for any whose
//! startup self-check against the scalar path failed.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use super::kernel::{self, Kernel};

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
/// themselves when first used and are not checked here: most
/// backends never convert, and one that did is reported by the next
/// call.
/// Main thread only (`pgrx::log!`).
pub(crate) fn report_rejected_paths() {
    static KERNELS: AtomicBool = AtomicBool::new(false);
    static F16: AtomicBool = AtomicBool::new(false);
    static E3M4: AtomicBool = AtomicBool::new(false);
    let mut rejected = Vec::new();
    // Plain loads on the insert path once all are reported.
    if !KERNELS.load(Ordering::Relaxed) {
        // Run the checks before taking the flag: one that panics
        // leaves it for the next call.
        let scan =
            kernel::rejected().iter().map(|i| ("scan", i.name()));
        let distance = super::distance::Kernel::rejected()
            .iter()
            .map(|k| ("distance", k.name()));
        let found: Vec<_> = scan.chain(distance).collect();
        if !KERNELS.swap(true, Ordering::Relaxed) {
            rejected.extend(found);
        }
    }
    if let Some(name) =
        conversion_to_report(&F16, crate::vector::FP16::cpu_checked)
    {
        rejected.push(("f16 conversion", name));
    }
    if let Some(name) =
        conversion_to_report(&E3M4, crate::vector::E3M4::cpu_checked)
    {
        rejected.push(("E3M4 conversion", name));
    }

    for line in rejection_lines(&rejected) {
        pgrx::log!("{line}");
    }
}

/// A conversion's rejected path to log, once: `checked` gives
/// `None` until its check has run, then the path it rejected, if
/// any. `reported` is set by the first answer, so `checked` is not
/// asked again.
fn conversion_to_report(
    reported: &AtomicBool,
    checked: impl FnOnce() -> Option<Option<&'static str>>,
) -> Option<&'static str> {
    if reported.load(Ordering::Relaxed) {
        return None;
    }
    let rejected = checked()?;
    if reported.swap(true, Ordering::Relaxed) {
        return None;
    }

    rejected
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

    /// A conversion is reported once its check has run, once: not
    /// before, not again, and asked no more once answered.
    #[test]
    fn a_conversion_is_reported_once_checked_and_once() {
        let reported = AtomicBool::new(false);
        let asked = &std::cell::Cell::new(0);
        let checked = |answer| {
            move || {
                asked.set(asked.get() + 1);
                answer
            }
        };
        assert_eq!(
            conversion_to_report(&reported, checked(None)),
            None
        );
        let rejected = Some(Some("F16C"));
        assert_eq!(
            conversion_to_report(&reported, checked(rejected)),
            Some("F16C")
        );
        assert_eq!(
            conversion_to_report(&reported, checked(rejected)),
            None
        );
        assert_eq!(asked.get(), 2);
        let passed = AtomicBool::new(false);
        assert_eq!(
            conversion_to_report(&passed, checked(Some(None))),
            None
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
