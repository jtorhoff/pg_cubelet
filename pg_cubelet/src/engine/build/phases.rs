//! The build's phases: their progress, in
//! `pg_stat_progress_create_index` while the build runs, and their
//! log, wall time and `RssAnon` per phase, at `DEBUG1` once it is
//! done.

#![forbid(unsafe_code)]

use std::{cell::Cell, ffi::CStr};

use pgrx::prelude::*;

use super::hooks::test_log_progress;

/// A build's phases, in the order it runs them.
#[derive(Clone, Copy, Debug)]
pub(super) enum Phase {
    Count,
    Sample,
    Kmeans,
    Scan,
    Write,
    Calibrate,
}

/// What Postgres sets before it calls the build.
const INITIALIZE: i64 =
    pg_sys::PROGRESS_CREATEIDX_SUBPHASE_INITIALIZE as i64;
/// The first phase's number in the progress report; the others
/// follow.
const FIRST_SUBPHASE: i64 = INITIALIZE + 1;

impl Phase {
    const ALL: [Phase; 6] = [
        Phase::Count,
        Phase::Sample,
        Phase::Kmeans,
        Phase::Scan,
        Phase::Write,
        Phase::Calibrate,
    ];

    /// Its name in the log.
    fn name(self) -> &'static str {
        match self {
            Phase::Count => "count",
            Phase::Sample => "sample",
            Phase::Kmeans => "kmeans",
            Phase::Scan => "scan",
            Phase::Write => "write",
            Phase::Calibrate => "calibrate",
        }
    }

    /// Its name in `pg_stat_progress_create_index`.
    fn label(self) -> &'static CStr {
        match self {
            Phase::Count => c"counting rows",
            Phase::Sample => c"sampling rows",
            Phase::Kmeans => c"training k-means",
            Phase::Scan => c"assigning and encoding rows",
            Phase::Write => c"writing index pages",
            Phase::Calibrate => c"calibrating defaults",
        }
    }

    fn subphase(self) -> i64 {
        FIRST_SUBPHASE + self as i64
    }
}

/// The name of `subphase` for `ambuildphasename`; `None` for a
/// number no build reports.
pub(crate) fn subphase_name(subphase: i64) -> Option<&'static CStr> {
    if subphase == INITIALIZE {
        // As btree's and GIN's.
        return Some(c"initializing");
    }

    Phase::ALL
        .into_iter()
        .find(|phase| phase.subphase() == subphase)
        .map(Phase::label)
}

/// Reports `done` of `total` table blocks read, for a scan Postgres
/// does not report itself.
pub(super) fn report_blocks(
    done: usize,
    total: usize,
) {
    crate::pg::update_progress([
        (pg_sys::PROGRESS_SCAN_BLOCKS_TOTAL, total as i64),
        (pg_sys::PROGRESS_SCAN_BLOCKS_DONE, done as i64),
    ]);
    test_log_progress();
}

/// The phase a build is in, reported as it goes, and wall time and
/// `RssAnon` of each it ended, logged at `DEBUG1` once the build is
/// done: at the phase's end and its peak, from samples the phase
/// takes as it goes ([`Phases::sample`]). `sample` includes drawing
/// the `calibration_queries` sample.
pub(super) struct Phases {
    current: Phase,
    /// The rows `current` is to go through, 0 if it has no count.
    total: u64,
    last: std::time::Instant,
    peak: Cell<Option<u64>>,
    done: Vec<PhaseTime>,
}

/// One finished phase; `rss` is `RssAnon` at its end and its peak.
struct PhaseTime {
    name: &'static str,
    seconds: f64,
    rss: Option<(u64, u64)>,
}

/// Rows between two [`Phases::sample`]s in the heap scan.
pub(super) const SCAN_SAMPLE_ROWS: usize = 4096;

impl Phases {
    /// Starts the build in its first phase. How many rows that goes
    /// through is what it finds out: it reports its blocks only.
    pub(super) fn start() -> Self {
        let mut phases = Self {
            current: Phase::Count,
            total: 0,
            last: std::time::Instant::now(),
            peak: Cell::new(None),
            done: Vec::new(),
        };
        phases.begin(Phase::Count, 0);

        phases
    }

    /// Reports `phase` as begun, with `total` rows to go through (0:
    /// no count), and none of them nor any block done.
    pub(super) fn begin(
        &mut self,
        phase: Phase,
        total: u64,
    ) {
        self.current = phase;
        self.total = total;
        crate::pg::update_progress([
            (pg_sys::PROGRESS_CREATEIDX_SUBPHASE, phase.subphase()),
            (pg_sys::PROGRESS_CREATEIDX_TUPLES_TOTAL, total as i64),
            (pg_sys::PROGRESS_CREATEIDX_TUPLES_DONE, 0),
            (pg_sys::PROGRESS_SCAN_BLOCKS_TOTAL, 0),
            (pg_sys::PROGRESS_SCAN_BLOCKS_DONE, 0),
        ]);
        test_log_progress();
    }

    /// Reports `done` of the phase's rows as gone through. Its total
    /// can be an estimate, or of an earlier read of the table, so it
    /// grows with `done` past it.
    pub(super) fn report_rows(
        &self,
        done: u64,
    ) {
        let total = self.total.max(done);
        crate::pg::update_progress([
            (pg_sys::PROGRESS_CREATEIDX_TUPLES_TOTAL, total as i64),
            (pg_sys::PROGRESS_CREATEIDX_TUPLES_DONE, done as i64),
        ]);
        test_log_progress();
    }

    /// Folds the current `RssAnon` into this phase's peak.
    pub(super) fn sample(&self) {
        if let Some(bytes) = rss_anon_bytes() {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            self.peak.set(Some(peak));
        }
    }

    /// Ends the current phase for the log. The progress report shows
    /// it until the next begins.
    pub(super) fn end(&mut self) {
        test_log_progress();
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        let rss = rss_anon_bytes().map(|bytes| {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            (bytes, peak)
        });
        self.done.push(PhaseTime {
            name: self.current.name(),
            seconds,
            rss,
        });
        self.peak.set(None);
        self.last = now;
    }

    pub(super) fn report(&self) {
        debug1!("pg_cubelet: build phases: {}", self.line());
    }

    /// `<name> <seconds> s` per phase, `RssAnon` in parentheses,
    /// phases separated by `", "`.
    fn line(&self) -> String {
        let mut line = String::new();
        for (i, phase) in self.done.iter().enumerate() {
            if i > 0 {
                line.push_str(", ");
            }
            let PhaseTime { name, seconds, rss } = phase;
            line.push_str(&format!("{name} {seconds:.2} s"));
            if let Some((bytes, peak)) = rss {
                let label = if i == 0 {
                    "RssAnon "
                } else {
                    ""
                };
                line.push_str(&format!(
                    // No ", " inside: it separates phases.
                    " ({label}{:.2} GB; peak {:.2} GB)",
                    *bytes as f64 / 1e9,
                    *peak as f64 / 1e9
                ));
            }
        }

        line
    }
}

/// The backend's private resident memory, which, unlike `ps` RSS,
/// leaves out `shared_buffers`.
#[cfg(target_os = "linux")]
fn rss_anon_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;

    status_kb(&status, "RssAnon:")
}

#[cfg(not(target_os = "linux"))]
fn rss_anon_bytes() -> Option<u64> {
    None
}

/// The `<field> <n> kB` line of a `/proc` status file, in bytes.
#[cfg(any(target_os = "linux", test))]
fn status_kb(
    text: &str,
    field: &str,
) -> Option<u64> {
    let kb = text
        .lines()
        .find_map(|l| l.strip_prefix(field))?
        .trim()
        .strip_suffix("kB")?
        .trim()
        .parse::<u64>()
        .ok()?;

    Some(kb * 1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every phase's number has its name, 1 Postgres's own, and no
    /// other number has one.
    #[test]
    fn each_subphase_a_build_reports_has_a_name() {
        for (i, phase) in Phase::ALL.into_iter().enumerate() {
            assert_eq!(phase.subphase(), i as i64 + 2, "{phase:?}");
            assert_eq!(
                subphase_name(phase.subphase()),
                Some(phase.label())
            );
        }
        assert_eq!(subphase_name(1), Some(c"initializing"));
        let past = 2 + Phase::ALL.len() as i64;
        for none in [i64::MIN, 0, past, i64::MAX] {
            assert_eq!(subphase_name(none), None, "{none}");
        }
    }

    #[test]
    fn a_phase_line_splits_into_its_phases_with_rss_present() {
        let phases = Phases {
            current: Phase::Write,
            total: 0,
            last: std::time::Instant::now(),
            peak: Cell::new(None),
            done: ["scan", "kmeans", "write"]
                .into_iter()
                .map(|name| PhaseTime {
                    name,
                    seconds: 1.5,
                    rss: Some((1_000_000_000, 2_000_000_000)),
                })
                .collect(),
        };
        let line = phases.line();
        let names: Vec<&str> = line
            .split(", ")
            .map(|part| part.split(' ').next().unwrap())
            .collect();
        assert_eq!(names, ["scan", "kmeans", "write"], "{line}");
        assert!(
            line.starts_with(
                "scan 1.50 s (RssAnon 1.00 GB; peak 2.00"
            ),
            "{line}"
        );
    }

    #[test]
    fn reads_a_status_field_in_bytes() {
        let status = concat!(
            "RssAnon:       131072 kB\n",
            "RssFile:         1000 kB\n",
        );
        assert_eq!(
            status_kb(status, "RssAnon:"),
            Some(131_072 * 1024)
        );
        assert_eq!(status_kb("RssFile: 1 kB\n", "RssAnon:"), None);
    }
}
