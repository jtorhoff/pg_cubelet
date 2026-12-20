//! The build's phase log: wall time and `RssAnon` per phase, at
//! `DEBUG1` once the build is done.

use std::cell::Cell;

use pgrx::prelude::*;

/// Wall time and `RssAnon` per build phase, logged at `DEBUG1` once
/// the build is done: at the phase's end and its peak, from samples
/// the phase takes as it goes ([`Phases::sample`]). `sample` includes
/// drawing the `calibration_queries` sample.
pub(super) struct Phases {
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
    pub(super) fn start() -> Self {
        Self {
            last: std::time::Instant::now(),
            peak: Cell::new(None),
            done: Vec::new(),
        }
    }

    /// Folds the current `RssAnon` into this phase's peak.
    pub(super) fn sample(&self) {
        if let Some(bytes) = rss_anon_bytes() {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            self.peak.set(Some(peak));
        }
    }

    pub(super) fn end(
        &mut self,
        name: &'static str,
    ) {
        let now = std::time::Instant::now();
        let seconds = now.duration_since(self.last).as_secs_f64();
        let rss = rss_anon_bytes().map(|bytes| {
            let peak =
                self.peak.get().map_or(bytes, |p| p.max(bytes));
            (bytes, peak)
        });
        self.done.push(PhaseTime { name, seconds, rss });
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

    #[test]
    fn a_phase_line_splits_into_its_phases_with_rss_present() {
        let phases = Phases {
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
