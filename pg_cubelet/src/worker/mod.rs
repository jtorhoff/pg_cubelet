//! The background worker: a static launcher (registered in `_PG_init`
//! when preloaded) that spawns one dynamic worker per eligible
//! database, and that per-database worker.
//!
//! Launcher: connects to no database, as Postgres's launcher of
//! logical replication does, so that none has to exist and none is
//! kept from being dropped. It has no SPI for that. It discovers
//! target databases every [`naptime`] and spawns a worker
//! ([`WorkerHandle`]) for each that has none tracked, is
//! outside its [`RespawnCooldown`] and whose worker lock
//! ([`worker_lock_held_for`]) is free. The lock is the authoritative
//! single-worker guard; the handle map only saves spawn attempts.
//! Postgres starts it again if it is terminated.
//! A database whose backend asked for a round (`wake`) does not
//! wait: the tick, which the request starts, ends its worker's nap
//! or spawns one inside the cooldown, once per nap ([`ServedAsks`]).
//! A database that no worker slot is free for is tried again every
//! tick, and the log says so if that lasts ([`SlotWaits`]).
//!
//! Per-database worker: takes the database's singleton lock
//! (exits if held), checks `pg_cubelet` is installed, then loops
//! rounds ([`round`]), with a commit per index checked and a
//! `naptime` wait. It exits when `cubelet.worker_enabled` goes off,
//! the extension is dropped, or after [`IDLE_EXIT_ROUNDS`] idle
//! rounds (freeing its `max_worker_processes` slot; the launcher
//! respawns one on demand). A SIGTERM ends a round at its next
//! interrupt check ([`interruptible_round`]).
//!
//! Version guard ([`VersionGuard`]): while the installed version
//! differs from the compiled one (a preloaded library keeps its code
//! after `ALTER EXTENSION UPDATE`), rounds run nothing: old code must
//! not run against a catalog it does not know. With no version
//! installed the worker exits.

mod handle;
pub(crate) mod top_level;
pub(crate) mod wake;

use std::{
    collections::{HashMap, HashSet},
    ops::ControlFlow,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use pgrx::{
    bgworkers::{
        BackgroundWorker, BackgroundWorkerBuilder, SignalWakeFlags,
    },
    prelude::*,
    spi::Spi,
};

pub(crate) use self::{
    handle::WorkerHandle,
    wake::{Trouble, drops_paused, pause_drops, trouble},
};
#[cfg(feature = "pg_test")]
pub(crate) use self::wake::test_end_pauses;
use crate::{
    catalog,
    errors::Notice,
    gucs::{WORKER_DATABASES, WORKER_ENABLED, WORKER_NAPTIME_MS},
    maintain::{self, Checked, begin_round},
};

/// The key of the per-database worker's lock, one that SQL cannot
/// take ([`crate::pg::try_private_lock`]): any role may take any
/// advisory lock, and would stop a database's maintenance.
pub(crate) const WORKER_LOCK_MAGIC: i32 = 0x4342574B; // b"CBWK"

/// The key of the launcher's lock, as private: held while maintenance
/// will run ([`launcher_lock_held`]).
pub(crate) const LAUNCHER_LOCK_MAGIC: i32 = 0x4342_4C43; // b"CBLC"

/// Whether a worker holds the lock of database `dbid`: the launcher's
/// probe before a spawn. Workers idle-exit, so `cubelet.doctor()`
/// reads [`launcher_lock_held`] for liveness instead.
pub(crate) fn worker_lock_held_for(dbid: pg_sys::Oid) -> bool {
    crate::pg::private_lock_held(dbid, WORKER_LOCK_MAGIC)
}

/// Whether the launcher holds its lock: what `cubelet.doctor()`
/// reports as "maintenance will run".
pub(crate) fn launcher_lock_held() -> bool {
    // The launcher is in no database.
    crate::pg::private_lock_held(
        pg_sys::InvalidOid,
        LAUNCHER_LOCK_MAGIC,
    )
}

/// `cubelet.worker_naptime_ms`: the launcher's tick and the workers'
/// sleep between rounds.
pub(crate) fn naptime() -> Duration {
    Duration::from_millis(WORKER_NAPTIME_MS.get() as u64)
}

/// Current `cubelet.worker_enabled` GUC value.
pub(crate) fn worker_enabled() -> bool {
    WORKER_ENABLED.get()
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: `cubelet.databases` as this backend reads it, which
    /// only a reload sets for real.
    pub(crate) static TEST_DATABASES:
        std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

fn databases_csv() -> String {
    #[cfg(feature = "pg_test")]
    if let Some(csv) = TEST_DATABASES.with_borrow(Clone::clone) {
        return csv;
    }

    WORKER_DATABASES
        .get()
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `cubelet.databases` as trimmed, non-empty names.
pub(crate) fn parse_databases_list(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Why a database that a set `cubelet.databases` does not name is
/// not named: what to do about it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LeftOut {
    /// It can be: the list with it added.
    Add(String),
    /// The list cannot hold its name, which has a comma or an outer
    /// blank, or is not UTF-8.
    Unlistable,
}

/// Whether `cubelet.databases` keeps the worker from `database`, a
/// name as `to_string_lossy` gives it.
pub(crate) fn left_out(database: &str) -> Option<LeftOut> {
    left_out_of(&databases_csv(), database)
}

fn left_out_of(
    csv: &str,
    database: &str,
) -> Option<LeftOut> {
    // The launcher matches no name that is not UTF-8.
    let is_utf8 = !database.contains(char::REPLACEMENT_CHARACTER);
    let is_named = |csv: &str| {
        is_utf8
            && parse_databases_list(csv).iter().any(|n| n == database)
    };
    if parse_databases_list(csv).is_empty() || is_named(csv) {
        return None;
    }
    let added = format!("{csv},{database}");

    Some(if is_named(&added) {
        LeftOut::Add(added)
    } else {
        LeftOut::Unlistable
    })
}

/// Whether `_PG_init` registers the launcher: only while preloading
/// (custom background workers can only be registered then), and not
/// under pg_upgrade (`-b`), which has read the old cluster's next
/// transaction id before it starts the server: a round's writes
/// would take ids the new cluster gives out again. The flags are
/// parameters so a plain `#[test]` covers the cases the `#[pg_test]`
/// cluster cannot.
pub(crate) fn should_register_launcher(
    preloading: bool,
    binary_upgrade: bool,
) -> bool {
    preloading && !binary_upgrade
}

/// Rounds of `naptime` that a scan finding no database is trusted,
/// and that [`RespawnCooldown`] waits after a worker exits.
const NEGATIVE_SCAN_TTL_ROUNDS: u32 = 10;

struct DiscoveryCache {
    empty_since: Option<Instant>,
}

impl DiscoveryCache {
    fn new() -> Self {
        Self { empty_since: None }
    }

    fn should_skip_scan(
        &self,
        naptime: Duration,
    ) -> bool {
        self.empty_since.is_some_and(|since| {
            since.elapsed() < naptime * NEGATIVE_SCAN_TTL_ROUNDS
        })
    }

    fn record(
        &mut self,
        found_any: bool,
    ) {
        if found_any {
            self.empty_since = None;
        } else if self.empty_since.is_none() {
            self.empty_since = Some(Instant::now());
        }
    }
}

/// Per-database respawn cooldown after a worker exits. Without it an
/// idle-exited worker is respawned on the next tick, which defeats
/// the idle exit. Search debt is then brought up to date about once
/// per window. A database asked for (`wake`) does not wait for it.
struct RespawnCooldown {
    exited_at: HashMap<pg_sys::Oid, Instant>,
}

impl RespawnCooldown {
    fn new() -> Self {
        Self {
            exited_at: HashMap::new(),
        }
    }

    /// `dboid`'s worker exited: start its cooldown.
    fn record_exit(
        &mut self,
        dboid: pg_sys::Oid,
    ) {
        self.exited_at.insert(dboid, Instant::now());
    }

    /// Ends `dboid`'s window ([`try_spawn`]); a later exit starts a
    /// fresh one.
    fn end(
        &mut self,
        dboid: pg_sys::Oid,
    ) {
        self.exited_at.remove(&dboid);
    }

    fn should_skip(
        &self,
        dboid: pg_sys::Oid,
        naptime: Duration,
    ) -> bool {
        self.exited_at.get(&dboid).is_some_and(|since| {
            since.elapsed() < naptime * NEGATIVE_SCAN_TTL_ROUNDS
        })
    }
}

/// When each database's last ask (`wake`) was served: the next one
/// waits a nap, `gap` below, so asking at most doubles the rounds
/// the naptime sets. Without it SQL would set how often the worker
/// runs rounds and respawns.
struct ServedAsks {
    at: HashMap<pg_sys::Oid, Instant>,
}

impl ServedAsks {
    fn new() -> Self {
        Self { at: HashMap::new() }
    }

    /// Whether an ask for `dboid` waits at `now`.
    fn waits(
        &self,
        dboid: pg_sys::Oid,
        now: Instant,
        gap: Duration,
    ) -> bool {
        self.at
            .get(&dboid)
            .is_some_and(|served| now.duration_since(*served) < gap)
    }

    /// The asks for `dboids` are served at `now`; those whose gap
    /// is over are forgotten.
    fn record(
        &mut self,
        dboids: &HashSet<pg_sys::Oid>,
        now: Instant,
        gap: Duration,
    ) {
        self.at
            .retain(|_, served| now.duration_since(*served) < gap);
        self.at.extend(dboids.iter().map(|&dboid| (dboid, now)));
    }
}

/// Rounds of `naptime` a database waits for a worker slot before the
/// log says so. Two lives of an idle worker: on a server with more
/// databases than slots some wait one for the others' workers to
/// exit, which is no fault.
const SLOT_WAIT_ROUNDS: u32 = 2 * IDLE_EXIT_ROUNDS;

/// The least time between two such lines in the log.
const SLOT_WARNING_GAP: Duration = Duration::from_secs(60 * 60);

/// Since when each database has waited for a worker slot
/// (`max_worker_processes`), and when the log last said so.
struct SlotWaits {
    since: HashMap<pg_sys::Oid, Instant>,
    said_at: Option<Instant>,
}

impl SlotWaits {
    fn new() -> Self {
        Self {
            since: HashMap::new(),
            said_at: None,
        }
    }

    /// A tick at `now` found no slot for the databases `refused`, and
    /// no other waits for one. Returns those to warn of: all that
    /// have waited `limit`, or none within [`SLOT_WARNING_GAP`] of
    /// the last warning.
    fn record(
        &mut self,
        refused: &[pg_sys::Oid],
        now: Instant,
        limit: Duration,
    ) -> Vec<pg_sys::Oid> {
        self.since.retain(|dboid, _| refused.contains(dboid));
        for &dboid in refused {
            self.since.entry(dboid).or_insert(now);
        }
        if self.said_at.is_some_and(|at| {
            now.duration_since(at) < SLOT_WARNING_GAP
        }) {
            return Vec::new();
        }
        let overdue = self.overdue(now, limit);
        if !overdue.is_empty() {
            self.said_at = Some(now);
        }

        overdue
    }

    /// The databases that have waited `limit` at `now`.
    fn overdue(
        &self,
        now: Instant,
        limit: Duration,
    ) -> Vec<pg_sys::Oid> {
        let mut overdue: Vec<_> = self
            .since
            .iter()
            .filter(|(_, since)| now.duration_since(**since) >= limit)
            .map(|(&dboid, _)| dboid)
            .collect();
        overdue.sort_unstable_by_key(|dboid| dboid.to_u32());

        overdue
    }

    /// No tick tries a spawn for now: a later wait begins anew.
    fn forget(&mut self) {
        self.since.clear();
    }
}

/// `spawn`s a worker for `dboid`, which is `refused` if that finds no
/// slot. Either way its respawn cooldown is over: the next tick tries
/// a refused one again, also for an ask that this one took.
fn try_spawn<H>(
    dboid: pg_sys::Oid,
    cooldown: &mut RespawnCooldown,
    refused: &mut Vec<pg_sys::Oid>,
    spawn: impl FnOnce(pg_sys::Oid) -> Option<H>,
) -> Option<H> {
    cooldown.end(dboid);
    let handle = spawn(dboid);
    if handle.is_none() {
        refused.push(dboid);
    }

    handle
}

/// The WARNING for the databases `overdue`, if any, after `limit`
/// ([`SlotWaits::record`]). By OID, as the workers are named: the
/// launcher has no SPI to quote a name with.
fn warn_of_no_slot(
    overdue: &[pg_sys::Oid],
    limit: Duration,
) {
    if overdue.is_empty() {
        return;
    }
    let oids: Vec<_> =
        overdue.iter().map(|dboid| dboid.to_string()).collect();
    Notice::new(format!(
        "pg_cubelet: no background worker slot has been free for \
         {} s or more to maintain some databases",
        limit.as_secs()
    ))
    .detail(format!(
        "Their OIDs: {}. A worker starts in each database, to see \
         whether pg_cubelet is there.",
        oids.join(", ")
    ))
    .hint(format!(
        "Raise max_worker_processes, now {}, and restart Postgres, \
         or set cubelet.databases to the databases that have \
         pg_cubelet. SELECT backend_type, count(*) FROM \
         pg_catalog.pg_stat_activity GROUP BY backend_type shows \
         what runs.",
        crate::pg::max_worker_processes()
    ))
    .warning();
}

/// What a tick does about a discovered database.
#[derive(Debug, PartialEq, Eq)]
enum Step {
    /// Nothing: its worker runs, or its respawn cooldown does.
    Leave,
    /// Ends the nap of its worker.
    Wake,
    /// Starts its worker, unless another holds the lock.
    Spawn,
}

/// `tracked`: the launcher has the database's worker. `asked`: an
/// insert asks for a round there. `cooling`: its respawn cooldown
/// runs, which an ask ends.
const fn step(
    tracked: bool,
    asked: bool,
    cooling: bool,
) -> Step {
    match (tracked, asked) {
        (true, true) => Step::Wake,
        (true, false) => Step::Leave,
        (false, false) if cooling => Step::Leave,
        (false, _) => Step::Spawn,
    }
}

/// [`step`] for each of `databases`.
fn steps(
    databases: Vec<pg_sys::Oid>,
    asked: &HashSet<pg_sys::Oid>,
    tracked: impl Fn(pg_sys::Oid) -> bool,
    cooling: impl Fn(pg_sys::Oid) -> bool,
) -> Vec<(pg_sys::Oid, Step)> {
    databases
        .into_iter()
        .map(|dboid| {
            let step = step(
                tracked(dboid),
                asked.contains(&dboid),
                cooling(dboid),
            );

            (dboid, step)
        })
        .collect()
}

/// The databases to serve: `cubelet.databases` if set, else every
/// connectable non-template one (cached when empty, see
/// [`DiscoveryCache`]).
fn discover_databases(
    cache: &mut DiscoveryCache,
    naptime: Duration,
) -> Vec<pg_sys::Oid> {
    let names = parse_databases_list(&databases_csv());
    if !names.is_empty() {
        return explicit_databases(&names);
    }
    if cache.should_skip_scan(naptime) {
        return Vec::new();
    }
    let found = scan_all_databases();
    cache.record(!found.is_empty());

    found
}

pub(crate) fn scan_all_databases() -> Vec<pg_sys::Oid> {
    crate::pg::databases()
        .into_iter()
        .filter(|db| db.allows_connections && !db.is_template)
        .map(|db| db.oid)
        .collect()
}

pub(crate) fn explicit_databases(
    names: &[String]
) -> Vec<pg_sys::Oid> {
    let is_named = |db: &crate::pg::Database| {
        names.iter().any(|n| n.as_bytes() == db.name.to_bytes())
    };

    crate::pg::databases()
        .into_iter()
        .filter(|db| db.allows_connections && is_named(db))
        .map(|db| db.oid)
        .collect()
}

/// Takes this database's worker lock for the session; `false` if
/// another worker has it (the caller exits).
pub(crate) fn try_take_singleton_lock() -> bool {
    crate::pg::try_private_lock(WORKER_LOCK_MAGIC)
}

/// Whether the extension is installed here (a full `pg_database` scan
/// spawns workers in databases without it). A version mismatch idles
/// the rounds ([`VersionGuard`]) instead.
fn extension_ready() -> bool {
    catalog::extension_version("pg_cubelet").is_some()
}

/// Only the same version may run: a preloaded library keeps its code
/// until a restart.
fn versions_match(
    compiled: &str,
    installed: &str,
) -> bool {
    compiled == installed
}

/// The installed version if it differs from `compiled`, shared with
/// `cubelet.worker_version()` so both agree. No row is no mismatch.
fn skew<'a>(
    compiled: &str,
    installed: Option<&'a str>,
) -> Option<&'a str> {
    installed.filter(|installed| !versions_match(compiled, installed))
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Run,
    /// Skip the round, with the WARNING on a state's first round.
    Skip(Option<String>),
    /// The extension is not installed: the worker is to exit.
    Stop,
}

/// Why a round, or a part of it, did not run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotRun {
    /// Another version is installed, or another transaction was in
    /// the way: a later round may run.
    Skipped,
    /// The extension was dropped, and its tables with it.
    Gone,
}

/// The installed version the worker last idled on: one WARNING per
/// state, not per round.
pub(crate) struct VersionGuard {
    idle_on: Option<String>,
}

impl VersionGuard {
    pub(crate) fn new() -> Self {
        Self { idle_on: None }
    }

    fn decide(
        &mut self,
        compiled: &str,
        installed: Option<&str>,
    ) -> Verdict {
        if installed.is_none() {
            return Verdict::Stop;
        }
        let Some(installed) = skew(compiled, installed) else {
            self.idle_on = None;

            return Verdict::Run;
        };
        if self.idle_on.as_deref() == Some(installed) {
            return Verdict::Skip(None);
        }
        self.idle_on = Some(installed.to_string());

        Verdict::Skip(Some(format!(
            "pg_cubelet worker {compiled} idle: extension is \
             {installed}"
        )))
    }
}

/// Runs `work` unless the guard says not to (`Err`, which ends the
/// round). Reads the installed version in the caller's transaction,
/// which then holds off a `DROP EXTENSION`: its tables stay for
/// `work`.
pub(crate) fn guarded<T>(
    guard: &mut VersionGuard,
    compiled: &str,
    work: impl FnOnce() -> T,
) -> Result<T, NotRun> {
    let installed = crate::pg::lock_extension(c"pg_cubelet")
        .then(|| catalog::extension_version("pg_cubelet"))
        .flatten();

    match guard.decide(compiled, installed.as_deref()) {
        Verdict::Run => Ok(work()),
        Verdict::Skip(announce) => {
            if let Some(message) = announce {
                Notice::new(message)
                    .hint(
                        "run ALTER EXTENSION pg_cubelet UPDATE if \
                         the worker's version is the newer, else \
                         restart Postgres to load the new library",
                    )
                    .warning();
            }

            Err(NotRun::Skipped)
        }
        Verdict::Stop => Err(NotRun::Gone),
    }
}

/// `cubelet.worker_version()`: `(compiled, installed, idle)`.
pub(crate) fn worker_version() -> (String, Option<String>, bool) {
    let compiled = env!("CARGO_PKG_VERSION");
    let installed = catalog::extension_version("pg_cubelet");
    let idle = skew(compiled, installed.as_deref()).is_some();

    (compiled.to_string(), installed, idle)
}

/// Idle rounds (nothing rebuilt) before a worker exits to free its
/// slot; the launcher respawns one after its cooldown.
const IDLE_EXIT_ROUNDS: u32 = 30;

/// Registers the launcher (see [`should_register_launcher`]).
pub(crate) fn register_launcher() {
    BackgroundWorkerBuilder::new("pg_cubelet launcher")
        .set_function("pg_cubelet_launcher_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(Some(Duration::from_secs(5)))
        .load();
}

/// Registers a worker for `dboid`; `None` if no slot is free for it
/// ([`WorkerHandle::register`]). `set_restart_time(None)`: an
/// exited worker frees its slot and the launcher decides next tick
/// whether to spawn another.
fn spawn_worker(dboid: pg_sys::Oid) -> Option<WorkerHandle> {
    WorkerHandle::register(
        &BackgroundWorkerBuilder::new(&format!(
            "pg_cubelet worker (database {dboid})"
        ))
        .set_function("pg_cubelet_worker_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(None)
        .set_argument(Some(pg_sys::Datum::from(dboid))),
    )
}

/// Which databases have a tracked worker, plus the discovery cache,
/// the respawn cooldowns and the asks served.
struct Launcher {
    workers: HashMap<pg_sys::Oid, WorkerHandle>,
    discovery: DiscoveryCache,
    respawn_cooldown: RespawnCooldown,
    served: ServedAsks,
    slot_waits: SlotWaits,
}

impl Launcher {
    fn new() -> Self {
        Self {
            workers: HashMap::new(),
            discovery: DiscoveryCache::new(),
            respawn_cooldown: RespawnCooldown::new(),
            served: ServedAsks::new(),
            slot_waits: SlotWaits::new(),
        }
    }

    /// Reaps exited workers, then spawns one for each discovered
    /// database without a tracked worker, cooldown or held lock.
    /// For a database asked for (`wake`) it ends the worker's nap,
    /// or spawns one whatever the cooldown ([`step`]), once per
    /// nap: a later ask stays for the tick after it.
    fn tick(&mut self) {
        self.reap_dead();
        let naptime = naptime();
        let now = Instant::now();
        let asked = wake::take(|dboid| {
            self.served.waits(dboid, now, naptime)
        });
        self.served.record(&asked, now, naptime);

        let databases =
            discover_databases(&mut self.discovery, naptime);
        let steps = steps(
            databases,
            &asked,
            |dboid| self.workers.contains_key(&dboid),
            |dboid| self.respawn_cooldown.should_skip(dboid, naptime),
        );
        let mut refused = Vec::new();
        for (dboid, step) in steps {
            match step {
                Step::Leave => {}
                Step::Wake => {
                    let worker = self.workers.get(&dboid);
                    // One not started yet begins with a round.
                    if let Some(Ok(pid)) = worker.map(|w| w.pid()) {
                        crate::pg::set_latch(pid);
                    }
                }
                Step::Spawn => {
                    if worker_lock_held_for(dboid) {
                        continue;
                    }
                    if let Some(handle) = try_spawn(
                        dboid,
                        &mut self.respawn_cooldown,
                        &mut refused,
                        spawn_worker,
                    ) {
                        self.workers.insert(dboid, handle);
                    }
                }
            }
        }
        let limit = naptime * SLOT_WAIT_ROUNDS;
        let overdue = self.slot_waits.record(&refused, now, limit);
        warn_of_no_slot(&overdue, limit);
        // For `cubelet.doctor()`, in every tick.
        wake::publish_no_slot(&self.slot_waits.overdue(now, limit));
    }

    fn reap_dead(&mut self) {
        let respawn_cooldown = &mut self.respawn_cooldown;
        self.workers.retain(|dboid, handle| {
            let has_exited = handle.has_exited();
            if has_exited {
                respawn_cooldown.record_exit(*dboid);
            }

            !has_exited
        });
    }
}

// `no_mangle` + `pub`: Postgres `dlsym`s the entry point by name;
// `#[pg_guard]` adds that only for `_PG_init`/`_PG_fini`.
#[unsafe(no_mangle)]
#[pg_guard]
pub extern "C-unwind" fn pg_cubelet_launcher_main(
    _arg: pg_sys::Datum
) {
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );
    // To the shared catalogs alone (module docs).
    BackgroundWorker::connect_worker_to_spi(None, None);
    wake::launcher_started();

    let mut launcher = Launcher::new();
    // Held while enabled: `cubelet.doctor()` reads it as "maintenance
    // will run" (worker locks come and go with idle exits).
    let mut holds_liveness_lock = false;

    loop {
        if worker_enabled() {
            // Not again while held: session locks stack.
            if !holds_liveness_lock {
                holds_liveness_lock =
                    BackgroundWorker::transaction(|| {
                        crate::pg::try_private_lock(
                            LAUNCHER_LOCK_MAGIC,
                        )
                    });
            }
            BackgroundWorker::transaction(
                std::panic::AssertUnwindSafe(|| launcher.tick()),
            );
        } else {
            launcher.slot_waits.forget();
            wake::publish_no_slot(&[]);
            if holds_liveness_lock {
                // At once, for `cubelet.doctor()`; the launcher
                // stays.
                BackgroundWorker::transaction(|| {
                    crate::pg::release_private_lock(
                        LAUNCHER_LOCK_MAGIC,
                    )
                });
                holds_liveness_lock = false;
            }
        }
        if !pause(naptime()) {
            break;
        }
    }

    // Not 0, with which Postgres never starts it again: a SIGTERM may
    // be a `pg_terminate_backend`. In a shutdown it starts none.
    crate::pg::exit_process(1);
}

/// Waits `duration` on the latch, serving SIGHUP. `false`: the
/// postmaster died or SIGTERM arrived.
fn pause(duration: Duration) -> bool {
    if !BackgroundWorker::wait_latch(Some(duration)) {
        return false;
    }
    serve_sighup();

    true
}

/// Rereads the configuration if a SIGHUP asked for it. Call it
/// outside a transaction.
fn serve_sighup() {
    if BackgroundWorker::sighup_received() {
        crate::pg::reload_config();
    }
}

/// Whether a round goes on to its next index, by the settings as
/// they are now and `cubelet.worker_enabled` as it began
/// (`was_enabled`). A round can take hours, and turning maintenance
/// off is to stop it there. Call it outside a transaction.
fn goes_on(was_enabled: bool) -> bool {
    serve_sighup();

    stays_on(
        was_enabled,
        worker_enabled(),
        crate::gucs::AUTO_MAINTAIN.get(),
    )
}

/// [`goes_on`], of `cubelet.worker_enabled` as the round began and
/// now, and `cubelet.auto_maintain` now. A test's round runs with the
/// worker off.
const fn stays_on(
    was_enabled: bool,
    enabled: bool,
    auto_maintain: bool,
) -> bool {
    (enabled || !was_enabled) && auto_maintain
}

/// Pins seven settings a database's owner could set for its sessions:
/// the session user and the role, as `ALTER DATABASE .. SET
/// session_authorization` or `role` would have the worker read the
/// extension's tables as a role that may not (Postgres sets a
/// client's session user over the database's, a background worker's
/// it leaves to it); the `search_path`, as statements run as a
/// table's owner ([`top_level`]) fire event triggers, which must not
/// resolve names in a schema that owner controls; the isolation
/// level, as a check under a lock must see what was committed before
/// it; read-write transactions, as a round records what it found; no
/// `exit_on_error`, as an ERROR a round catches would end the worker;
/// and no `transaction_timeout`, as autovacuum has none: it would end
/// the worker in a long check or rebuild, and the next one in the
/// same. An unpinned user, role or read-only default would end every
/// round in an ERROR.
pub(crate) fn pin_session() {
    // By name, not `DEFAULT`, which goes back to the database's.
    if let Some(superuser) =
        crate::pg::role_name(pg_sys::BOOTSTRAP_SUPERUSERID.into())
    {
        Spi::run(&crate::spi::format_sql(
            "SET SESSION AUTHORIZATION %I",
            &[&superuser],
        ))
        .expect("pg_cubelet: pinning the worker's user failed");
    }
    // `NONE`, not `RESET`, for the same reason.
    Spi::run("SET ROLE NONE")
        .expect("pg_cubelet: pinning the worker's role failed");
    Spi::run("SET exit_on_error = off")
        .expect("pg_cubelet: pinning exit_on_error failed");
    Spi::run("SET default_transaction_read_only = off")
        .expect("pg_cubelet: pinning read-write transactions failed");
    Spi::run("SET search_path = pg_catalog, pg_temp")
        .expect("pg_cubelet: pinning the worker's search_path");
    Spi::run("SET default_transaction_isolation = 'read committed'")
        .expect("pg_cubelet: pinning the worker's isolation level");
    Spi::run("SET transaction_timeout = 0")
        .expect("pg_cubelet: pinning the worker's timeout failed");
}

/// Whether this process is a pg_cubelet worker that has [`join`]ed:
/// other extensions have background workers too.
static JOINED: AtomicBool = AtomicBool::new(false);

pub(crate) fn is_this_process() -> bool {
    JOINED.load(Ordering::Relaxed)
}

/// Has the worker wait for a lock a second at most: `maintain`,
/// "Locks".
pub(crate) fn limit_lock_waits() {
    Spi::run("SET lock_timeout = '1s'")
        .expect("pg_cubelet: pinning lock_timeout failed");
}

/// What a worker does first, in one transaction: pins its settings
/// and takes its database's lock. False if another worker has it or
/// the extension is not installed: there is nothing to do.
fn join() -> bool {
    pin_session();
    limit_lock_waits();
    JOINED.store(true, Ordering::Relaxed);

    try_take_singleton_lock() && extension_ready()
}

/// One round, `Err` if the guard ended it. Each check is a
/// transaction of its own, the guard asked again in each. Concurrent
/// rebuilds (`cubelet.maintain_concurrently`) run after them, then,
/// in both modes, the drops of dead copies. Turned off meanwhile, it
/// ends before the next index ([`goes_on`]).
fn round(version_guard: &mut VersionGuard) -> Result<u32, NotRun> {
    let was_enabled = worker_enabled();
    let concurrently = crate::gucs::MAINTAIN_CONCURRENTLY.get();
    let scheduled = guarded_transaction(version_guard, begin_round)
        .unwrap_or(Err(NotRun::Skipped))?;
    let mut due = Vec::new();
    let mut reindexed = 0;
    let mut give_ups = 0;
    for index in scheduled {
        if !goes_on(was_enabled) {
            break;
        }
        let checked = if concurrently {
            index_transaction(version_guard, index, || {
                maintain::check(index, false)
            })
        } else {
            check_and_rebuild(version_guard, index)
        };
        // Held: on to the next. Stopped by the guard: the round ends.
        let Some(checked) = checked else {
            continue;
        };
        match checked? {
            Checked::Nothing => {}
            Checked::Rebuilt => reindexed += 1,
            Checked::GaveUp => {
                give_ups += 1;
                if give_ups >= maintain::GIVE_UPS_PER_ROUND {
                    break;
                }
            }
            Checked::Due(due_index) => due.push(due_index),
        }
    }
    reindexed += maintain::rebuild_all(due, || goes_on(was_enabled));
    // Asked again: the rebuilds may have taken hours.
    serve_sighup();
    match guarded_transaction(version_guard, maintain::all_dead) {
        Some(Ok(dead)) => maintain::drop_copies(dead),
        Some(Err(NotRun::Gone)) => return Err(NotRun::Gone),
        // Later; what was rebuilt still counts.
        Some(Err(NotRun::Skipped)) | None => {}
    }

    Ok(reindexed)
}

/// A check of `index` and, if it is due, another that rebuilds it by
/// a plain REINDEX: between them the rebuild is noted
/// ([`maintain::begin_rebuild`]), which the one transaction of a
/// check could not commit first.
fn check_and_rebuild(
    version_guard: &mut VersionGuard,
    index: pg_sys::Oid,
) -> Option<Result<Checked, NotRun>> {
    let checked = index_transaction(version_guard, index, || {
        maintain::check(index, false)
    });
    let Some(Ok(Checked::Due(due))) = checked else {
        return checked;
    };
    if !maintain::begin_rebuild(&due) {
        return Some(Ok(Checked::Nothing));
    }
    let rebuilt = index_transaction(version_guard, index, || {
        maintain::check(index, true)
    });
    maintain::end_rebuild(&due);

    rebuilt
}

/// [`guarded`] `work` on `index` in a transaction of its own. `None`
/// if another transaction was in its way or it raised: that index's
/// failure, recorded in another transaction
/// ([`maintain::contained`]). `Some(Err)` if the guard ends the
/// round.
fn index_transaction<T>(
    version_guard: &mut VersionGuard,
    index: pg_sys::Oid,
    work: impl FnOnce() -> T,
) -> Option<Result<T, NotRun>> {
    let done = contained_transaction(version_guard, index, work);
    let caught = match done {
        Ok(done) => return done,
        Err(caught) => caught,
    };
    let recorded =
        contained_transaction(version_guard, index, || {
            maintain::record_broken(index, &caught)
        });
    if let Err(e) = recorded {
        Notice::new(format!(
            "pg_cubelet: a check of index oid {index} failed: {}; \
             recording that failed: {}",
            caught.message, e.message
        ))
        .hint("SELECT * FROM cubelet.doctor()")
        .warning();
    }

    None
}

fn contained_transaction<T>(
    version_guard: &mut VersionGuard,
    index: pg_sys::Oid,
    work: impl FnOnce() -> T,
) -> Result<Option<Result<T, NotRun>>, crate::guard::Caught> {
    BackgroundWorker::transaction(std::panic::AssertUnwindSafe(
        || {
            maintain::contained(index, || {
                guarded(
                    version_guard,
                    env!("CARGO_PKG_VERSION"),
                    work,
                )
            })
        },
    ))
}

/// [`guarded`] `work`, a round's own part, in a transaction of its
/// own. `None` if another transaction was in its way
/// ([`maintain::unless_held`]), `Some(Err)` if the guard ends the
/// round.
fn guarded_transaction<T>(
    version_guard: &mut VersionGuard,
    work: impl FnOnce() -> T,
) -> Option<Result<T, NotRun>> {
    BackgroundWorker::transaction(std::panic::AssertUnwindSafe(
        || {
            maintain::unless_held(None, || {
                guarded(
                    version_guard,
                    env!("CARGO_PKG_VERSION"),
                    work,
                )
            })
        },
    ))
}

unsafe extern "C-unwind" {
    /// Postgres's backend SIGTERM handler. pgrx's `pg_sys::die`
    /// wraps it in a Rust function, which no signal can call.
    #[link_name = "die"]
    fn backend_die(
        signal: std::ffi::c_int,
        info: *const pg_sys::pg_signal_info,
    );
}

/// [`round`] with Postgres's `die` as the SIGTERM handler, as a
/// client backend has: pgrx's only sets a flag, read between
/// rounds, so a shutdown waited out a REINDEX. The next interrupt
/// check ends the worker (FATAL), its transaction aborted.
/// `Break`: a SIGTERM came before the handler change.
fn interruptible_round(
    version_guard: &mut VersionGuard
) -> ControlFlow<(), Result<u32, NotRun>> {
    // SAFETY: `die` is the handler Postgres gives a backend.
    unsafe {
        pg_sys::pqsignal_be(
            pg_sys::SIGTERM as i32,
            Some(backend_die),
        );
    }
    // A SIGTERM before the handler change set only pgrx's flag.
    if BackgroundWorker::sigterm_received() {
        return ControlFlow::Break(());
    }
    wake::note_round(true);
    let reindexed = round(version_guard);
    wake::note_round(false);
    // pgrx's handler again, whose flag `pause` reads. An ERROR in
    // the round ends the worker, so that path needs none.
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );

    ControlFlow::Continue(reindexed)
}

#[unsafe(no_mangle)]
#[pg_guard]
pub extern "C-unwind" fn pg_cubelet_worker_main(arg: pg_sys::Datum) {
    let dboid = pg_sys::Oid::from(arg.value() as u32);
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );
    BackgroundWorker::connect_worker_to_spi_by_oid(Some(dboid), None);

    if !BackgroundWorker::transaction(join) {
        return;
    }

    let mut version_guard = VersionGuard::new();
    let mut idle_rounds = 0u32;

    loop {
        // Every round: a disabled worker must not wait for the idle
        // exit.
        if !worker_enabled() {
            log!(
                "pg_cubelet worker: cubelet.worker_enabled is now \
                 off — exiting"
            );
            break;
        }
        // Guard first: a skipped round is not idle, so the worker
        // stays up and resumes once the versions agree.
        let ControlFlow::Continue(reindexed) =
            interruptible_round(&mut version_guard)
        else {
            log!("pg_cubelet worker: SIGTERM received — exiting");
            break;
        };
        match reindexed {
            Ok(0) => idle_rounds += 1,
            Ok(_) => idle_rounds = 0,
            Err(NotRun::Skipped) => {}
            Err(NotRun::Gone) => {
                log!(
                    "pg_cubelet worker: the extension was dropped — \
                     exiting"
                );
                break;
            }
        }
        if idle_rounds >= IDLE_EXIT_ROUNDS {
            break;
        }
        if !pause(naptime()) {
            log!("pg_cubelet worker: terminated — exiting");
            break;
        }
    }
}

/// Rounds in a database, then exit (`arg`: its oid, and their number
/// in the upper half): runs the worker's round,
/// concurrent rebuilds included, while the test cluster keeps the
/// launcher off ([`start_test_rounds`]).
#[cfg(feature = "pg_test")]
#[unsafe(no_mangle)]
#[pg_guard]
pub extern "C-unwind" fn pg_cubelet_test_round_main(
    arg: pg_sys::Datum
) {
    let dboid = pg_sys::Oid::from(arg.value() as u32);
    BackgroundWorker::attach_signal_handlers(
        SignalWakeFlags::SIGHUP | SignalWakeFlags::SIGTERM,
    );
    BackgroundWorker::connect_worker_to_spi_by_oid(Some(dboid), None);
    if !BackgroundWorker::transaction(join) {
        Notice::new("pg_cubelet test round: another worker is there")
            .warning();

        return;
    }

    let mut version_guard = VersionGuard::new();
    for n in 0..arg.value() >> 32 {
        if n > 0 && !pause(Duration::from_millis(100)) {
            return;
        }
        match interruptible_round(&mut version_guard) {
            ControlFlow::Continue(Ok(_)) => {}
            ControlFlow::Continue(Err(NotRun::Skipped)) => {
                Notice::new("pg_cubelet test round: it was skipped")
                    .warning()
            }
            ControlFlow::Continue(Err(NotRun::Gone)) => return,
            ControlFlow::Break(()) => {
                Notice::new(
                    "pg_cubelet test round: SIGTERM before the round",
                )
                .warning();

                return;
            }
        }
    }
}

/// Starts [`pg_cubelet_test_round_main`] for `rounds` in `dboid`,
/// reporting to this backend.
#[cfg(feature = "pg_test")]
pub(crate) fn start_test_rounds(
    dboid: pg_sys::Oid,
    rounds: usize,
) -> WorkerHandle {
    let arg = rounds << 32 | dboid.to_u32() as usize;

    WorkerHandle::register(
        &BackgroundWorkerBuilder::new("pg_cubelet test round")
            .set_function("pg_cubelet_test_round_main")
            .set_library("pg_cubelet")
            .enable_spi_access()
            .set_restart_time(None)
            .set_argument(Some(pg_sys::Datum::from(arg)))
            .set_notify_pid(crate::pg::my_pid()),
    )
    .expect("pg_cubelet: no slot for the test round's worker")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_round_ends_once_either_setting_is_turned_off() {
        assert!(stays_on(true, true, true));
        assert!(!stays_on(true, false, true), "worker_enabled");
        assert!(!stays_on(true, true, false), "auto_maintain");
        assert!(stays_on(false, false, true), "a test's round");
        assert!(!stays_on(false, false, false));
    }

    /// Only a database asked for is woken, or spawned while its
    /// cooldown runs.
    #[test]
    fn a_tick_serves_the_databases_asked_for() {
        let db = |oid: u32| pg_sys::Oid::from(oid);
        let steps = steps(
            (1..=5).map(db).collect(),
            &HashSet::from([db(1), db(3)]),
            |dboid| dboid == db(1) || dboid == db(2),
            |dboid| dboid == db(3) || dboid == db(4),
        );
        assert_eq!(
            steps,
            [
                (db(1), Step::Wake),
                (db(2), Step::Leave),
                (db(3), Step::Spawn),
                (db(4), Step::Leave),
                (db(5), Step::Spawn),
            ]
        );
    }

    #[test]
    fn parse_databases_list_trims_and_skips_empty_entries() {
        assert_eq!(
            parse_databases_list(" alpha, beta ,, gamma"),
            vec![
                "alpha".to_string(),
                "beta".to_string(),
                "gamma".to_string()
            ]
        );
    }

    #[test]
    fn parse_databases_list_empty_string_is_empty() {
        assert!(parse_databases_list("").is_empty());
        assert!(parse_databases_list("   ").is_empty());
    }

    #[test]
    fn a_database_the_list_leaves_out_is_added_if_it_can_be() {
        for csv in ["", " , ", "other, app"] {
            assert_eq!(left_out_of(csv, "app"), None, "{csv:?}");
        }
        assert_eq!(
            left_out_of("other, App", "app"),
            Some(LeftOut::Add("other, App,app".to_string()))
        );
        // Added, these would name others, or none.
        for name in ["a,b", " app", "caf\u{FFFD}"] {
            assert_eq!(
                left_out_of("other", name),
                Some(LeftOut::Unlistable),
                "{name:?}"
            );
        }
        assert_eq!(
            left_out_of("caf\u{FFFD}", "caf\u{FFFD}"),
            Some(LeftOut::Unlistable)
        );
    }

    #[test]
    fn gating_fn_only_registers_when_preloading() {
        assert!(should_register_launcher(true, false));
        assert!(!should_register_launcher(false, false));
    }

    #[test]
    fn gating_fn_registers_nothing_under_pg_upgrade() {
        assert!(!should_register_launcher(true, true));
        assert!(!should_register_launcher(false, true));
    }

    #[test]
    fn versions_match_only_for_the_very_same_version() {
        assert!(versions_match("0.9.0", "0.9.0"));
        assert!(!versions_match("0.9.0", "0.9.1"));
        assert!(!versions_match("0.9.1", "0.9.0"));
        assert!(!versions_match("0.9.0", "0.9.0-rc1"));
        assert!(!versions_match("0.9.0", ""));
    }

    #[test]
    fn version_guard_warns_once_per_state_and_runs_when_versions_agree()
     {
        let mut guard = VersionGuard::new();
        assert_eq!(
            guard.decide("0.9.0", Some("0.9.0")),
            Verdict::Run
        );

        // A mismatch announces itself on its first round only.
        assert_eq!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(Some(
                "pg_cubelet worker 0.9.0 idle: extension is 0.9.1"
                    .to_string()
            ))
        );
        assert_eq!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(None)
        );
        assert_eq!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(None)
        );

        // Another installed version is a new state: announced again.
        assert!(matches!(
            guard.decide("0.9.0", Some("0.9.2")),
            Verdict::Skip(Some(_))
        ));

        // Agreeing again resumes; a later mismatch is a new state
        // too.
        assert_eq!(
            guard.decide("0.9.0", Some("0.9.0")),
            Verdict::Run
        );
        assert!(matches!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(Some(_))
        ));
    }

    /// A dropped extension took its tables with it: no round may ask
    /// for them, whatever the worker idled on before.
    #[test]
    fn version_guard_stops_a_worker_without_an_extension() {
        let mut guard = VersionGuard::new();
        assert_eq!(guard.decide("0.9.0", None), Verdict::Stop);
        assert!(matches!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(Some(_))
        ));
        assert_eq!(guard.decide("0.9.0", None), Verdict::Stop);
    }

    #[test]
    fn discovery_cache_skips_scan_within_ttl_then_resumes() {
        let mut cache = DiscoveryCache::new();
        assert!(!cache.should_skip_scan(Duration::from_millis(10)));

        cache.record(false); // empty scan
        assert!(cache.should_skip_scan(Duration::from_secs(3600)));

        cache.record(true); // a later scan found something
        assert!(!cache.should_skip_scan(Duration::from_secs(3600)));
    }

    #[test]
    fn respawn_cooldown_skips_then_resumes_after_ttl_or_its_end() {
        let mut cooldown = RespawnCooldown::new();
        let dboid = pg_sys::Oid::from(16_384u32);
        assert!(
            !cooldown.should_skip(dboid, Duration::from_millis(10))
        );

        cooldown.record_exit(dboid);
        assert!(
            cooldown.should_skip(dboid, Duration::from_secs(3600))
        );

        // A short enough naptime means the cooldown window has
        // already elapsed, regardless of the exit having just
        // been recorded.
        assert!(
            !cooldown.should_skip(dboid, Duration::from_nanos(1))
        );

        cooldown.end(dboid);
        assert!(
            !cooldown.should_skip(dboid, Duration::from_secs(3600))
        );

        // An unrelated database was never in cooldown to begin with.
        let other = pg_sys::Oid::from(16_385u32);
        assert!(
            !cooldown.should_skip(other, Duration::from_secs(3600))
        );
    }

    /// Only an ask wakes a worker or ends a respawn cooldown:
    /// without one the idle exit holds.
    #[test]
    fn only_an_ask_wakes_a_worker_or_ends_a_cooldown() {
        // (tracked, asked, cooling)
        assert_eq!(step(true, true, false), Step::Wake);
        assert_eq!(step(true, true, true), Step::Wake);
        assert_eq!(step(true, false, false), Step::Leave);
        assert_eq!(step(true, false, true), Step::Leave);
        assert_eq!(step(false, true, false), Step::Spawn);
        assert_eq!(step(false, true, true), Step::Spawn);
        assert_eq!(step(false, false, false), Step::Spawn);
        assert_eq!(step(false, false, true), Step::Leave);
    }

    /// An ask spawns inside the cooldown and is spent: with no slot
    /// free the cooldown ends, so the next tick tries again, and the
    /// database counts as refused.
    #[test]
    fn a_refused_spawn_is_tried_again_at_the_next_tick() {
        let dboid = pg_sys::Oid::from(16_384u32);
        let nap = Duration::from_secs(3600);
        for slot in [None, Some(())] {
            let mut cooldown = RespawnCooldown::new();
            cooldown.record_exit(dboid);
            assert!(cooldown.should_skip(dboid, nap));

            let mut refused = Vec::new();
            let handle =
                try_spawn(dboid, &mut cooldown, &mut refused, |_| {
                    slot
                });
            assert_eq!(handle, slot);
            assert!(!cooldown.should_skip(dboid, nap), "{slot:?}");
            assert_eq!(refused.is_empty(), slot.is_some());
        }
    }

    /// A long wait for a slot is said, with the others as long, once
    /// an hour; one that ends in time is not.
    #[test]
    fn a_long_wait_for_a_slot_is_said_once_an_hour() {
        let db = |oid: u32| pg_sys::Oid::from(oid);
        let limit = Duration::from_secs(120);
        let start = Instant::now();
        let mut waits = SlotWaits::new();
        let mut record = |refused: &[u32], after: Duration| {
            let refused: Vec<_> =
                refused.iter().copied().map(db).collect();

            waits.record(&refused, start + after, limit)
        };
        assert!(record(&[1, 2], Duration::ZERO).is_empty());
        let almost = limit - Duration::from_millis(1);
        assert!(record(&[1, 2, 3], almost).is_empty());

        // 2 got its slot, 3 has only begun to wait.
        assert_eq!(record(&[1, 3], limit), [db(1)]);
        assert!(record(&[1, 3], limit * 2).is_empty(), "said");

        // 1's wait ends, and another begins.
        assert!(record(&[3], limit * 2).is_empty());
        let again = limit + SLOT_WARNING_GAP;
        assert_eq!(record(&[1, 3], again), [db(3)]);
        let next = again + SLOT_WARNING_GAP;
        assert_eq!(record(&[1, 3], next), [db(1), db(3)]);
        assert!(record(&[], next + SLOT_WARNING_GAP).is_empty());
    }

    /// With `cubelet.worker_enabled` off no spawn is tried: that time
    /// is no wait. The last warning still counts.
    #[test]
    fn a_wait_for_a_slot_begins_anew_once_forgotten() {
        let refused = [pg_sys::Oid::from(16_384u32)];
        let limit = Duration::from_secs(120);
        let start = Instant::now();
        let mut waits = SlotWaits::new();
        assert!(waits.record(&refused, start, limit).is_empty());
        waits.forget();
        let on = start + limit;
        assert!(waits.record(&refused, on, limit).is_empty());
        assert_eq!(
            waits.record(&refused, on + limit, limit),
            refused
        );
        waits.forget();
        let later = on + limit * 2;
        assert!(waits.record(&refused, later, limit).is_empty());
        assert!(
            waits.record(&refused, later + limit, limit).is_empty(),
            "said within the hour"
        );
    }

    /// What keeps SQL from setting the worker's pace: a database's
    /// asks are served a nap apart.
    #[test]
    fn a_database_is_served_one_ask_per_nap() {
        let dboid = pg_sys::Oid::from(16_384u32);
        let other = pg_sys::Oid::from(16_385u32);
        let nap = Duration::from_secs(2);
        let start = Instant::now();
        let mut served = ServedAsks::new();
        assert!(!served.waits(dboid, start, nap));

        served.record(&HashSet::from([dboid]), start, nap);
        let inside = start + nap / 2;
        assert!(served.waits(dboid, inside, nap));
        assert!(!served.waits(other, inside, nap));
        // A shorter nap since ends the wait sooner.
        assert!(!served.waits(dboid, inside, nap / 2));

        // Serving another database neither restarts nor ends it.
        served.record(&HashSet::from([other]), inside, nap);
        assert!(served.waits(dboid, inside, nap));
        assert!(!served.waits(dboid, start + nap, nap));
        assert!(served.waits(other, start + nap, nap));
    }
}
