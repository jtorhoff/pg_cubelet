//! The background worker: a static launcher (registered in `_PG_init`
//! when preloaded) that spawns one dynamic worker per eligible
//! database, and that per-database worker.
//!
//! Launcher: connects to `postgres` (SPI needs a real database, even
//! for the shared `pg_database`; `postgres` always exists), discovers
//! target databases every [`naptime`] and spawns a
//! [`DynamicBackgroundWorker`] for each that has none tracked, is
//! outside its [`RespawnCooldown`] and whose advisory lock
//! ([`worker_lock_held_for`]) is free. The lock is the authoritative
//! single-worker guard; the handle map only saves spawn attempts.
//!
//! Per-database worker: takes the database's singleton advisory lock
//! (exits if held), checks `pg_cubelet` is installed, then loops
//! [`crate::maintain::run_round`] (or the concurrent equivalent) and,
//! with `cubelet.auto_reindex`, the stale pass, whose rebuild of an
//! index of an older format runs in a child worker
//! (`crate::rebuilder`), with a commit per round and a `naptime`
//! wait. It exits when `cubelet.worker_enabled` goes off or the
//! extension is dropped (ending the child), or after
//! [`IDLE_EXIT_ROUNDS`] idle rounds (stale indexes waiting, in
//! backoff too, and a running child are not idle; freeing its
//! `max_worker_processes` slot; the launcher respawns one on
//! demand). A SIGTERM ends a round at its next
//! interrupt check ([`interruptible_round`]).
//!
//! Version guard ([`VersionGuard`]): while the installed version
//! differs from the compiled one (a preloaded library keeps its code
//! after `ALTER EXTENSION UPDATE`), rounds run nothing: old code must
//! not run against a catalog it does not know.

use std::{
    collections::HashMap,
    ops::ControlFlow,
    time::{Duration, Instant},
};

use pgrx::{
    PgMemoryContexts,
    bgworkers::{
        BackgroundWorker, BackgroundWorkerBuilder,
        BackgroundWorkerStatus, DynamicBackgroundWorker,
        SignalWakeFlags,
    },
    prelude::*,
    spi::Spi,
};

use crate::{
    catalog,
    gucs::{WORKER_DATABASES, WORKER_ENABLED, WORKER_NAPTIME_MS},
    rebuilder::StaleRebuilds,
};

/// First key of the per-database worker's advisory lock; the second
/// is the database oid, so databases never contend.
pub(crate) const WORKER_LOCK_MAGIC: i32 = 0x4342574B; // b"CBWK"

/// The launcher's advisory-lock key (second key `0`: one launcher per
/// cluster). Held while `cubelet.worker_enabled` is on, so
/// [`launcher_lock_held`] says whether maintenance will run.
pub(crate) const LAUNCHER_LOCK_MAGIC: i32 = 0x4342_4C43; // b"CBLC"

/// Whether some backend holds this database's worker lock. Workers
/// idle-exit, so `cubelet.doctor()` reads [`launcher_lock_held`] for
/// liveness instead.
pub(crate) fn worker_lock_held() -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT
                EXISTS (
                    SELECT
                        1
                    FROM
                        pg_catalog.pg_locks
                        -- objsubid = 2 for the two-int4-key advisory
                        -- lock form (`pg_advisory_lock(int, int)`):
                        -- it encodes the lock-tag shape (2 keys vs. a
                        -- single bigint, objsubid = 1), not its
                        -- scope.
                    WHERE
                        locktype = 'advisory'
                        AND granted
                        AND objsubid = 2
                        AND classid = $1
                        AND objid = (
                            SELECT
                                oid::int4
                            FROM
                                pg_catalog.pg_database
                            WHERE
                                datname =
                                    pg_catalog.current_database()))
        "#,
        &[WORKER_LOCK_MAGIC.into()],
    )
    .expect("pg_cubelet: worker lock probe query failed")
    .expect("pg_cubelet: EXISTS unexpectedly NULL")
}

/// [`worker_lock_held`] for database `dbid`: the launcher's probe
/// before a spawn.
pub(crate) fn worker_lock_held_for(dbid: pg_sys::Oid) -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM pg_catalog.pg_locks
                WHERE
                    locktype = 'advisory'
                    AND granted
                    AND objsubid = 2
                    AND classid = $1
                    AND objid = $2::INTEGER
            )
        "#,
        &[WORKER_LOCK_MAGIC.into(), dbid.into()],
    )
    .expect("pg_cubelet: worker lock probe (by dbid) query failed")
    .expect("pg_cubelet: EXISTS unexpectedly NULL")
}

/// Whether some backend holds the launcher lock: what
/// `cubelet.doctor()` reports as "maintenance will run".
pub(crate) fn launcher_lock_held() -> bool {
    Spi::get_one_with_args::<bool>(
        r#"
            SELECT EXISTS (
                SELECT 1
                FROM pg_catalog.pg_locks
                WHERE
                    locktype = 'advisory'
                    AND granted
                    AND objsubid = 2
                    AND classid = $1
                    AND objid = 0
            )
        "#,
        &[LAUNCHER_LOCK_MAGIC.into()],
    )
    .expect("pg_cubelet: launcher lock probe query failed")
    .expect("pg_cubelet: EXISTS unexpectedly NULL")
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

fn databases_csv() -> String {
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

/// Whether `_PG_init` registers the launcher: only while preloading
/// (custom background workers can only be registered then). The flag
/// is a parameter so a plain `#[test]` covers the `false` case the
/// always-preloading `#[pg_test]` cluster cannot.
pub(crate) fn should_register_launcher(preloading: bool) -> bool {
    preloading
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
/// the idle exit. Drift is then re-checked about once per window,
/// enough for a threshold of 20-30 %.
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

    /// A worker spawned for `dboid`: a later exit starts a fresh
    /// window.
    fn record_spawn(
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

fn scan_all_databases() -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT oid::OID AS oid
                    FROM pg_catalog.pg_database
                    WHERE
                        datallowconn
                        AND NOT datistemplate
                "#,
                None,
                &[],
            )
            .expect("pg_cubelet: launcher pg_database scan failed")
            .map(|row| {
                row.get_by_name::<pg_sys::Oid, _>("oid")
                    .expect(
                        "pg_cubelet: launcher pg_database scan row \
                         failed",
                    )
                    .expect(
                        "pg_cubelet: pg_database.oid unexpectedly \
                         NULL",
                    )
            })
            .collect()
    })
}

fn explicit_databases(names: &[String]) -> Vec<pg_sys::Oid> {
    Spi::connect(|client| {
        client
            .select(
                r#"
                    SELECT oid::OID AS oid
                    FROM pg_catalog.pg_database
                    WHERE
                        datname = ANY ($1)
                        AND datallowconn
                "#,
                None,
                &[names.to_vec().into()],
            )
            .expect(
                "pg_cubelet: launcher explicit database lookup \
                 failed",
            )
            .map(|row| {
                row.get_by_name::<pg_sys::Oid, _>("oid")
                    .expect(
                        "pg_cubelet: launcher explicit database \
                         lookup row failed",
                    )
                    .expect(
                        "pg_cubelet: pg_database.oid unexpectedly \
                         NULL",
                    )
            })
            .collect()
    })
}

/// Takes this database's worker lock for the session; `false` if some
/// backend holds it (the caller exits).
///
/// Probes [`worker_lock_held`] first: advisory locks are
/// self-compatible, so `pg_try_advisory_lock` alone always succeeds
/// in the session that holds it, and the single-connection
/// `#[pg_test]` could not see "held". A new worker never held the
/// lock, so both checks agree in production.
pub(crate) fn try_take_singleton_lock() -> bool {
    if worker_lock_held() {
        return false;
    }

    Spi::get_one_with_args::<bool>(
        "SELECT pg_catalog.pg_try_advisory_lock($1, $2::INTEGER)",
        &[
            WORKER_LOCK_MAGIC.into(),
            crate::pg::current_database().into(),
        ],
    )
    .expect("pg_cubelet: worker singleton lock attempt failed")
    .expect("pg_cubelet: pg_try_advisory_lock unexpectedly NULL")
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
/// `cubelet.worker_version()` so both agree. No row is no mismatch:
/// `extension_ready` ends such a worker.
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
             {installed} — restart Postgres to load the new worker"
        )))
    }
}

/// Runs `work` unless the guard skips the round (`None`). Reads the
/// installed version in the round's own transaction.
pub(crate) fn guarded<T>(
    guard: &mut VersionGuard,
    compiled: &str,
    work: impl FnOnce() -> T,
) -> Option<T> {
    let installed = catalog::extension_version("pg_cubelet");

    match guard.decide(compiled, installed.as_deref()) {
        Verdict::Run => Some(work()),
        Verdict::Skip(announce) => {
            if let Some(message) = announce {
                warning!("{message}");
            }
            None
        }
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

/// Registers a worker for `dboid`. `set_restart_time(None)`: an
/// exited worker frees its slot and the launcher decides next tick
/// whether to spawn another.
fn spawn_worker(
    dboid: pg_sys::Oid
) -> Result<DynamicBackgroundWorker, ()> {
    load_in_top_context(
        BackgroundWorkerBuilder::new(&format!(
            "pg_cubelet worker (database {dboid})"
        ))
        .set_function("pg_cubelet_worker_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(None)
        .set_argument(Some(pg_sys::Datum::from(dboid))),
    )
}

/// Registers `builder`'s worker; `Err` without a free slot.
///
/// `RegisterDynamicBackgroundWorker` pallocs the handle in the
/// current context, a transaction's; the caller keeps the handle
/// across transactions, so it is allocated in `TopMemoryContext`,
/// or a later `pid()` reads freed memory and crashes the
/// postmaster.
pub(crate) fn load_in_top_context(
    builder: BackgroundWorkerBuilder
) -> Result<DynamicBackgroundWorker, ()> {
    // SAFETY: the closure only registers the worker; the switch is
    // undone on return.
    unsafe {
        PgMemoryContexts::TopMemoryContext
            .switch_to(|_cxt| builder.load_dynamic().map_err(|_| ()))
    }
}

/// Which databases have a tracked worker, plus the discovery cache
/// and the respawn cooldowns.
struct Launcher {
    workers: HashMap<pg_sys::Oid, DynamicBackgroundWorker>,
    discovery: DiscoveryCache,
    respawn_cooldown: RespawnCooldown,
    /// A WARNING for a database left without a worker went out since
    /// the last spawn.
    short_warned: bool,
}

impl Launcher {
    fn new() -> Self {
        Self {
            workers: HashMap::new(),
            discovery: DiscoveryCache::new(),
            respawn_cooldown: RespawnCooldown::new(),
            short_warned: false,
        }
    }

    /// Reaps exited workers, then spawns one for each discovered
    /// database without a tracked worker, cooldown or held lock,
    /// while slots for `cubelet.max_rebuild_workers` stale rebuilds
    /// stay free ([`crate::rebuilder::room_for_worker`]).
    fn tick(&mut self) {
        self.reap_dead();
        let naptime = naptime();
        // The slots in use, read once a tick, when a spawn is due:
        // a worker registered but not started is not shown yet.
        let mut in_use: Option<crate::rebuilder::Slots> = None;

        for dboid in discover_databases(&mut self.discovery, naptime)
        {
            if self.workers.contains_key(&dboid) {
                continue;
            }
            if self.respawn_cooldown.should_skip(dboid, naptime) {
                continue;
            }
            if worker_lock_held_for(dboid) {
                continue;
            }
            let reserve = crate::gucs::MAX_REBUILD_WORKERS.get();
            let used = *in_use.get_or_insert_with(|| {
                let starting =
                    self.workers
                        .values()
                        .filter(|handle| {
                            matches!(
                            handle.pid(),
                            Err(BackgroundWorkerStatus::NotYetStarted)
                        )
                        })
                        .count() as i64;

                let mut slots =
                    crate::rebuilder::background_workers_in_use();
                slots.others += starting;

                slots
            });
            if !crate::rebuilder::room_for_worker(
                used,
                reserve,
                crate::pg::max_worker_processes(),
            ) {
                if !self.short_warned {
                    self.short_warned = true;
                    warning!(
                        "pg_cubelet launcher: database {dboid}, and \
                         any after it, gets no worker: background \
                         workers use {} of max_worker_processes {}, \
                         and {} slots are kept for stale rebuilds \
                         (cubelet.max_rebuild_workers, or more \
                         while more run); \
                         raise max_worker_processes or lower \
                         cubelet.max_rebuild_workers (SELECT * FROM \
                         cubelet.doctor() checks the slots)",
                        used.others + used.rebuilds,
                        crate::pg::max_worker_processes(),
                        used.rebuilds.max(i64::from(reserve))
                    );
                }
                break;
            }
            match spawn_worker(dboid) {
                Ok(handle) => {
                    self.short_warned = false;
                    in_use = Some(crate::rebuilder::Slots {
                        others: used.others + 1,
                        ..used
                    });
                    self.respawn_cooldown.record_spawn(dboid);
                    self.workers.insert(dboid, handle);
                }
                Err(()) if !self.short_warned => {
                    self.short_warned = true;
                    warning!(
                        "pg_cubelet launcher: no free background \
                         worker slot for database {dboid}'s worker: \
                         other processes use max_worker_processes; \
                         retried next tick; raise it (SELECT * FROM \
                         cubelet.doctor() checks the slots)"
                    );
                }
                Err(()) => {}
            }
        }
    }

    fn reap_dead(&mut self) {
        let respawn_cooldown = &mut self.respawn_cooldown;
        self.workers.retain(|dboid, handle| {
            let alive = !matches!(
                handle.pid(),
                Err(BackgroundWorkerStatus::Stopped
                    | BackgroundWorkerStatus::PostmasterDied)
            );
            if !alive {
                respawn_cooldown.record_exit(*dboid);
            }
            alive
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
    // SPI needs a database (module docs).
    BackgroundWorker::connect_worker_to_spi(Some("postgres"), None);
    // `postgres`'s owner may set its search_path: the launcher runs
    // as superuser.
    BackgroundWorker::transaction(pin_search_path);

    let mut launcher = Launcher::new();
    // Held while enabled: `cubelet.doctor()` reads it as "maintenance
    // will run" (worker locks come and go with idle exits).
    let mut holds_liveness_lock = false;

    loop {
        if worker_enabled() {
            if !holds_liveness_lock {
                holds_liveness_lock = BackgroundWorker::transaction(
                    std::panic::AssertUnwindSafe(
                        try_take_launcher_liveness_lock,
                    ),
                );
            }
            BackgroundWorker::transaction(
                std::panic::AssertUnwindSafe(|| launcher.tick()),
            );
        } else if holds_liveness_lock {
            BackgroundWorker::transaction(
                std::panic::AssertUnwindSafe(
                    release_launcher_liveness_lock,
                ),
            );
            holds_liveness_lock = false;
        }
        if !BackgroundWorker::wait_latch(Some(naptime())) {
            break;
        }
        if BackgroundWorker::sighup_received() {
            crate::pg::reload_config();
        }
    }
}

/// Takes the launcher lock. `try_`: whoever holds it (a test) must
/// not stall the loop; retried next tick. Never re-taken while held:
/// session locks stack, and the release drops one.
fn try_take_launcher_liveness_lock() -> bool {
    Spi::get_one_with_args::<bool>(
        "SELECT pg_catalog.pg_try_advisory_lock($1, 0)",
        &[LAUNCHER_LOCK_MAGIC.into()],
    )
    .expect("pg_cubelet: launcher liveness lock attempt failed")
    .expect("pg_cubelet: pg_try_advisory_lock unexpectedly NULL")
}

/// Releases the launcher lock when `cubelet.worker_enabled` goes off,
/// so `cubelet.doctor()` sees it at once; the launcher keeps running
/// until shutdown.
fn release_launcher_liveness_lock() {
    Spi::run_with_args(
        "SELECT pg_catalog.pg_advisory_unlock($1, 0)",
        &[LAUNCHER_LOCK_MAGIC.into()],
    )
    .expect("pg_cubelet: launcher liveness lock release failed");
}

/// Rounds between checks that the extension is still installed (a
/// catalog query; `worker_enabled` is a GUC read and checked every
/// round, and the version by [`VersionGuard`]).
const EXTENSION_CHECK_EVERY_ROUNDS: u64 = 30;

/// Waits `duration` on the latch, serving SIGHUP. `false`: the
/// postmaster died or SIGTERM arrived.
fn pause(duration: Duration) -> bool {
    if !BackgroundWorker::wait_latch(Some(duration)) {
        return false;
    }
    if BackgroundWorker::sighup_received() {
        crate::pg::reload_config();
    }

    true
}

/// Pins the session's `search_path`: statements run as a table's
/// owner (`crate::top_level`) fire event triggers, which must not
/// resolve names in a schema that owner controls.
pub(crate) fn pin_search_path() {
    Spi::run("SET search_path = pg_catalog, pg_temp")
        .expect("pg_cubelet: pinning the worker's search_path");
}

/// One round, `None` if the guard skipped it. Concurrent rebuilds
/// (`cubelet.maintain_concurrently`) run after its transaction,
/// then, in both modes, the drops of dead copies and the stale pass
/// (`cubelet.auto_reindex`), whose rebuild runs in a background
/// worker of its own (`crate::rebuilder`); the round leaves that
/// one's table alone. The count is the work done or waiting, which
/// keeps the worker from an idle exit.
fn round(
    version_guard: &mut VersionGuard,
    rebuilds: &mut StaleRebuilds,
) -> Option<u32> {
    rebuilds.reap();
    let busy = BackgroundWorker::transaction(
        std::panic::AssertUnwindSafe(|| rebuilds.busy_tables()),
    );
    let concurrently = crate::gucs::MAINTAIN_CONCURRENTLY.get();
    let mut reindexed = if concurrently {
        let due = BackgroundWorker::transaction(
            std::panic::AssertUnwindSafe(|| {
                guarded(
                    version_guard,
                    env!("CARGO_PKG_VERSION"),
                    || crate::maintain::due_round(&busy),
                )
            }),
        )?;

        crate::maintain::rebuild_all(due)
    } else {
        BackgroundWorker::transaction(std::panic::AssertUnwindSafe(
            || {
                guarded(
                    version_guard,
                    env!("CARGO_PKG_VERSION"),
                    || crate::maintain::run_round(&busy),
                )
            },
        ))?
    };
    // Before the stale pass: a replaced index has no copy of its
    // name to find any more.
    crate::maintain::drop_dead_copies(&busy);
    reindexed += BackgroundWorker::transaction(
        std::panic::AssertUnwindSafe(|| rebuilds.pass()),
    );

    Some(reindexed)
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

/// Makes Postgres's `die` the SIGTERM handler, as a client backend
/// has: pgrx's only sets a flag, which a REINDEX never reads. The
/// next interrupt check then ends the process (FATAL), its
/// transaction aborted.
pub(crate) fn use_backend_die() {
    // SAFETY: `die` is the handler Postgres gives a backend.
    unsafe {
        pg_sys::pqsignal_be(
            pg_sys::SIGTERM as i32,
            Some(backend_die),
        );
    }
}

/// [`round`] with [`use_backend_die`]: pgrx's handler sets a flag
/// read between rounds, so a shutdown waited out a REINDEX.
/// `Break`: a SIGTERM came before the handler change.
fn interruptible_round(
    version_guard: &mut VersionGuard,
    rebuilds: &mut StaleRebuilds,
) -> ControlFlow<(), Option<u32>> {
    use_backend_die();
    // A SIGTERM before the handler change set only pgrx's flag.
    if BackgroundWorker::sigterm_received() {
        return ControlFlow::Break(());
    }
    let reindexed = round(version_guard, rebuilds);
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

    let ready = BackgroundWorker::transaction(
        std::panic::AssertUnwindSafe(|| {
            pin_search_path();
            try_take_singleton_lock() && extension_ready()
        }),
    );
    if !ready {
        return;
    }

    let mut version_guard = VersionGuard::new();
    let mut rebuilds = StaleRebuilds::new();
    let mut idle_rounds = 0u32;
    let mut round_num: u64 = 0;

    loop {
        // Every round: a disabled worker or a dropped extension must
        // not wait for the idle exit.
        if !worker_enabled() {
            log!(
                "pg_cubelet worker: cubelet.worker_enabled is now \
                 off — exiting"
            );
            rebuilds.terminate();
            break;
        }
        round_num += 1;
        if round_num.is_multiple_of(EXTENSION_CHECK_EVERY_ROUNDS)
            && !BackgroundWorker::transaction(
                std::panic::AssertUnwindSafe(extension_ready),
            )
        {
            rebuilds.terminate();
            break;
        }

        // Guard first: a skipped round is not idle, so the worker
        // stays up and resumes once the versions agree.
        let ControlFlow::Continue(reindexed) =
            interruptible_round(&mut version_guard, &mut rebuilds)
        else {
            log!("pg_cubelet worker: SIGTERM received — exiting");
            break;
        };
        if let Some(reindexed) = reindexed {
            idle_rounds = if reindexed > 0 {
                0
            } else {
                idle_rounds + 1
            };
            if idle_rounds >= IDLE_EXIT_ROUNDS {
                break;
            }
        }
        if !pause(naptime()) {
            break;
        }
    }
}

/// One round in database `arg`, then exit: runs the worker's round,
/// concurrent rebuilds included, while the test cluster keeps the
/// launcher off ([`start_test_round`]). It waits for its stale
/// rebuild's child, unless its `bgw_extra` says `detach`
/// ([`start_detached_test_round`]).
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
    BackgroundWorker::transaction(pin_search_path);

    let mut rebuilds = StaleRebuilds::new();
    match interruptible_round(&mut VersionGuard::new(), &mut rebuilds)
    {
        ControlFlow::Continue(Some(_)) => {}
        ControlFlow::Continue(None) => warning!(
            "pg_cubelet test round: the version guard skipped it"
        ),
        ControlFlow::Break(()) => warning!(
            "pg_cubelet test round: SIGTERM before the round"
        ),
    }
    if BackgroundWorker::get_extra() != "detach" {
        rebuilds.wait();
    }
}

/// Starts [`pg_cubelet_test_round_main`] in `dboid`, reporting to
/// this backend.
#[cfg(feature = "pg_test")]
pub(crate) fn start_test_round(
    dboid: pg_sys::Oid
) -> DynamicBackgroundWorker {
    test_round(dboid, "")
}

/// [`start_test_round`] whose round ends without waiting for its
/// stale rebuild's child.
#[cfg(feature = "pg_test")]
pub(crate) fn start_detached_test_round(
    dboid: pg_sys::Oid
) -> DynamicBackgroundWorker {
    test_round(dboid, "detach")
}

#[cfg(feature = "pg_test")]
fn test_round(
    dboid: pg_sys::Oid,
    extra: &str,
) -> DynamicBackgroundWorker {
    BackgroundWorkerBuilder::new("pg_cubelet test round")
        .set_function("pg_cubelet_test_round_main")
        .set_library("pg_cubelet")
        .enable_spi_access()
        .set_restart_time(None)
        .set_argument(Some(pg_sys::Datum::from(dboid)))
        .set_extra(extra)
        // SAFETY: a backend global, set at startup.
        .set_notify_pid(unsafe { pg_sys::MyProcPid })
        .load_dynamic()
        .expect("pg_cubelet: no slot for the test round's worker")
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn gating_fn_only_registers_when_preloading() {
        assert!(should_register_launcher(true));
        assert!(!should_register_launcher(false));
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
                "pg_cubelet worker 0.9.0 idle: extension is 0.9.1 — \
                 restart Postgres to load the new worker"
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

    #[test]
    fn version_guard_leaves_a_missing_extension_row_to_the_presence_check()
     {
        let mut guard = VersionGuard::new();
        assert_eq!(guard.decide("0.9.0", None), Verdict::Run);

        // ...and forgets an idle state it was in.
        assert!(matches!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(Some(_))
        ));
        assert_eq!(guard.decide("0.9.0", None), Verdict::Run);
        assert!(matches!(
            guard.decide("0.9.0", Some("0.9.1")),
            Verdict::Skip(Some(_))
        ));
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
    fn respawn_cooldown_skips_then_resumes_after_ttl_or_a_fresh_spawn()
     {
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

        cooldown.record_spawn(dboid);
        assert!(
            !cooldown.should_skip(dboid, Duration::from_secs(3600))
        );

        // An unrelated database was never in cooldown to begin with.
        let other = pg_sys::Oid::from(16_385u32);
        assert!(
            !cooldown.should_skip(other, Duration::from_secs(3600))
        );
    }
}
