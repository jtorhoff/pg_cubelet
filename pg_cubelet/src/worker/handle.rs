//! The handle of a dynamic background worker. pgrx's own frees no
//! memory, which a launcher that spawns for months would leak, and
//! its builder cannot ask for `BGWORKER_INTERRUPTIBLE`.

use std::ptr::NonNull;

use pgrx::{
    PgMemoryContexts,
    bgworkers::{BackgroundWorkerBuilder, BackgroundWorkerStatus},
    pg_sys,
};

/// A worker this process registered. Dropping it leaves the worker
/// running.
pub(crate) struct WorkerHandle(
    NonNull<pg_sys::BackgroundWorkerHandle>,
);

impl WorkerHandle {
    /// Registers `worker`; `None` without a free slot
    /// (`max_worker_processes`).
    ///
    /// Interruptible: Postgres ends it, as it does autovacuum, for a
    /// `DROP DATABASE`, `ALTER DATABASE .. RENAME` or `SET
    /// TABLESPACE` of its database, or a `CREATE DATABASE` from it.
    /// Otherwise these fail while a worker is there.
    pub(super) fn register(
        worker: &BackgroundWorkerBuilder
    ) -> Option<Self> {
        let mut worker = pg_sys::BackgroundWorker::from(worker);
        worker.bgw_flags |= pg_sys::BGWORKER_INTERRUPTIBLE as i32;
        let mut handle = std::ptr::null_mut();
        // SAFETY: a whole registration. Its handle is allocated in
        // the context switched to, which outlives the launcher's
        // transactions, until `drop`.
        let is_registered = unsafe {
            PgMemoryContexts::TopMemoryContext.switch_to(|_| {
                pg_sys::RegisterDynamicBackgroundWorker(
                    &mut worker,
                    &mut handle,
                )
            })
        };

        NonNull::new(handle).filter(|_| is_registered).map(Self)
    }

    /// The running worker's pid, else what became of it.
    pub(crate) fn pid(&self) -> Result<i32, BackgroundWorkerStatus> {
        let mut pid = 0;
        // SAFETY: the handle lives as long as `self`.
        let status = unsafe {
            pg_sys::GetBackgroundWorkerPid(self.0.as_ptr(), &mut pid)
        };

        started(status, pid)
    }

    /// Whether the worker has exited.
    pub(super) fn has_exited(&self) -> bool {
        matches!(
            self.pid(),
            Err(BackgroundWorkerStatus::Stopped
                | BackgroundWorkerStatus::PostmasterDied)
        )
    }

    /// Waits until the worker has started; its pid. Only for one
    /// that notifies this process.
    #[cfg(feature = "pg_test")]
    pub(crate) fn wait_for_startup(
        &self
    ) -> Result<i32, BackgroundWorkerStatus> {
        let mut pid = 0;
        // SAFETY: as in `pid`.
        let status = unsafe {
            pg_sys::WaitForBackgroundWorkerStartup(
                self.0.as_ptr(),
                &mut pid,
            )
        };

        started(status, pid)
    }

    /// Has the postmaster end the worker with a SIGTERM.
    #[cfg(feature = "pg_test")]
    pub(crate) fn terminate(&self) -> &Self {
        // SAFETY: as in `pid`.
        unsafe { pg_sys::TerminateBackgroundWorker(self.0.as_ptr()) };

        self
    }

    /// Waits until the worker has exited. Only for one that notifies
    /// this process.
    #[cfg(feature = "pg_test")]
    pub(crate) fn wait_for_shutdown(
        &self
    ) -> Result<(), BackgroundWorkerStatus> {
        // SAFETY: as in `pid`.
        let status = unsafe {
            pg_sys::WaitForBackgroundWorkerShutdown(self.0.as_ptr())
        };

        match status.into() {
            BackgroundWorkerStatus::Stopped => Ok(()),
            status => Err(status),
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        // SAFETY: `register`'s allocation, which nothing else frees.
        unsafe { pg_sys::pfree(self.0.as_ptr().cast()) }
    }
}

fn started(
    status: pg_sys::BgwHandleStatus::Type,
    pid: i32,
) -> Result<i32, BackgroundWorkerStatus> {
    match status.into() {
        BackgroundWorkerStatus::Started => Ok(pid),
        status => Err(status),
    }
}
