// Fixtures and helpers the `#[pg_test]` files share.

/// Opens a `cubelet` index for a test, by OID.
fn open_index_oid(
    oid: pg_sys::Oid
) -> crate::engine::buffer::OpenIndex {
    crate::engine::buffer::OpenIndex::open(
        oid,
        pg_sys::AccessShareLock as pg_sys::LOCKMODE,
    )
    .expect("a cubelet index")
}

use std::sync::Mutex;

use pgrx::{pg_sys::submodules::panic::CaughtError, prelude::*};

/// Extracts the message text of a `CaughtError`, regardless of
/// which variant it came from (an `error!()`, a raw Postgres
/// error, or a Rust panic).
fn error_message(caught: CaughtError) -> String {
    match caught {
        CaughtError::PostgresError(e)
        | CaughtError::ErrorReport(e) => e.message().to_string(),
        CaughtError::RustPanic { ereport, .. } => {
            ereport.message().to_string()
        }
    }
}

/// One report `emit_log_hook` saw.
struct LogReport {
    elevel: i32,
    message: String,
    detail: String,
    hint: String,
}

/// Installs a temporary `emit_log_hook` for the duration of `f`
/// and returns every report raised inside it — unlike an
/// `error!()`, a `WARNING` or `NOTICE` leaves no trace in `Spi`'s
/// own return value.
fn capture_reports<T>(f: impl FnOnce() -> T) -> (T, Vec<LogReport>) {
    static CAPTURED: Mutex<Vec<LogReport>> = Mutex::new(Vec::new());

    unsafe extern "C-unwind" fn hook(edata: *mut pg_sys::ErrorData) {
        let text = |p: *const std::ffi::c_char| {
            if p.is_null() {
                String::new()
            } else {
                // SAFETY: Postgres's NUL-terminated report text.
                unsafe { std::ffi::CStr::from_ptr(p) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        // SAFETY: the report Postgres is emitting.
        let edata = unsafe { &*edata };
        let report = LogReport {
            elevel: edata.elevel,
            message: text(edata.message),
            detail: text(edata.detail),
            hint: text(edata.hint),
        };
        CAPTURED
            .lock()
            .expect("captured lock poisoned")
            .push(report);
    }

    CAPTURED.lock().expect("captured lock poisoned").clear();
    /// Puts the previous hook back, on an ERROR too.
    struct Restore(pg_sys::emit_log_hook_type);
    impl Drop for Restore {
        fn drop(&mut self) {
            // SAFETY: a backend global, on this thread.
            unsafe { pg_sys::emit_log_hook = self.0 };
        }
    }
    // SAFETY: a backend global, on this thread.
    let restore = Restore(unsafe { pg_sys::emit_log_hook });
    // SAFETY: as above.
    unsafe { pg_sys::emit_log_hook = Some(hook) };
    let result = f();
    drop(restore);
    let reports = std::mem::take(
        &mut *CAPTURED.lock().expect("captured lock poisoned"),
    );
    (result, reports)
}

/// The messages of the reports at `elevel` raised inside `f`.
fn capture_level<T>(
    elevel: u32,
    f: impl FnOnce() -> T,
) -> (T, Vec<String>) {
    let (result, reports) = capture_reports(f);
    let messages = reports
        .into_iter()
        .filter(|r| r.elevel == elevel as i32)
        .map(|r| r.message)
        .collect();
    (result, messages)
}

/// The `WARNING`s raised inside `f` (e.g. the planner's REINDEX
/// warning).
fn capture_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    capture_level(pg_sys::WARNING, f)
}

/// Like [`capture_warnings`], but for `NOTICE`s — used by
/// `am_scan_filters_rolled_back_tid_via_mvcc` to read a value
/// (the ghost row's `ctid`) back out of a `plpgsql`
/// `EXCEPTION` block whose subtransaction rolls back before
/// the block returns: `RAISE NOTICE` itself isn't undone by
/// that rollback (it already fired), unlike anything the
/// block wrote to a table. Plain `SAVEPOINT`/`ROLLBACK TO
/// SAVEPOINT` aren't usable here — `Spi::run` rejects
/// transaction-control statements (`SpiError::Transaction`) —
/// so `plpgsql`'s own implicit subtransaction (around `BEGIN
/// ... EXCEPTION ... END`) is the only way to get this same
/// rollback shape from a single `Spi::run` call.
fn capture_notices<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    capture_level(pg_sys::NOTICE, f)
}

fn create_extension_vector() {
    Spi::run("CREATE EXTENSION IF NOT EXISTS vector")
        .expect("create extension vector");
}

/// A caught Postgres ERROR: message, HINT and SQLSTATE.
#[derive(Debug)]
struct SqlError {
    message: String,
    hint: Option<String>,
    sqlstate: String,
}

/// Runs `f` in a subtransaction that is always rolled back and
/// returns the ERROR it raised
/// (like [`run_in_subtransaction_expecting_error`], but with
/// SQLSTATE, DETAIL and HINT). Not a bare `PgTryBuilder`: that
/// catches the error but opens no subtransaction, so the rest of
/// the test's transaction is unusable for further SQL.
fn error_of(f: impl FnOnce() + std::panic::UnwindSafe) -> SqlError {
    let caught = crate::guard::rolled_back_caught(f).expect_err(
        "expected the statement to raise an ERROR, but it succeeded",
    );
    SqlError {
        message: caught.message,
        hint: caught.hint,
        sqlstate: crate::guard::sqlstate(caught.code),
    }
}

/// The ERROR `sql` raises (rolled back afterwards).
fn sql_error(sql: &str) -> SqlError {
    error_of(|| {
        Spi::run(sql).expect(
            "statement should raise a Postgres ERROR, not an \
             SpiError",
        );
    })
}

/// Asserts the SQLSTATE and that the message contains every part.
fn assert_sql_error(
    error: &SqlError,
    sqlstate: &str,
    message_parts: &[&str],
) {
    assert_eq!(error.sqlstate, sqlstate, "wrong SQLSTATE: {error:?}");
    for part in message_parts {
        assert!(
            error.message.contains(part),
            "message lacks {part:?}: {error:?}"
        );
    }
}

fn assert_sql_hint(
    error: &SqlError,
    part: &str,
) {
    let hint = error.hint.as_deref().unwrap_or_default();
    assert!(hint.contains(part), "hint lacks {part:?}: {error:?}");
}

fn run_sql(sql: &str) {
    Spi::run(sql).unwrap_or_else(|e| panic!("{sql}: {e:?}"));
}

/// `cubelet._install_opclasses` only creates the AM's opclasses
/// once pgvector is actually present (`opclass::install_opclasses`'s
/// rustdoc — it's a `WARNING`-and-skip no-op at `CREATE EXTENSION
/// pg_cubelet` time otherwise, unlike this test binary's shared,
/// one-time extension bootstrap, which necessarily runs before
/// any test's own `CREATE EXTENSION vector`). Every test that
/// runs `CREATE INDEX ... USING cubelet` must therefore install
/// them itself, same as a real deployment's remedy — ordinarily
/// harmless to repeat per test since each `#[pg_test]` rolls back
/// its whole transaction, undoing both this and
/// `create_extension_vector`'s `CREATE EXTENSION vector`.
///
/// Tolerates the opclasses already being permanently (not
/// rolled-back) installed — via a `DO` block's own
/// `EXCEPTION`, not a Rust-level `PgTryBuilder` (see
/// [`error_of`] on why: catching a
/// DDL error that way leaves the rest of THIS transaction
/// unusable for further SQL, empirically confirmed
/// elsewhere in this file, whereas a PL/pgSQL `EXCEPTION` clause
/// opens its own internal subtransaction and doesn't poison
/// the caller). The one test that can trigger this:
/// `am_vacuum_after_tail_delete_keeps_scans_working`'s
/// `dblink` connection genuinely commits its own
/// opclass install (needed so a SEPARATE, real connection can see
/// it), unlike every other test's own call here.
fn install_am_opclasses() {
    create_extension_vector();
    Spi::run(
        "DO $pv$ BEGIN PERFORM cubelet._install_opclasses(); \
         EXCEPTION WHEN duplicate_object THEN NULL; END $pv$",
    )
    .expect("install pg_cubelet am opclasses");
}

/// `id::text -> "block:offset"` for every row of `table`: the
/// TIDs that actually exist.
fn ctid_map(
    table: &str
) -> std::collections::HashMap<String, String> {
    Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT
                            id::TEXT AS id,
                            ctid::TEXT AS ctid
                        FROM {table}
                    "#
                ),
                None,
                &[],
            )
            .expect("select ctids")
            .map(|row| {
                let id = row
                    .get_by_name::<String, _>("id")
                    .expect("get id")
                    .expect("id NOT NULL");
                let ctid = row
                    .get_by_name::<String, _>("ctid")
                    .expect("get ctid")
                    .expect("ctid NOT NULL");
                (id, ctid_to_id(&ctid))
            })
            .collect()
    })
}

/// Postgres's `"(block,offset)"` `tid` text form as
/// `"block:offset"`.
fn ctid_to_id(raw: &str) -> String {
    raw.trim_start_matches('(')
        .trim_end_matches(')')
        .replace(',', ":")
}

/// The `EXPLAIN` plan of `sql`, one `String` per output line.
fn explain_lines(sql: &str) -> Vec<String> {
    Spi::connect(|client| {
        client
            .select(&format!("EXPLAIN {sql}"), None, &[])
            .expect("explain")
            .map(|row| {
                row.get_by_name::<String, _>("QUERY PLAN")
                    .expect("get QUERY PLAN")
                    .expect("QUERY PLAN is NOT NULL")
            })
            .collect()
    })
}

/// A `[f_1,...,f_dim]` pgvector text literal, `{:.6}`-formatted
/// so the generated SQL never depends on `f32::Display`'s
/// exact (unspecified, can vary across Rust versions)
/// formatting choices.
fn vector_literal(v: &[f32]) -> String {
    let parts: Vec<String> =
        v.iter().map(|x| format!("{x:.6}")).collect();
    format!("[{}]", parts.join(","))
}

/// `n` vectors of `dim` dimensions, clustered around `n_clusters`
/// random centers with small jitter — an "easy" synthetic
/// dataset (well- separated clusters), generated entirely
/// from `crate::engine::rng::SplitMix64::new(seed)` so the
/// whole fixture is reproducible independent of Postgres's
/// own `random()`/`setseed()`.
fn deterministic_clustered_vectors(
    seed: u64,
    n: usize,
    dim: usize,
    n_clusters: usize,
) -> Vec<Vec<f32>> {
    let mut rng = crate::engine::rng::SplitMix64::new(seed);
    let centers: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| {
            (0..dim).map(|_| rng.next_f32() * 20.0 - 10.0).collect()
        })
        .collect();
    (0..n)
        .map(|i| {
            let center = &centers[i % n_clusters];
            center
                .iter()
                .map(|&c| c + (rng.next_f32() - 0.5) * 0.5)
                .collect()
        })
        .collect()
}

/// Bulk-inserts `(1-based row id, vector)` pairs into `table(id,
/// embedding)` as one multi-row `INSERT` — far fewer SPI round
/// trips than one `INSERT` per row for a 10k-row fixture.
fn bulk_insert_vectors(
    table: &str,
    vectors: &[Vec<f32>],
) {
    let mut sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors.iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector)",
            i + 1,
            vector_literal(v)
        ));
    }
    Spi::run(&sql).expect("bulk insert vectors");
}

/// The `id`s of `table`'s `k` nearest neighbors of `query` by
/// `<->`, forcing (`cubelet.am_enabled = off`) or allowing
/// (`on`) the pg_cubelet-AM index to serve the plan — `exact
/// = true` is this fixture's brute-force ground truth (a real
/// seqscan+sort over pgvector's own operator, not a
/// second, independent distance implementation), `exact = false`
/// is whatever the AM under test actually returns.
fn nearest_ids(
    table: &str,
    query: &[f32],
    k: usize,
    exact: bool,
) -> Vec<i64> {
    // A tiny test table can be cheaper to seqscan than to pay the
    // pg_cubelet AM's constant startup-cost estimate —
    // `enable_seqscan` (not just `cubelet.am_enabled`) forces the
    // intended path either way, so a small fixture doesn't
    // silently exercise the wrong code path in either direction.
    Spi::run(if exact {
        "SET enable_seqscan = on"
    } else {
        "SET enable_seqscan = OFF"
    })
    .expect("set enable_seqscan");
    Spi::run(if exact {
        "SET cubelet.am_enabled = OFF"
    } else {
        "SET cubelet.am_enabled = on"
    })
    .expect("set cubelet.am_enabled");
    let ids = Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT id
                        FROM {table}
                        ORDER BY embedding <-> '{}'::VECTOR
                        LIMIT {k}
                    "#,
                    vector_literal(query)
                ),
                None,
                &[],
            )
            .expect("nearest_ids query")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("restore cubelet.am_enabled");
    ids
}

/// Runs `sql` (a statement expected to FAIL) inside a plpgsql
/// `DO` block and asserts the raised message contains `needle`.
/// plpgsql's `EXCEPTION` clause runs the block body in its own
/// subtransaction, so — unlike a Rust-side `PgTryBuilder` catch
/// of a DDL error (see `install_am_opclasses`' rustdoc on
/// transaction poisoning) — the caller's transaction stays fully
/// usable afterward, letting one test assert several DDL failures
/// in sequence. The sentinel `RAISE EXCEPTION` (errcode
/// `raise_exception`, which no real DDL failure uses)
/// distinguishes "didn't error at all" from "errored wrong".
fn expect_ddl_error(
    sql: &str,
    needle: &str,
) {
    // The needle may sit in the message or the HINT.
    Spi::run(&format!(
        "DO $pg_cubelet_ddl$ DECLARE hint text; BEGIN {sql}; RAISE \
         EXCEPTION 'pg_cubelet-test: statement did not error'; \
         EXCEPTION WHEN raise_exception THEN RAISE; WHEN others \
         THEN GET STACKED DIAGNOSTICS hint = PG_EXCEPTION_HINT; IF \
         position($pg_cubelet_needle${needle}$pg_cubelet_needle$ IN \
         SQLERRM || ' ' || coalesce(hint, '')) = 0 THEN RAISE; END \
         IF; END $pg_cubelet_ddl$"
    ))
    .unwrap_or_else(|e| {
        panic!("DDL error assertion failed for `{sql}`: {e}")
    });
}

/// `cubelet.last_scan_mode()` — which local scan path the most
/// recent scan in this backend ran ('none'/'flat'/'h'/'l').
fn last_scan_mode() -> String {
    Spi::get_one::<String>("SELECT cubelet.last_scan_mode()")
        .expect("last_scan_mode query")
        .expect("last_scan_mode is never NULL")
}

/// Bulk-inserts `(1-based id, vector, tenant)` rows into
/// `table(id, embedding, tenant)`; `tenant_sql(i)` produces row
/// `i`'s tenant column as a ready SQL literal (`"7"`,
/// `"'t-7'"`, `"NULL"`).
fn bulk_insert_vectors_with_tenant(
    table: &str,
    vectors: &[Vec<f32>],
    tenant_sql: impl Fn(usize) -> String,
) {
    let mut sql = format!(
        "INSERT INTO {table} (id, embedding, tenant) VALUES "
    );
    for (i, v) in vectors.iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector, {})",
            i + 1,
            vector_literal(v),
            tenant_sql(i)
        ));
    }
    Spi::run(&sql).expect("bulk insert vectors with tenant");
}

/// [`nearest_ids`]'s filtered sibling: the `id`s of `table`'s `k`
/// nearest neighbors of `query` among rows satisfying `where_sql`
/// — `exact = true` is the brute-force seqscan ground truth,
/// `exact = false` the pg_cubelet-AM index path (which the caller
/// should EXPLAIN-gate via [`assert_filtered_plan_uses_index`] at
/// least once per fixture).
fn filtered_nearest_ids(
    table: &str,
    where_sql: &str,
    query: &[f32],
    k: usize,
    exact: bool,
) -> Vec<i64> {
    Spi::run(if exact {
        "SET enable_seqscan = on"
    } else {
        "SET enable_seqscan = OFF"
    })
    .expect("set enable_seqscan");
    Spi::run(if exact {
        "SET cubelet.am_enabled = OFF"
    } else {
        "SET cubelet.am_enabled = on"
    })
    .expect("set cubelet.am_enabled");
    let ids = Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT id
                        FROM {table}
                        WHERE
                            {where_sql}
                        ORDER BY embedding <-> '{}'::VECTOR
                        LIMIT {k}
                    "#,
                    vector_literal(query)
                ),
                None,
                &[],
            )
            .expect("filtered_nearest_ids query")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("restore cubelet.am_enabled");
    ids
}

/// EXPLAIN-gates a filtered query: the plan must be an index scan
/// over `index_name` with the filter pushed down as an `Index
/// Cond` (the whole point of filter pushdown — a filter the
/// executor applies post-hoc is pgvector's exact disease).
fn assert_filtered_plan_uses_index(
    table: &str,
    where_sql: &str,
    query: &[f32],
    k: usize,
) {
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            WHERE
                {where_sql}
            ORDER BY embedding <-> '{}'::VECTOR
            LIMIT {k}
        "#,
        vector_literal(query)
    ))
    .join("\n");
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "plan must use the pg_cubelet index: {plan}"
    );
    assert!(
        plan.contains("Index Cond"),
        "the filter qual must be pushed into the index scan, not \
         post-filtered: {plan}"
    );
}

/// Uniform-random (unclustered) vectors — deliberately NOT
/// [`deterministic_clustered_vectors`]'s tight generator
/// clusters. Tried that first (with `tenant` correlated to
/// cluster, matching every other filtered test here) and,
/// empirically, no amount of re-tuning cluster overlap kept
/// recall off the 1.0 ceiling past a ~5% probe fraction: the
/// ~40x intra/inter-cluster gap means a query's true top-k always
/// lands in its own generator cluster, which any `nprobe` >=
/// a handful already ranks first. Real IVF corpora don't get
/// this shortcut — a genuine high-dimensional embedding's
/// true top-k spreads across a nontrivial fraction of nearby
/// Voronoi cells (the C1 sweep's actual 0.833-at-12.6%
/// -scanned / 0.967-at-50%-scanned curve) — and unclustered
/// random vectors reproduce that same "no shortcut" property
/// at unit-test scale: no cluster structure for k-means to
/// exploit, so measured recall below genuinely tracks the
/// probed fraction instead of stepping straight to
/// 1.0 (confirmed by the diagnostic sweep that produced this
/// fixture's parameters: 0.01->0.30, 0.05->0.56, 0.1->0.71,
/// 0.2->0.93, 0.5->1.0).
fn uniform_random_vectors(
    seed: u64,
    n: usize,
    dim: usize,
) -> Vec<Vec<f32>> {
    let mut rng = crate::engine::rng::SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            (0..dim).map(|_| rng.next_f32() * 20.0 - 10.0).collect()
        })
        .collect()
}

const SEPARATION_768D: f32 = 0.4;
const SEPARATION_128D: f32 = 0.57;

struct GaussianNoise(crate::engine::rng::SplitMix64);

impl GaussianNoise {
    fn next(&mut self) -> f32 {
        let u1 = self.0.next_f32().max(1e-7);
        let u2 = self.0.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

/// `n` points of a Gaussian mixture: `components` blobs of unit
/// noise around centers drawn from N(0, separation^2), point
/// `i` in blob `i % components`.
fn gaussian_mixture(
    seed: u64,
    n: usize,
    dim: usize,
    components: usize,
    separation: f32,
) -> Vec<Vec<f32>> {
    let mut noise =
        GaussianNoise(crate::engine::rng::SplitMix64::new(seed));
    let centers: Vec<Vec<f32>> = (0..components)
        .map(|_| {
            (0..dim).map(|_| noise.next() * separation).collect()
        })
        .collect();
    (0..n)
        .map(|i| {
            centers[i % components]
                .iter()
                .map(|&c| c + noise.next())
                .collect()
        })
        .collect()
}

/// Inserts `(id, embedding, extra...)` rows 250 at a time: a
/// 768-d row is 7 KB of text.
fn insert_in_chunks(
    table: &str,
    columns: &str,
    vectors: &[Vec<f32>],
    extra: impl Fn(usize) -> String,
) {
    for (chunk_no, chunk) in vectors.chunks(250).enumerate() {
        let rows: Vec<String> = chunk
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let row = chunk_no * 250 + i;
                format!(
                    "({}, '{}'::vector{})",
                    row + 1,
                    vector_literal(v),
                    extra(row)
                )
            })
            .collect();
        Spi::run(&format!(
            "INSERT INTO {table} ({columns}) VALUES {}",
            rows.join(",")
        ))
        .expect("insert chunk");
    }
}

fn index_meta(index_name: &str) -> crate::engine::metapage::MetaPage {
    let oid = Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{index_name}'::REGCLASS::OID"
    ))
    .expect("index oid query")
    .expect("index oid not null");
    {
        let index_open = open_index_oid(oid);
        let index = index_open.index();
        let meta = crate::engine::metapage::read(index);
        drop(index_open);
        meta
    }
}

/// `cubelet.last_scan_stats()`: `(batches, rescored, capped)` of
/// this backend's most recent index scan.
fn last_scan_stats() -> (i32, i64, bool) {
    let (batches, rescored, capped) =
        Spi::get_three::<i32, i64, bool>(
            r#"
                SELECT
                    batches,
                    rescored,
                    capped
                FROM cubelet.last_scan_stats()
            "#,
        )
        .expect("last_scan_stats query");
    (
        batches.expect("batches is never NULL"),
        rescored.expect("rescored is never NULL"),
        capped.expect("capped is never NULL"),
    )
}

fn set_iterative_scan(mode: &str) {
    Spi::run(&format!("SET cubelet.iterative_scan = '{mode}'"))
        .expect("set iterative_scan");
}

/// Back to the boot value (`auto`).
fn reset_iterative_scan() {
    Spi::run("RESET cubelet.iterative_scan")
        .expect("reset iterative_scan");
}

/// `(id, distance)` rows of `SELECT .. WHERE where_sql ORDER BY
/// embedding <-> query LIMIT k`: the pg_cubelet index path
/// (`exact = false`) or the seqscan ground truth (`exact =
/// true`). [`filtered_nearest_ids`] with the distances kept,
/// for the order assertions.
fn ranked_rows(
    table: &str,
    where_sql: &str,
    query: &[f32],
    k: usize,
    exact: bool,
) -> Vec<(i64, f64)> {
    Spi::run(if exact {
        "SET enable_seqscan = on"
    } else {
        "SET enable_seqscan = OFF"
    })
    .expect("set enable_seqscan");
    Spi::run(if exact {
        "SET cubelet.am_enabled = OFF"
    } else {
        "SET cubelet.am_enabled = on"
    })
    .expect("set cubelet.am_enabled");
    let q = vector_literal(query);
    let rows = Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT
                            id,
                            (embedding <-> '{q}'::VECTOR) AS d
                        FROM {table}
                        WHERE
                            {where_sql}
                        ORDER BY embedding <-> '{q}'::VECTOR
                        LIMIT {k}
                    "#
                ),
                None,
                &[],
            )
            .expect("ranked_rows query")
            .map(|row| {
                (
                    row.get_by_name::<i64, _>("id").unwrap().unwrap(),
                    row.get_by_name::<f64, _>("d").unwrap().unwrap(),
                )
            })
            .collect()
    });
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    Spi::run("SET cubelet.am_enabled = on")
        .expect("restore cubelet.am_enabled");
    rows
}

fn ids_of(rows: &[(i64, f64)]) -> Vec<i64> {
    rows.iter().map(|(id, _)| *id).collect()
}

/// Share of `exact` that `got` also contains.
fn recall_of(
    exact: &[i64],
    got: &[i64],
) -> f64 {
    let got: std::collections::HashSet<i64> =
        got.iter().copied().collect();
    exact.iter().filter(|id| got.contains(id)).count() as f64
        / exact.len() as f64
}

/// `(id, embedding, tenant)` rows over `vectors` (`tenant = row %
/// n_tenants`) behind a plain local pg_cubelet index: `tenant =
/// k` is a residual qual that no index key can carry, so the
/// executor applies it after the AM hands a row back.
fn build_residual_table(
    table: &str,
    vectors: &[Vec<f32>],
    n_tenants: usize,
    index_with: &str,
) {
    let dim = vectors[0].len();
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim}),
                tenant BIGINT
            )
        "#
    ))
    .expect("create table");
    bulk_insert_vectors_with_tenant(table, vectors, |i| {
        (i % n_tenants).to_string()
    });
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops) WITH (small_n_threshold = 100, \
         {index_with})"
    ))
    .expect("create local index");
}

/// [`assert_filtered_plan_uses_index`]'s residual twin: the
/// pg_cubelet index serves the plan and the qual stays an
/// executor `Filter`, never an `Index Cond`.
fn assert_residual_plan_uses_index(
    table: &str,
    where_sql: &str,
    query: &[f32],
    k: usize,
) {
    Spi::run("SET enable_seqscan = OFF")
        .expect("set enable_seqscan off");
    let plan = explain_lines(&format!(
        r#"
            SELECT id
            FROM {table}
            WHERE
                {where_sql}
            ORDER BY embedding <-> '{}'::VECTOR
            LIMIT {k}
        "#,
        vector_literal(query)
    ))
    .join("\n");
    Spi::run("SET enable_seqscan = on")
        .expect("restore enable_seqscan");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "plan must use the pg_cubelet index: {plan}"
    );
    assert!(
        plan.contains("Filter:") && !plan.contains("Index Cond"),
        "the qual must stay a residual Filter: {plan}"
    );
}

/// `rescore_multiplier = 1` makes the pool 100 rows; 4000 uniform
/// rows keep every batch full.
fn build_pool_100_table(table: &str) -> Vec<Vec<f32>> {
    let vectors = uniform_random_vectors(203, 4_000, 16);
    build_residual_table(
        table,
        &vectors,
        7,
        "seed = 203, rescore_multiplier = 1",
    );
    vectors
}

#[derive(Debug, PartialEq)]
struct ScanStats {
    batches: i32,
    rescored: i64,
    capped: bool,
    deepened: i32,
    lists_probed: i32,
}

fn scan_stats() -> ScanStats {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        batches,
                        rescored,
                        capped,
                        deepened,
                        lists_probed
                    FROM cubelet.last_scan_stats()
                "#,
                None,
                &[],
            )
            .expect("last_scan_stats query")
            .first();
        ScanStats {
            batches: row.get::<i32>(1).unwrap().unwrap(),
            rescored: row.get::<i64>(2).unwrap().unwrap(),
            capped: row.get::<bool>(3).unwrap().unwrap(),
            deepened: row.get::<i32>(4).unwrap().unwrap(),
            lists_probed: row.get::<i32>(5).unwrap().unwrap(),
        }
    })
}

/// Builds a flat (small-N bootstrap — every count here is well
/// below the default `small_n_threshold` of 10_000) local
/// pg_cubelet index on `table` with `n_build` rows, then
/// inserts `n_extra` more via ordinary `INSERT` (exercising
/// `insert_row`'s `inserted_since_build` bump,
/// unlike `ambuild`'s own collect scan). Returns every vector, in
/// insertion/id order.
fn build_index_with_drift(
    table: &str,
    seed: u64,
    n_build: usize,
    n_extra: usize,
) -> Vec<Vec<f32>> {
    let dim = 4;
    Spi::run(&format!(
        r#"
            CREATE TABLE {table} (
                id BIGINT PRIMARY KEY,
                embedding VECTOR({dim})
            )
        "#
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(
        seed,
        n_build + n_extra,
        dim,
        5,
    );
    bulk_insert_vectors(table, &vectors[..n_build]);
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops)"
    ))
    .expect("create local pg_cubelet index");
    insert_more_vectors(table, &vectors, n_build, n_build + n_extra);
    vectors
}

/// Inserts `vectors[start..end]` into `table(id, embedding)` with
/// ids `start+1..=end` — never overlapping
/// `bulk_insert_vectors`' own `1..=n` numbering, so this is
/// always the "more rows after the initial build" step.
fn insert_more_vectors(
    table: &str,
    vectors: &[Vec<f32>],
    start: usize,
    end: usize,
) {
    let mut sql =
        format!("INSERT INTO {table} (id, embedding) VALUES ");
    for (i, v) in vectors[start..end].iter().enumerate() {
        if i > 0 {
            sql.push(',');
        }
        sql.push_str(&format!(
            "({}, '{}'::vector)",
            start + i + 1,
            vector_literal(v)
        ));
    }
    Spi::run(&sql).expect("insert additional vectors");
}

/// `cubelet.index_drift(index_name)`'s three columns, read
/// directly.
fn drift_of(index_name: &str) -> (i64, i64, f64) {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                &format!(
                    r#"
                        SELECT *
                        FROM cubelet.index_drift(
                            '{index_name}'::REGCLASS)
                    "#
                ),
                None,
                &[],
            )
            .expect("index_drift query");
        let row = rows.next().expect("index_drift returned a row");
        (
            row.get_by_name::<i64, _>("inserted_since_build")
                .unwrap()
                .unwrap(),
            row.get_by_name::<i64, _>("total").unwrap().unwrap(),
            row.get_by_name::<f64, _>("drift_fraction")
                .unwrap()
                .unwrap(),
        )
    })
}

/// The format word a build of this version writes: the format in
/// its low byte, the page layout in the next.
fn current_format_word() -> i64 {
    i64::from(crate::engine::metapage::Stored::CURRENT.word())
}

/// `cubelet.index_format(index)` as `(format_version, readable)`.
fn am_format_of(index: &str) -> (Option<i32>, bool) {
    let (format, readable) = Spi::get_two::<i32, bool>(&format!(
        r#"
            SELECT
                format_version,
                readable
            FROM cubelet.index_format('{index}')
        "#
    ))
    .expect("index_format query");
    (format, readable.expect("readable is not NULL"))
}

fn am_format_oid(relation: &str) -> pg_sys::Oid {
    Spi::get_one::<pg_sys::Oid>(&format!(
        "SELECT '{relation}'::REGCLASS::OID"
    ))
    .expect("oid query")
    .expect("oid not null")
}

/// Overwrites the `u32` at `offset` of `index`'s metapage payload
/// (0: the layout tag).
fn am_format_write(
    index: &str,
    offset: usize,
    value: u32,
) {
    {
        let rel_open = open_index_oid(am_format_oid(index));
        let rel = rel_open.index();
        crate::engine::metapage::test_write_u32(rel, offset, value);
        drop(rel_open);
    }
}

/// Stores `value` as `index`'s format word: 0 is what 0.9 wrote.
fn am_format_set(
    index: &str,
    value: u32,
) {
    am_format_write(
        index,
        crate::engine::metapage::FORMAT_OFFSET,
        value,
    );
}

/// A 300-row clustered native index (`small_n_threshold = 10`:
/// IVF lists exist), plain or with a `tenant` filter column;
/// returns the vectors.
fn am_format_native(
    table: &str,
    filtered: bool,
) -> Vec<Vec<f32>> {
    install_am_opclasses();
    let (dim, n) = (4, 300);
    let tenant = if filtered {
        ", tenant int4"
    } else {
        ""
    };
    Spi::run(&format!(
        "CREATE TABLE {table} (id bigint PRIMARY KEY, embedding \
         vector({dim}){tenant})"
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, n, dim, 6);
    if filtered {
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            (i % 5).to_string()
        });
    } else {
        bulk_insert_vectors(table, &vectors);
    }
    let key = if filtered {
        ", tenant"
    } else {
        ""
    };
    Spi::run(&format!(
        "CREATE INDEX {table}_idx ON {table} USING cubelet \
         (embedding vector_l2_ops{key}) WITH (small_n_threshold = \
         10, seed = 91)"
    ))
    .expect("create native pg_cubelet index");
    vectors
}

/// Inserts `n` rows of random `dim`-d vectors via one SQL
/// statement — `random()` is volatile, so the inner per-row
/// subquery re-evaluates per outer row rather than being
/// hoisted. Planner tests only need plausible data shape, not
/// deterministic recall.
fn insert_random_vectors(
    table: &str,
    n: usize,
    dim: usize,
) {
    Spi::run(&format!(
        r#"
            INSERT INTO {table} (id, embedding)
            SELECT
                i,
                ('[' || (
                       SELECT STRING_AGG(random()::TEXT, ',')
                       FROM GENERATE_SERIES(1, {dim})
                   ) || ']')::VECTOR
            FROM GENERATE_SERIES(1, {n}) AS i
        "#
    ))
    .expect("insert random vectors");
}

/// Reads `table`'s `col` for the row with this `id`, as
/// `Some(values)` or `None` if the column is `NULL`.
fn vector_of(
    table: &str,
    id: i64,
    col: &str,
) -> Option<Vec<f32>> {
    Spi::get_one_with_args::<Vec<Option<f32>>>(
        &format!(
            r#"
                SELECT {col}::REAL[]
                FROM {table}
                WHERE
                    id = $1
            "#
        ),
        &[id.into()],
    )
    .expect("select vector")
    .map(|v| {
        v.into_iter()
            .map(|x| x.expect("vector element unexpectedly NULL"))
            .collect()
    })
}

use crate::engine::testkit as tk;

#[derive(Clone, Copy)]
struct RqMetric {
    engine: crate::engine::metric::Metric,
    op: &'static str,
    opclass: &'static str,
}

const RQ_L2: RqMetric = RqMetric {
    engine: crate::engine::metric::Metric::L2,
    op: "<->",
    opclass: "vector_l2_ops",
};
const RQ_COSINE: RqMetric = RqMetric {
    engine: crate::engine::metric::Metric::Cosine,
    op: "<=>",
    opclass: "vector_cosine_ops",
};
const RQ_IP: RqMetric = RqMetric {
    engine: crate::engine::metric::Metric::Ip,
    op: "<#>",
    opclass: "vector_ip_ops",
};

fn rq_literal(v: &[f32]) -> String {
    let parts: Vec<String> = v.iter().map(f32::to_string).collect();
    format!("[{}]", parts.join(","))
}

/// `PLAIN` keeps a 768-d row inline: the exact seqscan oracle
/// then reads the heap, not TOAST.
fn rq_table(
    table: &str,
    dim: usize,
    extra_columns: &str,
) {
    install_am_opclasses();
    Spi::run(&format!(
        "CREATE TABLE {table} (id bigint PRIMARY KEY, embedding \
         vector({dim}){extra_columns})"
    ))
    .expect("create table");
    Spi::run(&format!(
        "ALTER TABLE {table} ALTER COLUMN embedding SET STORAGE \
         PLAIN"
    ))
    .expect("keep vectors inline");
}

/// Ids are `first_id..`; `tenant(id)` fills the `tenant` column
/// when the table has one.
fn rq_load(
    table: &str,
    first_id: i64,
    vectors: &[Vec<f32>],
    tenant: Option<&dyn Fn(i64) -> i64>,
) {
    const CHUNK: usize = 250;
    let columns = if tenant.is_some() {
        ", tenant"
    } else {
        ""
    };
    for (chunk_no, chunk) in vectors.chunks(CHUNK).enumerate() {
        let mut sql = format!(
            "INSERT INTO {table} (id, embedding{columns}) VALUES "
        );
        for (i, v) in chunk.iter().enumerate() {
            let id = first_id + (chunk_no * CHUNK + i) as i64;
            if i > 0 {
                sql.push(',');
            }
            sql.push_str(&format!(
                "({id}, '{}'::vector",
                rq_literal(v)
            ));
            if let Some(tenant) = tenant {
                sql.push_str(&format!(", {}", tenant(id)));
            }
            sql.push(')');
        }
        Spi::run(&sql).expect("load vectors");
    }
}

/// Builds a native index named `<table>_idx`; `key` is an extra
/// filter column (`", tenant"`).
fn rq_index(
    table: &str,
    metric: RqMetric,
    key: &str,
    options: &str,
) -> String {
    let index = format!("{table}_idx");
    let with = if options.is_empty() {
        String::new()
    } else {
        format!(" WITH ({options})")
    };
    Spi::run(&format!(
        "CREATE INDEX {index} ON {table} USING cubelet (embedding \
         {}{key}){with}",
        metric.opclass
    ))
    .expect("create native pg_cubelet index");
    index
}

fn rq_assert_format_3(index: &str) {
    assert_eq!(
        am_format_of(index),
        (Some(3), true),
        "{index}: a fresh native build must be format 3 (RaBitQ \
         codes)"
    );
}

fn rq_ids(sql: &str) -> Vec<i64> {
    Spi::connect(|client| {
        client
            .select(sql, None, &[])
            .expect("select ids")
            .map(|row| {
                row.get_by_name::<i64, _>("id").unwrap().unwrap()
            })
            .collect()
    })
}

fn rq_query_sql(
    table: &str,
    metric: RqMetric,
    where_sql: &str,
    query: &str,
    k: usize,
) -> String {
    format!(
        "SELECT id FROM {table} {where_sql} ORDER BY embedding {} \
         '{query}'::vector LIMIT {k}",
        metric.op
    )
}

/// The exact answers: a seqscan with the pg_cubelet access method
/// out of the planner's reach.
fn rq_exact(
    table: &str,
    metric: RqMetric,
    where_sql: &str,
    queries: &[String],
    k: usize,
) -> Vec<Vec<i64>> {
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
    Spi::run("SET cubelet.am_enabled = OFF").expect("am off");
    let out = queries
        .iter()
        .map(|q| {
            rq_ids(&rq_query_sql(table, metric, where_sql, q, k))
        })
        .collect();
    Spi::run("SET cubelet.am_enabled = on").expect("am on");
    out
}

/// The answers of the pg_cubelet index (the planner is held to
/// it; see [`rq_assert_uses_index`]).
fn rq_via_index(
    table: &str,
    metric: RqMetric,
    where_sql: &str,
    queries: &[String],
    k: usize,
) -> Vec<Vec<i64>> {
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    Spi::run("SET cubelet.am_enabled = on").expect("am on");
    let out = queries
        .iter()
        .map(|q| {
            rq_ids(&rq_query_sql(table, metric, where_sql, q, k))
        })
        .collect();
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
    out
}

fn rq_assert_uses_index(
    table: &str,
    metric: RqMetric,
    where_sql: &str,
    query: &str,
) {
    Spi::run("SET enable_seqscan = OFF").expect("seqscan off");
    let plan = explain_lines(&rq_query_sql(
        table, metric, where_sql, query, 10,
    ))
    .join("\n");
    Spi::run("SET enable_seqscan = on").expect("seqscan on");
    assert!(
        plan.contains(&format!("{table}_idx")),
        "the query must run on the pg_cubelet index: {plan}"
    );
}

fn rq_recall(
    found: &[Vec<i64>],
    truth: &[Vec<i64>],
) -> f64 {
    let (mut hits, mut slots) = (0usize, 0usize);
    for (f, t) in found.iter().zip(truth) {
        hits += t.iter().filter(|id| f.contains(id)).count();
        slots += t.len();
    }
    hits as f64 / slots as f64
}

fn rq_set_pool(multiplier: i32) {
    Spi::run(&format!(
        "SET cubelet.rescore_multiplier = {multiplier}"
    ))
    .expect("set pool");
}

struct RqCase {
    spec: tk::MixtureSpec,
    metric: RqMetric,
    data_seed: u64,
    index_seed: u32,
    queries: &'static [RqQueries],
}

/// Where the queries of a recall check come from: the data's own
/// distribution, the same vectors scaled to unit norm (far
/// from centroids of norm ~10), the two interleaved, and
/// isotropic unit vectors unrelated to the data's directions
/// (a recall floor only: no one-bit estimate separates them
/// well at pool 200).
#[derive(Clone, Copy)]
enum RqQueries {
    DataLike,
    UnitScaled,
    Mixed,
    IsotropicUnit,
}

/// Datasets for the recall tests: Gaussian mixtures with latent
/// factors and noise, at 20,000 rows. A common offset (all
/// components) makes the data anisotropic, as unnormalised
/// embeddings are; `offset_cluster` has it on one component only.
fn rq_case(name: &str) -> RqCase {
    let spec = |dim,
                components,
                centre_norm,
                offset_norm,
                rank: usize,
                factor_var: f64,
                noise_norm,
                scale_range| {
        tk::MixtureSpec {
            dim,
            components,
            centre_norm,
            offset_norm,
            offset_components: 0,
            rank,
            factor_std: (factor_var / rank as f64).sqrt(),
            noise_norm,
            scale_range,
        }
    };
    const DATA_LIKE: &[RqQueries] = &[RqQueries::DataLike];
    match name {
        "mixture_768_cosine" => RqCase {
            spec: spec(768, 20, 1.0, 6.0, 128, 0.7, 1.5, None),
            metric: RQ_COSINE,
            data_seed: 0xA11CE,
            index_seed: 7,
            queries: DATA_LIKE,
        },
        "unnormalised_128_l2" => RqCase {
            spec: spec(128, 20, 1.0, 6.0, 64, 0.7, 1.0, None),
            metric: RQ_L2,
            data_seed: 0xB0B,
            index_seed: 11,
            queries: DATA_LIKE,
        },
        "offset_cluster_256_ip" => RqCase {
            spec: tk::MixtureSpec {
                offset_components: 1,
                ..spec(256, 16, 3.0, 10.0, 16, 2.0, 0.8, None)
            },
            metric: RQ_IP,
            data_seed: 0xC0FFEE,
            index_seed: 13,
            queries: &[
                RqQueries::DataLike,
                RqQueries::UnitScaled,
                RqQueries::Mixed,
                RqQueries::IsotropicUnit,
            ],
        },
        "common_offset_256_ip" => RqCase {
            spec: spec(256, 16, 2.0, 10.0, 16, 2.0, 0.8, None),
            metric: RQ_IP,
            data_seed: 0xC0FFEE,
            index_seed: 13,
            queries: DATA_LIKE,
        },
        "unnormalised_cosine_200" => RqCase {
            spec: spec(
                200,
                20,
                1.0,
                4.0,
                64,
                0.7,
                1.0,
                Some((0.01, 100.0)),
            ),
            metric: RQ_COSINE,
            data_seed: 0xD00D,
            index_seed: 17,
            queries: DATA_LIKE,
        },
        other => panic!("unknown case {other}"),
    }
}

const RQ_PROBED_LISTS: f64 = 25.0;

struct RqRecord {
    tid: (u32, u16),
    bits: Vec<u64>,
    rnorm: f32,
    dot: f32,
    rc: f32,
    fval: i64,
    fnull: bool,
}

struct RqPages {
    dim: usize,
    seed: u64,
    centroids: Vec<Vec<f32>>,
    lists: Vec<Vec<RqRecord>>,
}

fn rq_page(
    index: &str,
    block: u32,
) -> Vec<u8> {
    Spi::get_one::<Vec<u8>>(&format!(
        "SELECT get_raw_page('{index}', 'main', {block})"
    ))
    .expect("get_raw_page")
    .expect("page is not NULL")
}

/// Where a list page's code blocks start (the page contents are
/// 24 bytes into a page).
const RQ_CODES_AT: usize = 40;

/// The block width of a list page: the widest of 64, 32 and 16
/// records whose page holds the most records, found by trying
/// every record count against the layout of `engine::pages`'
/// module docs (this is a second implementation of the rule,
/// so the engine's cannot drift unseen).
fn rq_block_geometry(
    code_bytes: usize,
    filtered: bool,
) -> (usize, usize) {
    let per = 20
        + if filtered {
            9
        } else {
            0
        };
    let usable = 8168usize;
    let capacity = |lanes: usize| {
        (0..=usable)
            .rev()
            .find(|&n| {
                n == 0
                    || RQ_CODES_AT
                        + n.div_ceil(lanes) * lanes * code_bytes
                        + n * per
                        <= usable
            })
            .unwrap_or(0)
    };
    let mut best = (16, 0);
    for lanes in [64, 32, 16] {
        let c = capacity(lanes);
        if c > best.1 {
            best = (lanes, c);
        }
    }
    best
}

/// Reads a format-3 clustered index's directory and list pages. A
/// list page is a header `(next_block u32, n u32)`, padding up to
/// byte 40, then the arrays `codes (blocks of `lanes` records,
/// byte-interleaved: byte j of record r of block b is at b *
/// lanes * D/8 + j * lanes + r, the last block zero-padded),
/// rnorm f32, dot f32, rc f32, pb u16 (the code's popcount), tids
/// (block u32 + offset u16), [fvals i64, fnulls u8]`, each with
/// room for a full page's records (page layout 2), `n` of them
/// live. The directory is unchanged: `(next, n)` then per entry
/// `dim` f32, `list_head u32`, `list_count u32`.
fn rq_decode(
    index: &str,
    filtered: bool,
) -> RqPages {
    rq_assert_format_3(index);
    let (dim, seed, directory, flat) = {
        let rel_open = open_index_oid(am_format_oid(index));
        let rel = rel_open.index();
        let meta = crate::engine::metapage::read(rel);
        drop(rel_open);
        (
            meta.dim as usize,
            meta.seed,
            meta.centroid_dir_start,
            meta.is_flat,
        )
    };
    assert!(!flat, "{index}: decoding needs a clustered index");
    Spi::run("CREATE EXTENSION IF NOT EXISTS pageinspect")
        .expect("create pageinspect");
    let invalid = crate::engine::metapage::INVALID_BLOCK;
    let u32_at = |p: &[u8], at: usize| {
        u32::from_le_bytes(p[at..at + 4].try_into().unwrap())
    };
    let f32_at = |p: &[u8], at: usize| {
        f32::from_le_bytes(p[at..at + 4].try_into().unwrap())
    };
    let code_bytes = tk::padded(dim) / 8;
    let (lanes, capacity) = rq_block_geometry(code_bytes, filtered);
    assert!(
        code_bytes.is_multiple_of(8)
            && (24 + RQ_CODES_AT).is_multiple_of(64)
    );

    let (mut centroids, mut heads) = (Vec::new(), Vec::new());
    let mut block = directory;
    while block != invalid {
        let page = rq_page(index, block);
        let body = &page[24..];
        let (next, n) = (u32_at(body, 0), u32_at(body, 4) as usize);
        for entry in 0..n {
            let at = 8 + entry * (dim * 4 + 8);
            centroids.push(
                (0..dim)
                    .map(|i| f32_at(body, at + 4 * i))
                    .collect::<Vec<f32>>(),
            );
            heads.push(u32_at(body, at + 4 * dim));
        }
        block = next;
    }

    let lists = heads
        .iter()
        .map(|&head| {
            let mut records = Vec::new();
            let mut block = head;
            while block != invalid {
                let page = rq_page(index, block);
                let body = &page[24..];
                let (next, n) =
                    (u32_at(body, 0), u32_at(body, 4) as usize);
                assert!(
                    n > 0,
                    "a list page is written with a record"
                );
                let block_bytes = lanes * code_bytes;
                // Page layout 2: each array has room for
                // `capacity` records.
                let c = capacity;
                let rnorm_at =
                    RQ_CODES_AT + c.div_ceil(lanes) * block_bytes;
                let dot_at = rnorm_at + 4 * c;
                let rc_at = dot_at + 4 * c;
                let pb_at = rc_at + 4 * c;
                let tid_at = pb_at + 2 * c;
                let fval_at = tid_at + 6 * c;
                let fnull_at = fval_at + 8 * c;
                assert!(
                    body[8..RQ_CODES_AT].iter().all(|b| *b == 0),
                    "padding before the first block"
                );
                let byte = |i: usize, j: usize| {
                    body[RQ_CODES_AT
                        + (i / lanes) * block_bytes
                        + j * lanes
                        + i % lanes]
                };
                for i in n..n.div_ceil(lanes) * lanes {
                    assert!(
                        (0..code_bytes).all(|j| byte(i, j) == 0),
                        "dead lane {i}"
                    );
                }
                for i in 0..n {
                    let code: Vec<u8> =
                        (0..code_bytes).map(|j| byte(i, j)).collect();
                    let pb = u16::from_le_bytes(
                        body[pb_at + 2 * i..pb_at + 2 * i + 2]
                            .try_into()
                            .unwrap(),
                    );
                    assert_eq!(
                        u32::from(pb),
                        code.iter()
                            .map(|b| b.count_ones())
                            .sum::<u32>(),
                        "pb of record {i}"
                    );
                    records.push(RqRecord {
                        tid: (
                            u32_at(body, tid_at + 6 * i),
                            u16::from_le_bytes(
                                body[tid_at + 6 * i + 4
                                    ..tid_at + 6 * i + 6]
                                    .try_into()
                                    .unwrap(),
                            ),
                        ),
                        bits: code
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|w| u64::from_le_bytes(*w))
                            .collect(),
                        rnorm: f32_at(body, rnorm_at + 4 * i),
                        dot: f32_at(body, dot_at + 4 * i),
                        rc: f32_at(body, rc_at + 4 * i),
                        fval: if filtered {
                            i64::from_le_bytes(
                                body[fval_at + 8 * i
                                    ..fval_at + 8 * i + 8]
                                    .try_into()
                                    .unwrap(),
                            )
                        } else {
                            0
                        },
                        fnull: filtered && body[fnull_at + i] != 0,
                    });
                }
                block = next;
            }
            records
        })
        .collect();
    RqPages {
        dim,
        seed,
        centroids,
        lists,
    }
}

fn rq_tid_ids(
    table: &str
) -> std::collections::HashMap<(u32, u16), i64> {
    Spi::connect(|client| {
        client
            .select(
                &format!(
                    r#"
                        SELECT
                            ctid::TEXT AS ctid,
                            id
                        FROM {table}
                    "#
                ),
                None,
                &[],
            )
            .expect("select ctids")
            .map(|row| {
                let ctid = row
                    .get_by_name::<String, _>("ctid")
                    .unwrap()
                    .unwrap();
                let (block, offset) = ctid
                    .trim_matches(|c| c == '(' || c == ')')
                    .split_once(',')
                    .unwrap();
                (
                    (block.parse().unwrap(), offset.parse().unwrap()),
                    row.get_by_name::<i64, _>("id").unwrap().unwrap(),
                )
            })
            .collect()
    })
}

/// Every live row is in exactly one list page record, and
/// `sample` of them (spread over the lists), plus the rows
/// `extra_ids` names, carry exactly the code, `rnorm`, `dot` and
/// `rc` the f64 oracle derives from the stored vector and the
/// list's centroid. Cosine indexes encode the unit vector `x
/// / |x|`.
fn rq_assert_pages_hold_reference_codes(
    index: &str,
    table: &str,
    metric: RqMetric,
    filtered: bool,
    sample: usize,
    extra_ids: &[i64],
) -> RqPages {
    let pages = rq_decode(index, filtered);
    let tids = rq_tid_ids(table);
    let mut seen = std::collections::HashSet::new();
    for record in pages.lists.iter().flatten() {
        assert!(
            tids.contains_key(&record.tid),
            "{index}: a record for TID {:?}, which is no heap row",
            record.tid
        );
        assert!(
            seen.insert(record.tid),
            "{index}: TID {:?} stored twice",
            record.tid
        );
    }
    assert_eq!(
        seen.len(),
        tids.len(),
        "{index}: every live row has exactly one record"
    );

    let oracle = tk::oracle_rotation(pages.seed, pages.dim);
    let sqrt_d = (oracle.dp as f64).sqrt();
    let positions: Vec<(usize, usize)> = pages
        .lists
        .iter()
        .enumerate()
        .flat_map(|(list, records)| {
            (0..records.len()).map(move |i| (list, i))
        })
        .collect();
    let stride = (positions.len() / sample).max(1);
    let chosen: Vec<(usize, usize)> = positions
        .iter()
        .copied()
        .enumerate()
        .filter(|(k, (list, i))| {
            k % stride == 0
                || extra_ids
                    .contains(&tids[&pages.lists[*list][*i].tid])
        })
        .map(|(_, p)| p)
        .collect();
    assert!(
        chosen.len() >= sample.min(positions.len()),
        "{index}: sampled too few records"
    );
    for (list, i) in chosen {
        let record = &pages.lists[list][i];
        let id = tids[&record.tid];
        let stored =
            vector_of(table, id, "embedding").expect("stored vector");
        let x = if metric.engine
            == crate::engine::metric::Metric::Cosine
        {
            tk::unit_f32(&stored)
        } else {
            stored
        };
        let want =
            tk::oracle_encode(&oracle, &x, &pages.centroids[list]);
        let label = format!("{index}: list {list}, id {id}");
        assert_eq!(
            record.bits.len(),
            oracle.dp / 64,
            "{label}: code width is D bits"
        );
        let mut compared = 0;
        for bit in 0..oracle.dp {
            if want.rotated[bit].abs() * sqrt_d >= 1e-3 {
                compared += 1;
                assert_eq!(
                    tk::oracle_bit(&record.bits, bit),
                    tk::oracle_bit(&want.bits, bit),
                    "{label}: bit {bit}"
                );
            }
        }
        assert!(
            compared + 8 >= oracle.dp,
            "{label}: fixture too close to bit flips"
        );
        assert!(
            (record.rnorm as f64 - want.rnorm).abs()
                <= 1e-5 * want.rnorm,
            "{label}: rnorm {} vs {}",
            record.rnorm,
            want.rnorm
        );
        assert!(
            (record.dot as f64 - want.dot).abs() <= 1e-5,
            "{label}: dot {} vs {}",
            record.dot,
            want.dot
        );
        assert!(
            (record.rc as f64 - want.rc).abs()
                <= 1e-4 * (1.0 + want.rc.abs()),
            "{label}: rc {} vs {}",
            record.rc,
            want.rc
        );
    }
    pages
}

fn rq_native_table(
    table: &str,
    metric: RqMetric,
    dim: usize,
    n: usize,
    seed: u64,
    tenant: Option<&dyn Fn(i64) -> i64>,
) -> tk::Mixture {
    let spec = tk::MixtureSpec {
        dim,
        components: 14,
        centre_norm: 2.0,
        offset_norm: match metric.engine {
            crate::engine::metric::Metric::Ip => 10.0,
            crate::engine::metric::Metric::Cosine
            | crate::engine::metric::Metric::L2 => 3.0,
        },
        offset_components: 0,
        rank: 8,
        factor_std: 0.4,
        noise_norm: 0.8,
        scale_range: if metric.engine
            == crate::engine::metric::Metric::Cosine
        {
            Some((0.05, 20.0))
        } else {
            None
        },
    };
    let data = tk::mixture(&spec, n, 200, seed);
    rq_table(
        table,
        dim,
        if tenant.is_some() {
            ", tenant int4"
        } else {
            ""
        },
    );
    rq_load(table, 1, &data.vectors, tenant);
    data
}

/// `(index_name, outcome)` of every row
/// `cubelet.reindex_native_indexes(dry_run)` returns.
fn reindex_rows(dry_run: bool) -> Vec<(String, String)> {
    Spi::connect(|client| {
        let rows = client
            .select(
                &format!(
                    r#"
                        SELECT
                            index_name,
                            outcome
                        FROM cubelet.reindex_native_indexes(
                            {dry_run})
                    "#
                ),
                None,
                &[],
            )
            .expect("reindex_native_indexes");
        rows.map(|row| {
            let text = |column| {
                let value = row
                    .get_by_name::<String, _>(column)
                    .expect("read the row");
                value.expect("a text column is never NULL here")
            };
            (text("index_name"), text("outcome"))
        })
        .collect()
    })
}

#[derive(Debug, PartialEq)]
struct CalibRow {
    nprobe: Option<i32>,
    pool: Option<i32>,
    calib_nprobe: Option<i32>,
    calib_pool: Option<i32>,
    calib_recall: Option<f32>,
    calib_samples: i32,
    target_recall: Option<f32>,
    calib_reached: Option<bool>,
}

fn calib_of(index: &str) -> CalibRow {
    Spi::connect(|client| {
        let row = client
            .select(
                &format!(
                    r#"
                        SELECT *
                        FROM cubelet.index_calibration('{index}')
                    "#
                ),
                None,
                &[],
            )
            .expect("index_calibration")
            .next()
            .expect("one row");
        CalibRow {
            nprobe: row.get_by_name("nprobe").unwrap(),
            pool: row.get_by_name("pool").unwrap(),
            calib_nprobe: row.get_by_name("calib_nprobe").unwrap(),
            calib_pool: row.get_by_name("calib_pool").unwrap(),
            calib_recall: row.get_by_name("calib_recall").unwrap(),
            calib_samples: row
                .get_by_name("calib_samples")
                .unwrap()
                .unwrap(),
            target_recall: row.get_by_name("target_recall").unwrap(),
            calib_reached: row.get_by_name("calib_reached").unwrap(),
        }
    })
}

/// Two standard errors of a recall measured on 200 queries (0.007
/// each), plus room for the kernels of one CPU ranking a tie
/// differently from another's.
const CALIB_TOLERANCE: f64 = 0.02;

/// `(scanned, admitted, blocks_skipped)` of the last scan.
fn scan_detail() -> (i64, i64, i64) {
    Spi::connect(|client| {
        let row = client
            .select(
                r#"
                    SELECT
                        scanned,
                        admitted,
                        blocks_skipped
                    FROM cubelet.last_scan_stats()
                "#,
                None,
                &[],
            )
            .expect("last_scan_stats query")
            .first();
        (
            row.get::<i64>(1).unwrap().unwrap(),
            row.get::<i64>(2).unwrap().unwrap(),
            row.get::<i64>(3).unwrap().unwrap(),
        )
    })
}

/// A measurement line of a test: appended to
/// `$PG_CUBELET_TEST_STATS` when it is set (a test runs in
/// the backend, whose stderr `cargo pgrx test` does not show),
/// else printed.
fn stat_line(line: &str) {
    match std::env::var_os("PG_CUBELET_TEST_STATS") {
        Some(path) => {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .expect("open the stats file");
            writeln!(file, "{line}").expect("write the stats line");
        }
        None => eprintln!("{line}"),
    }
}
