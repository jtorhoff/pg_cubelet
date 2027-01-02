// Fixtures and helpers the `#[pg_test]` files share.

/// The first page of the directory's first group.
fn first_group_block(
    index: crate::engine::buffer::Index,
    meta: &crate::engine::metapage::MetaPage,
) -> pg_sys::BlockNumber {
    crate::engine::chain::Walker::new(index).dir_blocks(meta)[0].block
}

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

use std::{fmt::Display, sync::Mutex};

use pgrx::{pg_sys::submodules::panic::CaughtError, prelude::*};

use crate::spi::format_sql;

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
#[derive(Debug)]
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

/// [`capture_warnings`], each with its HINT after it.
fn capture_hinted<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    let (result, reports) = capture_reports(f);
    let messages = reports
        .into_iter()
        .filter(|r| r.elevel == pg_sys::WARNING as i32)
        .map(|r| format!("{} HINT: {}", r.message, r.hint))
        .collect();

    (result, messages)
}

/// Like [`capture_warnings`], for `NOTICE`s: reads a value back out
/// of a `plpgsql` `EXCEPTION` block whose subtransaction rolls back
/// (a NOTICE already fired isn't undone). `Spi::run` rejects
/// `SAVEPOINT`, so plpgsql's implicit subtransaction is the way.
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
    detail: Option<String>,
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
        detail: caught.detail,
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

/// Runs what [`format_sql`] makes of `template` and `args`: a
/// statement with a name in it, or one that takes no `$n`.
#[track_caller]
fn run_fmt(
    template: &'static str,
    args: &[&dyn Display],
) {
    run_sql(&format_sql(template, args));
}

/// `rel` quoted for a statement's `%s`: a test may name a table
/// `schema.table`, which one `%I` would quote as a single name.
fn qualified(rel: &str) -> String {
    match rel.split_once('.') {
        Some((schema, name)) => {
            format_sql("%I.%I", &[&schema, &name])
        }
        None => format_sql("%I", &[&rel]),
    }
}

/// Inserts `(first_id + i, literals[i]::vector)` into
/// `table(id, embedding)`, in order.
fn insert_literal_rows(
    table: &str,
    first_id: i64,
    literals: Vec<String>,
) -> spi::Result<()> {
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %s (id, embedding)
                SELECT
                    $1 + u.ord - 1,
                    u.v::VECTOR
                FROM UNNEST($2::TEXT[]) WITH ORDINALITY AS u(v, ord)
            "#,
            &[&qualified(table)],
        ),
        &[first_id.into(), literals.into()],
    )
}

/// `INSERT INTO table (columns) VALUES ..` with a row per literal,
/// Postgres's `format(row, id, literal, tail)` each (`row` like
/// `(%L, %L::vector, %L)`), ids from `first_id`. `columns` is SQL
/// (a literal); a tail is a value for a `%L` row (`None`: NULL) or
/// [`format_sql`]'s SQL for a `%s` one.
fn insert_sql_rows(
    table: &str,
    columns: &str,
    row: &'static str,
    first_id: i64,
    literals: Vec<String>,
    tails: Vec<Option<String>>,
) -> spi::Result<()> {
    let sql = Spi::get_one_with_args::<String>(
        r#"
            SELECT FORMAT('INSERT INTO %s (%s) VALUES %s', $1::TEXT,
                $2::TEXT, STRING_AGG(FORMAT($3::TEXT, $4 + u.ord - 1,
                u.v, u.tail), ',' ORDER BY u.ord))
            FROM UNNEST($5::TEXT[],
                $6::TEXT[]) WITH ORDINALITY AS u(v, tail, ord)
        "#,
        &[
            qualified(table).into(),
            columns.into(),
            row.into(),
            first_id.into(),
            literals.into(),
            tails.into(),
        ],
    )?
    .expect("format returns the INSERT");

    Spi::run(&sql)
}

/// `cubelet._install_opclasses`: `CREATE EXTENSION pg_cubelet` skips
/// the opclasses without pgvector, and the shared test bootstrap runs
/// before any test's `CREATE EXTENSION vector`, so every test
/// building an index installs them, rolled back with the test.
///
/// Tolerates them already installed (`dblink` tests commit theirs)
/// via a `DO` block's `EXCEPTION`, not `PgTryBuilder`, which would
/// leave this transaction unusable (see [`error_of`]).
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
    let sql = format_sql(
        r#"
            SELECT
                id::TEXT AS id,
                ctid::TEXT AS ctid
            FROM %s
        "#,
        &[&qualified(table)],
    );

    Spi::connect(|client| {
        client
            .select(&sql, None, &[])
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
    let explain = format_sql("EXPLAIN %s", &[&sql]);

    Spi::connect(|client| {
        client
            .select(&explain, None, &[])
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
    let literals =
        vectors.iter().map(|v| vector_literal(v)).collect();
    insert_literal_rows(table, 1, literals)
        .expect("bulk insert vectors");
}

/// The `id`s of `table`'s `k` nearest neighbors of `query` by `<->`:
/// `exact = true` forces a seqscan (`cubelet.am_enabled = off`), the
/// ground truth over pgvector's operator; `exact = false` is what the
/// AM returns.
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
    let sql = format_sql(
        r#"
            SELECT id
            FROM %s
            ORDER BY embedding <-> $1::VECTOR
            LIMIT $2
        "#,
        &[&qualified(table)],
    );
    let ids = Spi::connect(|client| {
        client
            .select(
                &sql,
                None,
                &[vector_literal(query).into(), (k as i64).into()],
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

/// Runs `sql` (expected to fail) in a plpgsql `DO` block and asserts
/// the message contains `needle`. The block's subtransaction keeps
/// the caller's transaction usable, unlike a `PgTryBuilder` catch, so
/// one test can assert several failures. The sentinel `RAISE
/// EXCEPTION` (`raise_exception`) tells "didn't error" from "errored
/// wrong".
fn expect_ddl_error(
    sql: &str,
    needle: &str,
) {
    // The needle may sit in the message or the HINT.
    Spi::run(&format_sql(
        "DO $pg_cubelet_ddl$ DECLARE hint text; BEGIN %s; RAISE \
         EXCEPTION 'pg_cubelet-test: statement did not error'; \
         EXCEPTION WHEN raise_exception THEN RAISE; WHEN others THEN \
         GET STACKED DIAGNOSTICS hint = PG_EXCEPTION_HINT; IF \
         position(%L IN SQLERRM || ' ' || coalesce(hint, '')) = 0 \
         THEN RAISE; END IF; END $pg_cubelet_ddl$",
        &[&sql, &needle],
    ))
    .unwrap_or_else(|e| {
        panic!("DDL error assertion failed for `{sql}`: {e}")
    });
}

/// `cubelet.last_scan_mode()` — which scan path the most
/// recent scan in this backend ran ('none'/'h'/'l').
fn last_scan_mode() -> String {
    Spi::get_one::<String>("SELECT cubelet.last_scan_mode()")
        .expect("last_scan_mode query")
        .expect("last_scan_mode is never NULL")
}

/// Bulk-inserts `(1-based id, vector, tenant)` rows into
/// `table(id, embedding, tenant)`; `tenant(i)` is row `i`'s tenant
/// value as text, `None` for NULL.
fn bulk_insert_vectors_with_tenant(
    table: &str,
    vectors: &[Vec<f32>],
    tenant: impl Fn(usize) -> Option<String>,
) {
    insert_sql_rows(
        table,
        "id, embedding, tenant",
        "(%L, %L::vector, %L)",
        1,
        vectors.iter().map(|v| vector_literal(v)).collect(),
        (0..vectors.len()).map(tenant).collect(),
    )
    .expect("bulk insert vectors with tenant");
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
    filtered_nearest_ids_by("<->", table, where_sql, query, k, exact)
}

/// [`filtered_nearest_ids`] by `operator`'s distance.
fn filtered_nearest_ids_by(
    operator: &'static str,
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
    let sql = format_sql(
        r#"
            SELECT id
            FROM %s
            WHERE
                %s
            ORDER BY embedding %s $1::VECTOR
            LIMIT $2
        "#,
        &[&qualified(table), &where_sql, &operator],
    );
    let ids = Spi::connect(|client| {
        client
            .select(
                &sql,
                None,
                &[vector_literal(query).into(), (k as i64).into()],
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
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %s
            WHERE
                %s
            ORDER BY embedding <-> %L::VECTOR
            LIMIT %L
        "#,
        &[&qualified(table), &where_sql, &vector_literal(query), &k],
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

/// Uniform-random vectors, not [`deterministic_clustered_vectors`]:
/// with tight clusters a query's true top-k always sits in its own
/// cluster, so recall hits 1.0 past a ~5 % probe fraction. Real
/// embeddings spread their top-k over nearby cells; unclustered
/// random vectors reproduce that at test scale, so recall tracks the
/// probed fraction (0.01 -> 0.30, 0.05 -> 0.56, 0.1 -> 0.71, 0.2 ->
/// 0.93, 0.5 -> 1.0).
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
        let first = chunk_no * 250;
        insert_sql_rows(
            table,
            columns,
            "(%L, %L::vector%s)",
            first as i64 + 1,
            chunk.iter().map(|v| vector_literal(v)).collect(),
            (first..first + chunk.len())
                .map(|row| Some(extra(row)))
                .collect(),
        )
        .expect("insert chunk");
    }
}

fn index_meta(index_name: &str) -> crate::engine::metapage::MetaPage {
    let oid = Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[index_name.into()],
    )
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

fn set_iterative_scan(mode: &str) {
    Spi::run(&format_sql(
        "SET cubelet.iterative_scan = %L",
        &[&mode],
    ))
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
    let sql = format_sql(
        r#"
            SELECT
                id,
                (embedding <-> $1::VECTOR) AS d
            FROM %s
            WHERE
                %s
            ORDER BY embedding <-> $1::VECTOR
            LIMIT $2
        "#,
        &[&qualified(table), &where_sql],
    );
    let rows = Spi::connect(|client| {
        client
            .select(
                &sql,
                None,
                &[vector_literal(query).into(), (k as i64).into()],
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

/// One query's recall: the share of `exact` that `got` also
/// contains.
fn recall_of(
    exact: &[i64],
    got: &[i64],
) -> f64 {
    let got: std::collections::HashSet<i64> =
        got.iter().copied().collect();

    exact.iter().filter(|id| got.contains(id)).count() as f64
        / exact.len() as f64
}

/// Recall over queries, each `truth[q]` against `found[q]`: the
/// neighbours found over those asked for, all queries together,
/// as calibration counts it. It is [`recall_of`]'s mean only
/// where every truth is as long.
fn pooled_recall(
    truth: &[Vec<i64>],
    found: &[Vec<i64>],
) -> f64 {
    let (mut hits, mut slots) = (0usize, 0usize);
    for (t, f) in truth.iter().zip(found) {
        hits += t.iter().filter(|id| f.contains(id)).count();
        slots += t.len();
    }

    hits as f64 / slots as f64
}

/// Mean [`recall_of`] of the index's top `k` for `queries[q]`
/// under `wheres[q]`, against `truth[q]`.
fn recall_over(
    table: &str,
    wheres: &[String],
    queries: &[Vec<f32>],
    truth: &[Vec<i64>],
    k: usize,
) -> f64 {
    let mut recall = 0.0;
    for ((where_sql, query), exact) in
        wheres.iter().zip(queries).zip(truth)
    {
        recall += recall_of(
            exact,
            &filtered_nearest_ids(table, where_sql, query, k, false),
        );
    }

    recall / queries.len() as f64
}

/// Mean recall@10 of the index against a seqscan, for 20
/// queries: every `len / 20`-th row of `vectors` (the rows of
/// `table`).
fn self_row_recall(
    table: &str,
    vectors: &[Vec<f32>],
) -> f64 {
    let num_queries = 20;
    let step = vectors.len() / num_queries;
    let total: f64 = (0..num_queries)
        .map(|q| {
            let query = &vectors[q * step];
            recall_of(
                &nearest_ids(table, query, 10, true),
                &nearest_ids(table, query, 10, false),
            )
        })
        .sum();

    total / num_queries as f64
}

/// `(id, embedding, tenant)` rows over `vectors` (`tenant = row %
/// n_tenants`) behind a plain pg_cubelet index: `tenant =
/// k` is a residual qual that no index key can carry, so the
/// executor applies it after the AM hands a row back.
fn build_residual_table(
    table: &str,
    vectors: &[Vec<f32>],
    n_tenants: usize,
    index_with: &str,
) {
    let dim = vectors[0].len();
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %s (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L),
                tenant BIGINT
            )
        "#,
        &[&qualified(table), &dim],
    ))
    .expect("create table");
    bulk_insert_vectors_with_tenant(table, vectors, |i| {
        Some((i % n_tenants).to_string())
    });
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %s USING cubelet (embedding \
         vector_l2_ops) WITH (small_n_threshold = 100, %s)",
        &[&format!("{table}_idx"), &qualified(table), &index_with],
    ))
    .expect("create index");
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
    let plan = explain_lines(&format_sql(
        r#"
            SELECT id
            FROM %s
            WHERE
                %s
            ORDER BY embedding <-> %L::VECTOR
            LIMIT %L
        "#,
        &[&qualified(table), &where_sql, &vector_literal(query), &k],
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

impl ScanStats {
    /// `(batches, rescored, capped)`: how the scan ended.
    fn summary(&self) -> (i32, i64, bool) {
        (self.batches, self.rescored, self.capped)
    }
}

/// `cubelet.last_scan_stats()`: this backend's most recent index
/// scan.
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

/// Marks `index` for a round to rebuild, as if it had grown past a
/// size of `cubelet.auto_rebuild_at` (`maintain::test_marked`): a
/// debt beyond any that searches run up.
fn owe_sql(index: &str) -> String {
    format_sql(
        r#"
            UPDATE cubelet.index_maintenance
            SET
                ledger_file = pg_catalog.pg_relation_filenode(
                    index_relid),
                debt = 1E18,
                tested_inserted = 0,
                tested_records = 1
            WHERE
                index_relid = %L::REGCLASS
        "#,
        &[&index],
    )
}

fn owe(index: &str) {
    Spi::run(&owe_sql(index)).expect("mark it as grown");
}

/// Builds a pg_cubelet index on `table` with `n_build` rows (flat
/// below the default `small_n_threshold`), then `INSERT`s `n_extra`
/// more (exercising `insert_row`'s counter bump). Returns every
/// vector in id order.
fn build_index_with_drift(
    table: &str,
    seed: u64,
    n_build: usize,
    n_extra: usize,
) -> Vec<Vec<f32>> {
    let dim = 4;
    Spi::run(&format_sql(
        r#"
            CREATE TABLE %s (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&qualified(table), &dim],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(
        seed,
        n_build + n_extra,
        dim,
        5,
    );
    bulk_insert_vectors(table, &vectors[..n_build]);
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %s USING cubelet (embedding \
         vector_l2_ops)",
        &[&format!("{table}_idx"), &qualified(table)],
    ))
    .expect("create pg_cubelet index");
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
    let literals = vectors[start..end]
        .iter()
        .map(|v| vector_literal(v))
        .collect();
    insert_literal_rows(table, start as i64 + 1, literals)
        .expect("insert additional vectors");
}

/// `cubelet.index_drift(index_name)`'s three columns, read
/// directly.
fn drift_of(index_name: &str) -> (i64, i64, f64) {
    Spi::connect(|client| {
        let mut rows = client
            .select(
                r#"
                    SELECT *
                    FROM cubelet.index_drift($1::REGCLASS)
                "#,
                None,
                &[index_name.into()],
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
    // Spelled out, not `Format::word`: the writer is not the oracle.
    i64::from(3u32 | 5 << 8)
}

/// `cubelet.index_format(index)` as `(format_version, readable)`.
fn am_format_of(index: &str) -> (Option<i32>, bool) {
    let (format, readable) = Spi::get_two_with_args::<i32, bool>(
        r#"
            SELECT
                format_version,
                readable
            FROM cubelet.index_format($1::REGCLASS)
        "#,
        &[index.into()],
    )
    .expect("index_format query");

    (format, readable.expect("readable is not NULL"))
}

fn am_format_oid(relation: &str) -> pg_sys::Oid {
    Spi::get_one_with_args::<pg_sys::Oid>(
        "SELECT $1::REGCLASS::OID",
        &[relation.into()],
    )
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

/// Stores `value` as `index`'s format word.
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
    Spi::run(&format_sql(
        "CREATE TABLE %s (id bigint PRIMARY KEY, embedding \
         vector(%L)%s)",
        &[&qualified(table), &dim, &tenant],
    ))
    .expect("create table");
    let vectors = deterministic_clustered_vectors(91, n, dim, 6);
    if filtered {
        bulk_insert_vectors_with_tenant(table, &vectors, |i| {
            Some((i % 5).to_string())
        });
    } else {
        bulk_insert_vectors(table, &vectors);
    }
    let key = if filtered {
        ", tenant"
    } else {
        ""
    };
    Spi::run(&format_sql(
        "CREATE INDEX %I ON %s USING cubelet (embedding \
         vector_l2_ops%s) WITH (small_n_threshold = 10, seed = 91)",
        &[&format!("{table}_idx"), &qualified(table), &key],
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
    Spi::run_with_args(
        &format_sql(
            r#"
                INSERT INTO %s (id, embedding)
                SELECT
                    i,
                    ('[' || (
                           SELECT STRING_AGG(random()::TEXT, ',')
                           FROM GENERATE_SERIES(1, $1)
                       ) || ']')::VECTOR
                FROM GENERATE_SERIES(1, $2) AS i
            "#,
            &[&qualified(table)],
        ),
        &[(dim as i64).into(), (n as i64).into()],
    )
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
        &format_sql(
            r#"
                SELECT %I::REAL[]
                FROM %s
                WHERE
                    id = $1
            "#,
            &[&col, &qualified(table)],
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
    let rel = qualified(table);
    Spi::run(&format_sql(
        "CREATE TABLE %s (id bigint PRIMARY KEY, embedding \
         vector(%L)%s)",
        &[&rel, &dim, &extra_columns],
    ))
    .expect("create table");
    Spi::run(&format_sql(
        "ALTER TABLE %s ALTER COLUMN embedding SET STORAGE PLAIN",
        &[&rel],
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
    let with_tenant = format_sql(
        r#"
            INSERT INTO %s (id, embedding, tenant)
            SELECT
                $1 + u.ord - 1,
                u.v::VECTOR,
                u.t
            FROM UNNEST($2::TEXT[],
                $3::BIGINT[]) WITH ORDINALITY AS u(v, t, ord)
        "#,
        &[&qualified(table)],
    );

    for (chunk_no, chunk) in vectors.chunks(CHUNK).enumerate() {
        let first = first_id + (chunk_no * CHUNK) as i64;
        let literals: Vec<String> =
            chunk.iter().map(|v| rq_literal(v)).collect();
        let loaded = match tenant {
            Some(tenant) => {
                let tenants: Vec<i64> = (0..chunk.len() as i64)
                    .map(|i| tenant(first + i))
                    .collect();
                Spi::run_with_args(
                    &with_tenant,
                    &[first.into(), literals.into(), tenants.into()],
                )
            }
            None => insert_literal_rows(table, first, literals),
        };
        loaded.expect("load vectors");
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
    let rel = qualified(table);
    let args: [&dyn Display; 5] =
        [&index, &rel, &metric.opclass, &key, &options];
    let sql = if options.is_empty() {
        format_sql(
            "CREATE INDEX %I ON %s USING cubelet (embedding %I%s)",
            &args[..4],
        )
    } else {
        format_sql(
            "CREATE INDEX %I ON %s USING cubelet (embedding %I%s) \
             WITH (%s)",
            &args,
        )
    };
    Spi::run(&sql).expect("create native pg_cubelet index");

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
    let rel = qualified(table);
    let args: [&dyn Display; 4] = [&rel, &where_sql, &query, &k];
    let template = match metric.op {
        "<->" => {
            "SELECT id FROM %s %s ORDER BY embedding <-> %L::vector \
             LIMIT %L"
        }
        "<=>" => {
            "SELECT id FROM %s %s ORDER BY embedding <=> %L::vector \
             LIMIT %L"
        }
        "<#>" => {
            "SELECT id FROM %s %s ORDER BY embedding <#> %L::vector \
             LIMIT %L"
        }
        other => panic!("no RqMetric has operator {other}"),
    };

    format_sql(template, &args)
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

fn rq_set_pool(multiplier: i32) {
    Spi::run(&format_sql(
        "SET cubelet.rescore_multiplier = %L",
        &[&multiplier],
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
    /// Each group's center and how many lists it has.
    centers: Vec<(Vec<f32>, usize)>,
    centroids: Vec<Vec<f32>>,
    lists: Vec<Vec<RqRecord>>,
}

fn rq_page(
    index: &str,
    block: u32,
) -> Vec<u8> {
    Spi::get_one_with_args::<Vec<u8>>(
        "SELECT get_raw_page($1, 'main', $2)",
        &[index.into(), i64::from(block).into()],
    )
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

/// Reads a clustered index's directory and list pages (layout in
/// `engine::pages`'s module docs). A list page: header `(next_block
/// u32, n u32)`, padding to byte 40, then `codes` (blocks of `lanes`
/// records, byte-interleaved), rnorm f32, dot f32, rc f32, pb u16,
/// tids (block u32 + offset u16), [fvals i64, fnulls u8], each with
/// room for a full page, `n` live. Directory: `(next, n, chain_id,
/// flags)`, then per entry `2 * dim` E3M4, scale f32, `list_head
/// u32`, `chain_id u32`, in two levels: the center pages' entries
/// name the groups' chains.
fn rq_decode(
    index: &str,
    filtered: bool,
) -> RqPages {
    rq_assert_format_3(index);
    let (dim, seed, center_pages, flat) = {
        let rel_open = open_index_oid(am_format_oid(index));
        let rel = rel_open.index();
        let meta = crate::engine::metapage::read(rel);
        drop(rel_open);
        (
            meta.dim as usize,
            meta.seed,
            (meta.centers_start, meta.centers_chain),
            meta.is_flat(),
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

    // Two E3M4s a component, the second of 64ths, and their scale,
    // by the format's definition: 3 exponent bits biased by 3, 4
    // mantissa bits.
    let e3m4 = |code: u8| {
        let exp = i32::from(code >> 4 & 7);
        let part = f64::from(code & 15) / 16.0;
        let size = if exp == 0 {
            part / 4.0
        } else {
            (1.0 + part) * 2f64.powi(exp - 3)
        };

        if code & 0x80 == 0 {
            size
        } else {
            -size
        }
    };
    let vector_at = |p: &[u8], at: usize| -> Vec<f32> {
        let by = f64::from(f32_at(p, at + 2 * dim));

        (at..at + dim)
            .map(|i| (e3m4(p[i]) + e3m4(p[i + dim]) / 64.0) * by)
            .map(|x| x as f32)
            .collect()
    };

    // The entries of one chain: centroid, first block, chain id.
    let entries = |(head, chain): (u32, u32)| {
        let mut out: Vec<(Vec<f32>, u32, u32)> = Vec::new();
        let mut block = head;
        while block != invalid {
            let page = rq_page(index, block);
            let body = &page[24..];
            assert_eq!(u32_at(body, 8), chain, "block {block}");
            out.extend((0..u32_at(body, 4) as usize).map(|entry| {
                let at = 16 + entry * (2 * dim + 12);
                let centroid = vector_at(body, at);

                (
                    centroid,
                    u32_at(body, at + 2 * dim + 4),
                    u32_at(body, at + 2 * dim + 8),
                )
            }));
            block = u32_at(body, 0);
        }

        out
    };
    let mut centers = Vec::new();
    let (mut centroids, mut heads) = (Vec::new(), Vec::new());
    for (center, head, chain) in entries(center_pages) {
        let lists = entries((head, chain));
        centers.push((center, lists.len()));
        for (centroid, head, _) in lists {
            centroids.push(centroid);
            heads.push(head);
        }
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
                // Each array has room for `capacity` records.
                let c = capacity;
                let rnorm_at =
                    RQ_CODES_AT + c.div_ceil(lanes) * block_bytes;
                let dot_at = rnorm_at + 4 * c;
                let rc_at = dot_at + 4 * c;
                let pb_at = rc_at + 4 * c;
                let tid_at = pb_at + 2 * c;
                let fval_at = tid_at + 6 * c;
                let fnull_at = fval_at + 8 * c;
                // The chain id and flags at 8..16
                // (`pages::CHAIN_ID_OFFSET`), `tried` and `retired`
                // (0 here) at 16..28, then padding.
                assert!(
                    body[16..RQ_CODES_AT].iter().all(|b| *b == 0),
                    "no `tried`, no `retired`, and padding"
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
        centers,
        seed,
        centroids,
        lists,
    }
}

fn rq_tid_ids(
    table: &str
) -> std::collections::HashMap<(u32, u16), i64> {
    let sql = format_sql(
        r#"
            SELECT
                ctid::TEXT AS ctid,
                id
            FROM %s
        "#,
        &[&qualified(table)],
    );

    Spi::connect(|client| {
        client
            .select(&sql, None, &[])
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

/// `vectors` as a directory stores them.
fn as_stored(vectors: &[Vec<f32>]) -> Vec<Vec<f32>> {
    vectors
        .iter()
        .map(|x| crate::engine::pages::Packed::of(x).vector())
        .collect()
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
                r#"
                    SELECT *
                    FROM cubelet.index_calibration($1::REGCLASS)
                "#,
                None,
                &[index.into()],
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

/// `table (id, embedding vector(dim))` of `n` clustered unit
/// vectors.
fn unit_table(
    table: &str,
    dim: usize,
    n: usize,
) {
    run_fmt(
        r#"
            CREATE TABLE %s (
                id BIGINT PRIMARY KEY,
                embedding VECTOR(%L)
            )
        "#,
        &[&qualified(table), &dim],
    );
    let rows: Vec<Vec<f32>> =
        deterministic_clustered_vectors(29, n, dim, 8)
            .into_iter()
            .map(|v| {
                let norm =
                    v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / norm).collect()
            })
            .collect();
    bulk_insert_vectors(table, &rows);
}
