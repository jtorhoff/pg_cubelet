# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repo.

## What this is

pg_cubelet: a Postgres extension that indexes a pgvector column in-process (a fork of Pinecone's
pg_pinecone, native engine only): the `cubelet` index access method, IVF lists of RaBitQ codes.
Rust + [pgrx](https://github.com/pgcentralfoundation/pgrx), one crate: `pg_cubelet`.

## Build & test

```bash
./scripts/install-pgvector.sh            # one-time: pgvector into the pgrx-managed Postgres
cd pg_cubelet && cargo pgrx test pg19 <filter>   # tests for what you touched
```

The dev profile builds `pg_cubelet` at opt-level 2 (debug assertions stay on): the full suite takes ~4 min
(measured 2026-12-10, pg19). Still leave it to CI (`--profile ci-test`) unless asked.

Before pushing, run what CI runs:

```bash
cargo fmt --all -- --check
rustfmt --edition 2024 --check pg_cubelet/src/tests/*.rs   # include!d, so cargo fmt skips them
cargo fmt --manifest-path bench/vector/kernels/Cargo.toml -- --check   # outside the workspace
python3 scripts/check-error-macros.py
python3 -m unittest discover -s scripts/upgrade/tests
cargo deny check   # advisories, licenses, sources and bans (deny.toml)
cargo clippy --workspace --all-targets --no-default-features --features pg_cubelet/pg19 -- -D warnings
cargo clippy --workspace --all-targets --no-default-features --features pg_cubelet/pg19,pg_cubelet/pg_test -- -D warnings
cargo clippy --manifest-path bench/vector/kernels/Cargo.toml --locked --bins -- -D warnings   # includes engine files, outside the workspace
cargo run --release --manifest-path bench/vector/kernels/Cargo.toml --locked --bin kernels -- --quick   # x86-64 only: elsewhere it checks nothing
./scripts/schema-snapshot.sh --check pg19   # after a schema change drop --check to refresh pg_cubelet/sql/schema.sql (needs libpg_query 18.1.0)
./scripts/crash-drill.sh   # after a change to what is WAL-logged or to VACUUM: kills its own cluster, minutes long
```

Also required, though CI does not run it yet:

```bash
cargo machete   # unused dependencies
```

The crate's `[lints]` (`undocumented_unsafe_blocks`, `ptr_as_ptr`, `unused_qualifications`) are
requirements: fix a warning, don't `allow` it.

CI required checks: `pgrx-tests-pg19-amd64`, `docker-pg19`, `lint`.
Main requires green CI; don't merge red.
Before opening a PR you **must** run `/cubelet-code-review` locally on the branch and fix what it finds.

Diagnosing an install: `SELECT * FROM cubelet.doctor()` returns one `ok`/`warn`/`fail` row per check, with a
hint; the checks are listed in [docs/reference.md](docs/reference.md#cubeletdoctor). A new setup or failure
check belongs in `pg_cubelet/src/doctor.rs` and in that table, and an error about setup should point at it.

## Invariants that bite

- **Upgrades are in place from 0.1.0 on** (pg_cubelet's first release; nothing upgrades from pg_pinecone). Anything that changes what `CREATE EXTENSION`
  builds needs a line in `pg_cubelet/sql/pg_cubelet--<prev>--<new>.sql`, or `scripts/upgrade-drill.sh` fails.
  Full rules in [docs/contributing.md](docs/contributing.md).
- **Don't break a shipped `#[pg_extern]`.** Its C symbol and call shape must stay until an
  upgrade script drops it. New SQL signature = new Rust function, not a changed one.
- **The restart precedes the update**, so the new library serves the old catalog for a
  window. Code that runs before `ALTER EXTENSION UPDATE` must work without new columns/kinds.
- **On-disk layout changes bump the index format version** (`FORMAT_VERSION` in
  `engine/metapage/mod.rs`; exceptions for unreleased list page layouts and the metapage's own tag:
  [docs/contributing.md](docs/contributing.md#rules)) and keep every older format a release wrote readable
  and writable, as btree and GIN do: no refusal, no required REINDEX.
- **User-facing errors are `errors::SqlError` with a real SQLSTATE and a HINT naming the next SQL to run.**
  `error!()` is XX000: only for can't-happen internals, marked `// internal`; `scripts/check-error-macros.py`
  enforces it. Codes: docs/contributing.md#errors.
- **No SQL is built in Rust, no exceptions, tests included.** A statement is a string literal (or a `concat!` of
  literals) and its values are `$n` SPI arguments. Where no `$n` can go (a name; DDL, `SET`, `REINDEX` and other
  statements that take no parameters), Postgres builds the text: `spi::format_sql` or `pg_catalog.format()` in a
  query, `%I` for a name and `%L` for a value, each passed as an argument; `%s` only for SQL that is itself a
  literal or `format_sql`'s. PL/pgSQL: `EXECUTE format(...) USING`. Never `format!`, `push_str`, `+` or
  `.replace` into SQL. The same holds for the SQL a message, HINT or NOTICE shows, and for a name it quotes: both
  come from `format_sql` (read-only SPI, so safe in a scan on a standby); prose may surround its output. No
  `quote_identifier`, `quote_ident`, `quote_literal` or hand-made quoting anywhere.
- **Clean-room provenance.** Algorithm modules are implemented from published papers only —
  no code from any proprietary or third-party implementation. Cite the
  paper in the module header; test against an independent oracle, not another implementation.

## Conventions

- Keep comments and PR text short; state the why in as few words as possible.
- Match the surrounding code's idiom and comment density.
- Blank line before a `return` and before a function's tail expression, unless it is the first statement in
  its block (e.g. a body that is only the returned value). Any comments on it stay attached below the blank line.
- 70 columns for every Rust source line, comments and string literals included (`max_width = 70`).
  Stable rustfmt neither wraps comments nor splits strings, so wrap those by hand; count characters, not
  bytes.
- SQL in a Rust string literal goes through `pgfmt --style mozilla`: pipe the statement through
  it and paste the result back at the literal's indentation. Then always re-check the result: every line,
  `--` comments included, within 70 columns counting the Rust indentation (pgfmt joins lines wrapped by
  hand), and the comments still in place and in order (it can move them).
- New behavior ships with a `#[pg_test]`; a bug fix ships with a test that fails without it.
- User-facing changes get a `CHANGELOG.md` entry under Unreleased; a new SQL function or GUC also goes in
  [docs/reference.md](docs/reference.md).
- Scope narrowly: change what the task names and what breaks without it. List adjacent cleanups (tooling,
  docs, CI) in the PR and ask before doing them.
- See [docs/contributing.md](docs/contributing.md) for the upgrade-script authoring loop and
  the full schema-change checklist, and the [runbook](docs/runbook.md) for operational detail.
