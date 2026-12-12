# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repo.

## What this is

pg_cubelet: a Postgres extension that indexes a pgvector column in-process (a fork of Pinecone's
pg_pinecone, native engine only): the `cubelet` index access method, IVF lists of RaBitQ codes.
Rust + [pgrx](https://github.com/pgcentralfoundation/pgrx), one crate: `pg_cubelet`.

## Build & test

```bash
./scripts/install-pgvector.sh            # one-time: pgvector into the pgrx-managed Postgres
cd pg_cubelet && cargo pgrx test pg19 <filter>   # tests for what you touched (pg17, pg18 likewise)
```

The dev profile builds `pg_cubelet` at opt-level 2 (debug assertions stay on): the full suite takes ~4 min
(measured 2026-12-10, pg19). Still leave it to CI (`--profile ci-test`) unless asked.

Before pushing, run what CI runs:

```bash
cargo +nightly-2026-12-10 fmt --all -- --check   # rustfmt.toml uses nightly options; the CI pin
rustfmt +nightly-2026-12-10 --edition 2024 --check pg_cubelet/src/tests/*.rs   # include!d, so cargo fmt skips them
python3 scripts/check-error-macros.py
cargo clippy --workspace --all-targets --no-default-features --features pg_cubelet/pg19 -- -D warnings
cargo clippy --workspace --all-targets --no-default-features --features pg_cubelet/pg19,pg_cubelet/pg_test -- -D warnings
./scripts/schema-snapshot.sh --check pg19   # after a schema change drop --check to refresh pg_cubelet/sql/schema.sql (needs libpg_query 18.1.0)
```

CI required checks: `pgrx-tests-pg19`, `docker-pg19`, `lint`.
Main requires green CI; don't merge red.
Before opening a PR you **must** run `/code-review` locally on the branch and fix what it finds.

Diagnosing an install: `SELECT * FROM cubelet.doctor()` lists version, preload, pgvector, operator
classes, indexes this build cannot read, the worker and parked maintenance as `ok`/`warn`/`fail` with a
hint. A new setup or failure check belongs in `pg_cubelet/src/doctor.rs`, and an error about setup should
point at it.

## Invariants that bite

- **Upgrades are in place from 0.1.0 on** (pg_cubelet's first release; nothing upgrades from pg_pinecone). Anything that changes what `CREATE EXTENSION`
  builds needs a line in `pg_cubelet/sql/pg_cubelet--<prev>--<new>.sql`, or `scripts/upgrade-drill.sh` fails.
  Full rules in [docs/contributing.md](docs/contributing.md).
- **Don't break a shipped `#[pg_extern]`.** Its C symbol and call shape must stay until an
  upgrade script drops it. New SQL signature = new Rust function, not a changed one.
- **The restart precedes the update**, so the new library serves the old catalog for a
  window. Code that runs before `ALTER EXTENSION UPDATE` must work without new columns/kinds.
- **On-disk layout changes bump the index format version** (`FORMAT_VERSION` in
  `engine/metapage/mod.rs`) and add a reader branch or a refusal. Exceptions (unreleased list page
  layouts, the metapage's own tag): [docs/contributing.md](docs/contributing.md#rules).
- **User-facing errors are `errors::SqlError` with a real SQLSTATE and a HINT naming the next SQL to run.**
  `error!()` is XX000: only for can't-happen internals, marked `// internal`; `scripts/check-error-macros.py`
  enforces it. Codes: docs/contributing.md#errors.
- **Clean-room provenance.** Algorithm modules are implemented from published papers only —
  no code from any proprietary or third-party implementation. Cite the
  paper in the module header; test against an independent oracle, not another implementation.

## Conventions

- Keep comments and PR text short; state the why in as few words as possible.
- Match the surrounding code's idiom and comment density.
- New behavior ships with a `#[pg_test]`; a bug fix ships with a test that fails without it.
- User-facing changes get a `CHANGELOG.md` entry under Unreleased; a new SQL function or GUC also goes in
  [docs/reference.md](docs/reference.md).
- Scope narrowly: change what the task names and what breaks without it. List adjacent cleanups (tooling,
  docs, CI) in the PR and ask before doing them.
- See [docs/contributing.md](docs/contributing.md) for the upgrade-script authoring loop and
  the full schema-change checklist, and the [runbook](docs/runbook.md) for operational detail.
