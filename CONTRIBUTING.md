# Contributing to pg_cubelet

Thanks for your interest in pg_cubelet. Contributions start with an issue.

## Report a bug

Open a [GitHub issue](https://github.com/jtorhoff/pg_cubelet/issues) and include:

- The pg_cubelet version (`SELECT extversion FROM pg_extension WHERE extname = 'pg_cubelet';`)
- The PostgreSQL version (`SELECT version();`) and your operating system
- The steps to reproduce and the full error message

To report a security issue, don't open an issue. Follow [SECURITY.md](SECURITY.md) instead.

## Propose a change

1. Open an issue that describes the problem and the change you'd like to make.
2. A maintainer replies, and you agree on the approach in the issue.
3. If the change goes ahead, a maintainer either makes it or gives you access to open a pull
   request for it.

Maintainers review pull requests only for changes agreed in an issue. This keeps the roadmap and
the upgrade path consistent across releases.

## Set up a development environment

This section is for contributors a maintainer has asked to open a pull request. To install
pg_cubelet and use it, follow the [quickstart](README.md#quickstart) instead.

You need PostgreSQL 19, Rust 1.99.1+, and [cargo-pgrx](https://github.com/pgcentralfoundation/pgrx) 0.20.1:

```bash
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg19=download          # or point --pg19 at an existing pg_config
./scripts/install-pgvector.sh            # pgvector into the pgrx-managed Postgres
```

Before you push:

```bash
(cd pg_cubelet && cargo pgrx test pg19)    # extension tests
cargo fmt --all
```

and the checks CI's `lint` and `pgrx-tests` jobs run, listed in [CLAUDE.md](CLAUDE.md#build--test) under
"Before pushing": `cargo fmt --all` and a plain `cargo clippy` leave out the test files, the bench crate and the
repo's own scripts, any of which turns CI red.

When you open the pull request:

- Target `main`, link the issue, and keep the title and description short.
- Fill in the [PR checklist](.github/pull_request_template.md). Schema changes need an upgrade
  script that passes `scripts/upgrade-drill.sh`, and a touched `#[pg_extern]` keeps its C symbol and call shape
  until a script drops it.
- CI must be green (`pgrx-tests`, `docker-pg19`, `lint`) before merge.

Two kinds of changes have extra rules. If your change touches the schema or on-disk format, read the
[upgrade-script rules](docs/contributing.md#schema-changes-and-upgrade-scripts). If it touches
the search algorithms, read the [provenance rules](docs/contributing.md#provenance): implement from
published papers, never from another codebase.

## License

By contributing, you agree that your work is licensed under the [Apache License 2.0](LICENSE).
