# pg_pinecone

[![CI](https://github.com/pinecone-io/pg_pinecone/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pinecone-io/pg_pinecone/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

An open-source PostgreSQL extension that adds a vector index access method, `pinecone`, to the
Postgres database you already run. Keep your tables and your pgvector queries; the index searches
them in Postgres, with no account or network access.

- **IVF with RaBitQ codes**: a small index (about one bit per dimension, plus the clustering) that
  rescores a candidate pool with the exact distance, calibrated at build time to a target recall.
- **Filtered search**: an index can carry one filter column, such as a tenant ID, and applies the
  filter during the search instead of after it.
- **pgvector compatible**: index existing `vector` columns as they are, with pgvector's
  `vector_cosine_ops`, `vector_l2_ops` and `vector_ip_ops` operator classes and its distance operators.
- **Maintenance built in**: `pinecone.index_drift()` measures how far inserts have moved the index
  from its build, and an optional background worker rebuilds scheduled indexes past a threshold.

## Quickstart

**Requirements:** PostgreSQL 17, 18 or 19, superuser access, and [pgvector][pgvector] installed on the
server.

Install it one of three ways:

- **Prebuilt release**: download the archive for your platform and Postgres version from the
  [releases page](https://github.com/pinecone-io/pg_pinecone/releases) and copy its files into your
  Postgres installation, as step 1 of the [quickstart][quickstart] shows.
- **Docker**: [`pineconeteam/pg_pinecone`](https://hub.docker.com/r/pineconeteam/pg_pinecone) is the
  [`pgvector/pgvector`](https://hub.docker.com/r/pgvector/pgvector) image with `pg_pinecone` added.
  `pg17`, `pg18`, and `latest` track the current release (`latest` is Postgres 18):
  `docker run -d -e POSTGRES_PASSWORD=secret pineconeteam/pg_pinecone:pg17`
  (add `-c shared_preload_libraries=pg_pinecone` for the background maintenance worker).
- **PGXN**: with Rust, cargo-pgrx 0.20.1, and the [PGXN client](https://pgxn.github.io/pgxnclient/),
  `pgxn install pg_pinecone` builds the [PGXN release](https://pgxn.org/dist/pg_pinecone/) for the
  `pg_config` on your `PATH`.

Then create the extensions and index a vector column:

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_pinecone;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES (1, '[1,2,3]'), (2, '[4,5,6]'), (3, '[7,8,9]');

-- CREATE INDEX ... USING pinecone (embedding vector_cosine_ops), in one call.
SELECT pinecone.create_index('items', 'embedding');

SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
```

`pinecone.create_index(tbl, col, metric => 'l2', filter_column => 'tenant_id')` picks another metric
(`cosine`, `l2` or `ip`) and a filter column; a plain `CREATE INDEX ... USING pinecone` works too. The
[SQL reference](docs/reference.md) lists every function and setting.

## Deploy

One-click Postgres 18 with pg_pinecone already installed:

- **[Railway](https://railway.com/deploy/pg-pinecone)**: a database and a connection URL.
- **[Render](https://render.com/deploy?repo=https://github.com/pinecone-io/pg_pinecone_render)**:
  a private service. Other services in the same workspace and region connect over the private
  network.

## Examples

| Project | What it shows |
|---|---|
| [Filtered search on the Met collection](https://github.com/pinecone-io/pg-pinecone-examples/tree/main/filtered-search-with-pg-pinecone) | The same filtered SQL on pgvector HNSW and pg_pinecone over 503,480 artworks. pg_pinecone returns a full, accurate page on 93% of searches; default HNSW on 7%. Runs locally with no API key. |

More sample apps: [pg-pinecone-examples](https://github.com/pinecone-io/pg-pinecone-examples).

## Build from source

pg_pinecone is built with [pgrx](https://github.com/pgcentralfoundation/pgrx). You need a Rust
toolchain and the headers of the Postgres you're building for (`pg_config` on your `PATH`, or
pass its path to `--pg-config`).

```bash
git clone https://github.com/pinecone-io/pg_pinecone.git
cd pg_pinecone/pg_pinecone
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg17 "$(which pg_config)"   # --pg18/--pg19 for PostgreSQL 18/19
cargo pgrx install --release                  # builds and installs into that Postgres
```

`cargo pgrx install` writes the extension into the Postgres `pg_config` points at; then
`CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone;` as above. On x86_64 the build targets your
own CPU, so it runs anywhere you build it. For running the tests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Verifying releases

Release tarballs, the source zip, and the SBOM
(`pg_pinecone-<version>.cdx.json`) carry GitHub build-provenance attestations. The Docker
images are also signed with keyless cosign. Pin the signer to this repo's release workflows
on `main` or a `v*` tag; a run from any other branch is not a release.

```bash
ID='^https://github\.com/pinecone-io/pg_pinecone/\.github/workflows/(release|docker-publish)\.yml@refs/(heads/main|tags/v.+)$'

gh attestation verify pg_pinecone-<version>-pg18-linux-x86_64.tar.gz \
  --repo pinecone-io/pg_pinecone --cert-identity-regex "$ID"
gh attestation verify oci://pineconeteam/pg_pinecone:<version>-pg18 \
  --repo pinecone-io/pg_pinecone --cert-identity-regex "$ID"

cosign verify pineconeteam/pg_pinecone:<version>-pg18 \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp "$ID"
```

## Documentation

- [SQL reference](docs/reference.md): every function, setting, and error message
- [Operator runbook](docs/runbook.md): monitoring, upgrades, and maintenance; start with `SELECT * FROM pinecone.doctor()`
- [Changelog](CHANGELOG.md)

## Support

- **Questions and feedback**: the [Pinecone Discord community](https://discord.gg/tJ8V62S3sH)
- **Bugs and feature requests**: [GitHub issues](https://github.com/pinecone-io/pg_pinecone/issues)
- **Security issues**: see [SECURITY.md](SECURITY.md)

## Contributing

Start with an issue. See [CONTRIBUTING.md](CONTRIBUTING.md) for how proposals and pull requests
work.

## License

[Apache License 2.0](LICENSE)

<!-- Links -->
[pgvector]: https://github.com/pgvector/pgvector
[quickstart]: https://docs.pinecone.io/guides/pg-pinecone/quickstart
