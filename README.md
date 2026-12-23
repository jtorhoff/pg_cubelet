# pg_cubelet

[![CI](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jtorhoff/pg_cubelet/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

> [!NOTE]
> pg_cubelet is under active development and is not ready for production use.

An open-source PostgreSQL extension that adds a vector index access method, `cubelet`, to the
Postgres database you already run. Keep your tables and your pgvector queries; the index is built,
stored and searched inside Postgres, in WAL-logged pages like any other index's, with no account or
network access.

- **IVF with RaBitQ codes**: a build clusters the rows into lists and stores each vector as a code of
  about one bit per dimension. A search scores the codes in the lists nearest the query, then rescores
  the best candidates with the exact distance, read from the table. The build measures how many lists
  and candidates that takes for a target recall (0.95 by default).
- **Filtered search**: an index can carry one integer or text filter column, such as a tenant ID, and
  applies an equality filter on it during the search instead of after it. When few rows match, it
  rescores all of them, so the result is exact.
- **pgvector compatible**: index existing `vector` and `halfvec` columns as they are, with pgvector's
  distance operators and operator classes of the same names: `vector_cosine_ops`, `vector_l2_ops` and
  `vector_ip_ops` (`halfvec_..._ops` for `halfvec`).
- **Maintenance built in**: inserts join the nearest list, and `VACUUM` splits lists that have grown too
  long. An optional background worker rebuilds a scheduled index once its searches have wasted a
  rebuild's worth of work, and an index created on a small or empty table once the table has grown.
  `cubelet.index_overread()` tests how much more a search reads than it would after a rebuild.

## Quickstart

**Requirements:** PostgreSQL 19, superuser access, and [pgvector][pgvector] installed on the
server.

Install it one of two ways:

- **From source**: see [Build from source](#build-from-source).
- **Docker**: the [Dockerfile](Dockerfile) builds the [`pgvector/pgvector`](https://hub.docker.com/r/pgvector/pgvector)
  image with `pg_cubelet` added (Postgres 19):
  `docker build -t pg_cubelet .`, then `docker run -d -e POSTGRES_PASSWORD=secret pg_cubelet`
  (add `-c shared_preload_libraries=pg_cubelet` for the background maintenance worker).

Then create the extensions and index a vector column:

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_cubelet;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES (1, '[1,2,3]'), (2, '[4,5,6]'), (3, '[7,8,9]');

-- CREATE INDEX ... USING cubelet (embedding vector_cosine_ops), in one call.
SELECT cubelet.create_index('items', 'embedding');

SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
```

`cubelet.create_index(tbl, col, metric => 'l2', filter_column => 'tenant_id')` picks another metric
(`cosine`, `l2` or `ip`) and a filter column; a plain `CREATE INDEX ... USING cubelet` works too. The
[SQL reference](docs/reference.md) lists every function and setting.

## Build from source

pg_cubelet is built with [pgrx](https://github.com/pgcentralfoundation/pgrx). You need a Rust
toolchain and the headers of the Postgres you're building for (`pg_config` on your `PATH`, or
pass its path to `--pg-config`).

```bash
git clone https://github.com/jtorhoff/pg_cubelet.git
cd pg_cubelet/pg_cubelet
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg19 "$(which pg_config)"
cargo pgrx install --release                  # builds and installs into that Postgres
```

`cargo pgrx install` writes the extension into the Postgres `pg_config` points at; then
`CREATE EXTENSION vector; CREATE EXTENSION pg_cubelet;` as above. The vector kernels pick AVX-512,
AVX2 or NEON at runtime, so no `target-cpu` flag is needed. For running the tests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Documentation

- [SQL reference](docs/reference.md): every function, setting, and error message
- [Operator runbook](docs/runbook.md): monitoring, upgrades, and maintenance; start with `SELECT * FROM cubelet.doctor()`
- [Changelog](CHANGELOG.md)

## Support

- **Questions, bugs and feature requests**: [GitHub issues](https://github.com/jtorhoff/pg_cubelet/issues)
- **Security issues**: see [SECURITY.md](SECURITY.md)

## Contributing

Start with an issue. See [CONTRIBUTING.md](CONTRIBUTING.md) for how proposals and pull requests
work.

## Origin

pg_cubelet is a fork of [pg_pinecone](https://github.com/pinecone-io/pg_pinecone) by Pinecone Systems, Inc.,
keeping its native engine and dropping the parts that call Pinecone's service. It is not affiliated with or
endorsed by Pinecone. Moving from pg_pinecone: see the [runbook](docs/runbook.md#moving-from-pg_pinecone).

## License

[Apache License 2.0](LICENSE); see [NOTICE](NOTICE).

<!-- Links -->
[pgvector]: https://github.com/pgvector/pgvector
