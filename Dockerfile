# syntax=docker/dockerfile:1
ARG PG_MAJOR=19

FROM pgvector/pgvector:pg${PG_MAJOR} AS build
ARG PG_MAJOR
RUN [ "$PG_MAJOR" = 19 ] \
    || { echo "pg_cubelet supports PostgreSQL 19 only" >&2; exit 1; }
ARG PGRX_VERSION=0.20.1
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential clang llvm libclang-dev pkg-config curl ca-certificates git \
      postgresql-server-dev-${PG_MAJOR} \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain stable --profile minimal
ENV PATH=/root/.cargo/bin:${PATH}
RUN cargo install cargo-pgrx --version ${PGRX_VERSION} --locked

RUN cargo pgrx init --pg${PG_MAJOR} "$(which pg_config)"
ARG TARGETARCH
# amd64 at the generic x86-64 baseline is ~2.6x slower on the native engine's
# Hamming scan (no POPCNT), so it is built for x86-64-v3: such an image needs AVX2, FMA and
# F16C, Haswell (2013) or later, though some later low-end CPUs lack them
# (cubelet.doctor()'s cpu_paths names what it assumes). arm64 baseline has CNT.
# Cargo config, not RUSTFLAGS, so both builds below get it.
RUN if [ "$TARGETARCH" = amd64 ]; then \
      printf '[build]\nrustflags = ["-C", "target-cpu=x86-64-v3"]\n' \
        > /root/.cargo/config.toml; \
    fi

COPY Cargo.toml Cargo.lock /src/
COPY pg_cubelet/Cargo.toml pg_cubelet/pg_cubelet.control /src/pg_cubelet/
WORKDIR /src/pg_cubelet
# Dependencies first, built by the same command against a stub crate: a source
# change then reuses this layer instead of rebuilding pgrx and its bindings.
RUN mkdir src && echo '::pgrx::pg_module_magic!(name, version);' > src/lib.rs \
    && cargo pgrx install --release --pg-config "$(which pg_config)" \
    && rm -rf src
COPY pg_cubelet/src /src/pg_cubelet/src
COPY pg_cubelet/sql /src/pg_cubelet/sql
# COPY keeps the context's mtimes, which can predate the stub build: touch so
# Cargo rebuilds the crate. target/ goes, so the cache keeps no copy of it.
RUN touch src/lib.rs \
    && cargo pgrx install --release --pg-config "$(which pg_config)" \
    && rm -rf /src/target

FROM pgvector/pgvector:pg${PG_MAJOR}
ARG PG_MAJOR
COPY --from=build /usr/lib/postgresql/${PG_MAJOR}/lib/pg_cubelet.so \
                  /usr/lib/postgresql/${PG_MAJOR}/lib/
COPY --from=build /usr/share/postgresql/${PG_MAJOR}/extension/pg_cubelet* \
                  /usr/share/postgresql/${PG_MAJOR}/extension/
