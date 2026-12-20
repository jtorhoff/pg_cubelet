#!/usr/bin/env bash
# Builds and installs pgvector (pinned tag) against a pg_config — the local-mode
# prerequisite for pg_cubelet's tests (`CREATE EXTENSION vector` inside `cargo pgrx
# test pg19`). Usage:
#   ./scripts/install-pgvector.sh [pg_config-path] [--force]
# Defaults to the pgrx-managed pg19's pg_config (same one `cargo pgrx test pg19`
# uses); pass an explicit path (e.g. `$(pg_config)`) to target another install,
# such as CI's PGDG Postgres. Idempotent: skips the build if vector.control is
# already present for the pinned version; pass --force to rebuild anyway. Honors
# DESTDIR (make reads it from the environment) to stage the install elsewhere.
set -euo pipefail

PGVECTOR_TAG=v1.0.0
PGVECTOR_VERSION="${PGVECTOR_TAG#v}"

FORCE=0
PG_CONFIG=""
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        *) PG_CONFIG="$arg" ;;
    esac
done
: "${PG_CONFIG:=$(cd "$(dirname "$0")/../pg_cubelet" && cargo pgrx info pg-config pg19)}"

# Under DESTDIR when staging: the system copy says nothing about the staged one.
control_file="${DESTDIR:-}$("$PG_CONFIG" --sharedir)/extension/vector.control"
if [ "$FORCE" -eq 0 ] && [ -f "$control_file" ] \
    && grep -q "default_version = '$PGVECTOR_VERSION'" "$control_file"; then
    echo "pgvector $PGVECTOR_VERSION already installed ($control_file) — skipping. Use --force to rebuild." >&2
    exit 0
fi

echo "Installing pgvector $PGVECTOR_TAG against $PG_CONFIG" >&2

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
git clone --branch "$PGVECTOR_TAG" --depth 1 https://github.com/pgvector/pgvector.git "$tmpdir/pgvector"
# pgvector defaults to -march=native, which crashed with SIGILL on CI's Neoverse-N2 arm64 runners.
# PGVECTOR_PORTABLE=1 drops it everywhere, for a build that runs on other CPUs (CI caches it).
optflags=()
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ] || [ "${PGVECTOR_PORTABLE:-0}" = 1 ]; then
    optflags=(OPTFLAGS=)
fi
make -C "$tmpdir/pgvector" PG_CONFIG="$PG_CONFIG" ${optflags[@]+"${optflags[@]}"}
make -C "$tmpdir/pgvector" PG_CONFIG="$PG_CONFIG" ${optflags[@]+"${optflags[@]}"} install
