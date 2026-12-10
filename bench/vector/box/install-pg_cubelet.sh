#!/usr/bin/env bash
# usage: install-pg_cubelet.sh <tarball>   (env: PG_MAJOR=17|18, default 17; PG_CONFIG)
# The tarball holds pg_cubelet.so, pg_cubelet.control and pg_cubelet--<version>.sql for this PG_MAJOR, built for
# linux x86_64 (`cargo pgrx package --pg-config <pg_config>` in pg_cubelet/, then tar the output). pg_cubelet has no
# release tarballs yet.
set -euo pipefail
TARBALL=${1:?path of a pg_cubelet tarball}
PG_MAJOR=${PG_MAJOR:-17}
PG_CONFIG=${PG_CONFIG:-/usr/lib/postgresql/$PG_MAJOR/bin/pg_config}
echo "$(sha256sum "$TARBALL")"

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
tar -xzf "$TARBALL" -C "$STAGE"
one() { local f; f=$(find "$STAGE" -type f -name "$1"); [ "$(printf '%s\n' "$f" | grep -c .)" = 1 ] || { echo "expected one $1 in the tarball" >&2; exit 1; }; echo "$f"; }
lib=$(one pg_cubelet.so)
control=$(one pg_cubelet.control)
VERSION=$(sed -n "s/^default_version *= *'\(.*\)'.*/\1/p" "$control")
sql=$(one "pg_cubelet--$VERSION.sql")

PKGLIBDIR=$("$PG_CONFIG" --pkglibdir)
EXTDIR=$("$PG_CONFIG" --sharedir)/extension
sudo rm -f "$PKGLIBDIR/pg_cubelet.so"
sudo install -m 755 "$lib" "$PKGLIBDIR/"
sudo install -m 644 "$control" "$sql" "$EXTDIR/"
if ldd "$PKGLIBDIR/pg_cubelet.so" | grep -q 'not found'; then ldd "$PKGLIBDIR/pg_cubelet.so" >&2; exit 1; fi
echo "installed pg_cubelet $VERSION: $(sha256sum "$PKGLIBDIR/pg_cubelet.so" | cut -c1-16)... in $PKGLIBDIR, control and sql in $EXTDIR"
