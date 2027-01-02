# Contributing

## Schema changes and upgrade scripts

From 0.1.0, pg_cubelet's first release, on, a release upgrades in place: install the new files, restart
Postgres, then `ALTER EXTENSION pg_cubelet UPDATE` ([runbook](runbook.md#upgrading-pg_cubelet)). Nothing
upgrades from pg_pinecone, so v0.1.0 is the first base. Anything that changes what `CREATE EXTENSION` builds
(a table, column, constraint, index, event trigger, view, function signature or body in SQL, an operator
class) needs a line in the upgrade script of the cycle, or the upgraded catalog stops matching a fresh
install. The upgrade drill says so (below).

### Where the script lives

`pg_cubelet/sql/pg_cubelet--<prev>--<new>.sql`, one per consecutive release pair. `cargo pgrx install` and
`cargo pgrx package` copy every `sql/pg_cubelet--*--*.sql` next to the generated `pg_cubelet--<new>.sql`, so
the release tarballs carry them. Postgres chains hops (0.1.0 to 0.3.0 runs both scripts).

`pg_cubelet/sql/schema.sql` is the generated install script, committed so a schema change shows in the
diff: `./scripts/schema-snapshot.sh` rewrites it, and CI (`pgrx-tests`) fails while it is stale. Its blocks are
sorted (pgrx's order varies from run to run) and its source-line comments dropped, so it is a review copy, not a
script to run. libpg_query 18.1.0 (Postgres's parser: `brew install libpg_query`; `LIBPG_QUERY` names
another prefix) deparses it, one statement at a time, through `scripts/sql-format.py` (ctypes, so no compiler): comments between statements
stay as written, a function's arguments go one per line with their Rust types in comments (aligned), `RETURNS`, `LANGUAGE` and `AS` start lines (pgrx's comment on the return type or the language ends its line), and other comments inside
a statement go above it. The deparser spells some things its own way (`STRICT` as `RETURNS
NULL ON NULL INPUT`, `$$MODULE_PATHNAME$$`), so the script fails unless the parse tree and the comments match
pgrx's output. A change to it is a change `CREATE EXTENSION` builds: it needs its line in the upgrade script.

The first PR of a cycle bumps `pg_cubelet/Cargo.toml` (and the lockfile):
`default_version` in the control file follows the crate version, and main is that release's line from then
on. The same PR adds `pg_cubelet--<last release>--<new>.sql` (empty is fine): the drill upgrades from the latest
release tag below the crate version (`scripts/upgrade/pick-base.py derive`) and fails, naming the file, when
that script is missing.

### Rules

The restart comes first, so **until `ALTER EXTENSION UPDATE` runs, the new library serves the old catalog**
(its worker idles meanwhile, see [the runbook](runbook.md#after-alter-extension-pg_cubelet-update)); the update
has to follow the restart immediately. Within a cycle:

- **Every function in the previous release's catalog keeps its C symbol and call shape.** pgrx derives the
  symbol from the Rust name (`<name>_wrapper`): don't rename a `#[pg_extern]`, don't change its arguments or
  `RETURNS TABLE` columns. A new SQL signature is a new Rust function (`#[pg_extern(name = "...")]`, an
  overload) next to the old one. `CREATE OR REPLACE` cannot change a result type, a parameter name or drop a
  default: the diff tool says when it needs `DROP` plus `CREATE`. It can change a default's value and keeps the
  function's owner and grants, which `DROP` plus `CREATE` would lose.
- **A removed `#[pg_extern]` is dropped by the script** (`DROP FUNCTION IF EXISTS`). The script runs after the
  restart, so a call to it errors in between.
- **A new `#[pg_extern]` is a plain `CREATE FUNCTION` in the script.** Postgres resolves its symbol in the
  library the session has loaded, so the update cannot come first: with `pg_cubelet` preloaded the session still
  maps the old library and fails with `could not find function "..._wrapper"` (`UPGRADE_ORDER=update-first`
  shows it locally).
- **Table changes are additive with defaults**, and what runs before the update (scans, inserts, VACUUM,
  the worker's maintenance) must work without them. A new column goes last in the Rust `CREATE TABLE` (an
  upgraded table gets it by `ADD COLUMN`, which appends, and the catalog compare checks column order),
  nullable or with a `DEFAULT`. `CHECK` lists only grow.
- **Dropped objects go through `DROP ... IF EXISTS` in the script**, never a rename. The compare ignores the
  stub of a dropped column, but the new library writes the old table until the update: the column must be
  nullable or have a default.
- **Data migrations are idempotent `DO $$ ... $$` blocks**: the script may run on a database that had
  part of it applied by hand.
- **An on-disk layout change bumps the index format version.** The access-method metapage carries
  `format_version` (`FORMAT_VERSION` in `engine/metapage/mod.rs`; pg_cubelet 0.1.0 writes 3). A change to the
  layout of any index page bumps it, and the new build keeps reading and writing every older format a release
  wrote (none yet: 0.1.0 is the first), as Postgres's btree and GIN do. `metapage::decode` is the one place
  block 0's tag and format word are read: an older format still read gets its own `metapage::Format` variant,
  which `MetaPage::format` carries. Every list page reader and writer (the planner, the scan, the insert,
  VACUUM, the maintenance readers, the build) gets its offsets from a `pages::Geometry` built from that format,
  and `Geometry::within` and `Geometry::layout` are the only matches on it: a new variant does not compile until
  they size and lay out its pages, and an index works across the update without a REINDEX. The 55000 refusal
  names the formats in `Format::ALL`, or for a known format with another layout, that format's layouts. A
  REINDEX only gains what the new format adds, which the changelog says. An update rewrites no index, so an
  index keeps its format until `REINDEX`; the change ships tests of each released format at each entry point.
  Any format or page layout a build does not read (a newer one after a downgrade, an older one only a
  development build wrote) raises 55000 `REINDEX it` (`metapage::read`) rather than misread it; nothing answers
  for it in a degraded mode, and there is no rebuild helper. While a format is unreleased, a change to its list
  pages bumps `LAYOUT_VERSION` instead, the second byte of the same word (pg_cubelet 0.1.0 writes layout 5), and no
  format number is spent: no release wrote the older layout, so a build refuses it like any format it does not
  read. Once a format ships, a layout change takes a new format, with its own `metapage::Format` variant.
  The metapage struct itself carries a layout tag (`META_TAG`, 9): a change to the metapage's own fields that
  a reader could misread takes a new tag, which keeps reading the released ones. While the format is unreleased,
  so does a change to the centroid directory's pages.
- A changed operator class or access method is hand-written (`SELECT cubelet._install_opclasses();` is
  idempotent and adds missing opclasses, with the new library: the update runs after the restart). Existing
  indexes keep the opclasses they were built with. A member added to an existing operator class cannot pass
  the compare (`ALTER OPERATOR FAMILY ... ADD` dumps as a loose member, `CREATE OPERATOR CLASS` lists its
  members inline): add a new operator class.

### Authoring loop

1. Bump the version if this is the first change of the cycle.
2. Ask the diff tool what changed. The base schema needs no build, a release tarball carries it:

   ```sh
   (cd pg_cubelet && cargo pgrx schema pg19 --out /tmp/head.sql)
   gh release download v0.1.0 -p 'pg_cubelet-0.1.0-pg19-linux-x86_64.tar.gz' -D /tmp/pg_cubelet-upgrade-base/v0.1.0
   scripts/upgrade/diff-schema.py /tmp/pg_cubelet-upgrade-base/v0.1.0/pg_cubelet-0.1.0-pg19-linux-x86_64.tar.gz /tmp/head.sql
   ```

   (Use the `darwin-arm64` tarball on a Mac. To build the base from its tag instead:
   `git worktree add /tmp/pg_cubelet-base v0.1.0`, then the same `cargo pgrx schema` there.) The output is a
   proposal: SQL for functions, event triggers, views and indexes; `CHECK BY HAND` for tables; a list of
   operators, opclasses, types and the access method only a human can write. Nothing is applied for you.
3. Copy what applies into `pg_cubelet/sql/pg_cubelet--<prev>--<new>.sql`.
4. Run the drill: `scripts/upgrade-drill.sh v0.1.0 [pg_config]` (the usual base is
   `scripts/upgrade/pick-base.py derive`; `UPGRADE_BASES=<tag>` overrides it). It builds this tree with
   `cargo pgrx package`, replaces pg_cubelet files in that Postgres install (never aim it at a live server) and
   needs pgvector there (`scripts/install-pgvector.sh`). `UPGRADE_ORDER=update-first` runs the old order: it
   fails as soon as the script creates a C function.

### What the upgrade drill checks

For the given `pg_config`, from the base release's tarball, on a scratch cluster:

- installs the released tarball (checked against its `.sha256`; a missing one fails the drill unless
  `UPGRADE_ALLOW_UNVERIFIED=1`, for local runs; `UPGRADE_BASE_TARBALL` names a local build) and builds a fixture: a
  clustered index with a filter column and a maintenance schedule (600 rows over its `small_n_threshold`
  of 50: a flat one has one zero centroid and no calibration) and an index `create_index` built;
- builds this tree, swaps its files in, restarts Postgres and runs `ALTER EXTENSION pg_cubelet UPDATE`;
- **catalog**: `pg_dump --schema-only` of the extension's objects (normalized: comments, OIDs, order, the
  stubs of dropped columns), `extconfig` and the extension's comment are identical to a fresh
  `CREATE EXTENSION` in a second database;
- **per-table objects**: the fixture's own schema (`pg_dump --schema-only -n fx`) is identical before and
  after the update. An update that rewrites it has to say so in the runbook, and the drill's expectation
  changes with it;
- **function**: `maintenance_status()`, every search and its plan return what they returned before, also in
  the window between restart and update (new library, old catalog); `worker_version()` shows `compiled` newer
  there and equal after the update; after it, `create_index` builds an index, the fixture's takes
  inserts and `doctor()` reports no failure;
- **native indexes**: each keeps the format word the base wrote, its calibration and its `relfilenode` (the update
  rebuilds nothing) and reads as format 3 through `cubelet.index_format()`. A new index writes format 3. A
  base whose native indexes have an older format word fails the drill: the next format change adds the
  check that they still read and write.

CI does not run the drill; it runs by hand. Until a release follows 0.1.0 there is no base: `pick-base.py derive`
prints nothing.

## Errors

A user-facing error is an `errors::SqlError`: a real SQLSTATE, a message that says what is wrong, and a
HINT that names the next SQL to run. `error!()` raises XX000 and is only for can't-happen internals
(extension-owned SQL failing, a catalog lookup that cannot miss); mark each one `// internal` on the line
above. `scripts/check-error-macros.py` (the `lint` job) fails on an unmarked `error!()`, on
`ereport!(ERROR, ..)` (a WARNING/NOTICE with a SQLSTATE is fine) and on `error_with_hint()`. A NOTICE or
WARNING goes through `errors::Notice`, with `.detail()` and `.hint()`: the script fails on a raw `notice!()` or
`warning!()`. A `panic!`, an `.expect()` or an `unreachable!()` is XX000 too, and by its nature says "can't
happen": it needs no mark, but must not be reachable by what a user does.

| Class | SQLSTATE | Constructor | Example |
|---|---|---|---|
| bad argument value or unknown name | 22023 | `invalid` | `metric 'bogus' is not supported` |
| vector content (dimension, non-finite) | 22000 | `bad_data` | `cannot index a vector with a non-finite value` |
| indexed, but in the wrong state | 55000 | `wrong_state` | `index metapage has unknown version` |
| column not on the table | 42703 | `undefined_column` | `filter column x not found on public.t` |
| column of a type the index cannot take | 42804 | `wrong_type` | `column x of public.t has type text, not vector or halfvec` |
| refused by design | 0A000 | `unsupported` | `partial indexes are not supported` |
| privilege | 42501 | `no_privilege` | `must own the table` |
| dimension or row caps | 54000 | `limit` | `supports at most N dimensions` |
| busy: worth a retry | 40001 | `SqlError::new` | `index public.x changed under this scan` |
| unreadable native index page | XX002 | `corrupt_index` | `corrupt list page`; the HINT is `REINDEX INDEX <name>`, or during a build the statement to run again |

A shape Postgres already names keeps its code (the 42703 and 42804 rows above, 42809 wrong relation kind),
not `invalid`. Keep the prefix (`cubelet.create_index: ...`) in the message, since docs and tests key
on it; the fix, which used to follow ` — `, is the HINT.

## Unsafe code

Unsafe code lives at the Postgres boundary: the `am/` callbacks and the safe wrappers in `pg.rs`,
`engine/buffer.rs`, `engine/heap.rs`, `engine/cache.rs`, `engine/shared.rs`, `engine/sorter.rs`,
`engine/metapage/mod.rs`, `engine/calibration_queries.rs`, `vector.rs` and `guard.rs`, plus the SIMD kernels, the reloptions' registration and layout (`engine/options.rs`), the
planner's and the build's structs where the engine is handed them (`engine/scan/mod.rs`, `engine/filter.rs`,
`engine/build/`), and the worker's own: its signal handling, its top-level statements
(`worker/top_level.rs`), its registrations (`worker/handle.rs`) and the shared memory `worker/wake.rs`
declares. Everything else uses those wrappers. A module with no unsafe code says
`#![forbid(unsafe_code)]`; keep it there. Every `unsafe` block carries a `// SAFETY:` comment that says why
it is sound (clippy's `undocumented_unsafe_blocks`, which the `pgrx-tests` job denies).

## Provenance

The quantiser and scan algorithms are implemented from their published papers, not from anyone's code. A
module that implements a published algorithm names the paper in its header (`engine/rotation.rs`,
`engine/rabitq.rs` and `engine/kernel.rs` cite Gao and Long's RaBitQ, SIGMOD 2024, the fast Walsh-Hadamard
literature and the byte-lookup popcount paper) and carries the line "Clean-room from the papers: no code
from any proprietary or third-party implementation". When you add such a module:

- Cite the paper (authors, venue, year) in the module header, and the formula or section you implement
  where it is not obvious.
- Do not copy or translate code from another implementation (proprietary or third-party, e.g. pgvector,
  pgvectorscale, FAISS). Reading a paper's pseudocode is fine; transcribing someone's source is not. If code from a
  third party is needed, review its licence first and attribute it in the file and in `LICENSE`'s notices.
- Test the math against an independent evaluation (the f64 oracle in `engine/testkit.rs` is written from the
  formulas, with no code shared with the implementation), not against the implementation's own output.
