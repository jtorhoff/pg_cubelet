# Benchmarks

Harnesses, configs, dataset scripts and the write-ups behind pg_cubelet's performance numbers. Of these CI
(`.github/workflows/ci.yml`) builds only the Rust crate `vector/kernels`: `lint` checks its format, `pgrx-tests`
lints it and runs its `kernels` bin with `--quick`, and `simd-bench` runs the others but `groups` and `minibatch`.
Those two, the Python harness and the scripts run by hand.

| dir | measures |
|---|---|
| [`vector/`](vector/README.md) | Filtered and unfiltered ANN search: pgvector hnsw / ivfflat / halfvec against pg_cubelet's native engine; residual `WHERE` filters and the iterative scan, on synthetic data, SIFT1M, wiki_dpr 768d and Cohere wikipedia-22-12 768d |

## Common setup

- State, downloads and scratch clusters live in `bench/.data/` (gitignored). Move them with `PG_CUBELET_BENCH_DATA=/path`.
- The Postgres under test is `PG_CUBELET_BENCH_PG` (an install prefix with `bin/pg_ctl`). `vector/` defaults to a pgrx-managed
  PG 19 (`~/.pgrx/19.0/pgrx-install`) that has pgvector. pgrx's own PG is a `--enable-cassert` build: fine for plumbing and
  recall, not for timing.
- Build pg_cubelet into a private pgrx home (`PGRX_HOME`), never into one other worktrees install into.
- The Python venv is `vector/.venv` (verified with Python 3.14). Paths must not contain spaces.

## Smoke command (verified 2026-10-12; sizes and timings in `vector/README.md`)

From `bench/vector` (`PG_CUBELET_BENCH_PG` needs pgvector and pg_cubelet installed: see "Install pg_cubelet" in `vector/README.md`):

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export PG_CUBELET_BENCH_DATA="$(cd .. && pwd)/.data" PG_CUBELET_BENCH_PG=/path/to/postgres-install-prefix
scripts/download-datasets.sh sift                # 168 MB; `wikidpr` is 5.3 GB
.venv/bin/python run.py --config configs/smoke-native.yaml \
    --data-dir "$PG_CUBELET_BENCH_DATA/vector/pgdata-smoke" -v      # 50k x 768d, 411 s
```

Results land in `vector/results/` (one JSON and one markdown file per run), gitignored. The committed write-ups are the records of past runs:

- `vector/REPORT-residual-filter.md`: iterative scan vs pgvector, 1M x 768d, 2026-10-07.
- `vector/REPORT-halfvec.md`: pgvector halfvec vs FP32 hnsw and native, 1M x 768d, 2026-10-16.
- `vector/REPORT-halfvec-filtered.md`: the same on 1% and 10% filters, 0.10.0, 2026-10-22.
- `vector/REPORT-overram.md`: search under a memory cap, 2026-10-23.
- `vector/REPORT-wikidpr-10m.md`: pg_pinecone 0.11.0 vs pgvector hnsw, 10M x 768d, 2026-10-27.
- `vector/REPORT-mixed.md`: search beside OLTP and vector updates, pg_pinecone 0.13.0, 2026-12-08.

## Not reproducible from this tree

- **Absolute numbers.** Reports quote a laptop (M4 Max, 36 GB, other apps running) or an AWS box; compare rows inside a table.
