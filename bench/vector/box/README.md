# Box for the vector benchmark (pg_cubelet 0.10.0)

One `r6id.4xlarge` (16 vCPU, 128 GB, 950 GB NVMe instance store) on Ubuntu 24.04 x86_64 in us-east-1 with PGDG Postgres 17 (18 on demand) and pgvector, the
pg_cubelet release tarball and this harness on the same machine. The scripts in this directory provision it (`provision.sh`, `user-data.sh`,
`postgresql.bench.conf`), upload the committed harness (`upload.sh`), run steps detached (`step.sh`, `step-run.sh`) and tear it down (`teardown.sh`).
The resolved facts of each session (AMI, kernel, versions, settings, checksums) are in `BOX-2026-10-16-halfvec.md`, `BOX-2026-10-22-hvfilt.md` and
`BOX-2026-10-22-overram.md` with their `settings-*.json`; the sessions below say which one to follow.

## Run it again

Needs the AWS CLI v2 logged in (`aws sso login`) with `AWS_PROFILE` set, `BOX_OWNER` (the Owner tag), and `jq`.

```
# TARBALL: a pg_cubelet tarball for linux x86_64 (install-pg_cubelet.sh says how to build one; pg_cubelet has no releases yet)
export AWS_PROFILE=<profile> BOX_OWNER=<you> BOX_DATE=<date> BOX_JSON=$HOME/.pg_cubelet-bench/box-<date>.json
bench/vector/box/provision.sh                                # key pair, security group (SSH from this IP only), instance
TARBALL=<pg_cubelet pg17 tarball> bench/vector/box/upload.sh
source bench/vector/box/conn.sh && bssh                      # a shell on the box
```

On the box (`B=~/pg_cubelet/bench`; every long step detached with `vector/box/step.sh <name> <command>`, log `/data/logs/<name>.log`, state `/data/state/step-<name>.json`):

```
$B/vector/box/install-pg_cubelet.sh ~/<tarball>               # into the PGDG directories
$B/vector/box/setup-box.sh                                   # env file, venv, sar
$B/vector/box/step.sh data   $B/vector/box/phase.sh data     # wiki_dpr: 5.3 GB of shards, 3.4 GB npz, sha256 list
$B/vector/box/step.sh prep   $B/vector/box/phase.sh prep     # k-means and ground-truth caches of every config, no Postgres
```

`phase.sh` phases (finished ones leave `/data/state/done-<phase>` and are skipped when the chain is started again):

| Phase | What |
|---|---|
| `local_1m`, `c1`, `c2`, `ext`, `ext_model` | `local_1m_0.10.yaml`, `residual-c1-0.10.yaml`, `residual-c2-0.10.yaml`, `residual-ext-0.10.yaml`, `residual-ext-model.yaml` (its mode-L system alone) |
| `cost_prep`, `cost_smoke`, `cost_1m` | `native_cost_selectivity_wikidpr.yaml` (planner vs forced L/H native scan per key fraction; PostgreSQL 18 after `pg18_install`) and its rehearsal `smoke-native-cost.yaml` |

## Kernel microbench

The kernel microbench (Hamming over the native sketches, 1-bit code x 4-bit query planes in scalar, AVX2 and AVX-512, record-major and 64-code blocks, read roofline, core-frequency probe) needs only a Rust toolchain (`phase.sh tools` installs one; the VM has no PMU, so `perf` runs with `-e cpu-clock`):

```
cd bench/vector/kernels && cargo run --release -- --cpu 3
```

## Cohere residual cells

`residual-cohere-c1.yaml` and `residual-cohere-c2.yaml` on the box recipe above (Cohere wikipedia-22-12 1M, cosine), PostgreSQL 18 (copy the pg18 tarball as in the filtered halfvec session below). `data_cohere` downloads the HDF5 and converts it (needs `h5py`, in `requirements.txt`).

```
$S cohere $P pg18_install data_cohere residual_cohere_c1_prep residual_cohere_c1 residual_cohere_c2_prep residual_cohere_c2
```

(`S=$B/vector/box/step.sh`, `P=$B/vector/box/phase.sh`.) Teardown as below.

## Halfvec session

`configs/halfvec_1m.yaml` (pgvector FP16 arms against FP32 hnsw and native) on the box recipe above. Its native arms measure **pg_cubelet built from main** on the box, not the release tarball: the tarball is still uploaded and installed only because `upload.sh` and `setup-box.sh` expect one, and `hv_install` replaces it. The pg_cubelet commit is the `origin/main` uploaded below, stamped at run time in `/data/state/pg_cubelet-build.txt` (commit and library sha256); the run itself stamps `pg_cubelet_extversion` 0.10.0. Copy both into the session's facts file, and run `settings.py <label>` and copy `/data/state`, `/data/logs` and `/data/raw` off the box (check them) before `teardown.sh`: the 2026-10-16 session lost its state and logs (`BOX-2026-10-16-halfvec.md`, Gaps). Results: `../REPORT-halfvec.md`.

```
export BOX_DATE=<date>-halfvec BOX_JSON=$HOME/.pg_cubelet-bench/box-<date>-halfvec.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=<pg_cubelet pg17 tarball> bench/vector/box/upload.sh
git fetch origin && SRC_SHA=$(git rev-parse origin/main) && source bench/vector/box/conn.sh
git archive --format=tar --prefix=pg_cubelet-src/ "$SRC_SHA" Cargo.toml Cargo.lock pg_cubelet \
    | bssh "rm -rf ~/pg_cubelet-src && tar -x -C ~ && echo $SRC_SHA > ~/pg_cubelet-src/COMMIT"
```

On the box (`B=~/pg_cubelet/bench`, `S=$B/vector/box/step.sh`, `P=$B/vector/box/phase.sh`): `$B/vector/box/install-pg_cubelet.sh ~/<tarball>`, `$B/vector/box/setup-box.sh`, then

```
$S hvinstall $P hv_install         # rustup, cargo-pgrx 0.19.2 (the workspace pin) under its own --root, pg_cubelet from ~/pg_cubelet-src into the PGDG Postgres 17
$S data $P data                    # wiki_dpr, as above
$S hvprep $P hv_prep               # k-means, FP32 and FP16-rounded ground truth (same dataset key as local_1m)
$S hvsmoke $P hv_smoke             # smoke-halfvec-native.yaml: every arm kind of hv_1m at 50k rows on the main build
$S hv1m $P hv_1m                   # halfvec_1m.yaml: 2.5 to 3 h, an estimate
```

`hv_install` builds with `RUSTFLAGS='-C target-cpu=x86-64-v3'`, as the release tarballs are. Nothing else runs beside `hv_1m`. Teardown as below.

## Filtered halfvec session

`configs/halfvec_filtered_1m_0.10.yaml` (the 1% and 10% filtered cells of the 0.10.0 release with pgvector's FP16 expression index added) on PostgreSQL 18 with the 0.10.0 tarballs. Facts: `BOX-2026-10-22-hvfilt.md`; results: `../REPORT-halfvec-filtered.md`.

```
# a pg_cubelet tarball per Postgres major, pg17 and pg18 (see install-pg_cubelet.sh)
export BOX_DATE=<date>-hvfilt BOX_JSON=$HOME/.pg_cubelet-bench/box-<date>-hvfilt.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=<pg_cubelet pg17 tarball> bench/vector/box/upload.sh
source bench/vector/box/conn.sh && bscp pg_cubelet-0.10.0-pg18-linux-x86_64.tar.gz ubuntu@$BOX_IP:
```

On the box: `$B/vector/box/install-pg_cubelet.sh ~/<tarball>`, `$B/vector/box/setup-box.sh`, then `$S hvf $P data pg18_install hvf_prep hvf_smoke hvf_1m` (about 40 min), `BOX_LABEL=<date>-hvfilt $P settings`; copy `/var/bench/{raw,logs,state}` off and check them before `teardown.sh`.

## Over-RAM session

`configs/overram_1m.yaml` against the PostgreSQL 17 unit of `overram-pg.sh` (cgroup v2, no swap), uncapped and at 4G, with the 0.10.0 pg17 tarball. The harness's `hooks` lower the unit's `MemoryMax` after each index build and lift it after the sweep. Facts: `BOX-2026-10-22-overram.md`; results: `../REPORT-overram.md`.

As the filtered halfvec session, with the pg17 tarball only, then on the box: `$S setup bash -c "$B/vector/box/install-pg_cubelet.sh ~/<tarball> && $B/vector/box/setup-box.sh"` (detached: `setup-box.sh` leaves `sar` running), `$S ovr $P data overram_prep overram_smoke overram_1m` (about 25 min), `BOX_LABEL=<date>-overram $P settings`; copy off and check before `teardown.sh`.

## Mixed-load session

`configs/mixed_1m.yaml` on the harness's own PostgreSQL 17 (durability and autovacuum back on), with a pg17 tarball (the 2026-12-08 run used pg_pinecone 0.13.0's): no load, then 500 TPS of OLTP plus 50 vector updates/s, then 4x that (`harness/load.py`). As the over-RAM session, then `$S mixed $P data mixed_prep mixed_smoke mixed_1m`, `BOX_LABEL=<date>-mixed $P settings`; copy off and check before `teardown.sh`.

The run of `../REPORT-mixed.md` puts the harness on its own box: provision a second one with `INSTANCE_TYPE=c6id.8xlarge` (it needs an instance-store NVMe), allow its security group to the server's on TCP 55434, start the server with `box/mixed-pg.sh start <client private IP>/32`, then on the client `echo "export MIXED_PG_HOST=<server private IP>" >> ~/.bench-env` and `$S split $P data mixed_prep mixed_split_smoke mixed_split` (about 1 h with the download). `BOX_LABEL=<date>-split-client $P settings` writes to `/data/raw`. Revoke the cross-group rule before `teardown.sh`, or the server's group cannot be deleted. A run killed mid-sweep can leave a backend on the server that blocks the next run's `DROP DATABASE` until it finishes.

## Teardown

```
bench/vector/box/teardown.sh                                     # terminate, key pair, security group, leftovers listing
```

## Notes

- `/data` is the instance store: its contents are gone after a stop. Logs, state and raw results sit on the EBS root (`/data/logs`, `/data/state`, `/data/raw` are links); the clusters are on the NVMe.
- Postgres settings: `pg/tuned.linux-aws.conf` (memory, planner and `jit` as `postgresql.bench.conf`; durability traded for speed and autovacuum off as the harness always does).
