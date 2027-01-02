//! The `scan` phase: every row assigned to its centroid and
//! encoded into the records' sort.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::thread;

use pgrx::prelude::*;

use crate::engine::{
    calibrate, distance,
    groups::{self, Groups},
    heap::ScanRange,
    kmeans::KMeans,
    metric::Metric,
    pages::{self, ListRecord},
    rabitq::{self, Code, EncodeScratch},
    rotation::Rotation,
    sorter::{Records, User, Values},
    source::{Batch, BatchRow, HeldRows},
};

use super::{
    BuildCtx, Encoded, RowCount, Trained,
    calibration::Calibration,
    check_rows,
    hooks::{test_no_rows, test_sort_memory},
    phases::{Phase, Phases},
};

/// The `scan` phase: assigns and encodes every row the index holds
/// ([`Metric::indexes`]), live rows into the exact pass, every record
/// into the sort. `rows`: how many the count found.
pub(super) fn encode<'q>(
    ctx: &BuildCtx,
    rows: u64,
    trained: &Trained,
    held: Option<(HeldRows, f64)>,
    calibration: &'q Calibration<'q>,
    phases: &mut Phases,
) -> (Encoded, calibrate::ExactPass<'q>) {
    phases.begin(Phase::Scan, rows);
    let (dim_n, code_bytes, has_filter) =
        (ctx.dim_n, ctx.code_bytes, ctx.has_filter());
    let (metric, parallelism) = (ctx.metric, ctx.parallelism);
    let Trained { km, grouping, .. } = trained;
    let n_lists = km.centroids.len();
    let calibrating = matches!(calibration, Calibration::Run(_));
    let rotation = Rotation::new(ctx.seed, dim_n);
    let groups = (grouping.sizes.len() > 1).then(|| {
        let groups = Groups::of(grouping, &km.centroids, metric);
        debug1!(
            "pg_cubelet: rows are assigned by their {} nearest of \
             {} groups of lists",
            groups::SEARCHED.min(groups.len()),
            groups.len()
        );

        groups
    });
    let mut pass = calibrate::ExactPass::new(
        metric,
        calibration.queries(),
        parallelism,
    );
    let held_bytes =
        held.as_ref().map_or(0, |(rows, _)| rows.bytes());
    let (records_memory, values_memory) = ctx.memory.sorts(
        held_bytes,
        ctx.batch_rows,
        dim_n,
        n_lists,
        code_bytes,
        has_filter,
    );
    let mut records = Records::new(
        code_bytes,
        has_filter,
        test_sort_memory().unwrap_or(records_memory),
    );
    let mut values = has_filter.then(|| {
        Values::new(
            test_sort_memory().unwrap_or(values_memory),
            User::Build,
        )
    });
    let mut counts = vec![0u32; n_lists];
    let mut nulls = 0u32;
    let mut total = 0u64;
    let mut process = |batch: &Batch| {
        let (rows, vectors): (Vec<&BatchRow>, Vec<&[f32]>) = batch
            .rows()
            .iter()
            .zip(batch.vectors())
            .filter(|(_, vector)| metric.indexes(vector))
            .unzip();
        if rows.is_empty() {
            return;
        }
        total += rows.len() as u64;
        check_rows(total, RowCount::SoFar);
        let a = assign_rows_parallel(
            &vectors,
            km,
            groups.as_ref(),
            &rotation,
            metric,
            parallelism,
        );
        if calibrating {
            let (mut live_vectors, mut live_rows) =
                (Vec::new(), Vec::new());
            for (i, row) in rows.iter().enumerate() {
                if row.alive {
                    live_vectors.push(vectors[i]);
                    live_rows.push((row.tid, a.cluster[i]));
                }
            }
            pass.feed(&live_vectors, &live_rows);
        }
        for &c in &a.cluster {
            counts[c as usize] += 1;
        }
        records.put(rows.iter().enumerate().map(|(i, r)| {
            (
                a.cluster[i],
                ListRecord {
                    code: Cow::Borrowed(
                        &a.codes
                            [i * code_bytes..(i + 1) * code_bytes],
                    ),
                    rnorm: a.rnorm[i],
                    dot: a.dot[i],
                    rc: a.rc[i],
                    tid: r.tid,
                    fval: r.fval,
                    fnull: r.fnull,
                },
            )
        }));
        if let Some(values) = values.as_mut() {
            nulls += rows.iter().filter(|r| r.fnull).count() as u32;
            values.put(
                rows.iter().filter(|r| !r.fnull).map(|r| r.fval),
            );
        }
        // On the caller's thread: the workers have joined.
        check_for_interrupts();
        phases.sample();
        phases.report_rows(total);
    };
    let heap_rows = match &held {
        Some((held, heap_rows)) => {
            for batch in held.batches() {
                process(batch);
            }

            *heap_rows
        }
        None => {
            let batch_rows = ctx.batch_rows;
            let mut batch = Batch::with_capacity(dim_n, batch_rows);
            let rows =
                ctx.scan(ScanRange::Table, &mut |row, alive| {
                    if test_no_rows() {
                        return;
                    }
                    if let Some((entry, vector)) =
                        ctx.read(&row, alive)
                    {
                        batch.push(entry, &vector);
                        if batch.len() >= batch_rows {
                            process(&batch);
                            batch.clear();
                        }
                    }
                });
            process(&batch);

            rows
        }
    };
    drop(held);
    phases.end();

    (
        Encoded {
            records,
            values,
            counts,
            nulls,
            total,
            heap_rows,
        },
        pass,
    )
}

/// A batch's final-centroid assignments and RaBitQ codes, in the
/// batch's row order.
struct Assigned {
    cluster: Vec<u32>,
    /// `code_bytes` per row: the code's words, little-endian (the
    /// on-disk form).
    codes: Vec<u8>,
    rnorm: Vec<f32>,
    dot: Vec<f32>,
    rc: Vec<f32>,
}

impl Assigned {
    fn with_capacity(
        rows: usize,
        code_bytes: usize,
    ) -> Assigned {
        Assigned {
            cluster: Vec::with_capacity(rows),
            codes: Vec::with_capacity(rows * code_bytes),
            rnorm: Vec::with_capacity(rows),
            dot: Vec::with_capacity(rows),
            rc: Vec::with_capacity(rows),
        }
    }

    fn append(
        &mut self,
        mut other: Assigned,
    ) {
        self.cluster.append(&mut other.cluster);
        self.codes.append(&mut other.codes);
        self.rnorm.append(&mut other.rnorm);
        self.dot.append(&mut other.dot);
        self.rc.append(&mut other.rc);
    }
}

/// One worker's share: `rows` assigned to their nearest centroid
/// ([`KMeans::assign_rows`]), or with `groups` to the nearest of
/// those searched ([`Groups::assign_rows`]), and encoded against
/// it, with one [`EncodeScratch`] and one [`Code`] for the whole
/// chunk. A cosine index encodes the unit vector (`x / |x|`); the
/// assignment itself uses the stored vector, by
/// [`Metric::partition`].
fn assign_chunk(
    rows: &[&[f32]],
    km: &KMeans,
    groups: Option<&Groups<'_>>,
    rotation: &Rotation,
    metric: Metric,
) -> Assigned {
    let mut out = Assigned::with_capacity(
        rows.len(),
        pages::code_bytes(rotation.dim()),
    );
    let mut scratch = EncodeScratch::default();
    let mut code = Code {
        bits: Vec::new(),
        rnorm: 0.0,
        dot: 1.0,
        rc: 0.0,
    };
    let mut unit = Vec::new();
    let mut clusters = vec![0usize; rows.len()];
    match groups {
        Some(groups) => {
            groups.assign_rows(rows, groups::SEARCHED, &mut clusters)
        }
        None => km.assign_rows(rows, metric, &mut clusters),
    }
    for (&row, &cluster) in rows.iter().zip(&clusters) {
        let x: &[f32] = if metric == Metric::Cosine {
            unit.clear();
            unit.extend_from_slice(row);
            distance::normalize(&mut unit);
            &unit
        } else {
            row
        };
        rabitq::encode_into(
            rotation,
            x,
            &km.centroids[cluster],
            &mut scratch,
            &mut code,
        );
        out.cluster.push(cluster as u32);
        for word in &code.bits {
            out.codes.extend_from_slice(&word.to_le_bytes());
        }
        out.rnorm.push(code.rnorm);
        out.dot.push(code.dot);
        out.rc.push(code.rc);
    }

    out
}

/// Assigns and encodes a batch of rows. No reduction, so no fixed
/// chunk order is needed: row `i`'s result is the same on any thread.
/// The result keeps `vectors`' order for the caller's positional
/// zip.
fn assign_rows_parallel(
    vectors: &[&[f32]],
    km: &KMeans,
    groups: Option<&Groups<'_>>,
    rotation: &Rotation,
    metric: Metric,
    parallelism: usize,
) -> Assigned {
    if parallelism <= 1 || vectors.is_empty() {
        return assign_chunk(vectors, km, groups, rotation, metric);
    }

    let workers = parallelism.min(vectors.len());
    let chunk_len = vectors.len().div_ceil(workers);

    thread::scope(|scope| {
        let handles: Vec<_> = vectors
            .chunks(chunk_len)
            .map(|chunk| {
                scope.spawn(move || {
                    assign_chunk(chunk, km, groups, rotation, metric)
                })
            })
            .collect();
        // Ascending chunk order: `vectors`' row order.
        let mut all = Assigned::with_capacity(
            vectors.len(),
            pages::code_bytes(rotation.dim()),
        );
        for handle in handles {
            all.append(handle.join().expect(
                "pg_cubelet: build-assign worker thread panicked",
            ));
        }
        all
    })
}
