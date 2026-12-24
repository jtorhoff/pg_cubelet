//! The `write` phase: the metapage, the stats page, the directory
//! and each list's pages, in block order.

use std::ops::Range;

use pgrx::prelude::*;

use crate::engine::{
    buffer::{self, Image, Index},
    metapage::{
        self, Fallback, Format, INVALID_BLOCK, MetaPage,
        QueriesSource,
    },
    metric::{Metric, in_index_space},
    pages::{self, ListBody},
    sorter::Records,
    stats::FilterStats,
};

#[cfg(feature = "pg_test")]
use crate::engine::chain::{Walker, place_of};

use super::{
    BuildCtx, Encoded, Trained, Written,
    hooks::directory_groups,
    phases::{Phase, Phases},
};

/// Returns each list's head block (`INVALID_BLOCK` if it has no
/// page) and page count, laid out in list order from block
/// `first`. An only list has a head page even when empty, for the
/// first insert.
fn layout_lists(
    counts: &[u32],
    code_bytes: usize,
    has_filter: bool,
    first: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut heads = vec![INVALID_BLOCK; counts.len()];
    let mut lengths = vec![0u32; counts.len()];
    let mut next_block = first;
    let min_pages = usize::from(counts.len() == 1);
    for (i, &count) in counts.iter().enumerate() {
        let page_count = pages::list_page_count(
            count as usize,
            Format::CURRENT,
            code_bytes,
            has_filter,
        )
        .max(min_pages) as u32;
        if page_count > 0 {
            heads[i] = next_block;
            lengths[i] = page_count;
            next_block += page_count;
        }
    }

    (heads, lengths)
}

/// The `write` phase: the metapage (uncalibrated), the stats page,
/// the directory, then each list's pages in sort order.
pub(super) fn write_index(
    ctx: &BuildCtx,
    encoded: Encoded,
    trained: &Trained,
    fallback: Fallback,
    phases: &mut Phases,
) -> Written {
    let Encoded {
        mut records,
        values,
        counts,
        nulls,
        total,
        heap_rows: _,
    } = encoded;
    phases.begin(Phase::Write, total);
    let (idx, dim_n) = (ctx.idx, ctx.dim_n);
    let (code_bytes, has_filter) = (ctx.code_bytes, ctx.has_filter());
    let km = &trained.km;
    let n_lists = km.centroids.len();
    records.finish();
    match records.on_disk() {
        Some(kb) => debug1!(
            "pg_cubelet: build sort: {} records, {kb} kB on disk",
            records.count()
        ),
        None => debug1!(
            "pg_cubelet: build sort: {} records in memory",
            records.count()
        ),
    }
    // The stats page sits at block 1, shifting the directory and
    // every list head by `stats_pages`.
    let stats_pages = has_filter as usize;
    let directory = DirLayout::new(
        &directory_groups(n_lists),
        dim_n,
        1 + stats_pages as u32,
    );
    let (heads, lengths) =
        layout_lists(&counts, code_bytes, has_filter, directory.end);
    let (rotation_rounds, bq_bits, code_bits) =
        metapage::native_codec(ctx.dim);
    let opts = ctx.opts;
    let (filter_kind, filter_heap_attnum) = ctx.meta_filter();
    let meta = MetaPage {
        format: Format::CURRENT,
        metric: ctx.metric,
        heap_attnum: ctx.heap_attnum,
        dim: ctx.dim,
        n_lists: n_lists as u32,
        rotation_rounds,
        bq_bits,
        code_bits,
        rescore_multiplier: opts.rescore_multiplier,
        small_n_threshold: opts.small_n_threshold,
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_queries: QueriesSource::Rows,
        calib_fallback: fallback,
        target_recall: opts.target_recall as f32,
        total_vectors: total as u32,
        seed: ctx.seed,
        centers_start: directory.start,
        centers_chain: directory.centers_chain(),
        n_groups: directory.groups.len() as u32,
        filter_kind,
        filter_heap_attnum,
        stats_start: if has_filter {
            metapage::STATS_BLOCK
        } else {
            INVALID_BLOCK
        },
        inserted_since_build: 0,
        generation: 0,
        built_lists: if trained.is_flat {
            0
        } else {
            n_lists as u32
        },
    };
    metapage::write(idx, &meta);
    if let Some(mut values) = values {
        values.finish();
        let stats = FilterStats::from_sorted(
            std::iter::from_fn(|| values.next()),
            nulls,
        );
        write_page(idx, &stats.page_body());
    }
    directory.write(ctx.metric, &km.centroids, &heads, |body| {
        write_page(idx, body)
    });
    write_lists(
        idx,
        &mut records,
        &heads,
        &counts,
        &pages::Geometry::new(
            Format::CURRENT,
            code_bytes,
            has_filter,
        ),
        &lengths,
        phases,
    );
    drop(records);
    phases.end();

    Written {
        meta,
        heads,
        pages: lengths,
        counts,
        total,
    }
}

/// The pages, block 0 first, of a flat index without a row: what a
/// build on an empty table writes, with the options and the seed of
/// `built`. An unlogged index's reset image (`am::ambuildempty`).
pub(crate) fn empty_index(built: &MetaPage) -> Vec<Vec<u8>> {
    let (code_bytes, has_filter) =
        (built.code_bytes(), built.has_filter());
    let dim = built.dim as usize;
    let directory =
        DirLayout::new(&[1], dim, 1 + u32::from(has_filter));
    let (heads, _) =
        layout_lists(&[0], code_bytes, has_filter, directory.end);
    let meta = MetaPage {
        format: Format::CURRENT,
        n_lists: 1,
        calib_nprobe: 0,
        calib_pool: 0,
        calib_samples: 0,
        calib_reached: false,
        calib_recall: 0.0,
        calib_queries: QueriesSource::Rows,
        calib_fallback: Fallback::None,
        total_vectors: 0,
        centers_start: directory.start,
        centers_chain: directory.centers_chain(),
        n_groups: 1,
        inserted_since_build: 0,
        generation: 0,
        built_lists: 0,
        ..*built
    };
    let geometry =
        pages::Geometry::new(Format::CURRENT, code_bytes, has_filter);

    let mut out = vec![metapage::body(&meta)];
    if has_filter {
        let none = FilterStats::from_sorted(std::iter::empty(), 0);
        out.push(none.page_body());
    }
    directory.write(meta.metric, &[vec![0.0; dim]], &heads, |body| {
        out.push(body.to_vec())
    });
    out.push(
        ListBody::with_capacity(&geometry, 0)
            .finish(INVALID_BLOCK, chain_id(0)),
    );

    out
}

/// The chain id a build gives list `list` (`pages` module docs):
/// `1..=n_lists`. The directory's own chains take the next ones
/// ([`DirLayout`]).
fn chain_id(list: usize) -> u32 {
    list as u32 + 1
}

/// Writes each list's chain from `records`, which come list by list
/// (`counts[l]` for list `l`), `lengths[l]` pages from `heads[l]`:
/// the pages the directory names and calibration reads.
fn write_lists(
    index: Index,
    records: &mut Records,
    heads: &[u32],
    counts: &[u32],
    geometry: &pages::Geometry,
    lengths: &[u32],
    phases: &Phases,
) {
    let capacity = geometry.capacity;
    let mut written = 0u64;
    for (list, (&head, &count)) in
        heads.iter().zip(counts).enumerate()
    {
        if head == INVALID_BLOCK {
            continue;
        }
        let count = count as usize;
        let n_pages = lengths[list] as usize;
        for page in 0..n_pages {
            check_for_interrupts();
            let n =
                capacity.min(count.saturating_sub(page * capacity));
            let mut body = ListBody::with_capacity(geometry, n);
            for _ in 0..n {
                let Some((at, record)) = records.next() else {
                    // internal: the sort holds `counts`' records.
                    pgrx::error!(
                        "pg_cubelet: the build's sort ended inside \
                         list {list}"
                    );
                };
                if at as usize != list {
                    // internal: the sort orders by list.
                    pgrx::error!(
                        "pg_cubelet: the build's sort gave list {at} \
                         inside list {list}"
                    );
                }
                body.push(&record);
            }
            // The list's pages are sequential from `head` (module
            // docs), so the next block is arithmetic.
            let next = if page + 1 < n_pages {
                head + page as u32 + 1
            } else {
                INVALID_BLOCK
            };
            write_page(index, &body.finish(next, chain_id(list)));
            written += n as u64;
            phases.report_rows(written);
        }
    }

    if records.next().is_some() {
        // internal: `counts` sum the records put.
        pgrx::error!(
            "pg_cubelet: the build's sort holds more records"
        );
    }
}

/// Where a build puts the centroid directory (`pages` module docs):
/// the center pages from block `start`, then each group's, in order.
struct DirLayout {
    dim: usize,
    n_lists: usize,
    start: u32,
    /// Each group's lists and its chain's first block.
    groups: Vec<(Range<usize>, u32)>,
    /// The block after the directory's last.
    end: u32,
}

impl DirLayout {
    /// For groups of `sizes` lists each, none empty.
    fn new(
        sizes: &[usize],
        dim: usize,
        start: u32,
    ) -> DirLayout {
        let mut end =
            start + pages::dir_page_count(sizes.len(), dim) as u32;
        let mut n_lists = 0;
        let mut groups = Vec::with_capacity(sizes.len());
        for &size in sizes {
            groups.push((n_lists..n_lists + size, end));
            n_lists += size;
            end += pages::dir_page_count(size, dim) as u32;
        }

        DirLayout {
            dim,
            n_lists,
            start,
            groups,
            end,
        }
    }

    /// The chain id of group `group`: the groups' follow the lists'
    /// ([`chain_id`]).
    fn group_chain(
        &self,
        group: usize,
    ) -> u32 {
        chain_id(self.n_lists + group)
    }

    /// The chain id of the center pages, the last a build gives.
    fn centers_chain(&self) -> u32 {
        self.group_chain(self.groups.len())
    }

    /// Hands each page's body to `write`, in block order.
    fn write(
        &self,
        metric: Metric,
        centroids: &[Vec<f32>],
        list_heads: &[u32],
        mut write: impl FnMut(&[u8]),
    ) {
        self.write_chain(
            self.start,
            self.centers_chain(),
            0..self.groups.len(),
            |g| {
                let (lists, head) = &self.groups[g];
                let center =
                    center(metric, &centroids[lists.clone()]);

                pages::dir_entry(&center, *head, self.group_chain(g))
            },
            &mut write,
        );
        for (g, (lists, head)) in self.groups.iter().enumerate() {
            self.write_chain(
                *head,
                self.group_chain(g),
                lists.clone(),
                |i| {
                    pages::dir_entry(
                        &centroids[i],
                        list_heads[i],
                        chain_id(i),
                    )
                },
                &mut write,
            );
        }
    }

    /// The pages of chain `id`, on the blocks from `start`, with
    /// `entry`'s bytes for each of `entries`.
    fn write_chain(
        &self,
        start: u32,
        id: u32,
        entries: Range<usize>,
        entry: impl Fn(usize) -> Vec<u8>,
        write: &mut impl FnMut(&[u8]),
    ) {
        let capacity = pages::dir_entries_per_page(self.dim);
        let n_pages = pages::dir_page_count(entries.len(), self.dim);
        let mut entries = entries.map(entry);

        for page in 1..=n_pages {
            let next = if page < n_pages {
                start + page as u32
            } else {
                INVALID_BLOCK
            };
            let on_page: Vec<Vec<u8>> =
                entries.by_ref().take(capacity).collect();
            write(&pages::dir_page_body(next, id, &on_page));
        }
    }
}

/// The center of a group: the mean of its lists' centroids, unit for
/// cosine as they are.
fn center(
    metric: Metric,
    centroids: &[Vec<f32>],
) -> Vec<f32> {
    let n = centroids.len() as f64;
    let mean = (0..centroids[0].len())
        .map(|j| {
            let sum: f64 =
                centroids.iter().map(|c| f64::from(c[j])).sum();

            (sum / n) as f32
        })
        .collect();

    in_index_space(metric, mean)
}

/// Appends a page holding `body` as one full-image record.
/// `next_block` is already in `body` (blocks are sequential), so no
/// page is written twice.
fn write_page(
    index: Index,
    body: &[u8],
) {
    // SAFETY: only `ambuild` writes pages here, to a new relation
    // no other backend writes until the build marks it ready
    // (`buffer::Index::extend_unshared`).
    let mut page = unsafe { index.extend_unshared() };
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.write_body(body)
    });
}

/// TEST-ONLY: overwrites directory entry `entry_idx`'s centroid and
/// list head and invalidates the relcache. Synthesizes an empty list
/// whose centroid is strictly nearest to a query, which k-means does
/// not produce reliably. `head = INVALID_BLOCK` orphans the entry's
/// records: callers must not assert on them.
#[cfg(feature = "pg_test")]
pub(crate) fn test_overwrite_directory_entry(
    index: Index,
    meta: &MetaPage,
    entry_idx: usize,
    centroid: &[f32],
    list_head: u32,
) {
    assert!(
        !meta.is_flat(),
        "directory surgery needs a clustered index"
    );
    assert_eq!(
        centroid.len(),
        meta.dim as usize,
        "centroid dim mismatch"
    );
    let dim = meta.dim as usize;
    let blocks = Walker::new(index).dir_blocks(meta);
    let (dir, slot) = place_of(&blocks, entry_idx).expect("an entry");
    let offset =
        pages::DIR_HEADER_SIZE + slot * pages::dir_entry_size(dim);
    let mut page = index.read(dir.block, buffer::Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        let contents = image.contents_mut();
        for (i, &f) in centroid.iter().enumerate() {
            let at = offset + i * 4;
            contents[at..at + 4].copy_from_slice(&f.to_le_bytes());
        }
        let at = offset + dim * 4;
        contents[at..at + 4]
            .copy_from_slice(&list_head.to_le_bytes());
    });
    drop(page);
    index.invalidate_relcache();
}
