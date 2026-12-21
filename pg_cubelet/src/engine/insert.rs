//! `aminsert`'s body: append the row to the list of its nearest
//! centroid, one or two pages per record.
//!
//! ## Clustered insert
//! Pick the nearest centroid from the cached directory
//! (`scan::cached_directory`, [`Directory::nearest`]), encode the
//! vector relative to it (the unit vector for cosine) as the build
//! would, and append it to that list's last page, or extend the
//! chain when that page is full. One
//! GenericXLog record touches the tail (delta: the arrays sit at
//! fixed offsets, `pages`) and, when extending, the fresh page:
//! within `MAX_GENERIC_XLOG_PAGES`.
//!
//! **Empty lists stay empty.** A list empty at build time has no head
//! in the directory. Such an insert goes to the nearest centroid with
//! a non-empty list instead: assignment is approximate anyway, that
//! centroid ranks next, and the rescore is exact. A list never loses
//! its head (VACUUM keeps emptied pages in the chain).
//!
//! **Splits.** VACUUM splits a grown list (`engine::split`): it seals
//! the list's tail first, and an insert that finds it sealed goes to
//! the nearest list not sealed, as above. A tail whose chain id is
//! not the directory's, or a moved metapage generation, means a
//! split published since this backend read the directory: it is
//! read again and the row placed anew.
//!
//! ## Concurrency
//! The chain walk locks one page at a time, exclusively, and re-reads
//! `next_block` under the lock before treating a page as the tail:
//! `next_block` only goes `INVALID -> valid`, so a page that grew a
//! `next` forwards the walk. Racing extenders of one tail serialize
//! on its lock; extenders of different tails on the relation
//! extension lock (`buffer::Index::extend`). The counter bump locks
//! block 0 alone and releases it before the walk, so no path holds
//! two page locks but tail + fresh page, which no other backend can
//! reach yet.
//!
//! ## The drift counter
//! Every insert bumps `inserted_since_build` in its own record, after
//! validation (an erroring insert bumps nothing) and before the
//! append (a crash in between leaves it one high). The stats page's
//! counts understate a value by at most this counter, so mode
//! selection divides by `total + inserted_since_build`, a lower bound
//! on the fraction: staleness routes towards mode L (exact), never
//! away. GenericXLog writes are not transactional, so an aborted
//! insert's bump (and record, invisible to scans and swept by VACUUM)
//! stays, overcounting in the same safe direction until the next
//! build.
//!
//! Folding the bump into the append's record would close the crash
//! window and halve the WAL records, but holds block 0 exclusively
//! for the whole append, serializing every inserter.
//!
//! ## Flat index
//! A flat index's scan reads the heap, but its one list holds every
//! row's TID (`build`'s module docs), so an insert appends as a
//! clustered one does. The reset image of an unlogged index
//! (`am::ambuildempty`) has no list: there an insert is only the
//! counter bump. At 2x `small_n_threshold` and each further doubling
//! either kind WARNs ([`should_warn_flat_growth`]) instead of
//! building inside the user's `INSERT` (seconds of k-means,
//! unasked-for locks): from 2x ([`flat_outgrown`]) the maintenance
//! worker schedules the index and rebuilds it, if the table's
//! statistics say that makes lists (`maintain::FlatGrowth`), and
//! the warning says to REINDEX one that stays flat. The insert
//! that warns hands the index's [`FlatRows`] to `am::aminsert`'s
//! callback, which asks the worker for that round, so it does not
//! wait for the worker's nap (`maintain::wake_for_outgrown`). A
//! flat scan stays exact at any size; until the rebuild it costs
//! latency, never recall.

#![forbid(unsafe_code)]

use std::borrow::Cow;

use pgrx::prelude::*;

use super::{
    buffer::{self, Image, Index, Lock},
    cache::Directory,
    chain::{Chain, ChainRef, Walker},
    metapage::{self, FlatRows, Format, INVALID_BLOCK, MetaPage},
    metric::{Metric, first_non_finite, normalise_into},
    pages::{self, ListBody, ListPage, ListRecord},
    rabitq, scan,
};

/// The non-empty list whose centroid is nearest to `vector` (module
/// docs), but those in `sealed`. A list at a NaN distance (`inf -
/// inf` from finite inputs) is picked only if every one is.
fn nearest_list(
    directory: &Directory,
    metric: Metric,
    vector: &[f32],
    sealed: &[usize],
) -> Option<usize> {
    directory.nearest(metric, vector, sealed)
}

/// Why [`append_to_chain`] did not append.
pub(crate) enum Refused {
    /// A split sealed the chain: append to another list.
    Sealed,
    /// The chain's pages carry another chain id: a split retired it
    /// and VACUUM reused a page since this backend read its
    /// directory.
    Retired,
}

/// `aminsert` (module docs). `decode` reads the row's vector and
/// filter value; the listless reset image never calls it, so there
/// an insert never detoasts. `am::aminsert` has skipped NULL
/// vectors. `outgrown` gets the index's [`FlatRows`] where this
/// insert warns that it outgrew `small_n_threshold`.
pub(crate) fn insert_row(
    idx: Index,
    decode: impl FnOnce() -> (Vec<f32>, Option<i64>),
    heap_tid: (pg_sys::BlockNumber, pg_sys::OffsetNumber),
    meta: &MetaPage,
    outgrown: impl FnOnce(FlatRows),
) {
    super::cpu_paths::report_rejected_paths();
    if meta.is_flat && meta.n_lists == 0 {
        // A listless flat insert is the counter bump alone.
        let inserted = bump_inserted_count(idx);
        warn_flat_growth(idx, meta, inserted, outgrown);

        // The heap scan sees the row without an index write.
        return;
    }

    // Anything that can fail runs before the bump: the bump is not
    // transactional, so a later error would leave a permanent +1.
    let (vector, filter) = decode();
    // The typmod enforces the dimension, but the page math would
    // mis-size silently on a mismatch.
    if vector.len() != meta.dim as usize {
        crate::errors::bad_data(format!(
            "pg_cubelet: different vector dimensions {} and {}",
            meta.dim,
            vector.len()
        ))
        .hint(format!("insert a vector of {} elements", meta.dim))
        .raise();
    }
    reject_non_finite(&vector);

    let fnull = meta.has_filter() && filter.is_none();
    let fval = filter.unwrap_or(0);

    // Encoded relative to its list's centroid; the unit vector for
    // cosine, as the build.
    let rotation = scan::cached_rotation(idx, meta);
    let mut unit = Vec::new();
    let x: &[f32] = if meta.metric == Metric::Cosine {
        normalise_into(&vector, &mut unit);
        &unit
    } else {
        &vector
    };

    let mut outgrown = Some(outgrown);

    // A split (`engine::split`) seals the list it rewrites: the row
    // goes to the nearest list not sealed, as to the nearest
    // non-empty one (module docs). A split that has published since
    // the directory was read moves the generation: read it again.
    let mut meta = *meta;
    let mut directory = scan::cached_directory(idx, &meta);
    let mut sealed = Vec::new();
    loop {
        // k-means centroids come from data, so some list is
        // non-empty; a flat index's one chain always has a head; no
        // chain is ever removed, and a split seals one list at a
        // time. A directory with no head is a corrupt one.
        let Some(entry) =
            nearest_list(&directory, meta.metric, &vector, &sealed)
        else {
            if !sealed.is_empty() {
                // A split leaves another list unsealed
                // (`engine::split`), but a VACUUM may have sealed
                // the last one since this backend found the others.
                crate::errors::SqlError::new(
                    PgSqlErrorCode::ERRCODE_LOCK_NOT_AVAILABLE,
                    format!(
                        "pg_cubelet: every list of index \"{}\" is \
                         sealed for a split",
                        idx.name()
                    ),
                )
                .hint("retry the statement once the VACUUM is done")
                .raise()
            }
            crate::engine::buffer::corrupt!(
                idx,
                "pg_cubelet: corrupt index — no list has a head page \
                 to insert into"
            )
        };
        let code =
            rabitq::encode(&rotation, x, directory.centroid(entry));
        let code_bytes: Vec<u8> =
            code.bits.iter().flat_map(|w| w.to_le_bytes()).collect();
        let record = ListRecord {
            code: Cow::Borrowed(&code_bytes),
            rnorm: code.rnorm,
            dot: code.dot,
            rc: code.rc,
            tid: heap_tid,
            fval,
            fnull,
        };
        // After validation, before the append (module docs); once.
        if let Some(outgrown) = outgrown.take() {
            let inserted = bump_inserted_count(idx);
            if meta.is_flat {
                warn_flat_growth(idx, &meta, inserted, outgrown);
            }
        }
        let refused = match append_to_chain(
            idx,
            directory.chain(entry),
            meta.format,
            meta.code_bytes(),
            meta.has_filter(),
            &record,
        ) {
            Ok(()) => return,
            Err(refused) => refused,
        };
        let now = metapage::read(idx);
        if now.generation != meta.generation {
            meta = now;
            directory = scan::cached_directory(idx, &meta);
            sealed.clear();
        } else if let Refused::Retired = refused {
            // No split published, yet the chain is another's.
            crate::engine::buffer::corrupt!(
                idx,
                "pg_cubelet: corrupt index — list {entry}'s chain \
                 carries another chain id"
            )
        } else {
            sealed.push(entry);
        }
    }
}

/// Refuses `vector` if a component is not finite: no build can
/// encode it.
fn reject_non_finite(vector: &[f32]) {
    if let Some(at) = first_non_finite(vector) {
        crate::errors::bad_data(format!(
            "pg_cubelet: cannot index a vector with a non-finite \
             value (NaN or Infinity) in component {}: the native \
             engine cannot encode it",
            at + 1
        ))
        .hint(
            "replace the NaN/Infinity component with a finite value",
        )
        .raise();
    }
}

/// Bumps `inserted_since_build` in its own one-page record and
/// returns the new count, for the flat warning.
fn bump_inserted_count(index: Index) -> u32 {
    let mut page = index.read(0, Lock::Exclusive);
    let at = match metapage::counter_offset(page.used_contents()) {
        Ok(at) => at,
        Err(problem) => {
            drop(page);
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt metapage — {problem}"
            )
        }
    };

    buffer::write(index, [(&mut page, Image::Delta)], |[image]| {
        metapage::bump_inserted_on_page(image.contents_mut(), at)
    })
}

/// Warns that a flat index has outgrown `small_n_threshold`
/// ([`should_warn_flat_growth`]), `inserted` rows since its build,
/// and hands its rows to `outgrown`: the worker's round may rebuild
/// it (`maintain::wake_for_outgrown`). Before the append, so an
/// append that fails still asks: the counter bump is kept.
fn warn_flat_growth(
    idx: Index,
    meta: &MetaPage,
    inserted: u32,
    outgrown: impl FnOnce(FlatRows),
) {
    let effective_total =
        u64::from(meta.total_vectors) + u64::from(inserted);
    if should_warn_flat_growth(
        effective_total,
        meta.small_n_threshold,
    ) {
        warning!(
            "pg_cubelet: index \"{}\" bootstrapped as a flat \
             (exact) index below small_n_threshold = {} rows and has \
             now grown to ~{} rows via inserts — scans remain exact \
             but pay a full heap scan per query; the maintenance \
             worker (cubelet.auto_maintain) rebuilds it into lists \
             once the table's statistics show small_n_threshold \
             vectors: if it stays flat, ANALYZE the table, see \
             cubelet.doctor() and cubelet.maintenance_status(), or \
             REINDEX it",
            idx.name(),
            meta.small_n_threshold,
            effective_total,
        );
        outgrown(FlatRows {
            built: meta.total_vectors,
            inserted,
            small_n_threshold: meta.small_n_threshold,
        });
    }
}

/// Whether inserts grew a flat index to twice `small_n_threshold`
/// rows: where it first warns, and from where the maintenance worker
/// may schedule its rebuild (`maintain::FlatGrowth`). A zero
/// threshold (the reloption's minimum) never does.
pub(crate) fn flat_outgrown(
    effective_total: u64,
    small_n_threshold: u32,
) -> bool {
    let threshold = u64::from(small_n_threshold);

    threshold > 0 && effective_total >= 2 * threshold
}

/// Whether the flat warning fires: at 2x `small_n_threshold` rows and
/// each further doubling, so a bulk load warns a handful of times.
/// The counter is serialized under the metapage lock, so each warns
/// once.
fn should_warn_flat_growth(
    effective_total: u64,
    small_n_threshold: u32,
) -> bool {
    let threshold = u64::from(small_n_threshold);

    flat_outgrown(effective_total, small_n_threshold)
        && effective_total.is_multiple_of(threshold)
        && (effective_total / threshold).is_power_of_two()
}

/// Walks `head`'s chain to its tail and appends one record: in place
/// (one page) or by extending the chain (two pages, one record). See
/// the module docs on locking. Refuses a sealed tail, and a page of
/// another chain than `chain_id`.
pub(crate) fn append_to_chain(
    index: Index,
    chain: ChainRef,
    format: Format,
    code_bytes: usize,
    has_filter: bool,
    record: &ListRecord<'_>,
) -> Result<(), Refused> {
    let geometry =
        pages::Geometry::new(format, code_bytes, has_filter);
    let capacity = geometry.capacity;
    let mut hops = Walker::new(index).hops(Chain::List);
    let mut block = chain.head;
    let chain_id = chain.id;

    loop {
        // A corrupt, cyclic chain must raise, not spin holding page
        // locks.
        hops.step();
        let mut tail = index.read(block, Lock::Exclusive);
        // Before the parse: a reused page may be of another kind.
        if pages::chain_id_of(tail.contents()) != Some(chain_id) {
            return Err(Refused::Retired);
        }
        let list_page = match ListPage::parse(
            tail.contents(),
            format,
            code_bytes,
            has_filter,
        ) {
            Ok(list_page) => list_page,
            Err(problem) => {
                drop(tail);
                crate::engine::buffer::corrupt!(
                    index,
                    "pg_cubelet: corrupt list page at block {block} \
                     — {problem}"
                )
            }
        };
        // Under the lock: a concurrent extender may have linked a new
        // tail.
        let next_block = list_page.next_block;
        if next_block != INVALID_BLOCK {
            block = next_block;
            continue;
        }
        if list_page.sealed() {
            return Err(Refused::Sealed);
        }
        let n = list_page.n;

        if n > 0 && n < capacity {
            // In place: only the new slots and the count change, a
            // delta record. They must lie below `pd_lower`: generic
            // WAL zeroes the hole above it, which would drop the
            // record silently.
            let lower = tail.lower();
            let needed =
                pages::CONTENTS_OFFSET + geometry.layout(n + 1).end;
            if lower < needed {
                drop(tail);
                crate::engine::buffer::corrupt!(
                    index,
                    "pg_cubelet: corrupt list page at block {block} \
                     — pd_lower {lower} ends before its arrays \
                     ({needed})"
                );
            }
            if let Err(problem) = buffer::try_write(
                index,
                [(&mut tail, Image::Delta)],
                |[image]| {
                    pages::append_in_place(
                        image.contents_mut(),
                        &geometry,
                        record,
                    )
                },
            ) {
                drop(tail);
                crate::engine::buffer::corrupt!(
                    index,
                    "pg_cubelet: corrupt list page at block {block} \
                     — {problem}"
                );
            }

            return Ok(());
        }

        if n < capacity {
            // A tail VACUUM emptied has no array layout yet: write it
            // whole.
            let mut appended =
                ListBody::with_capacity(&geometry, n + 1);
            for i in 0..n {
                appended.push(&list_page.record(i));
            }
            appended.push(record);
            let mut body = appended.finish(next_block, chain_id);
            // The page's flags stay: a head's touched mark.
            pages::set_flags_in_place(&mut body, list_page.flags());
            write_whole(index, &mut tail, &body);

            return Ok(());
        }

        // Tail full: extend. The fresh page is allocated under the
        // tail's lock so the link and the fresh contents commit as
        // one record; no walker sees one without the other.
        //
        // A freed page is locked conditionally (`Index::allocate`);
        // else `Index::extend` takes the extension lock: under
        // `aminsert`'s RowExclusiveLock two backends extending
        // different tails could otherwise get the same block and
        // cross-link the chains. Taking it while holding the tail is
        // nbtree's `_bt_split` pattern; it cannot deadlock, since the
        // holder touches only its own fresh page. The link word must
        // lie below `pd_lower`.
        let lower = tail.lower();
        if lower < pages::CONTENTS_OFFSET + 4 {
            drop(tail);
            crate::engine::buffer::corrupt!(
                index,
                "pg_cubelet: corrupt list page at block {block} — \
                 pd_lower {lower} ends inside its header"
            );
        }
        let mut fresh = index.allocate();
        let fresh_block = fresh.block();
        let mut single = ListBody::with_capacity(&geometry, 1);
        single.push(record);
        let body = single.finish(INVALID_BLOCK, chain_id);
        buffer::write(
            index,
            [(&mut tail, Image::Delta), (&mut fresh, Image::Full)],
            |[tail, fresh]| {
                // Only the old tail's `next_block` changes.
                tail.contents_mut()[..4]
                    .copy_from_slice(&fresh_block.to_le_bytes());
                fresh.write_body(&body);
            },
        );

        return Ok(());
    }
}

/// Rewrites `page` whole with `body`: the same sequence
/// `build::write_page`/`vacuum::sweep_page` use.
fn write_whole(
    index: Index,
    page: &mut buffer::PageBuf,
    body: &[u8],
) {
    buffer::write(index, [(page, Image::Full)], |[image]| {
        image.write_body(body)
    });
}

/// Sets the `pd_lower` of page `block` (WAL-logged): lets a test give
/// a list page a header that ends before its arrays.
#[cfg(feature = "pg_test")]
pub(crate) fn test_set_pd_lower(
    index: Index,
    block: pg_sys::BlockNumber,
    lower: u16,
) {
    let mut page = index.read(block, Lock::Exclusive);
    buffer::write(index, [(&mut page, Image::Full)], |[image]| {
        image.set_lower(lower as usize)
    });
}

#[cfg(test)]
mod tests {
    use super::{flat_outgrown, nearest_list, should_warn_flat_growth};
    use crate::engine::{
        cache::Directory, metapage::INVALID_BLOCK, metric::Metric,
    };

    /// A NaN list never wins over a number, whatever its sign (x86
    /// arithmetic sets it, which `total_cmp` puts first), and an
    /// empty list never wins.
    #[test]
    fn the_nearest_list_is_not_a_nan_or_an_empty_one() {
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for nan in [f32::NAN, -f32::NAN] {
                let mut directory =
                    Directory::try_with_capacity(2, 64, 5).unwrap();
                for (centroid, head) in [
                    ([nan; 2], 10),
                    ([1.0, 0.0], INVALID_BLOCK),
                    ([-1.0, 0.0], 12),
                    ([1.0, 0.5], 13),
                    ([nan; 2], 14),
                ] {
                    directory.push(centroid, head, 1, |_, _| ());
                }
                assert_eq!(
                    nearest_list(
                        &directory,
                        metric,
                        &[1.0, 0.0],
                        &[]
                    ),
                    Some(3),
                    "{metric:?}"
                );
                assert_eq!(
                    nearest_list(
                        &directory,
                        metric,
                        &[1.0, 0.0],
                        &[3]
                    ),
                    Some(2),
                    "{metric:?}: a sealed list is passed over"
                );
            }
        }
    }

    #[test]
    fn flat_growth_warning_fires_at_2x_then_each_doubling() {
        let t = 100;
        // Below 2x: never.
        assert!(!should_warn_flat_growth(100, t));
        assert!(!should_warn_flat_growth(199, t));
        // At 2x and each doubling: exactly there.
        assert!(should_warn_flat_growth(200, t));
        assert!(!should_warn_flat_growth(201, t));
        assert!(!should_warn_flat_growth(300, t));
        assert!(should_warn_flat_growth(400, t));
        assert!(!should_warn_flat_growth(450, t));
        assert!(!should_warn_flat_growth(1000, t));
        assert!(should_warn_flat_growth(1600, t));
        // A zero threshold (reloption min) never warns.
        assert!(!should_warn_flat_growth(1000, 0));
    }

    #[test]
    fn a_flat_index_is_outgrown_from_2x_its_threshold() {
        assert!(!flat_outgrown(199, 100));
        assert!(flat_outgrown(200, 100));
        // Between the warnings too.
        assert!(flat_outgrown(301, 100));
        assert!(!flat_outgrown(1000, 0));
    }
}
