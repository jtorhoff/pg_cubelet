//! `aminsert`'s body: append the row to the list of its nearest
//! centroid, one or two pages per record.
//!
//! ## Clustered insert
//! Pick the nearest centroid of the nearest groups from the cached
//! directory (`scan::cached_directory`, [`Directory::nearest`]),
//! encode the vector relative to it (the unit vector for cosine), all
//! as the build would, and append it to that list's last page, or
//! extend the chain when that page is full. One
//! GenericXLog record touches the tail (delta: the arrays sit at
//! fixed offsets, `pages`) and, when extending, the fresh page:
//! within `MAX_GENERIC_XLOG_PAGES`.
//!
//! **Empty lists stay empty.** A list empty at build time has no head
//! in the directory. Such an insert goes to the nearest centroid with
//! a non-empty list instead, of the same groups if they have one:
//! assignment is approximate anyway, that centroid ranks next, and
//! the rescore is exact. A list never loses
//! its head: VACUUM keeps emptied pages in the chain, and a list it
//! rewrites (`engine::split`, "Sparse lists") keeps one.
//!
//! **Splits.** VACUUM splits a grown list (`engine::split`) while
//! inserts append to it, and seals its tail as it publishes the
//! halves; it rewrites a sparse one the same way. A sealed tail
//! with the metapage's generation moved, or a tail of another chain
//! id, means this backend's directory is older than the split: it
//! is read again and the row placed anew. A seal
//! with the generation unmoved is what a split that stopped left: the
//! row is appended.
//!
//! **Finding the tail.** A walk from the head for every row would
//! make a load into one list quadratic, so the walk starts at the
//! page this backend's last insert into the list ended on
//! ([`Directory::tail_hint`]). Pages are only added to a chain, at
//! its end, so that page leads to the tail while it carries the
//! chain's id; once it does not (the chain was retired, its page
//! freed or reused), the walk starts over at the head. No chain id is
//! ever used again.
//!
//! ## Concurrency
//! The chain walk locks one page at a time: the page last seen to be
//! the tail exclusively, as it most likely still is, any other
//! shared, so as not to hold up scans. A shared page without a
//! `next_block` is locked again, exclusively, and `next_block` read
//! again under that lock before the page is taken for the tail: it
//! only goes `INVALID -> valid`, so a page that grew a `next`
//! forwards the walk. Racing extenders
//! of one tail serialize on its lock; extenders of different tails
//! get different pages (`buffer::Index::allocate`: a freed page's
//! conditional lock, or the relation extension lock). The counter
//! bump locks block 0 alone and releases it before the walk, so no
//! path holds two page locks but tail + fresh page, which no other
//! backend can reach yet, and a sealed tail + block 0, in a
//! publish's order (`engine::split`).
//!
//! ## The drift counter
//! Every insert bumps `inserted_since_build` in its own record, after
//! validation (an erroring insert bumps nothing) and before the
//! append (a crash in between leaves it one high). The stats page's
//! counts understate a value by at most the bumps since they were
//! taken (`engine::stats`), so mode selection divides by their total
//! plus those, a lower bound on the fraction: staleness routes
//! towards mode L (exact), never away. GenericXLog writes are not
//! transactional, so an aborted insert's bump (and record, invisible
//! to scans and swept by VACUUM) stays, overcounting in the same safe
//! direction until the next build.
//!
//! Folding the bump into the append's record would close the crash
//! window and halve the WAL records, but holds block 0 exclusively
//! for the whole append, serializing every inserter.
//!
//! ## Index built flat
//! An insert appends to its one list, or to the nearest once VACUUM
//! has split that. At 2x `small_n_threshold` and
//! each further doubling it WARNs ([`should_warn_flat_growth`])
//! instead of building inside the user's `INSERT` (seconds of
//! k-means, unasked-for locks): from 2x ([`flat_outgrown`]) the
//! maintenance worker schedules the index and rebuilds it, if the
//! table's statistics say that makes lists (`maintain::FlatGrowth`)
//! and it is no larger than `cubelet.auto_rebuild_at` allows. Where
//! it is, or `cubelet.auto_maintain` is off, the warning says to
//! REINDEX. The
//! insert that warns hands the index's [`FlatRows`] to
//! `am::aminsert`'s callback, which asks the worker for that round,
//! so it does not wait for the worker's nap
//! (`maintain::wake_for_outgrown`). Until the rebuild VACUUM splits
//! the list (`engine::split`): the index still counts as built flat,
//! and warns.

#![forbid(unsafe_code)]

use std::borrow::Cow;

use pgrx::prelude::*;

use crate::errors::Notice;

use super::{
    buffer::{self, Image, Index, Lock},
    chain::{Chain, ChainRef, Walker},
    distance,
    metapage::{self, FlatRows, Format, INVALID_BLOCK, MetaPage},
    metric::{Metric, first_non_finite},
    pages::{self, ListBody, ListPage, ListRecord},
    rabitq, scan,
};

/// [`append_to_chain`] did not append: a split or a rewrite has
/// retired the chain since this backend read its directory (or the
/// index is corrupt).
#[derive(Debug)]
pub(crate) struct Retired;

/// `aminsert` (module docs) of a row's vector and filter value.
/// `am::aminsert` has skipped NULL vectors; a cosine index skips
/// zero ones too ([`Metric::indexes`]). `outgrown` gets the
/// index's [`FlatRows`] where this insert warns that it outgrew
/// `small_n_threshold`, and says whether the worker rebuilds an
/// index of its size.
pub(crate) fn insert_row(
    idx: Index,
    vector: Vec<f32>,
    filter: Option<i64>,
    heap_tid: (pg_sys::BlockNumber, pg_sys::OffsetNumber),
    meta: &MetaPage,
    outgrown: impl FnOnce(FlatRows) -> bool,
) {
    super::cpu_paths::report_rejected_paths();

    // Anything that can fail runs before the bump: the bump is not
    // transactional, so a later error would leave a permanent +1.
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
    if !meta.metric.indexes(&vector) {
        return;
    }

    let fnull = meta.has_filter() && filter.is_none();
    let fval = filter.unwrap_or(0);

    // Encoded relative to its list's centroid; the unit vector for
    // cosine, as the build.
    let rotation = scan::cached_rotation(idx, meta);
    let mut unit;
    let x: &[f32] = if meta.metric == Metric::Cosine {
        unit = vector.clone();
        distance::normalize(&mut unit);
        &unit
    } else {
        &vector
    };

    let mut outgrown = Some(outgrown);

    // A split or a rewrite (`engine::split`) that has published
    // since the directory was read moves the generation: read it
    // again.
    let mut meta = *meta;
    let mut directory = scan::cached_directory(idx, &meta);
    loop {
        // A build that finds rows gives some list one, and one that
        // finds none is flat (`build::build_index`); a flat index's
        // one chain always has a head; no list loses its head. A
        // directory with no head is a corrupt one.
        let Some(entry) = directory.nearest(meta.metric, &vector)
        else {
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
            if meta.built_flat() {
                warn_flat_growth(idx, &meta, inserted, outgrown);
            }
        }
        #[cfg(feature = "pg_test")]
        if let Some(split) = TEST_BEFORE_APPEND.take() {
            split();
        }
        if let Ok(tail) = append_to_chain(
            idx,
            directory.chain(entry),
            directory.tail_hint(entry),
            meta.format,
            meta.code_bytes(),
            meta.has_filter(),
            &record,
        ) {
            directory.set_tail_hint(entry, tail);

            return;
        }
        let now = metapage::read(idx);
        if now.generation == meta.generation {
            // Nothing published, yet the chain is another's.
            crate::engine::buffer::corrupt!(
                idx,
                "pg_cubelet: corrupt index — list {entry}'s chain \
                 carries another chain id"
            )
        }
        meta = now;
        directory = scan::cached_directory(idx, &meta);
    }
}

#[cfg(feature = "pg_test")]
thread_local! {
    /// TEST-ONLY: runs once, after an insert chose its list and
    /// before it appends to it.
    pub(crate) static TEST_BEFORE_APPEND:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: runs once, after an insert saw a page to be the
    /// tail and before it locks that page to append.
    pub(crate) static TEST_BEFORE_TAIL_LOCK:
        std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    /// TEST-ONLY: the list pages inserts read while it is `Some`,
    /// and whether each was locked exclusively.
    pub(crate) static TEST_READS:
        std::cell::RefCell<Option<Vec<(pg_sys::BlockNumber, bool)>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "pg_test")]
fn test_note_read(
    block: pg_sys::BlockNumber,
    exclusive: bool,
) {
    TEST_READS.with_borrow_mut(|reads| {
        if let Some(reads) = reads {
            reads.push((block, exclusive));
        }
    });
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
/// it (`maintain::wake_for_outgrown`), which the warning promises
/// only if that says so. Before the append, so an append that fails
/// still asks: the counter bump is kept.
fn warn_flat_growth(
    idx: Index,
    meta: &MetaPage,
    inserted: u32,
    outgrown: impl FnOnce(FlatRows) -> bool,
) {
    let effective_total =
        u64::from(meta.total_vectors) + u64::from(inserted);
    if should_warn_flat_growth(
        effective_total,
        meta.small_n_threshold,
    ) {
        let rebuilds = outgrown(FlatRows {
            built: meta.total_vectors,
            inserted,
            small_n_threshold: meta.small_n_threshold,
        });
        let advice = if rebuilds {
            format!(
                "the maintenance worker (cubelet.auto_maintain, \
                 cubelet.auto_rebuild_at) rebuilds it once the \
                 table's statistics show small_n_threshold vectors: \
                 if it does not, ANALYZE the table, see \
                 cubelet.doctor() and cubelet.maintenance_status(), \
                 or {}",
                idx.reindex_hint()
            )
        } else {
            format!(
                "once its rows are loaded, {}",
                idx.reindex_hint()
            )
        };
        Notice::new(format!(
            "pg_cubelet: index {} bootstrapped as a flat (one-list) \
             index with {} rows and has now grown to ~{} rows via \
             inserts: VACUUM splits its list, but a rebuilt index \
             searches faster",
            idx.qualified_name(),
            meta.total_vectors,
            effective_total,
        ))
        .hint(advice)
        .warning();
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

/// Walks `chain` to its tail, from `hint` if that is still a page of
/// it, and appends one record: in place (one page) or by extending
/// the chain (two pages, one record). Returns the page it is on, the
/// tail. See the module docs on locking. Refuses a chain a split or
/// a rewrite has retired, and a page of another chain.
pub(crate) fn append_to_chain(
    index: Index,
    chain: ChainRef,
    mut hint: Option<pg_sys::BlockNumber>,
    format: Format,
    code_bytes: usize,
    has_filter: bool,
    record: &ListRecord<'_>,
) -> Result<pg_sys::BlockNumber, Retired> {
    let geometry =
        pages::Geometry::new(format, code_bytes, has_filter);
    let capacity = geometry.capacity;
    let chain_id = chain.id;
    // The hint is most likely the tail; the head of an unknown list
    // is not.
    let (mut block, mut lock) = match hint {
        Some(block) => (block, Lock::Exclusive),
        None => (chain.head, Lock::Share),
    };
    // A corrupt, cyclic chain must raise, not spin. A page read again
    // under the other lock is no step: the count allows for one a
    // page.
    let mut hops = Walker::new(index).hops(Chain::List);
    hops.step();

    loop {
        let mut tail = index.read(block, lock);
        #[cfg(feature = "pg_test")]
        test_note_read(block, lock == Lock::Exclusive);
        // Before the parse: a reused page may be of another kind.
        if pages::chain_id_of(tail.contents()) != Some(chain_id) {
            let hinted = hint.take() == Some(block);
            if !hinted || block == chain.head {
                return Err(Retired);
            }
            // The hint is of a chain that was: is this one still?
            (block, lock) = (chain.head, Lock::Share);
            // Takes a cancel, which a page's lock holds off.
            drop(tail);
            hops.step();
            continue;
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
        let next_block = list_page.next_block;
        if next_block != INVALID_BLOCK {
            (block, lock) = (next_block, Lock::Share);
            drop(tail);
            hops.step();
            continue;
        }
        if lock == Lock::Share {
            // The tail, until the lock is given up: a concurrent
            // extender may link a new one before it is taken again.
            lock = Lock::Exclusive;
            #[cfg(feature = "pg_test")]
            {
                drop(tail);
                if let Some(other) = TEST_BEFORE_TAIL_LOCK.take() {
                    other();
                }
            }
            continue;
        }
        // Under the tail's lock, which a split or a rewrite holds
        // from its seal to its publish.
        if list_page.sealed()
            && metapage::read_generation_fresh(index)
                != Some(chain.generation)
        {
            return Err(Retired);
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

            return Ok(block);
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
            let body = appended.finish_rewrite(&list_page);
            write_whole(index, &mut tail, &body);

            return Ok(block);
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

        return Ok(fresh_block);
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
    use super::{flat_outgrown, should_warn_flat_growth};
    use crate::engine::{
        cache::{Directory, Shape},
        metapage::INVALID_BLOCK,
        metric::Metric,
    };

    /// A NaN list never wins over a number, whatever its sign (x86
    /// arithmetic sets it, which `total_cmp` puts first), and an
    /// empty list never wins.
    #[test]
    fn the_nearest_list_is_not_a_nan_or_an_empty_one() {
        for metric in [Metric::L2, Metric::Cosine, Metric::Ip] {
            for nan in [f32::NAN, -f32::NAN] {
                let mut directory = Directory::private(
                    Shape {
                        dim: 2,
                        padded: 64,
                        lists: 5,
                        groups: 0,
                    },
                    0,
                )
                .unwrap();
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
                    directory.nearest(metric, &[1.0, 0.0]),
                    Some(3),
                    "{metric:?}"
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
