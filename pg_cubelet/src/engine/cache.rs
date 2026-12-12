//! The backend's cache of each index's metapage and centroid
//! directory: read once per relcache lifetime, not once per call.
//!
//! Owned by Rust and refcounted, so nothing a scan holds can dangle:
//! an invalidation processed mid-scan (the first lock a backend takes
//! on a relation, a TOAST fetch among them) only drops the map's
//! reference. Entries go with the relcache entry they shadow: a
//! relcache callback evicts them, and each is keyed to its
//! relfilenode besides, so a rebuild is never served the old
//! directory.
//!
//! Staleness: the metapage and the directory change only through a
//! rebuild (VACUUM rewrites list records in place, `aminsert`
//! appends to list chains and never touches the directory), and a
//! rebuild swaps the relfilenode. The one metapage field inserts do
//! change, `inserted_since_build`, is advisory through this cache
//! ([`MetaPage::inserted_since_build`]).

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

use pgrx::pg_sys;

use super::{buffer::Index, metapage::MetaPage};

/// An index's centroid directory: per entry the centroid, its list's
/// first block and the rotated centroid `P^T c` the per-list query
/// prep subtracts.
pub(crate) struct Directory {
    dim: usize,
    padded: usize,
    centroids: Vec<f32>,
    heads: Vec<u32>,
    rotated: Vec<f32>,
}

impl Directory {
    /// An empty directory of room for `n` entries.
    /// Room for `n` entries; `Err` rather than an abort when the
    /// allocator refuses.
    pub(crate) fn try_with_capacity(
        dim: usize,
        padded: usize,
        n: usize,
    ) -> Result<Self, std::collections::TryReserveError> {
        let mut directory = Directory {
            dim,
            padded,
            centroids: Vec::new(),
            heads: Vec::new(),
            rotated: Vec::new(),
        };
        directory.centroids.try_reserve_exact(n * dim)?;
        directory.heads.try_reserve_exact(n)?;
        directory.rotated.try_reserve_exact(n * padded)?;
        Ok(directory)
    }

    pub(crate) fn push(
        &mut self,
        centroid: impl IntoIterator<Item = f32>,
        head: u32,
        rotate: impl FnOnce(&[f32], &mut [f32]),
    ) {
        let at = self.centroids.len();
        self.centroids.extend(centroid);
        assert_eq!(
            self.centroids.len() - at,
            self.dim,
            "pg_cubelet: a directory entry of another dimension"
        ); // internal
        self.heads.push(head);
        let to = self.rotated.len();
        self.rotated.resize(to + self.padded, 0.0);
        rotate(&self.centroids[at..], &mut self.rotated[to..]);
    }

    pub(crate) fn n_entries(&self) -> usize {
        self.heads.len()
    }

    pub(crate) fn centroid(
        &self,
        i: usize,
    ) -> &[f32] {
        &self.centroids[i * self.dim..(i + 1) * self.dim]
    }

    /// Entry `i`'s rotated centroid, `D` floats.
    pub(crate) fn rotated(
        &self,
        i: usize,
    ) -> &[f32] {
        &self.rotated[i * self.padded..(i + 1) * self.padded]
    }

    /// The first block of entry `i`'s list, `INVALID_BLOCK` if empty.
    pub(crate) fn list_head(
        &self,
        i: usize,
    ) -> pg_sys::BlockNumber {
        self.heads[i]
    }
}

struct Entry {
    relfilenode: pg_sys::RelFileNumber,
    meta: MetaPage,
    directory: Option<Rc<Directory>>,
}

thread_local! {
    static CACHE: RefCell<HashMap<pg_sys::Oid, Entry>> =
        RefCell::new(HashMap::new());
    /// Set when an invalidation found the map borrowed: the next
    /// access drops everything.
    static FLUSH: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` on the map. Nothing in here calls into Postgres, so no
/// invalidation can arrive while it is borrowed.
fn with_cache<T>(
    f: impl FnOnce(&mut HashMap<pg_sys::Oid, Entry>) -> T
) -> T {
    CACHE.with_borrow_mut(|cache| {
        if FLUSH.replace(false) {
            cache.clear();
        }
        f(cache)
    })
}

/// `index`'s entry, if it is of the current relfilenode.
fn live(
    cache: &mut HashMap<pg_sys::Oid, Entry>,
    oid: pg_sys::Oid,
    relfilenode: pg_sys::RelFileNumber,
) -> Option<&mut Entry> {
    cache
        .get_mut(&oid)
        .filter(|entry| entry.relfilenode == relfilenode)
}

pub(crate) fn meta(index: Index) -> Option<MetaPage> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| live(cache, oid, relfilenode).map(|e| e.meta))
}

/// Caches `meta` for `index`, dropping a directory of an older
/// relfilenode.
pub(crate) fn put_meta(
    index: Index,
    meta: MetaPage,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        cache.insert(
            oid,
            Entry {
                relfilenode,
                meta,
                directory: None,
            },
        )
    });
}

pub(crate) fn directory(index: Index) -> Option<Rc<Directory>> {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        live(cache, oid, relfilenode)
            .and_then(|entry| entry.directory.clone())
    })
}

/// Caches `directory` with `index`'s metapage entry, if that is still
/// there (an invalidation may have dropped it while the directory was
/// read).
pub(crate) fn put_directory(
    index: Index,
    directory: Rc<Directory>,
) {
    let (oid, relfilenode) = (index.oid(), index.relfilenode());
    with_cache(|cache| {
        if let Some(entry) = live(cache, oid, relfilenode) {
            entry.directory = Some(directory);
        }
    });
}

/// TEST-ONLY: whether anything is cached for `oid`.
#[cfg(feature = "pg_test")]
pub(crate) fn is_cached(oid: pg_sys::Oid) -> bool {
    with_cache(|cache| cache.contains_key(&oid))
}

/// Registers the eviction callback; once per backend (`_PG_init`).
pub(crate) fn init() {
    // SAFETY: `evict` matches `RelcacheCallbackFunction` and lives as
    // long as the library.
    unsafe {
        pg_sys::CacheRegisterRelcacheCallback(
            Some(evict),
            pg_sys::Datum::from(0),
        )
    }
}

/// The relcache callback: drops `relid`'s entry, or every entry for
/// `InvalidOid` (a cache reset). Must not raise.
unsafe extern "C-unwind" fn evict(
    _arg: pg_sys::Datum,
    relid: pg_sys::Oid,
) {
    // `try_with`: past the thread-locals' teardown at exit there is
    // nothing left to evict, and a panic here would abort.
    let evicted =
        CACHE.try_with(|cache| match cache.try_borrow_mut() {
            Ok(mut cache) => {
                if relid == pg_sys::InvalidOid {
                    cache.clear();
                } else {
                    cache.remove(&relid);
                }
                true
            }
            Err(_) => false,
        });
    if evicted == Ok(false) {
        let _ = FLUSH.try_with(|flush| flush.set(true));
    }
}

#[cfg(test)]
mod tests {
    use super::Directory;

    #[test]
    fn a_directory_too_large_to_allocate_is_an_error() {
        // 2^60 floats: past `isize::MAX` bytes, refused up front.
        assert!(
            Directory::try_with_capacity(1 << 20, 1 << 20, 1 << 40)
                .is_err()
        );
        assert!(Directory::try_with_capacity(8, 64, 4).is_ok());
    }
}
