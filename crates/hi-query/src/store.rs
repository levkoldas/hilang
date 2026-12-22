//! Concurrent content-addressed blob & ref store with optional atomic disk persistence.

use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use dashmap::DashMap;
use hi_hash::Hash;
use parking_lot::Mutex;
use thiserror::Error;

/// Magic header prefixing zstd-compressed blobs on disk.
const ZSTD_BLOB_MAGIC: &[u8; 4] = b"HIZS";
/// Default zstd compression level when enabled via [`Store::with_zstd`].
const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Errors returned by verified store operations.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("store: corrupt object {expected}: disk bytes hashed to {actual}")]
    CorruptObject { expected: Hash, actual: Hash },
    #[error("store: non-regular object entry for {hash}")]
    NonRegularObject { hash: Hash },
    #[error("store: corrupt ref {key}: invalid hex digest")]
    CorruptRef { key: Hash },
    #[error("store: I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Concurrent content-addressed blob and ref store.
///
/// Blobs are stored in memory in a sharded `DashMap<Hash, Arc<[u8]>>` and refs
/// in a `DashMap<Hash, Hash>`. When opened with a directory, blobs are persisted
/// under `dir/objects/<hex>` and refs under `dir/refs/<hex>` using atomic
/// temporary-file writes + rename, with BLAKE2b-256 re-verification on every disk read.
#[derive(Debug)]
pub struct Store {
    dir: Option<PathBuf>,
    blobs: DashMap<Hash, Arc<[u8]>>,
    refs: DashMap<Hash, Hash>,
    zstd_level: Option<i32>,
    max_memory_entries: Option<usize>,
    blob_order: Mutex<VecDeque<Hash>>,
    ref_order: Mutex<VecDeque<Hash>>,
}

impl Default for Store {
    fn default() -> Self {
        Self::in_memory()
    }
}

impl Store {
    /// Creates an in-memory-only store with no disk persistence.
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            dir: None,
            blobs: DashMap::new(),
            refs: DashMap::new(),
            zstd_level: None,
            max_memory_entries: None,
            blob_order: Mutex::new(VecDeque::new()),
            ref_order: Mutex::new(VecDeque::new()),
        }
    }

    /// Alias for [`Self::in_memory`].
    #[must_use]
    pub fn new_memory() -> Self {
        Self::in_memory()
    }

    /// Opens or creates a disk-backed store rooted at `dir`.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let root = dir.as_ref().to_path_buf();
        fs::create_dir_all(root.join("objects"))?;
        fs::create_dir_all(root.join("refs"))?;
        Ok(Self {
            dir: Some(root),
            blobs: DashMap::new(),
            refs: DashMap::new(),
            zstd_level: None,
            max_memory_entries: None,
            blob_order: Mutex::new(VecDeque::new()),
            ref_order: Mutex::new(VecDeque::new()),
        })
    }

    /// Opens a disk-backed store if `dir` is `Some`, or an in-memory store if `None`.
    pub fn new(dir: Option<PathBuf>) -> io::Result<Self> {
        match dir {
            Some(path) => Self::open(path),
            None => Ok(Self::in_memory()),
        }
    }

    /// Enables or disables `zstd` disk blob compression (default level 3).
    ///
    /// Both compressed (`HIZS`-prefixed) and legacy raw blobs are read
    /// transparently regardless of this setting.
    #[must_use]
    pub fn with_zstd(mut self, enabled: bool) -> Self {
        self.zstd_level = enabled.then_some(DEFAULT_ZSTD_LEVEL);
        self
    }

    /// Enables `zstd` disk blob compression at an explicit compression `level`.
    #[must_use]
    pub fn with_zstd_level(mut self, level: i32) -> Self {
        self.zstd_level = Some(level);
        self
    }

    /// Configures a maximum in-memory entry count for cached blobs and refs
    /// using FIFO eviction. Unbounded by default.
    #[must_use]
    pub fn with_max_memory_entries(mut self, max_entries: usize) -> Self {
        self.max_memory_entries = Some(max_entries);
        self
    }

    /// Returns the configured zstd compression level, if enabled.
    #[inline]
    #[must_use]
    pub fn zstd_level(&self) -> Option<i32> {
        self.zstd_level
    }

    /// Returns the configured in-memory entry cap, if bounded.
    #[inline]
    #[must_use]
    pub fn max_memory_entries(&self) -> Option<usize> {
        self.max_memory_entries
    }

    fn insert_blob_mem(&self, h: Hash, arc: Arc<[u8]>) {
        let Some(cap) = self.max_memory_entries else {
            self.blobs.entry(h).or_insert(arc);
            return;
        };
        if cap == 0 {
            return;
        }
        let mut order = self.blob_order.lock();
        if self.blobs.contains_key(&h) {
            return;
        }
        while order.len() >= cap {
            if let Some(victim) = order.pop_front() {
                self.blobs.remove(&victim);
            } else {
                break;
            }
        }
        self.blobs.insert(h, arc);
        order.push_back(h);
    }

    fn insert_ref_mem(&self, key: Hash, val: Hash) {
        let Some(cap) = self.max_memory_entries else {
            self.refs.insert(key, val);
            return;
        };
        if cap == 0 {
            return;
        }
        let mut order = self.ref_order.lock();
        let existed = self.refs.insert(key, val).is_some();
        if !existed {
            while order.len() >= cap {
                if let Some(victim) = order.pop_front() {
                    self.refs.remove(&victim);
                } else {
                    break;
                }
            }
            order.push_back(key);
        }
    }

    /// Returns the root directory if this store is disk-backed.
    #[inline]
    #[must_use]
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// Stores `data` by its BLAKE2b-256 content address and returns the address.
    ///
    /// On a disk-backed store, if an existing regular object file already holds the
    /// exact bytes of `data`, it is reused without rewriting (preserving mtime).
    /// If the on-disk object is missing, non-regular, or corrupted, it is repaired
    /// via an atomic temp-file + rename write.
    pub fn put(&self, data: &[u8]) -> io::Result<Hash> {
        let h = Hash::bytes(data);
        if self.blobs.contains_key(&h) {
            return Ok(h);
        }

        if let Some(dir) = &self.dir {
            let path = object_path(dir, h);
            // Check exact bytes (not just filename) so `put` repairs corrupt entries
            // without rewriting already-valid immutable cache objects.
            if let Ok(meta) = fs::symlink_metadata(&path)
                && meta.is_file()
                && let Ok(stored_raw) = fs::read(&path)
                && let Ok(stored_plain) = decode_verified_disk_blob(&stored_raw, h)
                && stored_plain.as_slice() == data
            {
                self.insert_blob_mem(h, Arc::from(stored_plain));
                return Ok(h);
            }
            if let Some(level) = self.zstd_level {
                let compressed = zstd::bulk::compress(data, level)?;
                let mut payload = Vec::with_capacity(ZSTD_BLOB_MAGIC.len() + compressed.len());
                payload.extend_from_slice(ZSTD_BLOB_MAGIC);
                payload.extend_from_slice(&compressed);
                write_atomic(&path, &payload)?;
            } else {
                write_atomic(&path, data)?;
            }
        }

        self.insert_blob_mem(h, Arc::from(data));
        Ok(h)
    }

    /// Retrieves a blob by content address, distinguishing a clean miss (`Ok(None)`)
    /// from on-disk corruption (`Err(StoreError::CorruptObject { .. })`).
    pub fn get_checked(&self, h: Hash) -> std::result::Result<Option<Arc<[u8]>>, StoreError> {
        if let Some(entry) = self.blobs.get(&h) {
            return Ok(Some(Arc::clone(entry.value())));
        }

        let Some(dir) = &self.dir else {
            return Ok(None);
        };

        let path = object_path(dir, h);
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(StoreError::Io(err)),
        };
        if !meta.is_file() {
            return Err(StoreError::NonRegularObject { hash: h });
        }

        let raw = match fs::read(&path) {
            Ok(d) => d,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(StoreError::Io(err)),
        };

        let data = decode_verified_disk_blob(&raw, h)?;

        let arc: Arc<[u8]> = Arc::from(data);
        self.insert_blob_mem(h, Arc::clone(&arc));
        Ok(Some(arc))
    }

    /// Retrieves an immutable blob by content address.
    ///
    /// Disk hits are re-verified with BLAKE2b-256; missing or corrupted objects
    /// cleanly return `None`.
    #[inline]
    #[must_use]
    pub fn get(&self, h: Hash) -> Option<Arc<[u8]>> {
        self.get_checked(h).ok().flatten()
    }

    /// Reports whether `h` addresses a valid blob in the store.
    ///
    /// A disk hit is subject to the same BLAKE2b-256 integrity check as [`Self::get`].
    #[inline]
    #[must_use]
    pub fn has(&self, h: Hash) -> bool {
        self.get(h).is_some()
    }

    /// Associates ref `key` with target content address `val`.
    pub fn set_ref(&self, key: Hash, val: Hash) -> io::Result<()> {
        if let Some(dir) = &self.dir {
            let path = ref_path(dir, key);
            write_atomic(&path, val.to_hex().as_bytes())?;
        }
        self.insert_ref_mem(key, val);
        Ok(())
    }

    /// Looks up the target hash for ref `key`, distinguishing a clean miss from
    /// on-disk ref corruption or non-regular filesystem entries.
    pub fn get_ref_checked(&self, key: Hash) -> std::result::Result<Option<Hash>, StoreError> {
        if let Some(val) = self.refs.get(&key) {
            return Ok(Some(*val));
        }

        let Some(dir) = &self.dir else {
            return Ok(None);
        };

        let path = ref_path(dir, key);
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(StoreError::Io(err)),
        };
        if !meta.is_file() {
            return Err(StoreError::NonRegularObject { hash: key });
        }

        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(StoreError::Io(err)),
        };

        let text = std::str::from_utf8(&bytes).map_err(|_| StoreError::CorruptRef { key })?;
        let val = Hash::from_hex(text).map_err(|_| StoreError::CorruptRef { key })?;
        self.insert_ref_mem(key, val);
        Ok(Some(val))
    }

    /// Looks up the target hash for ref `key`.
    ///
    /// Missing or malformed on-disk refs cleanly return `None`.
    #[inline]
    #[must_use]
    pub fn get_ref(&self, key: Hash) -> Option<Hash> {
        self.get_ref_checked(key).ok().flatten()
    }

    /// Number of blobs currently resident in memory.
    #[inline]
    #[must_use]
    pub fn cached_blob_count(&self) -> usize {
        self.blobs.len()
    }

    /// Number of refs currently resident in memory.
    #[inline]
    #[must_use]
    pub fn cached_ref_count(&self) -> usize {
        self.refs.len()
    }
}

/// Transparently decodes either a `HIZS`-prefixed zstd-compressed blob or a raw
/// uncompressed blob, verifying its BLAKE2b-256 content address against `expected`.
fn decode_verified_disk_blob(raw: &[u8], expected: Hash) -> std::result::Result<Vec<u8>, StoreError> {
    if let Some(compressed) = raw.strip_prefix(ZSTD_BLOB_MAGIC)
        && let Ok(plain) = zstd::stream::decode_all(compressed)
        && Hash::bytes(&plain) == expected
    {
        return Ok(plain);
    }
    let actual = Hash::bytes(raw);
    if actual == expected {
        return Ok(raw.to_vec());
    }
    Err(StoreError::CorruptObject { expected, actual })
}

#[inline]
fn object_path(dir: &Path, h: Hash) -> PathBuf {
    dir.join("objects").join(h.to_hex())
}

#[inline]
fn ref_path(dir: &Path, key: Hash) -> PathBuf {
    dir.join("refs").join(key.to_hex())
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Guard that removes an uncommitted temporary file if a write or rename fails or unwinds.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Atomically writes `data` to `path` via a unique same-directory temp file and rename.
pub(crate) fn write_atomic(path: &Path, data: &[u8]) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "atomic write target has no parent directory",
        )
    })?;

    let pid = std::process::id();
    let (mut file, tmp_path) = loop {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".tmp-{pid}-{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (f, candidate),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    };

    let mut guard = TempFileGuard::new(tmp_path);
    file.write_all(data)?;
    drop(file);
    fs::rename(&guard.path, path)?;
    guard.disarm();
    Ok(())
}
