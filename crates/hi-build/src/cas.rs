//! Local zstd-compressed Content-Addressed Storage (CAS), Action Cache, and
//! SLSA v1.1 provenance storage.
//!
//! Blobs live under `cas/<xx>/<digest>.zst` with mode `0444`, written
//! atomically via temp-file + rename, and re-hashed on every read to detect
//! corruption or tampering.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hi_hash::Hash;
use hi_manifest::Statement;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest as Sha2Digest, Sha256};

use crate::error::{BuildError, Result};

/// Zstandard compression level used for CAS blobs (matches zstd default).
const ZSTD_LEVEL: i32 = 3;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fixed 32-byte SHA-256 digest used on the REAPI v2 / bazel-remote HTTP wire
/// and in the REAPI server's SHA-256 blob store.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Sha256Hash(pub [u8; 32]);

impl Sha256Hash {
    #[inline]
    pub fn bytes(data: &[u8]) -> Self {
        let out: [u8; 32] = Sha256::digest(data).into();
        Self(out)
    }

    #[inline]
    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }

    pub fn from_hex(s: &str) -> Result<Self> {
        if s.len() != 64 {
            return Err(BuildError::Cas(format!(
                "sha256 digest {s:?}: {} hex digits, want 64",
                s.len()
            )));
        }
        let mut out = [0u8; 32];
        hex::decode_to_slice(s, &mut out)
            .map_err(|e| BuildError::Cas(format!("sha256 digest {s:?}: {e}")))?;
        Ok(Self(out))
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Sha256Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl fmt::Debug for Sha256Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sha256Hash({self})")
    }
}

impl Serialize for Sha256Hash {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Sha256Hash {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

/// Content-address digest key supported by [`BlobStore`].
pub trait DigestKey: Copy + Eq + fmt::Display + Send + Sync + 'static {
    fn digest(data: &[u8]) -> Self;
    fn hex_string(&self) -> String;
}

impl DigestKey for Hash {
    #[inline]
    fn digest(data: &[u8]) -> Self {
        Hash::bytes(data)
    }

    #[inline]
    fn hex_string(&self) -> String {
        self.to_hex()
    }
}

impl DigestKey for Sha256Hash {
    #[inline]
    fn digest(data: &[u8]) -> Self {
        Sha256Hash::bytes(data)
    }

    #[inline]
    fn hex_string(&self) -> String {
        self.to_hex()
    }
}

/// Content-addressed on-disk zstd blob store (`<dir>/<xx>/<hex>.zst`, mode `0444`).
///
/// Opening a store creates nothing on disk; subdirectories are created lazily on
/// the first `put`. Every `get` decompresses and re-hashes the payload against
/// its address, rejecting corrupted or tampered blobs.
#[derive(Debug, Clone)]
pub struct BlobStore<H: DigestKey> {
    dir: PathBuf,
    _marker: std::marker::PhantomData<H>,
}

impl<H: DigestKey> BlobStore<H> {
    /// Opens the blob store at `dir` without creating any directories.
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Returns the store's root directory.
    #[inline]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Returns the on-disk path `<dir>/<xx>/<hex>.zst` for `hash`.
    pub fn blob_path(&self, hash: H) -> PathBuf {
        let hex = hash.hex_string();
        self.dir.join(&hex[..2]).join(format!("{hex}.zst"))
    }

    /// Reports whether `hash` exists in the store.
    pub fn has(&self, hash: H) -> Result<bool> {
        match fs::metadata(self.blob_path(hash)) {
            Ok(_) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(BuildError::Io(e)),
        }
    }

    /// Compresses and atomically stores `data` (mode `0444`), returning its digest.
    pub fn put(&self, data: &[u8]) -> Result<H> {
        let hash = H::digest(data);
        if self.has(hash)? {
            return Ok(hash);
        }
        let compressed = zstd::bulk::compress(data, ZSTD_LEVEL)
            .map_err(|e| BuildError::Cas(format!("zstd compress {hash}: {e}")))?;
        write_atomic(&self.blob_path(hash), &compressed, 0o444)?;
        Ok(hash)
    }

    /// Reads, decompresses, and verifies the blob at `hash`.
    /// Returns `Ok(None)` if the blob does not exist.
    pub fn get(&self, hash: H) -> Result<Option<Vec<u8>>> {
        let path = self.blob_path(hash);
        let compressed = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(BuildError::Io(e)),
        };
        let data = zstd::stream::decode_all(compressed.as_slice())
            .map_err(|e| BuildError::Cas(format!("cas blob {hash}: {e}")))?;
        if H::digest(&data) != hash {
            return Err(BuildError::CasCorrupt {
                digest: hash.hex_string(),
            });
        }
        Ok(Some(data))
    }

    /// Reads, decompresses, and verifies the blob at `hash`, returning an error if missing.
    pub fn get_required(&self, hash: H) -> Result<Vec<u8>> {
        self.get(hash)?
            .ok_or_else(|| BuildError::Cas(format!("missing blob {hash}")))
    }
}

/// Atomically writes `data` to `path` with Unix permissions `mode` via a unique
/// temporary file in the same directory followed by `rename`.
pub fn write_atomic(path: &Path, data: &[u8], mode: u32) -> Result<()> {
    let parent = path
        .parent()
        .ok_or_else(|| BuildError::Cas(format!("path {} has no parent directory", path.display())))?;
    fs::create_dir_all(parent)?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("blob");
    let pid = std::process::id();
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".{file_name}.tmp-{pid}-{seq}"));

    let write_result = (|| -> std::io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        f.write_all(data)?;
        f.set_permissions(fs::Permissions::from_mode(mode))?;
        f.flush()?;
        drop(f);
        fs::rename(&tmp_path, path)?;
        Ok(())
    })();

    if let Err(e) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(BuildError::Io(e));
    }
    Ok(())
}

/// One output file produced by an executed build action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputFile {
    pub path: String,
    pub digest: Hash,
    pub size: i64,
    pub executable: bool,
}

/// Cached result of one build action stored under `ac/<action_key>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ActionRecord {
    #[serde(default)]
    pub outputs: Vec<OutputFile>,
    #[serde(default)]
    pub solvers: Vec<String>,
}

/// Local build cache combining:
/// - `cas/<xx>/<blake2b256>.zst`: zstd-compressed content-addressed blob store
/// - `ac/<action_key>.json`: action cache mapping action keys to [`ActionRecord`]s
/// - `provenance/<action_key>.json`: SLSA v1.1 in-toto provenance statements
#[derive(Debug, Clone)]
pub struct Cas {
    store: BlobStore<Hash>,
    dir: PathBuf,
}

impl Cas {
    /// Opens (creating `ac/` and `provenance/` directories) the local cache at `dir`.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(dir.join("ac"))?;
        fs::create_dir_all(dir.join("provenance"))?;
        let store = BlobStore::open(dir.join("cas"));
        Ok(Self { store, dir })
    }

    /// Root cache directory (e.g. `<workspace>/.hicache`).
    #[inline]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Underlying BLAKE2b-256 zstd blob store (`<dir>/cas`).
    #[inline]
    pub fn blobs(&self) -> &BlobStore<Hash> {
        &self.store
    }

    #[inline]
    pub fn has(&self, hash: Hash) -> Result<bool> {
        self.store.has(hash)
    }

    #[inline]
    pub fn put(&self, data: &[u8]) -> Result<Hash> {
        self.store.put(data)
    }

    #[inline]
    pub fn get(&self, hash: Hash) -> Result<Option<Vec<u8>>> {
        self.store.get(hash)
    }

    #[inline]
    pub fn get_required(&self, hash: Hash) -> Result<Vec<u8>> {
        self.store.get_required(hash)
    }

    pub fn action_path(&self, key: Hash) -> PathBuf {
        self.dir.join("ac").join(format!("{}.json", key.to_hex()))
    }

    pub fn provenance_path(&self, key: Hash) -> PathBuf {
        self.dir
            .join("provenance")
            .join(format!("{}.json", key.to_hex()))
    }

    /// Looks up a cached [`ActionRecord`] by action key.
    pub fn get_action(&self, key: Hash) -> Result<Option<ActionRecord>> {
        let path = self.action_path(key);
        let data = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(BuildError::Io(e)),
        };
        let rec: ActionRecord = serde_json::from_slice(&data)
            .map_err(|e| BuildError::Cas(format!("action cache {key}: {e}")))?;
        Ok(Some(rec))
    }

    /// Atomically writes `rec` to the action cache under `key`.
    pub fn put_action(&self, key: Hash, rec: &ActionRecord) -> Result<()> {
        let data = serde_json::to_vec(rec)?;
        write_atomic(&self.action_path(key), &data, 0o644)
    }

    /// Atomically writes a formatted SLSA v1.1 provenance statement under
    /// `provenance/<key>.json` and returns its path.
    pub fn write_provenance(&self, key: Hash, statement: &Statement) -> Result<PathBuf> {
        let path = self.provenance_path(key);
        let mut data = serde_json::to_vec_pretty(statement)?;
        data.push(b'\n');
        write_atomic(&path, &data, 0o644)?;
        Ok(path)
    }
}
