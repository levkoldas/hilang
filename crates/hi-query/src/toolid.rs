//! Deterministic binary identity (`tool_id`) and per-build persistent cache (`tool_store`).
//!
//! Derives a deterministic identity for the running executable from its ELF
//! `.note.gnu.build-id` note (falling back to `PT_NOTE` segments for stripped
//! binaries, or the executable's BLAKE2b-256 digest when no GNU build ID is present).

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use hi_hash::Hash;
use parking_lot::Mutex;

use crate::store::Store;

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS32: u8 = 1;
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ELFDATA2MSB: u8 = 2;
const PT_NOTE: u32 = 4;
const SHT_NOTE: u32 = 7;
const NT_GNU_BUILD_ID: u32 = 3;
const SHN_XINDEX: u16 = 0xffff;
const MAX_ELF_TABLE_BYTES: u64 = 16 * 1024 * 1024;

static TOOL_ID: OnceLock<Hash> = OnceLock::new();
static TOOL_STORE: Mutex<Option<Arc<Store>>> = Mutex::new(None);

/// Returns the deterministic identity hash for the currently running executable,
/// failing explicitly if the executable cannot be located or read.
///
/// Computed once per process from the executable's ELF `.note.gnu.build-id`
/// note, or its streamed BLAKE2b-256 content digest if no GNU build ID is present.
pub fn try_tool_id() -> io::Result<Hash> {
    if let Some(&id) = TOOL_ID.get() {
        return Ok(id);
    }
    let path = std::env::current_exe()?;
    let id = tool_id_from_executable(&path)?;
    let _ = TOOL_ID.set(id);
    Ok(*TOOL_ID.get().unwrap_or(&id))
}

/// Returns a deterministic identity hash for the currently running executable.
///
/// Delegates to [`try_tool_id`]; if the executable cannot be read, falls back
/// to a package-version digest (never used for persistent disk caching by
/// [`tool_store`]).
#[must_use]
pub fn tool_id() -> Hash {
    try_tool_id().unwrap_or_else(|_| {
        Hash::from_cbor(|enc| {
            enc.array(2);
            enc.text("fallback-pkg");
            enc.text(concat!(
                env!("CARGO_PKG_NAME"),
                "@",
                env!("CARGO_PKG_VERSION")
            ));
        })
    })
}

/// Computes the deterministic tool identity hash for the executable at `path`.
///
/// Extracts `.note.gnu.build-id` when present; otherwise streams the executable
/// through a buffered BLAKE2b-256 hasher without loading the entire binary into RAM.
pub fn tool_id_from_executable(path: &Path) -> io::Result<Hash> {
    let mut file = File::open(path)?;
    if let Some(build_id) = extract_elf_gnu_build_id(&mut file) {
        return Ok(hash_gnu_build_id(&build_id));
    }
    file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::new(file);
    let mut state = blake2b_simd::Params::new().hash_length(32).to_state();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        state.update(&buf[..n]);
    }
    let digest_bytes = state.finalize();
    let mut raw = [0u8; 32];
    raw.copy_from_slice(digest_bytes.as_bytes());
    Ok(hash_executable_digest(Hash(raw)))
}

/// Computes the deterministic tool identity hash directly from raw binary bytes.
#[must_use]
pub fn tool_id_from_bytes(bytes: &[u8]) -> Hash {
    if let Some(build_id) = parse_elf_gnu_build_id(bytes) {
        hash_gnu_build_id(&build_id)
    } else {
        hash_executable_bytes(bytes)
    }
}

/// Opens (and caches per process) the per-build persistent store at
/// `$XDG_CACHE_HOME/hilang/<tool_id>` or `$HOME/.cache/hilang/<tool_id>`.
///
/// If [`try_tool_id`] fails, falls back cleanly to an isolated in-memory
/// [`Store::new_memory`] rather than poisoning `$XDG_CACHE_HOME` under a
/// constant fallback digest.
pub fn tool_store() -> io::Result<Arc<Store>> {
    let mut slot = TOOL_STORE.lock();
    if let Some(store) = slot.as_ref() {
        return Ok(Arc::clone(store));
    }

    let xdg = std::env::var_os("XDG_CACHE_HOME");
    let home = std::env::var_os("HOME");
    let store = tool_store_with_id(try_tool_id(), xdg.as_deref(), home.as_deref())?;
    *slot = Some(Arc::clone(&store));
    Ok(store)
}

pub(crate) fn tool_store_with_id(
    id: io::Result<Hash>,
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> io::Result<Arc<Store>> {
    let Ok(id) = id else {
        return Ok(Arc::new(Store::new_memory()));
    };
    let dir = tool_cache_dir_with(xdg_cache_home, home, id)?;
    Ok(Arc::new(Store::open(dir)?))
}

/// Resolves the per-build cache directory `<cache_root>/hilang/<tool_id>` from
/// explicit `XDG_CACHE_HOME` and `HOME` values.
pub fn tool_cache_dir_with(
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
    id: Hash,
) -> io::Result<PathBuf> {
    let base = match xdg_cache_home {
        Some(v) if !v.is_empty() => PathBuf::from(v),
        _ => match home {
            Some(h) if !h.is_empty() => PathBuf::from(h).join(".cache"),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "tool_store: neither XDG_CACHE_HOME nor HOME is set",
                ));
            }
        },
    };
    Ok(base.join("hilang").join(id.to_hex()))
}

/// Computes a build-scoped ref key for `label` and `parts` using [`tool_id()`].
#[must_use]
pub fn tool_key(label: &str, parts: &[&[u8]]) -> Hash {
    let id = tool_id();
    Hash::from_cbor(|enc| {
        enc.array(2 + parts.len());
        enc.text(label);
        enc.hash(&id);
        for part in parts {
            enc.bytes(part);
        }
    })
}

/// Extracts the raw GNU build ID descriptor bytes from an ELF binary slice, if present.
///
/// Inspects `.note.gnu.build-id` section headers first, then falls back to `PT_NOTE`
/// program headers so stripped binaries without section tables are also handled.
#[must_use]
pub fn parse_elf_gnu_build_id(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut cursor = Cursor::new(bytes);
    extract_elf_gnu_build_id(&mut cursor)
}

#[inline]
fn hash_gnu_build_id(build_id: &[u8]) -> Hash {
    Hash::from_cbor(|enc| {
        enc.array(2);
        enc.text("gnu-build-id");
        enc.bytes(build_id);
    })
}

#[inline]
fn hash_executable_digest(digest: Hash) -> Hash {
    Hash::from_cbor(|enc| {
        enc.array(2);
        enc.text("executable");
        enc.hash(&digest);
    })
}

#[inline]
fn hash_executable_bytes(bytes: &[u8]) -> Hash {
    hash_executable_digest(Hash::bytes(bytes))
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    #[inline]
    fn u16(self, b: &[u8]) -> u16 {
        let arr = [b[0], b[1]];
        match self {
            Self::Little => u16::from_le_bytes(arr),
            Self::Big => u16::from_be_bytes(arr),
        }
    }

    #[inline]
    fn u32(self, b: &[u8]) -> u32 {
        let arr = [b[0], b[1], b[2], b[3]];
        match self {
            Self::Little => u32::from_le_bytes(arr),
            Self::Big => u32::from_be_bytes(arr),
        }
    }

    #[inline]
    fn u64(self, b: &[u8]) -> u64 {
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        match self {
            Self::Little => u64::from_le_bytes(arr),
            Self::Big => u64::from_be_bytes(arr),
        }
    }
}

fn read_at<R: Read + Seek>(r: &mut R, offset: u64, len: usize) -> Option<Vec<u8>> {
    if len as u64 > MAX_ELF_TABLE_BYTES {
        return None;
    }
    r.seek(SeekFrom::Start(offset)).ok()?;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn extract_elf_gnu_build_id<R: Read + Seek>(r: &mut R) -> Option<Vec<u8>> {
    let mut ehdr = [0u8; 64];
    r.seek(SeekFrom::Start(0)).ok()?;
    r.read_exact(&mut ehdr[..52]).ok()?;

    if ehdr[0..4] != ELF_MAGIC {
        return None;
    }

    let is_64 = match ehdr[4] {
        ELFCLASS32 => false,
        ELFCLASS64 => {
            r.read_exact(&mut ehdr[52..64]).ok()?;
            true
        }
        _ => return None,
    };

    let endian = match ehdr[5] {
        ELFDATA2LSB => Endian::Little,
        ELFDATA2MSB => Endian::Big,
        _ => return None,
    };

    let (phoff, phentsize, phnum, shoff, shentsize, shnum_raw, shstrndx_raw) = if is_64 {
        (
            endian.u64(&ehdr[32..40]),
            usize::from(endian.u16(&ehdr[54..56])),
            usize::from(endian.u16(&ehdr[56..58])),
            endian.u64(&ehdr[40..48]),
            usize::from(endian.u16(&ehdr[58..60])),
            usize::from(endian.u16(&ehdr[60..62])),
            endian.u16(&ehdr[62..64]),
        )
    } else {
        (
            u64::from(endian.u32(&ehdr[28..32])),
            usize::from(endian.u16(&ehdr[42..44])),
            usize::from(endian.u16(&ehdr[44..46])),
            u64::from(endian.u32(&ehdr[32..36])),
            usize::from(endian.u16(&ehdr[46..48])),
            usize::from(endian.u16(&ehdr[48..50])),
            endian.u16(&ehdr[50..52]),
        )
    };

    // 1. Prefer `.note.gnu.build-id` section header lookup.
    if shoff != 0
        && shentsize >= if is_64 { 64 } else { 40 }
        && let Some(id) = find_build_id_in_sections(
            r,
            is_64,
            endian,
            shoff,
            shentsize,
            shnum_raw,
            shstrndx_raw,
        )
    {
        return Some(id);
    }

    // 2. Fallback to `PT_NOTE` program headers (works on stripped binaries).
    if phoff != 0 && phnum != 0 && phentsize >= if is_64 { 56 } else { 32 } {
        let table_size = phnum.checked_mul(phentsize)?;
        let ph_table = read_at(r, phoff, table_size)?;
        for entry in ph_table.chunks_exact(phentsize) {
            let p_type = endian.u32(&entry[0..4]);
            if p_type != PT_NOTE {
                continue;
            }
            let (p_offset, p_filesz) = if is_64 {
                (endian.u64(&entry[8..16]), endian.u64(&entry[32..40]))
            } else {
                (
                    u64::from(endian.u32(&entry[4..8])),
                    u64::from(endian.u32(&entry[16..20])),
                )
            };
            let len = usize::try_from(p_filesz).ok()?;
            if let Some(note_bytes) = read_at(r, p_offset, len)
                && let Some(id) = parse_gnu_build_id_note(&note_bytes, endian)
            {
                return Some(id);
            }
        }
    }

    None
}

fn find_build_id_in_sections<R: Read + Seek>(
    r: &mut R,
    is_64: bool,
    endian: Endian,
    shoff: u64,
    shentsize: usize,
    shnum_raw: usize,
    shstrndx_raw: u16,
) -> Option<Vec<u8>> {
    // Handle ELF extended numbering (shnum == 0 or shstrndx == SHN_XINDEX).
    let (shnum, shstrndx) = if shnum_raw == 0 || shstrndx_raw == SHN_XINDEX {
        let sh0 = read_at(r, shoff, shentsize)?;
        let shnum = if shnum_raw == 0 {
            let s = if is_64 {
                endian.u64(&sh0[32..40])
            } else {
                u64::from(endian.u32(&sh0[20..24]))
            };
            usize::try_from(s).ok()?
        } else {
            shnum_raw
        };
        let shstrndx = if shstrndx_raw == SHN_XINDEX {
            let link = if is_64 {
                endian.u32(&sh0[40..44])
            } else {
                endian.u32(&sh0[24..28])
            };
            usize::try_from(link).ok()?
        } else {
            usize::from(shstrndx_raw)
        };
        (shnum, shstrndx)
    } else {
        (shnum_raw, usize::from(shstrndx_raw))
    };

    if shnum == 0 || shstrndx >= shnum {
        return None;
    }

    let table_size = shnum.checked_mul(shentsize)?;
    let sh_table = read_at(r, shoff, table_size)?;

    let str_hdr = &sh_table[shstrndx * shentsize..(shstrndx + 1) * shentsize];
    let (str_off, str_size) = section_off_size(str_hdr, is_64, endian);
    let shstrtab = read_at(r, str_off, usize::try_from(str_size).ok()?)?;

    for entry in sh_table.chunks_exact(shentsize) {
        let sh_name = usize::try_from(endian.u32(&entry[0..4])).ok()?;
        let sh_type = endian.u32(&entry[4..8]);
        if sh_type != SHT_NOTE {
            continue;
        }
        let name = read_cstr(&shstrtab, sh_name)?;
        if name == b".note.gnu.build-id" {
            let (off, size) = section_off_size(entry, is_64, endian);
            let note_bytes = read_at(r, off, usize::try_from(size).ok()?)?;
            if let Some(id) = parse_gnu_build_id_note(&note_bytes, endian) {
                return Some(id);
            }
        }
    }

    None
}

#[inline]
fn section_off_size(entry: &[u8], is_64: bool, endian: Endian) -> (u64, u64) {
    if is_64 {
        (endian.u64(&entry[24..32]), endian.u64(&entry[32..40]))
    } else {
        (
            u64::from(endian.u32(&entry[16..20])),
            u64::from(endian.u32(&entry[20..24])),
        )
    }
}

#[inline]
fn read_cstr(table: &[u8], offset: usize) -> Option<&[u8]> {
    let tail = table.get(offset..)?;
    let end = tail.iter().position(|&b| b == 0)?;
    Some(&tail[..end])
}

#[inline]
fn align4(n: usize) -> Option<usize> {
    n.checked_add(3).map(|v| v & !3)
}

/// Scans an ELF note buffer (`Nhdr` sequence) for a `GNU` / `NT_GNU_BUILD_ID` record.
fn parse_gnu_build_id_note(data: &[u8], endian: Endian) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    while pos + 12 <= data.len() {
        let namesz = usize::try_from(endian.u32(&data[pos..pos + 4])).ok()?;
        let descsz = usize::try_from(endian.u32(&data[pos + 4..pos + 8])).ok()?;
        let n_type = endian.u32(&data[pos + 8..pos + 12]);
        let name_start = pos + 12;
        let name_end = name_start.checked_add(namesz)?;
        let desc_start = name_start.checked_add(align4(namesz)?)?;
        let desc_end = desc_start.checked_add(descsz)?;
        if desc_end > data.len() {
            return None;
        }

        let name = &data[name_start..name_end];
        let desc = &data[desc_start..desc_end];
        if n_type == NT_GNU_BUILD_ID && (name == b"GNU\0" || name == b"GNU") && !desc.is_empty() {
            return Some(desc.to_vec());
        }

        pos = desc_start.checked_add(align4(descsz)?)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_store_falls_back_to_in_memory_when_tool_id_fails() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let err = Err(io::Error::new(io::ErrorKind::NotFound, "no exe"));
        let store = tool_store_with_id(err, Some(tmp.path().as_os_str()), None)
            .expect("in-memory fallback should succeed");
        assert!(store.dir().is_none(), "must fall back to in-memory store");
        let h = store.put(b"ephemeral").expect("put");
        assert_eq!(store.get(h).as_deref(), Some(b"ephemeral".as_slice()));
        // Must not create a poisoned cache directory on disk.
        assert!(!tmp.path().join("hilang").exists());
    }
}
