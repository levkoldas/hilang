//! Independent extraction of HILANG manifests from ELF64/ELF32 and Wasm32/Wasm64
//! artifacts using `object` and `wasmparser`.

use hi_hash::Hash;
use object::read::elf::ElfFile;
use object::{Endian, File, Object, ObjectSection};
use wasmparser::{Chunk, Parser, Payload};

use crate::error::ManifestError;

/// ELF section carrying the embedded canonical CBOR manifest.
pub const ELF_MANIFEST_SECTION: &str = ".note.hilang.manifest";
/// ELF note name for the manifest note.
pub const ELF_NOTE_NAME: &str = "hilang";
/// ELF note type for the manifest note.
pub const ELF_NOTE_TYPE: u32 = 1;

/// ELF section carrying the GNU build-id note.
pub const ELF_BUILD_ID_SECTION: &str = ".note.gnu.build-id";
/// ELF note name for GNU build-id.
pub const ELF_BUILD_ID_NAME: &str = "GNU";
/// ELF note type (`NT_GNU_BUILD_ID`) for GNU build-id.
pub const ELF_BUILD_ID_TYPE: u32 = 3;

/// Wasm custom section carrying the embedded canonical CBOR manifest.
pub const WASM_MANIFEST_SECTION: &str = "hilang.manifest";

const ELF_MAGIC: &[u8; 4] = b"\x7fELF";
const WASM_MAGIC: &[u8; 4] = b"\x00asm";

/// Container format of an emitted HILANG binary artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactFormat {
    Elf,
    Wasm,
}

/// Raw manifest payload and optional ELF GNU build-id extracted from an artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedManifest {
    pub format: ArtifactFormat,
    /// Canonical CBOR bytes of the embedded manifest.
    pub raw: Vec<u8>,
    /// GNU build-id descriptor bytes when present in an ELF artifact.
    pub build_id: Option<Vec<u8>>,
}

/// Detects whether `artifact` is an ELF binary or a Wasm module.
#[must_use]
pub fn detect_format(artifact: &[u8]) -> Option<ArtifactFormat> {
    if artifact.starts_with(ELF_MAGIC) {
        Some(ArtifactFormat::Elf)
    } else if artifact.starts_with(WASM_MAGIC) {
        Some(ArtifactFormat::Wasm)
    } else {
        None
    }
}

/// Extracts the embedded manifest from an ELF or Wasm artifact WITHOUT failing
/// on a `.note.gnu.build-id` digest mismatch (note framing, name, and type are
/// still strictly checked).
///
/// Use [`extract_manifest`] to enforce build-id verification during extraction,
/// or call [`verify_build_id`] separately.
pub fn extract_manifest_unchecked(artifact: &[u8]) -> Result<ExtractedManifest, ManifestError> {
    match detect_format(artifact) {
        Some(ArtifactFormat::Elf) => extract_elf(artifact),
        Some(ArtifactFormat::Wasm) => {
            let raw = extract_wasm(artifact)?;
            Ok(ExtractedManifest {
                format: ArtifactFormat::Wasm,
                raw,
                build_id: None,
            })
        }
        None => Err(ManifestError::UnsupportedFormat),
    }
}

/// Extracts the embedded manifest from an ELF or Wasm artifact and verifies
/// `.note.gnu.build-id == Hash::bytes(raw)` whenever a build-id note is present.
pub fn extract_manifest(artifact: &[u8]) -> Result<ExtractedManifest, ManifestError> {
    let extracted = extract_manifest_unchecked(artifact)?;
    verify_build_id(&extracted)?;
    Ok(extracted)
}

/// Verifies that an extracted ELF GNU build-id matches `Hash::bytes(&extracted.raw)`.
/// Succeeds if no build-id is present.
pub fn verify_build_id(extracted: &ExtractedManifest) -> Result<(), ManifestError> {
    if let Some(build_id) = &extracted.build_id {
        let expected = Hash::bytes(&extracted.raw);
        if build_id.as_slice() != expected.as_bytes() {
            return Err(ManifestError::BuildIdMismatch {
                expected,
                actual_hex: hex::encode(build_id),
            });
        }
    }
    Ok(())
}

/// Encodes a single 4-byte-aligned ELF note (`Elf32_Nhdr` / `Elf64_Nhdr` share
/// identical 12-byte little-endian header layout on standard ELF platforms).
#[must_use]
pub fn encode_elf_note_le(name: &str, note_type: u32, desc: &[u8]) -> Vec<u8> {
    let namesz = name.len() + 1; // include NUL terminator
    let name_padded = (namesz + 3) & !3;
    let desc_padded = (desc.len() + 3) & !3;
    let mut out = Vec::with_capacity(12 + name_padded + desc_padded);
    out.extend_from_slice(&(namesz as u32).to_le_bytes());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&note_type.to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.resize(12 + name_padded, 0);
    out.extend_from_slice(desc);
    out.resize(12 + name_padded + desc_padded, 0);
    out
}

fn extract_elf(artifact: &[u8]) -> Result<ExtractedManifest, ManifestError> {
    let file = File::parse(artifact).map_err(|e| ManifestError::InvalidElf(e.to_string()))?;
    match file {
        File::Elf64(elf) => extract_elf_typed(&elf),
        File::Elf32(elf) => extract_elf_typed(&elf),
        _ => Err(ManifestError::UnsupportedFormat),
    }
}

fn extract_elf_typed<'data, Elf>(
    elf: &ElfFile<'data, Elf>,
) -> Result<ExtractedManifest, ManifestError>
where
    Elf: object::read::elf::FileHeader,
{
    let endian = elf.endian();
    let manifest_sec =
        elf.section_by_name(ELF_MANIFEST_SECTION)
            .ok_or_else(|| ManifestError::MissingSection {
                section: ELF_MANIFEST_SECTION.to_owned(),
            })?;
    let manifest_data = manifest_sec
        .data()
        .map_err(|e| ManifestError::InvalidElf(format!("{ELF_MANIFEST_SECTION}: {e}")))?;
    let (name, typ, desc) = parse_elf_note(manifest_data, endian)?;
    if name != ELF_NOTE_NAME || typ != ELF_NOTE_TYPE {
        return Err(ManifestError::InvalidElf(format!(
            "{ELF_MANIFEST_SECTION} holds note {name:?} type {typ}, expected {ELF_NOTE_NAME:?} type {ELF_NOTE_TYPE}"
        )));
    }
    let raw = desc.to_vec();

    let build_id = if let Some(bid_sec) = elf.section_by_name(ELF_BUILD_ID_SECTION) {
        let bid_data = bid_sec
            .data()
            .map_err(|e| ManifestError::InvalidElf(format!("{ELF_BUILD_ID_SECTION}: {e}")))?;
        let (bname, btyp, bdesc) = parse_elf_note(bid_data, endian)?;
        if bname != ELF_BUILD_ID_NAME || btyp != ELF_BUILD_ID_TYPE {
            return Err(ManifestError::InvalidElf(format!(
                "{ELF_BUILD_ID_SECTION} holds note {bname:?} type {btyp}, expected {ELF_BUILD_ID_NAME:?} type {ELF_BUILD_ID_TYPE}"
            )));
        }
        Some(bdesc.to_vec())
    } else {
        None
    };

    Ok(ExtractedManifest {
        format: ArtifactFormat::Elf,
        raw,
        build_id,
    })
}

/// Decodes a single ELF note from `data` with the ELF file's byte order.
fn parse_elf_note<E: Endian>(data: &[u8], endian: E) -> Result<(&str, u32, &[u8]), ManifestError> {
    if data.len() < 12 {
        return Err(ManifestError::InvalidElf("truncated ELF note".into()));
    }
    let namesz = endian.read_u32([data[0], data[1], data[2], data[3]]) as usize;
    let descsz = endian.read_u32([data[4], data[5], data[6], data[7]]) as usize;
    let note_type = endian.read_u32([data[8], data[9], data[10], data[11]]);

    if namesz == 0 {
        return Err(ManifestError::InvalidElf("ELF note has empty name".into()));
    }
    let name_padded = namesz
        .checked_add(3)
        .map(|n| n & !3)
        .ok_or_else(|| ManifestError::InvalidElf("ELF note namesz overflow".into()))?;
    let desc_at = 12usize
        .checked_add(name_padded)
        .ok_or_else(|| ManifestError::InvalidElf("ELF note offset overflow".into()))?;
    let desc_end = desc_at
        .checked_add(descsz)
        .ok_or_else(|| ManifestError::InvalidElf("ELF note descsz overflow".into()))?;
    if desc_end > data.len() {
        return Err(ManifestError::InvalidElf(
            "ELF note overruns its section".into(),
        ));
    }

    let name_bytes = &data[12..12 + namesz];
    if name_bytes[namesz - 1] != 0 {
        return Err(ManifestError::InvalidElf(
            "ELF note name is not NUL-terminated".into(),
        ));
    }
    let name = std::str::from_utf8(&name_bytes[..namesz - 1])
        .map_err(|_| ManifestError::InvalidElf("ELF note name is not valid UTF-8".into()))?;
    Ok((name, note_type, &data[desc_at..desc_end]))
}

fn extract_wasm(module: &[u8]) -> Result<Vec<u8>, ManifestError> {
    let mut found: Option<Vec<u8>> = None;
    for payload in Parser::new(0).parse_all(module) {
        let payload = payload.map_err(|e| ManifestError::InvalidWasm(e.to_string()))?;
        if let Payload::CustomSection(reader) = payload
            && reader.name() == WASM_MANIFEST_SECTION
            && found.is_none()
        {
            found = Some(reader.data().to_vec());
        }
    }
    found.ok_or_else(|| ManifestError::MissingSection {
        section: WASM_MANIFEST_SECTION.to_owned(),
    })
}

/// Returns a copy of a Wasm32/Wasm64 binary with the `"hilang.manifest"` custom
/// section removed, preserving all other sections byte-for-byte so its content
/// hash matches the pre-manifest certified Wasm binary.
pub fn strip_wasm_manifest(module: &[u8]) -> Result<Vec<u8>, ManifestError> {
    if module.len() < 8 || !module.starts_with(WASM_MAGIC) {
        return Err(ManifestError::InvalidWasm(
            "not a valid Wasm binary header".into(),
        ));
    }
    let mut parser = Parser::new(0);
    let mut rest = module;
    let mut out = Vec::with_capacity(module.len());

    loop {
        match parser
            .parse(rest, true)
            .map_err(|e| ManifestError::InvalidWasm(e.to_string()))?
        {
            Chunk::NeedMoreData(_) => {
                return Err(ManifestError::InvalidWasm("truncated Wasm binary".into()));
            }
            Chunk::Parsed { consumed, payload } => {
                let skip = matches!(
                    &payload,
                    Payload::CustomSection(reader) if reader.name() == WASM_MANIFEST_SECTION
                );
                if !skip {
                    out.extend_from_slice(&rest[..consumed]);
                }
                rest = &rest[consumed..];
                if matches!(payload, Payload::End(_)) {
                    break;
                }
            }
        }
    }

    if !rest.is_empty() {
        return Err(ManifestError::InvalidWasm(format!(
            "trailing {} bytes after Wasm module end",
            rest.len()
        )));
    }
    Ok(out)
}
