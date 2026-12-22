//! Raw firmware binary (`.bin`) and Intel HEX (`.hex`, record types
//! `00`/`01`/`02`/`04`/`05` with exact two's-complement checksums) image
//! extraction from linked ELF64 executables.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use object::elf;
use object::read::elf::{ElfFile64, ProgramHeader as _};
use object::LittleEndian;

use crate::error::CodegenError;

struct LoadSegment<'a> {
    addr: u64,
    bytes: &'a [u8],
}

/// Extracts sorted `PT_LOAD` segments from a little-endian ELF64 executable
/// into a flat contiguous binary image with zero-filled gaps between segments.
pub fn image_bin(elf_bytes: &[u8]) -> Result<Vec<u8>, CodegenError> {
    let (segments, _) = extract_load_segments(elf_bytes)?;
    let lo = segments.iter().map(|s| s.addr).min().unwrap();
    let hi = segments
        .iter()
        .map(|s| s.addr + s.bytes.len() as u64)
        .max()
        .unwrap();
    let total = usize::try_from(hi - lo)
        .map_err(|_| CodegenError::image("firmware image span exceeds addressable memory"))?;
    let mut out = vec![0u8; total];
    for seg in segments {
        let start = (seg.addr - lo) as usize;
        out[start..start + seg.bytes.len()].copy_from_slice(seg.bytes);
    }
    Ok(out)
}

/// Converts a linked ELF64 executable's sorted `PT_LOAD` segments into Intel HEX
/// records (`04` extended linear address, `00` data, `05` start linear address
/// when the entry fits in 32 bits, and `01` EOF) with exact checksums.
pub fn image_hex(elf_bytes: &[u8]) -> Result<Vec<u8>, CodegenError> {
    let (segments, entry) = extract_load_segments(elf_bytes)?;
    let mut out = String::new();
    let mut current_high: Option<u32> = None;

    for seg in segments {
        for (chunk_idx, chunk) in seg.bytes.chunks(16).enumerate() {
            let addr = seg.addr + (chunk_idx * 16) as u64;
            let high = (addr >> 16) as u32;
            if current_high != Some(high) {
                let rec = [0x02u8, 0x00, 0x00, 0x04, (high >> 8) as u8, high as u8];
                write_hex_record(&mut out, &rec);
                current_high = Some(high);
            }
            let mut rec = Vec::with_capacity(4 + chunk.len());
            rec.push(chunk.len() as u8);
            rec.push((addr >> 8) as u8);
            rec.push(addr as u8);
            rec.push(0x00); // Data record
            rec.extend_from_slice(chunk);
            write_hex_record(&mut out, &rec);
        }
    }

    // Record type 05: Start Linear Address Record (32-bit EIP/entry).
    if entry != 0 && entry <= u32::MAX as u64 {
        let e = (entry as u32).to_be_bytes();
        let rec = [0x04u8, 0x00, 0x00, 0x05, e[0], e[1], e[2], e[3]];
        write_hex_record(&mut out, &rec);
    }

    // Record type 01: End Of File.
    out.push_str(":00000001FF\n");
    Ok(out.into_bytes())
}

/// Decoded Intel HEX image returned by [`parse_intel_hex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedIntelHex {
    /// Sparse map of physical address -> byte.
    pub bytes: BTreeMap<u64, u8>,
    /// Start linear address from record type `05` (if present).
    pub start_linear_address: Option<u32>,
}

impl DecodedIntelHex {
    /// Flattens the decoded bytes into a contiguous slice `[min_addr ..= max_addr]`
    /// with zero-filled gaps (matching [`image_bin`]).
    #[must_use]
    pub fn to_flat_bin(&self) -> Vec<u8> {
        let (Some((&lo, _)), Some((&hi, _))) = (self.bytes.first_key_value(), self.bytes.last_key_value()) else {
            return Vec::new();
        };
        let mut out = vec![0u8; (hi - lo + 1) as usize];
        for (&addr, &b) in &self.bytes {
            out[(addr - lo) as usize] = b;
        }
        out
    }
}

/// Parses and verifies an Intel HEX stream supporting record types
/// `00` (data), `01` (EOF), `02` (extended segment address), `04` (extended
/// linear address), and `05` (start linear address), checking every checksum.
pub fn parse_intel_hex(input: &str) -> Result<DecodedIntelHex, CodegenError> {
    let mut bytes = BTreeMap::new();
    let mut linear_base: u64 = 0;
    let mut seg_base: u64 = 0;
    let mut start_linear_address: Option<u32> = None;
    let mut saw_eof = false;

    for (line_no, raw_line) in input.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(hex_str) = line.strip_prefix(':') else {
            return Err(CodegenError::image(format!(
                "intel hex line {}: missing leading ':'",
                line_no + 1
            )));
        };
        let raw = decode_hex_line(hex_str).map_err(|e| {
            CodegenError::image(format!("intel hex line {}: invalid hex: {e}", line_no + 1))
        })?;
        if raw.len() < 5 {
            return Err(CodegenError::image(format!(
                "intel hex line {}: truncated record",
                line_no + 1
            )));
        }
        let sum = raw.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        if sum != 0 {
            return Err(CodegenError::image(format!(
                "intel hex line {}: bad checksum (sum={sum:#04x})",
                line_no + 1
            )));
        }
        let count = raw[0] as usize;
        if raw.len() != count + 5 {
            return Err(CodegenError::image(format!(
                "intel hex line {}: byte count {count} mismatches record length {}",
                line_no + 1,
                raw.len() - 5
            )));
        }
        let offset = u16::from_be_bytes([raw[1], raw[2]]) as u64;
        let rec_type = raw[3];
        let payload = &raw[4..4 + count];

        match rec_type {
            0x00 => {
                let base = linear_base + seg_base + offset;
                for (i, &b) in payload.iter().enumerate() {
                    bytes.insert(base + i as u64, b);
                }
            }
            0x01 => {
                saw_eof = true;
                break;
            }
            0x02 => {
                if payload.len() != 2 {
                    return Err(CodegenError::image(format!(
                        "intel hex line {}: record 02 must have 2 data bytes",
                        line_no + 1
                    )));
                }
                seg_base = (u16::from_be_bytes([payload[0], payload[1]]) as u64) << 4;
                linear_base = 0;
            }
            0x04 => {
                if payload.len() != 2 {
                    return Err(CodegenError::image(format!(
                        "intel hex line {}: record 04 must have 2 data bytes",
                        line_no + 1
                    )));
                }
                linear_base = (u16::from_be_bytes([payload[0], payload[1]]) as u64) << 16;
                seg_base = 0;
            }
            0x05 => {
                if payload.len() != 4 {
                    return Err(CodegenError::image(format!(
                        "intel hex line {}: record 05 must have 4 data bytes",
                        line_no + 1
                    )));
                }
                start_linear_address = Some(u32::from_be_bytes([
                    payload[0], payload[1], payload[2], payload[3],
                ]));
            }
            other => {
                return Err(CodegenError::image(format!(
                    "intel hex line {}: unsupported record type {other:#04x}",
                    line_no + 1
                )));
            }
        }
    }

    if !saw_eof {
        return Err(CodegenError::image("intel hex: missing EOF record (01)"));
    }

    Ok(DecodedIntelHex {
        bytes,
        start_linear_address,
    })
}

fn write_hex_record(out: &mut String, record: &[u8]) {
    out.push(':');
    for &b in record {
        let _ = write!(out, "{b:02X}");
    }
    let checksum = intel_hex_checksum(record);
    let _ = writeln!(out, "{checksum:02X}");
}

/// Computes the two's-complement Intel HEX checksum of `record`.
#[must_use]
pub fn intel_hex_checksum(record: &[u8]) -> u8 {
    let sum = record.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    sum.wrapping_neg()
}

fn decode_hex_line(s: &str) -> Result<Vec<u8>, &'static str> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) {
        return Err("odd number of hex digits");
    }
    let nibble = |c: u8| -> Result<u8, &'static str> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err("non-hex character"),
        }
    };
    let mut out = Vec::with_capacity(b.len() / 2);
    for &[hi, lo] in b.as_chunks::<2>().0 {
        out.push((nibble(hi)? << 4) | nibble(lo)?);
    }
    Ok(out)
}

fn extract_load_segments(elf_bytes: &[u8]) -> Result<(Vec<LoadSegment<'_>>, u64), CodegenError> {
    let elf = ElfFile64::<LittleEndian>::parse(elf_bytes)
        .map_err(|e| CodegenError::image(format!("input is not a little-endian ELF64: {e}")))?;
    let hdr = elf.elf_header();
    let e_type = hdr.e_type.get(LittleEndian);
    if e_type != elf::ET_EXEC && e_type != elf::ET_DYN {
        return Err(CodegenError::image(format!(
            "image requires an executable ELF (e_type={e_type})"
        )));
    }
    let entry = hdr.e_entry.get(LittleEndian);
    let mut loads = Vec::new();
    for ph in elf.elf_program_headers() {
        if ph.p_type(LittleEndian) != elf::PT_LOAD {
            continue;
        }
        let off = ph.p_offset(LittleEndian) as usize;
        let filesz = ph.p_filesz(LittleEndian) as usize;
        if filesz == 0 {
            continue;
        }
        if off.checked_add(filesz).is_none_or(|end| end > elf_bytes.len()) {
            return Err(CodegenError::image(
                "ELF PT_LOAD segment exceeds file size",
            ));
        }
        let paddr = ph.p_paddr(LittleEndian);
        let addr = if paddr != 0 {
            paddr
        } else {
            ph.p_vaddr(LittleEndian)
        };
        loads.push(LoadSegment {
            addr,
            bytes: &elf_bytes[off..off + filesz],
        });
    }
    if loads.is_empty() {
        return Err(CodegenError::image("ELF image has no PT_LOAD segments"));
    }
    loads.sort_by_key(|s| s.addr);
    Ok((loads, entry))
}
