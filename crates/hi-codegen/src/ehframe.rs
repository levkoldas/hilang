//! `.eh_frame` CIE/FDE record parsing, merging support, and `.eh_frame_hdr`
//! binary-search unwind table construction.

use std::collections::BTreeMap;

use crate::error::CodegenError;

/// One CIE or FDE record inside `.eh_frame`.
#[derive(Debug, Clone, Copy)]
pub struct EhRecord<'a> {
    /// Byte offset of the 4-byte length field from the start of `.eh_frame`.
    pub off: u64,
    /// Record payload bytes immediately following the 4-byte length field.
    pub body: &'a [u8],
    /// True for a CIE (`cie_id == 0`), false for an FDE.
    pub is_cie: bool,
}

/// Parses all CIE and FDE records from `data` up to EOF or a zero-length terminator.
pub fn parse_eh_records(data: &[u8]) -> Result<Vec<EhRecord<'_>>, CodegenError> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        if len == 0 {
            break;
        }
        if len == 0xffff_ffff || off + 4 + len > data.len() || len < 4 {
            return Err(CodegenError::link(format!(
                "malformed .eh_frame record at {off:#x}"
            )));
        }
        let body = &data[off + 4..off + 4 + len];
        let id = u32::from_le_bytes(body[0..4].try_into().unwrap());
        out.push(EhRecord {
            off: off as u64,
            body,
            is_cie: id == 0,
        });
        off += 4 + len;
    }
    Ok(out)
}

/// Returns the byte length of `data` excluding any trailing zero-length terminator
/// so concatenated `.eh_frame` parts never embed mid-section terminators.
pub fn eh_frame_active_len(data: &[u8]) -> Result<usize, CodegenError> {
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        if len == 0 {
            return Ok(off);
        }
        if len == 0xffff_ffff || off + 4 + len > data.len() || len < 4 {
            return Err(CodegenError::link(format!(
                "malformed .eh_frame record at {off:#x}"
            )));
        }
        off += 4 + len;
    }
    Ok(off)
}

/// Counts FDEs across a single `.eh_frame` section slice.
pub fn count_fdes_in_slice(data: &[u8]) -> Result<usize, CodegenError> {
    let recs = parse_eh_records(data)?;
    Ok(recs.iter().filter(|r| !r.is_cie).count())
}

fn read_uleb(mut b: &[u8]) -> (u64, &[u8]) {
    let mut v = 0u64;
    let mut shift = 0u32;
    while let Some((&c, rest)) = b.split_first() {
        b = rest;
        v |= ((c & 0x7f) as u64) << shift;
        if (c & 0x80) == 0 {
            break;
        }
        shift += 7;
    }
    (v, b)
}

/// Extracts the FDE pointer encoding declared by a CIE's `'R'` augmentation
/// (`DW_EH_PE_absptr = 0x00` if absent).
fn fde_encoding(cie: &[u8]) -> Result<u8, CodegenError> {
    if cie.len() < 6 {
        return Err(CodegenError::link("truncated CIE in .eh_frame"));
    }
    let mut b = &cie[5..]; // skip CIE id (4) + version (1)
    let Some(nul) = b.iter().position(|&c| c == 0) else {
        return Err(CodegenError::link("unterminated CIE augmentation"));
    };
    let aug = &b[..nul];
    b = &b[nul + 1..];
    let (_, b) = read_uleb(b); // code alignment factor
    let (_, b) = read_uleb(b); // data alignment factor (SLEB128 has identical stop bit)
    let (_, mut b) = read_uleb(b); // return address register
    if aug.first() != Some(&b'z') {
        return Ok(0x00);
    }
    let (_, rest) = read_uleb(b); // augmentation data length
    b = rest;
    for &c in &aug[1..] {
        match c {
            b'R' => {
                let Some(&enc) = b.first() else {
                    return Err(CodegenError::link("truncated CIE 'R' augmentation"));
                };
                return Ok(enc);
            }
            b'P' => {
                return Err(CodegenError::link(
                    "CIE personality routines are not supported",
                ));
            }
            b'L' => {
                if b.is_empty() {
                    return Err(CodegenError::link("truncated CIE 'L' augmentation"));
                }
                b = &b[1..];
            }
            _ => {}
        }
    }
    Ok(0x00)
}

/// Builds `.eh_frame_hdr` at virtual address `hdr_addr` for the linked `.eh_frame`
/// section (`frame_data` placed at `frame_addr`).
pub fn build_eh_frame_hdr(
    frame_data: &[u8],
    frame_addr: u64,
    hdr_addr: u64,
) -> Result<Vec<u8>, CodegenError> {
    let recs = parse_eh_records(frame_data)?;
    let mut cies: BTreeMap<u64, u8> = BTreeMap::new();
    let mut rows: Vec<(i64, i64)> = Vec::new();

    for r in recs {
        if r.is_cie {
            cies.insert(r.off, fde_encoding(r.body)?);
            continue;
        }
        let cie_ptr = u32::from_le_bytes(r.body[0..4].try_into().unwrap()) as u64;
        let cie_off = (r.off + 4).wrapping_sub(cie_ptr);
        let Some(&enc) = cies.get(&cie_off) else {
            return Err(CodegenError::link(format!(
                "FDE at {:#x} references unknown CIE at {cie_off:#x}",
                r.off
            )));
        };
        let field = (r.off + 8) as usize;
        let mut pc: i64 = match enc & 0x0f {
            0x0b => i32::from_le_bytes(frame_data[field..field + 4].try_into().unwrap()) as i64,
            0x03 => u32::from_le_bytes(frame_data[field..field + 4].try_into().unwrap()) as i64,
            0x00 => u64::from_le_bytes(frame_data[field..field + 8].try_into().unwrap()) as i64,
            _ => {
                return Err(CodegenError::link(format!(
                    "unsupported FDE pointer encoding {enc:#x}"
                )));
            }
        };
        if (enc & 0x70) == 0x10 {
            // DW_EH_PE_pcrel
            pc = pc.wrapping_add((frame_addr + field as u64) as i64);
        }
        rows.push((pc, (frame_addr + r.off) as i64));
    }

    rows.sort_by_key(|&(pc, fde)| (pc, fde));

    let mut out = vec![0u8; 12 + 8 * rows.len()];
    out[0] = 1; // version
    out[1] = 0x1b; // eh_frame_ptr_enc: pcrel | sdata4
    out[2] = 0x03; // fde_count_enc: udata4
    out[3] = 0x3b; // table_enc: datarel | sdata4
    let frame_rel = ((frame_addr as i64).wrapping_sub((hdr_addr + 4) as i64)) as i32;
    out[4..8].copy_from_slice(&frame_rel.to_le_bytes());
    out[8..12].copy_from_slice(&(rows.len() as u32).to_le_bytes());
    for (i, &(pc, fde)) in rows.iter().enumerate() {
        let pc_rel = pc.wrapping_sub(hdr_addr as i64) as i32;
        let fde_rel = fde.wrapping_sub(hdr_addr as i64) as i32;
        let base = 12 + 8 * i;
        out[base..base + 4].copy_from_slice(&pc_rel.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&fde_rel.to_le_bytes());
    }
    Ok(out)
}
