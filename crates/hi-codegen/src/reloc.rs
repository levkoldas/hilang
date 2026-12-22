//! ELF64 relocation classification, GOT/TLS relaxation, and in-place patching
//! for x86-64, AArch64, and RISC-V 64.

use object::elf;

use crate::error::CodegenError;
use crate::targets::{EM_AARCH64, EM_RISCV, EM_X86_64};

/// RISC-V relocation constants not exposed in all ELF headers.
pub const R_RISCV_SET_ULEB128: u32 = 60;
pub const R_RISCV_SUB_ULEB128: u32 = 61;

/// AArch64 TLS local-exec LDST8..LDST64 and local-dynamic end constants.
const A64_TLSLE_LDST8_TPREL_LO12: u32 = 552;
const A64_TLSLD_LDST64_DTPREL_LO12_NC: u32 = 538;

/// Classification used by the linker's planning pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocClass {
    /// Value written in place (PC-relative, local-exec TLS offset, assembler diff).
    Plain,
    /// Absolute address that pins the image load address when in an allocated section.
    Absolute,
    /// GOT-indirect symbol address reference (candidate for relaxation).
    Got,
    /// GOT-indirect TLS thread-pointer offset reference (initial-exec).
    GotTp,
    /// General-/local-dynamic TLS or TLSDESC (rejected in static linking).
    DynamicTls,
}

/// Classifies ELF relocation type `r_type` on `machine`.
#[must_use]
pub fn classify_reloc(machine: u16, r_type: u32) -> RelocClass {
    let rt = elf::RelocationType(r_type);
    match machine {
        EM_X86_64 => match rt {
            elf::R_X86_64_64
            | elf::R_X86_64_32
            | elf::R_X86_64_32S
            | elf::R_X86_64_16
            | elf::R_X86_64_8 => RelocClass::Absolute,
            elf::R_X86_64_GOTPCREL
            | elf::R_X86_64_GOTPCRELX
            | elf::R_X86_64_REX_GOTPCRELX => RelocClass::Got,
            elf::R_X86_64_GOTTPOFF => RelocClass::GotTp,
            elf::R_X86_64_TLSGD
            | elf::R_X86_64_TLSLD
            | elf::R_X86_64_GOTPC32_TLSDESC
            | elf::R_X86_64_TLSDESC_CALL => RelocClass::DynamicTls,
            _ => RelocClass::Plain,
        },
        EM_AARCH64 => match r_type {
            x if x == elf::R_AARCH64_ABS64.0
                || x == elf::R_AARCH64_ABS32.0
                || x == elf::R_AARCH64_ABS16.0
                || (elf::R_AARCH64_MOVW_UABS_G0.0..=elf::R_AARCH64_MOVW_UABS_G3.0).contains(&x) =>
            {
                RelocClass::Absolute
            }
            x if x == elf::R_AARCH64_ADR_GOT_PAGE.0
                || x == elf::R_AARCH64_LD64_GOT_LO12_NC.0 =>
            {
                RelocClass::Got
            }
            x if x == elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21.0
                || x == elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC.0 =>
            {
                RelocClass::GotTp
            }
            x if (elf::R_AARCH64_TLSGD_ADR_PREL21.0..=A64_TLSLD_LDST64_DTPREL_LO12_NC)
                .contains(&x)
                || (elf::R_AARCH64_TLSDESC_LD_PREL19.0..=elf::R_AARCH64_TLSDESC_CALL.0)
                    .contains(&x)
                || x == elf::R_AARCH64_TLSLD_LDST128_DTPREL_LO12.0
                || x == elf::R_AARCH64_TLSLD_LDST128_DTPREL_LO12_NC.0 =>
            {
                RelocClass::DynamicTls
            }
            _ => RelocClass::Plain,
        },
        EM_RISCV => match rt {
            elf::R_RISCV_32
            | elf::R_RISCV_64
            | elf::R_RISCV_HI20
            | elf::R_RISCV_LO12_I
            | elf::R_RISCV_LO12_S => RelocClass::Absolute,
            elf::R_RISCV_GOT_HI20 => RelocClass::Got,
            elf::R_RISCV_TLS_GOT_HI20 => RelocClass::GotTp,
            elf::R_RISCV_TLS_GD_HI20 => RelocClass::DynamicTls,
            _ => RelocClass::Plain,
        },
        _ => RelocClass::Plain,
    }
}

/// Reports whether a GOT relocation at `off` in `data` can be relaxed to direct addressing.
#[must_use]
pub fn can_relax_got(machine: u16, r_type: u32, data: &[u8], off: u64) -> bool {
    match machine {
        EM_X86_64 => {
            if r_type == elf::R_X86_64_GOTPCREL.0 || off < 2 {
                return false;
            }
            let off = off as usize;
            if off > data.len() {
                return false;
            }
            let op = data[off - 2];
            let modrm = data[off - 1];
            op == 0x8b || (op == 0xff && (modrm == 0x15 || modrm == 0x25))
        }
        EM_AARCH64 | EM_RISCV => true,
        _ => false,
    }
}

/// Reports whether a TLS initial-exec access at `off` can be relaxed to local-exec.
#[must_use]
pub fn can_relax_ie(machine: u16, r_type: u32, data: &[u8], off: u64) -> bool {
    match machine {
        EM_X86_64 => {
            if off < 3 {
                return false;
            }
            let off = off as usize;
            if off > data.len() {
                return false;
            }
            let rex = data[off - 3];
            let op = data[off - 2];
            (rex == 0x48 || rex == 0x4c) && (op == 0x8b || op == 0x03)
        }
        EM_AARCH64 => true,
        EM_RISCV => {
            if r_type != elf::R_RISCV_TLS_GOT_HI20.0 {
                return false;
            }
            let off = off as usize;
            if off + 4 > data.len() {
                return false;
            }
            let w = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            (w & 0x7f) == 0x17 // auipc
        }
        _ => false,
    }
}

/// Relocation types for 64-bit absolute, 32-bit absolute, and 32-bit PC-relative data fields.
#[must_use]
pub const fn reloc_abs64(machine: u16) -> u32 {
    match machine {
        EM_AARCH64 => elf::R_AARCH64_ABS64.0,
        EM_RISCV => elf::R_RISCV_64.0,
        _ => elf::R_X86_64_64.0,
    }
}

#[must_use]
pub const fn reloc_abs32(machine: u16) -> u32 {
    match machine {
        EM_AARCH64 => elf::R_AARCH64_ABS32.0,
        EM_RISCV => elf::R_RISCV_32.0,
        _ => elf::R_X86_64_32.0,
    }
}

#[must_use]
pub const fn reloc_pc32(machine: u16) -> u32 {
    match machine {
        EM_AARCH64 => elf::R_AARCH64_PREL32.0,
        EM_RISCV => elf::R_RISCV_32_PCREL.0,
        _ => elf::R_X86_64_PC32.0,
    }
}

/// Context for applying a single relocation in place.
pub struct RelocContext<'a> {
    pub data: &'a mut [u8],
    pub at: usize,
    pub sym_addr: u64,
    pub sym_size: u64,
    pub addend: i64,
    pub place: u64,
    pub got_addr: u64,
    pub relaxed: bool,
    pub tp_bias: i64,
    pub dtp_bias: i64,
    pub hi_value: i64,
}

#[inline]
fn fits_signed(v: i64, bits: u32) -> bool {
    let shift = 64 - bits;
    ((v << shift) >> shift) == v
}

#[inline]
fn fits_unsigned(v: i64, bits: u32) -> bool {
    if v < 0 {
        return false;
    }
    if bits >= 64 {
        return true;
    }
    (v as u64) < (1u64 << bits)
}

impl RelocContext<'_> {
    #[inline]
    fn room(&self, n: usize) -> Result<(), CodegenError> {
        if self.at.checked_add(n).is_none_or(|end| end > self.data.len()) {
            return Err(CodegenError::link(format!(
                "{n}-byte relocation past section end"
            )));
        }
        Ok(())
    }

    #[inline]
    fn word(&self) -> u32 {
        u32::from_le_bytes(self.data[self.at..self.at + 4].try_into().unwrap())
    }

    #[inline]
    fn set_word(&mut self, w: u32) {
        self.data[self.at..self.at + 4].copy_from_slice(&w.to_le_bytes());
    }

    #[inline]
    fn value(&self) -> i64 {
        (self.sym_addr as i64).wrapping_add(self.addend)
    }

    #[inline]
    fn pcrel(&self) -> i64 {
        self.value().wrapping_sub(self.place as i64)
    }

    #[inline]
    fn gotrel(&self) -> i64 {
        (self.got_addr as i64)
            .wrapping_add(self.addend)
            .wrapping_sub(self.place as i64)
    }

    #[inline]
    fn tpoff(&self) -> i64 {
        self.value().wrapping_add(self.tp_bias)
    }

    #[inline]
    fn dtpoff(&self) -> i64 {
        self.value().wrapping_add(self.dtp_bias)
    }

    fn put64(&mut self, v: i64) -> Result<(), CodegenError> {
        self.room(8)?;
        self.data[self.at..self.at + 8].copy_from_slice(&(v as u64).to_le_bytes());
        Ok(())
    }

    fn put32(&mut self, v: i64, ok: bool) -> Result<(), CodegenError> {
        if !ok {
            return Err(CodegenError::link(format!(
                "relocation value {v:#x} does not fit in 32 bits"
            )));
        }
        self.room(4)?;
        self.data[self.at..self.at + 4].copy_from_slice(&(v as u32).to_le_bytes());
        Ok(())
    }

    fn put16(&mut self, v: i64, ok: bool) -> Result<(), CodegenError> {
        if !ok {
            return Err(CodegenError::link(format!(
                "relocation value {v:#x} does not fit in 16 bits"
            )));
        }
        self.room(2)?;
        self.data[self.at..self.at + 2].copy_from_slice(&(v as u16).to_le_bytes());
        Ok(())
    }

    fn put8(&mut self, v: i64, ok: bool) -> Result<(), CodegenError> {
        if !ok {
            return Err(CodegenError::link(format!(
                "relocation value {v:#x} does not fit in 8 bits"
            )));
        }
        self.room(1)?;
        self.data[self.at] = v as u8;
        Ok(())
    }

    fn a64_imm12(&mut self, v: i64, shift: u32) -> Result<(), CodegenError> {
        if (v & ((1i64 << shift) - 1)) != 0 {
            return Err(CodegenError::link(format!(
                "offset {v:#x} is not aligned to {}-byte access",
                1u32 << shift
            )));
        }
        let w = (self.word() & !(0xfff << 10)) | ((((v >> shift) as u32) & 0xfff) << 10);
        self.set_word(w);
        Ok(())
    }

    fn a64_movw(&mut self, v: i64) {
        let w = (self.word() & !(0xffff << 5)) | (((v as u32) & 0xffff) << 5);
        self.set_word(w);
    }

    fn a64_page(&mut self, target: i64, check: bool) -> Result<(), CodegenError> {
        let v = (target & !0xfff) - ((self.place as i64) & !0xfff);
        let imm = v >> 12;
        if check && !fits_signed(imm, 21) {
            return Err(CodegenError::link(format!(
                "ADR_PREL_PG_HI21 out of range ({v:#x})"
            )));
        }
        let u = imm as u32;
        let w = (self.word() & !((3 << 29) | (0x7_ffff << 5)))
            | ((u & 3) << 29)
            | (((u >> 2) & 0x7_ffff) << 5);
        self.set_word(w);
        Ok(())
    }

    fn rv_u_type(&mut self, v: i64) -> Result<(), CodegenError> {
        let hi = v.wrapping_add(0x800) >> 12;
        if !fits_signed(hi, 20) {
            return Err(CodegenError::link(format!("HI20 value out of range ({v:#x})")));
        }
        self.room(4)?;
        let w = (self.word() & 0xfff) | (((hi as u32) & 0xf_ffff) << 12);
        self.set_word(w);
        Ok(())
    }

    fn rv_i_type(&mut self, lo: i64) -> Result<(), CodegenError> {
        self.room(4)?;
        let w = (self.word() & 0xf_ffff) | (((lo as u32) & 0xfff) << 20);
        self.set_word(w);
        Ok(())
    }

    fn rv_s_type(&mut self, lo: i64) -> Result<(), CodegenError> {
        self.room(4)?;
        let u = lo as u32;
        let w = (self.word() & !((0x7f << 25) | (0x1f << 7)))
            | (((u >> 5) & 0x7f) << 25)
            | ((u & 0x1f) << 7);
        self.set_word(w);
        Ok(())
    }

    fn rv_uleb(&mut self, r_type: u32) -> Result<(), CodegenError> {
        let mut n = 0usize;
        let mut cur = 0u64;
        let mut shift = 0u32;
        loop {
            if self.at + n >= self.data.len() {
                return Err(CodegenError::link("ULEB128 relocation past section end"));
            }
            let b = self.data[self.at + n];
            cur |= ((b & 0x7f) as u64) << shift;
            n += 1;
            if (b & 0x80) == 0 {
                break;
            }
            shift += 7;
        }
        let mut v = self.value() as u64;
        if r_type == R_RISCV_SUB_ULEB128 {
            v = cur.wrapping_sub(v);
        }
        for i in 0..n {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if i + 1 < n {
                b |= 0x80;
            }
            self.data[self.at + i] = b;
        }
        if v != 0 {
            return Err(CodegenError::link(format!(
                "ULEB128 value does not fit in {n} bytes"
            )));
        }
        Ok(())
    }
}

#[inline]
fn rv_low(v: i64) -> i64 {
    v.wrapping_sub((v.wrapping_add(0x800) >> 12) << 12)
}

#[inline]
fn rv_arith(r_type: u32, field: i64, v: i64) -> i64 {
    match elf::RelocationType(r_type) {
        elf::R_RISCV_ADD8 | elf::R_RISCV_ADD16 | elf::R_RISCV_ADD32 | elf::R_RISCV_ADD64 => {
            field.wrapping_add(v)
        }
        elf::R_RISCV_SUB6
        | elf::R_RISCV_SUB8
        | elf::R_RISCV_SUB16
        | elf::R_RISCV_SUB32
        | elf::R_RISCV_SUB64 => field.wrapping_sub(v),
        _ => v,
    }
}

/// Applies ELF relocation `r_type` for `machine` in place.
pub fn apply_reloc(machine: u16, r_type: u32, c: &mut RelocContext<'_>) -> Result<(), CodegenError> {
    let handled = match machine {
        EM_X86_64 => apply_x86(r_type, c)?,
        EM_AARCH64 => {
            c.room(4)?;
            apply_aarch64(r_type, c)?
        }
        EM_RISCV => apply_riscv(r_type, c)?,
        _ => false,
    };
    if !handled {
        return Err(CodegenError::link(format!(
            "unsupported relocation type {r_type} for machine {machine}"
        )));
    }
    Ok(())
}

fn apply_x86(r_type: u32, c: &mut RelocContext<'_>) -> Result<bool, CodegenError> {
    match elf::RelocationType(r_type) {
        elf::R_X86_64_64 => c.put64(c.value())?,
        elf::R_X86_64_PC32 | elf::R_X86_64_PLT32 => {
            let v = c.pcrel();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_X86_64_32 => {
            let v = c.value();
            c.put32(v, fits_unsigned(v, 32))?;
        }
        elf::R_X86_64_32S => {
            let v = c.value();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_X86_64_16 => {
            let v = c.value();
            c.put16(v, fits_signed(v, 16) || fits_unsigned(v, 16))?;
        }
        elf::R_X86_64_8 => {
            let v = c.value();
            c.put8(v, fits_signed(v, 8) || fits_unsigned(v, 8))?;
        }
        elf::R_X86_64_PC64 => c.put64(c.pcrel())?,
        elf::R_X86_64_PC16 => {
            let v = c.pcrel();
            c.put16(v, fits_signed(v, 16))?;
        }
        elf::R_X86_64_PC8 => {
            let v = c.pcrel();
            c.put8(v, fits_signed(v, 8))?;
        }
        elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
            if !c.relaxed {
                let v = c.gotrel();
                c.put32(v, fits_signed(v, 32))?;
                return Ok(true);
            }
            let v = c.pcrel();
            let op = c.data[c.at - 2];
            let modrm = c.data[c.at - 1];
            if op == 0x8b {
                // mov sym@GOTPCREL(%rip), r -> lea sym(%rip), r
                c.data[c.at - 2] = 0x8d;
                c.put32(v, fits_signed(v, 32))?;
            } else if op == 0xff && modrm == 0x15 {
                // call *sym@GOTPCREL(%rip) -> addr32 call sym
                c.data[c.at - 2] = 0x67;
                c.data[c.at - 1] = 0xe8;
                c.put32(v, fits_signed(v, 32))?;
            } else if op == 0xff && modrm == 0x25 {
                // jmp *sym@GOTPCREL(%rip) -> jmp sym; nop
                c.data[c.at - 2] = 0xe9;
                c.at -= 1;
                c.put32(v + 1, fits_signed(v + 1, 32))?;
                c.data[c.at + 4] = 0x90;
            } else {
                c.put32(v, fits_signed(v, 32))?;
            }
        }
        elf::R_X86_64_GOTTPOFF => {
            if !c.relaxed {
                let v = c.gotrel();
                c.put32(v, fits_signed(v, 32))?;
                return Ok(true);
            }
            let at = c.at;
            let inst = &mut c.data[at - 3..at];
            let reg = (inst[2] >> 3) & 7;
            match (inst[0], inst[1], reg) {
                (0x48, 0x03, 4) => inst.copy_from_slice(&[0x48, 0x81, 0xc4]),
                (0x4c, 0x03, 4) => inst.copy_from_slice(&[0x49, 0x81, 0xc4]),
                (0x4c, 0x03, _) => {
                    inst[0] = 0x4d;
                    inst[1] = 0x8d;
                    inst[2] = 0x80 | (reg << 3) | reg;
                }
                (0x48, 0x03, _) => {
                    inst[0] = 0x48;
                    inst[1] = 0x8d;
                    inst[2] = 0x80 | (reg << 3) | reg;
                }
                (0x4c, 0x8b, _) => {
                    inst[0] = 0x49;
                    inst[1] = 0xc7;
                    inst[2] = 0xc0 | reg;
                }
                (0x48, 0x8b, _) => {
                    inst[1] = 0xc7;
                    inst[2] = 0xc0 | reg;
                }
                _ => {}
            }
            let v = c.tpoff() + 4;
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_X86_64_TPOFF32 => {
            let v = c.tpoff();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_X86_64_TPOFF64 => c.put64(c.tpoff())?,
        elf::R_X86_64_DTPOFF32 => {
            let v = c.dtpoff();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_X86_64_DTPOFF64 => c.put64(c.dtpoff())?,
        elf::R_X86_64_SIZE32 => {
            let v = (c.sym_size as i64).wrapping_add(c.addend);
            c.put32(v, fits_unsigned(v, 32))?;
        }
        elf::R_X86_64_SIZE64 => {
            let v = (c.sym_size as i64).wrapping_add(c.addend);
            c.put64(v)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_aarch64(r_type: u32, c: &mut RelocContext<'_>) -> Result<bool, CodegenError> {
    match elf::RelocationType(r_type) {
        elf::R_AARCH64_ABS64 => c.put64(c.value())?,
        elf::R_AARCH64_ABS32 => {
            let v = c.value();
            c.put32(v, fits_signed(v, 32) || fits_unsigned(v, 32))?;
        }
        elf::R_AARCH64_ABS16 => {
            let v = c.value();
            c.put16(v, fits_signed(v, 16) || fits_unsigned(v, 16))?;
        }
        elf::R_AARCH64_PREL64 => c.put64(c.pcrel())?,
        elf::R_AARCH64_PREL32 => {
            let v = c.pcrel();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_AARCH64_PREL16 => {
            let v = c.pcrel();
            c.put16(v, fits_signed(v, 16))?;
        }
        elf::R_AARCH64_ADR_PREL_PG_HI21 => c.a64_page(c.value(), true)?,
        elf::R_AARCH64_ADR_PREL_PG_HI21_NC => c.a64_page(c.value(), false)?,
        elf::R_AARCH64_ADR_PREL_LO21 => {
            let v = c.pcrel();
            if !fits_signed(v, 21) {
                return Err(CodegenError::link(format!(
                    "ADR_PREL_LO21 out of range ({v:#x})"
                )));
            }
            let u = v as u32;
            let w = (c.word() & !((3 << 29) | (0x7_ffff << 5)))
                | ((u & 3) << 29)
                | (((u >> 2) & 0x7_ffff) << 5);
            c.set_word(w);
        }
        elf::R_AARCH64_ADD_ABS_LO12_NC | elf::R_AARCH64_LDST8_ABS_LO12_NC => {
            c.a64_imm12(c.value() & 0xfff, 0)?;
        }
        elf::R_AARCH64_LDST16_ABS_LO12_NC => c.a64_imm12(c.value() & 0xfff, 1)?,
        elf::R_AARCH64_LDST32_ABS_LO12_NC => c.a64_imm12(c.value() & 0xfff, 2)?,
        elf::R_AARCH64_LDST64_ABS_LO12_NC => c.a64_imm12(c.value() & 0xfff, 3)?,
        elf::R_AARCH64_LDST128_ABS_LO12_NC => c.a64_imm12(c.value() & 0xfff, 4)?,
        elf::R_AARCH64_JUMP26 | elf::R_AARCH64_CALL26 => {
            let v = c.pcrel();
            if v % 4 != 0 || !fits_signed(v, 28) {
                return Err(CodegenError::link(format!("branch out of range ({v:#x})")));
            }
            let w = (c.word() & !0x03ff_ffff) | (((v >> 2) as u32) & 0x03ff_ffff);
            c.set_word(w);
        }
        elf::R_AARCH64_CONDBR19 | elf::R_AARCH64_LD_PREL_LO19 => {
            let v = c.pcrel();
            if v % 4 != 0 || !fits_signed(v, 21) {
                return Err(CodegenError::link(format!(
                    "19-bit branch or literal out of range ({v:#x})"
                )));
            }
            let w = (c.word() & !(0x7_ffff << 5)) | ((((v >> 2) as u32) & 0x7_ffff) << 5);
            c.set_word(w);
        }
        elf::R_AARCH64_TSTBR14 => {
            let v = c.pcrel();
            if v % 4 != 0 || !fits_signed(v, 16) {
                return Err(CodegenError::link(format!(
                    "test-and-branch out of range ({v:#x})"
                )));
            }
            let w = (c.word() & !(0x3fff << 5)) | ((((v >> 2) as u32) & 0x3fff) << 5);
            c.set_word(w);
        }
        elf::R_AARCH64_MOVW_UABS_G0 | elf::R_AARCH64_MOVW_UABS_G0_NC => c.a64_movw(c.value()),
        elf::R_AARCH64_MOVW_UABS_G1 | elf::R_AARCH64_MOVW_UABS_G1_NC => {
            c.a64_movw(c.value() >> 16);
        }
        elf::R_AARCH64_MOVW_UABS_G2 | elf::R_AARCH64_MOVW_UABS_G2_NC => {
            c.a64_movw(c.value() >> 32);
        }
        elf::R_AARCH64_MOVW_UABS_G3 => c.a64_movw(c.value() >> 48),
        elf::R_AARCH64_ADR_GOT_PAGE => {
            if c.relaxed {
                c.a64_page(c.value(), true)?;
            } else {
                c.a64_page(c.got_addr as i64, true)?;
            }
        }
        elf::R_AARCH64_LD64_GOT_LO12_NC => {
            if !c.relaxed {
                c.a64_imm12((c.got_addr as i64) & 0xfff, 3)?;
                return Ok(true);
            }
            let w = c.word();
            if (w & 0xffc0_0000) != 0xf940_0000 {
                return Err(CodegenError::link(format!(
                    "LD64_GOT_LO12_NC on {w:#010x}, not a 64-bit ldr"
                )));
            }
            // ldr xt, [xn, #:got_lo12:sym] -> add xt, xn, #:lo12:sym
            c.set_word(0x9100_0000 | (w & 0x3ff) | (((c.value() as u32) & 0xfff) << 10));
        }
        elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21 => {
            if !c.relaxed {
                c.a64_page(c.got_addr as i64, true)?;
                return Ok(true);
            }
            let v = c.tpoff();
            if !fits_unsigned(v, 32) {
                return Err(CodegenError::link(format!("TLS offset {v:#x} beyond 4 GiB")));
            }
            let rd = c.word() & 0x1f;
            c.set_word(0xd2a0_0000 | rd | ((((v >> 16) as u32) & 0xffff) << 5));
        }
        elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC => {
            if !c.relaxed {
                c.a64_imm12((c.got_addr as i64) & 0xfff, 3)?;
                return Ok(true);
            }
            let rd = c.word() & 0x1f;
            c.set_word(0xf280_0000 | rd | (((c.tpoff() as u32) & 0xffff) << 5));
        }
        elf::R_AARCH64_TLSLE_ADD_TPREL_HI12 => {
            let v = c.tpoff();
            if !fits_unsigned(v, 24) {
                return Err(CodegenError::link(format!(
                    "TLS offset {v:#x} beyond 16 MiB"
                )));
            }
            let w = (c.word() & !(0xfff << 10)) | ((((v >> 12) as u32) & 0xfff) << 10);
            c.set_word(w);
        }
        elf::R_AARCH64_TLSLE_ADD_TPREL_LO12
        | elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC
        | elf::RelocationType(A64_TLSLE_LDST8_TPREL_LO12)
        | elf::RelocationType(553) => c.a64_imm12(c.tpoff() & 0xfff, 0)?,
        elf::RelocationType(554) | elf::RelocationType(555) => c.a64_imm12(c.tpoff() & 0xfff, 1)?,
        elf::RelocationType(556) | elf::RelocationType(557) => c.a64_imm12(c.tpoff() & 0xfff, 2)?,
        elf::RelocationType(558) | elf::RelocationType(559) => c.a64_imm12(c.tpoff() & 0xfff, 3)?,
        elf::R_AARCH64_TLSLE_LDST128_TPREL_LO12 | elf::R_AARCH64_TLSLE_LDST128_TPREL_LO12_NC => {
            c.a64_imm12(c.tpoff() & 0xfff, 4)?;
        }
        elf::R_AARCH64_TLSLE_MOVW_TPREL_G0 | elf::R_AARCH64_TLSLE_MOVW_TPREL_G0_NC => {
            c.a64_movw(c.tpoff());
        }
        elf::R_AARCH64_TLSLE_MOVW_TPREL_G1 | elf::R_AARCH64_TLSLE_MOVW_TPREL_G1_NC => {
            c.a64_movw(c.tpoff() >> 16);
        }
        elf::R_AARCH64_TLSLE_MOVW_TPREL_G2 => c.a64_movw(c.tpoff() >> 32),
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_riscv(r_type: u32, c: &mut RelocContext<'_>) -> Result<bool, CodegenError> {
    match elf::RelocationType(r_type) {
        elf::R_RISCV_32 => {
            let v = c.value();
            c.put32(v, fits_signed(v, 32) || fits_unsigned(v, 32))?;
        }
        elf::R_RISCV_64 => c.put64(c.value())?,
        elf::R_RISCV_32_PCREL => {
            let v = c.pcrel();
            c.put32(v, fits_signed(v, 32))?;
        }
        elf::R_RISCV_PCREL_HI20 => c.rv_u_type(c.pcrel())?,
        elf::R_RISCV_GOT_HI20 => {
            let v = if c.relaxed { c.pcrel() } else { c.gotrel() };
            c.rv_u_type(v)?;
        }
        elf::R_RISCV_TLS_GOT_HI20 => {
            if c.relaxed {
                c.room(4)?;
                let w = c.word();
                if (w & 0x7f) != 0x17 {
                    return Err(CodegenError::link(format!(
                        "TLS_GOT_HI20 on {w:#010x}, not an auipc"
                    )));
                }
                // Relax IE -> LE: auipc rd, %tls_ie_pcrel_hi(sym) -> lui rd, %tprel_hi(sym)
                c.set_word((w & !0x7f) | 0x37);
                c.rv_u_type(c.tpoff())?;
            } else {
                c.rv_u_type(c.gotrel())?;
            }
        }
        elf::R_RISCV_PCREL_LO12_I => {
            if c.relaxed {
                c.room(4)?;
                let w = c.word();
                if (w & 0x707f) != 0x3003 {
                    return Err(CodegenError::link(format!(
                        "GOT pair low part on {w:#010x}, not an ld"
                    )));
                }
                c.set_word((w & !0x707f) | 0x13);
            }
            c.rv_i_type(rv_low(c.hi_value))?;
        }
        elf::R_RISCV_PCREL_LO12_S => c.rv_s_type(rv_low(c.hi_value))?,
        elf::R_RISCV_HI20 => c.rv_u_type(c.value())?,
        elf::R_RISCV_LO12_I => c.rv_i_type(rv_low(c.value()))?,
        elf::R_RISCV_LO12_S => c.rv_s_type(rv_low(c.value()))?,
        elf::R_RISCV_TPREL_HI20 => c.rv_u_type(c.tpoff())?,
        elf::R_RISCV_TPREL_LO12_I => c.rv_i_type(rv_low(c.tpoff()))?,
        elf::R_RISCV_TPREL_LO12_S => c.rv_s_type(rv_low(c.tpoff()))?,
        elf::R_RISCV_TPREL_ADD | elf::R_RISCV_RELAX | elf::R_RISCV_ALIGN => {}
        elf::R_RISCV_CALL | elf::R_RISCV_CALL_PLT => {
            let v = c.pcrel();
            c.room(8)?;
            c.rv_u_type(v)?;
            let jalr = u32::from_le_bytes(c.data[c.at + 4..c.at + 8].try_into().unwrap());
            let patched = (jalr & 0xf_ffff) | (((rv_low(v) as u32) & 0xfff) << 20);
            c.data[c.at + 4..c.at + 8].copy_from_slice(&patched.to_le_bytes());
        }
        elf::R_RISCV_JAL => {
            let v = c.pcrel();
            if (v & 1) != 0 || !fits_signed(v, 21) {
                return Err(CodegenError::link(format!("jal out of range ({v:#x})")));
            }
            c.room(4)?;
            let imm = v as u32;
            let w = (c.word() & 0xfff)
                | (((imm >> 20) & 1) << 31)
                | (((imm >> 1) & 0x3ff) << 21)
                | (((imm >> 11) & 1) << 20)
                | (((imm >> 12) & 0xff) << 12);
            c.set_word(w);
        }
        elf::R_RISCV_BRANCH => {
            let v = c.pcrel();
            if (v & 1) != 0 || !fits_signed(v, 13) {
                return Err(CodegenError::link(format!("branch out of range ({v:#x})")));
            }
            c.room(4)?;
            let imm = v as u32;
            let w = (c.word() & 0x01ff_f07f)
                | (((imm >> 12) & 1) << 31)
                | (((imm >> 5) & 0x3f) << 25)
                | (((imm >> 1) & 0xf) << 8)
                | (((imm >> 11) & 1) << 7);
            c.set_word(w);
        }
        elf::R_RISCV_RVC_BRANCH => {
            let v = c.pcrel();
            if (v & 1) != 0 || !fits_signed(v, 9) {
                return Err(CodegenError::link(format!(
                    "compressed branch out of range ({v:#x})"
                )));
            }
            c.room(2)?;
            let imm = v as u16;
            let cur = u16::from_le_bytes(c.data[c.at..c.at + 2].try_into().unwrap());
            let h = (cur & 0xe383)
                | (((imm >> 8) & 1) << 12)
                | (((imm >> 3) & 3) << 10)
                | (((imm >> 6) & 3) << 5)
                | (((imm >> 1) & 3) << 3)
                | (((imm >> 5) & 1) << 2);
            c.data[c.at..c.at + 2].copy_from_slice(&h.to_le_bytes());
        }
        elf::R_RISCV_RVC_JUMP => {
            let v = c.pcrel();
            if (v & 1) != 0 || !fits_signed(v, 12) {
                return Err(CodegenError::link(format!(
                    "compressed jump out of range ({v:#x})"
                )));
            }
            c.room(2)?;
            let imm = v as u16;
            let cur = u16::from_le_bytes(c.data[c.at..c.at + 2].try_into().unwrap());
            let h = (cur & 0xe003)
                | (((imm >> 11) & 1) << 12)
                | (((imm >> 4) & 1) << 11)
                | (((imm >> 8) & 3) << 9)
                | (((imm >> 10) & 1) << 8)
                | (((imm >> 6) & 1) << 7)
                | (((imm >> 7) & 1) << 6)
                | (((imm >> 1) & 7) << 3)
                | (((imm >> 5) & 1) << 2);
            c.data[c.at..c.at + 2].copy_from_slice(&h.to_le_bytes());
        }
        elf::R_RISCV_ADD8 | elf::R_RISCV_SUB8 | elf::R_RISCV_SET8 => {
            c.room(1)?;
            c.data[c.at] = rv_arith(r_type, c.data[c.at] as i64, c.value()) as u8;
        }
        elf::R_RISCV_ADD16 | elf::R_RISCV_SUB16 | elf::R_RISCV_SET16 => {
            c.room(2)?;
            let cur = u16::from_le_bytes(c.data[c.at..c.at + 2].try_into().unwrap());
            let out = rv_arith(r_type, cur as i64, c.value()) as u16;
            c.data[c.at..c.at + 2].copy_from_slice(&out.to_le_bytes());
        }
        elf::R_RISCV_ADD32 | elf::R_RISCV_SUB32 | elf::R_RISCV_SET32 => {
            c.room(4)?;
            let cur = u32::from_le_bytes(c.data[c.at..c.at + 4].try_into().unwrap());
            let out = rv_arith(r_type, cur as i64, c.value()) as u32;
            c.data[c.at..c.at + 4].copy_from_slice(&out.to_le_bytes());
        }
        elf::R_RISCV_ADD64 | elf::R_RISCV_SUB64 => {
            c.room(8)?;
            let cur = u64::from_le_bytes(c.data[c.at..c.at + 8].try_into().unwrap());
            let out = rv_arith(r_type, cur as i64, c.value()) as u64;
            c.data[c.at..c.at + 8].copy_from_slice(&out.to_le_bytes());
        }
        elf::R_RISCV_SUB6 | elf::R_RISCV_SET6 => {
            c.room(1)?;
            let b = c.data[c.at];
            let res = rv_arith(r_type, (b & 0x3f) as i64, c.value()) as u8;
            c.data[c.at] = (b & 0xc0) | (res & 0x3f);
        }
        elf::RelocationType(R_RISCV_SET_ULEB128) | elf::RelocationType(R_RISCV_SUB_ULEB128) => {
            c.rv_uleb(r_type)?
        }
        _ => return Ok(false),
    }
    Ok(true)
}
