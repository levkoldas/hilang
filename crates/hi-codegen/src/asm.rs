//! Minimal deterministic macro-assembler shared by the freestanding runtime
//! (`runtime.rs`) and foreign-C startup object (`crt.rs`).

use std::collections::BTreeMap;

use crate::error::CodegenError;

/// Local branch fixup encoding kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FixupKind {
    /// x86-64 signed 8-bit relative displacement (`rel8`).
    X86Rel8,
    /// AArch64 19-bit word displacement (`b.cond`, `cbz`, `cbnz`).
    A64Imm19,
    /// AArch64 26-bit word displacement (`b`, `bl`).
    A64Imm26,
    /// AArch64 14-bit word displacement (`tbz`, `tbnz`).
    A64Imm14,
    /// RISC-V B-type 13-bit signed branch displacement.
    RvBType,
    /// RISC-V J-type 21-bit signed jump displacement.
    RvJType,
}

#[derive(Debug, Clone)]
pub(crate) struct AsmFixup {
    pub at: usize,
    pub label: String,
    pub kind: FixupKind,
}

#[derive(Debug, Clone)]
pub(crate) struct AsmReloc {
    pub at: usize,
    pub r_type: u32,
    pub symbol: String,
    pub addend: i64,
}

/// Minimal deterministic byte/word assembler with local labels and ELF relocations.
#[derive(Debug, Default)]
pub(crate) struct Asm {
    pub code: Vec<u8>,
    pub labels: BTreeMap<String, usize>,
    pub fixups: Vec<AsmFixup>,
    pub relocs: Vec<AsmReloc>,
}

impl Asm {
    pub fn label(&mut self, name: impl Into<String>) {
        self.labels.insert(name.into(), self.code.len());
    }

    pub fn bytes(&mut self, data: &[u8]) {
        self.code.extend_from_slice(data);
    }

    pub fn byte(&mut self, b: u8) {
        self.code.push(b);
    }

    pub fn word(&mut self, w: u32) {
        self.code.extend_from_slice(&w.to_le_bytes());
    }

    pub fn words(&mut self, ws: &[u32]) {
        for &w in ws {
            self.word(w);
        }
    }

    pub fn fix(&mut self, kind: FixupKind, label: impl Into<String>) {
        self.fixups.push(AsmFixup {
            at: self.code.len(),
            label: label.into(),
            kind,
        });
    }

    pub fn rel(&mut self, r_type: u32, symbol: impl Into<String>, addend: i64) {
        self.relocs.push(AsmReloc {
            at: self.code.len(),
            r_type,
            symbol: symbol.into(),
            addend,
        });
    }

    pub fn resolve(&mut self) -> Result<(), CodegenError> {
        for f in &self.fixups {
            let Some(&target) = self.labels.get(&f.label) else {
                return Err(CodegenError::codegen(format!(
                    "runtime label {:?} is undefined",
                    f.label
                )));
            };
            match f.kind {
                FixupKind::X86Rel8 => {
                    let d = (target as isize) - ((f.at + 1) as isize);
                    if !(-128..=127).contains(&d) {
                        return Err(CodegenError::codegen(format!(
                            "runtime branch to {:?} out of rel8 range ({d})",
                            f.label
                        )));
                    }
                    self.code[f.at] = (d as i8) as u8;
                }
                kind => {
                    let d = (target as isize) - (f.at as isize);
                    let mut w = u32::from_le_bytes(
                        self.code[f.at..f.at + 4]
                            .try_into()
                            .expect("4-byte instruction"),
                    );
                    match kind {
                        FixupKind::A64Imm19 => {
                            let imm = ((d / 4) as u32) & 0x7_ffff;
                            w |= imm << 5;
                        }
                        FixupKind::A64Imm26 => {
                            let imm = ((d / 4) as u32) & 0x3ff_ffff;
                            w |= imm;
                        }
                        FixupKind::A64Imm14 => {
                            let imm = ((d / 4) as u32) & 0x3fff;
                            w |= imm << 5;
                        }
                        FixupKind::RvBType => {
                            let u = d as u32;
                            w |= ((u >> 12) & 1) << 31
                                | ((u >> 5) & 0x3f) << 25
                                | ((u >> 1) & 0xf) << 8
                                | ((u >> 11) & 1) << 7;
                        }
                        FixupKind::RvJType => {
                            let u = d as u32;
                            w |= ((u >> 20) & 1) << 31
                                | ((u >> 1) & 0x3ff) << 21
                                | ((u >> 11) & 1) << 20
                                | ((u >> 12) & 0xff) << 12;
                        }
                        FixupKind::X86Rel8 => unreachable!(),
                    }
                    self.code[f.at..f.at + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}
