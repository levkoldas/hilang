//! RFC 9669 eBPF instruction decoder, tristate numbers (`Tnum`), signed/unsigned
//! interval bounds, static structural verifier, and path-sensitive abstract
//! interpreter.

use hashbrown::HashMap;

use crate::bpf_maps::BpfMapType;
use crate::error::EmuError;

// RFC 9669 eBPF opcode classes, sources, ALU ops, JMP ops, sizes, and modes.
pub const BPF_SRC_K: u8 = 0x00;
pub const BPF_SRC_X: u8 = 0x08;
pub const BPF_CLASS_MASK: u8 = 0x07;

pub const BPF_CLS_LD: u8 = 0x00;
pub const BPF_CLS_LDX: u8 = 0x01;
pub const BPF_CLS_ST: u8 = 0x02;
pub const BPF_CLS_STX: u8 = 0x03;
pub const BPF_CLS_ALU: u8 = 0x04;
pub const BPF_CLS_JMP: u8 = 0x05;
pub const BPF_CLS_JMP32: u8 = 0x06;
pub const BPF_CLS_ALU64: u8 = 0x07;

pub const BPF_OP_ADD: u8 = 0x00;
pub const BPF_OP_SUB: u8 = 0x10;
pub const BPF_OP_MUL: u8 = 0x20;
pub const BPF_OP_DIV: u8 = 0x30;
pub const BPF_OP_OR: u8 = 0x40;
pub const BPF_OP_AND: u8 = 0x50;
pub const BPF_OP_LSH: u8 = 0x60;
pub const BPF_OP_RSH: u8 = 0x70;
pub const BPF_OP_NEG: u8 = 0x80;
pub const BPF_OP_MOD: u8 = 0x90;
pub const BPF_OP_XOR: u8 = 0xa0;
pub const BPF_OP_MOV: u8 = 0xb0;
pub const BPF_OP_ARSH: u8 = 0xc0;
pub const BPF_OP_END: u8 = 0xd0;

pub const BPF_JMP_JA: u8 = 0x00;
pub const BPF_JMP_JEQ: u8 = 0x10;
pub const BPF_JMP_JGT: u8 = 0x20;
pub const BPF_JMP_JGE: u8 = 0x30;
pub const BPF_JMP_JSET: u8 = 0x40;
pub const BPF_JMP_JNE: u8 = 0x50;
pub const BPF_JMP_JSGT: u8 = 0x60;
pub const BPF_JMP_JSGE: u8 = 0x70;
pub const BPF_JMP_CALL: u8 = 0x80;
pub const BPF_JMP_EXIT: u8 = 0x90;
pub const BPF_JMP_JLT: u8 = 0xa0;
pub const BPF_JMP_JLE: u8 = 0xb0;
pub const BPF_JMP_JSLT: u8 = 0xc0;
pub const BPF_JMP_JSLE: u8 = 0xd0;

pub const BPF_SIZE_W: u8 = 0x00;
pub const BPF_SIZE_H: u8 = 0x08;
pub const BPF_SIZE_B: u8 = 0x10;
pub const BPF_SIZE_DW: u8 = 0x18;

pub const BPF_MODE_IMM: u8 = 0x00;
pub const BPF_MODE_MEM: u8 = 0x60;
pub const BPF_MODE_MEMSX: u8 = 0x80;
pub const BPF_MODE_ATOMIC: u8 = 0xc0;

/// Atomic modifier & exchange immediates (`BPF_ATOMIC`).
pub const BPF_ATOMIC_FETCH: i32 = 0x01;
pub const BPF_ATOMIC_XCHG: i32 = 0xe0 | BPF_ATOMIC_FETCH;
pub const BPF_ATOMIC_CMPXCHG: i32 = 0xf0 | BPF_ATOMIC_FETCH;

pub const BPF_PSEUDO_CALL_SRC: u8 = 1;
pub const BPF_PSEUDO_MAP_FD: u8 = 1;

pub const BPF_STACK_BYTES: usize = 512;
pub const BPF_MAX_FRAMES: usize = 8;
pub const BPF_FRAME_ROUND: usize = 32;
pub const BPF_MAX_INSNS: usize = 1_000_000;
pub const BPF_MAX_STEPS: usize = 10_000_000;
pub const MAX_PACKET_OFF: i64 = 0xffff;

/// Program context / attach type inferred from the ELF section name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BpfContext {
    #[default]
    None,
    Xdp,
    Socket,
    Kprobe,
    Tracepoint,
}

impl BpfContext {
    /// Infers program context type from a libbpf ELF section name.
    #[must_use]
    pub fn from_section(section: &str) -> Self {
        if section == "xdp" || section.starts_with("xdp/") || section == "xdp.frags" {
            Self::Xdp
        } else if section == "socket" || section.starts_with("socket/") {
            Self::Socket
        } else if section.starts_with("kprobe/") || section.starts_with("kretprobe/") {
            Self::Kprobe
        } else if section.starts_with("tracepoint/") || section.starts_with("tp/") {
            Self::Tracepoint
        } else {
            Self::None
        }
    }
}

/// Decoded 8-byte RFC 9669 eBPF instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpfInsn {
    pub op: u8,
    pub dst: u8,
    pub src: u8,
    pub off: i16,
    pub imm: i32,
}

impl BpfInsn {
    /// Encodes the instruction into its 8-byte little-endian RFC 9669 representation.
    #[must_use]
    pub fn encode(self) -> [u8; 8] {
        let mut b = [0u8; 8];
        b[0] = self.op;
        b[1] = (self.src << 4) | (self.dst & 0x0f);
        b[2..4].copy_from_slice(&self.off.to_le_bytes());
        b[4..8].copy_from_slice(&self.imm.to_le_bytes());
        b
    }
}

/// Decodes a little-endian RFC 9669 instruction byte stream.
pub fn decode_bpf(code: &[u8]) -> Result<Vec<BpfInsn>, EmuError> {
    if code.is_empty() || !code.len().is_multiple_of(8) {
        return Err(EmuError::bpf_verify(format!(
            "invalid code length {} (must be positive multiple of 8)",
            code.len()
        )));
    }
    let n = code.len() / 8;
    if n > BPF_MAX_INSNS {
        return Err(EmuError::bpf_verify(format!(
            "program has {n} instructions (limit {BPF_MAX_INSNS})"
        )));
    }
    let mut insns = Vec::with_capacity(n);
    for chunk in code.as_chunks::<8>().0 {
        insns.push(BpfInsn {
            op: chunk[0],
            dst: chunk[1] & 0x0f,
            src: (chunk[1] >> 4) & 0x0f,
            off: i16::from_le_bytes([chunk[2], chunk[3]]),
            imm: i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
        });
    }
    Ok(insns)
}

/// Returns the byte access size (`1`, `2`, `4`, or `8`) encoded in a load/store opcode.
#[must_use]
pub const fn bpf_access_size(op: u8) -> usize {
    match op & 0x18 {
        BPF_SIZE_B => 1,
        BPF_SIZE_H => 2,
        BPF_SIZE_W => 4,
        _ => 8,
    }
}

/// Kernel `license_is_gpl_compatible`.
#[must_use]
pub fn bpf_gpl_compatible(license: &str) -> bool {
    matches!(
        license,
        "GPL"
            | "GPL v2"
            | "GPL and additional rights"
            | "Dual BSD/GPL"
            | "Dual MIT/GPL"
            | "Dual MPL/GPL"
    )
}

/// Helper function prototype descriptor.
#[derive(Debug, Clone, Copy)]
pub struct BpfHelperProto {
    pub id: i32,
    pub name: &'static str,
    pub allowed_contexts: Option<&'static [BpfContext]>,
    pub gpl_only: bool,
}

const KPROBE_OR_TP: &[BpfContext] = &[BpfContext::Kprobe, BpfContext::Tracepoint];
const XDP_ONLY: &[BpfContext] = &[BpfContext::Xdp];
const SOCKET_ONLY: &[BpfContext] = &[BpfContext::Socket];

/// Looks up one of the 11 modeled Linux eBPF kernel helpers by ID.
#[must_use]
pub const fn lookup_helper(id: i32) -> Option<BpfHelperProto> {
    match id {
        1 => Some(BpfHelperProto {
            id: 1,
            name: "bpf_map_lookup_elem",
            allowed_contexts: None,
            gpl_only: false,
        }),
        2 => Some(BpfHelperProto {
            id: 2,
            name: "bpf_map_update_elem",
            allowed_contexts: None,
            gpl_only: false,
        }),
        3 => Some(BpfHelperProto {
            id: 3,
            name: "bpf_map_delete_elem",
            allowed_contexts: None,
            gpl_only: false,
        }),
        5 => Some(BpfHelperProto {
            id: 5,
            name: "bpf_ktime_get_ns",
            allowed_contexts: None,
            gpl_only: false,
        }),
        6 => Some(BpfHelperProto {
            id: 6,
            name: "bpf_trace_printk",
            allowed_contexts: None,
            gpl_only: true,
        }),
        7 => Some(BpfHelperProto {
            id: 7,
            name: "bpf_get_prandom_u32",
            allowed_contexts: None,
            gpl_only: false,
        }),
        8 => Some(BpfHelperProto {
            id: 8,
            name: "bpf_get_smp_processor_id",
            allowed_contexts: None,
            gpl_only: false,
        }),
        14 => Some(BpfHelperProto {
            id: 14,
            name: "bpf_get_current_pid_tgid",
            allowed_contexts: Some(KPROBE_OR_TP),
            gpl_only: false,
        }),
        23 => Some(BpfHelperProto {
            id: 23,
            name: "bpf_redirect",
            allowed_contexts: Some(XDP_ONLY),
            gpl_only: false,
        }),
        26 => Some(BpfHelperProto {
            id: 26,
            name: "bpf_skb_load_bytes",
            allowed_contexts: Some(SOCKET_ONLY),
            gpl_only: false,
        }),
        130 => Some(BpfHelperProto {
            id: 130,
            name: "bpf_ringbuf_output",
            allowed_contexts: None,
            gpl_only: false,
        }),
        _ => None,
    }
}

/// Map metadata needed by the static verifier.
#[derive(Debug, Clone, Copy)]
pub struct BpfMapMeta {
    pub map_type: BpfMapType,
    pub key_size: u32,
    pub value_size: u32,
    pub max_entries: u32,
}

/// Static verification environment describing a program's maps, context, and license.
#[derive(Debug, Clone, Default)]
pub struct BpfEnv {
    pub maps: Vec<BpfMapMeta>,
    pub ctx: BpfContext,
    pub gpl: bool,
}

/// Returns sorted unique subprogram start PCs (`0` plus every BPF-to-BPF call target).
#[must_use]
pub fn bpf_subprog_starts(insns: &[BpfInsn]) -> Vec<usize> {
    let mut starts = vec![0usize];
    let mut pc = 0usize;
    while pc < insns.len() {
        let insn = insns[pc];
        if insn.op == BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM {
            pc += 2;
            continue;
        }
        if insn.op == BPF_CLS_JMP | BPF_JMP_CALL && insn.src == BPF_PSEUDO_CALL_SRC {
            let target = (pc as isize) + 1 + (insn.imm as isize);
            if target >= 0 {
                starts.push(target as usize);
            }
        }
        pc += 1;
    }
    starts.sort_unstable();
    starts.dedup();
    starts
}

// ============================================================================
// Tristate Numbers (Tnum) & Signed/Unsigned Intervals
// ============================================================================

/// Linux kernel tristate number (`struct tnum`): each bit is `0` (`mask=0, value=0`),
/// `1` (`mask=0, value=1`), or unknown (`mask=1, value=0`).
///
/// Invariant: `(value & mask) == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tnum {
    pub value: u64,
    pub mask: u64,
}

impl Tnum {
    /// Exact constant `v`.
    #[must_use]
    pub const fn const_val(v: u64) -> Self {
        Self { value: v, mask: 0 }
    }

    /// Completely unknown 64-bit value.
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            value: 0,
            mask: u64::MAX,
        }
    }

    /// Tightest `Tnum` covering all values in `[min, max]`.
    #[must_use]
    pub fn range(min: u64, max: u64) -> Self {
        let chi = min ^ max;
        if chi == 0 {
            return Self::const_val(min);
        }
        let bits = 64 - chi.leading_zeros();
        if bits >= 64 {
            return Self::unknown();
        }
        let delta = (1u64 << bits) - 1;
        Self {
            value: min & !delta,
            mask: delta,
        }
    }

    /// True if all 64 bits are known.
    #[must_use]
    pub const fn is_const(self) -> bool {
        self.mask == 0
    }

    /// Number of known-zero trailing bits (`0..=64`).
    #[must_use]
    pub const fn low_zeros(self) -> u32 {
        (self.value | self.mask).trailing_zeros()
    }

    /// True if concrete value `x` is a member of this tristate set.
    #[must_use]
    pub const fn contains(self, x: u64) -> bool {
        (x & !self.mask) == self.value
    }

    /// True if every concrete value in `other` is also in `self`.
    #[must_use]
    pub const fn subsumes(self, other: Self) -> bool {
        (other.mask & !self.mask) == 0 && (other.value & !self.mask) == self.value
    }

    /// Sound join (union) of two `Tnum`s.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        let mask = self.mask | other.mask | (self.value ^ other.value);
        Self {
            value: self.value & !mask,
            mask,
        }
    }

    /// Sound intersection of two `Tnum`s.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        let v = self.value | other.value;
        let mu = self.mask & other.mask;
        Self {
            value: v & !mu,
            mask: mu,
        }
    }

    /// Truncates to `size` bytes (`1`, `2`, `4`, `8`), zero-extending upper bits.
    #[must_use]
    pub const fn cast(self, size: usize) -> Self {
        let mask = match size {
            1 => 0xff,
            2 => 0xffff,
            4 => 0xffff_ffff,
            _ => u64::MAX,
        };
        Self {
            value: self.value & mask,
            mask: self.mask & mask,
        }
    }

    /// Sound addition (`tnum_add` from `kernel/bpf/tnum.c`).
    #[must_use]
    pub const fn add(self, b: Self) -> Self {
        let sm = self.mask.wrapping_add(b.mask);
        let sv = self.value.wrapping_add(b.value);
        let sigma = sm.wrapping_add(sv);
        let chi = sigma ^ sv;
        let mu = chi | self.mask | b.mask;
        Self {
            value: sv & !mu,
            mask: mu,
        }
    }

    /// Sound subtraction (`tnum_sub` from `kernel/bpf/tnum.c`).
    #[must_use]
    pub const fn sub(self, b: Self) -> Self {
        let dv = self.value.wrapping_sub(b.value);
        let alpha = dv.wrapping_add(self.mask);
        let beta = dv.wrapping_sub(b.mask);
        let chi = alpha ^ beta;
        let mu = chi | self.mask | b.mask;
        Self {
            value: dv & !mu,
            mask: mu,
        }
    }

    /// Sound multiplication (`tnum_mul` from `kernel/bpf/tnum.c`).
    #[must_use]
    pub fn tnum_mul(mut a: Self, mut b: Self) -> Self {
        let acc_v = a.value.wrapping_mul(b.value);
        let mut acc_m = Self::const_val(0);
        while a.value != 0 || a.mask != 0 {
            if a.value & 1 != 0 {
                acc_m = acc_m.add(Self {
                    value: 0,
                    mask: b.mask,
                });
            } else if a.mask & 1 != 0 {
                acc_m = acc_m.add(Self {
                    value: 0,
                    mask: b.value | b.mask,
                });
            }
            a = a.rshift(1);
            b = b.lshift(1);
        }
        Self::const_val(acc_v).add(acc_m)
    }

    #[must_use]
    pub const fn lshift(self, shift: u32) -> Self {
        let s = shift & 63;
        Self {
            value: self.value << s,
            mask: self.mask << s,
        }
    }

    #[must_use]
    pub const fn rshift(self, shift: u32) -> Self {
        let s = shift & 63;
        Self {
            value: self.value >> s,
            mask: self.mask >> s,
        }
    }

    #[must_use]
    pub const fn arshift(self, shift: u32) -> Self {
        let s = shift & 63;
        Self {
            value: ((self.value as i64) >> s) as u64,
            mask: ((self.mask as i64) >> s) as u64,
        }
    }

    #[must_use]
    pub const fn and(self, b: Self) -> Self {
        let alpha = self.value | self.mask;
        let beta = b.value | b.mask;
        let v = self.value & b.value;
        Self {
            value: v,
            mask: alpha & beta & !v,
        }
    }

    #[must_use]
    pub const fn or(self, b: Self) -> Self {
        let v = self.value | b.value;
        let mu = self.mask | b.mask;
        Self {
            value: v,
            mask: mu & !v,
        }
    }

    #[must_use]
    pub const fn xor(self, b: Self) -> Self {
        let v = self.value ^ b.value;
        let mu = self.mask | b.mask;
        Self {
            value: v & !mu,
            mask: mu,
        }
    }
}

/// Synchronized signed interval, unsigned interval, and `Tnum` bounds for a
/// scalar register or pointer offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BpfBounds {
    pub tnum: Tnum,
    pub smin: i64,
    pub smax: i64,
    pub umin: u64,
    pub umax: u64,
}

impl BpfBounds {
    #[must_use]
    pub const fn const_val(v: u64) -> Self {
        Self {
            tnum: Tnum::const_val(v),
            smin: v as i64,
            smax: v as i64,
            umin: v,
            umax: v,
        }
    }

    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            tnum: Tnum::unknown(),
            smin: i64::MIN,
            smax: i64::MAX,
            umin: 0,
            umax: u64::MAX,
        }
    }

    /// Zero-extended load of `bits` (`8`, `16`, `32`, or `64`).
    #[must_use]
    pub fn width(bits: u32) -> Self {
        if bits >= 64 {
            return Self::unknown();
        }
        let max = (1u64 << bits) - 1;
        Self::sync(Tnum { value: 0, mask: max }, 0, max as i64, 0, max)
    }

    /// Sign-extended load of `bits` (`8`, `16`, or `32`) to 64 bits.
    #[must_use]
    pub fn signed_width(bits: u32) -> Self {
        if bits >= 64 {
            return Self::unknown();
        }
        let smin = -(1i64 << (bits - 1));
        let smax = (1i64 << (bits - 1)) - 1;
        Self::sync(Tnum::unknown(), smin, smax, 0, u64::MAX)
    }

    /// Soundly sign-extends the low `bits` (`8`, `16`, or `32`) of `self` to 64 bits
    /// (when `is64 == true`) or to 32 bits zero-extended to 64 bits (when `is64 == false`).
    #[must_use]
    pub fn sign_extend(self, bits: u32, is64: bool) -> Self {
        if let Some(v) = self.const_value() {
            let res = if is64 {
                eval_alu64(BPF_OP_MOV, bits as i16, 0, v)
            } else {
                u64::from(eval_alu32(BPF_OP_MOV, bits as i16, 0, v as u32))
            };
            return Self::const_val(res);
        }
        if bits == 32 && !is64 {
            let t32 = self.tnum.cast(4);
            if self.umax <= u32::MAX as u64 {
                return Self::sync(t32, self.umin as i64, self.umax as i64, self.umin, self.umax);
            }
            return Self::sync(t32, 0, u32::MAX as i64, 0, u32::MAX as u64);
        }
        if !matches!(bits, 8 | 16 | 32) {
            return if is64 {
                self
            } else {
                Self::sync(self.tnum.cast(4), 0, u32::MAX as i64, 0, u32::MAX as u64)
            };
        }
        let mask = (1u64 << bits) - 1;
        let sign = 1u64 << (bits - 1);
        let low_v = self.tnum.value & mask;
        let low_m = self.tnum.mask & mask;
        let w_smin = -(1i64 << (bits - 1));
        let w_smax = (1i64 << (bits - 1)) - 1;

        let (tnum64, mut smin64, mut smax64, umin64, umax64) = if (low_m & sign) == 0 {
            if (low_v & sign) == 0 {
                (
                    Tnum {
                        value: low_v,
                        mask: low_m,
                    },
                    0,
                    w_smax,
                    0,
                    w_smax as u64,
                )
            } else {
                (
                    Tnum {
                        value: low_v | !mask,
                        mask: low_m,
                    },
                    w_smin,
                    -1,
                    w_smin as u64,
                    u64::MAX,
                )
            }
        } else {
            (
                Tnum {
                    value: low_v,
                    mask: low_m | !mask,
                },
                w_smin,
                w_smax,
                0,
                u64::MAX,
            )
        };

        if self.smin >= w_smin && self.smax <= w_smax {
            smin64 = smin64.max(self.smin);
            smax64 = smax64.min(self.smax);
        }

        if is64 {
            return Self::sync(tnum64, smin64, smax64, umin64, umax64);
        }

        let t32 = tnum64.cast(4);
        if smin64 >= 0 {
            Self::sync(t32, smin64, smax64, smin64 as u64, smax64 as u64)
        } else if smax64 < 0 {
            let lo32 = u64::from(smin64 as i32 as u32);
            let hi32 = u64::from(smax64 as i32 as u32);
            Self::sync(t32, lo32 as i64, hi32 as i64, lo32, hi32)
        } else {
            Self::sync(t32, 0, u32::MAX as i64, 0, u32::MAX as u64)
        }
    }

    #[must_use]
    pub const fn is_const(&self) -> bool {
        self.tnum.is_const() && self.umin == self.umax
    }

    #[must_use]
    pub const fn const_value(&self) -> Option<u64> {
        if self.is_const() {
            Some(self.tnum.value)
        } else {
            None
        }
    }

    #[must_use]
    pub const fn low_zeros(&self) -> u32 {
        self.tnum.low_zeros()
    }

    /// Synchronizes `Tnum`, `[smin, smax]`, and `[umin, umax]` (`reg_bounds_sync`).
    #[must_use]
    pub fn sync(
        mut tnum: Tnum,
        mut smin: i64,
        mut smax: i64,
        mut umin: u64,
        mut umax: u64,
    ) -> Self {
        for _ in 0..3 {
            // Tighten unsigned bounds from tnum.
            umin = umin.max(tnum.value);
            umax = umax.min(tnum.value | tnum.mask);

            // Tighten signed bounds from tnum when sign bit is known.
            let sign_bit = 1u64 << 63;
            if (tnum.mask & sign_bit) == 0 {
                let t_smin = tnum.value as i64;
                let t_smax = (tnum.value | tnum.mask) as i64;
                smin = smin.max(t_smin);
                smax = smax.min(t_smax);
            }

            // Cross-tighten signed <-> unsigned when sign doesn't straddle.
            if umax <= i64::MAX as u64 || umin > i64::MAX as u64 {
                smin = smin.max(umin as i64);
                smax = smax.min(umax as i64);
            }
            if smin >= 0 || smax < 0 {
                umin = umin.max(smin as u64);
                umax = umax.min(smax as u64);
            }

            // Collapse singletons.
            if smin == smax {
                return Self::const_val(smin as u64);
            }
            if umin == umax {
                return Self::const_val(umin);
            }

            // Tighten tnum from unsigned range when consistent.
            if umin <= umax {
                let range_t = Tnum::range(umin, umax);
                if ((tnum.value ^ range_t.value) & !(tnum.mask | range_t.mask)) == 0 {
                    tnum = tnum.intersect(range_t);
                }
            }
        }
        if tnum.is_const() {
            return Self::const_val(tnum.value);
        }
        Self {
            tnum,
            smin,
            smax,
            umin,
            umax,
        }
    }

    #[must_use]
    pub const fn contains(&self, v: u64) -> bool {
        let sv = v as i64;
        self.smin <= sv
            && sv <= self.smax
            && self.umin <= v
            && v <= self.umax
            && self.tnum.contains(v)
    }

    #[must_use]
    pub const fn subsumes(&self, other: &Self) -> bool {
        self.smin <= other.smin
            && self.smax >= other.smax
            && self.umin <= other.umin
            && self.umax >= other.umax
            && self.tnum.subsumes(other.tnum)
    }

    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        Self::sync(
            self.tnum.join(other.tnum),
            self.smin.min(other.smin),
            self.smax.max(other.smax),
            self.umin.min(other.umin),
            self.umax.max(other.umax),
        )
    }

    /// Soundly adds or subtracts a scalar offset to a pointer's offset bounds.
    #[must_use]
    pub fn offset(self, delta: Self, sub: bool) -> Self {
        let (lo, hi) = if sub {
            match (
                self.smin.checked_sub(delta.smax),
                self.smax.checked_sub(delta.smin),
            ) {
                (Some(l), Some(h)) => (l, h),
                _ => (i64::MIN, i64::MAX),
            }
        } else {
            match (
                self.smin.checked_add(delta.smin),
                self.smax.checked_add(delta.smax),
            ) {
                (Some(l), Some(h)) => (l, h),
                _ => (i64::MIN, i64::MAX),
            }
        };
        let tnum = if sub {
            self.tnum.sub(delta.tnum)
        } else {
            self.tnum.add(delta.tnum)
        };
        Self::sync(tnum, lo, hi, 0, u64::MAX)
    }

    /// Sound ALU transfer function for 32-bit and 64-bit eBPF ALU operations.
    #[must_use]
    pub fn alu(op: u8, off: i16, is64: bool, dst: Self, src: Self) -> Self {
        if op == BPF_OP_MOV {
            if off != 0 {
                return src.sign_extend(off as u32, is64);
            }
            if is64 {
                return src;
            }
            if let Some(b) = src.const_value() {
                return Self::const_val(u64::from(b as u32));
            }
            let t32 = src.tnum.cast(4);
            if src.umax <= u32::MAX as u64 {
                return Self::sync(t32, src.umin as i64, src.umax as i64, src.umin, src.umax);
            }
            return Self::sync(t32, 0, u32::MAX as i64, 0, u32::MAX as u64);
        }
        if let (Some(a), Some(b)) = (dst.const_value(), src.const_value()) {
            let res = if is64 {
                eval_alu64(op, off, a, b)
            } else {
                u64::from(eval_alu32(op, off, a as u32, b as u32))
            };
            return Self::const_val(res);
        }
        if !is64 {
            let t32 = match op {
                BPF_OP_MOV => src.tnum.cast(4),
                BPF_OP_AND => dst.tnum.cast(4).and(src.tnum.cast(4)),
                BPF_OP_OR => dst.tnum.cast(4).or(src.tnum.cast(4)),
                BPF_OP_XOR => dst.tnum.cast(4).xor(src.tnum.cast(4)),
                BPF_OP_ADD => dst.tnum.cast(4).add(src.tnum.cast(4)).cast(4),
                BPF_OP_SUB => dst.tnum.cast(4).sub(src.tnum.cast(4)).cast(4),
                BPF_OP_LSH => {
                    if let Some(k) = src.const_value() {
                        dst.tnum.cast(4).lshift((k & 31) as u32).cast(4)
                    } else {
                        Tnum::unknown().cast(4)
                    }
                }
                BPF_OP_RSH => {
                    if let Some(k) = src.const_value() {
                        dst.tnum.cast(4).rshift((k & 31) as u32).cast(4)
                    } else {
                        Tnum::unknown().cast(4)
                    }
                }
                _ => Tnum::unknown().cast(4),
            };
            return Self::sync(t32, 0, u32::MAX as i64, 0, u32::MAX as u64);
        }

        let ones = |m: u64| -> u64 {
            let bits = 64 - m.leading_zeros();
            if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            }
        };

        match op {
            BPF_OP_MOV => src,
            BPF_OP_ADD => {
                let (slo, shi) = match (
                    dst.smin.checked_add(src.smin),
                    dst.smax.checked_add(src.smax),
                ) {
                    (Some(l), Some(h)) => (l, h),
                    _ => (i64::MIN, i64::MAX),
                };
                let (ulo, uhi) = match (
                    dst.umin.checked_add(src.umin),
                    dst.umax.checked_add(src.umax),
                ) {
                    (Some(l), Some(h)) => (l, h),
                    _ => {
                        if let Some(c) = src.const_value()
                            && (c as i64) < 0
                        {
                            let k = (c as i64).unsigned_abs();
                            if dst.umin >= k {
                                (dst.umin - k, dst.umax - k)
                            } else {
                                (0, u64::MAX)
                            }
                        } else {
                            (0, u64::MAX)
                        }
                    }
                };
                Self::sync(dst.tnum.add(src.tnum), slo, shi, ulo, uhi)
            }
            BPF_OP_SUB => {
                let (slo, shi) = match (
                    dst.smin.checked_sub(src.smax),
                    dst.smax.checked_sub(src.smin),
                ) {
                    (Some(l), Some(h)) => (l, h),
                    _ => (i64::MIN, i64::MAX),
                };
                let (ulo, uhi) = if dst.umin >= src.umax {
                    (dst.umin - src.umax, dst.umax - src.umin)
                } else {
                    (0, u64::MAX)
                };
                Self::sync(dst.tnum.sub(src.tnum), slo, shi, ulo, uhi)
            }
            BPF_OP_MUL => {
                let t = Tnum::tnum_mul(dst.tnum, src.tnum);
                if dst.umax > u32::MAX as u64 || src.umax > u32::MAX as u64 {
                    Self::sync(t, i64::MIN, i64::MAX, 0, u64::MAX)
                } else {
                    Self::sync(
                        t,
                        i64::MIN,
                        i64::MAX,
                        dst.umin * src.umin,
                        dst.umax * src.umax,
                    )
                }
            }
            BPF_OP_LSH => {
                let Some(k) = src.const_value() else {
                    return Self::unknown();
                };
                let k = (k & 63) as u32;
                let t = dst.tnum.lshift(k);
                if dst.umax > (u64::MAX >> k) {
                    Self::sync(t, i64::MIN, i64::MAX, 0, u64::MAX)
                } else {
                    Self::sync(t, i64::MIN, i64::MAX, dst.umin << k, dst.umax << k)
                }
            }
            BPF_OP_RSH => {
                let Some(k) = src.const_value() else {
                    return Self::unknown();
                };
                let k = (k & 63) as u32;
                Self::sync(
                    dst.tnum.rshift(k),
                    i64::MIN,
                    i64::MAX,
                    dst.umin >> k,
                    dst.umax >> k,
                )
            }
            BPF_OP_ARSH => {
                let Some(k) = src.const_value() else {
                    return Self::unknown();
                };
                let k = (k & 63) as u32;
                Self::sync(
                    dst.tnum.arshift(k),
                    dst.smin >> k,
                    dst.smax >> k,
                    0,
                    u64::MAX,
                )
            }
            BPF_OP_AND => {
                let t = dst.tnum.and(src.tnum);
                Self::sync(t, i64::MIN, i64::MAX, 0, dst.umax.min(src.umax))
            }
            BPF_OP_OR => {
                let t = dst.tnum.or(src.tnum);
                let hi = match dst.umax.max(src.umax) {
                    u64::MAX => u64::MAX,
                    m => ones(m),
                };
                Self::sync(t, i64::MIN, i64::MAX, dst.umin.max(src.umin), hi)
            }
            BPF_OP_XOR => {
                let t = dst.tnum.xor(src.tnum);
                let hi = match dst.umax.max(src.umax) {
                    u64::MAX => u64::MAX,
                    m => ones(m),
                };
                Self::sync(t, i64::MIN, i64::MAX, 0, hi)
            }
            BPF_OP_DIV => {
                if off == 0
                    && let Some(c) = src.const_value()
                    && c != 0
                {
                    let ulo = dst.umin / c;
                    let uhi = dst.umax / c;
                    return Self::sync(Tnum::range(ulo, uhi), i64::MIN, i64::MAX, ulo, uhi);
                }
                Self::unknown()
            }
            BPF_OP_MOD => {
                if off == 0
                    && let Some(c) = src.const_value()
                    && c != 0
                {
                    let uhi = dst.umax.min(c - 1);
                    return Self::sync(Tnum::range(0, uhi), i64::MIN, i64::MAX, 0, uhi);
                }
                Self::unknown()
            }
            BPF_OP_NEG => {
                if dst.smin > i64::MIN {
                    let slo = -dst.smax;
                    let shi = -dst.smin;
                    return Self::sync(Tnum::unknown(), slo, shi, 0, u64::MAX);
                }
                Self::unknown()
            }
            _ => Self::unknown(),
        }
    }

    /// Refines `self` on a 64-bit comparison `self OP c` when `taken` is true or false.
    /// Returns `None` if that branch is provably infeasible!
    #[must_use]
    pub fn refine_const(self, op: u8, c: u64, taken: bool) -> Option<Self> {
        let eff_op = if taken {
            op
        } else {
            match op {
                BPF_JMP_JEQ => BPF_JMP_JNE,
                BPF_JMP_JNE => BPF_JMP_JEQ,
                BPF_JMP_JGT => BPF_JMP_JLE,
                BPF_JMP_JLE => BPF_JMP_JGT,
                BPF_JMP_JGE => BPF_JMP_JLT,
                BPF_JMP_JLT => BPF_JMP_JGE,
                BPF_JMP_JSGT => BPF_JMP_JSLE,
                BPF_JMP_JSLE => BPF_JMP_JSGT,
                BPF_JMP_JSGE => BPF_JMP_JSLT,
                BPF_JMP_JSLT => BPF_JMP_JSGE,
                _ => return Some(self),
            }
        };

        if let Some(v) = self.const_value() {
            return eval_cond(eff_op, false, v, c).then_some(self);
        }

        let mut smin = self.smin;
        let mut smax = self.smax;
        let mut umin = self.umin;
        let mut umax = self.umax;
        let mut tnum = self.tnum;

        match eff_op {
            BPF_JMP_JEQ => {
                if !self.contains(c) {
                    return None;
                }
                return Some(Self::const_val(c));
            }
            BPF_JMP_JNE => {
                if umin == c {
                    umin = umin.checked_add(1)?;
                }
                if umax == c {
                    umax = umax.checked_sub(1)?;
                }
                if smin == c as i64 {
                    smin = smin.checked_add(1)?;
                }
                if smax == c as i64 {
                    smax = smax.checked_sub(1)?;
                }
            }
            BPF_JMP_JGT => {
                let lo = c.checked_add(1)?;
                umin = umin.max(lo);
            }
            BPF_JMP_JGE => {
                umin = umin.max(c);
            }
            BPF_JMP_JLT => {
                let hi = c.checked_sub(1)?;
                umax = umax.min(hi);
            }
            BPF_JMP_JLE => {
                umax = umax.min(c);
            }
            BPF_JMP_JSGT => {
                let lo = (c as i64).checked_add(1)?;
                smin = smin.max(lo);
            }
            BPF_JMP_JSGE => {
                smin = smin.max(c as i64);
            }
            BPF_JMP_JSLT => {
                let hi = (c as i64).checked_sub(1)?;
                smax = smax.min(hi);
            }
            BPF_JMP_JSLE => {
                smax = smax.min(c as i64);
            }
            BPF_JMP_JSET => {
                if taken {
                    if (self.tnum.value | self.tnum.mask) & c == 0 {
                        return None;
                    }
                } else {
                    // (dst & c) == 0 => every bit set in c is known zero in dst.
                    if self.tnum.value & c != 0 {
                        return None;
                    }
                    tnum = Tnum {
                        value: tnum.value & !c,
                        mask: tnum.mask & !c,
                    };
                }
            }
            _ => return Some(self),
        }

        if umin > umax || smin > smax {
            return None;
        }
        let synced = Self::sync(tnum, smin, smax, umin, umax);
        if synced.umin > synced.umax || synced.smin > synced.smax {
            return None;
        }
        Some(synced)
    }

    /// Refines `(a, b)` on a 64-bit comparison `a OP b` when `taken` is true or false.
    /// Returns `None` if that branch is provably infeasible.
    #[must_use]
    pub fn refine_reg(a: Self, b: Self, op: u8, taken: bool) -> Option<(Self, Self)> {
        let eff_op = if taken {
            op
        } else {
            negate_jmp_op(op)
        };

        if let (Some(va), Some(vb)) = (a.const_value(), b.const_value()) {
            return eval_cond(eff_op, false, va, vb).then_some((a, b));
        }

        if let Some(c) = b.const_value() {
            let new_a = a.refine_const(op, c, taken)?;
            return Some((new_a, b));
        }
        if let Some(c) = a.const_value() {
            let swapped = swap_jmp_op(op);
            let new_b = b.refine_const(swapped, c, taken)?;
            return Some((a, new_b));
        }

        let mut a_smin = a.smin;
        let mut a_smax = a.smax;
        let mut a_umin = a.umin;
        let mut a_umax = a.umax;
        let mut a_tnum = a.tnum;

        let mut b_smin = b.smin;
        let mut b_smax = b.smax;
        let mut b_umin = b.umin;
        let mut b_umax = b.umax;
        let mut b_tnum = b.tnum;

        match eff_op {
            BPF_JMP_JEQ => {
                let umin = a_umin.max(b_umin);
                let umax = a_umax.min(b_umax);
                let smin = a_smin.max(b_smin);
                let smax = a_smax.min(b_smax);
                if umin > umax || smin > smax {
                    return None;
                }
                if ((a_tnum.value ^ b_tnum.value) & !(a_tnum.mask | b_tnum.mask)) != 0 {
                    return None;
                }
                let t = a_tnum.intersect(b_tnum);
                let synced = Self::sync(t, smin, smax, umin, umax);
                if synced.umin > synced.umax || synced.smin > synced.smax {
                    return None;
                }
                return Some((synced, synced));
            }
            BPF_JMP_JNE => {}
            BPF_JMP_JGT => {
                a_umin = a_umin.max(b_umin.checked_add(1)?);
                b_umax = b_umax.min(a_umax.checked_sub(1)?);
            }
            BPF_JMP_JGE => {
                a_umin = a_umin.max(b_umin);
                b_umax = b_umax.min(a_umax);
            }
            BPF_JMP_JLT => {
                a_umax = a_umax.min(b_umax.checked_sub(1)?);
                b_umin = b_umin.max(a_umin.checked_add(1)?);
            }
            BPF_JMP_JLE => {
                a_umax = a_umax.min(b_umax);
                b_umin = b_umin.max(a_umin);
            }
            BPF_JMP_JSGT => {
                a_smin = a_smin.max(b_smin.checked_add(1)?);
                b_smax = b_smax.min(a_smax.checked_sub(1)?);
            }
            BPF_JMP_JSGE => {
                a_smin = a_smin.max(b_smin);
                b_smax = b_smax.min(a_smax);
            }
            BPF_JMP_JSLT => {
                a_smax = a_smax.min(b_smax.checked_sub(1)?);
                b_smin = b_smin.max(a_smin.checked_add(1)?);
            }
            BPF_JMP_JSLE => {
                a_smax = a_smax.min(b_smax);
                b_smin = b_smin.max(a_smin);
            }
            BPF_JMP_JSET => {
                if taken {
                    if ((a_tnum.value | a_tnum.mask) & (b_tnum.value | b_tnum.mask)) == 0 {
                        return None;
                    }
                } else {
                    if (a_tnum.value & b_tnum.value) != 0 {
                        return None;
                    }
                    let a_ones = a_tnum.value;
                    let b_ones = b_tnum.value;
                    a_tnum = Tnum {
                        value: a_tnum.value & !b_ones,
                        mask: a_tnum.mask & !b_ones,
                    };
                    b_tnum = Tnum {
                        value: b_tnum.value & !a_ones,
                        mask: b_tnum.mask & !a_ones,
                    };
                }
            }
            _ => return Some((a, b)),
        }

        if a_umin > a_umax || a_smin > a_smax || b_umin > b_umax || b_smin > b_smax {
            return None;
        }
        let na = Self::sync(a_tnum, a_smin, a_smax, a_umin, a_umax);
        let nb = Self::sync(b_tnum, b_smin, b_smax, b_umin, b_umax);
        if na.umin > na.umax || na.smin > na.smax || nb.umin > nb.umax || nb.smin > nb.smax {
            return None;
        }
        Some((na, nb))
    }

    /// Refines `(a, b)` on a 32-bit comparison (`JMP32`) `a OP b` when `taken` is true or false.
    /// Soundly narrows low-32-bit `Tnum` bits and only projects 32-bit interval bounds back to
    /// 64-bit bounds when the upper 32 bits are constant or sign-extended from 32 bits.
    #[must_use]
    pub fn refine_reg32(a: Self, b: Self, op: u8, taken: bool) -> Option<(Self, Self)> {
        let a32 = Bounds32::from_bounds64(a);
        let b32 = Bounds32::from_bounds64(b);
        let (ra32, rb32) = Bounds32::refine(a32, b32, op, taken)?;
        let na = ra32.project_into(a)?;
        let nb = rb32.project_into(b)?;
        Some((na, nb))
    }
}

#[derive(Debug, Clone, Copy)]
struct Bounds32 {
    tnum: Tnum, // upper 32 bits always 0
    smin: i32,
    smax: i32,
    umin: u32,
    umax: u32,
}

impl Bounds32 {
    fn from_bounds64(b: BpfBounds) -> Self {
        let tnum = b.tnum.cast(4);
        let (umin, umax) = if (b.umin >> 32) == (b.umax >> 32) {
            (b.umin as u32, b.umax as u32)
        } else {
            (0, u32::MAX)
        };
        let (smin, smax) = if b.smin >= i64::from(i32::MIN) && b.smax <= i64::from(i32::MAX) {
            (b.smin as i32, b.smax as i32)
        } else if umax <= i32::MAX as u32 || umin > i32::MAX as u32 {
            (umin as i32, umax as i32)
        } else {
            (i32::MIN, i32::MAX)
        };
        Self::sync(tnum, smin, smax, umin, umax)
    }

    fn const_val(v: u32) -> Self {
        Self {
            tnum: Tnum::const_val(u64::from(v)),
            smin: v as i32,
            smax: v as i32,
            umin: v,
            umax: v,
        }
    }

    fn const_value(self) -> Option<u32> {
        if self.tnum.is_const() && self.umin == self.umax {
            Some(self.umin)
        } else {
            None
        }
    }

    fn contains(self, v: u32) -> bool {
        let sv = v as i32;
        self.smin <= sv
            && sv <= self.smax
            && self.umin <= v
            && v <= self.umax
            && self.tnum.contains(u64::from(v))
    }

    fn sync(
        mut tnum: Tnum,
        mut smin: i32,
        mut smax: i32,
        mut umin: u32,
        mut umax: u32,
    ) -> Self {
        tnum = tnum.cast(4);
        for _ in 0..3 {
            umin = umin.max(tnum.value as u32);
            umax = umax.min((tnum.value | tnum.mask) as u32);

            let sign_bit = 1u64 << 31;
            if (tnum.mask & sign_bit) == 0 {
                let t_smin = (tnum.value as u32) as i32;
                let t_smax = ((tnum.value | tnum.mask) as u32) as i32;
                smin = smin.max(t_smin);
                smax = smax.min(t_smax);
            }

            if umax <= i32::MAX as u32 || umin > i32::MAX as u32 {
                smin = smin.max(umin as i32);
                smax = smax.min(umax as i32);
            }
            if smin >= 0 || smax < 0 {
                umin = umin.max(smin as u32);
                umax = umax.min(smax as u32);
            }

            if smin == smax {
                return Self::const_val(smin as u32);
            }
            if umin == umax {
                return Self::const_val(umin);
            }

            if umin <= umax {
                let range_t = Tnum::range(u64::from(umin), u64::from(umax)).cast(4);
                if ((tnum.value ^ range_t.value) & !(tnum.mask | range_t.mask)) == 0 {
                    tnum = tnum.intersect(range_t);
                }
            }
        }
        if tnum.is_const() {
            return Self::const_val(tnum.value as u32);
        }
        Self {
            tnum,
            smin,
            smax,
            umin,
            umax,
        }
    }

    fn refine_const(self, op: u8, c: u32, taken: bool) -> Option<Self> {
        let eff_op = if taken { op } else { negate_jmp_op(op) };
        if let Some(v) = self.const_value() {
            return eval_cond(eff_op, true, u64::from(v), u64::from(c)).then_some(self);
        }
        let mut smin = self.smin;
        let mut smax = self.smax;
        let mut umin = self.umin;
        let mut umax = self.umax;
        let mut tnum = self.tnum;
        let c64 = u64::from(c);

        match eff_op {
            BPF_JMP_JEQ => {
                if !self.contains(c) {
                    return None;
                }
                return Some(Self::const_val(c));
            }
            BPF_JMP_JNE => {
                if umin == c {
                    umin = umin.checked_add(1)?;
                }
                if umax == c {
                    umax = umax.checked_sub(1)?;
                }
                if smin == c as i32 {
                    smin = smin.checked_add(1)?;
                }
                if smax == c as i32 {
                    smax = smax.checked_sub(1)?;
                }
            }
            BPF_JMP_JGT => umin = umin.max(c.checked_add(1)?),
            BPF_JMP_JGE => umin = umin.max(c),
            BPF_JMP_JLT => umax = umax.min(c.checked_sub(1)?),
            BPF_JMP_JLE => umax = umax.min(c),
            BPF_JMP_JSGT => smin = smin.max((c as i32).checked_add(1)?),
            BPF_JMP_JSGE => smin = smin.max(c as i32),
            BPF_JMP_JSLT => smax = smax.min((c as i32).checked_sub(1)?),
            BPF_JMP_JSLE => smax = smax.min(c as i32),
            BPF_JMP_JSET => {
                if taken {
                    if (tnum.value | tnum.mask) & c64 == 0 {
                        return None;
                    }
                } else {
                    if (tnum.value & c64) != 0 {
                        return None;
                    }
                    tnum = Tnum {
                        value: tnum.value & !c64,
                        mask: tnum.mask & !c64,
                    };
                }
            }
            _ => return Some(self),
        }
        if umin > umax || smin > smax {
            return None;
        }
        let synced = Self::sync(tnum, smin, smax, umin, umax);
        if synced.umin > synced.umax || synced.smin > synced.smax {
            return None;
        }
        Some(synced)
    }

    fn refine(a: Self, b: Self, op: u8, taken: bool) -> Option<(Self, Self)> {
        let eff_op = if taken { op } else { negate_jmp_op(op) };
        if let (Some(va), Some(vb)) = (a.const_value(), b.const_value()) {
            return eval_cond(eff_op, true, u64::from(va), u64::from(vb)).then_some((a, b));
        }
        if let Some(c) = b.const_value() {
            return Some((a.refine_const(op, c, taken)?, b));
        }
        if let Some(c) = a.const_value() {
            return Some((a, b.refine_const(swap_jmp_op(op), c, taken)?));
        }

        let mut a_smin = a.smin;
        let mut a_smax = a.smax;
        let mut a_umin = a.umin;
        let mut a_umax = a.umax;
        let mut a_tnum = a.tnum;

        let mut b_smin = b.smin;
        let mut b_smax = b.smax;
        let mut b_umin = b.umin;
        let mut b_umax = b.umax;
        let mut b_tnum = b.tnum;

        match eff_op {
            BPF_JMP_JEQ => {
                let umin = a_umin.max(b_umin);
                let umax = a_umax.min(b_umax);
                let smin = a_smin.max(b_smin);
                let smax = a_smax.min(b_smax);
                if umin > umax || smin > smax {
                    return None;
                }
                if ((a_tnum.value ^ b_tnum.value) & !(a_tnum.mask | b_tnum.mask)) != 0 {
                    return None;
                }
                let t = a_tnum.intersect(b_tnum);
                let synced = Self::sync(t, smin, smax, umin, umax);
                if synced.umin > synced.umax || synced.smin > synced.smax {
                    return None;
                }
                return Some((synced, synced));
            }
            BPF_JMP_JNE => {}
            BPF_JMP_JGT => {
                a_umin = a_umin.max(b_umin.checked_add(1)?);
                b_umax = b_umax.min(a_umax.checked_sub(1)?);
            }
            BPF_JMP_JGE => {
                a_umin = a_umin.max(b_umin);
                b_umax = b_umax.min(a_umax);
            }
            BPF_JMP_JLT => {
                a_umax = a_umax.min(b_umax.checked_sub(1)?);
                b_umin = b_umin.max(a_umin.checked_add(1)?);
            }
            BPF_JMP_JLE => {
                a_umax = a_umax.min(b_umax);
                b_umin = b_umin.max(a_umin);
            }
            BPF_JMP_JSGT => {
                a_smin = a_smin.max(b_smin.checked_add(1)?);
                b_smax = b_smax.min(a_smax.checked_sub(1)?);
            }
            BPF_JMP_JSGE => {
                a_smin = a_smin.max(b_smin);
                b_smax = b_smax.min(a_smax);
            }
            BPF_JMP_JSLT => {
                a_smax = a_smax.min(b_smax.checked_sub(1)?);
                b_smin = b_smin.max(a_smin.checked_add(1)?);
            }
            BPF_JMP_JSLE => {
                a_smax = a_smax.min(b_smax);
                b_smin = b_smin.max(a_smin);
            }
            BPF_JMP_JSET => {
                if taken {
                    if ((a_tnum.value | a_tnum.mask) & (b_tnum.value | b_tnum.mask)) == 0 {
                        return None;
                    }
                } else {
                    if (a_tnum.value & b_tnum.value) != 0 {
                        return None;
                    }
                    let a_ones = a_tnum.value;
                    let b_ones = b_tnum.value;
                    a_tnum = Tnum {
                        value: a_tnum.value & !b_ones,
                        mask: a_tnum.mask & !b_ones,
                    };
                    b_tnum = Tnum {
                        value: b_tnum.value & !a_ones,
                        mask: b_tnum.mask & !a_ones,
                    };
                }
            }
            _ => return Some((a, b)),
        }

        if a_umin > a_umax || a_smin > a_smax || b_umin > b_umax || b_smin > b_smax {
            return None;
        }
        let na = Self::sync(a_tnum, a_smin, a_smax, a_umin, a_umax);
        let nb = Self::sync(b_tnum, b_smin, b_smax, b_umin, b_umax);
        if na.umin > na.umax || na.smin > na.smax || nb.umin > nb.umax || nb.smin > nb.smax {
            return None;
        }
        Some((na, nb))
    }

    fn project_into(self, orig: BpfBounds) -> Option<BpfBounds> {
        let orig_lo = orig.tnum.cast(4);
        if ((orig_lo.value ^ self.tnum.value) & !(orig_lo.mask | self.tnum.mask)) != 0 {
            return None;
        }
        let hi_val = orig.tnum.value & !0xffff_ffffu64;
        let hi_mask = orig.tnum.mask & !0xffff_ffffu64;
        let lo_t = orig_lo.intersect(self.tnum);
        let new_tnum = Tnum {
            value: hi_val | lo_t.value,
            mask: hi_mask | lo_t.mask,
        };

        let mut new_umin = orig.umin;
        let mut new_umax = orig.umax;
        let mut new_smin = orig.smin;
        let mut new_smax = orig.smax;

        if hi_mask == 0 {
            let lo64 = hi_val | u64::from(self.umin);
            let hi64 = hi_val | u64::from(self.umax);
            new_umin = new_umin.max(lo64);
            new_umax = new_umax.min(hi64);
            // Constant high word implies constant sign bit across [lo64, hi64].
            new_smin = new_smin.max(lo64 as i64);
            new_smax = new_smax.min(hi64 as i64);
        } else if orig.smin >= i64::from(i32::MIN) && orig.smax <= i64::from(i32::MAX) {
            // Every concrete value in `orig` equals its sign-extended low 32 bits.
            new_smin = new_smin.max(i64::from(self.smin));
            new_smax = new_smax.min(i64::from(self.smax));
        }

        if new_umin > new_umax || new_smin > new_smax {
            return None;
        }
        let synced = BpfBounds::sync(new_tnum, new_smin, new_smax, new_umin, new_umax);
        if synced.umin > synced.umax || synced.smin > synced.smax {
            return None;
        }
        Some(synced)
    }
}

const fn negate_jmp_op(op: u8) -> u8 {
    match op {
        BPF_JMP_JEQ => BPF_JMP_JNE,
        BPF_JMP_JNE => BPF_JMP_JEQ,
        BPF_JMP_JGT => BPF_JMP_JLE,
        BPF_JMP_JLE => BPF_JMP_JGT,
        BPF_JMP_JGE => BPF_JMP_JLT,
        BPF_JMP_JLT => BPF_JMP_JGE,
        BPF_JMP_JSGT => BPF_JMP_JSLE,
        BPF_JMP_JSLE => BPF_JMP_JSGT,
        BPF_JMP_JSGE => BPF_JMP_JSLT,
        BPF_JMP_JSLT => BPF_JMP_JSGE,
        other => other,
    }
}

const fn swap_jmp_op(op: u8) -> u8 {
    match op {
        BPF_JMP_JGT => BPF_JMP_JLT,
        BPF_JMP_JLT => BPF_JMP_JGT,
        BPF_JMP_JGE => BPF_JMP_JLE,
        BPF_JMP_JLE => BPF_JMP_JGE,
        BPF_JMP_JSGT => BPF_JMP_JSLT,
        BPF_JMP_JSLT => BPF_JMP_JSGT,
        BPF_JMP_JSGE => BPF_JMP_JSLE,
        BPF_JMP_JSLE => BPF_JMP_JSGE,
        other => other,
    }
}

/// Evaluates an RFC 9669 64-bit ALU op.
#[must_use]
pub fn eval_alu64(op: u8, off: i16, dst: u64, src: u64) -> u64 {
    match op {
        BPF_OP_ADD => dst.wrapping_add(src),
        BPF_OP_SUB => dst.wrapping_sub(src),
        BPF_OP_MUL => dst.wrapping_mul(src),
        BPF_OP_DIV => {
            if src == 0 {
                0
            } else if off == 1 {
                let a = dst as i64;
                let b = src as i64;
                if a == i64::MIN && b == -1 {
                    1u64 << 63
                } else {
                    (a / b) as u64
                }
            } else {
                dst / src
            }
        }
        BPF_OP_MOD => {
            if src == 0 {
                dst
            } else if off == 1 {
                let a = dst as i64;
                let b = src as i64;
                if a == i64::MIN && b == -1 {
                    0
                } else {
                    (a % b) as u64
                }
            } else {
                dst % src
            }
        }
        BPF_OP_OR => dst | src,
        BPF_OP_AND => dst & src,
        BPF_OP_LSH => dst << (src & 63),
        BPF_OP_RSH => dst >> (src & 63),
        BPF_OP_ARSH => ((dst as i64) >> (src & 63)) as u64,
        BPF_OP_XOR => dst ^ src,
        BPF_OP_MOV => match off {
            8 => (src as i8) as i64 as u64,
            16 => (src as i16) as i64 as u64,
            32 => (src as i32) as i64 as u64,
            _ => src,
        },
        BPF_OP_NEG => (dst as i64).wrapping_neg() as u64,
        _ => 0,
    }
}

/// Evaluates an RFC 9669 32-bit ALU op.
#[must_use]
pub fn eval_alu32(op: u8, off: i16, dst: u32, src: u32) -> u32 {
    match op {
        BPF_OP_ADD => dst.wrapping_add(src),
        BPF_OP_SUB => dst.wrapping_sub(src),
        BPF_OP_MUL => dst.wrapping_mul(src),
        BPF_OP_DIV => {
            if src == 0 {
                0
            } else if off == 1 {
                let a = dst as i32;
                let b = src as i32;
                if a == i32::MIN && b == -1 {
                    1u32 << 31
                } else {
                    (a / b) as u32
                }
            } else {
                dst / src
            }
        }
        BPF_OP_MOD => {
            if src == 0 {
                dst
            } else if off == 1 {
                let a = dst as i32;
                let b = src as i32;
                if a == i32::MIN && b == -1 {
                    0
                } else {
                    (a % b) as u32
                }
            } else {
                dst % src
            }
        }
        BPF_OP_OR => dst | src,
        BPF_OP_AND => dst & src,
        BPF_OP_LSH => dst << (src & 31),
        BPF_OP_RSH => dst >> (src & 31),
        BPF_OP_ARSH => ((dst as i32) >> (src & 31)) as u32,
        BPF_OP_XOR => dst ^ src,
        BPF_OP_MOV => match off {
            8 => (src as i8) as i32 as u32,
            16 => (src as i16) as i32 as u32,
            _ => src,
        },
        BPF_OP_NEG => (dst as i32).wrapping_neg() as u32,
        _ => 0,
    }
}

/// Evaluates an RFC 9669 byte-swap (`BPF_END`).
#[must_use]
pub fn eval_byte_swap(v: u64, width: i32, swap: bool) -> u64 {
    match width {
        16 => {
            let x = v as u16;
            u64::from(if swap { x.swap_bytes() } else { x })
        }
        32 => {
            let x = v as u32;
            u64::from(if swap { x.swap_bytes() } else { x })
        }
        _ => {
            if swap {
                v.swap_bytes()
            } else {
                v
            }
        }
    }
}

/// Evaluates an RFC 9669 jump condition.
#[must_use]
pub fn eval_cond(op: u8, is32: bool, mut lhs: u64, mut rhs: u64) -> bool {
    if is32 {
        lhs = u64::from(lhs as u32);
        rhs = u64::from(rhs as u32);
        match op {
            BPF_JMP_JSGT => return (lhs as i32) > (rhs as i32),
            BPF_JMP_JSGE => return (lhs as i32) >= (rhs as i32),
            BPF_JMP_JSLT => return (lhs as i32) < (rhs as i32),
            BPF_JMP_JSLE => return (lhs as i32) <= (rhs as i32),
            _ => {}
        }
    }
    match op {
        BPF_JMP_JEQ => lhs == rhs,
        BPF_JMP_JNE => lhs != rhs,
        BPF_JMP_JGT => lhs > rhs,
        BPF_JMP_JGE => lhs >= rhs,
        BPF_JMP_JLT => lhs < rhs,
        BPF_JMP_JLE => lhs <= rhs,
        BPF_JMP_JSET => (lhs & rhs) != 0,
        BPF_JMP_JSGT => (lhs as i64) > (rhs as i64),
        BPF_JMP_JSGE => (lhs as i64) >= (rhs as i64),
        BPF_JMP_JSLT => (lhs as i64) < (rhs as i64),
        BPF_JMP_JSLE => (lhs as i64) <= (rhs as i64),
        _ => false,
    }
}

// ============================================================================
// Static Structural Verifier
// ============================================================================

/// Statically verifies a bare RFC 9669 instruction byte stream (structural +
/// path-sensitive data-flow verification).
pub fn verify_bpf(code: &[u8]) -> Result<(), EmuError> {
    let insns = decode_bpf(code)?;
    verify_bpf_insns(&insns, &BpfEnv::default())
}

/// Statically verifies decoded eBPF instructions against `env` (runs both
/// structural verification and path-sensitive abstract interpretation).
pub fn verify_bpf_insns(insns: &[BpfInsn], env: &BpfEnv) -> Result<(), EmuError> {
    verify_bpf_structural(insns, env)?;
    verify_bpf_paths(insns, env)
}

/// Runs only the structural verifier (opcodes, registers, `r10`, `LDDW`,
/// intra-subprog jumps, CFG reachability, call-graph frame & stack depth,
/// helper prototypes & GPL license).
pub fn verify_bpf_structural(insns: &[BpfInsn], env: &BpfEnv) -> Result<(), EmuError> {
    let n = insns.len();
    if n == 0 {
        return Err(EmuError::bpf_verify("empty program"));
    }
    if n > BPF_MAX_INSNS {
        return Err(EmuError::bpf_verify(format!(
            "program has {n} instructions (limit {BPF_MAX_INSNS})"
        )));
    }
    let mut valid_pc = vec![false; n];
    let mut i = 0usize;
    while i < n {
        valid_pc[i] = true;
        if insns[i].op == BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM {
            if i + 1 >= n {
                return Err(EmuError::bpf_verify(format!("pc {i}: truncated LDDW")));
            }
            let second = insns[i + 1];
            if second.op != 0 || second.dst != 0 || second.src != 0 || second.off != 0 {
                return Err(EmuError::bpf_verify(format!(
                    "pc {}: malformed LDDW second word",
                    i + 1
                )));
            }
            i += 2;
            continue;
        }
        i += 1;
    }

    let subprogs = bpf_subprog_starts(insns);
    let sub_of = |pc: usize| -> usize {
        match subprogs.binary_search(&pc) {
            Ok(idx) => idx,
            Err(idx) => idx.saturating_sub(1),
        }
    };

    for &s in &subprogs {
        if s >= n || !valid_pc[s] {
            return Err(EmuError::bpf_verify(format!(
                "call target {s} out of bounds"
            )));
        }
    }

    for pc in 0..n {
        if !valid_pc[pc] {
            continue;
        }
        let insn = insns[pc];
        if insn.dst > 10 || insn.src > 10 {
            return Err(EmuError::bpf_verify(format!(
                "pc {pc}: register out of range (dst=r{} src=r{})",
                insn.dst, insn.src
            )));
        }
        let cls = insn.op & BPF_CLASS_MASK;
        let mut writes_dst = false;
        match cls {
            BPF_CLS_LD => {
                if insn.op != BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM {
                    return Err(EmuError::bpf_verify(format!(
                        "pc {pc}: unsupported LD opcode {:#04x}",
                        insn.op
                    )));
                }
                match insn.src {
                    0 => {}
                    BPF_PSEUDO_MAP_FD => {
                        if insn.imm < 0 || (insn.imm as usize) >= env.maps.len() {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: lddw of map {}; the program has {}",
                                insn.imm,
                                env.maps.len()
                            )));
                        }
                    }
                    other => {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: lddw pseudo source {other}"
                        )));
                    }
                }
                writes_dst = true;
            }
            BPF_CLS_LDX => {
                let mode = insn.op & 0xe0;
                let sz = insn.op & 0x18;
                let valid_mode =
                    mode == BPF_MODE_MEM || (mode == BPF_MODE_MEMSX && sz != BPF_SIZE_DW);
                if !valid_mode {
                    return Err(EmuError::bpf_verify(format!(
                        "pc {pc}: unsupported LDX mode {:#04x}",
                        insn.op
                    )));
                }
                if insn.src == 10 {
                    check_stack_offset(pc, i64::from(insn.off), bpf_access_size(insn.op))?;
                }
                writes_dst = true;
            }
            BPF_CLS_ST | BPF_CLS_STX => {
                let mode = insn.op & 0xe0;
                if mode == BPF_MODE_MEM {
                    // OK
                } else if mode == BPF_MODE_ATOMIC && cls == BPF_CLS_STX {
                    let sz = insn.op & 0x18;
                    if sz != BPF_SIZE_W && sz != BPF_SIZE_DW {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: atomic access of size {}",
                            bpf_access_size(insn.op)
                        )));
                    }
                    let op_a = insn.imm;
                    let valid_atomic = matches!(
                        op_a,
                        0x00 | 0x40
                            | 0x50
                            | 0xa0
                            | 0x01
                            | 0x41
                            | 0x51
                            | 0xa1
                            | BPF_ATOMIC_XCHG
                            | BPF_ATOMIC_CMPXCHG
                    );
                    if !valid_atomic {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: atomic operation {op_a:#x}"
                        )));
                    }
                } else {
                    return Err(EmuError::bpf_verify(format!(
                        "pc {pc}: unsupported store mode {:#04x}",
                        insn.op
                    )));
                }
                if insn.dst == 10 {
                    check_stack_offset(pc, i64::from(insn.off), bpf_access_size(insn.op))?;
                }
                if cls == BPF_CLS_ST && insn.src != 0 {
                    return Err(EmuError::bpf_verify(format!(
                        "pc {pc}: ST with a source register"
                    )));
                }
            }
            BPF_CLS_ALU | BPF_CLS_ALU64 => {
                writes_dst = true;
                match insn.op & 0xf0 {
                    BPF_OP_ADD | BPF_OP_SUB | BPF_OP_MUL | BPF_OP_OR | BPF_OP_AND | BPF_OP_LSH
                    | BPF_OP_RSH | BPF_OP_XOR | BPF_OP_ARSH => {
                        if insn.off != 0 {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: unexpected ALU offset {}",
                                insn.off
                            )));
                        }
                    }
                    BPF_OP_MOV => {
                        let is_reg = (insn.op & BPF_SRC_X) != 0;
                        let valid_off = insn.off == 0
                            || (is_reg && matches!(insn.off, 8 | 16 | 32));
                        if !valid_off {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: invalid MOV offset {}",
                                insn.off
                            )));
                        }
                    }
                    BPF_OP_NEG => {
                        if insn.op & BPF_SRC_X != 0 || insn.off != 0 {
                            return Err(EmuError::bpf_verify(format!("pc {pc}: malformed NEG")));
                        }
                    }
                    BPF_OP_DIV | BPF_OP_MOD => {
                        if insn.off != 0 && insn.off != 1 {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: invalid DIV/MOD offset {}",
                                insn.off
                            )));
                        }
                    }
                    BPF_OP_END => {
                        if !matches!(insn.imm, 16 | 32 | 64)
                            || (cls == BPF_CLS_ALU64 && (insn.op & BPF_SRC_X) != 0)
                        {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: byte swap of {} bits",
                                insn.imm
                            )));
                        }
                    }
                    other => {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: unsupported ALU op {other:#04x}"
                        )));
                    }
                }
            }
            BPF_CLS_JMP | BPF_CLS_JMP32 => match insn.op & 0xf0 {
                BPF_JMP_EXIT => {
                    if cls != BPF_CLS_JMP
                        || insn.dst != 0
                        || insn.src != 0
                        || insn.off != 0
                        || insn.imm != 0
                    {
                        return Err(EmuError::bpf_verify(format!("pc {pc}: malformed EXIT")));
                    }
                }
                BPF_JMP_CALL => {
                    if cls != BPF_CLS_JMP {
                        return Err(EmuError::bpf_verify(format!("pc {pc}: JMP32 call")));
                    }
                    if insn.src == BPF_PSEUDO_CALL_SRC {
                        let target = (pc as isize) + 1 + (insn.imm as isize);
                        if target < 0 || (target as usize) >= n || !valid_pc[target as usize] {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: call target {target} out of bounds"
                            )));
                        }
                    } else if insn.src != 0 {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: call kind {} (kfuncs are not modeled)",
                            insn.src
                        )));
                    } else {
                        let Some(h) = lookup_helper(insn.imm) else {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: unknown helper function {}",
                                insn.imm
                            )));
                        };
                        if let Some(allowed) = h.allowed_contexts
                            && !allowed.contains(&env.ctx)
                        {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: {} is not available to this program type",
                                h.name
                            )));
                        }
                        if h.gpl_only && !env.gpl {
                            return Err(EmuError::bpf_verify(format!(
                                "pc {pc}: {} is GPL-only; the license is not GPL-compatible",
                                h.name
                            )));
                        }
                    }
                }
                BPF_JMP_JA | BPF_JMP_JEQ | BPF_JMP_JGT | BPF_JMP_JGE | BPF_JMP_JSET
                | BPF_JMP_JNE | BPF_JMP_JSGT | BPF_JMP_JSGE | BPF_JMP_JLT | BPF_JMP_JLE
                | BPF_JMP_JSLT | BPF_JMP_JSLE => {
                    let op = insn.op & 0xf0;
                    let target = if op == BPF_JMP_JA {
                        if cls == BPF_CLS_JMP {
                            if (insn.op & BPF_SRC_X) != 0
                                || insn.imm != 0
                                || insn.dst != 0
                                || insn.src != 0
                            {
                                return Err(EmuError::bpf_verify(format!(
                                    "pc {pc}: malformed JA"
                                )));
                            }
                            (pc as isize) + 1 + (insn.off as isize)
                        } else {
                            if (insn.op & BPF_SRC_X) != 0
                                || insn.off != 0
                                || insn.dst != 0
                                || insn.src != 0
                            {
                                return Err(EmuError::bpf_verify(format!(
                                    "pc {pc}: malformed JA32"
                                )));
                            }
                            (pc as isize) + 1 + (insn.imm as isize)
                        }
                    } else {
                        (pc as isize) + 1 + (insn.off as isize)
                    };
                    if target < 0 || (target as usize) >= n || !valid_pc[target as usize] {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: jump target {target} out of bounds"
                        )));
                    }
                    if sub_of(target as usize) != sub_of(pc) {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {pc}: jump out of range from insn {pc} to {target}"
                        )));
                    }
                }
                other => {
                    return Err(EmuError::bpf_verify(format!(
                        "pc {pc}: unsupported JMP op {other:#04x}"
                    )));
                }
            },
            _ => {
                return Err(EmuError::bpf_verify(format!(
                    "pc {pc}: unsupported opcode {:#04x}",
                    insn.op
                )));
            }
        }
        if writes_dst && insn.dst == 10 {
            return Err(EmuError::bpf_verify(format!(
                "pc {pc}: write to read-only r10"
            )));
        }
    }

    // Every subprogram must end with EXIT or JA.
    for (idx, &start) in subprogs.iter().enumerate() {
        let end = if idx + 1 < subprogs.len() {
            subprogs[idx + 1]
        } else {
            n
        };
        let mut last = end - 1;
        if last > start && !valid_pc[last] {
            last -= 1;
        }
        let op = insns[last].op;
        if op != BPF_CLS_JMP | BPF_JMP_EXIT
            && op != BPF_CLS_JMP | BPF_JMP_JA
            && op != BPF_CLS_JMP32 | BPF_JMP_JA
        {
            return Err(EmuError::bpf_verify(format!(
                "pc {last}: subprogram {start} falls off its end without EXIT or JA"
            )));
        }
    }

    check_bpf_reachable(insns, &valid_pc)?;
    check_bpf_subprograms(insns, &valid_pc, &subprogs)
}

fn check_stack_offset(pc: usize, off: i64, sz: usize) -> Result<(), EmuError> {
    let sz_i = sz as i64;
    if off >= 0 || off < -(BPF_STACK_BYTES as i64) || off + sz_i > 0 {
        return Err(EmuError::bpf_verify(format!(
            "pc {pc}: stack access [{off}..{}) outside [-{BPF_STACK_BYTES}, 0)",
            off + sz_i
        )));
    }
    if off % sz_i != 0 {
        return Err(EmuError::bpf_verify(format!(
            "pc {pc}: unaligned {sz}-byte stack access at {off}"
        )));
    }
    Ok(())
}

fn check_bpf_reachable(insns: &[BpfInsn], valid_pc: &[bool]) -> Result<(), EmuError> {
    let mut seen = vec![false; insns.len()];
    let mut work = vec![0usize];
    while let Some(pc) = work.pop() {
        if pc >= insns.len() || seen[pc] {
            continue;
        }
        seen[pc] = true;
        let insn = insns[pc];
        let next = if insn.op == BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM {
            pc + 2
        } else {
            pc + 1
        };
        let cls = insn.op & BPF_CLASS_MASK;
        let op = insn.op & 0xf0;
        if cls != BPF_CLS_JMP && cls != BPF_CLS_JMP32 {
            work.push(next);
        } else if op == BPF_JMP_EXIT {
            // terminal
        } else if op == BPF_JMP_JA {
            let delta = if cls == BPF_CLS_JMP32 {
                insn.imm as isize
            } else {
                insn.off as isize
            };
            work.push(((pc as isize) + 1 + delta) as usize);
        } else if op == BPF_JMP_CALL {
            work.push(next);
            if insn.src == BPF_PSEUDO_CALL_SRC {
                work.push(((pc as isize) + 1 + (insn.imm as isize)) as usize);
            }
        } else {
            work.push(next);
            work.push(((pc as isize) + 1 + (insn.off as isize)) as usize);
        }
    }
    for pc in 0..insns.len() {
        if valid_pc[pc] && !seen[pc] {
            return Err(EmuError::bpf_verify(format!("unreachable insn {pc}")));
        }
    }
    Ok(())
}

fn check_bpf_subprograms(
    insns: &[BpfInsn],
    valid_pc: &[bool],
    starts: &[usize],
) -> Result<(), EmuError> {
    let m = starts.len();
    let mut frame_sz = vec![0usize; m];
    let mut callees = vec![Vec::<usize>::new(); m];

    for (s, &start) in starts.iter().enumerate() {
        let end = if s + 1 < m { starts[s + 1] } else { insns.len() };
        let mut depth = 1usize;
        for pc in start..end {
            if !valid_pc[pc] {
                continue;
            }
            let insn = insns[pc];
            let cls = insn.op & BPF_CLASS_MASK;
            if (cls == BPF_CLS_LDX && insn.src == 10)
                || ((cls == BPF_CLS_STX || cls == BPF_CLS_ST) && insn.dst == 10)
            {
                depth = depth.max((-i64::from(insn.off)) as usize);
            } else if insn.op == BPF_CLS_JMP | BPF_JMP_CALL && insn.src == BPF_PSEUDO_CALL_SRC {
                let target = ((pc as isize) + 1 + (insn.imm as isize)) as usize;
                let t = starts.binary_search(&target).unwrap();
                callees[s].push(t);
            }
        }
        frame_sz[s] = depth.div_ceil(BPF_FRAME_ROUND) * BPF_FRAME_ROUND;
    }

    let mut state = vec![0u8; m]; // 0=unseen, 1=active, 2=finished
    let mut frames = vec![0usize; m];
    let mut stack = vec![0usize; m];

    fn visit(
        s: usize,
        starts: &[usize],
        callees: &[Vec<usize>],
        frame_sz: &[usize],
        state: &mut [u8],
        frames: &mut [usize],
        stack: &mut [usize],
    ) -> Result<(), EmuError> {
        match state[s] {
            1 => {
                return Err(EmuError::bpf_verify(format!(
                    "pc {}: recursive call into its own call chain",
                    starts[s]
                )));
            }
            2 => return Ok(()),
            _ => {}
        }
        state[s] = 1;
        for &t in &callees[s] {
            visit(t, starts, callees, frame_sz, state, frames, stack)?;
            frames[s] = frames[s].max(frames[t]);
            stack[s] = stack[s].max(stack[t]);
        }
        state[s] = 2;
        frames[s] += 1;
        stack[s] += frame_sz[s];
        Ok(())
    }

    visit(0, starts, &callees, &frame_sz, &mut state, &mut frames, &mut stack)?;
    if frames[0] > BPF_MAX_FRAMES {
        return Err(EmuError::bpf_verify(format!(
            "a call chain is {} frames deep, more than {BPF_MAX_FRAMES}",
            frames[0]
        )));
    }
    if stack[0] > BPF_STACK_BYTES {
        return Err(EmuError::bpf_verify(format!(
            "a call chain needs {} bytes of stack, more than {BPF_STACK_BYTES}",
            stack[0]
        )));
    }
    Ok(())
}

// ============================================================================
// Static Path-Sensitive Abstract Interpreter
// ============================================================================

/// Abstract verifier register type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegType {
    Uninit,
    Scalar,
    Ctx,
    Stack,
    Pkt,
    PktEnd,
    Map,
    MapValue,
    MapValueOrNull,
}

impl RegType {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Uninit => "uninitialized",
            Self::Scalar => "scalar",
            Self::Ctx => "ctx",
            Self::Stack => "fp",
            Self::Pkt => "pkt",
            Self::PktEnd => "pkt_end",
            Self::Map => "map_ptr",
            Self::MapValue => "map_value",
            Self::MapValueOrNull => "map_value_or_null",
        }
    }

    #[must_use]
    pub const fn is_pointer(self) -> bool {
        !matches!(self, Self::Uninit | Self::Scalar)
    }

    #[must_use]
    pub const fn is_movable(self) -> bool {
        matches!(self, Self::Stack | Self::Pkt | Self::MapValue)
    }
}

/// Abstract register or spilled stack slot value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AbsVal {
    kind: RegType,
    bounds: BpfBounds,
    /// Frame index (`Stack`), map index (`Map`, `MapValue`, `MapValueOrNull`), or `pkt_id` (`Pkt`).
    ref_id: usize,
    /// Distinct ID tying copies of one `map_lookup_elem` result for null-check refinement.
    null_id: u32,
}

impl AbsVal {
    const fn uninit() -> Self {
        Self {
            kind: RegType::Uninit,
            bounds: BpfBounds::const_val(0),
            ref_id: 0,
            null_id: 0,
        }
    }

    const fn scalar(bounds: BpfBounds) -> Self {
        Self {
            kind: RegType::Scalar,
            bounds,
            ref_id: 0,
            null_id: 0,
        }
    }

    const fn const_scalar(v: u64) -> Self {
        Self::scalar(BpfBounds::const_val(v))
    }

    const fn stack_ptr(frame: usize) -> Self {
        Self {
            kind: RegType::Stack,
            bounds: BpfBounds::const_val(0),
            ref_id: frame,
            null_id: 0,
        }
    }

    const fn ctx_ptr() -> Self {
        Self {
            kind: RegType::Ctx,
            bounds: BpfBounds::const_val(0),
            ref_id: 0,
            null_id: 0,
        }
    }

    const fn pkt_ptr(pkt_id: usize) -> Self {
        Self {
            kind: RegType::Pkt,
            bounds: BpfBounds::const_val(0),
            ref_id: pkt_id,
            null_id: 0,
        }
    }

    const fn pkt_end() -> Self {
        Self {
            kind: RegType::PktEnd,
            bounds: BpfBounds::const_val(0),
            ref_id: 0,
            null_id: 0,
        }
    }

    const fn map_ptr(map_idx: usize) -> Self {
        Self {
            kind: RegType::Map,
            bounds: BpfBounds::const_val(0),
            ref_id: map_idx,
            null_id: 0,
        }
    }

    const fn map_value_or_null(map_idx: usize, null_id: u32) -> Self {
        Self {
            kind: RegType::MapValueOrNull,
            bounds: BpfBounds::const_val(0),
            ref_id: map_idx,
            null_id,
        }
    }

    fn subsumes(&self, other: &Self) -> bool {
        if self.kind == RegType::Uninit {
            // An uninitialized register is LESS safe (more restrictive) than an initialized one,
            // so `self` subsumes `other` only if both are uninit.
            return other.kind == RegType::Uninit;
        }
        if self.kind != other.kind || self.ref_id != other.ref_id {
            return false;
        }
        if self.kind == RegType::MapValueOrNull && self.null_id != other.null_id {
            return false;
        }
        self.bounds.subsumes(&other.bounds)
    }
}

#[derive(Debug, Clone)]
struct AbsFrame {
    ret_pc: usize,
    saved: [AbsVal; 4], // r6..r9
    init: [bool; BPF_STACK_BYTES],
    spill: [AbsVal; BPF_STACK_BYTES / 8],
}

impl AbsFrame {
    fn new(ret_pc: usize) -> Self {
        Self {
            ret_pc,
            saved: [AbsVal::uninit(); 4],
            init: [false; BPF_STACK_BYTES],
            spill: [AbsVal::uninit(); BPF_STACK_BYTES / 8],
        }
    }

    /// `self` subsumes `other` (i.e. `self` is at least as conservative as `other`):
    /// every byte initialized in `self` is also initialized in `other`, and spilled
    /// slots match or are more general.
    fn subsumes(&self, other: &Self) -> bool {
        if self.ret_pc != other.ret_pc {
            return false;
        }
        for i in 0..4 {
            if !self.saved[i].subsumes(&other.saved[i]) {
                return false;
            }
        }
        for i in 0..BPF_STACK_BYTES {
            if self.init[i] && !other.init[i] {
                return false;
            }
        }
        for i in 0..(BPF_STACK_BYTES / 8) {
            match (self.spill[i].kind, other.spill[i].kind) {
                (RegType::Uninit, other_k) if !other_k.is_pointer() => {}
                _ => {
                    if !self.spill[i].subsumes(&other.spill[i]) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
struct AbsState {
    pc: usize,
    regs: [AbsVal; 11],
    frames: Vec<AbsFrame>,
    /// Proven packet length per `pkt_id` (`0` = base `data`).
    pkt_ranges: Vec<i64>,
    next_null_id: u32,
}

impl AbsState {
    fn initial(ctx: BpfContext) -> Self {
        let mut regs = [AbsVal::uninit(); 11];
        regs[10] = AbsVal::stack_ptr(0);
        match ctx {
            BpfContext::None => {
                for r in &mut regs[1..=5] {
                    *r = AbsVal::scalar(BpfBounds::unknown());
                }
            }
            BpfContext::Xdp | BpfContext::Socket | BpfContext::Kprobe | BpfContext::Tracepoint => {
                regs[1] = AbsVal::ctx_ptr();
            }
        }
        Self {
            pc: 0,
            regs,
            frames: vec![AbsFrame::new(0)],
            pkt_ranges: vec![0],
            next_null_id: 1,
        }
    }

    fn subsumes(&self, other: &Self) -> bool {
        self.subsumes_live(other, 0x07ff)
    }

    fn subsumes_live(&self, other: &Self, live_mask: u16) -> bool {
        if self.pc != other.pc || self.frames.len() != other.frames.len() {
            return false;
        }
        for i in 0..11 {
            if (live_mask & (1u16 << i)) != 0 && !self.regs[i].subsumes(&other.regs[i]) {
                return false;
            }
        }
        for (a, b) in self.frames.iter().zip(other.frames.iter()) {
            if !a.subsumes(b) {
                return false;
            }
        }
        for (id, &r) in self.pkt_ranges.iter().enumerate() {
            let other_r = other.pkt_ranges.get(id).copied().unwrap_or(0);
            if r > other_r {
                return false;
            }
        }
        true
    }

    fn canonicalize_dead_pkt_ranges(&mut self) {
        if self.pkt_ranges.iter().all(|&r| r == 0) {
            return;
        }
        let mut live = vec![false; self.pkt_ranges.len()];
        let mut mark = |v: &AbsVal| {
            if v.kind == RegType::Pkt && v.ref_id < live.len() {
                live[v.ref_id] = true;
            }
        };
        for r in &self.regs {
            mark(r);
        }
        for f in &self.frames {
            for s in &f.saved {
                mark(s);
            }
            for s in &f.spill {
                mark(s);
            }
        }
        for (id, r) in self.pkt_ranges.iter_mut().enumerate() {
            if !live[id] {
                *r = 0;
            }
        }
    }

    fn read_reg(&self, r: u8) -> Result<AbsVal, EmuError> {
        let v = self.regs[r as usize];
        if v.kind == RegType::Uninit {
            return Err(EmuError::bpf_verify(format!("R{r} !read_ok")));
        }
        Ok(v)
    }

    fn mark_null(&mut self, null_id: u32, is_null: bool) {
        let conv = |v: &mut AbsVal| {
            if v.kind != RegType::MapValueOrNull || v.null_id != null_id {
                return;
            }
            if is_null {
                *v = AbsVal::const_scalar(0);
            } else {
                v.kind = RegType::MapValue;
                v.null_id = 0;
            }
        };
        for r in &mut self.regs {
            conv(r);
        }
        for f in &mut self.frames {
            for s in &mut f.spill {
                conv(s);
            }
            for s in &mut f.saved {
                conv(s);
            }
        }
    }
}

const MAX_ACTIVE_LOOP_ITERS: usize = 4096;
const MAX_VERIFY_STATES: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RankVar {
    Reg(u8),
    Spill { frame: usize, slot: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RankDir {
    LtU,
    GtU,
    LtS,
    GtS,
}

const REL_EQ: u8 = 1 << 0;
const REL_LT_U: u8 = 1 << 1;
const REL_GT_U: u8 = 1 << 2;
const REL_LT_S: u8 = 1 << 3;
const REL_GT_S: u8 = 1 << 4;

struct DfsFrame {
    state: AbsState,
    children: Vec<AbsState>,
    /// Shallowest active DFS stack index that this subtree pruned against via
    /// well-founded loop induction (if any). A state is promoted to `verified_safe`
    /// only when it has no dependency on any still-active proper ancestor.
    dep_depth: Option<usize>,
    /// Consistent ranking measures agreed upon by all back-edges pruned against
    /// this active ancestor.
    ranking: Option<Vec<(RankVar, RankDir)>>,
}

/// Checks whether any scalar register or spilled scalar slot at `path[0]` strictly
/// changes monotonically without wrapping along the exact DFS path `path` to `end_state`.
fn find_strict_ranking_measures(
    path: &[DfsFrame],
    end_state: &AbsState,
    insns: &[BpfInsn],
) -> Vec<(RankVar, RankDir)> {
    let anc = &path[0].state;
    let mut candidates = Vec::new();

    let mut vars = Vec::new();
    for r in 0..10u8 {
        if anc.regs[r as usize].kind == RegType::Scalar
            && end_state.regs[r as usize].kind == RegType::Scalar
        {
            vars.push(RankVar::Reg(r));
        }
    }
    let top_frame = anc.frames.len() - 1;
    if top_frame < end_state.frames.len() {
        for slot in 0..(BPF_STACK_BYTES / 8) {
            if anc.frames[top_frame].spill[slot].kind == RegType::Scalar
                && end_state.frames[top_frame].spill[slot].kind == RegType::Scalar
            {
                vars.push(RankVar::Spill {
                    frame: top_frame,
                    slot,
                });
            }
        }
    }

    for var in vars {
        let end_rel = eval_path_rel(path, var, insns);
        if (end_rel & REL_LT_U) != 0 {
            candidates.push((var, RankDir::LtU));
        }
        if (end_rel & REL_GT_U) != 0 {
            candidates.push((var, RankDir::GtU));
        }
        if (end_rel & REL_LT_S) != 0 {
            candidates.push((var, RankDir::LtS));
        }
        if (end_rel & REL_GT_S) != 0 {
            candidates.push((var, RankDir::GtS));
        }
    }
    candidates
}

fn eval_path_rel(path: &[DfsFrame], target: RankVar, insns: &[BpfInsn]) -> u8 {
    let anc = &path[0].state;
    let mut rel = [0u8; 10];
    let mut saved_rels: Vec<[u8; 4]> = vec![[0u8; 4]; anc.frames.len()];
    let mut spill_rels: Vec<[u8; BPF_STACK_BYTES / 8]> =
        vec![[0u8; BPF_STACK_BYTES / 8]; anc.frames.len()];

    match target {
        RankVar::Reg(r) => rel[r as usize] = REL_EQ,
        RankVar::Spill { frame, slot } => spill_rels[frame][slot] = REL_EQ,
    }

    for frame in path {
        let st = &frame.state;
        let insn = insns[st.pc];
        let cls = insn.op & BPF_CLASS_MASK;
        match cls {
            BPF_CLS_LD => {
                if insn.dst < 10 {
                    rel[insn.dst as usize] = 0;
                }
            }
            BPF_CLS_LDX => {
                let mut new_rel = 0u8;
                let base = st.regs[insn.src as usize];
                let sz = bpf_access_size(insn.op);
                let is_memsx = (insn.op & 0xe0) == BPF_MODE_MEMSX;
                if !is_memsx && base.kind == RegType::Stack && base.bounds.is_const() && sz == 8 {
                    let at = (base.bounds.smin + i64::from(insn.off) + BPF_STACK_BYTES as i64)
                        as usize;
                    if at.is_multiple_of(8) && base.ref_id < spill_rels.len() {
                        new_rel = spill_rels[base.ref_id][at / 8];
                    }
                }
                if insn.dst < 10 {
                    rel[insn.dst as usize] = new_rel;
                }
            }
            BPF_CLS_ST | BPF_CLS_STX => {
                let base = st.regs[insn.dst as usize];
                if base.kind == RegType::Stack && base.ref_id < spill_rels.len() {
                    let sz = bpf_access_size(insn.op);
                    let is_atomic = (insn.op & 0xe0) == BPF_MODE_ATOMIC;
                    if !is_atomic && base.bounds.is_const() {
                        let at = (base.bounds.smin + i64::from(insn.off) + BPF_STACK_BYTES as i64)
                            as usize;
                        spill_rels[base.ref_id][(at / 8)..=((at + sz - 1) / 8)].fill(0);
                        if cls == BPF_CLS_STX && sz == 8 && at.is_multiple_of(8) && insn.src < 10 {
                            spill_rels[base.ref_id][at / 8] = rel[insn.src as usize];
                        }
                    } else {
                        let from = (base.bounds.smin
                            + i64::from(insn.off)
                            + BPF_STACK_BYTES as i64)
                            .max(0) as usize;
                        let to = (base.bounds.smax
                            + i64::from(insn.off)
                            + sz as i64
                            + BPF_STACK_BYTES as i64)
                            .clamp(0, BPF_STACK_BYTES as i64) as usize;
                        if from < to {
                            spill_rels[base.ref_id][(from / 8)..=((to - 1) / 8)].fill(0);
                        }
                    }
                }
                if (insn.op & 0xe0) == BPF_MODE_ATOMIC {
                    if insn.imm == BPF_ATOMIC_CMPXCHG {
                        rel[0] = 0;
                    } else if (insn.imm & BPF_ATOMIC_FETCH) != 0 && insn.src < 10 {
                        rel[insn.src as usize] = 0;
                    }
                }
            }
            BPF_CLS_ALU | BPF_CLS_ALU64 => {
                if insn.dst >= 10 {
                    continue;
                }
                let is64 = cls == BPF_CLS_ALU64;
                let op = insn.op & 0xf0;
                let is_reg = (insn.op & BPF_SRC_X) != 0;
                let dst_idx = insn.dst as usize;
                let dst_v = st.regs[dst_idx];
                let src_v = if is_reg && op != BPF_OP_END && op != BPF_OP_NEG {
                    st.regs[insn.src as usize]
                } else {
                    AbsVal::const_scalar(i64::from(insn.imm) as u64)
                };

                if op == BPF_OP_MOV {
                    rel[dst_idx] = if is_reg && insn.off == 0 && insn.src < 10 {
                        if is64 || src_v.bounds.umax <= u32::MAX as u64 {
                            rel[insn.src as usize]
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    continue;
                }

                if dst_v.kind != RegType::Scalar || src_v.kind != RegType::Scalar {
                    rel[dst_idx] = 0;
                    continue;
                }

                let r = rel[dst_idx];
                if r == 0 {
                    continue;
                }
                let dst_b = dst_v.bounds;
                let src_b = src_v.bounds;
                let mut next_r = 0u8;

                if is64 {
                    match op {
                        BPF_OP_ADD => {
                            if (r & (REL_EQ | REL_GT_U)) != 0
                                && dst_b.umax.checked_add(src_b.umax).is_some()
                            {
                                if src_b.umin >= 1 || (r & REL_GT_U) != 0 {
                                    next_r |= REL_GT_U;
                                } else if src_b.const_value() == Some(0) {
                                    next_r |= REL_EQ;
                                }
                            }
                            if let Some(c) = src_b.const_value()
                                && (c as i64) < 0
                            {
                                let k = (c as i64).unsigned_abs();
                                if (r & (REL_EQ | REL_LT_U)) != 0 && dst_b.umin >= k {
                                    next_r |= REL_LT_U;
                                }
                            }
                            if (r & (REL_EQ | REL_GT_S)) != 0
                                && src_b.smin >= 0
                                && dst_b.smax.checked_add(src_b.smax).is_some()
                                && (src_b.smin >= 1 || (r & REL_GT_S) != 0)
                            {
                                next_r |= REL_GT_S;
                            }
                            if (r & (REL_EQ | REL_LT_S)) != 0
                                && src_b.smax <= 0
                                && dst_b.smin.checked_add(src_b.smin).is_some()
                                && (src_b.smax <= -1 || (r & REL_LT_S) != 0)
                            {
                                next_r |= REL_LT_S;
                            }
                        }
                        BPF_OP_SUB => {
                            if (r & (REL_EQ | REL_LT_U)) != 0 && dst_b.umin >= src_b.umax {
                                if src_b.umin >= 1 || (r & REL_LT_U) != 0 {
                                    next_r |= REL_LT_U;
                                } else if src_b.const_value() == Some(0) {
                                    next_r |= REL_EQ;
                                }
                            }
                            if let Some(c) = src_b.const_value()
                                && (c as i64) < 0
                            {
                                let k = (c as i64).unsigned_abs();
                                if (r & (REL_EQ | REL_GT_U)) != 0
                                    && dst_b.umax.checked_add(k).is_some()
                                {
                                    next_r |= REL_GT_U;
                                }
                            }
                            if (r & (REL_EQ | REL_LT_S)) != 0
                                && src_b.smin >= 0
                                && dst_b.smin.checked_sub(src_b.smax).is_some()
                                && (src_b.smin >= 1 || (r & REL_LT_S) != 0)
                            {
                                next_r |= REL_LT_S;
                            }
                            if (r & (REL_EQ | REL_GT_S)) != 0
                                && src_b.smax <= 0
                                && dst_b.smax.checked_sub(src_b.smin).is_some()
                                && (src_b.smax <= -1 || (r & REL_GT_S) != 0)
                            {
                                next_r |= REL_GT_S;
                            }
                        }
                        BPF_OP_RSH => {
                            if let Some(k) = src_b.const_value() {
                                let shift = k & 63;
                                if shift == 0 {
                                    next_r = r;
                                } else if (r & (REL_EQ | REL_LT_U)) != 0
                                    && (dst_b.umin >= 1 || (r & REL_LT_U) != 0)
                                {
                                    next_r |= REL_LT_U;
                                }
                            }
                        }
                        BPF_OP_DIV if insn.off == 0 => {
                            if let Some(c) = src_b.const_value() {
                                if c == 1 {
                                    next_r = r;
                                } else if c >= 2
                                    && (r & (REL_EQ | REL_LT_U)) != 0
                                    && (dst_b.umin >= 1 || (r & REL_LT_U) != 0)
                                {
                                    next_r |= REL_LT_U;
                                }
                            }
                        }
                        _ => {}
                    }
                } else if dst_b.umax <= u32::MAX as u64 {
                    match op {
                        BPF_OP_ADD if src_b.umax <= u32::MAX as u64 => {
                            if (r & (REL_EQ | REL_GT_U)) != 0
                                && dst_b.umax + src_b.umax <= u32::MAX as u64
                            {
                                if src_b.umin >= 1 || (r & REL_GT_U) != 0 {
                                    next_r |= REL_GT_U;
                                } else if src_b.const_value() == Some(0) {
                                    next_r |= REL_EQ;
                                }
                            }
                        }
                        BPF_OP_SUB if src_b.umax <= u32::MAX as u64 => {
                            if (r & (REL_EQ | REL_LT_U)) != 0 && dst_b.umin >= src_b.umax {
                                if src_b.umin >= 1 || (r & REL_LT_U) != 0 {
                                    next_r |= REL_LT_U;
                                } else if src_b.const_value() == Some(0) {
                                    next_r |= REL_EQ;
                                }
                            }
                        }
                        BPF_OP_RSH => {
                            if let Some(k) = src_b.const_value() {
                                let shift = k & 31;
                                if shift == 0 {
                                    next_r = r;
                                } else if (r & (REL_EQ | REL_LT_U)) != 0
                                    && (dst_b.umin >= 1 || (r & REL_LT_U) != 0)
                                {
                                    next_r |= REL_LT_U;
                                }
                            }
                        }
                        BPF_OP_DIV if insn.off == 0 => {
                            if let Some(c) = src_b.const_value() {
                                let c32 = c as u32;
                                if c32 == 1 {
                                    next_r = r;
                                } else if c32 >= 2
                                    && (r & (REL_EQ | REL_LT_U)) != 0
                                    && (dst_b.umin >= 1 || (r & REL_LT_U) != 0)
                                {
                                    next_r |= REL_LT_U;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                rel[dst_idx] = next_r;
            }
            BPF_CLS_JMP | BPF_CLS_JMP32 => {
                let op = insn.op & 0xf0;
                if op == BPF_JMP_CALL {
                    if insn.src == BPF_PSEUDO_CALL_SRC {
                        let mut saved = [0u8; 4];
                        saved.copy_from_slice(&rel[6..10]);
                        saved_rels.push(saved);
                        rel[6..10].fill(0);
                        rel[0] = 0;
                        spill_rels.push([0u8; BPF_STACK_BYTES / 8]);
                    } else {
                        rel[0..=5].fill(0);
                        // Helper 26 (`bpf_skb_load_bytes`) writes to stack dst in R3.
                        if insn.imm == 26
                            && st.regs[3].kind == RegType::Stack
                            && st.regs[3].ref_id < spill_rels.len()
                        {
                            spill_rels[st.regs[3].ref_id].fill(0);
                        }
                    }
                } else if op == BPF_JMP_EXIT && saved_rels.len() > 1 {
                    let saved = saved_rels.pop().unwrap();
                    rel[6..10].copy_from_slice(&saved);
                    rel[1..=5].fill(0);
                    spill_rels.pop();
                }
            }
            _ => {}
        }
    }

    match target {
        RankVar::Reg(r) => rel[r as usize],
        RankVar::Spill { frame, slot } => spill_rels
            .get(frame)
            .map_or(0, |f| f[slot]),
    }
}

/// Computes backward-dataflow register liveness masks (`bit r = 1` iff register
/// `r` may be read along some syntactic path from `pc` before being overwritten).
/// Sound for both main and subprogram frames because `EXIT` reads only `R0`,
/// resets `R1..R5`, and restores `R6..R9` from `frame.saved`.
fn compute_live_regs(insns: &[BpfInsn]) -> Vec<u16> {
    let n = insns.len();
    let mut live_in = vec![0u16; n];
    let mut uses = vec![0u16; n];
    let mut defs = vec![0u16; n];
    let mut succs: Vec<[Option<usize>; 2]> = vec![[None, None]; n];

    let bit = |r: u8| -> u16 {
        if r < 11 { 1u16 << r } else { 0 }
    };

    for (pc, insn) in insns.iter().enumerate() {
        let cls = insn.op & BPF_CLASS_MASK;
        let next = (pc + 1 < n).then_some(pc + 1);
        match cls {
            BPF_CLS_LD => {
                defs[pc] = bit(insn.dst);
                succs[pc][0] = (pc + 2 < n).then_some(pc + 2);
            }
            BPF_CLS_LDX => {
                uses[pc] = bit(insn.src);
                defs[pc] = bit(insn.dst);
                succs[pc][0] = next;
            }
            BPF_CLS_ST => {
                uses[pc] = bit(insn.dst);
                succs[pc][0] = next;
            }
            BPF_CLS_STX => {
                uses[pc] = bit(insn.dst) | bit(insn.src);
                if (insn.op & 0xe0) == BPF_MODE_ATOMIC {
                    if insn.imm == BPF_ATOMIC_CMPXCHG {
                        uses[pc] |= bit(0);
                        defs[pc] |= bit(0);
                    } else if (insn.imm & BPF_ATOMIC_FETCH) != 0 {
                        defs[pc] |= bit(insn.src);
                    }
                }
                succs[pc][0] = next;
            }
            BPF_CLS_ALU | BPF_CLS_ALU64 => {
                let op = insn.op & 0xf0;
                let is_mov = op == BPF_OP_MOV;
                let is_reg = (insn.op & BPF_SRC_X) != 0;
                if is_mov {
                    if is_reg {
                        uses[pc] = bit(insn.src);
                    }
                } else {
                    uses[pc] = bit(insn.dst);
                    if is_reg && op != BPF_OP_NEG && op != BPF_OP_END {
                        uses[pc] |= bit(insn.src);
                    }
                }
                defs[pc] = bit(insn.dst);
                succs[pc][0] = next;
            }
            BPF_CLS_JMP | BPF_CLS_JMP32 => {
                let op = insn.op & 0xf0;
                if op == BPF_JMP_EXIT {
                    uses[pc] = bit(0);
                } else if op == BPF_JMP_CALL {
                    // Both helpers and BPF-to-BPF calls read R1..R5 and overwrite R0..R5.
                    uses[pc] = bit(1) | bit(2) | bit(3) | bit(4) | bit(5);
                    defs[pc] = bit(0) | bit(1) | bit(2) | bit(3) | bit(4) | bit(5);
                    succs[pc][0] = next;
                } else if op == BPF_JMP_JA {
                    let delta = if cls == BPF_CLS_JMP32 {
                        i64::from(insn.imm)
                    } else {
                        i64::from(insn.off)
                    };
                    let target = (pc as i64 + 1 + delta) as usize;
                    if target < n {
                        succs[pc][0] = Some(target);
                    }
                } else {
                    uses[pc] = bit(insn.dst);
                    if (insn.op & BPF_SRC_X) != 0 {
                        uses[pc] |= bit(insn.src);
                    }
                    let target = (pc as i64 + 1 + i64::from(insn.off)) as usize;
                    succs[pc][0] = next;
                    if target < n {
                        succs[pc][1] = Some(target);
                    }
                }
            }
            _ => {
                // Unknown/padding slot (e.g. second word of LDDW): conservatively keep all live.
                uses[pc] = 0x07ff;
                succs[pc][0] = next;
            }
        }
    }

    loop {
        let mut changed = false;
        for pc in (0..n).rev() {
            let mut out = 0u16;
            for s in succs[pc].into_iter().flatten() {
                out |= live_in[s];
            }
            let new_in = uses[pc] | (out & !defs[pc]) | bit(10);
            if new_in != live_in[pc] {
                live_in[pc] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_in
}

/// Runs the static path-sensitive abstract interpreter over `insns` under `env`.
///
/// Tracks `in_progress` active DFS stack states separately from `verified_safe`
/// completed states (whose entire exploration subtree terminated cleanly). Never
/// prunes against an `in_progress` ancestor unless a consistent strictly-monotonic
/// non-wrapping induction variable proves well-founded termination.
pub fn verify_bpf_paths(insns: &[BpfInsn], env: &BpfEnv) -> Result<(), EmuError> {
    let live_regs = compute_live_regs(insns);
    let mut verified_safe: HashMap<(usize, usize), Vec<AbsState>> = HashMap::new();
    let mut active_at: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut stack: Vec<DfsFrame> = Vec::new();
    let mut steps = 0usize;

    let push_state = |mut st: AbsState,
                      stack: &mut Vec<DfsFrame>,
                      active_at: &mut HashMap<(usize, usize), Vec<usize>>,
                      verified_safe: &HashMap<(usize, usize), Vec<AbsState>>,
                      steps: &mut usize|
     -> Result<Option<usize>, EmuError> {
        *steps += 1;
        if *steps > MAX_VERIFY_STATES {
            return Err(EmuError::bpf_verify(format!(
                "path-sensitive verification exceeded {MAX_VERIFY_STATES} state limit"
            )));
        }
        st.canonicalize_dead_pkt_ranges();
        let key = (st.pc, st.frames.len());
        let live = live_regs.get(st.pc).copied().unwrap_or(0x07ff);

        // 1. Prune only against `verified_safe` states whose full subtree already terminated,
        //    comparing only live registers at `st.pc` (sound: dead registers cannot be read).
        if let Some(safe) = verified_safe.get(&key)
            && safe.iter().any(|prev| prev.subsumes_live(&st, live))
        {
            return Ok(None);
        }

        // 2. Check active DFS ancestors along the current path (NEVER prune as safe without
        //    proving well-founded termination via a consistent strictly-monotonic ranking var).
        if let Some(anc_indices) = active_at.get(&key) {
            for &anc_idx in anc_indices.iter().rev() {
                if stack[anc_idx].state.subsumes(&st) {
                    let candidates = find_strict_ranking_measures(&stack[anc_idx..], &st, insns);
                    if !candidates.is_empty() {
                        let compatible: Vec<(RankVar, RankDir)> = match &stack[anc_idx].ranking {
                            Some(prev) => prev
                                .iter()
                                .copied()
                                .filter(|c| candidates.contains(c))
                                .collect(),
                            None => candidates,
                        };
                        if !compatible.is_empty() {
                            stack[anc_idx].ranking = Some(compatible);
                            return Ok(Some(anc_idx));
                        }
                    }
                    // Identical abstract state reached on an active ancestor without any
                    // consistent strictly-monotonic induction variable => infinite loop.
                    if st.subsumes(&stack[anc_idx].state) {
                        return Err(EmuError::bpf_verify(format!(
                            "pc {}: unbounded/infinite loop detected",
                            st.pc
                        )));
                    }
                }
            }
            if anc_indices.len() >= MAX_ACTIVE_LOOP_ITERS {
                return Err(EmuError::bpf_verify(format!(
                    "pc {}: unbounded/infinite loop exceeded {MAX_ACTIVE_LOOP_ITERS} active iterations",
                    st.pc
                )));
            }
        }

        // 3. Step this state and push onto the active DFS stack.
        let pc = st.pc;
        let children = step_abstract(st.clone(), insns, env)
            .map_err(|e| EmuError::bpf_verify(format!("pc {pc}: {e}")))?;
        let idx = stack.len();
        active_at.entry(key).or_default().push(idx);
        stack.push(DfsFrame {
            state: st,
            children,
            dep_depth: None,
            ranking: None,
        });
        Ok(None)
    };

    let _ = push_state(
        AbsState::initial(env.ctx),
        &mut stack,
        &mut active_at,
        &verified_safe,
        &mut steps,
    )?;

    while !stack.is_empty() {
        let next_child = stack.last_mut().unwrap().children.pop();
        if let Some(child) = next_child {
            if let Some(dep_idx) = push_state(
                child,
                &mut stack,
                &mut active_at,
                &verified_safe,
                &mut steps,
            )? {
                let parent = stack.last_mut().unwrap();
                parent.dep_depth = Some(match parent.dep_depth {
                    Some(d) => d.min(dep_idx),
                    None => dep_idx,
                });
            }
        } else {
            let idx = stack.len() - 1;
            let finished = stack.pop().unwrap();
            let key = (finished.state.pc, finished.state.frames.len());
            let popped_idx = active_at.get_mut(&key).unwrap().pop();
            debug_assert_eq!(popped_idx, Some(idx));

            let depends_on_outer = finished.dep_depth.is_some_and(|d| d < idx);
            if !depends_on_outer {
                let live = live_regs.get(finished.state.pc).copied().unwrap_or(0x07ff);
                let entry = verified_safe.entry(key).or_default();
                entry.retain(|old| !finished.state.subsumes_live(old, live));
                entry.push(finished.state);
            } else if let Some(parent) = stack.last_mut()
                && let Some(d) = finished.dep_depth
            {
                parent.dep_depth = Some(match parent.dep_depth {
                    Some(pd) => pd.min(d),
                    None => d,
                });
            }
        }
    }
    Ok(())
}

fn step_abstract(
    mut st: AbsState,
    insns: &[BpfInsn],
    env: &BpfEnv,
) -> Result<Vec<AbsState>, EmuError> {
    let pc = st.pc;
    let insn = insns[pc];
    let cls = insn.op & BPF_CLASS_MASK;
    match cls {
        BPF_CLS_LD => {
            if insn.src == BPF_PSEUDO_MAP_FD {
                st.regs[insn.dst as usize] = AbsVal::map_ptr(insn.imm as usize);
            } else {
                let lo = u64::from(insn.imm as u32);
                let hi = u64::from(insns[pc + 1].imm as u32);
                st.regs[insn.dst as usize] = AbsVal::const_scalar(lo | (hi << 32));
            }
            st.pc = pc + 2;
            Ok(vec![st])
        }
        BPF_CLS_LDX => {
            let base = st.read_reg(insn.src)?;
            let sz = bpf_access_size(insn.op);
            let sign_ext = (insn.op & 0xe0) == BPF_MODE_MEMSX;
            let loaded = check_abs_load(&st, base, i64::from(insn.off), sz, sign_ext, env)?;
            st.regs[insn.dst as usize] = loaded;
            st.pc = pc + 1;
            Ok(vec![st])
        }
        BPF_CLS_ST | BPF_CLS_STX => {
            let base = st.read_reg(insn.dst)?;
            let val = if cls == BPF_CLS_STX {
                st.read_reg(insn.src)?
            } else {
                AbsVal::const_scalar(i64::from(insn.imm) as u64)
            };
            if insn.op & 0xe0 == BPF_MODE_ATOMIC {
                check_abs_atomic(&mut st, insn, base, val, env)?;
            } else {
                check_abs_store(
                    &mut st,
                    base,
                    i64::from(insn.off),
                    bpf_access_size(insn.op),
                    val,
                    true,
                    env,
                )?;
            }
            st.pc = pc + 1;
            Ok(vec![st])
        }
        BPF_CLS_ALU | BPF_CLS_ALU64 => {
            step_abs_alu(&mut st, insn)?;
            st.pc = pc + 1;
            Ok(vec![st])
        }
        BPF_CLS_JMP | BPF_CLS_JMP32 => {
            let op = insn.op & 0xf0;
            match op {
                BPF_JMP_EXIT => {
                    let r0 = st.read_reg(0)?;
                    if st.frames.len() == 1 {
                        if r0.kind != RegType::Scalar {
                            return Err(EmuError::bpf_verify(format!(
                                "R0 leaks addr as return value ({})",
                                r0.kind.name()
                            )));
                        }
                        return Ok(Vec::new());
                    }
                    let top = st.frames.pop().unwrap();
                    for i in 0..4 {
                        st.regs[6 + i] = top.saved[i];
                    }
                    st.regs[1..=5].fill(AbsVal::uninit());
                    st.regs[10] = AbsVal::stack_ptr(st.frames.len() - 1);
                    st.pc = top.ret_pc;
                    Ok(vec![st])
                }
                BPF_JMP_JA => {
                    let delta = if cls == BPF_CLS_JMP32 {
                        insn.imm as isize
                    } else {
                        insn.off as isize
                    };
                    st.pc = ((pc as isize) + 1 + delta) as usize;
                    Ok(vec![st])
                }
                BPF_JMP_CALL => {
                    if insn.src == BPF_PSEUDO_CALL_SRC {
                        if st.frames.len() >= BPF_MAX_FRAMES {
                            return Err(EmuError::bpf_verify(format!(
                                "call stack overflow ({BPF_MAX_FRAMES} frames)"
                            )));
                        }
                        let mut frame = AbsFrame::new(pc + 1);
                        for i in 0..4 {
                            frame.saved[i] = st.regs[6 + i];
                            st.regs[6 + i] = AbsVal::uninit();
                        }
                        st.regs[0] = AbsVal::uninit();
                        st.frames.push(frame);
                        st.regs[10] = AbsVal::stack_ptr(st.frames.len() - 1);
                        st.pc = ((pc as isize) + 1 + (insn.imm as isize)) as usize;
                        Ok(vec![st])
                    } else {
                        step_abs_helper(&mut st, insn.imm, env)?;
                        st.pc = pc + 1;
                        Ok(vec![st])
                    }
                }
                _ => step_abs_branch(st, insn),
            }
        }
        _ => Err(EmuError::bpf_verify(format!(
            "unsupported opcode {:#04x}",
            insn.op
        ))),
    }
}

fn check_abs_ctx_load(ctx: BpfContext, off: i64, sz: usize) -> Result<AbsVal, EmuError> {
    let ctx_len: i64 = match ctx {
        BpfContext::None => 0,
        BpfContext::Xdp => 24,
        BpfContext::Socket => 72,
        BpfContext::Kprobe => 21 * 8,
        BpfContext::Tracepoint => 4096,
    };
    let sz_i = sz as i64;
    if off < 0 || off % sz_i != 0 || off + sz_i > ctx_len {
        return Err(EmuError::bpf_verify(format!(
            "invalid bpf_context access off={off} size={sz}"
        )));
    }
    match ctx {
        BpfContext::Xdp => {
            if sz != 4 {
                return Err(EmuError::bpf_verify(format!(
                    "invalid bpf_context access off={off} size={sz}"
                )));
            }
            match off {
                0 | 8 => return Ok(AbsVal::pkt_ptr(0)),
                4 => return Ok(AbsVal::pkt_end()),
                _ => {}
            }
        }
        BpfContext::Socket => {
            if sz != 4 || off > 68 {
                return Err(EmuError::bpf_verify(format!(
                    "invalid bpf_context access off={off} size={sz}"
                )));
            }
        }
        BpfContext::Kprobe => {
            if sz != 8 {
                return Err(EmuError::bpf_verify(format!(
                    "invalid bpf_context access off={off} size={sz}"
                )));
            }
        }
        BpfContext::Tracepoint | BpfContext::None => {}
    }
    Ok(AbsVal::scalar(BpfBounds::width((8 * sz) as u32)))
}

fn check_abs_mem(
    st: &AbsState,
    p: AbsVal,
    off: i64,
    sz: usize,
    write: bool,
    env: &BpfEnv,
) -> Result<(), EmuError> {
    if p.bounds.smin < -(1 << 29) || p.bounds.smax > (1 << 29) {
        return Err(EmuError::bpf_verify(format!(
            "invalid unbounded variable-offset access to {}",
            p.kind.name()
        )));
    }
    let lo = p.bounds.smin + off;
    let hi = p.bounds.smax + off;
    let sz_i = sz as i64;
    let is_const = p.bounds.is_const();

    match p.kind {
        RegType::Stack => {
            let f = &st.frames[p.ref_id];
            if lo < -(BPF_STACK_BYTES as i64) || hi + sz_i > 0 {
                if is_const {
                    return Err(EmuError::bpf_verify(format!(
                        "invalid stack access off={lo} size={sz}"
                    )));
                }
                return Err(EmuError::bpf_verify(format!(
                    "invalid variable-offset stack access off=[{lo}, {hi}] size={sz}"
                )));
            }
            if off % sz_i != 0 || p.bounds.low_zeros() < sz.trailing_zeros() {
                return Err(EmuError::bpf_verify(format!(
                    "misaligned stack access off=[{lo}, {hi}] size={sz}"
                )));
            }
            let from = (lo + BPF_STACK_BYTES as i64) as usize;
            let to = (hi + sz_i + BPF_STACK_BYTES as i64) as usize;
            if !is_const {
                for i in from..to {
                    if !f.init[i] {
                        return Err(EmuError::bpf_verify(format!(
                            "invalid variable-offset stack access off=[{lo}, {hi}] size={sz}: byte {} is uninitialized",
                            i as i64 - BPF_STACK_BYTES as i64
                        )));
                    }
                    if f.spill[i / 8].kind.is_pointer() {
                        return Err(EmuError::bpf_verify(format!(
                            "spilled {} in range of a variable-offset stack access off=[{lo}, {hi}]",
                            f.spill[i / 8].kind.name()
                        )));
                    }
                }
            } else if !write {
                for (offset, &initialized) in f.init[from..to].iter().enumerate() {
                    if !initialized {
                        return Err(EmuError::bpf_verify(format!(
                            "invalid read from stack off {lo}+{offset} size {sz}"
                        )));
                    }
                }
            }
            Ok(())
        }
        RegType::Pkt => {
            if write && env.ctx != BpfContext::Xdp {
                return Err(EmuError::bpf_verify("cannot write into packet"));
            }
            let proven = st.pkt_ranges.get(p.ref_id).copied().unwrap_or(0);
            if lo < 0 || hi + sz_i > proven || hi + sz_i > MAX_PACKET_OFF {
                return Err(EmuError::bpf_verify(format!(
                    "invalid access to packet, off=[{lo}, {hi}] size={sz}, R range={proven} (not proven by a comparison with data_end)"
                )));
            }
            Ok(())
        }
        RegType::MapValue => {
            let m = &env.maps[p.ref_id];
            if lo < 0 || hi + sz_i > i64::from(m.value_size) {
                return Err(EmuError::bpf_verify(format!(
                    "invalid access to map value, value_size={} off=[{lo}, {hi}] size={sz}",
                    m.value_size
                )));
            }
            Ok(())
        }
        RegType::MapValueOrNull => Err(EmuError::bpf_verify(
            "invalid mem access 'map_value_or_null' (the lookup's result is not compared with null)",
        )),
        other => Err(EmuError::bpf_verify(format!(
            "invalid mem access '{}'",
            other.name()
        ))),
    }
}

fn check_abs_load(
    st: &AbsState,
    p: AbsVal,
    off: i64,
    sz: usize,
    sign_ext: bool,
    env: &BpfEnv,
) -> Result<AbsVal, EmuError> {
    if p.kind == RegType::Ctx {
        if sign_ext {
            return Err(EmuError::bpf_verify(
                "sign-extending context access prohibited",
            ));
        }
        if !p.bounds.is_const() {
            return Err(EmuError::bpf_verify(
                "variable offset context access prohibited",
            ));
        }
        return check_abs_ctx_load(env.ctx, p.bounds.smin + off, sz);
    }
    check_abs_mem(st, p, off, sz, false, env)?;
    if p.kind == RegType::Stack && p.bounds.is_const() {
        let at = (p.bounds.smin + off + BPF_STACK_BYTES as i64) as usize;
        let f = &st.frames[p.ref_id];
        let sp = f.spill[at / 8];
        if sp.kind.is_pointer() {
            if !sign_ext && sz == 8 && at.is_multiple_of(8) {
                return Ok(sp);
            }
            return Err(EmuError::bpf_verify(format!(
                "invalid size of register fill: {sz} bytes of a spilled {}",
                sp.kind.name()
            )));
        }
        if !sign_ext && sp.kind == RegType::Scalar && sz == 8 && at.is_multiple_of(8) {
            return Ok(sp);
        }
    }
    let bounds = if sign_ext {
        BpfBounds::signed_width((8 * sz) as u32)
    } else {
        BpfBounds::width((8 * sz) as u32)
    };
    Ok(AbsVal::scalar(bounds))
}

fn check_abs_store(
    st: &mut AbsState,
    p: AbsVal,
    off: i64,
    sz: usize,
    v: AbsVal,
    is_reg: bool,
    env: &BpfEnv,
) -> Result<(), EmuError> {
    if p.kind == RegType::Ctx {
        return Err(EmuError::bpf_verify(
            "invalid bpf_context access: the context is read-only",
        ));
    }
    if v.kind.is_pointer() && !p.bounds.is_const() {
        return Err(EmuError::bpf_verify(format!(
            "R{} stored at a variable stack offset",
            v.kind.name()
        )));
    }
    check_abs_mem(st, p, off, sz, true, env)?;
    if v.kind.is_pointer() {
        if p.kind != RegType::Stack {
            return Err(EmuError::bpf_verify(format!(
                "R{} leaks addr into {}",
                v.kind.name(),
                p.kind.name()
            )));
        }
        let at = (p.bounds.smin + off + BPF_STACK_BYTES as i64) as usize;
        if sz != 8 || !at.is_multiple_of(8) {
            return Err(EmuError::bpf_verify(format!(
                "invalid size of register spill: {sz} bytes of a {}",
                v.kind.name()
            )));
        }
    }
    if p.kind == RegType::Stack {
        let f = &mut st.frames[p.ref_id];
        if p.bounds.is_const() {
            let at = (p.bounds.smin + off + BPF_STACK_BYTES as i64) as usize;
            for b in &mut f.init[at..at + sz] {
                *b = true;
            }
            f.spill[(at / 8)..=((at + sz - 1) / 8)].fill(AbsVal::uninit());
            if v.kind.is_pointer() || (is_reg && sz == 8 && at.is_multiple_of(8)) {
                f.spill[at / 8] = v;
            }
        } else {
            let from = (p.bounds.smin + off + BPF_STACK_BYTES as i64) as usize;
            let to = (p.bounds.smax + off + sz as i64 + BPF_STACK_BYTES as i64) as usize;
            f.spill[(from / 8)..=((to - 1) / 8)].fill(AbsVal::uninit());
        }
    }
    Ok(())
}

fn check_abs_atomic(
    st: &mut AbsState,
    insn: BpfInsn,
    p: AbsVal,
    src: AbsVal,
    env: &BpfEnv,
) -> Result<(), EmuError> {
    if src.kind.is_pointer() {
        return Err(EmuError::bpf_verify("atomic operation on a pointer value"));
    }
    if p.kind != RegType::Stack && p.kind != RegType::MapValue {
        return Err(EmuError::bpf_verify(format!(
            "atomic access to '{}'",
            p.kind.name()
        )));
    }
    let sz = bpf_access_size(insn.op);
    check_abs_mem(st, p, i64::from(insn.off), sz, false, env)?;
    if p.kind == RegType::Stack && p.bounds.is_const() {
        let at = (p.bounds.smin + i64::from(insn.off) + BPF_STACK_BYTES as i64) as usize;
        let f = &mut st.frames[p.ref_id];
        if f.spill[at / 8].kind.is_pointer() {
            return Err(EmuError::bpf_verify("atomic operation on a spilled pointer"));
        }
        f.spill[at / 8] = AbsVal::uninit();
    }
    if insn.imm == BPF_ATOMIC_CMPXCHG {
        let _ = st.read_reg(0)?;
        st.regs[0] = AbsVal::scalar(BpfBounds::width((8 * sz) as u32));
    } else if (insn.imm & BPF_ATOMIC_FETCH) != 0 {
        st.regs[insn.src as usize] = AbsVal::scalar(BpfBounds::width((8 * sz) as u32));
    }
    Ok(())
}

fn step_abs_alu(st: &mut AbsState, insn: BpfInsn) -> Result<(), EmuError> {
    let is64 = (insn.op & BPF_CLASS_MASK) == BPF_CLS_ALU64;
    let op = insn.op & 0xf0;
    let src = if (insn.op & BPF_SRC_X) != 0 && op != BPF_OP_END && op != BPF_OP_NEG {
        st.read_reg(insn.src)?
    } else {
        AbsVal::const_scalar(i64::from(insn.imm) as u64)
    };
    if op == BPF_OP_MOV {
        if (!is64 || insn.off != 0) && src.kind.is_pointer() {
            return Err(EmuError::bpf_verify(format!(
                "R{} partial/sign-extending copy of pointer",
                insn.src
            )));
        }
        st.regs[insn.dst as usize] = if is64 && insn.off == 0 {
            src
        } else {
            AbsVal::scalar(BpfBounds::alu(
                BPF_OP_MOV,
                insn.off,
                is64,
                src.bounds,
                src.bounds,
            ))
        };
        return Ok(());
    }
    let dst = st.read_reg(insn.dst)?;
    if dst.kind.is_pointer() || src.kind.is_pointer() {
        if !is64 {
            return Err(EmuError::bpf_verify(format!(
                "R{} 32-bit pointer arithmetic prohibited",
                insn.dst
            )));
        }
        let res = match op {
            BPF_OP_ADD if dst.kind.is_movable() && !src.kind.is_pointer() => {
                let mut out = dst;
                if dst.kind == RegType::Pkt && !src.bounds.is_const() {
                    if src.bounds.smin < 0 || src.bounds.smax > MAX_PACKET_OFF {
                        return Err(EmuError::bpf_verify(format!(
                            "R{} packet pointer offset [{}, {}] out of [0, {MAX_PACKET_OFF}]",
                            insn.dst, src.bounds.smin, src.bounds.smax
                        )));
                    }
                    let new_id = st.pkt_ranges.len();
                    st.pkt_ranges.push(0);
                    out.ref_id = new_id;
                    out.bounds = BpfBounds::const_val(0);
                } else {
                    out.bounds = dst.bounds.offset(src.bounds, false);
                }
                out
            }
            BPF_OP_SUB if dst.kind.is_movable() && !src.kind.is_pointer() => {
                let mut out = dst;
                out.bounds = dst.bounds.offset(src.bounds, true);
                out
            }
            BPF_OP_ADD if !dst.kind.is_pointer() && src.kind.is_movable() => {
                let mut out = src;
                if src.kind == RegType::Pkt && !dst.bounds.is_const() {
                    if dst.bounds.smin < 0 || dst.bounds.smax > MAX_PACKET_OFF {
                        return Err(EmuError::bpf_verify(format!(
                            "R{} packet pointer offset [{}, {}] out of [0, {MAX_PACKET_OFF}]",
                            insn.dst, dst.bounds.smin, dst.bounds.smax
                        )));
                    }
                    let new_id = st.pkt_ranges.len();
                    st.pkt_ranges.push(0);
                    out.ref_id = new_id;
                    out.bounds = BpfBounds::const_val(0);
                } else {
                    out.bounds = src.bounds.offset(dst.bounds, false);
                }
                out
            }
            BPF_OP_SUB
                if dst.kind == src.kind && dst.kind.is_movable() && dst.ref_id == src.ref_id =>
            {
                AbsVal::scalar(BpfBounds::unknown())
            }
            _ if dst.kind.is_pointer() && !dst.kind.is_movable() => {
                return Err(EmuError::bpf_verify(format!(
                    "R{} pointer arithmetic on {} prohibited",
                    insn.dst,
                    dst.kind.name()
                )));
            }
            _ => {
                return Err(EmuError::bpf_verify(format!(
                    "R{} pointer arithmetic with op {op:#04x} prohibited ({}, {})",
                    insn.dst,
                    dst.kind.name(),
                    src.kind.name()
                )));
            }
        };
        st.regs[insn.dst as usize] = res;
        return Ok(());
    }

    if op == BPF_OP_END {
        let swapped = if let Some(v) = dst.bounds.const_value() {
            BpfBounds::const_val(eval_byte_swap(v, insn.imm, is64 || (insn.op & BPF_SRC_X) != 0))
        } else {
            BpfBounds::width(insn.imm as u32)
        };
        st.regs[insn.dst as usize] = AbsVal::scalar(swapped);
        return Ok(());
    }

    let bounds = BpfBounds::alu(op, insn.off, is64, dst.bounds, src.bounds);
    st.regs[insn.dst as usize] = AbsVal::scalar(bounds);
    Ok(())
}

fn step_abs_branch(st: AbsState, insn: BpfInsn) -> Result<Vec<AbsState>, EmuError> {
    let pc = st.pc;
    let is32 = (insn.op & BPF_CLASS_MASK) == BPF_CLS_JMP32;
    let op = insn.op & 0xf0;
    let dst = st.read_reg(insn.dst)?;
    let src = if (insn.op & BPF_SRC_X) != 0 {
        st.read_reg(insn.src)?
    } else {
        let imm = if is32 {
            u64::from(insn.imm as u32)
        } else {
            i64::from(insn.imm) as u64
        };
        AbsVal::const_scalar(imm)
    };

    let target_pc = ((pc as isize) + 1 + (insn.off as isize)) as usize;
    let fall_pc = pc + 1;

    if !dst.kind.is_pointer() && !src.kind.is_pointer() {
        let mut out = Vec::with_capacity(2);
        let is_reg = (insn.op & BPF_SRC_X) != 0;
        let same_reg = is_reg && insn.dst == insn.src;

        if same_reg {
            let (can_take, can_fall) = match op {
                BPF_JMP_JEQ | BPF_JMP_JLE | BPF_JMP_JGE | BPF_JMP_JSLE | BPF_JMP_JSGE => {
                    (true, false)
                }
                BPF_JMP_JNE | BPF_JMP_JLT | BPF_JMP_JGT | BPF_JMP_JSLT | BPF_JMP_JSGT => {
                    (false, true)
                }
                _ => (true, true),
            };
            if can_take {
                let mut t = st.clone();
                t.pc = target_pc;
                out.push(t);
            }
            if can_fall {
                let mut f = st;
                f.pc = fall_pc;
                out.push(f);
            }
            return Ok(out);
        }

        let refine_pair = |taken: bool| -> Option<(BpfBounds, BpfBounds)> {
            if is32 {
                BpfBounds::refine_reg32(dst.bounds, src.bounds, op, taken)
            } else {
                BpfBounds::refine_reg(dst.bounds, src.bounds, op, taken)
            }
        };

        if let Some((tb_dst, tb_src)) = refine_pair(true) {
            let mut t = st.clone();
            t.regs[insn.dst as usize] = AbsVal::scalar(tb_dst);
            if is_reg {
                t.regs[insn.src as usize] = AbsVal::scalar(tb_src);
            }
            t.pc = target_pc;
            out.push(t);
        }
        if let Some((fb_dst, fb_src)) = refine_pair(false) {
            let mut f = st;
            f.regs[insn.dst as usize] = AbsVal::scalar(fb_dst);
            if is_reg {
                f.regs[insn.src as usize] = AbsVal::scalar(fb_src);
            }
            f.pc = fall_pc;
            out.push(f);
        }
        return Ok(out);
    }

    if is32 {
        return Err(EmuError::bpf_verify(format!(
            "R{} 32-bit comparison of a pointer",
            insn.dst
        )));
    }

    // Null check on map_value_or_null.
    if dst.kind == RegType::MapValueOrNull
        && !src.kind.is_pointer()
        && src.bounds.const_value() == Some(0)
        && matches!(op, BPF_JMP_JEQ | BPF_JMP_JNE)
    {
        let mut t = st.clone();
        let mut f = st;
        let taken_is_null = op == BPF_JMP_JEQ;
        t.mark_null(dst.null_id, taken_is_null);
        f.mark_null(dst.null_id, !taken_is_null);
        t.pc = target_pc;
        f.pc = fall_pc;
        return Ok(vec![t, f]);
    }

    // Packet pointer vs data_end proof.
    if (dst.kind == RegType::Pkt && src.kind == RegType::PktEnd)
        || (dst.kind == RegType::PktEnd && src.kind == RegType::Pkt)
    {
        let (pkt, swapped) = if dst.kind == RegType::Pkt {
            (dst, false)
        } else {
            (src, true)
        };
        // Normalize op as `pkt EFF_OP data_end`.
        let norm_op = if swapped {
            match op {
                BPF_JMP_JGT => BPF_JMP_JLT,
                BPF_JMP_JGE => BPF_JMP_JLE,
                BPF_JMP_JLT => BPF_JMP_JGT,
                BPF_JMP_JLE => BPF_JMP_JGE,
                other => {
                    return Err(EmuError::bpf_verify(format!(
                        "packet pointer comparison {other:#04x} proves nothing"
                    )));
                }
            }
        } else {
            match op {
                BPF_JMP_JGT | BPF_JMP_JGE | BPF_JMP_JLT | BPF_JMP_JLE => op,
                other => {
                    return Err(EmuError::bpf_verify(format!(
                        "packet pointer comparison {other:#04x} proves nothing"
                    )));
                }
            }
        };

        let mut t = st.clone();
        let mut f = st;
        t.pc = target_pc;
        f.pc = fall_pc;

        if pkt.bounds.smin >= 0 && pkt.bounds.smax <= MAX_PACKET_OFF {
            let proven_le = pkt.bounds.smin;
            let proven_lt = (pkt.bounds.smin + 1).min(MAX_PACKET_OFF);
            let update_range = |state: &mut AbsState, new_r: i64| {
                if let Some(slot) = state.pkt_ranges.get_mut(pkt.ref_id) {
                    *slot = (*slot).max(new_r);
                }
            };
            match norm_op {
                BPF_JMP_JGT => update_range(&mut f, proven_le),
                BPF_JMP_JGE => update_range(&mut f, proven_lt),
                BPF_JMP_JLT => update_range(&mut t, proven_lt),
                BPF_JMP_JLE => update_range(&mut t, proven_le),
                _ => unreachable!(),
            }
        }
        return Ok(vec![t, f]);
    }

    // Two pointers into the same region.
    if dst.kind == src.kind && dst.kind.is_movable() && dst.ref_id == src.ref_id {
        let mut t = st.clone();
        t.pc = target_pc;
        let mut f = st;
        f.pc = fall_pc;
        return Ok(vec![t, f]);
    }

    Err(EmuError::bpf_verify(format!(
        "R{} comparison of {} with {} prohibited",
        insn.dst,
        dst.kind.name(),
        src.kind.name()
    )))
}

fn check_abs_helper_mem(
    st: &mut AbsState,
    reg: u8,
    n: usize,
    write: bool,
    env: &BpfEnv,
) -> Result<(), EmuError> {
    let v = st.read_reg(reg)?;
    if v.kind != RegType::Stack && v.kind != RegType::MapValue {
        return Err(EmuError::bpf_verify(format!(
            "R{reg} type={} expected=fp, map_value",
            v.kind.name()
        )));
    }
    if n == 0 {
        return Err(EmuError::bpf_verify(format!("R{reg}: a zero-size access")));
    }
    if v.bounds.smin < -(1 << 29) || v.bounds.smax > (1 << 29) {
        return Err(EmuError::bpf_verify(format!(
            "invalid unbounded variable-offset access to {}",
            v.kind.name()
        )));
    }
    let lo = v.bounds.smin;
    let hi = v.bounds.smax;
    let n_i = n as i64;
    if v.kind == RegType::Stack {
        if lo < -(BPF_STACK_BYTES as i64) || hi + n_i > 0 {
            return Err(EmuError::bpf_verify(format!(
                "invalid stack access off=[{lo}, {hi}] size={n}"
            )));
        }
        let from = (lo + BPF_STACK_BYTES as i64) as usize;
        let to = (hi + n_i + BPF_STACK_BYTES as i64) as usize;
        let f = &mut st.frames[v.ref_id];
        if !write {
            for i in from..to {
                if !f.init[i] {
                    return Err(EmuError::bpf_verify(format!(
                        "invalid read from stack off {lo}+{} size {n}",
                        i - from
                    )));
                }
                if f.spill[i / 8].kind.is_pointer() {
                    return Err(EmuError::bpf_verify(format!(
                        "R{reg}: a helper reads a spilled pointer"
                    )));
                }
            }
        } else {
            if lo == hi {
                f.init[from..to].fill(true);
            } else if hi < lo + n_i {
                // Variable-offset write: only the definite intersection [hi, lo + n)
                // is guaranteed initialized regardless of the runtime offset in [lo, hi].
                let def_from = (hi + BPF_STACK_BYTES as i64) as usize;
                let def_to = (lo + n_i + BPF_STACK_BYTES as i64) as usize;
                f.init[def_from..def_to].fill(true);
            }
            f.spill[(from / 8)..=((to - 1) / 8)].fill(AbsVal::uninit());
        }
    } else {
        let m = &env.maps[v.ref_id];
        if lo < 0 || hi + n_i > i64::from(m.value_size) {
            return Err(EmuError::bpf_verify(format!(
                "invalid access to map value, value_size={} off=[{lo}, {hi}] size={n}",
                m.value_size
            )));
        }
    }
    Ok(())
}

fn step_abs_helper(st: &mut AbsState, id: i32, env: &BpfEnv) -> Result<(), EmuError> {
    let check_scalar = |st: &AbsState, r: u8| -> Result<BpfBounds, EmuError> {
        let v = st.read_reg(r)?;
        if v.kind != RegType::Scalar {
            return Err(EmuError::bpf_verify(format!(
                "R{r} type={} expected=scalar",
                v.kind.name()
            )));
        }
        Ok(v.bounds)
    };
    let check_map = |st: &AbsState, r: u8| -> Result<usize, EmuError> {
        let v = st.read_reg(r)?;
        if v.kind != RegType::Map {
            return Err(EmuError::bpf_verify(format!(
                "R{r} type={} expected=map_ptr",
                v.kind.name()
            )));
        }
        Ok(v.ref_id)
    };

    let r0 = match id {
        1..=3 => {
            let map_idx = check_map(st, 1)?;
            let m = &env.maps[map_idx];
            if m.map_type == BpfMapType::Ringbuf {
                return Err(EmuError::bpf_verify("a ring buffer has no elements"));
            }
            check_abs_helper_mem(st, 2, m.key_size as usize, false, env)?;
            match id {
                1 => {
                    let nid = st.next_null_id;
                    st.next_null_id += 1;
                    AbsVal::map_value_or_null(map_idx, nid)
                }
                2 => {
                    check_abs_helper_mem(st, 3, m.value_size as usize, false, env)?;
                    let _ = check_scalar(st, 4)?;
                    AbsVal::scalar(BpfBounds::unknown())
                }
                _ => AbsVal::scalar(BpfBounds::unknown()),
            }
        }
        5 | 7 | 8 | 14 => AbsVal::scalar(BpfBounds::unknown()),
        6 => {
            let sz_b = check_scalar(st, 2)?;
            if sz_b.umin == 0 || sz_b.umax > BPF_STACK_BYTES as u64 {
                return Err(EmuError::bpf_verify(
                    "R2: invalid trace_printk format size",
                ));
            }
            check_abs_helper_mem(st, 1, sz_b.umax as usize, false, env)?;
            for r in 3..=5u8 {
                if st.regs[r as usize].kind != RegType::Uninit {
                    let _ = check_scalar(st, r)?;
                }
            }
            AbsVal::scalar(BpfBounds::unknown())
        }
        23 => {
            let _ = check_scalar(st, 1)?;
            let _ = check_scalar(st, 2)?;
            AbsVal::scalar(BpfBounds::unknown())
        }
        26 => {
            let ctx = st.read_reg(1)?;
            if ctx.kind != RegType::Ctx {
                return Err(EmuError::bpf_verify("R1 is not the context"));
            }
            let _ = check_scalar(st, 2)?;
            let sz_b = check_scalar(st, 4)?;
            if sz_b.umin == 0 || sz_b.umax > BPF_STACK_BYTES as u64 {
                return Err(EmuError::bpf_verify(
                    "R4: invalid skb_load_bytes length",
                ));
            }
            check_abs_helper_mem(st, 3, sz_b.umax as usize, true, env)?;
            AbsVal::scalar(BpfBounds::unknown())
        }
        130 => {
            let map_idx = check_map(st, 1)?;
            let m = &env.maps[map_idx];
            if m.map_type != BpfMapType::Ringbuf {
                return Err(EmuError::bpf_verify("map is no ring buffer"));
            }
            let sz_b = check_scalar(st, 3)?;
            if sz_b.umin == 0 || sz_b.umax > BPF_STACK_BYTES as u64 {
                return Err(EmuError::bpf_verify(
                    "R3: invalid ringbuf_output size",
                ));
            }
            check_abs_helper_mem(st, 2, sz_b.umax as usize, false, env)?;
            let _ = check_scalar(st, 4)?;
            AbsVal::scalar(BpfBounds::unknown())
        }
        _ => {
            return Err(EmuError::bpf_verify(format!(
                "helper {id} is not modeled"
            )));
        }
    };

    st.regs[1..=5].fill(AbsVal::uninit());
    st.regs[0] = r0;
    Ok(())
}
