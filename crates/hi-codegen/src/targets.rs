//! Supported compilation target triples and immutable target metadata.

use hi_mir::Target;

use crate::error::CodegenError;

/// ELF machine constants used across codegen and linking.
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const EM_RISCV: u16 = 243;
pub const EM_BPF: u16 = 247;

/// ELF OSABI value for GNU/Linux (`ELFOSABI_GNU`).
pub const ELFOSABI_GNU: u8 = 3;

/// RISC-V ELF `e_flags`: `EF_RISCV_RVC (0x1) | EF_RISCV_FLOAT_ABI_DOUBLE (0x4)`.
pub const EF_RISCV_HILANG: u32 = 0x5;

/// Entry symbol of hosted executables and freestanding runtime images.
pub const START_SYMBOL: &str = "_start";

/// Program entry symbol called by the freestanding startup runtime.
pub const MAIN_SYMBOL: &str = "hi_main";

/// Complete immutable descriptor for one supported HILANG target triple.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetSpec {
    pub triple: &'static str,
    pub target: Target,
    /// ELF `e_machine` (`0` for WebAssembly).
    pub machine: u16,
    /// ELF `e_ident[EI_OSABI]`.
    pub osabi: u8,
    /// ELF `e_flags`.
    pub elf_flags: u32,
    /// True for bare-metal `-none-elf` targets running without an OS.
    pub freestanding: bool,
    /// Fixed load base address for freestanding `ET_EXEC` images (`0` otherwise).
    pub base: u64,
    /// Segment page alignment (`64 KiB` for hosted AArch64, `4 KiB` otherwise).
    pub page_size: u64,
}

impl TargetSpec {
    /// True if the target emits WebAssembly modules (`wasm32` or `wasm64`).
    #[inline]
    pub const fn is_wasm(self) -> bool {
        matches!(self.target, Target::Wasm32 | Target::Wasm64)
    }

    /// True if the target emits eBPF objects (`bpfel-unknown-none`).
    #[inline]
    pub const fn is_bpf(self) -> bool {
        matches!(self.target, Target::Bpf)
    }

    /// True if the target's objects are linked through the native static ELF64 linker.
    #[inline]
    pub const fn is_native(self) -> bool {
        !self.is_wasm() && !self.is_bpf()
    }

    /// Symbol name used for the compiled module's entry function on this target.
    #[inline]
    pub const fn entry_symbol(self) -> &'static str {
        if self.freestanding {
            MAIN_SYMBOL
        } else {
            START_SYMBOL
        }
    }
}

/// All 10 supported compilation target triples in canonical matrix order.
pub const TARGETS: &[TargetSpec] = &[
    TargetSpec {
        triple: "x86_64-unknown-linux-gnu",
        target: Target::X86_64,
        machine: EM_X86_64,
        osabi: ELFOSABI_GNU,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x1000,
    },
    TargetSpec {
        triple: "aarch64-unknown-linux-gnu",
        target: Target::AArch64,
        machine: EM_AARCH64,
        osabi: ELFOSABI_GNU,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x10000,
    },
    TargetSpec {
        triple: "riscv64-unknown-linux-gnu",
        target: Target::RiscV64,
        machine: EM_RISCV,
        osabi: ELFOSABI_GNU,
        elf_flags: EF_RISCV_HILANG,
        freestanding: false,
        base: 0,
        page_size: 0x1000,
    },
    // x86-64: 1 MiB mark (Multiboot)
    TargetSpec {
        triple: "x86_64-unknown-none-elf",
        target: Target::X86_64,
        machine: EM_X86_64,
        osabi: 0,
        elf_flags: 0,
        freestanding: true,
        base: 0x0010_0000,
        page_size: 0x1000,
    },
    // AArch64: QEMU virt board kernel load address (RAM at 0x4000_0000 + 512 KiB)
    TargetSpec {
        triple: "aarch64-unknown-none-elf",
        target: Target::AArch64,
        machine: EM_AARCH64,
        osabi: 0,
        elf_flags: 0,
        freestanding: true,
        base: 0x4008_0000,
        page_size: 0x1000,
    },
    // RISC-V: OpenSBI kernel entry address on QEMU virt board
    TargetSpec {
        triple: "riscv64-unknown-none-elf",
        target: Target::RiscV64,
        machine: EM_RISCV,
        osabi: 0,
        elf_flags: EF_RISCV_HILANG,
        freestanding: true,
        base: 0x8020_0000,
        page_size: 0x1000,
    },
    TargetSpec {
        triple: "wasm32-wasi",
        target: Target::Wasm32,
        machine: 0,
        osabi: 0,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x10000,
    },
    TargetSpec {
        triple: "wasm32-wasi-threads",
        target: Target::Wasm32,
        machine: 0,
        osabi: 0,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x10000,
    },
    TargetSpec {
        triple: "wasm64-wasi",
        target: Target::Wasm64,
        machine: 0,
        osabi: 0,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x10000,
    },
    TargetSpec {
        triple: "bpfel-unknown-none",
        target: Target::Bpf,
        machine: EM_BPF,
        osabi: 0,
        elf_flags: 0,
        freestanding: false,
        base: 0,
        page_size: 0x1000,
    },
];

/// Returns all 10 supported target triples in canonical order.
#[must_use]
pub fn supported_triples() -> Vec<&'static str> {
    TARGETS.iter().map(|t| t.triple).collect()
}

/// Reports whether `triple` is supported.
#[must_use]
pub fn is_supported(triple: &str) -> bool {
    lookup_target(triple).is_ok()
}

/// Reports whether `triple` is a freestanding bare-metal target.
#[must_use]
pub fn is_freestanding(triple: &str) -> bool {
    lookup_target(triple).is_ok_and(|t| t.freestanding)
}

/// Resolves `triple` to its immutable [`TargetSpec`].
pub fn lookup_target(triple: &str) -> Result<&'static TargetSpec, CodegenError> {
    TARGETS
        .iter()
        .find(|t| t.triple == triple)
        .ok_or_else(|| CodegenError::UnsupportedTarget {
            triple: triple.to_owned(),
        })
}

/// Maps a MIR function name to its ELF symbol name.
#[must_use]
pub fn symbol_name(name: &str, entry: &str) -> String {
    if !entry.is_empty() && name == entry {
        START_SYMBOL.to_owned()
    } else {
        name.strip_suffix("$body").unwrap_or(name).to_owned()
    }
}
