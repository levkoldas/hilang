//! Freestanding 64-bit x86-64 machine emulator powered by `iced-x86` with
//! demand-paged 4 KiB physical memory, COM1 16550 UART, MMIO 16550 UART,
//! QEMU `isa-debug-exit`, 64-bit IDT + interrupt injection + `IRETQ`, and
//! full scalar/packed integer, atomic, BMI1/BMI2, SSE2/SSE4.1, and AVX2 execution.

use hashbrown::HashMap;
use iced_x86::{Code, Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use object::elf::{EM_X86_64, PT_LOAD};
use object::read::elf::{ElfFile64, FileHeader as _, ProgramHeader as _};
use object::LittleEndian;

use crate::error::EmuError;

const PAGE_SHIFT: u32 = 12;
const PAGE_SIZE: usize = 1 << PAGE_SHIFT;
const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;

/// Carry flag.
pub const X86_FLAG_CF: u64 = 1 << 0;
/// Parity flag.
pub const X86_FLAG_PF: u64 = 1 << 2;
/// Auxiliary carry flag.
pub const X86_FLAG_AF: u64 = 1 << 4;
/// Zero flag.
pub const X86_FLAG_ZF: u64 = 1 << 6;
/// Sign flag.
pub const X86_FLAG_SF: u64 = 1 << 7;
/// Interrupt enable flag.
pub const X86_FLAG_IF: u64 = 1 << 9;
/// Direction flag.
pub const X86_FLAG_DF: u64 = 1 << 10;
/// Overflow flag.
pub const X86_FLAG_OF: u64 = 1 << 11;

/// Default link & load base for `x86_64-unknown-none-elf` raw binaries.
pub const X86_FREESTANDING_BASE: u64 = 0x10_0000;

/// Physical base address of the memory-mapped 16550-style UART (8 bytes).
pub const X86_MMIO_UART_BASE: u64 = 0x1000_0000;
/// Size in bytes of the memory-mapped 16550-style UART register window.
pub const X86_MMIO_UART_SIZE: u64 = 8;

/// Default maximum instruction step limit per run.
pub const X86_MAX_STEPS: usize = 500_000_000;

/// Page-level memory protection permissions for [`X86Machine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemPerm {
    pub read: bool,
    pub write: bool,
    pub exec: bool,
}

impl MemPerm {
    /// No access permitted (guard page).
    pub const NONE: Self = Self {
        read: false,
        write: false,
        exec: false,
    };
    /// Read-only data page.
    pub const RO: Self = Self {
        read: true,
        write: false,
        exec: false,
    };
    /// Read-write non-executable data page.
    pub const RW: Self = Self {
        read: true,
        write: true,
        exec: false,
    };
    /// Read-execute code page.
    pub const RX: Self = Self {
        read: true,
        write: false,
        exec: true,
    };
    /// Full read-write-execute page (default for demand-paged memory).
    pub const RWX: Self = Self {
        read: true,
        write: true,
        exec: true,
    };
}

/// Pluggable memory-mapped I/O device registered on [`X86Machine`].
pub trait MmioDevice: Send {
    /// Reads `width` bytes (`1`, `2`, `4`, or `8`) at byte `offset` relative to the region base.
    fn read(&mut self, offset: u64, width: usize) -> u64;

    /// Writes `width` bytes (`1`, `2`, `4`, or `8`) at byte `offset` relative to the region base.
    fn write(&mut self, offset: u64, width: usize, value: u64);
}

struct MmioRegion {
    base: u64,
    size: u64,
    device: Box<dyn MmioDevice>,
}

/// One recorded access to a memory-mapped device register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmioAccess {
    pub addr: u64,
    pub width: usize,
    pub value: u64,
    pub write: bool,
}

/// Summary outcome returned by [`run_x86_elf`], [`run_x86_bin`], and [`run_x86_hex`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X86Outcome {
    pub exit_code: i32,
    pub stdout: String,
    pub signal: Option<String>,
    pub steps: usize,
    pub mmio_log: Vec<MmioAccess>,
}

/// Demand-paged 64-bit x86-64 freestanding machine emulator.
pub struct X86Machine {
    /// General-purpose registers `RAX..R15` in Intel encoding order.
    pub regs: [u64; 16],
    /// Low 128-bit SIMD registers `XMM0..XMM15`.
    pub xmm: [u128; 16],
    /// Upper 128-bit lanes of `YMM0..YMM15` (for AVX/AVX2 instructions).
    pub ymm_hi: [u128; 16],
    pub rip: u64,
    pub rflags: u64,
    pub cs: u16,

    pub idtr_base: u64,
    pub idtr_limit: u16,
    pub idt_loaded: bool,

    pages: HashMap<u64, Box<[u8; PAGE_SIZE]>>,
    prot: HashMap<u64, MemPerm>,
    mmio_regions: Vec<MmioRegion>,
    current_pc: u64,
    faulted: bool,
    in_fault_delivery: bool,

    pub stdout: Vec<u8>,
    pub mmio_log: Vec<MmioAccess>,
    pub halted: bool,
    pub exit_code: i32,
    pub signal: Option<String>,
    pub steps: usize,
}

impl std::fmt::Debug for X86Machine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("X86Machine")
            .field("rip", &format_args!("{:#x}", self.rip))
            .field("rflags", &format_args!("{:#x}", self.rflags))
            .field("cs", &self.cs)
            .field("idt_loaded", &self.idt_loaded)
            .field("pages", &self.pages.len())
            .field("protected_pages", &self.prot.len())
            .field("mmio_regions", &self.mmio_regions.len())
            .field("halted", &self.halted)
            .field("exit_code", &self.exit_code)
            .field("signal", &self.signal)
            .field("steps", &self.steps)
            .finish()
    }
}

impl Default for X86Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl X86Machine {
    /// Creates an initialized 64-bit x86-64 machine ready to load an image.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: [0; 16],
            xmm: [0; 16],
            ymm_hi: [0; 16],
            rip: 0,
            rflags: 0x2, // reserved bit 1 always set
            cs: 0x08,
            idtr_base: 0,
            idtr_limit: 0,
            idt_loaded: false,
            pages: HashMap::new(),
            prot: HashMap::new(),
            mmio_regions: Vec::new(),
            current_pc: 0,
            faulted: false,
            in_fault_delivery: false,
            stdout: Vec::new(),
            mmio_log: Vec::new(),
            halted: false,
            exit_code: 0,
            signal: None,
            steps: 0,
        }
    }

    /// Configures page-level permissions (`MemPerm`) for all 4 KiB pages overlapping
    /// `[base, base + size)`. Pages not configured default to [`MemPerm::RWX`].
    pub fn protect_range(&mut self, base: u64, size: u64, perm: MemPerm) {
        if size == 0 {
            return;
        }
        let start_page = base >> PAGE_SHIFT;
        let end_page = base.saturating_add(size - 1) >> PAGE_SHIFT;
        for page in start_page..=end_page {
            self.prot.insert(page, perm);
        }
    }

    /// Marks the 4 KiB page containing `addr` as an inaccessible guard page ([`MemPerm::NONE`]).
    pub fn add_guard_page(&mut self, addr: u64) {
        self.prot.insert(addr >> PAGE_SHIFT, MemPerm::NONE);
    }

    /// Installs `guard_pages` inaccessible 4 KiB guard pages immediately below `stack_bottom`
    /// (`[stack_bottom - guard_pages * 4096, stack_bottom)`).
    pub fn set_stack_guard(&mut self, stack_bottom: u64, guard_pages: u64) {
        if guard_pages == 0 {
            return;
        }
        let bytes = guard_pages.saturating_mul(PAGE_SIZE as u64);
        let start = stack_bottom.saturating_sub(bytes);
        if start < stack_bottom {
            self.protect_range(start, stack_bottom - start, MemPerm::NONE);
        }
    }

    /// Registers a pluggable MMIO device covering `[base, base + size)`.
    /// Rejects zero-size, overflowing, or overlapping ranges (including the default
    /// 16550 UART at [`X86_MMIO_UART_BASE`]).
    pub fn register_mmio(
        &mut self,
        base: u64,
        size: u64,
        device: impl MmioDevice + 'static,
    ) -> Result<(), EmuError> {
        if size == 0 {
            return Err(EmuError::x86("MMIO region size must be non-zero"));
        }
        let end = base
            .checked_add(size)
            .ok_or_else(|| EmuError::x86("MMIO region address overflow"))?;
        let uart_end = X86_MMIO_UART_BASE + X86_MMIO_UART_SIZE;
        if base < uart_end && end > X86_MMIO_UART_BASE {
            return Err(EmuError::x86(format!(
                "MMIO region [{base:#x}, {end:#x}) overlaps built-in UART"
            )));
        }
        for reg in &self.mmio_regions {
            let reg_end = reg.base + reg.size;
            if base < reg_end && end > reg.base {
                return Err(EmuError::x86(format!(
                    "MMIO region [{base:#x}, {end:#x}) overlaps existing region [{:#x}, {reg_end:#x})",
                    reg.base
                )));
            }
        }
        self.mmio_regions.push(MmioRegion {
            base,
            size,
            device: Box::new(device),
        });
        Ok(())
    }

    /// Returns captured UART console output as a UTF-8 string (lossy).
    #[must_use]
    pub fn stdout_str(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    /// Converts the machine's current completion state into an [`X86Outcome`].
    #[must_use]
    pub fn outcome(&self) -> X86Outcome {
        X86Outcome {
            exit_code: self.exit_code,
            stdout: self.stdout_str(),
            signal: self.signal.clone(),
            steps: self.steps,
            mmio_log: self.mmio_log.clone(),
        }
    }

    fn mmio_uart(addr: u64, size: usize) -> (bool, bool) {
        let Some(end) = addr.checked_add(size as u64) else {
            return (false, false);
        };
        let uart_end = X86_MMIO_UART_BASE + X86_MMIO_UART_SIZE;
        if end <= X86_MMIO_UART_BASE || addr >= uart_end {
            return (false, false);
        }
        (true, addr >= X86_MMIO_UART_BASE && end <= uart_end)
    }

    fn bus_error(&mut self) {
        self.faulted = true;
        self.halted = true;
        self.exit_code = 135;
        self.signal = Some("SIGBUS".to_owned());
    }

    fn segv_halt(&mut self) {
        self.faulted = true;
        self.halted = true;
        self.exit_code = 139;
        self.signal = Some("SIGSEGV".to_owned());
    }

    fn check_mem_perm(&mut self, addr: u64, size: usize, write: bool, exec: bool) -> bool {
        if self.prot.is_empty() || size == 0 {
            return true;
        }
        let Some(last) = addr.checked_add((size - 1) as u64) else {
            self.segv_halt();
            return false;
        };
        let start_page = addr >> PAGE_SHIFT;
        let end_page = last >> PAGE_SHIFT;
        for page in start_page..=end_page {
            if let Some(&perm) = self.prot.get(&page) {
                let ok = if exec {
                    perm.exec
                } else if write {
                    perm.write
                } else {
                    perm.read
                };
                if !ok {
                    let present = perm.read || perm.write || perm.exec;
                    self.page_fault(present, write, exec);
                    return false;
                }
            }
        }
        true
    }

    fn page_fault(&mut self, present: bool, write: bool, exec: bool) {
        self.faulted = true;
        if self.idt_loaded && !self.in_fault_delivery {
            let mut err_code = 0u64;
            if present {
                err_code |= 1 << 0; // P
            }
            if write {
                err_code |= 1 << 1; // W/R
            }
            if exec {
                err_code |= 1 << 4; // I/D
            }
            self.in_fault_delivery = true;
            self.rip = self.current_pc;
            let res = self.inject_interrupt(14, true, err_code);
            self.in_fault_delivery = false;
            if res.is_ok() && !self.halted {
                return;
            }
        }
        self.segv_halt();
    }

    fn find_mmio_region(&self, addr: u64, size: usize) -> Option<(usize, bool)> {
        if self.mmio_regions.is_empty() {
            return None;
        }
        let end = addr.checked_add(size as u64)?;
        for (idx, reg) in self.mmio_regions.iter().enumerate() {
            let reg_end = reg.base + reg.size;
            if end <= reg.base || addr >= reg_end {
                continue;
            }
            return Some((idx, addr >= reg.base && end <= reg_end));
        }
        None
    }

    fn page_mut(&mut self, addr: u64) -> &mut [u8; PAGE_SIZE] {
        let key = addr >> PAGE_SHIFT;
        self.pages
            .entry(key)
            .or_insert_with(|| Box::new([0u8; PAGE_SIZE]))
    }

    /// Reads raw physical bytes without triggering MMIO (used for instruction fetch & IDT reads).
    pub fn read_bytes(&self, mut addr: u64, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            let key = addr >> PAGE_SHIFT;
            let off = (addr & PAGE_MASK) as usize;
            let n = dst.len().min(PAGE_SIZE - off);
            if let Some(page) = self.pages.get(&key) {
                dst[..n].copy_from_slice(&page[off..off + n]);
            } else {
                dst[..n].fill(0);
            }
            dst = &mut dst[n..];
            addr = addr.wrapping_add(n as u64);
        }
    }

    /// Writes raw physical bytes into demand-paged memory (used by image loaders).
    pub fn write_bytes(&mut self, mut addr: u64, mut src: &[u8]) {
        while !src.is_empty() {
            let off = (addr & PAGE_MASK) as usize;
            let n = src.len().min(PAGE_SIZE - off);
            let page = self.page_mut(addr);
            page[off..off + n].copy_from_slice(&src[..n]);
            src = &src[n..];
            addr = addr.wrapping_add(n as u64);
        }
    }

    /// Reads a 1-, 2-, 4-, or 8-byte little-endian integer with MMIO and page-protection handling.
    pub fn read_uint(&mut self, addr: u64, size: usize) -> u64 {
        let (dev, inside) = Self::mmio_uart(addr, size);
        if dev {
            if !inside {
                self.bus_error();
                return 0;
            }
            let v = if addr == X86_MMIO_UART_BASE + 5 {
                0x60 // LSR: TX holding & shift registers empty
            } else {
                0
            };
            self.mmio_log.push(MmioAccess {
                addr,
                width: size,
                value: v,
                write: false,
            });
            return v;
        }
        if let Some((idx, inside)) = self.find_mmio_region(addr, size) {
            if !inside {
                self.bus_error();
                return 0;
            }
            let offset = addr - self.mmio_regions[idx].base;
            let raw = self.mmio_regions[idx].device.read(offset, size);
            let v = mask_size(raw, size);
            self.mmio_log.push(MmioAccess {
                addr,
                width: size,
                value: v,
                write: false,
            });
            return v;
        }
        if !self.check_mem_perm(addr, size, false, false) {
            return 0;
        }
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf[..size]);
        match size {
            1 => u64::from(buf[0]),
            2 => u64::from(u16::from_le_bytes([buf[0], buf[1]])),
            4 => u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
            _ => u64::from_le_bytes(buf),
        }
    }

    /// Writes a 1-, 2-, 4-, or 8-byte little-endian integer with MMIO and page-protection handling.
    pub fn write_uint(&mut self, addr: u64, size: usize, val: u64) {
        let (dev, inside) = Self::mmio_uart(addr, size);
        if dev {
            if !inside {
                self.bus_error();
                return;
            }
            let masked = mask_size(val, size);
            self.mmio_log.push(MmioAccess {
                addr,
                width: size,
                value: masked,
                write: true,
            });
            if addr == X86_MMIO_UART_BASE {
                self.stdout.push(masked as u8);
            }
            return;
        }
        if let Some((idx, inside)) = self.find_mmio_region(addr, size) {
            if !inside {
                self.bus_error();
                return;
            }
            let offset = addr - self.mmio_regions[idx].base;
            let masked = mask_size(val, size);
            self.mmio_regions[idx].device.write(offset, size, masked);
            self.mmio_log.push(MmioAccess {
                addr,
                width: size,
                value: masked,
                write: true,
            });
            return;
        }
        if !self.check_mem_perm(addr, size, true, false) {
            return;
        }
        let buf = val.to_le_bytes();
        self.write_bytes(addr, &buf[..size]);
    }

    fn read_u128(&mut self, addr: u64) -> u128 {
        let (dev, _) = Self::mmio_uart(addr, 16);
        if dev || self.find_mmio_region(addr, 16).is_some() {
            self.bus_error();
            return 0;
        }
        if !self.check_mem_perm(addr, 16, false, false) {
            return 0;
        }
        let mut buf = [0u8; 16];
        self.read_bytes(addr, &mut buf);
        u128::from_le_bytes(buf)
    }

    fn write_u128(&mut self, addr: u64, v: u128) {
        let (dev, _) = Self::mmio_uart(addr, 16);
        if dev || self.find_mmio_region(addr, 16).is_some() {
            self.bus_error();
            return;
        }
        if !self.check_mem_perm(addr, 16, true, false) {
            return;
        }
        self.write_bytes(addr, &v.to_le_bytes());
    }

    fn read_u256(&mut self, addr: u64) -> [u128; 2] {
        [self.read_u128(addr), self.read_u128(addr.wrapping_add(16))]
    }

    fn write_u256(&mut self, addr: u64, v: [u128; 2]) {
        self.write_u128(addr, v[0]);
        self.write_u128(addr.wrapping_add(16), v[1]);
    }

    fn push64(&mut self, v: u64) {
        self.regs[4] = self.regs[4].wrapping_sub(8);
        let rsp = self.regs[4];
        self.write_uint(rsp, 8, v);
    }

    fn pop64(&mut self) -> u64 {
        let rsp = self.regs[4];
        let v = self.read_uint(rsp, 8);
        self.regs[4] = self.regs[4].wrapping_add(8);
        v
    }

    /// Loads all `PT_LOAD` segments of an `EM_X86_64` ELF64 image and sets `RIP`
    /// to `e_entry`.
    pub fn load_elf(&mut self, elf_bytes: &[u8]) -> Result<(), EmuError> {
        let elf = ElfFile64::<LittleEndian>::parse(elf_bytes)
            .map_err(|e| EmuError::x86(format!("elf: {e}")))?;
        let hdr = elf.elf_header();
        if hdr.e_machine(LittleEndian) != EM_X86_64 {
            return Err(EmuError::x86(format!(
                "elf: machine {} is not EM_X86_64",
                hdr.e_machine(LittleEndian)
            )));
        }
        let mut loaded = 0usize;
        for ph in elf.elf_program_headers() {
            if ph.p_type(LittleEndian) != PT_LOAD {
                continue;
            }
            let filesz = ph.p_filesz(LittleEndian) as usize;
            let off = ph.p_offset(LittleEndian) as usize;
            if filesz > 0 {
                if off.checked_add(filesz).is_none_or(|end| end > elf_bytes.len()) {
                    return Err(EmuError::x86("elf: PT_LOAD overruns file"));
                }
                self.write_bytes(ph.p_vaddr(LittleEndian), &elf_bytes[off..off + filesz]);
            }
            loaded += 1;
        }
        if loaded == 0 {
            return Err(EmuError::x86("elf: no PT_LOAD segments"));
        }
        self.rip = hdr.e_entry(LittleEndian);
        Ok(())
    }

    /// Loads a flat firmware binary (`--image=bin`) at `load_addr` and sets `RIP = load_addr`.
    pub fn load_bin(&mut self, bin: &[u8], load_addr: u64) -> Result<(), EmuError> {
        if bin.is_empty() {
            return Err(EmuError::x86("empty raw image"));
        }
        self.write_bytes(load_addr, bin);
        self.rip = load_addr;
        Ok(())
    }

    /// Loads an Intel HEX firmware image (`--image=hex`) via `hi_codegen::parse_intel_hex`.
    pub fn load_hex(&mut self, hex_bytes: &[u8]) -> Result<(), EmuError> {
        let text = std::str::from_utf8(hex_bytes)
            .map_err(|e| EmuError::x86(format!("ihex utf8: {e}")))?;
        let decoded = hi_codegen::parse_intel_hex(text)
            .map_err(|e| EmuError::x86(format!("ihex: {e}")))?;
        if decoded.bytes.is_empty() && decoded.start_linear_address.is_none() {
            return Err(EmuError::x86("ihex: no data records"));
        }
        // Batch contiguous runs into write_bytes for speed.
        let mut iter = decoded.bytes.iter().peekable();
        while let Some((&start_addr, &first)) = iter.next() {
            let mut run = vec![first];
            let mut expected = start_addr + 1;
            while let Some(&(&next_addr, &b)) = iter.peek() {
                if next_addr == expected {
                    run.push(b);
                    expected += 1;
                    iter.next();
                } else {
                    break;
                }
            }
            self.write_bytes(start_addr, &run);
        }
        if let Some(entry) = decoded.start_linear_address {
            self.rip = u64::from(entry);
        } else if let Some((&min_addr, _)) = decoded.bytes.first_key_value() {
            self.rip = min_addr;
        } else {
            return Err(EmuError::x86("ihex: no entry or data records"));
        }
        Ok(())
    }

    /// Decodes the 64-bit handler address from IDT gate `vector`.
    pub fn idt_gate_address(&self, vector: u8) -> Result<u64, EmuError> {
        if !self.idt_loaded {
            return Err(EmuError::x86("IDT not loaded"));
        }
        let off = u64::from(vector) * 16;
        if off + 15 > u64::from(self.idtr_limit) {
            return Err(EmuError::x86(format!(
                "vector {vector} exceeds IDT limit {}",
                self.idtr_limit
            )));
        }
        let mut gate = [0u8; 16];
        self.read_bytes(self.idtr_base.wrapping_add(off), &mut gate);
        if gate[5] & 0x80 == 0 {
            return Err(EmuError::x86(format!("IDT gate {vector} not present")));
        }
        let lo = u64::from(u16::from_le_bytes([gate[0], gate[1]]));
        let mid = u64::from(u16::from_le_bytes([gate[6], gate[7]]));
        let hi = u64::from(u32::from_le_bytes([gate[8], gate[9], gate[10], gate[11]]));
        Ok(lo | (mid << 16) | (hi << 32))
    }

    /// Injects hardware interrupt or exception `vector` through the loaded 64-bit IDT,
    /// aligning RSP to 16 bytes, pushing the x86-64 interrupt frame (`SS`, `RSP`, `RFLAGS`,
    /// `CS`, `RIP`, optional `err_code`), clearing `IF`, and jumping to the gate handler.
    pub fn inject_interrupt(
        &mut self,
        vector: u8,
        has_err_code: bool,
        err_code: u64,
    ) -> Result<(), EmuError> {
        let target = self.idt_gate_address(vector)?;
        let old_rsp = self.regs[4];
        self.regs[4] &= !0xf;
        self.push64(0); // SS
        self.push64(old_rsp);
        self.push64(self.rflags);
        self.push64(u64::from(self.cs));
        self.push64(self.rip);
        if has_err_code {
            self.push64(err_code);
        }
        self.rflags &= !X86_FLAG_IF;
        self.rip = target;
        Ok(())
    }

    /// Runs until halted (`out 0xf4`, `HLT`, `UD2`, bus error, divide fault) or step limit.
    /// Pass `0` to use [`X86_MAX_STEPS`].
    pub fn run(&mut self, max_steps: usize) -> Result<(), EmuError> {
        let limit = if max_steps == 0 {
            X86_MAX_STEPS
        } else {
            max_steps
        };
        while !self.halted && self.steps < limit {
            self.step()?;
        }
        if !self.halted {
            return Err(EmuError::x86(format!(
                "exceeded {limit} step limit at RIP={:#x}",
                self.rip
            )));
        }
        Ok(())
    }

    /// Runs until `stop(self)` returns `true`, the machine halts, or `max_steps` elapses.
    pub fn run_until<F>(&mut self, max_steps: usize, mut stop: F) -> Result<(), EmuError>
    where
        F: FnMut(&Self) -> bool,
    {
        let limit = if max_steps == 0 {
            X86_MAX_STEPS
        } else {
            max_steps
        };
        while !self.halted && self.steps < limit {
            if stop(self) {
                return Ok(());
            }
            self.step()?;
        }
        Ok(())
    }

    /// Decodes and executes one x86-64 instruction at `RIP`.
    pub fn step(&mut self) -> Result<(), EmuError> {
        let mut fetch = [0u8; 15];
        let pc = self.rip;
        self.current_pc = pc;
        self.faulted = false;
        self.steps += 1;

        if !self.check_mem_perm(pc, 1, false, true) {
            return Ok(());
        }
        self.read_bytes(pc, &mut fetch);

        let mut decoder = Decoder::with_ip(64, &fetch, pc, DecoderOptions::NONE);
        let mut insn = Instruction::default();
        decoder.decode_out(&mut insn);
        if insn.is_invalid() {
            return Err(EmuError::x86(format!(
                "decode error at {pc:#x} (bytes {:02x?})",
                &fetch[..8]
            )));
        }
        if !self.check_mem_perm(pc, insn.len(), false, true) {
            return Ok(());
        }

        self.rip = insn.next_ip();
        self.exec(&insn, pc)
    }

    fn exec(&mut self, insn: &Instruction, pc: u64) -> Result<(), EmuError> {
        match insn.mnemonic() {
            Mnemonic::Nop
            | Mnemonic::Fnop
            | Mnemonic::Endbr64
            | Mnemonic::Endbr32
            | Mnemonic::Pause
            | Mnemonic::Mfence
            | Mnemonic::Lfence
            | Mnemonic::Sfence
            | Mnemonic::Prefetcht0
            | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2
            | Mnemonic::Prefetchnta
            | Mnemonic::Prefetchw
            | Mnemonic::Prefetchwt1 => Ok(()),
            Mnemonic::Cpuid => {
                let leaf = self.regs[0] as u32;
                let subleaf = self.regs[1] as u32;
                let (eax, ebx, ecx, edx): (u32, u32, u32, u32) = match (leaf, subleaf) {
                    (0, _) => (7, 0x756e_6547, 0x6c65_746e, 0x4965_6e69), // GenuineIntel
                    (1, _) => (
                        0x0003_06c3,
                        0,
                        (1 << 0) | (1 << 9) | (1 << 19) | (1 << 20) | (1 << 23) | (1 << 28),
                        (1 << 4) | (1 << 15) | (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26),
                    ),
                    (7, 0) => (0, (1 << 3) | (1 << 5) | (1 << 8), 0, 0), // BMI1, AVX2, BMI2
                    (0x8000_0000, _) => (0x8000_0001, 0, 0, 0),
                    (0x8000_0001, _) => (0, 0, 1 << 5, 1 << 29), // LZCNT, LM
                    _ => (0, 0, 0, 0),
                };
                self.regs[0] = u64::from(eax);
                self.regs[3] = u64::from(ebx);
                self.regs[1] = u64::from(ecx);
                self.regs[2] = u64::from(edx);
                Ok(())
            }
            Mnemonic::Rdtsc => {
                let tsc = self.steps as u64;
                self.regs[0] = tsc & 0xffff_ffff;
                self.regs[2] = tsc >> 32;
                Ok(())
            }
            Mnemonic::Rdtscp => {
                let tsc = self.steps as u64;
                self.regs[0] = tsc & 0xffff_ffff;
                self.regs[2] = tsc >> 32;
                self.regs[1] = 0;
                Ok(())
            }
            Mnemonic::Vzeroupper => {
                self.ymm_hi = [0; 16];
                Ok(())
            }
            Mnemonic::Cld => {
                self.rflags &= !X86_FLAG_DF;
                Ok(())
            }
            Mnemonic::Std => {
                self.rflags |= X86_FLAG_DF;
                Ok(())
            }
            Mnemonic::Cli => {
                self.rflags &= !X86_FLAG_IF;
                Ok(())
            }
            Mnemonic::Sti => {
                self.rflags |= X86_FLAG_IF;
                Ok(())
            }
            Mnemonic::Hlt => {
                self.halted = true;
                Ok(())
            }
            Mnemonic::Ud2 => {
                if self.idt_loaded {
                    self.rip = pc;
                    self.inject_interrupt(6, false, 0)
                } else {
                    self.halted = true;
                    self.exit_code = 132;
                    self.signal = Some("SIGILL".to_owned());
                    Ok(())
                }
            }
            Mnemonic::Int => {
                let vec = insn.immediate8();
                self.inject_interrupt(vec, false, 0)
            }
            Mnemonic::Int3 => {
                if self.idt_loaded {
                    self.inject_interrupt(3, false, 0)
                } else {
                    self.halted = true;
                    self.exit_code = 133;
                    self.signal = Some("SIGTRAP".to_owned());
                    Ok(())
                }
            }
            Mnemonic::Lidt => {
                let addr = self.eff_addr(insn)?;
                self.idtr_limit = self.read_uint(addr, 2) as u16;
                self.idtr_base = self.read_uint(addr.wrapping_add(2), 8);
                self.idt_loaded = true;
                Ok(())
            }
            Mnemonic::Stosb => {
                self.exec_stos(1, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Stosw => {
                self.exec_stos(2, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Stosd => {
                self.exec_stos(4, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Stosq => {
                self.exec_stos(8, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Movsb => {
                self.exec_movs(1, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Movsw => {
                self.exec_movs(2, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Movsq => {
                self.exec_movs(8, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::Movsd if insn.code() == Code::Movsd_m32_m32 => {
                self.exec_movs(4, insn.has_rep_prefix());
                Ok(())
            }
            Mnemonic::In => {
                let sz = self.op_size_of(insn, 0);
                let port = self.read_op(insn, 1, 2)? as u16;
                let val = self.port_in(port);
                self.write_op(insn, 0, val, sz)
            }
            Mnemonic::Out => {
                let sz = self.op_size_of(insn, 1);
                let port = self.read_op(insn, 0, 2)? as u16;
                let val = self.read_op(insn, 1, sz)?;
                self.port_out(port, val);
                Ok(())
            }
            Mnemonic::Mov => {
                let sz = self.op_size(insn);
                let val = self.read_op(insn, 1, sz)?;
                self.write_op(insn, 0, val, sz)
            }
            Mnemonic::Movzx => {
                let dst_sz = self.op_size_of(insn, 0);
                let src_sz = self.op_size_of(insn, 1);
                let val = self.read_op(insn, 1, src_sz)?;
                self.write_op(insn, 0, mask_size(val, src_sz), dst_sz)
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let dst_sz = self.op_size_of(insn, 0);
                let src_sz = self.op_size_of(insn, 1);
                let val = sign_extend(self.read_op(insn, 1, src_sz)?, src_sz);
                self.write_op(insn, 0, val, dst_sz)
            }
            Mnemonic::Lea => {
                let addr = self.eff_addr(insn)?;
                let dst_sz = self.op_size_of(insn, 0);
                self.write_op(insn, 0, addr, dst_sz)
            }
            Mnemonic::Xchg => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                self.write_op(insn, 0, b, sz)?;
                self.write_op(insn, 1, a, sz)
            }
            Mnemonic::Bswap => {
                let sz = self.op_size_of(insn, 0);
                let v = self.read_op(insn, 0, sz)?;
                let swapped = match sz {
                    4 => u64::from((v as u32).swap_bytes()),
                    8 => v.swap_bytes(),
                    _ => u64::from((v as u16).swap_bytes()),
                };
                self.write_op(insn, 0, swapped, sz)
            }
            Mnemonic::Push => {
                let sz = self.op_size_of(insn, 0);
                let val = if insn.op0_kind() == OpKind::Register || insn.op0_kind() == OpKind::Memory {
                    self.read_op(insn, 0, sz)?
                } else {
                    read_imm(insn, 0)
                };
                self.push64(val);
                Ok(())
            }
            Mnemonic::Pop => {
                let val = self.pop64();
                self.write_op(insn, 0, val, 8)
            }
            Mnemonic::Call => {
                let target = self.branch_target(insn)?;
                let ret_ip = self.rip;
                self.push64(ret_ip);
                self.rip = target;
                Ok(())
            }
            Mnemonic::Ret => {
                let target = self.pop64();
                if insn.op_count() == 1 {
                    let pop_bytes = read_imm(insn, 0);
                    self.regs[4] = self.regs[4].wrapping_add(pop_bytes);
                }
                self.rip = target;
                Ok(())
            }
            Mnemonic::Iretq | Mnemonic::Iretd | Mnemonic::Iret => {
                let rip = self.pop64();
                let cs = self.pop64();
                let rflags = self.pop64();
                let rsp = self.pop64();
                let _ss = self.pop64();
                self.rip = rip;
                self.cs = cs as u16;
                self.rflags = rflags | 0x2;
                self.regs[4] = rsp;
                Ok(())
            }
            Mnemonic::Jmp => {
                self.rip = self.branch_target(insn)?;
                Ok(())
            }
            Mnemonic::Ja
            | Mnemonic::Jae
            | Mnemonic::Jb
            | Mnemonic::Jbe
            | Mnemonic::Je
            | Mnemonic::Jg
            | Mnemonic::Jge
            | Mnemonic::Jl
            | Mnemonic::Jle
            | Mnemonic::Jne
            | Mnemonic::Jno
            | Mnemonic::Jnp
            | Mnemonic::Jns
            | Mnemonic::Jo
            | Mnemonic::Jp
            | Mnemonic::Js => {
                if self.eval_cond(insn.mnemonic()) {
                    self.rip = self.branch_target(insn)?;
                }
                Ok(())
            }
            Mnemonic::Cmova
            | Mnemonic::Cmovae
            | Mnemonic::Cmovb
            | Mnemonic::Cmovbe
            | Mnemonic::Cmove
            | Mnemonic::Cmovg
            | Mnemonic::Cmovge
            | Mnemonic::Cmovl
            | Mnemonic::Cmovle
            | Mnemonic::Cmovne
            | Mnemonic::Cmovno
            | Mnemonic::Cmovnp
            | Mnemonic::Cmovns
            | Mnemonic::Cmovo
            | Mnemonic::Cmovp
            | Mnemonic::Cmovs => {
                let sz = self.op_size(insn);
                let val = self.read_op(insn, 1, sz)?;
                if self.eval_cond(insn.mnemonic()) {
                    self.write_op(insn, 0, val, sz)
                } else {
                    if sz == 4
                        && insn.op0_kind() == OpKind::Register
                        && let Some((idx, 4, false)) = gpr_info(insn.op0_register())
                    {
                        self.regs[idx] = u64::from(self.regs[idx] as u32);
                    }
                    Ok(())
                }
            }
            Mnemonic::Seta
            | Mnemonic::Setae
            | Mnemonic::Setb
            | Mnemonic::Setbe
            | Mnemonic::Sete
            | Mnemonic::Setg
            | Mnemonic::Setge
            | Mnemonic::Setl
            | Mnemonic::Setle
            | Mnemonic::Setne
            | Mnemonic::Setno
            | Mnemonic::Setnp
            | Mnemonic::Setns
            | Mnemonic::Seto
            | Mnemonic::Setp
            | Mnemonic::Sets => {
                let v = u64::from(self.eval_cond(insn.mnemonic()));
                self.write_op(insn, 0, v, 1)
            }
            Mnemonic::Add => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = self.add_with_flags(a, b, 0, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Adc => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let c = u64::from((self.rflags & X86_FLAG_CF) != 0);
                let res = self.add_with_flags(a, b, c, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Sub => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = self.sub_with_flags(a, b, 0, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Sbb => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let c = u64::from((self.rflags & X86_FLAG_CF) != 0);
                let res = self.sub_with_flags(a, b, c, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Cmp => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let _ = self.sub_with_flags(a, b, 0, sz);
                Ok(())
            }
            Mnemonic::Inc => {
                let sz = self.op_size(insn);
                let cf = self.rflags & X86_FLAG_CF;
                let a = self.read_op(insn, 0, sz)?;
                let res = self.add_with_flags(a, 1, 0, sz);
                self.rflags = (self.rflags & !X86_FLAG_CF) | cf;
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Dec => {
                let sz = self.op_size(insn);
                let cf = self.rflags & X86_FLAG_CF;
                let a = self.read_op(insn, 0, sz)?;
                let res = self.sub_with_flags(a, 1, 0, sz);
                self.rflags = (self.rflags & !X86_FLAG_CF) | cf;
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Neg => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let res = self.sub_with_flags(0, a, 0, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Not => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                self.write_op(insn, 0, !a, sz)
            }
            Mnemonic::And => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = a & b;
                self.set_flags_logic(res, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Or => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = a | b;
                self.set_flags_logic(res, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Xor => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = a ^ b;
                self.set_flags_logic(res, sz);
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Test => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                self.set_flags_logic(a & b, sz);
                Ok(())
            }
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror => {
                self.exec_shift(insn)
            }
            Mnemonic::Shld | Mnemonic::Shrd => self.exec_double_shift(insn),
            Mnemonic::Imul => self.exec_imul(insn),
            Mnemonic::Mul => self.exec_mul(insn),
            Mnemonic::Idiv => self.exec_idiv(insn),
            Mnemonic::Div => self.exec_div(insn),
            Mnemonic::Cbw => {
                let v = (self.regs[0] as i8) as i16 as u16;
                self.write_gpr(0, 2, false, u64::from(v));
                Ok(())
            }
            Mnemonic::Cwde => {
                let v = (self.regs[0] as i16) as i32 as u32;
                self.write_gpr(0, 4, false, u64::from(v));
                Ok(())
            }
            Mnemonic::Cdqe => {
                self.regs[0] = (self.regs[0] as i32) as i64 as u64;
                Ok(())
            }
            Mnemonic::Cwd => {
                let sign = if (self.regs[0] as i16) < 0 { 0xffff } else { 0 };
                self.write_gpr(2, 2, false, sign);
                Ok(())
            }
            Mnemonic::Cdq => {
                self.regs[2] = if (self.regs[0] as i32) < 0 {
                    0xffff_ffff
                } else {
                    0
                };
                Ok(())
            }
            Mnemonic::Cqo => {
                self.regs[2] = if (self.regs[0] as i64) < 0 {
                    u64::MAX
                } else {
                    0
                };
                Ok(())
            }
            Mnemonic::Popcnt => {
                let sz = self.op_size(insn);
                let v = mask_size(self.read_op(insn, 1, sz)?, sz);
                let cnt = u64::from(v.count_ones());
                self.write_op(insn, 0, cnt, sz)?;
                self.rflags &= !(X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_SF | X86_FLAG_PF | X86_FLAG_AF | X86_FLAG_ZF);
                if v == 0 {
                    self.rflags |= X86_FLAG_ZF;
                }
                Ok(())
            }
            Mnemonic::Tzcnt | Mnemonic::Bsf => {
                let sz = self.op_size(insn);
                let v = mask_size(self.read_op(insn, 1, sz)?, sz);
                if v == 0 {
                    self.rflags |= X86_FLAG_ZF;
                    if insn.mnemonic() == Mnemonic::Tzcnt {
                        self.rflags |= X86_FLAG_CF;
                        self.write_op(insn, 0, (sz * 8) as u64, sz)?;
                    }
                } else {
                    self.rflags &= !(X86_FLAG_ZF | X86_FLAG_CF);
                    self.write_op(insn, 0, u64::from(v.trailing_zeros()), sz)?;
                }
                Ok(())
            }
            Mnemonic::Lzcnt => {
                let sz = self.op_size(insn);
                let v = mask_size(self.read_op(insn, 1, sz)?, sz);
                if v == 0 {
                    self.rflags |= X86_FLAG_CF;
                    self.rflags &= !X86_FLAG_ZF;
                    self.write_op(insn, 0, (sz * 8) as u64, sz)?;
                } else {
                    let cnt = u64::from(v.leading_zeros()) - (64 - (sz * 8) as u64);
                    self.rflags &= !(X86_FLAG_CF | X86_FLAG_ZF);
                    if cnt == 0 {
                        self.rflags |= X86_FLAG_ZF;
                    }
                    self.write_op(insn, 0, cnt, sz)?;
                }
                Ok(())
            }
            Mnemonic::Bsr => {
                let sz = self.op_size(insn);
                let v = mask_size(self.read_op(insn, 1, sz)?, sz);
                if v == 0 {
                    self.rflags |= X86_FLAG_ZF;
                } else {
                    self.rflags &= !X86_FLAG_ZF;
                    self.write_op(insn, 0, u64::from(63 - v.leading_zeros()), sz)?;
                }
                Ok(())
            }
            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                let sz = self.op_size(insn);
                let bits = (sz * 8) as u64;
                let a = mask_size(self.read_op(insn, 0, sz)?, sz);
                let bit = self.read_op(insn, 1, sz)? % bits;
                let mask = 1u64 << bit;
                if (a & mask) != 0 {
                    self.rflags |= X86_FLAG_CF;
                } else {
                    self.rflags &= !X86_FLAG_CF;
                }
                match insn.mnemonic() {
                    Mnemonic::Bts => self.write_op(insn, 0, a | mask, sz),
                    Mnemonic::Btr => self.write_op(insn, 0, a & !mask, sz),
                    Mnemonic::Btc => self.write_op(insn, 0, a ^ mask, sz),
                    _ => Ok(()),
                }
            }
            Mnemonic::Andn => {
                let sz = self.op_size_of(insn, 0);
                let a = mask_size(self.read_op(insn, 1, sz)?, sz);
                let b = mask_size(self.read_op(insn, 2, sz)?, sz);
                let v = mask_size(!a & b, sz);
                self.set_flags_logic(v, sz);
                self.write_op(insn, 0, v, sz)
            }
            Mnemonic::Shlx => {
                let sz = self.op_size_of(insn, 0);
                let mask = if sz == 8 { 63 } else { 31 };
                let a = mask_size(self.read_op(insn, 1, sz)?, sz);
                let cnt = (self.read_op(insn, 2, sz)? & mask) as u32;
                self.write_op(insn, 0, mask_size(a << cnt, sz), sz)
            }
            Mnemonic::Sarx => {
                let sz = self.op_size_of(insn, 0);
                let mask = if sz == 8 { 63 } else { 31 };
                let a = sign_extend(self.read_op(insn, 1, sz)?, sz) as i64;
                let cnt = (self.read_op(insn, 2, sz)? & mask) as u32;
                self.write_op(insn, 0, mask_size((a >> cnt) as u64, sz), sz)
            }
            Mnemonic::Shrx => {
                let sz = self.op_size_of(insn, 0);
                let mask = if sz == 8 { 63 } else { 31 };
                let a = mask_size(self.read_op(insn, 1, sz)?, sz);
                let cnt = (self.read_op(insn, 2, sz)? & mask) as u32;
                self.write_op(insn, 0, mask_size(a >> cnt, sz), sz)
            }
            Mnemonic::Blsi => {
                let sz = self.op_size_of(insn, 0);
                let s = mask_size(self.read_op(insn, 1, sz)?, sz);
                let v = mask_size(s.isolate_lowest_one(), sz);
                self.set_flags_zsp(v, sz);
                self.rflags &= !(X86_FLAG_OF | X86_FLAG_CF);
                if s != 0 {
                    self.rflags |= X86_FLAG_CF;
                }
                self.write_op(insn, 0, v, sz)
            }
            Mnemonic::Blsr => {
                let sz = self.op_size_of(insn, 0);
                let s = mask_size(self.read_op(insn, 1, sz)?, sz);
                let v = mask_size(s & s.wrapping_sub(1), sz);
                self.set_flags_zsp(v, sz);
                self.rflags &= !(X86_FLAG_OF | X86_FLAG_CF);
                if s == 0 {
                    self.rflags |= X86_FLAG_CF;
                }
                self.write_op(insn, 0, v, sz)
            }
            Mnemonic::Blsmsk => {
                let sz = self.op_size_of(insn, 0);
                let s = mask_size(self.read_op(insn, 1, sz)?, sz);
                let v = mask_size(s ^ s.wrapping_sub(1), sz);
                self.set_flags_zsp(v, sz);
                self.rflags &= !(X86_FLAG_OF | X86_FLAG_CF | X86_FLAG_ZF);
                if s == 0 {
                    self.rflags |= X86_FLAG_CF;
                }
                self.write_op(insn, 0, v, sz)
            }
            Mnemonic::Bzhi => {
                let sz = self.op_size_of(insn, 0);
                let bits = (sz * 8) as u32;
                let src = mask_size(self.read_op(insn, 1, sz)?, sz);
                let idx = (self.read_op(insn, 2, sz)? & 0xff) as u32;
                let (v, cf) = if idx >= bits {
                    (src, true)
                } else if idx == 0 {
                    (0, false)
                } else {
                    (src & ((1u64 << idx) - 1), false)
                };
                self.set_flags_zsp(v, sz);
                self.rflags &= !(X86_FLAG_OF | X86_FLAG_CF);
                if cf {
                    self.rflags |= X86_FLAG_CF;
                }
                self.write_op(insn, 0, v, sz)
            }
            Mnemonic::Pext => {
                let sz = self.op_size_of(insn, 0);
                let bits = (sz * 8) as u32;
                let src = mask_size(self.read_op(insn, 1, sz)?, sz);
                let mask = mask_size(self.read_op(insn, 2, sz)?, sz);
                let mut res = 0u64;
                let mut k = 0u32;
                for i in 0..bits {
                    if ((mask >> i) & 1) != 0 {
                        res |= ((src >> i) & 1) << k;
                        k += 1;
                    }
                }
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Pdep => {
                let sz = self.op_size_of(insn, 0);
                let bits = (sz * 8) as u32;
                let src = mask_size(self.read_op(insn, 1, sz)?, sz);
                let mask = mask_size(self.read_op(insn, 2, sz)?, sz);
                let mut res = 0u64;
                let mut k = 0u32;
                for i in 0..bits {
                    if ((mask >> i) & 1) != 0 {
                        res |= ((src >> k) & 1) << i;
                        k += 1;
                    }
                }
                self.write_op(insn, 0, res, sz)
            }
            Mnemonic::Xadd => {
                let sz = self.op_size(insn);
                let a = self.read_op(insn, 0, sz)?;
                let b = self.read_op(insn, 1, sz)?;
                let res = self.add_with_flags(a, b, 0, sz);
                self.write_op(insn, 0, res, sz)?;
                self.write_op(insn, 1, a, sz)
            }
            Mnemonic::Cmpxchg => {
                let sz = self.op_size(insn);
                let dst = self.read_op(insn, 0, sz)?;
                let src = self.read_op(insn, 1, sz)?;
                let acc = mask_size(self.regs[0], sz);
                let _ = self.sub_with_flags(acc, dst, 0, sz);
                if acc == dst {
                    self.write_op(insn, 0, src, sz)
                } else {
                    self.write_gpr(0, sz, false, dst);
                    Ok(())
                }
            }

            // ================================================================
            // SSE2 / SSE4.1 Scalar & Packed FP + Int
            // ================================================================
            Mnemonic::Movups
            | Mnemonic::Movaps
            | Mnemonic::Movupd
            | Mnemonic::Movapd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu => {
                let v = self.read_xmm_op(insn, 1)?;
                self.write_xmm_op(insn, 0, v)
            }
            Mnemonic::Movq | Mnemonic::Movsd => self.exec_mov_q_sd(insn),
            Mnemonic::Movd | Mnemonic::Movss => self.exec_mov_d_ss(insn),
            Mnemonic::Movlpd => {
                if insn.op0_kind() == OpKind::Register {
                    let dst = xmm_index(insn.op0_register())?;
                    let v = self.read_xmm64_op(insn, 1)?;
                    self.set_xmm_lo64(dst, v);
                    Ok(())
                } else {
                    let src = xmm_index(insn.op1_register())?;
                    let addr = self.eff_addr(insn)?;
                    self.write_uint(addr, 8, self.xmm_lo64(src));
                    Ok(())
                }
            }
            Mnemonic::Movhpd => {
                if insn.op0_kind() == OpKind::Register {
                    let dst = xmm_index(insn.op0_register())?;
                    let v = self.read_xmm64_op(insn, 1)?;
                    self.set_xmm_hi64(dst, v);
                    Ok(())
                } else {
                    let src = xmm_index(insn.op1_register())?;
                    let addr = self.eff_addr(insn)?;
                    self.write_uint(addr, 8, self.xmm_hi64(src));
                    Ok(())
                }
            }
            Mnemonic::Addsd
            | Mnemonic::Subsd
            | Mnemonic::Mulsd
            | Mnemonic::Divsd
            | Mnemonic::Sqrtsd
            | Mnemonic::Minsd
            | Mnemonic::Maxsd => self.exec_scalar_f64(insn),
            Mnemonic::Addss
            | Mnemonic::Subss
            | Mnemonic::Mulss
            | Mnemonic::Divss
            | Mnemonic::Sqrtss
            | Mnemonic::Minss
            | Mnemonic::Maxss => self.exec_scalar_f32(insn),
            Mnemonic::Cmpsd if insn.op_count() == 3 => self.exec_cmpsd(insn),
            Mnemonic::Ucomisd | Mnemonic::Comisd => self.exec_ucomisd(insn),
            Mnemonic::Ucomiss | Mnemonic::Comiss => self.exec_ucomiss(insn),
            Mnemonic::Roundsd => self.exec_roundsd(insn),
            Mnemonic::Cvtsi2sd => {
                let dst = xmm_index(insn.op0_register())?;
                let src_sz = self.op_size_of(insn, 1);
                let iv = sign_extend(self.read_op(insn, 1, src_sz)?, src_sz) as i64;
                self.set_xmm_lo64(dst, (iv as f64).to_bits());
                Ok(())
            }
            Mnemonic::Cvttsd2si | Mnemonic::Cvtsd2si => {
                let bits = self.read_xmm64_op(insn, 1)?;
                let mut f = f64::from_bits(bits);
                if insn.mnemonic() == Mnemonic::Cvtsd2si {
                    f = f.round_ties_even();
                }
                let dst_sz = self.op_size_of(insn, 0);
                let iv = if f.is_nan() || f >= (1u64 << 63) as f64 || f < -(1i128 << 63) as f64 {
                    1u64 << 63
                } else {
                    (f as i64) as u64
                };
                self.write_op(insn, 0, iv, dst_sz)
            }
            Mnemonic::Cvtsd2ss => {
                let dst = xmm_index(insn.op0_register())?;
                let bits = self.read_xmm64_op(insn, 1)?;
                let f = f64::from_bits(bits) as f32;
                let lo = (self.xmm[dst] & !0xffff_ffffu128) | u128::from(f.to_bits());
                self.xmm[dst] = lo;
                Ok(())
            }
            Mnemonic::Cvtss2sd => {
                let dst = xmm_index(insn.op0_register())?;
                let bits = self.read_xmm32_op(insn, 1)?;
                let f = f64::from(f32::from_bits(bits));
                self.set_xmm_lo64(dst, f.to_bits());
                Ok(())
            }
            Mnemonic::Cvtsi2ss => {
                let dst = xmm_index(insn.op0_register())?;
                let src_sz = self.op_size_of(insn, 1);
                let iv = sign_extend(self.read_op(insn, 1, src_sz)?, src_sz) as i64;
                let f = iv as f32;
                self.xmm[dst] = (self.xmm[dst] & !0xffff_ffffu128) | u128::from(f.to_bits());
                Ok(())
            }
            Mnemonic::Cvttss2si | Mnemonic::Cvtss2si => {
                let bits = self.read_xmm32_op(insn, 1)?;
                let mut f = f32::from_bits(bits);
                if insn.mnemonic() == Mnemonic::Cvtss2si {
                    f = f.round_ties_even();
                }
                let dst_sz = self.op_size_of(insn, 0);
                let iv = if f.is_nan() || f >= (1u64 << 63) as f32 || f < -(1i128 << 63) as f32 {
                    1u64 << 63
                } else {
                    (f as i64) as u64
                };
                self.write_op(insn, 0, iv, dst_sz)
            }
            Mnemonic::Xorpd
            | Mnemonic::Pxor
            | Mnemonic::Andpd
            | Mnemonic::Pand
            | Mnemonic::Andnpd
            | Mnemonic::Pandn
            | Mnemonic::Orpd
            | Mnemonic::Por
            | Mnemonic::Paddq
            | Mnemonic::Psubq
            | Mnemonic::Paddd
            | Mnemonic::Psubd
            | Mnemonic::Paddw
            | Mnemonic::Psubw
            | Mnemonic::Paddb
            | Mnemonic::Psubb
            | Mnemonic::Pmuludq
            | Mnemonic::Pmulld
            | Mnemonic::Pcmpeqd
            | Mnemonic::Pcmpeqq
            | Mnemonic::Pcmpgtd
            | Mnemonic::Pcmpgtq
            | Mnemonic::Punpcklqdq
            | Mnemonic::Punpckhqdq
            | Mnemonic::Addpd
            | Mnemonic::Subpd
            | Mnemonic::Mulpd
            | Mnemonic::Divpd
            | Mnemonic::Sqrtpd
            | Mnemonic::Minpd
            | Mnemonic::Maxpd => self.exec_sse_packed(insn),
            Mnemonic::Psllq
            | Mnemonic::Psrlq
            | Mnemonic::Pslld
            | Mnemonic::Psrld
            | Mnemonic::Psrad
            | Mnemonic::Pslldq
            | Mnemonic::Psrldq => self.exec_sse_shift(insn),
            Mnemonic::Pshufd => {
                let dst = xmm_index(insn.op0_register())?;
                let src = self.read_xmm_op(insn, 1)?;
                let imm = insn.immediate8();
                self.xmm[dst] = shuffle_dwords_128(src, imm);
                Ok(())
            }

            // ================================================================
            // AVX / AVX2 (128-bit & 256-bit VEX)
            // ================================================================
            Mnemonic::Vmovdqa
            | Mnemonic::Vmovdqu
            | Mnemonic::Vmovups
            | Mnemonic::Vmovaps
            | Mnemonic::Vmovupd
            | Mnemonic::Vmovapd => self.exec_vmov_vec(insn),
            Mnemonic::Vmovq | Mnemonic::Vmovd => self.exec_vmov_qd(insn),
            Mnemonic::Vmovsd => self.exec_vmovsd(insn),
            Mnemonic::Vpaddq
            | Mnemonic::Vpsubq
            | Mnemonic::Vpaddd
            | Mnemonic::Vpsubd
            | Mnemonic::Vpand
            | Mnemonic::Vpandn
            | Mnemonic::Vpor
            | Mnemonic::Vpxor
            | Mnemonic::Vpcmpeqd
            | Mnemonic::Vpcmpeqq
            | Mnemonic::Vpcmpgtd
            | Mnemonic::Vpcmpgtq
            | Mnemonic::Vpmuludq
            | Mnemonic::Vpmulld
            | Mnemonic::Vpunpcklqdq
            | Mnemonic::Vpunpckhqdq
            | Mnemonic::Vaddpd
            | Mnemonic::Vsubpd
            | Mnemonic::Vmulpd
            | Mnemonic::Vdivpd
            | Mnemonic::Vsqrtpd
            | Mnemonic::Vxorpd
            | Mnemonic::Vandpd
            | Mnemonic::Vorpd => self.exec_avx_packed(insn),
            Mnemonic::Vaddsd
            | Mnemonic::Vsubsd
            | Mnemonic::Vmulsd
            | Mnemonic::Vdivsd
            | Mnemonic::Vsqrtsd => self.exec_avx_scalar_f64(insn),
            Mnemonic::Vpsllq
            | Mnemonic::Vpsrlq
            | Mnemonic::Vpslld
            | Mnemonic::Vpsrld
            | Mnemonic::Vpslldq
            | Mnemonic::Vpsrldq => self.exec_avx_shift(insn),
            Mnemonic::Vpshufd => {
                let (dst, is256) = vec_reg_info(insn.op0_register())?;
                let imm = insn.immediate8();
                if is256 {
                    let src = self.read_ymm_op(insn, 1)?;
                    self.xmm[dst] = shuffle_dwords_128(src[0], imm);
                    self.ymm_hi[dst] = shuffle_dwords_128(src[1], imm);
                } else {
                    let src = self.read_xmm_op(insn, 1)?;
                    self.xmm[dst] = shuffle_dwords_128(src, imm);
                    self.ymm_hi[dst] = 0;
                }
                Ok(())
            }
            Mnemonic::Vpbroadcastq => {
                let (dst, is256) = vec_reg_info(insn.op0_register())?;
                let v = self.read_xmm64_op(insn, 1)?;
                let lane = u128::from(v) | (u128::from(v) << 64);
                self.xmm[dst] = lane;
                self.ymm_hi[dst] = if is256 { lane } else { 0 };
                Ok(())
            }
            Mnemonic::Vpbroadcastd => {
                let (dst, is256) = vec_reg_info(insn.op0_register())?;
                let v = u64::from(self.read_xmm32_op(insn, 1)?);
                let pair = v | (v << 32);
                let lane = u128::from(pair) | (u128::from(pair) << 64);
                self.xmm[dst] = lane;
                self.ymm_hi[dst] = if is256 { lane } else { 0 };
                Ok(())
            }
            Mnemonic::Vextracti128 => {
                let src = ymm_index(insn.op1_register())?;
                let imm = insn.immediate8() & 1;
                let val = if imm == 0 { self.xmm[src] } else { self.ymm_hi[src] };
                if insn.op0_kind() == OpKind::Register {
                    let dst = xmm_index(insn.op0_register())?;
                    self.xmm[dst] = val;
                    self.ymm_hi[dst] = 0;
                    Ok(())
                } else {
                    let addr = self.eff_addr(insn)?;
                    self.write_u128(addr, val);
                    Ok(())
                }
            }
            Mnemonic::Vinserti128 => {
                let dst = ymm_index(insn.op0_register())?;
                let src1 = ymm_index(insn.op1_register())?;
                let src2 = self.read_xmm_op(insn, 2)?;
                let imm = insn.immediate8() & 1;
                let (lo, hi) = (self.xmm[src1], self.ymm_hi[src1]);
                if imm == 0 {
                    self.xmm[dst] = src2;
                    self.ymm_hi[dst] = hi;
                } else {
                    self.xmm[dst] = lo;
                    self.ymm_hi[dst] = src2;
                }
                Ok(())
            }
            Mnemonic::Vpgatherqq => self.exec_vpgatherqq(insn),
            other => Err(EmuError::x86(format!(
                "unsupported instruction at {pc:#x}: {other:?} ({insn:?})"
            ))),
        }
    }

    // ========================================================================
    // I/O Ports & String Ops
    // ========================================================================

    fn port_in(&self, port: u16) -> u64 {
        match port {
            0x3fd => 0x60, // COM1 16550 LSR: THRE & TEMT set
            _ => 0,
        }
    }

    fn port_out(&mut self, port: u16, val: u64) {
        match port {
            0x3f8 => self.stdout.push(val as u8),
            0xf4 => {
                self.exit_code = (val & 0xff) as i32;
                self.halted = true;
            }
            _ => {}
        }
    }

    fn exec_stos(&mut self, elem_size: usize, rep: bool) {
        let step = if (self.rflags & X86_FLAG_DF) != 0 {
            (elem_size as u64).wrapping_neg()
        } else {
            elem_size as u64
        };
        let val = mask_size(self.regs[0], elem_size);
        if !rep {
            let rdi = self.regs[7];
            self.write_uint(rdi, elem_size, val);
            self.regs[7] = rdi.wrapping_add(step);
            return;
        }
        let count = self.regs[1];
        if count == 0 {
            return;
        }
        // Fast path for forward zero-fill (`.bss` clearing).
        if elem_size == 1
            && (self.rflags & X86_FLAG_DF) == 0
            && val == 0
            && self.prot.is_empty()
            && self.mmio_regions.is_empty()
            && !Self::mmio_uart(self.regs[7], count.min(usize::MAX as u64) as usize).0
        {
            let mut addr = self.regs[7];
            let mut rem = count;
            while rem > 0 {
                let key = addr >> PAGE_SHIFT;
                let off = (addr & PAGE_MASK) as usize;
                let chunk = ((PAGE_SIZE - off) as u64).min(rem);
                if let Some(page) = self.pages.get_mut(&key) {
                    page[off..off + chunk as usize].fill(0);
                }
                addr = addr.wrapping_add(chunk);
                rem -= chunk;
            }
            self.regs[7] = self.regs[7].wrapping_add(count);
            self.regs[1] = 0;
            return;
        }
        for _ in 0..count {
            let rdi = self.regs[7];
            self.write_uint(rdi, elem_size, val);
            self.regs[7] = rdi.wrapping_add(step);
            if self.halted {
                break;
            }
        }
        self.regs[1] = 0;
    }

    fn exec_movs(&mut self, elem_size: usize, rep: bool) {
        let step = if (self.rflags & X86_FLAG_DF) != 0 {
            (elem_size as u64).wrapping_neg()
        } else {
            elem_size as u64
        };
        if !rep {
            let rsi = self.regs[6];
            let rdi = self.regs[7];
            let v = self.read_uint(rsi, elem_size);
            self.write_uint(rdi, elem_size, v);
            self.regs[6] = rsi.wrapping_add(step);
            self.regs[7] = rdi.wrapping_add(step);
            return;
        }
        while self.regs[1] > 0 {
            let rsi = self.regs[6];
            let rdi = self.regs[7];
            let v = self.read_uint(rsi, elem_size);
            self.write_uint(rdi, elem_size, v);
            self.regs[6] = rsi.wrapping_add(step);
            self.regs[7] = rdi.wrapping_add(step);
            self.regs[1] -= 1;
            if self.halted {
                break;
            }
        }
    }

    // ========================================================================
    // Addressing & Operands
    // ========================================================================

    fn eff_addr(&self, insn: &Instruction) -> Result<u64, EmuError> {
        let base = insn.memory_base();
        let mut addr = match base {
            Register::None => insn.memory_displacement64(),
            Register::RIP => insn.memory_displacement64(),
            Register::EIP => insn.memory_displacement64() & 0xffff_ffff,
            r => {
                let (idx, sz, _) = gpr_info(r)
                    .ok_or_else(|| EmuError::x86(format!("unsupported base reg {r:?}")))?;
                mask_size(self.regs[idx], sz).wrapping_add(insn.memory_displacement64())
            }
        };
        let index = insn.memory_index();
        if index != Register::None {
            let (idx, sz, _) = gpr_info(index)
                .ok_or_else(|| EmuError::x86(format!("unsupported index reg {index:?}")))?;
            let scale = u64::from(insn.memory_index_scale());
            addr = addr.wrapping_add(mask_size(self.regs[idx], sz).wrapping_mul(scale));
        }
        Ok(addr)
    }

    fn branch_target(&mut self, insn: &Instruction) -> Result<u64, EmuError> {
        match insn.op0_kind() {
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                Ok(insn.near_branch_target())
            }
            OpKind::Register => self.read_op(insn, 0, 8),
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_uint(addr, 8))
            }
            other => Err(EmuError::x86(format!(
                "unsupported branch target kind {other:?}"
            ))),
        }
    }

    fn op_size(&self, insn: &Instruction) -> usize {
        for i in 0..insn.op_count() {
            if insn.op_kind(i) == OpKind::Register {
                let r = insn.op_register(i);
                if let Some((_, sz, _)) = gpr_info(r) {
                    return sz;
                }
                if is_seg_reg(r) {
                    return 2;
                }
            }
        }
        let msz = insn.memory_size().size();
        if msz > 0 {
            return msz;
        }
        8
    }

    fn op_size_of(&self, insn: &Instruction, op_idx: u32) -> usize {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let r = insn.op_register(op_idx);
                if let Some((_, sz, _)) = gpr_info(r) {
                    return sz;
                }
                if is_seg_reg(r) {
                    return 2;
                }
                8
            }
            OpKind::Memory => {
                let msz = insn.memory_size().size();
                if msz > 0 { msz } else { 8 }
            }
            OpKind::Immediate8 | OpKind::Immediate8_2nd => 1,
            OpKind::Immediate16 | OpKind::Immediate8to16 => 2,
            OpKind::Immediate32 | OpKind::Immediate8to32 => 4,
            _ => 8,
        }
    }

    fn read_op(&mut self, insn: &Instruction, op_idx: u32, size: usize) -> Result<u64, EmuError> {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let r = insn.op_register(op_idx);
                if r == Register::CS {
                    return Ok(u64::from(self.cs));
                }
                if is_seg_reg(r) {
                    return Ok(0);
                }
                if let Some((idx, rsz, hi)) = gpr_info(r) {
                    if hi {
                        return Ok((self.regs[idx] >> 8) & 0xff);
                    }
                    return Ok(mask_size(self.regs[idx], rsz));
                }
                Err(EmuError::x86(format!("unsupported GPR read {r:?}")))
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_uint(addr, size))
            }
            _ => Ok(mask_size(read_imm(insn, op_idx), size)),
        }
    }

    fn write_op(
        &mut self,
        insn: &Instruction,
        op_idx: u32,
        val: u64,
        size: usize,
    ) -> Result<(), EmuError> {
        if self.faulted {
            return Ok(());
        }
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let r = insn.op_register(op_idx);
                if let Some((idx, rsz, hi)) = gpr_info(r) {
                    self.write_gpr(idx, rsz, hi, val);
                    return Ok(());
                }
                if is_seg_reg(r) {
                    if r == Register::CS {
                        self.cs = val as u16;
                    }
                    return Ok(());
                }
                Err(EmuError::x86(format!("unsupported GPR write {r:?}")))
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                self.write_uint(addr, size, val);
                Ok(())
            }
            other => Err(EmuError::x86(format!("cannot write to operand {other:?}"))),
        }
    }

    fn write_gpr(&mut self, idx: usize, size: usize, hi: bool, val: u64) {
        match size {
            1 => {
                if hi {
                    self.regs[idx] = (self.regs[idx] & !0xff00) | ((val & 0xff) << 8);
                } else {
                    self.regs[idx] = (self.regs[idx] & !0xff) | (val & 0xff);
                }
            }
            2 => {
                self.regs[idx] = (self.regs[idx] & !0xffff) | (val & 0xffff);
            }
            4 => {
                self.regs[idx] = u64::from(val as u32);
            }
            _ => {
                self.regs[idx] = val;
            }
        }
    }

    // ========================================================================
    // Flags & Arithmetic Helpers
    // ========================================================================

    fn set_flags_zsp(&mut self, res: u64, size: usize) {
        self.rflags &= !(X86_FLAG_ZF | X86_FLAG_SF | X86_FLAG_PF);
        let r = mask_size(res, size);
        if r == 0 {
            self.rflags |= X86_FLAG_ZF;
        }
        if (r & (1u64 << (size * 8 - 1))) != 0 {
            self.rflags |= X86_FLAG_SF;
        }
        if (r as u8).count_ones().is_multiple_of(2) {
            self.rflags |= X86_FLAG_PF;
        }
    }

    fn set_flags_logic(&mut self, res: u64, size: usize) {
        self.rflags &= !(X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_AF);
        self.set_flags_zsp(res, size);
    }

    fn add_with_flags(&mut self, a: u64, b: u64, carry: u64, size: usize) -> u64 {
        let a = mask_size(a, size);
        let b = mask_size(b, size);
        let (sum, cf) = if size == 8 {
            let (s1, c1) = a.overflowing_add(b);
            let (s2, c2) = s1.overflowing_add(carry);
            (s2, c1 || c2)
        } else {
            let raw = a + b + carry;
            (mask_size(raw, size), (raw >> (size * 8)) != 0)
        };
        let sign = 1u64 << (size * 8 - 1);
        let of = ((a ^ sum) & (b ^ sum) & sign) != 0;
        let af = ((a ^ b ^ sum) & 0x10) != 0;
        self.rflags &= !(X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_AF);
        if cf {
            self.rflags |= X86_FLAG_CF;
        }
        if of {
            self.rflags |= X86_FLAG_OF;
        }
        if af {
            self.rflags |= X86_FLAG_AF;
        }
        self.set_flags_zsp(sum, size);
        sum
    }

    fn sub_with_flags(&mut self, a: u64, b: u64, borrow: u64, size: usize) -> u64 {
        let a = mask_size(a, size);
        let b = mask_size(b, size);
        let (diff, cf) = if size == 8 {
            let (d1, b1) = a.overflowing_sub(b);
            let (d2, b2) = d1.overflowing_sub(borrow);
            (d2, b1 || b2)
        } else {
            let raw = a.wrapping_sub(b).wrapping_sub(borrow);
            (mask_size(raw, size), a < b + borrow)
        };
        let sign = 1u64 << (size * 8 - 1);
        let of = ((a ^ b) & (a ^ diff) & sign) != 0;
        let af = ((a ^ b ^ diff) & 0x10) != 0;
        self.rflags &= !(X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_AF);
        if cf {
            self.rflags |= X86_FLAG_CF;
        }
        if of {
            self.rflags |= X86_FLAG_OF;
        }
        if af {
            self.rflags |= X86_FLAG_AF;
        }
        self.set_flags_zsp(diff, size);
        diff
    }

    fn eval_cond(&self, m: Mnemonic) -> bool {
        let cf = (self.rflags & X86_FLAG_CF) != 0;
        let zf = (self.rflags & X86_FLAG_ZF) != 0;
        let sf = (self.rflags & X86_FLAG_SF) != 0;
        let of = (self.rflags & X86_FLAG_OF) != 0;
        let pf = (self.rflags & X86_FLAG_PF) != 0;
        match m {
            Mnemonic::Je | Mnemonic::Cmove | Mnemonic::Sete => zf,
            Mnemonic::Jne | Mnemonic::Cmovne | Mnemonic::Setne => !zf,
            Mnemonic::Jb | Mnemonic::Cmovb | Mnemonic::Setb => cf,
            Mnemonic::Jae | Mnemonic::Cmovae | Mnemonic::Setae => !cf,
            Mnemonic::Jbe | Mnemonic::Cmovbe | Mnemonic::Setbe => cf || zf,
            Mnemonic::Ja | Mnemonic::Cmova | Mnemonic::Seta => !cf && !zf,
            Mnemonic::Jl | Mnemonic::Cmovl | Mnemonic::Setl => sf != of,
            Mnemonic::Jge | Mnemonic::Cmovge | Mnemonic::Setge => sf == of,
            Mnemonic::Jle | Mnemonic::Cmovle | Mnemonic::Setle => zf || (sf != of),
            Mnemonic::Jg | Mnemonic::Cmovg | Mnemonic::Setg => !zf && (sf == of),
            Mnemonic::Js | Mnemonic::Cmovs | Mnemonic::Sets => sf,
            Mnemonic::Jns | Mnemonic::Cmovns | Mnemonic::Setns => !sf,
            Mnemonic::Jo | Mnemonic::Cmovo | Mnemonic::Seto => of,
            Mnemonic::Jno | Mnemonic::Cmovno | Mnemonic::Setno => !of,
            Mnemonic::Jp | Mnemonic::Cmovp | Mnemonic::Setp => pf,
            Mnemonic::Jnp | Mnemonic::Cmovnp | Mnemonic::Setnp => !pf,
            _ => false,
        }
    }

    fn exec_shift(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        let mask = if sz == 8 { 63u64 } else { 31u64 };
        let cnt = if insn.op_count() >= 2 {
            (self.read_op(insn, 1, 1)? & mask) as u32
        } else {
            1
        };
        let val = mask_size(self.read_op(insn, 0, sz)?, sz);
        if cnt == 0 {
            return Ok(());
        }
        let w = (sz * 8) as u32;
        let (res, cf, of_opt) = match insn.mnemonic() {
            Mnemonic::Shl | Mnemonic::Sal => {
                let c = if cnt <= w { ((val >> (w - cnt)) & 1) != 0 } else { false };
                let r = if cnt < w { mask_size(val << cnt, sz) } else { 0 };
                let of = if cnt == 1 {
                    Some((((r >> (w - 1)) & 1) != 0) ^ c)
                } else {
                    None
                };
                (r, c, of)
            }
            Mnemonic::Shr => {
                let c = if cnt <= w { ((val >> (cnt - 1)) & 1) != 0 } else { false };
                let r = if cnt < w { val >> cnt } else { 0 };
                let of = if cnt == 1 {
                    Some(((val >> (w - 1)) & 1) != 0)
                } else {
                    None
                };
                (r, c, of)
            }
            Mnemonic::Sar => {
                let sval = sign_extend(val, sz) as i64;
                let c = if cnt <= w {
                    (((sval as u64) >> (cnt - 1)) & 1) != 0
                } else {
                    sval < 0
                };
                let r = if cnt < w {
                    mask_size((sval >> cnt) as u64, sz)
                } else if sval < 0 {
                    mask_size(u64::MAX, sz)
                } else {
                    0
                };
                let of = if cnt == 1 { Some(false) } else { None };
                (r, c, of)
            }
            Mnemonic::Rol => {
                let r_cnt = cnt % w;
                let r = if r_cnt == 0 {
                    val
                } else {
                    mask_size((val << r_cnt) | (val >> (w - r_cnt)), sz)
                };
                let c = (r & 1) != 0;
                let of = if cnt == 1 {
                    Some((((r >> (w - 1)) & 1) != 0) ^ c)
                } else {
                    None
                };
                (r, c, of)
            }
            Mnemonic::Ror => {
                let r_cnt = cnt % w;
                let r = if r_cnt == 0 {
                    val
                } else {
                    mask_size((val >> r_cnt) | (val << (w - r_cnt)), sz)
                };
                let c = ((r >> (w - 1)) & 1) != 0;
                let of = if cnt == 1 {
                    Some((((r >> (w - 1)) & 1) != 0) ^ (((r >> (w - 2)) & 1) != 0))
                } else {
                    None
                };
                (r, c, of)
            }
            _ => unreachable!(),
        };
        self.write_op(insn, 0, res, sz)?;
        self.rflags &= !X86_FLAG_CF;
        if cf {
            self.rflags |= X86_FLAG_CF;
        }
        if let Some(of) = of_opt {
            self.rflags &= !X86_FLAG_OF;
            if of {
                self.rflags |= X86_FLAG_OF;
            }
        }
        if matches!(
            insn.mnemonic(),
            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar
        ) {
            self.set_flags_zsp(res, sz);
        }
        Ok(())
    }

    fn exec_double_shift(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        let mask = if sz == 8 { 63u64 } else { 31u64 };
        let cnt = (self.read_op(insn, 2, 1)? & mask) as u32;
        if cnt == 0 {
            return Ok(());
        }
        let w = (sz * 8) as u32;
        let dst = mask_size(self.read_op(insn, 0, sz)?, sz);
        let src = mask_size(self.read_op(insn, 1, sz)?, sz);
        let (res, cf) = if insn.mnemonic() == Mnemonic::Shld {
            let full = (u128::from(dst) << w) | u128::from(src);
            let shifted = full << cnt;
            let r = mask_size((shifted >> w) as u64, sz);
            let c = ((dst >> (w - cnt)) & 1) != 0;
            (r, c)
        } else {
            let full = (u128::from(src) << w) | u128::from(dst);
            let r = mask_size((full >> cnt) as u64, sz);
            let c = ((dst >> (cnt - 1)) & 1) != 0;
            (r, c)
        };
        self.write_op(insn, 0, res, sz)?;
        self.rflags &= !X86_FLAG_CF;
        if cf {
            self.rflags |= X86_FLAG_CF;
        }
        self.set_flags_zsp(res, sz);
        Ok(())
    }

    fn set_mul_flags(&mut self, ovf: bool) {
        self.rflags &= !(X86_FLAG_CF | X86_FLAG_OF);
        if ovf {
            self.rflags |= X86_FLAG_CF | X86_FLAG_OF;
        }
    }

    fn exec_imul(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        if insn.op_count() == 1 {
            let a = i128::from(sign_extend(self.regs[0], sz) as i64);
            let b = i128::from(sign_extend(self.read_op(insn, 0, sz)?, sz) as i64);
            let prod = a * b;
            let lo = mask_size(prod as u64, sz);
            if sz == 1 {
                self.write_gpr(0, 2, false, prod as u16 as u64);
            } else {
                let hi = (prod >> (sz * 8)) as u64;
                self.write_gpr(0, sz, false, lo);
                self.write_gpr(2, sz, false, hi);
            }
            let sext = i128::from(sign_extend(lo, sz) as i64);
            self.set_mul_flags(sext != prod);
            return Ok(());
        }
        let (a, b) = if insn.op_count() == 3 {
            let x = i128::from(sign_extend(self.read_op(insn, 1, sz)?, sz) as i64);
            let y = i128::from(sign_extend(self.read_op(insn, 2, sz)?, sz) as i64);
            (x, y)
        } else {
            let x = i128::from(sign_extend(self.read_op(insn, 0, sz)?, sz) as i64);
            let y = i128::from(sign_extend(self.read_op(insn, 1, sz)?, sz) as i64);
            (x, y)
        };
        let prod = a * b;
        let lo = mask_size(prod as u64, sz);
        self.write_op(insn, 0, lo, sz)?;
        let sext = i128::from(sign_extend(lo, sz) as i64);
        self.set_mul_flags(sext != prod);
        Ok(())
    }

    fn exec_mul(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        let a = u128::from(mask_size(self.regs[0], sz));
        let b = u128::from(mask_size(self.read_op(insn, 0, sz)?, sz));
        let prod = a * b;
        if sz == 1 {
            self.write_gpr(0, 2, false, prod as u16 as u64);
            self.set_mul_flags((prod >> 8) != 0);
        } else {
            let lo = prod as u64;
            let hi = (prod >> (sz * 8)) as u64;
            self.write_gpr(0, sz, false, lo);
            self.write_gpr(2, sz, false, hi);
            self.set_mul_flags(mask_size(hi, sz) != 0);
        }
        Ok(())
    }

    fn div_fault(&mut self) -> Result<(), EmuError> {
        if self.idt_loaded {
            self.rip = self.current_pc;
            self.inject_interrupt(0, false, 0)
        } else {
            self.halted = true;
            self.exit_code = 136;
            self.signal = Some("SIGFPE".to_owned());
            Ok(())
        }
    }

    fn exec_idiv(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        let raw_d = self.read_op(insn, 0, sz)?;
        if self.faulted {
            return Ok(());
        }
        let d = i128::from(sign_extend(raw_d, sz) as i64);
        if d == 0 {
            return self.div_fault();
        }
        let (num, qmin, qmax): (i128, i128, i128) = match sz {
            1 => (i128::from(self.regs[0] as i16), i128::from(i8::MIN), i128::from(i8::MAX)),
            2 => {
                let hi = (self.regs[2] as u16) as u32;
                let lo = (self.regs[0] as u16) as u32;
                (i128::from(((hi << 16) | lo) as i32), i128::from(i16::MIN), i128::from(i16::MAX))
            }
            4 => {
                let hi = u64::from(self.regs[2] as u32);
                let lo = u64::from(self.regs[0] as u32);
                (i128::from(((hi << 32) | lo) as i64), i128::from(i32::MIN), i128::from(i32::MAX))
            }
            _ => {
                let hi = u128::from(self.regs[2]);
                let lo = u128::from(self.regs[0]);
                (((hi << 64) | lo) as i128, i128::from(i64::MIN), i128::from(i64::MAX))
            }
        };
        if num == i128::MIN && d == -1 {
            return self.div_fault();
        }
        let q = num / d;
        let r = num % d;
        if q < qmin || q > qmax {
            return self.div_fault();
        }
        if sz == 1 {
            let al = (q as i8) as u8;
            let ah = (r as i8) as u8;
            self.write_gpr(0, 2, false, u64::from(al) | (u64::from(ah) << 8));
        } else {
            self.write_gpr(0, sz, false, q as u64);
            self.write_gpr(2, sz, false, r as u64);
        }
        Ok(())
    }

    fn exec_div(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let sz = self.op_size_of(insn, 0);
        let raw_d = self.read_op(insn, 0, sz)?;
        if self.faulted {
            return Ok(());
        }
        let d = u128::from(mask_size(raw_d, sz));
        if d == 0 {
            return self.div_fault();
        }
        let (num, qmax): (u128, u128) = match sz {
            1 => (u128::from(self.regs[0] as u16), u128::from(u8::MAX)),
            2 => {
                let hi = u128::from(self.regs[2] as u16);
                let lo = u128::from(self.regs[0] as u16);
                ((hi << 16) | lo, u128::from(u16::MAX))
            }
            4 => {
                let hi = u128::from(self.regs[2] as u32);
                let lo = u128::from(self.regs[0] as u32);
                ((hi << 32) | lo, u128::from(u32::MAX))
            }
            _ => {
                let hi = u128::from(self.regs[2]);
                let lo = u128::from(self.regs[0]);
                ((hi << 64) | lo, u128::from(u64::MAX))
            }
        };
        let q = num / d;
        let r = num % d;
        if q > qmax {
            return self.div_fault();
        }
        if sz == 1 {
            self.write_gpr(0, 2, false, (q as u64 & 0xff) | ((r as u64 & 0xff) << 8));
        } else {
            self.write_gpr(0, sz, false, q as u64);
            self.write_gpr(2, sz, false, r as u64);
        }
        Ok(())
    }

    // ========================================================================
    // SSE2 / SSE4.1 / AVX2 Helpers
    // ========================================================================

    #[inline]
    fn xmm_lo64(&self, idx: usize) -> u64 {
        self.xmm[idx] as u64
    }

    #[inline]
    fn xmm_hi64(&self, idx: usize) -> u64 {
        (self.xmm[idx] >> 64) as u64
    }

    #[inline]
    fn set_xmm_lo64(&mut self, idx: usize, v: u64) {
        self.xmm[idx] = (self.xmm[idx] & !0xffff_ffff_ffff_ffffu128) | u128::from(v);
    }

    #[inline]
    fn set_xmm_hi64(&mut self, idx: usize, v: u64) {
        self.xmm[idx] = (self.xmm[idx] & 0xffff_ffff_ffff_ffffu128) | (u128::from(v) << 64);
    }

    fn read_xmm_op(&mut self, insn: &Instruction, op_idx: u32) -> Result<u128, EmuError> {
        match insn.op_kind(op_idx) {
            OpKind::Register => Ok(self.xmm[xmm_index(insn.op_register(op_idx))?]),
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_u128(addr))
            }
            other => Err(EmuError::x86(format!("bad XMM src {other:?}"))),
        }
    }

    fn write_xmm_op(&mut self, insn: &Instruction, op_idx: u32, v: u128) -> Result<(), EmuError> {
        if self.faulted {
            return Ok(());
        }
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let idx = xmm_index(insn.op_register(op_idx))?;
                self.xmm[idx] = v;
                Ok(())
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                self.write_u128(addr, v);
                Ok(())
            }
            other => Err(EmuError::x86(format!("bad XMM dst {other:?}"))),
        }
    }

    fn read_ymm_op(&mut self, insn: &Instruction, op_idx: u32) -> Result<[u128; 2], EmuError> {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let idx = ymm_index(insn.op_register(op_idx))?;
                Ok([self.xmm[idx], self.ymm_hi[idx]])
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_u256(addr))
            }
            other => Err(EmuError::x86(format!("bad YMM src {other:?}"))),
        }
    }

    fn read_xmm64_op(&mut self, insn: &Instruction, op_idx: u32) -> Result<u64, EmuError> {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let r = insn.op_register(op_idx);
                if let Ok(idx) = xmm_index(r) {
                    return Ok(self.xmm_lo64(idx));
                }
                self.read_op(insn, op_idx, 8)
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_uint(addr, 8))
            }
            _ => self.read_op(insn, op_idx, 8),
        }
    }

    fn read_xmm32_op(&mut self, insn: &Instruction, op_idx: u32) -> Result<u32, EmuError> {
        match insn.op_kind(op_idx) {
            OpKind::Register => {
                let r = insn.op_register(op_idx);
                if let Ok(idx) = xmm_index(r) {
                    return Ok(self.xmm[idx] as u32);
                }
                Ok(self.read_op(insn, op_idx, 4)? as u32)
            }
            OpKind::Memory => {
                let addr = self.eff_addr(insn)?;
                Ok(self.read_uint(addr, 4) as u32)
            }
            _ => Ok(self.read_op(insn, op_idx, 4)? as u32),
        }
    }

    fn exec_mov_q_sd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let val = self.read_xmm64_op(insn, 1)?;
        if insn.op0_kind() == OpKind::Register
            && let Ok(idx) = xmm_index(insn.op0_register())
        {
            if insn.mnemonic() == Mnemonic::Movq || insn.op1_kind() == OpKind::Memory {
                self.xmm[idx] = u128::from(val);
            } else {
                self.set_xmm_lo64(idx, val);
            }
            return Ok(());
        }
        self.write_op(insn, 0, val, 8)
    }

    fn exec_mov_d_ss(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let val = self.read_xmm32_op(insn, 1)?;
        if insn.op0_kind() == OpKind::Register
            && let Ok(idx) = xmm_index(insn.op0_register())
        {
            if insn.mnemonic() == Mnemonic::Movd || insn.op1_kind() == OpKind::Memory {
                self.xmm[idx] = u128::from(val);
            } else {
                self.xmm[idx] = (self.xmm[idx] & !0xffff_ffffu128) | u128::from(val);
            }
            return Ok(());
        }
        self.write_op(insn, 0, u64::from(val), 4)
    }

    fn exec_scalar_f64(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let src_bits = self.read_xmm64_op(insn, 1)?;
        let a = f64::from_bits(self.xmm_lo64(dst));
        let b = f64::from_bits(src_bits);
        let r = match insn.mnemonic() {
            Mnemonic::Addsd => a + b,
            Mnemonic::Subsd => a - b,
            Mnemonic::Mulsd => a * b,
            Mnemonic::Divsd => a / b,
            Mnemonic::Sqrtsd => b.sqrt(),
            Mnemonic::Minsd => {
                if a < b { a } else { b }
            }
            Mnemonic::Maxsd => {
                if a > b { a } else { b }
            }
            _ => unreachable!(),
        };
        self.set_xmm_lo64(dst, r.to_bits());
        Ok(())
    }

    fn exec_scalar_f32(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let src_bits = self.read_xmm32_op(insn, 1)?;
        let a = f32::from_bits(self.xmm[dst] as u32);
        let b = f32::from_bits(src_bits);
        let r = match insn.mnemonic() {
            Mnemonic::Addss => a + b,
            Mnemonic::Subss => a - b,
            Mnemonic::Mulss => a * b,
            Mnemonic::Divss => a / b,
            Mnemonic::Sqrtss => b.sqrt(),
            Mnemonic::Minss => {
                if a < b { a } else { b }
            }
            Mnemonic::Maxss => {
                if a > b { a } else { b }
            }
            _ => unreachable!(),
        };
        self.xmm[dst] = (self.xmm[dst] & !0xffff_ffffu128) | u128::from(r.to_bits());
        Ok(())
    }

    fn exec_cmpsd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let rhs = self.read_xmm64_op(insn, 1)?;
        let a = f64::from_bits(self.xmm_lo64(dst));
        let b = f64::from_bits(rhs);
        let pred = insn.immediate8() & 7;
        let unord = a.is_nan() || b.is_nan();
        let res = match pred {
            0 => !unord && a == b,
            1 => !unord && a < b,
            2 => !unord && a <= b,
            3 => unord,
            4 => unord || a != b,
            5 => unord || a >= b,
            6 => unord || a > b,
            _ => !unord,
        };
        self.set_xmm_lo64(dst, if res { u64::MAX } else { 0 });
        Ok(())
    }

    fn exec_ucomisd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let a = f64::from_bits(self.read_xmm64_op(insn, 0)?);
        let b = f64::from_bits(self.read_xmm64_op(insn, 1)?);
        self.rflags &= !(X86_FLAG_ZF | X86_FLAG_PF | X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_SF | X86_FLAG_AF);
        if a.is_nan() || b.is_nan() {
            self.rflags |= X86_FLAG_ZF | X86_FLAG_PF | X86_FLAG_CF;
        } else if a == b {
            self.rflags |= X86_FLAG_ZF;
        } else if a < b {
            self.rflags |= X86_FLAG_CF;
        }
        Ok(())
    }

    fn exec_ucomiss(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let a = f32::from_bits(self.read_xmm32_op(insn, 0)?);
        let b = f32::from_bits(self.read_xmm32_op(insn, 1)?);
        self.rflags &= !(X86_FLAG_ZF | X86_FLAG_PF | X86_FLAG_CF | X86_FLAG_OF | X86_FLAG_SF | X86_FLAG_AF);
        if a.is_nan() || b.is_nan() {
            self.rflags |= X86_FLAG_ZF | X86_FLAG_PF | X86_FLAG_CF;
        } else if a == b {
            self.rflags |= X86_FLAG_ZF;
        } else if a < b {
            self.rflags |= X86_FLAG_CF;
        }
        Ok(())
    }

    fn exec_roundsd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let src = self.read_xmm64_op(insn, 1)?;
        let imm = insn.immediate8();
        let f = f64::from_bits(src);
        let r = match imm & 3 {
            0 => f.round_ties_even(),
            1 => f.floor(),
            2 => f.ceil(),
            _ => f.trunc(),
        };
        self.set_xmm_lo64(dst, r.to_bits());
        Ok(())
    }

    fn exec_sse_packed(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let src = self.read_xmm_op(insn, 1)?;
        let a = self.xmm[dst];
        self.xmm[dst] = eval_packed_128(insn.mnemonic(), a, src);
        Ok(())
    }

    fn exec_sse_shift(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let cnt = if insn.op1_kind() == OpKind::Immediate8 {
            u64::from(insn.immediate8())
        } else {
            self.read_xmm64_op(insn, 1)?
        };
        self.xmm[dst] = eval_shift_128(insn.mnemonic(), self.xmm[dst], cnt);
        Ok(())
    }

    fn exec_vmov_vec(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        if insn.op0_kind() == OpKind::Register {
            let (dst, is256) = vec_reg_info(insn.op0_register())?;
            if is256 {
                let v = self.read_ymm_op(insn, 1)?;
                self.xmm[dst] = v[0];
                self.ymm_hi[dst] = v[1];
            } else {
                let v = self.read_xmm_op(insn, 1)?;
                self.xmm[dst] = v;
                self.ymm_hi[dst] = 0;
            }
            Ok(())
        } else {
            let (src, is256) = vec_reg_info(insn.op1_register())?;
            let addr = self.eff_addr(insn)?;
            if is256 {
                self.write_u256(addr, [self.xmm[src], self.ymm_hi[src]]);
            } else {
                self.write_u128(addr, self.xmm[src]);
            }
            Ok(())
        }
    }

    fn exec_vmov_qd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let is_q = insn.mnemonic() == Mnemonic::Vmovq;
        let sz = if is_q { 8 } else { 4 };
        if insn.op0_kind() == OpKind::Register
            && let Ok(dst) = xmm_index(insn.op0_register())
        {
            let val = if is_q {
                self.read_xmm64_op(insn, 1)?
            } else {
                u64::from(self.read_xmm32_op(insn, 1)?)
            };
            self.xmm[dst] = u128::from(val);
            self.ymm_hi[dst] = 0;
            return Ok(());
        }
        let val = if is_q {
            self.read_xmm64_op(insn, 1)?
        } else {
            u64::from(self.read_xmm32_op(insn, 1)?)
        };
        self.write_op(insn, 0, val, sz)
    }

    fn exec_vmovsd(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        if insn.op_count() == 3 {
            let dst = xmm_index(insn.op0_register())?;
            let src1 = xmm_index(insn.op1_register())?;
            let lo = self.read_xmm64_op(insn, 2)?;
            let hi = self.xmm_hi64(src1);
            self.xmm[dst] = u128::from(lo) | (u128::from(hi) << 64);
            self.ymm_hi[dst] = 0;
            Ok(())
        } else if insn.op0_kind() == OpKind::Register {
            let dst = xmm_index(insn.op0_register())?;
            let lo = self.read_xmm64_op(insn, 1)?;
            self.xmm[dst] = u128::from(lo);
            self.ymm_hi[dst] = 0;
            Ok(())
        } else {
            let lo = self.read_xmm64_op(insn, 1)?;
            let addr = self.eff_addr(insn)?;
            self.write_uint(addr, 8, lo);
            Ok(())
        }
    }

    fn exec_avx_scalar_f64(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let dst = xmm_index(insn.op0_register())?;
        let src1 = xmm_index(insn.op1_register())?;
        let a = f64::from_bits(self.xmm_lo64(src1));
        let b = f64::from_bits(self.read_xmm64_op(insn, 2)?);
        let r = match insn.mnemonic() {
            Mnemonic::Vaddsd => a + b,
            Mnemonic::Vsubsd => a - b,
            Mnemonic::Vmulsd => a * b,
            Mnemonic::Vdivsd => a / b,
            Mnemonic::Vsqrtsd => b.sqrt(),
            _ => unreachable!(),
        };
        let hi = self.xmm_hi64(src1);
        self.xmm[dst] = u128::from(r.to_bits()) | (u128::from(hi) << 64);
        self.ymm_hi[dst] = 0;
        Ok(())
    }

    fn exec_avx_packed(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let (dst, is256) = vec_reg_info(insn.op0_register())?;
        if insn.mnemonic() == Mnemonic::Vsqrtpd {
            if is256 {
                let src = self.read_ymm_op(insn, 1)?;
                self.xmm[dst] = eval_packed_128(Mnemonic::Sqrtpd, 0, src[0]);
                self.ymm_hi[dst] = eval_packed_128(Mnemonic::Sqrtpd, 0, src[1]);
            } else {
                let src = self.read_xmm_op(insn, 1)?;
                self.xmm[dst] = eval_packed_128(Mnemonic::Sqrtpd, 0, src);
                self.ymm_hi[dst] = 0;
            }
            return Ok(());
        }
        let base_mn = match insn.mnemonic() {
            Mnemonic::Vpaddq => Mnemonic::Paddq,
            Mnemonic::Vpsubq => Mnemonic::Psubq,
            Mnemonic::Vpaddd => Mnemonic::Paddd,
            Mnemonic::Vpsubd => Mnemonic::Psubd,
            Mnemonic::Vpand => Mnemonic::Pand,
            Mnemonic::Vpandn => Mnemonic::Pandn,
            Mnemonic::Vpor => Mnemonic::Por,
            Mnemonic::Vpxor => Mnemonic::Pxor,
            Mnemonic::Vpcmpeqd => Mnemonic::Pcmpeqd,
            Mnemonic::Vpcmpeqq => Mnemonic::Pcmpeqq,
            Mnemonic::Vpcmpgtd => Mnemonic::Pcmpgtd,
            Mnemonic::Vpcmpgtq => Mnemonic::Pcmpgtq,
            Mnemonic::Vpmuludq => Mnemonic::Pmuludq,
            Mnemonic::Vpmulld => Mnemonic::Pmulld,
            Mnemonic::Vpunpcklqdq => Mnemonic::Punpcklqdq,
            Mnemonic::Vpunpckhqdq => Mnemonic::Punpckhqdq,
            Mnemonic::Vaddpd => Mnemonic::Addpd,
            Mnemonic::Vsubpd => Mnemonic::Subpd,
            Mnemonic::Vmulpd => Mnemonic::Mulpd,
            Mnemonic::Vdivpd => Mnemonic::Divpd,
            Mnemonic::Vxorpd => Mnemonic::Xorpd,
            Mnemonic::Vandpd => Mnemonic::Andpd,
            Mnemonic::Vorpd => Mnemonic::Orpd,
            _ => unreachable!(),
        };
        if is256 {
            let src1 = ymm_index(insn.op1_register())?;
            let a = [self.xmm[src1], self.ymm_hi[src1]];
            let b = self.read_ymm_op(insn, 2)?;
            self.xmm[dst] = eval_packed_128(base_mn, a[0], b[0]);
            self.ymm_hi[dst] = eval_packed_128(base_mn, a[1], b[1]);
        } else {
            let src1 = xmm_index(insn.op1_register())?;
            let a = self.xmm[src1];
            let b = self.read_xmm_op(insn, 2)?;
            self.xmm[dst] = eval_packed_128(base_mn, a, b);
            self.ymm_hi[dst] = 0;
        }
        Ok(())
    }

    fn exec_avx_shift(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let (dst, is256) = vec_reg_info(insn.op0_register())?;
        let base_mn = match insn.mnemonic() {
            Mnemonic::Vpsllq => Mnemonic::Psllq,
            Mnemonic::Vpsrlq => Mnemonic::Psrlq,
            Mnemonic::Vpslld => Mnemonic::Pslld,
            Mnemonic::Vpsrld => Mnemonic::Psrld,
            Mnemonic::Vpslldq => Mnemonic::Pslldq,
            Mnemonic::Vpsrldq => Mnemonic::Psrldq,
            _ => unreachable!(),
        };
        let cnt = if insn.op2_kind() == OpKind::Immediate8 {
            u64::from(insn.immediate8())
        } else {
            self.read_xmm64_op(insn, 2)?
        };
        if is256 {
            let src1 = ymm_index(insn.op1_register())?;
            self.xmm[dst] = eval_shift_128(base_mn, self.xmm[src1], cnt);
            self.ymm_hi[dst] = eval_shift_128(base_mn, self.ymm_hi[src1], cnt);
        } else {
            let src1 = xmm_index(insn.op1_register())?;
            self.xmm[dst] = eval_shift_128(base_mn, self.xmm[src1], cnt);
            self.ymm_hi[dst] = 0;
        }
        Ok(())
    }

    fn exec_vpgatherqq(&mut self, insn: &Instruction) -> Result<(), EmuError> {
        let (dst, is256) = vec_reg_info(insn.op0_register())?;
        let (mask_reg, _) = vec_reg_info(insn.op2_register())?;
        let (idx_reg, _) = vec_reg_info(insn.memory_index())?;
        let base_addr = match insn.memory_base() {
            Register::None => insn.memory_displacement64(),
            r => {
                let (idx, sz, _) = gpr_info(r)
                    .ok_or_else(|| EmuError::x86(format!("vpgatherqq base {r:?}")))?;
                mask_size(self.regs[idx], sz).wrapping_add(insn.memory_displacement64())
            }
        };
        let scale = u64::from(insn.memory_index_scale());
        let indices = [
            self.xmm[idx_reg] as u64,
            (self.xmm[idx_reg] >> 64) as u64,
            self.ymm_hi[idx_reg] as u64,
            (self.ymm_hi[idx_reg] >> 64) as u64,
        ];
        let masks = [
            self.xmm[mask_reg] as u64,
            (self.xmm[mask_reg] >> 64) as u64,
            self.ymm_hi[mask_reg] as u64,
            (self.ymm_hi[mask_reg] >> 64) as u64,
        ];
        let mut out = [
            self.xmm[dst] as u64,
            (self.xmm[dst] >> 64) as u64,
            self.ymm_hi[dst] as u64,
            (self.ymm_hi[dst] >> 64) as u64,
        ];
        let lanes = if is256 { 4 } else { 2 };
        for i in 0..lanes {
            if (masks[i] >> 63) != 0 {
                let addr = base_addr.wrapping_add(indices[i].wrapping_mul(scale));
                out[i] = self.read_uint(addr, 8);
            }
        }
        self.xmm[dst] = u128::from(out[0]) | (u128::from(out[1]) << 64);
        self.ymm_hi[dst] = if is256 {
            u128::from(out[2]) | (u128::from(out[3]) << 64)
        } else {
            0
        };
        self.xmm[mask_reg] = 0;
        self.ymm_hi[mask_reg] = 0;
        Ok(())
    }
}

// ============================================================================
// Pure Vector & Register Helpers
// ============================================================================

fn lane_u64s(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

fn from_u64s(a: [u64; 2]) -> u128 {
    u128::from(a[0]) | (u128::from(a[1]) << 64)
}

fn lane_u32s(v: u128) -> [u32; 4] {
    [
        v as u32,
        (v >> 32) as u32,
        (v >> 64) as u32,
        (v >> 96) as u32,
    ]
}

fn from_u32s(a: [u32; 4]) -> u128 {
    u128::from(a[0])
        | (u128::from(a[1]) << 32)
        | (u128::from(a[2]) << 64)
        | (u128::from(a[3]) << 96)
}

fn shuffle_dwords_128(v: u128, imm: u8) -> u128 {
    let d = lane_u32s(v);
    let out = [
        d[(imm & 3) as usize],
        d[((imm >> 2) & 3) as usize],
        d[((imm >> 4) & 3) as usize],
        d[((imm >> 6) & 3) as usize],
    ];
    from_u32s(out)
}

fn eval_packed_128(mn: Mnemonic, a: u128, b: u128) -> u128 {
    match mn {
        Mnemonic::Xorpd | Mnemonic::Pxor => a ^ b,
        Mnemonic::Andpd | Mnemonic::Pand => a & b,
        Mnemonic::Andnpd | Mnemonic::Pandn => (!a) & b,
        Mnemonic::Orpd | Mnemonic::Por => a | b,
        Mnemonic::Paddq => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            from_u64s([a0.wrapping_add(b0), a1.wrapping_add(b1)])
        }
        Mnemonic::Psubq => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            from_u64s([a0.wrapping_sub(b0), a1.wrapping_sub(b1)])
        }
        Mnemonic::Paddd => {
            let x = lane_u32s(a);
            let y = lane_u32s(b);
            from_u32s([
                x[0].wrapping_add(y[0]),
                x[1].wrapping_add(y[1]),
                x[2].wrapping_add(y[2]),
                x[3].wrapping_add(y[3]),
            ])
        }
        Mnemonic::Psubd => {
            let x = lane_u32s(a);
            let y = lane_u32s(b);
            from_u32s([
                x[0].wrapping_sub(y[0]),
                x[1].wrapping_sub(y[1]),
                x[2].wrapping_sub(y[2]),
                x[3].wrapping_sub(y[3]),
            ])
        }
        Mnemonic::Paddw | Mnemonic::Psubw => {
            let mut out = 0u128;
            for i in 0..8 {
                let x = ((a >> (16 * i)) & 0xffff) as u16;
                let y = ((b >> (16 * i)) & 0xffff) as u16;
                let r = if mn == Mnemonic::Paddw {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                };
                out |= u128::from(r) << (16 * i);
            }
            out
        }
        Mnemonic::Paddb | Mnemonic::Psubb => {
            let mut out = 0u128;
            for i in 0..16 {
                let x = ((a >> (8 * i)) & 0xff) as u8;
                let y = ((b >> (8 * i)) & 0xff) as u8;
                let r = if mn == Mnemonic::Paddb {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                };
                out |= u128::from(r) << (8 * i);
            }
            out
        }
        Mnemonic::Punpcklqdq => from_u64s([a as u64, b as u64]),
        Mnemonic::Punpckhqdq => from_u64s([(a >> 64) as u64, (b >> 64) as u64]),
        Mnemonic::Pmuludq => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            from_u64s([
                u64::from(a0 as u32) * u64::from(b0 as u32),
                u64::from(a1 as u32) * u64::from(b1 as u32),
            ])
        }
        Mnemonic::Pmulld => {
            let x = lane_u32s(a);
            let y = lane_u32s(b);
            from_u32s([
                x[0].wrapping_mul(y[0]),
                x[1].wrapping_mul(y[1]),
                x[2].wrapping_mul(y[2]),
                x[3].wrapping_mul(y[3]),
            ])
        }
        Mnemonic::Pcmpeqd => {
            let x = lane_u32s(a);
            let y = lane_u32s(b);
            from_u32s([
                if x[0] == y[0] { u32::MAX } else { 0 },
                if x[1] == y[1] { u32::MAX } else { 0 },
                if x[2] == y[2] { u32::MAX } else { 0 },
                if x[3] == y[3] { u32::MAX } else { 0 },
            ])
        }
        Mnemonic::Pcmpeqq => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            from_u64s([
                if a0 == b0 { u64::MAX } else { 0 },
                if a1 == b1 { u64::MAX } else { 0 },
            ])
        }
        Mnemonic::Pcmpgtd => {
            let x = lane_u32s(a);
            let y = lane_u32s(b);
            from_u32s([
                if (x[0] as i32) > (y[0] as i32) { u32::MAX } else { 0 },
                if (x[1] as i32) > (y[1] as i32) { u32::MAX } else { 0 },
                if (x[2] as i32) > (y[2] as i32) { u32::MAX } else { 0 },
                if (x[3] as i32) > (y[3] as i32) { u32::MAX } else { 0 },
            ])
        }
        Mnemonic::Pcmpgtq => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            from_u64s([
                if (a0 as i64) > (b0 as i64) { u64::MAX } else { 0 },
                if (a1 as i64) > (b1 as i64) { u64::MAX } else { 0 },
            ])
        }
        Mnemonic::Addpd
        | Mnemonic::Subpd
        | Mnemonic::Mulpd
        | Mnemonic::Divpd
        | Mnemonic::Sqrtpd
        | Mnemonic::Minpd
        | Mnemonic::Maxpd => {
            let [a0, a1] = lane_u64s(a);
            let [b0, b1] = lane_u64s(b);
            let f = |x: u64, y: u64| -> u64 {
                let fa = f64::from_bits(x);
                let fb = f64::from_bits(y);
                let r = match mn {
                    Mnemonic::Addpd => fa + fb,
                    Mnemonic::Subpd => fa - fb,
                    Mnemonic::Mulpd => fa * fb,
                    Mnemonic::Divpd => fa / fb,
                    Mnemonic::Sqrtpd => fb.sqrt(),
                    Mnemonic::Minpd => if fa < fb { fa } else { fb },
                    Mnemonic::Maxpd => if fa > fb { fa } else { fb },
                    _ => unreachable!(),
                };
                r.to_bits()
            };
            from_u64s([f(a0, b0), f(a1, b1)])
        }
        _ => unreachable!(),
    }
}

fn eval_shift_128(mn: Mnemonic, a: u128, cnt: u64) -> u128 {
    match mn {
        Mnemonic::Psllq => {
            if cnt >= 64 {
                0
            } else {
                let [a0, a1] = lane_u64s(a);
                from_u64s([a0 << cnt, a1 << cnt])
            }
        }
        Mnemonic::Psrlq => {
            if cnt >= 64 {
                0
            } else {
                let [a0, a1] = lane_u64s(a);
                from_u64s([a0 >> cnt, a1 >> cnt])
            }
        }
        Mnemonic::Pslld => {
            if cnt >= 32 {
                0
            } else {
                let x = lane_u32s(a);
                from_u32s([x[0] << cnt, x[1] << cnt, x[2] << cnt, x[3] << cnt])
            }
        }
        Mnemonic::Psrld => {
            if cnt >= 32 {
                0
            } else {
                let x = lane_u32s(a);
                from_u32s([x[0] >> cnt, x[1] >> cnt, x[2] >> cnt, x[3] >> cnt])
            }
        }
        Mnemonic::Psrad => {
            let s = cnt.min(31) as u32;
            let x = lane_u32s(a);
            from_u32s([
                ((x[0] as i32) >> s) as u32,
                ((x[1] as i32) >> s) as u32,
                ((x[2] as i32) >> s) as u32,
                ((x[3] as i32) >> s) as u32,
            ])
        }
        Mnemonic::Pslldq => {
            if cnt >= 16 { 0 } else { a << (8 * cnt) }
        }
        Mnemonic::Psrldq => {
            if cnt >= 16 { 0 } else { a >> (8 * cnt) }
        }
        _ => unreachable!(),
    }
}

fn mask_size(v: u64, size: usize) -> u64 {
    match size {
        1 => v & 0xff,
        2 => v & 0xffff,
        4 => v & 0xffff_ffff,
        _ => v,
    }
}

fn sign_extend(v: u64, size: usize) -> u64 {
    match size {
        1 => (v as i8) as i64 as u64,
        2 => (v as i16) as i64 as u64,
        4 => (v as i32) as i64 as u64,
        _ => v,
    }
}

fn read_imm(insn: &Instruction, op_idx: u32) -> u64 {
    match insn.op_kind(op_idx) {
        OpKind::Immediate8 => u64::from(insn.immediate8()),
        OpKind::Immediate8_2nd => u64::from(insn.immediate8_2nd()),
        OpKind::Immediate16 => u64::from(insn.immediate16()),
        OpKind::Immediate32 => u64::from(insn.immediate32()),
        OpKind::Immediate64 => insn.immediate64(),
        OpKind::Immediate8to16 => u64::from(insn.immediate8to16() as u16),
        OpKind::Immediate8to32 => u64::from(insn.immediate8to32() as u32),
        OpKind::Immediate8to64 => insn.immediate8to64() as u64,
        OpKind::Immediate32to64 => insn.immediate32to64() as u64,
        _ => 0,
    }
}

fn is_seg_reg(r: Register) -> bool {
    matches!(
        r,
        Register::ES | Register::CS | Register::SS | Register::DS | Register::FS | Register::GS
    )
}

fn xmm_index(r: Register) -> Result<usize, EmuError> {
    let idx = match r {
        Register::XMM0 => 0,
        Register::XMM1 => 1,
        Register::XMM2 => 2,
        Register::XMM3 => 3,
        Register::XMM4 => 4,
        Register::XMM5 => 5,
        Register::XMM6 => 6,
        Register::XMM7 => 7,
        Register::XMM8 => 8,
        Register::XMM9 => 9,
        Register::XMM10 => 10,
        Register::XMM11 => 11,
        Register::XMM12 => 12,
        Register::XMM13 => 13,
        Register::XMM14 => 14,
        Register::XMM15 => 15,
        other => return Err(EmuError::x86(format!("not an XMM register: {other:?}"))),
    };
    Ok(idx)
}

fn ymm_index(r: Register) -> Result<usize, EmuError> {
    let idx = match r {
        Register::YMM0 => 0,
        Register::YMM1 => 1,
        Register::YMM2 => 2,
        Register::YMM3 => 3,
        Register::YMM4 => 4,
        Register::YMM5 => 5,
        Register::YMM6 => 6,
        Register::YMM7 => 7,
        Register::YMM8 => 8,
        Register::YMM9 => 9,
        Register::YMM10 => 10,
        Register::YMM11 => 11,
        Register::YMM12 => 12,
        Register::YMM13 => 13,
        Register::YMM14 => 14,
        Register::YMM15 => 15,
        other => return Err(EmuError::x86(format!("not a YMM register: {other:?}"))),
    };
    Ok(idx)
}

fn vec_reg_info(r: Register) -> Result<(usize, bool), EmuError> {
    if let Ok(idx) = xmm_index(r) {
        return Ok((idx, false));
    }
    if let Ok(idx) = ymm_index(r) {
        return Ok((idx, true));
    }
    Err(EmuError::x86(format!("not an XMM/YMM register: {r:?}")))
}

fn gpr_info(r: Register) -> Option<(usize, usize, bool)> {
    Some(match r {
        Register::AL => (0, 1, false),
        Register::CL => (1, 1, false),
        Register::DL => (2, 1, false),
        Register::BL => (3, 1, false),
        Register::AH => (0, 1, true),
        Register::CH => (1, 1, true),
        Register::DH => (2, 1, true),
        Register::BH => (3, 1, true),
        Register::SPL => (4, 1, false),
        Register::BPL => (5, 1, false),
        Register::SIL => (6, 1, false),
        Register::DIL => (7, 1, false),
        Register::R8L => (8, 1, false),
        Register::R9L => (9, 1, false),
        Register::R10L => (10, 1, false),
        Register::R11L => (11, 1, false),
        Register::R12L => (12, 1, false),
        Register::R13L => (13, 1, false),
        Register::R14L => (14, 1, false),
        Register::R15L => (15, 1, false),

        Register::AX => (0, 2, false),
        Register::CX => (1, 2, false),
        Register::DX => (2, 2, false),
        Register::BX => (3, 2, false),
        Register::SP => (4, 2, false),
        Register::BP => (5, 2, false),
        Register::SI => (6, 2, false),
        Register::DI => (7, 2, false),
        Register::R8W => (8, 2, false),
        Register::R9W => (9, 2, false),
        Register::R10W => (10, 2, false),
        Register::R11W => (11, 2, false),
        Register::R12W => (12, 2, false),
        Register::R13W => (13, 2, false),
        Register::R14W => (14, 2, false),
        Register::R15W => (15, 2, false),

        Register::EAX => (0, 4, false),
        Register::ECX => (1, 4, false),
        Register::EDX => (2, 4, false),
        Register::EBX => (3, 4, false),
        Register::ESP => (4, 4, false),
        Register::EBP => (5, 4, false),
        Register::ESI => (6, 4, false),
        Register::EDI => (7, 4, false),
        Register::R8D => (8, 4, false),
        Register::R9D => (9, 4, false),
        Register::R10D => (10, 4, false),
        Register::R11D => (11, 4, false),
        Register::R12D => (12, 4, false),
        Register::R13D => (13, 4, false),
        Register::R14D => (14, 4, false),
        Register::R15D => (15, 4, false),

        Register::RAX => (0, 8, false),
        Register::RCX => (1, 8, false),
        Register::RDX => (2, 8, false),
        Register::RBX => (3, 8, false),
        Register::RSP => (4, 8, false),
        Register::RBP => (5, 8, false),
        Register::RSI => (6, 8, false),
        Register::RDI => (7, 8, false),
        Register::R8 => (8, 8, false),
        Register::R9 => (9, 8, false),
        Register::R10 => (10, 8, false),
        Register::R11 => (11, 8, false),
        Register::R12 => (12, 8, false),
        Register::R13 => (13, 8, false),
        Register::R14 => (14, 8, false),
        Register::R15 => (15, 8, false),

        _ => return None,
    })
}

/// Loads and executes a freestanding `x86_64-unknown-none-elf` ELF64 image.
pub fn run_x86_elf(elf_bytes: &[u8]) -> Result<X86Outcome, EmuError> {
    let mut m = X86Machine::new();
    m.load_elf(elf_bytes)?;
    m.run(X86_MAX_STEPS)?;
    Ok(m.outcome())
}

/// Loads and executes a flat freestanding x86-64 raw binary (`--image=bin`) at
/// [`X86_FREESTANDING_BASE`].
pub fn run_x86_bin(bin: &[u8]) -> Result<X86Outcome, EmuError> {
    let mut m = X86Machine::new();
    m.load_bin(bin, X86_FREESTANDING_BASE)?;
    m.run(X86_MAX_STEPS)?;
    Ok(m.outcome())
}

/// Loads and executes a freestanding x86-64 Intel HEX firmware image (`--image=hex`).
pub fn run_x86_hex(hex_bytes: &[u8]) -> Result<X86Outcome, EmuError> {
    let mut m = X86Machine::new();
    m.load_hex(hex_bytes)?;
    m.run(X86_MAX_STEPS)?;
    Ok(m.outcome())
}
