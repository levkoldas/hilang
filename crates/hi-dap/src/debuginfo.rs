//! ELF64 + DWARF 5 debug information reader and `.eh_frame` CFI unwinder
//! powered by `object` and `gimli`.
//!
//! Reads:
//! - `.debug_line` (DWARF 5 line-number program)
//! - `.debug_info`, `.debug_abbrev`, `.debug_str` (subprograms, parameters, abstract origins, inlined subroutines)
//! - `.debug_loclists` (parameter location lists)
//! - `.debug_rnglists` (inlined subroutine address ranges)
//! - `.eh_frame` (Call Frame Information for stack unwinding and saved-register recovery)

use std::collections::BTreeMap;

use gimli::{
    AttributeValue, BaseAddresses, CfaRule, DebuggingInformationEntry, Dwarf, EhFrame, EndianSlice,
    Endianity, LittleEndian, LocationListsOffset, Operation, Register, RegisterRule, SectionId,
    Unit, UnitOffset, UnwindContext, UnwindSection,
};
use hashbrown::HashMap;
use object::{Architecture, Object, ObjectSection};

/// Machine register ABI numbering for DWARF / CFI unwinding and location evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Abi {
    pub sp: u64,
    pub pc: u64,
    pub callee_saved: &'static [u64],
    pub vector_lo: u64,
    pub vector_hi: u64,
}

/// x86-64 System V DWARF register columns (`rsp=7`, `rip=16`, `xmm0..15=17..32`).
pub const X86_64_ABI: Abi = Abi {
    sp: 7,
    pc: 16,
    callee_saved: &[3, 6, 12, 13, 14, 15],
    vector_lo: 17,
    vector_hi: 32,
};

/// AArch64 DWARF register columns (`x0..30=0..30`, `sp=31`, synthetic `pc=32`, `v0..31=64..95`).
pub const AARCH64_ABI: Abi = Abi {
    sp: 31,
    pc: 32,
    callee_saved: &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
    vector_lo: 64,
    vector_hi: 95,
};

/// Returns the ABI for a natively debuggable architecture, if supported.
#[must_use]
pub fn abi_of(arch: Architecture) -> Option<Abi> {
    match arch {
        Architecture::X86_64 => Some(X86_64_ABI),
        Architecture::Aarch64 => Some(AARCH64_ABI),
        _ => None,
    }
}

/// Returns the default Linux target triple for an ELF architecture.
#[must_use]
pub fn elf_triple(arch: Architecture) -> &'static str {
    match arch {
        Architecture::X86_64 => "x86_64-unknown-linux-gnu",
        Architecture::Aarch64 => "aarch64-unknown-linux-gnu",
        Architecture::Riscv64 => "riscv64-unknown-linux-gnu",
        _ => "unknown-unknown-unknown",
    }
}

/// Where a known general-purpose register's value lives for `setVariable` writeback.
pub const SLOT_LIVE: u64 = 0;
pub const SLOT_NONE: u64 = u64::MAX;

/// General-purpose register columns of a frame (plus synthetic PC column),
/// tracking which columns are known and where each known value is stored.
#[derive(Debug, Clone, Copy)]
pub struct RegSet {
    pub v: [u64; 33],
    pub slot: [u64; 33],
    pub known: u64,
}

impl Default for RegSet {
    fn default() -> Self {
        Self {
            v: [0; 33],
            slot: [0; 33],
            known: 0,
        }
    }
}

impl RegSet {
    #[inline]
    pub fn set(&mut self, col: u64, val: u64) {
        self.set_at(col, val, SLOT_LIVE);
    }

    #[inline]
    pub fn set_at(&mut self, col: u64, val: u64, slot: u64) {
        if (col as usize) < self.v.len() {
            self.v[col as usize] = val;
            self.slot[col as usize] = slot;
            self.known |= 1u64 << col;
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, col: u64) -> Option<u64> {
        if (col as usize) < self.v.len() && (self.known & (1u64 << col)) != 0 {
            Some(self.v[col as usize])
        } else {
            None
        }
    }
}

/// One physical activation frame recovered by `.eh_frame` unwinding.
#[derive(Debug, Clone)]
pub struct Frame {
    /// Runtime PC address.
    pub pc: u64,
    /// Canonical Frame Address (runtime address).
    pub cfa: u64,
    pub regs: RegSet,
    /// Index into [`ProgramInfo::funcs`], if known.
    pub func_idx: Option<usize>,
    /// 0 for the innermost frame, 1 for its caller, etc.
    pub depth: usize,
}

impl Frame {
    /// Link-time PC address identifying the code of this frame.
    /// Non-innermost frames use `pc - bias - 1` so the `call` instruction (not
    /// the following line or function) is matched.
    #[inline]
    #[must_use]
    pub fn lookup_pc(&self, bias: u64) -> u64 {
        let link = self.pc.saturating_sub(bias);
        if self.depth > 0 {
            link.saturating_sub(1)
        } else {
            link
        }
    }
}

/// One DWARF location range (`[lo, hi)` link-time addresses -> DWARF expression bytes).
#[derive(Debug, Clone)]
pub struct LocRange {
    pub lo: u64,
    pub hi: u64,
    pub expr: Vec<u8>,
}

/// A formal parameter or local variable described in DWARF `.debug_info`.
#[derive(Debug, Clone)]
pub struct ParamInfo {
    pub name: String,
    pub locs: Vec<LocRange>,
}

/// One inlined call (`DW_TAG_inlined_subroutine`) inside a concrete subprogram.
#[derive(Debug, Clone)]
pub struct InlinedCall {
    pub name: String,
    pub decl_line: usize,
    pub ranges: Vec<(u64, u64)>,
    pub entry: u64,
    pub call_file: String,
    pub call_line: usize,
    pub call_col: usize,
    pub params: Vec<ParamInfo>,
    /// Index of enclosing `InlinedCall` inside `FunctionInfo::inlined`, if nested.
    pub parent: Option<usize>,
    pub depth: usize,
}

impl InlinedCall {
    #[must_use]
    pub fn contains(&self, addr: u64) -> bool {
        self.ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
    }
}

/// One concrete DWARF subprogram (`DW_TAG_subprogram` with code addresses).
#[derive(Debug, Clone)]
pub struct FunctionInfo {
    pub name: String,
    pub low: u64,
    pub high: u64,
    pub decl_line: usize,
    pub frame_base: Vec<u8>,
    pub params: Vec<ParamInfo>,
    pub has_lines: bool,
    pub inlined: Vec<InlinedCall>,
}

/// One row of the DWARF 5 `.debug_line` matrix.
#[derive(Debug, Clone)]
pub struct LineRow {
    pub addr: u64,
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub stmt: bool,
    pub end: bool,
}

/// Where a source function's code starts (its own entry or an inlined copy).
#[derive(Debug, Clone)]
pub struct EntryPoint {
    pub addr: u64,
    pub func_idx: usize,
    pub inline_idx: Option<usize>,
    pub decl_line: usize,
}

/// Errors evaluating a DWARF variable location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocError {
    OptimizedOut,
    Unavailable,
    Other(String),
}

impl std::fmt::Display for LocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OptimizedOut => f.write_str("optimized out"),
            Self::Unavailable => f.write_str("unavailable"),
            Self::Other(s) => f.write_str(s),
        }
    }
}

/// Writable or computed storage location of a variable in a stopped frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Reg(u64),
    Vector(u64),
    Memory(u64),
    Computed(u64),
}

/// Runtime state callbacks passed to the DWARF location evaluator.
pub struct MachineState<'a> {
    pub abi: Abi,
    pub frame: &'a Frame,
    pub bias: u64,
    pub read_word: &'a dyn Fn(u64) -> Result<u64, String>,
    pub read_vector: &'a dyn Fn(usize) -> Result<u64, String>,
    pub frame_base: &'a [u8],
}

/// Parsed DWARF 5 + `.eh_frame` debug information for an ELF64 executable.
#[derive(Debug, Clone)]
pub struct ProgramInfo {
    pub arch: Architecture,
    pub abi: Option<Abi>,
    pub entry: u64,
    pub primary: String,
    pub funcs: Vec<FunctionInfo>,
    pub rows: Vec<LineRow>,
    eh_frame: Vec<u8>,
    eh_frame_addr: u64,
}

struct AbstractFn {
    name: String,
    decl_line: usize,
    params: Vec<String>,
    param_at: HashMap<usize, usize>,
}

struct PendingInline {
    func_idx: usize,
    inline_idx: usize,
    origin: usize,
    arg_origins: Vec<(usize, usize)>, // (inline param index, abstract param offset)
}

impl ProgramInfo {
    /// Parses ELF64 DWARF 5 sections and `.eh_frame` from raw executable bytes.
    pub fn load(data: &[u8]) -> Result<Self, String> {
        let obj = object::File::parse(data).map_err(|e| format!("ELF parse: {e}"))?;
        let arch = obj.architecture();
        let abi = abi_of(arch);
        let entry = obj.entry();

        let (eh_frame, eh_frame_addr) = match obj.section_by_name(".eh_frame") {
            Some(sec) => {
                let bytes = sec
                    .data()
                    .map_err(|e| format!(".eh_frame: {e}"))?
                    .to_vec();
                (bytes, sec.address())
            }
            None => (Vec::new(), 0),
        };

        let load_section = |id: SectionId| -> Result<EndianSlice<'_, LittleEndian>, String> {
            let bytes = match obj.section_by_name(id.name()) {
                Some(s) => s
                    .data()
                    .map_err(|e| format!("{}: {e}", id.name()))?,
                None => &[],
            };
            Ok(EndianSlice::new(bytes, LittleEndian))
        };

        let dwarf = Dwarf::load(load_section)?;

        let mut prog = Self {
            arch,
            abi,
            entry,
            primary: String::new(),
            funcs: Vec::new(),
            rows: Vec::new(),
            eh_frame,
            eh_frame_addr,
        };

        let mut units = dwarf.units();
        while let Some(header) = units
            .next()
            .map_err(|e| format!(".debug_info unit header: {e}"))?
        {
            let unit = dwarf
                .unit(header)
                .map_err(|e| format!(".debug_info unit: {e}"))?;
            prog.read_unit(&dwarf, &unit)?;
        }

        prog.funcs.sort_by_key(|f| f.low);
        prog.rows.sort_by_key(|r| r.addr);

        // Mark functions that have at least one non-end line-table row inside [low, high).
        for row in &prog.rows {
            if !row.end
                && row.line != 0
                && let Some(idx) = prog.func_idx_at(row.addr)
            {
                prog.funcs[idx].has_lines = true;
            }
        }

        Ok(prog)
    }

    fn read_unit<E: Endianity>(
        &mut self,
        dwarf: &Dwarf<EndianSlice<'_, E>>,
        unit: &Unit<EndianSlice<'_, E>>,
    ) -> Result<(), String> {
        let files = self.read_line_program(dwarf, unit)?;

        let mut abstract_fns: HashMap<usize, AbstractFn> = HashMap::new();
        let mut pending: Vec<PendingInline> = Vec::new();
        let unit_start_func = self.funcs.len();

        // Walk DIE tree with an explicit parent stack.
        #[derive(Clone, Copy)]
        enum Ctx {
            Root,
            AbstractSubprogram(usize),
            ConcreteSubprogram(usize),
            Inlined {
                func_idx: usize,
                inline_idx: usize,
                pending_idx: usize,
            },
            Other,
        }

        let mut stack: Vec<(isize, Ctx)> = vec![(-1, Ctx::Root)];
        let mut entries = unit.entries();

        while let Some(entry) = entries
            .next_dfs()
            .map_err(|e| format!(".debug_info DIE: {e}"))?
        {
            let depth = entry.depth();
            while stack.len() > 1 && stack.last().is_some_and(|&(d, _)| d >= depth) {
                stack.pop();
            }
            let parent_ctx = stack.last().map_or(Ctx::Root, |&(_, c)| c);

            let this_ctx = match entry.tag() {
                gimli::DW_TAG_compile_unit => {
                    if self.primary.is_empty()
                        && let Some(name) = attr_string(dwarf, unit, entry, gimli::DW_AT_name)?
                    {
                        self.primary = name;
                    }
                    Ctx::Root
                }
                gimli::DW_TAG_subprogram => {
                    let low_pc = entry
                        .attr_value(gimli::DW_AT_low_pc)
                        .and_then(|v| match v {
                            AttributeValue::Addr(a) => Some(a),
                            _ => None,
                        });
                    let name = attr_string(dwarf, unit, entry, gimli::DW_AT_name)?
                        .unwrap_or_default();
                    let decl_line = attr_u64(entry, gimli::DW_AT_decl_line)
                        .unwrap_or(0) as usize;

                    if let Some(low) = low_pc {
                        let high = match entry.attr_value(gimli::DW_AT_high_pc) {
                            Some(AttributeValue::Addr(a)) => a,
                            Some(v) => low.saturating_add(v.udata_value().unwrap_or(0)),
                            None => low,
                        };
                        let frame_base = entry
                            .attr_value(gimli::DW_AT_frame_base)
                            .and_then(|v| v.exprloc_value())
                            .map(|ex| ex.0.slice().to_vec())
                            .unwrap_or_default();
                        let idx = self.funcs.len();
                        self.funcs.push(FunctionInfo {
                            name,
                            low,
                            high,
                            decl_line,
                            frame_base,
                            params: Vec::new(),
                            has_lines: false,
                            inlined: Vec::new(),
                        });
                        Ctx::ConcreteSubprogram(idx)
                    } else {
                        let off = entry.offset().0;
                        abstract_fns.insert(
                            off,
                            AbstractFn {
                                name,
                                decl_line,
                                params: Vec::new(),
                                param_at: HashMap::new(),
                            },
                        );
                        Ctx::AbstractSubprogram(off)
                    }
                }
                gimli::DW_TAG_formal_parameter | gimli::DW_TAG_variable => {
                    match parent_ctx {
                        Ctx::AbstractSubprogram(abs_off) => {
                            if entry.tag() == gimli::DW_TAG_formal_parameter
                                && let Some(abs) = abstract_fns.get_mut(&abs_off)
                            {
                                let pname = attr_string(dwarf, unit, entry, gimli::DW_AT_name)?
                                    .unwrap_or_default();
                                let idx = abs.params.len();
                                abs.param_at.insert(entry.offset().0, idx);
                                abs.params.push(pname);
                            }
                        }
                        Ctx::ConcreteSubprogram(func_idx) => {
                            let pname = attr_string(dwarf, unit, entry, gimli::DW_AT_name)?
                                .unwrap_or_default();
                            let locs = read_locations(dwarf, unit, entry)?;
                            self.funcs[func_idx].params.push(ParamInfo { name: pname, locs });
                        }
                        Ctx::Inlined {
                            func_idx,
                            inline_idx,
                            pending_idx,
                        } => {
                            let locs = read_locations(dwarf, unit, entry)?;
                            if let Some(origin) = attr_unit_ref(entry, gimli::DW_AT_abstract_origin)
                            {
                                let pidx = self.funcs[func_idx].inlined[inline_idx].params.len();
                                self.funcs[func_idx].inlined[inline_idx]
                                    .params
                                    .push(ParamInfo {
                                        name: String::new(),
                                        locs,
                                    });
                                pending[pending_idx].arg_origins.push((pidx, origin));
                            }
                        }
                        _ => {}
                    }
                    Ctx::Other
                }
                gimli::DW_TAG_inlined_subroutine => {
                    let (func_idx, parent_inl, inl_depth) = match parent_ctx {
                        Ctx::ConcreteSubprogram(fi) => (fi, None, 0),
                        Ctx::Inlined {
                            func_idx,
                            inline_idx,
                            ..
                        } => {
                            let d = self.funcs[func_idx].inlined[inline_idx].depth + 1;
                            (func_idx, Some(inline_idx), d)
                        }
                        _ => {
                            stack.push((depth, Ctx::Other));
                            continue;
                        }
                    };
                    let mut ranges = Vec::new();
                    let mut range_iter = dwarf
                        .die_ranges(unit, entry)
                        .map_err(|e| format!("inlined ranges: {e}"))?;
                    while let Some(r) = range_iter
                        .next()
                        .map_err(|e| format!("inlined range item: {e}"))?
                    {
                        if r.end > r.begin {
                            ranges.push((r.begin, r.end));
                        }
                    }
                    if ranges.is_empty() {
                        stack.push((depth, Ctx::Other));
                        continue;
                    }
                    let entry_pc = entry
                        .attr_value(gimli::DW_AT_entry_pc)
                        .and_then(|v| match v {
                            AttributeValue::Addr(a) => Some(a),
                            _ => None,
                        })
                        .unwrap_or(ranges[0].0);
                    let call_file_idx = attr_u64(entry, gimli::DW_AT_call_file).unwrap_or(0) as usize;
                    let call_file = files.get(call_file_idx).cloned().unwrap_or_default();
                    let call_line = attr_u64(entry, gimli::DW_AT_call_line).unwrap_or(0) as usize;
                    let call_col = attr_u64(entry, gimli::DW_AT_call_column).unwrap_or(0) as usize;

                    if let Some(origin) = attr_unit_ref(entry, gimli::DW_AT_abstract_origin) {
                        let inline_idx = self.funcs[func_idx].inlined.len();
                        self.funcs[func_idx].inlined.push(InlinedCall {
                            name: String::new(),
                            decl_line: 0,
                            ranges,
                            entry: entry_pc,
                            call_file,
                            call_line,
                            call_col,
                            params: Vec::new(),
                            parent: parent_inl,
                            depth: inl_depth,
                        });
                        let pending_idx = pending.len();
                        pending.push(PendingInline {
                            func_idx,
                            inline_idx,
                            origin,
                            arg_origins: Vec::new(),
                        });
                        Ctx::Inlined {
                            func_idx,
                            inline_idx,
                            pending_idx,
                        }
                    } else {
                        Ctx::Other
                    }
                }
                _ => Ctx::Other,
            };

            stack.push((depth, this_ctx));
        }

        // Resolve abstract origins for all inlined calls in this unit.
        for p in pending {
            if let Some(abs) = abstract_fns.get(&p.origin) {
                let inl = &mut self.funcs[p.func_idx].inlined[p.inline_idx];
                inl.name = abs.name.clone();
                inl.decl_line = abs.decl_line;
                let old_params = std::mem::take(&mut inl.params);
                let mut resolved: Vec<ParamInfo> = abs
                    .params
                    .iter()
                    .map(|name| ParamInfo {
                        name: name.clone(),
                        locs: Vec::new(),
                    })
                    .collect();
                for (k, arg_origin) in p.arg_origins {
                    if let Some(&target_idx) = abs.param_at.get(&arg_origin)
                        && k < old_params.len()
                    {
                        resolved[target_idx].locs = old_params[k].locs.clone();
                    }
                }
                inl.params = resolved;
            }
        }

        // Filter out zero-length subprograms added in this unit.
        let mut keep = self.funcs.split_off(unit_start_func);
        keep.retain(|f| f.high > f.low);
        self.funcs.extend(keep);

        Ok(())
    }

    fn read_line_program<E: Endianity>(
        &mut self,
        dwarf: &Dwarf<EndianSlice<'_, E>>,
        unit: &Unit<EndianSlice<'_, E>>,
    ) -> Result<Vec<String>, String> {
        let Some(program) = unit.line_program.clone() else {
            return Ok(Vec::new());
        };
        let header = program.header();
        let mut files = Vec::new();
        let version = header.version();

        // Build file name table indexed identically to DW_AT_call_file / row.file_index().
        // In DWARF 5, file_names() starts at index 0; in DWARF <=4, index 1 is file_names()[0].
        if version < 5 {
            files.push(String::new());
        }
        for file_entry in header.file_names() {
            let name = dwarf
                .attr_string(unit, file_entry.path_name())
                .ok()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            let full = if let Some(dir_attr) = file_entry.directory(header)
                && let Ok(dir_s) = dwarf.attr_string(unit, dir_attr)
            {
                let dir = dir_s.to_string_lossy();
                if !dir.is_empty() && dir != "." && !std::path::Path::new(&name).is_absolute() {
                    format!("{dir}/{name}")
                } else {
                    name
                }
            } else {
                name
            };
            files.push(full);
        }

        let mut rows = program.rows();
        while let Some((_header, row)) = rows
            .next_row()
            .map_err(|e| format!(".debug_line row: {e}"))?
        {
            let file_idx = row.file_index() as usize;
            let file = files.get(file_idx).cloned().unwrap_or_default();
            let line = row.line().map_or(0, |l| l.get() as usize);
            let col = match row.column() {
                gimli::ColumnType::LeftEdge => 0,
                gimli::ColumnType::Column(c) => c.get() as usize,
            };
            self.rows.push(LineRow {
                addr: row.address(),
                file,
                line,
                col,
                stmt: row.is_stmt(),
                end: row.end_sequence(),
            });
        }

        Ok(files)
    }

    /// Replaces relative source file names in line rows and inlined call sites
    /// using `locate`.
    pub fn locate_files<F: Fn(&str) -> String>(&mut self, locate: F) {
        let mut cache: HashMap<String, String> = HashMap::new();
        let mut resolve = |name: &str| -> String {
            if let Some(found) = cache.get(name) {
                return found.clone();
            }
            let mapped = locate(name);
            cache.insert(name.to_owned(), mapped.clone());
            mapped
        };
        for row in &mut self.rows {
            row.file = resolve(&row.file);
        }
        for func in &mut self.funcs {
            for inl in &mut func.inlined {
                inl.call_file = resolve(&inl.call_file);
            }
        }
    }

    /// Returns the index of the function containing link-time address `addr`.
    #[must_use]
    pub fn func_idx_at(&self, addr: u64) -> Option<usize> {
        let idx = self.funcs.partition_point(|f| f.low <= addr);
        if idx == 0 {
            return None;
        }
        let candidate = idx - 1;
        if addr < self.funcs[candidate].high {
            Some(candidate)
        } else {
            None
        }
    }

    /// Returns the function containing link-time address `addr`.
    #[must_use]
    pub fn func_at(&self, addr: u64) -> Option<&FunctionInfo> {
        self.func_idx_at(addr).map(|i| &self.funcs[i])
    }

    /// Returns the line-table row in effect at link-time address `addr`.
    #[must_use]
    pub fn row_at(&self, addr: u64) -> Option<&LineRow> {
        let idx = self.rows.partition_point(|r| r.addr <= addr);
        if idx == 0 {
            return None;
        }
        let row = &self.rows[idx - 1];
        if row.end || row.line == 0 {
            None
        } else {
            Some(row)
        }
    }

    /// Reports whether a statement row starts exactly at link-time address `addr`.
    #[must_use]
    pub fn is_stmt_start(&self, addr: u64) -> bool {
        let mut idx = self.rows.partition_point(|r| r.addr < addr);
        while idx < self.rows.len() && self.rows[idx].addr == addr {
            let r = &self.rows[idx];
            if r.stmt && !r.end && r.line != 0 {
                return true;
            }
            idx += 1;
        }
        false
    }

    /// Returns the indices of inlined calls of `func_idx` containing `addr`, innermost first.
    #[must_use]
    pub fn inline_chain(&self, func_idx: Option<usize>, addr: u64) -> Vec<usize> {
        let Some(fi) = func_idx else {
            return Vec::new();
        };
        let fn_info = &self.funcs[fi];
        let mut out: Vec<usize> = fn_info
            .inlined
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.contains(addr).then_some(i))
            .collect();
        out.sort_by(|&a, &b| fn_info.inlined[b].depth.cmp(&fn_info.inlined[a].depth));
        out
    }

    /// Returns the link-time addresses where a breakpoint at `file:line` binds
    /// (snapping forward to the next line with code if `line` has none), along
    /// with the resolved line number.
    #[must_use]
    pub fn line_addrs(&self, file: &str, line: usize) -> (Vec<u64>, usize) {
        let mut best = 0usize;
        for r in &self.rows {
            if r.stmt && !r.end && r.file == file && r.line >= line && (best == 0 || r.line < best)
            {
                best = r.line;
            }
        }
        if best == 0 {
            return (Vec::new(), 0);
        }

        let mut first: BTreeMap<(usize, Option<usize>), u64> = BTreeMap::new();
        for r in &self.rows {
            if !r.stmt || r.end || r.file != file || r.line != best {
                continue;
            }
            let Some(fi) = self.func_idx_at(r.addr) else {
                continue;
            };
            let inl = self.inline_chain(Some(fi), r.addr).into_iter().next();
            let key = (fi, inl);
            first
                .entry(key)
                .and_modify(|a| {
                    if r.addr < *a {
                        *a = r.addr;
                    }
                })
                .or_insert(r.addr);
        }

        let mut addrs: Vec<u64> = first.into_values().collect();
        addrs.sort_unstable();
        addrs.dedup();
        (addrs, best)
    }

    /// Returns all entry points of function `name` (its concrete subprogram and every inlined copy).
    #[must_use]
    pub fn entries_named(&self, name: &str) -> Vec<EntryPoint> {
        let mut out = Vec::new();
        for (fi, func) in self.funcs.iter().enumerate() {
            if func.name == name {
                out.push(EntryPoint {
                    addr: func.low,
                    func_idx: fi,
                    inline_idx: None,
                    decl_line: func.decl_line,
                });
            }
            for (ii, inl) in func.inlined.iter().enumerate() {
                if inl.name == name {
                    out.push(EntryPoint {
                        addr: inl.entry,
                        func_idx: fi,
                        inline_idx: Some(ii),
                        decl_line: inl.decl_line,
                    });
                }
            }
        }
        out.sort_by_key(|e| e.addr);
        out
    }

    /// Computes the CFA at link-time address `link_pc` given live registers `regs`.
    pub fn cfa_at(&self, link_pc: u64, regs: &RegSet) -> Result<u64, String> {
        self.cfa_at_inner(link_pc, 0, regs, None)
    }

    /// Computes the CFA at link-time address `link_pc` with memory access for
    /// `DW_CFA_def_cfa_expression` rules.
    pub fn cfa_at_with_mem(
        &self,
        link_pc: u64,
        bias: u64,
        regs: &RegSet,
        read_word: &dyn Fn(u64) -> Result<u64, String>,
    ) -> Result<u64, String> {
        self.cfa_at_inner(link_pc, bias, regs, Some(read_word))
    }

    fn cfa_at_inner(
        &self,
        link_pc: u64,
        bias: u64,
        regs: &RegSet,
        read_word: Option<&dyn Fn(u64) -> Result<u64, String>>,
    ) -> Result<u64, String> {
        let eh = EhFrame::new(&self.eh_frame, LittleEndian);
        let bases = BaseAddresses::default().set_eh_frame(self.eh_frame_addr);
        let mut ctx = UnwindContext::new();
        let fde = eh
            .fde_for_address(&bases, link_pc, EhFrame::cie_from_offset)
            .map_err(|e| format!("no .eh_frame FDE at {link_pc:#x}: {e}"))?;
        let row = fde
            .unwind_info_for_address(&eh, &bases, &mut ctx, link_pc)
            .map_err(|e| format!("CFI rules at {link_pc:#x}: {e}"))?;
        eval_cfa(
            &eh,
            fde.cie().encoding(),
            row.cfa(),
            regs,
            bias,
            read_word,
        )
    }

    /// Unwinds the call stack starting from the innermost thread registers `top`
    /// using `.eh_frame` Call Frame Information via `gimli::EhFrame`.
    pub fn unwind(
        &self,
        top: RegSet,
        bias: u64,
        read_word: &dyn Fn(u64) -> Result<u64, String>,
    ) -> Result<Vec<Frame>, String> {
        let abi = self
            .abi
            .ok_or_else(|| format!("no unwinder for {:?} code", self.arch))?;
        let eh = EhFrame::new(&self.eh_frame, LittleEndian);
        let bases = BaseAddresses::default().set_eh_frame(self.eh_frame_addr);
        let mut ctx = UnwindContext::new();

        const MAX_FRAMES: usize = 4096;
        let mut out: Vec<Frame> = Vec::new();
        let mut regs = top;

        for depth in 0..MAX_FRAMES {
            let pc = regs.get(abi.pc).unwrap_or(0);
            let mut frame = Frame {
                pc,
                cfa: 0,
                regs,
                func_idx: None,
                depth,
            };
            let lookup = frame.lookup_pc(bias);
            frame.func_idx = self.func_idx_at(lookup);

            // Use the return address's CFI rules when it lies inside the same FDE
            // (handles callee-pops stack frames cleanly).
            let fde = match eh.fde_for_address(&bases, lookup, EhFrame::cie_from_offset) {
                Ok(f) => f,
                Err(_) => {
                    if depth == 0 {
                        out.push(frame);
                    }
                    return Ok(out);
                }
            };
            let rules_pc = if depth > 0 {
                let next = lookup.saturating_add(1);
                if eh
                    .fde_for_address(&bases, next, EhFrame::cie_from_offset)
                    .is_ok_and(|f2| f2.initial_address() == fde.initial_address())
                {
                    next
                } else {
                    lookup
                }
            } else {
                lookup
            };

            let row = match fde.unwind_info_for_address(&eh, &bases, &mut ctx, rules_pc) {
                Ok(r) => r,
                Err(_) => {
                    if depth == 0 {
                        out.push(frame);
                    }
                    return Ok(out);
                }
            };

            let encoding = fde.cie().encoding();
            let Ok(cfa) = eval_cfa(&eh, encoding, row.cfa(), &regs, bias, Some(read_word)) else {
                out.push(frame);
                return Ok(out);
            };
            frame.cfa = cfa;
            if depth > 0 && frame.cfa <= out[out.len() - 1].cfa {
                return Ok(out);
            }
            out.push(frame);

            // Recover return address.
            let ra_reg = fde.cie().return_address_register();
            let ra_col = u64::from(ra_reg.0);
            let ret_addr = match row.register(ra_reg) {
                Some(RegisterRule::Offset(off)) => {
                    let slot = (cfa as i64).wrapping_add(off) as u64;
                    match read_word(slot) {
                        Ok(v) => v,
                        Err(_) => return Ok(out),
                    }
                }
                Some(RegisterRule::Register(r)) => regs.get(u64::from(r.0)).unwrap_or(0),
                None | Some(RegisterRule::SameValue) => {
                    if ra_col != abi.pc {
                        regs.get(ra_col).unwrap_or(0)
                    } else {
                        0
                    }
                }
                Some(RegisterRule::Undefined) => 0,
                Some(RegisterRule::ValOffset(off)) => (cfa as i64).wrapping_add(off) as u64,
                Some(RegisterRule::Expression(expr)) => {
                    match eval_unwind_expr(
                        &eh,
                        encoding,
                        expr,
                        &regs,
                        bias,
                        Some(cfa),
                        Some(read_word),
                    )
                    .and_then(read_word)
                    {
                        Ok(v) => v,
                        Err(_) => return Ok(out),
                    }
                }
                Some(RegisterRule::ValExpression(expr)) => eval_unwind_expr(
                    &eh,
                    encoding,
                    expr,
                    &regs,
                    bias,
                    Some(cfa),
                    Some(read_word),
                )
                .unwrap_or(0),
                _ => 0,
            };

            if ret_addr == 0 {
                return Ok(out);
            }

            // Recover callee-saved registers for caller frame.
            let mut caller = RegSet::default();
            for &col in abi.callee_saved {
                match row.register(Register(col as u16)) {
                    Some(RegisterRule::Undefined) => {}
                    None | Some(RegisterRule::SameValue) => {
                        if let Some(v) = regs.get(col) {
                            caller.set_at(col, v, regs.slot[col as usize]);
                        }
                    }
                    Some(RegisterRule::Offset(off)) => {
                        let slot = (cfa as i64).wrapping_add(off) as u64;
                        if let Ok(v) = read_word(slot) {
                            caller.set_at(col, v, slot);
                        }
                    }
                    Some(RegisterRule::ValOffset(off)) => {
                        caller.set_at(col, (cfa as i64).wrapping_add(off) as u64, SLOT_NONE);
                    }
                    Some(RegisterRule::Register(r)) => {
                        if let Some(v) = regs.get(u64::from(r.0)) {
                            caller.set_at(col, v, SLOT_NONE);
                        }
                    }
                    Some(RegisterRule::Expression(expr)) => {
                        if let Ok(slot) = eval_unwind_expr(
                            &eh,
                            encoding,
                            expr,
                            &regs,
                            bias,
                            Some(cfa),
                            Some(read_word),
                        ) && let Ok(v) = read_word(slot)
                        {
                            caller.set_at(col, v, slot);
                        }
                    }
                    Some(RegisterRule::ValExpression(expr)) => {
                        if let Ok(v) = eval_unwind_expr(
                            &eh,
                            encoding,
                            expr,
                            &regs,
                            bias,
                            Some(cfa),
                            Some(read_word),
                        ) {
                            caller.set_at(col, v, SLOT_NONE);
                        }
                    }
                    _ => {}
                }
            }
            caller.set_at(abi.sp, cfa, SLOT_NONE);
            caller.set_at(abi.pc, ret_addr, SLOT_NONE);
            regs = caller;
        }

        Ok(out)
    }

    /// Evaluates the writable/readable storage [`Place`] of parameter `param` in frame `m`.
    ///
    /// Uses DWARF 5 `.debug_loclists` / `DW_AT_location` whenever present.
    /// When a non-inlined concrete subprogram emits `DW_TAG_formal_parameter`
    /// without a location list (empty `locs`), falls back to the target ABI
    /// calling-convention argument register at function entry (`depth == 0`).
    pub fn param_place(
        &self,
        param: &ParamInfo,
        param_idx: usize,
        is_float: bool,
        m: &MachineState<'_>,
    ) -> Result<Place, LocError> {
        self.param_place_in(param, param_idx, is_float, false, m)
    }

    /// Evaluates the storage [`Place`] of parameter `param` in frame `m`,
    /// suppressing the concrete-function ABI entry fallback for inlined calls.
    pub fn param_place_in(
        &self,
        param: &ParamInfo,
        param_idx: usize,
        is_float: bool,
        is_inlined: bool,
        m: &MachineState<'_>,
    ) -> Result<Place, LocError> {
        let pc = m.frame.lookup_pc(m.bias);
        for loc in &param.locs {
            if pc >= loc.lo && pc < loc.hi {
                return eval_location_expr(&loc.expr, m);
            }
        }
        if !is_inlined
            && param.locs.is_empty()
            && m.frame.depth == 0
            && let Some(fi) = m.frame.func_idx
        {
            let func = &self.funcs[fi];
            if let Some(place) = abi_entry_param_place(self.arch, func.low, pc, param_idx, is_float, m) {
                return Ok(place);
            }
        }
        Err(LocError::OptimizedOut)
    }

    /// Reads the 64-bit value of parameter `param` in frame `m`.
    pub fn param_value(
        &self,
        param: &ParamInfo,
        param_idx: usize,
        is_float: bool,
        m: &MachineState<'_>,
    ) -> Result<u64, LocError> {
        self.param_value_in(param, param_idx, is_float, false, m)
    }

    /// Reads the 64-bit value of parameter `param` in frame `m`, suppressing the
    /// concrete-function ABI entry fallback for inlined calls.
    pub fn param_value_in(
        &self,
        param: &ParamInfo,
        param_idx: usize,
        is_float: bool,
        is_inlined: bool,
        m: &MachineState<'_>,
    ) -> Result<u64, LocError> {
        let place = self.param_place_in(param, param_idx, is_float, is_inlined, m)?;
        match place {
            Place::Reg(col) => m.frame.regs.get(col).ok_or(LocError::Unavailable),
            Place::Vector(col) => {
                if m.frame.depth > 0 {
                    return Err(LocError::Unavailable);
                }
                let k = (col - m.abi.vector_lo) as usize;
                (m.read_vector)(k).map_err(LocError::Other)
            }
            Place::Memory(addr) => (m.read_word)(addr).map_err(LocError::Other),
            Place::Computed(val) => Ok(val),
        }
    }
}

/// System V x86-64 / AAPCS64 ABI argument location fallback when `.debug_loclists`
/// is empty for a concrete formal parameter at function entry (`pc == func_low`).
fn abi_entry_param_place(
    arch: Architecture,
    func_low: u64,
    pc: u64,
    param_idx: usize,
    is_float: bool,
    m: &MachineState<'_>,
) -> Option<Place> {
    if pc != func_low {
        return None;
    }
    match arch {
        Architecture::X86_64 => {
            if is_float {
                if param_idx < 8 {
                    return Some(Place::Vector(X86_64_ABI.vector_lo + param_idx as u64));
                }
            } else {
                // System V AMD64 DWARF register numbers for rdi, rsi, rdx, rcx, r8, r9:
                const INT_REGS: [u64; 6] = [5, 4, 1, 2, 8, 9];
                if param_idx < INT_REGS.len() {
                    return Some(Place::Reg(INT_REGS[param_idx]));
                }
                if let Some(sp) = m.frame.regs.get(X86_64_ABI.sp) {
                    let stack_idx = (param_idx - INT_REGS.len()) as u64;
                    return Some(Place::Memory(sp.wrapping_add(8 + stack_idx * 8)));
                }
            }
            None
        }
        Architecture::Aarch64 => {
            if is_float {
                if param_idx < 8 {
                    return Some(Place::Vector(AARCH64_ABI.vector_lo + param_idx as u64));
                }
            } else if param_idx < 8 {
                return Some(Place::Reg(param_idx as u64));
            } else if let Some(sp) = m.frame.regs.get(AARCH64_ABI.sp) {
                let stack_idx = (param_idx - 8) as u64;
                return Some(Place::Memory(sp.wrapping_add(stack_idx * 8)));
            }
            None
        }
        _ => None,
    }
}

fn eval_cfa(
    eh: &EhFrame<EndianSlice<'_, LittleEndian>>,
    encoding: gimli::Encoding,
    cfa: &CfaRule<usize>,
    regs: &RegSet,
    bias: u64,
    read_word: Option<&dyn Fn(u64) -> Result<u64, String>>,
) -> Result<u64, String> {
    match *cfa {
        CfaRule::RegisterAndOffset { register, offset } => {
            let col = u64::from(register.0);
            let base = regs
                .get(col)
                .ok_or_else(|| format!("CFA uses unknown register {col}"))?;
            Ok((base as i64).wrapping_add(offset) as u64)
        }
        CfaRule::Expression(expr) => {
            eval_unwind_expr(eh, encoding, expr, regs, bias, None, read_word)
        }
    }
}

fn eval_unwind_expr(
    eh: &EhFrame<EndianSlice<'_, LittleEndian>>,
    encoding: gimli::Encoding,
    unwind_expr: gimli::UnwindExpression<usize>,
    regs: &RegSet,
    bias: u64,
    initial_cfa: Option<u64>,
    read_word: Option<&dyn Fn(u64) -> Result<u64, String>>,
) -> Result<u64, String> {
    let expr = unwind_expr
        .get(eh)
        .map_err(|e| format!("CFI expression decode: {e}"))?;
    let mut eval = expr.evaluation(encoding);
    if let Some(cfa) = initial_cfa {
        eval.set_initial_value(cfa);
    }
    let mut result = eval
        .evaluate()
        .map_err(|e| format!("CFI expression eval: {e}"))?;
    loop {
        match result {
            gimli::EvaluationResult::Complete => break,
            gimli::EvaluationResult::RequiresRegister { register, .. } => {
                let col = u64::from(register.0);
                let v = regs
                    .get(col)
                    .ok_or_else(|| format!("CFI expression uses unknown register {col}"))?;
                result = eval
                    .resume_with_register(gimli::Value::Generic(v))
                    .map_err(|e| format!("CFI expression register: {e}"))?;
            }
            gimli::EvaluationResult::RequiresMemory { address, size, .. } => {
                let rw = read_word.ok_or_else(|| {
                    format!("CFI expression requires memory read at {address:#x}")
                })?;
                let mut v = rw(address)?;
                if size < 8 {
                    let mask = (1u64 << (u32::from(size) * 8)) - 1;
                    v &= mask;
                }
                result = eval
                    .resume_with_memory(gimli::Value::Generic(v))
                    .map_err(|e| format!("CFI expression memory: {e}"))?;
            }
            gimli::EvaluationResult::RequiresCallFrameCfa => {
                let cfa = initial_cfa.ok_or_else(|| {
                    "CFI expression requires CFA before CFA is computed".to_owned()
                })?;
                result = eval
                    .resume_with_call_frame_cfa(cfa)
                    .map_err(|e| format!("CFI expression CFA: {e}"))?;
            }
            gimli::EvaluationResult::RequiresRelocatedAddress(addr) => {
                result = eval
                    .resume_with_relocated_address(addr.wrapping_add(bias))
                    .map_err(|e| format!("CFI expression addr: {e}"))?;
            }
            other => {
                return Err(format!("unsupported CFI expression requirement: {other:?}"));
            }
        }
    }
    let pieces = eval.result();
    let Some(piece) = pieces.first() else {
        return Err("CFI expression produced no result".to_owned());
    };
    match piece.location {
        gimli::Location::Address { address } => Ok(address),
        gimli::Location::Value { value } => value
            .to_u64(u64::MAX)
            .map_err(|e| format!("CFI expression value: {e}")),
        gimli::Location::Register { register } => regs
            .get(u64::from(register.0))
            .ok_or_else(|| format!("CFI expression produced unknown register {}", register.0)),
        ref loc => Err(format!("unexpected CFI expression location: {loc:?}")),
    }
}

/// Evaluates a DWARF 5 location expression (`DW_AT_location` / `DW_AT_frame_base`) into a [`Place`].
fn eval_location_expr(expr_bytes: &[u8], m: &MachineState<'_>) -> Result<Place, LocError> {
    if expr_bytes.is_empty() {
        return Err(LocError::OptimizedOut);
    }
    let encoding = gimli::Encoding {
        format: gimli::Format::Dwarf32,
        version: 5,
        address_size: 8,
    };
    let mut ops = gimli::Expression(EndianSlice::new(expr_bytes, LittleEndian)).operations(encoding);
    let mut stack: Vec<u64> = Vec::new();
    let mut is_stack_value = false;

    while let Some(op) = ops
        .next()
        .map_err(|e| LocError::Other(format!("DWARF expr decode: {e}")))?
    {
        match op {
            Operation::Register { register } => {
                let col = u64::from(register.0);
                if col >= m.abi.vector_lo && col <= m.abi.vector_hi {
                    return Ok(Place::Vector(col));
                }
                return Ok(Place::Reg(col));
            }
            Operation::RegisterOffset {
                register,
                offset,
                ..
            } => {
                let col = u64::from(register.0);
                let base = m.frame.regs.get(col).ok_or(LocError::Unavailable)?;
                stack.push((base as i64).wrapping_add(offset) as u64);
            }
            Operation::FrameOffset { offset } => {
                let fb = eval_frame_base(m)?;
                stack.push((fb as i64).wrapping_add(offset) as u64);
            }
            Operation::CallFrameCFA => {
                if m.frame.cfa == 0 {
                    return Err(LocError::Unavailable);
                }
                stack.push(m.frame.cfa);
            }
            Operation::UnsignedConstant { value } => stack.push(value),
            Operation::SignedConstant { value } => stack.push(value as u64),
            Operation::Address { address } => stack.push(address.wrapping_add(m.bias)),
            Operation::PlusConstant { value } => {
                let top = stack
                    .pop()
                    .ok_or_else(|| LocError::Other("DWARF expr stack underflow".to_owned()))?;
                stack.push(top.wrapping_add(value));
            }
            Operation::Plus => {
                let (b, a) = pop2(&mut stack)?;
                stack.push(a.wrapping_add(b));
            }
            Operation::Minus => {
                let (b, a) = pop2(&mut stack)?;
                stack.push(a.wrapping_sub(b));
            }
            Operation::Deref { .. } => {
                let addr = stack
                    .pop()
                    .ok_or_else(|| LocError::Other("DWARF expr stack underflow".to_owned()))?;
                let v = (m.read_word)(addr).map_err(LocError::Other)?;
                stack.push(v);
            }
            Operation::StackValue => {
                is_stack_value = true;
            }
            Operation::Nop => {}
            other => {
                return Err(LocError::Other(format!(
                    "unsupported DWARF location op {other:?}"
                )));
            }
        }
    }

    let val = stack.pop().ok_or(LocError::OptimizedOut)?;
    if is_stack_value {
        Ok(Place::Computed(val))
    } else {
        Ok(Place::Memory(val))
    }
}

fn eval_frame_base(m: &MachineState<'_>) -> Result<u64, LocError> {
    if m.frame_base.is_empty() {
        return if m.frame.cfa != 0 {
            Ok(m.frame.cfa)
        } else {
            Err(LocError::Unavailable)
        };
    }
    match eval_location_expr(m.frame_base, m)? {
        Place::Memory(addr) | Place::Computed(addr) => Ok(addr),
        Place::Reg(col) => m.frame.regs.get(col).ok_or(LocError::Unavailable),
        Place::Vector(_) => Err(LocError::Other(
            "frame_base cannot be a vector register".to_owned(),
        )),
    }
}

fn pop2(stack: &mut Vec<u64>) -> Result<(u64, u64), LocError> {
    let b = stack
        .pop()
        .ok_or_else(|| LocError::Other("DWARF expr stack underflow".to_owned()))?;
    let a = stack
        .pop()
        .ok_or_else(|| LocError::Other("DWARF expr stack underflow".to_owned()))?;
    Ok((b, a))
}

fn attr_string<E: Endianity>(
    dwarf: &Dwarf<EndianSlice<'_, E>>,
    unit: &Unit<EndianSlice<'_, E>>,
    entry: &DebuggingInformationEntry<EndianSlice<'_, E>>,
    attr: gimli::DwAt,
) -> Result<Option<String>, String> {
    let Some(val) = entry.attr_value(attr) else {
        return Ok(None);
    };
    let s = dwarf
        .attr_string(unit, val)
        .map_err(|e| format!("{attr} string: {e}"))?;
    Ok(Some(s.to_string_lossy().into_owned()))
}

fn attr_u64<E: Endianity>(
    entry: &DebuggingInformationEntry<EndianSlice<'_, E>>,
    attr: gimli::DwAt,
) -> Option<u64> {
    entry.attr_value(attr).and_then(|v| v.udata_value())
}

fn attr_unit_ref<E: Endianity>(
    entry: &DebuggingInformationEntry<EndianSlice<'_, E>>,
    attr: gimli::DwAt,
) -> Option<usize> {
    entry.attr_value(attr).and_then(|v| match v {
        AttributeValue::UnitRef(UnitOffset(off)) => Some(off),
        _ => None,
    })
}

fn read_locations<E: Endianity>(
    dwarf: &Dwarf<EndianSlice<'_, E>>,
    unit: &Unit<EndianSlice<'_, E>>,
    entry: &DebuggingInformationEntry<EndianSlice<'_, E>>,
) -> Result<Vec<LocRange>, String> {
    let Some(val) = entry.attr_value(gimli::DW_AT_location) else {
        return Ok(Vec::new());
    };
    if let Some(expr) = val.exprloc_value() {
        return Ok(vec![LocRange {
            lo: 0,
            hi: u64::MAX,
            expr: expr.0.slice().to_vec(),
        }]);
    }
    let loc_offset = match val {
        AttributeValue::LocationListsRef(off) => Some(off),
        AttributeValue::SecOffset(off) => Some(LocationListsOffset(off)),
        AttributeValue::DebugLocListsIndex(idx) => Some(
            dwarf
                .locations_offset(unit, idx)
                .map_err(|e| format!("DW_AT_location index: {e}"))?,
        ),
        _ => None,
    };
    let Some(offset) = loc_offset else {
        return Ok(Vec::new());
    };
    let mut iter = dwarf
        .locations(unit, offset)
        .map_err(|e| format!(".debug_loclists: {e}"))?;
    let mut out = Vec::new();
    while let Some(item) = iter
        .next()
        .map_err(|e| format!(".debug_loclists entry: {e}"))?
    {
        out.push(LocRange {
            lo: item.range.begin,
            hi: item.range.end,
            expr: item.data.0.slice().to_vec(),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_prog_with_eh(eh_frame: Vec<u8>, eh_addr: u64, funcs: Vec<FunctionInfo>) -> ProgramInfo {
        ProgramInfo {
            arch: Architecture::X86_64,
            abi: Some(X86_64_ABI),
            entry: 0x1000,
            primary: "test.hi".to_owned(),
            funcs,
            rows: Vec::new(),
            eh_frame,
            eh_frame_addr: eh_addr,
        }
    }

    #[test]
    fn dwarf_location_expr_reg_fbreg_and_stack_value() {
        let prog = test_prog_with_eh(Vec::new(), 0, Vec::new());
        let mut regs = RegSet::default();
        regs.set(5, 42); // rdi = 42
        regs.set(7, 0x7000); // rsp = 0x7000
        let frame = Frame {
            pc: 0x1010,
            cfa: 0x7020,
            regs,
            func_idx: None,
            depth: 0,
        };
        let read_word = |addr: u64| -> Result<u64, String> {
            match addr {
                0x7018 => Ok(99),
                _ => Err(format!("unmapped {addr:#x}")),
            }
        };
        let read_vec = |k: usize| -> Result<u64, String> { Ok((k as u64 + 1) * 100) };
        let m = MachineState {
            abi: X86_64_ABI,
            frame: &frame,
            bias: 0,
            read_word: &read_word,
            read_vector: &read_vec,
            frame_base: &[gimli::DW_OP_call_frame_cfa.0],
        };

        // DW_OP_reg5 (rdi)
        let p_reg = ParamInfo {
            name: "a".to_owned(),
            locs: vec![LocRange {
                lo: 0x1000,
                hi: 0x1020,
                expr: vec![gimli::DW_OP_reg5.0],
            }],
        };
        assert_eq!(prog.param_place(&p_reg, 0, false, &m), Ok(Place::Reg(5)));
        assert_eq!(prog.param_value(&p_reg, 0, false, &m), Ok(42));

        // DW_OP_fbreg -8 -> CFA - 8 = 0x7018 -> memory value 99
        let p_mem = ParamInfo {
            name: "b".to_owned(),
            locs: vec![LocRange {
                lo: 0x1000,
                hi: 0x1020,
                expr: vec![gimli::DW_OP_fbreg.0, 0x78], // sleb128(-8) = 0x78
            }],
        };
        assert_eq!(
            prog.param_place(&p_mem, 1, false, &m),
            Ok(Place::Memory(0x7018))
        );
        assert_eq!(prog.param_value(&p_mem, 1, false, &m), Ok(99));

        // DW_OP_constu 77, DW_OP_stack_value
        let p_const = ParamInfo {
            name: "c".to_owned(),
            locs: vec![LocRange {
                lo: 0x1000,
                hi: 0x1020,
                expr: vec![gimli::DW_OP_constu.0, 77, gimli::DW_OP_stack_value.0],
            }],
        };
        assert_eq!(
            prog.param_place(&p_const, 2, false, &m),
            Ok(Place::Computed(77))
        );
        assert_eq!(prog.param_value(&p_const, 2, false, &m), Ok(77));

        // DW_OP_reg17 (xmm0)
        let p_vec = ParamInfo {
            name: "f".to_owned(),
            locs: vec![LocRange {
                lo: 0x1000,
                hi: 0x1020,
                expr: vec![gimli::DW_OP_reg17.0],
            }],
        };
        assert_eq!(prog.param_place(&p_vec, 0, true, &m), Ok(Place::Vector(17)));
        assert_eq!(prog.param_value(&p_vec, 0, true, &m), Ok(100));
    }

    #[test]
    fn eh_frame_unwind_recovers_callee_saved_reg_and_slot() {
        // Construct a minimal valid x86-64 .eh_frame at address 0x2000 with:
        // - CIE (code_align=1, data_align=-8, ra=16, pcrel|sdata4, CFA=rsp+8, ra=[cfa-8])
        // - FDE for callee [0x1100..0x1140): at +4, CFA=rsp+24, rbx saved at [cfa-16]
        // - FDE for caller [0x1000..0x1040): outermost (DW_CFA_undefined ra)
        let eh_addr: u64 = 0x2000;
        let mut eh: Vec<u8> = Vec::new();

        // CIE (length = 20 -> 24 bytes total)
        let mut cie = vec![
            0, 0, 0, 0, // length patched below
            0, 0, 0, 0, // CIE_id = 0
            1,          // version = 1
            b'z', b'R', 0, // augmentation
            1,          // code_align = 1
            0x78,       // data_align = -8 (sleb)
            16,         // ra = 16 (rip)
            1, 0x1b,    // aug len = 1, FDE encoding = pcrel | sdata4
            0x0c, 7, 8, // DW_CFA_def_cfa rsp(7), 8
            0x80 | 16, 1, // DW_CFA_offset rip(16), 1 (* -8 = -8)
        ];
        while !cie.len().is_multiple_of(8) {
            cie.push(0);
        }
        let cie_len = (cie.len() - 4) as u32;
        cie[0..4].copy_from_slice(&cie_len.to_le_bytes());
        eh.extend_from_slice(&cie);

        // Helper to append an FDE with pcrel|sdata4 initial_location.
        let mut add_fde = |pc_begin: u64, pc_range: u32, insns: &[u8]| {
            let start = eh.len();
            let mut fde = Vec::new();
            fde.extend_from_slice(&0u32.to_le_bytes()); // length
            fde.extend_from_slice(&((start + 4) as u32).to_le_bytes()); // CIE ptr
            let loc_addr = eh_addr + (start + 8) as u64;
            let rel = (pc_begin as i64 - loc_addr as i64) as i32;
            fde.extend_from_slice(&rel.to_le_bytes());
            fde.extend_from_slice(&pc_range.to_le_bytes());
            fde.push(0); // aug len
            fde.extend_from_slice(insns);
            while !fde.len().is_multiple_of(8) {
                fde.push(0);
            }
            let body_len = (fde.len() - 4) as u32;
            fde[0..4].copy_from_slice(&body_len.to_le_bytes());
            eh.extend_from_slice(&fde);
        };

        // Caller FDE: [0x1000..0x1040), outermost (DW_CFA_undefined 16)
        add_fde(0x1000, 0x40, &[0x07, 16]);
        // Callee FDE: [0x1100..0x1140), at +4: def_cfa_offset 24, offset rbx(3) at -16 (2 * -8)
        add_fde(0x1100, 0x40, &[0x40 | 4, 0x0e, 24, 0x80 | 3, 2]);

        let funcs = vec![
            FunctionInfo {
                name: "main".to_owned(),
                low: 0x1000,
                high: 0x1040,
                decl_line: 1,
                frame_base: Vec::new(),
                params: Vec::new(),
                has_lines: true,
                inlined: Vec::new(),
            },
            FunctionInfo {
                name: "callee".to_owned(),
                low: 0x1100,
                high: 0x1140,
                decl_line: 4,
                frame_base: Vec::new(),
                params: Vec::new(),
                has_lines: true,
                inlined: Vec::new(),
            },
        ];
        let prog = test_prog_with_eh(eh, eh_addr, funcs);

        let mut top = RegSet::default();
        top.set(16, 0x1110); // rip inside callee after prologue
        top.set(7, 0x8000); // rsp -> CFA = 0x8018
        top.set(3, 999); // callee's own rbx

        let read_mem = |addr: u64| -> Result<u64, String> {
            match addr {
                0x8010 => Ok(0x1020), // saved return address into main ([cfa - 8])
                0x8008 => Ok(12345),  // saved caller rbx ([cfa - 16])
                _ => Err(format!("unmapped {addr:#x}")),
            }
        };

        let frames = prog.unwind(top, 0, &read_mem).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].func_idx, Some(1));
        assert_eq!(frames[0].cfa, 0x8018);
        assert_eq!(frames[1].func_idx, Some(0));
        assert_eq!(frames[1].pc, 0x1020);
        // Caller's rbx (col 3) recovered as 12345 AND tracked at memory slot 0x8008!
        assert_eq!(frames[1].regs.get(3), Some(12345));
        assert_eq!(frames[1].regs.slot[3], 0x8008);
    }

    #[test]
    fn eh_frame_cfa_expression_and_reg_expressions() {
        // Test DW_CFA_def_cfa_expression, DW_CFA_expression, and DW_CFA_val_expression!
        let eh_addr: u64 = 0x3000;
        let mut eh: Vec<u8> = Vec::new();

        let mut cie = vec![
            0, 0, 0, 0,
            0, 0, 0, 0,
            1,
            b'z', b'R', 0,
            1,
            0x78, // -8
            16,
            1, 0x1b,
            0x0c, 7, 8,
            0x80 | 16, 1,
        ];
        while !cie.len().is_multiple_of(8) {
            cie.push(0);
        }
        let cie_len = (cie.len() - 4) as u32;
        cie[0..4].copy_from_slice(&cie_len.to_le_bytes());
        eh.extend_from_slice(&cie);

        let mut add_fde = |pc_begin: u64, pc_range: u32, insns: &[u8]| {
            let start = eh.len();
            let mut fde = Vec::new();
            fde.extend_from_slice(&0u32.to_le_bytes());
            fde.extend_from_slice(&((start + 4) as u32).to_le_bytes());
            let loc_addr = eh_addr + (start + 8) as u64;
            let rel = (pc_begin as i64 - loc_addr as i64) as i32;
            fde.extend_from_slice(&rel.to_le_bytes());
            fde.extend_from_slice(&pc_range.to_le_bytes());
            fde.push(0);
            fde.extend_from_slice(insns);
            while !fde.len().is_multiple_of(8) {
                fde.push(0);
            }
            let body_len = (fde.len() - 4) as u32;
            fde[0..4].copy_from_slice(&body_len.to_le_bytes());
            eh.extend_from_slice(&fde);
        };

        // Caller FDE: outermost
        add_fde(0x1000, 0x40, &[0x07, 16]);
        // Callee FDE:
        // - DW_CFA_def_cfa_expression (0x0f): len=3, DW_OP_breg7(0x77) +16, DW_OP_deref(0x06)
        //   -> loads saved CFA pointer from [rsp + 16]!
        // - DW_CFA_expression (0x10) reg=3 (rbx): len=2, DW_OP_plus_uconst(0x23) 0 (Wait: CFA - 16 -> DW_OP_constu 16, DW_OP_minus)
        // - DW_CFA_val_expression (0x16) reg=12 (r12): len=2, DW_OP_plus_uconst(0x23) 7 (val = CFA + 7)
        let insns = [
            gimli::DW_CFA_def_cfa_expression.0,
            3,
            gimli::DW_OP_breg7.0,
            16,
            gimli::DW_OP_deref.0,
            gimli::DW_CFA_expression.0,
            3, // rbx
            3,
            gimli::DW_OP_constu.0,
            16,
            gimli::DW_OP_minus.0,
            gimli::DW_CFA_val_expression.0,
            12, // r12
            2,
            gimli::DW_OP_plus_uconst.0,
            7,
        ];
        add_fde(0x1100, 0x40, &insns);

        let funcs = vec![
            FunctionInfo {
                name: "main".to_owned(),
                low: 0x1000,
                high: 0x1040,
                decl_line: 1,
                frame_base: Vec::new(),
                params: Vec::new(),
                has_lines: true,
                inlined: Vec::new(),
            },
            FunctionInfo {
                name: "expr_callee".to_owned(),
                low: 0x1100,
                high: 0x1140,
                decl_line: 4,
                frame_base: Vec::new(),
                params: Vec::new(),
                has_lines: true,
                inlined: Vec::new(),
            },
        ];
        let prog = test_prog_with_eh(eh, eh_addr, funcs);

        let mut top = RegSet::default();
        top.set(16, 0x1110);
        top.set(7, 0x8000);

        let read_mem = |addr: u64| -> Result<u64, String> {
            match addr {
                0x8010 => Ok(0x9000), // [rsp + 16] -> CFA = 0x9000
                0x8ff8 => Ok(0x1020), // [CFA - 8] -> saved RA
                0x8ff0 => Ok(0xCAFE), // [CFA - 16] -> saved rbx
                _ => Err(format!("unmapped {addr:#x}")),
            }
        };

        assert_eq!(prog.cfa_at_with_mem(0x1110, 0, &top, &read_mem), Ok(0x9000));
        let frames = prog.unwind(top, 0, &read_mem).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].cfa, 0x9000);
        assert_eq!(frames[1].pc, 0x1020);
        assert_eq!(frames[1].regs.get(3), Some(0xCAFE));
        assert_eq!(frames[1].regs.slot[3], 0x8ff0);
        assert_eq!(frames[1].regs.get(12), Some(0x9007));
        assert_eq!(frames[1].regs.slot[12], SLOT_NONE);
    }
}
