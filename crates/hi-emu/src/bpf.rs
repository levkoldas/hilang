//! RFC 9669 eBPF ELF loader (`EM_BPF`, `ET_REL`), subprogram linker,
//! relocation engine (`R_BPF_64_32`, `R_BPF_64_64`), BTF-defined & legacy
//! `.maps` loader, all 11 modeled kernel helpers, and eBPF VM.

use hashbrown::HashMap;
use object::elf::{
    self, EM_BPF, ET_REL, SHF_EXECINSTR, SHT_REL, SHT_RELA, STB_GLOBAL, STT_FUNC,
};
use object::read::elf::{ElfFile64, FileHeader as _, SectionHeader as _, Sym as _};
use object::{LittleEndian, Object as _, ObjectSection as _};

use crate::bpf_maps::{
    BPF_NUM_CPU, BpfMap, BpfMapType, ERRNO_EFAULT, ERRNO_EINVAL,
};
use crate::bpf_verify::{
    BPF_ATOMIC_CMPXCHG, BPF_ATOMIC_FETCH, BPF_ATOMIC_XCHG, BPF_CLASS_MASK, BPF_CLS_ALU,
    BPF_CLS_ALU64, BPF_CLS_JMP, BPF_CLS_JMP32, BPF_CLS_LD, BPF_CLS_LDX, BPF_CLS_ST, BPF_CLS_STX,
    BPF_JMP_CALL, BPF_JMP_EXIT, BPF_JMP_JA, BPF_JMP_JEQ, BPF_JMP_JGE, BPF_JMP_JGT, BPF_JMP_JLE,
    BPF_JMP_JLT, BPF_JMP_JNE, BPF_MAX_FRAMES, BPF_MAX_STEPS, BPF_MODE_ATOMIC, BPF_MODE_IMM,
    BPF_MODE_MEMSX, BPF_OP_ADD, BPF_OP_AND, BPF_OP_END, BPF_OP_MOV, BPF_OP_NEG, BPF_OP_OR,
    BPF_OP_SUB, BPF_OP_XOR,
    BPF_PSEUDO_CALL_SRC, BPF_PSEUDO_MAP_FD, BPF_SIZE_DW, BPF_SRC_X, BPF_STACK_BYTES, BpfBounds,
    BpfContext, BpfEnv, BpfInsn, BpfMapMeta, MAX_PACKET_OFF, RegType, bpf_access_size,
    bpf_gpl_compatible, bpf_subprog_starts, decode_bpf, eval_alu32, eval_alu64, eval_byte_swap,
    eval_cond, lookup_helper, verify_bpf_insns,
};
use crate::btf::{Btf, BtfExt, BtfKind};
use crate::error::EmuError;

/// eBPF ELF relocation types (`SHT_REL`).
pub const R_BPF_64_64: u32 = 1;
pub const R_BPF_64_32: u32 = 10;

/// One relocated function inside a loaded [`BpfObject`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpfFunc {
    pub name: String,
    pub start: usize,
    pub section: String,
    pub offset: u32,
}

/// One relocated `.BTF.ext` source line record inside a loaded [`BpfObject`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpfLine {
    pub insn: usize,
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub raw: [u32; 3],
}

/// Loaded, relocated, and verified eBPF ELF object with persistent maps.
#[derive(Debug, Clone)]
pub struct BpfObject {
    pub section: String,
    pub context: BpfContext,
    pub license: String,
    pub maps: Vec<BpfMap>,
    pub btf: Option<Btf>,
    pub funcs: Vec<BpfFunc>,
    pub lines: Vec<BpfLine>,
    pub insns: Vec<BpfInsn>,
    pub func_types: Vec<u32>,
    rng: u64,
}

/// Input context for one execution of a [`BpfObject`].
#[derive(Debug, Clone, Default)]
pub struct BpfRun {
    pub packet: Vec<u8>,
    pub ingress_ifindex: u32,
    pub rx_queue_index: u32,
    pub skb: [u32; 18],
    pub regs: [u64; 21],
    pub record: Vec<u8>,
    pub cpu: u32,
    pub pid_tgid: u64,
    pub time: u64,
    pub args: Vec<u64>,
}

/// Output of one eBPF program execution.
#[derive(Debug, Clone)]
pub struct BpfResult {
    pub return_val: u64,
    pub packet: Vec<u8>,
    pub trace: Vec<String>,
    pub redirect: i64,
    pub steps: usize,
}

#[derive(Clone)]
struct ElfSymInfo {
    name: String,
    shndx: usize,
    value: u64,
    size: u64,
    st_type: elf::SymbolType,
    st_bind: elf::SymbolBind,
}

#[derive(Clone)]
struct BpfReloc {
    off: u64,
    r_type: u32,
    sym: ElfSymInfo,
}

impl BpfObject {
    /// Constructs a `BpfObject` directly from instructions, maps, context, and license
    /// (useful for unit tests and in-memory assembly) without verifying yet.
    #[must_use]
    pub fn from_parts(
        context: BpfContext,
        license: impl Into<String>,
        insns: Vec<BpfInsn>,
        maps: Vec<BpfMap>,
    ) -> Self {
        Self {
            section: String::new(),
            context,
            license: license.into(),
            maps,
            btf: None,
            funcs: vec![BpfFunc {
                name: "main".to_owned(),
                start: 0,
                section: ".text".to_owned(),
                offset: 0,
            }],
            lines: Vec::new(),
            insns,
            func_types: Vec::new(),
            rng: 0x9e37_79b9_7f4a_7c15,
        }
    }

    /// Returns the static verification environment for this object.
    #[must_use]
    pub fn env(&self) -> BpfEnv {
        BpfEnv {
            maps: self
                .maps
                .iter()
                .map(|m| BpfMapMeta {
                    map_type: m.map_type,
                    key_size: m.key_size,
                    value_size: m.value_size,
                    max_entries: m.max_entries,
                })
                .collect(),
            ctx: self.context,
            gpl: bpf_gpl_compatible(&self.license),
        }
    }

    /// Runs the static structural + path-sensitive verifier on this object.
    pub fn verify(&self) -> Result<(), EmuError> {
        verify_bpf_insns(&self.insns, &self.env())
    }

    /// Looks up a map by name.
    #[must_use]
    pub fn map(&self, name: &str) -> Option<&BpfMap> {
        self.maps.iter().find(|m| m.name == name)
    }

    /// Looks up a mutable map by name.
    pub fn map_mut(&mut self, name: &str) -> Option<&mut BpfMap> {
        self.maps.iter_mut().find(|m| m.name == name)
    }

    /// Loads, relocates, validates BTF/maps/license, and verifies an `EM_BPF`
    /// `ET_REL` little-endian ELF64 object.
    pub fn load(data: &[u8]) -> Result<Self, EmuError> {
        let elf = ElfFile64::<LittleEndian>::parse(data)
            .map_err(|e| EmuError::bpf_load(format!("parse: {e}")))?;
        let hdr = elf.elf_header();
        if hdr.e_machine(LittleEndian) != EM_BPF || hdr.e_type(LittleEndian) != ET_REL {
            return Err(EmuError::bpf_load(
                "not a little-endian 64-bit EM_BPF relocatable object",
            ));
        }

        let sec_table = elf.elf_section_table();
        let num_secs = sec_table.len();
        let mut sec_names = Vec::with_capacity(num_secs);
        sec_names.push(String::new()); // index 0 is SHN_UNDEF (null section)
        for idx in 1..num_secs {
            let sh = sec_table
                .section(object::SectionIndex(idx))
                .map_err(|e| EmuError::bpf_load(format!("section {idx}: {e}")))?;
            let name_bytes = sec_table
                .section_name(LittleEndian, sh)
                .map_err(|e| EmuError::bpf_load(format!("section name {idx}: {e}")))?;
            let name = String::from_utf8_lossy(name_bytes).into_owned();
            sec_names.push(name);
        }

        // Read all ELF symbols (1-indexed in relocation tables, index 0 is STN_UNDEF).
        let symtab = sec_table
            .symbols(LittleEndian, data, elf::SHT_SYMTAB)
            .map_err(|e| EmuError::bpf_load(format!("symbols: {e}")))?;
        let mut syms = Vec::with_capacity(symtab.len());
        syms.push(ElfSymInfo {
            name: String::new(),
            shndx: 0,
            value: 0,
            size: 0,
            st_type: elf::STT_NOTYPE,
            st_bind: elf::STB_LOCAL,
        });
        for i in 1..symtab.len() {
            let s = symtab
                .symbol(object::SymbolIndex(i))
                .map_err(|e| EmuError::bpf_load(format!("symbol {i}: {e}")))?;
            let name_bytes = symtab
                .symbol_name(LittleEndian, s)
                .map_err(|e| EmuError::bpf_load(format!("symbol name {i}: {e}")))?;
            let shndx = symtab
                .symbol_section(LittleEndian, s, object::SymbolIndex(i))
                .ok()
                .flatten()
                .map(|idx| idx.0)
                .unwrap_or(0);
            syms.push(ElfSymInfo {
                name: String::from_utf8_lossy(name_bytes).into_owned(),
                shndx,
                value: s.st_value(LittleEndian),
                size: s.st_size(LittleEndian),
                st_type: s.st_type(),
                st_bind: s.st_bind(),
            });
        }

        // Locate the entry program section holding a global STT_FUNC.
        let mut prog_sec_idx: Option<usize> = None;
        let mut prog_name = String::new();
        let mut prog_size = 0u64;
        for s in &syms {
            if s.st_type != STT_FUNC || s.st_bind != STB_GLOBAL || s.shndx == 0 || s.shndx >= num_secs
            {
                continue;
            }
            let sh = sec_table.section(object::SectionIndex(s.shndx)).unwrap();
            if (sh.sh_flags(LittleEndian).0 & SHF_EXECINSTR.0) == 0 {
                continue;
            }
            if let Some(prev) = prog_sec_idx
                && prev != s.shndx
            {
                return Err(EmuError::bpf_load(format!(
                    "programs in both {} and {}; the model loads one",
                    sec_names[prev], sec_names[s.shndx]
                )));
            }
            if s.value != 0 {
                return Err(EmuError::bpf_load(format!(
                    "program {} does not start its section {}",
                    s.name, sec_names[s.shndx]
                )));
            }
            prog_sec_idx = Some(s.shndx);
            prog_name = s.name.clone();
            prog_size = s.size;
        }
        let prog_idx = prog_sec_idx
            .ok_or_else(|| EmuError::bpf_load("no global function: no program"))?;

        let mut obj = Self {
            section: String::new(),
            context: BpfContext::None,
            license: String::new(),
            maps: Vec::new(),
            btf: None,
            funcs: Vec::new(),
            lines: Vec::new(),
            insns: Vec::new(),
            func_types: Vec::new(),
            rng: 0x9e37_79b9_7f4a_7c15,
        };

        if sec_names[prog_idx] != ".text" {
            obj.section = sec_names[prog_idx].clone();
            obj.context = BpfContext::from_section(&obj.section);
            if obj.context == BpfContext::None {
                return Err(EmuError::bpf_load(format!(
                    "section {:?} names no program type the model knows",
                    obj.section
                )));
            }
        }

        // Parse `license` section.
        if let Some(lic_sec) = elf.section_by_name("license") {
            let b = lic_sec
                .data()
                .map_err(|e| EmuError::bpf_load(format!("license data: {e}")))?;
            let Some(end) = b.iter().position(|&c| c == 0) else {
                return Err(EmuError::bpf_load("the license is not NUL-terminated"));
            };
            obj.license = String::from_utf8_lossy(&b[..end]).into_owned();
        }

        // Parse `.BTF` and `.BTF.ext`.
        let mut ext: Option<BtfExt> = None;
        if let Some(btf_sec) = elf.section_by_name(".BTF") {
            let b = btf_sec
                .data()
                .map_err(|e| EmuError::bpf_load(format!(".BTF data: {e}")))?;
            let parsed = Btf::parse(b)?;
            if let Some(ext_sec) = elf.section_by_name(".BTF.ext") {
                let eb = ext_sec
                    .data()
                    .map_err(|e| EmuError::bpf_load(format!(".BTF.ext data: {e}")))?;
                ext = Some(BtfExt::parse(eb, &parsed)?);
            }
            obj.btf = Some(parsed);
        }

        // Parse `.maps` (BTF-defined or legacy) and legacy `"maps"`.
        let map_at = obj.create_maps(&elf, &sec_names, &syms)?;

        // Collect all SHT_REL relocations (rejecting SHT_RELA per libbpf rules).
        let relocs = read_bpf_relocations(data, sec_table, &sec_names, &syms)?;

        // Link entry + reachable `.text` subprograms and apply relocations.
        obj.link(
            &elf,
            prog_idx,
            &prog_name,
            prog_size,
            &sec_names,
            &syms,
            &relocs,
            &map_at,
        )?;

        if let Some(ext) = ext.as_ref() {
            obj.check_ext(ext)?;
        }

        obj.verify()?;
        Ok(obj)
    }

    fn create_maps(
        &mut self,
        elf: &ElfFile64<'_, LittleEndian>,
        sec_names: &[String],
        syms: &[ElfSymInfo],
    ) -> Result<HashMap<(usize, u64), usize>, EmuError> {
        let mut at = HashMap::new();

        // 1. BTF-defined `.maps` (or legacy fallback if `.maps` contains non-zero bpf_map_def).
        if let Some(maps_sec) = elf.section_by_name(".maps") {
            let maps_idx = maps_sec.index().0;
            let maps_data = maps_sec
                .data()
                .map_err(|e| EmuError::bpf_load(format!(".maps data: {e}")))?;
            let btf_datasec = self.btf.as_ref().and_then(|b| {
                b.types
                    .iter()
                    .find(|t| t.kind == BtfKind::Datasec && t.name == ".maps")
                    .cloned()
            });

            if let Some(sec) = btf_datasec {
                if u64::from(sec.size_or_type) != maps_sec.size() {
                    return Err(EmuError::bpf_load(format!(
                        "DATASEC .maps is {} bytes, the section {}",
                        sec.size_or_type,
                        maps_sec.size()
                    )));
                }
                for v in &sec.members {
                    let btf = self.btf.as_ref().unwrap();
                    let vt = &btf.types[v.type_id as usize];
                    let map = parse_btf_map_def(btf, &vt.name, btf.resolve(vt.size_or_type))?;
                    let mut found = false;
                    for s in syms {
                        if s.name == vt.name && s.shndx == maps_idx {
                            if s.value != u64::from(v.offset) {
                                return Err(EmuError::bpf_load(format!(
                                    "map {} at {}, its BTF variable at {}",
                                    s.name, s.value, v.offset
                                )));
                            }
                            found = true;
                        }
                    }
                    if !found {
                        return Err(EmuError::bpf_load(format!(
                            "map {} has no symbol in .maps",
                            vt.name
                        )));
                    }
                    at.insert((maps_idx, u64::from(v.offset)), self.maps.len());
                    self.maps.push(map);
                }
            } else if maps_data.iter().any(|&b| b != 0) && maps_data.len().is_multiple_of(20) {
                parse_legacy_maps_section(maps_idx, maps_data, syms, &mut self.maps, &mut at)?;
            } else if self.btf.is_none() {
                return Err(EmuError::bpf_load(
                    ".maps without BTF: the maps have no definition",
                ));
            } else {
                return Err(EmuError::bpf_load("BTF has no DATASEC .maps"));
            }
        }

        // 2. Legacy `"maps"` section (`struct bpf_map_def`, 20 bytes each).
        if let Some(legacy_sec) = elf.section_by_name("maps") {
            let legacy_idx = legacy_sec.index().0;
            let data = legacy_sec
                .data()
                .map_err(|e| EmuError::bpf_load(format!("maps data: {e}")))?;
            parse_legacy_maps_section(legacy_idx, data, syms, &mut self.maps, &mut at)?;
        }

        let _ = sec_names;
        Ok(at)
    }

    #[allow(clippy::too_many_arguments)]
    fn link(
        &mut self,
        elf: &ElfFile64<'_, LittleEndian>,
        prog_idx: usize,
        prog_name: &str,
        prog_size: u64,
        sec_names: &[String],
        syms: &[ElfSymInfo],
        relocs: &HashMap<usize, Vec<BpfReloc>>,
        map_at: &HashMap<(usize, u64), usize>,
    ) -> Result<(), EmuError> {
        let text_sec = elf.section_by_name(".text");
        let text_idx = text_sec.as_ref().map(|s| s.index().0);

        struct TextFunc {
            name: String,
            start: u64,
            end: u64,
        }

        let mut text_funcs = Vec::new();
        let mut text_code = Vec::new();
        if let Some(ts) = text_sec.as_ref() {
            let tidx = ts.index().0;
            for s in syms {
                if s.st_type == STT_FUNC && s.shndx == tidx {
                    text_funcs.push(TextFunc {
                        name: s.name.clone(),
                        start: s.value,
                        end: s.value + s.size,
                    });
                }
            }
            text_funcs.sort_by_key(|f| f.start);
            let tb = ts
                .data()
                .map_err(|e| EmuError::bpf_load(format!(".text data: {e}")))?;
            if !tb.is_empty() {
                text_code = decode_bpf(tb)?;
            }
        }

        let mut placed: HashMap<u64, usize> = HashMap::new();
        let main_insns = if text_idx == Some(prog_idx) {
            if prog_size == 0
                || !prog_size.is_multiple_of(8)
                || prog_size > (8 * text_code.len()) as u64
            {
                return Err(EmuError::bpf_load(format!(
                    "function {prog_name} has a bad extent"
                )));
            }
            placed.insert(0, 0);
            text_code[..(prog_size as usize) / 8].to_vec()
        } else {
            let psec = elf
                .section_by_index(object::SectionIndex(prog_idx))
                .map_err(|e| EmuError::bpf_load(format!("prog section: {e}")))?;
            let pb = psec
                .data()
                .map_err(|e| EmuError::bpf_load(format!("prog data: {e}")))?;
            decode_bpf(pb)?
        };

        self.insns.extend_from_slice(&main_insns);
        self.funcs.push(BpfFunc {
            name: prog_name.to_owned(),
            start: 0,
            section: sec_names[prog_idx].clone(),
            offset: 0,
        });

        struct Segment {
            sec_idx: usize,
            start: u64,
            end: u64,
            base: usize,
        }

        let mut segs = vec![Segment {
            sec_idx: prog_idx,
            start: 0,
            end: (8 * main_insns.len()) as u64,
            base: 0,
        }];

        let mut place_text_func = |start: u64,
                                   insns: &mut Vec<BpfInsn>,
                                   funcs_out: &mut Vec<BpfFunc>,
                                   segs_out: &mut Vec<Segment>|
         -> Result<usize, EmuError> {
            if let Some(&at) = placed.get(&start) {
                return Ok(at);
            }
            let Some(tidx) = text_idx else {
                return Err(EmuError::bpf_load(format!(
                    "call into .text at {start}, but no .text section exists"
                )));
            };
            let Some(tf) = text_funcs.iter().find(|f| f.start == start) else {
                return Err(EmuError::bpf_load(format!(
                    "call into .text at {start}, where no function starts"
                )));
            };
            if tf.end > (8 * text_code.len()) as u64
                || tf.end <= tf.start
                || !tf.start.is_multiple_of(8)
                || !tf.end.is_multiple_of(8)
            {
                return Err(EmuError::bpf_load(format!(
                    "function {} has a bad extent",
                    tf.name
                )));
            }
            let at = insns.len();
            placed.insert(start, at);
            insns.extend_from_slice(&text_code[(tf.start as usize) / 8..(tf.end as usize) / 8]);
            funcs_out.push(BpfFunc {
                name: tf.name.clone(),
                start: at,
                section: ".text".to_owned(),
                offset: tf.start as u32,
            });
            segs_out.push(Segment {
                sec_idx: tidx,
                start: tf.start,
                end: tf.end,
                base: at,
            });
            Ok(at)
        };

        let mut k = 0usize;
        while k < segs.len() {
            let seg_sec = segs[k].sec_idx;
            let seg_start = segs[k].start;
            let seg_end = segs[k].end;
            let seg_base = segs[k].base;
            k += 1;

            let seg_rels = relocs.get(&seg_sec).map(Vec::as_slice).unwrap_or(&[]);
            for r in seg_rels {
                if r.off < seg_start || r.off >= seg_end {
                    continue;
                }
                if !r.off.is_multiple_of(8) {
                    return Err(EmuError::bpf_load(format!(
                        "relocation at {}+{} is not on an instruction",
                        sec_names[seg_sec], r.off
                    )));
                }
                let pc = seg_base + ((r.off - seg_start) / 8) as usize;
                let insn = self.insns[pc];
                match r.r_type {
                    R_BPF_64_32 => {
                        if insn.op != BPF_CLS_JMP | BPF_JMP_CALL || insn.src != BPF_PSEUDO_CALL_SRC
                        {
                            return Err(EmuError::bpf_load(format!(
                                "R_BPF_64_32 at {}+{} on no bpf-to-bpf call",
                                sec_names[seg_sec], r.off
                            )));
                        }
                        if Some(r.sym.shndx) != text_idx {
                            return Err(EmuError::bpf_load(format!(
                                "call relocation against {:?} outside .text",
                                r.sym.name
                            )));
                        }
                        let target =
                            (r.sym.value as i64) / 8 + i64::from(insn.imm) + 1;
                        if target < 0 {
                            return Err(EmuError::bpf_load(format!(
                                "negative call target {target} at {}+{}",
                                sec_names[seg_sec], r.off
                            )));
                        }
                        let at = place_text_func(
                            (8 * target) as u64,
                            &mut self.insns,
                            &mut self.funcs,
                            &mut segs,
                        )?;
                        self.insns[pc].imm = (at as isize - pc as isize - 1) as i32;
                    }
                    R_BPF_64_64 => {
                        if insn.op != BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM {
                            return Err(EmuError::bpf_load(format!(
                                "R_BPF_64_64 at {}+{} on no lddw",
                                sec_names[seg_sec], r.off
                            )));
                        }
                        let Some(&map_idx) = map_at.get(&(r.sym.shndx, r.sym.value)) else {
                            return Err(EmuError::bpf_load(format!(
                                "{:?} is no map",
                                r.sym.name
                            )));
                        };
                        self.insns[pc].src = BPF_PSEUDO_MAP_FD;
                        self.insns[pc].imm = map_idx as i32;
                    }
                    other => {
                        return Err(EmuError::bpf_load(format!(
                            "relocation type {other} at {}+{}",
                            sec_names[seg_sec], r.off
                        )));
                    }
                }
            }

            // PC-relative calls inside `.text` carry no relocation.
            if Some(seg_sec) != text_idx {
                continue;
            }
            let count = ((seg_end - seg_start) / 8) as usize;
            for offset_insns in 0..count {
                let pc = seg_base + offset_insns;
                let insn = self.insns[pc];
                let byte_off = seg_start + (8 * offset_insns) as u64;
                if insn.op != BPF_CLS_JMP | BPF_JMP_CALL
                    || insn.src != BPF_PSEUDO_CALL_SRC
                    || seg_rels.iter().any(|r| r.off == byte_off)
                {
                    continue;
                }
                let orig = (seg_start as i64) / 8 + (offset_insns as i64) + 1 + i64::from(insn.imm);
                if orig < 0 {
                    return Err(EmuError::bpf_load(format!(
                        "negative intra-.text call target {orig}"
                    )));
                }
                let at = place_text_func(
                    (8 * orig) as u64,
                    &mut self.insns,
                    &mut self.funcs,
                    &mut segs,
                )?;
                self.insns[pc].imm = (at as isize - pc as isize - 1) as i32;
            }
        }

        Ok(())
    }

    fn check_ext(&mut self, ext: &BtfExt) -> Result<(), EmuError> {
        let mut func_info = Vec::new();
        let mut func_types = Vec::new();
        let mut lines = Vec::new();

        for (i, f) in self.funcs.iter().enumerate() {
            let end = if i + 1 < self.funcs.len() {
                self.funcs[i + 1].start
            } else {
                self.insns.len()
            };
            let from = f.offset;
            let to = from + (8 * (end - f.start)) as u32;
            if let Some(fis) = ext.func_info.get(&f.section) {
                for fi in fis {
                    if fi.insn_off >= from && fi.insn_off < to {
                        func_info.push(f.start + ((fi.insn_off - from) / 8) as usize);
                        func_types.push(fi.type_id);
                    }
                }
            }
            if let Some(lis) = ext.line_info.get(&f.section) {
                for li in lis {
                    if li.insn_off >= from && li.insn_off < to {
                        lines.push(BpfLine {
                            insn: f.start + ((li.insn_off - from) / 8) as usize,
                            file: li.file.clone(),
                            line: li.line_num,
                            col: li.col,
                            raw: li.raw,
                        });
                    }
                }
            }
        }

        let subprogs = bpf_subprog_starts(&self.insns);
        if !ext.func_info.is_empty() && func_info != subprogs {
            return Err(EmuError::btf(format!(
                "func_info at instructions {func_info:?}; the subprograms start at {subprogs:?}"
            )));
        }
        self.func_types = func_types;

        if !ext.line_info.is_empty() {
            for (i, l) in lines.iter().enumerate() {
                if (i == 0 && l.insn != 0) || (i > 0 && l.insn <= lines[i - 1].insn) {
                    return Err(EmuError::btf(format!(
                        "line_info {i} at instruction {} is out of order",
                        l.insn
                    )));
                }
            }
            for &s in &subprogs {
                if !lines.iter().any(|l| l.insn == s) {
                    return Err(EmuError::btf(format!(
                        "no line_info at subprogram {s}'s start"
                    )));
                }
            }
            self.lines = lines;
        }
        Ok(())
    }

    /// Executes the loaded eBPF program once; map contents persist across calls.
    pub fn run(&mut self, input: BpfRun) -> Result<BpfResult, EmuError> {
        if (input.cpu as usize) >= BPF_NUM_CPU {
            return Err(EmuError::bpf_exec(format!(
                "CPU {} of {BPF_NUM_CPU}",
                input.cpu
            )));
        }
        let mut vm = BpfVm::new(self, input);
        vm.execute()
    }
}

fn read_bpf_relocations(
    data: &[u8],
    sec_table: &object::read::elf::SectionTable<'_, elf::FileHeader64<LittleEndian>>,
    sec_names: &[String],
    syms: &[ElfSymInfo],
) -> Result<HashMap<usize, Vec<BpfReloc>>, EmuError> {
    let mut out: HashMap<usize, Vec<BpfReloc>> = HashMap::new();
    for (idx, sec_name) in sec_names.iter().enumerate().take(sec_table.len()).skip(1) {
        let sh = sec_table
            .section(object::SectionIndex(idx))
            .map_err(|e| EmuError::bpf_load(format!("section {idx}: {e}")))?;
        let sh_type = sh.sh_type(LittleEndian);
        if sh_type == SHT_RELA {
            return Err(EmuError::bpf_load(format!(
                "{sec_name}: libbpf reads only SHT_REL relocations"
            )));
        }
        if sh_type != SHT_REL {
            continue;
        }
        let target_idx = sh.sh_info(LittleEndian) as usize;
        if target_idx >= sec_table.len() {
            return Err(EmuError::bpf_load(format!(
                "{sec_name} applies to no section"
            )));
        }
        let raw = sh
            .data(LittleEndian, data)
            .map_err(|e| EmuError::bpf_load(format!("reloc data {sec_name}: {e}")))?;
        if !raw.len().is_multiple_of(16) {
            return Err(EmuError::bpf_load(format!(
                "{sec_name} is not a whole number of Elf64_Rel"
            )));
        }
        let entry = out.entry(target_idx).or_default();
        for chunk in raw.as_chunks::<16>().0 {
            let off = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let sym_idx = (info >> 32) as usize;
            let r_type = (info & 0xffff_ffff) as u32;
            if sym_idx == 0 || sym_idx >= syms.len() {
                return Err(EmuError::bpf_load(format!(
                    "{sec_name}: relocation against symbol {sym_idx}"
                )));
            }
            entry.push(BpfReloc {
                off,
                r_type,
                sym: syms[sym_idx].clone(),
            });
        }
    }
    Ok(out)
}

fn parse_btf_map_def(btf: &Btf, name: &str, id: u32) -> Result<BpfMap, EmuError> {
    let st = &btf.types[id as usize];
    if st.kind != BtfKind::Struct {
        return Err(EmuError::bpf_load(format!(
            "bpf map {name}: its type is no struct"
        )));
    }
    let array_len = |member_tid: u32| -> Option<u32> {
        let p = &btf.types[btf.resolve(member_tid) as usize];
        if p.kind != BtfKind::Ptr {
            return None;
        }
        let a = &btf.types[btf.resolve(p.size_or_type) as usize];
        (a.kind == BtfKind::Array).then_some(a.nelems)
    };
    let pointee_size = |member_tid: u32| -> Result<u32, EmuError> {
        let p = &btf.types[btf.resolve(member_tid) as usize];
        if p.kind != BtfKind::Ptr {
            return Err(EmuError::bpf_load(format!(
                "bpf map {name}: key and value must be pointers"
            )));
        }
        btf.size(p.size_or_type)
    };

    let mut raw_type = 0u32;
    let mut max_entries = 0u32;
    let mut key_size = 0u32;
    let mut value_size = 0u32;

    for mem in &st.members {
        match mem.name.as_str() {
            "type" => {
                raw_type = array_len(mem.type_id).ok_or_else(|| {
                    EmuError::bpf_load(format!("bpf map {name}: member type is malformed"))
                })?;
            }
            "max_entries" => {
                max_entries = array_len(mem.type_id).ok_or_else(|| {
                    EmuError::bpf_load(format!("bpf map {name}: member max_entries is malformed"))
                })?;
            }
            "key_size" => {
                key_size = array_len(mem.type_id).ok_or_else(|| {
                    EmuError::bpf_load(format!("bpf map {name}: member key_size is malformed"))
                })?;
            }
            "value_size" => {
                value_size = array_len(mem.type_id).ok_or_else(|| {
                    EmuError::bpf_load(format!("bpf map {name}: member value_size is malformed"))
                })?;
            }
            "key" => {
                key_size = pointee_size(mem.type_id)?;
            }
            "value" => {
                value_size = pointee_size(mem.type_id)?;
            }
            "map_flags" => {
                let _ = array_len(mem.type_id).ok_or_else(|| {
                    EmuError::bpf_load(format!("bpf map {name}: member map_flags is malformed"))
                })?;
            }
            other => {
                return Err(EmuError::bpf_load(format!(
                    "bpf map {name}: unknown definition member {other:?}"
                )));
            }
        }
    }

    let map_type = BpfMapType::try_from(raw_type).map_err(|t| {
        EmuError::bpf_load(format!("bpf map {name}: map type {t} is not modeled"))
    })?;
    BpfMap::new(name, map_type, key_size, value_size, max_entries)
}

fn parse_legacy_maps_section(
    sec_idx: usize,
    data: &[u8],
    syms: &[ElfSymInfo],
    maps: &mut Vec<BpfMap>,
    at: &mut HashMap<(usize, u64), usize>,
) -> Result<(), EmuError> {
    if !data.len().is_multiple_of(20) {
        return Err(EmuError::bpf_load(format!(
            "legacy maps section size {} is not a multiple of 20",
            data.len()
        )));
    }
    let mut sec_syms: Vec<&ElfSymInfo> = syms
        .iter()
        .filter(|s| s.shndx == sec_idx && !s.name.is_empty())
        .collect();
    sec_syms.sort_by_key(|s| s.value);

    for (idx, chunk) in data.as_chunks::<20>().0.iter().enumerate() {
        let off = (idx * 20) as u64;
        let raw_type = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let key_size = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let value_size = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        let max_entries = u32::from_le_bytes(chunk[12..16].try_into().unwrap());
        let name = sec_syms
            .iter()
            .find(|s| s.value == off)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| format!("map_{idx}"));
        let map_type = BpfMapType::try_from(raw_type).map_err(|t| {
            EmuError::bpf_load(format!("legacy map {name}: map type {t} is not modeled"))
        })?;
        let map = BpfMap::new(name, map_type, key_size, value_size, max_entries)?;
        at.insert((sec_idx, off), maps.len());
        maps.push(map);
    }
    Ok(())
}

// ============================================================================
// Runtime VM
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct VmVal {
    kind: RegType,
    v: u64,
    ref_id: usize,
    elem: isize,
    cpu: usize,
    null_id: u32,
    bounds: BpfBounds,
}

impl VmVal {
    const fn uninit() -> Self {
        Self {
            kind: RegType::Uninit,
            v: 0,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }

    const fn scalar_const(v: u64) -> Self {
        Self {
            kind: RegType::Scalar,
            v,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(v),
        }
    }

    const fn scalar(v: u64, bounds: BpfBounds) -> Self {
        Self {
            kind: RegType::Scalar,
            v,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds,
        }
    }

    const fn unknown_scalar(v: u64) -> Self {
        Self::scalar(v, BpfBounds::unknown())
    }

    fn width_scalar(v: u64, bits: u32) -> Self {
        Self::scalar(v, BpfBounds::width(bits))
    }

    const fn stack_ptr(frame: usize) -> Self {
        Self {
            kind: RegType::Stack,
            v: 0,
            ref_id: frame,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }

    const fn ctx_ptr() -> Self {
        Self {
            kind: RegType::Ctx,
            v: 0,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }

    const fn pkt_ptr() -> Self {
        Self {
            kind: RegType::Pkt,
            v: 0,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }

    const fn pkt_end() -> Self {
        Self {
            kind: RegType::PktEnd,
            v: 0,
            ref_id: 0,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }

    const fn map_ptr(idx: usize) -> Self {
        Self {
            kind: RegType::Map,
            v: 0,
            ref_id: idx,
            elem: 0,
            cpu: 0,
            null_id: 0,
            bounds: BpfBounds::const_val(0),
        }
    }
}

struct VmFrame {
    ret_pc: usize,
    saved: [VmVal; 4],
    stack: [u8; BPF_STACK_BYTES],
    init: [bool; BPF_STACK_BYTES],
    spill: [VmVal; BPF_STACK_BYTES / 8],
    scalar: [VmVal; BPF_STACK_BYTES / 8],
}

impl VmFrame {
    fn new(ret_pc: usize) -> Self {
        Self {
            ret_pc,
            saved: [VmVal::uninit(); 4],
            stack: [0; BPF_STACK_BYTES],
            init: [false; BPF_STACK_BYTES],
            spill: [VmVal::uninit(); BPF_STACK_BYTES / 8],
            scalar: [VmVal::uninit(); BPF_STACK_BYTES / 8],
        }
    }
}

enum MemTarget {
    Stack { frame: usize, at: usize },
    Packet { at: usize },
    MapValue { map: usize, elem: usize, cpu: usize, at: usize },
}

struct BpfVm<'a> {
    obj: &'a mut BpfObject,
    input: BpfRun,
    regs: [VmVal; 11],
    frames: Vec<VmFrame>,
    ctx: Vec<u8>,
    pkt: Vec<u8>,
    pkt_proven: usize,
    next_null_id: u32,
    clock: u64,
    trace: Vec<String>,
    redirect: i64,
    steps: usize,
}

impl<'a> BpfVm<'a> {
    fn new(obj: &'a mut BpfObject, input: BpfRun) -> Self {
        let pkt = input.packet.clone();
        let clock = input.time;
        let mut regs = [VmVal::uninit(); 11];
        regs[10] = VmVal::stack_ptr(0);
        let mut ctx = Vec::new();
        match obj.context {
            BpfContext::None => {
                for i in 0..5 {
                    let arg = input.args.get(i).copied().unwrap_or(0);
                    regs[1 + i] = VmVal::scalar_const(arg);
                }
            }
            BpfContext::Xdp => {
                ctx.resize(24, 0);
                ctx[12..16].copy_from_slice(&input.ingress_ifindex.to_le_bytes());
                ctx[16..20].copy_from_slice(&input.rx_queue_index.to_le_bytes());
                regs[1] = VmVal::ctx_ptr();
            }
            BpfContext::Socket => {
                ctx.resize(4 * input.skb.len(), 0);
                for (i, &w) in input.skb.iter().enumerate() {
                    ctx[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
                }
                ctx[0..4].copy_from_slice(&(pkt.len() as u32).to_le_bytes());
                regs[1] = VmVal::ctx_ptr();
            }
            BpfContext::Kprobe => {
                ctx.resize(8 * input.regs.len(), 0);
                for (i, &w) in input.regs.iter().enumerate() {
                    ctx[8 * i..8 * i + 8].copy_from_slice(&w.to_le_bytes());
                }
                regs[1] = VmVal::ctx_ptr();
            }
            BpfContext::Tracepoint => {
                ctx = input.record.clone();
                regs[1] = VmVal::ctx_ptr();
            }
        }
        Self {
            obj,
            input,
            regs,
            frames: vec![VmFrame::new(0)],
            ctx,
            pkt,
            pkt_proven: 0,
            next_null_id: 1,
            clock,
            trace: Vec::new(),
            redirect: -1,
            steps: 0,
        }
    }

    fn read_reg(&self, r: u8) -> Result<VmVal, EmuError> {
        let v = self.regs[r as usize];
        if v.kind == RegType::Uninit {
            return Err(EmuError::bpf_exec(format!("R{r} !read_ok")));
        }
        Ok(v)
    }

    fn line_of(&self, pc: usize) -> String {
        let lines = &self.obj.lines;
        if lines.is_empty() {
            return String::new();
        }
        let idx = match lines.binary_search_by_key(&pc, |l| l.insn) {
            Ok(i) => i,
            Err(0) => return String::new(),
            Err(i) => i - 1,
        };
        format!(" ({}:{})", lines[idx].file, lines[idx].line)
    }

    fn execute(&mut self) -> Result<BpfResult, EmuError> {
        let mut pc = 0usize;
        for step_idx in 0..BPF_MAX_STEPS {
            self.steps = step_idx;
            if pc >= self.obj.insns.len() {
                return Err(EmuError::bpf_exec(format!("pc {pc} out of bounds")));
            }
            match self.step(pc) {
                Ok((next, true)) => {
                    let _ = next;
                    return Ok(BpfResult {
                        return_val: self.regs[0].v,
                        packet: std::mem::take(&mut self.pkt),
                        trace: std::mem::take(&mut self.trace),
                        redirect: self.redirect,
                        steps: self.steps + 1,
                    });
                }
                Ok((next, false)) => pc = next,
                Err(e) => {
                    return Err(EmuError::bpf_exec(format!(
                        "pc {pc}{}: {e}",
                        self.line_of(pc)
                    )));
                }
            }
        }
        Err(EmuError::bpf_exec(format!(
            "exceeded {BPF_MAX_STEPS} instruction limit"
        )))
    }

    fn step(&mut self, pc: usize) -> Result<(usize, bool), EmuError> {
        let insn = self.obj.insns[pc];
        let cls = insn.op & BPF_CLASS_MASK;
        match cls {
            BPF_CLS_LD => {
                if insn.src == BPF_PSEUDO_MAP_FD {
                    self.regs[insn.dst as usize] = VmVal::map_ptr(insn.imm as usize);
                } else {
                    let lo = u64::from(insn.imm as u32);
                    let hi = u64::from(self.obj.insns[pc + 1].imm as u32);
                    self.regs[insn.dst as usize] = VmVal::scalar_const(lo | (hi << 32));
                }
                Ok((pc + 2, false))
            }
            BPF_CLS_LDX => {
                let base = self.read_reg(insn.src)?;
                let sign_ext = (insn.op & 0xe0) == BPF_MODE_MEMSX;
                let v = self.load(
                    base,
                    i64::from(insn.off),
                    bpf_access_size(insn.op),
                    sign_ext,
                )?;
                self.regs[insn.dst as usize] = v;
                Ok((pc + 1, false))
            }
            BPF_CLS_ST | BPF_CLS_STX => {
                let base = self.read_reg(insn.dst)?;
                let val = if cls == BPF_CLS_STX {
                    self.read_reg(insn.src)?
                } else {
                    VmVal::scalar_const(i64::from(insn.imm) as u64)
                };
                if (insn.op & 0xe0) == BPF_MODE_ATOMIC {
                    self.exec_atomic(insn, base, val)?;
                } else {
                    self.store(
                        base,
                        i64::from(insn.off),
                        bpf_access_size(insn.op),
                        val,
                        cls == BPF_CLS_STX,
                    )?;
                }
                Ok((pc + 1, false))
            }
            BPF_CLS_ALU | BPF_CLS_ALU64 => {
                self.exec_alu(insn)?;
                Ok((pc + 1, false))
            }
            BPF_CLS_JMP | BPF_CLS_JMP32 => match insn.op & 0xf0 {
                BPF_JMP_EXIT => {
                    let r0 = self.read_reg(0)?;
                    if self.frames.len() == 1 {
                        if r0.kind != RegType::Scalar {
                            return Err(EmuError::bpf_exec(format!(
                                "R0 leaks addr as return value ({})",
                                r0.kind.name()
                            )));
                        }
                        return Ok((0, true));
                    }
                    let top = self.frames.pop().unwrap();
                    for i in 0..4 {
                        self.regs[6 + i] = top.saved[i];
                    }
                    self.regs[1..=5].fill(VmVal::uninit());
                    self.regs[10] = VmVal::stack_ptr(self.frames.len() - 1);
                    Ok((top.ret_pc, false))
                }
                BPF_JMP_CALL => {
                    if insn.src == BPF_PSEUDO_CALL_SRC {
                        if self.frames.len() >= BPF_MAX_FRAMES {
                            return Err(EmuError::bpf_exec(format!(
                                "call stack overflow ({BPF_MAX_FRAMES} frames)"
                            )));
                        }
                        let mut frame = VmFrame::new(pc + 1);
                        for i in 0..4 {
                            frame.saved[i] = self.regs[6 + i];
                            self.regs[6 + i] = VmVal::uninit();
                        }
                        self.regs[0] = VmVal::uninit();
                        self.frames.push(frame);
                        self.regs[10] = VmVal::stack_ptr(self.frames.len() - 1);
                        let target = ((pc as isize) + 1 + (insn.imm as isize)) as usize;
                        return Ok((target, false));
                    }
                    self.exec_helper(insn.imm)?;
                    Ok((pc + 1, false))
                }
                BPF_JMP_JA => {
                    let delta = if cls == BPF_CLS_JMP32 {
                        insn.imm as isize
                    } else {
                        insn.off as isize
                    };
                    let target = ((pc as isize) + 1 + delta) as usize;
                    Ok((target, false))
                }
                _ => {
                    let taken = self.exec_branch(insn)?;
                    if taken {
                        let target = ((pc as isize) + 1 + (insn.off as isize)) as usize;
                        Ok((target, false))
                    } else {
                        Ok((pc + 1, false))
                    }
                }
            },
            _ => Err(EmuError::bpf_exec(format!(
                "unsupported opcode {:#04x}",
                insn.op
            ))),
        }
    }

    fn resolve_mem(
        &mut self,
        p: VmVal,
        off: i64,
        size: usize,
        write: bool,
    ) -> Result<MemTarget, EmuError> {
        let addr = (p.v as i64).wrapping_add(off);
        if p.bounds.smin < -(1 << 29) || p.bounds.smax > (1 << 29) {
            return Err(EmuError::bpf_exec(format!(
                "invalid unbounded variable-offset access to {}",
                p.kind.name()
            )));
        }
        let lo = p.bounds.smin + off;
        let hi = p.bounds.smax + off;
        let sz_i = size as i64;
        let is_const = p.bounds.is_const();

        match p.kind {
            RegType::Stack => {
                let f = &mut self.frames[p.ref_id];
                let at = (addr + BPF_STACK_BYTES as i64) as usize;
                if lo < -(BPF_STACK_BYTES as i64) || hi + sz_i > 0 {
                    if is_const {
                        return Err(EmuError::bpf_exec(format!(
                            "invalid stack access off={addr} size={size}"
                        )));
                    }
                    return Err(EmuError::bpf_exec(format!(
                        "invalid variable-offset stack access off=[{lo}, {hi}] size={size}"
                    )));
                }
                if off % sz_i != 0 || p.bounds.low_zeros() < size.trailing_zeros() {
                    return Err(EmuError::bpf_exec(format!(
                        "misaligned stack access off=[{lo}, {hi}] size={size}"
                    )));
                }
                if !is_const {
                    let from = (lo + BPF_STACK_BYTES as i64) as usize;
                    let to = (hi + sz_i + BPF_STACK_BYTES as i64) as usize;
                    for i in from..to {
                        if !f.init[i] {
                            return Err(EmuError::bpf_exec(format!(
                                "invalid variable-offset stack access off=[{lo}, {hi}] size={size}: byte {} is uninitialized",
                                i as i64 - BPF_STACK_BYTES as i64
                            )));
                        }
                        if f.spill[i / 8].kind != RegType::Uninit {
                            return Err(EmuError::bpf_exec(format!(
                                "spilled {} in range of a variable-offset stack access off=[{lo}, {hi}]",
                                f.spill[i / 8].kind.name()
                            )));
                        }
                    }
                    if write {
                        f.scalar[(from / 8)..=((to - 1) / 8)].fill(VmVal::uninit());
                    }
                } else if !write {
                    for (offset, &initialized) in f.init[at..at + size].iter().enumerate() {
                        if !initialized {
                            return Err(EmuError::bpf_exec(format!(
                                "invalid read from stack off {addr}+{offset} size {size}"
                            )));
                        }
                    }
                }
                Ok(MemTarget::Stack {
                    frame: p.ref_id,
                    at,
                })
            }
            RegType::Pkt => {
                if write && self.obj.context != BpfContext::Xdp {
                    return Err(EmuError::bpf_exec("cannot write into packet"));
                }
                if addr < 0 || addr + sz_i > self.pkt_proven as i64 || addr + sz_i > MAX_PACKET_OFF
                {
                    return Err(EmuError::bpf_exec(format!(
                        "invalid access to packet, off={addr} size={size}, R range={} (not proven by a comparison with data_end)",
                        self.pkt_proven
                    )));
                }
                Ok(MemTarget::Packet { at: addr as usize })
            }
            RegType::MapValue => {
                let m = &self.obj.maps[p.ref_id];
                if lo < 0 || hi + sz_i > i64::from(m.value_size) {
                    return Err(EmuError::bpf_exec(format!(
                        "invalid access to map value, value_size={} off=[{lo}, {hi}] size={size}",
                        m.value_size
                    )));
                }
                Ok(MemTarget::MapValue {
                    map: p.ref_id,
                    elem: p.elem as usize,
                    cpu: p.cpu,
                    at: addr as usize,
                })
            }
            RegType::MapValueOrNull => Err(EmuError::bpf_exec(
                "invalid mem access 'map_value_or_null' (the lookup's result is not compared with null)",
            )),
            other => Err(EmuError::bpf_exec(format!(
                "invalid mem access '{}'",
                other.name()
            ))),
        }
    }

    fn read_target(&self, target: &MemTarget, size: usize) -> u64 {
        let slice = match *target {
            MemTarget::Stack { frame, at } => &self.frames[frame].stack[at..at + size],
            MemTarget::Packet { at } => &self.pkt[at..at + size],
            MemTarget::MapValue { map, elem, cpu, at } => {
                &self.obj.maps[map].value_slice(elem, cpu)[at..at + size]
            }
        };
        bpf_get(slice)
    }

    fn write_target(&mut self, target: &MemTarget, size: usize, v: u64) {
        let slice = match *target {
            MemTarget::Stack { frame, at } => &mut self.frames[frame].stack[at..at + size],
            MemTarget::Packet { at } => &mut self.pkt[at..at + size],
            MemTarget::MapValue { map, elem, cpu, at } => {
                &mut self.obj.maps[map].value_slice_mut(elem, cpu)[at..at + size]
            }
        };
        bpf_put(slice, v);
    }

    fn load(&mut self, p: VmVal, off: i64, size: usize, sign_ext: bool) -> Result<VmVal, EmuError> {
        if p.kind == RegType::Ctx {
            if sign_ext {
                return Err(EmuError::bpf_exec(
                    "sign-extending context access prohibited",
                ));
            }
            return self.ctx_load((p.v as i64).wrapping_add(off), size);
        }
        let target = self.resolve_mem(p, off, size, false)?;
        if let MemTarget::Stack { frame, at } = target
            && p.bounds.is_const()
        {
            let f = &self.frames[frame];
            let sp = f.spill[at / 8];
            if sp.kind != RegType::Uninit {
                if !sign_ext && size == 8 && at.is_multiple_of(8) {
                    return Ok(sp);
                }
                return Err(EmuError::bpf_exec(format!(
                    "invalid size of register fill: {size} bytes of a spilled {}",
                    sp.kind.name()
                )));
            }
            let sc = f.scalar[at / 8];
            if !sign_ext && sc.kind == RegType::Scalar && size == 8 && at.is_multiple_of(8) {
                return Ok(sc);
            }
        }
        let raw = self.read_target(&target, size);
        if sign_ext {
            let val = match size {
                1 => (raw as i8) as i64 as u64,
                2 => (raw as i16) as i64 as u64,
                4 => (raw as i32) as i64 as u64,
                _ => raw,
            };
            return Ok(VmVal::scalar(
                val,
                BpfBounds::signed_width((8 * size) as u32),
            ));
        }
        Ok(VmVal::width_scalar(raw, (8 * size) as u32))
    }

    fn store(
        &mut self,
        p: VmVal,
        off: i64,
        size: usize,
        v: VmVal,
        is_reg: bool,
    ) -> Result<(), EmuError> {
        if p.kind == RegType::Ctx {
            return Err(EmuError::bpf_exec(
                "invalid bpf_context access: the context is read-only",
            ));
        }
        if v.kind.is_pointer() && !p.bounds.is_const() {
            return Err(EmuError::bpf_exec(format!(
                "R{} stored at a variable stack offset",
                v.kind.name()
            )));
        }
        let target = self.resolve_mem(p, off, size, true)?;
        if v.kind.is_pointer() {
            let MemTarget::Stack { at, .. } = target else {
                return Err(EmuError::bpf_exec(format!(
                    "R{} leaks addr into {}",
                    v.kind.name(),
                    p.kind.name()
                )));
            };
            if size != 8 || !at.is_multiple_of(8) {
                return Err(EmuError::bpf_exec(format!(
                    "invalid size of register spill: {size} bytes of a {}",
                    v.kind.name()
                )));
            }
        }
        self.write_target(&target, size, v.v);
        if let MemTarget::Stack { frame, at } = target {
            let f = &mut self.frames[frame];
            for b in &mut f.init[at..at + size] {
                *b = true;
            }
            for s in (at / 8)..=((at + size - 1) / 8) {
                f.spill[s] = VmVal::uninit();
                f.scalar[s] = VmVal::uninit();
            }
            if v.kind.is_pointer() {
                f.spill[at / 8] = v;
            } else if is_reg && p.bounds.is_const() && size == 8 && at.is_multiple_of(8) {
                f.scalar[at / 8] = v;
            }
        }
        Ok(())
    }

    fn exec_atomic(&mut self, insn: BpfInsn, p: VmVal, src: VmVal) -> Result<(), EmuError> {
        if src.kind.is_pointer() {
            return Err(EmuError::bpf_exec("atomic operation on a pointer value"));
        }
        if p.kind != RegType::Stack && p.kind != RegType::MapValue {
            return Err(EmuError::bpf_exec(format!(
                "atomic access to '{}'",
                p.kind.name()
            )));
        }
        let size = bpf_access_size(insn.op);
        let target = self.resolve_mem(p, i64::from(insn.off), size, false)?;
        if let MemTarget::Stack { frame, at } = target {
            let f = &mut self.frames[frame];
            if f.spill[at / 8].kind != RegType::Uninit {
                return Err(EmuError::bpf_exec("atomic operation on a spilled pointer"));
            }
            f.scalar[at / 8] = VmVal::uninit();
        }
        let old = self.read_target(&target, size);
        let mask = if size == 8 { u64::MAX } else { u32::MAX as u64 };
        let base_op = insn.imm & !BPF_ATOMIC_FETCH;
        if base_op == (BPF_ATOMIC_CMPXCHG & !BPF_ATOMIC_FETCH) {
            let r0 = self.read_reg(0)?;
            let next = if old == (r0.v & mask) { src.v } else { old };
            self.regs[0] = VmVal::width_scalar(old, (8 * size) as u32);
            self.write_target(&target, size, next);
            return Ok(());
        }
        let val = match base_op {
            x if x == i32::from(BPF_OP_ADD) => old.wrapping_add(src.v),
            x if x == i32::from(BPF_OP_OR) => old | src.v,
            x if x == i32::from(BPF_OP_AND) => old & src.v,
            x if x == i32::from(BPF_OP_XOR) => old ^ src.v,
            x if x == (BPF_ATOMIC_XCHG & !BPF_ATOMIC_FETCH) => src.v,
            _ => {
                return Err(EmuError::bpf_exec(format!(
                    "unsupported atomic op {:#x}",
                    insn.imm
                )));
            }
        };
        self.write_target(&target, size, val);
        if (insn.imm & BPF_ATOMIC_FETCH) != 0 {
            self.regs[insn.src as usize] = VmVal::width_scalar(old, (8 * size) as u32);
        }
        Ok(())
    }

    fn ctx_load(&self, off: i64, size: usize) -> Result<VmVal, EmuError> {
        let bad = || {
            EmuError::bpf_exec(format!(
                "invalid bpf_context access off={off} size={size}"
            ))
        };
        let sz_i = size as i64;
        if off < 0 || off % sz_i != 0 || off + sz_i > self.ctx.len() as i64 {
            return Err(bad());
        }
        match self.obj.context {
            BpfContext::Xdp => {
                if size != 4 {
                    return Err(bad());
                }
                match off {
                    0 | 8 => return Ok(VmVal::pkt_ptr()),
                    4 => return Ok(VmVal::pkt_end()),
                    _ => {}
                }
            }
            BpfContext::Socket => {
                if size != 4 || off > 68 {
                    return Err(bad());
                }
            }
            BpfContext::Kprobe => {
                if size != 8 {
                    return Err(bad());
                }
            }
            BpfContext::Tracepoint | BpfContext::None => {}
        }
        let u = off as usize;
        Ok(VmVal::width_scalar(
            bpf_get(&self.ctx[u..u + size]),
            (8 * size) as u32,
        ))
    }

    fn exec_alu(&mut self, insn: BpfInsn) -> Result<(), EmuError> {
        let is64 = (insn.op & BPF_CLASS_MASK) == BPF_CLS_ALU64;
        let op = insn.op & 0xf0;
        let src = if (insn.op & BPF_SRC_X) != 0 && op != BPF_OP_END && op != BPF_OP_NEG {
            self.read_reg(insn.src)?
        } else {
            VmVal::scalar_const(i64::from(insn.imm) as u64)
        };
        if op == BPF_OP_MOV {
            if (!is64 || insn.off != 0) && src.kind.is_pointer() {
                return Err(EmuError::bpf_exec(format!(
                    "R{} partial/sign-extending copy of pointer",
                    insn.src
                )));
            }
            self.regs[insn.dst as usize] = if is64 && insn.off == 0 {
                src
            } else {
                let r = if is64 {
                    eval_alu64(BPF_OP_MOV, insn.off, 0, src.v)
                } else {
                    u64::from(eval_alu32(BPF_OP_MOV, insn.off, 0, src.v as u32))
                };
                VmVal::scalar(
                    r,
                    BpfBounds::alu(BPF_OP_MOV, insn.off, is64, src.bounds, src.bounds),
                )
            };
            return Ok(());
        }
        let dst = self.read_reg(insn.dst)?;
        if dst.kind.is_pointer() || src.kind.is_pointer() {
            let v = self.pointer_alu(insn, is64, op, dst, src)?;
            self.regs[insn.dst as usize] = v;
            return Ok(());
        }
        if op == BPF_OP_END {
            let swapped = eval_byte_swap(dst.v, insn.imm, is64 || (insn.op & BPF_SRC_X) != 0);
            self.regs[insn.dst as usize] = if dst.bounds.is_const() {
                VmVal::scalar_const(swapped)
            } else {
                VmVal::width_scalar(swapped, insn.imm as u32)
            };
            return Ok(());
        }
        let r = if is64 {
            eval_alu64(op, insn.off, dst.v, src.v)
        } else {
            u64::from(eval_alu32(op, insn.off, dst.v as u32, src.v as u32))
        };
        let b = BpfBounds::alu(op, insn.off, is64, dst.bounds, src.bounds);
        self.regs[insn.dst as usize] = VmVal::scalar(r, b);
        Ok(())
    }

    fn pointer_alu(
        &self,
        insn: BpfInsn,
        is64: bool,
        op: u8,
        dst: VmVal,
        src: VmVal,
    ) -> Result<VmVal, EmuError> {
        if !is64 {
            return Err(EmuError::bpf_exec(format!(
                "R{} 32-bit pointer arithmetic prohibited",
                insn.dst
            )));
        }
        match op {
            BPF_OP_ADD if dst.kind.is_movable() && !src.kind.is_pointer() => {
                let mut out = dst;
                out.v = out.v.wrapping_add(src.v);
                out.bounds = dst.bounds.offset(src.bounds, false);
                Ok(out)
            }
            BPF_OP_SUB if dst.kind.is_movable() && !src.kind.is_pointer() => {
                let mut out = dst;
                out.v = out.v.wrapping_sub(src.v);
                out.bounds = dst.bounds.offset(src.bounds, true);
                Ok(out)
            }
            BPF_OP_ADD if !dst.kind.is_pointer() && src.kind.is_movable() => {
                let mut out = src;
                out.v = out.v.wrapping_add(dst.v);
                out.bounds = src.bounds.offset(dst.bounds, false);
                Ok(out)
            }
            BPF_OP_SUB
                if dst.kind == src.kind
                    && dst.kind.is_movable()
                    && dst.ref_id == src.ref_id
                    && dst.elem == src.elem =>
            {
                Ok(VmVal::unknown_scalar(dst.v.wrapping_sub(src.v)))
            }
            _ if dst.kind.is_pointer() && !dst.kind.is_movable() => Err(EmuError::bpf_exec(
                format!(
                    "R{} pointer arithmetic on {} prohibited",
                    insn.dst,
                    dst.kind.name()
                ),
            )),
            _ => Err(EmuError::bpf_exec(format!(
                "R{} pointer arithmetic with op {op:#04x} prohibited ({}, {})",
                insn.dst,
                dst.kind.name(),
                src.kind.name()
            ))),
        }
    }

    fn exec_branch(&mut self, insn: BpfInsn) -> Result<bool, EmuError> {
        let is32 = (insn.op & BPF_CLASS_MASK) == BPF_CLS_JMP32;
        let op = insn.op & 0xf0;
        let dst = self.read_reg(insn.dst)?;
        let src = if (insn.op & BPF_SRC_X) != 0 {
            self.read_reg(insn.src)?
        } else {
            VmVal::scalar_const(i64::from(insn.imm) as u64)
        };
        if !dst.kind.is_pointer() && !src.kind.is_pointer() {
            let is_reg = (insn.op & BPF_SRC_X) != 0;
            let lhs = dst.v;
            let rhs = if is32 && !is_reg {
                u64::from(insn.imm as u32)
            } else {
                src.v
            };
            let taken = eval_cond(op, is32, lhs, rhs);
            let src_bounds = if is32 && !is_reg {
                BpfBounds::const_val(rhs)
            } else {
                src.bounds
            };
            if !(is_reg && insn.dst == insn.src) {
                let refined = if is32 {
                    BpfBounds::refine_reg32(dst.bounds, src_bounds, op, taken)
                } else {
                    BpfBounds::refine_reg(dst.bounds, src_bounds, op, taken)
                };
                if let Some((rb_dst, rb_src)) = refined {
                    self.regs[insn.dst as usize] = VmVal::scalar(dst.v, rb_dst);
                    if is_reg {
                        self.regs[insn.src as usize] = VmVal::scalar(src.v, rb_src);
                    }
                }
            }
            return Ok(taken);
        }
        if is32 {
            return Err(EmuError::bpf_exec(format!(
                "R{} 32-bit comparison of a pointer",
                insn.dst
            )));
        }
        if dst.kind == RegType::MapValueOrNull
            && !src.kind.is_pointer()
            && src.v == 0
            && matches!(op, BPF_JMP_JEQ | BPF_JMP_JNE)
        {
            let is_null = dst.elem < 0;
            self.mark_null(dst.null_id, is_null);
            return Ok(is_null == (op == BPF_JMP_JEQ));
        }
        if (dst.kind == RegType::Pkt && src.kind == RegType::PktEnd)
            || (dst.kind == RegType::PktEnd && src.kind == RegType::Pkt)
        {
            let (p, swapped) = if dst.kind == RegType::Pkt {
                (dst, false)
            } else {
                (src, true)
            };
            let at = p.v as i64;
            let end = self.pkt.len() as i64;
            let (lhs, rhs) = if swapped { (end, at) } else { (at, end) };
            let taken = match op {
                BPF_JMP_JGT => lhs > rhs,
                BPF_JMP_JGE => lhs >= rhs,
                BPF_JMP_JLT => lhs < rhs,
                BPF_JMP_JLE => lhs <= rhs,
                _ => {
                    return Err(EmuError::bpf_exec(format!(
                        "packet pointer comparison {op:#04x} proves nothing"
                    )));
                }
            };
            if at >= 0 && at <= end && at <= MAX_PACKET_OFF {
                self.pkt_proven = self.pkt_proven.max(at as usize);
            }
            return Ok(taken);
        }
        if dst.kind == src.kind
            && dst.kind.is_movable()
            && dst.ref_id == src.ref_id
            && dst.elem == src.elem
        {
            return Ok(eval_cond(op, false, dst.v, src.v));
        }
        Err(EmuError::bpf_exec(format!(
            "R{} comparison of {} with {} prohibited",
            insn.dst,
            dst.kind.name(),
            src.kind.name()
        )))
    }

    fn mark_null(&mut self, null_id: u32, is_null: bool) {
        let conv = |v: &mut VmVal| {
            if v.kind != RegType::MapValueOrNull || v.null_id != null_id {
                return;
            }
            if is_null {
                *v = VmVal::scalar_const(0);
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

    fn arg_map_idx(&self, r: u8) -> Result<usize, EmuError> {
        let v = self.read_reg(r)?;
        if v.kind != RegType::Map {
            return Err(EmuError::bpf_exec(format!(
                "R{r} type={} expected=map_ptr",
                v.kind.name()
            )));
        }
        Ok(v.ref_id)
    }

    fn arg_scalar(&self, r: u8) -> Result<u64, EmuError> {
        let v = self.read_reg(r)?;
        if v.kind != RegType::Scalar {
            return Err(EmuError::bpf_exec(format!(
                "R{r} type={} expected=scalar",
                v.kind.name()
            )));
        }
        Ok(v.v)
    }

    fn arg_mem_read(&mut self, r: u8, n: usize) -> Result<Vec<u8>, EmuError> {
        let v = self.read_reg(r)?;
        if v.kind != RegType::Stack && v.kind != RegType::MapValue {
            return Err(EmuError::bpf_exec(format!(
                "R{r} type={} expected=fp, map_value",
                v.kind.name()
            )));
        }
        if n == 0 {
            return Err(EmuError::bpf_exec(format!("R{r}: a zero-size access")));
        }
        let target = self.resolve_mem_unaligned(v, n, false)?;
        let out = match target {
            MemTarget::Stack { frame, at } => {
                let f = &self.frames[frame];
                if f.spill[(at / 8)..=((at + n - 1) / 8)]
                    .iter()
                    .any(|s| s.kind != RegType::Uninit)
                {
                    return Err(EmuError::bpf_exec(format!(
                        "R{r}: a helper reads a spilled pointer"
                    )));
                }
                f.stack[at..at + n].to_vec()
            }
            MemTarget::MapValue { map, elem, cpu, at } => {
                self.obj.maps[map].value_slice(elem, cpu)[at..at + n].to_vec()
            }
            MemTarget::Packet { .. } => unreachable!(),
        };
        Ok(out)
    }

    fn arg_mem_write(&mut self, r: u8, data: &[u8]) -> Result<(), EmuError> {
        let v = self.read_reg(r)?;
        if v.kind != RegType::Stack && v.kind != RegType::MapValue {
            return Err(EmuError::bpf_exec(format!(
                "R{r} type={} expected=fp, map_value",
                v.kind.name()
            )));
        }
        let n = data.len();
        if n == 0 {
            return Err(EmuError::bpf_exec(format!("R{r}: a zero-size access")));
        }
        let target = self.resolve_mem_unaligned(v, n, true)?;
        match target {
            MemTarget::Stack { frame, at } => {
                let f = &mut self.frames[frame];
                f.stack[at..at + n].copy_from_slice(data);
                for b in &mut f.init[at..at + n] {
                    *b = true;
                }
                for s in (at / 8)..=((at + n - 1) / 8) {
                    f.spill[s] = VmVal::uninit();
                    f.scalar[s] = VmVal::uninit();
                }
            }
            MemTarget::MapValue { map, elem, cpu, at } => {
                self.obj.maps[map].value_slice_mut(elem, cpu)[at..at + n].copy_from_slice(data);
            }
            MemTarget::Packet { .. } => unreachable!(),
        }
        Ok(())
    }

    /// Helper memory resolution (helpers allow arbitrary byte sizes without power-of-two alignment).
    fn resolve_mem_unaligned(
        &mut self,
        p: VmVal,
        size: usize,
        write: bool,
    ) -> Result<MemTarget, EmuError> {
        let addr = p.v as i64;
        if p.bounds.smin < -(1 << 29) || p.bounds.smax > (1 << 29) {
            return Err(EmuError::bpf_exec(format!(
                "invalid unbounded variable-offset access to {}",
                p.kind.name()
            )));
        }
        let lo = p.bounds.smin;
        let hi = p.bounds.smax;
        let sz_i = size as i64;
        match p.kind {
            RegType::Stack => {
                let f = &self.frames[p.ref_id];
                let at = (addr + BPF_STACK_BYTES as i64) as usize;
                if lo < -(BPF_STACK_BYTES as i64) || hi + sz_i > 0 {
                    return Err(EmuError::bpf_exec(format!(
                        "invalid stack access off=[{lo}, {hi}] size={size}"
                    )));
                }
                if !write {
                    let from = (lo + BPF_STACK_BYTES as i64) as usize;
                    let to = (hi + sz_i + BPF_STACK_BYTES as i64) as usize;
                    for (offset, &initialized) in f.init[from..to].iter().enumerate() {
                        if !initialized {
                            return Err(EmuError::bpf_exec(format!(
                                "invalid read from stack off {lo}+{offset} size {size}"
                            )));
                        }
                    }
                }
                Ok(MemTarget::Stack {
                    frame: p.ref_id,
                    at,
                })
            }
            RegType::MapValue => {
                let m = &self.obj.maps[p.ref_id];
                if lo < 0 || hi + sz_i > i64::from(m.value_size) {
                    return Err(EmuError::bpf_exec(format!(
                        "invalid access to map value, value_size={} off=[{lo}, {hi}] size={size}",
                        m.value_size
                    )));
                }
                Ok(MemTarget::MapValue {
                    map: p.ref_id,
                    elem: p.elem as usize,
                    cpu: p.cpu,
                    at: addr as usize,
                })
            }
            other => Err(EmuError::bpf_exec(format!(
                "invalid mem access '{}'",
                other.name()
            ))),
        }
    }

    fn exec_helper(&mut self, id: i32) -> Result<(), EmuError> {
        let name = lookup_helper(id).map(|h| h.name).unwrap_or("unknown");
        let r0 = self
            .call_helper(id)
            .map_err(|e| EmuError::bpf_exec(format!("{name}: {e}")))?;
        self.regs[1..=5].fill(VmVal::uninit());
        self.regs[0] = if r0.kind == RegType::Scalar {
            VmVal::unknown_scalar(r0.v)
        } else {
            r0
        };
        Ok(())
    }

    fn call_helper(&mut self, id: i32) -> Result<VmVal, EmuError> {
        let cpu = self.input.cpu as usize;
        match id {
            1..=3 => {
                let map_idx = self.arg_map_idx(1)?;
                let (map_type, key_size, value_size) = {
                    let m = &self.obj.maps[map_idx];
                    (m.map_type, m.key_size as usize, m.value_size as usize)
                };
                if map_type == BpfMapType::Ringbuf {
                    return Err(EmuError::bpf_exec("a ring buffer has no elements"));
                }
                let key = self.arg_mem_read(2, key_size)?;
                match id {
                    1 => {
                        let nid = self.next_null_id;
                        self.next_null_id += 1;
                        let elem = self.obj.maps[map_idx]
                            .find(&key)
                            .map(|e| e as isize)
                            .unwrap_or(-1);
                        Ok(VmVal {
                            kind: RegType::MapValueOrNull,
                            v: 0,
                            ref_id: map_idx,
                            elem,
                            cpu,
                            null_id: nid,
                            bounds: BpfBounds::const_val(0),
                        })
                    }
                    2 => {
                        let value = self.arg_mem_read(3, value_size)?;
                        let flags = self.arg_scalar(4)?;
                        let res = self.obj.maps[map_idx].update_internal(&key, &value, flags, Some(cpu));
                        Ok(VmVal::scalar_const(res as u64))
                    }
                    _ => {
                        let res = self.obj.maps[map_idx].delete_internal(&key);
                        Ok(VmVal::scalar_const(res as u64))
                    }
                }
            }
            5 => {
                let t = self.clock;
                self.clock += 1;
                Ok(VmVal::scalar_const(t))
            }
            6 => {
                let size = self.arg_scalar(2)? as usize;
                let format = self.arg_mem_read(1, size)?;
                let mut args = [0u64; 3];
                for i in 0..3 {
                    if self.regs[3 + i].kind != RegType::Uninit {
                        args[i] = self.arg_scalar((3 + i) as u8)?;
                    }
                }
                match bpf_printk(&format, args) {
                    Ok(line) => {
                        let len = line.len() as u64;
                        self.trace.push(line);
                        Ok(VmVal::scalar_const(len))
                    }
                    Err(_) => Ok(VmVal::scalar_const((-ERRNO_EINVAL) as u64)),
                }
            }
            7 => {
                let mut x = self.obj.rng;
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                self.obj.rng = x;
                Ok(VmVal::scalar_const(
                    x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32,
                ))
            }
            8 => Ok(VmVal::scalar_const(u64::from(self.input.cpu))),
            14 => Ok(VmVal::scalar_const(self.input.pid_tgid)),
            23 => {
                let ifindex = self.arg_scalar(1)?;
                let flags = self.arg_scalar(2)?;
                if flags != 0 {
                    return Ok(VmVal::scalar_const(0)); // XDP_ABORTED
                }
                self.redirect = i64::from(ifindex as u32);
                Ok(VmVal::scalar_const(4)) // XDP_REDIRECT
            }
            26 => {
                let ctx = self.read_reg(1)?;
                if ctx.kind != RegType::Ctx {
                    return Err(EmuError::bpf_exec("R1 is not the context"));
                }
                let off = self.arg_scalar(2)?;
                let n = self.arg_scalar(4)?;
                let n_usize = n as usize;
                let end = off.checked_add(n);
                if off > i32::MAX as u64 || end.is_none_or(|e| e > self.pkt.len() as u64) {
                    let zeros = vec![0u8; n_usize];
                    self.arg_mem_write(3, &zeros)?;
                    return Ok(VmVal::scalar_const((-ERRNO_EFAULT) as u64));
                }
                let slice = self.pkt[off as usize..off as usize + n_usize].to_vec();
                self.arg_mem_write(3, &slice)?;
                Ok(VmVal::scalar_const(0))
            }
            130 => {
                let map_idx = self.arg_map_idx(1)?;
                if self.obj.maps[map_idx].map_type != BpfMapType::Ringbuf {
                    return Err(EmuError::bpf_exec(format!(
                        "map {} is no ring buffer",
                        self.obj.maps[map_idx].name
                    )));
                }
                let n = self.arg_scalar(3)? as usize;
                let data = self.arg_mem_read(2, n)?;
                let _flags = self.arg_scalar(4)?;
                let res = self.obj.maps[map_idx].output(&data);
                Ok(VmVal::scalar_const(res as u64))
            }
            other => Err(EmuError::bpf_exec(format!(
                "helper {other} is not modeled"
            ))),
        }
    }
}

fn bpf_get(b: &[u8]) -> u64 {
    match b.len() {
        1 => u64::from(b[0]),
        2 => u64::from(u16::from_le_bytes([b[0], b[1]])),
        4 => u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        _ => u64::from_le_bytes(b[..8].try_into().unwrap()),
    }
}

fn bpf_put(b: &mut [u8], v: u64) {
    match b.len() {
        1 => b[0] = v as u8,
        2 => b.copy_from_slice(&(v as u16).to_le_bytes()),
        4 => b.copy_from_slice(&(v as u32).to_le_bytes()),
        _ => b.copy_from_slice(&v.to_le_bytes()),
    }
}

fn bpf_printk(format: &[u8], args: [u64; 3]) -> Result<String, &'static str> {
    let end = format
        .iter()
        .position(|&b| b == 0)
        .ok_or("format is not NUL-terminated")?;
    let f = &format[..end];
    let mut out = String::new();
    let mut n = 0usize;
    let mut i = 0usize;
    while i < f.len() {
        if f[i] != b'%' {
            out.push(f[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i < f.len() && f[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut wide = false;
        for _ in 0..2 {
            if i < f.len() && f[i] == b'l' {
                wide = true;
                i += 1;
            }
        }
        if i >= f.len() || n == 3 {
            return Err("bad format");
        }
        let mut a = args[n];
        n += 1;
        if !wide {
            a = u64::from(a as u32);
        }
        match f[i] {
            b'd' | b'i' => {
                if wide {
                    out.push_str(&(a as i64).to_string());
                } else {
                    out.push_str(&(a as i32).to_string());
                }
            }
            b'u' => out.push_str(&a.to_string()),
            b'x' => out.push_str(&format!("{a:x}")),
            b'X' => out.push_str(&format!("{a:X}")),
            b'c' => out.push((a as u8) as char),
            _ => return Err("bad conversion"),
        }
        i += 1;
    }
    Ok(out)
}

/// Loads an `EM_BPF` ELF object and runs it once with `r1..=r5` set to `args`,
/// returning `r0`.
pub fn run_bpf_raw(elf_bytes: &[u8], args: &[u64]) -> Result<u64, EmuError> {
    let mut obj = BpfObject::load(elf_bytes)?;
    let res = obj.run(BpfRun {
        args: args.to_vec(),
        ..BpfRun::default()
    })?;
    Ok(res.return_val)
}

/// Loads an `EM_BPF` ELF object and executes it once, returning [`BpfResult`].
pub fn run_bpf(elf_bytes: &[u8], args: &[u64]) -> Result<BpfResult, EmuError> {
    let mut obj = BpfObject::load(elf_bytes)?;
    obj.run(BpfRun {
        args: args.to_vec(),
        ..BpfRun::default()
    })
}
