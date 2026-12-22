//! Deterministic DWARF 5 debug information writer (`.debug_info`,
//! `.debug_abbrev`, `.debug_line`, `.debug_str`, `.debug_loclists`,
//! `.debug_rnglists`) verified for full compatibility with `gimli::Dwarf`.

use std::collections::HashMap;
use std::path::Path;

use hi_mir::{DebugInfoExt, InlineDebug, LocRange, Object as MirObject, ParamDebug, Value};
use object::elf;

use crate::error::CodegenError;
use crate::link::{LinkObject, LinkReloc, LinkSection};
use crate::reloc::{reloc_abs32, reloc_abs64};
use crate::targets::TargetSpec;
use crate::unwind::{
    CfiOp, FuncCfi, append_sleb, append_uleb, dwarf_reg_num, frame_abi_initial_cfa,
};

/// Source position resolved from a 1-based span index (`DebugUnit::positions[span - 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SourcePosition {
    /// 0-based index into `DebugUnit::files`.
    pub file: usize,
    /// 1-based line number (0 = unknown).
    pub line: u32,
    /// 1-based column number (0 = unknown).
    pub col: u32,
}

/// Source-file metadata attached to a compilation unit for DWARF 5 emission.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugUnit {
    pub producer: String,
    pub comp_dir: String,
    pub files: Vec<String>,
    pub positions: Vec<SourcePosition>,
}

// DWARF 5 tags, attributes, forms, opcodes, and line-program constants sourced from `gimli`.
const DW_TAG_COMPILE_UNIT: u64 = gimli::DW_TAG_compile_unit.0 as u64;
const DW_TAG_SUBPROGRAM: u64 = gimli::DW_TAG_subprogram.0 as u64;
const DW_TAG_FORMAL_PARAMETER: u64 = gimli::DW_TAG_formal_parameter.0 as u64;
const DW_TAG_BASE_TYPE: u64 = gimli::DW_TAG_base_type.0 as u64;
const DW_TAG_INLINED_SUBROUTINE: u64 = gimli::DW_TAG_inlined_subroutine.0 as u64;

const DW_AT_LOCATION: u64 = gimli::DW_AT_location.0 as u64;
const DW_AT_NAME: u64 = gimli::DW_AT_name.0 as u64;
const DW_AT_BYTE_SIZE: u64 = gimli::DW_AT_byte_size.0 as u64;
const DW_AT_STMT_LIST: u64 = gimli::DW_AT_stmt_list.0 as u64;
const DW_AT_LOW_PC: u64 = gimli::DW_AT_low_pc.0 as u64;
const DW_AT_HIGH_PC: u64 = gimli::DW_AT_high_pc.0 as u64;
const DW_AT_LANGUAGE: u64 = gimli::DW_AT_language.0 as u64;
const DW_AT_COMP_DIR: u64 = gimli::DW_AT_comp_dir.0 as u64;
const DW_AT_INLINE: u64 = gimli::DW_AT_inline.0 as u64;
const DW_AT_PRODUCER: u64 = gimli::DW_AT_producer.0 as u64;
const DW_AT_ABSTRACT_ORIGIN: u64 = gimli::DW_AT_abstract_origin.0 as u64;
const DW_AT_DECL_FILE: u64 = gimli::DW_AT_decl_file.0 as u64;
const DW_AT_DECL_LINE: u64 = gimli::DW_AT_decl_line.0 as u64;
const DW_AT_ENCODING: u64 = gimli::DW_AT_encoding.0 as u64;
const DW_AT_FRAME_BASE: u64 = gimli::DW_AT_frame_base.0 as u64;
const DW_AT_TYPE: u64 = gimli::DW_AT_type.0 as u64;
const DW_AT_ENTRY_PC: u64 = gimli::DW_AT_entry_pc.0 as u64;
const DW_AT_RANGES: u64 = gimli::DW_AT_ranges.0 as u64;
const DW_AT_CALL_COLUMN: u64 = gimli::DW_AT_call_column.0 as u64;
const DW_AT_CALL_FILE: u64 = gimli::DW_AT_call_file.0 as u64;
const DW_AT_CALL_LINE: u64 = gimli::DW_AT_call_line.0 as u64;

const DW_INL_INLINED: u8 = gimli::DW_INL_inlined.0;
const DW_FORM_ADDR: u64 = gimli::DW_FORM_addr.0 as u64;
const DW_FORM_DATA2: u64 = gimli::DW_FORM_data2.0 as u64;
const DW_FORM_DATA8: u64 = gimli::DW_FORM_data8.0 as u64;
const DW_FORM_STRING: u64 = gimli::DW_FORM_string.0 as u64;
const DW_FORM_DATA1: u64 = gimli::DW_FORM_data1.0 as u64;
const DW_FORM_STRP: u64 = gimli::DW_FORM_strp.0 as u64;
const DW_FORM_UDATA: u64 = gimli::DW_FORM_udata.0 as u64;
const DW_FORM_REF4: u64 = gimli::DW_FORM_ref4.0 as u64;
const DW_FORM_SEC_OFFSET: u64 = gimli::DW_FORM_sec_offset.0 as u64;
const DW_FORM_EXPRLOC: u64 = gimli::DW_FORM_exprloc.0 as u64;

const DW_LANG_C11: u16 = gimli::DW_LANG_C11.0;
const DW_ATE_SIGNED: u8 = gimli::DW_ATE_signed.0;

const DW_OP_CONSTU: u8 = gimli::DW_OP_constu.0;
const DW_OP_REG0: u8 = gimli::DW_OP_reg0.0;
const DW_OP_REGX: u8 = gimli::DW_OP_regx.0;
const DW_OP_FBREG: u8 = gimli::DW_OP_fbreg.0;
const DW_OP_CALL_FRAME_CFA: u8 = gimli::DW_OP_call_frame_cfa.0;
const DW_OP_STACK_VALUE: u8 = gimli::DW_OP_stack_value.0;

const DW_RLE_END_OF_LIST: u8 = gimli::DW_RLE_end_of_list.0;
const DW_RLE_OFFSET_PAIR: u8 = gimli::DW_RLE_offset_pair.0;
const DW_LLE_END_OF_LIST: u8 = gimli::DW_LLE_end_of_list.0;
const DW_LLE_OFFSET_PAIR: u8 = gimli::DW_LLE_offset_pair.0;

const DW_LNCT_PATH: u64 = gimli::DW_LNCT_path.0 as u64;
const DW_LNCT_DIRECTORY_INDEX: u64 = gimli::DW_LNCT_directory_index.0 as u64;
const DW_LNS_COPY: u8 = gimli::DW_LNS_copy.0;
const DW_LNS_ADVANCE_PC: u8 = gimli::DW_LNS_advance_pc.0;
const DW_LNS_ADVANCE_LINE: u8 = gimli::DW_LNS_advance_line.0;
const DW_LNS_SET_FILE: u8 = gimli::DW_LNS_set_file.0;
const DW_LNS_SET_COLUMN: u8 = gimli::DW_LNS_set_column.0;
const DW_LNE_END_SEQUENCE: u8 = gimli::DW_LNE_end_sequence.0;
const DW_LNE_SET_ADDRESS: u8 = gimli::DW_LNE_set_address.0;

const ABBREV_COMPILE_UNIT: u64 = 1;
const ABBREV_SUBPROGRAM: u64 = 2;
const ABBREV_SUBPROGRAM_LEAF: u64 = 3;
const ABBREV_PARAMETER: u64 = 4;
const ABBREV_BASE_TYPE: u64 = 5;
const ABBREV_ABSTRACT: u64 = 6;
const ABBREV_ABSTRACT_LEAF: u64 = 7;
const ABBREV_ABSTRACT_ARG: u64 = 8;
const ABBREV_INLINED: u64 = 9;
const ABBREV_INLINED_LEAF: u64 = 10;
const ABBREV_INLINED_ARG: u64 = 11;

#[derive(Default)]
struct DwarfWriter {
    data: Vec<u8>,
    relocs: Vec<LinkReloc>,
}

impl DwarfWriter {
    fn u8(&mut self, v: u8) {
        self.data.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.data.extend_from_slice(&v.to_le_bytes());
    }
    fn uleb(&mut self, v: u64) {
        append_uleb(&mut self.data, v);
    }
    fn sleb(&mut self, v: i64) {
        append_sleb(&mut self.data, v);
    }
    fn cstr(&mut self, s: &str) {
        self.data.extend_from_slice(s.as_bytes());
        self.data.push(0);
    }
    fn rel_ref(&mut self, width: usize, r_type: u32, sym: usize, addend: i64) {
        self.relocs.push(LinkReloc {
            offset: self.data.len() as u64,
            r_type,
            symbol: Some(sym),
            addend,
        });
        if width == 8 {
            self.u64(0);
        } else {
            self.u32(0);
        }
    }
}

/// Computes the active CFA offset (`CFA = SP + offset`) for function `func_name`
/// at `.text`-relative PC `pc`, consulting `debug_ext.cfi` and `explicit_cfi`
/// and falling back to the target ABI entry CFA offset.
fn active_cfa_offset(
    machine: u16,
    func_name: &str,
    f_start: usize,
    pc: usize,
    debug_ext: Option<&DebugInfoExt>,
    explicit_cfi: &[FuncCfi],
) -> i64 {
    let initial = frame_abi_initial_cfa(machine);
    if let Some(ext) = debug_ext
        && let Some(fc) = ext.cfi.iter().find(|c| c.name == func_name)
    {
        if !fc.rules.is_empty() {
            let mut rules = fc.rules.clone();
            rules.sort_by_key(|r| r.offset);
            let already_shifted = fc.start > 0
                && rules
                    .iter()
                    .all(|r| r.offset >= fc.start && r.offset <= fc.start.saturating_add(fc.size));
            let mut cur = initial;
            let mut matched = false;
            for r in rules {
                let abs_off = if already_shifted {
                    r.offset
                } else {
                    f_start.saturating_add(r.offset)
                };
                if abs_off <= pc {
                    cur = r.cfa_offset;
                    matched = true;
                } else {
                    break;
                }
            }
            if matched {
                return cur;
            }
        }
        if fc.frame_size > 0 {
            return initial + fc.frame_size as i64;
        }
    }
    if let Some(fc) = explicit_cfi.iter().find(|c| c.name == func_name)
        && !fc.rows.is_empty()
    {
        let mut rows = fc.rows.clone();
        rows.sort_by_key(|r| r.offset);
        let mut cur = initial;
        let mut saved_stack: Vec<i64> = Vec::new();
        for r in rows {
            if r.offset > pc {
                break;
            }
            match r.op {
                CfiOp::DefCfa | CfiOp::DefCfaOffset => cur = r.value,
                CfiOp::Remember => saved_stack.push(cur),
                CfiOp::RestoreState => {
                    if let Some(prev) = saved_stack.pop() {
                        cur = prev;
                    }
                }
                _ => {}
            }
        }
        return cur;
    }
    initial
}

/// Normalizes a range `(start, end)` to `.text`-relative offsets for function
/// `[f_start, f_start + f_size)`.
fn normalize_range(f_start: usize, f_size: usize, lo: usize, hi: usize) -> (usize, usize) {
    if f_start > 0 && lo < f_start && hi <= f_size {
        (f_start + lo, f_start + hi)
    } else {
        (lo, hi)
    }
}

/// Encodes a single DWARF 5 location expression for `loc` at `.text` offset `pc`.
fn encode_loc_expr(machine: u16, loc: Value, cfa_offset: i64) -> Vec<u8> {
    let mut expr = Vec::new();
    match loc {
        Value::Imm(v) => {
            expr.push(DW_OP_CONSTU);
            append_uleb(&mut expr, v);
            expr.push(DW_OP_STACK_VALUE);
        }
        Value::StackSlot(off) => {
            expr.push(DW_OP_FBREG);
            append_sleb(&mut expr, (off as i64) - cfa_offset);
        }
        Value::VReg(color) => {
            let reg = dwarf_reg_num(machine, color);
            if reg < 32 {
                expr.push(DW_OP_REG0 + reg as u8);
            } else {
                expr.push(DW_OP_REGX);
                append_uleb(&mut expr, reg as u64);
            }
        }
        Value::None => {}
    }
    expr
}

/// Resolves concrete inlined parameter ranges for inline site `inline_idx` of
/// `callee` inside `caller_name`.
fn resolve_inlined_params(
    debug_ext: Option<&DebugInfoExt>,
    caller_name: &str,
    inline_idx: usize,
    callee: &str,
    f_start: usize,
    f_size: usize,
    inline_ranges: &[(usize, usize)],
) -> Vec<ParamDebug> {
    let Some(ext) = debug_ext else {
        return Vec::new();
    };
    let site_key = format!("{caller_name}#{inline_idx}");
    if let Some(ps) = ext.param_ranges.get(&site_key) {
        return ps.clone();
    }
    let pair_key = format!("{caller_name}::{callee}");
    if let Some(ps) = ext.param_ranges.get(&pair_key) {
        return ps.clone();
    }
    if let Some(ps) = ext.param_ranges.get(callee) {
        let mut filtered = Vec::new();
        for p in ps {
            let ranges: Vec<LocRange> = p
                .ranges
                .iter()
                .filter_map(|&r| {
                    let (lo, hi) = normalize_range(f_start, f_size, r.start, r.end);
                    if lo >= hi {
                        return None;
                    }
                    let overlaps = inline_ranges.is_empty()
                        || inline_ranges.iter().any(|&(ilo, ihi)| lo < ihi && hi > ilo);
                    overlaps.then_some(LocRange {
                        start: lo,
                        end: hi,
                        location: r.location,
                    })
                })
                .collect();
            if !ranges.is_empty() {
                filtered.push(ParamDebug {
                    name: p.name.clone(),
                    class: p.class,
                    ranges,
                });
            }
        }
        return filtered;
    }
    Vec::new()
}

/// Emits DWARF 5 sections (`.debug_abbrev`, `.debug_info`, `.debug_str`,
/// `.debug_line`, `.debug_loclists`, `.debug_rnglists`) into `out`.
pub fn add_dwarf5(
    target: &TargetSpec,
    out: &mut LinkObject,
    text_sec: usize,
    mir_obj: &MirObject,
    dbg: &DebugUnit,
    sym_name: &dyn Fn(&str) -> String,
) -> Result<(), CodegenError> {
    add_dwarf5_ext(target, out, text_sec, mir_obj, dbg, None, &[], sym_name)
}

/// Emits DWARF 5 sections using optional [`hi_mir::DebugInfoExt`] multi-range
/// parameter locations, inlined subroutine parameter DIEs, and CFA-relative
/// `DW_OP_fbreg` frame offsets.
#[allow(clippy::too_many_arguments)]
pub fn add_dwarf5_ext(
    target: &TargetSpec,
    out: &mut LinkObject,
    text_sec: usize,
    mir_obj: &MirObject,
    dbg: &DebugUnit,
    debug_ext: Option<&DebugInfoExt>,
    explicit_cfi: &[FuncCfi],
    sym_name: &dyn Fn(&str) -> String,
) -> Result<(), CodegenError> {
    if dbg.files.is_empty() {
        return Err(CodegenError::dwarf(
            "debug information requires at least one source file",
        ));
    }

    let abs64 = reloc_abs64(target.machine);
    let abs32 = reloc_abs32(target.machine);
    let text_sym = out.section_symbol(text_sec);

    // Reserve section indices up front so relocations can reference section symbols.
    let abbrev_sec = out.add_section(LinkSection {
        name: ".debug_abbrev".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let info_sec = out.add_section(LinkSection {
        name: ".debug_info".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let str_sec = out.add_section(LinkSection {
        name: ".debug_str".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_MERGE.0 | elf::SHF_STRINGS.0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 1,
        relocs: Vec::new(),
        is_rel: false,
    });
    let line_sec = out.add_section(LinkSection {
        name: ".debug_line".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let loc_sec = out.add_section(LinkSection {
        name: ".debug_loclists".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let rng_sec = out.add_section(LinkSection {
        name: ".debug_rnglists".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: 0,
        data: Vec::new(),
        size: 0,
        align: 1,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    let abbrev_sym = out.section_symbol(abbrev_sec);
    let str_sym = out.section_symbol(str_sec);
    let line_sym = out.section_symbol(line_sec);
    let loc_sym = out.section_symbol(loc_sec);
    let rng_sym = out.section_symbol(rng_sec);

    // Deduplicated .debug_str pool.
    let mut str_map: HashMap<String, u32> = HashMap::new();
    let mut str_data: Vec<u8> = Vec::new();
    let mut str_off = |s: &str| -> u32 {
        if let Some(&off) = str_map.get(s) {
            return off;
        }
        let off = str_data.len() as u32;
        str_data.extend_from_slice(s.as_bytes());
        str_data.push(0);
        str_map.insert(s.to_owned(), off);
        off
    };

    // Build .debug_abbrev table.
    let mut abbrev = DwarfWriter::default();
    let decl = |w: &mut DwarfWriter, code: u64, tag: u64, children: bool, attrs: &[(u64, u64)]| {
        w.uleb(code);
        w.uleb(tag);
        w.u8(u8::from(children));
        for &(at, form) in attrs {
            w.uleb(at);
            w.uleb(form);
        }
        w.u8(0);
        w.u8(0);
    };
    decl(
        &mut abbrev,
        ABBREV_COMPILE_UNIT,
        DW_TAG_COMPILE_UNIT,
        true,
        &[
            (DW_AT_PRODUCER, DW_FORM_STRP),
            (DW_AT_LANGUAGE, DW_FORM_DATA2),
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_COMP_DIR, DW_FORM_STRP),
            (DW_AT_LOW_PC, DW_FORM_ADDR),
            (DW_AT_HIGH_PC, DW_FORM_DATA8),
            (DW_AT_STMT_LIST, DW_FORM_SEC_OFFSET),
        ],
    );
    let sub_attrs = [
        (DW_AT_NAME, DW_FORM_STRP),
        (DW_AT_LOW_PC, DW_FORM_ADDR),
        (DW_AT_HIGH_PC, DW_FORM_DATA8),
        (DW_AT_DECL_FILE, DW_FORM_UDATA),
        (DW_AT_DECL_LINE, DW_FORM_UDATA),
        (DW_AT_TYPE, DW_FORM_REF4),
        (DW_AT_FRAME_BASE, DW_FORM_EXPRLOC),
    ];
    decl(
        &mut abbrev,
        ABBREV_SUBPROGRAM,
        DW_TAG_SUBPROGRAM,
        true,
        &sub_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_SUBPROGRAM_LEAF,
        DW_TAG_SUBPROGRAM,
        false,
        &sub_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_PARAMETER,
        DW_TAG_FORMAL_PARAMETER,
        false,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_TYPE, DW_FORM_REF4),
            (DW_AT_LOCATION, DW_FORM_SEC_OFFSET),
        ],
    );
    decl(
        &mut abbrev,
        ABBREV_BASE_TYPE,
        DW_TAG_BASE_TYPE,
        false,
        &[
            (DW_AT_NAME, DW_FORM_STRP),
            (DW_AT_ENCODING, DW_FORM_DATA1),
            (DW_AT_BYTE_SIZE, DW_FORM_DATA1),
        ],
    );
    let abstract_attrs = [
        (DW_AT_NAME, DW_FORM_STRP),
        (DW_AT_DECL_FILE, DW_FORM_UDATA),
        (DW_AT_DECL_LINE, DW_FORM_UDATA),
        (DW_AT_TYPE, DW_FORM_REF4),
        (DW_AT_INLINE, DW_FORM_DATA1),
    ];
    decl(
        &mut abbrev,
        ABBREV_ABSTRACT,
        DW_TAG_SUBPROGRAM,
        true,
        &abstract_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_ABSTRACT_LEAF,
        DW_TAG_SUBPROGRAM,
        false,
        &abstract_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_ABSTRACT_ARG,
        DW_TAG_FORMAL_PARAMETER,
        false,
        &[(DW_AT_NAME, DW_FORM_STRP), (DW_AT_TYPE, DW_FORM_REF4)],
    );
    let inlined_attrs = [
        (DW_AT_ABSTRACT_ORIGIN, DW_FORM_REF4),
        (DW_AT_RANGES, DW_FORM_SEC_OFFSET),
        (DW_AT_ENTRY_PC, DW_FORM_ADDR),
        (DW_AT_CALL_FILE, DW_FORM_UDATA),
        (DW_AT_CALL_LINE, DW_FORM_UDATA),
        (DW_AT_CALL_COLUMN, DW_FORM_UDATA),
    ];
    decl(
        &mut abbrev,
        ABBREV_INLINED,
        DW_TAG_INLINED_SUBROUTINE,
        true,
        &inlined_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_INLINED_LEAF,
        DW_TAG_INLINED_SUBROUTINE,
        false,
        &inlined_attrs,
    );
    decl(
        &mut abbrev,
        ABBREV_INLINED_ARG,
        DW_TAG_FORMAL_PARAMETER,
        false,
        &[
            (DW_AT_ABSTRACT_ORIGIN, DW_FORM_REF4),
            (DW_AT_LOCATION, DW_FORM_SEC_OFFSET),
        ],
    );
    abbrev.u8(0); // end of abbrev table

    let pos = |span: i32| -> Option<SourcePosition> {
        if span <= 0 || (span as usize) > dbg.positions.len() {
            return None;
        }
        let p = dbg.positions[(span - 1) as usize];
        if p.line == 0 { None } else { Some(p) }
    };

    // Build .debug_info CU header (DWARF 5: unit_length, version=5, unit_type=DW_UT_compile, addr_size=8, abbrev_off).
    let mut info = DwarfWriter::default();
    info.u32(0); // unit_length patched at end
    info.u16(5);
    info.u8(1); // DW_UT_compile
    info.u8(8); // address_size
    info.rel_ref(4, abs32, abbrev_sym, 0);

    info.uleb(ABBREV_COMPILE_UNIT);
    let prod_off = str_off(&dbg.producer);
    info.rel_ref(4, abs32, str_sym, prod_off as i64);
    info.u16(DW_LANG_C11);
    let main_file_off = str_off(&dbg.files[0]);
    info.rel_ref(4, abs32, str_sym, main_file_off as i64);
    let comp_dir_off = str_off(&dbg.comp_dir);
    info.rel_ref(4, abs32, str_sym, comp_dir_off as i64);
    info.rel_ref(8, abs64, text_sym, 0);
    info.u64(mir_obj.text.len() as u64);
    info.rel_ref(4, abs32, line_sym, 0);

    // Base type DIE: 64-bit signed integer "Int".
    let int_type_die = info.data.len() as u32;
    info.uleb(ABBREV_BASE_TYPE);
    let int_name_off = str_off("Int");
    info.rel_ref(4, abs32, str_sym, int_name_off as i64);
    info.u8(DW_ATE_SIGNED);
    info.u8(8);

    // Collect all abstract origins for inlined callees (from both FuncDebug::inlines
    // and DebugInfoExt::inline_ranges) together with their formal parameter names
    // so concrete DW_TAG_inlined_subroutine children can reference DW_AT_abstract_origin.
    struct AbstractOrigin {
        off: u32,
        params: HashMap<String, u32>,
    }

    let dbg_funcs = debug_ext
        .filter(|ext| !ext.base.funcs.is_empty())
        .map_or(&mir_obj.debug.funcs, |ext| &ext.base.funcs);

    let mut abstract_order: Vec<(String, i32)> = Vec::new();
    let mut abstract_param_names: HashMap<String, Vec<String>> = HashMap::new();
    let register_callee_param =
        |map: &mut HashMap<String, Vec<String>>, callee: &str, pname: &str| {
            let list = map.entry(callee.to_owned()).or_default();
            if !list.iter().any(|existing| existing == pname) {
                list.push(pname.to_owned());
            }
        };

    for fd in dbg_funcs {
        if let Some(ext) = debug_ext
            && let Some(inls) = ext.inline_ranges.get(&fd.name)
        {
            for (idx, inl) in inls.iter().enumerate() {
                if !abstract_order.iter().any(|(c, _)| c == &inl.callee) {
                    let decl = if inl.decl_span > 0 {
                        inl.decl_span
                    } else {
                        inl.call_span
                    };
                    abstract_order.push((inl.callee.clone(), decl));
                }
                for key in [
                    format!("{}#{idx}", fd.name),
                    format!("{}::{}", fd.name, inl.callee),
                    inl.callee.clone(),
                ] {
                    if let Some(ps) = ext.param_ranges.get(&key) {
                        for p in ps {
                            register_callee_param(&mut abstract_param_names, &inl.callee, &p.name);
                        }
                    }
                }
            }
        }
        for (idx, inl) in fd.inlines.iter().enumerate() {
            if !abstract_order.iter().any(|(c, _)| c == &inl.callee) {
                let decl = if inl.decl_span > 0 {
                    inl.decl_span
                } else {
                    inl.call_span
                };
                abstract_order.push((inl.callee.clone(), decl));
            }
            if let Some(ext) = debug_ext {
                for key in [
                    format!("{}#{idx}", fd.name),
                    format!("{}::{}", fd.name, inl.callee),
                    inl.callee.clone(),
                ] {
                    if let Some(ps) = ext.param_ranges.get(&key) {
                        for p in ps {
                            register_callee_param(&mut abstract_param_names, &inl.callee, &p.name);
                        }
                    }
                }
            }
        }
    }
    for (callee, _) in &abstract_order {
        if let Some(callee_fd) = dbg_funcs
            .iter()
            .find(|f| f.name == *callee || f.source_name == *callee)
        {
            for p in &callee_fd.params {
                register_callee_param(&mut abstract_param_names, callee, &p.name);
            }
        }
    }

    let mut origins: HashMap<String, AbstractOrigin> = HashMap::new();
    for (callee, span) in abstract_order {
        let pnames = abstract_param_names
            .get(&callee)
            .cloned()
            .unwrap_or_default();
        let die_off = info.data.len() as u32;
        info.uleb(if pnames.is_empty() {
            ABBREV_ABSTRACT_LEAF
        } else {
            ABBREV_ABSTRACT
        });
        let callee_display = callee.strip_suffix("$body").unwrap_or(&callee);
        let callee_off = str_off(callee_display);
        info.rel_ref(4, abs32, str_sym, callee_off as i64);
        let p = pos(span).unwrap_or_default();
        info.uleb((p.file + 1) as u64);
        info.uleb(p.line as u64);
        info.u32(int_type_die);
        info.u8(DW_INL_INLINED);
        let mut param_dies = HashMap::new();
        for pname in &pnames {
            let pdie = info.data.len() as u32;
            info.uleb(ABBREV_ABSTRACT_ARG);
            let pname_off = str_off(pname);
            info.rel_ref(4, abs32, str_sym, pname_off as i64);
            info.u32(int_type_die);
            param_dies.insert(pname.clone(), pdie);
        }
        if !pnames.is_empty() {
            info.u8(0);
        }
        origins.insert(
            callee,
            AbstractOrigin {
                off: die_off,
                params: param_dies,
            },
        );
    }

    // DWARF 5 .debug_loclists header.
    let mut loc = DwarfWriter::default();
    loc.u32(0); // unit_length patched at end
    loc.u16(5); // version
    loc.u8(8); // address_size
    loc.u8(0); // segment_selector_size
    loc.u32(0); // offset_entry_count = 0

    // DWARF 5 .debug_rnglists header.
    let mut rng = DwarfWriter::default();
    rng.u32(0); // unit_length patched at end
    rng.u16(5); // version
    rng.u8(8); // address_size
    rng.u8(0); // segment_selector_size
    rng.u32(0); // offset_entry_count = 0

    let by_name: HashMap<&str, (usize, usize)> = mir_obj
        .funcs
        .iter()
        .map(|f| (f.name.as_str(), (f.offset, f.size)))
        .collect();

    // Sort line entries once to compute per-inline-scope PC ranges.
    let mut sorted_lines = debug_ext
        .filter(|ext| !ext.base.lines.is_empty())
        .map_or_else(|| mir_obj.debug.lines.clone(), |ext| ext.base.lines.clone());
    sorted_lines.sort_by_key(|l| l.offset);

    let emit_loc_list = |loc: &mut DwarfWriter,
                         func_name: &str,
                         f_start: usize,
                         f_size: usize,
                         ranges: &[LocRange]|
     -> i64 {
        let loc_off = loc.data.len() as i64;
        for &r in ranges {
            let (lo, hi) = normalize_range(f_start, f_size, r.start, r.end);
            if lo >= hi {
                continue;
            }
            let cfa_off = active_cfa_offset(
                target.machine,
                func_name,
                f_start,
                lo,
                debug_ext,
                explicit_cfi,
            );
            let expr = encode_loc_expr(target.machine, r.location, cfa_off);
            if !expr.is_empty() {
                loc.u8(DW_LLE_OFFSET_PAIR);
                loc.uleb(lo as u64);
                loc.uleb(hi as u64);
                loc.uleb(expr.len() as u64);
                loc.data.extend_from_slice(&expr);
            }
        }
        loc.u8(DW_LLE_END_OF_LIST);
        loc_off
    };

    for fd in dbg_funcs {
        let Some(&(f_start, f_size)) = by_name.get(fd.name.as_str()) else {
            continue;
        };
        let f_end = f_start + f_size;
        let is_entry = !mir_obj.entry.is_empty() && fd.name == mir_obj.entry;
        let label = if !fd.source_name.is_empty() && !is_entry {
            fd.source_name.clone()
        } else {
            sym_name(&fd.name)
        };

        // Resolve multi-range parameters if provided in DebugInfoExt, else single-range from FuncDebug.
        let func_params: Vec<ParamDebug> = if let Some(ext) = debug_ext
            && let Some(ps) = ext.param_ranges.get(&fd.name)
        {
            ps.clone()
        } else {
            fd.params
                .iter()
                .map(|p| ParamDebug {
                    name: p.name.clone(),
                    class: p.class,
                    ranges: if f_size > 0 && !p.location.is_none() {
                        vec![LocRange {
                            start: f_start,
                            end: f_end,
                            location: p.location,
                        }]
                    } else {
                        Vec::new()
                    },
                })
                .collect()
        };

        // Resolve inline scopes + ranges from DebugInfoExt::inline_ranges if present,
        // otherwise compute ranges from FuncDebug::inlines + line table.
        let inline_entries: Vec<InlineDebug> = if let Some(ext) = debug_ext
            && let Some(inls) = ext.inline_ranges.get(&fd.name)
        {
            inls.iter()
                .map(|inl| InlineDebug {
                    callee: inl.callee.clone(),
                    call_span: inl.call_span,
                    decl_span: inl.decl_span,
                    parent: inl.parent,
                    ranges: inl
                        .ranges
                        .iter()
                        .map(|&(lo, hi)| normalize_range(f_start, f_size, lo, hi))
                        .filter(|&(lo, hi)| lo < hi)
                        .collect(),
                })
                .collect()
        } else if !fd.inlines.is_empty() {
            let mut scope_ranges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); fd.inlines.len()];
            let fn_lines: Vec<_> = sorted_lines
                .iter()
                .filter(|l| l.offset >= f_start && l.offset < f_end)
                .collect();
            for (idx, line) in fn_lines.iter().enumerate() {
                let next_off = fn_lines.get(idx + 1).map_or(f_end, |n| n.offset);
                if line.scope > 0
                    && (line.scope as usize) <= fd.inlines.len()
                    && next_off > line.offset
                {
                    let si = (line.scope - 1) as usize;
                    if let Some(last) = scope_ranges[si].last_mut()
                        && last.1 == line.offset
                    {
                        last.1 = next_off;
                    } else {
                        scope_ranges[si].push((line.offset, next_off));
                    }
                }
            }
            fd.inlines
                .iter()
                .enumerate()
                .map(|(i, inl)| InlineDebug {
                    callee: inl.callee.clone(),
                    call_span: inl.call_span,
                    decl_span: inl.decl_span,
                    parent: inl.parent,
                    ranges: std::mem::take(&mut scope_ranges[i]),
                })
                .collect()
        } else {
            Vec::new()
        };

        let has_children = !func_params.is_empty() || !inline_entries.is_empty();
        info.uleb(if has_children {
            ABBREV_SUBPROGRAM
        } else {
            ABBREV_SUBPROGRAM_LEAF
        });
        let label_off = str_off(&label);
        info.rel_ref(4, abs32, str_sym, label_off as i64);
        info.rel_ref(8, abs64, text_sym, f_start as i64);
        info.u64(f_size as u64);
        let p = pos(fd.span).unwrap_or_default();
        info.uleb((p.file + 1) as u64);
        info.uleb(p.line as u64);
        info.u32(int_type_die);
        info.uleb(1);
        info.u8(DW_OP_CALL_FRAME_CFA);

        if !has_children {
            continue;
        }

        // Formal parameters with multi-range DWARF 5 location lists in .debug_loclists.
        for param in &func_params {
            info.uleb(ABBREV_PARAMETER);
            let pname_off = str_off(&param.name);
            info.rel_ref(4, abs32, str_sym, pname_off as i64);
            info.u32(int_type_die);
            let loc_off = emit_loc_list(&mut loc, &fd.name, f_start, f_size, &param.ranges);
            info.rel_ref(4, abs32, loc_sym, loc_off);
        }

        // Inlined subroutines and their concrete formal parameter DIEs.
        if !inline_entries.is_empty() {
            let mut children_map: Vec<Vec<usize>> = vec![Vec::new(); inline_entries.len() + 1];
            for (i, inl) in inline_entries.iter().enumerate() {
                let parent_slot = if inl.parent < 0 {
                    0
                } else {
                    ((inl.parent as usize) + 1).min(inline_entries.len())
                };
                children_map[parent_slot].push(i);
            }

            let inl_params: Vec<Vec<ParamDebug>> = inline_entries
                .iter()
                .enumerate()
                .map(|(i, inl)| {
                    resolve_inlined_params(
                        debug_ext,
                        &fd.name,
                        i,
                        &inl.callee,
                        f_start,
                        f_size,
                        &inl.ranges,
                    )
                })
                .collect();

            type LocListEmitter<'a> =
                dyn Fn(&mut DwarfWriter, &str, usize, usize, &[LocRange]) -> i64 + 'a;

            #[allow(clippy::too_many_arguments)]
            fn emit_inline(
                i: usize,
                caller_name: &str,
                f_start: usize,
                f_size: usize,
                inline_entries: &[InlineDebug],
                inl_params: &[Vec<ParamDebug>],
                origins: &HashMap<String, AbstractOrigin>,
                children_map: &[Vec<usize>],
                pos: &dyn Fn(i32) -> Option<SourcePosition>,
                emit_loc_list: &LocListEmitter<'_>,
                info: &mut DwarfWriter,
                loc: &mut DwarfWriter,
                rng: &mut DwarfWriter,
                abs32: u32,
                abs64: u32,
                loc_sym: usize,
                rng_sym: usize,
                text_sym: usize,
            ) {
                let inl = &inline_entries[i];
                let org = &origins[&inl.callee];
                let concrete_params: Vec<&ParamDebug> = inl_params[i]
                    .iter()
                    .filter(|p| org.params.contains_key(&p.name))
                    .collect();
                let has_nested = !concrete_params.is_empty() || !children_map[i + 1].is_empty();
                info.uleb(if has_nested {
                    ABBREV_INLINED
                } else {
                    ABBREV_INLINED_LEAF
                });
                info.u32(org.off);
                let rng_off = rng.data.len() as i64;
                info.rel_ref(4, abs32, rng_sym, rng_off);
                for &(lo, hi) in &inl.ranges {
                    rng.u8(DW_RLE_OFFSET_PAIR);
                    rng.uleb(lo as u64);
                    rng.uleb(hi as u64);
                }
                rng.u8(DW_RLE_END_OF_LIST);
                let entry_pc = inl.ranges.first().map_or(f_start, |&(lo, _)| lo);
                info.rel_ref(8, abs64, text_sym, entry_pc as i64);
                let call = pos(inl.call_span).unwrap_or_default();
                info.uleb((call.file + 1) as u64);
                info.uleb(call.line as u64);
                info.uleb(call.col as u64);
                for param in concrete_params {
                    info.uleb(ABBREV_INLINED_ARG);
                    info.u32(org.params[&param.name]);
                    let loc_off = emit_loc_list(loc, caller_name, f_start, f_size, &param.ranges);
                    info.rel_ref(4, abs32, loc_sym, loc_off);
                }
                for &child in &children_map[i + 1] {
                    emit_inline(
                        child,
                        caller_name,
                        f_start,
                        f_size,
                        inline_entries,
                        inl_params,
                        origins,
                        children_map,
                        pos,
                        emit_loc_list,
                        info,
                        loc,
                        rng,
                        abs32,
                        abs64,
                        loc_sym,
                        rng_sym,
                        text_sym,
                    );
                }
                if has_nested {
                    info.u8(0);
                }
            }

            for &root_inl in &children_map[0] {
                emit_inline(
                    root_inl,
                    &fd.name,
                    f_start,
                    f_size,
                    &inline_entries,
                    &inl_params,
                    &origins,
                    &children_map,
                    &pos,
                    &emit_loc_list,
                    &mut info,
                    &mut loc,
                    &mut rng,
                    abs32,
                    abs64,
                    loc_sym,
                    rng_sym,
                    text_sym,
                );
            }
        }

        info.u8(0); // end of subprogram children
    }

    info.u8(0); // end of compile unit children

    // Patch DWARF 5 unit lengths.
    let info_len = (info.data.len() - 4) as u32;
    info.data[0..4].copy_from_slice(&info_len.to_le_bytes());
    let loc_len = (loc.data.len() - 4) as u32;
    loc.data[0..4].copy_from_slice(&loc_len.to_le_bytes());
    let rng_len = (rng.data.len() - 4) as u32;
    rng.data[0..4].copy_from_slice(&rng_len.to_le_bytes());

    let line = build_line_program(text_sym, abs64, mir_obj, dbg, &pos)?;

    out.sections[abbrev_sec].data = abbrev.data;
    out.sections[info_sec].data = info.data;
    out.sections[info_sec].relocs = info.relocs;
    out.sections[str_sec].data = str_data;
    out.sections[line_sec].data = line.data;
    out.sections[line_sec].relocs = line.relocs;
    out.sections[loc_sec].data = loc.data;
    out.sections[rng_sec].data = rng.data;

    Ok(())
}

fn build_line_program(
    text_sym: usize,
    abs64: u32,
    mir_obj: &MirObject,
    dbg: &DebugUnit,
    pos: &dyn Fn(i32) -> Option<SourcePosition>,
) -> Result<DwarfWriter, CodegenError> {
    let mut w = DwarfWriter::default();
    w.u32(0); // unit_length
    w.u16(5); // version = DWARF 5
    w.u8(8); // address_size
    w.u8(0); // segment_selector_size
    let header_len_pos = w.data.len();
    w.u32(0); // header_length
    w.u8(1); // minimum_instruction_length
    w.u8(1); // maximum_operations_per_instruction
    w.u8(1); // default_is_stmt
    w.u8(0xfb); // line_base = -5
    w.u8(14); // line_range
    w.u8(13); // opcode_base
    w.data
        .extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);

    // Directory table (entry 0 is comp_dir).
    let mut dirs = vec![dbg.comp_dir.clone()];
    let mut dir_index: HashMap<String, usize> = HashMap::new();
    dir_index.insert(dbg.comp_dir.clone(), 0);
    let mut file_dir = vec![0usize; dbg.files.len()];
    for (i, f) in dbg.files.iter().enumerate() {
        let path = Path::new(f);
        let dir = path
            .parent()
            .and_then(|p| p.to_str())
            .unwrap_or("")
            .to_owned();
        if !path.is_absolute() && (dir.is_empty() || dir == ".") {
            continue;
        }
        let idx = if let Some(&k) = dir_index.get(&dir) {
            k
        } else {
            let k = dirs.len();
            dirs.push(dir.clone());
            dir_index.insert(dir, k);
            k
        };
        file_dir[i] = idx;
    }

    w.u8(1); // directory_entry_format_count
    w.uleb(DW_LNCT_PATH);
    w.uleb(DW_FORM_STRING);
    w.uleb(dirs.len() as u64);
    for d in &dirs {
        w.cstr(d);
    }

    w.u8(2); // file_name_entry_format_count
    w.uleb(DW_LNCT_PATH);
    w.uleb(DW_FORM_STRING);
    w.uleb(DW_LNCT_DIRECTORY_INDEX);
    w.uleb(DW_FORM_UDATA);

    // DWARF 5: entry 0 is the primary compilation unit source file; 1..=N mirror dbg.files.
    w.uleb((dbg.files.len() + 1) as u64);
    for i in 0..=dbg.files.len() {
        let k = i.saturating_sub(1);
        let f_str = &dbg.files[k];
        let name_only = if file_dir[k] != 0 {
            Path::new(f_str)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(f_str)
        } else {
            f_str.as_str()
        };
        w.cstr(name_only);
        w.uleb(file_dir[k] as u64);
    }

    let hdr_len = (w.data.len() - header_len_pos - 4) as u32;
    w.data[header_len_pos..header_len_pos + 4].copy_from_slice(&hdr_len.to_le_bytes());

    let mut rows = mir_obj.debug.lines.clone();
    rows.sort_by_key(|r| r.offset);

    // DW_LNE_set_address(0 + .text)
    w.u8(0);
    w.uleb(9);
    w.u8(DW_LNE_SET_ADDRESS);
    w.rel_ref(8, abs64, text_sym, 0);

    let mut addr = 0usize;
    let mut file = 1usize;
    let mut line_no = 1i64;
    let mut col = 0u64;

    for r in rows {
        let Some(p) = pos(r.span) else {
            continue;
        };
        if r.offset < addr || r.offset > mir_obj.text.len() {
            return Err(CodegenError::dwarf(format!(
                "line row at {:#x} outside code bounds (0..={:#x})",
                r.offset,
                mir_obj.text.len()
            )));
        }
        if r.offset > addr {
            w.u8(DW_LNS_ADVANCE_PC);
            w.uleb((r.offset - addr) as u64);
            addr = r.offset;
        }
        if p.file + 1 != file {
            w.u8(DW_LNS_SET_FILE);
            w.uleb((p.file + 1) as u64);
            file = p.file + 1;
        }
        if (p.line as i64) != line_no {
            w.u8(DW_LNS_ADVANCE_LINE);
            w.sleb((p.line as i64) - line_no);
            line_no = p.line as i64;
        }
        if (p.col as u64) != col {
            w.u8(DW_LNS_SET_COLUMN);
            w.uleb(p.col as u64);
            col = p.col as u64;
        }
        w.u8(DW_LNS_COPY);
    }

    if mir_obj.text.len() > addr {
        w.u8(DW_LNS_ADVANCE_PC);
        w.uleb((mir_obj.text.len() - addr) as u64);
    }
    w.data.extend_from_slice(&[0, 1, DW_LNE_END_SEQUENCE]);

    let unit_len = (w.data.len() - 4) as u32;
    w.data[0..4].copy_from_slice(&unit_len.to_le_bytes());
    Ok(w)
}
