//! Region exit by forwarding-bitmap evacuation (`hi%region%K` / `hi%evac%K`).
//!
//! When a `CoreKind::NewRegion` body returns a value whose type may hold an
//! arena address (e.g., `String`, `Array`, `Matrix`, boxed ADT, pair, sum),
//! `region.exit` alone would leave dangling pointers into reclaimed arena memory!
//! Instead, region exit calls `hi%region%K(val, mark)`:
//! 1. Allocates a forwarding bitmap at the current arena top (`bm = HeapMark`,
//!    1 bit per word in `[mark, bm)`) plus a 1-word root result slot.
//! 2. Runs type-directed `hi%evac%K(val, slot, lo=mark, bm, delta)` copying every
//!    reachable region object into `[copy_start, copy_end)` while writing its
//!    post-slide destination address (`copy_addr - delta`) into the forwarding
//!    slot and setting its bitmap bit so sharing and DAGs are preserved.
//! 3. Slides `[copy_start, copy_end)` down to `[mark, mark + (copy_end - copy_start))`.
//! 4. Resets the arena pointer via `HeapReset` to `mark + copy_bytes` and returns
//!    the relocated root value!

use std::collections::BTreeMap;

use hi_kernel::ast::{ModuleData, Term as CoreTerm, TermKind as CoreKind};
use smallvec::SmallVec;

use crate::types::{Block, Class, Cond, Function, Inst, Opcode, PhiArg, Term, Value};

pub const RT_REGION_PREFIX: &str = "hi%region%";
pub const RT_EVAC_PREFIX: &str = "hi%evac%";

/// Reports whether `inst` ends a region via an evacuation call (`hi%region%K(v, mark)`).
pub fn is_region_evacuation(inst: &Inst) -> bool {
    inst.op == Opcode::Call
        && inst.args.len() == 2
        && inst.target.starts_with(RT_REGION_PREFIX)
}

/// How values of a layout are copied out of an exiting region.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvacKind {
    /// Immediate word holding no arena pointer (Int, Nat, Bool, Char, Float, Unit, Enum).
    Word,
    /// Data block (optional tag word + field words).
    Block,
    /// Length-prefixed word array (`arr[-1] = len`, `arr[0..len]` elements).
    Array,
    /// Length-prefixed UTF-8 string (`s[-1] = len`, `ceil((len+1)/8)` byte words).
    String,
    /// Matrix (`m[-2] = rows`, `m[-1] = cols`, `rows*cols` elements).
    Matrix,
    /// Unboxed sentinel (`val == sentinel` -> scalar, else payload pointer).
    Sentinel,
}

/// Type-directed evacuation layout descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvacShape {
    pub kind: EvacKind,
    pub key: String,
    pub tagged: bool,
    /// For `Block`: each constructor's field shapes (by key).
    pub ctors: Vec<Vec<String>>,
    /// For `Array` or `Sentinel`: element/payload shape key.
    pub elem_key: String,
    pub sentinel: u64,
}

impl EvacShape {
    pub fn word() -> Self {
        Self {
            kind: EvacKind::Word,
            key: "w".to_owned(),
            tagged: false,
            ctors: Vec::new(),
            elem_key: String::new(),
            sentinel: 0,
        }
    }

    pub fn string() -> Self {
        Self {
            kind: EvacKind::String,
            key: "String".to_owned(),
            tagged: false,
            ctors: Vec::new(),
            elem_key: String::new(),
            sentinel: 0,
        }
    }

    pub fn matrix() -> Self {
        Self {
            kind: EvacKind::Matrix,
            key: "Matrix".to_owned(),
            tagged: false,
            ctors: Vec::new(),
            elem_key: String::new(),
            sentinel: 0,
        }
    }

    /// Header byte offset from block base to the MIR value pointer.
    pub const fn header_offset(&self) -> u64 {
        match self.kind {
            EvacKind::Array | EvacKind::String => 8,
            EvacKind::Matrix => 16,
            _ => 0,
        }
    }
}

fn strip_type_wrappers(mut t: &CoreTerm) -> &CoreTerm {
    while matches!(
        t.kind,
        CoreKind::Computation | CoreKind::GradeAnn | CoreKind::Mult | CoreKind::Refine
    ) {
        if let Some(inner) = t.args.first() {
            t = inner;
        } else {
            break;
        }
    }
    t
}

/// Computes the canonical evacuation key for a CORE type `t`.
/// Returns `"w"` for scalar/pointer-free types (no evacuation needed!).
pub fn evac_key(t: Option<&CoreTerm>, md: &ModuleData, depth: usize) -> String {
    let Some(t) = t else {
        return "w".to_owned();
    };
    if depth > 32 {
        return "w".to_owned();
    }
    let t = strip_type_wrappers(t);
    match t.kind {
        CoreKind::Unit | CoreKind::Type | CoreKind::Prop => "w".to_owned(),
        CoreKind::Con => match t.name.as_str() {
            "Int" | "Nat" | "Bool" | "Char" | "Float" | "Unit" => "w".to_owned(),
            "String" => "String".to_owned(),
            "Matrix" => "Matrix".to_owned(),
            "Array" => {
                let ek = evac_key(t.args.first(), md, depth + 1);
                format!("Array[{ek}]")
            }
            name => {
                // Check if `name` is an all-nullary enum (no heap allocation -> `"w"`).
                if let Some(d) = md.decls.iter().find(|d| d.kind == "data" && d.name == name) {
                    let all_nullary = !d.ctors.is_empty()
                        && d.ctors.iter().all(|c| {
                            c.ty.as_deref()
                                .is_none_or(|ct| !matches!(ct.kind, CoreKind::Pi))
                        });
                    if all_nullary {
                        return "w".to_owned();
                    }
                }
                if t.args.is_empty() {
                    name.to_owned()
                } else {
                    let parts: Vec<String> = t
                        .args
                        .iter()
                        .map(|a| evac_key(Some(a), md, depth + 1))
                        .collect();
                    format!("{name}[{}]", parts.join(","))
                }
            }
        },
        CoreKind::Sigma => {
            let a = evac_key(t.args.first(), md, depth + 1);
            let b = evac_key(t.args.get(1), md, depth + 1);
            format!("(,)[{a},{b}]")
        }
        CoreKind::Sum => {
            let a = evac_key(t.args.first(), md, depth + 1);
            let b = evac_key(t.args.get(1), md, depth + 1);
            format!("+[{a},{b}]")
        }
        _ => "w".to_owned(),
    }
}

/// Builds the shape descriptor for `key` (and registers any sub-shapes into `shapes`).
pub fn register_evac_shape(
    key: &str,
    shapes: &mut BTreeMap<String, EvacShape>,
) -> EvacShape {
    if let Some(existing) = shapes.get(key) {
        return existing.clone();
    }
    let shape = if key == "w" {
        EvacShape::word()
    } else if key == "String" {
        EvacShape::string()
    } else if key == "Matrix" {
        EvacShape::matrix()
    } else if let Some(inner) = key.strip_prefix("Array[").and_then(|s| s.strip_suffix(']')) {
        register_evac_shape(inner, shapes);
        EvacShape {
            kind: EvacKind::Array,
            key: key.to_owned(),
            tagged: false,
            ctors: Vec::new(),
            elem_key: inner.to_owned(),
            sentinel: 0,
        }
    } else if let Some(inner) = key.strip_prefix("(,)[").and_then(|s| s.strip_suffix(']')) {
        let (a, b) = split_top_comma(inner);
        register_evac_shape(a, shapes);
        register_evac_shape(b, shapes);
        EvacShape {
            kind: EvacKind::Block,
            key: key.to_owned(),
            tagged: true,
            ctors: vec![vec![a.to_owned(), b.to_owned()]],
            elem_key: String::new(),
            sentinel: 0,
        }
    } else if let Some(inner) = key.strip_prefix("+[").and_then(|s| s.strip_suffix(']')) {
        let (a, b) = split_top_comma(inner);
        register_evac_shape(a, shapes);
        register_evac_shape(b, shapes);
        EvacShape {
            kind: EvacKind::Block,
            key: key.to_owned(),
            tagged: true,
            ctors: vec![vec![a.to_owned()], vec![b.to_owned()]],
            elem_key: String::new(),
            sentinel: 0,
        }
    } else {
        // Generic boxed block fallback (1 word tag + 2 payload words, conservative shallow copy).
        EvacShape {
            kind: EvacKind::Block,
            key: key.to_owned(),
            tagged: true,
            ctors: vec![vec!["w".to_owned(), "w".to_owned()]],
            elem_key: String::new(),
            sentinel: 0,
        }
    };
    shapes.insert(key.to_owned(), shape.clone());
    shape
}

fn split_top_comma(s: &str) -> (&str, &str) {
    let mut depth = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => return (&s[..i], &s[i + 1..]),
            _ => {}
        }
    }
    (s, "w")
}

/// Generates the pair of runtime functions `hi%region%K(val, mark)` and
/// `hi%evac%K(val, slot, lo, bm, delta)` for layout `shape`!
pub fn build_evac_runtime(
    shape: &EvacShape,
    shapes: &BTreeMap<String, EvacShape>,
) -> Vec<Function> {
    let region_fn = build_region_driver(shape);
    let evac_fn = build_evac_copier(shape, shapes);
    vec![region_fn, evac_fn]
}

/// `hi%region%K(v, mark) -> v'`:
/// Allocates forwarding bitmap + root slot at arena top, invokes `hi%evac%K`,
/// slides copies down to `mark`, resets arena pointer to `mark + copy_bytes`, and returns `v'`.
fn build_region_driver(shape: &EvacShape) -> Function {
    let region_name = format!("{RT_REGION_PREFIX}{}", shape.key);
    let evac_name = format!("{RT_EVAC_PREFIX}{}", shape.key);

    let mut f = Function {
        name: region_name,
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };

    let (
        v_val, v_mark, v_top, v_bytes, v_words, v_bm_words, v_bm_total, v_bm, v_zi, v_zi2,
        v_slot, v_copy_start, v_delta, v_copy_end, v_copy_bytes, v_copy_words, v_si, v_si2,
        v_w, v_new_top, v_res,
    ) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
        Value::VReg(8), Value::VReg(9), Value::VReg(10), Value::VReg(11),
        Value::VReg(12), Value::VReg(13), Value::VReg(14), Value::VReg(15),
        Value::VReg(16), Value::VReg(17), Value::VReg(18), Value::VReg(19),
        Value::VReg(20),
    );

    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, v_val, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, v_mark, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::HeapMark, v_top, Value::None, Value::None));
    entry.insts.push(Inst::new(Opcode::Sub, v_bytes, v_top, v_mark));
    entry.term = Term::if_branch(Cond::Le, v_bytes, Value::Imm(0), "empty_region", "check_chunk");

    let mut empty_region = Block::new("empty_region");
    empty_region.term = Term::ret(v_val);

    // Verify `v_mark` is in the same contiguous arena chunk as `v_top` and that the
    // full evacuation scratch (`bm_total + 1 + v_words`) fits without switching chunks.
    // On chunked threaded arenas (`wasm32-wasi-threads`), `HeapReset(v_mark)` is a no-op
    // when `v_mark < chunk_base`, so `v_probe != v_mark` safely skips cross-chunk sliding.
    let mut check_chunk = Block::new("check_chunk");
    let (v_w63, v_need1, v_need, v_probe_alloc, v_probe) = (
        Value::VReg(21),
        Value::VReg(22),
        Value::VReg(23),
        Value::VReg(24),
        Value::VReg(25),
    );
    check_chunk.insts.push(Inst::new(Opcode::HeapReset, Value::None, v_mark, Value::None));
    check_chunk.insts.push(Inst::new(Opcode::HeapMark, v_probe, Value::None, Value::None));
    check_chunk.insts.push(Inst::new(Opcode::HeapReset, Value::None, v_top, Value::None));
    check_chunk.term = Term::if_branch(Cond::Ne, v_probe, v_mark, "empty_region", "reserve_check");

    let mut reserve_check = Block::new("reserve_check");
    reserve_check.insts.push(Inst::new(Opcode::Sar, v_words, v_bytes, Value::Imm(3)));
    reserve_check.insts.push(Inst::new(Opcode::Add, v_w63, v_words, Value::Imm(63)));
    reserve_check.insts.push(Inst::new(Opcode::Sar, v_bm_words, v_w63, Value::Imm(6)));
    reserve_check.insts.push(Inst::new(Opcode::Add, v_bm_total, v_bm_words, Value::Imm(1)));
    reserve_check.insts.push(Inst::new(Opcode::Add, v_need1, v_bm_total, Value::Imm(1)));
    reserve_check.insts.push(Inst::new(Opcode::Add, v_need, v_need1, v_words));
    reserve_check.insts.push(Inst::new(Opcode::Alloc, v_probe_alloc, v_need, Value::None));
    let v_probe2 = Value::VReg(26);
    reserve_check.insts.push(Inst::new(Opcode::HeapReset, Value::None, v_mark, Value::None));
    reserve_check.insts.push(Inst::new(Opcode::HeapMark, v_probe2, Value::None, Value::None));
    reserve_check.term = Term::if_branch(Cond::Ne, v_probe2, v_mark, "empty_region", "alloc_bm");

    // Allocate forwarding bitmap: 1 bit per word -> `bm_words = ((words + 63) >> 6) + 1`, plus 1 root slot.
    let mut alloc_bm = Block::new("alloc_bm");
    alloc_bm.insts.push(Inst::new(Opcode::HeapReset, Value::None, v_top, Value::None));
    alloc_bm.insts.push(Inst::new(Opcode::Alloc, v_bm, v_bm_total, Value::None));
    alloc_bm.term = Term::branch("zero_bm");

    let mut zero_bm = Block::new("zero_bm");
    zero_bm.insts.push(Inst::phi(
        v_zi,
        vec![
            PhiArg { pred: "alloc_bm".into(), value: Value::Imm(0) },
            PhiArg { pred: "zero_step".into(), value: v_zi2 },
        ],
    ));
    zero_bm.term = Term::if_branch(Cond::Lt, v_zi, v_bm_total, "zero_step", "run_evac");

    let mut zero_step = Block::new("zero_step");
    let mut stz = Inst::new(Opcode::Store, Value::None, v_bm, v_zi);
    stz.c = Value::Imm(0);
    zero_step.insts.push(stz);
    zero_step.insts.push(Inst::new(Opcode::Add, v_zi2, v_zi, Value::Imm(1)));
    zero_step.term = Term::branch("zero_bm");

    // Allocate 1-word result slot; copies begin immediately after it at `copy_start`.
    let mut run_evac = Block::new("run_evac");
    run_evac.insts.push(Inst::new(Opcode::Alloc, v_slot, Value::Imm(1), Value::None));
    run_evac.insts.push(Inst::new(Opcode::HeapMark, v_copy_start, Value::None, Value::None));
    run_evac.insts.push(Inst::new(Opcode::Sub, v_delta, v_copy_start, v_mark));
    run_evac.insts.push(Inst::call(
        Value::None,
        &evac_name,
        SmallVec::from_slice(&[v_val, v_slot, v_mark, v_bm, v_delta]),
    ));
    run_evac.insts.push(Inst::new(Opcode::HeapMark, v_copy_end, Value::None, Value::None));
    run_evac.insts.push(Inst::new(Opcode::Load, v_res, v_slot, Value::Imm(0)));
    run_evac.insts.push(Inst::new(Opcode::Sub, v_copy_bytes, v_copy_end, v_copy_start));
    run_evac.insts.push(Inst::new(Opcode::Sar, v_copy_words, v_copy_bytes, Value::Imm(3)));
    run_evac.term = Term::branch("slide_lp");

    // Slide `[copy_start, copy_end)` down to `[mark, mark + copy_bytes)`.
    let mut slide_lp = Block::new("slide_lp");
    slide_lp.insts.push(Inst::phi(
        v_si,
        vec![
            PhiArg { pred: "run_evac".into(), value: Value::Imm(0) },
            PhiArg { pred: "slide_step".into(), value: v_si2 },
        ],
    ));
    slide_lp.term = Term::if_branch(Cond::Lt, v_si, v_copy_words, "slide_step", "finish");

    let mut slide_step = Block::new("slide_step");
    slide_step.insts.push(Inst::new(Opcode::Load, v_w, v_copy_start, v_si));
    let mut stw = Inst::new(Opcode::Store, Value::None, v_mark, v_si);
    stw.c = v_w;
    slide_step.insts.push(stw);
    slide_step.insts.push(Inst::new(Opcode::Add, v_si2, v_si, Value::Imm(1)));
    slide_step.term = Term::branch("slide_lp");

    let mut finish = Block::new("finish");
    finish.insts.push(Inst::new(Opcode::Add, v_new_top, v_mark, v_copy_bytes));
    finish.insts.push(Inst::new(Opcode::HeapReset, Value::None, v_new_top, Value::None));
    finish.term = Term::ret(v_res);

    f.blocks = vec![
        entry,
        empty_region,
        check_chunk,
        reserve_check,
        alloc_bm,
        zero_bm,
        zero_step,
        run_evac,
        slide_lp,
        slide_step,
        finish,
    ];
    f
}

/// `hi%evac%K(v, slot, lo, bm, delta)`:
/// If `v` points inside `[lo, bm)`, checks the forwarding bitmap; if already copied,
/// stores the forwarded pointer to `slot`; otherwise allocates a copy above `bm`,
/// marks the bitmap, writes the forwarding pointer (`copy_final`), copies header &
/// fields (recursively evacuating non-word subfields), and stores `copy_final` to `slot`!
fn build_evac_copier(
    shape: &EvacShape,
    _shapes: &BTreeMap<String, EvacShape>,
) -> Function {
    let name = format!("{RT_EVAC_PREFIX}{}", shape.key);
    let mut f = Function {
        name,
        params: vec![Class::Int, Class::Int, Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };

    let (v, slot, lo, bm, delta) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4),
    );
    let mut next_reg = 5u32;
    let mut fresh = || {
        let r = Value::VReg(next_reg);
        next_reg += 1;
        r
    };

    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, v, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, slot, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::LoadParam, lo, Value::None, Value::Imm(2)));
    entry.insts.push(Inst::new(Opcode::LoadParam, bm, Value::None, Value::Imm(3)));
    entry.insts.push(Inst::new(Opcode::LoadParam, delta, Value::None, Value::Imm(4)));

    if shape.kind == EvacKind::Word {
        let mut st = Inst::new(Opcode::Store, Value::None, slot, Value::Imm(0));
        st.c = v;
        entry.insts.push(st);
        entry.term = Term::ret(Value::Imm(0));
        f.blocks = vec![entry];
        return f;
    }

    let hdr_off = shape.header_offset();
    let base = if hdr_off == 0 {
        v
    } else {
        let b = fresh();
        entry.insts.push(Inst::new(Opcode::Sub, b, v, Value::Imm(hdr_off)));
        b
    };

    // Range check: `lo <= base < bm` (unsigned). Outside -> keep original `v`!
    let sign = Value::Imm(1u64 << 63);
    let xb = fresh();
    let xlo = fresh();
    let xbm = fresh();
    entry.insts.push(Inst::new(Opcode::Xor, xb, base, sign));
    entry.insts.push(Inst::new(Opcode::Xor, xlo, lo, sign));
    entry.insts.push(Inst::new(Opcode::Xor, xbm, bm, sign));
    entry.term = Term::if_branch(Cond::Lt, xb, xlo, "keep", "check_hi");

    let mut keep = Block::new("keep");
    let mut stk = Inst::new(Opcode::Store, Value::None, slot, Value::Imm(0));
    stk.c = v;
    keep.insts.push(stk);
    keep.term = Term::ret(Value::Imm(0));

    let mut check_hi = Block::new("check_hi");
    check_hi.term = Term::if_branch(Cond::Lt, xb, xbm, "check_bm", "keep");

    // Check forwarding bitmap bit for word `(base - lo) >> 3`.
    let mut check_bm = Block::new("check_bm");
    let rel = fresh();
    let widx = fresh();
    let bm_w = fresh();
    let bit_idx = fresh();
    let bit_mask = fresh();
    let bm_word = fresh();
    let is_set = fresh();
    check_bm.insts.push(Inst::new(Opcode::Sub, rel, base, lo));
    check_bm.insts.push(Inst::new(Opcode::Sar, widx, rel, Value::Imm(3)));
    check_bm.insts.push(Inst::new(Opcode::Sar, bm_w, widx, Value::Imm(6)));
    check_bm.insts.push(Inst::new(Opcode::And, bit_idx, widx, Value::Imm(63)));
    check_bm.insts.push(Inst::new(Opcode::Shl, bit_mask, Value::Imm(1), bit_idx));
    check_bm.insts.push(Inst::new(Opcode::Load, bm_word, bm, bm_w));
    check_bm.insts.push(Inst::new(Opcode::And, is_set, bm_word, bit_mask));
    check_bm.term = Term::if_branch(Cond::NZ, is_set, Value::None, "forwarded", "copy");

    // Already copied: forwarding address is in `base[0]`.
    let mut forwarded = Block::new("forwarded");
    let fwd = fresh();
    forwarded.insts.push(Inst::new(Opcode::Load, fwd, base, Value::Imm(0)));
    let mut stf = Inst::new(Opcode::Store, Value::None, slot, Value::Imm(0));
    stf.c = fwd;
    forwarded.insts.push(stf);
    forwarded.term = Term::ret(Value::Imm(0));

    // Not yet copied: determine block word count `nwords`, allocate copy, copy words, set forwarding!
    let mut copy = Block::new("copy");
    let w0 = fresh();
    copy.insts.push(Inst::new(Opcode::Load, w0, base, Value::Imm(0)));

    let nwords = match shape.kind {
        EvacKind::String => {
            // `len = base[0]`; `total = ((len + 8) >> 3) + 1`.
            let p8 = fresh();
            let dw = fresh();
            let tw = fresh();
            copy.insts.push(Inst::new(Opcode::Add, p8, w0, Value::Imm(8)));
            copy.insts.push(Inst::new(Opcode::Sar, dw, p8, Value::Imm(3)));
            copy.insts.push(Inst::new(Opcode::Add, tw, dw, Value::Imm(1)));
            tw
        }
        EvacKind::Array => {
            // `len = base[0]`; `total = len + 1`.
            let tw = fresh();
            copy.insts.push(Inst::new(Opcode::Add, tw, w0, Value::Imm(1)));
            tw
        }
        EvacKind::Matrix => {
            // `rows = base[0]`, `cols = base[1]`; `total = rows * cols + 2`.
            let cols = fresh();
            let prod = fresh();
            let tw = fresh();
            copy.insts.push(Inst::new(Opcode::Load, cols, base, Value::Imm(1)));
            copy.insts.push(Inst::new(Opcode::Mul, prod, w0, cols));
            copy.insts.push(Inst::new(Opcode::Add, tw, prod, Value::Imm(2)));
            tw
        }
        EvacKind::Block | EvacKind::Sentinel => {
            let max_fields = shape.ctors.iter().map(Vec::len).max().unwrap_or(1);
            let total = max_fields + usize::from(shape.tagged);
            Value::Imm(total.max(1) as u64)
        }
        EvacKind::Word => Value::Imm(1),
    };

    let dst_base = fresh();
    let dst_val = if hdr_off == 0 {
        dst_base
    } else {
        let dv = fresh();
        copy.insts.push(Inst::new(Opcode::Alloc, dst_base, nwords, Value::None));
        copy.insts.push(Inst::new(Opcode::Add, dv, dst_base, Value::Imm(hdr_off)));
        dv
    };
    if hdr_off == 0 {
        copy.insts.push(Inst::new(Opcode::Alloc, dst_base, nwords, Value::None));
    }
    let final_val = fresh();
    copy.insts.push(Inst::new(Opcode::Sub, final_val, dst_val, delta));

    // Write w0 to dst_base[0], set bitmap bit, and install forwarding pointer `base[0] = final_val`!
    let mut st_w0 = Inst::new(Opcode::Store, Value::None, dst_base, Value::Imm(0));
    st_w0.c = w0;
    let new_bm = fresh();
    copy.insts.push(st_w0);
    copy.insts.push(Inst::new(Opcode::Or, new_bm, bm_word, bit_mask));
    let mut st_bm = Inst::new(Opcode::Store, Value::None, bm, bm_w);
    st_bm.c = new_bm;
    let mut st_fwd = Inst::new(Opcode::Store, Value::None, base, Value::Imm(0));
    st_fwd.c = final_val;
    let mut st_slot = Inst::new(Opcode::Store, Value::None, slot, Value::Imm(0));
    st_slot.c = final_val;
    copy.insts.extend([st_bm, st_fwd, st_slot]);
    copy.term = Term::branch("copy_lp");

    // Copy remaining words `1..nwords` (and for Array of pointers, recursively evacuate each element!).
    let ci = fresh();
    let ci2 = fresh();
    let cw = fresh();
    let mut copy_lp = Block::new("copy_lp");
    copy_lp.insts.push(Inst::phi(
        ci,
        vec![
            PhiArg { pred: "copy".into(), value: Value::Imm(1) },
            PhiArg { pred: "copy_step".into(), value: ci2 },
        ],
    ));
    copy_lp.term = Term::if_branch(Cond::Lt, ci, nwords, "copy_step", "done");

    let mut copy_step = Block::new("copy_step");
    copy_step.insts.push(Inst::new(Opcode::Load, cw, base, ci));
    if shape.kind == EvacKind::Array && shape.elem_key != "w" && !shape.elem_key.is_empty() {
        let elem_off = fresh();
        let elem_slot = fresh();
        copy_step.insts.push(Inst::new(Opcode::Shl, elem_off, ci, Value::Imm(3)));
        copy_step.insts.push(Inst::new(Opcode::Add, elem_slot, dst_base, elem_off));
        copy_step.insts.push(Inst::call(
            Value::None,
            format!("{RT_EVAC_PREFIX}{}", shape.elem_key),
            SmallVec::from_slice(&[cw, elem_slot, lo, bm, delta]),
        ));
    } else {
        let mut stw = Inst::new(Opcode::Store, Value::None, dst_base, ci);
        stw.c = cw;
        copy_step.insts.push(stw);
    }
    copy_step.insts.push(Inst::new(Opcode::Add, ci2, ci, Value::Imm(1)));
    copy_step.term = Term::branch("copy_lp");

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, keep, check_hi, check_bm, forwarded, copy, copy_lp, copy_step, done];
    f
}
