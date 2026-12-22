//! Platform C FFI ABI (choices.md C21: SysV x86-64, AAPCS64, RISC-V LP64D)
//! and Closure ABI (choices.md C22: `closure%entry%k`, `call%indirect`,
//! `OpFuncAddr`, `OpCallIndirect`).

use hi_base::{DetHashMap, det_map};
use hi_kernel::ast::{ModuleData, Term as CoreTerm, TermKind as CoreKind};
use smallvec::SmallVec;

use crate::regfile::*;
use crate::types::{
    Block, CConv, Class, Function, Inst, MirError, Opcode, Signature, Target, Term, Value,
};

/// C ABI type descriptor for FFI marshaling and struct classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CType {
    Void,
    Bool,
    Int { bits: u8, signed: bool },
    Float64,
    Pointer,
    Struct { fields: Vec<CType> },
}

/// How a single C argument is passed in MIR words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CArgKind {
    /// Single scalar word.
    Scalar,
    /// Struct passed by value as packed 64-bit layout words.
    Words,
    /// Struct passed field-by-field (AAPCS64 HFA, RISC-V FP struct convention).
    Fields,
    /// Struct passed by hidden reference to a copy.
    ByRef,
}

/// How a C return value is received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CResultKind {
    Void,
    Scalar,
    /// Struct returned across multiple registers (stored into `ret_buf`).
    Regs,
    /// Struct returned via caller-allocated hidden sret pointer.
    Memory,
}

/// Complete C call placement plan for a foreign function or C callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CCallPlan {
    pub target: Target,
    pub sig: Signature,
    pub args: Vec<(CArgKind, usize)>, // (kind, first_ir_word)
    pub result: CResultKind,
    pub sret_word: i32,
}

/// Returns `(byte_size, alignment)` of a [`CType`].
pub fn c_type_size_align(ty: &CType) -> (usize, usize) {
    match ty {
        CType::Void => (0, 1),
        CType::Bool => (1, 1),
        CType::Int { bits, .. } => {
            let b = ((*bits as usize) / 8).clamp(1, 8);
            (b, b)
        }
        CType::Float64 | CType::Pointer => (8, 8),
        CType::Struct { fields } => {
            let mut off = 0usize;
            let mut max_align = 1usize;
            for f in fields {
                let (sz, al) = c_type_size_align(f);
                max_align = max_align.max(al);
                off = off.div_ceil(al) * al;
                off += sz;
            }
            let total = off.div_ceil(max_align) * max_align;
            (total, max_align)
        }
    }
}

/// Returns field byte offsets for a C struct.
pub fn c_struct_layout(fields: &[CType]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(fields.len());
    let mut off = 0usize;
    let mut max_align = 1usize;
    for f in fields {
        let (sz, al) = c_type_size_align(f);
        max_align = max_align.max(al);
        off = off.div_ceil(al) * al;
        offsets.push(off);
        off += sz;
    }
    let total = off.div_ceil(max_align) * max_align;
    (offsets, total)
}

/// Classifies an x86-64 SysV struct `<= 16` bytes into 1 or 2 eightbyte classes (`Class::Float` iff SSE-only).
fn x86_classify_struct(fields: &[CType]) -> Option<Vec<Class>> {
    let (offsets, size) = c_struct_layout(fields);
    if size == 0 || size > 16 {
        return None;
    }
    let n_eb = size.div_ceil(8);
    let mut classes = vec![Class::Float; n_eb];
    let mut touched = vec![false; n_eb];
    for (f, &off) in fields.iter().zip(&offsets) {
        let eb = off / 8;
        touched[eb] = true;
        if !matches!(f, CType::Float64) {
            classes[eb] = Class::Int;
        }
    }
    for i in 0..n_eb {
        if !touched[i] {
            classes[i] = Class::Int;
        }
    }
    Some(classes)
}

/// Checks if a C struct is an AAPCS64 Homogeneous Floating-point Aggregate (1..=4 doubles).
fn is_hfa_f64(fields: &[CType]) -> bool {
    !fields.is_empty()
        && fields.len() <= 4
        && fields.iter().all(|f| matches!(f, CType::Float64))
}

/// Plans a full C ABI call (`params`, `result`, `variadic_from`, `symbol`) for `target`,
/// handling scalar args, C structs, hidden sret, x86-64 `AL` vector count, AAPCS64 HFA,
/// and RISC-V LP64D FP-to-GPR spillover (including variadic doubles in GPRs)!
pub fn plan_c_call(
    target: Target,
    params: &[CType],
    result: &CType,
    variadic_from: Option<usize>,
    symbol: &str,
) -> CCallPlan {
    let (int_regs, fp_regs): (&[u32], &[u32]) = match target {
        Target::X86_64 => (
            &[X86_RDI, X86_RSI, X86_RDX, X86_RCX, X86_R8, X86_R9],
            &[
                X86_XMM0,
                X86_XMM0 + 1,
                X86_XMM0 + 2,
                X86_XMM0 + 3,
                X86_XMM0 + 4,
                X86_XMM0 + 5,
                X86_XMM0 + 6,
                X86_XMM0 + 7,
            ],
        ),
        Target::AArch64 => (
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &[32, 33, 34, 35, 36, 37, 38, 39],
        ),
        Target::RiscV64 => (
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &[42, 43, 44, 45, 46, 47, 48, 49],
        ),
        _ => (&[], &[]),
    };

    let mut ir_params: Vec<Class> = Vec::new();
    let mut locs: Vec<i32> = Vec::new();
    let mut ii = 0usize;
    let mut fi = 0usize;
    let mut stack = 0i32;

    // 1. Classify return value first (hidden sret consumes first int reg on x86-64 / RV64, or x8 on AArch64).
    let mut results = Vec::new();
    let mut ret_buf = -1i32;
    let mut sret_word = -1i32;
    let res_kind = match result {
        CType::Void => CResultKind::Void,
        CType::Float64 => {
            results.push(match target {
                Target::X86_64 => X86_XMM0 as i32,
                Target::AArch64 => ARM_V0 as i32,
                Target::RiscV64 => (RISCV_F0 + 10) as i32,
                _ => 0,
            });
            CResultKind::Scalar
        }
        CType::Bool | CType::Int { .. } | CType::Pointer => {
            results.push(match target {
                Target::X86_64 => X86_RAX as i32,
                Target::AArch64 => ARM_X0 as i32,
                Target::RiscV64 => RISCV_A0 as i32,
                _ => 0,
            });
            CResultKind::Scalar
        }
        CType::Struct { fields } => {
            let (_, size) = c_struct_layout(fields);
            match target {
                Target::X86_64 => {
                    if let Some(ebs) = x86_classify_struct(fields) {
                        let (mut ri, mut rf) = (0usize, 0usize);
                        let irets = [X86_RAX as i32, X86_RDX as i32];
                        let frets = [X86_XMM0 as i32, (X86_XMM0 + 1) as i32];
                        for c in ebs {
                            if c == Class::Float {
                                results.push(frets[rf]);
                                rf += 1;
                            } else {
                                results.push(irets[ri]);
                                ri += 1;
                            }
                        }
                        ret_buf = 0; // caller passes buffer as hidden word 0
                        ir_params.push(Class::Int);
                        locs.push(-1); // placeholder updated below if needed
                        CResultKind::Regs
                    } else {
                        // MEMORY return: hidden sret in RDI!
                        sret_word = 0;
                        ir_params.push(Class::Int);
                        locs.push(int_regs[0] as i32);
                        ii = 1;
                        CResultKind::Memory
                    }
                }
                Target::AArch64 => {
                    if is_hfa_f64(fields) {
                        for k in 0..fields.len() {
                            results.push((ARM_V0 as i32) + k as i32);
                        }
                        CResultKind::Regs
                    } else if size <= 16 {
                        let nw = size.div_ceil(8).max(1);
                        for k in 0..nw {
                            results.push((ARM_X0 as i32) + k as i32);
                        }
                        CResultKind::Regs
                    } else {
                        // AAPCS64 indirect result in x8 (reg 8).
                        sret_word = 0;
                        ir_params.push(Class::Int);
                        locs.push(8);
                        CResultKind::Memory
                    }
                }
                Target::RiscV64 => {
                    if fields.len() == 1 && matches!(fields[0], CType::Float64) {
                        results.push((RISCV_F0 + 10) as i32);
                        CResultKind::Regs
                    } else if fields.len() == 2
                        && matches!(fields[0], CType::Float64)
                        && matches!(fields[1], CType::Float64)
                    {
                        results.push((RISCV_F0 + 10) as i32);
                        results.push((RISCV_F0 + 11) as i32);
                        CResultKind::Regs
                    } else if fields.len() == 2
                        && (matches!(fields[0], CType::Float64)
                            != matches!(fields[1], CType::Float64))
                    {
                        // Hardware FP convention: 1 float in fa0 + 1 int in a0!
                        if matches!(fields[0], CType::Float64) {
                            results.push((RISCV_F0 + 10) as i32);
                            results.push(RISCV_A0 as i32);
                        } else {
                            results.push(RISCV_A0 as i32);
                            results.push((RISCV_F0 + 10) as i32);
                        }
                        CResultKind::Regs
                    } else if size <= 16 {
                        let nw = size.div_ceil(8).max(1);
                        for k in 0..nw {
                            results.push((RISCV_A0 as i32) + k as i32);
                        }
                        CResultKind::Regs
                    } else {
                        sret_word = 0;
                        ir_params.push(Class::Int);
                        locs.push(int_regs[0] as i32);
                        ii = 1;
                        CResultKind::Memory
                    }
                }
                _ => CResultKind::Scalar,
            }
        }
    };

    // 2. Place each C argument according to target ABI rules.
    let mut arg_plans = Vec::with_capacity(params.len());
    for (pi, ty) in params.iter().enumerate() {
        let is_vararg = variadic_from.is_some_and(|vf| pi >= vf);
        let first = ir_params.len();
        match ty {
            CType::Float64 => {
                // On RISC-V LP64D, variadic floats and floats past fa7 spill into GPRs (`a0..a7`) before stack!
                if target == Target::RiscV64 && (is_vararg || fi >= fp_regs.len()) {
                    ir_params.push(Class::Int);
                    if ii < int_regs.len() {
                        locs.push(int_regs[ii] as i32);
                        ii += 1;
                    } else {
                        locs.push(-1 - stack);
                        stack += 1;
                    }
                } else if fi < fp_regs.len() {
                    ir_params.push(Class::Float);
                    locs.push(fp_regs[fi] as i32);
                    fi += 1;
                } else {
                    ir_params.push(Class::Float);
                    locs.push(-1 - stack);
                    stack += 1;
                }
                arg_plans.push((CArgKind::Scalar, first));
            }
            CType::Void | CType::Bool | CType::Int { .. } | CType::Pointer => {
                ir_params.push(Class::Int);
                if ii < int_regs.len() {
                    locs.push(int_regs[ii] as i32);
                    ii += 1;
                } else {
                    locs.push(-1 - stack);
                    stack += 1;
                }
                arg_plans.push((CArgKind::Scalar, first));
            }
            CType::Struct { fields } => {
                let (_, size) = c_struct_layout(fields);
                let nw = size.div_ceil(8).max(1);
                match target {
                    Target::X86_64 => {
                        if let Some(ebs) = x86_classify_struct(fields) {
                            let need_i = ebs.iter().filter(|&&c| c == Class::Int).count();
                            let need_f = ebs.iter().filter(|&&c| c == Class::Float).count();
                            if ii + need_i <= int_regs.len() && fi + need_f <= fp_regs.len() {
                                for c in ebs {
                                    ir_params.push(c);
                                    if c == Class::Float {
                                        locs.push(fp_regs[fi] as i32);
                                        fi += 1;
                                    } else {
                                        locs.push(int_regs[ii] as i32);
                                        ii += 1;
                                    }
                                }
                            } else {
                                for c in ebs {
                                    ir_params.push(c);
                                    locs.push(-1 - stack);
                                    stack += 1;
                                }
                            }
                            arg_plans.push((CArgKind::Words, first));
                        } else {
                            // MEMORY (>16B) on stack
                            for _ in 0..nw {
                                ir_params.push(Class::Int);
                                locs.push(-1 - stack);
                                stack += 1;
                            }
                            arg_plans.push((CArgKind::Words, first));
                        }
                    }
                    Target::AArch64 => {
                        if is_hfa_f64(fields) {
                            if fi + fields.len() <= fp_regs.len() {
                                for _ in 0..fields.len() {
                                    ir_params.push(Class::Float);
                                    locs.push(fp_regs[fi] as i32);
                                    fi += 1;
                                }
                            } else {
                                fi = fp_regs.len();
                                for _ in 0..fields.len() {
                                    ir_params.push(Class::Float);
                                    locs.push(-1 - stack);
                                    stack += 1;
                                }
                            }
                            arg_plans.push((CArgKind::Fields, first));
                        } else if size <= 16 {
                            if ii + nw <= int_regs.len() {
                                for _ in 0..nw {
                                    ir_params.push(Class::Int);
                                    locs.push(int_regs[ii] as i32);
                                    ii += 1;
                                }
                            } else {
                                ii = int_regs.len();
                                for _ in 0..nw {
                                    ir_params.push(Class::Int);
                                    locs.push(-1 - stack);
                                    stack += 1;
                                }
                            }
                            arg_plans.push((CArgKind::Words, first));
                        } else {
                            // >16B passed by reference
                            ir_params.push(Class::Int);
                            if ii < int_regs.len() {
                                locs.push(int_regs[ii] as i32);
                                ii += 1;
                            } else {
                                locs.push(-1 - stack);
                                stack += 1;
                            }
                            arg_plans.push((CArgKind::ByRef, first));
                        }
                    }
                    Target::RiscV64 => {
                        // Hardware FP convention for 1-2 field structs containing doubles (unless variadic)
                        let rv_fp_ok = !is_vararg
                            && fields.len() <= 2
                            && fields.iter().any(|f| matches!(f, CType::Float64))
                            && fields
                                .iter()
                                .all(|f| matches!(f, CType::Float64 | CType::Int { .. } | CType::Pointer | CType::Bool));
                        if rv_fp_ok {
                            let need_f = fields.iter().filter(|f| matches!(f, CType::Float64)).count();
                            let need_i = fields.len() - need_f;
                            if fi + need_f <= fp_regs.len() && ii + need_i <= int_regs.len() {
                                for f in fields {
                                    if matches!(f, CType::Float64) {
                                        ir_params.push(Class::Float);
                                        locs.push(fp_regs[fi] as i32);
                                        fi += 1;
                                    } else {
                                        ir_params.push(Class::Int);
                                        locs.push(int_regs[ii] as i32);
                                        ii += 1;
                                    }
                                }
                                arg_plans.push((CArgKind::Fields, first));
                                continue;
                            }
                        }
                        if size <= 16 {
                            // Pass as words in `a` regs, spilling remainder to stack!
                            for _ in 0..nw {
                                ir_params.push(Class::Int);
                                if ii < int_regs.len() {
                                    locs.push(int_regs[ii] as i32);
                                    ii += 1;
                                } else {
                                    locs.push(-1 - stack);
                                    stack += 1;
                                }
                            }
                            arg_plans.push((CArgKind::Words, first));
                        } else {
                            // >16B passed by reference
                            ir_params.push(Class::Int);
                            if ii < int_regs.len() {
                                locs.push(int_regs[ii] as i32);
                                ii += 1;
                            } else {
                                locs.push(-1 - stack);
                                stack += 1;
                            }
                            arg_plans.push((CArgKind::ByRef, first));
                        }
                    }
                    _ => {
                        ir_params.push(Class::Int);
                        locs.push(-1 - stack);
                        stack += 1;
                        arg_plans.push((CArgKind::ByRef, first));
                    }
                }
            }
        }
    }

    let vector_args = if target == Target::X86_64 && variadic_from.is_some() {
        fi as i32
    } else {
        -1
    };
    let result_class = if matches!(result, CType::Float64) {
        Class::Float
    } else {
        Class::Int
    };

    CCallPlan {
        target,
        sig: Signature {
            params: ir_params,
            result: result_class,
            c: Some(CConv {
                locs,
                stack,
                results,
                ret_buf,
                vector_args,
                symbol: symbol.to_owned(),
            }),
        },
        args: arg_plans,
        result: res_kind,
        sret_word,
    }
}

/// Maps a CORE type term to its [`CType`] for `@[extern("c")]` / `@[export("c")]`.
pub fn core_term_to_ctype(mut t: Option<&CoreTerm>, structs: &DetHashMap<String, Vec<CType>>) -> CType {
    while let Some(term) = t {
        match term.kind {
            CoreKind::Computation | CoreKind::GradeAnn | CoreKind::Mult | CoreKind::Refine => {
                t = term.args.first();
            }
            CoreKind::Unit => return CType::Void,
            CoreKind::Con => {
                return match term.name.as_str() {
                    "Unit" | "Void" => CType::Void,
                    "Bool" => CType::Bool,
                    "Float" | "Float64" => CType::Float64,
                    "Int8" => CType::Int { bits: 8, signed: true },
                    "UInt8" | "Byte" => CType::Int { bits: 8, signed: false },
                    "Int16" => CType::Int { bits: 16, signed: true },
                    "UInt16" => CType::Int { bits: 16, signed: false },
                    "Int32" => CType::Int { bits: 32, signed: true },
                    "UInt32" => CType::Int { bits: 32, signed: false },
                    "Int" | "Nat" | "Int64" => CType::Int { bits: 64, signed: true },
                    "UInt64" => CType::Int { bits: 64, signed: false },
                    "Ptr" | "String" | "CStr" | "CString" => CType::Pointer,
                    other => {
                        if let Some(fields) = structs.get(other) {
                            CType::Struct {
                                fields: fields.clone(),
                            }
                        } else {
                            CType::Int { bits: 64, signed: true }
                        }
                    }
                };
            }
            _ => return CType::Int { bits: 64, signed: true },
        }
    }
    CType::Int { bits: 64, signed: true }
}

/// Discovered C FFI imports (`decl_name -> (ir_target, plan)`) and exports (`decl_name -> c_sym`).
pub type ModuleCFfiPlan = (
    DetHashMap<String, (String, CCallPlan)>,
    DetHashMap<String, String>,
);

/// Discovers all `@[extern("c", ...)]` foreign declarations and `@[export("c", ...)]`
/// exports in `md`, returning `(external_sigs, c_exports_map)`.
pub fn plan_module_c_ffi(md: &ModuleData, target: Target) -> Result<ModuleCFfiPlan, MirError> {
    // Collect `@[repr(c)]` struct definitions if any.
    let mut structs: DetHashMap<String, Vec<CType>> = det_map();
    for d in &md.decls {
        if d.kind == "data" && d.ctors.len() == 1 {
            let mut fields = Vec::new();
            let mut cur = d.ctors[0].ty.as_deref();
            while let Some(t) = cur {
                if t.kind == CoreKind::Pi && !t.binds.is_empty() && !t.args.is_empty() {
                    for b in &t.binds {
                        if b.mult != hi_base::Mult::Erased && !b.implicit && !b.instance {
                            fields.push(core_term_to_ctype(b.ty.as_deref(), &structs));
                        }
                    }
                    cur = t.args.first();
                } else {
                    break;
                }
            }
            if !fields.is_empty() {
                structs.insert(d.name.clone(), fields);
            }
        }
    }

    let mut externs: DetHashMap<String, (String, CCallPlan)> = det_map();
    let mut exports: DetHashMap<String, String> = det_map();

    for d in &md.decls {
        if let Some(args) = d.attr_args("export")
            && args.first().is_some_and(|a| a.eq_ignore_ascii_case("c"))
        {
            let sym = args
                .get(1)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| d.name.clone());
            exports.insert(d.name.clone(), sym);
        }
        if let Some(args) = d.attr_args("extern")
            && args.first().is_some_and(|a| a.eq_ignore_ascii_case("c"))
        {
            let sym = args
                .get(1)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| d.name.clone());
            let variadic_from = d
                .attr_args("variadic")
                .and_then(|va| va.first().and_then(|s| s.parse::<usize>().ok()));
            let params: Vec<CType> = d
                .params
                .iter()
                .map(|p| core_term_to_ctype(p.ty.as_deref(), &structs))
                .collect();
            let result = core_term_to_ctype(d.result.as_deref(), &structs);
            let plan = plan_c_call(target, &params, &result, variadic_from, &sym);
            let ir_target = format!("{}$ffi", d.name);
            externs.insert(d.name.clone(), (ir_target, plan));
        }
    }
    Ok((externs, exports))
}

/// Builds a C-callable wrapper function (`sym` or `worker$c`) adapting the C ABI
/// to call internal HILANG `worker`.
pub fn build_c_export_wrapper(
    export_name: &str,
    worker: &str,
    params: &[Class],
    result: Class,
    target: Target,
) -> Function {
    let ctypes: Vec<CType> = params
        .iter()
        .map(|&c| {
            if c == Class::Float {
                CType::Float64
            } else {
                CType::Int { bits: 64, signed: true }
            }
        })
        .collect();
    let res_ct = if result == Class::Float {
        CType::Float64
    } else {
        CType::Int { bits: 64, signed: true }
    };
    let mut plan = plan_c_call(target, &ctypes, &res_ct, None, "");
    if let Some(cc) = plan.sig.c.as_mut() {
        cc.symbol.clear(); // C-callable callback/export has empty CConv::symbol
    }

    let mut entry = Block::new("entry");
    let mut args = SmallVec::with_capacity(params.len());
    for i in 0..params.len() {
        let v = Value::VReg(i as u32);
        entry
            .insts
            .push(Inst::new(Opcode::LoadParam, v, Value::None, Value::Imm(i as u64)));
        args.push(v);
    }
    let res = Value::VReg(params.len() as u32);
    entry.insts.push(Inst::call(res, worker, args));
    entry.term = Term::ret(res);

    Function {
        name: export_name.to_owned(),
        params: params.to_vec(),
        result,
        c: plan.sig.c,
        blocks: vec![entry],
        ..Function::default()
    }
}

/// C22 Closure ABI: builds `closure%entry%k(env, a0..ak-1)` or indirect thunk
/// unpacking closure record `[code_ptr, captures...]` and dispatching via `OpCallIndirect`.
pub fn build_closure_indirect_caller(arity: usize) -> Function {
    let name = format!("call%indirect%{arity}");
    let mut params = vec![Class::Int; arity + 1]; // arg 0 = closure ptr, args 1.. = call args
    params[0] = Class::Int;

    let mut entry = Block::new("entry");
    let clo = Value::VReg(0);
    entry
        .insts
        .push(Inst::new(Opcode::LoadParam, clo, Value::None, Value::Imm(0)));
    let mut call_args = SmallVec::with_capacity(arity + 1);
    call_args.push(clo);
    for i in 0..arity {
        let v = Value::VReg((i + 1) as u32);
        entry.insts.push(Inst::new(
            Opcode::LoadParam,
            v,
            Value::None,
            Value::Imm((i + 1) as u64),
        ));
        call_args.push(v);
    }
    let code_ptr = Value::VReg((arity + 1) as u32);
    let res = Value::VReg((arity + 2) as u32);
    entry
        .insts
        .push(Inst::new(Opcode::Load, code_ptr, clo, Value::Imm(0)));
    let sig = Signature {
        params: params.clone(),
        result: Class::Int,
        c: None,
    };
    entry.insts.push(Inst {
        op: Opcode::CallIndirect,
        dst: res,
        a: code_ptr,
        target: sig.to_sig_text(),
        args: call_args,
        ..Inst::default()
    });
    entry.term = Term::ret(res);

    Function {
        name,
        params,
        result: Class::Int,
        blocks: vec![entry],
        ..Function::default()
    }
}
