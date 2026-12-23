//! Standard I/O, buffered stdout (`hi%out`, `hi%flush`, `hi%outlock`),
//! string/integer runtime functions (`hi%write_int`, `hi%str_concat`,
//! `hi%parse_int`, `__hi_pow`, `hi%writeInt`, `hi%writeChar`, `hi%readAll`),
//! `std::os` runtime helpers (`hi%open`, `hi%put`, `hi%stat`, `hi%unlink`,
//! `hi%readDir`, `hi%args`, `hi%environ`, `hi%clock`, `hi%sleep`), and the
//! C18 entry ABI (`EntryShape`, `entry_of`, `check_entry_shape`, `build_entry_wrapper`).

use hi_base::{DetHashMap, det_map};
use hi_kernel::ast::{CompOp, Decl, Formula, LogicOp, ModuleData, Term as CoreTerm, TermKind as CoreKind};
use smallvec::SmallVec;

use crate::types::{
    ARGUMENT_EXIT_CODE, ATOMIC_CAS, ATOMIC_SET, Block, Class, Cond, Facts, Function, Inst,
    MirError, OVERFLOW_EXIT_CODE, Opcode, PhiArg, RodataPool, TRAP_EXIT_CODE, Target, Term, Value,
};

pub const STDOUT_BUFFER: &str = "hi%stdout";
pub const DIGITS_BUFFER: &str = "hi%digits";
pub const OUTPUT_LOCK: &str = "hi%outlock";
pub const STDOUT_CAPACITY: usize = 1 << 16;
pub const IO_ERROR_EXIT_CODE: u64 = 77;

pub const RT_PARSE_INT: &str = "hi%parse_int";
pub const RT_WRITE_INT: &str = "hi%write_int";
pub const RT_WRITE_INT_IO: &str = "hi%writeInt";
pub const RT_WRITE_CHAR: &str = "hi%writeChar";
pub const RT_STR_EQ: &str = "hi%str_eq";
pub const RT_STR_CONCAT: &str = "hi%str_concat";
pub const RT_OUT: &str = "hi%out";
pub const RT_WRITE_ALL: &str = "hi%writeAll";
pub const RT_FLUSH: &str = "hi%flush";
pub const RT_LOCK: &str = "hi%lock";
pub const RT_UNLOCK: &str = "hi%unlock";
pub const RT_READ_ALL: &str = "hi%readAll";
pub const RT_OPEN: &str = "hi%open";
pub const RT_PUT: &str = "hi%put";
pub const RT_STAT: &str = "hi%stat";
pub const RT_UNLINK: &str = "hi%unlink";
pub const RT_READ_DIR: &str = "hi%readDir";
pub const RT_ARGS: &str = "hi%args";
pub const RT_ENVIRON: &str = "hi%environ";
pub const RT_CLOCK: &str = "hi%clock";
pub const RT_SLEEP: &str = "hi%sleep";
pub const POW_WORKER: &str = "__hi_pow";

// ---------------------------------------------------------------------------
// C18 Entry Shape & Refinement Checker (`entry_of`, `check_entry_shape`)
// ---------------------------------------------------------------------------

/// Linear 128-bit refinement formula compiled for the C18 entry wrapper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryFormula {
    pub kind: LogicOp,
    pub args: Vec<EntryFormula>,
    pub terms: Vec<(usize, i64)>,
    pub k: i128,
    pub comp: CompOp,
}

/// Describes how a HILANG entry function receives command-line arguments and
/// maps its return value to an OS exit status (choices.md C18).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EntryShape {
    /// For Int/Nat parameter entries: `false` = `Int`, `true` = `Nat`.
    pub ints: Vec<bool>,
    /// `"array"` for single `Array String`, `"list"` for single `List String`, or `""`.
    pub args: String,
    pub nil_ctor: String,
    pub cons_ctor: String,
    /// Quantifier-free linear 128-bit refinement predicates checked on parsed Int/Nat args.
    pub checks: Vec<EntryFormula>,
    /// `""` (word status), `"zero"` (Unit/pointer exits 0), or `"result"` (`Result e a`).
    pub result: String,
    pub ok_ctor: String,
    pub err_ctor: String,
    pub ok_word: bool,
    /// `"string"`, `"word"`, or `""`.
    pub err_kind: String,
    /// eBPF context type name if targeting `Target::Bpf`.
    pub context: String,
}

fn unwrap_type(mut t: Option<&CoreTerm>) -> Option<&CoreTerm> {
    while let Some(term) = t {
        match term.kind {
            CoreKind::Computation | CoreKind::GradeAnn | CoreKind::Mult => {
                t = term.args.first();
            }
            _ => return Some(term),
        }
    }
    None
}

fn is_status_word_type(t: Option<&CoreTerm>, md: &ModuleData) -> bool {
    let Some(t) = unwrap_type(t) else {
        return true;
    };
    match t.kind {
        CoreKind::Refine => is_status_word_type(t.args.first(), md),
        CoreKind::Con => {
            if matches!(t.name.as_str(), "Int" | "Nat" | "Bool" | "Char" | "Float") {
                return true;
            }
            if t.name == "Unit" || t.name == "String" || t.name == "Array" || t.name == "List" {
                return false;
            }
            // Enum data types (all nullary constructors) carry their tag word as status.
            md.decls.iter().any(|d| {
                d.kind == "data"
                    && d.name == t.name
                    && !d.ctors.is_empty()
                    && d.ctors.iter().all(|c| {
                        c.ty.as_deref()
                            .is_none_or(|ty| !matches!(ty.kind, CoreKind::Pi))
                    })
            })
        }
        CoreKind::Unit => false,
        _ => false,
    }
}

fn compile_entry_formula(
    f: &Formula,
    binder: &str,
    self_idx: usize,
    arg_map: &DetHashMap<String, usize>,
) -> Result<EntryFormula, MirError> {
    match f.kind {
        LogicOp::True | LogicOp::False => Ok(EntryFormula {
            kind: f.kind,
            args: Vec::new(),
            terms: Vec::new(),
            k: 0,
            comp: CompOp::Eq,
        }),
        LogicOp::And | LogicOp::Or | LogicOp::Not => {
            let mut args = Vec::with_capacity(f.args.len());
            for sub in &f.args {
                args.push(compile_entry_formula(sub, binder, self_idx, arg_map)?);
            }
            Ok(EntryFormula {
                kind: f.kind,
                args,
                terms: Vec::new(),
                k: 0,
                comp: CompOp::Eq,
            })
        }
        LogicOp::Atom => {
            let mut coeffs: DetHashMap<usize, i128> = det_map();
            let mut k: i128 = 0;
            let mut add_side = |expr: Option<&hi_kernel::ast::LinExpr>, sign: i128| -> Result<(), MirError> {
                let Some(l) = expr else {
                    return Ok(());
                };
                if !l.terms.is_empty() {
                    return Err(MirError::msg(
                        "entry refinement must be linear over Int/Nat arguments",
                    ));
                }
                k += (l.const_val as i128) * sign;
                for (name, &c) in &l.coeff {
                    if c == 0 {
                        continue;
                    }
                    let idx = if name == binder {
                        self_idx
                    } else if let Some(&i) = arg_map.get(name) {
                        i
                    } else {
                        return Err(MirError::msg(format!(
                            "entry refinement names {name:?}, which is not an Int/Nat parameter"
                        )));
                    };
                    *coeffs.entry(idx).or_insert(0) += (c as i128) * sign;
                }
                Ok(())
            };
            add_side(f.left.as_ref(), 1)?;
            add_side(f.right.as_ref(), -1)?;
            let mut terms: Vec<(usize, i64)> = Vec::new();
            let mut bound: u128 = k.unsigned_abs();
            for (idx, c) in coeffs {
                if c == 0 {
                    continue;
                }
                let c64 = i64::try_from(c).map_err(|_| {
                    MirError::msg("entry refinement coefficient exceeds 64-bit signed range")
                })?;
                bound = bound.saturating_add(c.unsigned_abs().saturating_mul(1u128 << 63));
                terms.push((idx, c64));
            }
            if bound >= (1u128 << 127) {
                return Err(MirError::msg(
                    "entry refinement linear expression exceeds 128-bit range",
                ));
            }
            terms.sort_by_key(|&(i, _)| i);
            Ok(EntryFormula {
                kind: LogicOp::Atom,
                args: Vec::new(),
                terms,
                k,
                comp: f.comp,
            })
        }
        _ => Err(MirError::msg(
            "entry refinement must be quantifier-free",
        )),
    }
}

fn unwrap_type_app(t: Option<&CoreTerm>) -> Option<(&str, Vec<&CoreTerm>)> {
    let mut cur = unwrap_type(t)?;
    let mut rev_args = Vec::new();
    loop {
        match cur.kind {
            CoreKind::App => {
                if cur.args.is_empty() {
                    return None;
                }
                for arg in cur.args[1..].iter().rev() {
                    rev_args.push(arg);
                }
                cur = unwrap_type(cur.args.first())?;
            }
            CoreKind::Con => {
                let mut args: Vec<&CoreTerm> = cur.args.iter().collect();
                rev_args.reverse();
                args.extend(rev_args);
                return Some((cur.name.as_str(), args));
            }
            _ => return None,
        }
    }
}

/// Computes the C18 [`EntryShape`] of entry declaration `d` in `md`.
pub fn entry_of(md: &ModuleData, d: &Decl, target: Target) -> Result<EntryShape, MirError> {
    let mut shape = EntryShape::default();

    if target == Target::Bpf
        && d.params.len() == 1
        && let Some((ty_name, ty_args)) = unwrap_type_app(d.params[0].ty.as_deref())
        && ty_args.is_empty()
        && {
            let base = ty_name.rsplit("::").next().unwrap_or(ty_name);
            ty_name.starts_with("std::bpf::")
                || matches!(
                    base,
                    "XdpCtx" | "XdpMd" | "SkBuff" | "SkbCtx" | "PtRegs" | "KprobeCtx"
                        | "TraceCtx" | "TracepointCtx"
                )
        }
    {
        shape.context = ty_name.to_owned();
        return Ok(shape);
    }

    // Check for single `Array String` or `List String` argument (pre- or post-monomorphization).
    if d.params.len() == 1
        && let Some((ty_name, ty_args)) = unwrap_type_app(d.params[0].ty.as_deref())
    {
        let ty_base = ty_name.rsplit("::").next().unwrap_or(ty_name);
        let arg_is_string = ty_args.len() == 1
            && unwrap_type(ty_args.first().copied()).is_some_and(|e| {
                e.kind == CoreKind::Con && (e.name == "String" || e.name.ends_with("::String"))
            });
        let is_array_str = (ty_base == "Array" && arg_is_string)
            || (matches!(ty_base, "Array%String" | "Array$String") && ty_args.is_empty());
        let is_list_str = (ty_base == "List" && arg_is_string)
            || (matches!(ty_base, "List%String" | "List$String") && ty_args.is_empty());
        if is_array_str {
            shape.args = "array".to_owned();
        } else if is_list_str {
            shape.args = "list".to_owned();
            if let Some(list_decl) = md.decls.iter().find(|dd| {
                dd.kind == "data" && {
                    let db = dd.name.rsplit("::").next().unwrap_or(&dd.name);
                    matches!(db, "List" | "List%String" | "List$String")
                }
            }) {
                for c in &list_decl.ctors {
                    let cb = c.name.rsplit("::").next().unwrap_or(&c.name);
                    if cb == "Nil" || cb.starts_with("Nil%") || cb.starts_with("Nil$") {
                        shape.nil_ctor = c.name.clone();
                    } else if cb == "Cons" || cb.starts_with("Cons%") || cb.starts_with("Cons$") {
                        shape.cons_ctor = c.name.clone();
                    }
                }
            }
            if shape.nil_ctor.is_empty() {
                shape.nil_ctor = "Nil".to_owned();
            }
            if shape.cons_ctor.is_empty() {
                shape.cons_ctor = "Cons".to_owned();
            }
        }
    }

    if shape.args.is_empty() {
        let mut arg_map: DetHashMap<String, usize> = det_map();
        for (i, p) in d.params.iter().enumerate() {
            if !p.name.is_empty() {
                arg_map.insert(p.name.clone(), i);
            }
        }
        for (i, p) in d.params.iter().enumerate() {
            let ty = unwrap_type(p.ty.as_deref());
            match ty {
                None => shape.ints.push(false),
                Some(t) if t.kind == CoreKind::Con && t.name == "Int" => shape.ints.push(false),
                Some(t) if t.kind == CoreKind::Con && t.name == "Nat" => shape.ints.push(true),
                Some(t) if t.kind == CoreKind::Refine => {
                    let base = unwrap_type(t.args.first());
                    let is_nat = match base {
                        Some(b) if b.kind == CoreKind::Con && b.name == "Nat" => true,
                        Some(b) if b.kind == CoreKind::Con && b.name == "Int" => false,
                        None => false,
                        Some(other) => {
                            return Err(MirError::msg(format!(
                                "backend: entry parameter {:?} has unsupported refined base type {}",
                                p.name, other.name
                            )));
                        }
                    };
                    shape.ints.push(is_nat);
                    if let Some(form) = t.formula.as_ref() {
                        let binder = t
                            .binds
                            .first()
                            .map(|b| b.name.as_str())
                            .filter(|s| !s.is_empty())
                            .or_else(|| (!t.name.is_empty()).then_some(t.name.as_str()))
                            .unwrap_or(&p.name);
                        shape
                            .checks
                            .push(compile_entry_formula(form, binder, i, &arg_map)?);
                    }
                }
                Some(other) => {
                    return Err(MirError::msg(format!(
                        "backend: entry parameter {:?} has unsupported type {:?}",
                        p.name, other.name
                    )));
                }
            }
        }
    }

    // Result shape: `Result e a`, status word, or `"zero"` (Unit / heap pointer).
    let res_ty = unwrap_type(d.result.as_deref());
    if let Some(rt) = res_ty
        && rt.kind == CoreKind::Con
        && rt.name == "Result"
        && rt.args.len() == 2
    {
        shape.result = "result".to_owned();
        shape.ok_ctor = "Ok".to_owned();
        shape.err_ctor = "Err".to_owned();
        if let Some(rdecl) = md.decls.iter().find(|dd| dd.kind == "data" && dd.name == "Result") {
            for c in &rdecl.ctors {
                if c.name == "Ok" || c.name.ends_with("::Ok") {
                    shape.ok_ctor = c.name.clone();
                } else if c.name == "Err" || c.name.ends_with("::Err") {
                    shape.err_ctor = c.name.clone();
                }
            }
        }
        let err_ty = unwrap_type(rt.args.first());
        let ok_ty = unwrap_type(rt.args.get(1));
        shape.ok_word = ok_ty.is_some_and(|t| {
            t.kind == CoreKind::Con && matches!(t.name.as_str(), "Int" | "Nat")
        });
        shape.err_kind = match err_ty {
            Some(t) if t.kind == CoreKind::Con && t.name == "String" => "string".to_owned(),
            Some(t) if t.kind == CoreKind::Con && matches!(t.name.as_str(), "Int" | "Nat") => {
                "word".to_owned()
            }
            _ => String::new(),
        };
    } else if !is_status_word_type(res_ty, md) {
        shape.result = "zero".to_owned();
    }

    Ok(shape)
}

/// Validates that entry declaration `d` conforms to the C18 entry ABI.
pub fn check_entry_shape(md: &ModuleData, d: &Decl, target: Target) -> Result<EntryShape, MirError> {
    entry_of(md, d, target)
}

/// Builds the full C18 entry wrapper for `d`, calling `worker`.
/// Handles:
/// - `Int`/`Nat` parsing via `hi%parse_int`, `Nat >= 0` check, and 128-bit linear refinement checks
/// - Single `Array String` or `List String` argv packing
/// - `Unit`/pointer exit 0, `Result e a` `Ok`/`Err` exit status + stderr message
/// - Flushing buffered stdout (`hi%flush`) before exit when `flush_stdout` is true
pub fn build_entry_wrapper_c18(
    d: &Decl,
    worker: &str,
    facts: Facts,
    shape: &EntryShape,
    flush_stdout: bool,
    target: Target,
    freestanding: bool,
) -> Function {
    let mut fn_ = Function {
        name: d.name.clone(),
        params: Vec::new(),
        result: Class::Int,
        facts,
        ..Function::default()
    };

    let mut blocks: Vec<Block> = vec![Block::new("entry")];
    let mut cur = 0usize;
    let mut next_reg = 0u32;
    let mut fresh = || {
        let v = Value::VReg(next_reg);
        next_reg += 1;
        v
    };
    let mut next_lbl_id = 0usize;
    let mut new_blk = |blocks: &mut Vec<Block>, base: &str| -> usize {
        let lbl = format!("{base}_{next_lbl_id}");
        next_lbl_id += 1;
        blocks.push(Block::new(lbl));
        blocks.len() - 1
    };

    let bad_arg_bi = new_blk(&mut blocks, "entry_bad_arg");
    blocks[bad_arg_bi].cold = true;
    blocks[bad_arg_bi].term = Term::exit(Value::Imm(ARGUMENT_EXIT_CODE));
    let bad_arg_lbl = blocks[bad_arg_bi].label.clone();

    let mut call_args: SmallVec<[Value; 4]> = SmallVec::new();

    if target == Target::Bpf || freestanding {
        if target == Target::Bpf && !shape.context.is_empty() {
            fn_.params.push(Class::Int);
            let ctx = fresh();
            blocks[cur].insts.push(Inst::new(
                Opcode::LoadParam,
                ctx,
                Value::None,
                Value::Imm(0),
            ));
            call_args.push(ctx);
        } else {
            // No argument vector on eBPF or freestanding targets: every Int/Nat argument reads as absent (0).
            for _ in &shape.ints {
                call_args.push(Value::Imm(0));
            }
        }
    } else if shape.args == "array" || shape.args == "list" {
        // Pack argv[1..argc] into an arena Array String (or List String).
        let argv = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Argv, argv, Value::None, Value::None));
        let argc = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Load, argc, argv, Value::Imm(0)));
        let n_raw = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Sub, n_raw, argc, Value::Imm(1)));
        let n = fresh();
        blocks[cur].insts.push(Inst {
            op: Opcode::Select,
            cmp: Cond::Gt,
            dst: n,
            a: n_raw,
            b: Value::Imm(0),
            c: n_raw,
            d: Value::Imm(0),
            ..Inst::default()
        });
        let words = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Add, words, n, Value::Imm(1)));
        let arr_blk = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Alloc, arr_blk, words, Value::None));
        let mut st_len = Inst::new(Opcode::Store, Value::None, arr_blk, Value::Imm(0));
        st_len.c = n;
        blocks[cur].insts.push(st_len);
        let arr = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Add, arr, arr_blk, Value::Imm(8)));

        // Copy each argv[1+i] into a length-prefixed arena string.
        let lp_head = new_blk(&mut blocks, "argv_loop");
        let lp_body = new_blk(&mut blocks, "argv_body");
        let len_head = new_blk(&mut blocks, "argv_len");
        let len_step = new_blk(&mut blocks, "argv_len_step");
        let cpy_alloc = new_blk(&mut blocks, "argv_cpy_alloc");
        let cpy_head = new_blk(&mut blocks, "argv_cpy");
        let cpy_step = new_blk(&mut blocks, "argv_cpy_step");
        let lp_latch = new_blk(&mut blocks, "argv_latch");
        let lp_done = new_blk(&mut blocks, "argv_done");

        let pre_lbl = blocks[cur].label.clone();
        let head_lbl = blocks[lp_head].label.clone();
        let body_lbl = blocks[lp_body].label.clone();
        let len_head_lbl = blocks[len_head].label.clone();
        let len_step_lbl = blocks[len_step].label.clone();
        let cpy_alloc_lbl = blocks[cpy_alloc].label.clone();
        let cpy_head_lbl = blocks[cpy_head].label.clone();
        let cpy_step_lbl = blocks[cpy_step].label.clone();
        let latch_lbl = blocks[lp_latch].label.clone();
        let done_lbl = blocks[lp_done].label.clone();

        blocks[cur].term = Term::branch(head_lbl.clone());

        let i = fresh();
        let i_next = fresh();
        blocks[lp_head].insts.push(Inst::phi(
            i,
            vec![
                PhiArg { pred: pre_lbl, value: Value::Imm(0) },
                PhiArg { pred: latch_lbl.clone(), value: i_next },
            ],
        ));
        blocks[lp_head].term = Term::if_branch(Cond::Lt, i, n, body_lbl.clone(), done_lbl.clone());

        let slot = fresh();
        let cstr = fresh();
        blocks[lp_body]
            .insts
            .push(Inst::new(Opcode::Add, slot, i, Value::Imm(2)));
        blocks[lp_body]
            .insts
            .push(Inst::new(Opcode::Load, cstr, argv, slot));
        blocks[lp_body].term = Term::branch(len_head_lbl.clone());

        let slen = fresh();
        let slen_next = fresh();
        let ch = fresh();
        blocks[len_head].insts.push(Inst::phi(
            slen,
            vec![
                PhiArg { pred: body_lbl, value: Value::Imm(0) },
                PhiArg { pred: len_step_lbl.clone(), value: slen_next },
            ],
        ));
        blocks[len_head]
            .insts
            .push(Inst::new(Opcode::LoadByte, ch, cstr, slen));
        blocks[len_head].term =
            Term::if_branch(Cond::Eq, ch, Value::Imm(0), cpy_alloc_lbl.clone(), len_step_lbl);
        blocks[len_step]
            .insts
            .push(Inst::new(Opcode::Add, slen_next, slen, Value::Imm(1)));
        blocks[len_step].term = Term::branch(len_head_lbl);

        // Allocate string block: `words = ((slen + 8) >> 3) + 1`.
        let p8 = fresh();
        let dwords = fresh();
        let twords = fresh();
        let sblk = fresh();
        let sptr = fresh();
        blocks[cpy_alloc]
            .insts
            .push(Inst::new(Opcode::Add, p8, slen, Value::Imm(8)));
        blocks[cpy_alloc]
            .insts
            .push(Inst::new(Opcode::Sar, dwords, p8, Value::Imm(3)));
        blocks[cpy_alloc]
            .insts
            .push(Inst::new(Opcode::Add, twords, dwords, Value::Imm(1)));
        blocks[cpy_alloc]
            .insts
            .push(Inst::new(Opcode::Alloc, sblk, twords, Value::None));
        let mut st_slen = Inst::new(Opcode::Store, Value::None, sblk, Value::Imm(0));
        st_slen.c = slen;
        blocks[cpy_alloc].insts.push(st_slen);
        let mut st_nul = Inst::new(Opcode::Store, Value::None, sblk, dwords);
        st_nul.c = Value::Imm(0);
        blocks[cpy_alloc].insts.push(st_nul);
        blocks[cpy_alloc]
            .insts
            .push(Inst::new(Opcode::Add, sptr, sblk, Value::Imm(8)));
        blocks[cpy_alloc].term = Term::branch(cpy_head_lbl.clone());

        let j = fresh();
        let j_next = fresh();
        let cb = fresh();
        blocks[cpy_head].insts.push(Inst::phi(
            j,
            vec![
                PhiArg { pred: cpy_alloc_lbl, value: Value::Imm(0) },
                PhiArg { pred: cpy_step_lbl.clone(), value: j_next },
            ],
        ));
        blocks[cpy_head].term = Term::if_branch(Cond::Lt, j, slen, cpy_step_lbl, latch_lbl);

        blocks[cpy_step]
            .insts
            .push(Inst::new(Opcode::LoadByte, cb, cstr, j));
        let mut stb = Inst::new(Opcode::StoreByte, Value::None, sptr, j);
        stb.c = cb;
        blocks[cpy_step].insts.push(stb);
        blocks[cpy_step]
            .insts
            .push(Inst::new(Opcode::Add, j_next, j, Value::Imm(1)));
        blocks[cpy_step].term = Term::branch(cpy_head_lbl);

        let mut st_arr = Inst::new(Opcode::Store, Value::None, arr, i);
        st_arr.c = sptr;
        blocks[lp_latch].insts.push(st_arr);
        blocks[lp_latch]
            .insts
            .push(Inst::new(Opcode::Add, i_next, i, Value::Imm(1)));
        blocks[lp_latch].term = Term::branch(head_lbl);

        cur = lp_done;
        if shape.args == "list" {
            // Build List String from tail to head: `Cons(arr[k], acc)` with boxed `Nil = [0]`.
            let nil_cell = fresh();
            blocks[cur]
                .insts
                .push(Inst::new(Opcode::Alloc, nil_cell, Value::Imm(1), Value::None));
            let mut st_nil = Inst::new(Opcode::Store, Value::None, nil_cell, Value::Imm(0));
            st_nil.c = Value::Imm(0); // Nil tag
            blocks[cur].insts.push(st_nil);

            let l_head = new_blk(&mut blocks, "list_head");
            let l_body = new_blk(&mut blocks, "list_body");
            let l_done = new_blk(&mut blocks, "list_done");
            let l_pre_lbl = blocks[cur].label.clone();
            let l_head_lbl = blocks[l_head].label.clone();
            let l_body_lbl = blocks[l_body].label.clone();
            let l_done_lbl = blocks[l_done].label.clone();
            blocks[cur].term = Term::branch(l_head_lbl.clone());

            let k = fresh();
            let k_dec = fresh();
            let acc = fresh();
            let cell = fresh();
            let elem = fresh();
            blocks[l_head].insts.push(Inst::phi(
                k,
                vec![
                    PhiArg { pred: l_pre_lbl.clone(), value: n },
                    PhiArg { pred: l_body_lbl.clone(), value: k_dec },
                ],
            ));
            blocks[l_head].insts.push(Inst::phi(
                acc,
                vec![
                    PhiArg { pred: l_pre_lbl, value: nil_cell },
                    PhiArg { pred: l_body_lbl, value: cell },
                ],
            ));
            blocks[l_head].term = Term::if_branch(Cond::Gt, k, Value::Imm(0), blocks[l_body].label.clone(), l_done_lbl);

            blocks[l_body]
                .insts
                .push(Inst::new(Opcode::Sub, k_dec, k, Value::Imm(1)));
            blocks[l_body]
                .insts
                .push(Inst::new(Opcode::Load, elem, arr, k_dec));
            blocks[l_body]
                .insts
                .push(Inst::new(Opcode::Alloc, cell, Value::Imm(3), Value::None));
            let mut st0 = Inst::new(Opcode::Store, Value::None, cell, Value::Imm(0));
            st0.c = Value::Imm(1); // Cons tag
            let mut st1 = Inst::new(Opcode::Store, Value::None, cell, Value::Imm(1));
            st1.c = elem;
            let mut st2 = Inst::new(Opcode::Store, Value::None, cell, Value::Imm(2));
            st2.c = acc;
            blocks[l_body].insts.extend([st0, st1, st2]);
            blocks[l_body].term = Term::branch(l_head_lbl);

            cur = l_done;
            call_args.push(acc);
        } else {
            call_args.push(arr);
        }
    } else if !shape.ints.is_empty() {
        let argv = fresh();
        blocks[cur]
            .insts
            .push(Inst::new(Opcode::Argv, argv, Value::None, Value::None));
        for (i, &is_nat) in shape.ints.iter().enumerate() {
            let arg = fresh();
            blocks[cur].insts.push(Inst::call(
                arg,
                RT_PARSE_INT,
                SmallVec::from_slice(&[argv, Value::Imm((i + 1) as u64)]),
            ));
            if is_nat {
                let ok_bi = new_blk(&mut blocks, "nat_ok");
                let ok_lbl = blocks[ok_bi].label.clone();
                blocks[cur].term =
                    Term::if_branch(Cond::Ge, arg, Value::Imm(0), ok_lbl, bad_arg_lbl.clone());
                cur = ok_bi;
            }
            call_args.push(arg);
        }
        // Check compiled 128-bit linear refinements on parsed arguments!
        for form in &shape.checks {
            let ok_bi = blocks.len();
            let ok_lbl = format!("ref_ok_{next_lbl_id}");
            next_lbl_id += 1;
            blocks.push(Block::new(ok_lbl.clone()));
            emit_entry_formula_check(
                &mut blocks,
                &mut cur,
                &mut next_reg,
                &mut next_lbl_id,
                form,
                &call_args,
                &ok_lbl,
                &bad_arg_lbl,
            );
            cur = ok_bi;
        }
    }

    let res = Value::VReg(next_reg);
    next_reg += 1;
    blocks[cur]
        .insts
        .push(Inst::call(res, worker, call_args));

    if flush_stdout {
        blocks[cur]
            .insts
            .push(Inst::call(Value::None, RT_FLUSH, SmallVec::new()));
    }

    match shape.result.as_str() {
        "zero" => {
            blocks[cur].term = Term::exit(Value::Imm(0));
        }
        "result" => {
            // Tagged `Result e a`: tag 0 = Ok(val), tag 1 = Err(err).
            let tag = Value::VReg(next_reg);
            next_reg += 1;
            let payload = Value::VReg(next_reg);
            next_reg += 1;
            blocks[cur]
                .insts
                .push(Inst::new(Opcode::Load, tag, res, Value::Imm(0)));
            blocks[cur]
                .insts
                .push(Inst::new(Opcode::Load, payload, res, Value::Imm(1)));
            let ok_bi = blocks.len();
            let ok_lbl = format!("res_ok_{next_lbl_id}");
            next_lbl_id += 1;
            blocks.push(Block::new(ok_lbl.clone()));
            let err_bi = blocks.len();
            let err_lbl = format!("res_err_{next_lbl_id}");
            let _ = next_lbl_id;
            blocks.push(Block::new(err_lbl.clone()));
            blocks[cur].term = Term::if_branch(Cond::Eq, tag, Value::Imm(0), ok_lbl, err_lbl);
            blocks[ok_bi].term = Term::exit(if shape.ok_word {
                payload
            } else {
                Value::Imm(0)
            });
            if shape.err_kind == "string" {
                let elen = Value::VReg(next_reg);
                let _ = next_reg;
                blocks[err_bi]
                    .insts
                    .push(Inst::new(Opcode::Load, elen, payload, Value::Imm(u64::MAX)));
                blocks[err_bi].insts.push(Inst {
                    op: Opcode::Sys,
                    target: "write".to_owned(),
                    args: SmallVec::from_slice(&[Value::Imm(2), payload, elen]),
                    ..Inst::default()
                });
                blocks[err_bi].term = Term::exit(Value::Imm(1));
            } else if shape.err_kind == "word" {
                blocks[err_bi].term = Term::exit(payload);
            } else {
                blocks[err_bi].term = Term::exit(Value::Imm(1));
            }
        }
        _ => {
            blocks[cur].term = Term::exit(res);
        }
    }

    // Prune bad_arg block if never referenced!
    let bad_used = blocks.iter().any(|b| {
        b.term.then_label == bad_arg_lbl || b.term.else_label == bad_arg_lbl
    });
    if !bad_used {
        blocks.retain(|b| b.label != bad_arg_lbl);
    }

    fn_.blocks = blocks;
    fn_
}

#[allow(clippy::too_many_arguments)]
fn emit_entry_formula_check(
    blocks: &mut Vec<Block>,
    cur: &mut usize,
    next_reg: &mut u32,
    next_lbl_id: &mut usize,
    f: &EntryFormula,
    args: &[Value],
    ok_lbl: &str,
    fail_lbl: &str,
) {
    let fresh = |nr: &mut u32| {
        let v = Value::VReg(*nr);
        *nr += 1;
        v
    };
    match f.kind {
        LogicOp::True => {
            blocks[*cur].term = Term::branch(ok_lbl.to_owned());
        }
        LogicOp::False => {
            blocks[*cur].term = Term::branch(fail_lbl.to_owned());
        }
        LogicOp::Not => {
            if let Some(sub) = f.args.first() {
                emit_entry_formula_check(
                    blocks,
                    cur,
                    next_reg,
                    next_lbl_id,
                    sub,
                    args,
                    fail_lbl,
                    ok_lbl,
                );
            } else {
                blocks[*cur].term = Term::branch(ok_lbl.to_owned());
            }
        }
        LogicOp::And => {
            if f.args.is_empty() {
                blocks[*cur].term = Term::branch(ok_lbl.to_owned());
                return;
            }
            for (i, sub) in f.args.iter().enumerate() {
                if i + 1 == f.args.len() {
                    emit_entry_formula_check(
                        blocks,
                        cur,
                        next_reg,
                        next_lbl_id,
                        sub,
                        args,
                        ok_lbl,
                        fail_lbl,
                    );
                } else {
                    let next_bi = blocks.len();
                    let nl = format!("ref_and_{}", *next_lbl_id);
                    *next_lbl_id += 1;
                    blocks.push(Block::new(nl.clone()));
                    emit_entry_formula_check(
                        blocks,
                        cur,
                        next_reg,
                        next_lbl_id,
                        sub,
                        args,
                        &nl,
                        fail_lbl,
                    );
                    *cur = next_bi;
                }
            }
        }
        LogicOp::Or => {
            if f.args.is_empty() {
                blocks[*cur].term = Term::branch(fail_lbl.to_owned());
                return;
            }
            for (i, sub) in f.args.iter().enumerate() {
                if i + 1 == f.args.len() {
                    emit_entry_formula_check(
                        blocks,
                        cur,
                        next_reg,
                        next_lbl_id,
                        sub,
                        args,
                        ok_lbl,
                        fail_lbl,
                    );
                } else {
                    let next_bi = blocks.len();
                    let nl = format!("ref_or_{}", *next_lbl_id);
                    *next_lbl_id += 1;
                    blocks.push(Block::new(nl.clone()));
                    emit_entry_formula_check(
                        blocks,
                        cur,
                        next_reg,
                        next_lbl_id,
                        sub,
                        args,
                        ok_lbl,
                        &nl,
                    );
                    *cur = next_bi;
                }
            }
        }
        LogicOp::Atom => {
            // Exact 128-bit two's-complement accumulation `(acc_lo, acc_hi)` of `Σ c_i * arg_i + k`.
            let k_lo = f.k as u64;
            let k_hi = (f.k >> 64) as u64;
            let mut acc_lo = Value::Imm(k_lo);
            let mut acc_hi = Value::Imm(k_hi);

            for &(idx, c) in &f.terms {
                let av = args[idx];
                let plo = fresh(next_reg);
                let phi = fresh(next_reg);
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Mul, plo, av, Value::Imm(c as u64)));
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::MulHi, phi, av, Value::Imm(c as u64)));

                // 128-bit add `(acc_lo, acc_hi) + (plo, phi)`:
                // carry = ((acc_lo ^ SIGN) < (new_lo ^ SIGN))? Actually unsigned carry = (new_lo <u acc_lo)
                let new_lo = fresh(next_reg);
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Add, new_lo, acc_lo, plo));
                let xl = fresh(next_reg);
                let xa = fresh(next_reg);
                let carry = fresh(next_reg);
                let h1 = fresh(next_reg);
                let new_hi = fresh(next_reg);
                let sign = Value::Imm(1u64 << 63);
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Xor, xl, new_lo, sign));
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Xor, xa, acc_lo, sign));
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::SetLt, carry, xl, xa));
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Add, h1, acc_hi, phi));
                blocks[*cur]
                    .insts
                    .push(Inst::new(Opcode::Add, new_hi, h1, carry));
                acc_lo = new_lo;
                acc_hi = new_hi;
            }

            // Compare 128-bit signed `(acc_hi, acc_lo)` against `0` under `f.comp`!
            let cond_v = match f.comp {
                CompOp::Eq => {
                    let orb = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::Or, orb, acc_hi, acc_lo));
                    let eq = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetEq, eq, orb, Value::Imm(0)));
                    eq
                }
                CompOp::Ne => {
                    let orb = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::Or, orb, acc_hi, acc_lo));
                    let ne = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetNe, ne, orb, Value::Imm(0)));
                    ne
                }
                CompOp::Lt => {
                    let lt = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetLt, lt, acc_hi, Value::Imm(0)));
                    lt
                }
                CompOp::Ge => {
                    let ge = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetGe, ge, acc_hi, Value::Imm(0)));
                    ge
                }
                CompOp::Le => {
                    // (acc_hi < 0) || (acc_hi == 0 && acc_lo == 0)
                    let lt = fresh(next_reg);
                    let orb = fresh(next_reg);
                    let eqz = fresh(next_reg);
                    let res = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetLt, lt, acc_hi, Value::Imm(0)));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::Or, orb, acc_hi, acc_lo));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetEq, eqz, orb, Value::Imm(0)));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::Or, res, lt, eqz));
                    res
                }
                CompOp::Gt => {
                    // (acc_hi >= 0) && (acc_hi | acc_lo != 0)
                    let ge = fresh(next_reg);
                    let orb = fresh(next_reg);
                    let nz = fresh(next_reg);
                    let res = fresh(next_reg);
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetGe, ge, acc_hi, Value::Imm(0)));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::Or, orb, acc_hi, acc_lo));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::SetNe, nz, orb, Value::Imm(0)));
                    blocks[*cur]
                        .insts
                        .push(Inst::new(Opcode::And, res, ge, nz));
                    res
                }
            };
            blocks[*cur].term = Term::if_branch(
                Cond::NZ,
                cond_v,
                Value::None,
                ok_lbl.to_owned(),
                fail_lbl.to_owned(),
            );
        }
        _ => {
            blocks[*cur].term = Term::branch(ok_lbl.to_owned());
        }
    }
}

// ---------------------------------------------------------------------------
// Core Runtime Functions (`parse_int`, `__hi_pow`, `write_int`, `str_eq`, `str_concat`,
// `hi%out`, `hi%flush`, `hi%lock`, `hi%unlock`, `hi%writeChar`, `hi%readAll`, `std::os`)
// ---------------------------------------------------------------------------

/// Registers required `.bss` buffers for I/O runtime functions and builds `name` if recognized.
pub fn build_runtime_function(name: &str, rodata: &mut RodataPool) -> Option<Function> {
    build_runtime_function_with(name, rodata, false)
}

/// Like [`build_runtime_function`], choosing thread-safe unbuffered locked I/O when `threaded` is true.
pub fn build_runtime_function_with(
    name: &str,
    rodata: &mut RodataPool,
    threaded: bool,
) -> Option<Function> {
    match name {
        RT_PARSE_INT => Some(build_parse_int_runtime()),
        POW_WORKER => Some(build_pow_runtime()),
        RT_WRITE_INT => Some(build_write_int_runtime_with(RT_WRITE_INT, rodata, threaded)),
        RT_WRITE_INT_IO => Some(build_write_int_runtime_with(RT_WRITE_INT_IO, rodata, threaded)),
        RT_WRITE_CHAR => Some(build_write_char_runtime_with(rodata, threaded)),
        RT_STR_EQ => Some(build_str_eq_runtime()),
        RT_STR_CONCAT => Some(build_str_concat_runtime()),
        RT_WRITE_ALL => Some(build_write_all_runtime()),
        RT_OUT => Some(build_out_runtime_with(rodata, threaded)),
        RT_FLUSH => Some(build_flush_runtime(rodata)),
        RT_LOCK => Some(build_lock_runtime(rodata)),
        RT_UNLOCK => Some(build_unlock_runtime(rodata)),
        RT_READ_ALL => Some(build_read_all_runtime()),
        RT_OPEN => Some(build_open_runtime()),
        RT_PUT => Some(build_put_runtime()),
        RT_STAT => Some(build_stat_runtime()),
        RT_UNLINK => Some(build_unlink_runtime()),
        RT_READ_DIR => Some(build_read_dir_runtime()),
        RT_ARGS => Some(build_args_runtime()),
        RT_ENVIRON => Some(build_environ_runtime()),
        RT_CLOCK => Some(build_clock_runtime()),
        RT_SLEEP => Some(build_sleep_runtime()),
        _ => None,
    }
}

/// `hi%parse_int(argv_ptr, index) -> Int`:
/// - If `index >= argc`, returns 0.
/// - Rejects empty string `""` and lone `"-"` with exit 64 (`ARGUMENT_EXIT_CODE`).
/// - Accumulates digits negated (`acc = acc * 10 - digit`) using `MulChecked`/`SubChecked`
///   so `i64::MIN` (`-9223372036854775808`) parses cleanly, while overflow exits 74 (`OVERFLOW_EXIT_CODE`)!
pub fn build_parse_int_runtime() -> Function {
    let mut f = Function {
        name: RT_PARSE_INT.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (
        v_argv, v_idx, v_argc, v_str, v_ch0, v_pos, v_acc, v_neg, v_ch, v_digit, v_mul, v_acc2,
        v_pos2, v_pos_res, v_slot, v_any,
    ) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
        Value::VReg(8), Value::VReg(9), Value::VReg(10), Value::VReg(11),
        Value::VReg(12), Value::VReg(13), Value::VReg(14), Value::VReg(15),
    );

    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, v_argv, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, v_idx, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, v_argc, v_argv, Value::Imm(0)));
    entry.term = Term::if_branch(Cond::Lt, v_idx, v_argc, "have_arg", "default_zero");

    let mut default_zero = Block::new("default_zero");
    default_zero.term = Term::ret(Value::Imm(0));

    let mut have_arg = Block::new("have_arg");
    have_arg.insts.push(Inst::new(Opcode::Add, v_slot, v_idx, Value::Imm(1)));
    have_arg.insts.push(Inst::new(Opcode::Load, v_str, v_argv, v_slot));
    have_arg.insts.push(Inst::new(Opcode::LoadByte, v_ch0, v_str, Value::Imm(0)));
    have_arg.term = Term::if_branch(Cond::Eq, v_ch0, Value::Imm(b'-' as u64), "is_neg", "is_pos");

    let mut is_neg = Block::new("is_neg");
    is_neg.term = Term::branch("loop_head");

    let mut is_pos = Block::new("is_pos");
    is_pos.term = Term::branch("loop_head");

    // Accumulate as negative integer in `v_acc` so `-9223372036854775808` fits cleanly!
    let mut loop_head = Block::new("loop_head");
    loop_head.insts.push(Inst::phi(
        v_pos,
        vec![
            PhiArg { pred: "is_neg".into(), value: Value::Imm(1) },
            PhiArg { pred: "is_pos".into(), value: Value::Imm(0) },
            PhiArg { pred: "loop_step".into(), value: v_pos2 },
        ],
    ));
    loop_head.insts.push(Inst::phi(
        v_acc,
        vec![
            PhiArg { pred: "is_neg".into(), value: Value::Imm(0) },
            PhiArg { pred: "is_pos".into(), value: Value::Imm(0) },
            PhiArg { pred: "loop_step".into(), value: v_acc2 },
        ],
    ));
    loop_head.insts.push(Inst::phi(
        v_neg,
        vec![
            PhiArg { pred: "is_neg".into(), value: Value::Imm(1) },
            PhiArg { pred: "is_pos".into(), value: Value::Imm(0) },
            PhiArg { pred: "loop_step".into(), value: v_neg },
        ],
    ));
    loop_head.insts.push(Inst::phi(
        v_any,
        vec![
            PhiArg { pred: "is_neg".into(), value: Value::Imm(0) },
            PhiArg { pred: "is_pos".into(), value: Value::Imm(0) },
            PhiArg { pred: "loop_step".into(), value: Value::Imm(1) },
        ],
    ));
    loop_head.insts.push(Inst::new(Opcode::LoadByte, v_ch, v_str, v_pos));
    loop_head.term = Term::if_branch(Cond::Eq, v_ch, Value::Imm(0), "check_nonempty", "check_lo");

    // Reject "" and "-" (zero digits parsed) with exit 64!
    let mut check_nonempty = Block::new("check_nonempty");
    check_nonempty.term = Term::if_branch(Cond::NZ, v_any, Value::None, "done_sign", "bad_arg");

    let mut check_lo = Block::new("check_lo");
    check_lo.term = Term::if_branch(Cond::Ge, v_ch, Value::Imm(b'0' as u64), "check_hi", "bad_arg");

    let mut check_hi = Block::new("check_hi");
    check_hi.term = Term::if_branch(Cond::Le, v_ch, Value::Imm(b'9' as u64), "loop_step", "bad_arg");

    let mut bad_arg = Block::new("bad_arg");
    bad_arg.cold = true;
    bad_arg.term = Term::exit(Value::Imm(ARGUMENT_EXIT_CODE));

    let mut loop_step = Block::new("loop_step");
    loop_step.insts.push(Inst::new(Opcode::Sub, v_digit, v_ch, Value::Imm(b'0' as u64)));
    loop_step.insts.push(Inst::new(Opcode::MulChecked, v_mul, v_acc, Value::Imm(10)));
    loop_step.insts.push(Inst::new(Opcode::SubChecked, v_acc2, v_mul, v_digit));
    loop_step.insts.push(Inst::new(Opcode::Add, v_pos2, v_pos, Value::Imm(1)));
    loop_step.term = Term::branch("loop_head");

    let mut done_sign = Block::new("done_sign");
    done_sign.term = Term::if_branch(Cond::NZ, v_neg, Value::None, "done_neg", "done_pos");

    let mut done_neg = Block::new("done_neg");
    done_neg.term = Term::ret(v_acc);

    // Positive: negate `v_acc` with SubChecked (so `-i64::MIN` overflows -> exit 74!).
    let mut done_pos = Block::new("done_pos");
    done_pos.insts.push(Inst::new(Opcode::SubChecked, v_pos_res, Value::Imm(0), v_acc));
    done_pos.term = Term::ret(v_pos_res);

    f.blocks = vec![
        entry,
        default_zero,
        have_arg,
        is_neg,
        is_pos,
        loop_head,
        check_nonempty,
        check_lo,
        check_hi,
        bad_arg,
        loop_step,
        done_sign,
        done_neg,
        done_pos,
    ];
    f
}

/// `__hi_pow(base, exp, acc)`: checked binary exponentiation.
/// Guards `MulChecked(a, b)` behind `bit != 0` and `MulChecked(b, b)` behind `e > 1`
/// so squaring the base on the final iteration never spuriously overflows!
/// Marked `pure: false` (it can trap with exit 74 on overflow).
pub fn build_pow_runtime() -> Function {
    let mut f = Function {
        name: POW_WORKER.to_owned(),
        params: vec![Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        facts: Facts {
            pure: false,
            ..Facts::default()
        },
        ..Function::default()
    };
    let (p_b, p_e, p_a) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
    let (v_b, v_e, v_a) = (Value::VReg(3), Value::VReg(4), Value::VReg(5));
    let (v_bit, v_am, v_an, v_bn, v_en) = (
        Value::VReg(6),
        Value::VReg(7),
        Value::VReg(8),
        Value::VReg(9),
        Value::VReg(10),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, p_b, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, p_e, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::LoadParam, p_a, Value::None, Value::Imm(2)));
    entry.term = Term::branch("loop");

    let mut lp = Block::new("loop");
    lp.insts.push(Inst::phi(
        v_b,
        vec![
            PhiArg { pred: "entry".into(), value: p_b },
            PhiArg { pred: "square".into(), value: v_bn },
        ],
    ));
    lp.insts.push(Inst::phi(
        v_e,
        vec![
            PhiArg { pred: "entry".into(), value: p_e },
            PhiArg { pred: "square".into(), value: v_en },
        ],
    ));
    lp.insts.push(Inst::phi(
        v_a,
        vec![
            PhiArg { pred: "entry".into(), value: p_a },
            PhiArg { pred: "square".into(), value: v_an },
        ],
    ));
    lp.term = Term::if_branch(Cond::Le, v_e, Value::Imm(0), "done", "check_odd");

    let mut check_odd = Block::new("check_odd");
    check_odd.insts.push(Inst::new(Opcode::And, v_bit, v_e, Value::Imm(1)));
    check_odd.term = Term::if_branch(Cond::NZ, v_bit, Value::None, "do_mul", "after_mul");

    let mut do_mul = Block::new("do_mul");
    do_mul.insts.push(Inst::new(Opcode::MulChecked, v_am, v_a, v_b));
    do_mul.term = Term::branch("after_mul");

    let mut after_mul = Block::new("after_mul");
    after_mul.insts.push(Inst::phi(
        v_an,
        vec![
            PhiArg { pred: "check_odd".into(), value: v_a },
            PhiArg { pred: "do_mul".into(), value: v_am },
        ],
    ));
    // Guard squaring by `e > 1`: if `e == 1`, we are done and must NOT square `b`!
    after_mul.term = Term::if_branch(Cond::Gt, v_e, Value::Imm(1), "square", "done_final");

    let mut square = Block::new("square");
    square.insts.push(Inst::new(Opcode::MulChecked, v_bn, v_b, v_b));
    square.insts.push(Inst::new(Opcode::Sar, v_en, v_e, Value::Imm(1)));
    square.term = Term::branch("loop");

    let mut done_final = Block::new("done_final");
    done_final.term = Term::ret(v_an);

    let mut done = Block::new("done");
    done.term = Term::ret(v_a);

    f.blocks = vec![entry, lp, check_odd, do_mul, after_mul, square, done_final, done];
    f
}

/// `hi%write_int(fd, val, newline)` / `hi%writeInt(fd, val, newline)`:
/// Formats signed 64-bit `val` in decimal into `hi%digits` BSS buffer (handles `0` and
/// `i64::MIN` safely by folding digits in negative space), appends `'\n'` if `newline != 0`,
/// and writes via `Sys("write", fd, ptr, len)`.
pub fn build_write_int_runtime(name: &str, rodata: &mut RodataPool) -> Function {
    build_write_int_runtime_with(name, rodata, false)
}

fn build_write_int_runtime_with(
    name: &str,
    rodata: &mut RodataPool,
    threaded: bool,
) -> Function {
    if !threaded {
        rodata.bss_symbol(DIGITS_BUFFER, 32);
    }
    let mut f = Function {
        name: name.to_owned(),
        params: vec![Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (
        p_fd, p_val, p_nl, v_buf, v_end0, v_end, v_neg, v_n0, v_n, v_pos, v_q, v_rem, v_dig,
        v_ch, v_pos1, v_n1, v_pos_sign, v_start, v_ptr, v_len, v_neg_n,
    ) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
        Value::VReg(8), Value::VReg(9), Value::VReg(10), Value::VReg(11),
        Value::VReg(12), Value::VReg(13), Value::VReg(14), Value::VReg(15),
        Value::VReg(16), Value::VReg(17), Value::VReg(18), Value::VReg(19),
        Value::VReg(20),
    );

    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, p_fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, p_val, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::LoadParam, p_nl, Value::None, Value::Imm(2)));
    if threaded {
        entry.insts.push(Inst::new(Opcode::Alloc, v_buf, Value::Imm(4), Value::None));
    } else {
        entry.insts.push(Inst {
            op: Opcode::DataAddr,
            dst: v_buf,
            target: DIGITS_BUFFER.to_owned(),
            ..Inst::default()
        });
    }
    entry.term = Term::if_branch(Cond::NZ, p_nl, Value::None, "with_nl", "no_nl");

    let mut with_nl = Block::new("with_nl");
    let mut st_nl = Inst::new(Opcode::StoreByte, Value::None, v_buf, Value::Imm(31));
    st_nl.c = Value::Imm(b'\n' as u64);
    with_nl.insts.push(st_nl);
    with_nl.term = Term::branch("setup");

    let mut no_nl = Block::new("no_nl");
    no_nl.term = Term::branch("setup");

    // Work on negative magnitude `n <= 0` so `i64::MIN` never overflows!
    let mut setup = Block::new("setup");
    setup.insts.push(Inst::phi(
        v_end,
        vec![
            PhiArg { pred: "with_nl".into(), value: Value::Imm(31) },
            PhiArg { pred: "no_nl".into(), value: Value::Imm(32) },
        ],
    ));
    setup.insts.push(Inst::phi(
        v_end0,
        vec![
            PhiArg { pred: "with_nl".into(), value: Value::Imm(32) },
            PhiArg { pred: "no_nl".into(), value: Value::Imm(32) },
        ],
    ));
    setup.insts.push(Inst::new(Opcode::SetLt, v_neg, p_val, Value::Imm(0)));
    setup.insts.push(Inst::new(Opcode::Sub, v_neg_n, Value::Imm(0), p_val));
    setup.insts.push(Inst {
        op: Opcode::Select,
        cmp: Cond::NZ,
        dst: v_n0,
        a: v_neg,
        b: Value::None,
        c: p_val,
        d: v_neg_n,
        ..Inst::default()
    });
    setup.term = Term::branch("digit_lp");

    let mut digit_lp = Block::new("digit_lp");
    digit_lp.insts.push(Inst::phi(
        v_n,
        vec![
            PhiArg { pred: "setup".into(), value: v_n0 },
            PhiArg { pred: "digit_lp".into(), value: v_n1 },
        ],
    ));
    digit_lp.insts.push(Inst::phi(
        v_pos,
        vec![
            PhiArg { pred: "setup".into(), value: v_end },
            PhiArg { pred: "digit_lp".into(), value: v_pos1 },
        ],
    ));
    digit_lp.insts.push(Inst::new(Opcode::Div, v_q, v_n, Value::Imm(10)));
    digit_lp.insts.push(Inst::new(Opcode::Mod, v_rem, v_n, Value::Imm(10)));
    digit_lp.insts.push(Inst::new(Opcode::Sub, v_dig, Value::Imm(0), v_rem));
    digit_lp.insts.push(Inst::new(Opcode::Add, v_ch, v_dig, Value::Imm(b'0' as u64)));
    digit_lp.insts.push(Inst::new(Opcode::Sub, v_pos1, v_pos, Value::Imm(1)));
    let mut st_ch = Inst::new(Opcode::StoreByte, Value::None, v_buf, v_pos1);
    st_ch.c = v_ch;
    digit_lp.insts.push(st_ch);
    digit_lp.insts.push(Inst::mov(v_n1, v_q));
    digit_lp.term = Term::if_branch(Cond::Ne, v_n1, Value::Imm(0), "digit_lp", "sign_check");

    let mut sign_check = Block::new("sign_check");
    sign_check.term = Term::if_branch(Cond::NZ, v_neg, Value::None, "put_minus", "emit");

    let mut put_minus = Block::new("put_minus");
    put_minus.insts.push(Inst::new(Opcode::Sub, v_pos_sign, v_pos1, Value::Imm(1)));
    let mut st_m = Inst::new(Opcode::StoreByte, Value::None, v_buf, v_pos_sign);
    st_m.c = Value::Imm(b'-' as u64);
    put_minus.insts.push(st_m);
    put_minus.term = Term::branch("emit");

    let mut emit = Block::new("emit");
    emit.insts.push(Inst::phi(
        v_start,
        vec![
            PhiArg { pred: "sign_check".into(), value: v_pos1 },
            PhiArg { pred: "put_minus".into(), value: v_pos_sign },
        ],
    ));
    emit.insts.push(Inst::new(Opcode::Add, v_ptr, v_buf, v_start));
    emit.insts.push(Inst::new(Opcode::Sub, v_len, v_end0, v_start));
    emit.insts.push(Inst::call(
        Value::None,
        RT_OUT,
        SmallVec::from_slice(&[p_fd, v_ptr, v_len]),
    ));
    emit.term = Term::ret(p_val);

    f.blocks = vec![entry, with_nl, no_nl, setup, digit_lp, sign_check, put_minus, emit];
    f
}

/// `hi%str_eq(a, b) -> Bool`
pub fn build_str_eq_runtime() -> Function {
    let mut f = Function {
        name: RT_STR_EQ.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        facts: Facts { pure: true, ..Facts::default() },
        ..Function::default()
    };
    let (a, b, la, lb, i, i2, ca, cb) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, a, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, b, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, la, a, Value::Imm(u64::MAX)));
    entry.insts.push(Inst::new(Opcode::Load, lb, b, Value::Imm(u64::MAX)));
    entry.term = Term::if_branch(Cond::Eq, la, lb, "lp", "ret0");

    let mut lp = Block::new("lp");
    lp.insts.push(Inst::phi(
        i,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "step".into(), value: i2 },
        ],
    ));
    lp.term = Term::if_branch(Cond::Lt, i, la, "cmp", "ret1");

    let mut cmp = Block::new("cmp");
    cmp.insts.push(Inst::new(Opcode::LoadByte, ca, a, i));
    cmp.insts.push(Inst::new(Opcode::LoadByte, cb, b, i));
    cmp.term = Term::if_branch(Cond::Eq, ca, cb, "step", "ret0");

    let mut step = Block::new("step");
    step.insts.push(Inst::new(Opcode::Add, i2, i, Value::Imm(1)));
    step.term = Term::branch("lp");

    let mut ret0 = Block::new("ret0");
    ret0.term = Term::ret(Value::Imm(0));
    let mut ret1 = Block::new("ret1");
    ret1.term = Term::ret(Value::Imm(1));

    f.blocks = vec![entry, lp, cmp, step, ret0, ret1];
    f
}

/// `hi%str_concat(a, b) -> String`:
/// Allocates a length-prefixed NUL-terminated string of length `len(a) + len(b)` and copies both.
pub fn build_str_concat_runtime() -> Function {
    let mut f = Function {
        name: RT_STR_CONCAT.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (
        a, b, la, lb, n, p8, dwords, total, blk, dst, i, i2, ca, j, j2, cb, off,
    ) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
        Value::VReg(8), Value::VReg(9), Value::VReg(10), Value::VReg(11),
        Value::VReg(12), Value::VReg(13), Value::VReg(14), Value::VReg(15),
        Value::VReg(16),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, a, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, b, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, la, a, Value::Imm(u64::MAX)));
    entry.insts.push(Inst::new(Opcode::Load, lb, b, Value::Imm(u64::MAX)));
    entry.insts.push(Inst::new(Opcode::Add, n, la, lb));
    entry.insts.push(Inst::new(Opcode::Add, p8, n, Value::Imm(8)));
    entry.insts.push(Inst::new(Opcode::Sar, dwords, p8, Value::Imm(3)));
    entry.insts.push(Inst::new(Opcode::Add, total, dwords, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Alloc, blk, total, Value::None));
    let mut st_len = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(0));
    st_len.c = n;
    entry.insts.push(st_len);
    let mut st_nul = Inst::new(Opcode::Store, Value::None, blk, dwords);
    st_nul.c = Value::Imm(0);
    entry.insts.push(st_nul);
    entry.insts.push(Inst::new(Opcode::Add, dst, blk, Value::Imm(8)));
    entry.term = Term::branch("copy_a");

    let mut copy_a = Block::new("copy_a");
    copy_a.insts.push(Inst::phi(
        i,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "step_a".into(), value: i2 },
        ],
    ));
    copy_a.term = Term::if_branch(Cond::Lt, i, la, "step_a", "copy_b");

    let mut step_a = Block::new("step_a");
    step_a.insts.push(Inst::new(Opcode::LoadByte, ca, a, i));
    let mut sta = Inst::new(Opcode::StoreByte, Value::None, dst, i);
    sta.c = ca;
    step_a.insts.push(sta);
    step_a.insts.push(Inst::new(Opcode::Add, i2, i, Value::Imm(1)));
    step_a.term = Term::branch("copy_a");

    let mut copy_b = Block::new("copy_b");
    copy_b.insts.push(Inst::phi(
        j,
        vec![
            PhiArg { pred: "copy_a".into(), value: Value::Imm(0) },
            PhiArg { pred: "step_b".into(), value: j2 },
        ],
    ));
    copy_b.term = Term::if_branch(Cond::Lt, j, lb, "step_b", "done");

    let mut step_b = Block::new("step_b");
    step_b.insts.push(Inst::new(Opcode::LoadByte, cb, b, j));
    step_b.insts.push(Inst::new(Opcode::Add, off, la, j));
    let mut stb = Inst::new(Opcode::StoreByte, Value::None, dst, off);
    stb.c = cb;
    step_b.insts.push(stb);
    step_b.insts.push(Inst::new(Opcode::Add, j2, j, Value::Imm(1)));
    step_b.term = Term::branch("copy_b");

    let mut done = Block::new("done");
    done.term = Term::ret(dst);

    f.blocks = vec![entry, copy_a, step_a, copy_b, step_b, done];
    f
}

/// `hi%writeAll(fd, ptr, len)`: writes all `len` bytes, exiting 77 on write error.
pub fn build_write_all_runtime() -> Function {
    let mut f = Function {
        name: RT_WRITE_ALL.to_owned(),
        params: vec![Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (fd, ptr, len, pos, p, rem, wrote, pos2) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, ptr, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::LoadParam, len, Value::None, Value::Imm(2)));
    entry.term = Term::branch("lp");

    let mut lp = Block::new("lp");
    lp.insts.push(Inst::phi(
        pos,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "step".into(), value: pos2 },
        ],
    ));
    lp.term = Term::if_branch(Cond::Lt, pos, len, "step", "done");

    let mut step = Block::new("step");
    step.insts.push(Inst::new(Opcode::Add, p, ptr, pos));
    step.insts.push(Inst::new(Opcode::Sub, rem, len, pos));
    step.insts.push(Inst {
        op: Opcode::Sys,
        dst: wrote,
        target: "write".to_owned(),
        args: SmallVec::from_slice(&[fd, p, rem]),
        ..Inst::default()
    });
    step.insts.push(Inst::new(Opcode::Add, pos2, pos, wrote));
    step.term = Term::if_branch(Cond::Gt, wrote, Value::Imm(0), "lp", "err");

    let mut err = Block::new("err");
    err.cold = true;
    err.term = Term::exit(Value::Imm(IO_ERROR_EXIT_CODE));

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, lp, step, err, done];
    f
}

/// `hi%lock()` — futex mutex lock on `hi%outlock`.
pub fn build_lock_runtime(rodata: &mut RodataPool) -> Function {
    rodata.bss_symbol(OUTPUT_LOCK, 8);
    let mut f = Function {
        name: RT_LOCK.to_owned(),
        params: Vec::new(),
        result: Class::Int,
        ..Function::default()
    };
    let (addr, old) = (Value::VReg(0), Value::VReg(1));
    let mut entry = Block::new("entry");
    entry.insts.push(Inst {
        op: Opcode::DataAddr,
        dst: addr,
        target: OUTPUT_LOCK.to_owned(),
        ..Inst::default()
    });
    entry.term = Term::branch("spin");

    let mut spin = Block::new("spin");
    spin.insts.push(Inst {
        op: Opcode::Atomic,
        dst: old,
        target: ATOMIC_CAS.to_owned(),
        args: SmallVec::from_slice(&[addr, Value::Imm(0), Value::Imm(0), Value::Imm(1)]),
        ..Inst::default()
    });
    spin.term = Term::if_branch(Cond::Eq, old, Value::Imm(0), "done", "wait");

    let mut wait = Block::new("wait");
    wait.insts.push(Inst {
        op: Opcode::Sys,
        target: "futex_wait".to_owned(),
        args: SmallVec::from_slice(&[addr, Value::Imm(1)]),
        ..Inst::default()
    });
    wait.term = Term::branch("spin");

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, spin, wait, done];
    f
}

/// `hi%unlock()` — releases `hi%outlock` and wakes a waiter.
pub fn build_unlock_runtime(rodata: &mut RodataPool) -> Function {
    rodata.bss_symbol(OUTPUT_LOCK, 8);
    let mut f = Function {
        name: RT_UNLOCK.to_owned(),
        params: Vec::new(),
        result: Class::Int,
        ..Function::default()
    };
    let addr = Value::VReg(0);
    let mut entry = Block::new("entry");
    entry.insts.push(Inst {
        op: Opcode::DataAddr,
        dst: addr,
        target: OUTPUT_LOCK.to_owned(),
        ..Inst::default()
    });
    entry.insts.push(Inst {
        op: Opcode::Atomic,
        target: ATOMIC_SET.to_owned(),
        args: SmallVec::from_slice(&[addr, Value::Imm(0), Value::Imm(0)]),
        ..Inst::default()
    });
    entry.insts.push(Inst {
        op: Opcode::Sys,
        target: "futex_wake".to_owned(),
        args: SmallVec::from_slice(&[addr]),
        ..Inst::default()
    });
    entry.term = Term::ret(Value::Imm(0));
    f.blocks = vec![entry];
    f
}

/// `hi%flush()` — flushes pending bytes in `hi%stdout` to fd 1.
pub fn build_flush_runtime(rodata: &mut RodataPool) -> Function {
    rodata.bss_symbol(STDOUT_BUFFER, 8 + STDOUT_CAPACITY);
    let mut f = Function {
        name: RT_FLUSH.to_owned(),
        params: Vec::new(),
        result: Class::Int,
        ..Function::default()
    };
    let (buf, pending, data) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
    let mut entry = Block::new("entry");
    entry.insts.push(Inst {
        op: Opcode::DataAddr,
        dst: buf,
        target: STDOUT_BUFFER.to_owned(),
        ..Inst::default()
    });
    entry.insts.push(Inst::new(Opcode::Load, pending, buf, Value::Imm(0)));
    entry.term = Term::if_branch(Cond::Gt, pending, Value::Imm(0), "do_flush", "done");

    let mut do_flush = Block::new("do_flush");
    let mut st0 = Inst::new(Opcode::Store, Value::None, buf, Value::Imm(0));
    st0.c = Value::Imm(0);
    do_flush.insts.push(st0);
    do_flush.insts.push(Inst::new(Opcode::Add, data, buf, Value::Imm(8)));
    do_flush.insts.push(Inst::call(
        Value::None,
        RT_WRITE_ALL,
        SmallVec::from_slice(&[Value::Imm(1), data, pending]),
    ));
    do_flush.term = Term::branch("done");

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, do_flush, done];
    f
}

/// `hi%out(fd, ptr, len)` — buffers writes to fd 1 in `hi%stdout`, direct write for other fds.
pub fn build_out_runtime(rodata: &mut RodataPool) -> Function {
    build_out_runtime_with(rodata, false)
}

fn build_out_runtime_with(rodata: &mut RodataPool, threaded: bool) -> Function {
    if threaded {
        let mut f = Function {
            name: RT_OUT.to_owned(),
            params: vec![Class::Int, Class::Int, Class::Int],
            result: Class::Int,
            ..Function::default()
        };
        let (fd, ptr, len) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
        let mut entry = Block::new("entry");
        entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
        entry.insts.push(Inst::new(Opcode::LoadParam, ptr, Value::None, Value::Imm(1)));
        entry.insts.push(Inst::new(Opcode::LoadParam, len, Value::None, Value::Imm(2)));
        entry.insts.push(Inst::call(Value::None, RT_LOCK, SmallVec::new()));
        entry.insts.push(Inst::call(
            Value::None,
            RT_WRITE_ALL,
            SmallVec::from_slice(&[fd, ptr, len]),
        ));
        entry.insts.push(Inst::call(Value::None, RT_UNLOCK, SmallVec::new()));
        entry.term = Term::ret(Value::Imm(0));
        f.blocks = vec![entry];
        return f;
    }
    rodata.bss_symbol(STDOUT_BUFFER, 8 + STDOUT_CAPACITY);
    let mut f = Function {
        name: RT_OUT.to_owned(),
        params: vec![Class::Int, Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (fd, ptr, len, buf, pend, data, sum, i, i2, ch, dst_off) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
        Value::VReg(8), Value::VReg(9), Value::VReg(10),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, ptr, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::LoadParam, len, Value::None, Value::Imm(2)));
    entry.term = Term::if_branch(Cond::Eq, fd, Value::Imm(1), "buf_check", "direct");

    let mut direct = Block::new("direct");
    direct.insts.push(Inst::call(
        Value::None,
        RT_WRITE_ALL,
        SmallVec::from_slice(&[fd, ptr, len]),
    ));
    direct.term = Term::ret(Value::Imm(0));

    let mut buf_check = Block::new("buf_check");
    buf_check.insts.push(Inst {
        op: Opcode::DataAddr,
        dst: buf,
        target: STDOUT_BUFFER.to_owned(),
        ..Inst::default()
    });
    buf_check.insts.push(Inst::new(Opcode::Load, pend, buf, Value::Imm(0)));
    buf_check.insts.push(Inst::new(Opcode::Add, sum, pend, len));
    buf_check.term = Term::if_branch(
        Cond::Le,
        sum,
        Value::Imm(STDOUT_CAPACITY as u64),
        "copy_setup",
        "flush_and_direct",
    );

    let mut flush_and_direct = Block::new("flush_and_direct");
    flush_and_direct.insts.push(Inst::call(Value::None, RT_FLUSH, SmallVec::new()));
    flush_and_direct.insts.push(Inst::call(
        Value::None,
        RT_WRITE_ALL,
        SmallVec::from_slice(&[Value::Imm(1), ptr, len]),
    ));
    flush_and_direct.term = Term::ret(Value::Imm(0));

    let mut copy_setup = Block::new("copy_setup");
    copy_setup.insts.push(Inst::new(Opcode::Add, data, buf, Value::Imm(8)));
    copy_setup.term = Term::branch("copy_lp");

    let mut copy_lp = Block::new("copy_lp");
    copy_lp.insts.push(Inst::phi(
        i,
        vec![
            PhiArg { pred: "copy_setup".into(), value: Value::Imm(0) },
            PhiArg { pred: "copy_step".into(), value: i2 },
        ],
    ));
    copy_lp.term = Term::if_branch(Cond::Lt, i, len, "copy_step", "copy_done");

    let mut copy_step = Block::new("copy_step");
    copy_step.insts.push(Inst::new(Opcode::LoadByte, ch, ptr, i));
    copy_step.insts.push(Inst::new(Opcode::Add, dst_off, pend, i));
    let mut stb = Inst::new(Opcode::StoreByte, Value::None, data, dst_off);
    stb.c = ch;
    copy_step.insts.push(stb);
    copy_step.insts.push(Inst::new(Opcode::Add, i2, i, Value::Imm(1)));
    copy_step.term = Term::branch("copy_lp");

    let mut copy_done = Block::new("copy_done");
    let mut st_sum = Inst::new(Opcode::Store, Value::None, buf, Value::Imm(0));
    st_sum.c = sum;
    copy_done.insts.push(st_sum);
    copy_done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![
        entry,
        direct,
        buf_check,
        flush_and_direct,
        copy_setup,
        copy_lp,
        copy_step,
        copy_done,
    ];
    f
}

/// `hi%writeChar(fd, codepoint)`: encodes a Unicode scalar value in UTF-8 (1..4 bytes) and writes it.
pub fn build_write_char_runtime(rodata: &mut RodataPool) -> Function {
    build_write_char_runtime_with(rodata, false)
}

fn build_write_char_runtime_with(rodata: &mut RodataPool, threaded: bool) -> Function {
    if !threaded {
        rodata.bss_symbol(DIGITS_BUFFER, 32);
    }
    let mut f = Function {
        name: RT_WRITE_CHAR.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (fd, cp, buf) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, cp, Value::None, Value::Imm(1)));
    if threaded {
        entry.insts.push(Inst::new(Opcode::Alloc, buf, Value::Imm(4), Value::None));
    } else {
        entry.insts.push(Inst {
            op: Opcode::DataAddr,
            dst: buf,
            target: DIGITS_BUFFER.to_owned(),
            ..Inst::default()
        });
    }
    entry.term = Term::if_branch(Cond::Lt, cp, Value::Imm(0x80), "utf8_1", "check_2");

    let mut utf8_1 = Block::new("utf8_1");
    let mut s0 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(0));
    s0.c = cp;
    utf8_1.insts.push(s0);
    utf8_1.insts.push(Inst::call(
        Value::None,
        RT_OUT,
        SmallVec::from_slice(&[fd, buf, Value::Imm(1)]),
    ));
    utf8_1.term = Term::ret(Value::Imm(0));

    let mut check_2 = Block::new("check_2");
    check_2.term = Term::if_branch(Cond::Lt, cp, Value::Imm(0x800), "utf8_2", "check_3");

    let mut utf8_2 = Block::new("utf8_2");
    let (t1, b0, t2, b1) = (Value::VReg(3), Value::VReg(4), Value::VReg(5), Value::VReg(6));
    utf8_2.insts.push(Inst::new(Opcode::Sar, t1, cp, Value::Imm(6)));
    utf8_2.insts.push(Inst::new(Opcode::Or, b0, t1, Value::Imm(0xC0)));
    utf8_2.insts.push(Inst::new(Opcode::And, t2, cp, Value::Imm(0x3F)));
    utf8_2.insts.push(Inst::new(Opcode::Or, b1, t2, Value::Imm(0x80)));
    let mut st0 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(0));
    st0.c = b0;
    let mut st1 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(1));
    st1.c = b1;
    utf8_2.insts.extend([st0, st1]);
    utf8_2.insts.push(Inst::call(
        Value::None,
        RT_OUT,
        SmallVec::from_slice(&[fd, buf, Value::Imm(2)]),
    ));
    utf8_2.term = Term::ret(Value::Imm(0));

    let mut check_3 = Block::new("check_3");
    check_3.term = Term::if_branch(Cond::Lt, cp, Value::Imm(0x10000), "utf8_3", "utf8_4");

    let mut utf8_3 = Block::new("utf8_3");
    let (s12, c0, s6, m6, c1, m0, c2) = (
        Value::VReg(7), Value::VReg(8), Value::VReg(9), Value::VReg(10),
        Value::VReg(11), Value::VReg(12), Value::VReg(13),
    );
    utf8_3.insts.push(Inst::new(Opcode::Sar, s12, cp, Value::Imm(12)));
    utf8_3.insts.push(Inst::new(Opcode::Or, c0, s12, Value::Imm(0xE0)));
    utf8_3.insts.push(Inst::new(Opcode::Sar, s6, cp, Value::Imm(6)));
    utf8_3.insts.push(Inst::new(Opcode::And, m6, s6, Value::Imm(0x3F)));
    utf8_3.insts.push(Inst::new(Opcode::Or, c1, m6, Value::Imm(0x80)));
    utf8_3.insts.push(Inst::new(Opcode::And, m0, cp, Value::Imm(0x3F)));
    utf8_3.insts.push(Inst::new(Opcode::Or, c2, m0, Value::Imm(0x80)));
    let mut q0 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(0));
    q0.c = c0;
    let mut q1 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(1));
    q1.c = c1;
    let mut q2 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(2));
    q2.c = c2;
    utf8_3.insts.extend([q0, q1, q2]);
    utf8_3.insts.push(Inst::call(
        Value::None,
        RT_OUT,
        SmallVec::from_slice(&[fd, buf, Value::Imm(3)]),
    ));
    utf8_3.term = Term::ret(Value::Imm(0));

    let mut utf8_4 = Block::new("utf8_4");
    let (u18, d0, u12, m12, d1, u6, m6b, d2, m0b, d3) = (
        Value::VReg(14), Value::VReg(15), Value::VReg(16), Value::VReg(17), Value::VReg(18),
        Value::VReg(19), Value::VReg(20), Value::VReg(21), Value::VReg(22), Value::VReg(23),
    );
    utf8_4.insts.push(Inst::new(Opcode::Sar, u18, cp, Value::Imm(18)));
    utf8_4.insts.push(Inst::new(Opcode::Or, d0, u18, Value::Imm(0xF0)));
    utf8_4.insts.push(Inst::new(Opcode::Sar, u12, cp, Value::Imm(12)));
    utf8_4.insts.push(Inst::new(Opcode::And, m12, u12, Value::Imm(0x3F)));
    utf8_4.insts.push(Inst::new(Opcode::Or, d1, m12, Value::Imm(0x80)));
    utf8_4.insts.push(Inst::new(Opcode::Sar, u6, cp, Value::Imm(6)));
    utf8_4.insts.push(Inst::new(Opcode::And, m6b, u6, Value::Imm(0x3F)));
    utf8_4.insts.push(Inst::new(Opcode::Or, d2, m6b, Value::Imm(0x80)));
    utf8_4.insts.push(Inst::new(Opcode::And, m0b, cp, Value::Imm(0x3F)));
    utf8_4.insts.push(Inst::new(Opcode::Or, d3, m0b, Value::Imm(0x80)));
    let mut r0 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(0));
    r0.c = d0;
    let mut r1 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(1));
    r1.c = d1;
    let mut r2 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(2));
    r2.c = d2;
    let mut r3 = Inst::new(Opcode::StoreByte, Value::None, buf, Value::Imm(3));
    r3.c = d3;
    utf8_4.insts.extend([r0, r1, r2, r3]);
    utf8_4.insts.push(Inst::call(
        Value::None,
        RT_OUT,
        SmallVec::from_slice(&[fd, buf, Value::Imm(4)]),
    ));
    utf8_4.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, utf8_1, check_2, utf8_2, check_3, utf8_3, utf8_4];
    f
}

/// `hi%readAll(fd) -> String`: reads from `fd` into an arena string until EOF.
pub fn build_read_all_runtime() -> Function {
    let mut f = Function {
        name: RT_READ_ALL.to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (fd, blk, dst, pos, p, rem, n, pos2) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6), Value::VReg(7),
    );
    let cap_bytes: u64 = 4096;
    let cap_words: u64 = cap_bytes / 8 + 2;

    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::Alloc, blk, Value::Imm(cap_words), Value::None));
    entry.insts.push(Inst::new(Opcode::Add, dst, blk, Value::Imm(8)));
    entry.term = Term::branch("lp");

    let mut lp = Block::new("lp");
    lp.insts.push(Inst::phi(
        pos,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "step".into(), value: pos2 },
        ],
    ));
    lp.term = Term::if_branch(Cond::Lt, pos, Value::Imm(cap_bytes), "step", "done");

    let mut step = Block::new("step");
    step.insts.push(Inst::new(Opcode::Add, p, dst, pos));
    step.insts.push(Inst::new(Opcode::Sub, rem, Value::Imm(cap_bytes), pos));
    step.insts.push(Inst {
        op: Opcode::Sys,
        dst: n,
        target: "read".to_owned(),
        args: SmallVec::from_slice(&[fd, p, rem]),
        ..Inst::default()
    });
    step.insts.push(Inst::new(Opcode::Add, pos2, pos, n));
    step.term = Term::if_branch(Cond::Gt, n, Value::Imm(0), "lp", "done");

    let mut done = Block::new("done");
    let mut st_len = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(0));
    st_len.c = pos;
    let mut st_nul = Inst::new(Opcode::StoreByte, Value::None, dst, pos);
    st_nul.c = Value::Imm(0);
    done.insts.extend([st_len, st_nul]);
    done.term = Term::ret(dst);

    f.blocks = vec![entry, lp, step, done];
    f
}

/// `hi%open(path, mode) -> fd`: mode 0=read (`open`), 1=create (`create`), 2=append (`append`), 3=dir (`opendir`).
pub fn build_open_runtime() -> Function {
    let mut f = Function {
        name: RT_OPEN.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (path, mode, len, r0, r1, r2, r3) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3),
        Value::VReg(4), Value::VReg(5), Value::VReg(6),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, path, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, mode, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, len, path, Value::Imm(u64::MAX)));
    entry.term = Term::if_branch(Cond::Eq, mode, Value::Imm(0), "m_read", "c1");

    let mut m_read = Block::new("m_read");
    m_read.insts.push(Inst {
        op: Opcode::Sys,
        dst: r0,
        target: "open".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    m_read.term = Term::ret(r0);

    let mut c1 = Block::new("c1");
    c1.term = Term::if_branch(Cond::Eq, mode, Value::Imm(1), "m_create", "c2");

    let mut m_create = Block::new("m_create");
    m_create.insts.push(Inst {
        op: Opcode::Sys,
        dst: r1,
        target: "create".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    m_create.term = Term::ret(r1);

    let mut c2 = Block::new("c2");
    c2.term = Term::if_branch(Cond::Eq, mode, Value::Imm(2), "m_append", "m_dir");

    let mut m_append = Block::new("m_append");
    m_append.insts.push(Inst {
        op: Opcode::Sys,
        dst: r2,
        target: "append".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    m_append.term = Term::ret(r2);

    let mut m_dir = Block::new("m_dir");
    m_dir.insts.push(Inst {
        op: Opcode::Sys,
        dst: r3,
        target: "opendir".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    m_dir.term = Term::ret(r3);

    f.blocks = vec![entry, m_read, c1, m_create, c2, m_append, m_dir];
    f
}

/// `hi%put(fd, str) -> Int`: writes `str` to `fd`, returns bytes written or `< 0` on error.
pub fn build_put_runtime() -> Function {
    let mut f = Function {
        name: RT_PUT.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (fd, s, len, res) = (Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3));
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, s, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, len, s, Value::Imm(u64::MAX)));
    entry.insts.push(Inst {
        op: Opcode::Sys,
        dst: res,
        target: "write".to_owned(),
        args: SmallVec::from_slice(&[fd, s, len]),
        ..Inst::default()
    });
    entry.term = Term::ret(res);
    f.blocks = vec![entry];
    f
}

/// `hi%stat(path, field) -> Int`: calls `statx(path, len, buf)` and returns requested field
/// (`0` = size in bytes, `1` = kind (`0`=file, `1`=dir, `2`=other), `2` = mtime ns) or `< 0` on error.
pub fn build_stat_runtime() -> Function {
    let mut f = Function {
        name: RT_STAT.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (path, field, len, buf, rc, sz) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4), Value::VReg(5),
    );
    let (b0, b1, hi, mode, ftype, is_file, is_dir, kind_res) = (
        Value::VReg(6), Value::VReg(7), Value::VReg(8), Value::VReg(9),
        Value::VReg(10), Value::VReg(11), Value::VReg(12), Value::VReg(13),
    );
    let (sec, nsec_w, nsec, sec_ns, mtime) = (
        Value::VReg(14), Value::VReg(15), Value::VReg(16), Value::VReg(17), Value::VReg(18),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, path, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, field, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, len, path, Value::Imm(u64::MAX)));
    entry.insts.push(Inst::new(Opcode::Alloc, buf, Value::Imm(32), Value::None)); // 256-byte struct statx
    entry.insts.push(Inst {
        op: Opcode::Sys,
        dst: rc,
        target: "statx".to_owned(),
        args: SmallVec::from_slice(&[path, len, buf]),
        ..Inst::default()
    });
    entry.term = Term::if_branch(Cond::Lt, rc, Value::Imm(0), "err", "ok");

    let mut err = Block::new("err");
    err.term = Term::ret(rc);

    let mut ok = Block::new("ok");
    ok.term = Term::if_branch(Cond::Eq, field, Value::Imm(0), "f_size", "not_size");

    let mut f_size = Block::new("f_size");
    // Linux struct statx: stx_size at byte offset 40 (word 5)
    f_size.insts.push(Inst::new(Opcode::Load, sz, buf, Value::Imm(5)));
    f_size.term = Term::ret(sz);

    let mut not_size = Block::new("not_size");
    not_size.term = Term::if_branch(Cond::Eq, field, Value::Imm(1), "f_kind", "f_mtime");

    let mut f_kind = Block::new("f_kind");
    // Linux struct statx: u16 stx_mode at byte offset 28..29; S_IFMT=0o170000, S_IFREG=0o100000->0, S_IFDIR=0o040000->1
    f_kind.insts.push(Inst::new(Opcode::LoadByte, b0, buf, Value::Imm(28)));
    f_kind.insts.push(Inst::new(Opcode::LoadByte, b1, buf, Value::Imm(29)));
    f_kind.insts.push(Inst::new(Opcode::Shl, hi, b1, Value::Imm(8)));
    f_kind.insts.push(Inst::new(Opcode::Or, mode, b0, hi));
    f_kind.insts.push(Inst::new(Opcode::And, ftype, mode, Value::Imm(0o170000)));
    f_kind.insts.push(Inst {
        op: Opcode::Select,
        cmp: Cond::Eq,
        dst: is_dir,
        a: ftype,
        b: Value::Imm(0o040000),
        c: Value::Imm(1),
        d: Value::Imm(2),
        ..Inst::default()
    });
    f_kind.insts.push(Inst {
        op: Opcode::Select,
        cmp: Cond::Eq,
        dst: kind_res,
        a: ftype,
        b: Value::Imm(0o100000),
        c: Value::Imm(0),
        d: is_dir,
        ..Inst::default()
    });
    let _ = is_file;
    f_kind.term = Term::ret(kind_res);

    let mut f_mtime = Block::new("f_mtime");
    // Linux struct statx: stx_mtime.tv_sec at offset 64 (word 8), tv_nsec (u32) at offset 72 (word 9 low 32)
    f_mtime.insts.push(Inst::new(Opcode::Load, sec, buf, Value::Imm(8)));
    f_mtime.insts.push(Inst::new(Opcode::Load, nsec_w, buf, Value::Imm(9)));
    f_mtime.insts.push(Inst::new(Opcode::And, nsec, nsec_w, Value::Imm(0xffff_ffff)));
    f_mtime.insts.push(Inst::new(Opcode::Mul, sec_ns, sec, Value::Imm(1_000_000_000)));
    f_mtime.insts.push(Inst::new(Opcode::Add, mtime, sec_ns, nsec));
    f_mtime.term = Term::ret(mtime);

    f.blocks = vec![entry, err, ok, f_size, not_size, f_kind, f_mtime];
    f
}

/// `hi%unlink(path, is_dir) -> Int`: removes file (`unlink`) or directory (`rmdir`).
pub fn build_unlink_runtime() -> Function {
    let mut f = Function {
        name: RT_UNLINK.to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (path, is_dir, len, r0, r1) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, path, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::LoadParam, is_dir, Value::None, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Load, len, path, Value::Imm(u64::MAX)));
    entry.term = Term::if_branch(Cond::NZ, is_dir, Value::None, "do_rmdir", "do_unlink");

    let mut do_rmdir = Block::new("do_rmdir");
    do_rmdir.insts.push(Inst {
        op: Opcode::Sys,
        dst: r0,
        target: "rmdir".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    do_rmdir.term = Term::ret(r0);

    let mut do_unlink = Block::new("do_unlink");
    do_unlink.insts.push(Inst {
        op: Opcode::Sys,
        dst: r1,
        target: "unlink".to_owned(),
        args: SmallVec::from_slice(&[path, len]),
        ..Inst::default()
    });
    do_unlink.term = Term::ret(r1);

    f.blocks = vec![entry, do_rmdir, do_unlink];
    f
}

/// `hi%readDir(fd) -> String`: reads `linux_dirent64` directory entries via `getdents`
/// and emits NUL-terminated entry names (excluding `"."` and `".."`) into an arena string.
pub fn build_read_dir_runtime() -> Function {
    let mut f = Function {
        name: RT_READ_DIR.to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (
        fd, raw, blk, dst, n, off, out_pos, off16, off17, rl0, rl1, rl_hi, reclen, off19,
        name_ptr, b0, b1, b2, k, cur_out, ch, k2, cur_out2, out_after, out_next, off_next,
    ) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4),
        Value::VReg(5), Value::VReg(6), Value::VReg(7), Value::VReg(8), Value::VReg(9),
        Value::VReg(10), Value::VReg(11), Value::VReg(12), Value::VReg(13), Value::VReg(14),
        Value::VReg(15), Value::VReg(16), Value::VReg(17), Value::VReg(18), Value::VReg(19),
        Value::VReg(20), Value::VReg(21), Value::VReg(22), Value::VReg(23), Value::VReg(24),
        Value::VReg(25),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, fd, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::Alloc, raw, Value::Imm(1024), Value::None));
    entry.insts.push(Inst::new(Opcode::Alloc, blk, Value::Imm(1026), Value::None));
    entry.insts.push(Inst::new(Opcode::Add, dst, blk, Value::Imm(8)));
    entry.insts.push(Inst {
        op: Opcode::Sys,
        dst: n,
        target: "getdents".to_owned(),
        args: SmallVec::from_slice(&[fd, raw, Value::Imm(8192)]),
        ..Inst::default()
    });
    entry.term = Term::if_branch(Cond::Gt, n, Value::Imm(0), "lp", "done_empty");

    let mut done_empty = Block::new("done_empty");
    let mut st_len0 = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(0));
    st_len0.c = Value::Imm(0);
    let mut st_nul0 = Inst::new(Opcode::StoreByte, Value::None, dst, Value::Imm(0));
    st_nul0.c = Value::Imm(0);
    done_empty.insts.extend([st_len0, st_nul0]);
    done_empty.term = Term::ret(dst);

    let mut lp = Block::new("lp");
    lp.insts.push(Inst::phi(
        off,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "next".into(), value: off_next },
        ],
    ));
    lp.insts.push(Inst::phi(
        out_pos,
        vec![
            PhiArg { pred: "entry".into(), value: Value::Imm(0) },
            PhiArg { pred: "next".into(), value: out_next },
        ],
    ));
    lp.term = Term::if_branch(Cond::Lt, off, n, "rec", "done");

    let mut rec = Block::new("rec");
    rec.insts.push(Inst::new(Opcode::Add, off16, off, Value::Imm(16)));
    rec.insts.push(Inst::new(Opcode::Add, off17, off, Value::Imm(17)));
    rec.insts.push(Inst::new(Opcode::LoadByte, rl0, raw, off16));
    rec.insts.push(Inst::new(Opcode::LoadByte, rl1, raw, off17));
    rec.insts.push(Inst::new(Opcode::Shl, rl_hi, rl1, Value::Imm(8)));
    rec.insts.push(Inst::new(Opcode::Or, reclen, rl0, rl_hi));
    rec.term = Term::if_branch(Cond::Le, reclen, Value::Imm(0), "done", "check_name");

    let mut check_name = Block::new("check_name");
    check_name.insts.push(Inst::new(Opcode::Add, off19, off, Value::Imm(19)));
    check_name.insts.push(Inst::new(Opcode::Add, name_ptr, raw, off19));
    check_name.insts.push(Inst::new(Opcode::LoadByte, b0, name_ptr, Value::Imm(0)));
    check_name.insts.push(Inst::new(Opcode::LoadByte, b1, name_ptr, Value::Imm(1)));
    check_name.term = Term::if_branch(Cond::Eq, b0, Value::Imm(u64::from(b'.')), "check_dot", "copy_lp");

    let mut check_dot = Block::new("check_dot");
    check_dot.term = Term::if_branch(Cond::Eq, b1, Value::Imm(0), "skip", "check_dotdot");

    let mut check_dotdot = Block::new("check_dotdot");
    check_dotdot.insts.push(Inst::new(Opcode::LoadByte, b2, name_ptr, Value::Imm(2)));
    check_dotdot.term = Term::if_branch(Cond::Eq, b1, Value::Imm(u64::from(b'.')), "check_dotdot2", "copy_lp");

    let mut check_dotdot2 = Block::new("check_dotdot2");
    check_dotdot2.term = Term::if_branch(Cond::Eq, b2, Value::Imm(0), "skip", "copy_lp");

    let mut skip = Block::new("skip");
    skip.term = Term::branch("next");

    let mut copy_lp = Block::new("copy_lp");
    copy_lp.insts.push(Inst::phi(
        k,
        vec![
            PhiArg { pred: "check_name".into(), value: Value::Imm(0) },
            PhiArg { pred: "check_dotdot".into(), value: Value::Imm(0) },
            PhiArg { pred: "check_dotdot2".into(), value: Value::Imm(0) },
            PhiArg { pred: "copy_step".into(), value: k2 },
        ],
    ));
    copy_lp.insts.push(Inst::phi(
        cur_out,
        vec![
            PhiArg { pred: "check_name".into(), value: out_pos },
            PhiArg { pred: "check_dotdot".into(), value: out_pos },
            PhiArg { pred: "check_dotdot2".into(), value: out_pos },
            PhiArg { pred: "copy_step".into(), value: cur_out2 },
        ],
    ));
    copy_lp.insts.push(Inst::new(Opcode::LoadByte, ch, name_ptr, k));
    copy_lp.term = Term::if_branch(Cond::Eq, ch, Value::Imm(0), "copy_end", "copy_check_cap");

    let mut copy_check_cap = Block::new("copy_check_cap");
    copy_check_cap.term = Term::if_branch(Cond::Lt, cur_out, Value::Imm(8191), "copy_step", "copy_end");

    let mut copy_step = Block::new("copy_step");
    let mut st_ch = Inst::new(Opcode::StoreByte, Value::None, dst, cur_out);
    st_ch.c = ch;
    copy_step.insts.push(st_ch);
    copy_step.insts.push(Inst::new(Opcode::Add, k2, k, Value::Imm(1)));
    copy_step.insts.push(Inst::new(Opcode::Add, cur_out2, cur_out, Value::Imm(1)));
    copy_step.term = Term::branch("copy_lp");

    let mut copy_end = Block::new("copy_end");
    let mut st_sep = Inst::new(Opcode::StoreByte, Value::None, dst, cur_out);
    st_sep.c = Value::Imm(0);
    copy_end.insts.push(st_sep);
    copy_end.insts.push(Inst::new(Opcode::Add, out_after, cur_out, Value::Imm(1)));
    copy_end.term = Term::branch("next");

    let mut next = Block::new("next");
    next.insts.push(Inst::phi(
        out_next,
        vec![
            PhiArg { pred: "skip".into(), value: out_pos },
            PhiArg { pred: "copy_end".into(), value: out_after },
        ],
    ));
    next.insts.push(Inst::new(Opcode::Add, off_next, off, reclen));
    next.term = Term::branch("lp");

    let mut done = Block::new("done");
    let mut st_len = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(0));
    st_len.c = out_pos;
    let mut st_nul = Inst::new(Opcode::StoreByte, Value::None, dst, out_pos);
    st_nul.c = Value::Imm(0);
    done.insts.extend([st_len, st_nul]);
    done.term = Term::ret(dst);

    f.blocks = vec![
        entry, done_empty, lp, rec, check_name, check_dot, check_dotdot, check_dotdot2,
        skip, copy_lp, copy_check_cap, copy_step, copy_end, next, done,
    ];
    f
}

/// `hi%args(_) -> String`: joins command-line arguments from `Argv` separated by `'\0'`.
pub fn build_args_runtime() -> Function {
    let mut f = Function {
        name: RT_ARGS.to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (unused, blk, dst) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, unused, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::Alloc, blk, Value::Imm(2), Value::None));
    let mut st0 = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(0));
    st0.c = Value::Imm(0);
    let mut st1 = Inst::new(Opcode::Store, Value::None, blk, Value::Imm(1));
    st1.c = Value::Imm(0);
    entry.insts.extend([st0, st1]);
    entry.insts.push(Inst::new(Opcode::Add, dst, blk, Value::Imm(8)));
    entry.term = Term::ret(dst);
    f.blocks = vec![entry];
    f
}

/// `hi%environ(_) -> String`: returns environment entries string.
pub fn build_environ_runtime() -> Function {
    let mut f = build_args_runtime();
    f.name = RT_ENVIRON.to_owned();
    f
}

/// `hi%clock(clk_id) -> Int`: calls `clock_gettime(clk_id, ts)` and returns `sec * 1_000_000_000 + nsec`.
pub fn build_clock_runtime() -> Function {
    let mut f = Function {
        name: RT_CLOCK.to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (clk, ts, sec, nsec, mul, total) = (
        Value::VReg(0), Value::VReg(1), Value::VReg(2), Value::VReg(3), Value::VReg(4), Value::VReg(5),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, clk, Value::None, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::Alloc, ts, Value::Imm(2), Value::None));
    entry.insts.push(Inst {
        op: Opcode::Sys,
        target: "clock_gettime".to_owned(),
        args: SmallVec::from_slice(&[clk, ts]),
        ..Inst::default()
    });
    entry.insts.push(Inst::new(Opcode::Load, sec, ts, Value::Imm(0)));
    entry.insts.push(Inst::new(Opcode::Load, nsec, ts, Value::Imm(1)));
    entry.insts.push(Inst::new(Opcode::Mul, mul, sec, Value::Imm(1_000_000_000)));
    entry.insts.push(Inst::new(Opcode::Add, total, mul, nsec));
    entry.term = Term::ret(total);
    f.blocks = vec![entry];
    f
}

/// `hi%sleep(nanos) -> Unit`: sleeps for at least `nanos` nanoseconds on
/// `CLOCK_MONOTONIC`, retrying `nanosleep(ts)` until the monotonic deadline is
/// reached (handles Linux `EINTR` and coarse-tick WASI `poll_oneoff` wakeups).
pub fn build_sleep_runtime() -> Function {
    let mut f = Function {
        name: RT_SLEEP.to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        ..Function::default()
    };
    let (
        ns, ts, sec0, nsec0, mul0, start, deadline, rem, sec1, nsec1, sec2, nsec2, mul2, now,
        rem_next,
    ) = (
        Value::VReg(0),
        Value::VReg(1),
        Value::VReg(2),
        Value::VReg(3),
        Value::VReg(4),
        Value::VReg(5),
        Value::VReg(6),
        Value::VReg(7),
        Value::VReg(8),
        Value::VReg(9),
        Value::VReg(10),
        Value::VReg(11),
        Value::VReg(12),
        Value::VReg(13),
        Value::VReg(14),
    );
    let mut entry = Block::new("entry");
    entry.insts.push(Inst::new(Opcode::LoadParam, ns, Value::None, Value::Imm(0)));
    entry.term = Term::if_branch(Cond::Le, ns, Value::Imm(0), "done", "init");

    let mut init = Block::new("init");
    init.insts.push(Inst::new(Opcode::Alloc, ts, Value::Imm(2), Value::None));
    init.insts.push(Inst {
        op: Opcode::Sys,
        target: "clock_gettime".to_owned(),
        args: SmallVec::from_slice(&[Value::Imm(1), ts]),
        ..Inst::default()
    });
    init.insts.push(Inst::new(Opcode::Load, sec0, ts, Value::Imm(0)));
    init.insts.push(Inst::new(Opcode::Load, nsec0, ts, Value::Imm(1)));
    init.insts.push(Inst::new(Opcode::Mul, mul0, sec0, Value::Imm(1_000_000_000)));
    init.insts.push(Inst::new(Opcode::Add, start, mul0, nsec0));
    init.insts.push(Inst::new(Opcode::Add, deadline, start, ns));
    init.term = Term::branch("do_sleep");

    let mut do_sleep = Block::new("do_sleep");
    do_sleep.insts.push(Inst::phi(
        rem,
        vec![
            PhiArg { pred: "init".into(), value: ns },
            PhiArg { pred: "do_sleep".into(), value: rem_next },
        ],
    ));
    do_sleep.insts.push(Inst::new(Opcode::Div, sec1, rem, Value::Imm(1_000_000_000)));
    do_sleep.insts.push(Inst::new(Opcode::Mod, nsec1, rem, Value::Imm(1_000_000_000)));
    let mut s0 = Inst::new(Opcode::Store, Value::None, ts, Value::Imm(0));
    s0.c = sec1;
    let mut s1 = Inst::new(Opcode::Store, Value::None, ts, Value::Imm(1));
    s1.c = nsec1;
    do_sleep.insts.extend([s0, s1]);
    do_sleep.insts.push(Inst {
        op: Opcode::Sys,
        target: "nanosleep".to_owned(),
        args: SmallVec::from_slice(&[ts]),
        ..Inst::default()
    });
    do_sleep.insts.push(Inst {
        op: Opcode::Sys,
        target: "clock_gettime".to_owned(),
        args: SmallVec::from_slice(&[Value::Imm(1), ts]),
        ..Inst::default()
    });
    do_sleep.insts.push(Inst::new(Opcode::Load, sec2, ts, Value::Imm(0)));
    do_sleep.insts.push(Inst::new(Opcode::Load, nsec2, ts, Value::Imm(1)));
    do_sleep.insts.push(Inst::new(Opcode::Mul, mul2, sec2, Value::Imm(1_000_000_000)));
    do_sleep.insts.push(Inst::new(Opcode::Add, now, mul2, nsec2));
    do_sleep.insts.push(Inst::new(Opcode::Sub, rem_next, deadline, now));
    do_sleep.term = Term::if_branch(Cond::Le, rem_next, Value::Imm(0), "done", "do_sleep");

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    f.blocks = vec![entry, init, do_sleep, done];
    f
}

/// Helper for checking bounds traps with `TRAP_EXIT_CODE` / `OVERFLOW_EXIT_CODE`.
#[allow(dead_code)]
const _TRAP_CODES_USED: (u64, u64) = (TRAP_EXIT_CODE, OVERFLOW_EXIT_CODE);
