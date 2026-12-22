//! CORE-to-MIR SSA lowering (`build`, `build_with_mode`), data representation
//! selection (enum, unboxed, `@[repr(sentinel, n)]`, packed bitfields, tagless
//! single-ctor/pair, boxed), FP² `reuse%cell`, dense lookup tables, C18 entry
//! wrapper, runtime helpers, region evacuation, C FFI (C21), Closure ABI (C22),
//! whole-matrix tensor e-graph, eBPF/freestanding metadata, and PGO profiling.

use std::collections::BTreeMap;
use std::path::Path;

use hi_base::{DetHashMap, DetHashSet, Span, det_map, det_set};
use hi_kernel::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, Binding, DIV_UNCHECKED, Decl,
    MOD_UNCHECKED, ModuleData, PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind,
    Term as CoreTerm, TermKind as CoreKind,
};
use smallvec::SmallVec;

use crate::cabi::{
    CCallPlan, build_c_export_wrapper, build_closure_indirect_caller, plan_module_c_ffi,
};
use crate::cpu::arch_features;
use crate::evacuate::{
    EvacShape, RT_EVAC_PREFIX, RT_REGION_PREFIX, build_evac_runtime, evac_key, register_evac_shape,
};
use crate::io_runtime::{
    POW_WORKER, RT_ARGS, RT_CLOCK, RT_ENVIRON, RT_OPEN, RT_OUT, RT_PUT, RT_READ_ALL, RT_READ_DIR,
    RT_SLEEP, RT_STAT, RT_STR_CONCAT, RT_STR_EQ, RT_UNLINK, RT_WRITE_CHAR, RT_WRITE_INT,
    RT_WRITE_INT_IO, build_entry_wrapper_c18, build_runtime_function_with, entry_of,
};
use crate::ops::{eval_op, is_set_op, safe_divisor};
use crate::tensor::{MatShape, TensorGraph, TensorOp};
use crate::types::{
    ATOMIC_ADD, ATOMIC_CAS, ATOMIC_GET, ATOMIC_SET, BPFMap, BPFProgram, Block, BuildInputs, CConv,
    CHANNEL_EMPTY_EXIT_CODE, CHANNEL_FULL_EXIT_CODE, Class, Cond, DIV_ZERO_EXIT_CODE,
    DataReprCounts, EgLaw, Facts, Features, FuncSource, Function, GENERATION_EXIT_CODE, Inst,
    Interrupt, MirError, Module, Opcode, PhiArg, Profiling, RodataPool, TRAP_EXIT_CODE, Target,
    Term, UNCAUGHT_STRING_EXIT_CODE, Value,
};

const MAX_LOWER_DEPTH: usize = 256;

// ---------------------------------------------------------------------------
// Data layout (enum / unboxed / sentinel / packed bitfields / tagless / boxed)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DataRepr {
    Enum,
    Unboxed,
    /// Unboxed sentinel: nullary ctor is `sentinel`, payload ctor is direct value (if unboxed_sentinel)
    /// or 1-word box (default).
    Sentinel {
        sentinel: u64,
        unboxed_payload: bool,
    },
    /// Packed bitfield: tag in low `tag_bits`, payload shifted left by `tag_bits`!
    Packed {
        tag_bits: u32,
    },
    /// Tagless single-constructor record / pair: no tag word, fields start at index 0!
    Tagless,
    Boxed,
}

#[derive(Debug, Clone)]
struct CtorLayout {
    repr: DataRepr,
    tag: u64,
    arity: usize,
}

#[derive(Debug, Default)]
struct DataLayout {
    by_ctor: DetHashMap<String, CtorLayout>,
    counts: DataReprCounts,
    rodata: RodataPool,
    spans: Vec<Span>,
    span_idx: DetHashMap<Span, i32>,
    evac_shapes: BTreeMap<String, EvacShape>,
    needed_evac_keys: DetHashSet<String>,
    needed_indirect_arities: DetHashSet<usize>,
}

impl DataLayout {
    fn from_module(md: &ModuleData) -> Self {
        let mut dl = Self::default();
        // Structural pair is tagless (fields at 0 and 1); sum is boxed tagged (tag at 0, field at 1).
        dl.by_ctor.insert(
            "%Pair".to_owned(),
            CtorLayout {
                repr: DataRepr::Tagless,
                tag: 0,
                arity: 2,
            },
        );
        dl.by_ctor.insert(
            "%Inl".to_owned(),
            CtorLayout {
                repr: DataRepr::Boxed,
                tag: 0,
                arity: 1,
            },
        );
        dl.by_ctor.insert(
            "%Inr".to_owned(),
            CtorLayout {
                repr: DataRepr::Boxed,
                tag: 1,
                arity: 1,
            },
        );

        for d in &md.decls {
            if d.kind != "data" || d.ctors.is_empty() {
                continue;
            }
            let arities: Vec<usize> = d
                .ctors
                .iter()
                .map(|c| c.ty.as_deref().map_or(0, count_pi_params))
                .collect();
            let all_nullary = arities.iter().all(|&a| a == 0);

            // Check explicit `@[repr(sentinel, n)]` attribute for unboxed sentinels!
            let explicit_sentinel: Option<u64> = d.attr_args("repr").and_then(|args| {
                if args.first().is_some_and(|a| a == "sentinel") {
                    args.get(1)
                        .and_then(|s| s.parse::<i64>().ok())
                        .map(|n| n as u64)
                        .or(Some(u64::MAX))
                } else {
                    None
                }
            });

            let repr = if all_nullary {
                dl.counts.r#enum += 1;
                DataRepr::Enum
            } else if d.ctors.len() == 1 && arities[0] == 1 {
                dl.counts.unboxed += 1;
                DataRepr::Unboxed
            } else if d.ctors.len() == 1 && arities[0] >= 2 {
                // Single-constructor multi-field record: tagless layout (no tag word)!
                dl.counts.boxed += 1;
                DataRepr::Tagless
            } else if let Some(sent) = explicit_sentinel
                && d.ctors.len() == 2
                && arities.contains(&0)
                && arities.contains(&1)
            {
                dl.counts.sentinel += 1;
                DataRepr::Sentinel {
                    sentinel: sent,
                    unboxed_payload: true,
                }
            } else if d.ctors.len() == 2 && arities.contains(&0) && arities.contains(&1) {
                dl.counts.sentinel += 1;
                DataRepr::Sentinel {
                    sentinel: 0,
                    unboxed_payload: false,
                }
            } else if d.attr_args("repr")
                .is_some_and(|a| a.first().is_some_and(|s| s == "packed"))
                && d.ctors.len() <= 4
                && arities.iter().all(|&a| a <= 1)
            {
                dl.counts.packed += 1;
                DataRepr::Packed { tag_bits: 2 }
            } else {
                dl.counts.boxed += 1;
                DataRepr::Boxed
            };
            for (i, c) in d.ctors.iter().enumerate() {
                dl.by_ctor.insert(
                    c.name.clone(),
                    CtorLayout {
                        repr,
                        tag: i as u64,
                        arity: arities[i],
                    },
                );
            }
        }
        dl
    }

    fn span_id(&mut self, sp: Span) -> i32 {
        if sp == Span::ZERO {
            return 0;
        }
        if let Some(&id) = self.span_idx.get(&sp) {
            return id;
        }
        self.spans.push(sp);
        let id = self.spans.len() as i32;
        self.span_idx.insert(sp, id);
        id
    }
}

fn count_pi_params(mut t: &CoreTerm) -> usize {
    let mut n = 0;
    while t.kind == CoreKind::Pi && !t.binds.is_empty() && !t.args.is_empty() {
        for b in &t.binds {
            if b.mult != hi_base::Mult::Erased && !b.implicit && !b.instance {
                n += 1;
            }
        }
        t = &t.args[0];
    }
    n
}

// ---------------------------------------------------------------------------
// Kernel-proved Laws -> `EgLaw`
// ---------------------------------------------------------------------------

fn core_term_to_bv(t: &CoreTerm, param_map: &DetHashMap<&str, u32>) -> Option<hi_bv::Expr> {
    match t.kind {
        CoreKind::Lit if matches!(t.name.as_str(), "int" | "nat" | "char") => {
            Some(hi_bv::Expr::const_val(t.value))
        }
        CoreKind::Var => param_map.get(t.name.as_str()).map(|&id| hi_bv::Expr::var(id)),
        CoreKind::Prim if t.args.len() == 2 => {
            let a = core_term_to_bv(&t.args[0], param_map)?;
            let b = core_term_to_bv(&t.args[1], param_map)?;
            match t.name.as_str() {
                "+" | "add" | PRIM_ADD_WRAP => Some(hi_bv::Expr::add(a, b)),
                "-" | "sub" | PRIM_SUB_WRAP => Some(hi_bv::Expr::sub(a, b)),
                "*" | "mul" | PRIM_MUL_WRAP => Some(hi_bv::Expr::mul(a, b)),
                "&" | "and" => Some(hi_bv::Expr::and(a, b)),
                "|" | "or" => Some(hi_bv::Expr::or(a, b)),
                "^" | "xor" => Some(hi_bv::Expr::xor(a, b)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_eg_laws(md: &ModuleData) -> Vec<EgLaw> {
    let mut out = Vec::new();
    for d in &md.decls {
        if d.kind != "law" && !d.has_attr("law") {
            continue;
        }
        let (Some(lhs_t), Some(rhs_t)) = (d.law_lhs.as_deref(), d.law_rhs.as_deref()) else {
            continue;
        };
        let mut pmap: DetHashMap<&str, u32> = det_map();
        let mut pnames = Vec::new();
        for p in &d.params {
            if !p.name.is_empty() && !pmap.contains_key(p.name.as_str()) {
                let id = pnames.len() as u32;
                pmap.insert(p.name.as_str(), id);
                pnames.push(p.name.clone());
            }
        }
        if let (Some(lbv), Some(rbv)) = (core_term_to_bv(lhs_t, &pmap), core_term_to_bv(rhs_t, &pmap)) {
            out.push(EgLaw {
                name: d.name.clone(),
                params: pnames,
                lhs: hi_bv::encode(&lbv),
                rhs: hi_bv::encode(&rbv),
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Public entry point: `build` & `build_with_mode`
// ---------------------------------------------------------------------------

/// Lowers a CORE [`ModuleData`] into SSA MIR [`Module`].
pub fn build(
    md: ModuleData,
    target: Target,
    cpu: Features,
    constants: &BTreeMap<String, u64>,
) -> Result<Module, MirError> {
    build_with_mode(md, target, cpu, constants, false)
}

/// Lowers `md` into SSA MIR; when `reference_mode` is `true`, disables all
/// builder-local optimizations (constant folding, branch comparison fusion,
/// constant `if` short-circuiting, lookup tables, safe-divisor guard elision,
/// trivial phi elision) to produce the canonical syntax-directed specification
/// used by `reference-lowering` translation validation.
pub fn build_with_mode(
    md: ModuleData,
    target: Target,
    cpu: Features,
    constants: &BTreeMap<String, u64>,
    reference_mode: bool,
) -> Result<Module, MirError> {
    build_with_opts(md, target, cpu, constants, false, reference_mode)
}

/// Lowers `md` into SSA MIR with explicit `freestanding` and `reference_mode` flags.
pub fn build_with_opts(
    mut md: ModuleData,
    target: Target,
    cpu: Features,
    constants: &BTreeMap<String, u64>,
    freestanding: bool,
    reference_mode: bool,
) -> Result<Module, MirError> {
    if !(cpu - arch_features(target)).is_empty() {
        return Err(MirError::msg(format!(
            "backend: CPU features {} do not belong to {target}",
            cpu - arch_features(target)
        )));
    }
    let core_bytes = hi_kernel::encode_module_data(&md);
    let eg_laws = extract_eg_laws(&md);

    // 1. Erase proofs, pad omitted implicit builtin type args, monomorphize,
    //    re-run in-place uniqueness on monomorphized functions, and lower closures/handlers.
    let (mut erased, _) = hi_core::erase_proofs(md);
    pad_implicit_builtin_type_args(&mut erased);
    md = hi_core::monomorphize(erased)?;
    let (md, _) = hi_core::apply_midend_pass_raw("inplace-update", md);
    let entry_name_pre = pick_entry(&md, target).map(|d| d.name.clone());
    let (md, closures, handlers_expanded) = lower_higher_order(md, entry_name_pre.as_deref())?;

    // 2. Plan C FFI declarations (`@[extern("c")]`) and C exports (`@[export("c")]`).
    let (c_externs, c_exports) = plan_module_c_ffi(&md, target)?;

    let mut layout = DataLayout::from_module(&md);

    // Collect compilable function declarations.
    let funcs: Vec<&Decl> = md
        .decls
        .iter()
        .filter(|d| d.kind != "handler" && d.body.is_some())
        .collect();
    if funcs.is_empty() && c_externs.is_empty() {
        return Err(MirError::msg(format!(
            "backend: module {:?} has no compilable function body",
            md.module
        )));
    }

    let entry = entry_name_pre
        .as_deref()
        .and_then(|name| funcs.iter().copied().find(|d| d.name == name))
        .or_else(|| pick_entry(&md, target));

    let mut by_name: DetHashMap<String, &Decl> = det_map();
    let mut workers: DetHashMap<String, String> = det_map();
    let mut taken: DetHashSet<String> = det_set();
    for d in &funcs {
        by_name.insert(d.name.clone(), *d);
        taken.insert(d.name.clone());
    }
    for (i, d) in funcs.iter().enumerate() {
        let mut wname = format!("{}$body", d.name);
        if taken.contains(&wname) {
            wname = format!("{}$body{i}", d.name);
        }
        taken.insert(wname.clone());
        workers.insert(d.name.clone(), wname);
    }

    let mut m = Module {
        entry: entry.map(|e| e.name.clone()).unwrap_or_default(),
        target,
        cpu,
        laws: eg_laws,
        closures,
        handlers_expanded,
        build_inputs: Some(BuildInputs {
            core_bytes,
            target,
            cpu,
            constants: constants.clone(),
        }),
        ..Module::default()
    };

    // Keep all bodiless `@[extern("c")]` declarations in `m.external`!
    for (ir_target, plan) in c_externs.values() {
        m.external.insert(ir_target.clone(), plan.sig.clone());
    }

    // Detect interrupts & eBPF metadata if present.
    for d in &funcs {
        if let Some(args) = d.attr_args("interrupt")
            && let Some(vec_s) = args.first()
            && let Ok(v) = vec_s.parse::<i32>()
        {
            let wn = workers[&d.name].clone();
            m.exports.push(wn.clone());
            m.interrupts.push(Interrupt { vector: v, func: wn });
        }
    }
    if target == Target::Bpf
        && let Some(ent) = entry
    {
        m.bpf = Some(extract_bpf_program(&md, ent));
    }

    // Lower entry worker and all transitively reachable functions first so we know if stdout flush is needed!
    let mut lowered_workers: Vec<Function> = Vec::new();
    let mut seen: DetHashSet<String> = det_set();
    let mut queue: Vec<&Decl> = Vec::new();
    if let Some(ent) = entry {
        queue.push(ent);
    }
    for d in &funcs {
        if d.has_attr("interrupt") || d.has_attr("export") || c_exports.contains_key(&d.name) {
            queue.push(*d);
        }
    }

    let mut qi = 0;
    while qi < queue.len() {
        let d = queue[qi];
        qi += 1;
        if !seen.insert(d.name.clone()) {
            continue;
        }
        let fn_facts = facts_for(d, constants);
        let fn_mir = lower_function(
            d,
            &workers[&d.name],
            &md,
            &by_name,
            &workers,
            &c_externs,
            fn_facts,
            &mut layout,
            target,
            reference_mode,
        )?;
        for b in &fn_mir.blocks {
            for inst in &b.insts {
                if matches!(inst.op, Opcode::Call | Opcode::Spawn | Opcode::FuncAddr) {
                    for (src_name, worker_name) in &workers {
                        if worker_name == &inst.target
                            && let Some(&callee) = by_name.get(src_name)
                            && !seen.contains(src_name)
                        {
                            queue.push(callee);
                        }
                    }
                }
            }
        }
        lowered_workers.push(fn_mir);
    }

    // Check if any lowered worker uses buffered stdout (`hi%out` or `hi%writeInt`/`hi%writeChar`),
    // so the C18 wrapper flushes it on exit!
    let needs_flush = lowered_workers.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                i.op == Opcode::Call
                    && matches!(
                        i.target.as_str(),
                        RT_OUT | RT_WRITE_INT | RT_WRITE_INT_IO | RT_WRITE_CHAR
                    )
            })
        })
    });

    if let Some(ent) = entry {
        let entry_facts = facts_for(ent, constants);
        let shape = entry_of(&md, ent, target).unwrap_or_default();
        if (freestanding || target == Target::Bpf) && !shape.args.is_empty() {
            return Err(MirError::msg(if freestanding {
                "backend: freestanding target has no argv"
            } else {
                "backend: eBPF target has no argv"
            }));
        }
        let wrapper = build_entry_wrapper_c18(
            ent,
            &workers[&ent.name],
            entry_facts,
            &shape,
            needs_flush,
            target,
            freestanding,
        );
        if wrapper
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Argv))
        {
            m.argv_probes = vec![
                vec!["0".into()],
                vec!["1".into()],
                vec!["5".into()],
                vec!["-1".into()],
            ];
        }
        m.functions.push(wrapper);
    }
    m.functions.extend(lowered_workers);

    // Emit `@[export("c", sym)]` C-callable wrappers.
    for (decl_name, sym) in &c_exports {
        if let Some(&d) = by_name.get(decl_name)
            && let Some(worker) = workers.get(decl_name)
        {
            let params: Vec<Class> = d.params.iter().map(|p| class_of(p.ty.as_deref())).collect();
            let res = class_of(d.result.as_deref());
            let c_fn = build_c_export_wrapper(sym, worker, &params, res, target);
            m.exports.push(sym.clone());
            m.functions.push(c_fn);
        }
    }

    // Emit C22 indirect closure callers if requested.
    let mut arities: Vec<usize> = layout.needed_indirect_arities.iter().copied().collect();
    arities.sort_unstable();
    for ar in arities {
        m.functions.push(build_closure_indirect_caller(ar));
    }

    // Emit region evacuation runtime functions (`hi%region%K` + `hi%evac%K`).
    let mut evac_keys: Vec<String> = layout.needed_evac_keys.iter().cloned().collect();
    evac_keys.sort();
    let mut emitted_evac: DetHashSet<String> = det_set();
    for key in evac_keys {
        let shape = register_evac_shape(&key, &mut layout.evac_shapes);
        for rt_fn in build_evac_runtime(&shape, &layout.evac_shapes) {
            if emitted_evac.insert(rt_fn.name.clone()) {
                m.functions.push(rt_fn);
            }
        }
    }

    // Register signatures of all emitted `bpf%*` runtime helper calls in `m.external`
    // so `verify_calls`, `regalloc`, and `encode_bpf` see their exact arities.
    if target == Target::Bpf {
        for f in &m.functions {
            for b in &f.blocks {
                for inst in &b.insts {
                    if inst.op == Opcode::Call && inst.target.starts_with("bpf%") {
                        m.external
                            .entry(inst.target.clone())
                            .or_insert_with(|| crate::types::Signature {
                                params: vec![Class::Int; inst.args.len()],
                                result: Class::Int,
                                c: None,
                            });
                    }
                }
            }
        }
    }

    let has_threads = m.functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| i.op == Opcode::Spawn))
    });

    // Iteratively resolve all needed `hi%*` / `__hi_pow` runtime functions (transitive dependencies like `hi%out -> hi%flush -> hi%writeAll`).
    let mut emitted_rt: DetHashSet<String> = m.functions.iter().map(|f| f.name.clone()).collect();
    loop {
        let mut needed: Vec<String> = Vec::new();
        for f in &m.functions {
            for b in &f.blocks {
                for inst in &b.insts {
                    if inst.op == Opcode::Call
                        && (inst.target.starts_with("hi%") || inst.target == POW_WORKER)
                        && !emitted_rt.contains(&inst.target)
                        && !inst.target.starts_with(RT_REGION_PREFIX)
                        && !inst.target.starts_with(RT_EVAC_PREFIX)
                    {
                        needed.push(inst.target.clone());
                    }
                }
            }
        }
        if needed.is_empty() {
            break;
        }
        needed.sort();
        needed.dedup();
        let mut added = false;
        for rt in needed {
            if let Some(rt_fn) = build_runtime_function_with(&rt, &mut layout.rodata, has_threads) {
                emitted_rt.insert(rt);
                m.functions.push(rt_fn);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    // Detect heap usage across all functions.
    for f in &m.functions {
        for b in &f.blocks {
            for inst in &b.insts {
                if matches!(inst.op, Opcode::Alloc | Opcode::HeapMark | Opcode::RegionEnter) {
                    m.heap = true;
                }
            }
        }
    }

    m.rodata = layout.rodata;
    m.spans = layout.spans;
    m.data_counts = layout.counts;

    Ok(m)
}

fn pad_implicit_builtin_type_args(md: &mut ModuleData) {
    for d in &mut md.decls {
        if let Some(body) = d.body.as_deref_mut() {
            pad_term_builtin_args(body);
        }
    }
}

fn pad_term_builtin_args(t: &mut CoreTerm) {
    for a in &mut t.args {
        pad_term_builtin_args(a);
    }
    for c in &mut t.cases {
        if let Some(body) = c.body.as_deref_mut() {
            pad_term_builtin_args(body);
        }
    }
    if t.kind == CoreKind::App
        && let Some(head) = t.args.first()
        && head.kind == CoreKind::Var
        && let Some(mut bty) = hi_kernel::ast::builtin_type(&head.name)
    {
        let mut total = 0usize;
        let mut leading_erased = 0usize;
        let mut still_leading = true;
        while let Some((b, rest)) =
            hi_kernel::ast::pi_head(hi_kernel::ast::unwrap_computation(&bty))
        {
            total += 1;
            if still_leading && b.mult == hi_base::Mult::Erased {
                leading_erased += 1;
            } else {
                still_leading = false;
            }
            bty = rest;
        }
        let actual_args = t.args.len().saturating_sub(1);
        if leading_erased > 0 && actual_args + leading_erased == total {
            for _ in 0..leading_erased {
                t.args.insert(1, hi_kernel::ast::int_type());
            }
        }
    }
}

fn lower_higher_order(
    md: ModuleData,
    entry: Option<&str>,
) -> Result<(ModuleData, usize, usize), MirError> {
    if let Some(root) = entry {
        let (out, stats) = hi_core::lower_effects(md, root)?;
        Ok((out, stats.closures, stats.handlers))
    } else {
        let (defunc, closures) = hi_core::defunctionalize(md)?;
        let (spec, _) = hi_core::specialize_known_closures(defunc);
        Ok((spec, closures, 0))
    }
}

fn pick_entry(md: &ModuleData, target: Target) -> Option<&Decl> {
    let funcs: Vec<&Decl> = md
        .decls
        .iter()
        .filter(|d| d.kind != "handler" && d.body.is_some() && !d.name.contains("::"))
        .collect();
    for name in ["main", "hi_main", "@main"] {
        if let Some(&d) = funcs.iter().find(|d| d.name == name) {
            return Some(d);
        }
    }
    funcs
        .iter()
        .copied()
        .find(|d| d.params.len() == 1 && entry_of(md, d, target).is_ok())
        .or_else(|| {
            funcs
                .iter()
                .copied()
                .find(|d| d.params.is_empty() && entry_of(md, d, target).is_ok())
        })
        .or_else(|| funcs.first().copied())
}

fn extract_bpf_program(md: &ModuleData, entry: &Decl) -> BPFProgram {
    let default_sec = entry
        .params
        .first()
        .and_then(|p| p.ty.as_deref())
        .map(|ty| {
            let base = ty.name.rsplit("::").next().unwrap_or(&ty.name);
            match base {
                "SkBuff" => "socket",
                "PtRegs" => "kprobe/prog",
                "TraceCtx" => "tracepoint/prog",
                _ => "xdp",
            }
        })
        .unwrap_or("xdp");
    let section = entry
        .attr_args("section")
        .and_then(|a| a.first().cloned())
        .map(|s| s.trim_matches('"').to_owned())
        .unwrap_or_else(|| default_sec.to_owned());
    let license = entry
        .attr_args("license")
        .and_then(|a| a.first().cloned())
        .map(|s| s.trim_matches('"').to_owned())
        .unwrap_or_else(|| "Dual MIT/GPL".to_owned());
    let mut maps = Vec::new();
    for d in &md.decls {
        if let Some(args) = d.attr_args("bpf_map") {
            let kind_s = args.first().map(|s| s.trim_matches('"')).unwrap_or("hash");
            let max_entries = args
                .get(1)
                .and_then(|s| s.trim_matches('"').parse::<u32>().ok())
                .unwrap_or(1024);
            let (map_type, key_size, value_size) = match kind_s {
                "array" => (2, 4, 8),
                "percpu_hash" => (5, 8, 8),
                "percpu_array" => (6, 4, 8),
                "lru_hash" => (9, 8, 8),
                "ringbuf" => (27, 0, 0),
                _ => (1, 8, 8), // hash
            };
            maps.push(BPFMap {
                name: d.name.clone(),
                map_type,
                key_size,
                value_size,
                max_entries,
            });
        }
    }
    BPFProgram {
        section,
        license,
        maps,
    }
}

fn facts_for(d: &Decl, constants: &BTreeMap<String, u64>) -> Facts {
    let mut effects = d.effect.labels.clone();
    effects.sort();
    effects.dedup();
    let open_row = !d.effect.tail.is_empty();
    let mut evidence_slots = BTreeMap::new();
    for (i, label) in effects.iter().enumerate() {
        evidence_slots.insert(label.to_ascii_lowercase(), i as i32);
    }
    let is_partial = d.modifiers.iter().any(|m| m == "partial");
    let mut f = Facts {
        pure: effects.is_empty() && !open_row && !is_partial,
        effects,
        evidence_slots,
        open_row,
        constant: None,
        cold_paths: Vec::new(),
        secret: Vec::new(),
        flow_secret: Vec::new(),
        no_alloc: false,
        size_budget: 0,
    };
    let mut param_idx: DetHashMap<&str, i32> = det_map();
    for (i, p) in d.params.iter().enumerate() {
        param_idx.insert(p.name.as_str(), i as i32);
    }
    for c in &d.contracts {
        if c.kind == "constant_time"
            && let Some(t) = c.term.as_deref()
            && t.kind == CoreKind::Var
            && let Some(&pi) = param_idx.get(t.name.as_str())
        {
            f.secret.push(pi);
        } else if c.kind == "flow"
            && c.values.len() == 4
            && c.values[1] != "Public"
            && c.values[2] == "result"
            && c.values[3] == "Public"
            && let Some(&pi) = param_idx.get(c.values[0].as_str())
        {
            f.flow_secret.push(pi);
        } else if c.kind == "no_alloc"
            || (c.kind == "allocation"
                && c.grade
                    .as_ref()
                    .is_some_and(|g| g.to_string().trim() == "0"))
        {
            f.no_alloc = true;
        }
    }
    if let Some(args) = d.attr_args("size")
        && let Some(first) = args.first()
        && let Ok(n) = first.parse::<usize>()
    {
        f.size_budget = n;
    }
    if let Some(&c) = constants.get(&d.name) {
        f.constant = Some(c);
    }
    f
}

// ---------------------------------------------------------------------------
// Per-function CORE -> SSA MIR builder
// ---------------------------------------------------------------------------

fn class_of(mut t: Option<&CoreTerm>) -> Class {
    while let Some(term) = t {
        match term.kind {
            CoreKind::Computation | CoreKind::GradeAnn | CoreKind::Mult | CoreKind::Refine => {
                t = term.args.first();
            }
            CoreKind::Con => {
                return if term.name == "Float" && term.args.is_empty() {
                    Class::Float
                } else {
                    Class::Int
                };
            }
            _ => return Class::Int,
        }
    }
    Class::Int
}

#[allow(clippy::too_many_arguments)]
fn lower_function(
    d: &Decl,
    name: &str,
    md: &ModuleData,
    by_name: &DetHashMap<String, &Decl>,
    workers: &DetHashMap<String, String>,
    c_externs: &DetHashMap<String, (String, CCallPlan)>,
    facts: Facts,
    layout: &mut DataLayout,
    target: Target,
    reference_mode: bool,
) -> Result<Function, MirError> {
    let mut b = Builder::new(
        name,
        &d.params,
        facts,
        class_of(d.result.as_deref()),
        target,
        reference_mode,
    );
    b.fn_.src = FuncSource {
        name: d.name.clone(),
        span: layout.span_id(d.span),
        params: d.params.iter().map(|p| p.name.clone()).collect(),
    };
    if target == Target::Bpf && d.has_attr("bpf_map") {
        let dst = b.fresh();
        b.emit_call(dst, &format!("bpf%map${}", d.name), SmallVec::new());
        b.cur_mut().term = Term::ret(dst);
        return Ok(b.fn_);
    }
    let body = d
        .body
        .as_deref()
        .ok_or_else(|| MirError::msg(format!("backend: function {} has no body", d.name)))?;
    let res = b.lower(body, md, by_name, workers, c_externs, layout, 0)?;
    b.cur_mut().term = Term::ret(res);
    Ok(b.fn_)
}

struct Builder {
    fn_: Function,
    env: DetHashMap<String, Value>,
    block_idx: DetHashMap<String, usize>,
    next_suffix: DetHashMap<String, usize>,
    cur: usize,
    next_reg: u32,
    #[allow(dead_code)]
    target: Target,
    reference_mode: bool,
    mat_dims: DetHashMap<Value, (u64, u64)>,
}

impl Builder {
    fn new(
        name: &str,
        params: &[Binding],
        facts: Facts,
        result: Class,
        target: Target,
        reference_mode: bool,
    ) -> Self {
        let mut b = Self {
            fn_: Function {
                name: name.to_owned(),
                params: Vec::with_capacity(params.len()),
                result,
                facts,
                ..Function::default()
            },
            env: det_map(),
            block_idx: det_map(),
            next_suffix: det_map(),
            cur: 0,
            next_reg: 0,
            target,
            reference_mode,
            mat_dims: det_map(),
        };
        b.add_block("entry");
        for (i, p) in params.iter().enumerate() {
            b.fn_.params.push(class_of(p.ty.as_deref()));
            let r = b.fresh();
            b.emit(Opcode::LoadParam, r, Value::None, Value::Imm(i as u64));
            if !p.name.is_empty() {
                b.env.insert(p.name.clone(), r);
            }
        }
        b
    }

    fn fresh(&mut self) -> Value {
        let v = Value::VReg(self.next_reg);
        self.next_reg += 1;
        v
    }

    fn add_block(&mut self, base: &str) -> String {
        let label = if !self.block_idx.contains_key(base) {
            base.to_owned()
        } else {
            let mut s = *self.next_suffix.get(base).unwrap_or(&1);
            loop {
                let cand = format!("{base}{s}");
                s += 1;
                if !self.block_idx.contains_key(&cand) {
                    self.next_suffix.insert(base.to_owned(), s);
                    break cand;
                }
            }
        };
        let idx = self.fn_.blocks.len();
        self.block_idx.insert(label.clone(), idx);
        self.fn_.blocks.push(Block::new(label.clone()));
        label
    }

    fn switch_to(&mut self, label: &str) {
        self.cur = self.block_idx[label];
    }

    fn cur_mut(&mut self) -> &mut Block {
        &mut self.fn_.blocks[self.cur]
    }

    fn cur_label(&self) -> String {
        self.fn_.blocks[self.cur].label.clone()
    }

    fn emit(&mut self, op: Opcode, dst: Value, a: Value, b: Value) -> &mut Inst {
        let blk = self.cur_mut();
        blk.insts.push(Inst::new(op, dst, a, b));
        blk.insts.last_mut().unwrap()
    }

    fn emit_call(&mut self, dst: Value, target: &str, args: SmallVec<[Value; 4]>) {
        self.cur_mut().insts.push(Inst::call(dst, target, args));
    }

    fn phi(&mut self, incoming: Vec<PhiArg>) -> Value {
        if incoming.is_empty() {
            return Value::Imm(0);
        }
        if !self.reference_mode {
            let first = incoming[0].value;
            if incoming.iter().all(|a| a.value == first) {
                return first;
            }
        }
        let dst = self.fresh();
        self.cur_mut().insts.insert(0, Inst::phi(dst, incoming));
        dst
    }

    fn trap_unless_code(&mut self, cmp: Cond, a: Value, x: Value, what: &str, code: u64) {
        if !self.reference_mode
            && let (Value::Imm(av), Value::Imm(xv)) = (a, x)
            && cmp.holds(av, xv)
        {
            return;
        }
        let ok = self.add_block(&format!("{what}_ok"));
        let trap = self.add_block(&format!("{what}_trap"));
        let ti = self.block_idx[&trap];
        self.fn_.blocks[ti].cold = true;
        self.fn_.blocks[ti].term = Term::exit(Value::Imm(code));
        self.cur_mut().term = Term::if_branch(cmp, a, x, ok.clone(), trap);
        self.switch_to(&ok);
    }

    fn trap_unless(&mut self, cmp: Cond, a: Value, x: Value, what: &str) {
        self.trap_unless_code(cmp, a, x, what, TRAP_EXIT_CODE);
    }

    fn bounds_check(&mut self, arr: Value, idx: Value) {
        let n = self.fresh();
        self.emit(Opcode::Load, n, arr, Value::Imm(u64::MAX));
        self.trap_unless(Cond::Ge, idx, Value::Imm(0), "bounds_lo");
        self.trap_unless(Cond::Lt, idx, n, "bounds_hi");
    }

    fn counted_loop<F: FnMut(&mut Self, Value)>(&mut self, n: Value, mut body_fn: F) {
        let pre = self.cur_label();
        let head = self.add_block("loop_head");
        let body = self.add_block("loop_body");
        let exit = self.add_block("loop_exit");
        let k = self.fresh();
        let next = self.fresh();

        self.cur_mut().term = Term::branch(head.clone());
        self.switch_to(&head);
        self.cur_mut()
            .insts
            .push(Inst::phi(k, vec![PhiArg { pred: pre, value: Value::Imm(0) }]));
        self.cur_mut().term = Term::if_branch(Cond::Lt, k, n, body.clone(), exit.clone());

        self.switch_to(&body);
        body_fn(self, k);
        self.emit(Opcode::Add, next, k, Value::Imm(1));
        let latch = self.cur_label();
        self.cur_mut().term = Term::branch(head.clone());

        let hi = self.block_idx[&head];
        self.fn_.blocks[hi].insts[0]
            .phi_args_mut()
            .push(PhiArg { pred: latch, value: next });

        self.switch_to(&exit);
    }

    fn alloc_array(&mut self, n: Value) -> Value {
        self.trap_unless(Cond::Ge, n, Value::Imm(0), "length");
        let words = self.fresh();
        self.emit(Opcode::Add, words, n, Value::Imm(1));
        let block = self.fresh();
        self.emit(Opcode::Alloc, block, words, Value::None);
        self.emit(Opcode::Store, Value::None, block, Value::Imm(0)).c = n;
        let arr = self.fresh();
        self.emit(Opcode::Add, arr, block, Value::Imm(8));
        arr
    }

    fn new_array(&mut self, n: Value, init: Value) -> Value {
        let arr = self.alloc_array(n);
        self.counted_loop(n, |b, k| {
            b.emit(Opcode::Store, Value::None, arr, k).c = init;
        });
        arr
    }

    fn new_string(&mut self, n: Value) -> Value {
        self.trap_unless(Cond::Ge, n, Value::Imm(0), "str_len");
        let p8 = self.fresh();
        self.emit(Opcode::Add, p8, n, Value::Imm(8));
        let dwords = self.fresh();
        self.emit(Opcode::Sar, dwords, p8, Value::Imm(3));
        let total = self.fresh();
        self.emit(Opcode::Add, total, dwords, Value::Imm(1));
        let blk = self.fresh();
        self.emit(Opcode::Alloc, blk, total, Value::None);
        self.emit(Opcode::Store, Value::None, blk, Value::Imm(0)).c = n;
        self.emit(Opcode::Store, Value::None, blk, dwords).c = Value::Imm(0);
        let data = self.fresh();
        self.emit(Opcode::Add, data, blk, Value::Imm(8));
        data
    }

    fn alloc_matrix(&mut self, r: Value, c: Value, zero: bool) -> (Value, Value) {
        let n = self.fresh();
        self.emit(Opcode::Mul, n, r, c);
        let words = self.fresh();
        self.emit(Opcode::Add, words, n, Value::Imm(2));
        let blk = self.fresh();
        self.emit(Opcode::Alloc, blk, words, Value::None);
        self.emit(Opcode::Store, Value::None, blk, Value::Imm(0)).c = r;
        self.emit(Opcode::Store, Value::None, blk, Value::Imm(1)).c = c;
        let m = self.fresh();
        self.emit(Opcode::Add, m, blk, Value::Imm(16));
        if zero {
            self.counted_loop(n, |b, k| {
                b.emit(Opcode::Store, Value::None, m, k).c = Value::Imm(0);
            });
        }
        (m, n)
    }

    fn matrix_dims(&mut self, m: Value) -> (Value, Value) {
        if let Some(&(r, c)) = self.mat_dims.get(&m) {
            return (Value::Imm(r), Value::Imm(c));
        }
        let r = self.fresh();
        let c = self.fresh();
        self.emit(Opcode::Load, r, m, Value::Imm(u64::MAX - 1));
        self.emit(Opcode::Load, c, m, Value::Imm(u64::MAX));
        (r, c)
    }

    fn branch_on(&self, cond: Value, then_lbl: String, else_lbl: String) -> Term {
        if !self.reference_mode {
            let blk = &self.fn_.blocks[self.cur];
            if let Some(last) = blk.insts.last()
                && last.dst == cond
                && cond.is_vreg()
                && is_set_op(last.op)
                && let Some(c) = Cond::of_set_op(last.op)
            {
                if last.a.is_imm() && !last.b.is_imm() {
                    return Term::if_branch(c.swapped(), last.b, last.a, then_lbl, else_lbl);
                }
                return Term::if_branch(c, last.a, last.b, then_lbl, else_lbl);
            }
        }
        Term::if_branch(Cond::NZ, cond, Value::None, then_lbl, else_lbl)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower(
        &mut self,
        t: &CoreTerm,
        md: &ModuleData,
        by_name: &DetHashMap<String, &Decl>,
        workers: &DetHashMap<String, String>,
        c_externs: &DetHashMap<String, (String, CCallPlan)>,
        layout: &mut DataLayout,
        depth: usize,
    ) -> Result<Value, MirError> {
        if depth > MAX_LOWER_DEPTH {
            return Err(MirError::msg("backend: CORE term nesting too deep"));
        }
        let span_id = layout.span_id(t.span);
        let prev_len = self.fn_.blocks[self.cur].insts.len();
        let val = self.lower_inner(t, md, by_name, workers, c_externs, layout, depth)?;
        if span_id != 0 {
            let blk = &mut self.fn_.blocks[self.cur];
            for inst in blk.insts.iter_mut().skip(prev_len) {
                if inst.pos == 0 {
                    inst.pos = span_id;
                }
            }
        }
        Ok(val)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_inner(
        &mut self,
        t: &CoreTerm,
        md: &ModuleData,
        by_name: &DetHashMap<String, &Decl>,
        workers: &DetHashMap<String, String>,
        c_externs: &DetHashMap<String, (String, CCallPlan)>,
        layout: &mut DataLayout,
        depth: usize,
    ) -> Result<Value, MirError> {
        match t.kind {
            CoreKind::Lit => match t.name.as_str() {
                "int" | "nat" | "char" => Ok(Value::Imm(t.value)),
                "bool" => {
                    let b = t.text.eq_ignore_ascii_case("true")
                        || (t.text.is_empty() && t.value != 0);
                    Ok(Value::Imm(u64::from(b)))
                }
                "string" => {
                    let sym = layout.rodata.string_symbol(&t.text);
                    let dst = self.fresh();
                    self.cur_mut().insts.push(Inst {
                        op: Opcode::DataAddr,
                        dst,
                        target: sym,
                        ..Inst::default()
                    });
                    Ok(dst)
                }
                "float" => {
                    let cleaned = t.text.replace('_', "");
                    let f: f64 = cleaned.parse().map_err(|e| {
                        MirError::msg(format!("backend: float literal {:?}: {e}", t.text))
                    })?;
                    Ok(Value::Imm(f.to_bits()))
                }
                other => Err(MirError::msg(format!(
                    "backend: unsupported literal {other:?}"
                ))),
            },
            CoreKind::Var => {
                if let Some(&v) = self.env.get(&t.name) {
                    return Ok(v);
                }
                if layout.by_ctor.contains_key(&t.name) {
                    return self.construct(&t.name, &[], None, layout);
                }
                if let Some(&d) = by_name.get(&t.name)
                    && d.params.is_empty()
                    && let Some(w) = workers.get(&t.name)
                {
                    let dst = self.fresh();
                    self.emit_call(dst, w, SmallVec::new());
                    return Ok(dst);
                }
                Err(MirError::msg(format!(
                    "backend: unbound variable {:?}",
                    t.name
                )))
            }
            CoreKind::Unit | CoreKind::Assume => Ok(Value::Imm(0)),
            CoreKind::Proof | CoreKind::Cast | CoreKind::Tick | CoreKind::GradeAnn => {
                if let Some(a) = t.args.first() {
                    self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)
                } else {
                    Ok(Value::Imm(0))
                }
            }
            CoreKind::Drop => {
                if let Some(a) = t.args.first() {
                    let _ = self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)?;
                }
                Ok(Value::Imm(0))
            }
            CoreKind::Borrow => {
                let Some(body) = t.args.first() else {
                    return Err(MirError::msg("backend: malformed borrow"));
                };
                let name = t.binds.first().map(|b| b.name.clone()).unwrap_or_default();
                let saved = self.env.insert(name.clone(), Value::Imm(0));
                let res = self.lower(body, md, by_name, workers, c_externs, layout, depth + 1);
                restore_env(&mut self.env, name, saved);
                res
            }
            CoreKind::NewRegion => {
                let Some(body) = t.args.first() else {
                    return Err(MirError::msg("backend: malformed region"));
                };
                let mark = self.fresh();
                self.emit(Opcode::RegionEnter, mark, Value::None, Value::None);
                let name = t.binds.first().map(|b| b.name.clone()).unwrap_or_default();
                let saved = self.env.insert(name.clone(), Value::Imm(0));
                let res = self.lower(body, md, by_name, workers, c_externs, layout, depth + 1)?;
                restore_env(&mut self.env, name, saved);

                // Check whether the region result type may hold an arena pointer!
                let key = evac_key(t.ty.as_deref().or(body.ty.as_deref()), md, 0);
                if key != "w" {
                    layout.needed_evac_keys.insert(key.clone());
                    let evacuated = self.fresh();
                    self.emit_call(
                        evacuated,
                        &format!("{RT_REGION_PREFIX}{key}"),
                        SmallVec::from_slice(&[res, mark]),
                    );
                    self.fn_.region_resets += 1;
                    Ok(evacuated)
                } else {
                    self.emit(Opcode::RegionExit, Value::None, mark, Value::None);
                    self.fn_.region_resets += 1;
                    Ok(res)
                }
            }
            CoreKind::Atomic => {
                let Some(body) = t.args.first() else {
                    return Err(MirError::msg("backend: malformed atomic"));
                };
                let exclusive = t.text == "exclusive";
                if !exclusive {
                    self.emit(Opcode::Fence, Value::None, Value::None, Value::None);
                    self.fn_.fences += 1;
                } else {
                    self.fn_.fences_elided += 1;
                }
                let res = self.lower(body, md, by_name, workers, c_externs, layout, depth + 1)?;
                if !exclusive {
                    self.emit(Opcode::Fence, Value::None, Value::None, Value::None);
                    self.fn_.fences += 1;
                }
                Ok(res)
            }
            CoreKind::Prod | CoreKind::Inl | CoreKind::Inr => {
                let ctor = match t.kind {
                    CoreKind::Prod => "%Pair",
                    CoreKind::Inl => "%Inl",
                    _ => "%Inr",
                };
                let mut parts = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    parts.push(self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)?);
                }
                self.construct(ctor, &parts, None, layout)
            }
            CoreKind::Proj => {
                let Some(inner_t) = t.args.first() else {
                    return Err(MirError::msg("backend: malformed projection"));
                };
                let inner = self.lower(inner_t, md, by_name, workers, c_externs, layout, depth + 1)?;
                let idx = t.value.saturating_sub(1);
                let dst = self.fresh();
                // Pairs are tagless: field 1 at index 0, field 2 at index 1!
                self.emit(Opcode::Load, dst, inner, Value::Imm(idx));
                Ok(dst)
            }
            CoreKind::Let => {
                let mut saved: Vec<(String, Option<Value>)> = Vec::new();
                let mut cur = t;
                while cur.kind == CoreKind::Let {
                    if cur.args.len() != 2 || cur.binds.is_empty() {
                        return Err(MirError::msg("backend: malformed let"));
                    }
                    let bound = self.lower(
                        &cur.args[0],
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth + 1,
                    )?;
                    let name = cur.binds[0].name.clone();
                    let old = self.env.insert(name.clone(), bound);
                    saved.push((name, old));
                    cur = &cur.args[1];
                }
                let res = self.lower(cur, md, by_name, workers, c_externs, layout, depth + 1);
                for (name, old) in saved.into_iter().rev() {
                    restore_env(&mut self.env, name, old);
                }
                res
            }
            CoreKind::Prim => {
                self.lower_prim(t, md, by_name, workers, c_externs, layout, depth)
            }
            CoreKind::If => {
                if t.args.len() != 3 {
                    return Err(MirError::msg("backend: malformed if"));
                }
                let cond =
                    self.lower(&t.args[0], md, by_name, workers, c_externs, layout, depth + 1)?;
                if !self.reference_mode
                    && let Value::Imm(c) = cond
                {
                    return if c != 0 {
                        self.lower(&t.args[1], md, by_name, workers, c_externs, layout, depth + 1)
                    } else {
                        self.lower(&t.args[2], md, by_name, workers, c_externs, layout, depth + 1)
                    };
                }
                let then_lbl = self.add_block("then");
                let else_lbl = self.add_block("else");
                let join_lbl = self.add_block("join");
                self.cur_mut().term = self.branch_on(cond, then_lbl.clone(), else_lbl.clone());
                for &cold in &self.fn_.facts.cold_paths {
                    if cold == 0 {
                        let ti = self.block_idx[&then_lbl];
                        self.fn_.blocks[ti].cold = true;
                    } else if cold == 1 {
                        let ei = self.block_idx[&else_lbl];
                        self.fn_.blocks[ei].cold = true;
                    }
                }
                let mut incoming = Vec::with_capacity(2);
                for (i, lbl) in [then_lbl, else_lbl].into_iter().enumerate() {
                    self.switch_to(&lbl);
                    let v = self.lower(
                        &t.args[1 + i],
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth + 1,
                    )?;
                    incoming.push(PhiArg {
                        pred: self.cur_label(),
                        value: v,
                    });
                    self.cur_mut().term = Term::branch(join_lbl.clone());
                }
                self.switch_to(&join_lbl);
                Ok(self.phi(incoming))
            }
            CoreKind::Match => {
                if t.args.is_empty() || t.cases.is_empty() {
                    return Err(MirError::msg("backend: malformed match"));
                }
                let scrut =
                    self.lower(&t.args[0], md, by_name, workers, c_externs, layout, depth + 1)?;

                // Dense constant integer lookupTable optimization in non-reference mode!
                if !self.reference_mode
                    && let Some(val) = self.try_lower_lookup_table(t, scrut, layout)
                {
                    return Ok(val);
                }

                let join_lbl = self.add_block("match_join");
                let mut incoming = Vec::with_capacity(t.cases.len());
                for c in &t.cases {
                    let next_lbl = self.add_block("match_next");
                    let mut saved = Vec::new();
                    if let Some(pat) = c.pattern.as_ref() {
                        self.match_pattern(pat, scrut, &next_lbl, layout, &mut saved)?;
                    }
                    let body = c
                        .body
                        .as_deref()
                        .ok_or_else(|| MirError::msg("backend: match arm missing body"))?;
                    let v =
                        self.lower(body, md, by_name, workers, c_externs, layout, depth + 1)?;
                    for (name, old) in saved.into_iter().rev() {
                        restore_env(&mut self.env, name, old);
                    }
                    incoming.push(PhiArg {
                        pred: self.cur_label(),
                        value: v,
                    });
                    self.cur_mut().term = Term::branch(join_lbl.clone());
                    self.switch_to(&next_lbl);
                }
                self.cur_mut().cold = true;
                self.cur_mut().term = Term::exit(Value::Imm(TRAP_EXIT_CODE));
                self.switch_to(&join_lbl);
                Ok(self.phi(incoming))
            }
            CoreKind::App => {
                if t.args.len() == 1 {
                    return self.lower(
                        &t.args[0],
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth + 1,
                    );
                }
                if t.args.len() >= 2 && t.args[0].kind == CoreKind::App && !t.args[0].args.is_empty()
                {
                    let mut flat = t.args[0].args.clone();
                    flat.extend_from_slice(&t.args[1..]);
                    let mut next = t.clone();
                    next.args = flat;
                    return self.lower(&next, md, by_name, workers, c_externs, layout, depth + 1);
                }
                if t.args.len() < 2 || t.args[0].kind != CoreKind::Var {
                    return Err(MirError::msg(format!(
                        "backend: malformed application (head={:?}, args={})",
                        t.args.first().map(|a| a.kind),
                        t.args.len()
                    )));
                }
                let callee_name = t.args[0].name.as_str();

                // Whole-matrix tensor e-graph optimization for nested `matrix_*` expressions!
                if matches!(
                    callee_name,
                    "matrix_add"
                        | "matrix_sub"
                        | "matrix_mul"
                        | "matrix_transpose"
                        | "matrix_scale"
                ) {
                    return self.lower_tensor_expr(
                        t,
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth,
                    );
                }

                // `c_function(fn_name)` returns `OpFuncAddr` of `worker` (or C-callable entry).
                if callee_name == "c_function" && t.args.len() == 2 && t.args[1].kind == CoreKind::Var
                {
                    let target_fn = workers
                        .get(&t.args[1].name)
                        .cloned()
                        .unwrap_or_else(|| t.args[1].name.clone());
                    let dst = self.fresh();
                    self.cur_mut().insts.push(Inst {
                        op: Opcode::FuncAddr,
                        dst,
                        target: target_fn,
                        ..Inst::default()
                    });
                    return Ok(dst);
                }

                // FP² in-place cell reuse: `reuse%cell(ptr, ctor_args...)`
                if let Some(ctor_name) = callee_name.strip_prefix("reuse%cell%")
                    && t.args.len() >= 2
                {
                    let cell = self.lower(
                        &t.args[1],
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth + 1,
                    )?;
                    let mut fields = Vec::with_capacity(t.args.len() - 2);
                    for a in &t.args[2..] {
                        fields.push(self.lower(
                            a,
                            md,
                            by_name,
                            workers,
                            c_externs,
                            layout,
                            depth + 1,
                        )?);
                    }
                    return self.construct(ctor_name, &fields, Some(cell), layout);
                }
                if callee_name == "reuse%cell" && t.args.len() >= 2 {
                    let cell = self.lower(
                        &t.args[1],
                        md,
                        by_name,
                        workers,
                        c_externs,
                        layout,
                        depth + 1,
                    )?;
                    for (i, a) in t.args[2..].iter().enumerate() {
                        let v = self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)?;
                        self.emit(Opcode::Store, Value::None, cell, Value::Imm(i as u64)).c = v;
                    }
                    return Ok(cell);
                }

                // C22 indirect closure call: `call%indirect(closure_ptr, args...)`
                if callee_name == "call%indirect" && t.args.len() >= 2 {
                    let mut vals = SmallVec::<[Value; 4]>::with_capacity(t.args.len() - 1);
                    for a in &t.args[1..] {
                        vals.push(self.lower(
                            a,
                            md,
                            by_name,
                            workers,
                            c_externs,
                            layout,
                            depth + 1,
                        )?);
                    }
                    let arity = vals.len() - 1;
                    layout.needed_indirect_arities.insert(arity);
                    let dst = self.fresh();
                    self.emit_call(dst, &format!("call%indirect%{arity}"), vals);
                    return Ok(dst);
                }

                let mut vals = SmallVec::<[Value; 4]>::with_capacity(t.args.len() - 1);
                for a in &t.args[1..] {
                    vals.push(self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)?);
                }

                // Foreign C function (`@[extern("c")]`)
                if let Some((ir_target, _plan)) = c_externs.get(callee_name) {
                    let dst = self.fresh();
                    self.emit_call(dst, ir_target, vals);
                    return Ok(dst);
                }

                if layout.by_ctor.contains_key(callee_name) && !by_name.contains_key(callee_name) {
                    return self.construct(callee_name, &vals, None, layout);
                }
                if !by_name.contains_key(callee_name)
                    && let Some(res) = self.try_lower_builtin(callee_name, &vals, workers)?
                {
                    return Ok(res);
                }
                let Some(worker) = workers.get(callee_name) else {
                    return Err(MirError::msg(format!(
                        "backend: call to unknown function {callee_name:?}"
                    )));
                };
                let dst = self.fresh();
                self.emit_call(dst, worker, vals);
                Ok(dst)
            }
            CoreKind::Perform => {
                let op_name = t.name.rsplit('.').next().unwrap_or(&t.name);
                let mut vals = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    vals.push(self.lower(a, md, by_name, workers, c_externs, layout, depth + 1)?);
                }
                if matches!(op_name, "send" | "select" | "recv" | "offer") && !vals.is_empty() {
                    return self.lower_channel_op(op_name, &vals);
                }
                if op_name == "throw" && vals.len() == 1 {
                    let raise = self.add_block("throw");
                    let ri = self.block_idx[&raise];
                    self.fn_.blocks[ri].cold = true;
                    self.cur_mut().term = Term::branch(raise.clone());
                    self.switch_to(&raise);
                    let code = if t.args[0].ty.as_deref().is_some_and(|ty| ty.name == "String") {
                        Value::Imm(UNCAUGHT_STRING_EXIT_CODE)
                    } else {
                        vals[0]
                    };
                    self.cur_mut().term = Term::exit(code);
                    let after = self.add_block("after_throw");
                    self.switch_to(&after);
                    self.fn_.exn_joins += 1;
                    return Ok(Value::Imm(0));
                }
                // `perform Io.*` native I/O effect operations!
                if let Some(res) = self.try_lower_io_perform(op_name, &vals)? {
                    return Ok(res);
                }
                // `perform Bpf.*` native eBPF effect operations!
                if let Some(res) = self.try_lower_bpf_perform(op_name, &t.args, &vals) {
                    return Ok(res);
                }
                Err(MirError::msg(format!(
                    "backend: operation {:?} has no native lowering",
                    t.name
                )))
            }
            CoreKind::Lam => Err(MirError::msg(
                "backend: lambda survived defunctionalization",
            )),
            other => Err(MirError::msg(format!(
                "backend: unsupported CORE term {:?} {:?}",
                other, t.name
            ))),
        }
    }

    /// Dense constant-integer `lookupTable` lowering: if a `match` has >= 4
    /// integer-literal arms mapping a contiguous range `[lo, lo+k)` to constant
    /// integers plus a final wildcard/default arm, emit a `.rodata` word table
    /// (`words_symbol`) + bounds check + single `Load`!
    fn try_lower_lookup_table(
        &mut self,
        t: &CoreTerm,
        scrut: Value,
        layout: &mut DataLayout,
    ) -> Option<Value> {
        if t.cases.len() < 5 {
            return None;
        }
        let mut entries: Vec<(i64, u64)> = Vec::new();
        let mut default_val: Option<u64> = None;
        for (i, c) in t.cases.iter().enumerate() {
            let body = c.body.as_deref()?;
            if body.kind != CoreKind::Lit
                || !matches!(body.name.as_str(), "int" | "nat" | "char" | "bool")
            {
                return None;
            }
            let out_v = if body.name == "bool" {
                u64::from(
                    body.text.eq_ignore_ascii_case("true")
                        || (body.text.is_empty() && body.value != 0),
                )
            } else {
                body.value
            };
            let pat = c.pattern.as_ref()?;
            match pat.kind {
                PatternKind::Literal => {
                    let k = pat.lit.parse::<i64>().ok()?;
                    entries.push((k, out_v));
                }
                PatternKind::Wildcard if i + 1 == t.cases.len() => {
                    default_val = Some(out_v);
                }
                _ => return None,
            }
        }
        if entries.len() < 4 {
            return None;
        }
        let lo = entries.iter().map(|&(k, _)| k).min()?;
        let hi = entries.iter().map(|&(k, _)| k).max()?;
        let span = hi.checked_sub(lo)?.checked_add(1)?;
        if !(4..=256).contains(&span) || (entries.len() as i64) * 2 < span {
            return None;
        }
        let def_v = default_val?;
        let mut table = vec![def_v; span as usize];
        for (k, v) in entries {
            table[(k - lo) as usize] = v;
        }
        let sym = layout.rodata.words_symbol(&table);
        let idx = if lo == 0 {
            scrut
        } else {
            let d = self.fresh();
            self.emit(Opcode::Sub, d, scrut, Value::Imm(lo as u64));
            d
        };
        let in_lo = self.add_block("lut_lo");
        let in_hi = self.add_block("lut_hit");
        let miss = self.add_block("lut_miss");
        let join = self.add_block("lut_join");
        self.cur_mut().term =
            Term::if_branch(Cond::Ge, idx, Value::Imm(0), in_lo.clone(), miss.clone());
        self.switch_to(&in_lo);
        self.cur_mut().term = Term::if_branch(
            Cond::Lt,
            idx,
            Value::Imm(span as u64),
            in_hi.clone(),
            miss.clone(),
        );
        self.switch_to(&in_hi);
        let tbl_ptr = self.fresh();
        self.cur_mut().insts.push(Inst {
            op: Opcode::DataAddr,
            dst: tbl_ptr,
            target: sym,
            ..Inst::default()
        });
        let hit_val = self.fresh();
        self.emit(Opcode::Load, hit_val, tbl_ptr, idx);
        self.cur_mut().term = Term::branch(join.clone());
        self.switch_to(&miss);
        self.cur_mut().term = Term::branch(join.clone());
        self.switch_to(&join);
        Some(self.phi(vec![
            PhiArg {
                pred: in_hi,
                value: hit_val,
            },
            PhiArg {
                pred: miss,
                value: Value::Imm(def_v),
            },
        ]))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_prim(
        &mut self,
        t: &CoreTerm,
        md: &ModuleData,
        by_name: &DetHashMap<String, &Decl>,
        workers: &DetHashMap<String, String>,
        c_externs: &DetHashMap<String, (String, CCallPlan)>,
        layout: &mut DataLayout,
        depth: usize,
    ) -> Result<Value, MirError> {
        if t.name == "fneg" && t.args.len() == 1 {
            let x = self.lower(&t.args[0], md, by_name, workers, c_externs, layout, depth + 1)?;
            let dst = self.fresh();
            self.emit(Opcode::Xor, dst, x, Value::Imm(1u64 << 63));
            return Ok(dst);
        }
        if let Some((fop, swap)) = float_prim(&t.name) {
            if t.args.len() != 2 {
                return Err(MirError::msg(format!(
                    "backend: malformed float prim {:?}",
                    t.name
                )));
            }
            let mut a =
                self.lower(&t.args[0], md, by_name, workers, c_externs, layout, depth + 1)?;
            let mut b =
                self.lower(&t.args[1], md, by_name, workers, c_externs, layout, depth + 1)?;
            if swap {
                std::mem::swap(&mut a, &mut b);
            }
            let dst = self.fresh();
            self.emit(fop, dst, a, b);
            return Ok(dst);
        }

        if t.args.len() != 2 {
            return Err(MirError::msg(format!(
                "backend: malformed primitive {:?}",
                t.name
            )));
        }
        let a = self.lower(&t.args[0], md, by_name, workers, c_externs, layout, depth + 1)?;
        let b = self.lower(&t.args[1], md, by_name, workers, c_externs, layout, depth + 1)?;

        if matches!(t.name.as_str(), "**" | "pow") {
            let dst = self.fresh();
            self.emit_call(dst, POW_WORKER, SmallVec::from_slice(&[a, b, Value::Imm(1)]));
            return Ok(dst);
        }

        let op = match t.name.as_str() {
            "+" | "add" => Opcode::AddChecked,
            "-" | "sub" => Opcode::SubChecked,
            "*" | "mul" => Opcode::MulChecked,
            PRIM_ADD_WRAP => Opcode::Add,
            PRIM_SUB_WRAP => Opcode::Sub,
            PRIM_MUL_WRAP => Opcode::Mul,
            "/" | "div" => return Ok(self.lower_checked_div(Opcode::Div, a, b)),
            "%" | "mod" => return Ok(self.lower_checked_div(Opcode::Mod, a, b)),
            DIV_UNCHECKED => Opcode::Div,
            MOD_UNCHECKED => Opcode::Mod,
            "&" | "and" | "&&" | "∧" => Opcode::And,
            "|" | "or" | "||" | "∨" => Opcode::Or,
            "^" | "xor" => Opcode::Xor,
            "<<" | "shl" => Opcode::Shl,
            ">>" | "shr" => Opcode::Sar,
            "=" | "==" | "≡" | "eq" => Opcode::SetEq,
            "≠" | "!=" | "ne" => Opcode::SetNe,
            "<" | "lt" => Opcode::SetLt,
            "≤" | "<=" | "le" => Opcode::SetLe,
            ">" | "gt" => Opcode::SetGt,
            "≥" | ">=" | "ge" => Opcode::SetGe,
            other => {
                return Err(MirError::msg(format!(
                    "backend: unsupported primitive {other:?}"
                )));
            }
        };

        if !self.reference_mode
            && let (Value::Imm(av), Value::Imm(bv)) = (a, b)
            && let Some(res) = eval_op(op, av, bv)
        {
            return Ok(Value::Imm(res));
        }

        let dst = self.fresh();
        self.emit(op, dst, a, b);
        Ok(dst)
    }

    fn lower_checked_div(&mut self, op: Opcode, a: Value, d: Value) -> Value {
        if !self.reference_mode
            && let (Value::Imm(av), Value::Imm(dv)) = (a, d)
            && let Some(res) = eval_op(op, av, dv)
        {
            return Value::Imm(res);
        }
        let dst = self.fresh();
        if !self.reference_mode && safe_divisor(d) {
            self.emit(op, dst, a, d);
            return dst;
        }
        self.trap_unless_code(Cond::Ne, d, Value::Imm(0), "div_zero", DIV_ZERO_EXIT_CODE);
        let neg = self.add_block("div_neg");
        let by = self.add_block("div_by");
        let join = self.add_block("div_join");
        self.cur_mut().term =
            Term::if_branch(Cond::Eq, d, Value::Imm(u64::MAX), neg.clone(), by.clone());
        self.switch_to(&neg);
        let negated = if op == Opcode::Div {
            let r = self.fresh();
            self.emit(Opcode::SubChecked, r, Value::Imm(0), a);
            r
        } else {
            Value::Imm(0)
        };
        self.cur_mut().term = Term::branch(join.clone());
        self.switch_to(&by);
        self.emit(op, dst, a, d);
        self.cur_mut().term = Term::branch(join.clone());
        self.switch_to(&join);
        self.phi(vec![
            PhiArg {
                pred: neg,
                value: negated,
            },
            PhiArg {
                pred: by,
                value: dst,
            },
        ])
    }

    fn construct(
        &mut self,
        ctor: &str,
        args: &[Value],
        reuse_cell: Option<Value>,
        layout: &DataLayout,
    ) -> Result<Value, MirError> {
        let info = layout
            .by_ctor
            .get(ctor)
            .ok_or_else(|| MirError::msg(format!("backend: unknown constructor {ctor:?}")))?;
        match info.repr {
            DataRepr::Enum => Ok(Value::Imm(info.tag)),
            DataRepr::Unboxed => Ok(args.first().copied().unwrap_or(Value::Imm(0))),
            DataRepr::Sentinel {
                sentinel,
                unboxed_payload,
            } => {
                if info.arity == 0 {
                    Ok(Value::Imm(sentinel))
                } else if unboxed_payload {
                    Ok(args.first().copied().unwrap_or(Value::Imm(0)))
                } else {
                    let v = args.first().copied().unwrap_or(Value::Imm(0));
                    let p = if let Some(cell) = reuse_cell {
                        cell
                    } else {
                        let r = self.fresh();
                        self.emit(Opcode::Alloc, r, Value::Imm(1), Value::None);
                        r
                    };
                    self.emit(Opcode::Store, Value::None, p, Value::Imm(0)).c = v;
                    Ok(p)
                }
            }
            DataRepr::Packed { tag_bits } => {
                if info.arity == 0 {
                    Ok(Value::Imm(info.tag))
                } else {
                    let payload = args.first().copied().unwrap_or(Value::Imm(0));
                    let sh = self.fresh();
                    self.emit(Opcode::Shl, sh, payload, Value::Imm(tag_bits as u64));
                    let packed = self.fresh();
                    self.emit(Opcode::Or, packed, sh, Value::Imm(info.tag));
                    Ok(packed)
                }
            }
            DataRepr::Tagless => {
                let words = args.len().max(1) as u64;
                let p = if let Some(cell) = reuse_cell {
                    cell
                } else {
                    let r = self.fresh();
                    self.emit(Opcode::Alloc, r, Value::Imm(words), Value::None);
                    r
                };
                for (i, &av) in args.iter().enumerate() {
                    self.emit(Opcode::Store, Value::None, p, Value::Imm(i as u64)).c = av;
                }
                Ok(p)
            }
            DataRepr::Boxed => {
                let words = (1 + args.len()) as u64;
                let p = if let Some(cell) = reuse_cell {
                    cell
                } else {
                    let r = self.fresh();
                    self.emit(Opcode::Alloc, r, Value::Imm(words), Value::None);
                    r
                };
                self.emit(Opcode::Store, Value::None, p, Value::Imm(0)).c = Value::Imm(info.tag);
                for (i, &av) in args.iter().enumerate() {
                    self.emit(Opcode::Store, Value::None, p, Value::Imm((i + 1) as u64)).c = av;
                }
                Ok(p)
            }
        }
    }

    fn match_pattern(
        &mut self,
        pat: &Pattern,
        scrut: Value,
        fail_lbl: &str,
        layout: &DataLayout,
        saved: &mut Vec<(String, Option<Value>)>,
    ) -> Result<(), MirError> {
        match pat.kind {
            PatternKind::Wildcard => Ok(()),
            PatternKind::Var => {
                if !pat.name.is_empty() {
                    let old = self.env.insert(pat.name.clone(), scrut);
                    saved.push((pat.name.clone(), old));
                }
                Ok(())
            }
            PatternKind::Literal => {
                let val = if pat.lit == "true" {
                    1u64
                } else if pat.lit == "false" || pat.lit == "()" {
                    0u64
                } else if let Ok(v) = pat.lit.parse::<i64>() {
                    v as u64
                } else {
                    0u64
                };
                let ok_lbl = self.add_block("pat_ok");
                self.cur_mut().term = Term::if_branch(
                    Cond::Eq,
                    scrut,
                    Value::Imm(val),
                    ok_lbl.clone(),
                    fail_lbl.to_owned(),
                );
                self.switch_to(&ok_lbl);
                Ok(())
            }
            PatternKind::Ctor => {
                let info = layout.by_ctor.get(&pat.name).ok_or_else(|| {
                    MirError::msg(format!("backend: unknown pattern ctor {:?}", pat.name))
                })?;
                match info.repr {
                    DataRepr::Enum => {
                        let ok_lbl = self.add_block("pat_ok");
                        self.cur_mut().term = Term::if_branch(
                            Cond::Eq,
                            scrut,
                            Value::Imm(info.tag),
                            ok_lbl.clone(),
                            fail_lbl.to_owned(),
                        );
                        self.switch_to(&ok_lbl);
                        Ok(())
                    }
                    DataRepr::Unboxed => {
                        if let Some(sub) = pat.args.first() {
                            self.match_pattern(sub, scrut, fail_lbl, layout, saved)?;
                        }
                        Ok(())
                    }
                    DataRepr::Sentinel {
                        sentinel,
                        unboxed_payload,
                    } => {
                        let ok_lbl = self.add_block("pat_ok");
                        let cmp = if info.arity == 0 { Cond::Eq } else { Cond::Ne };
                        self.cur_mut().term = Term::if_branch(
                            cmp,
                            scrut,
                            Value::Imm(sentinel),
                            ok_lbl.clone(),
                            fail_lbl.to_owned(),
                        );
                        self.switch_to(&ok_lbl);
                        if info.arity == 1
                            && let Some(sub) = pat.args.first()
                        {
                            let field = if unboxed_payload {
                                scrut
                            } else {
                                let r = self.fresh();
                                self.emit(Opcode::Load, r, scrut, Value::Imm(0));
                                r
                            };
                            self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                        }
                        Ok(())
                    }
                    DataRepr::Packed { tag_bits } => {
                        let mask = (1u64 << tag_bits) - 1;
                        let tag = self.fresh();
                        self.emit(Opcode::And, tag, scrut, Value::Imm(mask));
                        let ok_lbl = self.add_block("pat_ok");
                        self.cur_mut().term = Term::if_branch(
                            Cond::Eq,
                            tag,
                            Value::Imm(info.tag),
                            ok_lbl.clone(),
                            fail_lbl.to_owned(),
                        );
                        self.switch_to(&ok_lbl);
                        if info.arity == 1
                            && let Some(sub) = pat.args.first()
                        {
                            let field = self.fresh();
                            self.emit(Opcode::Sar, field, scrut, Value::Imm(tag_bits as u64));
                            self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                        }
                        Ok(())
                    }
                    DataRepr::Tagless => {
                        for (i, sub) in pat.args.iter().enumerate() {
                            let field = self.fresh();
                            self.emit(Opcode::Load, field, scrut, Value::Imm(i as u64));
                            self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                        }
                        Ok(())
                    }
                    DataRepr::Boxed => {
                        let tag = self.fresh();
                        self.emit(Opcode::Load, tag, scrut, Value::Imm(0));
                        let ok_lbl = self.add_block("pat_ok");
                        self.cur_mut().term = Term::if_branch(
                            Cond::Eq,
                            tag,
                            Value::Imm(info.tag),
                            ok_lbl.clone(),
                            fail_lbl.to_owned(),
                        );
                        self.switch_to(&ok_lbl);
                        for (i, sub) in pat.args.iter().enumerate() {
                            let field = self.fresh();
                            self.emit(Opcode::Load, field, scrut, Value::Imm((i + 1) as u64));
                            self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                        }
                        Ok(())
                    }
                }
            }
            PatternKind::Tuple => {
                // Tagless pair layout: fields at 0, 1, ...
                for (i, sub) in pat.args.iter().enumerate() {
                    let field = self.fresh();
                    self.emit(Opcode::Load, field, scrut, Value::Imm(i as u64));
                    self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                }
                Ok(())
            }
            PatternKind::Inl | PatternKind::Inr => {
                let expected_tag = u64::from(pat.kind == PatternKind::Inr);
                let tag = self.fresh();
                self.emit(Opcode::Load, tag, scrut, Value::Imm(0));
                let ok_lbl = self.add_block("pat_ok");
                self.cur_mut().term = Term::if_branch(
                    Cond::Eq,
                    tag,
                    Value::Imm(expected_tag),
                    ok_lbl.clone(),
                    fail_lbl.to_owned(),
                );
                self.switch_to(&ok_lbl);
                if let Some(sub) = pat.args.first() {
                    let field = self.fresh();
                    self.emit(Opcode::Load, field, scrut, Value::Imm(1));
                    self.match_pattern(sub, field, fail_lbl, layout, saved)?;
                }
                Ok(())
            }
        }
    }

    // -----------------------------------------------------------------------
    // Whole-Matrix Tensor E-Graph Lowering (`tensor.rs`)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn lower_tensor_expr(
        &mut self,
        root: &CoreTerm,
        md: &ModuleData,
        by_name: &DetHashMap<String, &Decl>,
        workers: &DetHashMap<String, String>,
        c_externs: &DetHashMap<String, (String, CCallPlan)>,
        layout: &mut DataLayout,
        depth: usize,
    ) -> Result<Value, MirError> {
        let mut tg = TensorGraph::new(1 << 16);
        let mut leaves: Vec<Value> = Vec::new();
        let mut scalars: Vec<Value> = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn ingest(
            b: &mut Builder,
            t: &CoreTerm,
            tg: &mut TensorGraph,
            leaves: &mut Vec<Value>,
            scalars: &mut Vec<Value>,
            md: &ModuleData,
            by_name: &DetHashMap<String, &Decl>,
            workers: &DetHashMap<String, String>,
            c_externs: &DetHashMap<String, (String, CCallPlan)>,
            layout: &mut DataLayout,
            depth: usize,
        ) -> Result<usize, MirError> {
            if t.kind == CoreKind::App
                && t.args.first().is_some_and(|h| h.kind == CoreKind::Var)
            {
                let op = t.args[0].name.as_str();
                match op {
                    "matrix_add" if t.args.len() == 3 => {
                        let a = ingest(b, &t.args[1], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        let c = ingest(b, &t.args[2], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        return Ok(tg.add(TensorOp::Add(a, c), MatShape::default()).unwrap_or(a));
                    }
                    "matrix_sub" if t.args.len() == 3 => {
                        let a = ingest(b, &t.args[1], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        let c = ingest(b, &t.args[2], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        return Ok(tg.add(TensorOp::Sub(a, c), MatShape::default()).unwrap_or(a));
                    }
                    "matrix_mul" if t.args.len() == 3 => {
                        let a = ingest(b, &t.args[1], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        let c = ingest(b, &t.args[2], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        return Ok(tg.add(TensorOp::Mul(a, c), MatShape::default()).unwrap_or(a));
                    }
                    "matrix_transpose" if t.args.len() == 2 => {
                        let a = ingest(b, &t.args[1], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        return Ok(tg.add(TensorOp::Transpose(a), MatShape::default()).unwrap_or(a));
                    }
                    "matrix_scale" if t.args.len() == 3 => {
                        let s = b.lower(&t.args[1], md, by_name, workers, c_externs, layout, depth + 1)?;
                        let sid = scalars.len();
                        scalars.push(s);
                        let a = ingest(b, &t.args[2], tg, leaves, scalars, md, by_name, workers, c_externs, layout, depth + 1)?;
                        return Ok(tg.add(TensorOp::Scale(sid, a), MatShape::default()).unwrap_or(a));
                    }
                    _ => {}
                }
            }
            let mv = b.lower(t, md, by_name, workers, c_externs, layout, depth + 1)?;
            let lid = leaves.len();
            leaves.push(mv);
            let shape = b
                .mat_dims
                .get(&mv)
                .map(|&(r, c)| MatShape {
                    rows: Some(r),
                    cols: Some(c),
                })
                .unwrap_or_default();
            Ok(tg.add(TensorOp::Leaf(lid), shape).unwrap_or(0))
        }

        let orig_root = ingest(
            self,
            root,
            &mut tg,
            &mut leaves,
            &mut scalars,
            md,
            by_name,
            workers,
            c_externs,
            layout,
            depth,
        )?;
        let (best, chosen) = if self.reference_mode {
            (det_map(), orig_root)
        } else {
            tg.saturate();
            let best = tg.extract_best();
            let root_cls = tg.find(orig_root);
            let chosen = best.get(&root_cls).copied().unwrap_or(orig_root);
            (best, chosen)
        };

        self.fn_.tensor_rewrites += tg.rewrites;
        if tg.saturated {
            self.fn_.tensor_saturated += 1;
        }
        if tg.budget_hit {
            self.fn_.tensor_budget_hit += 1;
        }
        if chosen != orig_root {
            self.fn_.tensor_fusions += 1;
            let claim = tg.claim(orig_root, chosen, &best);
            if let Ok(s) = String::from_utf8(claim.lhs) {
                self.fn_.tensor_claims.push(s);
            }
        }

        fn emit_tensor(
            b: &mut Builder,
            tg: &TensorGraph,
            best: &DetHashMap<usize, usize>,
            nid: usize,
            leaves: &[Value],
            scalars: &[Value],
        ) -> Value {
            match tg.node(nid) {
                TensorOp::Leaf(i) => leaves[i],
                TensorOp::Transpose(a) => {
                    let ca = best.get(&tg.find_const(a)).copied().unwrap_or(a);
                    let ma = emit_tensor(b, tg, best, ca, leaves, scalars);
                    let (r, c) = b.matrix_dims(ma);
                    let (dst, _) = b.alloc_matrix(c, r, false);
                    b.counted_loop(r, |b, i| {
                        b.counted_loop(c, |b, j| {
                            let sidx = b.fresh();
                            let t1 = b.fresh();
                            b.emit(Opcode::Mul, t1, i, c);
                            b.emit(Opcode::Add, sidx, t1, j);
                            let v = b.fresh();
                            b.emit(Opcode::Load, v, ma, sidx);
                            let didx = b.fresh();
                            let t2 = b.fresh();
                            b.emit(Opcode::Mul, t2, j, r);
                            b.emit(Opcode::Add, didx, t2, i);
                            b.emit(Opcode::Store, Value::None, dst, didx).c = v;
                        });
                    });
                    dst
                }
                TensorOp::Scale(k, a) => {
                    let ca = best.get(&tg.find_const(a)).copied().unwrap_or(a);
                    let ma = emit_tensor(b, tg, best, ca, leaves, scalars);
                    let sv = scalars[k];
                    let (r, c) = b.matrix_dims(ma);
                    let (dst, n) = b.alloc_matrix(r, c, false);
                    b.counted_loop(n, |b, idx| {
                        let x = b.fresh();
                        b.emit(Opcode::Load, x, ma, idx);
                        let p = b.fresh();
                        b.emit(Opcode::Mul, p, sv, x);
                        b.emit(Opcode::Store, Value::None, dst, idx).c = p;
                    });
                    dst
                }
                TensorOp::Add(a, rhs) | TensorOp::Sub(a, rhs) => {
                    let is_sub = matches!(tg.node(nid), TensorOp::Sub(_, _));
                    let ca = best.get(&tg.find_const(a)).copied().unwrap_or(a);
                    let cb = best.get(&tg.find_const(rhs)).copied().unwrap_or(rhs);
                    let ma = emit_tensor(b, tg, best, ca, leaves, scalars);
                    let mb = emit_tensor(b, tg, best, cb, leaves, scalars);
                    let (r, c) = b.matrix_dims(ma);
                    let (dst, n) = b.alloc_matrix(r, c, false);
                    b.counted_loop(n, |b, idx| {
                        let va = b.fresh();
                        let vb = b.fresh();
                        let res = b.fresh();
                        b.emit(Opcode::Load, va, ma, idx);
                        b.emit(Opcode::Load, vb, mb, idx);
                        b.emit(if is_sub { Opcode::Sub } else { Opcode::Add }, res, va, vb);
                        b.emit(Opcode::Store, Value::None, dst, idx).c = res;
                    });
                    dst
                }
                TensorOp::Mul(a, rhs) => {
                    let ca = best.get(&tg.find_const(a)).copied().unwrap_or(a);
                    let cb = best.get(&tg.find_const(rhs)).copied().unwrap_or(rhs);
                    let ma = emit_tensor(b, tg, best, ca, leaves, scalars);
                    let mb = emit_tensor(b, tg, best, cb, leaves, scalars);
                    let (m, k_dim) = b.matrix_dims(ma);
                    let (_, n) = b.matrix_dims(mb);
                    let (dst, _) = b.alloc_matrix(m, n, true);
                    b.counted_loop(m, |b, i| {
                        b.counted_loop(n, |b, j| {
                            let didx = b.fresh();
                            let ir = b.fresh();
                            b.emit(Opcode::Mul, ir, i, n);
                            b.emit(Opcode::Add, didx, ir, j);
                            b.counted_loop(k_dim, |b, k| {
                                let aidx = b.fresh();
                                let ik = b.fresh();
                                b.emit(Opcode::Mul, ik, i, k_dim);
                                b.emit(Opcode::Add, aidx, ik, k);
                                let bidx = b.fresh();
                                let kn = b.fresh();
                                b.emit(Opcode::Mul, kn, k, n);
                                b.emit(Opcode::Add, bidx, kn, j);
                                let va = b.fresh();
                                let vb = b.fresh();
                                let prod = b.fresh();
                                let acc = b.fresh();
                                let sum = b.fresh();
                                b.emit(Opcode::Load, va, ma, aidx);
                                b.emit(Opcode::Load, vb, mb, bidx);
                                b.emit(Opcode::Mul, prod, va, vb);
                                b.emit(Opcode::Load, acc, dst, didx);
                                b.emit(Opcode::Add, sum, acc, prod);
                                b.emit(Opcode::Store, Value::None, dst, didx).c = sum;
                            });
                        });
                    });
                    dst
                }
            }
        }

        Ok(emit_tensor(self, &tg, &best, chosen, &leaves, &scalars))
    }

    // -----------------------------------------------------------------------
    // Builtins, `perform Io.*`, `perform Bpf.*`, `sbi_call`/`sbi_value`
    // -----------------------------------------------------------------------

    fn try_lower_io_perform(
        &mut self,
        op: &str,
        args: &[Value],
    ) -> Result<Option<Value>, MirError> {
        let res = match op {
            "write" if args.len() == 2 => {
                let len = self.fresh();
                self.emit(Opcode::Load, len, args[1], Value::Imm(u64::MAX));
                self.emit_call(
                    Value::None,
                    RT_OUT,
                    SmallVec::from_slice(&[args[0], args[1], len]),
                );
                Value::Imm(0)
            }
            "writeInt" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(
                    d,
                    RT_WRITE_INT_IO,
                    SmallVec::from_slice(&[args[0], args[1], Value::Imm(0)]),
                );
                Value::Imm(0)
            }
            "writeChar" if args.len() == 2 => {
                self.emit_call(
                    Value::None,
                    RT_WRITE_CHAR,
                    SmallVec::from_slice(&[args[0], args[1]]),
                );
                Value::Imm(0)
            }
            "read" if args.len() == 2 => {
                let dst = self.new_string(args[1]);
                let n = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    dst: n,
                    target: "read".to_owned(),
                    args: SmallVec::from_slice(&[args[0], dst, args[1]]),
                    ..Inst::default()
                });
                let clamped = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Select,
                    cmp: Cond::Gt,
                    dst: clamped,
                    a: n,
                    b: Value::Imm(0),
                    c: n,
                    d: Value::Imm(0),
                    ..Inst::default()
                });
                self.emit(Opcode::Store, Value::None, dst, Value::Imm(u64::MAX)).c = clamped;
                self.emit(Opcode::StoreByte, Value::None, dst, clamped).c = Value::Imm(0);
                dst
            }
            "readAll" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(d, RT_READ_ALL, SmallVec::from_slice(args));
                d
            }
            "poll" if args.len() == 1 => {
                // `perform Io.poll(fd)` -> allocate `struct pollfd { fd: i32, events: i16=POLLIN(1), revents: i16 }`
                // + zero `timespec` and invoke `Sys("poll", pollfd, timespec)`.
                let pfd = self.fresh();
                self.emit(Opcode::Alloc, pfd, Value::Imm(3), Value::None);
                // Pack `(POLLIN << 32) | (fd & 0xffff_ffff)` into word 0!
                let low32 = self.fresh();
                self.emit(Opcode::And, low32, args[0], Value::Imm(0xFFFF_FFFF));
                let packed = self.fresh();
                self.emit(Opcode::Or, packed, low32, Value::Imm(1u64 << 32));
                self.emit(Opcode::Store, Value::None, pfd, Value::Imm(0)).c = packed;
                self.emit(Opcode::Store, Value::None, pfd, Value::Imm(1)).c = Value::Imm(0);
                self.emit(Opcode::Store, Value::None, pfd, Value::Imm(2)).c = Value::Imm(0);
                let ts = self.fresh();
                self.emit(Opcode::Add, ts, pfd, Value::Imm(8));
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    target: "poll".to_owned(),
                    args: SmallVec::from_slice(&[pfd, ts]),
                    ..Inst::default()
                });
                Value::Imm(0)
            }
            "open" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_OPEN, SmallVec::from_slice(args));
                d
            }
            "close" if args.len() == 1 => {
                let d = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    dst: d,
                    target: "close".to_owned(),
                    args: SmallVec::from_slice(args),
                    ..Inst::default()
                });
                d
            }
            "put" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_PUT, SmallVec::from_slice(args));
                d
            }
            "stat" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_STAT, SmallVec::from_slice(args));
                d
            }
            "unlink" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_UNLINK, SmallVec::from_slice(args));
                d
            }
            "mkdir" if args.len() == 1 => {
                let len = self.fresh();
                self.emit(Opcode::Load, len, args[0], Value::Imm(u64::MAX));
                let d = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    dst: d,
                    target: "mkdir".to_owned(),
                    args: SmallVec::from_slice(&[args[0], len]),
                    ..Inst::default()
                });
                d
            }
            "rename" if args.len() == 2 => {
                let l0 = self.fresh();
                let l1 = self.fresh();
                self.emit(Opcode::Load, l0, args[0], Value::Imm(u64::MAX));
                self.emit(Opcode::Load, l1, args[1], Value::Imm(u64::MAX));
                let d = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    dst: d,
                    target: "rename".to_owned(),
                    args: SmallVec::from_slice(&[args[0], l0, args[1], l1]),
                    ..Inst::default()
                });
                d
            }
            "readDir" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(d, RT_READ_DIR, SmallVec::from_slice(args));
                d
            }
            "args" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(d, RT_ARGS, SmallVec::from_slice(args));
                d
            }
            "environ" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(d, RT_ENVIRON, SmallVec::from_slice(args));
                d
            }
            "clock" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(d, RT_CLOCK, SmallVec::from_slice(args));
                d
            }
            "sleep" if args.len() == 1 => {
                self.emit_call(Value::None, RT_SLEEP, SmallVec::from_slice(args));
                Value::Imm(0)
            }
            "exit" if args.len() == 1 => {
                self.cur_mut().term = Term::exit(args[0]);
                let after = self.add_block("after_exit");
                self.switch_to(&after);
                Value::Imm(0)
            }
            _ => return Ok(None),
        };
        Ok(Some(res))
    }

    fn try_lower_bpf_perform(
        &mut self,
        op: &str,
        raw_args: &[CoreTerm],
        args: &[Value],
    ) -> Option<Value> {
        let mut call_target = String::new();
        let mut call_args: SmallVec<[Value; 4]> = SmallVec::new();
        match op {
            "mapLookup" | "map_lookup" | "bpf_map_lookup" if args.len() == 3 => {
                call_target.push_str("bpf%lookup");
                call_args.extend_from_slice(args);
            }
            "mapUpdate" | "map_update" | "bpf_map_update" if args.len() == 4 => {
                call_target.push_str("bpf%update");
                call_args.extend_from_slice(args);
            }
            "mapDelete" | "map_delete" | "bpf_map_delete" if args.len() == 2 => {
                call_target.push_str("bpf%delete");
                call_args.extend_from_slice(args);
            }
            "mapAdd" | "map_add" | "bpf_map_add" if args.len() == 3 => {
                call_target.push_str("bpf%add");
                call_args.extend_from_slice(args);
            }
            "ringbufOutput" | "ringbuf_output" if args.len() == 3 => {
                call_target.push_str("bpf%ringbuf");
                call_args.extend_from_slice(args);
            }
            "ktimeGetNs" | "ktime_get_ns" | "bpf_ktime_get_ns" => {
                call_target.push_str("bpf%ktime");
            }
            "smpProcessorId" | "smp_processor_id" => {
                call_target.push_str("bpf%cpu");
            }
            "currentPidTgid" | "getCurrentPidTgid" | "current_pid_tgid" => {
                call_target.push_str("bpf%pidTgid");
            }
            "prandomU32" | "getPrandomU32" | "get_prandom_u32" | "bpf_get_prandom_u32" => {
                call_target.push_str("bpf%prandom");
            }
            "redirect" if args.len() == 2 => {
                call_target.push_str("bpf%redirect");
                call_args.extend_from_slice(args);
            }
            "tracePrintk" | "trace_printk" | "bpf_trace_printk" if args.len() == 4 => {
                let raw_fmt = raw_args
                    .first()
                    .map(|t| t.text.as_str())
                    .unwrap_or("");
                let mut hex_fmt = String::with_capacity(raw_fmt.len() * 2);
                for b in raw_fmt.as_bytes() {
                    use std::fmt::Write as _;
                    let _ = write!(hex_fmt, "{b:02x}");
                }
                call_target = format!("bpf%tracePrintk${hex_fmt}");
                call_args.extend_from_slice(&args[1..4]);
            }
            "ctxLoad" | "ctx_load" if args.len() == 3 => {
                let off = args[1].as_imm()?;
                let sz = args[2].as_imm()?;
                call_target = format!("bpf%ctxLoad${off}${sz}");
                call_args.push(args[0]);
            }
            "packetLoad" | "packet_load" if args.len() == 3 => {
                let sz = args[2].as_imm()?;
                call_target = format!("bpf%packetLoad${sz}");
                call_args.push(args[0]);
                call_args.push(args[1]);
            }
            _ => return None,
        }
        let dst = self.fresh();
        self.emit_call(dst, &call_target, call_args);
        Some(dst)
    }

    fn try_lower_builtin(
        &mut self,
        name: &str,
        args: &[Value],
        workers: &DetHashMap<String, String>,
    ) -> Result<Option<Value>, MirError> {
        let res = match name {
            "float_bits" | "float_from_bits" | "char_code" | "char_of_code" | "channel_peer"
                if args.len() == 1 =>
            {
                args[0]
            }
            "float_of_int" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::IntToFloat, d, args[0], Value::None);
                d
            }
            "int_of_float" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::FloatToInt, d, args[0], Value::None);
                d
            }
            "float_sqrt" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::FSqrt, d, args[0], Value::None);
                d
            }
            "popcount" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::Popcnt, d, args[0], Value::None);
                d
            }
            "clz" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::Clz, d, args[0], Value::None);
                d
            }
            "ctz" if args.len() == 1 => {
                let d = self.fresh();
                self.emit(Opcode::Ctz, d, args[0], Value::None);
                d
            }
            "mulhi" if args.len() == 2 => {
                let d = self.fresh();
                self.emit(Opcode::MulHi, d, args[0], args[1]);
                d
            }
            "umulhi" if args.len() == 2 => {
                let d = self.fresh();
                self.emit(Opcode::UMulHi, d, args[0], args[1]);
                d
            }
            "array_new" if args.len() == 2 => self.new_array(args[0], args[1]),
            "array_len" if args.len() == 1 => {
                let n = self.fresh();
                self.emit(Opcode::Load, n, args[0], Value::Imm(u64::MAX));
                n
            }
            "array_get" | ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED
                if args.len() == 2 =>
            {
                if name != ARRAY_GET_UNCHECKED && name != ARRAY_GET_LAST_UNCHECKED {
                    self.bounds_check(args[0], args[1]);
                }
                let v = self.fresh();
                self.emit(Opcode::Load, v, args[0], args[1]);
                if name == ARRAY_GET_LAST || name == ARRAY_GET_LAST_UNCHECKED {
                    self.emit(Opcode::FreeTop, Value::None, args[0], Value::None);
                    self.fn_.arrays_freed += 1;
                }
                v
            }
            ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED if args.len() == 3 => {
                if name == ARRAY_SET_IN_PLACE {
                    self.bounds_check(args[0], args[1]);
                }
                self.emit(Opcode::Store, Value::None, args[0], args[1]).c = args[2];
                args[0]
            }
            "array_set" | ARRAY_SET_UNCHECKED if args.len() == 3 => {
                let src = args[0];
                if name == "array_set" {
                    self.bounds_check(src, args[1]);
                }
                let n = self.fresh();
                self.emit(Opcode::Load, n, src, Value::Imm(u64::MAX));
                let dst = self.alloc_array(n);
                self.counted_loop(n, |b, k| {
                    let v = b.fresh();
                    b.emit(Opcode::Load, v, src, k);
                    b.emit(Opcode::Store, Value::None, dst, k).c = v;
                });
                self.emit(Opcode::Store, Value::None, dst, args[1]).c = args[2];
                dst
            }
            "array_resize" if args.len() == 3 => {
                // `array_resize(src, new_len, fill)`: allocates new array of `new_len`,
                // copies `min(old_len, new_len)` elements from `src`, fills remainder with `fill`!
                let (src, new_len, fill) = (args[0], args[1], args[2]);
                let old_len = self.fresh();
                self.emit(Opcode::Load, old_len, src, Value::Imm(u64::MAX));
                let dst = self.alloc_array(new_len);
                let copy_n = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Select,
                    cmp: Cond::Lt,
                    dst: copy_n,
                    a: old_len,
                    b: new_len,
                    c: old_len,
                    d: new_len,
                    ..Inst::default()
                });
                self.counted_loop(copy_n, |b, k| {
                    let v = b.fresh();
                    b.emit(Opcode::Load, v, src, k);
                    b.emit(Opcode::Store, Value::None, dst, k).c = v;
                });
                let rem = self.fresh();
                self.emit(Opcode::Sub, rem, new_len, copy_n);
                self.counted_loop(rem, |b, k| {
                    let idx = b.fresh();
                    b.emit(Opcode::Add, idx, copy_n, k);
                    b.emit(Opcode::Store, Value::None, dst, idx).c = fill;
                });
                dst
            }
            "array_prefetch" if args.len() == 2 => {
                self.emit(Opcode::Prefetch, Value::None, args[0], args[1]);
                Value::Imm(0)
            }
            "numa_bind" if args.len() == 2 => {
                // `numa_bind(node : Int, bytes : Int) -> Unit ! {alloc}`:
                // binds `bytes` of the current region arena (starting at a 0-word cursor probe)
                // to NUMA node `node` via Linux `mbind(start, bytes, mask_ptr)`.
                let (node, bytes) = (args[0], args[1]);
                let start = self.fresh();
                self.emit(Opcode::Alloc, start, Value::Imm(0), Value::None);
                let mask_blk = self.fresh();
                self.emit(Opcode::Alloc, mask_blk, Value::Imm(1), Value::None);
                let mask_bit = self.fresh();
                self.emit(Opcode::Shl, mask_bit, Value::Imm(1), node);
                self.emit(Opcode::Store, Value::None, mask_blk, Value::Imm(0)).c = mask_bit;
                let rc = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Sys,
                    dst: rc,
                    target: "mbind".to_owned(),
                    args: SmallVec::from_slice(&[start, bytes, mask_blk]),
                    ..Inst::default()
                });
                Value::Imm(0)
            }
            "matrix_new" if args.len() == 2 => {
                self.trap_unless(Cond::Ge, args[0], Value::Imm(0), "shape");
                self.trap_unless(Cond::Ge, args[1], Value::Imm(0), "shape");
                let (m, _) = self.alloc_matrix(args[0], args[1], true);
                if let (Value::Imm(r), Value::Imm(c)) = (args[0], args[1]) {
                    self.mat_dims.insert(m, (r, c));
                }
                m
            }
            "matrix_rows" if args.len() == 1 => self.matrix_dims(args[0]).0,
            "matrix_cols" if args.len() == 1 => self.matrix_dims(args[0]).1,
            "matrix_get" if args.len() == 3 => {
                let (r, c) = self.matrix_dims(args[0]);
                self.trap_unless(Cond::Ge, args[1], Value::Imm(0), "mat_row_lo");
                self.trap_unless(Cond::Lt, args[1], r, "mat_row_hi");
                self.trap_unless(Cond::Ge, args[2], Value::Imm(0), "mat_col_lo");
                self.trap_unless(Cond::Lt, args[2], c, "mat_col_hi");
                let row = self.fresh();
                self.emit(Opcode::Mul, row, args[1], c);
                let idx = self.fresh();
                self.emit(Opcode::Add, idx, row, args[2]);
                let v = self.fresh();
                self.emit(Opcode::Load, v, args[0], idx);
                v
            }
            "matrix_set" if args.len() == 4 => {
                let (src, ri, ci, val) = (args[0], args[1], args[2], args[3]);
                let (r, c) = self.matrix_dims(src);
                self.trap_unless(Cond::Ge, ri, Value::Imm(0), "mat_row_lo");
                self.trap_unless(Cond::Lt, ri, r, "mat_row_hi");
                self.trap_unless(Cond::Ge, ci, Value::Imm(0), "mat_col_lo");
                self.trap_unless(Cond::Lt, ci, c, "mat_col_hi");
                let (dst, n) = self.alloc_matrix(r, c, false);
                self.counted_loop(n, |b, k| {
                    let v = b.fresh();
                    b.emit(Opcode::Load, v, src, k);
                    b.emit(Opcode::Store, Value::None, dst, k).c = v;
                });
                let row = self.fresh();
                self.emit(Opcode::Mul, row, ri, c);
                let idx = self.fresh();
                self.emit(Opcode::Add, idx, row, ci);
                self.emit(Opcode::Store, Value::None, dst, idx).c = val;
                dst
            }
            "generation_check" if args.len() == 3 => {
                self.trap_unless_code(
                    Cond::Eq,
                    args[0],
                    args[1],
                    "generation",
                    GENERATION_EXIT_CODE,
                );
                args[2]
            }
            "print_int" if args.len() == 1 => {
                let d = self.fresh();
                self.emit_call(
                    d,
                    RT_WRITE_INT,
                    SmallVec::from_slice(&[Value::Imm(1), args[0], Value::Imm(1)]),
                );
                args[0]
            }
            "print_string" if args.len() == 1 => {
                let len = self.fresh();
                self.emit(Opcode::Load, len, args[0], Value::Imm(u64::MAX));
                self.emit_call(
                    Value::None,
                    RT_OUT,
                    SmallVec::from_slice(&[Value::Imm(1), args[0], len]),
                );
                args[0]
            }
            "string_len" if args.len() == 1 => {
                let n = self.fresh();
                self.emit(Opcode::Load, n, args[0], Value::Imm(u64::MAX));
                n
            }
            "string_byte" if args.len() == 2 => {
                self.bounds_check(args[0], args[1]);
                let b = self.fresh();
                self.emit(Opcode::LoadByte, b, args[0], args[1]);
                b
            }
            "string_slice" if args.len() == 3 => {
                // `string_slice(s, lo, hi)` -> bounds-checked substring copy of `s[lo..hi]`.
                let (s, lo, hi) = (args[0], args[1], args[2]);
                let total = self.fresh();
                self.emit(Opcode::Load, total, s, Value::Imm(u64::MAX));
                self.trap_unless(Cond::Ge, lo, Value::Imm(0), "slice_lo");
                self.trap_unless(Cond::Ge, hi, lo, "slice_ord");
                self.trap_unless(Cond::Le, hi, total, "slice_hi");
                let slen = self.fresh();
                self.emit(Opcode::Sub, slen, hi, lo);
                let dst = self.new_string(slen);
                self.counted_loop(slen, |b, k| {
                    let src_off = b.fresh();
                    b.emit(Opcode::Add, src_off, lo, k);
                    let ch = b.fresh();
                    b.emit(Opcode::LoadByte, ch, s, src_off);
                    b.emit(Opcode::StoreByte, Value::None, dst, k).c = ch;
                });
                dst
            }
            "string_of_bytes" if args.len() == 1 => {
                // `string_of_bytes(byte_array)` -> packs word array of bytes into arena String.
                let arr = args[0];
                let n = self.fresh();
                self.emit(Opcode::Load, n, arr, Value::Imm(u64::MAX));
                let dst = self.new_string(n);
                self.counted_loop(n, |b, k| {
                    let w = b.fresh();
                    b.emit(Opcode::Load, w, arr, k);
                    b.emit(Opcode::StoreByte, Value::None, dst, k).c = w;
                });
                dst
            }
            "string_of_bytes" if args.len() == 3 => {
                // `string_of_bytes(byte_array, lo, hi)` -> bounds-checked slice `arr[lo..hi]` packed into arena String.
                let (arr, lo, hi) = (args[0], args[1], args[2]);
                let total = self.fresh();
                self.emit(Opcode::Load, total, arr, Value::Imm(u64::MAX));
                self.trap_unless(Cond::Ge, lo, Value::Imm(0), "bytes_lo");
                self.trap_unless(Cond::Ge, hi, lo, "bytes_ord");
                self.trap_unless(Cond::Le, hi, total, "bytes_hi");
                let slen = self.fresh();
                self.emit(Opcode::Sub, slen, hi, lo);
                let dst = self.new_string(slen);
                self.counted_loop(slen, |b, k| {
                    let idx = b.fresh();
                    b.emit(Opcode::Add, idx, lo, k);
                    let w = b.fresh();
                    b.emit(Opcode::Load, w, arr, idx);
                    b.emit(Opcode::StoreByte, Value::None, dst, k).c = w;
                });
                dst
            }
            "string_eq" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_STR_EQ, SmallVec::from_slice(args));
                d
            }
            "string_concat" if args.len() == 2 => {
                let d = self.fresh();
                self.emit_call(d, RT_STR_CONCAT, SmallVec::from_slice(args));
                d
            }
            "sbi_call" | "sbi_value" => {
                // RISC-V SBI ecall lowering (freestanding supervisor binary interface).
                let dst = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Call,
                    dst,
                    target: if name == "sbi_call" {
                        "hi%sbi_call".to_owned()
                    } else {
                        "hi%sbi_value".to_owned()
                    },
                    args: SmallVec::from_slice(args),
                    ..Inst::default()
                });
                dst
            }
            "channel_new" if args.len() == 1 => {
                self.trap_unless(Cond::Gt, args[0], Value::Imm(0), "capacity");
                let words = self.fresh();
                self.emit(Opcode::Add, words, args[0], Value::Imm(3));
                let c = self.fresh();
                self.emit(Opcode::Alloc, c, words, Value::None);
                self.emit(Opcode::Store, Value::None, c, Value::Imm(0)).c = Value::Imm(0);
                self.emit(Opcode::Store, Value::None, c, Value::Imm(1)).c = Value::Imm(0);
                self.emit(Opcode::Store, Value::None, c, Value::Imm(2)).c = args[0];
                c
            }
            "shared_new" if args.len() == 1 => {
                self.trap_unless(Cond::Ge, args[0], Value::Imm(0), "shared size");
                let p = self.fresh();
                self.emit(Opcode::Alloc, p, args[0], Value::None);
                p
            }
            "atomic_get" | "atomic_set" | "atomic_add" | "atomic_cas" => {
                let op = match name {
                    "atomic_get" => ATOMIC_GET,
                    "atomic_set" => ATOMIC_SET,
                    "atomic_add" => ATOMIC_ADD,
                    _ => ATOMIC_CAS,
                };
                let dst = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Atomic,
                    dst,
                    target: op.to_owned(),
                    args: SmallVec::from_slice(args),
                    ..Inst::default()
                });
                dst
            }
            "spawn" if args.len() == 2 => {
                let worker = workers
                    .get("apply%1")
                    .cloned()
                    .unwrap_or_else(|| "apply%1$body".to_owned());
                let task = self.fresh();
                self.emit(Opcode::Alloc, task, Value::Imm(4), Value::None);
                // 4-word task layout shared by x86-64/AArch64/RISC-V/Wasm/LLVM/MIR interp:
                // [0] = tid/futex word, [1] = return value, [2] = closure, [3] = arg.
                self.emit(Opcode::Store, Value::None, task, Value::Imm(2)).c = args[0];
                self.emit(Opcode::Store, Value::None, task, Value::Imm(3)).c = args[1];
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Spawn,
                    target: worker,
                    args: SmallVec::from_slice(&[task]),
                    ..Inst::default()
                });
                task
            }
            "join" if args.len() == 1 => {
                let dst = self.fresh();
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Join,
                    dst,
                    args: SmallVec::from_slice(args),
                    ..Inst::default()
                });
                dst
            }
            "mmio_read8" | "mmio_read16" | "mmio_read32" | "mmio_read64" if args.len() == 1 => {
                let w = match name {
                    "mmio_read8" => 1,
                    "mmio_read16" => 2,
                    "mmio_read32" => 4,
                    _ => 8,
                };
                let dst = self.fresh();
                self.emit(Opcode::MMIORead, dst, args[0], Value::Imm(w));
                dst
            }
            "mmio_write8" | "mmio_write16" | "mmio_write32" | "mmio_write64"
                if args.len() == 2 =>
            {
                let w = match name {
                    "mmio_write8" => 1,
                    "mmio_write16" => 2,
                    "mmio_write32" => 4,
                    _ => 8,
                };
                self.emit(Opcode::MMIOWrite, Value::None, args[0], Value::Imm(w)).c = args[1];
                Value::Imm(0)
            }
            "mmio_barrier" => {
                self.cur_mut().insts.push(Inst {
                    op: Opcode::Fence,
                    target: crate::types::FENCE_IO.to_owned(),
                    ..Inst::default()
                });
                Value::Imm(0)
            }
            _ => {
                if let Some(res) = self.try_lower_bpf_perform(name, &[], args) {
                    res
                } else {
                    return Ok(None);
                }
            }
        };
        Ok(Some(res))
    }

    fn lower_channel_op(&mut self, label: &str, args: &[Value]) -> Result<Value, MirError> {
        let c = args[0];
        let head = self.fresh();
        let tail = self.fresh();
        let cap = self.fresh();
        self.emit(Opcode::Load, head, c, Value::Imm(0));
        self.emit(Opcode::Load, tail, c, Value::Imm(1));
        self.emit(Opcode::Load, cap, c, Value::Imm(2));
        self.fn_.session_ops += 1;

        if label == "send" || label == "select" {
            if args.len() < 2 {
                return Err(MirError::msg("backend: channel send requires message"));
            }
            let used = self.fresh();
            self.emit(Opcode::Sub, used, tail, head);
            self.trap_unless_code(Cond::Lt, used, cap, "channel_full", CHANNEL_FULL_EXIT_CODE);
            let rem = self.fresh();
            self.emit(Opcode::Mod, rem, tail, cap);
            let slot = self.fresh();
            self.emit(Opcode::Add, slot, rem, Value::Imm(3));
            self.emit(Opcode::Store, Value::None, c, slot).c = args[1];
            let next = self.fresh();
            self.emit(Opcode::Add, next, tail, Value::Imm(1));
            self.emit(Opcode::Store, Value::None, c, Value::Imm(1)).c = next;
            Ok(args[1])
        } else {
            self.trap_unless_code(Cond::Ne, head, tail, "channel_empty", CHANNEL_EMPTY_EXIT_CODE);
            let rem = self.fresh();
            self.emit(Opcode::Mod, rem, head, cap);
            let slot = self.fresh();
            self.emit(Opcode::Add, slot, rem, Value::Imm(3));
            let v = self.fresh();
            self.emit(Opcode::Load, v, c, slot);
            let next = self.fresh();
            self.emit(Opcode::Add, next, head, Value::Imm(1));
            self.emit(Opcode::Store, Value::None, c, Value::Imm(0)).c = next;
            Ok(v)
        }
    }
}

fn restore_env(env: &mut DetHashMap<String, Value>, name: String, old: Option<Value>) {
    if let Some(v) = old {
        env.insert(name, v);
    } else {
        env.remove(&name);
    }
}

fn float_prim(name: &str) -> Option<(Opcode, bool)> {
    Some(match name {
        "fadd" => (Opcode::FAdd, false),
        "fsub" => (Opcode::FSub, false),
        "fmul" => (Opcode::FMul, false),
        "fdiv" => (Opcode::FDiv, false),
        "feq" => (Opcode::FEq, false),
        "fne" => (Opcode::FNe, false),
        "flt" => (Opcode::FLt, false),
        "fle" => (Opcode::FLe, false),
        "fgt" => (Opcode::FLt, true),
        "fge" => (Opcode::FLe, true),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// C ABI calling convention planning (scalar wrapper around `cabi::plan_c_call`)
// ---------------------------------------------------------------------------

/// Plans a platform C ABI [`CConv`] for scalar parameters/result on `target`.
pub fn plan_c_conv(target: Target, params: &[Class], result: Option<Class>, symbol: &str) -> CConv {
    use crate::cabi::{CType, plan_c_call};
    let cparams: Vec<CType> = params
        .iter()
        .map(|&c| {
            if c == Class::Float {
                CType::Float64
            } else {
                CType::Int {
                    bits: 64,
                    signed: true,
                }
            }
        })
        .collect();
    let cres = match result {
        None => CType::Void,
        Some(Class::Float) => CType::Float64,
        Some(Class::Int) => CType::Int {
            bits: 64,
            signed: true,
        },
    };
    plan_c_call(target, &cparams, &cres, None, symbol)
        .sig
        .c
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// Profiling instrumentation, `hilang.profile` I/O, and `max_c / 16` threshold
// ---------------------------------------------------------------------------

/// Default filename for PGO profile counts.
pub const PROFILE_FILE: &str = "hilang.profile";

/// Instruments every basic block with a counter increment at `OpProfileBase`,
/// and adds a `hi%write_profile` flush before entry exit writing `hilang.profile`.
pub fn instrument_profile(m: &mut Module) -> usize {
    let mut total = 0usize;
    for f in &mut m.functions {
        let mut next_reg = crate::ops::max_vreg(f) + 1;
        let base = Value::VReg(next_reg);
        next_reg += 1;
        if let Some(entry) = f.blocks.first_mut() {
            let insert_at = entry
                .insts
                .iter()
                .take_while(|i| i.op == Opcode::LoadParam)
                .count();
            entry.insts.insert(
                insert_at,
                Inst::new(Opcode::ProfileBase, base, Value::None, Value::None),
            );
        }
        for (bi, b) in f.blocks.iter_mut().enumerate() {
            let insert_at = b
                .insts
                .iter()
                .take_while(|i| {
                    matches!(i.op, Opcode::Phi | Opcode::LoadParam | Opcode::ProfileBase)
                })
                .count();
            let c0 = Value::VReg(next_reg);
            let c1 = Value::VReg(next_reg + 1);
            next_reg += 2;
            let idx = Value::Imm((total + bi) as u64);
            let mut st = Inst::new(Opcode::Store, Value::None, base, idx);
            st.c = c1;
            b.insts.splice(
                insert_at..insert_at,
                [
                    Inst::new(Opcode::Load, c0, base, idx),
                    Inst::new(Opcode::Add, c1, c0, Value::Imm(1)),
                    st,
                ],
            );
        }
        total += f.blocks.len();
    }
    m.profile_bytes = total * 8;
    m.heap = true;

    // Emit profile flush helper writing `hilang.profile` via `create`/`write`/`close`!
    let path_sym = m.rodata.string_symbol(PROFILE_FILE);
    let mut flush_entry = Block::new("entry");
    let (v_path, v_fd, v_base) = (Value::VReg(0), Value::VReg(1), Value::VReg(2));
    flush_entry.insts.push(Inst {
        op: Opcode::DataAddr,
        dst: v_path,
        target: path_sym,
        ..Inst::default()
    });
    flush_entry.insts.push(Inst {
        op: Opcode::Sys,
        dst: v_fd,
        target: "create".to_owned(),
        args: SmallVec::from_slice(&[v_path, Value::Imm(PROFILE_FILE.len() as u64)]),
        ..Inst::default()
    });
    flush_entry.term = Term::if_branch(Cond::Ge, v_fd, Value::Imm(0), "write_prof", "done");

    let mut write_prof = Block::new("write_prof");
    write_prof
        .insts
        .push(Inst::new(Opcode::ProfileBase, v_base, Value::None, Value::None));
    write_prof.insts.push(Inst {
        op: Opcode::Sys,
        target: "write".to_owned(),
        args: SmallVec::from_slice(&[v_fd, v_base, Value::Imm(m.profile_bytes as u64)]),
        ..Inst::default()
    });
    write_prof.insts.push(Inst {
        op: Opcode::Sys,
        target: "close".to_owned(),
        args: SmallVec::from_slice(&[v_fd]),
        ..Inst::default()
    });
    write_prof.term = Term::branch("done");

    let mut done = Block::new("done");
    done.term = Term::ret(Value::Imm(0));

    let entry_name = m.entry.clone();
    if let Some(ent) = m.function_mut(&entry_name) {
        for b in &mut ent.blocks {
            if b.term.kind == crate::types::TermKind::Exit {
                b.insts
                    .push(Inst::call(Value::None, "hi%write_profile", SmallVec::new()));
            }
        }
    }
    m.functions.push(Function {
        name: "hi%write_profile".to_owned(),
        params: Vec::new(),
        result: Class::Int,
        blocks: vec![flush_entry, write_prof, done],
        ..Function::default()
    });

    total
}

/// Serializes collected block execution counts to `path` (`hilang.profile`).
pub fn write_profile_file(
    path: &Path,
    counts: &BTreeMap<String, Vec<u64>>,
) -> Result<(), MirError> {
    let mut out = String::new();
    for (name, vec) in counts {
        out.push_str(name);
        for &c in vec {
            out.push(' ');
            out.push_str(&c.to_string());
        }
        out.push('\n');
    }
    std::fs::write(path, out).map_err(|e| MirError::msg(format!("profile write: {e}")))
}

/// Parses a `hilang.profile` text file into per-function block counts.
pub fn read_profile_file(path: &Path) -> Result<BTreeMap<String, Vec<u64>>, MirError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| MirError::msg(format!("profile read: {e}")))?;
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(name) = parts.next() else { continue };
        let mut counts = Vec::new();
        for tok in parts {
            let c: u64 = tok
                .parse()
                .map_err(|_| MirError::msg(format!("profile parse: bad count {tok:?}")))?;
            counts.push(c);
        }
        out.insert(name.to_owned(), counts);
    }
    Ok(out)
}

/// Applies collected profile block counts, marking zero-count blocks cold and
/// blocks with `count >= max_c / 16` hot (matching Go `profile.go`).
pub fn apply_profile(m: &mut Module, prof: &Profiling) -> Result<(usize, usize), MirError> {
    let Some(counts) = &prof.counts else {
        return Ok((0, 0));
    };
    let (mut cold, mut hot) = (0usize, 0usize);
    for f in &mut m.functions {
        let Some(blk_counts) = counts.get(&f.name) else {
            continue;
        };
        if blk_counts.len() != f.blocks.len() {
            return Err(MirError::msg(format!(
                "backend: profile for {} has {} blocks, expected {}",
                f.name,
                blk_counts.len(),
                f.blocks.len()
            )));
        }
        let max_c = blk_counts.iter().copied().max().unwrap_or(0);
        let hot_thresh = (max_c / 16).max(1);
        for (b, &c) in f.blocks.iter_mut().zip(blk_counts) {
            if c == 0 {
                b.cold = true;
                b.hot = false;
                cold += 1;
            } else if c >= hot_thresh {
                b.hot = true;
                b.cold = false;
                hot += 1;
            }
        }
    }
    Ok((cold, hot))
}
