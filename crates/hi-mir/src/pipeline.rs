//! Top-level MIR lowering, Rayon wave-parallel CGSCC optimization pipeline,
//! sound rollback of unproved optimizations, SSA destruction + Pettis-Hansen
//! layout, register allocation with Rideau-Leroy verification, and LIR validation.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::ModuleData;
use rayon::prelude::*;

use crate::aegraph::optimize_aegraph;
use crate::build::{apply_profile, build_with_opts, instrument_profile};
use crate::cfg::{
    cfg_egraph, eliminate_tail_recursion, if_convert, layout_blocks, remove_unreachable_blocks,
    simplify_cfg,
};
use crate::dce::{eliminate_dead_code, remove_unused_functions};
use crate::effects::{
    CallClass, CallSummaries, check_call_summaries, classify_calls, compute_call_summaries,
    eliminate_redundant_calls, record_call_summaries, removable_calls,
};
use crate::inline::{call_graph_sccs, call_graph_waves, inline_into, plan_inlining};
use crate::loops::{simplify_induction_variables, unroll_loops, vector_lanes, vectorize_loops};
use crate::memssa::{ModRef, compute_mod_ref, optimize_memory, scalar_replace_aggregates};
use crate::postopt::{
    expand_bit_counts, expand_mul_high, expand_overflow_checks, expand_regions,
    expose_module_tail_calls, form_and_not, form_test_branches, grade_report, place_module_frames,
    schedule_module, verify_constant_time, verify_flow, verify_module_regions, verify_no_alloc,
    verify_reclaim, verify_regions, verify_size_budgets,
};
use crate::ranges::optimize_ranges;
use crate::reference::{
    encode_build_inputs_b64, encode_build_payload_with_b64,
    prove_against_reference_with_summaries, reference_module_cached,
};
use crate::regalloc::{
    allocate, check_allocation, encode_witness, validate_allocated_locations,
};
use crate::regfile::{frame_for, reg_file_key, reg_file_of};
use crate::sccp::{sccp, specialize_constant_result};
use crate::ssa::{
    destroy_ssa, simplify_phis, sink_phi_updates, tie_shift_adds, verify_module_ssa, verify_ssa,
    verify_types,
};
use crate::stripmine::{prove_inlining, symbolic_prove, vector_proof};
use crate::superopt::superoptimize_blocks_for_cpu;
use crate::text::format_function;
use crate::types::{
    BuildInputs, Function, MirError, Module, Options, PassValidation, RECLAIM_STAGES, REL_CHECKED,
    REL_CONST_RESULT, REL_EQUATIONS, REL_REFERENCE, Report, ResourceBudget, RuleClaim,
    STAGE_AEGRAPH, STAGE_AND_NOT, STAGE_BUILD, STAGE_CALLS, STAGE_CFG, STAGE_CT, STAGE_DCE,
    STAGE_FLOW, STAGE_INDVARS, STAGE_INLINE, STAGE_LAYOUT, STAGE_LOWER, STAGE_MEMORY,
    STAGE_NO_ALLOC, STAGE_PIPELINE, STAGE_RANGES, STAGE_REGALLOC, STAGE_REGIONS, STAGE_SCCP,
    STAGE_SCHEDULE, STAGE_SIZE, STAGE_SSA, STAGE_SUPEROPT, STAGE_TEST_BRANCH, STAGE_TYPES,
    STAGE_UNROLL, STAGE_VECTOR, stage_runs,
};
use crate::validate::{block_order_proof, prove_value_graph, validate_module};

fn is_disabled(disabled: &[String], stage: &str) -> bool {
    disabled.iter().any(|s| s == stage)
}

fn count_instructions(m: &Module) -> usize {
    m.functions
        .iter()
        .map(|f| f.blocks.iter().map(|b| b.insts.len() + 1).sum::<usize>())
        .sum()
}

fn record_checks(stage: &str, m: &Module, rep: &mut Report) {
    for f in &m.functions {
        let h = f.hash();
        let mut v = PassValidation::new(stage, &f.name, h, h);
        v.add_claim(REL_CHECKED, None);
        rep.validation.push(v);
    }
}

/// Lowers a CORE [`ModuleData`] through MIR construction, non-vacuous
/// `reference-lowering` validation, capability expansion, SSA verification,
/// wave-parallel CGSCC optimization (with rollback of unproved rewrites),
/// contract verification, overflow expansion, and deterministic reclamation checks.
pub fn lower(md: ModuleData, core_hash: Hash, opts: &Options) -> Result<(Module, Report), MirError> {
    let core_bytes = hi_kernel::encode_module_data(&md);
    let mut build_constants = opts.constants.clone();
    if opts.freestanding {
        build_constants.insert("\0freestanding".to_owned(), 1);
    }
    let build_inputs = BuildInputs {
        core_bytes,
        target: opts.target,
        cpu: opts.cpu,
        constants: build_constants,
    };

    let mut m = build_with_opts(
        md,
        opts.target,
        opts.cpu,
        &opts.constants,
        opts.freestanding,
        false,
    )?;
    let mut rep = Report::default();

    // Non-vacuous STAGE_BUILD (`reference-lowering`): rebuild syntax-directed
    // reference module from `core_bytes` once and prove each function equivalent via VG!
    let (ref_mod, ref_calls) = reference_module_cached(&build_inputs)?;
    let inputs_b64 = encode_build_inputs_b64(&build_inputs);
    let build_records: Vec<PassValidation> = m
        .functions
        .par_iter()
        .map(|f| {
            let text = format_function(f);
            let h = f.hash();
            let mut v = PassValidation::new(STAGE_BUILD, &f.name, core_hash, h);
            if let Some(ref_fn) = ref_mod.function(&f.name)
                && prove_against_reference_with_summaries(
                    ref_fn,
                    f,
                    &ref_calls,
                    opts.budget.vg_node_budget,
                )
            {
                let payload = encode_build_payload_with_b64(&inputs_b64, Some(&text));
                v.add_claim(REL_REFERENCE, Some(payload));
            } else {
                v.unverified = "reference-lowering: value-graph did not close".to_owned();
            }
            v
        })
        .collect();
    rep.validation.extend(build_records);

    // Profiling instrumentation or profile application.
    if opts.profile.instrument && opts.profile.counts.is_some() {
        return Err(MirError::msg(
            "backend: cannot both instrument and apply a profile",
        ));
    }
    if opts.profile.instrument {
        rep.profile_counters = instrument_profile(&mut m);
    } else if opts.profile.counts.is_some() {
        let (cold, hot) = apply_profile(&mut m, &opts.profile)?;
        rep.profile_cold_blocks = cold;
        rep.profile_hot_blocks = hot;
    }

    m.freestanding = opts.freestanding;
    m.c_runtime = opts.c_runtime && !opts.freestanding;

    // Parallel target capability expansion.
    expand_bit_counts(&mut m);
    expand_mul_high(&mut m);

    rep.instructions_in = count_instructions(&m);
    rep.closures = m.closures;
    rep.handlers_expanded = m.handlers_expanded;
    rep.data_enum = m.data_counts.r#enum;
    rep.data_unboxed = m.data_counts.unboxed;
    rep.data_sentinel = m.data_counts.sentinel;
    rep.data_packed = m.data_counts.packed;
    rep.data_boxed = m.data_counts.boxed;
    for f in &m.functions {
        rep.region_resets += f.region_resets;
        rep.arrays_freed += f.arrays_freed;
        rep.exception_joins += f.exn_joins;
        rep.fences_inserted += f.fences;
        rep.fences_elided += f.fences_elided;
        rep.session_ops += f.session_ops;
        rep.tensor_rewrites += f.tensor_rewrites;
        rep.tensor_fusions += f.tensor_fusions;
        rep.tensor_saturations += f.tensor_saturated;
        rep.tensor_budget_hits += f.tensor_budget_hit;
    }

    verify_module_ssa(&m)?;
    let init_sums = compute_mod_ref(&m);
    verify_module_regions(&m, &init_sums)?;

    if stage_runs(opts.opt, STAGE_PIPELINE) && !is_disabled(&opts.disable_stages, STAGE_PIPELINE) {
        optimize_with_disabled(&mut m, opts.opt, &opts.disable_stages, opts.budget, &mut rep)?;
    } else {
        // At opt 0, still prune unreachable blocks cleanly.
        m.functions.par_iter_mut().for_each(|f| {
            remove_unreachable_blocks(f);
        });
        rep.strategies.push("no-opt".to_owned());
    }

    expose_module_tail_calls(&mut m, &mut rep)?;
    record_checks(STAGE_FLOW, &m, &mut rep);

    rep.constant_time_verified = verify_constant_time(&m)?;
    record_checks(STAGE_CT, &m, &mut rep);

    let final_sums = compute_mod_ref(&m);
    rep.no_alloc_verified = verify_no_alloc(&m, &final_sums)?;
    record_checks(STAGE_NO_ALLOC, &m, &mut rep);

    let (grades, wcet) = grade_report(&m);
    rep.grades = grades;
    rep.wcet = wcet;

    place_module_frames(&mut m, &mut rep)?;

    // Form `AndNot` + cleanup DCE with validation & rollback if unproved!
    {
        let pure = removable_calls(&m);
        let calls = compute_call_summaries(&m);
        let pre_fns: Vec<(Function, Hash)> =
            m.functions.iter().map(|f| (f.clone(), f.hash())).collect();
        form_and_not(&mut m);
        for (i, func) in m.functions.iter_mut().enumerate() {
            let (pre_fn, pre_h) = &pre_fns[i];
            if func.hash() == *pre_h {
                continue;
            }
            let mut dce_rep = Report::default();
            eliminate_dead_code(func, &pure, &mut dce_rep);
            let post_h = func.hash();
            if post_h == *pre_h {
                continue;
            }
            let mut claims: Vec<RuleClaim> = Vec::new();
            if let Some(c) = prove_value_graph(pre_fn, func, Some(&calls), opts.budget.vg_node_budget) {
                claims.push(c);
            } else if let Some(cs) = symbolic_prove(pre_fn, func) {
                claims.extend(cs);
            }
            if !claims.is_empty() {
                let mut v = PassValidation::new(STAGE_AND_NOT, &func.name, *pre_h, post_h);
                for c in claims {
                    v.add_claim(c.relation.clone(), Some(c.payload()));
                }
                rep.validation.push(v);
            } else {
                *func = pre_fn.clone();
                rep.changes_refused += 1;
            }
        }
    }

    expand_overflow_checks(&mut m, &mut rep);

    verify_module_ssa(&m)?;
    record_checks(STAGE_SSA, &m, &mut rep);
    record_checks(STAGE_TYPES, &m, &mut rep);

    rep.regions_verified = verify_module_regions(&m, &final_sums)?;

    let calls = compute_call_summaries(&m);
    check_call_summaries(&m, &calls)?;
    record_call_summaries(&m, &calls, &mut rep);

    verify_reclaim(&m, &final_sums)?;
    for &stage in RECLAIM_STAGES {
        record_checks(stage, &m, &mut rep);
    }

    rep.instructions_out = count_instructions(&m);
    Ok((m, rep))
}

/// Runs the full wave-parallel CGSCC SSA optimization pipeline on `m`.
pub fn optimize(m: &mut Module, opt: u8, rep: &mut Report) -> Result<(), MirError> {
    optimize_with_disabled(m, opt, &[], ResourceBudget::default(), rep)
}

/// Runs the wave-parallel CGSCC SSA optimization pipeline on `m`, skipping any
/// stages named in `disabled`. Guaranteed byte-identical across 1 vs N Rayon threads!
pub fn optimize_with_disabled(
    m: &mut Module,
    opt: u8,
    disabled: &[String],
    budget: ResourceBudget,
    rep: &mut Report,
) -> Result<(), MirError> {
    let pure = removable_calls(m);
    for f in &m.functions {
        rep.evidence_slots += f.facts.evidence_slots.len();
    }
    remove_unused_functions(m, rep);

    let sums = compute_mod_ref(m);
    let classes = classify_calls(m, &sums);
    let calls = compute_call_summaries(m);
    check_call_summaries(m, &calls)?;

    let sccs = call_graph_sccs(m);
    let waves = call_graph_waves(m, &sccs);

    // Execute waves bottom-up; re-run exact inlining planner per wave so callers
    // price post-optimization callee sizes, and optimize every SCC in parallel!
    for wave in &waves {
        let wave_has_calls = wave.iter().any(|&si| {
            sccs[si].iter().any(|&fi| {
                m.functions[fi]
                    .blocks
                    .iter()
                    .any(|b| b.insts.iter().any(|i| i.op == crate::types::Opcode::Call))
            })
        });
        let inline_plan = if !is_disabled(disabled, STAGE_INLINE) && wave_has_calls {
            let plan = plan_inlining(m, &sccs, budget.inline_search_evals);
            rep.inline_search_evals += plan.evals;
            rep.inline_budget_hits += plan.budget_hits;
            if plan.exact {
                rep.inline_plans_exact += 1;
            }
            plan.decisions
        } else {
            std::collections::BTreeMap::new()
        };

        // Snapshot immutable callees from completed lower waves.
        let mut callee_snapshots: DetHashMap<String, Function> = det_map();
        for f in &m.functions {
            callee_snapshots.insert(f.name.clone(), f.clone());
        }

        // Gather owned functions for every SCC in this wave.
        let wave_inputs: Vec<(Vec<usize>, Vec<Function>)> = wave
            .iter()
            .map(|&si| {
                let fis = sccs[si].clone();
                let fns = fis.iter().map(|&fi| m.functions[fi].clone()).collect();
                (fis, fns)
            })
            .collect();

        // Parallel per-SCC execution via Rayon!
        type SccWaveOut = Vec<(usize, Function, Report)>;
        let wave_outputs: Vec<Result<SccWaveOut, MirError>> = wave_inputs
            .into_par_iter()
            .map(|(fis, fns)| {
                let mut out = Vec::with_capacity(fis.len());
                for (fi, mut func) in fis.into_iter().zip(fns) {
                    let mut local_rep = Report::default();
                    optimize_function(
                        &mut func,
                        m,
                        &pure,
                        &sums,
                        &classes,
                        &calls,
                        disabled,
                        budget,
                        &mut local_rep,
                    )?;
                    if !is_disabled(disabled, STAGE_INLINE) {
                        let pre_inline = func.clone();
                        let pre_h = pre_inline.hash();
                        let inlined =
                            inline_into(&mut func, &callee_snapshots, &inline_plan, &mut local_rep);
                        if inlined > 0 {
                            let post_h = func.hash();
                            let valid_ir = verify_ssa(&func).is_ok()
                                && verify_types(&func).is_ok()
                                && verify_regions(&func, &sums).is_ok();
                            let mut claims: Vec<RuleClaim> = Vec::new();
                            if valid_ir && post_h != pre_h {
                                if let Some(c) = prove_inlining(
                                    &pre_inline,
                                    &func,
                                    &callee_snapshots,
                                    Some(&calls),
                                    budget.vg_node_budget,
                                ) {
                                    claims.push(c);
                                } else if let Some(cs) = symbolic_prove(&pre_inline, &func) {
                                    claims.extend(cs);
                                }
                            }
                            if !claims.is_empty() {
                                let mut v =
                                    PassValidation::new(STAGE_INLINE, &func.name, pre_h, post_h);
                                for claim in claims {
                                    v.add_claim(claim.relation.clone(), Some(claim.payload()));
                                }
                                local_rep.validation.push(v);
                                optimize_function(
                                    &mut func,
                                    m,
                                    &pure,
                                    &sums,
                                    &classes,
                                    &calls,
                                    disabled,
                                    budget,
                                    &mut local_rep,
                                )?;
                            } else if post_h != pre_h {
                                // Soundness: rollback unproved inlining!
                                func = pre_inline;
                                local_rep.changes_refused += 1;
                            }
                        }
                    }
                    out.push((fi, func, local_rep));
                }
                Ok(out)
            })
            .collect();

        // Deterministic merge by function index!
        let mut flat: Vec<(usize, Function, Report)> = Vec::new();
        for res in wave_outputs {
            flat.extend(res?);
        }
        flat.sort_by_key(|(fi, _, _)| *fi);
        for (fi, func, local_rep) in flat {
            m.functions[fi] = func;
            rep.merge(local_rep);
        }
    }

    remove_unused_functions(m, rep);

    // Parallel BDD-verified superoptimization (opt >= 3) with rollback if unproved.
    if stage_runs(opt, STAGE_SUPEROPT) && !is_disabled(disabled, STAGE_SUPEROPT) {
        let results: Vec<Result<(usize, Function, Report), MirError>> = m
            .functions
            .par_iter()
            .enumerate()
            .map(|(fi, orig)| {
                let mut func = orig.clone();
                let mut local_rep = Report::default();
                let before_hash = func.hash();
                let allow_andn = match m.target {
                    crate::Target::AArch64 => true,
                    crate::Target::X86_64 => m.cpu.contains(crate::Features::BMI1),
                    crate::Target::RiscV64 => m.cpu.contains(crate::Features::ZBB),
                    crate::Target::Wasm32 | crate::Target::Wasm64 | crate::Target::Bpf => false,
                };
                let allow_bitcnt = match m.target {
                    crate::Target::X86_64 => {
                        m.cpu.contains(crate::Features::POPCNT)
                            && m.cpu.contains(crate::Features::LZCNT)
                            && m.cpu.contains(crate::Features::BMI1)
                    }
                    crate::Target::AArch64 => m.cpu.contains(crate::Features::CSSC),
                    crate::Target::RiscV64 => m.cpu.contains(crate::Features::ZBB),
                    crate::Target::Wasm32 | crate::Target::Wasm64 => true,
                    crate::Target::Bpf => false,
                };
                if superoptimize_blocks_for_cpu(
                    &mut func,
                    budget.superopt_candidates,
                    allow_andn,
                    allow_bitcnt,
                    &mut local_rep,
                ) {
                    let after_hash = func.hash();
                    if after_hash != before_hash {
                        let mut claims: Vec<RuleClaim> = std::mem::take(&mut local_rep.rule_claims);
                        if claims.is_empty() {
                            if let Some(vg) =
                                prove_value_graph(orig, &func, Some(&calls), budget.vg_node_budget)
                            {
                                claims.push(vg);
                            } else if let Some(cs) = symbolic_prove(orig, &func) {
                                claims.extend(cs);
                            }
                        }
                        if !claims.is_empty() && verify_ssa(&func).is_ok() {
                            let mut v = PassValidation::new(
                                STAGE_SUPEROPT,
                                &func.name,
                                before_hash,
                                after_hash,
                            );
                            for rc in claims {
                                v.add_claim(rc.relation.clone(), Some(rc.payload()));
                            }
                            local_rep.validation.push(v);
                            // Lightweight post-superopt DCE cleanup (verified via VG/symbolic, rolled back if unproved).
                            let mut refused = det_set();
                            let _ = record_opt_stage(
                                STAGE_DCE,
                                &mut func,
                                &calls,
                                budget,
                                &mut refused,
                                &mut local_rep,
                                |f, r| eliminate_dead_code(f, &pure, r),
                            );
                        } else {
                            // Rollback unproved superopt rewrite!
                            func = orig.clone();
                            local_rep.changes_refused += 1;
                        }
                    }
                }
                Ok((fi, func, local_rep))
            })
            .collect();

        for res in results {
            let (fi, func, local_rep) = res?;
            m.functions[fi] = func;
            rep.merge(local_rep);
        }
    }

    Ok(())
}

fn const_result_claim(before: &Function, after: &Function) -> Option<RuleClaim> {
    before.facts.constant?;
    if !before.params.is_empty()
        || before.facts.open_row
        || before
            .facts
            .effects
            .iter()
            .any(|e| !e.eq_ignore_ascii_case("alloc"))
    {
        return None;
    }
    let bt = format_function(before);
    let at = format_function(after);
    let mut payload = Vec::with_capacity(bt.len() + at.len() + 1);
    payload.extend_from_slice(bt.as_bytes());
    payload.push(0);
    payload.extend_from_slice(at.as_bytes());
    Some(RuleClaim::new(REL_CONST_RESULT, payload))
}

/// Reports whether proved `PassValidation` records for `func_name` in `rep`
/// form a chain of verified rewrites linking `from` to `to`.
fn report_chained(rep: &Report, func_name: &str, from: Hash, to: Hash) -> bool {
    let mut next: DetHashMap<Hash, Vec<Hash>> = det_map();
    for v in &rep.validation {
        if v.function == func_name
            && v.unverified.is_empty()
            && !v.claims.is_empty()
            && v.before != v.after
        {
            next.entry(v.before).or_default().push(v.after);
        }
    }
    let mut reached: DetHashSet<Hash> = det_set();
    reached.insert(from);
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(from);
    while let Some(h) = queue.pop_front() {
        if h == to {
            return true;
        }
        if let Some(outs) = next.get(&h) {
            for &a in outs {
                if reached.insert(a) {
                    queue.push_back(a);
                }
            }
        }
    }
    false
}

/// Runs one optimization stage on `func`, proves semantic equivalence via
/// pass-local `rep.rule_claims`, `vector_proof`, `prove_value_graph`, or
/// `symbolic_prove`, and **rolls back `*func = pre_fn`** (incrementing
/// `rep.changes_refused`) whenever proof fails!
fn record_opt_stage<F>(
    stage: &'static str,
    func: &mut Function,
    calls: &CallSummaries,
    budget: ResourceBudget,
    refused: &mut DetHashSet<(&'static str, Hash)>,
    rep: &mut Report,
    pass: F,
) -> (bool, bool)
where
    F: FnOnce(&mut Function, &mut Report) -> bool,
{
    let pre_h = func.hash();
    if refused.contains(&(stage, pre_h)) {
        return (false, true);
    }
    let pre_fn = func.clone();
    rep.rule_claims.clear();
    let changed = pass(func, rep);
    let mut claims: Vec<RuleClaim> = std::mem::take(&mut rep.rule_claims);
    if !changed {
        if func.hash() != pre_h {
            *func = pre_fn;
        }
        return (false, true);
    }
    let post_h = func.hash();
    if post_h == pre_h {
        return (true, true);
    }
    if claims.is_empty() {
        if stage == STAGE_VECTOR
            && let Some(vp) = vector_proof(&pre_fn, func, Some(calls), budget.vg_node_budget)
        {
            claims.push(vp);
        } else if let Some(vg) =
            prove_value_graph(&pre_fn, func, Some(calls), budget.vg_node_budget)
        {
            claims.push(vg);
        } else if let Some(sym) = symbolic_prove(&pre_fn, func) {
            claims.extend(sym);
        }
    }
    if !claims.is_empty() {
        let mut v = PassValidation::new(stage, &func.name, pre_h, post_h);
        for rc in claims {
            v.add_claim(rc.relation.clone(), Some(rc.payload()));
        }
        rep.validation.push(v);
        (true, true)
    } else {
        // Soundness: refuse and roll back any unproved optimization!
        *func = pre_fn;
        refused.insert((stage, pre_h));
        rep.changes_refused += 1;
        (false, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn optimize_function(
    func: &mut Function,
    m: &Module,
    pure: &DetHashSet<String>,
    sums: &DetHashMap<String, ModRef>,
    classes: &DetHashMap<String, CallClass>,
    calls: &CallSummaries,
    disabled: &[String],
    budget: ResourceBudget,
    rep: &mut Report,
) -> Result<(), MirError> {
    let before_fn = func.clone();
    let before_hash = func.hash();
    let mut refused: DetHashSet<(&'static str, Hash)> = det_set();

    if !is_disabled(disabled, STAGE_SCCP) && func.facts.constant.is_some() {
        let _ = record_opt_stage(STAGE_SCCP, func, calls, budget, &mut refused, rep, |f, r| {
            let pre = f.clone();
            if !specialize_constant_result(f, r) {
                return false;
            }
            if let Some(c) = const_result_claim(&pre, f) {
                r.rule_claims.push(c);
            }
            true
        });
    }

    let mut seen: DetHashSet<Hash> = det_set();
    seen.insert(before_hash);
    let mut converged = false;
    let lanes = vector_lanes(m.target, m.cpu);

    for _ in 0..budget.pipeline_rounds {
        rep.pipeline_rounds += 1;
        let mut changed = false;

        if !is_disabled(disabled, STAGE_CFG) {
            for _ in 0..budget.cfg_rounds {
                let mut step = false;
                let (c1, _) = record_opt_stage(
                    STAGE_CFG,
                    func,
                    calls,
                    budget,
                    &mut refused,
                    rep,
                    simplify_cfg,
                );
                step |= c1;
                let (c2, _) = record_opt_stage(
                    STAGE_CFG,
                    func,
                    calls,
                    budget,
                    &mut refused,
                    rep,
                    if_convert,
                );
                step |= c2;
                let (c3, _) = record_opt_stage(
                    STAGE_CFG,
                    func,
                    calls,
                    budget,
                    &mut refused,
                    rep,
                    eliminate_tail_recursion,
                );
                step |= c3;
                let (c4, _) = record_opt_stage(
                    STAGE_CFG,
                    func,
                    calls,
                    budget,
                    &mut refused,
                    rep,
                    cfg_egraph,
                );
                step |= c4;
                changed |= step;
                if !step {
                    break;
                }
            }
        }

        if !is_disabled(disabled, STAGE_VECTOR) && lanes > 0 {
            let (c, _) =
                record_opt_stage(STAGE_VECTOR, func, calls, budget, &mut refused, rep, |f, r| {
                    vectorize_loops(f, m.target, lanes, r)
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_SCCP) {
            let (c, _) =
                record_opt_stage(STAGE_SCCP, func, calls, budget, &mut refused, rep, sccp);
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_RANGES) {
            let (c, _) =
                record_opt_stage(STAGE_RANGES, func, calls, budget, &mut refused, rep, |f, r| {
                    optimize_ranges(f, budget.range_narrowing_cap, r)
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_MEMORY) {
            let (c, _) =
                record_opt_stage(STAGE_MEMORY, func, calls, budget, &mut refused, rep, |f, r| {
                    let f1 = optimize_memory(f, sums, budget.mem_walk_steps, r);
                    let f2 = scalar_replace_aggregates(f, sums, r);
                    f1 || f2
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_AEGRAPH) {
            let (c, _) =
                record_opt_stage(STAGE_AEGRAPH, func, calls, budget, &mut refused, rep, |f, r| {
                    optimize_aegraph(f, m, budget.egraph_nodes, r)
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_CALLS) {
            let (c, _) =
                record_opt_stage(STAGE_CALLS, func, calls, budget, &mut refused, rep, |f, r| {
                    eliminate_redundant_calls(f, classes, r)
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_INDVARS) {
            let (c, _) =
                record_opt_stage(STAGE_INDVARS, func, calls, budget, &mut refused, rep, |f, r| {
                    simplify_induction_variables(f, pure, r)
                });
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_UNROLL) {
            let (c, _) = record_opt_stage(
                STAGE_UNROLL,
                func,
                calls,
                budget,
                &mut refused,
                rep,
                unroll_loops,
            );
            changed |= c;
        }
        if !is_disabled(disabled, STAGE_DCE) {
            let (c, _) =
                record_opt_stage(STAGE_DCE, func, calls, budget, &mut refused, rep, |f, r| {
                    eliminate_dead_code(f, pure, r)
                });
            changed |= c;
        }

        verify_flow(func)?;
        verify_ssa(func)?;
        verify_regions(func, sums)?;
        verify_types(func)?;

        if !changed {
            converged = true;
            break;
        }
        let h = func.hash();
        if !seen.insert(h) {
            rep.pipeline_cycles += 1;
            converged = true;
            break;
        }
    }

    if !converged {
        rep.pipeline_budget_hits += 1;
    }
    if !func.facts.flow_secret.is_empty() {
        rep.flow_functions_verified += 1;
    }

    let after_hash = func.hash();
    if after_hash != before_hash && !report_chained(rep, &func.name, before_hash, after_hash) {
        let mut pclaims: Vec<RuleClaim> = Vec::new();
        if let Some(vg_claim) =
            prove_value_graph(&before_fn, func, Some(calls), budget.vg_node_budget)
        {
            pclaims.push(vg_claim);
        } else if let Some(cs) = symbolic_prove(&before_fn, func) {
            pclaims.extend(cs);
        }
        if !pclaims.is_empty() {
            let mut v = PassValidation::new(STAGE_PIPELINE, &func.name, before_hash, after_hash);
            for c in pclaims {
                v.add_claim(c.relation.clone(), Some(c.payload()));
            }
            rep.validation.push(v);
        } else {
            // Never silently hide an unchained, unproved pipeline transform: roll back!
            *func = before_fn;
            rep.changes_refused += 1;
        }
    }

    Ok(())
}

/// Lowers an SSA MIR module out of SSA into LIR form ready for scheduling and
/// register allocation, parallelized across functions via Rayon.
pub fn lower_from_ssa(m: &mut Module, rep: &mut Report) -> Result<(), MirError> {
    // 0. Form test branches (`And` + `Cond::NE 0` -> `Cond::Tst`) with validation/rollback.
    {
        let calls = compute_call_summaries(m);
        let pre_fns: Vec<(Function, Hash)> =
            m.functions.iter().map(|f| (f.clone(), f.hash())).collect();
        form_test_branches(m);
        for (i, func) in m.functions.iter_mut().enumerate() {
            let (pre_fn, pre_h) = &pre_fns[i];
            let post_h = func.hash();
            if post_h == *pre_h {
                continue;
            }
            let mut claims: Vec<RuleClaim> = Vec::new();
            if let Some(c) = prove_value_graph(pre_fn, func, Some(&calls), 1 << 16) {
                claims.push(c);
            } else if let Some(cs) = symbolic_prove(pre_fn, func) {
                claims.extend(cs);
            }
            if !claims.is_empty() {
                let mut v = PassValidation::new(STAGE_TEST_BRANCH, &func.name, *pre_h, post_h);
                for c in claims {
                    v.add_claim(c.relation.clone(), Some(c.payload()));
                }
                rep.validation.push(v);
            } else {
                *func = pre_fn.clone();
                rep.changes_refused += 1;
            }
        }
    }

    let per_fn: Vec<Result<Report, MirError>> = m
        .functions
        .par_iter_mut()
        .map(|func| {
            let mut local = Report::default();
            // 1. Expand regions
            let pre_regions = func.clone();
            let h0 = pre_regions.hash();
            expand_regions(func);
            let h1 = func.hash();
            if h1 != h0 {
                let mut v = PassValidation::new(STAGE_REGIONS, &func.name, h0, h1);
                if let Some(claim) = prove_value_graph(&pre_regions, func, None, 1 << 16) {
                    v.add_claim(claim.relation.clone(), Some(claim.payload()));
                } else if let Some(cs) = symbolic_prove(&pre_regions, func) {
                    for c in cs {
                        v.add_claim(c.relation.clone(), Some(c.payload()));
                    }
                } else {
                    v.unverified = "regions: value-graph did not close".to_owned();
                }
                local.validation.push(v);
            }
            // 2. SSA destruction
            let pre_lower = func.clone();
            let h2 = pre_lower.hash();
            remove_unreachable_blocks(func);
            simplify_phis(func);
            sink_phi_updates(func);
            destroy_ssa(func)?;
            func.facts.effects.clear();
            func.facts.open_row = false;
            func.facts.evidence_slots.clear();
            tie_shift_adds(func);
            let h3 = func.hash();
            if h3 != h2 {
                let mut v = PassValidation::new(STAGE_LOWER, &func.name, h2, h3);
                if let Some(claim) = prove_value_graph(&pre_lower, func, None, 1 << 16) {
                    v.add_claim(claim.relation.clone(), Some(claim.payload()));
                } else if let Some(cs) = symbolic_prove(&pre_lower, func) {
                    for c in cs {
                        v.add_claim(c.relation.clone(), Some(c.payload()));
                    }
                } else {
                    v.unverified = "lower: value-graph did not close".to_owned();
                }
                local.validation.push(v);
            }
            // 3. Pettis-Hansen block layout with block-order certificate
            let pre_layout = func.clone();
            let h4 = pre_layout.hash();
            layout_blocks(func, &mut local);
            let h5 = func.hash();
            if h5 != h4 {
                let mut v = PassValidation::new(STAGE_LAYOUT, &func.name, h4, h5);
                if let Some(claim) = block_order_proof(&pre_layout, func) {
                    v.add_claim(claim.relation.clone(), Some(claim.payload()));
                } else {
                    v.unverified = "layout: block-order proof failed".to_owned();
                }
                local.validation.push(v);
            }
            Ok(local)
        })
        .collect();

    for res in per_fn {
        rep.merge(res?);
    }
    Ok(())
}

/// Complete MIR-to-validated-LIR compilation pipeline:
/// `lower` -> `lower_from_ssa` -> `schedule_module` -> `allocate` (IRC/PBQP) +
/// Rideau-Leroy `check_allocation` -> `verify_size_budgets` -> `validate_module`.
pub fn compile_to_lir(
    md: ModuleData,
    core_hash: Hash,
    opts: &Options,
) -> Result<(Module, Report), MirError> {
    let (mut m, mut rep) = lower(md, core_hash, opts)?;
    lower_from_ssa(&mut m, &mut rep)?;

    if stage_runs(opts.opt, STAGE_SCHEDULE) && !is_disabled(&opts.disable_stages, STAGE_SCHEDULE) {
        let calls = compute_call_summaries(&m);
        let pre_sched: Vec<(Function, Hash)> =
            m.functions.iter().map(|f| (f.clone(), f.hash())).collect();
        schedule_module(&mut m);
        for (i, func) in m.functions.iter_mut().enumerate() {
            let (pre_fn, pre_h) = &pre_sched[i];
            let post_h = func.hash();
            if post_h == *pre_h {
                continue;
            }
            let mut claims: Vec<RuleClaim> = Vec::new();
            if let Some(c) = prove_value_graph(pre_fn, func, Some(&calls), opts.budget.vg_node_budget) {
                claims.push(c);
            } else if let Some(cs) = symbolic_prove(pre_fn, func) {
                claims.extend(cs);
            }
            if !claims.is_empty() {
                let mut v = PassValidation::new(STAGE_SCHEDULE, &func.name, *pre_h, post_h);
                for c in claims {
                    v.add_claim(c.relation.clone(), Some(c.payload()));
                }
                rep.validation.push(v);
            } else {
                *func = pre_fn.clone();
                rep.changes_refused += 1;
            }
        }
    }

    // Snapshot pre-allocation functions for Rideau-Leroy verification & `equations` claims!
    let pre_alloc: Vec<(Function, Hash)> = m
        .functions
        .par_iter()
        .map(|f| (f.clone(), f.hash()))
        .collect();

    let alloc_rep = allocate(&mut m, opts.opt)?;
    rep.merge(alloc_rep);

    // Parallel Rideau-Leroy verification & `equations` claim generation!
    let rf = reg_file_of(&m);
    let rf_key = reg_file_key(&m);
    let regalloc_checks: Vec<Result<Option<PassValidation>, MirError>> = m
        .functions
        .par_iter()
        .enumerate()
        .map(|(i, after)| {
            let (before, bh) = &pre_alloc[i];
            validate_allocated_locations(after, rf)?;
            check_allocation(before, after, rf, after.regalloc_deleted.as_deref())?;
            let ah = after.hash();
            if ah != *bh {
                let bt = format_function(before);
                let at = format_function(after);
                let witness = after
                    .regalloc_deleted
                    .as_deref()
                    .map(encode_witness)
                    .unwrap_or_default();
                let mut payload =
                    Vec::with_capacity(rf_key.len() + bt.len() + at.len() + witness.len() + 3);
                payload.extend_from_slice(rf_key.as_bytes());
                payload.push(0);
                payload.extend_from_slice(bt.as_bytes());
                payload.push(0);
                payload.extend_from_slice(at.as_bytes());
                payload.push(0);
                payload.extend_from_slice(witness.as_bytes());
                let mut v = PassValidation::new(STAGE_REGALLOC, &after.name, *bh, ah);
                v.add_claim(REL_EQUATIONS, Some(payload));
                return Ok(Some(v));
            }
            Ok(None)
        })
        .collect();

    for res in regalloc_checks {
        if let Some(v) = res? {
            rep.validation.push(v);
        }
    }

    verify_size_budgets(&m)?;
    record_checks(STAGE_SIZE, &m, &mut rep);

    let val = validate_module(&m)?;
    rep.validation.extend(val.records);
    rep.validation_hash = val.hash.to_hex();
    rep.instructions_out = count_instructions(&m);

    let sigs = m.signatures();
    for f in &m.functions {
        rep.stack_bytes = rep.stack_bytes.max(frame_for(f, &sigs));
        for b in &f.blocks {
            if b.cold {
                rep.cold_blocks += 1;
            }
            for inst in &b.insts {
                if inst.op == crate::types::Opcode::Sys {
                    rep.syscalls += 1;
                }
            }
        }
    }

    Ok((m, rep))
}
