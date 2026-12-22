//! `hi-mir` — State-of-the-art, Rayon-parallelized SSA/LIR Backend Middle-End,
//! Register Allocator (IRC & PBQP with Rideau-Leroy verification), Translation
//! Validator, and High-Speed MIR/LIR Interpreter for HILANG.

pub mod aegraph;
pub mod build;
pub mod cabi;
pub mod cfg;
pub mod cpu;
pub mod dce;
pub mod effects;
pub mod evacuate;
pub mod inline;
pub mod interp;
pub mod io_runtime;
pub mod loops;
pub mod memssa;
pub mod ops;
pub mod pipeline;
pub mod postopt;
pub mod ranges;
pub mod reference;
pub mod regalloc;
pub mod regfile;
pub mod sccp;
pub mod spine;
pub mod ssa;
pub mod stripmine;
pub mod superopt;
pub mod tensor;
pub mod text;
pub mod types;
pub mod validate;

// Core IR & Backend API types exposed directly at crate root for `hi-encode`, `hi-codegen`, and `hi-compiler`.
pub use aegraph::{EGraph, clear_egraph_proof_cache, optimize_aegraph, prove_bv_rewrite};
pub use build::{apply_profile, build, build_with_mode, instrument_profile, plan_c_conv};
pub use cabi::{
    build_c_export_wrapper, build_closure_indirect_caller, plan_c_call, plan_module_c_ffi,
};
pub use cfg::{
    CfgInfo, NaturalLoop, cfg_egraph, eliminate_tail_recursion, if_convert, layout_blocks,
    remove_unreachable_blocks, simplify_cfg,
};
pub use cpu::{
    CET_FEATURES, arch_features, cpuinfo_features, fixed_features, has_cpu, native_features,
    parse_cpu, parse_target, x86_isa_level,
};
pub use dce::{eliminate_dead_code, remove_unused_functions};
pub use effects::{
    CallClass, CallSummaries, CallSummary, check_call_summaries, classify_calls,
    compute_call_summaries, eliminate_redundant_calls, record_call_summaries, removable_calls,
};
pub use evacuate::{EvacKind, EvacShape, build_evac_runtime, is_region_evacuation};
pub use inline::{
    InlinePlan, call_graph_sccs, call_graph_waves, inline_into, plan_inlining,
};
pub use interp::{Interpretation, interpret, interpret_lir, interpret_with_hook};
pub use io_runtime::{EntryFormula, EntryShape, check_entry_shape, entry_of};
pub use loops::{
    LaneStep, decode_strided_vector_program, decode_vector_program, simplify_induction_variables,
    unroll_loops, vector_lanes, vectorize_loops,
};
pub use memssa::{ModRef, compute_mod_ref, optimize_memory, scalar_replace_aggregates};
pub use ops::{
    check_inst, check_term, eval_float_canonical, eval_op, for_each_term_use,
    for_each_term_use_mut, for_each_use, for_each_use_mut, has_side_effect, inst_count,
    is_checked_op, is_commutative, is_float_op, is_pure_op, is_set_op, is_speculatable, max_vreg,
    op_cost, safe_divisor, signed_magic, target_has_mul_hi, uses_op, vector_stores, wrapping,
};
pub use pipeline::{
    compile_to_lir, lower, lower_from_ssa, optimize, optimize_with_disabled,
};
pub use postopt::{
    ReclaimCounts, expand_bit_counts, expand_mul_high, expand_overflow_checks, expand_regions,
    expose_module_tail_calls, form_and_not, form_test_branches, grade_report, place_module_frames,
    schedule_module, verify_constant_time, verify_flow, verify_module_regions, verify_no_alloc,
    verify_reclaim, verify_regions, verify_size_budgets,
};
pub use ranges::{Interval, compute_ranges, optimize_ranges};
pub use reference::{
    check_reference_lowering_payload, decode_build_payload, encode_build_payload,
    prove_against_reference, reference_module,
};
pub use regalloc::{
    allocate, check_allocation, decode_witness, encode_witness, validate_allocated_locations,
};
pub use regfile::{
    RegFile, clobber_mask, frame_for, reg_file_by_key, reg_file_key, reg_file_of,
};
pub use sccp::{sccp, specialize_constant_result};
pub use spine::{query_optimize_function, register_queries};
pub use ssa::{
    ValType, destroy_ssa, infer_types, simplify_phis, sink_phi_updates, tie_shift_adds,
    verify_calls, verify_module_ssa, verify_ssa, verify_types,
};
pub use stripmine::{
    expand_calls, expand_vectors, prove_inlining, strip_mine, symbolic_prove, vector_proof,
    witness_prove,
};
pub use superopt::superoptimize_blocks;
pub use tensor::TensorGraph;
pub use text::{format_block, format_function, format_header, format_module, parse_function};
pub use types::{
    ALWAYS_STAGES, ARENA_TRAP_EXIT_CODE, ARGUMENT_EXIT_CODE, ATOMIC_ADD, ATOMIC_CAS, ATOMIC_GET,
    ATOMIC_SET, BPFMap, BPFProgram, Block, BssSym, BuildInputs, CConv, CHANNEL_EMPTY_EXIT_CODE,
    CHANNEL_FULL_EXIT_CODE, CfiRule, Class, Cond, ConvergenceStatus, DIV_ZERO_EXIT_CODE,
    DataReprCounts, DataSym, DebugInfo, DebugInfoExt, DebugParam, EgLaw, FENCE_IO, Facts,
    Features, FuncCfi, FuncDebug, FuncMap, FuncMapExt, FuncSource, Function, GENERATION_EXIT_CODE,
    InlineDebug, InlineScope, Inst, Interrupt, LineEntry, LocRange, MAX_OPT, MachineGap, MirError,
    Module, OPTIMIZE_STAGES, OVERFLOW_EXIT_CODE, Object, Opcode, Options, ParamDebug,
    PassValidation, PhiArg, Profiling, RECLAIM_STAGES, REL_BDD, REL_BLOCK_ORDER, REL_BPF_STACK,
    REL_CALL_SUMMARY, REL_CHECKED, REL_CONST_RESULT, REL_EQUATIONS, REL_FOLD,
    REL_MACHINE_VALUE_GRAPH, REL_MAGIC_DIVISION, REL_OVERFLOW, REL_RANGES, REL_REFERENCE, REL_RING,
    REL_TENSOR_EQUAL, REL_VALUE_GRAPH, REL_WITNESS, Reloc, RelocKind, Report, ResourceBudget,
    RodataPool, RuleClaim, STACK_OVERFLOW_EXIT_CODE, STAGE_AEGRAPH, STAGE_AND_NOT, STAGE_BPF_STACK,
    STAGE_BUILD, STAGE_CALLS, STAGE_CALL_SUMMARY, STAGE_CFG, STAGE_CF_PROTECT, STAGE_CT, STAGE_DCE,
    STAGE_ENCODE, STAGE_FLOW, STAGE_INDVARS, STAGE_INLINE, STAGE_LAYOUT, STAGE_LIR, STAGE_LOWER,
    STAGE_MEMORY, STAGE_NO_ALLOC, STAGE_OVERFLOW, STAGE_PIPELINE, STAGE_RANGES,
    STAGE_RECLAIM_ALIGN, STAGE_RECLAIM_DROP, STAGE_RECLAIM_IMPLICIT, STAGE_RECLAIM_REGION,
    STAGE_REGALLOC, STAGE_REGIONS, STAGE_SCCP, STAGE_SCHEDULE, STAGE_SIZE, STAGE_SSA,
    STAGE_SUPEROPT, STAGE_TAIL_CALLS, STAGE_TEST_BRANCH, STAGE_TYPES, STAGE_UNROLL, STAGE_VECTOR,
    Signature, TRAP_EXIT_CODE, Target, Term, TermKind, UNCAUGHT_STRING_EXIT_CODE, Value,
    is_trap_exit_code, pair_label, stage_runs, stages_at,
};
pub use validate::{
    ValidationReport, block_order_proof, claim_checkers, clear_vg_proof_cache, prove_value_graph,
    validate_module, value_graph,
};
