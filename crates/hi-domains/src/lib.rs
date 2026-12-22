//! `hi-domains` — Complete 529-Pass Registry & 40-Domain Analysis, Transform,
//! Verification, and Artifact Emission Engine for HILANG.
//!
//! # Architecture
//! - **529-Pass Inventory** ([`spec`]): Appendix A parser & embedded canonical
//!   inventory (`20` frontend + `14` core + `452` domain + `41` backend + `2` none).
//! - **Dependency-Ordered Registry & Parallel Pipeline** ([`registry`]):
//!   topological scheduler, per-level optimization plans (`plan_for(opt)`),
//!   independent pass certificate verification, all 44 `--emit` domain artifacts
//!   ([`DOMAIN_EMITS`]), and Rayon-parallel execution of independent read-only
//!   domain passes with deterministic registry-order merging.
//! - **Shared Domain Infrastructure**:
//!   - [`view`]: `DomainView`, bounded checked-arithmetic CORE evaluator,
//!     `HandlingEvaluator`, `FromDomainValue`, `ValueReader`
//!   - [`dfg`]: hash-consed typed data-flow graph over pure total functions
//!   - [`sat`]: DPLL SAT solver with unit propagation
//!   - [`laws`]: algebraic class-law theorem checker
//!   - [`rewrite`]: copy-on-write CORE term/module rewriter
//!   - [`splice`]: span-relocating code generator & splicer
//!   - [`native`]: bridge to `hi-mir` / `hi-encode` for machine-level checks
//!   - [`external`]: optional external validator runner (`spirv-val`, `p4test`, `proverif`)
//! - **40 Domain Families** ([`domains`]): all 452 domain passes (`242` check,
//!   `90` report, `79` transform, `41` artifact) and 44 `--emit` artifacts.

pub mod dfg;
pub mod domain;
pub mod domains;
pub mod external;
pub mod laws;
pub mod native;
pub mod registry;
pub mod rewrite;
pub mod sat;
pub mod spec;
pub mod splice;
pub mod view;

#[cfg(test)]
mod tests;

pub use dfg::{DFG_CODE, Dfg, DfgKind, DfgNode, is_dfg_builtin};
pub use domain::{
    DomainClass, DomainEmitterFn, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassFn,
    DomainPassSpec, DomainTable, cbor_map, encode_cbor, json_to_cbor, require_single,
    table_short_key,
};
pub use external::{ExternalResult, ExternalStatus, run_external};
pub use laws::{Law, LawInstance, check_laws, instances, match_law_goal};
pub use registry::{
    DECLINE_REASON, DOMAIN_EMITS, ERASURE_PASS, INPLACE_PASS, LAST_FRONTEND, Mechanism,
    PassContext, PassEntry, PassError, PassOutcome, PassRegistry, PassResult, PassStatus,
    PipelineResult, Plan, Relation, Step, backend_pass_names, backend_stages, certify_addresses,
    certify_pass, check_addresses, check_pass, check_relation, classification_md, core_alias,
    decline_reason, domain_class_of, domain_emits, domain_transforms, emit_domain, execute_pass,
    implementation_for, is_domain_emit, mechanism_of, midend_implementation, plan_for,
    proof_record, registry, run_midend_pipeline, tables_for_keys,
};
pub use sat::SatFormula;
pub use spec::{
    FRONTEND_COUNT, MIDEND_COUNT, PassSpec, SpecError, TOTAL_PASS_COUNT, all_names, canonical_json,
    counts, explain, extract_specs, frontend_names, midend_names, pass_specs, spec_by_name,
};
pub use view::{
    CtorInfo, DomainView, EVAL_FUEL, Evaluator, Event, FromDomainValue, Guard, Perform, Trace,
    TypedCall, TypedGlobal, Value, ValueKind, ValueReader, applied_call, base_name, decode_list,
    diagnostic, exclusive, int_list, match_pattern, operation_parts, type_head, walk_term,
};
