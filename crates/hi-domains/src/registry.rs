//! 529-Pass Registry, Topological Dependency Planner, Independent Pass
//! Certificate Verifier, and Rayon-Parallel Mid-End Pipeline Execution.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use hi_base::{DetHashMap, IrKind, Module, det_map};
use hi_hash::{CborEncoder, CborValue, Hash};
use hi_kernel::ast::{Certificate, CoreDiagnostic, KernelError, ModuleData};
use rayon::prelude::*;
use thiserror::Error;

use crate::domain::{
    DomainClass, DomainError, DomainTable, cbor_map, encode_cbor, table_short_key,
};
use crate::domains::all_domain_tables;
use crate::spec::{PassSpec, all_names, frontend_names, pass_specs};
use crate::view::DomainView;

/// The 44 `--emit` domain artifacts in sorted canonical order.
pub const DOMAIN_EMITS: &[&str] = &[
    "analog",
    "cgra",
    "dap-ghosts",
    "ebpf",
    "edge-placement",
    "energy-placement",
    "failover-plan",
    "fhe",
    "isabelle",
    "ivc",
    "k-semantics",
    "litmus",
    "llm-grammar",
    "magic",
    "mealy",
    "mpc",
    "neuro",
    "p4",
    "parse-trace",
    "pcc",
    "pim",
    "plonk",
    "proof-atoms",
    "proof-state",
    "protocol",
    "provenance",
    "proverif",
    "qasm",
    "qnn-milp",
    "qnode",
    "qualification",
    "r1cs",
    "rt-evidence",
    "rt-schedule",
    "snn-ir",
    "spirv",
    "surface",
    "symexec",
    "unikernel",
    "validation-suite",
    "verilog",
    "wasm",
    "wasmfx",
    "wit",
];

pub const ERASURE_PASS: &str = "check-erasure";
pub const INPLACE_PASS: &str = "inplace-update";
pub const LAST_FRONTEND: &str = "seal";

const CERT_SOLVER: &str = "hilang-pass-relation";
const CERT_CHECKER: &str = "hilang-pass-checker-v2";

/// Default decline reason for passes with no implementation on HILANG CORE.
pub const DECLINE_REASON: &str = "no implementation on HILANG CORE";

/// What implements a registered pass on HILANG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mechanism {
    Frontend,
    Core,
    Domain,
    Backend,
    None,
}

impl Mechanism {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::Core => "core",
            Self::Domain => "domain",
            Self::Backend => "backend",
            Self::None => "none",
        }
    }
}

impl std::fmt::Display for Mechanism {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a pass did to a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PassStatus {
    Transformed,
    Checked,
    Domain,
    Declined,
    Unverified,
}

impl PassStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transformed => "transformed",
            Self::Checked => "checked",
            Self::Domain => "domain",
            Self::Declined => "declined",
            Self::Unverified => "unverified",
        }
    }
}

impl std::fmt::Display for PassStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Independently checked relation between a pass's input and output modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Relation {
    Identity,
    KernelReadmitted,
    ProofErased,
    BackendValidated,
}

impl Relation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::KernelReadmitted => "kernel-readmitted",
            Self::ProofErased => "proof-erased",
            Self::BackendValidated => "backend",
        }
    }
}

impl std::fmt::Display for Relation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by pass execution, verification, or registry construction.
#[derive(Debug, Error)]
pub enum PassError {
    #[error("pass {pass}: {diag}")]
    DomainDiag { pass: String, diag: CoreDiagnostic },
    #[error("pass {pass}: {message}")]
    Execution { pass: String, message: String },
    #[error("registry: {0}")]
    Registry(String),
    #[error("certificate: {0}")]
    Certificate(String),
    #[error("relation: {0}")]
    Relation(String),
    #[error("emit {emit}: {message}")]
    Emit { emit: String, message: String },
}

impl PassError {
    /// Extracts the underlying [`CoreDiagnostic`] if this error originated from a domain check.
    pub fn diagnostic(&self) -> Option<&CoreDiagnostic> {
        match self {
            Self::DomainDiag { diag, .. } => Some(diag),
            _ => None,
        }
    }
}

/// Structured outcome reported by a single pass run.
#[derive(Debug, Clone)]
pub struct PassOutcome {
    pub module: Module,
    pub status: PassStatus,
    pub reason: String,
    pub artifact: Vec<u8>,
    pub diagnostics: Vec<CoreDiagnostic>,
    pub fields: BTreeMap<String, serde_json::Value>,
}

/// Complete certified result of executing a pass.
#[derive(Debug, Clone)]
pub struct PassResult {
    pub name: String,
    pub outcome: PassOutcome,
    pub relation: Option<Relation>,
    pub certificate: Option<Certificate>,
}

/// One step in an optimization level's execution plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    pub name: String,
    pub enabled: bool,
    pub reason: String,
}

/// Execution plan for an optimization level.
#[derive(Debug, Clone)]
pub struct Plan {
    pub opt: usize,
    pub steps: Vec<Step>,
}

/// Result of running the full mid-end pass pipeline on a CORE module.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub module: Module,
    pub results: Vec<PassResult>,
    pub domain_reports: BTreeMap<String, BTreeMap<String, serde_json::Value>>,
    pub refused_changes: usize,
}

/// Shared per-pipeline context caching decoded `ModuleData` and `DomainView`.
#[derive(Default)]
pub struct PassContext {
    cached_hash: Option<Hash>,
    cached_data: Option<Arc<ModuleData>>,
    cached_view: Option<Arc<DomainView>>,
    refused_changes: usize,
}

impl PassContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn decode_core(&mut self, m: &Module) -> Result<Arc<ModuleData>, KernelError> {
        if self.cached_hash == Some(m.hash)
            && let Some(md) = &self.cached_data
        {
            return Ok(Arc::clone(md));
        }
        let md = Arc::new(hi_kernel::decode_module_data(&m.data)?);
        self.cached_hash = Some(m.hash);
        self.cached_data = Some(Arc::clone(&md));
        self.cached_view = None;
        Ok(md)
    }

    pub fn domain_view(&mut self, m: &Module) -> Result<Arc<DomainView>, KernelError> {
        let md = self.decode_core(m)?;
        if let Some(v) = &self.cached_view {
            return Ok(Arc::clone(v));
        }
        let view = Arc::new(DomainView::load(md));
        self.cached_view = Some(Arc::clone(&view));
        Ok(view)
    }

    pub fn refused_changes(&self) -> usize {
        let view_refused = self
            .cached_view
            .as_ref()
            .map_or(0, |v| v.refused_changes());
        self.refused_changes + view_refused
    }

    fn flush_refused(&mut self) {
        if let Some(v) = &self.cached_view {
            self.refused_changes += v.refused_changes();
        }
        self.cached_hash = None;
        self.cached_data = None;
        self.cached_view = None;
    }
}

// ---------------------------------------------------------------------------
// Core aliases, backend stages, frontend implementations, decline reasons
// ---------------------------------------------------------------------------

/// Inventory passes implemented by an existing CORE mid-end pass under another name.
pub fn core_alias(name: &str) -> Option<&'static str> {
    match name {
        "fp2-inplace" => Some("inplace-update"),
        "linear-drop-insert" => Some("lifetime-place"),
        "self-opt-jit" => Some("pre-minversion"),
        _ => None,
    }
}

const CORE_ALIAS_NAMES: &[&str] = &["fp2-inplace", "linear-drop-insert", "self-opt-jit"];

pub fn midend_implementation(name: &str) -> &str {
    core_alias(name).unwrap_or(name)
}

/// Backend stages certifying each of the 41 backend passes.
pub fn backend_stages(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "law-egraph" | "speculate-pure" | "licm" => &["aegraph", "pipeline"],
        "dead-total-dce" => &["dce", "pipeline"],
        "modref-precise" => &["memory", "pipeline", "call-summary"],
        "alias-eliminate" => &["memory", "pipeline"],
        "inline-budget" => &["inline"],
        "superopt-block" => &["superopt"],
        "unroll-by-grade" => &["unroll", "pipeline"],
        "vectorize" | "simd-lower" => &["vectorize", "pipeline"],
        "simd-synth" => &["vectorize", "pipeline", "build"],
        "branch-shape" | "ct-branchless" => &["cfg", "pipeline"],
        "copy-elide" | "reg-pressure" | "pbqp-regalloc" | "stack-color" => &["regalloc", "encode"],
        "cold-layout" => &["layout"],
        "region-arena" | "region-reset-place" | "region-transfer" => &["regions"],
        "linear-drop-verify" => &["reclaim-drop"],
        "region-reset-verify" => &["reclaim-region"],
        "ownership-alignment-check" => &["reclaim-align"],
        "no-implicit-reclaim-check" => &["reclaim-implicit"],
        "evidence-inline"
        | "exn-to-join"
        | "io-syscall-lower"
        | "session-lower"
        | "handler-specialize"
        | "unbox"
        | "sentinel-repr"
        | "tag-minimize" => &["build"],
        "no-alloc-verify" => &["noalloc"],
        "ct-restrict" => &["ct"],
        "cf-protect" => &["cf-protect"],
        "flow-check-ir" => &["flow"],
        "size-budget" => &["size"],
        "wcet-report" | "grade-propagate" => &["ssa"],
        _ => return None,
    })
}

fn frontend_impl(name: &str) -> Option<&'static str> {
    Some(match name {
        "lex" => "crates/hi-syntax/src/lexer.rs",
        "parse" => "crates/hi-syntax/src/parser.rs",
        "layout" => "crates/hi-syntax/src/parser.rs",
        "expand" => "crates/hi-syntax/src/expand.rs",
        "names" => "crates/hi-core/src/modules.rs",
        "elaborate" => "crates/hi-core/src/elaborator.rs",
        "unify" => "crates/hi-core/src/unify.rs",
        "refine" => "crates/hi-core/src/formula_elab.rs",
        "effects" | "grades" => "crates/hi-kernel/src/effects.rs",
        "linear" | "capabilities" => "crates/hi-kernel/src/qtt.rs",
        "sessions" | "termination" | "laws" | "repr" => "crates/hi-kernel/src/data_term.rs",
        "flow" | "coverage" => "crates/hi-kernel/src/typecheck.rs",
        "core-check" => "crates/hi-kernel/src/lib.rs",
        "seal" => "crates/hi-core/src/lowering.rs",
        _ => return None,
    })
}

/// Specific decline reason for passes no supported target can implement.
pub fn decline_reason(name: &str) -> &'static str {
    match name {
        "rdma-lower" => {
            "no supported target can post RDMA queue-pair operations: a queue pair is reached only through \
a vendor user-space provider (rdma-core's libibverbs with the device's mlx5, efa, bnxt_re… driver, which maps \
the adapter's doorbell pages and writes work-queue entries in the device's own format); HILANG programs are static \
and make only the system calls their effects declare, and the uverbs ioctl ABI leaves the work-request layout to \
each provider, so no RDMA code can be emitted without linking a vendor driver"
        }
        "nic-offload" => {
            "no supported target declares a NIC: x86-64, AArch64 and RISC-V Linux programs reach checksum, \
segmentation and framing offloads only through the kernel's socket stack (ethtool features the administrator \
sets, not code a program emits), std has no socket effect whose framing could move, and the wasm and bpf \
targets run on no NIC; a SmartNIC or DPU is programmed through its vendor SDK, which no HILANG target links"
        }
        _ => DECLINE_REASON,
    }
}

// ---------------------------------------------------------------------------
// Indexed Domain Passes & Emitters
// ---------------------------------------------------------------------------

struct RegisteredDomainPass {
    class: DomainClass,
    run: crate::domain::DomainPassFn,
    table: &'static DomainTable,
}

struct RegisteredDomainEmitter {
    emit: crate::domain::DomainEmitterFn,
    table: &'static DomainTable,
}

struct DomainIndex {
    passes: DetHashMap<&'static str, RegisteredDomainPass>,
    emitters: DetHashMap<&'static str, RegisteredDomainEmitter>,
}

static DOMAIN_INDEX: LazyLock<DomainIndex> = LazyLock::new(|| {
    let mut passes = det_map();
    let mut emitters = det_map();
    for table in all_domain_tables() {
        for spec in table.passes {
            assert!(
                !passes.contains_key(spec.name),
                "domain pass {} is registered twice",
                spec.name
            );
            passes.insert(
                spec.name,
                RegisteredDomainPass {
                    class: spec.class,
                    run: spec.run,
                    table,
                },
            );
        }
        for em in table.emitters {
            assert!(
                !emitters.contains_key(em.name),
                "domain emitter {} is registered twice",
                em.name
            );
            emitters.insert(
                em.name,
                RegisteredDomainEmitter {
                    emit: em.emit,
                    table,
                },
            );
        }
    }
    DomainIndex { passes, emitters }
});

/// Reports what mechanism implements `name`.
pub fn mechanism_of(name: &str) -> Mechanism {
    if frontend_impl(name).is_some() {
        return Mechanism::Frontend;
    }
    if hi_core::is_midend_pass(name) || name == ERASURE_PASS || core_alias(name).is_some() {
        return Mechanism::Core;
    }
    if backend_stages(name).is_some() {
        return Mechanism::Backend;
    }
    if DOMAIN_INDEX.passes.contains_key(name) {
        return Mechanism::Domain;
    }
    Mechanism::None
}

/// Reports the [`DomainClass`] of a domain pass.
pub fn domain_class_of(name: &str) -> Option<DomainClass> {
    DOMAIN_INDEX.passes.get(name).map(|p| p.class)
}

/// Returns the implementation location string for `name`.
pub fn implementation_for(name: &str) -> Option<String> {
    match mechanism_of(name) {
        Mechanism::Frontend => frontend_impl(name).map(str::to_string),
        Mechanism::Core => {
            if name == ERASURE_PASS {
                Some("crates/hi-core/src/lowering.rs".to_string())
            } else if let Some(alias) = core_alias(name) {
                Some(format!("crates/hi-core/src/midend.rs ({alias})"))
            } else {
                Some("crates/hi-core/src/midend.rs".to_string())
            }
        }
        Mechanism::Backend => {
            let stages = backend_stages(name)?;
            Some(format!("crates/hi-mir (stages {})", stages.join(", ")))
        }
        Mechanism::Domain => {
            let p = DOMAIN_INDEX.passes.get(name)?;
            Some(format!("{} ({})", p.table.location, p.class))
        }
        Mechanism::None => None,
    }
}

/// Lists all registered `--emit` domain artifact names in sorted order.
pub fn domain_emits() -> Vec<&'static str> {
    let mut keys: Vec<&'static str> = DOMAIN_INDEX.emitters.keys().copied().collect();
    keys.sort_unstable();
    keys
}

/// Returns whether `emit` names a registered domain artifact.
pub fn is_domain_emit(emit: &str) -> bool {
    DOMAIN_INDEX.emitters.contains_key(emit)
}

/// Emits the domain artifact named `emit` from `view`.
pub fn emit_domain(emit: &str, view: &DomainView) -> Result<Vec<u8>, PassError> {
    let Some(reg) = DOMAIN_INDEX.emitters.get(emit) else {
        return Err(PassError::Emit {
            emit: emit.to_string(),
            message: format!("unknown domain emit {emit:?}"),
        });
    };
    let scoped_view;
    let target_view = if let Some(effs) = reg.table.effects {
        scoped_view = view.select(effs);
        &scoped_view
    } else {
        view
    };
    (reg.emit)(target_view).map_err(|e| match e {
        DomainError::Diagnostic(diag) => PassError::DomainDiag {
            pass: format!("emit:{emit}"),
            diag,
        },
        DomainError::Message(message) => PassError::Emit {
            emit: emit.to_string(),
            message,
        },
    })
}

/// Returns all registered [`DomainTable`]s whose short key matches any entry in `keys`.
pub fn tables_for_keys(keys: &[&str]) -> Vec<&'static DomainTable> {
    all_domain_tables()
        .iter()
        .copied()
        .filter(|t| keys.contains(&table_short_key(t)))
        .collect()
}

/// Returns the sorted names of all domain Transform passes.
pub fn domain_transforms() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = DOMAIN_INDEX
        .passes
        .iter()
        .filter_map(|(&name, p)| (p.class == DomainClass::Transform).then_some(name))
        .collect();
    out.sort_unstable();
    out
}

/// Returns all backend pass names in document order.
pub fn backend_pass_names() -> Vec<&'static str> {
    all_names()
        .into_iter()
        .filter(|&n| mechanism_of(n) == Mechanism::Backend)
        .collect()
}

fn domain_subject(name: &str) -> String {
    let Some(p) = DOMAIN_INDEX.passes.get(name) else {
        return "performed operation this pass reads".to_string();
    };
    if !p.table.subject.is_empty() {
        return p.table.subject.to_string();
    }
    if let Some(effs) = p.table.effects
        && !effs.is_empty()
    {
        return format!("operation of effect {} for this pass", effs.join(", "));
    }
    "performed operation this pass reads".to_string()
}

// ---------------------------------------------------------------------------
// Pass Entry & Topological Dependency Registry
// ---------------------------------------------------------------------------

/// One registered pass entry in the 529-pass registry.
#[derive(Debug, Clone)]
pub struct PassEntry {
    pub spec: &'static PassSpec,
    pub mechanism: Mechanism,
    pub domain_class: Option<DomainClass>,
    pub depends_on: Vec<&'static str>,
}

impl PassEntry {
    pub fn name(&self) -> &'static str {
        self.spec.name.as_str()
    }

    pub fn in_ir(&self) -> IrKind {
        if self.mechanism == Mechanism::Backend {
            if backend_stages(self.name()).is_some_and(|s| s.contains(&"build")) {
                IrKind::Core
            } else {
                IrKind::Mir
            }
        } else {
            IrKind::Core
        }
    }

    pub fn out_ir(&self) -> IrKind {
        if self.mechanism == Mechanism::Backend {
            if backend_stages(self.name())
                .is_some_and(|s| s.contains(&"regalloc") || s.contains(&"layout"))
            {
                IrKind::Lir
            } else {
                IrKind::Mir
            }
        } else {
            IrKind::Core
        }
    }

    pub fn rewrites(&self) -> Option<Relation> {
        if self.name() == ERASURE_PASS {
            Some(Relation::ProofErased)
        } else if self.mechanism == Mechanism::Core
            || (self.mechanism == Mechanism::Domain
                && self.domain_class == Some(DomainClass::Transform))
        {
            Some(Relation::KernelReadmitted)
        } else {
            None
        }
    }
}

/// The complete 529-pass dependency-ordered registry.
pub struct PassRegistry {
    entries: DetHashMap<&'static str, PassEntry>,
    order: Vec<&'static str>,
}

static GLOBAL_REGISTRY: LazyLock<PassRegistry> =
    LazyLock::new(|| PassRegistry::build().expect("529-pass registry must be acyclic and valid"));

/// Returns a reference to the global 529-pass [`PassRegistry`].
pub fn registry() -> &'static PassRegistry {
    &GLOBAL_REGISTRY
}

impl PassRegistry {
    /// Builds and topologically validates the 529-pass registry.
    pub fn build() -> Result<Self, PassError> {
        let front = frontend_names();
        let transforms = domain_transforms();
        let mut entries: DetHashMap<&'static str, PassEntry> = det_map();

        for spec in pass_specs() {
            let name = spec.name.as_str();
            if entries.contains_key(name) {
                return Err(PassError::Registry(format!("duplicate pass {name}")));
            }
            let mech = mechanism_of(name);
            let domain_class = domain_class_of(name);
            let deps = compute_dependencies(name, mech, &front, &transforms);
            entries.insert(
                name,
                PassEntry {
                    spec,
                    mechanism: mech,
                    domain_class,
                    depends_on: deps,
                },
            );
        }

        // Kahn's topological sort breaking ties by document order, then name.
        let mut indegree: DetHashMap<&'static str, usize> = det_map();
        let mut users: DetHashMap<&'static str, Vec<&'static str>> = det_map();
        for (&name, entry) in &entries {
            indegree.entry(name).or_insert(0);
            for &dep in &entry.depends_on {
                if !entries.contains_key(dep) {
                    return Err(PassError::Registry(format!(
                        "pass {name} depends on unknown pass {dep}"
                    )));
                }
                *indegree.entry(name).or_insert(0) += 1;
                users.entry(dep).or_default().push(name);
            }
        }

        let mut ready: Vec<&'static str> = indegree
            .iter()
            .filter_map(|(&name, &deg)| (deg == 0).then_some(name))
            .collect();

        let mut order = Vec::with_capacity(entries.len());
        while !ready.is_empty() {
            ready.sort_by(|&a, &b| {
                entries[a]
                    .spec
                    .order
                    .cmp(&entries[b].spec.order)
                    .then_with(|| a.cmp(b))
            });
            let next = ready.remove(0);
            order.push(next);
            if let Some(dependents) = users.get(next) {
                for &u in dependents {
                    let deg = indegree.get_mut(u).unwrap();
                    *deg -= 1;
                    if *deg == 0 {
                        ready.push(u);
                    }
                }
            }
        }

        if order.len() != entries.len() {
            let mut cyclic: Vec<&'static str> = indegree
                .iter()
                .filter_map(|(&name, &deg)| (deg > 0).then_some(name))
                .collect();
            cyclic.sort_unstable();
            return Err(PassError::Registry(format!(
                "pass dependencies form a cycle among {}",
                cyclic.join(", ")
            )));
        }

        Ok(Self { entries, order })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&PassEntry> {
        self.entries.get(name)
    }

    pub fn order(&self) -> &[&'static str] {
        &self.order
    }

    /// Computes the dependency-ordered execution [`Plan`] for optimization level `opt`.
    pub fn plan_for(&self, opt: usize) -> Plan {
        let opt = opt.min(hi_mir::MAX_OPT as usize);
        let active_stages = hi_mir::stages_at(opt as u8);
        let mut steps = Vec::with_capacity(self.order.len());
        for &name in &self.order {
            let mut step = Step {
                name: name.to_string(),
                enabled: true,
                reason: String::new(),
            };
            match mechanism_of(name) {
                Mechanism::Core => {
                    if opt == 0 && name != ERASURE_PASS && midend_implementation(name) != INPLACE_PASS
                    {
                        step.enabled = false;
                        step.reason = "disabled at --opt=0".to_string();
                    }
                }
                Mechanism::Backend => {
                    let stages = backend_stages(name).unwrap_or(&[]);
                    if !stages.iter().any(|s| active_stages.contains(s)) {
                        step.enabled = false;
                        step.reason = format!(
                            "backend stage {} does not run at --opt={opt}",
                            stages.join("/")
                        );
                    }
                }
                Mechanism::None => {
                    step.enabled = false;
                    step.reason = decline_reason(name).to_string();
                }
                Mechanism::Frontend | Mechanism::Domain => {}
            }
            steps.push(step);
        }
        Plan { opt, steps }
    }

    /// Returns enabled pass names at optimization level `opt` in plan order.
    pub fn level_names(&self, opt: usize) -> Vec<String> {
        self.plan_for(opt)
            .steps
            .into_iter()
            .filter(|s| s.enabled)
            .map(|s| s.name)
            .collect()
    }

    /// Returns pass names that run at `--opt=0`.
    pub fn check_names(&self) -> Vec<String> {
        self.level_names(0)
    }
}

fn compute_dependencies(
    name: &'static str,
    mech: Mechanism,
    front: &[&'static str],
    transforms: &[&'static str],
) -> Vec<&'static str> {
    match mech {
        Mechanism::Frontend => {
            if let Some(i) = front.iter().position(|&n| n == name)
                && i > 0
            {
                return vec![front[i - 1]];
            }
            Vec::new()
        }
        Mechanism::Core => {
            if name == ERASURE_PASS {
                let mut deps =
                    Vec::with_capacity(1 + CORE_ALIAS_NAMES.len() + transforms.len());
                deps.push(*hi_core::MIDEND_PASSES.last().unwrap());
                deps.extend_from_slice(CORE_ALIAS_NAMES);
                deps.extend_from_slice(transforms);
                return deps;
            }
            if let Some(impl_name) = core_alias(name) {
                return vec![impl_name];
            }
            if let Some(i) = hi_core::MIDEND_PASSES.iter().position(|&n| n == name)
                && i > 0
            {
                return vec![hi_core::MIDEND_PASSES[i - 1]];
            }
            let mut deps = Vec::with_capacity(1 + transforms.len());
            deps.push(LAST_FRONTEND);
            deps.extend_from_slice(transforms);
            deps
        }
        Mechanism::Domain => {
            let mut deps = vec![LAST_FRONTEND];
            if let Some(dp) = DOMAIN_INDEX.passes.get(name)
                && dp.class == DomainClass::Transform
            {
                let mut siblings: Vec<&'static str> = dp
                    .table
                    .passes
                    .iter()
                    .filter(|sp| matches!(sp.class, DomainClass::Check | DomainClass::Report))
                    .map(|sp| sp.name)
                    .collect();
                // `tensor-lower` erases `matrix_mul`/`matrix_add`/… into scalar element
                // loops, so static shape checking (`size-type-infer`) must run first.
                if name == "tensor-lower" && !siblings.contains(&"size-type-infer") {
                    siblings.push("size-type-infer");
                }
                siblings.sort_unstable();
                deps.extend(siblings);
            }
            deps
        }
        Mechanism::Backend => vec![ERASURE_PASS],
        Mechanism::None => Vec::new(),
    }
}

/// Convenience wrapper for `registry().plan_for(opt)`.
pub fn plan_for(opt: usize) -> Plan {
    registry().plan_for(opt)
}

// ---------------------------------------------------------------------------
// Pass Certification & Independent Relation Verification
// ---------------------------------------------------------------------------

/// Canonical CBOR proof record binding `(pass, relation, before, after, artifact)`.
pub fn proof_record(
    name: &str,
    rel: Relation,
    before: Hash,
    after: Hash,
    artifact: Hash,
) -> Vec<u8> {
    let mut enc = CborEncoder::new();
    enc.map(5);
    // Keys in RFC 8949 canonical order (length-first, then lexicographical):
    // "pass" (4), "after" (5), "before" (6), "artifact" (8), "relation" (8)
    enc.text("pass");
    enc.text(name);
    enc.text("after");
    enc.bytes(after.as_bytes());
    enc.text("before");
    enc.bytes(before.as_bytes());
    enc.text("artifact");
    enc.bytes(artifact.as_bytes());
    enc.text("relation");
    enc.text(rel.as_str());
    enc.into_vec()
}

/// Issues a pass [`Certificate`] for content addresses.
pub fn certify_addresses(
    name: &str,
    rel: Relation,
    before: Hash,
    after: Hash,
    artifact: Hash,
) -> Certificate {
    let proof = proof_record(name, rel, before, after, artifact);
    Certificate {
        version: 1,
        source: before,
        goal: Hash::bytes(&proof),
        solver: format!("{CERT_SOLVER}/{}", rel.as_str()),
        proof,
        checker: CERT_CHECKER.to_string(),
        env_digest: Hash::bytes(CERT_CHECKER.as_bytes()),
    }
}

/// Issues a pass [`Certificate`] directly from modules and artifact bytes.
pub fn certify_pass(
    name: &str,
    rel: Relation,
    before: &Module,
    after: &Module,
    artifact: &[u8],
) -> Certificate {
    certify_addresses(
        name,
        rel,
        Hash::bytes(&before.data),
        Hash::bytes(&after.data),
        Hash::bytes(artifact),
    )
}

/// Verifies that `cert` matches the recomputed pass proof record for the given addresses.
pub fn check_addresses(
    name: &str,
    rel: Relation,
    before: Hash,
    after: Hash,
    artifact: Hash,
    cert: &Certificate,
) -> Result<(), PassError> {
    let proof = proof_record(name, rel, before, after, artifact);
    let expected_goal = Hash::bytes(&proof);
    if cert.version != 1 {
        return Err(PassError::Certificate(format!(
            "unsupported certificate version {}",
            cert.version
        )));
    }
    if cert.goal != expected_goal
        || cert.proof != proof
        || cert.source != before
        || cert.solver != format!("{CERT_SOLVER}/{}", rel.as_str())
        || cert.checker != CERT_CHECKER
    {
        return Err(PassError::Certificate(
            "not the certificate of this pass result".to_string(),
        ));
    }
    Ok(())
}

/// Independently re-establishes `rel` between `before` and `after` from their bytes alone.
pub fn check_relation(rel: Relation, before: &Module, after: &Module) -> Result<(), PassError> {
    match rel {
        Relation::Identity => {
            if before.data != after.data || before.ir != after.ir {
                return Err(PassError::Relation(
                    "identity: the output differs from the input".to_string(),
                ));
            }
            Ok(())
        }
        Relation::KernelReadmitted => {
            if !matches!(after.ir, IrKind::Core | IrKind::Elab) {
                return Err(PassError::Relation(format!(
                    "kernel re-admission: the output IR is {}",
                    after.ir
                )));
            }
            let check_mod = Module::new(after.ir, after.data.clone());
            hi_kernel::check(&check_mod)
                .map_err(|e| PassError::Relation(format!("kernel re-admission: {e}")))
        }
        Relation::ProofErased => {
            let before_mod = Module::new(before.ir, before.data.clone());
            hi_kernel::check(&before_mod).map_err(|e| {
                PassError::Relation(format!("proof erasure: the input is not admitted: {e}"))
            })?;
            let md = hi_kernel::decode_module_data(&before.data)
                .map_err(|e| PassError::Relation(format!("proof erasure: {e}")))?;
            let (erased, _) = hi_core::erase_proofs(md);
            let expected = hi_kernel::encode_module_data(&erased);
            if expected != after.data {
                return Err(PassError::Relation(
                    "proof erasure: the output is not the input with its proofs erased".to_string(),
                ));
            }
            Ok(())
        }
        Relation::BackendValidated => Err(PassError::Relation(
            "backend relation is verified from backend validation records".to_string(),
        )),
    }
}

/// Full independent certificate + relation check for a pass result.
pub fn check_pass(
    name: &str,
    rel: Relation,
    before: &Module,
    after: &Module,
    artifact: &[u8],
    cert: &Certificate,
) -> Result<(), PassError> {
    check_addresses(
        name,
        rel,
        Hash::bytes(&before.data),
        Hash::bytes(&after.data),
        Hash::bytes(artifact),
        cert,
    )?;
    check_relation(rel, before, after)
}

// ---------------------------------------------------------------------------
// Pass Execution & Parallel Mid-End Pipeline
// ---------------------------------------------------------------------------

fn check_preconditions(name: &str, m: &Module) -> Result<(), PassError> {
    let actual = Hash::bytes(&m.data);
    if m.hash != actual {
        return Err(PassError::Execution {
            pass: name.to_string(),
            message: format!(
                "precondition addressed: module hash {} is not the address {} of its payload",
                m.hash, actual
            ),
        });
    }
    if !matches!(m.ir, IrKind::Core | IrKind::Elab) {
        return Err(PassError::Execution {
            pass: name.to_string(),
            message: format!("precondition core-decodes: IR is {}, not CORE", m.ir),
        });
    }
    Ok(())
}

/// Executes a single registered pass by name on `m`, checking preconditions,
/// postconditions, relation, and issuing its verified [`Certificate`].
pub fn execute_pass(
    ctx: &mut PassContext,
    name: &str,
    m: &Module,
) -> Result<PassResult, PassError> {
    let entry = registry().get(name).ok_or_else(|| PassError::Execution {
        pass: name.to_string(),
        message: "pass is not registered".to_string(),
    })?;
    check_preconditions(name, m)?;
    let _ = ctx.decode_core(m).map_err(|e| PassError::Execution {
        pass: name.to_string(),
        message: format!("precondition core-decodes: {e}"),
    })?;

    let outcome = match entry.mechanism {
        Mechanism::Frontend => run_frontend_pass(ctx, name, m)?,
        Mechanism::Core => run_core_pass(ctx, name, m)?,
        Mechanism::Domain => run_domain_pass(ctx, name, m)?,
        Mechanism::Backend => declined_outcome(
            m,
            "runs in the native backend, certified from its validation records",
        ),
        Mechanism::None => declined_outcome(m, decline_reason(name)),
    };

    finalize_pass_result(entry, m, outcome)
}

fn finalize_pass_result(
    entry: &PassEntry,
    before: &Module,
    outcome: PassOutcome,
) -> Result<PassResult, PassError> {
    let name = entry.name();
    match outcome.status {
        PassStatus::Declined => {
            if outcome.reason.is_empty() {
                return Err(PassError::Execution {
                    pass: name.to_string(),
                    message: "declined without a reason".to_string(),
                });
            }
            if outcome.module.data != before.data || outcome.module.hash != before.hash {
                return Err(PassError::Execution {
                    pass: name.to_string(),
                    message: "declined but changed the module".to_string(),
                });
            }
            Ok(PassResult {
                name: name.to_string(),
                outcome,
                relation: None,
                certificate: None,
            })
        }
        PassStatus::Checked | PassStatus::Domain => {
            let rel = Relation::Identity;
            check_relation(rel, before, &outcome.module)?;
            let art_hash = Hash::bytes(&outcome.artifact);
            let cert = certify_addresses(name, rel, before.hash, outcome.module.hash, art_hash);
            check_addresses(name, rel, before.hash, outcome.module.hash, art_hash, &cert)?;
            Ok(PassResult {
                name: name.to_string(),
                outcome,
                relation: Some(rel),
                certificate: Some(cert),
            })
        }
        PassStatus::Transformed => {
            let Some(rel) = entry.rewrites() else {
                return Err(PassError::Execution {
                    pass: name.to_string(),
                    message: "transformed the module but declares no relation".to_string(),
                });
            };
            if let Err(err) = check_relation(rel, before, &outcome.module) {
                // Translation validation: refuse invalid rewrite, keep input module.
                return Ok(PassResult {
                    name: name.to_string(),
                    outcome: PassOutcome {
                        module: before.clone(),
                        status: PassStatus::Declined,
                        reason: format!("rewrite refused: {err}"),
                        artifact: Vec::new(),
                        diagnostics: outcome.diagnostics,
                        fields: BTreeMap::new(),
                    },
                    relation: None,
                    certificate: None,
                });
            }
            let art_hash = Hash::bytes(&outcome.artifact);
            let cert = certify_addresses(name, rel, before.hash, outcome.module.hash, art_hash);
            check_addresses(name, rel, before.hash, outcome.module.hash, art_hash, &cert)?;
            Ok(PassResult {
                name: name.to_string(),
                outcome,
                relation: Some(rel),
                certificate: Some(cert),
            })
        }
        PassStatus::Unverified => Err(PassError::Execution {
            pass: name.to_string(),
            message: "reported unverified status on CORE".to_string(),
        }),
    }
}

fn declined_outcome(m: &Module, reason: impl Into<String>) -> PassOutcome {
    PassOutcome {
        module: m.clone(),
        status: PassStatus::Declined,
        reason: reason.into(),
        artifact: Vec::new(),
        diagnostics: Vec::new(),
        fields: BTreeMap::new(),
    }
}

fn proved_obligations(
    md: &ModuleData,
) -> DetHashMap<String, Vec<hi_kernel::ast::Obligation>> {
    let mut proved: DetHashMap<String, Vec<hi_kernel::ast::Obligation>> = det_map();
    for o in &md.obligations {
        if o.discharged {
            proved.entry(o.goal.clone()).or_default().push(o.clone());
        }
    }
    proved
}

fn run_decl_frontend_pass(name: &str, md: &ModuleData) -> Result<(u64, u64), KernelError> {
    let proved = proved_obligations(md);
    let env = hi_kernel::KEnv::build(md, proved, &hi_kernel::ReplayOnlyHooks);
    let root = hi_kernel::Ctx::new(&env);
    let mut model: Option<hi_kernel::effects::ByteModel> = None;
    let unique = if matches!(name, "grades" | "linear") {
        Some(hi_kernel::qtt::compute_uniqueness(md, &env))
    } else {
        None
    };

    let mut checked = 0u64;
    let mut findings = 0u64;
    for d in &md.decls {
        let res: Result<(), KernelError> = match name {
            "coverage" => {
                if d.body.is_none() {
                    continue;
                }
                match hi_kernel::typecheck::check_coverage(&root, d) {
                    Ok(diags) => {
                        findings += diags.len() as u64;
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            "flow" => {
                if d.body.is_none() {
                    continue;
                }
                hi_kernel::typecheck::check_flow(&root, d)
            }
            "effects" => {
                if d.body.is_none() || d.kind != "fn" {
                    continue;
                }
                let mut k = root.clone();
                for b in &d.params {
                    k = k.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
                }
                match hi_kernel::effects::effect_of(&k, d.body.as_deref().unwrap()) {
                    Ok(row) => {
                        if !hi_kernel::effects::row_includes(&d.effect, &row) {
                            Err(KernelError::msg(format!(
                                "body performs {row} outside its row {}",
                                d.effect
                            )))
                        } else {
                            findings += row.labels.len() as u64;
                            Ok(())
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            "termination" => {
                let r = hi_kernel::data_term::check_termination(&root, d);
                if r.is_ok()
                    && d.kind == "fn"
                    && d.body.is_some()
                    && !d.is_partial()
                    && !d.effect.contains("div")
                    && d.metric.is_some()
                {
                    findings += 1;
                }
                r
            }
            "grades" => {
                if d.kind == "data" || d.kind == "protocol" {
                    checked += 1;
                    continue;
                }
                if model.is_none() {
                    model = Some(hi_kernel::effects::ByteModel::build(
                        &md.decls,
                        &env.oracle,
                    )?);
                }
                let mut k = root.clone();
                for b in &d.params {
                    k = k.bind(b.name.clone(), b.ty.as_deref().cloned(), b.mult);
                }
                let r = hi_kernel::effects::check_contracts(
                    &k,
                    d,
                    model.as_ref().unwrap(),
                    unique.as_ref().unwrap(),
                );
                if r.is_ok() {
                    findings += d
                        .contracts
                        .iter()
                        .filter(|c| matches!(c.kind.as_str(), "allocation" | "stack" | "no_alloc"))
                        .count() as u64;
                }
                r
            }
            "linear" => {
                if d.kind == "data" || d.kind == "protocol" {
                    checked += 1;
                    continue;
                }
                hi_kernel::qtt::check_linearity(&env, d).and_then(|()| {
                    hi_kernel::qtt::check_uniqueness(&env, d, unique.as_ref().unwrap())
                })
            }
            "capabilities" => {
                if d.kind == "data" || d.kind == "protocol" {
                    checked += 1;
                    continue;
                }
                hi_kernel::data_term::check_capabilities(&root, d)
            }
            "sessions" => {
                if d.kind == "protocol" {
                    hi_kernel::data_term::check_session_protocol(&root, d)
                } else if d.kind == "data" {
                    Ok(())
                } else {
                    hi_kernel::data_term::check_session_use(&root, d)
                }
            }
            _ => unreachable!("unexpected decl frontend pass {name}"),
        };
        if let Err(e) = res {
            return Err(KernelError::in_decl(&d.name, e));
        }
        checked += 1;
    }
    Ok((checked, findings))
}

fn is_admission_refusal(err: &KernelError) -> bool {
    match err {
        KernelError::Wire(_) | KernelError::Certificate(_) => false,
        KernelError::Diag(_) => true,
        KernelError::InDecl { source, .. } => is_admission_refusal(source),
        KernelError::Message(msg) => {
            !msg.contains("certification did not reach a fixed point")
                && !msg.contains("unsupported module version")
                && !msg.contains("wire format")
                && !msg.contains("cannot check IR layer")
                && !msg.contains("module hash does not match")
        }
    }
}

fn refused_rewrite(m: &Module, name: &str, err: KernelError) -> Result<PassOutcome, PassError> {
    if is_admission_refusal(&err) {
        Ok(declined_outcome(
            m,
            format!("rewrite refused: kernel re-admission: {err}"),
        ))
    } else {
        Err(PassError::Execution {
            pass: name.to_string(),
            message: err.to_string(),
        })
    }
}

fn run_frontend_pass(
    ctx: &mut PassContext,
    name: &str,
    m: &Module,
) -> Result<PassOutcome, PassError> {
    let md = ctx.decode_core(m).map_err(|e| PassError::Execution {
        pass: name.to_string(),
        message: e.to_string(),
    })?;
    let artifact = match name {
        "lex" | "parse" | "layout" | "expand" | "names" | "elaborate" | "unify" | "refine" => {
            cbor_map([
                ("source", CborValue::Bytes(md.source.as_bytes().to_vec())),
                ("decls", CborValue::Uint(md.decls.len() as u64)),
                ("obligations", CborValue::Uint(md.obligations.len() as u64)),
                (
                    "certificates",
                    CborValue::Uint(md.certificates.len() as u64),
                ),
            ])
        }
        "seal" => {
            let seal_hash = interface_seal_safe(&md);
            cbor_map([("interface", CborValue::Bytes(seal_hash.as_bytes().to_vec()))])
        }
        "core-check" => {
            hi_kernel::check_module(&md).map_err(|e| PassError::Execution {
                pass: name.to_string(),
                message: e.to_string(),
            })?;
            cbor_map([("decls", CborValue::Uint(md.decls.len() as u64))])
        }
        "laws" => {
            hi_kernel::data_term::check_laws(&md).map_err(|e| PassError::Execution {
                pass: name.to_string(),
                message: e.to_string(),
            })?;
            let count = md.decls.iter().filter(|d| d.kind == "law").count() as u64;
            cbor_map([("laws", CborValue::Uint(count))])
        }
        "repr" => {
            let mut hints = 0u64;
            let oracle = hi_kernel::Oracle::replay_only(proved_obligations(&md));
            for d in &md.decls {
                if hi_kernel::data_term::repr_of(d, &oracle)
                    .map_err(|e| PassError::Execution {
                        pass: name.to_string(),
                        message: e.to_string(),
                    })?
                    .is_some()
                {
                    hints += 1;
                }
            }
            cbor_map([("hints", CborValue::Uint(hints))])
        }
        "coverage" | "flow" | "termination" | "grades" | "linear" | "capabilities" | "sessions"
        | "effects" => {
            let (checked, findings) =
                run_decl_frontend_pass(name, &md).map_err(|e| PassError::Execution {
                    pass: name.to_string(),
                    message: e.to_string(),
                })?;
            cbor_map([
                ("decls", CborValue::Uint(checked)),
                ("findings", CborValue::Uint(findings)),
            ])
        }
        _ => {
            return Err(PassError::Execution {
                pass: name.to_string(),
                message: "unknown frontend pass".to_string(),
            });
        }
    };
    Ok(PassOutcome {
        module: m.clone(),
        status: PassStatus::Checked,
        reason: String::new(),
        artifact: encode_cbor(&artifact),
        diagnostics: Vec::new(),
        fields: BTreeMap::new(),
    })
}

fn interface_seal_safe(md: &ModuleData) -> Hash {
    fn proof_node_count(p: &hi_kernel::ast::Proof) -> usize {
        1 + p.args.iter().map(proof_node_count).sum::<usize>()
    }
    fn append_proof_seal(e: &mut CborEncoder, p: &hi_kernel::ast::Proof) {
        let digest = p
            .cert
            .as_deref()
            .map_or(Hash::ZERO, Certificate::content_hash);
        e.array(3);
        e.text(p.kind.as_str());
        e.text(&p.goal);
        e.bytes(digest.as_bytes());
        for a in &p.args {
            append_proof_seal(e, a);
        }
    }

    let mut e = CborEncoder::new();
    e.array(md.decls.len());
    for d in &md.decls {
        let mut entries: Vec<(&str, Vec<u8>)> = Vec::with_capacity(11);
        let enc_text = |s: &str| {
            let mut enc = CborEncoder::new();
            enc.text(s);
            enc.into_vec()
        };
        entries.push(("kind", enc_text(&d.kind)));
        entries.push(("name", enc_text(&d.name)));
        entries.push(("grade", enc_text(&d.grade.to_string())));
        if let Some(p) = d.proof.as_deref() {
            let mut enc = CborEncoder::new();
            enc.array(proof_node_count(p));
            append_proof_seal(&mut enc, p);
            entries.push(("proof", enc.into_vec()));
        }
        entries.push(("effect", enc_text(&d.effect.to_string())));
        {
            let mut enc = CborEncoder::new();
            enc.array(d.params.len());
            for b in &d.params {
                enc.array(3);
                enc.text(&b.name);
                enc.text(b.mult.as_str());
                enc.text(&b.ty.as_deref().map_or_else(String::new, ToString::to_string));
            }
            entries.push(("params", enc.into_vec()));
        }
        entries.push((
            "result",
            enc_text(
                &d.result
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string),
            ),
        ));
        {
            let mut enc = CborEncoder::new();
            enc.array(d.ops.len() + d.ctors.len() + d.fields.len());
            for op in &d.ops {
                enc.array(3);
                enc.text("op");
                enc.text(&op.name);
                enc.text(&op.ty.as_deref().map_or_else(String::new, ToString::to_string));
            }
            for c in &d.ctors {
                enc.array(3);
                enc.text("ctor");
                enc.text(&c.name);
                enc.text(&c.ty.as_deref().map_or_else(String::new, ToString::to_string));
            }
            for f in &d.fields {
                enc.array(3);
                enc.text("field");
                enc.text(&f.name);
                enc.text(&f.ty.as_deref().map_or_else(String::new, ToString::to_string));
            }
            entries.push(("members", enc.into_vec()));
        }
        {
            let mut enc = CborEncoder::new();
            enc.array(d.contracts.len());
            for c in &d.contracts {
                enc.array(2);
                enc.text(&c.kind);
                enc.text(&c.text);
            }
            entries.push(("contracts", enc.into_vec()));
        }
        {
            let mut enc = CborEncoder::new();
            enc.array(d.modifiers.len());
            for m in &d.modifiers {
                enc.text(m);
            }
            entries.push(("modifiers", enc.into_vec()));
        }
        {
            let mut enc = CborEncoder::new();
            enc.array(d.attributes.len());
            for a in &d.attributes {
                enc.text(a);
            }
            entries.push(("attributes", enc.into_vec()));
        }
        entries.sort_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
        e.map(entries.len());
        for (k, v_raw) in entries {
            e.text(k);
            e.raw(&v_raw);
        }
    }
    Hash::bytes(e.as_slice())
}

fn run_core_pass(
    ctx: &mut PassContext,
    name: &str,
    m: &Module,
) -> Result<PassOutcome, PassError> {
    if name == ERASURE_PASS {
        let md = hi_kernel::decode_module_data(&m.data).map_err(|e| PassError::Execution {
            pass: name.to_string(),
            message: e.to_string(),
        })?;
        let (out, erased) = hi_core::erase_proofs(md);
        let artifact = encode_cbor(&cbor_map([("erased", CborValue::Uint(erased as u64))]));
        let data = hi_kernel::encode_module_data(&out);
        if data == m.data {
            return Ok(PassOutcome {
                module: m.clone(),
                status: PassStatus::Checked,
                reason: String::new(),
                artifact,
                diagnostics: Vec::new(),
                fields: BTreeMap::new(),
            });
        }
        ctx.flush_refused();
        return Ok(PassOutcome {
            module: Module::new(m.ir, data),
            status: PassStatus::Transformed,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: BTreeMap::new(),
        });
    }

    let md = ctx.decode_core(m).map_err(|e| PassError::Execution {
        pass: name.to_string(),
        message: e.to_string(),
    })?;
    let impl_name = midend_implementation(name);
    let (rewritten, rep) = hi_core::apply_midend_pass_raw(impl_name, (*md).clone());
    let rewrites = rep.pass_rewrites(impl_name) as u64;
    let artifact = encode_cbor(&cbor_map([("rewrites", CborValue::Uint(rewrites))]));
    if rewrites == 0 {
        return Ok(PassOutcome {
            module: m.clone(),
            status: PassStatus::Checked,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: BTreeMap::new(),
        });
    }
    let recertified = match hi_core::recertify(rewritten) {
        Ok(ok) => ok,
        Err(e) => return refused_rewrite(m, name, e),
    };
    let data = hi_kernel::encode_module_data(&recertified);
    if data == m.data {
        return Ok(PassOutcome {
            module: m.clone(),
            status: PassStatus::Checked,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: BTreeMap::new(),
        });
    }
    ctx.flush_refused();
    Ok(PassOutcome {
        module: Module::new(m.ir, data),
        status: PassStatus::Transformed,
        reason: String::new(),
        artifact,
        diagnostics: Vec::new(),
        fields: BTreeMap::new(),
    })
}

fn run_domain_pass_on_view(
    name: &str,
    view: &DomainView,
    m: &Module,
) -> Result<PassOutcome, PassError> {
    let reg = DOMAIN_INDEX.passes.get(name).ok_or_else(|| PassError::Execution {
        pass: name.to_string(),
        message: "domain pass is not registered".to_string(),
    })?;
    let scoped_view;
    let target_view = if let Some(effs) = reg.table.effects {
        scoped_view = view.select(effs);
        &scoped_view
    } else {
        view
    };

    let out = match (reg.run)(target_view) {
        Ok(Some(out)) => out,
        Ok(None) => {
            return Ok(declined_outcome(
                m,
                format!("the module has no {}", domain_subject(name)),
            ));
        }
        Err(DomainError::Diagnostic(diag)) => {
            return Err(PassError::DomainDiag {
                pass: name.to_string(),
                diag,
            });
        }
        Err(DomainError::Message(message)) => {
            return Err(PassError::Execution {
                pass: name.to_string(),
                message,
            });
        }
    };

    let artifact = encode_cbor(&out.artifact);
    match reg.class {
        DomainClass::Transform => {
            let Some(rewritten) = out.module else {
                return Err(PassError::Execution {
                    pass: name.to_string(),
                    message: "transform returned no module".to_string(),
                });
            };
            let recertified = match hi_core::recertify(rewritten) {
                Ok(ok) => ok,
                Err(e) => return refused_rewrite(m, name, e),
            };
            let data = hi_kernel::encode_module_data(&recertified);
            if data == m.data {
                return Ok(PassOutcome {
                    module: m.clone(),
                    status: PassStatus::Checked,
                    reason: String::new(),
                    artifact,
                    diagnostics: Vec::new(),
                    fields: out.fields,
                });
            }
            Ok(PassOutcome {
                module: Module::new(m.ir, data),
                status: PassStatus::Transformed,
                reason: String::new(),
                artifact,
                diagnostics: Vec::new(),
                fields: out.fields,
            })
        }
        DomainClass::Check => Ok(PassOutcome {
            module: m.clone(),
            status: PassStatus::Checked,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: BTreeMap::new(),
        }),
        DomainClass::Report => Ok(PassOutcome {
            module: m.clone(),
            status: PassStatus::Domain,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: out.fields,
        }),
        DomainClass::Artifact => Ok(PassOutcome {
            module: m.clone(),
            status: PassStatus::Domain,
            reason: String::new(),
            artifact,
            diagnostics: Vec::new(),
            fields: BTreeMap::new(),
        }),
    }
}

fn run_domain_pass(
    ctx: &mut PassContext,
    name: &str,
    m: &Module,
) -> Result<PassOutcome, PassError> {
    let view = ctx.domain_view(m).map_err(|e| PassError::Execution {
        pass: name.to_string(),
        message: e.to_string(),
    })?;
    let outcome = run_domain_pass_on_view(name, &view, m)?;
    if outcome.status == PassStatus::Transformed {
        ctx.flush_refused();
    }
    Ok(outcome)
}

fn is_parallel_readonly_domain(name: &str) -> bool {
    matches!(
        domain_class_of(name),
        Some(DomainClass::Check | DomainClass::Report | DomainClass::Artifact)
    )
}

/// Runs the full non-backend mid-end pass pipeline for optimization level `opt`
/// in topological dependency order.
///
/// Contiguous runs of independent read-only domain passes (`Check`, `Report`, `Artifact`)
/// execute in parallel via `rayon::par_iter` over a shared immutable `Arc<DomainView>`
/// and merge results, certificates, manifest `domain_reports`, and errors deterministically
/// in exact registry order!
pub fn run_midend_pipeline(m: Module, opt: usize) -> Result<PipelineResult, PassError> {
    let reg = registry();
    let plan = reg.plan_for(opt);
    let mut ctx = PassContext::new();
    let mut cur = m;
    let mut results = Vec::with_capacity(plan.steps.len());
    let mut domain_reports: BTreeMap<String, BTreeMap<String, serde_json::Value>> = BTreeMap::new();

    let steps = &plan.steps;
    let mut i = 0usize;
    while i < steps.len() {
        let step = &steps[i];
        if !step.enabled || mechanism_of(&step.name) == Mechanism::Backend {
            i += 1;
            continue;
        }

        // Batch contiguous read-only domain passes and run them in parallel via Rayon.
        if mechanism_of(&step.name) == Mechanism::Domain && is_parallel_readonly_domain(&step.name)
        {
            let batch_start = i;
            while i < steps.len()
                && steps[i].enabled
                && mechanism_of(&steps[i].name) == Mechanism::Domain
                && is_parallel_readonly_domain(&steps[i].name)
            {
                i += 1;
            }
            let batch = &steps[batch_start..i];
            if batch.len() > 1 {
                let view = ctx.domain_view(&cur).map_err(|e| PassError::Execution {
                    pass: batch[0].name.clone(),
                    message: e.to_string(),
                })?;
                let batch_results: Vec<(usize, Result<PassResult, PassError>)> = batch
                    .par_iter()
                    .enumerate()
                    .map(|(idx, s)| {
                        let entry = reg.get(&s.name).unwrap();
                        let res = run_domain_pass_on_view(&s.name, &view, &cur)
                            .and_then(|out| finalize_pass_result(entry, &cur, out));
                        (idx, res)
                    })
                    .collect();

                // Merge deterministically in exact registry order; report earliest error first.
                let mut sorted = batch_results;
                sorted.sort_by_key(|(idx, _)| *idx);
                for (_, item) in sorted {
                    let res = item?;
                    if !res.outcome.fields.is_empty() {
                        domain_reports.insert(res.name.clone(), res.outcome.fields.clone());
                    }
                    results.push(res);
                }
                continue;
            }
            // Fall through for batch of size 1.
            i = batch_start;
        }

        let res = execute_pass(&mut ctx, &step.name, &cur)?;
        if !res.outcome.fields.is_empty() {
            domain_reports.insert(res.name.clone(), res.outcome.fields.clone());
        }
        cur = res.outcome.module.clone();
        results.push(res);
        i += 1;
    }

    let refused_changes = ctx.refused_changes();
    Ok(PipelineResult {
        module: cur,
        results,
        domain_reports,
        refused_changes,
    })
}

/// Renders `docs/reference/pass-classification.md` from `specs` and the registry.
pub fn classification_md(specs: &[PassSpec]) -> String {
    let mut counts: DetHashMap<Mechanism, usize> = det_map();
    for s in specs {
        *counts.entry(mechanism_of(&s.name)).or_insert(0) += 1;
    }
    let mut out = String::new();
    out.push_str("# Pass classification\n\n");
    out.push_str(&format!(
        "Each of the {} passes is classified by what implements it on HILANG:\n\n",
        specs.len()
    ));
    out.push_str("| Mechanism | Passes |\n|---|---|\n");
    for mech in [
        Mechanism::Frontend,
        Mechanism::Core,
        Mechanism::Domain,
        Mechanism::Backend,
        Mechanism::None,
    ] {
        out.push_str(&format!(
            "| {} | {} |\n",
            mech,
            counts.get(&mech).copied().unwrap_or(0)
        ));
    }
    out.push_str("\n| Pass | § | Mechanism | Implementation |\n|---|---|---|---|\n");
    for s in specs {
        let mech = mechanism_of(&s.name);
        let where_str = implementation_for(&s.name).unwrap_or_else(|| {
            if mech == Mechanism::None {
                format!("declined: {}", decline_reason(&s.name))
            } else {
                "—".to_string()
            }
        });
        out.push_str(&format!(
            "| `{}` | {} | {} | {} |\n",
            s.name, s.section, mech, where_str
        ));
    }
    out
}
