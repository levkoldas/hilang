//! Complete CST (`hi_syntax::File`) → CORE (`hi_kernel::ModuleData`) bidirectional elaborator.
//!
//! Features:
//! - Attribute validation, `mutual` flattening, hygienic macro expansion (`hi_syntax::expand`)
//! - Imports & auto-opened `std::prelude` (unless `@[no_prelude]`) with `keep_reached` tree-shaking
//! - Layered forward registration (data heads, effects, type aliases, constructors, projections,
//!   classes, signatures, class laws, instances with overlap checking)
//! - Tarjan SCC topological ordering with least-fixpoint effect-row inference
//! - Bidirectional type checking with Miller pattern unification (`MetaStore`), rank-n
//!   impredicative polymorphism (`check_generalized`), row polymorphism, typeclass instance
//!   resolution (`MAX_INSTANCE_DEPTH = 16`), lawful class proofs, capabilities, sessions,
//!   handlers, interrupt handlers, and sandboxed `comptime` evaluation
//! - Quantitative multiplicity inference (`settle_inferred_mults`)
//! - Parallel verification-condition generation & discharge via `rayon`
//! - Termination measure search & `decreasing_by` proof synthesis
//! - Admission certification (`certify_admission`) ready for strict `hi_kernel::check`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use dashmap::DashMap;

use hi_base::{
    DetHashMap, DetHashSet, FastHashMap, GradeOp, IrKind, Module, Mult, NodeId, Span, det_map,
    det_set,
};
use hi_hash::Hash;
use hi_kernel::ast::{
    Binding, Case, Certificate, Clause, CompOp, Contract, CoreDiagnostic, Ctor, Decl, Field,
    Formula, Grade, KernelError, LinExpr, ModuleData, Obligation, Op, Pattern,
    PatternKind, Proof, ProofKind, Row, Term, TermKind, bool_type, builtin_type, con,
    effect_base, effect_label_name, erase_refinements, exn_label, int_type, is_builtin_type_name,
    is_int_type, is_nat_type, is_session_type, pair_type, pair_types,
    pattern_names, pi_head, prim_result_type, result_type_of, signature_of, split_label,
    subst_term, subst_term_lin, type_base, type_sort, unit_type, unwrap_computation, value_base,
    var_term,
};
use hi_kernel::data_term::{
    CtorInfo, DataInfo, check_cap_type, check_data, check_session_protocol, data_info_of,
    data_type_of, infer_authority_prim, is_unique_cap, split_recursor,
};
use hi_kernel::effects::{
    ATOMIC_ROW, check_row_bounds, grade_join, grade_seq, has_open_row, instantiate_effect,
    instance_label, latent_grade, latent_row, max_resumes, row_includes, row_instantiation,
    row_subtract, row_subst, row_union, subst_rows,
};
use hi_kernel::formula::{
    app_atom, atom_f, canon_text, is_const_lin, lin_atom, lin_const, lin_sub, parse_formula,
    parse_num, subst_formula, trivial,
};
use hi_kernel::nbe::{def_eq_in, whnf_type};
use hi_kernel::proofcheck::{ProofEnv, decl_context, theorem_goal};
use hi_kernel::qtt::check_linearity;
use hi_kernel::typecheck::{
    base_compatible, branch_join, check_coverage, infer, infer_sort, pattern_context,
    sort_of_sort, subsumes,
};
use hi_kernel::vcgen::VcGen;
use hi_kernel::{CheckHooks, Ctx, KEnv, Oracle, encode_module_data};
use hi_syntax::{
    Binder, BinderKind, Clause as SynClause, Contract as SynContract, ContractKind,
    Decl as SynDecl, DeclKind, EFFECTFUL_ARROW, Expr, ExprKind, FieldInit, File,
    Formula as SynFormula, FormulaKind as SynFormulaKind, GradeExpr, GradeKind, LitKind,
    Pattern as SynPattern, PatternKind as SynPatternKind, ProofKind as SynProofKind, Row as SynRow,
    RowKind, SessionKind, SessionType as SynSessionType, Tactic, TypeExpr, TypeKind, expand, parse,
};
use rayon::prelude::*;

use crate::attributes::{
    ATTR_INTERRUPT, ATTR_OPEN, check_attributes, format_attr, has_syntax_attr, is_foreign,
};
use crate::certify::{certify_admission_with_solver, relevant_vc_ints};
use crate::comptime::{CtEnv, CtEval};
use crate::formula_elab::{
    FormulaScope, char_literal, explicit_arity, float_prim_name, lower_formula, map_formula_apps,
};
use crate::modules::{
    Resolver, checked_import, decl_names, implicit_prelude, imported_macros, rename_decl,
    term_names,
};
use crate::prover::{DecisionMode, ProveOpts, certify, certify_with, certify_with_solver, proves};
use crate::smtlib::SolverMode;
use crate::stdlib::{PRELUDE_PATH, STD_PREFIX, load_std};
use crate::tactics::TacticProver;
use crate::termsearch::certify_termination;
use crate::unify::{InstanceGoal, MetaStore};

const MAX_INSTANCE_DEPTH: usize = 16;
const MOD_CLASS_LAW: &str = "class_law";
const MOD_INSTANCE_LAW: &str = "instance_law";
const DEFAULT_CAP_ROLE: &str = "ref";
const INTERRUPT_EFFECT: &str = "interrupt";
const INTERRUPT_OP: &str = "fire";
const INTERRUPT_ROW: &[&str] = &["sbi"];
const EFFECTFUL_ROW_LABELS: &[&str] = &["io", "state<World>"];
const CONTRACT_SOLVERS: &[&str] = &["z3", "cvc5", "both", "kernel"];

type DeclBinders = (Vec<Binding>, Vec<(String, Term, Mult)>);
type VcCertResult = Result<(hi_kernel::vcgen::Vc, Certificate, Vec<String>), KernelError>;

struct ElabSearchHooks;

impl CheckHooks for ElabSearchHooks {
    fn query_oracle(
        &self,
        goal: &str,
        hyps: &[String],
        ints: &[String],
        explain: bool,
    ) -> Result<(), KernelError> {
        if ints.is_empty() && proves(goal, hyps) {
            return Ok(());
        }
        if !explain && ints.is_empty() {
            return Err(KernelError::msg("unsettled"));
        }
        certify_with(goal, hyps, ints, Hash::ZERO, ProveOpts::with_mode(DecisionMode::Full))?;
        Ok(())
    }
}

static ELAB_HOOKS: ElabSearchHooks = ElabSearchHooks;

#[derive(Debug, Clone)]
struct InstanceInfo {
    name: String,
    class: String,
    params: Vec<Binding>,
    head: Term,
}

#[derive(Debug, Clone)]
struct ClauseScope {
    handler: String,
    params: Vec<Binding>,
    result: Term,
    answer: Term,
}

struct Elaborator {
    file: Hash,
    opts: crate::Options,
    next_id: u64,
    globals: DetHashMap<String, Term>,
    effects: DetHashMap<String, Vec<Op>>,
    own_effects: DetHashSet<String>,
    native: DetHashSet<String>,
    ctors: DetHashMap<String, Term>,
    types: DetHashMap<String, Term>,
    decls: DetHashMap<String, Decl>,
    budget: u64,
    solvers: Vec<String>,
    obligations: Vec<Obligation>,
    certs: Vec<Certificate>,
    md: ModuleData,
    aliases: DetHashMap<String, String>,
    linked: DetHashSet<String>,
    handler_ops: DetHashMap<String, DetHashSet<String>>,
    data_decls: DetHashMap<String, Decl>,
    data: DetHashMap<String, DataInfo>,
    ctor_info: DetHashMap<String, CtorInfo>,
    row_expect: Row,
    proj_decls: DetHashMap<String, Vec<Decl>>,
    methods: DetHashMap<String, String>,
    class_defaults: DetHashMap<String, DetHashMap<String, SynClause>>,
    instances: Vec<InstanceInfo>,
    instance_of: DetHashMap<usize, InstanceInfo>, // keyed by index in file.decls
    local: DetHashSet<String>,
    open: DetHashMap<String, String>,
    eager: DetHashSet<String>,
    lazy_decls: Vec<Decl>,
    metas: Option<MetaStore>,
    clause: Option<ClauseScope>,
    effect_params: DetHashMap<String, Vec<Binding>>,
    decreasing_by: DetHashMap<String, Vec<Tactic>>,
    inferred: DetHashMap<String, Vec<String>>, // fn_name -> names of inferred implicit binders
    local_defs: Vec<(String, Option<Term>, Term, Mult)>,
    stale: usize,
}

// ---------------------------------------------------------------------------
// Public Elaboration Entry Points
// ---------------------------------------------------------------------------

fn proof_notes_store() -> &'static DashMap<Hash, Vec<String>> {
    static STORE: OnceLock<DashMap<Hash, Vec<String>>> = OnceLock::new();
    STORE.get_or_init(DashMap::new)
}

/// Returns the `//!` proof notes recorded during elaboration for a CORE module hash.
pub fn proof_notes_for(module_hash: Hash) -> Vec<String> {
    proof_notes_store()
        .get(&module_hash)
        .map(|v| v.value().clone())
        .unwrap_or_default()
}

pub(crate) fn elaborate_internal(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<Module, KernelError> {
    let parsed = parse(src, file).map_err(|e| KernelError::msg(format!("syntax error: {e}")))?;
    elaborate_parsed_internal(parsed, resolve, stack, opts)
}

pub(crate) fn elaborate_with_notes_internal(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<crate::ElaboratedModule, KernelError> {
    let parsed = parse(src, file).map_err(|e| KernelError::msg(format!("syntax error: {e}")))?;
    let proof_notes = parsed.proof_notes.clone();
    let module = elaborate_parsed_internal(parsed, resolve, stack, opts)?;
    Ok(crate::ElaboratedModule {
        module,
        proof_notes,
    })
}

pub(crate) fn elaborate_staged_internal(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<Module, crate::StageError> {
    let parsed = parse(src, file)
        .map_err(|e| crate::StageError::Elaborate(KernelError::msg(format!("syntax error: {e}"))))?;
    let notes = parsed.proof_notes.clone();
    let md = elaborate_parsed_uncertified(parsed, resolve, stack, opts)
        .map_err(crate::StageError::Elaborate)?;
    let md = certify_admission_with_solver(md, opts.solver).map_err(crate::StageError::Admission)?;
    let data = encode_module_data(&md);
    let m = Module::new(IrKind::Core, data);
    if !notes.is_empty() {
        proof_notes_store().insert(m.hash, notes);
    }
    Ok(m)
}

pub(crate) fn elaborate_parsed_internal(
    f: File,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<Module, KernelError> {
    let notes = f.proof_notes.clone();
    let md = elaborate_parsed_uncertified(f, resolve, stack, opts)?;
    let md = certify_admission_with_solver(md, opts.solver)?;
    let data = encode_module_data(&md);
    let m = Module::new(IrKind::Core, data);
    if !notes.is_empty() {
        proof_notes_store().insert(m.hash, notes);
    }
    Ok(m)
}

fn elaborate_parsed_uncertified(
    mut f: File,
    resolve: Option<Resolver<'_>>,
    stack: &[String],
    opts: crate::Options,
) -> Result<ModuleData, KernelError> {
    check_attributes(&f)?;
    flatten_mutual(&mut f);
    let macros_det = imported_macros(&f, resolve)?;
    let mut macros_fast: FastHashMap<String, hi_syntax::Macro> = FastHashMap::default();
    for (k, v) in macros_det {
        macros_fast.insert(k, v);
    }
    expand(&mut f, &macros_fast).map_err(|e| KernelError::msg(format!("macro expansion: {e}")))?;

    let mut e = Elaborator {
        file: f.file_hash,
        opts,
        next_id: 0,
        globals: det_map(),
        effects: det_map(),
        own_effects: det_set(),
        native: det_set(),
        ctors: det_map(),
        types: det_map(),
        decls: det_map(),
        budget: 0,
        solvers: Vec::new(),
        obligations: Vec::new(),
        certs: Vec::new(),
        md: ModuleData {
            version: 1,
            module: f.module.clone(),
            source: f.file_hash,
            spans: f.spans.clone(),
            ..ModuleData::default()
        },
        aliases: det_map(),
        linked: det_set(),
        handler_ops: det_map(),
        data_decls: det_map(),
        data: det_map(),
        ctor_info: det_map(),
        row_expect: Row::empty(),
        proj_decls: det_map(),
        methods: det_map(),
        class_defaults: det_map(),
        instances: Vec::new(),
        instance_of: det_map(),
        local: det_set(),
        open: det_map(),
        eager: det_set(),
        lazy_decls: Vec::new(),
        metas: None,
        clause: None,
        effect_params: det_map(),
        decreasing_by: det_map(),
        inferred: det_map(),
        local_defs: Vec::new(),
        stale: 0,
    };

    e.import_all(&f, resolve, stack)?;
    e.register_all(&f)?;

    let linked_count = e.md.decls.len();
    let mut admitted: Vec<(usize, usize)> = vec![(0, 0); f.decls.len()];
    for group in elaboration_order(&f) {
        e.elab_group(&f, &group, &mut admitted)?;
    }
    e.settle_inferred_mults()?;

    // Restore source declaration order after SCC elaboration.
    let mut ordered: Vec<Decl> = e.md.decls[..linked_count].to_vec();
    for (lo, hi) in admitted {
        if hi > lo {
            ordered.extend_from_slice(&e.md.decls[lo..hi]);
        }
    }
    e.md.decls = ordered;
    e.keep_reached();

    // Update Nat subtraction types before final VC generation.
    e.refine_nat_subtractions();

    // Parallel VC generation and discharge across all declarations via rayon!
    e.verify_all_bodies_parallel()?;

    // Termination measure search & decreasing_by proof synthesis.
    certify_termination(&mut e.md, &e.decreasing_by)?;

    e.md.obligations = e.obligations;
    e.md.certificates = e.certs;

    Ok(e.md)
}

fn flatten_mutual(f: &mut File) {
    if !f.decls.iter().any(|d| d.kind == DeclKind::Mutual) {
        return;
    }
    let mut out = Vec::with_capacity(f.decls.len());
    for d in std::mem::take(&mut f.decls) {
        if d.kind == DeclKind::Mutual {
            out.extend(d.where_decls);
        } else {
            out.push(d);
        }
    }
    f.decls = out;
}

/// Tarjan SCC topological ordering (callees before callers, source order where acyclic).
fn elaboration_order(f: &File) -> Vec<Vec<usize>> {
    let mut fns: DetHashMap<&str, usize> = det_map();
    for (i, d) in f.decls.iter().enumerate() {
        if d.kind == DeclKind::Fn && (d.body.is_some() || !d.clauses.is_empty()) {
            fns.insert(d.name.as_str(), i);
        }
    }
    let prefix = format!("{}::", f.module);
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); f.decls.len()];
    for (i, d) in f.decls.iter().enumerate() {
        let mut seen = det_set();
        walk_decl_exprs(d, &mut |x| {
            if x.name.is_empty() {
                return;
            }
            let target = fns
                .get(x.name.as_str())
                .or_else(|| x.name.strip_prefix(&prefix).and_then(|s| fns.get(s)));
            if let Some(&j) = target
                && seen.insert(j)
            {
                succ[i].push(j);
            }
        });
        succ[i].sort_unstable();
    }

    let n = f.decls.len();
    let mut index = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut groups = Vec::new();
    let mut next = 1usize;

    #[allow(clippy::too_many_arguments)]
    fn visit(
        v: usize,
        succ: &[Vec<usize>],
        index: &mut [usize],
        low: &mut [usize],
        on_stack: &mut [bool],
        stack: &mut Vec<usize>,
        groups: &mut Vec<Vec<usize>>,
        next: &mut usize,
    ) {
        index[v] = *next;
        low[v] = *next;
        *next += 1;
        stack.push(v);
        on_stack[v] = true;
        for &w in &succ[v] {
            if index[w] == 0 {
                visit(w, succ, index, low, on_stack, stack, groups, next);
                low[v] = low[v].min(low[w]);
            } else if on_stack[w] {
                low[v] = low[v].min(index[w]);
            }
        }
        if low[v] != index[v] {
            return;
        }
        let mut group = Vec::new();
        while let Some(w) = stack.pop() {
            on_stack[w] = false;
            group.push(w);
            if w == v {
                break;
            }
        }
        group.sort_unstable();
        groups.push(group);
    }

    for v in 0..n {
        if index[v] == 0 {
            visit(
                v,
                &succ,
                &mut index,
                &mut low,
                &mut on_stack,
                &mut stack,
                &mut groups,
                &mut next,
            );
        }
    }
    groups
}

fn walk_decl_exprs(d: &SynDecl, visit: &mut impl FnMut(&Expr)) {
    fn walk(x: &Expr, visit: &mut impl FnMut(&Expr)) {
        visit(x);
        for c in [
            x.fn_expr.as_deref(),
            x.value.as_deref(),
            x.body.as_deref(),
            x.then_branch.as_deref(),
            x.else_branch.as_deref(),
            x.scrut.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            walk(c, visit);
        }
        for a in &x.args {
            walk(a, visit);
        }
        for c in &x.cases {
            walk(&c.body, visit);
        }
        for i in &x.inits {
            walk(&i.value, visit);
        }
    }
    if let Some(ref b) = d.body {
        walk(b, visit);
    }
    for c in &d.clauses {
        walk(&c.body, visit);
    }
    for w in &d.where_decls {
        walk_decl_exprs(w, visit);
    }
}

fn row_inferred(d: &SynDecl) -> bool {
    if d.kind != DeclKind::Fn || d.effect.is_some() {
        return false;
    }
    let mut t = d.result.as_ref();
    while let Some(inner) = t
        && inner.kind == TypeKind::Paren
    {
        t = inner.result.as_deref();
    }
    t.is_none_or(|ty| ty.kind != TypeKind::Computation)
}

// ---------------------------------------------------------------------------
// Elaborator Implementation
// ---------------------------------------------------------------------------

impl Elaborator {
    fn next_node_id(&mut self) -> NodeId {
        self.next_id += 1;
        NodeId(self.next_id)
    }

    fn node(&mut self, kind: TermKind, span: Span) -> Term {
        Term {
            id: self.next_node_id(),
            span,
            kind,
            ..Term::default()
        }
    }

    /// Builds a live `KEnv` view over the elaborator's current tables.
    fn make_kenv(&self) -> KEnv<'_> {
        let mut defs = det_map();
        let mut functions = det_map();
        let mut handlers = det_map();
        let mut decls_by_name = det_map();
        let mut decl_order = det_map();
        for (idx, d) in self.md.decls.iter().enumerate() {
            if !d.name.is_empty() {
                decl_order.insert(d.name.clone(), idx);
            }
        }
        for (name, d) in &self.decls {
            decls_by_name.insert(name.clone(), d);
            match d.kind.as_str() {
                "fn" => {
                    defs.insert(name.clone(), d);
                    functions.insert(name.clone(), d);
                }
                "handler" => {
                    handlers.insert(name.clone(), d);
                }
                _ => {}
            }
        }
        let protocols = if self.md.decls.iter().any(|d| d.kind == "protocol") {
            hi_kernel::data_term::register_protocols(&self.md)
        } else {
            det_map()
        };
        KEnv {
            file: self.file,
            globals: self.globals.clone(),
            effects: self.effects.clone(),
            ctors: self.ctors.clone(),
            protocols,
            defs,
            functions,
            handlers,
            decls_by_name,
            decl_order,
            decls_len: self.md.decls.len() + self.lazy_decls.len(),
            data: self.data.clone(),
            ctor_info: self.ctor_info.clone(),
            native: self.native.clone(),
            oracle: Oracle::with_hooks(det_map(), &ELAB_HOOKS),
            hooks: &ELAB_HOOKS,
        }
    }

    fn make_ctx_with_locals<'a>(&self, env: &'a KEnv<'a>, locals: &[(String, Term, Mult)]) -> Ctx<'a> {
        let mut ctx = Ctx::new(env);
        for (name, ty, mult) in locals {
            ctx = ctx.bind(name.clone(), Some(ty.clone()), *mult);
        }
        for (name, ty, val, mult) in &self.local_defs {
            ctx = ctx.define(name.clone(), ty.clone(), val.clone(), *mult);
        }
        ctx
    }

    fn canon(&self, name: &str) -> String {
        if !name.contains("::") {
            if let Some(q) = self.open.get(name)
                && !q.is_empty()
                && !self.local.contains(name)
                && !is_builtin_name(name)
            {
                return q.clone();
            }
            return name.to_string();
        }
        let mut best_a = "";
        let mut best_p = "";
        for (a, p) in &self.aliases {
            if (name == a.as_str()
                || name
                    .strip_prefix(a.as_str())
                    .is_some_and(|r| r.starts_with("::")))
                && a.len() > best_a.len()
            {
                best_a = a.as_str();
                best_p = p.as_str();
            }
        }
        if best_a.is_empty() {
            name.to_string()
        } else {
            format!("{best_p}{}", &name[best_a.len()..])
        }
    }

    // -----------------------------------------------------------------------
    // Imports & Prelude
    // -----------------------------------------------------------------------

    fn import_all(
        &mut self,
        f: &File,
        resolve: Option<Resolver<'_>>,
        stack: &[String],
    ) -> Result<(), KernelError> {
        let mut local = det_set();
        for d in &f.decls {
            if d.kind == DeclKind::Import || d.name.is_empty() {
                continue;
            }
            if !local.insert(d.name.clone()) {
                return Err(KernelError::type_err(
                    d.span,
                    format!("{} is declared twice", d.name),
                ));
            }
            for c in &d.ctors {
                if !local.insert(c.name.clone()) {
                    return Err(KernelError::type_err(
                        d.span,
                        format!("{} is declared twice", c.name),
                    ));
                }
            }
        }
        self.local = local.clone();
        for d in &f.decls {
            match d.kind {
                DeclKind::Structure | DeclKind::Class => {
                    self.local.insert(format!("{}.mk", d.name));
                    for fl in &d.fields {
                        self.local.insert(format!("{}.{}", d.name, fl.name));
                        if d.kind == DeclKind::Class {
                            self.local.insert(fl.name.clone());
                        }
                    }
                    for law in &d.where_decls {
                        self.local.insert(format!("{}.{}", d.name, law.name));
                    }
                }
                DeclKind::Effect => {
                    for op in &d.ops {
                        self.local.insert(op.name.clone());
                    }
                }
                _ => {}
            }
        }

        let mut next_stack = stack.to_vec();
        next_stack.push(f.module.clone());

        if implicit_prelude(f) {
            let (_, md, _) = load_std(PRELUDE_PATH, &next_stack)
                .map_err(|e| KernelError::msg(format!("the prelude: {e}")))?;
            let linked = self.link(md, PRELUDE_PATH, true)?;
            self.open_module(&linked);
        }

        for d in &f.decls {
            if d.kind != DeclKind::Import {
                continue;
            }
            if next_stack.iter().any(|s| s == &d.path) {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "import cycle: {} imports itself through {}",
                        d.path,
                        next_stack.join(" → ")
                    ),
                ));
            }
            let (md, h) = if d.path.starts_with(STD_PREFIX) {
                let (_, md, h) = load_std(&d.path, &next_stack)
                    .map_err(|e| KernelError::msg(format!("import {}: {e}", d.path)))?;
                (md, h)
            } else {
                let res = resolve.ok_or_else(|| {
                    KernelError::type_err(
                        d.span,
                        format!("import {}: no module resolver is configured", d.path),
                    )
                })?;
                let src = res(&d.path).map_err(|e| {
                    KernelError::type_err(d.span, format!("import {}: {e}", d.path))
                })?;
                let h = Hash::bytes(&src);
                let md = checked_import(&src, h, resolve, &next_stack, self.opts)
                    .map_err(|e| KernelError::msg(format!("import {}: {e}", d.path)))?;
                (md, h)
            };
            if !d.hash.is_empty() && d.hash != h.to_hex() {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "import {}: source hash {h} does not match the pinned {}",
                        d.path, d.hash
                    ),
                ));
            }
            if md.module != d.path {
                return Err(KernelError::type_err(
                    d.span,
                    format!("import {} resolved to module {}", d.path, md.module),
                ));
            }
            let alias = if d.alias.is_empty() {
                d.path.clone()
            } else {
                d.alias.clone()
            };
            if self.aliases.contains_key(&alias) || local.contains(&alias) {
                return Err(KernelError::type_err(
                    d.span,
                    format!("import alias {alias} collides with another name"),
                ));
            }
            self.aliases.insert(alias, d.path.clone());
            let linked = self.link(md, &d.path, false)?;
            if has_syntax_attr(&d.attributes, ATTR_OPEN) {
                self.open_module(&linked);
            }
        }
        Ok(())
    }

    fn open_module(&mut self, linked: &[Decl]) {
        let mut add = |qualified: &str| {
            let Some(pos) = qualified.rfind("::") else {
                return;
            };
            let short = &qualified[pos + 2..];
            if let Some(prev) = self.open.get(short) {
                if prev != qualified {
                    self.open.insert(short.to_string(), String::new());
                }
            } else {
                self.open.insert(short.to_string(), qualified.to_string());
            }
        };
        for d in linked {
            if !d.name.contains("::") {
                continue;
            }
            add(&d.name);
            for c in &d.ctors {
                add(&c.name);
            }
            if d.kind == "data" && d.has_modifier("class") {
                let mk_name = format!("{}.mk", d.name);
                if let Some(ci) = self.ctor_info.get(&mk_name).cloned()
                    && let Some(pos) = d.name.rfind("::")
                {
                    let prefix = &d.name[..pos + 2];
                    for f in &ci.fields {
                        if !f.instance {
                            add(&format!("{prefix}{}", f.name));
                        }
                    }
                }
            }
        }
    }

    fn link(&mut self, md: ModuleData, path: &str, lazy: bool) -> Result<Vec<Decl>, KernelError> {
        let mut ren: DetHashMap<String, String> = det_map();
        for d in &md.decls {
            if d.name.is_empty() || d.name.contains("::") {
                continue;
            }
            if matches!(
                d.kind.as_str(),
                "fn" | "theorem" | "lemma" | "data" | "type" | "handler"
            ) {
                ren.insert(d.name.clone(), format!("{path}::{}", d.name));
            }
            for c in &d.ctors {
                ren.insert(c.name.clone(), format!("{path}::{}", c.name));
            }
        }
        let mut out = Vec::new();
        for orig in &md.decls {
            if orig.kind == "import" {
                continue;
            }
            let d = rename_decl(orig.clone(), &ren);
            out.push(d.clone());
            let key = format!("{}\0{}", d.name, d.kind);
            if self.linked.contains(&key) {
                if !lazy {
                    self.eager.insert(key);
                }
                continue;
            }
            match d.kind.as_str() {
                "effect" => {
                    if self.effects.contains_key(&d.name) {
                        return Err(KernelError::msg(format!(
                            "imported effect {} clashes with an existing effect",
                            d.name
                        )));
                    }
                    self.effects.insert(d.name.clone(), d.ops.clone());
                    self.effect_params.insert(d.name.clone(), d.params.clone());
                    if d.has_attr("native") {
                        self.native.insert(d.name.clone());
                    }
                    self.globals.insert(
                        d.name.clone(),
                        Term {
                            kind: TermKind::Type,
                            name: "effect".to_string(),
                            ..Term::default()
                        },
                    );
                }
                "data" => {
                    self.register_data_decl_into_tables(&d)?;
                    self.data_decls.insert(d.name.clone(), d.clone());
                }
                "type" => {
                    if let Some(r) = d.result.as_deref() {
                        self.types.insert(d.name.clone(), r.clone());
                        self.globals.insert(d.name.clone(), r.clone());
                    }
                }
                "protocol" => {
                    self.globals.insert(
                        d.name.clone(),
                        Term {
                            kind: TermKind::Sess,
                            name: d.name.clone(),
                            ..Term::default()
                        },
                    );
                }
                "handler" => {
                    self.globals.insert(d.name.clone(), con("Handler"));
                    let ops: DetHashSet<String> =
                        d.clauses.iter().map(|c| c.name.clone()).collect();
                    self.handler_ops.insert(d.name.clone(), ops);
                }
                _ => {
                    self.globals.insert(d.name.clone(), signature_of(&d));
                }
            }
            self.linked.insert(key.clone());
            self.decls.insert(d.name.clone(), d.clone());
            if lazy {
                self.lazy_decls.push(d);
            } else {
                self.eager.insert(key);
                self.md.decls.push(d);
            }
        }
        self.register_recursors();
        self.register_linked_structures(&md, &ren)?;
        Ok(out)
    }

    fn register_data_decl_into_tables(&mut self, d: &Decl) -> Result<(), KernelError> {
        let order = self.data.len();
        let (info, ctors) = data_info_of(d, order)?;
        self.globals.insert(d.name.clone(), data_type_of(&info));
        self.data.insert(d.name.clone(), info);
        for c in &d.ctors {
            if let Some(ty) = c.ty.as_deref() {
                self.ctors.insert(c.name.clone(), ty.clone());
                self.globals.insert(c.name.clone(), ty.clone());
            }
            if let Some(ci) = ctors.get(&c.name) {
                self.ctor_info.insert(c.name.clone(), ci.clone());
            }
        }
        Ok(())
    }

    fn register_recursors(&mut self) {
        let mut data_decls: Vec<(usize, Decl)> = self
            .data_decls
            .iter()
            .map(|(name, d)| {
                let order = self.data.get(name).map_or(usize::MAX, |info| info.order);
                (order, d.clone())
            })
            .collect();
        data_decls.sort_by(|(oa, da), (ob, db)| oa.cmp(ob).then_with(|| da.name.cmp(&db.name)));
        let mut decls: Vec<Decl> = data_decls.into_iter().map(|(_, d)| d).collect();
        for d in self.decls.values() {
            if d.kind != "data" {
                decls.push(d.clone());
            }
        }
        let tmp_md = ModuleData {
            version: 1,
            decls,
            ..ModuleData::default()
        };
        let env = KEnv::build(&tmp_md, det_map(), &hi_kernel::ReplayOnlyHooks);
        for (name, ty) in env.globals {
            if split_recursor(&name).is_some() {
                self.globals.insert(name, ty);
            }
        }
    }

    fn register_linked_structures(
        &mut self,
        md: &ModuleData,
        ren: &DetHashMap<String, String>,
    ) -> Result<(), KernelError> {
        for orig in &md.decls {
            let name = ren.get(&orig.name).cloned().unwrap_or_else(|| orig.name.clone());
            if orig.kind == "data" && orig.has_modifier("class") {
                let mk_name = format!("{name}.mk");
                if let Some(ci) = self.ctor_info.get(&mk_name).cloned() {
                    let prefix = name
                        .rfind("::")
                        .map_or("", |pos| &name[..pos + 2]);
                    for f in &ci.fields {
                        if !f.instance {
                            self.methods
                                .insert(format!("{prefix}{}", f.name), format!("{name}.{}", f.name));
                        }
                    }
                }
            } else if orig.kind == "fn" && orig.has_modifier("instance") {
                let Some(d) = self.decls.get(&name).cloned() else {
                    continue;
                };
                let Some(head_ty) = d.result.as_deref() else {
                    continue;
                };
                let (info_name, st) = {
                    let env = self.make_kenv();
                    let ctx = Ctx::new(&env);
                    let Some((info, _, st)) = self.structure_of(&ctx, head_ty) else {
                        return Err(KernelError::msg(format!(
                            "imported instance {name} does not build a class"
                        )));
                    };
                    if !info.class {
                        return Err(KernelError::msg(format!(
                            "imported instance {name} does not build a class"
                        )));
                    }
                    (info.name.clone(), st)
                };
                let inst = InstanceInfo {
                    name: name.clone(),
                    class: info_name,
                    params: d.params,
                    head: st,
                };
                for other in &self.instances {
                    if other.class == inst.class && other.name != inst.name
                        && let Some(common) = instances_overlap(other, &inst)
                    {
                        return Err(KernelError::msg(format!(
                            "imported instance {name} overlaps instance {}: both provide {common}",
                            other.name
                        )));
                    }
                }
                if !self.instances.iter().any(|o| o.name == inst.name) {
                    self.instances.push(inst);
                }
            }
        }
        Ok(())
    }

    fn keep_reached(&mut self) {
        if self.lazy_decls.is_empty() {
            return;
        }
        let mut by_name: DetHashMap<String, Vec<usize>> = det_map();
        let mut note = |name: String, i: usize| {
            by_name.entry(name).or_default().push(i);
        };
        for (i, d) in self.lazy_decls.iter().enumerate() {
            note(d.name.clone(), i);
            for c in &d.ctors {
                note(c.name.clone(), i);
            }
            for op in &d.ops {
                note(op.name.clone(), i);
                note(format!("{}.{}", d.name, op.name), i);
            }
            if d.kind == "fn"
                && let Some((info, _, _)) = self.projection_of(&d.name)
            {
                note(info.name.clone(), i);
            }
        }

        let mut keep = vec![false; self.lazy_decls.len()];
        let mut work = Vec::new();
        for (i, d) in self.lazy_decls.iter().enumerate() {
            let key = format!("{}\0{}", d.name, d.kind);
            if self.eager.contains(&key) && !keep[i] {
                keep[i] = true;
                work.push(i);
            }
        }
        for d in &self.md.decls {
            let mut names = det_set();
            decl_names(d, &mut names);
            for n in names {
                if let Some(idxs) = by_name.get(&n) {
                    for &i in idxs {
                        if !keep[i] {
                            keep[i] = true;
                            work.push(i);
                        }
                    }
                }
            }
        }
        let drain = |work: &mut Vec<usize>, keep: &mut [bool], lazy: &[Decl]| {
            while let Some(i) = work.pop() {
                let mut names = det_set();
                decl_names(&lazy[i], &mut names);
                for n in names {
                    if let Some(idxs) = by_name.get(&n) {
                        for &j in idxs {
                            if !keep[j] {
                                keep[j] = true;
                                work.push(j);
                            }
                        }
                    }
                }
            }
        };
        drain(&mut work, &mut keep, &self.lazy_decls);

        let own: DetHashSet<String> = self.md.decls.iter().map(|d| d.name.clone()).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (i, d) in self.lazy_decls.iter().enumerate() {
                if keep[i] || d.law_lhs.is_none() {
                    continue;
                }
                let mut names = det_set();
                term_names(d.law_lhs.as_deref().unwrap(), &mut names);
                let usable = names.iter().all(|n| {
                    if let Some(idxs) = by_name.get(n) {
                        own.contains(n) || idxs.iter().any(|&j| keep[j])
                    } else {
                        true
                    }
                });
                if usable {
                    keep[i] = true;
                    changed = true;
                    work.push(i);
                    drain(&mut work, &mut keep, &self.lazy_decls);
                }
            }
        }

        let mut kept: Vec<Decl> = self
            .lazy_decls
            .drain(..)
            .enumerate()
            .filter(|(i, _)| keep[*i])
            .map(|(_, d)| d)
            .collect();
        kept.append(&mut self.md.decls);
        self.md.decls = kept;
    }

    // -----------------------------------------------------------------------
    // Layered Registration (`register_all`)
    // -----------------------------------------------------------------------

    fn register_all(&mut self, f: &File) -> Result<(), KernelError> {
        let mut data_syn: Vec<SynDecl> = Vec::new();
        let mut struct_indices: Vec<usize> = Vec::new();
        for (i, d) in f.decls.iter().enumerate() {
            match d.kind {
                DeclKind::Data => data_syn.push(d.clone()),
                DeclKind::Structure | DeclKind::Class => {
                    data_syn.push(self.structure_data(d)?);
                    struct_indices.push(i);
                }
                _ => {}
            }
        }
        self.register_data_heads(&data_syn)?;

        for d in &f.decls {
            if d.kind == DeclKind::Effect {
                self.declare_effect(d)?;
            }
        }

        for d in &f.decls {
            if d.kind == DeclKind::Type {
                let ty = self.elab_type(d.result.as_ref(), &[], &det_set())?;
                if let Some(t) = ty {
                    self.types.insert(d.name.clone(), t.clone());
                    self.globals.insert(d.name.clone(), t);
                }
            }
        }

        self.register_data_ctors(&data_syn)?;

        for &idx in &struct_indices {
            let sd = &f.decls[idx];
            let projs = self.build_projections(&sd.name)?;
            self.proj_decls.insert(sd.name.clone(), projs);
            if sd.kind == DeclKind::Class {
                self.register_class(sd)?;
            }
        }

        for d in &f.decls {
            match d.kind {
                DeclKind::Effect => self.elab_effect_ops(d)?,
                DeclKind::Fn | DeclKind::Theorem | DeclKind::Lemma => {
                    let sig = self.signature(d)?;
                    self.globals.insert(d.name.clone(), sig);
                }
                DeclKind::Protocol => {
                    self.globals.insert(
                        d.name.clone(),
                        Term {
                            kind: TermKind::Sess,
                            name: d.name.clone(),
                            ..Term::default()
                        },
                    );
                }
                DeclKind::Handler => {
                    if !is_interrupt_handler(d) {
                        self.register_handler(d);
                    }
                }
                DeclKind::Measure => {
                    if let Some(ty) = self.elab_type(d.result.as_ref(), &[], &det_set())? {
                        self.globals.insert(d.name.clone(), ty);
                    }
                }
                _ => {}
            }
        }

        for &idx in &struct_indices {
            let sd = &f.decls[idx];
            if sd.kind == DeclKind::Class {
                self.register_laws(sd)?;
            }
        }

        for (i, d) in f.decls.iter().enumerate() {
            if d.kind == DeclKind::Instance {
                self.register_instance(i, d)?;
            }
        }
        Ok(())
    }

    fn register_data_heads(&mut self, decls: &[SynDecl]) -> Result<(), KernelError> {
        for d in decls {
            let mut locals = Vec::new();
            let mut tele = Vec::new();
            for sb in &d.binders {
                let mut b = self.elab_binder(sb, &locals, &det_set())?;
                let bt = b.ty.as_deref().cloned().ok_or_else(|| {
                    KernelError::type_err(
                        b.span,
                        format!("telescope binder {} of {} needs a type", b.name, d.name),
                    )
                })?;
                b.implicit = false;
                locals.push((b.name.clone(), bt, Mult::Erased));
                tele.push(b);
            }
            let sort = if let Some(ref res) = d.result {
                let s = self.elab_type(Some(res), &locals, &det_set())?.unwrap();
                if sort_of_sort(&s).is_err() {
                    return Err(KernelError::type_err(
                        d.span,
                        format!(
                            "data {} : {s}: the type of a data declaration must be a universe",
                            d.name
                        ),
                    ));
                }
                Some(s)
            } else {
                None
            };
            let decl = Decl {
                kind: "data".to_string(),
                name: d.name.clone(),
                params: tele.clone(),
                result: sort.clone().map(Box::new),
                span: d.span,
                modifiers: d.modifiers.clone(),
                ..Decl::default()
            };
            let info_stub = DataInfo {
                name: d.name.clone(),
                tele,
                params: Vec::new(),
                indices: Vec::new(),
                sort: sort.unwrap_or_else(|| type_sort(0)),
                ctors: Vec::new(),
                structure: false,
                class: false,
                laws: Vec::new(),
                order: self.data.len(),
            };
            self.data_decls.insert(d.name.clone(), decl);
            self.globals.insert(d.name.clone(), data_type_of(&info_stub));
        }
        Ok(())
    }

    fn register_data_ctors(&mut self, decls: &[SynDecl]) -> Result<(), KernelError> {
        for d in decls {
            let mut decl = self.data_decls[&d.name].clone();
            let locals: Vec<(String, Term, Mult)> = decl
                .params
                .iter()
                .map(|b| {
                    (
                        b.name.clone(),
                        b.ty.as_deref().cloned().unwrap_or_else(|| type_sort(0)),
                        Mult::Erased,
                    )
                })
                .collect();
            let mut raws = Vec::with_capacity(d.ctors.len());
            for c in &d.ctors {
                let raw = self
                    .elab_type(Some(&c.ty), &locals, &det_set())?
                    .unwrap_or_else(unit_type);
                raws.push(raw);
            }
            let results: Vec<Term> = raws.iter().map(ctor_result).collect();
            let (param_idxs, _) = classify_telescope(&decl.params, &results);
            for (i, c) in d.ctors.iter().enumerate() {
                let cty = abstract_ctor(&raws[i], &decl.params, &param_idxs);
                decl.ctors.push(Ctor {
                    name: c.name.clone(),
                    ty: Some(Box::new(cty)),
                    span: c.span,
                });
            }
            if decl.result.is_none() {
                let mut level = 0u32;
                if let Ok((info, ctors)) = data_info_of(&decl, self.data.len()) {
                    let env = self.make_kenv();
                    for cn in &info.ctors {
                        if let Some(ci) = ctors.get(cn) {
                            let mut ck = Ctx::new(&env);
                            for b in ci.params.iter().chain(&ci.locals) {
                                ck = ck.bind(b.name.clone(), b.ty.as_deref().cloned(), Mult::Erased);
                            }
                            for f in &ci.fields {
                                if let Some(ft) = f.ty.as_deref() {
                                    if let Ok(s) = infer_sort(&ck, ft)
                                        && !s.prop
                                        && !s.sprop
                                    {
                                        level = level.max(s.level);
                                    }
                                    ck = ck.bind(f.name.clone(), Some(ft.clone()), f.mult);
                                }
                            }
                        }
                    }
                }
                decl.result = Some(Box::new(type_sort(level)));
            }
            self.register_data_decl_into_tables(&decl)?;
            self.data_decls.insert(d.name.clone(), decl);
        }
        self.register_recursors();
        Ok(())
    }

    // -----------------------------------------------------------------------
    // SCC Elaboration & Multiplicity Settling
    // -----------------------------------------------------------------------

    fn elab_group(
        &mut self,
        f: &File,
        group: &[usize],
        admitted: &mut [(usize, usize)],
    ) -> Result<(), KernelError> {
        let saved_decls = self.md.decls.len();
        let saved_diags = self.md.diagnostics.len();
        let mut assumed: DetHashMap<String, Row> = det_map();
        loop {
            for &i in group {
                let start = self.md.decls.len();
                self.elab_source_decl(i, &f.decls[i])?;
                admitted[i] = (start, self.md.decls.len());
            }
            if group.len() == 1 {
                return Ok(());
            }
            let mut grew = false;
            for &i in group {
                let sd = &f.decls[i];
                if row_inferred(sd)
                    && let Some(d) = self.decls.get(&sd.name)
                {
                    let prev = assumed.get(&sd.name).cloned().unwrap_or_else(Row::empty);
                    if !row_includes(&prev, &d.effect) {
                        assumed.insert(sd.name.clone(), row_union(&prev, &d.effect));
                        grew = true;
                    }
                }
            }
            if !grew {
                return Ok(());
            }
            self.md.decls.truncate(saved_decls);
            self.md.diagnostics.truncate(saved_diags);
        }
    }

    fn elab_source_decl(&mut self, idx: usize, sd: &SynDecl) -> Result<(), KernelError> {
        let decl_name = self
            .instance_of
            .get(&idx)
            .map_or_else(|| sd.name.clone(), |inst| inst.name.clone());
        let decls = self
            .elab_decls(idx, sd)
            .map_err(|e| KernelError::in_decl(&decl_name, e))?;
        for mut core_decl in decls {
            let cname = core_decl.name.clone();
            self.settle_usage(&mut core_decl)
                .map_err(|e| KernelError::in_decl(&cname, e))?;
            self.admit(core_decl)
                .map_err(|e| KernelError::in_decl(&cname, e))?;
        }
        if sd.kind == DeclKind::Instance {
            self.elab_instance_laws(idx, sd)
                .map_err(|e| KernelError::in_decl(&decl_name, e))?;
        }
        Ok(())
    }

    fn elab_decls(&mut self, idx: usize, sd: &SynDecl) -> Result<Vec<Decl>, KernelError> {
        match sd.kind {
            DeclKind::Structure | DeclKind::Class => {
                let dd = self.structure_data(sd)?;
                let mut d = self.elab_decl(&dd)?;
                let mut out = vec![d.clone()];
                if let Some(projs) = self.proj_decls.get(&sd.name) {
                    out.extend(projs.clone());
                }
                if sd.kind == DeclKind::Class {
                    out.extend(self.elab_defaults(sd)?);
                    let law_decls = self.class_law_decls(&mut d);
                    out[0] = d;
                    out.extend(law_decls);
                }
                Ok(out)
            }
            DeclKind::Instance => self.elab_instance(idx, sd),
            _ => Ok(vec![self.elab_decl(sd)?]),
        }
    }

    fn admit(&mut self, core_decl: Decl) -> Result<(), KernelError> {
        if core_decl.body.is_some() {
            let diags = {
                let env = self.make_kenv();
                let ctx = Ctx::new(&env);
                check_coverage(&ctx, &core_decl)?
            };
            self.md.diagnostics.extend(diags);
        }
        if !core_decl.name.is_empty() {
            if core_decl.kind == "fn" && core_decl.body.is_some() {
                self.globals
                    .insert(core_decl.name.clone(), signature_of(&core_decl));
            }
            self.decls.insert(core_decl.name.clone(), core_decl.clone());
        }
        self.md.decls.push(core_decl);
        Ok(())
    }

    fn settle_usage(&mut self, d: &mut Decl) -> Result<(), KernelError> {
        if d.body.is_none() {
            return Ok(());
        }
        let Some(open) = self.inferred.get(&d.name).cloned() else {
            let env = self.make_kenv();
            return check_linearity(&env, d);
        };
        self.globals.insert(d.name.clone(), signature_of(d));
        let changed = self.infer_mults(d, &open)?;
        if changed {
            self.globals.insert(d.name.clone(), signature_of(d));
            self.stale = self.md.decls.len();
        }
        Ok(())
    }

    fn infer_mults(&self, d: &mut Decl, open: &[String]) -> Result<bool, KernelError> {
        let mut changed = false;
        let mut last_err_msg = String::new();
        let mut last_flipped: Option<usize> = None;
        loop {
            let env = self.make_kenv();
            match check_linearity(&env, d) {
                Ok(()) => return Ok(changed),
                Err(err) => {
                    let msg = err.to_string();
                    if msg == last_err_msg {
                        if let Some(idx) = last_flipped {
                            d.params[idx].mult = Mult::Erased;
                        }
                        return Err(err);
                    }
                    // Look for erased-variable usage diagnostic naming one of `open`.
                    let candidate = open.iter().find_map(|name| {
                        let pat1 = format!("erased variable {name} ");
                        let pat2 = format!("erased variable `{name}`");
                        let pat3 = format!(" {name} is erased");
                        if msg.contains(&pat1) || msg.contains(&pat2) || msg.contains(&pat3) {
                            d.params
                                .iter()
                                .position(|b| b.name == *name && b.mult == Mult::Erased)
                        } else {
                            None
                        }
                    });
                    if let Some(idx) = candidate {
                        d.params[idx].mult = Mult::Unrestricted;
                        last_flipped = Some(idx);
                        last_err_msg = msg;
                        changed = true;
                    } else {
                        return Err(err);
                    }
                }
            }
        }
    }

    fn settle_inferred_mults(&mut self) -> Result<(), KernelError> {
        if self.stale == 0 {
            return Ok(());
        }
        loop {
            let mut any_changed = false;
            for i in 0..self.md.decls.len() {
                let dname = self.md.decls[i].name.clone();
                let Some(open) = self.inferred.get(&dname).cloned() else {
                    continue;
                };
                if self.md.decls[i].body.is_none() {
                    continue;
                }
                let mut d = self.md.decls[i].clone();
                let c = self
                    .infer_mults(&mut d, &open)
                    .map_err(|e| KernelError::in_decl(&dname, e))?;
                if c {
                    self.globals.insert(d.name.clone(), signature_of(&d));
                    self.decls.insert(d.name.clone(), d.clone());
                    self.md.decls[i] = d;
                    any_changed = true;
                    self.stale = self.md.decls.len();
                }
            }
            if !any_changed {
                break;
            }
        }
        let env = self.make_kenv();
        for i in 0..self.stale.min(self.md.decls.len()) {
            let d = &self.md.decls[i];
            if d.body.is_some() && !self.inferred.contains_key(&d.name) {
                check_linearity(&env, d).map_err(|e| KernelError::in_decl(&d.name, e))?;
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Declaration Elaboration
    // -----------------------------------------------------------------------

    fn signature(&mut self, d: &SynDecl) -> Result<Term, KernelError> {
        let (binds, locals) = self.decl_binders(d)?;
        let mut result = self
            .elab_type(d.result.as_ref(), &locals, &det_set())?
            .unwrap_or_else(unit_type);
        let is_thm = matches!(d.kind, DeclKind::Theorem | DeclKind::Lemma);
        let mut row = self.elab_row_or_empty(d.effect.as_ref());
        if d.effect.is_none() && result.kind == TermKind::Computation {
            row = result.effect.clone();
        }
        let grade = self.elab_grade_or_zero(d.grade.as_ref());
        for i in (0..binds.len()).rev() {
            let mut pi = self.node(TermKind::Pi, binds[i].span);
            pi.binds = vec![binds[i].clone()];
            pi.args = vec![result];
            if !is_thm && i == binds.len() - 1 {
                pi.effect = row.clone();
                pi.grade = grade.clone();
            }
            pi.ty = Some(Box::new(type_sort(0)));
            result = pi;
        }
        if binds.is_empty() && !is_thm {
            result.effect = row;
            result.grade = grade;
        }
        Ok(result)
    }

    fn decl_binders(&mut self, sd: &SynDecl) -> Result<DeclBinders, KernelError> {
        let mut binds = Vec::new();
        let mut locals: Vec<(String, Term, Mult)> = Vec::new();
        if matches!(
            sd.kind,
            DeclKind::Fn | DeclKind::Theorem | DeclKind::Lemma | DeclKind::Instance
        ) {
            let names: Vec<String> = sd.binders.iter().map(|b| b.name.clone()).collect();
            let mut types: Vec<&TypeExpr> =
                sd.binders.iter().filter_map(|b| b.ty.as_ref()).collect();
            if let Some(ref res) = sd.result {
                types.push(res);
            }
            for mut b in self.auto_implicits(&locals, &names, &types) {
                b.span = sd.span;
                let bt = b.ty.as_deref().cloned().unwrap_or_else(|| type_sort(0));
                locals.push((b.name.clone(), bt, b.mult));
                binds.push(b);
            }
        }
        let is_fn = sd.kind == DeclKind::Fn;
        let mut open_names = Vec::new();
        for sb in &sd.binders {
            let mut b = self.elab_binder(sb, &locals, &det_set())?;
            let mut sort_erased = false;
            if b.implicit
                && let Some(bt) = b.ty.as_deref()
                && let Ok(s) = sort_of_sort(bt)
            {
                let _ = s;
                b.mult = Mult::Erased;
                sort_erased = true;
            }
            if is_fn
                && !sort_erased
                && sb.kind == BinderKind::Implicit
                && !sb.mult_given
                && sb.ty.as_ref().is_none_or(|t| t.kind != TypeKind::Mult)
            {
                b.mult = Mult::Erased;
                open_names.push(b.name.clone());
            }
            let bt = b.ty.as_deref().cloned().unwrap_or_else(unit_type);
            locals.push((b.name.clone(), bt, b.mult));
            binds.push(b);
        }
        if is_fn {
            if !open_names.is_empty() {
                self.inferred.insert(sd.name.clone(), open_names);
            } else {
                self.inferred.remove(&sd.name);
            }
        }
        Ok((binds, locals))
    }

    fn elab_decl(&mut self, sd: &SynDecl) -> Result<Decl, KernelError> {
        let mut d = Decl {
            kind: sd.kind.as_str().to_string(),
            name: sd.name.clone(),
            span: sd.span,
            modifiers: sd.modifiers.clone(),
            ..Decl::default()
        };
        self.solvers.clear();
        for c in &sd.contracts {
            match c.kind {
                ContractKind::ProofBudget => {
                    d.proof_budget = c.text.parse::<u64>().unwrap_or(0);
                }
                ContractKind::Solver => {
                    self.solvers = if c.text == "both" {
                        vec!["z3".to_string(), "cvc5".to_string()]
                    } else {
                        vec![c.text.clone()]
                    };
                }
                _ => {}
            }
        }
        self.budget = d.proof_budget;
        self.row_expect = Row::empty();
        for a in &sd.attributes {
            for arg in &a.args {
                d.attributes.push(format_attr(&arg.name, &arg.values));
            }
        }
        let (params, locals) = self.decl_binders(sd)?;
        d.params = params;
        let result = self.elab_type(sd.result.as_ref(), &locals, &det_set())?;
        d.result = result.clone().map(Box::new);
        d.effect = self.elab_row_or_empty(sd.effect.as_ref());
        d.grade = self.elab_grade_or_zero(sd.grade.as_ref());
        for c in &sd.contracts {
            let cc = self.elab_contract(c, &locals, result.as_ref())?;
            d.contracts.push(cc);
        }

        match sd.kind {
            DeclKind::Import => {
                d.kind = "import".to_string();
            }
            DeclKind::Effect => {
                d.kind = "effect".to_string();
                d.ops = self.effects.get(&sd.name).cloned().unwrap_or_default();
            }
            DeclKind::Data => {
                let dd = self.data_decls[&sd.name].clone();
                d.kind = "data".to_string();
                d.params = dd.params;
                d.result = dd.result;
                d.ctors = dd.ctors;
                let env = self.make_kenv();
                let ctx = Ctx::new(&env);
                check_data(&ctx, &d)?;
            }
            DeclKind::Protocol => {
                d.kind = "protocol".to_string();
                for f in &sd.fields {
                    let sess = f.session.as_ref().ok_or_else(|| {
                        KernelError::type_err(
                            f.span,
                            format!("protocol role {} needs a session type", f.name),
                        )
                    })?;
                    let s_term = self.elab_session_to_term(sess, &locals, &det_set())?;
                    d.fields.push(Field {
                        name: f.name.clone(),
                        ty: Some(Box::new(s_term)),
                        span: f.span,
                    });
                }
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, &locals);
                check_session_protocol(&ctx, &d)?;
            }
            DeclKind::Handler => {
                if is_interrupt_handler(sd) {
                    self.elab_interrupt_handler(&mut d, sd, &locals)?;
                } else {
                    d.kind = "handler".to_string();
                    self.elab_handler_clauses(&mut d, sd, &locals)?;
                }
            }
            DeclKind::Theorem | DeclKind::Lemma => {
                self.elab_theorem(&mut d, &locals, sd)?;
            }
            _ => {
                if let Some(ref body_expr) = sd.body {
                    self.row_expect = d.effect.clone();
                    if sd.effect.is_none()
                        && let Some(r) = d.result.as_deref()
                        && r.kind == TermKind::Computation
                    {
                        self.row_expect = r.effect.clone();
                    }
                    let body = self.check_expr(&locals, body_expr, d.result.as_deref())?;
                    if d.result.is_none() {
                        d.result = body.ty.clone();
                    }
                    let mut declared = sd.effect.is_some();
                    let mut graded = sd.grade.is_some();
                    if !graded
                        && let Some(r) = d.result.as_deref()
                        && r.kind == TermKind::GradeAnn
                    {
                        d.grade = r.grade.clone();
                        graded = true;
                    }
                    if !declared
                        && let Some(r) = d.result.as_deref()
                        && r.kind == TermKind::Computation
                    {
                        d.effect = r.effect.clone();
                        declared = true;
                    }
                    if !declared {
                        d.effect = body.effect.clone();
                    }
                    if !row_includes(&d.effect, &body.effect) {
                        return Err(KernelError::type_err(
                            sd.span,
                            format!(
                                "core: subeffecting failed: {} is not included in {}",
                                body.effect, d.effect
                            ),
                        ));
                    }
                    if !graded {
                        d.grade = body.grade.clone();
                    }
                    d.body = Some(Box::new(body));
                } else if sd.effect.is_none()
                    && let Some(r) = d.result.as_deref()
                    && r.kind == TermKind::Computation
                {
                    d.effect = r.effect.clone();
                }
            }
        }

        self.elab_contracts(&mut d, sd)?;
        Ok(d)
    }

    fn elab_contracts(&mut self, d: &mut Decl, sd: &SynDecl) -> Result<(), KernelError> {
        let mut metric_kind = String::new();
        let mut metric_term: Option<Term> = None;
        for (i, c) in d.contracts.iter().enumerate() {
            match c.kind.as_str() {
                "ensures" => {
                    if d.body.is_none() && is_foreign(d) {
                        return Err(KernelError::type_err(
                            c.span,
                            format!(
                                "foreign function {}: an ensures clause would be an unchecked assumption about C code",
                                d.name
                            ),
                        ));
                    }
                    if d.body.is_none() {
                        return Err(KernelError::type_err(
                            c.span,
                            "ensures needs a body to verify it against",
                        ));
                    }
                }
                "decreases" | "termination_by" => {
                    if let Some(ref prev) = metric_term {
                        if let Some(cur) = c.term.as_deref()
                            && prev.to_string() != cur.to_string()
                        {
                            return Err(KernelError::type_err(
                                c.span,
                                format!("{} {cur} conflicts with {metric_kind} {prev}", c.kind),
                            ));
                        }
                        continue;
                    }
                    metric_kind = c.kind.clone();
                    metric_term = c.term.as_deref().cloned();
                    d.metric = c.term.clone();
                }
                "decreasing_by" => {
                    if self.decreasing_by.contains_key(&d.name) {
                        return Err(KernelError::type_err(
                            c.span,
                            format!("{} has more than one decreasing_by", d.name),
                        ));
                    }
                    self.decreasing_by
                        .insert(d.name.clone(), sd.contracts[i].tactics.clone());
                }
                "proof_budget" => {
                    if c.text.parse::<u64>().is_err() {
                        return Err(KernelError::type_err(
                            c.span,
                            format!("proof_budget takes a natural number, not {:?}", c.text),
                        ));
                    }
                }
                "solver" => {
                    if !CONTRACT_SOLVERS.contains(&c.text.as_str()) {
                        return Err(KernelError::type_err(
                            c.span,
                            format!("solver {:?} is not one of {:?}", c.text, CONTRACT_SOLVERS),
                        ));
                    }
                    if !d.solver.is_empty() {
                        return Err(KernelError::type_err(
                            c.span,
                            format!("{} has more than one solver contract", d.name),
                        ));
                    }
                    d.solver = c.text.clone();
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn elab_contract(
        &mut self,
        c: &SynContract,
        locals: &[(String, Term, Mult)],
        result: Option<&Term>,
    ) -> Result<Contract, KernelError> {
        let mut out = Contract {
            kind: c.kind.as_str().to_string(),
            text: c.text.clone(),
            span: c.span,
            values: c.values.clone(),
            ..Contract::default()
        };
        if c.kind == ContractKind::Flow {
            let (src, sl, sink, kl) = parse_flow_clause(&c.text)
                .map_err(|e| KernelError::type_err(c.span, e.to_string()))?;
            out.values = vec![src, sl, sink, kl];
            return Ok(out);
        }
        if let Some(ref pred) = c.pred {
            let mut bound = det_map();
            if let Some(r) = result {
                bound.insert("result".to_string(), r.clone());
            }
            let f = self.lower_scoped(pred, locals, &bound)?;
            out.text = crate::formula_elab::format_syn_formula(pred);
            out.formula = Some(f);
        }
        if let Some(ref term_e) = c.term {
            let t = self.check_expr(locals, term_e, None)?;
            out.term = Some(Box::new(t));
        }
        if let Some(ref g) = c.grade {
            out.grade = Some(self.elab_grade(g));
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Types, Binders, Rows, Grades, Capabilities, Sessions
    // -----------------------------------------------------------------------

    fn elab_binder(
        &mut self,
        b: &Binder,
        locals: &[(String, Term, Mult)],
        extra_locals: &DetHashSet<String>,
    ) -> Result<Binding, KernelError> {
        let mut out = Binding {
            name: b.name.clone(),
            mult: b.mult,
            implicit: b.kind == BinderKind::Implicit,
            instance: b.kind == BinderKind::Instance,
            span: b.span,
            ty: None,
        };
        if let Some(ref ty_e) = b.ty {
            let mut ty = self.elab_type(Some(ty_e), locals, extra_locals)?.unwrap();
            if ty.kind == TermKind::Mult && ty.args.len() == 1 {
                out.mult = ty.mult;
                ty = ty.args.remove(0);
            }
            out.ty = Some(Box::new(ty));
        }
        if out.name.is_empty() && out.instance {
            let ty_str = out
                .ty
                .as_deref()
                .map_or_else(String::new, ToString::to_string);
            let clean: String = ty_str
                .chars()
                .map(|c| if c.is_alphanumeric() { c } else { '_' })
                .collect();
            out.name = format!("$inst_{clean}");
        }
        Ok(out)
    }

    fn elab_type(
        &mut self,
        t: Option<&TypeExpr>,
        locals: &[(String, Term, Mult)],
        extra_locals: &DetHashSet<String>,
    ) -> Result<Option<Term>, KernelError> {
        let Some(t) = t else {
            return Ok(None);
        };
        let res = match t.kind {
            TypeKind::Name => {
                if extra_locals.contains(&t.name) || locals.iter().any(|(n, _, _)| n == &t.name) {
                    return Ok(Some(Term {
                        kind: TermKind::Var,
                        name: t.name.clone(),
                        span: t.span,
                        ..Term::default()
                    }));
                }
                match t.name.as_str() {
                    "()" => return Ok(Some(unit_type())),
                    "Type" => return Ok(Some(self.node(TermKind::Type, t.span))),
                    "Prop" => return Ok(Some(self.node(TermKind::Prop, t.span))),
                    "SProp" => return Ok(Some(self.node(TermKind::SProp, t.span))),
                    _ => {}
                }
                let name = self.canon(&t.name);
                if !is_builtin_type_name(&name)
                    && !self.globals.contains_key(&name)
                    && builtin_type(&name).is_none()
                    && !self.ctors.contains_key(&name)
                {
                    return Err(KernelError::type_err(
                        t.span,
                        format!("unknown type constructor {}", t.name),
                    ));
                }
                if name == "Array" && t.args.len() != 1 {
                    return Err(KernelError::type_err(
                        t.span,
                        "Array takes its element type: Array T",
                    ));
                }
                // Expand type aliases when unapplied.
                if t.args.is_empty()
                    && let Some(alias_ty) = self.types.get(&name)
                {
                    return Ok(Some(alias_ty.clone()));
                }
                let mut out = self.node(TermKind::Con, t.span);
                out.name = name;
                for a in &t.args {
                    if let Some(et) = self.elab_type(Some(a), locals, extra_locals)? {
                        out.args.push(et);
                    }
                }
                out
            }
            TypeKind::Universe => {
                let mut out = self.node(TermKind::Type, t.span);
                out.universe = t.universe as u32;
                out
            }
            TypeKind::Prop => self.node(TermKind::Prop, t.span),
            TypeKind::SProp => self.node(TermKind::SProp, t.span),
            TypeKind::Paren => return self.elab_type(t.result.as_deref(), locals, extra_locals),
            TypeKind::Refine => {
                let base = self
                    .elab_type(t.left.as_deref(), locals, extra_locals)?
                    .unwrap_or_else(int_type);
                let mut out = self.node(TermKind::Refine, t.span);
                out.name = t.name.clone();
                out.args = vec![base.clone()];
                let mut bound = det_map();
                bound.insert(t.name.clone(), base);
                if let Some(ref pred) = t.pred {
                    out.formula = Some(self.lower_scoped(pred, locals, &bound)?);
                }
                out
            }
            TypeKind::Arrow | TypeKind::Sigma | TypeKind::Forall => {
                let kind = if t.kind == TypeKind::Sigma {
                    TermKind::Sigma
                } else {
                    TermKind::Pi
                };
                let mut out = self.node(kind, t.span);
                if !t.binders.is_empty() {
                    let mut inner = locals.to_vec();
                    for b in &t.binders {
                        let cb = self.elab_binder(b, &inner, extra_locals)?;
                        if let Some(bt) = cb.ty.as_deref() {
                            inner.push((cb.name.clone(), bt.clone(), cb.mult));
                        }
                        out.binds.push(cb);
                    }
                    let res = self
                        .elab_type(t.result.as_deref(), &inner, extra_locals)?
                        .unwrap_or_else(unit_type);
                    out.args = vec![res];
                    out.effect = self.arrow_row(t, out.id);
                    out
                } else {
                    let left = self.elab_type(t.left.as_deref(), locals, extra_locals)?;
                    if let Some(mut l) = left {
                        let mut mult = Mult::Unrestricted;
                        if l.kind == TermKind::Mult && l.args.len() == 1 {
                            mult = l.mult;
                            l = l.args.remove(0);
                        }
                        out.binds.push(Binding::new("_", mult, l));
                    }
                    let res = self
                        .elab_type(t.result.as_deref(), locals, extra_locals)?
                        .unwrap_or_else(unit_type);
                    out.args = vec![res];
                    out.effect = self.arrow_row(t, out.id);
                    out
                }
            }
            TypeKind::Mult => {
                let inner = self
                    .elab_type(t.result.as_deref(), locals, extra_locals)?
                    .unwrap_or_else(unit_type);
                let mut out = self.node(TermKind::Mult, t.span);
                out.mult = t.mult;
                out.args = vec![inner];
                out
            }
            TypeKind::Computation => {
                let base = self
                    .elab_type(t.left.as_deref(), locals, extra_locals)?
                    .unwrap_or_else(unit_type);
                let mut out = self.node(TermKind::Computation, t.span);
                out.args = vec![base];
                if let Some(ref r) = t.row {
                    out.effect = self.elab_row(r);
                }
                out
            }
            TypeKind::Graded => {
                let base = self
                    .elab_type(t.left.as_deref(), locals, extra_locals)?
                    .unwrap_or_else(unit_type);
                let mut out = self.node(TermKind::GradeAnn, t.span);
                out.args = vec![base];
                if let Some(ref g) = t.grade {
                    out.grade = self.elab_grade(g);
                }
                out
            }
            TypeKind::Cap => self.elab_cap_type(t, locals, extra_locals)?,
            TypeKind::Sess => {
                let mut out = self.node(TermKind::Sess, t.span);
                out.name = t.name.clone();
                out
            }
            TypeKind::Sum => self.elab_type_sum(t, locals, extra_locals)?,
            TypeKind::Lit | TypeKind::Op => self.elab_index_term(t, locals, extra_locals)?,
            TypeKind::Lens => {
                let mut lens = TypeExpr::empty(TypeKind::Name, t.span);
                lens.name = "Lens".to_string();
                if let Some(l) = t.left.as_deref() {
                    lens.args.push(l.clone());
                }
                if let Some(r) = t.right.as_deref() {
                    lens.args.push(r.clone());
                }
                return self.elab_type(Some(&lens), locals, extra_locals);
            }
            TypeKind::App => {
                if t.name == "Array" && t.args.len() != 1 {
                    return Err(KernelError::type_err(
                        t.span,
                        "Array takes its element type: Array<T>",
                    ));
                }
                let mut out = self.node(TermKind::Con, t.span);
                out.name = t.name.clone();
                for a in &t.args {
                    if let Some(et) = self.elab_type(Some(a), locals, extra_locals)? {
                        out.args.push(et);
                    }
                }
                out
            }
        };
        Ok(Some(res))
    }

    fn elab_cap_type(
        &mut self,
        t: &TypeExpr,
        locals: &[(String, Term, Mult)],
        extra_locals: &DetHashSet<String>,
    ) -> Result<Term, KernelError> {
        let c = t
            .cap
            .as_ref()
            .ok_or_else(|| KernelError::type_err(t.span, "malformed capability type"))?;
        let mut out = self.node(TermKind::Cap, t.span);
        out.name = c.resource.clone();
        out.value = u64::from(c.rights.0);
        out.text = if c.role.is_empty() {
            DEFAULT_CAP_ROLE.to_string()
        } else {
            c.role.clone()
        };
        for idx in &c.index {
            if let Some(a) = self.elab_type(Some(idx), locals, extra_locals)? {
                out.args.push(a);
            }
        }
        let env = self.make_kenv();
        let ctx = self.make_ctx_with_locals(&env, locals);
        check_cap_type(&ctx, &out)?;
        Ok(out)
    }

    fn elab_session_to_term(
        &mut self,
        s: &SynSessionType,
        locals: &[(String, Term, Mult)],
        scope: &DetHashSet<String>,
    ) -> Result<Term, KernelError> {
        let mut t = Term {
            kind: TermKind::Sess,
            name: s.peer.clone(),
            span: s.span,
            ..Term::default()
        };
        match s.kind {
            SessionKind::End => {
                t.text = "end".to_string();
                t.name.clear();
            }
            SessionKind::Send | SessionKind::Recv => {
                t.text = if s.kind == SessionKind::Send {
                    "!".to_string()
                } else {
                    "?".to_string()
                };
                let payload = self
                    .elab_type(s.payload.as_deref(), locals, &det_set())?
                    .unwrap_or_else(unit_type);
                let next = s
                    .next
                    .as_deref()
                    .ok_or_else(|| KernelError::type_err(s.span, "missing session continuation"))?;
                let next_t = self.elab_session_to_term(next, locals, scope)?;
                t.args = vec![payload, next_t];
            }
            SessionKind::Select | SessionKind::Offer => {
                t.text = if s.kind == SessionKind::Select {
                    "⊕".to_string()
                } else {
                    "&".to_string()
                };
                for b in &s.branches {
                    let bt = self.elab_session_to_term(&b.body, locals, scope)?;
                    t.binds.push(Binding {
                        name: b.label.clone(),
                        ty: Some(Box::new(bt)),
                        span: s.span,
                        ..Binding::default()
                    });
                }
            }
            SessionKind::Rec => {
                t.text = "μ".to_string();
                t.name = s.name.clone();
                let mut inner = scope.clone();
                inner.insert(s.name.clone());
                let next = s
                    .next
                    .as_deref()
                    .ok_or_else(|| KernelError::type_err(s.span, "missing μ session body"))?;
                t.args = vec![self.elab_session_to_term(next, locals, &inner)?];
            }
            SessionKind::Var => {
                if !scope.contains(&s.name) {
                    return Err(KernelError::type_err(
                        s.span,
                        format!("unbound recursion variable {} in a session type", s.name),
                    ));
                }
                t.text = "var".to_string();
                t.name = s.name.clone();
            }
        }
        Ok(t)
    }

    fn elab_type_sum(
        &mut self,
        t: &TypeExpr,
        locals: &[(String, Term, Mult)],
        extra_locals: &DetHashSet<String>,
    ) -> Result<Term, KernelError> {
        let left = self
            .elab_type(t.left.as_deref(), locals, extra_locals)?
            .unwrap_or_else(unit_type);
        let right = self
            .elab_type(t.right.as_deref(), locals, extra_locals)?
            .unwrap_or_else(unit_type);
        let l_idx = is_index_term(locals, &left);
        let r_idx = is_index_term(locals, &right);
        if l_idx && r_idx {
            return Ok(self.index_op(locals, "+", left, right, t.span));
        }
        if l_idx || r_idx {
            return Err(KernelError::type_err(
                t.span,
                format!("{left} + {right} adds a term to a type"),
            ));
        }
        let mut out = self.node(TermKind::Sum, t.span);
        out.args = vec![left, right];
        Ok(out)
    }

    fn elab_index_term(
        &mut self,
        t: &TypeExpr,
        locals: &[(String, Term, Mult)],
        extra_locals: &DetHashSet<String>,
    ) -> Result<Term, KernelError> {
        if t.kind == TypeKind::Lit {
            let n = parse_num(&t.name)
                .map_err(|e| KernelError::type_err(t.span, format!("index literal {}: {e}", t.name)))?;
            let mut out = self.node(TermKind::Lit, t.span);
            out.name = "int".to_string();
            out.text = t.name.clone();
            out.value = n as u64;
            out.ty = Some(Box::new(con("Nat")));
            return Ok(out);
        }
        let left = self
            .elab_type(t.left.as_deref(), locals, extra_locals)?
            .unwrap_or_else(unit_type);
        let right = self
            .elab_type(t.right.as_deref(), locals, extra_locals)?
            .unwrap_or_else(unit_type);
        if !is_index_term(locals, &left) || !is_index_term(locals, &right) {
            return Err(KernelError::type_err(
                t.span,
                format!("{left} {} {right}: index arithmetic needs term operands", t.name),
            ));
        }
        Ok(self.index_op(locals, &t.name, left, right, t.span))
    }

    fn index_op(
        &mut self,
        locals: &[(String, Term, Mult)],
        op: &str,
        left: Term,
        right: Term,
        span: Span,
    ) -> Term {
        let mut out = self.node(TermKind::Prim, span);
        out.name = op.to_string();
        let is_nat = op != "-" && is_nat_index(locals, &left) && is_nat_index(locals, &right);
        out.args = vec![left, right];
        out.ty = Some(Box::new(if is_nat { con("Nat") } else { con("Int") }));
        out
    }

    fn auto_implicits(
        &self,
        locals: &[(String, Term, Mult)],
        declared: &[String],
        types: &[&TypeExpr],
    ) -> Vec<Binding> {
        let mut out = Vec::new();
        let mut seen: DetHashSet<String> = declared.iter().cloned().collect();
        let mut scope: DetHashMap<String, usize> = det_map();

        fn walk(
            e: &Elaborator,
            t: &TypeExpr,
            hint_ty: Option<&Term>,
            locals: &[(String, Term, Mult)],
            seen: &mut DetHashSet<String>,
            scope: &mut DetHashMap<String, usize>,
            out: &mut Vec<Binding>,
        ) {
            if t.kind == TypeKind::Name && t.args.is_empty() {
                let name = &t.name;
                if name.is_empty()
                    || seen.contains(name)
                    || scope.get(name).copied().unwrap_or(0) > 0
                    || locals.iter().any(|(n, _, _)| n == name)
                    || matches!(name.as_str(), "()" | "Type" | "Prop" | "SProp")
                {
                    return;
                }
                let c = e.canon(name);
                if is_builtin_type_name(&c)
                    || e.globals.contains_key(&c)
                    || builtin_type(&c).is_some()
                    || e.is_operation(name)
                {
                    return;
                }
                if name.chars().next().is_some_and(char::is_lowercase) {
                    seen.insert(name.clone());
                    let ty = hint_ty.cloned().unwrap_or_else(|| type_sort(0));
                    out.push(Binding {
                        name: name.clone(),
                        mult: Mult::Erased,
                        ty: Some(Box::new(ty)),
                        implicit: true,
                        instance: false,
                        span: Span::ZERO,
                    });
                }
                return;
            }
            if t.kind == TypeKind::Name {
                let tele = e.data_decls.get(&e.canon(&t.name)).map(|d| &d.params);
                for (i, a) in t.args.iter().enumerate() {
                    let at = tele.and_then(|ps| ps.get(i)).and_then(|b| b.ty.as_deref());
                    walk(e, a, at, locals, seen, scope, out);
                }
                return;
            }
            match t.kind {
                TypeKind::Paren => {
                    if let Some(r) = t.result.as_deref() {
                        walk(e, r, hint_ty, locals, seen, scope, out);
                    }
                }
                TypeKind::Sum | TypeKind::Op => {
                    if let Some(l) = t.left.as_deref() {
                        walk(e, l, hint_ty, locals, seen, scope, out);
                    }
                    if let Some(r) = t.right.as_deref() {
                        walk(e, r, hint_ty, locals, seen, scope, out);
                    }
                }
                TypeKind::Refine => {
                    if let Some(l) = t.left.as_deref() {
                        walk(e, l, None, locals, seen, scope, out);
                    }
                }
                _ => {
                    if let Some(l) = t.left.as_deref() {
                        walk(e, l, None, locals, seen, scope, out);
                    }
                    if let Some(r) = t.right.as_deref() {
                        walk(e, r, None, locals, seen, scope, out);
                    }
                    for a in &t.args {
                        walk(e, a, None, locals, seen, scope, out);
                    }
                    for b in &t.binders {
                        if let Some(ref bt) = b.ty {
                            walk(e, bt, None, locals, seen, scope, out);
                        }
                        *scope.entry(b.name.clone()).or_insert(0) += 1;
                    }
                    if let Some(r) = t.result.as_deref() {
                        walk(e, r, None, locals, seen, scope, out);
                    }
                    for b in &t.binders {
                        if let Some(cnt) = scope.get_mut(&b.name) {
                            *cnt = cnt.saturating_sub(1);
                        }
                    }
                }
            }
        }

        for ty in types {
            walk(self, ty, None, locals, &mut seen, &mut scope, &mut out);
        }
        out
    }

    fn arrow_row(&self, t: &TypeExpr, id: NodeId) -> Row {
        if t.kind != TypeKind::Arrow || t.name != EFFECTFUL_ARROW {
            return Row::default();
        }
        self.expand_row_labels(Row {
            labels: EFFECTFUL_ROW_LABELS.iter().map(|s| (*s).to_string()).collect(),
            tail: format!("ρ⇒{}", id.0),
            closed: false,
        })
    }

    fn elab_row_or_empty(&self, r: Option<&SynRow>) -> Row {
        r.map_or_else(Row::empty, |row| self.elab_row(row))
    }

    fn elab_row(&self, r: &SynRow) -> Row {
        match r.kind {
            RowKind::Empty => Row::empty(),
            RowKind::Var => Row {
                labels: Vec::new(),
                tail: r.name.clone(),
                closed: false,
            },
            RowKind::Set => {
                let mut labels = Vec::with_capacity(r.items.len());
                for item in &r.items {
                    if item.args.is_empty() {
                        labels.push(item.name.clone());
                    } else {
                        let parts: Vec<String> = item.args.iter().map(type_text).collect();
                        labels.push(format!("{}<{}>", item.name, parts.join(",")));
                    }
                }
                let closed = r.tail.is_empty() || r.tail == "∅";
                let tail = if closed { String::new() } else { r.tail.clone() };
                self.expand_row_labels(Row {
                    labels,
                    tail,
                    closed,
                })
            }
        }
    }

    fn expand_row_labels(&self, r: Row) -> Row {
        let mut out = Row {
            labels: Vec::new(),
            tail: r.tail,
            closed: r.closed,
        };
        let add_ops = |labels: &mut Vec<String>, prefix: &str, eff: &str| {
            if let Some(ops) = self.effects.get(eff) {
                for op in ops {
                    labels.push(format!("{prefix}.{}", op.name));
                }
            }
        };
        for l in &r.labels {
            let eff = self.canon(l);
            if self.effects.contains_key(&eff) {
                add_ops(&mut out.labels, &eff, &eff);
                continue;
            }
            if let Some(i) = l.find('<')
                && l.ends_with('>')
            {
                let base = self.canon(&l[..i]);
                let arg = &l[i + 1..l.len() - 1];
                if self.effects.contains_key(&base)
                    && self.effect_params.get(&base).is_some_and(|p| !p.is_empty())
                {
                    add_ops(&mut out.labels, &format!("{base}{}", &l[i..]), &base);
                    continue;
                }
                let eff_arg = self.canon(arg);
                if self.effects.contains_key(&eff_arg)
                    && self
                        .effect_params
                        .get(&eff_arg)
                        .is_none_or(Vec::is_empty)
                {
                    add_ops(&mut out.labels, &eff_arg, &eff_arg);
                }
            }
            if !l.contains('.')
                && self.is_operation(l)
                && let Ok((eff, op)) = self.resolve_operation(l, &Row::empty(), Span::ZERO)
                && self.effect_params.get(&eff).is_none_or(Vec::is_empty)
            {
                out.labels.push(format!("{eff}.{}", op.name));
                continue;
            }
            out.labels.push(l.clone());
        }
        out.normalize()
    }

    fn elab_grade_or_zero(&self, g: Option<&GradeExpr>) -> Grade {
        g.map_or_else(Grade::zero, |ge| self.elab_grade(ge))
    }

    fn elab_grade(&self, g: &GradeExpr) -> Grade {
        match g.kind {
            GradeKind::Int => Grade::literal(g.value),
            GradeKind::Var => Grade {
                op: GradeOp::Var,
                name: g.name.clone(),
                ..Grade::default()
            },
            GradeKind::Inf => Grade {
                op: GradeOp::Inf,
                ..Grade::default()
            },
            GradeKind::Add | GradeKind::Mul | GradeKind::Min | GradeKind::Max => {
                let op = match g.kind {
                    GradeKind::Add => GradeOp::Add,
                    GradeKind::Mul => GradeOp::Mul,
                    GradeKind::Min => GradeOp::Min,
                    _ => GradeOp::Max,
                };
                Grade {
                    op,
                    args: g.args.iter().map(|a| self.elab_grade(a)).collect(),
                    ..Grade::default()
                }
            }
            GradeKind::Ceil => Grade {
                op: GradeOp::Ceil,
                text: expr_text(g.term.as_deref()),
                ..Grade::default()
            },
            GradeKind::Sub => {
                let left = self.elab_grade(&g.args[0]);
                let right = Grade {
                    op: GradeOp::Ceil,
                    text: format!("-{}", grade_arith_text(&g.args[1])),
                    ..Grade::default()
                };
                Grade {
                    op: GradeOp::Add,
                    args: vec![left, right],
                    ..Grade::default()
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Effects & Handlers
    // -----------------------------------------------------------------------

    fn declare_effect(&mut self, d: &SynDecl) -> Result<(), KernelError> {
        let (params, _) = self.decl_binders(d)?;
        let ops: Vec<Op> = d
            .ops
            .iter()
            .map(|o| Op {
                name: o.name.clone(),
                ty: None,
                span: o.span,
            })
            .collect();
        self.effects.insert(d.name.clone(), ops);
        if has_syntax_attr(&d.attributes, "native") {
            self.native.insert(d.name.clone());
        } else {
            self.native.remove(&d.name);
        }
        self.own_effects.insert(d.name.clone());
        self.effect_params.insert(d.name.clone(), params);
        self.globals.insert(
            d.name.clone(),
            Term {
                kind: TermKind::Type,
                name: "effect".to_string(),
                ..Term::default()
            },
        );
        Ok(())
    }

    fn elab_effect_ops(&mut self, d: &SynDecl) -> Result<(), KernelError> {
        let eparams = self.effect_params.get(&d.name).cloned().unwrap_or_default();
        let base_locals: Vec<(String, Term, Mult)> = eparams
            .iter()
            .map(|b| {
                (
                    b.name.clone(),
                    b.ty.as_deref().cloned().unwrap_or_else(|| type_sort(0)),
                    b.mult,
                )
            })
            .collect();
        let mut ops = self.effects.get(&d.name).cloned().unwrap_or_default();
        for (i, sop) in d.ops.iter().enumerate() {
            let implicits = self.auto_implicits(&base_locals, &[], &[&sop.ty]);
            let mut locals = base_locals.clone();
            for b in &implicits {
                locals.push((
                    b.name.clone(),
                    b.ty.as_deref().cloned().unwrap_or_else(|| type_sort(0)),
                    Mult::Erased,
                ));
            }
            let mut ty = self
                .elab_type(Some(&sop.ty), &locals, &det_set())?
                .unwrap_or_else(unit_type);
            for b in implicits.into_iter().rev() {
                ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![b],
                    args: vec![ty],
                    ty: Some(Box::new(type_sort(0))),
                    ..Term::default()
                };
            }
            ops[i].ty = Some(Box::new(ty));
        }
        self.effects.insert(d.name.clone(), ops);
        Ok(())
    }

    fn register_handler(&mut self, d: &SynDecl) {
        self.globals.insert(d.name.clone(), con("Handler"));
        let mut ops = det_set();
        let inst_res = self.handler_instance(d);
        for c in &d.clauses {
            match &inst_res {
                Ok((eff, inst)) if !eff.is_empty() => {
                    ops.insert(format!("{}.{}", instance_label(eff, inst), c.name));
                }
                Ok(_) => {
                    if let Ok((op_eff, _)) = self.resolve_operation(&c.name, &Row::empty(), c.span) {
                        ops.insert(format!("{op_eff}.{}", c.name));
                    } else {
                        ops.insert(c.name.clone());
                    }
                }
                Err(_) => {
                    ops.insert(c.name.clone());
                }
            }
        }
        self.handler_ops.insert(d.name.clone(), ops);
    }

    fn handler_instance(&mut self, sd: &SynDecl) -> Result<(String, Vec<Binding>), KernelError> {
        if sd.path.is_empty() {
            return Ok((String::new(), Vec::new()));
        }
        let eff = self.canon(&sd.path);
        if !self.effects.contains_key(&eff) {
            return Err(KernelError::type_err(
                sd.span,
                format!("handler {}: effect {} is not declared", sd.name, sd.path),
            ));
        }
        let params = self.effect_params.get(&eff).cloned().unwrap_or_default();
        if sd.type_args.len() != params.len() {
            return Err(KernelError::type_err(
                sd.span,
                format!(
                    "handler {}: effect {eff} takes {} arguments, given {}",
                    sd.name,
                    params.len(),
                    sd.type_args.len()
                ),
            ));
        }
        let mut inst = Vec::with_capacity(params.len());
        for (p, ta) in params.iter().zip(&sd.type_args) {
            let ty = self
                .elab_type(Some(ta), &[], &det_set())?
                .unwrap_or_else(unit_type);
            inst.push(Binding::new(p.name.clone(), Mult::Erased, ty));
        }
        Ok((eff, inst))
    }

    fn is_operation(&self, name: &str) -> bool {
        let (eff_part, op) = split_label(name);
        if !eff_part.is_empty() {
            return self
                .effects
                .get(&self.canon(eff_part))
                .is_some_and(|ops| ops.iter().any(|o| o.name == op));
        }
        self.effects
            .values()
            .any(|ops| ops.iter().any(|o| o.name == name))
    }

    fn resolve_operation(
        &self,
        name: &str,
        row: &Row,
        span: Span,
    ) -> Result<(String, Op), KernelError> {
        let (eff_part, op_name) = split_label(effect_label_name(name));
        if !eff_part.is_empty() {
            let eff = self.canon(eff_part);
            if let Some(ops) = self.effects.get(&eff)
                && let Some(o) = ops.iter().find(|o| o.name == op_name)
            {
                return Ok((eff, o.clone()));
            }
            return Err(KernelError::type_err(
                span,
                format!("effect {eff_part} has no operation {op_name}"),
            ));
        }
        let mut effs: Vec<&String> = self.effects.keys().collect();
        effs.sort_unstable();
        let mut found: Vec<(String, Op)> = Vec::new();
        for eff in effs {
            for o in &self.effects[eff] {
                if o.name == op_name {
                    found.push((eff.clone(), o.clone()));
                }
            }
        }
        if found.len() >= 2 {
            let kept: Vec<_> = found
                .iter()
                .filter(|(eff, _)| self.row_admits_op(row, eff, op_name))
                .cloned()
                .collect();
            if !kept.is_empty() {
                found = kept;
            }
        }
        if found.len() >= 2 {
            let kept: Vec<_> = found
                .iter()
                .filter(|(eff, _)| self.own_effects.contains(eff))
                .cloned()
                .collect();
            if !kept.is_empty() {
                found = kept;
            }
        }
        match found.len() {
            0 => Err(KernelError::type_err(
                span,
                format!("effect operation {name} is not declared"),
            )),
            1 => Ok(found.remove(0)),
            _ => {
                let names: Vec<String> = found
                    .iter()
                    .map(|(eff, _)| format!("{eff}.{op_name}"))
                    .collect();
                Err(KernelError::type_err(
                    span,
                    format!(
                        "operation {op_name} is ambiguous: {}; qualify it or declare one effect in the function's row",
                        names.join(", ")
                    ),
                ))
            }
        }
    }

    fn row_admits_op(&self, row: &Row, eff: &str, op: &str) -> bool {
        for l in &row.labels {
            let (le, lop) = split_label(effect_label_name(l));
            let (le, lop) = if le.is_empty() { (l.as_str(), op) } else { (le, lop) };
            if lop == op && self.canon(effect_base(le)) == eff {
                return true;
            }
        }
        false
    }

    fn elab_interrupt_handler(
        &mut self,
        d: &mut Decl,
        sd: &SynDecl,
        locals: &[(String, Term, Mult)],
    ) -> Result<(), KernelError> {
        if sd.type_args.len() != 1 || sd.type_args[0].kind != TypeKind::Name {
            return Err(KernelError::type_err(
                sd.span,
                format!(
                    "handler {}: interrupt takes one vector number: interrupt<n>",
                    sd.name
                ),
            ));
        }
        let n: u16 = sd.type_args[0].name.parse().map_err(|_| {
            KernelError::type_err(
                sd.type_args[0].span,
                format!(
                    "handler {}: interrupt vector {} is not a natural number",
                    sd.name, sd.type_args[0].name
                ),
            )
        })?;
        if !sd.modifiers.is_empty() {
            return Err(KernelError::type_err(
                sd.span,
                format!(
                    "handler {}: an interrupt handler cannot be {}",
                    sd.name, sd.modifiers[0]
                ),
            ));
        }
        for p in &d.params {
            if p.ty.as_deref().is_none_or(|t| t.kind != TermKind::Cap) {
                return Err(KernelError::type_err(
                    sd.span,
                    format!(
                        "handler {}: parameter {} is not a capability",
                        sd.name, p.name
                    ),
                ));
            }
        }
        if sd.clauses.len() != 1
            || sd.clauses[0].name != INTERRUPT_OP
            || !sd.clauses[0].patterns.is_empty()
        {
            return Err(KernelError::type_err(
                sd.span,
                format!(
                    "handler {}: an interrupt handler has exactly one clause, `op {INTERRUPT_OP} => …`",
                    sd.name
                ),
            ));
        }
        self.row_expect = Row {
            labels: INTERRUPT_ROW.iter().map(|s| (*s).to_string()).collect(),
            tail: String::new(),
            closed: true,
        };
        let ut = unit_type();
        let body = self.check_expr(locals, &sd.clauses[0].body, Some(&ut))?;
        if !body.effect.tail.is_empty() {
            return Err(KernelError::type_err(
                sd.clauses[0].span,
                format!("handler {}: the handler's effects must be known", sd.name),
            ));
        }
        for l in &body.effect.labels {
            if !INTERRUPT_ROW.contains(&effect_label_name(l)) {
                return Err(KernelError::type_err(
                    sd.span,
                    format!(
                        "handler {}: an interrupt handler cannot perform {l}",
                        sd.name
                    ),
                ));
            }
        }
        d.kind = "fn".to_string();
        d.result = Some(Box::new(unit_type()));
        d.effect = body.effect.clone();
        d.body = Some(Box::new(body));
        d.attributes
            .push(format_attr(ATTR_INTERRUPT, &[n.to_string()]));
        Ok(())
    }

    fn elab_handler_clauses(
        &mut self,
        d: &mut Decl,
        sd: &SynDecl,
        locals: &[(String, Term, Mult)],
    ) -> Result<(), KernelError> {
        let k_mult = if d.is_multishot() {
            Mult::Unrestricted
        } else {
            Mult::Linear
        };
        let mut answer = answer_placeholder(&d.name);
        let (eff, inst) = self.handler_instance(sd)?;
        for b in &inst {
            d.fields.push(Field {
                name: b.name.clone(),
                ty: b.ty.clone(),
                span: sd.span,
            });
        }
        for c in &sd.clauses {
            let (op, label) = if !eff.is_empty() {
                let op = self.effects[&eff]
                    .iter()
                    .find(|o| o.name == c.name)
                    .cloned()
                    .ok_or_else(|| {
                        KernelError::type_err(
                            c.span,
                            format!("handler {}: effect {eff} has no operation {}", d.name, c.name),
                        )
                    })?;
                let lbl = format!("{}.{}", instance_label(&eff, &inst), op.name);
                (op, lbl)
            } else {
                let (op_eff, o) = self.resolve_operation(&c.name, &Row::empty(), c.span)?;
                if self
                    .effect_params
                    .get(&op_eff)
                    .is_some_and(|ps| !ps.is_empty())
                {
                    return Err(KernelError::type_err(
                        c.span,
                        format!(
                            "handler {}: {} is an operation of the parameterised effect {op_eff}",
                            d.name, c.name
                        ),
                    ));
                }
                let lbl = format!("{op_eff}.{}", o.name);
                (o, lbl)
            };

            let mut clause = Clause {
                name: label,
                patterns: Vec::new(),
                body: None,
                span: c.span,
            };
            let mut ty = instantiate_effect(
                op.ty.as_deref().unwrap_or(&unit_type()),
                &inst,
            );
            while let Some((b, rest)) = pi_head(&ty) {
                if !b.implicit {
                    break;
                }
                ty = rest;
            }
            let mut ck = locals.to_vec();
            ck.push(("k".to_string(), con("Continuation"), k_mult));
            for (i, sp) in c.patterns.iter().enumerate() {
                let p = self.elab_pattern(sp);
                let Some((b, rest)) = pi_head(&ty) else {
                    return Err(KernelError::type_err(
                        c.span,
                        format!(
                            "handler {}: operation {} takes {i} arguments, clause binds {}",
                            d.name,
                            op.name,
                            c.patterns.len()
                        ),
                    ));
                };
                match p.kind {
                    PatternKind::Var => {
                        let bt = b.ty.as_deref().cloned().unwrap_or_else(unit_type);
                        ck.push((p.name.clone(), bt.clone(), Mult::Unrestricted));
                        ty = subst_term(
                            &rest,
                            &b.name,
                            &Term {
                                kind: TermKind::Var,
                                name: p.name.clone(),
                                ty: Some(Box::new(bt)),
                                ..Term::default()
                            },
                        );
                    }
                    PatternKind::Wildcard => {
                        ty = rest;
                    }
                    _ => {
                        return Err(KernelError::type_err(
                            sp.span,
                            format!(
                                "handler {}: a clause binds arguments of {} with variables or _",
                                d.name, op.name
                            ),
                        ));
                    }
                }
                clause.patterns.push(Some(p));
            }
            if let Some((b, _)) = pi_head(&ty)
                && !b.implicit
            {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "handler {}: operation {} takes more arguments than the clause binds ({})",
                        d.name,
                        op.name,
                        c.patterns.len()
                    ),
                ));
            }

            let saved = self.clause.replace(ClauseScope {
                handler: d.name.clone(),
                params: d.params.clone(),
                result: unwrap_computation(&ty).clone(),
                answer: answer.clone(),
            });
            let body_res = self.check_expr(&ck, &c.body, None);
            self.clause = saved;
            let body = body_res?;
            if k_mult == Mult::Linear && max_resumes(&body) > 1 {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "handler {}: clause {} resumes its linear continuation more than once; declare the handler multishot",
                        d.name, c.name
                    ),
                ));
            }
            d.effect = row_union(&d.effect, &body.effect);
            if is_answer_placeholder(&answer)
                && let Some(bt) = body.ty.as_deref()
                && !is_answer_placeholder(bt)
            {
                answer = unwrap_computation(bt).clone();
            }
            clause.body = Some(Box::new(body));
            d.clauses.push(clause);
        }

        for c in &d.clauses {
            if let Some(body) = c.body.as_deref()
                && let Some(bt) = body.ty.as_deref()
                && !is_answer_placeholder(bt)
            {
                d.result = Some(Box::new(unwrap_computation(bt).clone()));
                break;
            }
        }
        if let Some(ans) = d.result.as_deref().cloned() {
            for c in &mut d.clauses {
                if let Some(body) = c.body.as_deref_mut() {
                    fix_answer_type(body, &ans);
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Structures, Classes, Projections, Instances & Laws
    // -----------------------------------------------------------------------

    fn structure_data(&self, sd: &SynDecl) -> Result<SynDecl, KernelError> {
        let is_class = sd.kind == DeclKind::Class;
        let mut mods = sd.modifiers.clone();
        mods.push(if is_class { "class" } else { "structure" }.to_string());

        let mut result = TypeExpr::empty(TypeKind::Name, sd.span);
        result.name = sd.name.clone();
        let mut params = det_set();
        for b in &sd.binders {
            let mut arg = TypeExpr::empty(TypeKind::Name, sd.span);
            arg.name = b.name.clone();
            result.args.push(arg);
            params.insert(b.name.clone());
        }

        let mut fields = Vec::new();
        let mut seen = det_set();
        for sup in &sd.extends {
            if sup.kind != TypeKind::Name {
                return Err(KernelError::type_err(
                    sup.span,
                    format!(
                        "class {} extends {}: a superclass is a class applied to arguments",
                        sd.name,
                        type_text(sup)
                    ),
                ));
            }
            let short = sup
                .name
                .rsplit(['.', ':'])
                .next()
                .unwrap_or(&sup.name);
            fields.push(Binder {
                kind: BinderKind::Instance,
                mult: Mult::Unrestricted,
                mult_given: false,
                name: format!("to{short}"),
                ty: Some(sup.clone()),
                span: sup.span,
            });
        }
        for f in &sd.fields {
            fields.push(Binder {
                kind: BinderKind::Explicit,
                mult: Mult::Unrestricted,
                mult_given: false,
                name: f.name.clone(),
                ty: f.ty.clone(),
                span: f.span,
            });
        }
        for f in &fields {
            if params.contains(&f.name) {
                return Err(KernelError::type_err(
                    f.span,
                    format!("field {} of {} has the name of a parameter", f.name, sd.name),
                ));
            }
            if !seen.insert(f.name.clone()) {
                return Err(KernelError::type_err(
                    f.span,
                    format!("{} declares the field {} twice", sd.name, f.name),
                ));
            }
        }
        let mut ty = result;
        for f in fields.into_iter().rev() {
            let mut arr = TypeExpr::empty(TypeKind::Arrow, f.span);
            arr.binders = vec![f];
            arr.result = Some(Box::new(ty));
            ty = arr;
        }

        let mut out = SynDecl::empty(DeclKind::Data);
        out.name = sd.name.clone();
        out.modifiers = mods;
        out.binders = sd.binders.clone();
        out.ctors = vec![hi_syntax::CtorDecl {
            name: format!("{}.mk", sd.name),
            ty,
            span: sd.span,
        }];
        out.attributes = sd.attributes.clone();
        out.docs = sd.docs.clone();
        out.span = sd.span;
        Ok(out)
    }

    fn structure_of(&self, ctx: &Ctx<'_>, ty: &Term) -> Option<(&DataInfo, &CtorInfo, Term)> {
        let st = whnf_type(ctx, unwrap_computation(ty));
        if st.kind != TermKind::Con {
            return None;
        }
        let info = self.data.get(&st.name)?;
        if !info.structure || info.ctors.len() != 1 {
            return None;
        }
        let ci = self.ctor_info.get(&info.ctors[0])?;
        Some((info, ci, st))
    }

    fn projection_of(&self, name: &str) -> Option<(&DataInfo, &CtorInfo, usize)> {
        let dot = name.rfind('.')?;
        if dot == 0 {
            return None;
        }
        let info = self.data.get(&name[..dot])?;
        if !info.structure || info.ctors.len() != 1 {
            return None;
        }
        let ci = self.ctor_info.get(&info.ctors[0])?;
        let fname = &name[dot + 1..];
        let pos = ci.fields.iter().position(|f| f.name == fname)?;
        Some((info, ci, pos))
    }

    fn build_projections(&mut self, name: &str) -> Result<Vec<Decl>, KernelError> {
        let info = self.data[name].clone();
        let ci = self.ctor_info[&info.ctors[0]].clone();
        let self_n = self_name(&info, &ci);
        let mut params_t = Vec::new();
        let mut binds = Vec::new();
        for b in &info.tele {
            let mut nb = b.clone();
            nb.implicit = true;
            nb.mult = Mult::Erased;
            binds.push(nb);
            params_t.push(Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            });
        }
        let self_ty = Term {
            kind: TermKind::Con,
            name: name.to_string(),
            args: params_t.clone(),
            ..Term::default()
        };
        let span = self.data_decls[name].span;
        let self_bind = Binding {
            name: self_n.clone(),
            mult: Mult::Unrestricted,
            ty: Some(Box::new(self_ty.clone())),
            implicit: false,
            instance: info.class,
            span,
        };
        let pattern = Pattern {
            kind: PatternKind::Ctor,
            name: ci.name.clone(),
            args: ci
                .fields
                .iter()
                .map(|f| Pattern {
                    kind: PatternKind::Var,
                    name: f.name.clone(),
                    lit: f.name.clone(),
                    ..Pattern::default()
                })
                .collect(),
            ..Pattern::default()
        };
        let mut out = Vec::new();
        for (i, f) in ci.fields.iter().enumerate() {
            let pname = format!("{name}.{}", f.name);
            if self.globals.contains_key(&pname) {
                return Err(KernelError::type_err(
                    span,
                    format!("the projection {pname} of {name} clashes with another declaration"),
                ));
            }
            let self_var = Term {
                kind: TermKind::Var,
                name: self_n.clone(),
                ty: Some(Box::new(self_ty.clone())),
                ..Term::default()
            };
            let res = field_type(&info, &ci, i, &params_t, &self_var);
            let field_var = Term {
                kind: TermKind::Var,
                name: f.name.clone(),
                ty: f.ty.clone(),
                ..Term::default()
            };
            let body = Term {
                kind: TermKind::Match,
                args: vec![self_var],
                ty: Some(Box::new(res.clone())),
                cases: vec![Case {
                    pattern: Some(pattern.clone()),
                    body: Some(Box::new(field_var)),
                    span,
                }],
                ..Term::default()
            };
            let mut dparams = binds.clone();
            dparams.push(self_bind.clone());
            let d = Decl {
                kind: "fn".to_string(),
                name: pname.clone(),
                modifiers: vec!["total".to_string()],
                params: dparams,
                result: Some(Box::new(res)),
                effect: Row::empty(),
                grade: Grade::zero(),
                body: Some(Box::new(body)),
                span,
                ..Decl::default()
            };
            self.globals.insert(pname, signature_of(&d));
            out.push(d);
        }
        Ok(out)
    }

    fn register_class(&mut self, sd: &SynDecl) -> Result<(), KernelError> {
        let mk_name = format!("{}.mk", sd.name);
        let ci = self.ctor_info[&mk_name].clone();
        for f in &ci.fields {
            if f.instance {
                continue;
            }
            if let Some(prev) = self.methods.get(&f.name) {
                return Err(KernelError::type_err(
                    sd.span,
                    format!(
                        "method {} of {} is also a method of {}",
                        f.name,
                        sd.name,
                        prev.strip_suffix(&format!(".{}", f.name)).unwrap_or(prev)
                    ),
                ));
            }
            self.methods
                .insert(f.name.clone(), format!("{}.{}", sd.name, f.name));
        }
        let mut defaults = det_map();
        for c in &sd.clauses {
            let Some(j) = ci
                .fields
                .iter()
                .position(|f| f.name == c.name && !f.instance)
            else {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "{} defines a default for {}, which is not one of its methods",
                        sd.name, c.name
                    ),
                ));
            };
            if defaults.contains_key(&c.name) {
                return Err(KernelError::type_err(
                    c.span,
                    format!("{} defines the default of {} twice", sd.name, c.name),
                ));
            }
            defaults.insert(c.name.clone(), c.clone());
            let dname = default_name(&sd.name, &c.name);
            if self.globals.contains_key(&dname) {
                return Err(KernelError::type_err(
                    c.span,
                    format!("the default {dname} clashes with another declaration"),
                ));
            }
            let (params, mut ty) = self.default_signature(&sd.name, j);
            for b in params.into_iter().rev() {
                ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![b],
                    args: vec![ty],
                    ty: Some(Box::new(type_sort(0))),
                    ..Term::default()
                };
            }
            self.globals.insert(dname, ty);
        }
        self.class_defaults.insert(sd.name.clone(), defaults);
        Ok(())
    }

    fn default_signature(&self, class: &str, i: usize) -> (Vec<Binding>, Term) {
        let info = &self.data[class];
        let ci = &self.ctor_info[&info.ctors[0]];
        let mut params = Vec::new();
        let mut args = Vec::new();
        for b in &info.tele {
            let mut nb = b.clone();
            nb.implicit = true;
            nb.mult = Mult::Erased;
            params.push(nb);
            args.push(Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            });
        }
        let self_n = self_name(info, ci);
        let self_ty = Term {
            kind: TermKind::Con,
            name: class.to_string(),
            args: args.clone(),
            ..Term::default()
        };
        params.push(Binding {
            name: self_n.clone(),
            mult: Mult::Unrestricted,
            ty: Some(Box::new(self_ty.clone())),
            implicit: false,
            instance: true,
            span: Span::ZERO,
        });
        let self_v = Term {
            kind: TermKind::Var,
            name: self_n,
            ty: Some(Box::new(self_ty)),
            ..Term::default()
        };
        let ft = field_type(info, ci, i, &args, &self_v);
        (params, ft)
    }

    fn elab_defaults(&mut self, sd: &SynDecl) -> Result<Vec<Decl>, KernelError> {
        let info = self.data[&sd.name].clone();
        let ci = self.ctor_info[&info.ctors[0]].clone();
        let defaults = self
            .class_defaults
            .get(&sd.name)
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for (i, f) in ci.fields.iter().enumerate() {
            let Some(c) = defaults.get(&f.name) else {
                continue;
            };
            let (params, ty) = self.default_signature(&sd.name, i);
            let locals: Vec<(String, Term, Mult)> = params
                .iter()
                .map(|b| {
                    (
                        b.name.clone(),
                        b.ty.as_deref().cloned().unwrap_or_else(unit_type),
                        b.mult,
                    )
                })
                .collect();
            let d = self.elab_method(
                &default_name(&sd.name, &f.name),
                &params,
                &sd.name,
                &f.name,
                ty,
                c,
                &locals,
            )?;
            out.push(d);
        }
        Ok(out)
    }

    fn register_laws(&mut self, sd: &SynDecl) -> Result<(), KernelError> {
        let info = self.data[&sd.name].clone();
        let ci = self.ctor_info[&info.ctors[0]].clone();
        let self_n = self_name(&info, &ci);
        let mut params = Vec::new();
        let mut args = Vec::new();
        for b in &info.tele {
            let mut nb = b.clone();
            nb.implicit = true;
            nb.mult = Mult::Erased;
            params.push(nb);
            args.push(Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            });
        }
        let self_ty = Term {
            kind: TermKind::Con,
            name: sd.name.clone(),
            args,
            ..Term::default()
        };
        params.push(Binding {
            name: self_n.clone(),
            mult: Mult::Unrestricted,
            ty: Some(Box::new(self_ty)),
            implicit: false,
            instance: true,
            span: sd.span,
        });
        let base_locals: Vec<(String, Term, Mult)> = params
            .iter()
            .map(|b| {
                (
                    b.name.clone(),
                    b.ty.as_deref().cloned().unwrap_or_else(unit_type),
                    b.mult,
                )
            })
            .collect();
        let mut law_names = Vec::new();
        for w in &sd.where_decls {
            if w.kind != DeclKind::Theorem
                || w.proof.is_some()
                || w.attributes.len() != 1
                || w.attributes[0].args.len() != 1
                || !has_syntax_attr(&w.attributes, "law")
            {
                return Err(KernelError::type_err(
                    w.span,
                    format!(
                        "a law of class {} is written `@[law] theorem name binders : statement`, without a proof",
                        sd.name
                    ),
                ));
            }
            let name = format!("{}.{}", sd.name, w.name);
            if self.globals.contains_key(&name) || law_names.contains(&name) {
                return Err(KernelError::type_err(
                    w.span,
                    format!("the law {name} clashes with another declaration"),
                ));
            }
            if w.binders.iter().any(|b| b.name == self_n) {
                return Err(KernelError::type_err(
                    w.span,
                    format!("law {name} binds {self_n}, the name of its class's instance"),
                ));
            }
            let mut lparams = params.clone();
            let mut llocals = base_locals.clone();
            for sb in &w.binders {
                let b = self.elab_binder(sb, &llocals, &det_set())?;
                let bt = b.ty.as_deref().cloned().unwrap_or_else(unit_type);
                llocals.push((b.name.clone(), bt, b.mult));
                lparams.push(b);
            }
            let result = self.elab_type(w.result.as_ref(), &llocals, &det_set())?;
            let d = Decl {
                kind: "theorem".to_string(),
                name: name.clone(),
                modifiers: vec![MOD_CLASS_LAW.to_string()],
                params: lparams,
                result: result.map(Box::new),
                span: w.span,
                ..Decl::default()
            };
            if theorem_goal(&d).is_none() {
                return Err(KernelError::type_err(
                    w.span,
                    format!("law {name} does not state a proposition of the refinement logic"),
                ));
            }
            self.globals.insert(name.clone(), signature_of(&d));
            self.decls.insert(name.clone(), d);
            law_names.push(name);
        }
        if let Some(di) = self.data.get_mut(&sd.name) {
            di.laws = law_names;
        }
        Ok(())
    }

    fn class_law_decls(&self, d: &mut Decl) -> Vec<Decl> {
        let laws = self
            .data
            .get(&d.name)
            .map(|i| i.laws.clone())
            .unwrap_or_default();
        let mut out = Vec::new();
        for name in laws {
            if let Some(ld) = self.decls.get(&name) {
                d.fields.push(Field {
                    name: name.clone(),
                    ty: None,
                    span: ld.span,
                });
                out.push(ld.clone());
            }
        }
        out
    }

    fn register_instance(&mut self, idx: usize, sd: &SynDecl) -> Result<(), KernelError> {
        let (binds, locals) = self.decl_binders(sd)?;
        let head = self
            .elab_type(sd.result.as_ref(), &locals, &det_set())?
            .ok_or_else(|| KernelError::type_err(sd.span, "instance missing class head"))?;
        let (class_name, st) = {
            let env = self.make_kenv();
            let ctx = self.make_ctx_with_locals(&env, &locals);
            let Some((info, _, st)) = self.structure_of(&ctx, &head) else {
                return Err(KernelError::type_err(
                    sd.span,
                    format!("instance of {head}: {head} is not a class"),
                ));
            };
            if !info.class {
                return Err(KernelError::type_err(
                    sd.span,
                    format!("instance of {head}: {head} is not a class"),
                ));
            }
            (info.name.clone(), st)
        };
        let name = if sd.name.is_empty() {
            self.instance_name(&class_name, &st)
        } else {
            if self.globals.contains_key(&sd.name) {
                return Err(KernelError::type_err(
                    sd.span,
                    format!("instance {} clashes with another declaration", sd.name),
                ));
            }
            sd.name.clone()
        };
        let inst = InstanceInfo {
            name: name.clone(),
            class: class_name.clone(),
            params: binds.clone(),
            head: st.clone(),
        };
        for other in &self.instances {
            if other.class == inst.class
                && let Some(common) = instances_overlap(other, &inst)
            {
                return Err(KernelError::type_err(
                    sd.span,
                    format!(
                        "instance {name} overlaps instance {}: both provide {common}",
                        other.name
                    ),
                ));
            }
        }
        let mut sig = st;
        for b in binds.iter().rev() {
            sig = Term {
                kind: TermKind::Pi,
                binds: vec![b.clone()],
                args: vec![sig],
                ty: Some(Box::new(type_sort(0))),
                ..Term::default()
            };
        }
        self.globals.insert(name.clone(), sig);
        let mk_name = format!("{class_name}.mk");
        let ci = self.ctor_info[&mk_name].clone();
        for (i, f) in ci.fields.iter().enumerate() {
            if f.instance {
                continue;
            }
            let m = format!("{name}.{}", f.name);
            if self.globals.contains_key(&m) {
                return Err(KernelError::type_err(
                    sd.span,
                    format!("the method {m} of instance {name} clashes with another declaration"),
                ));
            }
            let mut ty = self.method_type(&inst, i);
            for b in binds.iter().rev() {
                ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![b.clone()],
                    args: vec![ty],
                    ty: Some(Box::new(type_sort(0))),
                    ..Term::default()
                };
            }
            self.globals.insert(m, ty);
        }
        self.instances.push(inst.clone());
        self.instance_of.insert(idx, inst);
        Ok(())
    }

    fn instance_name(&self, class: &str, head: &Term) -> String {
        let mut base = String::from("inst");
        base.push_str(class.rsplit(['.', ':']).next().unwrap_or(class));
        for a in &head.args {
            match a.kind {
                TermKind::Con => {
                    base.push_str(a.name.rsplit(['.', ':']).next().unwrap_or(&a.name));
                }
                TermKind::Var if !a.name.is_empty() => {
                    let mut chars = a.name.chars();
                    if let Some(first) = chars.next() {
                        for u in first.to_uppercase() {
                            base.push(u);
                        }
                        base.push_str(chars.as_str());
                    }
                }
                _ => base.push_str(a.kind.as_str()),
            }
        }
        let mut name = base.clone();
        let mut n = 1usize;
        while self.globals.contains_key(&name) {
            name = format!("{base}{n}");
            n += 1;
        }
        name
    }

    fn method_type(&self, inst: &InstanceInfo, i: usize) -> Term {
        let info = &self.data[&inst.class];
        let ci = &self.ctor_info[&info.ctors[0]];
        let params: Vec<Term> = info
            .params
            .iter()
            .filter_map(|&p| inst.head.args.get(p).cloned())
            .collect();
        let self_t = self.instance_self(inst);
        field_type(info, ci, i, &params, &self_t)
    }

    fn instance_self(&self, inst: &InstanceInfo) -> Term {
        let head = Term {
            kind: TermKind::Var,
            name: inst.name.clone(),
            ty: self.globals.get(&inst.name).cloned().map(Box::new),
            ..Term::default()
        };
        if inst.params.is_empty() {
            return Term {
                ty: Some(Box::new(inst.head.clone())),
                ..head
            };
        }
        let mut args = Vec::with_capacity(1 + inst.params.len());
        args.push(head);
        for b in &inst.params {
            args.push(Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            });
        }
        Term {
            kind: TermKind::App,
            args,
            ty: Some(Box::new(inst.head.clone())),
            ..Term::default()
        }
    }

    fn solve_instances(&self, ms: &mut MetaStore) -> Result<(), KernelError> {
        let goals = std::mem::take(&mut ms.goals);
        for g in goals {
            if ms.sol.contains_key(&g.meta) {
                continue;
            }
            let (ty, pending) = ms.zonk(&g.ty);
            if pending {
                return Err(KernelError::type_err(
                    g.span,
                    format!("cannot determine which instance of {ty} is needed here"),
                ));
            }
            let locals: Vec<(String, Term, Mult)> = g
                .locals
                .iter()
                .map(|(n, t)| (n.clone(), t.clone(), Mult::Unrestricted))
                .collect();
            let inst = self.resolve_instance(&locals, &ty, g.span, 0)?;
            ms.sol.insert(g.meta, inst);
        }
        Ok(())
    }

    fn resolve_instance(
        &self,
        locals: &[(String, Term, Mult)],
        goal: &Term,
        span: Span,
        depth: usize,
    ) -> Result<Term, KernelError> {
        if depth > MAX_INSTANCE_DEPTH {
            return Err(KernelError::type_err(
                span,
                format!("instance search for {goal} exceeds depth {MAX_INSTANCE_DEPTH}"),
            ));
        }
        let env = self.make_kenv();
        let ctx = self.make_ctx_with_locals(&env, locals);
        let Some((info, _, st)) = self.structure_of(&ctx, goal) else {
            return Err(KernelError::type_err(
                span,
                format!("{goal} is not a class: no instance can be searched for it"),
            ));
        };
        if !info.class {
            return Err(KernelError::type_err(
                span,
                format!("{goal} is not a class: no instance can be searched for it"),
            ));
        }
        let info_name = info.name.clone();

        for (bname, bty, _) in locals.iter().rev() {
            let v = Term {
                kind: TermKind::Var,
                name: bname.clone(),
                ty: Some(Box::new(bty.clone())),
                span,
                ..Term::default()
            };
            if let Some(t) = self.local_instance(&ctx, &v, bty, &st, MAX_INSTANCE_DEPTH - depth) {
                return Ok(t);
            }
        }

        for inst in &self.instances {
            if inst.class != info_name {
                continue;
            }
            let mut ms = MetaStore::new();
            let (head, mut args) = instantiate_instance(inst, &mut ms);
            if ms.unify(&head, &st, &det_set(), Some(&ctx)).is_err() {
                continue;
            }
            let mut sub: DetHashMap<String, Term> = det_map();
            for (i, b) in inst.params.iter().enumerate() {
                if !b.instance {
                    let (a, open) = ms.zonk(args[i].as_ref().unwrap());
                    if open {
                        return Err(KernelError::type_err(
                            span,
                            format!(
                                "instance {} for {st} leaves its parameter {} undetermined",
                                inst.name, b.name
                            ),
                        ));
                    }
                    args[i] = Some(a.clone());
                    sub.insert(b.name.clone(), a);
                } else {
                    let need = subst_many(b.ty.as_deref().unwrap(), &sub);
                    let a = self
                        .resolve_instance(locals, &need, span, depth + 1)
                        .map_err(|e| {
                            KernelError::type_err(
                                span,
                                format!(
                                    "instance {} for {st} needs an instance of {need}: {e}",
                                    inst.name
                                ),
                            )
                        })?;
                    args[i] = Some(a.clone());
                    sub.insert(b.name.clone(), a);
                }
            }
            let head_var = Term {
                kind: TermKind::Var,
                name: inst.name.clone(),
                ty: self.globals.get(&inst.name).cloned().map(Box::new),
                span,
                ..Term::default()
            };
            if args.is_empty() {
                return Ok(Term {
                    ty: Some(Box::new(st)),
                    ..head_var
                });
            }
            let mut app_args = Vec::with_capacity(1 + args.len());
            app_args.push(head_var);
            for a in args {
                app_args.push(a.unwrap());
            }
            return Ok(Term {
                kind: TermKind::App,
                args: app_args,
                ty: Some(Box::new(st)),
                span,
                ..Term::default()
            });
        }
        Err(KernelError::type_err(span, format!("no instance of {st}")))
    }

    fn local_instance(
        &self,
        ctx: &Ctx<'_>,
        v: &Term,
        ty: &Term,
        goal: &Term,
        budget: usize,
    ) -> Option<Term> {
        if budget == 0 {
            return None;
        }
        let (info, ci, st) = self.structure_of(ctx, ty)?;
        if !info.class {
            return None;
        }
        if def_eq_in(ctx, &st, goal) {
            return Some(v.clone());
        }
        let params: Vec<Term> = info
            .params
            .iter()
            .filter_map(|&p| st.args.get(p).cloned())
            .collect();
        for (i, f) in ci.fields.iter().enumerate() {
            if !f.instance {
                continue;
            }
            let sup = self.projection_app(info, ci, i, &params, v);
            let sup_ty = sup.ty.as_deref()?.clone();
            if let Some(found) = self.local_instance(ctx, &sup, &sup_ty, goal, budget - 1) {
                return Some(found);
            }
        }
        None
    }

    fn projection_app(
        &self,
        info: &DataInfo,
        ci: &CtorInfo,
        i: usize,
        params: &[Term],
        self_t: &Term,
    ) -> Term {
        let name = format!("{}.{}", info.name, ci.fields[i].name);
        let head = Term {
            kind: TermKind::Var,
            name: name.clone(),
            ty: self.globals.get(&name).cloned().map(Box::new),
            span: self_t.span,
            ..Term::default()
        };
        let mut args = Vec::with_capacity(2 + params.len());
        args.push(head);
        args.extend_from_slice(params);
        args.push(self_t.clone());
        let ty = field_type(info, ci, i, params, self_t);
        Term {
            kind: TermKind::App,
            span: self_t.span,
            args,
            ty: Some(Box::new(ty)),
            effect: self_t.effect.clone(),
            grade: self_t.grade.clone(),
            ..Term::default()
        }
    }

    fn elab_instance(&mut self, idx: usize, sd: &SynDecl) -> Result<Vec<Decl>, KernelError> {
        let inst = self.instance_of[&idx].clone();
        let info = self.data[&inst.class].clone();
        let ci = self.ctor_info[&info.ctors[0]].clone();
        let locals: Vec<(String, Term, Mult)> = inst
            .params
            .iter()
            .map(|b| {
                (
                    b.name.clone(),
                    b.ty.as_deref().cloned().unwrap_or_else(unit_type),
                    b.mult,
                )
            })
            .collect();
        let mut clauses: DetHashMap<String, SynClause> = det_map();
        for c in &sd.clauses {
            if !ci.fields.iter().any(|f| f.name == c.name && !f.instance) {
                return Err(KernelError::type_err(
                    c.span,
                    format!("{} is not a method of {}", c.name, inst.class),
                ));
            }
            if clauses.contains_key(&c.name) {
                return Err(KernelError::type_err(
                    c.span,
                    format!("instance {} defines {} twice", inst.name, c.name),
                ));
            }
            clauses.insert(c.name.clone(), c.clone());
        }
        let params_t: Vec<Term> = info
            .params
            .iter()
            .filter_map(|&p| inst.head.args.get(p).cloned())
            .collect();
        let ctor = Term {
            kind: TermKind::Var,
            name: ci.name.clone(),
            ty: self.globals.get(&ci.name).cloned().map(Box::new),
            span: sd.span,
            ..Term::default()
        };
        let mut val_args = Vec::with_capacity(1 + params_t.len() + ci.fields.len());
        val_args.push(ctor);
        val_args.extend(params_t.clone());

        let mut out = Vec::new();
        for (i, f) in ci.fields.iter().enumerate() {
            let ty = self.method_type(&inst, i);
            if f.instance {
                let sup = self.resolve_instance(&locals, &ty, sd.span, 0)?;
                val_args.push(sup);
                continue;
            }
            let d = if let Some(c) = clauses.get(&f.name) {
                self.elab_method(
                    &format!("{}.{}", inst.name, f.name),
                    &inst.params,
                    &inst.class,
                    &f.name,
                    ty.clone(),
                    c,
                    &locals,
                )?
            } else {
                let def = default_name(&inst.class, &f.name);
                let Some(def_ty) = self.globals.get(&def).cloned() else {
                    return Err(KernelError::type_err(
                        sd.span,
                        format!(
                            "instance {} does not define the method {} of {}",
                            inst.name, f.name, inst.class
                        ),
                    ));
                };
                self.default_method(&inst, &f.name, &def, def_ty, &params_t, ty.clone(), sd.span)
            };
            self.globals.insert(d.name.clone(), signature_of(&d));
            let mut ref_t = Term {
                kind: TermKind::Var,
                name: d.name.clone(),
                ty: self.globals.get(&d.name).cloned().map(Box::new),
                span: d.span,
                ..Term::default()
            };
            if !inst.params.is_empty() {
                let mut rargs = Vec::with_capacity(1 + inst.params.len());
                rargs.push(ref_t);
                for b in &inst.params {
                    rargs.push(Term {
                        kind: TermKind::Var,
                        name: b.name.clone(),
                        ty: b.ty.clone(),
                        ..Term::default()
                    });
                }
                ref_t = Term {
                    kind: TermKind::App,
                    args: rargs,
                    ty: Some(Box::new(ty)),
                    span: d.span,
                    ..Term::default()
                };
            }
            val_args.push(ref_t);
            out.push(d);
        }

        let value = Term {
            kind: TermKind::App,
            args: val_args,
            ty: Some(Box::new(inst.head.clone())),
            span: sd.span,
            ..Term::default()
        };
        let proofs: Vec<Field> = info
            .laws
            .iter()
            .map(|law| Field {
                name: format!("{}.{}", inst.name, law_short_name(&info.name, law)),
                ty: None,
                span: sd.span,
            })
            .collect();
        out.push(Decl {
            kind: "fn".to_string(),
            name: inst.name,
            modifiers: vec!["instance".to_string()],
            params: inst.params,
            result: Some(Box::new(inst.head)),
            effect: Row::empty(),
            grade: Grade::zero(),
            body: Some(Box::new(value)),
            fields: proofs,
            span: sd.span,
            ..Decl::default()
        });
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn default_method(
        &self,
        inst: &InstanceInfo,
        m: &str,
        def: &str,
        def_ty: Term,
        params: &[Term],
        mut ty: Term,
        span: Span,
    ) -> Decl {
        let mut d = Decl {
            kind: "fn".to_string(),
            name: format!("{}.{m}", inst.name),
            params: inst.params.clone(),
            effect: Row::empty(),
            grade: Grade::zero(),
            span,
            ..Decl::default()
        };
        let mut call_args = vec![Term {
            kind: TermKind::Var,
            name: def.to_string(),
            ty: Some(Box::new(def_ty)),
            ..Term::default()
        }];
        call_args.extend_from_slice(params);
        call_args.push(self.instance_self(inst));
        let mut i = 0usize;
        loop {
            let cur = unwrap_computation(&ty).clone();
            let Some((b, rest)) = pi_head(&cur) else {
                ty = cur;
                break;
            };
            d.effect = row_union(&d.effect, &latent_row(&cur));
            let arg_name = format!("$arg{i}");
            i += 1;
            let v = Term {
                kind: TermKind::Var,
                name: arg_name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            };
            d.params.push(Binding {
                name: arg_name,
                mult: b.mult,
                ty: b.ty.clone(),
                implicit: b.implicit,
                instance: b.instance,
                span,
            });
            call_args.push(v.clone());
            ty = subst_term(&rest, &b.name, &v);
        }
        let call = Term {
            kind: TermKind::App,
            args: call_args,
            ty: Some(Box::new(ty.clone())),
            effect: d.effect.clone(),
            span,
            ..Term::default()
        };
        d.result = Some(Box::new(ty));
        d.body = Some(Box::new(call));
        d
    }

    #[allow(clippy::too_many_arguments)]
    fn elab_method(
        &mut self,
        name: &str,
        params: &[Binding],
        class: &str,
        method: &str,
        mut ty: Term,
        c: &SynClause,
        base_locals: &[(String, Term, Mult)],
    ) -> Result<Decl, KernelError> {
        let mut d = Decl {
            kind: "fn".to_string(),
            name: name.to_string(),
            params: params.to_vec(),
            effect: Row::empty(),
            span: c.span,
            ..Decl::default()
        };
        let mut body = c.body.clone();
        let mut match_wrappers: Vec<Expr> = Vec::new();
        let mut i = 0usize;
        while i < c.patterns.len() || is_implicit_pi(&ty) {
            let cur = unwrap_computation(&ty).clone();
            let Some((b, rest)) = pi_head(&cur) else {
                return Err(KernelError::type_err(
                    c.span,
                    format!(
                        "method {method} of {class} takes {i} arguments, not {}",
                        c.patterns.len()
                    ),
                ));
            };
            d.effect = latent_row(&cur);
            let pname = if !b.implicit {
                let p = &c.patterns[i];
                i += 1;
                if p.kind == SynPatternKind::Ident && !self.ctors.contains_key(&self.canon(&p.name))
                {
                    p.name.clone()
                } else {
                    let arg_n = format!("$arg{i}");
                    let mut m = Expr::empty(ExprKind::Match, p.span);
                    let mut sc = Expr::empty(ExprKind::Ident, p.span);
                    sc.name = arg_n.clone();
                    m.scrut = Some(Box::new(sc));
                    m.cases.push(hi_syntax::MatchCase {
                        patterns: vec![p.clone()],
                        body: Expr::empty(ExprKind::Lit, p.span),
                        span: p.span,
                    });
                    match_wrappers.push(m);
                    arg_n
                }
            } else {
                b.name.clone()
            };
            let param = Binding {
                name: pname.clone(),
                mult: b.mult,
                ty: b.ty.clone(),
                implicit: b.implicit,
                instance: b.instance,
                span: c.span,
            };
            d.params.push(param);
            ty = subst_term(
                &rest,
                &b.name,
                &Term {
                    kind: TermKind::Var,
                    name: pname,
                    ty: b.ty.clone(),
                    ..Term::default()
                },
            );
        }
        for mut m in match_wrappers.into_iter().rev() {
            m.cases[0].body = body;
            body = m;
        }
        if ty.kind == TermKind::Computation {
            d.effect = row_union(&d.effect, &ty.effect);
        }
        d.result = Some(Box::new(ty.clone()));
        let mut locals = base_locals.to_vec();
        for b in &d.params[params.len()..] {
            locals.push((
                b.name.clone(),
                b.ty.as_deref().cloned().unwrap_or_else(unit_type),
                b.mult,
            ));
        }
        self.row_expect = d.effect.clone();
        let t = self.check_expr(&locals, &body, d.result.as_deref())?;
        if !row_includes(&d.effect, &t.effect) {
            return Err(KernelError::type_err(
                c.span,
                format!("method {method} of {name} performs {} outside {}", t.effect, d.effect),
            ));
        }
        d.grade = t.grade.clone();
        d.body = Some(Box::new(t));
        Ok(d)
    }

    fn elab_instance_laws(&mut self, idx: usize, sd: &SynDecl) -> Result<(), KernelError> {
        let inst = self.instance_of[&idx].clone();
        let info = self.data[&inst.class].clone();
        let idecl = self.decls[&inst.name].clone();
        let mut given: DetHashMap<String, SynDecl> = det_map();
        for w in &sd.where_decls {
            let full = format!("{}.{}", inst.class, w.name);
            if !info.laws.contains(&full) {
                return Err(KernelError::type_err(
                    w.span,
                    format!("{} is not a law of {}", w.name, inst.class),
                ));
            }
            if given.contains_key(&w.name) {
                return Err(KernelError::type_err(
                    w.span,
                    format!("instance {} proves {} twice", inst.name, w.name),
                ));
            }
            given.insert(w.name.clone(), w.clone());
        }
        for law_name in &info.laws {
            let law = self.decls[law_name].clone();
            let n = class_law_instance_pos(&law, &info)?;
            let (params, result) = instantiate_class_law(&info, n, &law, &idecl)?;
            let short = law_short_name(&info.name, law_name);
            let w = given.get(short);
            let span = w.map_or(sd.span, |x| x.span);
            let mut d = Decl {
                kind: "theorem".to_string(),
                name: format!("{}.{short}", inst.name),
                modifiers: vec![MOD_INSTANCE_LAW.to_string()],
                params,
                result: Some(Box::new(result)),
                span,
                ..Decl::default()
            };
            let goal = theorem_goal(&d).ok_or_else(|| {
                KernelError::type_err(
                    span,
                    format!("law {law_name} does not state a proposition at {}", inst.name),
                )
            })?;
            self.budget = 0;
            self.solvers.clear();
            let c = decl_context(&d);
            let proof_res = {
                let env = self.make_kenv();
                let limit = env.decls_len;
                let mut tp = TacticProver::new(&env, limit, self.file);
                let canon_fn = |s: &str| self.canon(s);
                tp.canon = Some(&canon_fn);
                let p = match w.and_then(|x| x.proof.as_ref()) {
                    None => tp.prove(&goal, &c, &[]),
                    Some(sp) if sp.kind == SynProofKind::Term && sp.term.is_some() => {
                        self.proof_term_with_env(&env, &goal, &c, sp.term.as_ref().unwrap())
                    }
                    Some(sp) => {
                        let tacs = self.canon_tactics(&sp.tactics);
                        tp.prove(&goal, &c, &tacs)
                    }
                };
                p.and_then(|mut pr| {
                    pr.goal = goal.to_string();
                    d.proof = Some(Box::new(pr));
                    ProofEnv::new(&env).check_theorem(&d)?;
                    Ok(())
                })
            };
            if let Err(e) = proof_res {
                return Err(KernelError::type_err(
                    span,
                    format!(
                        "instance {} does not satisfy the law {short} ({goal}): {e}",
                        inst.name
                    ),
                ));
            }
            self.admit(d)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Theorems & Formula Lowering
    // -----------------------------------------------------------------------

    fn elab_theorem(
        &mut self,
        d: &mut Decl,
        locals: &[(String, Term, Mult)],
        sd: &SynDecl,
    ) -> Result<(), KernelError> {
        let Some(goal) = theorem_goal(d) else {
            let Some(sp) = sd.proof.as_ref() else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "the statement {} is not a proposition; prove it with a value of that type",
                        d.result
                            .as_deref()
                            .map_or_else(|| "()".to_string(), ToString::to_string)
                    ),
                ));
            };
            if sp.kind != SynProofKind::Term || sp.term.is_none() {
                return Err(KernelError::type_err(
                    d.span,
                    "the statement is not a proposition; prove it with a value of that type",
                ));
            }
            let body = self.check_expr(locals, sp.term.as_ref().unwrap(), d.result.as_deref())?;
            d.body = Some(Box::new(body));
            d.proof = Some(Box::new(Proof {
                kind: ProofKind::Exact,
                span: sp.span,
                ..Proof::default()
            }));
            return Ok(());
        };
        let is_integer_law = d
            .params
            .iter()
            .all(|b| b.ty.as_deref().is_some_and(is_int_type));
        if d.has_attr("law") && !is_integer_law {
            let pred = sd.result.as_ref().and_then(|r| r.pred.as_ref());
            self.elab_law_sides(d, locals, pred)?;
        }
        let c = decl_context(d);
        let env = self.make_kenv();
        let limit = env.decls_len;
        let canon_fn = |s: &str| self.canon(s);
        let mut tp = TacticProver::new(&env, limit, self.file)
            .with_budget(self.budget)
            .with_solvers(self.solvers.clone());
        tp.canon = Some(&canon_fn);
        let mut proof = match sd.proof.as_ref() {
            None => tp.prove(&goal, &c, &[]),
            Some(sp) if sp.kind == SynProofKind::Term && sp.term.is_some() => {
                self.proof_term_with_env(&env, &goal, &c, sp.term.as_ref().unwrap())
            }
            Some(sp) => {
                if sp.tactics.is_empty() {
                    return Err(KernelError::type_err(d.span, "empty proof block"));
                }
                let tacs = self.canon_tactics(&sp.tactics);
                tp.prove(&goal, &c, &tacs)
            }
        }
        .map_err(|e| KernelError::type_err(d.span, e.to_string()))?;
        proof.goal = goal.to_string();
        d.proof = Some(Box::new(proof));
        ProofEnv::new(&env)
            .check_theorem(d)
            .map_err(|e| KernelError::type_err(d.span, e.to_string()))?;
        Ok(())
    }

    fn elab_law_sides(
        &mut self,
        d: &mut Decl,
        locals: &[(String, Term, Mult)],
        f: Option<&SynFormula>,
    ) -> Result<(), KernelError> {
        let Some(f) = f else {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: the statement is not an equation", d.name),
            ));
        };
        if f.kind != SynFormulaKind::Binary || f.op != "=" || f.args.len() != 2 {
            return Err(KernelError::type_err(
                d.span,
                format!("law {}: the statement is not an equation", d.name),
            ));
        }
        let lhs_expr = formula_to_expr(&f.args[0])
            .map_err(|e| KernelError::type_err(d.span, format!("law {}: {e}", d.name)))?;
        let rhs_expr = formula_to_expr(&f.args[1])
            .map_err(|e| KernelError::type_err(d.span, format!("law {}: {e}", d.name)))?;
        let lhs = self
            .infer_expr(locals, &lhs_expr)
            .map_err(|e| KernelError::type_err(d.span, format!("law {}: {e}", d.name)))?;
        let rhs = self
            .infer_expr(locals, &rhs_expr)
            .map_err(|e| KernelError::type_err(d.span, format!("law {}: {e}", d.name)))?;
        d.law_lhs = Some(Box::new(lhs));
        d.law_rhs = Some(Box::new(rhs));
        Ok(())
    }

    fn proof_term_with_env(
        &self,
        env: &KEnv<'_>,
        goal: &Formula,
        c: &hi_kernel::proofcheck::PCtx,
        x: &Expr,
    ) -> Result<Proof, KernelError> {
        match x.kind {
            ExprKind::Refl => {
                if !trivial(goal) {
                    return Err(KernelError::msg(format!(
                        "refl does not prove {goal}: its sides are not equal"
                    )));
                }
                Ok(Proof {
                    kind: ProofKind::Refl,
                    span: x.span,
                    ..Proof::default()
                })
            }
            ExprKind::Assume => {
                let pred = x
                    .pred
                    .as_ref()
                    .ok_or_else(|| KernelError::type_err(x.span, "assume missing predicate"))?;
                let canon_fn = |n: &str| -> String {
                    if c.vars.contains_key(n) {
                        n.to_string()
                    } else {
                        self.canon(n)
                    }
                };
                let float_fn = |n: &str| -> bool {
                    c.vars.get(n).is_some_and(float_valued)
                        || self
                            .globals
                            .get(&self.canon(n))
                            .is_some_and(float_valued)
                };
                let f = lower_formula(
                    pred,
                    &FormulaScope {
                        canon: &canon_fn,
                        is_float: &float_fn,
                    },
                )?;
                let key = hi_kernel::formula::formula_key(&f);
                for h in &c.hyps {
                    if let Ok(hf) = parse_formula(h)
                        && hi_kernel::formula::formula_key(&hf) == key
                    {
                        return Ok(Proof {
                            kind: ProofKind::Assumption,
                            formula: h.clone(),
                            span: x.span,
                            ..Proof::default()
                        });
                    }
                }
                Err(KernelError::type_err(
                    pred.span,
                    format!("{f} is not a hypothesis in context"),
                ))
            }
            ExprKind::By => {
                let mut tp = TacticProver::new(env, env.decls_len, self.file)
                    .with_budget(self.budget)
                    .with_solvers(self.solvers.clone());
                let canon_fn = |s: &str| self.canon(s);
                tp.canon = Some(&canon_fn);
                let tacs = self.canon_tactics(&x.tactics);
                tp.prove(goal, c, &tacs)
            }
            other => Err(KernelError::msg(format!("{other} is not a proof of {goal}"))),
        }
    }

    fn canon_tactics(&self, ts: &[Tactic]) -> Vec<Tactic> {
        ts.iter()
            .map(|t| {
                let mut nt = t.clone();
                for a in &mut nt.args {
                    let c = self.canon(a);
                    if c != *a && self.decls.contains_key(&c) {
                        *a = c;
                    }
                }
                nt
            })
            .collect()
    }

    fn lower_scoped(
        &self,
        f: &SynFormula,
        locals: &[(String, Term, Mult)],
        bound: &DetHashMap<String, Term>,
    ) -> Result<Formula, KernelError> {
        let canon_fn = |name: &str| -> String {
            if bound.contains_key(name) || locals.iter().any(|(n, _, _)| n == name) {
                return name.to_string();
            }
            let c = self.canon(name);
            if !self.globals.contains_key(&c)
                && builtin_type(&c).is_none()
                && let Some(p) = self.methods.get(&c)
            {
                return p.clone();
            }
            c
        };
        let float_fn = |name: &str| -> bool {
            if let Some(t) = bound.get(name) {
                return float_valued(t);
            }
            if let Some((_, t, _)) = locals.iter().rev().find(|(n, _, _)| n == name) {
                return float_valued(t);
            }
            let c = self.canon(name);
            self.globals
                .get(&c)
                .cloned()
                .or_else(|| builtin_type(&c))
                .as_ref()
                .is_some_and(float_valued)
        };
        let lowered = lower_formula(
            f,
            &FormulaScope {
                canon: &canon_fn,
                is_float: &float_fn,
            },
        )?;
        self.complete_methods(&lowered, locals)
            .map_err(|e| KernelError::type_err(f.span, e.to_string()))
    }

    fn complete_methods(
        &self,
        f: &Formula,
        locals: &[(String, Term, Mult)],
    ) -> Result<Formula, KernelError> {
        if locals.is_empty() {
            return Ok(f.clone());
        }
        let env = self.make_kenv();
        let ctx = self.make_ctx_with_locals(&env, locals);
        map_formula_apps(f, &|head, args| {
            let Some((info, ci, i)) = self.projection_of(head) else {
                return Ok(None);
            };
            if !info.class || ci.fields[i].instance {
                return Ok(None);
            }
            let unit = unit_type();
            let field_ty = ci.fields[i].ty.as_deref().unwrap_or(&unit);
            if args.len() != explicit_arity(field_ty) {
                return Ok(None);
            }
            let inst = self.scope_instance(&ctx, locals, &info.name)?;
            let mut full = Vec::with_capacity(1 + args.len());
            full.push(inst);
            full.extend_from_slice(args);
            Ok(Some(app_atom(head, &full)))
        })
    }

    fn scope_instance(
        &self,
        ctx: &Ctx<'_>,
        locals: &[(String, Term, Mult)],
        class: &str,
    ) -> Result<LinExpr, KernelError> {
        let mut found: Vec<String> = Vec::new();
        fn search(
            e: &Elaborator,
            ctx: &Ctx<'_>,
            atom: &str,
            ty: &Term,
            class: &str,
            budget: usize,
            found: &mut Vec<String>,
        ) {
            if budget == 0 {
                return;
            }
            let Some((info, ci, st)) = e.structure_of(ctx, ty) else {
                return;
            };
            if !info.class {
                return;
            }
            if info.name == class {
                if !found.iter().any(|x| x == atom) {
                    found.push(atom.to_string());
                }
                return;
            }
            let params: Vec<Term> = info
                .params
                .iter()
                .filter_map(|&p| st.args.get(p).cloned())
                .collect();
            let self_t = Term {
                kind: TermKind::Var,
                name: atom.to_string(),
                ty: Some(Box::new(st)),
                ..Term::default()
            };
            for (i, f) in ci.fields.iter().enumerate() {
                if f.instance {
                    let sup = e.projection_app(info, ci, i, &params, &self_t);
                    let sup_atom = app_atom(&format!("{}.{}", info.name, f.name), &[lin_atom(atom)])
                        .to_string();
                    if let Some(sup_ty) = sup.ty.as_deref() {
                        search(e, ctx, &sup_atom, sup_ty, class, budget - 1, found);
                    }
                }
            }
        }
        for (name, ty, _) in locals.iter().rev() {
            search(self, ctx, name, ty, class, MAX_INSTANCE_DEPTH, &mut found);
        }
        match found.len() {
            0 => Err(KernelError::msg(format!(
                "no instance of {class} is in scope; apply the method to one"
            ))),
            1 => Ok(lin_atom(&found[0])),
            _ => Err(KernelError::msg(format!(
                "instances {} of {class} are in scope; apply the method to one",
                found.join(", ")
            ))),
        }
    }

    // -----------------------------------------------------------------------
    // Bidirectional Expression Elaboration
    // -----------------------------------------------------------------------

    fn check_expr(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        if let Some(w_orig) = want {
            let mut w = unwrap_computation(w_orig).clone();
            if let Some(ref ms) = self.metas {
                w = ms.zonk(&w).0;
            }
            if let Some((b, rest)) = pi_head(&w)
                && b.implicit
                && !b.instance
                && !(x.kind == ExprKind::Lambda
                    && !x.binders.is_empty()
                    && x.binders[0].kind == BinderKind::Implicit)
            {
                return self.check_generalized(locals, x, &w, &b, &rest);
            }
            if x.kind == ExprKind::Lambda && w.kind == TermKind::Pi {
                return self.elab_lambda(locals, x, &w);
            }
        }

        let mut got = if x.kind == ExprKind::Ident
            && (self.implicit_head(locals, x) || polymorphic_local(locals, &x.name))
        {
            let mut app = Expr::empty(ExprKind::App, x.span);
            app.fn_expr = Some(Box::new(x.clone()));
            self.elab_app(locals, &app, want)?
        } else if x.kind == ExprKind::App && want.is_some() {
            self.elab_app(locals, x, want)?
        } else if want.is_some()
            && matches!(x.kind, ExprKind::Let | ExprKind::If | ExprKind::Match)
        {
            self.elab_branching(locals, x, want)?
        } else if want.is_some() && x.kind == ExprKind::Perform {
            self.elab_perform_at(locals, &x.name, &x.args, x.span, want)?
        } else if want.is_some() && x.kind == ExprKind::Pure {
            return self.check_expr(locals, x.value.as_deref().unwrap(), want);
        } else if want.is_some() && x.kind == ExprKind::Block {
            let lets = block_lets(x)?;
            self.check_expr(locals, &lets, want)?
        } else if want.is_some() && x.kind == ExprKind::Record {
            self.elab_record(locals, x, want)?
        } else if want.is_some() && x.kind == ExprKind::Field {
            if let Some(name) = self.qualified(locals, x) {
                let mut id = Expr::empty(ExprKind::Ident, x.span);
                id.name = name;
                return self.check_expr(locals, &id, want);
            }
            self.elab_field(locals, x, None)?
        } else if want.is_some() && x.kind == ExprKind::Tuple {
            self.elab_pair(locals, x, want)?
        } else if let Some(w_orig) = want
            && matches!(x.kind, ExprKind::Inl | ExprKind::Inr)
        {
            let sum_opt = {
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, locals);
                let s = whnf_type(&ctx, unwrap_computation(w_orig));
                (s.kind == TermKind::Sum && s.args.len() == 2).then_some(s)
            };
            if let Some(sum) = sum_opt {
                let is_inr = x.kind == ExprKind::Inr;
                let comp = if is_inr { &sum.args[1] } else { &sum.args[0] };
                let v = self.check_expr(locals, x.value.as_deref().unwrap(), Some(comp))?;
                let mut out = self.node(if is_inr { TermKind::Inr } else { TermKind::Inl }, x.span);
                out.effect = v.effect.clone();
                out.grade = v.grade.clone();
                out.args = vec![v];
                out.ty = Some(Box::new(sum));
                out
            } else {
                self.infer_expr(locals, x)?
            }
        } else {
            self.infer_expr(locals, x)?
        };

        let Some(mut want_ty) = want.cloned() else {
            return Ok(got);
        };
        if self.metas.is_some() {
            let (w, wp, g, gp) = {
                let ms = self.metas.as_ref().unwrap();
                let (w, wp) = ms.zonk(&want_ty);
                let (g, gp) = ms.zonk(got.ty.as_deref().unwrap_or(&unit_type()));
                (w, wp, g, gp)
            };
            if wp || gp {
                let mut ms = self.metas.take().unwrap();
                let res = {
                    let env = self.make_kenv();
                    let ctx = self.make_ctx_with_locals(&env, locals);
                    ms.unify(&w, &g, &det_set(), Some(&ctx))
                };
                self.metas = Some(ms);
                res.map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
                return Ok(got);
            }
            want_ty = w;
            got.ty = Some(Box::new(g));
        }
        let unit = unit_type();
        let got_ty = got.ty.as_deref().unwrap_or(&unit);
        // Fast path: identical simple base types (e.g. Int == Int, String == String, Bool == Bool)
        // skip building a full `KEnv` on every literal/expression check.
        if same_simple_base(got_ty, &want_ty) {
            return Ok(got);
        }
        let env = self.make_kenv();
        let ctx = self.make_ctx_with_locals(&env, locals);
        if !base_compatible(&ctx, got_ty, &want_ty) {
            let g = unwrap_computation(got_ty);
            let w = unwrap_computation(&want_ty);
            if g.kind == TermKind::Cap && w.kind == TermKind::Cap {
                let missing = w.value & !g.value;
                if missing != 0 {
                    return Err(KernelError::type_err(
                        got.span,
                        format!(
                            "the capability {g} lacks the rights {} that {w} needs",
                            hi_kernel::ast::rights_string(missing)
                        ),
                    ));
                }
            }
            if matches!(g.kind, TermKind::Type | TermKind::Prop | TermKind::SProp)
                && matches!(w.kind, TermKind::Type | TermKind::Prop | TermKind::SProp)
            {
                return Err(KernelError::type_err(
                    got.span,
                    format!("universe inconsistency: {got} has type {g}, which is not contained in {w}"),
                ));
            }
            return Err(KernelError::type_err(
                got.span,
                format!("expected {want_ty} but expression has type {got_ty}"),
            ));
        }
        Ok(got)
    }

    fn check_generalized(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: &Term,
        b: &Binding,
        rest: &Term,
    ) -> Result<Term, KernelError> {
        let mut name = b.name.clone();
        let mut i = 1usize;
        while locals.iter().any(|(n, _, _)| n == &name) || name == "_" {
            name = format!("{}'{i}", b.name);
            i += 1;
        }
        let bt = b.ty.as_deref().cloned().unwrap_or_else(|| type_sort(0));
        let nb = Binding {
            name: name.clone(),
            mult: Mult::Erased,
            ty: Some(Box::new(bt.clone())),
            implicit: true,
            instance: false,
            span: x.span,
        };
        let mut inner = locals.to_vec();
        inner.push((name.clone(), bt.clone(), Mult::Erased));
        let sub_rest = subst_term(
            rest,
            &b.name,
            &Term {
                kind: TermKind::Var,
                name,
                ty: Some(Box::new(bt)),
                ..Term::default()
            },
        );
        let body = self.check_expr(&inner, x, Some(&sub_rest))?;
        let mut out = self.node(TermKind::Lam, x.span);
        out.binds = vec![nb];
        out.args = vec![body];
        out.ty = Some(Box::new(want.clone()));
        Ok(out)
    }

    fn elab_lambda(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        pi: &Term,
    ) -> Result<Term, KernelError> {
        if x.binders.is_empty() || pi.binds.is_empty() {
            return self.infer_expr(locals, x);
        }
        let mut out = self.node(TermKind::Lam, x.span);
        let mut inner = locals.to_vec();
        let mut cur = pi.clone();
        let mut last = pi.clone();
        for (i, sb) in x.binders.iter().enumerate() {
            let Some((pb, rest)) = pi_head(&cur) else {
                return Err(KernelError::type_err(
                    x.span,
                    format!(
                        "the lambda takes {} arguments, its expected type {pi} fewer",
                        x.binders.len()
                    ),
                ));
            };
            last = cur.clone();
            let mut b = self.elab_binder(sb, &inner, &det_set())?;
            let pb_ty = pb.ty.as_deref().cloned().unwrap_or_else(unit_type);
            let b_ty = b.ty.as_deref().cloned().unwrap_or_else(|| pb_ty.clone());
            b.ty = Some(Box::new(b_ty.clone()));
            if self.metas.is_some() {
                let mut ms = self.metas.take().unwrap();
                let res = {
                    let env = self.make_kenv();
                    let ctx = self.make_ctx_with_locals(&env, &inner);
                    ms.unify(&b_ty, &pb_ty, &det_set(), Some(&ctx))
                };
                self.metas = Some(ms);
                if res.is_err() {
                    return Err(KernelError::type_err(
                        x.span,
                        format!("lambda binder {} has type {b_ty}, expected {pb_ty}", b.name),
                    ));
                }
            } else {
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, &inner);
                if !def_eq_in(&ctx, unwrap_computation(&b_ty), unwrap_computation(&pb_ty)) {
                    return Err(KernelError::type_err(
                        x.span,
                        format!("lambda binder {} has type {b_ty}, expected {pb_ty}", b.name),
                    ));
                }
            }
            b.mult = pb.mult;
            let b_var = Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: Some(Box::new(b_ty.clone())),
                ..Term::default()
            };
            inner.push((b.name.clone(), b_ty, b.mult));
            out.binds.push(b);
            cur = subst_term(&rest, &pb.name, &b_var);
            if i + 1 < x.binders.len() {
                cur = unwrap_computation(&cur).clone();
            }
        }
        let body = self.check_expr(&inner, x.body.as_deref().unwrap(), Some(&cur))?;
        out.args = vec![body];
        out.effect = last.effect;
        out.grade = last.grade;
        out.ty = Some(Box::new(pi.clone()));
        Ok(out)
    }

    fn infer_expr(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
    ) -> Result<Term, KernelError> {
        match x.kind {
            ExprKind::Ident => {
                if self.implicit_head(locals, x) {
                    let mut app = Expr::empty(ExprKind::App, x.span);
                    app.fn_expr = Some(Box::new(x.clone()));
                    return self.elab_app(locals, &app, None);
                }
                if let Some(t) = self.elab_ident(locals, x) {
                    return Ok(t);
                }
                if self.is_operation(&x.name) {
                    return self.elab_perform_at(locals, &x.name, &[], x.span, None);
                }
                Err(KernelError::type_err(
                    x.span,
                    format!("unbound name {}", x.name),
                ))
            }
            ExprKind::Type => {
                let mut sort_term = self
                    .elab_type(x.ty.as_ref(), locals, &det_set())?
                    .ok_or_else(|| KernelError::type_err(x.span, "missing type term"))?;
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, locals);
                let ty = infer(&ctx, &sort_term)?;
                sort_term.ty = Some(Box::new(ty));
                Ok(sort_term)
            }
            ExprKind::Lit => {
                if x.lit == LitKind::Int && x.text == "()" {
                    let mut out = self.node(TermKind::Unit, x.span);
                    out.ty = Some(Box::new(unit_type()));
                    return Ok(out);
                }
                let mut out = self.node(TermKind::Lit, x.span);
                match x.lit {
                    LitKind::Int => {
                        out.name = "int".to_string();
                        out.text = x.text.clone();
                        let n = parse_num(&x.text).unwrap_or(0);
                        out.value = n as u64;
                        out.ty = Some(Box::new(con("Int")));
                    }
                    LitKind::Float => {
                        out.name = "float".to_string();
                        out.text = x.text.clone();
                        out.ty = Some(Box::new(con("Float")));
                    }
                    LitKind::String => {
                        out.name = "string".to_string();
                        out.text = x.text.clone();
                        out.ty = Some(Box::new(con("String")));
                    }
                    LitKind::Char => {
                        let ch = char_literal(&x.text)
                            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
                        out.name = "char".to_string();
                        out.text = x.text.clone();
                        out.value = ch as u64;
                        out.ty = Some(Box::new(con("Char")));
                    }
                    LitKind::Bool => {
                        out.name = "bool".to_string();
                        out.text = x.text.clone();
                        out.ty = Some(Box::new(bool_type()));
                    }
                }
                Ok(out)
            }
            ExprKind::Lambda => {
                let mut out = self.node(TermKind::Lam, x.span);
                let mut inner = locals.to_vec();
                for sb in &x.binders {
                    let b = self.elab_binder(sb, &inner, &det_set())?;
                    let bt = b.ty.as_deref().cloned().ok_or_else(|| {
                        KernelError::type_err(
                            x.span,
                            format!("lambda binder {} needs a type for synthesis", b.name),
                        )
                    })?;
                    inner.push((b.name.clone(), bt, b.mult));
                    out.binds.push(b);
                }
                let body = self.check_expr(&inner, x.body.as_deref().unwrap(), None)?;
                let body_ty = unwrap_computation(body.ty.as_deref().unwrap_or(&unit_type())).clone();
                out.effect = body.effect.clone();
                out.grade = body.grade.clone();
                out.args = vec![body];
                let mut pi = self.node(TermKind::Pi, x.span);
                pi.binds = out.binds.clone();
                pi.args = vec![body_ty];
                pi.effect = out.effect.clone();
                pi.grade = out.grade.clone();
                pi.ty = Some(Box::new(type_sort(0)));
                out.ty = Some(Box::new(pi));
                Ok(out)
            }
            ExprKind::App => self.elab_app(locals, x, None),
            ExprKind::Let | ExprKind::If | ExprKind::Match => self.elab_branching(locals, x, None),
            ExprKind::By => self.elab_by_expr(x),
            ExprKind::Comptime => self.elab_comptime(locals, x),
            ExprKind::Quote | ExprKind::Unquote => Err(KernelError::type_err(
                x.span,
                format!("{} is only valid inside a macro body", x.kind),
            )),
            ExprKind::Atomic | ExprKind::Synchronous => {
                let inner = self.infer_expr(locals, x.body.as_deref().unwrap())?;
                let mut out = self.node(TermKind::Atomic, x.span);
                out.name = x.kind.as_str().to_string();
                out.ty = inner.ty.clone();
                out.effect = row_union(&inner.effect, &ATOMIC_ROW());
                out.grade = grade_seq(&inner.grade, &Grade::one());
                out.args = vec![inner];
                Ok(out)
            }
            ExprKind::Handle => self.elab_handle(locals, x),
            ExprKind::Perform => self.elab_perform_at(locals, &x.name, &x.args, x.span, None),
            ExprKind::Resume => self.elab_resume(locals, x),
            ExprKind::Throw => {
                let mut arg = if let Some(payload) = exn_payload(&self.row_expect) {
                    let a = self.check_expr(locals, x.body.as_deref().unwrap(), Some(&payload))?;
                    let same = {
                        let env = self.make_kenv();
                        let ctx = self.make_ctx_with_locals(&env, locals);
                        def_eq_in(
                            &ctx,
                            unwrap_computation(a.ty.as_deref().unwrap_or(&unit_type())),
                            &payload,
                        )
                    };
                    if !same {
                        let mut cast = self.node(TermKind::Cast, x.body.as_deref().unwrap().span);
                        cast.effect = a.effect.clone();
                        cast.grade = a.grade.clone();
                        cast.args = vec![a, payload.clone()];
                        cast.ty = Some(Box::new(payload));
                        cast
                    } else {
                        a
                    }
                } else {
                    self.infer_expr(locals, x.body.as_deref().unwrap())?
                };
                let arg_ty = arg.ty.as_deref().cloned().unwrap_or_else(unit_type);
                let mut out = self.node(TermKind::Perform, x.span);
                out.name = "throw".to_string();
                out.effect = row_union(
                    &arg.effect,
                    &Row {
                        labels: vec![exn_label(&arg_ty)],
                        tail: String::new(),
                        closed: false,
                    },
                );
                out.grade = Grade::one();
                out.ty = Some(Box::new(con("Never")));
                let _ = &mut arg;
                out.args = vec![arg];
                Ok(out)
            }
            ExprKind::Drop => {
                let arg = self.infer_expr(locals, x.body.as_deref().unwrap())?;
                let mut out = self.node(TermKind::Drop, x.span);
                out.args = vec![arg];
                out.ty = Some(Box::new(unit_type()));
                Ok(out)
            }
            ExprKind::Revise | ExprKind::Revoke | ExprKind::Consume => {
                self.elab_authority(locals, x)
            }
            ExprKind::Borrow => {
                let orig = locals
                    .iter()
                    .rev()
                    .find(|(n, _, _)| n == &x.name)
                    .ok_or_else(|| {
                        KernelError::type_err(
                            x.span,
                            format!("borrow of {}, which is not a variable in scope", x.name),
                        )
                    })?;
                let mut view = con("View");
                view.args = vec![orig.1.clone()];
                let b = Binding {
                    name: x.name.clone(),
                    mult: Mult::Unrestricted,
                    ty: Some(Box::new(view.clone())),
                    span: x.span,
                    ..Binding::default()
                };
                let mut inner = locals.to_vec();
                inner.push((x.name.clone(), view, Mult::Unrestricted));
                let body = self.infer_expr(&inner, x.body.as_deref().unwrap())?;
                let mut out = self.node(TermKind::Borrow, x.span);
                out.binds = vec![b];
                out.ty = body.ty.clone();
                out.effect = body.effect.clone();
                out.grade = body.grade.clone();
                out.args = vec![body];
                if let Some(bt) = out.ty.as_deref()
                    && type_contains_view(bt)
                {
                    return Err(KernelError::type_err(
                        x.span,
                        format!(
                            "borrowed view {} escapes its borrow through the result type {bt}",
                            x.name
                        ),
                    ));
                }
                Ok(out)
            }
            ExprKind::Region => {
                let reg_ty = con("Region");
                let b = Binding {
                    name: x.name.clone(),
                    mult: Mult::Linear,
                    ty: Some(Box::new(reg_ty.clone())),
                    span: x.span,
                    ..Binding::default()
                };
                let mut inner = locals.to_vec();
                inner.push((x.name.clone(), reg_ty, Mult::Linear));
                let body = self.infer_expr(&inner, x.body.as_deref().unwrap())?;
                let mut out = self.node(TermKind::NewRegion, x.span);
                out.binds = vec![b];
                out.ty = body.ty.clone();
                out.effect = body.effect.clone();
                out.args = vec![body];
                Ok(out)
            }
            ExprKind::As => {
                let target = self
                    .elab_type(x.ty.as_ref(), locals, &det_set())?
                    .unwrap_or_else(unit_type);
                let inner = self.check_expr(locals, x.value.as_deref().unwrap(), Some(&target))?;
                let mut out = self.node(TermKind::Cast, x.span);
                out.effect = inner.effect.clone();
                out.grade = inner.grade.clone();
                out.args = vec![inner, target.clone()];
                out.ty = Some(Box::new(target));
                Ok(out)
            }
            ExprKind::Cast => {
                let inner = self.infer_expr(locals, x.value.as_deref().unwrap())?;
                let target = self
                    .elab_type(x.ty.as_ref(), locals, &det_set())?
                    .unwrap_or_else(unit_type);
                let mut out = self.node(TermKind::Cast, x.span);
                out.args = vec![inner, target.clone()];
                out.ty = Some(Box::new(target));
                Ok(out)
            }
            ExprKind::Field => self.elab_field(locals, x, None),
            ExprKind::Record => self.elab_record(locals, x, None),
            ExprKind::Tuple => self.elab_pair(locals, x, None),
            ExprKind::Inl | ExprKind::Inr => {
                let v = self.infer_expr(locals, x.value.as_deref().unwrap())?;
                let vty = unwrap_computation(v.ty.as_deref().unwrap_or(&unit_type())).clone();
                let is_inr = x.kind == ExprKind::Inr;
                let mut sum = self.node(TermKind::Sum, x.span);
                sum.args = if is_inr {
                    vec![con("Never"), vty]
                } else {
                    vec![vty, con("Never")]
                };
                let mut out = self.node(if is_inr { TermKind::Inr } else { TermKind::Inl }, x.span);
                out.effect = v.effect.clone();
                out.grade = v.grade.clone();
                out.args = vec![v];
                out.ty = Some(Box::new(sum));
                Ok(out)
            }
            ExprKind::Refl => {
                let mut out = self.node(TermKind::Proof, x.span);
                out.proof = Some(Box::new(Proof {
                    kind: ProofKind::Refl,
                    span: x.span,
                    ..Proof::default()
                }));
                out.ty = Some(Box::new(hi_kernel::ast::prop_type()));
                Ok(out)
            }
            ExprKind::Assume => {
                let pred = x
                    .pred
                    .as_ref()
                    .ok_or_else(|| KernelError::type_err(x.span, "assume missing predicate"))?;
                let f = self.lower_scoped(pred, locals, &det_map())?;
                let mut out = self.node(TermKind::Assume, x.span);
                out.formula = Some(f);
                out.ty = Some(Box::new(hi_kernel::ast::prop_type()));
                Ok(out)
            }
            ExprKind::Tick => {
                let inner = self.infer_expr(locals, x.body.as_deref().unwrap())?;
                let mut out = self.node(TermKind::Tick, x.span);
                out.ty = inner.ty.clone();
                out.effect = inner.effect.clone();
                out.grade = grade_seq(&Grade::one(), &inner.grade);
                out.args = vec![inner];
                Ok(out)
            }
            ExprKind::Block => {
                let lets = block_lets(x)?;
                self.infer_expr(locals, &lets)
            }
            ExprKind::Pure => self.infer_expr(locals, x.value.as_deref().unwrap()),
            ExprKind::Unary => {
                let inner = self.infer_expr(locals, x.value.as_deref().unwrap())?;
                if x.name == "¬" || x.name == "!" {
                    let mut false_lit = self.node(TermKind::Lit, x.span);
                    false_lit.name = "bool".to_string();
                    false_lit.text = "false".to_string();
                    false_lit.ty = Some(Box::new(bool_type()));
                    let mut out = self.node(TermKind::Prim, x.span);
                    out.name = "=".to_string();
                    out.effect = inner.effect.clone();
                    out.grade = grade_seq(&inner.grade, &Grade::one());
                    out.args = vec![inner, false_lit];
                    out.ty = Some(Box::new(bool_type()));
                    return Ok(out);
                }
                if inner.ty.as_deref().is_some_and(is_float_type) {
                    let mut out = self.node(TermKind::Prim, x.span);
                    out.name = "fneg".to_string();
                    out.effect = inner.effect.clone();
                    out.grade = grade_seq(&inner.grade, &Grade::one());
                    out.args = vec![inner];
                    out.ty = Some(Box::new(con("Float")));
                    return Ok(out);
                }
                let mut zero = self.node(TermKind::Lit, x.span);
                zero.name = "int".to_string();
                zero.text = "0".to_string();
                zero.ty = Some(Box::new(con("Int")));
                let mut out = self.node(TermKind::Prim, x.span);
                out.name = "-".to_string();
                out.effect = inner.effect.clone();
                out.grade = grade_seq(&inner.grade, &Grade::one());
                out.args = vec![zero, inner];
                out.ty = Some(Box::new(con("Int")));
                Ok(out)
            }
            ExprKind::Op => self.elab_op(locals, x),
            ExprKind::TypeArg => Err(KernelError::type_err(
                x.span,
                format!(
                    "a type argument @{} is an argument of an application",
                    x.ty.as_ref().map_or("", |t| t.name.as_str())
                ),
            )),
            other => Err(KernelError::type_err(
                x.span,
                format!("unsupported expression form {other}"),
            )),
        }
    }

    fn elab_branching(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        match x.kind {
            ExprKind::Let => {
                let value = self.infer_expr(locals, x.value.as_deref().unwrap())?;
                let val_ty = value.ty.as_deref().cloned().unwrap_or_else(unit_type);
                let b = Binding {
                    name: x.name.clone(),
                    mult: x.mult,
                    ty: Some(Box::new(val_ty.clone())),
                    span: x.span,
                    ..Binding::default()
                };
                let mut inner = locals.to_vec();
                inner.push((b.name.clone(), val_ty, b.mult));
                let body = if let Some(w) = want {
                    self.check_expr(&inner, x.body.as_deref().unwrap(), Some(w))?
                } else {
                    self.infer_expr(&inner, x.body.as_deref().unwrap())?
                };
                let mut out = self.node(TermKind::Let, x.span);
                out.binds = vec![b];
                out.ty = body.ty.clone();
                out.effect = row_union(&value.effect, &body.effect);
                out.grade = grade_seq(&value.grade, &body.grade);
                out.args = vec![value, body];
                Ok(out)
            }
            ExprKind::If => {
                let bt = bool_type();
                let cond = self.check_expr(locals, x.value.as_deref().unwrap(), Some(&bt))?;
                let then_t = if let Some(w) = want {
                    self.check_expr(locals, x.then_branch.as_deref().unwrap(), Some(w))?
                } else {
                    self.infer_expr(locals, x.then_branch.as_deref().unwrap())?
                };
                let else_t = if let Some(w) = want {
                    self.check_expr(locals, x.else_branch.as_deref().unwrap(), Some(w))?
                } else {
                    self.infer_expr(locals, x.else_branch.as_deref().unwrap())?
                };
                let joined = if let Some(w) = want {
                    w.clone()
                } else {
                    let env = self.make_kenv();
                    let ctx = self.make_ctx_with_locals(&env, locals);
                    branch_join(
                        &ctx,
                        then_t.ty.as_deref().unwrap_or(&unit_type()),
                        else_t.ty.as_deref().unwrap_or(&unit_type()),
                    )
                    .map_err(|e| KernelError::type_err(x.span, format!("if {e}")))?
                };
                let mut out = self.node(TermKind::If, x.span);
                out.effect = row_union(&cond.effect, &row_union(&then_t.effect, &else_t.effect));
                out.grade = grade_join(&then_t.grade, &else_t.grade);
                out.args = vec![cond, then_t, else_t];
                out.ty = Some(Box::new(joined));
                Ok(out)
            }
            ExprKind::Match => {
                let scrut = self.infer_expr(locals, x.scrut.as_deref().unwrap())?;
                let scrut_ty =
                    unwrap_computation(scrut.ty.as_deref().unwrap_or(&unit_type())).clone();
                let mut out = self.node(TermKind::Match, x.span);
                out.effect = scrut.effect.clone();
                let mut result_ty: Option<Term> = None;

                for c in &x.cases {
                    let mut pat = self.elab_pattern(&c.patterns[0]);
                    let (inner_locals, new_defs, absurd) = match pat.kind {
                        PatternKind::Literal | PatternKind::Wildcard => {
                            (locals.to_vec(), Vec::new(), false)
                        }
                        PatternKind::Var => {
                            let mut il = locals.to_vec();
                            il.push((pat.name.clone(), scrut_ty.clone(), Mult::Unrestricted));
                            (il, Vec::new(), false)
                        }
                        _ => {
                            self.complete_pattern(locals, &mut pat, &mut det_set());
                            let env = self.make_kenv();
                            let ctx = self.make_ctx_with_locals(&env, locals);
                            let base_len = ctx.locals.len();
                            let (inner_ctx, absurd) =
                                pattern_context(&ctx, Some(&pat), &scrut_ty, Some(&scrut))?;
                            let mut il: Vec<(String, Term, Mult)> = locals.to_vec();
                            let mut defs = Vec::new();
                            for lb in &inner_ctx.locals[base_len..] {
                                if let Some(ref v) = lb.value {
                                    defs.push((lb.name.clone(), lb.ty.clone(), v.clone(), lb.mult));
                                } else {
                                    il.push((
                                        lb.name.clone(),
                                        lb.ty.clone().unwrap_or_else(unit_type),
                                        lb.mult,
                                    ));
                                }
                            }
                            (il, defs, absurd)
                        }
                    };
                    if absurd {
                        out.cases.push(Case {
                            pattern: Some(pat),
                            body: Some(Box::new(self.node(TermKind::Unit, c.span))),
                            span: c.span,
                        });
                        continue;
                    }
                    let saved_defs = self.local_defs.len();
                    self.local_defs.extend(new_defs);
                    let body_res = if let Some(w) = want {
                        self.check_expr(&inner_locals, &c.body, Some(w))
                    } else {
                        self.infer_expr(&inner_locals, &c.body)
                    };
                    self.local_defs.truncate(saved_defs);
                    let body = body_res?;
                    if result_ty.is_none() {
                        result_ty = body.ty.as_deref().cloned();
                    } else if want.is_none() {
                        let unit = unit_type();
                        let bty = body.ty.as_deref().unwrap_or(&unit);
                        if !exact_simple_con(result_ty.as_ref().unwrap(), bty) {
                            let env = self.make_kenv();
                            let ctx = self.make_ctx_with_locals(&env, &inner_locals);
                            let joined = branch_join(&ctx, result_ty.as_ref().unwrap(), bty)
                                .map_err(|e| KernelError::type_err(c.span, format!("match {e}")))?;
                            result_ty = Some(joined);
                        }
                    }
                    out.effect = row_union(&out.effect, &body.effect);
                    out.grade = grade_join(&out.grade, &body.grade);
                    out.cases.push(Case {
                        pattern: Some(pat),
                        body: Some(Box::new(body)),
                        span: c.span,
                    });
                }
                out.args = vec![scrut];
                out.ty = want.cloned().or(result_ty).map(Box::new);
                Ok(out)
            }
            _ => Err(KernelError::type_err(
                x.span,
                format!("unexpected {}", x.kind),
            )),
        }
    }

    fn elab_ident(&mut self, locals: &[(String, Term, Mult)], x: &Expr) -> Option<Term> {
        if let Some((_, ty, _)) = locals.iter().rev().find(|(n, _, _)| n == &x.name) {
            let mut out = self.node(TermKind::Var, x.span);
            out.name = x.name.clone();
            out.ty = Some(Box::new(ty.clone()));
            return Some(out);
        }
        let (name, g) = self.resolve_global(&x.name)?;
        let mut out = self.node(TermKind::Var, x.span);
        out.name = name;
        if unwrap_computation(&g).kind != TermKind::Pi {
            out.effect = g.effect.clone();
            out.grade = g.grade.clone();
        }
        out.ty = Some(Box::new(g));
        Some(out)
    }

    fn resolve_global(&self, name: &str) -> Option<(String, Term)> {
        let c = self.canon(name);
        if let Some(g) = self.globals.get(&c).cloned().or_else(|| builtin_type(&c)) {
            return Some((c, g));
        }
        if let Some(p) = self.methods.get(&c)
            && let Some(g) = self.globals.get(p).cloned()
        {
            return Some((p.clone(), g));
        }
        None
    }

    fn implicit_head(&self, locals: &[(String, Term, Mult)], x: &Expr) -> bool {
        if locals.iter().any(|(n, _, _)| n == &x.name) {
            return false;
        }
        let Some((_, g)) = self.resolve_global(&x.name) else {
            return false;
        };
        pi_head(unwrap_computation(&g)).is_some_and(|(b, _)| b.implicit || b.instance)
    }

    fn elab_app(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        let mut app_owned;
        let x = if let Some(fn_e) = x.fn_expr.as_deref()
            && let Some(name) = self.qualified(locals, fn_e)
        {
            app_owned = x.clone();
            let mut id = Expr::empty(ExprKind::Ident, fn_e.span);
            id.name = name;
            app_owned.fn_expr = Some(Box::new(id));
            &app_owned
        } else {
            x
        };
        if let Some(fn_e) = x.fn_expr.as_deref()
            && fn_e.kind == ExprKind::Ident
            && !locals.iter().any(|(n, _, _)| n == &fn_e.name)
            && self.is_operation(&fn_e.name)
            && !self.globals.contains_key(&self.canon(&fn_e.name))
            && builtin_type(&self.canon(&fn_e.name)).is_none()
        {
            return self.elab_perform_at(locals, &fn_e.name, &x.args, x.span, want);
        }

        let fn_e = x
            .fn_expr
            .as_deref()
            .ok_or_else(|| KernelError::type_err(x.span, "application missing callee"))?;
        let fn_term = if fn_e.kind == ExprKind::Ident {
            self.elab_ident(locals, fn_e).ok_or_else(|| {
                KernelError::type_err(fn_e.span, format!("unbound name {}", fn_e.name))
            })?
        } else {
            self.infer_expr(locals, fn_e)?
        };

        let mut out = self.node(TermKind::App, x.span);
        let mut ty = unwrap_computation(fn_term.ty.as_deref().unwrap_or(&unit_type())).clone();
        out.args.push(fn_term);

        let outermost = self.metas.is_none();
        if outermost {
            self.metas = Some(MetaStore::new());
        }
        let res = self.elab_app_inner(locals, x, fn_e, want, &mut out, &mut ty, outermost);
        if outermost {
            self.metas = None;
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn elab_app_inner(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        fn_e: &Expr,
        want: Option<&Term>,
        out: &mut Term,
        ty: &mut Term,
        outermost: bool,
    ) -> Result<Term, KernelError> {
        let mut rows: DetHashMap<String, Row> = det_map();
        let mut next = 0usize;
        loop {
            if let Some(ref ms) = self.metas {
                *ty = ms.zonk(ty).0;
            }
            *ty = unwrap_computation(ty).clone();
            let head_opt = pi_head(ty);
            if next == x.args.len()
                && head_opt
                    .as_ref()
                    .is_none_or(|(b, _)| !b.implicit && !b.instance)
            {
                break;
            }
            let Some((b, rest)) = head_opt else {
                return Err(KernelError::type_err(
                    x.span,
                    format!("application of non-function {ty}"),
                ));
            };
            out.effect = row_union(&out.effect, &latent_row(ty));
            out.grade = grade_seq(&out.grade, &latent_grade(ty));

            if b.implicit
                && !b.instance
                && next < x.args.len()
                && x.args[next].kind == ExprKind::TypeArg
            {
                let arg = &x.args[next];
                next += 1;
                let targ = self
                    .elab_type(arg.ty.as_ref(), locals, &det_set())?
                    .unwrap_or_else(unit_type);
                {
                    let env = self.make_kenv();
                    let ctx = self.make_ctx_with_locals(&env, locals);
                    let s = infer(&ctx, &targ)
                        .map_err(|e| KernelError::type_err(arg.span, e.to_string()))?;
                    if let Some(bt) = b.ty.as_deref()
                        && !base_compatible(&ctx, &s, bt)
                    {
                        return Err(KernelError::type_err(
                            arg.span,
                            format!("type argument {targ} has type {s}, expected {bt}"),
                        ));
                    }
                }
                out.args.push(targ.clone());
                *ty = subst_term(&rest, &b.name, &targ);
                continue;
            }
            if next < x.args.len() && x.args[next].kind == ExprKind::TypeArg && !b.instance {
                return Err(KernelError::type_err(
                    x.args[next].span,
                    format!(
                        "{} takes no implicit argument here for the type argument",
                        expr_text(Some(fn_e))
                    ),
                ));
            }
            if b.implicit || b.instance {
                let m = self.metas.as_mut().unwrap().fresh(x.span);
                if b.instance {
                    let g_locals: Vec<(String, Term)> =
                        locals.iter().map(|(n, t, _)| (n.clone(), t.clone())).collect();
                    self.metas.as_mut().unwrap().goals.push(InstanceGoal {
                        meta: m.name.clone(),
                        ty: b.ty.as_deref().cloned().unwrap_or_else(unit_type),
                        span: x.span,
                        locals: g_locals,
                    });
                }
                out.args.push(m.clone());
                *ty = subst_term(&rest, &b.name, &m);
                continue;
            }

            let arg = &x.args[next];
            next += 1;
            let want_param = {
                let bt = b.ty.as_deref().cloned().unwrap_or_else(unit_type);
                self.metas.as_ref().unwrap().zonk(&bt).0
            };
            let checked = if has_open_row(&want_param) {
                let c = self.infer_expr(locals, arg)?;
                let unit = unit_type();
                let cty = c.ty.as_deref().unwrap_or(&unit);
                row_instantiation(&want_param, cty, &mut rows);
                let inst = subst_rows(&want_param, &rows);
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, locals);
                if !base_compatible(&ctx, cty, &inst) {
                    return Err(KernelError::type_err(
                        arg.span,
                        format!("expected {inst} but expression has type {cty}"),
                    ));
                }
                c
            } else {
                self.check_expr(locals, arg, Some(&want_param))?
            };
            if is_poly_param(&b) {
                closed_poly_arg(locals, &checked, &b.name)
                    .map_err(|e| KernelError::type_err(arg.span, e.to_string()))?;
            }
            out.effect = row_union(&out.effect, &checked.effect);
            out.grade = grade_seq(&out.grade, &checked.grade);
            *ty = subst_term(&rest, &b.name, &checked);
            out.args.push(checked);
        }

        check_row_bounds(&rows, |name| self.native.contains(name))
            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;

        if let Some(w) = want {
            let pending = self.metas.as_ref().unwrap().zonk(ty).1;
            if pending {
                let mut ms = self.metas.take().unwrap();
                let res = {
                    let env = self.make_kenv();
                    let ctx = self.make_ctx_with_locals(&env, locals);
                    ms.unify(unwrap_computation(ty), unwrap_computation(w), &det_set(), Some(&ctx))
                };
                self.metas = Some(ms);
                res.map_err(|e| KernelError::type_err(x.span, format!("result type: {e}")))?;
            }
        }

        if !outermost {
            out.ty = Some(Box::new(ty.clone()));
            out.effect = row_subst(&out.effect, &rows);
            return Ok(out.clone());
        }

        let mut ms = self.metas.take().unwrap();
        self.solve_instances(&mut ms)?;
        let (mut zonked, pending) = ms.zonk(out);
        if pending {
            return Err(KernelError::type_err(
                x.span,
                format!(
                    "cannot infer the implicit arguments of {}",
                    expr_text(Some(fn_e))
                ),
            ));
        }
        zonked.ty = Some(Box::new(ms.zonk(ty).0));
        zonked.effect = row_subst(&zonked.effect, &rows);
        Ok(zonked)
    }

    fn elab_op(&mut self, locals: &[(String, Term, Mult)], x: &Expr) -> Result<Term, KernelError> {
        let left = self.infer_expr(locals, x.fn_expr.as_deref().unwrap())?;
        let right = self.infer_expr(locals, &x.args[0])?;
        let lt = left.ty.as_deref().cloned().unwrap_or_else(int_type);
        let rt = right.ty.as_deref().cloned().unwrap_or_else(int_type);
        let mut out = self.node(TermKind::Prim, x.span);
        out.name = x.name.clone();
        out.effect = row_union(&left.effect, &right.effect);
        out.grade = grade_seq(&left.grade, &right.grade);
        out.args = vec![left, right];

        if is_float_type(&lt) || is_float_type(&rt) {
            if !is_float_type(&lt) || !is_float_type(&rt) {
                let other = if is_float_type(&lt) { &rt } else { &lt };
                return Err(KernelError::type_err(
                    x.span,
                    format!(
                        "{} mixes Float and {other}; convert with float_of_int or int_of_float",
                        x.name
                    ),
                ));
            }
            let Some(fp) = float_prim_name(&x.name) else {
                return Err(KernelError::type_err(
                    x.span,
                    format!("operator {} is not defined on Float", x.name),
                ));
            };
            out.name = fp.to_string();
            out.ty = Some(Box::new(
                if matches!(fp, "fadd" | "fsub" | "fmul" | "fdiv") {
                    con("Float")
                } else {
                    bool_type()
                },
            ));
            return Ok(out);
        }
        if is_char_type(&lt) || is_char_type(&rt) {
            if !is_char_type(&lt) || !is_char_type(&rt) {
                let other = if is_char_type(&lt) { &rt } else { &lt };
                return Err(KernelError::type_err(
                    x.span,
                    format!(
                        "{} mixes Char and {other}; convert with char_code or char_of_code",
                        x.name
                    ),
                ));
            }
            if !matches!(
                x.name.as_str(),
                "=" | "==" | "≡" | "≠" | "!=" | "<" | "≤" | "<=" | ">" | "≥" | ">="
            ) {
                return Err(KernelError::type_err(
                    x.span,
                    format!("operator {} is not defined on Char", x.name),
                ));
            }
            out.ty = Some(Box::new(bool_type()));
            return Ok(out);
        }
        out.ty = Some(Box::new(prim_result_type(&x.name, &lt, &rt, None)));
        Ok(out)
    }

    fn elab_perform_at(
        &mut self,
        locals: &[(String, Term, Mult)],
        name: &str,
        args: &[Expr],
        span: Span,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        let (eff, op) = self.resolve_operation(name, &self.row_expect, span)?;
        let params = self.effect_params.get(&eff).cloned().unwrap_or_default();
        let is_param: DetHashSet<String> = params.iter().map(|p| p.name.clone()).collect();
        let mut inst: DetHashMap<String, Term> = det_map();
        let mut out = self.node(TermKind::Perform, span);
        let mut ty = op.ty.as_deref().cloned().unwrap_or_else(unit_type);
        while let Some((b, rest)) = pi_head(&ty) {
            if !b.implicit {
                break;
            }
            ty = rest;
        }
        let mut session = false;
        for (i, a) in args.iter().enumerate() {
            let head_opt = pi_head(&ty);
            if i == 0
                && a.kind == ExprKind::Ident
                && locals
                    .iter()
                    .rev()
                    .find(|(n, _, _)| n == &a.name)
                    .is_some_and(|(_, t, _)| is_session_type(t))
                && head_opt
                    .as_ref()
                    .is_none_or(|(b, _)| b.ty.as_deref().is_none_or(|t| !is_session_type(t)))
            {
                let arg = self.infer_expr(locals, a)?;
                out.args.push(arg);
                session = true;
                continue;
            }
            let Some((b, rest)) = head_opt else {
                return Err(KernelError::type_err(
                    a.span,
                    format!("operation {name} takes {i} arguments"),
                ));
            };
            let pt = subst_many(b.ty.as_deref().unwrap_or(&unit_type()), &inst);
            let arg = if mentions_any_param(&pt, &is_param, &inst) {
                let inferred = self.infer_expr(locals, a)?;
                if let Some(at) = inferred.ty.as_deref() {
                    match_instance_type(&pt, at, &is_param, &mut inst);
                }
                inferred
            } else {
                self.check_expr(locals, a, Some(&pt))?
            };
            ty = subst_term(&rest, &b.name, &arg);
            out.effect = row_union(&out.effect, &arg.effect);
            out.args.push(arg);
        }
        if session {
            ty = result_type_of(&ty);
        }
        if let Some(w) = want {
            match_instance_type(&subst_many(&ty, &inst), w, &is_param, &mut inst);
        }
        for p in &params {
            let Some(val) = inst.get(&p.name) else {
                return Err(KernelError::type_err(
                    span,
                    format!(
                        "cannot infer the argument {} of effect {eff} for {}: give the expected type",
                        p.name, op.name
                    ),
                ));
            };
            out.binds.push(Binding::new(p.name.clone(), Mult::Erased, val.clone()));
        }
        out.name = format!("{}.{}", instance_label(&eff, &out.binds), op.name);
        out.effect = row_union(
            &out.effect,
            &Row {
                labels: vec![out.name.clone()],
                tail: String::new(),
                closed: false,
            },
        );
        out.grade = Grade::one();
        out.ty = Some(Box::new(subst_many(&ty, &inst)));
        Ok(out)
    }

    fn elab_handle(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
    ) -> Result<Term, KernelError> {
        let mut out = self.node(TermKind::Handle, x.span);
        let body = self.infer_expr(locals, x.body.as_deref().unwrap())?;
        let (raw_name, arg_exprs) = handler_head(x.value.as_deref());
        let name = self.canon(&raw_name);
        let Some(mut ops) = self.handler_ops.get(&name).cloned() else {
            let span = x.value.as_deref().map_or(x.span, |v| v.span);
            return Err(KernelError::type_err(
                span,
                "handle expects a handler name, optionally applied to its parameters",
            ));
        };
        let h_decl = self.decls.get(&name).cloned();
        if let Some(ref h) = h_decl {
            if h.kind != "handler" {
                return Err(KernelError::type_err(
                    x.value.as_deref().unwrap().span,
                    format!("{name} is not a handler"),
                ));
            }
            ops = h.clauses.iter().map(|c| c.name.clone()).collect();
        }
        let val_span = x.value.as_deref().map_or(x.span, |v| v.span);
        let mut ref_t = self.node(TermKind::Var, val_span);
        ref_t.name = name.clone();
        ref_t.ty = Some(Box::new(con("Handler")));
        let mut handler = ref_t;
        if let Some(ref h) = h_decl
            && arg_exprs.len() != h.params.len()
        {
            return Err(KernelError::type_err(
                val_span,
                format!(
                    "handler {name} takes {} parameters, given {}",
                    h.params.len(),
                    arg_exprs.len()
                ),
            ));
        }
        if !arg_exprs.is_empty() {
            let mut app = self.node(TermKind::App, val_span);
            app.args.push(handler);
            app.ty = Some(Box::new(con("Handler")));
            for (i, a) in arg_exprs.iter().enumerate() {
                let arg = if let Some(ref h) = h_decl {
                    self.check_expr(locals, a, h.params[i].ty.as_deref())?
                } else {
                    self.infer_expr(locals, a)?
                };
                out.effect = row_union(&out.effect, &arg.effect);
                app.args.push(arg);
            }
            handler = app;
        }
        let discharged = self.discharged_labels(&body.effect, &ops);
        out.effect = row_union(&out.effect, &row_subtract(&body.effect, &discharged));
        if let Some(ref h) = h_decl {
            out.effect = row_union(&out.effect, &h.effect);
            if let Some(hres) = h.result.as_deref()
                && let Some(bty) = body.ty.as_deref()
                && !is_answer_placeholder(bty)
            {
                let got = unwrap_computation(bty);
                let env = self.make_kenv();
                let ctx = self.make_ctx_with_locals(&env, locals);
                if !subsumes(&ctx, got, hres) && !subsumes(&ctx, hres, got) {
                    return Err(KernelError::type_err(
                        x.span,
                        format!("handle: the body has type {got} but handler {name} answers {hres}"),
                    ));
                }
            }
        }
        out.ty = body.ty.clone();
        out.args = vec![body, handler];
        Ok(out)
    }

    fn discharged_labels(&self, r: &Row, ops: &DetHashSet<String>) -> DetHashSet<String> {
        let mut out = ops.clone();
        for l in &r.labels {
            if let Some(i) = l.find('<')
                && l.ends_with('>')
                && !self.effects.contains_key(&self.canon(&l[..i]))
            {
                let eff = self.canon(&l[i + 1..l.len() - 1]);
                if let Some(decl_ops) = self.effects.get(&eff)
                    && !decl_ops.is_empty()
                    && decl_ops
                        .iter()
                        .all(|op| ops.contains(&format!("{eff}.{}", op.name)))
                {
                    out.insert(l.clone());
                }
            }
        }
        out
    }

    fn elab_resume(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
    ) -> Result<Term, KernelError> {
        let Some(scope) = self.clause.clone() else {
            return Err(KernelError::type_err(
                x.span,
                "resume outside a handler clause",
            ));
        };
        if !locals
            .iter()
            .rev()
            .find(|(n, _, _)| n == &x.name)
            .is_some_and(|(_, t, _)| t.kind == TermKind::Con && t.name == "Continuation")
        {
            return Err(KernelError::type_err(
                x.span,
                format!("resume {}: {} is not the clause's continuation", x.name, x.name),
            ));
        }
        let mut out = self.node(TermKind::Resume, x.span);
        out.name = x.name.clone();
        let v = self.check_expr(locals, x.value.as_deref().unwrap(), Some(&scope.result))?;
        out.effect = v.effect.clone();
        out.args.push(v);
        if !x.args.is_empty() && x.args.len() != scope.params.len() {
            return Err(KernelError::type_err(
                x.span,
                format!(
                    "resume … with gives {} parameter values; handler {} has {} parameters",
                    x.args.len(),
                    scope.handler,
                    scope.params.len()
                ),
            ));
        }
        for (i, a) in x.args.iter().enumerate() {
            let p = self.check_expr(locals, a, scope.params[i].ty.as_deref())?;
            out.effect = row_union(&out.effect, &p.effect);
            out.args.push(p);
        }
        out.grade = Grade::one();
        out.ty = Some(Box::new(scope.answer));
        Ok(out)
    }

    fn elab_authority(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
    ) -> Result<Term, KernelError> {
        let mut out = self.node(TermKind::Prim, x.span);
        out.name = x.kind.as_str().to_string();
        let v = self.infer_expr(locals, &x.args[0])?;
        out.args.push(v);
        if x.kind == ExprKind::Revise {
            let target = self
                .elab_type(x.ty.as_ref(), locals, &det_set())?
                .unwrap_or_else(unit_type);
            out.args.push(target);
        }
        let env = self.make_kenv();
        let ctx = self.make_ctx_with_locals(&env, locals);
        let ty = infer_authority_prim(&ctx, &out)?;
        out.ty = Some(Box::new(ty));
        Ok(out)
    }

    fn qualified(&self, locals: &[(String, Term, Mult)], x: &Expr) -> Option<String> {
        if x.kind != ExprKind::Field {
            return None;
        }
        let v = x.value.as_deref()?;
        let prefix = match v.kind {
            ExprKind::Ident if !locals.iter().any(|(n, _, _)| n == &v.name) => v.name.clone(),
            ExprKind::Field => self
                .qualified(locals, v)
                .or_else(|| qualified_prefix(v))?,
            _ => return None,
        };
        let name = format!("{prefix}.{}", x.name);
        let c = self.canon(&name);
        if self.globals.contains_key(&c)
            || builtin_type(&c).is_some()
            || self.is_operation(&name)
        {
            Some(name)
        } else {
            None
        }
    }

    fn elab_field(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        if let Some(name) = self.qualified(locals, x) {
            let mut id = Expr::empty(ExprKind::Ident, x.span);
            id.name = name;
            return if let Some(w) = want {
                self.check_expr(locals, &id, Some(w))
            } else {
                self.infer_expr(locals, &id)
            };
        }
        let inner = self.infer_expr(locals, x.value.as_deref().unwrap())?;
        let inner_ty = inner.ty.as_deref().cloned().unwrap_or_else(unit_type);
        let struct_info = {
            let env = self.make_kenv();
            let ctx = self.make_ctx_with_locals(&env, locals);
            self.structure_of(&ctx, &inner_ty)
                .map(|(info, ci, st)| (info.clone(), ci.clone(), st))
        };
        if let Some((info, ci, st)) = struct_info {
            let idx = if let Ok(n) = x.name.parse::<usize>() {
                if n < 1 || n > ci.fields.len() {
                    return Err(KernelError::type_err(
                        x.span,
                        format!("{} has {} fields, not {n}", info.name, ci.fields.len()),
                    ));
                }
                n - 1
            } else {
                ci.fields
                    .iter()
                    .position(|f| f.name == x.name)
                    .ok_or_else(|| {
                        KernelError::type_err(x.span, format!("{st} has no field {}", x.name))
                    })?
            };
            let params: Vec<Term> = info
                .params
                .iter()
                .filter_map(|&p| st.args.get(p).cloned())
                .collect();
            let mut out = self.projection_app(&info, &ci, idx, &params, &inner);
            out.id = self.next_node_id();
            out.span = x.span;
            return Ok(out);
        }
        let sigma = {
            let env = self.make_kenv();
            let ctx = self.make_ctx_with_locals(&env, locals);
            whnf_type(&ctx, unwrap_computation(&inner_ty))
        };
        let fst_proj = Term {
            kind: TermKind::Proj,
            value: 1,
            args: vec![inner.clone()],
            span: x.span,
            ..Term::default()
        };
        let mut out = self.node(TermKind::Proj, x.span);
        out.effect = inner.effect.clone();
        out.grade = inner.grade.clone();
        out.args = vec![inner];
        match (pair_types(&sigma, Some(&fst_proj)), x.name.as_str()) {
            (Some((first, _)), "1") => {
                out.value = 1;
                out.ty = Some(Box::new(first));
            }
            (Some((_, second)), "2") => {
                out.value = 2;
                out.ty = Some(Box::new(second));
            }
            (Some(_), _) => {
                return Err(KernelError::type_err(
                    x.span,
                    format!(
                        "{}.{} projects a pair of type {inner_ty}, whose components are .1 and .2",
                        expr_text(x.value.as_deref()),
                        x.name
                    ),
                ));
            }
            (None, _) => {
                return Err(KernelError::type_err(
                    x.span,
                    format!(
                        "{} has no field {}: its type {inner_ty} is neither a structure nor a pair",
                        expr_text(x.value.as_deref()),
                        x.name
                    ),
                ));
            }
        }
        Ok(out)
    }

    fn elab_record(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        let mut info = want.and_then(|w| {
            let env = self.make_kenv();
            let ctx = self.make_ctx_with_locals(&env, locals);
            self.structure_of(&ctx, w).map(|(i, _, _)| i.clone())
        });
        if info.is_none() {
            let mut cands: Vec<DataInfo> = self
                .data
                .values()
                .filter(|d| {
                    d.structure
                        && !d.class
                        && d.ctors.len() == 1
                        && self
                            .ctor_info
                            .get(&d.ctors[0])
                            .is_some_and(|ci| same_field_names(ci, &x.inits))
                })
                .cloned()
                .collect();
            cands.sort_by_key(|d| d.order);
            match cands.len() {
                0 => {
                    return Err(KernelError::type_err(
                        x.span,
                        "no structure has exactly the fields of this record",
                    ));
                }
                1 => info = Some(cands.remove(0)),
                _ => {
                    return Err(KernelError::type_err(
                        x.span,
                        format!(
                            "the record's fields fit both {} and {}; give its type",
                            cands[0].name, cands[1].name
                        ),
                    ));
                }
            }
        }
        let info = info.unwrap();
        let ci = self.ctor_info[&info.ctors[0]].clone();
        let mut inits: DetHashMap<String, FieldInit> = det_map();
        for init in &x.inits {
            if inits.contains_key(&init.name) {
                return Err(KernelError::type_err(
                    init.span,
                    format!("the record sets {} twice", init.name),
                ));
            }
            if !ci.fields.iter().any(|f| f.name == init.name) {
                return Err(KernelError::type_err(
                    init.span,
                    format!("{} has no field {}", info.name, init.name),
                ));
            }
            inits.insert(init.name.clone(), init.clone());
        }
        let mut head = Expr::empty(ExprKind::Ident, x.span);
        head.name = ci.name.clone();
        let mut app = Expr::empty(ExprKind::App, x.span);
        app.fn_expr = Some(Box::new(head.clone()));
        let mut in_order = true;
        for (i, f) in ci.fields.iter().enumerate() {
            let Some(init) = inits.get(&f.name) else {
                return Err(KernelError::type_err(
                    x.span,
                    format!("the record does not set the field {} of {}", f.name, info.name),
                ));
            };
            if x.inits[i].name != f.name {
                in_order = false;
            }
            app.args.push(init.value.clone());
        }
        let mut built = if app.args.is_empty() { head } else { app };
        if !in_order {
            let mut names = det_map();
            for init in &x.inits {
                names.insert(init.name.clone(), format!("${}", init.name));
            }
            if built.kind == ExprKind::App {
                for (i, f) in ci.fields.iter().enumerate() {
                    let mut id = Expr::empty(ExprKind::Ident, inits[&f.name].span);
                    id.name = names[&f.name].clone();
                    built.args[i] = id;
                }
            }
            for init in x.inits.iter().rev() {
                let mut l = Expr::empty(ExprKind::Let, x.span);
                l.name = names[&init.name].clone();
                l.mult = Mult::Unrestricted;
                l.value = Some(Box::new(init.value.clone()));
                l.body = Some(Box::new(built));
                built = l;
            }
        }
        if let Some(w) = want {
            self.check_expr(locals, &built, Some(w))
        } else {
            self.infer_expr(locals, &built)
        }
    }

    fn elab_pair(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
        want: Option<&Term>,
    ) -> Result<Term, KernelError> {
        let first = &x.args[0];
        let rest_expr;
        let second = if x.args.len() > 2 {
            rest_expr = Expr {
                args: x.args[1..].to_vec(),
                ..Expr::empty(
                    ExprKind::Tuple,
                    Span::new(x.span.file, x.args[1].span.lo, x.span.hi),
                )
            };
            &rest_expr
        } else {
            &x.args[1]
        };
        let sigma = want.and_then(|w| {
            let env = self.make_kenv();
            let ctx = self.make_ctx_with_locals(&env, locals);
            let s = whnf_type(&ctx, unwrap_computation(w));
            (s.kind == TermKind::Sigma).then_some(s)
        });
        let (a, b, ty) = if let Some(sig) = sigma {
            let (at, _) = pair_types(&sig, None).unwrap();
            let a = self.check_expr(locals, first, Some(&at))?;
            let (_, bt) = pair_types(&sig, Some(&a)).unwrap();
            let b = self.check_expr(locals, second, Some(&bt))?;
            (a, b, sig)
        } else {
            let a = self.infer_expr(locals, first)?;
            let b = self.infer_expr(locals, second)?;
            let at = unwrap_computation(a.ty.as_deref().unwrap_or(&unit_type())).clone();
            let bt = unwrap_computation(b.ty.as_deref().unwrap_or(&unit_type())).clone();
            (a, b, pair_type(at, bt))
        };
        let mut out = self.node(TermKind::Prod, x.span);
        out.effect = row_union(&a.effect, &b.effect);
        out.grade = grade_seq(&a.grade, &b.grade);
        out.args = vec![a, b];
        out.ty = Some(Box::new(ty));
        Ok(out)
    }

    fn elab_by_expr(&mut self, x: &Expr) -> Result<Term, KernelError> {
        let goal = Formula::true_f();
        let env = KEnv {
            file: self.file,
            globals: self.globals.clone(),
            effects: self.effects.clone(),
            ctors: self.ctors.clone(),
            protocols: det_map(),
            defs: det_map(),
            functions: det_map(),
            handlers: det_map(),
            decls_by_name: det_map(),
            decl_order: det_map(),
            decls_len: 0,
            data: self.data.clone(),
            ctor_info: self.ctor_info.clone(),
            native: self.native.clone(),
            oracle: Oracle::with_hooks(det_map(), &ELAB_HOOKS),
            hooks: &ELAB_HOOKS,
        };
        let mut tp = TacticProver::new(&env, 0, self.file);
        let c = hi_kernel::proofcheck::PCtx::default();
        let mut proof = tp
            .prove(&goal, &c, &x.tactics)
            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
        proof.goal = goal.to_string();
        ProofEnv::new(&env)
            .check(&proof, &goal, &c, 0)
            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
        let mut out = self.node(TermKind::Proof, x.span);
        out.proof = Some(Box::new(proof));
        out.ty = Some(Box::new(hi_kernel::ast::prop_type()));
        Ok(out)
    }

    fn elab_comptime(
        &mut self,
        locals: &[(String, Term, Mult)],
        x: &Expr,
    ) -> Result<Term, KernelError> {
        let saved_defs = std::mem::take(&mut self.local_defs);
        let inner_res = self.infer_expr(&[], x.body.as_deref().unwrap());
        self.local_defs = saved_defs;
        let inner = inner_res?;
        if !inner.effect.tail.is_empty()
            || inner.effect.labels.iter().any(|l| l != "alloc")
        {
            return Err(KernelError::type_err(
                x.span,
                format!("comptime code is pure: it cannot perform {}", inner.effect),
            ));
        }
        let mut ev = CtEval::new(&self.decls, &self.ctors, &self.ctor_info);
        let val = ev
            .eval(&inner, &CtEnv::default(), 0)
            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
        let quoted = ev
            .quote(&val, x.span)
            .map_err(|e| KernelError::type_err(x.span, e.to_string()))?;
        self.check_expr(locals, &quoted, inner.ty.as_deref())
    }

    fn elab_pattern(&self, p: &SynPattern) -> Pattern {
        let mut name = p.name.clone();
        if matches!(p.kind, SynPatternKind::Ctor | SynPatternKind::Ident) {
            let c = self.canon(&name);
            if self.ctors.contains_key(&c) {
                name = c;
            }
        }
        let mut out = Pattern {
            name: name.clone(),
            lit: name.clone(),
            span: p.span,
            ..Pattern::default()
        };
        match p.kind {
            SynPatternKind::Wildcard => out.kind = PatternKind::Wildcard,
            SynPatternKind::Literal => {
                out.kind = PatternKind::Literal;
                if p.lit == LitKind::Char
                    && let Ok(ch) = char_literal(&p.name)
                {
                    out.lit = (ch as u32).to_string();
                }
            }
            SynPatternKind::Ctor => out.kind = PatternKind::Ctor,
            SynPatternKind::Tuple => {
                out.kind = PatternKind::Tuple;
                out.args.push(self.elab_pattern(&p.args[0]));
                let rest = &p.args[1..];
                if rest.len() == 1 {
                    out.args.push(self.elab_pattern(&rest[0]));
                } else {
                    let tail = SynPattern {
                        kind: SynPatternKind::Tuple,
                        name: String::new(),
                        lit: LitKind::Int,
                        args: rest.to_vec(),
                        span: Span::new(p.span.file, rest[0].span.lo, p.span.hi),
                    };
                    out.args.push(self.elab_pattern(&tail));
                }
                return out;
            }
            SynPatternKind::Inl => out.kind = PatternKind::Inl,
            SynPatternKind::Inr => out.kind = PatternKind::Inr,
            SynPatternKind::Ident => {
                out.kind = if self.ctors.contains_key(&name) {
                    PatternKind::Ctor
                } else {
                    PatternKind::Var
                };
            }
        }
        out.args = p.args.iter().map(|a| self.elab_pattern(a)).collect();
        out
    }

    fn complete_pattern(
        &self,
        locals: &[(String, Term, Mult)],
        p: &mut Pattern,
        used: &mut DetHashSet<String>,
    ) {
        pattern_names(p, used);
        if p.kind == PatternKind::Ctor
            && p.implicit == 0
            && let Some(ci) = self.ctor_info.get(&p.name)
            && !ci.locals.is_empty()
        {
            let mut prefix = Vec::with_capacity(ci.locals.len());
            for l in &ci.locals {
                let mut name = l.name.clone();
                let mut n = 1usize;
                while used.contains(&name) || locals.iter().any(|(ln, _, _)| ln == &name) {
                    name = format!("{}{n}", l.name);
                    n += 1;
                }
                used.insert(name.clone());
                prefix.push(Pattern {
                    kind: PatternKind::Var,
                    name: name.clone(),
                    lit: name,
                    span: p.span,
                    ..Pattern::default()
                });
            }
            p.implicit = prefix.len();
            prefix.append(&mut p.args);
            p.args = prefix;
        }
        for a in &mut p.args[p.implicit..] {
            self.complete_pattern(locals, a, used);
        }
    }

    // -----------------------------------------------------------------------
    // Nat Subtraction Typing & Parallel VC Certification
    // -----------------------------------------------------------------------

    fn refine_nat_subtractions(&mut self) {
        for d in &mut self.md.decls {
            if let Some(body) = d.body.as_deref_mut()
                && has_nat_sub(body)
            {
                let mut hyps = Vec::new();
                for b in &d.params {
                    if let Some(bt) = b.ty.as_deref()
                        && is_nat_type(bt)
                    {
                        hyps.push(format!("{} ≥ 0", b.name));
                    }
                }
                for c in &d.contracts {
                    if c.kind == "requires"
                        && let Some(ref f) = c.formula
                        && let Ok(t) = canon_text(f)
                    {
                        hyps.push(t);
                    }
                }
                refine_nat_sub_term(body, &mut hyps);
            }
        }
    }

    fn verify_all_bodies_parallel(&mut self) -> Result<(), KernelError> {
        let all_vcs: Vec<(usize, hi_kernel::vcgen::Vc)> = {
            let env = KEnv::build(&self.md, det_map(), &ELAB_HOOKS);
            let vcgen = VcGen::new(&env);
            let mut vcs = Vec::new();
            for (idx, d) in self.md.decls.iter().enumerate() {
                if d.body.is_some() || !d.clauses.is_empty() {
                    for vc in vcgen.decl_vcs(d) {
                        vcs.push((idx, vc));
                    }
                }
            }
            vcs
        };

        let source = self.file;
        let solver_mode = self.opts.solver;
        let results: Vec<VcCertResult> =
            all_vcs
                .into_par_iter()
                .map(|(_, vc)| {
                    let where_desc = if vc.decl.is_empty() {
                        vc.kind.clone()
                    } else {
                        format!("{} of {}", vc.kind, vc.decl)
                    };
                    if let Some(ref e) = vc.err {
                        return Err(KernelError::Diag(CoreDiagnostic::new(
                            "core-refinement",
                            vc.span,
                            format!("obligation {where_desc} cannot be stated: {e}"),
                        )));
                    }
                    let ints = relevant_vc_ints(&vc);
                    let res = if solver_mode != SolverMode::Kernel {
                        certify_with_solver(
                            &vc.goal,
                            &vc.hyps,
                            &ints,
                            source,
                            ProveOpts::full(),
                            solver_mode,
                        )
                    } else {
                        certify(&vc.goal, &vc.hyps, &ints, source)
                    };
                    match res {
                        Ok((cert, used)) => Ok((vc, cert, used)),
                        Err(e) => {
                            let hyps = if vc.hyps.is_empty() {
                                "no hypotheses".to_string()
                            } else {
                                vc.hyps.join("; ")
                            };
                            Err(KernelError::Diag(CoreDiagnostic::new(
                                "core-refinement",
                                vc.span,
                                format!(
                                    "obligation {where_desc} not discharged: {} does not follow from {hyps}: {e}",
                                    vc.goal
                                ),
                            )))
                        }
                    }
                })
                .collect();

        for r in results {
            let (vc, cert, used) = r?;
            let id = (self.obligations.len() as u64) + 1;
            let cert_hash = cert.content_hash();
            let solver = cert.solver.clone();
            self.obligations.push(Obligation {
                id,
                kind: vc.kind,
                goal: vc.goal.clone(),
                assumptions: used,
                formula: parse_formula(&vc.goal).ok(),
                span: vc.span,
                cert_hash,
                discharged: true,
                solver,
            });
            self.certs.push(cert);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Standalone Helpers
// ---------------------------------------------------------------------------

fn is_builtin_name(name: &str) -> bool {
    is_builtin_type_name(name) || builtin_type(name).is_some()
}

fn is_interrupt_handler(sd: &SynDecl) -> bool {
    sd.kind == DeclKind::Handler && sd.path == INTERRUPT_EFFECT
}

fn is_float_type(ty: &Term) -> bool {
    let t = unwrap_computation(ty);
    t.kind == TermKind::Con && t.name == "Float"
}

fn is_char_type(ty: &Term) -> bool {
    let t = unwrap_computation(ty);
    t.kind == TermKind::Con && t.name == "Char" && t.args.is_empty()
}

fn float_valued(t: &Term) -> bool {
    let mut cur = t.clone();
    while let Some((_, rest)) = pi_head(unwrap_computation(type_base(&cur))) {
        cur = rest;
    }
    let b = value_base(&cur);
    b.kind == TermKind::Con && b.name == "Float"
}

fn is_implicit_pi(t: &Term) -> bool {
    pi_head(unwrap_computation(t)).is_some_and(|(b, _)| b.implicit)
}

fn is_poly_param(b: &Binding) -> bool {
    b.ty.as_deref()
        .is_some_and(|t| pi_head(unwrap_computation(t)).is_some_and(|(h, _)| h.implicit && !h.instance))
}

fn polymorphic_local(locals: &[(String, Term, Mult)], name: &str) -> bool {
    locals
        .iter()
        .rev()
        .find(|(n, _, _)| n == name)
        .is_some_and(|(_, ty, _)| {
            pi_head(unwrap_computation(ty)).is_some_and(|(b, _)| b.implicit && !b.instance)
        })
}

fn closed_poly_arg(
    locals: &[(String, Term, Mult)],
    arg: &Term,
    param: &str,
) -> Result<(), KernelError> {
    let mut free = det_set();
    hi_kernel::ast::free_names(arg, &mut free);
    let mut names: Vec<String> = free.into_iter().collect();
    names.sort_unstable();
    for n in names {
        if let Some((_, ty, mult)) = locals.iter().rev().find(|(ln, _, _)| ln == &n)
            && *mult != Mult::Erased
            && !is_poly_param(&Binding::new(n.clone(), *mult, ty.clone()))
        {
            return Err(KernelError::msg(format!(
                "the polymorphic argument for {param} captures the local {n}: a rank-n argument is specialized into the callee at compile time, so it must not capture run-time values"
            )));
        }
    }
    Ok(())
}

fn block_lets(x: &Expr) -> Result<Expr, KernelError> {
    if x.args.is_empty() {
        return Err(KernelError::type_err(x.span, "empty block"));
    }
    let mut rest = x.args.last().unwrap().clone();
    for s in x.args[..x.args.len() - 1].iter().rev() {
        let mut l = Expr::empty(
            ExprKind::Let,
            Span::new(s.span.file, s.span.lo, x.span.hi),
        );
        if s.kind == ExprKind::Bind || (s.kind == ExprKind::Let && s.body.is_none()) {
            l.name = s.name.clone();
            l.mult = s.mult;
            l.value = s.value.clone();
        } else {
            l.name = "_".to_string();
            l.mult = Mult::Unrestricted;
            l.value = Some(Box::new(s.clone()));
        }
        l.body = Some(Box::new(rest));
        rest = l;
    }
    Ok(rest)
}

fn answer_placeholder(h: &str) -> Term {
    var_term(format!("answer%{h}"))
}

fn is_answer_placeholder(t: &Term) -> bool {
    let t = unwrap_computation(t);
    t.kind == TermKind::Var && t.name.starts_with("answer%")
}

fn fix_answer_type(t: &mut Term, answer: &Term) {
    if t.ty.as_deref().is_some_and(is_answer_placeholder) {
        t.ty = Some(Box::new(answer.clone()));
    }
    for a in &mut t.args {
        fix_answer_type(a, answer);
    }
    for c in &mut t.cases {
        if let Some(b) = c.body.as_deref_mut() {
            fix_answer_type(b, answer);
        }
    }
}

fn handler_head(x: Option<&Expr>) -> (String, Vec<Expr>) {
    let Some(x) = x else {
        return (String::new(), Vec::new());
    };
    match x.kind {
        ExprKind::Ident => (x.name.clone(), Vec::new()),
        ExprKind::App => {
            if let Some(f) = x.fn_expr.as_deref()
                && f.kind == ExprKind::Ident
            {
                return (f.name.clone(), x.args.clone());
            }
            (String::new(), Vec::new())
        }
        _ => (String::new(), Vec::new()),
    }
}

fn exn_payload(r: &Row) -> Option<Term> {
    let mut out = None;
    for l in &r.labels {
        if let Some(inner) = l.strip_prefix("exn<").and_then(|s| s.strip_suffix('>')) {
            if out.is_some() || inner == "E" {
                return None;
            }
            out = Some(con(inner));
        }
    }
    out
}

fn type_contains_view(t: &Term) -> bool {
    if t.kind == TermKind::Con && t.name == "View" {
        return true;
    }
    t.args.iter().any(type_contains_view)
        || t.binds
            .iter()
            .any(|b| b.ty.as_deref().is_some_and(type_contains_view))
}

fn qualified_prefix(x: &Expr) -> Option<String> {
    match x.kind {
        ExprKind::Ident => Some(x.name.clone()),
        ExprKind::Field => {
            let p = qualified_prefix(x.value.as_deref()?)?;
            Some(format!("{p}.{}", x.name))
        }
        _ => None,
    }
}

fn same_field_names(ci: &CtorInfo, inits: &[FieldInit]) -> bool {
    ci.fields.len() == inits.len()
        && inits
            .iter()
            .all(|init| ci.fields.iter().any(|f| f.name == init.name))
}

fn default_name(class: &str, method: &str) -> String {
    format!("{class}.{method}.default")
}

fn law_short_name<'a>(class: &str, law: &'a str) -> &'a str {
    law.strip_prefix(&format!("{class}.")).unwrap_or(law)
}

fn self_name(info: &DataInfo, ci: &CtorInfo) -> String {
    let mut taken = det_set();
    for b in &info.tele {
        taken.insert(b.name.as_str());
    }
    for f in &ci.fields {
        taken.insert(f.name.as_str());
    }
    if !taken.contains("self") {
        return "self".to_string();
    }
    let mut n = 1usize;
    loop {
        let name = format!("self{n}");
        if !taken.contains(name.as_str()) {
            return name;
        }
        n += 1;
    }
}

fn field_type(
    info: &DataInfo,
    ci: &CtorInfo,
    i: usize,
    params: &[Term],
    self_t: &Term,
) -> Term {
    let mut ty = ci.fields[i].ty.as_deref().cloned().unwrap_or_else(unit_type);
    for (j, b) in ci.params.iter().enumerate() {
        if let Some(p) = params.get(j) {
            ty = subst_term(&ty, &b.name, p);
        }
    }
    let self_lin = term_to_simple_lin(self_t);
    for j in (0..i).rev() {
        let f = &ci.fields[j];
        let head = var_term(format!("{}.{}", info.name, f.name));
        let mut app_args = Vec::with_capacity(2 + params.len());
        app_args.push(head.clone());
        app_args.extend_from_slice(params);
        app_args.push(self_t.clone());
        let app = Term {
            kind: TermKind::App,
            args: app_args,
            ..Term::default()
        };
        if let Some(ref sl) = self_lin {
            let lin = app_atom(&head.name, std::slice::from_ref(sl));
            ty = subst_term_lin(&ty, &f.name, &app, Some(&lin));
        } else {
            ty = subst_term(&ty, &f.name, &app);
        }
    }
    ty
}

fn term_to_simple_lin(t: &Term) -> Option<LinExpr> {
    match t.kind {
        TermKind::Var => Some(lin_atom(&t.name)),
        TermKind::Lit if t.name == "int" => parse_num(&t.text).ok().map(lin_const),
        _ => None,
    }
}

fn instantiate_instance(inst: &InstanceInfo, ms: &mut MetaStore) -> (Term, Vec<Option<Term>>) {
    let mut sub = det_map();
    let mut args = Vec::with_capacity(inst.params.len());
    for b in &inst.params {
        if !b.instance {
            let mut m = ms.fresh(Span::ZERO);
            if let Some(bt) = b.ty.as_deref() {
                m.ty = Some(Box::new(subst_many(bt, &sub)));
            }
            sub.insert(b.name.clone(), m.clone());
            args.push(Some(m));
        } else {
            args.push(None);
        }
    }
    (subst_many(&inst.head, &sub), args)
}

fn instances_overlap(a: &InstanceInfo, b: &InstanceInfo) -> Option<Term> {
    let mut ms = MetaStore::new();
    let (ha, _) = instantiate_instance(a, &mut ms);
    let (hb, _) = instantiate_instance(b, &mut ms);
    if ms.unify(&ha, &hb, &det_set(), None).is_err() {
        return None;
    }
    Some(ms.zonk(&ha).0)
}

fn subst_many(t: &Term, sub: &DetHashMap<String, Term>) -> Term {
    let mut cur = t.clone();
    for (k, v) in sub {
        cur = subst_term(&cur, k, v);
    }
    cur
}

fn mentions_any_param(
    t: &Term,
    params: &DetHashSet<String>,
    inst: &DetHashMap<String, Term>,
) -> bool {
    if t.kind == TermKind::Var && params.contains(&t.name) && !inst.contains_key(&t.name) {
        return true;
    }
    t.args.iter().any(|a| mentions_any_param(a, params, inst))
        || t.binds
            .iter()
            .any(|b| b.ty.as_deref().is_some_and(|bt| mentions_any_param(bt, params, inst)))
}

fn match_instance_type(
    pat: &Term,
    ty: &Term,
    params: &DetHashSet<String>,
    inst: &mut DetHashMap<String, Term>,
) {
    let pat = unwrap_computation(pat);
    let mut ty = unwrap_computation(ty);
    while ty.kind == TermKind::Refine && !ty.args.is_empty() {
        ty = unwrap_computation(&ty.args[0]);
    }
    if pat.kind == TermKind::Var && params.contains(&pat.name) {
        if !inst.contains_key(&pat.name) && !is_answer_placeholder(ty) {
            inst.insert(pat.name.clone(), ty.clone());
        }
        return;
    }
    if pat.kind != ty.kind || pat.name != ty.name || pat.args.len() != ty.args.len() {
        return;
    }
    for (pa, ta) in pat.args.iter().zip(&ty.args) {
        match_instance_type(pa, ta, params, inst);
    }
    for (pb, tb) in pat.binds.iter().zip(&ty.binds) {
        if let (Some(pt), Some(tt)) = (pb.ty.as_deref(), tb.ty.as_deref()) {
            match_instance_type(pt, tt, params, inst);
        }
    }
}

fn ctor_result(mut ty: &Term) -> Term {
    while ty.kind == TermKind::Pi && !ty.args.is_empty() {
        ty = &ty.args[0];
    }
    ty.clone()
}

fn classify_telescope(tele: &[Binding], results: &[Term]) -> (Vec<usize>, Vec<usize>) {
    let mut params = Vec::new();
    let mut indices = Vec::new();
    for (i, b) in tele.iter().enumerate() {
        let uniform = results.iter().all(|r| {
            r.kind == TermKind::Con
                && r.args.len() > i
                && r.args[i].kind == TermKind::Var
                && r.args[i].name == b.name
        });
        if uniform {
            params.push(i);
        } else {
            indices.push(i);
        }
    }
    (params, indices)
}

fn abstract_ctor(raw: &Term, tele: &[Binding], param_idxs: &[usize]) -> Term {
    let mut free = det_set();
    hi_kernel::ast::free_names(raw, &mut free);
    let mut prefix: Vec<Binding> = Vec::new();
    for &pi in param_idxs {
        let mut b = tele[pi].clone();
        b.implicit = true;
        b.mult = Mult::Erased;
        prefix.push(b);
    }
    for (i, b) in tele.iter().enumerate() {
        if !param_idxs.contains(&i) && free.contains(&b.name) {
            let mut nb = b.clone();
            nb.implicit = true;
            nb.mult = Mult::Erased;
            prefix.push(nb);
        }
    }
    let mut out = raw.clone();
    for b in prefix.into_iter().rev() {
        out = Term {
            kind: TermKind::Pi,
            binds: vec![b],
            args: vec![out],
            ty: Some(Box::new(type_sort(0))),
            ..Term::default()
        };
    }
    out
}

fn is_index_term(locals: &[(String, Term, Mult)], t: &Term) -> bool {
    match t.kind {
        TermKind::Lit | TermKind::Prim => true,
        TermKind::Var => locals
            .iter()
            .rev()
            .find(|(n, _, _)| n == &t.name)
            .is_some_and(|(_, ty, _)| {
                !matches!(ty.kind, TermKind::Type | TermKind::Prop | TermKind::SProp)
            }),
        _ => false,
    }
}

fn is_nat_index(locals: &[(String, Term, Mult)], t: &Term) -> bool {
    match t.kind {
        TermKind::Lit => true,
        TermKind::Var => locals
            .iter()
            .rev()
            .find(|(n, _, _)| n == &t.name)
            .is_some_and(|(_, ty, _)| ty.kind == TermKind::Con && ty.name == "Nat"),
        _ => t
            .ty
            .as_deref()
            .is_some_and(|ty| ty.kind == TermKind::Con && ty.name == "Nat"),
    }
}

fn type_text(t: &TypeExpr) -> String {
    match t.kind {
        TypeKind::Name | TypeKind::Cap | TypeKind::Sess | TypeKind::App | TypeKind::Lens => {
            if t.args.is_empty() {
                t.name.clone()
            } else {
                let parts: Vec<String> = t.args.iter().map(type_text).collect();
                format!("{}<{}>", t.name, parts.join(","))
            }
        }
        TypeKind::Refine => {
            format!(
                "{{v:{}|{}}}",
                t.left.as_deref().map_or_else(String::new, type_text),
                t.pred
                    .as_ref()
                    .map_or_else(String::new, crate::formula_elab::format_syn_formula)
            )
        }
        TypeKind::Paren => format!("({})", t.result.as_deref().map_or_else(String::new, type_text)),
        _ => {
            if !t.name.is_empty() {
                t.name.clone()
            } else {
                t.kind.as_str().to_string()
            }
        }
    }
}

fn grade_arith_text(g: &GradeExpr) -> String {
    match g.kind {
        GradeKind::Int => g.value.to_string(),
        GradeKind::Var => g.name.clone(),
        GradeKind::Ceil => format!("({})", expr_text(g.term.as_deref())),
        GradeKind::Add | GradeKind::Sub | GradeKind::Mul if g.args.len() == 2 => {
            let op = match g.kind {
                GradeKind::Add => " + ",
                GradeKind::Sub => " - ",
                _ => " * ",
            };
            format!(
                "({}{op}{})",
                grade_arith_text(&g.args[0]),
                grade_arith_text(&g.args[1])
            )
        }
        GradeKind::Inf => "ω".to_string(),
        GradeKind::Min => "min".to_string(),
        GradeKind::Max => "max".to_string(),
        _ => "?".to_string(),
    }
}

fn expr_text(x: Option<&Expr>) -> String {
    let Some(x) = x else {
        return "0".to_string();
    };
    match x.kind {
        ExprKind::Lit => x.text.clone(),
        ExprKind::Ident => x.name.clone(),
        ExprKind::Op if !x.args.is_empty() => format!(
            "({} {} {})",
            expr_text(x.fn_expr.as_deref()),
            x.name,
            expr_text(Some(&x.args[0]))
        ),
        ExprKind::App => {
            let head = expr_text(x.fn_expr.as_deref());
            let args: Vec<String> = x.args.iter().map(|a| expr_text(Some(a))).collect();
            format!("{head}({})", args.join(","))
        }
        _ => x.kind.as_str().to_string(),
    }
}

fn exact_simple_con(a: &Term, b: &Term) -> bool {
    let ba = unwrap_computation(a);
    let bb = unwrap_computation(b);
    ba.kind == TermKind::Con
        && bb.kind == TermKind::Con
        && ba.args.is_empty()
        && bb.args.is_empty()
        && ba.name == bb.name
}

fn same_simple_base(a: &Term, b: &Term) -> bool {
    let ba = value_base(unwrap_computation(a));
    let bb = value_base(unwrap_computation(b));
    if ba.kind == TermKind::Con && ba.name == "Never" {
        return true;
    }
    if ba.kind == TermKind::Con
        && bb.kind == TermKind::Con
        && ba.args.is_empty()
        && bb.args.is_empty()
    {
        return ba.name == bb.name
            || (matches!(ba.name.as_str(), "Int" | "Nat")
                && matches!(bb.name.as_str(), "Int" | "Nat"));
    }
    false
}

fn parse_flow_clause(text: &str) -> Result<(String, String, String, String), KernelError> {
    let (left, right) = text
        .split_once("->")
        .or_else(|| text.split_once("→"))
        .or_else(|| text.split_once("⇒"))
        .or_else(|| text.split_once("=>"))
        .ok_or_else(|| KernelError::msg(format!("flow clause {text:?} expects `src -> sink`")))?;
    let parse_end = |s: &str| -> (String, String) {
        let s = s.trim();
        if let Some((a, b)) = s.split_once(':') {
            (a.trim().to_string(), b.trim().to_string())
        } else {
            (s.to_string(), String::new())
        }
    };
    let (src, sl) = parse_end(left);
    let (sink, kl) = parse_end(right);
    if src.is_empty() || sink.is_empty() {
        return Err(KernelError::msg(format!("malformed flow clause {text:?}")));
    }
    Ok((src, sl, sink, kl))
}

fn class_law_instance_pos(law: &Decl, info: &DataInfo) -> Result<usize, KernelError> {
    let mut n = 0;
    while n < law.params.len() && law.params[n].implicit && law.params[n].mult == Mult::Erased {
        n += 1;
    }
    if n >= law.params.len() || !law.params[n].instance || n != info.tele.len() {
        return Err(KernelError::msg(format!(
            "class law {} takes its class's parameters, then the instance",
            law.name
        )));
    }
    Ok(n)
}

fn instantiate_class_law(
    info: &DataInfo,
    n: usize,
    law: &Decl,
    inst: &Decl,
) -> Result<(Vec<Binding>, Term), KernelError> {
    let unit = unit_type();
    let head = erase_refinements(type_base(
        inst.result.as_deref().unwrap_or(&unit),
    ));
    if head.kind != TermKind::Con || head.name != info.name || head.args.len() != n {
        return Err(KernelError::msg(format!(
            "{} is not an instance of {}",
            inst.name, info.name
        )));
    }
    let self_name = &law.params[n].name;
    let mut inst_term = var_term(&inst.name);
    let mut inst_lin = lin_atom(&inst.name);
    let mut taken = det_set();
    let mut params = Vec::new();
    if !inst.params.is_empty() {
        let mut app_args = vec![inst_term];
        let mut lin_args = Vec::new();
        for b in &inst.params {
            app_args.push(Term {
                kind: TermKind::Var,
                name: b.name.clone(),
                ty: b.ty.clone(),
                ..Term::default()
            });
            if b.mult != Mult::Erased {
                lin_args.push(lin_atom(&b.name));
            }
            params.push(b.clone());
            taken.insert(b.name.clone());
        }
        inst_term = Term {
            kind: TermKind::App,
            args: app_args,
            ..Term::default()
        };
        if !lin_args.is_empty() {
            inst_lin = app_atom(&inst.name, &lin_args);
        }
    }

    let mut types: Vec<Term> = law.params[n + 1..]
        .iter()
        .map(|b| b.ty.as_deref().cloned().unwrap_or_else(unit_type))
        .collect();
    types.push(law.result.as_deref().cloned().unwrap_or_else(unit_type));

    let mut tsub = det_map();
    for i in 0..n {
        let tmp = format!("$class{i}");
        let tmp_v = var_term(&tmp);
        for t in &mut types {
            *t = subst_term(t, &law.params[i].name, &tmp_v);
        }
        tsub.insert(tmp, head.args[i].clone());
    }
    for t in &mut types {
        let s = subst_many(t, &tsub);
        *t = replace_var_in_term(&s, self_name, &inst_term, &inst_lin)?;
    }

    let rest = &law.params[n + 1..];
    for (i, b) in rest.iter().enumerate() {
        let mut nb = b.clone();
        nb.ty = Some(Box::new(types[i].clone()));
        if taken.contains(&b.name) {
            let mut k = 1usize;
            let mut fresh = format!("{}_{k}", b.name);
            while taken.contains(&fresh) {
                k += 1;
                fresh = format!("{}_{k}", b.name);
            }
            nb.name = fresh.clone();
            let v = Term {
                kind: TermKind::Var,
                name: fresh.clone(),
                ty: nb.ty.clone(),
                ..Term::default()
            };
            let vl = lin_atom(&fresh);
            for t in &mut types[i + 1..] {
                *t = replace_var_in_term(t, &b.name, &v, &vl)?;
            }
        }
        taken.insert(nb.name.clone());
        params.push(nb);
    }
    let final_res = types.pop().unwrap();
    Ok((params, final_res))
}

fn replace_var_in_term(
    t: &Term,
    name: &str,
    arg: &Term,
    lin: &LinExpr,
) -> Result<Term, KernelError> {
    let mut out = subst_term_lin(t, name, arg, Some(lin));
    let mut sub = det_map();
    sub.insert(name.to_string(), lin.clone());
    fn walk(t: &mut Term, name: &str, sub: &DetHashMap<String, LinExpr>) -> Result<(), KernelError> {
        if let Some(ty) = t.ty.as_deref_mut() {
            walk(ty, name, sub)?;
        }
        for b in &mut t.binds {
            if b.name == name {
                return Ok(());
            }
            if let Some(bt) = b.ty.as_deref_mut() {
                walk(bt, name, sub)?;
            }
        }
        if let Some(ref f) = t.formula
            && !(t.kind == TermKind::Refine && t.name == name)
        {
            t.formula = Some(subst_formula(f, sub)?);
        }
        for a in &mut t.args {
            walk(a, name, sub)?;
        }
        for c in &mut t.cases {
            if !hi_kernel::ast::pattern_binds(c.pattern.as_ref(), name)
                && let Some(b) = c.body.as_deref_mut()
            {
                walk(b, name, sub)?;
            }
        }
        Ok(())
    }
    walk(&mut out, name, &sub)?;
    Ok(out)
}

fn has_nat_sub(t: &Term) -> bool {
    if t.kind == TermKind::Prim
        && t.name == "-"
        && t.args.len() == 2
        && is_nat_operand(&t.args[0])
        && is_nat_operand(&t.args[1])
    {
        return true;
    }
    t.args.iter().any(has_nat_sub)
        || t.cases
            .iter()
            .any(|c| c.body.as_deref().is_some_and(has_nat_sub))
}

fn is_nat_operand(t: &Term) -> bool {
    t.ty.as_deref().is_some_and(is_nat_type)
        || (t.kind == TermKind::Lit
            && t.name == "int"
            && parse_num(&t.text).is_ok_and(|n| n >= 0))
}

fn refine_nat_sub_term(t: &mut Term, hyps: &mut Vec<String>) {
    if t.kind == TermKind::Prim
        && t.name == "-"
        && t.args.len() == 2
        && is_nat_operand(&t.args[0])
        && is_nat_operand(&t.args[1])
        && let (Some(a), Some(b)) = (term_to_simple_lin(&t.args[0]), term_to_simple_lin(&t.args[1]))
        && let Ok(diff) = lin_sub(&a, &b)
    {
        if is_const_lin(&diff) {
            if diff.const_val >= 0 {
                t.ty = Some(Box::new(con("Nat")));
            }
        } else if let Ok(text) = canon_text(&atom_f(diff, CompOp::Ge, LinExpr::default()))
            && proves(&text, hyps)
        {
            t.ty = Some(Box::new(con("Nat")));
        }
    }
    if t.kind == TermKind::If && t.args.len() >= 3 {
        let cond_f = if t.args[0].kind == TermKind::Prim && t.args[0].args.len() == 2 {
            let op = match t.args[0].name.as_str() {
                "==" | "=" => Some(CompOp::Eq),
                "!=" | "≠" => Some(CompOp::Ne),
                "<" => Some(CompOp::Lt),
                "<=" | "≤" => Some(CompOp::Le),
                ">" => Some(CompOp::Gt),
                ">=" | "≥" => Some(CompOp::Ge),
                _ => None,
            };
            op.and_then(|c| {
                let l = term_to_simple_lin(&t.args[0].args[0])?;
                let r = term_to_simple_lin(&t.args[0].args[1])?;
                Some(atom_f(l, c, r))
            })
        } else {
            None
        };
        refine_nat_sub_term(&mut t.args[0], hyps);
        if let Some(ref f) = cond_f
            && let Ok(ct) = canon_text(f)
        {
            hyps.push(ct);
            refine_nat_sub_term(&mut t.args[1], hyps);
            hyps.pop();
        } else {
            refine_nat_sub_term(&mut t.args[1], hyps);
        }
        if let Some(ref f) = cond_f
            && let Ok(nt) = canon_text(&hi_kernel::formula::negate_formula(f))
        {
            hyps.push(nt);
            refine_nat_sub_term(&mut t.args[2], hyps);
            hyps.pop();
        } else {
            refine_nat_sub_term(&mut t.args[2], hyps);
        }
        return;
    }
    for a in &mut t.args {
        refine_nat_sub_term(a, hyps);
    }
    for c in &mut t.cases {
        if let Some(b) = c.body.as_deref_mut() {
            refine_nat_sub_term(b, hyps);
        }
    }
}

fn formula_to_expr(f: &SynFormula) -> Result<Expr, KernelError> {
    match f.kind {
        SynFormulaKind::Var => {
            let mut e = Expr::empty(ExprKind::Ident, f.span);
            e.name = f.name.clone();
            Ok(e)
        }
        SynFormulaKind::Int => {
            let mut e = Expr::empty(ExprKind::Lit, f.span);
            e.lit = LitKind::Int;
            e.text = f.name.clone();
            Ok(e)
        }
        SynFormulaKind::Float => {
            let mut e = Expr::empty(ExprKind::Lit, f.span);
            e.lit = LitKind::Float;
            e.text = f.name.clone();
            Ok(e)
        }
        SynFormulaKind::String => {
            let mut e = Expr::empty(ExprKind::Lit, f.span);
            e.lit = LitKind::String;
            e.text = f.name.clone();
            Ok(e)
        }
        SynFormulaKind::Char => {
            let mut e = Expr::empty(ExprKind::Lit, f.span);
            e.lit = LitKind::Char;
            e.text = f.name.clone();
            Ok(e)
        }
        SynFormulaKind::App => {
            let mut fn_e = Expr::empty(ExprKind::Ident, f.span);
            fn_e.name = f.name.clone();
            let mut args = Vec::with_capacity(f.args.len());
            for a in &f.args {
                args.push(formula_to_expr(a)?);
            }
            let mut e = Expr::empty(ExprKind::App, f.span);
            e.fn_expr = Some(Box::new(fn_e));
            e.args = args;
            Ok(e)
        }
        _ => Err(KernelError::msg(format!(
            "{} is not an application of functions to variables",
            f.name
        ))),
    }
}

#[allow(dead_code)]
fn _check_unique_cap_import(_t: &Term) -> bool {
    is_unique_cap(_t)
}

#[allow(dead_code)]
fn _use_btree(_m: &BTreeMap<String, i64>) {}
