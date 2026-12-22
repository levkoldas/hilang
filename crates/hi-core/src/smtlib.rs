//! SMT-LIB2 script emitter and external solver cross-checking (`z3`, `cvc5`, `both`, `kernel`).
//!
//! Renders `hyps ⊢ goal` as an SMT-LIB2 script asserting named hypotheses (`h0`, `h1`, ...)
//! and the negated goal (`goal`), with exact definitions for:
//! - `|hi.tdiv|` (truncating division and remainder),
//! - `|hi.wrap|` (64-bit two's-complement wraparound),
//! - `|hi.ford|` (IEEE-754 Float64 ordinal embedding),
//! - `|hi.sint|` (64-bit signed bitvector to Int),
//! - `|hi.len|` (array length over `(Array Int Int)`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::time::Duration;

use hi_base::{DetHashSet, det_set};
use hi_kernel::ast::{CompOp, Formula, KernelError, LinExpr, LogicOp};
use hi_kernel::formula::{
    FLOAT_NEG, FLOAT_ORD, FLOAT_ORD_INF, FLOAT_ORD_NAN, atom_diff, is_bound_name, is_const_lin,
    is_float_head, monomial_factors, parse_formula, parse_lin_text, single_atom, split_app,
};
use hi_solver::{Answer, DEFAULT_TIMEOUT, DualAnswer, SolverError, SolverKind, Status};

/// Configured solver backend mode (`--solver=kernel|z3|cvc5|both`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SolverMode {
    #[default]
    Kernel,
    Z3,
    Cvc5,
    Both,
}

impl SolverMode {
    pub fn parse(s: &str) -> Result<Self, KernelError> {
        match s.trim() {
            "" | "kernel" => Ok(Self::Kernel),
            "z3" => Ok(Self::Z3),
            "cvc5" => Ok(Self::Cvc5),
            "both" => Ok(Self::Both),
            other => Err(KernelError::msg(format!(
                "unknown solver {other:?} (expected kernel, z3, cvc5, or both)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kernel => "kernel",
            Self::Z3 => "z3",
            Self::Cvc5 => "cvc5",
            Self::Both => "both",
        }
    }
}

/// Renders the obligation `hyps ⊢ goal` as a complete SMT-LIB2 script ending in `(check-sat)`.
pub fn render_smtlib(goal: &str, hyps: &[String]) -> Result<String, KernelError> {
    let mut fs = Vec::with_capacity(hyps.len() + 1);
    for h in hyps {
        let f = parse_formula(h)
            .map_err(|e| KernelError::msg(format!("hypothesis {h:?}: {e}")))?;
        fs.push(f);
    }
    let g = parse_formula(goal).map_err(|e| KernelError::msg(format!("goal {goal:?}: {e}")))?;
    fs.push(g);

    let mut w = SmtWriter {
        vars: det_set(),
        funcs: BTreeMap::new(),
        arrays: array_sorted(&fs),
        bound: Vec::new(),
        len: false,
        tdiv: false,
        wrap: false,
        ford: false,
        sint: false,
        floats: float_sorted(&fs),
        float_ops: det_set(),
        float_axioms: det_set(),
        float_inst: BTreeMap::new(),
    };

    let mut asserts = Vec::with_capacity(fs.len());
    for (i, f) in fs.iter().enumerate() {
        let s = w.formula(f)?;
        if i == fs.len() - 1 {
            asserts.push(format!("(assert (! (not {s}) :named goal))"));
        } else {
            asserts.push(format!("(assert (! {s} :named h{i}))"));
        }
    }

    let mut out = String::new();
    out.push_str(
        "(set-option :produce-models true)\n\
         (set-option :produce-unsat-cores true)\n\
         (set-logic ALL)\n",
    );
    if w.tdiv {
        out.push_str(
            "(define-fun |hi.tdiv| ((a Int) (b Int)) Int \
             (ite (= (>= a 0) (> b 0)) (div (abs a) (abs b)) (- (div (abs a) (abs b)))))\n",
        );
    }
    if w.wrap {
        out.push_str(
            "(define-fun |hi.wrap| ((x Int)) Int \
             (- (mod (+ x 9223372036854775808) 18446744073709551616) 9223372036854775808))\n",
        );
    }
    if w.ford {
        let _ = writeln!(
            out,
            "(define-fun |hi.ford| ((x (_ BitVec 64))) Int \
             (ite (fp.isNaN ((_ to_fp 11 53) x)) {FLOAT_ORD_NAN} \
             (ite (= ((_ extract 63 63) x) #b1) (- (bv2nat ((_ extract 62 0) x))) \
             (bv2nat ((_ extract 62 0) x)))))"
        );
    }
    if w.sint {
        out.push_str(
            "(define-fun |hi.sint| ((x (_ BitVec 64))) Int \
             (ite (bvslt x #x0000000000000000) (- (bv2nat x) 18446744073709551616) (bv2nat x)))\n",
        );
    }

    let mut vars: Vec<&str> = w.vars.iter().map(String::as_str).collect();
    vars.sort_unstable();
    for v in vars {
        let sort = if w.arrays.contains(v) {
            "(Array Int Int)"
        } else if w.floats.contains(v) {
            "(_ BitVec 64)"
        } else {
            "Int"
        };
        let _ = writeln!(out, "(declare-fun {} () {sort})", smt_symbol(v));
    }
    if w.len {
        out.push_str("(declare-fun |hi.len| ((Array Int Int)) Int)\n");
    }
    for (fn_name, arity) in &w.funcs {
        let args = vec!["Int"; *arity].join(" ");
        let _ = writeln!(out, "(declare-fun {fn_name} ({args}) Int)");
    }

    let mut fops: Vec<&str> = w.float_ops.iter().map(String::as_str).collect();
    fops.sort_unstable();
    for op in fops {
        const BITS: &str = "(_ BitVec 64)";
        let arity = float_arity(op);
        let sig = if arity == 2 {
            format!("{BITS} {BITS}")
        } else {
            BITS.to_string()
        };
        let _ = writeln!(
            out,
            "(declare-fun {} ({sig}) {BITS})",
            smt_function(op, arity)
        );
        if !w.float_axioms.contains(op) {
            continue;
        }
        let (operands, params) = if arity == 2 {
            (vec!["a".to_string(), "b".to_string()], format!("(a {BITS}) (b {BITS})"))
        } else {
            (vec!["a".to_string()], format!("(a {BITS})"))
        };
        let (app, value) = smt_float_op(op, &operands);
        let _ = writeln!(
            out,
            "(assert (forall ({params}) (! (= {} {value}) :pattern ({app}))))",
            smt_fp(&app)
        );
    }
    for (app, value) in &w.float_inst {
        let _ = writeln!(out, "(assert (= {} {value}))", smt_fp(app));
    }
    for a in &asserts {
        out.push_str(a);
        out.push('\n');
    }
    out.push_str("(check-sat)\n");
    Ok(out)
}

/// Runs a single external solver (`z3` or `cvc5`) on the rendered SMT-LIB2 script.
pub fn decide_external(
    solver: SolverKind,
    goal: &str,
    hyps: &[String],
    want_core: bool,
    timeout: Duration,
) -> Result<Answer, KernelError> {
    let script = render_smtlib(goal, hyps)?;
    hi_solver::decide(solver.binary_name(), &script, want_core, timeout)
        .map_err(|e| KernelError::msg(e.to_string()))
}

/// Runs both `z3` and `cvc5` in parallel via `hi_solver::cross_check_dual`,
/// failing on Axiom A7 disagreement (`Sat` vs `Unsat`).
pub fn cross_check_external(
    goal: &str,
    hyps: &[String],
    want_core: bool,
    timeout: Duration,
) -> Result<DualAnswer, KernelError> {
    let script = render_smtlib(goal, hyps)?;
    hi_solver::cross_check_dual(&script, want_core, timeout)
        .map_err(|e| KernelError::msg(e.to_string()))
}

/// Structured verdict returned by an external SMT solver check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalVerdict {
    /// External solver(s) proved `hyps ⊢ goal` (negated goal is `unsat`),
    /// optionally returning the named unsat-core labels (`h0`, `h1`, ...).
    Unsat {
        solver: String,
        core_labels: Vec<String>,
    },
    /// External solver(s) refuted `hyps ⊢ goal` with a counterexample model.
    Sat { solver: String, model: String },
    /// External solver(s) returned `unknown` or `SolverMode::Kernel` was requested.
    Unknown,
}

/// Runs external solver(s) according to `mode`, returning a structured [`ExternalVerdict`].
/// Under [`SolverMode::Both`], runs `z3` and `cvc5` in parallel via `cross_check_dual`
/// and returns a hard Axiom A7 disagreement error if one says `Sat` and the other `Unsat`.
pub fn decide_with_solver_mode(
    mode: SolverMode,
    goal: &str,
    hyps: &[String],
    want_core: bool,
) -> Result<ExternalVerdict, KernelError> {
    match mode {
        SolverMode::Kernel => Ok(ExternalVerdict::Unknown),
        SolverMode::Z3 => {
            let ans = decide_external(SolverKind::Z3, goal, hyps, want_core, DEFAULT_TIMEOUT)?;
            Ok(verdict_from_answer(ans))
        }
        SolverMode::Cvc5 => {
            let ans = decide_external(SolverKind::Cvc5, goal, hyps, want_core, DEFAULT_TIMEOUT)?;
            Ok(verdict_from_answer(ans))
        }
        SolverMode::Both => {
            let dual = cross_check_external(goal, hyps, want_core, DEFAULT_TIMEOUT)?;
            match dual.agreed_status() {
                Some(Status::Unsat) => {
                    let mut core = dual.first.core;
                    for lbl in dual.second.core {
                        if !core.contains(&lbl) {
                            core.push(lbl);
                        }
                    }
                    Ok(ExternalVerdict::Unsat {
                        solver: format!("{} and {}", dual.first.solver, dual.second.solver),
                        core_labels: core,
                    })
                }
                Some(Status::Sat) => Ok(ExternalVerdict::Sat {
                    solver: format!("{} and {}", dual.first.solver, dual.second.solver),
                    model: dual.first.model,
                }),
                _ => {
                    if dual.first.status == Status::Unsat {
                        Ok(verdict_from_answer(dual.first))
                    } else if dual.second.status == Status::Unsat {
                        Ok(verdict_from_answer(dual.second))
                    } else if dual.first.status == Status::Sat {
                        Ok(verdict_from_answer(dual.first))
                    } else if dual.second.status == Status::Sat {
                        Ok(verdict_from_answer(dual.second))
                    } else {
                        Ok(ExternalVerdict::Unknown)
                    }
                }
            }
        }
    }
}

fn verdict_from_answer(ans: Answer) -> ExternalVerdict {
    match ans.status {
        Status::Unsat => ExternalVerdict::Unsat {
            solver: ans.solver,
            core_labels: ans.core,
        },
        Status::Sat => ExternalVerdict::Sat {
            solver: ans.solver,
            model: ans.model,
        },
        Status::Unknown => ExternalVerdict::Unknown,
    }
}

/// Cross-checks a goal according to `mode`. Returns `Ok(Some(core_hyps))` if an external
/// solver returned an unsat core, `Ok(None)` if `Kernel` or no core, or `Err` on solver
/// counterexample / disagreement.
pub fn check_with_solver_mode(
    mode: SolverMode,
    goal: &str,
    hyps: &[String],
    want_core: bool,
) -> Result<Option<Vec<String>>, KernelError> {
    match decide_with_solver_mode(mode, goal, hyps, want_core)? {
        ExternalVerdict::Unsat { core_labels, .. } => Ok(select_core_hyps(&core_labels, hyps)),
        ExternalVerdict::Sat { solver, model } => Err(KernelError::msg(format!(
            "counterexample from {solver}: {model}"
        ))),
        ExternalVerdict::Unknown => Ok(None),
    }
}

/// Selects the subset of `hyps` named by `h<i>` labels in `core_labels`.
pub fn select_core_hyps(core_labels: &[String], hyps: &[String]) -> Option<Vec<String>> {
    if core_labels.is_empty() {
        return None;
    }
    let mut focused = Vec::new();
    for label in core_labels {
        if let Some(rest) = label.strip_prefix('h')
            && let Ok(idx) = rest.parse::<usize>()
            && let Some(h) = hyps.get(idx)
        {
            focused.push(h.clone());
        }
    }
    if focused.is_empty() {
        None
    } else {
        Some(focused)
    }
}

pub fn solver_error_to_kernel(err: SolverError) -> KernelError {
    KernelError::msg(err.to_string())
}

// ---------------------------------------------------------------------------
// Internal SMT-LIB2 Writer
// ---------------------------------------------------------------------------

struct SmtWriter {
    vars: DetHashSet<String>,
    funcs: BTreeMap<String, usize>,
    arrays: DetHashSet<String>,
    bound: Vec<String>,
    len: bool,
    tdiv: bool,
    wrap: bool,
    ford: bool,
    sint: bool,
    floats: DetHashSet<String>,
    float_ops: DetHashSet<String>,
    float_axioms: DetHashSet<String>,
    float_inst: BTreeMap<String, String>,
}

fn float_arity(head: &str) -> usize {
    if head == FLOAT_NEG || head == FLOAT_ORD {
        1
    } else {
        2
    }
}

fn smt_float_op(op: &str, operands: &[String]) -> (String, String) {
    let app = format!("({} {})", smt_function(op, operands.len()), operands.join(" "));
    let fp_fn = match op {
        "$fadd" => Some("fp.add"),
        "$fsub" => Some("fp.sub"),
        "$fmul" => Some("fp.mul"),
        "$fdiv" => Some("fp.div"),
        _ => None,
    };
    let val = if let Some(f) = fp_fn {
        format!("({f} RNE {} {})", smt_fp(&operands[0]), smt_fp(&operands[1]))
    } else {
        format!("(fp.neg {})", smt_fp(&operands[0]))
    };
    (app, val)
}

fn smt_fp(bits: &str) -> String {
    format!("((_ to_fp 11 53) {bits})")
}

fn smt_bits(n: i64) -> String {
    format!("#x{:016x}", n as u64)
}

fn smt_int(n: i64) -> String {
    if n < 0 {
        if n == i64::MIN {
            "(- 9223372036854775808)".to_string()
        } else {
            format!("(- {})", -n)
        }
    } else {
        n.to_string()
    }
}

fn smt_ord_float(c: i64) -> String {
    let bits = if c < 0 {
        ((-c) as u64) | (1u64 << 63)
    } else {
        c as u64
    };
    smt_fp(&smt_bits(bits as i64))
}

fn smt_ord_le(a: &str, c: i64) -> String {
    if c >= FLOAT_ORD_NAN {
        return "true".to_string();
    }
    if c < -FLOAT_ORD_INF {
        return "false".to_string();
    }
    format!("(and (not (fp.isNaN {a})) (fp.leq {a} {}))", smt_ord_float(c))
}

fn smt_ord_eq(a: &str, c: i64) -> String {
    if c == FLOAT_ORD_NAN {
        return format!("(fp.isNaN {a})");
    }
    if !(-FLOAT_ORD_INF..=FLOAT_ORD_INF).contains(&c) {
        return "false".to_string();
    }
    format!("(fp.eq {a} {})", smt_ord_float(c))
}

fn array_sorted(fs: &[Formula]) -> DetHashSet<String> {
    let mut arrays = det_set();
    let mut len_args = det_set();
    let mut other = det_set();
    let mut len_other = false;

    fn visit_key(
        k: &str,
        arrays: &mut DetHashSet<String>,
        len_args: &mut DetHashSet<String>,
        other: &mut DetHashSet<String>,
        len_other: &mut bool,
    ) {
        let factors = monomial_factors(k);
        if factors.len() > 1 {
            for x in factors {
                visit_key(x, arrays, len_args, other, len_other);
            }
            return;
        }
        let Some((head, args)) = split_app(k) else {
            other.insert(k.to_string());
            return;
        };
        for (i, a) in args.iter().enumerate() {
            let Ok(l) = parse_lin_text(a) else {
                continue;
            };
            if i == 0 && ((head == "array_get" && args.len() == 2) || (head == "len" && args.len() == 1)) {
                if let Some(x) = single_atom(&l)
                    && !is_bound_name(x)
                    && !x.contains('(')
                    && monomial_factors(x).len() == 1
                {
                    if head == "array_get" {
                        arrays.insert(x.to_string());
                    } else {
                        len_args.insert(x.to_string());
                    }
                    continue;
                }
                if head == "len" {
                    *len_other = true;
                }
            }
            for key in l.coeff.keys() {
                visit_key(key, arrays, len_args, other, len_other);
            }
        }
    }

    fn walk(
        f: &Formula,
        arrays: &mut DetHashSet<String>,
        len_args: &mut DetHashSet<String>,
        other: &mut DetHashSet<String>,
        len_other: &mut bool,
    ) {
        for l in [f.left.as_ref(), f.right.as_ref()].into_iter().flatten() {
            for k in l.coeff.keys() {
                visit_key(k, arrays, len_args, other, len_other);
            }
        }
        for a in &f.args {
            walk(a, arrays, len_args, other, len_other);
        }
    }

    for f in fs {
        walk(f, &mut arrays, &mut len_args, &mut other, &mut len_other);
    }
    if len_other {
        return det_set();
    }
    if len_args.iter().any(|x| !arrays.contains(x)) {
        return det_set();
    }
    if arrays.iter().any(|x| other.contains(x)) {
        return det_set();
    }
    arrays
}

fn float_sorted(fs: &[Formula]) -> DetHashSet<String> {
    let mut float_use = det_set();
    let mut int_use = det_set();

    fn visit_key(
        k: &str,
        is_float: bool,
        float_use: &mut DetHashSet<String>,
        int_use: &mut DetHashSet<String>,
    ) {
        let factors = monomial_factors(k);
        if factors.len() > 1 {
            for x in factors {
                visit_key(x, false, float_use, int_use);
            }
            return;
        }
        let Some((head, texts)) = split_app(k) else {
            if is_float {
                float_use.insert(k.to_string());
            } else {
                int_use.insert(k.to_string());
            }
            return;
        };
        let operands = is_float_head(head) && texts.len() == float_arity(head);
        for t in texts {
            if let Ok(l) = parse_lin_text(t) {
                visit_lin(&l, operands, float_use, int_use);
            }
        }
    }

    fn visit_lin(
        l: &LinExpr,
        is_float: bool,
        float_use: &mut DetHashSet<String>,
        int_use: &mut DetHashSet<String>,
    ) {
        let single = single_atom(l).is_some();
        for (k, &c) in &l.coeff {
            if c != 0 {
                visit_key(k, is_float && single, float_use, int_use);
            }
        }
    }

    fn walk(f: &Formula, float_use: &mut DetHashSet<String>, int_use: &mut DetHashSet<String>) {
        if let Some(ref l) = f.left {
            visit_lin(l, false, float_use, int_use);
        }
        if let Some(ref r) = f.right {
            visit_lin(r, false, float_use, int_use);
        }
        for a in &f.args {
            walk(a, float_use, int_use);
        }
    }

    for f in fs {
        walk(f, &mut float_use, &mut int_use);
    }
    let mut out = det_set();
    for k in float_use {
        if !int_use.contains(&k) && !is_bound_name(&k) {
            out.insert(k);
        }
    }
    out
}

impl SmtWriter {
    fn formula(&mut self, f: &Formula) -> Result<String, KernelError> {
        match f.kind {
            LogicOp::True => Ok("true".to_string()),
            LogicOp::False => Ok("false".to_string()),
            LogicOp::Not => {
                let a = self.formula(&f.args[0])?;
                Ok(format!("(not {a})"))
            }
            LogicOp::And | LogicOp::Or => {
                let op = if f.kind == LogicOp::Or { "or" } else { "and" };
                let parts: Vec<String> = f
                    .args
                    .iter()
                    .map(|a| self.formula(a))
                    .collect::<Result<_, _>>()?;
                Ok(format!("({op} {})", parts.join(" ")))
            }
            LogicOp::Forall | LogicOp::Exists => {
                let x = smt_symbol(&f.var);
                self.bound.push(f.var.clone());
                let mut guard = Vec::new();
                if let Some(ref lo) = f.left {
                    let e = self.lin(lo)?;
                    guard.push(format!("(<= {e} {x})"));
                }
                if let Some(ref hi) = f.right {
                    let e = self.lin(hi)?;
                    guard.push(format!("(<= {x} {e})"));
                }
                let body = self.formula(&f.args[0]);
                self.bound.pop();
                let body = body?;
                let g = match guard.len() {
                    0 => "true".to_string(),
                    1 => guard.remove(0),
                    _ => format!("(and {} {})", guard[0], guard[1]),
                };
                if f.kind == LogicOp::Forall {
                    Ok(format!("(forall (({x} Int)) (=> {g} {body}))"))
                } else {
                    Ok(format!("(exists (({x} Int)) (and {g} {body}))"))
                }
            }
            LogicOp::Atom => {
                if let Some(s) = self.float_atom(f)? {
                    return Ok(s);
                }
                let l = self.lin(f.left.as_ref().unwrap_or(&LinExpr::default()))?;
                let r = self.lin(f.right.as_ref().unwrap_or(&LinExpr::default()))?;
                let s = match f.comp {
                    CompOp::Le => format!("(<= {l} {r})"),
                    CompOp::Lt => format!("(< {l} {r})"),
                    CompOp::Eq => format!("(= {l} {r})"),
                    CompOp::Ne => format!("(not (= {l} {r}))"),
                    CompOp::Ge => format!("(>= {l} {r})"),
                    CompOp::Gt => format!("(> {l} {r})"),
                };
                Ok(s)
            }
        }
    }

    fn float_term(&mut self, l: &LinExpr) -> Result<String, KernelError> {
        if is_const_lin(l) {
            return Ok(smt_bits(l.const_val));
        }
        if let Some(key) = single_atom(l) {
            if let Some((head, texts)) = split_app(key)
                && head != FLOAT_ORD
                && is_float_head(head)
                && texts.len() == float_arity(head)
            {
                let owned: Vec<String> = texts.into_iter().map(str::to_string).collect();
                return self.float_app(head, &owned);
            }
            if self.floats.contains(key) {
                self.vars.insert(key.to_string());
                return Ok(smt_symbol(key));
            }
        }
        let s = self.lin(l)?;
        Ok(format!("((_ int2bv 64) {s})"))
    }

    fn float_app(&mut self, head: &str, texts: &[String]) -> Result<String, KernelError> {
        let mut parts = Vec::with_capacity(texts.len());
        for t in texts {
            let l = parse_lin_text(t)?;
            parts.push(self.float_term(&l)?);
        }
        if head == FLOAT_ORD {
            return Ok(parts.remove(0));
        }
        self.float_ops.insert(head.to_string());
        let (app, value) = smt_float_op(head, &parts);
        if self.bound.is_empty() {
            self.float_inst.insert(app.clone(), value);
        } else {
            self.float_axioms.insert(head.to_string());
        }
        Ok(app)
    }

    fn float_atom(&mut self, f: &Formula) -> Result<Option<String>, KernelError> {
        let Ok((d, comp)) = atom_diff(f) else {
            return Ok(None);
        };
        let mut keys = Vec::new();
        for (k, &c) in &d.coeff {
            if c == 0 {
                continue;
            }
            let Some((head, texts)) = split_app(k) else {
                return Ok(None);
            };
            if head != FLOAT_ORD || texts.len() != 1 || monomial_factors(k).len() != 1 {
                return Ok(None);
            }
            keys.push(k.clone());
        }
        let mut operand = |k: &str| -> Result<String, KernelError> {
            let (_, texts) = split_app(k).unwrap();
            let owned = vec![texts[0].to_string()];
            let bits = self.float_app(FLOAT_ORD, &owned)?;
            Ok(smt_fp(&bits))
        };

        if keys.len() == 1 {
            let c0 = d.coeff[&keys[0]];
            if (c0 == 1 || c0 == -1) && d.const_val != i64::MIN {
                let a = operand(&keys[0])?;
                if c0 == 1 {
                    let s = match comp {
                        CompOp::Le => smt_ord_le(&a, -d.const_val),
                        CompOp::Eq => smt_ord_eq(&a, -d.const_val),
                        _ => format!("(not {})", smt_ord_eq(&a, -d.const_val)),
                    };
                    return Ok(Some(s));
                } else {
                    let s = match comp {
                        CompOp::Le => format!("(not {})", smt_ord_le(&a, d.const_val - 1)),
                        CompOp::Eq => smt_ord_eq(&a, d.const_val),
                        _ => format!("(not {})", smt_ord_eq(&a, d.const_val)),
                    };
                    return Ok(Some(s));
                }
            }
        } else if keys.len() == 2 {
            let c0 = d.coeff[&keys[0]];
            let c1 = d.coeff[&keys[1]];
            if c0 == -c1 && (c0 == 1 || c0 == -1) {
                let (p, n) = if c0 == 1 {
                    (&keys[0], &keys[1])
                } else {
                    (&keys[1], &keys[0])
                };
                let a = operand(p)?;
                let b = operand(n)?;
                let le = |x: &str, y: &str| {
                    format!("(or (fp.isNaN {y}) (and (not (fp.isNaN {x})) (fp.leq {x} {y})))")
                };
                let eq = format!(
                    "(or (and (fp.isNaN {a}) (fp.isNaN {b})) (fp.eq {a} {b}))"
                );
                let res = match (comp, d.const_val) {
                    (CompOp::Le, 0) => Some(le(&a, &b)),
                    (CompOp::Le, 1) => Some(format!("(not {})", le(&b, &a))),
                    (CompOp::Eq, 0) => Some(eq),
                    (CompOp::Ne, 0) => Some(format!("(not {eq})")),
                    _ => None,
                };
                return Ok(res);
            }
        }
        Ok(None)
    }

    fn lin(&mut self, l: &LinExpr) -> Result<String, KernelError> {
        let mut parts = Vec::new();
        if l.const_val != 0 {
            parts.push(smt_int(l.const_val));
        }
        for (k, &c) in &l.coeff {
            if c == 0 {
                continue;
            }
            let mut a = self.atom(k)?;
            if c != 1 {
                a = format!("(* {} {a})", smt_int(c));
            }
            parts.push(a);
        }
        match parts.len() {
            0 => Ok("0".to_string()),
            1 => Ok(parts.remove(0)),
            _ => Ok(format!("(+ {})", parts.join(" "))),
        }
    }

    fn atom(&mut self, key: &str) -> Result<String, KernelError> {
        let factors = monomial_factors(key);
        if factors.len() > 1 {
            let parts: Vec<String> = factors
                .into_iter()
                .map(|x| self.atom(x))
                .collect::<Result<_, _>>()?;
            return Ok(format!("(* {})", parts.join(" ")));
        }
        let Some((head, texts)) = split_app(key) else {
            if !self.bound.iter().any(|b| b == key) {
                self.vars.insert(key.to_string());
            }
            if self.floats.contains(key) {
                self.sint = true;
                return Ok(format!("(|hi.sint| {})", smt_symbol(key)));
            }
            return Ok(smt_symbol(key));
        };
        if is_float_head(head) && texts.len() == float_arity(head) {
            let owned: Vec<String> = texts.into_iter().map(str::to_string).collect();
            let bits = self.float_app(head, &owned)?;
            if head == FLOAT_ORD {
                self.ford = true;
                return Ok(format!("(|hi.ford| {bits})"));
            }
            self.sint = true;
            return Ok(format!("(|hi.sint| {bits})"));
        }
        let mut args = Vec::with_capacity(texts.len());
        for t in &texts {
            let l = parse_lin_text(t)?;
            args.push(self.lin(&l)?);
        }
        let is_arr = texts.first().is_some_and(|t| self.arrays.contains(*t));
        match (head, args.len(), is_arr) {
            ("array_get", 2, true) => return Ok(format!("(select {} {})", args[0], args[1])),
            ("len", 1, true) => {
                self.len = true;
                return Ok(format!("(|hi.len| {})", args[0]));
            }
            ("$div", 2, _) => {
                self.tdiv = true;
                return Ok(format!("(|hi.tdiv| {} {})", args[0], args[1]));
            }
            ("$mod", 2, _) => {
                self.tdiv = true;
                return Ok(format!(
                    "(- {} (* {} (|hi.tdiv| {} {})))",
                    args[0], args[1], args[0], args[1]
                ));
            }
            ("$wrapadd", 2, _) => {
                self.wrap = true;
                return Ok(format!("(|hi.wrap| (+ {} {}))", args[0], args[1]));
            }
            ("$wrapsub", 2, _) => {
                self.wrap = true;
                return Ok(format!("(|hi.wrap| (- {} {}))", args[0], args[1]));
            }
            ("$wrapmul", 2, _) => {
                self.wrap = true;
                return Ok(format!("(|hi.wrap| (* {} {}))", args[0], args[1]));
            }
            _ => {}
        }
        let fn_name = smt_function(head, args.len());
        self.funcs.insert(fn_name.clone(), args.len());
        if args.is_empty() {
            Ok(fn_name)
        } else {
            Ok(format!("({fn_name} {})", args.join(" ")))
        }
    }
}

fn url_path_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        let keep = b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'-' | b'_' | b'.' | b'~' | b'!' | b'$' | b'&' | b'\'' | b'(' | b')' | b'*'
                    | b'+' | b',' | b';' | b'=' | b':' | b'@'
            );
        if keep && b != b'|' && b != b'\\' {
            out.push(b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

fn smt_symbol(name: &str) -> String {
    format!("|v.{}|", url_path_escape(name))
}

fn smt_function(name: &str, arity: usize) -> String {
    format!("|f{arity}.{}|", url_path_escape(name))
}
