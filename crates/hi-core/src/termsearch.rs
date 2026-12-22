//! Untrusted termination measure odometer search (`MAX_MEASURE_ASSIGNMENTS = 4096`).
//!
//! Searches structural, linear (`p`, `q - p`, `array_len a - i`), and lexicographic
//! `(structural, linear)` termination measures for single and mutually recursive
//! function groups, validating every candidate directly through
//! `hi_kernel::data_term::check_termination` and synthesizing `ProofKind::Decrease`
//! proofs for `decreasing_by` tactic scripts.

use hi_base::{DetHashMap, DetHashSet, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{
    Decl, KernelError, ModuleData, Proof, ProofKind, Term, TermKind, array_elem, type_base,
    var_term,
};
use hi_kernel::data_term::{check_termination, linear_decrease_goals};
use hi_kernel::proofcheck::ProofEnv;
use hi_kernel::{CheckHooks, Ctx, KEnv};
use hi_syntax::Tactic;

use crate::prover::{DecisionMode, ProveOpts, certify_with, proves};
use crate::tactics::TacticProver;

/// Maximum odometer combinations tested for a mutually recursive group.
pub const MAX_MEASURE_ASSIGNMENTS: usize = 4096;

/// Hooks used during measure candidate validation: answers arithmetic queries via the prover.
struct SearchOnlyHooks;

impl CheckHooks for SearchOnlyHooks {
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

/// Proposes termination measures for `group_names` in `md`, returning a map
/// `fn_name -> metric Term` that passes `hi_kernel::data_term::check_termination`.
pub fn propose_measures_for_group(
    md: &ModuleData,
    group_names: &[String],
) -> Option<DetHashMap<String, Term>> {
    propose_measures_for_group_explained(md, group_names).ok()
}

/// Like [`propose_measures_for_group`], returning a structured `core-type` diagnostic
/// explaining why every candidate measure failed when no valid assignment exists.
pub fn propose_measures_for_group_explained(
    md: &ModuleData,
    group_names: &[String],
) -> Result<DetHashMap<String, Term>, KernelError> {
    let hooks = SearchOnlyHooks;
    let env = KEnv::build(md, det_map(), &hooks);

    let mut group: Vec<&Decl> = Vec::with_capacity(group_names.len());
    for name in group_names {
        let Some(d) = env.decl_by_name(name) else {
            return Err(KernelError::msg(format!("unknown recursive function {name}")));
        };
        group.push(d);
    }
    if group.is_empty() {
        return Err(KernelError::msg("empty recursion group"));
    }

    if group.len() == 1 {
        let d = group[0];
        let m = propose_single_measure(&env, md, d)?;
        let mut out = det_map();
        out.insert(d.name.clone(), m);
        return Ok(out);
    }

    let names: Vec<String> = group.iter().map(|g| g.name.clone()).collect();
    let mut cands: Vec<Vec<Term>> = Vec::with_capacity(group.len());
    let mut lex_cands: Vec<Vec<Term>> = Vec::with_capacity(group.len());
    for &g in &group {
        if let Some(m) = g.metric.as_deref() {
            cands.push(vec![m.clone()]);
            lex_cands.push(vec![m.clone()]);
            continue;
        }
        let mut plain = Vec::new();
        for b in &g.params {
            if b.ty.as_deref().is_some_and(|t| is_inductive(&env, t)) {
                plain.push(var_term(&b.name));
            }
        }
        for p in int_params(g) {
            plain.push(var_term(&p));
        }
        let lin = linear_candidates(g);
        let mut lex = Vec::new();
        for b in &g.params {
            if b.ty.as_deref().is_some_and(|t| is_structural(&env, t)) {
                let v = var_term(&b.name);
                lex.push(v.clone());
                for l in &lin {
                    lex.push(pair_term(v.clone(), l.clone()));
                }
            }
        }
        if plain.is_empty() && !lin.is_empty() {
            plain.extend(lin);
        }
        if plain.is_empty() && lex.is_empty() {
            return Err(KernelError::type_err(
                g.span,
                format!(
                    "termination of the mutually recursive functions {} not proved: {} has no candidate measure (give it a decreases metric)",
                    names.join(", "),
                    g.name
                ),
            ));
        }
        cands.push(plain);
        lex_cands.push(lex);
    }

    match odometer_search(md, &group, &cands) {
        Ok(assign) => Ok(assign),
        Err(first_err) => match odometer_search(md, &group, &lex_cands) {
            Ok(assign) => Ok(assign),
            Err(lex_err) => {
                let last = first_err.or(lex_err).map_or_else(
                    || "no candidate measures".to_string(),
                    |e| e.to_string(),
                );
                Err(KernelError::type_err(
                    group[0].span,
                    format!(
                        "termination of the mutually recursive functions {} not proved: no choice of measures decreases at every call between them (last tried: {last})",
                        names.join(", ")
                    ),
                ))
            }
        },
    }
}

fn strip_term_prefix(fn_name: &str, err: &KernelError) -> String {
    let mut cur = err;
    while let KernelError::InDecl { source, .. } = cur {
        cur = source;
    }
    let owned;
    let raw = match cur {
        KernelError::Diag(d) => d.message.as_str(),
        KernelError::Message(m) => m.as_str(),
        other => {
            owned = other.to_string();
            owned.as_str()
        }
    };
    let prefix = format!("termination of {fn_name} not proved: ");
    raw.strip_prefix(&prefix).unwrap_or(raw).to_string()
}

fn propose_single_measure(env: &KEnv<'_>, md: &ModuleData, d: &Decl) -> Result<Term, KernelError> {
    let mut reasons: Vec<String> = Vec::new();
    // 1. Inductive parameters (structural)
    for b in &d.params {
        if b.ty.as_deref().is_some_and(|t| is_inductive(env, t)) {
            let m = var_term(&b.name);
            match check_candidate_single(md, &d.name, &m) {
                Ok(()) => return Ok(m),
                Err(e) => reasons.push(strip_term_prefix(&d.name, &e)),
            }
        }
    }
    // 2. Linear metrics: p, q - p, array_len a - i
    let lin = linear_candidates(d);
    for m in &lin {
        match check_candidate_single(md, &d.name, m) {
            Ok(()) => return Ok(m.clone()),
            Err(e) => reasons.push(strip_term_prefix(&d.name, &e)),
        }
    }
    // 3. Structural (array or inductive) with optional linear tie-breaker
    for b in &d.params {
        let Some(bt) = b.ty.as_deref() else {
            continue;
        };
        if !is_structural(env, bt) {
            continue;
        }
        let v = var_term(&b.name);
        let mut last_err: Option<KernelError> = None;
        if !is_inductive(env, bt) {
            match check_candidate_single(md, &d.name, &v) {
                Ok(()) => return Ok(v),
                Err(e) => last_err = Some(e),
            }
        }
        for l in &lin {
            let m = pair_term(v.clone(), l.clone());
            match check_candidate_single(md, &d.name, &m) {
                Ok(()) => return Ok(m),
                Err(e) => last_err = Some(e),
            }
        }
        if let Some(e) = last_err {
            reasons.push(format!(
                "{}, ties broken by a linear metric: {}",
                b.name,
                strip_term_prefix(&d.name, &e)
            ));
        }
    }
    if reasons.is_empty() {
        return Err(KernelError::type_err(
            d.span,
            format!("recursive function {} has no termination metric", d.name),
        ));
    }
    Err(KernelError::type_err(
        d.span,
        format!(
            "termination of {} not proved: {}",
            d.name,
            reasons.join("; ")
        ),
    ))
}

fn check_candidate_single(md: &ModuleData, fn_name: &str, metric: &Term) -> Result<(), KernelError> {
    let mut assign = det_map();
    assign.insert(fn_name.to_string(), metric.clone());
    check_candidate_group(md, &[fn_name], &assign)
}

fn check_candidate_group(
    md: &ModuleData,
    names: &[&str],
    assign: &DetHashMap<String, Term>,
) -> Result<(), KernelError> {
    let mut trial = md.clone();
    for d in &mut trial.decls {
        if let Some(m) = assign.get(&d.name) {
            d.metric = Some(Box::new(m.clone()));
        }
    }
    let hooks = SearchOnlyHooks;
    let env = KEnv::build(&trial, det_map(), &hooks);
    let ctx = Ctx::new(&env);
    for &name in names {
        let Some(d) = env.decl_by_name(name) else {
            return Err(KernelError::msg(format!("unknown function {name}")));
        };
        check_termination(&ctx, d)?;
    }
    Ok(())
}

fn odometer_search(
    md: &ModuleData,
    group: &[&Decl],
    cands: &[Vec<Term>],
) -> Result<DetHashMap<String, Term>, Option<KernelError>> {
    if cands.iter().any(Vec::is_empty) {
        return Err(None);
    }
    let names: Vec<&str> = group.iter().map(|g| g.name.as_str()).collect();
    let mut choice = vec![0usize; group.len()];
    let mut last: Option<KernelError> = None;
    for _ in 0..MAX_MEASURE_ASSIGNMENTS {
        let mut assign = det_map();
        for (i, g) in group.iter().enumerate() {
            assign.insert(g.name.clone(), cands[i][choice[i]].clone());
        }
        match check_candidate_group(md, &names, &assign) {
            Ok(()) => return Ok(assign),
            Err(e) => last = Some(e),
        }
        let mut pos = 0;
        while pos < choice.len() {
            choice[pos] += 1;
            if choice[pos] < cands[pos].len() {
                break;
            }
            choice[pos] = 0;
            pos += 1;
        }
        if pos == choice.len() {
            break;
        }
    }
    Err(last)
}

fn is_inductive(env: &KEnv<'_>, t: &Term) -> bool {
    let b = type_base(t);
    b.kind == TermKind::Con && env.data.contains_key(&b.name)
}

fn is_structural(env: &KEnv<'_>, t: &Term) -> bool {
    is_inductive(env, t) || array_elem(t).is_some()
}

fn int_params(d: &Decl) -> Vec<String> {
    d.params
        .iter()
        .filter(|b| {
            b.ty.as_deref()
                .is_some_and(|t| t.kind == TermKind::Con && (t.name == "Int" || t.name == "Nat"))
        })
        .map(|b| b.name.clone())
        .collect()
}

fn linear_candidates(d: &Decl) -> Vec<Term> {
    let ints = int_params(d);
    let mut out = Vec::new();
    for p in &ints {
        out.push(var_term(p));
    }
    for q in &ints {
        for p in &ints {
            if p != q {
                out.push(Term {
                    kind: TermKind::Prim,
                    name: "-".to_string(),
                    args: vec![var_term(q), var_term(p)],
                    ..Term::default()
                });
            }
        }
    }
    for b in &d.params {
        let Some(elem) = b.ty.as_deref().and_then(array_elem) else {
            continue;
        };
        let length = Term {
            kind: TermKind::App,
            args: vec![var_term("array_len"), elem.clone(), var_term(&b.name)],
            ..Term::default()
        };
        for p in &ints {
            out.push(Term {
                kind: TermKind::Prim,
                name: "-".to_string(),
                args: vec![length.clone(), var_term(p)],
                ..Term::default()
            });
        }
    }
    out
}

fn pair_term(a: Term, b: Term) -> Term {
    Term {
        kind: TermKind::Prod,
        args: vec![a, b],
        ..Term::default()
    }
}

/// Synthesizes termination measures for all recursive functions in `md` that lack one,
/// and synthesizes `ProofKind::Decrease` proofs for all functions carrying `decreasing_by`
/// tactic scripts.
pub fn certify_termination(
    md: &mut ModuleData,
    decreasing_by: &DetHashMap<String, Vec<Tactic>>,
) -> Result<(), KernelError> {
    let hooks = SearchOnlyHooks;
    let fn_names: Vec<String> = md
        .decls
        .iter()
        .filter(|d| {
            d.kind == "fn"
                && d.body.is_some()
                && d.metric.is_none()
                && !d.is_partial()
                && !d.effect.contains("div")
        })
        .map(|d| d.name.clone())
        .collect();

    for name in fn_names {
        // Skip if already given a metric by a mutually recursive peer in this loop.
        if md
            .decls
            .iter()
            .find(|d| d.name == name)
            .is_none_or(|d| d.metric.is_some())
        {
            continue;
        }
        let group_names = {
            let env = KEnv::build(md, det_map(), &hooks);
            let Some(d) = env.decl_by_name(&name) else {
                continue;
            };
            let g = recursion_group_names(&env, d);
            let is_triv = {
                let members: DetHashSet<&str> = g.iter().map(String::as_str).collect();
                g.len() == 1 && !has_rec_call(&env, d.body.as_deref().unwrap(), &members)
            };
            if is_triv {
                continue;
            }
            g
        };
        if let Some(assign) = propose_measures_for_group(md, &group_names) {
            for d in &mut md.decls {
                if d.metric.is_none()
                    && let Some(m) = assign.get(&d.name)
                {
                    d.metric = Some(Box::new(m.clone()));
                }
            }
        } else if decreasing_by.contains_key(&name) {
            return Err(KernelError::msg(format!(
                "declaration {name}: no termination measure found for decreasing_by"
            )));
        }
    }

    if decreasing_by.is_empty() {
        return Ok(());
    }

    let mut script_names: Vec<&String> = decreasing_by.keys().collect();
    script_names.sort_unstable();
    let mut synthesized: Vec<(String, Proof)> = Vec::new();
    {
        let env = KEnv::build(md, det_map(), &hooks);
        let ctx = Ctx::new(&env);
        for name in script_names {
            let Some(d) = env.decl_by_name(name) else {
                return Err(KernelError::msg(format!(
                    "declaration {name}: decreasing_by applies to functions only"
                )));
            };
            if d.kind != "fn" {
                return Err(KernelError::msg(format!(
                    "declaration {name}: decreasing_by applies to functions only"
                )));
            }
            let Some(body) = d.body.as_deref() else {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "decreasing_by of {name} proves nothing: {name} has no termination obligation"
                    ),
                ));
            };
            if d.is_partial() || d.effect.contains("div") || !d.has_modifier("total") && d.metric.is_none() {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "decreasing_by of {name} proves nothing: {name} has no termination obligation"
                    ),
                ));
            }
            let group_names = recursion_group_names(&env, d);
            let members: DetHashSet<&str> = group_names.iter().map(String::as_str).collect();
            if !has_rec_call(&env, body, &members) {
                return Err(KernelError::type_err(
                    d.span,
                    format!(
                        "decreasing_by of {name} proves nothing: {name} makes no recursive call"
                    ),
                ));
            }
            let Some(my_metric) = d.metric.as_deref() else {
                return Err(KernelError::type_err(
                    d.span,
                    format!("declaration {name}: no termination measure found for decreasing_by"),
                ));
            };
            let goals = linear_decrease_goals(&ctx, d, my_metric)?;
            let script = &decreasing_by[name];
            let limit = env.decl_order.get(name).copied().unwrap_or(env.decls_len);
            let mut tp = TacticProver::new(&env, limit, md.source);
            let penv = ProofEnv::with_limit(&env, limit);
            let mut sub_proofs = Vec::with_capacity(goals.len());
            for (g, gctx) in &goals {
                let mut p = tp.prove(g, gctx, script)?;
                penv.check(&p, g, gctx, 0)?;
                p.goal = g.to_string();
                sub_proofs.push(p);
            }
            synthesized.push((
                name.clone(),
                Proof {
                    kind: ProofKind::Decrease,
                    args: sub_proofs,
                    span: d.span,
                    ..Proof::default()
                },
            ));
        }
    }
    for (name, proof) in synthesized {
        if let Some(d) = md.decls.iter_mut().find(|d| d.name == name) {
            d.decrease_proof = Some(Box::new(proof));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Recursion-Group Helpers
// ---------------------------------------------------------------------------

fn instance_fields(env: &KEnv<'_>, t: &Term, depth: usize) -> Option<Vec<Term>> {
    if depth > 16 {
        return None;
    }
    let (head, args): (&str, &[Term]) = match t.kind {
        TermKind::Var => (&t.name, &[]),
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            (&t.args[0].name, &t.args[1..])
        }
        _ => return None,
    };
    if let Some((struct_name, field)) = head.rsplit_once('.')
        && let Some(info) = env.data.get(struct_name)
        && info.class
        && info.ctors.len() == 1
        && args.len() == info.tele.len() + 1
    {
        let ci = env.ctor_info.get(&info.ctors[0])?;
        let idx = ci.fields.iter().position(|f| f.name == field)?;
        let fields = instance_fields(env, &args[info.tele.len()], depth + 1)?;
        return instance_fields(env, fields.get(idx)?, depth + 1);
    }
    let d = env.functions.get(head)?;
    if !d.has_modifier("instance") || args.len() != d.params.len() {
        return None;
    }
    let body = d.body.as_deref()?;
    if body.kind != TermKind::App || body.args.is_empty() || body.args[0].kind != TermKind::Var {
        return None;
    }
    let ci = env.ctor_info.get(&body.args[0].name)?;
    let info = env.data.get(&ci.data_name)?;
    if !info.class || body.args.len() != 1 + info.tele.len() + ci.fields.len() {
        return None;
    }
    let mut fields = Vec::with_capacity(ci.fields.len());
    for raw in &body.args[1 + info.tele.len()..] {
        let mut f = raw.clone();
        for (p, a) in d.params.iter().zip(args) {
            f = hi_kernel::ast::subst_term(&f, &p.name, a);
        }
        fields.push(f);
    }
    Some(fields)
}

fn project_instance(env: &KEnv<'_>, t: &Term) -> Option<Term> {
    if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
        return None;
    }
    let (struct_name, field) = t.args[0].name.rsplit_once('.')?;
    let info = env.data.get(struct_name)?;
    if !info.class || info.ctors.len() != 1 || t.args.len() < info.tele.len() + 2 {
        return None;
    }
    let ci = env.ctor_info.get(&info.ctors[0])?;
    let idx = ci.fields.iter().position(|f| f.name == field)?;
    let fields = instance_fields(env, &t.args[1 + info.tele.len()], 0)?;
    let f = fields.get(idx)?.clone();
    let rest = &t.args[2 + info.tele.len()..];
    if rest.is_empty() {
        return Some(f);
    }
    let mut out_args = if f.kind == TermKind::App {
        f.args
    } else {
        vec![f]
    };
    out_args.extend_from_slice(rest);
    Some(Term {
        kind: TermKind::App,
        span: t.span,
        ty: t.ty.clone(),
        effect: t.effect.clone(),
        grade: t.grade.clone(),
        args: out_args,
        ..Term::default()
    })
}

fn recursion_group_names(env: &KEnv<'_>, d: &Decl) -> Vec<String> {
    fn walk_direct(env: &KEnv<'_>, t: &Term, out: &mut DetHashSet<String>) {
        if t.kind == TermKind::App {
            if let Some(proj) = project_instance(env, t) {
                walk_direct(env, &proj, out);
                return;
            }
            if !t.args.is_empty() && t.args[0].kind == TermKind::Var {
                let h = &t.args[0].name;
                if let Some(g) = env.functions.get(h)
                    && !g.is_partial()
                    && !g.effect.contains("div")
                    && t.args.len() > g.params.len()
                {
                    out.insert(h.clone());
                }
                for a in &t.args[1..] {
                    walk_direct(env, a, out);
                }
                return;
            }
        }
        if t.kind == TermKind::Var
            && let Some(g) = env.functions.get(&t.name)
            && !g.is_partial()
            && !g.effect.contains("div")
            && g.params.is_empty()
        {
            out.insert(t.name.clone());
        }
        for a in &t.args {
            walk_direct(env, a, out);
        }
        for c in &t.cases {
            if let Some(b) = c.body.as_deref() {
                walk_direct(env, b, out);
            }
        }
    }
    let direct = |fn_decl: &Decl| -> DetHashSet<String> {
        let mut out = det_set();
        if let Some(b) = fn_decl.body.as_deref() {
            walk_direct(env, b, &mut out);
        }
        out
    };
    let reach = |start: &str| -> DetHashSet<String> {
        let mut seen = det_set();
        let mut stack = vec![start.to_string()];
        while let Some(cur) = stack.pop() {
            if let Some(fd) = env.functions.get(&cur) {
                for nxt in direct(fd) {
                    if seen.insert(nxt.clone()) {
                        stack.push(nxt);
                    }
                }
            }
        }
        seen
    };
    let forward = reach(&d.name);
    let mut group = vec![d.name.clone()];
    for name in forward {
        if name != d.name && reach(&name).contains(&d.name) {
            group.push(name);
        }
    }
    group.sort_unstable();
    group
}

fn has_rec_call(env: &KEnv<'_>, t: &Term, members: &DetHashSet<&str>) -> bool {
    if t.kind == TermKind::App
        && let Some(proj) = project_instance(env, t)
    {
        return has_rec_call(env, &proj, members);
    }
    if t.kind == TermKind::App
        && !t.args.is_empty()
        && t.args[0].kind == TermKind::Var
        && members.contains(t.args[0].name.as_str())
        && env
            .functions
            .get(&t.args[0].name)
            .is_none_or(|g| t.args.len() > g.params.len())
    {
        return true;
    }
    if t.args.iter().any(|a| has_rec_call(env, a, members)) {
        return true;
    }
    t.cases
        .iter()
        .any(|c| c.body.as_deref().is_some_and(|b| has_rec_call(env, b, members)))
}
