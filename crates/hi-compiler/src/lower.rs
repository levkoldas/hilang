//! Entry ABI checking, effect-handler lowering, bounded compile-time constant
//! evaluation, semantic metadata extraction, and freestanding arena sizing.

use std::collections::BTreeMap;

use hi_codegen::DEFAULT_ARENA_BYTES;
use hi_hash::CborValue;
use hi_kernel::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, Decl, Grade, ModuleData, Pattern, PatternKind, Term, TermKind,
};
use hi_syntax::Rights;

use crate::options::Config;

const MAX_EVAL_STEPS: usize = 1 << 16;
const MAX_EVAL_DEPTH: usize = 256;
const ARENA_PAGE: u64 = 4096;

/// Selects the native entry declaration of `md`, matching `hi_mir::build::pick_entry`.
#[must_use]
pub fn pick_entry(md: &ModuleData) -> Option<&Decl> {
    pick_entry_for_target(md, hi_mir::Target::X86_64)
}

/// Selects the entry declaration of `md` for `target`, matching `hi_mir::build::pick_entry`.
#[must_use]
pub fn pick_entry_for_target(md: &ModuleData, target: hi_mir::Target) -> Option<&Decl> {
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
        .find(|d| d.params.len() == 1 && hi_mir::entry_of(md, d, target).is_ok())
        .or_else(|| {
            funcs
                .iter()
                .copied()
                .find(|d| d.params.is_empty() && hi_mir::entry_of(md, d, target).is_ok())
        })
        .or_else(|| funcs.first().copied())
}

/// Validates that the program's entry function conforms to the strict C18
/// native entry ABI (`hi_mir::check_entry_shape`).
pub fn check_entry(md: &ModuleData) -> Result<(), String> {
    check_entry_for_target(md, hi_mir::Target::X86_64)
}

/// Validates that the program's entry function conforms to the strict C18
/// entry ABI for `target` (only an `Int`/`Nat` parameter list with 128-bit
/// linear refinements, a single `Array String` / `List String`, or an eBPF
/// context parameter on `Target::Bpf`).
pub fn check_entry_for_target(md: &ModuleData, target: hi_mir::Target) -> Result<(), String> {
    let erased = hi_core::erase_capabilities(md.clone());
    let Some(entry) = pick_entry_for_target(&erased, target) else {
        return Ok(());
    };
    hi_mir::check_entry_shape(&erased, entry, target)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Lowers effect handlers from the module's native root (entry function).
pub fn lower_effects_for(md: &ModuleData) -> Result<ModuleData, hi_kernel::ast::KernelError> {
    let Some(entry) = pick_entry(md) else {
        return Ok(md.clone());
    };
    let (lowered, _) = hi_core::lower_effects(md.clone(), &entry.name)?;
    Ok(lowered)
}

/// Computes the freestanding arena size in bytes for `md`: explicit `--arena`,
/// else the entry's proved constant allocation bound rounded up to 4 KiB pages,
/// else [`DEFAULT_ARENA_BYTES`].
#[must_use]
pub(crate) fn arena_for(cfg: &Config, md: &ModuleData) -> u64 {
    if cfg.arena_bytes != 0 {
        return cfg.arena_bytes;
    }
    if let Some(entry) = pick_entry(md)
        && let Some(bound) = allocation_bound(entry)
        && bound <= u64::MAX - ARENA_PAGE
    {
        let rounded = bound.div_ceil(ARENA_PAGE) * ARENA_PAGE;
        return rounded.max(ARENA_PAGE);
    }
    DEFAULT_ARENA_BYTES
}

fn allocation_bound(d: &Decl) -> Option<u64> {
    for c in &d.contracts {
        if c.kind == "allocation"
            && let Some(g) = &c.grade
            && let Some(n) = eval_const_grade(g)
        {
            return Some(n);
        }
    }
    None
}

fn eval_const_grade(g: &Grade) -> Option<u64> {
    use hi_base::GradeOp;
    match g.op {
        GradeOp::Zero => Some(0),
        GradeOp::One => Some(1),
        GradeOp::Literal => Some(g.value),
        GradeOp::Add => {
            let mut sum = 0u64;
            for a in &g.args {
                sum = sum.checked_add(eval_const_grade(a)?)?;
            }
            Some(sum)
        }
        GradeOp::Mul => {
            let mut prod = 1u64;
            for a in &g.args {
                prod = prod.checked_mul(eval_const_grade(a)?)?;
            }
            Some(prod)
        }
        GradeOp::Max => g.args.iter().try_fold(0u64, |acc, a| {
            eval_const_grade(a).map(|v| acc.max(v))
        }),
        GradeOp::Min => {
            let first = g.args.first()?;
            let init = eval_const_grade(first)?;
            g.args[1..].iter().try_fold(init, |acc, a| {
                eval_const_grade(a).map(|v| acc.min(v))
            })
        }
        _ => None,
    }
}

/// Evaluates every closed 0-argument declaration of `md` under bounded
/// compile-time semantics, returning constant word values usable by `hi-mir`.
#[must_use]
pub fn lower_constants(md: &ModuleData) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    let mut funcs: BTreeMap<&str, &Decl> = BTreeMap::new();
    let mut ctors: BTreeMap<&str, bool> = BTreeMap::new();
    for d in &md.decls {
        funcs.insert(d.name.as_str(), d);
        for c in &d.ctors {
            ctors.insert(c.name.as_str(), true);
        }
    }
    for d in &md.decls {
        let Some(body) = d.body.as_deref() else {
            continue;
        };
        if !d.params.is_empty() {
            continue;
        }
        let mut steps = 0usize;
        let env = BTreeMap::new();
        if let Some(CVal::Word(w)) = eval_value(body, &env, &funcs, &ctors, &mut steps, 0) {
            out.insert(d.name.clone(), w);
        }
    }
    out
}

#[derive(Clone)]
enum CVal {
    Word(u64),
    Obj { ctor: String, fields: Vec<CVal> },
}

const PAIR_CTOR: &str = "(,)";
const INL_CTOR: &str = "inl";
const INR_CTOR: &str = "inr";

fn eval_word(
    t: &Term,
    env: &BTreeMap<String, CVal>,
    funcs: &BTreeMap<&str, &Decl>,
    ctors: &BTreeMap<&str, bool>,
    steps: &mut usize,
    depth: usize,
) -> Option<u64> {
    match eval_value(t, env, funcs, ctors, steps, depth)? {
        CVal::Word(w) => Some(w),
        CVal::Obj { .. } => None,
    }
}

fn eval_value(
    t: &Term,
    env: &BTreeMap<String, CVal>,
    funcs: &BTreeMap<&str, &Decl>,
    ctors: &BTreeMap<&str, bool>,
    steps: &mut usize,
    depth: usize,
) -> Option<CVal> {
    if depth > MAX_EVAL_DEPTH {
        return None;
    }
    *steps += 1;
    if *steps > MAX_EVAL_STEPS {
        return None;
    }
    match t.kind {
        TermKind::Lit => match t.name.as_str() {
            "int" | "nat" => Some(CVal::Word(t.value)),
            "bool" => Some(CVal::Word(u64::from(t.text.eq_ignore_ascii_case("true")))),
            _ => None,
        },
        TermKind::Var => {
            if let Some(v) = env.get(&t.name) {
                return Some(v.clone());
            }
            if ctors.contains_key(t.name.as_str()) {
                return Some(CVal::Obj {
                    ctor: t.name.clone(),
                    fields: Vec::new(),
                });
            }
            None
        }
        TermKind::Unit => Some(CVal::Word(0)),
        TermKind::Let => {
            if t.args.len() != 2 || t.binds.is_empty() {
                return None;
            }
            let v = eval_value(&t.args[0], env, funcs, ctors, steps, depth + 1)?;
            let mut next = env.clone();
            next.insert(t.binds[0].name.clone(), v);
            eval_value(&t.args[1], &next, funcs, ctors, steps, depth + 1)
        }
        TermKind::If => {
            if t.args.len() != 3 {
                return None;
            }
            let cond = eval_word(&t.args[0], env, funcs, ctors, steps, depth + 1)?;
            let branch = if cond != 0 { &t.args[1] } else { &t.args[2] };
            eval_value(branch, env, funcs, ctors, steps, depth + 1)
        }
        TermKind::Match => {
            if t.args.len() != 1 {
                return None;
            }
            let scrut = eval_value(&t.args[0], env, funcs, ctors, steps, depth + 1)?;
            for c in &t.cases {
                let pat = c.pattern.as_ref()?;
                let body = c.body.as_deref()?;
                let mut next = env.clone();
                if match_const(pat, &scrut, &mut next, ctors)? {
                    return eval_value(body, &next, funcs, ctors, steps, depth + 1);
                }
            }
            None
        }
        TermKind::Prim => {
            if t.args.len() != 2 {
                return None;
            }
            let a = eval_word(&t.args[0], env, funcs, ctors, steps, depth + 1)?;
            let b = eval_word(&t.args[1], env, funcs, ctors, steps, depth + 1)?;
            eval_core_prim(&t.name, a, b).map(CVal::Word)
        }
        TermKind::Prod | TermKind::Inl | TermKind::Inr => {
            let ctor = match t.kind {
                TermKind::Inl => INL_CTOR,
                TermKind::Inr => INR_CTOR,
                _ => PAIR_CTOR,
            };
            let mut fields = Vec::with_capacity(t.args.len());
            for a in &t.args {
                fields.push(eval_value(a, env, funcs, ctors, steps, depth + 1)?);
            }
            Some(CVal::Obj {
                ctor: ctor.to_owned(),
                fields,
            })
        }
        TermKind::Proj => {
            if t.args.len() != 1 || !(1..=2).contains(&t.value) {
                return None;
            }
            match eval_value(&t.args[0], env, funcs, ctors, steps, depth + 1)? {
                CVal::Obj { ctor, fields } if ctor == PAIR_CTOR => {
                    fields.get((t.value - 1) as usize).cloned()
                }
                _ => None,
            }
        }
        TermKind::App => eval_app(t, env, funcs, ctors, steps, depth),
        _ => None,
    }
}

fn eval_app(
    t: &Term,
    env: &BTreeMap<String, CVal>,
    funcs: &BTreeMap<&str, &Decl>,
    ctors: &BTreeMap<&str, bool>,
    steps: &mut usize,
    depth: usize,
) -> Option<CVal> {
    let head = t.args.first()?;
    if head.kind != TermKind::Var {
        return None;
    }
    let name = head.name.as_str();
    let mut args = Vec::with_capacity(t.args.len().saturating_sub(1));
    for a in &t.args[1..] {
        // Skip erased type arguments on array builtins if present.
        if a.is_type() {
            continue;
        }
        args.push(eval_value(a, env, funcs, ctors, steps, depth + 1)?);
    }
    if let Some(&d) = funcs.get(name)
        && let Some(body) = d.body.as_deref()
    {
        if d.params.len() != args.len() {
            return None;
        }
        let mut callee_env = BTreeMap::new();
        for (p, v) in d.params.iter().zip(args) {
            callee_env.insert(p.name.clone(), v);
        }
        return eval_value(body, &callee_env, funcs, ctors, steps, depth + 1);
    }
    if ctors.contains_key(name) {
        return Some(CVal::Obj {
            ctor: name.to_owned(),
            fields: args,
        });
    }
    match name {
        "array_new" => {
            if args.len() != 2 {
                return None;
            }
            let CVal::Word(len) = args[0] else {
                return None;
            };
            if len > (1 << 16) {
                return None;
            }
            Some(CVal::Obj {
                ctor: String::new(),
                fields: vec![args[1].clone(); len as usize],
            })
        }
        "array_get" | ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED => {
            if args.len() != 2 {
                return None;
            }
            let CVal::Obj { ctor, fields } = &args[0] else {
                return None;
            };
            let CVal::Word(idx) = args[1] else {
                return None;
            };
            if !ctor.is_empty() || (idx as usize) >= fields.len() {
                return None;
            }
            Some(fields[idx as usize].clone())
        }
        ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED | "array_set" => {
            if args.len() != 3 {
                return None;
            }
            let CVal::Word(idx) = args[1] else {
                return None;
            };
            let val = args[2].clone();
            let CVal::Obj { ctor, mut fields } = args.into_iter().next()? else {
                return None;
            };
            if !ctor.is_empty() || (idx as usize) >= fields.len() {
                return None;
            }
            fields[idx as usize] = val;
            Some(CVal::Obj { ctor, fields })
        }
        "array_len" => {
            if args.len() != 1 {
                return None;
            }
            let CVal::Obj { ctor, fields } = &args[0] else {
                return None;
            };
            if !ctor.is_empty() {
                return None;
            }
            Some(CVal::Word(fields.len() as u64))
        }
        _ => None,
    }
}

fn match_const(
    p: &Pattern,
    v: &CVal,
    env: &mut BTreeMap<String, CVal>,
    ctors: &BTreeMap<&str, bool>,
) -> Option<bool> {
    match p.kind {
        PatternKind::Wildcard => Some(true),
        PatternKind::Var => {
            if ctors.contains_key(p.name.as_str()) {
                match v {
                    CVal::Obj { ctor, .. } => Some(ctor == &p.name),
                    CVal::Word(_) => None,
                }
            } else {
                env.insert(p.name.clone(), v.clone());
                Some(true)
            }
        }
        PatternKind::Literal => {
            let want: u64 = match p.lit.as_str() {
                "true" => 1,
                "false" | "()" => 0,
                other => other.parse::<i64>().ok()? as u64,
            };
            match v {
                CVal::Word(w) => Some(*w == want),
                CVal::Obj { .. } => None,
            }
        }
        PatternKind::Ctor => {
            let slice = p.args.get(p.implicit..)?;
            match_fields(&p.name, slice, v, env, ctors)
        }
        PatternKind::Tuple => match_fields(PAIR_CTOR, &p.args, v, env, ctors),
        PatternKind::Inl => match_fields(INL_CTOR, &p.args, v, env, ctors),
        PatternKind::Inr => match_fields(INR_CTOR, &p.args, v, env, ctors),
    }
}

fn match_fields(
    ctor_name: &str,
    pats: &[Pattern],
    v: &CVal,
    env: &mut BTreeMap<String, CVal>,
    ctors: &BTreeMap<&str, bool>,
) -> Option<bool> {
    let CVal::Obj { ctor, fields } = v else {
        return None;
    };
    if ctor.is_empty() {
        return None;
    }
    if ctor != ctor_name {
        return Some(false);
    }
    if pats.len() != fields.len() {
        return None;
    }
    let mut trial = env.clone();
    for (pat, fld) in pats.iter().zip(fields.iter()) {
        if !match_const(pat, fld, &mut trial, ctors)? {
            return Some(false);
        }
    }
    *env = trial;
    Some(true)
}

fn eval_core_prim(name: &str, a: u64, b: u64) -> Option<u64> {
    let (sa, sb) = (a as i64, b as i64);
    match name {
        "+" => sa.checked_add(sb).map(|v| v as u64),
        "-" => sa.checked_sub(sb).map(|v| v as u64),
        "*" => sa.checked_mul(sb).map(|v| v as u64),
        "+%" => Some(a.wrapping_add(b)),
        "-%" => Some(a.wrapping_sub(b)),
        "*%" => Some(a.wrapping_mul(b)),
        "/" => {
            if sb == 0 || (sa == i64::MIN && sb == -1) {
                None
            } else {
                Some(sa.wrapping_div(sb) as u64)
            }
        }
        "%" => {
            if sb == 0 || (sa == i64::MIN && sb == -1) {
                None
            } else {
                Some(sa.wrapping_rem(sb) as u64)
            }
        }
        "&" => Some(a & b),
        "|" => Some(a | b),
        "^" => Some(a ^ b),
        "<<" => Some(a << (b & 63)),
        ">>" => Some((sa >> (b & 63)) as u64),
        "=" | "==" => Some(u64::from(a == b)),
        "≠" | "!=" => Some(u64::from(a != b)),
        "<" => Some(u64::from(sa < sb)),
        "≤" | "<=" => Some(u64::from(sa <= sb)),
        ">" => Some(u64::from(sa > sb)),
        "≥" | ">=" => Some(u64::from(sa >= sb)),
        _ => None,
    }
}

/// Extracts manifest semantic metadata (effect rows, protocols, sessions,
/// capabilities, contracts) as canonical [`CborValue`].
#[must_use]
pub fn collect_semantic_metadata(md: &ModuleData) -> CborValue {
    let mut declarers: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    let mut protocols: Vec<CborValue> = Vec::new();
    for d in &md.decls {
        if d.kind == "protocol" {
            let mut roles = Vec::with_capacity(d.fields.len());
            for f in &d.fields {
                declarers
                    .entry(f.name.as_str())
                    .or_default()
                    .push(d.name.clone());
                let sess_str = f
                    .ty
                    .as_deref()
                    .map(ToString::to_string)
                    .unwrap_or_default();
                roles.push(cbor_str_map([
                    ("role", CborValue::Text(f.name.clone())),
                    ("session", CborValue::Text(sess_str)),
                ]));
            }
            protocols.push(cbor_str_map([
                ("name", CborValue::Text(d.name.clone())),
                ("roles", CborValue::Array(roles)),
            ]));
        }
    }

    let mut effect_rows: Vec<(CborValue, CborValue)> = Vec::new();
    let mut sessions: Vec<CborValue> = Vec::new();
    let mut capabilities: Vec<CborValue> = Vec::new();
    let mut contracts: Vec<CborValue> = Vec::new();

    for d in &md.decls {
        if d.body.is_some() {
            let labels = CborValue::Array(
                d.effect
                    .labels
                    .iter()
                    .cloned()
                    .map(CborValue::Text)
                    .collect(),
            );
            effect_rows.push((
                CborValue::Text(d.name.clone()),
                cbor_str_map([
                    ("labels", labels),
                    ("tail", CborValue::Text(d.effect.tail.clone())),
                    ("closed", CborValue::Bool(d.effect.closed)),
                    ("grade", CborValue::Text(d.grade.to_string())),
                ]),
            ));
        }

        let mut collect_auth = |position: &str, name: &str, ty: Option<&Term>| {
            if let Some(t) = ty {
                visit_types(t, &mut |node| match node.kind {
                    TermKind::Cap => {
                        let rights = Rights(node.value as u8).to_string();
                        capabilities.push(cbor_str_map([
                            ("decl", CborValue::Text(d.name.clone())),
                            ("position", CborValue::Text(position.to_owned())),
                            ("name", CborValue::Text(name.to_owned())),
                            ("type", CborValue::Text(node.to_string())),
                            ("resource", CborValue::Text(node.name.clone())),
                            ("rights", CborValue::Text(rights)),
                            ("role", CborValue::Text(node.text.clone())),
                        ]));
                    }
                    TermKind::Sess if node.text.is_empty() => {
                        let protos = declarers
                            .get(node.name.as_str())
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .map(CborValue::Text)
                            .collect();
                        sessions.push(cbor_str_map([
                            ("decl", CborValue::Text(d.name.clone())),
                            ("position", CborValue::Text(position.to_owned())),
                            ("name", CborValue::Text(name.to_owned())),
                            ("role", CborValue::Text(node.name.clone())),
                            ("protocols", CborValue::Array(protos)),
                        ]));
                    }
                    _ => {}
                });
            }
        };

        for p in &d.params {
            collect_auth("param", &p.name, p.ty.as_deref());
        }
        collect_auth("result", "", d.result.as_deref());
        for op in &d.ops {
            collect_auth("op", &op.name, op.ty.as_deref());
        }
        for c in &d.contracts {
            contracts.push(CborValue::Text(c.kind.clone()));
        }
    }

    effect_rows.sort_by(|(a, _), (b, _)| match (a, b) {
        (CborValue::Text(ka), CborValue::Text(kb)) => hi_hash::cbor_key_cmp(ka, kb),
        _ => std::cmp::Ordering::Equal,
    });

    cbor_str_map([
        ("effect_rows", CborValue::Map(effect_rows)),
        ("protocols", CborValue::Array(protocols)),
        ("sessions", CborValue::Array(sessions)),
        ("capabilities", CborValue::Array(capabilities)),
        ("contracts", CborValue::Array(contracts)),
    ])
}

fn visit_types(t: &Term, f: &mut impl FnMut(&Term)) {
    f(t);
    for a in &t.args {
        visit_types(a, f);
    }
    for b in &t.binds {
        if let Some(bt) = b.ty.as_deref() {
            visit_types(bt, f);
        }
    }
    if let Some(ty) = t.ty.as_deref() {
        visit_types(ty, f);
    }
}

pub(crate) fn cbor_str_map<const N: usize>(pairs: [(&str, CborValue); N]) -> CborValue {
    let mut items: Vec<(String, CborValue)> = pairs
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    items.sort_by(|(a, _), (b, _)| hi_hash::cbor_key_cmp(a, b));
    CborValue::Map(
        items
            .into_iter()
            .map(|(k, v)| (CborValue::Text(k), v))
            .collect(),
    )
}
