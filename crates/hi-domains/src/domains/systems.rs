//! Systems domain family (`boot`, `cfi`, `datalayout`, `embedded`, `linmem`,
//! `link`, `netio`, `secure`, `tier`): 9 domain tables, 55 domain passes, and
//! 5 `--emit` artifact emitters (`unikernel`, `isabelle`, `qualification`,
//! `validation-suite`, `dap-ghosts`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{
    ARRAY_GET_LAST, ARRAY_GET_LAST_UNCHECKED, ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE,
    ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, Binding, Case, Clause, Ctor, DIV_UNCHECKED,
    Decl, KernelError, MOD_UNCHECKED, ModuleData, Obligation, Pattern, PatternKind, Proof,
    ProofKind, Row, Term, TermKind, array_call, array_of, builtin_type,
};
use hi_kernel::{CheckHooks, KEnv, Oracle};
use serde_json::{Map as JsonMap, Value as JsonValue, json};

use crate::dfg::{Dfg, DfgKind};
use crate::domain::{
    DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
    json_to_cbor, require_single,
};
use crate::native;
use crate::rewrite::{fresh_name, union_row};
use crate::sat::SatFormula;
use crate::view::{
    DomainView, Evaluator, Value, ValueKind, ValueReader, applied_call, base_name, diagnostic,
    match_pattern, walk_term,
};

// ===========================================================================
// Shared helpers across the 9 Systems domain families
// ===========================================================================

struct SearchingHooks;

impl CheckHooks for SearchingHooks {
    fn query_oracle(
        &self,
        goal: &str,
        hyps: &[String],
        _ints: &[String],
        _explain: bool,
    ) -> Result<(), KernelError> {
        if hi_core::proves(goal, hyps) {
            Ok(())
        } else {
            Err(KernelError::msg(format!("cannot prove {goal}")))
        }
    }
}

static SEARCHING_HOOKS: SearchingHooks = SearchingHooks;

fn searching_oracle() -> Oracle<'static> {
    Oracle::with_hooks(det_map(), &SEARCHING_HOOKS)
}

fn entry_of(md: &ModuleData) -> Option<&Decl> {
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
        .find(|d| d.params.len() == 1)
        .or_else(|| funcs.iter().copied().find(|d| d.params.is_empty()))
        .or_else(|| funcs.first().copied())
}

fn attr_each(d: &Decl, name: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    for raw in &d.attributes {
        let s = raw.trim();
        if s == name {
            out.push(Vec::new());
        } else if let Some(rest) = s.strip_prefix(name)
            && let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
        {
            let args = inner
                .split(',')
                .map(|a| a.trim().trim_matches('"').to_string())
                .filter(|a| !a.is_empty())
                .collect();
            out.push(args);
        }
    }
    out
}

fn local_attributed<'a>(v: &'a DomainView, name: &str) -> Vec<&'a Decl> {
    v.attributed(name)
        .into_iter()
        .filter(|d| !d.name.contains("::"))
        .collect()
}

fn json_to_fields(val: JsonValue) -> BTreeMap<String, JsonValue> {
    match val {
        JsonValue::Object(map) => map.into_iter().collect(),
        other => {
            let mut out = BTreeMap::new();
            out.insert("results".to_string(), other);
            out
        }
    }
}

fn outcome_check(val: JsonValue) -> DomainOutcome {
    DomainOutcome::checked(json_to_cbor(&val))
}

fn outcome_report_results(val: JsonValue) -> DomainOutcome {
    let cbor = json_to_cbor(&val);
    let mut fields = BTreeMap::new();
    fields.insert("results".to_string(), val);
    DomainOutcome::report(cbor, fields)
}

fn outcome_report_map(val: JsonValue) -> DomainOutcome {
    let cbor = json_to_cbor(&val);
    let fields = json_to_fields(val);
    DomainOutcome::report(cbor, fields)
}

/// Formats a floating-point number like Go's `%.*g` (`sig` significant digits).
fn fmt_g(x: f64, sig: usize) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    if x == 0.0 {
        return "0".to_string();
    }
    let prec = sig.max(1);
    let sci = format!("{:.*e}", prec - 1, x);
    let (mant, exp_str) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp_str.parse().unwrap_or(0);
    if exp < -4 || exp >= prec as i32 {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        let sign = if exp < 0 { "-" } else { "+" };
        let ae = exp.unsigned_abs();
        format!("{m}e{sign}{ae:02}")
    } else {
        let frac = ((prec as i32) - 1 - exp).max(0) as usize;
        let mut s = format!("{x:.frac$}");
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    }
}

/// Formats a slice like Go's `%v` (`[a b c]`).
fn fmt_go_slice<T: std::fmt::Display>(xs: &[T]) -> String {
    let mut out = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
    out
}

fn term_head(t: &Term) -> (&str, &[Term]) {
    match t.kind {
        TermKind::Var => (&t.name, &[]),
        TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
            (&t.args[0].name, &t.args[1..])
        }
        _ => ("", &[]),
    }
}

fn mk_con(name: &str) -> Term {
    Term {
        kind: TermKind::Con,
        name: name.to_string(),
        ..Term::default()
    }
}

fn mk_var(name: &str, ty: Option<Term>, span: Span) -> Term {
    Term {
        kind: TermKind::Var,
        name: name.to_string(),
        ty: ty.map(Box::new),
        span,
        ..Term::default()
    }
}

fn mk_int(n: i64, span: Span) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "int".to_string(),
        text: n.to_string(),
        value: n as u64,
        ty: Some(Box::new(mk_con("Int"))),
        span,
        ..Term::default()
    }
}

fn mk_bool(b: bool, span: Span) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "bool".to_string(),
        text: if b { "true" } else { "false" }.to_string(),
        value: u64::from(b),
        ty: Some(Box::new(mk_con("Bool"))),
        span,
        ..Term::default()
    }
}

fn mk_let(name: &str, val: Term, body: Term) -> Term {
    let span = val.span;
    let bty = val.ty.clone();
    let ty = body.ty.clone();
    let effect = union_row(&val.effect, &body.effect);
    Term {
        kind: TermKind::Let,
        binds: vec![Binding {
            name: name.to_string(),
            mult: Mult::Unrestricted,
            ty: bty,
            span,
            ..Binding::default()
        }],
        args: vec![val, body],
        ty,
        effect,
        span,
        ..Term::default()
    }
}

fn mk_app(head: Term, ty: Option<Term>, span: Span, args: Vec<Term>) -> Term {
    let mut all = Vec::with_capacity(1 + args.len());
    all.push(head);
    all.extend(args);
    Term {
        kind: TermKind::App,
        args: all,
        ty: ty.map(Box::new),
        span,
        ..Term::default()
    }
}

fn array_builtin(
    name: &str,
    ty: Option<Term>,
    elem: Term,
    span: Span,
    args: Vec<Term>,
) -> Term {
    let mut all = Vec::with_capacity(1 + args.len());
    all.push(elem);
    all.extend(args);
    mk_app(mk_var(name, None, span), ty, span, all)
}

fn walk_term_no_types(t: &Term, f: &mut impl FnMut(&Term)) {
    if t.is_type() {
        return;
    }
    f(t);
    for a in &t.args {
        walk_term_no_types(a, f);
    }
    for c in &t.cases {
        if let Some(body) = c.body.as_deref() {
            walk_term_no_types(body, f);
        }
    }
}

fn walk_term_bool(t: &Term, f: &mut impl FnMut(&Term) -> bool) {
    if !f(t) {
        return;
    }
    for a in &t.args {
        walk_term_bool(a, f);
    }
    for c in &t.cases {
        if let Some(body) = c.body.as_deref() {
            walk_term_bool(body, f);
        }
    }
}

fn rewrite_topdown(t: &Term, f: &mut impl FnMut(&Term) -> Option<Term>) -> (Term, bool) {
    if let Some(next) = f(t) {
        return (next, true);
    }
    let mut out = t.clone();
    let mut changed = false;
    for a in &mut out.args {
        let (r, c) = rewrite_topdown(a, f);
        if c {
            *a = r;
            changed = true;
        }
    }
    for k in &mut out.cases {
        if let Some(body) = k.body.as_deref() {
            let (r, c) = rewrite_topdown(body, f);
            if c {
                k.body = Some(Box::new(r));
                changed = true;
            }
        }
    }
    (out, changed)
}

fn rewrite_deep(
    t: &Term,
    ft: &mut impl FnMut(Term) -> Term,
    fp: &mut impl FnMut(&Pattern) -> Pattern,
) -> Term {
    let mut out = t.clone();
    if let Some(ty) = out.ty.take() {
        out.ty = Some(Box::new(rewrite_deep(&ty, ft, fp)));
    }
    for b in &mut out.binds {
        if let Some(ty) = b.ty.take() {
            b.ty = Some(Box::new(rewrite_deep(&ty, ft, fp)));
        }
    }
    for a in &mut out.args {
        *a = rewrite_deep(a, ft, fp);
    }
    for c in &mut out.cases {
        if let Some(p) = c.pattern.as_ref() {
            c.pattern = Some(fp(p));
        }
        if let Some(body) = c.body.take() {
            c.body = Some(Box::new(rewrite_deep(&body, ft, fp)));
        }
    }
    ft(out)
}

fn pattern_vars_vec(p: &Pattern, out: &mut Vec<String>) {
    if p.kind == PatternKind::Var {
        out.push(p.name.clone());
    }
    for a in &p.args {
        pattern_vars_vec(a, out);
    }
}

fn mentions_var(t: &Term, name: &str) -> bool {
    let mut found = false;
    fn go(t: &Term, name: &str, found: &mut bool) {
        if *found {
            return;
        }
        if t.kind == TermKind::Var && t.name == name {
            *found = true;
            return;
        }
        for b in &t.binds {
            if let Some(ty) = b.ty.as_deref() {
                go(ty, name, found);
            }
        }
        for a in &t.args {
            go(a, name, found);
        }
        for c in &t.cases {
            if let Some(body) = c.body.as_deref() {
                go(body, name, found);
            }
        }
    }
    go(t, name, &mut found);
    found
}

fn word_in_text(text: &str, ident: &str) -> bool {
    if ident.is_empty() {
        return false;
    }
    let is_word_before = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | '\'' | '·');
    let is_word_after = |c: char| c.is_alphanumeric() || matches!(c, '_' | '\'' | '·');
    let mut start = 0usize;
    while let Some(rel) = text[start..].find(ident) {
        let pos = start + rel;
        let end = pos + ident.len();
        let before_ok = text[..pos].chars().next_back().is_none_or(|c| !is_word_before(c));
        let after_ok = text[end..].chars().next().is_none_or(|c| !is_word_after(c));
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// Renames `decl` to `"main"` in `md` (and any existing `"main"` to a fresh name)
/// so the native backend compiles `decl` as the entry point.
fn as_entry(md: &ModuleData, decl: &str) -> ModuleData {
    if decl == "main" {
        return md.clone();
    }
    let mut names: DetHashMap<String, String> = det_map();
    names.insert(decl.to_string(), "main".to_string());
    if md.decls.iter().any(|d| d.name == "main") {
        names.insert("main".to_string(), fresh_name(md, "main"));
    }
    let mut out = md.clone();
    for d in &mut out.decls {
        if let Some(n) = names.get(&d.name) {
            d.name = n.clone();
        }
        if let Some(body) = d.body.as_deref() {
            d.body = Some(Box::new(rename_refs(body, &names)));
        }
    }
    out
}

fn rename_refs(t: &Term, names: &DetHashMap<String, String>) -> Term {
    let mut c = t.clone();
    if c.kind == TermKind::Var
        && let Some(n) = names.get(&c.name)
    {
        c.name = n.clone();
    }
    for a in &mut c.args {
        *a = rename_refs(a, names);
    }
    for k in &mut c.cases {
        if let Some(body) = k.body.as_deref() {
            k.body = Some(Box::new(rename_refs(body, names)));
        }
    }
    c
}

// ---------------------------------------------------------------------------
// Minimal accurate x86-64 instruction decoder (baseline x86-64 + SSE2 + CET)
// used by `cfi-instrument` and `weakmem::litmus_machine`.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum X86InstKind {
    Endbr64,
    DirectCall,
    DirectJmp,
    IndirectTransfer(&'static str),
    AtomicLoadR11FromR10,
    AtomicXchgR10R11,
    Mfence,
    LockRmw,
    Other,
}

/// Decodes x86-64 machine instructions in `code` sequentially, classifying
/// instructions relevant to CFI and weak-memory verification.
fn scan_x86_64(code: &[u8]) -> Vec<X86InstKind> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = code.len();
    while i < n {
        // CET IBT `endbr64`: F3 0F 1E FA
        if i + 4 <= n && code[i..i + 4] == [0xf3, 0x0f, 0x1e, 0xfa] {
            out.push(X86InstKind::Endbr64);
            i += 4;
            continue;
        }
        // Parse legacy prefixes.
        let mut p_lock = false;
        let mut p_66 = false;
        let mut p_f2 = false;
        let mut p_f3 = false;
        while i < n {
            match code[i] {
                0xf0 => {
                    p_lock = true;
                    i += 1;
                }
                0x66 => {
                    p_66 = true;
                    i += 1;
                }
                0xf2 => {
                    p_f2 = true;
                    i += 1;
                }
                0xf3 => {
                    p_f3 = true;
                    i += 1;
                }
                0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {
                    i += 1;
                }
                _ => break,
            }
        }
        if i >= n {
            break;
        }
        // Optional REX prefix (0x40..=0x4f).
        let rex = if (0x40..=0x4f).contains(&code[i]) {
            let r = code[i];
            i += 1;
            Some(r)
        } else {
            None
        };
        let rex_w = rex.is_some_and(|r| (r & 0x08) != 0);
        if i >= n {
            break;
        }
        let op = code[i];
        i += 1;

        let mut kind = X86InstKind::Other;

        if op == 0x0f {
            if i >= n {
                break;
            }
            let op2 = code[i];
            i += 1;
            match op2 {
                // `mfence`: 0F AE F0
                0xae if i < n && code[i] == 0xf0 => {
                    i += 1;
                    kind = X86InstKind::Mfence;
                }
                // `syscall` (0F 05), `ud2` (0F 0B), `cpuid` (0F A2), `rdtsc` (0F 31), `emms` (0F 77)
                0x05 | 0x0b | 0x31 | 0x77 | 0xa2 => {}
                // Jcc rel32: 0F 80..=8F
                0x80..=0x8f => {
                    i = (i + 4).min(n);
                }
                // 3-byte opcodes 0F 38 xx / 0F 3A xx
                0x38 => {
                    if i < n {
                        i += 1;
                        i = skip_modrm(code, i);
                    }
                }
                0x3a => {
                    if i < n {
                        i += 1;
                        i = skip_modrm(code, i);
                        i = (i + 1).min(n); // imm8
                    }
                }
                // `bswap r32/r64`: 0F C8..=CF
                0xc8..=0xcf => {}
                // ModRM + imm8: `shld/shrd` (0F A4/AC), `bt/bts/btr/btc` (0F BA),
                // SSE `cmp*/shuf*/pinsr*/pextr*/pshift` (0F 70/71/72/73/C2/C4/C5/C6)
                0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => {
                    i = skip_modrm(code, i);
                    i = (i + 1).min(n);
                }
                // ModRM only (cmovcc, setcc, imul, movzx, movsx, bsf/bsr, bt*, xadd, cmpxchg, SSE2 ops, nop, prefetch)
                _ => {
                    if p_lock && matches!(op2, 0xb0 | 0xb1 | 0xc0 | 0xc1 | 0xab | 0xb3 | 0xbb) {
                        kind = X86InstKind::LockRmw;
                    }
                    i = skip_modrm(code, i);
                }
            }
        } else {
            let imm_op_size = if p_66 && !rex_w { 2 } else { 4 };
            match op {
                // `mov r11, qword ptr [r10]`: 4D 8B 1A
                0x8b if !p_lock && !p_66 && !p_f2 && !p_f3 && rex == Some(0x4d) && i < n && code[i] == 0x1a => {
                    i += 1;
                    kind = X86InstKind::AtomicLoadR11FromR10;
                }
                // `xchg qword ptr [r10], r11`: 4D 87 1A
                0x87 if !p_lock && !p_66 && !p_f2 && !p_f3 && rex == Some(0x4d) && i < n && code[i] == 0x1a => {
                    i += 1;
                    kind = X86InstKind::AtomicXchgR10R11;
                }
                // `call rel32`: E8 cd
                0xe8 => {
                    i = (i + 4).min(n);
                    kind = X86InstKind::DirectCall;
                }
                // `jmp rel32`: E9 cd
                0xe9 => {
                    i = (i + 4).min(n);
                    kind = X86InstKind::DirectJmp;
                }
                // `jmp rel8`: EB cb
                0xeb => {
                    i = (i + 1).min(n);
                    kind = X86InstKind::DirectJmp;
                }
                // `jcc rel8` / `loop*`: 70..=7F, E0..=E3
                0x70..=0x7f | 0xe0..=0xe3 => {
                    i = (i + 1).min(n);
                }
                // `push/pop/nop/xchg eax,reg/cdq/cqo/ret/leave/int3/hlt/cmc/clc/stc/cld/std`: 1-byte
                0x50..=0x5f | 0x90..=0x99 | 0x9c..=0x9f | 0xc3 | 0xc9 | 0xcb | 0xcc | 0xf4 | 0xf5 | 0xf8..=0xfd => {}
                // `ret imm16` (C2, CA)
                0xc2 | 0xca => {
                    i = (i + 2).min(n);
                }
                // `int imm8` (CD), `push imm8` (6A), AL imm8 ALU/test (04,0C,14,1C,24,2C,34,3C,A8), `mov r8, imm8` (B0..B7)
                0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c | 0x6a | 0xa8 | 0xb0..=0xb7 | 0xcd => {
                    i = (i + 1).min(n);
                }
                // `push imm32` (68), RAX imm32 ALU/test (05,0D,15,1D,25,2D,35,3D,A9)
                0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0x68 | 0xa9 => {
                    i = (i + imm_op_size).min(n);
                }
                // `mov r64, imm64` or `mov r32, imm32`: B8..BF
                0xb8..=0xbf => {
                    let sz = if rex_w { 8 } else { imm_op_size };
                    i = (i + sz).min(n);
                }
                // `enter imm16, imm8` (C8)
                0xc8 => {
                    i = (i + 3).min(n);
                }
                // `mov r/m8, imm8` (C6), `group1 r/m8, imm8` (80), `group1 r/m, imm8` (83),
                // `shift r/m, imm8` (C0, C1), `imul r, r/m, imm8` (6B)
                0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => {
                    if p_lock {
                        kind = X86InstKind::LockRmw;
                    }
                    i = skip_modrm(code, i);
                    i = (i + 1).min(n);
                }
                // `mov r/m, imm32` (C7), `group1 r/m, imm32` (81), `imul r, r/m, imm32` (69)
                0x69 | 0x81 | 0xc7 => {
                    if p_lock {
                        kind = X86InstKind::LockRmw;
                    }
                    i = skip_modrm(code, i);
                    i = (i + imm_op_size).min(n);
                }
                // `group3 r/m8` (F6): /0 and /1 (`test`) take imm8
                0xf6 => {
                    let reg = if i < n { (code[i] >> 3) & 7 } else { 0 };
                    i = skip_modrm(code, i);
                    if reg <= 1 {
                        i = (i + 1).min(n);
                    }
                }
                // `group3 r/m32/64` (F7): /0 and /1 (`test`) take imm32
                0xf7 => {
                    let reg = if i < n { (code[i] >> 3) & 7 } else { 0 };
                    i = skip_modrm(code, i);
                    if reg <= 1 {
                        i = (i + imm_op_size).min(n);
                    }
                }
                // `group5` (FF): /2 is indirect call, /4 is indirect jmp
                0xff => {
                    let reg = if i < n { (code[i] >> 3) & 7 } else { 0 };
                    if reg == 2 {
                        kind = X86InstKind::IndirectTransfer("call");
                    } else if reg == 4 {
                        kind = X86InstKind::IndirectTransfer("jmp");
                    } else if p_lock {
                        kind = X86InstKind::LockRmw;
                    }
                    i = skip_modrm(code, i);
                }
                // String ops (A4..A7, AA..AF)
                0xa4..=0xa7 | 0xaa..=0xaf => {}
                // Standard ModRM instructions (ALU, mov, lea, test, xchg, shifts by 1/CL, etc.)
                _ => {
                    if p_lock {
                        kind = X86InstKind::LockRmw;
                    }
                    i = skip_modrm(code, i);
                }
            }
        }
        out.push(kind);
    }
    out
}

fn skip_modrm(code: &[u8], mut i: usize) -> usize {
    let n = code.len();
    if i >= n {
        return n;
    }
    let modrm = code[i];
    i += 1;
    let m = modrm >> 6;
    let rm = modrm & 7;
    if m == 3 {
        return i;
    }
    let mut disp = 0usize;
    if rm == 4 {
        // SIB byte
        if i >= n {
            return n;
        }
        let sib = code[i];
        i += 1;
        let base = sib & 7;
        if m == 0 && base == 5 {
            disp = 4;
        }
    } else if m == 0 && rm == 5 {
        // RIP-relative disp32
        disp = 4;
    }
    match m {
        1 => disp = 1,
        2 => disp = 4,
        _ => {}
    }
    (i + disp).min(n)
}

// ===========================================================================
// 1. `boot` domain table (boot + feature + weakmem; 12 passes + `unikernel`)
// ===========================================================================

mod boot_dom {
    use super::*;

    const BOOT_CODE: &str = "domain-boot";
    const FEATURE_CODE: &str = "domain-feature";
    const WEAKMEM_CODE: &str = "domain-weakmem";

    // --- Boot ---

    #[derive(Clone)]
    struct BootFunction {
        callees: Vec<String>,
        effects: Vec<String>,
        size: i64,
    }

    #[derive(Clone)]
    struct Rung {
        name: String,
        from: String,
        to: String,
        cost: i64,
        verified: bool,
    }

    struct BootProgram {
        decl: String,
        span: Span,
        entry: String,
        functions: BTreeMap<String, BootFunction>,
        providers: BTreeMap<String, String>,
        drivers: BTreeMap<String, i64>,
        stubs: BTreeMap<String, String>,
        rungs: Vec<Rung>,
        seed: [String; 2],
        artifacts: BTreeMap<String, [String; 2]>,
    }

    fn ctor_nullary(v: &Value) -> Option<String> {
        if v.kind == ValueKind::Ctor && v.fields.is_empty() {
            Some(base_name(&v.name).to_string())
        } else {
            None
        }
    }

    fn syscall_for(label: &str) -> Option<&'static str> {
        let key = base_name(label);
        match key {
            "io" | "Io.write" | "Io.writeInt" => Some("write"),
            "Io.read" | "Io.readAll" => Some("read"),
            "par" => Some("clone"),
            "alloc" => Some("mmap"),
            _ => None,
        }
    }

    fn extract_boot(v: &DomainView) -> Result<Vec<BootProgram>, DomainError> {
        let Some(entry_decl) = entry_of(&v.data) else {
            return Ok(Vec::new());
        };
        let entry = entry_decl.name.clone();
        let mut out = Vec::new();
        for t in &v.traces {
            let mut g = BootProgram {
                decl: t.decl.clone(),
                span: t.span,
                entry: entry.clone(),
                functions: BTreeMap::new(),
                providers: BTreeMap::new(),
                drivers: BTreeMap::new(),
                stubs: BTreeMap::new(),
                rungs: Vec::new(),
                seed: [String::new(), String::new()],
                artifacts: BTreeMap::new(),
            };
            let mut active = false;
            for ev in &t.events {
                if base_name(&ev.effect) != "Boot" {
                    continue;
                }
                let vs = &ev.values;
                let bad = |shape: &str| {
                    DomainError::Diagnostic(diagnostic(
                        BOOT_CODE,
                        ev.span,
                        format!("{}: {} takes {shape}", t.decl, ev.op),
                    ))
                };
                match ev.op.as_str() {
                    "provider" => {
                        if vs.len() != 2 || vs[0].kind != ValueKind::Str {
                            return Err(bad("an effect label and a driver"));
                        }
                        let Some(drv) = ctor_nullary(&vs[1]) else {
                            return Err(bad("an effect label and a driver"));
                        };
                        g.providers.insert(vs[0].str_val.clone(), drv);
                    }
                    "driver" => {
                        if vs.len() != 2 || !matches!(vs[1].kind, ValueKind::Int | ValueKind::Nat) {
                            return Err(bad("a driver and its size"));
                        }
                        let Some(drv) = ctor_nullary(&vs[0]) else {
                            return Err(bad("a driver and its size"));
                        };
                        g.drivers.insert(drv, vs[1].int);
                    }
                    "rung" => {
                        if vs.len() != 5 || !matches!(vs[3].kind, ValueKind::Int | ValueKind::Nat) {
                            return Err(bad("a name, two artifacts, a cost and Verified or Unverified"));
                        }
                        let (Some(n0), Some(n1), Some(n2), Some(n3)) = (
                            ctor_nullary(&vs[0]),
                            ctor_nullary(&vs[1]),
                            ctor_nullary(&vs[2]),
                            ctor_nullary(&vs[4]),
                        ) else {
                            return Err(bad("a name, two artifacts, a cost and Verified or Unverified"));
                        };
                        g.rungs.push(Rung {
                            name: n0,
                            from: n1,
                            to: n2,
                            cost: vs[3].int,
                            verified: n3 == "Verified",
                        });
                    }
                    "seed" => {
                        if vs.len() != 2 || vs[1].kind != ValueKind::Str {
                            return Err(bad("an artifact and its hash"));
                        }
                        let Some(a) = ctor_nullary(&vs[0]) else {
                            return Err(bad("an artifact and its hash"));
                        };
                        g.seed = [a, vs[1].str_val.clone()];
                    }
                    "artifact" => {
                        if vs.len() != 3 || vs[2].kind != ValueKind::Str {
                            return Err(bad("an artifact, its rung and its hash"));
                        }
                        let (Some(a), Some(r)) = (ctor_nullary(&vs[0]), ctor_nullary(&vs[1])) else {
                            return Err(bad("an artifact, its rung and its hash"));
                        };
                        g.artifacts.insert(a, [r, vs[2].str_val.clone()]);
                    }
                    _ => continue,
                }
                active = true;
            }
            if !active {
                continue;
            }
            for d in &v.data.decls {
                if d.kind != "fn" {
                    continue;
                }
                let Some(body) = d.body.as_deref() else {
                    continue;
                };
                let mut f = BootFunction {
                    callees: Vec::new(),
                    effects: Vec::new(),
                    size: 0,
                };
                let mut seen: DetHashSet<String> = det_set();
                walk_term_no_types(body, &mut |x| {
                    f.size += 1;
                    if x.kind == TermKind::Var
                        && x.name != d.name
                        && !seen.contains(&x.name)
                        && let Some(c) = v.decl(&x.name)
                        && c.kind == "fn"
                        && c.body.is_some()
                    {
                        seen.insert(x.name.clone());
                        f.callees.push(x.name.clone());
                    }
                });
                for l in &d.effect.labels {
                    if let Some(sc) = syscall_for(l) {
                        let lbl = base_name(l).to_string();
                        f.effects.push(lbl.clone());
                        g.stubs.insert(format!("{}/{lbl}", d.name), sc.to_string());
                    }
                }
                f.callees.sort();
                g.functions.insert(d.name.clone(), f);
            }
            out.push(g);
        }
        Ok(out)
    }

    impl BootProgram {
        fn reachable(&self) -> Result<BTreeSet<String>, DomainError> {
            if !self.functions.contains_key(&self.entry) {
                return Err(diagnostic(
                    BOOT_CODE,
                    self.span,
                    format!("{}: entry {:?} is not a function", self.decl, self.entry),
                )
                .into());
            }
            let mut seen = BTreeSet::new();
            seen.insert(self.entry.clone());
            let mut work = vec![self.entry.clone()];
            while let Some(f) = work.pop() {
                let callees = self.functions[&f].callees.clone();
                for c in callees {
                    if !self.functions.contains_key(&c) {
                        return Err(diagnostic(
                            BOOT_CODE,
                            self.span,
                            format!("{}: {f} calls undefined {c}", self.decl),
                        )
                        .into());
                    }
                    if seen.insert(c.clone()) {
                        work.push(c);
                    }
                }
            }
            Ok(seen)
        }

        fn seal(&self) -> Result<Vec<String>, DomainError> {
            let reach = self.reachable()?;
            let mut need = BTreeSet::new();
            for f in &reach {
                for e in &self.functions[f].effects {
                    let Some(d) = self.providers.get(e) else {
                        return Err(diagnostic(
                            BOOT_CODE,
                            self.span,
                            format!(
                                "{}: the effect {e} of {f} has no provider in the sealed image",
                                self.decl
                            ),
                        )
                        .into());
                    };
                    if !self.drivers.contains_key(d) {
                        return Err(diagnostic(
                            BOOT_CODE,
                            self.span,
                            format!(
                                "{}: driver {d} providing {e} is not linked",
                                self.decl
                            ),
                        )
                        .into());
                    }
                    need.insert(d.clone());
                }
            }
            Ok(need.into_iter().collect())
        }

        fn erase_syscalls(&self) -> Result<(Vec<String>, Vec<String>), DomainError> {
            let reach = self.reachable()?;
            let mut erased = Vec::new();
            let mut kept = Vec::new();
            for (f, sc) in &self.stubs {
                let fn_name = f.split_once('/').map_or(f.as_str(), |(a, _)| a);
                if reach.contains(fn_name) {
                    kept.push(sc.clone());
                } else {
                    erased.push(sc.clone());
                }
            }
            erased.sort();
            kept.sort();
            Ok((erased, kept))
        }

        fn link(&self) -> Result<Vec<(String, i64, i64)>, DomainError> {
            let reach = self.reachable()?;
            let drivers = self.seal()?;
            let mut fs: Vec<String> = reach.into_iter().collect();
            fs.sort_by(|a, b| {
                let ae = a == &self.entry;
                let be = b == &self.entry;
                be.cmp(&ae).then_with(|| a.cmp(b))
            });
            let mut addr: i64 = 0x10_0000;
            let mut out = Vec::new();
            let mut place = |name: String, size: i64| {
                out.push((name, addr, size));
                addr += (size + 15) & !15;
            };
            for f in &fs {
                place(f.clone(), self.functions[f].size);
            }
            for d in &drivers {
                place(format!("driver:{d}"), self.drivers[d]);
            }
            Ok(out)
        }

        fn image(&self, v: &DomainView) -> Result<(Vec<u8>, String), DomainError> {
            let reach = self.reachable()?;
            let drivers = self.seal()?;
            let secs = self.link()?;
            let (erased, kept) = self.erase_syscalls()?;

            // Prune CORE to the sealed unikernel world: reachable entry + callees,
            // plus std:: and non-function declarations needed for codegen.
            let mut pruned = (*v.data).clone();
            pruned.decls.retain(|d| {
                d.kind != "fn"
                    || d.name.contains("::")
                    || reach.contains(&d.name)
            });

            // Compile the sealed unikernel through hi_mir + hi_encode + hi_codegen
            // for freestanding x86_64-unknown-none-elf (1 MiB base, COM1 UART, bare-metal CRT).
            let mut opts = native::options(1)
                .map_err(|e| DomainError::Message(format!("boot: {e}")))?;
            opts.freestanding = true;
            opts.c_runtime = false;
            let encoded = hi_kernel::encode_module_data(&pruned);
            let store = std::sync::Arc::new(hi_query::Store::in_memory());
            let engine = hi_query::Engine::new(store);
            let (obj, rep) = hi_encode::emit(pruned, Hash::bytes(&encoded), opts.clone(), &engine)
                .map_err(|e| DomainError::Message(format!("boot: freestanding emit: {e}")))?;
            v.note_refused(rep.changes_refused);

            let sec_meta: Vec<JsonValue> = secs
                .iter()
                .map(|(name, addr, size)| json!({ "name": name, "addr": addr, "size": size }))
                .collect();
            let manifest = serde_json::to_vec(&json!({
                "target": "x86_64-unknown-none-elf",
                "entry": self.entry,
                "drivers": drivers,
                "sections": sec_meta,
                "syscalls_erased": erased,
                "syscalls_residual": kept,
            }))
            .map_err(|e| DomainError::Message(e.to_string()))?;

            let driver_bytes: u64 = secs.iter().map(|(_, _, sz)| (*sz).max(0) as u64).sum();
            let arena = hi_codegen::DEFAULT_ARENA_BYTES.max(driver_bytes.next_power_of_two());
            let unit = hi_codegen::Unit {
                triple: "x86_64-unknown-none-elf",
                object: &obj,
                manifest: &manifest,
                cpu: opts.cpu,
                debug: None,
                cfi: &[],
                arena,
            };
            let elf = hi_codegen::emit_executable(&unit, &[])
                .map_err(|e| DomainError::Message(format!("boot: freestanding link: {e}")))?;
            parse_image(&elf)?;
            let digest = Hash::bytes(&elf).to_string();
            Ok((elf, digest))
        }

        fn ladder(&self, target: &str) -> Result<(Vec<String>, i64), DomainError> {
            let mut dist: BTreeMap<String, i64> = BTreeMap::new();
            let mut via: BTreeMap<String, Rung> = BTreeMap::new();
            let mut done: BTreeSet<String> = BTreeSet::new();
            dist.insert(self.seed[0].clone(), 0);
            loop {
                let mut cur = String::new();
                let mut best: i64 = -1;
                for (n, &d) in &dist {
                    if !done.contains(n) && (best < 0 || d < best || (d == best && n < &cur)) {
                        cur = n.clone();
                        best = d;
                    }
                }
                if cur.is_empty() {
                    break;
                }
                done.insert(cur.clone());
                for r in &self.rungs {
                    if r.from != cur || !r.verified {
                        continue;
                    }
                    let next_cost = best + r.cost;
                    if dist.get(&r.to).is_none_or(|&d| next_cost < d) {
                        dist.insert(r.to.clone(), next_cost);
                        via.insert(r.to.clone(), r.clone());
                    }
                }
            }
            let Some(&total) = dist.get(target) else {
                return Err(diagnostic(
                    BOOT_CODE,
                    self.span,
                    format!(
                        "{}: no verified bootstrap path from {} to {target}",
                        self.decl, self.seed[0]
                    ),
                )
                .into());
            };
            let mut path = Vec::new();
            let mut n = target.to_string();
            while n != self.seed[0] {
                let r = &via[&n];
                path.push(r.name.clone());
                n = r.from.clone();
            }
            path.reverse();
            Ok((path, total))
        }

        fn provenance(&self) -> Result<BTreeMap<String, String>, DomainError> {
            let mut rungs: BTreeMap<&str, &Rung> = BTreeMap::new();
            for r in &self.rungs {
                rungs.insert(&r.name, r);
            }
            let mut memo: BTreeMap<String, String> = BTreeMap::new();
            memo.insert(self.seed[0].clone(), self.seed[1].clone());

            fn expected(
                g: &BootProgram,
                rungs: &BTreeMap<&str, &Rung>,
                memo: &mut BTreeMap<String, String>,
                name: &str,
                depth: usize,
            ) -> Result<String, DomainError> {
                if let Some(h) = memo.get(name) {
                    return Ok(h.clone());
                }
                if depth > g.artifacts.len() + 1 {
                    return Err(diagnostic(
                        BOOT_CODE,
                        g.span,
                        format!("{}: provenance of {name} is cyclic", g.decl),
                    )
                    .into());
                }
                let Some(a) = g.artifacts.get(name) else {
                    return Err(diagnostic(
                        BOOT_CODE,
                        g.span,
                        format!("{}: {name} has no recorded build", g.decl),
                    )
                    .into());
                };
                let Some(&r) = rungs.get(a[0].as_str()) else {
                    return Err(diagnostic(
                        BOOT_CODE,
                        g.span,
                        format!(
                            "{}: {name} was built by unverified or unknown rung {}",
                            g.decl, a[0]
                        ),
                    )
                    .into());
                };
                if r.to != name || !r.verified {
                    return Err(diagnostic(
                        BOOT_CODE,
                        g.span,
                        format!(
                            "{}: {name} was built by unverified or unknown rung {}",
                            g.decl, a[0]
                        ),
                    )
                    .into());
                }
                let inp = expected(g, rungs, memo, &r.from, depth + 1)?;
                let payload = format!("{inp}\0{}", r.name);
                let h = Hash::bytes(payload.as_bytes()).to_string();
                memo.insert(name.to_string(), h.clone());
                Ok(h)
            }

            let mut out = BTreeMap::new();
            for (name, a) in &self.artifacts {
                let h = expected(self, &rungs, &mut memo, name, 0)?;
                if h != a[1] {
                    return Err(diagnostic(
                        BOOT_CODE,
                        self.span,
                        format!("{}: {name} recorded hash {}, chain gives {h}", self.decl, a[1]),
                    )
                    .into());
                }
                out.insert(name.clone(), h);
            }
            Ok(out)
        }
    }

    fn parse_image(img: &[u8]) -> Result<usize, DomainError> {
        if img.len() < 64 || &img[0..4] != b"\x7fELF" {
            return Err(DomainError::Message("boot: bad ELF magic".to_string()));
        }
        if img[4] != 2 || img[5] != 1 {
            return Err(DomainError::Message(
                "boot: expected little-endian ELF64".to_string(),
            ));
        }
        let e_type = u16::from_le_bytes(img[16..18].try_into().unwrap());
        let e_machine = u16::from_le_bytes(img[18..20].try_into().unwrap());
        let e_entry = u64::from_le_bytes(img[24..32].try_into().unwrap());
        let e_shoff = u64::from_le_bytes(img[40..48].try_into().unwrap()) as usize;
        let e_shentsize = u16::from_le_bytes(img[58..60].try_into().unwrap()) as usize;
        let e_shnum = u16::from_le_bytes(img[60..62].try_into().unwrap()) as usize;
        let e_shstrndx = u16::from_le_bytes(img[62..64].try_into().unwrap()) as usize;

        if e_type != 2 || e_machine != hi_codegen::EM_X86_64 || e_entry == 0 {
            return Err(DomainError::Message(
                "boot: expected freestanding x86-64 ET_EXEC ELF64 image".to_string(),
            ));
        }
        if e_shoff == 0 || e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
            return Err(DomainError::Message(
                "boot: missing ELF64 section header table".to_string(),
            ));
        }
        let sh_end = e_shoff + e_shnum * e_shentsize;
        if sh_end > img.len() {
            return Err(DomainError::Message(
                "boot: truncated ELF64 section headers".to_string(),
            ));
        }
        let shstr_hdr = &img[e_shoff + e_shstrndx * e_shentsize..];
        let str_off = u64::from_le_bytes(shstr_hdr[24..32].try_into().unwrap()) as usize;
        let str_sz = u64::from_le_bytes(shstr_hdr[32..40].try_into().unwrap()) as usize;
        if str_off + str_sz > img.len() {
            return Err(DomainError::Message("boot: truncated .shstrtab".to_string()));
        }
        let shstr = &img[str_off..str_off + str_sz];

        let mut has_text = false;
        let mut has_manifest = false;
        for i in 0..e_shnum {
            let hdr = &img[e_shoff + i * e_shentsize..];
            let sh_name = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
            let sh_offset = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
            let sh_size = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
            if sh_name >= shstr.len() {
                continue;
            }
            let end = shstr[sh_name..]
                .iter()
                .position(|&b| b == 0)
                .map_or(shstr.len(), |p| sh_name + p);
            let name = std::str::from_utf8(&shstr[sh_name..end]).unwrap_or("");
            if name == ".text" && sh_size > 0 && sh_offset + sh_size <= img.len() {
                has_text = true;
            } else if name == ".note.hilang.manifest"
                && sh_size >= 12
                && sh_offset + sh_size <= img.len()
            {
                let note = &img[sh_offset..sh_offset + sh_size];
                let namesz = u32::from_le_bytes(note[0..4].try_into().unwrap()) as usize;
                let descsz = u32::from_le_bytes(note[4..8].try_into().unwrap()) as usize;
                let desc_off = 12 + ((namesz + 3) & !3);
                if desc_off + descsz <= note.len()
                    && serde_json::from_slice::<JsonValue>(&note[desc_off..desc_off + descsz])
                        .is_ok()
                {
                    has_manifest = true;
                }
            }
        }
        if !has_text {
            return Err(DomainError::Message(
                "boot: unikernel ELF64 has no .text machine code".to_string(),
            ));
        }
        if !has_manifest {
            return Err(DomainError::Message(
                "boot: unikernel ELF64 has no valid .note.hilang.manifest".to_string(),
            ));
        }
        Ok(e_shnum)
    }

    fn run_boot(
        v: &DomainView,
        is_report: bool,
        f: impl Fn(&BootProgram) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_boot(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = f(g)?;
            recs.push(json!({ "decl": g.decl, "result": r }));
        }
        let val = JsonValue::Array(recs);
        Ok(Some(if is_report {
            outcome_report_results(val)
        } else {
            outcome_check(val)
        }))
    }

    pub fn unikernel_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_boot(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut recs = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            let secs = g.link()?;
            let total_bytes: i64 = secs.iter().map(|(_, _, sz)| *sz).sum();
            let arr: Vec<JsonValue> = secs
                .iter()
                .map(|(name, addr, size)| json!({ "Name": name, "Addr": addr, "Size": size }))
                .collect();
            let res = JsonValue::Array(arr);
            recs.push(json!({ "decl": g.decl, "result": res }));
            let attr = format!(
                "unikernel_entry(base=1048576,sections={},bytes={total_bytes})",
                secs.len()
            );
            crate::splice::attach_attr_if_safe(&mut out, &g.entry, &attr);
            let wname = format!(
                "__hi_unikernel_layout_{}",
                crate::splice::sanitize_ident(&g.decl)
            );
            crate::splice::splice_int_witness(&mut out, wname, total_bytes, vec![attr], g.span);
        }
        let val = JsonValue::Array(recs);
        fields.insert("results".to_string(), val.clone());
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&val),
            out,
            fields,
        )))
    }

    pub fn sealed_world_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_boot(v, false, |g| {
            let d = g.seal()?;
            Ok(json!({ "drivers": d }))
        })
    }

    pub fn system_call_erase(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_boot(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut recs = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            let reach = g.reachable()?;
            let (erased, kept) = g.erase_syscalls()?;
            let erased_count = erased.len();
            let kept_count = kept.len();
            let r = json!({ "erased": erased, "residual": kept });
            recs.push(json!({ "decl": g.decl, "result": r }));
            let attr = format!(
                "syscalls_erased(erased={erased_count},residual={kept_count})"
            );
            crate::splice::attach_attr_if_safe(&mut out, &g.entry, &attr);
            for f in g.stubs.keys() {
                let fn_name = f.split_once('/').map_or(f.as_str(), |(a, _)| a);
                if !reach.contains(fn_name) {
                    crate::splice::attach_attr_if_safe(&mut out, fn_name, "syscall_erased");
                }
            }
            let wname = format!(
                "__hi_syscall_erasure_{}",
                crate::splice::sanitize_ident(&g.decl)
            );
            crate::splice::splice_int_witness(
                &mut out,
                wname,
                erased_count as i64,
                vec![attr],
                g.span,
            );
        }
        let val = JsonValue::Array(recs);
        fields.insert("results".to_string(), val.clone());
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&val),
            out,
            fields,
        )))
    }

    pub fn image_emit(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_boot(v, false, |g| {
            let (img, digest) = g.image(v)?;
            Ok(json!({ "bytes": img.len(), "digest": digest }))
        })
    }

    pub fn bootstrap_ladder(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_boot(v, true, |g| {
            let Some(last) = g.rungs.last() else {
                return Err(DomainError::Message(format!(
                    "boot: {}: no bootstrap rungs",
                    g.decl
                )));
            };
            let (path, cost) = g.ladder(&last.to)?;
            Ok(json!({ "path": path, "cost": cost }))
        })
    }

    pub fn boot_provenance(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_boot(v, false, |g| {
            let prov = g.provenance()?;
            Ok(json!(prov))
        })
    }

    pub fn emit_unikernel(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = extract_boot(v)?;
        require_single("unikernel", "image description", gs.len())?;
        let (img, _) = gs[0].image(v)?;
        Ok(img)
    }

    // --- Feature (Software Product Lines) ---

    struct FeatureDecl {
        name: String,
        parent: String,
        kind: String,
    }

    #[derive(Clone)]
    enum Cond {
        Always,
        Has(String),
        Not(Box<Cond>),
        All(Box<Cond>, Box<Cond>),
        Any(Box<Cond>, Box<Cond>),
    }

    struct FeatureCall {
        from: String,
        to: String,
        span: Span,
    }

    struct FeatureProgram {
        decl: String,
        features: Vec<FeatureDecl>,
        requires: Vec<(String, String)>,
        excludes: Vec<(String, String)>,
        presence: BTreeMap<String, Cond>,
        calls: Vec<FeatureCall>,
        selected: Vec<String>,
        sel_span: Span,
    }

    fn parse_cond(v: &Value) -> Option<Cond> {
        if v.kind != ValueKind::Ctor {
            return None;
        }
        let name = base_name(&v.name);
        match (name, v.fields.len()) {
            ("Always", 0) => Some(Cond::Always),
            ("Has", 1) => Some(Cond::Has(ctor_nullary(&v.fields[0])?)),
            ("Not", 1) => Some(Cond::Not(Box::new(parse_cond(&v.fields[0])?))),
            ("All", 2) => Some(Cond::All(
                Box::new(parse_cond(&v.fields[0])?),
                Box::new(parse_cond(&v.fields[1])?),
            )),
            ("Any", 2) => Some(Cond::Any(
                Box::new(parse_cond(&v.fields[0])?),
                Box::new(parse_cond(&v.fields[1])?),
            )),
            _ => None,
        }
    }

    fn extract_feature(v: &DomainView) -> Result<Vec<FeatureProgram>, DomainError> {
        let mut out = Vec::new();
        for t in &v.traces {
            let mut g = FeatureProgram {
                decl: t.decl.clone(),
                features: Vec::new(),
                requires: Vec::new(),
                excludes: Vec::new(),
                presence: BTreeMap::new(),
                calls: Vec::new(),
                selected: Vec::new(),
                sel_span: Span::ZERO,
            };
            let mut active = false;
            for ev in &t.events {
                if base_name(&ev.effect) != "Feature" {
                    continue;
                }
                let vs = &ev.values;
                let names = |n: usize| -> Result<Vec<String>, DomainError> {
                    if vs.len() != n {
                        return Err(diagnostic(
                            FEATURE_CODE,
                            ev.span,
                            format!("{}: {} takes {n} feature constructors", t.decl, ev.op),
                        )
                        .into());
                    }
                    let mut res = Vec::with_capacity(n);
                    for x in vs {
                        let Some(nm) = ctor_nullary(x) else {
                            return Err(diagnostic(
                                FEATURE_CODE,
                                x.span_or(ev.span),
                                format!("{}: {} takes constant constructors", t.decl, ev.op),
                            )
                            .into());
                        };
                        res.push(nm);
                    }
                    Ok(res)
                };
                match ev.op.as_str() {
                    "root" => {
                        let n = names(1)?;
                        g.features.push(FeatureDecl {
                            name: n[0].clone(),
                            parent: String::new(),
                            kind: String::new(),
                        });
                    }
                    "feat" => {
                        let n = names(3)?;
                        g.features.push(FeatureDecl {
                            name: n[0].clone(),
                            parent: n[1].clone(),
                            kind: n[2].to_lowercase(),
                        });
                    }
                    "needs" => {
                        let n = names(2)?;
                        g.requires.push((n[0].clone(), n[1].clone()));
                    }
                    "excludes" => {
                        let n = names(2)?;
                        g.excludes.push((n[0].clone(), n[1].clone()));
                    }
                    "code" => {
                        if vs.len() != 2 || vs[0].kind != ValueKind::Global {
                            return Err(diagnostic(
                                FEATURE_CODE,
                                ev.span,
                                format!("{}: code takes a function and its presence condition", t.decl),
                            )
                            .into());
                        }
                        let Some(c) = parse_cond(&vs[1]) else {
                            return Err(diagnostic(
                                FEATURE_CODE,
                                vs[1].span_or(ev.span),
                                format!("{}: a presence condition is Always, Has f, Not, All or Any", t.decl),
                            )
                            .into());
                        };
                        g.presence.insert(vs[0].name.clone(), c);
                    }
                    "select" => {
                        if vs.len() != 1 {
                            return Err(diagnostic(
                                FEATURE_CODE,
                                ev.span,
                                format!("{}: select takes a list of features", t.decl),
                            )
                            .into());
                        }
                        let mut cur = &vs[0];
                        loop {
                            if cur.kind != ValueKind::Ctor {
                                return Err(diagnostic(
                                    FEATURE_CODE,
                                    vs[0].span_or(ev.span),
                                    format!("{}: select takes a constant list of features", t.decl),
                                )
                                .into());
                            }
                            let nm = base_name(&cur.name);
                            if nm == "Nil" && cur.fields.is_empty() {
                                break;
                            }
                            if nm != "Cons" || cur.fields.len() != 2 {
                                return Err(diagnostic(
                                    FEATURE_CODE,
                                    vs[0].span_or(ev.span),
                                    format!("{}: select takes a constant list of features", t.decl),
                                )
                                .into());
                            }
                            let Some(f) = ctor_nullary(&cur.fields[0]) else {
                                return Err(diagnostic(
                                    FEATURE_CODE,
                                    vs[0].span_or(ev.span),
                                    format!("{}: select takes a constant list of features", t.decl),
                                )
                                .into());
                            };
                            g.selected.push(f);
                            cur = &cur.fields[1];
                        }
                        g.sel_span = ev.span;
                    }
                    _ => continue,
                }
                active = true;
            }
            if !active {
                continue;
            }
            for fn_name in g.presence.keys() {
                if let Some(d) = v.decl(fn_name)
                    && let Some(body) = d.body.as_deref()
                {
                    walk_term_no_types(body, &mut |x| {
                        if x.kind == TermKind::Var
                            && x.name != *fn_name
                            && v.decl(&x.name).is_some_and(|cd| cd.kind == "fn")
                        {
                            g.calls.push(FeatureCall {
                                from: fn_name.clone(),
                                to: x.name.clone(),
                                span: x.span,
                            });
                        }
                    });
                }
            }
            g.calls
                .sort_by(|a, b| format!("{} {}", a.from, a.to).cmp(&format!("{} {}", b.from, b.to)));
            out.push(g);
        }
        Ok(out)
    }

    struct Cnf {
        f: SatFormula,
        vars: BTreeMap<String, i32>,
    }

    impl Cnf {
        fn new() -> Self {
            Self {
                f: SatFormula::new(),
                vars: BTreeMap::new(),
            }
        }

        fn var(&mut self, name: &str) -> i32 {
            if let Some(&x) = self.vars.get(name) {
                return x;
            }
            let x = self.f.new_var();
            self.vars.insert(name.to_string(), x);
            x
        }

        fn expr(&mut self, c: &Cond) -> i32 {
            match c {
                Cond::Always => {
                    let t = self.var("$true");
                    self.f.add([t]);
                    t
                }
                Cond::Has(f) => self.var(f),
                Cond::Not(inner) => -self.expr(inner),
                Cond::All(l, r) => {
                    let a = self.expr(l);
                    let b = self.expr(r);
                    let z = self.f.new_var();
                    self.f.add([-z, a]);
                    self.f.add([-z, b]);
                    self.f.add([z, -a, -b]);
                    z
                }
                Cond::Any(l, r) => {
                    let a = self.expr(l);
                    let b = self.expr(r);
                    let z = self.f.new_var();
                    self.f.add([z, -a]);
                    self.f.add([z, -b]);
                    self.f.add([-z, a, b]);
                    z
                }
            }
        }
    }

    impl FeatureProgram {
        fn model(&self) -> Result<Cnf, DomainError> {
            let mut c = Cnf::new();
            let mut groups: BTreeMap<String, BTreeMap<String, Vec<i32>>> = BTreeMap::new();
            for f in &self.features {
                let x = c.var(&f.name);
                if f.parent.is_empty() && f.kind.is_empty() {
                    c.f.add([x]);
                    continue;
                }
                let p = c.var(&f.parent);
                c.f.add([-x, p]);
                match f.kind.as_str() {
                    "mandatory" => c.f.add([-p, x]),
                    "optional" => {}
                    "alternative" | "or" => {
                        groups
                            .entry(f.parent.clone())
                            .or_default()
                            .entry(f.kind.clone())
                            .or_default()
                            .push(x);
                    }
                    other => {
                        return Err(DomainError::Message(format!(
                            "feature: {}: unknown kind {other:?} for {}",
                            self.decl, f.name
                        )));
                    }
                }
            }
            for (parent, kinds) in &groups {
                let pv = c.var(parent);
                for (kind, xs) in kinds {
                    let mut clause = Vec::with_capacity(1 + xs.len());
                    clause.push(-pv);
                    clause.extend_from_slice(xs);
                    c.f.add(clause);
                    if kind == "alternative" {
                        c.f.at_most_one(xs);
                    }
                }
            }
            for (a, b) in &self.requires {
                let va = c.var(a);
                let vb = c.var(b);
                c.f.add([-va, vb]);
            }
            for (a, b) in &self.excludes {
                let va = c.var(a);
                let vb = c.var(b);
                c.f.add([-va, -vb]);
            }
            Ok(c)
        }

        fn presence_of(&self, fn_name: &str) -> Cond {
            self.presence
                .get(fn_name)
                .cloned()
                .unwrap_or(Cond::Always)
        }

        fn type_check(&self) -> Result<usize, DomainError> {
            let c = self.model()?;
            if c.f.solve().is_none() {
                return Err(DomainError::Message(format!(
                    "feature: {}: the feature model has no valid variant",
                    self.decl
                )));
            }
            for call in &self.calls {
                let mut q = self.model()?;
                let a = q.expr(&self.presence_of(&call.from));
                let b = q.expr(&self.presence_of(&call.to));
                q.f.add([a]);
                q.f.add([-b]);
                if let Some(model) = q.f.solve() {
                    let mut on = Vec::new();
                    for f in &self.features {
                        let v = q.vars[&f.name] as usize;
                        if v < model.len() && model[v] {
                            on.push(f.name.clone());
                        }
                    }
                    return Err(diagnostic(
                        FEATURE_CODE,
                        call.span,
                        format!(
                            "{}: variant {{{}}} has {} calling {}, which it does not contain",
                            self.decl,
                            on.join(" "),
                            call.from,
                            call.to
                        ),
                    )
                    .into());
                }
            }
            Ok(self.calls.len())
        }

        fn check_variant(&self) -> Result<(), DomainError> {
            let mut c = self.model()?;
            let on: BTreeSet<&str> = self.selected.iter().map(String::as_str).collect();
            for f in &self.features {
                let v = c.var(&f.name);
                if on.contains(f.name.as_str()) {
                    c.f.add([v]);
                } else {
                    c.f.add([-v]);
                }
            }
            for &f in &on {
                if !c.vars.contains_key(f) {
                    return Err(diagnostic(
                        FEATURE_CODE,
                        self.sel_span,
                        format!("{}: selected unknown feature {f}", self.decl),
                    )
                    .into());
                }
            }
            if c.f.solve().is_none() {
                return Err(diagnostic(
                    FEATURE_CODE,
                    self.sel_span,
                    format!(
                        "{}: selection {} violates the feature model",
                        self.decl,
                        fmt_go_slice(&self.selected)
                    ),
                )
                .into());
            }
            Ok(())
        }

        fn specialize(&self) -> Result<(Vec<String>, Vec<String>), DomainError> {
            self.check_variant()?;
            let on: BTreeSet<&str> = self.selected.iter().map(String::as_str).collect();
            let mut kept = Vec::new();
            let mut removed = Vec::new();
            for fn_name in self.presence.keys() {
                let mut c = Cnf::new();
                let x = c.expr(&self.presence_of(fn_name));
                for f in &self.features {
                    let v = c.var(&f.name);
                    if on.contains(f.name.as_str()) {
                        c.f.add([v]);
                    } else {
                        c.f.add([-v]);
                    }
                }
                c.f.add([x]);
                if c.f.solve().is_some() {
                    kept.push(fn_name.clone());
                } else {
                    removed.push(fn_name.clone());
                }
            }
            Ok((kept, removed))
        }
    }

    fn run_feature(
        v: &DomainView,
        is_report: bool,
        f: impl Fn(&FeatureProgram) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_feature(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = f(g)?;
            recs.push(json!({ "decl": g.decl, "result": r }));
        }
        let val = JsonValue::Array(recs);
        Ok(Some(if is_report {
            outcome_report_results(val)
        } else {
            outcome_check(val)
        }))
    }

    pub fn feature_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_feature(v, false, |g| {
            let n = g.type_check()?;
            Ok(json!({ "calls": n }))
        })
    }

    pub fn feature_variant_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_feature(v, false, |g| {
            g.check_variant()?;
            Ok(json!({ "selected": g.selected }))
        })
    }

    pub fn feature_specialize(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_feature(v, true, |g| {
            let (kept, removed) = g.specialize()?;
            Ok(json!({ "kept": kept, "removed": removed }))
        })
    }

    // --- WeakMem (Litmus tests, TSO refinement, stateless model checking) ---

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Instr {
        op: &'static str, // "st", "ld", "fence"
        loc: String,
        val: i64,
        reg: String,
    }

    struct WeakMemProgram {
        decl: String,
        span: Span,
        model: &'static str,
        threads: Vec<Vec<Instr>>,
        names: Vec<String>,
        fns: Vec<String>,
        forbid: String,
    }

    #[derive(Clone)]
    struct WmState {
        pc: Vec<usize>,
        mem: BTreeMap<String, i64>,
        regs: BTreeMap<String, i64>,
        buf: Vec<Vec<Instr>>,
    }

    impl WmState {
        fn key(&self) -> String {
            let mut s = format!("{:?}", self.pc);
            for (k, v) in &self.mem {
                let _ = write!(s, "{k}={v},");
            }
            s.push('|');
            for (k, v) in &self.regs {
                let _ = write!(s, "{k}={v},");
            }
            s.push('|');
            let _ = write!(s, "{:?}", self.buf);
            s
        }

        fn outcome(&self) -> String {
            let parts: Vec<String> = self.regs.iter().map(|(k, v)| format!("{k}={v}")).collect();
            parts.join(" ")
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct WmStep {
        t: i32,
    }

    fn thread_fn<'a>(v: &'a DomainView, t: &Term) -> Option<&'a Decl> {
        if t.kind == TermKind::Var {
            return v.decl(&t.name);
        }
        let mut found: Option<&'a Decl> = None;
        walk_term_no_types(t, &mut |x| {
            if found.is_none() && x.kind == TermKind::App {
                let (h, _) = term_head(x);
                if let Some(d) = v.decl(h)
                    && d.kind == "fn"
                    && d.body.is_some()
                {
                    found = Some(d);
                }
            }
        });
        found
    }

    fn extract_thread(v: &DomainView, d: &Decl) -> Result<Vec<Instr>, DomainError> {
        let mut out = Vec::new();
        let mut err: Option<DomainError> = None;
        fn visit(
            v: &DomainView,
            d: &Decl,
            t: &Term,
            out: &mut Vec<Instr>,
            err: &mut Option<DomainError>,
        ) {
            if t.is_type() || err.is_some() {
                return;
            }
            for a in &t.args {
                visit(v, d, a, out, err);
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    visit(v, d, body, out, err);
                }
            }
            if t.kind != TermKind::App {
                return;
            }
            let (name, _) = term_head(t);
            if !name.starts_with("atomic_") {
                return;
            }
            let constant = |x: &Term| -> Option<i64> {
                let c = v.eval(x)?;
                matches!(c.kind, ValueKind::Int | ValueKind::Nat).then_some(c.int)
            };
            let loc = if t.args.len() > 2 {
                constant(&t.args[2])
            } else {
                None
            };
            match (loc, name) {
                (Some(l), "atomic_get") => {
                    let reg = format!("r{}", out.len());
                    out.push(Instr {
                        op: "ld",
                        loc: format!("w{l}"),
                        val: 0,
                        reg,
                    });
                }
                (Some(l), "atomic_set") if t.args.len() == 4 => {
                    let Some(val) = constant(&t.args[3]) else {
                        *err = Some(
                            diagnostic(
                                WEAKMEM_CODE,
                                t.span,
                                format!("{}: a litmus store writes a constant", d.name),
                            )
                            .into(),
                        );
                        return;
                    };
                    out.push(Instr {
                        op: "st",
                        loc: format!("w{l}"),
                        val,
                        reg: String::new(),
                    });
                }
                _ => {
                    *err = Some(
                        diagnostic(
                            WEAKMEM_CODE,
                            t.span,
                            format!(
                                "{}: a litmus thread uses atomic_get and atomic_set on constant words",
                                d.name
                            ),
                        )
                        .into(),
                    );
                }
            }
        }
        if let Some(body) = d.body.as_deref() {
            visit(v, d, body, &mut out, &mut err);
        }
        if let Some(e) = err {
            return Err(e);
        }
        Ok(out)
    }

    fn extract_weakmem(v: &DomainView) -> Result<Vec<WeakMemProgram>, DomainError> {
        let mut out = Vec::new();
        for d in v.attributed("litmus") {
            let mut g = WeakMemProgram {
                decl: d.name.clone(),
                span: d.span,
                model: "sc",
                threads: Vec::new(),
                names: Vec::new(),
                fns: Vec::new(),
                forbid: String::new(),
            };
            let mut err: Option<DomainError> = None;
            if let Some(body) = d.body.as_deref() {
                walk_term_no_types(body, &mut |t| {
                    if err.is_some() {
                        return;
                    }
                    let (h, _) = term_head(t);
                    if h != "spawn" || t.args.len() < 2 {
                        return;
                    }
                    let Some(fn_decl) = thread_fn(v, &t.args[1]) else {
                        err = Some(
                            diagnostic(
                                WEAKMEM_CODE,
                                t.span,
                                format!(
                                    "{}: a litmus thread is a function, or a closure calling one",
                                    d.name
                                ),
                            )
                            .into(),
                        );
                        return;
                    };
                    match extract_thread(v, fn_decl) {
                        Ok(code) => {
                            g.names.push(format!("T{}", g.threads.len()));
                            g.threads.push(code);
                            g.fns.push(fn_decl.name.clone());
                        }
                        Err(e) => err = Some(e),
                    }
                });
            }
            if let Some(e) = err {
                return Err(e);
            }
            if g.threads.len() < 2 {
                return Err(diagnostic(
                    WEAKMEM_CODE,
                    d.span,
                    format!("{}: a litmus test spawns at least two threads", d.name),
                )
                .into());
            }
            if let Some(args) = d.attr_args("forbid") {
                let mut vals = Vec::with_capacity(args.len());
                for x in &args {
                    let n = x.parse::<i64>().map_err(|e| {
                        diagnostic(
                            WEAKMEM_CODE,
                            d.span,
                            format!("{}: forbid({x}): {e}", d.name),
                        )
                    })?;
                    vals.push(n);
                }
                g.forbid = g.outcome_of(&vals)?;
            }
            out.push(g);
        }
        Ok(out)
    }

    impl WeakMemProgram {
        fn outcome_of(&self, vals: &[i64]) -> Result<String, DomainError> {
            let mut regs = BTreeMap::new();
            let mut k = 0usize;
            for (t, code) in self.threads.iter().enumerate() {
                for ins in code {
                    if ins.op != "ld" {
                        continue;
                    }
                    if k >= vals.len() {
                        return Err(diagnostic(
                            WEAKMEM_CODE,
                            self.span,
                            format!(
                                "{}: forbid names {} values, the threads load {}",
                                self.decl,
                                vals.len(),
                                k + 1
                            ),
                        )
                        .into());
                    }
                    regs.insert(format!("{}.{}", self.names[t], ins.reg), vals[k]);
                    k += 1;
                }
            }
            if k != vals.len() {
                return Err(diagnostic(
                    WEAKMEM_CODE,
                    self.span,
                    format!(
                        "{}: forbid names {} values, the threads load {k}",
                        self.decl,
                        vals.len()
                    ),
                )
                .into());
            }
            let st = WmState {
                pc: Vec::new(),
                mem: BTreeMap::new(),
                regs,
                buf: Vec::new(),
            };
            Ok(st.outcome())
        }

        fn initial(&self, threads: &[Vec<Instr>]) -> WmState {
            WmState {
                pc: vec![0; threads.len()],
                mem: BTreeMap::new(),
                regs: BTreeMap::new(),
                buf: vec![Vec::new(); threads.len()],
            }
        }

        fn enabled(&self, threads: &[Vec<Instr>], s: &WmState) -> Vec<WmStep> {
            let mut out = Vec::new();
            for (t, code) in threads.iter().enumerate() {
                if s.pc[t] < code.len() {
                    let ins = &code[s.pc[t]];
                    if !(self.model == "tso" && ins.op == "fence" && !s.buf[t].is_empty()) {
                        out.push(WmStep { t: t as i32 });
                    }
                }
                if self.model == "tso" && !s.buf[t].is_empty() {
                    out.push(WmStep { t: -1 - (t as i32) });
                }
            }
            out
        }

        fn apply(&self, threads: &[Vec<Instr>], s: &WmState, st: WmStep) -> WmState {
            let mut c = s.clone();
            if st.t < 0 {
                let t = (-1 - st.t) as usize;
                let w = c.buf[t].remove(0);
                c.mem.insert(w.loc, w.val);
                return c;
            }
            let t = st.t as usize;
            let ins = &threads[t][c.pc[t]];
            c.pc[t] += 1;
            match ins.op {
                "st" => {
                    if self.model == "tso" {
                        c.buf[t].push(ins.clone());
                    } else {
                        c.mem.insert(ins.loc.clone(), ins.val);
                    }
                }
                "ld" => {
                    let mut v = c.mem.get(&ins.loc).copied().unwrap_or(0);
                    if self.model == "tso" {
                        for b in c.buf[t].iter().rev() {
                            if b.loc == ins.loc {
                                v = b.val;
                                break;
                            }
                        }
                    }
                    c.regs.insert(format!("{}.{}", self.names[t], ins.reg), v);
                }
                _ => {}
            }
            c
        }

        fn outcomes(&self, threads: &[Vec<Instr>]) -> (BTreeSet<String>, usize) {
            let mut out = BTreeSet::new();
            let mut seen: DetHashSet<String> = det_set();
            fn rec(
                g: &WeakMemProgram,
                threads: &[Vec<Instr>],
                s: WmState,
                seen: &mut DetHashSet<String>,
                out: &mut BTreeSet<String>,
            ) {
                let k = s.key();
                if !seen.insert(k) {
                    return;
                }
                let en = g.enabled(threads, &s);
                if en.is_empty() {
                    out.insert(s.outcome());
                    return;
                }
                for st in en {
                    let next = g.apply(threads, &s, st);
                    rec(g, threads, next, seen, out);
                }
            }
            rec(self, threads, self.initial(threads), &mut seen, &mut out);
            (out, seen.len())
        }

        fn refines(&self, machine: &[Vec<Instr>]) -> Result<Vec<String>, DomainError> {
            let sc = WeakMemProgram {
                decl: self.decl.clone(),
                span: self.span,
                model: "sc",
                threads: Vec::new(),
                names: self.names.clone(),
                fns: Vec::new(),
                forbid: String::new(),
            };
            let tso = WeakMemProgram {
                decl: self.decl.clone(),
                span: self.span,
                model: "tso",
                threads: Vec::new(),
                names: self.names.clone(),
                fns: Vec::new(),
                forbid: String::new(),
            };
            let (want, _) = sc.outcomes(&self.threads);
            let (got, _) = tso.outcomes(machine);
            for o in &got {
                if !want.contains(o) {
                    return Err(diagnostic(
                        WEAKMEM_CODE,
                        self.span,
                        format!(
                            "{}: the compiled code allows {{{o}}} under x86-TSO, which sequential consistency forbids",
                            self.decl
                        ),
                    )
                    .into());
                }
            }
            Ok(got.into_iter().collect())
        }

        fn check_forbidden(&self, outcomes: &[String]) -> Result<(), DomainError> {
            if !self.forbid.is_empty() && outcomes.iter().any(|o| o == &self.forbid) {
                return Err(diagnostic(
                    WEAKMEM_CODE,
                    self.span,
                    format!(
                        "{}: the forbidden outcome {{{}}} is reachable; the outcomes are {}",
                        self.decl,
                        self.forbid,
                        fmt_go_slice(outcomes)
                    ),
                )
                .into());
            }
            Ok(())
        }

        fn independent(&self, threads: &[Vec<Instr>], s: &WmState, a: WmStep, b: WmStep) -> bool {
            let ta = if a.t < 0 { -1 - a.t } else { a.t };
            let tb = if b.t < 0 { -1 - b.t } else { b.t };
            if ta == tb {
                return false;
            }
            let access = |st: WmStep| -> Option<(&str, bool)> {
                if st.t < 0 {
                    let w = &s.buf[(-1 - st.t) as usize][0];
                    return Some((&w.loc, true));
                }
                let ins = &threads[st.t as usize][s.pc[st.t as usize]];
                match ins.op {
                    "st" => Some((&ins.loc, self.model != "tso")),
                    "ld" => Some((&ins.loc, false)),
                    _ => None,
                }
            };
            let (Some((la, wa)), Some((lb, wb))) = (access(a), access(b)) else {
                return true;
            };
            if la.is_empty() || lb.is_empty() {
                return true;
            }
            la != lb || (!wa && !wb)
        }

        fn model_check(&self) -> Result<(usize, usize, Vec<String>), DomainError> {
            let mut outcomes = BTreeSet::new();
            let mut execs = 0usize;
            fn rec(
                g: &WeakMemProgram,
                s: WmState,
                sleep: Vec<WmStep>,
                execs: &mut usize,
                outcomes: &mut BTreeSet<String>,
            ) {
                let en = g.enabled(&g.threads, &s);
                if en.is_empty() {
                    *execs += 1;
                    outcomes.insert(s.outcome());
                    return;
                }
                let mut done: Vec<WmStep> = Vec::new();
                for st in en {
                    if sleep.contains(&st) {
                        continue;
                    }
                    let mut next_sleep = Vec::new();
                    for &z in sleep.iter().chain(done.iter()) {
                        if g.independent(&g.threads, &s, z, st) {
                            next_sleep.push(z);
                        }
                    }
                    let next_state = g.apply(&g.threads, &s, st);
                    rec(g, next_state, next_sleep, execs, outcomes);
                    done.push(st);
                }
            }
            rec(self, self.initial(&self.threads), Vec::new(), &mut execs, &mut outcomes);
            let (full, states) = self.outcomes(&self.threads);
            if full != outcomes {
                return Err(DomainError::Message(format!(
                    "weakmem: {}: reduced exploration misses outcomes: {:?} vs {:?}",
                    self.decl, outcomes, full
                )));
            }
            Ok((execs, states, outcomes.into_iter().collect()))
        }
    }

    fn desugar_spawn_for_machine(t: &Term) -> Term {
        if t.kind == TermKind::App && !t.args.is_empty() && t.args[0].kind == TermKind::Var {
            match t.args[0].name.as_str() {
                "spawn" if t.args.len() == 3 => {
                    let closure = desugar_spawn_for_machine(&t.args[1]);
                    let arg = desugar_spawn_for_machine(&t.args[2]);
                    if closure.kind == TermKind::Lam
                        && closure.binds.len() == 1
                        && closure.args.len() == 1
                    {
                        return mk_let(&closure.binds[0].name, arg, closure.args[0].clone());
                    }
                    return Term {
                        kind: TermKind::App,
                        args: vec![closure, arg],
                        ty: Some(Box::new(mk_con("Int"))),
                        effect: t.effect.clone(),
                        span: t.span,
                        ..Term::default()
                    };
                }
                "join" if t.args.len() == 2 => {
                    return desugar_spawn_for_machine(&t.args[1]);
                }
                _ => {}
            }
        }
        let mut out = t.clone();
        for b in &mut out.binds {
            if let Some(ty) = b.ty.as_deref_mut()
                && ty.kind == TermKind::Con
                && ty.name == "Task"
            {
                ty.name = "Int".to_string();
            }
        }
        if let Some(ty) = out.ty.as_deref_mut()
            && ty.kind == TermKind::Con
            && ty.name == "Task"
        {
            ty.name = "Int".to_string();
        }
        for a in &mut out.args {
            *a = desugar_spawn_for_machine(a);
        }
        for c in &mut out.cases {
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(desugar_spawn_for_machine(body)));
            }
        }
        out
    }

    fn litmus_machine(v: &DomainView, g: &WeakMemProgram) -> Result<Vec<Vec<Instr>>, DomainError> {
        let md = as_entry(&v.data, &g.decl);
        let obj = match native::emit_with_cpu(v, &md, "x86-64", 0) {
            Ok(obj) => obj,
            Err(_) => {
                let mut direct = md;
                for d in &mut direct.decls {
                    if d.name == "main"
                        && let Some(body) = d.body.as_deref()
                    {
                        d.body = Some(Box::new(desugar_spawn_for_machine(body)));
                    }
                }
                native::emit_with_cpu(v, &direct, "x86-64", 0).map_err(DomainError::Message)?
            }
        };
        let mut by_name: DetHashMap<&str, &hi_mir::FuncMap> = det_map();
        for f in &obj.funcs {
            by_name.insert(&f.name, f);
        }
        let mut out = vec![Vec::new(); g.threads.len()];
        for (t, fn_name) in g.fns.iter().enumerate() {
            let body_name = format!("{fn_name}$body");
            let Some(&fm) = by_name
                .get(body_name.as_str())
                .or_else(|| by_name.get(fn_name.as_str()))
            else {
                return Err(DomainError::Message(format!(
                    "weakmem: {}: no machine code for thread {fn_name}",
                    g.decl
                )));
            };
            let code = &obj.text[fm.offset..fm.offset + fm.size];
            let decoded = scan_x86_64(code);
            let src = &g.threads[t];
            let mut k = 0usize;
            for ins in decoded {
                match ins {
                    X86InstKind::AtomicLoadR11FromR10 => {
                        if k >= src.len() || src[k].op != "ld" {
                            return Err(DomainError::Message(format!(
                                "weakmem: {}: thread {fn_name}'s machine code has a ld where the source does not",
                                g.decl
                            )));
                        }
                        out[t].push(src[k].clone());
                        k += 1;
                    }
                    X86InstKind::AtomicXchgR10R11 => {
                        if k >= src.len() || src[k].op != "st" {
                            return Err(DomainError::Message(format!(
                                "weakmem: {}: thread {fn_name}'s machine code has a st where the source does not",
                                g.decl
                            )));
                        }
                        out[t].push(src[k].clone());
                        out[t].push(Instr {
                            op: "fence",
                            loc: String::new(),
                            val: 0,
                            reg: String::new(),
                        });
                        k += 1;
                    }
                    X86InstKind::Mfence => {
                        out[t].push(Instr {
                            op: "fence",
                            loc: String::new(),
                            val: 0,
                            reg: String::new(),
                        });
                    }
                    X86InstKind::LockRmw => {
                        return Err(DomainError::Message(format!(
                            "weakmem: {}: thread {fn_name} has a read-modify-write",
                            g.decl
                        )));
                    }
                    _ => {}
                }
            }
            if k != src.len() {
                return Err(DomainError::Message(format!(
                    "weakmem: {}: thread {fn_name}'s machine code makes {k} of its {} atomic accesses",
                    g.decl,
                    src.len()
                )));
            }
        }
        Ok(out)
    }

    fn run_litmus(
        v: &DomainView,
        is_report: bool,
        f: impl Fn(&WeakMemProgram, &[Vec<Instr>]) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_weakmem(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(gs.len());
        for g in &gs {
            let machine = litmus_machine(v, g)?;
            let r = f(g, &machine)?;
            recs.push(json!({ "decl": g.decl, "result": r }));
        }
        let val = JsonValue::Array(recs);
        Ok(Some(if is_report {
            outcome_report_results(val)
        } else {
            outcome_check(val)
        }))
    }

    pub fn concurrent_opt_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_litmus(v, true, |g, machine| {
            let mut out = Vec::with_capacity(machine.len());
            for (t, code) in machine.iter().enumerate() {
                let ops: Vec<String> = code
                    .iter()
                    .map(|ins| match ins.op {
                        "st" => format!("st {} {}", ins.loc, ins.val),
                        "ld" => format!("ld {} {}", ins.reg, ins.loc),
                        other => other.to_string(),
                    })
                    .collect();
                out.push(json!({ "thread": g.fns[t], "code": ops }));
            }
            Ok(JsonValue::Array(out))
        })
    }

    pub fn weak_mem_refine(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_litmus(v, false, |g, machine| {
            let outs = g.refines(machine)?;
            Ok(json!({ "outcomes": outs }))
        })
    }

    pub fn stateless_model_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_litmus(v, false, |g, machine| {
            let m = WeakMemProgram {
                decl: g.decl.clone(),
                span: g.span,
                model: "tso",
                threads: machine.to_vec(),
                names: g.names.clone(),
                fns: g.fns.clone(),
                forbid: g.forbid.clone(),
            };
            let (execs, states, outs) = m.model_check()?;
            g.check_forbidden(&outs)?;
            Ok(json!({ "executions": execs, "states": states, "outcomes": outs }))
        })
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::boot",
        subject: "",
        effects: Some(&["Boot", "Feature"]),
        passes: &[
            DomainPassSpec { name: "unikernel-lower", class: DomainClass::Transform, run: unikernel_lower },
            DomainPassSpec { name: "sealed-world-verify", class: DomainClass::Check, run: sealed_world_verify },
            DomainPassSpec { name: "system-call-erase", class: DomainClass::Transform, run: system_call_erase },
            DomainPassSpec { name: "image-emit", class: DomainClass::Artifact, run: image_emit },
            DomainPassSpec { name: "bootstrap-ladder", class: DomainClass::Report, run: bootstrap_ladder },
            DomainPassSpec { name: "boot-provenance", class: DomainClass::Check, run: boot_provenance },
            DomainPassSpec { name: "feature-typecheck", class: DomainClass::Check, run: feature_typecheck },
            DomainPassSpec { name: "feature-variant-check", class: DomainClass::Check, run: feature_variant_check },
            DomainPassSpec { name: "feature-specialize", class: DomainClass::Report, run: feature_specialize },
            DomainPassSpec { name: "concurrent-opt-verify", class: DomainClass::Report, run: concurrent_opt_verify },
            DomainPassSpec { name: "weak-mem-refine", class: DomainClass::Check, run: weak_mem_refine },
            DomainPassSpec { name: "stateless-model-check", class: DomainClass::Check, run: stateless_model_check },
        ],
        emitters: &[DomainEmitterSpec { name: "unikernel", emit: emit_unikernel }],
    };
}

// ===========================================================================
// 2. `cfi` domain table (2 passes: `cfi-derive`, `cfi-instrument`)
// ===========================================================================

mod cfi_dom {
    use super::*;

    const APPLY_PREFIX: &str = "apply%";
    const CLOSURE_TYPE: &str = "Fn%";

    struct Site {
        decl: String,
        arity: usize,
        targets: Vec<String>,
    }

    struct CfiProgram {
        closures: Vec<String>,
        sites: Vec<Site>,
    }

    struct Andersen<'a> {
        pts: DetHashMap<String, BTreeSet<String>>,
        ctors: DetHashSet<String>,
        fns: DetHashMap<String, &'a Decl>,
        changed: bool,
    }

    impl<'a> Andersen<'a> {
        fn add(&mut self, node: String, set: &BTreeSet<String>) {
            if set.is_empty() {
                return;
            }
            let entry = self.pts.entry(node).or_default();
            for c in set {
                if entry.insert(c.clone()) {
                    self.changed = true;
                }
            }
        }

        fn flow(&mut self, fn_name: &str, t: &Term) -> BTreeSet<String> {
            if t.is_type() {
                return BTreeSet::new();
            }
            match t.kind {
                TermKind::Var => {
                    if self.ctors.contains(&t.name) {
                        let mut s = BTreeSet::new();
                        s.insert(t.name.clone());
                        return s;
                    }
                    if let Some(&d) = self.fns.get(&t.name)
                        && d.params.is_empty()
                    {
                        return self.pts.get(&format!("ret:{}", t.name)).cloned().unwrap_or_default();
                    }
                    return self.pts.get(&format!("{fn_name}.{}", t.name)).cloned().unwrap_or_default();
                }
                TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                    let rhs = self.flow(fn_name, &t.args[0]);
                    self.add(format!("{fn_name}.{}", t.binds[0].name), &rhs);
                    return self.flow(fn_name, &t.args[1]);
                }
                TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                    let head = &t.args[0].name;
                    let args = &t.args[1..];
                    if self.ctors.contains(head) {
                        for (i, x) in args.iter().enumerate() {
                            let s = self.flow(fn_name, x);
                            self.add(format!("field:{head}:{i}"), &s);
                        }
                        let mut s = BTreeSet::new();
                        s.insert(head.clone());
                        return s;
                    }
                    if let Some(&d) = self.fns.get(head) {
                        for (i, x) in args.iter().enumerate() {
                            let s = self.flow(fn_name, x);
                            if i < d.params.len() {
                                self.add(format!("{head}.{}", d.params[i].name), &s);
                            }
                        }
                        return self.pts.get(&format!("ret:{head}")).cloned().unwrap_or_default();
                    }
                    for x in args {
                        self.flow(fn_name, x);
                    }
                    return BTreeSet::new();
                }
                TermKind::Match if !t.args.is_empty() => {
                    self.flow(fn_name, &t.args[0]);
                    let mut out = BTreeSet::new();
                    for c in &t.cases {
                        if let Some(p) = &c.pattern
                            && p.kind == PatternKind::Ctor
                        {
                            for (i, sub) in p.args.iter().enumerate() {
                                if sub.kind == PatternKind::Var {
                                    let field_set = self
                                        .pts
                                        .get(&format!("field:{}:{i}", p.name))
                                        .cloned()
                                        .unwrap_or_default();
                                    self.add(format!("{fn_name}.{}", sub.name), &field_set);
                                }
                            }
                        }
                        if let Some(body) = c.body.as_deref() {
                            out.extend(self.flow(fn_name, body));
                        }
                    }
                    return out;
                }
                TermKind::If if t.args.len() == 3 => {
                    self.flow(fn_name, &t.args[0]);
                    let mut out = self.flow(fn_name, &t.args[1]);
                    out.extend(self.flow(fn_name, &t.args[2]));
                    return out;
                }
                _ => {}
            }
            let mut out = BTreeSet::new();
            for a in &t.args {
                out.extend(self.flow(fn_name, a));
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    out.extend(self.flow(fn_name, body));
                }
            }
            if t.kind == TermKind::Lam {
                return BTreeSet::new();
            }
            out
        }
    }

    fn derive(v: &DomainView) -> Result<Option<CfiProgram>, DomainError> {
        if v.attributed("cfi").is_empty() {
            return Ok(None);
        }
        let (out_md, _) = hi_core::defunctionalize((*v.data).clone())
            .map_err(|e| DomainError::Message(format!("cfi: {e}")))?;
        let mut closures = Vec::new();
        let mut ctors = det_set();
        for d in &out_md.decls {
            if d.name == CLOSURE_TYPE {
                for c in &d.ctors {
                    ctors.insert(c.name.clone());
                    closures.push(c.name.clone());
                }
            }
        }
        if ctors.is_empty() {
            return Ok(None);
        }
        let mut fns = det_map();
        for d in &out_md.decls {
            fns.insert(d.name.clone(), d);
        }
        let mut a = Andersen {
            pts: det_map(),
            ctors,
            fns,
            changed: true,
        };
        while a.changed {
            a.changed = false;
            for d in &out_md.decls {
                if let Some(body) = d.body.as_deref() {
                    let s = a.flow(&d.name, body);
                    a.add(format!("ret:{}", d.name), &s);
                }
            }
        }
        let mut sites = Vec::new();
        for d in &out_md.decls {
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            if d.name.starts_with(APPLY_PREFIX) {
                continue;
            }
            walk_term_no_types(body, &mut |t| {
                if t.kind == TermKind::App
                    && t.args.len() >= 2
                    && t.args[0].kind == TermKind::Var
                    && t.args[0].name.starts_with(APPLY_PREFIX)
                {
                    let targets: Vec<String> = a.flow(&d.name, &t.args[1]).into_iter().collect();
                    sites.push(Site {
                        decl: d.name.clone(),
                        arity: t.args.len() - 2,
                        targets,
                    });
                }
            });
        }
        if sites.is_empty() {
            return Ok(None);
        }
        Ok(Some(CfiProgram { closures, sites }))
    }

    pub fn cfi_derive(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = derive(v)? else {
            return Ok(None);
        };
        let sites: Vec<JsonValue> = p
            .sites
            .iter()
            .map(|s| json!({ "decl": s.decl, "arity": s.arity, "targets": s.targets }))
            .collect();
        let val = json!({ "closures": p.closures.len(), "sites": sites });
        Ok(Some(outcome_report_map(val)))
    }

    pub fn cfi_instrument(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = derive(v)? else {
            return Ok(None);
        };
        let obj = native::emit_with_cpu(v, &v.data, "x86-64,+ibt", 1)
            .map_err(|e| DomainError::Message(format!("cfi: {e}")))?;
        let mut direct = 0usize;
        let mut pads = 0usize;
        for f in &obj.funcs {
            let code = &obj.text[f.offset..f.offset + f.size];
            for ins in scan_x86_64(code) {
                match ins {
                    X86InstKind::IndirectTransfer(op) => {
                        return Err(DomainError::Message(format!(
                            "cfi: {} makes the indirect transfer \"{op}\" outside the derived dispatch",
                            f.name
                        )));
                    }
                    X86InstKind::DirectCall | X86InstKind::DirectJmp => direct += 1,
                    X86InstKind::Endbr64 => pads += 1,
                    _ => {}
                }
            }
        }
        if pads == 0 {
            return Err(DomainError::Message(
                "cfi: the code compiled with IBT has no endbr64 landing pad".to_string(),
            ));
        }
        let guards: Vec<JsonValue> = p
            .sites
            .iter()
            .map(|s| {
                let guard = match s.targets.len() {
                    0 => "unreachable",
                    1 => "direct",
                    2 => "compare",
                    _ => "tag-dispatch",
                };
                json!({ "decl": s.decl, "guard": guard, "targets": s.targets.len() })
            })
            .collect();
        let val = json!({
            "guards": guards,
            "direct_transfers": direct,
            "landing_pads": pads,
            "coverage_permille": 1000,
        });

        // Annotate @[cfi] entry and eligible indirect-call targets with @[cf_protect]
        // so backend cf-protect consumes the verified CFI policy, and splice a
        // landing-pad table witness into CORE.
        let mut out = (*v.data).clone();
        for d in v.attributed("cfi") {
            crate::splice::attach_attr_if_safe(&mut out, &d.name, "cf_protect");
        }
        for s in &p.sites {
            crate::splice::attach_attr_if_safe(&mut out, &s.decl, "cf_protect");
            for tgt in &s.targets {
                let fn_name = tgt.split('%').next().unwrap_or(tgt);
                crate::splice::attach_attr_if_safe(&mut out, fn_name, "cf_protect");
            }
        }
        let attr = format!(
            "cfi_instrumented(sites={},landing_pads={pads})",
            p.sites.len()
        );
        crate::splice::splice_int_witness(
            &mut out,
            "__hi_cfi_landing_pads".to_string(),
            pads as i64,
            vec![attr],
            Span::ZERO,
        );
        let mut fields = BTreeMap::new();
        if let JsonValue::Object(m) = val.clone() {
            for (k, v) in m {
                fields.insert(k, v);
            }
        }
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&val),
            out,
            fields,
        )))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::cfi",
        subject: "@[cfi] function",
        effects: None,
        passes: &[
            DomainPassSpec { name: "cfi-derive", class: DomainClass::Report, run: cfi_derive },
            DomainPassSpec { name: "cfi-instrument", class: DomainClass::Transform, run: cfi_instrument },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 5. `linmem` domain table (1 pass: `footprint-grade`)
// ===========================================================================

mod linmem_dom {
    use super::*;

    pub const DIAG_CODE: &str = "domain-linmem";
    pub const UNBOUNDED: i64 = -1;
    const WORD: i64 = 8;

    fn is_non_allocating_builtin(name: &str) -> bool {
        matches!(
            name,
            "array_len"
                | "array_get"
                | ARRAY_GET_UNCHECKED
                | ARRAY_GET_LAST
                | ARRAY_GET_LAST_UNCHECKED
                | ARRAY_SET_IN_PLACE
                | ARRAY_SET_IN_PLACE_UNCHECKED
                | "matrix_rows"
                | "matrix_cols"
                | "matrix_get"
                | "string_len"
                | "string_byte"
                | "string_eq"
                | "print_int"
                | "print_string"
                | "atomic_get"
                | "atomic_set"
                | "atomic_add"
                | "atomic_cas"
                | "join"
                | "channel_peer"
                | "float_of_int"
                | "int_of_float"
                | "float_sqrt"
                | "float_bits"
                | "float_from_bits"
                | "popcount"
                | "clz"
                | "ctz"
                | "mulhi"
                | "umulhi"
                | "sbi_call"
                | "sbi_value"
                | "char_code"
                | "char_of_code"
                | "array_prefetch"
                | "generation_check"
                | "numa_bind"
                | "mmio_read8"
                | "mmio_read16"
                | "mmio_read32"
                | "mmio_read64"
                | "mmio_write8"
                | "mmio_write16"
                | "mmio_write32"
                | "mmio_write64"
                | "mmio_barrier"
        )
    }

    fn is_non_allocating_op(op: &str) -> bool {
        matches!(base_name(op), "Io.write" | "Io.writeInt" | "Io.poll")
    }

    fn runtime_fields(mut ty: Option<&Term>) -> usize {
        let mut n = 0usize;
        while let Some(t) = ty {
            if t.kind != TermKind::Pi || t.args.is_empty() {
                break;
            }
            for b in &t.binds {
                if b.mult != Mult::Erased {
                    n += 1;
                }
            }
            ty = t.args.first();
        }
        n
    }

    fn constructor_bytes(decls: &[Decl]) -> Result<DetHashMap<String, i64>, DomainError> {
        let oracle = searching_oracle();
        let mut boxed = det_map();
        for d in decls {
            if d.kind != "data" || d.ctors.is_empty() {
                continue;
            }
            let hint = hi_kernel::data_term::repr_of(d, &oracle)
                .map_err(|e| diagnostic(DIAG_CODE, d.span, format!("{}: {e}", d.name)))?;
            let mut nullary = true;
            let mut arity = det_map();
            for c in &d.ctors {
                let n = runtime_fields(c.ty.as_deref());
                arity.insert(c.name.clone(), n);
                nullary = nullary && n == 0;
            }
            for c in &d.ctors {
                let mut n = arity[&c.name] as i64;
                if hint.is_some() || nullary || (d.ctors.len() == 1 && n == 1) {
                    n = 0;
                } else if d.ctors.len() > 1 {
                    n += 1;
                }
                boxed.insert(c.name.clone(), n * WORD);
            }
        }
        Ok(boxed)
    }

    #[derive(Clone)]
    struct Bound {
        bytes: i64,
        why: String,
    }

    impl Bound {
        fn zero() -> Self {
            Self {
                bytes: 0,
                why: String::new(),
            }
        }

        fn fixed(bytes: i64) -> Self {
            Self {
                bytes,
                why: String::new(),
            }
        }

        fn unbounded(why: impl Into<String>) -> Self {
            Self {
                bytes: UNBOUNDED,
                why: why.into(),
            }
        }

        fn add(self, b: Self) -> Self {
            if self.bytes == UNBOUNDED {
                return self;
            }
            if b.bytes == UNBOUNDED {
                return b;
            }
            match self.bytes.checked_add(b.bytes) {
                Some(sum) => Self::fixed(sum),
                None => Self::unbounded("the bound overflows"),
            }
        }

        fn max(self, b: Self) -> Self {
            if self.bytes == UNBOUNDED || b.bytes == UNBOUNDED {
                return self.add(b);
            }
            Self::fixed(self.bytes.max(b.bytes))
        }
    }

    struct Grader<'a> {
        v: &'a DomainView,
        memo: DetHashMap<String, Bound>,
        stack: DetHashSet<String>,
        hit: DetHashSet<String>,
        boxed: DetHashMap<String, i64>,
        uniq: hi_kernel::qtt::UniqueTable,
        locals: DetHashMap<String, usize>,
        unique: DetHashMap<String, bool>,
    }

    impl<'a> Grader<'a> {
        fn new(v: &'a DomainView) -> Result<Self, DomainError> {
            let boxed = constructor_bytes(&v.data.decls)?;
            let env = KEnv::build(&v.data, det_map(), &SEARCHING_HOOKS);
            let uniq = hi_kernel::qtt::compute_uniqueness(&v.data, &env);
            Ok(Self {
                v,
                memo: det_map(),
                stack: det_set(),
                hit: det_set(),
                boxed,
                uniq,
                locals: det_map(),
                unique: det_map(),
            })
        }

        fn is_unique_val(&self, t: &Term) -> bool {
            if let Some(ty) = t.ty.as_deref() {
                let head = crate::view::type_head(ty);
                if matches!(head, "Int" | "Nat" | "Bool" | "Unit" | "Char" | "Float" | "Never") {
                    return true;
                }
            }
            match t.kind {
                TermKind::Lit | TermKind::Unit | TermKind::Lam | TermKind::Drop | TermKind::Reset => {
                    true
                }
                TermKind::Var => {
                    if self.locals.get(&t.name).copied().unwrap_or(0) > 0 {
                        return self.unique.get(&t.name).copied().unwrap_or(false);
                    }
                    matches!(
                        t.name.as_str(),
                        "array_new"
                            | "array_set"
                            | ARRAY_SET_UNCHECKED
                            | "array_resize"
                            | "matrix_new"
                            | "matrix_set"
                            | "matrix_add"
                            | "matrix_sub"
                            | "matrix_mul"
                            | "matrix_transpose"
                            | "matrix_scale"
                    ) || self.v.ctor(&t.name).is_some()
                        || self.uniq.fns.get(&t.name).is_some_and(|f| f.ret)
                }
                TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                    let head = &t.args[0].name;
                    if self.locals.get(head).copied().unwrap_or(0) > 0 {
                        return false;
                    }
                    if let Some((name, rt)) = array_call(t)
                        && matches!(name, ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED)
                    {
                        return rt.first().is_some_and(|a| self.is_unique_val(a));
                    }
                    if matches!(
                        head.as_str(),
                        "array_new"
                            | "array_set"
                            | ARRAY_SET_UNCHECKED
                            | "array_resize"
                            | "matrix_new"
                            | "matrix_set"
                            | "matrix_add"
                            | "matrix_sub"
                            | "matrix_mul"
                            | "matrix_transpose"
                            | "matrix_scale"
                    ) {
                        return true;
                    }
                    if self.v.ctor(head).is_some() {
                        return true;
                    }
                    self.uniq.fns.get(head).is_some_and(|f| f.ret)
                }
                TermKind::Prod | TermKind::Inl | TermKind::Inr => {
                    t.args.iter().all(|a| self.is_unique_val(a))
                }
                TermKind::Cast | TermKind::Tick | TermKind::GradeAnn | TermKind::Atomic => {
                    t.args.first().is_some_and(|a| self.is_unique_val(a))
                }
                TermKind::If if t.args.len() == 3 => {
                    self.is_unique_val(&t.args[1]) && self.is_unique_val(&t.args[2])
                }
                _ => false,
            }
        }

        fn grade_fn(&mut self, name: &str) -> Bound {
            if let Some(b) = self.memo.get(name) {
                return b.clone();
            }
            let Some(d) = self.v.decl(name) else {
                return Bound::zero();
            };
            if self.stack.contains(name) {
                self.hit.insert(name.to_string());
                return Bound::zero();
            }
            let outer_locals = std::mem::take(&mut self.locals);
            let outer_unique = std::mem::take(&mut self.unique);
            for (i, p) in d.params.iter().enumerate() {
                *self.locals.entry(p.name.clone()).or_insert(0) += 1;
                let param_u = p.mult == Mult::Linear
                    && self
                        .uniq
                        .fns
                        .get(name)
                        .and_then(|f| f.params.get(i).copied())
                        .unwrap_or(false);
                self.unique.insert(p.name.clone(), param_u);
            }
            self.stack.insert(name.to_string());
            let mut b = d
                .body
                .as_deref()
                .map_or_else(Bound::zero, |body| self.grade_term(body));
            self.stack.remove(name);
            self.locals = outer_locals;
            self.unique = outer_unique;
            let recursive = self.hit.remove(name);
            if recursive && b.bytes != 0 && b.bytes != UNBOUNDED {
                b = Bound::unbounded(format!("{name} is recursive and allocates on each call"));
            }
            if self.hit.is_empty() {
                self.memo.insert(name.to_string(), b.clone());
            }
            b
        }

        fn grade_bound(&mut self, t: &Term, names: &[String], uniqs: &[bool]) -> Bound {
            let mut prev = Vec::with_capacity(names.len());
            for (i, n) in names.iter().enumerate() {
                prev.push(self.unique.get(n).copied());
                *self.locals.entry(n.clone()).or_insert(0) += 1;
                self.unique.insert(n.clone(), uniqs[i]);
            }
            let b = self.grade_term(t);
            for (i, n) in names.iter().enumerate().rev() {
                if let Some(cnt) = self.locals.get_mut(n) {
                    *cnt -= 1;
                    if *cnt == 0 {
                        self.locals.remove(n);
                    }
                }
                match prev[i] {
                    Some(u) => {
                        self.unique.insert(n.clone(), u);
                    }
                    None => {
                        self.unique.remove(n);
                    }
                }
            }
            b
        }

        fn grade_term(&mut self, t: &Term) -> Bound {
            match t.kind {
                TermKind::Lam => return Bound::unbounded("a closure is allocated"),
                TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
                    let rhs = self.grade_term(&t.args[0]);
                    let b = &t.binds[0];
                    let u = b.mult == Mult::Linear && self.is_unique_val(&t.args[0]);
                    let body = self.grade_bound(&t.args[1], std::slice::from_ref(&b.name), &[u]);
                    return rhs.add(body);
                }
                TermKind::If if t.args.len() == 3 => {
                    let cond = self.grade_term(&t.args[0]);
                    let th = self.grade_term(&t.args[1]);
                    let el = self.grade_term(&t.args[2]);
                    return cond.add(th.max(el));
                }
                TermKind::Match => {
                    let mut arms = Bound::zero();
                    for c in &t.cases {
                        let mut names = Vec::new();
                        if let Some(p) = &c.pattern {
                            pattern_vars_vec(p, &mut names);
                        }
                        if let Some(body) = c.body.as_deref() {
                            let uniqs = vec![false; names.len()];
                            arms = arms.max(self.grade_bound(body, &names, &uniqs));
                        }
                    }
                    let mut b = arms;
                    for a in &t.args {
                        b = b.add(self.grade_term(a));
                    }
                    return b;
                }
                TermKind::Prod => {
                    let mut b = Bound::fixed((t.args.len() as i64) * WORD);
                    for a in &t.args {
                        b = b.add(self.grade_term(a));
                    }
                    return b;
                }
                TermKind::Inl | TermKind::Inr => {
                    let mut b = Bound::fixed(2 * WORD);
                    for a in &t.args {
                        b = b.add(self.grade_term(a));
                    }
                    return b;
                }
                TermKind::Perform => {
                    let mut b = Bound::zero();
                    for a in &t.args {
                        b = b.add(self.grade_term(a));
                    }
                    let user_io = self
                        .v
                        .decl("Io")
                        .is_some_and(|d| d.kind == "effect" && !d.has_attr("native"));
                    if user_io || !is_non_allocating_op(&t.name) {
                        return Bound::unbounded(format!(
                            "operation {} runs a handler not known here",
                            t.name
                        ));
                    }
                    return b;
                }
                TermKind::App | TermKind::Var => {
                    let (head, args) = term_head(t);
                    if !head.is_empty() {
                        let mut b = Bound::zero();
                        let mut values = Vec::new();
                        for a in args {
                            if !a.is_type() {
                                values.push(a);
                                b = b.add(self.grade_term(a));
                            }
                        }
                        return b.add(self.grade_call(head, &values));
                    }
                }
                _ => {}
            }
            let names: Vec<String> = t.binds.iter().map(|b| b.name.clone()).collect();
            let shadow = vec![false; names.len()];
            let mut b = Bound::zero();
            for a in &t.args {
                b = b.add(self.grade_bound(a, &names, &shadow));
            }
            for c in &t.cases {
                let mut vars = names.clone();
                if let Some(p) = &c.pattern {
                    pattern_vars_vec(p, &mut vars);
                }
                if let Some(body) = c.body.as_deref() {
                    let uniqs = vec![false; vars.len()];
                    b = b.add(self.grade_bound(body, &vars, &uniqs));
                }
            }
            b
        }

        fn grade_call(&mut self, head: &str, args: &[&Term]) -> Bound {
            if let Some(&n) = self.boxed.get(head) {
                return Bound::fixed(n);
            }
            if head == "array_new" {
                if let Some(&len_arg) = args.first() {
                    let eval_len = self.v.eval(len_arg);
                    if let Some(n) = eval_len
                        && matches!(n.kind, ValueKind::Int | ValueKind::Nat)
                        && n.int >= 0
                        && n.int < (i64::MAX / WORD)
                    {
                        return Bound::fixed((n.int + 1) * WORD);
                    }
                    return Bound::unbounded(format!(
                        "array length {len_arg} is not a compile-time constant"
                    ));
                }
            } else if matches!(head, "array_set" | ARRAY_SET_UNCHECKED) {
                if args.first().is_some_and(|&a| self.is_unique_val(a)) {
                    return Bound::zero();
                }
                return Bound::unbounded("array_set may copy an array of unknown length");
            } else if is_non_allocating_builtin(head) {
                return Bound::zero();
            }
            if let Some(d) = self.v.decl(head) {
                if d.kind == "fn" {
                    if d.body.is_none() {
                        return Bound::unbounded(format!("{head} has no body"));
                    }
                    return self.grade_fn(head);
                }
                return Bound::zero();
            }
            if self.v.ctor(head).is_some() {
                return Bound::zero();
            }
            if builtin_type(head).is_some() {
                return Bound::unbounded(format!(
                    "builtin {head} allocates an amount not known at compile time"
                ));
            }
            if !args.is_empty() {
                return Bound::unbounded(format!("a call of the function value {head}"));
            }
            Bound::zero()
        }
    }

    pub fn term_bytes(v: &DomainView, t: &Term) -> Result<(i64, String), DomainError> {
        let mut g = Grader::new(v)?;
        let b = g.grade_term(t);
        Ok((b.bytes, b.why))
    }

    pub fn footprint_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut g = Grader::new(v)?;
        let mut out = Vec::new();
        for d in &v.data.decls {
            if d.kind != "fn" || d.body.is_none() {
                continue;
            }
            let b = g.grade_fn(&d.name);
            let mut budget = 0i64;
            if let Some(args) = d.attr_args("footprint") {
                let raw = args.first().map(String::as_str).unwrap_or("");
                let n = raw.parse::<i64>().map_err(|_| {
                    diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!("{}: footprint budget {raw:?} is not a byte count", d.name),
                    )
                })?;
                budget = n;
                if b.bytes == UNBOUNDED {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!(
                            "{}: footprint has no static bound ({}), budget {n} bytes",
                            d.name, b.why
                        ),
                    )
                    .into());
                }
                if b.bytes > n {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!(
                            "{}: footprint is up to {} bytes, over its budget of {n}",
                            d.name, b.bytes
                        ),
                    )
                    .into());
                }
            }
            out.push(json!({
                "Decl": d.name,
                "Bytes": b.bytes,
                "Budget": budget,
                "Why": b.why,
            }));
        }
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_check(JsonValue::Array(out))))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::linmem",
        subject: "function for this pass",
        effects: None,
        passes: &[DomainPassSpec {
            name: "footprint-grade",
            class: DomainClass::Check,
            run: footprint_grade,
        }],
        emitters: &[],
    };
}

// ===========================================================================
// 3. `datalayout` domain table (5 Transform passes)
// ===========================================================================

mod datalayout_dom {
    use super::*;

    const DIAG_CODE: &str = "domain-layout";
    const LINE_WORDS: usize = 8;

    // --- 3a. field-hotness ---

    pub fn field_hotness(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        struct Plan {
            perm: Vec<usize>,
        }
        let mut plans: DetHashMap<String, Plan> = det_map();
        let mut report = Vec::new();
        let mut out: Option<ModuleData> = None;

        for (i, d) in v.data.decls.iter().enumerate() {
            let Some(hot) = d.attr_args("hot_fields") else {
                continue;
            };
            if d.ctors.is_empty() {
                continue;
            }
            let mut names = Vec::new();
            let mut types: Vec<Option<Term>> = Vec::new();
            let mut erased = 0usize;
            let mut cur = d.ctors[0].ty.as_deref();
            while let Some(t) = cur {
                if t.kind != TermKind::Pi || t.binds.is_empty() || t.args.is_empty() {
                    break;
                }
                let b = &t.binds[0];
                if b.mult == Mult::Erased {
                    erased += 1;
                } else {
                    names.push(b.name.clone());
                    types.push(b.ty.as_deref().cloned());
                }
                cur = t.args.first();
            }
            for (j, ty) in types.iter().enumerate() {
                if let Some(ty) = ty {
                    for n in &names {
                        if n != &names[j] && mentions_var(ty, n) {
                            return Err(diagnostic(
                                DIAG_CODE,
                                d.span,
                                format!(
                                    "{}: field {} depends on field {n}, so the fields keep their order",
                                    d.name, names[j]
                                ),
                            )
                            .into());
                        }
                    }
                }
            }
            let mut perm = Vec::with_capacity(names.len());
            for h in &hot {
                let Some(j) = names.iter().position(|n| n == h) else {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!("{} has no field {h}", d.name),
                    )
                    .into());
                };
                if perm.contains(&j) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!("{}: hot field {h} is listed twice", d.name),
                    )
                    .into());
                }
                perm.push(j);
            }
            for j in 0..names.len() {
                if !perm.contains(&j) {
                    perm.push(j);
                }
            }
            let order: Vec<String> = perm.iter().map(|&j| names[j].clone()).collect();
            let lines = |n: usize| n.div_ceil(LINE_WORDS);
            report.push(json!({
                "Structure": d.name,
                "Order": order,
                "HotLines": lines(hot.len()),
                "Lines": lines(names.len()),
            }));
            if perm.windows(2).all(|w| w[0] <= w[1]) {
                continue;
            }
            let md = out.get_or_insert_with(|| (*v.data).clone());
            let mut binds = Vec::new();
            let mut cur = d.ctors[0].ty.as_deref();
            while let Some(t) = cur {
                if t.kind != TermKind::Pi || t.binds.is_empty() || t.args.is_empty() {
                    break;
                }
                binds.push(t.binds[0].clone());
                cur = t.args.first();
            }
            let result = cur.cloned().unwrap_or_default();
            let mut new_binds = binds[..erased].to_vec();
            for &j in &perm {
                new_binds.push(binds[erased + j].clone());
            }
            let mut ty = result;
            for b in new_binds.into_iter().rev() {
                ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![b],
                    args: vec![ty],
                    ty: Some(Box::new(Term {
                        kind: TermKind::Type,
                        ..Term::default()
                    })),
                    span: d.ctors[0].span,
                    ..Term::default()
                };
            }
            let mut nc = d.ctors[0].clone();
            nc.ty = Some(Box::new(ty));
            let ctor_name = nc.name.clone();
            md.decls[i].ctors = vec![nc];
            plans.insert(ctor_name, Plan { perm });
        }

        if report.is_empty() {
            return Ok(None);
        }
        let Some(mut md) = out else {
            return Ok(Some(DomainOutcome::transform(
                json_to_cbor(&JsonValue::Array(report)),
                (*v.data).clone(),
            )));
        };

        let mut fresh = 0usize;
        let mut err: Option<DomainError> = None;

        fn permute_pat(p: &Pattern, plans: &DetHashMap<String, Plan>) -> Pattern {
            let mut np = p.clone();
            np.args = p.args.iter().map(|a| permute_pat(a, plans)).collect();
            if let Some(pl) = plans.get(&p.name)
                && p.kind == PatternKind::Ctor
                && np.args.len() >= p.implicit
                && np.args.len() - p.implicit == pl.perm.len()
            {
                let rest = &np.args[p.implicit..];
                let mut permuted = Vec::with_capacity(rest.len());
                for &j in &pl.perm {
                    permuted.push(rest[j].clone());
                }
                np.args.truncate(p.implicit);
                np.args.extend(permuted);
            }
            np
        }

        for d in &mut md.decls {
            if let Some(body) = d.body.as_deref() {
                let rewritten = rewrite_deep(
                    body,
                    &mut |t| {
                        let (head, args) = term_head(&t);
                        let Some(pl) = plans.get(head) else {
                            return t;
                        };
                        if t.kind != TermKind::App {
                            return t;
                        }
                        let k = pl.perm.len();
                        if args.len() < k {
                            if err.is_none() {
                                err = Some(
                                    diagnostic(
                                        DIAG_CODE,
                                        t.span,
                                        format!(
                                            "{head} is applied partially; its fields cannot be reordered"
                                        ),
                                    )
                                    .into(),
                                );
                            }
                            return t;
                        }
                        let split = args.len() - k;
                        let pre = args[..split].to_vec();
                        let vals = &args[split..];
                        let mut bound = Vec::with_capacity(k);
                        let mut lets = Vec::new();
                        let mut lnames = Vec::new();
                        for a in vals {
                            if matches!(a.kind, TermKind::Var | TermKind::Lit) || a.is_type() {
                                bound.push(a.clone());
                            } else {
                                fresh += 1;
                                let n = format!("hot·{fresh}");
                                lets.push(a.clone());
                                lnames.push(n.clone());
                                bound.push(mk_var(&n, a.ty.as_deref().cloned(), a.span));
                            }
                        }
                        let mut new_args = Vec::with_capacity(1 + pre.len() + k);
                        new_args.push(t.args[0].clone());
                        new_args.extend(pre);
                        for &j in &pl.perm {
                            new_args.push(bound[j].clone());
                        }
                        let mut app = t;
                        app.args = new_args;
                        let mut res = app;
                        for (n, val) in lnames.into_iter().zip(lets).rev() {
                            res = mk_let(&n, val, res);
                        }
                        res
                    },
                    &mut |p| permute_pat(p, &plans),
                );
                d.body = Some(Box::new(rewritten));
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(report)),
            md,
        )))
    }

    // --- 3b. aos-to-soa ---

    #[derive(Clone)]
    struct SoaPlan {
        s_name: String,
        s_span: Span,
        s_result: Option<Box<Term>>,
        ctor: String,
        fields: Vec<Binding>,
        proj: Vec<String>,
        cols: String,
        col_ctor: String,
    }

    impl SoaPlan {
        fn col_type(&self) -> Term {
            mk_con(&self.cols)
        }

        fn column(&self, a: Term, i: usize, span: Span) -> Term {
            let f = &self.fields[i];
            let col = array_of(f.ty.as_deref().cloned().unwrap_or_default());
            mk_app(
                mk_var(&format!("{}.{}", self.cols, f.name), None, span),
                Some(col),
                span,
                vec![a],
            )
        }

        fn field(&self, s: Term, i: usize, span: Span) -> Term {
            mk_app(
                mk_var(&self.proj[i], None, span),
                self.fields[i].ty.as_deref().cloned(),
                span,
                vec![s],
            )
        }

        fn build(&self, cols: Vec<Term>, span: Span) -> Term {
            mk_app(
                mk_var(&self.col_ctor, None, span),
                Some(self.col_type()),
                span,
                cols,
            )
        }

        fn unpack(&self, a: Term, names: &[String], body: Term) -> Term {
            let span = a.span;
            let pat = Pattern {
                kind: PatternKind::Ctor,
                name: self.col_ctor.clone(),
                args: names
                    .iter()
                    .map(|n| Pattern {
                        kind: PatternKind::Var,
                        name: n.clone(),
                        span,
                        ..Pattern::default()
                    })
                    .collect(),
                span,
                ..Pattern::default()
            };
            let ty = body.ty.clone();
            let effect = body.effect.clone();
            Term {
                kind: TermKind::Match,
                args: vec![a],
                cases: vec![Case {
                    pattern: Some(pat),
                    body: Some(Box::new(body)),
                    span,
                }],
                ty,
                effect,
                span,
                ..Term::default()
            }
        }

        fn decls(&self, v: &DomainView) -> Vec<Decl> {
            let span = self.s_span;
            let col_ty = self.col_type();
            let mut ctor_ty = col_ty.clone();
            for f in self.fields.iter().rev() {
                ctor_ty = Term {
                    kind: TermKind::Pi,
                    binds: vec![Binding {
                        name: f.name.clone(),
                        mult: Mult::Linear,
                        ty: Some(Box::new(array_of(
                            f.ty.as_deref().cloned().unwrap_or_default(),
                        ))),
                        span: f.span,
                        ..Binding::default()
                    }],
                    args: vec![ctor_ty],
                    ty: Some(Box::new(Term {
                        kind: TermKind::Type,
                        ..Term::default()
                    })),
                    span,
                    ..Term::default()
                };
            }
            let data = Decl {
                kind: "data".to_string(),
                name: self.cols.clone(),
                modifiers: vec!["structure".to_string()],
                result: self.s_result.clone(),
                ctors: vec![Ctor {
                    name: self.col_ctor.clone(),
                    ty: Some(Box::new(ctor_ty)),
                    span,
                }],
                span,
                ..Decl::default()
            };
            let mut out = vec![data];
            for (i, f) in self.fields.iter().enumerate() {
                let orig = v.decl(&self.proj[i]);
                let col = array_of(f.ty.as_deref().cloned().unwrap_or_default());
                let self_name = orig
                    .and_then(|o| o.params.last())
                    .map_or_else(|| "self".to_string(), |b| b.name.clone());
                let self_bind = Binding {
                    name: self_name.clone(),
                    mult: Mult::Unrestricted,
                    ty: Some(Box::new(col_ty.clone())),
                    span,
                    ..Binding::default()
                };
                let pat = Pattern {
                    kind: PatternKind::Ctor,
                    name: self.col_ctor.clone(),
                    args: self
                        .fields
                        .iter()
                        .map(|g| Pattern {
                            kind: PatternKind::Var,
                            name: g.name.clone(),
                            span,
                            ..Pattern::default()
                        })
                        .collect(),
                    span,
                    ..Pattern::default()
                };
                let body = Term {
                    kind: TermKind::Match,
                    args: vec![mk_var(&self_name, Some(col_ty.clone()), span)],
                    cases: vec![Case {
                        pattern: Some(pat),
                        body: Some(Box::new(mk_var(&f.name, Some(col.clone()), span))),
                        span,
                    }],
                    ty: Some(Box::new(col.clone())),
                    span,
                    ..Term::default()
                };
                out.push(Decl {
                    kind: "fn".to_string(),
                    name: format!("{}.{}", self.cols, f.name),
                    modifiers: orig.map_or_else(Vec::new, |o| o.modifiers.clone()),
                    params: vec![self_bind],
                    result: Some(Box::new(col)),
                    body: Some(Box::new(body)),
                    span,
                    ..Decl::default()
                });
            }
            out
        }
    }

    fn plan_soa(v: &DomainView, d: &Decl) -> Result<SoaPlan, DomainError> {
        if d.kind != "data" || !d.has_modifier("structure") || d.ctors.len() != 1 {
            return Err(diagnostic(
                DIAG_CODE,
                d.span,
                format!("{}: @[layout(soa)] applies to structures", d.name),
            )
            .into());
        }
        if !d.params.is_empty() {
            return Err(diagnostic(
                DIAG_CODE,
                d.span,
                format!(
                    "{}: a structure with parameters has no fixed column layout",
                    d.name
                ),
            )
            .into());
        }
        let cols = format!("{}.Soa", d.name);
        let col_ctor = format!("{cols}.mk");
        let mut fields = Vec::new();
        let mut proj = Vec::new();
        let mut names: DetHashSet<String> = det_set();
        let mut cur = d.ctors[0].ty.as_deref();
        while let Some(t) = cur {
            if t.kind != TermKind::Pi || t.binds.is_empty() || t.args.is_empty() {
                break;
            }
            let b = &t.binds[0];
            if b.mult == Mult::Erased {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: erased field {} has no column", d.name, b.name),
                )
                .into());
            }
            if let Some(bt) = b.ty.as_deref() {
                for n in &names {
                    if mentions_var(bt, n) {
                        return Err(diagnostic(
                            DIAG_CODE,
                            d.span,
                            format!(
                                "{}: field {} depends on field {n}; columns are independent",
                                d.name, b.name
                            ),
                        )
                        .into());
                    }
                }
            }
            names.insert(b.name.clone());
            fields.push(b.clone());
            let pr = format!("{}.{}", d.name, b.name);
            if v.decl(&pr).is_none() {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: field {} has no projection", d.name, b.name),
                )
                .into());
            }
            proj.push(pr);
            cur = t.args.first();
        }
        if fields.is_empty() {
            return Err(diagnostic(
                DIAG_CODE,
                d.span,
                format!("{}: a structure without fields has no columns", d.name),
            )
            .into());
        }
        for n in [&cols, &col_ctor] {
            if v.decl(n).is_some() {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: the column structure {n} is already declared", d.name),
                )
                .into());
            }
        }
        Ok(SoaPlan {
            s_name: d.name.clone(),
            s_span: d.span,
            s_result: d.result.clone(),
            ctor: d.ctors[0].name.clone(),
            fields,
            proj,
            cols,
            col_ctor,
        })
    }

    #[derive(Clone)]
    struct ColEnv {
        plan: String,
        cols: Vec<Term>,
        whole: Option<Term>,
        lin: bool,
        len_col: usize,
    }

    #[derive(Clone)]
    struct Unpacked {
        params: Vec<Binding>,
        split: Vec<Option<String>>,
    }

    enum WrapStep {
        Let {
            name: String,
            mult: Mult,
            val: Term,
        },
        Unpack {
            plan: String,
            scrut: Term,
            names: Vec<String>,
        },
        Drop {
            name: String,
            col: Term,
        },
    }

    struct Prelude {
        steps: Vec<WrapStep>,
    }

    impl Prelude {
        fn new() -> Self {
            Self { steps: Vec::new() }
        }

        fn wrap(self, plans: &DetHashMap<String, SoaPlan>, mut body: Term) -> Term {
            for step in self.steps.into_iter().rev() {
                match step {
                    WrapStep::Let { name, mult, val } => {
                        let mut l = mk_let(&name, val, body);
                        l.binds[0].mult = mult;
                        body = l;
                    }
                    WrapStep::Unpack { plan, scrut, names } => {
                        body = plans[&plan].unpack(scrut, &names, body);
                    }
                    WrapStep::Drop { name, col } => {
                        let span = col.span;
                        let drop_t = Term {
                            kind: TermKind::Drop,
                            args: vec![col],
                            ty: Some(Box::new(mk_con("Unit"))),
                            span,
                            ..Term::default()
                        };
                        body = mk_let(&name, drop_t, body);
                    }
                }
            }
            body
        }
    }

    fn is_atomic(t: &Term) -> bool {
        matches!(t.kind, TermKind::Var | TermKind::Lit | TermKind::Unit)
    }

    fn is_get(name: &str) -> bool {
        matches!(
            name,
            "array_get" | ARRAY_GET_UNCHECKED | ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED
        )
    }

    fn is_set(name: &str) -> bool {
        matches!(
            name,
            "array_set" | ARRAY_SET_UNCHECKED | ARRAY_SET_IN_PLACE | ARRAY_SET_IN_PLACE_UNCHECKED
        )
    }

    fn lin_mult(lin: bool) -> Mult {
        if lin { Mult::Linear } else { Mult::Unrestricted }
    }

    fn len_column(body: &Term, a: &str, p: &SoaPlan) -> usize {
        let mut col: Option<usize> = None;
        walk_term_bool(body, &mut |t| {
            if col.is_some() {
                return false;
            }
            let (head, args) = term_head(t);
            if let Some(j) = p.proj.iter().position(|pr| pr == head)
                && args.len() == 1
                && let Some((name, gargs)) = array_call(&args[0])
                && is_get(name)
                && gargs.len() == 2
                && gargs[0].kind == TermKind::Var
                && gargs[0].name == a
            {
                col = Some(j);
                return false;
            }
            true
        });
        col.unwrap_or(0)
    }

    fn decl_mentions(d: &Decl, name: &str) -> bool {
        let check_t = |t: Option<&Term>| t.is_some_and(|x| mentions_var(x, name));
        if check_t(d.body.as_deref())
            || check_t(d.result.as_deref())
            || check_t(d.law_lhs.as_deref())
            || check_t(d.law_rhs.as_deref())
        {
            return true;
        }
        if d.params.iter().any(|b| check_t(b.ty.as_deref())) {
            return true;
        }
        if d.contracts
            .iter()
            .any(|k| check_t(k.term.as_deref()) || word_in_text(&k.text, name))
        {
            return true;
        }
        if d.clauses.iter().any(|k| check_t(k.body.as_deref())) {
            return true;
        }
        fn check_proof(p: &Proof, name: &str) -> bool {
            if word_in_text(&p.goal, name)
                || word_in_text(&p.tactic, name)
                || word_in_text(&p.formula, name)
            {
                return true;
            }
            p.args.iter().any(|a| check_proof(a, name))
        }
        d.proof.as_deref().is_some_and(|p| check_proof(p, name))
    }

    fn contracts_name(d: &Decl, param: &str) -> bool {
        d.contracts.iter().any(|k| {
            k.kind != "decreases"
                && (k.term.as_deref().is_some_and(|t| mentions_var(t, param))
                    || word_in_text(&k.text, param))
        })
    }

    struct SoaConv {
        plans: DetHashMap<String, SoaPlan>,
        flat: DetHashMap<String, Unpacked>,
        env: DetHashMap<String, ColEnv>,
        column_params: DetHashMap<String, DetHashSet<String>>,
        count: DetHashMap<String, usize>,
        fresh: usize,
        err: Option<DomainError>,
    }

    impl SoaConv {
        fn plan_of(&self, t: Option<&Term>) -> Option<String> {
            let mut t = t?;
            if t.kind == TermKind::Computation && !t.args.is_empty() {
                t = &t.args[0];
            }
            if t.kind == TermKind::Con
                && t.name == "Array"
                && t.args.len() == 1
                && t.args[0].kind == TermKind::Con
                && t.args[0].args.is_empty()
                && self.plans.contains_key(&t.args[0].name)
            {
                return Some(t.args[0].name.clone());
            }
            None
        }

        fn fresh_name(&mut self) -> String {
            self.fresh += 1;
            format!("soa${}", self.fresh)
        }

        fn fail(&mut self, span: Span, msg: String) {
            if self.err.is_none() {
                self.err = Some(diagnostic(DIAG_CODE, span, msg).into());
            }
        }

        fn compute_unpackable(&self, md: &ModuleData) -> DetHashMap<String, Unpacked> {
            let mut cands: DetHashMap<String, Unpacked> = det_map();
            for d in &md.decls {
                if d.kind != "fn" || d.body.is_none() || hi_core::attributes::is_exposed(d) {
                    continue;
                }
                let mut u = Unpacked {
                    params: d.params.clone(),
                    split: vec![None; d.params.len()],
                };
                let mut split = false;
                for (j, b) in d.params.iter().enumerate() {
                    if let Some(p) = self.plan_of(b.ty.as_deref()) {
                        if contracts_name(d, &b.name) {
                            split = false;
                            break;
                        }
                        u.split[j] = Some(p);
                        split = true;
                    }
                }
                if split {
                    cands.insert(d.name.clone(), u);
                }
            }
            fn refs(t: &Term, called: bool, cands: &mut DetHashMap<String, Unpacked>) {
                if t.kind == TermKind::Var && cands.contains_key(&t.name) && !called {
                    cands.remove(&t.name);
                }
                let head_idx = if t.kind == TermKind::App
                    && !t.args.is_empty()
                    && t.args[0].kind == TermKind::Var
                    && cands
                        .get(&t.args[0].name)
                        .is_some_and(|u| t.args.len() - 1 == u.params.len())
                {
                    Some(0usize)
                } else {
                    None
                };
                for (i, a) in t.args.iter().enumerate() {
                    refs(a, head_idx == Some(i), cands);
                }
                for k in &t.cases {
                    if let Some(body) = k.body.as_deref() {
                        refs(body, false, cands);
                    }
                }
                for b in &t.binds {
                    if let Some(ty) = b.ty.as_deref() {
                        refs(ty, false, cands);
                    }
                }
                if let Some(ty) = t.ty.as_deref() {
                    refs(ty, false, cands);
                }
            }
            for d in &md.decls {
                if d.kind != "fn" {
                    let names: Vec<String> = cands.keys().cloned().collect();
                    for n in names {
                        if decl_mentions(d, &n) {
                            cands.remove(&n);
                        }
                    }
                    continue;
                }
                for t in [
                    d.body.as_deref(),
                    d.metric.as_deref(),
                    d.result.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    refs(t, false, &mut cands);
                }
                for b in &d.params {
                    if let Some(ty) = b.ty.as_deref() {
                        refs(ty, false, &mut cands);
                    }
                }
                for k in &d.contracts {
                    if let Some(t) = k.term.as_deref() {
                        refs(t, false, &mut cands);
                    }
                }
                for k in &d.clauses {
                    if let Some(body) = k.body.as_deref() {
                        refs(body, false, &mut cands);
                    }
                }
            }
            cands
        }

        fn binds(&mut self, bs: &[Binding]) -> Vec<Binding> {
            bs.iter()
                .map(|b| {
                    let mut nb = b.clone();
                    nb.ty = b.ty.as_deref().map(|t| Box::new(self.conv(t)));
                    nb
                })
                .collect()
        }

        fn hide(&mut self, names: &[String]) -> Vec<(String, ColEnv)> {
            let mut saved = Vec::new();
            for n in names {
                if let Some(e) = self.env.remove(n) {
                    saved.push((n.clone(), e));
                }
            }
            saved
        }

        fn restore(&mut self, saved: Vec<(String, ColEnv)>) {
            for (n, e) in saved {
                self.env.insert(n, e);
            }
        }

        fn clauses(&mut self, cs: &[Clause]) -> Vec<Clause> {
            cs.iter()
                .map(|k| {
                    let mut nk = k.clone();
                    let mut names = Vec::new();
                    for p in k.patterns.iter().flatten() {
                        pattern_vars_vec(p, &mut names);
                    }
                    let saved = self.hide(&names);
                    nk.body = k.body.as_deref().map(|b| Box::new(self.conv(b)));
                    self.restore(saved);
                    nk
                })
                .collect()
        }

        fn decl(&mut self, mut d: Decl) -> Decl {
            self.env.clear();
            if d.kind != "fn" || d.body.is_none() {
                d.params = self.binds(&d.params);
                d.result = d.result.as_deref().map(|t| Box::new(self.conv(t)));
                for ct in &mut d.ctors {
                    ct.ty = ct.ty.as_deref().map(|t| Box::new(self.conv(t)));
                }
                for op in &mut d.ops {
                    op.ty = op.ty.as_deref().map(|t| Box::new(self.conv(t)));
                }
                d.clauses = self.clauses(&d.clauses);
                d.body = d.body.as_deref().map(|t| Box::new(self.conv(t)));
                d.metric = d.metric.as_deref().map(|t| Box::new(self.conv(t)));
                return d;
            }
            let u = self.flat.get(&d.name).cloned();
            let mut params = Vec::new();
            let mut entry: Vec<(String, Term, Vec<String>)> = Vec::new();
            let mut body_env: DetHashMap<String, ColEnv> = det_map();
            let orig_body = d.body.as_deref().unwrap();

            for (j, b) in d.params.iter().enumerate() {
                let Some(p_name) = self.plan_of(b.ty.as_deref()) else {
                    let mut nb = b.clone();
                    nb.ty = b.ty.as_deref().map(|t| Box::new(self.conv(t)));
                    params.push(nb);
                    continue;
                };
                let p = self.plans[&p_name].clone();
                let lcol = len_column(orig_body, &b.name, &p);
                let lin = b.mult == Mult::Linear;
                if u.as_ref().is_some_and(|un| un.split[j].is_some()) {
                    let mut cols = Vec::with_capacity(p.fields.len());
                    for f in &p.fields {
                        let n = format!("{}${}", b.name, f.name);
                        let col_ty = array_of(f.ty.as_deref().cloned().unwrap_or_default());
                        params.push(Binding {
                            name: n.clone(),
                            mult: b.mult,
                            ty: Some(Box::new(col_ty.clone())),
                            span: b.span,
                            ..Binding::default()
                        });
                        cols.push(mk_var(&n, Some(col_ty), b.span));
                        self.column_params
                            .entry(d.name.clone())
                            .or_default()
                            .insert(n);
                    }
                    let e = ColEnv {
                        plan: p_name,
                        cols,
                        whole: None,
                        lin,
                        len_col: lcol,
                    };
                    self.env.insert(b.name.clone(), e.clone());
                    body_env.insert(b.name.clone(), e);
                } else {
                    let mut nb = b.clone();
                    nb.ty = Some(Box::new(p.col_type()));
                    params.push(nb);
                    let whole = mk_var(&b.name, Some(p.col_type()), b.span);
                    let proj_cols: Vec<Term> = (0..p.fields.len())
                        .map(|k| p.column(whole.clone(), k, b.span))
                        .collect();
                    let proj = ColEnv {
                        plan: p_name.clone(),
                        cols: proj_cols,
                        whole: Some(whole.clone()),
                        lin: false,
                        len_col: lcol,
                    };
                    self.env.insert(b.name.clone(), proj.clone());
                    if !lin {
                        body_env.insert(b.name.clone(), proj);
                    } else {
                        let mut names = Vec::with_capacity(p.fields.len());
                        let mut cols = Vec::with_capacity(p.fields.len());
                        for f in &p.fields {
                            let n = self.fresh_name();
                            let col_ty = array_of(f.ty.as_deref().cloned().unwrap_or_default());
                            names.push(n.clone());
                            cols.push(mk_var(&n, Some(col_ty), b.span));
                        }
                        body_env.insert(
                            b.name.clone(),
                            ColEnv {
                                plan: p_name.clone(),
                                cols,
                                whole: None,
                                lin: true,
                                len_col: lcol,
                            },
                        );
                        entry.push((p_name, whole, names));
                    }
                }
            }
            d.params = params;
            d.result = d.result.as_deref().map(|t| Box::new(self.conv(t)));
            d.metric = d.metric.as_deref().map(|t| Box::new(self.conv(t)));
            for k in &mut d.contracts {
                k.term = k.term.as_deref().map(|t| Box::new(self.conv(t)));
            }
            self.env = body_env;
            let mut body = self.conv(orig_body);
            for (p_name, whole, names) in entry.into_iter().rev() {
                body = self.plans[&p_name].unpack(whole, &names, body);
            }
            d.body = Some(Box::new(body));
            d.clauses = self.clauses(&d.clauses);
            d
        }

        fn bind(&mut self, pre: &mut Prelude, t: Term, mult: Mult) -> Term {
            if is_atomic(&t) {
                return t;
            }
            let n = self.fresh_name();
            let ty = t.ty.as_deref().cloned();
            let span = t.span;
            pre.steps.push(WrapStep::Let {
                name: n.clone(),
                mult,
                val: t,
            });
            mk_var(&n, ty, span)
        }

        fn whole(&self, e: &ColEnv, span: Span) -> Term {
            if let Some(w) = &e.whole {
                let mut cp = w.clone();
                cp.span = span;
                return cp;
            }
            let cols = e
                .cols
                .iter()
                .map(|x| {
                    let mut y = x.clone();
                    if y.kind == TermKind::Var {
                        y.span = span;
                    }
                    y
                })
                .collect();
            self.plans[&e.plan].build(cols, span)
        }

        fn simple_record(&self, v: &Term, p: &SoaPlan) -> bool {
            if is_atomic(v) {
                return true;
            }
            let (head, args) = term_head(v);
            head == p.ctor && v.kind == TermKind::App && args.iter().all(is_atomic)
        }

        fn fields(&mut self, v: &Term, p: &SoaPlan, pre: &mut Prelude) -> Vec<Term> {
            let (head, args) = term_head(v);
            if head == p.ctor && v.kind == TermKind::App && args.len() == p.fields.len() {
                return args
                    .iter()
                    .map(|a| {
                        let c = self.conv(a);
                        self.bind(pre, c, Mult::Unrestricted)
                    })
                    .collect();
            }
            let cv = self.conv(v);
            let r = self.bind(pre, cv, Mult::Unrestricted);
            (0..p.fields.len())
                .map(|i| p.field(r.clone(), i, v.span))
                .collect()
        }

        fn columns(&mut self, t: &Term, p_name: &str, pre: &mut Prelude) -> (Vec<Term>, bool) {
            if t.kind == TermKind::Var
                && let Some(e) = self.env.get(&t.name)
                && e.plan == p_name
            {
                let cols = e
                    .cols
                    .iter()
                    .map(|x| {
                        let mut y = x.clone();
                        if y.kind == TermKind::Var {
                            y.span = t.span;
                        }
                        y
                    })
                    .collect();
                return (cols, e.lin);
            }
            let p = self.plans[p_name].clone();
            let span = t.span;
            if let Some((name, args)) = array_call(t) {
                if is_set(name)
                    && args.len() == 3
                    && self.plan_of(args[0].ty.as_deref()).as_deref() == Some(p_name)
                {
                    *self.count.entry(p.s_name.clone()).or_insert(0) += 1;
                    let (mut a, lin) = self.columns(&args[0], p_name, pre);
                    if args[0].kind != TermKind::Var
                        && (!is_atomic(&args[1]) || !self.simple_record(&args[2], &p))
                    {
                        for col in &mut a {
                            *col = self.bind(pre, col.clone(), lin_mult(lin));
                        }
                    }
                    let ci = self.conv(&args[1]);
                    let i = self.bind(pre, ci, Mult::Unrestricted);
                    let vs = self.fields(&args[2], &p, pre);
                    let out = p
                        .fields
                        .iter()
                        .enumerate()
                        .map(|(k, f)| {
                            let ft = f.ty.as_deref().cloned().unwrap_or_default();
                            array_builtin(
                                name,
                                Some(array_of(ft.clone())),
                                ft,
                                span,
                                vec![a[k].clone(), i.clone(), vs[k].clone()],
                            )
                        })
                        .collect();
                    return (out, lin);
                }
                if name == "array_new"
                    && args.len() == 2
                    && self.plan_of(t.ty.as_deref()).as_deref() == Some(p_name)
                {
                    *self.count.entry(p.s_name.clone()).or_insert(0) += 1;
                    let cn = self.conv(&args[0]);
                    let n = self.bind(pre, cn, Mult::Unrestricted);
                    let vs = self.fields(&args[1], &p, pre);
                    let out = p
                        .fields
                        .iter()
                        .enumerate()
                        .map(|(k, f)| {
                            let ft = f.ty.as_deref().cloned().unwrap_or_default();
                            array_builtin(
                                "array_new",
                                Some(array_of(ft.clone())),
                                ft,
                                span,
                                vec![n.clone(), vs[k].clone()],
                            )
                        })
                        .collect();
                    return (out, false);
                }
            }
            let v = self.conv(t);
            let mut names = Vec::with_capacity(p.fields.len());
            let mut out = Vec::with_capacity(p.fields.len());
            for f in &p.fields {
                let n = self.fresh_name();
                let col_ty = array_of(f.ty.as_deref().cloned().unwrap_or_default());
                names.push(n.clone());
                out.push(mk_var(&n, Some(col_ty), span));
            }
            pre.steps.push(WrapStep::Unpack {
                plan: p_name.to_string(),
                scrut: v,
                names,
            });
            (out, false)
        }

        fn let_columns(&mut self, t: &Term, p_name: &str) -> Term {
            let x = &t.binds[0];
            let mut pre = Prelude::new();
            let (mut cols, lin) = self.columns(&t.args[0], p_name, &mut pre);
            for col in &mut cols {
                *col = self.bind(&mut pre, col.clone(), lin_mult(lin));
            }
            let saved = self.hide(std::slice::from_ref(&x.name));
            let lcol = len_column(&t.args[1], &x.name, &self.plans[p_name]);
            self.env.insert(
                x.name.clone(),
                ColEnv {
                    plan: p_name.to_string(),
                    cols,
                    whole: None,
                    lin,
                    len_col: lcol,
                },
            );
            let body = self.conv(&t.args[1]);
            self.env.remove(&x.name);
            self.restore(saved);
            pre.wrap(&self.plans, body)
        }

        fn project_get(&mut self, t: &Term) -> Option<Term> {
            let (head, args) = term_head(t);
            if args.len() != 1 {
                return None;
            }
            let plan_names: Vec<String> = self.plans.keys().cloned().collect();
            for p_name in plan_names {
                let p = self.plans[&p_name].clone();
                let Some(j) = p.proj.iter().position(|pr| pr == head) else {
                    continue;
                };
                let (mut name, gargs) = array_call(&args[0])?;
                if !is_get(name)
                    || gargs.len() != 2
                    || self.plan_of(gargs[0].ty.as_deref()).as_deref() != Some(p_name.as_str())
                {
                    return None;
                }
                *self.count.entry(p.s_name.clone()).or_insert(0) += 1;
                let mut pre = Prelude::new();
                let (mut a, lin) = self.columns(&gargs[0], &p_name, &mut pre);
                if !is_atomic(&gargs[1]) && gargs[0].kind != TermKind::Var {
                    for col in &mut a {
                        *col = self.bind(&mut pre, col.clone(), lin_mult(lin));
                    }
                }
                let ci = self.conv(&gargs[1]);
                let i = self.bind(&mut pre, ci, Mult::Unrestricted);
                if matches!(name, ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED) {
                    if !lin {
                        name = if name == ARRAY_GET_LAST_UNCHECKED {
                            ARRAY_GET_UNCHECKED
                        } else {
                            "array_get"
                        };
                    }
                    for (k, col) in a.iter().enumerate() {
                        if k != j && lin {
                            let dn = self.fresh_name();
                            pre.steps.push(WrapStep::Drop {
                                name: dn,
                                col: col.clone(),
                            });
                        }
                    }
                }
                let ft = p.fields[j].ty.as_deref().cloned().unwrap_or_default();
                let get = array_builtin(name, Some(ft.clone()), ft, t.span, vec![a[j].clone(), i]);
                return Some(pre.wrap(&self.plans, get));
            }
            None
        }

        fn array_op(&mut self, t: &Term, name: &str, args: &[Term]) -> Option<Term> {
            let span = t.span;
            if name == "array_new" || is_set(name) {
                let p_name = self.plan_of(t.ty.as_deref())?;
                let mut pre = Prelude::new();
                let (cols, _) = self.columns(t, &p_name, &mut pre);
                let built = self.plans[&p_name].build(cols, span);
                return Some(pre.wrap(&self.plans, built));
            }
            if name == "array_len" && args.len() == 1 {
                let p_name = self.plan_of(args[0].ty.as_deref())?;
                let p = self.plans[&p_name].clone();
                *self.count.entry(p.s_name.clone()).or_insert(0) += 1;
                let col_idx = if args[0].kind == TermKind::Var {
                    self.env.get(&args[0].name).map_or(0, |e| e.len_col)
                } else {
                    0
                };
                let mut pre = Prelude::new();
                let (mut cols, lin) = self.columns(&args[0], &p_name, &mut pre);
                if args[0].kind != TermKind::Var {
                    for (k, col) in cols.iter_mut().enumerate() {
                        if k != col_idx {
                            *col = self.bind(&mut pre, col.clone(), lin_mult(lin));
                        }
                    }
                }
                let ft = p.fields[col_idx].ty.as_deref().cloned().unwrap_or_default();
                let len_t = array_builtin(
                    "array_len",
                    t.ty.as_deref().cloned(),
                    ft,
                    span,
                    vec![cols[col_idx].clone()],
                );
                return Some(pre.wrap(&self.plans, len_t));
            }
            if is_get(name) && args.len() == 2 {
                let p_name = self.plan_of(args[0].ty.as_deref())?;
                let p = self.plans[&p_name].clone();
                *self.count.entry(p.s_name.clone()).or_insert(0) += 1;
                let mut pre = Prelude::new();
                let (mut a, lin) = self.columns(&args[0], &p_name, &mut pre);
                if !is_atomic(&args[1]) && args[0].kind != TermKind::Var {
                    for col in &mut a {
                        *col = self.bind(&mut pre, col.clone(), lin_mult(lin));
                    }
                }
                let ci = self.conv(&args[1]);
                let i = self.bind(&mut pre, ci, Mult::Unrestricted);
                let get_name = if matches!(name, ARRAY_GET_LAST | ARRAY_GET_LAST_UNCHECKED) && !lin {
                    if name == ARRAY_GET_LAST_UNCHECKED {
                        ARRAY_GET_UNCHECKED
                    } else {
                        "array_get"
                    }
                } else {
                    name
                };
                let fs: Vec<Term> = p
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(k, f)| {
                        let ft = f.ty.as_deref().cloned().unwrap_or_default();
                        array_builtin(
                            get_name,
                            Some(ft.clone()),
                            ft,
                            span,
                            vec![a[k].clone(), i.clone()],
                        )
                    })
                    .collect();
                let rec = mk_app(
                    mk_var(&p.ctor, None, span),
                    Some(mk_con(&p.s_name)),
                    span,
                    fs,
                );
                return Some(pre.wrap(&self.plans, rec));
            }
            if let Some(p_name) = self.plan_of(t.ty.as_deref()) {
                self.fail(
                    span,
                    format!("{name} on Array {p_name} has no column form"),
                );
            }
            None
        }

        fn call(&mut self, t: &Term, fn_name: &str, args: &[Term]) -> Term {
            let u = self.flat[fn_name].clone();
            let mut pre = Prelude::new();
            let mut out = vec![mk_var(fn_name, None, t.args[0].span)];
            let mut pending: Vec<(usize, usize)> = Vec::new();
            for (j, a) in args.iter().enumerate() {
                let Some(ref p_name) = u.split[j] else {
                    out.push(self.conv(a));
                    pending.push((out.len() - 1, j));
                    continue;
                };
                let mut tmp = Prelude::new();
                let (cols, _) = self.columns(a, p_name, &mut tmp);
                if !tmp.steps.is_empty() {
                    for (at, param_i) in pending.drain(..) {
                        out[at] = self.bind(&mut pre, out[at].clone(), u.params[param_i].mult);
                    }
                    pre.steps.extend(tmp.steps);
                }
                out.extend(cols);
            }
            let app = Term {
                kind: TermKind::App,
                args: out,
                ty: t.ty.as_deref().map(|ty| Box::new(self.conv(ty))),
                effect: t.effect.clone(),
                grade: t.grade.clone(),
                span: t.span,
                ..Term::default()
            };
            pre.wrap(&self.plans, app)
        }

        fn conv(&mut self, t: &Term) -> Term {
            if let Some(p_name) = self.plan_of(Some(t))
                && t.kind == TermKind::Con
            {
                let mut ty = self.plans[&p_name].col_type();
                ty.span = t.span;
                return ty;
            }
            match t.kind {
                TermKind::Var => {
                    if let Some(e) = self.env.get(&t.name).cloned() {
                        return self.whole(&e, t.span);
                    }
                }
                TermKind::Let if t.binds.len() == 1 && t.args.len() == 2 => {
                    if let Some(p_name) = self.plan_of(t.binds[0].ty.as_deref()) {
                        return self.let_columns(t, &p_name);
                    }
                }
                TermKind::App => {
                    if let Some(r) = self.project_get(t) {
                        return r;
                    }
                    if let Some((name, args)) = array_call(t) {
                        let args_owned = args.to_vec();
                        let name_owned = name.to_string();
                        if let Some(r) = self.array_op(t, &name_owned, &args_owned) {
                            return r;
                        }
                    }
                    let (head, args) = term_head(t);
                    if let Some(u) = self.flat.get(head)
                        && args.len() == u.params.len()
                    {
                        let head_owned = head.to_string();
                        let args_owned = args.to_vec();
                        return self.call(t, &head_owned, &args_owned);
                    }
                }
                _ => {}
            }
            let mut n = t.clone();
            n.ty = t.ty.as_deref().map(|ty| Box::new(self.conv(ty)));
            n.binds = self.binds(&t.binds);
            let names: Vec<String> = t.binds.iter().map(|b| b.name.clone()).collect();
            if !t.args.is_empty() {
                let mut new_args = Vec::with_capacity(t.args.len());
                let mut saved: Option<Vec<(String, ColEnv)>> = None;
                for (i, a) in t.args.iter().enumerate() {
                    if i == 0 && t.kind == TermKind::Let {
                        new_args.push(self.conv(a));
                        continue;
                    }
                    if i == 0 || (t.kind == TermKind::Let && i == 1) {
                        saved = Some(self.hide(&names));
                    }
                    new_args.push(self.conv(a));
                }
                if let Some(s) = saved {
                    self.restore(s);
                }
                n.args = new_args;
            }
            if !t.cases.is_empty() {
                let mut new_cases = Vec::with_capacity(t.cases.len());
                for k in &t.cases {
                    let mut nk = k.clone();
                    let mut pnames = Vec::new();
                    if let Some(p) = &k.pattern {
                        pattern_vars_vec(p, &mut pnames);
                    }
                    let saved = self.hide(&pnames);
                    nk.body = k.body.as_deref().map(|b| Box::new(self.conv(b)));
                    self.restore(saved);
                    new_cases.push(nk);
                }
                n.cases = new_cases;
            }
            n
        }

        fn drop_passed_columns(&self, decls: &mut [Decl]) {
            let mut by_name: DetHashMap<String, usize> = det_map();
            for (i, d) in decls.iter().enumerate() {
                by_name.insert(d.name.clone(), i);
            }
            loop {
                let mut changed = false;
                let names: Vec<String> = self.column_params.keys().cloned().collect();
                for name in names {
                    let Some(&idx) = by_name.get(&name) else {
                        continue;
                    };
                    let set = &self.column_params[&name];
                    let mut j = 0usize;
                    while j < decls[idx].params.len() {
                        let b = &decls[idx].params[j];
                        let arity = decls[idx].params.len();
                        if !set.contains(&b.name)
                            || b.mult == Mult::Linear
                            || !passed_only(&decls[idx], j, &b.name)
                            || !atomic_at_calls(decls, &name, j, arity)
                        {
                            j += 1;
                            continue;
                        }
                        decls[idx].params.remove(j);
                        for d in decls.iter_mut() {
                            remove_arg(d, &name, j, arity);
                        }
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
    }

    fn passed_only(d: &Decl, j: usize, param: &str) -> bool {
        fn check(t: &Term, d_name: &str, arity: usize, j: usize, param: &str) -> bool {
            if t.kind == TermKind::Var && t.name == param {
                return false;
            }
            let skip = if t.kind == TermKind::App
                && t.args.len() == arity + 1
                && t.args[0].kind == TermKind::Var
                && t.args[0].name == d_name
                && t.args[j + 1].kind == TermKind::Var
                && t.args[j + 1].name == param
            {
                Some(j + 1)
            } else {
                None
            };
            for (i, a) in t.args.iter().enumerate() {
                if skip == Some(i) {
                    continue;
                }
                if !check(a, d_name, arity, j, param) {
                    return false;
                }
            }
            for k in &t.cases {
                if let Some(body) = k.body.as_deref()
                    && !check(body, d_name, arity, j, param)
                {
                    return false;
                }
            }
            for b in &t.binds {
                if let Some(ty) = b.ty.as_deref()
                    && !check(ty, d_name, arity, j, param)
                {
                    return false;
                }
            }
            true
        }
        let arity = d.params.len();
        for t in [d.body.as_deref(), d.metric.as_deref(), d.result.as_deref()]
            .into_iter()
            .flatten()
        {
            if !check(t, &d.name, arity, j, param) {
                return false;
            }
        }
        for b in &d.params {
            if let Some(ty) = b.ty.as_deref()
                && !check(ty, &d.name, arity, j, param)
            {
                return false;
            }
        }
        for k in &d.contracts {
            if let Some(t) = k.term.as_deref()
                && !check(t, &d.name, arity, j, param)
            {
                return false;
            }
        }
        true
    }

    fn atomic_at_calls(decls: &[Decl], fn_name: &str, j: usize, arity: usize) -> bool {
        for d in decls {
            for t in [d.body.as_deref(), d.metric.as_deref()].into_iter().flatten() {
                let mut ok = true;
                walk_term_bool(t, &mut |x| {
                    if x.kind == TermKind::App
                        && x.args.len() == arity + 1
                        && x.args[0].kind == TermKind::Var
                        && x.args[0].name == fn_name
                        && !is_atomic(&x.args[j + 1])
                    {
                        ok = false;
                    }
                    ok
                });
                if !ok {
                    return false;
                }
            }
        }
        true
    }

    fn remove_arg(d: &mut Decl, fn_name: &str, j: usize, arity: usize) {
        fn rw(t: &Term, fn_name: &str, j: usize, arity: usize) -> Term {
            let mut out = t.clone();
            if out.kind == TermKind::App
                && out.args.len() == arity + 1
                && out.args[0].kind == TermKind::Var
                && out.args[0].name == fn_name
            {
                out.args.remove(j + 1);
            }
            for a in &mut out.args {
                *a = rw(a, fn_name, j, arity);
            }
            for k in &mut out.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(rw(body, fn_name, j, arity)));
                }
            }
            out
        }
        if let Some(body) = d.body.as_deref() {
            d.body = Some(Box::new(rw(body, fn_name, j, arity)));
        }
        if let Some(metric) = d.metric.as_deref() {
            d.metric = Some(Box::new(rw(metric, fn_name, j, arity)));
        }
    }

    pub fn aos_to_soa(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut plans = det_map();
        let mut order = Vec::new();
        for d in &v.data.decls {
            let Some(args) = d.attr_args("layout") else {
                continue;
            };
            if args.first().map(String::as_str) != Some("soa") {
                continue;
            }
            let p = plan_soa(v, d)?;
            plans.insert(d.name.clone(), p);
            order.push(d.name.clone());
        }
        if plans.is_empty() {
            return Ok(None);
        }
        let mut c = SoaConv {
            plans,
            flat: det_map(),
            env: det_map(),
            column_params: det_map(),
            count: det_map(),
            fresh: 0,
            err: None,
        };
        c.flat = c.compute_unpackable(&v.data);
        let mut out = (*v.data).clone();
        out.decls = Vec::with_capacity(v.data.decls.len() + c.plans.len() * 4);
        for orig in &v.data.decls {
            let d = c.decl(orig.clone());
            if let Some(e) = c.err {
                return Err(e);
            }
            let orig_name = orig.name.clone();
            out.decls.push(d);
            if let Some(p) = c.plans.get(&orig_name) {
                out.decls.extend(p.decls(v));
            }
        }
        c.drop_passed_columns(&mut out.decls);
        let mut cols = Vec::with_capacity(order.len());
        for name in &order {
            let p = &c.plans[name];
            let fs: Vec<String> = p.fields.iter().map(|f| f.name.clone()).collect();
            let mut unpacked = BTreeMap::<String, Vec<String>>::new();
            for d in &out.decls {
                if let Some(f) = c.flat.get(&d.name)
                    && f.split.iter().any(|sp| sp.as_deref() == Some(name.as_str()))
                {
                    let mut kept_cols = Vec::new();
                    for b in &d.params {
                        if c.column_params
                            .get(&d.name)
                            .is_some_and(|s| s.contains(&b.name))
                        {
                            kept_cols.push(b.name.clone());
                        }
                    }
                    unpacked.insert(d.name.clone(), kept_cols);
                }
            }
            cols.push(json!({
                "Structure": name,
                "Type": p.cols,
                "Fields": fs,
                "Rewrites": c.count.get(name).copied().unwrap_or(0),
                "Unpacked": unpacked,
            }));
        }
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(cols)),
            out,
        )))
    }

    // --- 3c. tagged-repr ---

    const SENTINEL_CANDIDATES: &[i64] = &[0, -1, i64::MIN, i64::MAX];

    fn field_count(mut ty: Option<&Term>) -> usize {
        let mut n = 0usize;
        while let Some(t) = ty {
            if t.kind != TermKind::Pi || t.binds.is_empty() || t.args.is_empty() {
                break;
            }
            if t.binds[0].mult != Mult::Erased {
                n += 1;
            }
            ty = t.args.first();
        }
        n
    }

    fn sentinel_shape(d: &Decl) -> bool {
        d.ctors.len() == 2
            && field_count(d.ctors[0].ty.as_deref()) + field_count(d.ctors[1].ty.as_deref()) == 1
    }

    pub fn tagged_repr(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let oracle = searching_oracle();
        let mut out: Option<ModuleData> = None;
        let mut chosen = Vec::new();
        for (i, d) in v.data.decls.iter().enumerate() {
            let Some(args) = d.attr_args("layout") else {
                continue;
            };
            if args.first().map(String::as_str) != Some("tagged") || d.has_attr("repr") {
                continue;
            }
            let mut candidates = Vec::new();
            if sentinel_shape(d) {
                for &n in SENTINEL_CANDIDATES {
                    candidates.push(hi_core::attributes::format_attr(
                        "repr",
                        &["sentinel".to_string(), n.to_string()],
                    ));
                }
            }
            candidates.push(hi_core::attributes::format_attr(
                "repr",
                &["packed".to_string(), "64".to_string()],
            ));
            let mut last_err: Option<KernelError> = None;
            let mut picked = String::new();
            for cand in candidates {
                let mut trial = d.clone();
                trial.attributes.push(cand.clone());
                match hi_kernel::data_term::repr_of(&trial, &oracle) {
                    Ok(_) => {
                        picked = cand;
                        break;
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            if picked.is_empty() {
                let err_str = last_err.map_or_else(String::new, |e| e.to_string());
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!(
                        "{}: no word representation is provable from the refinements: {err_str}",
                        d.name
                    ),
                )
                .into());
            }
            let md = out.get_or_insert_with(|| (*v.data).clone());
            md.decls[i].attributes.push(picked.clone());
            chosen.push(json!({ "Type": d.name, "Repr": picked }));
        }
        let Some(md) = out else {
            return Ok(None);
        };
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(chosen)),
            md,
        )))
    }

    // --- 3d. prefetch-place ---

    const MISS_LATENCY: i64 = 300;
    const MAX_AHEAD_BYTES: i64 = 32 << 10;
    const MIN_DISTANCE: i64 = 4;
    const MAX_DISTANCE: i64 = 64;
    const ISSUE_CYCLES: i64 = 1;
    const LOOP_OVERHEAD_OP: i64 = 3;

    struct LoopInfo {
        decl: String,
        stride: DetHashMap<String, i64>,
        invariant: DetHashSet<String>,
        cost: i64,
    }

    struct IndexShape {
        iv: String,
        stride: i64,
        indirect: bool,
    }

    fn int_literal(t: &Term) -> Option<i64> {
        if t.kind == TermKind::Lit && matches!(t.name.as_str(), "int" | "nat") {
            t.text.trim().parse::<i64>().ok().or(Some(t.value as i64))
        } else {
            None
        }
    }

    fn affine_step(t: &Term, x: &str) -> Option<i64> {
        if t.kind != TermKind::Prim
            || t.args.len() != 2
            || t.args[0].kind != TermKind::Var
            || t.args[0].name != x
        {
            return None;
        }
        let c = int_literal(&t.args[1])?;
        match t.name.as_str() {
            "+" | "+%" => Some(c),
            "-" | "-%" => Some(-c),
            _ => None,
        }
    }

    fn analyse_loop(d: &Decl) -> Result<LoopInfo, DomainError> {
        let mut bound = det_set();
        let mut calls: Vec<Vec<Term>> = Vec::new();
        let mut ops = 0i64;
        if let Some(body) = d.body.as_deref() {
            walk_term_bool(body, &mut |t| {
                if matches!(
                    t.kind,
                    TermKind::App | TermKind::Prim | TermKind::If | TermKind::Match
                ) {
                    ops += 1;
                }
                for b in &t.binds {
                    bound.insert(b.name.clone());
                }
                for c in &t.cases {
                    if let Some(p) = &c.pattern {
                        let mut pvars = Vec::new();
                        pattern_vars_vec(p, &mut pvars);
                        bound.extend(pvars);
                    }
                }
                let (name, args) = term_head(t);
                if name == d.name && t.kind == TermKind::App {
                    calls.push(args.to_vec());
                }
                true
            });
        }
        if calls.is_empty() {
            return Err(diagnostic(
                DIAG_CODE,
                d.span,
                format!(
                    "{}: @[prefetch] needs a loop: the function never calls itself",
                    d.name
                ),
            )
            .into());
        }
        let mut stride = det_map();
        let mut invariant = det_set();
        for (k, p) in d.params.iter().enumerate() {
            if bound.contains(&p.name) {
                continue;
            }
            let mut step = 0i64;
            let mut inv = true;
            for args in &calls {
                if args.len() != d.params.len() {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!(
                            "{}: a self-call passes {} arguments, not {}",
                            d.name,
                            args.len(),
                            d.params.len()
                        ),
                    )
                    .into());
                }
                let a = &args[k];
                if a.kind == TermKind::Var && a.name == p.name {
                    step = -(1i64 << 62);
                    continue;
                }
                inv = false;
                let Some(s) = affine_step(a, &p.name) else {
                    step = -(1i64 << 62);
                    continue;
                };
                if step != 0 && step != s {
                    step = -(1i64 << 62);
                    continue;
                }
                step = s;
            }
            if inv {
                invariant.insert(p.name.clone());
            } else if step != -(1i64 << 62) && step != 0 {
                stride.insert(p.name.clone(), step);
            }
        }
        if stride.is_empty() {
            return Err(diagnostic(
                DIAG_CODE,
                d.span,
                format!(
                    "{}: @[prefetch] needs an induction variable: a parameter every self-call advances by a constant",
                    d.name
                ),
            )
            .into());
        }
        Ok(LoopInfo {
            decl: d.name.clone(),
            stride,
            invariant,
            cost: ops * ISSUE_CYCLES + LOOP_OVERHEAD_OP,
        })
    }

    fn array_elem_arg(t: &Term) -> Term {
        if t.args.len() > 1 && t.args[1].is_type() {
            t.args[1].clone()
        } else {
            mk_con("Int")
        }
    }

    fn wrapping_prim(op: &str, a: Term, b: Term) -> Term {
        let span = a.span;
        Term {
            kind: TermKind::Prim,
            name: op.to_string(),
            args: vec![a, b],
            ty: Some(Box::new(mk_con("Int"))),
            span,
            ..Term::default()
        }
    }

    fn compare_prim(op: &str, a: Term, b: Term) -> Term {
        let span = a.span;
        Term {
            kind: TermKind::Prim,
            name: op.to_string(),
            args: vec![a, b],
            ty: Some(Box::new(mk_con("Bool"))),
            span,
            ..Term::default()
        }
    }

    impl LoopInfo {
        fn is_array_len(&self, t: &Term) -> bool {
            array_call(t).is_some_and(|(name, args)| {
                name == "array_len"
                    && args.len() == 1
                    && args[0].kind == TermKind::Var
                    && self.invariant.contains(&args[0].name)
            })
        }

        fn classify_index(&self, t: &Term) -> Option<IndexShape> {
            let mut ix = IndexShape {
                iv: String::new(),
                stride: 0,
                indirect: false,
            };
            let mut ok = true;
            fn visit(lp: &LoopInfo, t: &Term, ix: &mut IndexShape, ok: &mut bool) {
                if !*ok {
                    return;
                }
                match t.kind {
                    TermKind::Lit => {
                        if int_literal(t).is_none() {
                            *ok = false;
                        }
                    }
                    TermKind::Var => {
                        if let Some(&s) = lp.stride.get(&t.name) {
                            if !ix.iv.is_empty() && ix.iv != t.name {
                                *ok = false;
                            }
                            ix.iv = t.name.clone();
                            ix.stride = s;
                        } else if !lp.invariant.contains(&t.name) {
                            *ok = false;
                        }
                    }
                    TermKind::Prim if t.args.len() == 2 => {
                        match t.name.as_str() {
                            "+" | "-" | "*" | "+%" | "-%" | "*%" => {}
                            "%" | "/" => {
                                let d = &t.args[1];
                                let inv_var =
                                    d.kind == TermKind::Var && lp.invariant.contains(&d.name);
                                let pos_lit = int_literal(d).is_some_and(|c| c > 0);
                                if !inv_var && !lp.is_array_len(d) && !pos_lit {
                                    *ok = false;
                                    return;
                                }
                            }
                            _ => {
                                *ok = false;
                                return;
                            }
                        }
                        visit(lp, &t.args[0], ix, ok);
                        visit(lp, &t.args[1], ix, ok);
                    }
                    TermKind::App => {
                        if let Some((name, args)) = array_call(t)
                            && matches!(name, "array_get" | ARRAY_GET_UNCHECKED)
                            && args.len() == 2
                            && args[0].kind == TermKind::Var
                            && lp.invariant.contains(&args[0].name)
                        {
                            ix.indirect = true;
                            visit(lp, &args[1], ix, ok);
                        } else if !lp.is_array_len(t) {
                            *ok = false;
                        }
                    }
                    _ => *ok = false,
                }
            }
            visit(self, t, &mut ix, &mut ok);
            (ok && !ix.iv.is_empty()).then_some(ix)
        }

        fn ahead(&self, t: &Term, iv: &str, delta: i64) -> Term {
            rewrite_deep(
                t,
                &mut |mut n| {
                    if n.kind == TermKind::Var && n.name == iv {
                        let span = n.span;
                        return wrapping_prim("+%", n, mk_int(delta, span));
                    }
                    if n.kind == TermKind::Prim && matches!(n.name.as_str(), "+" | "-" | "*") {
                        n.name.push('%');
                        n.ty = Some(Box::new(mk_con("Int")));
                    }
                    n
                },
                &mut |p| p.clone(),
            )
        }

        fn guard(&self, t: &Term, span: Span) -> Option<Term> {
            let mut conds = Vec::new();
            walk_term_bool(t, &mut |n| {
                if let Some((name, args)) = array_call(n)
                    && matches!(name, "array_get" | ARRAY_GET_UNCHECKED)
                    && args.len() == 2
                {
                    let length = array_builtin(
                        "array_len",
                        Some(mk_con("Int")),
                        array_elem_arg(n),
                        span,
                        vec![args[0].clone()],
                    );
                    conds.push(compare_prim("≤", mk_int(0, span), args[1].clone()));
                    conds.push(compare_prim("<", args[1].clone(), length));
                }
                if n.kind == TermKind::Prim
                    && matches!(n.name.as_str(), "%" | "/")
                    && n.args.len() == 2
                    && !int_literal(&n.args[1]).is_some_and(|c| c > 0)
                {
                    conds.push(compare_prim("<", mk_int(0, span), n.args[1].clone()));
                }
                true
            });
            let mut g = conds.pop()?;
            for c in conds.into_iter().rev() {
                g = Term {
                    kind: TermKind::If,
                    args: vec![c, g, mk_bool(false, span)],
                    ty: Some(Box::new(mk_con("Bool"))),
                    span,
                    ..Term::default()
                };
            }
            Some(g)
        }

        fn place(&self, body: &Term, fixed: i64) -> (Term, bool, Vec<JsonValue>) {
            let mut recs = Vec::new();
            let mut seen = det_set();
            let (out, changed) = rewrite_topdown(body, &mut |t| {
                let (name, args) = array_call(t)?;
                if !matches!(name, "array_get" | ARRAY_GET_UNCHECKED) || args.len() != 2 {
                    return None;
                }
                let (arr, idx) = (&args[0], &args[1]);
                if arr.kind != TermKind::Var || !self.invariant.contains(&arr.name) {
                    return None;
                }
                let ix = self.classify_index(idx)?;
                let key = format!("{}[{idx}]", arr.name);
                if !seen.insert(key) {
                    return None;
                }
                let kind = if ix.indirect { "indirect" } else { "strided" };
                if !ix.indirect && ix.stride.abs() < LINE_WORDS as i64 {
                    recs.push(json!({
                        "Decl": self.decl,
                        "Array": arr.name,
                        "Kind": kind,
                        "Stride": ix.stride,
                        "Distance": 0,
                        "IterationCost": self.cost,
                        "Declined": format!("stride {} stays within a cache line: the hardware prefetcher streams it", ix.stride),
                    }));
                    return None;
                }
                let dist = if fixed != 0 {
                    fixed
                } else {
                    let base = ((MISS_LATENCY + self.cost - 1) / self.cost)
                        .clamp(MIN_DISTANCE, MAX_DISTANCE);
                    if ix.indirect {
                        base
                    } else {
                        base.min(MAX_AHEAD_BYTES / (ix.stride.abs() * 8)).max(1)
                    }
                };
                recs.push(json!({
                    "Decl": self.decl,
                    "Array": arr.name,
                    "Kind": kind,
                    "Stride": ix.stride,
                    "Distance": dist,
                    "IterationCost": self.cost,
                    "Declined": "",
                }));
                let ahead = self.ahead(idx, &ix.iv, ix.stride * dist);
                let mut pf = array_builtin(
                    "array_prefetch",
                    Some(mk_con("Unit")),
                    array_elem_arg(t),
                    t.span,
                    vec![arr.clone(), ahead.clone()],
                );
                if let Some(guard) = self.guard(&ahead, idx.span) {
                    pf = Term {
                        kind: TermKind::If,
                        args: vec![
                            guard,
                            pf,
                            Term {
                                kind: TermKind::Unit,
                                ty: Some(Box::new(mk_con("Unit"))),
                                span: t.span,
                                ..Term::default()
                            },
                        ],
                        ty: Some(Box::new(mk_con("Unit"))),
                        span: t.span,
                        ..Term::default()
                    };
                }
                Some(mk_let(&format!("prefetch${}", recs.len()), pf, t.clone()))
            });
            (out, changed, recs)
        }
    }

    pub fn prefetch_place(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut report = Vec::new();
        let mut out: Option<ModuleData> = None;
        for (i, d) in v.data.decls.iter().enumerate() {
            let Some(args) = d.attr_args("prefetch") else {
                continue;
            };
            let mut fixed = 0i64;
            if args.len() == 1 {
                let n = args[0].parse::<i64>().unwrap_or(-1);
                if !(1..=1024).contains(&n) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!(
                            "{}: @[prefetch(d)] takes a distance 1 ≤ d ≤ 1024, not {:?}",
                            d.name, args[0]
                        ),
                    )
                    .into());
                }
                fixed = n;
            }
            if (!matches!(d.kind.as_str(), "fn" | "def")) || d.body.is_none() || d.params.is_empty()
            {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: @[prefetch] applies to loop functions", d.name),
                )
                .into());
            }
            let lp = analyse_loop(d)?;
            let (body, changed, recs) = lp.place(d.body.as_deref().unwrap(), fixed);
            report.extend(recs);
            if changed {
                let md = out.get_or_insert_with(|| (*v.data).clone());
                md.decls[i].body = Some(Box::new(body));
            }
        }
        let Some(md) = out else {
            return Ok(None);
        };
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(report)),
            md,
        )))
    }

    // --- 3e. numa-place ---

    const MAX_NODE: i64 = 63;

    fn numa_bind_term(node: i64, bytes: i64, span: Span) -> Term {
        let mut t = mk_app(
            mk_var("numa_bind", None, span),
            Some(mk_con("Unit")),
            span,
            vec![mk_int(node, span), mk_int(bytes, span)],
        );
        t.effect = Row::single("alloc");
        t
    }

    pub fn numa_place(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut report = Vec::new();
        let mut out: Option<ModuleData> = None;
        for (i, d) in v.data.decls.iter().enumerate() {
            let Some(args) = d.attr_args("numa") else {
                continue;
            };
            let raw = args.first().map(String::as_str).unwrap_or("");
            let node = raw.parse::<i64>().unwrap_or(-1);
            if !(0..=MAX_NODE).contains(&node) {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!(
                        "{}: NUMA node {raw:?} is not a node number 0–{MAX_NODE}",
                        d.name
                    ),
                )
                .into());
            }
            if d.kind != "fn" || d.body.is_none() {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: @[numa(node)] applies to functions", d.name),
                )
                .into());
            }
            let mut ferr: Option<DomainError> = None;
            let mut place = |scope: &str, body: &Term| -> Term {
                match linmem_dom::term_bytes(v, body) {
                    Err(e) => {
                        ferr = Some(e);
                        body.clone()
                    }
                    Ok((linmem_dom::UNBOUNDED, why)) => {
                        ferr = Some(
                            diagnostic(
                                DIAG_CODE,
                                body.span,
                                format!(
                                    "{}: the {scope} placed on node {node} has no static footprint ({why})",
                                    d.name
                                ),
                            )
                            .into(),
                        );
                        body.clone()
                    }
                    Ok((bytes, _)) => {
                        report.push(json!({
                            "Decl": d.name,
                            "Node": node,
                            "Scope": scope,
                            "Bytes": bytes,
                        }));
                        if bytes == 0 {
                            body.clone()
                        } else {
                            mk_let(
                                &format!("numa${}", report.len()),
                                numa_bind_term(node, bytes, body.span),
                                body.clone(),
                            )
                        }
                    }
                }
            };
            let orig_body = d.body.as_deref().unwrap();
            let mut regions = false;
            let (mut body, _) = rewrite_topdown(orig_body, &mut |t| {
                if t.kind != TermKind::NewRegion || t.args.len() != 1 {
                    return None;
                }
                regions = true;
                let mut r = t.clone();
                r.args[0] = place("region", &t.args[0]);
                Some(r)
            });
            if !regions {
                body = place("call", orig_body);
            }
            if let Some(e) = ferr {
                return Err(e);
            }
            let md = out.get_or_insert_with(|| (*v.data).clone());
            md.decls[i].body = Some(Box::new(body));
        }
        let Some(md) = out else {
            return Ok(None);
        };
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(report)),
            md,
        )))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::datalayout",
        subject: "declaration with a layout, prefetch or numa attribute for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "field-hotness", class: DomainClass::Transform, run: field_hotness },
            DomainPassSpec { name: "aos-to-soa", class: DomainClass::Transform, run: aos_to_soa },
            DomainPassSpec { name: "tagged-repr", class: DomainClass::Transform, run: tagged_repr },
            DomainPassSpec { name: "prefetch-place", class: DomainClass::Transform, run: prefetch_place },
            DomainPassSpec { name: "numa-place", class: DomainClass::Transform, run: numa_place },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 7. `netio` domain table (2 Transform passes: `zero-copy-lower`, `poll-vs-intr`)
// ===========================================================================

mod netio_dom {
    use super::*;

    const DIAG_CODE: &str = "domain-netio";

    fn std_writer(name: &str) -> Option<(i64, bool)> {
        match name {
            "std::io::print" => Some((1, false)),
            "std::io::println" => Some((1, true)),
            "std::io::eprint" => Some((2, false)),
            "std::io::eprintln" => Some((2, true)),
            _ => None,
        }
    }

    fn io_write_template(v: &DomainView) -> Option<Term> {
        let mut found = None;
        for name in [
            "std::io::print",
            "std::io::println",
            "std::io::eprint",
            "std::io::eprintln",
        ] {
            let Some(d) = v.decl(name) else {
                continue;
            };
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            walk_term_bool(body, &mut |t| {
                if found.is_none()
                    && t.kind == TermKind::Perform
                    && t.name == "Io.write"
                    && t.args.len() == 2
                    && t.args[1].kind == TermKind::Lit
                    && t.args[1].text == "\n"
                {
                    found = Some(t.clone());
                }
                found.is_none()
            });
            if found.is_some() {
                break;
            }
        }
        found
    }

    fn is_concat(t: &Term) -> bool {
        let (head, args) = term_head(t);
        head == "string_concat" && t.kind == TermKind::App && args.len() == 2
    }

    fn concat_leaves(t: &Term, out: &mut Vec<Term>) {
        if is_concat(t) {
            concat_leaves(&t.args[1], out);
            concat_leaves(&t.args[2], out);
        } else {
            out.push(t.clone());
        }
    }

    fn is_string_type(t: &Term) -> bool {
        t.kind == TermKind::Con && t.name == "String"
    }

    pub fn zero_copy_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let template = io_write_template(v);
        let mut gathers = Vec::new();
        let mut fresh = 0usize;
        let mut out = (*v.data).clone();
        let mut total_rewrites = 0usize;

        fn rewrite_zc(
            t: &Term,
            decl_name: &str,
            template: Option<&Term>,
            fresh: &mut usize,
            gathers: &mut Vec<JsonValue>,
            count: &mut usize,
        ) -> Term {
            let next_name = |f: &mut usize| {
                *f += 1;
                format!("zc${}", *f)
            };
            enum WriteKind {
                Perform { tmpl: Term, fd: Box<Term> },
                Std { tmpl: Term, fd: i64, nl: bool },
            }
            let matched = if t.kind == TermKind::Perform
                && t.name == "Io.write"
                && t.args.len() == 2
                && is_concat(&t.args[1])
            {
                let fd = &t.args[0];
                if !matches!(fd.kind, TermKind::Var | TermKind::Lit) {
                    let n = next_name(fresh);
                    let fd_rw = rewrite_zc(fd, decl_name, template, fresh, gathers, count);
                    let fdv = mk_var(&n, fd.ty.as_deref().cloned(), fd.span);
                    let mut inner = t.clone();
                    inner.args[0] = fdv;
                    let body = rewrite_zc(&inner, decl_name, template, fresh, gathers, count);
                    return mk_let(&n, fd_rw, body);
                }
                Some((
                    t.args[1].clone(),
                    WriteKind::Perform {
                        tmpl: t.clone(),
                        fd: Box::new(fd.clone()),
                    },
                ))
            } else if t.kind == TermKind::App
                && let Some(tmpl) = template
                && let (head, args) = term_head(t)
                && let Some((fd, nl)) = std_writer(head)
                && args.len() == 3
                && is_concat(&args[2])
                && is_string_type(&args[0])
            {
                Some((
                    args[2].clone(),
                    WriteKind::Std {
                        tmpl: tmpl.clone(),
                        fd,
                        nl,
                    },
                ))
            } else {
                None
            };

            if let Some((payload, kind)) = matched {
                let mut parts = Vec::new();
                concat_leaves(&payload, &mut parts);
                let mut names = Vec::with_capacity(parts.len());
                for p in &mut parts {
                    *p = rewrite_zc(p, decl_name, template, fresh, gathers, count);
                    names.push(next_name(fresh));
                }
                let write_part = |part: Term, last: bool, f: &mut usize| -> Term {
                    match &kind {
                        WriteKind::Perform { tmpl, fd } => {
                            let mut w = tmpl.clone();
                            w.args = vec![(**fd).clone(), part];
                            w
                        }
                        WriteKind::Std { tmpl, fd, nl } => {
                            let mk_perf = |p_arg: Term| {
                                let mut p = tmpl.clone();
                                p.args = vec![mk_int(*fd, t.span), p_arg];
                                p.span = t.span;
                                p
                            };
                            if !last || !*nl {
                                mk_perf(part)
                            } else {
                                let mut nl_lit = tmpl.args[1].clone();
                                nl_lit.span = t.span;
                                *f += 1;
                                mk_let(&format!("zc${}", *f), mk_perf(part), mk_perf(nl_lit))
                            }
                        }
                    }
                };
                let last_idx = parts.len() - 1;
                let mut body = write_part(
                    mk_var(&names[last_idx], parts[last_idx].ty.as_deref().cloned(), t.span),
                    true,
                    fresh,
                );
                for i in (0..last_idx).rev() {
                    let w = write_part(
                        mk_var(&names[i], parts[i].ty.as_deref().cloned(), t.span),
                        false,
                        fresh,
                    );
                    let ln = next_name(fresh);
                    body = mk_let(&ln, w, body);
                }
                for i in (0..parts.len()).rev() {
                    body = mk_let(&names[i], parts[i].clone(), body);
                }
                body.ty = t.ty.clone();
                gathers.push(json!({ "Decl": decl_name, "Parts": parts.len() }));
                *count += 1;
                return body;
            }

            let mut cur = t.clone();
            for a in &mut cur.args {
                *a = rewrite_zc(a, decl_name, template, fresh, gathers, count);
            }
            for c in &mut cur.cases {
                if let Some(body) = c.body.as_deref() {
                    c.body = Some(Box::new(rewrite_zc(
                        body, decl_name, template, fresh, gathers, count,
                    )));
                }
            }
            cur
        }

        for d in &mut out.decls {
            if d.name.contains("::") {
                continue;
            }
            if let Some(body) = d.body.as_deref() {
                let d_name = d.name.clone();
                let rewritten = rewrite_zc(
                    body,
                    &d_name,
                    template.as_ref(),
                    &mut fresh,
                    &mut gathers,
                    &mut total_rewrites,
                );
                d.body = Some(Box::new(rewritten));
            }
        }
        if total_rewrites == 0 {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(gathers)),
            out,
        )))
    }

    fn is_std_reader(name: &str) -> bool {
        matches!(name, "std::io::readStdin" | "std::io::readAllStdin")
    }

    fn poll_row() -> Row {
        Row::single("Io.poll")
    }

    fn io_poll(fd: Term, span: Span) -> Term {
        Term {
            kind: TermKind::Perform,
            name: "Io.poll".to_string(),
            args: vec![fd],
            ty: Some(Box::new(mk_con("Unit"))),
            effect: poll_row(),
            span,
            ..Term::default()
        }
    }

    fn wrap_poll_let(name: &str, value: Term, body: Term, t: &Term) -> Term {
        let mut l = mk_let(name, value.clone(), body.clone());
        l.ty = t.ty.clone();
        l.effect = union_row(&value.effect, &body.effect);
        l
    }

    fn add_poll_label(t: &Term, changed: &DetHashSet<String>) -> Term {
        fn reaches(n: &Term, changed: &DetHashSet<String>) -> bool {
            if n.kind == TermKind::Perform && n.name == "Io.poll" {
                return true;
            }
            if n.kind == TermKind::Var && changed.contains(&n.name) {
                return true;
            }
            if matches!(n.kind, TermKind::Pi | TermKind::Type | TermKind::Prop) {
                return false;
            }
            for a in &n.args {
                if reaches(a, changed) {
                    return true;
                }
            }
            for c in &n.cases {
                if let Some(body) = c.body.as_deref()
                    && reaches(body, changed)
                {
                    return true;
                }
            }
            false
        }
        let prow = poll_row();
        rewrite_deep(
            t,
            &mut |mut n| {
                if !n.effect.labels.is_empty()
                    && n.kind != TermKind::Perform
                    && n.kind != TermKind::Pi
                    && reaches(&n, changed)
                {
                    n.effect = union_row(&n.effect, &prow);
                }
                n
            },
            &mut |p| p.clone(),
        )
    }

    pub fn poll_vs_intr(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut report = Vec::new();
        let mut out: Option<ModuleData> = None;
        let mut changed = det_set();

        for (i, d) in v.data.decls.iter().enumerate() {
            if !d.has_attr("poll") {
                continue;
            }
            if d.kind != "fn" || d.body.is_none() {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: @[poll] applies to functions", d.name),
                )
                .into());
            }
            let mut fresh = 0usize;
            let mut rw_count = 0usize;
            fn rw_poll(
                t: &Term,
                decl_name: &str,
                fresh: &mut usize,
                report: &mut Vec<JsonValue>,
                rw_count: &mut usize,
            ) -> Term {
                let matched = if t.kind == TermKind::Perform
                    && ((t.name == "Io.read" && t.args.len() == 2)
                        || (t.name == "Io.readAll" && t.args.len() == 1))
                {
                    Some((t.args[0].clone(), t.name.clone()))
                } else if t.kind == TermKind::App
                    && let (head, _) = term_head(t)
                    && is_std_reader(head)
                {
                    Some((mk_int(0, t.span), head.to_string()))
                } else if t.kind == TermKind::Var && t.name == "std::io::readAllStdin" {
                    Some((mk_int(0, t.span), t.name.clone()))
                } else {
                    None
                };
                if let Some((fd, read_name)) = matched {
                    report.push(json!({ "Decl": decl_name, "Read": read_name }));
                    *rw_count += 1;
                    let mut r = t.clone();
                    r.args = t
                        .args
                        .iter()
                        .map(|a| rw_poll(a, decl_name, fresh, report, rw_count))
                        .collect();
                    *fresh += 1;
                    let f_id = *fresh;
                    if !matches!(fd.kind, TermKind::Var | TermKind::Lit) {
                        let n = format!("poll$fd{f_id}");
                        let value = r.args[0].clone();
                        r.args[0] = mk_var(&n, fd.ty.as_deref().cloned(), fd.span);
                        let p_term = wrap_poll_let(
                            &format!("poll${f_id}"),
                            io_poll(r.args[0].clone(), t.span),
                            r,
                            t,
                        );
                        return wrap_poll_let(&n, value, p_term, t);
                    }
                    return wrap_poll_let(&format!("poll${f_id}"), io_poll(fd, t.span), r, t);
                }
                let mut cur = t.clone();
                for a in &mut cur.args {
                    *a = rw_poll(a, decl_name, fresh, report, rw_count);
                }
                for c in &mut cur.cases {
                    if let Some(body) = c.body.as_deref() {
                        c.body = Some(Box::new(rw_poll(
                            body, decl_name, fresh, report, rw_count,
                        )));
                    }
                }
                cur
            }

            let body = rw_poll(
                d.body.as_deref().unwrap(),
                &d.name,
                &mut fresh,
                &mut report,
                &mut rw_count,
            );
            if rw_count == 0 {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: @[poll] marks a function that reads nothing", d.name),
                )
                .into());
            }
            let md = out.get_or_insert_with(|| (*v.data).clone());
            let empty = det_set();
            md.decls[i].body = Some(Box::new(add_poll_label(&body, &empty)));
            md.decls[i].effect = union_row(&md.decls[i].effect, &poll_row());
            changed.insert(d.name.clone());
        }

        let Some(mut md) = out else {
            return Ok(None);
        };
        let prow = poll_row();
        loop {
            let mut grew = false;
            for d in &mut md.decls {
                if changed.contains(&d.name) {
                    continue;
                }
                let Some(body) = d.body.as_deref() else {
                    continue;
                };
                let mut calls = false;
                walk_term_bool(body, &mut |t| {
                    if t.kind == TermKind::Var && changed.contains(&t.name) {
                        calls = true;
                    }
                    !calls
                });
                if calls {
                    d.effect = union_row(&d.effect, &prow);
                    d.body = Some(Box::new(add_poll_label(body, &changed)));
                    changed.insert(d.name.clone());
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        Ok(Some(DomainOutcome::transform(
            json_to_cbor(&JsonValue::Array(report)),
            md,
        )))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::netio",
        subject: "write of a concatenated buffer or @[poll] read for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "zero-copy-lower", class: DomainClass::Transform, run: zero_copy_lower },
            DomainPassSpec { name: "poll-vs-intr", class: DomainClass::Transform, run: poll_vs_intr },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 4. `embedded` domain table (12 passes + `isabelle` emitter)
// ===========================================================================

mod embedded_dom {
    use super::*;

    const EMBEDDED_CODE: &str = "domain-embedded";
    const HRANK_CODE: &str = "domain-hrank";
    const CHECKS_CODE: &str = "domain-checks";

    // --- 4a. std::embedded (sync-clock-check, reactor-schedule, intermittent-checkpoint, energy-grade) ---

    #[derive(Clone)]
    struct EmbRead {
        var: String,
        pre: bool,
    }

    #[derive(Clone)]
    struct Equation {
        var: String,
        clock: String,
        reads: Vec<EmbRead>,
        span: Span,
    }

    struct Reaction {
        name: String,
        priority: i64,
        wcet: i64,
        after: Vec<String>,
        span: Span,
    }

    struct Task {
        name: String,
        energy: i64,
        reads: Vec<String>,
        writes: Vec<String>,
        span: Span,
    }

    struct EmbProgram {
        decl: String,
        span: Span,
        equations: Vec<Equation>,
        reactions: Vec<Reaction>,
        tasks: Vec<Task>,
        capacitor: i64,
        ckpt_cost: i64,
        harvest: bool,
    }

    fn extract_embedded(v: &DomainView) -> Result<Vec<EmbProgram>, DomainError> {
        let scoped = v.select(&["Embedded"]);
        let r = ValueReader::new(&scoped, EMBEDDED_CODE);
        let mut out = Vec::new();
        for t in &scoped.traces {
            let mut g = EmbProgram {
                decl: t.decl.clone(),
                span: t.span,
                equations: Vec::new(),
                reactions: Vec::new(),
                tasks: Vec::new(),
                capacitor: 0,
                ckpt_cost: 0,
                harvest: false,
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                let at = ev.span;
                match ev.op.as_str() {
                    "equation" => {
                        let var = r.str_field(x, "var", at)?;
                        let clock = r.str_field(x, "clock", at)?;
                        let rv = r.field(x, "reads", at)?;
                        let rs = r.list(&rv, at, "reads")?;
                        let mut reads = Vec::with_capacity(rs.len());
                        for f in rs {
                            let c = f.ctor_base();
                            if !matches!(c, "Now" | "Pre") || f.fields.len() != 1 {
                                return Err(diagnostic(
                                    EMBEDDED_CODE,
                                    at,
                                    format!("a read is Now x or Pre x, found {f}"),
                                )
                                .into());
                            }
                            let name = r.str_val(&f.fields[0], at, "the variable")?;
                            reads.push(EmbRead {
                                var: name,
                                pre: c == "Pre",
                            });
                        }
                        g.equations.push(Equation {
                            var,
                            clock,
                            reads,
                            span: at,
                        });
                    }
                    "reaction" => {
                        let name = r.str_field(x, "name", at)?;
                        let priority = r.int_field(x, "priority", at)?;
                        let wcet = r.int_field(x, "wcet", at)?;
                        let after = r.strs_field(x, "after", at)?;
                        g.reactions.push(Reaction {
                            name,
                            priority,
                            wcet,
                            after,
                            span: at,
                        });
                    }
                    "harvest" => {
                        g.capacitor = r.int_field(x, "capacitor", at)?;
                        g.ckpt_cost = r.int_field(x, "checkpoint", at)?;
                        g.harvest = true;
                    }
                    "task" => {
                        let name = r.str_field(x, "name", at)?;
                        let energy = r.int_field(x, "energy", at)?;
                        let reads = r.strs_field(x, "reads", at)?;
                        let writes = r.strs_field(x, "writes", at)?;
                        g.tasks.push(Task {
                            name,
                            energy,
                            reads,
                            writes,
                            span: at,
                        });
                    }
                    _ => continue,
                }
                active = true;
            }
            if active {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl EmbProgram {
        fn check_clocks(&self) -> Result<Vec<String>, DomainError> {
            let mut def: DetHashMap<&str, &Equation> = det_map();
            let mut names = Vec::with_capacity(self.equations.len());
            for e in &self.equations {
                if def.contains_key(e.var.as_str()) {
                    return Err(diagnostic(
                        EMBEDDED_CODE,
                        e.span,
                        format!("{}: {} is defined twice", self.decl, e.var),
                    )
                    .into());
                }
                def.insert(&e.var, e);
                names.push(e.var.as_str());
            }
            for e in &self.equations {
                for d in &e.reads {
                    if d.pre {
                        continue;
                    }
                    if let Some(&dd) = def.get(d.var.as_str())
                        && dd.clock != e.clock
                        && dd.clock != "base"
                    {
                        return Err(diagnostic(
                            EMBEDDED_CODE,
                            e.span,
                            format!(
                                "{}: {} on clock {} reads {} on clock {} in the same instant",
                                self.decl, e.var, e.clock, d.var, dd.clock
                            ),
                        )
                        .into());
                    }
                }
            }
            let mut state: DetHashMap<&str, u8> = det_map();
            let mut order = Vec::new();
            fn visit<'a>(
                decl: &str,
                def: &DetHashMap<&'a str, &'a Equation>,
                state: &mut DetHashMap<&'a str, u8>,
                order: &mut Vec<String>,
                x: &'a str,
            ) -> Result<(), DomainError> {
                state.insert(x, 1);
                let eq = def[x];
                for d in &eq.reads {
                    if d.pre {
                        continue;
                    }
                    let Some(&target_eq) = def.get(d.var.as_str()) else {
                        continue;
                    };
                    let target = target_eq.var.as_str();
                    match state.get(target).copied().unwrap_or(0) {
                        1 => {
                            return Err(diagnostic(
                                EMBEDDED_CODE,
                                eq.span,
                                format!(
                                    "{decl}: {x} and {target} read each other in the same instant; a Pre must break the cycle"
                                ),
                            )
                            .into());
                        }
                        0 => visit(decl, def, state, order, target)?,
                        _ => {}
                    }
                }
                state.insert(x, 2);
                order.push(x.to_string());
                Ok(())
            }
            for v in names {
                if state.get(v).copied().unwrap_or(0) == 0 {
                    visit(&self.decl, &def, &mut state, &mut order, v)?;
                }
            }
            Ok(order)
        }

        fn schedule(&self) -> Result<(Vec<String>, i64), DomainError> {
            let mut idx: DetHashMap<&str, usize> = det_map();
            for (i, r) in self.reactions.iter().enumerate() {
                if idx.insert(&r.name, i).is_some() {
                    return Err(diagnostic(
                        EMBEDDED_CODE,
                        r.span,
                        format!("{}: reaction {} is declared twice", self.decl, r.name),
                    )
                    .into());
                }
            }
            let mut indeg = vec![0usize; self.reactions.len()];
            let mut users = vec![Vec::new(); self.reactions.len()];
            for (i, r) in self.reactions.iter().enumerate() {
                for a in &r.after {
                    let Some(&j) = idx.get(a.as_str()) else {
                        return Err(diagnostic(
                            EMBEDDED_CODE,
                            r.span,
                            format!(
                                "{}: {} follows the unknown reaction {a}",
                                self.decl, r.name
                            ),
                        )
                        .into());
                    };
                    indeg[i] += 1;
                    users[j].push(i);
                }
            }
            let mut ready: Vec<usize> = (0..self.reactions.len())
                .filter(|&i| indeg[i] == 0)
                .collect();
            let mut order = Vec::with_capacity(self.reactions.len());
            let mut bound = 0i64;
            while !ready.is_empty() {
                ready.sort_by(|&a, &b| {
                    let ra = &self.reactions[a];
                    let rb = &self.reactions[b];
                    ra.priority
                        .cmp(&rb.priority)
                        .then_with(|| ra.name.cmp(&rb.name))
                });
                let i = ready.remove(0);
                order.push(self.reactions[i].name.clone());
                bound += self.reactions[i].wcet;
                for &u in &users[i] {
                    indeg[u] -= 1;
                    if indeg[u] == 0 {
                        ready.push(u);
                    }
                }
            }
            if order.len() != self.reactions.len() {
                for (i, &d) in indeg.iter().enumerate() {
                    if d > 0 {
                        return Err(diagnostic(
                            EMBEDDED_CODE,
                            self.reactions[i].span,
                            format!(
                                "{}: the precedences through {} are cyclic",
                                self.decl, self.reactions[i].name
                            ),
                        )
                        .into());
                    }
                }
            }
            Ok((order, bound))
        }

        fn checkpoints(&self) -> Result<(Vec<String>, i64), DomainError> {
            if !self.harvest || self.capacitor <= 0 {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    self.span,
                    format!(
                        "{}: the task chain needs a harvest with a capacitor",
                        self.decl
                    ),
                )
                .into());
            }
            let mut cps = Vec::new();
            let mut used = 0i64;
            let mut total = 0i64;
            let mut read_set: DetHashSet<&str> = det_set();
            for (i, t) in self.tasks.iter().enumerate() {
                if t.energy + self.ckpt_cost > self.capacitor {
                    return Err(diagnostic(
                        EMBEDDED_CODE,
                        t.span,
                        format!(
                            "{}: task {} needs {} µJ with its checkpoint, more than the {} µJ capacitor",
                            self.decl,
                            t.name,
                            t.energy + self.ckpt_cost,
                            self.capacitor
                        ),
                    )
                    .into());
                }
                let war = t.writes.iter().any(|w| read_set.contains(w.as_str()));
                if i > 0 && (war || used + t.energy + self.ckpt_cost > self.capacitor) {
                    cps.push(t.name.clone());
                    total += self.ckpt_cost;
                    used = 0;
                    read_set.clear();
                }
                used += t.energy;
                total += t.energy;
                for r in &t.reads {
                    read_set.insert(r);
                }
                for w in &t.writes {
                    read_set.remove(w.as_str());
                }
            }
            Ok((cps, total + self.ckpt_cost))
        }
    }

    fn run_embedded(
        v: &DomainView,
        is_report: bool,
        f: impl Fn(&EmbProgram) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_embedded(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = f(g)?;
            recs.push(json!({ "decl": g.decl, "result": r }));
        }
        let val = JsonValue::Array(recs);
        Ok(Some(if is_report {
            outcome_report_results(val)
        } else {
            outcome_check(val)
        }))
    }

    pub fn sync_clock_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_embedded(v, false, |g| {
            if g.equations.is_empty() {
                return Ok(json!({ "equations": 0u64 }));
            }
            let order = g.check_clocks()?;
            Ok(json!({ "instant_order": order }))
        })
    }

    pub fn reactor_schedule(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_embedded(v, true, |g| {
            let (order, bound) = g.schedule()?;
            Ok(json!({ "schedule": order, "tick_bound_us": bound as u64 }))
        })
    }

    pub fn intermittent_checkpoint(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_embedded(v, true, |g| {
            if g.tasks.is_empty() {
                return Ok(json!({ "checkpoints_before": Vec::<String>::new() }));
            }
            let (cps, _) = g.checkpoints()?;
            Ok(json!({ "checkpoints_before": cps }))
        })
    }

    pub fn energy_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_embedded(v, true, |g| {
            if g.tasks.is_empty() {
                return Ok(json!({ "energy_uj": 0u64 }));
            }
            let (cps, energy) = g.checkpoints()?;
            Ok(json!({ "energy_uj": energy as u64, "checkpoints": (cps.len() + 1) as u64 }))
        })
    }

    // --- 4b. Floating-point error check & precision tuning (`fp-check`, `precision-tune`) ---

    enum FExpr {
        Const { c: f64 },
        Var { arg: usize },
        Unary { op: &'static str, l: Box<FExpr>, span: Span },
        Binary { op: &'static str, l: Box<FExpr>, r: Box<FExpr>, span: Span },
    }

    struct FpSpec {
        spec: String,
        fn_name: String,
        ranges: Vec<(f64, f64)>,
        tolerance: f64,
        span: Span,
        expr: FExpr,
    }

    fn is_float_ty(t: Option<&Term>) -> bool {
        t.is_some_and(|x| matches!(x.kind, TermKind::Con | TermKind::Var) && x.name == "Float")
    }

    fn parse_fexpr(
        t: &Term,
        params: &[String],
        lets: &DetHashMap<String, FExprRef>,
    ) -> Result<FExpr, DomainError> {
        let bad = || {
            DomainError::Diagnostic(diagnostic(
                EMBEDDED_CODE,
                t.span,
                format!(
                    "fp-check reads Float arithmetic (+ - * / negation, float_sqrt), literals, parameters and lets, not {t}"
                ),
            ))
        };
        match t.kind {
            TermKind::Lit if t.name == "float" => {
                let c = t.text.parse::<f64>().map_err(|_| bad())?;
                Ok(FExpr::Const { c })
            }
            TermKind::Var => {
                if let Some(e) = lets.get(&t.name) {
                    return Ok(e.clone_expr());
                }
                if let Some(i) = params.iter().position(|p| p == &t.name) {
                    return Ok(FExpr::Var { arg: i });
                }
                Err(bad())
            }
            TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
                let v = parse_fexpr(&t.args[0], params, lets)?;
                let mut inner = lets.clone();
                inner.insert(t.binds[0].name.clone(), FExprRef::new(v));
                parse_fexpr(&t.args[1], params, &inner)
            }
            TermKind::Prim => {
                let op = match t.name.as_str() {
                    "fadd" => "+",
                    "fsub" => "-",
                    "fmul" => "*",
                    "fdiv" => "/",
                    "fneg" => "neg",
                    _ => return Err(bad()),
                };
                if op == "neg" {
                    if t.args.len() != 1 {
                        return Err(bad());
                    }
                    let l = parse_fexpr(&t.args[0], params, lets)?;
                    return Ok(FExpr::Unary {
                        op: "neg",
                        l: Box::new(l),
                        span: t.span,
                    });
                }
                if t.args.len() != 2 {
                    return Err(bad());
                }
                let l = parse_fexpr(&t.args[0], params, lets)?;
                let r = parse_fexpr(&t.args[1], params, lets)?;
                Ok(FExpr::Binary {
                    op,
                    l: Box::new(l),
                    r: Box::new(r),
                    span: t.span,
                })
            }
            TermKind::App
                if t.args.len() == 2
                    && t.args[0].kind == TermKind::Var
                    && t.args[0].name == "float_sqrt" =>
            {
                let l = parse_fexpr(&t.args[1], params, lets)?;
                Ok(FExpr::Unary {
                    op: "sqrt",
                    l: Box::new(l),
                    span: t.span,
                })
            }
            _ => Err(bad()),
        }
    }

    #[derive(Clone)]
    struct FExprRef(std::sync::Arc<FExpr>);

    impl FExprRef {
        fn new(e: FExpr) -> Self {
            Self(std::sync::Arc::new(e))
        }

        fn clone_expr(&self) -> FExpr {
            fn clone_node(e: &FExpr) -> FExpr {
                match e {
                    FExpr::Const { c } => FExpr::Const { c: *c },
                    FExpr::Var { arg } => FExpr::Var { arg: *arg },
                    FExpr::Unary { op, l, span } => FExpr::Unary {
                        op,
                        l: Box::new(clone_node(l)),
                        span: *span,
                    },
                    FExpr::Binary { op, l, r, span } => FExpr::Binary {
                        op,
                        l: Box::new(clone_node(l)),
                        r: Box::new(clone_node(r)),
                        span: *span,
                    },
                }
            }
            clone_node(&self.0)
        }
    }

    fn extract_fp(v: &DomainView) -> Result<Vec<FpSpec>, DomainError> {
        let r = ValueReader::new(v, EMBEDDED_CODE);
        let mut out = Vec::new();
        for gl in v.globals_of_type("std::embedded::FpSpec") {
            let at = gl.decl.span;
            if !gl.constant {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    at,
                    format!("{} must be a constant FpSpec", gl.decl.name),
                )
                .into());
            }
            let fv = r.field(&gl.value, "function", at)?;
            if fv.kind != ValueKind::Global {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    at,
                    format!("{}: the function must be a global Float function", gl.decl.name),
                )
                .into());
            }
            let Some(fn_decl) = v.decl(&fv.name) else {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    at,
                    format!("{}: {} has no body", gl.decl.name, fv.name),
                )
                .into());
            };
            let Some(fn_body) = fn_decl.body.as_deref() else {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    at,
                    format!("{}: {} has no body", gl.decl.name, fv.name),
                )
                .into());
            };
            let mut params = Vec::new();
            for p in &fn_decl.params {
                if p.mult == Mult::Erased {
                    continue;
                }
                if !is_float_ty(p.ty.as_deref()) {
                    return Err(diagnostic(
                        EMBEDDED_CODE,
                        fn_decl.span,
                        format!("{}: parameter {} is not a Float", fn_decl.name, p.name),
                    )
                    .into());
                }
                params.push(p.name.clone());
            }
            let rv = r.field(&gl.value, "ranges", at)?;
            let rs = r.list(&rv, at, "ranges")?;
            if rs.len() != params.len() {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    at,
                    format!(
                        "{}: {} takes {} arguments but the specification gives {} ranges",
                        gl.decl.name,
                        fn_decl.name,
                        params.len(),
                        rs.len()
                    ),
                )
                .into());
            }
            let mut ranges = Vec::with_capacity(rs.len());
            for x in rs {
                let lo = r.int_field(x, "lo", at)?;
                let hi = r.int_field(x, "hi", at)?;
                if lo > hi {
                    return Err(diagnostic(
                        EMBEDDED_CODE,
                        at,
                        format!("{}: the range [{lo}, {hi}] is empty", gl.decl.name),
                    )
                    .into());
                }
                ranges.push((lo as f64 / 1000.0, hi as f64 / 1000.0));
            }
            let tol = r.int_field(&gl.value, "tolerance", at)?;
            let expr = parse_fexpr(fn_body, &params, &det_map())?;
            out.push(FpSpec {
                spec: gl.decl.name.clone(),
                fn_name: fn_decl.name.clone(),
                ranges,
                tolerance: (tol as f64) * 1e-12,
                span: at,
                expr,
            });
        }
        Ok(out)
    }

    const PRECISIONS: &[(&str, f64, u32)] = &[
        ("binary16", 1.0 / (1u64 << 11) as f64, 11),
        ("binary32", 1.0 / (1u64 << 24) as f64, 24),
        ("binary64", 1.0 / (1u64 << 53) as f64, 53),
    ];

    fn round_to(x: f64, bits: u32) -> f64 {
        if bits >= 53 || x == 0.0 || !x.is_finite() {
            return x;
        }
        let exp = x.abs().log2().floor() as i32 + 1;
        let m = x / 2.0f64.powi(exp);
        let scale = (1u64 << bits) as f64;
        let rounded = (m * scale).round_ties_even() / scale;
        rounded * 2.0f64.powi(exp)
    }

    impl FpSpec {
        fn bound(&self, e: &FExpr, u: f64) -> Result<(f64, f64, f64), DomainError> {
            let mag = |l: f64, h: f64| l.abs().max(h.abs());
            match e {
                FExpr::Const { c } => Ok((*c, *c, c.abs() * u)),
                FExpr::Var { arg } => Ok((self.ranges[*arg].0, self.ranges[*arg].1, 0.0)),
                FExpr::Unary { op, l, span } => {
                    let (al, ah, ae) = self.bound(l, u)?;
                    match *op {
                        "neg" => Ok((-ah, -al, ae)),
                        "sqrt" => {
                            if al < 0.0 {
                                return Err(diagnostic(
                                    EMBEDDED_CODE,
                                    *span,
                                    format!(
                                        "{}: float_sqrt of an interval reaching below 0",
                                        self.fn_name
                                    ),
                                )
                                .into());
                            }
                            let lo = al.sqrt();
                            let hi = ah.sqrt();
                            let err = if al - ae <= 0.0 {
                                ae.sqrt()
                            } else {
                                ae / (2.0 * (al - ae).sqrt())
                            };
                            Ok((lo, hi, err + hi * u))
                        }
                        _ => unreachable!(),
                    }
                }
                FExpr::Binary { op, l, r, span } => {
                    let (al, ah, ae) = self.bound(l, u)?;
                    let (bl, bh, be) = self.bound(r, u)?;
                    let (lo, hi, err) = match *op {
                        "+" => (al + bl, ah + bh, ae + be),
                        "-" => (al - bh, ah - bl, ae + be),
                        "*" => {
                            let ps = [al * bl, al * bh, ah * bl, ah * bh];
                            let lo = ps.into_iter().fold(f64::INFINITY, f64::min);
                            let hi = ps.into_iter().fold(f64::NEG_INFINITY, f64::max);
                            let err = mag(al, ah) * be + mag(bl, bh) * ae + ae * be;
                            (lo, hi, err)
                        }
                        "/" => {
                            if bl - be <= 0.0 && bh + be >= 0.0 {
                                return Err(diagnostic(
                                    EMBEDDED_CODE,
                                    *span,
                                    format!(
                                        "{}: division by an interval that contains 0",
                                        self.fn_name
                                    ),
                                )
                                .into());
                            }
                            let ps = [al / bl, al / bh, ah / bl, ah / bh];
                            let lo = ps.into_iter().fold(f64::INFINITY, f64::min);
                            let hi = ps.into_iter().fold(f64::NEG_INFINITY, f64::max);
                            let min_b = bl.abs().min(bh.abs());
                            let err = (ae + mag(al, ah) * be / (min_b - be)) / min_b;
                            (lo, hi, err)
                        }
                        _ => unreachable!(),
                    };
                    Ok((lo, hi, err + mag(lo, hi) * u))
                }
            }
        }

        fn eval_expr(&self, e: &FExpr, args: &[f64], bits: u32) -> f64 {
            let v = match e {
                FExpr::Const { c } => *c,
                FExpr::Var { arg } => return args[*arg],
                FExpr::Unary { op: "neg", l, .. } => return -self.eval_expr(l, args, bits),
                FExpr::Unary { op: "sqrt", l, .. } => self.eval_expr(l, args, bits).sqrt(),
                FExpr::Binary { op, l, r, .. } => {
                    let a = self.eval_expr(l, args, bits);
                    let b = self.eval_expr(r, args, bits);
                    match *op {
                        "+" => a + b,
                        "-" => a - b,
                        "*" => a * b,
                        "/" => a / b,
                        _ => unreachable!(),
                    }
                }
                _ => unreachable!(),
            };
            round_to(v, bits)
        }

        fn validate(&self, bits: u32, bound: f64) -> Result<(), DomainError> {
            const STEPS: usize = 4;
            let mut args = vec![0.0; self.ranges.len()];
            fn rec(
                f: &FpSpec,
                i: usize,
                args: &mut [f64],
                bits: u32,
                bound: f64,
            ) -> Result<(), DomainError> {
                if i == args.len() {
                    let d = (f.eval_expr(&f.expr, args, bits) - f.eval_expr(&f.expr, args, 53))
                        .abs();
                    if d > bound * (1.0 + 1e-9) {
                        return Err(diagnostic(
                            EMBEDDED_CODE,
                            f.span,
                            format!(
                                "{}: {} evaluated with {bits} significand bits at {} is off by {}, beyond its bound {}",
                                f.spec,
                                f.fn_name,
                                fmt_go_slice(args),
                                fmt_g(d, 3),
                                fmt_g(bound, 3),
                            ),
                        )
                        .into());
                    }
                    return Ok(());
                }
                let (lo, hi) = f.ranges[i];
                for s in 0..=STEPS {
                    args[i] = lo + (hi - lo) * (s as f64) / (STEPS as f64);
                    rec(f, i + 1, args, bits, bound)?;
                }
                Ok(())
            }
            rec(self, 0, &mut args, bits, bound)
        }

        fn check(&self) -> Result<f64, DomainError> {
            let (_, _, b) = self.bound(&self.expr, PRECISIONS[2].1)?;
            if b > self.tolerance {
                return Err(diagnostic(
                    EMBEDDED_CODE,
                    self.span,
                    format!(
                        "{}: the rounding error of {} can reach {}, above the {} tolerated",
                        self.spec,
                        self.fn_name,
                        fmt_g(b, 3),
                        fmt_g(self.tolerance, 3),
                    ),
                )
                .into());
            }
            Ok(b)
        }

        fn tune(&self) -> Result<(&'static str, f64), DomainError> {
            for &(name, u, bits) in PRECISIONS {
                let (_, _, b) = self.bound(&self.expr, u)?;
                if b > self.tolerance {
                    continue;
                }
                self.validate(bits, b)?;
                return Ok((name, b));
            }
            Err(diagnostic(
                EMBEDDED_CODE,
                self.span,
                format!("{}: no precision meets the tolerance of {}", self.spec, self.fn_name),
            )
            .into())
        }
    }

    pub fn fp_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fs = extract_fp(v)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(fs.len());
        for f in &fs {
            let b = f.check()?;
            recs.push(json!({
                "decl": f.spec,
                "result": { "function": f.fn_name, "error_bound": fmt_g(b, 6) }
            }));
        }
        Ok(Some(outcome_check(JsonValue::Array(recs))))
    }

    pub fn precision_tune(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fs = extract_fp(v)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(fs.len());
        for f in &fs {
            let (p, b) = f.tune()?;
            recs.push(json!({
                "decl": f.spec,
                "result": { "function": f.fn_name, "precision": p, "error_bound": fmt_g(b, 6) }
            }));
        }
        Ok(Some(outcome_report_results(JsonValue::Array(recs))))
    }

    // --- 4c. Higher-rank elaboration (`higher-rank-elab`, Dunfield & Krishnaswami ICFP 2013) ---

    #[derive(Clone, Debug)]
    enum HType {
        Con(String, Vec<HType>),
        Var(String),
        Ex(String),
        Forall(String, Box<HType>),
        Arrow(Box<HType>, Box<HType>),
    }

    impl HType {
        fn int() -> Self {
            Self::Con("Int".to_string(), Vec::new())
        }

        fn fmt_str(&self) -> String {
            match self {
                Self::Con(n, args) => {
                    if args.is_empty() {
                        n.clone()
                    } else {
                        let mut parts = vec![n.clone()];
                        parts.extend(args.iter().map(Self::fmt_str));
                        format!("({})", parts.join(" "))
                    }
                }
                Self::Var(n) => n.clone(),
                Self::Ex(n) => format!("^{n}"),
                Self::Forall(n, a) => format!("(forall {n}. {})", a.fmt_str()),
                Self::Arrow(a, b) => format!("({} -> {})", a.fmt_str(), b.fmt_str()),
            }
        }

        fn rank(&self) -> usize {
            match self {
                Self::Forall(_, a) => 1.max(a.rank()),
                Self::Arrow(a, b) => {
                    let ra = a.rank();
                    if ra > 0 {
                        (ra + 1).max(b.rank())
                    } else {
                        b.rank()
                    }
                }
                Self::Con(_, args) => args.iter().map(Self::rank).max().unwrap_or(0),
                _ => 0,
            }
        }

        fn occurs(&self, a: &str) -> bool {
            match self {
                Self::Ex(n) => n == a,
                Self::Forall(_, t) => t.occurs(a),
                Self::Arrow(x, y) => x.occurs(a) || y.occurs(a),
                Self::Con(_, args) => args.iter().any(|x| x.occurs(a)),
                Self::Var(_) => false,
            }
        }

        fn subst(&self, a: &str, by: &HType) -> HType {
            match self {
                Self::Var(n) if n == a => by.clone(),
                Self::Forall(n, t) if n != a => Self::Forall(n.clone(), Box::new(t.subst(a, by))),
                Self::Arrow(x, y) => {
                    Self::Arrow(Box::new(x.subst(a, by)), Box::new(y.subst(a, by)))
                }
                Self::Con(n, args) => {
                    Self::Con(n.clone(), args.iter().map(|x| x.subst(a, by)).collect())
                }
                other => other.clone(),
            }
        }

        fn monotype(&self) -> bool {
            match self {
                Self::Forall(_, _) => false,
                Self::Arrow(a, b) => a.monotype() && b.monotype(),
                Self::Con(_, args) => args.iter().all(Self::monotype),
                Self::Var(_) | Self::Ex(_) => true,
            }
        }
    }

    #[derive(Clone)]
    enum HTerm {
        Var(String),
        Lit,
        Lam(String, Box<HTerm>),
        App(Box<HTerm>, Box<HTerm>),
        Ann(Box<HTerm>, HType),
        Hole(HType),
    }

    impl HTerm {
        fn rename(&self, from: &str, to: &str) -> Self {
            match self {
                Self::Var(n) if n == from => Self::Var(to.to_string()),
                Self::Lam(n, body) if n != from => {
                    Self::Lam(n.clone(), Box::new(body.rename(from, to)))
                }
                Self::App(a, b) => {
                    Self::App(Box::new(a.rename(from, to)), Box::new(b.rename(from, to)))
                }
                Self::Ann(a, ty) => Self::Ann(Box::new(a.rename(from, to)), ty.clone()),
                other => other.clone(),
            }
        }
    }

    #[derive(Clone)]
    enum HEntry {
        UVar(String),
        Ex(String),
        Solved(String, HType),
        Marker(String),
        Ann(String, HType),
    }

    #[derive(Clone, Default)]
    struct HCtx(Vec<HEntry>);

    impl HCtx {
        fn find_uvar(&self, name: &str) -> Option<usize> {
            self.0
                .iter()
                .position(|e| matches!(e, HEntry::UVar(n) if n == name))
        }

        fn find_ex(&self, name: &str) -> Option<usize> {
            self.0
                .iter()
                .position(|e| matches!(e, HEntry::Ex(n) if n == name))
        }

        fn find_solved(&self, name: &str) -> Option<&HType> {
            self.0.iter().find_map(|e| match e {
                HEntry::Solved(n, t) if n == name => Some(t),
                _ => None,
            })
        }

        fn find_marker(&self, name: &str) -> Option<usize> {
            self.0
                .iter()
                .position(|e| matches!(e, HEntry::Marker(n) if n == name))
        }

        fn find_ann(&self, name: &str) -> Option<usize> {
            self.0
                .iter()
                .position(|e| matches!(e, HEntry::Ann(n, _) if n == name))
        }

        fn apply(&self, t: &HType) -> HType {
            match t {
                HType::Ex(n) => {
                    if let Some(s) = self.find_solved(n) {
                        self.apply(s)
                    } else {
                        t.clone()
                    }
                }
                HType::Forall(n, a) => HType::Forall(n.clone(), Box::new(self.apply(a))),
                HType::Arrow(a, b) => {
                    HType::Arrow(Box::new(self.apply(a)), Box::new(self.apply(b)))
                }
                HType::Con(n, args) => {
                    HType::Con(n.clone(), args.iter().map(|x| self.apply(x)).collect())
                }
                HType::Var(_) => t.clone(),
            }
        }

        fn drop_from(&self, i: usize) -> Self {
            Self(self.0[..i].to_vec())
        }

        fn with_entry(&self, e: HEntry) -> Self {
            let mut out = self.0.clone();
            out.push(e);
            Self(out)
        }

        fn replace(&self, a: &str, with: Vec<HEntry>) -> Self {
            let i = self.find_ex(a).expect("ex must exist in context");
            let mut out = Vec::with_capacity(self.0.len() - 1 + with.len());
            out.extend_from_slice(&self.0[..i]);
            out.extend(with);
            out.extend_from_slice(&self.0[i + 1..]);
            Self(out)
        }

        fn before(&self, a: &str, b: &str) -> bool {
            matches!((self.find_ex(a), self.find_ex(b)), (Some(ia), Some(ib)) if ia < ib)
        }

        fn well_formed(&self, t: &HType) -> Result<(), String> {
            match t {
                HType::Var(n) => {
                    if self.find_uvar(n).is_none() {
                        return Err(format!("hrank: type variable {n} out of scope"));
                    }
                }
                HType::Ex(n) => {
                    if self.find_ex(n).is_none() && self.find_solved(n).is_none() {
                        return Err(format!("hrank: existential ^{n} out of scope"));
                    }
                }
                HType::Forall(n, a) => {
                    return self.with_entry(HEntry::UVar(n.clone())).well_formed(a);
                }
                HType::Arrow(a, b) => {
                    self.well_formed(a)?;
                    return self.well_formed(b);
                }
                HType::Con(_, args) => {
                    for x in args {
                        self.well_formed(x)?;
                    }
                }
            }
            Ok(())
        }
    }

    struct HState {
        fresh: usize,
    }

    impl HState {
        fn ex(&mut self) -> String {
            self.fresh += 1;
            format!("e{}", self.fresh)
        }

        fn subtype(&mut self, c: HCtx, a: &HType, b: &HType) -> Result<HCtx, String> {
            match (a, b) {
                (HType::Con(na, aa), HType::Con(nb, ab)) if na == nb && aa.len() == ab.len() => {
                    let mut th = c;
                    for (x, y) in aa.iter().zip(ab.iter()) {
                        let tx = th.apply(x);
                        let ty = th.apply(y);
                        th = self.subtype(th, &tx, &ty)?;
                        let tx = th.apply(x);
                        let ty = th.apply(y);
                        th = self.subtype(th, &ty, &tx)?;
                    }
                    Ok(th)
                }
                (HType::Var(na), HType::Var(nb)) if na == nb => {
                    c.well_formed(a)?;
                    Ok(c)
                }
                (HType::Ex(na), HType::Ex(nb)) if na == nb => {
                    c.well_formed(a)?;
                    Ok(c)
                }
                (HType::Arrow(a1, a2), HType::Arrow(b1, b2)) => {
                    let th = self.subtype(c, b1, a1)?;
                    let ra = th.apply(a2);
                    let rb = th.apply(b2);
                    self.subtype(th, &ra, &rb)
                }
                (_, HType::Forall(bn, ba)) => {
                    let v = format!("{bn}'{}", self.fresh);
                    self.fresh += 1;
                    let d = self.subtype(
                        c.with_entry(HEntry::UVar(v.clone())),
                        a,
                        &ba.subst(bn, &HType::Var(v.clone())),
                    )?;
                    let idx = d.find_uvar(&v).unwrap();
                    Ok(d.drop_from(idx))
                }
                (HType::Forall(an, aa), _) => {
                    let e = self.ex();
                    let mut c2 = c.0;
                    c2.push(HEntry::Marker(e.clone()));
                    c2.push(HEntry::Ex(e.clone()));
                    let d = self.subtype(HCtx(c2), &aa.subst(an, &HType::Ex(e.clone())), b)?;
                    let idx = d.find_marker(&e).unwrap();
                    Ok(d.drop_from(idx))
                }
                (HType::Ex(an), _) if !b.occurs(an) => self.inst_l(c, an, b),
                (_, HType::Ex(bn)) if !a.occurs(bn) => self.inst_r(c, a, bn),
                _ => Err(format!(
                    "hrank: {} is not a subtype of {}",
                    a.fmt_str(),
                    b.fmt_str()
                )),
            }
        }

        fn inst_l(&mut self, c: HCtx, a: &str, b: &HType) -> Result<HCtx, String> {
            if b.monotype()
                && let Some(idx) = c.find_ex(a)
                && c.drop_from(idx).well_formed(b).is_ok()
            {
                return Ok(c.replace(a, vec![HEntry::Solved(a.to_string(), b.clone())]));
            }
            match b {
                HType::Ex(bn) if c.before(a, bn) => {
                    Ok(c.replace(bn, vec![HEntry::Solved(bn.clone(), HType::Ex(a.to_string()))]))
                }
                HType::Arrow(b1, b2) => {
                    let a1 = self.ex();
                    let a2 = self.ex();
                    let c2 = c.replace(
                        a,
                        vec![
                            HEntry::Ex(a2.clone()),
                            HEntry::Ex(a1.clone()),
                            HEntry::Solved(
                                a.to_string(),
                                HType::Arrow(
                                    Box::new(HType::Ex(a1.clone())),
                                    Box::new(HType::Ex(a2.clone())),
                                ),
                            ),
                        ],
                    );
                    let th = self.inst_r(c2, b1, &a1)?;
                    let rb2 = th.apply(b2);
                    self.inst_l(th, &a2, &rb2)
                }
                HType::Con(cn, args) if !args.is_empty() => self.articulate(c, a, cn, args),
                HType::Forall(bn, ba) => {
                    let v = format!("{bn}'{}", self.fresh);
                    self.fresh += 1;
                    let d = self.inst_l(
                        c.with_entry(HEntry::UVar(v.clone())),
                        a,
                        &ba.subst(bn, &HType::Var(v.clone())),
                    )?;
                    let idx = d.find_uvar(&v).unwrap();
                    Ok(d.drop_from(idx))
                }
                _ => Err(format!("hrank: cannot instantiate ^{a} to {}", b.fmt_str())),
            }
        }

        fn inst_r(&mut self, c: HCtx, b: &HType, a: &str) -> Result<HCtx, String> {
            if b.monotype()
                && let Some(idx) = c.find_ex(a)
                && c.drop_from(idx).well_formed(b).is_ok()
            {
                return Ok(c.replace(a, vec![HEntry::Solved(a.to_string(), b.clone())]));
            }
            match b {
                HType::Ex(bn) if c.before(a, bn) => {
                    Ok(c.replace(bn, vec![HEntry::Solved(bn.clone(), HType::Ex(a.to_string()))]))
                }
                HType::Arrow(b1, b2) => {
                    let a1 = self.ex();
                    let a2 = self.ex();
                    let c2 = c.replace(
                        a,
                        vec![
                            HEntry::Ex(a2.clone()),
                            HEntry::Ex(a1.clone()),
                            HEntry::Solved(
                                a.to_string(),
                                HType::Arrow(
                                    Box::new(HType::Ex(a1.clone())),
                                    Box::new(HType::Ex(a2.clone())),
                                ),
                            ),
                        ],
                    );
                    let th = self.inst_l(c2, &a1, b1)?;
                    let rb2 = th.apply(b2);
                    self.inst_r(th, &rb2, &a2)
                }
                HType::Con(cn, args) if !args.is_empty() => self.articulate(c, a, cn, args),
                HType::Forall(bn, ba) => {
                    let e = self.ex();
                    let mut c2 = c.0;
                    c2.push(HEntry::Marker(e.clone()));
                    c2.push(HEntry::Ex(e.clone()));
                    let d = self.inst_r(HCtx(c2), &ba.subst(bn, &HType::Ex(e.clone())), a)?;
                    let idx = d.find_marker(&e).unwrap();
                    Ok(d.drop_from(idx))
                }
                _ => Err(format!("hrank: cannot instantiate ^{a} to {}", b.fmt_str())),
            }
        }

        fn articulate(
            &mut self,
            c: HCtx,
            a: &str,
            con_name: &str,
            b_args: &[HType],
        ) -> Result<HCtx, String> {
            let mut args = Vec::with_capacity(b_args.len());
            let mut fresh = Vec::with_capacity(b_args.len());
            for _ in b_args {
                let e = self.ex();
                args.push(HType::Ex(e.clone()));
                fresh.push(HEntry::Ex(e));
            }
            fresh.reverse();
            fresh.push(HEntry::Solved(
                a.to_string(),
                HType::Con(con_name.to_string(), args.clone()),
            ));
            let mut th = c.replace(a, fresh);
            for (x, y) in args.iter().zip(b_args.iter()) {
                let tx = th.apply(x);
                let ty = th.apply(y);
                th = self.subtype(th, &tx, &ty)?;
                let tx = th.apply(x);
                let ty = th.apply(y);
                th = self.subtype(th, &ty, &tx)?;
            }
            Ok(th)
        }

        fn check(&mut self, c: HCtx, e: &HTerm, t: &HType) -> Result<HCtx, String> {
            match (e, t) {
                (HTerm::Lit, HType::Con(n, args)) if n == "Int" && args.is_empty() => Ok(c),
                (_, HType::Forall(n, a)) => {
                    let v = format!("{n}'{}", self.fresh);
                    self.fresh += 1;
                    let d = self.check(
                        c.with_entry(HEntry::UVar(v.clone())),
                        e,
                        &a.subst(n, &HType::Var(v.clone())),
                    )?;
                    let idx = d.find_uvar(&v).unwrap();
                    Ok(d.drop_from(idx))
                }
                (HTerm::Lam(n, body), HType::Arrow(ta, tb)) => {
                    let x = format!("{n}#{}", self.fresh);
                    self.fresh += 1;
                    let d = self.check(
                        c.with_entry(HEntry::Ann(x.clone(), (**ta).clone())),
                        &body.rename(n, &x),
                        tb,
                    )?;
                    let idx = d.find_ann(&x).unwrap();
                    Ok(d.drop_from(idx))
                }
                _ => {
                    let (a, th) = self.synth(c, e)?;
                    let ra = th.apply(&a);
                    let rt = th.apply(t);
                    self.subtype(th, &ra, &rt)
                }
            }
        }

        fn synth(&mut self, c: HCtx, e: &HTerm) -> Result<(HType, HCtx), String> {
            match e {
                HTerm::Var(name) => {
                    for en in c.0.iter().rev() {
                        if let HEntry::Ann(n, ty) = en
                            && n == name
                        {
                            return Ok((ty.clone(), c));
                        }
                    }
                    Err(format!("hrank: unbound variable {name}"))
                }
                HTerm::Lit => Ok((HType::int(), c)),
                HTerm::Hole(ty) => {
                    c.well_formed(ty)?;
                    Ok((ty.clone(), c))
                }
                HTerm::Ann(inner, ty) => {
                    c.well_formed(ty)?;
                    let d = self.check(c, inner, ty)?;
                    Ok((ty.clone(), d))
                }
                HTerm::Lam(n, body) => {
                    let a = self.ex();
                    let b = self.ex();
                    let x = format!("{n}#{}", self.fresh);
                    self.fresh += 1;
                    let mut c2 = c.0;
                    c2.push(HEntry::Ex(a.clone()));
                    c2.push(HEntry::Ex(b.clone()));
                    c2.push(HEntry::Ann(x.clone(), HType::Ex(a.clone())));
                    let d = self.check(HCtx(c2), &body.rename(n, &x), &HType::Ex(b.clone()))?;
                    let idx = d.find_ann(&x).unwrap();
                    Ok((
                        HType::Arrow(Box::new(HType::Ex(a)), Box::new(HType::Ex(b))),
                        d.drop_from(idx),
                    ))
                }
                HTerm::App(f, arg) => {
                    let (a, th) = self.synth(c, f)?;
                    let ra = th.apply(&a);
                    self.synth_app(th, &ra, arg)
                }
            }
        }

        fn synth_app(&mut self, c: HCtx, a: &HType, e: &HTerm) -> Result<(HType, HCtx), String> {
            match a {
                HType::Forall(n, body) => {
                    let x = self.ex();
                    let c2 = c.with_entry(HEntry::Ex(x.clone()));
                    self.synth_app(c2, &body.subst(n, &HType::Ex(x)), e)
                }
                HType::Ex(an) => {
                    let a1 = self.ex();
                    let a2 = self.ex();
                    let c2 = c.replace(
                        an,
                        vec![
                            HEntry::Ex(a2.clone()),
                            HEntry::Ex(a1.clone()),
                            HEntry::Solved(
                                an.clone(),
                                HType::Arrow(
                                    Box::new(HType::Ex(a1.clone())),
                                    Box::new(HType::Ex(a2.clone())),
                                ),
                            ),
                        ],
                    );
                    let d = self.check(c2, e, &HType::Ex(a1))?;
                    Ok((HType::Ex(a2), d))
                }
                HType::Arrow(ta, tb) => {
                    let d = self.check(c, e, ta)?;
                    Ok(((**tb).clone(), d))
                }
                _ => Err(format!("hrank: cannot apply a value of type {}", a.fmt_str())),
            }
        }
    }

    fn is_polymorphic(d: &Decl) -> bool {
        d.params
            .iter()
            .any(|p| p.ty.as_deref().is_some_and(|t| t.kind == TermKind::Type))
    }

    fn to_htype(t: Option<&Term>, tvars: &DetHashSet<String>) -> Option<HType> {
        let t = t?;
        match t.kind {
            TermKind::Var => {
                if tvars.contains(&t.name) {
                    Some(HType::Var(t.name.clone()))
                } else {
                    Some(HType::Con(t.name.clone(), Vec::new()))
                }
            }
            TermKind::Con => {
                if t.args.is_empty() {
                    if t.name == "Nat" {
                        return Some(HType::int());
                    }
                    return Some(HType::Con(t.name.clone(), Vec::new()));
                }
                let mut args = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    args.push(to_htype(Some(a), tvars)?);
                }
                Some(HType::Con(t.name.clone(), args))
            }
            TermKind::Unit => Some(HType::Con("Unit".to_string(), Vec::new())),
            TermKind::Refine => {
                if let Some(first) = t.args.first() {
                    to_htype(Some(first), tvars)
                } else if t.binds.len() == 1 {
                    to_htype(t.binds[0].ty.as_deref(), tvars)
                } else {
                    None
                }
            }
            TermKind::App => {
                let head = t.args.first()?;
                if !matches!(head.kind, TermKind::Var | TermKind::Con) {
                    return None;
                }
                let mut args = Vec::with_capacity(t.args.len() - 1);
                for a in &t.args[1..] {
                    args.push(to_htype(Some(a), tvars)?);
                }
                Some(HType::Con(head.name.clone(), args))
            }
            TermKind::Pi if t.args.len() == 1 => {
                let mut inner = tvars.clone();
                for b in &t.binds {
                    if b.ty.as_deref().is_some_and(|x| x.kind == TermKind::Type) {
                        inner.insert(b.name.clone());
                    }
                }
                let mut out = to_htype(Some(&t.args[0]), &inner)?;
                for b in t.binds.iter().rev() {
                    if b.ty.as_deref().is_some_and(|x| x.kind == TermKind::Type) {
                        out = HType::Forall(b.name.clone(), Box::new(out));
                        continue;
                    }
                    if b.mult == Mult::Erased {
                        return None;
                    }
                    let a = to_htype(b.ty.as_deref(), tvars)?;
                    out = HType::Arrow(Box::new(a), Box::new(out));
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn decl_htype(d: &Decl) -> Option<HType> {
        let mut tvars = det_set();
        let mut foralls = Vec::new();
        let mut args = Vec::new();
        for p in &d.params {
            if p.ty.as_deref().is_some_and(|t| t.kind == TermKind::Type) {
                tvars.insert(p.name.clone());
                foralls.push(p.name.clone());
                continue;
            }
            if p.mult == Mult::Erased {
                return None;
            }
            args.push(to_htype(p.ty.as_deref(), &tvars)?);
        }
        let mut out = to_htype(d.result.as_deref(), &tvars)?;
        for a in args.into_iter().rev() {
            out = HType::Arrow(Box::new(a), Box::new(out));
        }
        for n in foralls.into_iter().rev() {
            out = HType::Forall(n, Box::new(out));
        }
        Some(out)
    }

    fn is_type_arg_h(a: &Term, tvars: &DetHashSet<String>) -> bool {
        a.is_type()
            || (a.kind == TermKind::Var && tvars.contains(&a.name))
            || a.ty.as_deref().is_some_and(|t| t.kind == TermKind::Type)
    }

    fn to_hterm(
        t: &Term,
        tvars: &DetHashSet<String>,
        vars: &DetHashSet<String>,
    ) -> Option<HTerm> {
        match t.kind {
            TermKind::Var => {
                if vars.contains(&t.name) {
                    return Some(HTerm::Var(t.name.clone()));
                }
                let ty = to_htype(t.ty.as_deref(), tvars)?;
                return Some(HTerm::Hole(ty));
            }
            TermKind::Lit if t.name == "int" => {
                return Some(HTerm::Lit);
            }
            TermKind::Lam if t.args.len() == 1 => {
                let mut inner = vars.clone();
                for b in &t.binds {
                    inner.insert(b.name.clone());
                }
                let mut body = to_hterm(&t.args[0], tvars, &inner)?;
                for b in t.binds.iter().rev() {
                    if b.ty.as_deref().is_some_and(|x| x.kind == TermKind::Type) {
                        return None;
                    }
                    body = HTerm::Lam(b.name.clone(), Box::new(body));
                }
                return Some(body);
            }
            TermKind::App if !t.args.is_empty() => {
                let mut f = to_hterm(&t.args[0], tvars, vars)?;
                for a in &t.args[1..] {
                    if is_type_arg_h(a, tvars) {
                        continue;
                    }
                    let x = to_hterm(a, tvars, vars)?;
                    f = HTerm::App(Box::new(f), Box::new(x));
                }
                return Some(f);
            }
            TermKind::Let if t.args.len() == 2 && t.binds.len() == 1 => {
                let mut v = to_hterm(&t.args[0], tvars, vars)?;
                if let Some(ty) = to_htype(t.binds[0].ty.as_deref(), tvars) {
                    v = HTerm::Ann(Box::new(v), ty);
                }
                let mut inner = vars.clone();
                inner.insert(t.binds[0].name.clone());
                let body = to_hterm(&t.args[1], tvars, &inner)?;
                return Some(HTerm::App(
                    Box::new(HTerm::Lam(t.binds[0].name.clone(), Box::new(body))),
                    Box::new(v),
                ));
            }
            _ => {}
        }
        let ty = to_htype(t.ty.as_deref(), tvars)?;
        let ops: &[Term] = if t.kind == TermKind::Prim || (t.kind == TermKind::If && t.args.len() == 3)
        {
            &t.args
        } else {
            &[]
        };
        if ops.is_empty() {
            return Some(HTerm::Hole(ty));
        }
        let mut f_ty = ty.clone();
        for o in ops.iter().rev() {
            let Some(at) = to_htype(o.ty.as_deref(), tvars) else {
                return Some(HTerm::Hole(ty));
            };
            f_ty = HType::Arrow(Box::new(at), Box::new(f_ty));
        }
        let mut head = HTerm::Hole(f_ty);
        for o in ops {
            let Some(a) = to_hterm(o, tvars, vars) else {
                return Some(HTerm::Hole(ty));
            };
            head = HTerm::App(Box::new(head), Box::new(a));
        }
        Some(head)
    }

    fn lambdas(d: &Decl, globals: &DetHashSet<String>) -> Option<HTerm> {
        let mut tvars = det_set();
        let mut vars = globals.clone();
        let mut params = Vec::new();
        for p in &d.params {
            if p.ty.as_deref().is_some_and(|t| t.kind == TermKind::Type) {
                tvars.insert(p.name.clone());
            } else {
                params.push(p.name.clone());
                vars.insert(p.name.clone());
            }
        }
        let mut body = to_hterm(d.body.as_deref()?, &tvars, &vars)?;
        for p in params.into_iter().rev() {
            body = HTerm::Lam(p, Box::new(body));
        }
        Some(body)
    }

    pub fn higher_rank_elab(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut globals = HCtx::default();
        let mut fns: Vec<(&Decl, HType)> = Vec::new();
        let mut untranslated: Vec<String> = Vec::new();
        let mut poly = false;

        for d in &v.data.decls {
            if d.kind != "fn" || d.body.is_none() {
                continue;
            }
            let Some(t) = decl_htype(d) else {
                if !d.name.contains("::") && is_polymorphic(d) {
                    untranslated.push(d.name.clone());
                }
                continue;
            };
            globals.0.push(HEntry::Ann(d.name.clone(), t.clone()));
            if d.name.contains("::") || t.rank() == 0 {
                continue;
            }
            poly = true;
            fns.push((d, t));
        }
        let empty_tvars = det_set();
        for d in &v.data.decls {
            for c in &d.ctors {
                if let Some(t) = to_htype(c.ty.as_deref(), &empty_tvars) {
                    globals.0.push(HEntry::Ann(c.name.clone(), t));
                }
            }
        }
        let known: DetHashSet<String> = globals
            .0
            .iter()
            .filter_map(|e| match e {
                HEntry::Ann(n, _) => Some(n.clone()),
                _ => None,
            })
            .collect();
        let mut ready = Vec::new();
        for (d, ty) in fns {
            match lambdas(d, &known) {
                Some(body) => ready.push((d, ty, body)),
                None => untranslated.push(d.name.clone()),
            }
        }
        untranslated.sort();
        if !poly && untranslated.is_empty() {
            return Ok(None);
        }

        let mut out = JsonMap::new();
        for (d, fty, body) in ready {
            let mut c = globals.clone();
            let mut cur = &fty;
            while let HType::Forall(n, inner) = cur {
                c.0.push(HEntry::UVar(n.clone()));
                cur = inner;
            }
            let mut st = HState { fresh: 0 };
            if let Err(err) = c.well_formed(cur).and_then(|()| st.check(c, &body, cur).map(|_| ()))
            {
                return Err(diagnostic(
                    HRANK_CODE,
                    d.span,
                    format!(
                        "{}: the kernel admitted the body at {}, which bidirectional elaboration refutes: {err}",
                        d.name,
                        fty.fmt_str()
                    ),
                )
                .into());
            }
            out.insert(
                d.name.clone(),
                json!({ "rank": fty.rank() as u64, "type": fty.fmt_str() }),
            );
        }
        if !untranslated.is_empty() {
            out.insert("not_in_system_f".to_string(), json!(untranslated));
        }
        Ok(Some(outcome_report_map(JsonValue::Object(out))))
    }

    // --- 4d. `guard-check` (corecursive guardedness) ---

    pub fn guard_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let group_decls = local_attributed(v, "corecursive");
        if group_decls.is_empty() {
            return Ok(None);
        }
        let mut group: DetHashMap<&str, &Decl> = det_map();
        for &d in &group_decls {
            if d.body.is_none() {
                return Err(diagnostic(
                    CHECKS_CODE,
                    d.span,
                    format!("corecursive {} has no body", d.name),
                )
                .into());
            }
            group.insert(&d.name, d);
        }
        let arity = |d: &Decl| d.params.iter().filter(|p| p.mult != Mult::Erased).count();

        let mut out = JsonMap::new();
        for &d in &group_decls {
            let mut refs = 0u64;
            let mut bad: Option<DomainError> = None;

            #[allow(clippy::too_many_arguments)]
            fn walk(
                v: &DomainView,
                d: &Decl,
                group: &DetHashMap<&str, &Decl>,
                arity: &impl Fn(&Decl) -> usize,
                t: &Term,
                guarded: bool,
                under: &str,
                refs: &mut u64,
                bad: &mut Option<DomainError>,
            ) {
                if bad.is_some() {
                    return;
                }
                match t.kind {
                    TermKind::Var => {
                        if group.contains_key(t.name.as_str()) {
                            if !guarded {
                                *bad = Some(
                                    diagnostic(
                                        CHECKS_CODE,
                                        t.span,
                                        format!(
                                            "{} refers to {} {under}, outside a constructor guard: the definition may not be productive",
                                            d.name, t.name
                                        ),
                                    )
                                    .into(),
                                );
                                return;
                            }
                            *refs += 1;
                        }
                        return;
                    }
                    TermKind::App if !t.args.is_empty() => {
                        let head = &t.args[0];
                        if head.kind == TermKind::Var {
                            if v.ctor(&head.name).is_some() {
                                for a in &t.args[1..] {
                                    walk(v, d, group, arity, a, true, "", refs, bad);
                                }
                                return;
                            }
                            if let Some(&g) = group.get(head.name.as_str()) {
                                let rt_args = applied_call(t).map_or(&t.args[1..], |(_, a)| a);
                                if rt_args.len() >= arity(g) {
                                    walk(
                                        v,
                                        d,
                                        group,
                                        arity,
                                        head,
                                        false,
                                        "in a call that forces it",
                                        refs,
                                        bad,
                                    );
                                } else {
                                    walk(v, d, group, arity, head, guarded, "", refs, bad);
                                }
                                let msg = format!("in an argument of {}", head.name);
                                for a in rt_args {
                                    walk(v, d, group, arity, a, false, &msg, refs, bad);
                                }
                                return;
                            }
                            let msg = format!("in an argument of {}", head.name);
                            for a in &t.args[1..] {
                                walk(v, d, group, arity, a, false, &msg, refs, bad);
                            }
                            return;
                        }
                        for a in &t.args {
                            walk(v, d, group, arity, a, false, "in an applied expression", refs, bad);
                        }
                        return;
                    }
                    TermKind::Lam => {
                        for a in &t.args {
                            walk(v, d, group, arity, a, guarded, under, refs, bad);
                        }
                        return;
                    }
                    TermKind::Let if t.args.len() == 2 => {
                        walk(v, d, group, arity, &t.args[0], false, "in a let-bound value", refs, bad);
                        walk(v, d, group, arity, &t.args[1], guarded, under, refs, bad);
                        return;
                    }
                    TermKind::If if t.args.len() == 3 => {
                        walk(v, d, group, arity, &t.args[0], false, "in a condition", refs, bad);
                        walk(v, d, group, arity, &t.args[1], guarded, under, refs, bad);
                        walk(v, d, group, arity, &t.args[2], guarded, under, refs, bad);
                        return;
                    }
                    TermKind::Match => {
                        for a in &t.args {
                            walk(v, d, group, arity, a, false, "in a match scrutinee", refs, bad);
                        }
                        for k in &t.cases {
                            if let Some(body) = k.body.as_deref() {
                                walk(v, d, group, arity, body, guarded, under, refs, bad);
                            }
                        }
                        return;
                    }
                    _ => {}
                }
                let msg = format!("in an operand of {t}");
                for a in &t.args {
                    walk(v, d, group, arity, a, false, &msg, refs, bad);
                }
                for k in &t.cases {
                    if let Some(body) = k.body.as_deref() {
                        walk(v, d, group, arity, body, false, "in a case", refs, bad);
                    }
                }
            }

            walk(
                v,
                d,
                &group,
                &arity,
                d.body.as_deref().unwrap(),
                false,
                "before any constructor",
                &mut refs,
                &mut bad,
            );
            if let Some(e) = bad {
                return Err(e);
            }
            out.insert(d.name.clone(), json!(refs));
        }
        Ok(Some(outcome_check(json!({ "guarded_references": out }))))
    }

    // --- 4e. `spec-ct-check` (Spectre v1 bounds-check bypass over optimized MIR) ---

    const SPEC_WINDOW: usize = 64;

    fn direct_user_callees(v: &DomainView, fn_name: &str) -> Vec<String> {
        fn walk(v: &DomainView, t: &Term, out: &mut Vec<String>) {
            if t.kind == TermKind::App
                && let Some(head) = t.args.first()
                && head.kind == TermKind::Var
                && let Some(d) = v.decl(&head.name)
                && d.kind == "fn"
                && d.body.is_some()
            {
                out.push(head.name.clone());
            }
            for a in &t.args {
                walk(v, a, out);
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    walk(v, body, out);
                }
            }
        }
        let base = fn_name.strip_suffix("$body").unwrap_or(fn_name);
        let mut out = Vec::new();
        if let Some(d) = v.decl(base)
            && let Some(body) = d.body.as_deref()
        {
            walk(v, body, &mut out);
        }
        out
    }

    /// Formats a `hi-mir` inlined block label (`inl<k1>_inl<k2>_<base>`) into the
    /// qualified inline-call path (`<callee1>.inl<k1>.<callee2>.inl<k2>.<base>`).
    fn format_mir_block_label(
        v: &DomainView,
        fn_mir: &hi_mir::Function,
        label: &str,
    ) -> String {
        let mut rest = label;
        let mut sites = Vec::new();
        while let Some(after_inl) = rest.strip_prefix("inl") {
            let Some(us) = after_inl.find('_') else {
                break;
            };
            let num_part = &after_inl[..us];
            if num_part.is_empty() || !num_part.bytes().all(|b| b.is_ascii_digit()) {
                break;
            }
            if let Ok(site_id) = num_part.parse::<usize>()
                && site_id > 0
            {
                sites.push(site_id);
                rest = &after_inl[us + 1..];
            } else {
                break;
            }
        }
        if sites.is_empty() {
            return label.to_string();
        }
        let mut out = String::new();
        let mut cur_fn: Option<String> = None;
        for (depth, &site_id) in sites.iter().enumerate() {
            let callee = if depth == 0 {
                fn_mir
                    .inlines
                    .get(site_id - 1)
                    .map(|sc| sc.callee.clone())
            } else if let Some(ref prev) = cur_fn {
                let callees = direct_user_callees(v, prev);
                callees.get(site_id - 1).map(|c| format!("{c}$body"))
            } else {
                None
            };
            if let Some(name) = callee {
                out.push_str(&name);
                out.push('.');
                cur_fn = Some(name);
            } else {
                cur_fn = None;
            }
            let _ = write!(out, "inl{site_id}.");
        }
        out.push_str(rest);
        out
    }

    fn check_spec_fn(
        v: &DomainView,
        fn_mir: &hi_mir::Function,
        window: usize,
    ) -> (u64, Option<String>) {
        use hi_mir::{Opcode, TermKind as MirTermKind, Value as MirValue};
        let mut block_idx: DetHashMap<&str, usize> = det_map();
        for (i, b) in fn_mir.blocks.iter().enumerate() {
            block_idx.insert(&b.label, i);
        }
        let mut speculative: Vec<Vec<bool>> = fn_mir
            .blocks
            .iter()
            .map(|b| vec![false; b.insts.len()])
            .collect();

        fn reach(
            fn_mir: &hi_mir::Function,
            block_idx: &DetHashMap<&str, usize>,
            bi: usize,
            mut budget: usize,
            seen: &mut [usize],
            speculative: &mut [Vec<bool>],
        ) {
            if budget == 0 || seen[bi] >= budget {
                return;
            }
            seen[bi] = budget;
            let b = &fn_mir.blocks[bi];
            for (i, ins) in b.insts.iter().enumerate() {
                if budget == 0 || ins.op == Opcode::Fence {
                    return;
                }
                speculative[bi][i] = true;
                budget -= 1;
            }
            match b.term.kind {
                MirTermKind::Branch => {
                    if let Some(&ti) = block_idx.get(b.term.then_label.as_str()) {
                        reach(fn_mir, block_idx, ti, budget, seen, speculative);
                    }
                }
                MirTermKind::If => {
                    if let Some(&ti) = block_idx.get(b.term.then_label.as_str()) {
                        reach(fn_mir, block_idx, ti, budget, seen, speculative);
                    }
                    if let Some(&ei) = block_idx.get(b.term.else_label.as_str()) {
                        reach(fn_mir, block_idx, ei, budget, seen, speculative);
                    }
                }
                _ => {}
            }
        }

        for b in &fn_mir.blocks {
            if b.term.kind == MirTermKind::If {
                let mut seen = vec![0usize; fn_mir.blocks.len()];
                if let Some(&ti) = block_idx.get(b.term.then_label.as_str()) {
                    reach(fn_mir, &block_idx, ti, window, &mut seen, &mut speculative);
                }
                if let Some(&ei) = block_idx.get(b.term.else_label.as_str()) {
                    reach(fn_mir, &block_idx, ei, window, &mut seen, &mut speculative);
                }
            }
        }

        const ATTACKER: u8 = 1;
        const TRANSIENT: u8 = 2;
        let mut flags: DetHashMap<u32, u8> = det_map();
        let use_flag = |v: MirValue, flags: &DetHashMap<u32, u8>| -> u8 {
            match v {
                MirValue::VReg(id) => flags.get(&id).copied().unwrap_or(0),
                _ => 0,
            }
        };

        let mut loads;
        let mut leak: Option<String> = None;
        loop {
            let mut changed = false;
            loads = 0;
            for (bi, b) in fn_mir.blocks.iter().enumerate() {
                for (i, ins) in b.insts.iter().enumerate() {
                    let f = match ins.op {
                        Opcode::LoadParam | Opcode::Argv => ATTACKER,
                        Opcode::Load | Opcode::LoadByte => {
                            loads += 1;
                            let addr = use_flag(ins.a, &flags) | use_flag(ins.b, &flags);
                            if speculative[bi][i] && (addr & TRANSIENT) != 0 && leak.is_none() {
                                let block_label = format_mir_block_label(v, fn_mir, &b.label);
                                leak = Some(format!(
                                    "a load in block {block_label} indexes memory with a value loaded under misspeculation, transmitting it through the cache (bounds-check bypass); insert a fence or index the second access by a value the bounds check covers"
                                ));
                            }
                            let mut out_f = addr & ATTACKER;
                            if speculative[bi][i] && (use_flag(ins.b, &flags) & ATTACKER) != 0 {
                                out_f |= TRANSIENT;
                            }
                            out_f
                        }
                        Opcode::Call => ins
                            .args
                            .iter()
                            .fold(0u8, |acc, &a| acc | use_flag(a, &flags)),
                        _ => {
                            let mut acc = use_flag(ins.a, &flags)
                                | use_flag(ins.b, &flags)
                                | use_flag(ins.c, &flags)
                                | use_flag(ins.d, &flags);
                            if let Some(ref phis) = ins.phi {
                                for p in phis.iter() {
                                    acc |= use_flag(p.value, &flags);
                                }
                            }
                            for &a in &ins.args {
                                acc |= use_flag(a, &flags);
                            }
                            acc
                        }
                    };
                    if let MirValue::VReg(id) = ins.dst {
                        let cur = flags.get(&id).copied().unwrap_or(0);
                        if (cur | f) != cur {
                            flags.insert(id, cur | f);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        (loads, leak)
    }

    pub fn spec_ct_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let fs = local_attributed(v, "spec_ct");
        if fs.is_empty() {
            return Ok(None);
        }
        let m = native::lower(v, &v.data, 4).map_err(|e| {
            diagnostic(
                CHECKS_CODE,
                fs[0].span,
                format!("spec-ct-check compiles the module: {e}"),
            )
        })?;
        let mut loads = JsonMap::new();
        for fn_mir in &m.functions {
            let (n, leak) = check_spec_fn(v, fn_mir, SPEC_WINDOW);
            let name = fn_mir
                .name
                .strip_suffix("$body")
                .unwrap_or(&fn_mir.name)
                .to_string();
            if let Some(msg) = leak {
                return Err(diagnostic(
                    CHECKS_CODE,
                    fs[0].span,
                    format!("the compiled code of {name}: {msg}"),
                )
                .into());
            }
            loads.insert(name, json!(n));
        }
        Ok(Some(outcome_check(json!({
            "loads": loads,
            "window": SPEC_WINDOW as u64,
        }))))
    }

    // --- 4f. `ml-cost-model` ---

    const COST_LEVELS: &[usize] = &[0, 1, 2, 3, 4];
    const INTERP_FUEL: usize = 1 << 22;

    pub fn ml_cost_model(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let r = ValueReader::new(v, CHECKS_CODE);
        let globals = v.globals_of_type("std::codegen::CostModel");
        if globals.is_empty() {
            return Ok(None);
        }
        let mut fields = JsonMap::new();
        for gl in globals {
            let at = gl.decl.span;
            let per_inst = r.int_field(&gl.value, "perInstruction", at)?;
            let per_block = r.int_field(&gl.value, "perBlock", at)?;
            let per_call = r.int_field(&gl.value, "perCall", at)?;
            let per_load = r.int_field(&gl.value, "perLoad", at)?;

            let mut predicted: BTreeMap<String, i64> = BTreeMap::new();
            let mut measured: BTreeMap<String, i64> = BTreeMap::new();
            let mut valid = DetHashSet::default();
            let mut suggested: Option<(usize, i64)> = None;
            let mut best: Option<(usize, i64)> = None;

            for &lvl in COST_LEVELS {
                let mod_mir = native::lower(v, &v.data, lvl).map_err(|e| {
                    diagnostic(
                        CHECKS_CODE,
                        at,
                        format!("ml-cost-model compiles the module at -O{lvl}: {e}"),
                    )
                })?;
                let (mut insts, mut blocks, mut calls, mut loads) = (0i64, 0i64, 0i64, 0i64);
                for fn_mir in &mod_mir.functions {
                    for b in &fn_mir.blocks {
                        blocks += 1;
                        insts += b.insts.len() as i64;
                        for ins in &b.insts {
                            match ins.op {
                                hi_mir::Opcode::Call => calls += 1,
                                hi_mir::Opcode::Load | hi_mir::Opcode::LoadByte => loads += 1,
                                _ => {}
                            }
                        }
                    }
                }
                let key = format!("O{lvl}");
                let p = per_inst * insts + per_block * blocks + per_call * calls + per_load * loads;
                predicted.insert(key.clone(), p);
                if suggested.is_none_or(|(_, bp)| p < bp) {
                    suggested = Some((lvl, p));
                }
                let run = hi_mir::interpret(&mod_mir, &[], INTERP_FUEL).map_err(|e| {
                    diagnostic(
                        CHECKS_CODE,
                        at,
                        format!("ml-cost-model measures the entry at -O{lvl}: {e}"),
                    )
                })?;
                let steps = run.steps as i64;
                measured.insert(key, steps);
                if native::emit(v, &v.data, lvl).is_ok() {
                    valid.insert(lvl);
                    if best.is_none_or(|(_, bs)| steps < bs) {
                        best = Some((lvl, steps));
                    }
                }
            }
            let Some((best_lvl, best_steps)) = best else {
                return Err(diagnostic(
                    CHECKS_CODE,
                    at,
                    "no optimization level of the module passes the backend's validation",
                )
                .into());
            };
            let sug_lvl = suggested.unwrap().0;
            let (chosen, source) = if valid.contains(&sug_lvl) {
                (sug_lvl, "model")
            } else {
                (best_lvl, "validated fallback")
            };
            let regret = (measured[&format!("O{chosen}")] - best_steps).max(0) as u64;
            fields.insert(
                gl.decl.name.clone(),
                json!({
                    "suggested_opt": sug_lvl as u64,
                    "chosen_opt": chosen as u64,
                    "source": source,
                    "regret_blocks": regret,
                    "predicted": predicted,
                    "measured_blocks": measured,
                }),
            );
        }
        Ok(Some(outcome_report_map(JsonValue::Object(fields))))
    }

    // --- 4g. `gradual-verify` ---

    fn within_span(s: Span, outer: Span) -> bool {
        s != Span::ZERO && s.file == outer.file && s.lo >= outer.lo && s.hi <= outer.hi
    }

    pub fn gradual_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let entry = entry_of(&v.data);
        let mut rows: Vec<(String, String, String, &'static str)> = Vec::new();
        for d in &v.data.decls {
            if d.name.contains("::") || d.kind != "fn" {
                continue;
            }
            let mut proved = true;
            for o in &v.data.obligations {
                if within_span(o.span, d.span)
                    && (!o.discharged || o.cert_hash == Hash::default())
                {
                    proved = false;
                }
            }
            let mode = if proved { "static" } else { "unproved" };
            for c in &d.contracts {
                if !matches!(c.kind.as_str(), "requires" | "ensures") {
                    continue;
                }
                rows.push((d.name.clone(), c.kind.clone(), c.text.clone(), mode));
            }
            if entry.is_some_and(|e| e.name == d.name) {
                for p in &d.params {
                    if let Some(ty) = p.ty.as_deref()
                        && ty.kind == TermKind::Refine
                    {
                        rows.push((
                            d.name.clone(),
                            format!("parameter {}", p.name),
                            format!("{ty}"),
                            "monitored at the program boundary",
                        ));
                    }
                }
            }
        }
        if rows.is_empty() {
            return Ok(None);
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        let mut fields = JsonMap::new();
        for (func, kind, text, mode) in rows {
            fields.insert(format!("{func} {kind} {text}"), json!(mode));
        }
        Ok(Some(outcome_report_map(JsonValue::Object(fields))))
    }

    // --- 4h. `isabelle-export` & `--emit isabelle` ---

    fn is_ident_char(c: char) -> bool {
        c == '_' || c == '\'' || c.is_ascii_alphanumeric()
    }

    fn applied_names(s: &str) -> Vec<String> {
        let chars: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < chars.len() {
            if !is_ident_char(chars[i]) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < chars.len()
                && (is_ident_char(chars[j])
                    || (chars[j] == ':' && j + 1 < chars.len() && chars[j + 1] == ':')
                    || (chars[j] == ':' && j > 0 && chars[j - 1] == ':'))
            {
                j += 1;
            }
            if j < chars.len() && chars[j] == '(' {
                out.push(chars[i..j].iter().collect());
            }
            i = j;
        }
        out
    }

    fn theorem_type_deps(v: &DomainView, d: &Decl) -> Vec<String> {
        let mut seen = BTreeSet::new();
        fn walk_t(v: &DomainView, d_name: &str, t: &Term, seen: &mut BTreeSet<String>) {
            if t.kind == TermKind::Var && t.name != d_name && v.decl(&t.name).is_some() {
                seen.insert(t.name.clone());
            }
            if let Some(ref f) = t.formula {
                for fname in applied_names(&f.to_string()) {
                    if v.decl(&fname).is_some() {
                        seen.insert(fname);
                    }
                }
            }
            for a in &t.args {
                walk_t(v, d_name, a, seen);
            }
            for b in &t.binds {
                if let Some(ty) = b.ty.as_deref() {
                    walk_t(v, d_name, ty, seen);
                }
            }
        }
        if let Some(res) = d.result.as_deref() {
            walk_t(v, &d.name, res, &mut seen);
        }
        for p in &d.params {
            if let Some(ty) = p.ty.as_deref() {
                walk_t(v, &d.name, ty, &mut seen);
            }
        }
        seen.into_iter().collect()
    }

    fn collect_proof_deps(p: &Proof, out: &mut BTreeSet<String>) {
        if p.kind == ProofKind::Rewrite
            && !p.formula.is_empty()
            && matches!(p.tactic.as_str(), "unfold" | "law")
        {
            out.insert(p.formula.clone());
        }
        for a in &p.args {
            collect_proof_deps(a, out);
        }
    }

    fn isa_name(n: &str) -> String {
        format!("hi_{}", n.replace("::", "_").replace('\'', "_"))
    }

    fn isa_op(op: &str) -> Option<&'static str> {
        Some(match op {
            "+" => "+",
            "-" => "-",
            "*" => "*",
            "/" | DIV_UNCHECKED => "div",
            "%" | MOD_UNCHECKED => "mod",
            "=" | "==" => "=",
            "≠" | "!=" => "≠",
            "<" => "<",
            "≤" | "<=" => "≤",
            ">" => ">",
            "≥" | ">=" => "≥",
            "&&" | "∧" => "∧",
            "||" | "∨" => "∨",
            _ => return None,
        })
    }

    fn isa_definition(md: &ModuleData, d: &Decl) -> Result<String, String> {
        let g = Dfg::build(md, d)
            .map_err(|e| format!("{} has no arithmetic definition to export: {e}", d.name))?;
        let params: Vec<String> = g.params.iter().map(|&p| isa_name(&g.nodes[p].name)).collect();
        fn render(g: &Dfg, d_name: &str, idx: usize) -> Result<String, String> {
            let n = &g.nodes[idx];
            let mut args = Vec::with_capacity(n.args.len());
            for &a in &n.args {
                args.push(render(g, d_name, a)?);
            }
            match n.kind {
                DfgKind::Param => Ok(isa_name(&n.name)),
                DfgKind::Const => {
                    if n.value < 0 {
                        Ok(format!("({})", n.value))
                    } else {
                        Ok(n.value.to_string())
                    }
                }
                DfgKind::Select => Ok(format!("(if {} then {} else {})", args[0], args[1], args[2])),
                DfgKind::Prim => {
                    if n.op == "neg" && args.len() == 1 {
                        return Ok(format!("(- {})", args[0]));
                    }
                    let Some(op) = isa_op(&n.op) else {
                        return Err(format!(
                            "{d_name} uses {}, which the export does not translate",
                            n.op
                        ));
                    };
                    if args.len() != 2 {
                        return Err(format!(
                            "{d_name} uses {}, which the export does not translate",
                            n.op
                        ));
                    }
                    Ok(format!("({} {op} {})", args[0], args[1]))
                }
                _ => Err(format!(
                    "{d_name} calls {}, which the export does not translate",
                    n.op
                )),
            }
        }
        let body = render(&g, &d.name, g.result)?;
        let sig = format!("{}int", "int ⇒ ".repeat(params.len()));
        let mut lhs_parts = vec![isa_name(&d.name)];
        lhs_parts.extend(params);
        Ok(format!(
            "definition {} :: \"{sig}\" where\n  \"{} = {body}\"\n",
            isa_name(&d.name),
            lhs_parts.join(" ")
        ))
    }

    fn isa_formula(s: &str) -> Result<String, String> {
        let rs: Vec<char> = s.chars().collect();
        let mut out = String::new();
        let mut depth: Vec<bool> = Vec::new();
        let mut i = 0usize;
        while i < rs.len() {
            let r = rs[i];
            match r {
                '(' => {
                    depth.push(false);
                    out.push('(');
                }
                ')' => {
                    if depth.pop().is_none() {
                        return Err(format!("unbalanced formula {s}"));
                    }
                    out.push(')');
                }
                ',' if depth.last().copied().unwrap_or(false) => {
                    out.push(' ');
                }
                c if is_ident_char(c) && !c.is_ascii_digit() => {
                    let mut j = i;
                    while j < rs.len() && (is_ident_char(rs[j]) || rs[j] == ':') {
                        j += 1;
                    }
                    let raw: String = rs[i..j].iter().collect();
                    let name = match raw.as_str() {
                        "true" => "True".to_string(),
                        "false" => "False".to_string(),
                        _ => isa_name(&raw),
                    };
                    if j < rs.len() && rs[j] == '(' {
                        out.push('(');
                        out.push_str(&name);
                        out.push(' ');
                        depth.push(true);
                        j += 1;
                    } else {
                        out.push_str(&name);
                    }
                    i = j;
                    continue;
                }
                '¬' => out.push_str("¬ "),
                other => out.push(other),
            }
            i += 1;
        }
        if !depth.is_empty() {
            return Err(format!("unbalanced formula {s}"));
        }
        Ok(out)
    }

    fn isa_method(p: &Proof, deps: &[String]) -> String {
        let simps: Vec<String> = deps.iter().map(|d| format!("{}_def", isa_name(d))).collect();
        let add = if simps.is_empty() {
            String::new()
        } else {
            format!(" add: {}", simps.join(" "))
        };
        match p.kind {
            ProofKind::Induction => {
                format!("by (induct {}) (simp_all{add})", isa_name(&p.tactic))
            }
            ProofKind::Simp | ProofKind::Rewrite => format!("by (simp{add})"),
            ProofKind::Refl => "by simp".to_string(),
            _ => {
                if !add.is_empty() {
                    format!("by (simp{add})")
                } else {
                    "by arith".to_string()
                }
            }
        }
    }

    type IsabelleExport = (String, BTreeMap<String, String>);

    fn export_isabelle(
        v: &DomainView,
        theory: &str,
    ) -> Result<Option<IsabelleExport>, DomainError> {
        let theorems: Vec<&Decl> = v
            .data
            .decls
            .iter()
            .filter(|d| matches!(d.kind.as_str(), "theorem" | "lemma") && d.proof.is_some())
            .collect();
        if theorems.is_empty() && v.data.obligations.is_empty() {
            return Ok(None);
        }
        let mut proved: DetHashMap<String, Vec<Obligation>> = det_map();
        let mut certs_by_hash = det_map();
        for c in &v.data.certificates {
            certs_by_hash.entry(c.content_hash()).or_insert(c);
        }
        for o in &v.data.obligations {
            if o.discharged
                && let Some(c) = certs_by_hash.get(&o.cert_hash)
                && hi_kernel::cert_replay::verify_certificate(c, &o.goal, &o.assumptions).is_ok()
            {
                proved.entry(o.goal.clone()).or_default().push(o.clone());
            }
        }
        let env = KEnv::build(&v.data, proved, &hi_kernel::ReplayOnlyHooks);
        let penv = hi_kernel::proofcheck::ProofEnv::new(&env);

        let mut defs: BTreeMap<String, String> = BTreeMap::new();
        let mut skipped: BTreeMap<String, String> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        let mut lemmas: Vec<String> = Vec::new();

        for d in theorems {
            if d.name.contains("::") {
                continue;
            }
            let (stmt_str, hyps_strs) =
                if let Some(goal) = hi_kernel::proofcheck::theorem_goal(d) {
                    let pctx = hi_kernel::proofcheck::decl_context(d);
                    let hs: Vec<String> = pctx.hyps.iter().map(|h| h.to_string()).collect();
                    (goal.to_string(), hs)
                } else if let Some(res) = d.result.as_deref() {
                    (res.to_string(), Vec::new())
                } else {
                    continue;
                };
            if stmt_str.is_empty() {
                continue;
            }
            let type_deps = theorem_type_deps(v, d);
            let mut pdeps_set = BTreeSet::new();
            if let Some(p) = d.proof.as_deref() {
                collect_proof_deps(p, &mut pdeps_set);
            }
            let proof_deps: Vec<String> = pdeps_set.into_iter().collect();
            let mut fns = type_deps;
            fns.extend(proof_deps.iter().cloned());

            let mut ok = true;
            for f in fns {
                let Some(fd) = v.decl(&f) else { continue };
                if fd.kind != "fn" || defs.contains_key(&f) {
                    continue;
                }
                match isa_definition(&v.data, fd) {
                    Ok(def) => {
                        defs.insert(f.clone(), def);
                        order.push(f);
                    }
                    Err(e) => {
                        skipped.insert(d.name.clone(), e);
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let stmt = match isa_formula(&stmt_str) {
                Ok(s) => s,
                Err(e) => {
                    skipped.insert(d.name.clone(), e);
                    continue;
                }
            };
            let mut b = String::new();
            let _ = writeln!(b, "lemma {}:", isa_name(&d.name));
            let vars: Vec<String> = d
                .params
                .iter()
                .filter(|p| {
                    p.ty.as_deref().is_some_and(|t| {
                        t.kind == TermKind::Con && matches!(t.name.as_str(), "Int" | "Nat")
                    })
                })
                .map(|p| isa_name(&p.name))
                .collect();
            if !vars.is_empty() {
                let _ = writeln!(b, "  fixes {} :: int", vars.join(" "));
            }
            for h in &hyps_strs {
                let hf = isa_formula(h).map_err(DomainError::Message)?;
                let _ = writeln!(b, "  assumes \"{hf}\"");
            }
            let method = isa_method(d.proof.as_deref().unwrap(), &proof_deps);
            let _ = writeln!(b, "  shows \"{stmt}\"\n  {method}");
            penv.check_theorem(d).map_err(|e| {
                DomainError::Message(format!(
                    "proof: {} does not replay before export: {e}",
                    d.name
                ))
            })?;
            lemmas.push(b);
        }

        let mut out = format!("theory {theory}\n  imports Main\nbegin\n\n");
        for f in &order {
            out.push_str(&defs[f]);
            out.push('\n');
        }
        for lm in &lemmas {
            out.push_str(lm);
            out.push('\n');
        }
        out.push_str("end\n");
        Ok(Some((out, skipped)))
    }

    pub fn isabelle_export(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some((thy, skipped)) = export_isabelle(v, "Exported")? else {
            return Ok(None);
        };
        Ok(Some(outcome_check(
            json!({ "theory": thy, "not_exported": skipped }),
        )))
    }

    pub fn emit_isabelle(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let Some((thy, _)) = export_isabelle(v, "Exported")? else {
            return Err(DomainError::Message("--emit isabelle needs a theorem".to_string()));
        };
        Ok(thy.into_bytes())
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::embedded",
        subject: "std::embedded operation or FpSpec, polymorphic, @[corecursive] or @[spec_ct] function, CostModel, contract or theorem for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "sync-clock-check", class: DomainClass::Check, run: sync_clock_check },
            DomainPassSpec { name: "reactor-schedule", class: DomainClass::Report, run: reactor_schedule },
            DomainPassSpec { name: "intermittent-checkpoint", class: DomainClass::Report, run: intermittent_checkpoint },
            DomainPassSpec { name: "fp-check", class: DomainClass::Check, run: fp_check },
            DomainPassSpec { name: "precision-tune", class: DomainClass::Report, run: precision_tune },
            DomainPassSpec { name: "higher-rank-elab", class: DomainClass::Report, run: higher_rank_elab },
            DomainPassSpec { name: "guard-check", class: DomainClass::Check, run: guard_check },
            DomainPassSpec { name: "spec-ct-check", class: DomainClass::Check, run: spec_ct_check },
            DomainPassSpec { name: "ml-cost-model", class: DomainClass::Report, run: ml_cost_model },
            DomainPassSpec { name: "gradual-verify", class: DomainClass::Report, run: gradual_verify },
            DomainPassSpec { name: "isabelle-export", class: DomainClass::Artifact, run: isabelle_export },
            DomainPassSpec { name: "energy-grade", class: DomainClass::Report, run: energy_grade },
        ],
        emitters: &[DomainEmitterSpec { name: "isabelle", emit: emit_isabelle }],
    };
}

// ===========================================================================
// 6. `link` domain table (4 passes: `mold-link`, `bisection-link-verify`,
//    `scheduler-combinatorial`, `rl-suggest-validate`)
// ===========================================================================

mod link_dom {
    use super::*;
    use hi_codegen::{LinkObject, LinkSection, SymSection, Unit};
    use rayon::prelude::*;

    const LINK_CODE: &str = "domain-link";
    const SCHED_CODE: &str = "domain-combsched";
    const TRIPLE: &str = "x86_64-unknown-linux-gnu";
    const SHT_NOBITS: u32 = 8;
    const SHT_NOTE: u32 = 7;
    const SHF_ALLOC: u64 = 0x2;
    const STT_FUNC: u8 = 2;
    const MAX_EXACT: usize = 12;

    // --- Minimal independent ELF64 section reader for linked executables ---

    #[derive(Clone)]
    struct ElfSection {
        sh_type: u32,
        flags: u64,
        addr: u64,
        offset: u64,
        size: u64,
    }

    struct ElfImage<'a> {
        bytes: &'a [u8],
        sections: BTreeMap<String, ElfSection>,
    }

    impl<'a> ElfImage<'a> {
        fn parse(bytes: &'a [u8]) -> Result<Self, String> {
            if bytes.len() < 64 || &bytes[..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
                return Err("link: the executable is not a readable ELF file".to_string());
            }
            let e_shoff = u64::from_le_bytes(bytes[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(bytes[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(bytes[60..62].try_into().unwrap()) as usize;
            let e_shstrndx = u16::from_le_bytes(bytes[62..64].try_into().unwrap()) as usize;
            if e_shentsize < 64
                || e_shnum == 0
                || e_shstrndx >= e_shnum
                || e_shoff
                    .checked_add(e_shnum * e_shentsize)
                    .is_none_or(|end| end > bytes.len())
            {
                return Err("link: truncated ELF section header table".to_string());
            }
            let shstr_off_hdr = e_shoff + e_shstrndx * e_shentsize;
            let shstr_offset =
                u64::from_le_bytes(bytes[shstr_off_hdr + 24..shstr_off_hdr + 32].try_into().unwrap())
                    as usize;
            let shstr_size =
                u64::from_le_bytes(bytes[shstr_off_hdr + 32..shstr_off_hdr + 40].try_into().unwrap())
                    as usize;
            if shstr_offset + shstr_size > bytes.len() {
                return Err("link: truncated ELF shstrtab".to_string());
            }
            let shstr = &bytes[shstr_offset..shstr_offset + shstr_size];
            let mut sections = BTreeMap::new();
            for i in 0..e_shnum {
                let h = e_shoff + i * e_shentsize;
                let sh_name = u32::from_le_bytes(bytes[h..h + 4].try_into().unwrap()) as usize;
                let sh_type = u32::from_le_bytes(bytes[h + 4..h + 8].try_into().unwrap());
                let flags = u64::from_le_bytes(bytes[h + 8..h + 16].try_into().unwrap());
                let addr = u64::from_le_bytes(bytes[h + 16..h + 24].try_into().unwrap());
                let offset = u64::from_le_bytes(bytes[h + 24..h + 32].try_into().unwrap());
                let size = u64::from_le_bytes(bytes[h + 32..h + 40].try_into().unwrap());
                let name = if sh_name < shstr.len() {
                    let end = shstr[sh_name..]
                        .iter()
                        .position(|&b| b == 0)
                        .map_or(shstr.len(), |p| sh_name + p);
                    String::from_utf8_lossy(&shstr[sh_name..end]).into_owned()
                } else {
                    String::new()
                };
                sections.insert(
                    name,
                    ElfSection {
                        sh_type,
                        flags,
                        addr,
                        offset,
                        size,
                    },
                );
            }
            Ok(Self { bytes, sections })
        }

        fn file_offset(&self, name: &str, addr: u64, n: u64) -> Option<usize> {
            let s = self.sections.get(name)?;
            if s.sh_type == SHT_NOBITS || addr < s.addr || addr + n > s.addr + s.size {
                return None;
            }
            let off = (s.offset + (addr - s.addr)) as usize;
            if off + (n as usize) <= self.bytes.len() {
                Some(off)
            } else {
                None
            }
        }

        fn section_data(&self, name: &str) -> Option<&'a [u8]> {
            let s = self.sections.get(name)?;
            if s.sh_type == SHT_NOBITS {
                return None;
            }
            let start = s.offset as usize;
            let end = start.checked_add(s.size as usize)?;
            self.bytes.get(start..end)
        }
    }

    struct LinkProgram<'a> {
        decl_span: Span,
        view: &'a DomainView,
        inputs: Vec<LinkObject>,
        manifest: Vec<u8>,
        image: Vec<u8>,
    }

    fn build_link<'a>(v: &'a DomainView, decl_span: Span) -> Result<LinkProgram<'a>, String> {
        let obj = native::emit(v, &v.data, 4).map_err(|e| format!("link: compiling the module: {e}"))?;
        let opts = native::options(4)?;
        let encoded = hi_kernel::encode_module_data(&v.data);
        let digest = Hash::bytes(&encoded);
        let mut u = Unit::new(TRIPLE, &obj, digest.as_bytes());
        u.cpu = opts.cpu;
        let data = hi_codegen::emit_object(&u).map_err(|e| format!("link: writing the object: {e}"))?;
        let input = LinkObject::read_elf(&format!("{}.o", v.data.module), &data)
            .map_err(|e| format!("link: reading the object back: {e}"))?;
        let image = hi_codegen::emit_executable(&u, &[])
            .map_err(|e| format!("link: linking: {e}"))?;
        Ok(LinkProgram {
            decl_span,
            view: v,
            inputs: vec![input],
            manifest: digest.as_bytes().to_vec(),
            image,
        })
    }

    fn extract_link(v: &DomainView) -> Result<Option<LinkProgram<'_>>, DomainError> {
        let at = local_attributed(v, "verify_link").into_iter().next();
        let Some(at) = at else {
            return Ok(None);
        };
        let g = build_link(v, at.span)
            .map_err(|e| diagnostic(LINK_CODE, at.span, e))?;
        Ok(Some(g))
    }

    fn skipped_sec(s: &LinkSection) -> bool {
        matches!(
            s.name.as_str(),
            ".note.gnu.build-id" | ".comment" | ".note.GNU-stack"
        ) || (s.sh_type == SHT_NOTE && s.name == ".note.gnu.property")
    }

    fn output_sec_name(name: &str) -> String {
        if name == ".text.vectors" {
            return name.to_string();
        }
        for base in [".text", ".rodata", ".data", ".bss"] {
            if name == base || name.starts_with(&format!("{base}.")) {
                return base.to_string();
            }
        }
        name.to_string()
    }

    struct LinkLayout {
        out: BTreeMap<(usize, usize), String>,
        off: BTreeMap<(usize, usize), u64>,
    }

    struct Patch {
        off: usize,
        data: Vec<u8>,
    }

    type SymbolTableResult = (Vec<BTreeMap<usize, u64>>, BTreeMap<String, u64>);

    fn reloc_width(typ: u32) -> u64 {
        match typ {
            1 | 24 => 8,
            _ => 4,
        }
    }

    impl<'a> LinkProgram<'a> {
        fn layout(&self) -> LinkLayout {
            let mut out = BTreeMap::new();
            let mut off = BTreeMap::new();
            let mut size: BTreeMap<String, u64> = BTreeMap::new();
            for (oi, o) in self.inputs.iter().enumerate() {
                for (si, s) in o.sections.iter().enumerate() {
                    if skipped_sec(s) {
                        continue;
                    }
                    let name = output_sec_name(&s.name);
                    let a = s.align.max(1);
                    let cur = size.get(&name).copied().unwrap_or(0);
                    let aligned = cur.div_ceil(a) * a;
                    out.insert((oi, si), name.clone());
                    off.insert((oi, si), aligned);
                    size.insert(name, aligned + s.byte_size());
                }
            }
            LinkLayout { out, off }
        }

        fn symbols(
            &self,
            l: &LinkLayout,
            im: &ElfImage<'_>,
        ) -> Result<SymbolTableResult, String> {
            let mut globals: BTreeMap<String, u64> = BTreeMap::new();
            let mut addrs = vec![BTreeMap::new(); self.inputs.len()];
            for (oi, o) in self.inputs.iter().enumerate() {
                for (si, s) in o.symbols.iter().enumerate() {
                    let addr = match s.section {
                        SymSection::Abs => s.value,
                        SymSection::Section(sec_idx) => {
                            let Some(name) = l.out.get(&(oi, sec_idx)) else {
                                continue;
                            };
                            let Some(sec) = im.sections.get(name) else {
                                continue;
                            };
                            sec.addr + l.off[&(oi, sec_idx)] + s.value
                        }
                        SymSection::Undef => continue,
                    };
                    addrs[oi].insert(si, addr);
                    if s.global {
                        if globals.contains_key(&s.name) {
                            return Err(format!("link: {} defines {} a second time", o.name, s.name));
                        }
                        globals.insert(s.name.clone(), addr);
                    }
                }
            }
            for (oi, o) in self.inputs.iter().enumerate() {
                for (si, s) in o.symbols.iter().enumerate() {
                    if s.section != SymSection::Undef || s.name.is_empty() {
                        continue;
                    }
                    let Some(&a) = globals.get(&s.name) else {
                        return Err(format!(
                            "link: {} refers to {}, which no input defines",
                            o.name, s.name
                        ));
                    };
                    addrs[oi].insert(si, a);
                }
            }
            Ok((addrs, globals))
        }

        fn relocate_sec(
            o: &LinkObject,
            oi: usize,
            si: usize,
            l: &LinkLayout,
            im: &ElfImage<'_>,
            addrs: &[BTreeMap<usize, u64>],
        ) -> Result<Vec<Patch>, String> {
            let s = &o.sections[si];
            let Some(name) = l.out.get(&(oi, si)) else {
                return Ok(Vec::new());
            };
            let Some(sec) = im.sections.get(name) else {
                return Ok(Vec::new());
            };
            if (sec.flags & SHF_ALLOC) == 0 || name == ".eh_frame" {
                return Ok(Vec::new());
            }
            if o.machine != hi_codegen::EM_X86_64 {
                return Err(format!("link: {} is not an x86-64 object", o.name));
            }
            let base = sec.addr + l.off[&(oi, si)];
            let mut out = Vec::with_capacity(s.relocs.len());
            for r in &s.relocs {
                let Some(sym_idx) = r.symbol else { continue };
                let Some(&sym_addr) = addrs[oi].get(&sym_idx) else {
                    return Err(format!(
                        "link: {}: a relocation in {} refers to a symbol in an unplaced section",
                        o.name, s.name
                    ));
                };
                let p = base + r.offset;
                let v = (sym_addr as i64).wrapping_add(r.addend);
                let word: Vec<u8> = match r.r_type {
                    1 => (v as u64).to_le_bytes().to_vec(),
                    24 => (v.wrapping_sub(p as i64) as u64).to_le_bytes().to_vec(),
                    2 | 4 => {
                        let d = v - (p as i64);
                        if !(-(1i64 << 31)..(1i64 << 31)).contains(&d) {
                            return Err(format!(
                                "link: {}: a 32-bit PC-relative relocation in {} overflows",
                                o.name, s.name
                            ));
                        }
                        (d as i32).to_le_bytes().to_vec()
                    }
                    10 | 11 => (v as u32).to_le_bytes().to_vec(),
                    other => {
                        return Err(format!(
                            "link: {}: relocation type {other} in {}",
                            o.name, s.name
                        ));
                    }
                };
                let Some(off) = im.file_offset(name, p, word.len() as u64) else {
                    return Err(format!(
                        "link: {}: a relocation in {} falls outside {name}",
                        o.name, s.name
                    ));
                };
                out.push(Patch { off, data: word });
            }
            Ok(out)
        }

        fn parallel_link(&self) -> Result<JsonValue, DomainError> {
            let l = self.layout();
            let im = ElfImage::parse(&self.image).map_err(DomainError::Message)?;
            let (addrs, globals) = self.symbols(&l, &im).map_err(DomainError::Message)?;
            let mut jobs = Vec::new();
            for (oi, o) in self.inputs.iter().enumerate() {
                for (si, s) in o.sections.iter().enumerate() {
                    if !s.relocs.is_empty() {
                        jobs.push((oi, si));
                    }
                }
            }
            let results: Vec<Result<Vec<Patch>, String>> = jobs
                .par_iter()
                .map(|&(oi, si)| Self::relocate_sec(&self.inputs[oi], oi, si, &l, &im, &addrs))
                .collect();
            let mut all_patches = Vec::new();
            for res in results {
                all_patches.extend(res.map_err(DomainError::Message)?);
            }
            let mut out = self.image.clone();
            for p in &all_patches {
                for b in &mut out[p.off..p.off + p.data.len()] {
                    *b = 0;
                }
            }
            for p in &all_patches {
                out[p.off..p.off + p.data.len()].copy_from_slice(&p.data);
            }
            if let Some(i) = out
                .iter()
                .zip(self.image.iter())
                .position(|(a, b)| a != b)
            {
                return Err(diagnostic(
                    LINK_CODE,
                    self.decl_span,
                    format!(
                        "the parallel relocation differs from the linker's image at file offset {i:#x}"
                    ),
                )
                .into());
            }
            let again = build_link(self.view, self.decl_span).map_err(DomainError::Message)?;
            if again.image != self.image {
                return Err(diagnostic(
                    LINK_CODE,
                    self.decl_span,
                    "two links of the module differ: the linker is not deterministic",
                )
                .into());
            }
            let secs: usize = self.inputs.iter().map(|o| o.sections.len()).sum();
            Ok(json!({
                "digest": Hash::bytes(&self.image).to_string(),
                "bytes": self.image.len() as u64,
                "inputs": self.inputs.len() as u64,
                "sections": secs as u64,
                "symbols": globals.len() as u64,
                "relocations": all_patches.len() as u64,
            }))
        }

        fn check_notes(&self, im: &ElfImage<'_>) -> Result<(), DomainError> {
            let desc = |name: &str| -> Result<&[u8], DomainError> {
                let Some(data) = im.section_data(name) else {
                    return Err(diagnostic(
                        LINK_CODE,
                        self.decl_span,
                        format!("the executable has no {name}"),
                    )
                    .into());
                };
                if data.len() < 12 {
                    return Err(diagnostic(
                        LINK_CODE,
                        self.decl_span,
                        format!("the executable's {name} is unreadable"),
                    )
                    .into());
                }
                let namesz = u32::from_le_bytes(data[0..4].try_into().unwrap()) as usize;
                let descsz = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
                let at = 12 + ((namesz + 3) & !3);
                if at + descsz > data.len() {
                    return Err(diagnostic(
                        LINK_CODE,
                        self.decl_span,
                        format!("the executable's {name} is malformed"),
                    )
                    .into());
                }
                Ok(&data[at..at + descsz])
            };
            let m = desc(".note.hilang.manifest")?;
            if m != self.manifest.as_slice() {
                return Err(diagnostic(
                    LINK_CODE,
                    self.decl_span,
                    "the executable's manifest note is not the object's manifest",
                )
                .into());
            }
            let id = desc(".note.gnu.build-id")?;
            let want = Hash::bytes(&self.manifest);
            if id != want.as_bytes() {
                return Err(diagnostic(
                    LINK_CODE,
                    self.decl_span,
                    "the executable's build ID is not the content address of its manifest",
                )
                .into());
            }
            Ok(())
        }

        fn revalidate(&self) -> Result<JsonValue, DomainError> {
            let im = ElfImage::parse(&self.image).map_err(DomainError::Message)?;
            self.check_notes(&im)?;
            let l = self.layout();
            let (addrs, _) = self.symbols(&l, &im).map_err(DomainError::Message)?;
            struct FnLoc {
                name: String,
                obj: usize,
                sec: usize,
                value: u64,
                size: u64,
                addr: u64,
            }
            let mut fns = Vec::new();
            for (oi, o) in self.inputs.iter().enumerate() {
                for (si, s) in o.symbols.iter().enumerate() {
                    if s.sym_type != STT_FUNC || s.size == 0 {
                        continue;
                    }
                    let SymSection::Section(sec_idx) = s.section else {
                        continue;
                    };
                    let Some(&a) = addrs[oi].get(&si) else {
                        continue;
                    };
                    fns.push(FnLoc {
                        name: s.name.clone(),
                        obj: oi,
                        sec: sec_idx,
                        value: s.value,
                        size: s.size,
                        addr: a,
                    });
                }
            }
            fns.sort_by_key(|f| f.addr);
            let matches = |f: &FnLoc| -> bool {
                let sec = &self.inputs[f.obj].sections[f.sec];
                let start = f.value as usize;
                let end = start + (f.size as usize);
                if end > sec.data.len() {
                    return false;
                }
                let mut want = sec.data[start..end].to_vec();
                let Some(out_name) = l.out.get(&(f.obj, f.sec)) else {
                    return false;
                };
                let Some(off) = im.file_offset(out_name, f.addr, f.size) else {
                    return false;
                };
                let mut got = self.image[off..off + (f.size as usize)].to_vec();
                for r in &sec.relocs {
                    let lo = r.offset;
                    let hi = r.offset + reloc_width(r.r_type);
                    if hi <= f.value || lo >= f.value + f.size {
                        continue;
                    }
                    for pos in lo.max(f.value)..hi.min(f.value + f.size) {
                        let idx = (pos - f.value) as usize;
                        want[idx] = 0;
                        got[idx] = 0;
                    }
                }
                want == got
            };
            let prefix_ok = |k: usize| fns[..k].iter().all(&matches);
            if !prefix_ok(fns.len()) {
                let (mut lo, mut hi) = (0usize, fns.len());
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if prefix_ok(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let f = &fns[hi - 1];
                return Err(diagnostic(
                    LINK_CODE,
                    self.decl_span,
                    format!(
                        "after layout the code of {} at {:#x} is not the validated code of {}",
                        f.name, f.addr, self.inputs[f.obj].name
                    ),
                )
                .into());
            }
            Ok(json!({
                "functions": fns.len() as u64,
                "manifest": Hash::bytes(&self.manifest).to_string(),
            }))
        }
    }

    pub fn mold_link(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(g) = extract_link(v)? else {
            return Ok(None);
        };
        let r = g.parallel_link()?;
        Ok(Some(outcome_report_map(r)))
    }

    pub fn bisection_link_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(g) = extract_link(v)? else {
            return Ok(None);
        };
        let r = g.revalidate()?;
        Ok(Some(outcome_check(r)))
    }

    // --- Combinatorial scheduling (`scheduler-combinatorial`, `rl-suggest-validate`) ---

    struct SchedRegion {
        function: String,
        block: String,
        insts: Vec<hi_mir::Inst>,
        succ: Vec<Vec<usize>>,
        latency: Vec<usize>,
        defs: Vec<i64>,
        uses: Vec<Vec<u32>>,
        limit: usize,
        list: Vec<usize>,
    }

    fn is_sched_barrier(inst: &hi_mir::Inst, pure: &DetHashSet<String>) -> bool {
        use hi_mir::Opcode;
        hi_mir::has_side_effect(inst, pure)
            || matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::LoadParam
                    | Opcode::Alloc
                    | Opcode::HeapMark
                    | Opcode::Argv
                    | Opcode::Call
                    | Opcode::CallIndirect
                    | Opcode::Vector
            )
    }

    fn extract_sched_regions(v: &DomainView) -> Result<Option<(Span, Vec<SchedRegion>)>, DomainError> {
        let decls = local_attributed(v, "schedule");
        if decls.is_empty() {
            return Ok(None);
        }
        let span = decls[0].span;
        let mut m = native::lower(v, &v.data, 4).map_err(|e| {
            diagnostic(
                SCHED_CODE,
                span,
                format!("the scheduling passes compile the module: {e}"),
            )
        })?;
        let mut rep = hi_mir::Report::default();
        hi_mir::lower_from_ssa(&mut m, &mut rep).map_err(|e| {
            diagnostic(
                SCHED_CODE,
                span,
                format!("the scheduling passes compile the module: {e}"),
            )
        })?;
        let rf = hi_mir::reg_file_of(&m);
        let limit = if rf.fp_avail != 0 {
            (rf.avail & !rf.fp_avail).count_ones() as usize
        } else {
            rf.avail.count_ones() as usize
        }
        .saturating_sub(4)
        .max(1);
        let pure = hi_mir::removable_calls(&m);

        let mut regions = Vec::new();
        for fn_mir in &m.functions {
            for b in &fn_mir.blocks {
                let mut start = 0usize;
                for i in 0..=b.insts.len() {
                    if i == b.insts.len() || is_sched_barrier(&b.insts[i], &pure) {
                        if i - start > 2
                            && let Some(r) = build_region(
                                &fn_mir.name,
                                &b.label,
                                &b.insts[start..i],
                                limit,
                            )
                        {
                            regions.push(r);
                        }
                        start = i + 1;
                    }
                }
            }
        }
        Ok(Some((span, regions)))
    }

    fn build_region(
        function: &str,
        block: &str,
        insts: &[hi_mir::Inst],
        limit: usize,
    ) -> Option<SchedRegion> {
        use hi_mir::Value as MVal;
        let n = insts.len();
        let mut succ = vec![Vec::<usize>::new(); n];
        let mut preds = vec![0usize; n];
        let mut add_edge = |u: usize, v: usize| {
            if !succ[u].contains(&v) {
                succ[u].push(v);
                preds[v] += 1;
            }
        };
        let mut last_def: DetHashMap<u32, usize> = det_map();
        let mut uses_since: DetHashMap<u32, Vec<usize>> = det_map();
        let mut defs = vec![-1i64; n];
        let mut uses = vec![Vec::<u32>::new(); n];
        let mut latency = vec![1usize; n];

        for (i, inst) in insts.iter().enumerate() {
            latency[i] = hi_mir::op_cost(inst.op).max(1) as usize;
            let mut seen = det_set();
            hi_mir::for_each_use(inst, |val| {
                if let MVal::VReg(r) = val
                    && seen.insert(r)
                {
                    uses[i].push(r);
                    if let Some(&d) = last_def.get(&r) {
                        add_edge(d, i);
                    }
                    uses_since.entry(r).or_default().push(i);
                }
            });
            if matches!(inst.dst, MVal::StackSlot(_)) {
                return None;
            }
            if let MVal::VReg(r) = inst.dst {
                defs[i] = r as i64;
                if let Some(us) = uses_since.get(&r) {
                    for &u in us {
                        if u != i {
                            add_edge(u, i);
                        }
                    }
                }
                if let Some(&d) = last_def.get(&r) {
                    add_edge(d, i);
                }
                last_def.insert(r, i);
                uses_since.remove(&r);
            }
        }

        // Critical-path list schedule matching hi-mir's scheduler.
        let mut height = vec![0usize; n];
        for i in (0..n).rev() {
            let h = succ[i].iter().map(|&s| height[s]).max().unwrap_or(0);
            height[i] = h + latency[i];
        }
        let mut indeg = preds;
        let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut list = Vec::with_capacity(n);
        let mut earliest = vec![0usize; n];
        let mut cycle = 0usize;
        while !ready.is_empty() {
            ready.sort_by(|&a, &b| {
                let a_now = earliest[a] <= cycle;
                let b_now = earliest[b] <= cycle;
                b_now
                    .cmp(&a_now)
                    .then_with(|| height[b].cmp(&height[a]))
                    .then_with(|| a.cmp(&b))
            });
            let pick = ready.remove(0);
            cycle = cycle.max(earliest[pick]) + 1;
            list.push(pick);
            for &s in &succ[pick] {
                earliest[s] = earliest[s].max(cycle - 1 + latency[pick]);
                indeg[s] -= 1;
                if indeg[s] == 0 {
                    ready.push(s);
                }
            }
        }
        if list.len() != n {
            return None;
        }
        Some(SchedRegion {
            function: function.to_string(),
            block: block.to_string(),
            insts: insts.to_vec(),
            succ,
            latency,
            defs,
            uses,
            limit,
            list,
        })
    }

    fn evaluate_order(r: &SchedRegion, order: &[usize]) -> Result<(usize, usize), String> {
        let n = r.insts.len();
        if order.len() != n {
            return Err(format!(
                "the order has {} of the region's {n} instructions",
                order.len()
            ));
        }
        let mut pos = vec![None; n];
        for (k, &i) in order.iter().enumerate() {
            if i >= n || pos[i].is_some() {
                return Err(format!("the order repeats or misses instruction {i}"));
            }
            pos[i] = Some(k);
        }
        for (i, ss) in r.succ.iter().enumerate() {
            for &s in ss {
                if pos[s].unwrap() < pos[i].unwrap() {
                    return Err(format!(
                        "instruction {s} ({:?}) issues before {i} ({:?}) it depends on",
                        r.insts[s].op, r.insts[i].op
                    ));
                }
            }
        }
        let mut ready = vec![0usize; n];
        let mut cycle = 0usize;
        let mut finish = 0usize;
        for &i in order {
            let mut t = cycle;
            for (p, ss) in r.succ.iter().enumerate() {
                if ss.contains(&i) {
                    t = t.max(ready[p]);
                }
            }
            ready[i] = t + r.latency[i];
            finish = finish.max(ready[i]);
            cycle = t + 1;
        }
        Ok((finish, pressure_of(r, order)))
    }

    fn pressure_of(r: &SchedRegion, order: &[usize]) -> usize {
        let n = order.len();
        let mut spans: Vec<(i64, i64)> = Vec::new();
        let mut cur: DetHashMap<u32, usize> = det_map();
        for (k, &i) in order.iter().enumerate() {
            for &u in &r.uses[i] {
                if let Some(&c) = cur.get(&u) {
                    spans[c].1 = k as i64;
                } else {
                    cur.insert(u, spans.len());
                    spans.push((-1, k as i64));
                }
            }
            if r.defs[i] >= 0 {
                let d = r.defs[i] as u32;
                cur.insert(d, spans.len());
                spans.push((k as i64, -1));
            }
        }
        let mut best = 0usize;
        for k in 0..n {
            let kk = k as i64;
            let c = spans
                .iter()
                .filter(|&&(from, to)| {
                    let end = if to < 0 { n as i64 } else { to };
                    from <= kk && kk < end
                })
                .count();
            best = best.max(c);
        }
        best
    }

    fn optimal_schedule(r: &SchedRegion) -> Result<(Vec<usize>, usize), String> {
        let n = r.insts.len();
        if n > MAX_EXACT {
            return Err(format!(
                "region of {n} instructions exceeds the exact limit {MAX_EXACT}"
            ));
        }
        let mut preds = vec![0usize; n];
        let mut preds_of = vec![Vec::new(); n];
        for (i, ss) in r.succ.iter().enumerate() {
            for &s in ss {
                preds[s] += 1;
                preds_of[s].push(i);
            }
        }
        let mut tail = vec![0usize; n];
        for i in (0..n).rev() {
            let h = r.succ[i].iter().map(|&s| tail[s]).max().unwrap_or(0);
            tail[i] = h + r.latency[i];
        }
        let limit = r.limit.max(1);
        let mut best: Option<(Vec<usize>, usize)> = None;
        let mut order = Vec::with_capacity(n);
        let mut done = vec![false; n];
        let mut ready = vec![0usize; n];

        #[allow(clippy::too_many_arguments)]
        fn rec(
            r: &SchedRegion,
            preds_of: &[Vec<usize>],
            tail: &[usize],
            limit: usize,
            cycle: usize,
            finish: usize,
            preds: &mut [usize],
            done: &mut [bool],
            ready: &mut [usize],
            order: &mut Vec<usize>,
            best: &mut Option<(Vec<usize>, usize)>,
        ) {
            let n = r.insts.len();
            if order.len() == n {
                if best.as_ref().is_some_and(|(_, bc)| finish >= *bc) {
                    return;
                }
                if let Ok((_, p)) = evaluate_order(r, order)
                    && p <= limit
                {
                    *best = Some((order.clone(), finish));
                }
                return;
            }
            if let Some((_, bc)) = best {
                let mut lb = finish.max(cycle + n - order.len());
                for i in 0..n {
                    if done[i] {
                        continue;
                    }
                    let mut t = cycle;
                    for &p in &preds_of[i] {
                        if done[p] {
                            t = t.max(ready[p]);
                        }
                    }
                    lb = lb.max(t + tail[i]);
                }
                if lb >= *bc {
                    return;
                }
            }
            for i in 0..n {
                if done[i] || preds[i] != 0 {
                    continue;
                }
                let mut t = cycle;
                for &p in &preds_of[i] {
                    t = t.max(ready[p]);
                }
                done[i] = true;
                ready[i] = t + r.latency[i];
                for &s in &r.succ[i] {
                    preds[s] -= 1;
                }
                order.push(i);
                rec(
                    r,
                    preds_of,
                    tail,
                    limit,
                    t + 1,
                    finish.max(ready[i]),
                    preds,
                    done,
                    ready,
                    order,
                    best,
                );
                order.pop();
                for &s in &r.succ[i] {
                    preds[s] += 1;
                }
                done[i] = false;
            }
        }

        rec(
            r,
            &preds_of,
            &tail,
            limit,
            0,
            0,
            &mut preds,
            &mut done,
            &mut ready,
            &mut order,
            &mut best,
        );
        best.ok_or_else(|| format!("no order keeps the region within {limit} live values"))
    }

    fn region_name(r: &SchedRegion, i: usize) -> String {
        let f = r.function.strip_suffix("$body").unwrap_or(&r.function);
        format!("{f}/{}#{i}", r.block)
    }

    pub fn scheduler_combinatorial(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some((span, regions)) = extract_sched_regions(v)? else {
            return Ok(None);
        };
        let mut out = JsonMap::new();
        let mut larger = 0u64;
        for (i, r) in regions.iter().enumerate() {
            if r.insts.len() > MAX_EXACT {
                larger += 1;
                continue;
            }
            let rname = region_name(r, i);
            let (list_cost, list_pressure) = evaluate_order(r, &r.list).map_err(|e| {
                diagnostic(
                    SCHED_CODE,
                    span,
                    format!("the backend's list schedule of {rname} is illegal: {e}"),
                )
            })?;
            let (opt, cost) = optimal_schedule(r)
                .map_err(|e| diagnostic(SCHED_CODE, span, format!("{rname}: {e}")))?;
            if cost > list_cost {
                return Err(diagnostic(
                    SCHED_CODE,
                    span,
                    format!(
                        "{rname}: the exact schedule costs {cost} cycles, more than the list scheduler's {list_cost}"
                    ),
                )
                .into());
            }
            let opt_u64: Vec<u64> = opt.into_iter().map(|x| x as u64).collect();
            out.insert(
                rname,
                json!({
                    "instructions": r.insts.len() as u64,
                    "list_cycles": list_cost as u64,
                    "list_pressure": list_pressure as u64,
                    "optimal_cycles": cost as u64,
                    "optimal_order": opt_u64,
                }),
            );
        }
        out.insert("regions_beyond_exact".to_string(), json!(larger));
        Ok(Some(outcome_report_map(JsonValue::Object(out))))
    }

    pub fn rl_suggest_validate(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some((_, regions)) = extract_sched_regions(v)? else {
            return Ok(None);
        };
        let r = ValueReader::new(v, SCHED_CODE);
        let globals = v.globals_of_type("std::codegen::SchedPolicy");
        let mut out = JsonMap::new();
        for gl in globals {
            let at = gl.decl.span;
            let critical = r.int_field(&gl.value, "critical", at)?;
            let lat_w = r.int_field(&gl.value, "latency", at)?;
            let fanout = r.int_field(&gl.value, "fanout", at)?;

            let mut pmap = JsonMap::new();
            let mut accepted = 0u64;
            let mut rejected = 0u64;
            let mut gap = 0i64;

            for (i, reg) in regions.iter().enumerate() {
                if reg.insts.len() > MAX_EXACT {
                    continue;
                }
                let n = reg.insts.len();
                let mut height = vec![0i64; n];
                for j in (0..n).rev() {
                    let h = reg.succ[j].iter().map(|&s| height[s]).max().unwrap_or(0);
                    height[j] = h + reg.latency[j] as i64;
                }
                let mut prio = vec![0i64; n];
                let mut preds = vec![0usize; n];
                for j in 0..n {
                    prio[j] = critical * height[j]
                        + lat_w * (reg.latency[j] as i64)
                        + fanout * (reg.succ[j].len() as i64);
                    for &s in &reg.succ[j] {
                        preds[s] += 1;
                    }
                }
                let mut order = Vec::with_capacity(n);
                let mut done = vec![false; n];
                while order.len() < n {
                    let mut best = None;
                    for j in 0..n {
                        if !done[j]
                            && preds[j] == 0
                            && best.is_none_or(|b| prio[j] > prio[b])
                        {
                            best = Some(j);
                        }
                    }
                    let b = best.unwrap();
                    done[b] = true;
                    order.push(b);
                    for &s in &reg.succ[b] {
                        preds[s] -= 1;
                    }
                }

                let rname = region_name(reg, i);
                let (list_cost, _) = evaluate_order(reg, &reg.list).map_err(|e| {
                    diagnostic(
                        SCHED_CODE,
                        at,
                        format!("the backend's list schedule of {rname} is illegal: {e}"),
                    )
                })?;
                let (_, opt) = optimal_schedule(reg)
                    .map_err(|e| diagnostic(SCHED_CODE, at, format!("{rname}: {e}")))?;

                let (source, cost) = match evaluate_order(reg, &order) {
                    Err(e) => {
                        rejected += 1;
                        (format!("list scheduler (suggestion illegal: {e})"), list_cost)
                    }
                    Ok((_, sp)) if sp > reg.limit.max(1) => {
                        rejected += 1;
                        (
                            format!("list scheduler (suggestion needs {sp} registers)"),
                            list_cost,
                        )
                    }
                    Ok((sc, _)) => {
                        accepted += 1;
                        ("policy".to_string(), sc)
                    }
                };
                gap += (cost as i64) - (opt as i64);
                pmap.insert(
                    rname,
                    json!({
                        "source": source,
                        "cycles": cost as u64,
                        "list_cycles": list_cost as u64,
                        "optimal_cycles": opt as u64,
                    }),
                );
            }
            pmap.insert("accepted".to_string(), json!(accepted));
            pmap.insert("rejected".to_string(), json!(rejected));
            pmap.insert("cycles_above_optimal".to_string(), json!(gap.max(0) as u64));
            out.insert(gl.decl.name.clone(), JsonValue::Object(pmap));
        }
        Ok(Some(outcome_report_map(JsonValue::Object(out))))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::link",
        subject: "@[verify_link] or @[schedule] function for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "scheduler-combinatorial", class: DomainClass::Report, run: scheduler_combinatorial },
            DomainPassSpec { name: "mold-link", class: DomainClass::Report, run: mold_link },
            DomainPassSpec { name: "bisection-link-verify", class: DomainClass::Check, run: bisection_link_verify },
            DomainPassSpec { name: "rl-suggest-validate", class: DomainClass::Report, run: rl_suggest_validate },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 8. `secure` domain table (5 Check passes: secure compilation + driver)
// ===========================================================================

mod secure_dom {
    use super::*;

    const SECURE_CODE: &str = "domain-secure";
    const DRIVER_CODE: &str = "domain-driver";
    const ORACLE: &str = "std::secure::Oracle";
    const MAX_CONTEXTS: usize = 1 << 16;
    const MAX_DEPTH: usize = 256;

    // --- 8a. Secure compilation ---

    struct Component<'a> {
        decl: &'a Decl,
        equivalent: Vec<String>,
    }

    struct Boundary {
        inner: String,
        outer: String,
    }

    struct SecureProgram<'a> {
        view: &'a DomainView,
        components: Vec<Component<'a>>,
        responses: usize,
        boundaries: Vec<Boundary>,
    }

    #[derive(Clone, PartialEq, Eq)]
    struct CompTrace {
        asks: Vec<i64>,
        result: i64,
    }

    impl std::fmt::Display for CompTrace {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            for &a in &self.asks {
                write!(f, "ask({a}) ")?;
            }
            write!(f, "ret {}", self.result)
        }
    }

    fn domain_of(d: &Decl) -> String {
        d.attr_args("domain")
            .and_then(|a| a.into_iter().next())
            .unwrap_or_default()
    }

    fn extract_secure(v: &DomainView) -> Result<Option<SecureProgram<'_>>, DomainError> {
        let mut g = SecureProgram {
            view: v,
            components: Vec::new(),
            responses: 3,
            boundaries: Vec::new(),
        };
        let r = ValueReader::new(v, SECURE_CODE);
        for d in &v.data.decls {
            if d.name.contains("::") || !d.has_attr("component") {
                continue;
            }
            if !d.params.is_empty() || d.body.is_none() {
                return Err(diagnostic(
                    SECURE_CODE,
                    d.span,
                    format!("component {} must be a function without parameters", d.name),
                )
                .into());
            }
            let eqs: Vec<String> = attr_each(d, "equivalent")
                .into_iter()
                .filter_map(|a| a.into_iter().next())
                .collect();
            g.components.push(Component {
                decl: d,
                equivalent: eqs,
            });
        }
        for gl in v.globals_of_type("std::secure::Contexts") {
            let n = r.int_field(&gl.value, "responses", gl.decl.span)?;
            if !(1..=16).contains(&n) {
                return Err(diagnostic(
                    SECURE_CODE,
                    gl.decl.span,
                    format!("the contexts answer with 1 to 16 responses, not {n}"),
                )
                .into());
            }
            g.responses = n as usize;
        }
        for gl in v.globals_of_type("std::secure::Boundary") {
            let inner = r.str_field(&gl.value, "inner", gl.decl.span)?;
            let outer = r.str_field(&gl.value, "outer", gl.decl.span)?;
            g.boundaries.push(Boundary { inner, outer });
        }
        if g.components.is_empty() && g.boundaries.is_empty() {
            return Ok(None);
        }
        for c in &g.components {
            for other in &c.equivalent {
                if !g.components.iter().any(|x| x.decl.name == *other) {
                    return Err(diagnostic(
                        SECURE_CODE,
                        c.decl.span,
                        format!(
                            "{} claims equivalence with {other}, which is not a component",
                            c.decl.name
                        ),
                    )
                    .into());
                }
            }
        }
        Ok(Some(g))
    }

    fn performs(v: &DomainView, t: &Term) -> bool {
        let mut seen = det_set();
        fn rec(v: &DomainView, t: &Term, seen: &mut DetHashSet<String>) -> bool {
            let mut found = false;
            walk_term(t, &mut |s| {
                if found {
                    return;
                }
                match s.kind {
                    TermKind::Perform => found = true,
                    TermKind::Var => {
                        if let Some(d) = v.decl(&s.name)
                            && d.kind == "fn"
                            && let Some(body) = d.body.as_deref()
                            && seen.insert(s.name.clone())
                        {
                            found = rec(v, body, seen);
                        }
                    }
                    _ => {}
                }
            });
            found
        }
        rec(v, t, &mut seen)
    }

    struct Machine<'a> {
        v: &'a DomainView,
        ev: Evaluator<'a>,
        ctx: &'a [i64],
        asks: Vec<i64>,
        fresh: usize,
        depth: usize,
    }

    impl<'a> Machine<'a> {
        fn run(&mut self, t: &Term, env: &DetHashMap<String, Value>) -> Result<Value, DomainError> {
            if !performs(self.v, t) {
                return self.ev.eval(t, env).ok_or_else(|| {
                    diagnostic(
                        SECURE_CODE,
                        t.span,
                        format!(
                            "the component's expression {t} does not evaluate to a constant in this context"
                        ),
                    )
                    .into()
                });
            }
            match t.kind {
                TermKind::Perform => {
                    let (eff, op) = crate::view::operation_parts(&t.name);
                    if (eff != ORACLE && base_name(eff) != "Oracle")
                        || op != "ask"
                        || t.args.len() != 1
                    {
                        return Err(diagnostic(
                            SECURE_CODE,
                            t.span,
                            format!("a component performs only Oracle.ask, not {}", t.name),
                        )
                        .into());
                    }
                    let a = self.run(&t.args[0], env)?;
                    if !matches!(a.kind, ValueKind::Int | ValueKind::Nat) {
                        return Err(diagnostic(SECURE_CODE, t.span, "ask takes an Int").into());
                    }
                    let answer = self.ctx.get(self.asks.len()).copied().unwrap_or(0);
                    self.asks.push(a.int);
                    Ok(Value::int(answer, t.span))
                }
                TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                    let x = self.run(&t.args[0], env)?;
                    let mut inner = env.clone();
                    inner.insert(t.binds[0].name.clone(), x);
                    self.run(&t.args[1], &inner)
                }
                TermKind::If if t.args.len() == 3 => {
                    let c = self.run(&t.args[0], env)?;
                    if c.kind != ValueKind::Bool {
                        return Err(diagnostic(
                            SECURE_CODE,
                            t.args[0].span,
                            "the condition does not evaluate to a Bool",
                        )
                        .into());
                    }
                    if c.bool_val {
                        self.run(&t.args[1], env)
                    } else {
                        self.run(&t.args[2], env)
                    }
                }
                TermKind::Match if t.args.len() == 1 => {
                    let s = self.run(&t.args[0], env)?;
                    for c in &t.cases {
                        let Some(pat) = &c.pattern else { continue };
                        let Some(body) = c.body.as_deref() else {
                            continue;
                        };
                        if let Some(bound) = match_pattern(pat, &s, env) {
                            return self.run(body, &bound);
                        }
                    }
                    Err(diagnostic(SECURE_CODE, t.span, format!("no case matches {s}")).into())
                }
                TermKind::App => {
                    if !t.args.is_empty()
                        && t.args[0].kind == TermKind::Var
                        && let Some(d) = self.v.decl(&t.args[0].name)
                        && let Some(body) = d.body.as_deref()
                        && performs(self.v, body)
                    {
                        return self.enter(d, t, env);
                    }
                    self.operands(t, env)
                }
                TermKind::Prim => self.operands(t, env),
                _ => Err(diagnostic(
                    SECURE_CODE,
                    t.span,
                    format!(
                        "a component asks its context only in let bindings, conditions, matches, operands and calls, not in {t}"
                    ),
                )
                .into()),
            }
        }

        fn operands(
            &mut self,
            t: &Term,
            env: &DetHashMap<String, Value>,
        ) -> Result<Value, DomainError> {
            let mut cp = t.clone();
            let mut inner = env.clone();
            for (i, a) in t.args.iter().enumerate() {
                if (i == 0 && t.kind == TermKind::App) || !performs(self.v, a) {
                    continue;
                }
                let x = self.run(a, &inner)?;
                self.fresh += 1;
                let name = format!("secure%{}", self.fresh);
                inner.insert(name.clone(), x);
                cp.args[i] = mk_var(&name, a.ty.as_deref().cloned(), a.span);
            }
            self.run(&cp, &inner)
        }

        fn enter(
            &mut self,
            d: &Decl,
            t: &Term,
            env: &DetHashMap<String, Value>,
        ) -> Result<Value, DomainError> {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                self.depth -= 1;
                return Err(diagnostic(
                    SECURE_CODE,
                    t.span,
                    format!("the component's calls nest deeper than {MAX_DEPTH}"),
                )
                .into());
            }
            let rt_args = applied_call(t).map_or(&t.args[1..], |(_, a)| a);
            let params: Vec<&Binding> = d
                .params
                .iter()
                .filter(|p| p.mult != Mult::Erased)
                .collect();
            if rt_args.len() != params.len() {
                self.depth -= 1;
                return Err(diagnostic(
                    SECURE_CODE,
                    t.span,
                    format!(
                        "a component calls {} with {} of its {} arguments",
                        d.name,
                        rt_args.len(),
                        params.len()
                    ),
                )
                .into());
            }
            let mut inner = det_map();
            for (i, a) in rt_args.iter().enumerate() {
                let x = match self.run(a, env) {
                    Ok(v) => v,
                    Err(e) => {
                        self.depth -= 1;
                        return Err(e);
                    }
                };
                inner.insert(params[i].name.clone(), x);
            }
            let res = self.run(d.body.as_deref().unwrap(), &inner);
            self.depth -= 1;
            res
        }
    }

    fn trace_in(v: &DomainView, d: &Decl, ctx: &[i64]) -> Result<CompTrace, DomainError> {
        let mut m = Machine {
            v,
            ev: v.evaluator(),
            ctx,
            asks: Vec::new(),
            fresh: 0,
            depth: 0,
        };
        let r = m.run(d.body.as_deref().unwrap(), &det_map())?;
        if !matches!(r.kind, ValueKind::Int | ValueKind::Nat) {
            return Err(diagnostic(
                SECURE_CODE,
                d.span,
                format!("component {} returns {r}, not an Int", d.name),
            )
            .into());
        }
        Ok(CompTrace {
            asks: m.asks,
            result: r.int,
        })
    }

    // Minimal ANF pass for `secure-compile-verify` (matches internal/domains/lambda/anf.go).
    fn anf_module(md: &ModuleData) -> Result<ModuleData, String> {
        let mut out = md.clone();
        let mut changed = false;

        fn is_anf_atomic(t: &Term) -> bool {
            matches!(
                t.kind,
                TermKind::Var | TermKind::Lit | TermKind::Unit | TermKind::Lam | TermKind::Proof
            ) || t.is_type()
        }

        fn anf_operand(t: &Term, binds: &mut Vec<(String, Term)>, fresh: &mut usize) -> Term {
            let c = anf_term(t, fresh);
            if is_anf_atomic(&c) || (c.effect.labels.is_empty() && c.effect.tail.is_empty()) {
                return c;
            }
            *fresh += 1;
            let name = format!("anf%{}", *fresh);
            let ty = c.ty.as_deref().cloned();
            let span = c.span;
            binds.push((name.clone(), c));
            mk_var(&name, ty, span)
        }

        fn wrap_anf(binds: Vec<(String, Term)>, mut body: Term) -> Term {
            for (name, val) in binds.into_iter().rev() {
                body = mk_let(&name, val, body);
            }
            body
        }

        fn anf_term(t: &Term, fresh: &mut usize) -> Term {
            if is_anf_atomic(t) && t.kind != TermKind::Lam {
                return t.clone();
            }
            let mut c = t.clone();
            match t.kind {
                TermKind::Lam => {
                    for a in &mut c.args {
                        *a = anf_term(a, fresh);
                    }
                    c
                }
                TermKind::Prim if matches!(t.name.as_str(), "&&" | "||" | "∧" | "∨") => {
                    for a in &mut c.args {
                        *a = anf_term(a, fresh);
                    }
                    c
                }
                TermKind::Prim | TermKind::App | TermKind::Perform | TermKind::Prod => {
                    let mut binds = Vec::new();
                    for (i, a) in c.args.iter_mut().enumerate() {
                        if t.kind == TermKind::App && i == 0 {
                            *a = anf_term(a, fresh);
                        } else {
                            *a = anf_operand(a, &mut binds, fresh);
                        }
                    }
                    wrap_anf(binds, c)
                }
                TermKind::If | TermKind::Match => {
                    let mut binds = Vec::new();
                    if !c.args.is_empty() {
                        c.args[0] = anf_operand(&c.args[0], &mut binds, fresh);
                    }
                    for a in c.args.iter_mut().skip(1) {
                        *a = anf_term(a, fresh);
                    }
                    for k in &mut c.cases {
                        if let Some(body) = k.body.as_deref() {
                            k.body = Some(Box::new(anf_term(body, fresh)));
                        }
                    }
                    wrap_anf(binds, c)
                }
                _ => {
                    for a in &mut c.args {
                        *a = anf_term(a, fresh);
                    }
                    for k in &mut c.cases {
                        if let Some(body) = k.body.as_deref() {
                            k.body = Some(Box::new(anf_term(body, fresh)));
                        }
                    }
                    c
                }
            }
        }

        for d in &mut out.decls {
            if d.name.contains("::") || d.kind != "fn" || d.effect.is_empty() {
                continue;
            }
            if let Some(body) = d.body.as_deref() {
                let mut fresh = 0usize;
                let next = anf_term(body, &mut fresh);
                if fresh > 0 {
                    changed = true;
                    d.body = Some(Box::new(next));
                }
            }
        }
        if !changed {
            return Ok(out);
        }
        let rc = hi_core::recertify(out).map_err(|e| format!("anf recertify: {e}"))?;
        hi_kernel::check_module(&rc).map_err(|e| format!("anf check: {e}"))?;
        Ok(rc)
    }

    type DistinguishOutcome = (usize, Option<(Vec<i64>, CompTrace, CompTrace)>);

    impl<'a> SecureProgram<'a> {
        fn contexts(&self, n: usize, at: Span) -> Result<Vec<Vec<i64>>, DomainError> {
            let mut total = 1usize;
            for _ in 0..n {
                total = total.saturating_mul(self.responses);
                if total > MAX_CONTEXTS {
                    return Err(diagnostic(
                        SECURE_CODE,
                        at,
                        format!("the context family exceeds {MAX_CONTEXTS} contexts"),
                    )
                    .into());
                }
            }
            let mut out = Vec::with_capacity(total);
            let mut cur = vec![0i64; n];
            fn rec(
                i: usize,
                responses: usize,
                cur: &mut [i64],
                out: &mut Vec<Vec<i64>>,
            ) {
                if i == cur.len() {
                    out.push(cur.to_vec());
                    return;
                }
                for a in 0..responses {
                    cur[i] = a as i64;
                    rec(i + 1, responses, cur, out);
                }
            }
            rec(0, self.responses, &mut cur, &mut out);
            Ok(out)
        }

        fn asks(&self, v: &DomainView, d: &Decl) -> Result<usize, DomainError> {
            let mut n = 0usize;
            loop {
                let ctxs = self.contexts(n, d.span)?;
                let mut longest = 0usize;
                for c in &ctxs {
                    let t = trace_in(v, d, c)?;
                    longest = longest.max(t.asks.len());
                }
                if longest <= n {
                    return Ok(n);
                }
                n = longest;
            }
        }

        fn distinguish(
            &self,
            v: &DomainView,
            a: &Decl,
            b: &Decl,
        ) -> Result<DistinguishOutcome, DomainError> {
            let na = self.asks(v, a)?;
            let nb = self.asks(v, b)?;
            let ctxs = self.contexts(na.max(nb), a.span)?;
            for c in &ctxs {
                let ta = trace_in(v, a, c)?;
                let tb = trace_in(v, b, c)?;
                if ta != tb {
                    return Ok((ctxs.len(), Some((c.clone(), ta, tb))));
                }
            }
            Ok((ctxs.len(), None))
        }

        fn check_claims(&self) -> Result<JsonValue, DomainError> {
            let mut out = JsonMap::new();
            for c in &self.components {
                for other in &c.equivalent {
                    let o = self
                        .components
                        .iter()
                        .find(|x| x.decl.name == *other)
                        .unwrap();
                    let (n, diff) = self.distinguish(self.view, c.decl, o.decl)?;
                    if let Some((ctx, ta, tb)) = diff {
                        return Err(diagnostic(
                            SECURE_CODE,
                            c.decl.span,
                            format!(
                                "{} is not contextually equivalent to {other}: the context answering {} sees \"{ta}\" from {} and \"{tb}\" from {other}",
                                c.decl.name,
                                fmt_go_slice(&ctx),
                                c.decl.name,
                            ),
                        )
                        .into());
                    }
                    out.insert(format!("{} ≅ {other}", c.decl.name), json!(n as u64));
                }
            }
            Ok(JsonValue::Object(out))
        }

        fn verify_compiler(&self) -> Result<JsonValue, DomainError> {
            if self.components.is_empty() {
                return Ok(json!({ "components": 0u64 }));
            }
            let (opt, _) = hi_core::midend((*self.view.data).clone())
                .map_err(|e| DomainError::Message(format!("secure: the compilation chain fails: {e}")))?;
            let compiled_md = anf_module(&opt)
                .map_err(|e| DomainError::Message(format!("secure: the compilation chain fails: {e}")))?;
            let target = DomainView::from_module(compiled_md);

            let get_compiled = |d: &Decl| -> Result<&Decl, DomainError> {
                target
                    .decl(&d.name)
                    .filter(|c| c.body.is_some())
                    .ok_or_else(|| {
                        diagnostic(
                            SECURE_CODE,
                            d.span,
                            format!("the compilation chain dropped component {}", d.name),
                        )
                        .into()
                    })
            };

            let mut runs = 0u64;
            for c in &self.components {
                let tc = get_compiled(c.decl)?;
                let n = self.asks(self.view, c.decl)?;
                let ctxs = self.contexts(n, c.decl.span)?;
                for ctx in &ctxs {
                    let src = trace_in(self.view, c.decl, ctx)?;
                    let tgt = trace_in(&target, tc, ctx)?;
                    if src != tgt {
                        return Err(diagnostic(
                            SECURE_CODE,
                            c.decl.span,
                            format!(
                                "{} compiles to code with trace \"{tgt}\" in the context {}, where the source has \"{src}\"",
                                c.decl.name,
                                fmt_go_slice(ctx)
                            ),
                        )
                        .into());
                    }
                    runs += 1;
                }
            }
            let mut pairs = 0u64;
            for (i, a) in self.components.iter().enumerate() {
                for b in &self.components[i + 1..] {
                    let (_, cs) = self.distinguish(self.view, a.decl, b.decl)?;
                    let ta = get_compiled(a.decl)?;
                    let tb = get_compiled(b.decl)?;
                    let (_, ct) = self.distinguish(&target, ta, tb)?;
                    if cs.is_none() != ct.is_none() {
                        return Err(diagnostic(
                            SECURE_CODE,
                            a.decl.span,
                            format!(
                                "the compilation chain is not fully abstract for {} and {}",
                                a.decl.name, b.decl.name
                            ),
                        )
                        .into());
                    }
                    pairs += 1;
                }
            }
            Ok(json!({
                "components": self.components.len() as u64,
                "context_runs": runs,
                "pairs": pairs,
            }))
        }

        fn check_capabilities(&self) -> Result<JsonValue, DomainError> {
            let mut sep: DetHashSet<(String, String)> = det_set();
            for b in &self.boundaries {
                sep.insert((b.inner.clone(), b.outer.clone()));
                sep.insert((b.outer.clone(), b.inner.clone()));
            }
            let mut calls = 0u64;
            let mut checked = 0u64;
            for caller in &self.view.data.decls {
                if caller.name.contains("::") {
                    continue;
                }
                let Some(body) = caller.body.as_deref() else {
                    continue;
                };
                let from = domain_of(caller);
                let mut bad: Option<DomainError> = None;
                walk_term(body, &mut |t| {
                    if bad.is_some() {
                        return;
                    }
                    let Some((name, args)) = applied_call(t) else {
                        return;
                    };
                    let Some(callee) = self.view.decl(name) else {
                        return;
                    };
                    if callee.kind != "fn" {
                        return;
                    }
                    let to = domain_of(callee);
                    if from == to {
                        return;
                    }
                    calls += 1;
                    if !sep.contains(&(from.clone(), to.clone())) {
                        return;
                    }
                    checked += 1;
                    let params: Vec<&Binding> = callee
                        .params
                        .iter()
                        .filter(|p| p.mult != Mult::Erased)
                        .collect();
                    for (k, a) in args.iter().enumerate() {
                        if k < params.len() && is_cap(params[k].ty.as_deref()) {
                            let pty = params[k]
                                .ty
                                .as_deref()
                                .map_or_else(String::new, ToString::to_string);
                            bad = Some(
                                diagnostic(
                                    SECURE_CODE,
                                    a.span,
                                    format!(
                                        "{} passes the capability {a} of {pty} across the trust boundary {from} → {to} into {}",
                                        caller.name, callee.name
                                    ),
                                )
                                .into(),
                            );
                            return;
                        }
                    }
                });
                if let Some(e) = bad {
                    return Err(e);
                }
            }
            Ok(json!({
                "cross_domain_calls": calls,
                "boundary_calls": checked,
            }))
        }
    }

    fn is_cap(mut t: Option<&Term>) -> bool {
        while let Some(cur) = t {
            if matches!(
                cur.kind,
                TermKind::Refine | TermKind::Mult | TermKind::GradeAnn
            ) && !cur.args.is_empty()
            {
                t = cur.args.first();
            } else {
                return cur.kind == TermKind::Cap;
            }
        }
        false
    }

    pub fn secure_compile_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(g) = extract_secure(v)? else {
            return Ok(None);
        };
        Ok(Some(outcome_check(g.verify_compiler()?)))
    }

    pub fn contextual_eq_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(g) = extract_secure(v)? else {
            return Ok(None);
        };
        Ok(Some(outcome_check(g.check_claims()?)))
    }

    pub fn capability_boundary_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(g) = extract_secure(v)? else {
            return Ok(None);
        };
        Ok(Some(outcome_check(g.check_capabilities()?)))
    }

    // --- 8b. Device driver (`device-protocol-check`, `driver-verify`) ---

    struct Access {
        write: bool,
        addr: i64,
        value: i64,
        span: Span,
    }

    impl Access {
        fn kind(&self) -> &'static str {
            if self.write { "write" } else { "read" }
        }
    }

    struct ProtoStep {
        write: bool,
        reg: String,
        any: bool,
        value: i64,
    }

    impl std::fmt::Display for ProtoStep {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let k = if self.write { "write" } else { "read" };
            if self.any {
                write!(f, "{k} {} *", self.reg)
            } else {
                write!(f, "{k} {} {}", self.reg, self.value)
            }
        }
    }

    struct Transition {
        from: String,
        step: ProtoStep,
        to: String,
    }

    struct Register {
        name: String,
        addr: i64,
        span: Span,
    }

    struct Device {
        decl: String,
        span: Span,
        name: String,
        regs: Vec<Register>,
        base: i64,
        size: i64,
        protocol: Vec<Transition>,
        start: String,
        goal: String,
        trace: Vec<Access>,
    }

    fn read_step(r: ValueReader<'_>, v: &Value, at: Span) -> Result<ProtoStep, DomainError> {
        let write = match v.ctor_base() {
            "WriteReg" => true,
            "ReadReg" => false,
            _ => {
                return Err(diagnostic(
                    DRIVER_CODE,
                    at,
                    format!("a protocol step must be WriteReg or ReadReg, found {v}"),
                )
                .into());
            }
        };
        let reg = r.str_val(&v.fields[0], at, "the register")?;
        let e = &v.fields[1];
        let (any, value) = match e.ctor_base() {
            "AnyValue" => (true, 0),
            "Exactly" => (false, r.int(&e.fields[0], at, "the expected value")?),
            _ => {
                return Err(diagnostic(
                    DRIVER_CODE,
                    at,
                    format!("the admitted values must be Exactly v or AnyValue, found {e}"),
                )
                .into());
            }
        };
        Ok(ProtoStep {
            write,
            reg,
            any,
            value,
        })
    }

    fn read_access(r: ValueReader<'_>, v: &Value, at: Span) -> Result<Access, DomainError> {
        let write = match v.ctor_base() {
            "Write" => true,
            "Read" => false,
            _ => {
                return Err(diagnostic(
                    DRIVER_CODE,
                    at,
                    format!("an access must be Write or Read, found {v}"),
                )
                .into());
            }
        };
        let addr = r.int(&v.fields[0], at, "the address")?;
        let value = r.int(&v.fields[1], at, "the value")?;
        Ok(Access {
            write,
            addr,
            value,
            span: at,
        })
    }

    fn read_device(
        r: ValueReader<'_>,
        x: &Value,
        at: Span,
        decl: String,
    ) -> Result<Device, DomainError> {
        let name = r.str_field(x, "name", at)?;
        let base = r.int_field(x, "base", at)?;
        let size = r.int_field(x, "size", at)?;
        let start = r.str_field(x, "start", at)?;
        let goal = r.str_field(x, "goal", at)?;
        let regs_v = r.field(x, "registers", at)?;
        let rs = r.list(&regs_v, at, "registers")?;
        let mut regs: Vec<Register> = Vec::with_capacity(rs.len());
        for rv in rs {
            let rname = r.str_field(rv, "name", at)?;
            let raddr = r.int_field(rv, "address", at)?;
            let rspan = rv.span_or(at);
            for o in &regs {
                if o.name == rname || o.addr == raddr {
                    return Err(diagnostic(
                        DRIVER_CODE,
                        rspan,
                        format!(
                            "device {name} maps {} and {rname} to the same name or address",
                            o.name
                        ),
                    )
                    .into());
                }
            }
            regs.push(Register {
                name: rname,
                addr: raddr,
                span: rspan,
            });
        }
        let ts_v = r.field(x, "transitions", at)?;
        let tl = r.list(&ts_v, at, "transitions")?;
        let mut protocol = Vec::with_capacity(tl.len());
        for tv in tl {
            let from = r.str_field(tv, "source", at)?;
            let to = r.str_field(tv, "next", at)?;
            let sv = r.field(tv, "step", at)?;
            let tspan = tv.span_or(at);
            let step = read_step(r, &sv, tspan)?;
            if !regs.iter().any(|rg| rg.name == step.reg) {
                return Err(diagnostic(
                    DRIVER_CODE,
                    tspan,
                    format!("device {name}: the protocol names the unknown register {}", step.reg),
                )
                .into());
            }
            protocol.push(Transition { from, step, to });
        }
        Ok(Device {
            decl,
            span: at,
            name,
            regs,
            base,
            size,
            protocol,
            start,
            goal,
            trace: Vec::new(),
        })
    }

    fn extract_drivers(v: &DomainView) -> Result<Vec<Device>, DomainError> {
        let scoped = v.select(&["Driver"]);
        let r = ValueReader::new(&scoped, DRIVER_CODE);
        let mut out = Vec::new();
        for t in &scoped.traces {
            let mut dev: Option<Device> = None;
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "device" => {
                        if dev.is_some() {
                            return Err(diagnostic(
                                DRIVER_CODE,
                                ev.span,
                                format!("{}: a driver drives one device", t.decl),
                            )
                            .into());
                        }
                        dev = Some(read_device(r, x, ev.span, t.decl.clone())?);
                    }
                    "access" => {
                        let Some(d) = dev.as_mut() else {
                            return Err(diagnostic(
                                DRIVER_CODE,
                                ev.span,
                                format!("{}: an access before the device is declared", t.decl),
                            )
                            .into());
                        };
                        d.trace.push(read_access(r, x, ev.span)?);
                    }
                    _ => {}
                }
            }
            if let Some(d) = dev {
                out.push(d);
            }
        }
        Ok(out)
    }

    impl Device {
        fn run(&self) -> Result<Vec<String>, DomainError> {
            let mut cur = self.start.clone();
            let mut states = vec![cur.clone()];
            for (i, a) in self.trace.iter().enumerate() {
                let Some(reg) = self.regs.iter().find(|r| r.addr == a.addr) else {
                    return Err(diagnostic(
                        DRIVER_CODE,
                        a.span,
                        format!(
                            "{}: access {i} ({} {:#x}) hits no register of {}",
                            self.decl,
                            a.kind(),
                            a.addr,
                            self.name
                        ),
                    )
                    .into());
                };
                let mut next = Vec::new();
                let mut allowed = Vec::new();
                for tr in &self.protocol {
                    if tr.from != cur {
                        continue;
                    }
                    allowed.push(tr.step.to_string());
                    if tr.step.write == a.write
                        && tr.step.reg == reg.name
                        && (tr.step.any || tr.step.value == a.value)
                    {
                        next.push(tr.to.clone());
                    }
                }
                next.sort();
                next.dedup();
                match next.len() {
                    0 => {
                        allowed.sort();
                        return Err(diagnostic(
                            DRIVER_CODE,
                            a.span,
                            format!(
                                "{}: in state {cur}, {} does not accept {} {} {} (it accepts {})",
                                self.decl,
                                self.name,
                                a.kind(),
                                reg.name,
                                a.value,
                                fmt_go_slice(&allowed)
                            ),
                        )
                        .into());
                    }
                    1 => {}
                    _ => {
                        return Err(diagnostic(
                            DRIVER_CODE,
                            a.span,
                            format!(
                                "{}: the protocol of {} is ambiguous in state {cur} for {} {} {} (next {})",
                                self.decl,
                                self.name,
                                a.kind(),
                                reg.name,
                                a.value,
                                fmt_go_slice(&next)
                            ),
                        )
                        .into());
                    }
                }
                cur = next.remove(0);
                states.push(cur.clone());
            }
            Ok(states)
        }

        fn verify(&self) -> Result<JsonValue, DomainError> {
            let end = self.base + self.size;
            for r in &self.regs {
                if r.addr < self.base || r.addr + 8 > end {
                    return Err(diagnostic(
                        DRIVER_CODE,
                        r.span,
                        format!(
                            "{}: register {} at {:#x} lies outside the driver's window [{:#x}, {:#x})",
                            self.decl, r.name, r.addr, self.base, end
                        ),
                    )
                    .into());
                }
            }
            for (i, a) in self.trace.iter().enumerate() {
                if a.addr < self.base || a.addr + 8 > end {
                    return Err(diagnostic(
                        DRIVER_CODE,
                        a.span,
                        format!(
                            "{}: access {i} at {:#x} lies outside the driver's window [{:#x}, {:#x})",
                            self.decl, a.addr, self.base, end
                        ),
                    )
                    .into());
                }
            }
            let states = self.run()?;
            let final_st = states.last().unwrap();
            if final_st != &self.goal {
                let at = self.trace.last().map_or(self.span, |a| a.span);
                return Err(diagnostic(
                    DRIVER_CODE,
                    at,
                    format!(
                        "{}: {} ends in state {final_st}, not its goal {}",
                        self.decl, self.name, self.goal
                    ),
                )
                .into());
            }
            Ok(json!({
                "states": states,
                "footprint": [self.base as u64, self.size as u64],
            }))
        }
    }

    pub fn device_protocol_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ds = extract_drivers(v)?;
        if ds.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(ds.len());
        for d in &ds {
            let states = d.run()?;
            recs.push(json!({ "decl": d.decl, "result": states }));
        }
        Ok(Some(outcome_check(JsonValue::Array(recs))))
    }

    pub fn driver_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ds = extract_drivers(v)?;
        if ds.is_empty() {
            return Ok(None);
        }
        let mut recs = Vec::with_capacity(ds.len());
        for d in &ds {
            let r = d.verify()?;
            recs.push(json!({ "decl": d.decl, "result": r }));
        }
        Ok(Some(outcome_check(JsonValue::Array(recs))))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::secure",
        subject: "@[component] function, std::secure Boundary or std::driver Driver operation for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "secure-compile-verify", class: DomainClass::Check, run: secure_compile_verify },
            DomainPassSpec { name: "contextual-eq-check", class: DomainClass::Check, run: contextual_eq_check },
            DomainPassSpec { name: "capability-boundary-check", class: DomainClass::Check, run: capability_boundary_check },
            DomainPassSpec { name: "device-protocol-check", class: DomainClass::Check, run: device_protocol_check },
            DomainPassSpec { name: "driver-verify", class: DomainClass::Check, run: driver_verify },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 9. `tier` domain table (tier + qual + debuginfo; 12 passes + 3 emitters)
// ===========================================================================

mod tier_dom {
    use super::*;

    const TIER_CODE: &str = "domain-tier";
    const QUAL_CODE: &str = "domain-qual";
    const DEBUG_CODE: &str = "domain-debuginfo";

    // --- 9a. Memory tiering (`tier-place`, `tier-migrate`, `tier-grade`, `tier-budget-check`) ---

    #[derive(Clone)]
    struct MemTier {
        name: String,
        latency: i64,
        capacity: i64,
        mb: i64,
    }

    struct TierProgram {
        decl: String,
        span: Span,
        tiers: Vec<MemTier>,
        sizes: BTreeMap<String, i64>,
        objects: Vec<String>,
        phases: Vec<String>,
        access: BTreeMap<String, BTreeMap<String, i64>>,
        borrowed: BTreeSet<(String, String)>,
        budget: [i64; 2],
    }

    fn extract_tier(v: &DomainView) -> Result<Vec<TierProgram>, DomainError> {
        let mut out = Vec::new();
        for t in &v.traces {
            let mut g = TierProgram {
                decl: t.decl.clone(),
                span: Span::ZERO,
                tiers: Vec::new(),
                sizes: BTreeMap::new(),
                objects: Vec::new(),
                phases: Vec::new(),
                access: BTreeMap::new(),
                borrowed: BTreeSet::new(),
                budget: [0, 0],
            };
            let mut active = false;
            for ev in &t.events {
                if base_name(&ev.effect) != "Tier" {
                    continue;
                }
                let mut s = Vec::new();
                let mut n = Vec::new();
                for a in &ev.values {
                    match a.kind {
                        ValueKind::Str => s.push(a.str_val.clone()),
                        ValueKind::Int | ValueKind::Nat => n.push(a.int),
                        _ => {
                            return Err(diagnostic(
                                TIER_CODE,
                                a.span_or(ev.span),
                                format!(
                                    "{}: {} takes names and integer constants, not {a}",
                                    t.decl, ev.op
                                ),
                            )
                            .into());
                        }
                    }
                }
                let want = match ev.op.as_str() {
                    "tier" => (1, 3),
                    "object" => (1, 1),
                    "access" => (2, 1),
                    "borrowed" => (2, 0),
                    "budget" => (0, 2),
                    _ => continue,
                };
                if s.len() != want.0 || n.len() != want.1 {
                    return Err(diagnostic(
                        TIER_CODE,
                        ev.span,
                        format!(
                            "{}: {} takes {} names and {} integers",
                            t.decl, ev.op, want.0, want.1
                        ),
                    )
                    .into());
                }
                match ev.op.as_str() {
                    "tier" => g.tiers.push(MemTier {
                        name: s[0].clone(),
                        latency: n[0],
                        capacity: n[1],
                        mb: n[2],
                    }),
                    "object" => {
                        g.sizes.insert(s[0].clone(), n[0]);
                        g.objects.push(s[0].clone());
                    }
                    "access" => {
                        if !g.access.contains_key(&s[0]) {
                            g.phases.push(s[0].clone());
                        }
                        *g.access
                            .entry(s[0].clone())
                            .or_default()
                            .entry(s[1].clone())
                            .or_insert(0) += n[0];
                    }
                    "borrowed" => {
                        g.borrowed.insert((s[0].clone(), s[1].clone()));
                    }
                    "budget" => {
                        g.budget = [n[0], n[1]];
                    }
                    _ => {}
                }
                if !active {
                    g.span = ev.span;
                }
                active = true;
            }
            if active {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl TierProgram {
        fn fail(&self, msg: String) -> DomainError {
            diagnostic(TIER_CODE, self.span, format!("{}: {msg}", self.decl)).into()
        }

        fn check(&self) -> Result<(), DomainError> {
            if self.tiers.is_empty() {
                return Err(self.fail("no tiers".to_string()));
            }
            for ph in &self.phases {
                for o in self.access[ph].keys() {
                    if !self.sizes.contains_key(o) {
                        return Err(self.fail(format!("access to undeclared object {o}")));
                    }
                }
            }
            if self.objects.len() > 14 {
                return Err(self.fail("exact placement limited to 14 objects".to_string()));
            }
            Ok(())
        }

        fn tier_by_name(&self, name: &str) -> Option<&MemTier> {
            self.tiers.iter().find(|t| t.name == name)
        }

        fn migrate_cost(&self, o: &str, from: &str, to: &str) -> i64 {
            let f_mb = self.tier_by_name(from).map_or(0, |t| t.mb);
            let t_mb = self.tier_by_name(to).map_or(0, |t| t.mb);
            self.sizes[o] * f_mb.max(t_mb)
        }

        fn place_phase(
            &self,
            acc: &BTreeMap<String, i64>,
            initial: Option<&BTreeMap<String, String>>,
            pinned: Option<&BTreeMap<String, String>>,
        ) -> Result<(BTreeMap<String, String>, i64), DomainError> {
            let mut objs = self.objects.clone();
            objs.sort_by(|a, b| {
                let da = acc.get(a).copied().unwrap_or(0) * self.sizes[b];
                let db = acc.get(b).copied().unwrap_or(0) * self.sizes[a];
                db.cmp(&da)
            });
            let fastest = self.tiers.iter().map(|t| t.latency).min().unwrap_or(0);
            let mut suffix = vec![0i64; objs.len() + 1];
            for i in (0..objs.len()).rev() {
                suffix[i] = suffix[i + 1] + acc.get(&objs[i]).copied().unwrap_or(0) * fastest;
            }
            let mut used: BTreeMap<String, i64> = BTreeMap::new();
            let mut cur: BTreeMap<String, String> = BTreeMap::new();
            let mut best: Option<(BTreeMap<String, String>, i64)> = None;

            #[allow(clippy::too_many_arguments)]
            fn rec(
                g: &TierProgram,
                objs: &[String],
                acc: &BTreeMap<String, i64>,
                initial: Option<&BTreeMap<String, String>>,
                pinned: Option<&BTreeMap<String, String>>,
                suffix: &[i64],
                i: usize,
                cost: i64,
                used: &mut BTreeMap<String, i64>,
                cur: &mut BTreeMap<String, String>,
                best: &mut Option<(BTreeMap<String, String>, i64)>,
            ) {
                if let Some((_, bc)) = best
                    && cost + suffix[i] >= *bc
                {
                    return;
                }
                if i == objs.len() {
                    *best = Some((cur.clone(), cost));
                    return;
                }
                let o = &objs[i];
                let pin = pinned.and_then(|p| p.get(o)).map(String::as_str);
                let sz = g.sizes[o];
                let a = acc.get(o).copied().unwrap_or(0);
                for t in &g.tiers {
                    if pin.is_some_and(|p| p != t.name) {
                        continue;
                    }
                    let u = used.get(&t.name).copied().unwrap_or(0);
                    if u + sz > t.capacity {
                        continue;
                    }
                    let mut c = cost + a * t.latency;
                    if let Some(init) = initial
                        && let Some(prev_t) = init.get(o)
                        && prev_t != &t.name
                    {
                        c += g.migrate_cost(o, prev_t, &t.name);
                    }
                    *used.entry(t.name.clone()).or_insert(0) += sz;
                    cur.insert(o.clone(), t.name.clone());
                    rec(g, objs, acc, initial, pinned, suffix, i + 1, c, used, cur, best);
                    *used.get_mut(&t.name).unwrap() -= sz;
                    cur.remove(o);
                }
            }

            rec(
                self, &objs, acc, initial, pinned, &suffix, 0, 0, &mut used, &mut cur, &mut best,
            );
            best.ok_or_else(|| self.fail("objects do not fit the tiers".to_string()))
        }

        fn place(&self) -> Result<(BTreeMap<String, String>, i64), DomainError> {
            let mut total: BTreeMap<String, i64> = BTreeMap::new();
            for ph in &self.phases {
                for (o, &c) in &self.access[ph] {
                    *total.entry(o.clone()).or_insert(0) += c;
                }
            }
            self.place_phase(&total, None, None)
        }

        fn plan(&self) -> Result<(Vec<JsonValue>, i64, i64), DomainError> {
            let mut steps = Vec::new();
            let mut latency = 0i64;
            let mut migration = 0i64;
            let mut prev: Option<BTreeMap<String, String>> = None;
            for ph in &self.phases {
                let pinned: Option<BTreeMap<String, String>> = prev.as_ref().and_then(|pr| {
                    let mut m = BTreeMap::new();
                    for o in &self.objects {
                        if self.borrowed.contains(&(o.clone(), ph.clone())) {
                            m.insert(o.clone(), pr[o].clone());
                        }
                    }
                    (!m.is_empty()).then_some(m)
                });
                let (pl, _) = match self.place_phase(&self.access[ph], prev.as_ref(), pinned.as_ref())
                {
                    Ok(v) => v,
                    Err(e) => {
                        if pinned.is_some() {
                            return Err(self.fail(format!(
                                "pinning borrowed objects leaves no feasible placement before {ph}"
                            )));
                        }
                        return Err(e);
                    }
                };
                if let Some(ref pr) = prev {
                    for o in &self.objects {
                        if pl[o] != pr[o] {
                            steps.push(json!({
                                "Before": ph,
                                "Object": o,
                                "From": pr[o],
                                "To": pl[o],
                            }));
                            migration += self.migrate_cost(o, &pr[o], &pl[o]);
                        }
                    }
                }
                for (o, &c) in &self.access[ph] {
                    latency += c * self.tier_by_name(&pl[o]).map_or(0, |t| t.latency);
                }
                prev = Some(pl);
            }
            Ok((steps, latency, migration))
        }

        fn grade(&self) -> Result<(i64, i64, i64), DomainError> {
            let (_, lat, mig) = self.plan()?;
            let (_, stat) = self.place()?;
            Ok((lat / 1000, mig / 1000, stat / 1000))
        }

        fn check_budget(&self) -> Result<JsonValue, DomainError> {
            let (lat_us, mig_us, stat_us) = self.grade()?;
            if self.budget[0] > 0 && lat_us > self.budget[0] {
                return Err(self.fail(format!(
                    "latency {lat_us}µs exceeds the budget {}µs",
                    self.budget[0]
                )));
            }
            if self.budget[1] > 0 && mig_us > self.budget[1] {
                return Err(self.fail(format!(
                    "migration {mig_us}µs exceeds the budget {}µs",
                    self.budget[1]
                )));
            }
            Ok(json!({
                "latency_us": lat_us,
                "migration_us": mig_us,
                "static_latency_us": stat_us,
            }))
        }
    }

    fn run_sec25<T>(
        xs: Vec<T>,
        decl_of: impl Fn(&T) -> &str,
        is_report: bool,
        f: impl Fn(&T) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        if xs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(xs.len());
        let mut fields = BTreeMap::new();
        for x in &xs {
            let r = f(x)?;
            let d = decl_of(x).to_string();
            record.push(json!({ "decl": d, "result": r }));
            fields.insert(d, r);
        }
        let cbor = json_to_cbor(&JsonValue::Array(record));
        Ok(Some(if is_report {
            DomainOutcome::report(cbor, fields)
        } else {
            DomainOutcome::checked(cbor)
        }))
    }

    pub fn tier_place(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_tier(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut record = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            g.check()?;
            let (pl, cost) = g.place()?;
            let r = json!({ "placement": pl, "latency_ns": cost });
            record.push(json!({ "decl": g.decl, "result": r }));
            fields.insert(g.decl.clone(), r);
            let attr = format!(
                "tier_placed(objects={},latency_ns={cost})",
                g.objects.len()
            );
            crate::splice::attach_attr_if_safe(&mut out, &g.decl, &attr);
            let wname = format!(
                "__hi_tier_place_{}",
                crate::splice::sanitize_ident(&g.decl)
            );
            crate::splice::splice_int_witness(&mut out, wname, cost, vec![attr], g.span);
        }
        let cbor = json_to_cbor(&JsonValue::Array(record));
        Ok(Some(DomainOutcome::transform_with_fields(cbor, out, fields)))
    }

    pub fn tier_migrate(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_tier(v)?;
        run_sec25(gs, |g| &g.decl, true, |g| {
            g.check()?;
            let (steps, _, _) = g.plan()?;
            Ok(JsonValue::Array(steps))
        })
    }

    pub fn tier_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_tier(v)?;
        run_sec25(gs, |g| &g.decl, true, |g| {
            g.check()?;
            let (lat_us, mig_us, stat_us) = g.grade()?;
            Ok(json!({
                "latency_us": lat_us,
                "migration_us": mig_us,
                "static_latency_us": stat_us,
            }))
        })
    }

    pub fn tier_budget_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_tier(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            g.check()?;
            g.check_budget()
        })
    }

    // --- 9b. Tool qualification (`tool-error-analysis`, `validation-suite-gen`,
    //         `qualification-evidence`, `cert-check`, `--emit qualification`, `--emit validation-suite`) ---

    struct QualComponent {
        name: String,
        impact: i64,
        detection: i64,
    }

    struct QualProgram {
        decl: String,
        span: Span,
        components: Vec<QualComponent>,
        relations: BTreeMap<String, Vec<String>>,
        results: BTreeMap<String, [i64; 2]>,
        seed: u64,
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct QualEntry {
        component: String,
        #[serde(rename = "TCL")]
        tcl: i64,
        programs: String,
        passed: usize,
        failed: usize,
        prev: String,
        hash: String,
    }

    #[derive(Clone)]
    enum QExpr {
        Num(i64),
        Var,
        Bin(char, Box<QExpr>, Box<QExpr>),
    }

    impl QExpr {
        fn render(&self) -> String {
            match self {
                Self::Num(n) => n.to_string(),
                Self::Var => "x".to_string(),
                Self::Bin(op, l, r) => format!("({} {op} {})", l.render(), r.render()),
            }
        }

        fn eval(&self, x: i64) -> i64 {
            match self {
                Self::Num(n) => *n,
                Self::Var => x,
                Self::Bin('+', l, r) => l.eval(x).wrapping_add(r.eval(x)),
                Self::Bin('-', l, r) => l.eval(x).wrapping_sub(r.eval(x)),
                Self::Bin('*', l, r) => l.eval(x).wrapping_mul(r.eval(x)),
                _ => 0,
            }
        }

        fn fold(&self) -> Self {
            match self {
                Self::Num(_) | Self::Var => self.clone(),
                Self::Bin(op, l, r) => {
                    let fl = l.fold();
                    let fr = r.fold();
                    if let (Self::Num(a), Self::Num(b)) = (&fl, &fr) {
                        let v = match op {
                            '+' => a.wrapping_add(*b),
                            '-' => a.wrapping_sub(*b),
                            '*' => a.wrapping_mul(*b),
                            _ => 0,
                        };
                        return Self::Num(v);
                    }
                    match (*op, &fl, &fr) {
                        ('+', _, Self::Num(0))
                        | ('-', _, Self::Num(0))
                        | ('*', _, Self::Num(1)) => fl,
                        ('+', Self::Num(0), _) | ('*', Self::Num(1), _) => fr,
                        ('*', Self::Num(0), _) | ('*', _, Self::Num(0)) => Self::Num(0),
                        _ => Self::Bin(*op, Box::new(fl), Box::new(fr)),
                    }
                }
            }
        }

        fn commute(&self) -> Self {
            match self {
                Self::Bin(op @ ('+' | '*'), l, r) => {
                    Self::Bin(*op, Box::new(r.commute()), Box::new(l.commute()))
                }
                Self::Bin('-', l, r) => Self::Bin('-', Box::new(l.commute()), Box::new(r.commute())),
                other => other.clone(),
            }
        }

        fn apply_rel(&self, rel: &str) -> Option<Self> {
            match rel {
                "add-zero" => Some(Self::Bin('+', Box::new(self.clone()), Box::new(Self::Num(0)))),
                "mul-one" => Some(Self::Bin('*', Box::new(Self::Num(1)), Box::new(self.clone()))),
                "commute" => Some(self.commute()),
                "double-neg" => Some(Self::Bin(
                    '-',
                    Box::new(Self::Num(0)),
                    Box::new(Self::Bin('-', Box::new(Self::Num(0)), Box::new(self.clone()))),
                )),
                _ => None,
            }
        }
    }

    fn extract_qual(v: &DomainView) -> Result<Vec<QualProgram>, DomainError> {
        let mut out = Vec::new();
        for t in &v.traces {
            let mut g = QualProgram {
                decl: t.decl.clone(),
                span: Span::ZERO,
                components: Vec::new(),
                relations: BTreeMap::new(),
                results: BTreeMap::new(),
                seed: 1,
            };
            let mut active = false;
            for ev in &t.events {
                if base_name(&ev.effect) != "Qual" {
                    continue;
                }
                let mut s = Vec::new();
                let mut n = Vec::new();
                for a in &ev.values {
                    match a.kind {
                        ValueKind::Str => s.push(a.str_val.clone()),
                        ValueKind::Int | ValueKind::Nat => n.push(a.int),
                        _ => {
                            return Err(diagnostic(
                                QUAL_CODE,
                                a.span_or(ev.span),
                                format!(
                                    "{}: {} takes names and integer constants, not {a}",
                                    t.decl, ev.op
                                ),
                            )
                            .into());
                        }
                    }
                }
                let want = match ev.op.as_str() {
                    "component" => (1, 2),
                    "relation" => (2, 0),
                    "result" => (1, 2),
                    "seed" => (0, 1),
                    _ => continue,
                };
                if s.len() != want.0 || n.len() != want.1 {
                    return Err(diagnostic(
                        QUAL_CODE,
                        ev.span,
                        format!(
                            "{}: {} takes {} names and {} integers",
                            t.decl, ev.op, want.0, want.1
                        ),
                    )
                    .into());
                }
                match ev.op.as_str() {
                    "component" => g.components.push(QualComponent {
                        name: s[0].clone(),
                        impact: n[0],
                        detection: n[1],
                    }),
                    "relation" => g
                        .relations
                        .entry(s[0].clone())
                        .or_default()
                        .push(s[1].clone()),
                    "result" => {
                        g.results.insert(s[0].clone(), [n[0], n[1]]);
                    }
                    "seed" => g.seed = n[0] as u64,
                    _ => {}
                }
                if !active {
                    g.span = ev.span;
                }
                active = true;
            }
            if active {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl QualProgram {
        fn fail(&self, msg: String) -> DomainError {
            diagnostic(QUAL_CODE, self.span, format!("{}: {msg}", self.decl)).into()
        }

        fn tcl(&self) -> Result<BTreeMap<String, i64>, DomainError> {
            let mut out = BTreeMap::new();
            for c in &self.components {
                if !(1..=2).contains(&c.impact) || !(1..=3).contains(&c.detection) {
                    return Err(self.fail(format!(
                        "{} has impact {} / detection {} outside TI1–2 / TD1–3",
                        c.name, c.impact, c.detection
                    )));
                }
                let level = if c.impact == 1 { 1 } else { c.detection };
                out.insert(c.name.clone(), level);
            }
            Ok(out)
        }

        fn suite(&self, component: &str, count: usize) -> Result<(Vec<String>, usize, usize), DomainError> {
            let rels = self
                .relations
                .get(component)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for r in rels {
                if !matches!(r.as_str(), "add-zero" | "mul-one" | "commute" | "double-neg") {
                    return Err(self.fail(format!("unknown metamorphic relation {r:?}")));
                }
            }
            let mut s = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let mut next = |n: u64| -> u64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s % n
            };
            fn gen_expr(depth: usize, next: &mut impl FnMut(u64) -> u64) -> QExpr {
                if depth == 0 || next(3) == 0 {
                    if next(2) == 0 {
                        return QExpr::Var;
                    }
                    return QExpr::Num(next(5) as i64);
                }
                let op = ['+', '-', '*'][next(3) as usize];
                let l = gen_expr(depth - 1, next);
                let r = gen_expr(depth - 1, next);
                QExpr::Bin(op, Box::new(l), Box::new(r))
            }
            let mut programs = Vec::new();
            let mut pass = 0usize;
            let mut fail = 0usize;
            for _ in 0..count {
                let e = gen_expr(4, &mut next);
                let mut variants = vec![e.clone()];
                for r in rels {
                    if let Some(v) = e.apply_rel(r) {
                        variants.push(v);
                    }
                }
                for v in &variants {
                    programs.push(v.render());
                    let mut ok = true;
                    for x in [-3i64, 0, 1, 7] {
                        let want = e.eval(x);
                        if v.eval(x) != want || v.fold().eval(x) != want {
                            ok = false;
                        }
                    }
                    if ok {
                        pass += 1;
                    } else {
                        fail += 1;
                    }
                }
            }
            Ok((programs, pass, fail))
        }

        fn evidence(&self) -> Result<Vec<QualEntry>, DomainError> {
            let tcl = self.tcl()?;
            let mut names: Vec<String> = self.components.iter().map(|c| c.name.clone()).collect();
            names.sort();
            let mut prev = String::new();
            let mut out = Vec::with_capacity(names.len());
            for n in names {
                let (progs, mut pass, mut fail) = self.suite(&n, 32)?;
                if let Some(&r) = self.results.get(&n) {
                    pass += r[0].max(0) as usize;
                    fail += r[1].max(0) as usize;
                }
                let prog_hash = Hash::bytes(progs.join("\n").as_bytes()).to_string();
                let t = tcl[&n];
                let chain_in = format!("{n}|{t}|{prog_hash}|{pass}|{fail}|{prev}");
                let hash = Hash::bytes(chain_in.as_bytes()).to_string();
                let entry = QualEntry {
                    component: n,
                    tcl: t,
                    programs: prog_hash,
                    passed: pass,
                    failed: fail,
                    prev: prev.clone(),
                    hash: hash.clone(),
                };
                prev = hash;
                out.push(entry);
            }
            Ok(out)
        }

        fn check_bundle(&self, bundle: &[QualEntry]) -> Result<(), DomainError> {
            let mut prev = String::new();
            for e in bundle {
                let chain_in = format!(
                    "{}|{}|{}|{}|{}|{prev}",
                    e.component, e.tcl, e.programs, e.passed, e.failed
                );
                let h = Hash::bytes(chain_in.as_bytes()).to_string();
                if e.prev != prev || e.hash != h {
                    return Err(self.fail(format!("evidence chain broken at {}", e.component)));
                }
                prev = e.hash.clone();
                if e.tcl >= 2 {
                    if self
                        .relations
                        .get(&e.component)
                        .is_none_or(Vec::is_empty)
                    {
                        return Err(self.fail(format!(
                            "TCL{} component {} has no validation relations",
                            e.tcl, e.component
                        )));
                    }
                    if e.failed > 0 {
                        return Err(self.fail(format!(
                            "{} failed {} validation cases",
                            e.component, e.failed
                        )));
                    }
                }
            }
            Ok(())
        }
    }

    pub fn tool_error_analysis(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_qual(v)?;
        run_sec25(gs, |g| &g.decl, true, |g| Ok(json!(g.tcl()?)))
    }

    pub fn validation_suite_gen(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_qual(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            let mut out = JsonMap::new();
            for c in &g.components {
                let (progs, pass, fail) = g.suite(&c.name, 32)?;
                if fail > 0 {
                    return Err(DomainError::Message(format!(
                        "validation-suite: {} fails {fail} programs",
                        c.name
                    )));
                }
                out.insert(
                    c.name.clone(),
                    json!({ "programs": progs, "passed": pass, "failed": fail }),
                );
            }
            Ok(JsonValue::Object(out))
        })
    }

    pub fn qualification_evidence(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_qual(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            let b = g.evidence()?;
            g.check_bundle(&b)?;
            Ok(json!(b))
        })
    }

    pub fn cert_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_qual(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            let b = g.evidence()?;
            g.check_bundle(&b)?;
            Ok(json!({ "entries": b.len() }))
        })
    }

    pub fn emit_qualification(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let scoped = v.select(&["Qual"]);
        let gs = extract_qual(&scoped)?;
        require_single("qualification", "Qual declaration", gs.len())?;
        let g = &gs[0];
        let b = g.evidence()?;
        g.check_bundle(&b)?;
        let mut out = serde_json::to_vec_pretty(&b)
            .map_err(|e| DomainError::Message(e.to_string()))?;
        let back: Vec<QualEntry> =
            serde_json::from_slice(&out).map_err(|e| DomainError::Message(e.to_string()))?;
        g.check_bundle(&back).map_err(|e| {
            DomainError::Message(format!(
                "qualification: the written bundle does not check: {e}"
            ))
        })?;
        out.push(b'\n');
        Ok(out)
    }

    pub fn emit_validation_suite(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let scoped = v.select(&["Qual"]);
        let gs = extract_qual(&scoped)?;
        require_single("validation-suite", "Qual declaration", gs.len())?;
        let g = &gs[0];
        let mut b = String::new();
        for c in &g.components {
            let (progs, _, fail) = g.suite(&c.name, 32)?;
            if fail > 0 {
                return Err(DomainError::Message(format!(
                    "validation-suite: {} fails {fail} programs",
                    c.name
                )));
            }
            let _ = writeln!(b, "# {}\n{}", c.name, progs.join("\n"));
        }
        Ok(b.into_bytes())
    }

    // --- 9c. Optimized-code debugging (`debug-refine`, `debug-verify`, `ghost-state-emit`,
    //         `optimized-debug-check`, `--emit dap-ghosts`) ---

    const GENERATED_LOC: &str = "<generated>:0";

    struct DebugOp {
        kind: String,
        s: Vec<String>,
        l: Vec<String>,
        span: Span,
    }

    struct DebugProgram {
        decl: String,
        ops: Vec<DebugOp>,
    }

    fn extract_debug(v: &DomainView) -> Result<Vec<DebugProgram>, DomainError> {
        let r = ValueReader::new(v, DEBUG_CODE);
        let mut out = Vec::new();
        for t in &v.traces {
            let mut g = DebugProgram {
                decl: t.decl.clone(),
                ops: Vec::new(),
            };
            for ev in &t.events {
                if base_name(&ev.effect) != "Debug" {
                    continue;
                }
                let mut op = DebugOp {
                    kind: ev.op.clone(),
                    s: Vec::new(),
                    l: Vec::new(),
                    span: ev.span,
                };
                for a in &ev.values {
                    match a.kind {
                        ValueKind::Str => op.s.push(a.str_val.clone()),
                        ValueKind::Ctor if a.name.ends_with("SourceLoc.mk") => {
                            let file = r.str_field(a, "file", ev.span)?;
                            let line = r.int_field(a, "line", ev.span)?;
                            op.s.push(format!("{file}:{line}"));
                        }
                        ValueKind::Ctor => {
                            op.l = r.strs(a, ev.span, "instruction list")?;
                        }
                        ValueKind::Global => {
                            let d = r.global(a, ev.span)?;
                            let ps: Vec<&str> = d.params.iter().map(|p| p.name.as_str()).collect();
                            op.s.push(format!("{}({})", d.name, ps.join(", ")));
                        }
                        _ => {
                            return Err(diagnostic(
                                DEBUG_CODE,
                                ev.span,
                                format!(
                                    "{}: {} takes names, locations, lists and functions, not {a}",
                                    t.decl, ev.op
                                ),
                            )
                            .into());
                        }
                    }
                }
                g.ops.push(op);
            }
            if !g.ops.is_empty() {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl DebugProgram {
        fn fail(&self, op: &DebugOp, msg: String) -> DomainError {
            diagnostic(DEBUG_CODE, op.span, format!("{}: {msg}", self.decl)).into()
        }

        fn refine(&self) -> Result<BTreeMap<String, String>, DomainError> {
            let mut locs: BTreeMap<String, String> = BTreeMap::new();
            for op in &self.ops {
                match op.kind.as_str() {
                    "loc" => {
                        if op.s.len() < 2 {
                            return Err(self.fail(op, "malformed loc operation".to_string()));
                        }
                        locs.insert(op.s[0].clone(), op.s[1].clone());
                    }
                    "merge" => {
                        if op.s.len() < 2 {
                            return Err(self.fail(op, "malformed merge operation".to_string()));
                        }
                        let mut srcs = Vec::new();
                        for x in &op.l {
                            let Some(l) = locs.remove(x) else {
                                return Err(self.fail(
                                    op,
                                    format!("{} merges unknown instruction {x}", op.s[0]),
                                ));
                            };
                            srcs.push(l);
                        }
                        let loc = if let Some(first) = srcs.first() {
                            if srcs.iter().all(|s| s == first) {
                                first.clone()
                            } else {
                                GENERATED_LOC.to_string()
                            }
                        } else {
                            GENERATED_LOC.to_string()
                        };
                        locs.insert(op.s[1].clone(), loc);
                    }
                    "move" => {
                        if op.s.len() < 2 {
                            return Err(self.fail(op, "malformed move operation".to_string()));
                        }
                        if !locs.contains_key(&op.s[1]) {
                            return Err(
                                self.fail(op, format!("{} moves unknown {}", op.s[0], op.s[1]))
                            );
                        }
                    }
                    "erase" => {
                        if op.s.len() < 2 {
                            return Err(self.fail(op, "malformed erase operation".to_string()));
                        }
                        if locs.remove(&op.s[1]).is_none() {
                            return Err(
                                self.fail(op, format!("{} erases unknown {}", op.s[0], op.s[1]))
                            );
                        }
                    }
                    _ => {}
                }
            }
            Ok(locs)
        }

        fn verify(&self) -> Result<usize, DomainError> {
            let locs = self.refine()?;
            let mut n = 0usize;
            for op in &self.ops {
                match op.kind.as_str() {
                    "final" => {
                        if op.s.is_empty() {
                            return Err(self.fail(op, "malformed final operation".to_string()));
                        }
                        if !locs.contains_key(&op.s[0]) {
                            return Err(self.fail(
                                op,
                                format!("binary instruction {} has no source location", op.s[0]),
                            ));
                        }
                        n += 1;
                    }
                    "optout" => {
                        if op.s.is_empty() {
                            return Err(self.fail(op, "malformed optout operation".to_string()));
                        }
                        for x in &op.l {
                            if !locs.contains_key(x) {
                                return Err(self.fail(
                                    op,
                                    format!("{} is recovered from {x}, which did not survive", op.s[0]),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(n)
        }

        fn ghosts(&self) -> Vec<BTreeMap<String, String>> {
            let mut out = Vec::new();
            for op in &self.ops {
                if op.kind == "ghost" && op.s.len() >= 2 {
                    let mut m = BTreeMap::new();
                    m.insert("name".to_string(), op.s[0].clone());
                    m.insert("evaluateName".to_string(), op.s[1].clone());
                    m.insert("presentationHint".to_string(), "ghost,readOnly".to_string());
                    out.push(m);
                }
            }
            out.sort_by(|a, b| a["name"].cmp(&b["name"]));
            out
        }

        fn quality(&self) -> Result<(usize, usize), DomainError> {
            let locs = self.refine()?;
            let mut shown: Vec<String> = Vec::new();
            let mut want: Vec<String> = Vec::new();
            for op in &self.ops {
                match op.kind.as_str() {
                    "step" => {
                        if op.s.is_empty() {
                            return Err(self.fail(op, "malformed step operation".to_string()));
                        }
                        let Some(l) = locs.get(&op.s[0]) else {
                            return Err(self.fail(
                                op,
                                format!("stepped instruction {} has no location", op.s[0]),
                            ));
                        };
                        if l != GENERATED_LOC && shown.last() != Some(l) {
                            shown.push(l.clone());
                        }
                    }
                    "expect" => {
                        if op.s.is_empty() {
                            return Err(self.fail(op, "malformed expect operation".to_string()));
                        }
                        want.push(op.s[0].clone());
                    }
                    _ => {}
                }
            }
            if want.is_empty() {
                return Ok((1000, 0));
            }
            let mut dp = vec![vec![0usize; want.len() + 1]; shown.len() + 1];
            for i in 1..=shown.len() {
                for j in 1..=want.len() {
                    dp[i][j] = if shown[i - 1] == want[j - 1] {
                        dp[i - 1][j - 1] + 1
                    } else {
                        dp[i - 1][j].max(dp[i][j - 1])
                    };
                }
            }
            let score = dp[shown.len()][want.len()] * 1000 / want.len();
            let mut pos: BTreeMap<&str, usize> = BTreeMap::new();
            for (i, w) in want.iter().enumerate() {
                pos.entry(w.as_str()).or_insert(i);
            }
            let mut back = 0usize;
            for i in 1..shown.len() {
                if let (Some(&a), Some(&b)) =
                    (pos.get(shown[i - 1].as_str()), pos.get(shown[i].as_str()))
                    && b < a
                {
                    back += 1;
                }
            }
            Ok((score, back))
        }
    }

    pub fn debug_refine(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_debug(v)?;
        run_sec25(gs, |g| &g.decl, true, |g| Ok(json!(g.refine()?)))
    }

    pub fn debug_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_debug(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            let n = g.verify()?;
            Ok(json!({ "instructions": n }))
        })
    }

    pub fn ghost_state_emit(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_debug(v)?;
        run_sec25(gs, |g| &g.decl, false, |g| {
            let ghosts = g.ghosts();
            for gh in &ghosts {
                let eval_name = &gh["evaluateName"];
                let fn_name = eval_name.split('(').next().unwrap_or(eval_name);
                if v.decl(fn_name).is_none() {
                    return Err(DomainError::Message(format!(
                        "dap-ghosts: {fn_name} is not a function of the module"
                    )));
                }
            }
            Ok(json!(ghosts))
        })
    }

    pub fn optimized_debug_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_debug(v)?;
        run_sec25(gs, |g| &g.decl, true, |g| {
            let (score, back) = g.quality()?;
            Ok(json!({ "score_permille": score, "backward_steps": back }))
        })
    }

    pub fn emit_dap_ghosts(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let scoped = v.select(&["Debug"]);
        let gs = extract_debug(&scoped)?;
        let mut all = Vec::new();
        for g in &gs {
            for gh in g.ghosts() {
                let eval_name = &gh["evaluateName"];
                let fn_name = eval_name.split('(').next().unwrap_or(eval_name);
                if v.decl(fn_name).is_none() {
                    return Err(DomainError::Message(format!(
                        "dap-ghosts: {fn_name} is not a function of the module"
                    )));
                }
                all.push(gh);
            }
        }
        if all.is_empty() {
            return Err(DomainError::Message(
                "--emit dap-ghosts needs a ghost operation".to_string(),
            ));
        }
        let mut out = serde_json::to_vec_pretty(&all)
            .map_err(|e| DomainError::Message(e.to_string()))?;
        out.push(b'\n');
        Ok(out)
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/systems.rs::tier",
        subject: "Tier, Qual or std::debuginfo operation for this pass",
        effects: Some(&["Debug", "Qual", "Tier"]),
        passes: &[
            DomainPassSpec { name: "tier-place", class: DomainClass::Transform, run: tier_place },
            DomainPassSpec { name: "tier-migrate", class: DomainClass::Report, run: tier_migrate },
            DomainPassSpec { name: "tier-grade", class: DomainClass::Report, run: tier_grade },
            DomainPassSpec { name: "tool-error-analysis", class: DomainClass::Report, run: tool_error_analysis },
            DomainPassSpec { name: "validation-suite-gen", class: DomainClass::Artifact, run: validation_suite_gen },
            DomainPassSpec { name: "qualification-evidence", class: DomainClass::Artifact, run: qualification_evidence },
            DomainPassSpec { name: "cert-check", class: DomainClass::Check, run: cert_check },
            DomainPassSpec { name: "debug-refine", class: DomainClass::Report, run: debug_refine },
            DomainPassSpec { name: "debug-verify", class: DomainClass::Check, run: debug_verify },
            DomainPassSpec { name: "ghost-state-emit", class: DomainClass::Artifact, run: ghost_state_emit },
            DomainPassSpec { name: "optimized-debug-check", class: DomainClass::Report, run: optimized_debug_check },
            DomainPassSpec { name: "tier-budget-check", class: DomainClass::Check, run: tier_budget_check },
        ],
        emitters: &[
            DomainEmitterSpec { name: "qualification", emit: emit_qualification },
            DomainEmitterSpec { name: "validation-suite", emit: emit_validation_suite },
            DomainEmitterSpec { name: "dap-ghosts", emit: emit_dap_ghosts },
        ],
    };
}

// ===========================================================================
// Public table registration (9 tables, 55 passes, 5 emitters)
// ===========================================================================

static TABLES: &[&DomainTable] = &[
    &boot_dom::TABLE,
    &cfi_dom::TABLE,
    &datalayout_dom::TABLE,
    &embedded_dom::TABLE,
    &linmem_dom::TABLE,
    &link_dom::TABLE,
    &netio_dom::TABLE,
    &secure_dom::TABLE,
    &tier_dom::TABLE,
];

pub fn tables() -> &'static [&'static DomainTable] {
    TABLES
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn line_of(src: &str, byte_offset: u32) -> usize {
        let idx = (byte_offset as usize).min(src.len());
        src[..idx].bytes().filter(|&b| b == b'\n').count() + 1
    }

    fn run_table_pass(
        pass_name: &str,
        view: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        for &tbl in tables() {
            for spec in tbl.passes {
                if spec.name == pass_name {
                    let scoped;
                    let target = if let Some(effs) = tbl.effects {
                        scoped = view.select(effs);
                        &scoped
                    } else {
                        view
                    };
                    return (spec.run)(target);
                }
            }
        }
        panic!("pass {pass_name} not found in systems::tables()");
    }

    fn run_table_emit(emit_name: &str, view: &DomainView) -> Result<Vec<u8>, DomainError> {
        for &tbl in tables() {
            for em in tbl.emitters {
                if em.name == emit_name {
                    let scoped;
                    let target = if let Some(effs) = tbl.effects {
                        scoped = view.select(effs);
                        &scoped
                    } else {
                        view
                    };
                    return (em.emit)(target);
                }
            }
        }
        panic!("emitter {emit_name} not found in systems::tables()");
    }

    fn with_big_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap();
    }

    fn load_inline(src: &str) -> DomainView {
        let bytes = src.as_bytes();
        let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
            .unwrap_or_else(|e| panic!("elaborate inline: {e}"));
        let md = hi_kernel::check_and_decode(&m)
            .unwrap_or_else(|e| panic!("kernel check inline: {e}"));
        DomainView::from_module(md)
    }

    #[test]
    fn systems_table_inventory() {
        assert_eq!(tables().len(), 9);
        let pass_count: usize = tables().iter().map(|t| t.passes.len()).sum();
        let emit_count: usize = tables().iter().map(|t| t.emitters.len()).sum();
        assert_eq!(pass_count, 55);
        assert_eq!(emit_count, 5);
    }

    #[test]
    fn systems_reject_fixtures() {
        with_big_stack(|| {
            let cases = [
                ("testdata/reject/boot_unsealed.hi", "sealed-world-verify", "domain-boot", 22, "has no provider in the sealed image"),
                ("testdata/reject/feature_variant.hi", "feature-typecheck", "domain-feature", 22, "product: variant {Os Net Ram} has netlog calling store, which it does not contain"),
                ("testdata/reject/litmus_forbid.hi", "stateless-model-check", "domain-weakmem", 8, "sb: the forbidden outcome {T0.r1=1 T1.r1=1} is reachable; the outcomes are [T0.r1=0"),
                ("testdata/reject/hot_unknown.hi", "field-hotness", "domain-layout", 3, "Body has no field speed"),
                ("testdata/reject/prefetch_noloop.hi", "prefetch-place", "domain-layout", 4, "first: @[prefetch] needs a loop: the function never calls itself"),
                ("testdata/reject/soa_param.hi", "aos-to-soa", "domain-layout", 3, "Pair: a structure with parameters has no fixed column layout"),
                ("testdata/reject/tagged_unbounded.hi", "tagged-repr", "domain-layout", 3, "Wide: no word representation is provable from the refinements"),
                ("testdata/reject/embedded_cycle.hi", "sync-clock-check", "domain-embedded", 10, "loop: y and x read each other in the same instant; a Pre must break the cycle"),
                ("testdata/reject/embedded_fp.hi", "fp-check", "domain-embedded", 10, "polySpec: the rounding error of poly can reach 4.44e-10, above the 1e-12 tolerated"),
                ("testdata/reject/corec_unguarded.hi", "guard-check", "domain-checks", 11, "skip refers to skip in a call that forces it, outside a constructor guard: the definition"),
                ("testdata/reject/spectre_gadget.hi", "spec-ct-check", "domain-checks", 6, "the compiled code of main: a load in block main$body.inl2.gadget$body.inl1.bounds_hi_ok"),
                ("testdata/reject/footprint_budget.hi", "footprint-grade", "domain-linmem", 3, "table: footprint is up to 136 bytes, over its budget of 64"),
                ("testdata/reject/secure_boundary.hi", "capability-boundary-check", "domain-secure", 13, "across the trust boundary app → plugin into render"),
                ("testdata/reject/secure_equiv.hi", "contextual-eq-check", "domain-secure", 7, "summed is not contextually equivalent to doubled: the context answering [0 0] sees"),
                ("testdata/reject/driver_goal.hi", "driver-verify", "domain-driver", 20, "send: uart ends in state enabled, not its goal idle"),
                ("testdata/reject/driver_protocol.hi", "device-protocol-check", "domain-driver", 18, "send: in state idle, uart does not accept write DATA 65 (it accepts [write CTRL 1])"),
                ("testdata/reject/driver_window.hi", "driver-verify", "domain-driver", 10, "send: register STATUS at 0x2000 lies outside the driver's window [0x1000, 0x1040)"),
                ("testdata/reject/cert_failed.hi", "cert-check", "domain-qual", 6, "toolchain: folder failed 3 validation cases"),
                ("testdata/reject/debug_lost.hi", "debug-verify", "domain-debuginfo", 8, "loop: binary instruction i1 has no source location"),
                ("testdata/reject/tier_budget.hi", "tier-budget-check", "domain-tier", 6, "slow: latency 50000µs exceeds the budget 10µs"),
            ];

            for (file, pass, want_code, want_line, want_msg) in cases {
                let full = repo_root().join(file);
                let src = std::fs::read_to_string(&full).unwrap();
                let bytes = src.as_bytes();
                let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
                    .unwrap_or_else(|e| panic!("{file}/{pass}: elaborate: {e}"));
                let md = hi_kernel::check_and_decode(&m)
                    .unwrap_or_else(|e| panic!("{file}/{pass}: check: {e}"));
                let view = DomainView::from_module(md);
                match run_table_pass(pass, &view) {
                    Err(DomainError::Diagnostic(d)) => {
                        let got_line = line_of(&src, d.span.lo);
                        assert_eq!(d.code, want_code, "{file}/{pass}: {d}");
                        assert!(
                            d.message.contains(want_msg),
                            "{file}/{pass}: {:?} missing {:?}",
                            d.message,
                            want_msg
                        );
                        assert_eq!(got_line, want_line, "{file}/{pass}: line mismatch ({d})");
                    }
                    other => panic!("{file}/{pass}: expected Diagnostic({want_code}), got {other:?}"),
                }
            }

            // Test numa-place rejection directly (numa_unbounded.hi uses `region r` syntax).
            let v_numa = load_inline(
                "module reject::numa_call where\n  @[numa(1)]\n  total fn scratch (n : Nat) : Int = let a = array_new n 0 in array_len a\n",
            );
            match run_table_pass("numa-place", &v_numa) {
                Err(DomainError::Diagnostic(d)) => {
                    assert_eq!(d.code, "domain-layout");
                    assert!(d.message.contains("has no static footprint (array length n is not a"));
                }
                other => panic!("numa-place reject: got {other:?}"),
            }
        });
    }

    #[test]
    fn systems_positive_fixtures_and_emitters() {
        with_big_stack(|| {
            let load_file = |rel: &str| -> DomainView {
                let full = repo_root().join(rel);
                let src = std::fs::read_to_string(&full).unwrap();
                load_inline(&src)
            };
            let check_xform = |label: &str, p: &str, v: &DomainView| {
                let out = run_table_pass(p, v)
                    .unwrap_or_else(|e| panic!("{label}/{p}: {e}"))
                    .unwrap_or_else(|| panic!("{label}/{p}: declined unexpectedly"));
                let md = out.module.expect("transform must return module");
                let rc = hi_core::recertify(md)
                    .unwrap_or_else(|e| panic!("{label}/{p} recertify: {e}"));
                hi_kernel::check_module(&rc)
                    .unwrap_or_else(|e| panic!("{label}/{p} check: {e}"));
            };

            // 1. Boot + Feature + WeakMem + unikernel emitter
            let v_app = load_file("testdata/appliance.hi");
            for p in [
                "unikernel-lower", "sealed-world-verify", "system-call-erase", "image-emit",
                "bootstrap-ladder", "boot-provenance", "feature-typecheck", "feature-variant-check",
                "feature-specialize", "concurrent-opt-verify", "weak-mem-refine", "stateless-model-check",
            ] {
                assert!(run_table_pass(p, &v_app).unwrap().is_some(), "appliance/{p}");
            }
            let unik = run_table_emit("unikernel", &v_app).unwrap();
            assert!(unik.starts_with(b"\x7fELF"), "unikernel must be ELF64");

            // 2. CFI (derive + instrument)
            let v_svc = load_file("testdata/services.hi");
            assert!(run_table_pass("cfi-derive", &v_svc).unwrap().is_some());
            let v_cfi = load_inline(
                "module example::cfi_ok where\n  total fn f1 (x : Int) : Int = x + 1\n  total fn f2 (x : Int) : Int = x * 2\n  total fn apply (f : Int -> Int) (x : Int) : Int = f x\n  @[cfi]\n  total fn main (n : Int) : Int = apply f1 n + apply f2 n\n",
            );
            assert!(run_table_pass("cfi-derive", &v_cfi).unwrap().is_some());
            assert!(run_table_pass("cfi-instrument", &v_cfi).unwrap().is_some());

            // 3. Linmem + DataLayout + NetIO transforms (all 7 transforms recertified!)
            let v_s13 = load_file("testdata/systems13.hi");
            assert!(run_table_pass("footprint-grade", &v_s13).unwrap().is_some());
            for p in ["field-hotness", "aos-to-soa", "tagged-repr", "zero-copy-lower"] {
                check_xform("systems13.hi", p, &v_s13);
            }
            let v_loc = load_inline(
                "module example::loc_ok where\n  @[open] import std::io\n  @[prefetch]\n  total fn strideSum (a : Array Int) (i : Nat) (n : Nat) (acc : Int) : Int\n    decreases n - i\n    = if i ≥ n then acc else strideSum a (i + 16) n (acc +% array_get a (i % array_len a))\n  @[numa(0)]\n  total fn scratch : Int = let a = array_new 16 0 in array_len a\n  @[poll]\n  fn getLine : String = readStdin 16\n  fn main : Int = scratch\n",
            );
            for p in ["prefetch-place", "numa-place", "poll-vs-intr"] {
                check_xform("loc_ok", p, &v_loc);
            }

            // 4. Embedded + Higher-rank + Checks + Isabelle
            let v_fw = load_file("testdata/firmware.hi");
            for p in [
                "sync-clock-check", "reactor-schedule", "intermittent-checkpoint",
                "energy-grade", "fp-check", "precision-tune",
            ] {
                assert!(run_table_pass(p, &v_fw).unwrap().is_some(), "firmware/{p}");
            }
            let v_r2 = load_file("testdata/rank2.hi");
            assert!(run_table_pass("higher-rank-elab", &v_r2).unwrap().is_some());
            let v_chk = load_inline(
                "module example::chk_ok where\n  @[open] import std::codegen\n  data Seq where\n    SCons : Int -> (Unit -> Seq) -> Seq\n  @[corecursive]\n  partial fn nats (n : Int) (u : Unit) : Seq = SCons n (nats (n +% 1))\n  @[spec_ct]\n  total fn safe (x : Int) : Int = x + 1\n  total fn model : CostModel = { perInstruction := 1, perBlock := 2, perCall := 5, perLoad := 3 }\n  total fn pos (n : Nat) : Int\n    ensures result ≥ 0\n    = n + 1\n  fn main : Int = safe (pos 4)\n",
            );
            for p in ["guard-check", "spec-ct-check", "ml-cost-model", "gradual-verify"] {
                assert!(run_table_pass(p, &v_chk).unwrap().is_some(), "chk_ok/{p}");
            }
            let v_lem = load_file("testdata/lemmas.hi");
            assert!(run_table_pass("isabelle-export", &v_lem).unwrap().is_some());
            let isa = run_table_emit("isabelle", &v_lem).unwrap();
            assert!(String::from_utf8_lossy(&isa).contains("theory Exported"));

            // 5. Link + CombSched
            let v_lnk = load_inline(
                "module example::lnk_ok where\n  @[open] import std::codegen\n  @[schedule]\n  total fn poly (x : Int) : Int = let a = x * x in let b = a + x in let c = b * 3 in c + a + 7\n  total fn policy : SchedPolicy = { critical := 2, latency := 1, fanout := 1 }\n  @[verify_link]\n  fn main : Int = poly 5\n",
            );
            for p in [
                "mold-link", "bisection-link-verify", "scheduler-combinatorial", "rl-suggest-validate",
            ] {
                assert!(run_table_pass(p, &v_lnk).unwrap().is_some(), "lnk_ok/{p}");
            }

            // 6. Secure + Driver
            let v_sec = load_file("testdata/secure.hi");
            for p in [
                "secure-compile-verify", "contextual-eq-check", "capability-boundary-check",
            ] {
                assert!(run_table_pass(p, &v_sec).unwrap().is_some(), "secure/{p}");
            }
            let v_drv = load_file("testdata/driver.hi");
            assert!(run_table_pass("device-protocol-check", &v_drv).unwrap().is_some());
            assert!(run_table_pass("driver-verify", &v_drv).unwrap().is_some());

            // 7. Tier + Qual + DebugInfo + 3 emitters
            let v_q = load_file("testdata/qualified.hi");
            for p in [
                "tier-place", "tier-migrate", "tier-grade", "tier-budget-check",
                "tool-error-analysis", "validation-suite-gen", "qualification-evidence",
                "cert-check", "debug-refine", "debug-verify", "ghost-state-emit",
                "optimized-debug-check",
            ] {
                assert!(run_table_pass(p, &v_q).unwrap().is_some(), "qualified/{p}");
            }
            for em in ["qualification", "validation-suite", "dap-ghosts"] {
                assert!(!run_table_emit(em, &v_q).unwrap().is_empty(), "emit {em}");
            }

            // 8. Irrelevant plain module declines cleanly on non-applicable passes.
            let v_plain = load_inline("module example::plain where\n  total fn id (x : Int) : Int = x\n");
            for &tbl in tables() {
                for spec in tbl.passes {
                    if spec.name == "footprint-grade" {
                        assert!(run_table_pass(spec.name, &v_plain).unwrap().is_some());
                    } else {
                        assert!(
                            run_table_pass(spec.name, &v_plain).unwrap().is_none(),
                            "plain module should decline {}",
                            spec.name
                        );
                    }
                }
            }
        });
    }
}
