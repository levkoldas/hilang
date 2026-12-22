//! Language Core domain family (`fx`, `lambda`, `lang`).
//!
//! Implements 3 domain tables, 28 domain passes, and 5 `--emit` artifact emitters:
//! - `fx` (8 passes, 1 emitter: `wasmfx`)
//! - `lambda` (12 passes, 3 emitters: `wasm`, `ebpf`, `provenance`)
//! - `lang` (8 passes, 1 emitter: `wit`)

use crate::domain::DomainTable;

/// Returns all 3 Language Core domain tables.
pub fn tables() -> &'static [&'static DomainTable] {
    static TABLES: &[&DomainTable] = &[&fx::TABLE, &lambda::TABLE, &lang::TABLE];
    TABLES
}

// ===========================================================================
// Shared helpers for Language Core domains
// ===========================================================================

mod common {
    use std::collections::{BTreeMap, BTreeSet};

    use hi_base::{Mult, Span};
    use hi_hash::CborValue;
    use hi_kernel::ast::{Decl, ModuleData, Pattern, PatternKind, Term, TermKind};

    use crate::view::{base_name, operation_parts};

    /// Parses every occurrence of `@[name]` or `@[name(a, b, ...)]` on `d`.
    pub fn attr_each(d: &Decl, name: &str) -> Vec<Vec<String>> {
        let mut out = Vec::new();
        for raw in &d.attributes {
            let s = raw.trim();
            if s == name {
                out.push(Vec::new());
                continue;
            }
            if let Some(rest) = s.strip_prefix(name)
                && let Some(inner) = rest.strip_prefix('(').and_then(|r| r.strip_suffix(')'))
            {
                let args = split_attr_args(inner);
                out.push(args);
            }
        }
        out
    }

    fn split_attr_args(inner: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut in_quotes = false;
        let mut escaped = false;
        for ch in inner.chars() {
            if escaped {
                cur.push(ch);
                escaped = false;
                continue;
            }
            if ch == '\\' && in_quotes {
                escaped = true;
                continue;
            }
            if ch == '"' {
                in_quotes = !in_quotes;
                continue;
            }
            if ch == ',' && !in_quotes {
                let trimmed = cur.trim().to_string();
                if !trimmed.is_empty() {
                    out.push(trimmed);
                }
                cur.clear();
                continue;
            }
            cur.push(ch);
        }
        let trimmed = cur.trim().to_string();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
        out
    }

    pub fn is_foreign(name: &str) -> bool {
        name.contains("::")
    }

    /// Returns the applied function/constructor name and its argument slice if `t` is an `App`.
    pub fn term_head(t: &Term) -> (&str, &[Term]) {
        if t.kind == TermKind::App
            && let Some(first) = t.args.first()
            && first.kind == TermKind::Var
        {
            return (&first.name, &t.args[1..]);
        }
        ("", &[])
    }

    /// Collects all variable names bound by pattern `p`.
    pub fn pattern_vars(p: Option<&Pattern>, out: &mut Vec<String>) {
        let Some(p) = p else {
            return;
        };
        if p.kind == PatternKind::Var && !p.name.is_empty() {
            out.push(p.name.clone());
        }
        for a in &p.args {
            pattern_vars(Some(a), out);
        }
    }

    /// Chooses the program entry function among the module's own declarations.
    pub fn pick_entry(md: &ModuleData) -> Option<&Decl> {
        let funcs: Vec<&Decl> = md
            .decls
            .iter()
            .filter(|d| d.kind == "fn" && d.body.is_some() && !is_foreign(&d.name))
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

    /// Returns the effect-lowering root: `Some("")` for a separately compiled library
    /// (whose `export`-modifier functions are the roots), `Some(entry_name)` for a
    /// program with an entry, or `None` when neither exists.
    pub fn effect_root(md: &ModuleData) -> Option<&str> {
        if md
            .decls
            .iter()
            .any(|d| d.kind == "fn" && d.has_modifier("export"))
        {
            return Some("");
        }
        pick_entry(md).map(|d| d.name.as_str())
    }

    /// Walks non-type subterms of `t`.
    pub fn walk_value_terms(t: &Term, f: &mut impl FnMut(&Term)) {
        if t.is_type() {
            return;
        }
        f(t);
        for a in &t.args {
            walk_value_terms(a, f);
        }
        for c in &t.cases {
            if let Some(body) = c.body.as_deref() {
                walk_value_terms(body, f);
            }
        }
    }

    pub fn term_performs(t: &Term) -> bool {
        let mut found = false;
        walk_value_terms(t, &mut |x| {
            if x.kind == TermKind::Perform {
                found = true;
            }
        });
        found
    }

    pub fn term_contains_resume(t: &Term) -> bool {
        let mut found = false;
        walk_value_terms(t, &mut |x| {
            if x.kind == TermKind::Resume {
                found = true;
            }
        });
        found
    }

    pub fn term_mentions(t: &Term, x: &str) -> bool {
        let mut found = false;
        walk_value_terms(t, &mut |y| {
            if y.kind == TermKind::Var && y.name == x {
                found = true;
            }
        });
        found
    }

    /// Largest number of resumptions along one evaluation path of `t`.
    pub fn fx_max_resumes(t: &Term) -> usize {
        if t.is_type() {
            return 0;
        }
        match t.kind {
            TermKind::If if t.args.len() == 3 => {
                fx_max_resumes(&t.args[0])
                    + fx_max_resumes(&t.args[1]).max(fx_max_resumes(&t.args[2]))
            }
            TermKind::Match => {
                let arm_max = t
                    .cases
                    .iter()
                    .filter_map(|c| c.body.as_deref())
                    .map(fx_max_resumes)
                    .max()
                    .unwrap_or(0);
                let scrut = t.args.first().map_or(0, fx_max_resumes);
                scrut + arm_max
            }
            _ => {
                let self_res = usize::from(t.kind == TermKind::Resume);
                self_res + t.args.iter().map(fx_max_resumes).sum::<usize>()
            }
        }
    }

    /// Whether every evaluation path of `t` ends in exactly one `resume` in tail position.
    pub fn fx_tail_resumptive(t: &Term) -> bool {
        match t.kind {
            TermKind::Resume => {
                !t.args.is_empty() && t.args.iter().all(|a| !term_contains_resume(a))
            }
            TermKind::If => {
                t.args.len() == 3
                    && !term_contains_resume(&t.args[0])
                    && fx_tail_resumptive(&t.args[1])
                    && fx_tail_resumptive(&t.args[2])
            }
            TermKind::Let => {
                t.args.len() == 2
                    && !term_contains_resume(&t.args[0])
                    && fx_tail_resumptive(&t.args[1])
            }
            TermKind::Match => {
                !t.args.is_empty()
                    && !term_contains_resume(&t.args[0])
                    && !t.cases.is_empty()
                    && t.cases
                        .iter()
                        .all(|c| c.body.as_deref().is_some_and(fx_tail_resumptive))
            }
            _ => false,
        }
    }

    #[derive(Debug, Clone)]
    pub struct ClauseInfo {
        pub op: String,
        pub resumes: usize,
        pub tail: bool,
        pub performs: bool,
        pub span: Span,
    }

    impl ClauseInfo {
        pub fn repr(&self) -> &'static str {
            if self.tail && !self.performs {
                "in-place"
            } else if self.resumes == 0 {
                "abort"
            } else {
                "yield"
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct HandlerInfo {
        pub name: String,
        pub multishot: bool,
        pub clauses: Vec<ClauseInfo>,
    }

    #[derive(Debug, Clone)]
    pub enum EffectIssue {
        Unhandled {
            func: String,
            op: String,
            effect: String,
            span: Span,
        },
        MultishotLinearCapture {
            decl: String,
            op_label: String,
            var: String,
            span: Span,
        },
    }

    #[derive(Debug, Clone)]
    pub struct EffectAnalysis {
        pub entry: String,
        pub handles: usize,
        pub specialized: usize,
        pub continuations: BTreeMap<String, usize>,
        pub closures: usize,
        pub native_ops: Vec<String>,
    }

    /// Performs reachability & generalized evidence-passing analysis from `root`
    /// (or all `export` functions when `root == ""`).
    ///
    /// Verifies:
    /// - Every reachable non-native `perform` is handled by an enclosing handler
    /// - No continuation of a multishot handler's operation captures a linear value
    /// - Tracks handler installations, specialized callees, continuation constructors,
    ///   and remaining native/builtin operations
    pub fn analyze_effects(
        md: &ModuleData,
        root: &str,
    ) -> Result<EffectAnalysis, EffectIssue> {
        let mut decls_by_name: BTreeMap<&str, &Decl> = BTreeMap::new();
        let mut handlers: BTreeMap<&str, (&Decl, HandlerInfo)> = BTreeMap::new();
        let mut native_effects: BTreeSet<&str> = BTreeSet::new();

        for d in &md.decls {
            decls_by_name.insert(d.name.as_str(), d);
            if d.kind == "effect" && d.has_attr("native") {
                native_effects.insert(d.name.as_str());
            }
            if d.kind == "handler" {
                let mut clauses = Vec::new();
                for c in &d.clauses {
                    let (resumes, tail, performs) = match c.body.as_deref() {
                        Some(b) => (fx_max_resumes(b), fx_tail_resumptive(b), term_performs(b)),
                        None => (0, false, false),
                    };
                    clauses.push(ClauseInfo {
                        op: c.name.clone(),
                        resumes,
                        tail,
                        performs,
                        span: c.span,
                    });
                }
                handlers.insert(
                    d.name.as_str(),
                    (
                        d,
                        HandlerInfo {
                            name: d.name.clone(),
                            multishot: d.is_multishot(),
                            clauses,
                        },
                    ),
                );
            }
        }

        let roots: Vec<&Decl> = if root.is_empty() {
            md.decls
                .iter()
                .filter(|d| d.kind == "fn" && d.body.is_some() && d.has_modifier("export"))
                .collect()
        } else {
            decls_by_name
                .get(root)
                .copied()
                .into_iter()
                .collect()
        };

        let mut walker = EffectWalker {
            decls: decls_by_name,
            handlers,
            native_effects,
            visited: BTreeSet::new(),
            visited_handlers: BTreeSet::new(),
            handles: 0,
            specialized: 0,
            conts: BTreeMap::new(),
            cont_seq: 0,
            native_ops: BTreeSet::new(),
        };

        let empty_ev: BTreeMap<(String, String), String> = BTreeMap::new();
        for r in roots {
            walker.visit_decl(r, &empty_ev)?;
        }

        // Also run `hi_core::lower_effects` to gather closure/handler statistics.
        let core_stats = hi_core::lower_effects(md.clone(), root)
            .map(|(_, s)| s)
            .unwrap_or_default();

        Ok(EffectAnalysis {
            entry: root.to_string(),
            handles: walker.handles.max(core_stats.handlers),
            specialized: walker.specialized.max(core_stats.specialized),
            continuations: walker.conts,
            closures: core_stats.closures,
            native_ops: walker.native_ops.into_iter().collect(),
        })
    }

    type EvMap = BTreeMap<(String, String), String>;

    type EvKey = Vec<((String, String), String)>;

    struct EffectWalker<'a> {
        decls: BTreeMap<&'a str, &'a Decl>,
        handlers: BTreeMap<&'a str, (&'a Decl, HandlerInfo)>,
        native_effects: BTreeSet<&'a str>,
        visited: BTreeSet<(String, EvKey)>,
        visited_handlers: BTreeSet<(String, EvKey)>,
        handles: usize,
        specialized: usize,
        conts: BTreeMap<String, usize>,
        cont_seq: usize,
        native_ops: BTreeSet<String>,
    }

    impl<'a> EffectWalker<'a> {
        fn ev_key(ev: &EvMap) -> Vec<((String, String), String)> {
            ev.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
        }

        fn is_native_effect(&self, eff: &str) -> bool {
            if eff.is_empty() {
                return false;
            }
            if self.native_effects.contains(eff) {
                return true;
            }
            let suffix = format!("::{eff}");
            self.native_effects
                .iter()
                .any(|n| *n == eff || n.ends_with(&suffix))
        }

        fn lookup_handler<'b>(
            &'b self,
            ev: &'b EvMap,
            op_label: &str,
        ) -> Option<(&'b str, &'b HandlerInfo, &'b ClauseInfo)> {
            let (eff, op) = operation_parts(op_label);
            let hname = ev
                .get(&(eff.to_string(), op.to_string()))
                .or_else(|| ev.get(&(base_name(eff).to_string(), op.to_string())))
                .map(String::as_str)?;
            let (_, hinfo) = self.handlers.get(hname)?;
            let clause = hinfo.clauses.iter().find(|c| {
                let (ce, co) = operation_parts(&c.op);
                co == op && (ce == eff || base_name(ce) == base_name(eff))
            })?;
            Some((hname, hinfo, clause))
        }

        fn visit_decl(&mut self, d: &'a Decl, ev: &EvMap) -> Result<(), EffectIssue> {
            let Some(body) = d.body.as_deref() else {
                return Ok(());
            };
            let key = (d.name.clone(), Self::ev_key(ev));
            if !self.visited.insert(key) {
                return Ok(());
            }
            if !ev.is_empty() {
                self.specialized += 1;
            }
            let linear: Vec<String> = d
                .params
                .iter()
                .filter(|p| p.mult == Mult::Linear)
                .map(|p| p.name.clone())
                .collect();
            let lam_env: BTreeMap<String, &'a Term> = BTreeMap::new();
            self.walk_term(&d.name, body, ev, &linear, &[], &lam_env)
        }

        fn visit_handler_clauses(&mut self, hname: &str, outer_ev: &EvMap) -> Result<(), EffectIssue> {
            let key = (hname.to_string(), Self::ev_key(outer_ev));
            if !self.visited_handlers.insert(key) {
                return Ok(());
            }
            let Some(&(hdecl, _)) = self.handlers.get(hname) else {
                return Ok(());
            };
            let linear: Vec<String> = hdecl
                .params
                .iter()
                .filter(|p| p.mult == Mult::Linear)
                .map(|p| p.name.clone())
                .collect();
            let lam_env: BTreeMap<String, &'a Term> = BTreeMap::new();
            for clause in &hdecl.clauses {
                if let Some(body) = clause.body.as_deref() {
                    self.walk_term(hname, body, outer_ev, &linear, &[], &lam_env)?;
                }
            }
            Ok(())
        }

        fn walk_term(
            &mut self,
            cur_fn: &str,
            t: &'a Term,
            ev: &EvMap,
            linear: &[String],
            rest: &[&'a Term],
            lam_env: &BTreeMap<String, &'a Term>,
        ) -> Result<(), EffectIssue> {
            if t.is_type() {
                return Ok(());
            }
            match t.kind {
                TermKind::Handle if t.args.len() >= 2 => {
                    self.handles += 1;
                    let (hname, hargs): (&str, &[Term]) = match t.args[1].kind {
                        TermKind::Var => (t.args[1].name.as_str(), &[]),
                        TermKind::App
                            if !t.args[1].args.is_empty()
                                && t.args[1].args[0].kind == TermKind::Var =>
                        {
                            (t.args[1].args[0].name.as_str(), &t.args[1].args[1..])
                        }
                        _ => ("", &[]),
                    };
                    for a in hargs {
                        self.walk_term(cur_fn, a, ev, linear, rest, lam_env)?;
                    }
                    let mut inner_ev = ev.clone();
                    if let Some((_, hinfo)) = self.handlers.get(hname) {
                        for c in &hinfo.clauses {
                            let (ce, co) = operation_parts(&c.op);
                            inner_ev.insert((ce.to_string(), co.to_string()), hinfo.name.clone());
                            if base_name(ce) != ce {
                                inner_ev.insert(
                                    (base_name(ce).to_string(), co.to_string()),
                                    hinfo.name.clone(),
                                );
                            }
                        }
                    }
                    self.visit_handler_clauses(hname, ev)?;
                    self.walk_term(cur_fn, &t.args[0], &inner_ev, linear, rest, lam_env)
                }
                TermKind::Perform => {
                    for (i, a) in t.args.iter().enumerate() {
                        let mut sub_rest: Vec<&'a Term> = t.args[i + 1..].iter().collect();
                        sub_rest.extend_from_slice(rest);
                        self.walk_term(cur_fn, a, ev, linear, &sub_rest, lam_env)?;
                    }
                    let (eff, op) = operation_parts(&t.name);
                    if let Some((_, hinfo, clause)) = self.lookup_handler(ev, &t.name) {
                        if hinfo.multishot {
                            for x in linear {
                                if rest.iter().any(|r| term_mentions(r, x)) {
                                    return Err(EffectIssue::MultishotLinearCapture {
                                        decl: cur_fn.to_string(),
                                        op_label: t.name.clone(),
                                        var: x.clone(),
                                        span: t.span,
                                    });
                                }
                            }
                        }
                        if clause.repr() != "in-place" {
                            self.conts.entry("Kid%".to_string()).or_insert(0);
                            if !rest.is_empty() {
                                self.cont_seq += 1;
                                let cname = format!("K%{}", self.cont_seq);
                                let captured = count_captured_vars(rest);
                                self.conts.insert(cname, captured);
                            }
                        }
                        return Ok(());
                    }
                    let builtin_throw = eff.is_empty() && op == "throw";
                    if builtin_throw || self.is_native_effect(eff) {
                        self.native_ops.insert(t.name.clone());
                        return Ok(());
                    }
                    Err(EffectIssue::Unhandled {
                        func: cur_fn.to_string(),
                        op: op.to_string(),
                        effect: eff.to_string(),
                        span: t.span,
                    })
                }
                TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                    let b = &t.binds[0];
                    let mut inner_lam = lam_env.clone();
                    if t.args[0].kind == TermKind::Lam {
                        inner_lam.insert(b.name.clone(), &t.args[0]);
                    } else {
                        let mut rhs_rest = Vec::with_capacity(1 + rest.len());
                        rhs_rest.push(&t.args[1]);
                        rhs_rest.extend_from_slice(rest);
                        self.walk_term(cur_fn, &t.args[0], ev, linear, &rhs_rest, lam_env)?;
                    }
                    let mut inner_lin: Vec<String> = linear
                        .iter()
                        .filter(|x| x.as_str() != b.name)
                        .cloned()
                        .collect();
                    if b.mult == Mult::Linear {
                        inner_lin.push(b.name.clone());
                    }
                    self.walk_term(cur_fn, &t.args[1], ev, &inner_lin, rest, &inner_lam)
                }
                TermKind::Lam => {
                    let mut inner_lin: Vec<String> = linear
                        .iter()
                        .filter(|x| !t.binds.iter().any(|b| &b.name == *x))
                        .cloned()
                        .collect();
                    for b in &t.binds {
                        if b.mult == Mult::Linear {
                            inner_lin.push(b.name.clone());
                        }
                    }
                    for a in &t.args {
                        self.walk_term(cur_fn, a, ev, &inner_lin, &[], lam_env)?;
                    }
                    Ok(())
                }
                TermKind::If | TermKind::Match => {
                    if let Some(first) = t.args.first() {
                        self.walk_term(cur_fn, first, ev, linear, rest, lam_env)?;
                    }
                    for a in t.args.iter().skip(1) {
                        self.walk_term(cur_fn, a, ev, linear, rest, lam_env)?;
                    }
                    for c in &t.cases {
                        if let Some(body) = c.body.as_deref() {
                            let mut pvars = Vec::new();
                            pattern_vars(c.pattern.as_ref(), &mut pvars);
                            let inner_lin: Vec<String> = linear
                                .iter()
                                .filter(|x| !pvars.contains(x))
                                .cloned()
                                .collect();
                            self.walk_term(cur_fn, body, ev, &inner_lin, rest, lam_env)?;
                        }
                    }
                    Ok(())
                }
                TermKind::App if !t.args.is_empty() => {
                    for (i, a) in t.args.iter().enumerate().skip(1) {
                        let mut sub_rest: Vec<&'a Term> = t.args[i + 1..].iter().collect();
                        sub_rest.extend_from_slice(rest);
                        self.walk_term(cur_fn, a, ev, linear, &sub_rest, lam_env)?;
                    }
                    let head = &t.args[0];
                    if head.kind == TermKind::Var {
                        if let Some(&lam) = lam_env.get(&head.name) {
                            self.walk_term(cur_fn, lam, ev, linear, &[], lam_env)?;
                        } else if let Some(&callee) = self.decls.get(head.name.as_str())
                            && callee.kind == "fn"
                        {
                            self.visit_decl(callee, ev)?;
                        }
                    } else {
                        self.walk_term(cur_fn, head, ev, linear, rest, lam_env)?;
                    }
                    Ok(())
                }
                TermKind::Var => {
                    if let Some(&lam) = lam_env.get(&t.name) {
                        self.walk_term(cur_fn, lam, ev, linear, &[], lam_env)?;
                    } else if let Some(&callee) = self.decls.get(t.name.as_str())
                        && callee.kind == "fn"
                        && callee.params.is_empty()
                    {
                        self.visit_decl(callee, ev)?;
                    }
                    Ok(())
                }
                _ => {
                    for (i, a) in t.args.iter().enumerate() {
                        let mut sub_rest: Vec<&'a Term> = t.args[i + 1..].iter().collect();
                        sub_rest.extend_from_slice(rest);
                        self.walk_term(cur_fn, a, ev, linear, &sub_rest, lam_env)?;
                    }
                    for c in &t.cases {
                        if let Some(body) = c.body.as_deref() {
                            self.walk_term(cur_fn, body, ev, linear, rest, lam_env)?;
                        }
                    }
                    Ok(())
                }
            }
        }
    }

    fn count_captured_vars(rest: &[&Term]) -> usize {
        let mut names = BTreeSet::new();
        for &r in rest {
            walk_value_terms(r, &mut |x| {
                if x.kind == TermKind::Var && !x.name.contains("::") {
                    names.insert(x.name.clone());
                }
            });
        }
        names.len()
    }

    /// Standard RFC 4648 base64 encoder.
    pub fn base64_encode(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(triple & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    /// Standard RFC 4648 base64 decoder.
    pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
        let bytes: Vec<u8> = input
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        if !bytes.len().is_multiple_of(4) {
            return Err("invalid base64 length".to_string());
        }
        let val = |b: u8| -> Result<u8, String> {
            match b {
                b'A'..=b'Z' => Ok(b - b'A'),
                b'a'..=b'z' => Ok(b - b'a' + 26),
                b'0'..=b'9' => Ok(b - b'0' + 52),
                b'+' => Ok(62),
                b'/' => Ok(63),
                _ => Err(format!("invalid base64 byte {b:#x}")),
            }
        };
        let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
        for chunk in bytes.as_chunks::<4>().0 {
            let a = val(chunk[0])?;
            let b = val(chunk[1])?;
            let pad1 = chunk[2] == b'=';
            let pad2 = chunk[3] == b'=';
            if pad1 && !pad2 {
                return Err("malformed base64 padding".to_string());
            }
            let c = if pad1 { 0 } else { val(chunk[2])? };
            let d = if pad2 { 0 } else { val(chunk[3])? };
            let triple = ((a as u32) << 18) | ((b as u32) << 12) | ((c as u32) << 6) | (d as u32);
            out.push(((triple >> 16) & 0xff) as u8);
            if !pad1 {
                out.push(((triple >> 8) & 0xff) as u8);
            }
            if !pad2 {
                out.push((triple & 0xff) as u8);
            }
        }
        Ok(out)
    }

    pub fn cbor_str_array(items: &[String]) -> CborValue {
        CborValue::Array(items.iter().cloned().map(CborValue::Text).collect())
    }
}

// ===========================================================================
// Domain 1: fx (Effect-handler lowering, linearity, WasmFX)
// ===========================================================================

mod fx {
    use std::collections::{BTreeMap, BTreeSet};

    use hi_base::{Mult, Span};
    use hi_hash::CborValue;
    use hi_kernel::ast::{ModuleData, PatternKind, Term, TermKind};
    use serde_json::json;

    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map,
    };
    use crate::view::{DomainView, base_name, diagnostic, operation_parts};

    use super::common::{
        ClauseInfo, EffectIssue, analyze_effects, cbor_str_array, effect_root, fx_max_resumes,
        fx_tail_resumptive, pattern_vars, term_mentions, term_performs, walk_value_terms,
    };

    pub const DIAG_CODE: &str = "domain-fx";

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/language_core.rs::fx",
        subject: "handler declaration",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "wasmfx-lower",
                class: DomainClass::Artifact,
                run: pass_wasmfx_lower,
            },
            DomainPassSpec {
                name: "cont-type-check",
                class: DomainClass::Check,
                run: pass_cont_type_check,
            },
            DomainPassSpec {
                name: "resume-linearity",
                class: DomainClass::Report,
                run: pass_resume_linearity,
            },
            DomainPassSpec {
                name: "stack-switch-verify",
                class: DomainClass::Report,
                run: pass_stack_switch_verify,
            },
            DomainPassSpec {
                name: "wasmfx-runtime-select",
                class: DomainClass::Report,
                run: pass_wasmfx_runtime_select,
            },
            DomainPassSpec {
                name: "handler-repr-select",
                class: DomainClass::Report,
                run: pass_handler_repr_select,
            },
            DomainPassSpec {
                name: "multishot-grade-check",
                class: DomainClass::Check,
                run: pass_multishot_grade_check,
            },
            DomainPassSpec {
                name: "asmfx-explore",
                class: DomainClass::Report,
                run: pass_asmfx_explore,
            },
        ],
        emitters: &[DomainEmitterSpec {
            name: "wasmfx",
            emit: emit_wasmfx,
        }],
    };

    #[derive(Debug, Clone)]
    struct ClauseBody {
        info: ClauseInfo,
        param_names: Vec<String>,
        body: Option<Term>,
    }

    #[derive(Debug, Clone)]
    struct Handler {
        name: String,
        multishot: bool,
        params: Vec<(String, &'static str)>,
        clauses: Vec<ClauseInfo>,
        bodies: Vec<ClauseBody>,
    }

    struct Program<'a> {
        module: &'a str,
        data: &'a ModuleData,
        handlers: Vec<Handler>,
    }

    fn wasm_valtype(ty: Option<&Term>) -> Option<&'static str> {
        let mut cur = ty?;
        while matches!(cur.kind, TermKind::Computation | TermKind::Refine) {
            cur = cur.args.first()?;
        }
        match cur.kind {
            TermKind::Con => match base_name(&cur.name) {
                "Unit" => None,
                "Bool" | "U8" | "I8" | "U16" | "I16" | "U32" | "I32" | "Char" => Some("i32"),
                "Float32" | "F32" => Some("f32"),
                "Float" | "Float64" | "F64" => Some("f64"),
                _ => Some("i64"),
            },
            _ => Some("i64"),
        }
    }

    fn op_wasm_signature(data: &ModuleData, op_label: &str) -> (Vec<&'static str>, Option<&'static str>) {
        let (eff_part, op_part) = operation_parts(op_label);
        let mut found_ty: Option<&Term> = None;
        for d in &data.decls {
            if d.kind != "effect" {
                continue;
            }
            if !eff_part.is_empty() && base_name(&d.name) != base_name(eff_part) && d.name != eff_part {
                continue;
            }
            for op in &d.ops {
                if op.name == op_part || op.name == op_label {
                    found_ty = op.ty.as_deref();
                    break;
                }
            }
            if found_ty.is_some() {
                break;
            }
        }
        let Some(mut cur) = found_ty else {
            return (vec!["i64"], Some("i64"));
        };
        let mut params = Vec::new();
        loop {
            match cur.kind {
                TermKind::Computation => {
                    if let Some(inner) = cur.args.first() {
                        cur = inner;
                    } else {
                        break;
                    }
                }
                TermKind::Pi => {
                    for b in &cur.binds {
                        if b.mult != Mult::Erased
                            && let Some(vt) = wasm_valtype(b.ty.as_deref())
                        {
                            params.push(vt);
                        }
                    }
                    if let Some(cod) = cur.args.first() {
                        cur = cod;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        let result = wasm_valtype(Some(cur));
        (params, result)
    }

    struct WasmLowerCtx<'a> {
        data: &'a ModuleData,
        bound: BTreeMap<String, (String, &'static str)>,
        locals: Vec<(String, &'static str)>,
        called_fns: BTreeSet<String>,
        extra_tags: BTreeSet<String>,
        next_tmp: usize,
    }

    impl<'a> WasmLowerCtx<'a> {
        fn fresh_local(&mut self, prefix: &str, ty: &'static str) -> String {
            let id = self.next_tmp;
            self.next_tmp += 1;
            let name = format!("{prefix}_{id}");
            self.locals.push((name.clone(), ty));
            name
        }

        fn coerce_to_i64(&self, expr: String, ty: &'static str) -> String {
            match ty {
                "i64" => expr,
                "i32" => format!("(i64.extend_i32_s {expr})"),
                "f64" => format!("(i64.trunc_f64_s {expr})"),
                "f32" => format!("(i64.trunc_f32_s {expr})"),
                _ => expr,
            }
        }

        fn coerce_to_i32(&self, expr: String, ty: &'static str) -> String {
            match ty {
                "i32" => expr,
                "i64" => format!("(i32.wrap_i64 {expr})"),
                "f64" => format!("(i32.trunc_f64_s {expr})"),
                "f32" => format!("(i32.trunc_f32_s {expr})"),
                _ => expr,
            }
        }

        fn lower_term(&mut self, t: &Term) -> (String, &'static str) {
            match t.kind {
                TermKind::Unit => ("(i64.const 0)".to_string(), "i64"),
                TermKind::Lit => {
                    let s = t.text.trim();
                    if s == "true" {
                        ("(i32.const 1)".to_string(), "i32")
                    } else if s == "false" {
                        ("(i32.const 0)".to_string(), "i32")
                    } else if let Ok(v) = s.parse::<i64>() {
                        (format!("(i64.const {v})"), "i64")
                    } else if let Ok(v) = s.parse::<f64>() {
                        (format!("(f64.const {v})"), "f64")
                    } else {
                        (format!("(i64.const {})", s.len()), "i64")
                    }
                }
                TermKind::Var => {
                    if let Some((wname, ty)) = self.bound.get(&t.name) {
                        (format!("(local.get ${wname})"), *ty)
                    } else if self
                        .data
                        .decls
                        .iter()
                        .any(|d| d.kind == "fn" && d.name == t.name && d.params.is_empty())
                    {
                        let wn = wasm_name(&t.name);
                        self.called_fns.insert(t.name.clone());
                        (format!("(call $fn_{wn})"), "i64")
                    } else {
                        ("(i64.const 0)".to_string(), "i64")
                    }
                }
                TermKind::Prim => {
                    if t.args.len() == 1 {
                        let (a, aty) = self.lower_term(&t.args[0]);
                        match t.name.as_str() {
                            "-" | "neg" => {
                                let a64 = self.coerce_to_i64(a, aty);
                                (format!("(i64.sub (i64.const 0) {a64})"), "i64")
                            }
                            "!" | "not" => {
                                let a32 = self.coerce_to_i32(a, aty);
                                (format!("(i32.eqz {a32})"), "i32")
                            }
                            _ => (self.coerce_to_i64(a, aty), "i64"),
                        }
                    } else if t.args.len() == 2 {
                        let (a, aty) = self.lower_term(&t.args[0]);
                        let (b, bty) = self.lower_term(&t.args[1]);
                        match t.name.as_str() {
                            "+" | "+%" => (
                                format!(
                                    "(i64.add {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "-" | "-%" => (
                                format!(
                                    "(i64.sub {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "*" | "*%" => (
                                format!(
                                    "(i64.mul {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "/" | "div_unchecked" => (
                                format!(
                                    "(i64.div_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "%" | "mod_unchecked" => (
                                format!(
                                    "(i64.rem_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "&" => (
                                format!(
                                    "(i64.and {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "|" => (
                                format!(
                                    "(i64.or {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "^" => (
                                format!(
                                    "(i64.xor {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "<<" => (
                                format!(
                                    "(i64.shl {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            ">>" => (
                                format!(
                                    "(i64.shr_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                            "=" | "==" => (
                                format!(
                                    "(i64.eq {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            "!=" | "≠" => (
                                format!(
                                    "(i64.ne {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            "<" => (
                                format!(
                                    "(i64.lt_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            "<=" | "≤" => (
                                format!(
                                    "(i64.le_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            ">" => (
                                format!(
                                    "(i64.gt_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            ">=" | "≥" => (
                                format!(
                                    "(i64.ge_s {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i32",
                            ),
                            "&&" | "∧" => (
                                format!(
                                    "(i32.and {} {})",
                                    self.coerce_to_i32(a, aty),
                                    self.coerce_to_i32(b, bty)
                                ),
                                "i32",
                            ),
                            "||" | "∨" => (
                                format!(
                                    "(i32.or {} {})",
                                    self.coerce_to_i32(a, aty),
                                    self.coerce_to_i32(b, bty)
                                ),
                                "i32",
                            ),
                            _ => (
                                format!(
                                    "(i64.add {} {})",
                                    self.coerce_to_i64(a, aty),
                                    self.coerce_to_i64(b, bty)
                                ),
                                "i64",
                            ),
                        }
                    } else {
                        ("(i64.const 0)".to_string(), "i64")
                    }
                }
                TermKind::If if t.args.len() == 3 => {
                    let (c, cty) = self.lower_term(&t.args[0]);
                    let c32 = self.coerce_to_i32(c, cty);
                    let (a, aty) = self.lower_term(&t.args[1]);
                    let (b, bty) = self.lower_term(&t.args[2]);
                    let a64 = self.coerce_to_i64(a, aty);
                    let b64 = self.coerce_to_i64(b, bty);
                    (
                        format!("(if (result i64) {c32} (then {a64}) (else {b64}))"),
                        "i64",
                    )
                }
                TermKind::Let if t.args.len() == 2 => {
                    let (val, vty) = self.lower_term(&t.args[0]);
                    let val64 = self.coerce_to_i64(val, vty);
                    if let Some(bind) = t.binds.first() {
                        let lname = self.fresh_local(&wasm_name(&bind.name), "i64");
                        let prev = self
                            .bound
                            .insert(bind.name.clone(), (lname.clone(), "i64"));
                        let (body, bty) = self.lower_term(&t.args[1]);
                        if let Some(old) = prev {
                            self.bound.insert(bind.name.clone(), old);
                        } else {
                            self.bound.remove(&bind.name);
                        }
                        let body64 = self.coerce_to_i64(body, bty);
                        (
                            format!("(block (result i64) (local.set ${lname} {val64}) {body64})"),
                            "i64",
                        )
                    } else {
                        let (body, bty) = self.lower_term(&t.args[1]);
                        let body64 = self.coerce_to_i64(body, bty);
                        (
                            format!("(block (result i64) (drop {val64}) {body64})"),
                            "i64",
                        )
                    }
                }
                TermKind::Resume => {
                    let val_expr = if let Some(v) = t.args.first() {
                        let (e, ty) = self.lower_term(v);
                        self.coerce_to_i64(e, ty)
                    } else {
                        "(i64.const 0)".to_string()
                    };
                    (format!("(resume $ct {val_expr} (local.get $k))"), "i64")
                }
                TermKind::Perform => {
                    let tag = wasm_name(&t.name);
                    self.extra_tags.insert(t.name.clone());
                    let mut args_s = String::new();
                    for a in &t.args {
                        let (e, ty) = self.lower_term(a);
                        args_s.push(' ');
                        args_s.push_str(&self.coerce_to_i64(e, ty));
                    }
                    (format!("(suspend ${tag}{args_s})"), "i64")
                }
                TermKind::App if !t.args.is_empty() => {
                    let head = &t.args[0];
                    let runtime_args: Vec<String> = t.args[1..]
                        .iter()
                        .filter(|a| !a.is_type())
                        .map(|a| {
                            let (e, ty) = self.lower_term(a);
                            self.coerce_to_i64(e, ty)
                        })
                        .collect();
                    if head.kind == TermKind::Var
                        && self
                            .data
                            .decls
                            .iter()
                            .any(|d| d.kind == "fn" && d.name == head.name)
                    {
                        self.called_fns.insert(head.name.clone());
                        let wn = wasm_name(&head.name);
                        if runtime_args.is_empty() {
                            (format!("(call $fn_{wn})"), "i64")
                        } else {
                            (format!("(call $fn_{wn} {})", runtime_args.join(" ")), "i64")
                        }
                    } else if let Some(first) = runtime_args.into_iter().next() {
                        (first, "i64")
                    } else {
                        ("(i64.const 0)".to_string(), "i64")
                    }
                }
                TermKind::Prod if t.args.len() == 2 => {
                    let (a, aty) = self.lower_term(&t.args[0]);
                    let (b, bty) = self.lower_term(&t.args[1]);
                    let a64 = self.coerce_to_i64(a, aty);
                    let b64 = self.coerce_to_i64(b, bty);
                    let l0 = self.fresh_local("tup0", "i64");
                    let l1 = self.fresh_local("tup1", "i64");
                    (
                        format!(
                            "(block (result i64) (local.set ${l0} {a64}) (local.set ${l1} {b64}) (i64.or (i64.shl (local.get ${l0}) (i64.const 32)) (i64.and (local.get ${l1}) (i64.const 4294967295))))"
                        ),
                        "i64",
                    )
                }
                TermKind::Proj if !t.args.is_empty() => {
                    let (base, bty) = self.lower_term(&t.args[0]);
                    let base64 = self.coerce_to_i64(base, bty);
                    if t.name == "0" || t.name == "fst" {
                        (format!("(i64.shr_u {base64} (i64.const 32))"), "i64")
                    } else {
                        (format!("(i64.and {base64} (i64.const 4294967295))"), "i64")
                    }
                }
                TermKind::Match if !t.args.is_empty() && !t.cases.is_empty() => {
                    let (scrut, sty) = self.lower_term(&t.args[0]);
                    let scrut64 = self.coerce_to_i64(scrut, sty);
                    let sloc = self.fresh_local("scrut", "i64");
                    let mut expr = "(i64.const 0)".to_string();
                    for (idx, c) in t.cases.iter().enumerate().rev() {
                        let mut saved = Vec::new();
                        if let Some(p) = c.pattern.as_ref()
                            && p.kind == PatternKind::Var
                            && !p.name.is_empty()
                            && p.name != "_"
                        {
                            let prev = self
                                .bound
                                .insert(p.name.clone(), (sloc.clone(), "i64"));
                            saved.push((p.name.clone(), prev));
                        }
                        let arm_expr = c.body.as_deref().map_or_else(
                            || "(i64.const 0)".to_string(),
                            |b| {
                                let (e, ty) = self.lower_term(b);
                                self.coerce_to_i64(e, ty)
                            },
                        );
                        for (k, prev) in saved {
                            if let Some(old) = prev {
                                self.bound.insert(k, old);
                            } else {
                                self.bound.remove(&k);
                            }
                        }
                        if idx + 1 == t.cases.len() {
                            expr = arm_expr;
                        } else {
                            let tag_val = c
                                .pattern
                                .as_ref()
                                .and_then(|p| p.lit.parse::<i64>().ok())
                                .unwrap_or(idx as i64);
                            expr = format!(
                                "(if (result i64) (i64.eq (local.get ${sloc}) (i64.const {tag_val})) (then {arm_expr}) (else {expr}))"
                            );
                        }
                    }
                    (
                        format!("(block (result i64) (local.set ${sloc} {scrut64}) {expr})"),
                        "i64",
                    )
                }
                _ => ("(i64.const 0)".to_string(), "i64"),
            }
        }
    }

    impl<'a> Program<'a> {
        fn extract(view: &'a DomainView) -> Option<Self> {
            let mut handlers = Vec::new();
            for d in &view.data.decls {
                if d.kind != "handler" {
                    continue;
                }
                let hparams: Vec<(String, &'static str)> = d
                    .params
                    .iter()
                    .filter(|b| b.mult != Mult::Erased)
                    .map(|b| (b.name.clone(), wasm_valtype(b.ty.as_deref()).unwrap_or("i64")))
                    .collect();
                let mut clauses = Vec::new();
                let mut bodies = Vec::new();
                for c in &d.clauses {
                    let (resumes, tail, performs) = match c.body.as_deref() {
                        Some(b) => (fx_max_resumes(b), fx_tail_resumptive(b), term_performs(b)),
                        None => (0, false, false),
                    };
                    let info = ClauseInfo {
                        op: c.name.clone(),
                        resumes,
                        tail,
                        performs,
                        span: c.span,
                    };
                    let mut pnames = Vec::new();
                    for pat in &c.patterns {
                        pattern_vars(pat.as_ref(), &mut pnames);
                    }
                    bodies.push(ClauseBody {
                        info: info.clone(),
                        param_names: pnames,
                        body: c.body.as_deref().cloned(),
                    });
                    clauses.push(info);
                }
                handlers.push(Handler {
                    name: d.name.clone(),
                    multishot: d.is_multishot(),
                    params: hparams,
                    clauses,
                    bodies,
                });
            }
            if handlers.is_empty() {
                return None;
            }
            Some(Self {
                module: &view.module,
                data: &view.data,
                handlers,
            })
        }

        fn lower(&self) -> Result<super::common::EffectAnalysis, DomainError> {
            let root = effect_root(self.data).ok_or_else(|| {
                DomainError::Message(format!(
                    "fx: {} has no entry to resolve its handlers from",
                    self.module
                ))
            })?;
            match analyze_effects(self.data, root) {
                Ok(a) => Ok(a),
                Err(EffectIssue::Unhandled {
                    func,
                    op,
                    effect,
                    span,
                }) => {
                    let at = if span != Span::ZERO {
                        span
                    } else {
                        self.perform_span(&func, &op)
                    };
                    Err(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        at,
                        format!(
                            "{func} performs {op} of effect {effect} with no handler: its continuation has no type"
                        ),
                    )))
                }
                Err(EffectIssue::MultishotLinearCapture {
                    decl,
                    op_label,
                    var,
                    span,
                }) => Err(DomainError::Diagnostic(diagnostic(
                    DIAG_CODE,
                    span,
                    format!(
                        "{decl}: the continuation of multishot {op_label} captures the linear value {var}, which every resumption would use"
                    ),
                ))),
            }
        }

        fn perform_span(&self, func: &str, op: &str) -> Span {
            let base_fn = func.split('%').next().unwrap_or(func);
            for d in &self.data.decls {
                if d.name != base_fn {
                    continue;
                }
                let mut span = d.span;
                let mut found = false;
                if let Some(body) = d.body.as_deref() {
                    walk_value_terms(body, &mut |t| {
                        if !found
                            && t.kind == TermKind::Perform
                            && (t.name == op
                                || t.name.ends_with(&format!(".{op}"))
                                || operation_parts(&t.name).1 == op)
                        {
                            span = t.span;
                            found = true;
                        }
                    });
                }
                return span;
            }
            Span::ZERO
        }

        fn check_linearity(&self) -> Result<usize, DomainError> {
            let mut total = 0usize;
            for h in &self.handlers {
                for c in &h.clauses {
                    if !h.multishot && c.resumes > 1 {
                        return Err(DomainError::Diagnostic(diagnostic(
                            DIAG_CODE,
                            c.span,
                            format!(
                                "handler {}: clause {} resumes its one-shot continuation {} times on one path",
                                h.name, c.op, c.resumes
                            ),
                        )));
                    }
                    total += c.resumes;
                }
            }
            Ok(total)
        }

        fn check_multishot(&self) -> Result<usize, DomainError> {
            let mut multi: BTreeSet<&str> = BTreeSet::new();
            for h in &self.handlers {
                if h.multishot {
                    for c in &h.clauses {
                        multi.insert(c.op.as_str());
                    }
                }
            }
            if multi.is_empty() {
                return Ok(0);
            }
            let mut checked = 0usize;
            for d in &self.data.decls {
                let Some(body) = d.body.as_deref() else {
                    continue;
                };
                let linear: Vec<String> = d
                    .params
                    .iter()
                    .filter(|p| p.mult == Mult::Linear)
                    .map(|p| p.name.clone())
                    .collect();
                check_captures(&d.name, body, &linear, &multi, &[], &mut checked)?;
            }
            Ok(checked)
        }

        fn yielding(&self) -> Vec<String> {
            let mut ops = BTreeSet::new();
            for h in &self.handlers {
                for c in &h.clauses {
                    if c.repr() != "in-place" {
                        ops.insert(c.op.clone());
                    }
                }
            }
            ops.into_iter().collect()
        }

        fn select_runtime(&self) -> Vec<String> {
            if self.yielding().is_empty() {
                Vec::new()
            } else {
                vec![
                    "cont.new".to_string(),
                    "resume".to_string(),
                    "suspend".to_string(),
                ]
            }
        }

        fn select_repr(&self) -> Vec<(&str, &str, &'static str, &'static str)> {
            let mut out = Vec::new();
            for h in &self.handlers {
                for c in &h.clauses {
                    let repr = c.repr();
                    let reason = match repr {
                        "in-place" => "tail-resumptive: resume is a return",
                        "abort" => "never resumes: leaves the handled computation",
                        _ if h.multishot => "multishot: continuation value resumed per path",
                        _ => "general resumption: continuation value",
                    };
                    out.push((h.name.as_str(), c.op.as_str(), repr, reason));
                }
            }
            out
        }

        fn explore(&self) -> BTreeMap<&'static str, u64> {
            let mut out = BTreeMap::from([("cps", 0u64), ("evidence", 0u64), ("stack-switch", 0u64)]);
            for h in &self.handlers {
                for c in &h.clauses {
                    let w = c.resumes.max(1) as u64;
                    let ev_cost = if c.repr() == "in-place" { 5 } else { 25 };
                    *out.get_mut("evidence").unwrap() += ev_cost * w;
                    *out.get_mut("stack-switch").unwrap() += 30 * w;
                    *out.get_mut("cps").unwrap() += 60 * w;
                }
            }
            out
        }

        fn render_wasm(&self) -> Result<String, DomainError> {
            let mut tag_ops: BTreeSet<String> = self.yielding().into_iter().collect();
            let mut called_fns: BTreeSet<String> = BTreeSet::new();
            let mut clause_defs = String::new();
            let mut handler_defs = String::new();

            for h in &self.handlers {
                let mut ops: Vec<(String, String, Vec<&'static str>)> = Vec::new();
                for cb in &h.bodies {
                    let wn = wasm_name(&cb.info.op);
                    let (op_params, op_res) = op_wasm_signature(self.data, &cb.info.op);
                    let mut ctx = WasmLowerCtx {
                        data: self.data,
                        bound: BTreeMap::new(),
                        locals: Vec::new(),
                        called_fns: BTreeSet::new(),
                        extra_tags: BTreeSet::new(),
                        next_tmp: 0,
                    };

                    let mut sig = String::new();
                    for (pname, pty) in &h.params {
                        let wpn = wasm_name(pname);
                        sig.push_str(&format!(" (param ${wpn} {pty})"));
                        ctx.bound.insert(pname.clone(), (wpn, *pty));
                    }
                    let mut op_param_wvars = Vec::new();
                    if op_params.is_empty() {
                        if let Some(pname) = cb.param_names.first() {
                            let wpn = wasm_name(pname);
                            sig.push_str(&format!(" (param ${wpn} i64)"));
                            ctx.bound.insert(pname.clone(), (wpn.clone(), "i64"));
                            op_param_wvars.push((wpn, "i64"));
                        }
                    } else {
                        for (idx, &pty) in op_params.iter().enumerate() {
                            let raw_name = cb
                                .param_names
                                .get(idx)
                                .cloned()
                                .unwrap_or_else(|| format!("arg{idx}"));
                            let wpn = wasm_name(&raw_name);
                            sig.push_str(&format!(" (param ${wpn} {pty})"));
                            ctx.bound.insert(raw_name, (wpn.clone(), pty));
                            op_param_wvars.push((wpn, pty));
                        }
                    }
                    sig.push_str(" (param $k (ref null $ct))");
                    let ret_ty = op_res.unwrap_or("i64");
                    sig.push_str(&format!(" (result {ret_ty})"));

                    let body_wat = if let Some(body) = cb.body.as_ref() {
                        let (expr, ety) = ctx.lower_term(body);
                        match ret_ty {
                            "i64" => ctx.coerce_to_i64(expr, ety),
                            "i32" => ctx.coerce_to_i32(expr, ety),
                            _ => expr,
                        }
                    } else if let Some((first_p, first_ty)) = op_param_wvars.first() {
                        let get = format!("(local.get ${first_p})");
                        if *first_ty == ret_ty {
                            get
                        } else if ret_ty == "i64" {
                            ctx.coerce_to_i64(get, first_ty)
                        } else {
                            ctx.coerce_to_i32(get, first_ty)
                        }
                    } else {
                        format!("({ret_ty}.const 0)")
                    };

                    called_fns.extend(ctx.called_fns);
                    tag_ops.extend(ctx.extra_tags);

                    clause_defs.push_str(&format!("  (func $clause_{}_{wn}{sig}\n", h.name));
                    for (lname, lty) in &ctx.locals {
                        clause_defs.push_str(&format!("    (local ${lname} {lty})\n"));
                    }
                    clause_defs.push_str(&format!("    {body_wat}\n  )\n"));

                    if cb.info.repr() != "in-place" {
                        ops.push((cb.info.op.clone(), wn, op_params));
                    }
                }
                if ops.is_empty() {
                    continue;
                }
                let mut hsig = String::new();
                for (pname, pty) in &h.params {
                    hsig.push_str(&format!(" (param ${} {pty})", wasm_name(pname)));
                }
                handler_defs.push_str(&format!(
                    "  (func $handle_{}{hsig} (param $body (ref $ct)) (param $x i64) (result i64)\n",
                    h.name
                ));
                handler_defs.push_str("    (local $k (ref null $ct))\n");
                let mut extra_arg_locals: BTreeSet<(String, &'static str)> = BTreeSet::new();
                for (_, wn, op_params) in &ops {
                    for (i, &pty) in op_params.iter().enumerate() {
                        extra_arg_locals.insert((format!("arg_{wn}_{i}"), pty));
                    }
                }
                for (lname, lty) in &extra_arg_locals {
                    handler_defs.push_str(&format!("    (local ${lname} {lty})\n"));
                }
                handler_defs.push_str("    (local.set $k (local.get $body))\n    (loop $l (result i64)\n");
                for (_, wn, op_params) in &ops {
                    let mut res_tys = String::new();
                    for pty in op_params {
                        res_tys.push(' ');
                        res_tys.push_str(pty);
                    }
                    handler_defs.push_str(&format!(
                        "      (block $on_{wn} (result{res_tys} (ref $ct))\n"
                    ));
                }
                handler_defs.push_str("        (return (resume $ct");
                for (_, wn, _) in &ops {
                    handler_defs.push_str(&format!(" (on ${wn} $on_{wn})"));
                }
                handler_defs.push_str(" (local.get $x) (local.get $k)))\n");
                for (raw_op, wn, op_params) in ops.iter().rev() {
                    let (_, op_res) = op_wasm_signature(self.data, raw_op);
                    handler_defs.push_str("      )\n      (local.set $k)");
                    for i in (0..op_params.len()).rev() {
                        handler_defs.push_str(&format!(" (local.set $arg_{wn}_{i})"));
                    }
                    handler_defs.push('\n');
                    let mut call_args = String::new();
                    for (pname, _) in &h.params {
                        call_args.push_str(&format!(" (local.get ${})", wasm_name(pname)));
                    }
                    for i in 0..op_params.len() {
                        call_args.push_str(&format!(" (local.get $arg_{wn}_{i})"));
                    }
                    call_args.push_str(" (local.get $k)");
                    let call_expr = format!("(call $clause_{}_{wn}{call_args})", h.name);
                    let coerced = match op_res {
                        Some("i32") => format!("(i64.extend_i32_s {call_expr})"),
                        Some("f64") => format!("(i64.trunc_f64_s {call_expr})"),
                        Some("f32") => format!("(i64.trunc_f32_s {call_expr})"),
                        _ => call_expr,
                    };
                    handler_defs.push_str(&format!("      (local.set $x {coerced}) (br $l)\n"));
                }
                handler_defs.push_str("    )\n  )\n");
            }

            let mut helper_defs = String::new();
            let mut emitted_fns: BTreeSet<String> = BTreeSet::new();
            let mut work: Vec<String> = called_fns.into_iter().collect();
            while let Some(fname) = work.pop() {
                if !emitted_fns.insert(fname.clone()) {
                    continue;
                }
                if let Some(d) = self.data.decls.iter().find(|d| d.kind == "fn" && d.name == fname) {
                    let wn = wasm_name(&d.name);
                    let mut ctx = WasmLowerCtx {
                        data: self.data,
                        bound: BTreeMap::new(),
                        locals: Vec::new(),
                        called_fns: BTreeSet::new(),
                        extra_tags: BTreeSet::new(),
                        next_tmp: 0,
                    };
                    let mut psig = String::new();
                    for p in &d.params {
                        if p.mult == Mult::Erased {
                            continue;
                        }
                        let wp = wasm_name(&p.name);
                        psig.push_str(&format!(" (param ${wp} i64)"));
                        ctx.bound.insert(p.name.clone(), (wp, "i64"));
                    }
                    let body_wat = d.body.as_deref().map_or_else(
                        || "(i64.const 0)".to_string(),
                        |body| {
                            let (e, ty) = ctx.lower_term(body);
                            ctx.coerce_to_i64(e, ty)
                        },
                    );
                    tag_ops.extend(ctx.extra_tags);
                    for next_fn in ctx.called_fns {
                        if !emitted_fns.contains(&next_fn) {
                            work.push(next_fn);
                        }
                    }
                    helper_defs.push_str(&format!("  (func $fn_{wn}{psig} (result i64)\n"));
                    for (lname, lty) in &ctx.locals {
                        helper_defs.push_str(&format!("    (local ${lname} {lty})\n"));
                    }
                    helper_defs.push_str(&format!("    {body_wat}\n  )\n"));
                }
            }

            let mut b = String::new();
            b.push_str("(module\n  (type $ft (func (param i64) (result i64)))\n  (type $ct (cont $ft))\n");
            for op in &tag_ops {
                let (op_params, op_res) = op_wasm_signature(self.data, op);
                let mut sig = String::new();
                if !op_params.is_empty() {
                    sig.push_str(&format!(" (param {})", op_params.join(" ")));
                }
                if let Some(rt) = op_res {
                    sig.push_str(&format!(" (result {rt})"));
                }
                b.push_str(&format!("  (tag ${}{sig})\n", wasm_name(op)));
            }
            b.push_str(&helper_defs);
            b.push_str(&clause_defs);
            b.push_str(&handler_defs);
            b.push_str(")\n");
            validate_wasmfx(&b)?;
            Ok(b)
        }
    }

    fn check_captures(
        decl: &str,
        t: &Term,
        linear: &[String],
        multi: &BTreeSet<&str>,
        rest: &[&Term],
        checked: &mut usize,
    ) -> Result<(), DomainError> {
        if t.is_type() {
            return Ok(());
        }
        match t.kind {
            TermKind::Perform => {
                for (i, a) in t.args.iter().enumerate() {
                    let mut sub_rest: Vec<&Term> = t.args[i + 1..].iter().collect();
                    sub_rest.extend_from_slice(rest);
                    check_captures(decl, a, linear, multi, &sub_rest, checked)?;
                }
                if multi.contains(t.name.as_str()) {
                    *checked += 1;
                    for x in linear {
                        if rest.iter().any(|r| term_mentions(r, x)) {
                            return Err(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                t.span,
                                format!(
                                    "{decl}: the continuation of multishot {} captures the linear value {x}, which every resumption would use",
                                    t.name
                                ),
                            )));
                        }
                    }
                }
                Ok(())
            }
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                let mut rhs_rest = Vec::with_capacity(1 + rest.len());
                rhs_rest.push(&t.args[1]);
                rhs_rest.extend_from_slice(rest);
                check_captures(decl, &t.args[0], linear, multi, &rhs_rest, checked)?;
                let mut inner: Vec<String> = linear
                    .iter()
                    .filter(|x| x.as_str() != t.binds[0].name)
                    .cloned()
                    .collect();
                if t.binds[0].mult == Mult::Linear {
                    inner.push(t.binds[0].name.clone());
                }
                check_captures(decl, &t.args[1], &inner, multi, rest, checked)
            }
            TermKind::If | TermKind::Match => {
                if let Some(first) = t.args.first() {
                    check_captures(decl, first, linear, multi, rest, checked)?;
                }
                for a in t.args.iter().skip(1) {
                    check_captures(decl, a, linear, multi, rest, checked)?;
                }
                for c in &t.cases {
                    if let Some(body) = c.body.as_deref() {
                        check_captures(decl, body, linear, multi, rest, checked)?;
                    }
                }
                Ok(())
            }
            _ => {
                for (i, a) in t.args.iter().enumerate() {
                    let mut sub_rest: Vec<&Term> = t.args[i + 1..].iter().collect();
                    sub_rest.extend_from_slice(rest);
                    check_captures(decl, a, linear, multi, &sub_rest, checked)?;
                }
                for c in &t.cases {
                    if let Some(body) = c.body.as_deref() {
                        check_captures(decl, body, linear, multi, rest, checked)?;
                    }
                }
                Ok(())
            }
        }
    }

    fn wasm_name(label: &str) -> String {
        label
            .chars()
            .filter_map(|c| match c {
                '.' | '<' | '>' | ',' | ':' => Some('_'),
                ' ' => None,
                other => Some(other),
            })
            .collect()
    }

    fn validate_wasmfx(w: &str) -> Result<(), DomainError> {
        let mut depth: isize = 0;
        for (i, ch) in w.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(DomainError::Message(format!(
                            "fx: wasmfx: unbalanced ')' at byte {i}"
                        )));
                    }
                }
                _ => {}
            }
        }
        if depth != 0 {
            return Err(DomainError::Message(format!(
                "fx: wasmfx: {depth} unclosed forms"
            )));
        }
        let spaced = w.replace('(', " ( ").replace(')', " ) ");
        let fields: Vec<&str> = spaced.split_whitespace().collect();
        let mut tags = BTreeSet::new();
        let mut funcs = BTreeSet::new();
        for pair in fields.windows(2) {
            match pair[0] {
                "tag" => {
                    tags.insert(pair[1]);
                }
                "func" => {
                    funcs.insert(pair[1]);
                }
                _ => {}
            }
        }
        for pair in fields.windows(2) {
            match pair[0] {
                "on" | "suspend" => {
                    if !tags.contains(pair[1]) {
                        return Err(DomainError::Message(format!(
                            "fx: wasmfx: {} names undeclared tag {}",
                            pair[0], pair[1]
                        )));
                    }
                }
                "call" if !funcs.contains(pair[1]) => {
                    return Err(DomainError::Message(format!(
                        "fx: wasmfx: call of undefined {}",
                        pair[1]
                    )));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn pass_cont_type_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let l = p.lower()?;
        let conts_cbor = CborValue::Map(
            l.continuations
                .iter()
                .map(|(k, &v)| (CborValue::Text(k.clone()), CborValue::Uint(v as u64)))
                .collect(),
        );
        let art = cbor_map([
            ("continuations", conts_cbor),
            ("handles", CborValue::Uint(l.handles as u64)),
            ("specialized", CborValue::Uint(l.specialized as u64)),
        ]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn pass_resume_linearity(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let n = p.check_linearity()?;
        let mut fields = BTreeMap::new();
        fields.insert("resumes".to_string(), json!(n as u64));
        let art = cbor_map([("resumes", CborValue::Uint(n as u64))]);
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn pass_multishot_grade_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let n = p.check_multishot()?;
        let art = cbor_map([("performs_checked", CborValue::Uint(n as u64))]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn pass_stack_switch_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let l = p.lower()?;
        let mut fields = BTreeMap::new();
        fields.insert("continuations".to_string(), json!(l.continuations.len() as u64));
        fields.insert("handles".to_string(), json!(l.handles as u64));
        fields.insert("specialized".to_string(), json!(l.specialized as u64));
        let art = cbor_map([
            ("continuations", CborValue::Uint(l.continuations.len() as u64)),
            ("handles", CborValue::Uint(l.handles as u64)),
            ("specialized", CborValue::Uint(l.specialized as u64)),
        ]);
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn pass_handler_repr_select(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let mut fields = BTreeMap::new();
        let mut art_entries = Vec::new();
        for (h, op, repr, reason) in p.select_repr() {
            let key = format!("{h}/{op}");
            fields.insert(key.clone(), json!({ "repr": repr, "reason": reason }));
            art_entries.push((
                CborValue::Text(key),
                cbor_map([
                    ("repr", CborValue::Text(repr.to_string())),
                    ("reason", CborValue::Text(reason.to_string())),
                ]),
            ));
        }
        Ok(Some(DomainOutcome::report(
            CborValue::Map(art_entries),
            fields,
        )))
    }

    fn pass_wasmfx_runtime_select(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let insns = p.select_runtime();
        let tags = p.yielding();
        let mut fields = BTreeMap::new();
        fields.insert("wasmfx_instructions".to_string(), json!(insns));
        fields.insert("tags".to_string(), json!(tags));
        let art = cbor_map([
            ("wasmfx_instructions", cbor_str_array(&insns)),
            ("tags", cbor_str_array(&tags)),
        ]);
        Ok(Some(DomainOutcome::report(art, fields)))
    }

    fn pass_asmfx_explore(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let costs = p.explore();
        let mut fields = BTreeMap::new();
        let mut entries = Vec::new();
        for (k, v) in costs {
            fields.insert(k.to_string(), json!(v));
            entries.push((CborValue::Text(k.to_string()), CborValue::Uint(v)));
        }
        Ok(Some(DomainOutcome::report(CborValue::Map(entries), fields)))
    }

    fn pass_wasmfx_lower(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Ok(None);
        };
        let wat = p.render_wasm()?;
        let tags = p.yielding();
        let art = cbor_map([
            ("wat", CborValue::Text(wat)),
            ("tags", cbor_str_array(&tags)),
        ]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn emit_wasmfx(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let Some(p) = Program::extract(view) else {
            return Err(DomainError::Message(
                "--emit wasmfx needs a handler declaration".to_string(),
            ));
        };
        Ok(p.render_wasm()?.into_bytes())
    }
}

// ===========================================================================
// Domain 2: lambda (Typed lowering, virtual targets, attestation, crypto, DP)
// ===========================================================================

mod lambda {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use hi_base::{DetHashMap, IrKind, Module, Mult, det_map};
    use hi_hash::{CborValue, Hash};
    use hi_kernel::ast::{
        Binding, DIV_UNCHECKED, Decl, MOD_UNCHECKED, ModuleData, PatternKind, Term, TermKind,
        array_call,
    };
    use hi_kernel::formula::canon_text;
    use hi_kernel::proofcheck::{ProofEnv, theorem_goal};
    use hi_kernel::{KEnv, ReplayOnlyHooks, verify_certificate};
    use hi_mir::{Options, Target};
    use serde::{Deserialize, Serialize};
    use serde_json::json;

    use crate::dfg::{Dfg, DfgKind};
    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map,
    };
    use crate::rewrite::union_row;
    use crate::splice;
    use crate::view::{DomainView, Value, ValueKind, ValueReader, diagnostic, int_list};

    use super::common::{
        EffectIssue, analyze_effects, attr_each, base64_decode, base64_encode, cbor_str_array,
        effect_root, is_foreign, pattern_vars, pick_entry,
    };

    pub const LAMBDA_CODE: &str = "domain-lambda";
    pub const ATTEST_CODE: &str = "domain-attest";
    const DIGEST_ALG: &str = "blake2b256";

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/language_core.rs::lambda",
        subject: "effectful, higher-order, @[diverse], @[wasm] or @[ebpf] code, @[provenance] or @[material] declaration, @[crypto] function, or std::replay or std::privacy value for this pass",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "provenance-emit",
                class: DomainClass::Artifact,
                run: pass_provenance_emit,
            },
            DomainPassSpec {
                name: "provenance-verify",
                class: DomainClass::Check,
                run: pass_provenance_verify,
            },
            DomainPassSpec {
                name: "wasm-lower",
                class: DomainClass::Artifact,
                run: pass_wasm_lower,
            },
            DomainPassSpec {
                name: "ebpf-lower",
                class: DomainClass::Artifact,
                run: pass_ebpf_lower,
            },
            DomainPassSpec {
                name: "record-replay-instrument",
                class: DomainClass::Transform,
                run: pass_record_replay_instrument,
            },
            DomainPassSpec {
                name: "anf-convert",
                class: DomainClass::Transform,
                run: pass_anf_convert,
            },
            DomainPassSpec {
                name: "cps-convert",
                class: DomainClass::Transform,
                run: pass_cps_convert,
            },
            DomainPassSpec {
                name: "closure-convert",
                class: DomainClass::Transform,
                run: pass_closure_convert,
            },
            DomainPassSpec {
                name: "defunctionalize",
                class: DomainClass::Transform,
                run: pass_defunctionalize,
            },
            DomainPassSpec {
                name: "variant-gen",
                class: DomainClass::Transform,
                run: pass_variant_gen,
            },
            DomainPassSpec {
                name: "crypto-verify",
                class: DomainClass::Check,
                run: pass_crypto_verify,
            },
            DomainPassSpec {
                name: "dp-sensitivity-check",
                class: DomainClass::Check,
                run: pass_dp_sensitivity_check,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "wasm",
                emit: emit_wasm,
            },
            DomainEmitterSpec {
                name: "ebpf",
                emit: emit_ebpf,
            },
            DomainEmitterSpec {
                name: "provenance",
                emit: emit_provenance,
            },
        ],
    };

    // -----------------------------------------------------------------------
    // 1. ANF conversion (`anf-convert`)
    // -----------------------------------------------------------------------

    struct AnfConverter<'a> {
        n: usize,
        param_mults: &'a BTreeMap<String, Vec<Mult>>,
    }

    struct AnfBinding {
        name: String,
        val: Term,
        mult: Mult,
    }

    impl AnfConverter<'_> {
        fn fresh(&mut self) -> String {
            self.n += 1;
            format!("anf%{}", self.n)
        }

        fn operand(&mut self, t: &Term, mult: Mult, binds: &mut Vec<AnfBinding>) -> Term {
            let c = self.term(t);
            if is_atomic(&c) || c.effect.is_empty() {
                return c;
            }
            let name = self.fresh();
            let ty = c.ty.clone();
            let span = c.span;
            binds.push(AnfBinding {
                name: name.clone(),
                val: c,
                mult,
            });
            Term {
                kind: TermKind::Var,
                name,
                ty,
                span,
                ..Term::default()
            }
        }

        fn app_arg_mult(&self, app: &Term, arg_idx: usize) -> Mult {
            if arg_idx == 0 {
                return Mult::Unrestricted;
            }
            if let Some(head) = app.args.first().filter(|a| a.kind == TermKind::Var) {
                if matches!(
                    head.name.as_str(),
                    "array_set"
                        | "array_set%unchecked"
                        | "array_set%inplace"
                        | "array_set%inplace%unchecked"
                ) {
                    let arr_slot = if app.args.len() >= 5 { 2 } else { 1 };
                    if arg_idx == arr_slot {
                        return Mult::Linear;
                    }
                    return Mult::Unrestricted;
                }
                if let Some(ms) = self.param_mults.get(&head.name) {
                    return ms.get(arg_idx - 1).copied().unwrap_or(Mult::Unrestricted);
                }
            }
            Mult::Unrestricted
        }

        fn term(&mut self, t: &Term) -> Term {
            if is_atomic(t) && t.kind != TermKind::Lam {
                return t.clone();
            }
            let mut c = t.clone();
            match t.kind {
                TermKind::Lam => {
                    c.args = t.args.iter().map(|a| self.term(a)).collect();
                    return c;
                }
                TermKind::Prim
                    if matches!(t.name.as_str(), "&&" | "||" | "∧" | "∨") =>
                {
                    c.args = t.args.iter().map(|a| self.term(a)).collect();
                    return c;
                }
                TermKind::Prim | TermKind::App | TermKind::Perform | TermKind::Prod => {
                    let mut binds = Vec::new();
                    c.args = t
                        .args
                        .iter()
                        .enumerate()
                        .map(|(i, arg)| {
                            if t.kind == TermKind::App && i == 0 {
                                self.term(arg)
                            } else {
                                let mult = if t.kind == TermKind::App {
                                    self.app_arg_mult(t, i)
                                } else {
                                    Mult::Unrestricted
                                };
                                self.operand(arg, mult, &mut binds)
                            }
                        })
                        .collect();
                    return wrap_anf(binds, c);
                }
                TermKind::If | TermKind::Match => {
                    let mut binds = Vec::new();
                    if !t.args.is_empty() {
                        c.args[0] = self.operand(&t.args[0], Mult::Unrestricted, &mut binds);
                        for i in 1..t.args.len() {
                            c.args[i] = self.term(&t.args[i]);
                        }
                    }
                    for k in &mut c.cases {
                        if let Some(body) = k.body.as_deref() {
                            k.body = Some(Box::new(self.term(body)));
                        }
                    }
                    return wrap_anf(binds, c);
                }
                _ => {}
            }
            c.args = t.args.iter().map(|a| self.term(a)).collect();
            for k in &mut c.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(self.term(body)));
                }
            }
            c
        }
    }

    fn is_atomic(t: &Term) -> bool {
        matches!(
            t.kind,
            TermKind::Var | TermKind::Lit | TermKind::Unit | TermKind::Lam | TermKind::Proof
        ) || t.is_type()
    }

    fn is_named(t: &Term) -> bool {
        is_atomic(t) || t.effect.is_empty()
    }

    fn wrap_anf(binds: Vec<AnfBinding>, mut body: Term) -> Term {
        for b in binds.into_iter().rev() {
            let eff = union_row(&b.val.effect, &body.effect);
            let ty = body.ty.clone();
            let span = b.val.span;
            let bind = Binding {
                name: b.name,
                mult: b.mult,
                ty: b.val.ty.clone(),
                span,
                ..Binding::default()
            };
            body = Term {
                kind: TermKind::Let,
                span,
                binds: vec![bind],
                args: vec![b.val, body],
                ty,
                effect: eff,
                ..Term::default()
            };
        }
        body
    }

    fn is_anf(t: &Term) -> bool {
        match t.kind {
            TermKind::Prim if matches!(t.name.as_str(), "&&" | "||" | "∧" | "∨") => {}
            TermKind::Prim | TermKind::App | TermKind::Perform | TermKind::Prod => {
                for (i, arg) in t.args.iter().enumerate() {
                    if t.kind == TermKind::App && i == 0 {
                        continue;
                    }
                    if !is_named(arg) {
                        return false;
                    }
                }
            }
            TermKind::If | TermKind::Match => {
                if let Some(first) = t.args.first()
                    && !is_named(first)
                {
                    return false;
                }
            }
            _ => {}
        }
        t.args.iter().all(is_anf)
            && t.cases
                .iter()
                .all(|k| k.body.as_deref().is_none_or(is_anf))
    }

    fn pass_anf_convert(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let effectful_names: BTreeSet<&str> = view
            .data
            .decls
            .iter()
            .filter(|d| {
                d.kind == "fn"
                    && d.body.is_some()
                    && !d.effect.is_empty()
                    && !is_foreign(&d.name)
            })
            .map(|d| d.name.as_str())
            .collect();
        if effectful_names.is_empty() {
            return Ok(None);
        }

        let param_mults: BTreeMap<String, Vec<Mult>> = view
            .data
            .decls
            .iter()
            .filter(|d| d.kind == "fn")
            .map(|d| (d.name.clone(), d.params.iter().map(|b| b.mult).collect()))
            .collect();

        let mut out = (*view.data).clone();
        let mut named: BTreeMap<String, u64> = BTreeMap::new();
        for d in &mut out.decls {
            if !effectful_names.contains(d.name.as_str()) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let mut conv = AnfConverter {
                n: 0,
                param_mults: &param_mults,
            };
            let converted = conv.term(body);
            if !is_anf(&converted) {
                return Err(DomainError::Message(format!(
                    "lambda: {} is not in A-normal form after conversion",
                    d.name
                )));
            }
            d.body = Some(Box::new(converted));
            named.insert(d.name.clone(), conv.n as u64);
        }

        let rc = hi_core::recertify(out).map_err(|e| {
            DomainError::Message(format!(
                "lambda: the A-normal form needs new obligations: {e}"
            ))
        })?;
        let data = hi_kernel::encode_module_data(&rc);
        hi_kernel::check(&Module::new(IrKind::Core, data)).map_err(|e| {
            DomainError::Message(format!("lambda: the kernel rejects the A-normal form: {e}"))
        })?;

        let mut fields = BTreeMap::new();
        let mut named_cbor = Vec::new();
        for (k, v) in named {
            fields.insert(k.clone(), json!(v));
            named_cbor.push((CborValue::Text(k), CborValue::Uint(v)));
        }
        let art = cbor_map([
            ("named", CborValue::Map(named_cbor)),
            ("kernel_readmitted", CborValue::Bool(true)),
        ]);
        Ok(Some(DomainOutcome::transform_with_fields(art, rc, fields)))
    }

    // -----------------------------------------------------------------------
    // 2. Effect lowering / selective CPS (`cps-convert`)
    // -----------------------------------------------------------------------

    fn pass_cps_convert(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let has_handlers = view
            .data
            .decls
            .iter()
            .any(|d| d.kind == "handler" && !is_foreign(&d.name));
        if !has_handlers {
            return Ok(None);
        }
        let root = effect_root(&view.data).ok_or_else(|| {
            DomainError::Message("lambda: the module has no entry to lower effects from".to_string())
        })?;

        let analysis = match analyze_effects(&view.data, root) {
            Ok(a) => a,
            Err(EffectIssue::Unhandled {
                func, op, effect, ..
            }) => {
                return Err(DomainError::Message(format!(
                    "entry {func} performs {op} of effect {effect}, which no handler handles; native code needs a handler or a built-in effect"
                )));
            }
            Err(EffectIssue::MultishotLinearCapture { var, .. }) => {
                let base = var.split('%').next().unwrap_or(&var);
                return Err(DomainError::Message(format!(
                    "core: the continuation of a multishot handler's operation captures the linear value {base}; it could be used twice"
                )));
            }
        };

        let mut fields = BTreeMap::new();
        fields.insert("entry".to_string(), json!(analysis.entry));
        fields.insert("handlers".to_string(), json!(analysis.handles as u64));
        fields.insert("specialized".to_string(), json!(analysis.specialized as u64));
        fields.insert(
            "continuations".to_string(),
            json!(analysis.continuations.len() as u64),
        );
        fields.insert("closures".to_string(), json!(analysis.closures as u64));
        fields.insert("native_operations".to_string(), json!(analysis.native_ops));

        let mut out = (*view.data).clone();
        let span = view.decl(&analysis.entry).map_or(hi_base::Span::ZERO, |d| d.span);
        let attr = format!(
            "cps_lowered(handlers={},continuations={},specialized={})",
            analysis.handles,
            analysis.continuations.len(),
            analysis.specialized
        );
        crate::splice::attach_attr_if_safe(&mut out, &analysis.entry, &attr);
        let wname = format!(
            "__hi_cps_plan_{}",
            crate::splice::sanitize_ident(&analysis.entry)
        );
        crate::splice::splice_int_witness(
            &mut out,
            wname,
            analysis.continuations.len() as i64,
            vec![attr],
            span,
        );

        let art = cbor_map([
            ("entry", CborValue::Text(analysis.entry)),
            ("handlers", CborValue::Uint(analysis.handles as u64)),
            ("specialized", CborValue::Uint(analysis.specialized as u64)),
            (
                "continuations",
                CborValue::Uint(analysis.continuations.len() as u64),
            ),
            ("closures", CborValue::Uint(analysis.closures as u64)),
            ("native_operations", cbor_str_array(&analysis.native_ops)),
        ]);
        Ok(Some(DomainOutcome::transform_with_fields(art, out, fields)))
    }

    // -----------------------------------------------------------------------
    // 3. Closure conversion & defunctionalization (`closure-convert`, `defunctionalize`)
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone)]
    struct ClosureRec {
        ctor: String,
        captures: Vec<String>,
        apply: String,
    }

    struct ClosuresReport {
        closures: Vec<ClosureRec>,
        lambdas: usize,
        linear_captures: Vec<String>,
    }

    fn certify_defunctionalize(md: &ModuleData) -> Result<Option<ClosuresReport>, DomainError> {
        let (out, n) = hi_core::defunctionalize(md.clone())
            .map_err(|e| DomainError::Message(format!("lambda: defunctionalize: {e}")))?;
        if n == 0 {
            return Ok(None);
        }

        let mut ctors = BTreeSet::new();
        let mut fns = BTreeSet::new();
        for d in &out.decls {
            for k in &d.ctors {
                ctors.insert(k.name.clone());
            }
            if d.kind == "fn" {
                fns.insert(d.name.clone());
            }
        }

        let mut closures: Vec<ClosureRec> = Vec::new();
        let mut seen_ctors = BTreeSet::new();
        for d in &out.decls {
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let loc = decl_locals(d);
            check_first_order(body, &fns, &loc).map_err(|e| {
                DomainError::Message(format!("lambda: {} after defunctionalization: {e}", d.name))
            })?;
            if !d.name.starts_with("apply%") || body.kind != TermKind::Match {
                continue;
            }
            for k in &body.cases {
                let Some(pat) = &k.pattern else {
                    return Err(DomainError::Message(format!(
                        "lambda: {} dispatches on missing pattern",
                        d.name
                    )));
                };
                if pat.kind != PatternKind::Ctor || !ctors.contains(&pat.name) {
                    return Err(DomainError::Message(format!(
                        "lambda: {} dispatches on {}, not a closure constructor",
                        d.name, pat.name
                    )));
                }
                let mut fields = Vec::new();
                for p in &pat.args {
                    if p.kind == PatternKind::Var {
                        fields.push(p.name.clone());
                    }
                }
                let mut used = BTreeSet::new();
                if let Some(arm_body) = k.body.as_deref() {
                    collect_free_vars(arm_body, &BTreeSet::new(), &mut used);
                }
                for f in &fields {
                    if !used.contains(f) {
                        return Err(DomainError::Message(format!(
                            "lambda: closure {} captures {f}, which its code never reads: the closure is not space-safe",
                            pat.name
                        )));
                    }
                }
                if seen_ctors.insert(pat.name.clone()) {
                    closures.push(ClosureRec {
                        ctor: pat.name.clone(),
                        captures: fields,
                        apply: d.name.clone(),
                    });
                }
            }
        }
        closures.sort_by(|a, b| a.ctor.cmp(&b.ctor));

        let mut lam_count = 0usize;
        let mut linear_captures = Vec::new();
        for d in &md.decls {
            if is_foreign(&d.name) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let mut scope: BTreeMap<String, Mult> = BTreeMap::new();
            for p in &d.params {
                scope.insert(p.name.clone(), p.mult);
            }
            visit_lambdas(body, &scope, &mut |captured| {
                lam_count += 1;
                for x in captured {
                    if scope.get(&x).copied() == Some(Mult::Linear)
                        && !linear_captures.contains(&x)
                    {
                        linear_captures.push(x);
                    }
                }
            });
        }

        if closures.is_empty() {
            return Ok(None);
        }
        Ok(Some(ClosuresReport {
            closures,
            lambdas: lam_count,
            linear_captures,
        }))
    }

    fn decl_locals(d: &Decl) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for p in &d.params {
            out.insert(p.name.clone());
        }
        fn walk(t: &Term, out: &mut BTreeSet<String>) {
            for b in &t.binds {
                out.insert(b.name.clone());
            }
            for a in &t.args {
                walk(a, out);
            }
            for k in &t.cases {
                let mut pv = Vec::new();
                pattern_vars(k.pattern.as_ref(), &mut pv);
                for n in pv {
                    out.insert(n);
                }
                if let Some(body) = k.body.as_deref() {
                    walk(body, out);
                }
            }
        }
        if let Some(body) = d.body.as_deref() {
            walk(body, &mut out);
        }
        out
    }

    fn check_first_order(
        t: &Term,
        fns: &BTreeSet<String>,
        locals: &BTreeSet<String>,
    ) -> Result<(), String> {
        if t.is_type() {
            return Ok(());
        }
        if t.kind == TermKind::Lam {
            return Err(format!("a λ remains at {:?}", t.span));
        }
        if t.kind == TermKind::App
            && let Some(h) = t.args.first()
        {
            if h.kind != TermKind::Var {
                return Err(format!(
                    "an application of a computed function remains at {:?}",
                    t.span
                ));
            }
            if locals.contains(&h.name) && !fns.contains(&h.name) {
                return Err(format!(
                    "an application of the local {} remains at {:?}",
                    h.name, t.span
                ));
            }
        }
        for a in &t.args {
            check_first_order(a, fns, locals)?;
        }
        for k in &t.cases {
            if let Some(body) = k.body.as_deref() {
                check_first_order(body, fns, locals)?;
            }
        }
        Ok(())
    }

    fn collect_free_vars(t: &Term, bound: &BTreeSet<String>, out: &mut BTreeSet<String>) {
        if t.is_type() {
            return;
        }
        if t.kind == TermKind::Var && !bound.contains(&t.name) {
            out.insert(t.name.clone());
        }
        let inner = if t.binds.is_empty() {
            bound.clone()
        } else {
            let mut m = bound.clone();
            for b in &t.binds {
                m.insert(b.name.clone());
            }
            m
        };
        for (i, a) in t.args.iter().enumerate() {
            if t.kind == TermKind::Let && i == 0 {
                collect_free_vars(a, bound, out);
            } else {
                collect_free_vars(a, &inner, out);
            }
        }
        for k in &t.cases {
            if let Some(body) = k.body.as_deref() {
                let mut pv = Vec::new();
                pattern_vars(k.pattern.as_ref(), &mut pv);
                let mut b = inner.clone();
                for n in pv {
                    b.insert(n);
                }
                collect_free_vars(body, &b, out);
            }
        }
    }

    fn visit_lambdas(
        t: &Term,
        scope: &BTreeMap<String, Mult>,
        visit: &mut impl FnMut(Vec<String>),
    ) {
        if t.is_type() {
            return;
        }
        if t.kind == TermKind::Lam {
            let mut free = BTreeSet::new();
            collect_free_vars(t, &BTreeSet::new(), &mut free);
            let captured: Vec<String> = free
                .into_iter()
                .filter(|x| scope.contains_key(x))
                .collect();
            visit(captured);
        }
        let inner = if t.binds.is_empty() {
            scope.clone()
        } else {
            let mut m = scope.clone();
            for b in &t.binds {
                m.insert(b.name.clone(), b.mult);
            }
            m
        };
        for a in &t.args {
            visit_lambdas(a, &inner, visit);
        }
        for k in &t.cases {
            if let Some(body) = k.body.as_deref() {
                let mut pv = Vec::new();
                pattern_vars(k.pattern.as_ref(), &mut pv);
                let mut ks = inner.clone();
                for x in pv {
                    ks.insert(x, Mult::Unrestricted);
                }
                visit_lambdas(body, &ks, visit);
            }
        }
    }

    fn validate_lowering(view: &DomainView) -> Result<Option<(String, usize)>, DomainError> {
        let Some(entry) = pick_entry(&view.data) else {
            return Ok(None);
        };
        if entry.params.len() > 2
            || !entry.effect.is_empty()
            || !entry.has_modifier("total")
        {
            return Ok(None);
        }
        for p in &entry.params {
            let Some(ty) = p.ty.as_deref() else {
                return Ok(None);
            };
            if ty.kind != TermKind::Con || !matches!(ty.name.as_str(), "Int" | "Nat") {
                return Ok(None);
            }
        }

        let encoded = hi_kernel::encode_module_data(&view.data);
        let opts = Options {
            target: Target::X86_64,
            opt: 0,
            ..Options::default()
        };
        let (mir_mod, rep) = hi_mir::lower((*view.data).clone(), Hash::bytes(&encoded), &opts)
            .map_err(|e| DomainError::Message(format!("lambda: lowering {}: {e}", entry.name)))?;
        view.note_refused(rep.changes_refused);

        let mut inputs: Vec<Vec<i64>> = vec![Vec::new()];
        for _ in &entry.params {
            let mut next = Vec::with_capacity(inputs.len() * 3);
            for inp in &inputs {
                for x in [0i64, 1, 5] {
                    let mut row = inp.clone();
                    row.push(x);
                    next.push(row);
                }
            }
            inputs = next;
        }

        let mut ev = view.evaluator();
        let mut validated = 0usize;
        for inp in &inputs {
            let mut env: DetHashMap<String, Value> = det_map();
            let app = if inp.is_empty() {
                Term {
                    kind: TermKind::Var,
                    name: entry.name.clone(),
                    ty: entry.result.clone(),
                    ..Term::default()
                }
            } else {
                let mut args = vec![Term {
                    kind: TermKind::Var,
                    name: entry.name.clone(),
                    ty: entry.result.clone(),
                    ..Term::default()
                }];
                for (i, &x) in inp.iter().enumerate() {
                    let name = format!("arg%{i}");
                    env.insert(name.clone(), Value::int(x, entry.span));
                    args.push(Term {
                        kind: TermKind::Var,
                        name,
                        ..Term::default()
                    });
                }
                Term {
                    kind: TermKind::App,
                    args,
                    ty: entry.result.clone(),
                    ..Term::default()
                }
            };
            let Some(want) = ev.eval(&app, &env) else {
                return Ok(None);
            };
            if !matches!(want.kind, ValueKind::Int | ValueKind::Nat) {
                return Ok(None);
            }
            let mir_args: Vec<u64> = inp.iter().map(|&x| x as u64).collect();
            let run = hi_mir::interpret(&mir_mod, &mir_args, 1 << 22).map_err(|e| {
                DomainError::Message(format!(
                    "lambda: running the lowered {} on {inp:?}: {e}",
                    entry.name
                ))
            })?;
            if run.trapped || (run.exit as i64) != want.int {
                return Err(DomainError::Message(format!(
                    "lambda: the lowered {} computes {} on {inp:?}, its CORE {}",
                    entry.name, run.exit as i64, want.int
                )));
            }
            validated += 1;
        }
        Ok(Some((entry.name.clone(), validated)))
    }

    fn pass_closure_convert(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(c) = certify_defunctionalize(&view.data)? else {
            return Ok(None);
        };
        let mut envs_json = serde_json::Map::new();
        let mut envs_cbor = Vec::new();
        for cl in &c.closures {
            envs_json.insert(cl.ctor.clone(), json!(cl.captures));
            envs_cbor.push((
                CborValue::Text(cl.ctor.clone()),
                cbor_str_array(&cl.captures),
            ));
        }
        let mut fields = BTreeMap::new();
        fields.insert("closures".to_string(), serde_json::Value::Object(envs_json));
        fields.insert("lambdas".to_string(), json!(c.lambdas as u64));
        fields.insert("linear_captures".to_string(), json!(c.linear_captures));
        let mut out = (*view.data).clone();
        for (idx, cl) in c.closures.iter().enumerate() {
            let attr = format!(
                "closure_env(ctor={},captures={})",
                cl.ctor,
                cl.captures.len()
            );
            let wname = format!(
                "__hi_closure_env_{idx}_{}",
                crate::splice::sanitize_ident(&cl.ctor)
            );
            crate::splice::splice_int_witness(
                &mut out,
                wname,
                cl.captures.len() as i64,
                vec![attr],
                hi_base::Span::ZERO,
            );
        }
        let art = cbor_map([
            ("closures", CborValue::Map(envs_cbor)),
            ("lambdas", CborValue::Uint(c.lambdas as u64)),
            ("linear_captures", cbor_str_array(&c.linear_captures)),
        ]);
        Ok(Some(DomainOutcome::transform_with_fields(art, out, fields)))
    }

    fn pass_defunctionalize(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(c) = certify_defunctionalize(&view.data)? else {
            return Ok(None);
        };
        let mut arms: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for cl in &c.closures {
            arms.entry(cl.apply.clone())
                .or_default()
                .push(cl.ctor.clone());
        }
        let mut fields = BTreeMap::new();
        let mut out = (*view.data).clone();
        let mut arms_json = serde_json::Map::new();
        let mut arms_cbor = Vec::new();
        for (idx, (apply, ctors)) in arms.into_iter().enumerate() {
            let entries: Vec<(i64, i64)> = (0..ctors.len())
                .map(|i| (i as i64, i as i64))
                .collect();
            let attr = format!("defunc_apply(apply={apply},arms={})", ctors.len());
            let wname = format!(
                "__hi_defunc_dispatch_{idx}_{}",
                crate::splice::sanitize_ident(&apply)
            );
            crate::splice::splice_int_dispatch(
                &mut out,
                wname,
                "tag",
                &entries,
                -1,
                vec![attr],
                hi_base::Span::ZERO,
            );
            arms_json.insert(apply.clone(), json!(ctors));
            arms_cbor.push((CborValue::Text(apply), cbor_str_array(&ctors)));
        }
        fields.insert(
            "apply_arms".to_string(),
            serde_json::Value::Object(arms_json),
        );
        fields.insert("first_order".to_string(), json!(true));

        let mut art_entries = vec![
            (CborValue::Text("apply_arms".to_string()), CborValue::Map(arms_cbor)),
            (CborValue::Text("first_order".to_string()), CborValue::Bool(true)),
        ];
        if let Some((entry_name, runs)) = validate_lowering(view)? {
            fields.insert("validated_entry".to_string(), json!(entry_name));
            fields.insert("validated_runs".to_string(), json!(runs as u64));
            art_entries.push((
                CborValue::Text("validated_entry".to_string()),
                CborValue::Text(entry_name),
            ));
            art_entries.push((
                CborValue::Text("validated_runs".to_string()),
                CborValue::Uint(runs as u64),
            ));
        }
        Ok(Some(DomainOutcome::transform_with_fields(
            CborValue::Map(art_entries),
            out,
            fields,
        )))
    }

    // -----------------------------------------------------------------------
    // 4. Diverse variant generation (`variant-gen`)
    // -----------------------------------------------------------------------

    fn is_commutative_op(op: &str) -> bool {
        matches!(op, "+" | "*" | "&" | "|" | "^" | "=" | "==" | "≠" | "!=")
    }

    fn is_int_type_unwrapped(t: Option<&Term>) -> bool {
        let mut cur = t;
        while let Some(x) = cur {
            if x.kind == TermKind::Refine && !x.args.is_empty() {
                cur = Some(&x.args[0]);
            } else {
                break;
            }
        }
        cur.is_some_and(|x| x.kind == TermKind::Con && x.name == "Int")
    }

    fn render_dfg(g: &Dfg, id: usize, swap: &BTreeSet<usize>) -> Result<String, String> {
        let node = &g.nodes[id];
        let mut args = Vec::with_capacity(node.args.len());
        for &a in &node.args {
            args.push(render_dfg(g, a, swap)?);
        }
        match node.kind {
            DfgKind::Param => Ok(node.name.clone()),
            DfgKind::Const => {
                if node
                    .ty
                    .as_ref()
                    .is_some_and(|t| t.kind == TermKind::Con && t.name == "Bool")
                {
                    Ok(if node.value != 0 { "true" } else { "false" }.to_string())
                } else if node.value < 0 {
                    Ok(format!("({})", node.value))
                } else {
                    Ok(node.value.to_string())
                }
            }
            DfgKind::Select => Ok(format!("(if {} then {} else {})", args[0], args[1], args[2])),
            DfgKind::Prim => {
                if args.len() == 1 {
                    return Ok(format!("({}{})", node.op, args[0]));
                }
                let (lhs, rhs) = if swap.contains(&id) {
                    (&args[1], &args[0])
                } else {
                    (&args[0], &args[1])
                };
                let op = match node.op.as_str() {
                    DIV_UNCHECKED => "/",
                    MOD_UNCHECKED => "%",
                    other => other,
                };
                Ok(format!("({lhs} {op} {rhs})"))
            }
            _ => Err(format!(
                "{} {} has no source form in a variant",
                node.kind, node.op
            )),
        }
    }

    fn pass_variant_gen(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let diverse = view.attributed("diverse");
        if diverse.is_empty() {
            return Ok(None);
        }
        let mut md = (*view.data).clone();
        let mut art_entries = Vec::new();

        for d in diverse {
            let args = d.attr_args("diverse").unwrap_or_default();
            let raw = args.first().map(String::as_str).unwrap_or("");
            let n: usize = raw.parse().ok().filter(|&v| v >= 1).ok_or_else(|| {
                DomainError::Diagnostic(diagnostic(
                    LAMBDA_CODE,
                    d.span,
                    format!("@[diverse({raw})]: the number of variants must be a positive integer"),
                ))
            })?;

            let g = Dfg::build(&view.data, d)?;
            if !is_int_type_unwrapped(d.result.as_deref()) {
                return Err(DomainError::Diagnostic(diagnostic(
                    LAMBDA_CODE,
                    d.span,
                    format!("{}: variants are generated for Int functions", d.name),
                )));
            }
            let mut params = Vec::new();
            let mut names = Vec::new();
            for &p in &g.params {
                let node = &g.nodes[p];
                if !is_int_type_unwrapped(node.ty.as_ref()) {
                    return Err(DomainError::Diagnostic(diagnostic(
                        LAMBDA_CODE,
                        d.span,
                        format!(
                            "{}: variants are generated for Int parameters, {} is not one",
                            d.name, node.name
                        ),
                    )));
                }
                params.push(format!("({} : Int)", node.name));
                names.push(node.name.clone());
            }

            let comm: Vec<usize> = g
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, node)| {
                    (node.kind == DfgKind::Prim
                        && is_commutative_op(&node.op)
                        && node.args.len() == 2
                        && node.args[0] != node.args[1])
                    .then_some(i)
                })
                .collect();
            let max_variants = (1usize << comm.len().min(20)).saturating_sub(1);
            if comm.is_empty() || n > max_variants {
                return Err(DomainError::Diagnostic(diagnostic(
                    LAMBDA_CODE,
                    d.span,
                    format!(
                        "{} has {} commutative operations: at most {} distinct variants exist",
                        d.name,
                        comm.len(),
                        max_variants
                    ),
                )));
            }

            let orig = render_dfg(&g, g.result, &BTreeSet::new()).map_err(|e| {
                DomainError::Diagnostic(diagnostic(LAMBDA_CODE, d.span, format!("{}: {e}", d.name)))
            })?;
            let sig = params.join(" ");
            let mut src = format!("module generated::{}_variants where\n\n", d.name);
            src.push_str(&format!("  total fn {} {sig} : Int = {orig}\n\n", d.name));
            let orig_call = std::iter::once(d.name.as_str())
                .chain(names.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(" ");

            for k in 1..=n {
                let mut swap = BTreeSet::new();
                for (i, &node_id) in comm.iter().enumerate() {
                    if k & (1 << i) != 0 {
                        swap.insert(node_id);
                    }
                }
                let body = render_dfg(&g, g.result, &swap).map_err(|e| {
                    DomainError::Diagnostic(diagnostic(
                        LAMBDA_CODE,
                        d.span,
                        format!("{}: {e}", d.name),
                    ))
                })?;
                let vname = format!("{}_v{k}", d.name);
                let vcall = std::iter::once(vname.as_str())
                    .chain(names.iter().map(String::as_str))
                    .collect::<Vec<_>>()
                    .join(" ");
                src.push_str(&format!("  total fn {vname} {sig} : Int = {body}\n"));
                src.push_str(&format!(
                    "  theorem {vname}_equiv {sig} : {vcall} = {orig_call} := by {{ simp }}\n\n"
                ));
            }

            let mut gen_mod = splice::elaborate(&src).map_err(|e| {
                DomainError::Diagnostic(diagnostic(
                    LAMBDA_CODE,
                    d.span,
                    format!("{}: the variants are not admitted: {e}", d.name),
                ))
            })?;
            gen_mod.decls.retain(|x| x.name != d.name);
            let added = splice::add(&mut md, gen_mod, d.span)?;
            art_entries.push((CborValue::Text(d.name.clone()), cbor_str_array(&added)));
        }

        Ok(Some(DomainOutcome::transform(
            CborValue::Map(art_entries),
            md,
        )))
    }

    // -----------------------------------------------------------------------
    // 5. Virtual targets: Wasm & eBPF (`wasm-lower`, `ebpf-lower`, emitters)
    // -----------------------------------------------------------------------

    fn emit_target_deterministic(
        view: &DomainView,
        target: Target,
    ) -> Result<Vec<u8>, DomainError> {
        let encoded = hi_kernel::encode_module_data(&view.data);
        let core_hash = Hash::bytes(&encoded);
        let mut images: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        let mut refused = 0usize;
        for slot in &mut images {
            let store = Arc::new(hi_query::Store::in_memory());
            let engine = hi_query::Engine::new(store);
            let opts = Options {
                target,
                opt: 2,
                ..Options::default()
            };
            let (obj, rep) = hi_encode::emit((*view.data).clone(), core_hash, opts, &engine)
                .map_err(|e| DomainError::Message(format!("lambda: emit {target:?}: {e}")))?;
            *slot = obj.text;
            refused = rep.changes_refused;
        }
        if images[0] != images[1] {
            return Err(DomainError::Message(format!(
                "lambda: two {target:?} builds of the module differ"
            )));
        }
        view.note_refused(refused);
        Ok(std::mem::take(&mut images[0]))
    }

    struct WasmReport {
        bytes: usize,
        functions: usize,
        types: usize,
        imports: Vec<String>,
        exports: Vec<String>,
        digest: String,
    }

    fn validate_wasm_contract(bytes: &[u8]) -> Result<WasmReport, DomainError> {
        const ORDER: &[u8] = &[1, 2, 3, 4, 5, 13, 6, 7, 8, 9, 12, 10, 11];
        let mut r = WasmReport {
            bytes: bytes.len(),
            functions: 0,
            types: 0,
            imports: Vec::new(),
            exports: Vec::new(),
            digest: Hash::bytes(bytes).to_string(),
        };
        if bytes.len() < 8 || &bytes[..8] != b"\0asm\x01\0\0\0" {
            return Err(DomainError::Message(
                "wasm: not a version-1 module".to_string(),
            ));
        }
        hi_encode::validate_wasm_binary(bytes)
            .map_err(|e| DomainError::Message(format!("wasm: {e}")))?;

        let mut pos = 8usize;
        let mut last: Option<usize> = None;
        let mut memories = 0usize;
        let mut code_bodies: Option<usize> = None;

        while pos < bytes.len() {
            let id = bytes[pos];
            pos += 1;
            let size = uleb(bytes, &mut pos)? as usize;
            if pos.checked_add(size).is_none_or(|end| end > bytes.len()) {
                return Err(DomainError::Message(format!(
                    "wasm: section {id} overruns the module"
                )));
            }
            let sec = &bytes[pos..pos + size];
            pos += size;
            if id != 0 {
                let k = ORDER
                    .iter()
                    .position(|&x| x == id)
                    .ok_or_else(|| DomainError::Message(format!("wasm: unknown section {id}")))?;
                if last.is_some_and(|l| k <= l) {
                    return Err(DomainError::Message(format!(
                        "wasm: section {id} out of order"
                    )));
                }
                last = Some(k);
            }
            let mut p = 0usize;
            match id {
                1 => {
                    let n = uleb(sec, &mut p)?;
                    for _ in 0..n {
                        if p >= sec.len() || sec[p] != 0x60 {
                            return Err(DomainError::Message(format!(
                                "wasm: type {} is not a function type (a GC heap type is not allowed)",
                                r.types
                            )));
                        }
                        p += 1;
                        for _ in 0..2 {
                            let k = uleb(sec, &mut p)?;
                            for _ in 0..k {
                                if p >= sec.len() {
                                    return Err(DomainError::Message(
                                        "wasm: truncated type section".to_string(),
                                    ));
                                }
                                match sec[p] {
                                    0x7f | 0x7e | 0x7d | 0x7c | 0x7b | 0x70 | 0x6f => {}
                                    other => {
                                        return Err(DomainError::Message(format!(
                                            "wasm: value type {other:#x} in type {} is a GC reference",
                                            r.types
                                        )));
                                    }
                                }
                                p += 1;
                            }
                        }
                        r.types += 1;
                    }
                }
                2 => {
                    let n = uleb(sec, &mut p)?;
                    for _ in 0..n {
                        let m = wasm_str(sec, &mut p)?;
                        let f = wasm_str(sec, &mut p)?;
                        if p >= sec.len() {
                            return Err(DomainError::Message("wasm: truncated import".to_string()));
                        }
                        let kind = sec[p];
                        p += 1;
                        match kind {
                            0 => {
                                uleb(sec, &mut p)?;
                            }
                            2 => {
                                memories += 1;
                                wasm_limits(sec, &mut p)?;
                            }
                            other => {
                                return Err(DomainError::Message(format!(
                                    "wasm: import {m}.{f} of kind {other} (only functions and the memory are imported)"
                                )));
                            }
                        }
                        r.imports.push(format!("{m}.{f}"));
                    }
                }
                3 => {
                    r.functions = uleb(sec, &mut p)? as usize;
                }
                5 => {
                    memories += uleb(sec, &mut p)? as usize;
                }
                7 => {
                    let n = uleb(sec, &mut p)?;
                    for _ in 0..n {
                        let e = wasm_str(sec, &mut p)?;
                        if p >= sec.len() {
                            return Err(DomainError::Message("wasm: truncated export".to_string()));
                        }
                        p += 1;
                        uleb(sec, &mut p)?;
                        r.exports.push(e);
                    }
                }
                10 => {
                    let n = uleb(sec, &mut p)? as usize;
                    code_bodies = Some(n);
                    for _ in 0..n {
                        let bsize = uleb(sec, &mut p)? as usize;
                        if p.checked_add(bsize).is_none_or(|end| end > sec.len()) {
                            return Err(DomainError::Message(
                                "wasm: function body overruns the code section".to_string(),
                            ));
                        }
                        p += bsize;
                    }
                }
                _ => {}
            }
        }

        if memories != 1 {
            return Err(DomainError::Message(format!(
                "wasm: the module has {memories} linear memories, the contract one"
            )));
        }
        if code_bodies.unwrap_or(0) != r.functions {
            return Err(DomainError::Message(format!(
                "wasm: {} function declarations, {} bodies",
                r.functions,
                code_bodies.unwrap_or(0)
            )));
        }
        Ok(r)
    }

    fn uleb(b: &[u8], p: &mut usize) -> Result<u64, DomainError> {
        let mut x = 0u64;
        for shift in (0..64).step_by(7) {
            if *p >= b.len() {
                return Err(DomainError::Message("wasm: truncated LEB128".to_string()));
            }
            let c = b[*p];
            *p += 1;
            x |= ((c & 0x7f) as u64) << shift;
            if c & 0x80 == 0 {
                return Ok(x);
            }
        }
        Err(DomainError::Message("wasm: LEB128 too long".to_string()))
    }

    fn wasm_str(b: &[u8], p: &mut usize) -> Result<String, DomainError> {
        let n = uleb(b, p)? as usize;
        if p.checked_add(n).is_none_or(|end| end > b.len()) {
            return Err(DomainError::Message("wasm: truncated name".to_string()));
        }
        let s = String::from_utf8_lossy(&b[*p..*p + n]).into_owned();
        *p += n;
        Ok(s)
    }

    fn wasm_limits(b: &[u8], p: &mut usize) -> Result<(), DomainError> {
        if *p >= b.len() {
            return Err(DomainError::Message("wasm: truncated limits".to_string()));
        }
        let flags = b[*p];
        *p += 1;
        uleb(b, p)?;
        if flags & 1 != 0 {
            uleb(b, p)?;
        }
        Ok(())
    }

    fn wasm_image(view: &DomainView) -> Result<(Vec<u8>, CborValue), DomainError> {
        let bytes = emit_target_deterministic(view, Target::Wasm32)?;
        let r = validate_wasm_contract(&bytes)?;
        let report = cbor_map([
            ("bytes", CborValue::Uint(r.bytes as u64)),
            ("functions", CborValue::Uint(r.functions as u64)),
            ("types", CborValue::Uint(r.types as u64)),
            ("imports", cbor_str_array(&r.imports)),
            ("exports", cbor_str_array(&r.exports)),
            ("digest", CborValue::Text(r.digest)),
        ]);
        Ok((bytes, report))
    }

    fn pass_wasm_lower(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if view.attributed("wasm").is_empty() {
            return Ok(None);
        }
        let (_, report) = wasm_image(view)?;
        Ok(Some(DomainOutcome::checked(report)))
    }

    fn emit_wasm(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (bytes, _) = wasm_image(view)?;
        Ok(bytes)
    }

    #[derive(Clone, Copy)]
    struct BpfInsn {
        op: u8,
        dst: u8,
        src: u8,
        off: i16,
        imm: i32,
    }

    struct BpfReport {
        instructions: usize,
        back_edges: usize,
        calls: usize,
        stack_bytes: usize,
        digest: String,
    }

    fn validate_bpf(text: &[u8]) -> Result<BpfReport, DomainError> {
        const BPF_MAX_INSNS: usize = 1_000_000;
        let mut r = BpfReport {
            instructions: 0,
            back_edges: 0,
            calls: 0,
            stack_bytes: 0,
            digest: Hash::bytes(text).to_string(),
        };
        if text.is_empty() || !text.len().is_multiple_of(8) {
            return Err(DomainError::Message(format!(
                "ebpf: the program is {} bytes, not a whole number of instructions",
                text.len()
            )));
        }
        let n = text.len() / 8;
        if n > BPF_MAX_INSNS {
            return Err(DomainError::Message(format!(
                "ebpf: {n} instructions exceed the verifier's {BPF_MAX_INSNS}"
            )));
        }
        r.instructions = n;
        let mut insns = Vec::with_capacity(n);
        let mut second = vec![false; n];
        for i in 0..n {
            let b = &text[8 * i..8 * i + 8];
            let ins = BpfInsn {
                op: b[0],
                dst: b[1] & 0x0f,
                src: b[1] >> 4,
                off: i16::from_le_bytes([b[2], b[3]]),
                imm: i32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            };
            insns.push(ins);
            if !second[i] && ins.op == 0x18 {
                if i + 1 >= n {
                    return Err(DomainError::Message(format!(
                        "ebpf: truncated 64-bit load at {i}"
                    )));
                }
                second[i + 1] = true;
            }
        }

        let mut next: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, &ins) in insns.iter().enumerate() {
            if second[i] {
                continue;
            }
            if ins.dst > 10 || ins.src > 10 {
                return Err(DomainError::Message(format!(
                    "ebpf: register out of range at {i}"
                )));
            }
            let class = ins.op & 7;
            let mut target = |off: isize| -> Result<usize, DomainError> {
                let t = (i as isize) + 1 + off;
                if t < 0 || (t as usize) >= n || second[t as usize] {
                    return Err(DomainError::Message(format!(
                        "ebpf: jump at {i} lands outside the program or inside an instruction"
                    )));
                }
                let tu = t as usize;
                if tu <= i {
                    r.back_edges += 1;
                }
                Ok(tu)
            };
            let fall = if ins.op == 0x18 { i + 2 } else { i + 1 };
            match () {
                _ if ins.op == 0x95 => {}
                _ if ins.op == 0x85 => {
                    r.calls += 1;
                    if ins.src == 1 {
                        target(ins.imm as isize)?;
                    }
                    if fall >= n {
                        return Err(DomainError::Message(format!(
                            "ebpf: execution falls off the end after {i}"
                        )));
                    }
                    next[i] = vec![fall];
                }
                _ if class == 5 || class == 6 => {
                    let t = target(ins.off as isize)?;
                    if ins.op & 0xf0 == 0x00 && class == 5 {
                        next[i] = vec![t];
                    } else {
                        if fall >= n {
                            return Err(DomainError::Message(format!(
                                "ebpf: execution falls off the end after {i}"
                            )));
                        }
                        next[i] = vec![fall, t];
                    }
                }
                _ => {
                    if fall >= n {
                        return Err(DomainError::Message(format!(
                            "ebpf: execution falls off the end after {i}"
                        )));
                    }
                    next[i] = vec![fall];
                }
            }
        }

        const ALL: u16 = (1u16 << 11) - 1;
        let mut live_in = vec![ALL; n];
        live_in[0] = (1 << 1) | (1 << 10);
        let mut reached = vec![false; n];
        reached[0] = true;
        let mut work = vec![0usize];
        let mut min_stack = 0i32;

        while let Some(i) = work.pop() {
            let ins = insns[i];
            let mut set = live_in[i];
            let need = |set: u16, reg: u8| -> Result<(), DomainError> {
                if set & (1 << reg) == 0 {
                    return Err(DomainError::Message(format!(
                        "ebpf: r{reg} is read before it is written at {i}"
                    )));
                }
                Ok(())
            };
            let write = |set: &mut u16, reg: u8| -> Result<(), DomainError> {
                if reg == 10 {
                    return Err(DomainError::Message(format!(
                        "ebpf: the frame pointer r10 is written at {i}"
                    )));
                }
                *set |= 1 << reg;
                Ok(())
            };
            let class = ins.op & 7;
            match () {
                _ if ins.op == 0x95 => {
                    need(set, 0)?;
                }
                _ if ins.op == 0x85 => {
                    set &= !0b11_1110;
                    set |= 1;
                }
                _ if ins.op == 0x18 => {
                    write(&mut set, ins.dst)?;
                }
                _ if class == 4 || class == 7 => {
                    if ins.op & 0xf0 != 0xb0 {
                        need(set, ins.dst)?;
                    }
                    if ins.op & 0x08 != 0 && ins.op & 0xf0 != 0x80 && ins.op & 0xf0 != 0xd0 {
                        need(set, ins.src)?;
                    }
                    write(&mut set, ins.dst)?;
                }
                _ if class == 1 => {
                    need(set, ins.src)?;
                    if ins.src == 10 {
                        min_stack = min_stack.min(ins.off as i32);
                        if ins.off >= 0 || ins.off < -512 {
                            return Err(DomainError::Message(format!(
                                "ebpf: stack load at offset {} at {i}",
                                ins.off
                            )));
                        }
                    }
                    write(&mut set, ins.dst)?;
                }
                _ if class == 2 || class == 3 => {
                    need(set, ins.dst)?;
                    if class == 3 {
                        need(set, ins.src)?;
                    }
                    if ins.dst == 10 {
                        min_stack = min_stack.min(ins.off as i32);
                        if ins.off >= 0 || ins.off < -512 {
                            return Err(DomainError::Message(format!(
                                "ebpf: stack store at offset {} at {i}",
                                ins.off
                            )));
                        }
                    }
                }
                _ if class == 5 || class == 6 => {
                    if ins.op & 0xf0 != 0x00 || class == 6 {
                        need(set, ins.dst)?;
                        if ins.op & 0x08 != 0 {
                            need(set, ins.src)?;
                        }
                    }
                }
                _ => {
                    return Err(DomainError::Message(format!(
                        "ebpf: undefined opcode {:#x} at {i}",
                        ins.op
                    )));
                }
            }
            for &t in &next[i] {
                let merged = if reached[t] { set & live_in[t] } else { set };
                if !reached[t] || merged != live_in[t] {
                    reached[t] = true;
                    live_in[t] = merged;
                    work.push(t);
                }
            }
        }
        r.stack_bytes = (-min_stack) as usize;
        Ok(r)
    }

    fn bpf_image(view: &DomainView) -> Result<(Vec<u8>, CborValue), DomainError> {
        let text = emit_target_deterministic(view, Target::Bpf)?;
        let r = validate_bpf(&text)?;
        let report = cbor_map([
            ("instructions", CborValue::Uint(r.instructions as u64)),
            ("back_edges", CborValue::Uint(r.back_edges as u64)),
            ("calls", CborValue::Uint(r.calls as u64)),
            ("stack_bytes", CborValue::Uint(r.stack_bytes as u64)),
            ("digest", CborValue::Text(r.digest)),
        ]);
        Ok((text, report))
    }

    fn pass_ebpf_lower(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if view.attributed("ebpf").is_empty() {
            return Ok(None);
        }
        let (_, report) = bpf_image(view)?;
        Ok(Some(DomainOutcome::checked(report)))
    }

    fn emit_ebpf(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (text, _) = bpf_image(view)?;
        Ok(text)
    }

    // -----------------------------------------------------------------------
    // 6. Supply-chain provenance (`provenance-emit`, `provenance-verify`, emitter)
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct Resource {
        name: String,
        digest: BTreeMap<String, String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct BuildDefinition {
        #[serde(rename = "buildType")]
        build_type: String,
        #[serde(rename = "externalParameters")]
        external_parameters: BTreeMap<String, String>,
        #[serde(rename = "resolvedDependencies")]
        resolved_dependencies: Vec<Resource>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct BuilderInfo {
        id: String,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct RunDetails {
        builder: BuilderInfo,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ProvenancePredicate {
        #[serde(rename = "buildDefinition")]
        build_definition: BuildDefinition,
        #[serde(rename = "runDetails")]
        run_details: RunDetails,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct Statement {
        #[serde(rename = "_type")]
        stmt_type: String,
        subject: Vec<Resource>,
        #[serde(rename = "predicateType")]
        predicate_type: String,
        predicate: ProvenancePredicate,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct Envelope {
        #[serde(rename = "payloadType")]
        payload_type: String,
        payload: String,
        signatures: Vec<String>,
    }

    fn std_dependencies(md: &ModuleData) -> Result<Vec<Resource>, DomainError> {
        let mut paths = BTreeSet::new();
        for d in &md.decls {
            if !d.name.starts_with("std::") {
                continue;
            }
            let path = if d.kind == "import" {
                d.name.as_str()
            } else if let Some(idx) = d.name.rfind("::") {
                &d.name[..idx]
            } else {
                d.name.as_str()
            };
            paths.insert(path.to_string());
        }
        let mut out = Vec::with_capacity(paths.len());
        for p in paths {
            let (m, _, _) = hi_core::std_module(&p)
                .map_err(|e| DomainError::Message(format!("attest: resolving {p}: {e}")))?;
            let mut digest = BTreeMap::new();
            digest.insert(DIGEST_ALG.to_string(), Hash::bytes(&m.data).to_string());
            out.push(Resource { name: p, digest });
        }
        Ok(out)
    }

    fn new_statement(md: &ModuleData) -> Result<Statement, DomainError> {
        let deps = std_dependencies(md)?;
        let mut subj_digest = BTreeMap::new();
        let encoded = hi_kernel::encode_module_data(md);
        subj_digest.insert(DIGEST_ALG.to_string(), Hash::bytes(&encoded).to_string());
        let mut ext_params = BTreeMap::new();
        ext_params.insert("module".to_string(), md.module.clone());
        ext_params.insert("source".to_string(), md.source.to_string());
        Ok(Statement {
            stmt_type: "https://in-toto.io/Statement/v1".to_string(),
            subject: vec![Resource {
                name: md.module.clone(),
                digest: subj_digest,
            }],
            predicate_type: "https://slsa.dev/provenance/v1".to_string(),
            predicate: ProvenancePredicate {
                build_definition: BuildDefinition {
                    build_type: "https://hilang.dev/hic/core/v1".to_string(),
                    external_parameters: ext_params,
                    resolved_dependencies: deps,
                },
                run_details: RunDetails {
                    builder: BuilderInfo {
                        id: "https://hilang.dev/hic".to_string(),
                    },
                },
            },
        })
    }

    fn attest_emit(md: &ModuleData) -> Result<(Vec<u8>, Statement), DomainError> {
        let s = new_statement(md)?;
        let payload = serde_json::to_vec(&s)
            .map_err(|e| DomainError::Message(format!("attest: marshal statement: {e}")))?;
        let env = Envelope {
            payload_type: "application/vnd.in-toto+json".to_string(),
            payload: base64_encode(&payload),
            signatures: Vec::new(),
        };
        let out = serde_json::to_vec_pretty(&env)
            .map_err(|e| DomainError::Message(format!("attest: marshal envelope: {e}")))?;
        attest_verify(md, &out)?;
        Ok((out, s))
    }

    fn attest_verify(md: &ModuleData, envelope: &[u8]) -> Result<usize, DomainError> {
        let env: Envelope = serde_json::from_slice(envelope)
            .map_err(|e| DomainError::Message(format!("attest: malformed envelope: {e}")))?;
        let payload = base64_decode(&env.payload)
            .map_err(|e| DomainError::Message(format!("attest: malformed payload: {e}")))?;
        let got: Statement = serde_json::from_slice(&payload)
            .map_err(|e| DomainError::Message(format!("attest: malformed statement: {e}")))?;
        let want = new_statement(md)?;
        if got.subject.len() != 1
            || got.subject[0].digest.get(DIGEST_ALG) != want.subject[0].digest.get(DIGEST_ALG)
        {
            return Err(DomainError::Message(
                "attest: the statement's subject is not this module".to_string(),
            ));
        }
        let gd = &got.predicate.build_definition.resolved_dependencies;
        let wd = &want.predicate.build_definition.resolved_dependencies;
        if gd.len() != wd.len() {
            return Err(DomainError::Message(format!(
                "attest: the statement lists {} dependencies, the module resolves {}",
                gd.len(),
                wd.len()
            )));
        }
        for (g, w) in gd.iter().zip(wd.iter()) {
            let g_dig = g.digest.get(DIGEST_ALG).map(String::as_str).unwrap_or("");
            let w_dig = w.digest.get(DIGEST_ALG).map(String::as_str).unwrap_or("");
            if g.name != w.name || g_dig != w_dig {
                return Err(DomainError::Message(format!(
                    "attest: dependency {} has digest {g_dig}, the resolved one {w_dig}",
                    g.name
                )));
            }
        }
        Ok(1 + gd.len())
    }

    fn pass_provenance_emit(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if view.attributed("provenance").is_empty() && view.attributed("material").is_empty() {
            return Ok(None);
        }
        let (env, s) = attest_emit(&view.data)?;
        let subj = CborValue::Map(
            s.subject[0]
                .digest
                .iter()
                .map(|(k, v)| (CborValue::Text(k.clone()), CborValue::Text(v.clone())))
                .collect(),
        );
        let deps = CborValue::Map(
            s.predicate
                .build_definition
                .resolved_dependencies
                .iter()
                .map(|d| {
                    let dm = CborValue::Map(
                        d.digest
                            .iter()
                            .map(|(k, v)| (CborValue::Text(k.clone()), CborValue::Text(v.clone())))
                            .collect(),
                    );
                    (CborValue::Text(d.name.clone()), dm)
                })
                .collect(),
        );
        let art = cbor_map([
            ("subject", subj),
            ("dependencies", deps),
            ("envelope_bytes", CborValue::Uint(env.len() as u64)),
        ]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn pass_provenance_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut pins: Vec<(&Decl, String, String)> = Vec::new();
        for d in view.attributed("material") {
            for args in attr_each(d, "material") {
                if args.len() >= 2 {
                    pins.push((d, args[0].clone(), args[1].clone()));
                }
            }
        }
        if pins.is_empty() {
            return Ok(None);
        }
        let (env, _) = attest_emit(&view.data)?;
        let n = attest_verify(&view.data, &env)?;
        let deps = std_dependencies(&view.data)?;
        let mut pinned_entries = Vec::new();
        for (decl, module, digest) in pins {
            let Some(res) = deps.iter().find(|r| r.name == module) else {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    decl.span,
                    format!("pinned material {module} is not a dependency of the module"),
                )));
            };
            let got = res
                .digest
                .get(DIGEST_ALG)
                .map(String::as_str)
                .unwrap_or("");
            if got != digest {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    decl.span,
                    format!("pinned material {module} has digest {digest}, the toolchain resolves {got}"),
                )));
            }
            pinned_entries.push((CborValue::Text(module), CborValue::Text(digest)));
        }
        let art = cbor_map([
            ("digests", CborValue::Uint(n as u64)),
            ("pinned", CborValue::Map(pinned_entries)),
        ]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn emit_provenance(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (env, _) = attest_emit(&view.data)?;
        Ok(env)
    }

    // -----------------------------------------------------------------------
    // 7. Record-replay minimization (`record-replay-instrument`)
    // -----------------------------------------------------------------------

    fn pass_record_replay_instrument(
        view: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let globals = view.globals_of_type("std::replay::Recording");
        if globals.is_empty() {
            return Ok(None);
        }
        let r = ValueReader::new(view, ATTEST_CODE);
        let mut md = (*view.data).clone();
        let mut record_entries = Vec::new();

        for g in globals {
            let at = g.decl.span;
            if !g.constant {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    at,
                    format!("{}: a recording must be a constant", g.decl.name),
                )));
            }
            let inputs_v = r.field(&g.value, "inputs", at)?;
            let inputs = r.ints(&inputs_v, at, "inputs")?;
            let fails = r.field(&g.value, "fails", at)?;

            let mut ev = view.evaluator();
            let mut fails_on = |xs: &[i64]| -> Result<bool, DomainError> {
                let res = ev.apply(fails.clone(), &[int_list(xs)]);
                match res {
                    Some(v) if v.kind == ValueKind::Bool => Ok(v.bool_val),
                    _ => Err(DomainError::Diagnostic(diagnostic(
                        ATTEST_CODE,
                        at,
                        format!(
                            "{}: the failure predicate does not evaluate on {xs:?}",
                            g.decl.name
                        ),
                    ))),
                }
            };

            let a = fails_on(&inputs)?;
            let b = fails_on(&inputs)?;
            if a != b {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    at,
                    format!("{}: the replay is not deterministic", g.decl.name),
                )));
            }
            if !a {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    at,
                    format!(
                        "{}: the recorded run does not fail, so there is nothing to reproduce",
                        g.decl.name
                    ),
                )));
            }

            // ddmin (Zeller & Hildebrandt, TSE 2002)
            let mut c = inputs.clone();
            let mut n = 2usize;
            while c.len() >= 2 {
                let chunk = c.len().div_ceil(n);
                let mut reduced = false;
                let mut i = 0;
                while i < c.len() {
                    let end = (i + chunk).min(c.len());
                    let subset = c[i..end].to_vec();
                    let mut complement = c[..i].to_vec();
                    complement.extend_from_slice(&c[end..]);
                    if fails_on(&subset)? {
                        c = subset;
                        n = 2;
                        reduced = true;
                        break;
                    }
                    if !complement.is_empty() && fails_on(&complement)? {
                        c = complement;
                        n = (n - 1).max(2);
                        reduced = true;
                        break;
                    }
                    i += chunk;
                }
                if !reduced {
                    if n >= c.len() {
                        break;
                    }
                    n = (2 * n).min(c.len());
                }
            }

            for i in 0..c.len() {
                let mut rest = c[..i].to_vec();
                rest.extend_from_slice(&c[i + 1..]);
                if fails_on(&rest)? {
                    return Err(DomainError::Message(format!(
                        "attest: {}: the reproducer is not 1-minimal",
                        g.decl.name
                    )));
                }
            }

            // Splice `<decl>_reproducer : List Int`
            let mut list = "Nil".to_string();
            for &x in c.iter().rev() {
                let elem = if x < 0 {
                    format!("({x})")
                } else {
                    x.to_string()
                };
                list = format!("Cons {elem} ({list})");
            }
            let src = format!(
                "module generated::{}_replay where\n  @[open] import std::list\n\n  /// The 1-minimal reproducer of {}.\n  total fn {}_reproducer : List Int = {list}\n",
                g.decl.name, g.decl.name, g.decl.name
            );
            let gen_mod = splice::elaborate(&src).map_err(DomainError::Message)?;
            splice::add(&mut md, gen_mod, at)?;

            let repro_cbor = CborValue::Array(
                c.iter()
                    .map(|&x| {
                        if x >= 0 {
                            CborValue::Uint(x as u64)
                        } else {
                            CborValue::NegInt(x)
                        }
                    })
                    .collect(),
            );
            record_entries.push((
                CborValue::Text(g.decl.name.clone()),
                cbor_map([
                    ("recorded", CborValue::Uint(inputs.len() as u64)),
                    ("reproducer", repro_cbor),
                ]),
            ));
        }

        Ok(Some(DomainOutcome::transform(
            CborValue::Map(record_entries),
            md,
        )))
    }

    // -----------------------------------------------------------------------
    // 8. Constant-time & functional correctness (`crypto-verify`)
    // -----------------------------------------------------------------------

    fn is_variable_time(op: &str) -> bool {
        matches!(op, "/" | "%" | DIV_UNCHECKED | MOD_UNCHECKED)
    }

    fn pass_crypto_verify(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let decls = view.attributed("crypto");
        if decls.is_empty() {
            return Ok(None);
        }

        struct CryptoFn<'a> {
            decl: &'a Decl,
            secrets: Vec<String>,
            spec: Option<String>,
        }

        let mut fns = Vec::with_capacity(decls.len());
        let mut crypto_names = BTreeSet::new();
        for d in decls {
            let spec = d
                .attr_args("crypto")
                .and_then(|a| (a.len() == 1).then(|| a[0].clone()));
            let mut secrets = Vec::new();
            for args in attr_each(d, "secret") {
                secrets.extend(args);
            }
            for s in &secrets {
                if !d.params.iter().any(|b| b.name == *s) {
                    return Err(DomainError::Diagnostic(diagnostic(
                        ATTEST_CODE,
                        d.span,
                        format!("{}: @[secret({s})] names no parameter", d.name),
                    )));
                }
            }
            crypto_names.insert(d.name.as_str());
            fns.push(CryptoFn {
                decl: d,
                secrets,
                spec,
            });
        }

        let mut out_entries = Vec::new();
        for f in &fns {
            let mut tainted: BTreeSet<String> = f.secrets.iter().cloned().collect();
            if let Some(body) = f.decl.body.as_deref() {
                check_ct_dep(view, f.decl, body, &mut tainted, &crypto_names)?;
            }
            let mut rec_entries = vec![
                (
                    CborValue::Text("secrets".to_string()),
                    cbor_str_array(&f.secrets),
                ),
                (
                    CborValue::Text("constant_time".to_string()),
                    CborValue::Bool(true),
                ),
            ];
            if let Some(ref spec) = f.spec {
                let thm = find_equivalence_theorem(view, &f.decl.name, spec).map_err(|msg| {
                    DomainError::Diagnostic(diagnostic(ATTEST_CODE, f.decl.span, msg))
                })?;
                rec_entries.push((
                    CborValue::Text("correctness".to_string()),
                    CborValue::Text(thm),
                ));
            }
            out_entries.push((
                CborValue::Text(f.decl.name.clone()),
                CborValue::Map(rec_entries),
            ));
        }

        Ok(Some(DomainOutcome::checked(CborValue::Map(out_entries))))
    }

    fn check_ct_dep(
        view: &DomainView,
        decl: &Decl,
        t: &Term,
        tainted: &mut BTreeSet<String>,
        crypto_names: &BTreeSet<&str>,
    ) -> Result<bool, DomainError> {
        if t.is_type() {
            return Ok(false);
        }
        match t.kind {
            TermKind::Var => return Ok(tainted.contains(&t.name)),
            TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                if check_ct_dep(view, decl, &t.args[0], tainted, crypto_names)? {
                    tainted.insert(t.binds[0].name.clone());
                }
                return check_ct_dep(view, decl, &t.args[1], tainted, crypto_names);
            }
            TermKind::If | TermKind::Match => {
                if let Some(first) = t.args.first()
                    && check_ct_dep(view, decl, first, tainted, crypto_names)?
                {
                    return Err(DomainError::Diagnostic(diagnostic(
                        ATTEST_CODE,
                        first.span,
                        format!("{}: control flow depends on a secret", decl.name),
                    )));
                }
                let mut any = false;
                for a in t.args.iter().skip(1) {
                    any = check_ct_dep(view, decl, a, tainted, crypto_names)? || any;
                }
                for k in &t.cases {
                    if let Some(body) = k.body.as_deref() {
                        any = check_ct_dep(view, decl, body, tainted, crypto_names)? || any;
                    }
                }
                return Ok(any);
            }
            TermKind::Prim => {
                if is_variable_time(&t.name) {
                    for a in &t.args {
                        if check_ct_dep(view, decl, a, tainted, crypto_names)? {
                            return Err(DomainError::Diagnostic(diagnostic(
                                ATTEST_CODE,
                                t.span,
                                format!(
                                    "{}: a secret is an operand of the variable-time {}",
                                    decl.name, t.name
                                ),
                            )));
                        }
                    }
                }
            }
            TermKind::App if !t.args.is_empty() && t.args[0].kind == TermKind::Var => {
                let head = t.args[0].name.as_str();
                if let Some((aname, aargs)) = array_call(t)
                    && matches!(aname, "array_get" | "array_set")
                    && aargs.len() > 1
                    && check_ct_dep(view, decl, &aargs[1], tainted, crypto_names)?
                {
                    return Err(DomainError::Diagnostic(diagnostic(
                        ATTEST_CODE,
                        t.span,
                        format!("{}: a secret indexes an array", decl.name),
                    )));
                }
                let mut any = false;
                for a in &t.args[1..] {
                    if check_ct_dep(view, decl, a, tainted, crypto_names)? {
                        any = true;
                        if let Some(callee) = view.decl(head)
                            && callee.kind == "fn"
                            && !crypto_names.contains(head)
                        {
                            return Err(DomainError::Diagnostic(diagnostic(
                                ATTEST_CODE,
                                t.span,
                                format!(
                                    "{}: a secret is passed to {head}, which is not a @[crypto] function",
                                    decl.name
                                ),
                            )));
                        }
                    }
                }
                return Ok(any);
            }
            _ => {}
        }
        let mut any = false;
        for a in &t.args {
            any = check_ct_dep(view, decl, a, tainted, crypto_names)? || any;
        }
        for k in &t.cases {
            if let Some(body) = k.body.as_deref() {
                any = check_ct_dep(view, decl, body, tainted, crypto_names)? || any;
            }
        }
        Ok(any)
    }

    fn find_equivalence_theorem(
        view: &DomainView,
        fn_name: &str,
        spec: &str,
    ) -> Result<String, String> {
        let mut by_hash = det_map();
        for c in &view.data.certificates {
            by_hash.entry(c.content_hash()).or_insert(c);
        }
        let mut proved: DetHashMap<String, Vec<hi_kernel::Obligation>> = det_map();
        for o in &view.data.obligations {
            if o.discharged
                && let Some(c) = by_hash.get(&o.cert_hash)
                && verify_certificate(c, &o.goal, &o.assumptions).is_ok()
            {
                proved.entry(o.goal.clone()).or_default().push(o.clone());
            }
        }
        let kenv = KEnv::build(&view.data, proved, &ReplayOnlyHooks);
        let penv = ProofEnv::new(&kenv);

        for d in &view.data.decls {
            if !matches!(d.kind.as_str(), "theorem" | "lemma") || d.proof.is_none() {
                continue;
            }
            let goal_str = if let Some(f) = theorem_goal(d) {
                canon_text(&f).unwrap_or_else(|_| f.to_string())
            } else if let Some(p) = d.proof.as_deref() {
                p.goal.clone()
            } else {
                continue;
            };
            let Some((l, r)) = goal_str.split_once(" = ") else {
                continue;
            };
            let matched = (applies_to(l, fn_name)
                && applies_to(r, spec)
                && call_args_suffix(l) == call_args_suffix(r))
                || (applies_to(l, spec)
                    && applies_to(r, fn_name)
                    && call_args_suffix(l) == call_args_suffix(r));
            if matched {
                penv.check_theorem(d).map_err(|e| e.to_string())?;
                return Ok(d.name.clone());
            }
        }

        Err(format!(
            "{fn_name} has no kernel-proved theorem `{fn_name} … = {spec} …` stating it computes its reference implementation"
        ))
    }

    fn applies_to(s: &str, fn_name: &str) -> bool {
        s.starts_with(fn_name)
            && s.as_bytes().get(fn_name.len()) == Some(&b'(')
            && s.ends_with(')')
    }

    fn call_args_suffix(s: &str) -> &str {
        s.find('(').map_or("", |i| &s[i..])
    }

    // -----------------------------------------------------------------------
    // 9. Differential privacy (`dp-sensitivity-check`)
    // -----------------------------------------------------------------------

    fn pass_dp_sensitivity_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let globals = view.globals_of_type("std::privacy::Budget");
        if globals.is_empty() {
            return Ok(None);
        }
        let r = ValueReader::new(view, ATTEST_CODE);
        let mut out_entries = Vec::new();

        for g in globals {
            let at = g.decl.span;
            if !g.constant {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    at,
                    format!("{}: a privacy budget must be a constant", g.decl.name),
                )));
            }
            let rv = r.field(&g.value, "records", at)?;
            let records = r.ints(&rv, at, "records")?;
            let budget_eps = r.int_field(&g.value, "epsilon", at)?;
            let lv = r.field(&g.value, "releases", at)?;
            let rels = r.list(&lv, at, "releases")?;

            let mut ev = view.evaluator();
            let mut total_eps = 0i64;
            let mut scale_entries = Vec::new();

            for x in rels {
                let label = r.str_field(x, "label", at)?;
                let query = r.field(x, "query", at)?;
                let sensitivity = r.int_field(x, "sensitivity", at)?;
                let epsilon = r.int_field(x, "epsilon", at)?;
                if epsilon <= 0 {
                    return Err(DomainError::Diagnostic(diagnostic(
                        ATTEST_CODE,
                        at,
                        format!("{}: release {label} spends no privacy (ε = 0)", g.decl.name),
                    )));
                }
                total_eps += epsilon;

                let run_query = |ev: &mut crate::view::Evaluator<'_>,
                                 xs: &[i64]|
                 -> Result<i64, DomainError> {
                    match ev.apply(query.clone(), &[int_list(xs)]) {
                        Some(v) if matches!(v.kind, ValueKind::Int | ValueKind::Nat) => Ok(v.int),
                        _ => Err(DomainError::Diagnostic(diagnostic(
                            ATTEST_CODE,
                            at,
                            format!(
                                "{}: query {label} does not evaluate on {xs:?}",
                                g.decl.name
                            ),
                        ))),
                    }
                };

                let base = run_query(&mut ev, &records)?;
                for i in 0..records.len() {
                    let mut neighbor = Vec::with_capacity(records.len() - 1);
                    neighbor.extend_from_slice(&records[..i]);
                    neighbor.extend_from_slice(&records[i + 1..]);
                    let alt = run_query(&mut ev, &neighbor)?;
                    let diff = (alt - base).unsigned_abs();
                    if sensitivity < 0 || diff > (sensitivity as u64) {
                        return Err(DomainError::Diagnostic(diagnostic(
                            ATTEST_CODE,
                            at,
                            format!(
                                "{}: release {label} declares sensitivity {sensitivity}, but removing record {i} ({}) changes it by {diff}",
                                g.decl.name, records[i]
                            ),
                        )));
                    }
                }
                let scale =
                    ((sensitivity as f64) * 1000.0 * 1000.0 / (epsilon as f64)).round() as u64;
                scale_entries.push((CborValue::Text(label), CborValue::Uint(scale)));
            }

            if total_eps > budget_eps {
                return Err(DomainError::Diagnostic(diagnostic(
                    ATTEST_CODE,
                    at,
                    format!(
                        "{}: the releases spend ε = {total_eps}‰, over the budget of {budget_eps}‰",
                        g.decl.name
                    ),
                )));
            }

            let rec = cbor_map([
                ("epsilon_milli", CborValue::Uint(total_eps as u64)),
                ("budget_milli", CborValue::Uint(budget_eps as u64)),
                ("laplace_scales_milli", CborValue::Map(scale_entries)),
            ]);
            out_entries.push((CborValue::Text(g.decl.name.clone()), rec));
        }

        Ok(Some(DomainOutcome::checked(CborValue::Map(out_entries))))
    }
}

// ===========================================================================
// Domain 3: lang (Borrows, refcap, comptime, coherence, platform, genref, opaque, WIT)
// ===========================================================================

mod lang {
    use std::collections::{BTreeMap, BTreeSet};

    use hi_base::{Mult, Span};
    use hi_hash::{CborValue, Hash};
    use hi_kernel::ast::{
        ARRAY_SET_IN_PLACE, ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED, Binding, Decl,
        PatternKind, Term, TermKind, array_call, builtin_stripped,
    };

    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map,
    };
    use crate::view::{DomainView, ValueKind, diagnostic, walk_term};

    use super::common::{cbor_str_array, pattern_vars, term_head};

    pub const DIAG_CODE: &str = "domain-lang";
    const REFCAP: &str = "std::refcap::";
    const GEN_MODULE: &str = "std::genref::";
    const GEN_REF_FN: &str = "std::genref::genRef";
    const GEN_GET_FN: &str = "std::genref::genGet";
    const GEN_FREE_FN: &str = "std::genref::genFree";
    const GEN_LIVE_FN: &str = "std::genref::genLive";

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/language_core.rs::lang",
        subject: "borrow, mode, instance, generational reference or attributed declaration for this pass",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "borrow-check",
                class: DomainClass::Check,
                run: pass_borrow_check,
            },
            DomainPassSpec {
                name: "deny-cap-check",
                class: DomainClass::Check,
                run: pass_deny_cap_check,
            },
            DomainPassSpec {
                name: "comptime-eval",
                class: DomainClass::Transform,
                run: pass_comptime_eval,
            },
            DomainPassSpec {
                name: "dispatch-coherence",
                class: DomainClass::Check,
                run: pass_dispatch_coherence,
            },
            DomainPassSpec {
                name: "platform-boundary-check",
                class: DomainClass::Check,
                run: pass_platform_boundary_check,
            },
            DomainPassSpec {
                name: "generational-ref",
                class: DomainClass::Transform,
                run: pass_generational_ref,
            },
            DomainPassSpec {
                name: "opaque-refine",
                class: DomainClass::Check,
                run: pass_opaque_refine,
            },
            DomainPassSpec {
                name: "component-export",
                class: DomainClass::Artifact,
                run: pass_component_export,
            },
        ],
        emitters: &[DomainEmitterSpec {
            name: "wit",
            emit: emit_wit,
        }],
    };

    // -----------------------------------------------------------------------
    // Scoping helpers
    // -----------------------------------------------------------------------

    fn binders(t: &Term) -> (Vec<&str>, usize) {
        match t.kind {
            TermKind::Let => {
                if let Some(b) = t.binds.first() {
                    return (vec![b.name.as_str()], 1);
                }
            }
            TermKind::Lam | TermKind::NewRegion | TermKind::Borrow | TermKind::Handle => {
                return (t.binds.iter().map(|b| b.name.as_str()).collect(), 0);
            }
            _ => {}
        }
        (Vec::new(), 0)
    }

    fn walk_scoped(d: &Decl, visit: &mut impl FnMut(&Term, &BTreeMap<String, usize>)) {
        let mut scope: BTreeMap<String, usize> = BTreeMap::new();
        for p in &d.params {
            if !p.name.is_empty() {
                *scope.entry(p.name.clone()).or_insert(0) += 1;
            }
        }
        fn bind(scope: &mut BTreeMap<String, usize>, names: &[&str]) {
            for &n in names {
                if !n.is_empty() {
                    *scope.entry(n.to_string()).or_insert(0) += 1;
                }
            }
        }
        fn unbind(scope: &mut BTreeMap<String, usize>, names: &[&str]) {
            for &n in names {
                if n.is_empty() {
                    continue;
                }
                if let Some(cnt) = scope.get_mut(n) {
                    if *cnt <= 1 {
                        scope.remove(n);
                    } else {
                        *cnt -= 1;
                    }
                }
            }
        }
        fn go(
            t: &Term,
            scope: &mut BTreeMap<String, usize>,
            visit: &mut impl FnMut(&Term, &BTreeMap<String, usize>),
        ) {
            visit(t, scope);
            let (names, from) = binders(t);
            for (i, a) in t.args.iter().enumerate() {
                if i == from {
                    bind(scope, &names);
                }
                go(a, scope, visit);
            }
            if from < t.args.len() {
                unbind(scope, &names);
            }
            for c in &t.cases {
                let mut pv = Vec::new();
                pattern_vars(c.pattern.as_ref(), &mut pv);
                let refs: Vec<&str> = pv.iter().map(String::as_str).collect();
                bind(scope, &refs);
                if let Some(body) = c.body.as_deref() {
                    go(body, scope, visit);
                }
                unbind(scope, &refs);
            }
        }
        if let Some(body) = d.body.as_deref() {
            go(body, &mut scope, visit);
        }
    }

    // -----------------------------------------------------------------------
    // 1. Borrow check (`borrow-check`)
    // -----------------------------------------------------------------------

    fn mentions_con(t: Option<&Term>, name: &str) -> bool {
        let Some(t) = t else {
            return false;
        };
        if t.kind == TermKind::Con && t.name == name {
            return true;
        }
        for a in &t.args {
            if mentions_con(Some(a), name) {
                return true;
            }
        }
        for b in &t.binds {
            if mentions_con(b.ty.as_deref(), name) {
                return true;
            }
        }
        false
    }

    fn count_free(t: &Term, name: &str) -> usize {
        if t.kind == TermKind::Var {
            return usize::from(t.name == name);
        }
        let (names, from) = binders(t);
        let mut n = 0usize;
        for (i, a) in t.args.iter().enumerate() {
            if i >= from && names.contains(&name) {
                continue;
            }
            n += count_free(a, name);
        }
        for c in &t.cases {
            let mut pv = Vec::new();
            pattern_vars(c.pattern.as_ref(), &mut pv);
            if !pv.iter().any(|x| x == name)
                && let Some(body) = c.body.as_deref()
            {
                n += count_free(body, name);
            }
        }
        n
    }

    fn pass_borrow_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut borrows = Vec::new();
        for d in &view.data.decls {
            let mut err: Option<DomainError> = None;
            walk_scoped(d, &mut |t, scope| {
                if t.kind != TermKind::Borrow || err.is_some() {
                    return;
                }
                if t.binds.is_empty() || t.args.len() != 1 {
                    err = Some(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        t.span,
                        format!("{}: malformed borrow", d.name),
                    )));
                    return;
                }
                let owner = &t.binds[0];
                if scope.get(&owner.name).copied().unwrap_or(0) == 0 {
                    err = Some(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        t.span,
                        format!(
                            "{}: borrow of {}, which is not bound where the borrow starts",
                            d.name, owner.name
                        ),
                    )));
                    return;
                }
                if mentions_con(t.ty.as_deref(), "View") {
                    let ty_str = t
                        .ty
                        .as_deref()
                        .map_or_else(String::new, ToString::to_string);
                    err = Some(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        t.span,
                        format!(
                            "{}: the view of {} escapes its borrow through the type {ty_str}",
                            d.name, owner.name
                        ),
                    )));
                    return;
                }
                let owner_type = owner
                    .ty
                    .as_deref()
                    .and_then(|ty| ty.args.first())
                    .map_or_else(String::new, ToString::to_string);
                let uses = count_free(&t.args[0], &owner.name);
                borrows.push(cbor_map([
                    ("Decl", CborValue::Text(d.name.clone())),
                    ("Owner", CborValue::Text(owner.name.clone())),
                    ("OwnerType", CborValue::Text(owner_type)),
                    ("Uses", CborValue::Uint(uses as u64)),
                ]));
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        if borrows.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(borrows))))
    }

    // -----------------------------------------------------------------------
    // 2. Pony reference capabilities (`deny-cap-check`)
    // -----------------------------------------------------------------------

    fn uses_at(t: &Term, name: &str, k: usize) -> (usize, Span, bool) {
        let seq = |mut acc: usize, xs: &[&Term], at: &mut Span, found: &mut bool| -> usize {
            for &x in xs {
                let target = k.saturating_sub(acc);
                let (m, sp, ok) = uses_at(x, name, target);
                if !*found && ok && k > acc {
                    *at = sp;
                    *found = true;
                }
                acc += m;
            }
            acc
        };
        let alt = |acc: usize, xs: &[&Term], at: &mut Span, found: &mut bool| -> usize {
            let mut best = 0usize;
            for &x in xs {
                let target = k.saturating_sub(acc);
                let (m, sp, ok) = uses_at(x, name, target);
                if !*found && ok && k > acc {
                    *at = sp;
                    *found = true;
                }
                best = best.max(m);
            }
            acc + best
        };

        let mut at = Span::ZERO;
        let mut found = false;
        match t.kind {
            TermKind::Var => {
                if t.name == name {
                    return (1, t.span, k == 1);
                }
                return (0, Span::ZERO, false);
            }
            TermKind::If if t.args.len() == 3 => {
                let cond = [&t.args[0]];
                let branches = [&t.args[1], &t.args[2]];
                let base = seq(0, &cond, &mut at, &mut found);
                let n = alt(base, &branches, &mut at, &mut found);
                return (n, at, found);
            }
            TermKind::Match => {
                let scrut: Vec<&Term> = t.args.iter().collect();
                let mut arms = Vec::new();
                for c in &t.cases {
                    let mut pv = Vec::new();
                    pattern_vars(c.pattern.as_ref(), &mut pv);
                    if !pv.iter().any(|x| x == name)
                        && let Some(body) = c.body.as_deref()
                    {
                        arms.push(body);
                    }
                }
                let base = seq(0, &scrut, &mut at, &mut found);
                let n = alt(base, &arms, &mut at, &mut found);
                return (n, at, found);
            }
            _ => {}
        }

        let (names, from) = binders(t);
        let xs: Vec<&Term> = t
            .args
            .iter()
            .enumerate()
            .filter_map(|(i, a)| (!(i >= from && names.contains(&name))).then_some(a))
            .collect();
        let n = seq(0, &xs, &mut at, &mut found);
        (n, at, found)
    }

    fn cap_mode(t: Option<&Term>) -> Option<&'static str> {
        let mut cur = t?;
        while cur.kind == TermKind::Refine && !cur.args.is_empty() {
            cur = &cur.args[0];
        }
        if cur.kind == TermKind::Computation && !cur.args.is_empty() {
            cur = &cur.args[0];
        }
        if cur.kind != TermKind::Con {
            return None;
        }
        match cur.name.strip_prefix(REFCAP)? {
            "Iso" => Some("Iso"),
            "Val" => Some("Val"),
            "Box" => Some("Box"),
            "Ref" => Some("Ref"),
            "Tag" => Some("Tag"),
            _ => None,
        }
    }

    fn unsendable(t: Option<&Term>) -> Option<&'static str> {
        let t = t?;
        if t.kind == TermKind::Con {
            match cap_mode(Some(t)) {
                Some("Ref") => return Some("Ref"),
                Some("Box") => return Some("Box"),
                Some("Tag") => return None,
                _ => {}
            }
            match t.name.as_str() {
                "View" => return Some("View"),
                "Region" => return Some("Region"),
                "Shared" => return Some("Shared"),
                _ => {}
            }
        }
        for a in &t.args {
            if let Some(bad) = unsendable(Some(a)) {
                return Some(bad);
            }
        }
        for b in &t.binds {
            if let Some(bad) = unsendable(b.ty.as_deref()) {
                return Some(bad);
            }
        }
        None
    }

    fn mentions_mode(t: &Term, mode_name: &str) -> bool {
        let mut found = false;
        walk_term(t, &mut |x| {
            if cap_mode(Some(x)) == Some(mode_name) {
                found = true;
            }
        });
        found
    }

    fn effect_of_label(label: &str) -> &str {
        let s = match label.rfind('.') {
            Some(i) => &label[..i],
            None => label,
        };
        match s.find('<') {
            Some(i) => &s[..i],
            None => s,
        }
    }

    fn pass_deny_cap_check(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut actors: BTreeSet<&str> = BTreeSet::new();
        for d in &view.data.decls {
            if d.has_attr("actor") {
                actors.insert(d.name.as_str());
            }
        }
        let mut caps: Vec<CborValue> = Vec::new();

        let check_binder = |d: &Decl,
                            name: &str,
                            ty: Option<&Term>,
                            body: &Term,
                            span: Span,
                            caps: &mut Vec<CborValue>|
         -> Result<(), DomainError> {
            let Some(m) = cap_mode(ty) else {
                return Ok(());
            };
            match m {
                "Iso" => {
                    let (n, at, _) = uses_at(body, name, 2);
                    if n > 1 {
                        return Err(DomainError::Diagnostic(diagnostic(
                            DIAG_CODE,
                            at,
                            format!(
                                "{}: {name} is iso, but a path uses it {n} times (an iso is transferred, never aliased)",
                                d.name
                            ),
                        )));
                    }
                }
                "Val" => {
                    let mut inner = ty.unwrap();
                    while inner.kind == TermKind::Refine && !inner.args.is_empty() {
                        inner = &inner.args[0];
                    }
                    for a in &inner.args {
                        let bad = unsendable(Some(a)).or_else(|| {
                            (cap_mode(Some(a)) == Some("Iso") || mentions_mode(a, "Iso"))
                                .then_some("Iso")
                        });
                        if let Some(bad) = bad {
                            return Err(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                span,
                                format!("{}: {name} is val (deeply immutable) but holds {bad}", d.name),
                            )));
                        }
                    }
                }
                "Box" | "Ref" | "Tag" => {}
                _ => {}
            }
            caps.push(cbor_map([
                ("Decl", CborValue::Text(d.name.clone())),
                ("Name", CborValue::Text(name.to_string())),
                ("Mode", CborValue::Text(m.to_string())),
            ]));
            Ok(())
        };

        for d in &view.data.decls {
            if d.name.starts_with(REFCAP) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            for p in &d.params {
                check_binder(d, &p.name, p.ty.as_deref(), body, p.span, &mut caps)?;
            }
            let mut err: Option<DomainError> = None;
            walk_term(body, &mut |t| {
                if err.is_some() {
                    return;
                }
                match t.kind {
                    TermKind::Let if !t.binds.is_empty() && t.args.len() == 2 => {
                        if let Err(e) = check_binder(
                            d,
                            &t.binds[0].name,
                            t.binds[0].ty.as_deref(),
                            &t.args[1],
                            t.span,
                            &mut caps,
                        ) {
                            err = Some(e);
                        }
                    }
                    TermKind::Lam if !t.args.is_empty() => {
                        for b in &t.binds {
                            if let Err(e) = check_binder(
                                d,
                                &b.name,
                                b.ty.as_deref(),
                                &t.args[0],
                                t.span,
                                &mut caps,
                            ) {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    TermKind::Perform => {
                        let eff = effect_of_label(&t.name);
                        if actors.contains(eff) {
                            for a in &t.args {
                                if let Some(bad) = unsendable(a.ty.as_deref()) {
                                    err = Some(DomainError::Diagnostic(diagnostic(
                                        DIAG_CODE,
                                        a.span,
                                        format!(
                                            "{}: message {} to actor {eff} carries {bad} (a mutable or borrowed alias)",
                                            d.name, t.name
                                        ),
                                    )));
                                    break;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }

        for d in &view.data.decls {
            if !actors.contains(d.name.as_str()) {
                continue;
            }
            for op in &d.ops {
                let mut ty = op.ty.as_deref();
                while let Some(t) = ty {
                    if t.kind != TermKind::Pi || t.args.is_empty() {
                        break;
                    }
                    for b in &t.binds {
                        if let Some(bad) = unsendable(b.ty.as_deref()) {
                            return Err(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                op.span,
                                format!(
                                    "{}: message {} takes {bad} (a mutable or borrowed alias)",
                                    d.name, op.name
                                ),
                            )));
                        }
                    }
                    ty = t.args.first();
                }
            }
        }

        if caps.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(caps))))
    }

    // -----------------------------------------------------------------------
    // 3. Compile-time evaluation (`comptime-eval`)
    // -----------------------------------------------------------------------

    fn pass_comptime_eval(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut staged: BTreeSet<String> = BTreeSet::new();
        for d in &view.data.decls {
            if !d.has_attr("comptime") {
                continue;
            }
            if d.kind != "fn" || !d.has_modifier("total") || !d.effect.is_empty() {
                return Err(DomainError::Diagnostic(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!(
                        "{}: a @[comptime] function must be total and effect-free (the sandbox has no effects)",
                        d.name
                    ),
                )));
            }
            staged.insert(d.name.clone());
        }
        if staged.is_empty() {
            return Ok(None);
        }

        let mut out = (*view.data).clone();
        let mut folded: Vec<CborValue> = Vec::new();
        for d in &mut out.decls {
            if staged.contains(&d.name) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let new_body = fold_comptime_term(view, &d.name, body, &staged, &mut folded)?;
            d.body = Some(Box::new(new_body));
        }
        Ok(Some(DomainOutcome::transform(
            CborValue::Array(folded),
            out,
        )))
    }

    fn fold_comptime_term(
        view: &DomainView,
        decl_name: &str,
        t: &Term,
        staged: &BTreeSet<String>,
        folded: &mut Vec<CborValue>,
    ) -> Result<Term, DomainError> {
        let mut cur = t.clone();
        for a in &mut cur.args {
            *a = fold_comptime_term(view, decl_name, a, staged, folded)?;
        }
        for c in &mut cur.cases {
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(fold_comptime_term(
                    view, decl_name, body, staged, folded,
                )?));
            }
        }
        if cur.kind == TermKind::App {
            let (head, args) = term_head(&cur);
            if staged.contains(head) {
                let all_closed = args.iter().all(|a| a.is_type() || view.eval(a).is_some());
                if all_closed {
                    let Some(val) = view.eval(&cur) else {
                        return Err(DomainError::Diagnostic(diagnostic(
                            DIAG_CODE,
                            cur.span,
                            format!("{decl_name}: comptime call {cur} traps or does not finish"),
                        )));
                    };
                    let mut lit = match val.kind {
                        ValueKind::Int => Term {
                            kind: TermKind::Lit,
                            name: "int".to_string(),
                            text: val.int.to_string(),
                            value: val.int as u64,
                            span: cur.span,
                            ..Term::default()
                        },
                        ValueKind::Nat => Term {
                            kind: TermKind::Lit,
                            name: "nat".to_string(),
                            text: val.int.to_string(),
                            value: val.int as u64,
                            span: cur.span,
                            ..Term::default()
                        },
                        ValueKind::Bool => Term {
                            kind: TermKind::Lit,
                            name: "bool".to_string(),
                            text: if val.bool_val { "true" } else { "false" }.to_string(),
                            value: u64::from(val.bool_val),
                            span: cur.span,
                            ..Term::default()
                        },
                        other => {
                            return Err(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                cur.span,
                                format!(
                                    "{decl_name}: comptime call {cur} yields a {other}; a staged value is an Int, Nat or Bool"
                                ),
                            )));
                        }
                    };
                    lit.ty = cur.ty.clone();
                    let call_str = cur.to_string();
                    let val_str = val.to_string();
                    let key_input = format!("{call_str}={val_str}");
                    let build_key = Hash::bytes(key_input.as_bytes()).to_string();
                    folded.push(cbor_map([
                        ("Decl", CborValue::Text(decl_name.to_string())),
                        ("Call", CborValue::Text(call_str)),
                        ("Value", CborValue::Text(val_str)),
                        ("BuildKey", CborValue::Text(build_key)),
                    ]));
                    return Ok(lit);
                }
            }
        }
        Ok(cur)
    }

    // -----------------------------------------------------------------------
    // 4. Multimethod dispatch coherence (`dispatch-coherence`)
    // -----------------------------------------------------------------------

    #[derive(Clone)]
    struct TNode {
        head: String,
        is_var: bool,
        args: Vec<TNode>,
    }

    fn to_tnode(t: Option<&Term>, side: &str, params: &[Binding]) -> TNode {
        let Some(t) = t else {
            return TNode {
                head: "?".to_string(),
                is_var: false,
                args: Vec::new(),
            };
        };
        if t.kind == TermKind::Var && params.iter().any(|p| p.name == t.name) {
            return TNode {
                head: format!("{side}{}", t.name),
                is_var: true,
                args: Vec::new(),
            };
        }
        TNode {
            head: format!("{:?}:{}:{}", t.kind, t.name, t.text),
            is_var: false,
            args: t
                .args
                .iter()
                .map(|a| to_tnode(Some(a), side, params))
                .collect(),
        }
    }

    fn resolve_tnode<'a>(mut n: &'a TNode, sub: &'a BTreeMap<String, TNode>) -> &'a TNode {
        while n.is_var {
            let Some(next) = sub.get(&n.head) else {
                break;
            };
            n = next;
        }
        n
    }

    fn occurs_tnode(v: &str, n: &TNode, sub: &BTreeMap<String, TNode>) -> bool {
        let n = resolve_tnode(n, sub);
        if n.is_var {
            return n.head == v;
        }
        n.args.iter().any(|a| occurs_tnode(v, a, sub))
    }

    fn unify_tnodes(x: &TNode, y: &TNode, sub: &mut BTreeMap<String, TNode>) -> bool {
        let x = resolve_tnode(x, sub).clone();
        let y = resolve_tnode(y, sub).clone();
        if x.is_var && y.is_var && x.head == y.head {
            return true;
        }
        if x.is_var {
            if occurs_tnode(&x.head, &y, sub) {
                return false;
            }
            sub.insert(x.head, y);
            return true;
        }
        if y.is_var {
            return unify_tnodes(&y, &x, sub);
        }
        if x.head != y.head || x.args.len() != y.args.len() {
            return false;
        }
        for (a, b) in x.args.iter().zip(y.args.iter()) {
            if !unify_tnodes(a, b, sub) {
                return false;
            }
        }
        true
    }

    fn unifiable_instances(a: &Decl, b: &Decl) -> bool {
        let na = to_tnode(a.result.as_deref(), "a:", &a.params);
        let nb = to_tnode(b.result.as_deref(), "b:", &b.params);
        let mut sub = BTreeMap::new();
        unify_tnodes(&na, &nb, &mut sub)
    }

    fn pass_dispatch_coherence(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut by_class: BTreeMap<&str, Vec<&Decl>> = BTreeMap::new();
        for d in &view.data.decls {
            if d.kind == "fn"
                && d.has_modifier("instance")
                && let Some(res) = d.result.as_deref()
                && res.kind == TermKind::Con
            {
                by_class.entry(res.name.as_str()).or_default().push(d);
            }
        }
        if by_class.is_empty() {
            return Ok(None);
        }
        let mut out_entries = Vec::new();
        for (class, insts) in by_class {
            for (j, b) in insts.iter().enumerate() {
                for a in &insts[..j] {
                    if unifiable_instances(a, b) {
                        let res = b
                            .result
                            .as_deref()
                            .map_or_else(String::new, ToString::to_string);
                        return Err(DomainError::Diagnostic(diagnostic(
                            DIAG_CODE,
                            b.span,
                            format!(
                                "instance {} overlaps instance {} of {class}: both provide {res}",
                                b.name, a.name
                            ),
                        )));
                    }
                }
            }
            let mut inst_arr = Vec::new();
            for d in insts {
                let mut methods = Vec::new();
                if let Some(body) = d.body.as_deref() {
                    let (_, args) = term_head(body);
                    for a in args {
                        if a.kind == TermKind::Var
                            && let Some(m) = view.decl(&a.name)
                            && m.kind == "fn"
                        {
                            methods.push((
                                CborValue::Text(m.name.clone()),
                                CborValue::Text(format!("{} {}", m.effect, m.grade)),
                            ));
                        }
                    }
                }
                let head = d
                    .result
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                inst_arr.push(cbor_map([
                    ("Name", CborValue::Text(d.name.clone())),
                    ("Class", CborValue::Text(class.to_string())),
                    ("Head", CborValue::Text(head)),
                    ("Methods", CborValue::Map(methods)),
                ]));
            }
            out_entries.push((CborValue::Text(class.to_string()), CborValue::Array(inst_arr)));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Map(out_entries))))
    }

    // -----------------------------------------------------------------------
    // 5. Platform boundary check (`platform-boundary-check`)
    // -----------------------------------------------------------------------

    fn allowed_by(label: &str, platform: &[String]) -> bool {
        let base = effect_of_label(label);
        platform.iter().any(|p| {
            p == label
                || p == base
                || label
                    .strip_prefix(p.as_str())
                    .is_some_and(|rest| rest.starts_with('<'))
        })
    }

    fn pass_platform_boundary_check(
        view: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let mut out = Vec::new();
        for d in &view.data.decls {
            let Some(platform) = d.attr_args("platform") else {
                continue;
            };
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let mut err: Option<DomainError> = None;
            let mut used = BTreeSet::new();
            walk_term(body, &mut |t| {
                if err.is_some() {
                    return;
                }
                match t.kind {
                    TermKind::Perform => {
                        used.insert(t.name.clone());
                        if !allowed_by(&t.name, &platform) {
                            err = Some(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                t.span,
                                format!(
                                    "{}: operation {} is not provided by platform {}",
                                    d.name,
                                    t.name,
                                    platform.join(", ")
                                ),
                            )));
                        }
                    }
                    TermKind::Var => {
                        if let Some(callee) = view.decl(&t.name)
                            && callee.name != d.name
                        {
                            for l in &callee.effect.labels {
                                used.insert(l.clone());
                                if !allowed_by(l, &platform) {
                                    err = Some(DomainError::Diagnostic(diagnostic(
                                        DIAG_CODE,
                                        t.span,
                                        format!(
                                            "{}: calling {} performs {l}, which platform {} does not provide",
                                            d.name,
                                            t.name,
                                            platform.join(", ")
                                        ),
                                    )));
                                    break;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
            for l in &d.effect.labels {
                if !allowed_by(l, &platform) {
                    return Err(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!(
                            "{}: its effect row has {l}, which platform {} does not provide",
                            d.name,
                            platform.join(", ")
                        ),
                    )));
                }
            }
            let used_vec: Vec<String> = used.into_iter().collect();
            out.push(cbor_map([
                ("Decl", CborValue::Text(d.name.clone())),
                ("Platform", cbor_str_array(&platform)),
                ("Used", cbor_str_array(&used_vec)),
            ]));
        }
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(out))))
    }

    // -----------------------------------------------------------------------
    // 6. Generational references (`generational-ref`)
    // -----------------------------------------------------------------------

    fn is_var_named(t: &Term, name: &str) -> bool {
        t.kind == TermKind::Var && t.name == name
    }

    fn gen_runtime_args<'a>(head: &str, args: &'a [Term]) -> &'a [Term] {
        if head == GEN_GET_FN && !args.is_empty() {
            &args[1..]
        } else {
            args
        }
    }

    fn check_monotone_free(view: &DomainView) -> Result<(), DomainError> {
        let Some(free) = view.decl(GEN_FREE_FN) else {
            return Ok(());
        };
        let bad = || {
            DomainError::Diagnostic(diagnostic(
                DIAG_CODE,
                free.span,
                format!(
                    "{GEN_FREE_FN} does not add one to the slot's generation with checked arithmetic: generations could go back"
                ),
            ))
        };
        if free.params.len() != 2 {
            return Err(bad());
        }
        let (g, s) = (free.params[0].name.as_str(), free.params[1].name.as_str());
        let Some(body) = free.body.as_deref() else {
            return Err(bad());
        };
        let Some((name, args)) = array_call(body) else {
            return Err(bad());
        };
        if name != "array_set"
            || args.len() != 3
            || !is_var_named(&args[0], g)
            || !is_var_named(&args[1], s)
        {
            return Err(bad());
        }
        let inc = &args[2];
        if inc.kind != TermKind::Prim
            || inc.name != "+"
            || inc.args.len() != 2
            || inc.args[1].kind != TermKind::Lit
            || inc.args[1].value != 1
        {
            return Err(bad());
        }
        let Some((gname, gargs)) = array_call(&inc.args[0]) else {
            return Err(bad());
        };
        if gname != "array_get"
            || gargs.len() != 2
            || !is_var_named(&gargs[0], g)
            || !is_var_named(&gargs[1], s)
        {
            return Err(bad());
        }
        Ok(())
    }

    fn check_no_table_writes(d: &Decl) -> Result<(), DomainError> {
        let Some(body) = d.body.as_deref() else {
            return Ok(());
        };
        let mut tables = BTreeSet::new();
        walk_term(body, &mut |t| {
            let (head, args) = term_head(t);
            if matches!(head, GEN_REF_FN | GEN_GET_FN | GEN_FREE_FN | GEN_LIVE_FN) {
                let vals = gen_runtime_args(head, args);
                if let Some(first) = vals.first()
                    && first.kind == TermKind::Var
                {
                    tables.insert(first.name.clone());
                }
            }
        });
        let mut err: Option<DomainError> = None;
        walk_term(body, &mut |t| {
            if err.is_some() {
                return;
            }
            if let Some((name, args)) = array_call(t)
                && let Some(first) = args.first()
                && first.kind == TermKind::Var
                && tables.contains(&first.name)
                && matches!(
                    name,
                    "array_set"
                        | ARRAY_SET_UNCHECKED
                        | ARRAY_SET_IN_PLACE
                        | ARRAY_SET_IN_PLACE_UNCHECKED
                )
            {
                err = Some(DomainError::Diagnostic(diagnostic(
                    DIAG_CODE,
                    t.span,
                    format!(
                        "{}: {name} writes generation table {} outside {GEN_FREE_FN}: a generation could go back and a stale reference pass its check",
                        d.name, first.name
                    ),
                )));
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(())
    }

    struct ReadTemplate<'a> {
        read: &'a Term,
        params: &'a [Binding],
    }

    impl<'a> ReadTemplate<'a> {
        fn instantiate(&self, args: &[Term], span: Span) -> Term {
            let mut sub: BTreeMap<&str, &Term> = BTreeMap::new();
            for (p, a) in self.params.iter().zip(args.iter()) {
                sub.insert(p.name.as_str(), a);
            }
            subst_deep(self.read, &sub, span)
        }
    }

    fn subst_deep(t: &Term, sub: &BTreeMap<&str, &Term>, span: Span) -> Term {
        if t.kind == TermKind::Var
            && let Some(&rep) = sub.get(t.name.as_str())
        {
            return rep.clone();
        }
        let mut out = t.clone();
        out.span = span;
        if let Some(ty) = out.ty.as_deref() {
            out.ty = Some(Box::new(subst_deep(ty, sub, span)));
        }
        for a in &mut out.args {
            *a = subst_deep(a, sub, span);
        }
        for b in &mut out.binds {
            b.span = span;
            if let Some(ty) = b.ty.as_deref() {
                b.ty = Some(Box::new(subst_deep(ty, sub, span)));
            }
        }
        for c in &mut out.cases {
            c.span = span;
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(subst_deep(body, sub, span)));
            }
        }
        out
    }

    fn extract_fresh_read(get: &Decl) -> Option<ReadTemplate<'_>> {
        let body = get.body.as_deref()?;
        let (head, args) = term_head(body);
        if head != "generation_check" {
            return None;
        }
        let values = if !builtin_stripped(head, args.len()) && !args.is_empty() {
            &args[1..]
        } else {
            args
        };
        if values.len() != 3 || get.params.len() != 4 {
            return None;
        }
        Some(ReadTemplate {
            read: &values[2],
            params: &get.params,
        })
    }

    fn shadow_gen_env(env: &BTreeMap<String, String>, name: &str) -> BTreeMap<String, String> {
        env.iter()
            .filter(|(r, g)| r.as_str() != name && g.as_str() != name)
            .map(|(r, g)| (r.clone(), g.clone()))
            .collect()
    }

    fn elide_gen_checks(
        t: &Term,
        env: &BTreeMap<String, String>,
        fresh: &ReadTemplate<'_>,
        checked: &mut usize,
        proved: &mut usize,
    ) -> Term {
        if t.kind == TermKind::Let && t.binds.len() == 1 && t.args.len() == 2 {
            let name = t.binds[0].name.as_str();
            let value = elide_gen_checks(&t.args[0], env, fresh, checked, proved);
            let mut inner = shadow_gen_env(env, name);
            let (head, args) = term_head(&t.args[0]);
            if head == GEN_REF_FN {
                let vals = gen_runtime_args(head, args);
                if vals.len() == 2 && vals[0].kind == TermKind::Var && vals[0].name != name {
                    inner.insert(name.to_string(), vals[0].name.clone());
                }
            }
            let mut out = t.clone();
            out.args = vec![
                value,
                elide_gen_checks(&t.args[1], &inner, fresh, checked, proved),
            ];
            return out;
        }

        if t.kind == TermKind::App {
            let (head, args) = term_head(t);
            if head == GEN_GET_FN {
                let vals = gen_runtime_args(head, args);
                if vals.len() == 3
                    && vals[0].kind == TermKind::Var
                    && vals[2].kind == TermKind::Var
                    && env.get(&vals[2].name).map(String::as_str) == Some(vals[0].name.as_str())
                {
                    *proved += 1;
                    return fresh.instantiate(args, t.span);
                }
                *checked += 1;
            }
        }

        let mut inner = env.clone();
        for b in &t.binds {
            inner = shadow_gen_env(&inner, &b.name);
        }
        let mut out = t.clone();
        for a in &mut out.args {
            *a = elide_gen_checks(a, &inner, fresh, checked, proved);
        }
        for c in &mut out.cases {
            let mut cenv = inner.clone();
            let mut pv = Vec::new();
            pattern_vars(c.pattern.as_ref(), &mut pv);
            for x in pv {
                cenv = shadow_gen_env(&cenv, &x);
            }
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(elide_gen_checks(
                    body, &cenv, fresh, checked, proved,
                )));
            }
        }
        out
    }

    fn pass_generational_ref(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let Some(get) = view.decl(GEN_GET_FN) else {
            return Ok(None);
        };
        check_monotone_free(view)?;
        let Some(fresh) = extract_fresh_read(get) else {
            return Err(DomainError::Diagnostic(diagnostic(
                DIAG_CODE,
                get.span,
                format!("{GEN_GET_FN} is not the generation-checked read of std::genref"),
            )));
        };

        let mut out = (*view.data).clone();
        let mut report = Vec::new();
        for d in &mut out.decls {
            if d.kind != "fn" || d.name.starts_with(GEN_MODULE) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            check_no_table_writes(d)?;
            let mut checked = 0usize;
            let mut proved = 0usize;
            let rewritten = elide_gen_checks(body, &BTreeMap::new(), &fresh, &mut checked, &mut proved);
            d.body = Some(Box::new(rewritten));
            if checked + proved > 0 {
                report.push(cbor_map([
                    ("Decl", CborValue::Text(d.name.clone())),
                    ("Checked", CborValue::Uint(checked as u64)),
                    ("Proved", CborValue::Uint(proved as u64)),
                ]));
            }
        }

        Ok(Some(DomainOutcome::transform(
            CborValue::Array(report),
            out,
        )))
    }

    // -----------------------------------------------------------------------
    // 7. Opaque refinements (`opaque-refine`)
    // -----------------------------------------------------------------------

    fn projection_of(p: &Decl, d: &Decl) -> bool {
        let explicit: Vec<&Binding> = p.params.iter().filter(|b| b.mult != Mult::Erased).collect();
        explicit.len() == 1
            && explicit[0]
                .ty
                .as_deref()
                .is_some_and(|ty| ty.kind == TermKind::Con && ty.name == d.name)
            && p.body
                .as_deref()
                .is_some_and(|b| b.kind == TermKind::Match)
    }

    fn pass_opaque_refine(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut out = Vec::new();
        for d in &view.data.decls {
            let Some(iface) = d.attr_args("opaque") else {
                continue;
            };
            let mut hidden = BTreeSet::new();
            let mut preds = Vec::new();
            for c in &d.ctors {
                hidden.insert(c.name.clone());
                preds.push(
                    c.ty.as_deref()
                        .map_or_else(String::new, ToString::to_string),
                );
            }
            let mut inside = BTreeSet::new();
            for f in &iface {
                if view.decl(f).is_none() {
                    return Err(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        d.span,
                        format!("{}: interface function {f} is not declared", d.name),
                    )));
                }
                inside.insert(f.clone());
            }
            let prefix = format!("{}.", d.name);
            for p in &view.data.decls {
                if p.kind == "fn"
                    && p.name.starts_with(&prefix)
                    && p.has_modifier("total")
                    && projection_of(p, d)
                {
                    hidden.insert(p.name.clone());
                    inside.insert(p.name.clone());
                }
            }
            for c in &view.data.decls {
                if inside.contains(&c.name) {
                    continue;
                }
                let Some(body) = c.body.as_deref() else {
                    continue;
                };
                let mut err: Option<DomainError> = None;
                walk_term(body, &mut |t| {
                    if err.is_some() {
                        return;
                    }
                    if t.kind == TermKind::Var && hidden.contains(&t.name) {
                        err = Some(DomainError::Diagnostic(diagnostic(
                            DIAG_CODE,
                            t.span,
                            format!(
                                "{} uses {} of opaque {}; its interface is {}",
                                c.name,
                                t.name,
                                d.name,
                                iface.join(", ")
                            ),
                        )));
                        return;
                    }
                    for cs in &t.cases {
                        if let Some(pat) = &cs.pattern
                            && pat.kind == PatternKind::Ctor
                            && hidden.contains(&pat.name)
                        {
                            err = Some(DomainError::Diagnostic(diagnostic(
                                DIAG_CODE,
                                cs.span,
                                format!(
                                    "{} matches on opaque {}; its interface is {}",
                                    c.name,
                                    d.name,
                                    iface.join(", ")
                                ),
                            )));
                            break;
                        }
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
            preds.sort();
            let digest = Hash::bytes(preds.join("\n").as_bytes()).to_string();
            out.push(cbor_map([
                ("Type", CborValue::Text(d.name.clone())),
                ("Interface", cbor_str_array(&iface)),
                ("Digest", CborValue::Text(digest)),
            ]));
        }
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(out))))
    }

    // -----------------------------------------------------------------------
    // 8. Component export & WIT (`component-export`, `wit` emitter)
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct WitParam {
        name: String,
        ty: String,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Export {
        name: String,
        params: Vec<WitParam>,
        result: String,
        core: Vec<String>,
        results: Vec<String>,
    }

    fn wit_type(t: Option<&Term>) -> Option<&'static str> {
        let mut cur = t?;
        while cur.kind == TermKind::Refine && !cur.args.is_empty() {
            cur = &cur.args[0];
        }
        if cur.kind == TermKind::Computation && !cur.args.is_empty() {
            cur = &cur.args[0];
        }
        if cur.kind != TermKind::Con || !cur.args.is_empty() {
            return None;
        }
        match cur.name.as_str() {
            "Unit" => Some(""),
            "Int" => Some("s64"),
            "Nat" => Some("u64"),
            "Bool" => Some("bool"),
            "String" => Some("string"),
            "Float" => Some("f64"),
            _ => None,
        }
    }

    fn flat_wit(ty: &str) -> Option<&'static [&'static str]> {
        match ty {
            "s64" | "u64" => Some(&["i64"]),
            "bool" => Some(&["i32"]),
            "f64" => Some(&["f64"]),
            "string" => Some(&["i32", "i32"]),
            _ => None,
        }
    }

    fn wit_name(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for (i, ch) in s.chars().enumerate() {
            if ch.is_ascii_uppercase() {
                if i > 0 {
                    out.push('-');
                }
                out.push(ch.to_ascii_lowercase());
            } else if ch == '_' {
                out.push('-');
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn extract_exports(view: &DomainView) -> Result<Vec<Export>, DomainError> {
        let mut out = Vec::new();
        for d in &view.data.decls {
            if !d.has_attr("export") {
                continue;
            }
            let mut e = Export {
                name: wit_name(&d.name),
                params: Vec::new(),
                result: String::new(),
                core: Vec::new(),
                results: Vec::new(),
            };
            for p in &d.params {
                if p.mult == Mult::Erased {
                    return Err(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        p.span,
                        format!("{}: exported functions take no type parameters", d.name),
                    )));
                }
                let Some(w) = wit_type(p.ty.as_deref()).filter(|s| !s.is_empty()) else {
                    let ty_str = p
                        .ty
                        .as_deref()
                        .map_or_else(String::new, ToString::to_string);
                    return Err(DomainError::Diagnostic(diagnostic(
                        DIAG_CODE,
                        p.span,
                        format!(
                            "{}: parameter {} has type {ty_str}, which has no WIT type",
                            d.name, p.name
                        ),
                    )));
                };
                e.params.push(WitParam {
                    name: wit_name(&p.name),
                    ty: w.to_string(),
                });
                if let Some(fl) = flat_wit(w) {
                    e.core.extend(fl.iter().map(|s| (*s).to_string()));
                }
            }
            let Some(w) = wit_type(d.result.as_deref()) else {
                let ty_str = d
                    .result
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                return Err(DomainError::Diagnostic(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: result type {ty_str} has no WIT type", d.name),
                )));
            };
            e.result = w.to_string();
            if let Some(fl) = flat_wit(w) {
                if fl.len() > 1 {
                    e.core.push("i32".to_string());
                } else {
                    e.results.extend(fl.iter().map(|s| (*s).to_string()));
                }
            }
            out.push(e);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn render_wit(module: &str, exports: &[Export]) -> String {
        let pkg = wit_name(&module.replace("::", "-"));
        let mut b = format!("package hilang:{pkg};\n\ninterface exports {{\n");
        for e in exports {
            let ps: Vec<String> = e
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty))
                .collect();
            b.push_str(&format!("  {}: func({})", e.name, ps.join(", ")));
            if !e.result.is_empty() {
                b.push_str(&format!(" -> {}", e.result));
            }
            b.push_str(";\n");
        }
        b.push_str(&format!("}}\n\nworld {pkg} {{\n  export exports;\n}}\n"));
        b
    }

    fn parse_wit(text: &str) -> Result<Vec<Export>, DomainError> {
        let Some((_, rest)) = text.split_once("interface exports {\n") else {
            return Err(DomainError::Message("wit: no exports interface".to_string()));
        };
        let Some((body, _)) = rest.split_once("\n}") else {
            return Err(DomainError::Message("wit: unterminated interface".to_string()));
        };
        let mut out = Vec::new();
        for raw_line in body.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let trimmed = line.strip_suffix(';').unwrap_or(line);
            let Some((name, after_func)) = trimmed.split_once(": func(") else {
                return Err(DomainError::Message(format!("wit: bad function {line:?}")));
            };
            let Some((params_str, res_str)) = after_func.split_once(')') else {
                return Err(DomainError::Message(format!("wit: bad function {line:?}")));
            };
            let result = res_str
                .trim()
                .strip_prefix("-> ")
                .unwrap_or(res_str.trim())
                .to_string();
            let mut params = Vec::new();
            if !params_str.is_empty() {
                for p in params_str.split(", ") {
                    let Some((pn, pt)) = p.split_once(": ") else {
                        return Err(DomainError::Message(format!("wit: bad parameter {p:?}")));
                    };
                    if flat_wit(pt).is_none() {
                        return Err(DomainError::Message(format!("wit: unknown type {pt:?}")));
                    }
                    params.push(WitParam {
                        name: pn.to_string(),
                        ty: pt.to_string(),
                    });
                }
            }
            out.push(Export {
                name: name.to_string(),
                params,
                result,
                core: Vec::new(),
                results: Vec::new(),
            });
        }
        Ok(out)
    }

    fn same_signatures(a: &[Export], b: &[Export]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.name == y.name && x.result == y.result && x.params == y.params)
    }

    fn render_validated_wit(module: &str, exports: &[Export]) -> Result<String, DomainError> {
        let text = render_wit(module, exports);
        let back = parse_wit(&text)?;
        if !same_signatures(exports, &back) {
            return Err(DomainError::Message(
                "wit: the emitted interface does not read back as the exports".to_string(),
            ));
        }
        Ok(text)
    }

    fn pass_component_export(view: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let exports = extract_exports(view)?;
        if exports.is_empty() {
            return Ok(None);
        }
        let wit = render_validated_wit(&view.module, &exports)?;
        let exports_cbor = CborValue::Array(
            exports
                .iter()
                .map(|e| {
                    let params = CborValue::Array(
                        e.params
                            .iter()
                            .map(|p| {
                                cbor_map([
                                    ("Name", CborValue::Text(p.name.clone())),
                                    ("Type", CborValue::Text(p.ty.clone())),
                                ])
                            })
                            .collect(),
                    );
                    cbor_map([
                        ("Name", CborValue::Text(e.name.clone())),
                        ("Params", params),
                        ("Result", CborValue::Text(e.result.clone())),
                        ("Core", cbor_str_array(&e.core)),
                        ("Results", cbor_str_array(&e.results)),
                    ])
                })
                .collect(),
        );
        let art = cbor_map([("exports", exports_cbor), ("wit", CborValue::Text(wit))]);
        Ok(Some(DomainOutcome::checked(art)))
    }

    fn emit_wit(view: &DomainView) -> Result<Vec<u8>, DomainError> {
        let exports = extract_exports(view)?;
        if exports.is_empty() {
            return Err(DomainError::Message(
                "--emit wit needs an @[export] function".to_string(),
            ));
        }
        Ok(render_validated_wit(&view.module, &exports)?.into_bytes())
    }
}

// ===========================================================================
// Unit & Integration Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use hi_base::Module;
    use hi_hash::Hash;

    use crate::{DomainView, PassContext, PassError, PassStatus, emit_domain, execute_pass};

    fn view_of(m: &Module) -> DomainView {
        DomainView::from_module(hi_kernel::decode_module_data(&m.data).expect("decode"))
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn load_core(rel: &str) -> (String, Module) {
        let path = repo_root().join(rel);
        let src = std::fs::read_to_string(&path).expect("read fixture");
        let bytes = src.as_bytes();
        let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
            .unwrap_or_else(|e| panic!("elaborate {rel}: {e}"));
        hi_kernel::check(&m).unwrap_or_else(|e| panic!("kernel check {rel}: {e}"));
        (src, m)
    }

    fn line_of(src: &str, offset: u32) -> usize {
        src[..(offset as usize).min(src.len())]
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1
    }

    #[test]
    fn reject_all_12_language_core_fixtures() {
        // 1-2: fx / cps-convert (exact message match)
        let (_, m_cap) = load_core("testdata/reject/fx_capture.hi");
        let err = execute_pass(&mut PassContext::new(), "cps-convert", &m_cap)
            .expect_err("fx_capture must fail cps-convert");
        assert!(
            err.to_string().contains(
                "pass cps-convert: core: the continuation of a multishot handler's operation captures the"
            ),
            "unexpected fx_capture error: {err}"
        );
        let err_fx = execute_pass(&mut PassContext::new(), "multishot-grade-check", &m_cap)
            .expect_err("fx_capture must fail multishot-grade-check");
        assert_eq!(err_fx.diagnostic().unwrap().code, "domain-fx");

        let (_, m_unh) = load_core("testdata/reject/fx_unhandled.hi");
        let err = execute_pass(&mut PassContext::new(), "cps-convert", &m_unh)
            .expect_err("fx_unhandled must fail cps-convert");
        assert!(
            err.to_string().contains(
                "pass cps-convert: entry main performs log of effect Log, which no handler handles; native"
            ),
            "unexpected fx_unhandled error: {err}"
        );
        let err_fx = execute_pass(&mut PassContext::new(), "cont-type-check", &m_unh)
            .expect_err("fx_unhandled must fail cont-type-check");
        assert_eq!(err_fx.diagnostic().unwrap().code, "domain-fx");

        // 3-12: attest / lambda + lang (exact diagnostic code, line, message)
        let diag_cases = [
            (
                "testdata/reject/crypto_branch.hi",
                "crypto-verify",
                "domain-attest",
                7,
                "leak: control flow depends on a secret",
            ),
            (
                "testdata/reject/crypto_spec.hi",
                "crypto-verify",
                "domain-attest",
                7,
                "pad has no kernel-proved theorem `pad … = padRef …` stating it computes its reference",
            ),
            (
                "testdata/reject/dp_budget.hi",
                "dp-sensitivity-check",
                "domain-attest",
                13,
                "survey: the releases spend ε = 1200‰, over the budget of 1000‰",
            ),
            (
                "testdata/reject/dp_sensitivity.hi",
                "dp-sensitivity-check",
                "domain-attest",
                13,
                "survey: release sum declares sensitivity 10, but removing record 1 (40) changes it by 40",
            ),
            (
                "testdata/reject/provenance_pin.hi",
                "provenance-verify",
                "domain-attest",
                7,
                "pinned material std::int has digest",
            ),
            (
                "testdata/reject/genref_write.hi",
                "generational-ref",
                "domain-lang",
                9,
                "reset: array_set writes generation table gens outside std::genref::genFree: a generation",
            ),
            (
                "testdata/reject/opaque_ctor.hi",
                "opaque-refine",
                "domain-lang",
                9,
                "client uses Pos.mk of opaque Pos; its interface is mkPos, getPos",
            ),
            (
                "testdata/reject/platform_escape.hi",
                "platform-boundary-check",
                "domain-lang",
                7,
                "sandboxed: operation Clock.now is not provided by platform Console",
            ),
            (
                "testdata/reject/refcap_alias.hi",
                "deny-cap-check",
                "domain-lang",
                10,
                "twice: buf is iso, but a path uses it 2 times (an iso is transferred, never aliased)",
            ),
            (
                "testdata/reject/refcap_send.hi",
                "deny-cap-check",
                "domain-lang",
                8,
                "send: message Worker.job to actor Worker carries Ref (a mutable or borrowed alias)",
            ),
        ];

        for (file, pass, want_code, want_line, want_msg) in diag_cases {
            let (src, m) = load_core(file);
            let err = execute_pass(&mut PassContext::new(), pass, &m)
                .expect_err(&format!("{file} must be rejected by {pass}"));
            match err {
                PassError::DomainDiag { diag, .. } => {
                    assert_eq!(diag.code, want_code, "{file}: wrong code");
                    let got_line = line_of(&src, diag.span.lo);
                    assert_eq!(got_line, want_line, "{file}: wrong line (diag: {diag})");
                    assert!(
                        diag.message.contains(want_msg),
                        "{file}: message {:?} missing {:?}",
                        diag.message,
                        want_msg
                    );
                }
                other => panic!("{file}: expected DomainDiag, got {other}"),
            }
        }
    }

    #[test]
    fn positive_fx_passes_and_wasmfx_emitter() {
        let (_, m) = load_core("testdata/coroutines.hi");
        let mut ctx = PassContext::new();
        for pass in [
            "cont-type-check",
            "resume-linearity",
            "multishot-grade-check",
            "stack-switch-verify",
            "handler-repr-select",
            "wasmfx-runtime-select",
            "asmfx-explore",
            "wasmfx-lower",
            "cps-convert",
        ] {
            let res = execute_pass(&mut ctx, pass, &m)
                .unwrap_or_else(|e| panic!("coroutines.hi {pass}: {e}"));
            assert_ne!(res.outcome.status, PassStatus::Declined, "{pass} declined");
        }
        let view = view_of(&m);
        let wat = emit_domain("wasmfx", &view).expect("emit wasmfx");
        let wat_str = String::from_utf8(wat).expect("utf8");
        assert!(wat_str.contains("(tag $Yield_yield"));
        assert!(wat_str.contains("(func $handle_gen"));
    }

    #[test]
    fn positive_lambda_anf_closures_variants_targets_attest() {
        for f in ["testdata/effects_state.hi", "testdata/effects_nontail.hi"] {
            let (_, m) = load_core(f);
            let res = execute_pass(&mut PassContext::new(), "anf-convert", &m)
                .unwrap_or_else(|e| panic!("{f} anf-convert: {e}"));
            assert!(matches!(
                res.outcome.status,
                PassStatus::Transformed | PassStatus::Checked | PassStatus::Declined
            ));
        }

        let (_, m_pipe) = load_core("testdata/pipeline.hi");
        let mut ctx = PassContext::new();
        for pass in ["closure-convert", "defunctionalize"] {
            let res = execute_pass(&mut ctx, pass, &m_pipe)
                .unwrap_or_else(|e| panic!("pipeline.hi {pass}: {e}"));
            assert_eq!(res.outcome.status, PassStatus::Transformed, "{pass}");
        }
        let vg = execute_pass(&mut ctx, "variant-gen", &m_pipe).expect("variant-gen");
        assert_eq!(vg.outcome.status, PassStatus::Transformed);

        let (_, m_nt) = load_core("testdata/effects_nontail.hi");
        let cps = execute_pass(&mut PassContext::new(), "cps-convert", &m_nt).expect("cps");
        assert_eq!(cps.outcome.status, PassStatus::Transformed);
        assert!(cps.outcome.fields["continuations"].as_u64().unwrap() >= 1);

        let (_, m_vm) = load_core("testdata/vm_targets.hi");
        let mut vm_ctx = PassContext::new();
        for pass in ["wasm-lower", "ebpf-lower"] {
            let res = execute_pass(&mut vm_ctx, pass, &m_vm)
                .unwrap_or_else(|e| panic!("vm_targets.hi {pass}: {e}"));
            assert_eq!(res.outcome.status, PassStatus::Domain, "{pass}");
        }
        let vm_view = view_of(&m_vm);
        let wasm = emit_domain("wasm", &vm_view).expect("emit wasm");
        assert!(wasm.starts_with(b"\0asm\x01\0\0\0"));
        let ebpf = emit_domain("ebpf", &vm_view).expect("emit ebpf");
        assert!(!ebpf.is_empty() && ebpf.len().is_multiple_of(8));

        let (_, m_att) = load_core("testdata/attest.hi");
        let mut att_ctx = PassContext::new();
        for pass in [
            "provenance-emit",
            "record-replay-instrument",
            "crypto-verify",
            "dp-sensitivity-check",
        ] {
            let res = execute_pass(&mut att_ctx, pass, &m_att)
                .unwrap_or_else(|e| panic!("attest.hi {pass}: {e}"));
            assert_ne!(res.outcome.status, PassStatus::Declined, "{pass} declined");
        }
        let att_view = view_of(&m_att);
        let prov = emit_domain("provenance", &att_view).expect("emit provenance");
        let prov_str = String::from_utf8(prov).expect("utf8");
        assert!(prov_str.contains("application/vnd.in-toto+json"));
    }

    #[test]
    fn positive_lang_passes_and_wit_emitter() {
        let (_, m_lang) = load_core("testdata/language.hi");
        let mut ctx = PassContext::new();
        for pass in [
            "borrow-check",
            "deny-cap-check",
            "comptime-eval",
            "dispatch-coherence",
            "platform-boundary-check",
            "opaque-refine",
            "component-export",
        ] {
            let res = execute_pass(&mut ctx, pass, &m_lang)
                .unwrap_or_else(|e| panic!("language.hi {pass}: {e}"));
            assert_ne!(res.outcome.status, PassStatus::Declined, "{pass} declined");
        }
        let view = view_of(&m_lang);
        let wit = emit_domain("wit", &view).expect("emit wit");
        let wit_str = String::from_utf8(wit).expect("utf8");
        assert!(wit_str.contains("scale: func(x: s64, k: s64) -> s64;"));

        let (_, m_gen) = load_core("testdata/genref.hi");
        let gr = execute_pass(&mut PassContext::new(), "generational-ref", &m_gen)
            .expect("generational-ref");
        assert_eq!(gr.outcome.status, PassStatus::Transformed);
    }
}
