//! Hygienic macro expander (Kohlbecker et al., LFP 1986).

use hi_base::{FastHashMap, FastHashSet};
use hi_hash::Hash;

use crate::cst::{
    Binder, BinderKind, Decl, DeclKind, Expr, ExprKind, FieldInit, File, MatchCase, Pattern,
    PatternKind, TypeKind,
};
use crate::errors::{SyntaxError, error_at};

const MAX_EXPANSION_DEPTH: usize = 64;

/// A macro as an expansion site sees it.
/// `module` and `own` are populated for imported macros so free references to
/// the defining module's top-level declarations are qualified on expansion.
#[derive(Debug, Clone)]
pub struct Macro {
    pub decl: Decl,
    pub module: String,
    pub own: FastHashSet<String>,
}

/// Returns the macros declared by `file`, packaged as its importers see them.
pub fn module_macros(file: &File) -> Vec<Macro> {
    let mut own: Option<FastHashSet<String>> = None;
    let mut out = Vec::new();
    for d in &file.decls {
        if d.kind != DeclKind::Macro {
            continue;
        }
        let names = own.get_or_insert_with(|| top_level_names(&file.decls));
        out.push(Macro {
            decl: d.clone(),
            module: file.module.clone(),
            own: names.clone(),
        });
    }
    out
}

/// Performs hygienic macro expansion over `file` and removes `DeclKind::Macro`
/// declarations.
///
/// - A parameter of type `Expr` is spliced as syntax (`p` or `unquote p`).
/// - A parameter of any other type `T` is bound once in argument order as
///   `let p%k = (arg as T) in …`.
/// - Every template binder is renamed with a fresh `%k` suffix so it can never
///   capture arguments.
/// - Free references of an imported macro to its own module's top-level names
///   are qualified (`module::name`); unqualified free references shadowed by a
///   local binding at the expansion site are rejected.
pub fn expand(file: &mut File, imported: &FastHashMap<String, Macro>) -> Result<(), SyntaxError> {
    let mut macros = imported.clone();
    let mut own_macros: FastHashSet<String> = FastHashSet::default();
    let mut rest = Vec::with_capacity(file.decls.len());

    for d in &file.decls {
        if d.kind != DeclKind::Macro {
            rest.push(d.clone());
            continue;
        }
        if !own_macros.insert(d.name.clone()) {
            return Err(error_at(
                &file.source,
                file.file_hash,
                d.span,
                format!("macro {} is declared twice", d.name),
            ));
        }
        for b in &d.binders {
            if b.kind != BinderKind::Explicit || b.ty.is_none() {
                return Err(error_at(
                    &file.source,
                    file.file_hash,
                    b.span,
                    format!(
                        "macro {}: a parameter is explicit, (p : Expr) or (p : T)",
                        d.name
                    ),
                ));
            }
        }
        macros.insert(
            d.name.clone(),
            Macro {
                decl: d.clone(),
                module: String::new(),
                own: FastHashSet::default(),
            },
        );
    }

    if macros.is_empty() {
        return Ok(());
    }

    let ctors = constructor_names(&file.decls);
    let mut expander = Expander {
        macros,
        ctors,
        source: &file.source,
        file_hash: file.file_hash,
        fresh: 0,
    };

    for d in &mut rest {
        expander.expand_decl(d)?;
    }

    file.decls = rest;
    Ok(())
}

fn top_level_names(decls: &[Decl]) -> FastHashSet<String> {
    let mut out = FastHashSet::default();
    for d in decls {
        if d.kind == DeclKind::Import || d.name.is_empty() {
            continue;
        }
        out.insert(d.name.clone());
        for c in &d.ctors {
            out.insert(c.name.clone());
        }
        if d.kind == DeclKind::Class {
            for fl in &d.fields {
                out.insert(fl.name.clone());
            }
        }
    }
    out
}

fn constructor_names(decls: &[Decl]) -> FastHashSet<String> {
    let mut out = FastHashSet::default();
    for d in decls {
        for c in &d.ctors {
            out.insert(c.name.clone());
        }
        for w in &d.where_decls {
            for c in &w.ctors {
                out.insert(c.name.clone());
            }
        }
    }
    out
}

fn is_syntax_param(b: &Binder) -> bool {
    b.ty.as_ref()
        .is_some_and(|t| t.kind == TypeKind::Name && t.name == "Expr" && t.args.is_empty())
}

fn is_binding_stmt(s: &Expr) -> bool {
    s.kind == ExprKind::Bind || (s.kind == ExprKind::Let && s.body.is_none())
}

struct Expander<'a> {
    macros: FastHashMap<String, Macro>,
    ctors: FastHashSet<String>,
    source: &'a [u8],
    file_hash: Hash,
    fresh: usize,
}

impl<'a> Expander<'a> {
    fn fail(&self, e: &Expr, msg: String) -> SyntaxError {
        error_at(self.source, self.file_hash, e.span, msg)
    }

    fn expand_decl(&mut self, d: &mut Decl) -> Result<(), SyntaxError> {
        let mut bound = FastHashSet::default();
        for b in &d.binders {
            if !b.name.is_empty() {
                bound.insert(b.name.clone());
            }
        }
        if let Some(body) = d.body.take() {
            d.body = Some(self.expand_expr(&body, &bound, 0)?);
        }
        for c in &mut d.contracts {
            if let Some(term) = c.term.take() {
                c.term = Some(self.expand_expr(&term, &bound, 0)?);
            }
        }
        for clause in &mut d.clauses {
            if clause.patterns.is_empty() {
                clause.body = self.expand_expr(&clause.body, &bound, 0)?;
            } else {
                let mut scope = bound.clone();
                for p in &clause.patterns {
                    self.collect_pattern_vars(p, &mut scope);
                }
                clause.body = self.expand_expr(&clause.body, &scope, 0)?;
            }
        }
        for w in &mut d.where_decls {
            self.expand_decl(w)?;
        }
        Ok(())
    }

    fn expand_expr(
        &mut self,
        e: &Expr,
        bound: &FastHashSet<String>,
        depth: usize,
    ) -> Result<Expr, SyntaxError> {
        if depth > MAX_EXPANSION_DEPTH {
            return Err(self.fail(
                e,
                format!("macro expansion exceeds depth {MAX_EXPANSION_DEPTH} (recursive macro?)"),
            ));
        }

        if let Some((name, args)) = self.macro_use(e, bound) {
            let m = self.macros[&name].clone();
            let inst = self.instantiate(e, &m, args, bound)?;
            return self.expand_expr(&inst, bound, depth + 1);
        }

        let mut c = e.clone();
        match e.kind {
            ExprKind::Let => {
                if let Some(val) = &e.value {
                    c.value = Some(Box::new(self.expand_expr(val, bound, depth)?));
                }
                if let Some(body) = &e.body {
                    let mut inner = bound.clone();
                    inner.insert(e.name.clone());
                    c.body = Some(Box::new(self.expand_expr(body, &inner, depth)?));
                }
                return Ok(c);
            }
            ExprKind::Lambda => {
                if let Some(body) = &e.body {
                    let mut inner = bound.clone();
                    for b in &e.binders {
                        inner.insert(b.name.clone());
                    }
                    c.body = Some(Box::new(self.expand_expr(body, &inner, depth)?));
                }
                return Ok(c);
            }
            ExprKind::Borrow | ExprKind::Region => {
                if let Some(val) = &e.value {
                    c.value = Some(Box::new(self.expand_expr(val, bound, depth)?));
                }
                if let Some(body) = &e.body {
                    let mut inner = bound.clone();
                    inner.insert(e.name.clone());
                    c.body = Some(Box::new(self.expand_expr(body, &inner, depth)?));
                }
                return Ok(c);
            }
            ExprKind::Block => {
                let mut scope = bound.clone();
                let mut out_args = Vec::with_capacity(e.args.len());
                for s in &e.args {
                    if is_binding_stmt(s) {
                        let mut st = s.clone();
                        if let Some(val) = &s.value {
                            st.value = Some(Box::new(self.expand_expr(val, &scope, depth)?));
                        }
                        scope.insert(s.name.clone());
                        out_args.push(st);
                    } else {
                        out_args.push(self.expand_expr(s, &scope, depth)?);
                    }
                }
                c.args = out_args;
                return Ok(c);
            }
            _ => {}
        }

        if let Some(f) = &e.fn_expr {
            c.fn_expr = Some(Box::new(self.expand_expr(f, bound, depth)?));
        }
        if let Some(v) = &e.value {
            c.value = Some(Box::new(self.expand_expr(v, bound, depth)?));
        }
        if let Some(b) = &e.body {
            c.body = Some(Box::new(self.expand_expr(b, bound, depth)?));
        }
        if let Some(t) = &e.then_branch {
            c.then_branch = Some(Box::new(self.expand_expr(t, bound, depth)?));
        }
        if let Some(el) = &e.else_branch {
            c.else_branch = Some(Box::new(self.expand_expr(el, bound, depth)?));
        }
        if let Some(sc) = &e.scrut {
            c.scrut = Some(Box::new(self.expand_expr(sc, bound, depth)?));
        }
        if !e.args.is_empty() {
            let mut out_args = Vec::with_capacity(e.args.len());
            for a in &e.args {
                out_args.push(self.expand_expr(a, bound, depth)?);
            }
            c.args = out_args;
        }
        if !e.cases.is_empty() {
            let mut out_cases = Vec::with_capacity(e.cases.len());
            for cs in &e.cases {
                let mut scope = bound.clone();
                for p in &cs.patterns {
                    self.collect_pattern_vars(p, &mut scope);
                }
                let body = self.expand_expr(&cs.body, &scope, depth)?;
                out_cases.push(MatchCase {
                    patterns: cs.patterns.clone(),
                    body,
                    span: cs.span,
                });
            }
            c.cases = out_cases;
        }
        if !e.inits.is_empty() {
            let mut out_inits = Vec::with_capacity(e.inits.len());
            for init in &e.inits {
                let value = self.expand_expr(&init.value, bound, depth)?;
                out_inits.push(FieldInit {
                    name: init.name.clone(),
                    value,
                    span: init.span,
                });
            }
            c.inits = out_inits;
        }
        Ok(c)
    }

    fn macro_use<'e>(
        &self,
        e: &'e Expr,
        bound: &FastHashSet<String>,
    ) -> Option<(String, &'e [Expr])> {
        match e.kind {
            ExprKind::Ident => {
                if let Some(m) = self.macros.get(&e.name)
                    && !bound.contains(&e.name)
                    && m.decl.binders.is_empty()
                {
                    return Some((e.name.clone(), &[]));
                }
            }
            ExprKind::App => {
                if let Some(f) = e.fn_expr.as_deref()
                    && f.kind == ExprKind::Ident
                    && self.macros.contains_key(&f.name)
                    && !bound.contains(&f.name)
                {
                    return Some((f.name.clone(), &e.args));
                }
            }
            _ => {}
        }
        None
    }

    fn collect_pattern_vars(&self, p: &Pattern, out: &mut FastHashSet<String>) {
        if p.kind == PatternKind::Ident && !self.ctors.contains(&p.name) {
            out.insert(p.name.clone());
        }
        for a in &p.args {
            self.collect_pattern_vars(a, out);
        }
    }

    fn instantiate(
        &mut self,
        use_expr: &Expr,
        m: &Macro,
        args: &[Expr],
        site: &FastHashSet<String>,
    ) -> Result<Expr, SyntaxError> {
        let d = &m.decl;
        if args.len() != d.binders.len() {
            return Err(self.fail(
                use_expr,
                format!(
                    "macro {} takes {} arguments, given {}",
                    d.name,
                    d.binders.len(),
                    args.len()
                ),
            ));
        }
        self.fresh += 1;
        let suffix = format!("%{}", self.fresh);
        let mut params: FastHashMap<String, &Expr> = FastHashMap::default();
        let mut values: FastHashMap<String, String> = FastHashMap::default();
        for (i, b) in d.binders.iter().enumerate() {
            if is_syntax_param(b) {
                params.insert(b.name.clone(), &args[i]);
            } else {
                values.insert(b.name.clone(), format!("{}{suffix}", b.name));
            }
        }
        let mut template = d
            .body
            .as_ref()
            .ok_or_else(|| self.fail(use_expr, format!("macro {} has no body", d.name)))?;
        if template.kind == ExprKind::Quote
            && let Some(inner) = template.body.as_deref()
        {
            template = inner;
        }
        let mut out = self.copy_template(template, &params, &values, site, m, &suffix)?;
        for (i, b) in d.binders.iter().enumerate().rev() {
            if is_syntax_param(b) {
                continue;
            }
            let mut cast = Expr::empty(ExprKind::As, args[i].span);
            cast.value = Some(Box::new(args[i].clone()));
            cast.ty = b.ty.clone();

            let mut let_expr = Expr::empty(ExprKind::Let, use_expr.span);
            let_expr.name = values[&b.name].clone();
            let_expr.mult = b.mult;
            let_expr.value = Some(Box::new(cast));
            let_expr.body = Some(Box::new(out));
            out = let_expr;
        }
        Ok(out)
    }

    fn copy_template(
        &self,
        t: &Expr,
        params: &FastHashMap<String, &Expr>,
        renamed: &FastHashMap<String, String>,
        site: &FastHashSet<String>,
        m: &Macro,
        suffix: &str,
    ) -> Result<Expr, SyntaxError> {
        match t.kind {
            ExprKind::Unquote => {
                if let Some(body) = t.body.as_deref()
                    && body.kind == ExprKind::Ident
                    && let Some(arg) = params.get(&body.name)
                {
                    return Ok((*arg).clone());
                }
                return Err(self.fail(
                    t,
                    format!(
                        "macro {}: unquote must name a parameter of type Expr",
                        m.decl.name
                    ),
                ));
            }
            ExprKind::Ident => {
                if let Some(n) = renamed.get(&t.name) {
                    let mut c = t.clone();
                    c.name = n.clone();
                    return Ok(c);
                }
                if let Some(arg) = params.get(&t.name) {
                    return Ok((*arg).clone());
                }
                let mut c = t.clone();
                if m.own.contains(&t.name) {
                    c.name = format!("{}::{}", m.module, t.name);
                    return Ok(c);
                }
                if site.contains(&t.name) {
                    return Err(self.fail(
                        t,
                        format!(
                            "macro {} refers to {}, which the expansion site binds locally (it would be captured)",
                            m.decl.name, t.name
                        ),
                    ));
                }
                return Ok(c);
            }
            ExprKind::Quote => {
                return Err(self.fail(t, format!("macro {}: nested quote", m.decl.name)));
            }
            _ => {}
        }

        let mut c = t.clone();
        match t.kind {
            ExprKind::Let | ExprKind::Borrow | ExprKind::Region => {
                if let Some(val) = &t.value {
                    c.value = Some(Box::new(
                        self.copy_template(val, params, renamed, site, m, suffix)?,
                    ));
                }
                let mut scope = renamed.clone();
                let new_name = format!("{}{suffix}", t.name);
                scope.insert(t.name.clone(), new_name.clone());
                c.name = new_name;
                if let Some(body) = &t.body {
                    c.body = Some(Box::new(
                        self.copy_template(body, params, &scope, site, m, suffix)?,
                    ));
                }
                return Ok(c);
            }
            ExprKind::Lambda => {
                let mut scope = renamed.clone();
                let mut binders = Vec::with_capacity(t.binders.len());
                for b in &t.binders {
                    let mut nb = b.clone();
                    let new_name = format!("{}{suffix}", b.name);
                    scope.insert(b.name.clone(), new_name.clone());
                    nb.name = new_name;
                    binders.push(nb);
                }
                c.binders = binders;
                if let Some(body) = &t.body {
                    c.body = Some(Box::new(
                        self.copy_template(body, params, &scope, site, m, suffix)?,
                    ));
                }
                return Ok(c);
            }
            ExprKind::Block => {
                let mut scope = renamed.clone();
                let mut out_args = Vec::with_capacity(t.args.len());
                for s in &t.args {
                    if is_binding_stmt(s) {
                        let mut st = s.clone();
                        if let Some(val) = &s.value {
                            st.value = Some(Box::new(
                                self.copy_template(val, params, &scope, site, m, suffix)?,
                            ));
                        }
                        let new_name = format!("{}{suffix}", s.name);
                        scope.insert(s.name.clone(), new_name.clone());
                        st.name = new_name;
                        out_args.push(st);
                    } else {
                        out_args.push(self.copy_template(s, params, &scope, site, m, suffix)?);
                    }
                }
                c.args = out_args;
                return Ok(c);
            }
            _ => {}
        }

        if let Some(f) = &t.fn_expr {
            c.fn_expr = Some(Box::new(
                self.copy_template(f, params, renamed, site, m, suffix)?,
            ));
        }
        if let Some(v) = &t.value {
            c.value = Some(Box::new(
                self.copy_template(v, params, renamed, site, m, suffix)?,
            ));
        }
        if let Some(b) = &t.body {
            c.body = Some(Box::new(
                self.copy_template(b, params, renamed, site, m, suffix)?,
            ));
        }
        if let Some(th) = &t.then_branch {
            c.then_branch = Some(Box::new(
                self.copy_template(th, params, renamed, site, m, suffix)?,
            ));
        }
        if let Some(el) = &t.else_branch {
            c.else_branch = Some(Box::new(
                self.copy_template(el, params, renamed, site, m, suffix)?,
            ));
        }
        if let Some(sc) = &t.scrut {
            c.scrut = Some(Box::new(
                self.copy_template(sc, params, renamed, site, m, suffix)?,
            ));
        }
        if !t.args.is_empty() {
            let mut out_args = Vec::with_capacity(t.args.len());
            for a in &t.args {
                out_args.push(self.copy_template(a, params, renamed, site, m, suffix)?);
            }
            c.args = out_args;
        }
        if !t.cases.is_empty() {
            let mut out_cases = Vec::with_capacity(t.cases.len());
            for cs in &t.cases {
                let mut scope = renamed.clone();
                let pats: Vec<Pattern> = cs
                    .patterns
                    .iter()
                    .map(|p| self.rename_pattern(p, &mut scope, suffix))
                    .collect();
                let body = self.copy_template(&cs.body, params, &scope, site, m, suffix)?;
                out_cases.push(MatchCase {
                    patterns: pats,
                    body,
                    span: cs.span,
                });
            }
            c.cases = out_cases;
        }
        if !t.inits.is_empty() {
            let mut out_inits = Vec::with_capacity(t.inits.len());
            for init in &t.inits {
                let value = self.copy_template(&init.value, params, renamed, site, m, suffix)?;
                out_inits.push(FieldInit {
                    name: init.name.clone(),
                    value,
                    span: init.span,
                });
            }
            c.inits = out_inits;
        }
        Ok(c)
    }

    fn rename_pattern(
        &self,
        p: &Pattern,
        scope: &mut FastHashMap<String, String>,
        suffix: &str,
    ) -> Pattern {
        let mut out = p.clone();
        if out.kind == PatternKind::Ident && !self.ctors.contains(&out.name) {
            let new_name = format!("{}{suffix}", out.name);
            scope.insert(out.name.clone(), new_name.clone());
            out.name = new_name;
        }
        if !out.args.is_empty() {
            out.args = out
                .args
                .iter()
                .map(|a| self.rename_pattern(a, scope, suffix))
                .collect();
        }
        out
    }
}
