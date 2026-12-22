//! Typed domain view (`DomainView`) of a decoded CORE [`ModuleData`]:
//! - Indexed declarations, constructors, effects, and attributes
//! - Ordered per-declaration effect [`Trace`] / [`Event`] extraction with [`Guard`]s
//! - Bounded (`EVAL_FUEL = 65536`) checked-arithmetic CORE constant evaluator +
//!   [`HandlingEvaluator`] for running handled effectful specifications
//! - [`FromDomainValue`] trait and [`ValueReader`] replacing Go's duplicated
//!   `typed` + `spec` decoders with automatic span-located [`CoreDiagnostic`] errors.

use std::any::{Any, TypeId};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use hi_base::{DetHashMap, DetHashSet, Mult, Span, det_map, det_set};
use hi_kernel::ast::{
    Binding, CoreDiagnostic, Ctor, Decl, DIV_UNCHECKED, MOD_UNCHECKED, ModuleData, Op,
    PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Row, Term, TermKind,
    split_label,
};

/// Evaluation fuel budget for closed CORE constant evaluation (`1 << 16`).
pub const EVAL_FUEL: usize = 1 << 16;

/// Classifies an evaluated domain operation argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueKind {
    Int,
    Nat,
    Bool,
    Str,
    Ctor,
    Ref,
    Global,
    Term,
}

impl ValueKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int => "Int",
            Self::Nat => "Nat",
            Self::Bool => "Bool",
            Self::Str => "String",
            Self::Ctor => "constructor",
            Self::Ref => "event result",
            Self::Global => "global",
            Self::Term => "term",
        }
    }
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An evaluated operation argument or specification value extracted from CORE.
#[derive(Debug, Clone)]
pub struct Value {
    pub kind: ValueKind,
    pub int: i64,
    pub bool_val: bool,
    pub str_val: String,
    /// Constructor name (`Ctor`) or global function name (`Global`).
    pub name: String,
    /// Erased (multiplicity 0) constructor arguments (type/index terms).
    pub params: Vec<Term>,
    /// Runtime constructor arguments / structure fields in declaration order.
    pub fields: Vec<Value>,
    /// Event index within the trace (`Ref`).
    pub event_ref: usize,
    /// Parameterless global the value was evaluated through, if any.
    pub via: String,
    pub ty: Option<Term>,
    pub term: Option<Term>,
    pub span: Span,
    /// Captured environment for a lambda value (`Term` whose term is `TermKind::Lam`).
    pub closure: DetHashMap<String, Value>,
}

impl Default for Value {
    fn default() -> Self {
        Self {
            kind: ValueKind::Term,
            int: 0,
            bool_val: false,
            str_val: String::new(),
            name: String::new(),
            params: Vec::new(),
            fields: Vec::new(),
            event_ref: 0,
            via: String::new(),
            ty: None,
            term: None,
            span: Span::ZERO,
            closure: det_map(),
        }
    }
}

impl Value {
    pub fn int(v: i64, span: Span) -> Self {
        Self {
            kind: ValueKind::Int,
            int: v,
            span,
            ..Self::default()
        }
    }

    pub fn nat(v: i64, span: Span) -> Self {
        Self {
            kind: ValueKind::Nat,
            int: v,
            span,
            ..Self::default()
        }
    }

    pub fn bool(v: bool, span: Span) -> Self {
        Self {
            kind: ValueKind::Bool,
            bool_val: v,
            span,
            ..Self::default()
        }
    }

    pub fn string(v: impl Into<String>, span: Span) -> Self {
        Self {
            kind: ValueKind::Str,
            str_val: v.into(),
            span,
            ..Self::default()
        }
    }

    pub fn ctor(name: impl Into<String>, fields: Vec<Value>, span: Span) -> Self {
        Self {
            kind: ValueKind::Ctor,
            name: name.into(),
            fields,
            span,
            ..Self::default()
        }
    }

    /// Unqualified constructor name if `self.kind == ValueKind::Ctor`, else `""`.
    pub fn ctor_base(&self) -> &str {
        if self.kind != ValueKind::Ctor {
            return "";
        }
        base_name(&self.name)
    }

    /// Returns `self.span` if non-zero, otherwise `fallback`.
    pub fn span_or(&self, fallback: Span) -> Span {
        if self.span == Span::ZERO {
            fallback
        } else {
            self.span
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            ValueKind::Int | ValueKind::Nat => write!(f, "{}", self.int),
            ValueKind::Bool => write!(f, "{}", self.bool_val),
            ValueKind::Str => write!(f, "{:?}", self.str_val),
            ValueKind::Ctor => {
                if self.fields.is_empty() {
                    f.write_str(&self.name)
                } else {
                    write!(f, "({}", self.name)?;
                    for field in &self.fields {
                        write!(f, " {field}")?;
                    }
                    f.write_str(")")
                }
            }
            ValueKind::Ref => write!(f, "#{}", self.event_ref),
            ValueKind::Global => f.write_str(&self.name),
            ValueKind::Term => {
                if let Some(t) = &self.term {
                    write!(f, "{t}")
                } else {
                    f.write_str("<term>")
                }
            }
        }
    }
}

/// Identifies the arm of an enclosing conditional or `match` expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Guard {
    pub branch: usize,
    pub arm: usize,
}

/// One performed effect operation in evaluation order.
#[derive(Debug, Clone)]
pub struct Event {
    pub effect: String,
    pub op: String,
    pub label: String,
    pub instance: Vec<Binding>,
    pub operation: Option<Op>,
    pub values: Vec<Value>,
    pub ty: Option<Term>,
    pub span: Span,
    pub term: Term,
    pub guards: Vec<Guard>,
}

/// Ordered sequence of performed effect operations inside one declaration.
#[derive(Debug, Clone)]
pub struct Trace {
    pub decl: String,
    pub span: Span,
    pub events: Vec<Event>,
}

/// Locates a constructor within its `data`, `structure`, or `class` declaration.
#[derive(Debug, Clone, Copy)]
pub struct CtorInfo {
    pub data_idx: usize,
    pub ctor_idx: usize,
}

#[derive(Debug, Default)]
struct ViewTables {
    decls: DetHashMap<String, usize>,
    ctors: DetHashMap<String, CtorInfo>,
}

#[derive(Default)]
struct ViewCache {
    slots: Mutex<DetHashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
}

impl fmt::Debug for ViewCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.slots.lock().map(|s| s.len()).unwrap_or(0);
        write!(f, "ViewCache({len})")
    }
}

/// Read-only typed domain view of a decoded CORE [`ModuleData`].
///
/// Cheap to clone/select (`Arc`-backed `ModuleData` and lookup tables) and safe
/// to share across Rayon worker threads for parallel read-only domain passes.
#[derive(Debug, Clone)]
pub struct DomainView {
    pub module: String,
    pub data: Arc<ModuleData>,
    pub traces: Vec<Trace>,
    tables: Arc<ViewTables>,
    refused: Arc<AtomicUsize>,
    cache: Arc<ViewCache>,
}

impl DomainView {
    /// Builds the domain view of `md`.
    pub fn load(md: Arc<ModuleData>) -> Self {
        let mut tables = ViewTables {
            decls: hi_base::det_map_with_capacity(md.decls.len()),
            ctors: det_map(),
        };
        for (i, d) in md.decls.iter().enumerate() {
            tables.decls.insert(d.name.clone(), i);
            for (j, c) in d.ctors.iter().enumerate() {
                tables.ctors.insert(
                    c.name.clone(),
                    CtorInfo {
                        data_idx: i,
                        ctor_idx: j,
                    },
                );
            }
        }
        let tables = Arc::new(tables);
        let mut traces = Vec::new();
        {
            let mut ev = CoreEvaluator::new(&md, &tables);
            for d in &md.decls {
                let Some(body) = d.body.as_deref() else {
                    continue;
                };
                let mut x = Extractor::new(&md, &tables, &mut ev);
                x.walk(body);
                if !x.events.is_empty() {
                    traces.push(Trace {
                        decl: d.name.clone(),
                        span: d.span,
                        events: x.events,
                    });
                }
            }
        }
        Self {
            module: md.module.clone(),
            data: md,
            traces,
            tables,
            refused: Arc::new(AtomicUsize::new(0)),
            cache: Arc::new(ViewCache::default()),
        }
    }

    /// Computes and memoizes a fallible domain solver result of type `T` once
    /// per [`DomainView`] (shared across clones, `select()` views, and parallel
    /// Rayon sibling passes).
    pub fn get_or_try_init_cached<T, E, F>(&self, init: F) -> Result<Arc<T>, E>
    where
        T: Send + Sync + 'static,
        E: Clone + Send + Sync + 'static,
        F: FnOnce() -> Result<T, E>,
    {
        let lock: Arc<OnceLock<Result<Arc<T>, E>>> = {
            let mut slots = self.cache.slots.lock().unwrap_or_else(|e| e.into_inner());
            let entry = slots
                .entry(TypeId::of::<OnceLock<Result<Arc<T>, E>>>())
                .or_insert_with(|| Arc::new(OnceLock::<Result<Arc<T>, E>>::new()));
            Arc::clone(entry)
                .downcast::<OnceLock<Result<Arc<T>, E>>>()
                .expect("type-indexed DomainView cache slot")
        };
        lock.get_or_init(|| init().map(Arc::new)).clone()
    }

    /// Returns the number of memoized solver entries currently populated on this view.
    pub fn cache_entries(&self) -> usize {
        self.cache.slots.lock().map(|s| s.len()).unwrap_or(0)
    }

    /// Convenience constructor from an owned `ModuleData`.
    pub fn from_module(md: ModuleData) -> Self {
        Self::load(Arc::new(md))
    }

    /// Records refused backend optimization changes from native domain checks.
    pub fn note_refused(&self, n: usize) {
        self.refused.fetch_add(n, Ordering::Relaxed);
    }

    /// Returns total refused backend optimization changes tallied on this view.
    pub fn refused_changes(&self) -> usize {
        self.refused.load(Ordering::Relaxed)
    }

    /// Looks up a declaration by exact name.
    pub fn decl(&self, name: &str) -> Option<&Decl> {
        self.tables.decls.get(name).map(|&i| &self.data.decls[i])
    }

    /// Looks up a constructor's owning data declaration, constructor, and index.
    pub fn ctor(&self, name: &str) -> Option<(&Decl, &Ctor, usize)> {
        let info = self.tables.ctors.get(name)?;
        let data = &self.data.decls[info.data_idx];
        let ctor = &data.ctors[info.ctor_idx];
        Some((data, ctor, info.ctor_idx))
    }

    /// Looks up an `effect` declaration by name.
    pub fn effect(&self, name: &str) -> Option<&Decl> {
        let d = self.decl(name)?;
        if d.kind == "effect" { Some(d) } else { None }
    }

    /// Returns the qualified effect path (`<module>::<effect>` for local effects).
    pub fn effect_path(&self, effect: &str) -> String {
        if effect.is_empty() || effect.contains("::") || self.module.is_empty() {
            effect.to_string()
        } else {
            format!("{}::{}", self.module, effect)
        }
    }

    /// Returns all declarations carrying `@[name]` or `@[name(...)]` in module order.
    pub fn attributed(&self, name: &str) -> Vec<&Decl> {
        self.data
            .decls
            .iter()
            .filter(|d| d.has_attr(name))
            .collect()
    }

    /// Returns declarations belonging to the user module (not imported `std::` or qualified).
    pub fn own_decls(&self) -> impl Iterator<Item = &Decl> {
        self.data.decls.iter().filter(|d| !d.name.contains("::"))
    }

    /// Evaluates a closed CORE term over the module's declarations.
    pub fn eval(&self, t: &Term) -> Option<Value> {
        let mut e = CoreEvaluator::new(&self.data, &self.tables);
        e.closed(t, &det_map())
    }

    /// Creates a reusable pure evaluator with shared global memoization.
    pub fn evaluator(&self) -> Evaluator<'_> {
        Evaluator {
            inner: CoreEvaluator::new(&self.data, &self.tables),
        }
    }

    /// Creates an evaluator that handles performed operations of `effects` via `handler`.
    pub fn handling_evaluator<'a>(
        &'a self,
        effects: &[&str],
        handler: Box<dyn FnMut(Perform) -> Option<Value> + 'a>,
    ) -> Evaluator<'a> {
        let mut handles: DetHashSet<String> = det_set();
        for &eff in effects {
            handles.insert(eff.to_string());
        }
        Evaluator {
            inner: CoreEvaluator::with_handler(&self.data, &self.tables, handles, handler),
        }
    }

    /// Reads the named field of a structure constructor [`Value`].
    pub fn field(&self, val: &Value, name: &str) -> Option<Value> {
        if val.kind != ValueKind::Ctor {
            return None;
        }
        let (data, ctor, _) = self.ctor(&val.name)?;
        if !data.has_modifier("structure") {
            return None;
        }
        let mut idx = 0usize;
        let mut ty = ctor.ty.as_deref();
        while let Some(t) = ty {
            if t.kind != TermKind::Pi {
                break;
            }
            for b in &t.binds {
                if b.mult == Mult::Erased {
                    continue;
                }
                if b.name == name && idx < val.fields.len() {
                    return Some(val.fields[idx].clone());
                }
                idx += 1;
            }
            ty = t.args.first();
        }
        None
    }

    /// Returns whether `ev` belongs to one of the requested effects (by local or qualified name).
    fn selects(&self, ev: &Event, want: &DetHashSet<&str>) -> bool {
        if want.contains(ev.effect.as_str()) {
            return true;
        }
        let qualified = self.effect_path(&ev.effect);
        want.contains(qualified.as_str()) || want.contains(base_name(&ev.effect))
    }

    /// Returns traces restricted to events of `effects`, remapping intra-trace `ValueKind::Ref` indices.
    pub fn events(&self, effects: &[&str]) -> Vec<Trace> {
        let mut want: DetHashSet<&str> = det_set();
        for &e in effects {
            want.insert(e);
        }
        let mut out = Vec::new();
        for trace in &self.traces {
            let mut events = Vec::new();
            let mut remap: DetHashMap<usize, usize> = det_map();
            for (i, ev) in trace.events.iter().enumerate() {
                if !self.selects(ev, &want) {
                    continue;
                }
                remap.insert(i, events.len());
                let mut ev = ev.clone();
                for v in &mut ev.values {
                    if v.kind == ValueKind::Ref {
                        if let Some(&new_idx) = remap.get(&v.event_ref) {
                            v.event_ref = new_idx;
                        } else {
                            *v = Value {
                                kind: ValueKind::Term,
                                ty: v.ty.clone(),
                                term: v.term.clone(),
                                span: v.span,
                                ..Value::default()
                            };
                        }
                    }
                }
                events.push(ev);
            }
            if !events.is_empty() {
                out.push(Trace {
                    decl: trace.decl.clone(),
                    span: trace.span,
                    events,
                });
            }
        }
        out
    }

    /// Returns a view restricted to events of `effects` while sharing `data`, `tables`, `refused`, and `cache`.
    pub fn select(&self, effects: &[&str]) -> Self {
        Self {
            module: self.module.clone(),
            data: Arc::clone(&self.data),
            traces: self.events(effects),
            tables: Arc::clone(&self.tables),
            refused: Arc::clone(&self.refused),
            cache: Arc::clone(&self.cache),
        }
    }

    /// Returns parameterless total globals in the user module whose result type constructor is `typ`.
    pub fn globals_of_type(&self, typ: &str) -> Vec<TypedGlobal<'_>> {
        let mut out = Vec::new();
        for d in &self.data.decls {
            if d.kind != "fn"
                || !d.params.is_empty()
                || d.name.contains("::")
                || d.body.is_none()
            {
                continue;
            }
            let Some(res) = d.result.as_deref() else {
                continue;
            };
            if type_head(res) != typ {
                continue;
            }
            let var = Term {
                kind: TermKind::Var,
                name: d.name.clone(),
                ty: Some(Box::new(res.clone())),
                span: d.span,
                ..Term::default()
            };
            let (value, constant) = match self.eval(&var) {
                Some(v) => (v, true),
                None => (Value::default(), false),
            };
            out.push(TypedGlobal {
                decl: d,
                value,
                constant,
            });
        }
        out
    }

    /// Returns every application of global function `fn_name` inside the user module's own declarations.
    pub fn calls_of<'a>(&'a self, fn_name: &str) -> Vec<TypedCall<'a>> {
        fn collect<'a>(d: &'a Decl, t: &'a Term, fn_name: &str, out: &mut Vec<TypedCall<'a>>) {
            if t.kind == TermKind::App
                && let Some(head) = t.args.first()
                && head.kind == TermKind::Var
                && head.name == fn_name
            {
                out.push(TypedCall { decl: d, term: t });
            }
            for a in &t.args {
                collect(d, a, fn_name, out);
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    collect(d, body, fn_name, out);
                }
            }
        }
        let mut out = Vec::new();
        for d in &self.data.decls {
            if d.name.contains("::") {
                continue;
            }
            if let Some(body) = d.body.as_deref() {
                collect(d, body, fn_name, &mut out);
            }
        }
        out
    }

    /// Builds an application term of global `fn_name` to runtime `args`, padding leading
    /// erased type parameters with `Unit`.
    pub fn apply_term(&self, fn_name: &str, span: Span, args: Vec<Term>) -> Term {
        let mut all = Vec::with_capacity(1 + args.len() + 2);
        all.push(Term {
            kind: TermKind::Var,
            name: fn_name.to_string(),
            span,
            ..Term::default()
        });
        if let Some(d) = self.decl(fn_name) {
            for p in &d.params {
                if p.mult != Mult::Erased {
                    break;
                }
                all.push(Term {
                    kind: TermKind::Con,
                    name: "Unit".to_string(),
                    span,
                    ..Term::default()
                });
            }
        }
        all.extend(args);
        Term {
            kind: TermKind::App,
            span,
            args: all,
            ..Term::default()
        }
    }
}

/// A parameterless top-level constant declaration of a specific type.
#[derive(Debug, Clone)]
pub struct TypedGlobal<'a> {
    pub decl: &'a Decl,
    pub value: Value,
    pub constant: bool,
}

/// An application site of a known global function inside a declaration.
#[derive(Debug, Clone, Copy)]
pub struct TypedCall<'a> {
    pub decl: &'a Decl,
    pub term: &'a Term,
}

impl<'a> TypedCall<'a> {
    /// Returns the call's runtime arguments (skipping leading erased type arguments).
    pub fn runtime_args(&self) -> &'a [Term] {
        let mut args = if self.term.args.len() > 1 {
            &self.term.args[1..]
        } else {
            &[]
        };
        while let Some(first) = args.first() {
            if is_type_arg(first) {
                args = &args[1..];
            } else {
                break;
            }
        }
        args
    }
}

fn is_type_arg(t: &Term) -> bool {
    match t.kind {
        TermKind::Con | TermKind::Pi | TermKind::Type => true,
        TermKind::App => t
            .args
            .first()
            .is_some_and(|head| head.kind == TermKind::Con && is_type_arg(head)),
        _ => false,
    }
}

/// Returns the head type constructor name of a type term.
pub fn type_head(mut t: &Term) -> &str {
    while t.kind == TermKind::App {
        if let Some(head) = t.args.first() {
            t = head;
        } else {
            break;
        }
    }
    if t.kind == TermKind::Con {
        &t.name
    } else {
        ""
    }
}

/// Returns the applied global name and its runtime arguments if `t` is a global call.
pub fn applied_call(t: &Term) -> Option<(&str, &[Term])> {
    if t.kind != TermKind::App {
        return None;
    }
    let head = t.args.first()?;
    if head.kind != TermKind::Var {
        return None;
    }
    let mut args = &t.args[1..];
    while let Some(first) = args.first() {
        if is_type_arg(first) {
            args = &args[1..];
        } else {
            break;
        }
    }
    Some((&head.name, args))
}

/// Visits `t` and all its subterms in preorder.
pub fn walk_term(t: &Term, f: &mut impl FnMut(&Term)) {
    f(t);
    for a in &t.args {
        walk_term(a, f);
    }
    for c in &t.cases {
        if let Some(body) = c.body.as_deref() {
            walk_term(body, f);
        }
    }
}

/// Returns the unqualified tail of a `::`-separated path.
pub fn base_name(name: &str) -> &str {
    match name.rfind("::") {
        Some(i) => &name[i + 2..],
        None => name,
    }
}

/// Returns whether two events sit in mutually exclusive arms of the same branch.
pub fn exclusive(a: &Event, b: &Event) -> bool {
    for ga in &a.guards {
        for gb in &b.guards {
            if ga.branch == gb.branch && ga.arm != gb.arm {
                return true;
            }
        }
    }
    false
}

/// Constructs a span-located domain [`CoreDiagnostic`].
pub fn diagnostic(code: impl Into<String>, span: Span, msg: impl Into<String>) -> CoreDiagnostic {
    CoreDiagnostic::new(code, span, msg)
}

/// Constructs a `std::list::List Int` [`Value`] from a slice of integers.
pub fn int_list(xs: &[i64]) -> Value {
    let mut v = Value::ctor("std::list::Nil", Vec::new(), Span::ZERO);
    for &x in xs.iter().rev() {
        v = Value::ctor(
            "std::list::Cons",
            vec![Value::int(x, Span::ZERO), v],
            Span::ZERO,
        );
    }
    v
}

// ---------------------------------------------------------------------------
// FromDomainValue & ValueReader (Unified typed + spec decoder)
// ---------------------------------------------------------------------------

/// Trait for decoding typed domain values from a [`Value`] with automatic
/// span-located [`CoreDiagnostic`] error reporting.
pub trait FromDomainValue: Sized {
    fn from_domain_value(
        view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic>;
}

fn kind_of(what: &str) -> &str {
    match what.rfind(' ') {
        Some(i) => &what[i + 1..],
        None => what,
    }
}

fn decode_fail(code: &str, val: &Value, at: Span, what: &str) -> CoreDiagnostic {
    diagnostic(
        code,
        val.span_or(at),
        format!("{what} must be a constant {}, found {val}", kind_of(what)),
    )
}

impl FromDomainValue for i64 {
    fn from_domain_value(
        _view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic> {
        match val.kind {
            ValueKind::Int | ValueKind::Nat => Ok(val.int),
            _ => Err(decode_fail(code, val, at, &format!("{what} integer"))),
        }
    }
}

impl FromDomainValue for bool {
    fn from_domain_value(
        _view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic> {
        match val.kind {
            ValueKind::Bool => Ok(val.bool_val),
            _ => Err(decode_fail(code, val, at, &format!("{what} Bool"))),
        }
    }
}

impl FromDomainValue for String {
    fn from_domain_value(
        _view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic> {
        match val.kind {
            ValueKind::Str => Ok(val.str_val.clone()),
            _ => Err(decode_fail(code, val, at, &format!("{what} string"))),
        }
    }
}

impl<T: FromDomainValue> FromDomainValue for Vec<T> {
    fn from_domain_value(
        view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic> {
        let elems = decode_list(val, code, at, what)?;
        let elem_what = format!("{what} element");
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            out.push(T::from_domain_value(view, e, code, at, &elem_what)?);
        }
        Ok(out)
    }
}

impl<T: FromDomainValue> FromDomainValue for Option<T> {
    fn from_domain_value(
        view: &DomainView,
        val: &Value,
        code: &str,
        at: Span,
        what: &str,
    ) -> Result<Self, CoreDiagnostic> {
        match val.ctor_base() {
            "None" if val.fields.is_empty() => Ok(None),
            "Some" if val.fields.len() == 1 => {
                Ok(Some(T::from_domain_value(view, &val.fields[0], code, at, what)?))
            }
            _ => Err(decode_fail(code, val, at, &format!("{what} Option"))),
        }
    }
}

/// Decodes a `std::list::List` value into references to its elements.
pub fn decode_list<'a>(
    mut val: &'a Value,
    code: &str,
    at: Span,
    what: &str,
) -> Result<Vec<&'a Value>, CoreDiagnostic> {
    let mut out = Vec::new();
    loop {
        match val.ctor_base() {
            "Nil" if val.fields.is_empty() => return Ok(out),
            "Cons" if val.fields.len() == 2 => {
                out.push(&val.fields[0]);
                val = &val.fields[1];
            }
            _ => return Err(decode_fail(code, val, at, &format!("{what} list"))),
        }
    }
}

/// Ergonomic reader wrapping a [`DomainView`] and diagnostic code.
#[derive(Clone, Copy)]
pub struct ValueReader<'a> {
    pub view: &'a DomainView,
    pub code: &'a str,
}

impl<'a> ValueReader<'a> {
    pub const fn new(view: &'a DomainView, code: &'a str) -> Self {
        Self { view, code }
    }

    pub fn read<T: FromDomainValue>(&self, val: &Value, at: Span, what: &str) -> Result<T, CoreDiagnostic> {
        T::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn int(&self, val: &Value, at: Span, what: &str) -> Result<i64, CoreDiagnostic> {
        i64::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn bool_val(&self, val: &Value, at: Span, what: &str) -> Result<bool, CoreDiagnostic> {
        bool::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn str_val(&self, val: &Value, at: Span, what: &str) -> Result<String, CoreDiagnostic> {
        String::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn list<'v>(&self, val: &'v Value, at: Span, what: &str) -> Result<Vec<&'v Value>, CoreDiagnostic> {
        decode_list(val, self.code, at, what)
    }

    pub fn ints(&self, val: &Value, at: Span, what: &str) -> Result<Vec<i64>, CoreDiagnostic> {
        Vec::<i64>::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn strs(&self, val: &Value, at: Span, what: &str) -> Result<Vec<String>, CoreDiagnostic> {
        Vec::<String>::from_domain_value(self.view, val, self.code, at, what)
    }

    pub fn field(&self, val: &Value, name: &str, at: Span) -> Result<Value, CoreDiagnostic> {
        self.view
            .field(val, name)
            .ok_or_else(|| decode_fail(self.code, val, at, &format!("a structure with field {name}")))
    }

    pub fn int_field(&self, val: &Value, name: &str, at: Span) -> Result<i64, CoreDiagnostic> {
        let f = self.field(val, name, at)?;
        self.int(&f, at, name)
    }

    pub fn bool_field(&self, val: &Value, name: &str, at: Span) -> Result<bool, CoreDiagnostic> {
        let f = self.field(val, name, at)?;
        self.bool_val(&f, at, name)
    }

    pub fn str_field(&self, val: &Value, name: &str, at: Span) -> Result<String, CoreDiagnostic> {
        let f = self.field(val, name, at)?;
        self.str_val(&f, at, name)
    }

    pub fn ints_field(&self, val: &Value, name: &str, at: Span) -> Result<Vec<i64>, CoreDiagnostic> {
        let f = self.field(val, name, at)?;
        self.ints(&f, at, name)
    }

    pub fn strs_field(&self, val: &Value, name: &str, at: Span) -> Result<Vec<String>, CoreDiagnostic> {
        let f = self.field(val, name, at)?;
        self.strs(&f, at, name)
    }

    pub fn global(&self, val: &Value, at: Span) -> Result<&'a Decl, CoreDiagnostic> {
        if val.kind == ValueKind::Global
            && let Some(d) = self.view.decl(&val.name)
        {
            return Ok(d);
        }
        Err(decode_fail(self.code, val, at, "function name"))
    }
}

// ---------------------------------------------------------------------------
// Trace Extractor
// ---------------------------------------------------------------------------

struct Extractor<'a, 'e> {
    md: &'a ModuleData,
    tables: &'a ViewTables,
    eval: &'e mut CoreEvaluator<'a>,
    env: DetHashMap<String, usize>,
    consts: DetHashMap<String, Value>,
    events: Vec<Event>,
    guards: Vec<Guard>,
    branches: usize,
}

impl<'a, 'e> Extractor<'a, 'e> {
    fn new(md: &'a ModuleData, tables: &'a ViewTables, eval: &'e mut CoreEvaluator<'a>) -> Self {
        Self {
            md,
            tables,
            eval,
            env: det_map(),
            consts: det_map(),
            events: Vec::new(),
            guards: Vec::new(),
            branches: 0,
        }
    }

    fn walk(&mut self, t: &Term) -> Option<usize> {
        match t.kind {
            TermKind::Var => return self.env.get(&t.name).copied(),
            TermKind::Let => {
                if t.args.len() != 2 {
                    return None;
                }
                let name = t
                    .binds
                    .first()
                    .map(|b| b.name.clone())
                    .unwrap_or_default();
                let bound = self.walk(&t.args[0]);
                let cv = if bound.is_none() {
                    self.eval.closed(&t.args[0], &self.consts)
                } else {
                    None
                };
                let saved_ref = self.env.remove(&name);
                let saved_const = self.consts.remove(&name);
                if !name.is_empty() {
                    if let Some(idx) = bound {
                        self.env.insert(name.clone(), idx);
                    }
                    if let Some(v) = cv {
                        self.consts.insert(name.clone(), v);
                    }
                }
                let r = self.walk(&t.args[1]);
                self.env.remove(&name);
                self.consts.remove(&name);
                if let Some(idx) = saved_ref {
                    self.env.insert(name.clone(), idx);
                }
                if let Some(v) = saved_const {
                    self.consts.insert(name, v);
                }
                return r;
            }
            TermKind::Perform => {
                let (eff, op_name) = operation_parts(&t.name);
                let operation = self
                    .tables
                    .decls
                    .get(eff)
                    .map(|&i| &self.md.decls[i])
                    .filter(|d| d.kind == "effect")
                    .and_then(|d| d.ops.iter().find(|o| o.name == op_name).cloned());
                let values: Vec<Value> = t.args.iter().map(|a| self.value(a)).collect();
                self.events.push(Event {
                    effect: eff.to_string(),
                    op: op_name.to_string(),
                    label: t.name.clone(),
                    instance: t.binds.clone(),
                    operation,
                    values,
                    ty: t.ty.as_deref().cloned(),
                    span: t.span,
                    term: t.clone(),
                    guards: self.guards.clone(),
                });
                return Some(self.events.len() - 1);
            }
            TermKind::If => {
                if t.args.len() != 3 {
                    return None;
                }
                self.walk(&t.args[0]);
                let id = self.branches;
                self.branches += 1;
                for arm in 0..2 {
                    self.guards.push(Guard { branch: id, arm });
                    self.walk(&t.args[1 + arm]);
                    self.guards.pop();
                }
                return None;
            }
            TermKind::Match => {
                for a in &t.args {
                    self.walk(a);
                }
                let id = self.branches;
                self.branches += 1;
                for (arm, c) in t.cases.iter().enumerate() {
                    self.guards.push(Guard { branch: id, arm });
                    let mut pvars = Vec::new();
                    if let Some(p) = &c.pattern {
                        collect_pattern_vars(p, &mut pvars);
                    }
                    let saved = self.shadow(&pvars);
                    if let Some(body) = c.body.as_deref() {
                        self.walk(body);
                    }
                    self.restore(saved);
                    self.guards.pop();
                }
                return None;
            }
            _ => {}
        }

        let bound: Vec<String> = t.binds.iter().map(|b| b.name.clone()).collect();
        let saved = self.shadow(&bound);
        for a in &t.args {
            self.walk(a);
        }
        for c in &t.cases {
            let mut pvars = Vec::new();
            if let Some(p) = &c.pattern {
                collect_pattern_vars(p, &mut pvars);
            }
            let inner_saved = self.shadow(&pvars);
            if let Some(body) = c.body.as_deref() {
                self.walk(body);
            }
            self.restore(inner_saved);
        }
        self.restore(saved);
        None
    }

    fn shadow(&mut self, names: &[String]) -> Vec<(String, Option<usize>, Option<Value>)> {
        let mut hidden = Vec::new();
        for n in names {
            let r = self.env.remove(n);
            let v = self.consts.remove(n);
            if r.is_some() || v.is_some() {
                hidden.push((n.clone(), r, v));
            }
        }
        hidden
    }

    fn restore(&mut self, hidden: Vec<(String, Option<usize>, Option<Value>)>) {
        for (n, r, v) in hidden {
            if let Some(idx) = r {
                self.env.insert(n.clone(), idx);
            }
            if let Some(val) = v {
                self.consts.insert(n, val);
            }
        }
    }

    fn value(&mut self, t: &Term) -> Value {
        if let Some(v) = self.eval.closed(t, &self.consts) {
            return v;
        }
        if let Some(r) = self.walk(t) {
            return Value {
                kind: ValueKind::Ref,
                event_ref: r,
                ty: t.ty.as_deref().cloned(),
                term: Some(t.clone()),
                span: t.span,
                ..Value::default()
            };
        }
        if t.kind == TermKind::Var
            && let Some(&idx) = self.tables.decls.get(&t.name)
        {
            let d = &self.md.decls[idx];
            if d.kind == "fn" && !d.params.is_empty() {
                return Value {
                    kind: ValueKind::Global,
                    name: t.name.clone(),
                    ty: t.ty.as_deref().cloned(),
                    term: Some(t.clone()),
                    span: t.span,
                    ..Value::default()
                };
            }
        }
        Value {
            kind: ValueKind::Term,
            ty: t.ty.as_deref().cloned(),
            term: Some(t.clone()),
            span: t.span,
            ..Value::default()
        }
    }
}

fn collect_pattern_vars(p: &Pattern, out: &mut Vec<String>) {
    if p.kind == PatternKind::Var {
        out.push(p.name.clone());
    }
    for a in &p.args {
        collect_pattern_vars(a, out);
    }
}

/// Splits an operation label (`Reader<Int>.ask` or `std::io::Io.read`) into
/// `(effect_without_instance_args, op_name)`.
pub fn operation_parts(label: &str) -> (&str, &str) {
    let (eff, op) = split_label(label);
    let eff = match eff.find('<') {
        Some(i) => &eff[..i],
        None => eff,
    };
    (eff, op)
}

// ---------------------------------------------------------------------------
// Bounded CORE Constant Evaluator + HandlingEvaluator
// ---------------------------------------------------------------------------

/// Performed operation passed to a [`DomainView::handling_evaluator`] handler.
#[derive(Debug, Clone)]
pub struct Perform {
    pub effect: String,
    pub op: String,
    pub args: Vec<Value>,
    pub span: Span,
}

/// Reusable CORE constant/handled evaluator over a [`DomainView`].
pub struct Evaluator<'a> {
    inner: CoreEvaluator<'a>,
}

impl<'a> Evaluator<'a> {
    /// Evaluates `t` with `env` binding free local variables.
    pub fn eval(&mut self, t: &Term, env: &DetHashMap<String, Value>) -> Option<Value> {
        self.inner.closed(t, env)
    }

    /// Applies a function value (`Global` or lambda `Term`) to `args`.
    pub fn apply(&mut self, f: Value, args: &[Value]) -> Option<Value> {
        let mut env = hi_base::det_map_with_capacity(args.len() + 1);
        env.insert("f%".to_string(), f);
        let mut app_args = Vec::with_capacity(args.len() + 1);
        app_args.push(Term {
            kind: TermKind::Var,
            name: "f%".to_string(),
            ..Term::default()
        });
        for (i, a) in args.iter().enumerate() {
            let name = format!("a%{i}");
            env.insert(name.clone(), a.clone());
            app_args.push(Term {
                kind: TermKind::Var,
                name,
                ..Term::default()
            });
        }
        let app = Term {
            kind: TermKind::App,
            args: app_args,
            ..Term::default()
        };
        self.inner.closed(&app, &env)
    }
}

struct CoreEvaluator<'a> {
    md: &'a ModuleData,
    tables: &'a ViewTables,
    globals: DetHashMap<String, Option<Value>>,
    active: DetHashSet<String>,
    fuel: usize,
    depth: usize,
    handler: Option<Box<dyn FnMut(Perform) -> Option<Value> + 'a>>,
    handles: DetHashSet<String>,
}

const MAX_CORE_EVAL_DEPTH: usize = 256;

impl<'a> CoreEvaluator<'a> {
    fn new(md: &'a ModuleData, tables: &'a ViewTables) -> Self {
        Self {
            md,
            tables,
            globals: det_map(),
            active: det_set(),
            fuel: EVAL_FUEL,
            depth: 0,
            handler: None,
            handles: det_set(),
        }
    }

    fn with_handler(
        md: &'a ModuleData,
        tables: &'a ViewTables,
        handles: DetHashSet<String>,
        handler: Box<dyn FnMut(Perform) -> Option<Value> + 'a>,
    ) -> Self {
        Self {
            md,
            tables,
            globals: det_map(),
            active: det_set(),
            fuel: EVAL_FUEL,
            depth: 0,
            handler: Some(handler),
            handles,
        }
    }

    fn handled(&self, r: &Row) -> bool {
        if self.handler.is_none() || !r.tail.is_empty() {
            return false;
        }
        for l in &r.labels {
            let (eff, _) = operation_parts(l);
            let base = if eff.is_empty() {
                match l.find('<') {
                    Some(i) => &l[..i],
                    None => l.as_str(),
                }
            } else {
                eff
            };
            let short = base_name(base);
            if !self.handles.contains(base) && !self.handles.contains(short) {
                return false;
            }
        }
        true
    }

    fn closed(&mut self, t: &Term, locals: &DetHashMap<String, Value>) -> Option<Value> {
        self.fuel = EVAL_FUEL;
        self.depth = 0;
        self.eval(t, locals)
    }

    fn step(&mut self) -> bool {
        if self.fuel == 0 {
            return false;
        }
        self.fuel -= 1;
        true
    }

    fn eval(&mut self, t: &Term, env: &DetHashMap<String, Value>) -> Option<Value> {
        if self.depth >= MAX_CORE_EVAL_DEPTH || !self.step() {
            return None;
        }
        self.depth += 1;
        let res = self.eval_inner(t, env);
        self.depth -= 1;
        res
    }

    fn eval_inner(&mut self, t: &Term, env: &DetHashMap<String, Value>) -> Option<Value> {
        match t.kind {
            TermKind::Lit => eval_literal(t),
            TermKind::Var => {
                if let Some(v) = env.get(&t.name) {
                    return Some(v.clone());
                }
                if let Some(info) = self.tables.ctors.get(&t.name) {
                    let ctor = &self.md.decls[info.data_idx].ctors[info.ctor_idx];
                    let (arity, _) = ctor_arity(ctor.ty.as_deref());
                    if arity == 0 {
                        return Some(Value {
                            kind: ValueKind::Ctor,
                            name: t.name.clone(),
                            ty: t.ty.as_deref().cloned(),
                            term: Some(t.clone()),
                            span: t.span,
                            ..Value::default()
                        });
                    }
                    return None;
                }
                if let Some(&idx) = self.tables.decls.get(&t.name) {
                    let d = &self.md.decls[idx];
                    if d.kind == "fn" && !d.params.is_empty() {
                        return Some(Value {
                            kind: ValueKind::Global,
                            name: t.name.clone(),
                            ty: t.ty.as_deref().cloned(),
                            term: Some(t.clone()),
                            span: t.span,
                            ..Value::default()
                        });
                    }
                }
                self.eval_global(&t.name)
            }
            TermKind::App => {
                if t.args.is_empty() {
                    return None;
                }
                if t.args[0].kind != TermKind::Var {
                    let f = self.eval(&t.args[0], env)?;
                    return self.apply_values(f, &t.args[1..], env);
                }
                let head = t.args[0].name.as_str();
                let args = &t.args[1..];
                if head == "string_eq" && args.len() == 2 {
                    let a = self.eval(&args[0], env)?;
                    let b = self.eval(&args[1], env)?;
                    if a.kind != ValueKind::Str || b.kind != ValueKind::Str {
                        return None;
                    }
                    return Some(Value {
                        kind: ValueKind::Bool,
                        bool_val: a.str_val == b.str_val,
                        ty: t.ty.as_deref().cloned(),
                        term: Some(t.clone()),
                        span: t.span,
                        ..Value::default()
                    });
                }
                if head == "string_len" && args.len() == 1 {
                    let a = self.eval(&args[0], env)?;
                    if a.kind != ValueKind::Str {
                        return None;
                    }
                    return Some(Value {
                        kind: ValueKind::Int,
                        int: a.str_val.len() as i64,
                        ty: t.ty.as_deref().cloned(),
                        term: Some(t.clone()),
                        span: t.span,
                        ..Value::default()
                    });
                }
                if let Some(f) = env.get(head).cloned() {
                    return self.apply(f, args, env);
                }
                if let Some(&info) = self.tables.ctors.get(head) {
                    return self.construct(t, info, args, env);
                }
                self.call(head, args, env)
            }
            TermKind::Let => {
                if t.args.len() != 2 || t.binds.is_empty() {
                    return None;
                }
                let b = self.eval(&t.args[0], env)?;
                let mut inner = env.clone();
                inner.insert(t.binds[0].name.clone(), b);
                self.eval(&t.args[1], &inner)
            }
            TermKind::If => {
                if t.args.len() != 3 {
                    return None;
                }
                let cond = self.eval(&t.args[0], env)?;
                if cond.kind != ValueKind::Bool {
                    return None;
                }
                if cond.bool_val {
                    self.eval(&t.args[1], env)
                } else {
                    self.eval(&t.args[2], env)
                }
            }
            TermKind::Match => {
                if t.args.len() != 1 {
                    return None;
                }
                let scrut = self.eval(&t.args[0], env)?;
                for c in &t.cases {
                    let Some(pat) = c.pattern.as_ref() else {
                        continue;
                    };
                    let Some(body) = c.body.as_deref() else {
                        continue;
                    };
                    if let Some(bound) = match_pattern(pat, &scrut, env) {
                        return self.eval(body, &bound);
                    }
                }
                None
            }
            TermKind::Prim => self.eval_prim(t, env),
            TermKind::Lam => Some(Value {
                kind: ValueKind::Term,
                term: Some(t.clone()),
                ty: t.ty.as_deref().cloned(),
                span: t.span,
                closure: env.clone(),
                ..Value::default()
            }),
            TermKind::Perform => {
                let (eff, op) = operation_parts(&t.name);
                if self.handler.is_none()
                    || (!self.handles.contains(eff) && !self.handles.contains(base_name(eff)))
                {
                    return None;
                }
                let mut evaluated = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    evaluated.push(self.eval(a, env)?);
                }
                let p = Perform {
                    effect: eff.to_string(),
                    op: op.to_string(),
                    args: evaluated,
                    span: t.span,
                };
                self.handler.as_mut().and_then(|h| h(p))
            }
            TermKind::Unit => Some(Value {
                kind: ValueKind::Ctor,
                name: "Unit".to_string(),
                ty: t.ty.as_deref().cloned(),
                term: Some(t.clone()),
                span: t.span,
                ..Value::default()
            }),
            _ => None,
        }
    }

    fn apply(&mut self, f: Value, args: &[Term], env: &DetHashMap<String, Value>) -> Option<Value> {
        match f.kind {
            ValueKind::Global => self.call(&f.name, args, env),
            ValueKind::Term => {
                let lam = f.term.as_ref()?;
                if lam.kind != TermKind::Lam || lam.args.len() != 1 {
                    return None;
                }
                if args.len() < lam.binds.len() {
                    return None;
                }
                let mut inner = f.closure.clone();
                for (i, b) in lam.binds.iter().enumerate() {
                    let a = self.eval(&args[i], env)?;
                    inner.insert(b.name.clone(), a);
                }
                let r = self.eval(&lam.args[0], &inner)?;
                if args.len() == lam.binds.len() {
                    Some(r)
                } else {
                    self.apply_values(r, &args[lam.binds.len()..], env)
                }
            }
            _ => None,
        }
    }

    fn apply_values(
        &mut self,
        f: Value,
        args: &[Term],
        env: &DetHashMap<String, Value>,
    ) -> Option<Value> {
        if !self.step() {
            return None;
        }
        self.apply(f, args, env)
    }

    fn eval_global(&mut self, name: &str) -> Option<Value> {
        if let Some(cached) = self.globals.get(name) {
            return cached.clone();
        }
        let &idx = self.tables.decls.get(name)?;
        let d = &self.md.decls[idx];
        if !self.pure_total(d) || !d.params.is_empty() || self.active.contains(name) {
            return None;
        }
        let body = d.body.as_deref()?;
        if !d.effect.labels.is_empty() {
            return self.eval(body, &det_map());
        }
        self.active.insert(name.to_string());
        let res = self.eval(body, &det_map()).map(|mut v| {
            if v.via.is_empty() {
                v.via = name.to_string();
            }
            v
        });
        self.active.remove(name);
        if res.is_some() || self.fuel > 0 {
            self.globals.insert(name.to_string(), res.clone());
        }
        res
    }

    fn pure_total(&self, d: &Decl) -> bool {
        if d.kind != "fn" || d.body.is_none() {
            return false;
        }
        if (!d.effect.labels.is_empty() || !d.effect.tail.is_empty()) && !self.handled(&d.effect) {
            return false;
        }
        if d.has_modifier("total") || d.has_modifier("instance") {
            return true;
        }
        if let Some(dot) = d.name.rfind('.')
            && dot > 0
            && let Some(&inst_idx) = self.tables.decls.get(&d.name[..dot])
        {
            return self.md.decls[inst_idx].has_modifier("instance");
        }
        false
    }

    fn construct(
        &mut self,
        t: &Term,
        info: CtorInfo,
        args: &[Term],
        env: &DetHashMap<String, Value>,
    ) -> Option<Value> {
        let ctor = &self.md.decls[info.data_idx].ctors[info.ctor_idx];
        let (arity, erased) = ctor_arity(ctor.ty.as_deref());
        if args.len() != arity {
            return None;
        }
        let mut params = Vec::new();
        let mut fields = Vec::new();
        for (i, a) in args.iter().enumerate() {
            if erased[i] {
                params.push(a.clone());
            } else {
                fields.push(self.eval(a, env)?);
            }
        }
        Some(Value {
            kind: ValueKind::Ctor,
            name: ctor.name.clone(),
            params,
            fields,
            ty: t.ty.as_deref().cloned(),
            term: Some(t.clone()),
            span: t.span,
            ..Value::default()
        })
    }

    fn call(
        &mut self,
        name: &str,
        args: &[Term],
        env: &DetHashMap<String, Value>,
    ) -> Option<Value> {
        let &idx = self.tables.decls.get(name)?;
        let d = &self.md.decls[idx];
        if !self.pure_total(d) || args.is_empty() {
            return None;
        }
        if d.params.len() < args.len() && !d.params.is_empty() {
            let f = self.call(name, &args[..d.params.len()], env)?;
            return self.apply_values(f, &args[d.params.len()..], env);
        }
        if d.params.len() != args.len() {
            return None;
        }
        let mut callee = hi_base::det_map_with_capacity(args.len());
        for (i, p) in d.params.iter().enumerate() {
            if p.mult == Mult::Erased {
                callee.insert(
                    p.name.clone(),
                    Value {
                        kind: ValueKind::Term,
                        term: Some(args[i].clone()),
                        span: args[i].span,
                        ..Value::default()
                    },
                );
            } else {
                let a = self.eval(&args[i], env)?;
                callee.insert(p.name.clone(), a);
            }
        }
        let body = d.body.as_deref()?;
        self.eval(body, &callee)
    }

    fn eval_prim(&mut self, t: &Term, env: &DetHashMap<String, Value>) -> Option<Value> {
        if t.args.len() != 2 {
            return None;
        }
        let a = self.eval(&t.args[0], env)?;
        let b = self.eval(&t.args[1], env)?;
        let mut out = Value {
            ty: t.ty.as_deref().cloned(),
            term: Some(t.clone()),
            span: t.span,
            ..Value::default()
        };
        if a.kind == ValueKind::Bool && b.kind == ValueKind::Bool {
            out.kind = ValueKind::Bool;
            out.bool_val = match t.name.as_str() {
                "&&" | "∧" => a.bool_val && b.bool_val,
                "||" | "∨" => a.bool_val || b.bool_val,
                "=" | "==" | "≡" => a.bool_val == b.bool_val,
                "≠" | "!=" => a.bool_val != b.bool_val,
                _ => return None,
            };
            return Some(out);
        }
        if !matches!(a.kind, ValueKind::Int | ValueKind::Nat)
            || !matches!(b.kind, ValueKind::Int | ValueKind::Nat)
        {
            return None;
        }
        let (x, y) = (a.int, b.int);
        match t.name.as_str() {
            "=" | "==" | "≡" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x == y;
                return Some(out);
            }
            "≠" | "!=" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x != y;
                return Some(out);
            }
            "<" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x < y;
                return Some(out);
            }
            "≤" | "<=" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x <= y;
                return Some(out);
            }
            ">" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x > y;
                return Some(out);
            }
            "≥" | ">=" => {
                out.kind = ValueKind::Bool;
                out.bool_val = x >= y;
                return Some(out);
            }
            _ => {}
        }
        let r = match t.name.as_str() {
            "+" => x.checked_add(y)?,
            "-" => x.checked_sub(y)?,
            "*" => x.checked_mul(y)?,
            "/" | DIV_UNCHECKED => x.checked_div(y)?,
            "%" | MOD_UNCHECKED => x.checked_rem(y)?,
            PRIM_ADD_WRAP => x.wrapping_add(y),
            PRIM_SUB_WRAP => x.wrapping_sub(y),
            PRIM_MUL_WRAP => x.wrapping_mul(y),
            "&" => x & y,
            "|" => x | y,
            "^" => x ^ y,
            _ => return None,
        };
        let is_nat = is_nat_term(t.ty.as_deref())
            || (a.kind == ValueKind::Nat && b.kind == ValueKind::Nat && r >= 0);
        out.kind = if is_nat { ValueKind::Nat } else { ValueKind::Int };
        out.int = r;
        Some(out)
    }
}

fn eval_literal(t: &Term) -> Option<Value> {
    let mut v = Value {
        ty: t.ty.as_deref().cloned(),
        term: Some(t.clone()),
        span: t.span,
        ..Value::default()
    };
    match t.name.as_str() {
        "int" | "nat" => {
            let n = parse_i64(&t.text).or_else(|| i64::try_from(t.value).ok())?;
            v.kind = if t.name == "nat" || is_nat_term(t.ty.as_deref()) {
                ValueKind::Nat
            } else {
                ValueKind::Int
            };
            v.int = n;
        }
        "bool" => {
            v.kind = ValueKind::Bool;
            v.bool_val = t.text == "true";
        }
        "string" => {
            v.kind = ValueKind::Str;
            v.str_val = t.text.clone();
        }
        _ => return None,
    }
    Some(v)
}

fn parse_i64(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        i64::from_str_radix(oct, 8).ok()
    } else {
        s.parse::<i64>().ok()
    }
}

fn is_nat_term(mut t: Option<&Term>) -> bool {
    while let Some(cur) = t {
        if cur.kind == TermKind::Refine {
            t = cur.args.first();
        } else {
            return cur.kind == TermKind::Con && cur.name == "Nat";
        }
    }
    false
}

fn ctor_arity(mut ty: Option<&Term>) -> (usize, Vec<bool>) {
    let mut erased = Vec::new();
    while let Some(t) = ty {
        if t.kind != TermKind::Pi {
            break;
        }
        for b in &t.binds {
            erased.push(b.mult == Mult::Erased);
        }
        ty = t.args.first();
    }
    (erased.len(), erased)
}

/// Matches a CORE [`Pattern`] against an evaluated [`Value`], returning the extended environment.
pub fn match_pattern(
    p: &Pattern,
    v: &Value,
    env: &DetHashMap<String, Value>,
) -> Option<DetHashMap<String, Value>> {
    match p.kind {
        PatternKind::Wildcard => Some(env.clone()),
        PatternKind::Var => {
            let mut next = env.clone();
            next.insert(p.name.clone(), v.clone());
            Some(next)
        }
        PatternKind::Literal => {
            let matched = match v.kind {
                ValueKind::Int | ValueKind::Nat => parse_i64(&p.lit) == Some(v.int),
                ValueKind::Bool => p.lit == if v.bool_val { "true" } else { "false" },
                ValueKind::Str => p.lit == v.str_val || p.lit == format!("{:?}", v.str_val),
                _ => false,
            };
            matched.then(|| env.clone())
        }
        PatternKind::Ctor => {
            if v.kind == ValueKind::Bool
                && p.args.is_empty()
                && (p.name == "true" || p.name == "false")
            {
                let want = p.name == "true";
                return (want == v.bool_val).then(|| env.clone());
            }
            if v.kind != ValueKind::Ctor || v.name != p.name {
                return None;
            }
            let args = if p.implicit <= p.args.len() {
                &p.args[p.implicit..]
            } else {
                &p.args[..]
            };
            if args.len() != v.fields.len() {
                return None;
            }
            let mut cur = env.clone();
            for (pat, field) in args.iter().zip(&v.fields) {
                cur = match_pattern(pat, field, &cur)?;
            }
            Some(cur)
        }
        _ => None,
    }
}
