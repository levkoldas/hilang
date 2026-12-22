//! Hash-consed typed Data-Flow Graph (`Dfg`) over pure, total HILANG CORE functions.
//!
//! Parameters, literals, primitive operators, conditionals, array/matrix/bit builtins,
//! and calls to total pure functions become topologically ordered nodes with structural
//! common-subexpression sharing. Used by polyhedral, CGRA, HLS, ZK, FHE, MPC, SNN,
//! and analog hardware lowering passes.

use std::fmt;

use hi_base::{DetHashMap, Mult, Span, det_map};
use hi_kernel::ast::{CoreDiagnostic, Decl, ModuleData, Term, TermKind};

use crate::view::diagnostic;

/// Diagnostic code emitted when a function cannot be represented as a DFG.
pub const DFG_CODE: &str = "domain-dfg";

/// Classifies a [`DfgNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DfgKind {
    Param,
    Const,
    Prim,
    Select,
    Builtin,
    Call,
}

impl DfgKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Param => "param",
            Self::Const => "const",
            Self::Prim => "prim",
            Self::Select => "select",
            Self::Builtin => "builtin",
            Self::Call => "call",
        }
    }
}

impl fmt::Display for DfgKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One node in a [`Dfg`].
#[derive(Debug, Clone)]
pub struct DfgNode {
    pub kind: DfgKind,
    pub op: String,
    pub args: Vec<usize>,
    pub value: i64,
    pub name: String,
    pub ty: Option<Term>,
    pub span: Span,
}

/// Hash-consed data-flow graph of a pure total function (topologically ordered).
#[derive(Debug, Clone)]
pub struct Dfg {
    pub decl: String,
    pub params: Vec<usize>,
    pub nodes: Vec<DfgNode>,
    pub result: usize,
    pub span: Span,
}

impl Dfg {
    /// Builds the hash-consed data-flow graph of function `d` in `md`.
    pub fn build(md: &ModuleData, d: &Decl) -> Result<Self, CoreDiagnostic> {
        if d.kind != "fn" || d.body.is_none() {
            return Err(diagnostic(
                DFG_CODE,
                d.span,
                format!("{} is not a function with a body", d.name),
            ));
        }
        if !d.has_modifier("total") {
            return Err(diagnostic(
                DFG_CODE,
                d.span,
                format!(
                    "{} is not total: only total functions have a data-flow graph",
                    d.name
                ),
            ));
        }
        if !d.effect.is_empty() {
            return Err(diagnostic(
                DFG_CODE,
                d.span,
                format!(
                    "{} performs {}: only effect-free functions have a data-flow graph",
                    d.name, d.effect
                ),
            ));
        }

        let mut builder = DfgBuilder {
            md,
            g: Self {
                decl: d.name.clone(),
                params: Vec::new(),
                nodes: Vec::new(),
                result: 0,
                span: d.span,
            },
            shared: det_map(),
        };
        let mut env: DetHashMap<String, usize> = det_map();
        for p in &d.params {
            if p.mult == Mult::Erased {
                continue;
            }
            let id = builder.add(
                DfgNode {
                    kind: DfgKind::Param,
                    op: String::new(),
                    args: Vec::new(),
                    value: 0,
                    name: p.name.clone(),
                    ty: p.ty.as_deref().cloned(),
                    span: p.span,
                },
                false,
            );
            env.insert(p.name.clone(), id);
            builder.g.params.push(id);
        }
        let body = d.body.as_deref().expect("checked above");
        builder.g.result = builder.build_node(body, &env)?;
        Ok(builder.g)
    }

    /// Evaluates the DFG with concrete integer inputs corresponding to `self.params`.
    pub fn eval(&self, inputs: &[i64]) -> Option<i64> {
        let mut vals = vec![0i64; self.nodes.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            vals[i] = match node.kind {
                DfgKind::Param => {
                    let pos = self.params.iter().position(|&p| p == i)?;
                    *inputs.get(pos)?
                }
                DfgKind::Const => node.value,
                DfgKind::Select => {
                    if node.args.len() != 3 {
                        return None;
                    }
                    if vals[node.args[0]] != 0 {
                        vals[node.args[1]]
                    } else {
                        vals[node.args[2]]
                    }
                }
                DfgKind::Prim => {
                    if node.args.len() != 2 {
                        return None;
                    }
                    let (a, b) = (vals[node.args[0]], vals[node.args[1]]);
                    match node.op.as_str() {
                        "+" => a.checked_add(b)?,
                        "-" => a.checked_sub(b)?,
                        "*" => a.checked_mul(b)?,
                        "/" => a.checked_div(b)?,
                        "%" => a.checked_rem(b)?,
                        "&" => a & b,
                        "|" => a | b,
                        "^" => a ^ b,
                        "=" | "==" | "≡" => i64::from(a == b),
                        "≠" | "!=" => i64::from(a != b),
                        "<" => i64::from(a < b),
                        "≤" | "<=" => i64::from(a <= b),
                        ">" => i64::from(a > b),
                        "≥" | ">=" => i64::from(a >= b),
                        "&&" | "∧" => i64::from(a != 0 && b != 0),
                        "||" | "∨" => i64::from(a != 0 || b != 0),
                        _ => return None,
                    }
                }
                DfgKind::Builtin | DfgKind::Call => return None,
            };
        }
        vals.get(self.result).copied()
    }

    /// Counts arithmetic/primitive operations in the DFG.
    pub fn op_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| matches!(n.kind, DfgKind::Prim | DfgKind::Select | DfgKind::Builtin))
            .count()
    }

    /// Computes critical-path depth of the DFG.
    pub fn depth(&self) -> usize {
        let mut d = vec![0usize; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate() {
            let max_arg = n.args.iter().map(|&a| d[a]).max().unwrap_or(0);
            d[i] = match n.kind {
                DfgKind::Param | DfgKind::Const => 0,
                _ => max_arg + 1,
            };
        }
        d.get(self.result).copied().unwrap_or(0)
    }
}

struct DfgBuilder<'a> {
    md: &'a ModuleData,
    g: Dfg,
    shared: DetHashMap<String, usize>,
}

impl<'a> DfgBuilder<'a> {
    fn add(&mut self, n: DfgNode, share: bool) -> usize {
        let key = if share {
            let ty_str = n.ty.as_ref().map_or_else(String::new, ToString::to_string);
            let mut k = format!("{} {} {} {}", n.kind, n.op, n.value, ty_str);
            for &a in &n.args {
                k.push(',');
                k.push_str(&a.to_string());
            }
            if let Some(&id) = self.shared.get(&k) {
                return id;
            }
            Some(k)
        } else {
            None
        };
        let id = self.g.nodes.len();
        self.g.nodes.push(n);
        if let Some(k) = key {
            self.shared.insert(k, id);
        }
        id
    }

    fn decl(&self, name: &str) -> Option<&'a Decl> {
        self.md.decls.iter().find(|d| d.name == name)
    }

    fn callable(&self, d: &Decl, span: Span) -> Result<(), CoreDiagnostic> {
        if !d.has_modifier("total") {
            return Err(diagnostic(
                DFG_CODE,
                span,
                format!("{} is not total: data-flow graphs call only total functions", d.name),
            ));
        }
        if !d.effect.is_empty() {
            return Err(diagnostic(
                DFG_CODE,
                span,
                format!(
                    "{} performs {}: data-flow graphs call only effect-free functions",
                    d.name, d.effect
                ),
            ));
        }
        Ok(())
    }

    fn operands(&mut self, ts: &[Term], env: &DetHashMap<String, usize>) -> Result<Vec<usize>, CoreDiagnostic> {
        let mut out = Vec::with_capacity(ts.len());
        for a in ts {
            out.push(self.build_node(a, env)?);
        }
        Ok(out)
    }

    fn build_node(
        &mut self,
        t: &Term,
        env: &DetHashMap<String, usize>,
    ) -> Result<usize, CoreDiagnostic> {
        match t.kind {
            TermKind::Lit => {
                let v = match t.name.as_str() {
                    "int" | "nat" => t
                        .text
                        .trim()
                        .parse::<i64>()
                        .ok()
                        .or_else(|| i64::try_from(t.value).ok())
                        .ok_or_else(|| {
                            diagnostic(DFG_CODE, t.span, format!("literal {} is out of range", t.text))
                        })?,
                    "bool" => i64::from(t.text == "true"),
                    _ => {
                        return Err(diagnostic(
                            DFG_CODE,
                            t.span,
                            format!("a {} literal is not a data-flow value", t.name),
                        ));
                    }
                };
                Ok(self.add(
                    DfgNode {
                        kind: DfgKind::Const,
                        op: String::new(),
                        args: Vec::new(),
                        value: v,
                        name: String::new(),
                        ty: t.ty.as_deref().cloned(),
                        span: t.span,
                    },
                    true,
                ))
            }
            TermKind::Var => {
                if let Some(&id) = env.get(&t.name) {
                    return Ok(id);
                }
                if let Some(d) = self.decl(&t.name)
                    && d.kind == "fn"
                    && d.params.is_empty()
                {
                    self.callable(d, t.span)?;
                    return Ok(self.add(
                        DfgNode {
                            kind: DfgKind::Call,
                            op: d.name.clone(),
                            args: Vec::new(),
                            value: 0,
                            name: String::new(),
                            ty: t.ty.as_deref().cloned(),
                            span: t.span,
                        },
                        true,
                    ));
                }
                Err(diagnostic(
                    DFG_CODE,
                    t.span,
                    format!(
                        "{} is not a parameter, a let binding or a constant",
                        t.name
                    ),
                ))
            }
            TermKind::Let => {
                if t.args.len() != 2 || t.binds.is_empty() {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!("{} is not an arithmetic, array or call node", t.kind),
                    ));
                }
                let v = self.build_node(&t.args[0], env)?;
                let mut inner = env.clone();
                inner.insert(t.binds[0].name.clone(), v);
                self.build_node(&t.args[1], &inner)
            }
            TermKind::Prim => {
                let args = self.operands(&t.args, env)?;
                Ok(self.add(
                    DfgNode {
                        kind: DfgKind::Prim,
                        op: t.name.clone(),
                        args,
                        value: 0,
                        name: String::new(),
                        ty: t.ty.as_deref().cloned(),
                        span: t.span,
                    },
                    true,
                ))
            }
            TermKind::If => {
                if t.args.len() != 3 {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!("{} is not an arithmetic, array or call node", t.kind),
                    ));
                }
                let args = self.operands(&t.args, env)?;
                Ok(self.add(
                    DfgNode {
                        kind: DfgKind::Select,
                        op: String::new(),
                        args,
                        value: 0,
                        name: String::new(),
                        ty: t.ty.as_deref().cloned(),
                        span: t.span,
                    },
                    true,
                ))
            }
            TermKind::App => {
                let Some(head_term) = t.args.first() else {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!("{} is not an arithmetic, array or call node", t.kind),
                    ));
                };
                if head_term.kind != TermKind::Var {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!("{} is not an arithmetic, array or call node", t.kind),
                    ));
                }
                let head = head_term.name.as_str();
                if env.contains_key(head) {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!(
                            "{head} is a local function: higher-order code has no data-flow graph"
                        ),
                    ));
                }
                let runtime: Vec<Term> = t.args[1..]
                    .iter()
                    .filter(|a| !a.is_type())
                    .cloned()
                    .collect();
                let args = self.operands(&runtime, env)?;
                if is_dfg_builtin(head) && self.decl(head).is_none() {
                    return Ok(self.add(
                        DfgNode {
                            kind: DfgKind::Builtin,
                            op: head.to_string(),
                            args,
                            value: 0,
                            name: String::new(),
                            ty: t.ty.as_deref().cloned(),
                            span: t.span,
                        },
                        true,
                    ));
                }
                let Some(d) = self.decl(head) else {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!(
                            "{head} is not a function: constructors and data have no data-flow graph"
                        ),
                    ));
                };
                if d.kind != "fn" {
                    return Err(diagnostic(
                        DFG_CODE,
                        t.span,
                        format!(
                            "{head} is not a function: constructors and data have no data-flow graph"
                        ),
                    ));
                }
                self.callable(d, t.span)?;
                Ok(self.add(
                    DfgNode {
                        kind: DfgKind::Call,
                        op: head.to_string(),
                        args,
                        value: 0,
                        name: String::new(),
                        ty: t.ty.as_deref().cloned(),
                        span: t.span,
                    },
                    true,
                ))
            }
            _ => Err(diagnostic(
                DFG_CODE,
                t.span,
                format!("{} is not an arithmetic, array or call node", t.kind),
            )),
        }
    }
}

/// Returns whether `name` is an arithmetic, array, matrix, or bit builtin recognized by DFG.
pub fn is_dfg_builtin(name: &str) -> bool {
    matches!(
        name,
        "array_new"
            | "array_get"
            | "array_get_unchecked"
            | "array_get_last"
            | "array_get_last_unchecked"
            | "array_set"
            | "array_set_unchecked"
            | "array_set_in_place"
            | "array_set_in_place_unchecked"
            | "array_len"
            | "array_copy"
            | "matrix_new"
            | "matrix_get"
            | "matrix_set"
            | "matrix_mul"
            | "matrix_add"
            | "matrix_transpose"
            | "matrix_rows"
            | "matrix_cols"
            | "popcount"
            | "clz"
            | "ctz"
            | "shl"
            | "shr"
            | "ashr"
            | "rotl"
            | "rotr"
            | "bit_and"
            | "bit_or"
            | "bit_xor"
            | "bit_not"
            | "abs"
            | "min"
            | "max"
            | "clamp"
            | "neg"
            | "not"
            | "select"
    )
}
