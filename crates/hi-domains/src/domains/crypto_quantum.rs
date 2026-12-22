//! Cryptography & Quantum domain family (`protocol`, `quantum`, `tee`, `zk`).
//!
//! Implements 4 domain tables, 37 domain passes, and 10 `--emit` artifact emitters:
//! - `protocol` (8 passes, 1 emitter: `proverif`)
//! - `quantum` (17 passes, 4 emitters: `qasm`, `qnode`, `magic`, `surface`)
//! - `tee` (8 passes, 0 emitters)
//! - `zk` (4 passes, 5 emitters: `r1cs`, `plonk`, `ivc`, `fhe`, `mpc`)

use crate::domain::DomainTable;

static TABLES: [&DomainTable; 4] = [
    &protocol::TABLE,
    &quantum::TABLE,
    &tee::TABLE,
    &zk::TABLE,
];

/// Returns all 4 Cryptography & Quantum domain tables.
pub fn tables() -> &'static [&'static DomainTable] {
    &TABLES
}

// ===========================================================================
// Domain 1: protocol (Dolev–Yao symbolic security protocols & ProVerif bridge)
// ===========================================================================

mod protocol {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt;

    use hi_base::Span;
    use hi_hash::CborValue;
    use hi_kernel::ast::{CoreDiagnostic, Term as CoreTerm, TermKind};

    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map, require_single,
    };
    use crate::external::{ExternalResult, ExternalStatus, run_external};
    use crate::view::{
        DomainView, Guard, Value, ValueKind, base_name, diagnostic, operation_parts,
    };

    pub const DIAG_CODE: &str = "domain-protocol";
    const SESSIONS: usize = 2;
    const MAX_RUNS: usize = 1 << 17;
    const ATTACKER_NAME: &str = "@e";

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/crypto_quantum.rs::protocol",
        subject: "",
        effects: Some(&["CryptoProtocol"]),
        passes: &[
            DomainPassSpec {
                name: "protocol-model-typecheck",
                class: DomainClass::Check,
                run: pass_typecheck,
            },
            DomainPassSpec {
                name: "dy-adversary-check",
                class: DomainClass::Check,
                run: pass_dy_adversary,
            },
            DomainPassSpec {
                name: "ifc-secret-proof",
                class: DomainClass::Check,
                run: pass_ifc_secret,
            },
            DomainPassSpec {
                name: "equiv-by-typing",
                class: DomainClass::Check,
                run: pass_equiv_by_typing,
            },
            DomainPassSpec {
                name: "tamarin-proverif-bridge",
                class: DomainClass::Artifact,
                run: pass_proverif_bridge,
            },
            DomainPassSpec {
                name: "computational-soundness",
                class: DomainClass::Check,
                run: pass_computational_soundness,
            },
            DomainPassSpec {
                name: "protocol-impl-verify",
                class: DomainClass::Check,
                run: pass_impl_verify,
            },
            DomainPassSpec {
                name: "fs-pcs-verify",
                class: DomainClass::Check,
                run: pass_fs_pcs,
            },
        ],
        emitters: &[DomainEmitterSpec {
            name: "proverif",
            emit: emit_proverif,
        }],
    };

    // --- Symbolic message terms & Dolev–Yao knowledge ---

    #[derive(Debug, Clone)]
    struct MsgTerm {
        fn_name: String,
        name: String,
        args: Vec<MsgTerm>,
        input: usize,
        span: Span,
    }

    impl MsgTerm {
        fn atom(name: impl Into<String>, span: Span) -> Self {
            Self {
                fn_name: String::new(),
                name: name.into(),
                args: Vec::new(),
                input: 0,
                span,
            }
        }

        fn app(fn_name: impl Into<String>, args: Vec<MsgTerm>, span: Span) -> Self {
            Self {
                fn_name: fn_name.into(),
                name: String::new(),
                args,
                input: 0,
                span,
            }
        }

        fn is_var(&self) -> bool {
            self.fn_name.is_empty() && self.name.starts_with('?')
        }
    }

    impl fmt::Display for MsgTerm {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            if self.input > 0 {
                f.write_str("input")?;
                for _ in 0..self.input {
                    f.write_str("'")?;
                }
                return Ok(());
            }
            if self.fn_name.is_empty() {
                return f.write_str(&self.name);
            }
            write!(f, "{}(", self.fn_name)?;
            for (i, a) in self.args.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{a}")?;
            }
            f.write_str(")")
        }
    }

    fn normalize(mut t: MsgTerm) -> MsgTerm {
        t.args = t.args.into_iter().map(normalize).collect();
        if t.fn_name != "exp" || t.args.is_empty() {
            return t;
        }
        let mut base = t.args.remove(0);
        let mut factors = t.args;
        while base.fn_name == "exp" && !base.args.is_empty() {
            let mut rest = base.args;
            base = rest.remove(0);
            factors.extend(rest);
        }
        factors.sort_by_key(ToString::to_string);
        let mut args = Vec::with_capacity(1 + factors.len());
        args.push(base);
        args.extend(factors);
        MsgTerm {
            fn_name: "exp".to_string(),
            name: String::new(),
            args,
            input: 0,
            span: t.span,
        }
    }

    fn subtract_multiset(a: &[MsgTerm], b: &[MsgTerm]) -> Option<Vec<MsgTerm>> {
        let mut left: Vec<MsgTerm> = a.to_vec();
        for x in b {
            let xs = x.to_string();
            let pos = left.iter().position(|y| y.to_string() == xs)?;
            left.remove(pos);
        }
        Some(left)
    }

    struct Knowledge {
        set: BTreeMap<String, MsgTerm>,
    }

    impl Knowledge {
        fn new(terms: &[MsgTerm]) -> Self {
            let mut k = Self {
                set: BTreeMap::new(),
            };
            for t in terms {
                k.set.insert(t.to_string(), t.clone());
            }
            loop {
                let mut changed = false;
                let snapshot: Vec<MsgTerm> = k.set.values().cloned().collect();
                for t in snapshot {
                    let parts: Vec<MsgTerm> = match t.fn_name.as_str() {
                        "pair" => t.args.clone(),
                        "enc" if t.args.len() == 2 && k.derives(&t.args[0]) => {
                            vec![t.args[1].clone()]
                        }
                        "aenc"
                            if t.args.len() == 2
                                && t.args[0].fn_name == "pk"
                                && t.args[0].args.len() == 1
                                && k.derives(&t.args[0].args[0]) =>
                        {
                            vec![t.args[1].clone()]
                        }
                        _ => Vec::new(),
                    };
                    for p in parts {
                        let key = p.to_string();
                        if let std::collections::btree_map::Entry::Vacant(e) = k.set.entry(key) {
                            e.insert(p);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            k
        }

        fn list(&self) -> Vec<MsgTerm> {
            self.set.values().cloned().collect()
        }

        fn derives(&self, t: &MsgTerm) -> bool {
            if self.set.contains_key(&t.to_string()) {
                return true;
            }
            match t.fn_name.as_str() {
                "" => false,
                "exp" if !t.args.is_empty() => {
                    let base = &t.args[0];
                    let factors = &t.args[1..];
                    if !self.derives(base) {
                        return false;
                    }
                    let base_s = base.to_string();
                    for known in self.set.values() {
                        if known.fn_name == "exp"
                            && !known.args.is_empty()
                            && known.args[0].to_string() == base_s
                            && let Some(rest) = subtract_multiset(factors, &known.args[1..])
                            && rest.iter().all(|r| self.derives(r))
                        {
                            return true;
                        }
                    }
                    factors.iter().all(|f| self.derives(f))
                }
                _ => t.args.iter().all(|a| self.derives(a)),
            }
        }
    }

    // --- Protocol model extraction ---

    #[derive(Debug, Clone)]
    struct Action {
        op: String,
        role: String,
        terms: Vec<MsgTerm>,
        guards: Vec<Guard>,
        is_impl: bool,
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Clash {
        name: String,
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Protocol {
        decl: String,
        name: String,
        span: Span,
        actions: Vec<Action>,
        fresh: BTreeSet<String>,
        long_term: BTreeSet<String>,
        name_spans: BTreeMap<String, Span>,
        known: Vec<MsgTerm>,
        secrets: Vec<MsgTerm>,
        roles: Vec<String>,
        impl_roles: Vec<String>,
        branches: BTreeMap<usize, Span>,
        clashes: Vec<Clash>,
    }

    struct ProtoReader<'a> {
        v: &'a DomainView,
        decl: &'a str,
    }

    impl<'a> ProtoReader<'a> {
        fn field(&self, s: &Value, name: &str) -> Result<Value, CoreDiagnostic> {
            self.v.field(s, name).ok_or_else(|| {
                diagnostic(
                    DIAG_CODE,
                    s.span,
                    format!("{}: {} has no field {name}", self.decl, s.name),
                )
            })
        }

        fn list_elems(mut v: &Value) -> Vec<&Value> {
            let mut out = Vec::new();
            while v.kind == ValueKind::Ctor
                && v.name.ends_with("Cons")
                && v.fields.len() == 2
            {
                out.push(&v.fields[0]);
                v = &v.fields[1];
            }
            out
        }

        fn list(&self, s: &Value, name: &str) -> Result<Vec<Value>, CoreDiagnostic> {
            let f = self.field(s, name)?;
            Ok(Self::list_elems(&f).into_iter().cloned().collect())
        }

        fn str_val(&self, v: &Value) -> Result<String, CoreDiagnostic> {
            if v.kind != ValueKind::Str || v.str_val.is_empty() {
                return Err(diagnostic(
                    DIAG_CODE,
                    v.span,
                    format!("{}: a name is a non-empty constant string", self.decl),
                ));
            }
            Ok(v.str_val.clone())
        }

        fn msg_ctor(name: &str) -> Option<&'static str> {
            match name {
                "Pair" => Some("pair"),
                "Enc" => Some("enc"),
                "AEnc" => Some("aenc"),
                "Pk" => Some("pk"),
                "Hash" => Some("h"),
                "Exp" => Some("exp"),
                _ => None,
            }
        }

        fn msg(&self, v: &Value) -> Result<MsgTerm, CoreDiagnostic> {
            if v.kind != ValueKind::Ctor {
                return Err(diagnostic(
                    DIAG_CODE,
                    v.span,
                    format!("{}: a message is a constant Msg, not {}", self.decl, v.kind),
                ));
            }
            let cname = base_name(&v.name);
            if cname == "Name" && v.fields.len() == 1 {
                let n = self.str_val(&v.fields[0])?;
                return Ok(MsgTerm::atom(n, v.span));
            }
            let Some(fn_name) = Self::msg_ctor(cname) else {
                return Err(diagnostic(
                    DIAG_CODE,
                    v.span,
                    format!("{}: {} is not a message constructor", self.decl, v.name),
                ));
            };
            let mut args = Vec::with_capacity(v.fields.len());
            for f in &v.fields {
                args.push(self.msg(f)?);
            }
            Ok(normalize(MsgTerm::app(fn_name, args, v.span)))
        }

        fn impl_term(
            &self,
            t: &CoreTerm,
            inputs: &BTreeMap<String, usize>,
        ) -> Result<MsgTerm, CoreDiagnostic> {
            if t.kind == TermKind::Var
                && let Some(&k) = inputs.get(&t.name)
            {
                return Ok(MsgTerm {
                    fn_name: String::new(),
                    name: String::new(),
                    args: Vec::new(),
                    input: k,
                    span: t.span,
                });
            }
            if let Some(val) = self.v.eval(t) {
                return self.msg(&val);
            }
            if t.kind == TermKind::App
                && t.args.len() > 1
                && t.args[0].kind == TermKind::Var
                && let Some(fn_name) = Self::msg_ctor(base_name(&t.args[0].name))
            {
                let mut args = Vec::with_capacity(t.args.len() - 1);
                for a in &t.args[1..] {
                    args.push(self.impl_term(a, inputs)?);
                }
                return Ok(MsgTerm::app(fn_name, args, t.span));
            }
            Err(diagnostic(
                DIAG_CODE,
                t.span,
                format!(
                    "{}: a transmitted message is built from Msg constructors, constants and received messages",
                    self.decl
                ),
            ))
        }
    }

    fn extract(v: &DomainView) -> Result<Vec<Protocol>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "CryptoProtocol" || ev.op != "verify" {
                    continue;
                }
                if ev.values.len() != 1 || ev.values[0].kind != ValueKind::Ctor {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ev.span,
                        format!("{}: verify takes a constant SecurityProtocol value", t.decl),
                    ));
                }
                out.push(extract_model(v, &t.decl, &ev.values[0])?);
            }
        }
        if out.is_empty() {
            return Ok(Vec::new());
        }
        let impls = extract_implementations(v)?;
        for pr in &mut out {
            for im in &impls {
                if pr.roles.contains(&im.role) {
                    pr.impl_roles.push(im.role.clone());
                    pr.actions.extend(im.actions.iter().cloned());
                }
            }
        }
        Ok(out)
    }

    fn extract_model(v: &DomainView, decl: &str, val: &Value) -> Result<Protocol, CoreDiagnostic> {
        let r = ProtoReader { v, decl };
        let mut pr = Protocol {
            decl: decl.to_string(),
            name: if val.via.is_empty() {
                decl.to_string()
            } else {
                val.via.clone()
            },
            span: val.span,
            actions: Vec::new(),
            fresh: BTreeSet::new(),
            long_term: BTreeSet::new(),
            name_spans: BTreeMap::new(),
            known: Vec::new(),
            secrets: Vec::new(),
            roles: Vec::new(),
            impl_roles: Vec::new(),
            branches: BTreeMap::new(),
            clashes: Vec::new(),
        };
        for (field, is_fresh) in [("fresh", true), ("longterm", false)] {
            for n in r.list(val, field)? {
                let s = r.str_val(&n)?;
                if pr.fresh.contains(&s) || pr.long_term.contains(&s) {
                    pr.clashes.push(Clash {
                        name: s.clone(),
                        span: n.span,
                    });
                }
                if is_fresh {
                    pr.fresh.insert(s.clone());
                } else {
                    pr.long_term.insert(s.clone());
                }
                pr.name_spans.entry(s).or_insert(n.span);
            }
        }
        for it in r.list(val, "known")? {
            pr.known.push(r.msg(&it)?);
        }
        for it in r.list(val, "secrets")? {
            pr.secrets.push(r.msg(&it)?);
        }

        let mut branches = 0usize;
        for role in r.list(val, "roles")? {
            let nv = r.field(&role, "name")?;
            let role_name = r.str_val(&nv)?;
            if pr.roles.contains(&role_name) {
                return Err(diagnostic(
                    DIAG_CODE,
                    nv.span,
                    format!("{decl}: role {role_name} is defined twice"),
                ));
            }
            pr.roles.push(role_name.clone());
            let steps = r.field(&role, "steps")?;
            walk_steps(
                &r,
                decl,
                &role_name,
                &steps,
                &[],
                &mut branches,
                &mut pr.branches,
                &mut pr.actions,
            )?;
        }
        Ok(pr)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_steps(
        r: &ProtoReader<'_>,
        decl: &str,
        role_name: &str,
        initial: &Value,
        guards: &[Guard],
        branches: &mut usize,
        branch_spans: &mut BTreeMap<usize, Span>,
        actions: &mut Vec<Action>,
    ) -> Result<(), CoreDiagnostic> {
        let mut st = initial;
        loop {
            if st.kind != ValueKind::Ctor {
                return Err(diagnostic(
                    DIAG_CODE,
                    st.span,
                    format!("{decl}: steps are a constant Steps value"),
                ));
            }
            let cname = base_name(&st.name);
            match cname {
                "Stop" => return Ok(()),
                "Send" | "Recv" if st.fields.len() == 2 => {
                    let m = r.msg(&st.fields[0])?;
                    actions.push(Action {
                        op: cname.to_ascii_lowercase(),
                        role: role_name.to_string(),
                        terms: vec![m],
                        guards: guards.to_vec(),
                        is_impl: false,
                        span: st.span,
                    });
                    st = &st.fields[1];
                }
                "Begin" | "End" if st.fields.len() == 3 => {
                    let e = r.str_val(&st.fields[0])?;
                    let m = r.msg(&st.fields[1])?;
                    actions.push(Action {
                        op: cname.to_ascii_lowercase(),
                        role: role_name.to_string(),
                        terms: vec![MsgTerm::atom(e, st.fields[0].span), m],
                        guards: guards.to_vec(),
                        is_impl: false,
                        span: st.span,
                    });
                    st = &st.fields[2];
                }
                "Branch" if st.fields.len() == 3 => {
                    let id = *branches;
                    *branches += 1;
                    branch_spans.insert(id, st.span);
                    for (arm, field) in st.fields.iter().enumerate().take(2) {
                        let mut arm_guards = guards.to_vec();
                        arm_guards.push(Guard { branch: id, arm });
                        walk_steps(
                            r,
                            decl,
                            role_name,
                            field,
                            &arm_guards,
                            branches,
                            branch_spans,
                            actions,
                        )?;
                    }
                    st = &st.fields[2];
                }
                _ => {
                    return Err(diagnostic(
                        DIAG_CODE,
                        st.span,
                        format!("{decl}: {} is not a step", st.name),
                    ));
                }
            }
        }
    }

    struct RoleImpl {
        role: String,
        actions: Vec<Action>,
    }

    fn extract_implementations(v: &DomainView) -> Result<Vec<RoleImpl>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in &v.traces {
            if !t
                .events
                .iter()
                .any(|e| e.effect == "CryptoProtocol" && e.op == "implement")
            {
                continue;
            }
            let Some(d) = v.decl(&t.decl) else {
                continue;
            };
            let r = ProtoReader { v, decl: &t.decl };
            let mut im = RoleImpl {
                role: String::new(),
                actions: Vec::new(),
            };
            let mut inputs: BTreeMap<String, usize> = BTreeMap::new();
            let mut recv_count = 0usize;
            let mut body_opt = d.body.as_deref();
            while let Some(body) = body_opt {
                let (value, rest) = if body.kind == TermKind::Let && body.args.len() == 2 {
                    (&body.args[0], Some(&body.args[1]))
                } else {
                    (body, None)
                };
                if value.kind == TermKind::Perform {
                    let (eff, op) = operation_parts(&value.name);
                    if eff == "CryptoProtocol" {
                        match op {
                            "implement" => {
                                let role = value
                                    .args
                                    .first()
                                    .and_then(|a| v.eval(a))
                                    .filter(|val| val.kind == ValueKind::Str)
                                    .ok_or_else(|| {
                                        diagnostic(
                                            DIAG_CODE,
                                            value.span,
                                            format!(
                                                "{}: implement names its role with a constant string",
                                                t.decl
                                            ),
                                        )
                                    })?;
                                if !im.role.is_empty() {
                                    return Err(diagnostic(
                                        DIAG_CODE,
                                        value.span,
                                        format!("{}: a function implements one role", t.decl),
                                    ));
                                }
                                im.role = role.str_val;
                            }
                            "receive" => {
                                if im.role.is_empty() {
                                    return Err(diagnostic(
                                        DIAG_CODE,
                                        value.span,
                                        format!("{}: receive before implement", t.decl),
                                    ));
                                }
                                recv_count += 1;
                                let idx = recv_count;
                                im.actions.push(Action {
                                    op: "recv".to_string(),
                                    role: im.role.clone(),
                                    terms: vec![MsgTerm {
                                        fn_name: String::new(),
                                        name: String::new(),
                                        args: Vec::new(),
                                        input: idx,
                                        span: value.span,
                                    }],
                                    guards: Vec::new(),
                                    is_impl: true,
                                    span: value.span,
                                });
                                if body.kind == TermKind::Let && !body.binds.is_empty() {
                                    inputs.insert(body.binds[0].name.clone(), idx);
                                }
                            }
                            "transmit" => {
                                if im.role.is_empty() {
                                    return Err(diagnostic(
                                        DIAG_CODE,
                                        value.span,
                                        format!("{}: transmit before implement", t.decl),
                                    ));
                                }
                                let m = r.impl_term(&value.args[0], &inputs)?;
                                im.actions.push(Action {
                                    op: "send".to_string(),
                                    role: im.role.clone(),
                                    terms: vec![m],
                                    guards: Vec::new(),
                                    is_impl: true,
                                    span: value.span,
                                });
                            }
                            _ => {}
                        }
                    }
                }
                body_opt = rest;
            }
            out.push(im);
        }
        Ok(out)
    }

    fn collect_atoms(t: &MsgTerm, into: &mut BTreeSet<String>) {
        if t.fn_name.is_empty() {
            into.insert(t.name.clone());
        }
        for a in &t.args {
            collect_atoms(a, into);
        }
    }

    // --- Protocol checks ---

    impl Protocol {
        fn typecheck(&self) -> Result<(), CoreDiagnostic> {
            if let Some(c) = self.clashes.first() {
                return Err(diagnostic(
                    DIAG_CODE,
                    c.span,
                    format!(
                        "{}: {} is declared twice (fresh and long-term names are distinct)",
                        self.decl, c.name
                    ),
                ));
            }
            for a in &self.actions {
                let want = if a.op == "begin" || a.op == "end" {
                    2
                } else {
                    1
                };
                if a.terms.len() != want {
                    return Err(diagnostic(
                        DIAG_CODE,
                        a.span,
                        format!("{}: {} takes {want} term(s)", self.decl, a.op),
                    ));
                }
            }
            Ok(())
        }

        fn attacker_knowledge(&self, exclude_branch: Option<usize>) -> Knowledge {
            let mut names = BTreeSet::new();
            let mut terms = Vec::new();
            for a in &self.actions {
                if a.is_impl {
                    continue;
                }
                for t in &a.terms {
                    collect_atoms(t, &mut names);
                }
                if a.op == "send"
                    && !exclude_branch.is_some_and(|b| a.guards.iter().any(|g| g.branch == b))
                {
                    terms.extend(a.terms.iter().cloned());
                }
            }
            for s in &self.secrets {
                collect_atoms(s, &mut names);
            }
            for n in names {
                if !self.fresh.contains(&n) && !self.long_term.contains(&n) {
                    terms.push(MsgTerm::atom(n, Span::ZERO));
                }
            }
            terms.extend(self.known.iter().cloned());
            Knowledge::new(&terms)
        }

        fn check_branch_equivalence(&self) -> Result<usize, CoreDiagnostic> {
            let mut arms: BTreeMap<usize, [Vec<String>; 2]> = BTreeMap::new();
            for a in &self.actions {
                if a.op != "send" || a.guards.is_empty() || a.is_impl {
                    continue;
                }
                let g = *a.guards.last().unwrap();
                let k = self.attacker_knowledge(Some(g.branch));
                let entry = arms.entry(g.branch).or_default();
                if g.arm < 2 {
                    entry[g.arm].push(msg_shape(&a.terms[0], &k));
                }
            }
            for b in 0..self.branches.len() {
                let by_arm = arms.get(&b);
                let a0 = by_arm.map_or(String::new(), |x| x[0].join(";"));
                let a1 = by_arm.map_or(String::new(), |x| x[1].join(";"));
                if a0 != a1 {
                    let s0 = by_arm.map_or(String::new(), |x| x[0].join("; "));
                    let s1 = by_arm.map_or(String::new(), |x| x[1].join("; "));
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.branches[&b],
                        format!(
                            "{}: the arms of this branch send distinguishable messages ({s0} against {s1})",
                            self.decl
                        ),
                    ));
                }
            }
            Ok(self.branches.len())
        }

        fn check_computational_soundness(&self) -> Result<(), CoreDiagnostic> {
            let k = self.attacker_knowledge(None);
            let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            fn visit(
                t: &MsgTerm,
                fresh: &BTreeSet<String>,
                long_term: &BTreeSet<String>,
                edges: &mut BTreeMap<String, BTreeSet<String>>,
            ) {
                if t.fn_name == "enc" && t.args.len() == 2 {
                    let key = &t.args[0];
                    if !key.fn_name.is_empty() {
                        return;
                    }
                    let mut inner = BTreeSet::new();
                    collect_atoms(&t.args[1], &mut inner);
                    let entry = edges.entry(key.name.clone()).or_default();
                    for n in inner {
                        if fresh.contains(&n) || long_term.contains(&n) {
                            entry.insert(n);
                        }
                    }
                }
                for a in &t.args {
                    visit(a, fresh, long_term, edges);
                }
            }
            for a in &self.actions {
                if a.is_impl {
                    continue;
                }
                for t in &a.terms {
                    if t.fn_name == "enc" && !t.args.is_empty() && !t.args[0].fn_name.is_empty() {
                        return Err(diagnostic(
                            DIAG_CODE,
                            t.args[0].span,
                            format!("{}: non-atomic encryption key {}", self.decl, t.args[0]),
                        ));
                    }
                    visit(t, &self.fresh, &self.long_term, &mut edges);
                }
            }
            let keys: Vec<String> = edges.keys().cloned().collect();
            for key in &keys {
                if k.derives(&MsgTerm::atom(key.clone(), Span::ZERO))
                    && (self.fresh.contains(key) || self.long_term.contains(key))
                {
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.name_spans.get(key).copied().unwrap_or(self.span),
                        format!("{}: key {key} is revealed", self.decl),
                    ));
                }
            }
            let mut state: BTreeMap<String, u8> = BTreeMap::new();
            fn cyclic(
                n: &str,
                edges: &BTreeMap<String, BTreeSet<String>>,
                state: &mut BTreeMap<String, u8>,
            ) -> bool {
                match state.get(n).copied().unwrap_or(0) {
                    1 => return true,
                    2 => return false,
                    _ => {}
                }
                state.insert(n.to_string(), 1);
                if let Some(neighbors) = edges.get(n) {
                    for m in neighbors {
                        if cyclic(m, edges, state) {
                            return true;
                        }
                    }
                }
                state.insert(n.to_string(), 2);
                false
            }
            for n in &keys {
                if cyclic(n, &edges, &mut state) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.name_spans.get(n).copied().unwrap_or(self.span),
                        format!("{}: key cycle through {n}", self.decl),
                    ));
                }
            }
            Ok(())
        }

        fn check_implementation(&self) -> Result<usize, CoreDiagnostic> {
            let seq = |role: &str, is_impl: bool| -> Vec<&Action> {
                self.actions
                    .iter()
                    .filter(|a| {
                        a.role == role
                            && a.is_impl == is_impl
                            && (a.op == "send" || a.op == "recv")
                            && a.guards.is_empty()
                    })
                    .collect()
            };
            for r in &self.impl_roles {
                let model = seq(r, false);
                let imp = seq(r, true);
                let mut received: BTreeMap<usize, MsgTerm> = BTreeMap::new();
                for (i, a) in imp.iter().enumerate() {
                    if i >= model.len() {
                        return Err(diagnostic(
                            DIAG_CODE,
                            a.span,
                            format!(
                                "{}: the implementation of {r} goes on after the model's {} steps",
                                self.decl,
                                model.len()
                            ),
                        ));
                    }
                    let m = model[i];
                    if a.op != m.op {
                        return Err(diagnostic(
                            DIAG_CODE,
                            a.span,
                            format!(
                                "{}: the implementation of {r} does {} where the model does {} {}",
                                self.decl, a.op, m.op, m.terms[0]
                            ),
                        ));
                    }
                    if a.op == "recv" {
                        received.insert(a.terms[0].input, m.terms[0].clone());
                        continue;
                    }
                    let got = substitute_received(&a.terms[0], &received).map_err(|msg| {
                        diagnostic(DIAG_CODE, a.span, format!("{}: {msg}", self.decl))
                    })?;
                    if got.to_string() != m.terms[0].to_string() {
                        return Err(diagnostic(
                            DIAG_CODE,
                            a.span,
                            format!(
                                "{}: the implementation of {r} sends {got} where the model sends {}",
                                self.decl, m.terms[0]
                            ),
                        ));
                    }
                }
                if imp.len() < model.len() {
                    let span = imp.last().map_or(self.span, |a| a.span);
                    return Err(diagnostic(
                        DIAG_CODE,
                        span,
                        format!(
                            "{}: the implementation of {r} stops after {} of the model's {} steps",
                            self.decl,
                            imp.len(),
                            model.len()
                        ),
                    ));
                }
            }
            Ok(self.impl_roles.len())
        }
    }

    fn msg_shape(t: &MsgTerm, k: &Knowledge) -> String {
        if k.derives(t) {
            if t.fn_name.is_empty() {
                return t.name.clone();
            }
            let parts: Vec<String> = t.args.iter().map(|a| msg_shape(a, k)).collect();
            return format!("{}({})", t.fn_name, parts.join(","));
        }
        match t.fn_name.as_str() {
            "pair" if t.args.len() == 2 => {
                format!("pair({},{})", msg_shape(&t.args[0], k), msg_shape(&t.args[1], k))
            }
            _ => "opaque".to_string(),
        }
    }

    fn substitute_received(
        t: &MsgTerm,
        received: &BTreeMap<usize, MsgTerm>,
    ) -> Result<MsgTerm, String> {
        if t.input > 0 {
            return received
                .get(&t.input)
                .cloned()
                .ok_or_else(|| "a message received after it is sent".to_string());
        }
        let mut args = Vec::with_capacity(t.args.len());
        for a in &t.args {
            args.push(substitute_received(a, received)?);
        }
        Ok(normalize(MsgTerm {
            fn_name: t.fn_name.clone(),
            name: t.name.clone(),
            args,
            input: 0,
            span: t.span,
        }))
    }

    // --- Active Dolev–Yao attacker search ---

    const GOAL_SECRECY: u8 = 1 << 0;
    const GOAL_AGREEMENT: u8 = 1 << 1;
    const GOAL_NAMES: u8 = 1 << 2;
    const GOAL_FORWARD: u8 = 1 << 3;

    #[derive(Debug, Clone)]
    struct Step {
        op: String,
        event: String,
        t: MsgTerm,
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Claim {
        secret: MsgTerm,
        t: MsgTerm,
    }

    #[derive(Debug, Clone)]
    struct Script {
        role: String,
        generated: Vec<String>,
        steps: Vec<Step>,
        types: BTreeMap<String, MsgTerm>,
        claims: Vec<Claim>,
    }

    struct RoleCompiler<'a> {
        pr: &'a Protocol,
        role: &'a str,
        known: Vec<MsgTerm>,
        mapping: Vec<(MsgTerm, MsgTerm)>,
        generated: BTreeSet<String>,
        mentioned: BTreeSet<String>,
        types: BTreeMap<String, MsgTerm>,
    }

    impl<'a> RoleCompiler<'a> {
        fn knowledge(&self) -> Knowledge {
            Knowledge::new(&self.known)
        }

        fn translate(&self, t: &MsgTerm) -> Result<MsgTerm, String> {
            let s = t.to_string();
            for (m, v) in &self.mapping {
                if m.to_string() == s {
                    return Ok(v.clone());
                }
            }
            if t.fn_name == "exp" && !t.args.is_empty() {
                let base_s = t.args[0].to_string();
                for (m, v) in &self.mapping {
                    if m.fn_name != "exp" || m.args.is_empty() || m.args[0].to_string() != base_s {
                        continue;
                    }
                    if let Some(rest) = subtract_multiset(&t.args[1..], &m.args[1..]) {
                        if rest.is_empty() {
                            return Ok(v.clone());
                        }
                        let mut args = vec![v.clone()];
                        for f in &rest {
                            args.push(self.translate(f)?);
                        }
                        return Ok(normalize(MsgTerm::app("exp", args, t.span)));
                    }
                }
            }
            if t.fn_name.is_empty() {
                if self.pr.fresh.contains(&t.name) && !self.generated.contains(&t.name) {
                    return Err(format!(
                        "role {} uses {}, which it neither generates nor receives",
                        self.role, t.name
                    ));
                }
                return Ok(t.clone());
            }
            let mut args = Vec::with_capacity(t.args.len());
            for a in &t.args {
                args.push(self.translate(a)?);
            }
            Ok(normalize(MsgTerm::app(&t.fn_name, args, t.span)))
        }

        fn pattern(&mut self, t: &MsgTerm) -> Result<MsgTerm, String> {
            if self.knowledge().derives(t) {
                return self.translate(t);
            }
            match t.fn_name.as_str() {
                "pair" if t.args.len() == 2 => {
                    let l = self.pattern(&t.args[0])?;
                    self.known.push(t.args[0].clone());
                    let r = self.pattern(&t.args[1])?;
                    self.known.push(t.args[1].clone());
                    return Ok(MsgTerm::app("pair", vec![l, r], t.span));
                }
                "enc" if t.args.len() == 2 && self.knowledge().derives(&t.args[0]) => {
                    let key = self.translate(&t.args[0])?;
                    let m = self.pattern(&t.args[1])?;
                    self.known.push(t.args[1].clone());
                    return Ok(MsgTerm::app("enc", vec![key, m], t.span));
                }
                "aenc"
                    if t.args.len() == 2
                        && t.args[0].fn_name == "pk"
                        && t.args[0].args.len() == 1
                        && self.knowledge().derives(&t.args[0].args[0]) =>
                {
                    let key = self.translate(&t.args[0])?;
                    let m = self.pattern(&t.args[1])?;
                    self.known.push(t.args[1].clone());
                    return Ok(MsgTerm::app("aenc", vec![key, m], t.span));
                }
                _ => {}
            }
            let var_name = format!("?{}{}", self.role, self.mapping.len());
            let v = MsgTerm::atom(var_name.clone(), t.span);
            self.mapping.push((t.clone(), v.clone()));
            self.types.insert(var_name, t.clone());
            Ok(v)
        }

        fn mention(&mut self, t: &MsgTerm, generate: bool) {
            let mut names = BTreeSet::new();
            collect_atoms(t, &mut names);
            for n in names {
                if !self.pr.fresh.contains(&n) || self.mentioned.contains(&n) {
                    continue;
                }
                self.mentioned.insert(n.clone());
                if generate {
                    self.generated.insert(n.clone());
                    self.known.push(MsgTerm::atom(n, Span::ZERO));
                }
            }
        }
    }

    impl Protocol {
        fn variants(&self, role: &str) -> Vec<Vec<&Action>> {
            let mut acts = Vec::new();
            let mut branches = BTreeSet::new();
            for a in &self.actions {
                if a.role == role && !a.is_impl {
                    acts.push(a);
                    for g in &a.guards {
                        branches.insert(g.branch);
                    }
                }
            }
            let ids: Vec<usize> = branches.into_iter().collect();
            let mut out = Vec::with_capacity(1usize << ids.len());
            for choice in 0..(1usize << ids.len()) {
                let mut arm_map = BTreeMap::new();
                for (i, &b) in ids.iter().enumerate() {
                    arm_map.insert(b, (choice >> i) & 1);
                }
                let variant: Vec<&Action> = acts
                    .iter()
                    .copied()
                    .filter(|a| !a.guards.iter().any(|g| arm_map[&g.branch] != g.arm))
                    .collect();
                out.push(variant);
            }
            out
        }

        fn compile(&self) -> Result<Vec<Script>, CoreDiagnostic> {
            let mut out = Vec::new();
            for role in &self.roles {
                for acts in self.variants(role) {
                    let mut c = RoleCompiler {
                        pr: self,
                        role,
                        known: Vec::new(),
                        mapping: Vec::new(),
                        generated: BTreeSet::new(),
                        mentioned: BTreeSet::new(),
                        types: BTreeMap::new(),
                    };
                    for n in &self.long_term {
                        c.known.push(MsgTerm::atom(n.clone(), Span::ZERO));
                    }
                    for a in &acts {
                        for t in &a.terms {
                            let mut public = BTreeSet::new();
                            collect_atoms(t, &mut public);
                            for n in public {
                                if !self.fresh.contains(&n) && !self.long_term.contains(&n) {
                                    c.known.push(MsgTerm::atom(n, Span::ZERO));
                                }
                            }
                        }
                    }
                    let mut steps = Vec::with_capacity(acts.len());
                    for a in &acts {
                        let msg = a.terms.last().unwrap();
                        let event = if a.op == "begin" || a.op == "end" {
                            a.terms[0].name.clone()
                        } else {
                            String::new()
                        };
                        let compiled_t = if a.op == "recv" {
                            c.mention(msg, false);
                            let pat = c.pattern(msg).map_err(|e| {
                                diagnostic(DIAG_CODE, a.span, format!("{}: {e}", self.decl))
                            })?;
                            c.known.push(msg.clone());
                            pat
                        } else {
                            c.mention(msg, true);
                            c.translate(msg).map_err(|e| {
                                diagnostic(DIAG_CODE, a.span, format!("{}: {e}", self.decl))
                            })?
                        };
                        steps.push(Step {
                            op: a.op.clone(),
                            event,
                            t: compiled_t,
                            span: a.span,
                        });
                    }
                    let k = c.knowledge();
                    let mut claims = Vec::new();
                    for s in &self.secrets {
                        if k.derives(s)
                            && let Ok(t) = c.translate(s)
                        {
                            claims.push(Claim {
                                secret: s.clone(),
                                t,
                            });
                        }
                    }
                    let generated: Vec<String> = c.generated.into_iter().collect();
                    out.push(Script {
                        role: role.clone(),
                        generated,
                        steps,
                        types: c.types,
                        claims,
                    });
                }
            }
            for s in &self.secrets {
                let s_str = s.to_string();
                let found = out.iter().any(|sc| {
                    sc.claims
                        .iter()
                        .any(|cl| cl.secret.span == s.span && cl.secret.to_string() == s_str)
                });
                if !found {
                    return Err(diagnostic(
                        DIAG_CODE,
                        s.span,
                        format!("{}: no role computes the secret {s}", self.decl),
                    ));
                }
            }
            Ok(out)
        }
    }

    #[derive(Debug, Clone)]
    struct Session {
        role: String,
        generated: Vec<String>,
        id: String,
        steps: Vec<Step>,
        claims: Vec<Claim>,
        types: BTreeMap<String, MsgTerm>,
    }

    fn rename_term(t: &MsgTerm, suffix: &str, generated: &BTreeSet<String>) -> MsgTerm {
        if t.fn_name.is_empty() {
            if t.is_var() || generated.contains(&t.name) {
                return MsgTerm::atom(format!("{}{suffix}", t.name), t.span);
            }
            return t.clone();
        }
        let args = t
            .args
            .iter()
            .map(|a| rename_term(a, suffix, generated))
            .collect();
        MsgTerm::app(&t.fn_name, args, t.span)
    }

    fn instantiate(sc: &Script, n: usize) -> Session {
        let suffix = format!("#{n}");
        let generated: BTreeSet<String> = sc.generated.iter().cloned().collect();
        let steps = sc
            .steps
            .iter()
            .map(|st| Step {
                op: st.op.clone(),
                event: st.event.clone(),
                t: rename_term(&st.t, &suffix, &generated),
                span: st.span,
            })
            .collect();
        let claims = sc
            .claims
            .iter()
            .map(|c| Claim {
                secret: c.secret.clone(),
                t: rename_term(&c.t, &suffix, &generated),
            })
            .collect();
        let types = sc
            .types
            .iter()
            .map(|(v, t)| (format!("{v}{suffix}"), t.clone()))
            .collect();
        Session {
            role: sc.role.clone(),
            generated: sc.generated.clone(),
            id: format!("{}{suffix}", sc.role),
            steps,
            claims,
            types,
        }
    }

    type Sigma = BTreeMap<String, MsgTerm>;

    fn apply_sigma(t: &MsgTerm, sigma: &Sigma) -> MsgTerm {
        if t.fn_name.is_empty() {
            if t.is_var()
                && let Some(b) = sigma.get(&t.name)
            {
                return b.clone();
            }
            return t.clone();
        }
        let args = t.args.iter().map(|a| apply_sigma(a, sigma)).collect();
        normalize(MsgTerm::app(&t.fn_name, args, t.span))
    }

    fn is_ground(t: &MsgTerm) -> bool {
        !t.is_var() && t.args.iter().all(is_ground)
    }

    fn extend_sigma(sigma: &Sigma, v: String, t: MsgTerm) -> Sigma {
        let mut out = sigma.clone();
        out.insert(v, t);
        out
    }

    fn unify(p: &MsgTerm, t: &MsgTerm, sigma: &Sigma) -> Option<Sigma> {
        let p = apply_sigma(p, sigma);
        if p.is_var() {
            return Some(extend_sigma(sigma, p.name, t.clone()));
        }
        if p.fn_name.is_empty() || t.fn_name.is_empty() {
            return (p.fn_name.is_empty() && t.fn_name.is_empty() && p.name == t.name)
                .then(|| sigma.clone());
        }
        if p.fn_name != t.fn_name {
            return None;
        }
        if p.fn_name == "exp" && !p.args.is_empty() && p.args[0].is_var() {
            let rest = subtract_multiset(&t.args[1..], &p.args[1..])?;
            let base = if rest.is_empty() {
                t.args[0].clone()
            } else {
                let mut args = vec![t.args[0].clone()];
                args.extend(rest);
                normalize(MsgTerm::app("exp", args, Span::ZERO))
            };
            return Some(extend_sigma(sigma, p.args[0].name.clone(), base));
        }
        if p.args.len() != t.args.len() {
            return None;
        }
        let mut cur = sigma.clone();
        for (pa, ta) in p.args.iter().zip(&t.args) {
            cur = unify(pa, ta, &cur)?;
        }
        Some(cur)
    }

    fn same_type(u: &MsgTerm, t: &MsgTerm) -> bool {
        if u.fn_name != t.fn_name {
            return false;
        }
        u.fn_name != "exp"
            || (!u.args.is_empty()
                && !t.args.is_empty()
                && u.args[0].to_string() == t.args[0].to_string())
    }

    fn forged(u: &MsgTerm) -> MsgTerm {
        let e = MsgTerm::atom(ATTACKER_NAME, Span::ZERO);
        match u.fn_name.as_str() {
            "" => e,
            "exp" if !u.args.is_empty() => MsgTerm::app("exp", vec![u.args[0].clone(), e], Span::ZERO),
            "pk" => MsgTerm::app("pk", vec![e], Span::ZERO),
            _ => {
                let args = u.args.iter().map(forged).collect();
                normalize(MsgTerm::app(&u.fn_name, args, Span::ZERO))
            }
        }
    }

    fn sigma_key(sigma: &Sigma) -> String {
        let mut out = String::new();
        for (k, v) in sigma {
            out.push_str(k);
            out.push('=');
            out.push_str(&v.to_string());
            out.push(';');
        }
        out
    }

    fn solve(
        p: &MsgTerm,
        sigma: &Sigma,
        k: &Knowledge,
        types: &BTreeMap<String, MsgTerm>,
    ) -> Vec<Sigma> {
        let p = apply_sigma(p, sigma);
        if is_ground(&p) {
            return if k.derives(&p) {
                vec![sigma.clone()]
            } else {
                Vec::new()
            };
        }
        let mut out = Vec::new();
        if p.is_var() {
            if let Some(u) = types.get(&p.name) {
                for t in k.list() {
                    if same_type(u, &t) {
                        out.push(extend_sigma(sigma, p.name.clone(), t));
                    }
                }
                let f = forged(u);
                if k.derives(&f) {
                    out.push(extend_sigma(sigma, p.name.clone(), f));
                }
            }
            return out;
        }
        for t in k.list() {
            if let Some(s2) = unify(&p, &t, sigma) {
                out.push(s2);
            }
        }
        if matches!(
            p.fn_name.as_str(),
            "pair" | "enc" | "aenc" | "h" | "pk" | "exp"
        ) {
            let mut partial = vec![sigma.clone()];
            for a in &p.args {
                let mut next = Vec::new();
                for s1 in &partial {
                    next.extend(solve(a, s1, k, types));
                }
                partial = next;
            }
            out.extend(partial);
        }
        let mut seen = BTreeSet::new();
        out.retain(|x| seen.insert(sigma_key(x)));
        out
    }

    #[derive(Debug, Clone)]
    struct Attack {
        what: String,
        span: Span,
        trace: Vec<String>,
    }

    impl Attack {
        fn diagnostic(&self, decl: &str) -> CoreDiagnostic {
            diagnostic(
                DIAG_CODE,
                self.span,
                format!("{decl}: {}; attack: {}", self.what, self.trace.join(", ")),
            )
        }
    }

    struct Analysis {
        sessions: usize,
        runs: usize,
        attack: Option<Attack>,
    }

    #[derive(Clone)]
    struct SearchState {
        pc: Vec<usize>,
        sigma: Sigma,
        known: Vec<MsgTerm>,
        begins: Vec<String>,
        used: Vec<bool>,
        trace: Vec<String>,
    }

    impl SearchState {
        fn key(&self) -> String {
            let mut out = String::new();
            for &pc in &self.pc {
                out.push_str(&pc.to_string());
                out.push(',');
            }
            out.push_str(&sigma_key(&self.sigma));
            let mut matched: Vec<String> = self
                .begins
                .iter()
                .zip(&self.used)
                .map(|(e, &u)| format!("{u}{e}"))
                .collect();
            matched.sort();
            out.push_str(&matched.join(";"));
            out
        }
    }

    struct Search<'a> {
        pr: &'a Protocol,
        sessions: Vec<Session>,
        goals: u8,
        runs: usize,
        attack: Option<Attack>,
        names: Vec<String>,
        visited: BTreeSet<String>,
    }

    impl<'a> Search<'a> {
        fn fail(&mut self, st: &SearchState, span: Span, what: String) {
            if self.attack.is_none() {
                self.attack = Some(Attack {
                    what,
                    span,
                    trace: st.trace.clone(),
                });
            }
        }

        fn advance(&mut self, st: &mut SearchState) -> bool {
            loop {
                let mut progress = false;
                for i in 0..self.sessions.len() {
                    while st.pc[i] < self.sessions[i].steps.len()
                        && self.sessions[i].steps[st.pc[i]].op != "recv"
                    {
                        let step = self.sessions[i].steps[st.pc[i]].clone();
                        let ss_id = self.sessions[i].id.clone();
                        let t = apply_sigma(&step.t, &st.sigma);
                        match step.op.as_str() {
                            "send" => {
                                st.trace.push(format!("{ss_id} sends {t}"));
                                st.known.push(t);
                            }
                            "begin" => {
                                st.begins.push(format!("{}|{t}", step.event));
                                st.used.push(false);
                                st.trace.push(format!("{ss_id} begins {}({t})", step.event));
                            }
                            "end" => {
                                st.trace.push(format!("{ss_id} ends {}({t})", step.event));
                                let key = format!("{}|{t}", step.event);
                                let mut matched = false;
                                for (j, b) in st.begins.iter().enumerate() {
                                    if *b == key && !st.used[j] {
                                        st.used[j] = true;
                                        matched = true;
                                        break;
                                    }
                                }
                                if !matched && (self.goals & GOAL_AGREEMENT) != 0 {
                                    self.fail(
                                        st,
                                        step.span,
                                        format!(
                                            "{ss_id} ends {}({t}) with no distinct earlier begin",
                                            step.event
                                        ),
                                    );
                                    return false;
                                }
                            }
                            _ => {}
                        }
                        st.pc[i] += 1;
                        progress = true;
                    }
                }
                if !progress {
                    break;
                }
            }
            self.check(st)
        }

        fn check(&mut self, st: &SearchState) -> bool {
            let k = Knowledge::new(&st.known);
            if (self.goals & GOAL_NAMES) != 0 {
                for ss in &self.sessions {
                    for n in &self.names {
                        let name = if ss.generated.contains(n) {
                            let suffix = ss.id.strip_prefix(&ss.role).unwrap_or("");
                            format!("{n}{suffix}")
                        } else {
                            n.clone()
                        };
                        if k.derives(&MsgTerm::atom(name.clone(), Span::ZERO)) {
                            let span = self.pr.name_spans.get(n).copied().unwrap_or(self.pr.span);
                            self.fail(st, span, format!("the attacker learns {name}"));
                            return false;
                        }
                    }
                }
            }
            if (self.goals & (GOAL_SECRECY | GOAL_FORWARD)) == 0 {
                return true;
            }
            let compromised = if (self.goals & GOAL_FORWARD) != 0 {
                let mut extra = st.known.clone();
                for n in &self.pr.long_term {
                    extra.push(MsgTerm::atom(n.clone(), Span::ZERO));
                }
                Some(Knowledge::new(&extra))
            } else {
                None
            };
            for (i, ss) in self.sessions.iter().enumerate() {
                let done = st.pc[i] == ss.steps.len();
                if !done {
                    continue;
                }
                for c in &ss.claims {
                    let t = apply_sigma(&c.t, &st.sigma);
                    if !is_ground(&t) {
                        continue;
                    }
                    if (self.goals & GOAL_SECRECY) != 0 && k.derives(&t) {
                        self.fail(
                            st,
                            c.secret.span,
                            format!(
                                "the attacker derives {}'s secret {} = {t}",
                                ss.id, c.secret
                            ),
                        );
                        return false;
                    }
                    if let Some(comp) = &compromised
                        && comp.derives(&t)
                    {
                        self.fail(
                            st,
                            c.secret.span,
                            format!(
                                "revealing the long-term keys after {} completes discloses its secret {} = {t}",
                                ss.id, c.secret
                            ),
                        );
                        return false;
                    }
                }
            }
            true
        }

        fn explore(&mut self, mut st: SearchState) -> Result<(), CoreDiagnostic> {
            let key = st.key();
            if !self.visited.insert(key) {
                return Ok(());
            }
            self.runs += 1;
            if self.runs > MAX_RUNS {
                return Err(diagnostic(
                    DIAG_CODE,
                    self.pr.span,
                    format!(
                        "{}: the attacker search exceeded {MAX_RUNS} states",
                        self.pr.decl
                    ),
                ));
            }
            if !self.advance(&mut st) {
                return Ok(());
            }
            let k = Knowledge::new(&st.known);
            for i in 0..self.sessions.len() {
                if st.pc[i] >= self.sessions[i].steps.len() {
                    continue;
                }
                let step_t = self.sessions[i].steps[st.pc[i]].t.clone();
                let ss_id = self.sessions[i].id.clone();
                let sigmas = solve(&step_t, &st.sigma, &k, &self.sessions[i].types);
                for sigma in sigmas {
                    let mut next = st.clone();
                    let recv_msg = apply_sigma(&step_t, &sigma);
                    next.sigma = sigma;
                    next.pc[i] += 1;
                    next.trace.push(format!("{ss_id} receives {recv_msg}"));
                    self.explore(next)?;
                    if self.attack.is_some() {
                        return Ok(());
                    }
                }
            }
            Ok(())
        }
    }

    fn multisets<'a>(xs: &[&'a Script], n: usize) -> Vec<Vec<&'a Script>> {
        if n == 0 {
            return vec![Vec::new()];
        }
        let mut out = Vec::new();
        for (i, &x) in xs.iter().enumerate() {
            for rest in multisets(&xs[i..], n - 1) {
                let mut v = Vec::with_capacity(n);
                v.push(x);
                v.extend(rest);
                out.push(v);
            }
        }
        out
    }

    impl Protocol {
        fn analyze(&self, goals: u8) -> Result<Analysis, CoreDiagnostic> {
            let scripts = self.compile()?;
            let mut names: Vec<String> = self
                .fresh
                .iter()
                .chain(&self.long_term)
                .cloned()
                .collect();
            names.sort();
            names.dedup();

            let mut public = BTreeSet::new();
            public.insert(ATTACKER_NAME.to_string());
            for sc in &scripts {
                for st in &sc.steps {
                    collect_atoms(&st.t, &mut public);
                }
            }
            for t in &self.known {
                collect_atoms(t, &mut public);
            }
            let mut initial: Vec<MsgTerm> = public
                .into_iter()
                .filter(|n| {
                    !self.fresh.contains(n)
                        && !self.long_term.contains(n)
                        && !n.starts_with('?')
                })
                .map(|n| MsgTerm::atom(n, Span::ZERO))
                .collect();
            initial.extend(self.known.iter().cloned());

            let mut by_role: BTreeMap<&str, Vec<&Script>> = BTreeMap::new();
            for sc in &scripts {
                by_role.entry(sc.role.as_str()).or_default().push(sc);
            }
            let choices: Vec<Vec<Vec<&Script>>> = self
                .roles
                .iter()
                .map(|role| {
                    let rs = by_role.get(role.as_str()).map_or(&[][..], Vec::as_slice);
                    multisets(rs, SESSIONS)
                })
                .collect();

            let mut out = Analysis {
                sessions: 0,
                runs: 0,
                attack: None,
            };
            if choices.iter().any(Vec::is_empty) {
                return Ok(out);
            }
            let mut pick = vec![0usize; choices.len()];
            loop {
                let mut sessions = Vec::new();
                for (r, c) in choices.iter().enumerate() {
                    for &sc in &c[pick[r]] {
                        sessions.push(instantiate(sc, sessions.len() + 1));
                    }
                }
                let st = SearchState {
                    pc: vec![0; sessions.len()],
                    sigma: BTreeMap::new(),
                    known: initial.clone(),
                    begins: Vec::new(),
                    used: Vec::new(),
                    trace: Vec::new(),
                };
                let mut s = Search {
                    pr: self,
                    sessions,
                    goals,
                    runs: 0,
                    attack: None,
                    names: names.clone(),
                    visited: BTreeSet::new(),
                };
                let res = s.explore(st);
                out.sessions = s.sessions.len();
                out.runs += s.runs;
                res?;
                if s.attack.is_some() {
                    out.attack = s.attack;
                    return Ok(out);
                }
                if out.runs > MAX_RUNS {
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.span,
                        format!(
                            "{}: the attacker search exceeded {MAX_RUNS} states",
                            self.decl
                        ),
                    ));
                }
                let mut r = 0;
                while r < pick.len() {
                    pick[r] += 1;
                    if pick[r] < choices[r].len() {
                        break;
                    }
                    pick[r] = 0;
                    r += 1;
                }
                if r == pick.len() {
                    return Ok(out);
                }
            }
        }

        fn prove(&self, goals: u8) -> Result<Analysis, CoreDiagnostic> {
            let a = self.analyze(goals)?;
            if let Some(atk) = &a.attack {
                return Err(atk.diagnostic(&self.decl));
            }
            Ok(a)
        }

        // --- ProVerif rendering & validation ---

        fn proverif(&self) -> Result<String, CoreDiagnostic> {
            let scripts = self.compile()?;
            let mut b = String::new();
            b.push_str(
                "free c: channel.\n\
                 fun enc(bitstring, bitstring): bitstring.\n\
                 reduc forall k: bitstring, m: bitstring; dec(k, enc(k, m)) = m.\n\
                 fun pk(bitstring): bitstring.\n\
                 fun aenc(bitstring, bitstring): bitstring.\n\
                 reduc forall k: bitstring, m: bitstring; adec(k, aenc(pk(k), m)) = m.\n\
                 fun h(bitstring): bitstring.\n\
                 fun pair(bitstring, bitstring): bitstring.\n\
                 reduc forall x: bitstring, y: bitstring; fst(pair(x, y)) = x.\n\
                 reduc forall x: bitstring, y: bitstring; snd(pair(x, y)) = y.\n\
                 fun exp(bitstring, bitstring): bitstring.\n",
            );
            let mut names = BTreeSet::new();
            let mut bases = BTreeSet::new();
            fn collect(t: &MsgTerm, names: &mut BTreeSet<String>, bases: &mut BTreeSet<String>) {
                if t.fn_name.is_empty() && !t.is_var() {
                    names.insert(t.name.clone());
                }
                if t.fn_name == "exp"
                    && !t.args.is_empty()
                    && t.args[0].fn_name.is_empty()
                    && !t.args[0].is_var()
                {
                    bases.insert(t.args[0].name.clone());
                }
                for a in &t.args {
                    collect(a, names, bases);
                }
            }
            let mut events = BTreeSet::new();
            for sc in &scripts {
                for st in &sc.steps {
                    collect(&st.t, &mut names, &mut bases);
                    if !st.event.is_empty() {
                        events.insert(st.event.clone());
                    }
                }
                for c in &sc.claims {
                    collect(&c.t, &mut names, &mut bases);
                }
            }
            for t in &self.known {
                collect(t, &mut names, &mut bases);
            }
            for n in &names {
                let pvn = pv_name(n);
                if bases.contains(n) {
                    b.push_str(&format!(
                        "const {pvn}: bitstring.\nequation forall x: bitstring, y: bitstring; exp(exp({pvn}, x), y) = exp(exp({pvn}, y), x).\n"
                    ));
                } else if self.long_term.contains(n) {
                    b.push_str(&format!("free {pvn}: bitstring [private].\n"));
                } else if !self.fresh.contains(n) {
                    b.push_str(&format!("free {pvn}: bitstring.\n"));
                }
            }
            for e in &events {
                let pve = pv_name(e);
                b.push_str(&format!(
                    "event begin_{pve}(bitstring).\nevent end_{pve}(bitstring).\n\
                     query x: bitstring; inj-event(end_{pve}(x)) ==> inj-event(begin_{pve}(x)).\n"
                ));
            }
            for (i, sc) in scripts.iter().enumerate() {
                for j in 0..sc.claims.len() {
                    let w = format!("secret_{i}_{j}");
                    b.push_str(&format!(
                        "free {w}: bitstring [private].\nquery attacker({w}).\n"
                    ));
                }
            }
            let mut procs = Vec::with_capacity(scripts.len());
            for (i, sc) in scripts.iter().enumerate() {
                let name = format!("{}_{i}", pv_name(&sc.role));
                procs.push(format!("!{name}"));
                b.push_str(&format!("let {name} =\n"));
                for n in &sc.generated {
                    b.push_str(&format!("  new {}: bitstring;\n", pv_name(n)));
                }
                let mut bound = BTreeSet::new();
                for (k, st) in sc.steps.iter().enumerate() {
                    match st.op.as_str() {
                        "send" => b.push_str(&format!("  out(c, {});\n", pv_term(&st.t))),
                        "begin" | "end" => b.push_str(&format!(
                            "  event {}_{}({});\n",
                            st.op,
                            pv_name(&st.event),
                            pv_term(&st.t)
                        )),
                        "recv" => {
                            let m = format!("m{k}");
                            b.push_str(&format!("  in(c, {m}: bitstring);\n"));
                            pv_open(&mut b, &m, &st.t, &mut bound);
                        }
                        _ => {}
                    }
                }
                for (j, c) in sc.claims.iter().enumerate() {
                    b.push_str(&format!(
                        "  out(c, enc({}, secret_{i}_{j}));\n",
                        pv_term(&c.t)
                    ));
                }
                b.push_str("  0.\n");
            }
            b.push_str("process\n");
            b.push_str(&procs.join(" | "));
            b.push('\n');
            Ok(b)
        }
    }

    fn pv_all_bound(p: &MsgTerm, bound: &BTreeSet<String>) -> bool {
        if p.is_var() {
            return bound.contains(&p.name);
        }
        p.args.iter().all(|a| pv_all_bound(a, bound))
    }

    fn pv_open(b: &mut String, expr: &str, p: &MsgTerm, bound: &mut BTreeSet<String>) {
        if pv_all_bound(p, bound) {
            b.push_str(&format!("  if {expr} = {} then\n", pv_term(p)));
        } else if p.is_var() {
            bound.insert(p.name.clone());
            b.push_str(&format!("  let {} = {expr} in\n", pv_name(&p.name)));
        } else if p.fn_name == "pair" && p.args.len() == 2 {
            pv_open(b, &format!("fst({expr})"), &p.args[0], bound);
            pv_open(b, &format!("snd({expr})"), &p.args[1], bound);
        } else if p.fn_name == "enc" && p.args.len() == 2 {
            pv_open(
                b,
                &format!("dec({}, {expr})", pv_term(&p.args[0])),
                &p.args[1],
                bound,
            );
        } else if p.args.len() == 2 && !p.args[0].args.is_empty() {
            pv_open(
                b,
                &format!("adec({}, {expr})", pv_term(&p.args[0].args[0])),
                &p.args[1],
                bound,
            );
        }
    }

    fn pv_name(n: &str) -> String {
        let mut out = String::new();
        for r in n.chars() {
            if r.is_ascii_alphanumeric() || r == '_' {
                out.push(r);
            } else if r == '?' {
                out.push_str("v_");
            } else {
                out.push_str(&format!("_{:x}_", r as u32));
            }
        }
        if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
            format!("n_{out}")
        } else {
            out
        }
    }

    fn pv_term(t: &MsgTerm) -> String {
        if t.fn_name.is_empty() {
            return pv_name(&t.name);
        }
        if t.fn_name == "exp" && t.args.len() > 2 {
            let inner = MsgTerm::app("exp", t.args[..t.args.len() - 1].to_vec(), Span::ZERO);
            return format!(
                "exp({}, {})",
                pv_term(&inner),
                pv_term(t.args.last().unwrap())
            );
        }
        let parts: Vec<String> = t.args.iter().map(pv_term).collect();
        format!("{}({})", t.fn_name, parts.join(", "))
    }

    fn split_args(s: &str) -> Vec<&str> {
        let mut out = Vec::new();
        let mut depth = 0usize;
        let mut start = 0usize;
        for (i, c) in s.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        if !s.trim().is_empty() {
            out.push(&s[start..]);
        }
        out
    }

    fn check_proverif(src: &str) -> Result<(), String> {
        let mut arity: BTreeMap<String, usize> = BTreeMap::new();
        let mut names: BTreeSet<String> = BTreeSet::new();
        names.insert("c".to_string());
        let mut events: BTreeSet<String> = BTreeSet::new();
        let mut roles: BTreeSet<String> = BTreeSet::new();

        fn check_term(
            s: &str,
            arity: &BTreeMap<String, usize>,
            names: &BTreeSet<String>,
            bound: Option<&BTreeSet<String>>,
        ) -> Result<(), String> {
            let s = s.trim();
            let Some(open) = s.find('(') else {
                if !names.contains(s) && !bound.is_some_and(|b| b.contains(s)) {
                    return Err(format!("proverif: undeclared name {s:?}"));
                }
                return Ok(());
            };
            let fn_name = &s[..open];
            if !s.ends_with(')') {
                return Err(format!("proverif: malformed term {s:?}"));
            }
            let args = split_args(&s[open + 1..s.len() - 1]);
            if arity.get(fn_name).copied() != Some(args.len()) {
                return Err(format!(
                    "proverif: {fn_name}/{} is not a declared function",
                    args.len()
                ));
            }
            for a in args {
                check_term(a, arity, names, bound)?;
            }
            Ok(())
        }

        let lines: Vec<&str> = src.trim().lines().collect();
        let mut i = 0usize;
        while i < lines.len() {
            let line = lines[i].trim();
            if let Some(sig) = line.strip_prefix("fun ") {
                let Some(open) = sig.find('(') else {
                    return Err(format!("proverif: malformed {line:?}"));
                };
                let Some(close) = sig.find(')') else {
                    return Err(format!("proverif: malformed {line:?}"));
                };
                if close < open {
                    return Err(format!("proverif: malformed {line:?}"));
                }
                arity.insert(sig[..open].to_string(), split_args(&sig[open + 1..close]).len());
            } else if let Some(rest) = line.strip_prefix("reduc forall ") {
                let Some((_, body)) = rest.split_once(';') else {
                    return Err(format!("proverif: malformed {line:?}"));
                };
                if !line.ends_with('.') || !body.contains('=') {
                    return Err(format!("proverif: malformed {line:?}"));
                }
                let lhs = body.rsplit_once('=').unwrap().0.trim();
                let Some(open) = lhs.find('(') else {
                    return Err(format!("proverif: malformed {line:?}"));
                };
                if !lhs.ends_with(')') {
                    return Err(format!("proverif: malformed {line:?}"));
                }
                let fn_name = lhs[..open].trim();
                arity.insert(
                    fn_name.to_string(),
                    split_args(&lhs[open + 1..lhs.len() - 1]).len(),
                );
            } else if line.starts_with("equation ") {
                if !line.ends_with('.') || !line.contains('=') {
                    return Err(format!("proverif: malformed {line:?}"));
                }
            } else if line.starts_with("free ") || line.starts_with("const ") {
                let fields: Vec<&str> = line.split_whitespace().collect();
                let Some((name, _)) = fields.get(1).and_then(|f| f.split_once(':')) else {
                    return Err(format!("proverif: malformed {line:?}"));
                };
                names.insert(name.to_string());
            } else if let Some(rest) = line.strip_prefix("event ") {
                let (name, _) = rest.split_once('(').unwrap_or((rest, ""));
                events.insert(name.to_string());
            } else if let Some(rest) = line.strip_prefix("query attacker(") {
                let inner = rest.strip_suffix(").").unwrap_or(rest);
                check_term(inner, &arity, &names, None)?;
            } else if line.starts_with("query x: bitstring; inj-event(") {
                let trimmed = line.strip_suffix('.').unwrap_or(line);
                for part in trimmed.split("inj-event(").skip(1) {
                    let (name, _) = part.split_once('(').unwrap_or((part, ""));
                    if !events.contains(name) {
                        return Err(format!("proverif: query on undeclared event {name}"));
                    }
                }
            } else if let Some(rest) = line.strip_prefix("let ").and_then(|s| s.strip_suffix(" ="))
            {
                roles.insert(rest.to_string());
                let mut bound = BTreeSet::new();
                i += 1;
                while i < lines.len() && lines[i].trim() != "0." {
                    let step = lines[i].trim();
                    if let Some(n) = step
                        .strip_prefix("new ")
                        .and_then(|s| s.strip_suffix(": bitstring;"))
                    {
                        bound.insert(n.to_string());
                    } else if let Some(inner) = step
                        .strip_prefix("out(c, ")
                        .and_then(|s| s.strip_suffix(");"))
                    {
                        check_term(inner, &arity, &names, Some(&bound))?;
                    } else if let Some(n) = step
                        .strip_prefix("in(c, ")
                        .and_then(|s| s.strip_suffix(": bitstring);"))
                    {
                        bound.insert(n.to_string());
                    } else if let Some(inner) = step
                        .strip_prefix("let ")
                        .and_then(|s| s.strip_suffix(" in"))
                    {
                        let Some((v, e)) = inner.split_once(" = ") else {
                            return Err(format!("proverif: malformed {step:?}"));
                        };
                        check_term(e, &arity, &names, Some(&bound))?;
                        bound.insert(v.to_string());
                    } else if let Some(inner) = step
                        .strip_prefix("if ")
                        .and_then(|s| s.strip_suffix(" then"))
                    {
                        let Some((l, r)) = inner.split_once(" = ") else {
                            return Err(format!("proverif: malformed {step:?}"));
                        };
                        check_term(l, &arity, &names, Some(&bound))?;
                        check_term(r, &arity, &names, Some(&bound))?;
                    } else if let Some(inner) = step
                        .strip_prefix("event ")
                        .and_then(|s| s.strip_suffix(");"))
                    {
                        let (name, arg) = inner.split_once('(').unwrap_or((inner, ""));
                        if !events.contains(name) {
                            return Err(format!("proverif: undeclared event {name}"));
                        }
                        check_term(arg, &arity, &names, Some(&bound))?;
                    } else {
                        return Err(format!("proverif: malformed process step {step:?}"));
                    }
                    i += 1;
                }
                if i == lines.len() {
                    return Err("proverif: unterminated process".to_string());
                }
            } else if line == "process" {
                if i + 1 >= lines.len() {
                    return Err("proverif: no main process".to_string());
                }
                for r in lines[i + 1].split('|') {
                    let rname = r.trim().strip_prefix('!').unwrap_or(r.trim());
                    if !roles.contains(rname) {
                        return Err(format!("proverif: the process runs undefined role {r:?}"));
                    }
                }
                i += 1;
            } else {
                return Err(format!("proverif: unexpected line {line:?}"));
            }
            i += 1;
        }
        Ok(())
    }

    fn run_proverif(decl: &str, model: &str) -> Result<ExternalResult, String> {
        let (mut ext, out) = run_external("proverif", "model.pv", model.as_bytes(), &[])?;
        if ext.status == ExternalStatus::Skipped {
            return Ok(ext);
        }
        let text = String::from_utf8_lossy(&out);
        let mut results = Vec::new();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("RESULT ") {
                for verdict in ["true", "false", "cannot be proved"] {
                    let suffix = format!(" is {verdict}.");
                    if let Some(query) = rest.strip_suffix(&suffix) {
                        results.push((query.to_string(), verdict));
                        break;
                    }
                }
            }
        }
        if results.is_empty() {
            return Err(format!("{decl}: ProVerif reported no results:\n{text}"));
        }
        let mut unproved = Vec::new();
        for (query, verdict) in results {
            match verdict {
                "false" => {
                    return Err(format!(
                        "{decl}: ProVerif finds an attack on {query} with unbounded sessions"
                    ));
                }
                "cannot be proved" => unproved.push(query),
                _ => {}
            }
        }
        if !unproved.is_empty() {
            ext.detail = format!("cannot be proved: {}", unproved.join("; "));
        }
        Ok(ext)
    }

    fn proverif_model(pr: &Protocol) -> Result<(String, ExternalResult), DomainError> {
        let pv = pr.proverif()?;
        check_proverif(&pv)?;
        let ext = run_proverif(&pr.decl, &pv)?;
        Ok((pv, ext))
    }

    // --- Pass & emitter entry points ---

    fn each_protocol(
        v: &DomainView,
        mut f: impl FnMut(&Protocol) -> Result<CborValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(ps.len());
        for pr in &ps {
            let r = f(pr)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(pr.name.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn pass_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            pr.typecheck()?;
            Ok(cbor_map([
                (
                    "roles",
                    CborValue::Array(pr.roles.iter().cloned().map(CborValue::Text).collect()),
                ),
                ("actions", CborValue::Uint(pr.actions.len() as u64)),
            ]))
        })
    }

    fn pass_dy_adversary(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let a = pr.prove(GOAL_SECRECY | GOAL_AGREEMENT)?;
            Ok(cbor_map([
                ("secrets", CborValue::Uint(pr.secrets.len() as u64)),
                ("sessions", CborValue::Uint(a.sessions as u64)),
                ("states", CborValue::Uint(a.runs as u64)),
            ]))
        })
    }

    fn pass_ifc_secret(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let a = pr.prove(GOAL_NAMES | GOAL_SECRECY)?;
            let mut protected: Vec<String> = pr
                .fresh
                .iter()
                .chain(&pr.long_term)
                .cloned()
                .collect();
            protected.sort();
            protected.dedup();
            Ok(cbor_map([
                (
                    "protected",
                    CborValue::Array(protected.into_iter().map(CborValue::Text).collect()),
                ),
                ("states", CborValue::Uint(a.runs as u64)),
            ]))
        })
    }

    fn pass_equiv_by_typing(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let n = pr.check_branch_equivalence()?;
            Ok(cbor_map([("branches", CborValue::Uint(n as u64))]))
        })
    }

    fn pass_computational_soundness(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            pr.check_computational_soundness()?;
            Ok(cbor_map([("ind_cca_conditions", CborValue::Bool(true))]))
        })
    }

    fn pass_impl_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let n = pr.check_implementation()?;
            Ok(cbor_map([("implementations", CborValue::Uint(n as u64))]))
        })
    }

    fn pass_fs_pcs(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let a = pr.prove(GOAL_FORWARD)?;
            Ok(cbor_map([
                ("sessions", CborValue::Uint(a.sessions as u64)),
                ("states", CborValue::Uint(a.runs as u64)),
            ]))
        })
    }

    fn pass_proverif_bridge(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_protocol(v, |pr| {
            let (pv, ext) = proverif_model(pr)?;
            Ok(cbor_map([
                ("proverif", CborValue::Text(pv)),
                ("external", ext.to_cbor()),
            ]))
        })
    }

    fn emit_proverif(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let ps = extract(v)?;
        require_single("proverif", "protocol", ps.len())?;
        let (pv, _) = proverif_model(&ps[0]).map_err(|e| match e {
            DomainError::Diagnostic(d) => DomainError::Diagnostic(d),
            DomainError::Message(m) => DomainError::Message(format!("--emit proverif: {m}")),
        })?;
        Ok(pv.into_bytes())
    }
}

// ===========================================================================
// Domain 2: quantum (linear qubits, QEC stabilizer codes, Pauli frame, DQC, QASM)
// ===========================================================================

mod quantum {
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

    use hi_base::{Mult, Span};
    use hi_hash::CborValue;
    use hi_kernel::ast::{
        Binding, Case, CoreDiagnostic, Decl, Pattern, PatternKind, Term, TermKind,
    };
    use serde_json::{Value as JsonValue, json};

    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map, json_to_cbor, require_single,
    };
    use crate::view::{
        DomainView, Value, ValueKind, base_name, diagnostic, operation_parts, walk_term,
    };

    pub const DIAG_CODE: &str = "domain-quantum";
    const QUBIT_TYPE: &str = "std::quantum::Qubit";
    const QUBITS_TYPE: &str = "std::quantum::Qubits";
    const BOTH_CTOR: &str = "std::quantum::Both";
    const MAX_VERIFY_QUBITS: usize = 12;
    const FACTORY_CYCLES: usize = 11;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/crypto_quantum.rs::quantum",
        subject: "",
        effects: Some(&["Net", "QEC", "Quantum"]),
        passes: &[
            DomainPassSpec {
                name: "quantum-linear-check",
                class: DomainClass::Check,
                run: pass_linear_check,
            },
            DomainPassSpec {
                name: "qec-code-typecheck",
                class: DomainClass::Check,
                run: pass_code_typecheck,
            },
            DomainPassSpec {
                name: "syndrome-extract-verify",
                class: DomainClass::Check,
                run: pass_syndrome_check,
            },
            DomainPassSpec {
                name: "distance-proof-check",
                class: DomainClass::Check,
                run: pass_distance_check,
            },
            DomainPassSpec {
                name: "pauli-frame-lower",
                class: DomainClass::Transform,
                run: pass_pauli_frame_lower,
            },
            DomainPassSpec {
                name: "magic-state-plan",
                class: DomainClass::Artifact,
                run: pass_magic_state_plan,
            },
            DomainPassSpec {
                name: "decoder-interface-check",
                class: DomainClass::Check,
                run: pass_decoder_check,
            },
            DomainPassSpec {
                name: "surface-map",
                class: DomainClass::Artifact,
                run: pass_surface_map,
            },
            DomainPassSpec {
                name: "qft-resource-grade",
                class: DomainClass::Report,
                run: pass_qft_resource_grade,
            },
            DomainPassSpec {
                name: "dqc-partition",
                class: DomainClass::Report,
                run: pass_dqc_partition,
            },
            DomainPassSpec {
                name: "epr-schedule",
                class: DomainClass::Report,
                run: pass_epr_schedule,
            },
            DomainPassSpec {
                name: "telegate-lower",
                class: DomainClass::Transform,
                run: pass_telegate_lower,
            },
            DomainPassSpec {
                name: "qubit-lifetime-milp",
                class: DomainClass::Transform,
                run: pass_qubit_lifetime_milp,
            },
            DomainPassSpec {
                name: "topology-map",
                class: DomainClass::Report,
                run: pass_topology_map,
            },
            DomainPassSpec {
                name: "network-program-lower",
                class: DomainClass::Artifact,
                run: pass_network_program_lower,
            },
            DomainPassSpec {
                name: "dqc-verify",
                class: DomainClass::Check,
                run: pass_dqc_verify,
            },
            DomainPassSpec {
                name: "bell-protocol-check",
                class: DomainClass::Check,
                run: pass_bell_protocol_check,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "qasm",
                emit: emit_qasm,
            },
            DomainEmitterSpec {
                name: "qnode",
                emit: emit_qnode,
            },
            DomainEmitterSpec {
                name: "magic",
                emit: emit_magic,
            },
            DomainEmitterSpec {
                name: "surface",
                emit: emit_surface,
            },
        ],
    };

    // --- Minimal exact complex arithmetic ---

    #[derive(Debug, Clone, Copy, Default)]
    struct C64 {
        re: f64,
        im: f64,
    }

    impl C64 {
        const ZERO: Self = Self { re: 0.0, im: 0.0 };
        const ONE: Self = Self { re: 1.0, im: 0.0 };
        const I: Self = Self { re: 0.0, im: 1.0 };
        const NEG_I: Self = Self { re: 0.0, im: -1.0 };

        const fn new(re: f64, im: f64) -> Self {
            Self { re, im }
        }

        fn add(self, o: Self) -> Self {
            Self::new(self.re + o.re, self.im + o.im)
        }

        fn sub(self, o: Self) -> Self {
            Self::new(self.re - o.re, self.im - o.im)
        }

        fn mul(self, o: Self) -> Self {
            Self::new(
                self.re * o.re - self.im * o.im,
                self.re * o.im + self.im * o.re,
            )
        }

        fn div(self, o: Self) -> Self {
            let denom = o.re * o.re + o.im * o.im;
            Self::new(
                (self.re * o.re + self.im * o.im) / denom,
                (self.im * o.re - self.re * o.im) / denom,
            )
        }

        fn neg(self) -> Self {
            Self::new(-self.re, -self.im)
        }

        fn conj(self) -> Self {
            Self::new(self.re, -self.im)
        }

        fn norm_sq(self) -> f64 {
            self.re * self.re + self.im * self.im
        }

        fn abs(self) -> f64 {
            self.re.hypot(self.im)
        }

        fn is_zero(self) -> bool {
            self.re == 0.0 && self.im == 0.0
        }
    }

    // --- Circuit IR ---

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct Control {
        bit: usize,
        value: bool,
    }

    #[derive(Debug, Clone)]
    struct Gate {
        name: String,
        qubits: Vec<usize>,
        bit: usize,
        cond: Option<Control>,
        span: Span,
    }

    impl Gate {
        fn is_two_qubit(&self) -> bool {
            self.qubits.len() == 2 && self.name != "bell"
        }

        fn clifford(&self) -> bool {
            self.name != "t" && self.name != "tdg"
        }

        fn unitary(&self) -> bool {
            !matches!(self.name.as_str(), "measure" | "alloc" | "bell")
        }

        fn key(&self) -> String {
            format!("{:?}{:?}{}{:?}", self.name, self.qubits, self.bit, self.cond)
        }
    }

    #[derive(Debug, Clone)]
    struct BellPair {
        a: usize,
        b: usize,
        wires: [usize; 2],
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Decoder {
        syndrome: Vec<Option<usize>>,
        spans: Vec<Span>,
        span: Span,
        applied: bool,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum QValKind {
        Classical,
        Wire,
        Pair,
        Bit,
        Decode,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct QVal {
        kind: QValKind,
        wires: [usize; 2],
        bit: usize,
        dec: usize,
    }

    impl QVal {
        const CLASSICAL: Self = Self {
            kind: QValKind::Classical,
            wires: [0, 0],
            bit: 0,
            dec: 0,
        };
        const fn wire(w: usize) -> Self {
            Self {
                kind: QValKind::Wire,
                wires: [w, 0],
                bit: 0,
                dec: 0,
            }
        }
        const fn pair(a: usize, b: usize) -> Self {
            Self {
                kind: QValKind::Pair,
                wires: [a, b],
                bit: 0,
                dec: 0,
            }
        }
        const fn bit(b: usize) -> Self {
            Self {
                kind: QValKind::Bit,
                wires: [0, 0],
                bit: b,
                dec: 0,
            }
        }
        const fn decode(d: usize) -> Self {
            Self {
                kind: QValKind::Decode,
                wires: [0, 0],
                bit: 0,
                dec: d,
            }
        }
    }

    #[derive(Debug, Clone)]
    struct QStmt {
        bind: Option<Binding>,
        value: Term,
        free: BTreeMap<String, QVal>,
    }

    #[derive(Debug, Clone)]
    struct QTypes {
        qubit: Term,
        qubits: Term,
        boolean: Term,
        both: String,
    }

    #[derive(Debug, Clone)]
    struct CircuitSource {
        decl: Decl,
        inputs: Vec<String>,
        labels: BTreeMap<String, String>,
        types: QTypes,
        stmts: Vec<QStmt>,
        result_q: Option<QVal>,
        result_ty: Option<Term>,
    }

    #[derive(Debug, Clone)]
    struct Circuit {
        decl: String,
        n: usize,
        bits: usize,
        inputs: usize,
        gates: Vec<Gate>,
        units: Vec<Option<usize>>,
        pairs: Vec<BellPair>,
        decoders: Vec<Decoder>,
        dropped: Vec<usize>,
        origins: Vec<Span>,
        src: Option<CircuitSource>,
    }

    fn gate_arity(name: &str) -> Option<usize> {
        match name {
            "h" | "x" | "y" | "z" | "s" | "sdg" | "t" | "tdg" | "measure" | "alloc" => Some(1),
            "cnot" | "cz" | "swap" | "bell" => Some(2),
            _ => None,
        }
    }

    fn con_name(mut t: &Term) -> &str {
        while matches!(
            t.kind,
            TermKind::Computation | TermKind::Mult | TermKind::GradeAnn
        ) && !t.args.is_empty()
        {
            t = &t.args[0];
        }
        if t.kind == TermKind::Con {
            &t.name
        } else {
            ""
        }
    }

    fn std_quantum(v: &DomainView) -> bool {
        let Some(e) = v.effect("Quantum") else {
            return false;
        };
        for op in &e.ops {
            if op.name == "qalloc" {
                return op.ty.as_deref().is_some_and(|ty| {
                    ty.kind == TermKind::Pi
                        && !ty.args.is_empty()
                        && con_name(&ty.args[0]) == QUBIT_TYPE
                });
            }
        }
        false
    }

    fn extract_circuits(v: &DomainView) -> Result<Vec<Circuit>, CoreDiagnostic> {
        if !std_quantum(v) {
            return Ok(Vec::new());
        }
        let mut quantum_decls = BTreeSet::new();
        for t in &v.traces {
            if t.events
                .iter()
                .any(|e| e.effect == "Quantum" || e.op == "entangle")
            {
                quantum_decls.insert(t.decl.clone());
            }
        }
        let mut called = BTreeSet::new();
        for name in &quantum_decls {
            if let Some(body) = v.decl(name).and_then(|d| d.body.as_deref()) {
                walk_term(body, &mut |t| {
                    if t.kind == TermKind::App
                        && let Some(head) = t.args.first()
                        && head.kind == TermKind::Var
                        && quantum_decls.contains(&head.name)
                        && head.name != *name
                    {
                        called.insert(head.name.clone());
                    }
                });
            }
        }
        let mut out = Vec::new();
        for t in &v.traces {
            if !quantum_decls.contains(&t.decl) || called.contains(&t.decl) {
                continue;
            }
            if let Some(d) = v.decl(&t.decl) {
                out.push(extract_circuit(v, d)?);
            }
        }
        Ok(out)
    }

    struct CircuitExtractor<'a> {
        v: &'a DomainView,
        c: Circuit,
        src: CircuitSource,
        live: BTreeMap<usize, bool>,
        depth: usize,
        in_branch: bool,
    }

    fn extract_circuit(v: &DomainView, d: &Decl) -> Result<Circuit, CoreDiagnostic> {
        let mut x = CircuitExtractor {
            v,
            c: Circuit {
                decl: d.name.clone(),
                n: 0,
                bits: 0,
                inputs: 0,
                gates: Vec::new(),
                units: Vec::new(),
                pairs: Vec::new(),
                decoders: Vec::new(),
                dropped: Vec::new(),
                origins: Vec::new(),
                src: None,
            },
            src: CircuitSource {
                decl: d.clone(),
                inputs: Vec::new(),
                labels: BTreeMap::new(),
                types: QTypes {
                    qubit: Term {
                        kind: TermKind::Con,
                        name: QUBIT_TYPE.to_string(),
                        span: d.span,
                        ..Term::default()
                    },
                    qubits: Term {
                        kind: TermKind::Con,
                        name: QUBITS_TYPE.to_string(),
                        span: d.span,
                        ..Term::default()
                    },
                    boolean: Term {
                        kind: TermKind::Con,
                        name: "Bool".to_string(),
                        span: d.span,
                        ..Term::default()
                    },
                    both: BOTH_CTOR.to_string(),
                },
                stmts: Vec::new(),
                result_q: None,
                result_ty: d.result.as_deref().cloned(),
            },
            live: BTreeMap::new(),
            depth: 0,
            in_branch: false,
        };
        let mut env = BTreeMap::new();
        for p in &d.params {
            if let Some(ty) = p.ty.as_deref() {
                if con_name(ty) == QUBIT_TYPE {
                    let w = x.wire(None, p.span);
                    x.c.inputs += 1;
                    x.src.inputs.push(p.name.clone());
                    env.insert(p.name.clone(), QVal::wire(w));
                    continue;
                }
                if ty.to_string().contains(QUBIT_TYPE) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        p.span,
                        format!(
                            "{}: parameter {} holds qubits inside {ty}; a circuit takes its qubits as Qubit parameters",
                            d.name, p.name
                        ),
                    ));
                }
            }
            env.insert(p.name.clone(), QVal::CLASSICAL);
        }
        x.body(d.body.as_deref(), &env)?;
        if let Some(r) = x.src.result_q
            && matches!(r.kind, QValKind::Wire | QValKind::Pair)
        {
            x.live.insert(r.wires[0], false);
            if r.kind == QValKind::Pair {
                x.live.insert(r.wires[1], false);
            }
        }
        for st in &x.src.stmts {
            for v in st.free.values() {
                if matches!(v.kind, QValKind::Wire | QValKind::Pair) {
                    x.live.insert(v.wires[0], false);
                    if v.kind == QValKind::Pair {
                        x.live.insert(v.wires[1], false);
                    }
                }
            }
        }
        for w in 0..x.c.n {
            if x.live.get(&w).copied().unwrap_or(false) {
                x.c.dropped.push(w);
            }
        }
        x.c.src = Some(x.src);
        Ok(x.c)
    }

    fn collect_pat_names(p: &Pattern, out: &mut Vec<String>) {
        if p.kind == PatternKind::Var {
            out.push(p.name.clone());
        }
        for a in &p.args {
            collect_pat_names(a, out);
        }
    }

    fn is_pair_pattern(p: Option<&Pattern>) -> bool {
        let Some(p) = p else {
            return false;
        };
        p.kind == PatternKind::Ctor
            && p.name == BOTH_CTOR
            && p.args.len() == 2
            && p.args[0].kind == PatternKind::Var
            && p.args[1].kind == PatternKind::Var
    }

    fn term_is_quantum(t: &Term) -> bool {
        let mut found = false;
        walk_term(t, &mut |s| {
            if s.kind == TermKind::Perform {
                let (eff, _) = operation_parts(&s.name);
                if eff == "Quantum" || eff == "Net" {
                    found = true;
                }
            }
        });
        found
    }

    fn free_vals(t: &Term, env: &BTreeMap<String, QVal>) -> BTreeMap<String, QVal> {
        let mut out = BTreeMap::new();
        fn visit(
            t: &Term,
            env: &BTreeMap<String, QVal>,
            bound: &BTreeSet<String>,
            out: &mut BTreeMap<String, QVal>,
        ) {
            if t.kind == TermKind::Var {
                if !bound.contains(&t.name)
                    && let Some(&v) = env.get(&t.name)
                {
                    out.insert(t.name.clone(), v);
                }
                return;
            }
            let inner_owned;
            let inner = if !t.binds.is_empty() && matches!(t.kind, TermKind::Lam | TermKind::Let) {
                let mut s = bound.clone();
                for b in &t.binds {
                    s.insert(b.name.clone());
                }
                inner_owned = s;
                &inner_owned
            } else {
                bound
            };
            for (i, a) in t.args.iter().enumerate() {
                if t.kind == TermKind::Let && i == 0 {
                    visit(a, env, bound, out);
                } else {
                    visit(a, env, inner, out);
                }
            }
            for c in &t.cases {
                let mut cb = inner.clone();
                if let Some(p) = &c.pattern {
                    let mut pnames = Vec::new();
                    collect_pat_names(p, &mut pnames);
                    for n in pnames {
                        cb.insert(n);
                    }
                }
                if let Some(body) = c.body.as_deref() {
                    visit(body, env, &cb, out);
                }
            }
        }
        visit(t, env, &BTreeSet::new(), &mut out);
        out
    }

    fn mentions_any(t: &Term, env: &BTreeMap<String, QVal>) -> bool {
        free_vals(t, env)
            .values()
            .any(|v| v.kind != QValKind::Classical)
    }

    fn mentions_wire(t: &Term, env: &BTreeMap<String, QVal>) -> bool {
        free_vals(t, env)
            .values()
            .any(|v| matches!(v.kind, QValKind::Wire | QValKind::Pair))
    }

    fn kind_label(k: TermKind) -> &'static str {
        match k {
            TermKind::Match => "match",
            TermKind::Lam => "function",
            TermKind::Prod => "tuple",
            TermKind::Prim => "primitive operation",
            TermKind::Handle => "handler",
            _ => "term",
        }
    }

    impl<'a> CircuitExtractor<'a> {
        fn wire(&mut self, unit: Option<usize>, origin: Span) -> usize {
            let w = self.c.n;
            self.c.n += 1;
            self.c.units.push(unit);
            self.c.origins.push(origin);
            self.live.insert(w, true);
            w
        }

        fn diag(&self, span: Span, msg: impl Into<String>) -> CoreDiagnostic {
            diagnostic(DIAG_CODE, span, format!("{}: {}", self.c.decl, msg.into()))
        }

        fn body(
            &mut self,
            mut cur: Option<&Term>,
            initial_env: &BTreeMap<String, QVal>,
        ) -> Result<(), CoreDiagnostic> {
            let mut env = initial_env.clone();
            loop {
                match cur {
                    Some(t)
                        if t.kind == TermKind::Let
                            && t.args.len() == 2
                            && !t.binds.is_empty() =>
                    {
                        let b = &t.binds[0];
                        if let Some(dec) = self.qec(&t.args[0], &env)? {
                            self.classical(Some(b.clone()), &t.args[0], &env);
                            env.insert(b.name.clone(), dec);
                            cur = Some(&t.args[1]);
                            continue;
                        }
                        if !term_is_quantum(&t.args[0]) && !mentions_wire(&t.args[0], &env) {
                            self.classical(Some(b.clone()), &t.args[0], &env);
                            let mut v = QVal::CLASSICAL;
                            if t.args[0].kind == TermKind::Var
                                && let Some(&aliased) = env.get(&t.args[0].name)
                            {
                                v = aliased;
                            }
                            env.insert(b.name.clone(), v);
                            cur = Some(&t.args[1]);
                            continue;
                        }
                        let r = self.expr(&t.args[0], &env)?;
                        env.insert(b.name.clone(), r);
                        cur = Some(&t.args[1]);
                    }
                    Some(t)
                        if t.kind == TermKind::Match
                            && t.args.len() == 1
                            && t.cases.len() == 1
                            && is_pair_pattern(t.cases[0].pattern.as_ref()) =>
                    {
                        let r = self.expr(&t.args[0], &env)?;
                        if r.kind != QValKind::Pair {
                            return Err(self.diag(
                                t.args[0].span,
                                "only a two-qubit gate's result is matched against Both",
                            ));
                        }
                        let p = &t.cases[0].pattern.as_ref().unwrap().args;
                        env.insert(p[0].name.clone(), QVal::wire(r.wires[0]));
                        env.insert(p[1].name.clone(), QVal::wire(r.wires[1]));
                        cur = t.cases[0].body.as_deref();
                    }
                    Some(t) => {
                        if !term_is_quantum(t) && !mentions_wire(t, &env) {
                            self.classical(None, t, &env);
                            return Ok(());
                        }
                        let r = self.expr(t, &env)?;
                        self.src.result_q = Some(r);
                        return Ok(());
                    }
                    None => {
                        return Err(self.diag(self.src.decl.span, "has no body"));
                    }
                }
            }
        }

        fn classical(&mut self, bind: Option<Binding>, value: &Term, env: &BTreeMap<String, QVal>) {
            self.src.stmts.push(QStmt {
                bind,
                value: value.clone(),
                free: free_vals(value, env),
            });
        }

        fn qec(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<Option<QVal>, CoreDiagnostic> {
            if t.kind != TermKind::Perform || t.args.len() != 1 {
                return Ok(None);
            }
            let (eff, op) = operation_parts(&t.name);
            if eff != "QEC" {
                return Ok(None);
            }
            match op {
                "decode" => {
                    let mut dec = Decoder {
                        syndrome: Vec::new(),
                        spans: Vec::new(),
                        span: t.span,
                        applied: false,
                    };
                    let mut l = &t.args[0];
                    loop {
                        if l.kind == TermKind::App
                            && l.args.len() >= 3
                            && l.args[0].kind == TermKind::Var
                            && l.args[0].name.ends_with("Cons")
                        {
                            let e = &l.args[l.args.len() - 2];
                            let bit = if e.kind == TermKind::Var {
                                env.get(&e.name)
                                    .filter(|v| v.kind == QValKind::Bit)
                                    .map(|v| v.bit)
                            } else {
                                None
                            };
                            dec.syndrome.push(bit);
                            dec.spans.push(e.span);
                            l = &l.args[l.args.len() - 1];
                            continue;
                        }
                        let is_nil = (l.kind == TermKind::Var && l.name.ends_with("Nil"))
                            || (l.kind == TermKind::App
                                && !l.args.is_empty()
                                && l.args[0].kind == TermKind::Var
                                && l.args[0].name.ends_with("Nil"));
                        if is_nil {
                            break;
                        }
                        return Err(self.diag(
                            l.span,
                            "the syndrome of decode is a list of measured bits written out with Cons and Nil",
                        ));
                    }
                    let idx = self.c.decoders.len();
                    self.c.decoders.push(dec);
                    Ok(Some(QVal::decode(idx)))
                }
                "correct" => {
                    let a = &t.args[0];
                    if a.kind == TermKind::Var
                        && let Some(v) = env.get(&a.name)
                        && v.kind == QValKind::Decode
                    {
                        self.c.decoders[v.dec].applied = true;
                        return Ok(Some(QVal::CLASSICAL));
                    }
                    Err(self.diag(
                        a.span,
                        "correct applies a decoder's result: its argument must be bound to a decode of measured syndrome bits",
                    ))
                }
                _ => Ok(None),
            }
        }

        fn consume(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<usize, CoreDiagnostic> {
            if t.kind != TermKind::Var {
                let r = self.expr(t, env)?;
                if r.kind != QValKind::Wire {
                    return Err(self.diag(t.span, "a gate operand is a qubit"));
                }
                self.live.insert(r.wires[0], false);
                return Ok(r.wires[0]);
            }
            let Some(&v) = env.get(&t.name) else {
                return Err(self.diag(
                    t.span,
                    format!("gate operand {} is not a qubit of the circuit", t.name),
                ));
            };
            if v.kind != QValKind::Wire {
                return Err(self.diag(
                    t.span,
                    format!("gate operand {} is not a qubit of the circuit", t.name),
                ));
            }
            if !self.live.get(&v.wires[0]).copied().unwrap_or(false) {
                return Err(self.diag(
                    t.span,
                    format!(
                        "qubit {} (wire {}) is used after it was consumed: a qubit cannot be cloned",
                        t.name, v.wires[0]
                    ),
                ));
            }
            self.live.insert(v.wires[0], false);
            Ok(v.wires[0])
        }

        fn expr(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<QVal, CoreDiagnostic> {
            let r = self.operation(t, env)?;
            if matches!(r.kind, QValKind::Wire | QValKind::Pair) {
                self.live.insert(r.wires[0], true);
                if r.kind == QValKind::Pair {
                    self.live.insert(r.wires[1], true);
                }
            }
            Ok(r)
        }

        fn operation(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<QVal, CoreDiagnostic> {
            match t.kind {
                TermKind::Var => {
                    let Some(&v) = env.get(&t.name) else {
                        return Err(self.diag(
                            t.span,
                            format!("{} is not a value of the circuit", t.name),
                        ));
                    };
                    match v.kind {
                        QValKind::Wire => {
                            self.consume(t, env)?;
                        }
                        QValKind::Pair => {
                            for w in v.wires {
                                if !self.live.get(&w).copied().unwrap_or(false) {
                                    return Err(self.diag(
                                        t.span,
                                        format!("qubit pair {} is used after it was consumed", t.name),
                                    ));
                                }
                                self.live.insert(w, false);
                            }
                        }
                        _ => {}
                    }
                    Ok(v)
                }
                TermKind::Perform => self.perform(t, env),
                TermKind::Let if t.args.len() == 2 => {
                    let v = self.expr(&t.args[0], env)?;
                    let mut next_env = env.clone();
                    if let Some(b) = t.binds.first()
                        && !b.name.is_empty()
                        && b.name != "_"
                    {
                        next_env.insert(b.name.clone(), v);
                    }
                    self.operation(&t.args[1], &next_env)
                }
                TermKind::If => self.controlled(t, env),
                TermKind::App => {
                    if t.args.len() == 3
                        && t.args[0].kind == TermKind::Var
                        && t.args[0].name == BOTH_CTOR
                    {
                        let a = self.consume(&t.args[1], env)?;
                        let b = self.consume(&t.args[2], env)?;
                        return Ok(QVal::pair(a, b));
                    }
                    if let Some(head) = t.args.first()
                        && head.kind == TermKind::Var
                        && let Some(d) = self.v.decl(&head.name)
                        && d.kind == "fn"
                        && d.body.is_some()
                    {
                        return self.inline(t, d, env);
                    }
                    Err(self.diag(
                        t.span,
                        format!(
                            "a qubit flows into a {}, which a circuit does not have: qubits pass through gates, measurements, Both pairs, classically controlled gates and calls of circuit functions",
                            kind_label(t.kind)
                        ),
                    ))
                }
                _ => Err(self.diag(
                    t.span,
                    format!(
                        "a qubit flows into a {}, which a circuit does not have: qubits pass through gates, measurements, Both pairs, classically controlled gates and calls of circuit functions",
                        kind_label(t.kind)
                    ),
                )),
            }
        }

        fn perform(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<QVal, CoreDiagnostic> {
            let (eff, op) = operation_parts(&t.name);
            if eff == "Net" && op == "entangle" {
                if self.in_branch {
                    return Err(self.diag(t.span, "entangle under a classical condition"));
                }
                if t.args.len() != 2 {
                    return Err(self.diag(t.span, "entangle takes two constant unit numbers"));
                }
                let mut units = [0usize; 2];
                for (i, a) in t.args.iter().enumerate() {
                    let u = self.v.eval(a).ok_or_else(|| {
                        self.diag(a.span, "entangle takes two constant unit numbers")
                    })?;
                    if !matches!(u.kind, ValueKind::Nat | ValueKind::Int) || u.int < 0 {
                        return Err(self.diag(a.span, "entangle takes two constant unit numbers"));
                    }
                    units[i] = u.int as usize;
                }
                self.src
                    .labels
                    .insert("entangle".to_string(), t.name.clone());
                let a = self.wire(Some(units[0]), t.span);
                let b = self.wire(Some(units[1]), t.span);
                self.c.gates.push(Gate {
                    name: "bell".to_string(),
                    qubits: vec![a, b],
                    bit: 0,
                    cond: None,
                    span: t.span,
                });
                self.c.pairs.push(BellPair {
                    a: units[0],
                    b: units[1],
                    wires: [a, b],
                    span: t.span,
                });
                return Ok(QVal::pair(a, b));
            }
            if eff != "Quantum" {
                return Err(self.diag(
                    t.span,
                    format!("performs {}, which is not an operation of a circuit", t.name),
                ));
            }
            self.src.labels.insert(op.to_string(), t.name.clone());
            match op {
                "qalloc" => {
                    if self.in_branch {
                        return Err(self.diag(t.span, "qalloc under a classical condition"));
                    }
                    let w = self.wire(None, t.span);
                    self.c.gates.push(Gate {
                        name: "alloc".to_string(),
                        qubits: vec![w],
                        bit: 0,
                        cond: None,
                        span: t.span,
                    });
                    return Ok(QVal::wire(w));
                }
                "mz" => {
                    if self.in_branch {
                        return Err(self.diag(t.span, "a measurement under a classical condition"));
                    }
                    let w = self.consume(&t.args[0], env)?;
                    let b = self.c.bits;
                    self.c.bits += 1;
                    self.c.gates.push(Gate {
                        name: "measure".to_string(),
                        qubits: vec![w],
                        bit: b,
                        cond: None,
                        span: t.span,
                    });
                    return Ok(QVal::bit(b));
                }
                _ => {}
            }
            let Some(n) = gate_arity(op) else {
                return Err(self.diag(t.span, format!("{} is not a gate", t.name)));
            };
            if t.args.len() != n {
                return Err(self.diag(t.span, format!("{} is not a gate", t.name)));
            }
            let mut qubits = Vec::with_capacity(n);
            for a in &t.args {
                qubits.push(self.consume(a, env)?);
            }
            let ret = if n == 2 {
                QVal::pair(qubits[0], qubits[1])
            } else {
                QVal::wire(qubits[0])
            };
            self.c.gates.push(Gate {
                name: op.to_string(),
                qubits,
                bit: 0,
                cond: None,
                span: t.span,
            });
            Ok(ret)
        }

        fn controlled(
            &mut self,
            t: &Term,
            env: &BTreeMap<String, QVal>,
        ) -> Result<QVal, CoreDiagnostic> {
            if t.args.len() != 3 || t.args[0].kind != TermKind::Var {
                return Err(self.diag(
                    t.span,
                    "a conditional over qubits tests a measured bit variable",
                ));
            }
            let Some(bit_val) = env.get(&t.args[0].name).filter(|v| v.kind == QValKind::Bit) else {
                return Err(self.diag(
                    t.span,
                    "a conditional over qubits tests a measured bit variable",
                ));
            };
            if self.in_branch {
                return Err(self.diag(t.span, "nested classical control"));
            }
            let bit = bit_val.bit;
            let saved_live = self.live.clone();
            let mut results = [QVal::CLASSICAL; 2];
            let mut after = [BTreeMap::new(), BTreeMap::new()];
            self.in_branch = true;
            for arm in 0..2 {
                self.live = saved_live.clone();
                let from = self.c.gates.len();
                let res = self.expr(&t.args[1 + arm], env);
                let r = match res {
                    Ok(v) => v,
                    Err(e) => {
                        self.in_branch = false;
                        return Err(e);
                    }
                };
                for g in &mut self.c.gates[from..] {
                    g.cond = Some(Control {
                        bit,
                        value: arm == 0,
                    });
                }
                results[arm] = r;
                after[arm] = self.live.clone();
            }
            self.in_branch = false;
            if results[0] != results[1] || !equal_live(&after[0], &after[1]) {
                return Err(self.diag(
                    t.span,
                    "the branches of a classically controlled gate act on different qubits",
                ));
            }
            Ok(results[0])
        }

        fn inline(
            &mut self,
            t: &Term,
            d: &Decl,
            env: &BTreeMap<String, QVal>,
        ) -> Result<QVal, CoreDiagnostic> {
            if self.depth > 32 {
                return Err(self.diag(t.span, "circuit calls nest deeper than 32 (recursion)"));
            }
            let args = &t.args[1..];
            if args.len() != d.params.len() {
                return Err(self.diag(t.span, format!("{} is applied partially", d.name)));
            }
            let mut inner = BTreeMap::new();
            for (i, p) in d.params.iter().enumerate() {
                if p.ty.as_deref().is_some_and(|ty| con_name(ty) == QUBIT_TYPE) {
                    let w = self.consume(&args[i], env)?;
                    self.live.insert(w, true);
                    inner.insert(p.name.clone(), QVal::wire(w));
                    continue;
                }
                if mentions_any(&args[i], env) {
                    return Err(self.diag(
                        args[i].span,
                        format!(
                            "a circuit value passed as classical argument {} of {}",
                            p.name, d.name
                        ),
                    ));
                }
                if self.v.eval(&args[i]).is_none() {
                    return Err(self.diag(
                        args[i].span,
                        format!(
                            "classical argument {} of the inlined circuit {} is not a constant",
                            p.name, d.name
                        ),
                    ));
                }
                inner.insert(p.name.clone(), QVal::CLASSICAL);
            }
            self.depth += 1;
            let mut b = d.body.as_deref();
            while let Some(cur) = b {
                if cur.kind == TermKind::Let
                    && cur.args.len() == 2
                    && !cur.binds.is_empty()
                    && (term_is_quantum(&cur.args[0]) || mentions_any(&cur.args[0], &inner))
                {
                    let r = match self.expr(&cur.args[0], &inner) {
                        Ok(v) => v,
                        Err(e) => {
                            self.depth -= 1;
                            return Err(e);
                        }
                    };
                    inner.insert(cur.binds[0].name.clone(), r);
                    b = Some(&cur.args[1]);
                } else {
                    break;
                }
            }
            let res = match b {
                Some(end) if term_is_quantum(end) || mentions_wire(end, &inner) => {
                    self.expr(end, &inner)
                }
                _ => Err(self.diag(
                    t.span,
                    format!(
                        "the inlined circuit {} must end in a quantum operation or qubit",
                        d.name
                    ),
                )),
            };
            self.depth -= 1;
            res
        }
    }

    fn equal_live(a: &BTreeMap<usize, bool>, b: &BTreeMap<usize, bool>) -> bool {
        a.iter()
            .all(|(k, &v)| b.get(k).copied().unwrap_or(false) == v)
            && b.iter()
                .all(|(k, &v)| a.get(k).copied().unwrap_or(false) == v)
    }

    // --- Circuit helpers ---

    impl Circuit {
        fn measured_wires(&self) -> Vec<usize> {
            self.gates
                .iter()
                .filter(|g| g.name == "measure")
                .map(|g| g.qubits[0])
                .collect()
        }

        fn unmeasured(&self) -> Vec<usize> {
            let m = self.measured_wires();
            (0..self.n).filter(|w| !m.contains(w)).collect()
        }

        fn layers(&self) -> Vec<usize> {
            let mut last: Vec<Option<usize>> = vec![None; self.n];
            let mut bit_at = vec![0usize; self.bits];
            let mut out = Vec::with_capacity(self.gates.len());
            for g in &self.gates {
                let mut l = 0usize;
                for &q in &g.qubits {
                    if let Some(prev) = last[q] {
                        l = l.max(prev + 1);
                    }
                }
                if let Some(cond) = g.cond {
                    l = l.max(bit_at[cond.bit] + 1);
                }
                out.push(l);
                for &q in &g.qubits {
                    last[q] = Some(l);
                }
                if g.name == "measure" {
                    bit_at[g.bit] = l;
                }
            }
            out
        }

        fn expand(&self) -> Circuit {
            let mut out = self.clone();
            out.gates = Vec::with_capacity(self.gates.len());
            for g in &self.gates {
                if g.name != "bell" {
                    out.gates.push(g.clone());
                    continue;
                }
                let (a, b) = (g.qubits[0], g.qubits[1]);
                out.gates.push(Gate {
                    name: "alloc".to_string(),
                    qubits: vec![a],
                    bit: 0,
                    cond: None,
                    span: g.span,
                });
                out.gates.push(Gate {
                    name: "alloc".to_string(),
                    qubits: vec![b],
                    bit: 0,
                    cond: None,
                    span: g.span,
                });
                out.gates.push(Gate {
                    name: "h".to_string(),
                    qubits: vec![a],
                    bit: 0,
                    cond: None,
                    span: g.span,
                });
                out.gates.push(Gate {
                    name: "cnot".to_string(),
                    qubits: vec![a, b],
                    bit: 0,
                    cond: None,
                    span: g.span,
                });
            }
            out
        }

        fn decl_span(&self) -> Span {
            self.src.as_ref().map_or(Span::ZERO, |s| s.decl.span)
        }
    }

    // --- CORE code generation (re-admitted by hi-kernel) ---

    enum StepOp {
        Let {
            name: String,
            mult: Mult,
            ty: Option<Box<Term>>,
            value: Box<Term>,
            result_ty: Option<Box<Term>>,
        },
        MatchBoth {
            a: String,
            b: String,
            both: String,
            value: Box<Term>,
            span: Span,
            result_ty: Option<Box<Term>>,
        },
        Return(Box<Term>),
    }

    impl StepOp {
        fn wrap(self, k: Option<Term>) -> Term {
            match self {
                StepOp::Return(t) => *t,
                StepOp::Let {
                    name,
                    mult,
                    ty,
                    value,
                    result_ty,
                } => {
                    let span = value.span;
                    Term {
                        kind: TermKind::Let,
                        span,
                        ty: result_ty,
                        binds: vec![Binding {
                            name,
                            mult,
                            ty,
                            span,
                            ..Binding::default()
                        }],
                        args: vec![*value, k.unwrap_or_default()],
                        ..Term::default()
                    }
                }
                StepOp::MatchBoth {
                    a,
                    b,
                    both,
                    value,
                    span,
                    result_ty,
                } => {
                    let pat = Pattern {
                        kind: PatternKind::Ctor,
                        name: both.clone(),
                        lit: both,
                        span,
                        args: vec![
                            Pattern {
                                kind: PatternKind::Var,
                                name: a.clone(),
                                lit: a,
                                span,
                                ..Pattern::default()
                            },
                            Pattern {
                                kind: PatternKind::Var,
                                name: b.clone(),
                                lit: b,
                                span,
                                ..Pattern::default()
                            },
                        ],
                        ..Pattern::default()
                    };
                    Term {
                        kind: TermKind::Match,
                        span,
                        ty: result_ty,
                        args: vec![*value],
                        cases: vec![Case {
                            pattern: Some(pat),
                            body: Some(Box::new(k.unwrap_or_default())),
                            span,
                        }],
                        ..Term::default()
                    }
                }
            }
        }
    }

    struct Codegen<'a> {
        c: &'a Circuit,
        s: &'a CircuitSource,
        span: Span,
        wire_var: Vec<String>,
        bit_var: Vec<String>,
        taken: BTreeSet<String>,
        next: usize,
    }

    impl<'a> Codegen<'a> {
        fn fresh(&mut self, base: &str) -> String {
            loop {
                let name = format!("{base}{}", self.next);
                self.next += 1;
                if self.taken.insert(name.clone()) {
                    return name;
                }
            }
        }

        fn var(&self, name: &str, ty: Option<Term>) -> Term {
            Term {
                kind: TermKind::Var,
                name: name.to_string(),
                ty: ty.map(Box::new),
                span: self.span,
                ..Term::default()
            }
        }

        fn let_step(&self, name: String, mult: Mult, ty: Option<Term>, value: Term) -> StepOp {
            StepOp::Let {
                name,
                mult,
                ty: ty.map(Box::new),
                value: Box::new(value),
                result_ty: self.s.result_ty.clone().map(Box::new),
            }
        }

        fn perform(&self, op: &str, ty: Term, span: Span, args: Vec<Term>) -> Term {
            let label = self
                .s
                .labels
                .get(op)
                .cloned()
                .unwrap_or_else(|| format!("Quantum.{op}"));
            Term {
                kind: TermKind::Perform,
                name: label,
                ty: Some(Box::new(ty)),
                span,
                args,
                ..Term::default()
            }
        }

        fn wire_term(&self, w: usize) -> Result<Term, String> {
            if self.wire_var[w].is_empty() {
                return Err(format!(
                    "quantum: {}: wire {w} is used before it exists",
                    self.c.decl
                ));
            }
            Ok(self.var(&self.wire_var[w], Some(self.s.types.qubit.clone())))
        }

        fn both(&self, a: Term, b: Term) -> Term {
            Term {
                kind: TermKind::App,
                ty: Some(Box::new(self.s.types.qubits.clone())),
                span: self.span,
                args: vec![self.var(&self.s.types.both, None), a, b],
                ..Term::default()
            }
        }

        fn bool_lit(&self, b: bool) -> Term {
            Term {
                kind: TermKind::Lit,
                name: "bool".to_string(),
                text: b.to_string(),
                ty: Some(Box::new(self.s.types.boolean.clone())),
                span: self.span,
                ..Term::default()
            }
        }

        fn nat_lit(&self, n: usize, span: Span) -> Term {
            Term {
                kind: TermKind::Lit,
                name: "nat".to_string(),
                text: n.to_string(),
                value: n as u64,
                ty: Some(Box::new(Term {
                    kind: TermKind::Con,
                    name: "Nat".to_string(),
                    span,
                    ..Term::default()
                })),
                span,
                ..Term::default()
            }
        }

        fn split_step(&mut self, qs: &[usize], value: Term, span: Span) -> StepOp {
            let a = self.fresh("_q");
            let b = self.fresh("_q");
            self.wire_var[qs[0]] = a.clone();
            self.wire_var[qs[1]] = b.clone();
            StepOp::MatchBoth {
                a,
                b,
                both: self.s.types.both.clone(),
                value: Box::new(value),
                span,
                result_ty: self.s.result_ty.clone().map(Box::new),
            }
        }

        fn emit_gate(
            &mut self,
            gt: &Gate,
            flip: &BTreeSet<usize>,
            steps: &mut Vec<StepOp>,
        ) -> Result<(), String> {
            let span = if gt.span == Span::ZERO {
                self.span
            } else {
                gt.span
            };
            match gt.name.as_str() {
                "alloc" => {
                    let name = self.fresh("_q");
                    self.wire_var[gt.qubits[0]] = name.clone();
                    let unit = Term {
                        kind: TermKind::Unit,
                        ty: Some(Box::new(Term {
                            kind: TermKind::Con,
                            name: "Unit".to_string(),
                            span,
                            ..Term::default()
                        })),
                        span,
                        ..Term::default()
                    };
                    let val = self.perform("qalloc", self.s.types.qubit.clone(), span, vec![unit]);
                    steps.push(self.let_step(name, Mult::Linear, Some(self.s.types.qubit.clone()), val));
                    return Ok(());
                }
                "measure" => {
                    let q = self.wire_term(gt.qubits[0])?;
                    self.wire_var[gt.qubits[0]].clear();
                    let m = self.perform("mz", self.s.types.boolean.clone(), span, vec![q]);
                    let name = self.fresh("_m");
                    self.bit_var[gt.bit] = name.clone();
                    if !flip.contains(&gt.bit) {
                        steps.push(self.let_step(
                            name,
                            Mult::Unrestricted,
                            Some(self.s.types.boolean.clone()),
                            m,
                        ));
                    } else {
                        let raw = self.fresh("_m");
                        let neg = Term {
                            kind: TermKind::If,
                            ty: Some(Box::new(self.s.types.boolean.clone())),
                            span,
                            args: vec![
                                self.var(&raw, Some(self.s.types.boolean.clone())),
                                self.bool_lit(false),
                                self.bool_lit(true),
                            ],
                            ..Term::default()
                        };
                        steps.push(self.let_step(
                            raw,
                            Mult::Unrestricted,
                            Some(self.s.types.boolean.clone()),
                            m,
                        ));
                        steps.push(self.let_step(
                            name,
                            Mult::Unrestricted,
                            Some(self.s.types.boolean.clone()),
                            neg,
                        ));
                    }
                    return Ok(());
                }
                "bell" => {
                    if let Some(label) = self.s.labels.get("entangle") {
                        let Some(ua) = self.c.units[gt.qubits[0]] else {
                            return Err(format!(
                                "quantum: {}: a Bell pair without units",
                                self.c.decl
                            ));
                        };
                        let Some(ub) = self.c.units[gt.qubits[1]] else {
                            return Err(format!(
                                "quantum: {}: a Bell pair without units",
                                self.c.decl
                            ));
                        };
                        let value = Term {
                            kind: TermKind::Perform,
                            name: label.clone(),
                            ty: Some(Box::new(self.s.types.qubits.clone())),
                            span,
                            args: vec![self.nat_lit(ua, span), self.nat_lit(ub, span)],
                            ..Term::default()
                        };
                        let step = self.split_step(&gt.qubits, value, span);
                        steps.push(step);
                    } else {
                        let empty = BTreeSet::new();
                        for sub in [
                            Gate {
                                name: "alloc".to_string(),
                                qubits: vec![gt.qubits[0]],
                                bit: 0,
                                cond: None,
                                span,
                            },
                            Gate {
                                name: "alloc".to_string(),
                                qubits: vec![gt.qubits[1]],
                                bit: 0,
                                cond: None,
                                span,
                            },
                            Gate {
                                name: "h".to_string(),
                                qubits: vec![gt.qubits[0]],
                                bit: 0,
                                cond: None,
                                span,
                            },
                            Gate {
                                name: "cnot".to_string(),
                                qubits: gt.qubits.clone(),
                                bit: 0,
                                cond: None,
                                span,
                            },
                        ] {
                            self.emit_gate(&sub, &empty, steps)?;
                        }
                    }
                    return Ok(());
                }
                _ => {}
            }
            if !gt.unitary() || gate_arity(&gt.name) != Some(gt.qubits.len()) {
                return Err(format!(
                    "quantum: {}: no operation for {}",
                    self.c.decl, gt.name
                ));
            }
            let mut operands = Vec::with_capacity(gt.qubits.len());
            for &q in &gt.qubits {
                operands.push(self.wire_term(q)?);
            }
            let result_ty = if gt.qubits.len() == 2 {
                self.s.types.qubits.clone()
            } else {
                self.s.types.qubit.clone()
            };
            let mut value = self.perform(&gt.name, result_ty.clone(), span, operands);
            if let Some(cond) = gt.cond {
                let bv = &self.bit_var[cond.bit];
                if bv.is_empty() {
                    return Err(format!(
                        "quantum: {}: gate {} is controlled by bit {} before its measurement",
                        self.c.decl, gt.name, cond.bit
                    ));
                }
                let mut idle = Vec::with_capacity(gt.qubits.len());
                for &q in &gt.qubits {
                    idle.push(self.var(&self.wire_var[q], Some(self.s.types.qubit.clone())));
                }
                let pass = if idle.len() == 2 {
                    self.both(idle[0].clone(), idle[1].clone())
                } else {
                    idle[0].clone()
                };
                let (then_t, else_t) = if cond.value {
                    (value, pass)
                } else {
                    (pass, value)
                };
                value = Term {
                    kind: TermKind::If,
                    ty: Some(Box::new(result_ty)),
                    span,
                    args: vec![
                        self.var(bv, Some(self.s.types.boolean.clone())),
                        then_t,
                        else_t,
                    ],
                    ..Term::default()
                };
            }
            if gt.qubits.len() == 1 {
                let name = self.fresh("_q");
                self.wire_var[gt.qubits[0]] = name.clone();
                steps.push(self.let_step(name, Mult::Linear, Some(self.s.types.qubit.clone()), value));
            } else {
                let step = self.split_step(&gt.qubits, value, span);
                steps.push(step);
            }
            Ok(())
        }

        fn rebind(
            &self,
            st: &QStmt,
            bit_of: Option<&[usize]>,
            steps: &mut Vec<StepOp>,
        ) {
            let map_bit = |b: usize| bit_of.map_or(b, |m| m[b]);
            for (name, v) in &st.free {
                match v.kind {
                    QValKind::Bit => {
                        let val = self.var(
                            &self.bit_var[map_bit(v.bit)],
                            Some(self.s.types.boolean.clone()),
                        );
                        steps.push(self.let_step(
                            name.clone(),
                            Mult::Unrestricted,
                            Some(self.s.types.boolean.clone()),
                            val,
                        ));
                    }
                    QValKind::Wire => {
                        let val = self.var(
                            &self.wire_var[v.wires[0]],
                            Some(self.s.types.qubit.clone()),
                        );
                        steps.push(self.let_step(
                            name.clone(),
                            Mult::Linear,
                            Some(self.s.types.qubit.clone()),
                            val,
                        ));
                    }
                    QValKind::Pair => {
                        let val = self.both(
                            self.var(&self.wire_var[v.wires[0]], Some(self.s.types.qubit.clone())),
                            self.var(&self.wire_var[v.wires[1]], Some(self.s.types.qubit.clone())),
                        );
                        steps.push(self.let_step(
                            name.clone(),
                            Mult::Linear,
                            Some(self.s.types.qubits.clone()),
                            val,
                        ));
                    }
                    _ => {}
                }
            }
        }

        fn result_value(&self, v: QVal, bit_of: Option<&[usize]>) -> Result<Term, String> {
            let map_bit = |b: usize| bit_of.map_or(b, |m| m[b]);
            match v.kind {
                QValKind::Wire => self.wire_term(v.wires[0]),
                QValKind::Pair => {
                    let a = self.wire_term(v.wires[0])?;
                    let b = self.wire_term(v.wires[1])?;
                    Ok(self.both(a, b))
                }
                QValKind::Bit => Ok(self.var(
                    &self.bit_var[map_bit(v.bit)],
                    Some(self.s.types.boolean.clone()),
                )),
                _ => Err(format!(
                    "quantum: {}: the result is not a circuit value",
                    self.c.decl
                )),
            }
        }
    }

    fn circuit_to_decl(
        c: &Circuit,
        bit_of: Option<&[usize]>,
        flip: &BTreeSet<usize>,
    ) -> Result<Decl, String> {
        let Some(s) = c.src.as_ref() else {
            return Err(format!(
                "quantum: {}: the circuit was not extracted from a function",
                c.decl
            ));
        };
        if s.inputs.len() != c.inputs {
            return Err(format!(
                "quantum: {}: the circuit has {} inputs, the function {}",
                c.decl,
                c.inputs,
                s.inputs.len()
            ));
        }
        let mut taken = BTreeSet::new();
        for p in &s.decl.params {
            taken.insert(p.name.clone());
        }
        if let Some(body) = s.decl.body.as_deref() {
            walk_term(body, &mut |t| {
                for b in &t.binds {
                    taken.insert(b.name.clone());
                }
                for cs in &t.cases {
                    if let Some(p) = &cs.pattern {
                        let mut pnames = Vec::new();
                        collect_pat_names(p, &mut pnames);
                        for n in pnames {
                            taken.insert(n);
                        }
                    }
                }
            });
        }
        let mut wire_var = vec![String::new(); c.n];
        for (i, name) in s.inputs.iter().enumerate() {
            wire_var[i] = name.clone();
        }
        let mut g = Codegen {
            c,
            s,
            span: s.decl.span,
            wire_var,
            bit_var: vec![String::new(); c.bits],
            taken,
            next: 0,
        };
        let mut measured = vec![false; c.bits];
        let mut pending: VecDeque<&QStmt> = s.stmts.iter().collect();
        let map_bit = |b: usize| bit_of.map_or(b, |m| m[b]);
        let ready = |st: &QStmt, measured: &[bool]| -> bool {
            st.free
                .values()
                .all(|v| v.kind != QValKind::Bit || measured[map_bit(v.bit)])
        };
        let mut steps = Vec::new();
        let flush = |final_flush: bool,
                     pending: &mut VecDeque<&QStmt>,
                     measured: &[bool],
                     g: &Codegen<'_>,
                     steps: &mut Vec<StepOp>| {
            while let Some(&st) = pending.front() {
                if (st.bind.is_none() && !final_flush) || !ready(st, measured) {
                    break;
                }
                pending.pop_front();
                g.rebind(st, bit_of, steps);
                if let Some(bind) = &st.bind {
                    steps.push(g.let_step(
                        bind.name.clone(),
                        bind.mult,
                        bind.ty.as_deref().cloned(),
                        st.value.clone(),
                    ));
                } else {
                    steps.push(StepOp::Return(Box::new(st.value.clone())));
                }
            }
        };
        flush(false, &mut pending, &measured, &g, &mut steps);
        for gate in &c.gates {
            g.emit_gate(gate, flip, &mut steps)?;
            if gate.name == "measure" {
                measured[gate.bit] = true;
                flush(false, &mut pending, &measured, &g, &mut steps);
            }
        }
        flush(true, &mut pending, &measured, &g, &mut steps);
        if let Some(rq) = s.result_q {
            if !pending.is_empty() {
                return Err(format!(
                    "quantum: {}: classical statements left after the circuit",
                    c.decl
                ));
            }
            let r = g.result_value(rq, bit_of)?;
            steps.push(StepOp::Return(Box::new(r)));
        } else if !pending.is_empty() {
            return Err(format!(
                "quantum: {}: a statement reads a bit the rewritten circuit does not measure",
                c.decl
            ));
        }
        let mut body: Option<Term> = None;
        for step in steps.into_iter().rev() {
            body = Some(step.wrap(body));
        }
        let mut d = s.decl.clone();
        d.body = body.map(Box::new);
        Ok(d)
    }

    // --- State-vector simulator & Choi-matrix channel equivalence ---

    fn apply1(s: &mut [C64], q: usize, a: C64, b: C64, c: C64, d: C64) {
        let bit = 1usize << q;
        for i in 0..s.len() {
            if i & bit != 0 {
                continue;
            }
            let (x, y) = (s[i], s[i | bit]);
            s[i] = a.mul(x).add(b.mul(y));
            s[i | bit] = c.mul(x).add(d.mul(y));
        }
    }

    fn apply_gate_state(s: &mut [C64], g: &Gate) -> Result<(), String> {
        let inv_sqrt2 = C64::new(FRAC_1_SQRT_2, 0.0);
        let t_phase = C64::new(FRAC_PI_4.cos(), FRAC_PI_4.sin());
        let q = &g.qubits;
        match g.name.as_str() {
            "h" => apply1(s, q[0], inv_sqrt2, inv_sqrt2, inv_sqrt2, inv_sqrt2.neg()),
            "x" => apply1(s, q[0], C64::ZERO, C64::ONE, C64::ONE, C64::ZERO),
            "y" => apply1(s, q[0], C64::ZERO, C64::NEG_I, C64::I, C64::ZERO),
            "z" => apply1(s, q[0], C64::ONE, C64::ZERO, C64::ZERO, C64::ONE.neg()),
            "s" => apply1(s, q[0], C64::ONE, C64::ZERO, C64::ZERO, C64::I),
            "sdg" => apply1(s, q[0], C64::ONE, C64::ZERO, C64::ZERO, C64::NEG_I),
            "t" => apply1(s, q[0], C64::ONE, C64::ZERO, C64::ZERO, t_phase),
            "tdg" => apply1(s, q[0], C64::ONE, C64::ZERO, C64::ZERO, t_phase.conj()),
            "cnot" => {
                let (c, t) = (1usize << q[0], 1usize << q[1]);
                for i in 0..s.len() {
                    if i & c != 0 && i & t == 0 {
                        s.swap(i, i | t);
                    }
                }
            }
            "cz" => {
                let (a, b) = (1usize << q[0], 1usize << q[1]);
                for (i, amp) in s.iter_mut().enumerate() {
                    if i & a != 0 && i & b != 0 {
                        *amp = amp.neg();
                    }
                }
            }
            "bell" => {
                apply1(s, q[0], inv_sqrt2, inv_sqrt2, inv_sqrt2, inv_sqrt2.neg());
                let (c, t) = (1usize << q[0], 1usize << q[1]);
                for i in 0..s.len() {
                    if i & c != 0 && i & t == 0 {
                        s.swap(i, i | t);
                    }
                }
            }
            "swap" => {
                let (a, b) = (1usize << q[0], 1usize << q[1]);
                for i in 0..s.len() {
                    if i & a != 0 && i & b == 0 {
                        let j = (i & !a) | b;
                        s.swap(i, j);
                    }
                }
            }
            _ => return Err(format!("quantum: {} is not a unitary gate", g.name)),
        }
        Ok(())
    }

    fn project_state(s: &mut [C64], q: usize, outcome: usize) -> f64 {
        let bit = 1usize << q;
        let mut p = 0.0;
        for (i, amp) in s.iter_mut().enumerate() {
            if ((i & bit) != 0) != (outcome == 1) {
                *amp = C64::ZERO;
            } else {
                p += amp.norm_sq();
            }
        }
        p
    }

    enum EquivError {
        TooLarge,
        Failed(String),
    }

    fn bit_key(bits: &[bool], bit_of: Option<&[usize]>, flip: &BTreeSet<usize>) -> String {
        match bit_of {
            None => bits
                .iter()
                .enumerate()
                .map(|(i, &b)| if b != flip.contains(&i) { '1' } else { '0' })
                .collect(),
            Some(map) => map
                .iter()
                .map(|&j| if bits[j] != flip.contains(&j) { '1' } else { '0' })
                .collect(),
        }
    }

    fn choi_matrices(
        c: &Circuit,
        keep: &[usize],
        bit_of: Option<&[usize]>,
        flip: &BTreeSet<usize>,
    ) -> Result<BTreeMap<String, Vec<C64>>, String> {
        let n = c.n + c.inputs;
        let mut s = vec![C64::ZERO; 1usize << n];
        let amp = C64::new(1.0 / ((1usize << c.inputs) as f64).sqrt(), 0.0);
        for i in 0..(1usize << c.inputs) {
            s[i | (i << c.n)] = amp;
        }
        let mut kept = keep.to_vec();
        for r in 0..c.inputs {
            kept.push(c.n + r);
        }
        let dim = 1usize << kept.len();
        let mut out: BTreeMap<String, Vec<C64>> = BTreeMap::new();

        #[allow(clippy::too_many_arguments)]
        fn run(
            c: &Circuit,
            mut s: Vec<C64>,
            from: usize,
            bits: Vec<bool>,
            kept: &[usize],
            dim: usize,
            bit_of: Option<&[usize]>,
            flip: &BTreeSet<usize>,
            out: &mut BTreeMap<String, Vec<C64>>,
        ) -> Result<(), String> {
            for i in from..c.gates.len() {
                let g = &c.gates[i];
                if let Some(cond) = g.cond
                    && bits[cond.bit] != (cond.value != flip.contains(&cond.bit))
                {
                    continue;
                }
                match g.name.as_str() {
                    "alloc" => continue,
                    "measure" => {
                        for outcome in 0..2 {
                            let mut t = s.clone();
                            if project_state(&mut t, g.qubits[0], outcome) < 1e-14 {
                                continue;
                            }
                            let mut nb = bits.clone();
                            nb[g.bit] = outcome == 1;
                            run(c, t, i + 1, nb, kept, dim, bit_of, flip, out)?;
                        }
                        return Ok(());
                    }
                    _ => apply_gate_state(&mut s, g)?,
                }
            }
            let k = bit_key(&bits, bit_of, flip);
            let rho = out.entry(k).or_insert_with(|| vec![C64::ZERO; dim * dim]);
            let mut vecs: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
            for (idx, &a) in s.iter().enumerate() {
                if a.is_zero() {
                    continue;
                }
                let mut sub = 0usize;
                let mut rest = idx;
                for (j, &q) in kept.iter().enumerate() {
                    if (idx >> q) & 1 == 1 {
                        sub |= 1 << j;
                        rest &= !(1 << q);
                    }
                }
                let v = vecs.entry(rest).or_insert_with(|| vec![C64::ZERO; dim]);
                v[sub] = v[sub].add(a);
            }
            for v in vecs.values() {
                for i in 0..dim {
                    if v[i].is_zero() {
                        continue;
                    }
                    for j in 0..dim {
                        rho[i * dim + j] = rho[i * dim + j].add(v[i].mul(v[j].conj()));
                    }
                }
            }
            Ok(())
        }

        run(c, s, 0, vec![false; c.bits], &kept, dim, bit_of, flip, &mut out)?;
        Ok(out)
    }

    fn equivalent(
        a: &Circuit,
        b: &Circuit,
        bit_of: Option<&[usize]>,
        flip: &BTreeSet<usize>,
    ) -> Result<(), EquivError> {
        if a.inputs != b.inputs {
            return Err(EquivError::Failed(format!(
                "quantum: {}: {} inputs against {}",
                a.decl, a.inputs, b.inputs
            )));
        }
        if a.n.max(b.n) + a.inputs > MAX_VERIFY_QUBITS {
            return Err(EquivError::TooLarge);
        }
        let keep = a.unmeasured();
        let b_meas = b.measured_wires();
        for &w in &keep {
            if w >= b.n || b_meas.contains(&w) {
                return Err(EquivError::Failed(format!(
                    "quantum: {}: the rewritten circuit measures output wire {w}",
                    a.decl
                )));
            }
        }
        let empty = BTreeSet::new();
        let ra = choi_matrices(a, &keep, None, &empty).map_err(EquivError::Failed)?;
        let rb = choi_matrices(b, &keep, bit_of, flip).map_err(EquivError::Failed)?;
        for (k, m) in &ra {
            let zeros;
            let n = match rb.get(k) {
                Some(v) => v,
                None => {
                    zeros = vec![C64::ZERO; m.len()];
                    &zeros
                }
            };
            for (mi, ni) in m.iter().zip(n.iter()) {
                if mi.sub(*ni).abs() > 1e-7 {
                    return Err(EquivError::Failed(format!(
                        "quantum: {}: the rewritten circuit differs on outcome {k}",
                        a.decl
                    )));
                }
            }
        }
        for (k, n) in &rb {
            if ra.contains_key(k) {
                continue;
            }
            if n.iter().any(|x| x.abs() > 1e-7) {
                return Err(EquivError::Failed(format!(
                    "quantum: {}: the rewritten circuit has outcome {k} the original never has",
                    a.decl
                )));
            }
        }
        Ok(())
    }

    fn same_order(a: &Circuit, b: &Circuit) -> Result<(), String> {
        if a.gates.len() != b.gates.len() || a.n != b.n || a.bits != b.bits {
            return Err(format!(
                "quantum: {}: the schedule changes the circuit's size",
                a.decl
            ));
        }
        let per_wire = |c: &Circuit| -> Vec<Vec<String>> {
            let mut out = vec![Vec::new(); c.n + c.bits];
            for g in &c.gates {
                let sig = format!(
                    "{}{:?}{}{}",
                    g.name,
                    g.qubits,
                    g.bit,
                    g.cond.is_some_and(|x| x.value)
                );
                for &q in &g.qubits {
                    out[q].push(sig.clone());
                }
                if g.name == "measure" {
                    out[c.n + g.bit].push(sig.clone());
                }
                if let Some(cond) = g.cond {
                    out[c.n + cond.bit].push(sig);
                }
            }
            out
        };
        let (x, y) = (per_wire(a), per_wire(b));
        for (i, (xi, yi)) in x.iter().zip(&y).enumerate() {
            if xi != yi {
                return Err(format!(
                    "quantum: {}: the schedule reorders operations on wire or bit {i}",
                    a.decl
                ));
            }
        }
        Ok(())
    }

    // --- QEC stabilizer codes, Pauli frame, Magic states, Surface map, Resources ---

    #[derive(Debug, Clone, Copy, Default)]
    struct Pauli {
        x: u64,
        z: u64,
        n: usize,
    }

    impl Pauli {
        fn commutes(self, q: Self) -> bool {
            ((self.x & q.z) ^ (self.z & q.x)).count_ones().is_multiple_of(2)
        }

        fn mul(self, q: Self) -> Self {
            Self {
                x: self.x ^ q.x,
                z: self.z ^ q.z,
                n: self.n,
            }
        }

        fn vector(self) -> u128 {
            (u128::from(self.z) << 64) | u128::from(self.x)
        }
    }

    fn symplectic_rank(ps: &[Pauli]) -> usize {
        let mut rows: Vec<u128> = ps.iter().map(|p| p.vector()).collect();
        let mut r = 0usize;
        for col in 0..128 {
            let bit = 1u128 << col;
            let Some(pivot) = (r..rows.len()).find(|&i| (rows[i] & bit) != 0) else {
                continue;
            };
            rows.swap(r, pivot);
            let prow = rows[r];
            for (i, row) in rows.iter_mut().enumerate() {
                if i != r && (*row & bit) != 0 {
                    *row ^= prow;
                }
            }
            r += 1;
        }
        r
    }

    #[derive(Debug, Clone)]
    struct Code {
        decl: String,
        n: usize,
        stabilizer: Vec<Pauli>,
        logical_x: Vec<Pauli>,
        logical_z: Vec<Pauli>,
        claimed: usize,
        spans: Vec<Span>,
        span: Span,
        dist_span: Span,
    }

    fn list_elems(mut v: &Value) -> Vec<&Value> {
        let mut out = Vec::new();
        while v.kind == ValueKind::Ctor && v.name.ends_with("Cons") && v.fields.len() == 2 {
            out.push(&v.fields[0]);
            v = &v.fields[1];
        }
        out
    }

    fn pauli_of(mut v: &Value) -> Result<Pauli, String> {
        let mut p = Pauli::default();
        loop {
            if v.kind != ValueKind::Ctor {
                return Err(format!("a Pauli string is a constant PauliString, not {}", v.kind));
            }
            let cname = base_name(&v.name);
            if cname == "Done" {
                return Ok(p);
            }
            if p.n == 64 {
                return Err("a Pauli string longer than 64 qubits".to_string());
            }
            let i = p.n;
            match cname {
                "I" => {}
                "X" => p.x |= 1u64 << i,
                "Z" => p.z |= 1u64 << i,
                "Y" => {
                    p.x |= 1u64 << i;
                    p.z |= 1u64 << i;
                }
                _ => return Err(format!("{} is not a Pauli factor", v.name)),
            }
            if v.fields.len() != 1 {
                return Err("malformed Pauli string".to_string());
            }
            p.n += 1;
            v = &v.fields[0];
        }
    }

    fn extract_codes(v: &DomainView) -> Result<Vec<Code>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "QEC" || ev.op != "code" {
                    continue;
                }
                if ev.values.len() != 1 || ev.values[0].kind != ValueKind::Ctor {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ev.span,
                        format!("{}: code takes a constant QCode value", t.decl),
                    ));
                }
                let val = &ev.values[0];
                let mut c = Code {
                    decl: t.decl.clone(),
                    n: 0,
                    stabilizer: Vec::new(),
                    logical_x: Vec::new(),
                    logical_z: Vec::new(),
                    claimed: 0,
                    spans: Vec::new(),
                    span: val.span,
                    dist_span: val.span,
                };
                for (fname, slot) in [("stabilizers", 0usize), ("logicalX", 1), ("logicalZ", 2)] {
                    let list = v.field(val, fname).ok_or_else(|| {
                        diagnostic(
                            DIAG_CODE,
                            val.span,
                            format!("{}: the code has no field {fname}", t.decl),
                        )
                    })?;
                    for e in list_elems(&list) {
                        let p = pauli_of(e).map_err(|msg| {
                            diagnostic(DIAG_CODE, e.span, format!("{}: {msg}", t.decl))
                        })?;
                        if c.n != 0 && p.n != c.n {
                            return Err(diagnostic(
                                DIAG_CODE,
                                e.span,
                                format!(
                                    "{}: a Pauli string of length {} in a code on {} qubits",
                                    t.decl, p.n, c.n
                                ),
                            ));
                        }
                        c.n = p.n;
                        match slot {
                            0 => c.stabilizer.push(p),
                            1 => c.logical_x.push(p),
                            _ => c.logical_z.push(p),
                        }
                        c.spans.push(e.span);
                    }
                }
                let d = v.field(val, "distance").ok_or_else(|| {
                    diagnostic(
                        DIAG_CODE,
                        val.span,
                        format!("{}: the code's distance is not a constant", t.decl),
                    )
                })?;
                if !matches!(d.kind, ValueKind::Nat | ValueKind::Int) || d.int < 0 {
                    return Err(diagnostic(
                        DIAG_CODE,
                        val.span,
                        format!("{}: the code's distance is not a constant", t.decl),
                    ));
                }
                c.claimed = d.int as usize;
                c.dist_span = d.span;
                if c.stabilizer.is_empty() {
                    return Err(diagnostic(
                        DIAG_CODE,
                        val.span,
                        format!("{}: a code without stabilizer generators", t.decl),
                    ));
                }
                out.push(c);
            }
        }
        Ok(out)
    }

    impl Code {
        fn k(&self) -> usize {
            self.n.saturating_sub(symplectic_rank(&self.stabilizer))
        }

        fn diag(&self, i: usize, msg: impl Into<String>) -> CoreDiagnostic {
            let span = self.spans.get(i).copied().unwrap_or(self.span);
            diagnostic(DIAG_CODE, span, format!("{}: {}", self.decl, msg.into()))
        }

        fn typecheck(&self) -> Result<(), CoreDiagnostic> {
            for i in 0..self.stabilizer.len() {
                let a = self.stabilizer[i];
                for j in (i + 1)..self.stabilizer.len() {
                    if !a.commutes(self.stabilizer[j]) {
                        return Err(self.diag(
                            j,
                            format!("stabilizer generators {i} and {j} anticommute"),
                        ));
                    }
                }
                if symplectic_rank(&self.stabilizer[..=i]) != i + 1 {
                    return Err(self.diag(
                        i,
                        format!("stabilizer generator {i} depends on the earlier ones"),
                    ));
                }
            }
            let k = self.k();
            if self.logical_x.len() != self.logical_z.len() || self.logical_x.len() > k {
                return Err(diagnostic(
                    DIAG_CODE,
                    self.span,
                    format!(
                        "{}: {} logical X and {} logical Z for k = {k}",
                        self.decl,
                        self.logical_x.len(),
                        self.logical_z.len()
                    ),
                ));
            }
            for (i, &l) in self
                .logical_x
                .iter()
                .chain(&self.logical_z)
                .enumerate()
            {
                for &s in &self.stabilizer {
                    if !l.commutes(s) {
                        return Err(self.diag(
                            self.stabilizer.len() + i,
                            "a logical operator anticommutes with the stabilizer",
                        ));
                    }
                }
            }
            for (i, &x) in self.logical_x.iter().enumerate() {
                for (j, &z) in self.logical_z.iter().enumerate() {
                    if x.commutes(z) == (i == j) {
                        return Err(self.diag(
                            self.stabilizer.len() + self.logical_x.len() + j,
                            format!("logical X{i} and Z{j} have the wrong commutation"),
                        ));
                    }
                }
            }
            Ok(())
        }

        fn commutes_with_all(&self, p: Pauli) -> bool {
            self.stabilizer.iter().all(|&s| p.commutes(s))
        }

        fn distance(&self) -> Result<usize, String> {
            if self.n > 20 {
                return Err(format!(
                    "quantum: {}: exhaustive distance proof limited to 20 qubits",
                    self.decl
                ));
            }
            let base = symplectic_rank(&self.stabilizer);
            for w in 1..=self.n {
                let mut found = false;
                let mut idx = vec![0usize; w];
                fn rec(
                    code: &Code,
                    base: usize,
                    start: usize,
                    depth: usize,
                    idx: &mut [usize],
                    found: &mut bool,
                ) {
                    if *found {
                        return;
                    }
                    let w = idx.len();
                    if depth == w {
                        let total = 3usize.pow(w as u32);
                        for mut c in 0..total {
                            let mut p = Pauli {
                                x: 0,
                                z: 0,
                                n: code.n,
                            };
                            for &q in idx.iter() {
                                match c % 3 {
                                    0 => p.x |= 1u64 << q,
                                    1 => p.z |= 1u64 << q,
                                    _ => {
                                        p.x |= 1u64 << q;
                                        p.z |= 1u64 << q;
                                    }
                                }
                                c /= 3;
                            }
                            if !code.commutes_with_all(p) {
                                continue;
                            }
                            let mut extended = code.stabilizer.clone();
                            extended.push(p);
                            if symplectic_rank(&extended) > base {
                                *found = true;
                                return;
                            }
                        }
                        return;
                    }
                    for i in start..=(code.n - (w - depth)) {
                        idx[depth] = i;
                        rec(code, base, i + 1, depth + 1, idx, found);
                        if *found {
                            return;
                        }
                    }
                }
                rec(self, base, 0, 0, &mut idx, &mut found);
                if found {
                    return Ok(w);
                }
            }
            Err(format!("quantum: {}: no logical operator (k = 0)", self.decl))
        }

        fn syndrome(&self, e: Pauli) -> u64 {
            let mut s = 0u64;
            for (i, &g) in self.stabilizer.iter().enumerate() {
                if !e.commutes(g) {
                    s |= 1u64 << i;
                }
            }
            s
        }

        fn syndrome_circuit(&self, g: usize) -> Vec<Gate> {
            let anc = self.n;
            let s = self.stabilizer[g];
            let mk = |name: &str, qs: Vec<usize>| Gate {
                name: name.to_string(),
                qubits: qs,
                bit: 0,
                cond: None,
                span: Span::ZERO,
            };
            let mut gates = vec![mk("h", vec![anc])];
            for q in 0..self.n {
                let x = (s.x >> q) & 1 == 1;
                let z = (s.z >> q) & 1 == 1;
                match (x, z) {
                    (true, true) => {
                        gates.push(mk("sdg", vec![q]));
                        gates.push(mk("cnot", vec![anc, q]));
                        gates.push(mk("s", vec![q]));
                    }
                    (true, false) => gates.push(mk("cnot", vec![anc, q])),
                    (false, true) => gates.push(mk("cz", vec![anc, q])),
                    (false, false) => {}
                }
            }
            gates.push(mk("h", vec![anc]));
            gates.push(Gate {
                name: "measure".to_string(),
                qubits: vec![anc],
                bit: g,
                cond: None,
                span: Span::ZERO,
            });
            gates
        }

        fn measured_bit(&self, g: usize, e: Pauli) -> Result<bool, String> {
            let gates = self.syndrome_circuit(g);
            let mut obs = PauliN {
                x: 0,
                z: 1u64 << self.n,
            };
            for gate in gates[..gates.len() - 1].iter().rev() {
                obs.conjugate(gate)?;
            }
            let anc = 1u64 << self.n;
            if obs.x & anc != 0 {
                return Err(format!(
                    "quantum: {}: extraction circuit {g} is not deterministic",
                    self.decl
                ));
            }
            let data = Pauli {
                x: obs.x & !anc,
                z: obs.z & !anc,
                n: self.n,
            };
            if data.x != self.stabilizer[g].x || data.z != self.stabilizer[g].z {
                return Err(format!(
                    "quantum: {}: extraction circuit {g} measures the wrong operator",
                    self.decl
                ));
            }
            Ok(!data.commutes(e))
        }

        fn verify_syndrome_extraction(&self, distance: usize) -> Result<(), String> {
            if self.n + 1 > 64 {
                return Err(format!(
                    "quantum: {}: tableau limited to 63 data qubits",
                    self.decl
                ));
            }
            let mut errs = Vec::with_capacity(3 * self.n);
            for q in 0..self.n {
                errs.push(Pauli {
                    x: 1u64 << q,
                    z: 0,
                    n: self.n,
                });
                errs.push(Pauli {
                    x: 0,
                    z: 1u64 << q,
                    n: self.n,
                });
                errs.push(Pauli {
                    x: 1u64 << q,
                    z: 1u64 << q,
                    n: self.n,
                });
            }
            for &e in &errs {
                let want = self.syndrome(e);
                for g in 0..self.stabilizer.len() {
                    let got = self.measured_bit(g, e)?;
                    if got != (((want >> g) & 1) == 1) {
                        return Err(format!(
                            "quantum: {}: extraction circuit {g} misreads an error",
                            self.decl
                        ));
                    }
                }
            }
            if distance >= 3 {
                let base_rank = symplectic_rank(&self.stabilizer);
                let mut seen: BTreeMap<u64, Pauli> = BTreeMap::new();
                for &e in &errs {
                    let s = self.syndrome(e);
                    if let Some(&prev) = seen.get(&s) {
                        let diff = prev.mul(e);
                        let mut extended = self.stabilizer.clone();
                        extended.push(diff);
                        if symplectic_rank(&extended) != base_rank {
                            return Err(format!(
                                "quantum: {}: two inequivalent single-qubit errors share a syndrome",
                                self.decl
                            ));
                        }
                    }
                    seen.insert(s, e);
                }
            }
            Ok(())
        }
    }

    #[derive(Debug, Clone, Copy, Default)]
    struct PauliN {
        x: u64,
        z: u64,
    }

    impl PauliN {
        fn conjugate(&mut self, g: &Gate) -> Result<(), String> {
            let bit = |v: u64, i: usize| (v >> i) & 1;
            let q = &g.qubits;
            match g.name.as_str() {
                "h" => {
                    let (xb, zb) = (bit(self.x, q[0]), bit(self.z, q[0]));
                    self.x = (self.x & !(1u64 << q[0])) | (zb << q[0]);
                    self.z = (self.z & !(1u64 << q[0])) | (xb << q[0]);
                }
                "s" | "sdg" => {
                    self.z ^= bit(self.x, q[0]) << q[0];
                }
                "x" | "y" | "z" | "measure" | "alloc" => {}
                "cnot" => {
                    let (c, t) = (q[0], q[1]);
                    self.x ^= bit(self.x, c) << t;
                    self.z ^= bit(self.z, t) << c;
                }
                "cz" => {
                    let (a, b) = (q[0], q[1]);
                    self.z ^= (bit(self.x, a) << b) | (bit(self.x, b) << a);
                }
                "swap" => {
                    let (a, b) = (q[0], q[1]);
                    for v in [&mut self.x, &mut self.z] {
                        let (ba, bb) = (bit(*v, a), bit(*v, b));
                        *v = (*v & !((1u64 << a) | (1u64 << b))) | (ba << b) | (bb << a);
                    }
                }
                _ => return Err(format!("quantum: {} is not a Clifford gate", g.name)),
            }
            Ok(())
        }
    }

    // --- Pauli-frame lowering & gate-local matrix certificate ---

    fn pauli_frame(c: &Circuit) -> Result<(Circuit, BTreeSet<usize>), String> {
        if c.n > 64 {
            return Err(format!(
                "quantum: {}: Pauli frame limited to 64 qubits",
                c.decl
            ));
        }
        let mut frame = PauliN::default();
        let mut out = c.clone();
        out.gates.clear();
        let mut flip = BTreeSet::new();
        let apply = |q: usize, span: Span, frame: &mut PauliN, gates: &mut Vec<Gate>| {
            if (frame.z >> q) & 1 == 1 {
                gates.push(Gate {
                    name: "z".to_string(),
                    qubits: vec![q],
                    bit: 0,
                    cond: None,
                    span,
                });
            }
            if (frame.x >> q) & 1 == 1 {
                gates.push(Gate {
                    name: "x".to_string(),
                    qubits: vec![q],
                    bit: 0,
                    cond: None,
                    span,
                });
            }
            frame.x &= !(1u64 << q);
            frame.z &= !(1u64 << q);
        };
        for g in &c.gates {
            if g.cond.is_some() {
                for &q in &g.qubits {
                    apply(q, g.span, &mut frame, &mut out.gates);
                }
                out.gates.push(g.clone());
                continue;
            }
            match g.name.as_str() {
                "x" => {
                    frame.x ^= 1u64 << g.qubits[0];
                    continue;
                }
                "z" => {
                    frame.z ^= 1u64 << g.qubits[0];
                    continue;
                }
                "y" => {
                    frame.x ^= 1u64 << g.qubits[0];
                    frame.z ^= 1u64 << g.qubits[0];
                    continue;
                }
                "alloc" | "bell" => {}
                "measure" => {
                    let q = g.qubits[0];
                    if (frame.x >> q) & 1 == 1 {
                        flip.insert(g.bit);
                    }
                    frame.x &= !(1u64 << q);
                    frame.z &= !(1u64 << q);
                }
                "t" | "tdg" => {
                    let q = g.qubits[0];
                    if (frame.x >> q) & 1 == 1 {
                        let corr = if g.name == "tdg" { "s" } else { "sdg" };
                        out.gates.push(g.clone());
                        out.gates.push(Gate {
                            name: corr.to_string(),
                            qubits: vec![q],
                            bit: 0,
                            cond: None,
                            span: g.span,
                        });
                        continue;
                    }
                }
                _ => frame.conjugate(g)?,
            }
            out.gates.push(g.clone());
        }
        let measured = c.measured_wires();
        let dspan = c.decl_span();
        for q in 0..c.n {
            if !measured.contains(&q) {
                apply(q, dspan, &mut frame, &mut out.gates);
            }
        }
        Ok((out, flip))
    }

    type Mat = Vec<Vec<C64>>;

    fn gate_matrix(name: &str) -> Option<Mat> {
        let r = C64::new(FRAC_1_SQRT_2, 0.0);
        let w = C64::new(FRAC_PI_4.cos(), FRAC_PI_4.sin());
        let o = C64::ZERO;
        let i1 = C64::ONE;
        Some(match name {
            "h" => vec![vec![r, r], vec![r, r.neg()]],
            "s" => vec![vec![i1, o], vec![o, C64::I]],
            "sdg" => vec![vec![i1, o], vec![o, C64::NEG_I]],
            "t" => vec![vec![i1, o], vec![o, w]],
            "tdg" => vec![vec![i1, o], vec![o, w.conj()]],
            "cnot" => vec![
                vec![i1, o, o, o],
                vec![o, i1, o, o],
                vec![o, o, o, i1],
                vec![o, o, i1, o],
            ],
            "cz" => vec![
                vec![i1, o, o, o],
                vec![o, i1, o, o],
                vec![o, o, i1, o],
                vec![o, o, o, i1.neg()],
            ],
            "swap" => vec![
                vec![i1, o, o, o],
                vec![o, o, i1, o],
                vec![o, i1, o, o],
                vec![o, o, o, i1],
            ],
            _ => return None,
        })
    }

    fn pauli1(x: u64, z: u64) -> Mat {
        let mut m = if z == 1 {
            vec![
                vec![C64::ONE, C64::ZERO],
                vec![C64::ZERO, C64::ONE.neg()],
            ]
        } else {
            vec![vec![C64::ONE, C64::ZERO], vec![C64::ZERO, C64::ONE]]
        };
        if x == 1 {
            m = mat_mul(
                &vec![vec![C64::ZERO, C64::ONE], vec![C64::ONE, C64::ZERO]],
                &m,
            );
        }
        m
    }

    fn kron(a: &Mat, b: &Mat) -> Mat {
        let (n, m) = (a.len(), b.len());
        let mut out = vec![vec![C64::ZERO; n * m]; n * m];
        for i in 0..n {
            for j in 0..n {
                for k in 0..m {
                    for l in 0..m {
                        out[i * m + k][j * m + l] = a[i][j].mul(b[k][l]);
                    }
                }
            }
        }
        out
    }

    fn mat_mul(a: &Mat, b: &Mat) -> Mat {
        let n = a.len();
        let mut out = vec![vec![C64::ZERO; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut sum = C64::ZERO;
                for k in 0..n {
                    sum = sum.add(a[i][k].mul(b[k][j]));
                }
                out[i][j] = sum;
            }
        }
        out
    }

    fn mat_dagger(a: &Mat) -> Mat {
        let n = a.len();
        let mut out = vec![vec![C64::ZERO; n]; n];
        for i in 0..n {
            for j in 0..n {
                out[i][j] = a[j][i].conj();
            }
        }
        out
    }

    fn same_phase(a: &Mat, b: &Mat) -> bool {
        let mut c = C64::ZERO;
        for (ra, rb) in a.iter().zip(b) {
            for (&va, &vb) in ra.iter().zip(rb) {
                if vb.abs() > 1e-9 {
                    c = va.div(vb);
                }
            }
        }
        if (c.abs() - 1.0).abs() > 1e-9 {
            return false;
        }
        for (ra, rb) in a.iter().zip(b) {
            for (&va, &vb) in ra.iter().zip(rb) {
                if va.sub(c.mul(vb)).abs() > 1e-9 {
                    return false;
                }
            }
        }
        true
    }

    fn conjugate_by_matrix(g: &Gate, mut fx: u64, mut fz: u64) -> Result<(u64, u64), String> {
        let Some(u) = gate_matrix(&g.name) else {
            return Err(format!(
                "{} on {} qubits has no unitary the frame can pass",
                g.name,
                g.qubits.len()
            ));
        };
        if u.len() != (1usize << g.qubits.len()) {
            return Err(format!(
                "{} on {} qubits has no unitary the frame can pass",
                g.name,
                g.qubits.len()
            ));
        }
        let mut p = vec![vec![C64::ONE]];
        for &q in &g.qubits {
            p = kron(&p, &pauli1((fx >> q) & 1, (fz >> q) & 1));
        }
        let image = mat_mul(&mat_mul(&u, &p), &mat_dagger(&u));
        let k = g.qubits.len();
        for code in 0u64..(1u64 << (2 * k)) {
            let mut cand = vec![vec![C64::ONE]];
            for i in 0..k {
                cand = kron(&cand, &pauli1((code >> (2 * i)) & 1, (code >> (2 * i + 1)) & 1));
            }
            if !same_phase(&image, &cand) {
                continue;
            }
            for (i, &q) in g.qubits.iter().enumerate() {
                fx = (fx & !(1u64 << q)) | (((code >> (2 * i)) & 1) << q);
                fz = (fz & !(1u64 << q)) | (((code >> (2 * i + 1)) & 1) << q);
            }
            return Ok((fx, fz));
        }
        Err(format!(
            "{} does not carry the frame to a Pauli: it is not a Clifford gate",
            g.name
        ))
    }

    fn verify_pauli_frame(
        c: &Circuit,
        out: &Circuit,
        flip: &BTreeSet<usize>,
    ) -> Result<(), String> {
        if c.n > 64 {
            return Err(format!(
                "quantum: {}: the frame certificate covers at most 64 qubits",
                c.decl
            ));
        }
        let mut fx = 0u64;
        let mut fz = 0u64;
        let mut want = Vec::new();
        let mut want_flip = BTreeSet::new();
        let emit = |q: usize, span: Span, fx: &mut u64, fz: &mut u64, want: &mut Vec<Gate>| {
            if (*fz >> q) & 1 == 1 {
                want.push(Gate {
                    name: "z".to_string(),
                    qubits: vec![q],
                    bit: 0,
                    cond: None,
                    span,
                });
            }
            if (*fx >> q) & 1 == 1 {
                want.push(Gate {
                    name: "x".to_string(),
                    qubits: vec![q],
                    bit: 0,
                    cond: None,
                    span,
                });
            }
            *fx &= !(1u64 << q);
            *fz &= !(1u64 << q);
        };
        for g in &c.gates {
            if g.cond.is_some() {
                for &q in &g.qubits {
                    emit(q, g.span, &mut fx, &mut fz, &mut want);
                }
                want.push(g.clone());
                continue;
            }
            match g.name.as_str() {
                "x" | "y" | "z" => {
                    let q = g.qubits[0];
                    if g.name != "z" {
                        fx ^= 1u64 << q;
                    }
                    if g.name != "x" {
                        fz ^= 1u64 << q;
                    }
                    continue;
                }
                "alloc" | "bell" => {
                    for &q in &g.qubits {
                        if ((fx >> q) & 1 == 1) || ((fz >> q) & 1 == 1) {
                            return Err(format!(
                                "quantum: {}: a frame on qubit {q} reaches its preparation",
                                c.decl
                            ));
                        }
                    }
                }
                "measure" => {
                    let q = g.qubits[0];
                    if (fx >> q) & 1 == 1 {
                        want_flip.insert(g.bit);
                    }
                    fx &= !(1u64 << q);
                    fz &= !(1u64 << q);
                }
                "t" | "tdg" => {
                    let q = g.qubits[0];
                    if (fx >> q) & 1 == 1 {
                        let corr = if g.name == "tdg" { "s" } else { "sdg" };
                        let gm = gate_matrix(&g.name).unwrap();
                        let cm = gate_matrix(corr).unwrap();
                        let lhs = mat_mul(&gm, &pauli1(1, 0));
                        let rhs = mat_mul(&pauli1(1, 0), &mat_mul(&cm, &gm));
                        if !same_phase(&lhs, &rhs) {
                            return Err(format!(
                                "quantum: {}: {} with a frame X is not X·{corr}·{}",
                                c.decl, g.name, g.name
                            ));
                        }
                        want.push(g.clone());
                        want.push(Gate {
                            name: corr.to_string(),
                            qubits: vec![q],
                            bit: 0,
                            cond: None,
                            span: g.span,
                        });
                        continue;
                    }
                }
                _ => {
                    let (nx, nz) = conjugate_by_matrix(g, fx, fz)
                        .map_err(|e| format!("quantum: {}: {e}", c.decl))?;
                    fx = nx;
                    fz = nz;
                }
            }
            want.push(g.clone());
        }
        let measured = c.measured_wires();
        let dspan = c.decl_span();
        for q in 0..c.n {
            if !measured.contains(&q) {
                emit(q, dspan, &mut fx, &mut fz, &mut want);
            }
        }
        if want.len() != out.gates.len() {
            return Err(format!(
                "quantum: {}: the frame rewrite has {} gates, the certificate {}",
                c.decl,
                out.gates.len(),
                want.len()
            ));
        }
        for (i, (g, h)) in want.iter().zip(&out.gates).enumerate() {
            if g.name != h.name
                || g.qubits != h.qubits
                || (g.name == "measure" && g.bit != h.bit)
                || g.cond != h.cond
            {
                return Err(format!(
                    "quantum: {}: gate {i} of the frame rewrite is {} {:?}, the certificate's {} {:?}",
                    c.decl, h.name, h.qubits, g.name, g.qubits
                ));
            }
        }
        for b in 0..c.bits {
            if flip.contains(&b) != want_flip.contains(&b) {
                return Err(format!(
                    "quantum: {}: bit {b} is recorded negated {}, the frame says {}",
                    c.decl,
                    flip.contains(&b),
                    want_flip.contains(&b)
                ));
            }
        }
        Ok(())
    }

    // --- Qubit lifetime MILP (minimum-cost flow dual via Bellman-Ford SSP) ---

    fn minimize_lifetimes(c: &Circuit) -> Result<(Vec<i64>, i64), String> {
        let n = c.gates.len();
        if n == 0 {
            return Ok((Vec::new(), 0));
        }
        let layers = c.layers();
        let depth = layers.iter().copied().map(|l| l + 1).max().unwrap_or(0) as i64;
        let src = n;
        let sink = n + 1;
        let nodes = n + 2;

        #[derive(Clone)]
        struct Arc {
            to: usize,
            rev: usize,
            cost: i64,
            cap: i64,
        }
        const CAP_INF: i64 = 1 << 30;
        let mut adj: Vec<Vec<Arc>> = vec![Vec::new(); nodes];
        let mut add_arc = |u: usize, v: usize, cost: i64| {
            let rev_u = adj[v].len();
            let rev_v = adj[u].len();
            adj[u].push(Arc {
                to: v,
                rev: rev_u,
                cost,
                cap: CAP_INF,
            });
            adj[v].push(Arc {
                to: u,
                rev: rev_v,
                cost: -cost,
                cap: 0,
            });
        };

        let mut last: Vec<Option<usize>> = vec![None; c.n];
        let mut first: Vec<Option<usize>> = vec![None; c.n];
        let mut measured_at = vec![0usize; c.bits];
        for (g, gate) in c.gates.iter().enumerate() {
            if let Some(cond) = gate.cond {
                add_arc(measured_at[cond.bit], g, -1);
            }
            if gate.name == "measure" {
                measured_at[gate.bit] = g;
            }
            for &q in &gate.qubits {
                if let Some(prev) = last[q] {
                    add_arc(prev, g, -1);
                }
                if first[q].is_none() {
                    first[q] = Some(g);
                }
                last[q] = Some(g);
            }
            add_arc(src, g, 0);
            add_arc(g, sink, -1);
        }
        add_arc(sink, src, depth);

        let mut demand = vec![0i64; nodes];
        for q in 0..c.n {
            if let (Some(f), Some(l)) = (first[q], last[q]) {
                demand[l] += 1;
                demand[f] -= 1;
            }
        }

        const INF: i64 = 1 << 40;
        loop {
            let s = (0..nodes).find(|&v| demand[v] < 0);
            let t = (0..nodes).find(|&v| demand[v] > 0);
            let (Some(s), Some(t)) = (s, t) else {
                break;
            };
            let mut dist = vec![INF; nodes];
            let mut prev_node = vec![usize::MAX; nodes];
            let mut prev_arc = vec![0usize; nodes];
            dist[s] = 0;
            for _ in 0..nodes {
                let mut changed = false;
                for u in 0..nodes {
                    if dist[u] == INF {
                        continue;
                    }
                    for (k, a) in adj[u].iter().enumerate() {
                        if a.cap > 0 && dist[u] + a.cost < dist[a.to] {
                            dist[a.to] = dist[u] + a.cost;
                            prev_node[a.to] = u;
                            prev_arc[a.to] = k;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            if dist[t] == INF {
                return Err("quantum: lifetime program is infeasible".to_string());
            }
            let mut amount = (-demand[s]).min(demand[t]);
            let mut v = t;
            while v != s {
                let u = prev_node[v];
                amount = amount.min(adj[u][prev_arc[v]].cap);
                v = u;
            }
            let mut v = t;
            while v != s {
                let u = prev_node[v];
                let k = prev_arc[v];
                let rev = adj[u][k].rev;
                adj[u][k].cap -= amount;
                adj[v][rev].cap += amount;
                v = u;
            }
            demand[s] += amount;
            demand[t] -= amount;
        }

        // Shortest-path potentials from src.
        let mut d = vec![INF; nodes];
        d[src] = 0;
        let mut converged = false;
        for _ in 0..nodes {
            let mut changed = false;
            for u in 0..nodes {
                if d[u] == INF {
                    continue;
                }
                for a in &adj[u] {
                    if a.cap > 0 && d[u] + a.cost < d[a.to] {
                        d[a.to] = d[u] + a.cost;
                        changed = true;
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("quantum: lifetime program has a negative cycle".to_string());
        }
        let times: Vec<i64> = (0..n).map(|g| -d[g]).collect();
        let mut total = 0i64;
        for q in 0..c.n {
            if let (Some(f), Some(l)) = (first[q], last[q]) {
                total += times[l] - times[f] + 1;
            }
        }
        Ok((times, total))
    }

    fn reschedule(c: &Circuit) -> Result<(Circuit, Vec<i64>, i64), String> {
        let (times, total) = minimize_lifetimes(c)?;
        let mut order: Vec<usize> = (0..c.gates.len()).collect();
        order.sort_by_key(|&g| times[g]);
        let mut out = c.clone();
        out.gates = order.into_iter().map(|g| c.gates[g].clone()).collect();
        same_order(c, &out)?;
        Ok((out, times, total))
    }

    // --- DQC: Network, Partition, EPR schedule, Topology, TeleGate, Verify ---

    #[derive(Debug, Clone)]
    struct Network {
        units: usize,
        links: BTreeSet<[usize; 2]>,
    }

    fn norm_link(a: usize, b: usize) -> [usize; 2] {
        if a <= b { [a, b] } else { [b, a] }
    }

    fn extract_network(v: &DomainView) -> Result<Network, CoreDiagnostic> {
        let mut net = Network {
            units: 0,
            links: BTreeSet::new(),
        };
        let mut networked = false;
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "Net" {
                    continue;
                }
                networked = true;
                if ev.op != "link" {
                    continue;
                }
                if ev.values.len() != 2 {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ev.span,
                        format!("{}: link takes two units", t.decl),
                    ));
                }
                let mut u = [0usize; 2];
                for (i, a) in ev.values.iter().enumerate() {
                    if !matches!(a.kind, ValueKind::Nat | ValueKind::Int)
                        || a.int < 0
                        || a.int > (1 << 10)
                    {
                        return Err(diagnostic(
                            DIAG_CODE,
                            a.span,
                            format!(
                                "{}: a unit is a constant number below 1024, not {}",
                                t.decl, a.kind
                            ),
                        ));
                    }
                    u[i] = a.int as usize;
                }
                if u[0] == u[1] {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ev.span,
                        format!("{}: a link joins two different units", t.decl),
                    ));
                }
                net.links.insert(norm_link(u[0], u[1]));
                net.units = net.units.max(u[0] + 1).max(u[1] + 1);
            }
        }
        if !networked {
            net.units = 1;
        } else if net.links.is_empty() {
            net.units = 2;
            net.links.insert(norm_link(0, 1));
        }
        Ok(net)
    }

    impl Network {
        fn distances(&self) -> Vec<Vec<usize>> {
            let mut d = vec![vec![self.units; self.units]; self.units];
            for (i, row) in d.iter_mut().enumerate().take(self.units) {
                row[i] = 0;
                for (j, cell) in row.iter_mut().enumerate().take(self.units) {
                    if i != j && self.links.contains(&norm_link(i, j)) {
                        *cell = 1;
                    }
                }
            }
            for k in 0..self.units {
                for i in 0..self.units {
                    for j in 0..self.units {
                        d[i][j] = d[i][j].min(d[i][k] + d[k][j]);
                    }
                }
            }
            d
        }

        fn path(&self, a: usize, b: usize) -> Option<Vec<[usize; 2]>> {
            if a >= self.units || b >= self.units {
                return None;
            }
            let mut prev = vec![None; self.units];
            prev[a] = Some(a);
            let mut queue = VecDeque::new();
            queue.push_back(a);
            while let Some(u) = queue.pop_front() {
                if u == b {
                    break;
                }
                for (v, slot) in prev.iter_mut().enumerate().take(self.units) {
                    if slot.is_none() && self.links.contains(&norm_link(u, v)) {
                        *slot = Some(u);
                        queue.push_back(v);
                    }
                }
            }
            prev[b]?;
            let mut out = Vec::new();
            let mut v = b;
            while v != a {
                let p = prev[v].unwrap();
                out.push(norm_link(p, v));
                v = p;
            }
            out.reverse();
            Some(out)
        }
    }

    struct Distribution {
        net: Network,
        part: Vec<usize>,
        cut: usize,
    }

    fn partition(c: &Circuit, units: usize) -> (Vec<usize>, usize) {
        let mut weight = vec![vec![0usize; c.n]; c.n];
        for g in &c.gates {
            if g.is_two_qubit() {
                let (a, b) = (g.qubits[0], g.qubits[1]);
                weight[a][b] += 1;
                weight[b][a] += 1;
            }
        }
        let pinned = |q: usize| c.units.get(q).copied().flatten();
        let free = (0..c.n).filter(|&q| pinned(q).is_none()).count();
        let capacity = free.div_ceil(units.max(1)).max(1);
        let mut part: Vec<Option<usize>> = (0..c.n).map(pinned).collect();
        let mut load = vec![0usize; units.max(1)];
        let mut order: Vec<usize> = (0..c.n).filter(|&q| pinned(q).is_none()).collect();
        order.sort_by(|&a, &b| {
            let da: usize = weight[a].iter().sum();
            let db: usize = weight[b].iter().sum();
            db.cmp(&da)
        });
        for &q in &order {
            let mut best = 0usize;
            let mut best_gain: Option<usize> = None;
            for u in 0..units {
                if load[u] >= capacity {
                    continue;
                }
                let gain: usize = (0..c.n)
                    .filter(|&r| part[r] == Some(u))
                    .map(|r| weight[q][r])
                    .sum();
                if best_gain.is_none_or(|bg| gain > bg || (gain == bg && load[u] < load[best])) {
                    best = u;
                    best_gain = Some(gain);
                }
            }
            part[q] = Some(best);
            load[best] += 1;
        }
        let mut part: Vec<usize> = part.into_iter().map(|u| u.unwrap_or(0)).collect();
        let cut_of = |p: &[usize]| -> usize {
            c.gates
                .iter()
                .filter(|g| g.is_two_qubit() && p[g.qubits[0]] != p[g.qubits[1]])
                .count()
        };
        let mut current = cut_of(&part);
        loop {
            let mut improved = false;
            for &a in &order {
                for &b in &order {
                    if b <= a || part[a] == part[b] {
                        continue;
                    }
                    part.swap(a, b);
                    let n = cut_of(&part);
                    if n < current {
                        current = n;
                        improved = true;
                    } else {
                        part.swap(a, b);
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (part, current)
    }

    fn distribute(v: &DomainView, c: &Circuit) -> Result<Distribution, CoreDiagnostic> {
        let net = extract_network(v)?;
        let mut units = net.units;
        for u in c.units.iter().flatten() {
            units = units.max(*u + 1);
        }
        let (part, cut) = partition(c, units);
        Ok(Distribution { net, part, cut })
    }

    struct RemoteGate {
        index: usize,
        from: usize,
        to: usize,
        layer: usize,
    }

    fn remote_gates(c: &Circuit, part: &[usize]) -> Vec<RemoteGate> {
        let layers = c.layers();
        c.gates
            .iter()
            .enumerate()
            .filter(|(_, g)| g.is_two_qubit() && part[g.qubits[0]] != part[g.qubits[1]])
            .map(|(i, g)| RemoteGate {
                index: i,
                from: part[g.qubits[0]],
                to: part[g.qubits[1]],
                layer: layers[i],
            })
            .collect()
    }

    struct EprPair {
        gate: usize,
        link: [usize; 2],
        step: usize,
    }

    fn schedule_epr(
        c: &Circuit,
        part: &[usize],
        net: &Network,
    ) -> Result<(Vec<EprPair>, usize), String> {
        let mut busy: BTreeSet<[usize; 3]> = BTreeSet::new();
        let mut out = Vec::new();
        for r in remote_gates(c, part) {
            let Some(hops) = net.path(r.from, r.to) else {
                return Err(format!(
                    "quantum: {}: units {} and {} are not connected",
                    c.decl, r.from, r.to
                ));
            };
            for l in hops {
                let mut step: i64 = r.layer as i64 - 1;
                while step >= 0 && busy.contains(&[l[0], l[1], step as usize]) {
                    step -= 1;
                }
                let final_step = if step < 0 {
                    let mut s = r.layer;
                    while busy.contains(&[l[0], l[1], s]) {
                        s += 1;
                    }
                    s
                } else {
                    step as usize
                };
                busy.insert([l[0], l[1], final_step]);
                out.push(EprPair {
                    gate: r.index,
                    link: l,
                    step: final_step,
                });
            }
        }
        let cost = out.len();
        Ok((out, cost))
    }

    #[derive(Debug, Clone)]
    struct DqcOp {
        gate: Option<Gate>,
        unit: usize,
        send: Option<usize>,
        to: usize,
    }

    struct Lowered {
        circuit: Circuit,
        ops: Vec<DqcOp>,
        instances: Vec<usize>,
    }

    fn lower_telegates(c: &Circuit, part: &[usize]) -> Result<Lowered, CoreDiagnostic> {
        let mut lc = Circuit {
            decl: c.decl.clone(),
            n: c.n,
            bits: c.bits,
            inputs: c.inputs,
            gates: Vec::new(),
            units: part.iter().copied().map(Some).collect(),
            pairs: c.pairs.clone(),
            decoders: c.decoders.clone(),
            dropped: c.dropped.clone(),
            origins: c.origins.clone(),
            src: c.src.clone(),
        };
        let mut ops = Vec::new();
        let mut instances = Vec::new();

        let emit = |g: Gate, unit: usize, lc: &mut Circuit, ops: &mut Vec<DqcOp>| {
            lc.gates.push(g.clone());
            ops.push(DqcOp {
                gate: Some(g),
                unit,
                send: None,
                to: 0,
            });
        };
        let send = |bit: usize, from: usize, to: usize, ops: &mut Vec<DqcOp>| {
            ops.push(DqcOp {
                gate: None,
                unit: from,
                send: Some(bit),
                to,
            });
        };
        let remote_cnot = |ctl: usize,
                           tgt: usize,
                           span: Span,
                           lc: &mut Circuit,
                           ops: &mut Vec<DqcOp>,
                           instances: &mut Vec<usize>| {
            let (ua, ub) = (part[ctl], part[tgt]);
            instances.push(ops.len());
            let (ea, eb) = (lc.n, lc.n + 1);
            lc.n += 2;
            lc.units.push(Some(ua));
            lc.units.push(Some(ub));
            lc.origins.push(span);
            lc.origins.push(span);
            let (m1, m2) = (lc.bits, lc.bits + 1);
            lc.bits += 2;
            lc.pairs.push(BellPair {
                a: ua,
                b: ub,
                wires: [ea, eb],
                span,
            });
            emit(
                Gate {
                    name: "bell".to_string(),
                    qubits: vec![ea, eb],
                    bit: 0,
                    cond: None,
                    span,
                },
                ua,
                lc,
                ops,
            );
            emit(
                Gate {
                    name: "cnot".to_string(),
                    qubits: vec![ctl, ea],
                    bit: 0,
                    cond: None,
                    span,
                },
                ua,
                lc,
                ops,
            );
            emit(
                Gate {
                    name: "measure".to_string(),
                    qubits: vec![ea],
                    bit: m1,
                    cond: None,
                    span,
                },
                ua,
                lc,
                ops,
            );
            send(m1, ua, ub, ops);
            emit(
                Gate {
                    name: "x".to_string(),
                    qubits: vec![eb],
                    bit: 0,
                    cond: Some(Control {
                        bit: m1,
                        value: true,
                    }),
                    span,
                },
                ub,
                lc,
                ops,
            );
            emit(
                Gate {
                    name: "cnot".to_string(),
                    qubits: vec![eb, tgt],
                    bit: 0,
                    cond: None,
                    span,
                },
                ub,
                lc,
                ops,
            );
            emit(
                Gate {
                    name: "h".to_string(),
                    qubits: vec![eb],
                    bit: 0,
                    cond: None,
                    span,
                },
                ub,
                lc,
                ops,
            );
            emit(
                Gate {
                    name: "measure".to_string(),
                    qubits: vec![eb],
                    bit: m2,
                    cond: None,
                    span,
                },
                ub,
                lc,
                ops,
            );
            send(m2, ub, ua, ops);
            emit(
                Gate {
                    name: "z".to_string(),
                    qubits: vec![ctl],
                    bit: 0,
                    cond: Some(Control {
                        bit: m2,
                        value: true,
                    }),
                    span,
                },
                ua,
                lc,
                ops,
            );
        };

        let mut holders: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for g in &c.gates {
            if let Some(cond) = g.cond {
                let u = part[g.qubits[0]];
                let hs = holders.entry(cond.bit).or_default();
                if !hs.contains(&u) {
                    if let Some(&from) = hs.iter().next() {
                        send(cond.bit, from, u, &mut ops);
                    }
                    hs.insert(u);
                }
            }
            if g.name == "measure" {
                let mut set = BTreeSet::new();
                set.insert(part[g.qubits[0]]);
                holders.insert(g.bit, set);
            }
            if !g.is_two_qubit() || part[g.qubits[0]] == part[g.qubits[1]] {
                emit(g.clone(), part[g.qubits[0]], &mut lc, &mut ops);
                continue;
            }
            if g.cond.is_some() {
                return Err(diagnostic(
                    DIAG_CODE,
                    g.span,
                    format!(
                        "{}: a classically controlled {} between units {} and {} has no TeleGate lowering",
                        c.decl,
                        g.name,
                        part[g.qubits[0]],
                        part[g.qubits[1]]
                    ),
                ));
            }
            let (a, b) = (g.qubits[0], g.qubits[1]);
            match g.name.as_str() {
                "cnot" => remote_cnot(a, b, g.span, &mut lc, &mut ops, &mut instances),
                "cz" => {
                    emit(
                        Gate {
                            name: "h".to_string(),
                            qubits: vec![b],
                            bit: 0,
                            cond: None,
                            span: g.span,
                        },
                        part[b],
                        &mut lc,
                        &mut ops,
                    );
                    remote_cnot(a, b, g.span, &mut lc, &mut ops, &mut instances);
                    emit(
                        Gate {
                            name: "h".to_string(),
                            qubits: vec![b],
                            bit: 0,
                            cond: None,
                            span: g.span,
                        },
                        part[b],
                        &mut lc,
                        &mut ops,
                    );
                }
                "swap" => {
                    remote_cnot(a, b, g.span, &mut lc, &mut ops, &mut instances);
                    remote_cnot(b, a, g.span, &mut lc, &mut ops, &mut instances);
                    remote_cnot(a, b, g.span, &mut lc, &mut ops, &mut instances);
                }
                _ => {}
            }
        }
        Ok(Lowered {
            circuit: lc,
            ops,
            instances,
        })
    }

    fn verify_telegate_gadget() -> Result<(), String> {
        let c = Circuit {
            decl: "telegate".to_string(),
            n: 2,
            bits: 0,
            inputs: 2,
            gates: vec![Gate {
                name: "cnot".to_string(),
                qubits: vec![0, 1],
                bit: 0,
                cond: None,
                span: Span::ZERO,
            }],
            units: vec![Some(0), Some(1)],
            pairs: Vec::new(),
            decoders: Vec::new(),
            dropped: Vec::new(),
            origins: vec![Span::ZERO; 2],
            src: None,
        };
        let l = lower_telegates(&c, &[0, 1]).map_err(|e| e.to_string())?;
        let empty = BTreeSet::new();
        match equivalent(&c, &l.circuit, Some(&[]), &empty) {
            Ok(()) => Ok(()),
            Err(EquivError::TooLarge) => Err("telegate gadget too large".to_string()),
            Err(EquivError::Failed(m)) => Err(m),
        }
    }

    fn verify_lowering(c: &Circuit, part: &[usize], l: &Lowered) -> Result<(), String> {
        let id: Vec<usize> = (0..c.bits).collect();
        let empty = BTreeSet::new();
        match equivalent(c, &l.circuit, Some(&id), &empty) {
            Ok(()) => {}
            Err(EquivError::TooLarge) => {
                verify_telegate_gadget()?;
                let expected = lower_telegates(c, part).map_err(|e| e.to_string())?;
                if expected.ops.len() != l.ops.len() {
                    return Err(format!(
                        "quantum: {}: lowered program has {} operations, want {}",
                        c.decl,
                        l.ops.len(),
                        expected.ops.len()
                    ));
                }
                for (i, (a, b)) in l.ops.iter().zip(&expected.ops).enumerate() {
                    let ga = a.gate.as_ref().map(Gate::key);
                    let gb = b.gate.as_ref().map(Gate::key);
                    if ga != gb || a.send != b.send || a.unit != b.unit || a.to != b.to {
                        return Err(format!(
                            "quantum: {}: lowered operation {i} differs from the gadget expansion",
                            c.decl
                        ));
                    }
                }
            }
            Err(EquivError::Failed(m)) => return Err(m),
        }
        let mut units = 0usize;
        for u in l.circuit.units.iter().flatten() {
            units = units.max(*u + 1);
        }
        for o in &l.ops {
            units = units.max(o.unit + 1).max(o.to + 1);
        }
        let mut known = vec![BTreeSet::new(); units];
        for (i, o) in l.ops.iter().enumerate() {
            if let Some(bit) = o.send {
                if !known[o.unit].contains(&bit) {
                    return Err(format!(
                        "quantum: {}: operation {i} sends bit {bit} its unit {} does not hold",
                        c.decl, o.unit
                    ));
                }
                known[o.to].insert(bit);
                continue;
            }
            let g = o.gate.as_ref().unwrap();
            for &q in &g.qubits {
                if g.name != "bell" && l.circuit.units[q] != Some(o.unit) {
                    return Err(format!(
                        "quantum: {}: operation {i} acts on wire {q} of unit {:?} from unit {}",
                        c.decl, l.circuit.units[q], o.unit
                    ));
                }
            }
            if let Some(cond) = g.cond
                && !known[o.unit].contains(&cond.bit)
            {
                return Err(format!(
                    "quantum: {}: operation {i} on unit {} tests bit {} it never received",
                    c.decl, o.unit, cond.bit
                ));
            }
            if g.name == "measure" {
                known[o.unit].insert(g.bit);
            }
        }
        Ok(())
    }

    fn verify_node_programs(c: &Circuit, l: &Lowered) -> Result<usize, String> {
        let mut units = 0usize;
        for u in l.circuit.units.iter().flatten() {
            units = units.max(*u + 1);
        }
        for o in &l.ops {
            units = units.max(o.unit + 1).max(o.to + 1);
        }
        #[derive(Clone, Copy)]
        struct ProcStep {
            op: usize,
            recv: bool,
            half: usize,
        }
        let mut procs: Vec<Vec<ProcStep>> = vec![Vec::new(); units];
        for (i, o) in l.ops.iter().enumerate() {
            if o.send.is_some() {
                procs[o.unit].push(ProcStep {
                    op: i,
                    recv: false,
                    half: 0,
                });
                procs[o.to].push(ProcStep {
                    op: i,
                    recv: true,
                    half: 0,
                });
            } else if let Some(g) = &o.gate
                && g.name == "bell"
            {
                let a = l.circuit.units[g.qubits[0]].unwrap_or(0);
                let b = l.circuit.units[g.qubits[1]].unwrap_or(0);
                procs[a].push(ProcStep {
                    op: i,
                    recv: false,
                    half: 0,
                });
                procs[b].push(ProcStep {
                    op: i,
                    recv: false,
                    half: 1,
                });
            } else {
                procs[o.unit].push(ProcStep {
                    op: i,
                    recv: false,
                    half: 0,
                });
            }
        }
        let mut pc = vec![0usize; units];
        let mut held = vec![BTreeSet::new(); units];
        let mut channels: BTreeMap<[usize; 2], VecDeque<usize>> = BTreeMap::new();
        let mut fired = Vec::new();
        let mut steps = 0usize;
        loop {
            let mut progress = false;
            for u in 0..units {
                while pc[u] < procs[u].len() {
                    let s = procs[u][pc[u]];
                    let o = &l.ops[s.op];
                    if let Some(bit) = o.send {
                        if !s.recv {
                            if !held[u].contains(&bit) {
                                return Err(format!(
                                    "quantum: {}: unit {u} sends bit {bit} it does not hold",
                                    c.decl
                                ));
                            }
                            channels.entry([u, o.to]).or_default().push_back(bit);
                        } else {
                            let Some(q) = channels.get_mut(&[o.unit, u]) else {
                                break;
                            };
                            let Some(got) = q.pop_front() else {
                                break;
                            };
                            if got != bit {
                                return Err(format!(
                                    "quantum: {}: unit {u} expects bit {bit} from unit {} and receives bit {got}",
                                    c.decl, o.unit
                                ));
                            }
                            held[u].insert(bit);
                        }
                    } else if let Some(g) = &o.gate {
                        if g.name == "bell" {
                            let a = l.circuit.units[g.qubits[0]].unwrap_or(0);
                            let b = l.circuit.units[g.qubits[1]].unwrap_or(0);
                            let peer = if s.half == 1 { a } else { b };
                            if s.half == 1
                                || pc[peer] >= procs[peer].len()
                                || procs[peer][pc[peer]].op != s.op
                            {
                                break;
                            }
                            pc[peer] += 1;
                            fired.push(g.clone());
                        } else {
                            for &q in &g.qubits {
                                if l.circuit.units[q] != Some(u) {
                                    return Err(format!(
                                        "quantum: {}: unit {u} acts on wire {q} of unit {:?}",
                                        c.decl, l.circuit.units[q]
                                    ));
                                }
                            }
                            if let Some(cond) = g.cond
                                && !held[u].contains(&cond.bit)
                            {
                                return Err(format!(
                                    "quantum: {}: unit {u} tests bit {} before it holds it",
                                    c.decl, cond.bit
                                ));
                            }
                            if g.name == "measure" {
                                held[u].insert(g.bit);
                            }
                            fired.push(g.clone());
                        }
                    }
                    pc[u] += 1;
                    steps += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        for u in 0..units {
            if pc[u] < procs[u].len() {
                let o = &l.ops[procs[u][pc[u]].op];
                let what = if let Some(b) = o.send {
                    format!("message of bit {b}")
                } else {
                    o.gate.as_ref().map_or(String::new(), |g| g.name.clone())
                };
                return Err(format!(
                    "quantum: {}: the network deadlocks with unit {u} waiting at its {what}",
                    c.decl
                ));
            }
        }
        let per_wire = |gs: &[Gate]| -> BTreeMap<usize, Vec<String>> {
            let mut m: BTreeMap<usize, Vec<String>> = BTreeMap::new();
            for g in gs {
                for &q in &g.qubits {
                    m.entry(q).or_default().push(g.key());
                }
            }
            m
        };
        let (got, want) = (per_wire(&fired), per_wire(&l.circuit.gates));
        for (q, w) in &want {
            if got.get(q) != Some(w) {
                return Err(format!(
                    "quantum: {}: the network applies {:?} to wire {q}, the lowered circuit {w:?}",
                    c.decl,
                    got.get(q)
                ));
            }
        }
        Ok(steps)
    }

    fn map_topology(c: &Circuit, part: &[usize], net: &Network) -> (Vec<usize>, usize) {
        let k = net.units;
        let mut traffic = vec![vec![0usize; k]; k];
        for r in remote_gates(c, part) {
            if r.from < k && r.to < k {
                traffic[r.from][r.to] += 1;
                traffic[r.to][r.from] += 1;
            }
        }
        let dist = net.distances();
        let cost = |phi: &[usize]| -> usize {
            let mut s = 0;
            for i in 0..k {
                for j in (i + 1)..k {
                    s += traffic[i][j] * dist[phi[i]][phi[j]];
                }
            }
            s
        };
        let mut phi: Vec<usize> = (0..k).collect();
        let mut best = phi.clone();
        let mut best_cost = cost(&phi);
        if k <= 8 {
            fn permute(
                i: usize,
                k: usize,
                phi: &mut [usize],
                best: &mut Vec<usize>,
                best_cost: &mut usize,
                cost: &impl Fn(&[usize]) -> usize,
            ) {
                if i == k {
                    let c = cost(phi);
                    if c < *best_cost {
                        *best_cost = c;
                        *best = phi.to_vec();
                    }
                    return;
                }
                for j in i..k {
                    phi.swap(i, j);
                    permute(i + 1, k, phi, best, best_cost, cost);
                    phi.swap(i, j);
                }
            }
            permute(0, k, &mut phi, &mut best, &mut best_cost, &cost);
            return (best, best_cost);
        }
        loop {
            let mut improved = false;
            for i in 0..k {
                for j in (i + 1)..k {
                    best.swap(i, j);
                    let c = cost(&best);
                    if c < best_cost {
                        best_cost = c;
                        improved = true;
                    } else {
                        best.swap(i, j);
                    }
                }
            }
            if !improved {
                break;
            }
        }
        (best, best_cost)
    }

    fn node_programs_for(l: &Lowered, units: usize) -> Vec<Vec<String>> {
        let mut out = vec![Vec::new(); units];
        for o in &l.ops {
            if let Some(bit) = o.send {
                out[o.unit].push(format!("send c{bit} -> unit{}", o.to));
                out[o.to].push(format!("recv c{bit} <- unit{}", o.unit));
                continue;
            }
            let g = o.gate.as_ref().unwrap();
            let qs: Vec<String> = g.qubits.iter().map(|q| format!("q{q}")).collect();
            let guard = match g.cond {
                Some(c) => format!("if c{}={} ", c.bit, usize::from(c.value)),
                None => String::new(),
            };
            match g.name.as_str() {
                "bell" => {
                    let a = l.circuit.units[g.qubits[0]].unwrap_or(0);
                    let b = l.circuit.units[g.qubits[1]].unwrap_or(0);
                    out[a].push(format!("epr {} <-> unit{b}", qs[0]));
                    out[b].push(format!("epr {} <-> unit{a}", qs[1]));
                }
                "measure" => {
                    out[o.unit].push(format!("{guard}measure {} -> c{}", qs[0], g.bit));
                }
                _ => {
                    out[o.unit].push(format!("{guard}{} {}", g.name, qs.join(",")));
                }
            }
        }
        out
    }

    fn check_bell_protocol(c: &Circuit, net: &Network) -> Result<(), CoreDiagnostic> {
        for p in &c.pairs {
            if p.a == p.b {
                return Err(diagnostic(
                    DIAG_CODE,
                    p.span,
                    format!("{}: a Bell pair within unit {}", c.decl, p.a),
                ));
            }
            if p.a >= net.units || p.b >= net.units || net.path(p.a, p.b).is_none() {
                return Err(diagnostic(
                    DIAG_CODE,
                    p.span,
                    format!(
                        "{}: units {} and {} have no path of links for a Bell pair",
                        c.decl, p.a, p.b
                    ),
                ));
            }
            for &w in &p.wires {
                if c.dropped.contains(&w) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        p.span,
                        format!(
                            "{}: the half of the Bell pair at unit {} is never measured or returned",
                            c.decl,
                            c.units[w].unwrap_or(0)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    // --- Magic states, Surface layout, Resource grade, Decoder interface ---

    struct MagicPlan {
        t_count: usize,
        t_depth: usize,
        max_per_step: usize,
        factories: usize,
        qubits: usize,
        cycles: usize,
    }

    impl MagicPlan {
        fn plan(c: &Circuit, distance: usize) -> Self {
            let layers = c.layers();
            let mut per_layer: BTreeMap<usize, usize> = BTreeMap::new();
            let mut t_count = 0usize;
            for (i, g) in c.gates.iter().enumerate() {
                if !g.clifford() {
                    t_count += 1;
                    *per_layer.entry(layers[i]).or_default() += 1;
                }
            }
            let max_per_step = per_layer.values().copied().max().unwrap_or(0);
            let t_depth = per_layer.len();
            let factories = max_per_step;
            Self {
                t_count,
                t_depth,
                max_per_step,
                factories,
                qubits: factories * 16 * 2 * distance * distance,
                cycles: t_depth * FACTORY_CYCLES,
            }
        }

        fn check(&self, c: &Circuit, distance: usize) -> Result<(), String> {
            let layers = c.layers();
            let mut demand: BTreeMap<usize, usize> = BTreeMap::new();
            let mut t = 0usize;
            for (i, g) in c.gates.iter().enumerate() {
                if !g.clifford() {
                    t += 1;
                    *demand.entry(layers[i]).or_default() += 1;
                }
            }
            if t != self.t_count || demand.len() != self.t_depth {
                return Err(format!(
                    "quantum: {}: the plan counts {} T gates in {} layers, the circuit has {t} in {}",
                    c.decl,
                    self.t_count,
                    self.t_depth,
                    demand.len()
                ));
            }
            for (l, n) in demand {
                if n > self.factories {
                    return Err(format!(
                        "quantum: {}: layer {l} needs {n} magic states, the plan has {} factories",
                        c.decl, self.factories
                    ));
                }
            }
            if self.qubits != self.factories * 16 * 2 * distance * distance
                || self.cycles != self.t_depth * FACTORY_CYCLES
            {
                return Err(format!(
                    "quantum: {}: the plan's qubits or cycles do not follow from its factories",
                    c.decl
                ));
            }
            Ok(())
        }
    }

    struct SurfaceLayout {
        side: usize,
        position: Vec<usize>,
        routing: usize,
    }

    impl SurfaceLayout {
        fn map(c: &Circuit) -> Self {
            let mut side = 1usize;
            while side * side < c.n {
                side += 1;
            }
            let mut pos: Vec<usize> = (0..c.n).collect();
            let cost = |p: &[usize]| -> usize {
                c.gates
                    .iter()
                    .filter(|g| g.is_two_qubit())
                    .map(|g| {
                        let (a, b) = (p[g.qubits[0]], p[g.qubits[1]]);
                        (a / side).abs_diff(b / side) + (a % side).abs_diff(b % side)
                    })
                    .sum()
            };
            let mut current = cost(&pos);
            loop {
                let mut improved = false;
                for a in 0..c.n {
                    for b in (a + 1)..c.n {
                        pos.swap(a, b);
                        let n = cost(&pos);
                        if n < current {
                            current = n;
                            improved = true;
                        } else {
                            pos.swap(a, b);
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
            Self {
                side,
                position: pos,
                routing: current,
            }
        }

        fn check(&self, c: &Circuit) -> Result<(), String> {
            if self.position.len() != c.n || self.side * self.side < c.n {
                return Err(format!(
                    "quantum: {}: the layout places {} of {} qubits on a {}x{} grid",
                    c.decl,
                    self.position.len(),
                    c.n,
                    self.side,
                    self.side
                ));
            }
            let mut used = BTreeSet::new();
            for (q, &p) in self.position.iter().enumerate() {
                if p >= self.side * self.side || !used.insert(p) {
                    return Err(format!(
                        "quantum: {}: qubit {q} has patch {p}, outside the grid or shared",
                        c.decl
                    ));
                }
            }
            let routing: usize = c
                .gates
                .iter()
                .filter(|g| g.is_two_qubit())
                .map(|g| {
                    let (a, b) = (self.position[g.qubits[0]], self.position[g.qubits[1]]);
                    (a / self.side).abs_diff(b / self.side)
                        + (a % self.side).abs_diff(b % self.side)
                })
                .sum();
            if routing != self.routing {
                return Err(format!(
                    "quantum: {}: the layout claims routing {}, the placement needs {routing}",
                    c.decl, self.routing
                ));
            }
            Ok(())
        }
    }

    struct Resources {
        logical: usize,
        ancilla: usize,
        t_count: usize,
        clifford: usize,
        depth: usize,
        distance: usize,
        physical: usize,
        latency: usize,
        bandwidth: usize,
    }

    fn grade_resources(c: &Circuit, distance: usize) -> Resources {
        let mut t_count = 0usize;
        let mut clifford = 0usize;
        let mut bandwidth = 0usize;
        for g in &c.gates {
            if !g.clifford() {
                t_count += 1;
            } else if g.unitary() {
                clifford += 1;
            }
            if g.is_two_qubit() {
                bandwidth += 1;
            }
        }
        let depth = c.layers().into_iter().map(|l| l + 1).max().unwrap_or(0);
        let plan = MagicPlan::plan(c, distance);
        let ancilla = plan.factories * 16;
        let physical = (c.n + ancilla) * 2 * distance * distance + plan.qubits;
        Resources {
            logical: c.n,
            ancilla,
            t_count,
            clifford,
            depth,
            distance,
            physical,
            latency: depth * distance,
            bandwidth,
        }
    }

    fn check_decoder_interface(c: &Circuit, codes: &[Code]) -> Result<(), CoreDiagnostic> {
        for d in &c.decoders {
            for (i, b) in d.syndrome.iter().enumerate() {
                if b.is_none() {
                    return Err(diagnostic(
                        DIAG_CODE,
                        d.spans[i],
                        format!("{}: syndrome element {i} of decode is not a measured bit", c.decl),
                    ));
                }
            }
            if let Some(code) = codes.first()
                && d.syndrome.len() != code.stabilizer.len()
            {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!(
                        "{}: decode reads {} syndrome bits, the code has {} stabilizer generators",
                        c.decl,
                        d.syndrome.len(),
                        code.stabilizer.len()
                    ),
                ));
            }
            if !d.applied {
                return Err(diagnostic(
                    DIAG_CODE,
                    d.span,
                    format!("{}: the decoder's correction is never applied with correct", c.decl),
                ));
            }
        }
        Ok(())
    }

    // --- OpenQASM 3.0 emitter & parser roundtrip validator ---

    fn qasm_gate_name(name: &str) -> Option<&'static str> {
        match name {
            "h" => Some("h"),
            "x" => Some("x"),
            "y" => Some("y"),
            "z" => Some("z"),
            "s" => Some("s"),
            "sdg" => Some("sdg"),
            "t" => Some("t"),
            "tdg" => Some("tdg"),
            "cnot" => Some("cx"),
            "cz" => Some("cz"),
            "swap" => Some("swap"),
            _ => None,
        }
    }

    fn from_qasm_gate_name(name: &str) -> Option<&'static str> {
        match name {
            "h" => Some("h"),
            "x" => Some("x"),
            "y" => Some("y"),
            "z" => Some("z"),
            "s" => Some("s"),
            "sdg" => Some("sdg"),
            "t" => Some("t"),
            "tdg" => Some("tdg"),
            "cx" | "cnot" => Some("cnot"),
            "cz" => Some("cz"),
            "swap" => Some("swap"),
            _ => None,
        }
    }

    fn render_qasm(c: &Circuit) -> Result<String, String> {
        let mut w = format!(
            "// {}\nOPENQASM 3.0;\ninclude \"stdgates.inc\";\n",
            c.decl
        );
        if c.n > 0 {
            w.push_str(&format!("qubit[{}] q;\n", c.n));
        }
        if c.bits > 0 {
            w.push_str(&format!("bit[{}] c;\n", c.bits));
        }
        for g in &c.gates {
            let mut operands = Vec::with_capacity(g.qubits.len());
            for &q in &g.qubits {
                if q >= c.n {
                    return Err(format!(
                        "quantum: {}: wire {q} outside the register",
                        c.decl
                    ));
                }
                operands.push(format!("q[{q}]"));
            }
            if let Some(cond) = g.cond {
                if cond.bit >= c.bits {
                    return Err(format!(
                        "quantum: {}: condition on bit {} outside the register",
                        c.decl, cond.bit
                    ));
                }
                let neg = if cond.value { "" } else { "!" };
                w.push_str(&format!("if ({neg}c[{}]) ", cond.bit));
            }
            match g.name.as_str() {
                "measure" => {
                    if g.bit >= c.bits {
                        return Err(format!(
                            "quantum: {}: measurement into bit {} outside the register",
                            c.decl, g.bit
                        ));
                    }
                    w.push_str(&format!("c[{}] = measure {};\n", g.bit, operands[0]));
                    continue;
                }
                "alloc" => {
                    w.push_str(&format!("reset {};\n", operands[0]));
                    continue;
                }
                "bell" => {
                    w.push_str(&format!(
                        "reset {};\nreset {};\nh {};\ncx {}, {};\n",
                        operands[0], operands[1], operands[0], operands[0], operands[1]
                    ));
                    continue;
                }
                _ => {}
            }
            let Some(name) = qasm_gate_name(&g.name) else {
                return Err(format!(
                    "quantum: {}: no OpenQASM gate for {}",
                    c.decl, g.name
                ));
            };
            w.push_str(&format!("{name} {};\n", operands.join(", ")));
        }
        Ok(w)
    }

    fn parse_qasm(src: &str) -> Result<Circuit, String> {
        let mut c = Circuit {
            decl: String::new(),
            n: 0,
            bits: 0,
            inputs: 0,
            gates: Vec::new(),
            units: Vec::new(),
            pairs: Vec::new(),
            decoders: Vec::new(),
            dropped: Vec::new(),
            origins: Vec::new(),
            src: None,
        };
        let mut qubits: Option<usize> = None;
        let mut bits: Option<usize> = None;
        let mut qreg = String::new();
        let mut creg = String::new();
        let mut version = false;
        let index = |ref_s: &str, reg: &str, size: Option<usize>| -> Result<usize, String> {
            let trimmed = ref_s.trim();
            let Some((name, rest)) = trimmed.split_once('[') else {
                return Err(format!("quantum: qasm: {ref_s:?} is not an element of {reg}"));
            };
            let Some(num) = rest.strip_suffix(']') else {
                return Err(format!("quantum: qasm: {ref_s:?} is not an element of {reg}"));
            };
            if name != reg {
                return Err(format!("quantum: qasm: {ref_s:?} is not an element of {reg}"));
            }
            let i: usize = num
                .parse()
                .map_err(|_| format!("quantum: qasm: {ref_s:?} is out of range"))?;
            if size.is_none_or(|sz| i >= sz) {
                return Err(format!("quantum: qasm: {ref_s:?} is out of range"));
            }
            Ok(i)
        };
        for (n, mut line) in src.lines().enumerate() {
            if let Some(i) = line.find("//") {
                if n == 0 && line.starts_with("//") {
                    c.decl = line[2..].trim().to_string();
                }
                line = &line[..i];
            }
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some(stmt_raw) = line.strip_suffix(';') else {
                return Err(format!("quantum: qasm: line {} does not end in ;", n + 1));
            };
            let mut stmt = stmt_raw.trim();
            let mut cond = None;
            if let Some(rest) = stmt.strip_prefix("if (") {
                let Some((test, body)) = rest.split_once(')') else {
                    return Err(format!("quantum: qasm: line {}: unclosed condition", n + 1));
                };
                let test = test.trim();
                let (value, idx_str) = match test.strip_prefix('!') {
                    Some(s) => (false, s),
                    None => (true, test),
                };
                let b = index(idx_str, &creg, bits)?;
                cond = Some(Control { bit: b, value });
                stmt = body.trim();
            }
            if stmt == "OPENQASM 3.0" || stmt == "OPENQASM 3" {
                version = true;
            } else if !version {
                return Err("quantum: qasm: the version must come first".to_string());
            } else if stmt == "include \"stdgates.inc\"" {
            } else if cond.is_none() && (stmt.starts_with("qubit[") || stmt.starts_with("bit[")) {
                let (kind, rest) = stmt.split_once('[').unwrap();
                let Some((size, name)) = rest.split_once(']') else {
                    return Err(format!("quantum: qasm: bad declaration {stmt:?}"));
                };
                let k: usize = size
                    .parse()
                    .map_err(|_| format!("quantum: qasm: bad declaration {stmt:?}"))?;
                if k == 0 {
                    return Err(format!("quantum: qasm: bad declaration {stmt:?}"));
                }
                if kind == "qubit" {
                    qubits = Some(k);
                    qreg = name.trim().to_string();
                    c.n = k;
                } else {
                    bits = Some(k);
                    creg = name.trim().to_string();
                    c.bits = k;
                }
            } else if let Some((target, source)) = stmt.split_once("= measure") {
                let b = index(target, &creg, bits)?;
                let q = index(source, &qreg, qubits)?;
                c.gates.push(Gate {
                    name: "measure".to_string(),
                    qubits: vec![q],
                    bit: b,
                    cond,
                    span: Span::ZERO,
                });
            } else if let Some(rest) = stmt.strip_prefix("reset ") {
                let q = index(rest, &qreg, qubits)?;
                c.gates.push(Gate {
                    name: "alloc".to_string(),
                    qubits: vec![q],
                    bit: 0,
                    cond,
                    span: Span::ZERO,
                });
            } else {
                let (name, args) = stmt.split_once(' ').unwrap_or((stmt, ""));
                let Some(gate) = from_qasm_gate_name(name) else {
                    return Err(format!("quantum: qasm: unknown gate {name:?}"));
                };
                let mut qs = Vec::new();
                for a in args.split(',') {
                    qs.push(index(a, &qreg, qubits)?);
                }
                if gate_arity(gate) != Some(qs.len()) {
                    return Err(format!(
                        "quantum: qasm: {name} takes {} qubits",
                        gate_arity(gate).unwrap_or(0)
                    ));
                }
                c.gates.push(Gate {
                    name: gate.to_string(),
                    qubits: qs,
                    bit: 0,
                    cond,
                    span: Span::ZERO,
                });
            }
        }
        if !version {
            return Err("quantum: qasm: no OPENQASM version".to_string());
        }
        Ok(c)
    }

    // --- Pass & emitter entry points ---

    fn each_circuit(
        v: &DomainView,
        mut f: impl FnMut(&DomainView, &Circuit) -> Result<CborValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_circuits(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let r = f(v, c)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn each_code(
        v: &DomainView,
        mut f: impl FnMut(&Code) -> Result<CborValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_codes(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let r = f(c)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn dqc_report(
        v: &DomainView,
        mut f: impl FnMut(&Circuit, &Distribution) -> Result<JsonValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_circuits(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        let mut fields = BTreeMap::new();
        for c in &cs {
            let d = distribute(v, c)?;
            let r = f(c, &d)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                ("result", json_to_cbor(&r)),
            ]));
            fields.insert(c.decl.clone(), r);
        }
        Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
    }

    fn rewrite_circuits(
        v: &DomainView,
        mut f: impl FnMut(
            &DomainView,
            &Circuit,
        ) -> Result<(Circuit, Option<Vec<usize>>, BTreeSet<usize>, CborValue), DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_circuits(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let (rc, bit_of, flip, r) = f(v, c)?;
            let decl = circuit_to_decl(&rc, bit_of.as_deref(), &flip)?;
            if let Some(pos) = out.decls.iter().position(|d| d.name == c.decl) {
                out.decls[pos] = decl;
            }
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
    }

    fn pass_linear_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_circuit(v, |_, c| {
            if let Some(&w) = c.dropped.first() {
                return Err(diagnostic(
                    DIAG_CODE,
                    c.origins[w],
                    format!(
                        "{}: qubit wire {w} is dropped: a qubit is measured or returned exactly once",
                        c.decl
                    ),
                )
                .into());
            }
            Ok(cbor_map([
                ("qubits", CborValue::Uint(c.n as u64)),
                ("bits", CborValue::Uint(c.bits as u64)),
            ]))
        })
    }

    fn pass_code_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_code(v, |c| {
            c.typecheck()?;
            Ok(cbor_map([
                ("n", CborValue::Uint(c.n as u64)),
                ("k", CborValue::Uint(c.k() as u64)),
            ]))
        })
    }

    fn pass_distance_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_code(v, |c| {
            let d = c
                .distance()
                .map_err(|e| diagnostic(DIAG_CODE, c.span, e))?;
            if c.claimed != d {
                return Err(diagnostic(
                    DIAG_CODE,
                    c.dist_span,
                    format!("{}: declared distance {}, proved {d}", c.decl, c.claimed),
                )
                .into());
            }
            Ok(cbor_map([("distance", CborValue::Uint(d as u64))]))
        })
    }

    fn pass_syndrome_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_code(v, |c| {
            c.verify_syndrome_extraction(c.claimed)
                .map_err(|e| diagnostic(DIAG_CODE, c.dist_span, e))?;
            Ok(cbor_map([
                ("generators", CborValue::Uint(c.stabilizer.len() as u64)),
                ("distance", CborValue::Uint(c.claimed as u64)),
            ]))
        })
    }

    fn pass_decoder_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_circuits(v)?;
        let codes = extract_codes(v)?;
        let mut record = Vec::new();
        for c in &cs {
            if c.decoders.is_empty() {
                continue;
            }
            check_decoder_interface(c, &codes)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                (
                    "result",
                    cbor_map([("decoders", CborValue::Uint(c.decoders.len() as u64))]),
                ),
            ]));
        }
        if record.is_empty() {
            Ok(None)
        } else {
            Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
        }
    }

    fn pass_dqc_partition(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        dqc_report(v, |_, d| {
            let mut load = vec![0usize; d.net.units];
            for &u in &d.part {
                if u >= load.len() {
                    load.resize(u + 1, 0);
                }
                load[u] += 1;
            }
            Ok(json!({
                "assignment": d.part,
                "remote_gates": d.cut,
                "load": load,
            }))
        })
    }

    fn pass_epr_schedule(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        dqc_report(v, |c, d| {
            let (plan, cost) = schedule_epr(c, &d.part, &d.net)?;
            let pairs: Vec<[usize; 4]> = plan
                .iter()
                .map(|e| [e.gate, e.link[0], e.link[1], e.step])
                .collect();
            Ok(json!({
                "pairs": pairs,
                "epr_cost": cost,
            }))
        })
    }

    fn pass_topology_map(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        dqc_report(v, |c, d| {
            let (phi, cost) = map_topology(c, &d.part, &d.net);
            Ok(json!({
                "placement": phi,
                "communication_cost": cost,
            }))
        })
    }

    fn pass_telegate_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        rewrite_circuits(v, |v, c| {
            let d = distribute(v, c)?;
            let l = lower_telegates(c, &d.part)?;
            verify_lowering(c, &d.part, &l)?;
            let rec = cbor_map([
                ("telegates", CborValue::Uint(l.instances.len() as u64)),
                ("operations", CborValue::Uint(l.circuit.gates.len() as u64)),
            ]);
            Ok((l.circuit, None, BTreeSet::new(), rec))
        })
    }

    fn pass_qubit_lifetime_milp(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        rewrite_circuits(v, |_, c| {
            let (out, times, total) = reschedule(c)?;
            let rec = cbor_map([
                (
                    "times",
                    CborValue::Array(
                        times
                            .iter()
                            .map(|&t| {
                                if t >= 0 {
                                    CborValue::Uint(t as u64)
                                } else {
                                    CborValue::NegInt(t)
                                }
                            })
                            .collect(),
                    ),
                ),
                (
                    "total_lifetime",
                    if total >= 0 {
                        CborValue::Uint(total as u64)
                    } else {
                        CborValue::NegInt(total)
                    },
                ),
            ]);
            Ok((out, None, BTreeSet::new(), rec))
        })
    }

    fn pass_pauli_frame_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        rewrite_circuits(v, |_, c| {
            let (out, flip) = pauli_frame(c)?;
            verify_pauli_frame(c, &out, &flip)?;
            let simulated = match equivalent(c, &out, None, &flip) {
                Ok(()) => true,
                Err(EquivError::TooLarge) => false,
                Err(EquivError::Failed(m)) => return Err(DomainError::Message(m)),
            };
            let flipped: Vec<CborValue> = (0..c.bits)
                .filter(|b| flip.contains(b))
                .map(|b| CborValue::Uint(b as u64))
                .collect();
            let rec = cbor_map([
                ("gates", CborValue::Uint(out.gates.len() as u64)),
                ("flipped_bits", CborValue::Array(flipped)),
                ("certified", CborValue::Bool(true)),
                ("simulated", CborValue::Bool(simulated)),
            ]);
            Ok((out, None, flip, rec))
        })
    }

    fn pass_dqc_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_circuit(v, |v, c| {
            let d = distribute(v, c)?;
            let l = lower_telegates(c, &d.part)?;
            verify_lowering(c, &d.part, &l)?;
            let steps = verify_node_programs(c, &l)?;
            Ok(cbor_map([
                ("telegates", CborValue::Uint(l.instances.len() as u64)),
                ("network_steps", CborValue::Uint(steps as u64)),
            ]))
        })
    }

    fn pass_bell_protocol_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_circuit(v, |v, c| {
            let net = extract_network(v)?;
            check_bell_protocol(c, &net)?;
            Ok(cbor_map([("pairs", CborValue::Uint(c.pairs.len() as u64))]))
        })
    }

    fn code_distance(v: &DomainView) -> Result<usize, DomainError> {
        let cs = extract_codes(v)?;
        if cs.is_empty() {
            return Ok(3);
        }
        Ok(cs[0].distance()?)
    }

    fn build_node_programs(v: &DomainView) -> Result<Vec<JsonValue>, DomainError> {
        let cs = extract_circuits(v)?;
        let mut out = Vec::with_capacity(cs.len());
        for c in &cs {
            let d = distribute(v, c)?;
            let l = lower_telegates(c, &d.part)?;
            verify_lowering(c, &d.part, &l)?;
            let mut units = d.part.len();
            for &u in &d.part {
                units = units.max(u + 1);
            }
            let programs = node_programs_for(&l, units);
            out.push(json!({ "decl": c.decl, "units": programs }));
        }
        Ok(out)
    }

    fn build_magic_plans(v: &DomainView) -> Result<Vec<JsonValue>, DomainError> {
        let cs = extract_circuits(v)?;
        if cs.is_empty() {
            return Ok(Vec::new());
        }
        let d = code_distance(v)?;
        let mut out = Vec::with_capacity(cs.len());
        for c in &cs {
            let p = MagicPlan::plan(c, d);
            p.check(c, d)?;
            out.push(json!({
                "decl": c.decl,
                "t_count": p.t_count,
                "t_depth": p.t_depth,
                "max_per_step": p.max_per_step,
                "factories": p.factories,
                "qubits": p.qubits,
                "cycles": p.cycles,
                "distance": d,
            }));
        }
        Ok(out)
    }

    fn build_surface_maps(v: &DomainView) -> Result<Vec<JsonValue>, DomainError> {
        let cs = extract_circuits(v)?;
        let mut out = Vec::with_capacity(cs.len());
        for c in &cs {
            let l = SurfaceLayout::map(c);
            l.check(c)?;
            out.push(json!({
                "decl": c.decl,
                "side": l.side,
                "position": l.position,
                "routing": l.routing,
            }));
        }
        Ok(out)
    }

    fn artifact_of(
        v: &DomainView,
        build: fn(&DomainView) -> Result<Vec<JsonValue>, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let items = build(v)?;
        if items.is_empty() {
            return Ok(None);
        }
        Ok(Some(DomainOutcome::checked(json_to_cbor(&JsonValue::Array(
            items,
        )))))
    }

    fn emit_json_of(
        v: &DomainView,
        build: fn(&DomainView) -> Result<Vec<JsonValue>, DomainError>,
    ) -> Result<Vec<u8>, DomainError> {
        let items = build(v)?;
        if items.is_empty() {
            return Err(DomainError::Message(
                "the module has nothing for this artifact".to_string(),
            ));
        }
        let mut bytes = serde_json::to_vec_pretty(&items)
            .map_err(|e| DomainError::Message(e.to_string()))?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    fn pass_network_program_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        artifact_of(v, build_node_programs)
    }

    fn pass_magic_state_plan(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        artifact_of(v, build_magic_plans)
    }

    fn pass_surface_map(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        artifact_of(v, build_surface_maps)
    }

    fn pass_qft_resource_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_circuits(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let d = code_distance(v)?;
        let mut record = Vec::with_capacity(cs.len());
        let mut fields = BTreeMap::new();
        for c in &cs {
            let r = grade_resources(c, d);
            let grade = json!({
                "logical_qubits": r.logical,
                "ancilla_qubits": r.ancilla,
                "physical_qubits": r.physical,
                "t_count": r.t_count,
                "clifford_count": r.clifford,
                "depth": r.depth,
                "distance": r.distance,
                "latency_cycles": r.latency,
                "bandwidth": r.bandwidth,
            });
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                ("result", json_to_cbor(&grade)),
            ]));
            fields.insert(c.decl.clone(), grade);
        }
        Ok(Some(DomainOutcome::report(CborValue::Array(record), fields)))
    }

    fn emit_qasm(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let cs = extract_circuits(v)?;
        require_single("qasm", "quantum circuit", cs.len())?;
        let c = &cs[0];
        let text = render_qasm(c)?;
        let back = parse_qasm(&text)?;
        let want = c.expand();
        if back.n != want.n || back.bits != want.bits || back.gates.len() != want.gates.len() {
            return Err(DomainError::Message(format!(
                "qasm: the program read back has {} qubits, {} bits and {} operations, the circuit {}, {} and {}",
                back.n,
                back.bits,
                back.gates.len(),
                want.n,
                want.bits,
                want.gates.len()
            )));
        }
        for (i, (a, b)) in want.gates.iter().zip(&back.gates).enumerate() {
            if a.name != b.name
                || a.qubits != b.qubits
                || (a.name == "measure" && a.bit != b.bit)
                || a.cond != b.cond
            {
                return Err(DomainError::Message(format!(
                    "qasm: operation {i} reads back as {} {:?}, the circuit has {} {:?}",
                    b.name, b.qubits, a.name, a.qubits
                )));
            }
        }
        Ok(text.into_bytes())
    }

    fn emit_qnode(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        emit_json_of(v, build_node_programs)
    }

    fn emit_magic(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        emit_json_of(v, build_magic_plans)
    }

    fn emit_surface(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        emit_json_of(v, build_surface_maps)
    }
}

// ===========================================================================
// Domain 3: tee (Enclave partition, IFC, robust declassification, attestation)
// ===========================================================================

mod tee {
    use std::collections::BTreeMap;

    use hi_base::{Mult, Span};
    use hi_hash::CborValue;
    use hi_kernel::ast::{
        Binding, CoreDiagnostic, Decl, ModuleData, PRIM_ADD_WRAP, PRIM_MUL_WRAP, Pattern,
        PatternKind, Row, Term, TermKind, array_call,
    };

    use crate::domain::{
        DomainClass, DomainError, DomainOutcome, DomainPassSpec, DomainTable, cbor_map,
    };
    use crate::view::{DomainView, Value, ValueKind, base_name, diagnostic, operation_parts};

    pub const DIAG_CODE: &str = "domain-tee";

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/crypto_quantum.rs::tee",
        subject: "",
        effects: Some(&["Enclave", "Host"]),
        passes: &[
            DomainPassSpec {
                name: "enclave-partition-check",
                class: DomainClass::Check,
                run: pass_partition_check,
            },
            DomainPassSpec {
                name: "ifc-boundary-check",
                class: DomainClass::Check,
                run: pass_boundary_check,
            },
            DomainPassSpec {
                name: "attestation-proof-check",
                class: DomainClass::Check,
                run: pass_attestation_check,
            },
            DomainPassSpec {
                name: "declassification-verify",
                class: DomainClass::Check,
                run: pass_declassification_check,
            },
            DomainPassSpec {
                name: "tee-attest-lower",
                class: DomainClass::Transform,
                run: pass_attest_lower,
            },
            DomainPassSpec {
                name: "side-channel-tee-check",
                class: DomainClass::Check,
                run: pass_side_channel_check,
            },
            DomainPassSpec {
                name: "tee-unify-lower",
                class: DomainClass::Transform,
                run: pass_unify_lower,
            },
            DomainPassSpec {
                name: "nested-enclave-check",
                class: DomainClass::Check,
                run: pass_nested_enclave_check,
            },
        ],
        emitters: &[],
    };

    #[derive(Debug, Clone, Copy, Default)]
    struct Label {
        secret: bool,
        untrusted: bool,
    }

    impl Label {
        fn join(self, o: Self) -> Self {
            Self {
                secret: self.secret || o.secret,
                untrusted: self.untrusted || o.untrusted,
            }
        }
    }

    #[derive(Debug, Clone, Copy)]
    struct Use {
        span: Span,
        secret: bool,
        untrusted: bool,
    }

    #[derive(Debug, Clone)]
    struct HostUse {
        label: String,
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Program {
        decl: String,
        host: Vec<HostUse>,
        exports: Vec<Use>,
        releases: Vec<Use>,
        branches: Vec<Use>,
        indexes: Vec<Use>,
    }

    #[derive(Debug, Clone)]
    struct Measurement {
        component: String,
        digest: i64,
        span: Span,
    }

    #[derive(Debug, Clone)]
    struct Attestation {
        name: String,
        span: Span,
        platform: String,
        measured: Vec<Measurement>,
        evidence: Vec<Measurement>,
        chain: Vec<[String; 2]>,
        links: Vec<Span>,
    }

    fn collect_pat_vars(p: &Pattern, out: &mut Vec<String>) {
        if p.kind == PatternKind::Var {
            out.push(p.name.clone());
        }
        for a in &p.args {
            collect_pat_vars(a, out);
        }
    }

    struct IfcAnalysis<'a> {
        v: &'a DomainView,
        p: Program,
    }

    impl<'a> IfcAnalysis<'a> {
        fn mk_use(t: &Term, l: Label) -> Use {
            Use {
                span: t.span,
                secret: l.secret,
                untrusted: l.untrusted,
            }
        }

        fn label(&mut self, t: &Term, env: &BTreeMap<String, Label>, pc: Label) -> Label {
            match t.kind {
                TermKind::Var => env.get(&t.name).copied().unwrap_or_default(),
                TermKind::Let if t.args.len() == 2 && !t.binds.is_empty() => {
                    let v = self.label(&t.args[0], env, pc);
                    let mut inner = env.clone();
                    inner.insert(t.binds[0].name.clone(), v);
                    self.label(&t.args[1], &inner, pc)
                }
                TermKind::If if t.args.len() == 3 => {
                    let c = self.label(&t.args[0], env, pc);
                    self.p.branches.push(Self::mk_use(&t.args[0], c));
                    let in_pc = pc.join(c);
                    let l1 = self.label(&t.args[1], env, in_pc);
                    let l2 = self.label(&t.args[2], env, in_pc);
                    c.join(l1).join(l2)
                }
                TermKind::Match if !t.args.is_empty() => {
                    let s = self.label(&t.args[0], env, pc);
                    if t.cases.len() > 1 {
                        self.p.branches.push(Self::mk_use(&t.args[0], s));
                    }
                    let in_pc = pc.join(s);
                    let mut out = s;
                    for c in &t.cases {
                        let mut inner = env.clone();
                        if let Some(pat) = &c.pattern {
                            let mut vars = Vec::new();
                            collect_pat_vars(pat, &mut vars);
                            for n in vars {
                                inner.insert(n, s);
                            }
                        }
                        if let Some(body) = c.body.as_deref() {
                            out = out.join(self.label(body, &inner, in_pc));
                        }
                    }
                    out
                }
                TermKind::Perform => self.perform(t, env, pc),
                TermKind::App => {
                    let mut l = Label::default();
                    for x in t.args.iter().skip(1) {
                        l = l.join(self.label(x, env, pc));
                    }
                    if let Some((name, args)) = array_call(t)
                        && name.starts_with("array_get")
                        && args.len() >= 2
                    {
                        let idx_lbl = self.label(&args[1], env, pc);
                        self.p.indexes.push(Self::mk_use(&args[1], idx_lbl));
                    }
                    if let Some(head) = t.args.first()
                        && head.kind == TermKind::Var
                        && let Some(d) = self.v.decl(&head.name)
                    {
                        for lbl in &d.effect.labels {
                            if operation_parts(lbl).0 == "Host" {
                                self.p.host.push(HostUse {
                                    label: lbl.clone(),
                                    span: t.span,
                                });
                            }
                        }
                    }
                    l
                }
                _ => {
                    let mut l = Label::default();
                    for x in &t.args {
                        l = l.join(self.label(x, env, pc));
                    }
                    l
                }
            }
        }

        fn perform(&mut self, t: &Term, env: &BTreeMap<String, Label>, pc: Label) -> Label {
            let mut arg = Label::default();
            for x in &t.args {
                arg = arg.join(self.label(x, env, pc));
            }
            let (eff, op) = operation_parts(&t.name);
            match eff {
                "Host" => {
                    self.p.host.push(HostUse {
                        label: t.name.clone(),
                        span: t.span,
                    });
                    return Label {
                        secret: false,
                        untrusted: true,
                    };
                }
                "Enclave" => {}
                _ => return arg,
            }
            let in_lbl = arg.join(pc);
            match op {
                "classified" => Label {
                    secret: true,
                    untrusted: arg.untrusted,
                },
                "untrusted" => Label {
                    secret: arg.secret,
                    untrusted: true,
                },
                "declassify" => {
                    self.p.releases.push(Self::mk_use(t, in_lbl));
                    Label {
                        secret: false,
                        untrusted: arg.untrusted,
                    }
                }
                "export" => {
                    self.p.exports.push(Self::mk_use(t, in_lbl));
                    Label::default()
                }
                "seal" => Label {
                    secret: false,
                    untrusted: arg.untrusted,
                },
                _ => arg,
            }
        }
    }

    fn extract_programs(v: &DomainView) -> Vec<Program> {
        let mut out = Vec::new();
        for t in &v.traces {
            if !t.events.iter().any(|e| e.effect == "Enclave") {
                continue;
            }
            let Some(d) = v.decl(&t.decl) else {
                continue;
            };
            let mut a = IfcAnalysis {
                v,
                p: Program {
                    decl: d.name.clone(),
                    host: Vec::new(),
                    exports: Vec::new(),
                    releases: Vec::new(),
                    branches: Vec::new(),
                    indexes: Vec::new(),
                },
            };
            let mut env = BTreeMap::new();
            for b in &d.params {
                env.insert(b.name.clone(), Label::default());
            }
            if let Some(body) = d.body.as_deref() {
                a.label(body, &env, Label::default());
            }
            out.push(a.p);
        }
        out
    }

    impl Program {
        fn check_partition(&self) -> Result<(), CoreDiagnostic> {
            if let Some(h) = self.host.first() {
                return Err(diagnostic(
                    DIAG_CODE,
                    h.span,
                    format!("{}: enclave code accesses the host resource {}", self.decl, h.label),
                ));
            }
            Ok(())
        }

        fn check_boundary(&self) -> Result<(), CoreDiagnostic> {
            for e in &self.exports {
                if e.secret {
                    return Err(diagnostic(
                        DIAG_CODE,
                        e.span,
                        format!("{}: the exported value depends on classified data", self.decl),
                    ));
                }
            }
            Ok(())
        }

        fn check_declassification(&self) -> Result<(), CoreDiagnostic> {
            for r in &self.releases {
                if r.untrusted {
                    return Err(diagnostic(
                        DIAG_CODE,
                        r.span,
                        format!("{}: untrusted data influences this release", self.decl),
                    ));
                }
            }
            Ok(())
        }

        fn check_side_channels(&self) -> Result<(), CoreDiagnostic> {
            for b in &self.branches {
                if b.secret {
                    return Err(diagnostic(
                        DIAG_CODE,
                        b.span,
                        format!("{}: a branch on classified data", self.decl),
                    ));
                }
            }
            for ix in &self.indexes {
                if ix.secret {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ix.span,
                        format!("{}: a memory access indexed by classified data", self.decl),
                    ));
                }
            }
            Ok(())
        }
    }

    fn list_elems(mut v: &Value) -> Vec<&Value> {
        let mut out = Vec::new();
        while v.kind == ValueKind::Ctor && v.name.ends_with("Cons") && v.fields.len() == 2 {
            out.push(&v.fields[0]);
            v = &v.fields[1];
        }
        out
    }

    fn extract_attestations(v: &DomainView) -> Result<Vec<Attestation>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "Enclave" || ev.op != "attest" {
                    continue;
                }
                if ev.values.len() != 1 || ev.values[0].kind != ValueKind::Ctor {
                    return Err(diagnostic(
                        DIAG_CODE,
                        ev.span,
                        format!("{}: attest takes a constant Attestation", t.decl),
                    ));
                }
                out.push(extract_attestation(v, &t.decl, &ev.values[0])?);
            }
        }
        Ok(out)
    }

    fn extract_attestation(
        v: &DomainView,
        decl: &str,
        val: &Value,
    ) -> Result<Attestation, CoreDiagnostic> {
        let field = |s: &Value, name: &str| -> Result<Value, CoreDiagnostic> {
            v.field(s, name).ok_or_else(|| {
                diagnostic(
                    DIAG_CODE,
                    s.span,
                    format!("{decl}: {} has no field {name}", s.name),
                )
            })
        };
        let str_field = |s: &Value, name: &str| -> Result<String, CoreDiagnostic> {
            let f = field(s, name)?;
            if f.kind != ValueKind::Str {
                return Err(diagnostic(
                    DIAG_CODE,
                    f.span,
                    format!("{decl}: {name} is a constant string"),
                ));
            }
            Ok(f.str_val)
        };
        let p = field(val, "platform")?;
        let platform = base_name(&p.name).to_string();
        let mut a = Attestation {
            name: if val.via.is_empty() {
                decl.to_string()
            } else {
                val.via.clone()
            },
            span: val.span,
            platform,
            measured: Vec::new(),
            evidence: Vec::new(),
            chain: Vec::new(),
            links: Vec::new(),
        };
        for (fname, is_measured) in [("measured", true), ("evidence", false)] {
            let f = field(val, fname)?;
            for m in list_elems(&f) {
                let component = str_field(m, "component")?;
                let dg = field(m, "digest")?;
                if !matches!(dg.kind, ValueKind::Nat | ValueKind::Int) {
                    return Err(diagnostic(
                        DIAG_CODE,
                        dg.span,
                        format!("{decl}: a digest is a constant number"),
                    ));
                }
                let meas = Measurement {
                    component,
                    digest: dg.int,
                    span: m.span,
                };
                if is_measured {
                    a.measured.push(meas);
                } else {
                    a.evidence.push(meas);
                }
            }
        }
        let chain = field(val, "chain")?;
        for l in list_elems(&chain) {
            let parent = str_field(l, "parent")?;
            let child = str_field(l, "child")?;
            a.chain.push([parent, child]);
            a.links.push(l.span);
        }
        Ok(a)
    }

    impl Attestation {
        fn measured(&self, c: &str) -> Option<&Measurement> {
            self.measured.iter().find(|m| m.component == c)
        }

        fn check_attestation(&self) -> Result<Vec<String>, CoreDiagnostic> {
            for required in ["code", "toolchain", "version"] {
                if self.measured(required).is_none() {
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.span,
                        format!("{}: the measurement does not bind the {required}", self.name),
                    ));
                }
            }
            let mut comps = Vec::with_capacity(self.measured.len());
            for m in &self.measured {
                let Some(e) = self.evidence.iter().find(|e| e.component == m.component) else {
                    return Err(diagnostic(
                        DIAG_CODE,
                        m.span,
                        format!("{}: no evidence for {}", self.name, m.component),
                    ));
                };
                if e.digest != m.digest {
                    return Err(diagnostic(
                        DIAG_CODE,
                        e.span,
                        format!(
                            "{}: {} measured {:#x}, evidence {:#x}",
                            self.name, m.component, m.digest, e.digest
                        ),
                    ));
                }
                comps.push(m.component.clone());
            }
            for e in &self.evidence {
                if self.measured(&e.component).is_none() {
                    return Err(diagnostic(
                        DIAG_CODE,
                        e.span,
                        format!("{}: evidence for the unmeasured {}", self.name, e.component),
                    ));
                }
            }
            comps.sort();
            Ok(comps)
        }

        fn check_nesting(&self) -> Result<BTreeMap<String, usize>, CoreDiagnostic> {
            let mut parent: BTreeMap<String, String> = BTreeMap::new();
            let mut spans: BTreeMap<String, Span> = BTreeMap::new();
            for (i, [par, child]) in self.chain.iter().enumerate() {
                if let Some(p) = parent.get(child)
                    && p != par
                {
                    return Err(diagnostic(
                        DIAG_CODE,
                        self.links[i],
                        format!("{}: {child} has parents {p} and {par}", self.name),
                    ));
                }
                parent.insert(child.clone(), par.clone());
                spans.insert(child.clone(), self.links[i]);
            }
            let mut depth = BTreeMap::new();
            for child in parent.keys() {
                let mut d = 0usize;
                let mut x = child.as_str();
                while x != "hw" {
                    let Some(next) = parent.get(x) else {
                        return Err(diagnostic(
                            DIAG_CODE,
                            spans[child],
                            format!("{}: the chain of {child} is not rooted in hw", self.name),
                        ));
                    };
                    if self.measured(x).is_none() {
                        return Err(diagnostic(
                            DIAG_CODE,
                            spans[x],
                            format!("{}: {x} in the chain is unmeasured", self.name),
                        ));
                    }
                    d += 1;
                    if d > parent.len() {
                        return Err(diagnostic(
                            DIAG_CODE,
                            spans[child],
                            format!("{}: the attestation chain of {child} is cyclic", self.name),
                        ));
                    }
                    x = next.as_str();
                }
                depth.insert(child.clone(), d);
            }
            Ok(depth)
        }

        fn attest_function(&self, md: &ModuleData) -> Result<Decl, DomainError> {
            let comps = self.check_attestation()?;
            if !md
                .decls
                .iter()
                .any(|d| d.kind == "effect" && d.name == "Enclave")
            {
                return Err(DomainError::Message(format!(
                    "tee: {}: the module has no Enclave effect",
                    self.name
                )));
            }
            let span = self.span;
            let int_t = Term {
                kind: TermKind::Con,
                name: "Int".to_string(),
                span,
                ..Term::default()
            };
            let var = |n: &str| Term {
                kind: TermKind::Var,
                name: n.to_string(),
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            let lit = |n: i64| Term {
                kind: TermKind::Lit,
                name: "int".to_string(),
                text: n.to_string(),
                value: n as u64,
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            let prim = |op: &str, x: Term, y: Term| Term {
                kind: TermKind::Prim,
                name: op.to_string(),
                args: vec![x, y],
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            const P: i64 = 1_000_003;
            let mut acc = prim(
                PRIM_ADD_WRAP,
                prim(PRIM_MUL_WRAP, var("nonce"), lit(P)),
                var("data"),
            );
            for c in &comps {
                let m = self.measured(c).unwrap();
                acc = prim(
                    PRIM_ADD_WRAP,
                    prim(PRIM_MUL_WRAP, acc, lit(P)),
                    lit(m.digest),
                );
            }
            let row = Row::single("Enclave.report");
            let result = Term {
                kind: TermKind::Computation,
                args: vec![int_t.clone()],
                effect: row.clone(),
                span,
                ..Term::default()
            };
            let body = Term {
                kind: TermKind::Perform,
                name: "Enclave.report".to_string(),
                args: vec![acc],
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            let param = |n: &str| Binding {
                name: n.to_string(),
                mult: Mult::Unrestricted,
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Binding::default()
            };
            Ok(Decl {
                kind: "fn".to_string(),
                name: format!("{}_attest", self.name),
                modifiers: vec!["total".to_string()],
                params: vec![param("nonce"), param("data")],
                result: Some(Box::new(result)),
                effect: row,
                body: Some(Box::new(body)),
                span,
                ..Decl::default()
            })
        }
    }

    fn platform_primitives(platform: &str) -> Option<(&'static str, &'static str)> {
        match platform {
            "SGX" => Some(("Sgx.egetkey", "Sgx.ereport")),
            "TrustZone" => Some(("OpTee.hukSeal", "OpTee.ptaReport")),
            "SevSnp" => Some(("Snp.msgKeyReq", "Snp.msgReportReq")),
            _ => None,
        }
    }

    fn relabel_row(r: &Row, ren: &BTreeMap<&str, &str>) -> Row {
        let mut changed = false;
        let mut labels: Vec<String> = r
            .labels
            .iter()
            .map(|l| {
                if let Some(&to) = ren.get(l.as_str()) {
                    changed = true;
                    to.to_string()
                } else {
                    l.clone()
                }
            })
            .collect();
        if !changed {
            return r.clone();
        }
        labels.sort();
        labels.dedup();
        Row {
            labels,
            tail: r.tail.clone(),
            closed: r.closed,
        }
    }

    fn relabel_term(t: &Term, ren: &BTreeMap<&str, &str>, lowered: &mut usize) -> Term {
        let mut n = t.clone();
        if n.kind == TermKind::Perform
            && let Some(&to) = ren.get(n.name.as_str())
        {
            n.name = to.to_string();
            *lowered += 1;
        }
        n.effect = relabel_row(&n.effect, ren);
        if let Some(ty) = n.ty.as_deref() {
            n.ty = Some(Box::new(relabel_term(ty, ren, lowered)));
        }
        for a in &mut n.args {
            *a = relabel_term(a, ren, lowered);
        }
        for b in &mut n.binds {
            if let Some(ty) = b.ty.as_deref() {
                b.ty = Some(Box::new(relabel_term(ty, ren, lowered)));
            }
        }
        for c in &mut n.cases {
            if let Some(body) = c.body.as_deref() {
                c.body = Some(Box::new(relabel_term(body, ren, lowered)));
            }
        }
        n
    }

    fn lower_platform(md: &ModuleData, platform: &str) -> Result<(ModuleData, usize), DomainError> {
        let Some((seal_to, report_to)) = platform_primitives(platform) else {
            return Err(DomainError::Message(format!(
                "tee: no lowering for platform {platform}"
            )));
        };
        let (_, std_tee, _) = hi_core::std_module("std::tee")
            .map_err(|e| DomainError::Message(format!("tee: {e}")))?;
        let mut ren = BTreeMap::new();
        ren.insert("Enclave.seal", seal_to);
        ren.insert("Enclave.report", report_to);

        let mut out = md.clone();
        let mut lowered = 0usize;
        for d in &mut out.decls {
            d.effect = relabel_row(&d.effect, &ren);
            if let Some(res) = d.result.as_deref() {
                d.result = Some(Box::new(relabel_term(res, &ren, &mut lowered)));
            }
            for b in &mut d.params {
                if let Some(ty) = b.ty.as_deref() {
                    b.ty = Some(Box::new(relabel_term(ty, &ren, &mut lowered)));
                }
            }
            if let Some(body) = d.body.as_deref() {
                d.body = Some(Box::new(relabel_term(body, &ren, &mut lowered)));
            }
        }
        let eff_name = operation_parts(seal_to).0;
        if !out
            .decls
            .iter()
            .any(|d| d.kind == "effect" && d.name == eff_name)
        {
            let eff_decl = std_tee
                .decls
                .into_iter()
                .find(|d| d.kind == "effect" && d.name == eff_name)
                .ok_or_else(|| {
                    DomainError::Message(format!("tee: std::tee has no effect {eff_name}"))
                })?;
            out.decls.push(eff_decl);
        }
        Ok((out, lowered))
    }

    // --- Pass entry points ---

    fn each_enclave(
        v: &DomainView,
        mut f: impl FnMut(&Program) -> Result<CborValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_programs(v);
        if gs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = f(g)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(g.decl.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn each_attestation(
        v: &DomainView,
        mut f: impl FnMut(&Attestation) -> Result<CborValue, DomainError>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let as_list = extract_attestations(v)?;
        if as_list.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(as_list.len());
        for a in &as_list {
            let r = f(a)?;
            record.push(cbor_map([
                ("decl", CborValue::Text(a.name.clone())),
                ("result", r),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn pass_partition_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_enclave(v, |g| {
            g.check_partition()?;
            Ok(cbor_map([(
                "host_accesses",
                CborValue::Uint(g.host.len() as u64),
            )]))
        })
    }

    fn pass_boundary_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_enclave(v, |g| {
            g.check_boundary()?;
            Ok(cbor_map([(
                "exports",
                CborValue::Uint(g.exports.len() as u64),
            )]))
        })
    }

    fn pass_declassification_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_enclave(v, |g| {
            g.check_declassification()?;
            Ok(cbor_map([(
                "releases",
                CborValue::Uint(g.releases.len() as u64),
            )]))
        })
    }

    fn pass_side_channel_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_enclave(v, |g| {
            g.check_side_channels()?;
            Ok(cbor_map([
                ("branches", CborValue::Uint(g.branches.len() as u64)),
                ("indexes", CborValue::Uint(g.indexes.len() as u64)),
            ]))
        })
    }

    fn pass_attestation_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_attestation(v, |a| {
            let comps = a.check_attestation()?;
            Ok(cbor_map([(
                "bound",
                CborValue::Array(comps.into_iter().map(CborValue::Text).collect()),
            )]))
        })
    }

    fn pass_nested_enclave_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_attestation(v, |a| {
            let depth = a.check_nesting()?;
            let entries: Vec<(CborValue, CborValue)> = depth
                .into_iter()
                .map(|(k, d)| (CborValue::Text(k), CborValue::Uint(d as u64)))
                .collect();
            Ok(CborValue::Map(entries))
        })
    }

    fn pass_attest_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let as_list = extract_attestations(v)?;
        if as_list.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut record = Vec::with_capacity(as_list.len());
        for a in &as_list {
            let d = a.attest_function(&v.data)?;
            if out.decls.iter().any(|x| x.name == d.name) {
                return Err(diagnostic(
                    DIAG_CODE,
                    a.span,
                    format!(
                        "{}: the attestation flow {} would redefine a declaration",
                        a.name, d.name
                    ),
                )
                .into());
            }
            let fn_name = d.name.clone();
            out.decls.push(d);
            record.push(cbor_map([
                ("decl", CborValue::Text(a.name.clone())),
                (
                    "result",
                    cbor_map([
                        ("function", CborValue::Text(fn_name)),
                        ("platform", CborValue::Text(a.platform.clone())),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
    }

    fn pass_unify_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let as_list = extract_attestations(v)?;
        if as_list.is_empty() {
            return Ok(None);
        }
        let platform = &as_list[0].platform;
        for a in &as_list[1..] {
            if a.platform != *platform {
                return Err(diagnostic(
                    DIAG_CODE,
                    a.span,
                    format!(
                        "{}: one module targets one platform, not {platform} and {}",
                        a.name, a.platform
                    ),
                )
                .into());
            }
        }
        let (out, n) = lower_platform(&v.data, platform)?;
        let record = vec![cbor_map([
            ("decl", CborValue::Text(as_list[0].name.clone())),
            (
                "result",
                cbor_map([
                    ("platform", CborValue::Text(platform.clone())),
                    ("lowered", CborValue::Uint(n as u64)),
                ]),
            ),
        ])];
        Ok(Some(DomainOutcome::transform(CborValue::Array(record), out)))
    }
}

// ===========================================================================
// Domain 4: zk (R1CS, PLONK, Nova IVC, DGHV FHE, Beaver-triple MPC)
// ===========================================================================

mod zk {
    use std::collections::{BTreeMap, BTreeSet};

    use hi_base::Span;
    use hi_hash::{CborValue, Hash};
    use hi_kernel::ast::{
        CoreDiagnostic, Decl, PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Term, TermKind,
    };
    use serde_json::{Map as JsonMap, Value as JsonValue, json};

    use crate::dfg::{Dfg, DfgKind};
    use crate::domain::{
        DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
        cbor_map, require_single,
    };
    use crate::view::{DomainView, ValueKind, diagnostic};

    pub const ZK_DIAG_CODE: &str = "domain-zk";
    pub const FHE_DIAG_CODE: &str = "domain-fhe";
    pub const MPC_DIAG_CODE: &str = "domain-mpc";

    const OUTPUT_VAR: &str = "out";
    /// Mersenne prime modulus `2^61 - 1`.
    const P: u64 = (1u64 << 61) - 1;
    const GRAPH_SAMPLES: usize = 4;
    const WITNESS_SAMPLE: usize = 2;
    const FIELD_POINTS: usize = 32;

    const DEFAULT_FHE_ETA: usize = 512;
    const DEFAULT_FHE_RHO: usize = 16;

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/crypto_quantum.rs::zk",
        subject: "@[zk], @[ivc], @[fhe] or @[mpc] function",
        effects: None,
        passes: &[
            DomainPassSpec {
                name: "zk-circuit-lower",
                class: DomainClass::Artifact,
                run: pass_zk_circuit_lower,
            },
            DomainPassSpec {
                name: "ivc-lower",
                class: DomainClass::Artifact,
                run: pass_ivc_lower,
            },
            DomainPassSpec {
                name: "fhe-lower",
                class: DomainClass::Artifact,
                run: pass_fhe_lower,
            },
            DomainPassSpec {
                name: "mpc-lower",
                class: DomainClass::Artifact,
                run: pass_mpc_lower,
            },
        ],
        emitters: &[
            DomainEmitterSpec {
                name: "r1cs",
                emit: emit_r1cs,
            },
            DomainEmitterSpec {
                name: "plonk",
                emit: emit_plonk,
            },
            DomainEmitterSpec {
                name: "ivc",
                emit: emit_ivc,
            },
            DomainEmitterSpec {
                name: "fhe",
                emit: emit_fhe,
            },
            DomainEmitterSpec {
                name: "mpc",
                emit: emit_mpc,
            },
        ],
    };

    // --- Field F_p (p = 2^61 - 1) ---

    #[inline]
    fn f_add(a: u64, b: u64) -> u64 {
        let s = a + b;
        if s >= P { s - P } else { s }
    }

    #[inline]
    fn f_sub(a: u64, b: u64) -> u64 {
        f_add(a, P - b)
    }

    #[inline]
    fn f_mul(a: u64, b: u64) -> u64 {
        let prod = u128::from(a) * u128::from(b);
        let lo = (prod as u64) & P;
        let hi = (prod >> 61) as u64;
        let mut r = lo + (hi & P) + (hi >> 61);
        r = (r & P) + (r >> 61);
        if r >= P { r - P } else { r }
    }

    #[inline]
    fn f_elem(x: i64) -> u64 {
        if x >= 0 {
            (x as u64) % P
        } else {
            f_sub(0, x.unsigned_abs() % P)
        }
    }

    fn field_op_char(op: &str) -> Option<char> {
        match op {
            "std::field::add" => Some('+'),
            "std::field::sub" => Some('-'),
            "std::field::mul" => Some('*'),
            _ => None,
        }
    }

    fn is_int_type(t: Option<&Term>) -> bool {
        let mut cur = t;
        while let Some(inner) = cur {
            if inner.kind == TermKind::Refine && !inner.args.is_empty() {
                cur = Some(&inner.args[0]);
            } else {
                return inner.kind == TermKind::Con && (inner.name == "Int" || inner.name == "Nat");
            }
        }
        false
    }

    fn is_bool_type(t: Option<&Term>) -> bool {
        t.is_some_and(|x| x.kind == TermKind::Con && x.name == "Bool")
    }

    // --- R1CS & Arithmetic Circuit ---

    type Lc = BTreeMap<usize, u64>;

    fn lc_eval(l: &Lc, z: &[u64]) -> u64 {
        let mut s = 0u64;
        for (&i, &c) in l {
            s = f_add(s, f_mul(c, z[i]));
        }
        s
    }

    fn lc_constant(l: &Lc) -> Option<u64> {
        for &i in l.keys() {
            if i != 0 {
                return None;
            }
        }
        Some(l.get(&0).copied().unwrap_or(0))
    }

    fn lc_scale(mut l: Lc, k: u64) -> Lc {
        for x in l.values_mut() {
            *x = f_mul(*x, k);
        }
        l
    }

    #[derive(Debug, Clone)]
    struct Constraint {
        a: Lc,
        b: Lc,
        c: Lc,
    }

    #[derive(Debug, Clone)]
    struct R1cs {
        names: Vec<String>,
        index: BTreeMap<String, usize>,
        cons: Vec<Constraint>,
        public: Vec<String>,
    }

    #[derive(Debug, Clone)]
    enum ArithExpr {
        Num(i64),
        Var(String),
        Bin(char, Box<ArithExpr>, Box<ArithExpr>),
    }

    #[derive(Debug, Clone)]
    struct Assign {
        target: String,
        expr: ArithExpr,
    }

    struct ZkCircuit<'a> {
        name: String,
        assigns: Vec<Assign>,
        public: Vec<String>,
        private: Vec<String>,
        witness: BTreeMap<String, i64>,
        step_in: Vec<String>,
        step_out: Vec<String>,
        steps: usize,
        init: Vec<i64>,
        view: &'a DomainView,
        graph: Dfg,
    }

    fn sample(k: usize, j: usize) -> i64 {
        (3 * k + j) as i64 - 3
    }

    impl<'a> ZkCircuit<'a> {
        fn eval_fn(&self, args: &[i64]) -> Option<i64> {
            let mut call_args = Vec::with_capacity(1 + args.len());
            call_args.push(Term {
                kind: TermKind::Var,
                name: self.name.clone(),
                ..Term::default()
            });
            for &a in args {
                call_args.push(Term {
                    kind: TermKind::Lit,
                    name: "int".to_string(),
                    text: a.to_string(),
                    value: a as u64,
                    ty: Some(Box::new(Term {
                        kind: TermKind::Con,
                        name: "Int".to_string(),
                        ..Term::default()
                    })),
                    ..Term::default()
                });
            }
            let call = Term {
                kind: TermKind::App,
                args: call_args,
                ..Term::default()
            };
            let r = self.view.eval(&call)?;
            if matches!(r.kind, ValueKind::Int | ValueKind::Nat) {
                Some(r.int)
            } else {
                None
            }
        }

        fn eval_field(&self, inputs: &[u64]) -> u64 {
            let mut vals = vec![0u64; self.graph.nodes.len()];
            let mut param_set = BTreeSet::new();
            for (i, &p) in self.graph.params.iter().enumerate() {
                vals[p] = inputs[i];
                param_set.insert(p);
            }
            for (id, n) in self.graph.nodes.iter().enumerate() {
                if param_set.contains(&id) {
                    continue;
                }
                if n.kind == DfgKind::Const {
                    vals[id] = f_elem(n.value);
                } else if n.args.len() == 2 {
                    let op = field_op_char(&n.op)
                        .unwrap_or_else(|| n.op.chars().next().unwrap_or('*'));
                    let (a, b) = (vals[n.args[0]], vals[n.args[1]]);
                    vals[id] = match op {
                        '+' => f_add(a, b),
                        '-' => f_sub(a, b),
                        _ => f_mul(a, b),
                    };
                }
            }
            vals[self.graph.result]
        }

        fn from_graph(view: &'a DomainView, g: Dfg) -> Result<Self, CoreDiagnostic> {
            let mut c = Self {
                name: g.decl.clone(),
                assigns: Vec::new(),
                public: vec![OUTPUT_VAR.to_string()],
                private: Vec::new(),
                witness: BTreeMap::new(),
                step_in: Vec::new(),
                step_out: Vec::new(),
                steps: 0,
                init: Vec::new(),
                view,
                graph: g,
            };
            let mut names: BTreeMap<usize, String> = BTreeMap::new();
            for &p in &c.graph.params {
                let n = &c.graph.nodes[p];
                if n.name == OUTPUT_VAR {
                    return Err(diagnostic(
                        ZK_DIAG_CODE,
                        n.span,
                        format!(
                            "{}: parameter {OUTPUT_VAR} is the name of the circuit's output",
                            c.graph.decl
                        ),
                    ));
                }
                if !is_int_type(n.ty.as_ref()) {
                    let ty_s = n.ty.as_ref().map_or_else(String::new, ToString::to_string);
                    return Err(diagnostic(
                        ZK_DIAG_CODE,
                        n.span,
                        format!(
                            "{}: parameter {} has type {ty_s}; circuit inputs are Int",
                            c.graph.decl, n.name
                        ),
                    ));
                }
                names.insert(p, n.name.clone());
                c.private.push(n.name.clone());
            }

            let mut use_counts = vec![0usize; c.graph.nodes.len()];
            for n in &c.graph.nodes {
                for &a in &n.args {
                    use_counts[a] += 1;
                }
            }

            fn build_tree(
                g: &Dfg,
                id: usize,
                names: &BTreeMap<usize, String>,
            ) -> Result<ArithExpr, CoreDiagnostic> {
                if let Some(v) = names.get(&id) {
                    return Ok(ArithExpr::Var(v.clone()));
                }
                let n = &g.nodes[id];
                if n.kind == DfgKind::Const && is_int_type(n.ty.as_ref()) {
                    return Ok(ArithExpr::Num(n.value));
                }
                let op_opt = if n.kind == DfgKind::Prim
                    && n.args.len() == 2
                    && matches!(n.op.as_str(), "+" | "-" | "*")
                {
                    n.op.chars().next()
                } else if n.kind == DfgKind::Call && n.args.len() == 2 {
                    field_op_char(&n.op)
                } else {
                    None
                };
                if let Some(op) = op_opt {
                    let l = build_tree(g, n.args[0], names)?;
                    let r = build_tree(g, n.args[1], names)?;
                    return Ok(ArithExpr::Bin(op, Box::new(l), Box::new(r)));
                }
                let what = if n.op.is_empty() {
                    n.kind.to_string()
                } else {
                    format!("{} {}", n.kind, n.op)
                };
                Err(diagnostic(
                    ZK_DIAG_CODE,
                    n.span,
                    format!(
                        "{}: {what} is not an arithmetic circuit operation (+, -, * on Int or a std::field operation)",
                        g.decl
                    ),
                ))
            }

            for id in 0..c.graph.nodes.len() {
                let n = &c.graph.nodes[id];
                if id == c.graph.result
                    || use_counts[id] < 2
                    || !matches!(n.kind, DfgKind::Prim | DfgKind::Call)
                {
                    continue;
                }
                let name = format!("%v{id}");
                let e = build_tree(&c.graph, id, &names)?;
                c.assigns.push(Assign {
                    target: name.clone(),
                    expr: e,
                });
                names.insert(id, name);
            }
            let out_expr = build_tree(&c.graph, c.graph.result, &names)?;
            c.assigns.push(Assign {
                target: OUTPUT_VAR.to_string(),
                expr: out_expr,
            });
            for (i, p) in c.private.iter().enumerate() {
                c.witness.insert(p.clone(), sample(WITNESS_SAMPLE, i));
            }
            Ok(c)
        }

        fn compile(&self) -> Result<R1cs, String> {
            let mut r = R1cs {
                names: vec!["1".to_string()],
                index: BTreeMap::from([("1".to_string(), 0usize)]),
                cons: Vec::new(),
                public: self.public.clone(),
            };
            let new_var = |r: &mut R1cs, name: &str| -> usize {
                if let Some(&i) = r.index.get(name) {
                    return i;
                }
                let i = r.names.len();
                r.index.insert(name.to_string(), i);
                r.names.push(name.to_string());
                i
            };
            for v in &self.public {
                new_var(&mut r, v);
            }
            for v in &self.private {
                new_var(&mut r, v);
            }
            let mut aux = 0usize;
            fn lin(
                cname: &str,
                e: &ArithExpr,
                r: &mut R1cs,
                aux: &mut usize,
            ) -> Result<Lc, String> {
                match e {
                    ArithExpr::Num(n) => Ok(BTreeMap::from([(0usize, f_elem(*n))])),
                    ArithExpr::Var(v) => {
                        let Some(&i) = r.index.get(v) else {
                            return Err(format!("zk: {cname} uses {v} before it is defined"));
                        };
                        Ok(BTreeMap::from([(i, 1u64)]))
                    }
                    ArithExpr::Bin(op, l, rhs) => {
                        let mut a = lin(cname, l, r, aux)?;
                        let b = lin(cname, rhs, r, aux)?;
                        if *op == '+' || *op == '-' {
                            for (i, x) in b {
                                let cur = a.get(&i).copied().unwrap_or(0);
                                let next = if *op == '+' {
                                    f_add(cur, x)
                                } else {
                                    f_sub(cur, x)
                                };
                                a.insert(i, next);
                            }
                            return Ok(a);
                        }
                        if let Some(k) = lc_constant(&a) {
                            return Ok(lc_scale(b, k));
                        }
                        if let Some(k) = lc_constant(&b) {
                            return Ok(lc_scale(a, k));
                        }
                        *aux += 1;
                        let tname = format!("%t{}", *aux);
                        let t = r.names.len();
                        r.index.insert(tname.clone(), t);
                        r.names.push(tname);
                        r.cons.push(Constraint {
                            a,
                            b,
                            c: BTreeMap::from([(t, 1u64)]),
                        });
                        Ok(BTreeMap::from([(t, 1u64)]))
                    }
                }
            }
            for asgn in &self.assigns {
                let l = lin(&self.name, &asgn.expr, &mut r, &mut aux)?;
                let v = new_var(&mut r, &asgn.target);
                r.cons.push(Constraint {
                    a: l,
                    b: BTreeMap::from([(0usize, 1u64)]),
                    c: BTreeMap::from([(v, 1u64)]),
                });
            }
            Ok(r)
        }

        fn witness_vector(
            &self,
            r: &R1cs,
            inputs: &BTreeMap<String, i64>,
        ) -> Result<Vec<u64>, String> {
            let mut z = vec![0u64; r.names.len()];
            z[0] = 1;
            let mut known = BTreeSet::from(["1".to_string()]);
            for (k, &v) in inputs {
                let Some(&i) = r.index.get(k) else {
                    return Err(format!("zk: witness for unknown {k}"));
                };
                z[i] = f_elem(v);
                known.insert(k.clone());
            }
            fn ev(
                e: &ArithExpr,
                r: &R1cs,
                z: &[u64],
                known: &BTreeSet<String>,
            ) -> Result<u64, String> {
                match e {
                    ArithExpr::Num(n) => Ok(f_elem(*n)),
                    ArithExpr::Var(v) => {
                        if !known.contains(v) {
                            return Err(format!("zk: {v} has no value"));
                        }
                        Ok(z[r.index[v]])
                    }
                    ArithExpr::Bin(op, l, rhs) => {
                        let a = ev(l, r, z, known)?;
                        let b = ev(rhs, r, z, known)?;
                        Ok(match op {
                            '+' => f_add(a, b),
                            '-' => f_sub(a, b),
                            _ => f_mul(a, b),
                        })
                    }
                }
            }
            for asgn in &self.assigns {
                let v = ev(&asgn.expr, r, &z, &known)?;
                z[r.index[&asgn.target]] = v;
                known.insert(asgn.target.clone());
            }
            for con in &r.cons {
                for &i in con.c.keys() {
                    if r.names[i].starts_with("%t") {
                        z[i] = f_mul(lc_eval(&con.a, &z), lc_eval(&con.b, &z));
                    }
                }
            }
            Ok(z)
        }

        fn check_function(&self, r: &R1cs) -> Result<(), String> {
            r.check_determined(&self.name, &self.private)?;
            let seed_str = format!("{} {} {}", self.name, r.cons.len(), r.names.len());
            let mut rng = HashRng::new(Hash::bytes(seed_str.as_bytes()).as_bytes());
            let mut in_vec = vec![0u64; self.private.len()];
            let mut inputs = BTreeMap::new();
            for _ in 0..FIELD_POINTS {
                for (j, p) in self.private.iter().enumerate() {
                    let x = rng.next_u64() % P;
                    in_vec[j] = x;
                    inputs.insert(p.clone(), x as i64);
                }
                let z = self.witness_vector(r, &inputs)?;
                r.satisfied(&z, 1, None)
                    .map_err(|e| format!("zk: {} at {in_vec:?}: {e}", self.name))?;
                let got = z[r.index[OUTPUT_VAR]];
                let want = self.eval_field(&in_vec);
                if got != want {
                    return Err(format!(
                        "zk: {} at {in_vec:?}: the circuit computes {got}, the function's graph {want} in F_p",
                        self.name
                    ));
                }
            }
            let mut checked = 0usize;
            let mut args = vec![0i64; self.private.len()];
            for k in 0..GRAPH_SAMPLES {
                for (j, p) in self.private.iter().enumerate() {
                    args[j] = sample(k, j);
                    inputs.insert(p.clone(), args[j]);
                }
                let Some(want) = self.eval_fn(&args) else {
                    continue;
                };
                let z = self.witness_vector(r, &inputs)?;
                let got = z[r.index[OUTPUT_VAR]];
                if got != f_elem(want) {
                    return Err(format!(
                        "zk: {} on {args:?}: the circuit computes {got}, the function {want}",
                        self.name
                    ));
                }
                checked += 1;
            }
            if checked == 0 {
                return Err(format!(
                    "zk: {} traps on every sample input; the circuit is unchecked",
                    self.name
                ));
            }
            Ok(())
        }

        fn compile_checked(&self) -> Result<(R1cs, Vec<u64>), String> {
            let r = self.compile()?;
            let z = self.witness_vector(&r, &self.witness)?;
            r.check_public_witness(&self.name, &z)?;
            self.check_function(&r)?;
            Ok((r, z))
        }

        fn lower_metadata(&self) -> Result<CborValue, String> {
            let (r, _) = self.compile_checked()?;
            let mut desc = Vec::new();
            for con in &r.cons {
                for l in [&con.a, &con.b, &con.c] {
                    for (&k, &val) in l {
                        desc.extend_from_slice(k.to_string().as_bytes());
                        desc.push(b':');
                        desc.extend_from_slice(val.to_string().as_bytes());
                        desc.push(b',');
                    }
                    desc.push(b'|');
                }
            }
            let digest = Hash::bytes(&desc).to_hex();
            Ok(cbor_map([
                ("Constraints", CborValue::Uint(r.cons.len() as u64)),
                ("Variables", CborValue::Uint(r.names.len() as u64)),
                (
                    "Public",
                    CborValue::Array(self.public.iter().cloned().map(CborValue::Text).collect()),
                ),
                ("Digest", CborValue::Text(digest)),
            ]))
        }

        fn run_ivc(&self) -> Result<IvcResult, String> {
            if self.step_in.is_empty() || self.steps < 1 || self.init.len() != self.step_in.len() {
                return Err(format!(
                    "zk: {}: IVC needs a step function, a step count and an initial state",
                    self.name
                ));
            }
            let r = self.compile()?;
            let mut state: Vec<u64> = self.init.iter().map(|&x| f_elem(x)).collect();
            let mut running: Option<Relaxed> = None;
            let mut input_map = BTreeMap::new();
            for k in 0..self.steps {
                for (i, v) in self.step_in.iter().enumerate() {
                    input_map.insert(v.clone(), state[i] as i64);
                }
                let z = self.witness_vector(&r, &input_map)?;
                r.satisfied(&z, 1, None)
                    .map_err(|e| format!("zk: {}: step {k}: {e}", self.name))?;
                let inst = Relaxed {
                    z: z.clone(),
                    u: 1,
                    e: vec![0u64; r.cons.len()],
                };
                let next_running = match running {
                    None => inst,
                    Some(prev) => {
                        let t = r.cross_term(&prev, &inst);
                        let wz = merkle_commit(&prev.z);
                        let we = merkle_commit(&prev.e);
                        let nz = merkle_commit(&z);
                        let ct = merkle_commit(&t);
                        let u_bytes = prev.u.to_le_bytes();
                        let rho = fiat_shamir_challenge(&[
                            wz.as_bytes(),
                            we.as_bytes(),
                            &u_bytes,
                            nz.as_bytes(),
                            ct.as_bytes(),
                        ]);
                        r.fold(&prev, &inst, &t, rho)
                    }
                };
                if r.satisfied(&next_running.z, next_running.u, Some(&next_running.e))
                    .is_err()
                {
                    return Err(format!(
                        "zk: {}: folded instance unsatisfied after step {k}",
                        self.name
                    ));
                }
                for (i, v) in self.step_out.iter().enumerate() {
                    state[i] = z[r.index[v]];
                }
                running = Some(next_running);
            }
            self.check_recurrence(&state)?;
            let folded = running.unwrap();
            let witness = merkle_commit(&folded.z);
            let error = merkle_commit(&folded.e);
            Ok(IvcResult {
                r1cs: r,
                final_state: state,
                folded,
                witness,
                error,
            })
        }

        fn check_recurrence(&self, final_state: &[u64]) -> Result<(), String> {
            let mut state = self.init.clone();
            for _ in 0..self.steps {
                let Some(next) = self.eval_fn(&state) else {
                    return Ok(());
                };
                state.remove(0);
                state.push(next);
            }
            for (i, &x) in state.iter().enumerate() {
                if f_elem(x) != final_state[i] {
                    return Err(format!(
                        "zk: {}: the folded chain ends in {final_state:?}, the function in {state:?}",
                        self.name
                    ));
                }
            }
            Ok(())
        }
    }

    impl R1cs {
        fn satisfied(&self, z: &[u64], u: u64, e: Option<&[u64]>) -> Result<(), String> {
            for (i, c) in self.cons.iter().enumerate() {
                let lhs = f_mul(lc_eval(&c.a, z), lc_eval(&c.b, z));
                let mut rhs = f_mul(u, lc_eval(&c.c, z));
                if let Some(ev) = e {
                    rhs = f_add(rhs, ev[i]);
                }
                if lhs != rhs {
                    return Err(format!("zk: constraint {i} unsatisfied"));
                }
            }
            Ok(())
        }

        fn check_public_witness(&self, name: &str, z: &[u64]) -> Result<(), String> {
            if self.public.is_empty() {
                return self.satisfied(z, 1, None);
            }
            let mut state = vec![0u8; self.names.len()];
            let mut remaining = 0usize;
            for pub_name in &self.public {
                let i = self.index[pub_name];
                if state[i] == 0 {
                    state[i] = 1;
                    remaining += 1;
                }
            }
            for (j, con) in self.cons.iter().enumerate() {
                let (a, b, c) = (lc_eval(&con.a, z), lc_eval(&con.b, z), lc_eval(&con.c, z));
                if f_mul(a, b) != c {
                    return Err(format!("zk: constraint {j} unsatisfied"));
                }
                if remaining == 0 {
                    continue;
                }
                for l in [&con.a, &con.b, &con.c] {
                    for &i in l.keys() {
                        if state[i] == 1 {
                            let ca = con.a.get(&i).copied().unwrap_or(0);
                            let cb = con.b.get(&i).copied().unwrap_or(0);
                            let cc = con.c.get(&i).copied().unwrap_or(0);
                            if f_mul(f_add(a, ca), f_add(b, cb)) != f_add(c, cc) {
                                state[i] = 2;
                                remaining -= 1;
                            }
                        }
                    }
                }
            }
            for pub_name in &self.public {
                if state[self.index[pub_name]] == 1 {
                    return Err(format!("zk: {name}: public {pub_name} is unconstrained"));
                }
            }
            Ok(())
        }

        fn check_determined(&self, name: &str, inputs: &[String]) -> Result<(), String> {
            let mut defined = vec![false; self.names.len()];
            defined[0] = true;
            for inp in inputs {
                defined[self.index[inp]] = true;
            }
            for (j, c) in self.cons.iter().enumerate() {
                for l in [&c.a, &c.b] {
                    for (&i, &k) in l {
                        if k != 0 && !defined[i] {
                            return Err(format!(
                                "zk: {name}: constraint {j} reads {} before a constraint defines it",
                                self.names[i]
                            ));
                        }
                    }
                }
                let mut fresh: Option<usize> = None;
                for (&i, &k) in &c.c {
                    if k == 0 || defined[i] {
                        continue;
                    }
                    if let Some(prev) = fresh {
                        return Err(format!(
                            "zk: {name}: constraint {j} leaves {} or {} free",
                            self.names[prev], self.names[i]
                        ));
                    }
                    fresh = Some(i);
                }
                if let Some(f) = fresh {
                    defined[f] = true;
                }
            }
            for (i, &d) in defined.iter().enumerate() {
                if !d {
                    return Err(format!(
                        "zk: {name}: no constraint determines {}",
                        self.names[i]
                    ));
                }
            }
            Ok(())
        }

        fn cross_term(&self, a: &Relaxed, b: &Relaxed) -> Vec<u64> {
            self.cons
                .iter()
                .map(|c| {
                    let (a1, b1, c1) = (
                        lc_eval(&c.a, &a.z),
                        lc_eval(&c.b, &a.z),
                        lc_eval(&c.c, &a.z),
                    );
                    let (a2, b2, c2) = (
                        lc_eval(&c.a, &b.z),
                        lc_eval(&c.b, &b.z),
                        lc_eval(&c.c, &b.z),
                    );
                    f_sub(
                        f_sub(f_add(f_mul(a1, b2), f_mul(a2, b1)), f_mul(a.u, c2)),
                        f_mul(b.u, c1),
                    )
                })
                .collect()
        }

        fn fold(&self, a: &Relaxed, b: &Relaxed, t: &[u64], rho: u64) -> Relaxed {
            let z: Vec<u64> = a
                .z
                .iter()
                .zip(&b.z)
                .map(|(&az, &bz)| f_add(az, f_mul(rho, bz)))
                .collect();
            let u = f_add(a.u, f_mul(rho, b.u));
            let rho2 = f_mul(rho, rho);
            let e: Vec<u64> = (0..self.cons.len())
                .map(|i| f_add(f_add(a.e[i], f_mul(rho, t[i])), f_mul(rho2, b.e[i])))
                .collect();
            Relaxed { z, u, e }
        }

        fn to_json_value(&self) -> JsonValue {
            let lc_obj = |l: &Lc| -> JsonMap<String, JsonValue> {
                let mut m = JsonMap::new();
                for (&v, &k) in l {
                    if k != 0 {
                        m.insert(v.to_string(), JsonValue::String(k.to_string()));
                    }
                }
                m
            };
            let cons: Vec<JsonValue> = self
                .cons
                .iter()
                .map(|c| {
                    JsonValue::Array(vec![
                        JsonValue::Object(lc_obj(&c.a)),
                        JsonValue::Object(lc_obj(&c.b)),
                        JsonValue::Object(lc_obj(&c.c)),
                    ])
                })
                .collect();
            json!({
                "prime": P.to_string(),
                "variables": self.names,
                "public": self.public,
                "constraints": cons,
            })
        }

        fn to_json_bytes(&self) -> Result<Vec<u8>, String> {
            serde_json::to_vec_pretty(&self.to_json_value()).map_err(|e| e.to_string())
        }

        fn to_plonk(&self) -> Plonk {
            let mut p = Plonk {
                names: self.names.clone(),
                gates: Vec::new(),
                sigma: Vec::new(),
                public: self.public.clone(),
            };
            let wire = |l: &Lc, p: &mut Plonk| -> (isize, u64, bool) {
                let vars: Vec<usize> = l
                    .iter()
                    .filter(|&(&v, &k)| v != 0 && k != 0)
                    .map(|(&v, _)| v)
                    .collect();
                let k = l.get(&0).copied().unwrap_or(0);
                if vars.is_empty() {
                    return (-1, k, true);
                }
                if vars.len() == 1 && l[&vars[0]] == 1 && k == 0 {
                    return (vars[0] as isize, 0, false);
                }
                let fresh = |p: &mut Plonk| -> isize {
                    let idx = p.names.len();
                    p.names.push(format!("%s{idx}"));
                    idx as isize
                };
                let mut acc = fresh(p);
                let mut g = PlonkGate {
                    ql: l[&vars[0]],
                    qr: 0,
                    qo: P - 1,
                    qm: 0,
                    qc: k,
                    a: vars[0] as isize,
                    b: -1,
                    c: acc,
                    sum: true,
                };
                let mut rest = &vars[1..];
                if !rest.is_empty() {
                    g.qr = l[&rest[0]];
                    g.b = rest[0] as isize;
                    rest = &rest[1..];
                }
                p.gates.push(g);
                for &v in rest {
                    let next = fresh(p);
                    p.gates.push(PlonkGate {
                        ql: 1,
                        qr: l[&v],
                        qo: P - 1,
                        qm: 0,
                        qc: 0,
                        a: acc,
                        b: v as isize,
                        c: next,
                        sum: true,
                    });
                    acc = next;
                }
                (acc, 0, false)
            };

            for con in &self.cons {
                let (a, ka, ca) = wire(&con.a, &mut p);
                let (b, kb, cb) = wire(&con.b, &mut p);
                let (c, kc, cc) = wire(&con.c, &mut p);
                let mut g = PlonkGate {
                    ql: 0,
                    qr: 0,
                    qo: 0,
                    qm: 0,
                    qc: 0,
                    a,
                    b,
                    c,
                    sum: false,
                };
                match (ca, cb) {
                    (true, true) => {
                        g.qo = P - 1;
                        g.qc = f_mul(ka, kb);
                    }
                    (true, false) => {
                        g.qr = ka;
                        g.qo = P - 1;
                    }
                    (false, true) => {
                        g.ql = kb;
                        g.qo = P - 1;
                    }
                    (false, false) => {
                        g.qm = 1;
                        g.qo = P - 1;
                    }
                }
                if cc {
                    g.qo = 0;
                    g.c = -1;
                    g.qc = f_sub(g.qc, kc);
                }
                p.gates.push(g);
            }

            let mut slots: BTreeMap<isize, Vec<usize>> = BTreeMap::new();
            for (i, g) in p.gates.iter().enumerate() {
                for (j, v) in [g.a, g.b, g.c].into_iter().enumerate() {
                    if v >= 0 {
                        slots.entry(v).or_default().push(3 * i + j);
                    }
                }
            }
            p.sigma = (0..(3 * p.gates.len())).collect();
            for s in slots.values() {
                for (i, &slot) in s.iter().enumerate() {
                    p.sigma[slot] = s[(i + 1) % s.len()];
                }
            }
            p
        }
    }

    // --- PLONK ---

    struct PlonkGate {
        ql: u64,
        qr: u64,
        qo: u64,
        qm: u64,
        qc: u64,
        a: isize,
        b: isize,
        c: isize,
        sum: bool,
    }

    struct Plonk {
        names: Vec<String>,
        gates: Vec<PlonkGate>,
        sigma: Vec<usize>,
        public: Vec<String>,
    }

    impl Plonk {
        fn assignment(&self, z: &[u64]) -> Vec<u64> {
            let mut w = vec![0u64; self.names.len()];
            w[..z.len()].copy_from_slice(z);
            for g in &self.gates {
                if g.sum {
                    let va = if g.a >= 0 { w[g.a as usize] } else { 0 };
                    let vb = if g.b >= 0 { w[g.b as usize] } else { 0 };
                    w[g.c as usize] = f_add(f_add(f_mul(g.ql, va), f_mul(g.qr, vb)), g.qc);
                }
            }
            w
        }

        fn satisfied(&self, w: &[u64]) -> Result<(), String> {
            let mut slot = vec![0u64; 3 * self.gates.len()];
            for (i, g) in self.gates.iter().enumerate() {
                for (j, v) in [g.a, g.b, g.c].into_iter().enumerate() {
                    if v >= 0 {
                        slot[3 * i + j] = w[v as usize];
                    }
                }
                let (a, b, c) = (slot[3 * i], slot[3 * i + 1], slot[3 * i + 2]);
                let sum = f_add(
                    f_add(f_add(f_mul(g.ql, a), f_mul(g.qr, b)), f_mul(g.qo, c)),
                    f_add(f_mul(g.qm, f_mul(a, b)), g.qc),
                );
                if sum != 0 {
                    return Err(format!("zk: gate {i} unsatisfied"));
                }
            }
            for (i, &j) in self.sigma.iter().enumerate() {
                if slot[i] != slot[j] {
                    return Err(format!(
                        "zk: copy constraint between slots {i} and {j} broken"
                    ));
                }
            }
            Ok(())
        }

        fn to_json_bytes(&self) -> Result<Vec<u8>, String> {
            let gates: Vec<JsonValue> = self
                .gates
                .iter()
                .map(|g| {
                    json!({
                        "QL": g.ql.to_string(),
                        "QR": g.qr.to_string(),
                        "QO": g.qo.to_string(),
                        "QM": g.qm.to_string(),
                        "QC": g.qc.to_string(),
                        "A": g.a,
                        "B": g.b,
                        "C": g.c,
                    })
                })
                .collect();
            serde_json::to_vec_pretty(&json!({
                "prime": P.to_string(),
                "variables": self.names,
                "public": self.public,
                "gates": gates,
                "sigma": self.sigma,
            }))
            .map_err(|e| e.to_string())
        }
    }

    // --- Nova IVC helpers ---

    struct Relaxed {
        z: Vec<u64>,
        u: u64,
        e: Vec<u64>,
    }

    struct IvcResult {
        r1cs: R1cs,
        final_state: Vec<u64>,
        folded: Relaxed,
        witness: Hash,
        error: Hash,
    }

    fn merkle_commit(v: &[u64]) -> Hash {
        if v.is_empty() {
            return Hash::bytes(&[]);
        }
        let mut level: Vec<Hash> = v
            .iter()
            .map(|&x| {
                let mut leaf = [0u8; 9];
                leaf[0] = 0;
                leaf[1..].copy_from_slice(&x.to_le_bytes());
                Hash::bytes(&leaf)
            })
            .collect();
        let mut node = [0u8; 65];
        node[0] = 1;
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                if i + 1 == level.len() {
                    next.push(level[i]);
                } else {
                    node[1..33].copy_from_slice(level[i].as_bytes());
                    node[33..65].copy_from_slice(level[i + 1].as_bytes());
                    next.push(Hash::bytes(&node));
                }
                i += 2;
            }
            level = next;
        }
        level[0]
    }

    fn fiat_shamir_challenge(parts: &[&[u8]]) -> u64 {
        let mut buf = Vec::new();
        for p in parts {
            buf.extend_from_slice(&(p.len() as u64).to_le_bytes());
            buf.extend_from_slice(p);
        }
        let h = Hash::bytes(&buf);
        u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap()) % P
    }

    struct HashRng {
        seed: Vec<u8>,
        ctr: u64,
    }

    impl HashRng {
        fn new(seed: &[u8]) -> Self {
            Self {
                seed: seed.to_vec(),
                ctr: 0,
            }
        }

        fn next_block(&mut self) -> [u8; 32] {
            let mut buf = self.seed.clone();
            buf.extend_from_slice(&self.ctr.to_le_bytes());
            self.ctr += 1;
            *Hash::bytes(&buf).as_bytes()
        }

        fn next_u64(&mut self) -> u64 {
            let b = self.next_block();
            u64::from_le_bytes(b[..8].try_into().unwrap())
        }

        fn bits(&mut self, n: usize) -> BigUint {
            let mut buf = Vec::new();
            while buf.len() * 8 < n {
                buf.extend_from_slice(&self.next_block());
            }
            let x = BigUint::from_be_bytes(&buf);
            x.shr(buf.len() * 8 - n)
        }
    }

    fn extract_zk_functions(v: &DomainView) -> Result<Vec<ZkCircuit<'_>>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in v.attributed("zk") {
            let g = Dfg::build(&v.data, d)?;
            out.push(ZkCircuit::from_graph(v, g)?);
        }
        Ok(out)
    }

    fn extract_ivc_functions(v: &DomainView) -> Result<Vec<ZkCircuit<'_>>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in v.attributed("ivc") {
            let args = d.attr_args("ivc").unwrap_or_default();
            let g = Dfg::build(&v.data, d)?;
            let mut c = ZkCircuit::from_graph(v, g)?;
            let mut nums = Vec::with_capacity(args.len());
            for a in &args {
                let n = a.parse::<i64>().map_err(|e| {
                    diagnostic(
                        ZK_DIAG_CODE,
                        d.span,
                        format!("{}: @[ivc({a})]: {e}", d.name),
                    )
                })?;
                nums.push(n);
            }
            if nums.len() != 1 + c.private.len() || nums[0] < 1 {
                return Err(diagnostic(
                    ZK_DIAG_CODE,
                    d.span,
                    format!(
                        "{}: @[ivc(n, s₁, …, s_{})] needs n ≥ 1 steps and an initial value per parameter",
                        d.name,
                        c.private.len()
                    ),
                ));
            }
            c.steps = nums[0] as usize;
            c.init = nums[1..].to_vec();
            c.step_in = c.private.clone();
            let mut step_out = c.private[1..].to_vec();
            step_out.push(OUTPUT_VAR.to_string());
            c.step_out = step_out;
            out.push(c);
        }
        Ok(out)
    }

    // --- Self-contained exact BigUint / BigInt for DGHV FHE ---

    #[derive(Debug, Clone, PartialEq, Eq, Default)]
    struct BigUint {
        /// Little-endian 64-bit limbs, no trailing zeros.
        limbs: Vec<u64>,
    }

    impl BigUint {
        fn zero() -> Self {
            Self { limbs: Vec::new() }
        }

        fn from_u64(v: u64) -> Self {
            if v == 0 {
                Self::zero()
            } else {
                Self { limbs: vec![v] }
            }
        }

        fn from_be_bytes(bytes: &[u8]) -> Self {
            let mut limbs = Vec::with_capacity(bytes.len().div_ceil(8));
            let mut i = bytes.len();
            while i > 0 {
                let start = i.saturating_sub(8);
                let mut chunk = [0u8; 8];
                chunk[8 - (i - start)..].copy_from_slice(&bytes[start..i]);
                limbs.push(u64::from_be_bytes(chunk));
                i = start;
            }
            let mut out = Self { limbs };
            out.trim();
            out
        }

        fn trim(&mut self) {
            while self.limbs.last() == Some(&0) {
                self.limbs.pop();
            }
        }

        fn is_zero(&self) -> bool {
            self.limbs.is_empty()
        }

        fn bit_len(&self) -> usize {
            match self.limbs.last() {
                None => 0,
                Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
            }
        }

        fn set_bit(&mut self, bit: usize) {
            let word = bit / 64;
            if word >= self.limbs.len() {
                self.limbs.resize(word + 1, 0);
            }
            self.limbs[word] |= 1u64 << (bit % 64);
        }

        fn cmp_mag(&self, other: &Self) -> std::cmp::Ordering {
            use std::cmp::Ordering;
            match self.limbs.len().cmp(&other.limbs.len()) {
                Ordering::Equal => {
                    for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                        match a.cmp(&b) {
                            Ordering::Equal => {}
                            ord => return ord,
                        }
                    }
                    Ordering::Equal
                }
                ord => ord,
            }
        }

        fn add(&self, other: &Self) -> Self {
            let n = self.limbs.len().max(other.limbs.len());
            let mut limbs = Vec::with_capacity(n + 1);
            let mut carry = 0u128;
            for i in 0..n {
                let a = u128::from(self.limbs.get(i).copied().unwrap_or(0));
                let b = u128::from(other.limbs.get(i).copied().unwrap_or(0));
                let s = a + b + carry;
                limbs.push(s as u64);
                carry = s >> 64;
            }
            if carry != 0 {
                limbs.push(carry as u64);
            }
            Self { limbs }
        }

        /// Requires `self >= other`.
        fn sub_ge(&self, other: &Self) -> Self {
            let mut limbs = Vec::with_capacity(self.limbs.len());
            let mut borrow = 0u128;
            for (i, &limb) in self.limbs.iter().enumerate() {
                let a = u128::from(limb);
                let b = u128::from(other.limbs.get(i).copied().unwrap_or(0)) + borrow;
                if a >= b {
                    limbs.push((a - b) as u64);
                    borrow = 0;
                } else {
                    limbs.push(((1u128 << 64) + a - b) as u64);
                    borrow = 1;
                }
            }
            let mut out = Self { limbs };
            out.trim();
            out
        }

        fn mul(&self, other: &Self) -> Self {
            if self.is_zero() || other.is_zero() {
                return Self::zero();
            }
            let mut limbs = vec![0u64; self.limbs.len() + other.limbs.len()];
            for (i, &a) in self.limbs.iter().enumerate() {
                let mut carry = 0u128;
                let a = u128::from(a);
                for (j, &b) in other.limbs.iter().enumerate() {
                    let prod = a * u128::from(b) + u128::from(limbs[i + j]) + carry;
                    limbs[i + j] = prod as u64;
                    carry = prod >> 64;
                }
                limbs[i + other.limbs.len()] = carry as u64;
            }
            let mut out = Self { limbs };
            out.trim();
            out
        }

        fn shl1_with_bit(&mut self, bit: u64) {
            let mut carry = bit & 1;
            for w in &mut self.limbs {
                let next_carry = *w >> 63;
                *w = (*w << 1) | carry;
                carry = next_carry;
            }
            if carry != 0 {
                self.limbs.push(carry);
            }
        }

        fn shl(&self, shift: usize) -> Self {
            if self.is_zero() || shift == 0 {
                return self.clone();
            }
            let words = shift / 64;
            let bits = shift % 64;
            let mut limbs = vec![0u64; words + self.limbs.len() + usize::from(bits > 0)];
            if bits == 0 {
                limbs[words..words + self.limbs.len()].copy_from_slice(&self.limbs);
            } else {
                let mut carry = 0u64;
                for (i, &w) in self.limbs.iter().enumerate() {
                    limbs[words + i] = (w << bits) | carry;
                    carry = w >> (64 - bits);
                }
                limbs[words + self.limbs.len()] = carry;
            }
            let mut out = Self { limbs };
            out.trim();
            out
        }

        fn shr(&self, shift: usize) -> Self {
            let words = shift / 64;
            if words >= self.limbs.len() {
                return Self::zero();
            }
            let bits = shift % 64;
            let len = self.limbs.len() - words;
            let mut limbs = vec![0u64; len];
            if bits == 0 {
                limbs.copy_from_slice(&self.limbs[words..]);
            } else {
                for i in 0..len {
                    let lo = self.limbs[words + i] >> bits;
                    let hi = self
                        .limbs
                        .get(words + i + 1)
                        .map_or(0, |&w| w << (64 - bits));
                    limbs[i] = lo | hi;
                }
            }
            let mut out = Self { limbs };
            out.trim();
            out
        }

        fn sub_assign_ge(&mut self, other: &Self) {
            let mut borrow = 0u128;
            for (i, limb) in self.limbs.iter_mut().enumerate() {
                let a = u128::from(*limb);
                let b = u128::from(other.limbs.get(i).copied().unwrap_or(0)) + borrow;
                if a >= b {
                    *limb = (a - b) as u64;
                    borrow = 0;
                } else {
                    *limb = ((1u128 << 64) + a - b) as u64;
                    borrow = 1;
                }
            }
            self.trim();
        }

        fn rem(&self, modulus: &Self) -> Self {
            use std::cmp::Ordering;
            if self.cmp_mag(modulus) == Ordering::Less {
                return self.clone();
            }
            let mut r = Self {
                limbs: Vec::with_capacity(modulus.limbs.len() + 1),
            };
            let nbits = self.bit_len();
            for b in (0..nbits).rev() {
                let bit = (self.limbs[b / 64] >> (b % 64)) & 1;
                r.shl1_with_bit(bit);
                if r.cmp_mag(modulus) != Ordering::Less {
                    r.sub_assign_ge(modulus);
                }
            }
            r
        }

        fn mod2(&self) -> usize {
            self.limbs.first().map_or(0, |&w| (w & 1) as usize)
        }
    }

    // --- FHE (DGHV symmetric bit scheme) ---

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum FheOp {
        Add,
        Mul,
        Const,
    }

    impl FheOp {
        const fn as_str(self) -> &'static str {
            match self {
                Self::Add => "add",
                Self::Mul => "mul",
                Self::Const => "const",
            }
        }
    }

    #[derive(Debug, Clone)]
    struct FheGate {
        out: usize,
        op: FheOp,
        ins: Vec<usize>,
        bit: usize,
        span: Span,
    }

    struct FheCircuit {
        decl: String,
        inputs: Vec<String>,
        gates: Vec<FheGate>,
        output: usize,
        wires: usize,
        eta: usize,
        rho: usize,
        graph: Dfg,
    }

    impl FheCircuit {
        fn extract_all(v: &DomainView) -> Result<Vec<Self>, CoreDiagnostic> {
            let mut out = Vec::new();
            for d in v.attributed("fhe") {
                out.push(Self::lower(v, d)?);
            }
            Ok(out)
        }

        fn lower(v: &DomainView, d: &Decl) -> Result<Self, CoreDiagnostic> {
            let mut eta = DEFAULT_FHE_ETA;
            let mut rho = DEFAULT_FHE_RHO;
            let args = d.attr_args("fhe").unwrap_or_default();
            if !args.is_empty() {
                let parsed = if args.len() == 2 {
                    match (args[0].parse::<usize>(), args[1].parse::<usize>()) {
                        (Ok(e), Ok(r)) if e >= 64 && r >= 2 && r < e => Some((e, r)),
                        _ => None,
                    }
                } else {
                    None
                };
                let Some((e, r)) = parsed else {
                    return Err(diagnostic(
                        FHE_DIAG_CODE,
                        d.span,
                        format!(
                            "{}: @[fhe(η, ρ)] needs a secret of η ≥ 64 bits and fresh noise of 2 ≤ ρ < η bits",
                            d.name
                        ),
                    ));
                };
                eta = e;
                rho = r;
            }
            if !is_bool_type(d.result.as_deref()) {
                let res_s = d
                    .result
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                return Err(diagnostic(
                    FHE_DIAG_CODE,
                    d.span,
                    format!("{}: returns {res_s}: an FHE circuit computes a Bool", d.name),
                ));
            }
            let g = Dfg::build(&v.data, d)?;
            let mut wire: BTreeMap<usize, usize> = BTreeMap::new();
            let mut inputs = Vec::new();
            for &p in &g.params {
                let n = &g.nodes[p];
                if !is_bool_type(n.ty.as_ref()) {
                    let ty_s = n.ty.as_ref().map_or_else(String::new, ToString::to_string);
                    return Err(diagnostic(
                        FHE_DIAG_CODE,
                        n.span,
                        format!(
                            "{}: input {} has type {ty_s}; FHE inputs are encrypted Bools",
                            d.name, n.name
                        ),
                    ));
                }
                wire.insert(p, inputs.len());
                inputs.push(n.name.clone());
            }
            let mut wires = inputs.len();
            let mut gates = Vec::new();
            let mut consts: BTreeMap<usize, usize> = BTreeMap::new();
            let add_gate = |op: FheOp,
                            span: Span,
                            ins: Vec<usize>,
                            gates: &mut Vec<FheGate>,
                            wires: &mut usize|
             -> usize {
                let out = *wires;
                *wires += 1;
                gates.push(FheGate {
                    out,
                    op,
                    ins,
                    bit: 0,
                    span,
                });
                out
            };
            let add_const = |bit: usize,
                             span: Span,
                             consts: &mut BTreeMap<usize, usize>,
                             gates: &mut Vec<FheGate>,
                             wires: &mut usize|
             -> usize {
                if let Some(&w) = consts.get(&bit) {
                    return w;
                }
                let out = *wires;
                *wires += 1;
                gates.push(FheGate {
                    out,
                    op: FheOp::Const,
                    ins: Vec::new(),
                    bit,
                    span,
                });
                consts.insert(bit, out);
                out
            };

            for (id, n) in g.nodes.iter().enumerate() {
                if wire.contains_key(&id) {
                    continue;
                }
                let bad = || {
                    diagnostic(
                        FHE_DIAG_CODE,
                        n.span,
                        format!(
                            "{}: {} {} is not a Boolean circuit operation (∧, ∨, =, ≠, if over Bool)",
                            d.name, n.kind, n.op
                        ),
                    )
                };
                let mut args = Vec::with_capacity(n.args.len());
                for &a in &n.args {
                    if !is_bool_type(g.nodes[a].ty.as_ref()) {
                        return Err(bad());
                    }
                    args.push(wire[&a]);
                }
                let w = match n.kind {
                    DfgKind::Const if is_bool_type(n.ty.as_ref()) => {
                        add_const(n.value as usize, n.span, &mut consts, &mut gates, &mut wires)
                    }
                    DfgKind::Prim if args.len() == 2 => match n.op.as_str() {
                        "&&" | "∧" => add_gate(FheOp::Mul, n.span, vec![args[0], args[1]], &mut gates, &mut wires),
                        "≠" | "!=" => add_gate(FheOp::Add, n.span, vec![args[0], args[1]], &mut gates, &mut wires),
                        "=" | "==" | "≡" => {
                            let x = add_gate(FheOp::Add, n.span, vec![args[0], args[1]], &mut gates, &mut wires);
                            let one = add_const(1, n.span, &mut consts, &mut gates, &mut wires);
                            add_gate(FheOp::Add, n.span, vec![x, one], &mut gates, &mut wires)
                        }
                        "||" | "∨" => {
                            let a = add_gate(FheOp::Add, n.span, vec![args[0], args[1]], &mut gates, &mut wires);
                            let m = add_gate(FheOp::Mul, n.span, vec![args[0], args[1]], &mut gates, &mut wires);
                            add_gate(FheOp::Add, n.span, vec![a, m], &mut gates, &mut wires)
                        }
                        _ => return Err(bad()),
                    },
                    DfgKind::Select if args.len() == 3 => {
                        let d1 = add_gate(FheOp::Add, n.span, vec![args[1], args[2]], &mut gates, &mut wires);
                        let m = add_gate(FheOp::Mul, n.span, vec![args[0], d1], &mut gates, &mut wires);
                        add_gate(FheOp::Add, n.span, vec![args[2], m], &mut gates, &mut wires)
                    }
                    _ => return Err(bad()),
                };
                wire.insert(id, w);
            }
            let output = wire[&g.result];
            Ok(Self {
                decl: d.name.clone(),
                inputs,
                gates,
                output,
                wires,
                eta,
                rho,
                graph: g,
            })
        }

        fn plan(&self) -> Result<(Vec<usize>, i64), CoreDiagnostic> {
            let mut bits = vec![0usize; self.wires];
            for b in bits.iter_mut().take(self.inputs.len()) {
                *b = self.rho + 2;
            }
            let mut out = Vec::with_capacity(self.gates.len());
            let mut worst = 0usize;
            for g in &self.gates {
                let b = match g.op {
                    FheOp::Const => self.rho + 2,
                    FheOp::Add => bits[g.ins[0]].max(bits[g.ins[1]]) + 1,
                    FheOp::Mul => bits[g.ins[0]] + bits[g.ins[1]],
                };
                bits[g.out] = b;
                worst = worst.max(b);
                if b > self.eta - 1 {
                    return Err(diagnostic(
                        FHE_DIAG_CODE,
                        g.span,
                        format!(
                            "{}: the noise here reaches 2^{b}; a {}-bit secret decrypts below 2^{}: raise η",
                            self.decl,
                            self.eta,
                            self.eta - 1
                        ),
                    ));
                }
                out.push(b);
            }
            Ok((out, (self.eta - 1) as i64 - worst as i64))
        }

        fn run(&self, inputs: &[usize]) -> Result<usize, DomainError> {
            let (bounds, _) = self.plan()?;
            let mut seed = self.decl.as_bytes().to_vec();
            seed.push(inputs.len() as u8);
            for &b in inputs {
                seed.push(b as u8);
            }
            let mut rng = HashRng::new(&seed);
            let mut p = rng.bits(self.eta);
            p.set_bit(self.eta - 1);
            p.set_bit(0);
            let gamma = self.eta * self.eta / 8;
            let enc = |m: usize, rng: &mut HashRng| -> BigUint {
                let r = rng.bits(self.rho);
                let q = rng.bits(gamma);
                p.mul(&q)
                    .add(&r.shl(1))
                    .add(&BigUint::from_u64(m as u64))
            };
            let half = p.shr(1);
            // Centered residue mod p: if r > p/2, noise is (r - p) which has magnitude (p - r)
            // and parity (r mod 2) ^ (p mod 2) = (r mod 2) ^ 1 since p is odd.
            let noise_mag_and_bit = |ct: &BigUint| -> (BigUint, usize) {
                let r = ct.rem(&p);
                if r.cmp_mag(&half) == std::cmp::Ordering::Greater {
                    let mag = p.sub_ge(&r);
                    (mag, r.mod2() ^ 1)
                } else {
                    let bit = r.mod2();
                    (r, bit)
                }
            };
            let mut cts = vec![BigUint::zero(); self.wires];
            let mut plain = vec![0usize; self.wires];
            for (i, &b) in inputs.iter().enumerate() {
                cts[i] = enc(b, &mut rng);
                plain[i] = b;
            }
            for (k, g) in self.gates.iter().enumerate() {
                match g.op {
                    FheOp::Const => {
                        cts[g.out] = enc(g.bit, &mut rng);
                        plain[g.out] = g.bit;
                    }
                    FheOp::Add => {
                        cts[g.out] = cts[g.ins[0]].add(&cts[g.ins[1]]);
                        plain[g.out] = plain[g.ins[0]] ^ plain[g.ins[1]];
                    }
                    FheOp::Mul => {
                        cts[g.out] = cts[g.ins[0]].mul(&cts[g.ins[1]]);
                        plain[g.out] = plain[g.ins[0]] & plain[g.ins[1]];
                    }
                }
                let (nz_mag, got) = noise_mag_and_bit(&cts[g.out]);
                if nz_mag.bit_len() > bounds[k] {
                    return Err(DomainError::Message(format!(
                        "fhe: {}: wire {} noise has {} bits, static bound {}",
                        self.decl,
                        g.out,
                        nz_mag.bit_len(),
                        bounds[k]
                    )));
                }
                if got != plain[g.out] {
                    return Err(DomainError::Message(format!(
                        "fhe: {}: wire {} decrypts to {got}, plaintext {}",
                        self.decl, g.out, plain[g.out]
                    )));
                }
            }
            Ok(noise_mag_and_bit(&cts[self.output]).1)
        }

        fn validate(&self) -> Result<usize, DomainError> {
            let n = self.inputs.len();
            let vectors = 1u64 << n.min(8);
            let mut bits = vec![0usize; n];
            let mut args = vec![0i64; n];
            for k in 0..vectors {
                for i in 0..n {
                    let x = if n > 8 {
                        k.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    } else {
                        k
                    };
                    bits[i] = ((x >> (i % 64)) & 1) as usize;
                    args[i] = bits[i] as i64;
                }
                let want = self.graph.eval(&args).ok_or_else(|| {
                    DomainError::Message(format!(
                        "fhe: {}: failed to evaluate DFG on {args:?}",
                        self.decl
                    ))
                })?;
                let got = self.run(&bits)?;
                if got as i64 != want {
                    return Err(DomainError::Message(format!(
                        "fhe: {} on {bits:?}: the encrypted circuit computes {got}, the function {want}",
                        self.decl
                    )));
                }
            }
            Ok(vectors as usize)
        }

        fn count_by_kind(&self) -> BTreeMap<String, u64> {
            let mut out = BTreeMap::new();
            for g in &self.gates {
                *out.entry(g.op.as_str().to_string()).or_default() += 1;
            }
            out
        }

        fn depth(&self) -> usize {
            let mut d = vec![0usize; self.wires];
            for g in &self.gates {
                let mut cur = 0;
                for &inp in &g.ins {
                    cur = cur.max(d[inp]);
                }
                if g.op == FheOp::Mul {
                    cur += 1;
                }
                d[g.out] = cur;
            }
            d[self.output]
        }
    }

    // --- MPC (Additive secret sharing + Beaver triples over Z_{2^64}) ---

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum MpcKind {
        Add,
        Sub,
        Scale,
        Mul,
        Const,
    }

    impl MpcKind {
        const fn as_str(self) -> &'static str {
            match self {
                Self::Add => "add",
                Self::Sub => "sub",
                Self::Scale => "scale",
                Self::Mul => "mul",
                Self::Const => "const",
            }
        }
    }

    struct MpcOp {
        out: usize,
        kind: MpcKind,
        ins: Vec<usize>,
        k: u64,
    }

    struct MpcInput {
        name: String,
        owner: usize,
    }

    struct MpcMessage {
        round: usize,
        from: usize,
        to: usize,
        value: usize,
    }

    struct MpcResult {
        output: u64,
        messages: Vec<MpcMessage>,
        triples: usize,
        rounds: usize,
        round: BTreeMap<usize, usize>,
    }

    struct MpcProgram {
        decl: String,
        parties: usize,
        inputs: Vec<MpcInput>,
        ops: Vec<MpcOp>,
        output: usize,
        values: usize,
        graph: Dfg,
    }

    fn eval_mpc_dfg(g: &Dfg, inputs: &[i64]) -> Option<i64> {
        let mut vals = vec![0i64; g.nodes.len()];
        for (i, n) in g.nodes.iter().enumerate() {
            vals[i] = match n.kind {
                DfgKind::Param => {
                    let pos = g.params.iter().position(|&p| p == i)?;
                    *inputs.get(pos)?
                }
                DfgKind::Const => n.value,
                DfgKind::Prim if n.args.len() == 2 => {
                    let (a, b) = (vals[n.args[0]], vals[n.args[1]]);
                    match n.op.as_str() {
                        "+" => a.checked_add(b)?,
                        "-" => a.checked_sub(b)?,
                        "*" => a.checked_mul(b)?,
                        PRIM_ADD_WRAP => a.wrapping_add(b),
                        PRIM_SUB_WRAP => a.wrapping_sub(b),
                        PRIM_MUL_WRAP => a.wrapping_mul(b),
                        _ => return None,
                    }
                }
                _ => return None,
            };
        }
        vals.get(g.result).copied()
    }

    impl MpcProgram {
        fn extract_all(v: &DomainView) -> Result<Vec<Self>, CoreDiagnostic> {
            let mut out = Vec::new();
            for d in v.attributed("mpc") {
                out.push(Self::lower(v, d)?);
            }
            Ok(out)
        }

        fn lower(v: &DomainView, d: &Decl) -> Result<Self, CoreDiagnostic> {
            let args = d.attr_args("mpc").unwrap_or_default();
            let n = args
                .first()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 2)
                .ok_or_else(|| {
                    diagnostic(
                        MPC_DIAG_CODE,
                        d.span,
                        format!("{}: @[mpc(n)] needs n ≥ 2 parties", d.name),
                    )
                })?;
            if !is_int_type(d.result.as_deref()) {
                let res_s = d
                    .result
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                return Err(diagnostic(
                    MPC_DIAG_CODE,
                    d.span,
                    format!("{}: returns {res_s}: a protocol computes an Int", d.name),
                ));
            }
            let g = Dfg::build(&v.data, d)?;
            let mut value: BTreeMap<usize, usize> = BTreeMap::new();
            let mut inputs = Vec::new();
            for (i, &id) in g.params.iter().enumerate() {
                let node = &g.nodes[id];
                if !is_int_type(node.ty.as_ref()) {
                    let ty_s = node.ty.as_ref().map_or_else(String::new, ToString::to_string);
                    return Err(diagnostic(
                        MPC_DIAG_CODE,
                        node.span,
                        format!(
                            "{}: input {} has type {ty_s}; secret inputs are Int",
                            d.name, node.name
                        ),
                    ));
                }
                value.insert(id, inputs.len());
                inputs.push(MpcInput {
                    name: node.name.clone(),
                    owner: i % n,
                });
            }
            let mut values = inputs.len();
            let mut ops = Vec::new();
            let mut consts: BTreeMap<usize, u64> = BTreeMap::new();
            let push_op =
                |kind: MpcKind, ins: Vec<usize>, k: u64, ops: &mut Vec<MpcOp>, values: &mut usize| {
                    let out = *values;
                    *values += 1;
                    ops.push(MpcOp { out, kind, ins, k });
                    out
                };

            for (id, node) in g.nodes.iter().enumerate() {
                if value.contains_key(&id) {
                    continue;
                }
                let bad = || {
                    diagnostic(
                        MPC_DIAG_CODE,
                        node.span,
                        format!(
                            "{}: {} {} is not a protocol operation (+, −, × on Int)",
                            d.name, node.kind, node.op
                        ),
                    )
                };
                if !is_int_type(node.ty.as_ref()) {
                    return Err(bad());
                }
                if node.kind == DfgKind::Const {
                    let k = node.value as u64;
                    consts.insert(id, k);
                    let out = push_op(MpcKind::Const, Vec::new(), k, &mut ops, &mut values);
                    value.insert(id, out);
                    continue;
                }
                if node.kind != DfgKind::Prim || node.args.len() != 2 {
                    return Err(bad());
                }
                let (a, b) = (node.args[0], node.args[1]);
                let out = match node.op.as_str() {
                    "+" | PRIM_ADD_WRAP => {
                        push_op(MpcKind::Add, vec![value[&a], value[&b]], 0, &mut ops, &mut values)
                    }
                    "-" | PRIM_SUB_WRAP => {
                        push_op(MpcKind::Sub, vec![value[&a], value[&b]], 0, &mut ops, &mut values)
                    }
                    "*" | PRIM_MUL_WRAP => {
                        if let Some(&k) = consts.get(&a) {
                            push_op(MpcKind::Scale, vec![value[&b]], k, &mut ops, &mut values)
                        } else if let Some(&k) = consts.get(&b) {
                            push_op(MpcKind::Scale, vec![value[&a]], k, &mut ops, &mut values)
                        } else {
                            push_op(
                                MpcKind::Mul,
                                vec![value[&a], value[&b]],
                                0,
                                &mut ops,
                                &mut values,
                            )
                        }
                    }
                    _ => return Err(bad()),
                };
                value.insert(id, out);
            }
            let output = value[&g.result];
            Ok(Self {
                decl: d.name.clone(),
                parties: n,
                inputs,
                ops,
                output,
                values,
                graph: g,
            })
        }

        fn run(&self, inputs: &[u64]) -> Result<MpcResult, String> {
            if inputs.len() != self.inputs.len() {
                return Err(format!(
                    "mpc: {} takes {} inputs, got {}",
                    self.decl,
                    self.inputs.len(),
                    inputs.len()
                ));
            }
            let mut rng = HashRng::new(self.decl.as_bytes());
            let n = self.parties;
            let share = |v: u64, rng: &mut HashRng| -> Vec<u64> {
                let mut s = vec![0u64; n];
                let mut sum = 0u64;
                for slot in s.iter_mut().skip(1) {
                    *slot = rng.next_u64();
                    sum = sum.wrapping_add(*slot);
                }
                s[0] = v.wrapping_sub(sum);
                s
            };
            let open = |s: &[u64]| -> u64 { s.iter().copied().fold(0u64, u64::wrapping_add) };

            let mut shares = vec![Vec::new(); self.values];
            let mut plain = vec![0u64; self.values];
            let mut ready = vec![0usize; self.values];
            let mut msgs = Vec::new();
            for (i, inp) in self.inputs.iter().enumerate() {
                shares[i] = share(inputs[i], &mut rng);
                plain[i] = inputs[i];
                for q in 0..n {
                    if q != inp.owner {
                        msgs.push(MpcMessage {
                            round: 0,
                            from: inp.owner,
                            to: q,
                            value: i,
                        });
                    }
                }
            }
            let mut triples = 0usize;
            let mut rounds = 0usize;
            let mut round_map = BTreeMap::new();
            let mut used = BTreeSet::new();
            for op in &self.ops {
                let mut out = vec![0u64; n];
                for &inp in &op.ins {
                    ready[op.out] = ready[op.out].max(ready[inp]);
                }
                match op.kind {
                    MpcKind::Const => {
                        out[0] = op.k;
                        plain[op.out] = op.k;
                    }
                    MpcKind::Add => {
                        let (a, b) = (&shares[op.ins[0]], &shares[op.ins[1]]);
                        for q in 0..n {
                            out[q] = a[q].wrapping_add(b[q]);
                        }
                        plain[op.out] = plain[op.ins[0]].wrapping_add(plain[op.ins[1]]);
                    }
                    MpcKind::Sub => {
                        let (a, b) = (&shares[op.ins[0]], &shares[op.ins[1]]);
                        for q in 0..n {
                            out[q] = a[q].wrapping_sub(b[q]);
                        }
                        plain[op.out] = plain[op.ins[0]].wrapping_sub(plain[op.ins[1]]);
                    }
                    MpcKind::Scale => {
                        for q in 0..n {
                            out[q] = op.k.wrapping_mul(shares[op.ins[0]][q]);
                        }
                        plain[op.out] = op.k.wrapping_mul(plain[op.ins[0]]);
                    }
                    MpcKind::Mul => {
                        let (a, b) = (rng.next_u64(), rng.next_u64());
                        let ta = share(a, &mut rng);
                        let tb = share(b, &mut rng);
                        let tc = share(a.wrapping_mul(b), &mut rng);
                        let id = triples;
                        if !used.insert(id) {
                            return Err(format!("mpc: {}: triple {id} used twice", self.decl));
                        }
                        triples += 1;
                        let (x, y) = (&shares[op.ins[0]], &shares[op.ins[1]]);
                        let ds: Vec<u64> = (0..n).map(|q| x[q].wrapping_sub(ta[q])).collect();
                        let es: Vec<u64> = (0..n).map(|q| y[q].wrapping_sub(tb[q])).collect();
                        let round = ready[op.out] + 1;
                        ready[op.out] = round;
                        round_map.insert(op.out, round);
                        rounds = rounds.max(round);
                        for q in 0..n {
                            for o in 0..n {
                                if q != o {
                                    msgs.push(MpcMessage {
                                        round,
                                        from: q,
                                        to: o,
                                        value: op.out,
                                    });
                                }
                            }
                        }
                        let (d, e) = (open(&ds), open(&es));
                        for q in 0..n {
                            out[q] = tc[q]
                                .wrapping_add(d.wrapping_mul(tb[q]))
                                .wrapping_add(e.wrapping_mul(ta[q]));
                        }
                        out[0] = out[0].wrapping_add(d.wrapping_mul(e));
                        plain[op.out] = plain[op.ins[0]].wrapping_mul(plain[op.ins[1]]);
                    }
                }
                shares[op.out] = out;
            }
            rounds += 1;
            let got = open(&shares[self.output]);
            if got != plain[self.output] {
                return Err(format!(
                    "mpc: {}: the output reconstructs to {got}, plaintext {}",
                    self.decl, plain[self.output]
                ));
            }
            Ok(MpcResult {
                output: plain[self.output],
                messages: msgs,
                triples,
                rounds,
                round: round_map,
            })
        }

        fn validate(&self) -> Result<MpcResult, String> {
            let mut last = None;
            let mut checked = 0usize;
            let mut args = vec![0i64; self.inputs.len()];
            let mut inputs = vec![0u64; self.inputs.len()];
            for k in 0..4usize {
                for i in 0..args.len() {
                    args[i] = (7 * k + 3 * i) as i64 - 5;
                    inputs[i] = args[i] as u64;
                }
                let res = self.run(&inputs)?;
                let out_val = res.output;
                last = Some(res);
                let Some(want) = eval_mpc_dfg(&self.graph, &args) else {
                    continue;
                };
                if out_val != want as u64 {
                    return Err(format!(
                        "mpc: {} on {args:?}: the protocol reveals {}, the function returns {want}",
                        self.decl, out_val as i64
                    ));
                }
                checked += 1;
            }
            if checked == 0 {
                return Err(format!(
                    "mpc: {} traps on every sample input; the protocol is unchecked",
                    self.decl
                ));
            }
            Ok(last.unwrap())
        }
    }

    // --- Pass & emitter entry points ---

    fn pass_zk_circuit_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_zk_functions(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let md = c.lower_metadata()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.name.clone())),
                ("result", md),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn zk_single(emit: &str, v: &DomainView) -> Result<(R1cs, Vec<u64>), DomainError> {
        let cs = extract_zk_functions(v)?;
        require_single(emit, "@[zk] function", cs.len())?;
        Ok(cs[0].compile_checked()?)
    }

    fn emit_r1cs(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (r, _) = zk_single("r1cs", v)?;
        Ok(r.to_json_bytes()?)
    }

    fn emit_plonk(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let (r, z) = zk_single("plonk", v)?;
        let plonk = r.to_plonk();
        plonk.satisfied(&plonk.assignment(&z))?;
        Ok(plonk.to_json_bytes()?)
    }

    fn field_strings(xs: &[u64]) -> Vec<String> {
        xs.iter().map(ToString::to_string).collect()
    }

    fn pass_ivc_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = extract_ivc_functions(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let r = c.run_ivc()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(c.name.clone())),
                (
                    "result",
                    cbor_map([
                        ("constraints", CborValue::Uint(r.r1cs.cons.len() as u64)),
                        ("steps", CborValue::Uint(c.steps as u64)),
                        (
                            "final",
                            CborValue::Array(
                                field_strings(&r.final_state)
                                    .into_iter()
                                    .map(CborValue::Text)
                                    .collect(),
                            ),
                        ),
                        ("witness_commitment", CborValue::Text(r.witness.to_hex())),
                        ("error_commitment", CborValue::Text(r.error.to_hex())),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn emit_ivc(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let cs = extract_ivc_functions(v)?;
        require_single("ivc", "@[ivc] function", cs.len())?;
        let r = cs[0].run_ivc()?;
        let init: Vec<String> = cs[0].init.iter().map(ToString::to_string).collect();
        let doc = json!({
            "step": r.r1cs.to_json_value(),
            "state_in": cs[0].step_in,
            "state_out": cs[0].step_out,
            "steps": cs[0].steps,
            "initial": init,
            "final": field_strings(&r.final_state),
            "folded": {
                "u": r.folded.u.to_string(),
                "E": field_strings(&r.folded.e),
                "z": field_strings(&r.folded.z),
                "z_commitment": r.witness.to_hex(),
                "E_commitment": r.error.to_hex(),
            }
        });
        serde_json::to_vec_pretty(&doc).map_err(|e| DomainError::Message(e.to_string()))
    }

    fn pass_fhe_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cs = FheCircuit::extract_all(v)?;
        if cs.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(cs.len());
        for c in &cs {
            let checked = c.validate()?;
            let (_, budget) = c.plan()?;
            let gates_map = CborValue::Map(
                c.count_by_kind()
                    .into_iter()
                    .map(|(k, cnt)| (CborValue::Text(k), CborValue::Uint(cnt)))
                    .collect(),
            );
            record.push(cbor_map([
                ("decl", CborValue::Text(c.decl.clone())),
                (
                    "result",
                    cbor_map([
                        ("gates", gates_map),
                        ("depth", CborValue::Uint(c.depth() as u64)),
                        (
                            "noise_budget_bits",
                            if budget >= 0 {
                                CborValue::Uint(budget as u64)
                            } else {
                                CborValue::NegInt(budget)
                            },
                        ),
                        ("validated_inputs", CborValue::Uint(checked as u64)),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn emit_fhe(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let cs = FheCircuit::extract_all(v)?;
        require_single("fhe", "@[fhe] function", cs.len())?;
        let c = &cs[0];
        c.validate()?;
        let (bounds, budget) = c.plan()?;
        let gates: Vec<JsonValue> = c
            .gates
            .iter()
            .enumerate()
            .map(|(i, g)| {
                if g.op == FheOp::Const {
                    json!({
                        "out": g.out,
                        "op": g.op.as_str(),
                        "noise_bits": bounds[i],
                        "bit": g.bit,
                    })
                } else {
                    json!({
                        "out": g.out,
                        "op": g.op.as_str(),
                        "noise_bits": bounds[i],
                        "in": g.ins,
                    })
                }
            })
            .collect();
        let doc = json!({
            "scheme": "DGHV",
            "function": c.decl,
            "eta": c.eta,
            "rho": c.rho,
            "inputs": c.inputs,
            "gates": gates,
            "output": c.output,
            "noise_budget_bits": budget,
        });
        serde_json::to_vec_pretty(&doc).map_err(|e| DomainError::Message(e.to_string()))
    }

    fn pass_mpc_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = MpcProgram::extract_all(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut record = Vec::with_capacity(ps.len());
        for p in &ps {
            let r = p.validate()?;
            record.push(cbor_map([
                ("decl", CborValue::Text(p.decl.clone())),
                (
                    "result",
                    cbor_map([
                        ("parties", CborValue::Uint(p.parties as u64)),
                        ("operations", CborValue::Uint(p.ops.len() as u64)),
                        ("messages", CborValue::Uint(r.messages.len() as u64)),
                        ("triples", CborValue::Uint(r.triples as u64)),
                        ("rounds", CborValue::Uint(r.rounds as u64)),
                    ]),
                ),
            ]));
        }
        Ok(Some(DomainOutcome::checked(CborValue::Array(record))))
    }

    fn emit_mpc(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let ps = MpcProgram::extract_all(v)?;
        require_single("mpc", "@[mpc] function", ps.len())?;
        let p = &ps[0];
        let r = p.validate()?;
        let inputs: Vec<JsonValue> = p
            .inputs
            .iter()
            .map(|inp| json!({ "Name": inp.name, "Owner": inp.owner }))
            .collect();
        let ops: Vec<JsonValue> = p
            .ops
            .iter()
            .map(|o| {
                let mut m = JsonMap::new();
                m.insert("out".to_string(), json!(o.out));
                m.insert("kind".to_string(), json!(o.kind.as_str()));
                m.insert("in".to_string(), json!(o.ins));
                if matches!(o.kind, MpcKind::Scale | MpcKind::Const) {
                    m.insert("k".to_string(), json!(o.k.to_string()));
                }
                if let Some(&round) = r.round.get(&o.out) {
                    m.insert("round".to_string(), json!(round));
                }
                JsonValue::Object(m)
            })
            .collect();
        let messages: Vec<JsonValue> = r
            .messages
            .iter()
            .map(|msg| {
                json!({
                    "Round": msg.round,
                    "From": msg.from,
                    "To": msg.to,
                    "Value": msg.value,
                })
            })
            .collect();
        let doc = json!({
            "function": p.decl,
            "parties": p.parties,
            "inputs": inputs,
            "ops": ops,
            "output": p.output,
            "rounds": r.rounds,
            "triples": r.triples,
            "messages": messages,
        });
        serde_json::to_vec_pretty(&doc).map_err(|e| DomainError::Message(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use hi_base::Module;
    use hi_hash::{CborValue, Hash};

    use crate::{
        DomainView, PassContext, PassStatus, Relation, check_pass, emit_domain, execute_pass,
    };

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn load_fixture(name: &str) -> (Module, Vec<u8>) {
        let path = repo_root().join("testdata").join(name);
        let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let m = hi_core::elaborate(&src, Hash::bytes(&src))
            .unwrap_or_else(|e| panic!("elaborate {name}: {e}"));
        let _ = hi_kernel::check_and_decode(&m).unwrap_or_else(|e| panic!("kernel {name}: {e}"));
        (m, src)
    }

    fn view_of(m: &Module) -> DomainView {
        let md = hi_kernel::decode_module_data(&m.data).expect("decode");
        DomainView::from_module(md)
    }

    fn cbor_field<'a>(v: &'a CborValue, key: &str) -> Option<&'a CborValue> {
        let CborValue::Map(entries) = v else {
            return None;
        };
        entries.iter().find_map(|(k, val)| match k {
            CborValue::Text(s) if s == key => Some(val),
            _ => None,
        })
    }

    fn assert_rejects(file: &str, pass_name: &str, code: &str, want_at: &str) {
        let (m, src) = load_fixture(file);
        let mut ctx = PassContext::new();
        let err = execute_pass(&mut ctx, pass_name, &m)
            .expect_err(&format!("{pass_name} on {file} should reject"));
        let diag = err
            .diagnostic()
            .unwrap_or_else(|| panic!("{pass_name} on {file} expected diagnostic, got: {err}"));
        assert_eq!(
            diag.code, code,
            "{pass_name} on {file} wrong code: {}",
            diag.message
        );
        let got = std::str::from_utf8(&src[diag.span.lo as usize..diag.span.hi as usize]).unwrap();
        assert_eq!(
            got, want_at,
            "{pass_name} on {file} rejected at {got:?}, want {want_at:?} ({})",
            diag.message
        );
    }

    #[test]
    fn protocol_positive_and_emitter() {
        let (m, _) = load_fixture("dh.hi");
        let mut ctx = PassContext::new();
        for pass_name in [
            "protocol-model-typecheck",
            "dy-adversary-check",
            "ifc-secret-proof",
            "equiv-by-typing",
            "tamarin-proverif-bridge",
            "computational-soundness",
            "protocol-impl-verify",
            "fs-pcs-verify",
        ] {
            let res = execute_pass(&mut ctx, pass_name, &m)
                .unwrap_or_else(|e| panic!("{pass_name} on dh.hi failed: {e}"));
            assert!(
                matches!(res.outcome.status, PassStatus::Checked | PassStatus::Domain),
                "{pass_name} status {:?}",
                res.outcome.status
            );
            if pass_name == "tamarin-proverif-bridge" {
                let art = CborValue::decode_canonical(&res.outcome.artifact).expect("cbor");
                let CborValue::Array(items) = &art else {
                    panic!("expected array");
                };
                let pv = cbor_field(cbor_field(&items[0], "result").unwrap(), "proverif").unwrap();
                let CborValue::Text(pv_text) = pv else {
                    panic!("expected text");
                };
                assert!(
                    pv_text.contains("inj-event(end_run(x)) ==> inj-event(begin_run(x))"),
                    "missing agreement query"
                );
            }
        }
        let pv_bytes = emit_domain("proverif", &view_of(&m)).expect("emit proverif");
        let pv = String::from_utf8(pv_bytes).expect("utf8");
        assert!(pv.contains("free c: channel."));
        assert!(pv.contains("process\n"));
    }

    #[test]
    fn protocol_negative_cases() {
        assert_rejects(
            "protocol_reject.hi",
            "protocol-model-typecheck",
            "domain-protocol",
            "\"n\"",
        );
        assert_rejects(
            "protocol_reject.hi",
            "dy-adversary-check",
            "domain-protocol",
            "End \"ok\" (Name \"pub\") Stop",
        );
        assert_rejects(
            "protocol_reject.hi",
            "ifc-secret-proof",
            "domain-protocol",
            "\"n\"",
        );
        assert_rejects(
            "protocol_reject.hi",
            "equiv-by-typing",
            "domain-protocol",
            "Branch (Send (Name \"yes\") Stop) (Send (Name \"no\") Stop) Stop",
        );
        assert_rejects(
            "protocol_reject.hi",
            "computational-soundness",
            "domain-protocol",
            "\"a\"",
        );
        assert_rejects(
            "protocol_reject.hi",
            "fs-pcs-verify",
            "domain-protocol",
            "Name \"m\"",
        );
        assert_rejects(
            "protocol_reject.hi",
            "protocol-impl-verify",
            "domain-protocol",
            "perform transmit(Name \"bye\")",
        );
        assert_rejects(
            "dh_mitm.hi",
            "dy-adversary-check",
            "domain-protocol",
            "End \"run\" (Exp (Exp (Name \"g\") (Name \"x\")) (Name \"y\")) Stop",
        );
    }

    #[test]
    fn quantum_positive_transforms_and_emitters() {
        let (bell_m, _) = load_fixture("quantum.hi");
        let mut ctx = PassContext::new();
        let grade = execute_pass(&mut ctx, "qft-resource-grade", &bell_m).expect("grade");
        assert_eq!(grade.outcome.status, PassStatus::Domain);
        let bell_fields = grade.outcome.fields.get("bell").expect("bell field");
        assert_eq!(bell_fields["logical_qubits"], 2);
        assert_eq!(bell_fields["clifford_count"], 2);
        assert_eq!(bell_fields["t_count"], 0);
        assert_eq!(bell_fields["bandwidth"], 1);

        let qasm = String::from_utf8(emit_domain("qasm", &view_of(&bell_m)).expect("qasm"))
            .expect("utf8");
        assert!(qasm.contains("OPENQASM 3.0;"));
        assert!(qasm.contains("cx q[0], q[1];"));

        let (qec_m, _) = load_fixture("qec.hi");
        for pass_name in [
            "quantum-linear-check",
            "qec-code-typecheck",
            "distance-proof-check",
            "syndrome-extract-verify",
            "decoder-interface-check",
            "pauli-frame-lower",
            "qubit-lifetime-milp",
            "magic-state-plan",
            "surface-map",
            "qft-resource-grade",
        ] {
            let res = execute_pass(&mut ctx, pass_name, &qec_m)
                .unwrap_or_else(|e| panic!("{pass_name} on qec.hi failed: {e}"));
            assert_ne!(
                res.outcome.status,
                PassStatus::Declined,
                "{pass_name} declined: {}",
                res.outcome.reason
            );
            if matches!(pass_name, "pauli-frame-lower" | "qubit-lifetime-milp") {
                assert_eq!(res.outcome.status, PassStatus::Transformed);
                assert_eq!(res.relation, Some(Relation::KernelReadmitted));
                check_pass(
                    pass_name,
                    res.relation.unwrap(),
                    &qec_m,
                    &res.outcome.module,
                    &res.outcome.artifact,
                    res.certificate.as_ref().unwrap(),
                )
                .expect("cert check");
            }
        }
        for em in ["magic", "surface"] {
            let bytes = emit_domain(em, &view_of(&qec_m)).expect(em);
            let _: serde_json::Value = serde_json::from_slice(&bytes).expect("valid json");
        }

        let (dqc_m, _) = load_fixture("dqc.hi");
        for pass_name in [
            "quantum-linear-check",
            "dqc-partition",
            "epr-schedule",
            "topology-map",
            "telegate-lower",
            "network-program-lower",
            "dqc-verify",
            "bell-protocol-check",
        ] {
            let res = execute_pass(&mut ctx, pass_name, &dqc_m)
                .unwrap_or_else(|e| panic!("{pass_name} on dqc.hi failed: {e}"));
            assert_ne!(
                res.outcome.status,
                PassStatus::Declined,
                "{pass_name} declined: {}",
                res.outcome.reason
            );
            if pass_name == "telegate-lower" {
                assert_eq!(res.outcome.status, PassStatus::Transformed);
                assert_eq!(res.relation, Some(Relation::KernelReadmitted));
            }
        }
        let qnode = emit_domain("qnode", &view_of(&dqc_m)).expect("qnode");
        let _: serde_json::Value = serde_json::from_slice(&qnode).expect("valid qnode json");
    }

    #[test]
    fn quantum_negative_cases() {
        assert_rejects(
            "quantum_dropped.hi",
            "quantum-linear-check",
            "domain-quantum",
            "(1 b : Qubit",
        );
        assert_rejects(
            "qec_anticommuting.hi",
            "qec-code-typecheck",
            "domain-quantum",
            "Z (I Done)",
        );
        assert_rejects(
            "qec_overclaimed.hi",
            "distance-proof-check",
            "domain-quantum",
            "3",
        );
        assert_rejects(
            "qec_overclaimed.hi",
            "syndrome-extract-verify",
            "domain-quantum",
            "3",
        );
        assert_rejects(
            "qec_decoder.hi",
            "decoder-interface-check",
            "domain-quantum",
            "true",
        );
        assert_rejects(
            "dqc_unlinked.hi",
            "bell-protocol-check",
            "domain-quantum",
            "perform entangle(0, 2)",
        );
        assert_rejects(
            "dqc_controlled.hi",
            "dqc-verify",
            "domain-quantum",
            "perform cnot(a, b)",
        );
    }

    #[test]
    fn tee_positive_transforms_and_negative() {
        let (m, _) = load_fixture("enclave.hi");
        let mut ctx = PassContext::new();
        for pass_name in [
            "enclave-partition-check",
            "ifc-boundary-check",
            "attestation-proof-check",
            "declassification-verify",
            "tee-attest-lower",
            "side-channel-tee-check",
            "tee-unify-lower",
            "nested-enclave-check",
        ] {
            let res = execute_pass(&mut ctx, pass_name, &m)
                .unwrap_or_else(|e| panic!("{pass_name} on enclave.hi failed: {e}"));
            assert_ne!(
                res.outcome.status,
                PassStatus::Declined,
                "{pass_name} declined: {}",
                res.outcome.reason
            );
            if matches!(pass_name, "tee-attest-lower" | "tee-unify-lower") {
                assert_eq!(res.outcome.status, PassStatus::Transformed);
                assert_eq!(res.relation, Some(Relation::KernelReadmitted));
            }
            if pass_name == "tee-unify-lower" {
                let v = view_of(&res.outcome.module);
                let labels: Vec<&str> = v
                    .traces
                    .iter()
                    .flat_map(|t| t.events.iter().map(|e| e.label.as_str()))
                    .collect();
                assert!(labels.contains(&"Sgx.egetkey"));
                assert!(labels.contains(&"Sgx.ereport"));
            }
        }

        assert_rejects(
            "enclave_reject.hi",
            "attestation-proof-check",
            "domain-tee",
            "{ component := \"code\", digest := 9 }",
        );
        assert_rejects(
            "enclave_reject.hi",
            "nested-enclave-check",
            "domain-tee",
            "{ parent := \"hw\", child := \"vm\" }",
        );
        assert_rejects(
            "enclave_reject.hi",
            "enclave-partition-check",
            "domain-tee",
            "perform file(x)",
        );
        assert_rejects(
            "enclave_reject.hi",
            "ifc-boundary-check",
            "domain-tee",
            "perform export(k + 1)",
        );
        assert_rejects(
            "enclave_reject.hi",
            "declassification-verify",
            "domain-tee",
            "perform declassify(k + r)",
        );
        assert_rejects(
            "enclave_reject.hi",
            "side-channel-tee-check",
            "domain-tee",
            "k > 0",
        );
    }

    #[test]
    fn zk_ivc_fhe_mpc_positive_and_emitters() {
        let (zk_m, _) = load_fixture("zkfn.hi");
        let mut ctx = PassContext::new();
        let res = execute_pass(&mut ctx, "zk-circuit-lower", &zk_m).expect("zk-circuit-lower");
        assert_eq!(res.outcome.status, PassStatus::Domain);
        let art = CborValue::decode_canonical(&res.outcome.artifact).expect("cbor");
        let CborValue::Array(items) = &art else {
            panic!("expected array");
        };
        assert_eq!(
            cbor_field(cbor_field(&items[0], "result").unwrap(), "Constraints"),
            Some(&CborValue::Uint(3))
        );
        for em in ["r1cs", "plonk"] {
            let bytes = emit_domain(em, &view_of(&zk_m)).expect(em);
            let _: serde_json::Value = serde_json::from_slice(&bytes).expect("valid json");
        }

        let (crypto_m, _) = load_fixture("crypto.hi");
        for pass_name in ["ivc-lower", "fhe-lower", "mpc-lower"] {
            let res = execute_pass(&mut ctx, pass_name, &crypto_m)
                .unwrap_or_else(|e| panic!("{pass_name} failed: {e}"));
            assert_eq!(res.outcome.status, PassStatus::Domain);
        }
        for em in ["ivc", "fhe", "mpc"] {
            let bytes = emit_domain(em, &view_of(&crypto_m)).expect(em);
            let _: serde_json::Value = serde_json::from_slice(&bytes).expect("valid json");
        }
    }

    #[test]
    fn irrelevant_module_declines_all_passes() {
        let (m, _) = load_fixture("answer.hi");
        let mut ctx = PassContext::new();
        for table in super::tables() {
            for spec in table.passes {
                let res = execute_pass(&mut ctx, spec.name, &m)
                    .unwrap_or_else(|e| panic!("{} errored on answer.hi: {e}", spec.name));
                assert_eq!(
                    res.outcome.status,
                    PassStatus::Declined,
                    "{} should decline on answer.hi",
                    spec.name
                );
            }
        }
    }
}
