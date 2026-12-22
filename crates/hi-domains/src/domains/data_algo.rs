//! Data & Algorithms domain family (`codec`, `format`, `fusion`, `grammar`,
//! `online`, `pim`, `poly`, `synth`, `table`).
//!
//! Registers all 9 domain tables (90 passes: 49 Check, 19 Report, 19 Transform,
//! 3 Artifact; plus 3 `--emit` emitters: `litmus`, `parse-trace`, `pim`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Display;
use std::sync::{Arc, OnceLock};

use hi_base::{DetHashMap, DetHashSet, Mult, NodeId, Span, det_map, det_set};
use hi_hash::Hash;
use hi_kernel::ast::{
    ARRAY_GET_UNCHECKED, ARRAY_SET_IN_PLACE, ARRAY_SET_IN_PLACE_UNCHECKED, ARRAY_SET_UNCHECKED,
    Binding, CompOp, CoreDiagnostic, DIV_UNCHECKED, Decl, Formula, LinExpr, LogicOp, MOD_UNCHECKED,
    ModuleData, PRIM_ADD_WRAP, PRIM_MUL_WRAP, PRIM_SUB_WRAP, Pattern, PatternKind, Row, Term,
    TermKind, array_call, builtin_stripped, operation_name, split_label,
};
use hi_presburger::{Constraint as PbConstraint, Problem as PbProblem};
use serde_json::{Value as JsonValue, json};

use crate::domain::{
    DomainClass, DomainEmitterSpec, DomainError, DomainOutcome, DomainPassSpec, DomainTable,
    json_to_cbor, require_single,
};
use crate::laws::{Law, check_laws, instances};
use crate::rewrite::{
    call_fn, fn_ref, fresh_name, generate_decls, replace_label_in_module, rewrite_module,
    union_row,
};
use crate::splice;
use crate::view::{
    DomainView, Value, ValueKind, ValueReader, applied_call, base_name, diagnostic, walk_term,
};

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

fn fmt_go_slice<T: Display>(xs: &[T]) -> String {
    let mut out = String::from("[");
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&x.to_string());
    }
    out.push(']');
    out
}

fn milli(x: f64) -> i64 {
    (x * 1000.0).round() as i64
}

fn json_fields(v: JsonValue) -> BTreeMap<String, JsonValue> {
    match v {
        JsonValue::Object(map) => map.into_iter().collect(),
        _ => BTreeMap::new(),
    }
}

fn outcome_checked(v: JsonValue) -> DomainOutcome {
    DomainOutcome::checked(json_to_cbor(&v))
}

fn outcome_report(artifact: JsonValue, fields: BTreeMap<String, JsonValue>) -> DomainOutcome {
    DomainOutcome::report(json_to_cbor(&artifact), fields)
}

fn outcome_transform(artifact: JsonValue, md: ModuleData) -> DomainOutcome {
    DomainOutcome::transform(json_to_cbor(&artifact), md)
}

fn op_effect(label: &str) -> &str {
    let (eff, _) = split_label(label);
    match eff.find('<') {
        Some(i) => &eff[..i],
        None => eff,
    }
}

fn attr_name(raw: &str) -> &str {
    let s = raw.trim();
    match s.find('(') {
        Some(i) => s[..i].trim(),
        None => s,
    }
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

fn int_con(span: Span) -> Term {
    Term {
        kind: TermKind::Con,
        name: "Int".to_string(),
        span,
        ..Term::default()
    }
}

fn int_lit(n: i64, span: Span) -> Term {
    Term {
        kind: TermKind::Lit,
        name: "int".to_string(),
        text: n.to_string(),
        value: n as u64,
        ty: Some(Box::new(int_con(span))),
        span,
        ..Term::default()
    }
}

fn list_int_term(xs: &[i64], span: Span, ty: Option<Box<Term>>) -> Term {
    let int_t = int_con(span);
    let mut t = Term {
        kind: TermKind::App,
        span,
        ty: ty.clone(),
        args: vec![
            Term {
                kind: TermKind::Var,
                name: "std::list::Nil".to_string(),
                span,
                ..Term::default()
            },
            int_t.clone(),
        ],
        ..Term::default()
    };
    for &x in xs.iter().rev() {
        t = Term {
            kind: TermKind::App,
            span,
            ty: ty.clone(),
            args: vec![
                Term {
                    kind: TermKind::Var,
                    name: "std::list::Cons".to_string(),
                    span,
                    ..Term::default()
                },
                int_t.clone(),
                int_lit(x, span),
                t,
            ],
            ..Term::default()
        };
    }
    t
}

fn call_var(fn_name: &str, span: Span, args: Vec<Term>) -> Term {
    let mut all = Vec::with_capacity(1 + args.len());
    all.push(Term {
        kind: TermKind::Var,
        name: fn_name.to_string(),
        span,
        ..Term::default()
    });
    all.extend(args);
    Term {
        kind: TermKind::App,
        span,
        args: all,
        ..Term::default()
    }
}

fn find_decl<'a>(md: &'a ModuleData, name: &str) -> Option<&'a Decl> {
    md.decls.iter().find(|d| d.name == name)
}

fn is_std(name: &str) -> bool {
    name.starts_with("std::")
}

// ===========================================================================
// 1. CODEC & PERSISTENT DATA STRUCTURES (`codec`)
// ===========================================================================

mod codec_mod {
    use super::*;

    const CODEC_DIAG: &str = "domain-codec";
    const PERSIST_DIAG: &str = "domain-persist";

    const ROUND_TRIP: &[Law] = &[Law {
        name: "round-trip",
        statement: "std::codec::decompress(I,std::codec::compress(I,$1)) = $1",
    }];

    const MONOID_LAWS: &[Law] = &[
        Law {
            name: "associativity",
            statement: "std::persistent::combineLeft(I,$1,$2,$3) = std::persistent::combineRight(I,$1,$2,$3)",
        },
        Law {
            name: "unit",
            statement: "std::persistent::combineUnit(I,$1) = $1",
        },
    ];

    const STORED_CODECS: &[&str] = &["plain", "delta", "rle"];

    fn store_of(codec: &str) -> &'static str {
        match codec {
            "delta" => "std::codec::storeDelta",
            "rle" => "std::codec::storeRle",
            _ => "std::codec::store",
        }
    }

    fn codec_of_store(fn_name: &str) -> Option<&'static str> {
        match fn_name {
            "std::codec::store" => Some("plain"),
            "std::codec::storeDelta" => Some("delta"),
            "std::codec::storeRle" => Some("rle"),
            _ => None,
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Encoded {
        codec: String,
        n: usize,
        values: Vec<i64>,
        runs: Vec<usize>,
        first: i64,
        ref_val: i64,
        width: u32,
        packed: Vec<u64>,
        dict: Vec<i64>,
    }

    fn pack(xs: &[u64], width: u32) -> Vec<u64> {
        if width == 0 {
            return Vec::new();
        }
        let w = width as usize;
        let mut out = vec![0u64; (xs.len() * w).div_ceil(64)];
        for (i, &x) in xs.iter().enumerate() {
            let bit = i * w;
            let word = bit / 64;
            let off = bit % 64;
            out[word] |= x << off;
            if off + w > 64 {
                out[word + 1] |= x >> (64 - off);
            }
        }
        out
    }

    fn unpack(words: &[u64], width: u32, n: usize) -> Vec<u64> {
        let mut out = vec![0u64; n];
        if width == 0 {
            return out;
        }
        let w = width as usize;
        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        for (i, slot) in out.iter_mut().enumerate() {
            let bit = i * w;
            let word = bit / 64;
            let off = bit % 64;
            let mut x = words[word] >> off;
            if off + w > 64 {
                x |= words[word + 1] << (64 - off);
            }
            *slot = x & mask;
        }
        out
    }

    fn width_of(x: u64) -> u32 {
        64 - x.leading_zeros()
    }

    fn encode(codec: &str, vs: &[i64]) -> Result<Encoded, String> {
        let mut e = Encoded {
            codec: codec.to_string(),
            n: vs.len(),
            values: Vec::new(),
            runs: Vec::new(),
            first: 0,
            ref_val: 0,
            width: 0,
            packed: Vec::new(),
            dict: Vec::new(),
        };
        match codec {
            "plain" => e.values = vs.to_vec(),
            "rle" => {
                for &v in vs {
                    if let Some(&last) = e.values.last()
                        && last == v
                    {
                        *e.runs.last_mut().unwrap() += 1;
                    } else {
                        e.values.push(v);
                        e.runs.push(1);
                    }
                }
            }
            "delta" => {
                if !vs.is_empty() {
                    e.first = vs[0];
                    for i in 1..vs.len() {
                        e.values.push(vs[i].wrapping_sub(vs[i - 1]));
                    }
                }
            }
            "for" => {
                if vs.is_empty() {
                    return Ok(e);
                }
                let (mut lo, mut hi) = (vs[0], vs[0]);
                for &v in vs {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                e.ref_val = lo;
                let span = (hi as i128 - lo as i128) as u64;
                e.width = width_of(span);
                let xs: Vec<u64> = vs.iter().map(|&v| (v as i128 - lo as i128) as u64).collect();
                e.packed = pack(&xs, e.width);
            }
            "dict" => {
                let mut seen: BTreeSet<i64> = BTreeSet::new();
                for &v in vs {
                    seen.insert(v);
                }
                e.dict = seen.into_iter().collect();
                let mut code: DetHashMap<i64, u64> = det_map();
                for (i, &v) in e.dict.iter().enumerate() {
                    code.insert(v, i as u64);
                }
                if e.dict.len() > 1 {
                    e.width = width_of((e.dict.len() - 1) as u64);
                }
                let xs: Vec<u64> = vs.iter().map(|v| code[v]).collect();
                e.packed = pack(&xs, e.width);
            }
            _ => return Err(format!("codec: unknown codec {codec:?}")),
        }
        Ok(e)
    }

    impl Encoded {
        fn decode(&self) -> Vec<i64> {
            let mut out = Vec::with_capacity(self.n);
            match self.codec.as_str() {
                "plain" => out.extend_from_slice(&self.values),
                "rle" => {
                    for (&v, &r) in self.values.iter().zip(self.runs.iter()) {
                        for _ in 0..r {
                            out.push(v);
                        }
                    }
                }
                "delta" => {
                    if self.n > 0 {
                        let mut x = self.first;
                        out.push(x);
                        for &d in &self.values {
                            x = x.wrapping_add(d);
                            out.push(x);
                        }
                    }
                }
                "for" => {
                    for x in unpack(&self.packed, self.width, self.n) {
                        out.push(self.ref_val.wrapping_add(x as i64));
                    }
                }
                "dict" => {
                    for x in unpack(&self.packed, self.width, self.n) {
                        out.push(self.dict[x as usize]);
                    }
                }
                _ => {}
            }
            out
        }

        fn size(&self) -> usize {
            16 + 8 * self.values.len()
                + 4 * self.runs.len()
                + 8 * self.packed.len()
                + 8 * self.dict.len()
        }

        fn sum(&self) -> i64 {
            let mut s = 0i64;
            match self.codec.as_str() {
                "plain" => {
                    for &v in &self.values {
                        s = s.wrapping_add(v);
                    }
                }
                "rle" => {
                    for (&v, &r) in self.values.iter().zip(self.runs.iter()) {
                        s = s.wrapping_add(v.wrapping_mul(r as i64));
                    }
                }
                "delta" => {
                    if self.n > 0 {
                        let mut x = self.first;
                        s = x;
                        for &d in &self.values {
                            x = x.wrapping_add(d);
                            s = s.wrapping_add(x);
                        }
                    }
                }
                "for" => {
                    s = (self.n as i64).wrapping_mul(self.ref_val);
                    for x in unpack(&self.packed, self.width, self.n) {
                        s = s.wrapping_add(x as i64);
                    }
                }
                "dict" => {
                    for x in unpack(&self.packed, self.width, self.n) {
                        s = s.wrapping_add(self.dict[x as usize]);
                    }
                }
                _ => {}
            }
            s
        }

        fn filter(&self, bound: i64) -> Vec<bool> {
            let mut out = Vec::with_capacity(self.n);
            match self.codec.as_str() {
                "plain" => {
                    for &v in &self.values {
                        out.push(v < bound);
                    }
                }
                "rle" => {
                    for (&v, &r) in self.values.iter().zip(self.runs.iter()) {
                        for _ in 0..r {
                            out.push(v < bound);
                        }
                    }
                }
                "delta" => {
                    for v in self.decode() {
                        out.push(v < bound);
                    }
                }
                "for" => {
                    for x in unpack(&self.packed, self.width, self.n) {
                        out.push(bound > self.ref_val && x < (bound as i128 - self.ref_val as i128) as u64);
                    }
                }
                "dict" => {
                    let cut = self.dict.partition_point(|&v| v < bound) as u64;
                    for x in unpack(&self.packed, self.width, self.n) {
                        out.push(x < cut);
                    }
                }
                _ => {}
            }
            out
        }
    }

    fn probe_bounds(vs: &[i64]) -> Vec<i64> {
        let mut set = BTreeSet::new();
        for &v in vs {
            set.insert(v);
            if let Some(p) = v.checked_add(1) {
                set.insert(p);
            }
        }
        if let Some(&first) = vs.first() {
            set.insert(first.saturating_sub(1000));
        }
        set.into_iter().collect()
    }

    fn check_codec_laws(codec: &str, vs: &[i64]) -> Result<(), String> {
        let e = encode(codec, vs)?;
        let d = e.decode();
        if d != vs {
            return Err(format!("codec: {codec} does not round-trip"));
        }
        let e2 = encode(codec, &d)?;
        if e2 != e {
            return Err(format!("codec: {codec} encoding is not canonical"));
        }
        let want: i64 = vs.iter().copied().fold(0i64, i64::wrapping_add);
        if e.sum() != want {
            return Err(format!("codec: {codec} encoded sum {} ≠ {want}", e.sum()));
        }
        for bound in probe_bounds(vs) {
            let got = e.filter(bound);
            for (i, &v) in vs.iter().enumerate() {
                if got[i] != (v < bound) {
                    return Err(format!("codec: {codec} encoded predicate < {bound} wrong at {i}"));
                }
            }
        }
        if codec == "delta" && vs.len() > 1 {
            let inner = encode("for", &e.values)?;
            let re = Encoded {
                codec: "delta".to_string(),
                n: e.n,
                first: e.first,
                values: inner.decode(),
                runs: Vec::new(),
                ref_val: 0,
                width: 0,
                packed: Vec::new(),
                dict: Vec::new(),
            };
            if re.decode() != vs {
                return Err("codec: delta∘for does not round-trip".to_string());
            }
        }
        Ok(())
    }

    fn select_codec(vs: &[i64]) -> Result<(String, BTreeMap<String, usize>), String> {
        let mut best = String::new();
        let mut sizes = BTreeMap::new();
        for &name in STORED_CODECS {
            check_codec_laws(name, vs)?;
            let e = encode(name, vs)?;
            let sz = e.size();
            sizes.insert(name.to_string(), sz);
            if best.is_empty() || sz < sizes[&best] {
                best = name.to_string();
            }
        }
        Ok((best, sizes))
    }

    struct Lane {
        word: usize,
        shift: usize,
        spill: usize,
    }

    fn unpack_schedule(width: u32) -> Result<Vec<Lane>, String> {
        let w = width as usize;
        let mut out = Vec::with_capacity(64);
        for i in 0..64usize {
            let bit = i * w;
            let spill = (bit % 64 + w).saturating_sub(64);
            out.push(Lane {
                word: bit / 64,
                shift: bit % 64,
                spill,
            });
        }
        if width == 0 {
            return Ok(out);
        }
        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let xs: Vec<u64> = (0..64u64)
            .map(|i| i.wrapping_mul(2_654_435_761) & mask)
            .collect();
        let words = pack(&xs, width);
        for (i, l) in out.iter().enumerate() {
            let mut x = words[l.word] >> l.shift;
            if l.spill > 0 {
                x |= words[l.word + 1] << (64 - l.shift);
            }
            if (x & mask) != xs[i] {
                return Err(format!("codec: unpack schedule wrong at lane {i}"));
            }
        }
        Ok(out)
    }

    struct Column {
        decl: String,
        span: Span,
        values: Vec<i64>,
    }

    fn columns(v: &DomainView) -> Result<Vec<Column>, CoreDiagnostic> {
        let r = ValueReader::new(v, CODEC_DIAG);
        let mut out = Vec::new();
        for fn_name in [
            "std::codec::store",
            "std::codec::storeDelta",
            "std::codec::storeRle",
        ] {
            for c in v.calls_of(fn_name) {
                let args = c.runtime_args();
                if args.len() != 1 {
                    continue;
                }
                let Some(val) = v.eval(&args[0]) else {
                    continue;
                };
                let xs = r.ints(&val, c.term.span, "a stored column")?;
                out.push(Column {
                    decl: c.decl.name.clone(),
                    span: c.term.span,
                    values: xs,
                });
            }
        }
        Ok(out)
    }

    fn fuzz_inputs(cols: &[Column], cases: usize) -> Vec<Vec<i64>> {
        let mut s = 88172645463325252u64;
        let mut next = || -> u64 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut out = Vec::with_capacity(cases + cols.len());
        for _ in 0..cases {
            let n = (next() % 24) as usize;
            let span = 1i64 << (next() % 20);
            let mut vs = vec![0i64; n];
            for i in 0..n {
                if i > 0 && next() % 3 == 0 {
                    vs[i] = vs[i - 1];
                } else {
                    vs[i] = (next() % span as u64) as i64 - span / 2;
                }
            }
            out.push(vs);
        }
        for c in cols {
            out.push(c.values.clone());
        }
        out
    }

    fn eval_ints(v: &DomainView, t: &Term, what: &str) -> Result<Vec<i64>, CoreDiagnostic> {
        let Some(val) = v.eval(t) else {
            return Err(diagnostic(
                CODEC_DIAG,
                t.span,
                format!("{what} does not evaluate to a constant"),
            ));
        };
        ValueReader::new(v, CODEC_DIAG).ints(&val, t.span, what)
    }

    fn verify_roundtrip(
        v: &DomainView,
        inputs: &[Vec<i64>],
    ) -> Result<BTreeMap<String, u64>, CoreDiagnostic> {
        let mut out = BTreeMap::new();
        for inst in instances(v, "std::codec::Codec") {
            for xs in inputs {
                let enc = call_var(
                    &format!("{}.encode", inst.name),
                    inst.span,
                    vec![list_int_term(xs, inst.span, None)],
                );
                let dec = call_var(&format!("{}.decode", inst.name), inst.span, vec![enc]);
                let got = eval_ints(v, &dec, &format!("decode (encode xs) of {}", inst.name))?;
                if got != *xs {
                    return Err(diagnostic(
                        CODEC_DIAG,
                        inst.span,
                        format!(
                            "codec {} does not round-trip: {} decodes to {}",
                            inst.name,
                            fmt_go_slice(xs),
                            fmt_go_slice(&got)
                        ),
                    ));
                }
            }
            out.insert(inst.name.clone(), inputs.len() as u64);
        }
        Ok(out)
    }

    fn verify_ops(v: &DomainView, c: &Column) -> Result<usize, CoreDiagnostic> {
        let mut checks = 0usize;
        let sum: i64 = c.values.iter().copied().fold(0i64, i64::wrapping_add);
        for &codec in STORED_CODECS {
            let col = call_var(
                store_of(codec),
                c.span,
                vec![list_int_term(&c.values, c.span, None)],
            );
            let got = v.eval(&call_var("std::codec::columnSum", c.span, vec![col.clone()]));
            match got {
                Some(ref val) if val.int == sum => {}
                other => {
                    let s = other.map_or_else(|| "<none>".to_string(), |x| x.to_string());
                    return Err(diagnostic(
                        CODEC_DIAG,
                        c.span,
                        format!("the {codec} column sum is {s}, the values sum to {sum}"),
                    ));
                }
            }
            checks += 1;
            for b in probe_bounds(&c.values) {
                let want = c.values.iter().filter(|&&x| x < b).count() as i64;
                let bound = int_lit(b, c.span);
                let got = v.eval(&call_var(
                    "std::codec::columnCountBelow",
                    c.span,
                    vec![bound, col.clone()],
                ));
                match got {
                    Some(ref val) if val.int == want => {}
                    other => {
                        let s = other.map_or_else(|| "<none>".to_string(), |x| x.to_string());
                        return Err(diagnostic(
                            CODEC_DIAG,
                            c.span,
                            format!(
                                "the {codec} column counts {s} values below {b}, the values have {want}"
                            ),
                        ));
                    }
                }
                checks += 1;
            }
        }
        Ok(checks)
    }

    fn stored_column<'a>(v: &'a DomainView, mut c: &'a Term) -> bool {
        if c.kind == TermKind::Var
            && let Some(d) = v.decl(&c.name)
            && d.params.is_empty()
            && let Some(body) = d.body.as_deref()
        {
            c = body;
        }
        applied_call(c).is_some_and(|(name, _)| codec_of_store(name).is_some())
    }

    fn pushdown(v: &DomainView, outer: &str) -> Result<Option<DomainOutcome>, DomainError> {
        let target = match outer {
            "std::codec::countBelow" => "std::codec::columnCountBelow",
            "std::list::sum" => "std::codec::columnSum",
            _ => return Ok(None),
        };
        let Some(target_decl) = find_decl(&v.data, target) else {
            return Ok(None);
        };
        let target_decl = target_decl.clone();
        let (md, n) = rewrite_module(&v.data, |t| {
            let (name, args) = applied_call(t)?;
            if name != outer || args.is_empty() {
                return None;
            }
            let (inner, cargs) = applied_call(&args[args.len() - 1])?;
            if inner != "std::codec::values" || cargs.len() != 1 || !stored_column(v, &cargs[0]) {
                return None;
            }
            let mut new_args: Vec<Term> = args[..args.len() - 1].to_vec();
            new_args.push(cargs[0].clone());
            Some(call_fn(&target_decl, t.span, new_args))
        });
        if n == 0 {
            return Ok(None);
        }
        Ok(Some(outcome_transform(json!({ "rewritten": n as u64 }), md)))
    }

    // --- Persistent Data Structures ---

    const BITS_PER: u32 = 5;
    const WIDTH: usize = 1 << BITS_PER;
    const MASK: usize = WIDTH - 1;

    #[derive(Debug, Clone)]
    struct VecNode {
        id: usize,
        kids: Vec<Arc<VecNode>>,
        vals: Vec<i64>,
        edit: usize,
        count: usize,
    }

    #[derive(Debug, Clone, Default)]
    struct PVector {
        root: Option<Arc<VecNode>>,
        size: usize,
        shift: u32,
    }

    #[derive(Default)]
    struct VecStats {
        copied: usize,
        next_id: usize,
    }

    impl VecStats {
        fn alloc_id(&mut self) -> usize {
            self.next_id += 1;
            self.next_id
        }

        fn clone_node(&mut self, n: &Arc<VecNode>, edit: usize) -> VecNode {
            if edit != 0 && n.edit == edit {
                (**n).clone()
            } else {
                self.copied += 1;
                VecNode {
                    id: self.alloc_id(),
                    kids: n.kids.clone(),
                    vals: n.vals.clone(),
                    edit,
                    count: n.count,
                }
            }
        }
    }

    impl PVector {
        fn push(&self, x: i64, st: &mut VecStats, edit: usize) -> Self {
            let Some(root) = &self.root else {
                let id = st.alloc_id();
                return Self {
                    root: Some(Arc::new(VecNode {
                        id,
                        kids: Vec::new(),
                        vals: vec![x],
                        edit,
                        count: 1,
                    })),
                    size: 1,
                    shift: 0,
                };
            };
            let mut v = self.clone();
            if v.size == (WIDTH << v.shift) {
                let id = st.alloc_id();
                st.copied += 1;
                v.root = Some(Arc::new(VecNode {
                    id,
                    kids: vec![Arc::clone(root)],
                    vals: Vec::new(),
                    edit,
                    count: v.size,
                }));
                v.shift += BITS_PER;
            }
            let r = v.root.as_ref().unwrap();
            v.root = Some(v.push_at(r, v.shift, x, st, edit));
            v.size += 1;
            v
        }

        fn push_at(
            &self,
            n: &Arc<VecNode>,
            shift: u32,
            x: i64,
            st: &mut VecStats,
            edit: usize,
        ) -> Arc<VecNode> {
            let mut c = st.clone_node(n, edit);
            c.count += 1;
            if shift == 0 {
                c.vals.push(x);
                return Arc::new(c);
            }
            let i = (self.size >> shift) & MASK;
            if i < c.kids.len() {
                c.kids[i] = self.push_at(&c.kids[i], shift - BITS_PER, x, st, edit);
            } else {
                c.kids.push(self.fresh(shift - BITS_PER, x, st, edit));
            }
            Arc::new(c)
        }

        fn fresh(&self, shift: u32, x: i64, st: &mut VecStats, edit: usize) -> Arc<VecNode> {
            st.copied += 1;
            let id = st.alloc_id();
            if shift == 0 {
                Arc::new(VecNode {
                    id,
                    kids: Vec::new(),
                    vals: vec![x],
                    edit,
                    count: 1,
                })
            } else {
                Arc::new(VecNode {
                    id,
                    kids: vec![self.fresh(shift - BITS_PER, x, st, edit)],
                    vals: Vec::new(),
                    edit,
                    count: 1,
                })
            }
        }

        fn assoc(&self, i: i64, x: i64, st: &mut VecStats, edit: usize) -> Result<Self, String> {
            if i < 0 || (i as usize) >= self.size {
                return Err(format!("persist: index {i} out of range {}", self.size));
            }
            let idx = i as usize;
            fn rec(
                n: &Arc<VecNode>,
                shift: u32,
                idx: usize,
                x: i64,
                st: &mut VecStats,
                edit: usize,
            ) -> Arc<VecNode> {
                let mut c = st.clone_node(n, edit);
                if shift == 0 {
                    c.vals[idx & MASK] = x;
                    return Arc::new(c);
                }
                let k = (idx >> shift) & MASK;
                c.kids[k] = rec(&c.kids[k], shift - BITS_PER, idx, x, st, edit);
                Arc::new(c)
            }
            let mut v = self.clone();
            if let Some(root) = &v.root {
                v.root = Some(rec(root, v.shift, idx, x, st, edit));
            }
            Ok(v)
        }

        fn get(&self, i: usize) -> i64 {
            let mut n = self.root.as_ref().unwrap();
            let mut s = self.shift;
            while s > 0 {
                n = &n.kids[(i >> s) & MASK];
                s -= BITS_PER;
            }
            n.vals[i & MASK]
        }

        fn to_vec(&self) -> Vec<i64> {
            (0..self.size).map(|i| self.get(i)).collect()
        }

        fn check_measure(&self) -> Result<(), String> {
            fn rec(n: &VecNode) -> Result<usize, String> {
                let mut sum = n.vals.len();
                for k in &n.kids {
                    sum += rec(k)?;
                }
                if sum != n.count {
                    return Err(format!("persist: node measure {} ≠ {sum}", n.count));
                }
                Ok(sum)
            }
            let Some(root) = &self.root else {
                return Ok(());
            };
            let n = rec(root)?;
            if n != self.size {
                return Err(format!("persist: root measure {n} ≠ size {}", self.size));
            }
            Ok(())
        }
    }

    fn reachable(n: Option<&Arc<VecNode>>, seen: &mut DetHashSet<usize>) {
        let Some(node) = n else { return };
        if !seen.insert(node.id) {
            return;
        }
        for k in &node.kids {
            reachable(Some(k), seen);
        }
    }

    // Finger tree
    #[derive(Clone)]
    struct FtElem {
        leaf: i64,
        node: Vec<FtElem>,
        is_leaf: bool,
        count: usize,
    }

    impl FtElem {
        fn leaf(x: i64) -> Self {
            Self {
                leaf: x,
                node: Vec::new(),
                is_leaf: true,
                count: 1,
            }
        }

        fn node3(a: Self, b: Self, c: Self) -> Self {
            let count = a.count + b.count + c.count;
            Self {
                leaf: 0,
                node: vec![a, b, c],
                is_leaf: false,
                count,
            }
        }
    }

    #[derive(Clone)]
    enum Finger {
        Empty,
        Single(FtElem),
        Deep {
            pre: Vec<FtElem>,
            mid: Box<Finger>,
            suf: Vec<FtElem>,
            count: usize,
        },
    }

    impl Finger {
        fn count(&self) -> usize {
            match self {
                Self::Empty => 0,
                Self::Single(e) => e.count,
                Self::Deep { count, .. } => *count,
            }
        }

        fn cons(self, a: FtElem) -> Self {
            let ac = a.count;
            match self {
                Self::Empty => Self::Single(a),
                Self::Single(s) => {
                    let count = ac + s.count;
                    Self::Deep {
                        pre: vec![a],
                        mid: Box::new(Self::Empty),
                        suf: vec![s],
                        count,
                    }
                }
                Self::Deep {
                    pre,
                    mid,
                    suf,
                    count,
                } => {
                    if pre.len() == 4 {
                        let n = FtElem::node3(pre[1].clone(), pre[2].clone(), pre[3].clone());
                        Self::Deep {
                            pre: vec![a, pre[0].clone()],
                            mid: Box::new(mid.cons(n)),
                            suf,
                            count: count + ac,
                        }
                    } else {
                        let mut new_pre = Vec::with_capacity(pre.len() + 1);
                        new_pre.push(a);
                        new_pre.extend(pre);
                        Self::Deep {
                            pre: new_pre,
                            mid,
                            suf,
                            count: count + ac,
                        }
                    }
                }
            }
        }

        fn snoc(self, a: FtElem) -> Self {
            let ac = a.count;
            match self {
                Self::Empty => Self::Single(a),
                Self::Single(s) => {
                    let count = ac + s.count;
                    Self::Deep {
                        pre: vec![s],
                        mid: Box::new(Self::Empty),
                        suf: vec![a],
                        count,
                    }
                }
                Self::Deep {
                    pre,
                    mid,
                    suf,
                    count,
                } => {
                    if suf.len() == 4 {
                        let n = FtElem::node3(suf[0].clone(), suf[1].clone(), suf[2].clone());
                        Self::Deep {
                            pre,
                            mid: Box::new(mid.snoc(n)),
                            suf: vec![suf[3].clone(), a],
                            count: count + ac,
                        }
                    } else {
                        let mut new_suf = suf;
                        new_suf.push(a);
                        Self::Deep {
                            pre,
                            mid,
                            suf: new_suf,
                            count: count + ac,
                        }
                    }
                }
            }
        }

        fn check(&self, depth: usize) -> Result<usize, String> {
            fn elem(e: &FtElem, d: usize) -> Result<usize, String> {
                if d == 0 {
                    if !e.is_leaf || e.count != 1 {
                        return Err("persist: expected a leaf at depth 0".to_string());
                    }
                    return Ok(1);
                }
                if e.is_leaf || e.node.len() < 2 || e.node.len() > 3 {
                    return Err(format!("persist: node of arity {} at depth {d}", e.node.len()));
                }
                let mut sum = 0;
                for c in &e.node {
                    sum += elem(c, d - 1)?;
                }
                if sum != e.count {
                    return Err(format!("persist: node measure {} ≠ {sum}", e.count));
                }
                Ok(sum)
            }
            match self {
                Self::Empty => Ok(0),
                Self::Single(e) => {
                    let n = elem(e, depth)?;
                    if n != self.count() {
                        return Err("persist: single measure mismatch".to_string());
                    }
                    Ok(n)
                }
                Self::Deep {
                    pre,
                    mid,
                    suf,
                    count,
                } => {
                    let mut sum = 0;
                    for dig in [pre, suf] {
                        if dig.is_empty() || dig.len() > 4 {
                            return Err(format!("persist: digit of {} elements", dig.len()));
                        }
                        for e in dig {
                            sum += elem(e, depth)?;
                        }
                    }
                    sum += mid.check(depth + 1)?;
                    if sum != *count {
                        return Err(format!("persist: tree measure {count} ≠ {sum}"));
                    }
                    Ok(sum)
                }
            }
        }

        fn to_vec(&self, out: &mut Vec<i64>) {
            fn elem(e: &FtElem, out: &mut Vec<i64>) {
                if e.is_leaf {
                    out.push(e.leaf);
                } else {
                    for c in &e.node {
                        elem(c, out);
                    }
                }
            }
            match self {
                Self::Empty => {}
                Self::Single(e) => elem(e, out),
                Self::Deep { pre, mid, suf, .. } => {
                    for e in pre {
                        elem(e, out);
                    }
                    mid.to_vec(out);
                    for e in suf {
                        elem(e, out);
                    }
                }
            }
        }
    }

    struct PersistOp {
        kind: &'static str,
        s: Vec<String>,
        n: Vec<i64>,
        span: Span,
    }

    struct PersistProgram {
        decl: String,
        ops: Vec<PersistOp>,
    }

    fn persist_kind(op: &str) -> Option<&'static str> {
        match op {
            "push" => Some("push"),
            "assoc" => Some("assoc"),
            "snapshot" => Some("snapshot"),
            "beginBatch" => Some("transient"),
            "endBatch" => Some("persistent"),
            "cons" => Some("cons"),
            "snoc" => Some("snoc"),
            "cell" => Some("cell"),
            "mutate" => Some("mutate"),
            "pwrite" => Some("pwrite"),
            "pflush" => Some("pflush"),
            "pfence" => Some("pfence"),
            "complete" => Some("complete"),
            "crash" => Some("crash"),
            _ => None,
        }
    }

    fn extract_persist(v: &DomainView) -> Result<Vec<PersistProgram>, CoreDiagnostic> {
        let mut out = Vec::new();
        for t in v.events(&["Persist"]) {
            let mut g = PersistProgram {
                decl: t.decl.clone(),
                ops: Vec::new(),
            };
            for ev in &t.events {
                let Some(kind) = persist_kind(&ev.op) else {
                    continue;
                };
                let mut op = PersistOp {
                    kind,
                    s: Vec::new(),
                    n: Vec::new(),
                    span: ev.span,
                };
                for a in &ev.values {
                    match a.kind {
                        ValueKind::Str => op.s.push(a.str_val.clone()),
                        ValueKind::Int | ValueKind::Nat => op.n.push(a.int),
                        _ => {
                            if a.ty
                                .as_ref()
                                .is_some_and(|ty| ty.kind == TermKind::Con && ty.name == "Unit")
                            {
                                continue;
                            }
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                ev.span,
                                format!(
                                    "{}: the arguments of {} must be constants, found {a}",
                                    t.decl, ev.op
                                ),
                            ));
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

    struct VectorReport {
        size: usize,
        versions: usize,
        copied: usize,
        updates: usize,
        sharing: usize,
        contents: Vec<i64>,
    }

    impl PersistProgram {
        fn run_vector(&self) -> Result<VectorReport, CoreDiagnostic> {
            let mut v = PVector::default();
            let mut st = VecStats::default();
            let mut edit = 0usize;
            let mut next_edit = 0usize;
            let mut snaps: BTreeMap<String, PVector> = BTreeMap::new();
            let mut expect: BTreeMap<String, Vec<i64>> = BTreeMap::new();
            let mut taken: BTreeMap<String, Span> = BTreeMap::new();
            let mut last = Span::ZERO;
            let mut prev = PVector::default();
            let mut updates = 0usize;

            for op in &self.ops {
                last = op.span;
                match op.kind {
                    "push" => {
                        prev = v.clone();
                        v = v.push(op.n[0], &mut st, edit);
                        updates += 1;
                    }
                    "assoc" => {
                        prev = v.clone();
                        v = v
                            .assoc(op.n[0], op.n[1], &mut st, edit)
                            .map_err(|e| diagnostic(PERSIST_DIAG, op.span, format!("{}: {e}", self.decl)))?;
                        updates += 1;
                    }
                    "snapshot" => {
                        if edit != 0 {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!(
                                    "{}: snapshot {} taken inside a transient batch would alias mutable nodes",
                                    self.decl, op.s[0]
                                ),
                            ));
                        }
                        snaps.insert(op.s[0].clone(), v.clone());
                        expect.insert(op.s[0].clone(), v.to_vec());
                        taken.insert(op.s[0].clone(), op.span);
                    }
                    "transient" => {
                        if edit != 0 {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!("{}: nested transient", self.decl),
                            ));
                        }
                        next_edit += 1;
                        edit = next_edit;
                    }
                    "persistent" => {
                        if edit == 0 {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!("{}: persistent() without transient()", self.decl),
                            ));
                        }
                        edit = 0;
                    }
                    _ => {}
                }
            }
            if edit != 0 {
                return Err(diagnostic(
                    PERSIST_DIAG,
                    last,
                    format!("{}: transient batch never closed", self.decl),
                ));
            }
            for (name, s) in &snaps {
                let got = s.to_vec();
                let want = &expect[name];
                if got.len() != want.len() {
                    return Err(diagnostic(
                        PERSIST_DIAG,
                        taken[name],
                        format!("{}: version {name} changed size", self.decl),
                    ));
                }
                for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                    if g != w {
                        return Err(diagnostic(
                            PERSIST_DIAG,
                            taken[name],
                            format!("{}: version {name} mutated at {i}", self.decl),
                        ));
                    }
                }
                s.check_measure()
                    .map_err(|e| diagnostic(PERSIST_DIAG, taken[name], e))?;
            }
            v.check_measure()
                .map_err(|e| diagnostic(PERSIST_DIAG, last, e))?;

            let mut a = det_set();
            let mut b = det_set();
            reachable(v.root.as_ref(), &mut a);
            reachable(prev.root.as_ref(), &mut b);
            let shared = a.iter().filter(|id| b.contains(*id)).count();
            let sharing = if a.is_empty() {
                0
            } else {
                shared * 1000 / a.len()
            };
            Ok(VectorReport {
                size: v.size,
                versions: snaps.len(),
                copied: st.copied,
                updates,
                sharing,
                contents: v.to_vec(),
            })
        }

        fn run_finger(&self) -> Result<usize, CoreDiagnostic> {
            let mut t = Finger::Empty;
            let mut reference: Vec<i64> = Vec::new();
            let mut steps = 0usize;
            for op in &self.ops {
                match op.kind {
                    "cons" => {
                        t = t.cons(FtElem::leaf(op.n[0]));
                        reference.insert(0, op.n[0]);
                    }
                    "snoc" => {
                        t = t.snoc(FtElem::leaf(op.n[0]));
                        reference.push(op.n[0]);
                    }
                    _ => continue,
                }
                steps += 1;
                t.check(0)
                    .map_err(|e| diagnostic(PERSIST_DIAG, op.span, format!("{}: {e}", self.decl)))?;
                let mut got = Vec::new();
                t.to_vec(&mut got);
                if got.len() != reference.len() {
                    return Err(diagnostic(
                        PERSIST_DIAG,
                        op.span,
                        format!("{}: finger tree lost elements", self.decl),
                    ));
                }
                if got != reference {
                    return Err(diagnostic(
                        PERSIST_DIAG,
                        op.span,
                        format!("{}: finger tree reorders elements", self.decl),
                    ));
                }
            }
            Ok(steps)
        }

        fn check_ghost(&self) -> Result<usize, CoreDiagnostic> {
            let mut owner: DetHashMap<String, String> = det_map();
            let mut n = 0usize;
            for op in &self.ops {
                match op.kind {
                    "cell" => {
                        owner.insert(op.s[0].clone(), op.s[1].clone());
                    }
                    "mutate" => {
                        let Some(o) = owner.get(&op.s[0]) else {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!("{}: mutation of undeclared cell {}", self.decl, op.s[0]),
                            ));
                        };
                        if o != &op.s[1] {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!("{}: {} mutates {} owned by {o}", self.decl, op.s[1], op.s[0]),
                            ));
                        }
                        n += 1;
                    }
                    _ => {}
                }
            }
            Ok(n)
        }

        fn check_durable(&self) -> Result<usize, CoreDiagnostic> {
            let mut written: DetHashSet<i64> = det_set();
            let mut flushed: DetHashSet<i64> = det_set();
            let mut fenced: DetHashSet<i64> = det_set();
            let mut completed = 0usize;
            for op in &self.ops {
                match op.kind {
                    "pwrite" => {
                        written.insert(op.n[0]);
                    }
                    "pflush" => {
                        if !written.contains(&op.n[0]) {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!("{}: flush of unwritten {}", self.decl, op.n[0]),
                            ));
                        }
                        flushed.insert(op.n[0]);
                    }
                    "pfence" => {
                        for &k in &flushed {
                            fenced.insert(k);
                        }
                    }
                    "complete" => {
                        if !fenced.contains(&op.n[0]) {
                            return Err(diagnostic(
                                PERSIST_DIAG,
                                op.span,
                                format!(
                                    "{}: operation {} completes before it is durable",
                                    self.decl, op.n[0]
                                ),
                            ));
                        }
                        completed += 1;
                    }
                    "crash" => {
                        written.clear();
                        flushed.clear();
                        for &k in &fenced {
                            written.insert(k);
                            flushed.insert(k);
                        }
                    }
                    _ => {}
                }
            }
            Ok(completed)
        }
    }

    fn check_caches(v: &DomainView) -> Result<usize, CoreDiagnostic> {
        let raw = v.calls_of("std::persistent::Bin");
        if let Some(first) = raw.first() {
            return Err(diagnostic(
                PERSIST_DIAG,
                first.term.span,
                format!(
                    "{}: a Persistent node built directly caches a measure nothing computed from its children; build it with std::persistent.bin",
                    first.decl.name
                ),
            ));
        }
        let mut n = 0usize;
        for d in &v.data.decls {
            if let Some(body) = d.body.as_deref() {
                walk_term(body, &mut |t| {
                    if let Some((name, _)) = applied_call(t)
                        && (name == "std::persistent::bin" || name == "std::persistent::pinsert")
                    {
                        n += 1;
                    }
                });
            }
        }
        Ok(n)
    }

    // --- Pass functions ---

    fn pass_codec_law_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let insts = check_laws(v, "std::codec::Codec", ROUND_TRIP, CODEC_DIAG)?;
        if insts.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for i in insts {
            rec.insert(i.decl.name.clone(), json!(i.proved));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_roundtrip_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cols = columns(v)?;
        let cases = verify_roundtrip(v, &fuzz_inputs(&cols, 24))?;
        if cases.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_checked(json!(cases))))
    }

    fn pass_compressed_op_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cols = columns(v)?;
        if cols.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(cols.len());
        for c in &cols {
            let n = verify_ops(v, c)?;
            rec.push(json!({ "decl": c.decl, "result": { "checks": n as u64 } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_codec_select(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut record: Vec<JsonValue> = Vec::new();
        let mut failure: Option<CoreDiagnostic> = None;
        let (md, _) = rewrite_module(&v.data, |t| {
            if failure.is_some() {
                return None;
            }
            let (name, args) = applied_call(t)?;
            if name != "std::codec::store" || args.len() != 1 {
                return None;
            }
            let val = v.eval(&args[0])?;
            let xs = match ValueReader::new(v, CODEC_DIAG).ints(&val, t.span, "a stored column") {
                Ok(xs) => xs,
                Err(e) => {
                    failure = Some(e);
                    return None;
                }
            };
            let (best, sizes) = match select_codec(&xs) {
                Ok(res) => res,
                Err(e) => {
                    failure = Some(diagnostic(CODEC_DIAG, t.span, e));
                    return None;
                }
            };
            record.push(json!({ "codec": best, "bytes": sizes }));
            if best == "plain" {
                return None;
            }
            let target_name = store_of(&best);
            let Some(d) = find_decl(&v.data, target_name) else {
                failure = Some(diagnostic(
                    CODEC_DIAG,
                    t.span,
                    format!("the std::codec the module imports has no {target_name}"),
                ));
                return None;
            };
            let mut c = t.clone();
            c.args[0] = fn_ref(d, t.args[0].span);
            Some(c)
        });
        if let Some(e) = failure {
            return Err(e.into());
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_transform(JsonValue::Array(record), md)))
    }

    fn pass_predicate_pushdown_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        pushdown(v, "std::codec::countBelow")
    }

    fn pass_compressed_store_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        pushdown(v, "std::list::sum")
    }

    fn pass_simd_unpack_schedule(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cols = columns(v)?;
        if cols.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(cols.len());
        let mut fields = BTreeMap::new();
        for (i, c) in cols.iter().enumerate() {
            let e = encode("delta", &c.values)
                .map_err(|err| diagnostic(CODEC_DIAG, c.span, err))?;
            let packed = encode("for", &e.values)
                .map_err(|err| diagnostic(CODEC_DIAG, c.span, err))?;
            let lanes = unpack_schedule(packed.width)
                .map_err(|err| diagnostic(CODEC_DIAG, c.span, err))?;
            let r = json!({ "width": packed.width as u64, "lanes": lanes.len() as u64 });
            rec.push(json!({ "decl": c.decl, "result": r }));
            fields.insert(format!("{}#{i}", c.decl), r);
        }
        Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
    }

    fn pass_compressed_layout_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let cols = columns(v)?;
        if cols.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(cols.len());
        let mut fields = BTreeMap::new();
        for (i, c) in cols.iter().enumerate() {
            let (best, sizes) =
                select_codec(&c.values).map_err(|err| diagnostic(CODEC_DIAG, c.span, err))?;
            let mut m = serde_json::Map::new();
            m.insert("best".to_string(), json!(best));
            m.insert("raw_bytes".to_string(), json!((8 * c.values.len()) as u64));
            for (name, sz) in sizes {
                m.insert(format!("{name}_bytes"), json!(sz as u64));
            }
            let r = JsonValue::Object(m);
            rec.push(json!({ "decl": c.decl, "result": r }));
            fields.insert(format!("{}#{i}", c.decl), r);
        }
        Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
    }

    fn pass_measure_index_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let insts = check_laws(v, "std::persistent::Measured", MONOID_LAWS, PERSIST_DIAG)?;
        if insts.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for i in insts {
            rec.insert(i.decl.name.clone(), json!(i.proved));
        }
        let gs = extract_persist(v)?;
        for g in &gs {
            g.run_vector()?;
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_finger_tree_invariant_check(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let nodes = check_caches(v)?;
        let gs = extract_persist(v)?;
        let mut steps = 0usize;
        for g in &gs {
            steps += g.run_finger()?;
        }
        if nodes == 0 && steps == 0 {
            return Ok(None);
        }
        Ok(Some(outcome_checked(json!({
            "cached_nodes": nodes as u64,
            "finger_steps": steps as u64
        }))))
    }

    fn pass_structural_sharing_verify(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = g.run_vector()?;
            rec.push(json!({ "decl": g.decl, "result": { "versions": r.versions as u64 } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_transient_batch_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = g.run_vector()?;
            rec.push(json!({ "decl": g.decl, "result": { "copied": r.copied as u64 } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_ghost_ownership_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let n = g.check_ghost()?;
            rec.push(json!({ "decl": g.decl, "result": { "mutations": n as u64 } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_durable_linearizability_check(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let n = g.check_durable()?;
            rec.push(json!({ "decl": g.decl, "result": { "completed": n as u64 } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_persistent_vector_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            let r = g.run_vector()?;
            let res = json!({
                "size": r.size as u64,
                "branching": 32u64,
                "contents": r.contents
            });
            rec.push(json!({ "decl": g.decl, "result": res }));
            fields.insert(g.decl.clone(), res);
            let span = v.decl(&g.decl).map_or(Span::ZERO, |d| d.span);
            let attr = format!("rrb_vector(size={},branching=32)", r.size);
            crate::splice::attach_attr_if_safe(&mut out, &g.decl, &attr);
            let base = crate::splice::sanitize_ident(&g.decl);
            // Splice concrete 32-way RRB-tree radix indexing helper: `(idx >> shift) & 31`
            let helper_name = format!("__hi_rrb_slot_{base}");
            if !out.decls.iter().any(|d| d.name == helper_name) {
                let int_ty = Term {
                    kind: TermKind::Con,
                    name: "Int".to_string(),
                    span,
                    ..Term::default()
                };
                let shifted = Term {
                    kind: TermKind::Prim,
                    name: ">>".to_string(),
                    args: vec![
                        Term {
                            kind: TermKind::Var,
                            name: "idx".to_string(),
                            ty: Some(Box::new(int_ty.clone())),
                            span,
                            ..Term::default()
                        },
                        Term {
                            kind: TermKind::Var,
                            name: "shift".to_string(),
                            ty: Some(Box::new(int_ty.clone())),
                            span,
                            ..Term::default()
                        },
                    ],
                    ty: Some(Box::new(int_ty.clone())),
                    span,
                    ..Term::default()
                };
                let masked = Term {
                    kind: TermKind::Prim,
                    name: "&".to_string(),
                    args: vec![shifted, crate::splice::int_const_term(31, span)],
                    ty: Some(Box::new(int_ty.clone())),
                    span,
                    ..Term::default()
                };
                out.decls.push(Decl {
                    kind: "fn".to_string(),
                    name: helper_name,
                    modifiers: vec!["total".to_string()],
                    attributes: vec![attr.clone()],
                    params: vec![
                        Binding::new("idx", Mult::Unrestricted, int_ty.clone()),
                        Binding::new("shift", Mult::Unrestricted, int_ty.clone()),
                    ],
                    result: Some(Box::new(int_ty)),
                    body: Some(Box::new(masked)),
                    span,
                    ..Decl::default()
                });
            }
            crate::splice::splice_int_witness(
                &mut out,
                format!("__hi_rrb_size_{base}"),
                r.size as i64,
                vec![attr],
                span,
            );
        }
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&JsonValue::Array(rec)),
            out,
            fields,
        )))
    }

    fn pass_path_copy_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_persist(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            let r = g.run_vector()?;
            let res = json!({
                "copied": r.copied as u64,
                "updates": r.updates as u64,
                "sharing_permille": r.sharing as u64
            });
            rec.push(json!({ "decl": g.decl, "result": res }));
            fields.insert(g.decl.clone(), res);
        }
        Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::codec",
        subject: "std::codec column or Codec instance, or std::persistent Measured instance, Persistent node or Persist operation",
        effects: None,
        passes: &[
            DomainPassSpec { name: "codec-law-check", class: DomainClass::Check, run: pass_codec_law_check },
            DomainPassSpec { name: "compressed-op-verify", class: DomainClass::Check, run: pass_compressed_op_verify },
            DomainPassSpec { name: "predicate-pushdown-lower", class: DomainClass::Transform, run: pass_predicate_pushdown_lower },
            DomainPassSpec { name: "codec-select", class: DomainClass::Transform, run: pass_codec_select },
            DomainPassSpec { name: "simd-unpack-schedule", class: DomainClass::Report, run: pass_simd_unpack_schedule },
            DomainPassSpec { name: "compressed-layout-grade", class: DomainClass::Report, run: pass_compressed_layout_grade },
            DomainPassSpec { name: "roundtrip-verify", class: DomainClass::Check, run: pass_roundtrip_verify },
            DomainPassSpec { name: "compressed-store-lower", class: DomainClass::Transform, run: pass_compressed_store_lower },
            DomainPassSpec { name: "measure-index-check", class: DomainClass::Check, run: pass_measure_index_check },
            DomainPassSpec { name: "finger-tree-invariant-check", class: DomainClass::Check, run: pass_finger_tree_invariant_check },
            DomainPassSpec { name: "structural-sharing-verify", class: DomainClass::Check, run: pass_structural_sharing_verify },
            DomainPassSpec { name: "persistent-vector-lower", class: DomainClass::Transform, run: pass_persistent_vector_lower },
            DomainPassSpec { name: "ghost-ownership-check", class: DomainClass::Check, run: pass_ghost_ownership_check },
            DomainPassSpec { name: "durable-linearizability-check", class: DomainClass::Check, run: pass_durable_linearizability_check },
            DomainPassSpec { name: "path-copy-grade", class: DomainClass::Report, run: pass_path_copy_grade },
            DomainPassSpec { name: "transient-batch-verify", class: DomainClass::Check, run: pass_transient_batch_verify },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 2. FORMAT, CLP(FD) & TERM REWRITING (`format`)
// ===========================================================================

mod format_mod {
    use super::*;

    const FMT_DIAG: &str = "domain-format";
    const CLP_DIAG: &str = "domain-clp";
    const TRS_DIAG: &str = "domain-trs";

    // --- Binary Format ---

    #[derive(Clone)]
    struct Field {
        kind: String,
        name: String,
        magic: i64,
    }

    #[derive(Clone)]
    struct Format {
        decl: String,
        span: Span,
        name: String,
        fields: Vec<Field>,
    }

    struct Example {
        decl: String,
        span: Span,
        format: String,
        bytes: Vec<i64>,
    }

    fn extract_formats(v: &DomainView) -> Result<(Vec<Format>, Vec<Example>), CoreDiagnostic> {
        let r = ValueReader::new(v, FMT_DIAG);
        let mut fs = Vec::new();
        for g in v.globals_of_type("std::grammar::Format") {
            if !g.constant {
                continue;
            }
            fs.push(read_format(r, &g.value, g.decl)?);
        }
        let mut es = Vec::new();
        for g in v.globals_of_type("std::grammar::Example") {
            if !g.constant {
                continue;
            }
            let layout = r.field(&g.value, "layout", g.decl.span)?;
            let bytes = r.field(&g.value, "bytes", g.decl.span)?;
            let bs = r.ints(&bytes, g.decl.span, "an example's bytes")?;
            es.push(Example {
                decl: g.decl.name.clone(),
                span: g.decl.span,
                format: layout.via.clone(),
                bytes: bs,
            });
        }
        Ok((fs, es))
    }

    fn read_format(r: ValueReader<'_>, val: &Value, d: &Decl) -> Result<Format, CoreDiagnostic> {
        let name = r.str_field(val, "formatName", d.span)?;
        let fv = r.field(val, "fields", d.span)?;
        let items = r.list(&fv, d.span, "a format's fields")?;
        let mut fields = Vec::with_capacity(items.len());
        for it in items {
            let kind = it.ctor_base().to_string();
            if it.fields.len() != 1 {
                return Err(diagnostic(
                    FMT_DIAG,
                    d.span,
                    format!("{}: {it} is not a field", d.name),
                ));
            }
            let mut f = Field {
                kind: kind.clone(),
                name: String::new(),
                magic: 0,
            };
            match kind.as_str() {
                "Magic" => f.magic = r.int(&it.fields[0], d.span, "a magic byte")?,
                "U8" | "U16" | "Rest" => f.name = r.str_val(&it.fields[0], d.span, "a field name")?,
                _ => {
                    return Err(diagnostic(
                        FMT_DIAG,
                        d.span,
                        format!("{}: {it} is not a field", d.name),
                    ));
                }
            }
            fields.push(f);
        }
        Ok(Format {
            decl: d.name.clone(),
            span: d.span,
            name,
            fields,
        })
    }

    fn is_ident(s: &str) -> bool {
        if s.is_empty() {
            return false;
        }
        for (i, ch) in s.chars().enumerate() {
            let ok = ch == '_'
                || ch.is_ascii_alphabetic()
                || (i > 0 && ch.is_ascii_digit());
            if !ok {
                return false;
            }
        }
        true
    }

    fn render_list(xs: &[String]) -> String {
        let mut out = "Nil".to_string();
        for x in xs.iter().rev() {
            out = format!("(Cons {x} {out})");
        }
        out
    }

    impl Format {
        fn check(&self) -> Result<(), CoreDiagnostic> {
            let mut seen = det_set();
            for (i, x) in self.fields.iter().enumerate() {
                match x.kind.as_str() {
                    "Magic" => {
                        if !(0..=255).contains(&x.magic) {
                            return Err(diagnostic(
                                FMT_DIAG,
                                self.span,
                                format!("{}: the magic number {} is not a byte", self.decl, x.magic),
                            ));
                        }
                        continue;
                    }
                    "Rest" if i != self.fields.len() - 1 => {
                        return Err(diagnostic(
                            FMT_DIAG,
                            self.span,
                            format!(
                                "{}: {} takes the rest of the input but {} fields follow it",
                                self.decl,
                                x.name,
                                self.fields.len() - 1 - i
                            ),
                        ));
                    }
                    "Rest" => {}
                    _ => {}
                }
                if !is_ident(&x.name) {
                    return Err(diagnostic(
                        FMT_DIAG,
                        self.span,
                        format!("{}: the field name {:?} is not an identifier", self.decl, x.name),
                    ));
                }
                if !seen.insert(x.name.clone()) {
                    return Err(diagnostic(
                        FMT_DIAG,
                        self.span,
                        format!("{}: two fields are named {}", self.decl, x.name),
                    ));
                }
            }
            Ok(())
        }

        fn has_rest(&self) -> bool {
            self.fields.last().is_some_and(|f| f.kind == "Rest")
        }

        fn source(&self) -> String {
            let mut values: Vec<String> = Vec::new();
            let mut n = 0usize;
            fn parse_rec(
                fields: &[Field],
                i: usize,
                input: &str,
                n: &mut usize,
                values: &mut Vec<String>,
            ) -> String {
                if i == fields.len() {
                    return format!("Done {} {input}", render_list(values));
                }
                let mut fresh = |base: &str| -> String {
                    *n += 1;
                    format!("{base}_{}", *n)
                };
                let x = &fields[i];
                match x.kind.as_str() {
                    "Magic" => {
                        let b = fresh("b");
                        let rest = fresh("r");
                        let next = parse_rec(fields, i + 1, &rest, n, values);
                        format!(
                            "(match {input} with\n        | Nil => Fail\n        | Cons {b} {rest} => if {b} = {} then {next} else Fail)",
                            x.magic
                        )
                    }
                    "U8" => {
                        let v = format!("f_{}", x.name);
                        let rest = fresh("r");
                        values.push(format!("(VByte {v})"));
                        let next = parse_rec(fields, i + 1, &rest, n, values);
                        format!(
                            "(match {input} with\n        | Nil => Fail\n        | Cons {v} {rest} => {next})"
                        )
                    }
                    "U16" => {
                        let hi = format!("f_{}_hi", x.name);
                        let lo = format!("f_{}_lo", x.name);
                        let r1 = fresh("r");
                        let r2 = fresh("r");
                        values.push(format!("(VWord {hi} {lo})"));
                        let next = parse_rec(fields, i + 1, &r2, n, values);
                        format!(
                            "(match {input} with\n        | Nil => Fail\n        | Cons {hi} {r1} => (match {r1} with\n          | Nil => Fail\n          | Cons {lo} {r2} => {next}))"
                        )
                    }
                    _ => {
                        values.push(format!("(VBytes {input})"));
                        format!("Done {} Nil", render_list(values))
                    }
                }
            }
            let body = parse_rec(&self.fields, 0, "bs", &mut n, &mut values);
            let mut params = Vec::new();
            let mut printed = Vec::new();
            let mut tail = "rest".to_string();
            for x in &self.fields {
                match x.kind.as_str() {
                    "Magic" => printed.push(x.magic.to_string()),
                    "U8" => {
                        let p = format!("f_{}", x.name);
                        params.push(p.clone());
                        printed.push(p);
                    }
                    "U16" => {
                        let hi = format!("f_{}_hi", x.name);
                        let lo = format!("f_{}_lo", x.name);
                        params.push(hi.clone());
                        params.push(lo.clone());
                        printed.push(hi);
                        printed.push(lo);
                    }
                    "Rest" => tail = format!("f_{}", x.name),
                    _ => {}
                }
            }
            params.push(tail.clone());
            let binders: Vec<String> = params
                .iter()
                .map(|p| {
                    let ty = if p == &tail { "List Int" } else { "Int" };
                    format!("({p} : {ty})")
                })
                .collect();
            let mut print_body = tail;
            for p in printed.iter().rev() {
                print_body = format!("Cons {p} ({print_body})");
            }
            let mut proved = Vec::new();
            for x in &self.fields {
                match x.kind.as_str() {
                    "U8" => proved.push(format!("(VByte f_{})", x.name)),
                    "U16" => proved.push(format!("(VWord f_{}_hi f_{}_lo)", x.name, x.name)),
                    "Rest" => proved.push(format!("(VBytes f_{})", x.name)),
                    _ => {}
                }
            }
            let result = format!(
                "Done {} {}",
                render_list(&proved),
                if self.has_rest() { "Nil" } else { "rest" }
            );
            let name = &self.decl;
            format!(
                "module generated::{name}_format where\n  @[open] import std::grammar\n  @[open] import std::list\n\n  /// The parser of {}, generated from its layout.\n  total fn {name}_parse (bs : List Int) : Parsed (List FValue)\n    = {body}\n\n  /// The printer of {}.\n  total fn {name}_print {} : List Int\n    = {print_body}\n\n  theorem {name}_roundtrip {} : {name}_parse ({name}_print {}) = {result} := by {{ simp }}\n",
                self.name,
                self.name,
                binders.join(" "),
                binders.join(" "),
                params.join(" ")
            )
        }

        fn zero_copy(&self) -> JsonValue {
            let mut words = 0u64;
            for x in &self.fields {
                match x.kind.as_str() {
                    "U8" => words += 1,
                    "U16" => words += 2,
                    _ => {}
                }
            }
            json!({ "rest_shared": self.has_rest(), "words_read": words })
        }
    }

    fn value_term(v: &Value, span: Span) -> Term {
        match v.kind {
            ValueKind::Int | ValueKind::Nat => int_lit(v.int, span),
            ValueKind::Ctor => {
                let mut args = vec![Term {
                    kind: TermKind::Var,
                    name: v.name.clone(),
                    span,
                    ..Term::default()
                }];
                args.extend(v.params.iter().cloned());
                for f in &v.fields {
                    args.push(value_term(f, span));
                }
                if args.len() == 1 {
                    args.pop().unwrap()
                } else {
                    Term {
                        kind: TermKind::App,
                        span,
                        args,
                        ..Term::default()
                    }
                }
            }
            _ => v.term.clone().unwrap_or_default(),
        }
    }

    fn value_list(vs: &[&Value], span: Span) -> Term {
        let unit = Term {
            kind: TermKind::Con,
            name: "Unit".to_string(),
            span,
            ..Term::default()
        };
        let mut t = Term {
            kind: TermKind::App,
            span,
            args: vec![
                Term {
                    kind: TermKind::Var,
                    name: "std::list::Nil".to_string(),
                    span,
                    ..Term::default()
                },
                unit.clone(),
            ],
            ..Term::default()
        };
        for v in vs.iter().rev() {
            t = Term {
                kind: TermKind::App,
                span,
                args: vec![
                    Term {
                        kind: TermKind::Var,
                        name: "std::list::Cons".to_string(),
                        span,
                        ..Term::default()
                    },
                    unit.clone(),
                    value_term(v, span),
                    t,
                ],
                ..Term::default()
            };
        }
        t
    }

    fn parse_result<'a>(
        r: ValueReader<'_>,
        v: &'a Value,
        span: Span,
    ) -> Result<(Vec<&'a Value>, Vec<i64>, bool), CoreDiagnostic> {
        if v.ctor_base() == "Fail" {
            return Ok((Vec::new(), Vec::new(), false));
        }
        if v.ctor_base() != "Done" || v.fields.len() != 2 {
            return Err(diagnostic(FMT_DIAG, span, format!("a parse gave {v}")));
        }
        let vals = r.list(&v.fields[0], span, "parsed fields")?;
        let rest = r.ints(&v.fields[1], span, "the unread input")?;
        Ok((vals, rest, true))
    }

    fn check_inverse(v: &DomainView, e: &Example, f: &Format) -> Result<(), CoreDiagnostic> {
        f.check()?;
        for &b in &e.bytes {
            if !(0..=255).contains(&b) {
                return Err(diagnostic(
                    FMT_DIAG,
                    e.span,
                    format!("{}: {b} is not a byte", e.decl),
                ));
            }
        }
        let r = ValueReader::new(v, FMT_DIAG);
        let fv = Term {
            kind: TermKind::Var,
            name: f.decl.clone(),
            span: e.span,
            ..Term::default()
        };
        let input = list_int_term(&e.bytes, e.span, None);
        let Some(got) = v.eval(&v.apply_term(
            "std::grammar::parseFormat",
            e.span,
            vec![fv.clone(), input],
        )) else {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!("{}: parsing does not evaluate", e.decl),
            ));
        };
        let (vals, rest, accepted) = parse_result(r, &got, e.span)?;
        if !accepted {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!(
                    "{}: {} rejects the example {}",
                    e.decl,
                    f.name,
                    fmt_go_slice(&e.bytes)
                ),
            ));
        }
        let print_call = v.apply_term(
            "std::grammar::printFormat",
            e.span,
            vec![fv.clone(), value_list(&vals, e.span)],
        );
        let Some(printed) = v.eval(&v.apply_term(
            "std::list::append",
            e.span,
            vec![print_call, list_int_term(&rest, e.span, None)],
        )) else {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!("{}: printing does not evaluate", e.decl),
            ));
        };
        let bs = r.ints(&printed, e.span, "printed bytes")?;
        if bs != e.bytes {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!(
                    "{}: printing the parsed fields gives {}, not the input {}",
                    e.decl,
                    fmt_go_slice(&bs),
                    fmt_go_slice(&e.bytes)
                ),
            ));
        }
        let Some(again) = v.eval(&v.apply_term(
            "std::grammar::parseFormat",
            e.span,
            vec![fv, list_int_term(&bs, e.span, None)],
        )) else {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!("{}: re-parsing does not evaluate", e.decl),
            ));
        };
        let (vals2, _, ok2) = parse_result(r, &again, e.span)?;
        let s1 = fmt_go_slice(&vals);
        let s2 = fmt_go_slice(&vals2);
        if !ok2 || s2 != s1 {
            return Err(diagnostic(
                FMT_DIAG,
                e.span,
                format!("{}: parsing the printed fields gives {s2}, not {s1}", e.decl),
            ));
        }
        Ok(())
    }

    // --- CLP(FD) ---

    #[derive(Clone)]
    struct Linear {
        coef: BTreeMap<String, i64>,
        op: &'static str,
        k: i64,
    }

    #[derive(Clone)]
    struct ClpProblem {
        decl: String,
        span: Span,
        lo: BTreeMap<String, i64>,
        hi: BTreeMap<String, i64>,
        vars: Vec<String>,
        cons: Vec<Linear>,
        objective: Option<BTreeMap<String, i64>>,
        budget: usize,
    }

    fn read_coefs(
        r: ValueReader<'_>,
        val: &Value,
        span: Span,
    ) -> Result<BTreeMap<String, i64>, CoreDiagnostic> {
        let items = r.list(val, span, "a linear sum")?;
        let mut out = BTreeMap::new();
        for it in items {
            let c = r.int_field(it, "coeff", span)?;
            let x = r.str_field(it, "var", span)?;
            *out.entry(x).or_insert(0) += c;
        }
        Ok(out)
    }

    fn extract_clp(v: &DomainView) -> Result<Vec<ClpProblem>, CoreDiagnostic> {
        let r = ValueReader::new(v, CLP_DIAG);
        let mut out = Vec::new();
        for t in v.events(&["Solve"]) {
            for ev in &t.events {
                if ev.op != "solve" || ev.values.len() != 1 {
                    continue;
                }
                let p = &ev.values[0];
                let span = ev.span;
                let mut pr = ClpProblem {
                    decl: t.decl.clone(),
                    span,
                    lo: BTreeMap::new(),
                    hi: BTreeMap::new(),
                    vars: Vec::new(),
                    cons: Vec::new(),
                    objective: None,
                    budget: 0,
                };
                let doms_v = r.field(p, "domains", span)?;
                for d in r.list(&doms_v, span, "a problem's domains")? {
                    let name = r.str_field(d, "name", span)?;
                    let lo = r.int_field(d, "lo", span)?;
                    let hi = r.int_field(d, "hi", span)?;
                    if lo > hi {
                        return Err(diagnostic(
                            CLP_DIAG,
                            span,
                            format!("the domain of {name} is the empty interval [{lo}, {hi}]"),
                        ));
                    }
                    if pr.lo.contains_key(&name) {
                        return Err(diagnostic(CLP_DIAG, span, format!("{name} has two domains")));
                    }
                    pr.lo.insert(name.clone(), lo);
                    pr.hi.insert(name.clone(), hi);
                    pr.vars.push(name);
                }
                let cons_v = r.field(p, "constraints", span)?;
                for c in r.list(&cons_v, span, "a problem's constraints")? {
                    match c.ctor_base() {
                        "Linear" if c.fields.len() == 3 => {
                            let coef = read_coefs(r, &c.fields[0], span)?;
                            let k = r.int(&c.fields[2], span, "a constraint's bound")?;
                            match c.fields[1].ctor_base() {
                                "Equal" => pr.cons.push(Linear { coef, op: "=", k }),
                                "AtMost" => pr.cons.push(Linear { coef, op: "<=", k }),
                                "Below" => pr.cons.push(Linear { coef, op: "<=", k: k - 1 }),
                                "Differ" => pr.cons.push(Linear { coef, op: "!=", k }),
                                _ => {
                                    return Err(diagnostic(
                                        CLP_DIAG,
                                        span,
                                        format!("{} is not a relation", c.fields[1]),
                                    ));
                                }
                            }
                        }
                        "AllDifferent" if c.fields.len() == 1 => {
                            let vs = r.strs(&c.fields[0], span, "the variables of AllDifferent")?;
                            for i in 0..vs.len() {
                                for j in (i + 1)..vs.len() {
                                    let mut coef = BTreeMap::new();
                                    coef.insert(vs[i].clone(), 1);
                                    coef.insert(vs[j].clone(), -1);
                                    pr.cons.push(Linear { coef, op: "!=", k: 0 });
                                }
                            }
                        }
                        _ => {
                            return Err(diagnostic(
                                CLP_DIAG,
                                span,
                                format!("{c} is not a constraint"),
                            ));
                        }
                    }
                }
                let obj = r.field(p, "minimize", span)?;
                if obj.ctor_base() == "Cons" {
                    pr.objective = Some(read_coefs(r, &obj, span)?);
                }
                let budget = r.int_field(p, "budget", span)?;
                if budget < 1 {
                    return Err(diagnostic(
                        CLP_DIAG,
                        span,
                        format!("the search budget {budget} admits no search"),
                    ));
                }
                pr.budget = budget as usize;
                for c in &pr.cons {
                    for x in c.coef.keys() {
                        if !pr.lo.contains_key(x) {
                            return Err(diagnostic(CLP_DIAG, span, format!("{x} has no domain")));
                        }
                    }
                }
                if let Some(obj) = &pr.objective {
                    for x in obj.keys() {
                        if !pr.lo.contains_key(x) {
                            return Err(diagnostic(
                                CLP_DIAG,
                                span,
                                format!("the objective's {x} has no domain"),
                            ));
                        }
                    }
                }
                out.push(pr);
            }
        }
        Ok(out)
    }

    fn floor_div(a: i64, b: i64) -> i64 {
        let mut q = a / b;
        if (a % b != 0) && ((a < 0) != (b < 0)) {
            q -= 1;
        }
        q
    }

    fn ceil_div(a: i64, b: i64) -> i64 {
        -floor_div(-a, b)
    }

    #[derive(Clone)]
    struct Doms {
        lo: BTreeMap<String, i64>,
        hi: BTreeMap<String, i64>,
    }

    struct ClpResult {
        assignment: BTreeMap<String, i64>,
        nodes: usize,
        optimal: bool,
    }

    impl ClpProblem {
        fn propagate(cons: &[Linear], d: &mut Doms) -> bool {
            let min_term = |d: &Doms, c: i64, v: &str| -> i64 {
                if c >= 0 { c * d.lo[v] } else { c * d.hi[v] }
            };
            let leq = |d: &mut Doms, coef: &BTreeMap<String, i64>, k: i64| -> (bool, bool) {
                let mut changed = false;
                let mut sum_min = 0i64;
                for (v, &c) in coef {
                    sum_min += min_term(d, c, v);
                }
                if sum_min > k {
                    return (false, false);
                }
                for (v, &c) in coef {
                    if c == 0 {
                        continue;
                    }
                    let rest = k - (sum_min - min_term(d, c, v));
                    if c > 0 {
                        let nb = floor_div(rest, c);
                        if nb < d.hi[v] {
                            d.hi.insert(v.clone(), nb);
                            changed = true;
                        }
                    } else {
                        let nb = ceil_div(rest, c);
                        if nb > d.lo[v] {
                            d.lo.insert(v.clone(), nb);
                            changed = true;
                        }
                    }
                    if d.lo[v] > d.hi[v] {
                        return (false, false);
                    }
                }
                (true, changed)
            };
            loop {
                let mut changed = false;
                for con in cons {
                    match con.op {
                        "<=" => {
                            let (ok, ch) = leq(d, &con.coef, con.k);
                            if !ok {
                                return false;
                            }
                            changed |= ch;
                        }
                        "=" => {
                            let (ok, ch) = leq(d, &con.coef, con.k);
                            if !ok {
                                return false;
                            }
                            let neg: BTreeMap<String, i64> =
                                con.coef.iter().map(|(v, &c)| (v.clone(), -c)).collect();
                            let (ok2, ch2) = leq(d, &neg, -con.k);
                            if !ok2 {
                                return false;
                            }
                            changed |= ch || ch2;
                        }
                        "!=" => {
                            let mut free = String::new();
                            let mut fixed_sum = 0i64;
                            let mut nfree = 0usize;
                            for (v, &c) in &con.coef {
                                if c == 0 {
                                    continue;
                                }
                                if d.lo[v] == d.hi[v] {
                                    fixed_sum += c * d.lo[v];
                                } else {
                                    free = v.clone();
                                    nfree += 1;
                                }
                            }
                            if nfree == 0 && fixed_sum == con.k {
                                return false;
                            }
                            if nfree == 1 {
                                let c = con.coef[&free];
                                if (con.k - fixed_sum) % c == 0 {
                                    let bad = (con.k - fixed_sum) / c;
                                    if bad == d.lo[&free] {
                                        *d.lo.get_mut(&free).unwrap() += 1;
                                        changed = true;
                                    } else if bad == d.hi[&free] {
                                        *d.hi.get_mut(&free).unwrap() -= 1;
                                        changed = true;
                                    }
                                    if d.lo[&free] > d.hi[&free] {
                                        return false;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !changed {
                    return true;
                }
            }
        }

        fn solve(&self) -> Result<ClpResult, CoreDiagnostic> {
            let mut vars = self.vars.clone();
            vars.sort();
            let mut best: Option<BTreeMap<String, i64>> = None;
            let mut best_obj = 0i64;
            let mut nodes = 0usize;
            let mut exhausted = false;

            struct Ctx<'a> {
                pr: &'a ClpProblem,
                vars: &'a [String],
                best: &'a mut Option<BTreeMap<String, i64>>,
                best_obj: &'a mut i64,
                nodes: &'a mut usize,
                exhausted: &'a mut bool,
            }

            fn search(ctx: &mut Ctx<'_>, mut d: Doms, extra: &[Linear]) -> bool {
                *ctx.nodes += 1;
                if *ctx.nodes > ctx.pr.budget {
                    *ctx.exhausted = true;
                    return true;
                }
                let mut all_cons = ctx.pr.cons.clone();
                all_cons.extend_from_slice(extra);
                if !ClpProblem::propagate(&all_cons, &mut d) {
                    return false;
                }
                let mut pick: Option<&str> = None;
                let mut pick_span = 0i64;
                for v in ctx.vars {
                    let span = d.hi[v] - d.lo[v];
                    if span > 0 && (pick.is_none() || span < pick_span) {
                        pick = Some(v.as_str());
                        pick_span = span;
                    }
                }
                let Some(pick) = pick else {
                    let mut sol = BTreeMap::new();
                    for v in ctx.vars {
                        sol.insert(v.clone(), d.lo[v]);
                    }
                    if let Some(obj) = &ctx.pr.objective {
                        let mut val = 0i64;
                        for (v, &c) in obj {
                            val += c * sol[v];
                        }
                        *ctx.best = Some(sol);
                        *ctx.best_obj = val;
                        return false;
                    }
                    *ctx.best = Some(sol);
                    return true;
                };
                let lo = d.lo[pick];
                let hi = d.hi[pick];
                for x in lo..=hi {
                    let mut c = d.clone();
                    c.lo.insert(pick.to_string(), x);
                    c.hi.insert(pick.to_string(), x);
                    let mut ex = extra.to_vec();
                    if let Some(obj) = &ctx.pr.objective
                        && ctx.best.is_some()
                    {
                        ex.push(Linear {
                            coef: obj.clone(),
                            op: "<=",
                            k: *ctx.best_obj - 1,
                        });
                    }
                    if search(ctx, c, &ex) {
                        return true;
                    }
                }
                false
            }

            let mut ctx = Ctx {
                pr: self,
                vars: &vars,
                best: &mut best,
                best_obj: &mut best_obj,
                nodes: &mut nodes,
                exhausted: &mut exhausted,
            };
            search(
                &mut ctx,
                Doms {
                    lo: self.lo.clone(),
                    hi: self.hi.clone(),
                },
                &[],
            );
            let Some(sol) = best else {
                if exhausted {
                    return Err(diagnostic(
                        CLP_DIAG,
                        self.span,
                        format!(
                            "{}: the search budget of {} nodes is exhausted",
                            self.decl, self.budget
                        ),
                    ));
                }
                return Err(diagnostic(
                    CLP_DIAG,
                    self.span,
                    format!("{}: the problem has no solution", self.decl),
                ));
            };
            for c in &self.cons {
                let sum: i64 = c.coef.iter().map(|(v, &k)| k * sol[v]).sum();
                let ok = match c.op {
                    "=" => sum == c.k,
                    "<=" => sum <= c.k,
                    "!=" => sum != c.k,
                    _ => false,
                };
                if !ok {
                    return Err(diagnostic(
                        CLP_DIAG,
                        self.span,
                        format!("{}: the solution violates a constraint", self.decl),
                    ));
                }
            }
            Ok(ClpResult {
                assignment: sol,
                nodes,
                optimal: self.objective.is_some() && !exhausted,
            })
        }
    }

    // --- Term Rewriting Systems (TRS) ---

    #[derive(Clone, PartialEq, Eq)]
    struct TrsTerm {
        fn_name: String,
        args: Vec<TrsTerm>,
        is_var: bool,
    }

    impl Display for TrsTerm {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.is_var || self.args.is_empty() {
                f.write_str(&self.fn_name)
            } else {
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
    }

    #[derive(Clone)]
    struct TrsRule {
        l: TrsTerm,
        r: TrsTerm,
        span: Span,
        from: String,
    }

    struct TrsSystem {
        decl: String,
        span: Span,
        rules: Vec<TrsRule>,
    }

    fn trs_subst(t: &TrsTerm, x: &str, by: &TrsTerm) -> TrsTerm {
        if t.is_var {
            if t.fn_name == x {
                return by.clone();
            }
            return t.clone();
        }
        TrsTerm {
            fn_name: t.fn_name.clone(),
            args: t.args.iter().map(|a| trs_subst(a, x, by)).collect(),
            is_var: false,
        }
    }

    fn trs_pattern(
        p: &Pattern,
        vars: &DetHashSet<String>,
    ) -> Result<(TrsTerm, DetHashSet<String>), String> {
        let mut inner = vars.clone();
        fn conv(p: &Pattern, inner: &mut DetHashSet<String>) -> Result<TrsTerm, String> {
            match p.kind {
                PatternKind::Var => {
                    inner.insert(p.name.clone());
                    Ok(TrsTerm {
                        fn_name: p.name.clone(),
                        args: Vec::new(),
                        is_var: true,
                    })
                }
                PatternKind::Ctor => {
                    let start = p.implicit.min(p.args.len());
                    let mut args = Vec::new();
                    for a in &p.args[start..] {
                        args.push(conv(a, inner)?);
                    }
                    Ok(TrsTerm {
                        fn_name: base_name(&p.name).to_string(),
                        args,
                        is_var: false,
                    })
                }
                PatternKind::Literal => Ok(TrsTerm {
                    fn_name: p.lit.clone(),
                    args: Vec::new(),
                    is_var: false,
                }),
                _ => Err(
                    "a wildcard pattern is not a rewrite rule's left side (name the variable)"
                        .to_string(),
                ),
            }
        }
        let t = conv(p, &mut inner)?;
        Ok((t, inner))
    }

    fn trs_first(t: &Term, vars: &DetHashSet<String>) -> Result<TrsTerm, String> {
        match t.kind {
            TermKind::Var => {
                if vars.contains(&t.name) {
                    Ok(TrsTerm {
                        fn_name: t.name.clone(),
                        args: Vec::new(),
                        is_var: true,
                    })
                } else {
                    Ok(TrsTerm {
                        fn_name: base_name(&t.name).to_string(),
                        args: Vec::new(),
                        is_var: false,
                    })
                }
            }
            TermKind::Lit => Ok(TrsTerm {
                fn_name: t.text.clone(),
                args: Vec::new(),
                is_var: false,
            }),
            TermKind::App => {
                if let Some((head, rargs)) = applied_call(t)
                    && !vars.contains(head)
                {
                    let mut args = Vec::with_capacity(rargs.len());
                    for a in rargs {
                        args.push(trs_first(a, vars)?);
                    }
                    return Ok(TrsTerm {
                        fn_name: base_name(head).to_string(),
                        args,
                        is_var: false,
                    });
                }
                Err(format!("the right side {} is not a first-order term", t.kind))
            }
            _ => Err(format!("the right side {} is not a first-order term", t.kind)),
        }
    }

    fn trs_rules(
        s: &mut TrsSystem,
        d: &Decl,
        lhs: &TrsTerm,
        body: &Term,
        vars: &DetHashSet<String>,
    ) -> Result<(), CoreDiagnostic> {
        if body.kind == TermKind::Match
            && body.args.len() == 1
            && body.args[0].kind == TermKind::Var
            && vars.contains(&body.args[0].name)
        {
            let x = &body.args[0].name;
            for c in &body.cases {
                let Some(pat_ast) = c.pattern.as_ref() else {
                    continue;
                };
                let (pat, inner) = trs_pattern(pat_ast, vars)
                    .map_err(|e| diagnostic(TRS_DIAG, c.span, format!("{}: {e}", d.name)))?;
                if let Some(cb) = c.body.as_deref() {
                    trs_rules(s, d, &trs_subst(lhs, x, &pat), cb, &inner)?;
                }
            }
            return Ok(());
        }
        let rhs = trs_first(body, vars)
            .map_err(|e| diagnostic(TRS_DIAG, body.span, format!("{}: {e}", d.name)))?;
        s.rules.push(TrsRule {
            l: lhs.clone(),
            r: rhs,
            span: body.span,
            from: d.name.clone(),
        });
        Ok(())
    }

    fn trs_parse_goal_term(s: &str, vars: &DetHashSet<String>) -> Option<TrsTerm> {
        fn parse<'a>(mut s: &'a str, vars: &DetHashSet<String>) -> Option<(TrsTerm, &'a str)> {
            s = s.trim_start();
            let end = s
                .find(|c: char| !c.is_alphanumeric() && c != '_' && c != ':' && c != '\'' && c != '$')
                .unwrap_or(s.len());
            if end == 0 {
                return None;
            }
            let raw = &s[..end];
            let mut rest = s[end..].trim_start();
            if let Some(after_open) = rest.strip_prefix('(') {
                let mut args = Vec::new();
                rest = after_open.trim_start();
                if let Some(after_close) = rest.strip_prefix(')') {
                    return Some((
                        TrsTerm {
                            fn_name: base_name(raw).to_string(),
                            args,
                            is_var: false,
                        },
                        after_close,
                    ));
                }
                loop {
                    let (a, next) = parse(rest, vars)?;
                    args.push(a);
                    rest = next.trim_start();
                    if let Some(after_comma) = rest.strip_prefix(',') {
                        rest = after_comma;
                    } else {
                        let after_close = rest.strip_prefix(')')?;
                        return Some((
                            TrsTerm {
                                fn_name: base_name(raw).to_string(),
                                args,
                                is_var: false,
                            },
                            after_close,
                        ));
                    }
                }
            }
            if vars.contains(raw) {
                Some((
                    TrsTerm {
                        fn_name: raw.to_string(),
                        args: Vec::new(),
                        is_var: true,
                    },
                    rest,
                ))
            } else {
                Some((
                    TrsTerm {
                        fn_name: base_name(raw).to_string(),
                        args: Vec::new(),
                        is_var: false,
                    },
                    rest,
                ))
            }
        }
        let (t, rem) = parse(s, vars)?;
        rem.trim().is_empty().then_some(t)
    }

    fn extract_trs(v: &DomainView) -> Result<Vec<TrsSystem>, CoreDiagnostic> {
        let mut s = TrsSystem {
            decl: String::new(),
            span: Span::ZERO,
            rules: Vec::new(),
        };
        let mut fns = det_set();
        for d in &v.data.decls {
            if d.kind == "fn" && d.has_attr("rewrite") {
                fns.insert(d.name.clone());
            }
        }
        for d in &v.data.decls {
            if !fns.contains(&d.name) {
                continue;
            }
            if s.decl.is_empty() {
                s.decl = d.name.clone();
                s.span = d.span;
            }
            let mut lhs = TrsTerm {
                fn_name: base_name(&d.name).to_string(),
                args: Vec::new(),
                is_var: false,
            };
            let mut vars = det_set();
            for p in &d.params {
                if p.mult == Mult::Erased {
                    continue;
                }
                lhs.args.push(TrsTerm {
                    fn_name: p.name.clone(),
                    args: Vec::new(),
                    is_var: true,
                });
                vars.insert(p.name.clone());
            }
            if let Some(body) = d.body.as_deref() {
                trs_rules(&mut s, d, &lhs, body, &vars)?;
            }
        }
        for d in &v.data.decls {
            if d.kind != "theorem" || d.name.contains("::") {
                continue;
            }
            let mut vars = det_set();
            for p in &d.params {
                vars.insert(p.name.clone());
            }
            if let (Some(lhs_t), Some(rhs_t)) = (d.law_lhs.as_deref(), d.law_rhs.as_deref()) {
                let Ok(l) = trs_first(lhs_t, &vars) else {
                    continue;
                };
                if !fns.contains(&l.fn_name) {
                    continue;
                }
                let r = trs_first(rhs_t, &vars)
                    .map_err(|e| diagnostic(TRS_DIAG, d.span, format!("{}: {e}", d.name)))?;
                s.rules.push(TrsRule {
                    l,
                    r,
                    span: d.span,
                    from: d.name.clone(),
                });
            } else if d.has_attr("law")
                && let Some(proof) = d.proof.as_deref()
                && let Some((ls, rs)) = proof.goal.split_once('=')
                && let Some(l) = trs_parse_goal_term(ls, &vars)
                && fns.contains(&l.fn_name)
            {
                let Some(r) = trs_parse_goal_term(rs, &vars) else {
                    return Err(diagnostic(
                        TRS_DIAG,
                        d.span,
                        format!("{}: the right side {} is not a first-order term", d.name, rs.trim()),
                    ));
                };
                s.rules.push(TrsRule {
                    l,
                    r,
                    span: d.span,
                    from: d.name.clone(),
                });
            }
        }
        if s.rules.is_empty() {
            Ok(Vec::new())
        } else {
            Ok(vec![s])
        }
    }

    fn trs_occurs(v: &str, t: &TrsTerm) -> bool {
        if t.is_var {
            t.fn_name == v
        } else {
            t.args.iter().any(|a| trs_occurs(v, a))
        }
    }

    fn trs_lpo(s: &TrsTerm, t: &TrsTerm, prec: &DetHashMap<String, usize>) -> bool {
        if s.is_var {
            return false;
        }
        if t.is_var {
            return trs_occurs(&t.fn_name, s) && s != t;
        }
        if s.args.iter().any(|si| si == t || trs_lpo(si, t, prec)) {
            return true;
        }
        let all_below = || t.args.iter().all(|ti| trs_lpo(s, ti, prec));
        if s.fn_name != t.fn_name {
            return prec.get(&s.fn_name).copied().unwrap_or(0)
                > prec.get(&t.fn_name).copied().unwrap_or(0)
                && all_below();
        }
        if s.args.len() != t.args.len() {
            return false;
        }
        for (sa, ta) in s.args.iter().zip(t.args.iter()) {
            if sa == ta {
                continue;
            }
            return trs_lpo(sa, ta, prec) && all_below();
        }
        false
    }

    fn trs_symbols(t: &TrsTerm, out: &mut BTreeSet<String>) {
        if t.is_var {
            return;
        }
        out.insert(t.fn_name.clone());
        for a in &t.args {
            trs_symbols(a, out);
        }
    }

    type TrsSubst = DetHashMap<String, TrsTerm>;

    fn trs_apply(t: &TrsTerm, s: &TrsSubst) -> TrsTerm {
        if t.is_var {
            if let Some(r) = s.get(&t.fn_name) {
                return trs_apply(r, s);
            }
            return t.clone();
        }
        TrsTerm {
            fn_name: t.fn_name.clone(),
            args: t.args.iter().map(|a| trs_apply(a, s)).collect(),
            is_var: false,
        }
    }

    fn trs_unify(a: &TrsTerm, b: &TrsTerm, s: &mut TrsSubst) -> bool {
        let a = trs_apply(a, s);
        let b = trs_apply(b, s);
        if a.is_var {
            if b.is_var && a.fn_name == b.fn_name {
                return true;
            }
            if trs_occurs(&a.fn_name, &b) {
                return false;
            }
            s.insert(a.fn_name, b);
            return true;
        }
        if b.is_var {
            return trs_unify(&b, &a, s);
        }
        if a.fn_name != b.fn_name || a.args.len() != b.args.len() {
            return false;
        }
        for (x, y) in a.args.iter().zip(b.args.iter()) {
            if !trs_unify(x, y, s) {
                return false;
            }
        }
        true
    }

    fn trs_match(pat: &TrsTerm, t: &TrsTerm, s: &mut TrsSubst) -> bool {
        if pat.is_var {
            if let Some(b) = s.get(&pat.fn_name) {
                return b == t;
            }
            s.insert(pat.fn_name.clone(), t.clone());
            return true;
        }
        if t.is_var || pat.fn_name != t.fn_name || pat.args.len() != t.args.len() {
            return false;
        }
        for (p, a) in pat.args.iter().zip(t.args.iter()) {
            if !trs_match(p, a, s) {
                return false;
            }
        }
        true
    }

    fn trs_rename(t: &TrsTerm, suffix: &str) -> TrsTerm {
        if t.is_var {
            return TrsTerm {
                fn_name: format!("{}{suffix}", t.fn_name),
                args: Vec::new(),
                is_var: true,
            };
        }
        TrsTerm {
            fn_name: t.fn_name.clone(),
            args: t.args.iter().map(|a| trs_rename(a, suffix)).collect(),
            is_var: false,
        }
    }

    impl TrsSystem {
        fn termination(&self) -> Result<Vec<String>, CoreDiagnostic> {
            let mut set = BTreeSet::new();
            for r in &self.rules {
                trs_symbols(&r.l, &mut set);
                trs_symbols(&r.r, &mut set);
            }
            let syms: Vec<String> = set.into_iter().collect();
            if syms.len() > 7 {
                return Err(diagnostic(
                    TRS_DIAG,
                    self.span,
                    format!(
                        "{}: the precedence search is limited to 7 symbols, the system has {}",
                        self.decl,
                        syms.len()
                    ),
                ));
            }
            let mut perm = syms;
            let mut found: Option<Vec<String>> = None;
            fn rec(
                k: usize,
                perm: &mut [String],
                rules: &[TrsRule],
                found: &mut Option<Vec<String>>,
            ) -> bool {
                if k == perm.len() {
                    let mut prec = det_map();
                    for (i, f) in perm.iter().enumerate() {
                        prec.insert(f.clone(), i);
                    }
                    if rules.iter().all(|r| trs_lpo(&r.l, &r.r, &prec)) {
                        *found = Some(perm.to_vec());
                        return true;
                    }
                    return false;
                }
                for i in k..perm.len() {
                    perm.swap(k, i);
                    if rec(k + 1, perm, rules, found) {
                        return true;
                    }
                    perm.swap(k, i);
                }
                false
            }
            if !rec(0, &mut perm, &self.rules, &mut found) {
                if self.decl.is_empty() {
                    return Err(diagnostic(
                        TRS_DIAG,
                        self.span,
                        "no precedence orients the rule",
                    ));
                }
                return Err(diagnostic(
                    TRS_DIAG,
                    self.blame(),
                    format!(
                        "{}: no lexicographic path order orients every rule, so termination is not proved",
                        self.decl
                    ),
                ));
            }
            let mut out = found.unwrap();
            out.reverse();
            Ok(out)
        }

        fn blame(&self) -> Span {
            for r in &self.rules {
                let mut set = BTreeSet::new();
                trs_symbols(&r.l, &mut set);
                trs_symbols(&r.r, &mut set);
                if set.len() <= 7 {
                    let single = TrsSystem {
                        decl: String::new(),
                        span: r.span,
                        rules: vec![r.clone()],
                    };
                    if single.termination().is_err() {
                        return r.span;
                    }
                }
            }
            self.rules.last().map_or(self.span, |r| r.span)
        }

        fn normalize(&self, t: &TrsTerm) -> Result<TrsTerm, String> {
            let mut steps = 0usize;
            fn norm(s: &TrsSystem, t: &TrsTerm, steps: &mut usize) -> Result<TrsTerm, String> {
                if t.is_var {
                    return Ok(t.clone());
                }
                let mut args = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    args.push(norm(s, a, steps)?);
                }
                let c = TrsTerm {
                    fn_name: t.fn_name.clone(),
                    args,
                    is_var: false,
                };
                for r in &s.rules {
                    let mut sb = det_map();
                    if trs_match(&r.l, &c, &mut sb) {
                        *steps += 1;
                        if *steps > 10_000 {
                            return Err(format!(
                                "trs: {}: normalization exceeded 10000 steps",
                                s.decl
                            ));
                        }
                        return norm(s, &trs_apply(&r.r, &sb), steps);
                    }
                }
                Ok(c)
            }
            norm(self, t, &mut steps)
        }

        fn confluence(&self) -> Result<usize, CoreDiagnostic> {
            self.termination()?;
            let mut pairs = 0usize;
            for (i, r1) in self.rules.iter().enumerate() {
                for (j, r2) in self.rules.iter().enumerate() {
                    let l2 = trs_rename(&r2.l, "'");
                    let rr2 = trs_rename(&r2.r, "'");
                    let mut path: Vec<usize> = Vec::new();
                    self.visit_positions(&r1.l, &mut path, &mut |sub, cur_path| {
                        if i == j && cur_path.is_empty() {
                            return Ok(());
                        }
                        let mut sb = det_map();
                        if !trs_unify(sub, &l2, &mut sb) {
                            return Ok(());
                        }
                        pairs += 1;
                        let left = trs_apply(&r1.r, &sb);
                        let rebuilt = replace_at_path(&r1.l, cur_path, &rr2);
                        let right = trs_apply(&rebuilt, &sb);
                        let nl = self.normalize(&left).map_err(|_| {
                            diagnostic(
                                TRS_DIAG,
                                r1.span,
                                format!("{}: normalizing a critical pair failed", self.decl),
                            )
                        })?;
                        let nr = self.normalize(&right).map_err(|_| {
                            diagnostic(
                                TRS_DIAG,
                                r1.span,
                                format!("{}: normalizing a critical pair failed", self.decl),
                            )
                        })?;
                        if nl != nr {
                            return Err(diagnostic(
                                TRS_DIAG,
                                r2.span,
                                format!(
                                    "{}: the critical pair ⟨{left}, {right}⟩ of {} and {} does not join ({nl} vs {nr})",
                                    self.decl, r1.from, r2.from
                                ),
                            ));
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(pairs)
        }

        fn visit_positions(
            &self,
            t: &TrsTerm,
            path: &mut Vec<usize>,
            f: &mut impl FnMut(&TrsTerm, &[usize]) -> Result<(), CoreDiagnostic>,
        ) -> Result<(), CoreDiagnostic> {
            if t.is_var {
                return Ok(());
            }
            f(t, path)?;
            for (idx, a) in t.args.iter().enumerate() {
                path.push(idx);
                self.visit_positions(a, path, f)?;
                path.pop();
            }
            Ok(())
        }
    }

    fn replace_at_path(t: &TrsTerm, path: &[usize], rep: &TrsTerm) -> TrsTerm {
        let Some((&first, rest)) = path.split_first() else {
            return rep.clone();
        };
        let mut c = t.clone();
        c.args[first] = replace_at_path(&t.args[first], rest, rep);
        c
    }

    // --- Pass functions ---

    fn pass_parser_gen(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let (fs, _) = extract_formats(v)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut added = serde_json::Map::new();
        for f in &fs {
            f.check()?;
            let gen_mod = splice::elaborate(&f.source())
                .map_err(|e| diagnostic(FMT_DIAG, f.span, format!("{}: {e}", f.decl)))?;
            let names = splice::add(&mut out, gen_mod, f.span)?;
            added.insert(f.decl.clone(), json!(names));
        }
        let mut parsers: DetHashMap<String, Decl> = det_map();
        for f in &fs {
            if let Some(d) = find_decl(&out, &format!("{}_parse", f.decl)) {
                parsers.insert(f.decl.clone(), d.clone());
            }
        }
        let (md, _) = rewrite_module(&out, |t| {
            let (name, args) = applied_call(t)?;
            if name != "std::grammar::parseFormat"
                || args.len() != 2
                || args[0].kind != TermKind::Var
            {
                return None;
            }
            let p = parsers.get(&args[0].name)?;
            Some(call_fn(p, t.span, vec![args[1].clone()]))
        });
        Ok(Some(outcome_transform(JsonValue::Object(added), md)))
    }

    fn pass_parser_inverse_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let (fs, es) = extract_formats(v)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut by_decl: DetHashMap<String, Format> = det_map();
        for f in &fs {
            f.check()?;
            by_decl.insert(f.decl.clone(), f.clone());
        }
        let mut checked = serde_json::Map::new();
        for e in &es {
            let Some(f) = by_decl.get(&e.format) else {
                return Err(diagnostic(
                    FMT_DIAG,
                    e.span,
                    format!(
                        "{}: the example's layout is not a constant format of the module",
                        e.decl
                    ),
                )
                .into());
            };
            check_inverse(v, e, f)?;
            checked.insert(e.decl.clone(), json!(f.decl));
        }
        Ok(Some(outcome_checked(json!({
            "formats": fs.len() as u64,
            "examples": checked
        }))))
    }

    fn pass_format_zero_copy(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let (fs, _) = extract_formats(v)?;
        if fs.is_empty() {
            return Ok(None);
        }
        let mut fields = BTreeMap::new();
        for f in &fs {
            fields.insert(f.decl.clone(), f.zero_copy());
        }
        Ok(Some(outcome_report(json!(fields), fields)))
    }

    fn pass_solve_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_clp(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut solutions: DetHashMap<Span, Vec<i64>> = det_map();
        let mut record = Vec::with_capacity(ps.len());
        for pr in &ps {
            let res = pr.solve()?;
            let vals: Vec<i64> = pr.vars.iter().map(|x| res.assignment[x]).collect();
            solutions.insert(pr.span, vals.clone());
            record.push(json!({
                "decl": pr.decl,
                "solution": vals,
                "optimal": res.optimal,
                "nodes": res.nodes as u64
            }));
        }
        let (mut md, _) = rewrite_module(&v.data, |t| {
            if t.kind != TermKind::Perform
                || operation_name(&t.name) != "solve"
                || op_effect(&t.name) != "Solve"
            {
                return None;
            }
            let vals = solutions.get(&t.span)?;
            Some(list_int_term(vals, t.span, t.ty.clone()))
        });
        let mut performs = false;
        for d in &md.decls {
            if let Some(body) = d.body.as_deref() {
                walk_term(body, &mut |t| {
                    if t.kind == TermKind::Perform && op_effect(&t.name) == "Solve" {
                        performs = true;
                    }
                });
            }
        }
        if !performs {
            let labels: Vec<String> = md
                .decls
                .iter()
                .flat_map(|d| d.effect.labels.iter().cloned())
                .filter(|l| op_effect(l) == "Solve")
                .collect();
            for l in labels {
                replace_label_in_module(&mut md, &l, &Row::empty());
            }
        }
        Ok(Some(outcome_transform(JsonValue::Array(record), md)))
    }

    fn pass_search_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_clp(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(ps.len());
        let mut fields = BTreeMap::new();
        for p in &ps {
            let r = p.solve()?;
            let g = json!({
                "nodes": r.nodes as u64,
                "budget": p.budget as u64,
                "optimal": r.optimal
            });
            rec.push(json!({ "decl": p.decl, "result": g }));
            fields.insert(p.decl.clone(), g);
        }
        Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
    }

    fn pass_rewrite_termination_check(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ss = extract_trs(v)?;
        if ss.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(ss.len());
        for s in &ss {
            let prec = s.termination()?;
            rec.push(json!({
                "decl": s.decl,
                "result": { "rules": s.rules.len() as u64, "lpo_precedence": prec }
            }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_rewrite_confluence_check(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ss = extract_trs(v)?;
        if ss.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(ss.len());
        for s in &ss {
            let n = s.confluence()?;
            rec.push(json!({
                "decl": s.decl,
                "result": { "critical_pairs": n as u64 }
            }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::format",
        subject: "std::grammar format, std::solve problem or @[rewrite] function",
        effects: None,
        passes: &[
            DomainPassSpec { name: "parser-gen", class: DomainClass::Transform, run: pass_parser_gen },
            DomainPassSpec { name: "parser-inverse-verify", class: DomainClass::Check, run: pass_parser_inverse_verify },
            DomainPassSpec { name: "format-zero-copy", class: DomainClass::Report, run: pass_format_zero_copy },
            DomainPassSpec { name: "solve-lower", class: DomainClass::Transform, run: pass_solve_lower },
            DomainPassSpec { name: "search-grade", class: DomainClass::Report, run: pass_search_grade },
            DomainPassSpec { name: "rewrite-termination-check", class: DomainClass::Check, run: pass_rewrite_termination_check },
            DomainPassSpec { name: "rewrite-confluence-check", class: DomainClass::Check, run: pass_rewrite_confluence_check },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 9. DATAFRAME / TABLE (`table`)
// ===========================================================================

mod table_mod {
    use super::*;

    const DIAG: &str = "domain-table";
    const LIB: &str = "std::table::";

    #[derive(Clone)]
    struct Column {
        name: String,
        min: i64,
        max: i64,
        unique: bool,
        key: bool,
    }

    #[derive(Clone)]
    struct Table {
        decl: String,
        span: Span,
        row: String,
        fields: Vec<String>,
        rows: Vec<Vec<i64>>,
        spans: Vec<Span>,
        keys: Vec<String>,
    }

    #[derive(Clone)]
    struct Schema {
        columns: Vec<Column>,
        rows: i64,
    }

    struct Query {
        decl: String,
        span: Span,
        op: String,
        term: Term,
        schema: Schema,
    }

    fn row_type<'a>(v: &'a DomainView, ty: Option<&Term>) -> Option<&'a Decl> {
        let ty = ty?;
        if ty.kind != TermKind::Con || ty.args.len() != 1 || ty.args[0].kind != TermKind::Con {
            return None;
        }
        let d = v.decl(&ty.args[0].name)?;
        if d.kind == "data" { Some(d) } else { None }
    }

    fn field_names(d: &Decl) -> Vec<String> {
        let mut out = Vec::new();
        if d.ctors.len() != 1 {
            return out;
        }
        let mut ty = d.ctors[0].ty.as_deref();
        while let Some(t) = ty {
            if t.kind != TermKind::Pi {
                break;
            }
            for b in &t.binds {
                if b.mult != Mult::Erased {
                    out.push(b.name.clone());
                }
            }
            ty = t.args.first();
        }
        out
    }

    fn keys_of(d: &Decl) -> Vec<String> {
        attr_each(d, "key").into_iter().flatten().collect()
    }

    fn tables(v: &DomainView) -> Result<Vec<Table>, CoreDiagnostic> {
        let r = ValueReader::new(v, DIAG);
        let mut out = Vec::new();
        for g in v.globals_of_type("std::table::Table") {
            if !g.constant || g.value.ctor_base() != "Rows" || g.value.fields.len() != 1 {
                continue;
            }
            let rows = r.list(&g.value.fields[0], g.decl.span, "a table's rows")?;
            let Some(row_decl) = row_type(v, g.decl.result.as_deref()) else {
                continue;
            };
            if row_decl.name.contains("::") {
                continue;
            }
            let mut t = Table {
                decl: g.decl.name.clone(),
                span: g.decl.span,
                row: row_decl.name.clone(),
                fields: field_names(row_decl),
                rows: Vec::with_capacity(rows.len()),
                spans: Vec::with_capacity(rows.len()),
                keys: keys_of(row_decl),
            };
            for row in rows {
                let span = row.span_or(g.decl.span);
                let mut vals = Vec::with_capacity(t.fields.len());
                for f in &t.fields {
                    vals.push(r.int_field(row, f, span)?);
                }
                t.rows.push(vals);
                t.spans.push(span);
            }
            out.push(t);
        }
        Ok(out)
    }

    fn infer(t: &Table) -> Result<Vec<Column>, CoreDiagnostic> {
        let mut out = Vec::with_capacity(t.fields.len());
        for (j, name) in t.fields.iter().enumerate() {
            let mut c = Column {
                name: name.clone(),
                min: i64::MAX,
                max: i64::MIN,
                unique: true,
                key: t.keys.iter().any(|k| k == name),
            };
            let mut seen = det_set();
            for (i, r) in t.rows.iter().enumerate() {
                c.min = c.min.min(r[j]);
                c.max = c.max.max(r[j]);
                if !seen.insert(r[j]) {
                    c.unique = false;
                    if c.key {
                        return Err(diagnostic(
                            DIAG,
                            t.spans[i],
                            format!("{}: key {name} repeats the value {}", t.decl, r[j]),
                        ));
                    }
                }
            }
            if t.rows.is_empty() {
                c.min = 0;
                c.max = 0;
            }
            out.push(c);
        }
        for k in &t.keys {
            if !out.iter().any(|c| &c.name == k) {
                return Err(diagnostic(
                    DIAG,
                    t.span,
                    format!("{}: the key {k} is not an Int field of {}", t.decl, t.row),
                ));
            }
        }
        Ok(out)
    }

    struct Analysis<'a> {
        v: &'a DomainView,
        tables: DetHashMap<String, Table>,
        decl: String,
    }

    impl<'a> Analysis<'a> {
        fn fn_body<'b>(&'b self, t: &'b Term) -> Option<(&'b str, &'b Term)> {
            if t.kind == TermKind::Lam && t.binds.len() == 1 && t.args.len() == 1 {
                return Some((&t.binds[0].name, &t.args[0]));
            }
            if t.kind == TermKind::Var
                && let Some(d) = self.v.decl(&t.name)
                && d.params.len() == 1
                && let Some(body) = d.body.as_deref()
            {
                return Some((&d.params[0].name, body));
            }
            None
        }

        fn field(&self, s: &Schema, x: &str, t: &Term) -> Option<Column> {
            let (name, args) = applied_call(t)?;
            if args.len() != 1 || args[0].kind != TermKind::Var || args[0].name != x {
                return None;
            }
            let f = match name.rfind('.') {
                Some(i) => &name[i + 1..],
                None => name,
            };
            s.columns
                .iter()
                .find(|c| c.name == f || c.name.ends_with(&format!(".{f}")))
                .cloned()
        }

        fn projection(&self, s: &Schema, t: &Term) -> Option<Column> {
            let (x, body) = self.fn_body(t)?;
            self.field(s, x, body)
        }

        fn narrow(&self, s: Schema, p: &Term) -> Schema {
            let Some((x, body)) = self.fn_body(p) else {
                return s;
            };
            let mut out = s;
            fn visit(a: &Analysis<'_>, x: &str, t: &Term, out: &mut Schema) {
                if t.kind != TermKind::Prim || t.args.len() != 2 {
                    return;
                }
                if matches!(t.name.as_str(), "&&" | "∧") {
                    visit(a, x, &t.args[0], out);
                    visit(a, x, &t.args[1], out);
                    return;
                }
                let Some(c) = a.field(out, x, &t.args[0]) else {
                    return;
                };
                let Some(val) = a.v.eval(&t.args[1]) else {
                    return;
                };
                if !matches!(val.kind, ValueKind::Int | ValueKind::Nat) {
                    return;
                }
                let k = val.int;
                for col in &mut out.columns {
                    if col.name != c.name {
                        continue;
                    }
                    match t.name.as_str() {
                        "<" => col.max = col.max.min(k.saturating_sub(1)),
                        "≤" | "<=" => col.max = col.max.min(k),
                        ">" => col.min = col.min.max(k.saturating_add(1)),
                        "≥" | ">=" => col.min = col.min.max(k),
                        "=" | "==" => {
                            col.min = col.min.max(k);
                            col.max = col.max.min(k);
                        }
                        _ => {}
                    }
                }
            }
            visit(self, x, body, &mut out);
            out
        }

        fn schema(&self, t: &Term) -> Result<Option<Schema>, CoreDiagnostic> {
            if t.kind == TermKind::Var {
                let Some(tb) = self.tables.get(&t.name) else {
                    return Ok(None);
                };
                let cols = infer(tb)?;
                return Ok(Some(Schema {
                    columns: cols,
                    rows: tb.rows.len() as i64,
                }));
            }
            let Some((name, args)) = applied_call(t) else {
                return Ok(None);
            };
            match name {
                "std::table::select" if args.len() == 2 => {
                    let Some(in_s) = self.schema(&args[1])? else {
                        return Ok(None);
                    };
                    Ok(Some(self.narrow(in_s, &args[0])))
                }
                "std::table::joinOn" if args.len() == 4 => {
                    let Some(l) = self.schema(&args[2])? else {
                        return Ok(None);
                    };
                    let Some(r) = self.schema(&args[3])? else {
                        return Ok(None);
                    };
                    let rk = self.projection(&r, &args[1]);
                    let lk = self.projection(&l, &args[0]);
                    let rk_unique = rk.as_ref().is_some_and(|c| c.unique);
                    let lk_unique = lk.as_ref().is_some_and(|c| c.unique);
                    let rows = if rk_unique {
                        l.rows
                    } else if lk_unique {
                        r.rows
                    } else {
                        l.rows.saturating_mul(r.rows)
                    };
                    let mut cols = Vec::with_capacity(l.columns.len() + r.columns.len());
                    for mut c in l.columns {
                        c.unique = c.unique && rk_unique;
                        c.name = format!("leftRow.{}", c.name);
                        cols.push(c);
                    }
                    for mut c in r.columns {
                        c.unique = c.unique && lk_unique;
                        c.name = format!("rightRow.{}", c.name);
                        cols.push(c);
                    }
                    Ok(Some(Schema { columns: cols, rows }))
                }
                _ => Ok(None),
            }
        }

        fn query(&self, t: &Term, op: &str) -> Result<Option<Query>, CoreDiagnostic> {
            let Some((_, args)) = applied_call(t) else {
                return Ok(None);
            };
            match op {
                "sumBy" | "selectSumBy" => {
                    if args.is_empty() {
                        return Ok(None);
                    }
                    let src = &args[args.len() - 1];
                    let Some(mut in_s) = self.schema(src)? else {
                        return Ok(None);
                    };
                    let rem = if op == "selectSumBy" {
                        in_s = self.narrow(in_s, &args[0]);
                        &args[1..]
                    } else {
                        args
                    };
                    if rem.len() < 2 {
                        return Ok(None);
                    }
                    let Some(col) = self.projection(&in_s, &rem[1]) else {
                        return Ok(None);
                    };
                    let n = in_s.rows as i128;
                    let sum_min = n * (col.min.min(0) as i128);
                    let sum_max = n * (col.max.max(0) as i128);
                    if sum_min < i64::MIN as i128 || sum_max > i64::MAX as i128 {
                        return Err(diagnostic(
                            DIAG,
                            t.span,
                            format!(
                                "{}: the sums of {} over up to {} rows lie in [{sum_min}, {sum_max}], beyond Int: the aggregate could trap",
                                self.decl, col.name, in_s.rows
                            ),
                        ));
                    }
                    let mut key = self.projection(&in_s, &rem[0]).unwrap_or(Column {
                        name: String::new(),
                        min: 0,
                        max: 0,
                        unique: true,
                        key: false,
                    });
                    key.unique = true;
                    Ok(Some(Query {
                        decl: self.decl.clone(),
                        span: t.span,
                        op: op.to_string(),
                        term: t.clone(),
                        schema: Schema {
                            columns: vec![
                                key,
                                Column {
                                    name: "sum".to_string(),
                                    min: sum_min as i64,
                                    max: sum_max as i64,
                                    unique: false,
                                    key: false,
                                },
                            ],
                            rows: in_s.rows,
                        },
                    }))
                }
                _ => {
                    let Some(s) = self.schema(t)? else {
                        return Ok(None);
                    };
                    Ok(Some(Query {
                        decl: self.decl.clone(),
                        span: t.span,
                        op: op.to_string(),
                        term: t.clone(),
                        schema: s,
                    }))
                }
            }
        }
    }

    fn queries(v: &DomainView) -> Result<Vec<Query>, CoreDiagnostic> {
        let ts = tables(v)?;
        let mut a = Analysis {
            v,
            tables: det_map(),
            decl: String::new(),
        };
        for t in ts {
            infer(&t)?;
            a.tables.insert(t.decl.clone(), t);
        }
        let mut out = Vec::new();
        for d in &v.data.decls {
            if d.name.contains("::") {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            a.decl = d.name.clone();
            let mut failure: Option<CoreDiagnostic> = None;
            walk_term(body, &mut |t| {
                if failure.is_some() {
                    return;
                }
                let Some((name, _)) = applied_call(t) else {
                    return;
                };
                let Some(op) = name.strip_prefix(LIB) else {
                    return;
                };
                if !matches!(
                    op,
                    "sumBy" | "selectSumBy" | "select" | "project" | "selectProject" | "joinOn"
                ) {
                    return;
                }
                match a.query(t, op) {
                    Ok(Some(q)) => out.push(q),
                    Ok(None) => {}
                    Err(e) => failure = Some(e),
                }
            });
            if let Some(e) = failure {
                return Err(e);
            }
        }
        Ok(out)
    }

    fn column_value(
        r: ValueReader<'_>,
        row: &Value,
        name: &str,
        index: usize,
        q: &Query,
    ) -> Result<i64, CoreDiagnostic> {
        if q.op == "sumBy" || q.op == "selectSumBy" {
            let field = if index == 0 { "groupKey" } else { "groupSum" };
            return r.int_field(row, field, q.span);
        }
        let mut cur = row.clone();
        for part in name.split('.') {
            cur = r.field(&cur, part, q.span)?;
        }
        r.int(&cur, q.span, &format!("{name} integer"))
    }

    fn validate_queries(v: &DomainView, qs: &[Query]) -> Result<usize, CoreDiagnostic> {
        let r = ValueReader::new(v, DIAG);
        let mut checked = 0usize;
        for q in qs {
            let Some(val) = v.eval(&q.term) else {
                continue;
            };
            let rows = if val.ctor_base() == "Rows" {
                r.list(&val.fields[0], q.span, "a query result")?
            } else {
                r.list(&val, q.span, "a query result")?
            };
            if (rows.len() as i64) > q.schema.rows {
                return Err(diagnostic(
                    DIAG,
                    q.span,
                    format!(
                        "{}: {} returned {} rows, the schema bounds {}",
                        q.decl,
                        q.op,
                        rows.len(),
                        q.schema.rows
                    ),
                ));
            }
            for (ci, c) in q.schema.columns.iter().enumerate() {
                let mut seen = det_set();
                for row in &rows {
                    let x = column_value(r, row, &c.name, ci, q)?;
                    if x < c.min || x > c.max {
                        return Err(diagnostic(
                            DIAG,
                            q.span,
                            format!(
                                "{}: {} yields {} = {x} outside its schema [{}, {}]",
                                q.decl, q.op, c.name, c.min, c.max
                            ),
                        ));
                    }
                    if c.unique && !seen.insert(x) {
                        return Err(diagnostic(
                            DIAG,
                            q.span,
                            format!(
                                "{}: {} repeats {} = {x}, which its schema makes unique",
                                q.decl, q.op, c.name
                            ),
                        ));
                    }
                    checked += 1;
                }
            }
        }
        Ok(checked)
    }

    fn cols_json(cols: &[Column]) -> JsonValue {
        JsonValue::Array(
            cols.iter()
                .map(|c| {
                    json!({
                        "name": c.name,
                        "min": c.min,
                        "max": c.max,
                        "unique": c.unique,
                        "key": c.key
                    })
                })
                .collect(),
        )
    }

    fn pass_table_schema_infer(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ts = tables(v)?;
        if ts.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for t in &ts {
            let cols = infer(t)?;
            rec.insert(t.decl.clone(), cols_json(&cols));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_table_op_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let qs = queries(v)?;
        if qs.is_empty() {
            return Ok(None);
        }
        let rec: Vec<JsonValue> = qs
            .iter()
            .map(|q| {
                json!({
                    "decl": q.decl,
                    "op": q.op,
                    "rows": q.schema.rows as u64,
                    "columns": cols_json(&q.schema.columns)
                })
            })
            .collect();
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_query_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let qs = queries(v)?;
        if qs.is_empty() {
            return Ok(None);
        }
        let n = validate_queries(v, &qs)?;
        Ok(Some(outcome_checked(json!({
            "queries": qs.len() as u64,
            "values_checked": n as u64
        }))))
    }

    fn pass_dataframe_fuse(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut fused = Vec::new();
        let mut failure: Option<String> = None;
        let (md, _) = rewrite_module(&v.data, |t| {
            if failure.is_some() {
                return None;
            }
            let (name, args) = applied_call(t)?;
            let target = match name {
                "std::table::sumBy" => "std::table::selectSumBy",
                "std::table::project" => "std::table::selectProject",
                _ => return None,
            };
            if args.is_empty() {
                return None;
            }
            let (inner, iargs) = applied_call(&args[args.len() - 1])?;
            if inner != "std::table::select" || iargs.len() != 2 {
                return None;
            }
            let Some(d) = find_decl(&v.data, target) else {
                failure = Some(format!("table: the module has no {target}"));
                return None;
            };
            let types_end = t.args.len() - args.len();
            let mut out_args = Vec::new();
            out_args.push(fn_ref(d, t.args[0].span));
            out_args.extend(t.args[1..types_end].iter().cloned());
            out_args.push(iargs[0].clone());
            out_args.extend(args[..args.len() - 1].iter().cloned());
            out_args.push(iargs[1].clone());
            let mut c = t.clone();
            c.args = out_args;
            fused.push(format!(
                "{} → {}",
                name.trim_start_matches(LIB),
                target.trim_start_matches(LIB)
            ));
            Some(c)
        });
        if let Some(err) = failure {
            return Err(DomainError::Message(err));
        }
        if fused.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_transform(json!({ "fused": fused }), md)))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::table",
        subject: "std::table table or query",
        effects: None,
        passes: &[
            DomainPassSpec { name: "query-typecheck", class: DomainClass::Check, run: pass_query_typecheck },
            DomainPassSpec { name: "table-schema-infer", class: DomainClass::Check, run: pass_table_schema_infer },
            DomainPassSpec { name: "table-op-typecheck", class: DomainClass::Check, run: pass_table_op_typecheck },
            DomainPassSpec { name: "dataframe-fuse", class: DomainClass::Transform, run: pass_dataframe_fuse },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 3. FUSION, AD, SFI, TENSOR, CRDT & WEAKMEM (`fusion`)
// ===========================================================================

mod fusion_mod {
    use super::*;

    const DIAG: &str = "domain-fusion";
    const WEAKMEM_DIAG: &str = "domain-weakmem";

    // --- Trap & Purity Analysis ---

    const TRAP_BOUNDS: u8 = 1 << 0;
    const TRAP_OVERFLOW: u8 = 1 << 1;
    const TRAP_DIV_ZERO: u8 = 1 << 2;

    #[derive(Clone, Copy, Default)]
    struct TrapSet {
        codes: u8,
        unknown: bool,
    }

    impl TrapSet {
        fn union(self, o: Self) -> Self {
            Self {
                codes: self.codes | o.codes,
                unknown: self.unknown || o.unknown,
            }
        }
        fn none(self) -> bool {
            self.codes == 0 && !self.unknown
        }
        fn single(self) -> bool {
            !self.unknown && (self.codes & self.codes.wrapping_sub(1)) == 0
        }
    }

    fn reorderable(sets: &[TrapSet]) -> bool {
        let mut all = TrapSet::default();
        let mut trapping = 0usize;
        for &s in sets {
            if !s.none() {
                trapping += 1;
            }
            all = all.union(s);
        }
        trapping <= 1 || all.single()
    }

    #[derive(Clone, Copy, Default)]
    struct PurityResult {
        traps: TrapSet,
        ok: bool,
    }

    struct Purity<'a> {
        v: &'a DomainView,
        memo: DetHashMap<String, PurityResult>,
    }

    impl<'a> Purity<'a> {
        fn new(v: &'a DomainView) -> Self {
            Self {
                v,
                memo: det_map(),
            }
        }

        fn function(&mut self, t: &Term) -> (TrapSet, bool) {
            match t.kind {
                TermKind::Lam => {
                    if t.args.len() != 1 {
                        return (TrapSet::default(), false);
                    }
                    let locals = bound_names(&det_set(), &t.binds);
                    self.term(&t.args[0], &locals)
                }
                TermKind::Var => self.global(&t.name),
                _ => (TrapSet::default(), false),
            }
        }

        fn global(&mut self, name: &str) -> (TrapSet, bool) {
            if let Some(&r) = self.memo.get(name) {
                return (r.traps, r.ok);
            }
            let Some(d) = self.v.decl(name) else {
                self.memo.insert(name.to_string(), PurityResult::default());
                return (TrapSet::default(), false);
            };
            if d.kind != "fn"
                || d.body.is_none()
                || !d.has_modifier("total")
                || !d.effect.labels.is_empty()
                || !d.effect.tail.is_empty()
            {
                self.memo.insert(name.to_string(), PurityResult::default());
                return (TrapSet::default(), false);
            }
            self.memo.insert(
                name.to_string(),
                PurityResult {
                    traps: TrapSet::default(),
                    ok: true,
                },
            );
            let locals = bound_names(&det_set(), &d.params);
            let (traps, ok) = self.term(d.body.as_deref().unwrap(), &locals);
            self.memo
                .insert(name.to_string(), PurityResult { traps, ok });
            (traps, ok)
        }

        fn term(&mut self, t: &Term, locals: &DetHashSet<String>) -> (TrapSet, bool) {
            if t.is_type() {
                return (TrapSet::default(), true);
            }
            let mut acc = TrapSet::default();
            match t.kind {
                TermKind::Lit | TermKind::Unit => (TrapSet::default(), true),
                TermKind::Var => {
                    if !locals.contains(&t.name)
                        && let Some(d) = self.v.decl(&t.name)
                        && d.kind == "fn"
                        && d.params.is_empty()
                    {
                        return self.global(&t.name);
                    }
                    (TrapSet::default(), true)
                }
                TermKind::Prim => {
                    let Some(s) = prim_traps(t) else {
                        return (TrapSet::default(), false);
                    };
                    acc = s;
                    for a in &t.args {
                        let (sa, ok) = self.term(a, locals);
                        acc = acc.union(sa);
                        if !ok {
                            return (acc, false);
                        }
                    }
                    (acc, true)
                }
                TermKind::Lam => {
                    if t.args.len() != 1 {
                        return (TrapSet::default(), false);
                    }
                    let inner = bound_names(locals, &t.binds);
                    self.term(&t.args[0], &inner)
                }
                TermKind::Let => {
                    if t.args.len() != 2 {
                        return (TrapSet::default(), false);
                    }
                    let (s0, ok0) = self.term(&t.args[0], locals);
                    acc = acc.union(s0);
                    if !ok0 {
                        return (acc, false);
                    }
                    let inner = bound_names(locals, &t.binds);
                    let (s1, ok1) = self.term(&t.args[1], &inner);
                    (acc.union(s1), ok1)
                }
                TermKind::If
                | TermKind::Prod
                | TermKind::Proj
                | TermKind::Inl
                | TermKind::Inr
                | TermKind::Tick
                | TermKind::Cast => {
                    for a in &t.args {
                        let (sa, ok) = self.term(a, locals);
                        acc = acc.union(sa);
                        if !ok {
                            return (acc, false);
                        }
                    }
                    (acc, true)
                }
                TermKind::Match => {
                    for a in &t.args {
                        let (sa, ok) = self.term(a, locals);
                        acc = acc.union(sa);
                        if !ok {
                            return (acc, false);
                        }
                    }
                    for c in &t.cases {
                        let inner = pattern_bound(locals, c.pattern.as_ref());
                        if let Some(body) = c.body.as_deref() {
                            let (sb, ok) = self.term(body, &inner);
                            acc = acc.union(sb);
                            if !ok {
                                return (acc, false);
                            }
                        }
                    }
                    (acc, true)
                }
                TermKind::App => {
                    let Some(callee) = t.args.first() else {
                        return (TrapSet::default(), false);
                    };
                    for a in &t.args[1..] {
                        let (sa, ok) = self.term(a, locals);
                        acc = acc.union(sa);
                        if !ok {
                            return (acc, false);
                        }
                    }
                    if callee.kind == TermKind::Lam {
                        let (sc, ok) = self.term(callee, locals);
                        return (acc.union(sc), ok);
                    }
                    if callee.kind != TermKind::Var || locals.contains(&callee.name) {
                        return (TrapSet::default(), false);
                    }
                    let name = callee.name.as_str();
                    if self.v.ctor(name).is_some() {
                        return (acc, true);
                    }
                    if self.v.decl(name).is_some() {
                        let (sg, ok) = self.global(name);
                        return (acc.union(sg), ok);
                    }
                    match name {
                        "float_sqrt" | "float_of_int" | "int_of_float" | "float_bits"
                        | "float_from_bits" | "array_len" | "matrix_rows" | "matrix_cols" => {
                            (acc, true)
                        }
                        "array_get" | "matrix_get" => (
                            acc.union(TrapSet {
                                codes: TRAP_BOUNDS,
                                unknown: false,
                            }),
                            true,
                        ),
                        _ => (TrapSet::default(), false),
                    }
                }
                _ => (TrapSet::default(), false),
            }
        }
    }

    fn prim_traps(t: &Term) -> Option<TrapSet> {
        match t.name.as_str() {
            "+" | "-" | "*" | "pow" => Some(TrapSet {
                codes: TRAP_OVERFLOW,
                unknown: false,
            }),
            "/" | "%" => {
                if t.args.len() == 2
                    && t.args[1].kind == TermKind::Lit
                    && t.args[1].name == "int"
                {
                    match t.args[1].text.as_str() {
                        "0" => {
                            return Some(TrapSet {
                                codes: TRAP_DIV_ZERO,
                                unknown: false,
                            });
                        }
                        "-1" => {
                            return Some(TrapSet {
                                codes: TRAP_OVERFLOW,
                                unknown: false,
                            });
                        }
                        _ => return Some(TrapSet::default()),
                    }
                }
                Some(TrapSet {
                    codes: TRAP_OVERFLOW | TRAP_DIV_ZERO,
                    unknown: false,
                })
            }
            "<<" | ">>" => Some(TrapSet {
                codes: 0,
                unknown: true,
            }),
            PRIM_ADD_WRAP | PRIM_SUB_WRAP | PRIM_MUL_WRAP | DIV_UNCHECKED | MOD_UNCHECKED | "&"
            | "|" | "^" | "=" | "≡" | "≠" | "≤" | "≥" | "<" | ">" | "==" | "!=" | "<=" | ">="
            | "&&" | "||" | "∧" | "∨" | "fneg" | "fadd" | "fsub" | "fmul" | "fdiv" | "flt"
            | "fle" | "fgt" | "fge" | "feq" | "fne" => Some(TrapSet::default()),
            _ => None,
        }
    }

    fn bound_names(locals: &DetHashSet<String>, binds: &[Binding]) -> DetHashSet<String> {
        let mut out = locals.clone();
        for b in binds {
            out.insert(b.name.clone());
        }
        out
    }

    fn pattern_bound(locals: &DetHashSet<String>, p: Option<&Pattern>) -> DetHashSet<String> {
        let mut out = locals.clone();
        fn visit(p: &Pattern, out: &mut DetHashSet<String>) {
            if p.kind == PatternKind::Var {
                out.insert(p.name.clone());
            }
            for a in &p.args {
                visit(a, out);
            }
        }
        if let Some(p) = p {
            visit(p, &mut out);
        }
        out
    }

    fn callee_name(t: &Term) -> &str {
        if t.kind == TermKind::App
            && let Some(head) = t.args.first()
            && head.kind == TermKind::Var
        {
            return &head.name;
        }
        ""
    }

    fn fresh_family(md: &ModuleData, base: &str, suffixes: &[&str]) -> String {
        for k in 1usize.. {
            let name = if k == 1 {
                base.to_string()
            } else {
                format!("{base}{k}")
            };
            let mut free = fresh_name(md, &name) == name;
            for &s in suffixes {
                let full = format!("{name}{s}");
                free = free && fresh_name(md, &full) == full;
            }
            if free {
                return name;
            }
        }
        unreachable!()
    }

    fn fresh_prefix(base: &str, used: &DetHashSet<String>) -> String {
        let mut p = base.to_string();
        loop {
            if !used.iter().any(|n| n.starts_with(&p)) {
                return p;
            }
            p.push('_');
        }
    }

    // --- Stream & Vector Fusion ---

    #[derive(Clone, Copy)]
    struct StageKind {
        zip: bool,
        in_ty: &'static str,
        out_ty: &'static str,
        kind: &'static str,
    }

    #[derive(Clone, Copy)]
    struct ConsumerKind {
        kind: &'static str,
        has_fn: bool,
        result: &'static str,
        result_lit: &'static str,
    }

    fn list_stage(name: &str) -> Option<StageKind> {
        match name {
            "std::list::map" => Some(StageKind {
                zip: false,
                in_ty: "a",
                out_ty: "b",
                kind: "map",
            }),
            "std::list::filter" => Some(StageKind {
                zip: false,
                in_ty: "a",
                out_ty: "a",
                kind: "filter",
            }),
            _ => None,
        }
    }

    fn list_consumer(name: &str) -> Option<ConsumerKind> {
        match name {
            "std::list::foldl" => Some(ConsumerKind {
                kind: "foldl",
                has_fn: true,
                result: "b",
                result_lit: "",
            }),
            "std::list::foldr" => Some(ConsumerKind {
                kind: "foldr",
                has_fn: true,
                result: "b",
                result_lit: "",
            }),
            "std::list::sum" => Some(ConsumerKind {
                kind: "sum",
                has_fn: false,
                result: "",
                result_lit: "Int",
            }),
            "std::list::length" => Some(ConsumerKind {
                kind: "length",
                has_fn: false,
                result: "",
                result_lit: "Nat",
            }),
            _ => None,
        }
    }

    fn vector_stage(name: &str) -> Option<StageKind> {
        match name {
            "std::vector::vecMap" => Some(StageKind {
                zip: false,
                in_ty: "",
                out_ty: "",
                kind: "map",
            }),
            "std::vector::vecZip" => Some(StageKind {
                zip: true,
                in_ty: "",
                out_ty: "",
                kind: "zip",
            }),
            _ => None,
        }
    }

    fn vector_consumer(name: &str) -> Option<ConsumerKind> {
        match name {
            "std::vector::vecFold" => Some(ConsumerKind {
                kind: "vecFold",
                has_fn: true,
                result: "",
                result_lit: "Int",
            }),
            "std::vector::vecSum" => Some(ConsumerKind {
                kind: "vecSum",
                has_fn: false,
                result: "",
                result_lit: "Int",
            }),
            _ => None,
        }
    }

    struct Stage {
        kind: StageKind,
        fn_term: Term,
        other: Option<Term>,
        types: DetHashMap<String, Term>,
        hoist: bool,
    }

    struct Pipeline {
        decl: String,
        span: Span,
        stage_names: Vec<String>,
        consumer_name: String,
        function: String,
        root: Term,
        vector: bool,
        stages: Vec<Stage>,
        consumer: Option<ConsumerKind>,
        combine: Option<Term>,
        init: Option<Term>,
        source: Term,
        types: DetHashMap<String, Term>,
    }

    struct LoopParam {
        name: String,
        ty: String,
        arg: Term,
    }

    fn type_args(app: &Term) -> (DetHashMap<String, Term>, Vec<Term>) {
        let mut binds: Vec<&Binding> = Vec::new();
        let mut ty = app.args.first().and_then(|h| h.ty.as_deref());
        while let Some(t) = ty {
            if t.kind != TermKind::Pi {
                break;
            }
            for b in &t.binds {
                binds.push(b);
            }
            ty = t.args.first();
        }
        let mut types = det_map();
        let mut rest = Vec::new();
        for (i, a) in app.args.iter().skip(1).enumerate() {
            if let Some(b) = binds.get(i)
                && b.mult == Mult::Erased
            {
                types.insert(b.name.clone(), a.clone());
                continue;
            }
            rest.push(a.clone());
        }
        (types, rest)
    }

    impl Pipeline {
        fn type_arg(&self, name: &str) -> Option<Term> {
            if let Some(t) = self.types.get(name) {
                return Some(t.clone());
            }
            let k: usize = name.strip_prefix('t')?.parse().ok()?;
            if k == 0 {
                return self.stages.first()?.types.get(self.stages[0].kind.in_ty).cloned();
            }
            let mut maps = 0usize;
            for s in &self.stages {
                if s.kind.kind == "map" {
                    maps += 1;
                    if maps == k {
                        return s.types.get(s.kind.out_ty).cloned();
                    }
                }
            }
            None
        }

        fn generate(&self, name: &str) -> (String, Vec<LoopParam>) {
            if self.vector {
                return self.generate_vector(name);
            }
            let mut elem = vec!["t0".to_string()];
            let mut maps = 0usize;
            for s in &self.stages {
                if s.kind.kind == "map" {
                    maps += 1;
                    elem.push(format!("t{maps}"));
                } else {
                    elem.push(elem.last().unwrap().clone());
                }
            }
            if self.consumer.is_some_and(|c| c.kind == "sum") {
                let tail_ty = elem.last().unwrap().clone();
                for ty in &mut elem {
                    if *ty == tail_ty {
                        *ty = "Int".to_string();
                    }
                }
            }
            let last = elem.last().unwrap().clone();
            let mut params = Vec::new();
            let mut result = format!("List {last}");
            if let Some(c) = self.consumer {
                match c.kind {
                    "foldl" => {
                        params.push(LoopParam {
                            name: "k".to_string(),
                            ty: format!("r -> {last} -> r"),
                            arg: self.combine.clone().unwrap(),
                        });
                        params.push(LoopParam {
                            name: "z".to_string(),
                            ty: "r".to_string(),
                            arg: self.init.clone().unwrap(),
                        });
                        result = "r".to_string();
                    }
                    "foldr" => {
                        params.push(LoopParam {
                            name: "k".to_string(),
                            ty: format!("{last} -> r -> r"),
                            arg: self.combine.clone().unwrap(),
                        });
                        params.push(LoopParam {
                            name: "z".to_string(),
                            ty: "r".to_string(),
                            arg: self.init.clone().unwrap(),
                        });
                        result = "r".to_string();
                    }
                    _ => result = c.result_lit.to_string(),
                }
            }
            for i in (0..self.stages.len()).rev() {
                let s = &self.stages[i];
                let ty = if s.kind.kind == "filter" {
                    format!("{} -> Bool", elem[i])
                } else {
                    format!("{} -> {}", elem[i], elem[i + 1])
                };
                params.push(LoopParam {
                    name: format!("s{}", i + 1),
                    ty,
                    arg: s.fn_term.clone(),
                });
            }
            params.push(LoopParam {
                name: "xs".to_string(),
                ty: "List t0".to_string(),
                arg: self.source.clone(),
            });
            let call = |acc: &str| -> String {
                let mut args = vec![name.to_string()];
                for q in &params[..params.len() - 1] {
                    if q.name == "z" && !acc.is_empty() {
                        args.push(acc.to_string());
                    } else {
                        args.push(q.name.clone());
                    }
                }
                args.push("ys".to_string());
                format!("({})", args.join(" "))
            };
            let nil_case = match self.consumer {
                None => "Nil",
                Some(c) if c.has_fn => "z",
                Some(_) => "0",
            };
            let skip = call("");
            let end = |v: &str| -> String {
                match self.consumer {
                    None => format!("Cons {v} {}", call("")),
                    Some(c) if c.kind == "foldl" => call(&format!("(k z {v})")),
                    Some(c) if c.kind == "foldr" => format!("k {v} {}", call("")),
                    Some(c) if c.kind == "sum" => format!("{v} + {}", call("")),
                    Some(_) => format!("1 + {}", call("")),
                }
            };
            fn body_rec(
                stages: &[Stage],
                i: usize,
                v: &str,
                skip: &str,
                end: &dyn Fn(&str) -> String,
            ) -> String {
                if i == stages.len() {
                    return end(v);
                }
                let s = format!("s{}", i + 1);
                if stages[i].kind.kind == "filter" {
                    format!(
                        "(if {s} {v} then {} else {skip})",
                        body_rec(stages, i + 1, v, skip, end)
                    )
                } else {
                    let w = format!("v{}", i + 1);
                    format!(
                        "(let {w} = {s} {v} in {})",
                        body_rec(stages, i + 1, &w, skip, end)
                    )
                }
            }
            let body = body_rec(&self.stages, 0, "y", &skip, &end);
            let mut src = format!("module fusion::generated where\n  @[open] import std::list\n\n  total fn {name}");
            for q in &params {
                src.push_str(&format!(" ({} : {})", q.name, q.ty));
            }
            src.push_str(&format!(
                " : {result}\n    = match xs with\n      | Nil => {nil_case}\n      | Cons y ys => {body}\n"
            ));
            (src, params)
        }

        fn generate_vector(&self, name: &str) -> (String, Vec<LoopParam>) {
            let mut params = Vec::new();
            if let Some(c) = self.consumer
                && c.has_fn
            {
                params.push(LoopParam {
                    name: "k".to_string(),
                    ty: "Int -> Int -> Int".to_string(),
                    arg: self.combine.clone().unwrap(),
                });
                params.push(LoopParam {
                    name: "z".to_string(),
                    ty: "Int".to_string(),
                    arg: self.init.clone().unwrap(),
                });
            }
            for i in (0..self.stages.len()).rev() {
                let s = &self.stages[i];
                if s.kind.zip {
                    params.push(LoopParam {
                        name: format!("s{}", i + 1),
                        ty: "Int -> Int -> Int".to_string(),
                        arg: s.fn_term.clone(),
                    });
                    params.push(LoopParam {
                        name: format!("o{}", i + 1),
                        ty: "Array Int".to_string(),
                        arg: s.other.clone().unwrap(),
                    });
                } else {
                    params.push(LoopParam {
                        name: format!("s{}", i + 1),
                        ty: "Int -> Int".to_string(),
                        arg: s.fn_term.clone(),
                    });
                }
            }
            params.push(LoopParam {
                name: "xs".to_string(),
                ty: "Array Int".to_string(),
                arg: self.source.clone(),
            });
            let mut decls = Vec::new();
            let mut fixed = Vec::new();
            let mut fixed_decls = Vec::new();
            for q in &params {
                decls.push(format!("({} : {})", q.name, q.ty));
                if q.name != "z" {
                    fixed.push(q.name.clone());
                    fixed_decls.push(format!("({} : {})", q.name, q.ty));
                }
            }
            fixed.push("n".to_string());
            fixed_decls.push("(n : Int)".to_string());
            let mut requires = vec!["0 ≤ i".to_string(), "n ≤ len(xs)".to_string()];
            let mut hoisted = Vec::new();
            for (i, s) in self.stages.iter().enumerate() {
                if s.kind.zip && s.hoist {
                    let o = format!("o{}", i + 1);
                    requires.push(format!("n ≤ len({o})"));
                    hoisted.push(o);
                }
            }
            let loop_name = format!("{name}Loop");
            let (state, result, init, done, step_fmt) = match self.consumer {
                None => {
                    requires.push("n ≤ len(d)".to_string());
                    (
                        "(1 d : Array Int)",
                        "Array Int",
                        "(array_new n 0)",
                        "d",
                        "(array_set d i VAL)",
                    )
                }
                Some(c) if c.kind == "vecSum" => ("(acc : Int)", "Int", "0", "acc", "(acc +% VAL)"),
                Some(_) => ("(acc : Int)", "Int", "z", "acc", "(k acc VAL)"),
            };
            let fixed_str = fixed.join(" ");
            fn vbody(
                stages: &[Stage],
                i: usize,
                v: &str,
                loop_name: &str,
                fixed_str: &str,
                step_fmt: &str,
            ) -> String {
                if i == stages.len() {
                    let st = step_fmt.replace("VAL", v);
                    return format!("{loop_name} {fixed_str} {st} (i + 1)");
                }
                let w = format!("v{}", i + 1);
                let f = if stages[i].kind.zip {
                    format!("s{} (array_get o{} i) {v}", i + 1, i + 1)
                } else {
                    format!("s{} {v}", i + 1)
                };
                format!(
                    "(let {w} = {f} in {})",
                    vbody(stages, i + 1, &w, loop_name, fixed_str, step_fmt)
                )
            }
            let mut entry = format!("{loop_name} {fixed_str} {init} 0");
            for o in hoisted.iter().rev() {
                let mut trap = format!("array_get {o} (array_len {o})");
                if self.consumer.is_none() {
                    trap = format!("array_new ({trap}) 0");
                }
                entry = format!("if array_len {o} < n then {trap} else {entry}");
            }
            let body_s = vbody(
                &self.stages,
                0,
                "(array_get xs i)",
                &loop_name,
                &fixed_str,
                step_fmt,
            );
            let src = format!(
                "module fusion::generated where\n  total fn {name} {} : {result}\n    = let n = array_len xs in {entry}\n\n  total fn {loop_name} {} {state} (i : Int) : {result}\n    requires {}\n    decreases n - i\n    = if n ≤ i then {done} else {body_s}\n",
                decls.join(" "),
                fixed_decls.join(" "),
                requires.join(" ∧ ")
            );
            (src, params)
        }
    }

    struct Fuser<'a> {
        purity: Purity<'a>,
        out: ModuleData,
        vector: bool,
        fused: Vec<Pipeline>,
    }

    impl<'a> Fuser<'a> {
        fn recognise(&self, decl: &str, t: &Term) -> Option<Pipeline> {
            let name = callee_name(t);
            let is_vec = name.starts_with("std::vector::");
            let mut p = Pipeline {
                decl: decl.to_string(),
                span: t.span,
                stage_names: Vec::new(),
                consumer_name: String::new(),
                function: String::new(),
                root: t.clone(),
                vector: is_vec,
                stages: Vec::new(),
                consumer: None,
                combine: None,
                init: None,
                source: t.clone(),
                types: det_map(),
            };
            let mut cur = t.clone();
            let cons = if is_vec {
                vector_consumer(name)
            } else {
                list_consumer(name)
            };
            if let Some(c) = cons {
                let (types, rest) = type_args(t);
                if (c.has_fn && rest.len() != 3) || (!c.has_fn && rest.len() != 1) {
                    return None;
                }
                p.consumer = Some(c);
                p.consumer_name = c.kind.to_string();
                if !c.result.is_empty()
                    && let Some(rt) = types.get(c.result)
                {
                    p.types.insert("r".to_string(), rt.clone());
                }
                if c.has_fn {
                    p.combine = Some(rest[0].clone());
                    p.init = Some(rest[1].clone());
                }
                cur = rest.last().unwrap().clone();
            }
            loop {
                let cname = callee_name(&cur);
                let Some(k) = (if is_vec {
                    vector_stage(cname)
                } else {
                    list_stage(cname)
                }) else {
                    break;
                };
                let (types, rest) = type_args(&cur);
                let want = if k.zip { 3 } else { 2 };
                if rest.len() != want {
                    break;
                }
                let st = Stage {
                    kind: k,
                    fn_term: rest[0].clone(),
                    other: if k.zip { Some(rest[1].clone()) } else { None },
                    types,
                    hoist: false,
                };
                p.stages.push(st);
                cur = rest.last().unwrap().clone();
            }
            p.source = cur;
            p.stages.reverse();
            let n = p.stages.len() + usize::from(p.consumer.is_some());
            if n < 2 || p.stages.is_empty() {
                return None;
            }
            for s in &p.stages {
                p.stage_names.push(s.kind.kind.to_string());
            }
            Some(p)
        }

        fn legal(&mut self, p: &mut Pipeline) -> bool {
            let mut sets = Vec::new();
            let mut inner = TrapSet::default();
            for st in &mut p.stages {
                let (mut s, ok) = self.purity.function(&st.fn_term);
                if !ok {
                    return false;
                }
                if st.kind.zip {
                    st.hoist = inner.none();
                    if !st.hoist {
                        s = s.union(TrapSet {
                            codes: TRAP_BOUNDS,
                            unknown: false,
                        });
                    }
                }
                inner = inner.union(s);
                sets.push(s);
            }
            if let Some(c) = p.consumer {
                match c.kind {
                    "foldl" | "foldr" | "vecFold" => {
                        let (s, ok) = self.purity.function(p.combine.as_ref().unwrap());
                        if !ok {
                            return false;
                        }
                        sets.push(s);
                    }
                    "sum" | "length" => sets.push(TrapSet {
                        codes: TRAP_OVERFLOW,
                        unknown: false,
                    }),
                    _ => {}
                }
            }
            reorderable(&sets)
        }

        fn rewrite(&mut self, decl: &str, t: &Term) -> Result<Term, String> {
            if t.is_type() {
                return Ok(t.clone());
            }
            if let Some(mut p) = self.recognise(decl, t)
                && p.vector == self.vector
                && self.legal(&mut p)
            {
                return self.fuse(p);
            }
            let mut c = t.clone();
            for a in &mut c.args {
                *a = self.rewrite(decl, a)?;
            }
            for k in &mut c.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(self.rewrite(decl, body)?));
                }
            }
            Ok(c)
        }

        fn fuse(&mut self, mut p: Pipeline) -> Result<Term, String> {
            let base = if p.vector { "vfused" } else { "fused" };
            let name = fresh_family(&self.out, base, &["Loop"]);
            let loop_name = format!("{name}Loop");
            let names: Vec<&str> = if p.vector {
                vec![name.as_str(), loop_name.as_str()]
            } else {
                vec![name.as_str()]
            };
            let (src, params) = p.generate(&name);
            let gen_decls = generate_decls(&src, p.span, &names).map_err(|e| {
                format!(
                    "fusion: {}: the fused loop of {}: {e}",
                    p.decl,
                    p.stage_names.join("∘")
                )
            })?;
            let d = gen_decls[0].clone();
            self.out.decls.extend(gen_decls);
            let mut args = vec![fn_ref(&d, p.span)];
            let mut next = 0usize;
            for b in &d.params {
                if b.mult == Mult::Erased {
                    let ty = p.type_arg(&b.name).ok_or_else(|| {
                        format!("fusion: {}: no type for the loop's parameter {}", p.decl, b.name)
                    })?;
                    args.push(ty);
                    continue;
                }
                let rw = self.rewrite(&p.decl, &params[next].arg)?;
                args.push(rw);
                next += 1;
            }
            let root_ty = p.root.ty.clone();
            let root_eff = p.root.effect.clone();
            let root_span = p.root.span;
            p.function = name;
            self.fused.push(p);
            Ok(Term {
                kind: TermKind::App,
                args,
                ty: root_ty,
                effect: root_eff,
                span: root_span,
                ..Term::default()
            })
        }
    }

    fn fuse_run(v: &DomainView, vector: bool) -> Result<Option<DomainOutcome>, DomainError> {
        let mut f = Fuser {
            purity: Purity::new(v),
            out: (*v.data).clone(),
            vector,
            fused: Vec::new(),
        };
        let n = f.out.decls.len();
        for i in 0..n {
            let name = f.out.decls[i].name.clone();
            if name.contains("::") {
                continue;
            }
            let Some(body) = f.out.decls[i].body.as_deref().cloned() else {
                continue;
            };
            let rw = f.rewrite(&name, &body)?;
            f.out.decls[i].body = Some(Box::new(rw));
        }
        if f.fused.is_empty() {
            return Ok(None);
        }
        let rec: Vec<JsonValue> = f
            .fused
            .iter()
            .map(|p| {
                json!({
                    "decl": p.decl,
                    "stages": p.stage_names,
                    "consumer": p.consumer_name,
                    "loop": p.function
                })
            })
            .collect();
        Ok(Some(outcome_transform(JsonValue::Array(rec), f.out)))
    }

    // --- Incremental Memoization (`incr-name`) ---

    const INCR_SLOTS: usize = 1024;

    fn pass_incr_name(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let decls = v.attributed("incr");
        if decls.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut purity = Purity::new(v);
        let mut record = Vec::new();
        let mut changed = det_set();
        for d in decls {
            if d.kind != "fn"
                || d.body.is_none()
                || !d
                    .result
                    .as_deref()
                    .is_some_and(|r| r.kind == TermKind::Con && r.name == "Int")
            {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!("@[incr] {} is not a function returning Int", d.name),
                )
                .into());
            }
            let mut keys = Vec::new();
            for b in &d.params {
                if b.mult == Mult::Erased
                    || !b.ty.as_deref().is_some_and(|t| {
                        t.kind == TermKind::Con && (t.name == "Int" || t.name == "Nat")
                    })
                {
                    return Err(diagnostic(
                        DIAG,
                        d.span,
                        format!(
                            "@[incr] {}: parameter {} is not an Int or a Nat, so it cannot name a call",
                            d.name, b.name
                        ),
                    )
                    .into());
                }
                keys.push(b.name.clone());
            }
            if keys.is_empty() {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!("@[incr] {} has no parameter to name its calls", d.name),
                )
                .into());
            }
            if !purity.global(&d.name).1 {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!(
                        "@[incr] {} is not a pure total function: its results cannot be reused",
                        d.name
                    ),
                )
                .into());
            }
            let memo_fn = memoize_decl(&mut out, d, &keys)?;
            changed.insert(d.name.clone());
            changed.insert(memo_fn.clone());
            record.push(json!({ "decl": d.name, "memo": memo_fn, "names": keys }));
        }
        let mut added = Row::empty();
        for d in &out.decls {
            if changed.contains(&d.name) {
                added = union_row(&added, &d.effect);
            }
        }
        loop {
            let mut grew = false;
            for d in &mut out.decls {
                if changed.contains(&d.name) {
                    continue;
                }
                let Some(body) = d.body.as_deref() else {
                    continue;
                };
                let mut found = false;
                walk_term(body, &mut |t| {
                    if t.kind == TermKind::Var && changed.contains(&t.name) {
                        found = true;
                    }
                });
                if found {
                    changed.insert(d.name.clone());
                    d.effect = union_row(&d.effect, &added);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
        Ok(Some(outcome_transform(JsonValue::Array(record), out)))
    }

    fn memoize_decl(
        out: &mut ModuleData,
        d: &Decl,
        keys: &[String],
    ) -> Result<String, DomainError> {
        let n = keys.len();
        let words = n + 2;
        let base = fresh_family(
            out,
            &format!("{}Memo", d.name),
            &["Table", "Slot", "Hit", "Get", "Put"],
        );
        let ks: Vec<String> = (1..=n).map(|i| format!("k{i}")).collect();
        let kdecls: Vec<String> = ks.iter().map(|k| format!("({k} : Int)")).collect();
        let mut hash = "0".to_string();
        for k in &ks {
            hash = format!("(({hash} +% {k}) *% 6364136223846793005)");
        }
        let mut hit = vec!["atomic_get s b = 1".to_string()];
        let mut put = Vec::new();
        for (i, k) in ks.iter().enumerate() {
            hit.push(format!("atomic_get s (b + {}) = {k}", i + 1));
            put.push(format!("let u{} = atomic_set s (b + {}) {k} in ", i + 1, i + 1));
        }
        let src = format!(
            "module incr::generated where\n  total fn {base}Table (words : Int) : Shared = shared_new words\n\n  total fn {base}Slot {kd} : Int = (({hash} >> 40) & {mask}) * {words}\n\n  total fn {base}Hit (s : Shared) (b : Int) {kd} : Bool = {hit_s}\n\n  total fn {base}Get (s : Shared) (b : Int) : Int = atomic_get s (b + {res_off})\n\n  total fn {base}Put (s : Shared) (b : Int) {kd} (v : Int) : Int\n    = {put_s}let w = atomic_set s (b + {res_off}) v in let f = atomic_set s b 1 in v\n",
            kd = kdecls.join(" "),
            mask = INCR_SLOTS - 1,
            hit_s = hit.join(" ∧ "),
            res_off = n + 1,
            put_s = put.join("")
        );
        let hnames = [
            format!("{base}Table"),
            format!("{base}Slot"),
            format!("{base}Hit"),
            format!("{base}Get"),
            format!("{base}Put"),
        ];
        let hrefs: Vec<&str> = hnames.iter().map(String::as_str).collect();
        let gen_decls = generate_decls(&src, d.span, &hrefs)
            .map_err(|e| DomainError::Message(format!("fusion: the memo table of {}: {e}", d.name)))?;
        let (table, slot, hit_d, get_d, put_d) =
            (&gen_decls[0], &gen_decls[1], &gen_decls[2], &gen_decls[3], &gen_decls[4]);
        let span = d.span;
        let int_t = int_con(span);
        let shared_t = Term {
            kind: TermKind::Con,
            name: "Shared".to_string(),
            span,
            ..Term::default()
        };
        let mut used = det_set();
        for k in keys {
            used.insert(k.clone());
        }
        if let Some(body) = d.body.as_deref() {
            walk_term(body, &mut |t| {
                used.insert(t.name.clone());
                for b in &t.binds {
                    used.insert(b.name.clone());
                }
            });
        }
        let s_name = fresh_prefix("memo_s", &used);
        let b_name = fresh_prefix("memo_b", &used);
        let s_var = Term {
            kind: TermKind::Var,
            name: s_name.clone(),
            ty: Some(Box::new(shared_t.clone())),
            span,
            ..Term::default()
        };
        let b_var = Term {
            kind: TermKind::Var,
            name: b_name.clone(),
            ty: Some(Box::new(int_t.clone())),
            span,
            ..Term::default()
        };
        let param_vars = || -> Vec<Term> {
            d.params
                .iter()
                .map(|b| Term {
                    kind: TermKind::Var,
                    name: b.name.clone(),
                    ty: b.ty.clone(),
                    span,
                    ..Term::default()
                })
                .collect()
        };
        let mut memo = d.clone();
        memo.name = base.clone();
        memo.attributes.retain(|a| attr_name(a) != "incr");
        memo.params.push(Binding {
            name: s_name,
            mult: Mult::Unrestricted,
            ty: Some(Box::new(shared_t)),
            span,
            ..Binding::default()
        });
        memo.effect = union_row(&d.effect, &union_row(&get_d.effect, &put_d.effect));
        let memo_ref = fn_ref(&memo, span);

        fn recurse(
            d: &Decl,
            memo_ref: &Term,
            memo_eff: &Row,
            s_var: &Term,
            t: &Term,
        ) -> Result<Term, CoreDiagnostic> {
            if t.is_type() {
                return Ok(t.clone());
            }
            if t.kind == TermKind::Var && t.name == d.name {
                return Err(diagnostic(
                    DIAG,
                    t.span,
                    format!("@[incr] {} is used as a value in its own body, not called", d.name),
                ));
            }
            let is_rec = t.kind == TermKind::App
                && t.args
                    .first()
                    .is_some_and(|h| h.kind == TermKind::Var && h.name == d.name);
            let mut c = t.clone();
            let start = usize::from(is_rec);
            for a in &mut c.args[start..] {
                *a = recurse(d, memo_ref, memo_eff, s_var, a)?;
            }
            if is_rec {
                c.args[0] = memo_ref.clone();
                c.args.push(s_var.clone());
                c.effect = union_row(&t.effect, memo_eff);
                return Ok(c);
            }
            for k in &mut c.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(recurse(d, memo_ref, memo_eff, s_var, body)?));
                }
            }
            Ok(c)
        }
        let body = recurse(d, &memo_ref, &memo.effect, &s_var, d.body.as_deref().unwrap())?;
        let mut put_args = vec![s_var.clone(), b_var.clone()];
        put_args.extend(param_vars());
        put_args.push(body);
        let compute = call_fn(put_d, span, put_args);

        let mut hit_args = vec![s_var.clone(), b_var.clone()];
        hit_args.extend(param_vars());
        let cond = call_fn(hit_d, span, hit_args);

        let lookup = Term {
            kind: TermKind::If,
            args: vec![cond, call_fn(get_d, span, vec![s_var, b_var]), compute],
            ty: Some(Box::new(int_t.clone())),
            effect: memo.effect.clone(),
            span,
            ..Term::default()
        };
        memo.body = Some(Box::new(Term {
            kind: TermKind::Let,
            binds: vec![Binding {
                name: b_name,
                mult: Mult::Unrestricted,
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Binding::default()
            }],
            args: vec![call_fn(slot, span, param_vars()), lookup],
            ty: Some(Box::new(int_t)),
            effect: memo.effect.clone(),
            span,
            ..Term::default()
        }));

        let table_call = call_fn(table, span, vec![int_lit((INCR_SLOTS * words) as i64, span)]);
        let mut wrap_args = param_vars();
        wrap_args.push(table_call);
        let mut wrapped = call_fn(&memo, span, wrap_args);
        wrapped.ty = d.result.clone();

        if let Some(slot_d) = out.decls.iter_mut().find(|x| x.name == d.name) {
            slot_d.body = Some(Box::new(wrapped));
            slot_d.effect = union_row(&memo.effect, &table.effect);
            slot_d.metric = None;
            slot_d.decrease_proof = None;
        }
        out.decls.extend(gen_decls);
        out.decls.push(memo);
        Ok(base)
    }

    // --- Automatic Differentiation (`ad-lower`) ---

    #[derive(Clone)]
    struct AdNode {
        op: &'static str,
        text: String,
        val: f64,
        args: Vec<AdNode>,
    }

    struct AdFunc {
        decl: Decl,
        params: Vec<String>,
        body: Option<AdNode>,
        jvp: String,
    }

    fn ad_compare(op: &str) -> Option<&'static str> {
        match op {
            "flt" => Some("<"),
            "fle" => Some("≤"),
            "fgt" => Some(">"),
            "fge" => Some("≥"),
            "feq" => Some("="),
            "fne" => Some("≠"),
            _ => None,
        }
    }

    fn ad_parse(
        t: &Term,
        locals: &DetHashSet<String>,
        grads: &DetHashMap<String, AdFunc>,
    ) -> Result<AdNode, CoreDiagnostic> {
        let bad = |what: &str| {
            diagnostic(
                DIAG,
                t.span,
                format!(
                    "{what} is not differentiable: ad-lower reads Float arithmetic, float_sqrt, let, if on comparisons and calls of @[grad] functions"
                ),
            )
        };
        match t.kind {
            TermKind::Lit => match t.name.as_str() {
                "float" => {
                    let v: f64 = t
                        .text
                        .parse()
                        .map_err(|_| bad(&format!("the literal {}", t.text)))?;
                    Ok(AdNode {
                        op: "lit",
                        text: t.text.clone(),
                        val: v,
                        args: Vec::new(),
                    })
                }
                "bool" => Ok(AdNode {
                    op: "bool",
                    text: t.text.clone(),
                    val: 0.0,
                    args: Vec::new(),
                }),
                _ => Err(bad(&format!("the literal {}", t.text))),
            },
            TermKind::Var => {
                if locals.contains(&t.name) {
                    Ok(AdNode {
                        op: "var",
                        text: t.name.clone(),
                        val: 0.0,
                        args: Vec::new(),
                    })
                } else {
                    Err(bad(&t.name))
                }
            }
            TermKind::Prim => {
                let mut args = Vec::with_capacity(t.args.len());
                for a in &t.args {
                    args.push(ad_parse(a, locals, grads)?);
                }
                let mapped = match t.name.as_str() {
                    "fadd" => Some("add"),
                    "fsub" => Some("sub"),
                    "fmul" => Some("mul"),
                    "fdiv" => Some("div"),
                    "fneg" => Some("neg"),
                    "∧" | "&&" => Some("and"),
                    "∨" | "||" => Some("or"),
                    _ => None,
                };
                if let Some(op) = mapped
                    && ((op == "neg" && args.len() == 1) || (op != "neg" && args.len() == 2))
                {
                    return Ok(AdNode {
                        op,
                        text: String::new(),
                        val: 0.0,
                        args,
                    });
                }
                if let Some(c) = ad_compare(&t.name)
                    && args.len() == 2
                {
                    return Ok(AdNode {
                        op: "cmp",
                        text: c.to_string(),
                        val: 0.0,
                        args,
                    });
                }
                if (t.name == "=" || t.name == "≠")
                    && args.len() == 2
                    && args[1].op == "bool"
                {
                    return Ok(AdNode {
                        op: "cmp",
                        text: t.name.clone(),
                        val: 0.0,
                        args,
                    });
                }
                Err(bad(&format!("the operator {}", t.name)))
            }
            TermKind::Let => {
                if t.args.len() != 2
                    || t.binds.len() != 1
                    || !t.binds[0]
                        .ty
                        .as_deref()
                        .is_some_and(|ty| ty.kind == TermKind::Con && ty.name == "Float")
                {
                    return Err(bad("a binding of a non-Float value"));
                }
                let v = ad_parse(&t.args[0], locals, grads)?;
                let inner = bound_names(locals, &t.binds);
                let body = ad_parse(&t.args[1], &inner, grads)?;
                Ok(AdNode {
                    op: "let",
                    text: t.binds[0].name.clone(),
                    val: 0.0,
                    args: vec![v, body],
                })
            }
            TermKind::If => {
                if t.args.len() != 3 {
                    return Err(bad("this conditional"));
                }
                let mut args = Vec::with_capacity(3);
                for a in &t.args {
                    args.push(ad_parse(a, locals, grads)?);
                }
                Ok(AdNode {
                    op: "if",
                    text: String::new(),
                    val: 0.0,
                    args,
                })
            }
            TermKind::App => {
                let Some(callee) = t.args.first() else {
                    return Err(bad("this call"));
                };
                if callee.kind == TermKind::Var
                    && callee.name == "float_of_int"
                    && t.args.len() == 2
                    && t.args[1].kind == TermKind::Lit
                    && t.args[1].name == "int"
                {
                    let v: i64 = t.args[1]
                        .text
                        .parse()
                        .map_err(|_| bad(&format!("the literal {}", t.args[1].text)))?;
                    return Ok(AdNode {
                        op: "lit",
                        text: format!("{:.1}", v as f64),
                        val: v as f64,
                        args: Vec::new(),
                    });
                }
                let mut args = Vec::with_capacity(t.args.len().saturating_sub(1));
                for a in &t.args[1..] {
                    args.push(ad_parse(a, locals, grads)?);
                }
                if callee.kind == TermKind::Var && callee.name == "float_sqrt" && args.len() == 1 {
                    return Ok(AdNode {
                        op: "sqrt",
                        text: String::new(),
                        val: 0.0,
                        args,
                    });
                }
                if callee.kind == TermKind::Var
                    && let Some(g) = grads.get(&callee.name)
                    && args.len() == g.params.len()
                {
                    return Ok(AdNode {
                        op: "call",
                        text: callee.name.clone(),
                        val: 0.0,
                        args,
                    });
                }
                Err(bad("this call"))
            }
            _ => Err(bad("this expression")),
        }
    }

    fn ad_eval(
        n: &AdNode,
        env: &DetHashMap<String, f64>,
        grads: &DetHashMap<String, AdFunc>,
    ) -> f64 {
        let ev = |i: usize| ad_eval(&n.args[i], env, grads);
        let truth = |b: bool| if b { 1.0 } else { 0.0 };
        match n.op {
            "lit" => n.val,
            "bool" => truth(n.text == "true"),
            "var" => env.get(&n.text).copied().unwrap_or(0.0),
            "add" => ev(0) + ev(1),
            "sub" => ev(0) - ev(1),
            "mul" => ev(0) * ev(1),
            "div" => ev(0) / ev(1),
            "neg" => -ev(0),
            "sqrt" => ev(0).sqrt(),
            "and" => truth(ev(0) != 0.0 && ev(1) != 0.0),
            "or" => truth(ev(0) != 0.0 || ev(1) != 0.0),
            "cmp" => {
                let (a, b) = (ev(0), ev(1));
                match n.text.as_str() {
                    "<" => truth(a < b),
                    "≤" => truth(a <= b),
                    ">" => truth(a > b),
                    "≥" => truth(a >= b),
                    "=" => truth(a == b),
                    _ => truth(a != b),
                }
            }
            "let" => {
                let mut inner = env.clone();
                inner.insert(n.text.clone(), ev(0));
                ad_eval(&n.args[1], &inner, grads)
            }
            "if" => {
                if ev(0) != 0.0 {
                    ev(1)
                } else {
                    ev(2)
                }
            }
            "call" => {
                let g = &grads[&n.text];
                let mut inner = det_map();
                for (i, p) in g.params.iter().enumerate() {
                    inner.insert(p.clone(), ev(i));
                }
                ad_eval(g.body.as_ref().unwrap(), &inner, grads)
            }
            _ => 0.0,
        }
    }

    fn ad_print(n: &AdNode) -> String {
        let p = |i: usize| ad_print(&n.args[i]);
        match n.op {
            "lit" | "var" | "bool" => n.text.clone(),
            "add" => format!("({} + {})", p(0), p(1)),
            "sub" => format!("({} - {})", p(0), p(1)),
            "mul" => format!("({} * {})", p(0), p(1)),
            "div" => format!("({} / {})", p(0), p(1)),
            "and" => format!("({} ∧ {})", p(0), p(1)),
            "or" => format!("({} ∨ {})", p(0), p(1)),
            "cmp" => format!("({} {} {})", p(0), n.text, p(1)),
            "neg" => format!("(- {})", p(0)),
            "sqrt" => format!("(float_sqrt {})", p(0)),
            "let" => format!("(let {} = {} in {})", n.text, p(0), p(1)),
            "if" => format!("(if {} then {} else {})", p(0), p(1), p(2)),
            "call" => {
                let mut parts = vec![n.text.clone()];
                for i in 0..n.args.len() {
                    parts.push(p(i));
                }
                format!("({})", parts.join(" "))
            }
            _ => String::new(),
        }
    }

    fn ad_names(n: &AdNode, out: &mut DetHashSet<String>) {
        if n.op == "var" || n.op == "let" {
            out.insert(n.text.clone());
        }
        for a in &n.args {
            ad_names(a, out);
        }
    }

    struct JvpEmitter<'a> {
        prefix: String,
        fresh: usize,
        lets: Vec<String>,
        tan: DetHashMap<String, String>,
        grads: &'a DetHashMap<String, AdFunc>,
    }

    impl<'a> JvpEmitter<'a> {
        fn bind(&mut self, expr: String) -> String {
            self.fresh += 1;
            let name = format!("{}{}", self.prefix, self.fresh);
            self.lets.push(format!("let {name} = {expr} in "));
            name
        }

        fn block(&self, result: &str) -> String {
            format!("({}{result})", self.lets.join(""))
        }

        fn cond(&mut self, n: &AdNode) -> String {
            match n.op {
                "bool" => n.text.clone(),
                "and" => format!("({} ∧ {})", self.cond(&n.args[0]), self.cond(&n.args[1])),
                "or" => format!("({} ∨ {})", self.cond(&n.args[0]), self.cond(&n.args[1])),
                "cmp" => {
                    if n.args[1].op == "bool" {
                        format!("({} {} {})", self.cond(&n.args[0]), n.text, n.args[1].text)
                    } else {
                        let (a, _) = self.expr(&n.args[0]);
                        let (b, _) = self.expr(&n.args[1]);
                        format!("({a} {} {b})", n.text)
                    }
                }
                _ => String::new(),
            }
        }

        fn expr(&mut self, n: &AdNode) -> (String, String) {
            match n.op {
                "lit" => (n.text.clone(), String::new()),
                "var" => (
                    n.text.clone(),
                    self.tan.get(&n.text).cloned().unwrap_or_default(),
                ),
                "add" | "sub" => {
                    let (a, da) = self.expr(&n.args[0]);
                    let (b, db) = self.expr(&n.args[1]);
                    let op = if n.op == "add" { "+" } else { "-" };
                    let p = self.bind(format!("{a} {op} {b}"));
                    match (da.is_empty(), db.is_empty()) {
                        (true, true) => (p, String::new()),
                        (false, true) => (p, da),
                        (true, false) if n.op == "add" => (p, db),
                        (true, false) => {
                            let t = self.bind(format!("(- {db})"));
                            (p, t)
                        }
                        (false, false) => {
                            let t = self.bind(format!("{da} {op} {db}"));
                            (p, t)
                        }
                    }
                }
                "mul" => {
                    let (a, da) = self.expr(&n.args[0]);
                    let (b, db) = self.expr(&n.args[1]);
                    let p = self.bind(format!("{a} * {b}"));
                    match (da.is_empty(), db.is_empty()) {
                        (true, true) => (p, String::new()),
                        (false, true) => {
                            let t = self.bind(format!("{da} * {b}"));
                            (p, t)
                        }
                        (true, false) => {
                            let t = self.bind(format!("{a} * {db}"));
                            (p, t)
                        }
                        (false, false) => {
                            let t = self.bind(format!("{da} * {b} + {a} * {db}"));
                            (p, t)
                        }
                    }
                }
                "div" => {
                    let (a, da) = self.expr(&n.args[0]);
                    let (b, db) = self.expr(&n.args[1]);
                    let p = self.bind(format!("{a} / {b}"));
                    match (da.is_empty(), db.is_empty()) {
                        (true, true) => (p, String::new()),
                        (false, true) => {
                            let t = self.bind(format!("{da} / {b}"));
                            (p, t)
                        }
                        (true, false) => {
                            let t = self.bind(format!("(- ({p} * {db})) / {b}"));
                            (p, t)
                        }
                        (false, false) => {
                            let t = self.bind(format!("({da} - {p} * {db}) / {b}"));
                            (p, t)
                        }
                    }
                }
                "neg" => {
                    let (a, da) = self.expr(&n.args[0]);
                    let p = self.bind(format!("(- {a})"));
                    if da.is_empty() {
                        (p, String::new())
                    } else {
                        let t = self.bind(format!("(- {da})"));
                        (p, t)
                    }
                }
                "sqrt" => {
                    let (a, da) = self.expr(&n.args[0]);
                    let p = self.bind(format!("float_sqrt {a}"));
                    if da.is_empty() {
                        (p, String::new())
                    } else {
                        let t = self.bind(format!("{da} / (2.0 * {p})"));
                        (p, t)
                    }
                }
                "call" => {
                    let jvp_name = self.grads[&n.text].jvp.clone();
                    let mut args = Vec::new();
                    let mut tans = Vec::new();
                    let mut zero = true;
                    for a in &n.args {
                        let (x, dx) = self.expr(a);
                        args.push(x);
                        if dx.is_empty() {
                            tans.push("0.0".to_string());
                        } else {
                            zero = false;
                            tans.push(dx);
                        }
                    }
                    let p = self.bind(format!("{} {}", n.text, args.join(" ")));
                    if zero {
                        (p, String::new())
                    } else {
                        let t = self.bind(format!(
                            "{jvp_name} {} {}",
                            args.join(" "),
                            tans.join(" ")
                        ));
                        (p, t)
                    }
                }
                "let" => {
                    let (v, dv) = self.expr(&n.args[0]);
                    self.lets.push(format!("let {} = {v} in ", n.text));
                    self.tan.insert(n.text.clone(), dv);
                    self.expr(&n.args[1])
                }
                "if" => {
                    let c = self.cond(&n.args[0]);
                    let mut then_e = JvpEmitter {
                        prefix: self.prefix.clone(),
                        fresh: self.fresh,
                        lets: Vec::new(),
                        tan: self.tan.clone(),
                        grads: self.grads,
                    };
                    let (p1, d1) = then_e.expr(&n.args[1]);
                    self.fresh = then_e.fresh;
                    let mut els_e = JvpEmitter {
                        prefix: self.prefix.clone(),
                        fresh: self.fresh,
                        lets: Vec::new(),
                        tan: self.tan.clone(),
                        grads: self.grads,
                    };
                    let (p2, d2) = els_e.expr(&n.args[2]);
                    self.fresh = els_e.fresh;
                    let p = self.bind(format!(
                        "if {c} then {} else {}",
                        then_e.block(&p1),
                        els_e.block(&p2)
                    ));
                    if d1.is_empty() && d2.is_empty() {
                        (p, String::new())
                    } else {
                        let d1s = if d1.is_empty() { "0.0" } else { d1.as_str() };
                        let d2s = if d2.is_empty() { "0.0" } else { d2.as_str() };
                        let t = self.bind(format!(
                            "if {c} then {} else {}",
                            then_e.block(d1s),
                            els_e.block(d2s)
                        ));
                        (p, t)
                    }
                }
                _ => (String::new(), String::new()),
            }
        }
    }

    fn is_ad_effect(d: &Decl) -> bool {
        d.kind == "effect"
            && d.name == "AD"
            && d.has_attr("native")
            && d.ops.len() == 2
            && d.ops.iter().all(|op| op.name == "jvp" || op.name == "jvp2")
    }

    fn is_ad_label(l: &str) -> bool {
        matches!(l, "AD" | "AD.jvp" | "AD.jvp2")
    }

    fn replace_jvp(
        md: &mut ModuleData,
        grads: &DetHashMap<String, AdFunc>,
    ) -> Result<(), CoreDiagnostic> {
        if !md.decls.iter().any(is_ad_effect) {
            return Ok(());
        }
        let by_name: DetHashMap<String, Decl> = md
            .decls
            .iter()
            .map(|d| (d.name.clone(), d.clone()))
            .collect();
        fn rw(
            t: &Term,
            grads: &DetHashMap<String, AdFunc>,
            by_name: &DetHashMap<String, Decl>,
        ) -> Result<Term, CoreDiagnostic> {
            if t.kind == TermKind::Perform && is_ad_label(&t.name) {
                let Some(first) = t.args.first() else {
                    return Err(diagnostic(
                        DIAG,
                        t.span,
                        format!("{} differentiates a @[grad] function named at the operation", t.name),
                    ));
                };
                if first.kind != TermKind::Var || !grads.contains_key(&first.name) {
                    return Err(diagnostic(
                        DIAG,
                        t.span,
                        format!("{} differentiates a @[grad] function named at the operation", t.name),
                    ));
                }
                let f = &grads[&first.name];
                if t.args.len() - 1 != 2 * f.params.len() {
                    return Err(diagnostic(
                        DIAG,
                        t.span,
                        format!(
                            "{} takes {}'s {} parameters and as many tangents",
                            t.name,
                            f.decl.name,
                            f.params.len()
                        ),
                    ));
                }
                let mut args = Vec::with_capacity(t.args.len() - 1);
                for a in &t.args[1..] {
                    args.push(rw(a, grads, by_name)?);
                }
                let mut call = call_fn(&by_name[&f.jvp], t.span, args);
                call.ty = t.ty.clone();
                call.effect = Row::empty();
                return Ok(call);
            }
            let mut c = t.clone();
            for a in &mut c.args {
                *a = rw(a, grads, by_name)?;
            }
            for k in &mut c.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(rw(body, grads, by_name)?));
                }
            }
            Ok(c)
        }
        for d in &mut md.decls {
            if let Some(body) = d.body.as_deref() {
                d.body = Some(Box::new(rw(body, grads, &by_name)?));
            }
        }
        for l in ["AD", "AD.jvp", "AD.jvp2"] {
            replace_label_in_module(md, l, &Row::empty());
        }
        md.decls.retain(|d| !is_ad_effect(d));
        Ok(())
    }

    fn differentiate(v: &DomainView) -> Result<(ModuleData, Vec<JsonValue>), DomainError> {
        let decls = v.attributed("grad");
        let mut out = (*v.data).clone();
        if decls.is_empty() {
            replace_jvp(&mut out, &det_map())?;
            return Ok((out, Vec::new()));
        }
        let mut grads: DetHashMap<String, AdFunc> = det_map();
        let mut names_order: Vec<String> = Vec::new();
        let mut reserved_jvp: DetHashSet<String> = det_set();
        for d in decls {
            if d.kind != "fn"
                || d.body.is_none()
                || !d
                    .result
                    .as_deref()
                    .is_some_and(|r| r.kind == TermKind::Con && r.name == "Float")
            {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!("@[grad] {} is not a function returning Float", d.name),
                )
                .into());
            }
            let mut params = Vec::new();
            for p in &d.params {
                if p.mult == Mult::Erased
                    || !p
                        .ty
                        .as_deref()
                        .is_some_and(|t| t.kind == TermKind::Con && t.name == "Float")
                {
                    return Err(diagnostic(
                        DIAG,
                        d.span,
                        format!("@[grad] {}: parameter {} is not a Float", d.name, p.name),
                    )
                    .into());
                }
                params.push(p.name.clone());
            }
            let mut jvp = format!("{}_jvp", d.name);
            let mut k = 2usize;
            while fresh_name(&out, &jvp) != jvp
                || grads.contains_key(&jvp)
                || reserved_jvp.contains(&jvp)
            {
                jvp = format!("{}_jvp{k}", d.name);
                k += 1;
            }
            reserved_jvp.insert(jvp.clone());
            names_order.push(d.name.clone());
            grads.insert(
                d.name.clone(),
                AdFunc {
                    decl: d.clone(),
                    params,
                    body: None,
                    jvp,
                },
            );
        }
        for name in &names_order {
            let decl = grads[name].decl.clone();
            let locals = bound_names(&det_set(), &decl.params);
            let body = ad_parse(decl.body.as_deref().unwrap(), &locals, &grads)?;
            grads.get_mut(name).unwrap().body = Some(body);
        }
        // Topological sort callees first
        let mut state: DetHashMap<String, u8> = det_map();
        let mut topo: Vec<String> = Vec::new();
        fn visit(
            name: &str,
            grads: &DetHashMap<String, AdFunc>,
            state: &mut DetHashMap<String, u8>,
            topo: &mut Vec<String>,
        ) -> Result<(), CoreDiagnostic> {
            match state.get(name).copied().unwrap_or(0) {
                1 => {
                    return Err(diagnostic(
                        DIAG,
                        grads[name].decl.span,
                        format!(
                            "@[grad] {name} is recursive: ad-lower differentiates non-recursive functions"
                        ),
                    ));
                }
                2 => return Ok(()),
                _ => {}
            }
            state.insert(name.to_string(), 1);
            fn walk_calls(
                n: &AdNode,
                grads: &DetHashMap<String, AdFunc>,
                state: &mut DetHashMap<String, u8>,
                topo: &mut Vec<String>,
            ) -> Result<(), CoreDiagnostic> {
                if n.op == "call" {
                    visit(&n.text, grads, state, topo)?;
                }
                for a in &n.args {
                    walk_calls(a, grads, state, topo)?;
                }
                Ok(())
            }
            walk_calls(grads[name].body.as_ref().unwrap(), grads, state, topo)?;
            state.insert(name.to_string(), 2);
            topo.push(name.to_string());
            Ok(())
        }
        for name in &names_order {
            visit(name, &grads, &mut state, &mut topo)?;
        }

        let mut src = String::from("module ad::generated where\n");
        for name in &topo {
            let f = &grads[name];
            let ps: Vec<String> = f.params.iter().map(|p| format!("({p} : Float)")).collect();
            src.push_str(&format!(
                "  total fn {} {} : Float = {}\n\n",
                f.decl.name,
                ps.join(" "),
                ad_print(f.body.as_ref().unwrap())
            ));
        }
        for name in &topo {
            let f = &grads[name];
            let mut used = det_set();
            for p in &f.params {
                used.insert(p.clone());
            }
            ad_names(f.body.as_ref().unwrap(), &mut used);
            let prefix = fresh_prefix("ad", &used);
            let tan_prefix = fresh_prefix("tan_", &used);
            let mut tan = det_map();
            let mut params = Vec::new();
            for p in &f.params {
                params.push(format!("({p} : Float)"));
            }
            for p in &f.params {
                let tp = format!("{tan_prefix}{p}");
                tan.insert(p.clone(), tp.clone());
                params.push(format!("({tp} : Float)"));
            }
            let mut e = JvpEmitter {
                prefix,
                fresh: 0,
                lets: Vec::new(),
                tan,
                grads: &grads,
            };
            let (_, mut d_str) = e.expr(f.body.as_ref().unwrap());
            if d_str.is_empty() {
                d_str = "0.0".to_string();
            }
            src.push_str(&format!(
                "  total fn {} {} : Float\n    = {}\n\n",
                f.jvp,
                params.join(" "),
                e.block(&d_str)
            ));
        }

        const AD_POINTS: &[f64] = &[0.7, 1.3, 2.9, -1.7, 4.1];
        let mut record = Vec::new();
        for name in &topo {
            let (jvp_name, span, f_params, f_body) = {
                let f = &grads[name];
                (
                    f.jvp.clone(),
                    f.decl.span,
                    f.params.clone(),
                    f.body.clone().unwrap(),
                )
            };
            let gen_decls = generate_decls(&src, span, &[jvp_name.as_str()]).map_err(|e| {
                DomainError::Message(format!("fusion: the derivative of {name}: {e}"))
            })?;
            let jvp_decl = gen_decls[0].clone();
            let jvp_params: Vec<String> = jvp_decl.params.iter().map(|p| p.name.clone()).collect();
            let locals = bound_names(&det_set(), &jvp_decl.params);
            let jvp_body = ad_parse(jvp_decl.body.as_deref().unwrap(), &locals, &grads).map_err(
                |e| {
                    DomainError::Message(format!(
                        "fusion: the derivative of {name} does not read back: {e}"
                    ))
                },
            )?;
            grads.insert(
                jvp_name.clone(),
                AdFunc {
                    decl: jvp_decl.clone(),
                    params: jvp_params.clone(),
                    body: Some(jvp_body.clone()),
                    jvp: String::new(),
                },
            );
            let mut checked = 0usize;
            let n = f_params.len();
            for k in 0..AD_POINTS.len() {
                let mut env = det_map();
                for (i, p) in f_params.iter().enumerate() {
                    env.insert(p.clone(), AD_POINTS[(k + i) % AD_POINTS.len()]);
                }
                for dir in 0..n {
                    let mut jenv = det_map();
                    for (i, p) in f_params.iter().enumerate() {
                        jenv.insert(p.clone(), env[p]);
                        jenv.insert(jvp_params[n + i].clone(), 0.0);
                    }
                    jenv.insert(jvp_params[n + dir].clone(), 1.0);
                    let got = ad_eval(&jvp_body, &jenv, &grads);
                    let x = env[&f_params[dir]];
                    let h = 1e-6 * x.abs().max(1.0);
                    let mut e_hi = env.clone();
                    e_hi.insert(f_params[dir].clone(), x + h);
                    let mut e_lo = env.clone();
                    e_lo.insert(f_params[dir].clone(), x - h);
                    let want = (ad_eval(&f_body, &e_hi, &grads) - ad_eval(&f_body, &e_lo, &grads))
                        / (2.0 * h);
                    if !want.is_finite() || !got.is_finite() {
                        continue;
                    }
                    if (got - want).abs() > 1e-4 * want.abs().max(1.0) {
                        return Err(diagnostic(
                            DIAG,
                            span,
                            format!(
                                "the derivative of {name} along {} is {got}, finite differences give {want}",
                                f_params[dir]
                            ),
                        )
                        .into());
                    }
                    checked += 1;
                }
            }
            out.decls.push(jvp_decl);
            record.push(json!({
                "decl": name,
                "derivative": jvp_name,
                "params": f_params,
                "finite_difference_checks": checked as u64
            }));
        }
        replace_jvp(&mut out, &grads)?;
        Ok((out, record))
    }

    fn pass_ad_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let (out, rec) = differentiate(v)?;
        if rec.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_transform(JsonValue::Array(rec), out)))
    }

    // --- Software Fault Isolation (`sfi-lower`) ---

    fn sfi_spec(name: &str) -> Option<&'static [(usize, &'static str)]> {
        match name {
            "array_get" | "array_set" => Some(&[(1, "array_len")]),
            "matrix_get" | "matrix_set" => Some(&[(1, "matrix_rows"), (2, "matrix_cols")]),
            _ => None,
        }
    }

    fn accesses_mem(t: &Term) -> bool {
        let mut found = false;
        walk_term(t, &mut |x| {
            if sfi_spec(callee_name(x)).is_some() {
                found = true;
            }
        });
        found
    }

    fn pass_sfi_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let decls = v.attributed("sfi");
        if decls.is_empty() {
            return Ok(None);
        }
        let mut sandboxed = det_set();
        for d in &decls {
            if d.kind != "fn" || d.body.is_none() {
                return Err(
                    diagnostic(DIAG, d.span, format!("@[sfi] {} is not a function", d.name)).into(),
                );
            }
            sandboxed.insert(d.name.clone());
        }
        let mut reach: DetHashMap<String, bool> = det_map();
        fn reaches(v: &DomainView, name: &str, reach: &mut DetHashMap<String, bool>) -> bool {
            if let Some(&r) = reach.get(name) {
                return r;
            }
            reach.insert(name.to_string(), false);
            let Some(d) = v.decl(name) else {
                return false;
            };
            let Some(body) = d.body.as_deref() else {
                return false;
            };
            let mut r = accesses_mem(body);
            let mut callees = Vec::new();
            walk_term(body, &mut |x| {
                if x.kind == TermKind::Var
                    && x.name != name
                    && v.decl(&x.name).is_some_and(|c| c.kind == "fn")
                {
                    callees.push(x.name.clone());
                }
            });
            for c in callees {
                if reaches(v, &c, reach) {
                    r = true;
                }
            }
            reach.insert(name.to_string(), r);
            r
        }
        for d in &decls {
            let mut err: Option<CoreDiagnostic> = None;
            walk_term(d.body.as_deref().unwrap(), &mut |x| {
                if err.is_some() || x.kind != TermKind::Var || sandboxed.contains(&x.name) {
                    return;
                }
                if v.decl(&x.name).is_some_and(|c| c.kind == "fn") && reaches(v, &x.name, &mut reach)
                {
                    err = Some(diagnostic(
                        DIAG,
                        x.span,
                        format!(
                            "@[sfi] {} calls {}, which accesses memory outside the sandbox: mark it @[sfi]",
                            d.name, x.name
                        ),
                    ));
                }
            });
            if let Some(e) = err {
                return Err(e.into());
            }
        }
        let mut out = (*v.data).clone();
        let mask = fresh_name(&out, "sfiMask");
        let src = format!(
            "module sfi::generated where\n  total fn {mask} (i : Int) (n : Int) : Int\n    = if 0 ≤ i ∧ i < n then i else if n ≤ 0 then i else (let r = i % n in if r < 0 then r + n else r)\n\n  total fn probe (a : Array Int) (m : Matrix) : Int = array_len a + matrix_rows m + matrix_cols m\n"
        );
        let gen_decls = generate_decls(&src, decls[0].span, &[mask.as_str(), "probe"])
            .map_err(|e| DomainError::Message(format!("fusion: the sandbox guard: {e}")))?;
        let mask_decl = gen_decls[0].clone();
        let mut lengths: DetHashMap<String, Term> = det_map();
        if let Some(pb) = gen_decls[1].body.as_deref() {
            walk_term(pb, &mut |x| {
                let n = callee_name(x);
                if matches!(n, "array_len" | "matrix_rows" | "matrix_cols") {
                    lengths.insert(n.to_string(), x.args[0].clone());
                }
            });
        }
        let orig_len = out.decls.len();
        out.decls.push(mask_decl.clone());

        fn guard_term(
            t: &Term,
            mask: &Decl,
            lengths: &DetHashMap<String, Term>,
            count: &mut usize,
        ) -> Term {
            if t.is_type() {
                return t.clone();
            }
            let mut c = t.clone();
            for a in &mut c.args {
                *a = guard_term(a, mask, lengths, count);
            }
            for k in &mut c.cases {
                if let Some(body) = k.body.as_deref() {
                    k.body = Some(Box::new(guard_term(body, mask, lengths, count)));
                }
            }
            let cname = callee_name(&c).to_string();
            let Some(spec) = sfi_spec(&cname) else {
                return c;
            };
            let erased = if matches!(cname.as_str(), "array_get" | "array_set")
                && !builtin_stripped(&cname, c.args.len().saturating_sub(1))
            {
                1usize
            } else {
                0usize
            };
            if c.args.len() <= 1 + erased {
                return c;
            }
            let obj = c.args[1 + erased].clone();
            let ty_args = c.args[1..1 + erased].to_vec();
            for &(idx_pos, len_fn) in spec {
                let pos = 1 + erased + idx_pos;
                if pos >= c.args.len() {
                    continue;
                }
                let mut len_args = vec![lengths[len_fn].clone()];
                len_args.extend(ty_args.iter().cloned());
                len_args.push(obj.clone());
                let length = Term {
                    kind: TermKind::App,
                    args: len_args,
                    ty: Some(Box::new(int_con(t.span))),
                    span: t.span,
                    ..Term::default()
                };
                c.args[pos] = call_fn(mask, t.span, vec![c.args[pos].clone(), length]);
            }
            *count += 1;
            c
        }

        let mut record = Vec::new();
        for d in &mut out.decls[..orig_len] {
            if !sandboxed.contains(&d.name) {
                continue;
            }
            let mut n = 0usize;
            if let Some(body) = d.body.as_deref() {
                d.body = Some(Box::new(guard_term(body, &mask_decl, &lengths, &mut n)));
            }
            record.push(json!({ "decl": d.name, "guarded": n as u64 }));
        }
        Ok(Some(outcome_transform(JsonValue::Array(record), out)))
    }

    // --- Tensor Lowering (`tensor-lower`) ---

    fn tensor_op(name: &str) -> Option<&'static str> {
        match name {
            "matrix_add" => Some("add"),
            "matrix_sub" => Some("sub"),
            "matrix_mul" => Some("mul"),
            "matrix_transpose" => Some("transpose"),
            "matrix_scale" => Some("scale"),
            _ => None,
        }
    }

    struct TNode {
        op: &'static str,
        leaf: usize,
        args: Vec<TNode>,
        factor: usize,
        mul: usize,
    }

    struct TensorSource {
        params: Vec<String>,
        names: Vec<String>,
        args: Vec<Term>,
        muls: Vec<(usize, TNode, TNode)>,
        name: String,
    }

    impl TensorSource {
        fn tree(&mut self, t: &Term) -> TNode {
            let Some(op) = tensor_op(callee_name(t)) else {
                self.args.push(t.clone());
                let name = format!("m{}", self.args.len());
                self.params.push(format!("({name} : Matrix)"));
                self.names.push(name);
                return TNode {
                    op: "leaf",
                    leaf: self.args.len() - 1,
                    args: Vec::new(),
                    factor: 0,
                    mul: 0,
                };
            };
            let mut factor = 0usize;
            let mut rem = &t.args[1..];
            if op == "scale" {
                self.args.push(rem[0].clone());
                let name = format!("k{}", self.args.len());
                self.params.push(format!("({name} : Int)"));
                self.names.push(name);
                factor = self.args.len() - 1;
                rem = &rem[1..];
            }
            let children: Vec<TNode> = rem.iter().map(|a| self.tree(a)).collect();
            let mut mul = 0usize;
            if op == "mul" {
                mul = self.muls.len() + 1;
                self.muls.push((
                    mul,
                    clone_tnode(&children[0]),
                    clone_tnode(&children[1]),
                ));
            }
            TNode {
                op,
                leaf: 0,
                args: children,
                factor,
                mul,
            }
        }

        fn dims(&self, n: &TNode) -> (String, String) {
            match n.op {
                "leaf" => {
                    let m = &self.names[n.leaf];
                    (format!("(matrix_rows {m})"), format!("(matrix_cols {m})"))
                }
                "transpose" => {
                    let (r, c) = self.dims(&n.args[0]);
                    (c, r)
                }
                "mul" => {
                    let (r, _) = self.dims(&n.args[0]);
                    let (_, c) = self.dims(&n.args[1]);
                    (r, c)
                }
                _ => self.dims(&n.args[0]),
            }
        }

        fn shapes(&self, n: &TNode, out: &mut Vec<String>) {
            for a in &n.args {
                self.shapes(a, out);
            }
            match n.op {
                "add" | "sub" => {
                    let (r1, c1) = self.dims(&n.args[0]);
                    let (r2, c2) = self.dims(&n.args[1]);
                    out.push(format!("{r1} = {r2}"));
                    out.push(format!("{c1} = {c2}"));
                }
                "mul" => {
                    let (_, c1) = self.dims(&n.args[0]);
                    let (r2, _) = self.dims(&n.args[1]);
                    out.push(format!("{c1} = {r2}"));
                }
                _ => {}
            }
        }

        fn elem(&self, n: &TNode, i: &str, j: &str) -> String {
            match n.op {
                "leaf" => format!("(matrix_get {} {i} {j})", self.names[n.leaf]),
                "add" => format!("({} +% {})", self.elem(&n.args[0], i, j), self.elem(&n.args[1], i, j)),
                "sub" => format!("({} -% {})", self.elem(&n.args[0], i, j), self.elem(&n.args[1], i, j)),
                "transpose" => self.elem(&n.args[0], j, i),
                "scale" => format!("({} *% {})", self.names[n.factor], self.elem(&n.args[0], i, j)),
                _ => {
                    let (_, inner) = self.dims(&n.args[0]);
                    format!(
                        "({}{} {} {i} {j} 0 {inner} 0)",
                        self.name,
                        n.mul,
                        self.names.join(" ")
                    )
                }
            }
        }
    }

    fn clone_tnode(n: &TNode) -> TNode {
        TNode {
            op: n.op,
            leaf: n.leaf,
            args: n.args.iter().map(clone_tnode).collect(),
            factor: n.factor,
            mul: n.mul,
        }
    }

    fn pass_tensor_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        struct Lowerer<'a> {
            purity: Purity<'a>,
            out: ModuleData,
            lowers: Vec<JsonValue>,
        }
        impl<'a> Lowerer<'a> {
            fn pure_index(&mut self, t: &Term) -> bool {
                let (s, ok) = self.purity.term(t, &det_set());
                ok && s.none()
            }
            fn rewrite(&mut self, decl: &str, t: &Term) -> Result<Term, String> {
                if t.is_type() {
                    return Ok(t.clone());
                }
                if callee_name(t) == "matrix_get"
                    && t.args.len() == 4
                    && tensor_op(callee_name(&t.args[1])).is_some()
                    && self.pure_index(&t.args[2])
                    && self.pure_index(&t.args[3])
                {
                    return self.lower(decl, t);
                }
                let mut c = t.clone();
                for a in &mut c.args {
                    *a = self.rewrite(decl, a)?;
                }
                for k in &mut c.cases {
                    if let Some(body) = k.body.as_deref() {
                        k.body = Some(Box::new(self.rewrite(decl, body)?));
                    }
                }
                Ok(c)
            }
            fn lower(&mut self, decl: &str, t: &Term) -> Result<Term, String> {
                let name = fresh_family(
                    &self.out,
                    "tensorElem",
                    &["Mul1", "Mul2", "Mul3", "Mul4", "Mul5", "Mul6", "Mul7", "Mul8"],
                );
                let mut s = TensorSource {
                    params: Vec::new(),
                    names: Vec::new(),
                    args: Vec::new(),
                    muls: Vec::new(),
                    name: format!("{name}Mul"),
                };
                let root = s.tree(&t.args[1]);
                if s.muls.len() > 8 {
                    return Ok(t.clone());
                }
                let (rows, cols) = s.dims(&root);
                let mut conds = Vec::new();
                s.shapes(&root, &mut conds);
                conds.extend([
                    "0 ≤ i".to_string(),
                    format!("i < {rows}"),
                    "0 ≤ j".to_string(),
                    format!("j < {cols}"),
                ]);
                let all = s.params.join(" ");
                let mut src = String::from("module tensor::generated where\n");
                src.push_str(&format!(
                    "  total fn {name} {all} (i : Int) (j : Int) : Int\n    = if {} then {} else matrix_get {} (matrix_rows {}) 0\n\n",
                    conds.join(" ∧ "),
                    s.elem(&root, "i", "j"),
                    s.names[0],
                    s.names[0]
                ));
                let mut gen_names = vec![name.clone()];
                for (mul_id, lhs, rhs) in &s.muls {
                    let loop_name = format!("{}{mul_id}", s.name);
                    gen_names.push(loop_name.clone());
                    src.push_str(&format!(
                        "  total fn {loop_name} {all} (i : Int) (j : Int) (k : Int) (n : Int) (acc : Int) : Int\n    decreases n - k\n    = if n ≤ k then acc else {loop_name} {} i j (k + 1) n (acc +% {} *% {})\n\n",
                        s.names.join(" "),
                        s.elem(lhs, "i", "k"),
                        s.elem(rhs, "k", "j")
                    ));
                }
                let name_refs: Vec<&str> = gen_names.iter().map(String::as_str).collect();
                let gen_decls = generate_decls(&src, t.span, &name_refs).map_err(|e| {
                    format!("fusion: {decl}: the lowered matrix expression: {e}")
                })?;
                let entry_decl = gen_decls[0].clone();
                self.out.decls.extend(gen_decls);
                let mut args = Vec::with_capacity(s.args.len() + 2);
                for a in &s.args {
                    args.push(self.rewrite(decl, a)?);
                }
                args.push(t.args[2].clone());
                args.push(t.args[3].clone());
                let mut call = call_fn(&entry_decl, t.span, args);
                call.ty = t.ty.clone();
                call.effect = t.effect.clone();
                self.lowers.push(json!({
                    "decl": decl,
                    "loop_nest": name,
                    "products": s.muls.len() as u64
                }));
                Ok(call)
            }
        }
        let mut l = Lowerer {
            purity: Purity::new(v),
            out: (*v.data).clone(),
            lowers: Vec::new(),
        };
        let n = l.out.decls.len();
        for i in 0..n {
            let name = l.out.decls[i].name.clone();
            if name.contains("::") {
                continue;
            }
            let Some(body) = l.out.decls[i].body.as_deref().cloned() else {
                continue;
            };
            let rw = l.rewrite(&name, &body)?;
            l.out.decls[i].body = Some(Box::new(rw));
        }
        if l.lowers.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_transform(JsonValue::Array(l.lowers), l.out)))
    }

    // --- CRDT Law Check ---

    #[derive(Clone, PartialEq, Eq)]
    struct CrdtState {
        p: [i32; 2],
        n: [i32; 2],
        add: BTreeSet<String>,
        rem: BTreeSet<String>,
        ts: i32,
        val: i32,
    }

    fn crdt_merge(kind: &str, a: &CrdtState, b: &CrdtState) -> CrdtState {
        match kind {
            "gcounter" | "pncounter" => CrdtState {
                p: [a.p[0].max(b.p[0]), a.p[1].max(b.p[1])],
                n: [a.n[0].max(b.n[0]), a.n[1].max(b.n[1])],
                add: BTreeSet::new(),
                rem: BTreeSet::new(),
                ts: 0,
                val: 0,
            },
            "orset" => CrdtState {
                p: [0, 0],
                n: [0, 0],
                add: a.add.union(&b.add).cloned().collect(),
                rem: a.rem.union(&b.rem).cloned().collect(),
                ts: 0,
                val: 0,
            },
            _ => {
                if a.ts > b.ts || (a.ts == b.ts && a.val >= b.val) {
                    a.clone()
                } else {
                    b.clone()
                }
            }
        }
    }

    fn check_lib_crdt(decl: &str, kind: &str, span: Span) -> Result<usize, CoreDiagnostic> {
        let mut states = Vec::new();
        match kind {
            "gcounter" | "pncounter" => {
                for a in 0..3 {
                    for b in 0..3 {
                        for c in 0..2 {
                            states.push(CrdtState {
                                p: [a, b],
                                n: if kind == "pncounter" { [c, 1 - c] } else { [0, 0] },
                                add: BTreeSet::new(),
                                rem: BTreeSet::new(),
                                ts: 0,
                                val: 0,
                            });
                        }
                    }
                }
            }
            "orset" => {
                let tags = ["x#1", "x#2", "y#1"];
                for m in 0..(1usize << tags.len()) {
                    for r in 0..(1usize << tags.len()) {
                        if (r & !m) != 0 {
                            continue;
                        }
                        let mut add = BTreeSet::new();
                        let mut rem = BTreeSet::new();
                        for (i, &t) in tags.iter().enumerate() {
                            if (m >> i) & 1 == 1 {
                                add.insert(t.to_string());
                            }
                            if (r >> i) & 1 == 1 {
                                rem.insert(t.to_string());
                            }
                        }
                        states.push(CrdtState {
                            p: [0, 0],
                            n: [0, 0],
                            add,
                            rem,
                            ts: 0,
                            val: 0,
                        });
                    }
                }
            }
            "lww" => {
                for ts in 0..3 {
                    for val in 0..3 {
                        states.push(CrdtState {
                            p: [0, 0],
                            n: [0, 0],
                            add: BTreeSet::new(),
                            rem: BTreeSet::new(),
                            ts,
                            val,
                        });
                    }
                }
            }
            _ => {
                return Err(diagnostic(DIAG, span, format!("{decl}: unknown CRDT {kind:?}")));
            }
        }
        let mut checks = 0usize;
        for a in &states {
            if crdt_merge(kind, a, a) != *a {
                return Err(diagnostic(
                    DIAG,
                    span,
                    format!("{decl}: {kind} merge is not idempotent"),
                ));
            }
            for b in &states {
                let ab = crdt_merge(kind, a, b);
                if ab != crdt_merge(kind, b, a) {
                    return Err(diagnostic(
                        DIAG,
                        span,
                        format!("{decl}: {kind} merge is not commutative"),
                    ));
                }
                for c in &states {
                    if crdt_merge(kind, &ab, c) != crdt_merge(kind, a, &crdt_merge(kind, b, c)) {
                        return Err(diagnostic(
                            DIAG,
                            span,
                            format!("{decl}: {kind} merge is not associative"),
                        ));
                    }
                    checks += 1;
                }
            }
        }
        Ok(checks)
    }

    fn pass_crdt_law_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let mut record = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.op == "crdt" {
                    let kind = if ev.values.len() == 1
                        && ev.values[0].kind == ValueKind::Ctor
                        && ev.values[0].fields.is_empty()
                    {
                        match ev.values[0].ctor_base() {
                            "GCounter" => Some("gcounter"),
                            "PNCounter" => Some("pncounter"),
                            "ORSet" => Some("orset"),
                            "LWW" => Some("lww"),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let Some(kind) = kind else {
                        return Err(diagnostic(
                            DIAG,
                            ev.span,
                            format!("{}: crdt takes GCounter, PNCounter, ORSet or LWW", t.decl),
                        )
                        .into());
                    };
                    let n = check_lib_crdt(&t.decl, kind, ev.span)?;
                    record.push(json!({ "decl": t.decl, "crdt": kind, "laws_checked": n as u64 }));
                } else if ev.op == "merge" {
                    let ok_fn = ev.values.len() == 2 && ev.values[0].kind == ValueKind::Global;
                    let samples = if ok_fn {
                        crate::view::decode_list(&ev.values[1], DIAG, ev.span, "states")
                            .ok()
                            .and_then(|xs| {
                                let mut ints = Vec::with_capacity(xs.len());
                                for x in xs {
                                    if matches!(x.kind, ValueKind::Int | ValueKind::Nat) {
                                        ints.push(x.int);
                                    } else {
                                        return None;
                                    }
                                }
                                Some(ints)
                            })
                    } else {
                        None
                    };
                    let Some(samples) = samples else {
                        return Err(diagnostic(
                            DIAG,
                            ev.span,
                            format!("{}: merge takes a function and a constant list of states", t.decl),
                        )
                        .into());
                    };
                    let fn_name = &ev.values[0].name;
                    let eval_pair = |a: i64, b: i64| -> Result<i64, CoreDiagnostic> {
                        let app = call_var(
                            fn_name,
                            ev.span,
                            vec![int_lit(a, ev.span), int_lit(b, ev.span)],
                        );
                        let Some(r) = v.eval(&app) else {
                            return Err(diagnostic(
                                DIAG,
                                ev.span,
                                format!("{}: {fn_name} {a} {b} does not evaluate", t.decl),
                            ));
                        };
                        if !matches!(r.kind, ValueKind::Int | ValueKind::Nat) {
                            return Err(diagnostic(
                                DIAG,
                                ev.span,
                                format!("{}: {fn_name} {a} {b} does not evaluate", t.decl),
                            ));
                        }
                        Ok(r.int)
                    };
                    let mut laws_n = 0usize;
                    for &a in &samples {
                        let aa = eval_pair(a, a)?;
                        if aa != a {
                            return Err(diagnostic(
                                DIAG,
                                ev.span,
                                format!("{}: {fn_name} is not idempotent: {fn_name} {a} {a} = {aa}", t.decl),
                            )
                            .into());
                        }
                        for &b in &samples {
                            let ab = eval_pair(a, b)?;
                            let ba = eval_pair(b, a)?;
                            if ab != ba {
                                return Err(diagnostic(
                                    DIAG,
                                    ev.span,
                                    format!("{}: {fn_name} is not commutative on {a} and {b}", t.decl),
                                )
                                .into());
                            }
                            for &c in &samples {
                                let bc = eval_pair(b, c)?;
                                let l = eval_pair(ab, c)?;
                                let r = eval_pair(a, bc)?;
                                if l != r {
                                    return Err(diagnostic(
                                        DIAG,
                                        ev.span,
                                        format!(
                                            "{}: {fn_name} is not associative on {a}, {b} and {c}",
                                            t.decl
                                        ),
                                    )
                                    .into());
                                }
                                laws_n += 1;
                            }
                        }
                    }
                    record.push(json!({
                        "decl": t.decl,
                        "merge": fn_name,
                        "laws_checked": laws_n as u64
                    }));
                }
            }
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_checked(JsonValue::Array(record))))
    }

    // --- Weak Memory (`memory-model-check`, `litmus-gen`, `--emit litmus`) ---

    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    struct Instr {
        op: &'static str,
        loc: String,
        val: i64,
        reg: String,
    }

    struct LitmusProgram {
        decl: String,
        span: Span,
        threads: Vec<Vec<Instr>>,
        names: Vec<String>,
        fns: Vec<String>,
        forbid: String,
    }

    fn extract_litmus(v: &DomainView) -> Result<Vec<LitmusProgram>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in v.attributed("litmus") {
            let mut g = LitmusProgram {
                decl: d.name.clone(),
                span: d.span,
                threads: Vec::new(),
                names: Vec::new(),
                fns: Vec::new(),
                forbid: String::new(),
            };
            let mut err: Option<CoreDiagnostic> = None;
            if let Some(body) = d.body.as_deref() {
                walk_term(body, &mut |t| {
                    if err.is_some() || callee_name(t) != "spawn" || t.args.len() < 2 {
                        return;
                    }
                    let fn_decl = thread_fn(v, &t.args[1]);
                    let Some(fn_decl) = fn_decl else {
                        err = Some(diagnostic(
                            WEAKMEM_DIAG,
                            t.span,
                            format!("{}: a litmus thread is a function, or a closure calling one", d.name),
                        ));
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
                    WEAKMEM_DIAG,
                    d.span,
                    format!("{}: a litmus test spawns at least two threads", d.name),
                ));
            }
            if let Some(args) = d.attr_args("forbid") {
                let mut vals = Vec::with_capacity(args.len());
                for x in &args {
                    let n: i64 = x.parse().map_err(|e| {
                        diagnostic(WEAKMEM_DIAG, d.span, format!("{}: forbid({x}): {e}", d.name))
                    })?;
                    vals.push(n);
                }
                g.forbid = g.outcome_of(&vals)?;
            }
            out.push(g);
        }
        Ok(out)
    }

    fn thread_fn<'a>(v: &'a DomainView, t: &Term) -> Option<&'a Decl> {
        if t.kind == TermKind::Var {
            return v.decl(&t.name);
        }
        let mut found: Option<&'a Decl> = None;
        walk_term(t, &mut |x| {
            if found.is_none()
                && let Some(d) = v.decl(callee_name(x))
                && d.kind == "fn"
                && d.body.is_some()
            {
                found = Some(d);
            }
        });
        found
    }

    fn extract_thread(v: &DomainView, d: &Decl) -> Result<Vec<Instr>, CoreDiagnostic> {
        let mut out = Vec::new();
        fn visit(
            v: &DomainView,
            d: &Decl,
            t: &Term,
            out: &mut Vec<Instr>,
        ) -> Result<(), CoreDiagnostic> {
            if t.is_type() {
                return Ok(());
            }
            for a in &t.args {
                visit(v, d, a, out)?;
            }
            for c in &t.cases {
                if let Some(body) = c.body.as_deref() {
                    visit(v, d, body, out)?;
                }
            }
            let name = callee_name(t);
            if !name.starts_with("atomic_") {
                return Ok(());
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
                (Some(loc), "atomic_get") => {
                    let reg = format!("r{}", out.len());
                    out.push(Instr {
                        op: "ld",
                        loc: format!("w{loc}"),
                        val: 0,
                        reg,
                    });
                    Ok(())
                }
                (Some(loc), "atomic_set") if t.args.len() == 4 => {
                    let Some(val) = constant(&t.args[3]) else {
                        return Err(diagnostic(
                            WEAKMEM_DIAG,
                            t.span,
                            format!("{}: a litmus store writes a constant", d.name),
                        ));
                    };
                    out.push(Instr {
                        op: "st",
                        loc: format!("w{loc}"),
                        val,
                        reg: String::new(),
                    });
                    Ok(())
                }
                _ => Err(diagnostic(
                    WEAKMEM_DIAG,
                    t.span,
                    format!(
                        "{}: a litmus thread uses atomic_get and atomic_set on constant words",
                        d.name
                    ),
                )),
            }
        }
        if let Some(body) = d.body.as_deref() {
            visit(v, d, body, &mut out)?;
        }
        Ok(out)
    }

    #[derive(Clone, PartialEq, Eq, Hash)]
    struct WmState {
        pc: Vec<usize>,
        mem: BTreeMap<String, i64>,
        regs: BTreeMap<String, i64>,
        buf: Vec<Vec<Instr>>,
    }

    impl WmState {
        fn outcome(&self) -> String {
            self.regs
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(" ")
        }
    }

    impl LitmusProgram {
        fn outcome_of(&self, vals: &[i64]) -> Result<String, CoreDiagnostic> {
            let mut regs = BTreeMap::new();
            let mut k = 0usize;
            for (t, code) in self.threads.iter().enumerate() {
                for instr in code {
                    if instr.op != "ld" {
                        continue;
                    }
                    if k >= vals.len() {
                        return Err(diagnostic(
                            WEAKMEM_DIAG,
                            self.span,
                            format!(
                                "{}: forbid names {} values, the threads load {}",
                                self.decl,
                                vals.len(),
                                k + 1
                            ),
                        ));
                    }
                    regs.insert(format!("{}.{}", self.names[t], instr.reg), vals[k]);
                    k += 1;
                }
            }
            if k != vals.len() {
                return Err(diagnostic(
                    WEAKMEM_DIAG,
                    self.span,
                    format!(
                        "{}: forbid names {} values, the threads load {k}",
                        self.decl,
                        vals.len()
                    ),
                ));
            }
            Ok(WmState {
                pc: Vec::new(),
                mem: BTreeMap::new(),
                regs,
                buf: Vec::new(),
            }
            .outcome())
        }

        fn tso_outcomes(&self, threads: &[Vec<Instr>]) -> BTreeSet<String> {
            let mut out = BTreeSet::new();
            let mut seen: DetHashSet<WmState> = det_set();
            fn rec(
                names: &[String],
                threads: &[Vec<Instr>],
                s: WmState,
                seen: &mut DetHashSet<WmState>,
                out: &mut BTreeSet<String>,
            ) {
                if !seen.insert(s.clone()) {
                    return;
                }
                let mut steps: Vec<i32> = Vec::new();
                for (t, code) in threads.iter().enumerate() {
                    if s.pc[t] < code.len() {
                        let instr = &code[s.pc[t]];
                        if !(instr.op == "fence" && !s.buf[t].is_empty()) {
                            steps.push(t as i32);
                        }
                    }
                    if !s.buf[t].is_empty() {
                        steps.push(-1 - t as i32);
                    }
                }
                if steps.is_empty() {
                    out.insert(s.outcome());
                    return;
                }
                for st in steps {
                    let mut c = s.clone();
                    if st < 0 {
                        let t = (-1 - st) as usize;
                        let w = c.buf[t].remove(0);
                        c.mem.insert(w.loc, w.val);
                    } else {
                        let t = st as usize;
                        let instr = &threads[t][c.pc[t]];
                        c.pc[t] += 1;
                        match instr.op {
                            "st" => c.buf[t].push(instr.clone()),
                            "ld" => {
                                let mut v = c.mem.get(&instr.loc).copied().unwrap_or(0);
                                for b in c.buf[t].iter().rev() {
                                    if b.loc == instr.loc {
                                        v = b.val;
                                        break;
                                    }
                                }
                                c.regs.insert(format!("{}.{}", names[t], instr.reg), v);
                            }
                            _ => {}
                        }
                    }
                    rec(names, threads, c, seen, out);
                }
            }
            let init = WmState {
                pc: vec![0; threads.len()],
                mem: BTreeMap::new(),
                regs: BTreeMap::new(),
                buf: vec![Vec::new(); threads.len()],
            };
            rec(&self.names, threads, init, &mut seen, &mut out);
            out
        }

        fn tso_axiomatic(&self, threads: &[Vec<Instr>]) -> BTreeSet<String> {
            struct Ev {
                t: usize,
                i: usize,
                write: bool,
                loc: String,
                val: i64,
                reg: String,
            }
            let mut evs = Vec::new();
            for (t, code) in threads.iter().enumerate() {
                for (i, instr) in code.iter().enumerate() {
                    if instr.op == "fence" {
                        continue;
                    }
                    evs.push(Ev {
                        t,
                        i,
                        write: instr.op == "st",
                        loc: instr.loc.clone(),
                        val: instr.val,
                        reg: instr.reg.clone(),
                    });
                }
            }
            let mut reads = Vec::new();
            let mut writes_to: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (i, e) in evs.iter().enumerate() {
                if e.write {
                    writes_to.entry(e.loc.clone()).or_default().push(i);
                } else {
                    reads.push(i);
                }
            }
            let locs: Vec<String> = writes_to.keys().cloned().collect();
            let fence_between = |t: usize, i: usize, j: usize| -> bool {
                (i + 1..j).any(|k| threads[t][k].op == "fence")
            };
            let cyclic = |adj: &[Vec<bool>]| -> bool {
                let n = adj.len();
                let mut state = vec![0u8; n];
                fn dfs(u: usize, adj: &[Vec<bool>], state: &mut [u8]) -> bool {
                    state[u] = 1;
                    for (v, &e) in adj[u].iter().enumerate() {
                        if e && (state[v] == 1 || (state[v] == 0 && dfs(v, adj, state))) {
                            return true;
                        }
                    }
                    state[u] = 2;
                    false
                }
                (0..n).any(|u| state[u] == 0 && dfs(u, adj, &mut state))
            };
            let mut outcomes = BTreeSet::new();
            let mut rf = vec![-1isize; reads.len()];
            let mut co: BTreeMap<String, Vec<usize>> = BTreeMap::new();

            struct AxCtx<'a> {
                names: &'a [String],
                evs: &'a [Ev],
                reads: &'a [usize],
                writes_to: &'a BTreeMap<String, Vec<usize>>,
                locs: &'a [String],
                fence_between: &'a dyn Fn(usize, usize, usize) -> bool,
                cyclic: &'a dyn Fn(&[Vec<bool>]) -> bool,
                outcomes: &'a mut BTreeSet<String>,
            }

            fn check(ctx: &mut AxCtx<'_>, rf: &[isize], co: &BTreeMap<String, Vec<usize>>) {
                let n = ctx.evs.len();
                let mut adj = vec![vec![false; n]; n];
                let mut per_loc = vec![vec![false; n]; n];
                for (a, ea) in ctx.evs.iter().enumerate() {
                    for (b, eb) in ctx.evs.iter().enumerate() {
                        if ea.t != eb.t || ea.i >= eb.i {
                            continue;
                        }
                        if ea.loc == eb.loc {
                            per_loc[a][b] = true;
                        }
                        let preserved = !(ea.write
                            && !eb.write
                            && !(ctx.fence_between)(ea.t, ea.i, eb.i));
                        if preserved {
                            adj[a][b] = true;
                        }
                    }
                }
                let mut pos: DetHashMap<usize, usize> = det_map();
                for l in ctx.locs {
                    if let Some(ws) = co.get(l) {
                        for (i, &w) in ws.iter().enumerate() {
                            pos.insert(w, i);
                            if i > 0 {
                                adj[ws[i - 1]][w] = true;
                                per_loc[ws[i - 1]][w] = true;
                            }
                        }
                    }
                }
                for (k, &r) in ctx.reads.iter().enumerate() {
                    let w = rf[k];
                    if w >= 0 {
                        let wu = w as usize;
                        if ctx.evs[wu].t != ctx.evs[r].t {
                            adj[wu][r] = true;
                        }
                        per_loc[wu][r] = true;
                    }
                    if let Some(ws) = co.get(&ctx.evs[r].loc) {
                        for &w2 in ws {
                            if w < 0 || pos[&w2] > pos[&(w as usize)] {
                                adj[r][w2] = true;
                                per_loc[r][w2] = true;
                            }
                        }
                    }
                }
                if (ctx.cyclic)(&adj) || (ctx.cyclic)(&per_loc) {
                    return;
                }
                let mut regs = BTreeMap::new();
                for (k, &r) in ctx.reads.iter().enumerate() {
                    let v = if rf[k] >= 0 {
                        ctx.evs[rf[k] as usize].val
                    } else {
                        0
                    };
                    regs.insert(format!("{}.{}", ctx.names[ctx.evs[r].t], ctx.evs[r].reg), v);
                }
                let out = regs
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                ctx.outcomes.insert(out);
            }

            fn choose_co(
                ctx: &mut AxCtx<'_>,
                li: usize,
                rf: &[isize],
                co: &mut BTreeMap<String, Vec<usize>>,
            ) {
                if li == ctx.locs.len() {
                    check(ctx, rf, co);
                    return;
                }
                let loc = ctx.locs[li].clone();
                let mut perm = ctx.writes_to[&loc].clone();
                fn rec(
                    ctx: &mut AxCtx<'_>,
                    li: usize,
                    loc: &str,
                    k: usize,
                    perm: &mut [usize],
                    rf: &[isize],
                    co: &mut BTreeMap<String, Vec<usize>>,
                ) {
                    if k == perm.len() {
                        co.insert(loc.to_string(), perm.to_vec());
                        choose_co(ctx, li + 1, rf, co);
                        return;
                    }
                    for i in k..perm.len() {
                        perm.swap(k, i);
                        rec(ctx, li, loc, k + 1, perm, rf, co);
                        perm.swap(k, i);
                    }
                }
                rec(ctx, li, &loc, 0, &mut perm, rf, co);
            }

            fn choose_rf(
                ctx: &mut AxCtx<'_>,
                k: usize,
                rf: &mut [isize],
                co: &mut BTreeMap<String, Vec<usize>>,
            ) {
                if k == ctx.reads.len() {
                    choose_co(ctx, 0, rf, co);
                    return;
                }
                rf[k] = -1;
                choose_rf(ctx, k + 1, rf, co);
                let loc = &ctx.evs[ctx.reads[k]].loc;
                if let Some(ws) = ctx.writes_to.get(loc) {
                    for &w in ws {
                        rf[k] = w as isize;
                        choose_rf(ctx, k + 1, rf, co);
                    }
                }
            }

            let mut ctx = AxCtx {
                names: &self.names,
                evs: &evs,
                reads: &reads,
                writes_to: &writes_to,
                locs: &locs,
                fence_between: &fence_between,
                cyclic: &cyclic,
                outcomes: &mut outcomes,
            };
            choose_rf(&mut ctx, 0, &mut rf, &mut co);
            outcomes
        }
    }

    fn as_entry(md: &ModuleData, decl: &str) -> ModuleData {
        if decl == "main" {
            return md.clone();
        }
        let mut names = det_map();
        names.insert(decl.to_string(), "main".to_string());
        if md.decls.iter().any(|d| d.name == "main") {
            names.insert("main".to_string(), fresh_name(md, "main"));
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
                        return Term {
                            kind: TermKind::Let,
                            binds: vec![Binding {
                                name: closure.binds[0].name.clone(),
                                mult: Mult::Unrestricted,
                                ty: arg.ty.clone(),
                                span: t.span,
                                ..Binding::default()
                            }],
                            args: vec![arg, closure.args[0].clone()],
                            ty: Some(Box::new(int_con(t.span))),
                            effect: t.effect.clone(),
                            span: t.span,
                            ..Term::default()
                        };
                    }
                    return Term {
                        kind: TermKind::App,
                        args: vec![closure, arg],
                        ty: Some(Box::new(int_con(t.span))),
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

    fn litmus_machine(
        v: &DomainView,
        g: &LitmusProgram,
    ) -> Result<Vec<Vec<Instr>>, DomainError> {
        let (mut md, grads) = differentiate(v)?;
        if grads.is_empty() {
            md = (*v.data).clone();
        }
        let entry_md = as_entry(&md, &g.decl);
        let compile_md = if crate::native::emit(v, &entry_md, 0).is_ok() {
            entry_md
        } else {
            let mut direct = entry_md;
            for d in &mut direct.decls {
                if d.name == "main"
                    && let Some(body) = d.body.as_deref()
                {
                    d.body = Some(Box::new(desugar_spawn_for_machine(body)));
                }
            }
            crate::native::emit(v, &direct, 0)?;
            direct
        };
        let opts = crate::native::options(0)?;
        let encoded = hi_kernel::encode_module_data(&compile_md);
        let (lir, _rep) = hi_mir::compile_to_lir(compile_md, Hash::bytes(&encoded), &opts)
            .map_err(|e| DomainError::Message(format!("weakmem: {}: {e}", g.decl)))?;
        let mut by_name: DetHashMap<&str, &hi_mir::Function> = det_map();
        for f in &lir.functions {
            by_name.insert(f.name.as_str(), f);
        }
        let mut out = vec![Vec::new(); g.threads.len()];
        for (t, fn_name) in g.fns.iter().enumerate() {
            let body_name = format!("{fn_name}$body");
            let f = by_name
                .get(body_name.as_str())
                .or_else(|| by_name.get(fn_name.as_str()))
                .copied()
                .ok_or_else(|| {
                    DomainError::Message(format!(
                        "weakmem: {}: no machine code for thread {fn_name}",
                        g.decl
                    ))
                })?;
            let src = &g.threads[t];
            let mut k = 0usize;
            for blk in &f.blocks {
                for inst in &blk.insts {
                    match inst.op {
                        hi_mir::Opcode::Atomic => match inst.target.as_str() {
                            hi_mir::ATOMIC_GET => {
                                if k >= src.len() || src[k].op != "ld" {
                                    return Err(DomainError::Message(format!(
                                        "weakmem: {}: thread {fn_name}'s machine code has a ld where source differs",
                                        g.decl
                                    )));
                                }
                                out[t].push(src[k].clone());
                                k += 1;
                            }
                            hi_mir::ATOMIC_SET => {
                                if k >= src.len() || src[k].op != "st" {
                                    return Err(DomainError::Message(format!(
                                        "weakmem: {}: thread {fn_name}'s machine code has a st where source differs",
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
                            other => {
                                return Err(DomainError::Message(format!(
                                    "weakmem: {}: thread {fn_name} has the read-modify-write {other:?}",
                                    g.decl
                                )));
                            }
                        },
                        hi_mir::Opcode::Fence => {
                            out[t].push(Instr {
                                op: "fence",
                                loc: String::new(),
                                val: 0,
                                reg: String::new(),
                            });
                        }
                        _ => {}
                    }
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

    fn litmus_source(g: &LitmusProgram, machine: &[Vec<Instr>]) -> Result<String, DomainError> {
        let mut b = format!("X86 {}\n{{ }}\n", g.decl);
        let mut cols: Vec<Vec<String>> = vec![Vec::new(); machine.len()];
        let mut rows = 0usize;
        for (t, code) in machine.iter().enumerate() {
            for instr in code {
                match instr.op {
                    "st" => cols[t].push(format!("XCHG [{}],${}", instr.loc, instr.val)),
                    "ld" => cols[t].push(format!(
                        "MOV E{},[{}]",
                        instr.reg.to_uppercase(),
                        instr.loc
                    )),
                    "fence" => cols[t].push("MFENCE".to_string()),
                    _ => {}
                }
            }
            rows = rows.max(cols[t].len());
        }
        b.push_str(&format!(" {} ;\n", g.names.join(" | ")));
        for r in 0..rows {
            let cells: Vec<&str> = cols
                .iter()
                .map(|c| c.get(r).map_or("", String::as_str))
                .collect();
            b.push_str(&format!(" {} ;\n", cells.join(" | ")));
        }
        if !g.forbid.is_empty() {
            let mut conds = Vec::new();
            for o in g.forbid.split_whitespace() {
                if let Some((reg, val)) = o.split_once('=')
                    && let Some((thread, r)) = reg.split_once('.')
                {
                    conds.push(format!(
                        "{}:E{}={val}",
                        thread.trim_start_matches('T'),
                        r.to_uppercase()
                    ));
                }
            }
            b.push_str(&format!("~exists ({})\n", conds.join(" /\\ ")));
        }
        // Validate rendered litmus text
        let lines: Vec<&str> = b.trim_end_matches('\n').split('\n').collect();
        if lines.len() < 3 || !lines[0].starts_with("X86 ") || lines[1] != "{ }" {
            return Err(DomainError::Message("litmus: malformed header".to_string()));
        }
        for &l in &lines[2..] {
            if l.starts_with("~exists") {
                continue;
            }
            if !l.ends_with(" ;") || l.split('|').count() != machine.len() {
                return Err(DomainError::Message(format!(
                    "litmus: row {l:?} does not have {} threads",
                    machine.len()
                )));
            }
        }
        Ok(b)
    }

    fn pass_memory_model_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_litmus(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let machine = litmus_machine(v, g)?;
            let ops: Vec<String> = g.tso_outcomes(&machine).into_iter().collect();
            let axs: Vec<String> = g.tso_axiomatic(&machine).into_iter().collect();
            if ops != axs {
                return Err(diagnostic(
                    WEAKMEM_DIAG,
                    g.span,
                    format!(
                        "{}: operational x86-TSO allows {}, axiomatic {}",
                        g.decl,
                        fmt_go_slice(&ops),
                        fmt_go_slice(&axs)
                    ),
                )
                .into());
            }
            if !g.forbid.is_empty() && ops.iter().any(|o| o == &g.forbid) {
                return Err(diagnostic(
                    WEAKMEM_DIAG,
                    g.span,
                    format!(
                        "{}: the forbidden outcome {{{}}} is reachable; the outcomes are {}",
                        g.decl,
                        g.forbid,
                        fmt_go_slice(&ops)
                    ),
                )
                .into());
            }
            rec.push(json!({ "decl": g.decl, "result": { "outcomes": ops } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_litmus_gen(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_litmus(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let machine = litmus_machine(v, g)?;
            let text = litmus_source(g, &machine)?;
            rec.push(json!({ "decl": g.decl, "result": { "litmus": text } }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn emit_litmus(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = extract_litmus(v)?;
        let mut b = String::new();
        for g in &gs {
            let machine = litmus_machine(v, g)?;
            b.push_str(&litmus_source(g, &machine)?);
        }
        if b.is_empty() {
            return Err(DomainError::Message(
                "--emit litmus needs a @[litmus] test".to_string(),
            ));
        }
        Ok(b.into_bytes())
    }

    // --- Contract Boundaries & Blame Tracking ---

    struct Boundary {
        caller: String,
        callee: String,
        kinds: Vec<String>,
    }

    fn contract_calls(v: &DomainView) -> Vec<Boundary> {
        let mut out = Vec::new();
        for d in &v.data.decls {
            if is_std(&d.name) {
                continue;
            }
            let Some(body) = d.body.as_deref() else {
                continue;
            };
            let mut seen = det_set();
            walk_term(body, &mut |t| {
                if t.is_type() {
                    return;
                }
                if t.kind == TermKind::Var
                    && t.name != d.name
                    && !seen.contains(&t.name)
                    && let Some(c) = v.decl(&t.name)
                    && c.kind == "fn"
                {
                    let mut kinds = Vec::new();
                    for k in &c.contracts {
                        if (k.kind == "requires" || k.kind == "ensures")
                            && !kinds.iter().any(|x| x == &k.kind)
                        {
                            kinds.push(k.kind.clone());
                        }
                    }
                    if !kinds.is_empty() {
                        seen.insert(t.name.clone());
                        out.push(Boundary {
                            caller: d.name.clone(),
                            callee: t.name.clone(),
                            kinds,
                        });
                    }
                }
            });
        }
        out
    }

    fn pass_contract_boundary_insert(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let bs = contract_calls(v);
        if bs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut rec = Vec::with_capacity(bs.len());
        for b in &bs {
            rec.push(json!({ "caller": b.caller, "callee": b.callee, "contracts": b.kinds }));
            let span = v.decl(&b.caller).map_or(Span::ZERO, |d| d.span);
            let attr = format!(
                "contract_boundary(caller={},callee={},contracts={})",
                b.caller,
                b.callee,
                b.kinds.join("+")
            );
            let wname = format!(
                "__hi_contract_boundary_{}_{}",
                crate::splice::sanitize_ident(&b.caller),
                crate::splice::sanitize_ident(&b.callee)
            );
            // Splice a kernel-checked forwarding wrapper carrying the callee's requires
            // contracts when the callee is a pure, total, unrestricted scalar function;
            // otherwise splice a typed boundary witness carrying the boundary metadata.
            let spliced_wrapper = if !out.decls.iter().any(|d| d.name == wname)
                && let Some(callee) = v.decl(&b.callee)
                && callee.kind == "fn"
                && callee.effect.is_empty()
                && callee.has_modifier("total")
                && !callee.params.is_empty()
                && callee.params.iter().all(|p| {
                    p.mult == Mult::Unrestricted
                        && p.ty.as_deref().is_some_and(|t| {
                            t.kind == TermKind::Con
                                && matches!(t.name.as_str(), "Int" | "Nat" | "Bool")
                        })
                })
                && callee.result.as_deref().is_some_and(|t| {
                    t.kind == TermKind::Con && matches!(t.name.as_str(), "Int" | "Nat" | "Bool")
                })
            {
                let mut call_args = Vec::with_capacity(1 + callee.params.len());
                call_args.push(Term {
                    kind: TermKind::Var,
                    name: callee.name.clone(),
                    span,
                    ..Term::default()
                });
                for p in &callee.params {
                    call_args.push(Term {
                        kind: TermKind::Var,
                        name: p.name.clone(),
                        ty: p.ty.clone(),
                        span,
                        ..Term::default()
                    });
                }
                let body = Term {
                    kind: TermKind::App,
                    args: call_args,
                    ty: callee.result.clone(),
                    span,
                    ..Term::default()
                };
                let reqs = callee
                    .contracts
                    .iter()
                    .filter(|c| c.kind == "requires")
                    .cloned()
                    .collect();
                out.decls.push(Decl {
                    kind: "fn".to_string(),
                    name: wname.clone(),
                    modifiers: vec!["total".to_string()],
                    attributes: vec![attr.clone()],
                    params: callee.params.clone(),
                    result: callee.result.clone(),
                    contracts: reqs,
                    body: Some(Box::new(body)),
                    span,
                    ..Decl::default()
                });
                true
            } else {
                false
            };
            if !spliced_wrapper {
                crate::splice::splice_int_witness(
                    &mut out,
                    wname,
                    b.kinds.len() as i64,
                    vec![attr],
                    span,
                );
            }
        }
        let val = json!({ "boundaries": rec });
        let fields = json_fields(val.clone());
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&val),
            out,
            fields,
        )))
    }

    fn pass_blame_track(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let bs = contract_calls(v);
        if bs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut rec = Vec::new();
        for b in &bs {
            let span = v.decl(&b.caller).map_or(Span::ZERO, |d| d.span);
            for k in &b.kinds {
                let (party, blame_code) = if k == "requires" {
                    (&b.caller, 1i64)
                } else {
                    (&b.callee, 2i64)
                };
                rec.push(json!({
                    "boundary": format!("{}→{}", b.caller, b.callee),
                    "contract": k,
                    "blames": party
                }));
                let attr = format!(
                    "blame_guard(boundary={}->{},contract={k},blames={party})",
                    b.caller, b.callee
                );
                let gname = format!(
                    "__hi_blame_{}_{}_{}",
                    crate::splice::sanitize_ident(&b.caller),
                    crate::splice::sanitize_ident(&b.callee),
                    crate::splice::sanitize_ident(k)
                );
                crate::splice::splice_bool_guard(
                    &mut out,
                    gname,
                    "ok",
                    0,
                    blame_code,
                    vec![attr],
                    span,
                );
            }
        }
        let val = json!({ "blame": rec });
        let fields = json_fields(val.clone());
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&val),
            out,
            fields,
        )))
    }

    fn pass_stream_fuse(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        fuse_run(v, false)
    }

    fn pass_vector_fuse(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        fuse_run(v, true)
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::fusion",
        subject: "fusable pipeline, @[incr], @[grad] or @[sfi] function, matrix expression, CRDT, @[litmus] test or contract",
        effects: Some(&["Crdt"]),
        passes: &[
            DomainPassSpec { name: "contract-boundary-insert", class: DomainClass::Transform, run: pass_contract_boundary_insert },
            DomainPassSpec { name: "blame-track", class: DomainClass::Transform, run: pass_blame_track },
            DomainPassSpec { name: "stream-fuse", class: DomainClass::Transform, run: pass_stream_fuse },
            DomainPassSpec { name: "vector-fuse", class: DomainClass::Transform, run: pass_vector_fuse },
            DomainPassSpec { name: "incr-name", class: DomainClass::Transform, run: pass_incr_name },
            DomainPassSpec { name: "ad-lower", class: DomainClass::Transform, run: pass_ad_lower },
            DomainPassSpec { name: "memory-model-check", class: DomainClass::Check, run: pass_memory_model_check },
            DomainPassSpec { name: "litmus-gen", class: DomainClass::Artifact, run: pass_litmus_gen },
            DomainPassSpec { name: "sfi-lower", class: DomainClass::Transform, run: pass_sfi_lower },
            DomainPassSpec { name: "tensor-lower", class: DomainClass::Transform, run: pass_tensor_lower },
            DomainPassSpec { name: "crdt-law-check", class: DomainClass::Check, run: pass_crdt_law_check },
        ],
        emitters: &[DomainEmitterSpec {
            name: "litmus",
            emit: emit_litmus,
        }],
    };
}

// ===========================================================================
// 4. GRAMMAR & PARSING (`grammar`)
// ===========================================================================

mod grammar_mod {
    use super::*;

    const DIAG: &str = "domain-grammar";
    const END_MARKER: &str = "$";

    #[derive(Clone)]
    struct Grammar {
        name: String,
        span: Span,
        start: String,
        rules: BTreeMap<String, Vec<Vec<String>>>,
        order: Vec<String>,
        tokens: BTreeSet<String>,
        samples: Vec<Vec<String>>,
        spans: Vec<Span>,
    }

    struct Equivalence {
        decl: String,
        span: Span,
        left: usize,
        right: usize,
    }

    struct Program {
        grammars: Vec<Grammar>,
        equivs: Vec<Equivalence>,
    }

    struct Tree {
        symbol: String,
        alt: usize,
        children: Option<Vec<Tree>>,
    }

    impl Tree {
        fn yield_tokens(&self) -> Vec<String> {
            let mut out = Vec::new();
            fn walk(n: &Tree, root: bool, out: &mut Vec<String>) {
                if n.children.is_none() && !root {
                    out.push(n.symbol.clone());
                    return;
                }
                if let Some(ch) = &n.children {
                    for c in ch {
                        walk(c, false, out);
                    }
                }
            }
            walk(self, true, &mut out);
            out
        }

        fn derivation(&self) -> String {
            let mut parts = Vec::new();
            fn walk(n: &Tree, parts: &mut Vec<String>) {
                let Some(ch) = &n.children else { return };
                parts.push(format!("{}/{}", n.symbol, n.alt));
                for c in ch {
                    walk(c, parts);
                }
            }
            walk(self, &mut parts);
            parts.join(" ")
        }
    }

    fn extract_program(v: &DomainView) -> Result<Program, CoreDiagnostic> {
        let r = ValueReader::new(v, DIAG);
        let mut p = Program {
            grammars: Vec::new(),
            equivs: Vec::new(),
        };
        let mut by_decl: DetHashMap<String, usize> = det_map();
        for g in v.globals_of_type("std::grammar::Grammar") {
            if !g.constant {
                continue;
            }
            let gr = read_grammar(r, &g.value, &g.decl.name, g.decl.span)?;
            let idx = p.grammars.len();
            by_decl.insert(gr.name.clone(), idx);
            p.grammars.push(gr);
        }
        let lookup = |val: &Value, decl: &str, span: Span| -> Result<usize, CoreDiagnostic> {
            by_decl.get(&val.via).copied().ok_or_else(|| {
                diagnostic(
                    DIAG,
                    span,
                    format!("{decl}: the grammar must be a constant grammar of the module, by name"),
                )
            })
        };
        for s in v.globals_of_type("std::grammar::Sentence") {
            if !s.constant {
                continue;
            }
            let lang = r.field(&s.value, "language", s.decl.span)?;
            let gi = lookup(&lang, &s.decl.name, s.decl.span)?;
            let toks = r.field(&s.value, "tokens", s.decl.span)?;
            let ts = r.strs(&toks, s.decl.span, "a sentence's tokens")?;
            p.grammars[gi].samples.push(ts);
            p.grammars[gi].spans.push(s.decl.span);
        }
        for e in v.globals_of_type("std::grammar::Equivalence") {
            if !e.constant {
                continue;
            }
            let lval = r.field(&e.value, "left", e.decl.span)?;
            let rval = r.field(&e.value, "right", e.decl.span)?;
            let left = lookup(&lval, &e.decl.name, e.decl.span)?;
            let right = lookup(&rval, &e.decl.name, e.decl.span)?;
            p.equivs.push(Equivalence {
                decl: e.decl.name.clone(),
                span: e.decl.span,
                left,
                right,
            });
        }
        Ok(p)
    }

    fn read_grammar(
        r: ValueReader<'_>,
        v: &Value,
        decl: &str,
        span: Span,
    ) -> Result<Grammar, CoreDiagnostic> {
        let mut g = Grammar {
            name: decl.to_string(),
            span,
            start: r.str_field(v, "start", span)?,
            rules: BTreeMap::new(),
            order: Vec::new(),
            tokens: BTreeSet::new(),
            samples: Vec::new(),
            spans: Vec::new(),
        };
        let rv = r.field(v, "rules", span)?;
        let rules = r.list(&rv, span, "a grammar's rules")?;
        let mut used = Vec::new();
        for rule in rules {
            let lhs = r.str_field(rule, "lhs", span)?;
            let rhs = r.field(rule, "rhs", span)?;
            let syms = r.list(&rhs, span, "an alternative")?;
            let mut alt = Vec::with_capacity(syms.len());
            for s in syms {
                if s.fields.len() != 1 {
                    return Err(diagnostic(DIAG, span, format!("{decl}: {s} is not a symbol")));
                }
                let name = r.str_val(&s.fields[0], span, "a symbol name")?;
                match s.ctor_base() {
                    "Tok" => {
                        g.tokens.insert(name.clone());
                    }
                    "NonTerm" => used.push(name.clone()),
                    _ => {
                        return Err(diagnostic(DIAG, span, format!("{decl}: {s} is not a symbol")));
                    }
                }
                alt.push(name);
            }
            if !g.rules.contains_key(&lhs) {
                g.order.push(lhs.clone());
            }
            g.rules.entry(lhs).or_default().push(alt);
        }
        for n in &used {
            if !g.rules.contains_key(n) {
                return Err(diagnostic(
                    DIAG,
                    span,
                    format!("{decl}: the nonterminal {n} has no rule"),
                ));
            }
        }
        for t in &g.tokens {
            if g.rules.contains_key(t) {
                return Err(diagnostic(
                    DIAG,
                    span,
                    format!("{decl}: {t} is both a token and a nonterminal"),
                ));
            }
        }
        Ok(g)
    }

    struct Lr1 {
        rules: BTreeMap<String, Vec<Vec<String>>>,
        states: usize,
        goto: Vec<BTreeMap<String, usize>>,
        actions: Vec<BTreeMap<String, String>>,
    }

    impl Lr1 {
        fn accepts(&self, tokens: &[String]) -> bool {
            let mut input: Vec<&str> = tokens.iter().map(String::as_str).collect();
            input.push(END_MARKER);
            let mut stack = vec![0usize];
            let mut pos = 0usize;
            for _ in 0..100_000 {
                let top = *stack.last().unwrap();
                let Some(act) = self.actions[top].get(input[pos]) else {
                    return false;
                };
                if act == "acc" {
                    return true;
                } else if let Some(s) = act.strip_prefix('s') {
                    let Ok(n) = s.parse::<usize>() else {
                        return false;
                    };
                    stack.push(n);
                    pos += 1;
                } else if let Some(r) = act.strip_prefix('r')
                    && let Some((lhs, alt_s)) = r.split_once('/')
                    && let Ok(alt) = alt_s.parse::<usize>()
                {
                    let len = self.rules[lhs][alt].len();
                    stack.truncate(stack.len() - len);
                    let Some(&next) = self.goto[*stack.last().unwrap()].get(lhs) else {
                        return false;
                    };
                    stack.push(next);
                } else {
                    return false;
                }
            }
            false
        }
    }

    struct Dfa {
        start: usize,
        accept: Vec<bool>,
        next: Vec<BTreeMap<String, usize>>,
    }

    impl Dfa {
        fn matches(&self, tokens: &[String]) -> bool {
            let mut s = self.start;
            for t in tokens {
                let Some(&n) = self.next[s].get(t) else {
                    return false;
                };
                s = n;
            }
            self.accept[s]
        }

        fn source(&self, name: &str) -> String {
            let mut b = format!(
                "module generated::{name}_parser where\n  @[open] import std::string\n  @[open] import std::list\n\n  /// The state after reading t in state s.\n  total fn {name}_step (s : Int) (t : String) : Int\n    = "
            );
            for (s, next) in self.next.iter().enumerate() {
                b.push_str(&format!("if s = {s} then "));
                for (tok, &dst) in next {
                    b.push_str(&format!("(if equals t {tok:?} then {dst} else "));
                }
                b.push_str("(0 - 1)");
                for _ in 0..next.len() {
                    b.push(')');
                }
                b.push_str("\n      else ");
            }
            b.push_str("(0 - 1)\n\n");
            let accepting: Vec<String> = self
                .accept
                .iter()
                .enumerate()
                .filter(|&(_, &ok)| ok)
                .map(|(s, _)| format!("s = {s}"))
                .collect();
            let accept = if accepting.is_empty() {
                "false".to_string()
            } else {
                accepting.join(" || ")
            };
            b.push_str(&format!(
                "  /// Whether the tokens ts lead from state s to an accepting state.\n  total fn {name}_run (s : Int) (ts : List String) : Bool\n    = match ts with\n      | Nil => {accept}\n      | Cons t more => if s < 0 then false else {name}_run ({name}_step s t) more\n\n  /// Whether the grammar accepts ts.\n  total fn {name}_accepts (ts : List String) : Bool = {name}_run {} ts\n",
                self.start
            ));
            b
        }
    }

    fn dfa_equivalent(a: &Dfa, b: &Dfa) -> Result<(), Vec<String>> {
        const SINK: isize = -1;
        let acc = |d: &Dfa, s: isize| s != SINK && d.accept[s as usize];
        let step = |d: &Dfa, s: isize, t: &str| -> isize {
            if s == SINK {
                return SINK;
            }
            d.next[s as usize]
                .get(t)
                .map_or(SINK, |&n| n as isize)
        };
        let start = (a.start as isize, b.start as isize);
        let mut seen = det_set();
        seen.insert(start);
        let mut q: VecDeque<((isize, isize), Vec<String>)> = VecDeque::new();
        q.push_back((start, Vec::new()));
        while let Some((p, path)) = q.pop_front() {
            if acc(a, p.0) != acc(b, p.1) {
                return Err(path);
            }
            let mut toks = BTreeSet::new();
            if p.0 != SINK {
                for t in a.next[p.0 as usize].keys() {
                    toks.insert(t.clone());
                }
            }
            if p.1 != SINK {
                for t in b.next[p.1 as usize].keys() {
                    toks.insert(t.clone());
                }
            }
            for t in toks {
                let next = (step(a, p.0, &t), step(b, p.1, &t));
                if seen.insert(next) {
                    let mut np = path.clone();
                    np.push(t);
                    q.push_back((next, np));
                }
            }
        }
        Ok(())
    }

    impl Grammar {
        fn is_nt(&self, s: &str) -> bool {
            self.rules.contains_key(s)
        }

        fn typecheck(&self) -> Result<(), CoreDiagnostic> {
            if !self.is_nt(&self.start) {
                return Err(diagnostic(
                    DIAG,
                    self.span,
                    format!("{}: start symbol {} has no rule", self.name, self.start),
                ));
            }
            let mut productive = det_set();
            loop {
                let mut changed = false;
                for (lhs, alts) in &self.rules {
                    if productive.contains(lhs) {
                        continue;
                    }
                    if alts
                        .iter()
                        .any(|alt| alt.iter().all(|s| !self.is_nt(s) || productive.contains(s)))
                    {
                        productive.insert(lhs.clone());
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            let mut reachable = det_set();
            reachable.insert(self.start.clone());
            let mut work = vec![self.start.clone()];
            while let Some(n) = work.pop() {
                if let Some(alts) = self.rules.get(&n) {
                    for alt in alts {
                        for s in alt {
                            if self.is_nt(s) && reachable.insert(s.clone()) {
                                work.push(s.clone());
                            }
                        }
                    }
                }
            }
            for n in &self.order {
                if !productive.contains(n) {
                    return Err(diagnostic(
                        DIAG,
                        self.span,
                        format!("{}: nonterminal {n} derives no string", self.name),
                    ));
                }
                if !reachable.contains(n) {
                    return Err(diagnostic(
                        DIAG,
                        self.span,
                        format!("{}: nonterminal {n} is unreachable", self.name),
                    ));
                }
            }
            Ok(())
        }

        fn nullable(&self) -> DetHashSet<String> {
            let mut null = det_set();
            loop {
                let mut changed = false;
                for (lhs, alts) in &self.rules {
                    if null.contains(lhs) {
                        continue;
                    }
                    if alts.iter().any(|alt| alt.iter().all(|s| null.contains(s))) {
                        null.insert(lhs.clone());
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            null
        }

        fn left_recursive(&self) -> Vec<String> {
            let null = self.nullable();
            let mut edges: DetHashMap<String, DetHashSet<String>> = det_map();
            for (lhs, alts) in &self.rules {
                let entry = edges.entry(lhs.clone()).or_default();
                for alt in alts {
                    for s in alt {
                        if self.is_nt(s) {
                            entry.insert(s.clone());
                        }
                        if !null.contains(s) {
                            break;
                        }
                    }
                }
            }
            let mut out = Vec::new();
            for a in &self.order {
                let mut seen = det_set();
                let mut work: Vec<String> = edges
                    .get(a)
                    .map(|s| s.iter().cloned().collect())
                    .unwrap_or_default();
                while let Some(b) = work.pop() {
                    if &b == a {
                        out.push(a.clone());
                        break;
                    }
                    if !seen.insert(b.clone()) {
                        continue;
                    }
                    if let Some(next) = edges.get(&b) {
                        for c in next {
                            work.push(c.clone());
                        }
                    }
                }
            }
            out
        }

        fn regular(&self) -> bool {
            for alts in self.rules.values() {
                for alt in alts {
                    for (i, s) in alt.iter().enumerate() {
                        if self.is_nt(s) && i != alt.len() - 1 {
                            return false;
                        }
                    }
                }
            }
            true
        }

        fn earley(&self, tokens: &[String]) -> Result<Tree, CoreDiagnostic> {
            #[derive(Clone, PartialEq, Eq, Hash)]
            struct Item {
                lhs: String,
                alt: usize,
                dot: usize,
                start: usize,
            }
            let null = self.nullable();
            let mut sets: Vec<Vec<Item>> = vec![Vec::new(); tokens.len() + 1];
            let mut seen: Vec<DetHashSet<Item>> = (0..=tokens.len()).map(|_| det_set()).collect();
            let add = |sets: &mut [Vec<Item>], seen: &mut [DetHashSet<Item>], i: usize, it: Item| {
                if seen[i].insert(it.clone()) {
                    sets[i].push(it);
                }
            };
            if let Some(start_alts) = self.rules.get(&self.start) {
                for a in 0..start_alts.len() {
                    add(
                        &mut sets,
                        &mut seen,
                        0,
                        Item {
                            lhs: self.start.clone(),
                            alt: a,
                            dot: 0,
                            start: 0,
                        },
                    );
                }
            }
            for i in 0..=tokens.len() {
                let mut k = 0;
                while k < sets[i].len() {
                    let it = sets[i][k].clone();
                    k += 1;
                    let alt = &self.rules[&it.lhs][it.alt];
                    if it.dot == alt.len() {
                        let preds: Vec<Item> = sets[it.start].clone();
                        for p in preds {
                            let palt = &self.rules[&p.lhs][p.alt];
                            if p.dot < palt.len() && palt[p.dot] == it.lhs {
                                add(
                                    &mut sets,
                                    &mut seen,
                                    i,
                                    Item {
                                        lhs: p.lhs,
                                        alt: p.alt,
                                        dot: p.dot + 1,
                                        start: p.start,
                                    },
                                );
                            }
                        }
                        continue;
                    }
                    let sym = &alt[it.dot];
                    if self.is_nt(sym) {
                        for a in 0..self.rules[sym].len() {
                            add(
                                &mut sets,
                                &mut seen,
                                i,
                                Item {
                                    lhs: sym.clone(),
                                    alt: a,
                                    dot: 0,
                                    start: i,
                                },
                            );
                        }
                        if null.contains(sym) {
                            add(
                                &mut sets,
                                &mut seen,
                                i,
                                Item {
                                    lhs: it.lhs.clone(),
                                    alt: it.alt,
                                    dot: it.dot + 1,
                                    start: it.start,
                                },
                            );
                        }
                    } else if i < tokens.len() && &tokens[i] == sym {
                        add(
                            &mut sets,
                            &mut seen,
                            i + 1,
                            Item {
                                lhs: it.lhs,
                                alt: it.alt,
                                dot: it.dot + 1,
                                start: it.start,
                            },
                        );
                    }
                }
            }
            let accepted = sets[tokens.len()].iter().any(|it| {
                it.lhs == self.start && it.start == 0 && it.dot == self.rules[&it.lhs][it.alt].len()
            });
            if !accepted {
                return Err(diagnostic(
                    DIAG,
                    self.span,
                    format!("{} rejects {:?}", self.name, tokens.join(" ")),
                ));
            }
            let mut done: DetHashMap<(usize, usize), DetHashMap<String, Vec<usize>>> = det_map();
            for (i, set) in sets.iter().enumerate() {
                for it in set {
                    if it.dot == self.rules[&it.lhs][it.alt].len() {
                        done.entry((it.start, i))
                            .or_default()
                            .entry(it.lhs.clone())
                            .or_default()
                            .push(it.alt);
                    }
                }
            }
            let mut active: DetHashSet<(String, usize, usize, usize)> = det_set();
            fn build(
                g: &Grammar,
                tokens: &[String],
                done: &DetHashMap<(usize, usize), DetHashMap<String, Vec<usize>>>,
                active: &mut DetHashSet<(String, usize, usize, usize)>,
                sym: &str,
                from: usize,
                to: usize,
            ) -> Option<Tree> {
                let alts = done.get(&(from, to))?.get(sym)?;
                for &alt in alts {
                    let key = (sym.to_string(), from, to, alt);
                    if active.contains(&key) {
                        continue;
                    }
                    active.insert(key.clone());
                    let kids = split(g, tokens, done, active, &g.rules[sym][alt], from, to);
                    active.remove(&key);
                    if let Some(children) = kids {
                        return Some(Tree {
                            symbol: sym.to_string(),
                            alt,
                            children: Some(children),
                        });
                    }
                }
                None
            }
            fn split(
                g: &Grammar,
                tokens: &[String],
                done: &DetHashMap<(usize, usize), DetHashMap<String, Vec<usize>>>,
                active: &mut DetHashSet<(String, usize, usize, usize)>,
                syms: &[String],
                from: usize,
                to: usize,
            ) -> Option<Vec<Tree>> {
                let Some((s, rest_syms)) = syms.split_first() else {
                    return (from == to).then(Vec::new);
                };
                if !g.is_nt(s) {
                    if from < to && &tokens[from] == s {
                        let mut rest = split(g, tokens, done, active, rest_syms, from + 1, to)?;
                        let mut out = Vec::with_capacity(1 + rest.len());
                        out.push(Tree {
                            symbol: s.clone(),
                            alt: 0,
                            children: None,
                        });
                        out.append(&mut rest);
                        return Some(out);
                    }
                    return None;
                }
                for mid in from..=to {
                    if !done
                        .get(&(from, mid))
                        .is_some_and(|m| m.contains_key(s))
                    {
                        continue;
                    }
                    let Some(head) = build(g, tokens, done, active, s, from, mid) else {
                        continue;
                    };
                    if let Some(mut rest) = split(g, tokens, done, active, rest_syms, mid, to) {
                        let mut out = Vec::with_capacity(1 + rest.len());
                        out.push(head);
                        out.append(&mut rest);
                        return Some(out);
                    }
                }
                None
            }
            build(self, tokens, &done, &mut active, &self.start, 0, tokens.len()).ok_or_else(|| {
                diagnostic(
                    DIAG,
                    self.span,
                    format!("{}: no derivation tree for {:?}", self.name, tokens.join(" ")),
                )
            })
        }

        fn check_tree(&self, t: &Tree, tokens: &[String]) -> Result<(), String> {
            fn check(g: &Grammar, n: &Tree) -> Result<(), String> {
                if !g.is_nt(&n.symbol) {
                    return Ok(());
                }
                let alts = &g.rules[&n.symbol];
                if n.alt >= alts.len() {
                    return Err(format!("grammar: {} has no alternative {}", n.symbol, n.alt));
                }
                let alt = &alts[n.alt];
                let ch = n.children.as_deref().unwrap_or(&[]);
                if alt.len() != ch.len() {
                    return Err(format!(
                        "grammar: node {} has {} children, rule has {} symbols",
                        n.symbol,
                        ch.len(),
                        alt.len()
                    ));
                }
                for (i, c) in ch.iter().enumerate() {
                    if c.symbol != alt[i] {
                        return Err(format!(
                            "grammar: node {} child {i} is {}, rule says {}",
                            n.symbol, c.symbol, alt[i]
                        ));
                    }
                    check(g, c)?;
                }
                Ok(())
            }
            check(self, t)?;
            if t.yield_tokens() != tokens {
                return Err("grammar: tree yield differs from the input".to_string());
            }
            Ok(())
        }

        fn replay(&self, derivation: &str) -> Result<Vec<String>, String> {
            let mut form = vec![self.start.clone()];
            for step in derivation.split_whitespace() {
                let Some((sym, alt_s)) = step.split_once('/') else {
                    return Err(format!("grammar: {}: malformed step {step:?}", self.name));
                };
                let Ok(k) = alt_s.parse::<usize>() else {
                    return Err(format!("grammar: {}: malformed step {step:?}", self.name));
                };
                let Some(i) = form.iter().position(|s| self.is_nt(s)) else {
                    return Err(format!(
                        "grammar: {}: step {step} does not expand the leftmost nonterminal",
                        self.name
                    ));
                };
                if form[i] != sym || k >= self.rules[sym].len() {
                    return Err(format!(
                        "grammar: {}: step {step} does not expand the leftmost nonterminal",
                        self.name
                    ));
                }
                let rep = self.rules[sym][k].clone();
                form.splice(i..=i, rep);
            }
            if form.iter().any(|s| self.is_nt(s)) {
                return Err(format!(
                    "grammar: {}: the derivation leaves nonterminals",
                    self.name
                ));
            }
            Ok(form)
        }

        fn strings(&self, n: usize) -> BTreeSet<String> {
            let mut out = BTreeSet::new();
            let mut queue: VecDeque<Vec<String>> = VecDeque::new();
            queue.push_back(vec![self.start.clone()]);
            let mut seen = det_set();
            seen.insert(self.start.clone());
            while let Some(f) = queue.pop_front() {
                if seen.len() >= 200_000 {
                    break;
                }
                let mut idx: Option<usize> = None;
                let mut terms = 0usize;
                for (i, s) in f.iter().enumerate() {
                    if self.is_nt(s) {
                        if idx.is_none() {
                            idx = Some(i);
                        }
                    } else {
                        terms += 1;
                    }
                }
                if terms > n {
                    continue;
                }
                let Some(idx) = idx else {
                    out.insert(f.join(" "));
                    continue;
                };
                for alt in &self.rules[&f[idx]] {
                    let mut next = Vec::with_capacity(f.len() - 1 + alt.len());
                    next.extend_from_slice(&f[..idx]);
                    next.extend_from_slice(alt);
                    next.extend_from_slice(&f[idx + 1..]);
                    if next.len() <= 3 * n + 2 {
                        let key = next.join(" ");
                        if seen.insert(key) {
                            queue.push_back(next);
                        }
                    }
                }
            }
            out
        }

        fn sentences(&self, n: usize) -> Vec<Vec<String>> {
            self.strings(n)
                .into_iter()
                .map(|s| s.split_whitespace().map(str::to_string).collect())
                .collect()
        }

        fn first_sets(&self) -> BTreeMap<String, BTreeSet<String>> {
            let null = self.nullable();
            let mut f: BTreeMap<String, BTreeSet<String>> = self
                .rules
                .keys()
                .map(|n| (n.clone(), BTreeSet::new()))
                .collect();
            loop {
                let mut changed = false;
                for (lhs, alts) in &self.rules {
                    for alt in alts {
                        for s in alt {
                            if !self.is_nt(s) {
                                if f.get_mut(lhs).unwrap().insert(s.clone()) {
                                    changed = true;
                                }
                                break;
                            }
                            let fs: Vec<String> = f[s].iter().cloned().collect();
                            for t in fs {
                                if f.get_mut(lhs).unwrap().insert(t) {
                                    changed = true;
                                }
                            }
                            if !null.contains(s) {
                                break;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            f
        }

        fn build_lr1(&self) -> (Lr1, Vec<String>) {
            #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
            struct LrItem {
                lhs: String,
                alt: usize,
                dot: usize,
                la: String,
            }
            const AUG: &str = "S'";
            let mut rules = self.rules.clone();
            rules.insert(AUG.to_string(), vec![vec![self.start.clone()]]);
            let ag = Grammar {
                name: self.name.clone(),
                span: self.span,
                start: AUG.to_string(),
                rules,
                order: Vec::new(),
                tokens: BTreeSet::new(),
                samples: Vec::new(),
                spans: Vec::new(),
            };
            let first = ag.first_sets();
            let null = ag.nullable();
            let first_of = |syms: &[String], la: &str| -> Vec<String> {
                let mut out = BTreeSet::new();
                let mut all = true;
                for s in syms {
                    if !ag.is_nt(s) {
                        out.insert(s.clone());
                        all = false;
                        break;
                    }
                    for t in &first[s] {
                        out.insert(t.clone());
                    }
                    if !null.contains(s) {
                        all = false;
                        break;
                    }
                }
                if all {
                    out.insert(la.to_string());
                }
                out.into_iter().collect()
            };
            let closure = |mut items: Vec<LrItem>| -> Vec<LrItem> {
                let mut seen: DetHashSet<LrItem> = items.iter().cloned().collect();
                let mut k = 0;
                while k < items.len() {
                    let it = items[k].clone();
                    k += 1;
                    let alt = &ag.rules[&it.lhs][it.alt];
                    if it.dot >= alt.len() || !ag.is_nt(&alt[it.dot]) {
                        continue;
                    }
                    let sym = &alt[it.dot];
                    for la in first_of(&alt[it.dot + 1..], &it.la) {
                        for a in 0..ag.rules[sym].len() {
                            let n = LrItem {
                                lhs: sym.clone(),
                                alt: a,
                                dot: 0,
                                la: la.clone(),
                            };
                            if seen.insert(n.clone()) {
                                items.push(n);
                            }
                        }
                    }
                }
                items.sort();
                items
            };
            let start = closure(vec![LrItem {
                lhs: AUG.to_string(),
                alt: 0,
                dot: 0,
                la: END_MARKER.to_string(),
            }]);
            let mut states = vec![start.clone()];
            let mut index: DetHashMap<Vec<LrItem>, usize> = det_map();
            index.insert(start, 0);
            let mut goto = Vec::new();
            let mut actions = Vec::new();
            let mut conflicts = Vec::new();
            let mut s = 0usize;
            while s < states.len() {
                goto.push(BTreeMap::new());
                actions.push(BTreeMap::new());
                let mut by_sym: BTreeMap<String, Vec<LrItem>> = BTreeMap::new();
                for it in &states[s] {
                    let alt = &ag.rules[&it.lhs][it.alt];
                    if it.dot < alt.len() {
                        let sym = alt[it.dot].clone();
                        by_sym.entry(sym).or_default().push(LrItem {
                            lhs: it.lhs.clone(),
                            alt: it.alt,
                            dot: it.dot + 1,
                            la: it.la.clone(),
                        });
                        continue;
                    }
                    let act = if it.lhs == AUG {
                        "acc".to_string()
                    } else {
                        format!("r{}/{}", it.lhs, it.alt)
                    };
                    if let Some(prev) = actions[s].get(&it.la)
                        && prev != &act
                    {
                        conflicts.push(format!("state {s} on {}: {prev} vs {act}", it.la));
                    }
                    actions[s].insert(it.la.clone(), act);
                }
                for (sym, items) in by_sym {
                    let next = closure(items);
                    let id = if let Some(&id) = index.get(&next) {
                        id
                    } else {
                        let id = states.len();
                        index.insert(next.clone(), id);
                        states.push(next);
                        id
                    };
                    goto[s].insert(sym.clone(), id);
                    if !ag.is_nt(&sym) {
                        let act = format!("s{id}");
                        if let Some(prev) = actions[s].get(&sym)
                            && prev != &act
                        {
                            conflicts.push(format!("state {s} on {sym}: {prev} vs {act}"));
                        }
                        actions[s].insert(sym, act);
                    }
                }
                s += 1;
            }
            (
                Lr1 {
                    rules: ag.rules,
                    states: states.len(),
                    goto,
                    actions,
                },
                conflicts,
            )
        }

        fn derivatives(&self) -> Result<Dfa, CoreDiagnostic> {
            if !self.regular() {
                return Err(diagnostic(
                    DIAG,
                    self.span,
                    format!("{} is not right-linear", self.name),
                ));
            }
            #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
            struct Suffix {
                lhs: String,
                alt: usize,
                pos: usize,
            }
            let expand = |set: &BTreeSet<Suffix>| -> BTreeSet<Suffix> {
                let mut out = BTreeSet::new();
                fn add(g: &Grammar, s: Suffix, out: &mut BTreeSet<Suffix>) {
                    if !out.insert(s.clone()) {
                        return;
                    }
                    let alt = &g.rules[&s.lhs][s.alt];
                    if s.pos < alt.len() && g.is_nt(&alt[s.pos]) {
                        let nt = &alt[s.pos];
                        for a in 0..g.rules[nt].len() {
                            add(
                                g,
                                Suffix {
                                    lhs: nt.clone(),
                                    alt: a,
                                    pos: 0,
                                },
                                out,
                            );
                        }
                    }
                }
                for s in set {
                    add(self, s.clone(), &mut out);
                }
                out
            };
            let mut init = BTreeSet::new();
            for a in 0..self.rules[&self.start].len() {
                init.insert(Suffix {
                    lhs: self.start.clone(),
                    alt: a,
                    pos: 0,
                });
            }
            let first_state = expand(&init);
            let mut states = vec![first_state.clone()];
            let mut index: DetHashMap<BTreeSet<Suffix>, usize> = det_map();
            index.insert(first_state, 0);
            let mut d = Dfa {
                start: 0,
                accept: Vec::new(),
                next: Vec::new(),
            };
            let mut i = 0;
            while i < states.len() {
                d.next.push(BTreeMap::new());
                let mut accept = false;
                let mut by_tok: BTreeMap<String, BTreeSet<Suffix>> = BTreeMap::new();
                for s in &states[i] {
                    let alt = &self.rules[&s.lhs][s.alt];
                    if s.pos == alt.len() {
                        accept = true;
                        continue;
                    }
                    let tok = &alt[s.pos];
                    if !self.is_nt(tok) {
                        by_tok.entry(tok.clone()).or_default().insert(Suffix {
                            lhs: s.lhs.clone(),
                            alt: s.alt,
                            pos: s.pos + 1,
                        });
                    }
                }
                d.accept.push(accept);
                for (tok, suf) in by_tok {
                    let next = expand(&suf);
                    let id = if let Some(&id) = index.get(&next) {
                        id
                    } else {
                        let id = states.len();
                        index.insert(next.clone(), id);
                        states.push(next);
                        id
                    };
                    d.next[i].insert(tok, id);
                }
                i += 1;
            }
            Ok(d)
        }
    }

    fn parse_samples(g: &Grammar) -> Result<Vec<Tree>, CoreDiagnostic> {
        let mut trees = Vec::with_capacity(g.samples.len());
        for (i, s) in g.samples.iter().enumerate() {
            let t = g.earley(s).map_err(|_| {
                diagnostic(
                    DIAG,
                    g.spans[i],
                    format!("{} does not accept the sentence {:?}", g.name, s.join(" ")),
                )
            })?;
            g.check_tree(&t, s)
                .map_err(|e| diagnostic(DIAG, g.spans[i], e))?;
            trees.push(t);
        }
        Ok(trees)
    }

    fn parse_traces(g: &Grammar) -> Result<Vec<String>, CoreDiagnostic> {
        let trees = parse_samples(g)?;
        let mut traces = Vec::with_capacity(trees.len());
        for (i, t) in trees.iter().enumerate() {
            let d = t.derivation();
            match g.replay(&d) {
                Ok(got) if got == g.samples[i] => traces.push(d),
                Ok(_) => {
                    return Err(diagnostic(
                        DIAG,
                        g.spans[i],
                        format!("{}: the derivation {d:?} does not replay to the sentence", g.name),
                    ));
                }
                Err(e) => {
                    return Err(diagnostic(
                        DIAG,
                        g.spans[i],
                        format!("{}: the derivation {d:?} does not replay to the sentence ({e})", g.name),
                    ));
                }
            }
        }
        Ok(traces)
    }

    fn recognized(v: &DomainView, p: &Program) -> BTreeMap<usize, Vec<(String, Span)>> {
        let by_decl: DetHashMap<&str, usize> = p
            .grammars
            .iter()
            .enumerate()
            .map(|(i, g)| (g.name.as_str(), i))
            .collect();
        let mut out: BTreeMap<usize, Vec<(String, Span)>> = BTreeMap::new();
        for c in v.calls_of("std::grammar::recognize") {
            let args = c.runtime_args();
            if args.len() == 2
                && args[0].kind == TermKind::Var
                && let Some(&gi) = by_decl.get(args[0].name.as_str())
            {
                out.entry(gi)
                    .or_default()
                    .push((c.decl.name.clone(), c.term.span));
            }
        }
        out
    }

    fn check_recognized(v: &DomainView, p: &Program) -> Result<usize, CoreDiagnostic> {
        let mut n = 0usize;
        for (gi, calls) in recognized(v, p) {
            let g = &p.grammars[gi];
            if !g.regular() {
                let (decl, span) = &calls[0];
                return Err(diagnostic(
                    DIAG,
                    *span,
                    format!(
                        "{decl}: recognize decides right-linear grammars only, and {} is not one",
                        g.name
                    ),
                ));
            }
            n += calls.len();
        }
        Ok(n)
    }

    // --- Pass functions ---

    fn pass_grammar_typecheck(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            g.typecheck()?;
            rec.insert(
                g.name.clone(),
                json!({ "nonterminals": g.rules.len() as u64, "tokens": g.tokens.len() as u64 }),
            );
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_parse_total_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let n = check_recognized(v, &p)?;
        let mut rec = serde_json::Map::new();
        rec.insert("recognize_calls".to_string(), json!(n as u64));
        for g in &p.grammars {
            rec.insert(
                g.name.clone(),
                json!({ "left_recursive": g.left_recursive(), "regular": g.regular() }),
            );
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_intrinsic_parser_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            let trees = parse_samples(g)?;
            rec.insert(g.name.clone(), json!({ "checked_trees": trees.len() as u64 }));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_grammar_equiv_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.equivs.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for e in &p.equivs {
            let a = &p.grammars[e.left];
            let b = &p.grammars[e.right];
            let r = if a.regular() && b.regular() {
                let da = a.derivatives()?;
                let db = b.derivatives()?;
                if let Err(w) = dfa_equivalent(&da, &db) {
                    return Err(diagnostic(
                        DIAG,
                        e.span,
                        format!(
                            "{}: {} and {} differ on {:?}",
                            e.decl,
                            a.name,
                            b.name,
                            w.join(" ")
                        ),
                    )
                    .into());
                }
                json!({ "decided": true })
            } else {
                const BOUND: usize = 8;
                let la = a.strings(BOUND);
                let lb = b.strings(BOUND);
                for s in &la {
                    if !lb.contains(s) {
                        return Err(diagnostic(
                            DIAG,
                            e.span,
                            format!("{}: {s:?} is in {} but not in {}", e.decl, a.name, b.name),
                        )
                        .into());
                    }
                }
                for s in &lb {
                    if !la.contains(s) {
                        return Err(diagnostic(
                            DIAG,
                            e.span,
                            format!("{}: {s:?} is in {} but not in {}", e.decl, b.name, a.name),
                        )
                        .into());
                    }
                }
                json!({ "equal_up_to_length": BOUND as u64 })
            };
            rec.insert(e.decl.clone(), r);
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_parser_sound_complete(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            let trees = parse_samples(g)?;
            for s in g.sentences(5) {
                if g.earley(&s).is_err() {
                    return Err(diagnostic(
                        DIAG,
                        g.span,
                        format!("{}: the parser rejects its sentence {:?}", g.name, s.join(" ")),
                    )
                    .into());
                }
            }
            rec.insert(g.name.clone(), json!({ "samples": trees.len() as u64 }));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_parse_trace_cert(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            let traces = parse_traces(g)?;
            rec.insert(g.name.clone(), json!({ "derivations": traces }));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_lr1_validate(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            let (a, conflicts) = g.build_lr1();
            if let Some(first) = conflicts.first() {
                return Err(diagnostic(DIAG, g.span, format!("{} is not LR(1): {first}", g.name)).into());
            }
            for s in g.samples.iter().cloned().chain(g.sentences(5)) {
                let earley_ok = g.earley(&s).is_ok();
                if a.accepts(&s) != earley_ok {
                    return Err(diagnostic(
                        DIAG,
                        g.span,
                        format!(
                            "{}: the LR(1) automaton disagrees with the grammar on {:?}",
                            g.name,
                            s.join(" ")
                        ),
                    )
                    .into());
                }
            }
            rec.insert(g.name.clone(), json!({ "states": a.states as u64 }));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_printer_roundtrip_verify(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        if p.grammars.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for g in &p.grammars {
            let trees = parse_samples(g)?;
            for t in &trees {
                let printed = t.yield_tokens();
                let Ok(again) = g.earley(&printed) else {
                    return Err(diagnostic(
                        DIAG,
                        g.span,
                        format!(
                            "{}: printing and reparsing {:?} changes the tree",
                            g.name,
                            printed.join(" ")
                        ),
                    )
                    .into());
                };
                if again.derivation() != t.derivation() {
                    return Err(diagnostic(
                        DIAG,
                        g.span,
                        format!(
                            "{}: printing and reparsing {:?} changes the tree",
                            g.name,
                            printed.join(" ")
                        ),
                    )
                    .into());
                }
            }
            rec.insert(g.name.clone(), json!({ "round_trips": trees.len() as u64 }));
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_derivative_parser_lower(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let p = extract_program(v)?;
        let rec_map = recognized(v, &p);
        if rec_map.is_empty() {
            return Ok(None);
        }
        check_recognized(v, &p)?;
        let mut out = (*v.data).clone();
        let mut record = serde_json::Map::new();
        let mut accepts: DetHashMap<String, Decl> = det_map();
        for gi in rec_map.keys().copied() {
            let g = &p.grammars[gi];
            let d = g.derivatives()?;
            for s in g.samples.iter().cloned().chain(g.sentences(6)) {
                let earley_ok = g.earley(&s).is_ok();
                if d.matches(&s) != earley_ok {
                    return Err(diagnostic(
                        DIAG,
                        g.span,
                        format!(
                            "{}: the automaton disagrees with the grammar on {:?}",
                            g.name,
                            s.join(" ")
                        ),
                    )
                    .into());
                }
            }
            let gen_mod = splice::elaborate(&d.source(&g.name))
                .map_err(|e| diagnostic(DIAG, g.span, format!("{}: {e}", g.name)))?;
            splice::add(&mut out, gen_mod, g.span)?;
            let fn_name = format!("{}_accepts", g.name);
            if let Some(acc_d) = find_decl(&out, &fn_name) {
                accepts.insert(g.name.clone(), acc_d.clone());
            }
            record.insert(
                g.name.clone(),
                json!({ "states": d.accept.len() as u64, "function": fn_name }),
            );
        }
        let (md, _) = rewrite_module(&out, |t| {
            let (name, args) = applied_call(t)?;
            if name != "std::grammar::recognize"
                || args.len() != 2
                || args[0].kind != TermKind::Var
            {
                return None;
            }
            let acc_d = accepts.get(&args[0].name)?;
            Some(call_fn(acc_d, t.span, vec![args[1].clone()]))
        });
        Ok(Some(outcome_transform(JsonValue::Object(record), md)))
    }

    fn emit_parse_traces(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let p = extract_program(v)?;
        let mut b = String::new();
        for g in &p.grammars {
            let traces = parse_traces(g)?;
            for (i, d) in traces.iter().enumerate() {
                b.push_str(&format!("{}\t{}\t{d}\n", g.name, g.samples[i].join(" ")));
            }
        }
        if b.is_empty() {
            return Err(DomainError::Message(
                "--emit parse-trace needs a std::grammar sentence".to_string(),
            ));
        }
        Ok(b.into_bytes())
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::grammar",
        subject: "std::grammar grammar",
        effects: None,
        passes: &[
            DomainPassSpec { name: "grammar-typecheck", class: DomainClass::Check, run: pass_grammar_typecheck },
            DomainPassSpec { name: "parse-total-check", class: DomainClass::Check, run: pass_parse_total_check },
            DomainPassSpec { name: "intrinsic-parser-verify", class: DomainClass::Check, run: pass_intrinsic_parser_verify },
            DomainPassSpec { name: "grammar-equiv-check", class: DomainClass::Check, run: pass_grammar_equiv_check },
            DomainPassSpec { name: "parser-sound-complete", class: DomainClass::Check, run: pass_parser_sound_complete },
            DomainPassSpec { name: "parse-trace-cert", class: DomainClass::Artifact, run: pass_parse_trace_cert },
            DomainPassSpec { name: "lr1-validate", class: DomainClass::Check, run: pass_lr1_validate },
            DomainPassSpec { name: "printer-roundtrip-verify", class: DomainClass::Check, run: pass_printer_roundtrip_verify },
            DomainPassSpec { name: "derivative-parser-lower", class: DomainClass::Transform, run: pass_derivative_parser_lower },
        ],
        emitters: &[DomainEmitterSpec {
            name: "parse-trace",
            emit: emit_parse_traces,
        }],
    };
}

// ===========================================================================
// 5. ONLINE ALGORITHMS, ERASURE-CODED STORAGE & PROVENANCE (`online`)
// ===========================================================================

mod online_mod {
    use super::*;

    const ONLINE_DIAG: &str = "domain-online";
    const STORAGE_DIAG: &str = "domain-storage";
    const PROV_DIAG: &str = "domain-prov";

    const SEMIRING_LAWS: &[Law] = &[
        Law {
            name: "commutativity",
            statement: "std::provenance::plusOf(I,$1,$2) = std::provenance::plusFlipped(I,$1,$2)",
        },
        Law {
            name: "distributivity",
            statement: "std::provenance::timesOver(I,$1,$2,$3) = std::provenance::timesSpread(I,$1,$2,$3)",
        },
        Law {
            name: "plus unit",
            statement: "std::provenance::plusNone(I,$1) = $1",
        },
        Law {
            name: "times unit",
            statement: "std::provenance::timesSingle(I,$1) = $1",
        },
    ];

    // --- Online Paging ---

    struct OnlineProblem {
        decl: String,
        span: Span,
        algorithm: String,
        k: i64,
        lookahead: i64,
        alpha: f64,
        additive: i64,
        requests: Vec<String>,
        ws: i64,
        win: i64,
    }

    fn extract_online(v: &DomainView) -> Result<Vec<OnlineProblem>, CoreDiagnostic> {
        let r = ValueReader::new(v, ONLINE_DIAG);
        let mut out = Vec::new();
        for t in v.events(&["Online"]) {
            let mut pr = OnlineProblem {
                decl: t.decl.clone(),
                span: t.span,
                algorithm: String::new(),
                k: 0,
                lookahead: 0,
                alpha: 0.0,
                additive: 0,
                requests: Vec::new(),
                ws: 0,
                win: 0,
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.len() != 1 {
                    continue;
                }
                let x = &ev.values[0];
                match ev.op.as_str() {
                    "pager" => {
                        pr.span = ev.span;
                        let pol = r.field(x, "policy", ev.span)?;
                        pr.algorithm = match pol.ctor_base() {
                            "Lru" => "lru",
                            "Fifo" => "fifo",
                            "RandomMarking" => "marking",
                            "Belady" => "belady",
                            _ => "",
                        }
                        .to_string();
                        pr.k = r.int_field(x, "cacheSize", ev.span)?;
                        pr.lookahead = r.int_field(x, "lookahead", ev.span)?;
                        pr.additive = r.int_field(x, "additive", ev.span)?;
                        let ratio = r.int_field(x, "ratioPermille", ev.span)?;
                        pr.alpha = ratio as f64 / 1000.0;
                    }
                    "requests" => {
                        for p in r.ints(x, ev.span, "the requested pages")? {
                            pr.requests.push(p.to_string());
                        }
                    }
                    "workingSet" => {
                        pr.ws = r.int_field(x, "pages", ev.span)?;
                        pr.win = r.int_field(x, "window", ev.span)?;
                    }
                    _ => continue,
                }
                active = true;
            }
            if active {
                out.push(pr);
            }
        }
        Ok(out)
    }

    fn harmonic(k: i64) -> f64 {
        let mut h = 0.0;
        for i in 1..=k {
            h += 1.0 / i as f64;
        }
        h
    }

    fn paging_faults(
        alg: &str,
        k: usize,
        reqs: &[String],
        mut rng: Option<&mut dyn FnMut(usize) -> usize>,
    ) -> Result<usize, String> {
        let mut cache: BTreeMap<String, usize> = BTreeMap::new();
        let mut marked: DetHashSet<String> = det_set();
        let mut faults = 0usize;
        for (t, p) in reqs.iter().enumerate() {
            if cache.contains_key(p) {
                if alg == "lru" || alg == "marking" {
                    cache.insert(p.clone(), t);
                }
                marked.insert(p.clone());
                continue;
            }
            faults += 1;
            if cache.len() == k {
                let victim = match alg {
                    "lru" | "fifo" => {
                        let mut best_q = String::new();
                        let mut best_at = usize::MAX;
                        for (q, &at) in &cache {
                            if at < best_at || (at == best_at && q < &best_q) {
                                best_q = q.clone();
                                best_at = at;
                            }
                        }
                        best_q
                    }
                    "belady" => {
                        let mut best_q = String::new();
                        let mut far = 0usize;
                        let mut any = false;
                        for q in cache.keys() {
                            let next = reqs[t + 1..]
                                .iter()
                                .position(|r| r == q)
                                .map_or(reqs.len() + 1, |off| t + 1 + off);
                            if !any || next > far || (next == far && q < &best_q) {
                                best_q = q.clone();
                                far = next;
                                any = true;
                            }
                        }
                        best_q
                    }
                    "marking" => {
                        let mut unmarked: Vec<String> = cache
                            .keys()
                            .filter(|q| !marked.contains(*q))
                            .cloned()
                            .collect();
                        if unmarked.is_empty() {
                            marked.clear();
                            unmarked = cache.keys().cloned().collect();
                        }
                        unmarked.sort();
                        if let Some(ref mut r) = rng {
                            unmarked[r(unmarked.len())].clone()
                        } else {
                            let mut best_q = String::new();
                            let mut best_at = usize::MAX;
                            for q in &unmarked {
                                let at = cache[q];
                                if at < best_at {
                                    best_q = q.clone();
                                    best_at = at;
                                }
                            }
                            best_q
                        }
                    }
                    _ => return Err(format!("online: unknown algorithm {alg:?}")),
                };
                cache.remove(&victim);
                marked.remove(&victim);
            }
            cache.insert(p.clone(), t);
            marked.insert(p.clone());
        }
        Ok(faults)
    }

    impl OnlineProblem {
        fn check_lookahead(&self) -> Result<&'static str, CoreDiagnostic> {
            if self.lookahead < -1 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!("{}: invalid lookahead {}", self.decl, self.lookahead),
                ));
            }
            match self.algorithm.as_str() {
                "belady" => {
                    if self.lookahead < self.requests.len() as i64 {
                        return Err(diagnostic(
                            ONLINE_DIAG,
                            self.span,
                            format!(
                                "{}: belady reads the future but lookahead is {}",
                                self.decl, self.lookahead
                            ),
                        ));
                    }
                    Ok("offline")
                }
                "lru" | "fifo" | "marking" => Ok("online"),
                _ => Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!("{}: unknown algorithm {:?}", self.decl, self.algorithm),
                )),
            }
        }

        fn theoretical_ratio(&self, randomized: bool) -> f64 {
            match self.algorithm.as_str() {
                "belady" => 1.0,
                "marking" if randomized => 2.0 * harmonic(self.k),
                _ => self.k as f64,
            }
        }

        fn check_competitive(&self) -> Result<(usize, usize), CoreDiagnostic> {
            if self.k < 1 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!("{}: cache size must be positive", self.decl),
                ));
            }
            let randomized = self.algorithm == "marking";
            let bound = self.theoretical_ratio(randomized);
            if self.alpha < bound - 1e-9 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: claimed ratio {:.3} below the tight bound {:.3}",
                        self.decl, self.alpha, bound
                    ),
                ));
            }
            let alg = paging_faults(&self.algorithm, self.k as usize, &self.requests, None)
                .map_err(|e| diagnostic(ONLINE_DIAG, self.span, e))?;
            let opt = paging_faults("belady", self.k as usize, &self.requests, None).unwrap_or(0);
            if (alg as f64) > self.alpha * (opt as f64) + (self.additive as f64) {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: {alg} faults exceed {:.3}·{opt} + {}",
                        self.decl, self.alpha, self.additive
                    ),
                ));
            }
            Ok((alg, opt))
        }

        fn check_workload(&self) -> Result<(), CoreDiagnostic> {
            if self.win <= 0 {
                return Ok(());
            }
            let w = self.win as usize;
            if w > self.requests.len() {
                return Ok(());
            }
            for i in 0..=(self.requests.len() - w) {
                let mut set = det_set();
                for r in &self.requests[i..i + w] {
                    set.insert(r);
                }
                if set.len() as i64 > self.ws {
                    return Err(diagnostic(
                        ONLINE_DIAG,
                        self.span,
                        format!(
                            "{}: window at {i} touches {} pages > {}",
                            self.decl,
                            set.len(),
                            self.ws
                        ),
                    ));
                }
            }
            Ok(())
        }

        fn phases(&self) -> Result<Vec<usize>, CoreDiagnostic> {
            let k = self.k.max(0) as usize;
            let mut starts = Vec::new();
            let mut set = det_set();
            for (i, r) in self.requests.iter().enumerate() {
                if !set.contains(r) && set.len() == k {
                    set.clear();
                }
                if set.is_empty() {
                    starts.push(i);
                }
                set.insert(r);
            }
            let alg = paging_faults(&self.algorithm, k, &self.requests, None)
                .map_err(|e| diagnostic(ONLINE_DIAG, self.span, e))?;
            let opt = paging_faults("belady", k, &self.requests, None).unwrap_or(0);
            let phases = starts.len();
            if self.algorithm != "fifo" && self.algorithm != "belady" && alg > k * phases {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!("{}: {alg} faults exceed k per phase ({phases} phases)", self.decl),
                ));
            }
            if phases > 0 && opt < phases - 1 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: OPT {opt} below the phase lower bound {}",
                        self.decl,
                        phases - 1
                    ),
                ));
            }
            Ok(starts)
        }

        fn expected_marking_bound(&self) -> Result<(f64, f64), CoreDiagnostic> {
            if self.k < 1 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!("{}: cache size must be positive", self.decl),
                ));
            }
            if self.algorithm == "marking"
                && self.alpha > 0.0
                && self.alpha < self.theoretical_ratio(true) - 1e-9
            {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: claimed randomized ratio {:.3} below 2H_{} = {:.3}",
                        self.decl,
                        self.alpha,
                        self.k,
                        self.theoretical_ratio(true)
                    ),
                ));
            }
            let k = self.k as usize;
            let mut bound = 0.0;
            let mut new_total = 0.0;
            let mut prev = det_set();
            let mut cur = det_set();
            let mut m = 0i64;
            let flush = |m: i64, bound: &mut f64, new_total: &mut f64| {
                *bound += (m as f64) * (harmonic(self.k) - harmonic(m) + 1.0);
                *new_total += m as f64;
            };
            for r in &self.requests {
                if !cur.contains(r) && cur.len() == k {
                    flush(m, &mut bound, &mut new_total);
                    prev = std::mem::take(&mut cur);
                    m = 0;
                }
                if cur.insert(r) && !prev.contains(r) {
                    m += 1;
                }
            }
            flush(m, &mut bound, &mut new_total);
            let mut mean = 0.0;
            for seed in 0..64u64 {
                let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                let mut rng = |n: usize| -> usize {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s % n as u64) as usize
                };
                let f = paging_faults("marking", k, &self.requests, Some(&mut rng))
                    .map_err(|e| diagnostic(ONLINE_DIAG, self.span, e))?;
                mean += f as f64 / 64.0;
            }
            if mean > bound + 1e-9 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: random marking averaged {mean:.2} faults above the bound {bound:.2}",
                        self.decl
                    ),
                ));
            }
            Ok((bound, new_total / 2.0))
        }

        fn lower_bound(&self) -> Result<f64, CoreDiagnostic> {
            if self.algorithm == "belady" || self.k < 1 {
                return Ok(1.0);
            }
            if self.algorithm == "marking" {
                let lb = harmonic(self.k);
                if self.alpha > 0.0 && self.alpha < lb - 1e-9 {
                    return Err(diagnostic(
                        ONLINE_DIAG,
                        self.span,
                        format!(
                            "{}: claimed randomized ratio {:.3} below lower bound H_{} = {lb:.3}",
                            self.decl, self.alpha, self.k
                        ),
                    ));
                }
                return Ok(lb);
            }
            let k = self.k as usize;
            let pages: Vec<String> = (0..=k).map(|i| format!("a{i}")).collect();
            let mut reqs = Vec::new();
            let n = 40 * k;
            while reqs.len() < n {
                let f1 = paging_faults(&self.algorithm, k, &reqs, None)
                    .map_err(|e| diagnostic(ONLINE_DIAG, self.span, e))?;
                let mut progressed = false;
                for q in &pages {
                    let mut cand = reqs.clone();
                    cand.push(q.clone());
                    let f2 = paging_faults(&self.algorithm, k, &cand, None)
                        .map_err(|e| diagnostic(ONLINE_DIAG, self.span, e))?;
                    if f2 > f1 {
                        reqs = cand;
                        progressed = true;
                        break;
                    }
                }
                if !progressed {
                    break;
                }
            }
            let alg = paging_faults(&self.algorithm, k, &reqs, None).unwrap_or(0);
            let opt = paging_faults("belady", k, &reqs, None).unwrap_or(0);
            let ratio = alg.saturating_sub(k) as f64 / opt.saturating_sub(k).max(1) as f64;
            if self.alpha > 0.0 && self.alpha < ratio - 1e-9 {
                return Err(diagnostic(
                    ONLINE_DIAG,
                    self.span,
                    format!(
                        "{}: claimed ratio {:.3} below the certified lower bound {ratio:.3}",
                        self.decl, self.alpha
                    ),
                ));
            }
            Ok(ratio)
        }
    }

    // --- Erasure-Coded Storage over GF(2^8) ---

    struct GfTables {
        exp: [u8; 512],
        log: [u8; 256],
    }

    fn gf_tables() -> &'static GfTables {
        static GF: OnceLock<GfTables> = OnceLock::new();
        GF.get_or_init(|| {
            let mut exp = [0u8; 512];
            let mut log = [0u8; 256];
            let mut x = 1usize;
            for (i, slot) in exp.iter_mut().enumerate().take(255) {
                *slot = x as u8;
                log[x] = i as u8;
                x <<= 1;
                if (x & 0x100) != 0 {
                    x ^= 0x11b;
                }
                x ^= *slot as usize;
            }
            for i in 255..512 {
                exp[i] = exp[i - 255];
            }
            GfTables { exp, log }
        })
    }

    fn gf_mul(a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            return 0;
        }
        let gf = gf_tables();
        gf.exp[gf.log[a as usize] as usize + gf.log[b as usize] as usize]
    }

    fn gf_inv(a: u8) -> u8 {
        let gf = gf_tables();
        gf.exp[255 - gf.log[a as usize] as usize]
    }

    #[derive(Clone, Default)]
    struct Code {
        kind: String,
        n: usize,
        k: usize,
        groups: usize,
        globals: usize,
    }

    impl Code {
        fn generator(&self) -> Vec<Vec<u8>> {
            let mut g = Vec::new();
            for i in 0..self.k {
                let mut row = vec![0u8; self.k];
                row[i] = 1;
                g.push(row);
            }
            let cauchy = |i: usize| -> Vec<u8> {
                (0..self.k)
                    .map(|j| gf_inv(((self.k + i) as u8) ^ (j as u8)))
                    .collect()
            };
            match self.kind.as_str() {
                "rs" => {
                    for i in 0..(self.n - self.k) {
                        g.push(cauchy(i));
                    }
                }
                "lrc" => {
                    let size = self.k / self.groups;
                    for gi in 0..self.groups {
                        let mut row = vec![0u8; self.k];
                        for slot in &mut row[gi * size..(gi + 1) * size] {
                            *slot = 1;
                        }
                        g.push(row);
                    }
                    for i in 0..self.globals {
                        g.push(cauchy(i));
                    }
                }
                _ => {}
            }
            g
        }

        fn encode(&self, data: &[u8]) -> Vec<u8> {
            let g = self.generator();
            g.iter()
                .map(|row| {
                    row.iter()
                        .zip(data.iter())
                        .fold(0u8, |acc, (&x, &d)| acc ^ gf_mul(x, d))
                })
                .collect()
        }

        fn solve(&self, avail: &[usize], shards: &[u8]) -> Result<Vec<u8>, String> {
            let g = self.generator();
            let k = self.k;
            let mut rows: Vec<Vec<u8>> = avail
                .iter()
                .map(|&i| {
                    let mut r = g[i].clone();
                    r.push(shards[i]);
                    r
                })
                .collect();
            let mut rank = 0usize;
            for col in 0..k {
                if rank >= rows.len() {
                    break;
                }
                let Some(piv) = (rank..rows.len()).find(|&r| rows[r][col] != 0) else {
                    continue;
                };
                rows.swap(rank, piv);
                let f = gf_inv(rows[rank][col]);
                for cell in &mut rows[rank] {
                    *cell = gf_mul(*cell, f);
                }
                let piv_row = rows[rank].clone();
                for (r, row) in rows.iter_mut().enumerate() {
                    if r != rank && row[col] != 0 {
                        let m = row[col];
                        for (cell, &pv) in row.iter_mut().zip(piv_row.iter()) {
                            *cell ^= gf_mul(m, pv);
                        }
                    }
                }
                rank += 1;
            }
            if rank < k {
                return Err(format!(
                    "storage: erasure pattern is not decodable (rank {rank} < {k})"
                ));
            }
            let mut data = vec![0u8; k];
            for row in rows.iter().take(k) {
                let col = row[..k].iter().position(|&v| v != 0).unwrap_or(0);
                data[col] = row[k];
            }
            Ok(data)
        }

        fn check_params(&self) -> Result<(), String> {
            match self.kind.as_str() {
                "rs" => {
                    if self.k < 1 || self.n <= self.k || self.n > 255 {
                        return Err(format!(
                            "storage: RS({},{}) needs 1 ≤ k < n ≤ 255",
                            self.n, self.k
                        ));
                    }
                }
                "lrc" => {
                    if self.groups < 1
                        || !self.k.is_multiple_of(self.groups)
                        || self.globals < 1
                        || self.n > 255
                    {
                        return Err(format!(
                            "storage: LRC(k={}, l={}, r={}) needs l | k and r ≥ 1",
                            self.k, self.groups, self.globals
                        ));
                    }
                }
                _ => return Err(format!("storage: unknown code {:?}", self.kind)),
            }
            Ok(())
        }

        fn tolerance(&self) -> usize {
            if self.kind == "rs" {
                self.n - self.k
            } else {
                self.globals + 1
            }
        }
    }

    struct RepairPlan {
        lost: i64,
        helpers: Vec<i64>,
        span: Span,
    }

    struct StorageProgram {
        decl: String,
        span: Span,
        code_span: Span,
        open: bool,
        plans: Vec<RepairPlan>,
        stripe_spans: BTreeMap<String, Vec<Span>>,
        code: Code,
        data: Vec<u8>,
        stripes: BTreeMap<String, Vec<&'static str>>,
        place: BTreeMap<usize, i64>,
        rack_fail: usize,
        weights: [f64; 3],
    }

    fn extract_storage(v: &DomainView) -> Result<Vec<StorageProgram>, CoreDiagnostic> {
        let r = ValueReader::new(v, STORAGE_DIAG);
        let mut out = Vec::new();
        for t in v.events(&["Storage"]) {
            let mut g = StorageProgram {
                decl: t.decl.clone(),
                span: t.span,
                code_span: t.span,
                open: false,
                plans: Vec::new(),
                stripe_spans: BTreeMap::new(),
                code: Code::default(),
                data: Vec::new(),
                stripes: BTreeMap::new(),
                place: BTreeMap::new(),
                rack_fail: 0,
                weights: [0.0; 3],
            };
            let mut active = false;
            for ev in &t.events {
                if ev.values.is_empty() {
                    continue;
                }
                match ev.op.as_str() {
                    "code" => {
                        g.code_span = ev.span;
                        let c = &ev.values[0];
                        let mut ns = Vec::with_capacity(c.fields.len());
                        for f in &c.fields {
                            ns.push(r.int(f, ev.span, "a code parameter")? as usize);
                        }
                        match c.ctor_base() {
                            "ReedSolomon" if ns.len() == 2 => {
                                g.code = Code {
                                    kind: "rs".to_string(),
                                    n: ns[0],
                                    k: ns[1],
                                    groups: 0,
                                    globals: 0,
                                };
                            }
                            "LocalRepair" if ns.len() == 3 => {
                                g.code = Code {
                                    kind: "lrc".to_string(),
                                    k: ns[0],
                                    groups: ns[1],
                                    globals: ns[2],
                                    n: ns[0] + ns[1] + ns[2],
                                };
                            }
                            "AnyCode" if ns.len() == 2 => {
                                g.open = true;
                                g.code = Code {
                                    kind: "rs".to_string(),
                                    k: ns[0],
                                    n: ns[0] + ns[1],
                                    groups: 0,
                                    globals: 0,
                                };
                            }
                            _ => {}
                        }
                    }
                    "payload" => {
                        for b in r.ints(&ev.values[0], ev.span, "the payload")? {
                            if !(0..=255).contains(&b) {
                                return Err(diagnostic(
                                    STORAGE_DIAG,
                                    ev.span,
                                    format!("{}: {b} is not a byte", t.decl),
                                ));
                            }
                            g.data.push(b as u8);
                        }
                    }
                    "stripe" if ev.values.len() >= 2 => {
                        let name = r.str_val(&ev.values[0], ev.span, "a stripe name")?;
                        let step = match ev.values[1].ctor_base() {
                            "WriteData" => "write",
                            "WriteParity" => "parity",
                            "CommitStripe" => "commit",
                            "CrashStripe" => "crash",
                            "RecoverStripe" => "recover",
                            _ => "",
                        };
                        g.stripes.entry(name.clone()).or_default().push(step);
                        g.stripe_spans.entry(name).or_default().push(ev.span);
                    }
                    "place" => {
                        let shard = r.int_field(&ev.values[0], "shard", ev.span)? as usize;
                        let rack = r.int_field(&ev.values[0], "rack", ev.span)?;
                        g.place.insert(shard, rack);
                    }
                    "rackFailures" => {
                        g.rack_fail = r.int(&ev.values[0], ev.span, "the rack failures")? as usize;
                    }
                    "repair" => {
                        let lost = r.int_field(&ev.values[0], "lostShard", ev.span)?;
                        let hv = r.field(&ev.values[0], "helpers", ev.span)?;
                        let helpers = r.ints(&hv, ev.span, "the helpers")?;
                        g.plans.push(RepairPlan {
                            lost,
                            helpers,
                            span: ev.span,
                        });
                    }
                    "workload" => {
                        for (i, f) in ["reads", "repairs", "overhead"].iter().enumerate() {
                            let n = r.int_field(&ev.values[0], f, ev.span)?;
                            g.weights[i] = n as f64 / 1000.0;
                        }
                    }
                    _ => continue,
                }
                active = true;
            }
            if active {
                g.code
                    .check_params()
                    .map_err(|e| diagnostic(STORAGE_DIAG, g.code_span, format!("{}: {e}", g.decl)))?;
                if g.data.len() != g.code.k {
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        g.code_span,
                        format!(
                            "{}: {} data bytes for k = {}",
                            g.decl,
                            g.data.len(),
                            g.code.k
                        ),
                    ));
                }
                out.push(g);
            }
        }
        Ok(out)
    }

    impl StorageProgram {
        fn rebuild(&self, lost: usize, helpers: &[usize], shards: &[u8]) -> Option<u8> {
            if self.code.kind == "lrc" && lost < self.code.k + self.code.groups {
                let size = self.code.k / self.code.groups;
                let grp = if lost >= self.code.k {
                    lost - self.code.k
                } else {
                    lost / size
                };
                let mut group = det_set();
                group.insert(self.code.k + grp);
                for j in grp * size..(grp + 1) * size {
                    group.insert(j);
                }
                group.remove(&lost);
                if helpers.len() == group.len() && helpers.iter().all(|h| group.contains(h)) {
                    let x = helpers.iter().fold(0u8, |acc, &h| acc ^ shards[h]);
                    return Some(x);
                }
            }
            let data = self.code.solve(helpers, shards).ok()?;
            Some(self.code.encode(&data)[lost])
        }

        fn check_plans(&self) -> Result<BTreeMap<i64, usize>, CoreDiagnostic> {
            let shards = self.code.encode(&self.data);
            let mut out = BTreeMap::new();
            for p in &self.plans {
                if p.lost < 0 || p.lost as usize >= self.code.n {
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        p.span,
                        format!("{}: shard {} is not a shard of the code", self.decl, p.lost),
                    ));
                }
                let mut seen = det_set();
                let mut helpers_u = Vec::with_capacity(p.helpers.len());
                for &h in &p.helpers {
                    if h < 0 || h as usize >= self.code.n || h == p.lost || !seen.insert(h) {
                        return Err(diagnostic(
                            STORAGE_DIAG,
                            p.span,
                            format!(
                                "{}: helper {h} is not a distinct surviving shard",
                                self.decl
                            ),
                        ));
                    }
                    helpers_u.push(h as usize);
                }
                let lost_u = p.lost as usize;
                match self.rebuild(lost_u, &helpers_u, &shards) {
                    Some(got) if got == shards[lost_u] => {}
                    _ => {
                        return Err(diagnostic(
                            STORAGE_DIAG,
                            p.span,
                            format!(
                                "{}: shards {} cannot rebuild shard {}",
                                self.decl,
                                fmt_go_slice(&p.helpers),
                                p.lost
                            ),
                        ));
                    }
                }
                out.insert(p.lost, p.helpers.len());
            }
            Ok(out)
        }

        fn repair_minimal(&self) -> Result<BTreeMap<i64, usize>, CoreDiagnostic> {
            let shards = self.code.encode(&self.data);
            let mut out = BTreeMap::new();
            for plan in &self.plans {
                let lost = plan.lost as usize;
                let (helpers, got) =
                    if self.code.kind == "lrc" && lost < self.code.k + self.code.groups {
                        let size = self.code.k / self.code.groups;
                        let grp = if lost >= self.code.k {
                            lost - self.code.k
                        } else {
                            lost / size
                        };
                        let mut hs = Vec::new();
                        let mut x = 0u8;
                        for j in (grp * size..(grp + 1) * size).chain(std::iter::once(self.code.k + grp)) {
                            if j != lost {
                                hs.push(j);
                                x ^= shards[j];
                            }
                        }
                        (hs, x)
                    } else {
                        let hs: Vec<usize> = (0..self.code.n)
                            .filter(|&i| i != lost)
                            .take(self.code.k)
                            .collect();
                        let data = self
                            .code
                            .solve(&hs, &shards)
                            .map_err(|e| diagnostic(STORAGE_DIAG, self.span, e))?;
                        (hs, self.code.encode(&data)[lost])
                    };
                if got != shards[lost] {
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        self.span,
                        format!(
                            "{}: repair of shard {lost} produced {got}, want {}",
                            self.decl, shards[lost]
                        ),
                    ));
                }
                out.insert(plan.lost, helpers.len());
            }
            Ok(out)
        }

        fn check_stripes(&self) -> Result<(), CoreDiagnostic> {
            for (s, evs) in &self.stripes {
                let mut st = "idle";
                for (i, &ev) in evs.iter().enumerate() {
                    let next = match (st, ev) {
                        ("idle", "write") => Some("written"),
                        ("written", "parity") => Some("parity"),
                        ("written", "crash") => Some("crashed"),
                        ("parity", "commit") => Some("idle"),
                        ("parity", "crash") => Some("crashed"),
                        ("crashed", "recover") => Some("idle"),
                        _ => None,
                    };
                    let Some(to) = next else {
                        return Err(diagnostic(
                            STORAGE_DIAG,
                            self.stripe_spans[s][i],
                            format!("{}: stripe {s} cannot {ev} in state {st}", self.decl),
                        ));
                    };
                    st = to;
                }
                if st != "idle" {
                    let span = *self.stripe_spans[s].last().unwrap();
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        span,
                        format!("{}: stripe {s} ends in state {st}", self.decl),
                    ));
                }
            }
            Ok(())
        }

        fn check_durability(&self) -> Result<usize, CoreDiagnostic> {
            if self.place.is_empty() {
                return Ok(0);
            }
            let mut racks: BTreeSet<i64> = BTreeSet::new();
            for i in 0..self.code.n {
                let Some(&r) = self.place.get(&i) else {
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        self.span,
                        format!("{}: shard {i} unplaced", self.decl),
                    ));
                };
                racks.insert(r);
            }
            let ids: Vec<i64> = racks.into_iter().collect();
            let shards = self.code.encode(&self.data);
            let mut checked = 0usize;
            let mut down = BTreeSet::new();
            fn rec(
                g: &StorageProgram,
                ids: &[i64],
                shards: &[u8],
                start: usize,
                down: &mut BTreeSet<i64>,
                checked: &mut usize,
            ) -> Result<(), CoreDiagnostic> {
                if down.len() == g.rack_fail {
                    let avail: Vec<usize> = (0..g.code.n)
                        .filter(|i| !down.contains(&g.place[i]))
                        .collect();
                    *checked += 1;
                    let Ok(data) = g.code.solve(&avail, shards) else {
                        let ds: Vec<i64> = down.iter().copied().collect();
                        return Err(diagnostic(
                            STORAGE_DIAG,
                            g.span,
                            format!("{}: losing racks {} loses data", g.decl, fmt_go_slice(&ds)),
                        ));
                    };
                    if data != g.data {
                        return Err(diagnostic(
                            STORAGE_DIAG,
                            g.span,
                            format!("{}: decoding after rack loss is wrong", g.decl),
                        ));
                    }
                    return Ok(());
                }
                for i in start..ids.len() {
                    down.insert(ids[i]);
                    rec(g, ids, shards, i + 1, down, checked)?;
                    down.remove(&ids[i]);
                }
                Ok(())
            }
            rec(self, &ids, &shards, 0, &mut down, &mut checked)?;
            Ok(checked)
        }

        fn inject_faults(&self) -> Result<usize, CoreDiagnostic> {
            let shards = self.code.encode(&self.data);
            let n = self.code.n;
            let t = self.code.tolerance();
            let mut patterns = 0usize;
            let mut erased = vec![false; n];
            fn rec(
                g: &StorageProgram,
                shards: &[u8],
                start: usize,
                left: usize,
                erased: &mut [bool],
                patterns: &mut usize,
            ) -> Result<(), CoreDiagnostic> {
                let avail: Vec<usize> = (0..g.code.n).filter(|&i| !erased[i]).collect();
                *patterns += 1;
                let data = g
                    .code
                    .solve(&avail, shards)
                    .map_err(|e| diagnostic(STORAGE_DIAG, g.span, format!("{}: {e}", g.decl)))?;
                if data != g.data {
                    return Err(diagnostic(
                        STORAGE_DIAG,
                        g.span,
                        format!("{}: wrong decode after erasures", g.decl),
                    ));
                }
                if left == 0 {
                    return Ok(());
                }
                for i in start..g.code.n {
                    erased[i] = true;
                    rec(g, shards, i + 1, left - 1, erased, patterns)?;
                    erased[i] = false;
                }
                Ok(())
            }
            rec(self, &shards, 0, t, &mut erased, &mut patterns)?;
            Ok(patterns)
        }

        fn candidates(&self) -> (Code, Code) {
            let k = self.code.k;
            let tol = self.code.tolerance();
            let mut groups = 1usize;
            for d in 2..=k {
                if k.is_multiple_of(d) && k / d >= 2 {
                    groups = d;
                    break;
                }
            }
            let rs = Code {
                kind: "rs".to_string(),
                k,
                n: k + tol,
                groups: 0,
                globals: 0,
            };
            let globals = tol.saturating_sub(1).max(1);
            let lrc = Code {
                kind: "lrc".to_string(),
                k,
                groups,
                globals,
                n: k + groups + globals,
            };
            (rs, lrc)
        }

        fn select_code(&self) -> (&'static str, Code, BTreeMap<String, i64>) {
            let (rs, lrc) = self.candidates();
            let k = self.code.k as f64;
            let cost = |c: &Code| -> f64 {
                let repair = if c.kind == "lrc" {
                    (c.k / c.groups) as f64
                } else {
                    c.k as f64
                };
                self.weights[0] + self.weights[1] * repair / k + self.weights[2] * (c.n as f64) / k
            };
            let rs_c = cost(&rs);
            let lrc_c = cost(&lrc);
            let mut costs = BTreeMap::new();
            costs.insert("rs".to_string(), (rs_c * 1000.0) as i64);
            costs.insert("lrc".to_string(), (lrc_c * 1000.0) as i64);
            if lrc_c < rs_c {
                ("lrc", lrc, costs)
            } else {
                ("rs", rs, costs)
            }
        }
    }

    // --- Provenance Semirings N[X] ---

    #[derive(Clone, Default)]
    struct Poly(BTreeMap<String, i64>);

    impl Poly {
        fn var(x: &str) -> Self {
            let mut m = BTreeMap::new();
            m.insert(x.to_string(), 1);
            Self(m)
        }

        fn one() -> Self {
            let mut m = BTreeMap::new();
            m.insert(String::new(), 1);
            Self(m)
        }

        fn add(&self, q: &Self) -> Self {
            let mut out = self.0.clone();
            for (m, &c) in &q.0 {
                *out.entry(m.clone()).or_insert(0) += c;
            }
            Self(out)
        }

        fn mul(&self, q: &Self) -> Self {
            let mut out = BTreeMap::new();
            for (m, &c) in &self.0 {
                for (n, &d) in &q.0 {
                    let mut xs: Vec<&str> = Vec::new();
                    if !m.is_empty() {
                        xs.extend(m.split('·'));
                    }
                    if !n.is_empty() {
                        xs.extend(n.split('·'));
                    }
                    xs.sort_unstable();
                    *out.entry(xs.join("·")).or_insert(0) += c * d;
                }
            }
            Self(out)
        }

        fn render(&self) -> String {
            let mut terms = Vec::new();
            for (m, &c) in &self.0 {
                if m.is_empty() {
                    terms.push(c.to_string());
                } else if c == 1 {
                    terms.push(m.clone());
                } else {
                    terms.push(format!("{c}{m}"));
                }
            }
            if terms.is_empty() {
                "0".to_string()
            } else {
                terms.join(" + ")
            }
        }

        fn eq_poly(&self, q: &Self) -> bool {
            self.render() == q.render()
        }

        fn count(&self, val: &BTreeMap<String, i64>) -> i64 {
            let mut total = 0;
            for (m, &c) in &self.0 {
                let mut v = c;
                if !m.is_empty() {
                    for x in m.split('·') {
                        v *= val.get(x).copied().unwrap_or(0);
                    }
                }
                total += v;
            }
            total
        }

        fn eval_bool(&self, val: &BTreeMap<String, bool>) -> bool {
            for (m, &c) in &self.0 {
                if c == 0 {
                    continue;
                }
                let ok = m.is_empty() || m.split('·').all(|x| val.get(x).copied().unwrap_or(false));
                if ok {
                    return true;
                }
            }
            false
        }

        fn vars(&self) -> Vec<String> {
            let mut set = BTreeSet::new();
            for m in self.0.keys() {
                if !m.is_empty() {
                    for x in m.split('·') {
                        set.insert(x.to_string());
                    }
                }
            }
            set.into_iter().collect()
        }

        fn semiring_expr(&self) -> String {
            let wrap = |e: &str| {
                if e.contains(' ') {
                    format!("({e})")
                } else {
                    e.to_string()
                }
            };
            let mut sum = "none".to_string();
            for (m, &c) in &self.0 {
                let prod = if m.is_empty() {
                    "single".to_string()
                } else {
                    let fs: Vec<&str> = m.split('·').collect();
                    let mut p = fs[0].to_string();
                    for &f in &fs[1..] {
                        p = format!("times {} {f}", wrap(&p));
                    }
                    p
                };
                for _ in 0..c {
                    if sum == "none" {
                        sum = prod.clone();
                    } else {
                        sum = format!("plus {} {}", wrap(&sum), wrap(&prod));
                    }
                }
            }
            sum
        }
    }

    #[derive(Clone)]
    struct Relation {
        arity: usize,
        rows: BTreeMap<String, Poly>,
    }

    struct ProvStep {
        op: &'static str,
        args: Vec<String>,
        ints: Vec<i64>,
        output: String,
    }

    struct ProvProgram {
        decl: String,
        span: Span,
        forged_at: Vec<Span>,
        base: BTreeMap<String, Relation>,
        tokens: BTreeSet<String>,
        steps: Vec<ProvStep>,
        forged: Vec<String>,
    }

    fn extract_prov(v: &DomainView) -> Result<Vec<ProvProgram>, CoreDiagnostic> {
        let r = ValueReader::new(v, PROV_DIAG);
        let forged_calls = v.calls_of("std::provenance::Issued");
        let mut out = Vec::new();
        for t in v.events(&["Lineage"]) {
            let mut g = ProvProgram {
                decl: t.decl.clone(),
                span: t.span,
                forged_at: forged_calls.iter().map(|c| c.term.span).collect(),
                base: BTreeMap::new(),
                tokens: BTreeSet::new(),
                steps: Vec::new(),
                forged: Vec::new(),
            };
            let mut derived = det_set();
            let mut count: DetHashMap<String, usize> = det_map();
            for ev in &t.events {
                let mut names = Vec::new();
                let mut ints = Vec::new();
                for (i, x) in ev.values.iter().enumerate() {
                    match x.kind {
                        ValueKind::Str => names.push(x.str_val.clone()),
                        ValueKind::Int | ValueKind::Nat => ints.push(x.int),
                        _ => {
                            if (ev.op == "insert" && i == 1) || (ev.op == "project" && i == 1) {
                                continue;
                            }
                            r.str_val(x, ev.span, "a relation name")?;
                        }
                    }
                }
                match ev.op.as_str() {
                    "insert" => {
                        let fields = r.strs(&ev.values[1], ev.span, "a tuple's fields")?;
                        let rel = names[0].clone();
                        if derived.contains(&rel) {
                            g.forged.push(rel);
                            g.forged_at.push(ev.span);
                            continue;
                        }
                        let rr = g.base.entry(rel.clone()).or_insert_with(|| Relation {
                            arity: fields.len(),
                            rows: BTreeMap::new(),
                        });
                        if fields.len() != rr.arity {
                            return Err(diagnostic(
                                PROV_DIAG,
                                ev.span,
                                format!(
                                    "{}: {rel} has arity {}, the tuple has {}",
                                    t.decl,
                                    rr.arity,
                                    fields.len()
                                ),
                            ));
                        }
                        let cnt = count.entry(rel.clone()).or_insert(0);
                        *cnt += 1;
                        let first_ch = rel.chars().next().unwrap_or('t').to_lowercase();
                        let mut token = format!("{first_ch}{}", *cnt);
                        while g.tokens.contains(&token) {
                            token.push('x');
                        }
                        g.tokens.insert(token.clone());
                        let key = fields.join("\t");
                        let cur = rr.rows.get(&key).cloned().unwrap_or_default();
                        rr.rows.insert(key, cur.add(&Poly::var(&token)));
                    }
                    "join" => {
                        let out_rel = names[2].clone();
                        g.steps.push(ProvStep {
                            op: "join",
                            args: names[..2].to_vec(),
                            ints,
                            output: out_rel.clone(),
                        });
                        derived.insert(out_rel);
                    }
                    "union" => {
                        let out_rel = names[2].clone();
                        g.steps.push(ProvStep {
                            op: "union",
                            args: names[..2].to_vec(),
                            ints: Vec::new(),
                            output: out_rel.clone(),
                        });
                        derived.insert(out_rel);
                    }
                    "project" => {
                        let cols = r.ints(&ev.values[1], ev.span, "the projected columns")?;
                        let parts: Vec<String> = cols.iter().map(ToString::to_string).collect();
                        let out_rel = names[1].clone();
                        g.steps.push(ProvStep {
                            op: "project",
                            args: vec![names[0].clone(), parts.join(" ")],
                            ints: Vec::new(),
                            output: out_rel.clone(),
                        });
                        derived.insert(out_rel);
                    }
                    "select" => {
                        let out_rel = names[2].clone();
                        g.steps.push(ProvStep {
                            op: "select",
                            args: names[..2].to_vec(),
                            ints,
                            output: out_rel.clone(),
                        });
                        derived.insert(out_rel);
                    }
                    _ => {}
                }
            }
            if !g.base.is_empty() || !g.steps.is_empty() || !g.forged.is_empty() {
                out.push(g);
            }
        }
        Ok(out)
    }

    impl ProvProgram {
        fn check_forgery(&self) -> Result<(), CoreDiagnostic> {
            if let Some(&span) = self.forged_at.first() {
                return Err(diagnostic(
                    PROV_DIAG,
                    span,
                    format!(
                        "{}: provenance is forged here: tokens are issued only by Lineage.insert on a base relation",
                        self.decl
                    ),
                ));
            }
            Ok(())
        }

        fn run(&self) -> Result<BTreeMap<String, Relation>, CoreDiagnostic> {
            let mut rels = self.base.clone();
            for st in &self.steps {
                let Some(a) = rels.get(&st.args[0]).cloned() else {
                    return Err(diagnostic(
                        PROV_DIAG,
                        self.span,
                        format!("{}: unknown relation {}", self.decl, st.args[0]),
                    ));
                };
                let mut out = Relation {
                    arity: 0,
                    rows: BTreeMap::new(),
                };
                match st.op {
                    "join" => {
                        let Some(b) = rels.get(&st.args[1]).cloned() else {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: unknown relation {}", self.decl, st.args[1]),
                            ));
                        };
                        let (l, r) = (st.ints[0], st.ints[1]);
                        if l < 0 || l as usize >= a.arity || r < 0 || r as usize >= b.arity {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: join column out of range", self.decl),
                            ));
                        }
                        let (lu, ru) = (l as usize, r as usize);
                        out.arity = a.arity + b.arity;
                        for (ka, pa) in &a.rows {
                            let fa: Vec<&str> = ka.split('\t').collect();
                            for (kb, pb) in &b.rows {
                                let fb: Vec<&str> = kb.split('\t').collect();
                                if fa[lu] == fb[ru] {
                                    let key = format!("{ka}\t{kb}");
                                    let cur = out.rows.get(&key).cloned().unwrap_or_default();
                                    out.rows.insert(key, cur.add(&pa.mul(pb)));
                                }
                            }
                        }
                    }
                    "union" => {
                        let Some(b) = rels.get(&st.args[1]).cloned() else {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: union of incompatible relations", self.decl),
                            ));
                        };
                        if b.arity != a.arity {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: union of incompatible relations", self.decl),
                            ));
                        }
                        out.arity = a.arity;
                        for src in [&a, &b] {
                            for (k, p) in &src.rows {
                                let cur = out.rows.get(k).cloned().unwrap_or_default();
                                out.rows.insert(k.clone(), cur.add(p));
                            }
                        }
                    }
                    "project" => {
                        let mut cols = Vec::new();
                        for f in st.args[1].split_whitespace() {
                            let Ok(c) = f.parse::<isize>() else {
                                return Err(diagnostic(
                                    PROV_DIAG,
                                    self.span,
                                    format!("{}: bad projection column {f:?}", self.decl),
                                ));
                            };
                            if c < 0 || c as usize >= a.arity {
                                return Err(diagnostic(
                                    PROV_DIAG,
                                    self.span,
                                    format!("{}: bad projection column {f:?}", self.decl),
                                ));
                            }
                            cols.push(c as usize);
                        }
                        out.arity = cols.len();
                        for (k, p) in &a.rows {
                            let fs: Vec<&str> = k.split('\t').collect();
                            let kept: Vec<&str> = cols.iter().map(|&c| fs[c]).collect();
                            let key = kept.join("\t");
                            let cur = out.rows.get(&key).cloned().unwrap_or_default();
                            out.rows.insert(key, cur.add(p));
                        }
                    }
                    "select" => {
                        let c = st.ints[0];
                        if c < 0 || c as usize >= a.arity {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: selection column out of range", self.decl),
                            ));
                        }
                        let cu = c as usize;
                        out.arity = a.arity;
                        for (k, p) in &a.rows {
                            if k.split('\t').nth(cu) == Some(st.args[1].as_str()) {
                                out.rows.insert(k.clone(), p.clone());
                            }
                        }
                    }
                    _ => {}
                }
                rels.insert(st.output.clone(), out);
            }
            Ok(rels)
        }

        fn typecheck(&self) -> Result<BTreeMap<String, u64>, CoreDiagnostic> {
            let rels = self.run()?;
            let mut out = BTreeMap::new();
            for (name, r) in &rels {
                for (k, p) in &r.rows {
                    if k.split('\t').count() != r.arity {
                        return Err(diagnostic(
                            PROV_DIAG,
                            self.span,
                            format!("{}: row of {name} has the wrong arity", self.decl),
                        ));
                    }
                    if p.render() == "0" {
                        return Err(diagnostic(
                            PROV_DIAG,
                            self.span,
                            format!("{}: row of {name} has zero provenance", self.decl),
                        ));
                    }
                    for x in p.vars() {
                        if !self.tokens.contains(&x) {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!("{}: unknown token {x}", self.decl),
                            ));
                        }
                    }
                }
                out.insert(name.clone(), r.arity as u64);
            }
            Ok(out)
        }

        fn check_laws(&self) -> Result<usize, CoreDiagnostic> {
            let rels = self.run()?;
            let mut samples = vec![Poly::default(), Poly::one()];
            let mut seen = det_set();
            seen.insert("0".to_string());
            seen.insert("1".to_string());
            for r in rels.values() {
                for p in r.rows.values() {
                    let s = p.render();
                    if samples.len() < 8 && seen.insert(s) {
                        samples.push(p.clone());
                    }
                }
            }
            let zero = Poly::default();
            let one = Poly::one();
            let mut checks = 0usize;
            for a in &samples {
                if !a.add(&zero).eq_poly(a)
                    || !a.mul(&one).eq_poly(a)
                    || !a.mul(&zero).eq_poly(&zero)
                {
                    return Err(diagnostic(
                        PROV_DIAG,
                        self.span,
                        format!("prov: identity/annihilation fails on {}", a.render()),
                    ));
                }
                for b in &samples {
                    if !a.add(b).eq_poly(&b.add(a)) || !a.mul(b).eq_poly(&b.mul(a)) {
                        return Err(diagnostic(
                            PROV_DIAG,
                            self.span,
                            format!("prov: commutativity fails on {}, {}", a.render(), b.render()),
                        ));
                    }
                    for c in &samples {
                        checks += 1;
                        if !a.add(b).add(c).eq_poly(&a.add(&b.add(c)))
                            || !a.mul(b).mul(c).eq_poly(&a.mul(&b.mul(c)))
                        {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                "prov: associativity fails",
                            ));
                        }
                        if !a.mul(&b.add(c)).eq_poly(&a.mul(b).add(&a.mul(c))) {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                "prov: distributivity fails",
                            ));
                        }
                    }
                }
            }
            Ok(checks)
        }

        fn plain(&self, val: &BTreeMap<String, i64>) -> BTreeMap<String, BTreeMap<String, i64>> {
            let mut rels: BTreeMap<String, BTreeMap<String, i64>> = BTreeMap::new();
            for (k, v) in &self.base {
                let mut bag = BTreeMap::new();
                for (rk, p) in &v.rows {
                    let c = p.count(val);
                    if c != 0 {
                        bag.insert(rk.clone(), c);
                    }
                }
                rels.insert(k.clone(), bag);
            }
            for st in &self.steps {
                let a = rels[&st.args[0]].clone();
                let mut out: BTreeMap<String, i64> = BTreeMap::new();
                match st.op {
                    "join" => {
                        let b = &rels[&st.args[1]];
                        let (l, r) = (st.ints[0] as usize, st.ints[1] as usize);
                        for (ka, &ca) in &a {
                            let fa: Vec<&str> = ka.split('\t').collect();
                            for (kb, &cb) in b {
                                let fb: Vec<&str> = kb.split('\t').collect();
                                if fa[l] == fb[r] {
                                    *out.entry(format!("{ka}\t{kb}")).or_insert(0) += ca * cb;
                                }
                            }
                        }
                    }
                    "union" => {
                        for src in [&a, &rels[&st.args[1]]] {
                            for (k, &c) in src {
                                *out.entry(k.clone()).or_insert(0) += c;
                            }
                        }
                    }
                    "project" => {
                        let cols: Vec<usize> = st.args[1]
                            .split_whitespace()
                            .filter_map(|f| f.parse().ok())
                            .collect();
                        for (k, &c) in &a {
                            let fs: Vec<&str> = k.split('\t').collect();
                            let kept: Vec<&str> = cols.iter().map(|&col| fs[col]).collect();
                            *out.entry(kept.join("\t")).or_insert(0) += c;
                        }
                    }
                    "select" => {
                        let col = st.ints[0] as usize;
                        for (k, &c) in &a {
                            if k.split('\t').nth(col) == Some(st.args[1].as_str()) {
                                out.insert(k.clone(), c);
                            }
                        }
                    }
                    _ => {}
                }
                rels.insert(st.output.clone(), out);
            }
            rels
        }

        fn check_erasure(&self) -> Result<usize, CoreDiagnostic> {
            let rels = self.run()?;
            let toks: Vec<String> = self.tokens.iter().cloned().collect();
            let mut valuations = Vec::with_capacity(1 + toks.len());
            let all_ones: BTreeMap<String, i64> = toks.iter().map(|x| (x.clone(), 1)).collect();
            valuations.push(all_ones);
            for (i, x) in toks.iter().enumerate() {
                let mut v = BTreeMap::new();
                for (j, y) in toks.iter().enumerate() {
                    v.insert(y.clone(), 1 + ((i + j) % 3) as i64);
                }
                v.insert(x.clone(), 0);
                valuations.push(v);
            }
            for val in &valuations {
                let want = self.plain(val);
                for (name, r) in &rels {
                    let mut got = BTreeMap::new();
                    for (k, p) in &r.rows {
                        let c = p.count(val);
                        if c != 0 {
                            got.insert(k.clone(), c);
                        }
                    }
                    if got != want[name] {
                        return Err(diagnostic(
                            PROV_DIAG,
                            self.span,
                            format!("{}: {name} erases incorrectly", self.decl),
                        ));
                    }
                }
            }
            Ok(valuations.len())
        }

        fn lineage_index(&self) -> Result<BTreeMap<String, Vec<String>>, CoreDiagnostic> {
            let rels = self.run()?;
            let mut idx: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for st in &self.steps {
                for (k, p) in &rels[&st.output].rows {
                    let row = format!("{}({})", st.output, k.replace('\t', ","));
                    for x in p.vars() {
                        idx.entry(x).or_default().push(row.clone());
                    }
                    for x in &self.tokens {
                        let val: BTreeMap<String, bool> = self
                            .tokens
                            .iter()
                            .map(|y| (y.clone(), y != x))
                            .collect();
                        let mentions_all = p
                            .0
                            .keys()
                            .all(|m| m.split('·').any(|y| y == x));
                        if p.eval_bool(&val) == mentions_all {
                            return Err(diagnostic(
                                PROV_DIAG,
                                self.span,
                                format!(
                                    "{}: lineage of {row} disagrees with deleting {x}",
                                    self.decl
                                ),
                            ));
                        }
                    }
                }
            }
            for rows in idx.values_mut() {
                rows.sort();
            }
            Ok(idx)
        }

        fn compress(&self) -> Result<(usize, usize), CoreDiagnostic> {
            let rels = self.run()?;
            let mut table: DetHashMap<String, usize> = det_map();
            let mut polys: Vec<Poly> = Vec::new();
            let mut refs: DetHashMap<String, usize> = det_map();
            let mut rows = 0usize;
            for (name, r) in &rels {
                for (k, p) in &r.rows {
                    let s = p.render();
                    let id = if let Some(&id) = table.get(&s) {
                        id
                    } else {
                        let id = polys.len();
                        table.insert(s, id);
                        polys.push(p.clone());
                        id
                    };
                    refs.insert(format!("{name}\0{k}"), id);
                    rows += 1;
                }
            }
            for (name, r) in &rels {
                for (k, p) in &r.rows {
                    if !polys[refs[&format!("{name}\0{k}")]].eq_poly(p) {
                        return Err(diagnostic(
                            PROV_DIAG,
                            self.span,
                            format!("{}: compressed store changes {name}", self.decl),
                        ));
                    }
                }
            }
            Ok((rows, polys.len()))
        }

        fn source(&self) -> Result<(String, Vec<String>), CoreDiagnostic> {
            let rels = self.run()?;
            let params: Vec<String> = self.tokens.iter().map(|t| format!("({t} : a)")).collect();
            let mut b = format!(
                "module generated::{}_lineage where\n  @[open] import std::provenance\n  @[open] import std::list\n\n",
                self.decl
            );
            let mut names = Vec::new();
            for st in &self.steps {
                let r = &rels[&st.output];
                let keys: Vec<&String> = r.rows.keys().collect();
                let mut list = "Nil".to_string();
                for k in keys.iter().rev() {
                    list = format!("(Cons ({}) {list})", r.rows[*k].semiring_expr());
                }
                let ident: String = st
                    .output
                    .chars()
                    .map(|c| {
                        if c == '_' || c.is_ascii_alphanumeric() {
                            c
                        } else {
                            '_'
                        }
                    })
                    .collect();
                let name = format!("prov_{ident}");
                if names.contains(&name) {
                    continue;
                }
                names.push(name.clone());
                b.push_str(&format!(
                    "  /// The provenance of {}'s rows.\n  total fn {name} [s : ProvSemiring a] {} : List a = {list}\n\n",
                    st.output,
                    params.join(" ")
                ));
            }
            Ok((b, names))
        }
    }

    // --- Pass functions ---

    fn run_online(
        v: &DomainView,
        report: bool,
        f: impl Fn(&OnlineProblem) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_online(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(ps.len());
        let mut fields = BTreeMap::new();
        for p in &ps {
            p.check_lookahead()?;
            let r = f(p)?;
            rec.push(json!({ "decl": p.decl, "result": r }));
            fields.insert(p.decl.clone(), r);
        }
        if report {
            Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
        } else {
            Ok(Some(outcome_checked(JsonValue::Array(rec))))
        }
    }

    fn run_storage(
        v: &DomainView,
        f: impl Fn(&StorageProgram) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_storage(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        for g in &gs {
            let r = f(g)?;
            rec.push(json!({ "decl": g.decl, "result": r }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn run_prov(
        v: &DomainView,
        report: bool,
        f: impl Fn(&ProvProgram) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_prov(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            g.check_forgery()?;
            let r = f(g)?;
            rec.push(json!({ "decl": g.decl, "result": r }));
            fields.insert(g.decl.clone(), r);
        }
        if report {
            Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
        } else {
            Ok(Some(outcome_checked(JsonValue::Array(rec))))
        }
    }

    fn pass_competitive_type_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, false, |p| {
            let (alg, opt) = p.check_competitive()?;
            Ok(json!({ "alg_faults": alg as u64, "opt_faults": opt as u64 }))
        })
    }

    fn pass_lookahead_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, false, |p| {
            let mode = p.check_lookahead()?;
            Ok(json!({ "mode": mode }))
        })
    }

    fn pass_env_assumption_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, false, |p| {
            p.check_workload()?;
            Ok(json!({ "window": p.win as u64, "working_set": p.ws as u64 }))
        })
    }

    fn pass_potential_dual_synth(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, true, |p| {
            let ph: Vec<u64> = p.phases()?.into_iter().map(|x| x as u64).collect();
            Ok(json!({ "phase_starts": ph }))
        })
    }

    fn pass_prob_competitive_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, false, |p| {
            let (bound, opt_lb) = p.expected_marking_bound()?;
            Ok(json!({
                "expected_bound_milli": milli(bound),
                "opt_lower_milli": milli(opt_lb)
            }))
        })
    }

    fn pass_lower_bound_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_online(v, false, |p| {
            let r = p.lower_bound()?;
            Ok(json!({ "ratio_milli": milli(r) }))
        })
    }

    fn pass_code_param_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_storage(v, |g| {
            Ok(json!({
                "n": g.code.n as u64,
                "k": g.code.k as u64,
                "tolerance": g.code.tolerance() as u64
            }))
        })
    }

    fn pass_stripe_typestate_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_storage(v, |g| {
            g.check_stripes()?;
            Ok(json!({ "stripes": g.stripes.len() as u64 }))
        })
    }

    fn pass_repair_plan_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_storage(v, |g| {
            let plans = g.check_plans()?;
            let minimal = g.repair_minimal()?;
            let mut out = serde_json::Map::new();
            for (shard, n) in plans {
                out.insert(
                    shard.to_string(),
                    json!({ "helpers": n as u64, "minimal": minimal[&shard] as u64 }),
                );
            }
            Ok(JsonValue::Object(out))
        })
    }

    fn pass_durability_effect_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_storage(v, |g| {
            let n = g.check_durability()?;
            Ok(json!({ "rack_failures_checked": n as u64 }))
        })
    }

    fn pass_fault_inject_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_storage(v, |g| {
            let n = g.inject_faults()?;
            Ok(json!({ "patterns": n as u64 }))
        })
    }

    fn pass_code_select(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_storage(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut chosen: DetHashMap<Span, Code> = det_map();
        let mut record = serde_json::Map::new();
        for g in &gs {
            if !g.open {
                continue;
            }
            let (name, c, costs) = g.select_code();
            record.insert(
                g.decl.clone(),
                json!({
                    "code": name,
                    "n": c.n as u64,
                    "k": c.k as u64,
                    "cost_milli": costs
                }),
            );
            chosen.insert(g.code_span, c);
        }
        if record.is_empty() {
            return Ok(None);
        }
        let (md, _) = rewrite_module(&v.data, |t| {
            if t.kind != TermKind::Perform
                || operation_name(&t.name) != "code"
                || op_effect(&t.name) != "Storage"
                || t.args.len() != 1
            {
                return None;
            }
            let c = chosen.get(&t.span)?;
            let nat = |n: usize| Term {
                kind: TermKind::Lit,
                name: "int".to_string(),
                text: n.to_string(),
                value: n as u64,
                span: t.span,
                ty: Some(Box::new(Term {
                    kind: TermKind::Con,
                    name: "Nat".to_string(),
                    span: t.span,
                    ..Term::default()
                })),
                ..Term::default()
            };
            let mut arg = if c.kind == "lrc" {
                v.apply_term(
                    "std::storage::LocalRepair",
                    t.span,
                    vec![nat(c.k), nat(c.groups), nat(c.globals)],
                )
            } else {
                v.apply_term("std::storage::ReedSolomon", t.span, vec![nat(c.n), nat(c.k)])
            };
            arg.ty = t.args[0].ty.clone();
            let mut out = t.clone();
            out.args = vec![arg];
            Some(out)
        });
        Ok(Some(outcome_transform(JsonValue::Object(record), md)))
    }

    fn pass_provenance_type_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_prov(v, false, |g| Ok(json!(g.typecheck()?)))
    }

    fn pass_forgery_prevent(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_prov(v, false, |g| Ok(json!({ "tokens": g.tokens.len() as u64 })))
    }

    fn pass_semiring_law_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let insts = check_laws(v, "std::provenance::ProvSemiring", SEMIRING_LAWS, PROV_DIAG)?;
        let mut record = serde_json::Map::new();
        for i in insts {
            record.insert(i.decl.name.clone(), json!(i.proved));
        }
        let gs = extract_prov(v)?;
        for g in &gs {
            let n = g.check_laws()?;
            record.insert(g.decl.clone(), json!({ "triples": n as u64 }));
        }
        if record.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_checked(JsonValue::Object(record))))
    }

    fn pass_query_rewrite_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_prov(v, false, |g| {
            let n = g.check_erasure()?;
            Ok(json!({ "valuations": n as u64 }))
        })
    }

    fn pass_trace_provenance_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_prov(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut record = serde_json::Map::new();
        for g in &gs {
            g.check_forgery()?;
            let (src, names) = g.source()?;
            let gen_mod = splice::elaborate(&src)
                .map_err(|e| diagnostic(PROV_DIAG, g.span, format!("{}: {e}", g.decl)))?;
            splice::add(&mut out, gen_mod, g.span)?;
            record.insert(g.decl.clone(), json!(names));
        }
        Ok(Some(outcome_transform(JsonValue::Object(record), out)))
    }

    fn pass_lineage_query_plan(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_prov(v, true, |g| Ok(json!(g.lineage_index()?)))
    }

    fn pass_provenance_store_opt(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        run_prov(v, true, |g| {
            let (rows, polys) = g.compress()?;
            Ok(json!({ "rows": rows as u64, "distinct": polys as u64 }))
        })
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::online",
        subject: "std::online, std::storage or std::provenance operation",
        effects: None,
        passes: &[
            DomainPassSpec { name: "competitive-type-check", class: DomainClass::Check, run: pass_competitive_type_check },
            DomainPassSpec { name: "lookahead-grade", class: DomainClass::Check, run: pass_lookahead_grade },
            DomainPassSpec { name: "env-assumption-check", class: DomainClass::Check, run: pass_env_assumption_check },
            DomainPassSpec { name: "potential-dual-synth", class: DomainClass::Report, run: pass_potential_dual_synth },
            DomainPassSpec { name: "prob-competitive-check", class: DomainClass::Check, run: pass_prob_competitive_check },
            DomainPassSpec { name: "lower-bound-check", class: DomainClass::Check, run: pass_lower_bound_check },
            DomainPassSpec { name: "code-param-check", class: DomainClass::Check, run: pass_code_param_check },
            DomainPassSpec { name: "stripe-typestate-check", class: DomainClass::Check, run: pass_stripe_typestate_check },
            DomainPassSpec { name: "repair-plan-verify", class: DomainClass::Check, run: pass_repair_plan_verify },
            DomainPassSpec { name: "durability-effect-check", class: DomainClass::Check, run: pass_durability_effect_check },
            DomainPassSpec { name: "code-select", class: DomainClass::Transform, run: pass_code_select },
            DomainPassSpec { name: "fault-inject-verify", class: DomainClass::Check, run: pass_fault_inject_verify },
            DomainPassSpec { name: "provenance-type-check", class: DomainClass::Check, run: pass_provenance_type_check },
            DomainPassSpec { name: "forgery-prevent", class: DomainClass::Check, run: pass_forgery_prevent },
            DomainPassSpec { name: "semiring-law-check", class: DomainClass::Check, run: pass_semiring_law_check },
            DomainPassSpec { name: "query-rewrite-verify", class: DomainClass::Check, run: pass_query_rewrite_verify },
            DomainPassSpec { name: "trace-provenance-lower", class: DomainClass::Transform, run: pass_trace_provenance_lower },
            DomainPassSpec { name: "lineage-query-plan", class: DomainClass::Report, run: pass_lineage_query_plan },
            DomainPassSpec { name: "provenance-store-opt", class: DomainClass::Report, run: pass_provenance_store_opt },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 6. PIM, TIMELY DATAFLOW & SPARSE TENSORS (`pim`)
// ===========================================================================

mod pim_mod {
    use super::*;

    const PIM_DIAG: &str = "domain-pim";
    const FLOW_DIAG: &str = "domain-dataflow";
    const SPARSE_DIAG: &str = "domain-sparse";

    // --- Processing-In-Memory ---

    struct PimKernel {
        name: String,
        reads: Vec<String>,
        writes: Vec<String>,
        ops: i64,
        span: Span,
    }

    struct PimProgram {
        decl: String,
        sizes: BTreeMap<String, i64>,
        home: BTreeMap<String, &'static str>,
        arrays: Vec<String>,
        kernels: Vec<PimKernel>,
        host_speed: i64,
        pim_speed: i64,
        link: i64,
        budget: i64,
        span: Span,
    }

    type PimPlacement = (Vec<&'static str>, Vec<PimStmt>, i64, i64);

    struct PimStmt {
        side: &'static str,
        kind: &'static str,
        name: String,
        bytes: i64,
    }

    fn extract_pim(v: &DomainView) -> Result<Vec<PimProgram>, CoreDiagnostic> {
        let r = ValueReader::new(v, PIM_DIAG);
        let mut out = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "PIM" || ev.op != "offload" || ev.values.len() != 1 {
                    continue;
                }
                let p = &ev.values[0];
                let m = r.field(p, "machine", ev.span)?;
                let host_speed = r.int_field(&m, "hostOps", ev.span)?;
                let pim_speed = r.int_field(&m, "pimOps", ev.span)?;
                let link = r.int_field(&m, "link", ev.span)?;
                let budget = r.int_field(&m, "movement", ev.span)?;
                if host_speed <= 0 || pim_speed <= 0 || link <= 0 {
                    return Err(diagnostic(
                        PIM_DIAG,
                        m.span_or(ev.span),
                        format!("{}: speeds must be positive", t.decl),
                    ));
                }
                let mut g = PimProgram {
                    decl: t.decl.clone(),
                    sizes: BTreeMap::new(),
                    home: BTreeMap::new(),
                    arrays: Vec::new(),
                    kernels: Vec::new(),
                    host_speed,
                    pim_speed,
                    link,
                    budget,
                    span: ev.span,
                };
                let arrs_v = r.field(p, "arrays", ev.span)?;
                for a in r.list(&arrs_v, ev.span, "arrays")? {
                    let name = r.str_field(a, "name", ev.span)?;
                    let bytes = r.int_field(a, "bytes", ev.span)?;
                    let home_v = r.field(a, "home", ev.span)?;
                    let home = match home_v.ctor_base() {
                        "Host" => "host",
                        "InMemory" => "pim",
                        _ => "",
                    };
                    g.sizes.insert(name.clone(), bytes);
                    g.home.insert(name.clone(), home);
                    g.arrays.push(name);
                }
                let ks_v = r.field(p, "kernels", ev.span)?;
                for k in r.list(&ks_v, ev.span, "kernels")? {
                    let span = k.span_or(ev.span);
                    g.kernels.push(PimKernel {
                        name: r.str_field(k, "name", span)?,
                        reads: r.strs_field(k, "reads", span)?,
                        writes: r.strs_field(k, "writes", span)?,
                        ops: r.int_field(k, "ops", span)?,
                        span,
                    });
                }
                out.push(g);
            }
        }
        Ok(out)
    }

    impl PimProgram {
        fn check(&self) -> Result<(), CoreDiagnostic> {
            for k in &self.kernels {
                for a in k.reads.iter().chain(k.writes.iter()) {
                    if !self.sizes.contains_key(a) {
                        return Err(diagnostic(
                            PIM_DIAG,
                            k.span,
                            format!("{}: kernel {} touches undeclared {a}", self.decl, k.name),
                        ));
                    }
                }
            }
            if self.kernels.len() > 20 {
                return Err(diagnostic(
                    PIM_DIAG,
                    self.span,
                    format!("{}: exact partitioning limited to 20 kernels", self.decl),
                ));
            }
            Ok(())
        }

        fn simulate(&self, sides: &[&'static str]) -> (Vec<PimStmt>, i64, i64) {
            let mut fresh: DetHashMap<&str, DetHashSet<&'static str>> = det_map();
            for a in &self.arrays {
                let mut s = det_set();
                s.insert(self.home[a]);
                fresh.insert(a.as_str(), s);
            }
            let mut stmts = Vec::new();
            let mut moved = 0i64;
            let mut cost = 0i64;
            for (i, k) in self.kernels.iter().enumerate() {
                let sd = sides[i];
                let mut seen = det_set();
                for a in k.reads.iter().chain(k.writes.iter()) {
                    if !seen.insert(a.as_str()) {
                        continue;
                    }
                    if !fresh[a.as_str()].contains(sd) {
                        let bytes = self.sizes[a];
                        stmts.push(PimStmt {
                            side: sd,
                            kind: "transfer",
                            name: a.clone(),
                            bytes,
                        });
                        moved += bytes;
                        cost += (bytes + self.link - 1) / self.link;
                        fresh.get_mut(a.as_str()).unwrap().insert(sd);
                    }
                }
                stmts.push(PimStmt {
                    side: sd,
                    kind: "run",
                    name: k.name.clone(),
                    bytes: 0,
                });
                let speed = if sd == "pim" {
                    self.pim_speed
                } else {
                    self.host_speed
                };
                cost += (k.ops + speed - 1) / speed;
                for a in &k.writes {
                    let mut s = det_set();
                    s.insert(sd);
                    fresh.insert(a.as_str(), s);
                }
            }
            (stmts, moved, cost)
        }

        fn place(&self) -> Result<PimPlacement, CoreDiagnostic> {
            let k = self.kernels.len();
            let mut best: Option<PimPlacement> = None;
            let mut side = vec!["host"; k];
            for mask in 0..(1usize << k) {
                for (i, slot) in side.iter_mut().enumerate() {
                    *slot = if (mask >> i) & 1 == 1 { "pim" } else { "host" };
                }
                let (stmts, moved, cost) = self.simulate(&side);
                if self.budget > 0 && moved > self.budget {
                    continue;
                }
                let better = match &best {
                    None => true,
                    Some((_, _, bm, bc)) => cost < *bc || (cost == *bc && moved < *bm),
                };
                if better {
                    best = Some((side.clone(), stmts, moved, cost));
                }
            }
            best.ok_or_else(|| {
                diagnostic(
                    PIM_DIAG,
                    self.span,
                    format!(
                        "{}: every partition moves more than {} bytes",
                        self.decl, self.budget
                    ),
                )
            })
        }

        fn verify(&self, stmts: &[PimStmt], moved: i64) -> Result<(), CoreDiagnostic> {
            let mut version: DetHashMap<&str, usize> = det_map();
            let mut have: DetHashMap<&str, DetHashMap<&'static str, usize>> = det_map();
            for a in &self.arrays {
                let mut m = det_map();
                m.insert(self.home[a], 0);
                have.insert(a.as_str(), m);
                version.insert(a.as_str(), 0);
            }
            let mut next = 0usize;
            let mut bytes = 0i64;
            for s in stmts {
                match s.kind {
                    "transfer" => {
                        let other = if s.side == "host" { "pim" } else { "host" };
                        let cur_v = version[s.name.as_str()];
                        if have[s.name.as_str()].get(other).copied() != Some(cur_v) {
                            return Err(diagnostic(
                                PIM_DIAG,
                                self.span,
                                format!(
                                    "{}: transfer of {} to {} sends a stale copy",
                                    self.decl, s.name, s.side
                                ),
                            ));
                        }
                        have.get_mut(s.name.as_str()).unwrap().insert(s.side, cur_v);
                        bytes += s.bytes;
                    }
                    "run" => {
                        if next >= self.kernels.len() || self.kernels[next].name != s.name {
                            return Err(diagnostic(
                                PIM_DIAG,
                                self.span,
                                format!("{}: kernel {} out of program order", self.decl, s.name),
                            ));
                        }
                        let k = &self.kernels[next];
                        next += 1;
                        for a in k.reads.iter().chain(k.writes.iter()) {
                            if have[a.as_str()].get(s.side).copied() != Some(version[a.as_str()]) {
                                return Err(diagnostic(
                                    PIM_DIAG,
                                    self.span,
                                    format!(
                                        "{}: {} on {} sees a stale {a}",
                                        self.decl, k.name, s.side
                                    ),
                                ));
                            }
                        }
                        for a in &k.writes {
                            let nv = version[a.as_str()] + 1;
                            version.insert(a.as_str(), nv);
                            let mut m = det_map();
                            m.insert(s.side, nv);
                            have.insert(a.as_str(), m);
                        }
                    }
                    _ => {}
                }
            }
            if next != self.kernels.len() {
                return Err(diagnostic(
                    PIM_DIAG,
                    self.span,
                    format!("{}: split program drops kernels", self.decl),
                ));
            }
            if bytes != moved {
                return Err(diagnostic(
                    PIM_DIAG,
                    self.span,
                    format!(
                        "{}: transfers move {bytes} bytes, grade says {moved}",
                        self.decl
                    ),
                ));
            }
            Ok(())
        }
    }

    fn pim_codegen(stmts: &[PimStmt]) -> (String, String) {
        let mut host = String::new();
        let mut dev = String::new();
        for s in stmts {
            if s.kind == "transfer" {
                let recv = format!("recv({}, {} bytes)\n", s.name, s.bytes);
                let send = format!("send({}, {} bytes)\n", s.name, s.bytes);
                if s.side == "pim" {
                    dev.push_str(&recv);
                    host.push_str(&send);
                } else {
                    host.push_str(&recv);
                    dev.push_str(&send);
                }
            } else {
                let call = format!("call {}()\n", s.name);
                if s.side == "pim" {
                    dev.push_str(&call);
                } else {
                    host.push_str(&call);
                }
            }
        }
        (host, dev)
    }

    // --- Timely / Differential Dataflow ---

    struct FlowEvent {
        kind: &'static str,
        s: Vec<String>,
        n: Vec<i64>,
        keys: Vec<String>,
        span: Span,
    }

    struct FlowGraph {
        decl: String,
        inputs: BTreeMap<String, Vec<String>>,
        feedback: DetHashSet<String>,
        events: Vec<FlowEvent>,
        span: Span,
    }

    fn extract_flow(v: &DomainView) -> Result<Vec<FlowGraph>, CoreDiagnostic> {
        let r = ValueReader::new(v, FLOW_DIAG);
        let mut out = Vec::new();
        for t in &v.traces {
            for ev in &t.events {
                if ev.effect != "Flow" || ev.op != "run" || ev.values.len() != 1 {
                    continue;
                }
                let d = &ev.values[0];
                let mut g = FlowGraph {
                    decl: t.decl.clone(),
                    inputs: BTreeMap::new(),
                    feedback: det_set(),
                    events: Vec::new(),
                    span: ev.span,
                };
                let ops_v = r.field(d, "operators", ev.span)?;
                for op in r.list(&ops_v, ev.span, "operators")? {
                    let name = r.str_field(op, "name", ev.span)?;
                    let ins = r.strs_field(op, "inputs", ev.span)?;
                    let fb = r.bool_field(op, "feedback", ev.span)?;
                    g.inputs.insert(name.clone(), ins);
                    if fb {
                        g.feedback.insert(name);
                    }
                }
                let steps_v = r.field(d, "steps", ev.span)?;
                for st in r.list(&steps_v, ev.span, "steps")? {
                    let kind = match st.ctor_base() {
                        "Message" => "message",
                        "Deliver" => "deliver",
                        "Notify" => "notify",
                        "Update" => "update",
                        "Take" => "take",
                        "Iteration" => "iteration",
                        _ => {
                            return Err(diagnostic(
                                FLOW_DIAG,
                                st.span_or(ev.span),
                                format!("{}: unknown step {st}", t.decl),
                            ));
                        }
                    };
                    let span = st.span_or(ev.span);
                    let mut e = FlowEvent {
                        kind,
                        s: Vec::new(),
                        n: Vec::new(),
                        keys: Vec::new(),
                        span,
                    };
                    for (i, f) in st.fields.iter().enumerate() {
                        if kind == "iteration" && i == 1 {
                            e.keys = r.strs(f, span, "iteration keys")?;
                        } else if f.kind == ValueKind::Str {
                            e.s.push(f.str_val.clone());
                        } else {
                            e.n.push(r.int(f, span, "step argument")?);
                        }
                    }
                    g.events.push(e);
                }
                out.push(g);
            }
        }
        Ok(out)
    }

    impl FlowGraph {
        fn fail(&self, span: Span, msg: String) -> CoreDiagnostic {
            let s = if span == Span::ZERO { self.span } else { span };
            diagnostic(FLOW_DIAG, s, format!("{}: {msg}", self.decl))
        }

        fn summaries(&self) -> BTreeMap<(String, String), i64> {
            let mut out_edges: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for (op, ins) in &self.inputs {
                for i in ins {
                    out_edges.entry(i.as_str()).or_default().push(op.as_str());
                }
            }
            let mut sum = BTreeMap::new();
            for src in self.inputs.keys() {
                let mut dist: BTreeMap<&str, i64> = BTreeMap::new();
                dist.insert(src.as_str(), 0);
                let mut self_dist: Option<i64> = None;
                let mut deque = VecDeque::new();
                deque.push_back(src.as_str());
                while let Some(x) = deque.pop_front() {
                    let dx = dist[x];
                    if let Some(ys) = out_edges.get(x) {
                        for &y in ys {
                            let w = i64::from(self.feedback.contains(y));
                            let nd = dx + w;
                            if y == src.as_str() {
                                if self_dist.is_none_or(|cur| nd < cur) {
                                    self_dist = Some(nd);
                                }
                                continue;
                            }
                            if dist.get(y).is_none_or(|&d| nd < d) {
                                dist.insert(y, nd);
                                if w == 0 {
                                    deque.push_front(y);
                                } else {
                                    deque.push_back(y);
                                }
                            }
                        }
                    }
                }
                for (dst, d) in dist {
                    if dst != src.as_str() {
                        sum.insert((src.clone(), dst.to_string()), d);
                    }
                }
                if let Some(sd) = self_dist {
                    sum.insert((src.clone(), src.clone()), sd);
                }
            }
            sum
        }

        fn check_progress(&self) -> Result<usize, CoreDiagnostic> {
            let sum = self.summaries();
            for (op, ins) in &self.inputs {
                for i in ins {
                    if let Some(&d) = sum.get(&(op.clone(), i.clone())) {
                        let w = d + i64::from(self.feedback.contains(op));
                        if w == 0 {
                            return Err(self.fail(
                                self.span,
                                format!("cycle through {op} has no feedback operator"),
                            ));
                        }
                    }
                }
            }
            let mut pending: BTreeMap<(String, i64), usize> = BTreeMap::new();
            let mut notified = 0usize;
            for e in &self.events {
                match e.kind {
                    "message" => {
                        if e.s.len() < 2 || e.n.is_empty() {
                            return Err(self.fail(e.span, "malformed message event".to_string()));
                        }
                        if !self.inputs.contains_key(&e.s[1]) {
                            return Err(
                                self.fail(e.span, format!("message to unknown {}", e.s[1]))
                            );
                        }
                        *pending.entry((e.s[1].clone(), e.n[0])).or_insert(0) += 1;
                    }
                    "deliver" => {
                        if e.s.is_empty() || e.n.is_empty() {
                            return Err(self.fail(e.span, "malformed deliver event".to_string()));
                        }
                        let k = (e.s[0].clone(), e.n[0]);
                        let entry = pending.entry(k).or_insert(0);
                        if *entry == 0 {
                            return Err(self.fail(
                                e.span,
                                format!("delivery at {}/{} without a message", e.s[0], e.n[0]),
                            ));
                        }
                        *entry -= 1;
                    }
                    "notify" => {
                        if e.s.is_empty() || e.n.is_empty() {
                            return Err(self.fail(e.span, "malformed notify event".to_string()));
                        }
                        for ((at, epoch), &c) in &pending {
                            if c == 0 {
                                continue;
                            }
                            if at == &e.s[0] && *epoch <= e.n[0] {
                                return Err(self.fail(
                                    e.span,
                                    format!(
                                        "{} notified of epoch {} while a message at {at}/{epoch} is still pending",
                                        e.s[0], e.n[0]
                                    ),
                                ));
                            }
                            if let Some(&d) = sum.get(&(at.clone(), e.s[0].clone()))
                                && *epoch + d <= e.n[0]
                            {
                                return Err(self.fail(
                                    e.span,
                                    format!(
                                        "{} notified of epoch {} while a message at {at}/{epoch} can still reach it",
                                        e.s[0], e.n[0]
                                    ),
                                ));
                            }
                        }
                        notified += 1;
                    }
                    _ => {}
                }
            }
            Ok(notified)
        }

        fn check_linear(&self) -> Result<usize, CoreDiagnostic> {
            let mut live: BTreeMap<(String, String, i64), usize> = BTreeMap::new();
            let mut at: BTreeMap<(String, String, i64), Span> = BTreeMap::new();
            let mut n = 0usize;
            for e in &self.events {
                match e.kind {
                    "update" => {
                        if e.s.len() < 2 || e.n.len() < 2 {
                            return Err(self.fail(e.span, "malformed update event".to_string()));
                        }
                        let k = (e.s[0].clone(), e.s[1].clone(), e.n[1]);
                        *live.entry(k.clone()).or_insert(0) += 1;
                        at.insert(k, e.span);
                        n += 1;
                    }
                    "take" => {
                        if e.s.len() < 2 || e.n.is_empty() {
                            return Err(self.fail(e.span, "malformed take event".to_string()));
                        }
                        let k = (e.s[0].clone(), e.s[1].clone(), e.n[0]);
                        let entry = live.entry(k.clone()).or_insert(0);
                        if *entry == 0 {
                            return Err(self.fail(
                                e.span,
                                format!("{}/{}@{} consumed without a pending update", k.0, k.1, k.2),
                            ));
                        }
                        *entry -= 1;
                    }
                    _ => {}
                }
            }
            for (k, c) in live {
                if c > 0 {
                    return Err(self.fail(
                        at[&k],
                        format!("update {}/{}@{} never consumed", k.0, k.1, k.2),
                    ));
                }
            }
            Ok(n)
        }

        fn grade(&self) -> Result<JsonValue, CoreDiagnostic> {
            let mut total = 0i64;
            let mut touched = 0i64;
            for e in &self.events {
                if e.kind != "iteration" {
                    continue;
                }
                if e.n.len() < 2 {
                    return Err(self.fail(e.span, "malformed iteration event".to_string()));
                }
                let changed = e.keys.len() as i64;
                if changed > e.n[1] {
                    return Err(self.fail(
                        e.span,
                        format!("iteration {} changes more keys than exist", e.n[0]),
                    ));
                }
                total += e.n[1];
                touched += changed;
            }
            let saved = if total > 0 {
                (total - touched) * 1000 / total
            } else {
                0
            };
            Ok(json!({
                "scratch": total,
                "incremental": touched,
                "saved_permille": saved
            }))
        }
    }

    // --- Sparse Tensors & Metamorphic Testing ---

    #[derive(Clone)]
    struct SparseEntry {
        r: i64,
        c: i64,
        v: i64,
        span: Span,
    }

    struct SparseTensor {
        name: String,
        rows: usize,
        cols: usize,
        format: String,
        entries: Vec<SparseEntry>,
        span: Span,
    }

    #[derive(PartialEq, Eq)]
    struct Csr {
        ptr: Vec<usize>,
        idx: Vec<usize>,
        val: Vec<i64>,
    }

    fn matrix_type(t: Option<&Term>) -> Option<String> {
        let t = t?;
        if t.kind != TermKind::Con || !t.name.ends_with("SparseTensor") || t.args.len() != 3 {
            return None;
        }
        let (idx, f, el) = (&t.args[0], &t.args[1], &t.args[2]);
        if idx.kind != TermKind::Con
            || !idx.name.ends_with("Coord")
            || el.kind != TermKind::Con
            || el.name != "Int"
        {
            return None;
        }
        if f.kind != TermKind::Con {
            return Some(String::new());
        }
        Some(base_name(&f.name).to_lowercase())
    }

    fn extract_tensors(v: &DomainView) -> Result<Vec<SparseTensor>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in &v.data.decls {
            if d.kind != "fn" || !d.params.is_empty() || d.body.is_none() || is_std(&d.name) {
                continue;
            }
            let Some(format) = matrix_type(d.result.as_deref()) else {
                continue;
            };
            let var = Term {
                kind: TermKind::Var,
                name: d.name.clone(),
                ty: d.result.clone(),
                span: d.span,
                ..Term::default()
            };
            let Some(val) = v.eval(&var) else {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: the matrix is not a constant the compiler can evaluate", d.name),
                ));
            };
            if val.kind != ValueKind::Ctor
                || !val.name.ends_with("Sparse")
                || val.fields.len() != 2
            {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: the matrix is not a constant the compiler can evaluate", d.name),
                ));
            }
            if !matches!(val.fields[0].kind, ValueKind::Int | ValueKind::Nat) {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: the fill value is not an integer constant", d.name),
                ));
            }
            let Ok(es) = crate::view::decode_list(&val.fields[1], SPARSE_DIAG, d.span, "entries")
            else {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: the entries are not a constant list", d.name),
                ));
            };
            let mut t = SparseTensor {
                name: d.name.clone(),
                rows: 0,
                cols: 0,
                format,
                entries: Vec::with_capacity(es.len()),
                span: d.span,
            };
            for e in es {
                if e.fields.len() != 2 || e.fields[0].fields.len() != 2 {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        d.span,
                        format!(
                            "{}: an entry is not a constant MkEntry (Coord.mk r c) v",
                            d.name
                        ),
                    ));
                }
                let rf = &e.fields[0].fields[0];
                let cf = &e.fields[0].fields[1];
                let xf = &e.fields[1];
                if !matches!(rf.kind, ValueKind::Int | ValueKind::Nat)
                    || !matches!(cf.kind, ValueKind::Int | ValueKind::Nat)
                    || !matches!(xf.kind, ValueKind::Int | ValueKind::Nat)
                {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        d.span,
                        format!(
                            "{}: an entry is not a constant MkEntry (Coord.mk r c) v",
                            d.name
                        ),
                    ));
                }
                let (r, c, x) = (rf.int, cf.int, xf.int);
                t.entries.push(SparseEntry {
                    r,
                    c,
                    v: x,
                    span: e.span_or(d.span),
                });
                if r >= 0 {
                    t.rows = t.rows.max(r as usize + 1);
                }
                if c >= 0 {
                    t.cols = t.cols.max(c as usize + 1);
                }
            }
            out.push(t);
        }
        Ok(out)
    }

    impl SparseTensor {
        fn compress(&self, by_row: bool) -> Csr {
            let dim = if by_row { self.rows } else { self.cols };
            let major = |e: &SparseEntry| -> (usize, usize) {
                if by_row {
                    (e.r as usize, e.c as usize)
                } else {
                    (e.c as usize, e.r as usize)
                }
            };
            let mut es = self.entries.clone();
            es.sort_by_key(major);
            let mut ptr = vec![0usize; dim + 1];
            for e in &es {
                let (a, _) = major(e);
                ptr[a + 1] += 1;
            }
            for i in 1..=dim {
                ptr[i] += ptr[i - 1];
            }
            let idx = es.iter().map(|e| major(e).1).collect();
            let val = es.iter().map(|e| e.v).collect();
            Csr { ptr, idx, val }
        }

        fn check_format(&self) -> Result<(), CoreDiagnostic> {
            let mut seen = det_set();
            for e in &self.entries {
                if e.r < 0 || e.c < 0 {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        e.span,
                        format!(
                            "{}: entry ({}, {}) has a negative coordinate",
                            self.name, e.r, e.c
                        ),
                    ));
                }
                if !seen.insert((e.r, e.c)) {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        e.span,
                        format!(
                            "{}: entry ({}, {}) is stored twice; the second is never read",
                            self.name, e.r, e.c
                        ),
                    ));
                }
            }
            match self.format.as_str() {
                "coo" | "" => Ok(()),
                "csr" | "csc" => {
                    let by_row = self.format == "csr";
                    let m = self.compress(by_row);
                    let (dim, minor) = if by_row {
                        (self.rows, self.cols)
                    } else {
                        (self.cols, self.rows)
                    };
                    if m.ptr[0] != 0 || m.ptr[dim] != self.entries.len() {
                        return Err(diagnostic(
                            SPARSE_DIAG,
                            self.span,
                            format!("{}: pointer array does not span the entries", self.name),
                        ));
                    }
                    for i in 0..dim {
                        if m.ptr[i] > m.ptr[i + 1] {
                            return Err(diagnostic(
                                SPARSE_DIAG,
                                self.span,
                                format!("{}: pointer array decreases at {i}", self.name),
                            ));
                        }
                        for j in m.ptr[i]..m.ptr[i + 1] {
                            if m.idx[j] >= minor || (j > m.ptr[i] && m.idx[j] <= m.idx[j - 1]) {
                                return Err(diagnostic(
                                    SPARSE_DIAG,
                                    self.span,
                                    format!(
                                        "{}: minor indices of slice {i} are not strictly increasing",
                                        self.name
                                    ),
                                ));
                            }
                        }
                    }
                    Ok(())
                }
                _ => Err(diagnostic(
                    SPARSE_DIAG,
                    self.span,
                    format!("{}: unknown format {:?}", self.name, self.format),
                )),
            }
        }

        fn check_composition(&self) -> Result<(), CoreDiagnostic> {
            let canon = |es: &[SparseEntry]| -> Vec<(i64, i64, i64)> {
                let mut c: Vec<(i64, i64, i64)> = es.iter().map(|e| (e.r, e.c, e.v)).collect();
                c.sort_by_key(|&(r, col, _)| (r, col));
                c
            };
            let decompress = |m: &Csr, by_row: bool| -> Vec<SparseEntry> {
                let mut out = Vec::new();
                for i in 0..m.ptr.len().saturating_sub(1) {
                    for p in m.ptr[i]..m.ptr[i + 1] {
                        let (r, c) = if by_row {
                            (i as i64, m.idx[p] as i64)
                        } else {
                            (m.idx[p] as i64, i as i64)
                        };
                        out.push(SparseEntry {
                            r,
                            c,
                            v: m.val[p],
                            span: Span::ZERO,
                        });
                    }
                }
                out
            };
            let want = canon(&self.entries);
            let via_csr = decompress(&self.compress(true), true);
            let t_mid = SparseTensor {
                name: String::new(),
                rows: self.rows,
                cols: self.cols,
                format: String::new(),
                entries: via_csr.clone(),
                span: Span::ZERO,
            };
            let via_csc = decompress(&t_mid.compress(false), false);
            if canon(&via_csr) != want || canon(&via_csc) != want {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    self.span,
                    format!("{}: format conversions change the coordinates", self.name),
                ));
            }
            let tr = SparseTensor {
                name: String::new(),
                rows: self.cols,
                cols: self.rows,
                format: String::new(),
                entries: self
                    .entries
                    .iter()
                    .map(|e| SparseEntry {
                        r: e.c,
                        c: e.r,
                        v: e.v,
                        span: Span::ZERO,
                    })
                    .collect(),
                span: Span::ZERO,
            };
            if self.compress(false) != tr.compress(true) {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    self.span,
                    format!("{}: CSC(A) differs from CSR(Aᵀ)", self.name),
                ));
            }
            Ok(())
        }

        fn density(&self) -> JsonValue {
            let cells = (self.rows * self.cols) as i64;
            let nnz = self.entries.len() as i64;
            let dense = 8 * cells;
            let csr = 4 * (self.rows as i64 + 1) + 12 * nnz;
            json!({
                "nnz": nnz,
                "density_permille": nnz * 1000 / cells.max(1),
                "csr_over_dense_permille": csr * 1000 / dense.max(1)
            })
        }
    }

    // --- Sparse Lowering (`sparse-lower`) ---

    const SPMV_NAME: &str = "std::sparse::spmv";
    const SGET_NAME: &str = "std::sparse::sget";
    const TO_CSR_NAME: &str = "std::sparse::toCsr";
    const CSR_SPMV: &str = "std::sparse::csrSpmv";
    const CSR_GET_NAME: &str = "std::sparse::csrGet";
    const CSR_TYPE: &str = "std::sparse::CsrMatrix";

    const SPARSE_LINKING: &str = "module std::sparse::lowering where\n  @[open] import std::sparse\n  total fn link (t : SparseTensor Coord Csr Int) (x : Array Int) (c : Coord) : Int\n    = csrGet (toCsr t) t c + array_len (csrSpmv 1 (toCsr t) x)\n";

    fn linked_sparse() -> Result<&'static ModuleData, String> {
        static LINKED: OnceLock<Result<ModuleData, String>> = OnceLock::new();
        LINKED
            .get_or_init(|| {
                let bytes = SPARSE_LINKING.as_bytes();
                let m = hi_core::elaborate(bytes, Hash::bytes(bytes))
                    .map_err(|e| e.to_string())?;
                hi_kernel::decode_module_data(&m.data).map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    fn is_csr_tensor(t: Option<&Term>) -> bool {
        matrix_type(t).is_some_and(|f| f == "csr")
    }

    fn csr_ty() -> Term {
        Term {
            kind: TermKind::Con,
            name: CSR_TYPE.to_string(),
            ..Term::default()
        }
    }

    fn mk_var(name: &str, ty: Option<Box<Term>>, span: Span) -> Term {
        Term {
            kind: TermKind::Var,
            name: name.to_string(),
            ty,
            span,
            ..Term::default()
        }
    }

    fn mk_let(name: &str, val: Term, body: Term) -> Term {
        let span = val.span;
        let ty = body.ty.clone();
        Term {
            kind: TermKind::Let,
            binds: vec![Binding {
                name: name.to_string(),
                mult: Mult::Unrestricted,
                ty: val.ty.clone(),
                span,
                ..Binding::default()
            }],
            args: vec![val, body],
            ty,
            span,
            ..Term::default()
        }
    }

    fn sparse_call<'a>(v: &'a DomainView, t: &'a Term) -> Option<(&'a str, DetHashMap<&'a str, Term>)> {
        if t.kind != TermKind::App || t.args.is_empty() || t.args[0].kind != TermKind::Var {
            return None;
        }
        let head = t.args[0].name.as_str();
        if head != SPMV_NAME && head != SGET_NAME {
            return None;
        }
        let d = v.decl(head)?;
        let as_slice = &t.args[1..];
        if as_slice.len() != d.params.len() {
            return None;
        }
        let mut args = det_map();
        for (p, a) in d.params.iter().zip(as_slice.iter()) {
            args.insert(p.name.as_str(), a.clone());
        }
        let tensor = args.get("t")?;
        if tensor.kind != TermKind::Var || !is_csr_tensor(tensor.ty.as_deref()) {
            return None;
        }
        Some((head, args))
    }

    fn sparse_lib_call(
        lib_map: &DetHashMap<&str, &Decl>,
        fn_name: &str,
        ty: Option<Box<Term>>,
        span: Span,
        named: &DetHashMap<&str, Term>,
        format: &Term,
    ) -> Term {
        let d = lib_map[fn_name];
        let mut args = vec![mk_var(fn_name, None, span)];
        for p in &d.params {
            if let Some(a) = named.get(p.name.as_str()) {
                args.push(a.clone());
            } else {
                args.push(format.clone());
            }
        }
        Term {
            kind: TermKind::App,
            args,
            ty,
            span,
            ..Term::default()
        }
    }

    fn sparse_to_csr(lib_map: &DetHashMap<&str, &Decl>, t: &Term) -> Term {
        let fmt = t.ty.as_deref().unwrap().args[1].clone();
        let mut m = det_map();
        m.insert("t", t.clone());
        sparse_lib_call(lib_map, TO_CSR_NAME, Some(Box::new(csr_ty())), t.span, &m, &fmt)
    }

    fn pass_sparse_lower(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        if v.decl(SPMV_NAME).is_none() && v.decl(SGET_NAME).is_none() {
            return Ok(None);
        }
        let mut has_use = false;
        for d in &v.data.decls {
            if d.kind != "fn" || is_std(&d.name) {
                continue;
            }
            if let Some(body) = d.body.as_deref() {
                walk_term(body, &mut |t| {
                    if !has_use && sparse_call(v, t).is_some() {
                        has_use = true;
                    }
                });
            }
        }
        if !has_use {
            return Ok(None);
        }
        let lib = linked_sparse().map_err(|e| {
            diagnostic(
                SPARSE_DIAG,
                Span::ZERO,
                format!("sparse-lower: the compressed-row library does not elaborate: {e}"),
            )
        })?;
        let lib_map: DetHashMap<&str, &Decl> =
            lib.decls.iter().map(|d| (d.name.as_str(), d)).collect();

        let mut out = (*v.data).clone();
        // Identify hoistable Csr parameters
        let mut hoist: DetHashMap<String, Vec<usize>> = det_map();
        for d in &out.decls {
            if d.kind != "fn" || d.body.is_none() || is_std(&d.name) {
                continue;
            }
            let mut ps = Vec::new();
            for (j, p) in d.params.iter().enumerate() {
                if p.mult != Mult::Erased && is_csr_tensor(p.ty.as_deref()) {
                    let mut reads = false;
                    if let Some(body) = d.body.as_deref() {
                        walk_term(body, &mut |t| {
                            if let Some((_, args)) = sparse_call(v, t)
                                && args["t"].name == p.name
                            {
                                reads = true;
                            }
                        });
                    }
                    if reads {
                        ps.push(j);
                    }
                }
            }
            if ps.is_empty() {
                continue;
            }
            let mut self_rec = false;
            let mut ok = true;
            for c in &out.decls {
                for root in [c.body.as_deref(), c.metric.as_deref()].into_iter().flatten() {
                    fn check_walk(
                        t: &Term,
                        head: bool,
                        d: &Decl,
                        c: &Decl,
                        ps: &[usize],
                        self_rec: &mut bool,
                        ok: &mut bool,
                    ) {
                        if !*ok {
                            return;
                        }
                        if t.kind == TermKind::Var && t.name == d.name && !head {
                            *ok = false;
                            return;
                        }
                        let is_call = t.kind == TermKind::App
                            && t.args.len() == d.params.len() + 1
                            && t.args[0].kind == TermKind::Var
                            && t.args[0].name == d.name;
                        if is_call {
                            for &j in ps {
                                let a = &t.args[j + 1];
                                if c.name == d.name {
                                    *self_rec = true;
                                    if a.kind != TermKind::Var || a.name != d.params[j].name {
                                        *ok = false;
                                    }
                                } else if a.kind != TermKind::Var {
                                    *ok = false;
                                }
                            }
                        }
                        for (i, a) in t.args.iter().enumerate() {
                            check_walk(a, is_call && i == 0, d, c, ps, self_rec, ok);
                        }
                        for cs in &t.cases {
                            if let Some(body) = cs.body.as_deref() {
                                check_walk(body, false, d, c, ps, self_rec, ok);
                            }
                        }
                    }
                    check_walk(root, false, d, c, &ps, &mut self_rec, &mut ok);
                }
                if c.kind != "fn"
                    && let Some(body) = c.body.as_deref()
                {
                    walk_term(body, &mut |x| {
                        if x.kind == TermKind::Var && x.name == d.name {
                            ok = false;
                        }
                    });
                }
            }
            if ok && self_rec {
                hoist.insert(d.name.clone(), ps);
            }
        }

        let mut fresh = 0usize;
        let mut report = Vec::new();
        for d in &mut out.decls {
            if d.kind != "fn" || d.body.is_none() || is_std(&d.name) {
                continue;
            }
            let mut scope: DetHashMap<String, String> = det_map();
            let mut entry: Vec<(String, Term)> = Vec::new();
            let hoisted = hoist.get(&d.name).cloned().unwrap_or_default();
            let mut params = d.params.clone();
            for &j in hoisted.iter().rev() {
                let p = &d.params[j];
                let m = format!("{}$csr", p.name);
                scope.insert(p.name.clone(), m.clone());
                params.insert(
                    j + 1,
                    Binding {
                        name: m,
                        mult: Mult::Unrestricted,
                        ty: Some(Box::new(csr_ty())),
                        span: p.span,
                        ..Binding::default()
                    },
                );
            }
            for p in &d.params {
                if p.mult == Mult::Erased
                    || !is_csr_tensor(p.ty.as_deref())
                    || scope.contains_key(&p.name)
                {
                    continue;
                }
                fresh += 1;
                let m = format!("{}$csr{fresh}", p.name);
                scope.insert(p.name.clone(), m.clone());
                let tensor = mk_var(&p.name, p.ty.clone(), p.span);
                entry.push((m, sparse_to_csr(&lib_map, &tensor)));
            }
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut globals: DetHashMap<String, String> = det_map();
            let mut passed = false;

            struct ConvCtx<'a, 'b> {
                v: &'a DomainView,
                lib_map: &'b DetHashMap<&'b str, &'b Decl>,
                decl_name: &'b str,
                decl_span: Span,
                hoist: &'b DetHashMap<String, Vec<usize>>,
                scope: &'b mut DetHashMap<String, String>,
                entry: &'b mut Vec<(String, Term)>,
                counts: &'b mut BTreeMap<String, usize>,
                globals: &'b mut DetHashMap<String, String>,
                passed: &'b mut bool,
                fresh: &'b mut usize,
            }

            fn conv(ctx: &mut ConvCtx<'_, '_>, t: &Term) -> Term {
                if let Some((name, args)) = sparse_call(ctx.v, t) {
                    let tensor = &args["t"];
                    let mut m_opt = ctx.scope.get(&tensor.name).cloned();
                    if m_opt.is_none()
                        && let Some(g) = ctx.v.decl(&tensor.name)
                        && g.kind == "fn"
                        && g.params.is_empty()
                    {
                        let gm = if let Some(existing) = ctx.globals.get(&tensor.name) {
                            existing.clone()
                        } else {
                            *ctx.fresh += 1;
                            let gm = format!("{}$csr{}", tensor.name, *ctx.fresh);
                            ctx.globals.insert(tensor.name.clone(), gm.clone());
                            let gt = mk_var(&tensor.name, tensor.ty.clone(), ctx.decl_span);
                            ctx.entry.push((gm.clone(), sparse_to_csr(ctx.lib_map, &gt)));
                            gm
                        };
                        m_opt = Some(gm);
                    }
                    if let Some(m) = m_opt {
                        *ctx.counts.entry(tensor.name.clone()).or_insert(0) += 1;
                        let mv = mk_var(&m, Some(Box::new(csr_ty())), tensor.span);
                        let fmt = tensor.ty.as_deref().unwrap().args[1].clone();
                        if name == SPMV_NAME {
                            let rows = conv(ctx, &args["rows"]);
                            let x = conv(ctx, &args["x"]);
                            let mut nm = det_map();
                            nm.insert("rows", rows);
                            nm.insert("m", mv);
                            nm.insert("x", x);
                            return sparse_lib_call(ctx.lib_map, CSR_SPMV, t.ty.clone(), t.span, &nm, &fmt);
                        }
                        let c = conv(ctx, &args["i"]);
                        let mut nm = det_map();
                        nm.insert("m", mv);
                        nm.insert("t", tensor.clone());
                        nm.insert("c", c);
                        return sparse_lib_call(ctx.lib_map, CSR_GET_NAME, t.ty.clone(), t.span, &nm, &fmt);
                    }
                }
                if t.kind == TermKind::App
                    && !t.args.is_empty()
                    && t.args[0].kind == TermKind::Var
                    && let Some(hlist) = ctx.hoist.get(&t.args[0].name)
                    && let Some(callee) = ctx.v.decl(&t.args[0].name)
                    && t.args.len() - 1 == callee.params.len()
                {
                    let head = t.args[0].name.clone();
                    let mut new_args = vec![mk_var(&head, None, t.args[0].span)];
                    for (j, a) in t.args[1..].iter().enumerate() {
                        new_args.push(conv(ctx, a));
                        if hlist.contains(&j) {
                            if head == ctx.decl_name
                                && let Some(m) = ctx.scope.get(&a.name)
                            {
                                new_args.push(mk_var(m, Some(Box::new(csr_ty())), a.span));
                            } else {
                                let av = mk_var(&a.name, callee.params[j].ty.clone(), a.span);
                                new_args.push(sparse_to_csr(ctx.lib_map, &av));
                            }
                        }
                    }
                    let mut n = t.clone();
                    n.args = new_args;
                    *ctx.passed = true;
                    return n;
                }
                if t.kind == TermKind::Let
                    && t.binds.len() == 1
                    && t.args.len() == 2
                    && is_csr_tensor(t.binds[0].ty.as_deref())
                {
                    let x = &t.binds[0];
                    *ctx.fresh += 1;
                    let m = format!("{}$csr{}", x.name, *ctx.fresh);
                    let saved = ctx.scope.insert(x.name.clone(), m.clone());
                    let body = conv(ctx, &t.args[1]);
                    if let Some(prev) = saved {
                        ctx.scope.insert(x.name.clone(), prev);
                    } else {
                        ctx.scope.remove(&x.name);
                    }
                    let rhs = conv(ctx, &t.args[0]);
                    let mut n = t.clone();
                    if ctx.counts.get(&x.name).copied().unwrap_or(0) == 0 {
                        n.args = vec![rhs, body];
                    } else {
                        let xv = mk_var(&x.name, x.ty.clone(), x.span);
                        n.args = vec![rhs, mk_let(&m, sparse_to_csr(ctx.lib_map, &xv), body)];
                    }
                    return n;
                }
                let mut n = t.clone();
                for a in &mut n.args {
                    *a = conv(ctx, a);
                }
                for c in &mut n.cases {
                    if let Some(body) = c.body.as_deref() {
                        c.body = Some(Box::new(conv(ctx, body)));
                    }
                }
                n
            }

            let orig_body = d.body.as_deref().unwrap().clone();
            let mut body = {
                let mut ctx = ConvCtx {
                    v,
                    lib_map: &lib_map,
                    decl_name: &d.name,
                    decl_span: d.span,
                    hoist: &hoist,
                    scope: &mut scope,
                    entry: &mut entry,
                    counts: &mut counts,
                    globals: &mut globals,
                    passed: &mut passed,
                    fresh: &mut fresh,
                };
                conv(&mut ctx, &orig_body)
            };
            for (m, rhs) in entry.into_iter().rev() {
                body = mk_let(&m, rhs, body);
            }
            if counts.is_empty() && hoisted.is_empty() && !passed {
                continue;
            }
            let original_params = d.params.clone();
            d.body = Some(Box::new(body));
            d.params = params;
            for (tname, cnt) in counts {
                let is_hoisted = hoisted.iter().any(|&j| original_params[j].name == tname);
                report.push(json!({
                    "Decl": d.name,
                    "Tensor": tname,
                    "Calls": cnt,
                    "Hoisted": is_hoisted
                }));
            }
        }
        if report.is_empty() {
            return Ok(None);
        }
        for ld in &lib.decls {
            if is_std(&ld.name) && v.decl(&ld.name).is_none() {
                out.decls.push(ld.clone());
            }
        }
        Ok(Some(outcome_transform(JsonValue::Array(report), out)))
    }

    // --- Metamorphic Testing (`metamorphic-check`) ---

    fn is_int_list_ty(t: Option<&Term>) -> bool {
        t.is_some_and(|t| {
            t.kind == TermKind::Con
                && t.name.ends_with("List")
                && t.args.len() == 1
                && t.args[0].kind == TermKind::Con
                && t.args[0].name == "Int"
        })
    }

    fn list_ctors(v: &DomainView) -> Option<(String, String)> {
        for d in &v.data.decls {
            if d.kind != "data" || !d.name.ends_with("List") || d.ctors.len() != 2 {
                continue;
            }
            let (mut cons, mut nil) = (String::new(), String::new());
            for c in &d.ctors {
                if c.name.ends_with("Cons") {
                    cons = c.name.clone();
                } else if c.name.ends_with("Nil") {
                    nil = c.name.clone();
                }
            }
            if !cons.is_empty() && !nil.is_empty() {
                return Some((cons, nil));
            }
        }
        None
    }

    fn pass_metamorphic_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        const RELATIONS: &[&str] = &["permute", "scale", "append_zero", "involution"];
        const SEEDS: usize = 16;

        let ctors = list_ctors(v);
        let mut out = Vec::new();
        for d in v.attributed("metamorphic") {
            let rels = d.attr_args("metamorphic").unwrap_or_default();
            if d.params.len() != 1 || !is_int_list_ty(d.params[0].ty.as_deref()) {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: @[metamorphic] applies to a function of one List Int", d.name),
                )
                .into());
            }
            let list_result = is_int_list_ty(d.result.as_deref());
            if !list_result
                && !d
                    .result
                    .as_deref()
                    .is_some_and(|r| r.kind == TermKind::Con && r.name == "Int")
            {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!(
                        "{}: @[metamorphic] needs a result of type Int or List Int",
                        d.name
                    ),
                )
                .into());
            }
            let Some((ref cons, ref nil_name)) = ctors else {
                return Err(diagnostic(
                    SPARSE_DIAG,
                    d.span,
                    format!("{}: the module has no std::list constructors", d.name),
                )
                .into());
            };
            let param_ty = d.params[0].ty.clone();
            let mk = |xs: &[i64]| -> Term {
                let mut t = Term {
                    kind: TermKind::App,
                    args: vec![mk_var(nil_name, None, d.span), int_con(d.span)],
                    ty: param_ty.clone(),
                    span: d.span,
                    ..Term::default()
                };
                for &x in xs.iter().rev() {
                    t = Term {
                        kind: TermKind::App,
                        args: vec![
                            mk_var(cons, None, d.span),
                            int_con(d.span),
                            int_lit(x, d.span),
                            t,
                        ],
                        ty: param_ty.clone(),
                        span: d.span,
                        ..Term::default()
                    };
                }
                t
            };
            let apply = |arg: Term| -> Option<Value> {
                v.eval(&Term {
                    kind: TermKind::App,
                    args: vec![mk_var(&d.name, None, d.span), arg],
                    ty: d.result.clone(),
                    span: d.span,
                    ..Term::default()
                })
            };
            let mut cases = 0usize;
            let mut s = 0xDEADBEEFu64;
            let mut next = |n: u64| -> u64 {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s % n
            };
            for rel in &rels {
                if !RELATIONS.contains(&rel.as_str()) {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        d.span,
                        format!(
                            "{}: unknown metamorphic relation {rel:?} ({})",
                            d.name,
                            RELATIONS.join(", ")
                        ),
                    )
                    .into());
                }
                if (rel == "involution" && !list_result) || (rel == "scale" && list_result) {
                    return Err(diagnostic(
                        SPARSE_DIAG,
                        d.span,
                        format!(
                            "{}: relation {rel} does not apply to its result type",
                            d.name
                        ),
                    )
                    .into());
                }
                for _ in 0..SEEDS {
                    let len = 1 + next(12) as usize;
                    let mut xs = vec![0i64; len];
                    for slot in &mut xs {
                        *slot = next(200) as i64 - 100;
                    }
                    let Some(base) = apply(mk(&xs)) else {
                        return Err(diagnostic(
                            SPARSE_DIAG,
                            d.span,
                            format!("{}: the evaluator cannot run it on {}", d.name, fmt_go_slice(&xs)),
                        )
                        .into());
                    };
                    let mut want = base.to_string();
                    let got = match rel.as_str() {
                        "permute" => {
                            let mut p = xs.clone();
                            for i in (1..p.len()).rev() {
                                let j = next((i + 1) as u64) as usize;
                                p.swap(i, j);
                            }
                            apply(mk(&p))
                        }
                        "scale" => {
                            let sc: Vec<i64> = xs.iter().map(|&x| 3 * x).collect();
                            if matches!(base.kind, ValueKind::Int | ValueKind::Nat) {
                                want = Value::int(3 * base.int, Span::ZERO).to_string();
                                apply(mk(&sc))
                            } else {
                                None
                            }
                        }
                        "append_zero" => {
                            let mut az = xs.clone();
                            az.push(0);
                            apply(mk(&az))
                        }
                        "involution" => {
                            let Ok(ys) = ValueReader::new(v, SPARSE_DIAG)
                                .ints(&base, d.span, "result")
                            else {
                                return Err(diagnostic(
                                    SPARSE_DIAG,
                                    d.span,
                                    format!(
                                        "{}: its result on {} is not a constant list",
                                        d.name,
                                        fmt_go_slice(&xs)
                                    ),
                                )
                                .into());
                            };
                            if let Some(input) = v.eval(&mk(&xs)) {
                                want = input.to_string();
                                apply(mk(&ys))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    let Some(got) = got else {
                        return Err(diagnostic(
                            SPARSE_DIAG,
                            d.span,
                            format!(
                                "{}: the evaluator cannot run it under {rel} on {}",
                                d.name,
                                fmt_go_slice(&xs)
                            ),
                        )
                        .into());
                    };
                    let got_s = got.to_string();
                    if got_s != want {
                        return Err(diagnostic(
                            SPARSE_DIAG,
                            d.span,
                            format!(
                                "{} violates {rel} on {}: {got_s}, want {want}",
                                d.name,
                                fmt_go_slice(&xs)
                            ),
                        )
                        .into());
                    }
                    cases += 1;
                }
            }
            out.push(json!({ "Decl": d.name, "Relations": rels, "Cases": cases }));
        }
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_checked(JsonValue::Array(out))))
    }

    // --- Pass runners ---

    fn pim_run(
        v: &DomainView,
        report: bool,
        f: impl Fn(&PimProgram) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_pim(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            g.check()?;
            let r = f(g)?;
            rec.push(json!({ "decl": g.decl, "result": r }));
            fields.insert(g.decl.clone(), r);
        }
        if report {
            Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
        } else {
            Ok(Some(outcome_checked(JsonValue::Array(rec))))
        }
    }

    fn flow_run(
        v: &DomainView,
        report: bool,
        f: impl Fn(&FlowGraph) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_flow(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            let r = f(g)?;
            rec.push(json!({ "decl": g.decl, "result": r }));
            fields.insert(g.decl.clone(), r);
        }
        if report {
            Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
        } else {
            Ok(Some(outcome_checked(JsonValue::Array(rec))))
        }
    }

    fn tensor_run(
        v: &DomainView,
        report: bool,
        f: impl Fn(&SparseTensor) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ts = extract_tensors(v)?;
        if ts.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(ts.len());
        let mut fields = BTreeMap::new();
        for t in &ts {
            t.check_format()?;
            let r = f(t)?;
            rec.push(json!({ "decl": t.name, "result": r }));
            fields.insert(t.name.clone(), r);
        }
        if report {
            Ok(Some(outcome_report(JsonValue::Array(rec), fields)))
        } else {
            Ok(Some(outcome_checked(JsonValue::Array(rec))))
        }
    }

    fn pass_pim_place(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let gs = extract_pim(v)?;
        if gs.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut rec = Vec::with_capacity(gs.len());
        let mut fields = BTreeMap::new();
        for g in &gs {
            g.check()?;
            let (sides, _, moved, cost) = g.place()?;
            let r = json!({ "sides": sides, "moved_bytes": moved, "cost_us": cost });
            rec.push(json!({ "decl": g.decl, "result": r }));
            fields.insert(g.decl.clone(), r);
            let span = v.decl(&g.decl).map_or(Span::ZERO, |d| d.span);
            let attr = format!("pim_placed(moved_bytes={moved},cost_us={cost})");
            crate::splice::attach_attr_if_safe(&mut out, &g.decl, &attr);
            let entries: Vec<(i64, i64)> = g
                .kernels
                .iter()
                .enumerate()
                .map(|(i, _)| {
                    let is_pim = sides.get(i).is_some_and(|&s| s == "pim");
                    (i as i64, i64::from(is_pim))
                })
                .collect();
            let wname = format!("__hi_pim_place_{}", crate::splice::sanitize_ident(&g.decl));
            crate::splice::splice_int_dispatch(
                &mut out,
                wname,
                "kernel",
                &entries,
                0,
                vec![attr],
                span,
            );
        }
        Ok(Some(DomainOutcome::transform_with_fields(
            json_to_cbor(&JsonValue::Array(rec)),
            out,
            fields,
        )))
    }

    fn pass_pim_codegen(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        pim_run(v, false, |g| {
            let (_, stmts, moved, _) = g.place()?;
            g.verify(&stmts, moved)?;
            let (host, dev) = pim_codegen(&stmts);
            Ok(json!({ "host": host, "pim": dev }))
        })
    }

    fn pass_pim_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        pim_run(v, false, |g| {
            let (_, stmts, moved, _) = g.place()?;
            g.verify(&stmts, moved)?;
            Ok(json!({ "statements": stmts.len() as u64 }))
        })
    }

    fn pass_transfer_budget_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        pim_run(v, false, |g| {
            let (_, _, moved, _) = g.place()?;
            Ok(json!({ "moved_bytes": moved, "budget": g.budget }))
        })
    }

    fn pass_progress_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        flow_run(v, false, |g| {
            let n = g.check_progress()?;
            Ok(json!({ "notifications": n as u64 }))
        })
    }

    fn pass_incremental_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        flow_run(v, true, |g| g.grade())
    }

    fn pass_dataflow_linear_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        flow_run(v, false, |g| {
            let n = g.check_linear()?;
            Ok(json!({ "updates": n as u64 }))
        })
    }

    fn pass_sparse_format_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        tensor_run(v, false, |t| {
            Ok(json!({
                "format": t.format,
                "nnz": t.entries.len() as u64,
                "rows": t.rows as u64,
                "cols": t.cols as u64
            }))
        })
    }

    fn pass_sparse_composition(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        tensor_run(v, true, |t| {
            t.check_composition()?;
            Ok(json!({ "composed": "coo→csr→coo→csc→coo" }))
        })
    }

    fn pass_density_grade(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        tensor_run(v, true, |t| Ok(t.density()))
    }

    fn emit_pim(v: &DomainView) -> Result<Vec<u8>, DomainError> {
        let gs = extract_pim(v)?;
        require_single("pim", "std::pim program", gs.len())?;
        let g = &gs[0];
        g.check()?;
        let (_, stmts, moved, _) = g.place()?;
        g.verify(&stmts, moved)?;
        let (host, dev) = pim_codegen(&stmts);
        Ok(format!("# host\n{host}\n# pim\n{dev}").into_bytes())
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::pim",
        subject: "std::pim program, std::dataflow execution or std::sparse matrix for this pass",
        effects: None,
        passes: &[
            DomainPassSpec { name: "pim-place", class: DomainClass::Transform, run: pass_pim_place },
            DomainPassSpec { name: "pim-codegen", class: DomainClass::Artifact, run: pass_pim_codegen },
            DomainPassSpec { name: "pim-verify", class: DomainClass::Check, run: pass_pim_verify },
            DomainPassSpec { name: "progress-verify", class: DomainClass::Check, run: pass_progress_verify },
            DomainPassSpec { name: "incremental-grade", class: DomainClass::Report, run: pass_incremental_grade },
            DomainPassSpec { name: "dataflow-linear-check", class: DomainClass::Check, run: pass_dataflow_linear_check },
            DomainPassSpec { name: "metamorphic-check", class: DomainClass::Check, run: pass_metamorphic_check },
            DomainPassSpec { name: "sparse-format-check", class: DomainClass::Check, run: pass_sparse_format_check },
            DomainPassSpec { name: "sparse-lower", class: DomainClass::Transform, run: pass_sparse_lower },
            DomainPassSpec { name: "sparse-composition", class: DomainClass::Report, run: pass_sparse_composition },
            DomainPassSpec { name: "density-grade", class: DomainClass::Report, run: pass_density_grade },
            DomainPassSpec { name: "transfer-budget-check", class: DomainClass::Check, run: pass_transfer_budget_check },
        ],
        emitters: &[DomainEmitterSpec {
            name: "pim",
            emit: emit_pim,
        }],
    };
}

// ===========================================================================
// 7. POLYHEDRAL LOOP NESTS (`poly`)
// ===========================================================================

mod poly_mod {
    use super::*;

    const DIAG: &str = "domain-poly";
    const ATTRIBUTE: &str = "poly";

    #[derive(Clone, Default)]
    struct Aff {
        coef: BTreeMap<String, i64>,
        const_val: i64,
    }

    impl Aff {
        fn constant(c: i64) -> Self {
            Self {
                coef: BTreeMap::new(),
                const_val: c,
            }
        }

        fn var(v: impl Into<String>) -> Self {
            let mut coef = BTreeMap::new();
            coef.insert(v.into(), 1);
            Self { coef, const_val: 0 }
        }

        fn add(&self, b: &Self, k: i64) -> Self {
            let mut coef = self.coef.clone();
            for (v, &c) in &b.coef {
                let entry = coef.entry(v.clone()).or_insert(0);
                *entry += k * c;
                if *entry == 0 {
                    coef.remove(v);
                }
            }
            Self {
                coef,
                const_val: self.const_val + k * b.const_val,
            }
        }

        fn scale(&self, k: i64) -> Self {
            Self::default().add(self, k)
        }

        fn is_const(&self) -> bool {
            self.coef.is_empty()
        }

        fn uses(&self, v: &str) -> bool {
            self.coef.get(v).copied().unwrap_or(0) != 0
        }

        fn eval(&self, env: &BTreeMap<String, i64>) -> i64 {
            let mut x = self.const_val;
            for (v, &c) in &self.coef {
                x += c * env.get(v).copied().unwrap_or(0);
            }
            x
        }
    }

    impl Display for Aff {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            let mut s = String::new();
            for (v, &c_raw) in &self.coef {
                let mut c = c_raw;
                if s.is_empty() && c < 0 {
                    s.push('-');
                    c = -c;
                } else if !s.is_empty() && c < 0 {
                    s.push_str(" - ");
                    c = -c;
                } else if !s.is_empty() {
                    s.push_str(" + ");
                }
                if c != 1 {
                    s.push_str(&c.to_string());
                    s.push('*');
                }
                s.push_str(v);
            }
            if s.is_empty() {
                s.push_str(&self.const_val.to_string());
            } else if self.const_val > 0 {
                s.push_str(&format!(" + {}", self.const_val));
            } else if self.const_val < 0 {
                s.push_str(&format!(" - {}", -self.const_val));
            }
            f.write_str(&s)
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ScheduleKind {
        Identity,
        Interchange,
        Skew,
        Tile,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Schedule {
        kind: ScheduleKind,
        size: i64,
    }

    impl Display for Schedule {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self.kind {
                ScheduleKind::Identity => f.write_str("identity"),
                ScheduleKind::Interchange => f.write_str("interchange"),
                ScheduleKind::Skew => f.write_str("skew"),
                ScheduleKind::Tile => write!(f, "tile:{}", self.size),
            }
        }
    }

    #[derive(Clone)]
    struct Loop {
        var: String,
        lo: Aff,
        hi: Aff,
        fn_name: String,
        span: Span,
    }

    #[derive(Clone)]
    struct Access {
        index: Vec<Aff>,
        span: Span,
    }

    #[derive(Clone)]
    struct Fact {
        aff: Aff,
        eq: bool,
    }

    impl Fact {
        fn holds(&self, env: &BTreeMap<String, i64>) -> bool {
            let x = self.aff.eval(env);
            x == 0 || (!self.eq && x > 0)
        }
    }

    #[derive(Clone)]
    struct LoopFn {
        decl: Decl,
        array: usize,
        index: usize,
        hi: Term,
        step: Term,
    }

    struct NestCode {
        levels: Vec<LoopFn>,
        symbol: DetHashMap<String, String>,
    }

    struct Nest {
        decl: String,
        span: Span,
        params: Vec<String>,
        sample: BTreeMap<String, i64>,
        loops: Vec<Loop>,
        write: Access,
        reads: Vec<Access>,
        context: Vec<Fact>,
        requested: Option<Schedule>,
        code: NestCode,
    }

    fn is_array_ty(t: Option<&Term>) -> bool {
        t.is_some_and(|t| t.kind == TermKind::Con && t.name == "Array")
    }

    fn is_int_ty(mut t: Option<&Term>) -> bool {
        while let Some(cur) = t
            && cur.kind == TermKind::Refine
            && !cur.args.is_empty()
        {
            t = Some(&cur.args[0]);
        }
        t.is_some_and(|t| t.kind == TermKind::Con && (t.name == "Int" || t.name == "Nat"))
    }

    fn is_var(t: &Term, name: &str) -> bool {
        t.kind == TermKind::Var && t.name == name
    }

    fn parse_int_lit(t: &Term) -> Option<i64> {
        if t.kind != TermKind::Lit || (t.name != "int" && t.name != "nat") {
            return None;
        }
        t.text.parse::<i64>().ok()
    }

    fn is_increment(t: &Term, k: &str) -> bool {
        if t.kind != TermKind::Prim || t.args.len() != 2 || (t.name != "+" && t.name != "+%") {
            return false;
        }
        let one = |x: &Term| parse_int_lit(x) == Some(1);
        (is_var(&t.args[0], k) && one(&t.args[1])) || (one(&t.args[0]) && is_var(&t.args[1], k))
    }

    fn aff_of(t: &Term, scope: &BTreeMap<String, Aff>) -> Option<Aff> {
        match t.kind {
            TermKind::Lit => Some(Aff::constant(parse_int_lit(t)?)),
            TermKind::Var => scope.get(&t.name).cloned(),
            TermKind::Prim => {
                if t.args.len() == 1 && t.name == "-" {
                    return Some(aff_of(&t.args[0], scope)?.scale(-1));
                }
                if t.args.len() != 2 {
                    return None;
                }
                let a = aff_of(&t.args[0], scope)?;
                let b = aff_of(&t.args[1], scope)?;
                match t.name.trim_end_matches('%') {
                    "+" => Some(a.add(&b, 1)),
                    "-" => Some(a.add(&b, -1)),
                    "*" => {
                        if a.is_const() {
                            Some(b.scale(a.const_val))
                        } else if b.is_const() {
                            Some(a.scale(b.const_val))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn is_array_set(name: &str) -> bool {
        matches!(
            name,
            "array_set"
                | ARRAY_SET_UNCHECKED
                | ARRAY_SET_IN_PLACE
                | ARRAY_SET_IN_PLACE_UNCHECKED
        )
    }

    fn is_array_get(name: &str) -> bool {
        matches!(name, "array_get" | ARRAY_GET_UNCHECKED)
    }

    fn recognize(d: &Decl) -> Result<LoopFn, CoreDiagnostic> {
        if d.kind != "fn" || d.body.is_none() || !d.has_modifier("total") {
            return Err(diagnostic(
                DIAG,
                d.span,
                format!("{} is not a total function: loops are total recursive functions", d.name),
            ));
        }
        for lab in &d.effect.labels {
            if lab != "alloc" {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!("{} performs {lab}: a loop's row has only alloc", d.name),
                ));
            }
        }
        if !d.effect.tail.is_empty() {
            return Err(diagnostic(
                DIAG,
                d.span,
                format!("{} has an open effect row", d.name),
            ));
        }
        let mut array: Option<usize> = None;
        for (i, p) in d.params.iter().enumerate() {
            if p.mult == Mult::Erased {
                return Err(diagnostic(
                    DIAG,
                    p.span,
                    format!("{}: erased parameter {} in a loop function", d.name, p.name),
                ));
            } else if is_array_ty(p.ty.as_deref()) {
                if array.is_some() {
                    return Err(diagnostic(
                        DIAG,
                        p.span,
                        format!("{}: a loop updates one array; {} is a second", d.name, p.name),
                    ));
                }
                array = Some(i);
            } else if !is_int_ty(p.ty.as_deref()) {
                let ty_s = p
                    .ty
                    .as_deref()
                    .map_or_else(String::new, ToString::to_string);
                return Err(diagnostic(
                    DIAG,
                    p.span,
                    format!(
                        "{}: parameter {} has type {ty_s}; loop parameters are Int or the array",
                        d.name, p.name
                    ),
                ));
            }
        }
        let Some(array) = array else {
            return Err(diagnostic(
                DIAG,
                d.span,
                format!(
                    "{} does not update an array: a loop takes and returns one Array",
                    d.name
                ),
            ));
        };
        if !is_array_ty(d.result.as_deref()) {
            return Err(diagnostic(
                DIAG,
                d.span,
                format!(
                    "{} does not update an array: a loop takes and returns one Array",
                    d.name
                ),
            ));
        }
        let body = d.body.as_deref().unwrap();
        if body.kind != TermKind::If || body.args.len() != 3 {
            return Err(diagnostic(
                DIAG,
                body.span,
                format!("{}: a loop is `if hi ≤ k then a else …`", d.name),
            ));
        }
        let (cond, then_b, els_b) = (&body.args[0], &body.args[1], &body.args[2]);
        let (hi, k) = if cond.kind == TermKind::Prim
            && cond.args.len() == 2
            && (cond.name == "≤" || cond.name == "<=")
        {
            (&cond.args[0], &cond.args[1])
        } else if cond.kind == TermKind::Prim
            && cond.args.len() == 2
            && (cond.name == "≥" || cond.name == ">=")
        {
            (&cond.args[1], &cond.args[0])
        } else {
            return Err(diagnostic(
                DIAG,
                cond.span,
                format!("{}: the exit test is `hi ≤ k`", d.name),
            ));
        };
        let index = if k.kind == TermKind::Var {
            d.params.iter().position(|p| p.name == k.name)
        } else {
            None
        };
        let Some(index) = index.filter(|&idx| idx != array) else {
            return Err(diagnostic(
                DIAG,
                k.span,
                format!("{}: the exit test compares an Int parameter", d.name),
            ));
        };
        if !is_var(then_b, &d.params[array].name) {
            return Err(diagnostic(
                DIAG,
                then_b.span,
                format!(
                    "{}: the loop returns its array {} when it exits",
                    d.name, d.params[array].name
                ),
            ));
        }
        if els_b.kind != TermKind::App
            || els_b.args.len() != d.params.len() + 1
            || !is_var(&els_b.args[0], &d.name)
        {
            return Err(diagnostic(
                DIAG,
                els_b.span,
                format!(
                    "{}: the loop continues with a call of {} on every parameter",
                    d.name, d.name
                ),
            ));
        }
        let mut step = None;
        for (i, p) in d.params.iter().enumerate() {
            let a = &els_b.args[i + 1];
            if i == array {
                step = Some(a.clone());
            } else if i == index {
                if !is_increment(a, &p.name) {
                    return Err(diagnostic(
                        DIAG,
                        a.span,
                        format!("{}: the loop continues with {} + 1", d.name, p.name),
                    ));
                }
            } else if !is_var(a, &p.name) {
                return Err(diagnostic(
                    DIAG,
                    a.span,
                    format!(
                        "{}: parameter {} changes between iterations; only the index may",
                        d.name, p.name
                    ),
                ));
            }
        }
        Ok(LoopFn {
            decl: d.clone(),
            array,
            index,
            hi: hi.clone(),
            step: step.unwrap(),
        })
    }

    fn requested(d: &Decl) -> Result<Option<Schedule>, CoreDiagnostic> {
        let args = d.attr_args(ATTRIBUTE).unwrap_or_default();
        if args.is_empty() {
            return Ok(None);
        }
        let bad = || {
            diagnostic(
                DIAG,
                d.span,
                format!(
                    "{}: @[poly({})] names no schedule: interchange, skew or tile, b",
                    d.name,
                    args.join(", ")
                ),
            )
        };
        let s = match args[0].as_str() {
            "identity" => Schedule {
                kind: ScheduleKind::Identity,
                size: 0,
            },
            "interchange" => Schedule {
                kind: ScheduleKind::Interchange,
                size: 0,
            },
            "skew" => Schedule {
                kind: ScheduleKind::Skew,
                size: 0,
            },
            "tile" => {
                if args.len() != 2 {
                    return Err(bad());
                }
                let b: i64 = args[1].parse().map_err(|_| bad())?;
                if b < 1 {
                    return Err(bad());
                }
                return Ok(Some(Schedule {
                    kind: ScheduleKind::Tile,
                    size: b,
                }));
            }
            _ => return Err(bad()),
        };
        if args.len() != 1 {
            return Err(bad());
        }
        Ok(Some(s))
    }

    fn lin_aff(l: Option<&LinExpr>, scope: &BTreeMap<String, Aff>) -> Option<Aff> {
        let Some(l) = l else {
            return Some(Aff::default());
        };
        if !l.terms.is_empty() {
            return None;
        }
        let mut out = Aff::constant(l.const_val);
        for (v, &c) in &l.coeff {
            let a = scope.get(v)?;
            out = out.add(a, c);
        }
        Some(out)
    }

    fn collect_facts(f: Option<&Formula>, scope: &BTreeMap<String, Aff>, out: &mut Vec<Fact>) {
        let Some(f) = f else { return };
        match f.kind {
            LogicOp::And => {
                for a in &f.args {
                    collect_facts(Some(a), scope, out);
                }
            }
            LogicOp::Atom => {
                let (Some(l), Some(r)) =
                    (lin_aff(f.left.as_ref(), scope), lin_aff(f.right.as_ref(), scope))
                else {
                    return;
                };
                match f.comp {
                    CompOp::Le => out.push(Fact {
                        aff: r.add(&l, -1),
                        eq: false,
                    }),
                    CompOp::Lt => out.push(Fact {
                        aff: r.add(&l, -1).add(&Aff::constant(1), -1),
                        eq: false,
                    }),
                    CompOp::Ge => out.push(Fact {
                        aff: l.add(&r, -1),
                        eq: false,
                    }),
                    CompOp::Gt => out.push(Fact {
                        aff: l.add(&r, -1).add(&Aff::constant(1), -1),
                        eq: false,
                    }),
                    CompOp::Eq => out.push(Fact {
                        aff: l.add(&r, -1),
                        eq: true,
                    }),
                    CompOp::Ne => {}
                }
            }
            _ => {}
        }
    }

    fn collect_context(d: &Decl, scope: &BTreeMap<String, Aff>) -> Vec<Fact> {
        let mut out = Vec::new();
        for p in &d.params {
            if let Some(ty) = p.ty.as_deref()
                && ty.kind == TermKind::Refine
            {
                let mut own = scope.clone();
                if let Some(a) = scope.get(&p.name) {
                    own.insert(ty.name.clone(), a.clone());
                }
                collect_facts(ty.formula.as_ref(), &own, &mut out);
            }
        }
        for c in &d.contracts {
            if c.kind == "requires" {
                collect_facts(c.formula.as_ref(), scope, &mut out);
            }
        }
        out
    }

    fn find_sample(
        v: &DomainView,
        top: &LoopFn,
        scope: &BTreeMap<String, Aff>,
    ) -> BTreeMap<String, i64> {
        let d = &top.decl;
        let mut found: Option<DetHashMap<String, i64>> = None;
        for o in &v.data.decls {
            if o.name == d.name || found.is_some() {
                continue;
            }
            let Some(body) = o.body.as_deref() else {
                continue;
            };
            walk_term(body, &mut |t| {
                if found.is_some() {
                    return;
                }
                if t.kind == TermKind::App
                    && t.args.len() == d.params.len() + 1
                    && is_var(&t.args[0], &d.name)
                {
                    let mut vals = det_map();
                    let mut ok = true;
                    for (i, p) in d.params.iter().enumerate() {
                        if i == top.array {
                            continue;
                        }
                        if let Some(c) = v.eval(&t.args[i + 1])
                            && matches!(c.kind, ValueKind::Int | ValueKind::Nat)
                        {
                            vals.insert(p.name.clone(), c.int);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        found = Some(vals);
                    }
                }
            });
        }
        let mut out = BTreeMap::new();
        for (i, p) in d.params.iter().enumerate() {
            if i == top.array {
                continue;
            }
            let sym = scope[&p.name].coef.keys().next().unwrap().clone();
            let val = if let Some(ref f) = found {
                f[&p.name]
            } else if i == top.index {
                0
            } else {
                8
            };
            out.insert(sym, val);
        }
        out
    }

    struct Lifter<'a> {
        v: &'a DomainView,
        names: DetHashSet<String>,
        loops: Vec<Loop>,
        write: Option<Access>,
        reads: Vec<Access>,
        levels: Vec<LoopFn>,
    }

    impl<'a> Lifter<'a> {
        fn fresh(&mut self, base: &str) -> String {
            let mut name = base.to_string();
            let mut k = 1usize;
            while !self.names.insert(name.clone()) {
                name = format!("{base}{k}");
                k += 1;
            }
            name
        }

        fn lift_loops(
            &mut self,
            l: LoopFn,
            scope: &BTreeMap<String, Aff>,
            lo: Aff,
        ) -> Result<(), CoreDiagnostic> {
            let d = l.decl.clone();
            if self.levels.iter().any(|o| o.decl.name == d.name) {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!(
                        "{} calls itself as an inner loop: loop nests are not mutually recursive",
                        d.name
                    ),
                ));
            }
            let mut outer = scope.clone();
            outer.remove(&d.params[l.index].name);
            let Some(hi) = aff_of(&l.hi, &outer) else {
                return Err(diagnostic(
                    DIAG,
                    l.hi.span,
                    format!(
                        "{}: the bound {} is not affine in the parameters and outer indices",
                        d.name, l.hi
                    ),
                ));
            };
            let idx = self.fresh(&d.params[l.index].name);
            self.loops.push(Loop {
                var: idx.clone(),
                lo,
                hi,
                fn_name: d.name.clone(),
                span: d.body.as_deref().unwrap().span,
            });
            let step = l.step.clone();
            let array = d.params[l.array].name.clone();
            let idx_param = d.params[l.index].name.clone();
            self.levels.push(l);
            let mut inner = outer;
            inner.insert(idx_param, Aff::var(idx));

            if step.kind != TermKind::App
                || step.args.is_empty()
                || step.args[0].kind != TermKind::Var
            {
                return Err(diagnostic(
                    DIAG,
                    step.span,
                    format!("{}: the loop body is an inner loop or one array_set", d.name),
                ));
            }
            if let Some((name, args)) = array_call(&step)
                && is_array_set(name)
            {
                return self.lift_statement(&d, &step, args, &array, &inner);
            }
            let Some(g) = self.v.decl(&step.args[0].name) else {
                return Err(diagnostic(
                    DIAG,
                    step.span,
                    format!("{}: the loop body is an inner loop or one array_set", d.name),
                ));
            };
            let gl = recognize(g)?;
            let args = &step.args[1..];
            if args.len() != g.params.len() || !is_var(&args[gl.array], &array) {
                return Err(diagnostic(
                    DIAG,
                    step.span,
                    format!(
                        "{}: the inner loop {} is called on the array {array} and every parameter",
                        d.name, g.name
                    ),
                ));
            }
            let mut gscope = BTreeMap::new();
            for (i, p) in g.params.iter().enumerate() {
                if i == gl.array {
                    continue;
                }
                let Some(a) = aff_of(&args[i], &inner) else {
                    return Err(diagnostic(
                        DIAG,
                        args[i].span,
                        format!("{}: the argument {} of {} is not affine", d.name, args[i], g.name),
                    ));
                };
                gscope.insert(p.name.clone(), a);
            }
            let inner_lo = gscope[&g.params[gl.index].name].clone();
            self.lift_loops(gl, &gscope, inner_lo)
        }

        fn lift_statement(
            &mut self,
            d: &Decl,
            st: &Term,
            args: &[Term],
            array: &str,
            scope: &BTreeMap<String, Aff>,
        ) -> Result<(), CoreDiagnostic> {
            if args.len() != 3 || !is_var(&args[0], array) {
                return Err(diagnostic(
                    DIAG,
                    st.span,
                    format!("{}: the statement updates the loop's array {array}", d.name),
                ));
            }
            let Some(w) = aff_of(&args[1], scope) else {
                return Err(diagnostic(
                    DIAG,
                    args[1].span,
                    format!(
                        "{}: the subscript {} is not affine in the parameters and indices",
                        d.name, args[1]
                    ),
                ));
            };
            self.write = Some(Access {
                index: vec![w],
                span: st.span,
            });
            self.lift_reads(d, &args[2], array, scope)
        }

        fn lift_reads(
            &mut self,
            d: &Decl,
            t: &Term,
            array: &str,
            scope: &BTreeMap<String, Aff>,
        ) -> Result<(), CoreDiagnostic> {
            match t.kind {
                TermKind::Match | TermKind::Lam => {
                    return Err(diagnostic(
                        DIAG,
                        t.span,
                        format!("{}: a statement's value is arithmetic over array reads", d.name),
                    ));
                }
                TermKind::Var => {
                    if t.name == array {
                        return Err(diagnostic(
                            DIAG,
                            t.span,
                            format!("{}: the statement uses {array} other than by array_get", d.name),
                        ));
                    }
                    return Ok(());
                }
                TermKind::Let => {
                    for b in &t.binds {
                        if scope.contains_key(&b.name) || b.name == array {
                            return Err(diagnostic(
                                DIAG,
                                t.span,
                                format!("{}: the statement rebinds {}", d.name, b.name),
                            ));
                        }
                    }
                }
                TermKind::App => {
                    if let Some((name, args)) = array_call(t) {
                        if is_array_get(name) && args.len() == 2 && is_var(&args[0], array) {
                            let Some(r) = aff_of(&args[1], scope) else {
                                return Err(diagnostic(
                                    DIAG,
                                    args[1].span,
                                    format!(
                                        "{}: the subscript {} is not affine in the parameters and indices",
                                        d.name, args[1]
                                    ),
                                ));
                            };
                            self.reads.push(Access {
                                index: vec![r],
                                span: t.span,
                            });
                            return Ok(());
                        }
                        if name == "array_len" && args.len() == 1 && is_var(&args[0], array) {
                            return Ok(());
                        }
                    }
                }
                _ => {}
            }
            for a in &t.args {
                self.lift_reads(d, a, array, scope)?;
            }
            Ok(())
        }
    }

    fn extract_nests(v: &DomainView) -> Result<Vec<Nest>, CoreDiagnostic> {
        let mut out = Vec::new();
        for d in v.attributed(ATTRIBUTE) {
            let req = requested(d)?;
            let top = recognize(d)?;
            let mut lifter = Lifter {
                v,
                names: det_set(),
                loops: Vec::new(),
                write: None,
                reads: Vec::new(),
                levels: Vec::new(),
            };
            let mut scope = BTreeMap::new();
            for (i, p) in d.params.iter().enumerate() {
                if i != top.array {
                    let sym = lifter.fresh(&p.name);
                    scope.insert(p.name.clone(), Aff::var(sym));
                }
            }
            let mut params: Vec<String> = scope
                .values()
                .flat_map(|a| a.coef.keys().cloned())
                .collect();
            params.sort();
            let context = collect_context(d, &scope);
            let lo = scope[&d.params[top.index].name].clone();
            let sample = find_sample(v, &top, &scope);
            let mut symbol = det_map();
            for (name, a) in &scope {
                if let Some(s) = a.coef.keys().next() {
                    symbol.insert(name.clone(), s.clone());
                }
            }
            lifter.lift_loops(top, &scope, lo)?;
            out.push(Nest {
                decl: d.name.clone(),
                span: d.span,
                params,
                sample,
                loops: lifter.loops,
                write: lifter.write.unwrap(),
                reads: lifter.reads,
                context,
                requested: req,
                code: NestCode {
                    levels: lifter.levels,
                    symbol,
                },
            });
        }
        Ok(out)
    }

    fn floor_div(x: i64, b: i64) -> i64 {
        let mut q = x / b;
        if x % b != 0 && x < 0 {
            q -= 1;
        }
        q
    }

    #[derive(Clone, Default)]
    struct AffExpr {
        coef: BTreeMap<usize, i64>,
        c: i64,
    }

    impl AffExpr {
        fn var(idx: usize) -> Self {
            let mut coef = BTreeMap::new();
            coef.insert(idx, 1);
            Self { coef, c: 0 }
        }

        fn sub(&self, b: &Self) -> Self {
            let mut coef = self.coef.clone();
            for (&v, &k) in &b.coef {
                *coef.entry(v).or_insert(0) -= k;
            }
            Self {
                coef,
                c: self.c - b.c,
            }
        }
    }

    struct Space<'a> {
        n: &'a Nest,
        vars: usize,
        index: DetHashMap<String, usize>,
        tiles: Vec<PbConstraint>,
    }

    impl<'a> Space<'a> {
        fn new(n: &'a Nest) -> Self {
            let mut sp = Self {
                n,
                vars: 0,
                index: det_map(),
                tiles: Vec::new(),
            };
            for p in &n.params {
                let id = sp.fresh();
                sp.index.insert(p.clone(), id);
            }
            sp
        }

        fn fresh(&mut self) -> usize {
            let id = self.vars;
            self.vars += 1;
            id
        }

        fn iteration(&mut self) -> Vec<usize> {
            (0..self.n.loops.len()).map(|_| self.fresh()).collect()
        }

        fn expr(&self, a: &Aff, it: &[usize]) -> AffExpr {
            let mut coef = BTreeMap::new();
            for (name, &k) in &a.coef {
                if let Some(&v) = self.index.get(name) {
                    *coef.entry(v).or_insert(0) += k;
                    continue;
                }
                for (l, lp) in self.n.loops.iter().enumerate() {
                    if &lp.var == name {
                        *coef.entry(it[l]).or_insert(0) += k;
                    }
                }
            }
            AffExpr {
                coef,
                c: a.const_val,
            }
        }

        fn row(&self, e: &AffExpr, eq: bool) -> PbConstraint {
            let mut coef = vec![0i64; self.vars];
            for (&v, &k) in &e.coef {
                coef[v] += k;
            }
            if eq {
                PbConstraint::eq(coef, e.c)
            } else {
                PbConstraint::ge(coef, e.c)
            }
        }

        fn eq(&self, a: &AffExpr, b: &AffExpr) -> PbConstraint {
            self.row(&a.sub(b), true)
        }

        fn less(&self, a: &AffExpr, b: &AffExpr) -> PbConstraint {
            let mut d = b.sub(a);
            d.c -= 1;
            self.row(&d, false)
        }

        fn domain(&self, it: &[usize]) -> Vec<PbConstraint> {
            let mut out = Vec::with_capacity(2 * self.n.loops.len());
            for (k, l) in self.n.loops.iter().enumerate() {
                let x = AffExpr::var(it[k]);
                out.push(self.row(&x.sub(&self.expr(&l.lo, it)), false));
                out.push(self.less(&x, &self.expr(&l.hi, it)));
            }
            out
        }

        fn schedule(&mut self, s: Schedule, it: &[usize]) -> Vec<AffExpr> {
            let out: Vec<AffExpr> = it.iter().map(|&v| AffExpr::var(v)).collect();
            if it.len() < 2 {
                return out;
            }
            let (i, j) = (AffExpr::var(it[0]), AffExpr::var(it[1]));
            let rest = &out[2..];
            match s.kind {
                ScheduleKind::Identity => out,
                ScheduleKind::Interchange => {
                    let mut v = vec![j, i];
                    v.extend_from_slice(rest);
                    v
                }
                ScheduleKind::Skew => {
                    let mut sum_coef = BTreeMap::new();
                    sum_coef.insert(it[0], 1);
                    sum_coef.insert(it[1], 1);
                    let mut v = vec![i, AffExpr { coef: sum_coef, c: 0 }];
                    v.extend_from_slice(rest);
                    v
                }
                ScheduleKind::Tile => {
                    let b = s.size;
                    let lo0 = self.n.loops[0].lo.clone();
                    let lo1 = self.n.loops[1].lo.clone();
                    let mut quotient = |x: &AffExpr, lo: &Aff| -> AffExpr {
                        let off = x.sub(&self.expr(lo, it));
                        let q = self.fresh();
                        let mut q_coef = BTreeMap::new();
                        q_coef.insert(q, b);
                        let qe = AffExpr { coef: q_coef, c: 0 };
                        let hi = AffExpr {
                            coef: qe.coef.clone(),
                            c: b - 1,
                        };
                        self.tiles.push(self.row(&off.sub(&qe), false));
                        self.tiles.push(self.row(&hi.sub(&off), false));
                        AffExpr::var(q)
                    };
                    let qi = quotient(&i, &lo0);
                    let qj = quotient(&j, &lo1);
                    let mut v = vec![qi, qj, i, j];
                    v.extend_from_slice(rest);
                    v
                }
            }
        }
    }

    impl Nest {
        fn env(&self, params: &BTreeMap<String, i64>, pt: &[i64]) -> BTreeMap<String, i64> {
            let mut env = params.clone();
            for (i, &x) in pt.iter().enumerate() {
                env.insert(self.loops[i].var.clone(), x);
            }
            env
        }

        fn points(&self, params: &BTreeMap<String, i64>) -> Vec<Vec<i64>> {
            let mut out = Vec::new();
            let mut env = params.clone();
            let mut cur = Vec::with_capacity(self.loops.len());
            fn rec(
                n: &Nest,
                d: usize,
                env: &mut BTreeMap<String, i64>,
                cur: &mut Vec<i64>,
                out: &mut Vec<Vec<i64>>,
            ) {
                if d == n.loops.len() {
                    out.push(cur.clone());
                    return;
                }
                let l = &n.loops[d];
                let lo = l.lo.eval(env);
                let hi = l.hi.eval(env);
                for x in lo..hi {
                    env.insert(l.var.clone(), x);
                    cur.push(x);
                    rec(n, d + 1, env, cur, out);
                    cur.pop();
                }
                env.remove(&l.var);
            }
            rec(self, 0, &mut env, &mut cur, &mut out);
            out
        }

        fn size(&self, params: &BTreeMap<String, i64>) -> i64 {
            let mut env = params.clone();
            fn rec(n: &Nest, d: usize, env: &mut BTreeMap<String, i64>) -> i64 {
                if d == n.loops.len() {
                    return 1;
                }
                let l = &n.loops[d];
                let lo = l.lo.eval(env);
                let hi = l.hi.eval(env);
                if d == n.loops.len() - 1 {
                    return (hi - lo).max(0);
                }
                let mut s = 0;
                for x in lo..hi {
                    env.insert(l.var.clone(), x);
                    s += rec(n, d + 1, env);
                }
                env.remove(&l.var);
                s
            }
            rec(self, 0, &mut env)
        }

        fn cell(&self, a: &Access, params: &BTreeMap<String, i64>, pt: &[i64]) -> String {
            let env = self.env(params, pt);
            let mut key = String::new();
            for ix in &a.index {
                key.push_str(&ix.eval(&env).to_string());
                key.push(',');
            }
            key
        }

        fn validation(&self) -> BTreeMap<String, i64> {
            let mut k = 16i64;
            while k <= (1 << 12) {
                let mut out = BTreeMap::new();
                for (p, &v) in &self.sample {
                    out.insert(p.clone(), v.clamp(-k, k));
                }
                if self.context.iter().all(|f| f.holds(&out)) && self.size(&out) <= (1 << 18) {
                    return out;
                }
                k *= 2;
            }
            self.sample.clone()
        }

        fn dependences(&self) -> Vec<Vec<i64>> {
            let params = self.validation();
            let pts = self.points(&params);
            let mut writes: DetHashMap<String, Vec<usize>> = det_map();
            let mut reads: DetHashMap<String, Vec<usize>> = det_map();
            for (i, p) in pts.iter().enumerate() {
                writes.entry(self.cell(&self.write, &params, p)).or_default().push(i);
                for r in &self.reads {
                    reads.entry(self.cell(r, &params, p)).or_default().push(i);
                }
            }
            let mut seen: BTreeSet<Vec<i64>> = BTreeSet::new();
            let mut add = |a: usize, b: usize| {
                if a == b {
                    return;
                }
                let (a, b) = if a < b { (a, b) } else { (b, a) };
                let d: Vec<i64> = pts[b].iter().zip(&pts[a]).map(|(x, y)| x - y).collect();
                seen.insert(d);
            };
            for (c, ws) in &writes {
                for &w in ws {
                    for &w2 in ws {
                        add(w, w2);
                    }
                    if let Some(rs) = reads.get(c) {
                        for &r in rs {
                            add(w, r);
                        }
                    }
                }
            }
            seen.into_iter().collect()
        }

        fn time(&self, s: Schedule, params: &BTreeMap<String, i64>, p: &[i64]) -> Vec<i64> {
            if p.len() < 2 || s.kind == ScheduleKind::Identity {
                return p.to_vec();
            }
            let (i, j) = (p[0], p[1]);
            let rest = &p[2..];
            match s.kind {
                ScheduleKind::Identity => p.to_vec(),
                ScheduleKind::Interchange => {
                    let mut v = vec![j, i];
                    v.extend_from_slice(rest);
                    v
                }
                ScheduleKind::Skew => {
                    let mut v = vec![i, i + j];
                    v.extend_from_slice(rest);
                    v
                }
                ScheduleKind::Tile => {
                    let env = self.env(params, p);
                    let ti = floor_div(i - self.loops[0].lo.eval(&env), s.size);
                    let tj = floor_div(j - self.loops[1].lo.eval(&env), s.size);
                    let mut v = vec![ti, tj, i, j];
                    v.extend_from_slice(rest);
                    v
                }
            }
        }

        fn legal(&self, s: Schedule) -> Result<(), CoreDiagnostic> {
            let d = self.loops.len();
            if s.kind != ScheduleKind::Identity && d < 2 {
                return Err(diagnostic(
                    DIAG,
                    self.span,
                    format!("{}: {s} needs a nest of two loops", self.decl),
                ));
            }
            if s.kind == ScheduleKind::Tile && s.size < 1 {
                return Err(diagnostic(
                    DIAG,
                    self.span,
                    format!("{}: tile size {} is not positive", self.decl, s.size),
                ));
            }
            let mut sp = Space::new(self);
            let src = sp.iteration();
            let snk = sp.iteration();
            let mut pairs = vec![(&self.write, &self.write)];
            for r in &self.reads {
                pairs.push((&self.write, r));
                pairs.push((r, &self.write));
            }
            let tsrc = sp.schedule(s, &src);
            let tsnk = sp.schedule(s, &snk);
            for (from, to) in pairs {
                for level in 0..d {
                    for fail in 0..=tsrc.len() {
                        let mut cons = Vec::new();
                        for f in &self.context {
                            cons.push(sp.row(&sp.expr(&f.aff, &src), f.eq));
                        }
                        cons.extend(sp.domain(&src));
                        cons.extend(sp.domain(&snk));
                        cons.extend(sp.tiles.iter().cloned());
                        for (k, ix) in from.index.iter().enumerate() {
                            cons.push(sp.eq(&sp.expr(ix, &src), &sp.expr(&to.index[k], &snk)));
                        }
                        for k in 0..level {
                            cons.push(sp.eq(&AffExpr::var(src[k]), &AffExpr::var(snk[k])));
                        }
                        cons.push(sp.less(&AffExpr::var(src[level]), &AffExpr::var(snk[level])));
                        for k in 0..fail.min(tsrc.len()) {
                            cons.push(sp.eq(&tsrc[k], &tsnk[k]));
                        }
                        if fail < tsrc.len() {
                            cons.push(sp.less(&tsnk[fail], &tsrc[fail]));
                        }
                        let prob = PbProblem {
                            vars: sp.vars,
                            cons,
                        };
                        let sat = prob.satisfiable().map_err(|e| {
                            diagnostic(DIAG, to.span, format!("{}: {s}: {e}", self.decl))
                        })?;
                        if sat {
                            return Err(diagnostic(
                                DIAG,
                                to.span,
                                format!(
                                    "{}: {s} reverses a dependence of this access on the write at loop level {level} (for some parameter values)",
                                    self.decl
                                ),
                            ));
                        }
                    }
                }
            }
            Ok(())
        }

        fn execute(
            &self,
            params: &BTreeMap<String, i64>,
            order: &[Vec<i64>],
        ) -> DetHashMap<String, i64> {
            let mut mem: DetHashMap<String, i64> = det_map();
            let get = |mem: &DetHashMap<String, i64>, c: &str| -> i64 {
                if let Some(&v) = mem.get(c) {
                    return v;
                }
                let mut h = 7i64;
                for ch in c.chars() {
                    h = h.wrapping_mul(31).wrapping_add(ch as i64);
                }
                h % 97
            };
            for p in order {
                let mut v = 0i64;
                for r in &self.reads {
                    let c = self.cell(r, params, p);
                    v = v.wrapping_mul(3).wrapping_add(get(&mem, &c));
                }
                mem.insert(self.cell(&self.write, params, p), v.wrapping_add(1));
            }
            mem
        }

        fn order(&self, s: Schedule, params: &BTreeMap<String, i64>) -> Vec<Vec<i64>> {
            let pts = self.points(params);
            let mut timed: Vec<(Vec<i64>, Vec<i64>)> = pts
                .into_iter()
                .map(|p| {
                    let t = self.time(s, params, &p);
                    (t, p)
                })
                .collect();
            timed.sort_by(|a, b| a.0.cmp(&b.0));
            timed.into_iter().map(|(_, p)| p).collect()
        }

        fn validate(&self, s: Schedule) -> Result<(), String> {
            let params = self.validation();
            let want = self.execute(&params, &self.points(&params));
            let got = self.execute(&params, &self.order(s, &params));
            if want.len() != got.len() {
                return Err(format!("poly: {}: {s} changes the cells written", self.decl));
            }
            for (c, v) in want {
                if got.get(&c).copied() != Some(v) {
                    return Err(format!("poly: {}: {s} changes cell {c}", self.decl));
                }
            }
            Ok(())
        }

        fn stride_cost(&self, s: Schedule) -> i64 {
            let inner = if self.loops.len() == 2 && s.kind == ScheduleKind::Interchange {
                &self.loops[0].var
            } else {
                &self.loops.last().unwrap().var
            };
            let mut cost = 0i64;
            for a in std::iter::once(&self.write).chain(self.reads.iter()) {
                if let Some(last) = a.index.last() {
                    cost += last.coef.get(inner).copied().unwrap_or(0).abs();
                }
            }
            cost
        }

        fn generatable(&self, s: Schedule) -> Result<(), CoreDiagnostic> {
            if !matches!(s.kind, ScheduleKind::Interchange | ScheduleKind::Tile) {
                return Ok(());
            }
            let l = &self.loops[1];
            if l.lo.uses(&self.loops[0].var) || l.hi.uses(&self.loops[0].var) {
                let word = if s.kind == ScheduleKind::Interchange {
                    "interchange"
                } else {
                    "tile"
                };
                return Err(diagnostic(
                    DIAG,
                    l.span,
                    format!(
                        "{}: the bounds of loop {} depend on {}: only rectangular loops are {word}d",
                        self.decl, l.var, self.loops[0].var
                    ),
                ));
            }
            Ok(())
        }

        fn choose(&self) -> Result<Schedule, CoreDiagnostic> {
            if let Some(s) = self.requested {
                self.legal(s)?;
                self.generatable(s)?;
                return Ok(s);
            }
            let mut best = Schedule {
                kind: ScheduleKind::Identity,
                size: 0,
            };
            if self.loops.len() < 2 {
                return Ok(best);
            }
            let s = Schedule {
                kind: ScheduleKind::Interchange,
                size: 0,
            };
            if self.stride_cost(s) < self.stride_cost(best)
                && self.legal(s).is_ok()
                && self.generatable(s).is_ok()
            {
                best = s;
            }
            Ok(best)
        }

        fn code(&self, s: Schedule, v: &DomainView) -> Result<(Vec<Decl>, Option<Term>), CoreDiagnostic> {
            if !matches!(s.kind, ScheduleKind::Interchange | ScheduleKind::Tile) {
                return Ok((Vec::new(), None));
            }
            self.generatable(s)?;
            let c = &self.code;
            let f = &c.levels[0];
            let g = &c.levels[1];
            let fd = &f.decl;
            let gd = &g.decl;
            let span = fd.span;

            let mut taken = det_set();
            taken.insert(fd.params[f.array].name.clone());
            fn collect_binders(t: &Term, out: &mut DetHashSet<String>) {
                for b in &t.binds {
                    out.insert(b.name.clone());
                }
                for a in &t.args {
                    collect_binders(a, out);
                }
            }
            collect_binders(&g.step, &mut taken);

            let mut param: DetHashMap<String, String> = det_map();
            fn alloc_name(
                canon: &str,
                taken: &mut DetHashSet<String>,
                param: &mut DetHashMap<String, String>,
            ) -> String {
                if let Some(p) = param.get(canon) {
                    return p.clone();
                }
                let mut p = canon.to_string();
                let mut k = 1usize;
                while !taken.insert(p.clone()) {
                    p = format!("{canon}_{k}");
                    k += 1;
                }
                param.insert(canon.to_string(), p.clone());
                p
            }
            let iv = self.loops[0].var.clone();
            let jv = self.loops[1].var.clone();
            for sym in &self.params {
                alloc_name(sym, &mut taken, &mut param);
            }
            alloc_name(&iv, &mut taken, &mut param);
            alloc_name(&jv, &mut taken, &mut param);

            let array = &fd.params[f.array];
            let int_t = int_con(span);
            let bool_t = Term {
                kind: TermKind::Con,
                name: "Bool".to_string(),
                span,
                ..Term::default()
            };
            let mk_v = |name: &str, ty: Option<&Term>| Term {
                kind: TermKind::Var,
                name: name.to_string(),
                ty: ty.map(|t| Box::new(t.clone())),
                span,
                ..Term::default()
            };
            let mk_add = |a: Term, b: Term| Term {
                kind: TermKind::Prim,
                name: "+".to_string(),
                args: vec![a, b],
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };
            let mk_min = |a: Term, b: Term| Term {
                kind: TermKind::If,
                args: vec![
                    Term {
                        kind: TermKind::Prim,
                        name: "≤".to_string(),
                        args: vec![a.clone(), b.clone()],
                        ty: Some(Box::new(bool_t.clone())),
                        span,
                        ..Term::default()
                    },
                    a,
                    b,
                ],
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Term::default()
            };

            fn subst(t: &Term, m: &DetHashMap<String, Term>) -> Term {
                if t.kind == TermKind::Var
                    && let Some(r) = m.get(&t.name)
                {
                    return r.clone();
                }
                let mut c = t.clone();
                c.id = NodeId::default();
                let mut inner = m.clone();
                if t.kind == TermKind::Let {
                    for b in &t.binds {
                        inner.remove(&b.name);
                    }
                }
                for (i, a) in c.args.iter_mut().enumerate() {
                    if t.kind == TermKind::Let && i > 0 {
                        *a = subst(a, &inner);
                    } else {
                        *a = subst(a, m);
                    }
                }
                c
            }

            let fmap = |index: &str, param: &DetHashMap<String, String>| -> DetHashMap<String, Term> {
                let mut m = det_map();
                m.insert(array.name.clone(), mk_v(&array.name, array.ty.as_deref()));
                for (i, p) in fd.params.iter().enumerate() {
                    if i == f.array {
                        continue;
                    } else if i == f.index && !index.is_empty() {
                        m.insert(p.name.clone(), mk_v(&param[index], Some(&int_t)));
                    } else {
                        m.insert(p.name.clone(), mk_v(&param[&c.symbol[&p.name]], Some(&int_t)));
                    }
                }
                m
            };
            let gmap = |with_i: bool, param: &DetHashMap<String, String>| -> DetHashMap<String, Term> {
                let fm = fmap(if with_i { &iv } else { "" }, param);
                let args = &f.step.args[1..];
                let mut m = det_map();
                m.insert(
                    gd.params[g.array].name.clone(),
                    mk_v(&array.name, array.ty.as_deref()),
                );
                for (i, p) in gd.params.iter().enumerate() {
                    if i == g.array {
                        continue;
                    } else if i == g.index {
                        m.insert(p.name.clone(), mk_v(&param[&jv], Some(&int_t)));
                    } else {
                        m.insert(p.name.clone(), subst(&args[i], &fm));
                    }
                }
                m
            };

            let lo0 = mk_v(&param[&c.symbol[&fd.params[f.index].name]], Some(&int_t));
            let hi0 = subst(&f.hi, &fmap("", &param));
            let lo1 = subst(&f.step.args[1 + g.index], &fmap("", &param));
            let hi1 = subst(&g.hi, &gmap(false, &param));
            let body = subst(&g.step, &gmap(true, &param));

            struct NewLoop {
                v: String,
                lo: Term,
                hi: Term,
                step: i64,
            }

            let (loops, entry_lo, entry_hi) = match s.kind {
                ScheduleKind::Interchange => {
                    let mut own = det_map();
                    for (i, p) in gd.params.iter().enumerate() {
                        if i != g.array {
                            own.insert(p.name.clone(), f.step.args[1 + i].clone());
                        }
                    }
                    let e_lo = subst(&f.step.args[1 + g.index], &det_map());
                    let e_hi = subst(&g.hi, &own);
                    (
                        vec![
                            NewLoop { v: jv.clone(), lo: lo1, hi: hi1, step: 1 },
                            NewLoop { v: iv.clone(), lo: lo0, hi: hi0, step: 1 },
                        ],
                        e_lo,
                        e_hi,
                    )
                }
                ScheduleKind::Tile => {
                    let mut canon = det_set();
                    canon.insert(iv.clone());
                    canon.insert(jv.clone());
                    for sym in &self.params {
                        canon.insert(sym.clone());
                    }
                    let (mut ti, mut tj) = (format!("t{iv}"), format!("t{jv}"));
                    let mut k = 1usize;
                    while canon.contains(&ti) || canon.contains(&tj) {
                        ti = format!("t{iv}{k}");
                        tj = format!("t{jv}{k}");
                        k += 1;
                    }
                    alloc_name(&ti, &mut taken, &mut param);
                    alloc_name(&tj, &mut taken, &mut param);
                    let e_lo = mk_v(&fd.params[f.index].name, fd.params[f.index].ty.as_deref());
                    let e_hi = subst(&f.hi, &det_map());
                    let vi = mk_v(&param[&ti], Some(&int_t));
                    let vj = mk_v(&param[&tj], Some(&int_t));
                    (
                        vec![
                            NewLoop { v: ti, lo: lo0, hi: hi0.clone(), step: s.size },
                            NewLoop { v: tj, lo: lo1, hi: hi1.clone(), step: s.size },
                            NewLoop {
                                v: iv.clone(),
                                lo: vi.clone(),
                                hi: mk_min(mk_add(vi, int_lit(s.size, span)), hi0),
                                step: 1,
                            },
                            NewLoop {
                                v: jv.clone(),
                                lo: vj.clone(),
                                hi: mk_min(mk_add(vj, int_lit(s.size, span)), hi1),
                                step: 1,
                            },
                        ],
                        e_lo,
                        e_hi,
                    )
                }
                _ => unreachable!(),
            };

            let mut names = Vec::with_capacity(loops.len());
            let mut k = 1usize;
            for _ in 0..loops.len() {
                while v.decl(&format!("{}_poly{k}", fd.name)).is_some() {
                    k += 1;
                }
                names.push(format!("{}_poly{k}", fd.name));
                k += 1;
            }

            let mut bound = "hi".to_string();
            let mut bk = 1usize;
            while !taken.insert(bound.clone()) {
                bound = format!("hi_{bk}");
                bk += 1;
            }
            let mk_param = |name: &str| Binding {
                name: name.to_string(),
                mult: Mult::Unrestricted,
                ty: Some(Box::new(int_t.clone())),
                span,
                ..Binding::default()
            };

            let mut decls: Vec<Decl> = Vec::with_capacity(loops.len());
            for (i, l) in loops.iter().enumerate() {
                let mut ps = vec![Binding {
                    name: array.name.clone(),
                    mult: array.mult,
                    ty: array.ty.clone(),
                    span,
                    ..Binding::default()
                }];
                ps.push(mk_param(&param[&l.v]));
                ps.push(mk_param(&bound));
                for sym in &self.params {
                    ps.push(mk_param(&param[sym]));
                }
                for outer_l in &loops[..i] {
                    ps.push(mk_param(&param[&outer_l.v]));
                }
                decls.push(Decl {
                    kind: "fn".to_string(),
                    name: names[i].clone(),
                    modifiers: vec!["total".to_string()],
                    params: ps,
                    result: array.ty.clone(),
                    effect: fd.effect.clone(),
                    span,
                    ..Decl::default()
                });
            }

            let call_loop = |decls: &[Decl], i: usize, a: Term, start: Term, hi: Term| -> Term {
                let d = &decls[i];
                let mut args = vec![fn_ref(d, span), a, start, hi];
                for p in &d.params[3..] {
                    args.push(mk_v(&p.name, p.ty.as_deref()));
                }
                Term {
                    kind: TermKind::App,
                    args,
                    ty: array.ty.clone(),
                    span,
                    ..Term::default()
                }
            };

            for i in (0..loops.len()).rev() {
                let l = &loops[i];
                let a = mk_v(&array.name, array.ty.as_deref());
                let inner = if i + 1 < loops.len() {
                    call_loop(&decls, i + 1, a, loops[i + 1].lo.clone(), loops[i + 1].hi.clone())
                } else {
                    body.clone()
                };
                let me = mk_v(&param[&l.v], Some(&int_t));
                let hi = mk_v(&bound, Some(&int_t));
                let next = call_loop(&decls, i, inner, mk_add(me.clone(), int_lit(l.step, span)), hi.clone());
                let exit = Term {
                    kind: TermKind::Prim,
                    name: "≤".to_string(),
                    args: vec![hi, me],
                    ty: Some(Box::new(bool_t.clone())),
                    span,
                    ..Term::default()
                };
                decls[i].body = Some(Box::new(Term {
                    kind: TermKind::If,
                    args: vec![exit, mk_v(&array.name, array.ty.as_deref()), next],
                    ty: array.ty.clone(),
                    span,
                    ..Term::default()
                }));
            }

            let mut by_symbol: DetHashMap<&str, &Binding> = det_map();
            for p in &fd.params {
                if let Some(sym) = c.symbol.get(&p.name) {
                    by_symbol.insert(sym.as_str(), p);
                }
            }
            let mut args = vec![
                fn_ref(&decls[0], span),
                mk_v(&array.name, array.ty.as_deref()),
                entry_lo,
                entry_hi,
            ];
            for sym in &self.params {
                let p = by_symbol[sym.as_str()];
                args.push(mk_v(&p.name, p.ty.as_deref()));
            }
            let new_body = Term {
                kind: TermKind::App,
                args,
                ty: array.ty.clone(),
                span,
                ..Term::default()
            };
            Ok((decls, Some(new_body)))
        }
    }

    fn pass_poly_lift(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let nests = extract_nests(v)?;
        if nests.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(nests.len());
        for n in &nests {
            let loops: Vec<JsonValue> = n
                .loops
                .iter()
                .map(|l| {
                    json!({
                        "var": l.var,
                        "lo": l.lo.to_string(),
                        "hi": l.hi.to_string(),
                        "function": l.fn_name
                    })
                })
                .collect();
            rec.push(json!({
                "decl": n.decl,
                "result": {
                    "loops": loops,
                    "params": n.params,
                    "sample": n.sample,
                    "domain_points": n.size(&n.sample),
                    "dependences": n.dependences()
                }
            }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_poly_schedule(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let nests = extract_nests(v)?;
        if nests.is_empty() {
            return Ok(None);
        }
        let mut rec = Vec::with_capacity(nests.len());
        let candidates = [
            Schedule { kind: ScheduleKind::Identity, size: 0 },
            Schedule { kind: ScheduleKind::Interchange, size: 0 },
            Schedule { kind: ScheduleKind::Skew, size: 0 },
            Schedule { kind: ScheduleKind::Tile, size: 2 },
        ];
        for n in &nests {
            let chosen = n.choose()?;
            let mut legal = serde_json::Map::new();
            for s in candidates {
                legal.insert(s.to_string(), json!(n.legal(s).is_ok()));
            }
            rec.push(json!({
                "decl": n.decl,
                "result": { "schedule": chosen.to_string(), "legal": legal }
            }));
        }
        Ok(Some(outcome_checked(JsonValue::Array(rec))))
    }

    fn pass_poly_extract(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let nests = extract_nests(v)?;
        if nests.is_empty() {
            return Ok(None);
        }
        let mut out = (*v.data).clone();
        let mut rec = Vec::with_capacity(nests.len());
        for n in &nests {
            let s = n.choose()?;
            n.validate(s)?;
            let (decls, body) = n.code(s, v)?;
            let mut names = Vec::new();
            if let Some(new_body) = body {
                if let Some(slot) = out.decls.iter_mut().find(|d| d.name == n.decl) {
                    slot.body = Some(Box::new(new_body));
                }
                for d in &decls {
                    names.push(d.name.clone());
                }
                out.decls.extend(decls);
            }
            rec.push(json!({
                "decl": n.decl,
                "result": { "schedule": s.to_string(), "functions": names }
            }));
        }
        Ok(Some(outcome_transform(JsonValue::Array(rec), out)))
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::poly",
        subject: "@[poly] loop nest",
        effects: None,
        passes: &[
            DomainPassSpec { name: "poly-lift", class: DomainClass::Check, run: pass_poly_lift },
            DomainPassSpec { name: "poly-schedule", class: DomainClass::Check, run: pass_poly_schedule },
            DomainPassSpec { name: "poly-extract", class: DomainClass::Transform, run: pass_poly_extract },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// 8. VERIFIED PROGRAM SYNTHESIS (`synth`)
// ===========================================================================

mod synth_mod {
    use super::*;

    const DIAG: &str = "domain-synth";
    const PROBLEM_TYPE: &str = "std::synth::Problem";
    const HOLE_LO: i64 = -16;
    const HOLE_HI: i64 = 16;
    const MAX_SIZE: usize = 9;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Op {
        Var,
        Lit,
        Add,
        Sub,
        Mul,
        Ite,
        Hole,
        Call,
    }

    #[derive(Clone)]
    struct Expr {
        op: Op,
        n: i64,
        fn_name: String,
        args: Vec<Expr>,
    }

    #[derive(Clone, Copy)]
    struct Component {
        name: &'static str,
        arity: usize,
        eval: fn(&[i64]) -> i64,
    }

    const COMPONENTS: &[Component] = &[
        Component { name: "std::int::maxInt", arity: 2, eval: |a| a[0].max(a[1]) },
        Component { name: "std::int::minInt", arity: 2, eval: |a| a[0].min(a[1]) },
        Component { name: "std::int::abs", arity: 1, eval: |a| a[0].abs() },
    ];

    fn lookup_component(name: &str) -> Option<&'static Component> {
        COMPONENTS.iter().find(|c| c.name == name)
    }

    impl Display for Expr {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self.op {
                Op::Var => write!(f, "x{}", self.n),
                Op::Lit => {
                    if self.n < 0 {
                        write!(f, "({})", self.n)
                    } else {
                        write!(f, "{}", self.n)
                    }
                }
                Op::Add => write!(f, "({} + {})", self.args[0], self.args[1]),
                Op::Sub => write!(f, "({} - {})", self.args[0], self.args[1]),
                Op::Mul => write!(f, "({} * {})", self.args[0], self.args[1]),
                Op::Ite => write!(
                    f,
                    "(if {} < {} then {} else {})",
                    self.args[0], self.args[1], self.args[2], self.args[3]
                ),
                Op::Hole => write!(f, "?{}", self.n),
                Op::Call => {
                    write!(f, "({}", self.fn_name)?;
                    for a in &self.args {
                        write!(f, " {a}")?;
                    }
                    f.write_str(")")
                }
            }
        }
    }

    impl Expr {
        fn holes(&self) -> usize {
            let mut n = if self.op == Op::Hole {
                (self.n + 1).max(0) as usize
            } else {
                0
            };
            for a in &self.args {
                n = n.max(a.holes());
            }
            n
        }

        fn eval(&self, xs: &[i64], holes: &[i64]) -> Option<i64> {
            match self.op {
                Op::Var => xs.get(self.n as usize).copied(),
                Op::Lit => Some(self.n),
                Op::Hole => holes.get(self.n as usize).copied(),
                _ => {
                    let mut vals = Vec::with_capacity(self.args.len());
                    for a in &self.args {
                        vals.push(a.eval(xs, holes)?);
                    }
                    match self.op {
                        Op::Add => vals[0].checked_add(vals[1]),
                        Op::Sub => vals[0].checked_sub(vals[1]),
                        Op::Mul => vals[0].checked_mul(vals[1]),
                        Op::Ite => Some(if vals[0] < vals[1] { vals[2] } else { vals[3] }),
                        Op::Call => {
                            let c = lookup_component(&self.fn_name)?;
                            if c.name == "std::int::abs" && vals[0] == i64::MIN {
                                return None;
                            }
                            Some((c.eval)(&vals))
                        }
                        _ => None,
                    }
                }
            }
        }

        fn fill(&self, holes: &[i64]) -> Self {
            if self.op == Op::Hole {
                return Self {
                    op: Op::Lit,
                    n: holes[self.n as usize],
                    fn_name: String::new(),
                    args: Vec::new(),
                };
            }
            Self {
                op: self.op,
                n: self.n,
                fn_name: self.fn_name.clone(),
                args: self.args.iter().map(|a| a.fill(holes)).collect(),
            }
        }
    }

    #[derive(Clone)]
    struct Example {
        inputs: Vec<i64>,
        output: i64,
    }

    #[derive(Default)]
    struct SynthGrammar {
        add: bool,
        sub: bool,
        mul: bool,
        ite: bool,
        consts: Vec<i64>,
    }

    struct Candidate {
        expr: Expr,
        span: Span,
    }

    struct Problem {
        decl_name: String,
        span: Span,
        name: String,
        arity: usize,
        grammar: SynthGrammar,
        examples: Vec<Example>,
        feedback: Vec<Example>,
        sketch: Option<Expr>,
        candidates: Vec<Candidate>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SynthKind {
        Sketch,
        Components,
        Enumeration,
    }

    fn valid_name(s: &str) -> bool {
        let Some(first) = s.bytes().next() else {
            return false;
        };
        if !(first == b'_' || first.is_ascii_lowercase()) {
            return false;
        }
        s.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric())
    }

    fn read_expr(r: ValueReader<'_>, v: &Value, at: Span) -> Result<Expr, CoreDiagnostic> {
        let c = v.ctor_base();
        match c {
            "X" | "Lit" | "Hole" if v.fields.len() == 1 => {
                let n = r.int(&v.fields[0], at, &format!("{c} argument"))?;
                let op = match c {
                    "X" => Op::Var,
                    "Lit" => Op::Lit,
                    _ => Op::Hole,
                };
                Ok(Expr {
                    op,
                    n,
                    fn_name: String::new(),
                    args: Vec::new(),
                })
            }
            "Add" | "Sub" | "Mul" | "IteLt" => {
                let op = match c {
                    "Add" => Op::Add,
                    "Sub" => Op::Sub,
                    "Mul" => Op::Mul,
                    _ => Op::Ite,
                };
                let mut args = Vec::with_capacity(v.fields.len());
                for f in &v.fields {
                    args.push(read_expr(r, f, at)?);
                }
                Ok(Expr {
                    op,
                    n: 0,
                    fn_name: String::new(),
                    args,
                })
            }
            _ => Err(diagnostic(
                DIAG,
                v.span_or(at),
                format!("{v} is not a constant std::synth expression"),
            )),
        }
    }

    fn extract_problems(v: &DomainView) -> Result<Vec<Problem>, CoreDiagnostic> {
        let r = ValueReader::new(v, DIAG);
        let mut out = Vec::new();
        for g in v.globals_of_type(PROBLEM_TYPE) {
            if !g.constant {
                return Err(diagnostic(
                    DIAG,
                    g.decl.span,
                    format!("{}: a synthesis problem must be a constant", g.decl.name),
                ));
            }
            let at = g.decl.span;
            let name = r.str_field(&g.value, "name", at)?;
            if !valid_name(&name) {
                return Err(diagnostic(
                    DIAG,
                    at,
                    format!("{}: {name:?} is not a function name", g.decl.name),
                ));
            }
            let arity = r.int_field(&g.value, "arity", at)?;
            if !(1..=6).contains(&arity) {
                return Err(diagnostic(
                    DIAG,
                    at,
                    format!("{}: arity {arity} is outside 1…6", g.decl.name),
                ));
            }
            let arity = arity as usize;
            let mut grammar = SynthGrammar::default();
            let gv = r.field(&g.value, "grammar", at)?;
            for pr in r.list(&gv, at, "grammar")? {
                match pr.ctor_base() {
                    "PAdd" => grammar.add = true,
                    "PSub" => grammar.sub = true,
                    "PMul" => grammar.mul = true,
                    "PIte" => grammar.ite = true,
                    "PConst" if !pr.fields.is_empty() => {
                        grammar.consts.push(r.int(&pr.fields[0], at, "constant")?);
                    }
                    _ => {}
                }
            }
            let mut examples = Vec::new();
            let mut feedback = Vec::new();
            for fname in ["examples", "feedback"] {
                let ev = r.field(&g.value, fname, at)?;
                for x in r.list(&ev, at, fname)? {
                    let inv = r.field(x, "inputs", at)?;
                    let ins = r.ints(&inv, at, "inputs")?;
                    if ins.len() != arity {
                        return Err(diagnostic(
                            DIAG,
                            x.span_or(at),
                            format!(
                                "{}: an example has {} inputs, the function takes {arity}",
                                g.decl.name,
                                ins.len()
                            ),
                        ));
                    }
                    let output = r.int_field(x, "output", at)?;
                    let ex = Example {
                        inputs: ins,
                        output,
                    };
                    if fname == "examples" {
                        examples.push(ex);
                    } else {
                        feedback.push(ex);
                    }
                }
            }
            let sv = r.field(&g.value, "sketch", at)?;
            let sketch = if sv.ctor_base() == "Some" && !sv.fields.is_empty() {
                Some(read_expr(r, &sv.fields[0], at)?)
            } else {
                None
            };
            let cv = r.field(&g.value, "candidates", at)?;
            let mut candidates = Vec::new();
            for c in r.list(&cv, at, "candidates")? {
                let e = read_expr(r, c, at)?;
                if e.holes() > 0 {
                    return Err(diagnostic(
                        DIAG,
                        c.span_or(at),
                        format!("{}: candidate {e} has holes", g.decl.name),
                    ));
                }
                candidates.push(Candidate {
                    expr: e,
                    span: c.span_or(at),
                });
            }
            out.push(Problem {
                decl_name: g.decl.name.clone(),
                span: at,
                name,
                arity,
                grammar,
                examples,
                feedback,
                sketch,
                candidates,
            });
        }
        Ok(out)
    }

    fn fmt_lit(x: i64) -> String {
        if x < 0 {
            format!("({x})")
        } else {
            x.to_string()
        }
    }

    fn counterexample<'a>(e: &Expr, exs: &'a [Example]) -> Option<&'a Example> {
        exs.iter()
            .find(|ex| e.eval(&ex.inputs, &[]) != Some(ex.output))
    }

    fn is_int_refine(mut t: Option<&Term>) -> bool {
        while let Some(cur) = t
            && cur.kind == TermKind::Refine
            && !cur.args.is_empty()
        {
            t = Some(&cur.args[0]);
        }
        t.is_some_and(|t| t.kind == TermKind::Con && t.name == "Int")
    }

    impl Problem {
        fn spec(&self) -> Vec<Example> {
            let mut out = self.examples.clone();
            out.extend(self.feedback.iter().cloned());
            out
        }

        fn refinement(&self, ex: &Example) -> String {
            let mut parts = vec![self.name.clone()];
            for &x in &ex.inputs {
                parts.push(fmt_lit(x));
            }
            format!("{} = {}", parts.join(" "), fmt_lit(ex.output))
        }

        fn source(&self, e: &Expr) -> String {
            let params: Vec<String> = (0..self.arity).map(|i| format!("(x{i} : Int)")).collect();
            let mut b = format!(
                "module generated::synth_{} where\n  @[open] import std::int\n\n  total fn {} {} : Int = {e}\n\n",
                self.name,
                self.name,
                params.join(" ")
            );
            for (i, ex) in self.spec().iter().enumerate() {
                b.push_str(&format!(
                    "  theorem {}_example{} : {} := by {{ simp }}\n",
                    self.name,
                    i + 1,
                    self.refinement(ex)
                ));
            }
            b
        }

        fn check_grammar(&self) -> Result<(), CoreDiagnostic> {
            let check = |e: &Expr, at: Span, what: &str| -> Result<(), CoreDiagnostic> {
                fn walk(p: &Problem, e: &Expr, bad: &mut String) {
                    match e.op {
                        Op::Var => {
                            if e.n < 0 || e.n as usize >= p.arity {
                                *bad = format!("parameter X {} (the function takes {})", e.n, p.arity);
                            }
                        }
                        Op::Lit => {
                            if !p.grammar.consts.contains(&e.n) {
                                *bad = format!("constant {}", e.n);
                            }
                        }
                        Op::Add => {
                            if !p.grammar.add {
                                *bad = "addition".to_string();
                            }
                        }
                        Op::Sub => {
                            if !p.grammar.sub {
                                *bad = "subtraction".to_string();
                            }
                        }
                        Op::Mul => {
                            if !p.grammar.mul {
                                *bad = "multiplication".to_string();
                            }
                        }
                        Op::Ite => {
                            if !p.grammar.ite {
                                *bad = "a conditional".to_string();
                            }
                        }
                        Op::Hole | Op::Call => {}
                    }
                    for a in &e.args {
                        walk(p, a, bad);
                    }
                }
                let mut bad = String::new();
                walk(self, e, &mut bad);
                if !bad.is_empty() {
                    return Err(diagnostic(
                        DIAG,
                        at,
                        format!(
                            "{}: {what} {e} uses {bad}, which the grammar of {} does not produce",
                            self.decl_name, self.name
                        ),
                    ));
                }
                Ok(())
            };
            if let Some(sk) = &self.sketch {
                check(sk, self.span, "the sketch")?;
            }
            for c in &self.candidates {
                check(&c.expr, c.span, "candidate")?;
            }
            Ok(())
        }

        fn solve_holes(&self, sketch: &Expr) -> Result<(Expr, Vec<i64>), String> {
            let spec = self.spec();
            if spec.is_empty() {
                return Err(format!("synth: {}: no examples constrain the sketch", self.decl_name));
            }
            let n = sketch.holes();
            let mut work = vec![spec[0].clone()];
            let mut vals = vec![0i64; n];
            fn search(
                sketch: &Expr,
                work: &[Example],
                i: usize,
                n: usize,
                vals: &mut [i64],
            ) -> bool {
                if i == n {
                    return work
                        .iter()
                        .all(|ex| sketch.eval(&ex.inputs, vals) == Some(ex.output));
                }
                for v in HOLE_LO..=HOLE_HI {
                    vals[i] = v;
                    if search(sketch, work, i + 1, n, vals) {
                        return true;
                    }
                }
                false
            }
            loop {
                if !search(sketch, &work, 0, n, &mut vals) {
                    return Err(format!(
                        "synth: {}: no hole values in [{HOLE_LO}, {HOLE_HI}] meet the examples",
                        self.decl_name
                    ));
                }
                let filled = sketch.fill(&vals);
                if let Some(cex) = counterexample(&filled, &spec) {
                    work.push(cex.clone());
                } else {
                    return Ok((filled, vals));
                }
            }
        }

        fn enumerate(&self, max_size: usize, comps: &[Component]) -> Result<Expr, String> {
            let spec = self.spec();
            if spec.is_empty() {
                return Err(format!("synth: {}: no examples", self.decl_name));
            }
            let want: Vec<i64> = spec.iter().map(|ex| ex.output).collect();
            let mut seen: DetHashSet<Vec<i64>> = det_set();
            let mut by_size: Vec<Vec<Expr>> = vec![Vec::new(); max_size + 1];

            fn try_add(
                spec: &[Example],
                want: &[i64],
                seen: &mut DetHashSet<Vec<i64>>,
                by_size: &mut [Vec<Expr>],
                size: usize,
                e: Expr,
            ) -> Option<Expr> {
                let mut vec = Vec::with_capacity(spec.len());
                for ex in spec {
                    vec.push(e.eval(&ex.inputs, &[])?);
                }
                if !seen.insert(vec.clone()) {
                    return None;
                }
                if vec == want {
                    return Some(e);
                }
                by_size[size].push(e);
                None
            }

            for i in 0..self.arity {
                if let Some(r) = try_add(
                    &spec,
                    &want,
                    &mut seen,
                    &mut by_size,
                    1,
                    Expr {
                        op: Op::Var,
                        n: i as i64,
                        fn_name: String::new(),
                        args: Vec::new(),
                    },
                ) {
                    return Ok(r);
                }
            }
            for &c in &self.grammar.consts {
                if let Some(r) = try_add(
                    &spec,
                    &want,
                    &mut seen,
                    &mut by_size,
                    1,
                    Expr {
                        op: Op::Lit,
                        n: c,
                        fn_name: String::new(),
                        args: Vec::new(),
                    },
                ) {
                    return Ok(r);
                }
            }
            let mut bins = Vec::new();
            if self.grammar.add {
                bins.push(Op::Add);
            }
            if self.grammar.sub {
                bins.push(Op::Sub);
            }
            if self.grammar.mul {
                bins.push(Op::Mul);
            }
            for size in 2..=max_size {
                for c in comps {
                    match c.arity {
                        1 => {
                            let prev = by_size[size - 1].clone();
                            for a in prev {
                                if let Some(r) = try_add(
                                    &spec,
                                    &want,
                                    &mut seen,
                                    &mut by_size,
                                    size,
                                    Expr {
                                        op: Op::Call,
                                        n: 0,
                                        fn_name: c.name.to_string(),
                                        args: vec![a],
                                    },
                                ) {
                                    return Ok(r);
                                }
                            }
                        }
                        2 if size >= 3 => {
                            for ls in 1..=(size - 2) {
                                let lefts = by_size[ls].clone();
                                let rights = by_size[size - 1 - ls].clone();
                                for a in &lefts {
                                    for b in &rights {
                                        if let Some(r) = try_add(
                                            &spec,
                                            &want,
                                            &mut seen,
                                            &mut by_size,
                                            size,
                                            Expr {
                                                op: Op::Call,
                                                n: 0,
                                                fn_name: c.name.to_string(),
                                                args: vec![a.clone(), b.clone()],
                                            },
                                        ) {
                                            return Ok(r);
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if size >= 3 {
                    for &op in &bins {
                        for ls in 1..=(size - 2) {
                            let lefts = by_size[ls].clone();
                            let rights = by_size[size - 1 - ls].clone();
                            for a in &lefts {
                                for b in &rights {
                                    if let Some(r) = try_add(
                                        &spec,
                                        &want,
                                        &mut seen,
                                        &mut by_size,
                                        size,
                                        Expr {
                                            op,
                                            n: 0,
                                            fn_name: String::new(),
                                            args: vec![a.clone(), b.clone()],
                                        },
                                    ) {
                                        return Ok(r);
                                    }
                                }
                            }
                        }
                    }
                }
                if !self.grammar.ite || size < 5 {
                    continue;
                }
                for s0 in 1..=(size - 4) {
                    for s1 in 1..=(size - 3 - s0) {
                        for s2 in 1..=(size - 2 - s0 - s1) {
                            let s3 = size - 1 - s0 - s1 - s2;
                            let a_list = by_size[s0].clone();
                            let b_list = by_size[s1].clone();
                            let c_list = by_size[s2].clone();
                            let d_list = by_size[s3].clone();
                            for a in &a_list {
                                for b in &b_list {
                                    for c in &c_list {
                                        for d in &d_list {
                                            if let Some(r) = try_add(
                                                &spec,
                                                &want,
                                                &mut seen,
                                                &mut by_size,
                                                size,
                                                Expr {
                                                    op: Op::Ite,
                                                    n: 0,
                                                    fn_name: String::new(),
                                                    args: vec![
                                                        a.clone(),
                                                        b.clone(),
                                                        c.clone(),
                                                        d.clone(),
                                                    ],
                                                },
                                            ) {
                                                return Ok(r);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(format!(
                "synth: {}: no term of size ≤ {max_size} meets the examples",
                self.decl_name
            ))
        }

        fn kind(&self) -> SynthKind {
            if self.sketch.is_some() {
                SynthKind::Sketch
            } else if self.enumerate(MAX_SIZE, &[]).is_err() {
                SynthKind::Components
            } else {
                SynthKind::Enumeration
            }
        }

        fn synthesize(&self) -> Result<Expr, String> {
            match self.kind() {
                SynthKind::Sketch => self.solve_holes(self.sketch.as_ref().unwrap()).map(|(e, _)| e),
                SynthKind::Components => self.enumerate(MAX_SIZE, COMPONENTS),
                SynthKind::Enumeration => self.enumerate(MAX_SIZE, &[]),
            }
        }

        fn splice_into(&self, md: &mut ModuleData, e: &Expr) -> Result<Vec<String>, CoreDiagnostic> {
            let gen_mod = splice::elaborate(&self.source(e)).map_err(|err| {
                diagnostic(
                    DIAG,
                    self.span,
                    format!(
                        "{}: the synthesized {} = {e} is not admitted: {err}",
                        self.decl_name, self.name
                    ),
                )
            })?;
            splice::add(md, gen_mod, self.span)
        }

        fn verify_definition(&self, v: &DomainView) -> Result<JsonValue, CoreDiagnostic> {
            let Some(d) = v.decl(&self.name) else {
                let e = self
                    .synthesize()
                    .map_err(|err| diagnostic(DIAG, self.span, err))?;
                return Ok(json!({
                    "term": e.to_string(),
                    "examples": self.spec().len() as u64,
                    "defined": false
                }));
            };
            if d.kind != "fn" || d.params.len() != self.arity || !is_int_refine(d.result.as_deref())
            {
                return Err(diagnostic(
                    DIAG,
                    d.span,
                    format!(
                        "{} is not a function of {} Int parameters returning Int, as {} requires",
                        self.name, self.arity, self.decl_name
                    ),
                ));
            }
            for b in &d.params {
                if !is_int_refine(b.ty.as_deref()) {
                    return Err(diagnostic(
                        DIAG,
                        d.span,
                        format!(
                            "{}: parameter {} is not an Int, as {} requires",
                            self.name, b.name, self.decl_name
                        ),
                    ));
                }
            }
            let mut ev = v.evaluator();
            let spec = self.spec();
            for ex in &spec {
                let mut env = det_map();
                let mut args = vec![Term {
                    kind: TermKind::Var,
                    name: self.name.clone(),
                    ty: d.result.clone(),
                    ..Term::default()
                }];
                for (i, &x) in ex.inputs.iter().enumerate() {
                    let pname = format!("in%{i}");
                    env.insert(pname.clone(), Value::int(x, Span::ZERO));
                    args.push(Term {
                        kind: TermKind::Var,
                        name: pname,
                        ..Term::default()
                    });
                }
                let app = Term {
                    kind: TermKind::App,
                    args,
                    ..Term::default()
                };
                let Some(got) = ev.eval(&app, &env) else {
                    return Err(diagnostic(
                        DIAG,
                        self.span,
                        format!(
                            "{}: {} does not evaluate on the example's inputs",
                            self.decl_name, self.name
                        ),
                    ));
                };
                if !matches!(got.kind, ValueKind::Int | ValueKind::Nat) {
                    return Err(diagnostic(
                        DIAG,
                        self.span,
                        format!(
                            "{}: {} does not evaluate on the example's inputs",
                            self.decl_name, self.name
                        ),
                    ));
                }
                if got.int != ex.output {
                    return Err(diagnostic(
                        DIAG,
                        self.span,
                        format!(
                            "{}: {} gives {}, the example requires {}",
                            self.decl_name,
                            self.name,
                            got.int,
                            self.refinement(ex)
                        ),
                    ));
                }
            }
            Ok(json!({
                "function": self.name,
                "examples": spec.len() as u64,
                "defined": true
            }))
        }
    }

    fn each_problem(
        v: &DomainView,
        report: bool,
        f: impl Fn(&Problem) -> Result<JsonValue, CoreDiagnostic>,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_problems(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut fields = BTreeMap::new();
        for p in &ps {
            fields.insert(p.decl_name.clone(), f(p)?);
        }
        if report {
            Ok(Some(outcome_report(json!(fields), fields)))
        } else {
            Ok(Some(outcome_checked(json!(fields))))
        }
    }

    fn synthesize_kind(v: &DomainView, k: SynthKind) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_problems(v)?;
        let mut md = (*v.data).clone();
        let mut rec = serde_json::Map::new();
        for p in &ps {
            if v.decl(&p.name).is_some() || p.kind() != k {
                continue;
            }
            p.check_grammar()?;
            let e = p
                .synthesize()
                .map_err(|err| diagnostic(DIAG, p.span, err))?;
            let names = p.splice_into(&mut md, &e)?;
            rec.insert(
                p.decl_name.clone(),
                json!({ "function": p.name, "body": e.to_string(), "declarations": names }),
            );
        }
        if rec.is_empty() {
            return Ok(None);
        }
        Ok(Some(outcome_transform(JsonValue::Object(rec), md)))
    }

    fn pass_example_refine_elab(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_problem(v, true, |p| {
            let rs: Vec<String> = p.examples.iter().map(|ex| p.refinement(ex)).collect();
            Ok(json!(rs))
        })
    }

    fn pass_interactive_intent_refine(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        each_problem(v, true, |p| {
            let rs: Vec<String> = p.feedback.iter().map(|ex| p.refinement(ex)).collect();
            Ok(json!(rs))
        })
    }

    fn pass_sygu_grammar_check(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        each_problem(v, false, |p| {
            p.check_grammar()?;
            Ok(json!({
                "arity": p.arity as u64,
                "sketch": p.sketch.is_some(),
                "candidates": p.candidates.len() as u64
            }))
        })
    }

    fn pass_hole_constraint_solve(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        synthesize_kind(v, SynthKind::Sketch)
    }

    fn pass_component_sketch_synth(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        synthesize_kind(v, SynthKind::Components)
    }

    fn pass_live_bidir_synth(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        synthesize_kind(v, SynthKind::Enumeration)
    }

    fn pass_type_example_verify(v: &DomainView) -> Result<Option<DomainOutcome>, DomainError> {
        let ps = extract_problems(v)?;
        if ps.is_empty() {
            return Ok(None);
        }
        let mut rec = serde_json::Map::new();
        for p in &ps {
            rec.insert(p.decl_name.clone(), p.verify_definition(v)?);
        }
        Ok(Some(outcome_checked(JsonValue::Object(rec))))
    }

    fn pass_inductive_deductive_verify(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        each_problem(v, true, |p| {
            let spec = p.spec();
            let mut admitted = Vec::new();
            let mut refused = Vec::new();
            for c in &p.candidates {
                if counterexample(&c.expr, &spec).is_none() {
                    admitted.push(c.expr.to_string());
                } else {
                    refused.push(c.expr.to_string());
                }
            }
            Ok(json!({ "admitted": admitted, "refused": refused }))
        })
    }

    fn pass_synthesis_soundness_check(
        v: &DomainView,
    ) -> Result<Option<DomainOutcome>, DomainError> {
        each_problem(v, true, |p| {
            let e = p
                .synthesize()
                .map_err(|err| diagnostic(DIAG, p.span, err))?;
            let code = p.source(&e);
            let spec = p.spec();
            let theorems: Vec<String> = (1..=spec.len())
                .map(|i| format!("{}_example{i}", p.name))
                .collect();
            let refs: Vec<String> = spec.iter().map(|ex| p.refinement(ex)).collect();
            Ok(json!({
                "theorem": format!("every example of {} is a kernel-proved theorem of {}", p.decl_name, p.name),
                "spec": refs,
                "code": e.to_string(),
                "theorems": theorems,
                "digest": Hash::bytes(code.as_bytes()).to_string()
            }))
        })
    }

    pub static TABLE: DomainTable = DomainTable {
        location: "crates/hi-domains/src/domains/data_algo.rs::synth",
        subject: "std::synth problem",
        effects: None,
        passes: &[
            DomainPassSpec { name: "example-refine-elab", class: DomainClass::Report, run: pass_example_refine_elab },
            DomainPassSpec { name: "sygu-grammar-check", class: DomainClass::Check, run: pass_sygu_grammar_check },
            DomainPassSpec { name: "hole-constraint-solve", class: DomainClass::Transform, run: pass_hole_constraint_solve },
            DomainPassSpec { name: "type-example-verify", class: DomainClass::Check, run: pass_type_example_verify },
            DomainPassSpec { name: "live-bidir-synth", class: DomainClass::Transform, run: pass_live_bidir_synth },
            DomainPassSpec { name: "component-sketch-synth", class: DomainClass::Transform, run: pass_component_sketch_synth },
            DomainPassSpec { name: "interactive-intent-refine", class: DomainClass::Report, run: pass_interactive_intent_refine },
            DomainPassSpec { name: "inductive-deductive-verify", class: DomainClass::Report, run: pass_inductive_deductive_verify },
            DomainPassSpec { name: "synthesis-soundness-check", class: DomainClass::Report, run: pass_synthesis_soundness_check },
        ],
        emitters: &[],
    };
}

// ===========================================================================
// Public Table Registration
// ===========================================================================

static TABLES: &[&DomainTable] = &[
    &codec_mod::TABLE,
    &format_mod::TABLE,
    &fusion_mod::TABLE,
    &grammar_mod::TABLE,
    &online_mod::TABLE,
    &pim_mod::TABLE,
    &poly_mod::TABLE,
    &synth_mod::TABLE,
    &table_mod::TABLE,
];

pub fn tables() -> &'static [&'static DomainTable] {
    TABLES
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::{PassContext, PassError, emit_domain, execute_pass, plan_for};
    use std::path::PathBuf;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn run_data_algo_passes(mut m: hi_base::Module) -> Result<hi_base::Module, PassError> {
        let mut mine = det_set();
        for t in tables() {
            for p in t.passes {
                mine.insert(p.name);
            }
        }
        let mut ctx = PassContext::new();
        for step in plan_for(1).steps {
            if !step.enabled || !mine.contains(step.name.as_str()) {
                continue;
            }
            let res = execute_pass(&mut ctx, &step.name, &m)?;
            m = res.outcome.module;
        }
        Ok(m)
    }

    fn line_of(src: &[u8], offset: u32) -> usize {
        let end = (offset as usize).min(src.len());
        1 + src[..end].iter().filter(|&&b| b == b'\n').count()
    }

    fn parse_expect(header: &str) -> (String, usize, String) {
        let code = header
            .split("kernel-code=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_string();
        let line: usize = header
            .split("line=")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        let msg_start = header.find("message=\"").unwrap() + "message=\"".len();
        let rest = &header[msg_start..];
        let mut msg = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(esc) = chars.next() {
                    msg.push(esc);
                }
            } else if c == '"' {
                break;
            } else {
                msg.push(c);
            }
        }
        (code, line, msg)
    }

    #[test]
    fn data_algo_table_inventory() {
        let ts = tables();
        assert_eq!(ts.len(), 9);
        let pass_count: usize = ts.iter().map(|t| t.passes.len()).sum();
        let emit_count: usize = ts.iter().map(|t| t.emitters.len()).sum();
        assert_eq!(pass_count, 90);
        assert_eq!(emit_count, 3);
    }

    #[test]
    fn all_33_data_algo_reject_fixtures() {
        let fixtures = [
            "codec_lossy.hi",
            "codec_unlawful.hi",
            "persist_durable.hi",
            "persist_ghost.hi",
            "persist_rawnode.hi",
            "persist_snapshot.hi",
            "format_example.hi",
            "format_rest.hi",
            "clp_unsat.hi",
            "trs_commute.hi",
            "trs_diverge.hi",
            "crdt_merge.hi",
            "litmus_forbid.hi",
            "grammar_differ.hi",
            "grammar_recognize.hi",
            "grammar_sentence.hi",
            "grammar_unproductive.hi",
            "online_ratio.hi",
            "storage_repair.hi",
            "storage_stripe.hi",
            "prov_forged.hi",
            "prov_unlawful.hi",
            "pim_budget.hi",
            "dataflow_linear.hi",
            "dataflow_progress.hi",
            "metamorphic_violation.hi",
            "sparse_duplicate.hi",
            "poly_interchange.hi",
            "poly_nonaffine.hi",
            "synth_example.hi",
            "synth_grammar.hi",
            "table_key.hi",
            "table_overflow.hi",
        ];
        assert_eq!(fixtures.len(), 33);
        let root = repo_root();
        let mut failures = Vec::new();
        for f in fixtures {
            let path = root.join("testdata/reject").join(f);
            let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {f}: {e}"));
            let first_line = std::str::from_utf8(&src)
                .unwrap()
                .lines()
                .next()
                .unwrap();
            let (want_code, want_line, want_msg) = parse_expect(first_line);
            let m = match hi_core::elaborate(&src, Hash::bytes(&src)) {
                Ok(m) => m,
                Err(e) => {
                    failures.push(format!("{f}: elaborate failed: {e}"));
                    continue;
                }
            };
            match run_data_algo_passes(m) {
                Ok(_) => {
                    failures.push(format!(
                        "{f}: expected rejection ({want_code} line {want_line} {want_msg:?}), but pipeline succeeded"
                    ));
                }
                Err(err) => {
                    let Some(diag) = err.diagnostic() else {
                        failures.push(format!("{f}: expected CoreDiagnostic, got {err}"));
                        continue;
                    };
                    let got_line = line_of(&src, diag.span.lo);
                    if diag.code != want_code
                        || got_line != want_line
                        || !diag.message.contains(&want_msg)
                    {
                        failures.push(format!(
                            "{f}: mismatch!\n  want: code={want_code} line={want_line} msg~={want_msg:?}\n  got:  code={} line={got_line} msg={:?}",
                            diag.code, diag.message
                        ));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "reject fixture failures ({}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn positive_data_algo_fixtures_pass() {
        let fixtures = [
            "polyhedral.hi",
            "columns.hi",
            "systems_format.hi",
            "pipeline.hi",
            "expr_grammar.hi",
            "services.hi",
            "services_table.hi",
            "synth.hi",
            "matrix_kernels.hi",
            "kernels.hi",
            "appliance.hi",
            "answer.hi",
        ];
        let root = repo_root();
        let mut failures = Vec::new();
        for f in fixtures {
            let path = root.join("testdata").join(f);
            let src = std::fs::read(&path).unwrap_or_else(|e| panic!("read {f}: {e}"));
            let m = match hi_core::elaborate(&src, Hash::bytes(&src)) {
                Ok(m) => m,
                Err(e) => {
                    failures.push(format!("{f}: elaborate failed: {e}"));
                    continue;
                }
            };
            if let Err(err) = run_data_algo_passes(m.clone()) {
                failures.push(format!("{f}: pipeline failed: {err}"));
            }
            let emit_name = match f {
                "expr_grammar.hi" => Some("parse-trace"),
                "kernels.hi" => Some("pim"),
                "appliance.hi" => Some("litmus"),
                _ => None,
            };
            if let Some(em) = emit_name {
                let md = hi_kernel::decode_module_data(&m.data).unwrap();
                let view = DomainView::from_module(md);
                match emit_domain(em, &view) {
                    Ok(bytes) if !bytes.is_empty() => {}
                    Ok(_) => failures.push(format!("{f}: empty {em} emit")),
                    Err(e) => failures.push(format!("{f}: {em} emit failed: {e}")),
                }
            }
        }
        assert!(
            failures.is_empty(),
            "positive fixture failures ({}):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
}
