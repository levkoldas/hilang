//! Complete attribute registry and validation for HILANG modules and declarations.

use hi_base::det_set;
use hi_kernel::ast::{Decl, KernelError};
use hi_syntax::{AttrArg, Attribute, Decl as SynDecl, DeclKind, File};

/// Kind of value accepted by an attribute parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttrKind {
    Nat,
    Name,
    Text,
    Enum,
}

/// Specification of one attribute parameter.
#[derive(Debug, Clone, Copy)]
pub struct AttrParam {
    pub name: &'static str,
    pub kind: AttrKind,
    pub enum_vals: &'static [&'static str],
}

/// Bitmask of valid declaration/module sites for an attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttrSites(u32);

pub const SITE_MODULE: AttrSites = AttrSites(1 << 31);

pub const fn site_of(kind: DeclKind) -> AttrSites {
    AttrSites(1 << (kind as u32))
}

const fn sites_or(a: AttrSites, b: AttrSites) -> AttrSites {
    AttrSites(a.0 | b.0)
}

const SITE_FN: AttrSites = site_of(DeclKind::Fn);
const SITE_THEOREM: AttrSites = sites_or(site_of(DeclKind::Theorem), site_of(DeclKind::Lemma));
const SITE_EFFECT: AttrSites = site_of(DeclKind::Effect);
const SITE_DATA: AttrSites = sites_or(site_of(DeclKind::Data), site_of(DeclKind::Structure));
const SITE_STRUCT: AttrSites = site_of(DeclKind::Structure);
const SITE_IMPORT: AttrSites = site_of(DeclKind::Import);

/// Registered attribute specification.
#[derive(Debug, Clone, Copy)]
pub struct AttrSpec {
    pub name: &'static str,
    pub sites: AttrSites,
    pub params: &'static [AttrParam],
    pub min: usize,
    pub variadic: bool,
    pub repeat: bool,
    pub exposes: bool,
    pub derived: bool,
}

const fn p_nat(name: &'static str) -> AttrParam {
    AttrParam {
        name,
        kind: AttrKind::Nat,
        enum_vals: &[],
    }
}

const fn p_name(name: &'static str) -> AttrParam {
    AttrParam {
        name,
        kind: AttrKind::Name,
        enum_vals: &[],
    }
}

const fn p_text(name: &'static str) -> AttrParam {
    AttrParam {
        name,
        kind: AttrKind::Text,
        enum_vals: &[],
    }
}

const fn p_enum(name: &'static str, enum_vals: &'static [&'static str]) -> AttrParam {
    AttrParam {
        name,
        kind: AttrKind::Enum,
        enum_vals,
    }
}

const fn spec(name: &'static str, sites: AttrSites) -> AttrSpec {
    AttrSpec {
        name,
        sites,
        params: &[],
        min: 0,
        variadic: false,
        repeat: false,
        exposes: false,
        derived: false,
    }
}

pub const ATTR_NO_PRELUDE: &str = "no_prelude";
pub const ATTR_OPEN: &str = "open";
pub const ATTR_INTERRUPT: &str = "interrupt";

pub static ATTR_REGISTRY: &[AttrSpec] = &[
    // Modules, imports and the language.
    spec(ATTR_NO_PRELUDE, SITE_MODULE),
    spec(ATTR_OPEN, SITE_IMPORT),
    spec("law", SITE_THEOREM),
    spec("native", SITE_EFFECT),
    spec("state", SITE_EFFECT),
    AttrSpec {
        params: &[
            p_enum("representation", &["sentinel", "packed", "unboxed"]),
            p_nat("value"),
        ],
        min: 1,
        ..spec("repr", SITE_DATA)
    },
    AttrSpec {
        params: &[p_nat("bytes")],
        min: 1,
        ..spec("size", SITE_FN)
    },
    // Platform: C, interrupts, eBPF, Wasm, PCC.
    AttrSpec {
        params: &[p_enum("language", &["c"]), p_text("symbol")],
        min: 1,
        exposes: true,
        ..spec("extern", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("fixed")],
        min: 1,
        ..spec("variadic", SITE_FN)
    },
    AttrSpec {
        params: &[p_enum("language", &["c"]), p_text("symbol")],
        exposes: true,
        ..spec("export", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("vector")],
        min: 1,
        exposes: true,
        derived: true,
        ..spec(ATTR_INTERRUPT, AttrSites(0))
    },
    AttrSpec {
        params: &[p_text("section")],
        min: 1,
        exposes: true,
        ..spec("section", SITE_FN)
    },
    AttrSpec {
        params: &[p_text("license")],
        min: 1,
        ..spec("license", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("kind"), p_nat("maxEntries")],
        min: 2,
        ..spec("bpf_map", SITE_FN)
    },
    AttrSpec {
        exposes: true,
        ..spec("ebpf", SITE_FN)
    },
    AttrSpec {
        exposes: true,
        ..spec("wasm", SITE_FN)
    },
    AttrSpec {
        exposes: true,
        ..spec("pcc", SITE_FN)
    },
    // Testing and semantics.
    AttrSpec {
        exposes: true,
        ..spec("property", SITE_FN)
    },
    AttrSpec {
        exposes: true,
        ..spec("litmus", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("outcome")],
        min: 1,
        variadic: true,
        ..spec("forbid", SITE_FN)
    },
    spec("fuzz", SITE_FN),
    spec("oracle", SITE_FN),
    AttrSpec {
        params: &[p_name("relation")],
        min: 1,
        variadic: true,
        ..spec("metamorphic", SITE_FN)
    },
    spec("corecursive", SITE_FN),
    spec("rewrite", SITE_FN),
    // Proof engineering.
    AttrSpec {
        params: &[p_text("script")],
        min: 1,
        repeat: true,
        ..spec("propose", SITE_THEOREM)
    },
    AttrSpec {
        params: &[p_text("script")],
        min: 1,
        repeat: true,
        ..spec("failed", SITE_THEOREM)
    },
    AttrSpec {
        params: &[p_nat("observations")],
        ..spec("learned", SITE_THEOREM)
    },
    spec("verina", SITE_FN),
    // Security.
    AttrSpec {
        params: &[p_name("spec")],
        ..spec("crypto", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("parameter")],
        min: 1,
        variadic: true,
        repeat: true,
        ..spec("secret", SITE_FN)
    },
    spec("spec_ct", SITE_FN),
    spec("cfi", SITE_FN),
    spec("sfi", SITE_FN),
    AttrSpec {
        params: &[p_name("module"), p_text("digest")],
        min: 2,
        repeat: true,
        ..spec("material", SITE_FN)
    },
    spec("provenance", SITE_FN),
    spec("component", SITE_FN),
    AttrSpec {
        params: &[p_name("component")],
        min: 1,
        repeat: true,
        ..spec("equivalent", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("domain")],
        min: 1,
        ..spec("domain", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("effect")],
        min: 1,
        ..spec("platform", SITE_FN)
    },
    spec("actor", SITE_EFFECT),
    AttrSpec {
        params: &[p_name("operation")],
        min: 1,
        variadic: true,
        ..spec("opaque", SITE_DATA)
    },
    spec("comptime", SITE_FN),
    spec("deterministic", SITE_FN),
    // Agents.
    AttrSpec {
        params: &[p_name("capability")],
        min: 1,
        variadic: true,
        repeat: true,
        ..spec("grants", SITE_FN)
    },
    spec("skill", SITE_FN),
    // Probabilistic models and fairness.
    AttrSpec {
        params: &[p_name("x"), p_name("y")],
        min: 2,
        repeat: true,
        ..spec("independent", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("v"), p_nat("lo"), p_nat("hi")],
        min: 3,
        repeat: true,
        ..spec("posterior", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("x"), p_nat("y"), p_nat("lo"), p_nat("hi")],
        min: 4,
        repeat: true,
        ..spec("counterfactual", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("ε")],
        min: 1,
        ..spec("parity", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("ε")],
        min: 1,
        ..spec("opportunity", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("feature")],
        min: 1,
        variadic: true,
        repeat: true,
        ..spec("admissible", SITE_FN)
    },
    // Types.
    AttrSpec {
        params: &[p_name("supertype")],
        min: 1,
        ..spec("subtype", SITE_STRUCT)
    },
    AttrSpec {
        params: &[p_name("relation")],
        min: 1,
        ..spec("quotient", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("inverse")],
        min: 1,
        ..spec("reversible", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("field")],
        min: 1,
        variadic: true,
        repeat: true,
        ..spec("key", SITE_STRUCT)
    },
    // Data layout and locality.
    AttrSpec {
        params: &[p_enum("layout", &["soa", "tagged"])],
        min: 1,
        ..spec("layout", SITE_DATA)
    },
    AttrSpec {
        params: &[p_name("field")],
        min: 1,
        variadic: true,
        ..spec("hot_fields", SITE_STRUCT)
    },
    AttrSpec {
        params: &[p_nat("distance")],
        ..spec("prefetch", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("node")],
        min: 1,
        ..spec("numa", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("bytes")],
        min: 1,
        ..spec("footprint", SITE_FN)
    },
    spec("poll", SITE_FN),
    AttrSpec {
        params: &[
            p_enum("schedule", &["identity", "interchange", "skew", "tile"]),
            p_nat("size"),
        ],
        ..spec("poly", SITE_FN)
    },
    // Program transformations.
    spec("grad", SITE_FN),
    spec("incr", SITE_FN),
    AttrSpec {
        params: &[p_nat("variants")],
        min: 1,
        ..spec("diverse", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("old")],
        min: 1,
        ..spec("upgrade", SITE_FN)
    },
    spec("schedule", SITE_FN),
    spec("verify_link", SITE_FN),
    // Hardware, accelerators and cryptographic computation.
    AttrSpec {
        params: &[p_nat("latency"), p_nat("area"), p_name("units")],
        ..spec("hls", SITE_FN)
    },
    spec("hw", SITE_FN),
    spec("fsm", SITE_FN),
    AttrSpec {
        params: &[p_name("target")],
        ..spec("cgra", SITE_FN)
    },
    spec("shader", SITE_FN),
    spec("differentiable", SITE_FN),
    spec("zk", SITE_FN),
    AttrSpec {
        params: &[p_nat("steps"), p_nat("state")],
        min: 2,
        variadic: true,
        ..spec("ivc", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("η"), p_nat("ρ")],
        ..spec("fhe", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("parties")],
        min: 1,
        ..spec("mpc", SITE_FN)
    },
    // Separation logic and persistence.
    AttrSpec {
        params: &[p_name("spec")],
        min: 1,
        ..spec("sl", SITE_FN)
    },
    AttrSpec {
        params: &[p_name("recovery")],
        min: 1,
        ..spec("pmem", SITE_FN)
    },
    // Scheduling and energy.
    AttrSpec {
        params: &[p_nat("µs")],
        min: 1,
        ..spec("slo", SITE_FN)
    },
    AttrSpec {
        params: &[p_nat("kcycles")],
        min: 1,
        ..spec("phase", SITE_FN)
    },
];

pub fn lookup_attr(name: &str) -> Option<&'static AttrSpec> {
    ATTR_REGISTRY.iter().find(|s| s.name == name)
}

pub fn format_attr(name: &str, values: &[String]) -> String {
    if values.is_empty() {
        name.to_string()
    } else {
        format!("{name}({})", values.join(","))
    }
}

pub fn attr_name(text: &str) -> &str {
    text.split_once('(').map_or(text, |(n, _)| n)
}

pub fn has_syntax_attr(attrs: &[Attribute], name: &str) -> bool {
    attrs
        .iter()
        .any(|a| a.args.iter().any(|arg| arg.name == name))
}

pub fn is_exposed(d: &Decl) -> bool {
    d.attributes
        .iter()
        .any(|a| lookup_attr(attr_name(a)).is_some_and(|s| s.exposes))
}

pub fn is_foreign(d: &Decl) -> bool {
    d.has_attr("extern")
}

/// Validates all module and declaration attributes in `f`.
pub fn check_attributes(f: &File) -> Result<(), KernelError> {
    check_attr_list(&f.attributes, SITE_MODULE, "the module header")?;
    check_decl_attrs(&f.decls)
}

fn check_decl_attrs(decls: &[SynDecl]) -> Result<(), KernelError> {
    for d in decls {
        let kind = d.kind.as_str();
        let art = if matches!(kind.as_bytes().first(), Some(b'a' | b'e' | b'i' | b'o' | b'u')) {
            "an"
        } else {
            "a"
        };
        let where_desc = format!("{art} {kind} declaration");
        check_attr_list(&d.attributes, site_of(d.kind), &where_desc)?;
        check_decl_attrs(&d.where_decls)?;
    }
    Ok(())
}

fn check_attr_list(
    attrs: &[Attribute],
    site: AttrSites,
    where_desc: &str,
) -> Result<(), KernelError> {
    let mut seen = det_set();
    for a in attrs {
        if a.args.is_empty() {
            return Err(KernelError::type_err(
                a.span,
                "the attribute @[] names no attribute",
            ));
        }
        for arg in &a.args {
            let Some(spec) = lookup_attr(&arg.name) else {
                return Err(KernelError::type_err(
                    arg.span,
                    format!("unknown attribute @[{}]", arg.name),
                ));
            };
            if spec.derived {
                return Err(KernelError::type_err(
                    arg.span,
                    format!("@[{}] is not written: the compiler derives it", spec.name),
                ));
            }
            if (spec.sites.0 & site.0) == 0 {
                return Err(KernelError::type_err(
                    arg.span,
                    format!("@[{}] does not apply to {where_desc}", spec.name),
                ));
            }
            if !seen.insert(spec.name) && !spec.repeat {
                return Err(KernelError::type_err(
                    arg.span,
                    format!("@[{}] is written twice", spec.name),
                ));
            }
            check_attr_args(spec, arg)?;
        }
    }
    Ok(())
}

impl AttrSpec {
    /// Spells the attribute with its parameter signature: e.g. `numa(node)`, `repr(sentinel|packed|unboxed, value?)`.
    pub fn signature(&self) -> String {
        if self.params.is_empty() {
            return self.name.to_string();
        }
        let mut parts = Vec::with_capacity(self.params.len());
        for (i, p) in self.params.iter().enumerate() {
            let mut s = if p.kind == AttrKind::Enum {
                p.enum_vals.join("|")
            } else {
                p.name.to_string()
            };
            if self.variadic && i == self.params.len() - 1 {
                s.push_str(", ...");
            } else if i >= self.min {
                s.push('?');
            }
            parts.push(s);
        }
        format!("{}({})", self.name, parts.join(", "))
    }
}

fn check_attr_args(spec: &AttrSpec, arg: &AttrArg) -> Result<(), KernelError> {
    let n = arg.values.len();
    if n < spec.min || (n > spec.params.len() && !spec.variadic) {
        if spec.params.is_empty() {
            return Err(KernelError::type_err(
                arg.span,
                format!("@[{}] takes no arguments", spec.name),
            ));
        }
        return Err(KernelError::type_err(
            arg.span,
            format!(
                "@[{}] received wrong number of arguments ({n}): @[{}]",
                spec.name,
                spec.signature()
            ),
        ));
    }
    let sig = spec.signature();
    for (i, v) in arg.values.iter().enumerate() {
        let p = &spec.params[i.min(spec.params.len() - 1)];
        let span = arg.value_spans.get(i).copied().unwrap_or(arg.span);
        match p.kind {
            AttrKind::Nat => {
                if v.is_empty() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(KernelError::type_err(
                        span,
                        format!("@[{sig}]: {} is a natural number, not {v:?}", p.name),
                    ));
                }
            }
            AttrKind::Name => {
                if !is_attr_name(v) {
                    return Err(KernelError::type_err(
                        span,
                        format!("@[{sig}]: {} is a name, not {v:?}", p.name),
                    ));
                }
            }
            AttrKind::Text => {
                if v.is_empty()
                    || v.contains([',', '(', ')'])
                    || v.chars().any(char::is_control)
                {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "@[{sig}]: {} is a non-empty value without commas, parentheses or control characters, not {v:?}",
                            p.name
                        ),
                    ));
                }
            }
            AttrKind::Enum => {
                if !p.enum_vals.contains(&v.as_str()) {
                    return Err(KernelError::type_err(
                        span,
                        format!(
                            "@[{sig}]: {} is one of {}, not {v:?}",
                            p.name,
                            p.enum_vals.join(", ")
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn is_attr_name(v: &str) -> bool {
    for part in v.split("::") {
        if part.is_empty() {
            return false;
        }
        for (i, ch) in part.chars().enumerate() {
            if !ch.is_alphabetic()
                && ch != '_'
                && (i == 0 || (!ch.is_numeric() && ch != '\''))
            {
                return false;
            }
        }
    }
    true
}
