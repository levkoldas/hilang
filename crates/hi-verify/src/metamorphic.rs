//! Metamorphic testing across optimization levels (`--opt=0..=4`),
//! `let`-introduction, branch inversion, and dead `total fn` insertion.

use hi_syntax::{Expr, ExprKind, File};
use rayon::prelude::*;

use crate::cross::skip_or_fail;
use crate::error::Case;
use crate::exec::{host_triple, run_binary};
use crate::source::{Edit, Program, apply_edits, decl_indent, entry_decl, parse_source};

struct Variant {
    name: String,
    src: Vec<u8>,
    opt_level: Option<u8>,
}

/// Compares `p`'s native outcome against semantics-preserving variants:
/// - `--opt=0`, `--opt=1`, `--opt=2`, `--opt=3`, `--opt=4`
/// - `let`-introduction around single-line entry bodies
/// - branch inversion (`if c then a else b` -> `(if ¬ (c) then (b) else (a))`)
/// - dead `total fn` insertion
#[must_use]
pub fn metamorphic(p: &Program) -> Vec<Case> {
    let p = p.shared();
    let name = p.path.to_string_lossy().into_owned();
    let want = match p.native(&[]) {
        Ok(o) => o,
        Err(e) => return skip_or_fail(name, "metamorphic", "", &e),
    };
    let f = match parse_source(&p.src) {
        Ok(file) => file,
        Err(e) => return vec![Case::fail(name, "metamorphic", "", e.to_string())],
    };
    let host = match host_triple() {
        Ok(h) => h,
        Err(e) => return vec![Case::fail(name, "metamorphic", "", e.to_string())],
    };

    let mut variants: Vec<Variant> = Vec::new();
    for level in 0u8..=4 {
        variants.push(Variant {
            name: format!("opt={level}"),
            src: p.src.clone(),
            opt_level: Some(level),
        });
    }

    // Let-introduction wraps a single-line entry body.
    if let Some(entry) = entry_decl(&f)
        && let Some(body) = &entry.body
    {
        let lo = (body.span.lo as usize).min(p.src.len());
        let hi = (body.span.hi as usize).min(p.src.len());
        if lo <= hi && !p.src[lo..hi].contains(&b'\n') {
            variants.push(Variant {
                name: "let-introduction".to_owned(),
                src: apply_edits(
                    &p.src,
                    vec![Edit {
                        lo,
                        hi: lo,
                        text: "let hilang_unused = 41 + 1 in ".to_owned(),
                    }],
                ),
                opt_level: None,
            });
        }
    }

    let inv_edits = invert_conditionals(&p.src, &f);
    if !inv_edits.is_empty() {
        let count = inv_edits.len();
        variants.push(Variant {
            name: format!("branch-inversion({count})"),
            src: apply_edits(&p.src, inv_edits),
            opt_level: None,
        });
    }

    let trimmed = String::from_utf8_lossy(&p.src)
        .trim_end_matches('\n')
        .to_owned();
    let dead = format!(
        "{trimmed}\n{}total fn hilang_dead (x : Int) (y : Int) : Int = if x > y then x - y else 0\n",
        decl_indent(&p.src, &f)
    );
    variants.push(Variant {
        name: "dead-code".to_owned(),
        src: dead.into_bytes(),
        opt_level: None,
    });

    variants
        .par_iter()
        .map(|v| {
            let mut q = if v.opt_level.is_some() {
                p.clone()
            } else {
                p.unshared()
            };
            q.src = v.src.clone();
            let build_res = if let Some(lvl) = v.opt_level {
                q.build(&host, Some(&|o| o.opt = lvl))
            } else {
                q.build(&host, None)
            };
            match build_res.and_then(|bin| run_binary(&host, &bin, &[])) {
                Ok(got) if got.exit == want.exit && got.stdout == want.stdout => {
                    Case::pass(name.clone(), "metamorphic", &v.name, got.describe())
                }
                Ok(got) => Case::fail(
                    name.clone(),
                    "metamorphic",
                    &v.name,
                    format!("{}, original {}", got.describe(), want.describe()),
                ),
                Err(e) => Case::fail(name.clone(), "metamorphic", &v.name, e.to_string()),
            }
        })
        .collect()
}

/// Rewrites every outermost single-line `if c then a else b` expression.
fn invert_conditionals(src: &[u8], f: &File) -> Vec<Edit> {
    let mut edits = Vec::new();
    for d in &f.decls {
        if let Some(body) = &d.body {
            walk_expr(src, body, &mut edits);
        }
    }
    edits
}

fn slice_text(src: &[u8], lo: u32, hi: u32) -> Option<&str> {
    let lo = lo as usize;
    let hi = hi as usize;
    if lo < hi && hi <= src.len() {
        std::str::from_utf8(&src[lo..hi]).ok()
    } else {
        None
    }
}

fn walk_expr(src: &[u8], e: &Expr, edits: &mut Vec<Edit>) {
    if e.kind == ExprKind::If
        && let (Some(cond), Some(then_e), Some(else_e)) =
            (e.value.as_deref(), e.then_branch.as_deref(), e.else_branch.as_deref())
        && let Some(full_txt) = slice_text(src, e.span.lo, e.span.hi)
        && !full_txt.contains('\n')
        && let (Some(c_txt), Some(t_txt), Some(e_txt)) = (
            slice_text(src, cond.span.lo, cond.span.hi),
            slice_text(src, then_e.span.lo, then_e.span.hi),
            slice_text(src, else_e.span.lo, else_e.span.hi),
        )
    {
        edits.push(Edit {
            lo: e.span.lo as usize,
            hi: e.span.hi as usize,
            text: format!("(if ¬ ({c_txt}) then ({e_txt}) else ({t_txt}))"),
        });
        return;
    }

    for child in [
        e.fn_expr.as_deref(),
        e.value.as_deref(),
        e.body.as_deref(),
        e.then_branch.as_deref(),
        e.else_branch.as_deref(),
        e.scrut.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        walk_expr(src, child, edits);
    }
    for a in &e.args {
        walk_expr(src, a, edits);
    }
    for mc in &e.cases {
        walk_expr(src, &mc.body, edits);
    }
}
