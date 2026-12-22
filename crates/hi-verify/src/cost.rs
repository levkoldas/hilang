//! Declared cost grade (`[N]`) verification against MIR interpreter block counts.

use hi_syntax::GradeKind;

use crate::error::Case;
use crate::source::{Program, entry_decl, first_error_text, parse_source};

/// Interpreter step fuel limit for cost grade measurement.
pub const COST_FUEL: usize = 1_000_000_000;

/// Compares a program entry's declared integer cost grade (`[N]`, dynamic IR
/// blocks executed) against the MIR reference interpreter's measured step count.
#[must_use]
pub fn cost(p: &Program) -> Vec<Case> {
    let path_str = p.path.to_string_lossy().into_owned();
    let f = match parse_source(&p.src) {
        Ok(file) => file,
        Err(e) => return vec![Case::fail(path_str, "cost", "", e.to_string())],
    };
    let Some(entry) = entry_decl(&f) else {
        return Vec::new();
    };
    // `fn main : Int [N]` grades the result type; `! row [N]` grades the decl.
    let grade = entry
        .grade
        .as_ref()
        .or_else(|| entry.result.as_ref().and_then(|r| r.grade.as_ref()));
    let Some(g) = grade else {
        return Vec::new();
    };
    if g.kind != GradeKind::Int {
        return Vec::new();
    }

    let name = format!("{path_str}:{}", entry.name);
    let mut o = p.opt.clone();
    o.source_path = Some(p.path.clone());
    match hi_compiler::interpret(&p.src, &o, &[], COST_FUEL) {
        Err(err) => vec![Case::fail(
            name,
            "cost",
            "",
            format!(
                "{}: {}",
                err,
                first_error_text(&err.diagnostics, &err.message)
            ),
        )],
        Ok((res, _)) if (res.steps as u64) > g.value => vec![Case::fail(
            name,
            "cost",
            "",
            format!("measured {} blocks, declared {}", res.steps, g.value),
        )],
        Ok((res, _)) => vec![Case::pass(
            name,
            "cost",
            "",
            format!(
                "measured {} blocks within the declared {}",
                res.steps, g.value
            ),
        )],
    }
}
