//! Bridge to `hi-mir` and `hi-encode` for domain passes that inspect real
//! lowered MIR, machine code, CFI landing pads, or weak-memory instruction
//! sequences (e.g., `cfi`, `weakmem`, `link`, `combsched`, `checks`).

use std::sync::Arc;

use hi_hash::Hash;
use hi_kernel::ast::ModuleData;
use hi_mir::{Module as MirModule, Object, Options, Target};

use crate::view::DomainView;

/// Builds baseline x86-64 backend [`Options`] at optimization level `opt`.
pub fn options(opt: usize) -> Result<Options, String> {
    options_with_cpu("x86-64", opt)
}

/// Builds x86-64 backend [`Options`] with an explicit CPU feature string (e.g., `"x86-64,+ibt"`).
pub fn options_with_cpu(cpu: &str, opt: usize) -> Result<Options, String> {
    let features =
        hi_mir::parse_cpu::<fn() -> Result<hi_mir::Features, hi_mir::MirError>>(
            Target::X86_64,
            cpu,
            None,
        )
        .map_err(|e| format!("native cpu {cpu}: {e}"))?;
    Ok(Options {
        target: Target::X86_64,
        cpu: features,
        opt: (opt.min(hi_mir::MAX_OPT as usize)) as u8,
        ..Options::default()
    })
}

/// Lowers `md` to optimized SSA MIR via `hi_mir::lower`, tallying refused
/// optimization changes on `view`.
pub fn lower(view: &DomainView, md: &ModuleData, opt: usize) -> Result<MirModule, String> {
    let opts = options(opt)?;
    let encoded = hi_kernel::encode_module_data(md);
    let (m, rep) = hi_mir::lower(md.clone(), Hash::bytes(&encoded), &opts)
        .map_err(|e| format!("native lower: {e}"))?;
    view.note_refused(rep.changes_refused);
    Ok(m)
}

/// Compiles `md` through `hi_encode::emit` for x86-64 with CPU string `cpu` and
/// optimization level `opt`, tallying refused changes on `view`.
pub fn emit_with_cpu(
    view: &DomainView,
    md: &ModuleData,
    cpu: &str,
    opt: usize,
) -> Result<Object, String> {
    let opts = options_with_cpu(cpu, opt)?;
    let encoded = hi_kernel::encode_module_data(md);
    let store = Arc::new(hi_query::Store::in_memory());
    let engine = hi_query::Engine::new(store);
    let (obj, rep) = hi_encode::emit(md.clone(), Hash::bytes(&encoded), opts, &engine)
        .map_err(|e| format!("native emit: {e}"))?;
    view.note_refused(rep.changes_refused);
    Ok(obj)
}

/// Compiles `md` with baseline x86-64 CPU at optimization level `opt`.
pub fn emit(view: &DomainView, md: &ModuleData, opt: usize) -> Result<Object, String> {
    emit_with_cpu(view, md, "x86-64", opt)
}
