//! `hi-core` — Untrusted CORE front-end, arithmetic prover, tactic engine,
//! termination measure search, standard library, lowering, and mid-end crate for HILANG.
//!
//! Every module produced or rewritten by `hi-core` carries self-contained canonical-CBOR
//! arithmetic certificates and proof terms re-checked from scratch by `hi-kernel::check`.

pub mod attributes;
pub mod certify;
pub mod closureabi;
pub mod comptime;
pub mod elaborator;
pub mod evidence;
pub mod formula_elab;
pub mod lowering;
pub mod midend;
pub mod modules;
pub mod prover;
pub mod smtlib;
pub mod stdlib;
pub mod tactics;
pub mod termsearch;
pub mod unify;
pub mod vacuity;

use hi_base::Module;
use hi_hash::Hash;
use hi_kernel::ast::KernelError;
use hi_syntax::File;

pub use certify::{certify_admission, certify_admission_with_solver, recertify, recertify_with_solver};
pub use closureabi::{
    CALL_INDIRECT_BUILTIN, MODIFIER_ADDRESS_TAKEN, MODIFIER_EXPORT, MODIFIER_EXTERN,
    closure_arity, closure_entry_name, closure_params, closure_type, is_closure_entry,
};
pub use elaborator::proof_notes_for;
pub use lowering::{
    EffectStats, FN_DATA_NAME, FN_OPAQUE, defunctionalize, erase_proofs, interface_seal,
    lower_effects, monomorphize, seal, specialize_known_closures,
};
pub use midend::{
    MIDEND_PASSES, MidendReport, apply_midend_pass_raw, erase_capabilities, is_midend_pass,
    midend, run_midend_pass,
};
pub use modules::Resolver;
pub use prover::{
    DecisionMode, ProveOpts, certify, certify_with, certify_with_solver, new_certificate,
    prove_formula, proved_payload, proves, rename_certificate,
};
pub use smtlib::{
    ExternalVerdict, SolverMode, check_with_solver_mode, cross_check_external, decide_external,
    decide_with_solver_mode, render_smtlib,
};
pub use stdlib::{
    PRELUDE_PATH, STD_PREFIX, StdDeclInfo, StdModuleInfo, manifest_hash, std_module,
    std_module_paths, std_modules, std_source,
};
pub use tactics::TacticProver;
pub use termsearch::{MAX_MEASURE_ASSIGNMENTS, certify_termination, propose_measures_for_group};
pub use unify::{InstanceGoal, MetaStore};
pub use vacuity::{check_module_vacuity, contradicts, is_vacuous};

/// Elaboration result carrying both the kernel-admitted CORE [`Module`] and any
/// `//!` proof notes collected from the source file.
#[derive(Debug, Clone)]
pub struct ElaboratedModule {
    pub module: Module,
    pub proof_notes: Vec<String>,
}

/// Compilation options controlling elaboration and certification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// External SMT solver cross-check / unsat-core mode (`kernel`, `z3`, `cvc5`, `both`).
    pub solver: SolverMode,
}

/// Distinguishes elaboration errors (`E.ELABORATE`) from kernel admission errors (`E.CHECK`)
/// raised during `certify_admission` (matching Go's `*core.AdmissionError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StageError {
    Elaborate(KernelError),
    Admission(KernelError),
}

impl StageError {
    pub fn into_inner(self) -> KernelError {
        match self {
            Self::Elaborate(e) | Self::Admission(e) => e,
        }
    }
}

/// Parses, elaborates, certifies, and encodes HILANG source bytes into a kernel-checkable
/// CORE [`Module`].
pub fn elaborate(src: &[u8], file: Hash) -> Result<Module, KernelError> {
    elaborator::elaborate_internal(src, file, None, &[], Options::default())
}

/// Elaborates HILANG source bytes with explicit [`Options`] and optional module [`Resolver`].
pub fn elaborate_with_options(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    opts: Options,
) -> Result<Module, KernelError> {
    elaborator::elaborate_internal(src, file, resolve, &[], opts)
}

/// Like [`elaborate_with_options`], preserving whether an error originated in elaboration
/// (`StageError::Elaborate`) or kernel admission certification (`StageError::Admission`).
pub fn elaborate_staged(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    opts: Options,
) -> Result<Module, StageError> {
    elaborator::elaborate_staged_internal(src, file, resolve, &[], opts)
}

/// Elaborates HILANG source bytes with explicit [`Options`] and optional module [`Resolver`],
/// returning both the CORE [`Module`] and any `//!` proof notes from the CST.
pub fn elaborate_with_notes(
    src: &[u8],
    file: Hash,
    resolve: Option<Resolver<'_>>,
    opts: Options,
) -> Result<ElaboratedModule, KernelError> {
    elaborator::elaborate_with_notes_internal(src, file, resolve, &[], opts)
}

/// Elaborates an already-parsed CST [`File`] with optional module [`Resolver`] and [`Options`].
pub fn elaborate_parsed(
    file: File,
    resolve: Option<Resolver<'_>>,
    opts: Options,
) -> Result<Module, KernelError> {
    elaborator::elaborate_parsed_internal(file, resolve, &[], opts)
}
