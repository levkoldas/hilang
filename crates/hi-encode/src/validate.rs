//! Level-1 / Level-2 machine-code validation, CET/IBT control-flow protection
//! checking (`validate_cf_protect`), and claim checkers (`decoded`,
//! `wasm-validated`, merged with `hi_mir::claim_checkers()`).

use std::collections::{HashMap, HashSet};

use hi_cert::{CertError, CheckerMap, claim_checker};
use hi_hash::Hash;
use hi_mir::{
    Features, FuncMap, FuncMapExt, Function, MachineGap, Module, Object, Opcode, PassValidation,
    REL_CHECKED, REL_MACHINE_VALUE_GRAPH, Report, STACK_OVERFLOW_EXIT_CODE, STAGE_CF_PROTECT,
    STAGE_ENCODE, Target, reg_file_of,
};
use iced_x86::{FlowControl, Mnemonic, OpKind, Register};
use rayon::prelude::*;

use crate::EncodedObject;
use crate::common::{EncodeError, X86_EXIT_GROUP, address_taken};
use crate::decode::{
    check_aarch64_structure, check_bpf_structure, check_riscv64_structure, check_x86_64_structure,
    decode_aarch64, decode_bpf, decode_riscv64, decode_x86_64, extern_reloc_offsets,
    index_func_starts, validate_wasm_binary,
};
use crate::encode_wasm::resolve_wasm_data;
use crate::lift::{
    lift_aarch64_ext, lift_bpf_ext, lift_riscv64_ext, lift_wasm_function, lift_x86_64_ext,
    parse_wasm_for_lifting,
};
use crate::vg_alloc::prove_lifted;

/// Claim relation for a function verified at Level 1 (independent decode and
/// structural boundary verification).
pub const REL_DECODED: &str = "decoded";

/// Claim relation for a WebAssembly module validated by `wasmparser::Validator`
/// under the strict Axiom A13 feature set.
pub const REL_WASM_VALIDATED: &str = "wasm-validated";

/// Encodes a standalone `"decoded"` claim payload:
/// `<target>\0<hex-machine-code>\0<comma-sep-local-call-offsets>`.
pub(crate) fn encode_decoded_payload(
    target: Target,
    code: &[u8],
    cross_call_offsets: &[usize],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + code.len() * 2 + cross_call_offsets.len() * 8);
    out.extend_from_slice(target.as_str().as_bytes());
    out.push(0);
    out.extend_from_slice(hex::encode(code).as_bytes());
    out.push(0);
    for (i, &off) in cross_call_offsets.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        out.extend_from_slice(off.to_string().as_bytes());
    }
    out
}

/// Validates every encoded function in `obj` against its allocated MIR in `m`,
/// running Level-1 decoding and Level-2 lifting + `hi_vg::prove` in parallel
/// via Rayon and merging validation records deterministically into `report`.
pub fn validate_machine(
    m: &Module,
    obj: &Object,
    report: &mut Report,
) -> Result<(), EncodeError> {
    validate_machine_inner(m, obj, None, report)
}

/// Validates an [`EncodedObject`] using its extended [`FuncMapExt`] metadata
/// (`indirect`, `device`) for exact indirect-call and MMIO lifting.
pub fn validate_machine_ext(
    m: &Module,
    obj: &EncodedObject,
    report: &mut Report,
) -> Result<(), EncodeError> {
    validate_machine_inner(m, obj.object(), Some(obj.funcs_ext()), report)
}

fn validate_machine_inner(
    m: &Module,
    obj: &Object,
    funcs_ext: Option<&[FuncMapExt]>,
    report: &mut Report,
) -> Result<(), EncodeError> {
    match m.target {
        Target::Wasm32 | Target::Wasm64 => validate_wasm_machine(m, obj, report),
        Target::X86_64 | Target::AArch64 | Target::RiscV64 | Target::Bpf => {
            validate_native_machine(m, obj, funcs_ext, report)
        }
    }
}

struct PerFuncValidation {
    record: PassValidation,
    proved_name: Option<String>,
    gap: Option<MachineGap>,
}

fn validate_native_machine(
    m: &Module,
    obj: &Object,
    funcs_ext: Option<&[FuncMapExt]>,
    report: &mut Report,
) -> Result<(), EncodeError> {
    let starts = index_func_starts(&obj.funcs);
    let start_set: HashSet<usize> = starts.keys().copied().collect();
    let ext_relocs = extern_reloc_offsets(&obj.relocs, m.target);
    let relocs_by_off: HashMap<usize, &hi_mir::Reloc> =
        obj.relocs.iter().map(|r| (r.offset, r)).collect();
    let ext_by_name: HashMap<&str, &FuncMapExt> = funcs_ext
        .map(|s| s.iter().map(|e| (e.base.name.as_str(), e)).collect())
        .unwrap_or_default();
    let rf = reg_file_of(m);
    let fn_by_name: HashMap<&str, &Function> =
        m.functions.iter().map(|f| (f.name.as_str(), f)).collect();

    let results: Result<Vec<PerFuncValidation>, EncodeError> = obj
        .funcs
        .par_iter()
        .map(|fm| {
            let start = fm.offset;
            let end = fm.offset.checked_add(fm.size).ok_or_else(|| {
                EncodeError::val(format!("function {} offset/size overflow", fm.name))
            })?;
            if end > obj.text.len() {
                return Err(EncodeError::val(format!(
                    "function {} span [{start:#x}, {end:#x}) exceeds text len {:#x}",
                    fm.name,
                    obj.text.len()
                )));
            }
            let fn_bytes = &obj.text[start..end];
            let orig = fn_by_name.get(fm.name.as_str()).copied();
            let fext = ext_by_name.get(fm.name.as_str()).copied();
            let before_hash = orig.map(Function::hash).unwrap_or(Hash::ZERO);
            let after_hash = Hash::bytes(fn_bytes);

            let (lifted_res, cross_call_offsets) = match m.target {
                Target::X86_64 => {
                    let insts = check_x86_64_structure(
                        &obj.text,
                        fm,
                        &start_set,
                        &ext_relocs,
                        false,
                    )?;
                    let cross: Vec<usize> = insts
                        .iter()
                        .filter(|mi| {
                            let is_cross_call = mi.is_call
                                || (mi.is_jump
                                    && mi.target.is_some_and(|t| t < start || t >= end));
                            is_cross_call && mi.target.is_some()
                        })
                        .map(|mi| mi.at - start)
                        .collect();
                    let lifted = match orig {
                        Some(f) => lift_x86_64_ext(
                            &obj.text,
                            &insts,
                            fm,
                            fext,
                            f,
                            m,
                            &starts,
                            &relocs_by_off,
                            rf,
                        ),
                        None => Err("synthetic helper function".to_owned()),
                    };
                    (lifted, cross)
                }
                Target::AArch64 => {
                    let insts = check_aarch64_structure(
                        &obj.text,
                        fm,
                        &start_set,
                        &ext_relocs,
                        false,
                    )?;
                    let cross: Vec<usize> = insts
                        .iter()
                        .filter(|mi| {
                            (mi.is_call
                                || (mi.is_jump
                                    && mi.target.is_some_and(|t| t < start || t >= end)))
                                && mi.target.is_some()
                        })
                        .map(|mi| mi.at - start)
                        .collect();
                    let lifted = match orig {
                        Some(f) => {
                            lift_aarch64_ext(&insts, fm, fext, f, m, &starts, &relocs_by_off, rf)
                        }
                        None => Err("synthetic helper function".to_owned()),
                    };
                    (lifted, cross)
                }
                Target::RiscV64 => {
                    let insts = check_riscv64_structure(
                        &obj.text,
                        fm,
                        &start_set,
                        &ext_relocs,
                        false,
                    )?;
                    let cross: Vec<usize> = insts
                        .iter()
                        .filter(|mi| {
                            (mi.is_call
                                || (mi.is_jump
                                    && mi.target.is_some_and(|t| t < start || t >= end)))
                                && mi.target.is_some()
                        })
                        .map(|mi| mi.at - start)
                        .collect();
                    let lifted = match orig {
                        Some(f) => {
                            lift_riscv64_ext(&insts, fm, fext, f, m, &starts, &relocs_by_off, rf)
                        }
                        None => Err("synthetic helper function".to_owned()),
                    };
                    (lifted, cross)
                }
                Target::Bpf => {
                    let insts = check_bpf_structure(&obj.text, fm, &start_set, false)?;
                    let cross: Vec<usize> = insts
                        .iter()
                        .filter(|mi| mi.is_call && mi.target.is_some())
                        .map(|mi| mi.at - start)
                        .collect();
                    let lifted = match orig {
                        Some(f) => {
                            lift_bpf_ext(&insts, fm, f, m, &starts, Some(&relocs_by_off), rf)
                        }
                        None => Err("synthetic helper function".to_owned()),
                    };
                    (lifted, cross)
                }
                Target::Wasm32 | Target::Wasm64 => unreachable!(),
            };

            let mut pv = PassValidation::new(STAGE_ENCODE, &fm.name, before_hash, after_hash);
            match (orig, lifted_res) {
                (Some(f), Ok(lifted)) => match prove_lifted(f, &lifted, rf, m.target) {
                    Ok(proof) => {
                        pv.add_claim(REL_MACHINE_VALUE_GRAPH, Some(proof));
                        Ok(PerFuncValidation {
                            record: pv,
                            proved_name: Some(fm.name.clone()),
                            gap: None,
                        })
                    }
                    Err(reason) => {
                        pv.add_claim(
                            REL_DECODED,
                            Some(encode_decoded_payload(
                                m.target,
                                fn_bytes,
                                &cross_call_offsets,
                            )),
                        );
                        Ok(PerFuncValidation {
                            record: pv,
                            proved_name: None,
                            gap: Some(MachineGap {
                                function: fm.name.clone(),
                                reason,
                            }),
                        })
                    }
                },
                (Some(_), Err(reason)) => {
                    pv.add_claim(
                        REL_DECODED,
                        Some(encode_decoded_payload(
                            m.target,
                            fn_bytes,
                            &cross_call_offsets,
                        )),
                    );
                    Ok(PerFuncValidation {
                        record: pv,
                        proved_name: None,
                        gap: Some(MachineGap {
                            function: fm.name.clone(),
                            reason,
                        }),
                    })
                }
                (None, _) => {
                    pv.add_claim(
                        REL_DECODED,
                        Some(encode_decoded_payload(
                            m.target,
                            fn_bytes,
                            &cross_call_offsets,
                        )),
                    );
                    Ok(PerFuncValidation {
                        record: pv,
                        proved_name: None,
                        gap: None,
                    })
                }
            }
        })
        .collect();

    for r in results? {
        report.validation.push(r.record);
        if let Some(name) = r.proved_name {
            report.machine_proved.push(name);
        }
        if let Some(gap) = r.gap {
            report.machine_decoded.push(gap);
        }
    }
    Ok(())
}

fn validate_wasm_machine(
    m: &Module,
    obj: &Object,
    report: &mut Report,
) -> Result<(), EncodeError> {
    // Level 1: strict wasmparser validation + Axiom A13 + `_start` check.
    validate_wasm_binary(&obj.text)?;

    let module_hash = Hash::bytes(&obj.text);
    let mut mod_pv = PassValidation::new(STAGE_ENCODE, "<wasm-module>", Hash::ZERO, module_hash);
    mod_pv.add_claim(REL_WASM_VALIDATED, Some(obj.text.clone()));
    report.validation.push(mod_pv);

    let parsed = parse_wasm_for_lifting(&obj.text).map_err(EncodeError::val)?;
    let resolved = resolve_wasm_data(m, &m.functions)?;
    let rf = reg_file_of(m);

    // Map function name -> index into `parsed.bodies`.
    let mut name_to_body: HashMap<&str, usize> = HashMap::new();
    for (&func_idx, name) in &parsed.func_names {
        if func_idx >= parsed.imported_count {
            let body_idx = (func_idx - parsed.imported_count) as usize;
            if body_idx < parsed.bodies.len() {
                name_to_body.insert(name.as_str(), body_idx);
            }
        }
    }

    let results: Vec<PerFuncValidation> = m
        .functions
        .par_iter()
        .zip(resolved.par_iter())
        .map(|(orig, res_fn)| {
            let before_hash = orig.hash();
            let Some(&body_idx) = name_to_body.get(orig.name.as_str()) else {
                let mut pv =
                    PassValidation::new(STAGE_ENCODE, &orig.name, before_hash, module_hash);
                pv.add_claim(REL_WASM_VALIDATED, Some(obj.text.clone()));
                return PerFuncValidation {
                    record: pv,
                    proved_name: None,
                    gap: Some(MachineGap {
                        function: orig.name.clone(),
                        reason: "wasm function body not located in name section".to_owned(),
                    }),
                };
            };
            let body_bytes = &parsed.bodies[body_idx];
            match lift_wasm_function(body_bytes, res_fn, &parsed)
                .and_then(|lifted| prove_lifted(res_fn, &lifted, rf, m.target))
            {
                Ok(proof) => {
                    let mut pv = PassValidation::new(
                        STAGE_ENCODE,
                        &orig.name,
                        before_hash,
                        Hash::bytes(body_bytes),
                    );
                    pv.add_claim(REL_MACHINE_VALUE_GRAPH, Some(proof));
                    PerFuncValidation {
                        record: pv,
                        proved_name: Some(orig.name.clone()),
                        gap: None,
                    }
                }
                Err(reason) => {
                    let mut pv =
                        PassValidation::new(STAGE_ENCODE, &orig.name, before_hash, module_hash);
                    pv.add_claim(REL_WASM_VALIDATED, Some(obj.text.clone()));
                    PerFuncValidation {
                        record: pv,
                        proved_name: None,
                        gap: Some(MachineGap {
                            function: orig.name.clone(),
                            reason,
                        }),
                    }
                }
            }
        })
        .collect();

    for r in results {
        report.validation.push(r.record);
        if let Some(name) = r.proved_name {
            report.machine_proved.push(name);
        }
        if let Some(gap) = r.gap {
            report.machine_decoded.push(gap);
        }
    }
    Ok(())
}

/// Validates control-flow protection properties (CET/IBT `endbr64` landing pad
/// placement, exact indirect-branch offset verification against `FuncMapExt.indirect`,
/// spurious interior `endbr64` rejection, and CET `+shstk` shadow-stack return-address
/// discipline) across all functions in parallel.
pub fn validate_cf_protect(
    m: &Module,
    obj: &Object,
    report: &mut Report,
) -> Result<(), EncodeError> {
    validate_cf_protect_inner(m, obj, None, report)
}

/// Validates control-flow protection on an [`EncodedObject`], checking every
/// indirect `CALL`/`JMP` byte offset against [`FuncMapExt::indirect`].
pub fn validate_cf_protect_ext(
    m: &Module,
    obj: &EncodedObject,
    report: &mut Report,
) -> Result<(), EncodeError> {
    validate_cf_protect_inner(m, obj.object(), Some(obj.funcs_ext()), report)
}

fn validate_cf_protect_inner(
    m: &Module,
    obj: &Object,
    funcs_ext: Option<&[FuncMapExt]>,
    report: &mut Report,
) -> Result<(), EncodeError> {
    if m.target == Target::X86_64 {
        let indirect = address_taken(m);
        let ibt = m.cpu.contains(Features::IBT);
        let shstk = m.cpu.contains(Features::SHSTK);
        let fn_by_name: HashMap<&str, &Function> =
            m.functions.iter().map(|f| (f.name.as_str(), f)).collect();
        let ext_by_name: HashMap<&str, &FuncMapExt> = funcs_ext
            .map(|s| s.iter().map(|e| (e.base.name.as_str(), e)).collect())
            .unwrap_or_default();

        let checks: Result<Vec<()>, EncodeError> = obj
            .funcs
            .par_iter()
            .map(|fm| {
                let insts = decode_x86_64(&obj.text, fm.offset, fm.offset + fm.size)?;
                let is_entry = !m.entry.is_empty() && fm.name == m.entry;
                let need_pad = ibt && indirect.contains(&fm.name);
                let has_pad = insts.first().is_some_and(|i| i.is_endbr64);
                if need_pad && !has_pad {
                    return Err(EncodeError::cf(format!(
                        "x86-64 address-taken function {} missing entry endbr64",
                        fm.name
                    )));
                }
                if !need_pad && has_pad {
                    return Err(EncodeError::cf(format!(
                        "x86-64 function {} has unexpected entry endbr64",
                        fm.name
                    )));
                }

                let fext = ext_by_name.get(fm.name.as_str()).copied();
                let mut indirect_count = 0usize;

                for (idx, mi) in insts.iter().enumerate() {
                    if mi.is_endbr64 {
                        if !ibt {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} emits endbr64 without IBT feature",
                                fm.name
                            )));
                        }
                        if idx > 0 {
                            // Only allowed interior endbr64 is the entry stack-guard signal handler:
                            // preceded by short `jmp` jumping over `endbr64; mov edi, 75; mov eax, 231; syscall`.
                            let is_stack_guard_handler = is_entry
                                && !m.freestanding
                                && insts[idx - 1].insn.mnemonic() == Mnemonic::Jmp
                                && idx + 3 < insts.len()
                                && insts[idx + 1].insn.mnemonic() == Mnemonic::Mov
                                && insts[idx + 1].insn.immediate32() as u64
                                    == STACK_OVERFLOW_EXIT_CODE
                                && insts[idx + 2].insn.mnemonic() == Mnemonic::Mov
                                && insts[idx + 2].insn.immediate32() as u64 == X86_EXIT_GROUP
                                && insts[idx + 3].insn.mnemonic() == Mnemonic::Syscall;
                            if !is_stack_guard_handler {
                                return Err(EncodeError::cf(format!(
                                    "x86-64 function {} has spurious interior endbr64 at offset {:#x}",
                                    fm.name,
                                    mi.at - fm.offset
                                )));
                            }
                        }
                    }

                    let is_indirect_cf = matches!(
                        mi.insn.flow_control(),
                        FlowControl::IndirectCall | FlowControl::IndirectBranch
                    );
                    if is_indirect_cf {
                        indirect_count += 1;
                        let rel_off = mi.at - fm.offset;
                        if let Some(ext) = fext
                            && !ext.indirect.contains_key(&rel_off)
                        {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} has unguarded indirect {:?} at offset {rel_off:#x} not in FuncMapExt.indirect",
                                fm.name,
                                mi.insn.mnemonic()
                            )));
                        }
                    }

                    if shstk {
                        let mn = mi.insn.mnemonic();
                        // Reject forbidden shadow-stack manipulation instructions.
                        if matches!(
                            mn,
                            Mnemonic::Wrssq
                                | Mnemonic::Wrssd
                                | Mnemonic::Wrussq
                                | Mnemonic::Wrussd
                                | Mnemonic::Rstorssp
                                | Mnemonic::Saveprevssp
                                | Mnemonic::Setssbsy
                                | Mnemonic::Clrssbsy
                        ) {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} violates +shstk with {:?} at {:#x}",
                                fm.name,
                                mn,
                                mi.at - fm.offset
                            )));
                        }
                        // Reject `push ...; ret` ROP return-address forge gadgets.
                        if mn == Mnemonic::Ret
                            && idx > 0
                            && insts[idx - 1].insn.mnemonic() == Mnemonic::Push
                        {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} violates +shstk return-address discipline (push; ret) at {:#x}",
                                fm.name,
                                mi.at - fm.offset
                            )));
                        }
                        // Reject overwriting [rsp] immediately before `ret`.
                        if mn == Mnemonic::Ret
                            && idx > 0
                            && insts[idx - 1].insn.mnemonic() == Mnemonic::Mov
                            && insts[idx - 1].insn.op0_kind() == OpKind::Memory
                            && insts[idx - 1].insn.memory_base() == Register::RSP
                            && insts[idx - 1].insn.memory_index() == Register::None
                            && insts[idx - 1].insn.memory_displacement64() == 0
                        {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} violates +shstk by overwriting [rsp] before ret at {:#x}",
                                fm.name,
                                mi.at - fm.offset
                            )));
                        }
                        // Reject `jmp [rsp]` or `pop r; jmp r` return-address hijack.
                        if is_indirect_cf
                            && mi.insn.mnemonic() == Mnemonic::Jmp
                            && ((mi.insn.op0_kind() == OpKind::Memory
                                && mi.insn.memory_base() == Register::RSP
                                && mi.insn.memory_displacement64() == 0)
                                || (idx > 0
                                    && insts[idx - 1].insn.mnemonic() == Mnemonic::Pop
                                    && mi.insn.op0_kind() == OpKind::Register
                                    && insts[idx - 1].insn.op0_register()
                                        == mi.insn.op0_register()))
                        {
                            return Err(EncodeError::cf(format!(
                                "x86-64 function {} violates +shstk with return-address indirect jmp at {:#x}",
                                fm.name,
                                mi.at - fm.offset
                            )));
                        }
                    }
                }

                if fext.is_none() {
                    let allowed_indirect = fn_by_name
                        .get(fm.name.as_str())
                        .map(|f| {
                            f.blocks
                                .iter()
                                .flat_map(|b| b.insts.iter())
                                .filter(|i| matches!(i.op, Opcode::CallIndirect))
                                .count()
                        })
                        .unwrap_or(0);
                    if indirect_count > allowed_indirect {
                        return Err(EncodeError::cf(format!(
                            "x86-64 function {} has {indirect_count} indirect branches/calls (allowed {allowed_indirect})",
                            fm.name
                        )));
                    }
                }
                Ok(())
            })
            .collect();
        checks?;
    }

    for f in &m.functions {
        let h = f.hash();
        let mut pv = PassValidation::new(STAGE_CF_PROTECT, &f.name, h, h);
        pv.add_claim(REL_CHECKED, None);
        report.validation.push(pv);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Standalone Claim Checkers (`decoded`, `wasm-validated`, + `hi_mir`)
// ---------------------------------------------------------------------------

/// Re-checks a `"decoded"` claim payload by verifying the BLAKE2b-256 hash of
/// the machine bytes matches `after_hash`, decoding every instruction using the
/// target's real Rust ISA decoder, and verifying all intra-function branch
/// targets land on valid instruction boundaries.
pub fn check_decoded_payload(
    _before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    let mut parts = payload.split(|&b| b == 0);
    let target_bytes = parts
        .next()
        .ok_or_else(|| CertError::External("decoded claim: missing target".into()))?;
    let hex_bytes = parts
        .next()
        .ok_or_else(|| CertError::External("decoded claim: missing code hex".into()))?;
    let reloc_bytes = parts.next().unwrap_or(&[]);

    let target = std::str::from_utf8(target_bytes)
        .map_err(|_| CertError::External("decoded claim: invalid target utf8".into()))?;
    let code = hex::decode(hex_bytes)
        .map_err(|e| CertError::External(format!("decoded claim: invalid hex: {e}")))?;

    if !after_hash.is_zero() && Hash::bytes(&code) != after_hash {
        return Err(CertError::External(
            "decoded claim: machine code hash mismatch".into(),
        ));
    }

    let mut cross_offsets = HashSet::new();
    if !reloc_bytes.is_empty() {
        let s = std::str::from_utf8(reloc_bytes)
            .map_err(|_| CertError::External("decoded claim: invalid relocs utf8".into()))?;
        for tok in s.split(',') {
            if !tok.is_empty() {
                let off: usize = tok.parse().map_err(|e| {
                    CertError::External(format!("decoded claim: bad offset {tok:?}: {e}"))
                })?;
                cross_offsets.insert(off);
            }
        }
    }

    let fm = FuncMap {
        name: "claim".to_owned(),
        offset: 0,
        size: code.len(),
    };
    let len = code.len();
    match target {
        "x86_64" => {
            let insts = decode_x86_64(&code, 0, len)
                .map_err(|e| CertError::External(e.to_string()))?;
            let bounds: HashSet<usize> = insts.iter().map(|i| i.at).collect();
            for mi in &insts {
                if let Some(t) = mi.target {
                    if cross_offsets.contains(&mi.at) {
                        continue;
                    }
                    if t >= len || !bounds.contains(&t) {
                        return Err(CertError::External(format!(
                            "decoded x86-64: branch at {:#x} targets {:#x} outside boundaries",
                            mi.at, t
                        )));
                    }
                }
            }
        }
        "aarch64" => {
            let insts = decode_aarch64(&code, 0, len)
                .map_err(|e| CertError::External(e.to_string()))?;
            let bounds: HashSet<usize> = insts.iter().map(|i| i.at).collect();
            for mi in &insts {
                if let Some(t) = mi.target {
                    if cross_offsets.contains(&mi.at) {
                        continue;
                    }
                    if t >= len || !bounds.contains(&t) {
                        return Err(CertError::External(format!(
                            "decoded aarch64: branch at {:#x} targets {:#x} outside boundaries",
                            mi.at, t
                        )));
                    }
                }
            }
        }
        "riscv64" => {
            let insts = decode_riscv64(&code, 0, len)
                .map_err(|e| CertError::External(e.to_string()))?;
            let bounds: HashSet<usize> = insts.iter().map(|i| i.at).collect();
            for mi in &insts {
                if let Some(t) = mi.target {
                    if cross_offsets.contains(&mi.at) {
                        continue;
                    }
                    if t >= len || !bounds.contains(&t) {
                        return Err(CertError::External(format!(
                            "decoded riscv64: branch at {:#x} targets {:#x} outside boundaries",
                            mi.at, t
                        )));
                    }
                }
            }
        }
        "bpf" => {
            let insts = decode_bpf(&code, 0, len)
                .map_err(|e| CertError::External(e.to_string()))?;
            let bounds: HashSet<usize> = insts.iter().map(|i| i.at).collect();
            for mi in &insts {
                if let Some(t) = mi.target {
                    if cross_offsets.contains(&mi.at) {
                        continue;
                    }
                    if t >= len || !bounds.contains(&t) {
                        return Err(CertError::External(format!(
                            "decoded bpf: branch at {:#x} targets {:#x} outside boundaries",
                            mi.at, t
                        )));
                    }
                }
            }
        }
        "wasm32" | "wasm64" => {
            validate_wasm_binary(&code).map_err(|e| CertError::External(e.to_string()))?;
        }
        other => {
            let _ = fm;
            return Err(CertError::External(format!(
                "decoded claim: unsupported target {other:?}"
            )));
        }
    }
    Ok(())
}

/// Re-checks a `"wasm-validated"` claim payload by verifying the BLAKE2b-256
/// digest matches `after_hash` and running `wasmparser::Validator` under the
/// Axiom A13 feature set.
pub fn check_wasm_validated_payload(
    _before_hash: Hash,
    after_hash: Hash,
    payload: &[u8],
) -> Result<(), CertError> {
    if payload.is_empty() {
        return Err(CertError::External(
            "wasm-validated claim: empty payload".into(),
        ));
    }
    if !after_hash.is_zero() && Hash::bytes(payload) != after_hash {
        return Err(CertError::External(
            "wasm-validated claim: module hash mismatch".into(),
        ));
    }
    validate_wasm_binary(payload).map_err(|e| CertError::External(e.to_string()))
}

/// Returns the complete [`hi_cert::CheckerMap`] combining all `hi_mir` claim
/// checkers with `hi-encode`'s `"decoded"` and `"wasm-validated"` checkers.
pub fn all_claim_checkers() -> CheckerMap {
    let mut map = hi_mir::claim_checkers();
    map.insert(REL_DECODED.to_owned(), claim_checker(check_decoded_payload));
    map.insert(
        REL_WASM_VALIDATED.to_owned(),
        claim_checker(check_wasm_validated_payload),
    );
    map
}
