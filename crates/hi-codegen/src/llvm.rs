//! Textual LLVM IR Emitter (`--backend=llvm`) for Linux `x86_64`, `aarch64`,
//! and `riscv64`, lowering post-`hi_mir::lower` SSA [`hi_mir::Module`]s with
//! inline-asm Linux syscalls, `@hi.rodata`, `@hi.bss`, `@hi.arena*`, module-level
//! startup/trap runtime assembly, and optional `llc` object compilation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::process::Command;

use hi_hash::Hash;
use hi_manifest::{ELF_MANIFEST_SECTION, ELF_NOTE_NAME, ELF_NOTE_TYPE, encode_elf_note_le};
use hi_mir::{
    ATOMIC_ADD, ATOMIC_CAS, ATOMIC_GET, ATOMIC_SET, Block, CConv, Class, Cond, DIV_ZERO_EXIT_CODE,
    Features, Function, Inst, Module, OVERFLOW_EXIT_CODE, Opcode, STACK_OVERFLOW_EXIT_CODE,
    Signature, Target, Term, TermKind, Value, decode_strided_vector_program, vector_lanes,
};
use object::elf;

use crate::ForeignInput;
use crate::error::CodegenError;
use crate::link::{
    LinkObject, LinkSection, SymSection, VARIANT1_ARENA_RECORD_OFFSET, X86_ARENA_RECORD_OFFSET,
};
use crate::targets::{TargetSpec, lookup_target, symbol_name};

const ARENA_RESERVE: u64 = 1 << 36;
const ARENA_MINIMUM: u64 = 4 << 20;
const MMAP_PROT: u64 = 0x3; // PROT_READ | PROT_WRITE
const MMAP_FLAGS: u64 = 0x4022; // MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE
const MMAP_ANON_FLAGS: u64 = 0x22; // MAP_PRIVATE | MAP_ANONYMOUS
const ALT_STACK_BYTES: u64 = 64 << 10;
const ALLOC_TRAP_CODE: u64 = 71;
const THREAD_STACK_BYTES: u64 = 8 << 20;
const CLONE_FLAGS: u64 =
    0x100 | 0x200 | 0x400 | 0x800 | 0x10000 | 0x40000 | 0x100000 | 0x200000;
const CLONE_SET_TLS: u64 = 0x80000;
const FUTEX_WAIT: u64 = 0;

const X86_EXIT_GROUP: u64 = 231;
const X86_EXIT_THREAD: u64 = 60;
const X86_ARCH_PRCTL: u64 = 158;
const X86_SIGALTSTACK: u64 = 131;
const X86_RT_SIGACTION: u64 = 13;
const ARCH_SET_FS: u64 = 0x1002;
const GENERIC_EXIT_GROUP: u64 = 94;
const GENERIC_EXIT: u64 = 93;
const GENERIC_MMAP: u64 = 222;
const GENERIC_CLONE: u64 = 220;
const GENERIC_FUTEX: u64 = 98;
const GENERIC_SIGALTSTACK: u64 = 132;
const GENERIC_RT_SIGACTION: u64 = 134;
const SIG_SEGV: u64 = 11;
const SIG_BUS: u64 = 7;
const SA_ONSTACK: u64 = 0x0800_0000;
const SA_ONSTACK_RESTORER: u64 = 0x0c00_0000;
const RT_FLUSH: &str = "hi%flush";

#[derive(Clone, Copy)]
struct LlvmTarget {
    triple: &'static str,
    layout: &'static str,
    syscall: &'static str,
    constraints: &'static str,
    tailcc: bool,
    base_features: &'static [&'static str],
}

fn llvm_target_of(target: Target) -> Option<LlvmTarget> {
    match target {
        Target::X86_64 => Some(LlvmTarget {
            triple: "x86_64-unknown-linux-gnu",
            layout: "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
            syscall: "syscall",
            constraints: "={rax},{rax},{rdi},{rsi},{rdx},{r10},{r8},{r9},~{rcx},~{r11},~{memory}",
            tailcc: true,
            base_features: &[],
        }),
        Target::AArch64 => Some(LlvmTarget {
            triple: "aarch64-unknown-linux-gnu",
            layout: "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
            syscall: "svc #0",
            constraints: "={x0},{x8},{x0},{x1},{x2},{x3},{x4},{x5},~{memory}",
            tailcc: true,
            base_features: &[],
        }),
        Target::RiscV64 => Some(LlvmTarget {
            triple: "riscv64-unknown-linux-gnu",
            layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
            syscall: "ecall",
            constraints: "={x10},{x17},{x10},{x11},{x12},{x13},{x14},{x15},~{memory}",
            tailcc: false,
            base_features: &["m", "a", "f", "d", "c"],
        }),
        _ => None,
    }
}

/// One extracted `.text` symbol from an ELF64 relocatable object compiled by `llc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlvmTextSymbol {
    pub name: String,
    pub offset: u64,
    pub size: u64,
}

/// Extracts the `.text` bytes and all defined `.text` symbols from an ELF64
/// relocatable object produced by [`compile_llvm_to_object`], sorted by
/// `(offset, name)`, for machine-code lifting (`hi-encode::lift_llvm::validate_llvm_object`).
pub fn extract_llvm_text_symbols(
    obj_bytes: &[u8],
) -> Result<(Vec<u8>, Vec<LlvmTextSymbol>), CodegenError> {
    let obj = LinkObject::read_elf("llvm.o", obj_bytes)?;
    let text_idx = obj
        .section_index(".text")
        .ok_or_else(|| CodegenError::codegen("LLVM object has no .text section"))?;
    let text = obj.sections[text_idx].data.clone();
    let text_len = text.len() as u64;

    let mut syms: Vec<LlvmTextSymbol> = obj
        .symbols
        .iter()
        .filter(|s| {
            !s.name.is_empty()
                && !s.name.starts_with(".L")
                && s.sym_type != elf::STT_SECTION.0
                && s.sym_type != elf::STT_FILE.0
                && s.section == SymSection::Section(text_idx)
        })
        .map(|s| LlvmTextSymbol {
            name: s.name.clone(),
            offset: s.value,
            size: s.size,
        })
        .collect();
    syms.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.name.cmp(&b.name)));

    // Infer size from the next symbol offset when st_size is 0.
    for i in 0..syms.len() {
        if syms[i].size == 0 {
            let next = syms
                .get(i + 1)
                .map_or(text_len, |n| n.offset)
                .max(syms[i].offset);
            syms[i].size = next - syms[i].offset;
        }
    }

    Ok((text, syms))
}

/// Maps each MIR function name to its emitted ELF object symbol name in the LLVM path.
#[must_use]
pub fn llvm_symbols(module: &Module) -> BTreeMap<String, String> {
    module
        .functions
        .iter()
        .map(|f| (f.name.clone(), llvm_symbol(module, &f.name)))
        .collect()
}

fn llvm_symbol(module: &Module, name: &str) -> String {
    if !module.entry.is_empty() && name == module.entry {
        "hi.entry".to_owned()
    } else if let Some(f) = module.function(name)
        && let Some(cc) = &f.c
        && !cc.symbol.is_empty()
    {
        cc.symbol.clone()
    } else if let Some(sig) = module.external.get(name)
        && let Some(cc) = &sig.c
        && !cc.symbol.is_empty()
    {
        cc.symbol.clone()
    } else {
        symbol_name(name, &module.entry)
    }
}

fn llvm_func_name(module: &Module, name: &str) -> String {
    format!("@\"{}\"", llvm_escape_ident(&llvm_symbol(module, name)))
}

fn is_fp_reg(target: Target, color: i32) -> bool {
    if color < 0 {
        return false;
    }
    match target {
        Target::X86_64 => color >= 16,
        Target::AArch64 | Target::RiscV64 => color >= 32,
        _ => false,
    }
}

fn c_ret_llvm_type(target: Target, sig: &Signature, cc: &CConv) -> String {
    if cc.results.is_empty() {
        return "void".to_owned();
    }
    if cc.ret_buf >= 0 && cc.results.len() > 1 {
        let fields: Vec<&str> = cc
            .results
            .iter()
            .map(|&r| if is_fp_reg(target, r) { "double" } else { "i64" })
            .collect();
        return format!("{{ {} }}", fields.join(", "));
    }
    if is_fp_reg(target, cc.results[0]) || sig.result == Class::Float {
        "double".to_owned()
    } else {
        "i64".to_owned()
    }
}

fn c_arg_is_float(target: Target, sig: &Signature, cc: &CConv, idx: usize) -> bool {
    sig.params.get(idx) == Some(&Class::Float)
        || cc.locs.get(idx).is_some_and(|&r| is_fp_reg(target, r))
}

fn llvm_escape_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            let _ = write!(out, "\\{b:02X}");
        }
    }
    out
}

fn llvm_cc(module: &Module, lt: LlvmTarget, name: &str) -> &'static str {
    if (!module.entry.is_empty() && name == module.entry)
        || !lt.tailcc
        || module.function(name).is_some_and(|f| f.c.is_some())
        || module.external.get(name).is_some_and(|s| s.c.is_some())
    {
        ""
    } else {
        "tailcc "
    }
}

fn spawn_targets(module: &Module) -> Vec<String> {
    let mut out = Vec::new();
    for f in &module.functions {
        for blk in &f.blocks {
            for inst in &blk.insts {
                if inst.op == Opcode::Spawn && !out.contains(&inst.target) {
                    out.push(inst.target.clone());
                }
            }
        }
    }
    out.sort();
    out
}

fn llvm_spawn_helper(idx: usize) -> String {
    format!("hi.spawn.{idx}")
}

fn llvm_uniform_arity(module: &Module) -> Result<usize, CodegenError> {
    let mut n = 0usize;
    for f in &module.functions {
        if f.name != module.entry {
            n = n.max(f.params.len());
        }
        for blk in &f.blocks {
            for inst in &blk.insts {
                if inst.op == Opcode::CallIndirect {
                    let sig = Signature::parse_sig_text(&inst.target)
                        .map_err(|e| CodegenError::codegen(format!("llvm: {e}")))?;
                    n = n.max(sig.params.len());
                }
            }
        }
    }
    Ok(n)
}

/// Lowers a post-`hi_mir::lower` SSA [`Module`] to valid textual LLVM IR for
/// Linux `x86_64`, `aarch64`, or `riscv64`.
///
/// When `manifest` is `Some(bytes)`, embeds `.note.hilang.manifest` via module
/// assembly so the compiled object carries the artifact manifest directly.
pub fn emit_llvm_ir(
    module: &Module,
    triple: &str,
    manifest: Option<&[u8]>,
) -> Result<String, CodegenError> {
    let spec = lookup_target(triple)?;
    if spec.freestanding || !spec.is_native() {
        return Err(CodegenError::codegen(format!(
            "the LLVM path builds Linux programs; {triple} uses the custom backend"
        )));
    }
    let lt = llvm_target_of(spec.target).ok_or_else(|| CodegenError::UnsupportedTarget {
        triple: triple.to_owned(),
    })?;

    let spawns = spawn_targets(module);
    let threads = !spawns.is_empty();
    let uses_profile = module.profile_bytes > 0
        || module.functions.iter().any(|f| {
            f.blocks
                .iter()
                .any(|blk| blk.insts.iter().any(|i| i.op == Opcode::ProfileBase))
        });
    let uniform = if lt.tailcc {
        None
    } else {
        Some(llvm_uniform_arity(module)?)
    };

    let mut b = String::with_capacity(4096);
    b.push_str("; HILANG — LLVM IR from the backend's optimized SSA MIR\n");
    b.push_str("source_filename = \"hilang\"\n");
    let _ = writeln!(b, "target datalayout = \"{}\"", lt.layout);
    let _ = writeln!(b, "target triple = \"{}\"\n", lt.triple);

    let symbols = llvm_symbols(module);
    let (mut asm, decl) = llvm_runtime_asm(module, spec.target, &symbols, &spawns, uniform.unwrap_or(0));
    if let Some(m) = manifest {
        asm.push_str(&note_asm(m));
    }
    write_module_asm(&mut b, &asm);

    let rodata: &[u8] = if module.rodata.bytes.is_empty() {
        &[0]
    } else {
        &module.rodata.bytes
    };
    let _ = writeln!(
        b,
        "@hi.rodata = internal unnamed_addr constant [{} x i8] c\"{}\", align 8",
        rodata.len(),
        llvm_bytes(rodata)
    );
    if module.rodata.bss_size > 0 {
        let _ = writeln!(
            b,
            "@hi.bss = internal global [{} x i8] zeroinitializer, align 8",
            module.rodata.bss_size
        );
    }
    if uses_profile {
        let prof_size = module.profile_bytes.max(8);
        let _ = writeln!(
            b,
            "@hi.profile = internal global [{prof_size} x i8] zeroinitializer, align 8"
        );
    }
    b.push_str("@hi.args = internal global ptr null\n");
    if threads {
        b.push_str("@hi.arena = internal global [2 x i64] zeroinitializer, align 16\n\n");
    } else {
        b.push_str("@hi.arena.ptr = internal global i64 0\n@hi.arena.end = internal global i64 0\n\n");
    }

    write_llvm_runtime_decls(&mut b, module, &decl, &spawns, threads, uses_profile);

    for func in &module.functions {
        write_llvm_function(&mut b, module, func, spec, lt, uniform, &spawns, threads)
            .map_err(|e| match e {
                CodegenError::UntranslatedLlvmOp { .. } => e,
                other => CodegenError::codegen(format!("llvm: {}: {other}", func.name)),
            })?;
    }

    let feats = llvm_features_attr(lt.base_features, &module.cpu.names());
    let _ = writeln!(b, "attributes #0 = {{ nounwind {feats}}}");
    let _ = writeln!(b, "attributes #1 = {{ noreturn nounwind {feats}}}");

    if spec.target == Target::X86_64 {
        let mut flags = Vec::new();
        if module.cpu.contains(Features::IBT) {
            flags.push("!{i32 8, !\"cf-protection-branch\", i32 1}");
        }
        if module.cpu.contains(Features::SHSTK) {
            flags.push("!{i32 8, !\"cf-protection-return\", i32 1}");
        }
        if !flags.is_empty() {
            let refs: Vec<String> = (0..flags.len()).map(|i| format!("!{i}")).collect();
            let _ = writeln!(b, "\n!llvm.module.flags = !{{{}}}", refs.join(", "));
            for (i, flag) in flags.iter().enumerate() {
                let _ = writeln!(b, "!{i} = {flag}");
            }
        }
    }

    Ok(b)
}

/// Compiles textual LLVM IR into a relocatable ELF64 object (`.o`) using `llc`
/// with deterministic validation flags (`-disable-tail-duplicate`, `-disable-lsr`,
/// and `-mattr=-relax` on RISC-V), directly linkable with
/// [`crate::link::LinkObject::read_elf`] and [`crate::link::link_objects`].
pub fn compile_llvm_to_object(ir: &[u8], triple: &str) -> Result<Vec<u8>, CodegenError> {
    let spec = lookup_target(triple)?;
    let lt = llvm_target_of(spec.target).ok_or_else(|| CodegenError::UnsupportedTarget {
        triple: triple.to_owned(),
    })?;

    let tmp_dir = std::env::temp_dir().join(format!(
        "hilang-llvm-{}-{}",
        std::process::id(),
        Hash::bytes(ir).short_hex()
    ));
    std::fs::create_dir_all(&tmp_dir)?;
    let ll_path = tmp_dir.join("module.ll");
    let obj_path = tmp_dir.join("module.o");
    std::fs::write(&ll_path, ir)?;

    let mut args = vec![
        "-O3".to_owned(),
        "-filetype=obj".to_owned(),
        "-relocation-model=pic".to_owned(),
        "-disable-tail-duplicate".to_owned(),
        "-disable-lsr".to_owned(),
        format!("-mtriple={}", lt.triple),
    ];
    if spec.target == Target::RiscV64 {
        args.push("-mattr=-relax".to_owned());
    }

    let result = Command::new("llc")
        .args(&args)
        .arg(&ll_path)
        .arg("-o")
        .arg(&obj_path)
        .output();

    let out = match result {
        Ok(o) if o.status.success() => std::fs::read(&obj_path).map_err(CodegenError::Io),
        Ok(o) => Err(CodegenError::LlvmToolFailed {
            tool: "llc".to_owned(),
            message: String::from_utf8_lossy(&o.stderr).into_owned(),
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(CodegenError::MissingLlvmTool {
            tool: "llc".to_owned(),
        }),
        Err(e) => Err(CodegenError::Io(e)),
    };

    let _ = std::fs::remove_dir_all(&tmp_dir);
    out
}

/// Links an ELF64 object produced by [`compile_llvm_to_object`] into a static
/// PIE (`emit == "elf"`) or combined relocatable object (`emit == "obj"`),
/// attaching `.note.hilang.manifest` (if not already present) and a deterministic
/// GNU build-id (`build_id`, defaulting to `Hash::bytes(manifest)` when zero).
///
/// Uses `ld.lld` when available on `PATH` and no foreign C inputs require
/// `hilang-crt.o`, falling back cleanly to [`crate::link_artifact`].
pub fn link_llvm_object(
    obj: &[u8],
    triple: &str,
    emit: &str,
    manifest: &[u8],
    build_id: Hash,
    foreign: &[ForeignInput<'_>],
) -> Result<Vec<u8>, CodegenError> {
    let spec = lookup_target(triple)?;
    if spec.freestanding || !spec.is_native() {
        return Err(CodegenError::codegen(format!(
            "the LLVM path builds Linux programs; {triple} uses the custom backend"
        )));
    }
    let _ = llvm_target_of(spec.target).ok_or_else(|| CodegenError::UnsupportedTarget {
        triple: triple.to_owned(),
    })?;

    let effective_id = if build_id.is_zero() {
        Hash::bytes(manifest)
    } else {
        build_id
    };

    let parsed = LinkObject::read_elf("llvm.o", obj)?;
    let has_manifest = parsed.section_index(ELF_MANIFEST_SECTION).is_some();

    let with_manifest_bytes = || -> Result<Vec<u8>, CodegenError> {
        if has_manifest {
            return Ok(obj.to_vec());
        }
        let mut copy = parsed.clone();
        copy.add_section(LinkSection {
            name: ELF_MANIFEST_SECTION.to_owned(),
            sh_type: elf::SHT_NOTE.0,
            flags: 0,
            data: encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, manifest),
            size: 0,
            align: 4,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        copy.write_elf()
    };

    if foreign.is_empty() && matches!(emit, "elf" | "obj") {
        let tmp_dir = std::env::temp_dir().join(format!(
            "hilang-lld-{}-{}",
            std::process::id(),
            Hash::bytes(obj).short_hex()
        ));
        std::fs::create_dir_all(&tmp_dir)?;
        let code_path = tmp_dir.join("m.o");
        let out_path = tmp_dir.join("out");
        std::fs::write(&code_path, obj)?;

        let mut inputs = vec![code_path];
        if !has_manifest {
            let mut note_obj =
                LinkObject::new("note.o", spec.machine, spec.osabi, spec.elf_flags);
            note_obj.add_section(LinkSection {
                name: ELF_MANIFEST_SECTION.to_owned(),
                sh_type: elf::SHT_NOTE.0,
                flags: 0,
                data: encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, manifest),
                size: 0,
                align: 4,
                entsize: 0,
                relocs: Vec::new(),
                is_rel: false,
            });
            let note_path = tmp_dir.join("note.o");
            std::fs::write(&note_path, note_obj.write_elf()?)?;
            inputs.push(note_path);
        }

        let mut cmd = Command::new("ld.lld");
        if emit == "obj" {
            cmd.arg("-r").arg("-o").arg(&out_path);
        } else {
            let id_flag = format!("--build-id=0x{}", effective_id.to_hex());
            cmd.args([
                "-static",
                "-pie",
                "--no-dynamic-linker",
                &id_flag,
                "-z",
                "noexecstack",
                "-e",
                "_start",
            ])
            .arg("-o")
            .arg(&out_path);
        }
        for inp in &inputs {
            cmd.arg(inp);
        }

        let lld_res = cmd.output();
        let out = match lld_res {
            Ok(o) if o.status.success() => Some(std::fs::read(&out_path).map_err(CodegenError::Io)),
            Ok(o) => Some(Err(CodegenError::LlvmToolFailed {
                tool: "ld.lld".to_owned(),
                message: String::from_utf8_lossy(&o.stderr).into_owned(),
            })),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => Some(Err(CodegenError::Io(e))),
        };
        let _ = std::fs::remove_dir_all(&tmp_dir);
        if let Some(res) = out {
            return res;
        }
    }

    // Fallback to deterministic internal static linker (`link_artifact`).
    let obj_with_manifest = with_manifest_bytes()?;
    if emit == "obj" {
        return Ok(obj_with_manifest);
    }
    crate::link_artifact(triple, &[("llvm.o", &obj_with_manifest)], foreign)
}

fn write_module_asm(b: &mut String, asm: &str) {
    if asm.is_empty() {
        return;
    }
    for line in asm.trim_end_matches('\n').split('\n') {
        let cleaned = line.replace('\t', " ");
        let _ = writeln!(b, "module asm \"{}\"", llvm_bytes(cleaned.as_bytes()));
    }
    b.push('\n');
}

fn note_asm(manifest: &[u8]) -> String {
    let note = encode_elf_note_le(ELF_NOTE_NAME, ELF_NOTE_TYPE, manifest);
    let mut b = String::new();
    let _ = writeln!(b, ".pushsection {ELF_MANIFEST_SECTION},\"\",@note");
    b.push_str(".p2align 2\n");
    for chunk in note.chunks(32) {
        b.push_str(".byte ");
        for (i, &byte) in chunk.iter().enumerate() {
            if i > 0 {
                b.push(',');
            }
            let _ = write!(b, "{byte}");
        }
        b.push('\n');
    }
    b.push_str(".popsection\n");
    b
}

fn llvm_bytes(data: &[u8]) -> String {
    let mut b = String::with_capacity(data.len());
    for &c in data {
        if (0x20..0x7f).contains(&c) && c != b'"' && c != b'\\' {
            b.push(c as char);
        } else {
            let _ = write!(b, "\\{c:02X}");
        }
    }
    b
}

fn llvm_sys_call(lt: LlvmTarget, number: u64, args: &[String]) -> String {
    let mut regs = Vec::with_capacity(7);
    regs.push(format!("i64 {number}"));
    for a in args {
        regs.push(format!("i64 {a}"));
    }
    while regs.len() < 7 {
        regs.push("i64 0".to_owned());
    }
    format!(
        "call i64 asm sideeffect \"{}\", \"{}\"({})",
        llvm_bytes(lt.syscall.as_bytes()),
        llvm_bytes(lt.constraints.as_bytes()),
        regs.join(", ")
    )
}

fn write_llvm_runtime_decls(
    b: &mut String,
    module: &Module,
    decl: &str,
    spawns: &[String],
    threads: bool,
    uses_profile: bool,
) {
    let lanes = vector_lanes(module.target, module.cpu).max(1);
    b.push_str(decl);

    // Declare external C / foreign symbols referenced by the module.
    let mut declared_ext: HashSet<String> = HashSet::new();
    for (name, sig) in &module.external {
        let sym = sig.link_symbol(name).to_owned();
        if !declared_ext.insert(sym.clone()) {
            continue;
        }
        let escaped = llvm_escape_ident(&sym);
        if let Some(cc) = &sig.c {
            let ret_ty = c_ret_llvm_type(module.target, sig, cc);
            let params_str = if cc.vector_args >= 0 {
                "...".to_owned()
            } else {
                let mut ptys = Vec::new();
                for i in 0..sig.params.len() {
                    if i as i32 == cc.ret_buf {
                        continue;
                    }
                    ptys.push(if c_arg_is_float(module.target, sig, cc, i) {
                        "double"
                    } else {
                        "i64"
                    });
                }
                ptys.join(", ")
            };
            let _ = writeln!(b, "declare {ret_ty} @\"{escaped}\"({params_str}) #0");
        } else {
            let ret_ty = llvm_class_ty(sig.result);
            let ptys: Vec<&str> = sig.params.iter().map(|&c| llvm_class_ty(c)).collect();
            let _ = writeln!(b, "declare {ret_ty} @\"{escaped}\"({}) #0", ptys.join(", "));
        }
    }

    let _ = writeln!(
        b,
        "declare double @llvm.sqrt.f64(double)\n\
         declare i64 @llvm.fptosi.sat.i64.f64(double)\n\
         declare i64 @llvm.ctpop.i64(i64)\n\
         declare i64 @llvm.ctlz.i64(i64, i1)\n\
         declare i64 @llvm.cttz.i64(i64, i1)\n\
         declare void @llvm.prefetch.p0(ptr, i32, i32, i32)\n\
         declare <{lanes} x double> @llvm.sqrt.v{lanes}f64(<{lanes} x double>)\n"
    );
    if threads && module.target != Target::X86_64 {
        b.push_str("declare ptr @llvm.thread.pointer()\n\n");
    }

    let mut used = vec!["ptr @\"hi.entry\"".to_owned(), "ptr @hi.args".to_owned()];
    if threads {
        used.push("ptr @hi.arena".to_owned());
    } else {
        used.push("ptr @hi.arena.ptr".to_owned());
        used.push("ptr @hi.arena.end".to_owned());
    }
    if uses_profile {
        used.push("ptr @hi.profile".to_owned());
    }
    for func in &module.functions {
        if func.name == RT_FLUSH
            || spawns.iter().any(|s| s == &func.name)
            || func.c.is_some()
            || module.exports.iter().any(|e| e == &func.name)
        {
            used.push(format!("ptr {}", llvm_func_name(module, &func.name)));
        }
    }
    let _ = writeln!(
        b,
        "@llvm.compiler.used = appending global [{} x ptr] [{}], section \"llvm.metadata\"\n",
        used.len(),
        used.join(", ")
    );
}

fn llvm_class_ty(c: Class) -> &'static str {
    match c {
        Class::Int => "i64",
        Class::Float => "double",
    }
}

fn tail_call_index(module: &Module, func: &Function, blk: &Block) -> Option<usize> {
    if func.c.is_some() || blk.term.kind != TermKind::Return || blk.insts.is_empty() {
        return None;
    }
    let idx = blk.insts.len() - 1;
    let last = &blk.insts[idx];
    if last.op == Opcode::Call
        && module
            .signature(&last.target)
            .is_some_and(|s| s.c.is_some())
    {
        return None;
    }
    if matches!(last.op, Opcode::Call | Opcode::CallIndirect)
        && !last.dst.is_none()
        && blk.term.value == last.dst
    {
        Some(idx)
    } else {
        None
    }
}

fn vector_label(base: &str, n: usize, part: &str) -> String {
    format!("{base}.v{n}.{part}")
}

struct LlvmFunc<'a> {
    b: &'a mut String,
    module: &'a Module,
    func: &'a Function,
    spec: &'a TargetSpec,
    lt: LlvmTarget,
    uniform: Option<usize>,
    spawns: &'a [String],
    threads: bool,
    tmp: usize,
    lbl: HashMap<String, String>,
    end: HashMap<String, String>,
    base: String,
    cur: String,
    vectors: usize,
    data: HashMap<String, usize>,
    static_bss: HashMap<String, usize>,
    is_tail: bool,
    tail_result: String,
}

impl<'a> LlvmFunc<'a> {
    fn temp(&mut self) -> String {
        self.tmp += 1;
        format!("%t{}", self.tmp)
    }

    fn val(&self, v: Value) -> String {
        match v {
            Value::VReg(id) => format!("%v{id}"),
            Value::Imm(imm) => format!("{}", imm as i64),
            Value::None | Value::StackSlot(_) => "0".to_owned(),
        }
    }

    fn def(&mut self, inst: &Inst) -> String {
        if let Value::VReg(id) = inst.dst {
            format!("%v{id}")
        } else {
            self.temp()
        }
    }

    fn emit(&mut self, line: &str) {
        self.b.push_str("  ");
        self.b.push_str(line);
        self.b.push('\n');
    }

    fn uniform_fn(&self, name: &str) -> bool {
        self.uniform.is_some()
            && name != self.module.entry
            && self.module.function(name).is_none_or(|f| f.c.is_none())
            && self.module.external.get(name).is_none_or(|s| s.c.is_none())
    }

    fn arena_ptr(&mut self) -> String {
        if !self.threads {
            return "ptr @hi.arena.ptr".to_owned();
        }
        if self.spec.target == Target::X86_64 {
            if self.module.c_runtime {
                let p = self.temp();
                self.emit(&format!(
                    "{p} = getelementptr i8, ptr addrspace(257) null, i64 {X86_ARENA_RECORD_OFFSET}"
                ));
                return format!("ptr addrspace(257) {p}");
            }
            return "ptr addrspace(257) null".to_owned();
        }
        let tp = self.temp();
        self.emit(&format!("{tp} = call ptr @llvm.thread.pointer()"));
        if self.module.c_runtime {
            let p = self.temp();
            self.emit(&format!(
                "{p} = getelementptr i8, ptr {tp}, i64 {VARIANT1_ARENA_RECORD_OFFSET}"
            ));
            return format!("ptr {p}");
        }
        format!("ptr {tp}")
    }

    fn cond(&mut self, c: Cond, a: Value, b: Value) -> String {
        let t = self.temp();
        let av = self.val(a);
        let bv = self.val(b);
        match c {
            Cond::NZ => self.emit(&format!("{t} = icmp ne i64 {av}, 0")),
            Cond::TestZ => {
                let m = self.temp();
                self.emit(&format!("{m} = and i64 {av}, {bv}"));
                self.emit(&format!("{t} = icmp eq i64 {m}, 0"));
            }
            Cond::TestNZ => {
                let m = self.temp();
                self.emit(&format!("{m} = and i64 {av}, {bv}"));
                self.emit(&format!("{t} = icmp ne i64 {m}, 0"));
            }
            _ => {
                let pred = match c {
                    Cond::Eq => "eq",
                    Cond::Ne => "ne",
                    Cond::Lt => "slt",
                    Cond::Le => "sle",
                    Cond::Gt => "sgt",
                    Cond::Ge => "sge",
                    _ => unreachable!(),
                };
                self.emit(&format!("{t} = icmp {pred} i64 {av}, {bv}"));
            }
        }
        t
    }

    fn addr(&mut self, a: Value, b: Value, scale: i64) -> String {
        let mut off = self.val(b);
        if scale != 1 {
            let t = self.temp();
            self.emit(&format!("{t} = mul i64 {off}, {scale}"));
            off = t;
        }
        let sum = self.temp();
        let p = self.temp();
        let av = self.val(a);
        self.emit(&format!("{sum} = add i64 {av}, {off}"));
        self.emit(&format!("{p} = inttoptr i64 {sum} to ptr"));
        p
    }

    fn as_double(&mut self, v: Value) -> String {
        let t = self.temp();
        let vv = self.val(v);
        self.emit(&format!("{t} = bitcast i64 {vv} to double"));
        t
    }

    fn emit_inst(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let a = self.val(inst.a);
        let bv = self.val(inst.b);
        match inst.op {
            Opcode::Phi => {
                let mut incoming = Vec::new();
                for p in inst.phi_args() {
                    let Some(lbl) = self.end.get(&p.pred) else {
                        return Err(CodegenError::codegen(format!(
                            "phi from unknown block {:?}",
                            p.pred
                        )));
                    };
                    incoming.push(format!("[ {}, %{} ]", self.val(p.value), lbl));
                }
                let d = self.def(inst);
                self.emit(&format!("{d} = phi i64 {}", incoming.join(", ")));
            }
            Opcode::Mov => {
                let d = self.def(inst);
                self.emit(&format!("{d} = add i64 {a}, 0"));
            }
            Opcode::LoadParam => {
                let idx = inst.b.as_imm().unwrap_or(0) as usize;
                let d = self.def(inst);
                if self.func.params.get(idx) == Some(&Class::Float)
                    && !self.uniform_fn(&self.func.name)
                {
                    self.emit(&format!("{d} = bitcast double %p{idx} to i64"));
                } else {
                    self.emit(&format!("{d} = add i64 %p{idx}, 0"));
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor => {
                let op = match inst.op {
                    Opcode::Add => "add",
                    Opcode::Sub => "sub",
                    Opcode::Mul => "mul",
                    Opcode::And => "and",
                    Opcode::Or => "or",
                    Opcode::Xor => "xor",
                    _ => unreachable!(),
                };
                let d = self.def(inst);
                self.emit(&format!("{d} = {op} i64 {a}, {bv}"));
            }
            Opcode::AndNot => {
                let n = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{n} = xor i64 {bv}, -1"));
                self.emit(&format!("{d} = and i64 {a}, {n}"));
            }
            Opcode::Shl | Opcode::Sar => {
                let n = self.temp();
                let d = self.def(inst);
                let op = if inst.op == Opcode::Shl { "shl" } else { "ashr" };
                self.emit(&format!("{n} = and i64 {bv}, 63"));
                self.emit(&format!("{d} = {op} i64 {a}, {n}"));
            }
            Opcode::MulHi | Opcode::UMulHi => {
                let (ext, shr) = if inst.op == Opcode::UMulHi {
                    ("zext", "lshr")
                } else {
                    ("sext", "ashr")
                };
                let x = self.temp();
                let y = self.temp();
                let p = self.temp();
                let h = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{x} = {ext} i64 {a} to i128"));
                self.emit(&format!("{y} = {ext} i64 {bv} to i128"));
                self.emit(&format!("{p} = mul i128 {x}, {y}"));
                self.emit(&format!("{h} = {shr} i128 {p}, 64"));
                self.emit(&format!("{d} = trunc i128 {h} to i64"));
            }
            Opcode::Div | Opcode::Mod => {
                let helper = if inst.op == Opcode::Div { "sdiv" } else { "srem" };
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @hi.{helper}(i64 {a}, i64 {bv})"));
            }
            Opcode::AddChecked | Opcode::SubChecked | Opcode::MulChecked => {
                let helper = inst.op.as_str();
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @hi.{helper}(i64 {a}, i64 {bv})"));
            }
            Opcode::SetEq
            | Opcode::SetNe
            | Opcode::SetLt
            | Opcode::SetLe
            | Opcode::SetGt
            | Opcode::SetGe => {
                let c_kind = Cond::of_set_op(inst.op).unwrap();
                let c = self.cond(c_kind, inst.a, inst.b);
                let d = self.def(inst);
                self.emit(&format!("{d} = zext i1 {c} to i64"));
            }
            Opcode::Select => {
                let c = self.cond(inst.cmp, inst.a, inst.b);
                let cv = self.val(inst.c);
                let dv = self.val(inst.d);
                let d = self.def(inst);
                self.emit(&format!("{d} = select i1 {c}, i64 {cv}, i64 {dv}"));
            }
            Opcode::Popcnt => {
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @llvm.ctpop.i64(i64 {a})"));
            }
            Opcode::Clz => {
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @llvm.ctlz.i64(i64 {a}, i1 false)"));
            }
            Opcode::Ctz => {
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @llvm.cttz.i64(i64 {a}, i1 false)"));
            }
            Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
                let op = match inst.op {
                    Opcode::FAdd => "fadd",
                    Opcode::FSub => "fsub",
                    Opcode::FMul => "fmul",
                    Opcode::FDiv => "fdiv",
                    _ => unreachable!(),
                };
                let x = self.as_double(inst.a);
                let y = self.as_double(inst.b);
                let r = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{r} = {op} double {x}, {y}"));
                self.emit(&format!("{d} = bitcast double {r} to i64"));
            }
            Opcode::FSqrt => {
                let x = self.as_double(inst.a);
                let r = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{r} = call double @llvm.sqrt.f64(double {x})"));
                self.emit(&format!("{d} = bitcast double {r} to i64"));
            }
            Opcode::FEq | Opcode::FNe | Opcode::FLt | Opcode::FLe => {
                let pred = match inst.op {
                    Opcode::FEq => "oeq",
                    Opcode::FNe => "une",
                    Opcode::FLt => "olt",
                    Opcode::FLe => "ole",
                    _ => unreachable!(),
                };
                let x = self.as_double(inst.a);
                let y = self.as_double(inst.b);
                let c = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{c} = fcmp {pred} double {x}, {y}"));
                self.emit(&format!("{d} = zext i1 {c} to i64"));
            }
            Opcode::IntToFloat => {
                let r = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{r} = sitofp i64 {a} to double"));
                self.emit(&format!("{d} = bitcast double {r} to i64"));
            }
            Opcode::FloatToInt => {
                let x = self.as_double(inst.a);
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @llvm.fptosi.sat.i64.f64(double {x})"));
            }
            Opcode::Call => {
                let sig = self.module.signature(&inst.target).ok_or_else(|| {
                    CodegenError::codegen(format!("call to unknown function {:?}", inst.target))
                })?;
                if let Some(cc) = &sig.c {
                    self.emit_c_call(inst, &sig, cc)?;
                } else {
                    let cc = llvm_cc(self.module, self.lt, &inst.target);
                    let callee = llvm_func_name(self.module, &inst.target);
                    let u = self.uniform_fn(&inst.target);
                    self.emit_call(inst, cc, &callee, &sig, u)?;
                }
            }
            Opcode::CallIndirect => {
                let sig = Signature::parse_sig_text(&inst.target)
                    .map_err(|e| CodegenError::codegen(e.to_string()))?;
                if sig.params.len() != inst.args.len() {
                    return Err(CodegenError::codegen(format!(
                        "indirect call {:?} with {} arguments",
                        inst.target,
                        inst.args.len()
                    )));
                }
                let p = self.temp();
                self.emit(&format!("{p} = inttoptr i64 {a} to ptr"));
                let cc = llvm_cc(self.module, self.lt, "");
                let u = self.uniform.is_some();
                self.emit_call(inst, cc, &p, &sig, u)?;
            }
            Opcode::FuncAddr => {
                let callee = llvm_func_name(self.module, &inst.target);
                let d = self.def(inst);
                self.emit(&format!("{d} = ptrtoint ptr {callee} to i64"));
            }
            Opcode::Argv => {
                let sp = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{sp} = load ptr, ptr @hi.args"));
                self.emit(&format!("{d} = ptrtoint ptr {sp} to i64"));
            }
            Opcode::Alloc => {
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @hi.alloc(i64 {a})"));
            }
            Opcode::Load => {
                let p = self.addr(inst.a, inst.b, 8);
                let d = self.def(inst);
                self.emit(&format!("{d} = load i64, ptr {p}, align 8"));
            }
            Opcode::Store => {
                let p = self.addr(inst.a, inst.b, 8);
                let cv = self.val(inst.c);
                self.emit(&format!("store i64 {cv}, ptr {p}, align 8"));
            }
            Opcode::LoadByte => {
                let p = self.addr(inst.a, inst.b, 1);
                let c = self.temp();
                let d = self.def(inst);
                self.emit(&format!("{c} = load i8, ptr {p}"));
                self.emit(&format!("{d} = zext i8 {c} to i64"));
            }
            Opcode::StoreByte => {
                let p = self.addr(inst.a, inst.b, 1);
                let c = self.temp();
                let cv = self.val(inst.c);
                self.emit(&format!("{c} = trunc i64 {cv} to i8"));
                self.emit(&format!("store i8 {c}, ptr {p}"));
            }
            Opcode::HeapMark | Opcode::RegionEnter => {
                let ap = self.arena_ptr();
                let d = self.def(inst);
                self.emit(&format!("{d} = load i64, {ap}"));
            }
            Opcode::HeapReset | Opcode::RegionExit => {
                let ap = self.arena_ptr();
                self.emit(&format!("store i64 {a}, {ap}"));
            }
            Opcode::FreeTop => {
                let block = self.temp();
                let hdr = self.temp();
                let n = self.temp();
                let bytes = self.temp();
                let end = self.temp();
                let top = self.temp();
                let last = self.temp();
                let next = self.temp();
                self.emit(&format!("{block} = sub i64 {a}, 8"));
                self.emit(&format!("{hdr} = inttoptr i64 {block} to ptr"));
                self.emit(&format!("{n} = load i64, ptr {hdr}, align 8"));
                self.emit(&format!("{bytes} = shl i64 {n}, 3"));
                self.emit(&format!("{end} = add i64 {a}, {bytes}"));
                let ap = self.arena_ptr();
                self.emit(&format!("{top} = load i64, {ap}"));
                self.emit(&format!("{last} = icmp eq i64 {end}, {top}"));
                self.emit(&format!("{next} = select i1 {last}, i64 {block}, i64 {top}"));
                let ap2 = self.arena_ptr();
                self.emit(&format!("store i64 {next}, {ap2}"));
            }
            Opcode::Sys => {
                let (number, sys_args) = linux_syscall(&inst.target, self.spec.target)?;
                let mut regs = Vec::with_capacity(sys_args.len());
                for sa in sys_args {
                    match sa {
                        SysArg::Operand(idx) => {
                            let arg = inst.args.get(idx).copied().unwrap_or(Value::Imm(0));
                            regs.push(self.val(arg));
                        }
                        SysArg::Const(c) => regs.push(format!("{}", c as i64)),
                    }
                }
                let call = llvm_sys_call(self.lt, number, &regs);
                let d = self.def(inst);
                self.emit(&format!("{d} = {call}"));
            }
            Opcode::DataAddr => {
                let d = self.def(inst);
                if let Some(&off) = self.static_bss.get(&inst.target) {
                    self.emit(&format!(
                        "{d} = ptrtoint ptr getelementptr inbounds (i8, ptr @hi.bss, i64 {off}) to i64"
                    ));
                } else if let Some(&off) = self.data.get(&inst.target) {
                    self.emit(&format!(
                        "{d} = ptrtoint ptr getelementptr inbounds (i8, ptr @hi.rodata, i64 {off}) to i64"
                    ));
                } else {
                    return Err(CodegenError::codegen(format!(
                        "unknown constant {:?}",
                        inst.target
                    )));
                }
            }
            Opcode::Fence => self.emit("fence seq_cst"),
            Opcode::Prefetch => {
                let p = self.addr(inst.a, inst.b, 8);
                self.emit(&format!("call void @llvm.prefetch.p0(ptr {p}, i32 0, i32 3, i32 1)"));
            }
            Opcode::Spawn => {
                let idx = self
                    .spawns
                    .iter()
                    .position(|s| s == &inst.target)
                    .ok_or_else(|| {
                        CodegenError::codegen(format!("unknown spawn target {:?}", inst.target))
                    })?;
                let helper = llvm_spawn_helper(idx);
                let arg = self.val(inst.args[0]);
                self.emit(&format!("call void @{helper}(i64 {arg})"));
            }
            Opcode::Join => {
                let arg = self.val(inst.args[0]);
                let d = self.def(inst);
                self.emit(&format!("{d} = call i64 @hi.join(i64 {arg})"));
            }
            Opcode::Atomic => {
                let p = self.addr(inst.args[0], inst.args[1], 8);
                let d = self.def(inst);
                match inst.target.as_str() {
                    ATOMIC_GET => self.emit(&format!("{d} = load atomic i64, ptr {p} seq_cst, align 8")),
                    ATOMIC_SET => {
                        let v = self.val(inst.args[2]);
                        self.emit(&format!("{d} = atomicrmw xchg ptr {p}, i64 {v} seq_cst"));
                    }
                    ATOMIC_ADD => {
                        let v = self.val(inst.args[2]);
                        self.emit(&format!("{d} = atomicrmw add ptr {p}, i64 {v} seq_cst"));
                    }
                    ATOMIC_CAS => {
                        let expected = self.val(inst.args[2]);
                        let desired = self.val(inst.args[3]);
                        let pair = self.temp();
                        self.emit(&format!(
                            "{pair} = cmpxchg ptr {p}, i64 {expected}, i64 {desired} seq_cst seq_cst"
                        ));
                        self.emit(&format!("{d} = extractvalue {{ i64, i1 }} {pair}, 0"));
                    }
                    other => {
                        return Err(CodegenError::codegen(format!(
                            "unknown atomic operation {other:?}"
                        )));
                    }
                }
            }
            Opcode::ProfileBase => {
                let d = self.def(inst);
                self.emit(&format!("{d} = ptrtoint ptr @hi.profile to i64"));
            }
            Opcode::MMIORead => {
                let p = self.temp();
                self.emit(&format!("{p} = inttoptr i64 {a} to ptr"));
                let d = self.def(inst);
                match inst.b.as_imm().unwrap_or(8) {
                    1 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = load volatile i8, ptr {p}, align 1"));
                        self.emit(&format!("{d} = zext i8 {v} to i64"));
                    }
                    2 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = load volatile i16, ptr {p}, align 2"));
                        self.emit(&format!("{d} = zext i16 {v} to i64"));
                    }
                    4 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = load volatile i32, ptr {p}, align 4"));
                        self.emit(&format!("{d} = zext i32 {v} to i64"));
                    }
                    _ => {
                        self.emit(&format!("{d} = load volatile i64, ptr {p}, align 8"));
                    }
                }
            }
            Opcode::MMIOWrite => {
                let p = self.temp();
                self.emit(&format!("{p} = inttoptr i64 {a} to ptr"));
                let cv = self.val(inst.c);
                match inst.b.as_imm().unwrap_or(8) {
                    1 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = trunc i64 {cv} to i8"));
                        self.emit(&format!("store volatile i8 {v}, ptr {p}, align 1"));
                    }
                    2 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = trunc i64 {cv} to i16"));
                        self.emit(&format!("store volatile i16 {v}, ptr {p}, align 2"));
                    }
                    4 => {
                        let v = self.temp();
                        self.emit(&format!("{v} = trunc i64 {cv} to i32"));
                        self.emit(&format!("store volatile i32 {v}, ptr {p}, align 4"));
                    }
                    _ => {
                        self.emit(&format!("store volatile i64 {cv}, ptr {p}, align 8"));
                    }
                }
            }
            Opcode::Vector => self.emit_vector(inst)?,
            other => {
                return Err(CodegenError::UntranslatedLlvmOp {
                    op: other.as_str().to_owned(),
                });
            }
        }
        Ok(())
    }

    fn emit_c_call(
        &mut self,
        inst: &Inst,
        sig: &Signature,
        cc: &CConv,
    ) -> Result<(), CodegenError> {
        let sym = sig.link_symbol(&inst.target);
        let callee = format!("@\"{}\"", llvm_escape_ident(sym));
        let ret_ty = c_ret_llvm_type(self.spec.target, sig, cc);
        let mut args = Vec::with_capacity(inst.args.len());
        let mut ret_buf_val: Option<Value> = None;

        for (i, &v) in inst.args.iter().enumerate() {
            if cc.ret_buf >= 0 && i == cc.ret_buf as usize {
                ret_buf_val = Some(v);
                continue;
            }
            if c_arg_is_float(self.spec.target, sig, cc, i) {
                let dv = self.as_double(v);
                args.push(format!("double {dv}"));
            } else {
                args.push(format!("i64 {}", self.val(v)));
            }
        }

        let varargs_sig = if cc.vector_args >= 0 { " (...) " } else { " " };

        if ret_ty == "void" {
            self.emit(&format!(
                "call void{varargs_sig}{callee}({})",
                args.join(", ")
            ));
            if !inst.dst.is_none() {
                let d = self.def(inst);
                self.emit(&format!("{d} = add i64 0, 0"));
            }
            return Ok(());
        }

        if cc.ret_buf >= 0 && cc.results.len() > 1 {
            let agg = self.temp();
            self.emit(&format!(
                "{agg} = call {ret_ty}{varargs_sig}{callee}({})",
                args.join(", ")
            ));
            let buf_v = ret_buf_val.ok_or_else(|| {
                CodegenError::codegen(format!(
                    "C call {:?} missing ret_buf argument index {}",
                    inst.target, cc.ret_buf
                ))
            })?;
            let buf_str = self.val(buf_v);
            for (k, &reg) in cc.results.iter().enumerate() {
                let ext = self.temp();
                self.emit(&format!("{ext} = extractvalue {ret_ty} {agg}, {k}"));
                let word = if is_fp_reg(self.spec.target, reg) {
                    let bc = self.temp();
                    self.emit(&format!("{bc} = bitcast double {ext} to i64"));
                    bc
                } else {
                    ext
                };
                let slot_addr = self.temp();
                let ptr = self.temp();
                self.emit(&format!("{slot_addr} = add i64 {buf_str}, {}", k * 8));
                self.emit(&format!("{ptr} = inttoptr i64 {slot_addr} to ptr"));
                self.emit(&format!("store i64 {word}, ptr {ptr}, align 8"));
            }
            if !inst.dst.is_none() {
                let d = self.def(inst);
                self.emit(&format!("{d} = add i64 {buf_str}, 0"));
            }
            return Ok(());
        }

        if ret_ty == "double" {
            let r = self.temp();
            self.emit(&format!(
                "{r} = call double{varargs_sig}{callee}({})",
                args.join(", ")
            ));
            if let Some(buf_v) = ret_buf_val {
                let bc = self.temp();
                let ptr = self.temp();
                let buf_str = self.val(buf_v);
                self.emit(&format!("{bc} = bitcast double {r} to i64"));
                self.emit(&format!("{ptr} = inttoptr i64 {buf_str} to ptr"));
                self.emit(&format!("store i64 {bc}, ptr {ptr}, align 8"));
                if !inst.dst.is_none() {
                    let d = self.def(inst);
                    self.emit(&format!("{d} = add i64 {buf_str}, 0"));
                }
            } else if !inst.dst.is_none() {
                let d = self.def(inst);
                self.emit(&format!("{d} = bitcast double {r} to i64"));
            }
            return Ok(());
        }

        let r = if ret_buf_val.is_none() && !inst.dst.is_none() {
            self.def(inst)
        } else {
            self.temp()
        };
        self.emit(&format!(
            "{r} = call i64{varargs_sig}{callee}({})",
            args.join(", ")
        ));
        if let Some(buf_v) = ret_buf_val {
            let ptr = self.temp();
            let buf_str = self.val(buf_v);
            self.emit(&format!("{ptr} = inttoptr i64 {buf_str} to ptr"));
            self.emit(&format!("store i64 {r}, ptr {ptr}, align 8"));
            if !inst.dst.is_none() {
                let d = self.def(inst);
                self.emit(&format!("{d} = add i64 {buf_str}, 0"));
            }
        }
        Ok(())
    }

    fn emit_call(
        &mut self,
        inst: &Inst,
        cc: &str,
        callee: &str,
        sig: &Signature,
        uniform: bool,
    ) -> Result<(), CodegenError> {
        let total = if uniform {
            self.uniform.unwrap()
        } else {
            inst.args.len()
        };
        let mut args = Vec::with_capacity(total);
        for (i, &v) in inst.args.iter().enumerate() {
            if !uniform && sig.params.get(i) == Some(&Class::Float) {
                let dv = self.as_double(v);
                args.push(format!("double {dv}"));
            } else {
                args.push(format!("i64 {}", self.val(v)));
            }
        }
        while args.len() < total {
            args.push("i64 poison".to_owned());
        }
        let result = if uniform {
            "i64"
        } else {
            llvm_class_ty(sig.result)
        };
        if self.is_tail {
            if sig.result != self.func.result {
                return Err(CodegenError::codegen(format!(
                    "tail call to {:?} returns in a different register class",
                    inst.target
                )));
            }
            let r = self.temp();
            self.emit(&format!(
                "{r} = musttail call {cc}{result} {callee}({})",
                args.join(", ")
            ));
            self.tail_result = r;
            return Ok(());
        }
        if result == "double" {
            let r = self.temp();
            let d = self.def(inst);
            self.emit(&format!("{r} = call {cc}double {callee}({})", args.join(", ")));
            self.emit(&format!("{d} = bitcast double {r} to i64"));
        } else {
            let d = self.def(inst);
            self.emit(&format!("{d} = call {cc}i64 {callee}({})", args.join(", ")));
        }
        Ok(())
    }

    fn emit_vector(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let (raw_kind, steps, strides) = decode_strided_vector_program(&inst.target)
            .map_err(|e| CodegenError::codegen(format!("vector program: {e}")))?;
        let (kind, combine, identity): (&str, &str, u64) = match raw_kind {
            "reduce-add" => ("reduce", "add", 0),
            "reduce-xor" => ("reduce", "xor", 0),
            "reduce-or" => ("reduce", "or", 0),
            "reduce-and" => ("reduce", "and", u64::MAX),
            "fold-fadd" => ("fold", "fadd", 0),
            "fold-fsub" => ("fold", "fsub", 0),
            "fold-fmul" => ("fold", "fmul", 0),
            other => (other, "", 0),
        };
        let lanes = vector_lanes(self.module.target, self.module.cpu).max(1);
        let vt = format!("<{lanes} x i64>");
        let ft = format!("<{lanes} x double>");
        let splat_const = |c: u64| -> String {
            let elems: Vec<String> = (0..lanes).map(|_| format!("i64 {}", c as i64)).collect();
            format!("<{}>", elems.join(", "))
        };

        let mut vals: HashMap<String, String> = HashMap::new();
        let uses_c = kind == "fill"
            || steps.iter().any(|s| s.lhs == "c" || s.rhs == "c");
        let uses_y = steps.iter().any(|s| s.lhs == "y" || s.rhs == "y");

        let splat = |f: &mut Self, scalar: &str| -> String {
            let ins = f.temp();
            let out = f.temp();
            f.emit(&format!("{ins} = insertelement {vt} poison, i64 {scalar}, i64 0"));
            f.emit(&format!(
                "{out} = shufflevector {vt} {ins}, {vt} poison, <{lanes} x i32> zeroinitializer"
            ));
            out
        };

        if uses_c {
            let cv = self.val(inst.c);
            let s = splat(self, &cv);
            vals.insert("c".to_owned(), s);
        }
        for st in &steps {
            for operand in [&st.lhs, &st.rhs] {
                if let Some(num) = operand.strip_prefix('c')
                    && !num.is_empty()
                    && !vals.contains_key(operand)
                {
                    let idx: usize = num.parse().map_err(|_| {
                        CodegenError::codegen(format!("invalid vector operand {operand:?}"))
                    })?;
                    if idx == 0 || idx > inst.args.len() {
                        return Err(CodegenError::codegen(format!(
                            "vector operand {operand:?} out of bounds"
                        )));
                    }
                    let av = self.val(inst.args[idx - 1]);
                    let s = splat(self, &av);
                    vals.insert(operand.clone(), s);
                }
            }
        }

        let pre = self.cur.clone();
        let loop_lbl = vector_label(&self.base, self.vectors, "loop");
        let done_lbl = vector_label(&self.base, self.vectors, "done");
        self.vectors += 1;

        let count = self.val(inst.d);
        let empty = self.temp();
        self.emit(&format!("{empty} = icmp eq i64 {count}, 0"));
        self.emit(&format!("br i1 {empty}, label %{done_lbl}, label %{loop_lbl}"));
        let _ = writeln!(self.b, "{loop_lbl}:");
        self.cur = loop_lbl.clone();

        let k = self.temp();
        let next = self.temp();
        self.emit(&format!("{k} = phi i64 [ 0, %{pre} ], [ {next}, %{loop_lbl} ]"));

        let (acc, acc_next) = match kind {
            "reduce" => {
                let a = self.temp();
                let an = self.temp();
                self.emit(&format!(
                    "{a} = phi {vt} [ {}, %{pre} ], [ {an}, %{loop_lbl} ]",
                    splat_const(identity)
                ));
                (a, an)
            }
            "fold" => {
                let a = self.temp();
                let an = self.temp();
                let init = self.val(inst.a);
                self.emit(&format!("{a} = phi i64 [ {init}, %{pre} ], [ {an}, %{loop_lbl} ]"));
                (a, an)
            }
            _ => (String::new(), String::new()),
        };

        let off = self.temp();
        self.emit(&format!("{off} = mul i64 {k}, 8"));

        let vec_ptr = |f: &mut Self, base: Value| -> String {
            let sum = f.temp();
            let p = f.temp();
            let bv = f.val(base);
            f.emit(&format!("{sum} = add i64 {bv}, {off}"));
            f.emit(&format!("{p} = inttoptr i64 {sum} to ptr"));
            p
        };

        let load_vec = |f: &mut Self, base: Value, stride: u64| -> String {
            if stride == 1 {
                let p = vec_ptr(f, base);
                let x = f.temp();
                f.emit(&format!("{x} = load {vt}, ptr {p}, align 8"));
                return x;
            }
            let scaled = f.temp();
            let at = f.temp();
            let bv = f.val(base);
            f.emit(&format!("{scaled} = mul i64 {off}, {stride}"));
            f.emit(&format!("{at} = add i64 {bv}, {scaled}"));
            let mut vec = "poison".to_owned();
            for j in 0..lanes {
                let a = f.temp();
                let q = f.temp();
                let e = f.temp();
                let v = f.temp();
                f.emit(&format!("{a} = add i64 {at}, {}", 8 * stride * (j as u64)));
                f.emit(&format!("{q} = inttoptr i64 {a} to ptr"));
                f.emit(&format!("{e} = load i64, ptr {q}, align 8"));
                f.emit(&format!("{v} = insertelement {vt} {vec}, i64 {e}, i64 {j}"));
                vec = v;
            }
            vec
        };

        if kind != "fill" {
            let x = load_vec(self, inst.b, strides[0]);
            vals.insert("x".to_owned(), x);
        }
        if uses_y {
            let y = load_vec(self, inst.c, strides[1]);
            vals.insert("y".to_owned(), y);
        }

        let mut result = if kind == "fill" {
            vals["c"].clone()
        } else {
            vals["x"].clone()
        };

        for st in &steps {
            let av = vals.get(&st.lhs).cloned().unwrap_or_default();
            let r = self.temp();
            match st.op.as_str() {
                "add" | "sub" | "and" | "or" | "xor" | "mul" => {
                    let bv = vals.get(&st.rhs).cloned().unwrap_or_default();
                    self.emit(&format!("{r} = {} {vt} {av}, {bv}", st.op));
                }
                "shl" | "sar" => {
                    let op = if st.op == "shl" { "shl" } else { "ashr" };
                    let shift: u64 = st.rhs.parse().unwrap_or(0);
                    self.emit(&format!("{r} = {op} {vt} {av}, {}", splat_const(shift)));
                }
                "fadd" | "fsub" | "fmul" | "fdiv" | "fsqrt" => {
                    let fa = self.temp();
                    let fr = self.temp();
                    self.emit(&format!("{fa} = bitcast {vt} {av} to {ft}"));
                    if st.op == "fsqrt" {
                        self.emit(&format!("{fr} = call {ft} @llvm.sqrt.v{lanes}f64({ft} {fa})"));
                    } else {
                        let bv = vals.get(&st.rhs).cloned().unwrap_or_default();
                        let fb = self.temp();
                        self.emit(&format!("{fb} = bitcast {vt} {bv} to {ft}"));
                        self.emit(&format!("{fr} = {} {ft} {fa}, {fb}", st.op));
                    }
                    self.emit(&format!("{r} = bitcast {ft} {fr} to {vt}"));
                }
                other => {
                    return Err(CodegenError::codegen(format!("unknown vector step {other:?}")));
                }
            }
            vals.insert(st.dst.clone(), r.clone());
            vals.insert("t0".to_owned(), r.clone());
            result = r;
        }

        match kind {
            "fill" | "copy" | "map" => {
                let dst_p = vec_ptr(self, inst.a);
                self.emit(&format!("store {vt} {result}, ptr {dst_p}, align 8"));
            }
            "reduce" => {
                self.emit(&format!("{acc_next} = {combine} {vt} {acc}, {result}"));
            }
            "fold" => {
                let mut cur = acc;
                for j in 0..lanes {
                    let e = self.temp();
                    let x = self.temp();
                    let y = self.temp();
                    let s = self.temp();
                    self.emit(&format!("{e} = extractelement {vt} {result}, i64 {j}"));
                    self.emit(&format!("{x} = bitcast i64 {cur} to double"));
                    self.emit(&format!("{y} = bitcast i64 {e} to double"));
                    self.emit(&format!("{s} = {combine} double {x}, {y}"));
                    if j + 1 == lanes {
                        self.emit(&format!("{acc_next} = bitcast double {s} to i64"));
                    } else {
                        let next_c = self.temp();
                        self.emit(&format!("{next_c} = bitcast double {s} to i64"));
                        cur = next_c;
                    }
                }
            }
            other => {
                return Err(CodegenError::codegen(format!(
                    "unsupported vector kind {other:?}"
                )));
            }
        }

        self.emit(&format!("{next} = add i64 {k}, {lanes}"));
        let more = self.temp();
        self.emit(&format!("{more} = icmp ult i64 {next}, {count}"));
        self.emit(&format!("br i1 {more}, label %{loop_lbl}, label %{done_lbl}"));
        let _ = writeln!(self.b, "{done_lbl}:");
        self.cur = done_lbl;

        match kind {
            "reduce" => {
                let mut fin = self.temp();
                self.emit(&format!(
                    "{fin} = phi {vt} [ {}, %{pre} ], [ {acc_next}, %{loop_lbl} ]",
                    splat_const(identity)
                ));
                let mut width = lanes;
                while width > 1 {
                    let mask: Vec<String> = (0..lanes)
                        .map(|j| {
                            if j < width / 2 {
                                format!("i32 {}", j + width / 2)
                            } else {
                                "i32 poison".to_owned()
                            }
                        })
                        .collect();
                    let hi = self.temp();
                    let sum = self.temp();
                    self.emit(&format!(
                        "{hi} = shufflevector {vt} {fin}, {vt} poison, <{lanes} x i32> <{}>",
                        mask.join(", ")
                    ));
                    self.emit(&format!("{sum} = {combine} {vt} {fin}, {hi}"));
                    fin = sum;
                    width /= 2;
                }
                let d = self.def(inst);
                self.emit(&format!("{d} = extractelement {vt} {fin}, i64 0"));
            }
            "fold" => {
                let d = self.def(inst);
                let init = self.val(inst.a);
                self.emit(&format!("{d} = phi i64 [ {init}, %{pre} ], [ {acc_next}, %{loop_lbl} ]"));
            }
            _ => {}
        }
        Ok(())
    }

    fn emit_term(&mut self, term: &Term) -> Result<(), CodegenError> {
        match term.kind {
            TermKind::Return => {
                if self.func.result == Class::Float && !self.uniform_fn(&self.func.name) {
                    let dv = self.as_double(term.value);
                    self.emit(&format!("ret double {dv}"));
                } else {
                    let rv = self.val(term.value);
                    self.emit(&format!("ret i64 {rv}"));
                }
            }
            TermKind::Exit => {
                let ev = self.val(term.value);
                self.emit(&format!("call void @hi.exit(i64 {ev})"));
                self.emit("unreachable");
            }
            TermKind::Branch => {
                let target = self
                    .lbl
                    .get(&term.then_label)
                    .cloned()
                    .ok_or_else(|| CodegenError::codegen(format!("unknown branch target {:?}", term.then_label)))?;
                self.emit(&format!("br label %{target}"));
            }
            TermKind::If => {
                let c = self.cond(term.cmp, term.a, term.b);
                let t_lbl = self
                    .lbl
                    .get(&term.then_label)
                    .cloned()
                    .ok_or_else(|| CodegenError::codegen(format!("unknown then target {:?}", term.then_label)))?;
                let e_lbl = self
                    .lbl
                    .get(&term.else_label)
                    .cloned()
                    .ok_or_else(|| CodegenError::codegen(format!("unknown else target {:?}", term.else_label)))?;
                self.emit(&format!("br i1 {c}, label %{t_lbl}, label %{e_lbl}"));
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_llvm_function(
    b: &mut String,
    module: &Module,
    func: &Function,
    spec: &TargetSpec,
    lt: LlvmTarget,
    uniform: Option<usize>,
    spawns: &[String],
    threads: bool,
) -> Result<(), CodegenError> {
    let mut lbl = HashMap::new();
    let mut end = HashMap::new();
    for (i, blk) in func.blocks.iter().enumerate() {
        let name = format!("b{i}");
        let vec_count = blk.insts.iter().filter(|ins| ins.op == Opcode::Vector).count();
        let end_name = if vec_count > 0 {
            vector_label(&name, vec_count - 1, "done")
        } else {
            name.clone()
        };
        lbl.insert(blk.label.clone(), name);
        end.insert(blk.label.clone(), end_name);
    }

    let is_c_export = func.c.is_some();
    let is_exported = is_c_export || module.exports.iter().any(|e| e == &func.name);
    let is_uniform = uniform.is_some() && func.name != module.entry && !is_c_export;
    let result_ty = if is_uniform {
        "i64"
    } else {
        llvm_class_ty(func.result)
    };
    let params: Vec<String> = if let Some(u) = uniform
        && is_uniform
    {
        (0..u).map(|i| format!("i64 %p{i}")).collect()
    } else {
        func.params
            .iter()
            .enumerate()
            .map(|(i, &c)| format!("{} %p{i}", llvm_class_ty(c)))
            .collect()
    };

    let linkage = if is_exported { "" } else { "internal " };
    let _ = writeln!(
        b,
        "define {linkage}{}{} {}({}) #0 {{",
        llvm_cc(module, lt, &func.name),
        result_ty,
        llvm_func_name(module, &func.name),
        params.join(", ")
    );

    if let Some(first) = func.blocks.first()
        && func
            .blocks
            .iter()
            .any(|blk| blk.term.then_label == first.label || blk.term.else_label == first.label)
    {
        b.push_str("entry:\n  br label %b0\n");
    }

    let mut data = HashMap::new();
    for d in &module.rodata.syms {
        data.insert(d.name.clone(), d.offset);
    }
    let mut static_bss = HashMap::new();
    for d in &module.rodata.bss {
        static_bss.insert(d.name.clone(), d.offset);
    }

    let mut f = LlvmFunc {
        b,
        module,
        func,
        spec,
        lt,
        uniform,
        spawns,
        threads,
        tmp: 0,
        lbl,
        end,
        base: String::new(),
        cur: String::new(),
        vectors: 0,
        data,
        static_bss,
        is_tail: false,
        tail_result: String::new(),
    };

    for blk in &func.blocks {
        let block_lbl = f.lbl[&blk.label].clone();
        let _ = writeln!(f.b, "{block_lbl}:");
        f.base = block_lbl.clone();
        f.cur = block_lbl;
        f.vectors = 0;

        let tail_idx = if func.name != module.entry {
            tail_call_index(module, func, blk)
        } else {
            None
        };
        for (i, inst) in blk.insts.iter().enumerate() {
            f.is_tail = tail_idx == Some(i);
            f.emit_inst(inst)?;
        }
        if tail_idx.is_some() {
            let res = f.tail_result.clone();
            f.emit(&format!("ret {result_ty} {res}"));
        } else {
            f.emit_term(&blk.term)?;
        }
    }

    f.b.push_str("}\n\n");
    Ok(())
}

enum SysArg {
    Operand(usize),
    Const(u64),
}

fn linux_syscall(kind: &str, target: Target) -> Result<(u64, Vec<SysArg>), CodegenError> {
    let (x86_num, gen_num) = match kind {
        "write" => (1, 64),
        "read" => (0, 63),
        "open" | "create" | "append" | "opendir" => (257, 56),
        "close" => (3, 57),
        "mbind" => (237, 235),
        "poll" => (271, 73),
        "unlink" | "rmdir" => (263, 35),
        "mkdir" => (258, 34),
        "rename" => (316, 276),
        "statx" => (332, 291),
        "getdents" => (217, 61),
        "clock_gettime" => (228, 113),
        "nanosleep" => (35, 101),
        "futex_wait" | "futex_wake" => (202, 98),
        _ => {
            return Err(CodegenError::codegen(format!(
                "unknown Linux system call {kind:?}"
            )));
        }
    };
    let num = if matches!(target, Target::AArch64 | Target::RiscV64) {
        gen_num
    } else {
        x86_num
    };
    const AT_FDCWD: u64 = (-100i64) as u64;
    let args = match kind {
        "open" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0),
            SysArg::Const(0),
        ],
        "create" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0x241),
            SysArg::Const(0o644),
        ],
        "append" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0x441),
            SysArg::Const(0o644),
        ],
        "opendir" => {
            let flags = if target == Target::AArch64 { 0x4000 } else { 0x10000 };
            vec![
                SysArg::Const(AT_FDCWD),
                SysArg::Operand(0),
                SysArg::Const(flags),
                SysArg::Const(0),
            ]
        }
        "close" => vec![SysArg::Operand(0)],
        "mbind" => vec![
            SysArg::Operand(0),
            SysArg::Operand(1),
            SysArg::Const(1),
            SysArg::Operand(2),
            SysArg::Const(65),
            SysArg::Const(2),
        ],
        "poll" => vec![
            SysArg::Operand(0),
            SysArg::Const(1),
            SysArg::Operand(1),
            SysArg::Const(0),
            SysArg::Const(8),
        ],
        "unlink" => vec![SysArg::Const(AT_FDCWD), SysArg::Operand(0), SysArg::Const(0)],
        "rmdir" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0x200),
        ],
        "mkdir" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0o777),
        ],
        "rename" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(2),
            SysArg::Const(0),
        ],
        "statx" => vec![
            SysArg::Const(AT_FDCWD),
            SysArg::Operand(0),
            SysArg::Const(0),
            SysArg::Const(0x7ff),
            SysArg::Operand(2),
        ],
        "clock_gettime" => vec![SysArg::Operand(0), SysArg::Operand(1)],
        "nanosleep" => vec![SysArg::Operand(0), SysArg::Operand(0)],
        "futex_wait" => vec![
            SysArg::Operand(0),
            SysArg::Const(128),
            SysArg::Operand(1),
            SysArg::Const(0),
        ],
        "futex_wake" => vec![SysArg::Operand(0), SysArg::Const(129), SysArg::Const(1)],
        _ => vec![SysArg::Operand(0), SysArg::Operand(1), SysArg::Operand(2)],
    };
    Ok((num, args))
}

fn llvm_features_attr(base: &[&str], cpu_names: &[&str]) -> String {
    let mut out = Vec::new();
    for &f in base {
        out.push(format!("+{f}"));
    }
    for &n in cpu_names {
        let mapped = match n {
            "popcnt" => Some("popcnt"),
            "lzcnt" => Some("lzcnt"),
            "bmi1" => Some("bmi"),
            "bmi2" => Some("bmi2"),
            "avx2" => Some("avx2"),
            "shstk" => Some("shstk"),
            "lse" => Some("lse"),
            "cssc" => Some("cssc"),
            "zba" => Some("zba"),
            "zbb" => Some("zbb"),
            "zicond" => Some("zicond"),
            "v" => Some("v"),
            _ => None,
        };
        if let Some(m) = mapped {
            out.push(format!("+{m}"));
        }
    }
    if out.is_empty() {
        String::new()
    } else {
        format!("\"target-features\"=\"{}\" ", out.join(","))
    }
}

struct RtFunc {
    name: String,
    global: bool,
    lines: Vec<(Option<String>, String)>,
}

fn llvm_runtime_asm(
    module: &Module,
    target: Target,
    symbols: &BTreeMap<String, String>,
    spawns: &[String],
    uniform: usize,
) -> (String, String) {
    let fns = match target {
        Target::AArch64 => rt_aarch64(module, symbols, spawns),
        Target::RiscV64 => rt_riscv(module, symbols, spawns, uniform),
        _ => rt_x86(module, symbols, spawns),
    };
    let mut asm = String::from(".text\n");
    if target == Target::RiscV64 {
        asm.push_str(".option push\n.option norvc\n.option arch, +m\n");
    }
    for f in fns {
        asm.push_str(".p2align 4\n");
        if f.global {
            let _ = writeln!(asm, ".globl {}", f.name);
        }
        let _ = writeln!(asm, ".type {},@function\n{}:", f.name, f.name);
        for (lbl, ins) in f.lines {
            if let Some(l) = lbl {
                let _ = writeln!(asm, "{l}:");
            }
            let _ = writeln!(asm, "\t{ins}");
        }
        let _ = writeln!(asm, ".size {}, .-{}", f.name, f.name);
    }
    if target == Target::RiscV64 {
        asm.push_str(".option pop\n");
    }

    let mut decl = String::from(
        "declare void @hi.exit(i64) #1\n\
         declare i64 @hi.addck(i64, i64) #0\n\
         declare i64 @hi.subck(i64, i64) #0\n\
         declare i64 @hi.mulck(i64, i64) #0\n\
         declare i64 @hi.sdiv(i64, i64) #0\n\
         declare i64 @hi.srem(i64, i64) #0\n\
         declare i64 @hi.alloc(i64) #0\n",
    );
    for i in 0..spawns.len() {
        let _ = writeln!(decl, "declare void @{}(i64) #0", llvm_spawn_helper(i));
    }
    if !spawns.is_empty() {
        decl.push_str("declare i64 @hi.join(i64) #0\n");
    }
    (asm, decl)
}

fn rt_x86(module: &Module, symbols: &BTreeMap<String, String>, spawns: &[String]) -> Vec<RtFunc> {
    let flush = module.flushes_output();
    let threads = !spawns.is_empty();
    let ibt = module.cpu.contains(Features::IBT);
    let (arena_ptr, arena_end) = if threads {
        if module.c_runtime {
            ("%fs:64", "%fs:72")
        } else {
            ("%fs:0", "%fs:8")
        }
    } else {
        ("hi.arena.ptr(%rip)", "hi.arena.end(%rip)")
    };

    let mut fns = Vec::new();
    let mut lines: Vec<(Option<String>, String)> = Vec::new();
    let mut pending_lbl: Option<String> = None;

    macro_rules! ins {
        ($($arg:tt)*) => {{
            lines.push((pending_lbl.take(), format!($($arg)*)));
        }};
    }
    macro_rules! end_fn {
        ($name:expr, $global:expr) => {{
            if ibt {
                lines.insert(0, (None, "endbr64".to_owned()));
            }
            fns.push(RtFunc {
                name: ($name).to_string(),
                global: $global,
                lines: std::mem::take(&mut lines),
            });
        }};
    }
    macro_rules! exit_seq {
        ($code:expr) => {{
            ins!("movl ${}, %edi", $code);
            ins!("movl ${X86_EXIT_GROUP}, %eax");
            ins!("syscall");
        }};
    }
    macro_rules! trap_seq {
        ($lbl:expr, $code:expr) => {{
            pending_lbl = Some(($lbl).to_string());
            if flush {
                ins!("pushq %rax");
                ins!("callq \"{RT_FLUSH}\"");
            }
            exit_seq!($code);
        }};
    }
    macro_rules! map_arena {
        ($fn_name:expr, $size_reg:expr) => {{
            let map_lbl = format!(".L{}.map", $fn_name);
            let mapped = format!(".L{}.mapped", $fn_name);
            ins!("movabsq ${ARENA_RESERVE}, %{}", $size_reg);
            pending_lbl = Some(map_lbl.clone());
            ins!("movl $9, %eax");
            ins!("xorl %edi, %edi");
            ins!("movq %{}, %rsi", $size_reg);
            ins!("movl ${MMAP_PROT}, %edx");
            ins!("movl ${MMAP_FLAGS}, %r10d");
            ins!("movq $-1, %r8");
            ins!("xorl %r9d, %r9d");
            ins!("syscall");
            ins!("cmpq $-4096, %rax");
            ins!("jbe {mapped}");
            ins!("shrq %{}", $size_reg);
            ins!("cmpq ${ARENA_MINIMUM}, %{}", $size_reg);
            ins!("jae {map_lbl}");
            exit_seq!(ALLOC_TRAP_CODE);
            pending_lbl = Some(mapped);
            ins!("movq %rax, {arena_ptr}");
            ins!("addq %{}, %rax", $size_reg);
            ins!("movq %rax, {arena_end}");
        }};
    }

    ins!("movq %rsp, %rdi");
    ins!("andq $-16, %rsp");
    ins!("callq hi.start");
    ins!("ud2");
    end_fn!("_start", true);

    ins!("pushq %rbx");
    ins!("movq %rdi, hi.args(%rip)");
    if threads && !module.c_runtime {
        ins!("leaq hi.arena(%rip), %rsi");
        ins!("movl ${ARCH_SET_FS}, %edi");
        ins!("movl ${X86_ARCH_PRCTL}, %eax");
        ins!("syscall");
    }
    // Install altstack + SIGSEGV/SIGBUS -> exit 75 stack-guard handler (C2).
    ins!("movl $9, %eax");
    ins!("xorl %edi, %edi");
    ins!("movl ${ALT_STACK_BYTES}, %esi");
    ins!("movl ${MMAP_PROT}, %edx");
    ins!("movl ${MMAP_ANON_FLAGS}, %r10d");
    ins!("movq $-1, %r8");
    ins!("xorl %r9d, %r9d");
    ins!("syscall");
    ins!("cmpq $-4096, %rax");
    ins!("jbe .Lhi.start.altok");
    exit_seq!(ALLOC_TRAP_CODE);
    pending_lbl = Some(".Lhi.start.altok".to_owned());
    ins!("subq $64, %rsp");
    ins!("movq %rax, 0(%rsp)");
    ins!("movq $0, 8(%rsp)");
    ins!("movq ${ALT_STACK_BYTES}, 16(%rsp)");
    ins!("movq %rsp, %rdi");
    ins!("xorl %esi, %esi");
    ins!("movl ${X86_SIGALTSTACK}, %eax");
    ins!("syscall");
    ins!("leaq hi.trap(%rip), %rcx");
    ins!("movq %rcx, 0(%rsp)");
    ins!("movq ${SA_ONSTACK_RESTORER}, 8(%rsp)");
    ins!("movq %rcx, 16(%rsp)");
    ins!("movq $0, 24(%rsp)");
    for sig in [SIG_SEGV, SIG_BUS] {
        ins!("movl ${sig}, %edi");
        ins!("movq %rsp, %rsi");
        ins!("xorl %edx, %edx");
        ins!("movl $8, %r10d");
        ins!("movl ${X86_RT_SIGACTION}, %eax");
        ins!("syscall");
    }
    ins!("addq $64, %rsp");
    if module.heap {
        map_arena!("hi.start", "rbx");
    }
    ins!("callq hi.entry");
    ins!("movq %rax, %rdi");
    ins!("movl ${X86_EXIT_GROUP}, %eax");
    ins!("syscall");
    end_fn!("hi.start", false);

    exit_seq!(STACK_OVERFLOW_EXIT_CODE);
    end_fn!("hi.trap", false);

    ins!("movl ${X86_EXIT_GROUP}, %eax");
    ins!("syscall");
    end_fn!("hi.exit", false);

    for (name, op) in [
        ("hi.addck", "addq %rsi, %rax"),
        ("hi.subck", "subq %rsi, %rax"),
        ("hi.mulck", "imulq %rsi, %rax"),
    ] {
        let ovf = format!(".L{name}.ovf");
        ins!("movq %rdi, %rax");
        ins!("{op}");
        ins!("jo {ovf}");
        ins!("retq");
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    for name in ["hi.sdiv", "hi.srem"] {
        let zero = format!(".L{name}.zero");
        let ovf = format!(".L{name}.ovf");
        let ok = format!(".L{name}.ok");
        ins!("testq %rsi, %rsi");
        ins!("je {zero}");
        ins!("cmpq $-1, %rsi");
        ins!("jne {ok}");
        ins!("movabsq $-9223372036854775808, %rax");
        ins!("cmpq %rax, %rdi");
        ins!("je {ovf}");
        pending_lbl = Some(ok);
        ins!("movq %rdi, %rax");
        ins!("cqto");
        ins!("idivq %rsi");
        if name == "hi.srem" {
            ins!("movq %rdx, %rax");
        }
        ins!("retq");
        trap_seq!(zero, DIV_ZERO_EXIT_CODE);
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    let full = ".Lhi.alloc.full";
    ins!("movq {arena_ptr}, %rax");
    ins!("movq {arena_end}, %rdx");
    ins!("subq %rax, %rdx");
    ins!("movq %rdi, %rcx");
    ins!("shrq $61, %rcx");
    ins!("jne {full}");
    ins!("leaq (,%rdi,8), %rcx");
    ins!("cmpq %rdx, %rcx");
    ins!("ja {full}");
    ins!("addq %rax, %rcx");
    ins!("movq %rcx, {arena_ptr}");
    ins!("retq");
    trap_seq!(full, ALLOC_TRAP_CODE);
    end_fn!("hi.alloc", false);

    if !threads {
        return fns;
    }

    for (i, target) in spawns.iter().enumerate() {
        let helper = llvm_spawn_helper(i);
        let fail = format!(".L{helper}.fail");
        let parent = format!(".L{helper}.parent");
        let callee = &symbols[target];
        ins!("pushq %rbx");
        ins!("movq %rdi, %rbx");
        ins!("xorl %edi, %edi");
        ins!("movl ${THREAD_STACK_BYTES}, %esi");
        ins!("movl ${MMAP_PROT}, %edx");
        ins!("movl ${MMAP_FLAGS}, %r10d");
        ins!("movq $-1, %r8");
        ins!("xorl %r9d, %r9d");
        ins!("movl $9, %eax");
        ins!("syscall");
        ins!("cmpq $-4096, %rax");
        ins!("jae {fail}");
        ins!("leaq {}(%rax), %rsi", THREAD_STACK_BYTES - 32);
        ins!("leaq {}(%rax), %r8", THREAD_STACK_BYTES - 16);
        ins!("movq %rbx, %rdx");
        ins!("movq %rbx, %r10");
        ins!("movl ${}, %edi", CLONE_FLAGS | CLONE_SET_TLS);
        ins!("movl $56, %eax");
        ins!("syscall");
        ins!("testq %rax, %rax");
        ins!("js {fail}");
        ins!("jne {parent}");
        map_arena!(helper, "r12");
        ins!("movq 16(%rbx), %rdi");
        ins!("movq 24(%rbx), %rsi");
        ins!("callq \"{callee}\"");
        ins!("movq %rax, 8(%rbx)");
        ins!("xorl %edi, %edi");
        ins!("movl ${X86_EXIT_THREAD}, %eax");
        ins!("syscall");
        pending_lbl = Some(parent);
        ins!("popq %rbx");
        ins!("retq");
        pending_lbl = Some(fail);
        exit_seq!(ALLOC_TRAP_CODE);
        end_fn!(helper, false);
    }

    let wait = ".Lhi.join.wait";
    let done = ".Lhi.join.done";
    pending_lbl = Some(wait.to_owned());
    ins!("movl (%rdi), %edx");
    ins!("testl %edx, %edx");
    ins!("je {done}");
    ins!("movl ${FUTEX_WAIT}, %esi");
    ins!("xorl %r10d, %r10d");
    ins!("movl $202, %eax");
    ins!("syscall");
    ins!("jmp {wait}");
    pending_lbl = Some(done.to_owned());
    ins!("movq 8(%rdi), %rax");
    ins!("retq");
    end_fn!("hi.join", false);

    fns
}

fn rt_aarch64(module: &Module, symbols: &BTreeMap<String, String>, spawns: &[String]) -> Vec<RtFunc> {
    let flush = module.flushes_output();
    let threads = !spawns.is_empty();
    let mut fns = Vec::new();
    let mut lines: Vec<(Option<String>, String)> = Vec::new();
    let mut pending_lbl: Option<String> = None;

    macro_rules! ins {
        ($($arg:tt)*) => {{
            lines.push((pending_lbl.take(), format!($($arg)*)));
        }};
    }
    macro_rules! end_fn {
        ($name:expr, $global:expr) => {{
            fns.push(RtFunc {
                name: ($name).to_string(),
                global: $global,
                lines: std::mem::take(&mut lines),
            });
        }};
    }
    macro_rules! exit_seq {
        ($code:expr) => {{
            ins!("mov x0, #{}", $code);
            ins!("mov x8, #{GENERIC_EXIT_GROUP}");
            ins!("svc #0");
        }};
    }
    macro_rules! trap_seq {
        ($lbl:expr, $code:expr) => {{
            pending_lbl = Some(($lbl).to_string());
            if flush {
                ins!("bl \"{RT_FLUSH}\"");
            }
            exit_seq!($code);
        }};
    }
    macro_rules! map_arena {
        ($fn_name:expr, $size_reg:expr) => {{
            let map_lbl = format!(".L{}.map", $fn_name);
            let mapped = format!(".L{}.mapped", $fn_name);
            ins!("mov {}, #{ARENA_RESERVE}", $size_reg);
            pending_lbl = Some(map_lbl.clone());
            ins!("mov x0, xzr");
            ins!("mov x1, {}", $size_reg);
            ins!("mov x2, #{MMAP_PROT}");
            ins!("mov x3, #{MMAP_FLAGS}");
            ins!("mov x4, #-1");
            ins!("mov x5, xzr");
            ins!("mov x8, #{GENERIC_MMAP}");
            ins!("svc #0");
            ins!("cmn x0, #1, lsl #12");
            ins!("b.ls {mapped}");
            ins!("lsr {}, {}, #1", $size_reg, $size_reg);
            ins!("cmp {}, #{}, lsl #12", $size_reg, ARENA_MINIMUM >> 12);
            ins!("b.hs {map_lbl}");
            exit_seq!(ALLOC_TRAP_CODE);
            pending_lbl = Some(mapped);
            if threads {
                ins!("mrs x9, tpidr_el0");
                ins!("add x10, x0, {}", $size_reg);
                if module.c_runtime {
                    ins!("stp x0, x10, [x9, #{VARIANT1_ARENA_RECORD_OFFSET}]");
                } else {
                    ins!("stp x0, x10, [x9]");
                }
            } else {
                ins!("adrp x9, hi.arena.ptr");
                ins!("str x0, [x9, :lo12:hi.arena.ptr]");
                ins!("add x0, x0, {}", $size_reg);
                ins!("adrp x9, hi.arena.end");
                ins!("str x0, [x9, :lo12:hi.arena.end]");
            }
        }};
    }

    ins!("mov x0, sp");
    ins!("bl hi.start");
    ins!("brk #0");
    end_fn!("_start", true);

    ins!("adrp x8, hi.args");
    ins!("str x0, [x8, :lo12:hi.args]");
    if threads && !module.c_runtime {
        ins!("adrp x8, hi.arena");
        ins!("add x8, x8, :lo12:hi.arena");
        ins!("msr tpidr_el0, x8");
    }
    // Install altstack + SIGSEGV/SIGBUS -> exit 75 stack-guard handler (C2).
    ins!("mov x0, xzr");
    ins!("mov x1, #{ALT_STACK_BYTES}");
    ins!("mov x2, #{MMAP_PROT}");
    ins!("mov x3, #{MMAP_ANON_FLAGS}");
    ins!("mov x4, #-1");
    ins!("mov x5, xzr");
    ins!("mov x8, #{GENERIC_MMAP}");
    ins!("svc #0");
    ins!("cmn x0, #1, lsl #12");
    ins!("b.ls .Lhi.start.altok");
    exit_seq!(ALLOC_TRAP_CODE);
    pending_lbl = Some(".Lhi.start.altok".to_owned());
    ins!("sub sp, sp, #64");
    ins!("str x0, [sp]");
    ins!("str xzr, [sp, #8]");
    ins!("mov x9, #{ALT_STACK_BYTES}");
    ins!("str x9, [sp, #16]");
    ins!("mov x0, sp");
    ins!("mov x1, xzr");
    ins!("mov x8, #{GENERIC_SIGALTSTACK}");
    ins!("svc #0");
    ins!("adrp x9, hi.trap");
    ins!("add x9, x9, :lo12:hi.trap");
    ins!("str x9, [sp]");
    ins!("movz x10, #{}, lsl #16", SA_ONSTACK >> 16);
    ins!("str x10, [sp, #8]");
    ins!("str xzr, [sp, #16]");
    ins!("str xzr, [sp, #24]");
    for sig in [SIG_SEGV, SIG_BUS] {
        ins!("mov x0, #{sig}");
        ins!("mov x1, sp");
        ins!("mov x2, xzr");
        ins!("mov x3, #8");
        ins!("mov x8, #{GENERIC_RT_SIGACTION}");
        ins!("svc #0");
    }
    ins!("add sp, sp, #64");
    if module.heap {
        map_arena!("hi.start", "x19");
    }
    ins!("bl hi.entry");
    ins!("mov x8, #{GENERIC_EXIT_GROUP}");
    ins!("svc #0");
    end_fn!("hi.start", false);

    exit_seq!(STACK_OVERFLOW_EXIT_CODE);
    end_fn!("hi.trap", false);

    ins!("mov x8, #{GENERIC_EXIT_GROUP}");
    ins!("svc #0");
    end_fn!("hi.exit", false);

    for (name, op) in [("hi.addck", "adds x0, x0, x1"), ("hi.subck", "subs x0, x0, x1")] {
        let ovf = format!(".L{name}.ovf");
        ins!("{op}");
        ins!("b.vs {ovf}");
        ins!("ret");
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    let ovf = ".Lhi.mulck.ovf";
    ins!("mul x8, x0, x1");
    ins!("smulh x9, x0, x1");
    ins!("cmp x9, x8, asr #63");
    ins!("b.ne {ovf}");
    ins!("mov x0, x8");
    ins!("ret");
    trap_seq!(ovf, OVERFLOW_EXIT_CODE);
    end_fn!("hi.mulck", false);

    for name in ["hi.sdiv", "hi.srem"] {
        let zero = format!(".L{name}.zero");
        let ovf = format!(".L{name}.ovf");
        let ok = format!(".L{name}.ok");
        ins!("cbz x1, {zero}");
        ins!("cmn x1, #1");
        ins!("b.ne {ok}");
        ins!("mov x8, #-9223372036854775808");
        ins!("cmp x0, x8");
        ins!("b.eq {ovf}");
        pending_lbl = Some(ok);
        if name == "hi.sdiv" {
            ins!("sdiv x0, x0, x1");
        } else {
            ins!("sdiv x8, x0, x1");
            ins!("msub x0, x8, x1, x0");
        }
        ins!("ret");
        trap_seq!(zero, DIV_ZERO_EXIT_CODE);
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    let full = ".Lhi.alloc.full";
    if threads {
        ins!("mrs x9, tpidr_el0");
        if module.c_runtime {
            ins!("ldp x10, x11, [x9, #{VARIANT1_ARENA_RECORD_OFFSET}]");
        } else {
            ins!("ldp x10, x11, [x9]");
        }
    } else {
        ins!("adrp x9, hi.arena.ptr");
        ins!("ldr x10, [x9, :lo12:hi.arena.ptr]");
        ins!("adrp x11, hi.arena.end");
        ins!("ldr x11, [x11, :lo12:hi.arena.end]");
    }
    ins!("sub x11, x11, x10");
    ins!("lsr x12, x0, #61");
    ins!("cbnz x12, {full}");
    ins!("lsl x12, x0, #3");
    ins!("cmp x12, x11");
    ins!("b.hi {full}");
    ins!("add x12, x10, x12");
    if threads {
        if module.c_runtime {
            ins!("stur x12, [x9, #{VARIANT1_ARENA_RECORD_OFFSET}]");
        } else {
            ins!("str x12, [x9]");
        }
    } else {
        ins!("str x12, [x9, :lo12:hi.arena.ptr]");
    }
    ins!("mov x0, x10");
    ins!("ret");
    trap_seq!(full, ALLOC_TRAP_CODE);
    end_fn!("hi.alloc", false);

    if !threads {
        return fns;
    }

    let flags = CLONE_FLAGS | CLONE_SET_TLS;
    for (i, target) in spawns.iter().enumerate() {
        let helper = llvm_spawn_helper(i);
        let fail = format!(".L{helper}.fail");
        let parent = format!(".L{helper}.parent");
        let callee = &symbols[target];
        ins!("stp x29, x30, [sp, #-32]!");
        ins!("stp x19, x20, [sp, #16]");
        ins!("mov x19, x0");
        ins!("mov x0, xzr");
        ins!("mov x1, #{THREAD_STACK_BYTES}");
        ins!("mov x2, #{MMAP_PROT}");
        ins!("mov x3, #{MMAP_FLAGS}");
        ins!("mov x4, #-1");
        ins!("mov x5, xzr");
        ins!("mov x8, #{GENERIC_MMAP}");
        ins!("svc #0");
        ins!("cmn x0, #1, lsl #12");
        ins!("b.hi {fail}");
        ins!("add x1, x0, #{}, lsl #12", THREAD_STACK_BYTES >> 12);
        ins!("sub x1, x1, #32");
        ins!("add x3, x1, #16");
        ins!("mov x2, x19");
        ins!("mov x4, x19");
        ins!("mov x0, #{}", flags & 0xffff);
        ins!("movk x0, #{}, lsl #16", flags >> 16);
        ins!("mov x8, #{GENERIC_CLONE}");
        ins!("svc #0");
        ins!("cmn x0, #1, lsl #12");
        ins!("b.hi {fail}");
        ins!("cbnz x0, {parent}");
        map_arena!(helper, "x20");
        ins!("ldp x0, x1, [x19, #16]");
        ins!("bl \"{callee}\"");
        ins!("str x0, [x19, #8]");
        ins!("mov x0, xzr");
        ins!("mov x8, #{GENERIC_EXIT}");
        ins!("svc #0");
        pending_lbl = Some(parent);
        ins!("ldp x19, x20, [sp, #16]");
        ins!("ldp x29, x30, [sp], #32");
        ins!("ret");
        pending_lbl = Some(fail);
        exit_seq!(ALLOC_TRAP_CODE);
        end_fn!(helper, false);
    }

    let wait = ".Lhi.join.wait";
    let done = ".Lhi.join.done";
    ins!("mov x9, x0");
    pending_lbl = Some(wait.to_owned());
    ins!("ldar w2, [x9]");
    ins!("cbz w2, {done}");
    ins!("mov x0, x9");
    ins!("mov x1, xzr");
    ins!("mov x3, xzr");
    ins!("mov x8, #{GENERIC_FUTEX}");
    ins!("svc #0");
    ins!("b {wait}");
    pending_lbl = Some(done.to_owned());
    ins!("ldr x0, [x9, #8]");
    ins!("ret");
    end_fn!("hi.join", false);

    fns
}

fn rt_riscv(
    module: &Module,
    symbols: &BTreeMap<String, String>,
    spawns: &[String],
    uniform: usize,
) -> Vec<RtFunc> {
    let flush = module.flushes_output();
    let threads = !spawns.is_empty();
    let area = (8 * uniform.saturating_sub(8) + 15) & !15;
    let mut fns = Vec::new();
    let mut lines: Vec<(Option<String>, String)> = Vec::new();
    let mut pending_lbl: Option<String> = None;
    let mut pcrel_id = 0usize;

    macro_rules! ins {
        ($($arg:tt)*) => {{
            lines.push((pending_lbl.take(), format!($($arg)*)));
        }};
    }
    macro_rules! end_fn {
        ($name:expr, $global:expr) => {{
            fns.push(RtFunc {
                name: ($name).to_string(),
                global: $global,
                lines: std::mem::take(&mut lines),
            });
        }};
    }
    macro_rules! li {
        ($reg:expr, $val:expr) => {{
            let v: i64 = $val;
            if (-2048..2048).contains(&v) {
                ins!("addi {}, zero, {v}", $reg);
            } else if v == (v as i32) as i64 {
                let hi = (v.wrapping_add(0x800) >> 12) & 0xf_ffff;
                let lo = (v << 52) >> 52;
                ins!("lui {}, {hi:#x}", $reg);
                if lo != 0 {
                    ins!("addiw {}, {}, {lo}", $reg, $reg);
                }
            } else {
                let s = (v as u64).trailing_zeros();
                ins!("addi {}, zero, 1", $reg);
                ins!("slli {}, {}, {s}", $reg, $reg);
            }
        }};
    }
    macro_rules! pcrel {
        ($reg:expr, $sym:expr, $op:expr, $fmt_tail:expr) => {{
            let at = pending_lbl.take().unwrap_or_else(|| {
                pcrel_id += 1;
                format!(".Lhi.pcrel.{pcrel_id}")
            });
            pending_lbl = Some(at.clone());
            ins!("auipc {}, %pcrel_hi({})", $reg, $sym);
            let lo = format!("%pcrel_lo({at})");
            ins!("{} {}", $op, ($fmt_tail)(&lo));
        }};
    }
    macro_rules! call_sym {
        ($sym:expr) => {{
            pcrel!("ra", $sym, "jalr", |lo: &str| format!("ra, {lo}(ra)"));
        }};
    }
    macro_rules! syscall {
        ($num:expr) => {{
            li!("a7", $num as i64);
            ins!("ecall");
        }};
    }
    macro_rules! exit_seq {
        ($code:expr) => {{
            li!("a0", $code as i64);
            syscall!(GENERIC_EXIT_GROUP);
        }};
    }
    macro_rules! trap_seq {
        ($lbl:expr, $code:expr) => {{
            pending_lbl = Some(($lbl).to_string());
            if flush {
                if area > 0 {
                    li!("t0", area as i64);
                    ins!("sub sp, sp, t0");
                }
                call_sym!(format!("\"{RT_FLUSH}\""));
            }
            exit_seq!($code);
        }};
    }
    macro_rules! map_arena {
        ($fn_name:expr, $size_reg:expr) => {{
            let map_lbl = format!(".L{}.map", $fn_name);
            let mapped = format!(".L{}.mapped", $fn_name);
            li!($size_reg, ARENA_RESERVE as i64);
            pending_lbl = Some(map_lbl.clone());
            ins!("addi a0, zero, 0");
            ins!("addi a1, {}, 0", $size_reg);
            li!("a2", MMAP_PROT as i64);
            li!("a3", MMAP_FLAGS as i64);
            li!("a4", -1);
            li!("a5", 0);
            syscall!(GENERIC_MMAP);
            li!("t0", -4096);
            ins!("bgeu t0, a0, {mapped}");
            ins!("srli {}, {}, 1", $size_reg, $size_reg);
            li!("t0", ARENA_MINIMUM as i64);
            ins!("bgeu {}, t0, {map_lbl}", $size_reg);
            exit_seq!(ALLOC_TRAP_CODE);
            pending_lbl = Some(mapped);
            if threads {
                let ptr_off = if module.c_runtime {
                    VARIANT1_ARENA_RECORD_OFFSET
                } else {
                    0
                };
                ins!("sd a0, {ptr_off}(tp)");
                ins!("add a0, a0, {}", $size_reg);
                ins!("sd a0, {}(tp)", ptr_off + 8);
            } else {
                pcrel!("t0", "hi.arena.ptr", "sd", |lo: &str| format!("a0, {lo}(t0)"));
                ins!("add a0, a0, {}", $size_reg);
                pcrel!("t0", "hi.arena.end", "sd", |lo: &str| format!("a0, {lo}(t0)"));
            }
        }};
    }

    ins!("addi a0, sp, 0");
    call_sym!("hi.start");
    ins!("ebreak");
    end_fn!("_start", true);

    pcrel!("t0", "hi.args", "sd", |lo: &str| format!("a0, {lo}(t0)"));
    if threads && !module.c_runtime {
        pcrel!("t0", "hi.arena", "addi", |lo: &str| format!("t0, t0, {lo}"));
        ins!("addi tp, t0, 0");
    }
    // Install altstack + SIGSEGV/SIGBUS -> exit 75 stack-guard handler (C2).
    ins!("addi a0, zero, 0");
    li!("a1", ALT_STACK_BYTES as i64);
    li!("a2", MMAP_PROT as i64);
    li!("a3", MMAP_ANON_FLAGS as i64);
    li!("a4", -1);
    li!("a5", 0);
    syscall!(GENERIC_MMAP);
    li!("t0", -4096);
    ins!("bgeu t0, a0, .Lhi.start.altok");
    exit_seq!(ALLOC_TRAP_CODE);
    pending_lbl = Some(".Lhi.start.altok".to_owned());
    ins!("addi sp, sp, -64");
    ins!("sd a0, 0(sp)");
    ins!("sd zero, 8(sp)");
    li!("t0", ALT_STACK_BYTES as i64);
    ins!("sd t0, 16(sp)");
    ins!("addi a0, sp, 0");
    ins!("addi a1, zero, 0");
    syscall!(GENERIC_SIGALTSTACK);
    pcrel!("t0", "hi.trap", "addi", |lo: &str| format!("t0, t0, {lo}"));
    ins!("sd t0, 0(sp)");
    li!("t1", SA_ONSTACK as i64);
    ins!("sd t1, 8(sp)");
    ins!("sd zero, 16(sp)");
    ins!("sd zero, 24(sp)");
    for sig in [SIG_SEGV, SIG_BUS] {
        li!("a0", sig as i64);
        ins!("addi a1, sp, 0");
        ins!("addi a2, zero, 0");
        li!("a3", 8);
        syscall!(GENERIC_RT_SIGACTION);
    }
    ins!("addi sp, sp, 64");
    if module.heap {
        map_arena!("hi.start", "s1");
    }
    call_sym!("hi.entry");
    syscall!(GENERIC_EXIT_GROUP);
    end_fn!("hi.start", false);

    exit_seq!(STACK_OVERFLOW_EXIT_CODE);
    end_fn!("hi.trap", false);

    syscall!(GENERIC_EXIT_GROUP);
    end_fn!("hi.exit", false);

    for (name, op, sign) in [
        ("hi.addck", "add", "slti t2, a1, 0"),
        ("hi.subck", "sub", "slt t2, zero, a1"),
    ] {
        let ovf = format!(".L{name}.ovf");
        ins!("{op} t0, a0, a1");
        ins!("slt t1, t0, a0");
        ins!("{sign}");
        ins!("bne t1, t2, {ovf}");
        ins!("addi a0, t0, 0");
        ins!("jalr zero, 0(ra)");
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    let ovf = ".Lhi.mulck.ovf";
    ins!("mul t0, a0, a1");
    ins!("mulh t1, a0, a1");
    ins!("srai t2, t0, 63");
    ins!("bne t1, t2, {ovf}");
    ins!("addi a0, t0, 0");
    ins!("jalr zero, 0(ra)");
    trap_seq!(ovf, OVERFLOW_EXIT_CODE);
    end_fn!("hi.mulck", false);

    for name in ["hi.sdiv", "hi.srem"] {
        let zero = format!(".L{name}.zero");
        let ovf = format!(".L{name}.ovf");
        let ok = format!(".L{name}.ok");
        let op = if name == "hi.sdiv" { "div" } else { "rem" };
        ins!("beq a1, zero, {zero}");
        li!("t0", -1);
        ins!("bne a1, t0, {ok}");
        li!("t0", i64::MIN);
        ins!("beq a0, t0, {ovf}");
        pending_lbl = Some(ok);
        ins!("{op} a0, a0, a1");
        ins!("jalr zero, 0(ra)");
        trap_seq!(zero, DIV_ZERO_EXIT_CODE);
        trap_seq!(ovf, OVERFLOW_EXIT_CODE);
        end_fn!(name, false);
    }

    let full = ".Lhi.alloc.full";
    let rv_tp_off = if module.c_runtime {
        VARIANT1_ARENA_RECORD_OFFSET
    } else {
        0
    };
    if threads {
        ins!("ld t1, {rv_tp_off}(tp)");
        ins!("ld t2, {}(tp)", rv_tp_off + 8);
    } else {
        pcrel!("t1", "hi.arena.ptr", "ld", |lo: &str| format!("t1, {lo}(t1)"));
        pcrel!("t2", "hi.arena.end", "ld", |lo: &str| format!("t2, {lo}(t2)"));
    }
    ins!("sub t2, t2, t1");
    ins!("srli t3, a0, 61");
    ins!("bne t3, zero, {full}");
    ins!("slli t3, a0, 3");
    ins!("bltu t2, t3, {full}");
    ins!("add t3, t1, t3");
    if threads {
        ins!("sd t3, {rv_tp_off}(tp)");
    } else {
        pcrel!("t0", "hi.arena.ptr", "sd", |lo: &str| format!("t3, {lo}(t0)"));
    }
    ins!("addi a0, t1, 0");
    ins!("jalr zero, 0(ra)");
    trap_seq!(full, ALLOC_TRAP_CODE);
    end_fn!("hi.alloc", false);

    if !threads {
        return fns;
    }

    let flags = (CLONE_FLAGS | CLONE_SET_TLS) as i64;
    for (i, target) in spawns.iter().enumerate() {
        let helper = llvm_spawn_helper(i);
        let fail = format!(".L{helper}.fail");
        let parent = format!(".L{helper}.parent");
        let callee = &symbols[target];
        ins!("addi t0, a0, 0");
        li!("a0", 0);
        li!("a1", THREAD_STACK_BYTES as i64);
        li!("a2", MMAP_PROT as i64);
        li!("a3", MMAP_FLAGS as i64);
        li!("a4", -1);
        li!("a5", 0);
        syscall!(GENERIC_MMAP);
        li!("t1", -4096);
        ins!("bltu t1, a0, {fail}");
        li!("t1", (THREAD_STACK_BYTES - 16) as i64);
        ins!("add a3, a0, t1");
        li!("t1", area as i64);
        ins!("sub a1, a3, t1");
        ins!("addi a2, t0, 0");
        ins!("addi a4, t0, 0");
        li!("a0", flags);
        syscall!(GENERIC_CLONE);
        ins!("blt a0, zero, {fail}");
        ins!("bne a0, zero, {parent}");
        ins!("addi s1, t0, 0");
        map_arena!(helper, "s2");
        ins!("ld a0, 16(s1)");
        ins!("ld a1, 24(s1)");
        call_sym!(format!("\"{callee}\""));
        ins!("sd a0, 8(s1)");
        li!("a0", 0);
        syscall!(GENERIC_EXIT);
        pending_lbl = Some(parent);
        ins!("jalr zero, 0(ra)");
        pending_lbl = Some(fail);
        exit_seq!(ALLOC_TRAP_CODE);
        end_fn!(helper, false);
    }

    let wait = ".Lhi.join.wait";
    let done = ".Lhi.join.done";
    ins!("addi t0, a0, 0");
    pending_lbl = Some(wait.to_owned());
    ins!("lw a2, 0(t0)");
    ins!("fence r, rw");
    ins!("beq a2, zero, {done}");
    ins!("addi a0, t0, 0");
    li!("a1", FUTEX_WAIT as i64);
    li!("a3", 0);
    syscall!(GENERIC_FUTEX);
    ins!("jal zero, {wait}");
    pending_lbl = Some(done.to_owned());
    ins!("ld a0, 8(t0)");
    ins!("jalr zero, 0(ra)");
    end_fn!("hi.join", false);

    fns
}
