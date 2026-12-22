//! Integration tests for the textual LLVM IR emitter (`--backend=llvm`):
//! - IR generation for `x86_64`, `aarch64`, and `riscv64` Linux targets,
//! - Validation via `/usr/bin/llvm-as`,
//! - Compilation via `llc` (`compile_llvm_to_object`) -> linking with our
//!   deterministic static ELF64 linker -> real Linux x86-64 static PIE execution
//!   + `hi-manifest` & Axiom A13 verification!

use std::io::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};

use hi_base::smallvec;
use hi_codegen::{
    LinkObject, LinkOptions, START_SYMBOL, compile_llvm_to_object, emit_llvm_ir, link_objects,
};
use hi_hash::Hash;
use hi_manifest::{Manifest, encode_manifest, extract_manifest, verify_no_gc_rc};
use hi_mir::{
    Block, Class, Cond, Function, Inst, Module, Opcode, RodataPool, Target, Term, Value,
};

/// Builds a realistic SSA `hi_mir::Module`:
/// - `sum_to(n, acc)`: tail-recursive loop adding `n..=1` into `acc` using checked add,
/// - `main`: writes `"llvm-ok\n"` via Linux `write` syscall from `.rodata`, calls
///   `sum_to(9, 0)` (== 45), subtracts 3 -> returns 42!
fn build_sample_ssa_module(target: Target) -> Module {
    let mut rodata = RodataPool::default();
    let msg_sym = rodata.string_symbol("llvm-ok\n");

    let sum_to = Function {
        name: "sum_to$body".to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![
            Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst {
                        op: Opcode::LoadParam,
                        dst: Value::VReg(0),
                        b: Value::Imm(0),
                        ..Inst::default()
                    },
                    Inst {
                        op: Opcode::LoadParam,
                        dst: Value::VReg(1),
                        b: Value::Imm(1),
                        ..Inst::default()
                    },
                ],
                term: Term::if_branch(
                    Cond::Le,
                    Value::VReg(0),
                    Value::Imm(0),
                    "done",
                    "step",
                ),
                ..Block::default()
            },
            Block {
                label: "done".to_owned(),
                insts: Vec::new(),
                term: Term::ret(Value::VReg(1)),
                ..Block::default()
            },
            Block {
                label: "step".to_owned(),
                insts: vec![
                    Inst::new(Opcode::AddChecked, Value::VReg(2), Value::VReg(1), Value::VReg(0)),
                    Inst::new(Opcode::Sub, Value::VReg(3), Value::VReg(0), Value::Imm(1)),
                    Inst::call(
                        Value::VReg(4),
                        "sum_to$body",
                        smallvec![Value::VReg(3), Value::VReg(2)],
                    ),
                ],
                term: Term::ret(Value::VReg(4)), // proper musttail call!
                ..Block::default()
            },
        ],
        ..Function::default()
    };

    let main_fn = Function {
        name: "main".to_owned(),
        params: Vec::new(),
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst {
                    op: Opcode::DataAddr,
                    dst: Value::VReg(0),
                    target: msg_sym,
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::Sys,
                    dst: Value::VReg(1),
                    target: "write".to_owned(),
                    args: smallvec![Value::Imm(1), Value::VReg(0), Value::Imm(8)],
                    ..Inst::default()
                },
                Inst::call(
                    Value::VReg(2),
                    "sum_to$body",
                    smallvec![Value::Imm(9), Value::Imm(0)],
                ),
                Inst::new(Opcode::Sub, Value::VReg(3), Value::VReg(2), Value::Imm(3)),
            ],
            term: Term::ret(Value::VReg(3)),
            ..Block::default()
        }],
        ..Function::default()
    };

    Module {
        entry: "main".to_owned(),
        functions: vec![sum_to, main_fn],
        target,
        rodata,
        ..Module::default()
    }
}

fn validate_with_llvm_as(ir: &str) {
    let mut child = Command::new("llvm-as")
        .args(["-o", "/dev/null", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llvm-as");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(ir.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "llvm-as rejected emitted LLVM IR:\n{}\n--- IR ---\n{ir}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn llvm_ir_validates_for_all_three_linux_architectures() {
    let m = Manifest {
        backend: "llvm".to_owned(),
        ..Manifest::default()
    };
    let manifest_bytes = encode_manifest(&m);

    for (triple, target) in [
        ("x86_64-unknown-linux-gnu", Target::X86_64),
        ("aarch64-unknown-linux-gnu", Target::AArch64),
        ("riscv64-unknown-linux-gnu", Target::RiscV64),
    ] {
        let mir = build_sample_ssa_module(target);
        let ir = emit_llvm_ir(&mir, triple, Some(&manifest_bytes)).expect("emit LLVM IR");
        assert!(ir.contains("target triple ="));
        assert!(ir.contains("@hi.rodata"));
        assert!(ir.contains("musttail call"));
        assert!(ir.contains(".note.hilang.manifest"));

        if Command::new("llvm-as").arg("--version").output().is_ok() {
            validate_with_llvm_as(&ir);
        }
    }
}

#[test]
fn llvm_ir_compile_link_with_our_linker_and_execute_on_linux() {
    if Command::new("llc").arg("--version").output().is_err() {
        return;
    }

    let m = Manifest {
        backend: "llvm".to_owned(),
        target: "x86_64-unknown-linux-gnu".to_owned(),
        ..Manifest::default()
    };
    let manifest_bytes = encode_manifest(&m);

    let mir = build_sample_ssa_module(Target::X86_64);
    let ir = emit_llvm_ir(&mir, "x86_64-unknown-linux-gnu", Some(&manifest_bytes))
        .expect("emit x86-64 LLVM IR");
    validate_with_llvm_as(&ir);

    // Compile LLVM IR -> ELF64 relocatable object using `llc`.
    let obj_bytes =
        compile_llvm_to_object(ir.as_bytes(), "x86_64-unknown-linux-gnu").expect("llc compile");

    // Link the `llc` object using OUR deterministic static ELF64 linker!
    let link_obj = LinkObject::read_elf("llvm_out.o", &obj_bytes).expect("read llc ELF64 .o");
    let exe = link_objects(
        vec![link_obj],
        LinkOptions {
            entry: START_SYMBOL.to_owned(),
            exec: false,
            base: 0,
            osabi: 3,
            build_id: Hash::bytes(&manifest_bytes).as_bytes().to_vec(),
            archives: Vec::new(),
        },
    )
    .expect("link llc object with deterministic static ELF64 linker");

    // Verify manifest + build-id + Axiom A13 audit.
    let extracted = extract_manifest(&exe).expect("extract manifest from LLVM static PIE");
    assert_eq!(extracted.raw, manifest_bytes);
    verify_no_gc_rc(&exe).expect("Axiom A13 audit on LLVM static PIE");

    // Execute the compiled + linked binary directly on this Linux x86-64 host!
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let digest = Hash::bytes(&exe).short_hex();
        let path = std::env::temp_dir().join(format!(
            "hi-codegen-llvm-pie-{}-{digest}",
            std::process::id()
        ));
        std::fs::write(&path, &exe).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let output = Command::new(&path).output().expect("execute LLVM static PIE");
        let _ = std::fs::remove_file(&path);

        assert_eq!(output.status.code(), Some(42), "sum_to(9, 0) - 3 must equal 42");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout),
            "llvm-ok\n",
            "inline-asm Linux write syscall must output llvm-ok\\n"
        );
    }
}
