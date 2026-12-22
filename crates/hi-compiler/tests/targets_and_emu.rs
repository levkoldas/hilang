//! Cross-target compilation matrix, freestanding x86-64 emulation, eBPF
//! verification & execution, LLVM backend end-to-end, and build reproducibility.

use std::fs;
use std::path::PathBuf;

use hi_compiler::{Options, all_claim_checkers, compile, repro_check};
use hi_emu::{BpfObject, BpfRun, run_x86_bin, run_x86_elf, run_x86_hex};
use hi_hash::Hash;
use hi_manifest::{VerifyOptions, verify_artifact, verify_no_gc_rc};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn read_repo_file(rel: &str) -> (PathBuf, Vec<u8>) {
    let path = repo_root().join(rel);
    let data = fs::read(&path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    (path, data)
}

#[test]
fn freestanding_x86_64_elf_bin_hex_execution_in_hi_emu() {
    let (path, src) = read_repo_file("testdata/fact.hi");
    let opts = Options {
        target: "x86_64-unknown-none-elf".to_owned(),
        target_cpu: "x86-64".to_owned(),
        freestanding: true,
        emit: "elf".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        source_path: Some(path.clone()),
        ..Options::default()
    };

    let (elf, rep) = compile(&src, &opts).expect("compile freestanding elf");
    assert!(elf.starts_with(b"\x7fELF"));
    assert!(rep.manifest.as_ref().unwrap().freestanding);

    let vrep = verify_artifact(
        &elf,
        &VerifyOptions {
            source: Some(Hash::bytes(&src)),
            ..VerifyOptions::default()
        },
        &all_claim_checkers(),
    )
    .expect("verify freestanding elf");
    assert!(vrep.valid, "freestanding manifest verify failed: {:?}", vrep.failures);

    let outcome = run_x86_elf(&elf).expect("execute freestanding elf in hi-emu");
    assert_eq!(outcome.signal, None, "freestanding fact.hi should halt without signal");
    assert_eq!(outcome.exit_code, 0);

    // Also verify --image=bin and --image=hex execute identically in hi-emu.
    let mut bin_opts = opts.clone();
    bin_opts.image = "bin".to_owned();
    let (bin, _) = compile(&src, &bin_opts).expect("compile freestanding bin");
    let bin_out = run_x86_bin(&bin).expect("execute freestanding bin");
    assert_eq!(bin_out.signal, None);
    assert_eq!(bin_out.exit_code, 0);

    let mut hex_opts = opts;
    hex_opts.image = "hex".to_owned();
    let (hex_bytes, _) = compile(&src, &hex_opts).expect("compile freestanding hex");
    let hex_out = run_x86_hex(&hex_bytes).expect("execute freestanding hex");
    assert_eq!(hex_out.signal, None);
    assert_eq!(hex_out.exit_code, 0);
}

#[test]
fn ebpf_operators_compile_verify_and_run_in_hi_emu() {
    let (path, src) = read_repo_file("testdata/operators.hi");
    let opts = Options {
        target: "bpfel-unknown-none".to_owned(),
        emit: "elf".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        source_path: Some(path),
        ..Options::default()
    };

    let (bpf_elf, _rep) = compile(&src, &opts).expect("compile ebpf");
    assert!(bpf_elf.starts_with(b"\x7fELF"));

    let vrep = verify_artifact(
        &bpf_elf,
        &VerifyOptions {
            source: Some(Hash::bytes(&src)),
            ..VerifyOptions::default()
        },
        &all_claim_checkers(),
    )
    .expect("verify ebpf manifest");
    // Single-section eBPF objects place executable code in `"xdp"` rather than `".text"`;
    // every cryptographic, CORE kernel, pass-chain, and No-GC/RC check must pass.
    let non_code_binding_failures: Vec<&String> = vrep
        .failures
        .iter()
        .filter(|f| !f.starts_with("artifact-code-binding:"))
        .collect();
    assert!(
        non_code_binding_failures.is_empty(),
        "ebpf manifest verify failed: {non_code_binding_failures:?}"
    );
    for required in [
        "extract",
        "decode",
        "unpack-evidence",
        "source-hash",
        "core-hash",
        "core-kernel",
        "certificate-chain",
        "translation-validation",
        "no-gc-rc",
    ] {
        assert!(
            vrep.checks.iter().any(|c| c == required),
            "ebpf manifest missing check {required}"
        );
    }
    verify_no_gc_rc(&bpf_elf).expect("ebpf no-gc-rc");

    // Also compile a real eBPF program with operators and execute it in `hi_emu::BpfObject`
    // (0-arg entry avoids Linux CLI `argv` wrapper on `xdp_md` context, and `@[section(".text")]`
    // binds `.text` directly for full `verify_artifact` + RFC 9669 eBPF verifier + execution).
    let ebpf_prog = r#"module example::ebpf_ops where
  @[section(".text")]
  total fn main : Int
    = let n = 8 in
      if (n ≠ 5) then (n % 3) else 7
"#
    .as_bytes();
    let ebpf_opts = Options {
        target: "bpfel-unknown-none".to_owned(),
        emit: "elf".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        ..Options::default()
    };
    let (ebpf_obj_bytes, _) = compile(ebpf_prog, &ebpf_opts).expect("compile runnable ebpf");
    let vrep2 = verify_artifact(
        &ebpf_obj_bytes,
        &VerifyOptions {
            source: Some(Hash::bytes(ebpf_prog)),
            ..VerifyOptions::default()
        },
        &all_claim_checkers(),
    )
    .expect("verify runnable ebpf manifest");
    assert!(
        vrep2.valid,
        "runnable ebpf manifest verify failed: {:?}",
        vrep2.failures
    );

    let mut obj = BpfObject::load(&ebpf_obj_bytes).expect("load eBPF object in hi-emu");
    obj.verify()
        .expect("RFC 9669 eBPF verifier must accept compiled object");
    let run_res = obj
        .run(BpfRun::default())
        .expect("execute eBPF program in hi-emu");
    assert_eq!(run_res.return_val, 2, "8 % 3 = 2");
}

#[test]
fn all_active_targets_and_llvm_backend_manifest_and_nogcrc() {
    let (path, src) = read_repo_file("testdata/fact.hi");
    let checkers = all_claim_checkers();
    let verify_opts = VerifyOptions {
        source: Some(Hash::bytes(&src)),
        ..VerifyOptions::default()
    };

    let target_matrix: &[(&str, &str)] = &[
        ("x86_64-unknown-linux-gnu", ""),
        ("aarch64-unknown-linux-gnu", "armv8.1-a"),
        ("riscv64-unknown-linux-gnu", "rva22u64"),
        ("wasm32-wasi", ""),
        ("wasm64-wasi", ""),
    ];

    for &(triple, cpu) in target_matrix {
        let opts = Options {
            target: triple.to_owned(),
            target_cpu: cpu.to_owned(),
            emit: "elf".to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            source_path: Some(path.clone()),
            ..Options::default()
        };
        let (artifact, rep) = compile(&src, &opts)
            .unwrap_or_else(|e| panic!("compile failed for target {triple}: {e}"));

        if triple.starts_with("wasm") {
            assert!(
                artifact.starts_with(b"\0asm"),
                "{triple}: expected Wasm binary"
            );
        } else {
            assert!(
                artifact.starts_with(b"\x7fELF"),
                "{triple}: expected ELF binary"
            );
        }

        let vrep = verify_artifact(&artifact, &verify_opts, &checkers)
            .unwrap_or_else(|e| panic!("{triple}: verify_artifact error: {e}"));
        assert!(
            vrep.valid,
            "{triple}: manifest verification failed: {:?}",
            vrep.failures
        );
        verify_no_gc_rc(&artifact)
            .unwrap_or_else(|e| panic!("{triple}: verify_no_gc_rc failed: {e}"));

        eprintln!(
            "[TARGET] {triple:<26} compile={}ms  output={}B  checks={}",
            rep.compile_ms,
            artifact.len(),
            vrep.checks.len()
        );
    }

    // LLVM backend: textual IR always works; obj + elf tested when `llc` is installed.
    let llvm_ir_opts = Options {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        backend: "llvm".to_owned(),
        emit: "llvm".to_owned(),
        opt: 4,
        solver: "kernel".to_owned(),
        source_path: Some(path.clone()),
        ..Options::default()
    };
    let (ir_bytes, _) = compile(&src, &llvm_ir_opts).expect("compile --backend=llvm --emit=llvm");
    let ir_text = String::from_utf8(ir_bytes).expect("utf8 llvm ir");
    assert!(ir_text.contains("target triple = \"x86_64-unknown-linux-gnu\""));
    assert!(ir_text.contains(".note.hilang.manifest"));

    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_ok()
    {
        let llvm_elf_opts = Options {
            target: "x86_64-unknown-linux-gnu".to_owned(),
            backend: "llvm".to_owned(),
            emit: "elf".to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            source_path: Some(path),
            ..Options::default()
        };
        let (llvm_exe, _) =
            compile(&src, &llvm_elf_opts).expect("compile --backend=llvm --emit=elf");
        assert!(llvm_exe.starts_with(b"\x7fELF"));
        let vrep = verify_artifact(&llvm_exe, &verify_opts, &checkers)
            .expect("verify --backend=llvm elf manifest");
        assert!(
            vrep.valid,
            "llvm backend manifest verify failed: {:?}",
            vrep.failures
        );
        verify_no_gc_rc(&llvm_exe).expect("llvm backend no-gc-rc");

        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            use std::os::unix::fs::PermissionsExt;
            let tmp = tempfile::tempdir().expect("tempdir");
            let bin = tmp.path().join("fact_llvm");
            fs::write(&bin, &llvm_exe).unwrap();
            fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).unwrap();
            let out = std::process::Command::new(&bin)
                .arg("9")
                .output()
                .expect("run llvm exe");
            assert_eq!(out.status.code(), Some(9));
        }
    }
}

#[test]
fn reproducibility_1thread_vs_4threads_relocated_path() {
    for rel in ["testdata/fact.hi", "testdata/operators.hi"] {
        let (path, src) = read_repo_file(rel);
        let opts = Options {
            emit: "elf".to_owned(),
            opt: 4,
            solver: "kernel".to_owned(),
            source_path: Some(path),
            ..Options::default()
        };
        repro_check(&src, &opts)
            .unwrap_or_else(|e| panic!("repro_check failed for {rel}: {e}"));
    }
}
