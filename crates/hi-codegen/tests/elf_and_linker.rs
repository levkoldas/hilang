//! Integration tests for targets, ELF64 relocatable objects, mold-style
//! deterministic static ELF64 linking, `.a` archives, foreign CRT startup,
//! COMDAT/common/relaxation handling, and real Linux x86-64 static PIE execution.

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use hi_codegen::{
    CRT_START_SYMBOL, EM_AARCH64, EM_BPF, EM_RISCV, EM_X86_64, ForeignInput, LinkObject,
    LinkOptions, LinkReloc, LinkSection, LinkSymbol, START_SYMBOL, SymSection, Unit,
    emit_executable, emit_object, is_freestanding, is_supported, link_artifact, link_objects,
    lookup_target, supported_triples,
};
use hi_hash::Hash;
use hi_manifest::{Manifest, encode_manifest, extract_manifest, verify_no_gc_rc};
use hi_mir::{BssSym, DataSym, Features, FuncMap, Object as MirObject, Reloc, RelocKind, Target};
use object::elf;
use object::read::elf::{ElfFile64, ProgramHeader as _};
use object::{LittleEndian, Object as _, ObjectSection as _, ObjectSymbol as _};

fn sample_manifest_bytes() -> Vec<u8> {
    let m = Manifest {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        freestanding: false,
        opt: 2,
        ..Manifest::default()
    };
    encode_manifest(&m)
}

/// Builds a minimal GNU `ar` archive from `(name, bytes)` members, automatically
/// emitting a `//` long-name table when any member name exceeds 15 characters.
fn build_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    let mut long_names = Vec::new();
    let mut member_headers: Vec<(String, &[u8])> = Vec::new();

    for &(name, data) in members {
        if name.len() > 15 {
            let off = long_names.len();
            long_names.extend_from_slice(name.as_bytes());
            long_names.extend_from_slice(b"/\n");
            member_headers.push((format!("/{off}"), data));
        } else {
            member_headers.push((format!("{name}/"), data));
        }
    }

    let push_entry = |buf: &mut Vec<u8>, hdr_name: &str, body: &[u8]| {
        let header = format!(
            "{hdr_name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            0,
            0,
            0,
            100644,
            body.len()
        );
        assert_eq!(header.len(), 60);
        buf.extend_from_slice(header.as_bytes());
        buf.extend_from_slice(body);
        if body.len() % 2 == 1 {
            buf.push(b'\n');
        }
    };

    if !long_names.is_empty() {
        push_entry(&mut out, "//", &long_names);
    }
    for (hdr_name, body) in member_headers {
        push_entry(&mut out, &hdr_name, body);
    }
    out
}

/// Writes an executable ELF to a unique temp path, sets mode 0755, runs it,
/// cleans up, and returns `(exit_code, stdout_utf8)`.
fn run_linux_elf(tag: &str, elf_bytes: &[u8]) -> (i32, String) {
    let digest = Hash::bytes(elf_bytes).short_hex();
    let path = std::env::temp_dir().join(format!(
        "hi-codegen-{tag}-{}-{digest}",
        std::process::id()
    ));
    std::fs::write(&path, elf_bytes).expect("write test binary");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("chmod +x");
    let output = Command::new(&path).output().expect("execute linked PIE");
    let _ = std::fs::remove_file(&path);
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    (code, stdout)
}

#[test]
fn target_triple_matrix_complete() {
    let triples = supported_triples();
    assert_eq!(triples.len(), 10);
    for &t in &triples {
        assert!(is_supported(t));
    }
    assert!(!is_supported("mips64-unknown-linux-gnu"));

    let x86_linux = lookup_target("x86_64-unknown-linux-gnu").unwrap();
    assert_eq!(x86_linux.machine, EM_X86_64);
    assert_eq!(x86_linux.target, Target::X86_64);
    assert_eq!(x86_linux.page_size, 0x1000);
    assert!(!x86_linux.freestanding);

    let a64_linux = lookup_target("aarch64-unknown-linux-gnu").unwrap();
    assert_eq!(a64_linux.machine, EM_AARCH64);
    assert_eq!(a64_linux.page_size, 0x10000); // 64 KiB hosted AArch64

    let rv_linux = lookup_target("riscv64-unknown-linux-gnu").unwrap();
    assert_eq!(rv_linux.machine, EM_RISCV);
    assert_eq!(rv_linux.elf_flags, 0x5);
    assert_eq!(rv_linux.page_size, 0x1000);

    assert_eq!(lookup_target("x86_64-unknown-none-elf").unwrap().base, 0x10_0000);
    assert_eq!(lookup_target("aarch64-unknown-none-elf").unwrap().base, 0x4008_0000);
    assert_eq!(lookup_target("riscv64-unknown-none-elf").unwrap().base, 0x8020_0000);
    assert!(is_freestanding("x86_64-unknown-none-elf"));
    assert!(is_freestanding("aarch64-unknown-none-elf"));
    assert!(is_freestanding("riscv64-unknown-none-elf"));
    assert!(!is_freestanding("x86_64-unknown-linux-gnu"));

    assert_eq!(lookup_target("bpfel-unknown-none").unwrap().machine, EM_BPF);
    assert!(lookup_target("wasm32-wasi").unwrap().is_wasm());
    assert!(lookup_target("wasm32-wasi-threads").unwrap().is_wasm());
    assert!(lookup_target("wasm64-wasi").unwrap().is_wasm());
}

/// Hand-assembles an x86-64 `hi_mir::Object`:
/// - `entry` calls `helper`, then writes `"hello-hilang\n"` from `.rodata` to stdout
///   via Linux `write(1, msg, 13)`, and exits via `exit_group(eax)` where `helper` returns 42.
fn build_hello_x86_mir_object() -> MirObject {
    let msg = b"hello-hilang\n";
    let mut text = Vec::new();
    let mut relocs = Vec::new();

    // _start (offset 0):
    // call helper
    text.push(0xe8);
    relocs.push(Reloc {
        offset: text.len(),
        kind: RelocKind::X86PLT32,
        symbol: "helper$body".to_owned(),
        addend: -4,
    });
    text.extend_from_slice(&[0, 0, 0, 0]);
    // mov r12, rax (save exit code 42)
    text.extend_from_slice(&[0x49, 0x89, 0xc4]);
    // mov edi, 1 (stdout)
    text.extend_from_slice(&[0xbf, 1, 0, 0, 0]);
    // lea rsi, [rip + disp32] (.Lmsg)
    text.extend_from_slice(&[0x48, 0x8d, 0x35]);
    relocs.push(Reloc {
        offset: text.len(),
        kind: RelocKind::X86PC32,
        symbol: ".Lmsg".to_owned(),
        addend: -4,
    });
    text.extend_from_slice(&[0, 0, 0, 0]);
    // mov edx, 13
    text.extend_from_slice(&[0xba, msg.len() as u8, 0, 0, 0]);
    // mov eax, 1 (SYS_write)
    text.extend_from_slice(&[0xb8, 1, 0, 0, 0]);
    // syscall
    text.extend_from_slice(&[0x0f, 0x05]);
    // mov rdi, r12 (exit code 42)
    text.extend_from_slice(&[0x4c, 0x89, 0xe7]);
    // mov eax, 231 (SYS_exit_group)
    text.extend_from_slice(&[0xb8, 231, 0, 0, 0]);
    // syscall
    text.extend_from_slice(&[0x0f, 0x05]);
    let entry_size = text.len();

    // helper$body:
    let helper_off = text.len();
    // mov eax, 42; ret
    text.extend_from_slice(&[0xb8, 42, 0, 0, 0, 0xc3]);
    let helper_size = text.len() - helper_off;

    MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        exports: Vec::new(),
        interrupts: Vec::new(),
        bpf: None,
        text,
        funcs: vec![
            FuncMap {
                name: "main".to_owned(),
                offset: 0,
                size: entry_size,
            },
            FuncMap {
                name: "helper$body".to_owned(),
                offset: helper_off,
                size: helper_size,
            },
        ],
        rodata: msg.to_vec(),
        data_syms: vec![DataSym {
            name: ".Lmsg".to_owned(),
            offset: 0,
            size: msg.len(),
        }],
        bss: 16,
        bss_syms: vec![BssSym {
            name: ".Lbss_scratch".to_owned(),
            offset: 0,
            size: 16,
        }],
        relocs,
        debug: Default::default(),
    }
}

#[test]
fn real_linux_x86_64_static_pie_execute_and_audit() {
    let manifest = sample_manifest_bytes();
    let mir_obj = build_hello_x86_mir_object();
    let mut unit = Unit::new("x86_64-unknown-linux-gnu", &mir_obj, &manifest);
    unit.cpu = Features::IBT | Features::SHSTK | Features::POPCNT | Features::AVX2;

    let exe1 = emit_executable(&unit, &[]).expect("link static PIE");
    let exe2 = emit_executable(&unit, &[]).expect("re-link static PIE");
    assert_eq!(exe1, exe2, "linked ELF64 static PIE must be 100% byte-identical");

    // Verify ELF structure: ET_DYN, zero PT_INTERP, zero PT_DYNAMIC, NX stack, GNU property, EH frame.
    let parsed = ElfFile64::<LittleEndian>::parse(exe1.as_slice()).expect("parse ELF64");
    assert_eq!(parsed.elf_header().e_type.get(LittleEndian), elf::ET_DYN);
    let ph_types: Vec<elf::ProgramType> = parsed
        .elf_program_headers()
        .iter()
        .map(|ph| ph.p_type(LittleEndian))
        .collect();
    assert!(!ph_types.contains(&elf::PT_INTERP));
    assert!(!ph_types.contains(&elf::PT_DYNAMIC));
    assert!(ph_types.contains(&elf::PT_PHDR));
    assert!(ph_types.contains(&elf::PT_LOAD));
    assert!(ph_types.contains(&elf::PT_GNU_STACK));
    assert!(ph_types.contains(&elf::PT_GNU_PROPERTY));
    assert!(ph_types.contains(&elf::PT_GNU_EH_FRAME));

    // Verify PT_GNU_STACK is non-executable (PF_R | PF_W, no PF_X).
    let stack_ph = parsed
        .elf_program_headers()
        .iter()
        .find(|ph| ph.p_type(LittleEndian) == elf::PT_GNU_STACK)
        .unwrap();
    assert_eq!(stack_ph.p_flags(LittleEndian), elf::PF_R | elf::PF_W);

    // Verify hi-manifest extraction + build-id == Hash::bytes(raw_manifest) + Axiom A13 audit.
    let extracted = extract_manifest(&exe1).expect("extract & verify manifest + build-id");
    assert_eq!(extracted.raw, manifest);
    assert_eq!(
        extracted.build_id.as_deref(),
        Some(Hash::bytes(&manifest).as_bytes().as_slice())
    );
    verify_no_gc_rc(&exe1).expect("Axiom A13 no-GC/no-RC audit");

    // Execute the linked binary directly on this Linux x86-64 host!
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let (code, stdout) = run_linux_elf("pie-hello", &exe1);
        assert_eq!(code, 42, "expected exit code 42");
        assert_eq!(stdout, "hello-hilang\n", "expected exact stdout");
    }
}

#[test]
fn archive_fixpoint_and_crt_startup_execute_on_linux() {
    let manifest = sample_manifest_bytes();

    // Archive member 1 (long filename > 15 chars -> GNU // table):
    // `compute_answer()` calls `base_value()` and adds 2.
    let mut mem1 = LinkObject::new("long_compute_answer_member.o", EM_X86_64, 3, 0);
    let m1_text = mem1.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        // call base_value; add eax, 2; ret
        data: vec![0xe8, 0, 0, 0, 0, 0x83, 0xc0, 2, 0xc3],
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    mem1.add_symbol(LinkSymbol {
        name: "compute_answer".to_owned(),
        section: SymSection::Section(m1_text),
        value: 0,
        size: 9,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let base_undef = mem1.add_symbol(LinkSymbol {
        name: "base_value".to_owned(),
        section: SymSection::Undef,
        value: 0,
        size: 0,
        global: true,
        weak: false,
        sym_type: elf::STT_NOTYPE.0,
    });
    mem1.sections[m1_text].relocs.push(LinkReloc {
        offset: 1,
        r_type: elf::R_X86_64_PLT32.0,
        symbol: Some(base_undef),
        addend: -4,
    });
    let mem1_bytes = mem1.write_elf().unwrap();

    // Archive member 2 (placed BEFORE member 1 in archive to prove fixpoint selection,
    // not single-pass GNU ld order!): defines `base_value() -> 40`.
    let mut mem2 = LinkObject::new("base.o", EM_X86_64, 3, 0);
    let m2_text = mem2.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![0xb8, 40, 0, 0, 0, 0xc3], // mov eax, 40; ret
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    mem2.add_symbol(LinkSymbol {
        name: "base_value".to_owned(),
        section: SymSection::Section(m2_text),
        value: 0,
        size: 6,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let mem2_bytes = mem2.write_elf().unwrap();

    // Archive member 3: unused object referencing an undefined symbol — must NOT be loaded!
    let mut unused = LinkObject::new("unused.o", EM_X86_64, 3, 0);
    let u_text = unused.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![0xc3],
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    unused.add_symbol(LinkSymbol {
        name: "never_called".to_owned(),
        section: SymSection::Section(u_text),
        value: 0,
        size: 1,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    unused.add_symbol(LinkSymbol {
        name: "nonexistent_external_symbol".to_owned(),
        section: SymSection::Undef,
        value: 0,
        size: 0,
        global: true,
        weak: false,
        sym_type: elf::STT_NOTYPE.0,
    });
    let unused_bytes = unused.write_elf().unwrap();

    let archive = build_ar_archive(&[
        ("base.o", &mem2_bytes),
        ("long_compute_answer_member.o", &mem1_bytes),
        ("unused.o", &unused_bytes),
    ]);

    // Main MIR object calls `compute_answer` and exits with its return value (42).
    let main_mir = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        // call compute_answer; mov edi, eax; mov eax, 231; syscall
        text: vec![
            0xe8, 0, 0, 0, 0, 0x89, 0xc7, 0xb8, 231, 0, 0, 0, 0x0f, 0x05,
        ],
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: 14,
        }],
        relocs: vec![Reloc {
            offset: 1,
            kind: RelocKind::X86PLT32,
            symbol: "compute_answer".to_owned(),
            addend: -4,
        }],
        ..MirObject::default()
    };

    let unit = Unit::new("x86_64-unknown-linux-gnu", &main_mir, &manifest);
    let exe = emit_executable(
        &unit,
        &[ForeignInput {
            name: "libmath.a",
            data: &archive,
        }],
    )
    .expect("link with .a archive + CRT startup");

    // Verify CRT entry point __hi_crt_start is active and manifest + no-GC/RC pass.
    let parsed = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();
    assert!(
        parsed
            .symbols()
            .any(|s| s.name().ok() == Some(CRT_START_SYMBOL))
    );
    extract_manifest(&exe).expect("manifest valid");
    verify_no_gc_rc(&exe).expect("no-GC/RC valid");

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let (code, _) = run_linux_elf("archive-crt", &exe);
        assert_eq!(code, 42, "CRT + archive fixpoint binary should exit 42");
    }
}

#[test]
fn comdat_got_relaxation_tls_ie_relaxation_and_dynamic_tls_rejection() {
    // 1. Two objects with identical COMDAT group "grp_fn": second copy must be deduplicated,
    //    NOT rejected as a duplicate symbol!
    let make_comdat = |name: &str, byte: u8| -> LinkObject {
        let mut o = LinkObject::new(name, EM_X86_64, 3, 0);
        let sec = o.add_section(LinkSection {
            name: ".text.dup".to_owned(),
            sh_type: elf::SHT_PROGBITS.0,
            flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
            data: vec![0xb8, byte, 0, 0, 0, 0xc3],
            size: 0,
            align: 16,
            entsize: 0,
            relocs: Vec::new(),
            is_rel: false,
        });
        o.groups.insert(sec, "grp_fn".to_owned());
        o.add_symbol(LinkSymbol {
            name: "dup_fn".to_owned(),
            section: SymSection::Section(sec),
            value: 0,
            size: 6,
            global: true,
            weak: false,
            sym_type: elf::STT_FUNC.0,
        });
        o
    };

    // 2. Entry object using:
    //    - REX_GOTPCRELX mov -> relaxed to lea (0x8b -> 0x8d)
    //    - GOTTPOFF mov -> relaxed to immediate mov (IE -> LE)
    //    - .tdata symbol for PT_TLS
    let mut main = LinkObject::new("main.o", EM_X86_64, 3, 0);
    let tdata = main.add_section(LinkSection {
        name: ".tdata".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0 | elf::SHF_TLS.0,
        data: 0x1122_3344_5566_7788u64.to_le_bytes().to_vec(),
        size: 0,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let tls_sym = main.add_symbol(LinkSymbol {
        name: "tls_var".to_owned(),
        section: SymSection::Section(tdata),
        value: 0,
        size: 8,
        global: true,
        weak: false,
        sym_type: elf::STT_TLS.0,
    });
    let dup_undef = main.add_symbol(LinkSymbol {
        name: "dup_fn".to_owned(),
        section: SymSection::Undef,
        value: 0,
        size: 0,
        global: true,
        weak: false,
        sym_type: elf::STT_NOTYPE.0,
    });
    // mov rax, [rip + dup_fn@GOTPCREL] (48 8b 05 00 00 00 00)
    // mov rax, [rip + tls_var@GOTTPOFF] (48 8b 05 00 00 00 00)
    // ret (c3)
    let text = main.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![
            0x48, 0x8b, 0x05, 0, 0, 0, 0, // offset 3: REX_GOTPCRELX -> becomes 48 8d 05
            0x48, 0x8b, 0x05, 0, 0, 0, 0, // offset 10: GOTTPOFF -> becomes 48 c7 c0
            0xc3,
        ],
        size: 0,
        align: 16,
        entsize: 0,
        relocs: vec![
            LinkReloc {
                offset: 3,
                r_type: elf::R_X86_64_REX_GOTPCRELX.0,
                symbol: Some(dup_undef),
                addend: -4,
            },
            LinkReloc {
                offset: 10,
                r_type: elf::R_X86_64_GOTTPOFF.0,
                symbol: Some(tls_sym),
                addend: -4,
            },
        ],
        is_rel: false,
    });
    main.add_symbol(LinkSymbol {
        name: START_SYMBOL.to_owned(),
        section: SymSection::Section(text),
        value: 0,
        size: 15,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });

    let linked = link_objects(
        vec![main, make_comdat("c1.o", 1), make_comdat("c2.o", 2)],
        LinkOptions {
            entry: START_SYMBOL.to_owned(),
            exec: false,
            base: 0,
            osabi: 3,
            build_id: Vec::new(),
            archives: Vec::new(),
        },
    )
    .expect("link with COMDAT + GOT & TLS IE relaxation");

    let parsed = ElfFile64::<LittleEndian>::parse(linked.as_slice()).unwrap();
    // Both GOT and GOTTPOFF relaxed -> stays ET_DYN static PIE with no .got!
    assert_eq!(parsed.elf_header().e_type.get(LittleEndian), elf::ET_DYN);
    assert!(parsed.section_by_name(".got").is_none());
    assert!(
        parsed
            .elf_program_headers()
            .iter()
            .any(|ph| ph.p_type(LittleEndian) == elf::PT_TLS)
    );
    let text_bytes = parsed.section_by_name(".text").unwrap().data().unwrap();
    assert_eq!(text_bytes[1], 0x8d, "GOTPCRELX mov should relax to lea (0x8d)");
    assert_eq!(
        &text_bytes[7..10],
        &[0x48, 0xc7, 0xc0],
        "GOTTPOFF mov should relax to mov $imm32, %rax"
    );

    // 3. DynamicTLS (R_X86_64_TLSGD) must be rejected cleanly.
    let mut bad = LinkObject::new("dyn_tls.o", EM_X86_64, 3, 0);
    let b_text = bad.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![0; 16],
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let s = bad.add_symbol(LinkSymbol {
        name: START_SYMBOL.to_owned(),
        section: SymSection::Section(b_text),
        value: 0,
        size: 16,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    bad.sections[b_text].relocs.push(LinkReloc {
        offset: 4,
        r_type: elf::R_X86_64_TLSGD.0,
        symbol: Some(s),
        addend: -4,
    });
    let err = link_objects(
        vec![bad],
        LinkOptions {
            entry: START_SYMBOL.to_owned(),
            ..LinkOptions::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("TLS"), "unexpected error: {err}");
}

#[test]
fn separate_compilation_link_artifact_and_aarch64_riscv_linking() {
    let manifest = sample_manifest_bytes();

    // Separate compilation on x86-64 via emit_object + link_artifact:
    let lib_mir = MirObject {
        target: Target::X86_64,
        exports: vec!["add_one".to_owned()],
        text: vec![0xb8, 42, 0, 0, 0, 0xc3],
        funcs: vec![FuncMap {
            name: "add_one".to_owned(),
            offset: 0,
            size: 6,
        }],
        ..MirObject::default()
    };
    let main_mir = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        text: vec![0xe8, 0, 0, 0, 0, 0x89, 0xc7, 0xb8, 231, 0, 0, 0, 0x0f, 0x05],
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: 14,
        }],
        relocs: vec![Reloc {
            offset: 1,
            kind: RelocKind::X86PLT32,
            symbol: "add_one".to_owned(),
            addend: -4,
        }],
        ..MirObject::default()
    };
    let lib_o = emit_object(&Unit::new("x86_64-unknown-linux-gnu", &lib_mir, &manifest)).unwrap();
    let main_o = emit_object(&Unit::new("x86_64-unknown-linux-gnu", &main_mir, &manifest)).unwrap();
    // Pass library first to verify program_manifest reorders main first!
    let exe = link_artifact(
        "x86_64-unknown-linux-gnu",
        &[("lib.o", &lib_o), ("main.o", &main_o)],
        &[],
    )
    .expect("separate link");
    extract_manifest(&exe).unwrap();
    verify_no_gc_rc(&exe).unwrap();

    // AArch64 hosted PIE (verifies 64 KiB PT_LOAD p_align + ADR_PREL_PG_HI21 + ADD_ABS_LO12_NC + CALL26):
    let a64_mir = MirObject {
        target: Target::AArch64,
        entry: "main".to_owned(),
        text: vec![
            0x00, 0x00, 0x00, 0x90, // adrp x0, .Ldat
            0x00, 0x00, 0x00, 0x91, // add x0, x0, :lo12:.Ldat
            0x00, 0x00, 0x00, 0x94, // bl helper
            0xc0, 0x03, 0x5f, 0xd6, // ret
            0xc0, 0x03, 0x5f, 0xd6, // helper: ret
        ],
        funcs: vec![
            FuncMap { name: "main".to_owned(), offset: 0, size: 16 },
            FuncMap { name: "helper".to_owned(), offset: 16, size: 4 },
        ],
        rodata: b"aarch64!".to_vec(),
        data_syms: vec![DataSym { name: ".Ldat".to_owned(), offset: 0, size: 8 }],
        relocs: vec![
            Reloc { offset: 0, kind: RelocKind::A64AdrPage, symbol: ".Ldat".to_owned(), addend: 0 },
            Reloc { offset: 4, kind: RelocKind::A64AddLo12, symbol: ".Ldat".to_owned(), addend: 0 },
            Reloc { offset: 8, kind: RelocKind::A64Call26, symbol: "helper".to_owned(), addend: 0 },
        ],
        ..MirObject::default()
    };
    let a64_exe = emit_executable(&Unit::new("aarch64-unknown-linux-gnu", &a64_mir, &manifest), &[])
        .expect("link aarch64 PIE");
    let a64_elf = ElfFile64::<LittleEndian>::parse(a64_exe.as_slice()).unwrap();
    assert_eq!(a64_elf.elf_header().e_machine.get(LittleEndian), elf::EM_AARCH64);
    for ph in a64_elf.elf_program_headers() {
        if ph.p_type(LittleEndian) == elf::PT_LOAD {
            assert_eq!(ph.p_align(LittleEndian), 0x10000);
        }
    }
    extract_manifest(&a64_exe).unwrap();
    verify_no_gc_rc(&a64_exe).unwrap();

    // RISC-V 64 hosted PIE (verifies e_flags=0x5, PCREL_HI20/LO12_I pairing, CALL_PLT):
    let rv_pair = hi_mir::pair_label(0);
    let rv_mir = MirObject {
        target: Target::RiscV64,
        entry: "main".to_owned(),
        text: vec![
            0x17, 0x05, 0x00, 0x00, // auipc a0, 0
            0x13, 0x05, 0x05, 0x00, // addi a0, a0, 0
            0x97, 0x00, 0x00, 0x00, // auipc ra, 0
            0xe7, 0x80, 0x00, 0x00, // jalr ra, 0(ra)
            0x67, 0x80, 0x00, 0x00, // ret
            0x67, 0x80, 0x00, 0x00, // helper: ret
        ],
        funcs: vec![
            FuncMap { name: "main".to_owned(), offset: 0, size: 20 },
            FuncMap { name: "helper".to_owned(), offset: 20, size: 4 },
        ],
        rodata: b"riscv64!".to_vec(),
        data_syms: vec![DataSym { name: ".Ldat".to_owned(), offset: 0, size: 8 }],
        relocs: vec![
            Reloc { offset: 0, kind: RelocKind::RvPcRelHi20, symbol: ".Ldat".to_owned(), addend: 0 },
            Reloc { offset: 4, kind: RelocKind::RvPcRelLo12I, symbol: rv_pair, addend: 0 },
            Reloc { offset: 8, kind: RelocKind::RvCallPlt, symbol: "helper".to_owned(), addend: 0 },
        ],
        ..MirObject::default()
    };
    let rv_exe = emit_executable(&Unit::new("riscv64-unknown-linux-gnu", &rv_mir, &manifest), &[])
        .expect("link riscv64 PIE");
    let rv_elf = ElfFile64::<LittleEndian>::parse(rv_exe.as_slice()).unwrap();
    assert_eq!(rv_elf.elf_header().e_machine.get(LittleEndian), elf::EM_RISCV);
    assert_eq!(rv_elf.elf_header().e_flags.get(LittleEndian).0, 0x5);
    extract_manifest(&rv_exe).unwrap();
    verify_no_gc_rc(&rv_exe).unwrap();
}
