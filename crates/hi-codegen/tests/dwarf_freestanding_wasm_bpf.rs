//! Integration tests for DWARF 5 (parsed back with `gimli::Dwarf`), freestanding
//! runtime + `.bin`/Intel `.hex` firmware images, Wasm `"hilang.manifest"`, and
//! eBPF ELF64 + libbpf BTF / `.BTF.ext`.

use std::borrow::Cow;

use gimli::{DwarfSections, EndianSlice, LittleEndian as GimliLe};
use hi_codegen::{
    BPF_MAP_TYPE_RINGBUF, BTF_MAGIC, CfiOp, CfiRow, DebugUnit, FuncCfi, SourcePosition, Unit,
    emit_bpf_object, emit_executable, emit_wasm_with_manifest, image_bin, image_hex,
    parse_intel_hex,
};
use hi_manifest::{
    Manifest, encode_manifest, extract_manifest, strip_wasm_manifest, verify_no_gc_rc,
};
use hi_mir::{
    BPFMap, BPFProgram, Class, DebugInfo, DebugParam, FuncDebug, FuncMap, InlineScope, Interrupt,
    LineEntry, Object as MirObject, Reloc, RelocKind, Target, Value,
};
use object::elf;
use object::read::elf::ElfFile64;
use object::{LittleEndian, Object as _, ObjectSection as _, ObjectSymbol as _};

fn test_manifest() -> Vec<u8> {
    let m = Manifest {
        target: "x86_64-unknown-linux-gnu".to_owned(),
        opt: 2,
        ..Manifest::default()
    };
    encode_manifest(&m)
}

#[test]
fn dwarf5_roundtrip_parsed_by_gimli() {
    let manifest = test_manifest();
    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        // 32 bytes of x86-64 code (main: 0..24, helper: 24..32)
        text: vec![0x90; 32],
        funcs: vec![
            FuncMap {
                name: "main".to_owned(),
                offset: 0,
                size: 24,
            },
            FuncMap {
                name: "helper$body".to_owned(),
                offset: 24,
                size: 8,
            },
        ],
        debug: DebugInfo {
            lines: vec![
                LineEntry { offset: 0, span: 1, scope: 0 },
                LineEntry { offset: 8, span: 2, scope: 1 },
                LineEntry { offset: 16, span: 3, scope: 0 },
                LineEntry { offset: 24, span: 4, scope: 0 },
            ],
            spans: Vec::new(),
            funcs: vec![
                FuncDebug {
                    name: "main".to_owned(),
                    source_name: "main".to_owned(),
                    span: 1,
                    params: vec![
                        DebugParam {
                            name: "x".to_owned(),
                            location: Value::VReg(7), // RDI -> DWARF reg 5
                            class: Class::Int,
                        },
                        DebugParam {
                            name: "y".to_owned(),
                            location: Value::StackSlot(16),
                            class: Class::Int,
                        },
                        DebugParam {
                            name: "k".to_owned(),
                            location: Value::Imm(99),
                            class: Class::Int,
                        },
                    ],
                    inlines: vec![InlineScope {
                        callee: "inlined_add".to_owned(),
                        call_span: 2,
                        decl_span: 2,
                        parent: -1,
                        params: Vec::new(),
                    }],
                },
                FuncDebug {
                    name: "helper$body".to_owned(),
                    source_name: "helper".to_owned(),
                    span: 4,
                    params: Vec::new(),
                    inlines: Vec::new(),
                },
            ],
        },
        ..MirObject::default()
    };

    let dbg = DebugUnit {
        producer: "hic 2.0.0".to_owned(),
        comp_dir: "/workspace".to_owned(),
        files: vec!["src/main.hi".to_owned(), "src/util.hi".to_owned()],
        positions: vec![
            SourcePosition { file: 0, line: 10, col: 1 },
            SourcePosition { file: 0, line: 12, col: 5 },
            SourcePosition { file: 0, line: 15, col: 1 },
            SourcePosition { file: 1, line: 4, col: 1 },
        ],
    };

    let cfi = [
        FuncCfi {
            name: "main".to_owned(),
            outermost: true,
            rows: vec![
                CfiRow { offset: 4, op: CfiOp::DefCfaOffset, reg: 0, value: 16 },
                CfiRow { offset: 8, op: CfiOp::Offset, reg: 6, value: -16 },
            ],
        },
        FuncCfi {
            name: "helper$body".to_owned(),
            outermost: false,
            rows: Vec::new(),
        },
    ];

    let mut unit = Unit::new("x86_64-unknown-linux-gnu", &mir_obj, &manifest);
    unit.debug = Some(&dbg);
    unit.cfi = &cfi;

    let exe = emit_executable(&unit, &[]).expect("link ELF with DWARF 5");
    let elf = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();

    // Load all DWARF 5 sections directly into `gimli::Dwarf`!
    let load_sec = |id: gimli::SectionId| -> Result<Cow<'_, [u8]>, ()> {
        let data = elf
            .section_by_name(id.name())
            .and_then(|s| s.data().ok())
            .unwrap_or(&[]);
        Ok(Cow::Borrowed(data))
    };
    let dwarf_sections = DwarfSections::load(load_sec).expect("gimli::DwarfSections::load");
    let dwarf = dwarf_sections.borrow(|s| EndianSlice::new(s, GimliLe));

    let mut units = dwarf.units();
    let header = units.next().unwrap().expect("expected DWARF 5 compile unit");
    assert_eq!(header.version(), 5, "must be DWARF 5");
    let cu = dwarf.unit(header).expect("parse DWARF 5 unit");

    let mut tags = Vec::new();
    let mut subprograms = Vec::new();
    let mut param_names = Vec::new();
    let mut inlined_count = 0usize;

    let mut entries = cu.entries();
    while let Some(entry) = entries.next_dfs().expect("walk DIE tree") {
        tags.push(entry.tag());
        if entry.tag() == gimli::DW_TAG_subprogram
            && let Some(attr) = entry.attr_value(gimli::DW_AT_name)
        {
            let s = dwarf.attr_string(&cu, attr).unwrap().to_string_lossy().into_owned();
            subprograms.push(s);
        }
        if entry.tag() == gimli::DW_TAG_formal_parameter {
            if let Some(attr) = entry.attr_value(gimli::DW_AT_name) {
                let s = dwarf.attr_string(&cu, attr).unwrap().to_string_lossy().into_owned();
                param_names.push(s);
            }
            if let Some(gimli::AttributeValue::LocationListsRef(off)) =
                entry.attr_value(gimli::DW_AT_location)
            {
                let mut locs = dwarf.locations(&cu, off).expect("decode .debug_loclists");
                let first = locs.next().expect("read location entry");
                assert!(first.is_some(), "parameter should have a location range");
            }
        }
        if entry.tag() == gimli::DW_TAG_inlined_subroutine {
            inlined_count += 1;
            let mut rngs = dwarf.die_ranges(&cu, entry).expect("decode .debug_rnglists");
            let first = rngs.next().expect("read range");
            assert!(first.is_some(), "inlined subroutine should have a PC range");
        }
    }

    assert!(tags.contains(&gimli::DW_TAG_compile_unit));
    assert!(tags.contains(&gimli::DW_TAG_base_type));
    assert!(subprograms.contains(&"_start".to_owned()));
    assert!(subprograms.contains(&"helper".to_owned()));
    assert!(subprograms.contains(&"inlined_add".to_owned()));
    assert_eq!(param_names, vec!["x", "y", "k"]);
    assert_eq!(inlined_count, 1);

    // Decode DWARF 5 `.debug_line` program via `gimli`!
    let line_prog = cu.line_program.clone().expect("DWARF 5 line program present");
    assert_eq!(line_prog.header().version(), 5);
    let mut rows = line_prog.rows();
    let mut decoded_lines = Vec::new();
    while let Some((_, row)) = rows.next_row().expect("decode DWARF 5 line row") {
        if !row.end_sequence()
            && let Some(line) = row.line()
        {
            decoded_lines.push(line.get());
        }
    }
    assert_eq!(decoded_lines, vec![10, 12, 15, 4]);
}

#[test]
fn freestanding_runtime_and_firmware_bin_hex_roundtrip() {
    let manifest = test_manifest();

    let cases: &[(&str, Target, u64, Vec<u8>, i32)] = &[
        (
            "x86_64-unknown-none-elf",
            Target::X86_64,
            0x0010_0000,
            vec![0xb8, 0, 0, 0, 0, 0xc3, 0xc3], // hi_main: xor/mov 0; ret; irq: ret
            32,
        ),
        (
            "aarch64-unknown-none-elf",
            Target::AArch64,
            0x4008_0000,
            vec![0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
            5,
        ),
        (
            "riscv64-unknown-none-elf",
            Target::RiscV64,
            0x8020_0000,
            vec![0x13, 0x05, 0x00, 0x00, 0x67, 0x80, 0x00, 0x00, 0x67, 0x80, 0x00, 0x00],
            5,
        ),
    ];

    for &(triple, target, base, ref code, irq_vec) in cases {
        let irq_off = if target == Target::X86_64 { 6 } else { 8 };
        let mir_obj = MirObject {
            target,
            entry: "main".to_owned(),
            interrupts: vec![Interrupt {
                vector: irq_vec,
                func: "irq_handler".to_owned(),
            }],
            text: code.clone(),
            funcs: vec![
                FuncMap {
                    name: "main".to_owned(),
                    offset: 0,
                    size: irq_off,
                },
                FuncMap {
                    name: "irq_handler".to_owned(),
                    offset: irq_off,
                    size: code.len() - irq_off,
                },
            ],
            rodata: b"firmware-banner\n".to_vec(),
            ..MirObject::default()
        };

        let mut unit = Unit::new(triple, &mir_obj, &manifest);
        unit.arena = 4096;
        let elf_bytes = emit_executable(&unit, &[]).expect("link freestanding ET_EXEC");

        let parsed = ElfFile64::<LittleEndian>::parse(elf_bytes.as_slice()).unwrap();
        assert_eq!(parsed.elf_header().e_type.get(LittleEndian), elf::ET_EXEC);
        assert_eq!(parsed.elf_header().e_entry.get(LittleEndian), base);

        let sym_names: Vec<String> = parsed
            .symbols()
            .filter_map(|s| s.name().ok().map(str::to_owned))
            .collect();
        for required in [
            "_start",
            "hi_main",
            "hi_halt",
            "hi_write",
            "__hi_vectors",
            "__hi_arena_start",
            "__hi_arena_end",
        ] {
            assert!(
                sym_names.iter().any(|s| s == required),
                "{triple}: missing runtime symbol {required}"
            );
        }
        if target == Target::RiscV64 {
            assert!(sym_names.iter().any(|s| s == "hi_sbi_call"));
            assert!(sym_names.iter().any(|s| s == "hi_sbi_value"));
        }

        // Convert ELF -> flat .bin and Intel .hex and verify round-trip equivalence!
        let bin = image_bin(&elf_bytes).expect("image_bin");
        let hex_bytes = image_hex(&elf_bytes).expect("image_hex");
        let hex_str = std::str::from_utf8(&hex_bytes).expect("valid UTF-8 Intel HEX");
        assert!(hex_str.contains(":02000004"), "expected type 04 extended linear address");
        assert!(hex_str.contains(":04000005"), "expected type 05 start linear address");
        assert!(hex_str.ends_with(":00000001FF\n"), "expected type 01 EOF");

        let decoded = parse_intel_hex(hex_str).expect("parse & checksum-verify Intel HEX");
        assert_eq!(decoded.start_linear_address, Some(base as u32));
        assert_eq!(decoded.to_flat_bin(), bin, "{triple}: .hex must match .bin");
    }

    // Verify type 02 (Extended Segment Address) parsing & checksum checking too.
    // Checksum of [02, 00, 10, 00, AA, BB] = -(0x02 + 0x10 + 0xAA + 0xBB) = -(0x177) = 0x89.
    let seg_hex = ":020000021000EC\n:02001000AABB89\n:00000001FF\n";
    let dec = parse_intel_hex(seg_hex).expect("parse type 02 Intel HEX");
    assert_eq!(dec.bytes.get(&0x10010), Some(&0xAA));
    assert_eq!(dec.bytes.get(&0x10011), Some(&0xBB));
    assert!(parse_intel_hex(":02001000AABB00\n:00000001FF\n").is_err());
}

#[test]
fn wasm_manifest_emit_extract_strip_and_nogcrc() {
    let manifest = test_manifest();

    // Build a valid minimal Wasm32 module using wasm-encoder.
    let mut m = wasm_encoder::Module::new();
    let mut types = wasm_encoder::TypeSection::new();
    types.ty().function([], [wasm_encoder::ValType::I64]);
    m.section(&types);
    let mut funcs = wasm_encoder::FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);
    let mut exports = wasm_encoder::ExportSection::new();
    exports.export("main", wasm_encoder::ExportKind::Func, 0);
    m.section(&exports);
    let mut code = wasm_encoder::CodeSection::new();
    let mut body = wasm_encoder::Function::new([]);
    body.instruction(&wasm_encoder::Instruction::I64Const(42));
    body.instruction(&wasm_encoder::Instruction::End);
    code.function(&body);
    m.section(&code);
    let raw_wasm = m.finish();

    let with_manifest =
        emit_wasm_with_manifest(&raw_wasm, &manifest).expect("embed hilang.manifest in Wasm");

    let extracted = extract_manifest(&with_manifest).expect("extract Wasm manifest");
    assert_eq!(extracted.raw, manifest);
    verify_no_gc_rc(&with_manifest).expect("Wasm Axiom A13 audit");

    let stripped = strip_wasm_manifest(&with_manifest).expect("strip Wasm manifest");
    assert_eq!(stripped, raw_wasm, "stripping manifest must restore exact original Wasm");
}

#[test]
fn ebpf_elf_btf_and_manifest() {
    let manifest = test_manifest();

    // eBPF bytecode:
    // Entry `xdp_prog` (bytes 0..32):
    //   0..16:  lddw r1, map_fd (opcode 0x18, 16 bytes) -> R_BPF_64_64 against "counters"
    //   16..24: call +1 (opcode 0x85, src=1 -> BPF-to-BPF call to offset 32 = helper)
    //   24..32: exit (opcode 0x95)
    // Helper `helper_fn` (bytes 32..40):
    //   32..40: exit (opcode 0x95)
    let mut text = vec![0u8; 40];
    text[0] = 0x18;
    text[1] = 0x11; // dst=r1, src=1 (BPF_PSEUDO_MAP_FD)
    text[16] = 0x85;
    text[17] = 0x10; // src=1 (BPF_PSEUDO_CALL)
    text[20..24].copy_from_slice(&1i32.to_le_bytes()); // target = 16 + 8 + 8*1 = 32
    text[24] = 0x95;
    text[32] = 0x95;

    let mir_obj = MirObject {
        target: Target::Bpf,
        entry: "xdp_prog".to_owned(),
        bpf: Some(BPFProgram {
            section: "xdp".to_owned(),
            license: "Dual MIT/GPL".to_owned(),
            maps: vec![
                BPFMap {
                    name: "counters".to_owned(),
                    map_type: 1, // BPF_MAP_TYPE_HASH
                    key_size: 4,
                    value_size: 8,
                    max_entries: 1024,
                },
                BPFMap {
                    name: "events".to_owned(),
                    map_type: BPF_MAP_TYPE_RINGBUF,
                    key_size: 0,
                    value_size: 0,
                    max_entries: 4096,
                },
            ],
        }),
        text,
        funcs: vec![
            FuncMap { name: "xdp_prog".to_owned(), offset: 0, size: 32 },
            FuncMap { name: "helper_fn".to_owned(), offset: 32, size: 8 },
        ],
        relocs: vec![Reloc {
            offset: 0,
            kind: RelocKind::Bpf64,
            symbol: "counters".to_owned(),
            addend: 0,
        }],
        debug: DebugInfo {
            lines: vec![
                LineEntry { offset: 0, span: 1, scope: 0 },
                LineEntry { offset: 16, span: 2, scope: 0 },
                LineEntry { offset: 32, span: 3, scope: 0 },
            ],
            spans: Vec::new(),
            funcs: vec![
                FuncDebug { name: "xdp_prog".to_owned(), span: 1, ..Default::default() },
                FuncDebug { name: "helper_fn".to_owned(), span: 3, ..Default::default() },
            ],
        },
        ..MirObject::default()
    };

    let dbg = DebugUnit {
        producer: "hic 2.0.0".to_owned(),
        comp_dir: "/workspace".to_owned(),
        files: vec!["prog.hi".to_owned()],
        positions: vec![
            SourcePosition { file: 0, line: 1, col: 1 },
            SourcePosition { file: 0, line: 2, col: 5 },
            SourcePosition { file: 0, line: 10, col: 1 },
        ],
    };

    let bpf_elf = emit_bpf_object(&mir_obj, &manifest, Some(&dbg)).expect("emit eBPF object");
    let parsed = ElfFile64::<LittleEndian>::parse(bpf_elf.as_slice()).unwrap();
    assert_eq!(parsed.elf_header().e_machine.get(LittleEndian), elf::EM_BPF);
    assert_eq!(parsed.elf_header().e_type.get(LittleEndian), elf::ET_REL);

    // Check sections.
    let xdp_sec = parsed.section_by_name("xdp").expect("xdp section");
    let xdp_bytes = xdp_sec.data().unwrap();
    // Cross-section call immediate at offset 16+4 must be patched to -1 (0xffff_ffff).
    assert_eq!(&xdp_bytes[20..24], &0xffff_ffffu32.to_le_bytes());

    assert!(parsed.section_by_name(".text").is_some());
    assert!(parsed.section_by_name(".relxdp").is_some());
    assert_eq!(parsed.section_by_name(".maps").unwrap().data().unwrap().len(), 48);
    assert_eq!(
        parsed.section_by_name("license").unwrap().data().unwrap(),
        b"Dual MIT/GPL\0"
    );

    // Verify `.BTF` and `.BTF.ext` headers and magic 0xeb9f.
    let btf = parsed.section_by_name(".BTF").unwrap().data().unwrap();
    assert_eq!(u16::from_le_bytes([btf[0], btf[1]]), BTF_MAGIC);
    assert_eq!(btf[2], 1); // BTF version 1
    let btf_ext = parsed.section_by_name(".BTF.ext").unwrap().data().unwrap();
    assert_eq!(u16::from_le_bytes([btf_ext[0], btf_ext[1]]), BTF_MAGIC);
    let func_info_len = u32::from_le_bytes(btf_ext[12..16].try_into().unwrap());
    let line_info_len = u32::from_le_bytes(btf_ext[20..24].try_into().unwrap());
    assert!(func_info_len > 8, "BTF.ext must carry func_info records");
    assert!(line_info_len > 16, "BTF.ext must carry line_info records");

    // Manifest extraction must succeed on eBPF object.
    let extracted = extract_manifest(&bpf_elf).expect("extract eBPF manifest");
    assert_eq!(extracted.raw, manifest);
}
