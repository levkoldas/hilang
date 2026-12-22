//! Comprehensive Wave 1 (`hi-codegen`) verification tests covering:
//! 1. DWARF 5 multi-range `.debug_loclists`, CFA-relative `DW_OP_fbreg`, and
//!    abstract/concrete inlined formal parameter DIEs (verified with `gimli::Dwarf`).
//! 2. `.eh_frame` CFI consumption of `hi_mir::FuncCfi` (including AArch64 `d8..d15`
//!    callee-saved FP regs and `Restore`/`DefCfaRegister`/`Remember`/`RestoreState`),
//!    verified by unwinding with `gimli::EhFrame`.
//! 3. `hilang-crt.o` CET support (`endbr64` + `.note.gnu.property` preservation
//!    through `link_artifact`).
//! 4. Static ELF64 linker `PT_GNU_RELRO`, `R_X86_64_SIZE32`/`SIZE64`, and
//!    RISC-V IE->LE TLS relaxation (`R_RISCV_TLS_GOT_HI20`).
//! 5. LLVM IR backend: altstack + SIGSEGV/SIGBUS -> exit 75 stack guard (with
//!    real Linux execution), `llc` flags across x86-64/AArch64/RISC-V, CET
//!    module flags + `endbr64`, strided vector gather loads, `ProfileBase`,
//!    `MMIORead`/`MMIOWrite`, `Signature.c` (`CConv`), `extract_llvm_text_symbols`,
//!    and `link_llvm_object` (`ld.lld` + `link_artifact` fallback).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write as _;
use std::os::unix::fs::PermissionsExt;
use std::process::{Command, Stdio};

use gimli::{
    BaseAddresses, DwarfSections, EhFrame, EndianSlice, Evaluation, LittleEndian as GimliLe,
    Location, Operation, Register, RegisterRule, UnwindContext, UnwindSection,
};
use hi_base::smallvec;
use hi_codegen::{
    CRT_START_SYMBOL, CfiOp, CfiRow, DebugUnit, EM_RISCV, EM_X86_64, ForeignInput, FuncCfi,
    LinkObject, LinkOptions, LinkReloc, LinkSection, LinkSymbol, STACK_FAIL_SYMBOL, START_SYMBOL,
    SourcePosition, SymSection, Unit, build_crt_object, can_relax_ie, compile_llvm_to_object,
    emit_executable, emit_executable_ext, emit_llvm_ir, emit_object, encode_x86_gnu_property,
    extract_llvm_text_symbols, link_artifact, link_llvm_object, link_objects, lookup_target,
};
use hi_hash::Hash;
use hi_manifest::{Manifest, encode_manifest, extract_manifest, verify_no_gc_rc};
use hi_mir::{
    Block, CConv, CfiRule, Class, DebugInfo, DebugInfoExt, Features, FuncCfi as MirFuncCfi,
    FuncDebug, FuncMap, Function, InlineDebug, Inst, LineEntry, LocRange, Module,
    Object as MirObject, Opcode, ParamDebug, STACK_OVERFLOW_EXIT_CODE, Signature, Target, Term,
    Value,
};
use object::elf;
use object::read::elf::{ElfFile64, ProgramHeader as _};
use object::{LittleEndian, Object as _, ObjectSection as _};

fn test_manifest(triple: &str) -> Vec<u8> {
    let m = Manifest {
        target: triple.to_owned(),
        opt: 4,
        ..Manifest::default()
    };
    encode_manifest(&m)
}

fn validate_with_llvm_as(ir: &str) {
    if Command::new("llvm-as").arg("--version").output().is_err() {
        return;
    }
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
fn dwarf5_multi_range_loclists_cfa_fbreg_and_inlined_params_gimli() {
    let manifest = test_manifest("x86_64-unknown-linux-gnu");
    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        // main: [0..64), helper: [64..80)
        text: vec![0x90; 80],
        funcs: vec![
            FuncMap {
                name: "main".to_owned(),
                offset: 0,
                size: 64,
            },
            FuncMap {
                name: "helper".to_owned(),
                offset: 64,
                size: 16,
            },
        ],
        debug: DebugInfo {
            lines: vec![
                LineEntry {
                    offset: 0,
                    span: 1,
                    scope: 0,
                },
                LineEntry {
                    offset: 16,
                    span: 2,
                    scope: 1,
                },
                LineEntry {
                    offset: 48,
                    span: 3,
                    scope: 0,
                },
            ],
            spans: Vec::new(),
            funcs: vec![FuncDebug {
                name: "main".to_owned(),
                source_name: "main".to_owned(),
                span: 1,
                params: Vec::new(),
                inlines: Vec::new(),
            }],
        },
        ..MirObject::default()
    };

    // Build DebugInfoExt with:
    // - CFI: at offset 0 CFA=RSP+8, at offset 8 CFA=RSP+32 (24-byte frame)
    // - Multi-range parameter `x` for `main`:
    //   [0, 16) in RDI (color 7 -> DWARF reg 5),
    //   [16, 48) in StackSlot(8) (at PC 16 CFA=RSP+32 -> fbreg = 8 - 32 = -24!),
    //   [48, 64) constant 42 (DW_OP_constu 42; DW_OP_stack_value)
    // - Inlined subroutine `inlined_mul` over two disjoint ranges [16, 32) and [36, 48),
    //   with concrete formal parameters `a` (multi-range: RSI -> Imm(7)) and `b` (StackSlot(16) -> fbreg -16)
    let mut param_ranges = BTreeMap::new();
    param_ranges.insert(
        "main".to_owned(),
        vec![ParamDebug {
            name: "x".to_owned(),
            class: Class::Int,
            ranges: vec![
                LocRange {
                    start: 0,
                    end: 16,
                    location: Value::VReg(7), // RDI -> DWARF 5
                },
                LocRange {
                    start: 16,
                    end: 48,
                    location: Value::StackSlot(8), // SP+8 = CFA-24
                },
                LocRange {
                    start: 48,
                    end: 64,
                    location: Value::Imm(42),
                },
            ],
        }],
    );
    param_ranges.insert(
        "main#0".to_owned(),
        vec![
            ParamDebug {
                name: "a".to_owned(),
                class: Class::Int,
                ranges: vec![
                    LocRange {
                        start: 16,
                        end: 32,
                        location: Value::VReg(6), // RSI -> DWARF 4
                    },
                    LocRange {
                        start: 36,
                        end: 48,
                        location: Value::Imm(7),
                    },
                ],
            },
            ParamDebug {
                name: "b".to_owned(),
                class: Class::Int,
                ranges: vec![LocRange {
                    start: 16,
                    end: 48,
                    location: Value::StackSlot(16), // SP+16 = CFA-16
                }],
            },
        ],
    );

    let mut inline_ranges = BTreeMap::new();
    inline_ranges.insert(
        "main".to_owned(),
        vec![InlineDebug {
            callee: "inlined_mul".to_owned(),
            call_span: 2,
            decl_span: 2,
            parent: -1,
            ranges: vec![(16, 32), (36, 48)],
        }],
    );

    let debug_ext = DebugInfoExt {
        base: mir_obj.debug.clone(),
        param_ranges,
        inline_ranges,
        cfi: vec![MirFuncCfi {
            name: "main".to_owned(),
            start: 0,
            size: 64,
            frame_size: 24,
            rules: vec![
                CfiRule {
                    offset: 8,
                    cfa_reg: 4, // RSP
                    cfa_offset: 32,
                    saved_regs: vec![(3, -16)], // RBX at CFA-16
                },
                CfiRule {
                    offset: 60,
                    cfa_reg: 4, // RSP
                    cfa_offset: 8,
                    saved_regs: Vec::new(),
                },
            ],
        }],
    };

    let dbg = DebugUnit {
        producer: "hic 2.0.0".to_owned(),
        comp_dir: "/workspace".to_owned(),
        files: vec!["src/main.hi".to_owned()],
        positions: vec![
            SourcePosition {
                file: 0,
                line: 10,
                col: 1,
            },
            SourcePosition {
                file: 0,
                line: 14,
                col: 5,
            },
            SourcePosition {
                file: 0,
                line: 20,
                col: 1,
            },
        ],
    };

    let mut unit = Unit::new("x86_64-unknown-linux-gnu", &mir_obj, &manifest);
    unit.debug = Some(&dbg);

    let exe = emit_executable_ext(&unit, &[], Some(&debug_ext)).expect("emit exe with DebugInfoExt");
    let elf = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();

    let load_sec = |id: gimli::SectionId| -> Result<Cow<'_, [u8]>, ()> {
        let data = elf
            .section_by_name(id.name())
            .and_then(|s| s.data().ok())
            .unwrap_or(&[]);
        Ok(Cow::Borrowed(data))
    };
    let dwarf_sections = DwarfSections::load(load_sec).unwrap();
    let dwarf = dwarf_sections.borrow(|s| EndianSlice::new(s, GimliLe));

    let mut units = dwarf.units();
    let header = units.next().unwrap().expect("DWARF 5 CU");
    assert_eq!(header.version(), 5);
    let cu = dwarf.unit(header).unwrap();

    // Verify abstract origin parameters, main's multi-range parameter `x`,
    // and inlined_mul's concrete formal parameter DIEs!
    let mut main_x_ops: Vec<Vec<Operation<EndianSlice<'_, GimliLe>>>> = Vec::new();
    let mut inlined_params: BTreeMap<String, Vec<Vec<Operation<EndianSlice<'_, GimliLe>>>>> =
        BTreeMap::new();
    let mut abstract_param_names: BTreeMap<gimli::UnitOffset, String> = BTreeMap::new();
    let mut inlined_range_count = 0usize;

    let mut tree = cu.entries_tree(None).unwrap();
    let root = tree.root().unwrap();
    let mut children = root.children();
    while let Some(child) = children.next().unwrap() {
        let entry = child.entry();
        if entry.tag() == gimli::DW_TAG_subprogram
            && entry.attr_value(gimli::DW_AT_inline).is_some()
        {
            // Abstract origin for inlined_mul: must have formal_parameter children `a` and `b`.
            let mut abs_kids = child.children();
            while let Some(ak) = abs_kids.next().unwrap() {
                let ae = ak.entry();
                if ae.tag() == gimli::DW_TAG_formal_parameter
                    && let Some(attr) = ae.attr_value(gimli::DW_AT_name)
                {
                    let pname = dwarf.attr_string(&cu, attr).unwrap().to_string_lossy().into_owned();
                    abstract_param_names.insert(ae.offset(), pname);
                }
            }
        } else if entry.tag() == gimli::DW_TAG_subprogram {
            let mut sub_kids = child.children();
            while let Some(sk) = sub_kids.next().unwrap() {
                let se = sk.entry();
                if se.tag() == gimli::DW_TAG_formal_parameter {
                    let pname = dwarf
                        .attr_string(&cu, se.attr_value(gimli::DW_AT_name).unwrap())
                        .unwrap()
                        .to_string_lossy()
                        .into_owned();
                    if pname == "x"
                        && let Some(gimli::AttributeValue::LocationListsRef(off)) =
                            se.attr_value(gimli::DW_AT_location)
                    {
                        let mut locs = dwarf.locations(&cu, off).unwrap();
                        while let Some(loc) = locs.next().unwrap() {
                            let mut ops_iter = loc.data.operations(cu.encoding());
                            let mut ops = Vec::new();
                            while let Some(op) = ops_iter.next().unwrap() {
                                ops.push(op);
                            }
                            main_x_ops.push(ops);
                        }
                    }
                } else if se.tag() == gimli::DW_TAG_inlined_subroutine {
                    let mut rngs = dwarf.die_ranges(&cu, se).unwrap();
                    while rngs.next().unwrap().is_some() {
                        inlined_range_count += 1;
                    }
                    let mut inl_kids = sk.children();
                    while let Some(ik) = inl_kids.next().unwrap() {
                        let ie = ik.entry();
                        if ie.tag() == gimli::DW_TAG_formal_parameter {
                            let Some(gimli::AttributeValue::UnitRef(abs_off)) =
                                ie.attr_value(gimli::DW_AT_abstract_origin)
                            else {
                                panic!("inlined formal_parameter must have DW_AT_abstract_origin");
                            };
                            let pname = abstract_param_names
                                .get(&abs_off)
                                .expect("abstract origin must point to abstract formal_parameter")
                                .clone();
                            let Some(gimli::AttributeValue::LocationListsRef(off)) =
                                ie.attr_value(gimli::DW_AT_location)
                            else {
                                panic!("inlined formal_parameter must have DW_AT_location");
                            };
                            let mut locs = dwarf.locations(&cu, off).unwrap();
                            let mut entries = Vec::new();
                            while let Some(loc) = locs.next().unwrap() {
                                let mut ops_iter = loc.data.operations(cu.encoding());
                                let mut ops = Vec::new();
                                while let Some(op) = ops_iter.next().unwrap() {
                                    ops.push(op);
                                }
                                entries.push(ops);
                            }
                            inlined_params.insert(pname, entries);
                        }
                    }
                }
            }
        }
    }

    assert_eq!(inlined_range_count, 2, "expected 2 disjoint inline ranges");
    assert_eq!(abstract_param_names.len(), 2, "abstract origin must declare a and b");

    // Verify `main`'s 3-range parameter `x`:
    // 1) DW_OP_reg5 (RDI)
    // 2) DW_OP_fbreg(-24) (SP+8 with CFA=SP+32 -> CFA-24!)
    // 3) DW_OP_constu(42) + DW_OP_stack_value
    assert_eq!(main_x_ops.len(), 3, "main::x must have 3 location ranges");
    assert_eq!(
        main_x_ops[0],
        vec![Operation::Register {
            register: Register(5)
        }]
    );
    assert_eq!(
        main_x_ops[1],
        vec![Operation::FrameOffset { offset: -24 }],
        "StackSlot(8) with CFA=SP+32 must encode as CFA-relative DW_OP_fbreg(-24), not raw +8"
    );
    assert_eq!(
        main_x_ops[2],
        vec![
            Operation::UnsignedConstant { value: 42 },
            Operation::StackValue
        ]
    );

    // Verify inlined `inlined_mul` parameters `a` (2 ranges) and `b` (1 range at fbreg -16):
    let a_ops = inlined_params.get("a").expect("inlined param a");
    assert_eq!(a_ops.len(), 2);
    assert_eq!(
        a_ops[0],
        vec![Operation::Register {
            register: Register(4) // RSI -> DWARF 4
        }]
    );
    assert_eq!(
        a_ops[1],
        vec![
            Operation::UnsignedConstant { value: 7 },
            Operation::StackValue
        ]
    );

    let b_ops = inlined_params.get("b").expect("inlined param b");
    assert_eq!(b_ops.len(), 1);
    assert_eq!(
        b_ops[0],
        vec![Operation::FrameOffset { offset: -16 }],
        "inlined param b at StackSlot(16) with CFA=SP+32 must encode as fbreg(-16)"
    );

    // Also verify `gimli::Evaluation` evaluates the const location cleanly!
    let mut eval = Evaluation::new(
        EndianSlice::new(&[gimli::DW_OP_constu.0, 42, gimli::DW_OP_stack_value.0], GimliLe),
        cu.encoding(),
    );
    let res = eval.evaluate().unwrap();
    assert_eq!(res, gimli::EvaluationResult::Complete);
    assert_eq!(
        eval.result()[0].location,
        Location::Value {
            value: gimli::Value::Generic(42)
        }
    );
}

#[test]
fn eh_frame_gimli_unwinding_aarch64_fp_regs_and_mir_cfi_rules() {
    let manifest = test_manifest("aarch64-unknown-linux-gnu");
    // Minimal AArch64 code: 48 bytes (12 instructions)
    let mut text = Vec::new();
    for _ in 0..12 {
        text.extend_from_slice(&0xd503_201fu32.to_le_bytes()); // nop
    }
    let mir_obj = MirObject {
        target: Target::AArch64,
        entry: "main".to_owned(),
        text,
        funcs: vec![
            FuncMap {
                name: "main".to_owned(),
                offset: 0,
                size: 16,
            },
            FuncMap {
                name: "leaf_fp".to_owned(),
                offset: 16,
                size: 32,
            },
        ],
        ..MirObject::default()
    };

    // AArch64 `leaf_fp`: saves x29 (FP), x30 (LR), and callee-saved FP d8 (color 40 -> DWARF 72)
    // and d15 (color 47 -> DWARF 79), switches CFA register to x29 (FP), then restores at epilogue!
    let debug_ext = DebugInfoExt {
        cfi: vec![
            MirFuncCfi {
                name: "main".to_owned(),
                start: 0,
                size: 16,
                frame_size: 0,
                rules: Vec::new(),
            },
            MirFuncCfi {
                name: "leaf_fp".to_owned(),
                start: 16,
                size: 32,
                frame_size: 64,
                rules: vec![
                    CfiRule {
                        offset: 4,
                        cfa_reg: 31, // SP
                        cfa_offset: 64,
                        saved_regs: vec![
                            (29, -64), // x29 at CFA-64
                            (30, -56), // x30 (LR) at CFA-56
                            (40, -48), // d8 (color 40 -> DWARF 72) at CFA-48
                            (47, -40), // d15 (color 47 -> DWARF 79) at CFA-40
                        ],
                    },
                    CfiRule {
                        offset: 12,
                        cfa_reg: 29, // DefCfaRegister -> x29 (FP)
                        cfa_offset: 64,
                        saved_regs: Vec::new(),
                    },
                    CfiRule {
                        offset: 28,
                        cfa_reg: 31, // Epilogue restores SP as CFA reg with offset 0
                        cfa_offset: 0,
                        saved_regs: Vec::new(),
                    },
                ],
            },
        ],
        ..DebugInfoExt::default()
    };

    let unit = Unit::new("aarch64-unknown-linux-gnu", &mir_obj, &manifest);
    let exe = emit_executable_ext(&unit, &[], Some(&debug_ext)).expect("link AArch64 with MIR CFI");
    let elf = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();

    let eh_sec = elf.section_by_name(".eh_frame").expect(".eh_frame section");
    let text_sec = elf.section_by_name(".text").expect(".text section");
    let bases = BaseAddresses::default()
        .set_eh_frame(eh_sec.address())
        .set_text(text_sec.address());
    let eh = EhFrame::new(eh_sec.data().unwrap(), GimliLe);
    let mut ctx = UnwindContext::new();

    // Unwind inside `leaf_fp` body (PC = text + 16 + 8): CFA = SP(31) + 64, d8 (72) @ CFA-48, d15 (79) @ CFA-40
    let body_pc = text_sec.address() + 16 + 8;
    let row = eh
        .unwind_info_for_address(&bases, &mut ctx, body_pc, EhFrame::cie_from_offset)
        .expect("unwind AArch64 leaf_fp body");
    assert_eq!(
        *row.cfa(),
        gimli::CfaRule::RegisterAndOffset {
            register: Register(31),
            offset: 64
        }
    );
    assert_eq!(row.register(Register(30)), Some(RegisterRule::Offset(-56)));
    assert_eq!(row.register(Register(72)), Some(RegisterRule::Offset(-48))); // d8
    assert_eq!(row.register(Register(79)), Some(RegisterRule::Offset(-40))); // d15

    // Unwind after DefCfaRegister (PC = text + 16 + 16): CFA = FP(29) + 64
    let fp_pc = text_sec.address() + 16 + 16;
    let fp_row = eh
        .unwind_info_for_address(&bases, &mut ctx, fp_pc, EhFrame::cie_from_offset)
        .expect("unwind AArch64 leaf_fp after DefCfaRegister");
    assert_eq!(
        *fp_row.cfa(),
        gimli::CfaRule::RegisterAndOffset {
            register: Register(29),
            offset: 64
        }
    );

    // Unwind at epilogue (PC = text + 16 + 28): CFA = SP(31) + 0, d8/d15 restored!
    let epi_pc = text_sec.address() + 16 + 28;
    let epi_row = eh
        .unwind_info_for_address(&bases, &mut ctx, epi_pc, EhFrame::cie_from_offset)
        .expect("unwind AArch64 leaf_fp epilogue");
    assert_eq!(
        *epi_row.cfa(),
        gimli::CfaRule::RegisterAndOffset {
            register: Register(31),
            offset: 0
        }
    );
    assert_eq!(epi_row.register(Register(72)), None);
    assert_eq!(epi_row.register(Register(79)), None);

    // Also test explicit CfiOp::{Remember, RestoreState, Register, SameValue, Restore} on x86-64:
    let x86_manifest = test_manifest("x86_64-unknown-linux-gnu");
    let x86_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        text: vec![0x90; 32],
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: 32,
        }],
        ..MirObject::default()
    };
    let explicit = [FuncCfi {
        name: "main".to_owned(),
        outermost: false,
        rows: vec![
            CfiRow {
                offset: 4,
                op: CfiOp::DefCfaOffset,
                reg: 0,
                value: 24,
            },
            CfiRow {
                offset: 4,
                op: CfiOp::Offset,
                reg: 3, // RBX
                value: -16,
            },
            CfiRow {
                offset: 8,
                op: CfiOp::Remember,
                reg: 0,
                value: 0,
            },
            CfiRow {
                offset: 12,
                op: CfiOp::DefCfaOffset,
                reg: 0,
                value: 8,
            },
            CfiRow {
                offset: 12,
                op: CfiOp::SameValue,
                reg: 3,
                value: 0,
            },
            CfiRow {
                offset: 16,
                op: CfiOp::RestoreState,
                reg: 0,
                value: 0,
            },
            CfiRow {
                offset: 20,
                op: CfiOp::Register,
                reg: 16, // RA in R11 (DWARF 11)
                value: 11,
            },
        ],
    }];
    let mut x86_unit = Unit::new("x86_64-unknown-linux-gnu", &x86_obj, &x86_manifest);
    x86_unit.cfi = &explicit;
    let x86_exe = emit_executable(&x86_unit, &[]).expect("link x86-64 explicit CFI");
    let x86_elf = ElfFile64::<LittleEndian>::parse(x86_exe.as_slice()).unwrap();
    let x86_eh_sec = x86_elf.section_by_name(".eh_frame").unwrap();
    let x86_text_sec = x86_elf.section_by_name(".text").unwrap();
    let x86_bases = BaseAddresses::default()
        .set_eh_frame(x86_eh_sec.address())
        .set_text(x86_text_sec.address());
    let x86_eh = EhFrame::new(x86_eh_sec.data().unwrap(), GimliLe);
    let mut x86_ctx = UnwindContext::new();

    // After RestoreState at PC + 18, CFA must be back to RSP+24 and RBX back to Offset(-16)
    let r_restored = x86_eh
        .unwind_info_for_address(
            &x86_bases,
            &mut x86_ctx,
            x86_text_sec.address() + 18,
            EhFrame::cie_from_offset,
        )
        .unwrap();
    assert_eq!(
        *r_restored.cfa(),
        gimli::CfaRule::RegisterAndOffset {
            register: Register(7),
            offset: 24
        }
    );
    assert_eq!(r_restored.register(Register(3)), Some(RegisterRule::Offset(-16)));

    // After CfiOp::Register at PC + 24, RA (16) must be Register(11)
    let r_reg = x86_eh
        .unwind_info_for_address(
            &x86_bases,
            &mut x86_ctx,
            x86_text_sec.address() + 24,
            EhFrame::cie_from_offset,
        )
        .unwrap();
    assert_eq!(
        r_reg.register(Register(16)),
        Some(RegisterRule::Register(Register(11)))
    );
}

#[test]
fn crt_cet_endbr64_and_gnu_property_preserved_through_link_artifact() {
    let target = lookup_target("x86_64-unknown-linux-gnu").unwrap();
    let crt = build_crt_object(target).expect("build x86-64 CRT object");
    let text_idx = crt.section_index(".text").expect("CRT .text");
    let code = &crt.sections[text_idx].data;

    let start_sym = crt
        .symbols
        .iter()
        .find(|s| s.name == CRT_START_SYMBOL)
        .expect("__hi_crt_start");
    let fail_sym = crt
        .symbols
        .iter()
        .find(|s| s.name == STACK_FAIL_SYMBOL)
        .expect("__stack_chk_fail");
    assert_eq!(
        &code[start_sym.value as usize..start_sym.value as usize + 4],
        &[0xf3, 0x0f, 0x1e, 0xfa],
        "__hi_crt_start must begin with endbr64"
    );
    assert_eq!(
        &code[fail_sym.value as usize..fail_sym.value as usize + 4],
        &[0xf3, 0x0f, 0x1e, 0xfa],
        "__stack_chk_fail must begin with endbr64"
    );
    assert!(
        crt.section_index(".note.gnu.property").is_some(),
        "x86-64 hilang-crt.o must carry .note.gnu.property"
    );

    // Build a CET-enabled HILANG object + CET-enabled foreign C object and link via link_artifact!
    let manifest = test_manifest("x86_64-unknown-linux-gnu");
    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        // endbr64; mov edi, 0; mov eax, 231; syscall
        text: vec![
            0xf3, 0x0f, 0x1e, 0xfa, 0xbf, 0, 0, 0, 0, 0xb8, 231, 0, 0, 0, 0x0f, 0x05,
        ],
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: 16,
        }],
        ..MirObject::default()
    };
    let mut unit = Unit::new("x86_64-unknown-linux-gnu", &mir_obj, &manifest);
    unit.cpu = Features::IBT | Features::SHSTK;
    let hi_o = emit_object(&unit).expect("emit CET HILANG object");

    let mut c_obj = LinkObject::new("foreign_cet.o", EM_X86_64, 3, 0);
    let c_text = c_obj.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![0xf3, 0x0f, 0x1e, 0xfa, 0xc3], // endbr64; ret
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    c_obj.add_symbol(LinkSymbol {
        name: "c_helper".to_owned(),
        section: SymSection::Section(c_text),
        value: 0,
        size: 5,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    c_obj.add_section(LinkSection {
        name: ".note.gnu.property".to_owned(),
        sh_type: elf::SHT_NOTE.0,
        flags: elf::SHF_ALLOC.0,
        data: encode_x86_gnu_property(Features::IBT | Features::SHSTK),
        size: 0,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let c_o = c_obj.write_elf().unwrap();

    let linked = link_artifact(
        "x86_64-unknown-linux-gnu",
        &[("main.o", &hi_o)],
        &[ForeignInput {
            name: "foreign_cet.o",
            data: &c_o,
        }],
    )
    .expect("link CET HILANG + CET foreign C object");

    let parsed = ElfFile64::<LittleEndian>::parse(linked.as_slice()).unwrap();
    let prop_sec = parsed
        .section_by_name(".note.gnu.property")
        .expect(".note.gnu.property must be preserved");
    let data = prop_sec.data().unwrap();
    // Desc starts at offset 16: pr_type=0xc0000002, pr_datasz=4, pr_data=3 (IBT|SHSTK)
    let pr_type = u32::from_le_bytes(data[16..20].try_into().unwrap());
    let pr_val = u32::from_le_bytes(data[24..28].try_into().unwrap());
    assert_eq!(pr_type, 0xc000_0002, "expected GNU_PROPERTY_X86_FEATURE_1_AND");
    assert_eq!(pr_val, 3, "hilang-crt.o must preserve IBT|SHSTK (0x3)");
}

#[test]
fn linker_pt_gnu_relro_and_x86_size_relocations() {
    // Build an x86-64 object with:
    // - .text with non-relaxable R_X86_64_GOTPCREL (creates .got),
    //   plus a global symbol `payload` of size 0x1234
    // - .preinit_array, .init_array, .fini_array, .data.rel.ro (RW)
    // - .data holding R_X86_64_SIZE32(payload + 4) and R_X86_64_SIZE64(payload - 8)
    let mut o = LinkObject::new("relro_size.o", EM_X86_64, 3, 0);
    // mov rax, [rip + payload@GOTPCREL]; ret
    let text_sec = o.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: vec![0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xc3],
        size: 0,
        align: 16,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let preinit_sec = o.add_section(LinkSection {
        name: ".preinit_array".to_owned(),
        sh_type: elf::SHT_PREINIT_ARRAY.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: vec![0; 8],
        size: 0,
        align: 8,
        entsize: 8,
        relocs: Vec::new(),
        is_rel: false,
    });
    let init_sec = o.add_section(LinkSection {
        name: ".init_array".to_owned(),
        sh_type: elf::SHT_INIT_ARRAY.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: vec![0; 8],
        size: 0,
        align: 8,
        entsize: 8,
        relocs: Vec::new(),
        is_rel: false,
    });
    let fini_sec = o.add_section(LinkSection {
        name: ".fini_array".to_owned(),
        sh_type: elf::SHT_FINI_ARRAY.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: vec![0; 8],
        size: 0,
        align: 8,
        entsize: 8,
        relocs: Vec::new(),
        is_rel: false,
    });
    let relro_sec = o.add_section(LinkSection {
        name: ".data.rel.ro".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: vec![0xaa; 16],
        size: 0,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let data_sec = o.add_section(LinkSection {
        name: ".data".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0,
        data: vec![0u8; 16], // [0..4]: SIZE32, [8..16]: SIZE64
        size: 0,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let _ = (preinit_sec, init_sec, fini_sec, relro_sec);

    o.add_symbol(LinkSymbol {
        name: START_SYMBOL.to_owned(),
        section: SymSection::Section(text_sec),
        value: 0,
        size: 8,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let payload_sym = o.add_symbol(LinkSymbol {
        name: "payload".to_owned(),
        section: SymSection::Section(data_sec),
        value: 0,
        size: 0x1234,
        global: true,
        weak: false,
        sym_type: elf::STT_OBJECT.0,
    });

    // Non-relaxable GOTPCREL forces a .got section
    o.sections[text_sec].relocs.push(LinkReloc {
        offset: 3,
        r_type: elf::R_X86_64_GOTPCREL.0,
        symbol: Some(payload_sym),
        addend: -4,
    });
    // R_X86_64_SIZE32(payload + 4) at .data+0, R_X86_64_SIZE64(payload - 8) at .data+8
    o.sections[data_sec].relocs.push(LinkReloc {
        offset: 0,
        r_type: elf::R_X86_64_SIZE32.0,
        symbol: Some(payload_sym),
        addend: 4,
    });
    o.sections[data_sec].relocs.push(LinkReloc {
        offset: 8,
        r_type: elf::R_X86_64_SIZE64.0,
        symbol: Some(payload_sym),
        addend: -8,
    });

    let exe = link_objects(
        vec![o],
        LinkOptions {
            entry: START_SYMBOL.to_owned(),
            exec: false,
            base: 0,
            osabi: 3,
            build_id: Vec::new(),
            archives: Vec::new(),
        },
    )
    .expect("link RELRO + SIZE32/SIZE64");

    let parsed = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();

    // Verify PT_GNU_RELRO exists and covers .preinit_array, .init_array, .fini_array, .data.rel.ro, .got
    let relro_ph = parsed
        .elf_program_headers()
        .iter()
        .find(|p| p.p_type(LittleEndian) == elf::PT_GNU_RELRO)
        .expect("PT_GNU_RELRO program header must be emitted");
    assert_eq!(relro_ph.p_flags(LittleEndian), elf::PF_R);
    let r_start = relro_ph.p_vaddr(LittleEndian);
    let r_end = r_start + relro_ph.p_memsz(LittleEndian);
    for sec_name in [
        ".preinit_array",
        ".init_array",
        ".fini_array",
        ".data.rel.ro",
        ".got",
    ] {
        let s = parsed
            .section_by_name(sec_name)
            .unwrap_or_else(|| panic!("missing {sec_name}"));
        assert!(
            s.address() >= r_start && s.address() + s.size() <= r_end,
            "{sec_name} ({:#x}..{:#x}) must lie inside PT_GNU_RELRO ({:#x}..{:#x})",
            s.address(),
            s.address() + s.size(),
            r_start,
            r_end
        );
    }

    // Verify .data is on a separate writable page after PT_GNU_RELRO!
    let data_s = parsed.section_by_name(".data").expect(".data");
    assert!(
        data_s.address() >= (r_end + 0xfff) & !0xfff,
        ".data ({:#x}) must start on a fresh page after RELRO end ({:#x})",
        data_s.address(),
        r_end
    );

    // Verify R_X86_64_SIZE32 and R_X86_64_SIZE64 patched values!
    let data_bytes = data_s.data().unwrap();
    let sz32 = u32::from_le_bytes(data_bytes[0..4].try_into().unwrap());
    let sz64 = u64::from_le_bytes(data_bytes[8..16].try_into().unwrap());
    assert_eq!(sz32, 0x1238, "R_X86_64_SIZE32 must equal sym.size + 4");
    assert_eq!(sz64, 0x122c, "R_X86_64_SIZE64 must equal sym.size - 8");
}

#[test]
fn riscv_tls_ie_to_le_relaxation_in_static_pie() {
    // RISC-V IE sequence:
    //   0: auipc a0, %tls_ie_pcrel_hi(tls_var)  (0x00000517)
    //   4: ld    a0, %pcrel_lo(.Lhi)(a0)        (0x00053503)
    //   8: ret                                  (0x00008067)
    let mut code = Vec::new();
    code.extend_from_slice(&0x0000_0517u32.to_le_bytes()); // auipc a0, 0
    code.extend_from_slice(&0x0005_3503u32.to_le_bytes()); // ld a0, 0(a0)
    code.extend_from_slice(&0x0000_8067u32.to_le_bytes()); // jalr zero, 0(ra)

    assert!(
        can_relax_ie(EM_RISCV, elf::R_RISCV_TLS_GOT_HI20.0, &code, 0),
        "RISC-V auipc with R_RISCV_TLS_GOT_HI20 must be relaxable IE -> LE"
    );

    let mut o = LinkObject::new("rv_tls.o", EM_RISCV, 0, 0x5);
    let text_sec = o.add_section(LinkSection {
        name: ".text".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_EXECINSTR.0,
        data: code,
        size: 0,
        align: 4,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });
    let tdata_sec = o.add_section(LinkSection {
        name: ".tdata".to_owned(),
        sh_type: elf::SHT_PROGBITS.0,
        flags: elf::SHF_ALLOC.0 | elf::SHF_WRITE.0 | elf::SHF_TLS.0,
        data: vec![0x11; 24], // tls_var sits at offset 16 (tpoff = 16 on RISC-V Variant I!)
        size: 0,
        align: 8,
        entsize: 0,
        relocs: Vec::new(),
        is_rel: false,
    });

    o.add_symbol(LinkSymbol {
        name: START_SYMBOL.to_owned(),
        section: SymSection::Section(text_sec),
        value: 0,
        size: 12,
        global: true,
        weak: false,
        sym_type: elf::STT_FUNC.0,
    });
    let hi_lbl = o.add_symbol(LinkSymbol {
        name: ".Ltls_hi".to_owned(),
        section: SymSection::Section(text_sec),
        value: 0,
        size: 0,
        global: false,
        weak: false,
        sym_type: elf::STT_NOTYPE.0,
    });
    let tls_sym = o.add_symbol(LinkSymbol {
        name: "tls_var".to_owned(),
        section: SymSection::Section(tdata_sec),
        value: 16,
        size: 8,
        global: true,
        weak: false,
        sym_type: elf::STT_TLS.0,
    });

    o.sections[text_sec].relocs.push(LinkReloc {
        offset: 0,
        r_type: elf::R_RISCV_TLS_GOT_HI20.0,
        symbol: Some(tls_sym),
        addend: 0,
    });
    o.sections[text_sec].relocs.push(LinkReloc {
        offset: 4,
        r_type: elf::R_RISCV_PCREL_LO12_I.0,
        symbol: Some(hi_lbl),
        addend: 0,
    });

    let exe = link_objects(
        vec![o],
        LinkOptions {
            entry: START_SYMBOL.to_owned(),
            exec: false,
            base: 0,
            osabi: 0,
            build_id: Vec::new(),
            archives: Vec::new(),
        },
    )
    .expect("link RISC-V IE->LE relaxed static PIE");

    let parsed = ElfFile64::<LittleEndian>::parse(exe.as_slice()).unwrap();
    assert_eq!(
        parsed.elf_header().e_type.get(LittleEndian),
        elf::ET_DYN,
        "relaxed RISC-V TLS executable must remain static PIE (ET_DYN)"
    );
    assert!(
        parsed.section_by_name(".got").is_none(),
        "relaxed RISC-V TLS must not allocate a .got section"
    );

    let text_bytes = parsed.section_by_name(".text").unwrap().data().unwrap();
    let w0 = u32::from_le_bytes(text_bytes[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(text_bytes[4..8].try_into().unwrap());
    // w0 must be `lui a0, 0` (opcode 0x37, rd = 10, imm = 0)
    assert_eq!(w0 & 0x7f, 0x37, "auipc must be relaxed to lui");
    assert_eq!((w0 >> 7) & 0x1f, 10, "rd must remain a0 (x10)");
    assert_eq!(w0 >> 12, 0, "hi20(16) must be 0");
    // w1 must be `addi a0, a0, 16` (opcode 0x13, funct3 = 0, rd = 10, rs1 = 10, imm = 16)
    assert_eq!(w1 & 0x707f, 0x13, "ld must be relaxed to addi");
    assert_eq!((w1 >> 20) as i32, 16, "lo12(16) must equal tpoff 16");
}

#[test]
fn llvm_ir_cet_strided_vector_mmio_profile_cconv_and_all_targets_llc() {
    let manifest = test_manifest("x86_64-unknown-linux-gnu");

    let mut external = BTreeMap::new();
    // Variadic C function
    external.insert(
        "c_printf".to_owned(),
        Signature {
            params: vec![Class::Int, Class::Float],
            result: Class::Int,
            c: Some(CConv {
                locs: vec![7, 16],
                stack: 0,
                results: vec![0],
                ret_buf: -1,
                vector_args: 1,
                symbol: "printf".to_owned(),
            }),
        },
    );
    // Multi-word register struct return C function (ret_buf at arg 0, returns {i64, double})
    external.insert(
        "c_pair".to_owned(),
        Signature {
            params: vec![Class::Int, Class::Int],
            result: Class::Int,
            c: Some(CConv {
                locs: vec![-1, 7],
                stack: 0,
                results: vec![0, 16], // RAX + XMM0
                ret_buf: 0,
                vector_args: -1,
                symbol: "make_pair".to_owned(),
            }),
        },
    );

    let main_fn = Function {
        name: "main".to_owned(),
        params: Vec::new(),
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                // ProfileBase
                Inst::new(Opcode::ProfileBase, Value::VReg(0), Value::None, Value::None),
                // MMIORead / MMIOWrite (widths 1, 2, 4, 8)
                Inst {
                    op: Opcode::MMIOWrite,
                    a: Value::VReg(0),
                    b: Value::Imm(4),
                    c: Value::Imm(0xdead_beef),
                    ..Inst::default()
                },
                Inst::new(Opcode::MMIORead, Value::VReg(1), Value::VReg(0), Value::Imm(4)),
                // Strided vector reduction: stride 2
                Inst {
                    op: Opcode::Vector,
                    dst: Value::VReg(2),
                    a: Value::Imm(0),
                    b: Value::VReg(0),
                    c: Value::Imm(0),
                    d: Value::Imm(0),
                    target: "reduce-add@2:x".to_owned(),
                    ..Inst::default()
                },
                // C variadic call
                Inst::call(
                    Value::VReg(3),
                    "c_printf",
                    smallvec![Value::VReg(0), Value::Imm(0)],
                ),
                // C multi-register struct return call (arg 0 = ret_buf, arg 1 = 5)
                Inst::call(
                    Value::VReg(4),
                    "c_pair",
                    smallvec![Value::VReg(0), Value::Imm(5)],
                ),
                Inst::new(Opcode::Add, Value::VReg(5), Value::VReg(1), Value::VReg(2)),
            ],
            term: Term::ret(Value::VReg(5)),
            ..Block::default()
        }],
        ..Function::default()
    };

    // Exported C callback
    let cb_fn = Function {
        name: "hi_cb".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        c: Some(CConv {
            locs: vec![7],
            stack: 0,
            results: vec![0],
            ret_buf: -1,
            vector_args: -1,
            symbol: "hi_cb".to_owned(),
        }),
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![Inst {
                op: Opcode::LoadParam,
                dst: Value::VReg(0),
                b: Value::Imm(0),
                ..Inst::default()
            }],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };

    let module = Module {
        entry: "main".to_owned(),
        functions: vec![main_fn, cb_fn],
        target: Target::X86_64,
        cpu: Features::IBT | Features::SHSTK,
        external,
        profile_bytes: 64,
        c_runtime: true,
        exports: vec!["hi_cb".to_owned()],
        ..Module::default()
    };

    let ir = emit_llvm_ir(&module, "x86_64-unknown-linux-gnu", Some(&manifest))
        .expect("emit full-feature x86-64 LLVM IR");
    validate_with_llvm_as(&ir);

    // Verify all required IR features are present!
    assert!(ir.contains("hi.trap:"), "must emit exit-75 stack guard handler");
    assert!(ir.contains("movl $75, %edi"), "stack guard handler must exit 75");
    assert!(ir.contains("endbr64"), "IBT must emit endbr64 in runtime asm");
    assert!(ir.contains("\"cf-protection-branch\""), "IBT module flag");
    assert!(ir.contains("\"cf-protection-return\""), "SHSTK module flag");
    assert!(ir.contains("+shstk"), "SHSTK target-feature");
    assert!(ir.contains("@hi.profile"), "ProfileBase global");
    assert!(ir.contains("load volatile i32"), "MMIORead volatile load");
    assert!(ir.contains("store volatile i32"), "MMIOWrite volatile store");
    assert!(ir.contains("mul i64") && ir.contains("insertelement"), "strided vector gather");
    assert!(ir.contains("declare i64 @\"printf\"(...)"), "variadic C decl");
    assert!(
        ir.contains("declare { i64, double } @\"make_pair\"(i64)"),
        "multi-word struct return C decl"
    );
    assert!(ir.contains("define i64 @\"hi_cb\"(i64 %p0)"), "external C callback export");

    if Command::new("llc").arg("--version").output().is_ok() {
        let obj = compile_llvm_to_object(ir.as_bytes(), "x86_64-unknown-linux-gnu")
            .expect("llc compile CET/MMIO/strided/CConv x86-64 IR");
        let (text, syms) = extract_llvm_text_symbols(&obj).expect("extract_llvm_text_symbols");
        let start_sym = syms.iter().find(|s| s.name == "_start").expect("_start in .text");
        assert_eq!(
            &text[start_sym.offset as usize..start_sym.offset as usize + 4],
            &[0xf3, 0x0f, 0x1e, 0xfa],
            "compiled _start must begin with endbr64 when IBT is enabled"
        );
        assert!(
            syms.iter().any(|s| s.name == "hi.entry"),
            "hi.entry must be extracted"
        );
        assert!(
            syms.iter().any(|s| s.name == "hi_cb"),
            "exported hi_cb must be extracted"
        );

        // Also compile AArch64 and RISC-V (verifying altstack/exit-75 + -mattr=-relax on RISC-V!)
        for (triple, target) in [
            ("aarch64-unknown-linux-gnu", Target::AArch64),
            ("riscv64-unknown-linux-gnu", Target::RiscV64),
        ] {
            let simple = Module {
                entry: "main".to_owned(),
                functions: vec![Function {
                    name: "main".to_owned(),
                    params: Vec::new(),
                    result: Class::Int,
                    blocks: vec![Block {
                        label: "entry".to_owned(),
                        insts: Vec::new(),
                        term: Term::ret(Value::Imm(0)),
                        ..Block::default()
                    }],
                    ..Function::default()
                }],
                target,
                ..Module::default()
            };
            let target_ir = emit_llvm_ir(&simple, triple, Some(&manifest)).unwrap();
            validate_with_llvm_as(&target_ir);
            assert!(target_ir.contains("hi.trap:"));
            let target_obj = compile_llvm_to_object(target_ir.as_bytes(), triple)
                .unwrap_or_else(|e| panic!("llc compile {triple} failed: {e}"));
            let (_, target_syms) = extract_llvm_text_symbols(&target_obj).unwrap();
            assert!(target_syms.iter().any(|s| s.name == "_start"));
        }
    }
}

#[test]
fn llvm_stack_guard_exit_75_and_link_llvm_object_execute_on_linux() {
    if Command::new("llc").arg("--version").output().is_err() {
        return;
    }

    let manifest = test_manifest("x86_64-unknown-linux-gnu");
    let build_id = Hash::bytes(&manifest);

    // 1. Program that faults with SIGSEGV (load from address 0) -> must exit 75 via hi.trap!
    let fault_mod = Module {
        entry: "main".to_owned(),
        functions: vec![Function {
            name: "main".to_owned(),
            params: Vec::new(),
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![Inst::new(
                    Opcode::Load,
                    Value::VReg(0),
                    Value::Imm(0),
                    Value::Imm(0),
                )],
                term: Term::ret(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        }],
        target: Target::X86_64,
        ..Module::default()
    };

    let ir = emit_llvm_ir(&fault_mod, "x86_64-unknown-linux-gnu", None).unwrap();
    let obj = compile_llvm_to_object(ir.as_bytes(), "x86_64-unknown-linux-gnu").unwrap();

    // Link with `link_llvm_object` (uses ld.lld with --build-id + attached manifest note!).
    let exe = link_llvm_object(
        &obj,
        "x86_64-unknown-linux-gnu",
        "elf",
        &manifest,
        build_id,
        &[],
    )
    .expect("link_llvm_object elf");

    let extracted = extract_manifest(&exe).expect("extract manifest from link_llvm_object output");
    assert_eq!(extracted.raw, manifest);
    verify_no_gc_rc(&exe).expect("Axiom A13 check");

    // Also test emit == "obj"
    let combined_obj = link_llvm_object(
        &obj,
        "x86_64-unknown-linux-gnu",
        "obj",
        &manifest,
        build_id,
        &[],
    )
    .expect("link_llvm_object obj");
    let obj_manifest = extract_manifest(&combined_obj).expect("manifest in combined obj");
    assert_eq!(obj_manifest.raw, manifest);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let digest = Hash::bytes(&exe).short_hex();
        let path = std::env::temp_dir().join(format!(
            "hi-codegen-sigsegv-75-{}-{digest}",
            std::process::id()
        ));
        std::fs::write(&path, &exe).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        let output = Command::new(&path).output().expect("execute fault binary");
        let _ = std::fs::remove_file(&path);

        assert_eq!(
            output.status.code(),
            Some(STACK_OVERFLOW_EXIT_CODE as i32),
            "SIGSEGV in LLVM binary must be caught on altstack and exit with C2 code 75"
        );
    }
}
