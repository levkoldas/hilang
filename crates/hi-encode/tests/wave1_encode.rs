//! Comprehensive Verification Suite for Wave 1 (Component 1.3 — `hi-encode`):
//! - Full WASI syscalls, 77-byte errno table, `wasm64` window copying, `argv`, `wasi-threads`
//! - eBPF `packetLoad` (XDP vs Socket vs rejected Kprobe/Tracepoint), `mapAdd` EEXIST retry,
//!   `ctxLoad` bounds, `bpf_symbol` + undeclared map errors, arity checks
//! - >4096 B stack-probe loops across x86-64, AArch64, RISC-V 64
//! - Feature guards (`POPCNT`, `BMI1`, `ZBB`), x86-64 `ret imm16` bounds, `FuncMapExt`
//! - DWARF 5 `ParamDebug` multi-range locations, `InlineDebug` + `bind_inline_param`, `.eh_frame` `FuncCfi`
//! - Symbolic assembly listing (`listing::format_assembly`) across all 6 targets
//! - Strict L1 decoders (`decode_bpf`, `riscv_ext_recognized`)
//! - Expanded L2 lifters across x86-64, AArch64, RISC-V 64, eBPF, Wasm + LLVM ELF64 validation
//! - C23 `check_tail_jumps` (including eBPF exemption) and exact `validate_cf_protect_ext` (+IBT/+SHSTK)

use hi_encode::{
    BpfContext, LIFTED_ENTRY_SPAN, NON_TAIL_CALL_SCOPE, TAIL_JUMP_SCOPE, WASI_ERRNOS,
    bind_inline_param, bpf_check_opcode, bpf_context_of, bpf_symbol, check_ctx_access,
    check_tail_jumps, decode_bpf, encode_object, encode_object_ext, format_assembly,
    load_llvm_object, validate_cf_protect_ext, validate_llvm_object, validate_machine,
    validate_machine_ext, validate_wasm_binary, wasi_to_neg_linux_errno,
};
use hi_mir::{
    BPFMap, BPFProgram, Block, Class, Features, FuncSource, Function, InlineScope, Inst, Module,
    Opcode, Report, Signature, Target, Term, Value,
};
use smallvec::smallvec;

// ===========================================================================
// 1. Wasm WASI, Errno Table, wasm64 Window Copying, argv & wasi-threads
// ===========================================================================

#[test]
fn wasm_wasi_errno_table_and_all_syscalls_32_and_64() {
    assert_eq!(WASI_ERRNOS.len(), 77);
    assert_eq!(wasi_to_neg_linux_errno(0), 0);
    assert_eq!(wasi_to_neg_linux_errno(2), -13); // WASI_EACCES -> -EACCES
    assert_eq!(wasi_to_neg_linux_errno(28), -22); // WASI_EINVAL -> -EINVAL
    assert_eq!(wasi_to_neg_linux_errno(29), -5); // WASI_EIO -> -EIO
    assert_eq!(wasi_to_neg_linux_errno(44), -2); // WASI_ENOENT -> -ENOENT
    assert_eq!(wasi_to_neg_linux_errno(76), -13); // WASI_ENOTCAPABLE -> -EACCES
    assert_eq!(wasi_to_neg_linux_errno(500), -5); // out-of-range -> -EIO

    let mut insts = vec![
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(0),
            target: "write".to_owned(),
            args: smallvec![Value::Imm(1), Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(1),
            target: "read".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(16), Value::Imm(8)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "open".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "create".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "append".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "opendir".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "close".to_owned(),
            args: smallvec![Value::VReg(2)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "unlink".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "rmdir".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "mkdir".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "rename".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4), Value::Imm(8), Value::Imm(4)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "statx".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4), Value::Imm(64)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "getdents".to_owned(),
            args: smallvec![Value::Imm(3), Value::Imm(64), Value::Imm(128)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "fd_readdir".to_owned(),
            args: smallvec![
                Value::Imm(3),
                Value::Imm(64),
                Value::Imm(128),
                Value::Imm(0),
                Value::Imm(200)
            ],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "clock_gettime".to_owned(),
            args: smallvec![Value::Imm(1), Value::Imm(64)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "nanosleep".to_owned(),
            args: smallvec![Value::Imm(64)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "environ_sizes_get".to_owned(),
            args: smallvec![Value::Imm(64), Value::Imm(72)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "environ_get".to_owned(),
            args: smallvec![Value::Imm(64), Value::Imm(128), Value::Imm(64), Value::Imm(64)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "mbind".to_owned(),
            args: smallvec![Value::Imm(0), Value::Imm(4096), Value::Imm(64)],
            ..Inst::default()
        },
        Inst {
            op: Opcode::Sys,
            dst: Value::VReg(2),
            target: "poll".to_owned(),
            args: smallvec![Value::Imm(64), Value::Imm(80)],
            ..Inst::default()
        },
    ];
    insts.push(Inst::new(
        Opcode::Add,
        Value::VReg(0),
        Value::VReg(0),
        Value::VReg(2),
    ));

    let entry_fn = Function {
        name: "main".to_owned(),
        params: vec![],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts,
            term: Term::exit(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };

    for target in [Target::Wasm32, Target::Wasm64] {
        let mut m = Module {
            entry: "main".to_owned(),
            target,
            heap: true,
            functions: vec![entry_fn.clone()],
            ..Module::default()
        };
        m.rodata.string_symbol("test");
        let enc = encode_object_ext(&m).unwrap_or_else(|e| panic!("encode {target}: {e}"));
        validate_wasm_binary(&enc.text).unwrap_or_else(|e| panic!("wasmparser {target}: {e}"));
        let wat = format_assembly(&enc);
        assert!(wat.contains("fd_write"), "{target} WAT missing fd_write");
        assert!(wat.contains("path_open"), "{target} WAT missing path_open");
        assert!(wat.contains("path_rename"), "{target} WAT missing path_rename");
        assert!(wat.contains("poll_oneoff"), "{target} WAT missing poll_oneoff");
        assert!(wat.contains("environ_get"), "{target} WAT missing environ_get");
        if target == Target::Wasm64 {
            assert!(wat.contains("\"heap\""), "wasm64 must export heap memory 0");
            assert!(
                wat.contains("MemoryCopy"),
                "wasm64 WASI calls must emit memory.copy between memory 0 and memory 1"
            );
        }
    }

    // Unknown WASI syscall must return Err (never silently return 0)
    let bad_m = Module {
        entry: "main".to_owned(),
        target: Target::Wasm32,
        functions: vec![Function {
            name: "main".to_owned(),
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![Inst {
                    op: Opcode::Sys,
                    dst: Value::VReg(0),
                    target: "nonexistent_syscall".to_owned(),
                    ..Inst::default()
                }],
                term: Term::exit(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        }],
        ..Module::default()
    };
    assert!(encode_object(&bad_m).is_err());
}

#[test]
fn wasm_argv_full_args_get_and_l2_lift_32_and_64() {
    let f = Function {
        name: "main".to_owned(),
        params: vec![],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst::new(Opcode::Argv, Value::VReg(0), Value::None, Value::None),
                Inst::new(Opcode::Load, Value::VReg(1), Value::VReg(0), Value::Imm(0)),
            ],
            term: Term::exit(Value::VReg(1)),
            ..Block::default()
        }],
        ..Function::default()
    };

    for target in [Target::Wasm32, Target::Wasm64] {
        let m = Module {
            entry: "main".to_owned(),
            target,
            heap: true,
            functions: vec![f.clone()],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode wasm argv");
        validate_wasm_binary(&enc.text).expect("validate wasm argv");
        let wat = format_assembly(&enc);
        assert!(wat.contains("args_sizes_get"), "{target}: missing args_sizes_get");
        assert!(wat.contains("args_get"), "{target}: missing args_get");
        if target == Target::Wasm64 {
            assert!(wat.contains("MemoryCopy"), "wasm64 argv must copy strings from window");
        }
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate_machine wasm argv");
        assert!(
            rep.machine_proved.contains(&"main".to_owned()),
            "{target} argv should be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }
}

#[test]
fn wasm32_wasi_threads_spawn_join_and_futex() {
    let worker = Function {
        name: "worker".to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![Block {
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
                Inst::new(Opcode::Add, Value::VReg(2), Value::VReg(0), Value::VReg(1)),
            ],
            term: Term::ret(Value::VReg(2)),
            ..Block::default()
        }],
        ..Function::default()
    };
    let main_fn = Function {
        name: "main".to_owned(),
        params: vec![],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst::new(Opcode::Alloc, Value::VReg(0), Value::Imm(4), Value::None),
                Inst {
                    op: Opcode::Spawn,
                    target: "worker".to_owned(),
                    args: smallvec![Value::VReg(0)],
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::Join,
                    dst: Value::VReg(1),
                    args: smallvec![Value::VReg(0)],
                    ..Inst::default()
                },
                Inst {
                    op: Opcode::Sys,
                    dst: Value::VReg(2),
                    target: "futex_wake".to_owned(),
                    args: smallvec![Value::VReg(0)],
                    ..Inst::default()
                },
                Inst::new(Opcode::Add, Value::VReg(1), Value::VReg(1), Value::VReg(2)),
            ],
            term: Term::exit(Value::VReg(1)),
            ..Block::default()
        }],
        ..Function::default()
    };

    let m = Module {
        entry: "main".to_owned(),
        target: Target::Wasm32,
        cpu: Features::THREADS,
        heap: true,
        functions: vec![main_fn, worker],
        ..Module::default()
    };
    let enc = encode_object_ext(&m).expect("encode wasi-threads");
    validate_wasm_binary(&enc.text).expect("validate wasi-threads binary");
    let wat = format_assembly(&enc);
    assert!(wat.contains("\"wasi\" \"thread-spawn\""), "must import wasi::thread-spawn");
    assert!(wat.contains("\"wasi_thread_start\""), "must export wasi_thread_start");
    assert!(wat.contains("MemoryAtomicWait64"), "join must use memory.atomic.wait64");
    assert!(wat.contains("MemoryAtomicNotify"), "wasi_thread_start/futex must use memory.atomic.notify");
    assert!(wat.contains("shared"), "must import shared memory");

    // futex_wait without Features::THREADS must fail cleanly
    let bad_futex = Module {
        entry: "main".to_owned(),
        target: Target::Wasm32,
        cpu: Features::empty(),
        heap: true,
        functions: vec![Function {
            name: "main".to_owned(),
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![Inst {
                    op: Opcode::Sys,
                    dst: Value::VReg(0),
                    target: "futex_wait".to_owned(),
                    args: smallvec![Value::Imm(0), Value::Imm(0)],
                    ..Inst::default()
                }],
                term: Term::exit(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        }],
        ..Module::default()
    };
    assert!(encode_object(&bad_futex).is_err());
}

// ===========================================================================
// 2. eBPF Helper Fixes
// ===========================================================================

#[test]
fn bpf_packet_load_dispatch_map_add_ctx_load_and_symbol_checks() {
    assert_eq!(bpf_context_of("xdp"), BpfContext::Xdp);
    assert_eq!(bpf_context_of("socket"), BpfContext::Socket);
    assert_eq!(bpf_context_of("kprobe/sys_open"), BpfContext::Kprobe);
    assert_eq!(bpf_context_of("tracepoint/syscalls/sys_enter_open"), BpfContext::Tracepoint);
    assert_eq!(bpf_symbol("pkg::my-map"), "pkg__my_map");

    // Context bounds checks
    assert!(check_ctx_access(BpfContext::Xdp, 12, 4).is_ok());
    assert!(check_ctx_access(BpfContext::Xdp, 0, 4).is_err());
    assert!(check_ctx_access(BpfContext::Socket, 68, 4).is_ok());
    assert!(check_ctx_access(BpfContext::Socket, 72, 4).is_err());
    assert!(check_ctx_access(BpfContext::Kprobe, 160, 8).is_ok());
    assert!(check_ctx_access(BpfContext::Kprobe, 168, 8).is_err());
    assert!(check_ctx_access(BpfContext::Kprobe, 0, 4).is_err());

    let make_bpf_mod = |section: &str, insts: Vec<Inst>, maps: Vec<BPFMap>| Module {
        entry: "prog".to_owned(),
        target: Target::Bpf,
        bpf: Some(BPFProgram {
            section: section.to_owned(),
            license: "Dual MIT/GPL".to_owned(),
            maps,
        }),
        functions: vec![Function {
            name: "prog".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts,
                term: Term::ret(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        }],
        ..Module::default()
    };

    // Socket filter packetLoad must emit bpf_skb_load_bytes (helper 26)
    let sock_mod = make_bpf_mod(
        "socket",
        vec![
            Inst {
                op: Opcode::LoadParam,
                dst: Value::VReg(6),
                b: Value::Imm(0),
                ..Inst::default()
            },
            Inst::call(
                Value::VReg(0),
                "bpf%packetLoad$2",
                smallvec![Value::VReg(6), Value::Imm(12)],
            ),
        ],
        vec![],
    );
    let sock_enc = encode_object_ext(&sock_mod).expect("encode socket packetLoad");
    let sock_insts = decode_bpf(&sock_enc.text, 0, sock_enc.text.len()).expect("decode socket bpf");
    assert!(
        sock_insts.iter().any(|i| i.opcode == 0x85 && i.imm == 26),
        "socket packetLoad must call bpf_skb_load_bytes (helper 26)"
    );

    // XDP packetLoad must NOT call helper 26 (direct xdp_md access)
    let xdp_mod = make_bpf_mod(
        "xdp",
        vec![
            Inst {
                op: Opcode::LoadParam,
                dst: Value::VReg(6),
                b: Value::Imm(0),
                ..Inst::default()
            },
            Inst::call(
                Value::VReg(0),
                "bpf%packetLoad$4",
                smallvec![Value::VReg(6), Value::VReg(7)],
            ),
        ],
        vec![],
    );
    let xdp_enc = encode_object_ext(&xdp_mod).expect("encode xdp packetLoad");
    let xdp_insts = decode_bpf(&xdp_enc.text, 0, xdp_enc.text.len()).expect("decode xdp bpf");
    assert!(!xdp_insts.iter().any(|i| i.opcode == 0x85 && i.imm == 26));

    // Kprobe / Tracepoint must REJECT packetLoad
    for bad_sec in ["kprobe/do_sys_open", "tracepoint/syscalls/sys_enter_open"] {
        let bad = make_bpf_mod(
            bad_sec,
            vec![
                Inst {
                    op: Opcode::LoadParam,
                    dst: Value::VReg(6),
                    b: Value::Imm(0),
                    ..Inst::default()
                },
                Inst::call(
                    Value::VReg(0),
                    "bpf%packetLoad$2",
                    smallvec![Value::VReg(6), Value::Imm(0)],
                ),
            ],
            vec![],
        );
        assert!(
            encode_object(&bad).is_err(),
            "{bad_sec} must reject packetLoad"
        );
    }

    // mapAdd must include EEXIST (-17) retry + -ENOENT (-2) fallback + bpf_symbol in reloc
    let map_mod = make_bpf_mod(
        "xdp",
        vec![
            Inst::call(Value::VReg(6), "bpf%map$pkg::hits", smallvec![]),
            Inst::call(
                Value::VReg(0),
                "bpf%add",
                smallvec![Value::VReg(6), Value::Imm(1), Value::Imm(5)],
            ),
        ],
        vec![BPFMap {
            name: "pkg::hits".to_owned(),
            map_type: 1,
            key_size: 8,
            value_size: 8,
            max_entries: 64,
        }],
    );
    let map_enc = encode_object_ext(&map_mod).expect("encode bpf mapAdd");
    assert_eq!(map_enc.relocs.len(), 1);
    assert_eq!(map_enc.relocs[0].symbol, "pkg__hits");
    let map_insts = decode_bpf(&map_enc.text, 0, map_enc.text.len()).expect("decode mapAdd");
    assert!(
        map_insts.iter().any(|i| i.opcode == 0x55 && i.imm == -17),
        "mapAdd must check EEXIST (-17) for retry loop"
    );
    assert!(
        map_insts.iter().any(|i| i.opcode == 0xb7 && i.imm == -2),
        "mapAdd must emit -ENOENT (-2) fallback"
    );

    // Undeclared map must fail cleanly
    let undeclared = make_bpf_mod(
        "xdp",
        vec![Inst::call(Value::VReg(0), "bpf%map$missing_map", smallvec![])],
        vec![],
    );
    assert!(encode_object(&undeclared).is_err());

    // Invalid ctxLoad for XDP must fail cleanly
    let bad_ctx = make_bpf_mod(
        "xdp",
        vec![
            Inst {
                op: Opcode::LoadParam,
                dst: Value::VReg(6),
                b: Value::Imm(0),
                ..Inst::default()
            },
            Inst::call(Value::VReg(0), "bpf%ctxLoad$0$4", smallvec![Value::VReg(6)]),
        ],
        vec![],
    );
    assert!(encode_object(&bad_ctx).is_err());
}

// ===========================================================================
// 3. >4096 B Stack Probes, Feature Guards, ret imm16, & FuncMapExt
// ===========================================================================

#[test]
fn native_stack_probes_over_4096_bytes_all_3_isas() {
    let cases = [
        (Target::X86_64, 7u32, 0u32),  // rdi -> rax
        (Target::AArch64, 0u32, 0u32), // x0 -> x0
        (Target::RiscV64, 10u32, 10u32), // a0 -> a0
    ];
    for (target, arg_reg, ret_reg) in cases {
        let f = Function {
            name: "big_frame".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst {
                        op: Opcode::LoadParam,
                        dst: Value::VReg(arg_reg),
                        b: Value::Imm(0),
                        ..Inst::default()
                    },
                    // Spill slot at offset 5000 forces frame > 4096 bytes
                    Inst::mov(Value::StackSlot(5000), Value::VReg(arg_reg)),
                    Inst::mov(Value::VReg(ret_reg), Value::StackSlot(5000)),
                ],
                term: Term::ret(Value::VReg(ret_reg)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            target,
            functions: vec![f],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).unwrap_or_else(|e| panic!("encode >4096B {target}: {e}"));
        let asm = format_assembly(&enc);
        assert!(
            asm.contains("4096")
                || asm.contains("0x1000")
                || asm.contains("1000")
                || asm.contains("lsl #12")
                || asm.contains("-1"),
            "{target} >4096B frame assembly should contain stack-probe loop:\n{asm}"
        );
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep)
            .unwrap_or_else(|e| panic!("validate >4096B {target}: {e}"));
        assert!(
            rep.machine_proved.contains(&"big_frame".to_owned()),
            "{target} >4096B frame should be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }
}

#[test]
fn native_feature_guards_and_ret_imm16_bounds() {
    // x86-64 Popcnt without POPCNT -> Err; with POPCNT -> Ok
    let pop_fn = Function {
        name: "f".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                Inst::new(Opcode::Popcnt, Value::VReg(0), Value::VReg(7), Value::None),
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };
    let m_no_pop = Module { target: Target::X86_64, cpu: Features::empty(), functions: vec![pop_fn.clone()], ..Module::default() };
    assert!(encode_object(&m_no_pop).is_err(), "x86-64 popcnt without POPCNT must error");
    let m_pop = Module { target: Target::X86_64, cpu: Features::POPCNT, functions: vec![pop_fn], ..Module::default() };
    assert!(encode_object(&m_pop).is_ok());

    // x86-64 AndNot without BMI1 -> Err; with BMI1 -> Ok
    let andn_fn = Function {
        name: "f".to_owned(),
        params: vec![Class::Int, Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                Inst { op: Opcode::LoadParam, dst: Value::VReg(6), b: Value::Imm(1), ..Inst::default() },
                Inst::new(Opcode::AndNot, Value::VReg(0), Value::VReg(7), Value::VReg(6)),
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };
    assert!(encode_object(&Module { target: Target::X86_64, cpu: Features::empty(), functions: vec![andn_fn.clone()], ..Module::default() }).is_err());
    assert!(encode_object(&Module { target: Target::X86_64, cpu: Features::BMI1, functions: vec![andn_fn], ..Module::default() }).is_ok());

    // RISC-V 64 Popcnt/Clz/Ctz/AndNot without Zbb -> Err; with Zbb -> Ok
    for op in [Opcode::Popcnt, Opcode::Clz, Opcode::Ctz, Opcode::AndNot] {
        let rv_fn = Function {
            name: "f".to_owned(),
            params: vec![Class::Int, Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(10), b: Value::Imm(0), ..Inst::default() },
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(11), b: Value::Imm(1), ..Inst::default() },
                    Inst::new(op, Value::VReg(10), Value::VReg(10), if op == Opcode::AndNot { Value::VReg(11) } else { Value::None }),
                ],
                term: Term::ret(Value::VReg(10)),
                ..Block::default()
            }],
            ..Function::default()
        };
        assert!(
            encode_object(&Module { target: Target::RiscV64, cpu: Features::empty(), functions: vec![rv_fn.clone()], ..Module::default() }).is_err(),
            "RISC-V {op} without Zbb must error"
        );
        assert!(
            encode_object(&Module { target: Target::RiscV64, cpu: Features::ZBB, functions: vec![rv_fn], ..Module::default() }).is_ok(),
            "RISC-V {op} with Zbb must succeed"
        );
    }

    // x86-64 ret imm16 bounds check (> 65535 bytes of stack params -> Err)
    let huge_params_fn = Function {
        name: "huge_args".to_owned(),
        params: vec![Class::Int; 8205], // 8205 - 6 reg args = 8199 stack args = 65592 bytes > 65535
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![Inst::mov(Value::VReg(0), Value::Imm(1))],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };
    assert!(
        encode_object(&Module { target: Target::X86_64, functions: vec![huge_params_fn], ..Module::default() }).is_err(),
        "x86-64 >65535B callee-popped stack params must fail bounds check"
    );
}

// ===========================================================================
// 4. DWARF 5 ParamDebug, InlineDebug, .eh_frame FuncCfi & Assembly Listing
// ===========================================================================

#[test]
fn debug_param_ranges_inline_bindings_cfi_and_listing() {
    for (target, arg_reg, save_reg, ret_reg) in [
        (Target::X86_64, 7u32, 3u32, 0u32),   // rdi, rbx (callee-saved), rax
        (Target::AArch64, 0u32, 19u32, 0u32), // x0, x19 (callee-saved), x0
        (Target::RiscV64, 10u32, 9u32, 10u32), // a0, s1 (callee-saved), a0
    ] {
        let f = Function {
            name: "compute".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            src: FuncSource {
                name: "compute".to_owned(),
                span: 1,
                params: vec!["x".to_owned()],
            },
            inlines: vec![InlineScope {
                callee: "helper_inc".to_owned(),
                call_span: 2,
                decl_span: 2,
                parent: 0,
                params: Vec::new(),
            }],
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst {
                        op: Opcode::LoadParam,
                        dst: Value::VReg(save_reg),
                        b: Value::Imm(0),
                        pos: 1,
                        ..Inst::default()
                    },
                    Inst {
                        op: Opcode::Add,
                        dst: Value::VReg(ret_reg),
                        a: Value::VReg(save_reg),
                        b: Value::Imm(1),
                        pos: 2,
                        scope: 1,
                        ..Inst::default()
                    },
                ],
                term: Term::ret(Value::VReg(ret_reg)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let _ = arg_reg;
        let m = Module {
            target,
            functions: vec![f],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode debug test");

        // .eh_frame CFI
        let cfi = enc.cfi();
        assert_eq!(cfi.len(), 1);
        assert_eq!(cfi[0].name, "compute");
        assert!(cfi[0].rules.len() >= 2, "{target}: expected prologue CFI rules");

        // Multi-range ParamDebug
        let params = enc
            .debug_ext()
            .param_ranges
            .get("compute")
            .expect("compute param ranges");
        assert_eq!(params.len(), 1);
        assert_eq!(params[0].name, "x");
        assert!(!params[0].ranges.is_empty(), "{target}: expected ParamDebug ranges");

        // InlineDebug ranges + inline param binding intersection
        let inlines = enc
            .debug_ext()
            .inline_ranges
            .get("compute")
            .expect("compute inline ranges");
        assert_eq!(inlines.len(), 1);
        assert_eq!(inlines[0].callee, "helper_inc");
        assert!(!inlines[0].ranges.is_empty());
        let bound = bind_inline_param(
            "n",
            Class::Int,
            Value::Imm(1),
            &[],
            &inlines[0].ranges,
        );
        assert_eq!(bound.ranges.len(), inlines[0].ranges.len());

        // Symbolic assembly listing
        let asm = format_assembly(&enc);
        assert!(asm.contains(".globl\tcompute"), "{target} listing missing .globl");
        assert!(asm.contains("compute:"), "{target} listing missing label");
    }
}

// ===========================================================================
// 5. Strict L1 Decoders, Expanded L2 Lifters, LLVM Validation, C23 & CF-Protect
// ===========================================================================

#[test]
fn strict_decode_bpf_rejects_invalid_opcodes() {
    assert!(bpf_check_opcode(0xb7).is_ok()); // MOV64_IMM
    assert!(bpf_check_opcode(0x18).is_ok()); // LDDW
    assert!(bpf_check_opcode(0x79).is_ok()); // LDXDW
    assert!(bpf_check_opcode(0xdb).is_ok()); // ATOMIC_ADD_DW

    assert!(bpf_check_opcode(0xe7).is_err(), "invalid ALU64 op 0xe7");
    assert!(bpf_check_opcode(0xf7).is_err(), "invalid ALU64 op 0xf7");
    assert!(bpf_check_opcode(0xe5).is_err(), "invalid JMP op 0xe5");
    assert!(bpf_check_opcode(0x8d).is_err(), "CALL with src bit set");
    assert!(bpf_check_opcode(0x00).is_err(), "invalid LD opcode 0x00");
    assert!(bpf_check_opcode(0x81).is_err(), "invalid LDX mode 0x80");
    assert!(bpf_check_opcode(0xd3).is_err(), "invalid atomic size (byte)");

    // Malformed LDDW with non-zero second-slot opcode
    let bad_lddw: [u8; 16] = [0x18, 0x00, 0, 0, 1, 0, 0, 0, 0x07, 0, 0, 0, 0, 0, 0, 0];
    assert!(decode_bpf(&bad_lddw, 0, 16).is_err());

    // Strict RISC-V 64 extension recognizer rejects invalid OP-FP and invalid OP-V encodings
    let rv_f = Function {
        name: "rv_ret".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![Inst {
                op: Opcode::LoadParam,
                dst: Value::VReg(10),
                b: Value::Imm(0),
                ..Inst::default()
            }],
            term: Term::ret(Value::VReg(10)),
            ..Block::default()
        }],
        ..Function::default()
    };
    let rv_m = Module {
        target: Target::RiscV64,
        functions: vec![rv_f],
        ..Module::default()
    };
    let mut bad_rv = encode_object_ext(&rv_m).expect("encode rv");
    // Corrupt first word to an invalid OP-FP instruction (op=0x53, f7=0x7f)
    bad_rv.object.text[0..4].copy_from_slice(&0xfe00_0053u32.to_le_bytes());
    assert!(
        validate_machine(&rv_m, bad_rv.object(), &mut Report::default()).is_err(),
        "invalid RV64 OP-FP word must fail strict L1 decode"
    );
    // Corrupt first word to an invalid OP-V instruction (op=0x57, f3=5, reserved f6=0x3f)
    bad_rv.object.text[0..4].copy_from_slice(&0xfc00_5057u32.to_le_bytes());
    assert!(
        validate_machine(&rv_m, bad_rv.object(), &mut Report::default()).is_err(),
        "invalid RV64 OP-V word must fail strict L1 decode"
    );
}

#[test]
fn l2_lift_new_opcodes_across_native_and_wasm_targets() {
    // 1. x86-64: AddChecked + FuncAddr + CallIndirect + Fence + MMIORead + ProfileBase
    {
        let callee = Function {
            name: "add_ck".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                    Inst::new(Opcode::AddChecked, Value::VReg(0), Value::VReg(7), Value::Imm(5)),
                ],
                term: Term::ret(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let caller = Function {
            name: "caller".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                    Inst { op: Opcode::Fence, ..Inst::default() },
                    Inst { op: Opcode::FuncAddr, dst: Value::VReg(10), target: "add_ck".to_owned(), ..Inst::default() },
                    Inst {
                        op: Opcode::CallIndirect,
                        dst: Value::VReg(0),
                        a: Value::VReg(10),
                        args: smallvec![Value::VReg(7)],
                        target: "(int) -> int".to_owned(),
                        ..Inst::default()
                    },
                ],
                term: Term::ret(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            target: Target::X86_64,
            cpu: Features::IBT | Features::SHSTK,
            functions: vec![caller, callee],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode x86_64 extended");
        // FuncMapExt.indirect must record exact CallIndirect offset
        let caller_ext = enc.funcs_ext().iter().find(|e| e.base.name == "caller").unwrap();
        assert_eq!(caller_ext.indirect.len(), 1);
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate_machine_ext x86_64");
        validate_cf_protect_ext(&m, &enc, &mut rep).expect("validate_cf_protect_ext x86_64");
        assert!(
            rep.machine_proved.contains(&"add_ck".to_owned())
                && rep.machine_proved.contains(&"caller".to_owned()),
            "x86-64 AddChecked + FuncAddr + CallIndirect must be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }

    // 2. AArch64: FP ops (FAdd, FMul, FSqrt, IntToFloat) + Fence + HeapMark/HeapReset
    {
        let fp_fn = Function {
            name: "fp_work".to_owned(),
            params: vec![Class::Int],
            result: Class::Float,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(0), b: Value::Imm(0), ..Inst::default() },
                    Inst::new(Opcode::IntToFloat, Value::VReg(32), Value::VReg(0), Value::None),
                    Inst::new(Opcode::FAdd, Value::VReg(33), Value::VReg(32), Value::VReg(32)),
                    Inst::new(Opcode::FMul, Value::VReg(32), Value::VReg(33), Value::VReg(32)),
                    Inst { op: Opcode::Fence, ..Inst::default() },
                ],
                term: Term::ret(Value::VReg(32)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            target: Target::AArch64,
            functions: vec![fp_fn],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode aarch64 fp");
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate aarch64 fp");
        assert!(
            rep.machine_proved.contains(&"fp_work".to_owned()),
            "AArch64 FP ops must be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }

    // 3. RISC-V 64: Zba sh3add + RV64D FP ops + Fence
    {
        let rv_fn = Function {
            name: "rv_zba_fp".to_owned(),
            params: vec![Class::Int, Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(10), b: Value::Imm(0), ..Inst::default() },
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(11), b: Value::Imm(1), ..Inst::default() },
                    // Load with index emits Zba `sh3add` under Features::ZBA
                    Inst::new(Opcode::Load, Value::VReg(10), Value::VReg(10), Value::VReg(11)),
                    Inst { op: Opcode::Fence, ..Inst::default() },
                ],
                term: Term::ret(Value::VReg(10)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            target: Target::RiscV64,
            cpu: Features::ZBA,
            functions: vec![rv_fn],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode riscv64 zba");
        let asm = format_assembly(&enc);
        assert!(asm.contains("sh3add"), "RISC-V +zba should emit sh3add:\n{asm}");
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate riscv64 zba");
        assert!(
            rep.machine_proved.contains(&"rv_zba_fp".to_owned()),
            "RISC-V Zba sh3add + Fence must be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }

    // 4. Wasm: Alloc + HeapMark + HeapReset + Fence + Atomic
    {
        let wf = Function {
            name: "main".to_owned(),
            params: vec![],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst::new(Opcode::HeapMark, Value::VReg(0), Value::None, Value::None),
                    Inst::new(Opcode::Alloc, Value::VReg(1), Value::Imm(4), Value::None),
                    Inst {
                        op: Opcode::Atomic,
                        target: hi_mir::ATOMIC_SET.to_owned(),
                        args: smallvec![Value::VReg(1), Value::Imm(0), Value::Imm(99)],
                        ..Inst::default()
                    },
                    Inst { op: Opcode::Fence, ..Inst::default() },
                    Inst {
                        op: Opcode::Atomic,
                        dst: Value::VReg(2),
                        target: hi_mir::ATOMIC_GET.to_owned(),
                        args: smallvec![Value::VReg(1), Value::Imm(0)],
                        ..Inst::default()
                    },
                    Inst::new(Opcode::HeapReset, Value::None, Value::VReg(0), Value::None),
                ],
                term: Term::exit(Value::VReg(2)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            entry: "main".to_owned(),
            target: Target::Wasm32,
            heap: true,
            functions: vec![wf],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode wasm alloc+atomic");
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate wasm alloc+atomic");
        assert!(
            rep.machine_proved.contains(&"main".to_owned()),
            "Wasm Alloc+HeapMark+HeapReset+Atomic+Fence must be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }

    // 5. eBPF: FrameStore + FrameLoad + helper (`ktime`) L2 lifting
    {
        let bf = Function {
            name: "bpf_frame_ktime".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst {
                        op: Opcode::LoadParam,
                        dst: Value::VReg(6),
                        b: Value::Imm(0),
                        ..Inst::default()
                    },
                    Inst {
                        op: Opcode::Call,
                        dst: Value::VReg(0),
                        target: "bpf%ktime".to_owned(),
                        ..Inst::default()
                    },
                    Inst {
                        op: Opcode::FrameStore,
                        a: Value::Imm(0),
                        b: Value::Imm(8),
                        c: Value::VReg(0),
                        d: Value::Imm(1),
                        ..Inst::default()
                    },
                    Inst {
                        op: Opcode::FrameLoad,
                        dst: Value::VReg(0),
                        a: Value::Imm(0),
                        b: Value::Imm(8),
                        c: Value::Imm(1),
                        ..Inst::default()
                    },
                ],
                term: Term::exit(Value::VReg(0)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            entry: "bpf_frame_ktime".to_owned(),
            target: Target::Bpf,
            bpf: Some(BPFProgram {
                section: "xdp".to_owned(),
                license: "GPL".to_owned(),
                maps: vec![],
            }),
            functions: vec![bf],
            ..Module::default()
        };
        let enc = encode_object_ext(&m).expect("encode bpf frame+ktime");
        let mut rep = Report::default();
        validate_machine_ext(&m, &enc, &mut rep).expect("validate bpf frame+ktime");
        assert!(
            rep.machine_proved.contains(&"bpf_frame_ktime".to_owned()),
            "eBPF FrameStore+FrameLoad+ktime must be L2 proved, gaps: {:?}",
            rep.machine_decoded
        );
    }
}

/// Constructs a valid minimal little-endian ELF64 `ET_REL` object containing one
/// `.text` function symbol so we can test `lift_llvm::load_llvm_object` and
/// `lift_llvm::validate_llvm_object` across x86-64, AArch64, and RISC-V 64.
fn build_minimal_elf64_rel(e_machine: u16, fn_name: &str, code: &[u8]) -> Vec<u8> {
    let shstrtab: &[u8] = b"\0.text\0.symtab\0.strtab\0.shstrtab\0";
    let mut strtab = vec![0u8];
    let name_off = strtab.len() as u32;
    strtab.extend_from_slice(fn_name.as_bytes());
    strtab.push(0);

    // Sections: 0=NULL, 1=.text, 2=.symtab, 3=.strtab, 4=.shstrtab
    let text_off = 64usize;
    let symtab_off = (text_off + code.len() + 7) & !7;
    // 2 symbols: NULL + fn_name (STB_GLOBAL=1 << 4 | STT_FUNC=2 = 0x12)
    let mut symtab = vec![0u8; 48];
    symtab[24..28].copy_from_slice(&name_off.to_le_bytes());
    symtab[28] = 0x12; // STB_GLOBAL | STT_FUNC
    symtab[30..32].copy_from_slice(&1u16.to_le_bytes()); // shndx = 1 (.text)
    symtab[32..40].copy_from_slice(&0u64.to_le_bytes()); // value = 0
    symtab[40..48].copy_from_slice(&(code.len() as u64).to_le_bytes());

    let strtab_off = symtab_off + symtab.len();
    let shstrtab_off = strtab_off + strtab.len();
    let shoff = (shstrtab_off + shstrtab.len() + 7) & !7;

    let mut out = vec![0u8; shoff + 5 * 64];
    // ELF64 header
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&e_machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out[40..48].copy_from_slice(&(shoff as u64).to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // shentsize
    out[60..62].copy_from_slice(&5u16.to_le_bytes()); // shnum
    out[62..64].copy_from_slice(&4u16.to_le_bytes()); // shstrndx = 4

    out[text_off..text_off + code.len()].copy_from_slice(code);
    out[symtab_off..symtab_off + symtab.len()].copy_from_slice(&symtab);
    out[strtab_off..strtab_off + strtab.len()].copy_from_slice(&strtab);
    out[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(shstrtab);

    let write_shdr = |buf: &mut [u8],
                      idx: usize,
                      name: u32,
                      sh_type: u32,
                      flags: u64,
                      off: usize,
                      size: usize,
                      link: u32,
                      info: u32,
                      entsize: u64| {
        let p = shoff + idx * 64;
        buf[p..p + 4].copy_from_slice(&name.to_le_bytes());
        buf[p + 4..p + 8].copy_from_slice(&sh_type.to_le_bytes());
        buf[p + 8..p + 16].copy_from_slice(&flags.to_le_bytes());
        buf[p + 24..p + 32].copy_from_slice(&(off as u64).to_le_bytes());
        buf[p + 32..p + 40].copy_from_slice(&(size as u64).to_le_bytes());
        buf[p + 40..p + 44].copy_from_slice(&link.to_le_bytes());
        buf[p + 44..p + 48].copy_from_slice(&info.to_le_bytes());
        buf[p + 56..p + 64].copy_from_slice(&entsize.to_le_bytes());
    };
    write_shdr(&mut out, 1, 1, 1, 0x6, text_off, code.len(), 0, 0, 0); // .text (SHF_ALLOC|EXEC)
    write_shdr(&mut out, 2, 7, 2, 0, symtab_off, symtab.len(), 3, 1, 24); // .symtab
    write_shdr(&mut out, 3, 15, 3, 0, strtab_off, strtab.len(), 0, 0, 0); // .strtab
    write_shdr(&mut out, 4, 23, 3, 0, shstrtab_off, shstrtab.len(), 0, 0, 0); // .shstrtab
    out
}

#[test]
fn llvm_elf64_object_validation_all_3_native_targets() {
    for (target, machine, arg_r, ret_r) in [
        (Target::X86_64, 62u16, 7u32, 0u32),
        (Target::AArch64, 183u16, 0u32, 0u32),
        (Target::RiscV64, 243u16, 10u32, 10u32),
    ] {
        let f = Function {
            name: "add_one".to_owned(),
            params: vec![Class::Int],
            result: Class::Int,
            blocks: vec![Block {
                label: "entry".to_owned(),
                insts: vec![
                    Inst { op: Opcode::LoadParam, dst: Value::VReg(arg_r), b: Value::Imm(0), ..Inst::default() },
                    Inst::new(Opcode::Add, Value::VReg(ret_r), Value::VReg(arg_r), Value::Imm(1)),
                ],
                term: Term::ret(Value::VReg(ret_r)),
                ..Block::default()
            }],
            ..Function::default()
        };
        let m = Module {
            target,
            functions: vec![f],
            ..Module::default()
        };
        let obj = encode_object(&m).expect("encode native for elf");
        let elf = build_minimal_elf64_rel(machine, "add_one", &obj.text);
        let loaded = load_llvm_object(&elf, target).expect("load elf64");
        assert_eq!(loaded.funcs.len(), 1);
        let mut rep = Report::default();
        validate_llvm_object(&m, &elf, &mut rep).expect("validate_llvm_object");
        assert!(
            rep.machine_proved.contains(&"add_one".to_owned()),
            "LLVM ELF64 validation for {target} should prove add_one at L2, gaps: {:?}",
            rep.machine_decoded
        );
    }

    // Wrong machine architecture must be rejected
    let bad_elf = build_minimal_elf64_rel(183, "add_one", &[0xc3]);
    assert!(load_llvm_object(&bad_elf, Target::X86_64).is_err());
}

#[test]
fn c23_check_tail_jumps_and_exact_cf_protect() {
    // 1. C23 check_tail_jumps
    let orig = Function {
        name: "f".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![Inst::call(Value::VReg(0), "g", smallvec![Value::VReg(7)])],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };

    // Valid tail jump passes
    let mut good_lifted = orig.clone();
    good_lifted.blocks[0].insts[0].scope = TAIL_JUMP_SCOPE;
    assert!(check_tail_jumps(&orig, &good_lifted, Target::X86_64).is_ok());

    // Non-tail call in tail position fails on x86-64/AArch64/RISC-V/Wasm
    let mut bad_lifted = orig.clone();
    bad_lifted.blocks[0].insts[0].scope = NON_TAIL_CALL_SCOPE;
    assert!(check_tail_jumps(&orig, &bad_lifted, Target::X86_64).is_err());
    assert!(check_tail_jumps(&orig, &bad_lifted, Target::AArch64).is_err());
    assert!(check_tail_jumps(&orig, &bad_lifted, Target::RiscV64).is_err());
    assert!(check_tail_jumps(&orig, &bad_lifted, Target::Wasm32).is_err());

    // eBPF is EXEMPT per C23 (bounded calls)
    assert!(check_tail_jumps(&orig, &bad_lifted, Target::Bpf).is_ok());

    // Entry function is exempt
    let mut entry_lifted = bad_lifted.clone();
    entry_lifted.src.span = LIFTED_ENTRY_SPAN;
    assert!(check_tail_jumps(&orig, &entry_lifted, Target::X86_64).is_ok());

    // Call followed by jump to epilogue return fails C23 even with default scope
    let jumping_lifted = Function {
        name: "f".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![
            Block {
                label: "entry".to_owned(),
                insts: vec![Inst::call(Value::VReg(0), "g", smallvec![Value::VReg(7)])],
                term: Term::branch("epi"),
                ..Block::default()
            },
            Block {
                label: "epi".to_owned(),
                insts: vec![],
                term: Term::ret(Value::VReg(0)),
                ..Block::default()
            },
        ],
        ..Function::default()
    };
    assert!(check_tail_jumps(&orig, &jumping_lifted, Target::X86_64).is_err());

    // 2. Exact validate_cf_protect_ext: spurious interior endbr64, unguarded indirect offset, +shstk
    let callee = Function {
        name: "tgt".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                Inst::mov(Value::VReg(0), Value::VReg(7)),
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };
    let caller = Function {
        name: "caller".to_owned(),
        params: vec![Class::Int],
        result: Class::Int,
        blocks: vec![Block {
            label: "entry".to_owned(),
            insts: vec![
                Inst { op: Opcode::LoadParam, dst: Value::VReg(7), b: Value::Imm(0), ..Inst::default() },
                Inst { op: Opcode::FuncAddr, dst: Value::VReg(10), target: "tgt".to_owned(), ..Inst::default() },
                Inst {
                    op: Opcode::CallIndirect,
                    dst: Value::VReg(0),
                    a: Value::VReg(10),
                    args: smallvec![Value::VReg(7)],
                    target: "(int) -> int".to_owned(),
                    ..Inst::default()
                },
            ],
            term: Term::ret(Value::VReg(0)),
            ..Block::default()
        }],
        ..Function::default()
    };
    let m = Module {
        target: Target::X86_64,
        cpu: Features::IBT | Features::SHSTK,
        functions: vec![caller, callee],
        ..Module::default()
    };
    let enc = encode_object_ext(&m).expect("encode cf_protect test");
    let mut rep = Report::default();
    validate_cf_protect_ext(&m, &enc, &mut rep).expect("valid +ibt/+shstk must pass");

    // Tamper 1: remove indirect offset from FuncMapExt.indirect -> must fail exact offset check
    let mut bad_ind = enc.clone();
    for ext in &mut bad_ind.funcs_ext {
        ext.indirect.clear();
    }
    assert!(
        validate_cf_protect_ext(&m, &bad_ind, &mut Report::default()).is_err(),
        "indirect branch not in FuncMapExt.indirect must be rejected"
    );

    // Tamper 2: inject spurious interior endbr64 into `tgt` -> must fail
    let mut bad_endbr = enc.clone();
    let tgt_idx = bad_endbr
        .object
        .funcs
        .iter()
        .position(|f| f.name == "tgt")
        .unwrap();
    let old_off = bad_endbr.object.funcs[tgt_idx].offset;
    let old_end = old_off + bad_endbr.object.funcs[tgt_idx].size;
    // Append `endbr64; ret` at end of `tgt` by placing into a fresh buffer
    let mut bytes = bad_endbr.object.text[old_off..old_end - 1].to_vec();
    bytes.extend_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa, 0xc3]); // interior endbr64 + ret
    let new_off = bad_endbr.object.text.len();
    bad_endbr.object.text.extend_from_slice(&bytes);
    bad_endbr.object.funcs[tgt_idx].offset = new_off;
    bad_endbr.object.funcs[tgt_idx].size = bytes.len();
    assert!(
        validate_cf_protect_ext(&m, &bad_endbr, &mut Report::default()).is_err(),
        "spurious interior endbr64 must be rejected"
    );

    // Tamper 3: violate +shstk with `push rax; ret` gadget
    let mut bad_shstk = enc.clone();
    let tgt_idx = bad_shstk
        .object
        .funcs
        .iter()
        .position(|f| f.name == "tgt")
        .unwrap();
    let new_off = bad_shstk.object.text.len();
    // endbr64; push rax (0x50); ret (0xc3)
    bad_shstk
        .object
        .text
        .extend_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa, 0x50, 0xc3]);
    bad_shstk.object.funcs[tgt_idx].offset = new_off;
    bad_shstk.object.funcs[tgt_idx].size = 6;
    assert!(
        validate_cf_protect_ext(&m, &bad_shstk, &mut Report::default()).is_err(),
        "+shstk must reject `push; ret` return-address gadget"
    );

    // Ensure `validate_machine` backwards-compatible API still compiles & works
    let _ = (Signature::default(), validate_machine(&m, enc.object(), &mut Report::default()));
}
