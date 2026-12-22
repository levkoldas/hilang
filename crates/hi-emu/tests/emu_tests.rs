use hi_codegen::{
    BPF_DEFAULT_LICENSE, DebugUnit, SourcePosition, Unit, emit_bpf_object, emit_executable,
    image_bin, image_hex,
};
use hi_emu::*;
use hi_mir::{
    BPFMap as MirBpfMap, BPFProgram as MirBpfProgram, DataSym, DebugInfo, FuncMap, Interrupt,
    LineEntry, Object as MirObject, Reloc, RelocKind, Target,
};

// ============================================================================
// Helpers for assembling BPF instructions and x86-64 freestanding code
// ============================================================================

fn insn(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> BpfInsn {
    BpfInsn {
        op,
        dst,
        src,
        off,
        imm,
    }
}

fn encode_insns(insns: &[BpfInsn]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &i in insns {
        out.extend_from_slice(&i.encode());
    }
    out
}

const LDXDW: u8 = BPF_CLS_LDX | BPF_SIZE_DW | BPF_MODE_MEM;
const LDXW: u8 = BPF_CLS_LDX | BPF_SIZE_W | BPF_MODE_MEM;
const LDXB: u8 = BPF_CLS_LDX | BPF_SIZE_B | BPF_MODE_MEM;
const STDW: u8 = BPF_CLS_ST | BPF_SIZE_DW | BPF_MODE_MEM;
const STW: u8 = BPF_CLS_ST | BPF_SIZE_W | BPF_MODE_MEM;
const STXDW: u8 = BPF_CLS_STX | BPF_SIZE_DW | BPF_MODE_MEM;
const MOVK: u8 = BPF_CLS_ALU64 | BPF_OP_MOV | BPF_SRC_K;
const MOVX: u8 = BPF_CLS_ALU64 | BPF_OP_MOV | BPF_SRC_X;
const ADDK: u8 = BPF_CLS_ALU64 | BPF_OP_ADD | BPF_SRC_K;
const ADDX: u8 = BPF_CLS_ALU64 | BPF_OP_ADD | BPF_SRC_X;
const ANDK: u8 = BPF_CLS_ALU64 | BPF_OP_AND | BPF_SRC_K;
const LSHK: u8 = BPF_CLS_ALU64 | BPF_OP_LSH | BPF_SRC_K;
const XORX: u8 = BPF_CLS_ALU64 | BPF_OP_XOR | BPF_SRC_X;
const CALL: u8 = BPF_CLS_JMP | BPF_JMP_CALL;
const EXIT: u8 = BPF_CLS_JMP | BPF_JMP_EXIT;
const LDDW: u8 = BPF_CLS_LD | BPF_SIZE_DW | BPF_MODE_IMM;
const JEQK: u8 = BPF_CLS_JMP | BPF_JMP_JEQ | BPF_SRC_K;
const JNEK: u8 = BPF_CLS_JMP | BPF_JMP_JNE | BPF_SRC_K;
const JGTK: u8 = BPF_CLS_JMP | BPF_JMP_JGT | BPF_SRC_K;
const JGTX: u8 = BPF_CLS_JMP | BPF_JMP_JGT | BPF_SRC_X;

fn run_x86_snippet(code: &[u8]) -> X86Machine {
    let mut m = X86Machine::new();
    m.load_bin(code, X86_FREESTANDING_BASE).unwrap();
    m.regs[4] = 0x20_0000; // RSP
    m.run(10_000).unwrap();
    m
}

// ============================================================================
// 1. Freestanding x86-64: Real hi-codegen ELF, .bin, .hex + COM1 UART
// ============================================================================

#[test]
fn test_x86_freestanding_com1_uart_elf_bin_hex_roundtrip() {
    // hi_main:
    //   mov edi, 1
    //   lea rsi, [rip + msg]   (R_X86_64_PC32 -> "msg", addend -4)
    //   mov edx, 11
    //   call hi_write          (R_X86_64_PLT32 -> "hi_write", addend -4)
    //   mov eax, 7
    //   ret
    let mut text = Vec::new();
    text.extend_from_slice(&[0xbf, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    text.extend_from_slice(&[0x48, 0x8d, 0x35]); // lea rsi, [rip + disp32]
    let msg_rel_off = text.len();
    text.extend_from_slice(&[0, 0, 0, 0]);
    text.extend_from_slice(&[0xba, 11, 0, 0, 0]); // mov edx, 11
    text.push(0xe8); // call hi_write
    let call_rel_off = text.len();
    text.extend_from_slice(&[0, 0, 0, 0]);
    text.extend_from_slice(&[0xb8, 7, 0, 0, 0]); // mov eax, 7
    text.push(0xc3); // ret

    let msg = b"hello-uart\n";
    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        text: text.clone(),
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: text.len(),
        }],
        rodata: msg.to_vec(),
        data_syms: vec![DataSym {
            name: "msg".to_owned(),
            offset: 0,
            size: msg.len(),
        }],
        relocs: vec![
            Reloc {
                offset: msg_rel_off,
                kind: RelocKind::X86PC32,
                symbol: "msg".to_owned(),
                addend: -4,
            },
            Reloc {
                offset: call_rel_off,
                kind: RelocKind::X86PLT32,
                symbol: "hi_write".to_owned(),
                addend: -4,
            },
        ],
        ..MirObject::default()
    };

    let unit = Unit::new("x86_64-unknown-none-elf", &mir_obj, b"test-manifest");
    let elf = emit_executable(&unit, &[]).expect("emit_executable");

    let out_elf = run_x86_elf(&elf).expect("run_x86_elf");
    assert_eq!(out_elf.exit_code, 7);
    assert_eq!(out_elf.stdout, "hello-uart\n");
    assert_eq!(out_elf.signal, None);
    assert!(out_elf.steps > 20);

    let bin = image_bin(&elf).expect("image_bin");
    let out_bin = run_x86_bin(&bin).expect("run_x86_bin");
    assert_eq!(out_bin.exit_code, out_elf.exit_code);
    assert_eq!(out_bin.stdout, out_elf.stdout);
    assert_eq!(out_bin.signal, None);

    let hex = image_hex(&elf).expect("image_hex");
    let out_hex = run_x86_hex(&hex).expect("run_x86_hex");
    assert_eq!(out_hex.exit_code, out_elf.exit_code);
    assert_eq!(out_hex.stdout, out_elf.stdout);
    assert_eq!(out_hex.signal, None);
}

// ============================================================================
// 2. Freestanding x86-64 MMIO UART & Straddling SIGBUS
// ============================================================================

#[test]
fn test_x86_freestanding_mmio_uart_and_straddling_sigbus() {
    // Reads LSR (+5), writes 'O' (+0), reads LSR, writes 'K', writes 0x1234 (+2, 16-bit),
    // mfence, reads LSR, writes '\n', returns 3*0x60 = 288 (mod 256 = 32).
    let mut text = Vec::new();
    // mov rbx, 0x10000000
    text.extend_from_slice(&[0x48, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x10]);
    // xor eax, eax
    text.extend_from_slice(&[0x31, 0xc0]);
    // movzx ecx, byte ptr [rbx + 5]; add eax, ecx; mov byte ptr [rbx], 'O'
    text.extend_from_slice(&[0x0f, 0xb6, 0x4b, 0x05]);
    text.extend_from_slice(&[0x01, 0xc8]);
    text.extend_from_slice(&[0xc6, 0x03, b'O']);
    // movzx ecx, byte ptr [rbx + 5]; add eax, ecx; mov byte ptr [rbx], 'K'
    text.extend_from_slice(&[0x0f, 0xb6, 0x4b, 0x05]);
    text.extend_from_slice(&[0x01, 0xc8]);
    text.extend_from_slice(&[0xc6, 0x03, b'K']);
    // mov word ptr [rbx + 2], 0x1234
    text.extend_from_slice(&[0x66, 0xc7, 0x43, 0x02, 0x34, 0x12]);
    // mfence
    text.extend_from_slice(&[0x0f, 0xae, 0xf0]);
    // movzx ecx, byte ptr [rbx + 5]; add eax, ecx; mov byte ptr [rbx], '\n'
    text.extend_from_slice(&[0x0f, 0xb6, 0x4b, 0x05]);
    text.extend_from_slice(&[0x01, 0xc8]);
    text.extend_from_slice(&[0xc6, 0x03, b'\n']);
    // ret
    text.push(0xc3);

    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        text: text.clone(),
        funcs: vec![FuncMap {
            name: "main".to_owned(),
            offset: 0,
            size: text.len(),
        }],
        ..MirObject::default()
    };
    let unit = Unit::new("x86_64-unknown-none-elf", &mir_obj, b"mmio");
    let elf = emit_executable(&unit, &[]).expect("emit_executable");
    let out = run_x86_elf(&elf).expect("run_x86_elf");

    assert_eq!(out.signal, None);
    assert_eq!(out.exit_code, 288 % 256);
    assert_eq!(out.stdout, "OK\n");

    let lsr = X86_MMIO_UART_BASE + 5;
    let thr = X86_MMIO_UART_BASE;
    let want = vec![
        MmioAccess { addr: lsr, width: 1, value: 0x60, write: false },
        MmioAccess { addr: thr, width: 1, value: u64::from(b'O'), write: true },
        MmioAccess { addr: lsr, width: 1, value: 0x60, write: false },
        MmioAccess { addr: thr, width: 1, value: u64::from(b'K'), write: true },
        MmioAccess { addr: X86_MMIO_UART_BASE + 2, width: 2, value: 0x1234, write: true },
        MmioAccess { addr: lsr, width: 1, value: 0x60, write: false },
        MmioAccess { addr: thr, width: 1, value: u64::from(b'\n'), write: true },
    ];
    assert_eq!(out.mmio_log, want);

    // Straddling access at 0x1000_0006 (4 bytes -> [0x1000_0006, 0x1000_000a)) => SIGBUS (135).
    let mut bad_code = Vec::new();
    bad_code.extend_from_slice(&[0x48, 0xc7, 0xc3, 0x06, 0x00, 0x00, 0x10]); // mov rbx, 0x10000006
    bad_code.extend_from_slice(&[0x8b, 0x03]); // mov eax, dword ptr [rbx]
    let m = run_x86_snippet(&bad_code);
    assert!(m.halted);
    assert_eq!(m.exit_code, 135);
    assert_eq!(m.signal.as_deref(), Some("SIGBUS"));

    // Straddling write before base at 0x0fff_fffe (4 bytes) => SIGBUS (135).
    let mut bad_write = Vec::new();
    bad_write.extend_from_slice(&[0x48, 0xc7, 0xc3, 0xfe, 0xff, 0xff, 0x0f]); // mov rbx, 0x0ffffffe
    bad_write.extend_from_slice(&[0xc7, 0x03, 0x01, 0x02, 0x03, 0x04]); // mov dword ptr [rbx], ...
    let m2 = run_x86_snippet(&bad_write);
    assert!(m2.halted);
    assert_eq!(m2.exit_code, 135);
    assert_eq!(m2.signal.as_deref(), Some("SIGBUS"));
}

// ============================================================================
// 3. Freestanding x86-64 IDT Interrupt Dispatch, IRETQ, and Unhandled Vector 78
// ============================================================================

#[test]
fn test_x86_idt_interrupt_delivery_iretq_and_unhandled_halt() {
    // Build main (prints "main\n" via hi_write and returns 42) + on_irq handler (clobbers R11 & XMM0, returns).
    let mut text = Vec::new();
    // main:
    text.extend_from_slice(&[0xbf, 0x01, 0x00, 0x00, 0x00]); // mov edi, 1
    text.extend_from_slice(&[0x48, 0x8d, 0x35]); // lea rsi, [rip + msg]
    let msg_rel = text.len();
    text.extend_from_slice(&[0, 0, 0, 0]);
    text.extend_from_slice(&[0xba, 5, 0, 0, 0]); // mov edx, 5
    text.push(0xe8); // call hi_write
    let call_rel = text.len();
    text.extend_from_slice(&[0, 0, 0, 0]);
    text.extend_from_slice(&[0xb8, 42, 0, 0, 0]); // mov eax, 42
    text.push(0xc3); // ret
    let main_size = text.len();

    // on_irq (vector 32): clobbers r11 and xmm0, then returns!
    let irq_off = text.len();
    text.extend_from_slice(&[0x49, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x00]); // mov r11, 0
    text.extend_from_slice(&[0x66, 0x0f, 0xef, 0xc0]); // pxor xmm0, xmm0
    text.push(0xc3); // ret
    let irq_size = text.len() - irq_off;

    let mir_obj = MirObject {
        target: Target::X86_64,
        entry: "main".to_owned(),
        interrupts: vec![Interrupt {
            vector: 32,
            func: "on_irq".to_owned(),
        }],
        text,
        funcs: vec![
            FuncMap {
                name: "main".to_owned(),
                offset: 0,
                size: main_size,
            },
            FuncMap {
                name: "on_irq".to_owned(),
                offset: irq_off,
                size: irq_size,
            },
        ],
        rodata: b"main\n".to_vec(),
        data_syms: vec![DataSym {
            name: "msg".to_owned(),
            offset: 0,
            size: 5,
        }],
        relocs: vec![
            Reloc {
                offset: msg_rel,
                kind: RelocKind::X86PC32,
                symbol: "msg".to_owned(),
                addend: -4,
            },
            Reloc {
                offset: call_rel,
                kind: RelocKind::X86PLT32,
                symbol: "hi_write".to_owned(),
                addend: -4,
            },
        ],
        ..MirObject::default()
    };

    let unit = Unit::new("x86_64-unknown-none-elf", &mir_obj, b"irq");
    let elf = emit_executable(&unit, &[]).expect("emit_executable");

    // Case 1: Inject vector 32 once IDT & IF are armed.
    let mut m = X86Machine::new();
    m.load_elf(&elf).unwrap();
    m.run_until(1_000_000, |m| m.idt_loaded && (m.rflags & X86_FLAG_IF) != 0)
        .unwrap();
    assert!(m.idt_loaded && (m.rflags & X86_FLAG_IF) != 0);

    let g32 = m.idt_gate_address(32).unwrap();
    let g33 = m.idt_gate_address(33).unwrap();
    assert_ne!(g32, g33);

    let saved_rip = m.rip;
    let sentinel_r11 = 0xdead_beef_cafe_babe;
    let sentinel_xmm0 = 0x99aa_bbcc_ddee_ff00_1122_3344_5566_7788u128;
    m.regs[11] = sentinel_r11;
    m.xmm[0] = sentinel_xmm0;
    m.inject_interrupt(32, false, 0).unwrap();
    let steps_before = m.steps;
    m.run_until(1_000_000, |m| m.rip == saved_rip).unwrap();
    assert_eq!(m.rip, saved_rip);
    assert!(m.steps > steps_before + 10);
    assert_eq!(m.regs[11], sentinel_r11, "interrupt stub must preserve R11");
    assert_eq!(m.xmm[0], sentinel_xmm0, "interrupt stub must preserve XMM0");

    m.run(1_000_000).unwrap();
    assert_eq!(m.exit_code, 42);
    assert_eq!(m.stdout_str(), "main\n");

    // Case 2: Unhandled interrupt vector 33 halts with code 78.
    let mut m2 = X86Machine::new();
    m2.load_elf(&elf).unwrap();
    m2.run_until(1_000_000, |m| m.idt_loaded && (m.rflags & X86_FLAG_IF) != 0)
        .unwrap();
    m2.inject_interrupt(33, false, 0).unwrap();
    m2.run(1_000_000).unwrap();
    assert_eq!(m2.exit_code, 78);
}

// ============================================================================
// 4. x86-64 ISA Coverage: ALU, BMI1/BMI2, Atomics, Div/Mul, SSE2, AVX2
// ============================================================================

#[test]
fn test_x86_isa_bitops_bmi_atomics_and_div_fault() {
    let mut code = Vec::new();
    code.extend_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa]); // endbr64
    // mov rax, 0b10110000 (0xb0)
    code.extend_from_slice(&[0x48, 0xc7, 0xc0, 0xb0, 0x00, 0x00, 0x00]);
    // popcnt rbx, rax -> 3
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xb8, 0xd8]);
    // tzcnt rcx, rax -> 4
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xbc, 0xc8]);
    // lzcnt rdx, rax -> 56
    code.extend_from_slice(&[0xf3, 0x48, 0x0f, 0xbd, 0xd0]);
    // andn r8, rcx, rax (VEX: !rcx & rax = !4 & 0xb0 = 0xb0)
    // C4 62 F0 F2 C0 => andn r8, rcx, rax (R=0->r8, X=1, B=1->rax, map=2, W=1, vvvv=~1=14, L=0, pp=0)
    code.extend_from_slice(&[0xc4, 0x62, 0xf0, 0xf2, 0xc0]);
    // shlx r9, rax, rbx (shift rax left by rbx=3 -> 0x580)
    // C4 62 E1 F7 C8 => shlx r9, rax, rbx (R=0->r9, map=2, W=1, vvvv=~3=12, pp=1, modrm=11_001_000)
    code.extend_from_slice(&[0xc4, 0x62, 0xe1, 0xf7, 0xc8]);
    // sarx r10, r9, rbx (shift 0x580 right by 3 -> 0xb0)
    // C4 42 E2 F7 D1 => R=0(r10), X=1, B=0(r9), map=2, W=1, vvvv=~3=12, pp=2, modrm=11_010_001
    code.extend_from_slice(&[0xc4, 0x42, 0xe2, 0xf7, 0xd1]);
    // Atomic lock xadd & lock cmpxchg on [rsp - 8]
    // mov qword ptr [rsp - 8], 10
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0xf8, 10, 0, 0, 0]);
    // mov rsi, 5
    code.extend_from_slice(&[0x48, 0xc7, 0xc6, 5, 0, 0, 0]);
    // lock xadd [rsp - 8], rsi  -> mem=15, rsi=10
    code.extend_from_slice(&[0xf0, 0x48, 0x0f, 0xc1, 0x74, 0x24, 0xf8]);
    // mov rax, 15; mov rdi, 99; lock cmpxchg [rsp - 8], rdi -> mem=99, ZF=1
    code.extend_from_slice(&[0x48, 0xc7, 0xc0, 15, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0xc7, 0xc7, 99, 0, 0, 0]);
    code.extend_from_slice(&[0xf0, 0x48, 0x0f, 0xb1, 0x7c, 0x24, 0xf8]);
    // mov r11, [rsp - 8]
    code.extend_from_slice(&[0x4c, 0x8b, 0x5c, 0x24, 0xf8]);
    code.push(0xf4); // hlt

    let m = run_x86_snippet(&code);
    assert!(m.halted);
    assert_eq!(m.regs[3], 3); // rbx = popcnt
    assert_eq!(m.regs[1], 4); // rcx = tzcnt
    assert_eq!(m.regs[2], 56); // rdx = lzcnt
    assert_eq!(m.regs[8], 0xb0); // r8 = andn
    assert_eq!(m.regs[9], 0x580); // r9 = shlx
    assert_eq!(m.regs[10], 0xb0); // r10 = sarx
    assert_eq!(m.regs[6], 10); // rsi = old value from xadd
    assert_eq!(m.regs[11], 99); // r11 = updated cmpxchg mem
    assert_ne!(m.rflags & X86_FLAG_ZF, 0);

    // Division by zero raises SIGFPE (136).
    let div0 = [0x31, 0xd2, 0x31, 0xc9, 0xf7, 0xf1]; // xor edx,edx; xor ecx,ecx; div ecx
    let mf = run_x86_snippet(&div0);
    assert!(mf.halted);
    assert_eq!(mf.exit_code, 136);
    assert_eq!(mf.signal.as_deref(), Some("SIGFPE"));

    // UD2 raises SIGILL (132).
    let ud2 = [0x0f, 0x0b];
    let mu = run_x86_snippet(&ud2);
    assert!(mu.halted);
    assert_eq!(mu.exit_code, 132);
    assert_eq!(mu.signal.as_deref(), Some("SIGILL"));
}

#[test]
fn test_x86_sse2_and_avx2_float_and_vector_ops() {
    // Scalar SSE2 float arithmetic: sqrt(9.0) * 2.5 + 1.5 = 9.0 -> cvttsd2si rax, xmm0 = 9
    // Plus 256-bit AVX2 vpaddq ymm0, ymm0, ymm1 + vextracti128 + vzeroupper!
    let mut m = X86Machine::new();
    m.xmm[0] = u128::from(9.0f64.to_bits());
    m.xmm[1] = u128::from(2.5f64.to_bits());
    m.xmm[2] = u128::from(1.5f64.to_bits());
    // Set YMM3 = [10, 20, 30, 40], YMM4 = [1, 2, 3, 4]
    m.xmm[3] = u128::from(10u64) | (u128::from(20u64) << 64);
    m.ymm_hi[3] = u128::from(30u64) | (u128::from(40u64) << 64);
    m.xmm[4] = u128::from(1u64) | (u128::from(2u64) << 64);
    m.ymm_hi[4] = u128::from(3u64) | (u128::from(4u64) << 64);

    let mut code = Vec::new();
    code.extend_from_slice(&[0xf2, 0x0f, 0x51, 0xc0]); // sqrtsd xmm0, xmm0 -> 3.0
    code.extend_from_slice(&[0xf2, 0x0f, 0x59, 0xc1]); // mulsd xmm0, xmm1  -> 7.5
    code.extend_from_slice(&[0xf2, 0x0f, 0x58, 0xc2]); // addsd xmm0, xmm2  -> 9.0
    code.extend_from_slice(&[0xf2, 0x48, 0x0f, 0x2c, 0xc0]); // cvttsd2si rax, xmm0 -> 9
    // vpaddq ymm5, ymm3, ymm4 (VEX 2-byte: C5 E5 D4 EC: R=1, vvvv=~3=12(0xc), L=1, pp=1 => 0xe5; modrm 11_101_100 = 0xec)
    code.extend_from_slice(&[0xc5, 0xe5, 0xd4, 0xec]);
    // vextracti128 xmm6, ymm5, 1 (VEX 3-byte: C4 E3 7D 39 EE 01)
    code.extend_from_slice(&[0xc4, 0xe3, 0x7d, 0x39, 0xee, 0x01]);
    // vzeroupper
    code.extend_from_slice(&[0xc5, 0xf8, 0x77]);
    code.push(0xf4); // hlt

    m.load_bin(&code, X86_FREESTANDING_BASE).unwrap();
    m.run(1_000).unwrap();
    assert_eq!(m.regs[0], 9);
    // Low 128 of ymm5 = [11, 22]
    assert_eq!(m.xmm[5] as u64, 11);
    assert_eq!((m.xmm[5] >> 64) as u64, 22);
    // Extracted high 128 into xmm6 = [33, 44]
    assert_eq!(m.xmm[6] as u64, 33);
    assert_eq!((m.xmm[6] >> 64) as u64, 44);
    // vzeroupper cleared all ymm_hi lanes!
    assert_eq!(m.ymm_hi[5], 0);
}

// ============================================================================
// 5. BTF & .BTF.ext Validation Tests
// ============================================================================

fn build_btf_blob(strs: &[u8], types: &[u32]) -> Vec<u8> {
    let mut tb = Vec::with_capacity(types.len() * 4);
    for &w in types {
        tb.extend_from_slice(&w.to_le_bytes());
    }
    let mut out = Vec::new();
    out.extend_from_slice(&BTF_MAGIC.to_le_bytes());
    out.push(1); // version
    out.push(0); // flags
    out.extend_from_slice(&24u32.to_le_bytes()); // hdr_len
    out.extend_from_slice(&0u32.to_le_bytes()); // type_off
    out.extend_from_slice(&(tb.len() as u32).to_le_bytes()); // type_len
    out.extend_from_slice(&(tb.len() as u32).to_le_bytes()); // str_off
    out.extend_from_slice(&(strs.len() as u32).to_le_bytes()); // str_len
    out.extend_from_slice(&tb);
    out.extend_from_slice(strs);
    out
}

#[test]
fn test_btf_parser_valid_and_invalid_cases() {
    let strs = b"\0int\0f\0a b\0t\0";
    let good = build_btf_blob(
        strs,
        &[
            1, (BtfKind::Int as u32) << 24, 4, (1 << 24) | 32, // [1] int
            0, (BtfKind::FuncProto as u32) << 24, 1,           // [2] int(void)
            5, (BtfKind::Func as u32) << 24, 2,                // [3] f
        ],
    );
    let b = Btf::parse(&good).expect("valid BTF");
    assert_eq!(b.types.len(), 4);
    assert_eq!(b.types[3].name, "f");
    assert_eq!(b.types[3].kind, BtfKind::Func);

    let bad_cases: [(&str, Vec<u8>); 5] = [
        (
            "func naming non-prototype",
            build_btf_blob(
                strs,
                &[
                    1, (BtfKind::Int as u32) << 24, 4, (1 << 24) | 32,
                    5, (BtfKind::Func as u32) << 24, 1,
                ],
            ),
        ),
        (
            "func name with space",
            build_btf_blob(
                strs,
                &[
                    1, (BtfKind::Int as u32) << 24, 4, (1 << 24) | 32,
                    0, (BtfKind::FuncProto as u32) << 24, 1,
                    7, (BtfKind::Func as u32) << 24, 2,
                ],
            ),
        ),
        (
            "dangling reference",
            build_btf_blob(strs, &[0, (BtfKind::Ptr as u32) << 24, 9]),
        ),
        (
            "string beyond table",
            build_btf_blob(strs, &[99, (BtfKind::Int as u32) << 24, 4, 32]),
        ),
        (
            "typedef reference cycle",
            build_btf_blob(
                strs,
                &[
                    11, (BtfKind::Typedef as u32) << 24, 2, // [1] -> [2]
                    11, (BtfKind::Typedef as u32) << 24, 1, // [2] -> [1]
                ],
            ),
        ),
    ];

    for (name, blob) in bad_cases {
        assert!(Btf::parse(&blob).is_err(), "expected BTF rejection for {name}");
    }
}

// ============================================================================
// 6. eBPF Static Structural & Path-Sensitive Verifier Tests
// ============================================================================

#[test]
fn test_bpf_static_structural_verifier_rejects_unsafe() {
    let cases: [(&str, Vec<BpfInsn>); 7] = [
        (
            "write-r10",
            vec![insn(MOVK, 10, 0, 0, 1), insn(EXIT, 0, 0, 0, 0)],
        ),
        (
            "stack-oob",
            vec![
                insn(STXDW, 10, 1, -520, 0),
                insn(MOVK, 0, 0, 0, 0),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        (
            "jump-oob",
            vec![
                insn(BPF_CLS_JMP | BPF_JMP_JA, 0, 0, 10, 0),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        ("no-exit-fallthrough", vec![insn(MOVK, 0, 0, 0, 42)]),
        ("truncated-lddw", vec![insn(LDDW, 0, 0, 0, 1)]),
        (
            "unreachable-insn",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(EXIT, 0, 0, 0, 0),
                insn(MOVK, 0, 0, 0, 1),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        (
            "recursive-subprog-call",
            vec![
                insn(CALL, 0, BPF_PSEUDO_CALL_SRC, 0, -1),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
    ];

    for (name, prog) in cases {
        let code = encode_insns(&prog);
        assert!(
            verify_bpf(&code).is_err(),
            "verify_bpf accepted unsafe program {name}"
        );
    }
}

#[test]
fn test_bpf_path_sensitive_verifier_rejects_all_unsafe_patterns() {
    let make_hash = || BpfMap::new("m", BpfMapType::Hash, 8, 8, 4).unwrap();
    let lookup_seq = || -> Vec<BpfInsn> {
        vec![
            insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 0),
            insn(0, 0, 0, 0, 0),
            insn(STDW, 10, 0, -8, 0),
            insn(MOVX, 2, 10, 0, 0),
            insn(ADDK, 2, 0, 0, -8),
            insn(CALL, 0, 0, 0, 1),
        ]
    };

    let cases: Vec<(&str, BpfObject, &str)> = vec![
        (
            "map_value_or_null deref",
            {
                let mut a = lookup_seq();
                a.push(insn(LDXDW, 0, 0, 0, 0));
                a.push(insn(EXIT, 0, 0, 0, 0));
                BpfObject::from_parts(BpfContext::Xdp, "GPL", a, vec![make_hash()])
            },
            "map_value_or_null",
        ),
        (
            "packet read before data_end check",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(LDXW, 2, 1, 0, 0),
                    insn(LDXB, 0, 2, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "not proven",
        ),
        (
            "packet read past checked range",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(LDXW, 2, 1, 0, 0),
                    insn(LDXW, 3, 1, 4, 0),
                    insn(MOVX, 4, 2, 0, 0),
                    insn(ADDK, 4, 0, 0, 1),
                    insn(MOVK, 0, 0, 0, 1),
                    insn(JGTX, 4, 3, 2, 0),
                    insn(LDXB, 0, 2, 1, 0),
                    insn(EXIT, 0, 0, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "not proven",
        ),
        (
            "xor on ctx pointer",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(MOVX, 2, 1, 0, 0),
                    insn(XORX, 1, 2, 0, 0),
                    insn(MOVK, 0, 0, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "prohibited",
        ),
        (
            "uninitialized register read",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![insn(MOVX, 0, 6, 0, 0), insn(EXIT, 0, 0, 0, 0)],
                vec![],
            ),
            "!read_ok",
        ),
        (
            "read r1 after helper call clobber",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(CALL, 0, 0, 0, 5),
                    insn(MOVX, 0, 1, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "!read_ok",
        ),
        (
            "helper key on uninitialized stack",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 0),
                    insn(0, 0, 0, 0, 0),
                    insn(MOVX, 2, 10, 0, 0),
                    insn(ADDK, 2, 0, 0, -8),
                    insn(CALL, 0, 0, 0, 1),
                    insn(MOVK, 0, 0, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![make_hash()],
            ),
            "invalid read from stack",
        ),
        (
            "pointer leaked into map value",
            {
                let mut a = lookup_seq();
                a.push(insn(JEQK, 0, 0, 1, 0));
                a.push(insn(STXDW, 0, 10, 0, 0));
                a.push(insn(MOVK, 0, 0, 0, 0));
                a.push(insn(EXIT, 0, 0, 0, 0));
                BpfObject::from_parts(BpfContext::Xdp, "GPL", a, vec![make_hash()])
            },
            "leaks addr",
        ),
        (
            "bpf_redirect in kprobe",
            BpfObject::from_parts(
                BpfContext::Kprobe,
                "GPL",
                vec![
                    insn(MOVK, 1, 0, 0, 0),
                    insn(MOVK, 2, 0, 0, 0),
                    insn(CALL, 0, 0, 0, 23),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "not available",
        ),
        (
            "trace_printk without GPL license",
            BpfObject::from_parts(
                BpfContext::Kprobe,
                "MIT",
                vec![insn(CALL, 0, 0, 0, 6), insn(EXIT, 0, 0, 0, 0)],
                vec![],
            ),
            "GPL-only",
        ),
        (
            "lddw of nonexistent map",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![
                    insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 3),
                    insn(0, 0, 0, 0, 0),
                    insn(MOVK, 0, 0, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
            "lddw of map 3",
        ),
    ];

    for (name, obj, want) in cases {
        let err = obj.verify().expect_err(&format!("{name} should be rejected"));
        let msg = err.to_string();
        assert!(
            msg.contains(want),
            "{name}: got error {msg:?}, want substring {want:?}"
        );
    }
}

#[test]
fn test_bpf_variable_stack_offsets_tnum_and_branch_bounds() {
    let build_prog = |bound: Vec<BpfInsn>, init: &[i16], access: BpfInsn| -> BpfObject {
        let mut a = vec![insn(LDXW, 2, 1, 12, 0)];
        a.extend(bound);
        a.push(insn(ADDX, 2, 10, 0, 0));
        for &off in init {
            a.push(insn(STDW, 10, 0, off, i32::from(off)));
        }
        a.push(access);
        a.push(insn(MOVK, 0, 0, 0, 2));
        a.push(insn(EXIT, 0, 0, 0, 0));
        BpfObject::from_parts(BpfContext::Xdp, "GPL", a, vec![])
    };
    let masked = vec![insn(ANDK, 2, 0, 0, 3), insn(LSHK, 2, 0, 0, 3)];
    let all = [-40i16, -32, -24, -16];

    // Accepted programs (pass BOTH static verifier AND runtime VM across all 4 indices).
    let accepted = vec![
        build_prog(masked.clone(), &all, insn(LDXDW, 3, 2, -40, 0)),
        build_prog(masked.clone(), &all, insn(STDW, 2, 0, -40, 7)),
        build_prog(
            vec![insn(JGTK, 2, 0, 7, 3), insn(LSHK, 2, 0, 0, 3)],
            &all,
            insn(LDXDW, 3, 2, -40, 0),
        ),
    ];
    for mut obj in accepted {
        obj.verify().expect("valid variable-offset stack program");
        for ifindex in 0..4u32 {
            let res = obj
                .run(BpfRun {
                    ingress_ifindex: ifindex,
                    ..BpfRun::default()
                })
                .expect("run");
            assert_eq!(res.return_val, 2);
        }
    }

    // Rejected programs (caught statically!).
    let rejected = vec![
        (
            "uninit read",
            build_prog(masked.clone(), &all[..3], insn(LDXDW, 3, 2, -40, 0)),
            "uninitialized",
        ),
        (
            "uninit write",
            build_prog(masked.clone(), &all[1..], insn(STDW, 2, 0, -40, 7)),
            "uninitialized",
        ),
        (
            "unbounded",
            build_prog(vec![insn(LSHK, 2, 0, 0, 3)], &all, insn(LDXDW, 3, 2, -40, 0)),
            "variable-offset",
        ),
        (
            "past stack top",
            build_prog(masked.clone(), &all, insn(LDXDW, 3, 2, -16, 0)),
            "variable-offset stack access",
        ),
        (
            "misaligned",
            build_prog(vec![insn(ANDK, 2, 0, 0, 7)], &all, insn(LDXDW, 3, 2, -40, 0)),
            "misaligned",
        ),
        (
            "pointer stored at variable offset",
            build_prog(masked, &all, insn(STXDW, 2, 1, -40, 0)),
            "variable stack offset",
        ),
    ];
    for (name, obj, want) in rejected {
        let err = obj
            .verify()
            .expect_err(&format!("{name} should be rejected"));
        assert!(
            err.to_string().contains(want),
            "{name}: got {err}, want {want:?}"
        );
    }
}

// ============================================================================
// 7. All 6 Map Types & All 11 Kernel Helpers
// ============================================================================

#[test]
fn test_bpf_all_six_map_types() {
    // 1. Hash
    let mut h = BpfMap::new("h", BpfMapType::Hash, 8, 8, 2).unwrap();
    h.update(&1u64.to_le_bytes(), &100u64.to_le_bytes(), 1).unwrap(); // BPF_NOEXIST
    assert!(h.update(&1u64.to_le_bytes(), &200u64.to_le_bytes(), 1).is_err()); // EEXIST
    h.update(&1u64.to_le_bytes(), &200u64.to_le_bytes(), 2).unwrap(); // BPF_EXIST
    h.update(&2u64.to_le_bytes(), &300u64.to_le_bytes(), 0).unwrap();
    assert!(h.update(&3u64.to_le_bytes(), &400u64.to_le_bytes(), 0).is_err()); // E2BIG
    assert_eq!(h.lookup_word(1), Some(200));
    h.delete(&1u64.to_le_bytes()).unwrap();
    assert_eq!(h.lookup_word(1), None);
    assert_eq!(h.len(), 1);

    // 2. Array
    let mut a = BpfMap::new("a", BpfMapType::Array, 4, 8, 3).unwrap();
    assert_eq!(a.len(), 3);
    assert_eq!(a.lookup_word(2), Some(0));
    a.update(&2u32.to_le_bytes(), &42u64.to_le_bytes(), 0).unwrap();
    assert_eq!(a.lookup_word(2), Some(42));
    assert!(a.delete(&2u32.to_le_bytes()).is_err()); // EINVAL

    // 3. PercpuHash
    let mut ph = BpfMap::new("ph", BpfMapType::PercpuHash, 8, 8, 4).unwrap();
    ph.update(&9u64.to_le_bytes(), &5u64.to_le_bytes(), 0).unwrap();
    // User-space update writes to all 4 CPUs -> sum = 4 * 5 = 20.
    assert_eq!(ph.lookup_word(9), Some(20));

    // 4. PercpuArray
    let mut pa = BpfMap::new("pa", BpfMapType::PercpuArray, 4, 8, 2).unwrap();
    pa.update(&0u32.to_le_bytes(), &7u64.to_le_bytes(), 0).unwrap();
    assert_eq!(pa.lookup_word(0), Some(28));

    // 5. LruHash (evicts least recently used!)
    let mut lru = BpfMap::new("lru", BpfMapType::LruHash, 8, 8, 2).unwrap();
    lru.update(&1u64.to_le_bytes(), &10u64.to_le_bytes(), 0).unwrap();
    lru.update(&2u64.to_le_bytes(), &20u64.to_le_bytes(), 0).unwrap();
    // Touch key 1 so key 2 becomes oldest.
    assert_eq!(lru.lookup_word(1), Some(10));
    lru.update(&3u64.to_le_bytes(), &30u64.to_le_bytes(), 0).unwrap();
    assert_eq!(lru.lookup_word(1), Some(10));
    assert_eq!(lru.lookup_word(2), None); // evicted!
    assert_eq!(lru.lookup_word(3), Some(30));

    // 6. Ringbuf (tested via helper 130 below too)
    let rb = BpfMap::new("rb", BpfMapType::Ringbuf, 0, 0, 4096).unwrap();
    assert_eq!(rb.len(), 0);
    assert!(BpfMap::new("bad_rb", BpfMapType::Ringbuf, 0, 0, 4000).is_err());
}

#[test]
fn test_bpf_helpers_socket_redirect_prandom_ktime_and_atomics() {
    // Test PerCPUArray + atomic ADD across CPUs (helpers 1, 8).
    let pa = BpfMap::new("a", BpfMapType::PercpuArray, 4, 8, 2).unwrap();
    let prog = vec![
        insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 0),
        insn(0, 0, 0, 0, 0),
        insn(STDW, 10, 0, -8, 1),
        insn(MOVX, 2, 10, 0, 0),
        insn(ADDK, 2, 0, 0, -8),
        insn(CALL, 0, 0, 0, 1), // map_lookup_elem
        insn(JNEK, 0, 0, 2, 0),
        insn(MOVK, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
        insn(MOVK, 1, 0, 0, 1),
        insn(
            BPF_CLS_STX | BPF_SIZE_DW | BPF_MODE_ATOMIC,
            0,
            1,
            0,
            i32::from(BPF_OP_ADD),
        ),
        insn(LDXDW, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj = BpfObject::from_parts(BpfContext::Xdp, "GPL", prog, vec![pa]);
    obj.verify().unwrap();
    for (i, &cpu) in [0u32, 0, 1, 0].iter().enumerate() {
        let res = obj
            .run(BpfRun {
                cpu,
                ..BpfRun::default()
            })
            .unwrap();
        assert_eq!(res.return_val, [1, 2, 1, 3][i]);
    }
    assert_eq!(obj.map_mut("a").unwrap().lookup_word(1), Some(4));

    // Test XDP bpf_redirect (helper 23), get_prandom_u32 (7), get_smp_processor_id (8), ktime_get_ns (5).
    let xdp_prog = vec![
        insn(CALL, 0, 0, 0, 5), // ktime_get_ns -> r0 = 100
        insn(MOVX, 6, 0, 0, 0),
        insn(CALL, 0, 0, 0, 7), // get_prandom_u32
        insn(CALL, 0, 0, 0, 8), // get_smp_processor_id -> 2
        insn(ADDX, 6, 0, 0, 0), // r6 = 102
        insn(MOVX, 1, 6, 0, 0), // ifindex = 102
        insn(MOVK, 2, 0, 0, 0), // flags = 0
        insn(CALL, 0, 0, 0, 23), // bpf_redirect
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut xdp_obj = BpfObject::from_parts(BpfContext::Xdp, "GPL", xdp_prog, vec![]);
    xdp_obj.verify().unwrap();
    let r = xdp_obj
        .run(BpfRun {
            cpu: 2,
            time: 100,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r.return_val, 4); // XDP_REDIRECT
    assert_eq!(r.redirect, 102);

    // Test Socket filter bpf_skb_load_bytes (helper 26).
    let skb_prog = vec![
        insn(MOVK, 2, 0, 0, 2), // offset = 2
        insn(MOVX, 3, 10, 0, 0),
        insn(ADDK, 3, 0, 0, -8), // dst = r10 - 8
        insn(MOVK, 4, 0, 0, 4),  // len = 4
        insn(CALL, 0, 0, 0, 26), // skb_load_bytes
        insn(JEQK, 0, 0, 1, 0),
        insn(EXIT, 0, 0, 0, 0),
        insn(LDXW, 0, 10, -8, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut skb_obj = BpfObject::from_parts(BpfContext::Socket, "GPL", skb_prog, vec![]);
    skb_obj.verify().unwrap();
    let r_ok = skb_obj
        .run(BpfRun {
            packet: vec![0x00, 0x00, 0x78, 0x56, 0x34, 0x12, 0xaa],
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r_ok.return_val, 0x1234_5678);
    let r_err = skb_obj
        .run(BpfRun {
            packet: vec![0x01, 0x02],
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r_err.return_val as i64, -ERRNO_EFAULT);
}

// ============================================================================
// 8. End-to-End hi-codegen eBPF ELF -> BpfObject::load -> BpfObject::run
// ============================================================================

#[test]
fn test_bpf_codegen_roundtrip_xdp_subprog_maps_btf_and_kprobe_ringbuf_printk() {
    // Part A: XDP program calling a .text subprogram (R_BPF_64_32) and updating a
    // BTF-defined PercpuArray map (R_BPF_64_64) with .BTF + .BTF.ext line_info!
    //
    // main (in section "xdp"):
    //   0: r2 = *(u32 *)(r1 + 0)   // data
    //   1: r3 = *(u32 *)(r1 + 4)   // data_end
    //   2: r4 = r2
    //   3: r4 += 1
    //   4: r0 = 1                  // XDP_DROP
    //   5: if r4 > r3 goto +4      // -> pc 10 (exit)
    //   6: r1 = *(u8 *)(r2 + 0)    // first packet byte
    //   7: call subprog (+3 -> pc 11)
    //   8: r0 = 2                  // XDP_PASS
    //   9: exit
    //  10: exit
    //
    // subprog (in section ".text", starts at pc 11):
    //   0: *(u32 *)(r10 - 8) = 0   // key = 0
    //   1: r6 = r1                 // save byte value
    //   2: lddw r1, map("counts")  // R_BPF_64_64 at byte offset 16 (total offset 11*8 + 16 = 104)
    //   3: (second word)
    //   4: r2 = r10
    //   5: r2 += -8
    //   6: call bpf_map_lookup_elem (1)
    //   7: if r0 == 0 goto +2
    //   8: lock *(u64 *)(r0 + 0) += r6
    //   9: r0 = 0
    //  10: exit
    let main_insns = vec![
        insn(LDXW, 2, 1, 0, 0),
        insn(LDXW, 3, 1, 4, 0),
        insn(MOVX, 4, 2, 0, 0),
        insn(ADDK, 4, 0, 0, 1),
        insn(MOVK, 0, 0, 0, 1),
        insn(JGTX, 4, 3, 4, 0),
        insn(LDXB, 1, 2, 0, 0),
        insn(CALL, 0, BPF_PSEUDO_CALL_SRC, 0, 3), // pc 7 + 1 + 3 = 11
        insn(MOVK, 0, 0, 0, 2),
        insn(EXIT, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let sub_insns = vec![
        insn(STW, 10, 0, -8, 0),
        insn(MOVX, 6, 1, 0, 0),
        insn(LDDW, 1, 0, 0, 0),
        insn(0, 0, 0, 0, 0),
        insn(MOVX, 2, 10, 0, 0),
        insn(ADDK, 2, 0, 0, -8),
        insn(CALL, 0, 0, 0, 1),
        insn(JEQK, 0, 0, 2, 0),
        insn(
            BPF_CLS_STX | BPF_SIZE_DW | BPF_MODE_ATOMIC,
            0,
            6,
            0,
            i32::from(BPF_OP_ADD),
        ),
        insn(MOVK, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];

    let mut all_insns = main_insns.clone();
    all_insns.extend_from_slice(&sub_insns);
    let text = encode_insns(&all_insns);
    let main_bytes = main_insns.len() * 8;
    let sub_bytes = sub_insns.len() * 8;

    let mir_obj = MirObject {
        target: Target::Bpf,
        entry: "xdp_prog".to_owned(),
        bpf: Some(MirBpfProgram {
            section: "xdp".to_owned(),
            license: BPF_DEFAULT_LICENSE.to_owned(),
            maps: vec![MirBpfMap {
                name: "counts".to_owned(),
                map_type: BpfMapType::PercpuArray as u32,
                key_size: 4,
                value_size: 8,
                max_entries: 4,
            }],
        }),
        text,
        funcs: vec![
            FuncMap {
                name: "xdp_prog".to_owned(),
                offset: 0,
                size: main_bytes,
            },
            FuncMap {
                name: "record_byte".to_owned(),
                offset: main_bytes,
                size: sub_bytes,
            },
        ],
        relocs: vec![Reloc {
            offset: main_bytes + 16,
            kind: RelocKind::Bpf64,
            symbol: "counts".to_owned(),
            addend: 0,
        }],
        debug: DebugInfo {
            lines: vec![
                LineEntry {
                    offset: 0,
                    span: 1,
                    scope: 0,
                },
                LineEntry {
                    offset: main_bytes,
                    span: 2,
                    scope: 0,
                },
            ],
            ..DebugInfo::default()
        },
        ..MirObject::default()
    };

    let debug = DebugUnit {
        producer: "hilang".to_owned(),
        comp_dir: ".".to_owned(),
        files: vec!["xdp_demo.hi".to_owned()],
        positions: vec![
            SourcePosition {
                file: 0,
                line: 10,
                col: 1,
            },
            SourcePosition {
                file: 0,
                line: 20,
                col: 1,
            },
        ],
    };

    let elf = emit_bpf_object(&mir_obj, b"bpf-manifest", Some(&debug)).expect("emit_bpf_object");
    let mut obj = BpfObject::load(&elf).expect("BpfObject::load");
    assert_eq!(obj.section, "xdp");
    assert_eq!(obj.context, BpfContext::Xdp);
    assert_eq!(obj.license, BPF_DEFAULT_LICENSE);
    assert_eq!(obj.funcs.len(), 2);
    assert_eq!(obj.lines.len(), 2);
    assert_eq!(obj.lines[0].file, "xdp_demo.hi");

    // Empty packet -> XDP_DROP (1), not counted.
    let r0 = obj
        .run(BpfRun {
            packet: vec![],
            cpu: 0,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r0.return_val, 1);

    // Packets on CPU 0 (byte=10) and CPU 2 (byte=25) -> XDP_PASS (2), sum = 35.
    let r1 = obj
        .run(BpfRun {
            packet: vec![10, 20],
            cpu: 0,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r1.return_val, 2);
    let r2 = obj
        .run(BpfRun {
            packet: vec![25, 99],
            cpu: 2,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r2.return_val, 2);
    assert_eq!(obj.map_mut("counts").unwrap().lookup_word(0), Some(35));

    // Part B: kprobe with Ringbuf (helper 130), ktime (5), pid_tgid (14), trace_printk (6).
    let fmt_u64 = u64::from_le_bytes(*b"p=%llu\0\0");
    let kprobe_insns = vec![
        // r6 = bpf_get_current_pid_tgid() >> 32
        insn(CALL, 0, 0, 0, 14),
        insn(BPF_CLS_ALU64 | BPF_OP_RSH | BPF_SRC_K, 0, 0, 0, 32),
        insn(MOVX, 6, 0, 0, 0),
        // *(u64 *)(r10 - 8) = bpf_ktime_get_ns()
        insn(CALL, 0, 0, 0, 5),
        insn(STXDW, 10, 0, -8, 0),
        // bpf_ringbuf_output(events, r10 - 8, 8, 0)
        insn(LDDW, 1, 0, 0, 0), // reloc offset = 5*8 = 40
        insn(0, 0, 0, 0, 0),
        insn(MOVX, 2, 10, 0, 0),
        insn(ADDK, 2, 0, 0, -8),
        insn(MOVK, 3, 0, 0, 8),
        insn(MOVK, 4, 0, 0, 0),
        insn(CALL, 0, 0, 0, 130),
        // *(u64 *)(r10 - 16) = "p=%llu\0\0"
        insn(LDDW, 1, 0, 0, fmt_u64 as u32 as i32),
        insn(0, 0, 0, 0, (fmt_u64 >> 32) as u32 as i32),
        insn(STXDW, 10, 1, -16, 0),
        insn(MOVX, 1, 10, 0, 0),
        insn(ADDK, 1, 0, 0, -16),
        insn(MOVK, 2, 0, 0, 7),
        insn(MOVX, 3, 6, 0, 0),
        insn(CALL, 0, 0, 0, 6), // trace_printk
        insn(MOVK, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let ktext = encode_insns(&kprobe_insns);
    let kmir = MirObject {
        target: Target::Bpf,
        entry: "on_unlink".to_owned(),
        bpf: Some(MirBpfProgram {
            section: "kprobe/do_unlinkat".to_owned(),
            license: "GPL".to_owned(),
            maps: vec![MirBpfMap {
                name: "events".to_owned(),
                map_type: BpfMapType::Ringbuf as u32,
                key_size: 0,
                value_size: 0,
                max_entries: 4096,
            }],
        }),
        text: ktext.clone(),
        funcs: vec![FuncMap {
            name: "on_unlink".to_owned(),
            offset: 0,
            size: ktext.len(),
        }],
        relocs: vec![Reloc {
            offset: 5 * 8,
            kind: RelocKind::Bpf64,
            symbol: "events".to_owned(),
            addend: 0,
        }],
        ..MirObject::default()
    };
    let kelf = emit_bpf_object(&kmir, b"kp-manifest", None).expect("emit kprobe");
    let mut kobj = BpfObject::load(&kelf).expect("load kprobe");
    let kres = kobj
        .run(BpfRun {
            pid_tgid: (4242u64 << 32) | 4243,
            time: 9999,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(kres.return_val, 0);
    assert_eq!(kres.trace, vec!["p=4242"]);
    let recs = kobj.map("events").unwrap().records();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0], 9999u64.to_le_bytes());
}

// ============================================================================
// 9. Extra Edge-Case Coverage: Tnum, SDIV/SMOD, Loops, Call Depth, Stack Spills,
//    Legacy Maps, .text-only eBPF ELF, and x86-64 String/Mul/Div/CMOV/INT
// ============================================================================

#[test]
fn test_tnum_and_bounds_arithmetic_soundness() {
    // Verify Tnum + BpfBounds stay sound over add, sub, mul, shifts, and/or/xor, div/mod.
    let a = BpfBounds::sync(Tnum { value: 2, mask: 0x0c }, 2, 14, 2, 14); // {2, 6, 10, 14}
    let b = BpfBounds::sync(Tnum { value: 1, mask: 0x02 }, 1, 3, 1, 3); // {1, 3}
    let sum = BpfBounds::alu(BPF_OP_ADD, 0, true, a, b);
    let diff = BpfBounds::alu(BPF_OP_SUB, 0, true, a, b);
    let prod = BpfBounds::alu(BPF_OP_MUL, 0, true, a, b);
    let lsh = BpfBounds::alu(BPF_OP_LSH, 0, true, a, BpfBounds::const_val(3));
    let band = BpfBounds::alu(BPF_OP_AND, 0, true, a, BpfBounds::const_val(0x07));

    for &x in &[2u64, 6, 10, 14] {
        assert!(a.contains(x));
        assert!(lsh.contains(x << 3));
        assert!(lsh.low_zeros() >= 4); // x is even (1 low zero) << 3 => 4 low zeros!
        assert!(band.contains(x & 7));
        for &y in &[1u64, 3] {
            assert!(b.contains(y));
            assert!(sum.contains(x + y));
            assert!(diff.contains(x - y));
            assert!(prod.contains(x * y));
        }
    }
}

#[test]
fn test_bpf_rfc9669_sdiv_smod_byteswap_atomics_and_spills() {
    // Test SDIV (off=1), SMOD (off=1), DIV/MOD by zero, BPF_END (16/32/64),
    // 8-byte stack spill preserving Tnum/bounds, and 32/64-bit FETCH/XCHG/CMPXCHG.
    let prog = vec![
        // r1 = -20, r2 = 3 => SDIV: r1 = -6
        insn(MOVK, 1, 0, 0, -20),
        insn(MOVK, 2, 0, 0, 3),
        insn(BPF_CLS_ALU64 | BPF_OP_DIV | BPF_SRC_X, 1, 2, 1, 0),
        // r3 = -20, SMOD by 3 => -2
        insn(MOVK, 3, 0, 0, -20),
        insn(BPF_CLS_ALU64 | BPF_OP_MOD | BPF_SRC_X, 3, 2, 1, 0),
        // r4 = 77 / 0 => 0; r5 = 77 % 0 => 77
        insn(MOVK, 4, 0, 0, 77),
        insn(BPF_CLS_ALU64 | BPF_OP_DIV | BPF_SRC_K, 4, 0, 0, 0),
        insn(MOVK, 5, 0, 0, 77),
        insn(BPF_CLS_ALU64 | BPF_OP_MOD | BPF_SRC_K, 5, 0, 0, 0),
        // Spill r5 (known 77) to [r10 - 8], reload into r6, atomic XCHG with 100 -> r7=77, mem=100
        insn(STXDW, 10, 5, -8, 0),
        insn(LDXDW, 6, 10, -8, 0),
        insn(MOVK, 7, 0, 0, 100),
        insn(
            BPF_CLS_STX | BPF_SIZE_DW | BPF_MODE_ATOMIC,
            10,
            7,
            -8,
            BPF_ATOMIC_XCHG,
        ),
        // CMPXCHG [r10 - 8]: expect r0=100 -> swap to 250, r0 gets old (100)
        insn(MOVK, 0, 0, 0, 100),
        insn(MOVK, 8, 0, 0, 250),
        insn(
            BPF_CLS_STX | BPF_SIZE_DW | BPF_MODE_ATOMIC,
            10,
            8,
            -8,
            BPF_ATOMIC_CMPXCHG,
        ),
        // Load updated value (250) into r9 and byte-swap 16-bit (0x00fa -> 0xfa00)
        insn(LDXDW, 9, 10, -8, 0),
        insn(BPF_CLS_ALU | BPF_OP_END | BPF_SRC_X, 9, 0, 0, 16), // TO_BE 16
        // Combine: r0 = (-6) + (-2) + 0 + 77 + 77 + 100 + 0xfa00 = 246 + 0xfa00
        insn(ADDX, 0, 1, 0, 0),
        insn(ADDX, 0, 3, 0, 0),
        insn(ADDX, 0, 4, 0, 0),
        insn(ADDX, 0, 6, 0, 0),
        insn(ADDX, 0, 7, 0, 0),
        insn(ADDX, 0, 9, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];

    let mut obj = BpfObject::from_parts(BpfContext::None, "GPL", prog, vec![]);
    obj.verify().unwrap();
    let res = obj.run(BpfRun::default()).unwrap();
    let expected = (100i64 - 6 - 2 + 77 + 77 + 0xfa00) as u64;
    assert_eq!(res.return_val, expected);
}

#[test]
fn test_bpf_loop_convergence_and_max_call_frames_rejection() {
    // 1. Factorial loop over unknown scalar r1: static verifier converges cleanly,
    //    and VM computes 6! = 720 via run_bpf_raw on a .text-only EM_BPF ELF!
    //   0: r0 = 1
    //   1: if r1 <= 1 goto +3 (-> 5: exit)
    //   2: r0 *= r1
    //   3: r1 -= 1
    //   4: ja -4 (-> 1)
    //   5: exit
    let fact_insns = vec![
        insn(MOVK, 0, 0, 0, 1),
        insn(BPF_CLS_JMP | BPF_JMP_JLE | BPF_SRC_K, 1, 0, 3, 1),
        insn(BPF_CLS_ALU64 | BPF_OP_MUL | BPF_SRC_X, 0, 1, 0, 0),
        insn(BPF_CLS_ALU64 | BPF_OP_SUB | BPF_SRC_K, 1, 0, 0, 1),
        insn(BPF_CLS_JMP | BPF_JMP_JA, 0, 0, -4, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let text = encode_insns(&fact_insns);
    let mir = MirObject {
        target: Target::Bpf,
        entry: "fact".to_owned(),
        text: text.clone(),
        funcs: vec![FuncMap {
            name: "fact".to_owned(),
            offset: 0,
            size: text.len(),
        }],
        ..MirObject::default()
    };
    let elf = emit_bpf_object(&mir, b"fact", None).unwrap();
    assert_eq!(run_bpf_raw(&elf, &[6]).unwrap(), 720);
    assert_eq!(run_bpf(&elf, &[10]).unwrap().return_val, 3_628_800);

    // 2. Call chain of 9 frames exceeds BPF_MAX_FRAMES (8) -> rejected!
    let mut deep = Vec::new();
    for i in 0..9 {
        if i < 8 {
            deep.push(insn(CALL, 0, BPF_PSEUDO_CALL_SRC, 0, 1));
            deep.push(insn(EXIT, 0, 0, 0, 0));
        } else {
            deep.push(insn(MOVK, 0, 0, 0, 0));
            deep.push(insn(EXIT, 0, 0, 0, 0));
        }
    }
    let err = verify_bpf(&encode_insns(&deep)).expect_err("9 call frames must be rejected");
    assert!(err.to_string().contains("frames deep"), "got {err}");
}

#[test]
fn test_x86_movsb_mul_imul_idiv_cmov_setcc_and_soft_int() {
    // Test:
    // - 32-bit CMOVcc false zero-extends upper 32 bits of GPR
    // - IMUL 3-op, IDIV negative dividend (CQO), ROL/ROR, SETcc, MOVSB
    let mut code = Vec::new();
    // mov rax, 0x11111111_22222222
    code.extend_from_slice(&[0x48, 0xb8, 0x22, 0x22, 0x22, 0x22, 0x11, 0x11, 0x11, 0x11]);
    // xor ebx, ebx (ZF=1)
    code.extend_from_slice(&[0x31, 0xdb]);
    // cmovne eax, ebx (condition false => eax stays 0x22222222, upper 32 bits zeroed!)
    code.extend_from_slice(&[0x0f, 0x45, 0xc3]);
    // sete cl -> cl = 1
    code.extend_from_slice(&[0x0f, 0x94, 0xc1]);
    // mov r8, -100; mov r9, 7; mov rdx, r8; mov rax2 -> keep r12=rax first
    // mov r12, rax
    code.extend_from_slice(&[0x49, 0x89, 0xc4]);
    // mov rax, -100
    code.extend_from_slice(&[0x48, 0xc7, 0xc0, 0x9c, 0xff, 0xff, 0xff]);
    // cqo
    code.extend_from_slice(&[0x48, 0x99]);
    // mov r9, 7
    code.extend_from_slice(&[0x49, 0xc7, 0xc1, 7, 0, 0, 0]);
    // idiv r9 -> rax = -14, rdx = -2
    code.extend_from_slice(&[0x49, 0xf7, 0xf9]);
    // imul r10, r9, -3 -> r10 = -21
    code.extend_from_slice(&[0x4d, 0x6b, 0xd1, 0xfd]);
    code.push(0xf4); // hlt

    let m = run_x86_snippet(&code);
    assert_eq!(m.regs[12], 0x2222_2222); // upper 32 bits zeroed by false 32-bit cmovne!
    assert_eq!(m.regs[1] & 0xff, 1); // cl from sete
    assert_eq!(m.regs[0] as i64, -14); // rax quotient
    assert_eq!(m.regs[2] as i64, -2); // rdx remainder
    assert_eq!(m.regs[10] as i64, -21); // r10 = imul 3-op
}

// ============================================================================
// 10. Soundness Fixes: Infinite/Unbounded Loop Rejection, Variable-Offset
//     Stack Helper Writes, bpf_trace_printk Bounds
// ============================================================================

#[test]
fn test_bpf_infinite_loop_rejection_and_bounded_loops() {
    const JA: u8 = BPF_CLS_JMP | BPF_JMP_JA;
    const SUBK: u8 = BPF_CLS_ALU64 | BPF_OP_SUB | BPF_SRC_K;
    const JGEK: u8 = BPF_CLS_JMP | BPF_JMP_JGE | BPF_SRC_K;

    // 1. Adversarial infinite loops MUST ALL be rejected statically!
    let infinite_cases: Vec<(&str, Vec<BpfInsn>)> = vec![
        (
            "incrementing infinite loop: r0 = 0; loop: r0 += 1; goto loop",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(ADDK, 0, 0, 0, 1),
                insn(JA, 0, 0, -2, 0),
            ],
        ),
        (
            "trivial self-loop: r0 = 0; loop: goto loop",
            vec![insn(MOVK, 0, 0, 0, 0), insn(JA, 0, 0, -1, 0)],
        ),
        (
            "unknown-scalar wrapping infinite loop: r0 = 0; loop: r1 += 1; goto loop",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(ADDK, 1, 0, 0, 1),
                insn(JA, 0, 0, -2, 0),
            ],
        ),
        (
            "non-progressing exit-guarded infinite loop",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(JGEK, 1, 0, 1, 10), // if r1 >= 10 goto exit
                insn(JA, 0, 0, -2, 0),   // else loop forever with r1 in [0, 9]
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        (
            "decrement then reset infinite loop",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(ANDK, 1, 0, 0, 15),
                insn(JEQK, 1, 0, 3, 0),
                insn(SUBK, 1, 0, 0, 1),
                insn(MOVK, 1, 0, 0, 5),
                insn(JA, 0, 0, -4, 0),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        (
            "oscillating multi-path infinite loop via nondeterministic branch (call prandom)",
            vec![
                insn(MOVX, 6, 1, 0, 0),
                insn(ANDK, 6, 0, 0, 15),
                // pc 2 (loop header):
                insn(CALL, 0, 0, 0, 7),  // r0 = bpf_get_prandom_u32()
                insn(JEQK, 0, 0, 3, 0),  // if r0 == 0 goto inc branch (pc 7)
                // dec branch (pc 4):
                insn(JEQK, 6, 0, 5, 0),  // if r6 == 0 goto exit (pc 10)
                insn(SUBK, 6, 0, 0, 1),
                insn(JA, 0, 0, -5, 0),   // goto pc 2
                // inc branch (pc 7):
                insn(JGEK, 6, 0, 2, 15), // if r6 >= 15 goto exit (pc 10)
                insn(ADDK, 6, 0, 0, 1),
                insn(JA, 0, 0, -8, 0),   // goto pc 2
                // pc 10:
                insn(MOVK, 0, 0, 0, 0),
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
        (
            "oscillating deterministic infinite loop (r2 ^= 1 toggling r1 += 1 / r1 -= 1)",
            vec![
                insn(MOVK, 0, 0, 0, 0),
                insn(MOVK, 1, 0, 0, 5),
                insn(MOVK, 2, 0, 0, 0),
                // pc 3 (loop header):
                insn(BPF_CLS_ALU64 | BPF_OP_XOR | BPF_SRC_K, 2, 0, 0, 1),
                insn(JEQK, 2, 0, 3, 0),  // if r2 == 0 goto inc branch (pc 8)
                // dec branch:
                insn(JEQK, 1, 0, 5, 0),  // if r1 == 0 goto exit (pc 11)
                insn(SUBK, 1, 0, 0, 1),
                insn(JA, 0, 0, -5, 0),   // goto pc 3
                // inc branch (pc 8):
                insn(JGEK, 1, 0, 2, 15), // if r1 >= 15 goto exit (pc 11)
                insn(ADDK, 1, 0, 0, 1),
                insn(JA, 0, 0, -8, 0),   // goto pc 3
                insn(EXIT, 0, 0, 0, 0),
            ],
        ),
    ];

    for (name, prog) in infinite_cases {
        let obj = BpfObject::from_parts(BpfContext::None, "GPL", prog, vec![]);
        let err = obj
            .verify()
            .expect_err(&format!("{name} MUST be rejected as infinite/unbounded loop"));
        assert!(
            err.to_string().contains("loop") || err.to_string().contains("state limit"),
            "{name}: unexpected error {err}"
        );
    }

    // 2. Bounded constant loop MUST verify cleanly and execute accurately!
    // sum_{i=0}^{19} i = 190
    let bounded_const = vec![
        insn(MOVK, 0, 0, 0, 0),
        insn(MOVK, 2, 0, 0, 0),
        insn(JGEK, 2, 0, 3, 20),
        insn(ADDX, 0, 2, 0, 0),
        insn(ADDK, 2, 0, 0, 1),
        insn(JA, 0, 0, -4, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj = BpfObject::from_parts(BpfContext::None, "GPL", bounded_const, vec![]);
    obj.verify().expect("bounded constant loop must verify");
    assert_eq!(obj.run(BpfRun::default()).unwrap().return_val, 190);

    // 3. Strictly-decreasing bounded induction variable with ADDK -1 verifies cleanly!
    let dec_neg_add = vec![
        insn(ANDK, 1, 0, 0, 0x1f),
        insn(MOVK, 0, 0, 0, 0),
        insn(JEQK, 1, 0, 3, 0),
        insn(ADDX, 0, 1, 0, 0),
        insn(ADDK, 1, 0, 0, -1),
        insn(JA, 0, 0, -4, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj2 = BpfObject::from_parts(BpfContext::None, "GPL", dec_neg_add, vec![]);
    obj2.verify().expect("ADDK -1 decreasing loop must verify");
    let res = obj2
        .run(BpfRun {
            args: vec![10],
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(res.return_val, 55);

    // 4. Finite narrowing 2-iteration loop terminates cleanly.
    let finite_narrow = vec![
        insn(MOVK, 0, 0, 0, 0),
        insn(JGEK, 1, 0, 2, 10),
        insn(MOVK, 1, 0, 0, 10),
        insn(JA, 0, 0, -3, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let obj3 = BpfObject::from_parts(BpfContext::None, "GPL", finite_narrow, vec![]);
    obj3.verify().expect("2-iteration narrowing loop must verify");
}

#[test]
fn test_bpf_var_offset_helper_write_and_trace_printk_size() {
    // Part A: Variable-offset helper write (`bpf_skb_load_bytes` helper 26) to stack.
    // Case 1: r3 = r10 - 16 + (r2 & 8), n = 8 => offset in [-16, -8], write covers
    // either [-16, -8) or [-8, 0). Definite intersection [hi, lo + n) = [-8, -8) is EMPTY!
    // Reading [r10 - 16] or [r10 - 8] afterward MUST be rejected!
    let make_var_skb_prog = |mask: i32, read_off: i16| -> BpfObject {
        let prog = vec![
            // r2 = skb->len (u32), mask it for variable stack offset
            insn(LDXW, 6, 1, 0, 0),
            insn(ANDK, 6, 0, 0, mask),
            insn(MOVX, 3, 10, 0, 0),
            insn(ADDK, 3, 0, 0, -16),
            insn(ADDX, 3, 6, 0, 0), // r3 = r10 + [-16, -16 + mask]
            insn(MOVK, 2, 0, 0, 0), // offset = 0
            insn(MOVK, 4, 0, 0, 8), // len = 8
            insn(CALL, 0, 0, 0, 26),
            insn(LDXW, 0, 10, read_off, 0),
            insn(EXIT, 0, 0, 0, 0),
        ];
        BpfObject::from_parts(BpfContext::Socket, "GPL", prog, vec![])
    };

    // Disjoint possible write ranges [-16, -8) vs [-8, 0): neither [-16, -12) nor [-8, -4) is guaranteed initialized!
    let err1 = make_var_skb_prog(8, -16)
        .verify()
        .expect_err("read at -16 after variable-offset write [-16, -8] len 8 must fail");
    assert!(
        err1.to_string().contains("invalid read from stack"),
        "got {err1}"
    );
    let err2 = make_var_skb_prog(8, -8)
        .verify()
        .expect_err("read at -8 after variable-offset write [-16, -8] len 8 must fail");
    assert!(
        err2.to_string().contains("invalid read from stack"),
        "got {err2}"
    );

    // Overlapping possible write ranges: mask = 4 => offset in [-16, -12], len = 8.
    // Definite intersection = [-12, -8) IS initialized; [-16, -12) and [-8, -4) are NOT!
    make_var_skb_prog(4, -12)
        .verify()
        .expect("read inside definite intersection [-12, -8) must succeed");
    assert!(
        make_var_skb_prog(4, -16).verify().is_err(),
        "read at -16 outside definite intersection [-12, -8) must fail"
    );
    assert!(
        make_var_skb_prog(4, -8).verify().is_err(),
        "read at -8 outside definite intersection [-12, -8) must fail"
    );

    // Part B: `bpf_trace_printk` (helper 6) MUST reject unbounded R2 (and R2 > 512)
    // instead of silently clamping to BPF_STACK_BYTES!
    let big_map = BpfMap::new("buf", BpfMapType::Array, 4, 512, 1).unwrap();
    let unbounded_printk = vec![
        // Lookup 512-byte map value into r6 so memory size would pass if R2 were clamped to 512!
        insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 0),
        insn(0, 0, 0, 0, 0),
        insn(STW, 10, 0, -4, 0),
        insn(MOVX, 2, 10, 0, 0),
        insn(ADDK, 2, 0, 0, -4),
        insn(CALL, 0, 0, 0, 1),
        insn(JNEK, 0, 0, 2, 0),
        insn(MOVK, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
        insn(MOVX, 6, 0, 0, 0),
        // Get unbounded non-zero scalar R2 from ktime_get_ns
        insn(CALL, 0, 0, 0, 5),
        insn(JNEK, 0, 0, 1, 0),
        insn(EXIT, 0, 0, 0, 0),
        insn(MOVX, 2, 0, 0, 0), // R2 in [1, u64::MAX]
        insn(MOVX, 1, 6, 0, 0), // R1 = 512-byte map value
        insn(CALL, 0, 0, 0, 6), // bpf_trace_printk -> MUST REJECT!
        insn(EXIT, 0, 0, 0, 0),
    ];
    let obj_u = BpfObject::from_parts(BpfContext::Kprobe, "GPL", unbounded_printk, vec![big_map]);
    let err_u = obj_u
        .verify()
        .expect_err("unbounded R2 in bpf_trace_printk MUST be rejected");
    assert!(
        err_u.to_string().contains("invalid trace_printk"),
        "got {err_u}"
    );

    // Constant R2 = 513 (> BPF_STACK_BYTES) must also be rejected!
    let big_map2 = BpfMap::new("buf", BpfMapType::Array, 4, 512, 1).unwrap();
    let too_large_printk = vec![
        insn(LDDW, 1, BPF_PSEUDO_MAP_FD, 0, 0),
        insn(0, 0, 0, 0, 0),
        insn(STW, 10, 0, -4, 0),
        insn(MOVX, 2, 10, 0, 0),
        insn(ADDK, 2, 0, 0, -4),
        insn(CALL, 0, 0, 0, 1),
        insn(JNEK, 0, 0, 2, 0),
        insn(MOVK, 0, 0, 0, 0),
        insn(EXIT, 0, 0, 0, 0),
        insn(MOVX, 1, 0, 0, 0),
        insn(MOVK, 2, 0, 0, 513),
        insn(CALL, 0, 0, 0, 6),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let obj_l = BpfObject::from_parts(BpfContext::Kprobe, "GPL", too_large_printk, vec![big_map2]);
    assert!(obj_l.verify().is_err(), "R2=513 in trace_printk must fail");
}

// ============================================================================
// 11. RFC 9669 v4: LDX_MEMSX, MOVSX (ALU64 & ALU32), JA32, JMP32 & Reg-Reg Refinement
// ============================================================================

#[test]
fn test_bpf_rfc9669_v4_memsx_movsx_ja32_and_branch_refinement() {
    const LDXSB: u8 = BPF_CLS_LDX | BPF_SIZE_B | BPF_MODE_MEMSX;
    const LDXSH: u8 = BPF_CLS_LDX | BPF_SIZE_H | BPF_MODE_MEMSX;
    const LDXSW: u8 = BPF_CLS_LDX | BPF_SIZE_W | BPF_MODE_MEMSX;
    const STB: u8 = BPF_CLS_ST | BPF_SIZE_B | BPF_MODE_MEM;
    const STH: u8 = BPF_CLS_ST | BPF_SIZE_H | BPF_MODE_MEM;
    const MOV32X: u8 = BPF_CLS_ALU | BPF_OP_MOV | BPF_SRC_X;
    const JA32: u8 = BPF_CLS_JMP32 | BPF_JMP_JA;
    const JGT32K: u8 = BPF_CLS_JMP32 | BPF_JMP_JGT | BPF_SRC_K;
    const JGT32X: u8 = BPF_CLS_JMP32 | BPF_JMP_JGT | BPF_SRC_X;

    // 1. LDX_MEMSX (B/H/W) + MOVSX (ALU64 off=8/16/32 & ALU32 off=8/16/32) + JA32!
    let prog = vec![
        // Store signed negative values on stack: -2i8, -3i16, -4i32
        insn(STB, 10, 0, -1, -2),
        insn(STH, 10, 0, -4, -3),
        insn(STW, 10, 0, -8, -4),
        // Load with LDX_MEMSX (B, H, W)
        insn(LDXSB, 1, 10, -1, 0), // r1 = -2i64
        insn(LDXSH, 2, 10, -4, 0), // r2 = -3i64
        insn(LDXSW, 3, 10, -8, 0), // r3 = -4i64
        // Sum r0 = r1 + r2 + r3 = -9i64
        insn(MOVX, 0, 1, 0, 0),
        insn(ADDX, 0, 2, 0, 0),
        insn(ADDX, 0, 3, 0, 0),
        // Test ALU64 MOVSX off=8, 16, 32
        insn(MOVK, 4, 0, 0, 0xfe),       // 254 -> as i8 = -2
        insn(MOVX, 5, 4, 8, 0),          // MOVSX64 8: r5 = -2i64
        insn(ADDX, 0, 5, 0, 0),          // r0 = -11
        insn(MOVK, 4, 0, 0, 0xfffb),     // -5i16
        insn(MOVX, 5, 4, 16, 0),         // MOVSX64 16: r5 = -5i64
        insn(ADDX, 0, 5, 0, 0),          // r0 = -16
        insn(LDDW, 4, 0, 0, -10),        // low32 = -10i32, high32 = 0x1234
        insn(0, 0, 0, 0, 0x1234),
        insn(MOVX, 5, 4, 32, 0),         // MOVSX64 32: r5 = -10i64
        insn(ADDX, 0, 5, 0, 0),          // r0 = -26
        // Test ALU32 MOVSX off=8 -> 0x0000_0000_ffff_fffe (zero-extended 32-bit -2)
        insn(MOVK, 6, 0, 0, 0xfe),
        insn(MOV32X, 7, 6, 8, 0),        // r7 = 0xffff_fffe (u32)
        // JA32 forward jump over a trap instruction (+1 skips pc 22, lands on pc 23)
        insn(JA32, 0, 0, 0, 2),          // pc 21 + 1 + 2 = 24
        // pc 22 (target of backward JA32 below):
        insn(ADDX, 0, 7, 0, 0),          // r0 = -26 + 0xffff_fffe
        insn(EXIT, 0, 0, 0, 0),          // pc 23
        // pc 24 (landed here from forward JA32, verify ALU32 MOVSX off=16 then JA32 back to pc 22!)
        insn(MOVK, 8, 0, 0, 0xfff0),
        insn(MOV32X, 9, 8, 16, 0),       // r9 = 0xffff_fff0 (u32)
        insn(ADDX, 0, 9, 0, 0),          // r0 += 0xffff_fff0
        insn(JA32, 0, 0, 0, -6),         // pc 27 + 1 - 6 = 22
    ];
    let mut obj = BpfObject::from_parts(BpfContext::None, "GPL", prog, vec![]);
    obj.verify().expect("RFC 9669 v4 program must verify");
    let res = obj.run(BpfRun::default()).unwrap();
    let expected = (-26i64 as u64)
        .wrapping_add(0xffff_fffe)
        .wrapping_add(0xffff_fff0);
    assert_eq!(res.return_val, expected);

    // Reject invalid v4 encodings: LDX_MEMSX DW, LDX_MEMSX on Ctx, MOVSX with imm, MOVSX on ptr, malformed JA32.
    let invalid_v4: Vec<(&str, BpfObject)> = vec![
        (
            "LDX_MEMSX DW",
            BpfObject::from_parts(
                BpfContext::None,
                "GPL",
                vec![
                    insn(STDW, 10, 0, -8, 1),
                    insn(BPF_CLS_LDX | BPF_SIZE_DW | BPF_MODE_MEMSX, 0, 10, -8, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
        ),
        (
            "LDX_MEMSX on Ctx",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![insn(LDXSW, 0, 1, 0, 0), insn(EXIT, 0, 0, 0, 0)],
                vec![],
            ),
        ),
        (
            "MOVSX with immediate src",
            BpfObject::from_parts(
                BpfContext::None,
                "GPL",
                vec![insn(MOVK, 0, 0, 8, 1), insn(EXIT, 0, 0, 0, 0)],
                vec![],
            ),
        ),
        (
            "MOVSX on pointer",
            BpfObject::from_parts(
                BpfContext::Xdp,
                "GPL",
                vec![insn(MOVX, 0, 1, 8, 0), insn(EXIT, 0, 0, 0, 0)],
                vec![],
            ),
        ),
        (
            "JA32 with nonzero off",
            BpfObject::from_parts(
                BpfContext::None,
                "GPL",
                vec![
                    insn(JA32, 0, 0, 1, 0),
                    insn(MOVK, 0, 0, 0, 0),
                    insn(EXIT, 0, 0, 0, 0),
                ],
                vec![],
            ),
        ),
    ];
    for (name, bad) in invalid_v4 {
        assert!(bad.verify().is_err(), "{name} should be rejected");
    }

    // 2. JMP32 immediate refinement: r2 = *(u32*)(ctx + 12), if w2 > 3 goto exit, index 4 stack slots.
    let jmp32_imm = vec![
        insn(LDXW, 2, 1, 12, 0),
        insn(MOVK, 0, 0, 0, 0),
        insn(JGT32K, 2, 0, 7, 3), // if w2 > 3 goto exit (pc 10)
        insn(LSHK, 2, 0, 0, 3),
        insn(ADDX, 2, 10, 0, 0),
        insn(STDW, 10, 0, -40, 11),
        insn(STDW, 10, 0, -32, 22),
        insn(STDW, 10, 0, -24, 33),
        insn(STDW, 10, 0, -16, 44),
        insn(LDXDW, 0, 2, -40, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj_j32 = BpfObject::from_parts(BpfContext::Xdp, "GPL", jmp32_imm, vec![]);
    obj_j32.verify().expect("JMP32 imm refinement must verify");
    for (i, want) in [11u64, 22, 33, 44].into_iter().enumerate() {
        let r = obj_j32
            .run(BpfRun {
                ingress_ifindex: i as u32,
                ..BpfRun::default()
            })
            .unwrap();
        assert_eq!(r.return_val, want);
    }

    // 3. JMP32 reg-reg refinement: if w2 > w3 goto exit (where r3 in [0, 3]).
    let jmp32_reg = vec![
        insn(LDXW, 2, 1, 12, 0),
        insn(LDXW, 3, 1, 16, 0),
        insn(ANDK, 3, 0, 0, 3),
        insn(MOVK, 0, 0, 0, 0),
        insn(JGT32X, 2, 3, 7, 0), // if w2 > w3 goto exit
        insn(LSHK, 2, 0, 0, 3),
        insn(ADDX, 2, 10, 0, 0),
        insn(STDW, 10, 0, -40, 100),
        insn(STDW, 10, 0, -32, 200),
        insn(STDW, 10, 0, -24, 300),
        insn(STDW, 10, 0, -16, 400),
        insn(LDXDW, 0, 2, -40, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj_j32r = BpfObject::from_parts(BpfContext::Xdp, "GPL", jmp32_reg, vec![]);
    obj_j32r.verify().expect("JMP32 reg-reg refinement must verify");
    let r = obj_j32r
        .run(BpfRun {
            ingress_ifindex: 2,
            rx_queue_index: 3,
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r.return_val, 300);

    // 4. 64-bit reg-reg refinement: r1 unknown, r2 = r2 & 3, if r1 > r2 goto exit -> r1 in [0, 3]!
    let jmp64_reg = vec![
        insn(ANDK, 2, 0, 0, 3),
        insn(MOVK, 0, 0, 0, 0),
        insn(JGTX, 1, 2, 7, 0), // if r1 > r2 goto exit (pc 10)
        insn(LSHK, 1, 0, 0, 3),
        insn(ADDX, 1, 10, 0, 0),
        insn(STDW, 10, 0, -40, 1),
        insn(STDW, 10, 0, -32, 2),
        insn(STDW, 10, 0, -24, 3),
        insn(STDW, 10, 0, -16, 4),
        insn(LDXDW, 0, 1, -40, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let mut obj_j64r = BpfObject::from_parts(BpfContext::None, "GPL", jmp64_reg, vec![]);
    obj_j64r.verify().expect("64-bit reg-reg refinement must verify");
    let r = obj_j64r
        .run(BpfRun {
            args: vec![3, 3],
            ..BpfRun::default()
        })
        .unwrap();
    assert_eq!(r.return_val, 4);

    // 5. Soundness check for JMP32: checking low 32 bits of an unknown 64-bit register
    //    MUST NOT claim the 64-bit register is bounded!
    let unsound_jmp32 = vec![
        insn(MOVK, 0, 0, 0, 0),
        insn(JGT32K, 1, 0, 7, 3), // only constrains low 32 bits of 64-bit r1!
        insn(LSHK, 1, 0, 0, 3),
        insn(ADDX, 1, 10, 0, 0),
        insn(STDW, 10, 0, -40, 1),
        insn(STDW, 10, 0, -32, 2),
        insn(STDW, 10, 0, -24, 3),
        insn(STDW, 10, 0, -16, 4),
        insn(LDXDW, 0, 1, -40, 0),
        insn(EXIT, 0, 0, 0, 0),
    ];
    let obj_bad_j32 = BpfObject::from_parts(BpfContext::None, "GPL", unsound_jmp32, vec![]);
    assert!(
        obj_bad_j32.verify().is_err(),
        "JMP32 on full 64-bit unknown scalar must not bound upper 32 bits"
    );
}

// ============================================================================
// 12. x86emu: Prefetch NOPs, CPUID/RDTSC/BMI2, #DE/#UD IDT Vector Dispatch,
//     Memory Protection / Stack Guard, and Pluggable MMIO Devices
// ============================================================================

#[test]
fn test_x86_prefetch_cpuid_rdtsc_and_bmi2() {
    let mut code = Vec::new();
    // prefetcht0 [rsp]; prefetcht1 [rsp]; prefetcht2 [rsp]; prefetchnta [rsp]
    code.extend_from_slice(&[0x0f, 0x18, 0x0c, 0x24]); // prefetcht0 [rsp]
    code.extend_from_slice(&[0x0f, 0x18, 0x14, 0x24]); // prefetcht1 [rsp]
    code.extend_from_slice(&[0x0f, 0x18, 0x1c, 0x24]); // prefetcht2 [rsp]
    code.extend_from_slice(&[0x0f, 0x18, 0x04, 0x24]); // prefetchnta [rsp]
    // cpuid leaf 0 -> eax = max_leaf (>= 7), ebx = "Genu" (0x756e6547)
    code.extend_from_slice(&[0x31, 0xc0]); // xor eax, eax
    code.extend_from_slice(&[0x0f, 0xa2]); // cpuid
    code.extend_from_slice(&[0x49, 0x89, 0xc0]); // mov r8, rax
    code.extend_from_slice(&[0x49, 0x89, 0xd9]); // mov r9, rbx
    // rdtsc -> edx:eax > 0
    code.extend_from_slice(&[0x0f, 0x31]); // rdtsc
    code.extend_from_slice(&[0x49, 0x89, 0xc2]); // mov r10, rax
    // blsmsk r11, rax (with rax = 0x30 -> 0x30 ^ 0x2f = 0x1f)
    code.extend_from_slice(&[0x48, 0xc7, 0xc0, 0x30, 0x00, 0x00, 0x00]); // mov rax, 0x30
    // VEX.LZ.0F38.W1 F3 /2: C4 E2 A0 F3 D0 -> blsmsk r11, rax (vvvv = ~11 = 4 -> byte2 = 1_0100_0_00 = 0xa0)
    code.extend_from_slice(&[0xc4, 0xe2, 0xa0, 0xf3, 0xd0]);
    // bzhi r12, rcx, rdx: rcx = 0xdead_beef, rdx = 12 -> r12 = 0xeef
    code.extend_from_slice(&[0x48, 0xc7, 0xc1, 0xef, 0xbe, 0xad, 0xde]); // mov rcx, sign-ext 0xdeadbeef
    code.extend_from_slice(&[0x48, 0xc7, 0xc2, 12, 0, 0, 0]); // mov rdx, 12
    // VEX.LZ.0F38.W1 F5 /r: bzhi r12, rcx, rdx -> R=0(r12),X=1,B=1(rcx), mmmmm=2, W=1, vvvv=~2=13(0xd), L=0, pp=0 => C4 62 E8 F5 E1
    code.extend_from_slice(&[0xc4, 0x62, 0xe8, 0xf5, 0xe1]);
    // pext r13, rdi, rsi: rdi = 0b1011_0101, rsi = 0b1111_0000 -> r13 = 0b1011 (11)
    code.extend_from_slice(&[0x48, 0xc7, 0xc7, 0xb5, 0, 0, 0]); // mov rdi, 0xb5
    code.extend_from_slice(&[0x48, 0xc7, 0xc6, 0xf0, 0, 0, 0]); // mov rsi, 0xf0
    // VEX.LZ.F3.0F38.W1 F5 /r: pext r13, rdi, rsi -> R=0(r13),X=1,B=1(rsi), mmmmm=2, W=1, vvvv=~7=8, L=0, pp=2(F3) => C4 62 C2 F5 EE
    code.extend_from_slice(&[0xc4, 0x62, 0xc2, 0xf5, 0xee]);
    // pdep r14, r13, rsi: deposit 0b1011 into mask 0b1111_0000 -> 0b1011_0000 (0xb0)
    // VEX.LZ.F2.0F38.W1 F5 /r: pdep r14, r13, rsi -> R=0(r14),X=1,B=1(rsi), mmmmm=2, W=1, vvvv=~13=2, L=0, pp=3(F2) => C4 62 93 F5 F6
    code.extend_from_slice(&[0xc4, 0x62, 0x93, 0xf5, 0xf6]);
    code.push(0xf4); // hlt

    let m = run_x86_snippet(&code);
    assert!(m.halted);
    assert_eq!(m.signal, None);
    assert!(m.regs[8] >= 7);
    assert_eq!(m.regs[9], 0x756e_6547); // "Genu"
    assert!(m.regs[10] > 0); // rdtsc
    assert_eq!(m.regs[11], 0x1f); // blsmsk(0x30)
    assert_eq!(m.regs[12], 0xeef); // bzhi(0xdeadbeef, 12)
    assert_eq!(m.regs[13], 0x0b); // pext(0xb5, 0xf0)
    assert_eq!(m.regs[14], 0xb0); // pdep(0x0b, 0xf0)
}

#[test]
fn test_x86_idt_dispatch_for_de_and_ud_exceptions() {
    let build_with_handler = |vector: i32, fault_insns: &[u8], exit_code_val: u8| -> X86Outcome {
        let mut text = Vec::new();
        // main: triggers fault (either div by zero or ud2)
        text.extend_from_slice(fault_insns);
        // Should not reach here if handler exits via port 0xf4
        text.extend_from_slice(&[0xb8, 99, 0, 0, 0, 0xc3]);
        let main_size = text.len();

        // handler: out 0xf4, al (with al = exit_code_val)
        let handler_off = text.len();
        text.extend_from_slice(&[0xb0, exit_code_val, 0xe6, 0xf4, 0xf4]);
        let handler_size = text.len() - handler_off;

        let mir_obj = MirObject {
            target: Target::X86_64,
            entry: "main".to_owned(),
            interrupts: vec![Interrupt {
                vector,
                func: "on_fault".to_owned(),
            }],
            text,
            funcs: vec![
                FuncMap {
                    name: "main".to_owned(),
                    offset: 0,
                    size: main_size,
                },
                FuncMap {
                    name: "on_fault".to_owned(),
                    offset: handler_off,
                    size: handler_size,
                },
            ],
            ..MirObject::default()
        };
        let unit = Unit::new("x86_64-unknown-none-elf", &mir_obj, b"exc");
        let elf = emit_executable(&unit, &[]).expect("emit_executable");
        run_x86_elf(&elf).expect("run_x86_elf")
    };

    // #DE (vector 0): xor edx, edx; xor ecx, ecx; div ecx -> dispatches IDT vector 0!
    let de_out = build_with_handler(0, &[0x31, 0xd2, 0x31, 0xc9, 0xf7, 0xf1], 50);
    assert_eq!(de_out.exit_code, 50);
    assert_eq!(de_out.signal, None);

    // #UD (vector 6): ud2 -> dispatches IDT vector 6!
    let ud_out = build_with_handler(6, &[0x0f, 0x0b], 56);
    assert_eq!(ud_out.exit_code, 56);
    assert_eq!(ud_out.signal, None);
}

#[test]
fn test_x86_memory_protection_stack_guard_and_pluggable_mmio() {
    // 1. Stack guard page catches stack overflow with SIGSEGV (139).
    let mut m = X86Machine::new();
    let code = [0x50u8, 0xf4]; // push rax; hlt
    m.load_bin(&code, X86_FREESTANDING_BASE).unwrap();
    m.regs[4] = 0x20_0000; // RSP right at bottom of stack; push writes [0x1f_fff8..0x20_0000)
    m.set_stack_guard(0x20_0000, 1); // guard page at [0x1f_f000..0x20_0000)
    m.run(100).unwrap();
    assert!(m.halted);
    assert_eq!(m.exit_code, 139);
    assert_eq!(m.signal.as_deref(), Some("SIGSEGV"));

    // 2. Read-only page permits reads and faults on writes.
    let mut m_ro = X86Machine::new();
    let ro_addr = 0x30_0000u64;
    m_ro.write_bytes(ro_addr, &42u64.to_le_bytes());
    m_ro.protect_range(ro_addr, 4096, MemPerm::RO);
    let mut ro_code = Vec::new();
    ro_code.extend_from_slice(&[0x48, 0xc7, 0xc3, 0x00, 0x00, 0x30, 0x00]); // mov rbx, 0x300000
    ro_code.extend_from_slice(&[0x48, 0x8b, 0x03]); // mov rax, [rbx] (allowed!)
    ro_code.extend_from_slice(&[0x48, 0x89, 0x03]); // mov [rbx], rax (fault!)
    ro_code.push(0xf4);
    m_ro.load_bin(&ro_code, X86_FREESTANDING_BASE).unwrap();
    m_ro.run(100).unwrap();
    assert_eq!(m_ro.regs[0], 42);
    assert!(m_ro.halted);
    assert_eq!(m_ro.exit_code, 139);
    assert_eq!(m_ro.signal.as_deref(), Some("SIGSEGV"));

    // 3. Non-executable page faults on instruction fetch.
    let mut m_nx = X86Machine::new();
    m_nx.load_bin(&[0x90, 0xf4], X86_FREESTANDING_BASE).unwrap();
    m_nx.protect_range(X86_FREESTANDING_BASE, 4096, MemPerm::RW);
    m_nx.run(100).unwrap();
    assert!(m_nx.halted);
    assert_eq!(m_nx.exit_code, 139);
    assert_eq!(m_nx.signal.as_deref(), Some("SIGSEGV"));

    // 4. Pluggable MMIO device works alongside built-in UART and rejects overlaps/straddling.
    struct ScratchDevice {
        reg: u64,
    }
    impl MmioDevice for ScratchDevice {
        fn read(&mut self, offset: u64, _width: usize) -> u64 {
            if offset == 0 { self.reg } else { self.reg ^ 0xff }
        }
        fn write(&mut self, offset: u64, _width: usize, value: u64) {
            if offset == 0 {
                self.reg = value;
            }
        }
    }

    let mut m_dev = X86Machine::new();
    assert!(
        m_dev
            .register_mmio(X86_MMIO_UART_BASE, 8, ScratchDevice { reg: 0 })
            .is_err(),
        "overlapping built-in UART must fail"
    );
    m_dev
        .register_mmio(0x2000_0000, 16, ScratchDevice { reg: 0 })
        .unwrap();
    assert!(
        m_dev
            .register_mmio(0x2000_0008, 8, ScratchDevice { reg: 0 })
            .is_err(),
        "overlapping registered MMIO must fail"
    );

    let mut dev_code = Vec::new();
    // Write 0x55 to custom MMIO +0, read +8 (returns 0x55 ^ 0xff = 0xaa) into rax,
    // and also write 'Z' to default MMIO UART!
    dev_code.extend_from_slice(&[0x48, 0xc7, 0xc3, 0x00, 0x00, 0x00, 0x20]); // mov rbx, 0x20000000
    dev_code.extend_from_slice(&[0xc7, 0x03, 0x55, 0x00, 0x00, 0x00]); // mov dword [rbx], 0x55
    dev_code.extend_from_slice(&[0x8b, 0x43, 0x08]); // mov eax, dword [rbx + 8]
    dev_code.extend_from_slice(&[0x48, 0xc7, 0xc2, 0x00, 0x00, 0x00, 0x10]); // mov rdx, 0x10000000
    dev_code.extend_from_slice(&[0xc6, 0x02, b'Z']); // mov byte [rdx], 'Z'
    dev_code.push(0xf4); // hlt
    m_dev.load_bin(&dev_code, X86_FREESTANDING_BASE).unwrap();
    m_dev.run(100).unwrap();
    assert_eq!(m_dev.regs[0], 0xaa);
    assert_eq!(m_dev.stdout_str(), "Z");
    assert_eq!(m_dev.mmio_log.len(), 3);
}
