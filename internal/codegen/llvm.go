package codegen

import (
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/hash"
)

// LLVM IR path (IMPLEMENTATION §4.6): the backend's optimized SSA MIR
// (backend.Lower) translated one instruction at a time into LLVM IR with
// the custom backend's semantics — two's-complement 64-bit words, checked
// arithmetic and divisions that trap with the C2 exit codes, the bump
// arena reserved with mmap, Linux system calls as inline assembly, and a
// _start that reads argc/argv from the initial stack. llc and ld.lld turn
// it into a static PIE when they are installed.

// llvmTarget is what the IR needs to know about a target.
type llvmTarget struct {
	triple, layout string
	// syscall is the inline-assembly system call: instruction, result and
	// argument constraints (number first) and clobbers.
	syscall, constraints string
	exitGroup            uint64
	mmap                 uint64
	start                string // module-level assembly defining _start
}

var llvmTargets = map[backend.Target]llvmTarget{
	backend.X86_64: {
		triple: "x86_64-unknown-linux-gnu", layout: "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
		syscall: "syscall", constraints: "={rax},{rax},{rdi},{rsi},{rdx},{r10},{r8},{r9},~{rcx},~{r11},~{memory}",
		exitGroup: 231, mmap: 9,
		start: ".globl _start\n_start:\n\tmovq %rsp, %rdi\n\tandq $-16, %rsp\n\tcallq hi.start\n\tud2\n",
	},
	backend.AArch64: {
		triple: "aarch64-unknown-linux-gnu", layout: "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
		syscall: "svc #0", constraints: "={x0},{x8},{x0},{x1},{x2},{x3},{x4},{x5},~{memory}",
		exitGroup: 94, mmap: 222,
		start: ".globl _start\n_start:\n\tmov x0, sp\n\tbl hi.start\n\tbrk #0\n",
	},
	backend.RISCV64: {
		triple: "riscv64-unknown-linux-gnu", layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
		syscall: "ecall", constraints: "={x10},{x17},{x10},{x11},{x12},{x13},{x14},{x15},~{memory}",
		exitGroup: 94, mmap: 222,
		start: ".globl _start\n_start:\n\tmv a0, sp\n\tcall hi.start\n\tebreak\n",
	},
}

// llvmFuncName is the IR name of backend function name.
func llvmFuncName(m *backend.Module, name string) string {
	if name == m.Entry {
		return `@"hi.entry"`
	}
	return "@" + strconv.Quote(symbolName(name, m.Entry))
}

// LLVM translates m's MIR into an LLVM IR module for triple.
func LLVM(m *backend.Module, triple string, manifest []byte) ([]byte, error) {
	t, err := lookupTarget(triple)
	if err != nil {
		return nil, err
	}
	if t.freestanding || !t.native() {
		return nil, fmt.Errorf("codegen: the LLVM path builds Linux programs; %s uses the custom backend", triple)
	}
	lt := llvmTargets[t.backend]
	var b strings.Builder
	b.WriteString("; HILANG — LLVM IR from the backend's optimized MIR\n")
	b.WriteString("source_filename = \"hilang\"\n")
	fmt.Fprintf(&b, "target datalayout = %q\ntarget triple = %q\n\n", lt.layout, lt.triple)
	for _, line := range strings.Split(strings.TrimSuffix(lt.start+noteAsm(manifest), "\n"), "\n") {
		fmt.Fprintf(&b, "module asm \"%s\"\n", llvmBytes([]byte(strings.ReplaceAll(line, "\t", " "))))
	}
	b.WriteString("\n")
	rodata, _ := m.Constants()
	if len(rodata) == 0 {
		rodata = []byte{0}
	}
	fmt.Fprintf(&b, "@hi.rodata = private unnamed_addr constant [%d x i8] c\"%s\", align 8\n", len(rodata), llvmBytes(rodata))
	if size, _ := m.StaticData(); size > 0 {
		fmt.Fprintf(&b, "@hi.bss = internal global [%d x i8] zeroinitializer, align 8\n", size)
	}
	b.WriteString("@hi.args = internal global ptr null\n")
	b.WriteString("@hi.arena.ptr = internal global i64 0\n@hi.arena.end = internal global i64 0\n\n")
	writeLLVMRuntime(&b, lt, m)
	for i := range m.Functions {
		if err := writeLLVMFunction(&b, m, &m.Functions[i], t); err != nil {
			return nil, fmt.Errorf("codegen: llvm: %s: %w", m.Functions[i].Name, err)
		}
	}
	features := llvmFeatures(m.CPU.Names())
	fmt.Fprintf(&b, "attributes #0 = { nounwind %s}\nattributes #1 = { noreturn nounwind %s}\nattributes #2 = { alwaysinline nounwind %s}\n", features, features, features)
	return []byte(b.String()), nil
}

// noteAsm is the assembly of the .note.hilang.manifest note.
func noteAsm(manifest []byte) string {
	n := note("hilang", 1, manifest)
	var b strings.Builder
	b.WriteString(".pushsection .note.hilang.manifest,\"\",@note\n.p2align 2\n")
	for i := 0; i < len(n); i += 32 {
		b.WriteString(".byte ")
		for k := i; k < min(i+32, len(n)); k++ {
			if k > i {
				b.WriteByte(',')
			}
			b.WriteString(strconv.Itoa(int(n[k])))
		}
		b.WriteByte('\n')
	}
	b.WriteString(".popsection\n")
	return b.String()
}

func llvmBytes(data []byte) string {
	var b strings.Builder
	for _, c := range data {
		if c >= 0x20 && c < 0x7f && c != '"' && c != '\\' {
			b.WriteByte(c)
		} else {
			fmt.Fprintf(&b, "\\%02X", c)
		}
	}
	return b.String()
}

// writeLLVMRuntime writes the helpers every translated instruction calls:
// system calls, exit, traps, checked arithmetic, division, the arena, and
// hi.start (which records the initial stack pointer, OpArgv's argument
// block).
func writeLLVMRuntime(b *strings.Builder, lt llvmTarget, m *backend.Module) {
	fmt.Fprintf(b, `define internal i64 @hi.sys(i64 %%n, i64 %%a, i64 %%b, i64 %%c, i64 %%d, i64 %%e, i64 %%f) #0 {
  %%r = call i64 asm sideeffect "%s", "%s"(i64 %%n, i64 %%a, i64 %%b, i64 %%c, i64 %%d, i64 %%e, i64 %%f)
  ret i64 %%r
}

define internal void @hi.exit(i64 %%code) #1 {
  %%r = call i64 @hi.sys(i64 %d, i64 %%code, i64 0, i64 0, i64 0, i64 0, i64 0)
  unreachable
}

`, llvmBytes([]byte(lt.syscall)), llvmBytes([]byte(lt.constraints)), lt.exitGroup)
	checked := func(name, intrinsic string) {
		fmt.Fprintf(b, `define internal i64 @hi.%s(i64 %%a, i64 %%b) #2 {
  %%r = call { i64, i1 } @llvm.%s.with.overflow.i64(i64 %%a, i64 %%b)
  %%o = extractvalue { i64, i1 } %%r, 1
  br i1 %%o, label %%trap, label %%ok
trap:
  call void @hi.exit(i64 %d)
  unreachable
ok:
  %%v = extractvalue { i64, i1 } %%r, 0
  ret i64 %%v
}

declare { i64, i1 } @llvm.%s.with.overflow.i64(i64, i64)

`, name, intrinsic, backend.TrapOverflow, intrinsic)
	}
	checked("addck", "sadd")
	checked("subck", "ssub")
	checked("mulck", "smul")
	for _, op := range []string{"sdiv", "srem"} {
		fmt.Fprintf(b, `define internal i64 @hi.%s(i64 %%a, i64 %%b) #2 {
  %%z = icmp eq i64 %%b, 0
  br i1 %%z, label %%zero, label %%nonzero
zero:
  call void @hi.exit(i64 %d)
  unreachable
nonzero:
  %%m = icmp eq i64 %%a, -9223372036854775808
  %%n = icmp eq i64 %%b, -1
  %%o = and i1 %%m, %%n
  br i1 %%o, label %%overflow, label %%ok
overflow:
  call void @hi.exit(i64 %d)
  unreachable
ok:
  %%r = %s i64 %%a, %%b
  ret i64 %%r
}

`, op, backend.TrapDivision, backend.TrapOverflow, op)
	}
	fmt.Fprintf(b, `define internal i64 @hi.alloc(i64 %%words) #2 {
  %%p = load i64, ptr @hi.arena.ptr
  %%end = load i64, ptr @hi.arena.end
  %%room = sub i64 %%end, %%p
  %%bytes = shl i64 %%words, 3
  %%fits = icmp ule i64 %%bytes, %%room
  %%small = icmp ult i64 %%words, 2305843009213693952
  %%ok = and i1 %%fits, %%small
  br i1 %%ok, label %%take, label %%full
full:
  call void @hi.exit(i64 %d)
  unreachable
take:
  %%q = add i64 %%p, %%bytes
  store i64 %%q, ptr @hi.arena.ptr
  ret i64 %%p
}

`, backend.TrapArena)
	b.WriteString("define void @hi.start(ptr %sp) #1 {\nentry:\n")
	b.WriteString("  store ptr %sp, ptr @hi.args\n")
	if m.Heap {
		// The arena as the custom backend maps it: MAP_NORESERVE, halving
		// the reservation while the kernel refuses it.
		fmt.Fprintf(b, `  br label %%map
map:
  %%size = phi i64 [ %d, %%entry ], [ %%half, %%retry ]
  %%base = call i64 @hi.sys(i64 %d, i64 0, i64 %%size, i64 3, i64 16418, i64 -1, i64 0)
  %%failed = icmp ugt i64 %%base, -4096
  br i1 %%failed, label %%retry, label %%mapped
retry:
  %%half = lshr i64 %%size, 1
  %%small = icmp ult i64 %%half, %d
  br i1 %%small, label %%exhausted, label %%map
exhausted:
  call void @hi.exit(i64 %d)
  unreachable
mapped:
  store i64 %%base, ptr @hi.arena.ptr
  %%end = add i64 %%base, %%size
  store i64 %%end, ptr @hi.arena.end
`, backend.ArenaReserve, lt.mmap, backend.ArenaMinimum, backend.TrapArena)
	}
	b.WriteString("  %code = call i64 @\"hi.entry\"()\n  call void @hi.exit(i64 %code)\n  unreachable\n}\n\n")
	b.WriteString("declare double @llvm.sqrt.f64(double)\ndeclare i64 @llvm.fptosi.sat.i64.f64(double)\n")
	b.WriteString("declare i64 @llvm.ctpop.i64(i64)\ndeclare i64 @llvm.ctlz.i64(i64, i1)\ndeclare i64 @llvm.cttz.i64(i64, i1)\n")
	b.WriteString("declare void @llvm.prefetch.p0(ptr, i32, i32, i32)\n\n")
}

// llvmFunc translates one MIR function.
type llvmFunc struct {
	b    *strings.Builder
	m    *backend.Module
	fn   *backend.Function
	tmp  int
	lbl  map[string]string
	t    *target
	data map[string]int
	// static locates the zero-initialized writable items in @hi.bss.
	static map[string]int
}

func (f *llvmFunc) temp() string {
	f.tmp++
	return "%t" + strconv.Itoa(f.tmp)
}

func (f *llvmFunc) val(v backend.Value) string {
	switch v.Kind {
	case backend.VReg:
		return "%v" + strconv.Itoa(v.ID)
	case backend.Immediate:
		return strconv.FormatInt(int64(v.Imm), 10)
	}
	return "0"
}

func (f *llvmFunc) emit(format string, args ...any) {
	f.b.WriteString("  ")
	fmt.Fprintf(f.b, format, args...)
	f.b.WriteByte('\n')
}

// def is the destination of inst ("" when it has none: a temporary).
func (f *llvmFunc) def(inst *backend.Inst) string {
	if inst.Dst.Kind == backend.VReg {
		return f.val(inst.Dst)
	}
	return f.temp()
}

var llvmPreds = map[backend.Cond]string{
	backend.CondEq: "eq", backend.CondNe: "ne", backend.CondLt: "slt", backend.CondLe: "sle", backend.CondGt: "sgt", backend.CondGe: "sge",
}

// cond is the i1 of a compare of a with b (CondNZ: a ≠ 0).
func (f *llvmFunc) cond(c backend.Cond, a, b backend.Value) string {
	t := f.temp()
	if c == backend.CondNZ {
		f.emit("%s = icmp ne i64 %s, 0", t, f.val(a))
		return t
	}
	f.emit("%s = icmp %s i64 %s, %s", t, llvmPreds[c], f.val(a), f.val(b))
	return t
}

// addr is the pointer to byte a + scale·b.
func (f *llvmFunc) addr(a, b backend.Value, scale int64) string {
	off := f.val(b)
	if scale != 1 {
		t := f.temp()
		f.emit("%s = mul i64 %s, %d", t, off, scale)
		off = t
	}
	sum, p := f.temp(), f.temp()
	f.emit("%s = add i64 %s, %s", sum, f.val(a), off)
	f.emit("%s = inttoptr i64 %s to ptr", p, sum)
	return p
}

// llvmClassType is the LLVM type a parameter or result of each class is
// passed as: binary64 values in the target's floating-point registers.
var llvmClassType = [...]string{backend.ClassInt: "i64", backend.ClassFloat: "double"}

func writeLLVMFunction(b *strings.Builder, m *backend.Module, fn *backend.Function, t *target) error {
	f := &llvmFunc{b: b, m: m, fn: fn, t: t, lbl: map[string]string{}, data: map[string]int{}, static: map[string]int{}}
	_, syms := m.Constants()
	for _, d := range syms {
		f.data[d.Name] = d.Offset
	}
	_, static := m.StaticData()
	for _, d := range static {
		f.static[d.Name] = d.Offset
	}
	for i, blk := range fn.Blocks {
		f.lbl[blk.Label] = "b" + strconv.Itoa(i)
	}
	params := make([]string, len(fn.Params))
	for i, c := range fn.Params {
		params[i] = llvmClassType[c] + " %p" + strconv.Itoa(i)
	}
	linkage := "internal "
	fmt.Fprintf(b, "define %s%s %s(%s) #0 {\n", linkage, llvmClassType[fn.Result], llvmFuncName(m, fn.Name), strings.Join(params, ", "))
	// LLVM's entry block has no predecessors; MIR's first block may.
	for _, blk := range fn.Blocks {
		if blk.Term.Then == fn.Blocks[0].Label || blk.Term.Else == fn.Blocks[0].Label {
			b.WriteString("entry:\n  br label %b0\n")
			break
		}
	}
	for _, blk := range fn.Blocks {
		fmt.Fprintf(b, "%s:\n", f.lbl[blk.Label])
		for i := range blk.Insts {
			if err := f.inst(&blk.Insts[i]); err != nil {
				return fmt.Errorf("%s: %w", blk.Label, err)
			}
		}
		if err := f.term(&blk.Term); err != nil {
			return fmt.Errorf("%s: %w", blk.Label, err)
		}
	}
	b.WriteString("}\n\n")
	return nil
}

var llvmBinary = map[backend.Opcode]string{
	backend.OpAdd: "add", backend.OpSub: "sub", backend.OpMul: "mul", backend.OpAnd: "and", backend.OpOr: "or", backend.OpXor: "xor",
}

var llvmFloat = map[backend.Opcode]string{
	backend.OpFAdd: "fadd", backend.OpFSub: "fsub", backend.OpFMul: "fmul", backend.OpFDiv: "fdiv",
}

var llvmFloatCmp = map[backend.Opcode]string{
	backend.OpFEq: "oeq", backend.OpFNe: "une", backend.OpFLt: "olt", backend.OpFLe: "ole",
}

var llvmSet = map[backend.Opcode]backend.Cond{
	backend.OpSetEq: backend.CondEq, backend.OpSetNe: backend.CondNe, backend.OpSetLt: backend.CondLt,
	backend.OpSetLe: backend.CondLe, backend.OpSetGt: backend.CondGt, backend.OpSetGe: backend.CondGe,
}

func (f *llvmFunc) double(v backend.Value) string {
	t := f.temp()
	f.emit("%s = bitcast i64 %s to double", t, f.val(v))
	return t
}

func (f *llvmFunc) inst(inst *backend.Inst) error {
	a, bv := f.val(inst.A), f.val(inst.B)
	switch op := inst.Op; {
	case op == backend.OpPhi:
		var in []string
		for _, p := range inst.Phi {
			l, ok := f.lbl[p.Pred]
			if !ok {
				return fmt.Errorf("phi from unknown block %q", p.Pred)
			}
			in = append(in, fmt.Sprintf("[ %s, %%%s ]", f.val(p.Value), l))
		}
		f.emit("%s = phi i64 %s", f.def(inst), strings.Join(in, ", "))
	case op == backend.OpMov:
		f.emit("%s = add i64 %s, 0", f.def(inst), a)
	case op == backend.OpLoadParam:
		if f.fn.Params[inst.B.Imm] == backend.ClassFloat {
			f.emit("%s = bitcast double %%p%d to i64", f.def(inst), inst.B.Imm)
		} else {
			f.emit("%s = add i64 %%p%d, 0", f.def(inst), inst.B.Imm)
		}
	case llvmBinary[op] != "":
		f.emit("%s = %s i64 %s, %s", f.def(inst), llvmBinary[op], a, bv)
	case op == backend.OpAndNot:
		n := f.temp()
		f.emit("%s = xor i64 %s, -1", n, bv)
		f.emit("%s = and i64 %s, %s", f.def(inst), a, n)
	case op == backend.OpShl || op == backend.OpSar:
		n := f.temp()
		f.emit("%s = and i64 %s, 63", n, bv)
		name := map[backend.Opcode]string{backend.OpShl: "shl", backend.OpSar: "ashr"}[op]
		f.emit("%s = %s i64 %s, %s", f.def(inst), name, a, n)
	case op == backend.OpMulHi || op == backend.OpUMulHi:
		ext, shr := "sext", "ashr"
		if op == backend.OpUMulHi {
			ext, shr = "zext", "lshr"
		}
		x, y, p, h := f.temp(), f.temp(), f.temp(), f.temp()
		f.emit("%s = %s i64 %s to i128", x, ext, a)
		f.emit("%s = %s i64 %s to i128", y, ext, bv)
		f.emit("%s = mul i128 %s, %s", p, x, y)
		f.emit("%s = %s i128 %s, 64", h, shr, p)
		f.emit("%s = trunc i128 %s to i64", f.def(inst), h)
	case op == backend.OpDiv || op == backend.OpMod:
		name := map[backend.Opcode]string{backend.OpDiv: "sdiv", backend.OpMod: "srem"}[op]
		f.emit("%s = call i64 @hi.%s(i64 %s, i64 %s)", f.def(inst), name, a, bv)
	case op == backend.OpAddChecked || op == backend.OpSubChecked || op == backend.OpMulChecked:
		f.emit("%s = call i64 @hi.%s(i64 %s, i64 %s)", f.def(inst), op.String(), a, bv)
	case llvmSet[op] != backend.CondNZ:
		c := f.cond(llvmSet[op], inst.A, inst.B)
		f.emit("%s = zext i1 %s to i64", f.def(inst), c)
	case op == backend.OpSelect:
		c := f.cond(inst.Cmp, inst.A, inst.B)
		f.emit("%s = select i1 %s, i64 %s, i64 %s", f.def(inst), c, f.val(inst.C), f.val(inst.D))
	case op == backend.OpPopcnt:
		f.emit("%s = call i64 @llvm.ctpop.i64(i64 %s)", f.def(inst), a)
	case op == backend.OpClz:
		f.emit("%s = call i64 @llvm.ctlz.i64(i64 %s, i1 false)", f.def(inst), a)
	case op == backend.OpCtz:
		f.emit("%s = call i64 @llvm.cttz.i64(i64 %s, i1 false)", f.def(inst), a)
	case llvmFloat[op] != "":
		x, y, r := f.double(inst.A), f.double(inst.B), f.temp()
		f.emit("%s = %s double %s, %s", r, llvmFloat[op], x, y)
		f.emit("%s = bitcast double %s to i64", f.def(inst), r)
	case op == backend.OpFSqrt:
		x, r := f.double(inst.A), f.temp()
		f.emit("%s = call double @llvm.sqrt.f64(double %s)", r, x)
		f.emit("%s = bitcast double %s to i64", f.def(inst), r)
	case llvmFloatCmp[op] != "":
		x, y, c := f.double(inst.A), f.double(inst.B), f.temp()
		f.emit("%s = fcmp %s double %s, %s", c, llvmFloatCmp[op], x, y)
		f.emit("%s = zext i1 %s to i64", f.def(inst), c)
	case op == backend.OpIntToFloat:
		r := f.temp()
		f.emit("%s = sitofp i64 %s to double", r, a)
		f.emit("%s = bitcast double %s to i64", f.def(inst), r)
	case op == backend.OpFloatToInt:
		x := f.double(inst.A)
		f.emit("%s = call i64 @llvm.fptosi.sat.i64.f64(double %s)", f.def(inst), x)
	case op == backend.OpCall:
		sig, ok := f.m.Signature(inst.Target)
		if !ok {
			return fmt.Errorf("call to unknown function %q", inst.Target)
		}
		args := make([]string, len(inst.Args))
		for i, v := range inst.Args {
			if sig.Params[i] == backend.ClassFloat {
				args[i] = "double " + f.double(v)
			} else {
				args[i] = "i64 " + f.val(v)
			}
		}
		callee := llvmFuncName(f.m, inst.Target)
		if sig.Result == backend.ClassFloat {
			r := f.temp()
			f.emit("%s = call double %s(%s)", r, callee, strings.Join(args, ", "))
			f.emit("%s = bitcast double %s to i64", f.def(inst), r)
		} else {
			f.emit("%s = call i64 %s(%s)", f.def(inst), callee, strings.Join(args, ", "))
		}
	case op == backend.OpArgv:
		// The argument block: argc at the initial stack pointer.
		sp := f.temp()
		f.emit("%s = load ptr, ptr @hi.args", sp)
		f.emit("%s = ptrtoint ptr %s to i64", f.def(inst), sp)
	case op == backend.OpAlloc:
		f.emit("%s = call i64 @hi.alloc(i64 %s)", f.def(inst), a)
	case op == backend.OpLoad:
		p := f.addr(inst.A, inst.B, 8)
		f.emit("%s = load i64, ptr %s, align 8", f.def(inst), p)
	case op == backend.OpStore:
		p := f.addr(inst.A, inst.B, 8)
		f.emit("store i64 %s, ptr %s, align 8", f.val(inst.C), p)
	case op == backend.OpLoadByte:
		p, c := f.addr(inst.A, inst.B, 1), f.temp()
		f.emit("%s = load i8, ptr %s", c, p)
		f.emit("%s = zext i8 %s to i64", f.def(inst), c)
	case op == backend.OpStoreByte:
		p, c := f.addr(inst.A, inst.B, 1), f.temp()
		f.emit("%s = trunc i64 %s to i8", c, f.val(inst.C))
		f.emit("store i8 %s, ptr %s", c, p)
	case op == backend.OpHeapMark || op == backend.OpRegionEnter:
		f.emit("%s = load i64, ptr @hi.arena.ptr", f.def(inst))
	case op == backend.OpHeapReset || op == backend.OpRegionExit:
		f.emit("store i64 %s, ptr @hi.arena.ptr", a)
	case op == backend.OpFreeTop:
		// Release the array A when it is the most recent allocation.
		hdr, n, end, top, last, block, next := f.temp(), f.temp(), f.temp(), f.temp(), f.temp(), f.temp(), f.temp()
		f.emit("%s = sub i64 %s, 8", block, a)
		f.emit("%s = inttoptr i64 %s to ptr", hdr, block)
		f.emit("%s = load i64, ptr %s, align 8", n, hdr)
		bytes := f.temp()
		f.emit("%s = shl i64 %s, 3", bytes, n)
		f.emit("%s = add i64 %s, %s", end, a, bytes)
		f.emit("%s = load i64, ptr @hi.arena.ptr", top)
		f.emit("%s = icmp eq i64 %s, %s", last, end, top)
		f.emit("%s = select i1 %s, i64 %s, i64 %s", next, last, block, top)
		f.emit("store i64 %s, ptr @hi.arena.ptr", next)
	case op == backend.OpSys:
		number, sysArgs, err := backend.LinuxSyscall(inst.Target, f.t.backend)
		if err != nil {
			return err
		}
		regs := []string{"i64 " + strconv.FormatUint(number, 10)}
		for _, sa := range sysArgs {
			if sa.Operand >= 0 {
				regs = append(regs, "i64 "+f.val(inst.Args[sa.Operand]))
			} else {
				regs = append(regs, "i64 "+strconv.FormatInt(int64(sa.Value), 10))
			}
		}
		for len(regs) < 7 {
			regs = append(regs, "i64 0")
		}
		f.emit("%s = call i64 @hi.sys(%s)", f.def(inst), strings.Join(regs, ", "))
	case op == backend.OpDataAddr:
		if off, ok := f.static[inst.Target]; ok {
			f.emit("%s = ptrtoint ptr getelementptr inbounds (i8, ptr @hi.bss, i64 %d) to i64", f.def(inst), off)
			break
		}
		off, ok := f.data[inst.Target]
		if !ok {
			return fmt.Errorf("unknown constant %q", inst.Target)
		}
		f.emit("%s = ptrtoint ptr getelementptr inbounds (i8, ptr @hi.rodata, i64 %d) to i64", f.def(inst), off)
	case op == backend.OpFence:
		f.emit("fence seq_cst")
	case op == backend.OpPrefetch:
		// A read prefetch into all cache levels (locality 3, data):
		// LLVM selects the target's instruction or drops the hint.
		f.emit("call void @llvm.prefetch.p0(ptr %s, i32 0, i32 3, i32 1)", f.addr(inst.A, inst.B, 8))
	case op == backend.OpAtomic:
		p := f.addr(inst.Args[0], inst.Args[1], 8)
		d := f.def(inst)
		switch inst.Target {
		case backend.AtomicGet:
			f.emit("%s = load atomic i64, ptr %s seq_cst, align 8", d, p)
		case backend.AtomicSet:
			f.emit("%s = atomicrmw xchg ptr %s, i64 %s seq_cst", d, p, f.val(inst.Args[2]))
		case backend.AtomicAdd:
			f.emit("%s = atomicrmw add ptr %s, i64 %s seq_cst", d, p, f.val(inst.Args[2]))
		case backend.AtomicCAS:
			pair := f.temp()
			f.emit("%s = cmpxchg ptr %s, i64 %s, i64 %s seq_cst seq_cst", pair, p, f.val(inst.Args[2]), f.val(inst.Args[3]))
			f.emit("%s = extractvalue { i64, i1 } %s, 0", d, pair)
		default:
			return fmt.Errorf("unknown atomic operation %q", inst.Target)
		}
	default:
		return fmt.Errorf("the LLVM path does not translate %s (threads, vector programs and profiling use the custom backend)", op)
	}
	return nil
}

func (f *llvmFunc) term(t *backend.Term) error {
	switch t.Kind {
	case backend.TermReturn:
		if f.fn.Result == backend.ClassFloat {
			f.emit("ret double %s", f.double(t.Value))
		} else {
			f.emit("ret i64 %s", f.val(t.Value))
		}
	case backend.TermExit:
		f.emit("call void @hi.exit(i64 %s)", f.val(t.Value))
		f.emit("unreachable")
	case backend.TermBranch:
		f.emit("br label %%%s", f.lbl[t.Then])
	case backend.TermIf:
		c := f.cond(t.Cmp, t.A, t.B)
		f.emit("br i1 %s, label %%%s, label %%%s", c, f.lbl[t.Then], f.lbl[t.Else])
	default:
		return fmt.Errorf("unknown terminator %d", t.Kind)
	}
	return nil
}

// ErrNoLLVM reports that the LLVM tools are not installed.
var ErrNoLLVM = errors.New("codegen: --backend=llvm needs LLVM's llc and ld.lld on PATH")

// LLVMBuild compiles IR with llc into an object and, for emit "elf",
// links it with ld.lld into a static PIE.
func LLVMBuild(ir []byte, triple, emit string) ([]byte, error) {
	return LLVMBuildWithID(ir, triple, emit, hash.Hash{})
}

// LLVMBuildWithID compiles ir with llc and links ELF output with ld.lld,
// embedding buildID (when non-zero) as the ELF GNU build-id so himanifest
// verify validates the build-id against the manifest digest.
func LLVMBuildWithID(ir []byte, triple, emit string, buildID hash.Hash) ([]byte, error) {
	tools := []string{"llc"}
	if emit == "elf" {
		tools = append(tools, "ld.lld")
	}
	for _, tool := range tools {
		if _, err := exec.LookPath(tool); err != nil {
			return nil, fmt.Errorf("%w (%s not found)", ErrNoLLVM, tool)
		}
	}
	dir, err := os.MkdirTemp("", "hilang-llvm-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	ll, obj, exe := filepath.Join(dir, "m.ll"), filepath.Join(dir, "m.o"), filepath.Join(dir, "m")
	if err := os.WriteFile(ll, ir, 0o644); err != nil {
		return nil, err
	}
	run := func(name string, args ...string) error {
		out, err := exec.Command(name, args...).CombinedOutput()
		if err != nil {
			return fmt.Errorf("codegen: %s: %v\n%s", name, err, out)
		}
		return nil
	}
	if err := run("llc", "-O3", "-filetype=obj", "-relocation-model=pic", "-mtriple="+llvmTargetTriple(triple), ll, "-o", obj); err != nil {
		return nil, err
	}
	out := obj
	if emit == "elf" {
		idFlag := "--build-id=sha1"
		if buildID != (hash.Hash{}) {
			idFlag = "--build-id=0x" + hex.EncodeToString(buildID[:])
		}
		if err := run("ld.lld", "-static", "-pie", "--no-dynamic-linker", idFlag, "-z", "noexecstack", "-e", "_start", "-o", exe, obj); err != nil {
			return nil, err
		}
		out = exe
	}
	return os.ReadFile(out)
}

func llvmTargetTriple(triple string) string {
	t, err := lookupTarget(triple)
	if err != nil {
		return triple
	}
	return llvmTargets[t.backend].triple
}

// llvmFeatureNames spells the backend's CPU features as LLVM target
// features.
var llvmFeatureNames = map[string]string{
	"popcnt": "popcnt", "lzcnt": "lzcnt", "bmi1": "bmi", "bmi2": "bmi2", "avx2": "avx2",
	"lse": "lse", "cssc": "cssc", "zba": "zba", "zbb": "zbb", "zicond": "zicond",
}

// llvmFeatures is the target-features attribute naming exactly the target
// CPU's extensions ("" when it has none beyond the baseline).
func llvmFeatures(names []string) string {
	var out []string
	for _, n := range names {
		if f, ok := llvmFeatureNames[n]; ok {
			out = append(out, "+"+f)
		}
	}
	if len(out) == 0 {
		return ""
	}
	return `"target-features"="` + strings.Join(out, ",") + `" `
}
