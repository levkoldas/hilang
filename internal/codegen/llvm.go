package codegen

import (
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/hash"
)

// LLVM IR path (implementation.md §4.6): the backend's optimized SSA MIR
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
	// tailcc: the target's LLVM has the tailcc convention. Without it
	// (RISC-V) every function but the entry has one uniform prototype
	// (backend.LLVMUniform), under which musttail holds under the C
	// convention.
	tailcc bool
	// base lists the LLVM target features of the backend's baseline CPU
	// that llc's default CPU for the triple lacks: RISC-V's custom
	// backend targets RV64GC (M, A, F, D and C), llc rv64i.
	base []string
}

var llvmTargets = map[backend.Target]llvmTarget{
	backend.X86_64: {
		triple: "x86_64-unknown-linux-gnu", layout: "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128",
		syscall: "syscall", constraints: "={rax},{rax},{rdi},{rsi},{rdx},{r10},{r8},{r9},~{rcx},~{r11},~{memory}",
		tailcc: true,
	},
	backend.AArch64: {
		triple: "aarch64-unknown-linux-gnu", layout: "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128",
		syscall: "svc #0", constraints: "={x0},{x8},{x0},{x1},{x2},{x3},{x4},{x5},~{memory}",
		tailcc: true,
	},
	backend.RISCV64: {
		triple: "riscv64-unknown-linux-gnu", layout: "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
		syscall: "ecall", constraints: "={x10},{x17},{x10},{x11},{x12},{x13},{x14},{x15},~{memory}",
		base: []string{"m", "a", "f", "d", "c"},
	},
}

// llvmFuncName is the IR name of backend function name.
func llvmFuncName(m *backend.Module, name string) string {
	return "@" + strconv.Quote(llvmSymbol(m, name))
}

// llvmSymbol is the object symbol of backend function name.
func llvmSymbol(m *backend.Module, name string) string {
	if name == m.Entry {
		return "hi.entry"
	}
	return symbolName(name, m.Entry)
}

// llvmCC is the calling convention of backend function name, with its
// trailing space: tailcc on the targets having it, except for the entry,
// which the runtime start calls by the C convention; the C convention
// with the uniform prototype elsewhere.
func llvmCC(m *backend.Module, lt llvmTarget, name string) string {
	if name == m.Entry || !lt.tailcc {
		return ""
	}
	return "tailcc "
}

// LLVMSymbols maps each function of m to the symbol of its code in the
// object llc makes of LLVM's IR (backend.ValidateLLVMObject).
func LLVMSymbols(m *backend.Module) map[string]string {
	out := make(map[string]string, len(m.Functions))
	for i := range m.Functions {
		out[m.Functions[i].Name] = llvmSymbol(m, m.Functions[i].Name)
	}
	return out
}

// LLVM translates m's MIR into an LLVM IR module for triple; a manifest
// becomes its .note.hilang.manifest (nil: no note, the code
// --backend=llvm compiles and validates before the manifest exists).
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
	uniform := -1
	if !lt.tailcc {
		if uniform, err = backend.LLVMUniform(m); err != nil {
			return nil, fmt.Errorf("codegen: llvm: %w", err)
		}
	}
	asm, decl, err := backend.LLVMRuntimeAsm(m, LLVMSymbols(m))
	if err != nil {
		return nil, fmt.Errorf("codegen: llvm: %w", err)
	}
	if manifest != nil {
		asm += noteAsm(manifest)
	}
	writeModuleAsm(&b, asm)
	rodata, _ := m.Constants()
	if len(rodata) == 0 {
		rodata = []byte{0}
	}
	// Internal, not private: the object names it, so the validator finds
	// the constants it checks the loads of against.
	fmt.Fprintf(&b, "@hi.rodata = internal unnamed_addr constant [%d x i8] c\"%s\", align 8\n", len(rodata), llvmBytes(rodata))
	if size, _ := m.StaticData(); size > 0 {
		fmt.Fprintf(&b, "@hi.bss = internal global [%d x i8] zeroinitializer, align 8\n", size)
	}
	b.WriteString("@hi.args = internal global ptr null\n")
	if llvmThreadArenas(m) {
		// The main thread's arena record: each thread's is at its thread
		// pointer.
		b.WriteString("@hi.arena = internal global [2 x i64] zeroinitializer, align 16\n\n")
	} else {
		b.WriteString("@hi.arena.ptr = internal global i64 0\n@hi.arena.end = internal global i64 0\n\n")
	}
	writeLLVMRuntime(&b, m, decl)
	for i := range m.Functions {
		if err := writeLLVMFunction(&b, m, &m.Functions[i], t, lt, uniform); err != nil {
			return nil, fmt.Errorf("codegen: llvm: %s: %w", m.Functions[i].Name, err)
		}
	}
	features := llvmFeatures(lt.base, m.CPU.Names())
	fmt.Fprintf(&b, "attributes #0 = { nounwind %s}\nattributes #1 = { noreturn nounwind %s}\n", features, features)
	return []byte(b.String()), nil
}

// writeModuleAsm writes asm as module-level assembly lines.
func writeModuleAsm(b *strings.Builder, asm string) {
	if asm == "" {
		return
	}
	for _, line := range strings.Split(strings.TrimSuffix(asm, "\n"), "\n") {
		fmt.Fprintf(b, "module asm \"%s\"\n", llvmBytes([]byte(strings.ReplaceAll(line, "\t", " "))))
	}
	b.WriteString("\n")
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

// llvmSys is the inline-assembly system call number(args…), padded with
// zero arguments to the six the constraints name.
func llvmSys(lt llvmTarget, number string, args ...string) string {
	regs := []string{"i64 " + number}
	for _, a := range args {
		regs = append(regs, "i64 "+a)
	}
	for len(regs) < 7 {
		regs = append(regs, "i64 0")
	}
	return fmt.Sprintf("call i64 asm sideeffect \"%s\", \"%s\"(%s)", llvmBytes([]byte(lt.syscall)), llvmBytes([]byte(lt.constraints)), strings.Join(regs, ", "))
}

// writeLLVMRuntime declares the runtime every translated instruction
// calls (decl, of backend.LLVMRuntimeAsm): exit, checked arithmetic,
// division, the arena and the thread helpers, whose module assembly the
// validator checks instruction by instruction, and the intrinsics.
func writeLLVMRuntime(b *strings.Builder, m *backend.Module, decl string) {
	b.WriteString(decl)
	b.WriteString("declare double @llvm.sqrt.f64(double)\ndeclare i64 @llvm.fptosi.sat.i64.f64(double)\n" +
		"declare i64 @llvm.ctpop.i64(i64)\ndeclare i64 @llvm.ctlz.i64(i64, i1)\ndeclare i64 @llvm.cttz.i64(i64, i1)\n" +
		"declare void @llvm.prefetch.p0(ptr, i32, i32, i32)\n" +
		fmt.Sprintf("declare <%[1]d x double> @llvm.sqrt.v%[1]df64(<%[1]d x double>)\n\n", m.VectorLanes()))
	// The assembly alone refers to the entry, the runtime's data, the
	// output flush and the spawn targets: llc keeps them.
	used := []string{`ptr @"hi.entry"`, "ptr @hi.args"}
	if llvmThreadArenas(m) {
		used = append(used, "ptr @hi.arena")
	} else {
		used = append(used, "ptr @hi.arena.ptr", "ptr @hi.arena.end")
	}
	for i := range m.Functions {
		if name := m.Functions[i].Name; name == backend.FlushFunction || slices.Contains(m.SpawnTargets(), name) {
			used = append(used, "ptr "+llvmFuncName(m, name))
		}
	}
	fmt.Fprintf(b, "@llvm.compiler.used = appending global [%d x ptr] [%s], section \"llvm.metadata\"\n\n", len(used), strings.Join(used, ", "))
}

// llvmThreadArenas reports whether m's arena pointer and end are each
// thread's, the two words of its record at its thread pointer
// (backend.Module.Threads), rather than the globals @hi.arena.ptr and
// @hi.arena.end.
func llvmThreadArenas(m *backend.Module) bool { return m.Threads() }

// arenaPtr is the pointer operand of the arena pointer's word: on
// x86-64 the thread's %fs:0, elsewhere the word at the thread pointer.
func (f *llvmFunc) arenaPtr() string {
	switch {
	case !llvmThreadArenas(f.m):
		return "ptr @hi.arena.ptr"
	case f.t.backend == backend.X86_64:
		return "ptr addrspace(257) null"
	}
	tp := f.temp()
	f.emit("%s = call ptr @llvm.thread.pointer()", tp)
	return "ptr " + tp
}

// llvmFunc translates one MIR function.
type llvmFunc struct {
	b   *strings.Builder
	m   *backend.Module
	fn  *backend.Function
	tmp int
	lbl map[string]string
	// end is the label of each block's last part (a vector loop splits
	// its block); cur the part being written, vectors the vector loops
	// written in its block so far, labelled from base, the block's label.
	end       map[string]string
	base, cur string
	vectors   int
	t         *target
	lt        llvmTarget
	// uniform is the parameter count of the uniform prototype
	// (backend.LLVMUniform), -1 on targets with tailcc.
	uniform int
	data    map[string]int
	// static locates the zero-initialized writable items in @hi.bss.
	static map[string]int
	// tail: the instruction being emitted is the block's tail call,
	// whose musttail result tailResult names.
	tail       bool
	tailResult string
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

func writeLLVMFunction(b *strings.Builder, m *backend.Module, fn *backend.Function, t *target, lt llvmTarget, uniform int) error {
	f := &llvmFunc{b: b, m: m, fn: fn, t: t, lt: lt, uniform: uniform, lbl: map[string]string{}, end: map[string]string{}, data: map[string]int{}, static: map[string]int{}}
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
		// A vector instruction's loop splits its block (llvmFunc.vector):
		// the block's successors are entered from its last part.
		f.end[blk.Label] = f.lbl[blk.Label]
		if n := countOp(&blk, backend.OpVector); n > 0 {
			f.end[blk.Label] = vectorLabel(f.lbl[blk.Label], n-1, "done")
		}
	}
	// Every function but the entry uses tailcc, whose musttail calls
	// LLVM guarantees to make as jumps whatever the two functions' stack
	// arguments (callee-pops): the language's proper tail calls (backend
	// tailcalls.go). Without tailcc every function but the entry has the
	// uniform prototype, whose musttail calls LLVM makes as jumps too.
	// The entry, which the runtime start calls by the C convention, runs
	// once: its calls stay calls, as on the custom backend's targets.
	var params []string
	result := llvmClassType[fn.Result]
	if f.uniformFn(fn.Name) {
		params = make([]string, uniform)
		for i := range params {
			params[i] = "i64 %p" + strconv.Itoa(i)
		}
		result = "i64"
	} else {
		params = make([]string, len(fn.Params))
		for i, c := range fn.Params {
			params[i] = llvmClassType[c] + " %p" + strconv.Itoa(i)
		}
	}
	linkage := "internal "
	fmt.Fprintf(b, "define %s%s%s %s(%s) #0 {\n", linkage, llvmCC(m, lt, fn.Name), result, llvmFuncName(m, fn.Name), strings.Join(params, ", "))
	// LLVM's entry block has no predecessors; MIR's first block may.
	for _, blk := range fn.Blocks {
		if blk.Term.Then == fn.Blocks[0].Label || blk.Term.Else == fn.Blocks[0].Label {
			b.WriteString("entry:\n  br label %b0\n")
			break
		}
	}
	for _, blk := range fn.Blocks {
		fmt.Fprintf(b, "%s:\n", f.lbl[blk.Label])
		f.base, f.cur, f.vectors = f.lbl[blk.Label], f.lbl[blk.Label], 0
		var tail *backend.Inst
		if fn.Name != m.Entry {
			tail = backend.TailCall(&blk)
		}
		for i := range blk.Insts {
			f.tail = tail == &blk.Insts[i]
			if err := f.inst(&blk.Insts[i]); err != nil {
				return fmt.Errorf("%s: %w", blk.Label, err)
			}
		}
		if tail != nil {
			// The musttail call's result, returned unchanged.
			fmt.Fprintf(b, "  ret %s %s\n", result, f.tailResult)
			continue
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
			l, ok := f.end[p.Pred]
			if !ok {
				return fmt.Errorf("phi from unknown block %q", p.Pred)
			}
			in = append(in, fmt.Sprintf("[ %s, %%%s ]", f.val(p.Value), l))
		}
		f.emit("%s = phi i64 %s", f.def(inst), strings.Join(in, ", "))
	case op == backend.OpMov:
		f.emit("%s = add i64 %s, 0", f.def(inst), a)
	case op == backend.OpLoadParam:
		if f.fn.Params[inst.B.Imm] == backend.ClassFloat && !f.uniformFn(f.fn.Name) {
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
		return f.call(inst, llvmCC(f.m, f.lt, inst.Target), llvmFuncName(f.m, inst.Target), sig, f.uniformFn(inst.Target))
	case op == backend.OpCallIndirect:
		sig, err := backend.IndirectSignature(inst.Target)
		if err != nil {
			return err
		}
		if len(sig.Params) != len(inst.Args) {
			return fmt.Errorf("indirect call %q with %d arguments", inst.Target, len(inst.Args))
		}
		p := f.temp()
		f.emit("%s = inttoptr i64 %s to ptr", p, a)
		return f.call(inst, llvmCC(f.m, f.lt, ""), p, sig, f.uniform >= 0)
	case op == backend.OpFuncAddr:
		f.emit("%s = ptrtoint ptr %s to i64", f.def(inst), llvmFuncName(f.m, inst.Target))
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
		f.emit("%s = load i64, %s", f.def(inst), f.arenaPtr())
	case op == backend.OpHeapReset || op == backend.OpRegionExit:
		f.emit("store i64 %s, %s", a, f.arenaPtr())
	case op == backend.OpFreeTop:
		// Release the array A when it is the most recent allocation.
		hdr, n, end, top, last, block, next := f.temp(), f.temp(), f.temp(), f.temp(), f.temp(), f.temp(), f.temp()
		f.emit("%s = sub i64 %s, 8", block, a)
		f.emit("%s = inttoptr i64 %s to ptr", hdr, block)
		f.emit("%s = load i64, ptr %s, align 8", n, hdr)
		bytes := f.temp()
		f.emit("%s = shl i64 %s, 3", bytes, n)
		f.emit("%s = add i64 %s, %s", end, a, bytes)
		f.emit("%s = load i64, %s", top, f.arenaPtr())
		f.emit("%s = icmp eq i64 %s, %s", last, end, top)
		f.emit("%s = select i1 %s, i64 %s, i64 %s", next, last, block, top)
		f.emit("store i64 %s, %s", next, f.arenaPtr())
	case op == backend.OpSys:
		number, sysArgs, err := backend.LinuxSyscall(inst.Target, f.t.backend)
		if err != nil {
			return err
		}
		var regs []string
		for _, sa := range sysArgs {
			if sa.Operand >= 0 {
				regs = append(regs, f.val(inst.Args[sa.Operand]))
			} else {
				regs = append(regs, strconv.FormatInt(int64(sa.Value), 10))
			}
		}
		f.emit("%s = %s", f.def(inst), llvmSys(llvmTargets[f.t.backend], strconv.FormatUint(number, 10), regs...))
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
		// Device accesses and their fences exist only on freestanding
		// targets, which the LLVM path does not build.
		f.emit("fence seq_cst")
	case op == backend.OpPrefetch:
		// A read prefetch into all cache levels (locality 3, data):
		// LLVM selects the target's instruction or drops the hint.
		f.emit("call void @llvm.prefetch.p0(ptr %s, i32 0, i32 3, i32 1)", f.addr(inst.A, inst.B, 8))
	case op == backend.OpSpawn || op == backend.OpJoin:
		// The runtime's thread helpers (backend.LLVMRuntimeAsm).
		if op == backend.OpSpawn {
			f.emit("call void @%s(i64 %s)", backend.LLVMSpawnHelper(slices.Index(f.m.SpawnTargets(), inst.Target)), f.val(inst.Args[0]))
			break
		}
		f.emit("%s = call i64 @hi.join(i64 %s)", f.def(inst), f.val(inst.Args[0]))
	case op == backend.OpVector:
		return f.vector(inst)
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
		return &UntranslatedError{Op: fmt.Sprint(op)}
	}
	return nil
}

// countOp is the number of instructions of blk applying op.
func countOp(blk *backend.Block, op backend.Opcode) int {
	n := 0
	for i := range blk.Insts {
		if blk.Insts[i].Op == op {
			n++
		}
	}
	return n
}

// vectorLabel is the label of part ("loop" or "done") of the n-th
// vector loop of the block labelled block.
func vectorLabel(block string, n int, part string) string {
	return block + ".v" + strconv.Itoa(n) + "." + part
}

// vector translates an OpVector (backend vector.go) into a loop over its
// D elements, L = m.VectorLanes() at a time in <L x i64> vectors, which
// llc selects the target's SIMD instructions for: k counts 0, L, 2L, …
// while k + L <u D (D is a multiple of L, and no iteration runs when it
// is 0); each iteration loads the L words at B + 8k (and at C + 8k when
// the program reads y; a strided source's lanes one word at a time, at
// B + 8·s·(k + j)), applies the lane program with every scalar
// operand broadcast, and stores the result at A + 8k, or combines it
// lane-wise into a reduction's accumulator (from the identity in every
// lane; the lanes are combined pairwise by halves at the end) or folds
// its lanes in element order into a fold's accumulator (from A). The
// validator expands the instruction into the same loop over the lanes
// (backend.expandLLVMVectors) and proves llc's code equal to it.
func (f *llvmFunc) vector(inst *backend.Inst) error {
	p, err := backend.DecodeVector(inst.Target)
	if err != nil {
		return err
	}
	lanes := f.m.VectorLanes()
	vt, ft := fmt.Sprintf("<%d x i64>", lanes), fmt.Sprintf("<%d x double>", lanes)
	splatConst := func(c uint64) string {
		elems := make([]string, lanes)
		for i := range elems {
			elems[i] = "i64 " + strconv.FormatInt(int64(c), 10)
		}
		return "<" + strings.Join(elems, ", ") + ">"
	}
	splat := func(v string) string {
		in, out := f.temp(), f.temp()
		f.emit("%s = insertelement %s poison, i64 %s, i64 0", in, vt, v)
		f.emit("%s = shufflevector %s %s, %s poison, <%d x i32> zeroinitializer", out, vt, in, vt, lanes)
		return out
	}
	// The broadcast scalars, before the loop.
	vals := map[string]string{}
	if p.UsesC {
		vals["c"] = splat(f.val(inst.C))
	}
	for _, st := range p.Steps {
		for _, o := range []string{st.A, st.B} {
			if n, ok := strings.CutPrefix(o, "c"); ok && n != "" && vals[o] == "" {
				i, err := strconv.Atoi(n)
				if err != nil || i < 1 || i > len(inst.Args) {
					return fmt.Errorf("vector operand %q", o)
				}
				vals[o] = splat(f.val(inst.Args[i-1]))
			}
		}
	}
	pre, loop, done := f.cur, vectorLabel(f.base, f.vectors, "loop"), vectorLabel(f.base, f.vectors, "done")
	f.vectors++
	count := f.val(inst.D)
	empty := f.temp()
	f.emit("%s = icmp eq i64 %s, 0", empty, count)
	f.emit("br i1 %s, label %%%s, label %%%s", empty, done, loop)
	fmt.Fprintf(f.b, "%s:\n", loop)
	f.cur = loop
	k, next := f.temp(), f.temp()
	f.emit("%s = phi i64 [ 0, %%%s ], [ %s, %%%s ]", k, pre, next, loop)
	var acc, accNext string
	switch p.Kind {
	case "reduce":
		acc, accNext = f.temp(), f.temp()
		f.emit("%s = phi %s [ %s, %%%s ], [ %s, %%%s ]", acc, vt, splatConst(p.Identity), pre, accNext, loop)
	case "fold":
		acc, accNext = f.temp(), f.temp()
		f.emit("%s = phi i64 [ %s, %%%s ], [ %s, %%%s ]", acc, f.val(inst.A), pre, accNext, loop)
	}
	off := f.temp()
	f.emit("%s = mul i64 %s, 8", off, k)
	ptr := func(base backend.Value) string {
		sum, q := f.temp(), f.temp()
		f.emit("%s = add i64 %s, %s", sum, f.val(base), off)
		f.emit("%s = inttoptr i64 %s to ptr", q, sum)
		return q
	}
	// load reads the lanes of a source: one vector load at unit stride,
	// else lane j's word base + 8·stride·(k + j) by itself.
	load := func(base backend.Value, stride uint64) string {
		if stride == 1 {
			x := f.temp()
			f.emit("%s = load %s, ptr %s, align 8", x, vt, ptr(base))
			return x
		}
		scaled, at := f.temp(), f.temp()
		f.emit("%s = mul i64 %s, %d", scaled, off, stride)
		f.emit("%s = add i64 %s, %s", at, f.val(base), scaled)
		vec := "poison"
		for j := range lanes {
			a, q, e, v := f.temp(), f.temp(), f.temp(), f.temp()
			f.emit("%s = add i64 %s, %d", a, at, 8*stride*uint64(j))
			f.emit("%s = inttoptr i64 %s to ptr", q, a)
			f.emit("%s = load i64, ptr %s, align 8", e, q)
			f.emit("%s = insertelement %s %s, i64 %s, i64 %d", v, vt, vec, e, j)
			vec = v
		}
		return vec
	}
	if p.Kind != "fill" {
		vals["x"] = load(inst.B, p.Strides[0])
	}
	if p.UsesY {
		vals["y"] = load(inst.C, p.Strides[1])
	}
	result := vals["x"]
	if p.Kind == "fill" {
		result = vals["c"]
	}
	for _, st := range p.Steps {
		a, b := vals[st.A], vals[st.B]
		r := f.temp()
		switch st.Op {
		case "add", "sub", "and", "or", "xor", "mul":
			f.emit("%s = %s %s %s, %s", r, st.Op, vt, a, b)
		case "shl", "sar":
			op := map[string]string{"shl": "shl", "sar": "ashr"}[st.Op]
			f.emit("%s = %s %s %s, %s", r, op, vt, a, splatConst(st.Shift))
		case "fadd", "fsub", "fmul", "fdiv", "fsqrt":
			fa, fr := f.temp(), f.temp()
			f.emit("%s = bitcast %s %s to %s", fa, vt, a, ft)
			if st.Op == "fsqrt" {
				f.emit("%s = call %s @llvm.sqrt.v%df64(%s %s)", fr, ft, lanes, ft, fa)
			} else {
				fb := f.temp()
				f.emit("%s = bitcast %s %s to %s", fb, vt, b, ft)
				f.emit("%s = %s %s %s, %s", fr, st.Op, ft, fa, fb)
			}
			f.emit("%s = bitcast %s %s to %s", r, ft, fr, vt)
		default:
			return fmt.Errorf("vector step %q", st.Op)
		}
		vals["t0"], result = r, r
	}
	switch p.Kind {
	case "fill", "copy", "map":
		f.emit("store %s %s, ptr %s, align 8", vt, result, ptr(inst.A))
	case "reduce":
		f.emit("%s = %s %s %s, %s", accNext, p.Combine, vt, acc, result)
	case "fold":
		cur := acc
		for j := range lanes {
			e, x, y, s := f.temp(), f.temp(), f.temp(), f.temp()
			f.emit("%s = extractelement %s %s, i64 %d", e, vt, result, j)
			f.emit("%s = bitcast i64 %s to double", x, cur)
			f.emit("%s = bitcast i64 %s to double", y, e)
			f.emit("%s = %s double %s, %s", s, p.Combine, x, y)
			if j == lanes-1 {
				f.emit("%s = bitcast double %s to i64", accNext, s)
			} else {
				cur = f.temp()
				f.emit("%s = bitcast double %s to i64", cur, s)
			}
		}
	}
	f.emit("%s = add i64 %s, %d", next, k, lanes)
	more := f.temp()
	f.emit("%s = icmp ult i64 %s, %s", more, next, count)
	f.emit("br i1 %s, label %%%s, label %%%s", more, loop, done)
	fmt.Fprintf(f.b, "%s:\n", done)
	f.cur = done
	switch p.Kind {
	case "reduce":
		fin := f.temp()
		f.emit("%s = phi %s [ %s, %%%s ], [ %s, %%%s ]", fin, vt, splatConst(p.Identity), pre, accNext, loop)
		for width := lanes; width > 1; width /= 2 {
			mask := make([]string, lanes)
			for j := range mask {
				mask[j] = "i32 poison"
				if j < width/2 {
					mask[j] = "i32 " + strconv.Itoa(j+width/2)
				}
			}
			hi, sum := f.temp(), f.temp()
			f.emit("%s = shufflevector %s %s, %s poison, <%d x i32> <%s>", hi, vt, fin, vt, lanes, strings.Join(mask, ", "))
			f.emit("%s = %s %s %s, %s", sum, p.Combine, vt, fin, hi)
			fin = sum
		}
		f.emit("%s = extractelement %s %s, i64 0", f.def(inst), vt, fin)
	case "fold":
		f.emit("%s = phi i64 [ %s, %%%s ], [ %s, %%%s ]", f.def(inst), f.val(inst.A), pre, accNext, loop)
	}
	return nil
}

// uniformFn reports whether function name has the uniform prototype
// (backend.LLVMUniform): every function but the entry on a target without
// tailcc.
func (f *llvmFunc) uniformFn(name string) bool {
	return f.uniform >= 0 && name != f.m.Entry
}

// call emits dst = callee(args) for a call placing its arguments and
// result by sig: float-class words in the target's floating-point
// registers, or, when the callee has the uniform prototype (uniform),
// every word as an i64 followed by poison words up to its count. A call
// in tail position (f.tail) is musttail, its result left in
// f.tailResult for the ret that must follow it.
func (f *llvmFunc) call(inst *backend.Inst, cc, callee string, sig backend.Signature, uniform bool) error {
	n := len(inst.Args)
	if uniform {
		n = f.uniform
	}
	args := make([]string, n)
	for i, v := range inst.Args {
		if sig.Params[i] == backend.ClassFloat && !uniform {
			args[i] = "double " + f.double(v)
		} else {
			args[i] = "i64 " + f.val(v)
		}
	}
	for i := len(inst.Args); i < n; i++ {
		args[i] = "i64 poison"
	}
	result := llvmClassType[sig.Result]
	if uniform {
		result = "i64"
	}
	if f.tail {
		if sig.Result != f.fn.Result {
			return fmt.Errorf("the tail call of %s returns its result in another register class", inst.Target)
		}
		f.tailResult = f.temp()
		f.emit("%s = musttail call %s%s %s(%s)", f.tailResult, cc, result, callee, strings.Join(args, ", "))
		return nil
	}
	if result == "double" {
		r := f.temp()
		f.emit("%s = call %sdouble %s(%s)", r, cc, callee, strings.Join(args, ", "))
		f.emit("%s = bitcast double %s to i64", f.def(inst), r)
		return nil
	}
	f.emit("%s = call %si64 %s(%s)", f.def(inst), cc, callee, strings.Join(args, ", "))
	return nil
}

// UntranslatedError reports an operation the LLVM path does not
// translate: profiling uses the custom backend. It is the only
// LLVM-path build error that is not a defect.
type UntranslatedError struct{ Op string }

func (e *UntranslatedError) Error() string {
	return fmt.Sprintf("the LLVM path does not translate %s (profiling uses the custom backend)", e.Op)
}

func (f *llvmFunc) term(t *backend.Term) error {
	switch t.Kind {
	case backend.TermReturn:
		if f.fn.Result == backend.ClassFloat && !f.uniformFn(f.fn.Name) {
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

// LLVMObject compiles IR with llc into a relocatable object: the code
// --backend=llvm validates (backend.ValidateLLVMObject) and LLVMLink
// then links unchanged.
func LLVMObject(ir []byte, triple string) ([]byte, error) {
	dir, run, err := llvmTools("llc")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	return llc(dir, run, "m", ir, triple)
}

// LLVMLink adds the manifest note to obj (an object of LLVMObject) as an
// object of its own and links them with ld.lld: emit "elf" into a static
// PIE whose GNU build-id is buildID (when non-zero), so himanifest verify
// validates the build-id against the manifest digest; emit "obj" into one
// relocatable object. obj's code is linked as it is.
func LLVMLink(obj []byte, triple, emit string, manifest []byte, buildID hash.Hash) ([]byte, error) {
	dir, run, err := llvmTools("llc", "ld.lld")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	t, err := lookupTarget(triple)
	if err != nil {
		return nil, err
	}
	lt := llvmTargets[t.backend]
	var b strings.Builder
	fmt.Fprintf(&b, "target datalayout = %q\ntarget triple = %q\n\n", lt.layout, lt.triple)
	writeModuleAsm(&b, noteAsm(manifest))
	if _, err := llc(dir, run, "note", []byte(b.String()), triple); err != nil {
		return nil, err
	}
	code, note, out := filepath.Join(dir, "m.o"), filepath.Join(dir, "note.o"), filepath.Join(dir, "out")
	if err := os.WriteFile(code, obj, 0o644); err != nil {
		return nil, err
	}
	args := []string{"-r", "-o", out, code, note}
	if emit == "elf" {
		idFlag := "--build-id=sha1"
		if buildID != (hash.Hash{}) {
			idFlag = "--build-id=0x" + hex.EncodeToString(buildID[:])
		}
		args = []string{"-static", "-pie", "--no-dynamic-linker", idFlag, "-z", "noexecstack", "-e", "_start", "-o", out, code, note}
	}
	if err := run("ld.lld", args...); err != nil {
		return nil, err
	}
	return os.ReadFile(out)
}

// llvmTools checks that tools are installed and makes a scratch
// directory for them, with run reporting a tool's failure.
func llvmTools(tools ...string) (string, func(string, ...string) error, error) {
	for _, tool := range tools {
		if _, err := exec.LookPath(tool); err != nil {
			return "", nil, fmt.Errorf("%w (%s not found)", ErrNoLLVM, tool)
		}
	}
	dir, err := os.MkdirTemp("", "hilang-llvm-")
	if err != nil {
		return "", nil, err
	}
	run := func(name string, args ...string) error {
		out, err := exec.Command(name, args...).CombinedOutput()
		if err != nil {
			return fmt.Errorf("codegen: %s: %v\n%s", name, err, out)
		}
		return nil
	}
	return dir, run, nil
}

// llcFlags compile at llc's default optimization level 3; the validator
// undoes tail duplication in the lifted code (backend.mergeTails) and
// meets strength-reduced induction variables by the prover's mu
// introduction (vg/induction.go).
var llcFlags = []string{"-O3", "-filetype=obj", "-relocation-model=pic"}

// llc compiles ir into dir/name.o and returns the object.
func llc(dir string, run func(string, ...string) error, name string, ir []byte, triple string) ([]byte, error) {
	ll, obj := filepath.Join(dir, name+".ll"), filepath.Join(dir, name+".o")
	if err := os.WriteFile(ll, ir, 0o644); err != nil {
		return nil, err
	}
	args := append(slices.Clone(llcFlags), "-mtriple="+llvmTargetTriple(triple), ll, "-o", obj)
	if err := run("llc", args...); err != nil {
		return nil, err
	}
	return os.ReadFile(obj)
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
	"lse": "lse", "cssc": "cssc", "zba": "zba", "zbb": "zbb", "zicond": "zicond", "v": "v",
}

// llvmFeatures is the target-features attribute naming exactly the target
// CPU's extensions, after the baseline's base ("" when there are none).
func llvmFeatures(base, names []string) string {
	var out []string
	for _, f := range base {
		out = append(out, "+"+f)
	}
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
