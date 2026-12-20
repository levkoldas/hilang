package backend

import (
	"slices"
	"strconv"
)

// What code generators outside the package (codegen's LLVM IR emitter)
// need to translate a module's MIR exactly as the encoders do.

// SysArg is one register argument of a Linux system call: Inst.Args[Operand],
// or the constant Value when Operand is negative.
type SysArg struct {
	Operand int
	Value   uint64
}

// LinuxSyscall is the Linux system call an OpSys of kind makes on target:
// its number and its register arguments.
func LinuxSyscall(kind string, target Target) (uint64, []SysArg, error) {
	call, err := linuxSyscall(kind, target)
	if err != nil {
		return 0, nil, err
	}
	args := make([]SysArg, len(call.args))
	for i, a := range call.args {
		args[i] = SysArg{Operand: a.operand, Value: a.value}
	}
	return call.number, args, nil
}

// IndirectSignature is the signature an OpCallIndirect's Target places
// its arguments and result by.
func IndirectSignature(target string) (Signature, error) { return parseSig(target) }

// Constants is m's constant pool and the items OpDataAddr names in it.
func (m *Module) Constants() ([]byte, []DataSym) {
	if m.rodata == nil {
		return nil, nil
	}
	return m.rodata.bytes, m.rodata.syms
}

// StaticData is the size of m's zero-initialized writable data and the
// items OpDataAddr names in it, at offsets from its start.
func (m *Module) StaticData() (int, []DataSym) {
	if m.rodata == nil {
		return 0, nil
	}
	return m.rodata.bssSize, m.rodata.bss
}

// Atomic operation names (OpAtomic's Target).
const (
	AtomicGet = atomicGet
	AtomicSet = atomicSet
	AtomicAdd = atomicAdd
	AtomicCAS = atomicCAS
)

// FlushFunction is the runtime function writing the pending standard
// output of a module that buffers it.
const FlushFunction = rtFlush

// LLVMUniform is the parameter count of the LLVM path's uniform
// prototype on a target whose LLVM has no tailcc (RISC-V): every
// function but the entry takes that many i64 words and returns an i64
// word (binary64 values travel as their bits), its own parameters first
// and the rest poison. LLVM requires a musttail call under the C
// convention to have the caller's prototype; with one prototype every
// tail call has it. The words beyond the argument registers travel in
// the caller's outgoing stack area, which a tail call reuses as its own
// since its size is the same for all, so no function's parameter count
// is a build error.
func LLVMUniform(m *Module) (int, error) {
	n := 0
	for i := range m.Functions {
		fn := &m.Functions[i]
		if fn.Name != m.Entry {
			n = max(n, len(fn.Params))
		}
		for _, blk := range fn.Blocks {
			for _, inst := range blk.Insts {
				if inst.Op != OpCallIndirect {
					continue
				}
				sig, err := parseSig(inst.Target)
				if err != nil {
					return 0, err
				}
				n = max(n, len(sig.Params))
			}
		}
	}
	return n, nil
}

// Threads reports whether m starts threads (OpSpawn): the LLVM path then
// keeps each thread's arena pointer and end in the two words at its
// thread pointer (x86-64's %fs:0 and %fs:8, AArch64's TPIDR_EL0, RISC-V's
// tp), the thread's own record (LLVMRuntimeAsm), instead of in globals
// every thread would share.
func (m *Module) Threads() bool { return len(m.SpawnTargets()) > 0 }

// SpawnTargets lists the functions m's OpSpawns start threads on, in
// order of name.
func (m *Module) SpawnTargets() []string {
	var out []string
	for fi := range m.Functions {
		for bi := range m.Functions[fi].Blocks {
			for _, inst := range m.Functions[fi].Blocks[bi].Insts {
				if inst.Op == OpSpawn && !slices.Contains(out, inst.Target) {
					out = append(out, inst.Target)
				}
			}
		}
	}
	slices.Sort(out)
	return out
}

// LLVMSpawnHelper is the runtime helper of the LLVM path that spawns a
// thread on the i-th of m.SpawnTargets (LLVMRuntimeAsm).
func LLVMSpawnHelper(i int) string { return llvmSpawn + "." + strconv.Itoa(i) }

// VectorStep is one lane operation of a vector program: Op (add, sub,
// and, or, xor, mul, shl, sar, fadd, fsub, fmul, fdiv, fsqrt) of the lane
// operands A and B ("x", "y", "c", "c1"…"c8" for Args[0]…, "t0" the
// previous step's result; shl and sar shift A by Shift, fsqrt reads A).
type VectorStep struct {
	Op    string
	Shift uint64
	A, B  string
}

// VectorProgram is an OpVector's Target decoded (vector.go): Kind fill,
// copy, map, reduce or fold; Combine the reduction's lane operation
// (add, xor, or, and; Identity its identity) or the ordered fold's
// (fadd, fsub, fmul); the lane program's Steps; whether it reads the
// broadcast scalar C (UsesC) or the second source array at C (UsesY);
// Strides are the element strides of the sources B and C (lane j reads
// B[Strides[0]·j] and C[Strides[1]·j]; both 1 except in a reduction).
type VectorProgram struct {
	Kind, Combine string
	Identity      uint64
	Steps         []VectorStep
	UsesC, UsesY  bool
	Strides       [2]uint64
}

// DecodeVector decodes an OpVector's Target.
func DecodeVector(target string) (VectorProgram, error) {
	kind, steps, strides, err := decodeStridedProgram(target)
	if err != nil {
		return VectorProgram{}, err
	}
	p := VectorProgram{Kind: kind, UsesC: kind == "fill", Strides: strides}
	if r := reduction(kind); r != "" {
		p.Kind, p.Combine, p.Identity = "reduce", r, reduceIdentity(r)
	} else if f := fold(kind); f != "" {
		p.Kind, p.Combine = "fold", f
	}
	for _, s := range steps {
		p.Steps = append(p.Steps, VectorStep{Op: s.op.name, Shift: s.op.shift, A: s.a, B: s.b})
		p.UsesC = p.UsesC || s.a == "c" || s.b == "c"
		p.UsesY = p.UsesY || s.a == "y" || s.b == "y"
	}
	return p, nil
}

// VectorLanes is the number of 64-bit lanes each iteration of m's
// vector loops processes (vectorLanes; 1 for a vector-length-agnostic
// target): every OpVector's element count is a multiple of it.
func (m *Module) VectorLanes() int { return max(vectorLanes(m.Target, m.CPU), 1) }
