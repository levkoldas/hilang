// Package backend implements HILANG's purpose-built optimizing backend. It is
// deliberately independent of LLVM and of the compatibility emitters in
// internal/codegen: it consumes CORE semantics directly, optimizes an SSA form
// of the program, allocates registers by graph coloring and encodes compact
// machine code for each target.
package backend

import (
	"slices"

	"hilang/internal/hash"
)

// Target identifies a supported custom-backend target.
type Target string

const (
	X86_64  Target = "x86_64"
	AArch64 Target = "aarch64"
	RISCV64 Target = "riscv64"
	BPF     Target = "bpf"
	WASM32  Target = "wasm32"
	WASM64  Target = "wasm64"
)

// Facts carries the semantic information the frontend has already proved.
// The backend uses these facts to specialize code, separate cold paths, and
// decide which calls may be merged, hoisted or deleted.
type Facts struct {
	Pure          bool
	Effects       []string
	EvidenceSlots map[string]int
	OpenRow       bool
	Constant      *uint64
	ColdPaths     []int
	// Secret lists parameters under constant_time: no branch, address or
	// variable-latency operation may depend on them.
	Secret []int
	// FlowSecret lists parameters a flow contract keeps out of the result.
	FlowSecret []int
	// NoAlloc is the no_alloc contract: the function and its callees never
	// allocate, so its frame is all it uses.
	NoAlloc bool
	// SizeBudget (@[size(n)]) bounds the function's encoded bytes; 0 is none.
	SizeBudget int
}

// ValueKind distinguishes absent operands, virtual or allocated registers,
// immediates and spill slots. The zero Value is "no operand".
type ValueKind uint8

const (
	NoValue ValueKind = iota
	VReg
	Immediate
	StackSlot
)

// Value is one operand. Before register allocation a VReg ID names a virtual
// register; afterwards it is an index into the target's register file. A
// StackSlot ID is a nonnegative, 8-byte-aligned byte offset in the spill area.
type Value struct {
	Kind ValueKind
	ID   int
	Imm  uint64
}

// Opcode is a target-independent backend instruction. All arithmetic is on
// 64-bit two's-complement words.
//
//   - Add, Sub, Mul, And, Or, Xor wrap (modulo 2^64).
//   - AddChecked, SubChecked and MulChecked are the source language's
//     checked Int arithmetic: the exact result when it lies in
//     [-2^63, 2^63), and otherwise the program exits with
//     overflowExitCode. They are never speculated; the range analysis
//     (ranges.go) turns the ones it proves in range into the wrapping
//     opcodes.
//   - MulHi and UMulHi are the high 64 bits of the signed and of the
//     unsigned 128-bit product A*B. Only targets whose capability table
//     reports them (see targetHasMulHi) receive them; elsewhere they are
//     expanded into 32-bit products before optimization (expandMulHigh).
//   - Div and Mod are signed (truncating). Their operands never have B
//     zero or A the minimum integer with B -1: Build guards the source
//     language's / and % with branches to exits (divZeroExitCode,
//     overflowExitCode), and div%unchecked/mod%unchecked come only from
//     proofs. The hardware still faults on such operands, so they are
//     never speculated unless B is a constant other than 0 and -1.
//   - Shl and Sar shift by B mod 64; Sar is an arithmetic right shift.
//   - SetEq..SetGe produce 1 when the signed comparison of A and B holds and
//     0 otherwise.
//   - Select produces C when Cmp holds for (A, B) and D otherwise; with
//     CondNZ it tests A != 0 and B is absent. It is branch-free on every
//     target that has a conditional move or select.
//   - Call invokes Target with the arguments in Args; A, B, C and D are unused.
//   - Argv is the address of the program's argument block: a word holding
//     argc, then argc words holding the addresses of the NUL-terminated
//     argument strings (argv[0] is the program). It appears only in the
//     entry; natively it is the initial stack pointer.
//   - LoadParam reads parameter number Imm of B; it only appears at the head
//     of the entry block.
//   - Phi exists only while the function is in SSA form.
type Opcode uint8

const (
	OpMov Opcode = iota
	OpAdd
	OpSub
	OpMul
	OpMulHi
	OpUMulHi
	OpDiv
	OpMod
	OpAnd
	OpOr
	OpXor
	OpShl
	OpSar
	OpSetEq
	OpSetNe
	OpSetLt
	OpSetLe
	OpSetGt
	OpSetGe
	OpSelect
	OpCall
	OpArgv
	OpLoadParam
	OpPhi
	// Memory. Arrays live in a bump-allocated arena: OpAlloc reserves A
	// words and yields their address (trapping when the arena is full),
	// OpLoad reads word B of the block at A, OpStore writes C there,
	// OpHeapMark reads the arena pointer and OpHeapReset restores it (a
	// region reset: every allocation since the mark is released at once).
	OpAlloc
	OpLoad
	OpStore
	OpHeapMark
	OpHeapReset
	// OpStoreByte writes the low byte of C at byte B of the block at A.
	OpStoreByte
	// OpLoadByte reads the byte at byte offset B of the block at A,
	// zero-extended.
	OpLoadByte
	// OpSys performs the system call named by Target (see sysWrite..
	// sysClose) with the arguments in Args and yields its result, negative
	// on failure.
	OpSys
	// OpProfileBase yields the address of the profile counters (profile.go).
	OpProfileBase
	// OpAtomic performs the sequentially consistent atomic operation named
	// by Target (get, set, add, cas) on word Args[1] of the Shared block
	// Args[0], with operands Args[2:]; it yields the previous value
	// (concurrency.go).
	OpAtomic
	// OpSpawn starts a thread running Target on the closure and argument
	// in the task block Args[0]; OpJoin waits for the task Args[0] and
	// yields its result.
	OpSpawn
	OpJoin
	// OpFence orders all earlier memory accesses before all later ones;
	// with Target fenceIO, device (MMIO) accesses too: mmio_barrier
	// (x86-64 mfence, AArch64 dsb sy, RISC-V fence iorw,iorw).
	OpFence
	// OpVector runs the vector program Target over D elements (a multiple
	// of the target CPU's lane count, vectorLanes): destination A, sources
	// B and C (C may be a broadcast scalar); a reduction has no destination
	// A and yields its result in Dst, and may read its sources with
	// strides (decodeStridedProgram); an ordered binary64 fold starts
	// from the value A and yields its result in Dst. See vector.go.
	OpVector
	// IEEE-754 binary64 arithmetic. A float value is a 64-bit word, its
	// bit pattern; the register allocator keeps values that only float
	// operations (and calls and returns of class ClassFloat) define and
	// read in floating-point registers, and anything else in integer
	// registers. FAdd..FDiv round to
	// nearest-even; FSqrt is the correctly rounded square root of A;
	// FEq/FNe/FLt/FLe produce 1 or 0 with IEEE unordered semantics (only
	// FNe holds when an operand is NaN). IntToFloat converts the signed A
	// with rounding to nearest-even; FloatToInt truncates toward zero,
	// saturating at the Int range, with NaN giving 0. None of them trap.
	OpFAdd
	OpFSub
	OpFMul
	OpFDiv
	OpFSqrt
	OpFEq
	OpFNe
	OpFLt
	OpFLe
	OpIntToFloat
	OpFloatToInt
	// Bit counting on the 64-bit A: the number of one bits, of leading
	// zero bits and of trailing zero bits; Clz and Ctz of 0 are 64. A
	// target CPU without an instruction for one gets the operation
	// expanded into shifts and masks before optimization (bitops.go).
	OpPopcnt
	OpClz
	OpCtz
	// OpAndNot is A & ^B. Only instruction selection forms it, and only
	// for targets with a single instruction for it (bitops.go).
	OpAndNot
	// Regions and linear release exist only in MIR; lowerFromSSA expands
	// them into arena operations (regions.go). OpRegionEnter yields the
	// region token Dst, the arena pointer at entry. OpRegionExit releases
	// everything allocated since the enter of its token A. OpFreeTop
	// releases the array A when it is the most recent allocation: a
	// linear array's last use.
	OpRegionEnter
	OpRegionExit
	OpFreeTop
	OpAddChecked
	OpSubChecked
	OpMulChecked
	// OpDataAddr yields the address of the constant-pool item named by
	// Target (a string literal): a PC-relative address computation, so it
	// reads no memory and code stays position-independent (object.go).
	OpDataAddr
	// OpPrefetch hints that word B of the block at A is read soon: the
	// target's prefetch instruction (x86-64 prefetcht0, AArch64 PRFM
	// PLDL1KEEP, RISC-V prefetch.r under Zicbop), nothing elsewhere. It
	// has no result, reads and writes no memory a program observes, and
	// never faults or traps for any address, so every analysis and
	// validator treats it as a no-op; only dead-code elimination keeps
	// it (array_prefetch, prefetch-place).
	OpPrefetch
	// OpMMIORead loads the B-byte (1, 2, 4 or 8) device register at
	// address A, zero-extended; OpMMIOWrite stores the low B bytes of C
	// there (core mmio.go). Both are volatile: one access of exactly that
	// width, never removed, duplicated, merged, speculated or reordered
	// with another device access, a fence or a call. Only freestanding
	// x86-64, AArch64 and RISC-V programs have them.
	OpMMIORead
	OpMMIOWrite
	// OpFuncAddr yields the code address of the function named by
	// Target: a PC-relative address computation (x86-64 lea, AArch64
	// adrp+add, RISC-V auipc+addi), the function's table index on Wasm.
	// The function is address-taken: an indirect call may enter it, so
	// under IBT it starts with endbr64.
	OpFuncAddr
	// OpCallIndirect calls the code address A with Args under the
	// signature its Target spells ("(int, float) -> int", sigText): a
	// call to an unknown function, which may read and write any memory,
	// perform any effect its caller's row allows and exit.
	OpCallIndirect
	// OpFrameLoad reads, and OpFrameStore writes C to, word A of the
	// C-word (OpFrameStore: D-word) block of the function's activation
	// frame whose first word lies B bytes below the frame pointer: the
	// word at fp − B + 8·A. Each activation has its own frame, which other
	// activations reach only through an address OpFrameAddr gives. A frame
	// access exits with trapExitCode unless 0 ≤ A < the block's words.
	// Only eBPF modules have them: their arrays and boxed values live on
	// the stack (bpf_stack.go).
	OpFrameLoad
	OpFrameStore
	// OpFrameAddr yields fp − B, the address of the frame word B bytes
	// below the frame pointer (B a multiple of 8): how an eBPF function
	// passes a block of its frame to a callee.
	OpFrameAddr
	// OpBlockLoad reads, and OpBlockStore writes C to, word A of the
	// C-word (OpBlockStore: D-word) block whose first word is at address
	// B: the word at B + 8·A. It exits with trapExitCode unless
	// 0 ≤ A < the block's words. An eBPF function indexes a block its
	// caller passed with them.
	OpBlockLoad
	OpBlockStore
)

// PhiArg is the value a phi takes when control arrives from block Pred.
type PhiArg struct {
	Pred  string
	Value Value
}

// Inst is one instruction. Dst is the produced value; A, B, C and D are
// inputs (D and Cmp only for OpSelect). Args holds the arguments of an
// OpCall, in order; a pass that copies an Inst and rewrites its operands must
// clone Args first.
type Inst struct {
	Op     Opcode
	Cmp    Cond
	Dst    Value
	A      Value
	B      Value
	C      Value
	D      Value
	Target string
	Args   []Value
	Phi    []PhiArg
	// pos is the source span the instruction comes from, scope the
	// inlined call it came through (0: the function's own code, k:
	// Function.inlines[k-1]) (debug.go).
	pos, scope int32
}

// TermKind classifies a block terminator.
type TermKind uint8

const (
	TermReturn TermKind = iota
	TermBranch
	TermIf
	TermExit
)

// Cond is the predicate of a conditional terminator. CondNZ tests A != 0;
// CondTestZ and CondTestNZ test the bits A and B share (A & B == 0, != 0),
// which only instruction selection forms, on targets with a bit-test
// branch (testbranch.go); the others compare A with B as signed integers.
type Cond uint8

const (
	CondNZ Cond = iota
	CondEq
	CondNe
	CondLt
	CondLe
	CondGt
	CondGe
	CondTestZ
	CondTestNZ
)

// Term is a block terminator. TermIf transfers control to Then when Cmp holds
// for (A, B) and to Else otherwise; TermBranch jumps to Then; TermReturn and
// TermExit hand Value to the caller or the operating system.
type Term struct {
	Kind  TermKind
	Cmp   Cond
	A, B  Value
	Then  string
	Else  string
	Value Value
}

// Block is a basic block in the backend IR.
type Block struct {
	Label string
	Insts []Inst
	Term  Term
	Cold  bool
	Hot   bool // a profile showed it among the most executed blocks
}

// Class is the register class a value crosses a call boundary in: a
// parameter or result of class ClassFloat (a binary64) travels in the
// target's floating-point argument registers (§5.1: x86-64 XMM0–7,
// AArch64 V0–V7, RISC-V fa0–fa7), one of ClassInt in its integer
// argument registers. Both are 64-bit words, so the class never changes
// a value, only where it is passed.
type Class uint8

const (
	ClassInt Class = iota
	ClassFloat
)

// Signature is a function's calling convention: the class of each
// parameter, in order, and of the result. C, when set, is the platform's
// C calling convention the function is called with (ffi.go): a foreign
// function, or a HILANG function C code calls.
type Signature struct {
	Params []Class
	Result Class
	C      *CConv
}

// CConv places a call's arguments and results by the platform's C ABI
// (System V x86-64, AAPCS64, RISC-V LP64D; cabi.go). The IR arguments
// are machine words, a C argument becoming one or more of them (a struct
// by value is its eightbytes).
type CConv struct {
	// Locs is each IR argument's location: a color, or −1−k for stack
	// word k of the outgoing area.
	Locs []int
	// Stack is the number of outgoing stack words the call uses,
	// including RetBuf's.
	Stack int
	// Results are the colors the result's words come back in: none for
	// void, one for a scalar (or a one-word struct), more for a struct
	// returned in registers, which the call stores at the address of IR
	// argument RetBuf (kept in its stack word across the call).
	Results []int
	RetBuf  int
	// VectorArgs is, for a variadic call on x86-64, the number of vector
	// registers the arguments use (passed in AL); −1 otherwise.
	VectorArgs int
	// Symbol is a foreign function's C symbol, the target of the call's
	// relocation (several declarations may name one C function, each a
	// prototype of it); empty for a function C code calls.
	Symbol string
}

// linkSymbol is the symbol a call to target with signature sig is
// relocated against.
func (sig Signature) linkSymbol(target string) string {
	if sig.C != nil && sig.C.Symbol != "" {
		return sig.C.Symbol
	}
	return target
}

// equal reports whether c and o place everything alike.
func (c *CConv) equal(o *CConv) bool {
	if c == nil || o == nil {
		return c == o
	}
	return c.Stack == o.Stack && c.RetBuf == o.RetBuf && c.VectorArgs == o.VectorArgs && c.Symbol == o.Symbol &&
		slices.Equal(c.Locs, o.Locs) && slices.Equal(c.Results, o.Results)
}

// Function is one compiled function in the backend IR.
type Function struct {
	Name string
	// Params is the class of each parameter (their count is the arity)
	// and Result the class of the returned value.
	Params []Class
	Result Class
	// C is set on a function C code calls (a callback, ffi.go): its
	// parameters arrive by the C ABI, and its prologue and epilogue keep
	// the registers C's callers expect while giving the body the arena.
	C      *CConv
	Blocks []Block
	Facts  Facts
	// Lowering decisions, reported by Emit.
	regionResets, arraysFreed, exnJoins int
	fences, fencesElided, sessionOps    int
	tensorRewrites, tensorFusions       int
	tensorSaturated, tensorBudgetHit    int
	tensorClaims                        []string // tensor-equal payloads (tensor.go), the build's claims
	// regallocDeleted is the register allocator's witness: per block, the
	// indices (into the block before allocation) of the Movs it deleted.
	regallocDeleted [][]int
	// witness records, while a validated stage runs, the correspondence
	// its rewrite makes (witness.go); nil otherwise.
	witness *witnessLog
	// src is the declaration the function compiles (debug.go).
	src funcSource
	// inlines are the calls of source functions inlined into it, and
	// debugValues where register allocation put the values their
	// parameters are bound to (debug.go).
	inlines     []inlineScope
	debugValues map[int]*debugValue
	// Register renamings made by CFG return duplication, carried through
	// the optimizer queries until source positions can be applied.
	returnCopies []returnCopy
}

// Module is the backend IR for one compilation unit.
type Module struct {
	Entry     string
	Functions []Function
	// build are the inputs Lower built the module from, which a
	// constant-result claim re-checks its constant against (constresult.go).
	build  *buildInputs
	Target Target
	// CPU is the target CPU's instruction-set extensions; instruction
	// selection uses exactly these (cpu.go).
	CPU Features
	// Laws are the source program's kernel-proved equations, applied by
	// the e-graph as rewrite rules.
	Laws []egLaw
	// Heap reports that the module allocates: the entry sets up the arena
	// and the arena registers are reserved.
	Heap bool
	// data is the representation chosen for each data type.
	data *dataLayout
	// rodata is the module's constant pool, the items OpDataAddr names.
	rodata *rodataPool
	// argvProbes are the command lines validation runs the entry wrapper
	// on (entryArgvProbes); nil when the entry reads none.
	argvProbes [][]string
	// External maps the functions the module calls but another object
	// defines (separate compilation) to their signatures; a call to one is
	// a relocation.
	External map[string]Signature
	// Freestanding: no operating system (Options.Freestanding).
	Freestanding bool
	// CRuntime: C code is linked in (Options.CRuntime).
	CRuntime bool
	// Exports are the functions a library module defines for other
	// objects (separate.go), and a program's interrupt handlers, which
	// the startup object's vector table enters.
	Exports []string
	// Interrupts are the program's interrupt handlers (freestanding.go).
	Interrupts []Interrupt
	// BPF describes an eBPF program for its loader: section, license and
	// maps (bpf_program.go); nil on other targets.
	BPF *BPFProgram
	// bpfStackBefore holds the module's texts while the bpf-stack stage
	// validates its rewrites: the payload of their claims.
	bpfStackBefore []byte
	// clonedFrom names, while a module stage validates its rewrites, the
	// function each function the stage appended is a clone of (an index
	// of the functions before the stage).
	clonedFrom []int
	// closures counts the closure constructors defunctionalization made
	// and handlersExpanded the handle expressions inlined.
	closures, handlersExpanded int
	// profileBytes is the size of the profile counter area at the arena
	// base in an instrumented build, 0 otherwise.
	profileBytes int
}

// moduleEnv is what every function encoder of a module needs to know
// beyond the function: what the entry sets up at startup, the target
// CPU instruction selection uses, and the signature of every function a
// call may name.
type moduleEnv struct {
	heap         bool // the module allocates: reserve the arena
	profileBytes int  // instrumented: counters at the arena base
	freestanding bool // no operating system: the startup object's hooks
	threadAreas  bool // C code is linked: spawn gives each thread a TLS area
	cpu          Features
	rf           *regFile // the allocator's register file (debug locations)
	sigs         map[string]Signature
	// indirect are the indirect-branch targets: functions other objects
	// call and address-taken ones (addressTaken).
	indirect map[string]bool
	// flush: the module buffers standard output, so the exits the
	// encoders make (overflow, arena exhaustion) call hi%flush first.
	flush bool
}

func (m *Module) env() moduleEnv {
	env := moduleEnv{heap: m.Heap, profileBytes: m.profileBytes, freestanding: m.Freestanding, threadAreas: m.CRuntime, cpu: m.CPU,
		rf: regFileOf(m), sigs: m.signatures(), indirect: addressTaken(m), flush: m.flushesOutput()}
	return env
}

// Equal reports whether s and o are the same calling convention.
func (s Signature) Equal(o Signature) bool {
	return s.Result == o.Result && slices.Equal(s.Params, o.Params) && s.C.equal(o.C)
}

// paramClass is the class of parameter i (ClassInt out of range).
func (fn *Function) paramClass(i uint64) Class {
	if i < uint64(len(fn.Params)) {
		return fn.Params[i]
	}
	return ClassInt
}

// Signature is fn's calling convention.
func (fn *Function) Signature() Signature {
	return Signature{Params: fn.Params, Result: fn.Result, C: fn.C}
}

// signatures maps every function of m and every external one it calls to
// its signature.
func (m *Module) signatures() map[string]Signature {
	sigs := make(map[string]Signature, len(m.Functions)+len(m.External))
	for name, sig := range m.External {
		sigs[name] = sig
	}
	for i := range m.Functions {
		sigs[m.Functions[i].Name] = m.Functions[i].Signature()
	}
	return sigs
}

// Signature reports the signature of the function name that m defines or
// calls externally.
func (m *Module) Signature(name string) (Signature, bool) {
	for i := range m.Functions {
		if m.Functions[i].Name == name {
			return m.Functions[i].Signature(), true
		}
	}
	sig, ok := m.External[name]
	return sig, ok
}

// Report records backend optimization decisions for manifests and tests.
type Report struct {
	InstructionsIn  int
	InstructionsOut int
	ConstantsFolded int
	BranchesFolded  int
	// OverflowChecksRemoved counts checked operations the range analysis
	// proved in range and turned into wrapping ones.
	OverflowChecksRemoved int
	// ChangesRefused counts optimizations undone because no prover
	// proved them.
	ChangesRefused        int
	ValuesNumbered        int
	DeadCodeRemoved       int
	BlocksMerged          int
	ColdBlocks            int
	BlocksReordered       int
	EvidenceSlots         int
	FunctionsInlined      int
	InlinePlansExact      int // inlining plans proved optimal (planInlining)
	TailCallsEliminated   int
	LoopInvariantsHoisted int
	LoopsCreated          int
	SuperoptRewrites      int
	MovesCoalesced        int
	StackBytes            int
	Spills                int
	Rematerialized        int
	ValidationHash        string
	RegistersUsed         int
	LoadsEliminated       int // memopt: redundant loads and forwarded stores
	AllocsEliminated      int // sroa: non-escaping blocks scalar-replaced or dead, allocation deleted
	FrameBlocks           int // bpf-stack: eBPF allocations placed in their function's stack frame
	RegionResets          int // region-arena: arenas reset at region exit
	ArraysFreed           int // lifetime-place: frees at last linear reads
	ExceptionJoins        int // exn-to-join: throws lowered to cold exits
	FencesInserted        int // atom-linearize: fences around shared atomic sections
	FencesElided          int // atom-linearize: atomic sections over owned arrays
	SessionOps            int // session-lower: channel operations
	LoopsVectorized       int // vectorize: loops split into SIMD body and scalar epilogue
	SIMDSynthesized       int // simd-synth: lane programs found and proved
	Closures              int // closure constructors made by defunctionalization
	HandlersExpanded      int // handler-specialize: handle expressions inlined
	LoopsUnrolled         int // unroll-by-grade: loops fully unrolled
	CTBranchesConverted   int // ct-branchless: branches of constant-time functions made selects
	ConstantTimeVerified  int // ct-restrict: constant_time functions verified
	FlowFunctionsVerified int // flow-check-ir: functions whose flow contract held after optimization
	NoAllocVerified       int // no-alloc-verify: no_alloc functions verified
	Syscalls              int // io-syscall-lower: system calls emitted
	ProfileCounters       int // block counters of an instrumented build
	ProfileColdBlocks     int // blocks a profile showed never ran
	ProfileHotBlocks      int // blocks a profile showed among the hottest
	RegionsVerified       int // region-arena: regions verifyRegions checked
	CallsDeduplicated     int // deterministic calls replaced by an identical dominating one
	SaturationIterations  int // e-graph rule iterations
	SaturatedFunctions    int // e-graphs that reached a fixpoint within egMaxIters
	RewritesRefused       int // e-graph rule instances no proof supported
	EGraphsReused         int // e-graphs saturated on top of an earlier version's (egraph_merge.go)
	BlocksCrossJumped     int // cfg-egraph: blocks merged into a congruent block (cfg_egraph.go)
	CFGSaturations        int // cfg-egraph: functions the block e-graph changed
	TensorRewrites        int // simd-synth: tensor e-graph rule unions (tensor.go)
	TensorFusions         int // simd-synth: matrix operations fused instead of materialized
	TensorSaturations     int // tensor e-graphs that saturated to a fixpoint
	TensorBudgetHits      int // tensor e-graphs that reached their node budget
	PipelineRounds        int // total outer optimization rounds executed
	PipelineCycles        int // fixpoint loops stopped deterministically on state-hash cycle
	PipelineBudgetHits    int // fixpoint loops stopped by round budget
	InlineSearchEvals     int // search nodes across inlining plans
	InlineBudgetHits      int // inlining plans that exhausted their search budget unproved
	SuperoptCandidates    int // superoptimizer candidate evaluations
	SuperoptBudgetHits    int // superoptimizer windows that hit candidate budget
	MemWalkBudgetHits     int // memory-SSA queries that hit step budget
	RangeNarrowingCapped  int // range-analysis narrowing loops that hit iteration cap
	// Data representations chosen per type (unbox, sentinel-repr,
	// tag-minimize): enum, unboxed, sentinel, packed and boxed types.
	DataEnum, DataUnboxed, DataSentinel, DataPacked, DataBoxed int
	// Grades is each function's worst-case instruction count and WCET its
	// latency-weighted cycle bound ("ω" when loops or recursion leave it
	// unbounded).
	Grades, WCET map[string]string
	Strategies   []string
	// Validation is the translation-validation record of every stage that
	// changed a function, and of every check (validation.go).
	Validation []PassValidation
	// MachineProved lists the functions whose encoded machine code the
	// lifter proved equal to their allocated MIR (machine-value-graph);
	// MachineDecoded those only decoded and structure-checked, each with
	// the reason the lift or the proof did not succeed.
	MachineProved  []string
	MachineDecoded []MachineGap
	// ruleClaims are the proved e-graph unions of the pass running now,
	// collected into its validation record (validation.go).
	ruleClaims []ruleClaim
	// calls are the call summaries the provers model calls by
	// (callsummary.go), nil before Optimize computes them.
	calls callSummaries
	// symbolic caches symbolicOutcome by function text hash for the
	// translation validation of this report's stages; Merge drops it.
	symbolic map[hash.Hash]symbolicPair
	// removedCosts keeps the cost bound of each function inlined away,
	// by grade name, computed just before its removal: the grade of a
	// user function whose body lives on only inside its callers.
	removedCosts map[string]costBound
}

// Merge accumulates another backend report into r.
func (r *Report) Merge(other Report) {
	r.InstructionsIn += other.InstructionsIn
	r.InstructionsOut += other.InstructionsOut
	r.ConstantsFolded += other.ConstantsFolded
	r.BranchesFolded += other.BranchesFolded
	r.OverflowChecksRemoved += other.OverflowChecksRemoved
	r.ChangesRefused += other.ChangesRefused
	r.ValuesNumbered += other.ValuesNumbered
	r.DeadCodeRemoved += other.DeadCodeRemoved
	r.BlocksMerged += other.BlocksMerged
	r.ColdBlocks += other.ColdBlocks
	r.BlocksReordered += other.BlocksReordered
	r.EvidenceSlots += other.EvidenceSlots
	r.FunctionsInlined += other.FunctionsInlined
	r.InlinePlansExact += other.InlinePlansExact
	r.TailCallsEliminated += other.TailCallsEliminated
	r.LoopInvariantsHoisted += other.LoopInvariantsHoisted
	r.LoopsCreated += other.LoopsCreated
	r.SuperoptRewrites += other.SuperoptRewrites
	r.MovesCoalesced += other.MovesCoalesced
	if other.StackBytes > r.StackBytes {
		r.StackBytes = other.StackBytes
	}
	r.Spills += other.Spills
	r.Rematerialized += other.Rematerialized
	if other.RegistersUsed > r.RegistersUsed {
		r.RegistersUsed = other.RegistersUsed
	}
	if other.ValidationHash != "" {
		r.ValidationHash = other.ValidationHash
	}
	r.LoadsEliminated += other.LoadsEliminated
	r.AllocsEliminated += other.AllocsEliminated
	r.FrameBlocks += other.FrameBlocks
	r.RegionResets += other.RegionResets
	r.ArraysFreed += other.ArraysFreed
	r.ExceptionJoins += other.ExceptionJoins
	r.FencesInserted += other.FencesInserted
	r.FencesElided += other.FencesElided
	r.SessionOps += other.SessionOps
	r.LoopsVectorized += other.LoopsVectorized
	r.SIMDSynthesized += other.SIMDSynthesized
	r.Closures += other.Closures
	r.HandlersExpanded += other.HandlersExpanded
	r.LoopsUnrolled += other.LoopsUnrolled
	r.CTBranchesConverted += other.CTBranchesConverted
	r.ConstantTimeVerified += other.ConstantTimeVerified
	r.FlowFunctionsVerified += other.FlowFunctionsVerified
	r.NoAllocVerified += other.NoAllocVerified
	r.Syscalls += other.Syscalls
	r.ProfileCounters += other.ProfileCounters
	r.ProfileColdBlocks += other.ProfileColdBlocks
	r.ProfileHotBlocks += other.ProfileHotBlocks
	r.RegionsVerified += other.RegionsVerified
	r.CallsDeduplicated += other.CallsDeduplicated
	r.SaturationIterations += other.SaturationIterations
	r.SaturatedFunctions += other.SaturatedFunctions
	r.RewritesRefused += other.RewritesRefused
	r.EGraphsReused += other.EGraphsReused
	r.BlocksCrossJumped += other.BlocksCrossJumped
	r.CFGSaturations += other.CFGSaturations
	r.TensorRewrites += other.TensorRewrites
	r.TensorFusions += other.TensorFusions
	r.TensorSaturations += other.TensorSaturations
	r.TensorBudgetHits += other.TensorBudgetHits
	r.PipelineRounds += other.PipelineRounds
	r.PipelineCycles += other.PipelineCycles
	r.PipelineBudgetHits += other.PipelineBudgetHits
	r.InlineSearchEvals += other.InlineSearchEvals
	r.InlineBudgetHits += other.InlineBudgetHits
	r.SuperoptCandidates += other.SuperoptCandidates
	r.SuperoptBudgetHits += other.SuperoptBudgetHits
	r.MemWalkBudgetHits += other.MemWalkBudgetHits
	r.RangeNarrowingCapped += other.RangeNarrowingCapped
	r.DataEnum += other.DataEnum
	r.DataUnboxed += other.DataUnboxed
	r.DataSentinel += other.DataSentinel
	r.DataPacked += other.DataPacked
	r.DataBoxed += other.DataBoxed
	r.Strategies = append(r.Strategies, other.Strategies...)
	r.Validation = append(r.Validation, other.Validation...)
	r.MachineProved = append(r.MachineProved, other.MachineProved...)
	r.MachineDecoded = append(r.MachineDecoded, other.MachineDecoded...)
}

// Inverse returns the predicate that holds exactly when c does not. CondNZ
// has no inverse predicate in this encoding; callers swap the targets instead.
func (c Cond) Inverse() (Cond, bool) {
	switch c {
	case CondEq:
		return CondNe, true
	case CondNe:
		return CondEq, true
	case CondLt:
		return CondGe, true
	case CondLe:
		return CondGt, true
	case CondGt:
		return CondLe, true
	case CondGe:
		return CondLt, true
	case CondTestZ:
		return CondTestNZ, true
	case CondTestNZ:
		return CondTestZ, true
	}
	return c, false
}

// Swapped returns the predicate p such that (b p a) == (a c b).
func (c Cond) Swapped() Cond {
	switch c {
	case CondLt:
		return CondGt
	case CondLe:
		return CondGe
	case CondGt:
		return CondLt
	case CondGe:
		return CondLe
	}
	return c
}

// Holds evaluates the predicate on concrete operands.
func (c Cond) Holds(a, b uint64) bool {
	switch c {
	case CondNZ:
		return a != 0
	case CondEq:
		return a == b
	case CondNe:
		return a != b
	case CondLt:
		return int64(a) < int64(b)
	case CondLe:
		return int64(a) <= int64(b)
	case CondGt:
		return int64(a) > int64(b)
	case CondGe:
		return int64(a) >= int64(b)
	case CondTestZ:
		return a&b == 0
	case CondTestNZ:
		return a&b != 0
	}
	return false
}

// CondOf maps a set-on-compare opcode to its predicate.
func CondOf(op Opcode) (Cond, bool) {
	switch op {
	case OpSetEq:
		return CondEq, true
	case OpSetNe:
		return CondNe, true
	case OpSetLt:
		return CondLt, true
	case OpSetLe:
		return CondLe, true
	case OpSetGt:
		return CondGt, true
	case OpSetGe:
		return CondGe, true
	}
	return CondNZ, false
}

// SetOf maps a comparison predicate back to its set-on-compare opcode.
func SetOf(c Cond) (Opcode, bool) {
	switch c {
	case CondEq:
		return OpSetEq, true
	case CondNe:
		return OpSetNe, true
	case CondLt:
		return OpSetLt, true
	case CondLe:
		return OpSetLe, true
	case CondGt:
		return OpSetGt, true
	case CondGe:
		return OpSetGe, true
	}
	return OpMov, false
}
