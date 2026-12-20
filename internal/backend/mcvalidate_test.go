package backend

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"golang.org/x/arch/x86/x86asm"

	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/vg"
)

func loadTestdata(t *testing.T, name string) core.ModuleData {
	t.Helper()
	src, err := os.ReadFile("../../testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	return md
}

// emitMachine compiles md for target through allocation and encodes it.
func emitMachine(t *testing.T, md core.ModuleData, target Target, opt int) (*Module, []byte, []FuncMap) {
	t.Helper()
	m, err := Build(md, target, archFeatures(target), nil)
	if err != nil {
		t.Fatal(err)
	}
	var rep Report
	if err := Optimize(m, opt, &rep, testEngine(t)); err != nil {
		t.Fatal(err)
	}
	if err := exposeModuleTailCalls(m, &rep); err != nil {
		t.Fatal(err)
	}
	formAndNot(m)
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, opt); err != nil {
		t.Fatal(err)
	}
	obj, err := EncodeObject(m)
	if err != nil {
		t.Fatal(err)
	}
	return m, obj.Text, obj.Funcs
}

func TestMachineStructure(t *testing.T) {
	for _, file := range []string{"reduce.hi", "matrix_kernels.hi", "threads.hi"} {
		md := loadTestdata(t, file)
		for _, target := range []Target{X86_64, AArch64} {
			_, code, maps := emitMachine(t, md, target, 2)
			for fi := range maps {
				if err := checkMachineStructure(target, code, maps, fi); err != nil {
					t.Fatalf("%s %s: %v", file, target, err)
				}
			}
			// Corrupt the first instruction of a function's second block
			// (or its first): an opcode byte no decoder accepts there.
			fm := maps[0]
			at := fm.BlockStarts[min(1, len(fm.BlockStarts)-1)]
			bad := append([]byte(nil), code...)
			if target == AArch64 {
				bad[at], bad[at+1], bad[at+2], bad[at+3] = 0xff, 0xff, 0xff, 0xff
			} else {
				bad[at] = 0x06 // push es: invalid in 64-bit mode
			}
			if err := checkMachineStructure(target, bad, maps, 0); err == nil {
				t.Fatalf("%s %s: corrupted block at %#x accepted", file, target, at)
			}
		}
	}
}

func TestMachineStructureRejectsBoundaryInsideSecondFunction(t *testing.T) {
	// nop; ret, followed by mov eax, 1; ret.
	code := []byte{0x90, 0xc3, 0xb8, 1, 0, 0, 0, 0xc3}
	maps := []FuncMap{
		{Name: "first", End: 2, BlockStarts: []int{0, 1}},
		{Name: "second", Start: 2, End: len(code), BlockStarts: []int{2, 7}},
	}
	starts := indexMachineFunctions(maps)
	var d machineDecoder
	for _, fm := range maps {
		_, err := d.checked(X86_64, code, fm, starts, false)
		if err != nil {
			t.Fatal(err)
		}
	}
	bad := maps[1]
	bad.BlockStarts = []int{2, 3}
	_, err := d.checked(X86_64, code, bad, starts, false)
	if err == nil || !strings.Contains(err.Error(), "block 1 starts inside an instruction at 0x3") {
		t.Fatalf("wrong error for an interior boundary: %v", err)
	}
}

func TestMachineStructureRebasesRepeatedArmBranches(t *testing.T) {
	code := []byte{0, 0, 0}
	start := len(code)
	for _, word := range []uint32{0x14000001, 0x14000001, armRet} {
		code = binary.LittleEndian.AppendUint32(code, word)
	}
	fm := FuncMap{Name: "f", Start: start, End: len(code), BlockStarts: []int{start, start + 4, start + 8}}
	var d machineDecoder
	insts, err := d.checked(AArch64, code, fm, nil, true)
	if err != nil {
		t.Fatal(err)
	}
	if insts[0].target != start+4 || insts[1].target != start+8 {
		t.Fatalf("branch targets %#x and %#x, want %#x and %#x", insts[0].target, insts[1].target, start+4, start+8)
	}
	bad := fm
	bad.BlockStarts = []int{start, start + 1}
	if _, err := d.checked(AArch64, code, bad, nil, true); err == nil ||
		!strings.Contains(err.Error(), "starts inside an instruction") {
		t.Fatalf("non-boundary block start: %v", err)
	}
	fm.End--
	if _, err := d.checked(AArch64, code, fm, nil, true); err == nil ||
		!strings.Contains(err.Error(), "3 trailing bytes") {
		t.Fatalf("truncated instruction: %v", err)
	}
}

func TestMachineValueGraphSkipsUnliftableDeadBlock(t *testing.T) {
	code := []byte{
		0xb8, 7, 0, 0, 0, // mov eax, 7
		0xeb, 7, // jump over the dead block
		0xb8, 33, 0, 0, 0, // dead: mov eax, 33
		0x50, 0xc3, // push rax; ret (not liftable)
		0x48, 0x83, 0xc0, 5, 0xc3, // add rax, 5; ret
	}
	fm := FuncMap{Name: "f", End: len(code), BlockStarts: []int{0, 7, 14}}
	var d machineDecoder
	decode := func() []machineInst {
		t.Helper()
		insts, err := d.checked(X86_64, code, fm, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		return insts
	}
	var g vg.Graph
	want := &Function{Name: "f", Blocks: []Block{{Label: "entry", Term: Term{Kind: TermReturn, Value: immediate(12)}}}}
	ra, ok := valueGraphAllocated(&g, want, &x86RegFile, X86_64)
	if !ok {
		t.Fatal("could not graph the reference result")
	}
	rb, ok := liftMachine(&g, X86_64, decode(), fm, nil, &x86RegFile)
	if !ok || !vg.Prove(&g, ra, rb, vgBudget) {
		t.Fatal("dead block affected the lifted result")
	}
	code[6] = 0 // make the unliftable block reachable
	if _, err := liftFunction(X86_64, decode(), fm, nil, &x86RegFile); err == nil {
		t.Fatal("accepted the now reachable unsupported instruction")
	}
}

// TestMachineValueGraph proves the machine code of random programs equal
// to their allocated MIR by lifting it, and re-checks every claim.
func TestMachineValueGraph(t *testing.T) {
	var mu sync.Mutex
	functions, proved := 0, 0
	t.Run("seeds", func(t *testing.T) {
		for seed := range 40 {
			t.Run(fmt.Sprint(seed), func(t *testing.T) {
				t.Parallel()
				g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
				_, rep, err := Emit(g.module(), hash.Hash{}, Options{Target: X86_64, CPU: archFeatures(X86_64), Opt: 2}, testEngine(t))
				if err != nil {
					t.Fatal(err)
				}
				verifyClaims(t, &rep)
				mu.Lock()
				defer mu.Unlock()
				for _, v := range rep.Validation {
					if v.Pass != stageEncode {
						continue
					}
					functions++
					if v.Claims[0].Relation == relMachineValueGraph {
						proved++
					}
				}
			})
		}
	})
	t.Logf("%d of %d functions proved by machine value graphs", proved, functions)
	if functions == 0 || proved*10 < functions*3 {
		t.Fatalf("%d of %d functions proved by machine value graphs, want ≥ 30%%", proved, functions)
	}
}

// Swapping the register operands of an encoded sub breaks the proof.
func TestMachineValueGraphCatchesSwap(t *testing.T) {
	for seed := range 40 {
		g := &programGen{r: rand.New(rand.NewPCG(uint64(seed), 99))}
		m, code, maps := emitMachine(t, g.module(), X86_64, 2)
		rf := regFileOf(m)
		starts := indexMachineFunctions(maps)
		for _, fm := range maps {
			var fn *Function
			for i := range m.Functions {
				if m.Functions[i].Name == fm.Name {
					fn = &m.Functions[i]
				}
			}
			var d machineDecoder
			prove := func(code []byte) bool {
				gr := &vg.Graph{}
				ra, ok := valueGraphAllocated(gr, fn, rf, X86_64)
				if !ok {
					return false
				}
				decoded, err := d.decode(X86_64, code, fm.Start, fm.End)
				if err != nil {
					return false
				}
				rb, ok := liftMachine(gr, X86_64, decoded, fm, starts, rf)
				return ok && vg.Prove(gr, ra, rb, vgBudget)
			}
			if !prove(code) {
				continue
			}
			insts, err := d.decode(X86_64, code, fm.Start, fm.End)
			if err != nil {
				t.Fatal(err)
			}
			for _, mi := range insts {
				in := mi.x86
				ra, okA := in.Args[0].(x86asm.Reg)
				rb, okB := in.Args[1].(x86asm.Reg)
				if in.Op != x86asm.SUB || !okA || !okB || ra == rb || in.Len != 3 {
					continue
				}
				// REX.W 29 /r: swap ModRM.reg and ModRM.rm with the REX
				// bits extending them.
				bad := append([]byte(nil), code...)
				rex, modrm := bad[mi.at], bad[mi.at+2]
				bad[mi.at] = rex&^5 | rex>>2&1 | rex&1<<2
				bad[mi.at+2] = modrm&0xc0 | modrm&7<<3 | modrm>>3&7
				if prove(bad) {
					t.Fatalf("seed %d %s: sub with swapped operands at %#x proved", seed, fm.Name, mi.at)
				}
				return
			}
		}
	}
	t.Fatal("no proved function with a register-register sub")
}

// Every native target lifts and proves the entry (the argument parse's
// byte loads and checked arithmetic, an inlined counted loop and select)
// and a recursive function's calls, branches and selects. eBPF, whose
// verifier rejects recursion, proves the same entry over a non-recursive
// program, every function of it. The entry reads n from the command
// line, so neither folds to a constant.
func TestMachineValueGraphProvesEveryTarget(t *testing.T) {
	const common = `
  fn sumTo (n : Int) (acc : Int) : Int
    = if n ≤ 0 then acc else sumTo (n -% 1) (acc +% n)

  fn pick (a : Int) (b : Int) : Int
    = if a < b then (a +% 5) *% 3 else a -% b
`
	native := "module example::lifted where\n" + common + `
  fn fib (n : Int) : Int
    = if n < 2 then pick n 3 else fib (n -% 1) +% fib (n -% 2)

  fn main (n : Int) : Int
    = pick (sumTo n 0) (fib n)
`
	ebpf := "module example::lifted where\n" + common + `
  fn main (n : Int) : Int
    = pick (sumTo n 0) (pick n 7 *% n)
`
	decode := func(text string) core.ModuleData {
		src := []byte(text)
		m, err := core.Elaborate(src, hash.Bytes(src))
		if err != nil {
			t.Fatal(err)
		}
		md, err := core.Decode(m)
		if err != nil {
			t.Fatal(err)
		}
		return md
	}
	nativeMod, ebpfMod := decode(native), decode(ebpf)
	rv23, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		target Target
		cpu    Features
	}{{X86_64, 0}, {AArch64, 0}, {RISCV64, 0}, {RISCV64, rv23}, {BPF, 0}} {
		md, want := nativeMod, []string{"main", "fib$body"}
		if tc.target == BPF {
			md, want = ebpfMod, []string{"main"}
		}
		_, rep, err := Emit(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 2}, testEngine(t))
		if err != nil {
			t.Fatalf("%s %s: %v", tc.target, tc.cpu, err)
		}
		for _, w := range want {
			if !slices.Contains(rep.MachineProved, w) {
				t.Errorf("%s %s: %s not proved (proved %v, decoded %v)", tc.target, tc.cpu, w, rep.MachineProved, rep.MachineDecoded)
			}
		}
		if tc.target == BPF && len(rep.MachineDecoded) != 0 {
			t.Errorf("bpf: functions not machine-proved: %v", rep.MachineDecoded)
		}
		verifyClaims(t, &rep)
	}
}

// Every function of the benchmark corpus is machine-proved on every
// target: x86-64, AArch64 and RISC-V at their baseline and with every
// extension (BMI, AVX2; LSE, CSSC; RVA23), and Wasm32/Wasm64, whose
// function bodies are lifted from the stack machine. Every claim
// re-checks.
func TestMachineValidatesBenchmarkCorpus(t *testing.T) {
	files, err := filepath.Glob("../../benchmarks/*.hi")
	if err != nil || len(files) == 0 {
		t.Fatalf("no benchmarks: %v", err)
	}
	rv23, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		target Target
		cpu    Features
	}{{X86_64, 0}, {X86_64, archFeatures(X86_64)}, {AArch64, 0}, {AArch64, archFeatures(AArch64)},
		{RISCV64, 0}, {RISCV64, rv23}, {WASM32, 0}, {WASM32, featureSet(FeatureThreads)}, {WASM64, 0}}
	for _, file := range files {
		md := loadTestdata(t, "../benchmarks/"+filepath.Base(file))
		for _, tc := range cases {
			t.Run(fmt.Sprintf("%s/%s/%s", filepath.Base(file), tc.target, tc.cpu), func(t *testing.T) {
				t.Parallel()
				_, rep, err := Emit(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 4}, testEngine(t))
				if err != nil {
					t.Fatal(err)
				}
				for _, gap := range rep.MachineDecoded {
					t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
				}
				if len(rep.MachineProved) == 0 {
					t.Error("no function machine-proved")
				}
				verifyClaims(t, &rep)
			})
		}
	}
}

// liftTargets are the targets and CPUs the float and atomic lifting tests
// cover: each native target at its baseline and with every extension
// (SSE2 and AVX2/BMI; LL/SC and LSE; RV64GC and RVA23), and Wasm.
func liftTargets(t *testing.T) []struct {
	target Target
	cpu    Features
} {
	rv23, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	return []struct {
		target Target
		cpu    Features
	}{{X86_64, 0}, {X86_64, archFeatures(X86_64)}, {AArch64, 0}, {AArch64, archFeatures(AArch64)},
		{RISCV64, 0}, {RISCV64, rv23}, {WASM32, 0}, {WASM64, 0}}
}

// emitProved compiles md and fails unless every function's machine code
// is proved equal to its allocated MIR and every claim re-checks.
func emitProved(t *testing.T, md core.ModuleData, target Target, cpu Features) Report {
	t.Helper()
	_, rep, err := Emit(md, hash.Hash{}, Options{Target: target, CPU: cpu, Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, gap := range rep.MachineDecoded {
		t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
	}
	if len(rep.MachineProved) == 0 {
		t.Error("no function machine-proved")
	}
	verifyClaims(t, &rep)
	return rep
}

// The binary64 operations (arithmetic, square root, the IEEE comparisons,
// both conversions and moves between register files and spill slots)
// lift on every target: SSE2 (cmpsd masks, the saturating cvttsd2si
// sequence), AArch64 FP (fcmp + cset, fcvtzs), the D extension (feq/flt/
// fle, the NaN-masked fcvt.l.d) and Wasm's f64 instructions.
func TestMachineLiftsFloats(t *testing.T) {
	md := loadTestdata(t, "floats.hi")
	for _, tc := range liftTargets(t) {
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			emitProved(t, md, tc.target, tc.cpu)
		})
	}
}

// The atomics lift on every target: x86-64's xchg, lock xadd and lock
// cmpxchg (and its seq_cst load, a plain mov), AArch64's ldar/stlr with
// the LL/SC loops or FEAT_LSE ldaddal/casal, RISC-V's fenced ld/sd,
// amoadd and lr/sc loop, and Wasm's.
func TestMachineLiftsAtomics(t *testing.T) {
	src := []byte(`module example::atomics where

  total fn work (s : Shared) (n : Int) : Int
    = let old = atomic_add s 0 n in
      let first = atomic_cas s 1 0 (n +% 5) in
      let stored = atomic_set s 0 (old +% first) in
      atomic_get s 0 +% atomic_get s 1 +% stored

  total fn main (n : Int) : Int
    = work (shared_new 2) n
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range liftTargets(t) {
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			rep := emitProved(t, md, tc.target, tc.cpu)
			atomics := 0
			for _, v := range rep.Validation {
				if v.Pass == stageEncode && len(v.Claims) > 0 && v.Claims[0].Relation == relMachineValueGraph {
					atomics++
				}
			}
			if atomics == 0 {
				t.Error("no machine-value-graph claim")
			}
		})
	}
}

// Changing one floating-point operation in the encoded code breaks the
// proof: fadd to fsub on AArch64, addsd to subsd on x86-64, fadd.d to
// fsub.d on RISC-V.
func TestMachineFloatLiftCatchesWrongOperation(t *testing.T) {
	md := loadTestdata(t, "floats.hi")
	for _, target := range []Target{X86_64, AArch64, RISCV64} {
		m, code, maps := emitLowered(t, md, target, 0)
		rf := regFileOf(m)
		starts := indexMachineFunctions(maps)
		mutated := false
		for _, fm := range maps {
			var fn *Function
			for i := range m.Functions {
				if m.Functions[i].Name == fm.Name {
					fn = &m.Functions[i]
				}
			}
			var d machineDecoder
			prove := func(code []byte) error {
				insts, err := d.decode(target, code, fm.Start, fm.End)
				if err != nil {
					return err
				}
				_, _, err = proveLifted(&vg.Graph{}, fn, rf, target, func() (*Function, error) {
					return liftFunction(target, insts, fm, starts, rf)
				})
				return err
			}
			if err := prove(code); err != nil {
				t.Fatalf("%s %s: %v", target, fm.Name, err)
			}
			bad := append([]byte(nil), code...)
			insts, err := d.decode(target, code, fm.Start, fm.End)
			if err != nil {
				t.Fatal(err)
			}
			for _, mi := range insts {
				switch {
				case target == X86_64 && mi.x86.Op == x86asm.ADDSD:
					for at := mi.at; at+1 < mi.at+mi.size; at++ {
						if bad[at] == 0x0f && bad[at+1] == 0x58 {
							bad[at+1], mutated = 0x5c, true
							break
						}
					}
				case target == AArch64 && mi.arm.Enc&0xffe0fc00 == 0x1e602800:
					binary.LittleEndian.PutUint32(bad[mi.at:], mi.arm.Enc|0x1000)
					mutated = true
				case target == RISCV64 && mi.rv.Enc&0xfe00707f == 0x02000053:
					binary.LittleEndian.PutUint32(bad[mi.at:], mi.rv.Enc|0x08000000)
					mutated = true
				}
				if mutated {
					break
				}
			}
			if mutated {
				if prove(bad) == nil {
					t.Errorf("%s %s: the mutated floating-point operation proved", target, fm.Name)
				}
				break
			}
		}
		if !mutated {
			t.Errorf("%s: no floating-point addition to mutate", target)
		}
	}
}

// emitLowered compiles md for target and cpu through Lower, SSA
// destruction and allocation, as Emit does, and encodes it.
func emitLowered(t *testing.T, md core.ModuleData, target Target, cpu Features) (*Module, []byte, []FuncMap) {
	t.Helper()
	m, rep, err := Lower(md, hash.Hash{}, Options{Target: target, CPU: cpu, Opt: 2}, testEngine(t))
	if err != nil {
		t.Fatal(err)
	}
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	obj, err := EncodeObject(m)
	if err != nil {
		t.Fatal(err)
	}
	return m, obj.Text, obj.Funcs
}

// spawn and join (clone, the child's stack and arena, the futex wait)
// lift as their MIR operations on every native target, and Wasm runs the
// spawned function at the spawn: every function of a threaded program is
// machine-proved.
func TestMachineLiftsThreads(t *testing.T) {
	md := loadTestdata(t, "threads.hi")
	for _, tc := range liftTargets(t) {
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			emitProved(t, md, tc.target, tc.cpu)
		})
	}
}

// The output lock (hi%lock: compare-and-swaps and the futex wait;
// hi%unlock: the decrement, store and futex wake) and the writers that
// hold it lift on every target, wasi-threads' memory.atomic.wait64 and
// notify included: a program whose threads print is machine-proved.
func TestMachineLiftsOutputLock(t *testing.T) {
	md := loadTestdata(t, "threads_print.hi")
	for _, tc := range liftTargets(t) {
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			emitProved(t, md, tc.target, tc.cpu)
		})
	}
}

// With C code linked (CRuntime) spawn also carves the child's TLS area
// from its stack mapping, copies the TLS image and clones with
// CLONE_SETTLS: that sequence lifts as OpSpawn too on every native
// target, so the threaded program stays machine-proved.
func TestMachineLiftsThreadAreas(t *testing.T) {
	md := loadTestdata(t, "threads.hi")
	for _, tc := range liftTargets(t) {
		if wasiTarget(tc.target) {
			continue
		}
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			_, rep, err := Emit(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 2, CRuntime: true}, testEngine(t))
			if err != nil {
				t.Fatal(err)
			}
			for _, gap := range rep.MachineDecoded {
				t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
			}
			verifyClaims(t, &rep)
		})
	}
}

// Vectorized map, fill and fold loops with broadcast float invariants
// lift on every target: on x86-64 (SSE2 and AVX2) the code of each
// OpVector is the encoder's over its allocated operands.
func TestMachineLiftsVectorLoops(t *testing.T) {
	src := []byte(`module t::fvec where
  total fn ramp (1 a : Array Float) (n : Int) (i : Int) : Array Float
    ensures len(result) = len(a)
    decreases n - i
    = if i ≥ n then a else ramp (array_set a i (float_of_int i * 0.25 - 3.0)) n (i + 1)

  total fn scale (xs : Array Float) (n : Int) (1 d : Array Float) (i : Int) : Array Float
    requires 0 ≤ i ∧ n ≤ len(xs) ∧ n ≤ len(d)
    ensures len(result) = len(d)
    decreases n - i
    = if n ≤ i then d else scale xs n (array_set d i (array_get xs i * 3.0 + 1.0)) (i + 1)

  total fn main (n : Int) : Int
    = let a = ramp (array_new n 0.0) n 0 in let s = scale a n (array_new n 0.0) 0 in float_bits (array_get s (n - 1))
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range liftTargets(t) {
		t.Run(fmt.Sprintf("%s/%s", tc.target, tc.cpu), func(t *testing.T) {
			t.Parallel()
			_, rep, err := Emit(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 4}, testEngine(t))
			if err != nil {
				t.Fatal(err)
			}
			for _, gap := range rep.MachineDecoded {
				t.Errorf("%s not machine-proved: %s", gap.Function, gap.Reason)
			}
			verifyClaims(t, &rep)
		})
	}
}
