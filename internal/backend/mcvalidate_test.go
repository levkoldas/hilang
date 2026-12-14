package backend

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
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

// Every native target and eBPF lifts and proves the entry (the argument
// parse's byte loads and checked arithmetic, an inlined counted loop and
// select) and a recursive function's calls, branches and selects. The
// entry reads n from the command line, so neither folds to a constant.
func TestMachineValueGraphProvesEveryTarget(t *testing.T) {
	src := []byte(`module example::lifted where

  fn sumTo (n : Int) (acc : Int) : Int
    = if n ≤ 0 then acc else sumTo (n -% 1) (acc +% n)

  fn pick (a : Int) (b : Int) : Int
    = if a < b then (a +% 5) *% 3 else a -% b

  fn fib (n : Int) : Int
    = if n < 2 then pick n 3 else fib (n -% 1) +% fib (n -% 2)

  fn main (n : Int) : Int
    = pick (sumTo n 0) (fib n)
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	rv23, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		target Target
		cpu    Features
	}{{X86_64, 0}, {AArch64, 0}, {RISCV64, 0}, {RISCV64, rv23}, {BPF, 0}} {
		_, rep, err := Emit(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 2}, testEngine(t))
		if err != nil {
			t.Fatalf("%s %s: %v", tc.target, tc.cpu, err)
		}
		for _, want := range []string{"main", "fib$body"} {
			if !slices.Contains(rep.MachineProved, want) {
				t.Errorf("%s %s: %s not proved (proved %v, decoded %v)", tc.target, tc.cpu, want, rep.MachineProved, rep.MachineDecoded)
			}
		}
		verifyClaims(t, &rep)
	}
}
