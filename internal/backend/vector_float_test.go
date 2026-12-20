package backend

import (
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"golang.org/x/arch/arm64/arm64asm"

	"hilang/internal/core"
	"hilang/internal/hash"
)

// floatLoopModule builds three loops over n binary64 elements:
//
//	src[k] = 0.1·k ± 1e16 (+ for odd k)   (IntToFloat: stays scalar)
//	dst[k] = mapped(src[k])                 (a map loop)
//	acc = acc₀ ⊖ dst[k]                     (a fold loop, ⊖ = fold)
//
// and exits with the accumulator's 64 bits folded to the 8 of a status.
// The ±1e16 terms cancel only in element order, so a reassociated sum
// differs from the scalar loop's.
func floatLoopModule(n uint64, mapped func(x Value, next func() Value) ([]Inst, Value), fold Opcode, acc0 float64) *Module {
	r := func(id int) Value { return Value{Kind: VReg, ID: id} }
	imm := immediate
	f := func(x float64) Value { return imm(math.Float64bits(x)) }
	reg := 100
	next := func() Value {
		reg++
		return r(reg)
	}
	body, value := mapped(r(9), next)
	body = append([]Inst{{Op: OpLoad, Dst: r(9), A: r(2), B: r(7)}}, body...)
	body = append(body, Inst{Op: OpStore, A: r(4), B: r(7), C: value}, Inst{Op: OpAdd, Dst: r(8), A: r(7), B: imm(1)})
	blocks := []Block{
		{Label: "entry", Insts: []Inst{
			{Op: OpAlloc, Dst: r(1), A: imm(n + 1)},
			{Op: OpStore, A: r(1), B: imm(0), C: imm(n)},
			{Op: OpAdd, Dst: r(2), A: r(1), B: imm(8)}, // src
			{Op: OpAlloc, Dst: r(3), A: imm(n + 1)},
			{Op: OpStore, A: r(3), B: imm(0), C: imm(n)},
			{Op: OpAdd, Dst: r(4), A: r(3), B: imm(8)}, // dst
			// Binary64 loop invariants in registers.
			{Op: OpIntToFloat, Dst: r(40), A: imm(n + 3)},
			{Op: OpFMul, Dst: r(41), A: r(40), B: f(-0.375)},
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "init_head", Insts: []Inst{{Op: OpPhi, Dst: r(5), Phi: []PhiArg{{Pred: "entry", Value: imm(0)}, {Pred: "init_body", Value: r(6)}}}},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: r(5), B: imm(n), Then: "init_body", Else: "map_pre"}},
		{Label: "init_body", Insts: []Inst{
			{Op: OpIntToFloat, Dst: r(20), A: r(5)},
			{Op: OpFMul, Dst: r(21), A: r(20), B: f(0.1)},
			{Op: OpAnd, Dst: r(22), A: r(5), B: imm(1)},
			{Op: OpShl, Dst: r(23), A: r(22), B: imm(63)},
			{Op: OpXor, Dst: r(24), A: r(23), B: f(-1e16)},
			{Op: OpFAdd, Dst: r(25), A: r(21), B: r(24)},
			{Op: OpStore, A: r(2), B: r(5), C: r(25)},
			{Op: OpAdd, Dst: r(6), A: r(5), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "init_head"}},
		{Label: "map_pre", Term: Term{Kind: TermBranch, Then: "map_head"}},
		{Label: "map_head", Insts: []Inst{{Op: OpPhi, Dst: r(7), Phi: []PhiArg{{Pred: "map_pre", Value: imm(0)}, {Pred: "map_body", Value: r(8)}}}},
			Term: Term{Kind: TermIf, Cmp: CondLt, A: r(7), B: imm(n), Then: "map_body", Else: "sum_pre"}},
		{Label: "map_body", Insts: body, Term: Term{Kind: TermBranch, Then: "map_head"}},
		{Label: "sum_pre", Term: Term{Kind: TermBranch, Then: "sum_head"}},
		{Label: "sum_head", Insts: []Inst{
			{Op: OpPhi, Dst: r(11), Phi: []PhiArg{{Pred: "sum_pre", Value: imm(0)}, {Pred: "sum_body", Value: r(12)}}},
			{Op: OpPhi, Dst: r(13), Phi: []PhiArg{{Pred: "sum_pre", Value: f(acc0)}, {Pred: "sum_body", Value: r(14)}}},
		}, Term: Term{Kind: TermIf, Cmp: CondLt, A: r(11), B: imm(n), Then: "sum_body", Else: "done"}},
		{Label: "sum_body", Insts: []Inst{
			{Op: OpLoad, Dst: r(15), A: r(4), B: r(11)},
			{Op: fold, Dst: r(14), A: r(13), B: r(15)},
			{Op: OpAdd, Dst: r(12), A: r(11), B: imm(1)},
		}, Term: Term{Kind: TermBranch, Then: "sum_head"}},
		{Label: "done", Insts: []Inst{
			{Op: OpSar, Dst: r(30), A: r(13), B: imm(32)},
			{Op: OpXor, Dst: r(31), A: r(13), B: r(30)},
			{Op: OpSar, Dst: r(32), A: r(31), B: imm(16)},
			{Op: OpXor, Dst: r(33), A: r(31), B: r(32)},
			{Op: OpSar, Dst: r(34), A: r(33), B: imm(8)},
			{Op: OpXor, Dst: r(35), A: r(33), B: r(34)},
			{Op: OpAnd, Dst: r(36), A: r(35), B: imm(0xff)},
		}, Term: Term{Kind: TermExit, Value: r(36)}},
	}
	return &Module{Entry: "main", Target: X86_64, Heap: true, Functions: []Function{{Name: "main", Blocks: blocks}}}
}

// floatMaps are the lane programs of the float tests: binary64 lane
// operations with an invariant, a second step reading the first, a
// unary square root of the absolute value (an integer and mixed in), and
// several invariants, constants and registers (r40 and r41, set before
// the loops), broadcast from C and Args.
var floatMaps = []struct {
	name   string
	mapped func(x Value, next func() Value) ([]Inst, Value)
}{
	{"fmul", func(x Value, next func() Value) ([]Inst, Value) {
		d := next()
		return []Inst{{Op: OpFMul, Dst: d, A: x, B: immediate(math.Float64bits(1.0 / 3))}}, d
	}},
	{"fdiv-fsub", func(x Value, next func() Value) ([]Inst, Value) {
		d, e := next(), next()
		return []Inst{{Op: OpFDiv, Dst: d, A: x, B: immediate(math.Float64bits(7))}, {Op: OpFSub, Dst: e, A: x, B: d}}, e
	}},
	{"fsqrt-abs", func(x Value, next func() Value) ([]Inst, Value) {
		d, e := next(), next()
		return []Inst{{Op: OpAnd, Dst: d, A: x, B: immediate(math.MaxInt64)}, {Op: OpFSqrt, Dst: e, A: d}}, e
	}},
	{"fadd-neg", func(x Value, next func() Value) ([]Inst, Value) {
		d, e := next(), next()
		return []Inst{{Op: OpFAdd, Dst: d, A: x, B: x}, {Op: OpXor, Dst: e, A: d, B: immediate(1 << 63)}}, e
	}},
	{"fmul-fadd", func(x Value, next func() Value) ([]Inst, Value) {
		d, e := next(), next()
		return []Inst{{Op: OpFMul, Dst: d, A: x, B: immediate(math.Float64bits(3))},
			{Op: OpFAdd, Dst: e, A: d, B: immediate(math.Float64bits(1))}}, e
	}},
	{"fmul-registers", func(x Value, next func() Value) ([]Inst, Value) {
		a, b, c, d, e := next(), next(), next(), next(), next()
		return []Inst{
			{Op: OpFMul, Dst: a, A: x, B: Value{Kind: VReg, ID: 40}},
			{Op: OpFAdd, Dst: b, A: a, B: immediate(math.Float64bits(0.25))},
			{Op: OpFSub, Dst: c, A: Value{Kind: VReg, ID: 41}, B: b},
			{Op: OpFDiv, Dst: d, A: c, B: immediate(math.Float64bits(3))},
			{Op: OpFAdd, Dst: e, A: d, B: Value{Kind: VReg, ID: 40}},
		}, e
	}},
}

// vectorizeFloatModule vectorizes m for target and checks the map loop
// became a binary64 map and the accumulation an ordered fold.
func vectorizeFloatModule(t *testing.T, m *Module, target Target, lanes int, n uint64, fold string) {
	t.Helper()
	var rep Report
	vectorizeLoops(&m.Functions[0], target, lanes, &rep)
	if n < uint64(lanes) {
		return
	}
	var kinds []string
	for _, b := range m.Functions[0].Blocks {
		for _, in := range b.Insts {
			if in.Op == OpVector {
				kinds = append(kinds, in.Target)
			}
		}
	}
	if len(kinds) != 2 || !strings.HasPrefix(kinds[0], "map:f") && !strings.HasPrefix(kinds[0], "map:and") || kinds[1] != "fold-"+fold+":" {
		t.Fatalf("%s n=%d: vector programs %q, want a binary64 map and fold-%s", target, n, kinds, fold)
	}
}

// Binary64 maps and ordered folds vectorize and compute exactly what the
// scalar loops do: the interpreter's run of the vectorized program equals
// its run of the scalar one bit for bit, and so do the native x86-64
// runs (SSE2, and AVX2 when the host has it) of the encoded program.
func TestFloatVectorLoopsAreExact(t *testing.T) {
	cpus := []Features{0}
	if hostX86Features(t).Has(FeatureAVX2) {
		cpus = append(cpus, featureSet(FeatureAVX2))
	}
	folds := []struct {
		op   Opcode
		name string
		acc0 float64
	}{{OpFAdd, "fadd", 3}, {OpFSub, "fsub", -0.0}, {OpFMul, "fmul", 1}}
	for _, cpu := range cpus {
		for _, n := range []uint64{0, 1, 3, 4, 9, 64} {
			for _, mp := range floatMaps {
				for _, fd := range folds {
					want, err := Interpret(floatLoopModule(n, mp.mapped, fd.op, fd.acc0), nil, 1<<22, nil)
					if err != nil {
						t.Fatal(err)
					}
					m := floatLoopModule(n, mp.mapped, fd.op, fd.acc0)
					m.CPU = cpu
					lanes := vectorLanes(X86_64, cpu)
					vectorizeFloatModule(t, m, X86_64, lanes, n, fd.name)
					got, err := Interpret(m, nil, 1<<22, nil)
					if err != nil {
						t.Fatal(err)
					}
					if got.Exit != want.Exit || got.Trapped != want.Trapped {
						t.Fatalf("cpu %s n=%d %s/%s: vectorized exit %d, scalar %d", cpu, n, mp.name, fd.name, got.Exit, want.Exit)
					}
					if runtime.GOARCH != "amd64" {
						continue
					}
					var rep Report
					if err := lowerFromSSA(m, &rep); err != nil {
						t.Fatal(err)
					}
					if _, err := Allocate(m, 2); err != nil {
						t.Fatal(err)
					}
					code, err := Encode(m)
					if err != nil {
						t.Fatal(err)
					}
					if got := runX86(t, code); uint64(got) != want.Exit&0xff {
						t.Fatalf("cpu %s n=%d %s/%s: native exit %d, scalar %d", cpu, n, mp.name, fd.name, got, want.Exit&0xff)
					}
				}
			}
		}
	}
}

// The ordered fold is the scalar loop's: a sum whose ±1e16 terms cancel
// pairwise only in element order is not reassociated, so a vectorized
// sum of [−1e16+0, 1e16+0.1, …] ends where the scalar one does, while the
// lane-wise (reassociated) sum ends elsewhere.
func TestFloatFoldIsNotReassociated(t *testing.T) {
	const n = 8
	identity := func(x Value, next func() Value) ([]Inst, Value) {
		d := next()
		return []Inst{{Op: OpFMul, Dst: d, A: x, B: immediate(math.Float64bits(1))}}, d
	}
	in := func(k int) float64 {
		v := 0.1 * float64(k)
		if k%2 == 1 {
			return v + 1e16
		}
		return v - 1e16
	}
	ordered, laneWise := 3.0, [2]float64{}
	for k := range n {
		ordered += in(k)
		laneWise[k%2] += in(k)
	}
	if reassociated := 3 + (laneWise[0] + laneWise[1]); reassociated == ordered {
		t.Fatalf("the inputs do not distinguish orders: %v", ordered)
	}
	m := floatLoopModule(n, identity, OpFAdd, 3)
	vectorizeFloatModule(t, m, X86_64, 2, n, "fadd")
	got, err := Interpret(m, nil, 1<<20, nil)
	if err != nil {
		t.Fatal(err)
	}
	bits := math.Float64bits(ordered)
	bits ^= uint64(int64(bits) >> 32)
	bits ^= uint64(int64(bits) >> 16)
	bits ^= uint64(int64(bits) >> 8)
	if got.Exit != bits&0xff {
		t.Fatalf("exit %d, want the ordered sum's %d", got.Exit, bits&0xff)
	}
}

// The binary64 lane programs and folds run under node's SIMD128.
func TestFloatVectorLoopsRunOnWasm(t *testing.T) {
	node, err := exec.LookPath("node")
	if err != nil {
		t.Skip("node is not installed")
	}
	shim := filepath.Join(t.TempDir(), "run.js")
	if err := os.WriteFile(shim, []byte(`const fs = require('fs'); let code = 0;
WebAssembly.instantiate(fs.readFileSync(process.argv[2]), { wasi_snapshot_preview1: { proc_exit: (c) => { code = c; throw 0; } } })
  .then(({instance}) => { try { Object.values(instance.exports).find(v => typeof v === 'function')(); } catch (e) {} process.exit(code); });`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, n := range []uint64{5, 64} {
		for _, mp := range floatMaps {
			for _, fd := range []Opcode{OpFAdd, OpFSub} {
				want, err := Interpret(floatLoopModule(n, mp.mapped, fd, 2), nil, 1<<22, nil)
				if err != nil {
					t.Fatal(err)
				}
				m := floatLoopModule(n, mp.mapped, fd, 2)
				m.Target = WASM32
				vectorizeFloatModule(t, m, WASM32, 2, n, foldName(fd))
				var rep Report
				if err := lowerFromSSA(m, &rep); err != nil {
					t.Fatal(err)
				}
				if _, err := Allocate(m, 2); err != nil {
					t.Fatal(err)
				}
				code, err := Encode(m)
				if err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(t.TempDir(), "m.wasm")
				if err := os.WriteFile(path, code, 0o644); err != nil {
					t.Fatal(err)
				}
				err = exec.Command(node, shim, path).Run()
				got := 0
				if ee, ok := err.(*exec.ExitError); ok {
					got = ee.ExitCode()
				} else if err != nil {
					t.Fatal(err)
				}
				if uint64(got) != want.Exit&0xff {
					t.Fatalf("n=%d %s/%s: exit %d, scalar %d", n, mp.name, foldName(fd), got, want.Exit&0xff)
				}
			}
		}
	}
}

// NEON's binary64 lane operations and the fold's scalar steps decode,
// with an independent disassembler, to the instructions they document.
func TestNeonFloatLanesDecode(t *testing.T) {
	m := floatLoopModule(6, floatMaps[1].mapped, OpFSub, 1)
	m.Target = AArch64
	vectorizeFloatModule(t, m, AArch64, 2, 6, "fsub")
	var rep Report
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	code, err := Encode(m)
	if err != nil {
		t.Fatal(err)
	}
	var text []string
	for at := 0; at+4 <= len(code); at += 4 {
		if inst, err := arm64asm.Decode(code[at : at+4]); err == nil {
			text = append(text, inst.String())
		}
	}
	all := strings.Join(text, "\n")
	for _, want := range []string{"FDIV V3.2D, V0.2D, V2.2D", "FSUB V4.2D, V0.2D, V3.2D", "FMOV D5, X10",
		"FSUB D5, D5, D0", "MOV D6, V0.D[1]", "FSUB D5, D5, D6", "FMOV X16, D5"} {
		if !strings.Contains(all, want) {
			t.Errorf("no %q in the encoded loops", want)
		}
	}
	for _, w := range []uint32{0x4e60d400 | 2<<16 | 1<<5 | 3, 0x6ee1f800 | 1<<5 | 3, 0x6e60fc00 | 2<<16 | 1<<5 | 3} {
		if _, err := arm64asm.Decode(binary.LittleEndian.AppendUint32(nil, w)); err != nil {
			t.Errorf("%#08x: %v", w, err)
		}
	}
}

// A HILANG program over Float arrays — a map (x·3 + 1) and a dot product
// — compiles, at the default level and for every vector target, into a
// binary64 map and an ordered fold that the optimizer proved (an unproved
// vectorization is undone), and the result is the scalar program's.
func TestFloatProgramVectorizes(t *testing.T) {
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

  total fn dot (a : Array Float) (b : Array Float) (n : Int) (i : Int) (acc : Float) : Float
    requires 0 ≤ i ∧ n ≤ len(a) ∧ n ≤ len(b)
    decreases n - i
    = if n ≤ i then acc else dot a b n (i + 1) (acc + array_get a i * array_get b i)

  total fn main (n : Int) : Int
    = let a = ramp (array_new n 0.0) n 0 in let s = scale a n (array_new n 0.0) 0 in float_bits (dot a s n 0 0.5)
`)
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	md, err := core.Decode(m)
	if err != nil {
		t.Fatal(err)
	}
	if md, _, err = core.Midend(md); err != nil {
		t.Fatal(err)
	}
	rv, err := ParseCPU(RISCV64, "rva23u64", nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		target Target
		cpu    Features
	}{{X86_64, 0}, {X86_64, featureSet(FeatureAVX2)}, {AArch64, 0}, {WASM32, 0}, {RISCV64, rv}} {
		mod, _, err := Lower(md, hash.Hash{}, Options{Target: tc.target, CPU: tc.cpu, Opt: 4}, testEngine(t))
		if err != nil {
			t.Fatal(err)
		}
		var kinds []string
		for i := range mod.Functions {
			for _, b := range mod.Functions[i].Blocks {
				for _, in := range b.Insts {
					if in.Op == OpVector {
						kinds = append(kinds, in.Target)
					}
				}
			}
		}
		all := strings.Join(kinds, " ")
		if !strings.Contains(all, "map:fmul x c;fadd t0 c1") || !strings.Contains(all, "fold-fadd:fmul x y") {
			t.Fatalf("%s %s: vector programs %q, want a binary64 map and an ordered dot product", tc.target, tc.cpu, kinds)
		}
		for _, n := range []uint64{0, 1, 7, 100} {
			acc := 0.5
			for i := range n {
				x := float64(i)*0.25 - 3.0
				acc += x * (x*3.0 + 1.0)
			}
			res, err := Interpret(mod, []uint64{n}, 1<<22, nil)
			if err != nil {
				t.Fatal(err)
			}
			if want := math.Float64bits(acc); res.Trapped || res.Exit&0xff != want&0xff {
				t.Fatalf("%s n=%d: exit %d, want %d", tc.target, n, res.Exit, want&0xff)
			}
		}
	}
}

// A NEON lane program over several invariants, (r41 − (x·r40 + 0.25)) / 3
// + r40, reads the first it meets from v2 (c = r41) and the others from
// v18 on (c1 = r40, c2 = 0.25, c3 = 3), staged as d18… by the parallel
// copy and broadcast in place.
func TestVectorInvariantsBroadcast(t *testing.T) {
	m := floatLoopModule(6, floatMaps[5].mapped, OpFAdd, 1)
	m.Target = AArch64
	vectorizeFloatModule(t, m, AArch64, 2, 6, "fadd")
	var rep Report
	if err := lowerFromSSA(m, &rep); err != nil {
		t.Fatal(err)
	}
	if _, err := Allocate(m, 2); err != nil {
		t.Fatal(err)
	}
	code, err := Encode(m)
	if err != nil {
		t.Fatal(err)
	}
	var text []string
	for at := 0; at+4 <= len(code); at += 4 {
		if inst, err := arm64asm.Decode(code[at : at+4]); err == nil {
			text = append(text, inst.String())
		}
	}
	all := strings.Join(text, "\n")
	for _, want := range []string{"DUP V18.2D, V18.D[0]", "DUP V19.2D, V19.D[0]", "DUP V20.2D, V20.D[0]",
		"DUP V2.2D, X12", "FMUL V3.2D, V0.2D, V18.2D", "FADD V4.2D, V3.2D, V19.2D", "FSUB V3.2D, V2.2D, V4.2D",
		"FDIV V4.2D, V3.2D, V20.2D", "FADD V3.2D, V4.2D, V18.2D"} {
		if !strings.Contains(all, want) {
			t.Errorf("no %q in the encoded loops:\n%s", want, all)
		}
	}
}
