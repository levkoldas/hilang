package backend

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"strconv"
	"testing"

	"hilang/internal/core"
	"hilang/internal/ir"
)

// programGen builds random but terminating CORE modules that exercise
// checked and wrapping arithmetic, division (whose guards exit with 76 or
// 74), control flow, matches, calls and self recursion in tail,
// accumulator and non-tail positions. Programs that exit through an
// arithmetic trap are compared by their exit status.
type programGen struct {
	r      *rand.Rand
	funcs  []genFunc
	arrays int // arrays named so far
}

type genFunc struct {
	name   string
	params int
}

func gLit(v uint64) *core.Term { return &core.Term{Kind: core.KLit, Name: "int", Value: v} }
func gVar(n string) *core.Term { return &core.Term{Kind: core.KVar, Name: n} }
func gPrim(op string, a, b *core.Term) *core.Term {
	return &core.Term{Kind: core.KPrim, Name: op, Args: []*core.Term{a, b}}
}
func gIf(c, t, e *core.Term) *core.Term {
	return &core.Term{Kind: core.KIf, Args: []*core.Term{c, t, e}}
}
func gLet(name string, bound, body *core.Term) *core.Term {
	return &core.Term{Kind: core.KLet, Binds: []*core.Binding{{Name: name, Mult: ir.Unrestricted}}, Args: []*core.Term{bound, body}}
}
func gApp(f string, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KApp, Args: append([]*core.Term{gVar(f)}, args...)}
}

// gArray applies an array builtin at element type Int, the erased type
// argument first as elaboration leaves it.
func gArray(f string, args ...*core.Term) *core.Term {
	return gApp(f, append([]*core.Term{{Kind: core.KCon, Name: "Int"}}, args...)...)
}

var genConstants = []uint64{0, 1, 2, 3, 5, 7, 10, 16, 31, 63, 64, 100, 255, 1 << 20, 1 << 40,
	^uint64(0), ^uint64(0) - 6, 1 << 63, (1 << 63) - 1, 0x123456789}

var genDivisors = []uint64{2, 3, 5, 7, 10, 16, 1000, ^uint64(0) - 2, ^uint64(0) - 7, 1 << 32, 6, 1}

func (g *programGen) literal() *core.Term {
	if g.r.IntN(3) == 0 {
		return gLit(uint64(g.r.Int64N(41) - 20))
	}
	return gLit(genConstants[g.r.IntN(len(genConstants))])
}

func (g *programGen) expr(vars []string, depth int, self int) *core.Term {
	if depth <= 0 || g.r.IntN(6) == 0 {
		if len(vars) > 0 && g.r.IntN(3) != 0 {
			return gVar(vars[g.r.IntN(len(vars))])
		}
		return g.literal()
	}
	sub := func() *core.Term { return g.expr(vars, depth-1, self) }
	switch k := g.r.IntN(25); {
	case k >= 23:
		// Bit counting and and-not: instructions or expansions depending
		// on the target CPU.
		if g.r.IntN(4) == 0 {
			return gPrim("&", sub(), gPrim("^", sub(), gLit(^uint64(0))))
		}
		return gApp([]string{"popcount", "clz", "ctz"}[g.r.IntN(3)], sub())
	case k < 8:
		// Wrapping arithmetic is twice as likely as checked arithmetic,
		// so most programs run to their end.
		ops := []string{"+", "-", "*", "+%", "-%", "*%", "+%", "-%", "*%", "&", "|", "^", "==", "!=", "<", "<=", ">", ">="}
		return gPrim(ops[g.r.IntN(len(ops))], sub(), sub())
	case k < 10:
		var divisor *core.Term
		switch g.r.IntN(5) {
		case 0, 1:
			divisor = gLit(genDivisors[g.r.IntN(len(genDivisors))])
		case 2, 3:
			// Provably nonzero: the range analysis removes the guard.
			divisor = gPrim("+", gPrim("&", sub(), gLit(15)), gLit(1))
		default:
			// Possibly zero or -1: the guards stay.
			divisor = gPrim("-%", gPrim("&", sub(), gLit(3)), gLit(1))
		}
		op := "/"
		if g.r.IntN(2) == 0 {
			op = "%"
		}
		return gPrim(op, sub(), divisor)
	case k < 11:
		ops := []string{"<<", ">>"}
		var count *core.Term
		if g.r.IntN(2) == 0 {
			count = gLit(uint64(g.r.IntN(70)))
		} else {
			count = gPrim("&", sub(), gLit(63))
		}
		return gPrim(ops[g.r.IntN(2)], sub(), count)
	case k < 14:
		return gIf(gPrim([]string{"<", "==", "<=", "!="}[g.r.IntN(4)], sub(), sub()), sub(), sub())
	case k < 16:
		name := "l" + strconv.Itoa(g.r.IntN(1000))
		return gLet(name, sub(), g.expr(append(append([]string(nil), vars...), name), depth-1, self))
	case k < 17:
		cases := []*core.Case{}
		for i := range g.r.IntN(3) + 1 {
			cases = append(cases, &core.Case{
				Pattern: &core.Pattern{Kind: core.PatLiteral, Lit: strconv.Itoa(i)},
				Body:    sub(),
			})
		}
		cases = append(cases, &core.Case{Pattern: &core.Pattern{Kind: core.PatWildcard}, Body: sub()})
		return &core.Term{Kind: core.KMatch, Args: []*core.Term{gPrim("&", sub(), gLit(3))}, Cases: cases}
	case k >= 20:
		// Arrays: a fresh array, an updated copy and reads of both at
		// masked indices exercise forwarding, aliasing and copies.
		g.arrays++
		a := "a" + strconv.Itoa(g.arrays)
		idx := func() *core.Term { return gPrim("&", sub(), gLit(3)) }
		updated := gArray("array_set", gVar(a), idx(), sub())
		read := gPrim("+", gArray("array_get", updated, idx()), gArray("array_get", gVar(a), idx()))
		if g.r.IntN(2) == 0 {
			read = gPrim("+", read, sub()) // the array itself is no Int operand
		}
		return gLet(a, gArray("array_new", gLit(4), gLit(0)), read)
	default:
		if self == 0 {
			return sub()
		}
		f := g.funcs[g.r.IntN(self)]
		args := make([]*core.Term, f.params)
		for i := range args {
			args[i] = sub()
		}
		// Callee recursion is bounded by masking its fuel argument.
		args[0] = gPrim("&", args[0], gLit(7))
		return gApp(f.name, args...)
	}
}

// function builds f(n, ...) = if n <= 0 then base else rec, where rec calls f
// once with n - 1 in one of three positions.
func (g *programGen) function(i int) core.Decl {
	f := g.funcs[i]
	vars := []string{"n"}
	params := []*core.Binding{{Name: "n", Mult: ir.Unrestricted}}
	for p := 1; p < f.params; p++ {
		name := "p" + strconv.Itoa(p)
		vars = append(vars, name)
		params = append(params, &core.Binding{Name: name, Mult: ir.Unrestricted})
	}
	base := g.expr(vars, 3, i)
	args := []*core.Term{gPrim("-", gVar("n"), gLit(1))}
	for p := 1; p < f.params; p++ {
		args = append(args, g.expr(vars, 2, i))
	}
	call := gApp(f.name, args...)
	var rec *core.Term
	switch g.r.IntN(4) {
	case 0:
		rec = call
	case 1:
		rec = gPrim([]string{"+", "*", "+%", "*%", "^", "&", "|"}[g.r.IntN(7)], g.expr(vars, 2, i), call)
	case 2:
		rec = gPrim([]string{"-", "-%"}[g.r.IntN(2)], call, g.expr(vars, 2, i))
	default:
		rec = gLet("r", call, g.expr(append(vars, "r"), 2, i))
	}
	body := gIf(gPrim("<=", gVar("n"), gLit(0)), base, rec)
	if g.r.IntN(3) == 0 {
		body = g.expr(vars, 4, i)
	}
	return core.Decl{Kind: "fn", Name: f.name, Params: params, Body: body}
}

func (g *programGen) module() core.ModuleData {
	g.funcs = nil
	for i := range g.r.IntN(4) + 1 {
		g.funcs = append(g.funcs, genFunc{name: "f" + strconv.Itoa(i), params: g.r.IntN(3) + 1})
	}
	md := core.ModuleData{Module: "fuzz"}
	for i := range g.funcs {
		md.Decls = append(md.Decls, g.function(i))
	}
	mainBody := g.expr([]string{"x"}, 4, len(g.funcs))
	if g.r.IntN(2) == 0 {
		last := g.funcs[len(g.funcs)-1]
		// Large trip counts exercise closed forms; small ones, unrolling.
		args := []*core.Term{gPrim("&", gVar("x"), gLit(15))}
		if g.r.IntN(2) == 0 {
			args[0] = gVar("x")
		}
		for range last.params - 1 {
			args = append(args, g.expr([]string{"x"}, 2, len(g.funcs)-1))
		}
		mainBody = gApp(last.name, args...)
	}
	md.Decls = append(md.Decls, core.Decl{Kind: "fn", Name: "main", Params: []*core.Binding{{Name: "x", Mult: ir.Unrestricted}}, Body: mainBody})
	return md
}

var fuzzArgs = []uint64{0, 1, 2, 5, 9, 13, 100, 4242}

// fuzzResult is how a run ended: the returned value, or the exit status
// of an exit (an arithmetic trap among them).
type fuzzResult struct {
	value  uint64
	exited bool
}

func interpret(t *testing.T, m *Module, arg uint64) (uint64, error) {
	t.Helper()
	return newInterpreter(m, []uint64{arg}).run()
}

// runResult runs in's entry; err is non-nil when the run ran out of fuel,
// faulted or the code is malformed.
func runResult(in *irInterpreter) (fuzzResult, error) {
	v, err := in.run()
	var exit exitSignal
	if errors.As(err, &exit) {
		return fuzzResult{value: exit.code, exited: true}, nil
	}
	return fuzzResult{value: v}, err
}

// TestOptimizerDifferential checks that every stage of the pipeline preserves
// the meaning of random programs, and that the x86-64 executable agrees.
func TestOptimizerDifferential(t *testing.T) {
	seeds := 300
	if testing.Short() {
		seeds = 40
	}
	runNative := runtimeIsX86Linux()
	// Odd seeds target the x86-64 baseline, even ones every x86-64 feature
	// the backend uses (or, to run natively, those the host has).
	features := archFeatures(X86_64)
	if runNative {
		features = hostX86Features(t)
	}
	for seed := range seeds {
		cpu := features
		if seed%2 == 1 {
			cpu = 0
		}
		t.Run(fmt.Sprint(seed), func(t *testing.T) {
			t.Parallel()
			g := &programGen{}
			gen := func() core.ModuleData {
				g.r = rand.New(rand.NewPCG(uint64(seed), 99))
				return g.module()
			}
			ref, err := Build(gen(), X86_64, cpu, nil)
			if err != nil {
				t.Skipf("build: %v", err)
			}
			want := make([]fuzzResult, len(fuzzArgs))
			valid := make([]bool, len(fuzzArgs))
			for i, arg := range fuzzArgs {
				v, err := runResult(newInterpreter(ref, []uint64{arg}))
				if errors.Is(err, errFuel) || errors.Is(err, errTrap) {
					continue
				}
				if err != nil {
					t.Fatalf("reference: %v\n%s", err, dump(ref))
				}
				want[i], valid[i] = v, true
			}
			for _, opt := range []int{0, 1, 3, 4} {
				m, err := Build(gen(), X86_64, cpu, nil)
				if err != nil {
					t.Fatal(err)
				}
				expandBitCounts(m)
				var rep Report
				if opt > 0 {
					if err := Optimize(m, opt, &rep, testEngine(t)); err != nil {
						t.Fatalf("optimize: %v\n%s", err, dump(ref))
					}
				}
				check := func(stage string) {
					for i, arg := range fuzzArgs {
						if !valid[i] {
							continue
						}
						got, err := runResult(newInterpreter(m, []uint64{arg}))
						if err != nil || got != want[i] {
							t.Fatalf("opt %d %s: arg %d: got %+v (%v), want %+v\nreference:\n%s\noptimized:\n%s",
								opt, stage, arg, got, err, want[i], dump(ref), dump(m))
						}
					}
				}
				check("ssa")
				if err := exposeModuleTailCalls(m, &rep); err != nil {
					t.Fatal(err)
				}
				check("tailcalls")
				formAndNot(m)
				check("andn")
				if err := lowerFromSSA(m, &rep); err != nil {
					t.Fatal(err)
				}
				check("copies")
				if _, err := Allocate(m, opt); err != nil {
					t.Fatal(err)
				}
				func() {
					for i, arg := range fuzzArgs {
						if !valid[i] {
							continue
						}
						in := newInterpreter(m, []uint64{arg})
						in.rf = regFileOf(m)
						got, err := runResult(in)
						if err != nil || got != want[i] {
							t.Fatalf("opt %d allocated: arg %d: got %+v (%v), want %+v\nallocated:\n%s", opt, arg, got, err, want[i], dump(m))
						}
					}
				}()
				if _, err := ValidateModule(m); err != nil {
					t.Fatalf("%v\n%s", err, dump(m))
				}
				code, err := Encode(m)
				if err != nil {
					t.Fatalf("%v\n%s", err, dump(m))
				}
				if !runNative {
					continue
				}
				for i, arg := range fuzzArgs {
					if !valid[i] {
						continue
					}
					if got := runX86(t, code, strconv.FormatUint(arg, 10)); got != int(want[i].value&0xff) {
						t.Fatalf("opt %d native: arg %d: exit %d, want %d\nreference:\n%s\nallocated:\n%s",
							opt, arg, got, want[i].value&0xff, dump(ref), dump(m))
					}
				}
			}
		})
	}
}

func dump(m *Module) string {
	s := ""
	for i := range m.Functions {
		s += m.Functions[i].String()
	}
	return s
}
