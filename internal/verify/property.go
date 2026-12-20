package verify

import (
	"fmt"
	"math/rand/v2"
	"strings"

	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/syntax"
)

// propertyFuel bounds the interpreter steps of one property program.
const propertyFuel = 200_000_000

// boundaryInts are tried first for every Int parameter.
var boundaryInts = []int64{0, 1, -1, 2, -2, 7, -7, 100, -100, 1<<31 - 1, -1 << 31, 1<<63 - 1, -1 << 63}

// Properties tests every `@[property]` function of p: a function of Int,
// Nat and Bool parameters returning Bool. Inputs are generated (boundary
// values, then seeded random ones); the parameters' refinements admit or
// reject each input, because the elaborator checks the call. All admitted
// inputs run in one program, under the backend's reference interpreter and
// as a native binary, which must agree and hold the property. A failing
// input is shrunk toward zero.
func Properties(p Program, cases int, seed uint64) []Case {
	f, err := parse(p.Src)
	if err != nil {
		return []Case{{Name: p.Path, Mode: "property", Status: "fail", Detail: err.Error()}}
	}
	var out []Case
	for i := range f.Decls {
		d := &f.Decls[i]
		if !core.HasSyntaxAttr(d.Attributes, "property") {
			continue
		}
		c := Case{Name: p.Path + ":" + d.Name, Mode: "property"}
		c.Status, c.Detail = checkProperty(p, f, d, cases, seed)
		out = append(out, c)
	}
	return out
}

// paramKind is the generator of a parameter: "int", "nat" or "bool".
func paramKind(t *syntax.TypeExpr) (string, bool) {
	base := t
	for base != nil && (base.Kind == syntax.TypeRefine || base.Kind == syntax.TypeParen) {
		if base.Kind == syntax.TypeParen {
			base = base.Result
		} else {
			base = base.Left
		}
	}
	if base == nil {
		return "", false
	}
	switch base.Name {
	case "Int":
		return "int", true
	case "Nat":
		return "nat", true
	case "Bool":
		return "bool", true
	}
	return "", false
}

func checkProperty(p Program, f *syntax.File, d *syntax.Decl, cases int, seed uint64) (string, string) {
	binders := runtimeBinders(d)
	kinds := make([]string, len(binders))
	for i, b := range binders {
		k, ok := paramKind(b.Type)
		if !ok {
			return "skip", fmt.Sprintf("parameter %s has no generator (Int, Nat and Bool have)", b.Name)
		}
		kinds[i] = k
	}
	rng := rand.New(rand.NewPCG(seed, 0x4859))
	// Input n uses boundary values while they last (parameter i shifted
	// by 3i so parameters vary independently), then random ones.
	gen := func(k string, n, i int) string {
		boundary := n < len(boundaryInts)
		b := boundaryInts[(n+3*i)%len(boundaryInts)]
		switch k {
		case "bool":
			if boundary {
				return []string{"true", "false"}[(n+i)%2]
			}
			return []string{"true", "false"}[rng.IntN(2)]
		case "nat":
			if boundary {
				return literal(max(b, 0))
			}
			return literal(rng.Int64N(1 << 20))
		}
		if boundary {
			return literal(b)
		}
		return literal(rng.Int64N(1<<21) - 1<<20)
	}
	// Admit inputs that satisfy the parameters' refinements.
	var admitted [][]string
	discarded := 0
	for n := 0; len(admitted) < cases && n < 4*cases; n++ {
		args := make([]string, len(kinds))
		for i, k := range kinds {
			args[i] = gen(k, n, i)
		}
		if admits(p, f, d, args) {
			admitted = append(admitted, args)
		} else {
			discarded++
		}
	}
	if len(admitted) == 0 {
		return "fail", fmt.Sprintf("no generated input satisfies the parameters' refinements (%d discarded)", discarded)
	}
	// Exit status k+1 names the first input that falsifies the property.
	for start := 0; start < len(admitted); start += 200 {
		batch := admitted[start:min(start+200, len(admitted))]
		interp, native, err := runProperty(p, f, d, batch)
		if err != nil {
			return "fail", err.Error()
		}
		if interp != native {
			return "fail", fmt.Sprintf("interpreter and native binary disagree: %d vs %d", interp, native)
		}
		if interp != 0 {
			failing := shrink(p, f, d, kinds, batch[interp-1])
			return "fail", fmt.Sprintf("falsified by %s %s (shrunk from %s)", d.Name, strings.Join(failing, " "), strings.Join(batch[interp-1], " "))
		}
	}
	return "pass", fmt.Sprintf("%d inputs held under the interpreter and natively (%d discarded by refinements)", len(admitted), discarded)
}

func call(d *syntax.Decl, args []string) string {
	return d.Name + " " + strings.Join(args, " ")
}

// admits reports whether the elaborator accepts the call: the arguments
// satisfy the parameters' refinements.
func admits(p Program, f *syntax.File, d *syntax.Decl, args []string) bool {
	src := withEntry(p.Src, f, "fn hi_main : Bool = "+call(d, args))
	o := p.Opt
	o.SourcePath = p.Path
	_, _, err := compiler.Frontend(src, o)
	return err == nil
}

// propertyProgram exits k+1 for the first input k that falsifies d.
func propertyProgram(p Program, f *syntax.File, d *syntax.Decl, inputs [][]string) []byte {
	body := "0"
	for k := len(inputs) - 1; k >= 0; k-- {
		body = fmt.Sprintf("if %s then %s else %d", call(d, inputs[k]), body, k+1)
	}
	return withEntry(p.Src, f, "fn hi_main : Int = "+body)
}

func runProperty(p Program, f *syntax.File, d *syntax.Decl, inputs [][]string) (int, int, error) {
	src := propertyProgram(p, f, d, inputs)
	o := p.Opt
	o.SourcePath = p.Path
	res, rep, err := compiler.Interpret(src, o, nil, propertyFuel, nil)
	if err != nil {
		return 0, 0, fmt.Errorf("interpreter: %w: %s", err, firstError(rep.Diagnostics))
	}
	if res.Trapped {
		return 0, 0, fmt.Errorf("the property traps under the interpreter")
	}
	prog := p
	prog.Src = src
	out, err := prog.Native()
	if err != nil {
		return 0, 0, fmt.Errorf("native: %w", err)
	}
	return int(res.Exit), out.Exit, nil
}

// shrink reduces a falsifying input toward zero (false for Bool) while
// the property still fails under the interpreter.
func shrink(p Program, f *syntax.File, d *syntax.Decl, kinds []string, args []string) []string {
	cur := append([]string(nil), args...)
	fails := func(cand []string) bool {
		if !admits(p, f, d, cand) {
			return false
		}
		o := p.Opt
		o.SourcePath = p.Path
		res, _, err := compiler.Interpret(propertyProgram(p, f, d, [][]string{cand}), o, nil, propertyFuel, nil)
		return err == nil && !res.Trapped && res.Exit == 1
	}
	for range 64 {
		improved := false
		for i, k := range kinds {
			for _, smaller := range shrinkCandidates(k, cur[i]) {
				cand := append([]string(nil), cur...)
				cand[i] = smaller
				if fails(cand) {
					cur, improved = cand, true
					break
				}
			}
		}
		if !improved {
			break
		}
	}
	return cur
}

func shrinkCandidates(kind, arg string) []string {
	if kind == "bool" {
		if arg == "true" {
			return []string{"false"}
		}
		return nil
	}
	v, ok := parseLiteral(arg)
	if !ok || v == 0 {
		return nil
	}
	out := []string{"0", literal(v / 2)}
	if v > 0 {
		out = append(out, literal(v-1))
	} else {
		out = append(out, literal(v+1))
	}
	return out
}

func parseLiteral(s string) (int64, bool) {
	if s == "(0 - 9223372036854775807 - 1)" {
		return -1 << 63, true
	}
	var v int64
	if _, err := fmt.Sscanf(s, "(0 - %d)", &v); err == nil {
		return -v, true
	}
	if _, err := fmt.Sscanf(s, "%d", &v); err == nil {
		return v, true
	}
	return 0, false
}
