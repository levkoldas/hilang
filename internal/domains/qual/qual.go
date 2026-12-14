// Package qual implements the tool-qualification passes of §26.4 in the
// ISO 26262-8 §11 / DO-330 style: tool confidence levels from impact and
// detection, generated metamorphic validation programs executed against a
// reference evaluator, a hash-chained evidence bundle, and its check.
//
// The trace of `Qual` operations:
//
//	component("name", impact, detection)     impact 1|2 (TI1/TI2), detection 1..3 (TD1..TD3)
//	relation("component", "name")            metamorphic relation to exercise
//	result("component", passed, failed)      externally run validation results
//	seed(n)                                  generator seed
package qual

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

type Component struct {
	Name              string
	Impact, Detection int
}

type Program struct {
	Decl       string
	Span       ir.Span
	Components []Component
	Relations  map[string][]string
	Results    map[string][2]int64
	Seed       uint64
}

// DiagCode is the diagnostic code of the qual passes.
const DiagCode = "domain-qual"

func (g Program) fail(format string, args ...any) error {
	return domains.Diagnostic(DiagCode, g.Span, "%s: %s", g.Decl, fmt.Sprintf(format, args...))
}

func Extract(p *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range p.Traces {
		g := Program{Decl: t.Decl, Relations: map[string][]string{}, Results: map[string][2]int64{}, Seed: 1}
		active := false
		var span ir.Span
		for _, ev := range t.Events {
			if ev.Effect != "Qual" {
				continue
			}
			var s []string
			var n []int64
			for _, a := range ev.Values {
				switch a.Kind {
				case domains.VStr:
					s = append(s, a.Str)
				case domains.VInt, domains.VNat:
					n = append(n, a.Int)
				default:
					return nil, domains.Diagnostic(DiagCode, a.Span, "%s: %s takes names and integer constants, not %s", t.Decl, ev.Op, a)
				}
			}
			shape := map[string][2]int{"component": {1, 2}, "relation": {2, 0}, "result": {1, 2}, "seed": {0, 1}}
			want, ok := shape[ev.Op]
			if !ok {
				continue
			}
			if len(s) != want[0] || len(n) != want[1] {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: %s takes %d names and %d integers", t.Decl, ev.Op, want[0], want[1])
			}
			switch ev.Op {
			case "component":
				g.Components = append(g.Components, Component{s[0], int(n[0]), int(n[1])})
			case "relation":
				g.Relations[s[0]] = append(g.Relations[s[0]], s[1])
			case "result":
				g.Results[s[0]] = [2]int64{n[0], n[1]}
			case "seed":
				g.Seed = uint64(n[0])
			}
			if !active {
				span = ev.Span
			}
			active = true
		}
		if active {
			g.Span = span
			out = append(out, g)
		}
	}
	return out, nil
}

// TCL classifies each component ("tool-error-analysis") by ISO 26262-8
// Table 3: TI1 → TCL1; TI2 with TD1 → TCL1, TD2 → TCL2, TD3 → TCL3.
func (g Program) TCL() (map[string]int, error) {
	out := map[string]int{}
	for _, c := range g.Components {
		if c.Impact < 1 || c.Impact > 2 || c.Detection < 1 || c.Detection > 3 {
			return nil, g.fail("%s has impact %d / detection %d outside TI1–2 / TD1–3", c.Name, c.Impact, c.Detection)
		}
		if c.Impact == 1 {
			out[c.Name] = 1
		} else {
			out[c.Name] = c.Detection
		}
	}
	return out, nil
}

// expr is a generated arithmetic program.
type expr struct {
	op   byte // 'n', 'x', '+', '*', '-'
	n    int64
	l, r *expr
}

func (e *expr) String() string {
	switch e.op {
	case 'n':
		return strconv.FormatInt(e.n, 10)
	case 'x':
		return "x"
	}
	return "(" + e.l.String() + " " + string(e.op) + " " + e.r.String() + ")"
}

func (e *expr) eval(x int64) int64 {
	switch e.op {
	case 'n':
		return e.n
	case 'x':
		return x
	case '+':
		return e.l.eval(x) + e.r.eval(x)
	case '-':
		return e.l.eval(x) - e.r.eval(x)
	}
	return e.l.eval(x) * e.r.eval(x)
}

// fold is the component under qualification: constant folding with
// algebraic simplification, the same rewrites the native optimizer
// applies (x+0, x*1, x*0, constant arithmetic).
func fold(e *expr) *expr {
	if e.op == 'n' || e.op == 'x' {
		return e
	}
	l, r := fold(e.l), fold(e.r)
	if l.op == 'n' && r.op == 'n' {
		return &expr{op: 'n', n: (&expr{op: e.op, l: l, r: r}).eval(0)}
	}
	switch {
	case e.op == '+' && r.op == 'n' && r.n == 0, e.op == '-' && r.op == 'n' && r.n == 0, e.op == '*' && r.op == 'n' && r.n == 1:
		return l
	case e.op == '+' && l.op == 'n' && l.n == 0, e.op == '*' && l.op == 'n' && l.n == 1:
		return r
	case e.op == '*' && ((l.op == 'n' && l.n == 0) || (r.op == 'n' && r.n == 0)):
		return &expr{op: 'n'}
	}
	return &expr{op: e.op, l: l, r: r}
}

// Relations available for generation.
var Relations = map[string]func(*expr) *expr{
	"add-zero": func(e *expr) *expr { return &expr{op: '+', l: e, r: &expr{op: 'n'}} },
	"mul-one":  func(e *expr) *expr { return &expr{op: '*', l: &expr{op: 'n', n: 1}, r: e} },
	"commute":  func(e *expr) *expr { return commute(e) },
	"double-neg": func(e *expr) *expr {
		return &expr{op: '-', l: &expr{op: 'n'}, r: &expr{op: '-', l: &expr{op: 'n'}, r: e}}
	},
}

func commute(e *expr) *expr {
	if e.op == '+' || e.op == '*' {
		return &expr{op: e.op, l: commute(e.r), r: commute(e.l)}
	}
	if e.op == '-' {
		return &expr{op: '-', l: commute(e.l), r: commute(e.r)}
	}
	return e
}

// Suite generates validation programs ("validation-suite-gen"): random
// expressions from the seed, each paired with its metamorphic variants;
// every program is run through the folder and must agree with the
// reference evaluator, and every variant with the original, on probe
// inputs. Returns the programs and the pass/fail counts.
func (g Program) Suite(component string, count int) ([]string, int, int, error) {
	rels := g.Relations[component]
	for _, r := range rels {
		if Relations[r] == nil {
			return nil, 0, 0, g.fail("unknown metamorphic relation %q", r)
		}
	}
	s := g.Seed*0x9E3779B97F4A7C15 + 1
	next := func(n uint64) uint64 {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		return s % n
	}
	var gen func(depth int) *expr
	gen = func(depth int) *expr {
		if depth == 0 || next(3) == 0 {
			if next(2) == 0 {
				return &expr{op: 'x'}
			}
			return &expr{op: 'n', n: int64(next(5))}
		}
		return &expr{op: "+-*"[next(3)], l: gen(depth - 1), r: gen(depth - 1)}
	}
	var programs []string
	pass, fail := 0, 0
	for range count {
		e := gen(4)
		variants := []*expr{e}
		for _, r := range rels {
			variants = append(variants, Relations[r](e))
		}
		for _, v := range variants {
			programs = append(programs, v.String())
			ok := true
			for _, x := range []int64{-3, 0, 1, 7} {
				want := e.eval(x)
				if v.eval(x) != want || fold(v).eval(x) != want {
					ok = false
				}
			}
			if ok {
				pass++
			} else {
				fail++
			}
		}
	}
	return programs, pass, fail, nil
}

// Entry is one link of the evidence chain.
type Entry struct {
	Component string
	TCL       int
	Programs  string // digest of the generated suite
	Passed    int
	Failed    int
	Prev      string
	Hash      string
}

// Evidence packages qualification evidence ("qualification-evidence"):
// per component, its TCL, the digest of its generated suite, internal and
// declared results, chained by hash so no entry can be altered alone.
func (g Program) Evidence() ([]Entry, error) {
	tcl, err := g.TCL()
	if err != nil {
		return nil, err
	}
	var names []string
	for _, c := range g.Components {
		names = append(names, c.Name)
	}
	sort.Strings(names)
	prev := ""
	var out []Entry
	for _, n := range names {
		progs, pass, fail, err := g.Suite(n, 32)
		if err != nil {
			return nil, err
		}
		if r, ok := g.Results[n]; ok {
			pass += int(r[0])
			fail += int(r[1])
		}
		e := Entry{Component: n, TCL: tcl[n], Programs: hash.Bytes([]byte(strings.Join(progs, "\n"))).String(), Passed: pass, Failed: fail, Prev: prev}
		e.Hash = hash.Bytes([]byte(fmt.Sprintf("%s|%d|%s|%d|%d|%s", e.Component, e.TCL, e.Programs, e.Passed, e.Failed, e.Prev))).String()
		prev = e.Hash
		out = append(out, e)
	}
	return out, nil
}

// CheckBundle verifies the bundle before release ("cert-check"): the hash
// chain recomputes, every TCL2/TCL3 component has a validation suite
// (metamorphic relations) and no failures.
func (g Program) CheckBundle(bundle []Entry) error {
	prev := ""
	for _, e := range bundle {
		h := hash.Bytes([]byte(fmt.Sprintf("%s|%d|%s|%d|%d|%s", e.Component, e.TCL, e.Programs, e.Passed, e.Failed, prev))).String()
		if e.Prev != prev || e.Hash != h {
			return g.fail("evidence chain broken at %s", e.Component)
		}
		prev = e.Hash
		if e.TCL >= 2 {
			if len(g.Relations[e.Component]) == 0 {
				return g.fail("TCL%d component %s has no validation relations", e.TCL, e.Component)
			}
			if e.Failed > 0 {
				return g.fail("%s failed %d validation cases", e.Component, e.Failed)
			}
		}
	}
	return nil
}
