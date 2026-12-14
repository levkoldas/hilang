// Package pim implements the processing-in-memory passes of §25.5 over
// std::pim: exact host/PIM partitioning by data movement, split-program
// generation with explicit transfers, translation validation of the split
// by version tracking, and data-movement budgets. A program declares its
// arrays, kernels and machine with `perform offload(p)`, p a constant
// `PimProgram`.
package pim

import (
	"fmt"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/spec"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the pim passes.
const DiagCode = "domain-pim"

type Kernel struct {
	Name          string
	Reads, Writes []string
	Ops           int64
	Span          ir.Span
}

type Program struct {
	Decl                string
	Sizes               map[string]int64
	Home                map[string]string
	Arrays              []string
	Kernels             []Kernel
	HostSpeed, PIMSpeed int64
	Link                int64
	Budget              int64
	Span                ir.Span
}

func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "PIM" || ev.Op != "offload" || len(ev.Values) != 1 {
				continue
			}
			r := &spec.Reader{View: v, Code: DiagCode, Decl: t.Decl}
			p := ev.Values[0]
			g := Program{Decl: t.Decl, Sizes: map[string]int64{}, Home: map[string]string{}, Span: ev.Span}
			m := r.Field(p, "machine")
			g.HostSpeed, g.PIMSpeed, g.Link, g.Budget = r.Int(r.Field(m, "hostOps")), r.Int(r.Field(m, "pimOps")), r.Int(r.Field(m, "link")), r.Int(r.Field(m, "movement"))
			if r.Err() == nil && (g.HostSpeed <= 0 || g.PIMSpeed <= 0 || g.Link <= 0) {
				r.Fail(m.Span, "speeds must be positive")
			}
			for _, a := range r.List(r.Field(p, "arrays")) {
				name := r.Str(r.Field(a, "name"))
				g.Sizes[name] = r.Int(r.Field(a, "bytes"))
				g.Home[name] = map[string]string{"Host": "host", "InMemory": "pim"}[r.Ctor(r.Field(a, "home"))]
				g.Arrays = append(g.Arrays, name)
			}
			for _, k := range r.List(r.Field(p, "kernels")) {
				span := k.Span
				if span == (ir.Span{}) {
					span = ev.Span
				}
				g.Kernels = append(g.Kernels, Kernel{Name: r.Str(r.Field(k, "name")), Reads: r.Strings(r.Field(k, "reads")),
					Writes: r.Strings(r.Field(k, "writes")), Ops: r.Int(r.Field(k, "ops")), Span: span})
			}
			if err := r.Err(); err != nil {
				return nil, err
			}
			out = append(out, g)
		}
	}
	return out, nil
}

func (g Program) fail(format string, args ...any) error {
	return domains.Diagnostic(DiagCode, g.Span, "%s: %s", g.Decl, fmt.Sprintf(format, args...))
}

// Stmt is one statement of the split program.
type Stmt struct {
	Side  string // host or pim
	Kind  string // run or transfer
	Name  string // kernel or array
	Bytes int64
}

// simulate runs an assignment: before a kernel, every array it reads or
// writes that is not up to date on its side is transferred (writes need
// the array resident too, for partial updates); after it, the arrays it
// wrote are up to date only on its side. Returns the statements, bytes
// moved and the cost in µs.
func (g Program) simulate(side []string) ([]Stmt, int64, int64) {
	fresh := map[string]map[string]bool{}
	for _, a := range g.Arrays {
		fresh[a] = map[string]bool{g.Home[a]: true}
	}
	var stmts []Stmt
	var moved, cost int64
	for i, k := range g.Kernels {
		sd := side[i]
		need := append(append([]string(nil), k.Reads...), k.Writes...)
		seen := map[string]bool{}
		for _, a := range need {
			if seen[a] {
				continue
			}
			seen[a] = true
			if !fresh[a][sd] {
				stmts = append(stmts, Stmt{sd, "transfer", a, g.Sizes[a]})
				moved += g.Sizes[a]
				cost += (g.Sizes[a] + g.Link - 1) / g.Link
				fresh[a][sd] = true
			}
		}
		stmts = append(stmts, Stmt{sd, "run", k.Name, 0})
		speed := g.HostSpeed
		if sd == "pim" {
			speed = g.PIMSpeed
		}
		cost += (k.Ops + speed - 1) / speed
		for _, a := range k.Writes {
			fresh[a] = map[string]bool{sd: true}
		}
	}
	return stmts, moved, cost
}

// Check validates kernels against declared arrays.
func (g Program) Check() error {
	for _, k := range g.Kernels {
		for _, a := range append(append([]string(nil), k.Reads...), k.Writes...) {
			if _, ok := g.Sizes[a]; !ok {
				return domains.Diagnostic(DiagCode, k.Span, "%s: kernel %s touches undeclared %s", g.Decl, k.Name, a)
			}
		}
	}
	if len(g.Kernels) > 20 {
		return g.fail("exact partitioning limited to 20 kernels")
	}
	return nil
}

// Place enumerates all 2^k host/PIM assignments and keeps the one with
// least cost among those within the data-movement budget, ties broken by
// fewer bytes moved ("pim-place"). Exact; the DataMovement grade is the
// bytes moved.
func (g Program) Place() ([]string, []Stmt, int64, int64, error) {
	k := len(g.Kernels)
	var best []string
	var bestStmts []Stmt
	bestMoved, bestCost := int64(-1), int64(-1)
	side := make([]string, k)
	for mask := 0; mask < 1<<k; mask++ {
		for i := range k {
			side[i] = "host"
			if mask>>i&1 == 1 {
				side[i] = "pim"
			}
		}
		stmts, moved, cost := g.simulate(side)
		if g.Budget > 0 && moved > g.Budget {
			continue
		}
		if bestCost < 0 || cost < bestCost || (cost == bestCost && moved < bestMoved) {
			best, bestStmts, bestMoved, bestCost = append([]string(nil), side...), stmts, moved, cost
		}
	}
	if best == nil {
		return nil, nil, 0, 0, g.fail("every partition moves more than %d bytes", g.Budget)
	}
	return best, bestStmts, bestMoved, bestCost, nil
}

// Codegen renders both sides with explicit transfers ("pim-codegen").
func Codegen(stmts []Stmt) (string, string) {
	var host, dev strings.Builder
	for _, s := range stmts {
		w := &host
		if s.Side == "pim" {
			w = &dev
		}
		if s.Kind == "transfer" {
			fmt.Fprintf(w, "recv(%s, %d bytes)\n", s.Name, s.Bytes)
			other := &dev
			if s.Side == "pim" {
				other = &host
			}
			fmt.Fprintf(other, "send(%s, %d bytes)\n", s.Name, s.Bytes)
		} else {
			fmt.Fprintf(w, "call %s()\n", s.Name)
		}
	}
	return host.String(), dev.String()
}

// Verify translation-validates the split program ("pim-verify"): replaying
// it with version numbers, every kernel runs in program order and reads
// the latest version of each array on its own side, and the transfer
// bytes add up to the reported movement.
func (g Program) Verify(stmts []Stmt, moved int64) error {
	version := map[string]int{}
	have := map[string]map[string]int{}
	for _, a := range g.Arrays {
		have[a] = map[string]int{g.Home[a]: 0}
	}
	next := 0
	var bytes int64
	for _, s := range stmts {
		switch s.Kind {
		case "transfer":
			other := "host"
			if s.Side == "host" {
				other = "pim"
			}
			v, ok := have[s.Name][other]
			if !ok || v != version[s.Name] {
				return g.fail("transfer of %s to %s sends a stale copy", s.Name, s.Side)
			}
			have[s.Name][s.Side] = v
			bytes += s.Bytes
		case "run":
			if next >= len(g.Kernels) || g.Kernels[next].Name != s.Name {
				return g.fail("kernel %s out of program order", s.Name)
			}
			k := g.Kernels[next]
			next++
			for _, a := range append(append([]string(nil), k.Reads...), k.Writes...) {
				if v, ok := have[a][s.Side]; !ok || v != version[a] {
					return g.fail("%s on %s sees a stale %s", k.Name, s.Side, a)
				}
			}
			for _, a := range k.Writes {
				version[a]++
				have[a] = map[string]int{s.Side: version[a]}
			}
		}
	}
	if next != len(g.Kernels) {
		return g.fail("split program drops kernels")
	}
	if bytes != moved {
		return g.fail("transfers move %d bytes, grade says %d", bytes, moved)
	}
	return nil
}
