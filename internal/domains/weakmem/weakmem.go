// Package weakmem implements the concurrency passes of §24.5 and the
// memory-model passes of §15.9 on litmus tests written in HILANG and on the
// machine code the compiler emits for them: outcome sets under
// sequential consistency and x86-TSO (the store-buffer operational model
// of Owens, Sarkar and Sewell, TPHOLs 2009, and its axiomatic
// presentation), refinement of the source's SC semantics by the compiled
// code's TSO semantics, and stateless model checking with sleep-set
// partial-order reduction (Godefroid 1996) checked against naive
// enumeration.
//
// A litmus test is a function marked `@[litmus]` that spawns its threads
// over a Shared array; each thread is a function whose atomic accesses
// (atomic_get s i, atomic_set s i v with constant i and v) are its
// instructions in program order. `@[forbid(v1, …)]` names an outcome the
// test must never produce: the values of the threads' loads in thread
// order, then program order.
package weakmem

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the memory-model checks.
const DiagCode = "domain-weakmem"

type Instr struct {
	Op  string // st, ld, fence
	Loc string
	Val int64
	Reg string
}

type Program struct {
	Decl    string
	Span    ir.Span
	Model   string
	Threads [][]Instr
	Names   []string
	// Fns are the thread functions; Forbid the forbidden outcome, if any
	// (Outcomes' rendering).
	Fns    []string
	Forbid string
}

// Extract reads the module's `@[litmus]` tests.
func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for _, d := range v.Attributed("litmus") {
		g := Program{Decl: d.Name, Span: d.Span, Model: "sc"}
		var err error
		walk(d.Body, func(t *core.Term) {
			if err != nil || head(t) != "spawn" || len(t.Args) < 2 {
				return
			}
			fn := threadFn(v, t.Args[1])
			if fn == nil {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: a litmus thread is a function, or a closure calling one", d.Name)
				return
			}
			code, e := thread(v, fn)
			if e != nil {
				err = e
				return
			}
			g.Names = append(g.Names, "T"+strconv.Itoa(len(g.Threads)))
			g.Threads = append(g.Threads, code)
			g.Fns = append(g.Fns, fn.Name)
		})
		if err != nil {
			return nil, err
		}
		if len(g.Threads) < 2 {
			return nil, domains.Diagnostic(DiagCode, d.Span, "%s: a litmus test spawns at least two threads", d.Name)
		}
		for _, a := range d.Attributes {
			if domains.AttributeName(a) != "forbid" {
				continue
			}
			var vals []int64
			for _, x := range domains.AttributeArgs(a) {
				n, e := strconv.ParseInt(x, 10, 64)
				if e != nil {
					return nil, domains.Diagnostic(DiagCode, d.Span, "%s: forbid takes integers", d.Name)
				}
				vals = append(vals, n)
			}
			if g.Forbid, err = g.outcomeOf(vals); err != nil {
				return nil, err
			}
		}
		out = append(out, g)
	}
	return out, nil
}

// outcomeOf renders load values in thread and program order as an outcome.
func (g Program) outcomeOf(vals []int64) (string, error) {
	regs := map[string]int64{}
	k := 0
	for t, code := range g.Threads {
		for _, in := range code {
			if in.Op != "ld" {
				continue
			}
			if k >= len(vals) {
				return "", domains.Diagnostic(DiagCode, g.Span, "%s: forbid names %d values, the threads load %d", g.Decl, len(vals), k+1)
			}
			regs[g.Names[t]+"."+in.Reg] = vals[k]
			k++
		}
	}
	if k != len(vals) {
		return "", domains.Diagnostic(DiagCode, g.Span, "%s: forbid names %d values, the threads load %d", g.Decl, len(vals), k)
	}
	return state{regs: regs}.outcome(), nil
}

func walk(t *core.Term, f func(*core.Term)) {
	if t == nil || t.IsType() {
		return
	}
	f(t)
	for _, a := range t.Args {
		walk(a, f)
	}
	for _, c := range t.Cases {
		walk(c.Body, f)
	}
}

func head(t *core.Term) string {
	if t != nil && t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
		return t.Args[0].Name
	}
	return ""
}

// threadFn is the function a spawned closure runs.
func threadFn(v *domains.View, t *core.Term) *core.Decl {
	if t.Kind == core.KVar {
		return v.Decl(t.Name)
	}
	var found *core.Decl
	walk(t, func(x *core.Term) {
		if d := v.Decl(head(x)); found == nil && d != nil && d.Kind == "fn" && d.Body != nil {
			found = d
		}
	})
	return found
}

// thread reads a thread function's atomic accesses in evaluation order.
func thread(v *domains.View, d *core.Decl) ([]Instr, error) {
	var out []Instr
	var err error
	var visit func(t *core.Term)
	visit = func(t *core.Term) {
		if t == nil || t.IsType() || err != nil {
			return
		}
		for _, a := range t.Args {
			visit(a)
		}
		for _, c := range t.Cases {
			visit(c.Body)
		}
		name := head(t)
		if !strings.HasPrefix(name, "atomic_") {
			return
		}
		constant := func(x *core.Term) (int64, bool) {
			c, ok := v.Eval(x)
			return c.Int, ok && (c.Kind == domains.VInt || c.Kind == domains.VNat)
		}
		loc, ok := int64(0), len(t.Args) > 2
		if ok {
			loc, ok = constant(t.Args[2])
		}
		switch {
		case ok && name == "atomic_get":
			out = append(out, Instr{Op: "ld", Loc: "w" + strconv.FormatInt(loc, 10), Reg: "r" + strconv.Itoa(len(out))})
		case ok && name == "atomic_set" && len(t.Args) == 4:
			val, ok := constant(t.Args[3])
			if !ok {
				err = domains.Diagnostic(DiagCode, t.Span, "%s: a litmus store writes a constant", d.Name)
				return
			}
			out = append(out, Instr{Op: "st", Loc: "w" + strconv.FormatInt(loc, 10), Val: val})
		default:
			err = domains.Diagnostic(DiagCode, t.Span, "%s: a litmus thread uses atomic_get and atomic_set on constant words", d.Name)
		}
	}
	visit(d.Body)
	return out, err
}

type state struct {
	pc   []int
	mem  map[string]int64
	regs map[string]int64
	buf  [][]Instr // per-thread FIFO store buffers (TSO)
}

func (s state) clone() state {
	c := state{pc: append([]int(nil), s.pc...), mem: map[string]int64{}, regs: map[string]int64{}, buf: make([][]Instr, len(s.buf))}
	for k, v := range s.mem {
		c.mem[k] = v
	}
	for k, v := range s.regs {
		c.regs[k] = v
	}
	for i, b := range s.buf {
		c.buf[i] = append([]Instr(nil), b...)
	}
	return c
}

func (s state) key() string {
	var b strings.Builder
	fmt.Fprint(&b, s.pc)
	keys := func(m map[string]int64) {
		var ks []string
		for k := range m {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		for _, k := range ks {
			fmt.Fprintf(&b, "%s=%d,", k, m[k])
		}
		b.WriteByte('|')
	}
	keys(s.mem)
	keys(s.regs)
	fmt.Fprint(&b, s.buf)
	return b.String()
}

func (s state) outcome() string {
	var ks []string
	for k := range s.regs {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	var parts []string
	for _, k := range ks {
		parts = append(parts, fmt.Sprintf("%s=%d", k, s.regs[k]))
	}
	return strings.Join(parts, " ")
}

// step is a transition: thread t executes its next instruction, or (TSO)
// flushes the oldest buffered store (t encoded as -1-t).
type step struct{ t int }

func (g Program) enabled(threads [][]Instr, s state) []step {
	var out []step
	for t, code := range threads {
		if s.pc[t] < len(code) {
			in := code[s.pc[t]]
			// TSO: a fence waits for the buffer to drain.
			if !(g.Model == "tso" && in.Op == "fence" && len(s.buf[t]) > 0) {
				out = append(out, step{t})
			}
		}
		if g.Model == "tso" && len(s.buf[t]) > 0 {
			out = append(out, step{-1 - t})
		}
	}
	return out
}

func (g Program) apply(threads [][]Instr, s state, st step) state {
	c := s.clone()
	if st.t < 0 {
		t := -1 - st.t
		w := c.buf[t][0]
		c.buf[t] = c.buf[t][1:]
		c.mem[w.Loc] = w.Val
		return c
	}
	t := st.t
	in := threads[t][c.pc[t]]
	c.pc[t]++
	switch in.Op {
	case "st":
		if g.Model == "tso" {
			c.buf[t] = append(c.buf[t], in)
		} else {
			c.mem[in.Loc] = in.Val
		}
	case "ld":
		v := c.mem[in.Loc]
		if g.Model == "tso" {
			// Store forwarding: the thread's newest buffered store wins.
			for i := len(c.buf[t]) - 1; i >= 0; i-- {
				if c.buf[t][i].Loc == in.Loc {
					v = c.buf[t][i].Val
					break
				}
			}
		}
		c.regs[g.Names[t]+"."+in.Reg] = v
	}
	return c
}

func (g Program) initial(threads [][]Instr) state {
	return state{pc: make([]int, len(threads)), mem: map[string]int64{}, regs: map[string]int64{}, buf: make([][]Instr, len(threads))}
}

// Outcomes enumerates all final register valuations by exhaustive search
// over the transition system with state memoization.
func (g Program) Outcomes(threads [][]Instr) (map[string]bool, int) {
	out := map[string]bool{}
	seen := map[string]bool{}
	var rec func(s state)
	rec = func(s state) {
		k := s.key()
		if seen[k] {
			return
		}
		seen[k] = true
		en := g.enabled(threads, s)
		if len(en) == 0 {
			out[s.outcome()] = true
			return
		}
		for _, st := range en {
			rec(g.apply(threads, s, st))
		}
	}
	rec(g.initial(threads))
	return out, len(seen)
}

func sorted(m map[string]bool) []string {
	var out []string
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// subset checks every outcome of after is an outcome of before.
func subset(after, before map[string]bool) (string, bool) {
	for _, o := range sorted(after) {
		if !before[o] {
			return o, false
		}
	}
	return "", true
}

// Refines checks the compiled threads against the source
// ("weak-mem-refine"): every outcome the machine code can produce under
// x86-TSO is an outcome of the source under sequential consistency, the
// semantics HILANG's seq_cst atomics promise.
func (g Program) Refines(machine [][]Instr) ([]string, error) {
	sc := Program{Decl: g.Decl, Model: "sc", Names: g.Names}
	tso := Program{Decl: g.Decl, Model: "tso", Names: g.Names}
	want, _ := sc.Outcomes(g.Threads)
	got, _ := tso.Outcomes(machine)
	if o, ok := subset(got, want); !ok {
		return nil, domains.Diagnostic(DiagCode, g.Span, "%s: the compiled code allows {%s} under x86-TSO, which sequential consistency forbids", g.Decl, o)
	}
	return sorted(got), nil
}

// CheckForbidden rejects the test when its forbidden outcome is
// reachable in the machine code under x86-TSO, with the outcome set.
func (g Program) CheckForbidden(outcomes []string) error {
	if g.Forbid != "" && slices.Contains(outcomes, g.Forbid) {
		return domains.Diagnostic(DiagCode, g.Span, "%s: the forbidden outcome {%s} is reachable; the outcomes are %v", g.Decl, g.Forbid, outcomes)
	}
	return nil
}

// independent reports whether two steps commute: different threads whose
// memory accesses do not conflict (same location with at least one write).
func (g Program) independent(threads [][]Instr, s state, a, b step) bool {
	ta, tb := a.t, b.t
	if ta < 0 {
		ta = -1 - ta
	}
	if tb < 0 {
		tb = -1 - tb
	}
	if ta == tb {
		return false
	}
	access := func(st step) (string, bool, bool) {
		if st.t < 0 {
			w := s.buf[-1-st.t][0]
			return w.Loc, true, true
		}
		in := threads[st.t][s.pc[st.t]]
		switch in.Op {
		case "st":
			return in.Loc, g.Model != "tso", true // a buffered store touches memory only on flush
		case "ld":
			return in.Loc, false, true
		}
		return "", false, false
	}
	la, wa, ma := access(a)
	lb, wb, mb := access(b)
	if !ma || !mb || la == "" || lb == "" {
		return true
	}
	return la != lb || (!wa && !wb)
}

// ModelCheck explores interleavings statelessly with sleep sets: after
// exploring step a from a state, a is added to the sleep set of later
// siblings and stays asleep along their subtrees while the steps taken are
// independent of it; runs ending in an already-covered equivalence class
// are pruned. Returns explored executions and outcomes, and checks the
// outcomes equal full enumeration ("stateless-model-check").
func (g Program) ModelCheck() (int, int, []string, error) {
	outcomes := map[string]bool{}
	execs := 0
	var rec func(s state, sleep []step)
	rec = func(s state, sleep []step) {
		en := g.enabled(g.Threads, s)
		if len(en) == 0 {
			execs++
			outcomes[s.outcome()] = true
			return
		}
		asleep := func(st step) bool {
			for _, z := range sleep {
				if z == st {
					return true
				}
			}
			return false
		}
		var done []step
		for _, st := range en {
			if asleep(st) {
				continue
			}
			var next []step
			for _, z := range append(append([]step(nil), sleep...), done...) {
				if g.independent(g.Threads, s, z, st) {
					next = append(next, z)
				}
			}
			rec(g.apply(g.Threads, s, st), next)
			done = append(done, st)
		}
	}
	rec(g.initial(g.Threads), nil)
	full, states := g.Outcomes(g.Threads)
	if fmt.Sprint(sorted(full)) != fmt.Sprint(sorted(outcomes)) {
		return 0, 0, nil, fmt.Errorf("weakmem: %s: reduced exploration misses outcomes: %v vs %v", g.Decl, sorted(outcomes), sorted(full))
	}
	return execs, states, sorted(outcomes), nil
}
