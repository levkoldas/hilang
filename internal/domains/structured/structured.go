// Package structured implements the structured-concurrency passes of
// §21.5 over `std::task` task trees: `run tree` with tree a constant
// `Scope`/`Par`/`Work` constructor tree whose work items are HILANG
// functions of their scope's cancellation token and an argument
// (std::task.run is the reference meaning).
//
//   - structured-lower replaces the call by a generated function with
//     static join points: every `Par` spawns its left branch on a thread
//     (spawn) and joins it (join) after running its right branch, every
//     scope owns a token of three Shared words (cancellation flag, failure
//     count, task-local value), and a failed work item (negative result)
//     counts against its scope's failure budget; past the budget the
//     scope and every scope nested in it are cancelled (graded
//     cancellation). The kernel re-admits the module.
//   - cancel-check rejects a recursive work function that never reads its
//     token: it could not observe a cancellation.
//   - priority-propagate computes each task's effective priority: a scope
//     joining a task waits for it, so the task inherits the highest
//     priority of the scopes around it.
//   - task-local-lower reports the scoped storage of the task-local values
//     (word 2 of each scope's token, written before any task starts).
package structured

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the structured-concurrency checks.
const DiagCode = "domain-structured"

// The constructors of std::task's Tree.
const (
	ctorWork  = "std::task::Work"
	ctorPar   = "std::task::Par"
	ctorScope = "std::task::Scope"
)

// Node is one node of a task tree.
type Node struct {
	Kind     string // "work", "par" or "scope"
	Priority int64  // work and scope
	Budget   int64  // scope: failures tolerated before cancellation
	Local    int64  // scope: the task-local value
	Fn, Arg  *core.Term
	L, R     *Node // par: L and R; scope: L is the body
	Span     ir.Span
	Scope    int // the number of the enclosing scope (a scope: its own)
}

// Program is one task tree run by the module.
type Program struct {
	Decl   string
	Call   *core.Term // the call of std::task.run
	Root   *Node
	Scopes []*Node // in pre-order, the root scope first
}

// runFn is std::task's reference interpreter of task trees.
const runFn = "std::task::run"

// Extract reads every call `std::task.run tree` of the module.
func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if strings.HasPrefix(d.Name, "std::") {
			continue
		}
		var err error
		walk(d.Body, func(t *core.Term) {
			if err != nil || t.Kind != core.KApp || len(t.Args) != 2 || t.Args[0].Kind != core.KVar || t.Args[0].Name != runFn {
				return
			}
			p := Program{Decl: d.Name, Call: t}
			if ctor, _ := spine(t.Args[1]); ctor != ctorScope {
				// A tree that is not a scope runs in one that tolerates
				// every failure (std::task.run).
				root := &Node{Kind: "scope", Budget: 1 << 62, Span: t.Args[1].Span}
				p.Scopes = append(p.Scopes, root)
				root.L, err = p.read(v, t.Args[1], 0)
				p.Root = root
			} else {
				p.Root, err = p.read(v, t.Args[1], -1)
			}
			if err == nil {
				out = append(out, p)
			}
		})
		if err != nil {
			return nil, err
		}
	}
	return out, nil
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

// spine splits a constructor application into its constructor and
// arguments.
func spine(t *core.Term) (string, []*core.Term) {
	if t == nil {
		return "", nil
	}
	if t.Kind == core.KVar {
		return t.Name, nil
	}
	if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
		return t.Args[0].Name, t.Args[1:]
	}
	return "", nil
}

func (p *Program) constant(v *domains.View, t *core.Term, what string) (int64, error) {
	c, ok := v.Eval(t)
	if !ok || (c.Kind != domains.VInt && c.Kind != domains.VNat) {
		return 0, domains.Diagnostic(DiagCode, t.Span, "%s: the %s is not a constant", p.Decl, what)
	}
	return c.Int, nil
}

func (p *Program) read(v *domains.View, t *core.Term, scope int) (*Node, error) {
	ctor, args := spine(t)
	n := &Node{Span: t.Span, Scope: scope}
	var err error
	switch {
	case ctor == ctorWork && len(args) == 3:
		n.Kind, n.Fn, n.Arg = "work", args[1], args[2]
		n.Priority, err = p.constant(v, args[0], "priority")
	case ctor == ctorPar && len(args) == 2:
		n.Kind = "par"
		if n.L, err = p.read(v, args[0], scope); err == nil {
			n.R, err = p.read(v, args[1], scope)
		}
	case ctor == ctorScope && len(args) == 4:
		n.Kind, n.Scope = "scope", len(p.Scopes)
		p.Scopes = append(p.Scopes, n)
		if n.Priority, err = p.constant(v, args[0], "priority"); err != nil {
			return nil, err
		}
		if n.Budget, err = p.constant(v, args[1], "failure budget"); err != nil {
			return nil, err
		}
		if n.Local, err = p.constant(v, args[2], "task-local value"); err != nil {
			return nil, err
		}
		n.L, err = p.read(v, args[3], n.Scope)
	default:
		return nil, domains.Diagnostic(DiagCode, t.Span, "%s: not a task tree constructor: %v", p.Decl, t)
	}
	return n, err
}

// works lists the work items in tree order.
func (n *Node) works(out []*Node) []*Node {
	switch n.Kind {
	case "work":
		return append(out, n)
	case "par":
		return n.R.works(n.L.works(out))
	}
	return n.L.works(out)
}

// within lists scope s and the scopes nested in it.
func (p Program) within(s int) []int {
	out := []int{s}
	var walk func(n *Node)
	walk = func(n *Node) {
		switch n.Kind {
		case "par":
			walk(n.L)
			walk(n.R)
		case "scope":
			if n.Scope != s {
				out = append(out, n.Scope)
			}
			walk(n.L)
		}
	}
	walk(p.Scopes[s].L)
	return out
}

// source is the HILANG text of the tree's scope function: the work
// functions and arguments are its parameters, in tree order.
func (p Program) source(name string) string {
	works := p.Root.works(nil)
	index := map[*Node]int{}
	var params []string
	for i, w := range works {
		index[w] = i
		params = append(params, fmt.Sprintf("(f%d : Shared -> Int -> Int ! {shared}) (a%d : Int)", i, i))
	}
	fresh := 0
	tmp := func(base string) string {
		fresh++
		return base + strconv.Itoa(fresh)
	}
	cancel := func(s int) string {
		var b strings.Builder
		for _, c := range p.within(s) {
			fmt.Fprintf(&b, "let %s = atomic_set tok%d 0 1 in ", tmp("c"), c)
		}
		return b.String() + "0"
	}
	// settle counts a failed result r against scope s.
	settle := func(r string, s int) string {
		n := tmp("n")
		return fmt.Sprintf("let %s = (if %s < 0 then (let %s = atomic_add tok%d 1 1 in (if %s + 1 > %d then (%s) else 0)) else 0) in ",
			tmp("u"), r, n, s, n, p.Scopes[s].Budget, cancel(s))
	}
	var gen func(n *Node) string
	gen = func(n *Node) string {
		switch n.Kind {
		case "work":
			r := tmp("r")
			i := index[n]
			return fmt.Sprintf("(let %s = f%d tok%d a%d in %s%s)", r, i, n.Scope, i, settle(r, n.Scope), r)
		case "par":
			t, l, r := tmp("t"), tmp("l"), tmp("r")
			return fmt.Sprintf("(let %s = spawn (fn (x : Int) => %s) 0 in let %s = %s in let %s = join %s in (if %s < 0 then 0 else %s) + (if %s < 0 then 0 else %s))",
				t, gen(n.L), r, gen(n.R), l, t, l, l, r, r)
		}
		r := tmp("r")
		body := fmt.Sprintf("(let %s = %s in (if atomic_get tok%d 0 ≠ 0 then -1 else (if %s < 0 then 0 else %s)))", r, gen(n.L), n.Scope, r, r)
		if n.Scope == 0 {
			return body
		}
		// A nested scope's result is a work result of its parent.
		s := tmp("s")
		return fmt.Sprintf("(let %s = %s in %s%s)", s, body, settle(s, p.Scopes[n.Scope].Parent(p)), s)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "module structured::generated where\n  total fn %s %s : Int\n    = ", name, strings.Join(params, " "))
	for i, s := range p.Scopes {
		fmt.Fprintf(&b, "let tok%d = shared_new 3 in let %s = atomic_set tok%d 2 %d in ", i, tmp("l"), i, s.Local)
	}
	b.WriteString(gen(p.Root))
	b.WriteString("\n")
	return b.String()
}

// Parent is the scope enclosing scope node s.
func (s *Node) Parent(p Program) int {
	var find func(n *Node, enclosing int) int
	find = func(n *Node, enclosing int) int {
		switch n.Kind {
		case "par":
			if r := find(n.L, enclosing); r >= 0 {
				return r
			}
			return find(n.R, enclosing)
		case "scope":
			if n == s {
				return enclosing
			}
			return find(n.L, n.Scope)
		}
		return -1
	}
	return find(p.Root, -1)
}

// Lower is the module with every task tree compiled to its scope
// function ("structured-lower"). The generated function is elaborated
// from HILANG text and checked by the kernel with the module; each perform
// becomes a call of it with the tree's work functions and arguments, and
// the rows of the declarations that performed Structured.run take the
// generated function's effects instead.
func Lower(v *domains.View, ps []Program) (*core.ModuleData, []string, error) {
	out := *v.Data
	out.Decls = slices.Clone(v.Data.Decls)
	var names []string
	for _, p := range ps {
		name := domains.FreshName(&out, p.Decl+"_scope")
		gen, err := domains.Generate(p.source(name), p.Call.Span, name)
		if err != nil {
			return nil, nil, fmt.Errorf("structured: %s: %w", p.Decl, err)
		}
		fn := gen[0]
		out.Decls = append(out.Decls, fn)
		names = append(names, name)
		var args []*core.Term
		for _, w := range p.Root.works(nil) {
			args = append(args, w.Fn, w.Arg)
		}
		d := slices.IndexFunc(out.Decls, func(d core.Decl) bool { return d.Name == p.Decl })
		out.Decls[d].Body = domains.Replace(out.Decls[d].Body, p.Call, domains.Call(&fn, p.Call.Span, args...))
	}
	return &out, names, nil
}

// CheckCancel rejects a work item whose function is recursive but never
// reads its token (passing it to its own recursive call is no read) ("cancel-check"): once its scope is cancelled it would
// run on, holding its thread, and the scope's join would wait for it.
func (p Program) CheckCancel(v *domains.View) (int, error) {
	checked := 0
	for _, w := range p.Root.works(nil) {
		if w.Fn.Kind != core.KVar {
			continue
		}
		d := v.Decl(w.Fn.Name)
		if d == nil || d.Body == nil || len(d.Params) < 1 || !calls(d.Body, d.Name) {
			continue
		}
		checked++
		if !observes(d.Body, d.Name, d.Params[0].Name) {
			return 0, domains.Diagnostic(DiagCode, w.Span, "%s: work %s recurses without reading its token %s: it cannot observe the cancellation of its scope",
				p.Decl, d.Name, d.Params[0].Name)
		}
	}
	return checked, nil
}

func calls(t *core.Term, name string) bool {
	if t == nil {
		return false
	}
	if t.Kind == core.KApp && len(t.Args) > 0 && t.Args[0].Kind == core.KVar && t.Args[0].Name == name {
		return true
	}
	return slices.ContainsFunc(t.Args, func(a *core.Term) bool { return calls(a, name) }) ||
		slices.ContainsFunc(t.Cases, func(c *core.Case) bool { return calls(c.Body, name) })
}

// observes reports whether fn's body uses its token tok other than by
// passing it on to its own recursive call.
func observes(t *core.Term, fn, tok string) bool {
	if t == nil {
		return false
	}
	if t.Kind == core.KVar && t.Name == tok {
		return true
	}
	args := t.Args
	if t.Kind == core.KApp && len(args) > 1 && args[0].Kind == core.KVar && args[0].Name == fn && args[1].Kind == core.KVar && args[1].Name == tok {
		args = args[2:]
	}
	return slices.ContainsFunc(args, func(a *core.Term) bool { return observes(a, fn, tok) }) ||
		slices.ContainsFunc(t.Cases, func(c *core.Case) bool { return observes(c.Body, fn, tok) })
}

// Priorities is each work item's effective priority, by tree position
// ("priority-propagate"): its own, raised to the highest priority of the
// scopes that join it (priority inheritance through the join points).
func (p Program) Priorities() []int64 {
	var out []int64
	var walk func(n *Node, inherited int64)
	walk = func(n *Node, inherited int64) {
		switch n.Kind {
		case "work":
			out = append(out, max(n.Priority, inherited))
		case "par":
			walk(n.L, inherited)
			walk(n.R, inherited)
		case "scope":
			walk(n.L, max(inherited, n.Priority))
		}
	}
	walk(p.Root, 0)
	return out
}

// Locals is the scoped storage of the task-local values
// ("task-local-lower"): per scope, the token word holding its value and
// the value; the generated code writes it before any task of the scope
// starts, and the scope's tasks read it with std::task.taskLocal.
func (p Program) Locals() []map[string]any {
	out := make([]map[string]any, len(p.Scopes))
	for i, s := range p.Scopes {
		out[i] = map[string]any{"scope": i, "word": 2, "value": s.Local, "tasks": len(s.L.works(nil))}
	}
	return out
}
