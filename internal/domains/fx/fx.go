// Package fx implements the effect-handler passes of §37.3 over the
// module's real handler declarations (core.Decl.Clauses) and the
// continuations generalized evidence passing gives them
// (core.LowerEffects, choices.md C17):
//
//   - the resume discipline of every clause (one-shot handlers resume at
//     most once on every path; a multishot handler's continuation
//     captures no linear value);
//   - the representation each clause gets: run in place at the perform
//     when it is tail-resumptive (a direct call, no continuation),
//     reached by yield bubbling with a defunctionalized continuation
//     otherwise, abortive when it never resumes;
//   - the continuations the lowering builds (Cont% constructors and the
//     values they capture), re-admitted by the kernel;
//   - the WasmFX (stack-switching proposal) form of the handlers: a tag
//     per yielding operation and a resume loop per handler.
package fx

import (
	"fmt"
	"slices"
	"sort"
	"strings"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the effect-handler checks.
const DiagCode = "domain-fx"

// Clause is one operation clause of a handler.
type Clause struct {
	Op string // the operation label (`Choose.flip`)
	// Resumes is the largest number of resumptions on one evaluation
	// path of the clause body.
	Resumes int
	// Tail: every path ends in exactly one resume, in tail position.
	Tail bool
	// Performs: the clause performs an operation itself.
	Performs bool
	Span     ir.Span
}

// Repr is the representation of a clause after evidence passing.
func (c Clause) Repr() string {
	switch {
	case c.Tail && !c.Performs:
		return "in-place"
	case c.Resumes == 0:
		return "abort"
	}
	return "yield"
}

// Handler is one handler declaration.
type Handler struct {
	Name      string
	Effect    string
	MultiShot bool
	Params    int
	Clauses   []Clause
	Span      ir.Span
}

// Site is one `handle h with e` expression.
type Site struct {
	Decl, Handler string
	Span          ir.Span
}

// Program is a module's handlers and the places that install them.
type Program struct {
	Module   string
	Data     *core.ModuleData
	Handlers []Handler
	Sites    []Site
}

// Extract reads the handler declarations and handle expressions of the
// module; a module without handlers has no program.
func Extract(v *domains.View) ([]Program, error) {
	p := Program{Module: v.Module, Data: v.Data}
	for i := range v.Data.Decls {
		d := &v.Data.Decls[i]
		if d.Kind == "handler" {
			h := Handler{Name: d.Name, MultiShot: core.IsMultishot(d), Params: len(d.Params), Span: d.Span}
			for _, c := range d.Clauses {
				if c == nil {
					continue
				}
				h.Effect = core.OperationEffect(c.Name)
				h.Clauses = append(h.Clauses, Clause{Op: c.Name, Resumes: maxResumes(c.Body), Tail: tailResumptive(c.Body),
					Performs: performs(c.Body), Span: c.Span})
			}
			p.Handlers = append(p.Handlers, h)
		}
		walk(d.Body, func(t *core.Term) {
			if t.Kind == core.KHandle && len(t.Args) == 2 && t.Args[1] != nil {
				ref := t.Args[1]
				if ref.Kind == core.KApp && len(ref.Args) > 0 {
					ref = ref.Args[0]
				}
				p.Sites = append(p.Sites, Site{Decl: d.Name, Handler: ref.Name, Span: t.Span})
			}
		})
	}
	if len(p.Handlers) == 0 {
		return nil, nil
	}
	return []Program{p}, nil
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

func performs(t *core.Term) bool {
	found := false
	walk(t, func(x *core.Term) { found = found || x.Kind == core.KPerform })
	return found
}

func containsResume(t *core.Term) bool {
	found := false
	walk(t, func(x *core.Term) { found = found || x.Kind == core.KResume })
	return found
}

// maxResumes is the largest number of resumes on one evaluation path:
// the arms of a conditional or match are alternatives, everything else
// runs in sequence.
func maxResumes(t *core.Term) int {
	if t == nil || t.IsType() {
		return 0
	}
	switch t.Kind {
	case core.KIf:
		if len(t.Args) == 3 {
			return maxResumes(t.Args[0]) + max(maxResumes(t.Args[1]), maxResumes(t.Args[2]))
		}
	case core.KMatch:
		n := 0
		for _, c := range t.Cases {
			n = max(n, maxResumes(c.Body))
		}
		if len(t.Args) > 0 {
			n += maxResumes(t.Args[0])
		}
		return n
	}
	n := 0
	if t.Kind == core.KResume {
		n = 1
	}
	for _, a := range t.Args {
		n += maxResumes(a)
	}
	return n
}

// tailResumptive reports whether every evaluation path of t ends in
// exactly one resume, in tail position (the condition under which
// core.LowerEffects runs a clause in place).
func tailResumptive(t *core.Term) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case core.KResume:
		for _, a := range t.Args {
			if containsResume(a) {
				return false
			}
		}
		return len(t.Args) >= 1
	case core.KIf:
		return len(t.Args) == 3 && !containsResume(t.Args[0]) && tailResumptive(t.Args[1]) && tailResumptive(t.Args[2])
	case core.KLet:
		return len(t.Args) == 2 && !containsResume(t.Args[0]) && tailResumptive(t.Args[1])
	case core.KMatch:
		if len(t.Args) == 0 || containsResume(t.Args[0]) || len(t.Cases) == 0 {
			return false
		}
		for _, c := range t.Cases {
			if !tailResumptive(c.Body) {
				return false
			}
		}
		return true
	}
	return false
}

func (f Program) handler(name string) *Handler {
	for i := range f.Handlers {
		if f.Handlers[i].Name == name {
			return &f.Handlers[i]
		}
	}
	return nil
}

// Lowering is what evidence passing made of the module's handlers.
type Lowering struct {
	Stats core.EffectStats
	// Conts are the continuation constructors with the number of values
	// each captures.
	Conts map[string]int
	// Module is the lowered module.
	Module core.ModuleData
}

// Lower compiles the handlers away from entry (core.LowerEffects; "" for
// a library, from its exported functions) and checks every continuation
// is typed ("cont-type-check"): an operation a root performs that no
// handler handles has no continuation type
// and is rejected at its perform; every Cont% constructor captures only
// machine words, and the lowered module is re-admitted by the kernel.
func (f Program) Lower(entry string) (Lowering, error) {
	out, stats, err := core.LowerEffects(*f.Data, entry)
	if err != nil {
		var u *core.UnhandledError
		if ok := asUnhandled(err, &u); ok {
			span := f.performSpan(u.Function, u.Op)
			return Lowering{}, domains.Diagnostic(DiagCode, span, "%s performs %s of effect %s with no handler: its continuation has no type", u.Function, u.Op, u.Effect)
		}
		return Lowering{}, err
	}
	l := Lowering{Stats: stats, Conts: map[string]int{}, Module: out}
	for _, d := range out.Decls {
		if d.Name != "Cont%" {
			continue
		}
		for _, c := range d.Ctors {
			n := 0
			for ty := c.Type; ty != nil && ty.Kind == core.KPi; ty = ty.Args[0] {
				for _, b := range ty.Binds {
					if b.Type == nil || b.Type.Kind != core.KCon || b.Type.Name != "Int" {
						return Lowering{}, fmt.Errorf("fx: continuation %s captures a value of type %v, not a machine word", c.Name, b.Type)
					}
					n++
				}
			}
			l.Conts[c.Name] = n
		}
	}
	return l, nil
}

func asUnhandled(err error, u **core.UnhandledError) bool {
	for e := err; e != nil; {
		if x, ok := e.(*core.UnhandledError); ok {
			*u = x
			return true
		}
		w, ok := e.(interface{ Unwrap() error })
		if !ok {
			return false
		}
		e = w.Unwrap()
	}
	return false
}

// performSpan locates the perform of op in the named function (a
// specialised copy f%eN names its source function).
func (f Program) performSpan(fn, op string) ir.Span {
	fn, _, _ = strings.Cut(fn, "%")
	for _, d := range f.Data.Decls {
		if d.Name != fn {
			continue
		}
		span := d.Span
		found := false
		walk(d.Body, func(t *core.Term) {
			if !found && t.Kind == core.KPerform && (t.Name == op || strings.HasSuffix(t.Name, "."+op) || core.OperationEffect(t.Name)+"."+op == t.Name) {
				span, found = t.Span, true
			}
		})
		return span
	}
	return ir.Span{}
}

// CheckLinearity enforces the resume discipline ("resume-linearity"): a
// clause of a one-shot handler resumes its continuation at most once on
// every path.
func (f Program) CheckLinearity() (int, error) {
	n := 0
	for _, h := range f.Handlers {
		for _, c := range h.Clauses {
			if !h.MultiShot && c.Resumes > 1 {
				return 0, domains.Diagnostic(DiagCode, c.Span, "handler %s: clause %s resumes its one-shot continuation %d times on one path", h.Name, c.Op, c.Resumes)
			}
			n += c.Resumes
		}
	}
	return n, nil
}

// CheckMultiShot proves a multishot handler's continuations duplicate no
// linear value ("multishot-grade-check"): at every perform of an
// operation a multishot handler handles, no linear variable bound before
// the perform is used after it (it would be captured by the continuation
// and used once per resumption).
func (f Program) CheckMultiShot() (int, error) {
	multi := map[string]bool{}
	for _, h := range f.Handlers {
		if h.MultiShot {
			for _, c := range h.Clauses {
				multi[c.Op] = true
			}
		}
	}
	if len(multi) == 0 {
		return 0, nil
	}
	checked := 0
	for i := range f.Data.Decls {
		d := &f.Data.Decls[i]
		if d.Body == nil {
			continue
		}
		var linear []string
		for _, p := range d.Params {
			if p != nil && p.Mult == ir.Linear {
				linear = append(linear, p.Name)
			}
		}
		if err := captures(d.Name, d.Body, linear, multi, nil, &checked); err != nil {
			return 0, err
		}
	}
	return checked, nil
}

// captures walks t in evaluation order with the linear variables in
// scope; rest are the terms evaluated after t (the continuation of a
// perform in t).
func captures(decl string, t *core.Term, linear []string, multi map[string]bool, rest []*core.Term, checked *int) error {
	if t == nil || t.IsType() {
		return nil
	}
	switch t.Kind {
	case core.KPerform:
		for i, a := range t.Args {
			if err := captures(decl, a, linear, multi, append(slices.Clone(t.Args[i+1:]), rest...), checked); err != nil {
				return err
			}
		}
		if multi[t.Name] {
			*checked++
			for _, x := range linear {
				for _, r := range rest {
					if mentions(r, x) {
						return domains.Diagnostic(DiagCode, t.Span, "%s: the continuation of multishot %s captures the linear value %s, which every resumption would use",
							decl, t.Name, x)
					}
				}
			}
		}
		return nil
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		if err := captures(decl, t.Args[0], linear, multi, append([]*core.Term{t.Args[1]}, rest...), checked); err != nil {
			return err
		}
		inner := slices.DeleteFunc(slices.Clone(linear), func(x string) bool { return x == t.Binds[0].Name })
		if t.Binds[0].Mult == ir.Linear {
			inner = append(inner, t.Binds[0].Name)
		}
		return captures(decl, t.Args[1], inner, multi, rest, checked)
	case core.KIf, core.KMatch:
		if len(t.Args) > 0 {
			if err := captures(decl, t.Args[0], linear, multi, rest, checked); err != nil {
				return err
			}
		}
		arms := t.Args
		if len(arms) > 0 {
			arms = arms[1:]
		}
		for _, a := range arms {
			if err := captures(decl, a, linear, multi, rest, checked); err != nil {
				return err
			}
		}
		for _, c := range t.Cases {
			if err := captures(decl, c.Body, linear, multi, rest, checked); err != nil {
				return err
			}
		}
		return nil
	}
	for i, a := range t.Args {
		if err := captures(decl, a, linear, multi, append(slices.Clone(t.Args[i+1:]), rest...), checked); err != nil {
			return err
		}
	}
	for _, c := range t.Cases {
		if err := captures(decl, c.Body, linear, multi, rest, checked); err != nil {
			return err
		}
	}
	return nil
}

func mentions(t *core.Term, x string) bool {
	found := false
	walk(t, func(y *core.Term) { found = found || (y.Kind == core.KVar && y.Name == x) })
	return found
}

// Representation is the lowering evidence passing gives one clause.
type Representation struct {
	Handler, Op, Repr, Reason string
}

// SelectRepr reports each clause's representation ("handler-repr-select"):
// a tail-resumptive clause that performs nothing runs in place at its
// perform (a direct call: Xie and Leijen's evidence passing), a clause
// that never resumes aborts the handled computation, and every other
// clause is reached by yield bubbling with a defunctionalized
// continuation, which a multishot handler may resume more than once.
func (f Program) SelectRepr() []Representation {
	var out []Representation
	for _, h := range f.Handlers {
		for _, c := range h.Clauses {
			r := Representation{Handler: h.Name, Op: c.Op, Repr: c.Repr()}
			switch r.Repr {
			case "in-place":
				r.Reason = "tail-resumptive: resume is a return"
			case "abort":
				r.Reason = "never resumes: leaves the handled computation"
			default:
				r.Reason = "general resumption: continuation value"
				if h.MultiShot {
					r.Reason = "multishot: continuation value resumed per path"
				}
			}
			out = append(out, r)
		}
	}
	return out
}

// Yielding lists the operations reached by yielding: the operations that
// need a WasmFX tag, sorted.
func (f Program) Yielding() []string {
	var ops []string
	for _, h := range f.Handlers {
		for _, c := range h.Clauses {
			if c.Repr() != "in-place" && !slices.Contains(ops, c.Op) {
				ops = append(ops, c.Op)
			}
		}
	}
	sort.Strings(ops)
	return ops
}

// SelectRuntime reports the WasmFX instructions a stack-switching
// representation of the handlers needs ("wasmfx-runtime-select"):
// cont.new, resume and suspend when some operation yields, nothing when
// every clause runs in place.
func (f Program) SelectRuntime() []string {
	if len(f.Yielding()) == 0 {
		return []string{}
	}
	return []string{"cont.new", "resume", "suspend"}
}

func wasmName(label string) string {
	return strings.NewReplacer(".", "_", "<", "_", ">", "_", ",", "_", " ", "").Replace(label)
}

// Wasm emits the WasmFX module text of the handlers ("wasmfx-lower"): a
// tag per yielding operation (i64 argument and result), the continuation
// type of handled computations, and per handler a resume loop with one
// (on $tag $label) clause per yielding operation, which passes the
// suspended continuation and argument to the clause function and resumes
// with its answer; in-place clauses are direct calls and get no tag.
func (f Program) Wasm() (string, error) {
	var b strings.Builder
	b.WriteString("(module\n  (type $ft (func (param i64) (result i64)))\n  (type $ct (cont $ft))\n")
	for _, op := range f.Yielding() {
		fmt.Fprintf(&b, "  (tag $%s (param i64) (result i64))\n", wasmName(op))
	}
	for _, h := range f.Handlers {
		var ops []string
		for _, c := range h.Clauses {
			fmt.Fprintf(&b, "  (func $clause_%s_%s (param $x i64) (param $k (ref null $ct)) (result i64) (local.get $x))\n", h.Name, wasmName(c.Op))
			if c.Repr() != "in-place" {
				ops = append(ops, wasmName(c.Op))
			}
		}
		if len(ops) == 0 {
			continue
		}
		fmt.Fprintf(&b, "  (func $handle_%s (param $body (ref $ct)) (param $x i64) (result i64)\n", h.Name)
		b.WriteString("    (local $k (ref null $ct))\n    (local.set $k (local.get $body))\n    (loop $l (result i64)\n")
		for _, op := range ops {
			fmt.Fprintf(&b, "      (block $on_%s (result i64 (ref $ct))\n", op)
		}
		b.WriteString("        (return (resume $ct")
		for _, op := range ops {
			fmt.Fprintf(&b, " (on $%s $on_%s)", op, op)
		}
		b.WriteString(" (local.get $x) (local.get $k)))\n")
		for i := len(ops) - 1; i >= 0; i-- {
			fmt.Fprintf(&b, "      )\n      (local.set $k) (local.set $x)\n      (local.set $x (call $clause_%s_%s (local.get $x) (local.get $k))) (br $l)\n", h.Name, ops[i])
		}
		b.WriteString("    )\n  )\n")
	}
	b.WriteString(")\n")
	w := b.String()
	return w, ValidateWasm(w)
}

// ValidateWasm checks emitted WasmFX text: balanced s-expressions, and
// every resume handler clause and suspension names a declared tag and
// every call a defined function.
func ValidateWasm(w string) error {
	depth := 0
	for i, r := range w {
		switch r {
		case '(':
			depth++
		case ')':
			depth--
			if depth < 0 {
				return fmt.Errorf("fx: wasmfx: unbalanced ')' at byte %d", i)
			}
		}
	}
	if depth != 0 {
		return fmt.Errorf("fx: wasmfx: %d unclosed forms", depth)
	}
	tags, funcs := map[string]bool{}, map[string]bool{}
	fields := strings.Fields(strings.NewReplacer("(", " ( ", ")", " ) ").Replace(w))
	for i := 0; i+1 < len(fields); i++ {
		switch fields[i] {
		case "tag":
			tags[fields[i+1]] = true
		case "func":
			funcs[fields[i+1]] = true
		}
	}
	for i := 0; i+1 < len(fields); i++ {
		switch fields[i] {
		case "on", "suspend":
			if !tags[fields[i+1]] {
				return fmt.Errorf("fx: wasmfx: %s names undeclared tag %s", fields[i], fields[i+1])
			}
		case "call":
			if !funcs[fields[i+1]] {
				return fmt.Errorf("fx: wasmfx: call of undefined %s", fields[i+1])
			}
		}
	}
	return nil
}

// Explore weighs the cost of the handlers' operations per representation
// ("asmfx-explore"): cycles per perform and resume for the evidence
// passing the compiler chose (in place ≈ a direct call, yield ≈ the cell
// writes, a continuation constructor and the prompt's dispatch), against
// WasmFX/AsmFX stack switching (two register-file swaps) and CPS
// (a closure allocation per bind), weighted by each clause's resumptions.
func (f Program) Explore() map[string]int {
	out := map[string]int{"evidence": 0, "stack-switch": 0, "cps": 0}
	for _, h := range f.Handlers {
		for _, c := range h.Clauses {
			w := max(c.Resumes, 1)
			if c.Repr() == "in-place" {
				out["evidence"] += 5 * w
			} else {
				out["evidence"] += 25 * w
			}
			out["stack-switch"] += 30 * w
			out["cps"] += 60 * w
		}
	}
	return out
}

// CheckClosed verifies the lowered module leaves no handler behind: no
// handle or resume remains, and the continuation dispatcher has an arm
// for every continuation constructor, so a yielded continuation always
// resumes.
func (l Lowering) CheckClosed() error {
	arms := map[string]bool{}
	for _, d := range l.Module.Decls {
		var bad *core.Term
		walk(d.Body, func(t *core.Term) {
			if bad == nil && (t.Kind == core.KHandle || t.Kind == core.KResume) {
				bad = t
			}
			if d.Name == "cont%apply" && t.Kind == core.KMatch {
				for _, c := range t.Cases {
					if c.Pattern != nil {
						arms[c.Pattern.Name] = true
					}
				}
			}
		})
		if bad != nil {
			return fmt.Errorf("fx: %s keeps a %s after evidence passing", d.Name, bad.Kind)
		}
	}
	for name := range l.Conts {
		if !arms[name] {
			return fmt.Errorf("fx: continuation %s has no arm in cont%%apply", name)
		}
	}
	return nil
}
