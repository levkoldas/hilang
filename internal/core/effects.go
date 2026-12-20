package core

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strings"

	"hilang/internal/core/track"
	"hilang/internal/ir"
)

// A row's tail is a set of row variables, held in Row.Tail as their
// names, sorted, distinct and joined by rowTailSep (a separator no
// identifier contains): the sequential composition of a computation with
// row {L₁ | ρ₁} and one with row {L₂ | ρ₂} performs {L₁, L₂ | ρ₁, ρ₂}.
const rowTailSep = "+"

// rowTails is the set of row variables of r's tail.
func rowTails(r Row) []string {
	if r.Tail == "" {
		return nil
	}
	return strings.Split(r.Tail, rowTailSep)
}

// joinTails renders a set of row variables as a tail.
func joinTails(tails []string) string {
	if len(tails) == 0 {
		return ""
	}
	tails = slices.Clone(tails)
	slices.Sort(tails)
	return strings.Join(slices.Compact(tails), rowTailSep)
}

// rowUnion composes effects sequentially: both rows must be admitted.
func rowUnion(a, b Row) Row {
	out := Row{Labels: append(append([]string(nil), a.Labels...), b.Labels...)}
	switch {
	case a.Tail == "" && b.Tail == "":
		out.Closed = a.Closed && b.Closed
	case a.Tail == "" || a.Tail == b.Tail:
		out.Tail = b.Tail
	case b.Tail == "":
		out.Tail = a.Tail
	default:
		out.Tail = joinTails(append(rowTails(a), rowTails(b)...))
	}
	return out.Normalize()
}

func rowSubtract(r Row, labels map[string]bool) Row {
	out := Row{Tail: r.Tail, Closed: r.Closed}
	for _, l := range r.Labels {
		if !labels[l] {
			out.Labels = append(out.Labels, l)
		}
	}
	return out.Normalize()
}

// rowIncludes decides Γ ⊢ need ≤ have: every label need performs is one
// of have's, and every row variable of need's tail is one of have's. A
// tail variable stands for effects chosen by the caller, so it admits no
// label of its own.
func rowIncludes(have, need Row) bool {
	for _, l := range need.Labels {
		if !have.Contains(l) {
			return false
		}
	}
	if need.Tail == "" || need.Tail == have.Tail {
		return true
	}
	tails := rowTails(have)
	for _, v := range rowTails(need) {
		if !slices.Contains(tails, v) {
			return false
		}
	}
	return true
}

// labelBase is the effect a label names, without its arguments:
// alloc<Heap> and alloc are both allocation.
func labelBase(label string) string {
	if i := strings.IndexAny(label, "<["); i >= 0 {
		return label[:i]
	}
	return label
}

// rowMentions reports whether a row performs an effect with one of the
// given bases.
func rowMentions(r Row, bases ...string) (string, bool) {
	for _, l := range r.Labels {
		if slices.Contains(bases, labelBase(l)) {
			return l, true
		}
	}
	return "", false
}

// atomicRow is the effect of an atomic (or synchronous) section.
var atomicRow = Row{Labels: []string{"atom"}}

// subeffect implements Γ ⊢ ρ₁ ≤ ρ₂ with ACUI row matching and grade bounds.
func subeffect(actual, allowed Row, actualGrade, allowedGrade Grade) error {
	if !rowIncludes(allowed, actual) {
		return fmt.Errorf("core: subeffecting failed: %s is not included in %s", actual, allowed)
	}
	if err := gradeAtMost(actualGrade, allowedGrade); err != nil {
		return fmt.Errorf("core: grade bound violated: %w", err)
	}
	return nil
}

// matchRows instantiates the row variables of a parameter's latent row
// (the callee's, quantified at its declaration) so that it admits the
// latent row of the argument passed for it (ROW-UNIFY by ACUI matching):
// each variable of want's tail stands for the argument's labels want
// does not list and for the argument's own tail. The argument's row
// variables are the caller's and are never instantiated, so a callee and
// a caller variable of the same name stay distinct. A variable matched by
// several arguments stands for all of their effects.
func matchRows(want, have Row, s map[string]Row) {
	extra := Row{Tail: have.Tail}
	for _, l := range have.Labels {
		if !want.Contains(l) {
			extra.Labels = append(extra.Labels, l)
		}
	}
	for _, v := range rowTails(want) {
		if prev, ok := s[v]; ok {
			s[v] = rowUnion(prev, extra)
		} else {
			s[v] = extra.Normalize()
		}
	}
}

// spawnRowVar is the row variable of spawn's signature (builtinType): the
// effects of the function the new thread runs, which spawn performs too.
// It is bounded (checkRowBounds); `%` keeps it apart from any source
// row variable.
const spawnRowVar = "spawn%e"

// checkRowBounds enforces the bounds of the bounded row variables an
// application solved (rowInstantiation). spawn's is the effects every
// thread performs natively (threadEffect): a spawned thread starts
// without evidence, so a handled operation has no handler there, and a
// row variable of the caller's could stand for one. native reports
// whether an effect is declared @[native].
func checkRowBounds(rows map[string]Row, native func(effect string) bool) error {
	sol, ok := rows[spawnRowVar]
	if !ok {
		return nil
	}
	if sol.Tail != "" {
		return fmt.Errorf("spawn's function performs the effects of row variable %s, which a spawned thread cannot run: its row must name only %s", strings.ReplaceAll(sol.Tail, rowTailSep, ", "), threadEffects)
	}
	for _, l := range sol.Labels {
		if !threadEffect(l, native) {
			return fmt.Errorf("spawn's function performs %s, which a spawned thread cannot run: its row must name only %s", l, threadEffects)
		}
	}
	return nil
}

// threadEffects names what a spawned thread may perform (threadEffect).
const threadEffects = "alloc, ffi, io, par, shared and std::io's native Io"

// threadEffect reports whether native code performs label on any thread
// without a handler: allocation (each thread has its own arena), C calls
// (each thread has its own thread-local storage and arena record; the C
// code's own thread safety is its obligation, choices.md C21), nested
// threads, atomic words, and standard output and the operating system
// (io and the operations of std::io's native Io: the output buffer and
// scratch spaces are behind the backend's output lock, the rest are
// system calls and the thread's own arena). div would let join wait
// forever, a thrown exception or a handled operation has no handler on
// the thread, and threads have no transactions (atom) or devices (sbi,
// mmio).
func threadEffect(label string, native func(effect string) bool) bool {
	switch labelBase(label) {
	case "alloc", "ffi", "io", "par", "shared":
		return true
	}
	eff, _ := splitLabel(label)
	return effectBase(eff) == "Io" && native(effectBase(eff))
}

// Grade constructors and ordered semiring operations.
func gradeZero() Grade { return Grade{Op: ir.GZero} }
func gradeOne() Grade  { return Grade{Op: ir.GOne} }

// gradeLiteral is the Op of a grade that is a natural number literal.
const gradeLiteral ir.GradeOp = 255

func gradeAdd(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero {
		return a
	}
	return Grade{Op: ir.GAdd, Args: []*Grade{&a, &b}}
}

func gradeSeq(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero || b.Op == ir.GOne {
		return a
	}
	if a.Op == ir.GOne {
		return b
	}
	if a.Op == ir.GInf || b.Op == ir.GInf {
		return Grade{Op: ir.GInf}
	}
	return Grade{Op: ir.GMul, Args: []*Grade{&a, &b}}
}

func gradeJoin(a, b Grade) Grade {
	if a.Op == ir.GZero {
		return b
	}
	if b.Op == ir.GZero {
		return a
	}
	return Grade{Op: ir.GMax, Args: []*Grade{&a, &b}}
}

// gradeAtMost decides the grade inequality a ≤ b over Nat ∪ {ω}
// (GRADE-CONSTRAINT) for every value of the grade variables, which range
// over Nat. The kernel's arithmetic prover decides it; a grade it cannot
// state (a non-linear ⌈…⌉) is an error, never a guess.
func gradeAtMost(a, b Grade) error {
	vars := map[string]bool{}
	leaf := func(g Grade) (*LinExpr, error) {
		var l *LinExpr
		var err error
		if g.Op == ir.GVar {
			l = linAtom(gradeVarName(g))
		} else if l, err = ceilLin(g.Text); err != nil {
			return nil, err
		}
		for atom := range l.Coeff {
			for _, x := range monomialFactors(atom) {
				vars[x] = true
			}
		}
		return l, nil
	}
	actual, err := toBound(a, leaf)
	if err != nil {
		return err
	}
	allowed, err := toBound(b, leaf)
	if err != nil {
		return err
	}
	if allowed.op == ir.GInf {
		return nil
	}
	if actual.op == ir.GInf {
		return errors.New("core: infinite grade exceeds finite bound")
	}
	var nat []string
	for x := range vars {
		nat = append(nat, x+" ≥ 0")
	}
	slices.Sort(nat)
	for _, p := range actual.paths() {
		goal, trivial := allowed.goal(p.amount)
		if trivial {
			continue
		}
		if !proves(goal, append(slices.Clip(nat), p.conds...)) {
			return fmt.Errorf("core: grade %s exceeds bound %s", a, b)
		}
	}
	return nil
}

func gradeVarName(g Grade) string {
	if g.Name != "" {
		return g.Name
	}
	return g.Text
}

// gradeBound is a grade in the form the arithmetic prover decides: ω, a
// polynomial (op GVar), or the min or max of two bounds.
type gradeBound struct {
	op   ir.GradeOp
	lin  *LinExpr
	args [2]*gradeBound
}

var infBound = &gradeBound{op: ir.GInf}

func linBound(l *LinExpr) *gradeBound { return &gradeBound{op: ir.GVar, lin: l} }

// toBound converts a grade expression; leaf resolves a grade variable or
// a ⌈…⌉ term to arithmetic.
func toBound(g Grade, leaf func(Grade) (*LinExpr, error)) (*gradeBound, error) {
	switch g.Op {
	case ir.GZero:
		return linBound(&LinExpr{}), nil
	case ir.GOne:
		return linBound(linConstant(1)), nil
	case ir.GInf:
		return infBound, nil
	case ir.GVar, ir.GCeil:
		l, err := leaf(g)
		if err != nil {
			return nil, err
		}
		return linBound(l), nil
	case ir.GAdd, ir.GMul, ir.GMin, ir.GMax:
		if len(g.Args) == 0 {
			return nil, fmt.Errorf("core: grade %s has no operands", g)
		}
		out, err := toBound(*g.Args[0], leaf)
		if err != nil {
			return nil, err
		}
		for _, a := range g.Args[1:] {
			next, err := toBound(*a, leaf)
			if err != nil {
				return nil, err
			}
			switch g.Op {
			case ir.GAdd:
				out, err = addBound(out, next)
			case ir.GMul:
				out, err = mulBound(out, next)
			default:
				out = minMaxBound(g.Op, out, next)
			}
			if err != nil {
				return nil, fmt.Errorf("core: grade %s: %w", g, err)
			}
		}
		return out, nil
	case gradeLiteral:
		if g.Value > math.MaxInt64 {
			return nil, fmt.Errorf("core: grade %d is out of range", g.Value)
		}
		return linBound(linConstant(int64(g.Value))), nil
	}
	return nil, fmt.Errorf("core: unknown grade form %d", g.Op)
}

func minMaxBound(op ir.GradeOp, a, b *gradeBound) *gradeBound {
	switch {
	case a.op == ir.GInf:
		if op == ir.GMin {
			return b
		}
		return a
	case b.op == ir.GInf:
		if op == ir.GMin {
			return a
		}
		return b
	case a.op == ir.GVar && b.op == ir.GVar && isConstLin(a.lin) && isConstLin(b.lin):
		// Constants fold: max(1, 1) is 1, so products stay linear.
		if (op == ir.GMin) == (a.lin.Const <= b.lin.Const) {
			return a
		}
		return b
	}
	return &gradeBound{op: op, args: [2]*gradeBound{a, b}}
}

// addBound is a + b; addition distributes over min and max.
func addBound(a, b *gradeBound) (*gradeBound, error) {
	switch {
	case a.op == ir.GInf || b.op == ir.GInf:
		return infBound, nil
	case a.op == ir.GVar && b.op == ir.GVar:
		out := cloneLin(a.lin)
		if err := addLinChecked(out, b.lin, 1); err != nil {
			return nil, err
		}
		return linBound(out), nil
	case b.op != ir.GVar:
		a, b = b, a
	}
	x, err := addBound(a.args[0], b)
	if err != nil {
		return nil, err
	}
	y, err := addBound(a.args[1], b)
	if err != nil {
		return nil, err
	}
	return minMaxBound(a.op, x, y), nil
}

// mulBound is a · b. A constant factor (grades are natural numbers, so
// it is non-negative) distributes over min and max; ω·0 is 0.
func mulBound(a, b *gradeBound) (*gradeBound, error) {
	isZero := func(x *gradeBound) bool { return x.op == ir.GVar && isConstLin(x.lin) && x.lin.Const == 0 }
	switch {
	case isZero(a) || isZero(b):
		return linBound(&LinExpr{}), nil
	case a.op == ir.GInf || b.op == ir.GInf:
		return infBound, nil
	case a.op == ir.GVar && b.op == ir.GVar:
		p, err := mulLin(a.lin, b.lin)
		if err != nil {
			return nil, err
		}
		return linBound(p), nil
	case b.op != ir.GVar:
		a, b = b, a
	}
	if b.op != ir.GVar {
		return nil, fmt.Errorf("the product of two minima or maxima is not linear arithmetic")
	}
	if !isConstLin(b.lin) {
		return nil, fmt.Errorf("the product of %s and a min or max is not linear arithmetic", b.lin)
	}
	x, err := mulBound(a.args[0], b)
	if err != nil {
		return nil, err
	}
	y, err := mulBound(a.args[1], b)
	if err != nil {
		return nil, err
	}
	return minMaxBound(a.op, x, y), nil
}

// goal is the formula amount ≤ b; trivial when b is ω.
func (b *gradeBound) goal(amount *LinExpr) (string, bool) {
	switch b.op {
	case ir.GInf:
		return "", true
	case ir.GMin, ir.GMax:
		x, xt := b.args[0].goal(amount)
		y, yt := b.args[1].goal(amount)
		switch {
		case b.op == ir.GMax && (xt || yt):
			return "", true
		case xt:
			return y, false
		case yt:
			return x, false
		case b.op == ir.GMin:
			return "(" + x + ") ∧ (" + y + ")", false
		}
		return "(" + x + ") ∨ (" + y + ")", false
	}
	return amount.String() + " ≤ " + b.lin.String(), false
}

// boundPath is one way a bounded quantity can come about: its amount
// when the path conditions hold.
type boundPath struct {
	amount *LinExpr
	conds  []string
}

// paths over-approximates a finite bound by alternatives whose maximum
// covers it: max(a, b) is a or b; min(a, b) is a where a ≤ b and b
// elsewhere.
func (b *gradeBound) paths() []boundPath {
	switch b.op {
	case ir.GMax:
		return append(b.args[0].paths(), b.args[1].paths()...)
	case ir.GMin:
		x, y := b.args[0], b.args[1]
		if x.op == ir.GVar && y.op == ir.GVar {
			return []boundPath{
				{amount: x.lin, conds: []string{x.lin.String() + " ≤ " + y.lin.String()}},
				{amount: y.lin, conds: []string{y.lin.String() + " < " + x.lin.String()}},
			}
		}
		if x.op == ir.GInf {
			return y.paths()
		}
		return x.paths()
	}
	return []boundPath{{amount: b.lin}}
}

// ceilLin is the arithmetic of a ⌈t⌉ grade term: t itself when it is
// linear (or polynomial) arithmetic, whose values are integers; for
// ⌈log₂ t⌉, the number when t is a constant and otherwise the atom
// log2(t), which the prover treats as an unknown with the facts of
// log2Facts. Anything else is not stated in the arithmetic the kernel
// decides, and is rejected.
func ceilLin(text string) (*LinExpr, error) {
	t := stripParens(strings.TrimSpace(text))
	for _, log := range []string{"log₂", "log2"} {
		inner, ok := strings.CutPrefix(t, log)
		if !ok {
			continue
		}
		l, err := parseLinText(stripParens(strings.TrimSpace(inner)))
		if err != nil {
			return nil, fmt.Errorf("core: ⌈%s⌉ is not linear arithmetic: %v", text, err)
		}
		if isConstLin(l) {
			if l.Const <= 1 {
				return &LinExpr{}, nil
			}
			return linConstant(int64(bits.Len64(uint64(l.Const - 1)))), nil
		}
		return linAtom(appKey(log2Head, []*LinExpr{l})), nil
	}
	l, err := parseLinText(t)
	if err != nil {
		return nil, fmt.Errorf("core: ⌈%s⌉ is not linear arithmetic: %v", text, err)
	}
	for atom := range l.Coeff {
		if strings.ContainsAny(atom, "()") {
			return nil, fmt.Errorf("core: ⌈%s⌉ is not linear arithmetic: %s is not a variable", text, atom)
		}
	}
	return l, nil
}

// stripParens removes parentheses enclosing all of t.
func stripParens(t string) string {
	for len(t) >= 2 && t[0] == '(' && t[len(t)-1] == ')' {
		depth := 0
		for i := range len(t) - 1 {
			switch t[i] {
			case '(':
				depth++
			case ')':
				depth--
			}
			if depth == 0 {
				return t
			}
		}
		t = strings.TrimSpace(t[1 : len(t)-1])
	}
	return t
}

// log2Head names ⌈log₂ x⌉ in arithmetic atoms; it is 0 for x ≤ 1.
const log2Head = "log2"

// log2Facts are true statements about the ⌈log₂ ·⌉ atoms among atoms:
// each is non-negative, 0 at arguments up to 1 and at least 1 above;
// ⌈log₂⌉ is monotone; and an argument at most half of (another + 1), and
// below it, has a logarithm at least one smaller (x ≤ 2^⌈log₂ x⌉, so such
// a y is at most 2^(⌈log₂ x⌉−1)).
func log2Facts(atoms map[string]bool) []string {
	type log struct{ key, arg string }
	var logs []log
	for a := range atoms {
		if head, args, ok := splitApp(a); ok && head == log2Head && len(args) == 1 {
			logs = append(logs, log{a, args[0]})
		}
	}
	slices.SortFunc(logs, func(x, y log) int { return strings.Compare(x.key, y.key) })
	var out []string
	for _, x := range logs {
		out = append(out, x.key+" ≥ 0", "¬("+x.arg+" ≤ 1) ∨ "+x.key+" = 0", x.arg+" ≤ 1 ∨ 1 ≤ "+x.key)
		for _, y := range logs {
			if x == y {
				continue
			}
			out = append(out,
				"¬("+y.arg+" ≤ "+x.arg+") ∨ "+y.key+" ≤ "+x.key,
				"¬(1 ≤ "+y.arg+" ∧ 2*("+y.arg+") ≤ "+x.arg+" + 1 ∧ "+y.arg+" < "+x.arg+") ∨ "+y.key+" + 1 ≤ "+x.key)
		}
	}
	return out
}

func parseLinText(text string) (*LinExpr, error) {
	p := &formulaParser{src: text}
	p.next()
	var e LinExpr
	if err := p.lin(&e, 1); err != nil {
		return nil, err
	}
	if p.tok.kind != tokEOF {
		return nil, fmt.Errorf("core: trailing arithmetic input %q", p.tok.text)
	}
	return &e, nil
}

// rowSubst instantiates row variables, once: each variable of r's tail
// with a solution contributes the solution's labels and tail.
func rowSubst(r Row, s map[string]Row) Row {
	if r.Tail == "" || len(s) == 0 {
		return r.Normalize()
	}
	out := Row{Labels: slices.Clone(r.Labels)}
	var tails []string
	for _, v := range rowTails(r) {
		sol, ok := s[v]
		if !ok {
			tails = append(tails, v)
			continue
		}
		out.Labels = append(out.Labels, sol.Labels...)
		tails = append(tails, rowTails(sol)...)
	}
	out.Tail = joinTails(tails)
	out.Closed = out.Tail == ""
	return out.Normalize()
}

// latentRow is the effect a function type performs when applied to its
// first argument: its own row and that of a computation-typed result
// (`A -> B ! row`). A Π binding several variables is the curried
// function whose row is latent at its last argument: applying it to fewer
// arguments only builds a closure, so it performs nothing until the
// application that saturates it (the Π piHead leaves for the last
// binder carries the row).
func latentRow(pi *Term) Row {
	if len(pi.Binds) > 1 {
		return Row{}
	}
	r := pi.Effect
	if len(pi.Args) > 0 && pi.Args[0] != nil && pi.Args[0].Kind == KComputation {
		r = rowUnion(r, pi.Args[0].Effect)
	}
	return r
}

// latentGrade is the grade an application of a function type to its
// first argument costs, latent at the last argument as latentRow.
func latentGrade(pi *Term) Grade {
	if len(pi.Binds) > 1 {
		return Grade{}
	}
	return pi.Grade
}

// rowInstantiation matches the rows of function-typed parameters against
// the rows of the function arguments passed for them, arrow by arrow,
// solving the callee's row variables (effect polymorphism: map's row is
// its argument's row).
func rowInstantiation(param, arg *Term, s map[string]Row) {
	param, arg = unwrapComputation(param), unwrapComputation(arg)
	for param != nil && arg != nil && param.Kind == KPi && arg.Kind == KPi {
		if want := latentRow(param); want.Tail != "" {
			matchRows(want, latentRow(arg), s)
		}
		_, pr, ok := piHead(param)
		_, ar, ok2 := piHead(arg)
		if !ok || !ok2 {
			return
		}
		param, arg = unwrapComputation(pr), unwrapComputation(ar)
	}
}

// effectOf recomputes the effect row of a CORE term independently of the
// rows the elaborator stored on it: performed operations, the latent rows
// of applied functions (one per consumed Π, with row variables
// instantiated from function arguments), atomic sections, and handled
// computations minus the operations their handler discharges plus the
// handler clauses' own effects. Check compares it with each declaration's
// row, so an elaborator bug cannot hide an effect.
func effectOf(k *kenv, t *Term, handlers *track.Table[*Decl]) (Row, error) {
	if t == nil {
		return Row{}, nil
	}
	sub := func(args []*Term, k *kenv) (Row, error) {
		r := Row{}
		for _, a := range args {
			x, err := effectOf(k, a, handlers)
			if err != nil {
				return r, err
			}
			r = rowUnion(r, x)
		}
		return r, nil
	}
	cases := func(r Row) (Row, error) {
		var scrutTy *Term
		if t.Kind == KMatch && len(t.Args) > 0 {
			scrutTy, _ = infer(k, t.Args[0])
		}
		for _, c := range t.Cases {
			inner := k
			if scrutTy != nil {
				ctx, absurd, err := patternContext(k, c.Pattern, unwrapComputation(scrutTy), t.Args[0])
				if err != nil {
					return r, err
				}
				if absurd {
					continue
				}
				inner = ctx
			}
			x, err := effectOf(inner, c.Body, handlers)
			if err != nil {
				return r, err
			}
			r = rowUnion(r, x)
		}
		return r, nil
	}
	switch t.Kind {
	case KLam, KPi, KType, KCon, KSigma, KRefine, KProof, KAssume, KLit, KUnit:
		return Row{}, nil
	case KVar:
		if _, local := k.lookup(t.Name); local {
			return Row{}, nil
		}
		if g, ok := k.globalType(t.Name); ok && g != nil && unwrapComputation(g).Kind != KPi {
			return g.Effect, nil
		}
		return Row{}, nil
	case KPerform:
		label := t.Name
		if label == "throw" && len(t.Args) == 1 {
			// The built-in throw (a declared operation has a label
			// `E.op`): its label names the payload's type.
			payload, err := infer(k, t.Args[0])
			if err != nil {
				return Row{}, err
			}
			label = exnLabel(payload)
		}
		r, err := sub(t.Args, k)
		return rowUnion(Row{Labels: []string{label}}, r), err
	case KAtomic:
		r, err := sub(t.Args, k)
		return rowUnion(r, atomicRow), err
	case KLet:
		if len(t.Args) < 2 || len(t.Binds) == 0 {
			break
		}
		v, err := effectOf(k, t.Args[0], handlers)
		if err != nil {
			return v, err
		}
		b, err := effectOf(k.bind(t.Binds[0].Name, t.Binds[0].Type, t.Binds[0].Mult), t.Args[1], handlers)
		return rowUnion(v, b), err
	case KApp:
		r, err := sub(t.Args, k)
		if err != nil || len(t.Args) == 0 {
			return r, err
		}
		var fnTy *Term
		if t.Args[0].Kind == KVar {
			if b, ok := k.lookup(t.Args[0].Name); ok {
				fnTy = b.Type
			} else if g, ok := k.globalType(t.Args[0].Name); ok {
				fnTy = g
			}
		}
		latent := Row{}
		inst := map[string]Row{}
		for i := 1; i < len(t.Args) && fnTy != nil; i++ {
			fnTy = unwrapComputation(fnTy)
			if fnTy.Kind != KPi || len(fnTy.Args) == 0 || len(fnTy.Binds) == 0 {
				break
			}
			latent = rowUnion(latent, latentRow(fnTy))
			b, rest, _ := piHead(fnTy)
			if argTy, err := infer(k, t.Args[i]); err == nil {
				rowInstantiation(b.Type, argTy, inst)
			}
			fnTy = rest
		}
		return rowUnion(r, rowSubst(latent, inst)), nil
	case KHandle:
		if len(t.Args) == 0 {
			break
		}
		body, err := effectOf(k, t.Args[0], handlers)
		if err != nil {
			return body, err
		}
		if len(t.Args) > 1 {
			// The handler is `h` or `h p…` (a parameterised handler and
			// its parameter values).
			ref, params := t.Args[1], Row{}
			if ref.Kind == KApp && len(ref.Args) > 0 {
				if params, err = sub(ref.Args[1:], k); err != nil {
					return params, err
				}
				ref = ref.Args[0]
			}
			if h, ok := handlers.Get(ref.Name); ok && ref.Kind == KVar {
				ops := map[string]bool{}
				for _, c := range h.Clauses {
					ops[c.Name] = true
				}
				ops = dischargedLabels(k.effects, declaredEffect(k.effects), body, ops)
				return rowUnion(rowUnion(rowSubtract(body, ops), h.Effect), params), nil
			}
		}
		return body, nil
	}
	r, err := sub(t.Args, k)
	if err != nil {
		return r, err
	}
	return cases(r)
}

// hasOpenRow reports whether a type mentions a row variable.
func hasOpenRow(t *Term) bool {
	if t == nil {
		return false
	}
	if (t.Kind == KPi || t.Kind == KComputation) && t.Effect.Tail != "" {
		return true
	}
	for _, a := range t.Args {
		if hasOpenRow(a) {
			return true
		}
	}
	for _, b := range t.Binds {
		if hasOpenRow(b.Type) {
			return true
		}
	}
	return false
}

// substRows instantiates the row variables of a type.
func substRows(t *Term, s map[string]Row) *Term {
	if t == nil || len(s) == 0 || !hasOpenRow(t) {
		return t
	}
	c := *t
	if c.Kind == KPi || c.Kind == KComputation {
		c.Effect = rowSubst(c.Effect, s)
	}
	c.Args = make([]*Term, len(t.Args))
	for i, a := range t.Args {
		c.Args[i] = substRows(a, s)
	}
	c.Binds = make([]*Binding, len(t.Binds))
	for i, b := range t.Binds {
		nb := *b
		nb.Type = substRows(b.Type, s)
		c.Binds[i] = &nb
	}
	return &c
}
