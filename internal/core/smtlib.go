package core

import (
	"fmt"
	"maps"
	"math"
	"net/url"
	"slices"
	"strconv"
	"strings"
)

// SMTLIB renders the obligation hyps ⊢ goal as an SMT-LIB2 script that
// asserts each hypothesis (named h0, h1, …) and the negated goal (named
// goal), so it is unsatisfiable exactly when the obligation is valid. The
// formulas are translated from the kernel's formula trees, not from their
// text:
//
//   - atoms are integer constants, monomials products, quantifiers
//     forall/exists over Int with their range as a guard;
//   - array_get(a, i) is (select a i) over (Array Int Int) and len(a) an
//     uninterpreted function of the array, when a occurs only as an array
//     (else, like every other application, an uninterpreted function over
//     Int);
//   - $div and $mod, the truncating division and remainder of the
//     verification conditions (vcgen.go), are defined from SMT-LIB's
//     Euclidean div; $wrapadd, $wrapsub and $wrapmul are the two's
//     complement results of the wrapping operators, defined exactly;
//   - Bool values are the integers 0 and 1, as in the logic;
//   - a Float is the integer of its bits, as in the logic (floats.go): a
//     constant that occurs only as an operand of the Float operations is
//     a (_ BitVec 64), read as a Float64 of the FloatingPoint theory by
//     (_ to_fp 11 53) (any other Float operand is the Int's int2bv);
//     $fadd, $fsub, $fmul, $fdiv and $fneg are uninterpreted functions of
//     the bits whose results read as fp.add, fp.sub, fp.mul, fp.div (RNE)
//     and fp.neg of their operands (asserted of each ground application,
//     and for all operands of one applied under a quantifier), which
//     leaves a NaN's bits open, as the logic does; a comparison of ordinals ($ford) is
//     the FloatingPoint predicate it encodes (fp.leq, fp.lt, fp.eq,
//     fp.isNaN, floatAtom), and any other use of an ordinal is |hi.ford|,
//     defined from the bits.
//
// The script sets :produce-models and :produce-unsat-cores and ends with
// (check-sat).
func SMTLIB(goal string, hyps []string) (string, error) {
	fs := make([]*Formula, 0, len(hyps)+1)
	for _, h := range hyps {
		f, err := decodeFormula(h)
		if err != nil {
			return "", fmt.Errorf("hypothesis %q: %w", h, err)
		}
		fs = append(fs, f)
	}
	g, err := decodeFormula(goal)
	if err != nil {
		return "", fmt.Errorf("goal %q: %w", goal, err)
	}
	fs = append(fs, g)
	w := &smtWriter{vars: map[string]bool{}, funcs: map[string]int{}, arrays: arraySorted(fs), floats: floatSorted(fs),
		floatOps: map[string]bool{}, floatAxioms: map[string]bool{}, floatInst: map[string]string{}}
	asserts := make([]string, len(fs))
	for i, f := range fs {
		s, err := w.formula(f)
		if err != nil {
			return "", err
		}
		name := "h" + strconv.Itoa(i)
		if i == len(fs)-1 {
			s, name = "(not "+s+")", "goal"
		}
		asserts[i] = "(assert (! " + s + " :named " + name + "))"
	}
	var b strings.Builder
	b.WriteString("(set-option :produce-models true)\n(set-option :produce-unsat-cores true)\n(set-logic ALL)\n")
	if w.tdiv {
		b.WriteString("(define-fun |hi.tdiv| ((a Int) (b Int)) Int (ite (= (>= a 0) (> b 0)) (div (abs a) (abs b)) (- (div (abs a) (abs b)))))\n")
	}
	if w.wrap {
		b.WriteString("(define-fun |hi.wrap| ((x Int)) Int (- (mod (+ x 9223372036854775808) 18446744073709551616) 9223372036854775808))\n")
	}
	if w.ford {
		fmt.Fprintf(&b, "(define-fun |hi.ford| ((x (_ BitVec 64))) Int (ite (fp.isNaN ((_ to_fp 11 53) x)) %d (ite (= ((_ extract 63 63) x) #b1) (- (bv2nat ((_ extract 62 0) x))) (bv2nat ((_ extract 62 0) x)))))\n", int64(floatOrdNaN))
	}
	if w.sint {
		b.WriteString("(define-fun |hi.sint| ((x (_ BitVec 64))) Int (ite (bvslt x #x0000000000000000) (- (bv2nat x) 18446744073709551616) (bv2nat x)))\n")
	}
	for _, v := range slices.Sorted(maps.Keys(w.vars)) {
		sort := "Int"
		switch {
		case w.arrays[v]:
			sort = "(Array Int Int)"
		case w.floats[v]:
			sort = "(_ BitVec 64)"
		}
		fmt.Fprintf(&b, "(declare-fun %s () %s)\n", smtSymbol(v), sort)
	}
	if w.len {
		b.WriteString("(declare-fun |hi.len| ((Array Int Int)) Int)\n")
	}
	for _, f := range slices.Sorted(maps.Keys(w.funcs)) {
		fmt.Fprintf(&b, "(declare-fun %s (%s) Int)\n", f, strings.TrimSpace(strings.Repeat("Int ", w.funcs[f])))
	}
	for _, op := range slices.Sorted(maps.Keys(w.floatOps)) {
		const bits = "(_ BitVec 64)"
		sig := bits
		if floatArity(op) == 2 {
			sig = bits + " " + bits
		}
		fmt.Fprintf(&b, "(declare-fun %s (%s) %s)\n", smtFunction(op, floatArity(op)), sig, bits)
		if !w.floatAxioms[op] {
			continue
		}
		operands, params := []string{"a"}, "(a "+bits+")"
		if floatArity(op) == 2 {
			operands, params = []string{"a", "b"}, params+" (b "+bits+")"
		}
		app, value := smtFloatOp(op, operands)
		fmt.Fprintf(&b, "(assert (forall (%s) (! (= %s %s) :pattern (%s))))\n", params, smtFP(app), value, app)
	}
	for _, app := range slices.Sorted(maps.Keys(w.floatInst)) {
		fmt.Fprintf(&b, "(assert (= %s %s))\n", smtFP(app), w.floatInst[app])
	}
	for _, a := range asserts {
		b.WriteString(a)
		b.WriteByte('\n')
	}
	b.WriteString("(check-sat)\n")
	return b.String(), nil
}

type smtWriter struct {
	vars   map[string]bool // free constants
	funcs  map[string]int  // uninterpreted functions over Int, by arity
	arrays map[string]bool // constants of sort (Array Int Int)
	bound  []string        // quantified variables in scope
	len    bool            // len over arrays is used
	tdiv   bool
	wrap   bool
	ford   bool            // |hi.ford| is used
	sint   bool            // |hi.sint| is used
	floats map[string]bool // constants of sort (_ BitVec 64)
	// floatOps are the Float operations used, each declared over bits;
	// floatInst are the values of their ground applications, and
	// floatAxioms the operations applied under a quantifier, axiomatized
	// for every operand.
	floatOps, floatAxioms map[string]bool
	floatInst             map[string]string
}

// smtFloatOps are the FloatingPoint operations of the binary Float
// operations of the logic.
var smtFloatOps = map[string]string{"$fadd": "fp.add", "$fsub": "fp.sub", "$fmul": "fp.mul", "$fdiv": "fp.div"}

// smtFloatOp is an application of a Float operation to operand bits and
// the Float64 its result reads as.
func smtFloatOp(op string, operands []string) (app, value string) {
	app = "(" + smtFunction(op, len(operands)) + " " + strings.Join(operands, " ") + ")"
	if fn, ok := smtFloatOps[op]; ok {
		return app, "(" + fn + " RNE " + smtFP(operands[0]) + " " + smtFP(operands[1]) + ")"
	}
	return app, "(fp.neg " + smtFP(operands[0]) + ")"
}

// arraySorted are the constants that occur only as arrays: as the first
// argument of array_get (and of len, which then applies to arrays alone).
// Any other use of one of them, or len applied to anything else, leaves
// every constant an integer and array_get uninterpreted.
func arraySorted(fs []*Formula) map[string]bool {
	arrays := map[string]bool{}  // first arguments of array_get
	lenArgs := map[string]bool{} // constant first arguments of len
	other := map[string]bool{}   // constants anywhere else
	lenOther := false            // len of something other than a constant
	var key func(k string)
	key = func(k string) {
		if fs := monomialFactors(k); len(fs) > 1 {
			for _, x := range fs {
				key(x)
			}
			return
		}
		head, args, ok := splitApp(k)
		if !ok {
			other[k] = true
			return
		}
		for i, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				continue
			}
			if i == 0 && (head == "array_get" && len(args) == 2 || head == "len" && len(args) == 1) {
				if x, ok := singleAtom(l); ok && !isBoundName(x) && !strings.Contains(x, "(") && len(monomialFactors(x)) == 1 {
					if head == "array_get" {
						arrays[x] = true
					} else {
						lenArgs[x] = true
					}
					continue
				}
				if head == "len" {
					lenOther = true
				}
			}
			for k := range l.Coeff {
				key(k)
			}
		}
	}
	var walk func(f *Formula)
	walk = func(f *Formula) {
		for _, l := range []*LinExpr{f.Left, f.Right} {
			if l != nil {
				for k := range l.Coeff {
					key(k)
				}
			}
		}
		for _, a := range f.Args {
			walk(a)
		}
	}
	for _, f := range fs {
		walk(f)
	}
	if lenOther {
		return map[string]bool{}
	}
	for x := range lenArgs {
		if !arrays[x] {
			return map[string]bool{}
		}
	}
	for x := range arrays {
		if other[x] {
			return map[string]bool{}
		}
	}
	return arrays
}

func (w *smtWriter) formula(f *Formula) (string, error) {
	switch f.Kind {
	case FormTrue:
		return "true", nil
	case FormFalse:
		return "false", nil
	case FormNot:
		a, err := w.formula(f.Args[0])
		if err != nil {
			return "", err
		}
		return "(not " + a + ")", nil
	case FormAnd, FormOr:
		op := "and"
		if f.Kind == FormOr {
			op = "or"
		}
		parts := make([]string, len(f.Args))
		for i, a := range f.Args {
			s, err := w.formula(a)
			if err != nil {
				return "", err
			}
			parts[i] = s
		}
		return "(" + op + " " + strings.Join(parts, " ") + ")", nil
	case FormForall, FormExists:
		x := smtSymbol(f.Var)
		w.bound = append(w.bound, f.Var)
		defer func() { w.bound = w.bound[:len(w.bound)-1] }()
		var guard []string
		for _, side := range []struct {
			l       *LinExpr
			isLower bool
		}{{f.Left, true}, {f.Right, false}} {
			if side.l == nil {
				continue
			}
			e, err := w.lin(side.l)
			if err != nil {
				return "", err
			}
			if side.isLower {
				guard = append(guard, "(<= "+e+" "+x+")")
			} else {
				guard = append(guard, "(<= "+x+" "+e+")")
			}
		}
		body, err := w.formula(f.Args[0])
		if err != nil {
			return "", err
		}
		g := "true"
		switch len(guard) {
		case 1:
			g = guard[0]
		case 2:
			g = "(and " + guard[0] + " " + guard[1] + ")"
		}
		if f.Kind == FormForall {
			return "(forall ((" + x + " Int)) (=> " + g + " " + body + "))", nil
		}
		return "(exists ((" + x + " Int)) (and " + g + " " + body + "))", nil
	case FormAtom:
		if s, ok, err := w.floatAtom(f); err != nil || ok {
			return s, err
		}
		l, err := w.lin(f.Left)
		if err != nil {
			return "", err
		}
		r, err := w.lin(f.Right)
		if err != nil {
			return "", err
		}
		switch f.Comp {
		case CompLe:
			return "(<= " + l + " " + r + ")", nil
		case CompLt:
			return "(< " + l + " " + r + ")", nil
		case CompEq:
			return "(= " + l + " " + r + ")", nil
		case CompNe:
			return "(not (= " + l + " " + r + "))", nil
		case CompGe:
			return "(>= " + l + " " + r + ")", nil
		case CompGt:
			return "(> " + l + " " + r + ")", nil
		}
	}
	return "", fmt.Errorf("core: no SMT-LIB form for %s", f)
}

// floatSorted are the constants that occur only as operands of the Float
// operations (floats.go): their bits are a (_ BitVec 64).
func floatSorted(fs []*Formula) map[string]bool {
	floatUse, intUse := map[string]bool{}, map[string]bool{}
	var lin func(l *LinExpr, float bool)
	var key func(k string, float bool)
	key = func(k string, float bool) {
		if ms := monomialFactors(k); len(ms) > 1 {
			for _, x := range ms {
				key(x, false)
			}
			return
		}
		head, texts, ok := splitApp(k)
		if !ok {
			if float {
				floatUse[k] = true
			} else {
				intUse[k] = true
			}
			return
		}
		operands := isFloatHead(head) && len(texts) == floatArity(head)
		for _, t := range texts {
			if l, err := parseLinText(t); err == nil {
				lin(l, operands)
			}
		}
	}
	lin = func(l *LinExpr, float bool) {
		if l == nil {
			return
		}
		_, single := singleAtom(l)
		for k, c := range l.Coeff {
			if c != 0 {
				key(k, float && single)
			}
		}
	}
	var walk func(f *Formula)
	walk = func(f *Formula) {
		lin(f.Left, false)
		lin(f.Right, false)
		for _, a := range f.Args {
			walk(a)
		}
	}
	for _, f := range fs {
		walk(f)
	}
	out := map[string]bool{}
	for k := range floatUse {
		if !intUse[k] && !isBoundName(k) {
			out[k] = true
		}
	}
	return out
}

// smtFP reads bits (a (_ BitVec 64) term) as a Float64.
func smtFP(bits string) string { return "((_ to_fp 11 53) " + bits + ")" }

// smtBits is the (_ BitVec 64) literal of an integer's bits.
func smtBits(n int64) string { return fmt.Sprintf("#x%016x", uint64(n)) }

// floatTerm renders a Float operand as its bits, a (_ BitVec 64) term.
func (w *smtWriter) floatTerm(l *LinExpr) (string, error) {
	if isConstLin(l) {
		return smtBits(l.Const), nil
	}
	if key, ok := singleAtom(l); ok {
		if head, texts, isApp := splitApp(key); isApp && head != floatOrd && isFloatHead(head) && len(texts) == floatArity(head) {
			return w.floatApp(head, texts)
		}
		if w.floats[key] {
			w.vars[key] = true
			return smtSymbol(key), nil
		}
	}
	s, err := w.lin(l)
	if err != nil {
		return "", err
	}
	return "((_ int2bv 64) " + s + ")", nil
}

// floatApp renders an application of a Float operation as bits: for
// $ford, its operand's.
func (w *smtWriter) floatApp(head string, texts []string) (string, error) {
	parts := make([]string, len(texts))
	for i, t := range texts {
		l, err := parseLinText(t)
		if err != nil {
			return "", err
		}
		if parts[i], err = w.floatTerm(l); err != nil {
			return "", err
		}
	}
	if head == floatOrd {
		return parts[0], nil
	}
	w.floatOps[head] = true
	app, value := smtFloatOp(head, parts)
	if len(w.bound) == 0 {
		w.floatInst[app] = value
	} else {
		w.floatAxioms[head] = true
	}
	return app, nil
}

// floatAtom renders a comparison of Float ordinals, o(a) ⋈ c or
// o(a) ⋈ o(b), as the FloatingPoint predicate it is equivalent to (the
// ordinals of NaN exceed the others, of ±0 are 0): ok is false for any
// other atom.
func (w *smtWriter) floatAtom(f *Formula) (string, bool, error) {
	d, comp, err := atomDiff(f) // d ≤ 0, d = 0 or d ≠ 0
	if err != nil {
		return "", false, nil
	}
	keys := make([]string, 0, 2)
	for _, k := range sortedKeys(d.Coeff) {
		head, texts, ok := splitApp(k)
		if !ok || head != floatOrd || len(texts) != 1 || len(monomialFactors(k)) != 1 {
			return "", false, nil
		}
		keys = append(keys, k)
	}
	operand := func(k string) (string, error) {
		_, texts, _ := splitApp(k)
		bits, err := w.floatApp(floatOrd, texts)
		if err != nil {
			return "", err
		}
		return smtFP(bits), nil
	}
	not := func(s string) string { return "(not " + s + ")" }
	switch {
	case len(keys) == 1 && (d.Coeff[keys[0]] == 1 || d.Coeff[keys[0]] == -1) && d.Const != math.MinInt64:
		a, err := operand(keys[0])
		if err != nil {
			return "", false, err
		}
		if d.Coeff[keys[0]] == 1 { // o(a) ⋈ −k
			switch comp {
			case CompLe:
				return smtOrdLe(a, -d.Const), true, nil
			case CompEq:
				return smtOrdEq(a, -d.Const), true, nil
			}
			return not(smtOrdEq(a, -d.Const)), true, nil
		}
		switch comp { // k ⋈ o(a)
		case CompLe:
			return not(smtOrdLe(a, d.Const-1)), true, nil
		case CompEq:
			return smtOrdEq(a, d.Const), true, nil
		}
		return not(smtOrdEq(a, d.Const)), true, nil
	case len(keys) == 2 && d.Coeff[keys[0]] == -d.Coeff[keys[1]] && (d.Coeff[keys[0]] == 1 || d.Coeff[keys[0]] == -1):
		p, n := keys[0], keys[1] // d = o(p) − o(n) + k
		if d.Coeff[p] == -1 {
			p, n = n, p
		}
		a, err := operand(p)
		if err != nil {
			return "", false, err
		}
		b, err := operand(n)
		if err != nil {
			return "", false, err
		}
		le := func(x, y string) string { // o(x) ≤ o(y)
			return "(or (fp.isNaN " + y + ") (and (not (fp.isNaN " + x + ")) (fp.leq " + x + " " + y + ")))"
		}
		eq := "(or (and (fp.isNaN " + a + ") (fp.isNaN " + b + ")) (fp.eq " + a + " " + b + "))"
		switch {
		case comp == CompLe && d.Const == 0:
			return le(a, b), true, nil
		case comp == CompLe && d.Const == 1: // o(a) < o(b)
			return not(le(b, a)), true, nil
		case comp == CompEq && d.Const == 0:
			return eq, true, nil
		case comp == CompNe && d.Const == 0:
			return not(eq), true, nil
		}
	}
	return "", false, nil
}

// smtOrdFloat is the Float64 whose ordinal is c, in [−floatOrdInf,
// floatOrdInf] (+0 for 0).
func smtOrdFloat(c int64) string {
	bits := uint64(c)
	if c < 0 {
		bits = uint64(-c) | 1<<63
	}
	return smtFP(smtBits(int64(bits)))
}

// smtOrdLe is o(a) ≤ c for the Float64 a.
func smtOrdLe(a string, c int64) string {
	switch {
	case c >= floatOrdNaN:
		return "true"
	case c < -floatOrdInf:
		return "false"
	}
	return "(and (not (fp.isNaN " + a + ")) (fp.leq " + a + " " + smtOrdFloat(c) + "))"
}

// smtOrdEq is o(a) = c for the Float64 a.
func smtOrdEq(a string, c int64) string {
	switch {
	case c == floatOrdNaN:
		return "(fp.isNaN " + a + ")"
	case c < -floatOrdInf || c > floatOrdInf:
		return "false"
	}
	return "(fp.eq " + a + " " + smtOrdFloat(c) + ")"
}

func smtInt(n int64) string {
	if n < 0 {
		if n == -n { // MinInt64
			return "(- 9223372036854775808)"
		}
		return "(- " + strconv.FormatInt(-n, 10) + ")"
	}
	return strconv.FormatInt(n, 10)
}

func (w *smtWriter) lin(l *LinExpr) (string, error) {
	if l == nil {
		return "0", nil
	}
	var parts []string
	if l.Const != 0 {
		parts = append(parts, smtInt(l.Const))
	}
	for _, k := range sortedKeys(l.Coeff) {
		a, err := w.atom(k)
		if err != nil {
			return "", err
		}
		if c := l.Coeff[k]; c != 1 {
			a = "(* " + smtInt(c) + " " + a + ")"
		}
		parts = append(parts, a)
	}
	switch len(parts) {
	case 0:
		return "0", nil
	case 1:
		return parts[0], nil
	}
	return "(+ " + strings.Join(parts, " ") + ")", nil
}

func (w *smtWriter) atom(key string) (string, error) {
	if fs := monomialFactors(key); len(fs) > 1 {
		parts := make([]string, len(fs))
		for i, x := range fs {
			s, err := w.atom(x)
			if err != nil {
				return "", err
			}
			parts[i] = s
		}
		return "(* " + strings.Join(parts, " ") + ")", nil
	}
	head, texts, ok := splitApp(key)
	if !ok {
		if !slices.Contains(w.bound, key) {
			w.vars[key] = true
		}
		if w.floats[key] {
			w.sint = true
			return "(|hi.sint| " + smtSymbol(key) + ")", nil
		}
		return smtSymbol(key), nil
	}
	if isFloatHead(head) && len(texts) == floatArity(head) {
		bits, err := w.floatApp(head, texts)
		if err != nil {
			return "", err
		}
		if head == floatOrd {
			w.ford = true
			return "(|hi.ford| " + bits + ")", nil
		}
		w.sint = true
		return "(|hi.sint| " + bits + ")", nil
	}
	args := make([]string, len(texts))
	for i, t := range texts {
		l, err := parseLinText(t)
		if err != nil {
			return "", err
		}
		if args[i], err = w.lin(l); err != nil {
			return "", err
		}
	}
	array := len(texts) > 0 && w.arrays[texts[0]]
	switch {
	case head == "array_get" && len(args) == 2 && array:
		return "(select " + args[0] + " " + args[1] + ")", nil
	case head == "len" && len(args) == 1 && array:
		w.len = true
		return "(|hi.len| " + args[0] + ")", nil
	case head == "$div" && len(args) == 2:
		w.tdiv = true
		return "(|hi.tdiv| " + args[0] + " " + args[1] + ")", nil
	case head == "$mod" && len(args) == 2:
		w.tdiv = true
		return "(- " + args[0] + " (* " + args[1] + " (|hi.tdiv| " + args[0] + " " + args[1] + ")))", nil
	case head == "$wrapadd" && len(args) == 2:
		w.wrap = true
		return "(|hi.wrap| (+ " + args[0] + " " + args[1] + "))", nil
	case head == "$wrapsub" && len(args) == 2:
		w.wrap = true
		return "(|hi.wrap| (- " + args[0] + " " + args[1] + "))", nil
	case head == "$wrapmul" && len(args) == 2:
		w.wrap = true
		return "(|hi.wrap| (* " + args[0] + " " + args[1] + "))", nil
	}
	fn := smtFunction(head, len(args))
	w.funcs[fn] = len(args)
	if len(args) == 0 {
		return fn, nil
	}
	return "(" + fn + " " + strings.Join(args, " ") + ")", nil
}

func smtSymbol(name string) string {
	return "|v." + url.PathEscape(name) + "|"
}

func smtFunction(name string, arity int) string {
	return "|f" + strconv.Itoa(arity) + "." + url.PathEscape(name) + "|"
}
