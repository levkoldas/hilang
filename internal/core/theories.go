package core

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// Built-in theories: the kernel rewrites applications of the array,
// string and character builtins by their axioms (simp's stepTheory). Each
// axiom is a guarded equation that holds wherever the builtin does not
// trap (s ++ t is string_concat):
//
//	len(array_set(a, i, x))             = len(a)            0 ≤ i < len(a)
//	array_get(array_set(a, i, x), j)    = x                 0 ≤ i < len(a), j = i
//	                                    = array_get(a, j)   0 ≤ i < len(a), 0 ≤ j < len(a), j ≠ i
//	len(array_new(n, x))                = n                 n ≥ 0
//	array_get(array_new(n, x), j)       = x                 0 ≤ j < n
//	len(array_resize(a, n, x))          = n                 n ≥ 0
//	array_get(array_resize(a, n, x), j) = array_get(a, j)   0 ≤ j < n, j < len(a)
//	                                    = x                 0 ≤ j < n, j ≥ len(a)
//	string_len(s ++ t)                  = string_len(s) + string_len(t)
//	string_len(string_slice(s, i, j))   = j − i             0 ≤ i ≤ j ≤ string_len(s)
//	string_len(string_of_bytes(a, i, j)) = j − i            0 ≤ i ≤ j ≤ len(a)
//	string_byte(s ++ t, k)              = string_byte(s, k) 0 ≤ k < string_len(s)
//	                                    = string_byte(t, k − string_len(s))
//	                                                        string_len(s) ≤ k < string_len(s) + string_len(t)
//	string_byte(string_slice(s, i, j), k) = string_byte(s, i + k)
//	                                                        0 ≤ i ≤ j ≤ string_len(s), 0 ≤ k < j − i
//	string_byte(string_of_bytes(a, i, j), k) = array_get(a, i + k)
//	                                                        0 ≤ i ≤ j ≤ len(a), 0 ≤ k < j − i,
//	                                                        0 ≤ array_get(a, i + k) ≤ 255
//	(s ++ t) ++ u = s ++ (t ++ u)     "" ++ s = s     s ++ "" = s
//	string_slice(s, i, j)               = s                 i = 0, j = string_len(s)
//	string_eq(s, t)                     = 1 if s = t, 0 otherwise
//	char_code(c)                        = c                 (a Char is its code point)
//	char_of_code(n)                     = n                 n a Unicode scalar value
//
// and on string literals (stringAtom) the builtins evaluate: the length,
// a byte at a constant index, concatenation, a slice at constant bounds,
// equality. The lengths a guard compares with are reduced by the same
// axioms (lenCases, strLenCases), so a guard is arithmetic over the
// arguments. A rewrite replaces the application by each case's value
// under its guard and keeps it under the residual guard, the negation of
// the others: the cases are exhaustive by construction, so the rewritten
// goal is equivalent to the goal. The facts every application satisfies
// (builtinFacts) are lengths ≥ 0, bytes in [0, 255], string_eq a Bool,
// Float ordinals in their range (floats.go), and distinct string literals
// unequal.
//
// The axioms are those of a model in which every integer encodes one
// string and one array (bijectively), so they hold for every argument,
// and they agree with the builtins wherever these return.

// stringAtomPrefix starts the atom of a string literal; no source
// identifier starts with `$`.
const stringAtomPrefix = "$s'"

// stringAtom is the atom of a string literal: the prefix, then the bytes,
// an ASCII letter or digit as itself and any other byte as `_` and two
// hex digits ("a b" is $s'a_20b).
func stringAtom(s string) string {
	const hex = "0123456789abcdef"
	var b strings.Builder
	b.Grow(len(stringAtomPrefix) + len(s))
	b.WriteString(stringAtomPrefix)
	for i := range len(s) {
		c := s[i]
		if alnum(c) {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('_')
		b.WriteByte(hex[c>>4])
		b.WriteByte(hex[c&15])
	}
	return b.String()
}

// stringAtomValue is the literal a string atom stands for; only the
// canonical spelling (stringAtom's) is one, so distinct atoms are distinct
// strings.
func stringAtomValue(key string) (string, bool) {
	rest, ok := strings.CutPrefix(key, stringAtomPrefix)
	if !ok {
		return "", false
	}
	out := make([]byte, 0, len(rest))
	for i := 0; i < len(rest); i++ {
		c := rest[i]
		switch {
		case alnum(c):
			out = append(out, c)
		case c == '_' && i+2 < len(rest) && hexDigit(rest[i+1]) >= 0 && hexDigit(rest[i+2]) >= 0:
			v := byte(hexDigit(rest[i+1])<<4 | hexDigit(rest[i+2]))
			if alnum(v) {
				return "", false
			}
			out = append(out, v)
			i += 2
		default:
			return "", false
		}
	}
	return string(out), true
}

// isStringAtom reports whether key is the atom of a string literal (a
// constant, not a variable).
func isStringAtom(key string) bool {
	if !strings.HasPrefix(key, stringAtomPrefix) {
		return false
	}
	_, ok := stringAtomValue(key)
	return ok
}

// evalBuiltin is the value of a builtin application its axioms give
// unconditionally (a literal's length, the bytes of a literal, …): the
// value a definition evaluates to there.
func (env *proofEnv) evalBuiltin(key string) (*LinExpr, bool) {
	cs, ok := env.theoryCases(key)
	if !ok || len(cs) != 1 || cs[0].guard != nil {
		return nil, false
	}
	return cs[0].val, true
}

// maxLiteralBytes bounds the literal string_of_bytes evaluates to.
const maxLiteralBytes = 4096

// maxConstSteps bounds the rewrites constValue takes (one per write an
// element read passes).
const maxConstSteps = 64

// constValue is the constant l evaluates to by the unconditional axioms
// (a length of an allocated array, an element written at a known index),
// in at most maxConstSteps steps.
func (env *proofEnv) constValue(l *LinExpr) (int64, bool) {
	for range maxConstSteps {
		if isConstLin(l) {
			return l.Const, true
		}
		key, ok := singleAtom(l)
		if !ok {
			return 0, false
		}
		if l, ok = env.evalBuiltin(key); !ok {
			return 0, false
		}
	}
	return 0, false
}

func alnum(c byte) bool { return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' }

// hexDigit is the value of a lowercase hex digit, −1 for any other byte.
func hexDigit(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'a' && c <= 'f':
		return int(c-'a') + 10
	}
	return -1
}

// literalOf is the string literal l is, if it is one.
func literalOf(l *LinExpr) (string, bool) {
	key, ok := singleAtom(l)
	if !ok {
		return "", false
	}
	return stringAtomValue(key)
}

// maxTheoryDepth bounds the nesting the length reductions descend.
const maxTheoryDepth = 8

// builtinApp splits an application atom of a builtin the module does not
// shadow into its head and arguments.
func (env *proofEnv) builtinApp(key string) (string, []*LinExpr, bool) {
	open := strings.IndexByte(key, '(')
	if open <= 0 {
		return "", nil, false
	}
	switch key[:open] {
	case "len", "array_get", "array_set", "array_new", "array_resize",
		"string_len", "string_byte", "string_concat", "string_slice", "string_eq", "string_of_bytes",
		"char_code", "char_of_code":
	default:
		return "", nil, false
	}
	head, texts, ok := splitApp(key)
	if !ok || env.decls.At(head) != nil {
		return "", nil, false
	}
	args, err := linArgs(texts)
	if err != nil {
		return "", nil, false
	}
	return head, args, true
}

// builtinOf is builtinApp of a polynomial that is one application.
func (env *proofEnv) builtinOf(l *LinExpr) (string, []*LinExpr, bool) {
	key, ok := singleAtom(l)
	if !ok {
		return "", nil, false
	}
	return env.builtinApp(key)
}

func appAtom(head string, args ...*LinExpr) *LinExpr { return linAtom(appKey(head, args)) }

// linPlus is a + sign·b (nil on overflow).
func linPlus(a, b *LinExpr, sign int64) *LinExpr {
	out := cloneLin(a)
	if addLinChecked(out, b, sign) != nil {
		return nil
	}
	return out
}

// within is 0 ≤ i < n.
func within(i, n *LinExpr) *Formula {
	return conj(atomF(cloneLin(i), CompGe, linConstant(0)), atomF(cloneLin(i), CompLt, cloneLin(n)))
}

// anyCase is the disjunction over the cases of (guard ∧ f(value)): f of
// the value the cases describe.
func anyCase(cs []gval, f func(v *LinExpr) *Formula) *Formula {
	parts := make([]*Formula, len(cs))
	for i, c := range cs {
		parts[i] = guardAnd(c.guard, f(c.val))
	}
	return disj(parts...)
}

// withResidual completes the defined cases with self under the negation
// of their guards; a guard the arguments decide is folded (a true one is
// the only case).
func withResidual(defined []gval, self *LinExpr) []gval {
	kept := make([]gval, 0, len(defined)+1)
	guards := make([]*Formula, 0, len(defined))
	for _, c := range defined {
		if v, known := formulaValue(c.guard); known {
			if v {
				return []gval{{val: c.val}}
			}
			continue
		}
		kept = append(kept, c)
		guards = append(guards, c.guard)
	}
	if len(kept) == 0 {
		return []gval{{val: self}}
	}
	return append(kept, gval{guard: negateFormula(disj(guards...)), val: self})
}

// lenCases is the exhaustive cases of len(a).
func (env *proofEnv) lenCases(a *LinExpr, depth int) []gval {
	self := appAtom("len", a)
	head, args, ok := env.builtinOf(a)
	if !ok || depth > maxTheoryDepth {
		return []gval{{val: self}}
	}
	switch {
	case head == "array_set" && len(args) == 3:
		var defined []gval
		for _, c := range env.lenCases(args[0], depth+1) {
			defined = append(defined, gval{guardAnd(c.guard, within(args[1], c.val)), c.val})
		}
		return withResidual(defined, self)
	case head == "array_new" && len(args) == 2, head == "array_resize" && len(args) == 3:
		n := args[len(args)-2]
		return withResidual([]gval{{atomF(cloneLin(n), CompGe, linConstant(0)), cloneLin(n)}}, self)
	}
	return []gval{{val: self}}
}

// strLenCases is the exhaustive cases of string_len(s).
func (env *proofEnv) strLenCases(s *LinExpr, depth int) []gval {
	if lit, ok := literalOf(s); ok {
		return []gval{{val: linConstant(int64(len(lit)))}}
	}
	self := appAtom("string_len", s)
	head, args, ok := env.builtinOf(s)
	if !ok || depth > maxTheoryDepth {
		return []gval{{val: self}}
	}
	switch {
	case head == "string_concat" && len(args) == 2:
		var out []gval
		for _, a := range env.strLenCases(args[0], depth+1) {
			for _, b := range env.strLenCases(args[1], depth+1) {
				v := linPlus(a.val, b.val, 1)
				if v == nil {
					return []gval{{val: self}}
				}
				out = append(out, gval{guardAnd(a.guard, b.guard), v})
			}
		}
		if len(out) > maxUnfoldCases {
			return []gval{{val: self}}
		}
		return out
	case head == "string_slice" && len(args) == 3, head == "string_of_bytes" && len(args) == 3:
		src, i, j := args[0], args[1], args[2]
		width := linPlus(j, i, -1)
		if width == nil {
			return []gval{{val: self}}
		}
		lens := env.strLenCases
		if head == "string_of_bytes" {
			lens = env.lenCases
		}
		var defined []gval
		for _, c := range lens(src, depth+1) {
			defined = append(defined, gval{guardAnd(c.guard, slicing(i, j, c.val)), cloneLin(width)})
		}
		return withResidual(defined, self)
	}
	return []gval{{val: self}}
}

// slicing is 0 ≤ i ≤ j ≤ n.
func slicing(i, j, n *LinExpr) *Formula {
	return conj(atomF(cloneLin(i), CompGe, linConstant(0)), atomF(cloneLin(i), CompLe, cloneLin(j)), atomF(cloneLin(j), CompLe, cloneLin(n)))
}

// theoryCases is the exhaustive cases of a builtin application by the
// axioms above; ok is false when none applies (or none changes it).
func (env *proofEnv) theoryCases(key string) ([]gval, bool) {
	cs, ok := env.axiomCases(key)
	if !ok || len(cs) == 1 && cs[0].val.String() == key {
		return nil, false
	}
	return cs, true
}

func (env *proofEnv) axiomCases(key string) ([]gval, bool) {
	head, args, ok := env.builtinApp(key)
	if !ok {
		return nil, false
	}
	self := linAtom(key)
	one := func(v *LinExpr) ([]gval, bool) { return []gval{{val: v}}, true }
	switch {
	case head == "len" && len(args) == 1:
		return env.lenCases(args[0], 0), true
	case head == "string_len" && len(args) == 1:
		return env.strLenCases(args[0], 0), true
	case head == "array_get" && len(args) == 2:
		return env.arrayGetCases(args[0], args[1], self)
	case head == "string_byte" && len(args) == 2:
		return env.stringByteCases(args[0], args[1], self)
	case head == "string_concat" && len(args) == 2:
		a, b := args[0], args[1]
		la, aLit := literalOf(a)
		lb, bLit := literalOf(b)
		switch {
		case aLit && bLit:
			return one(linAtom(stringAtom(la + lb)))
		case aLit && la == "":
			return one(cloneLin(b))
		case bLit && lb == "":
			return one(cloneLin(a))
		}
		if h, inner, ok := env.builtinOf(a); ok && h == "string_concat" && len(inner) == 2 {
			return one(appAtom("string_concat", inner[0], appAtom("string_concat", inner[1], b)))
		}
		if h, inner, ok := env.builtinOf(b); ok && aLit && h == "string_concat" && len(inner) == 2 {
			if l1, ok := literalOf(inner[0]); ok {
				return one(appAtom("string_concat", linAtom(stringAtom(la+l1)), inner[1]))
			}
		}
	case head == "string_slice" && len(args) == 3:
		s, i, j := args[0], args[1], args[2]
		if lit, ok := literalOf(s); ok && isConstLin(i) && isConstLin(j) {
			if 0 <= i.Const && i.Const <= j.Const && j.Const <= int64(len(lit)) {
				return one(linAtom(stringAtom(lit[i.Const:j.Const])))
			}
			return nil, false
		}
		var defined []gval
		for _, c := range env.strLenCases(s, 0) {
			whole := conj(atomF(cloneLin(i), CompEq, linConstant(0)), atomF(cloneLin(j), CompEq, cloneLin(c.val)))
			defined = append(defined, gval{guardAnd(c.guard, whole), cloneLin(s)})
		}
		return withResidual(defined, self), true
	case head == "string_eq" && len(args) == 2:
		la, aLit := literalOf(args[0])
		lb, bLit := literalOf(args[1])
		if aLit && bLit {
			if la == lb {
				return one(linConstant(1))
			}
			return one(linConstant(0))
		}
		same := atomF(cloneLin(args[0]), CompEq, cloneLin(args[1]))
		return []gval{{same, linConstant(1)}, {negateFormula(same), linConstant(0)}}, true
	case head == "string_of_bytes" && len(args) == 3:
		// Known elements i up to j of an array of known length: the
		// literal of their bytes (each modulo 256).
		i, j := args[1], args[2]
		n, known := env.constValue(appAtom("len", args[0]))
		if !isConstLin(i) || !isConstLin(j) || !known || i.Const < 0 || i.Const > j.Const || j.Const > n || j.Const-i.Const > maxLiteralBytes {
			return nil, false
		}
		bytes := make([]byte, 0, j.Const-i.Const)
		for k := i.Const; k < j.Const; k++ {
			v, known := env.constValue(appAtom("array_get", args[0], linConstant(k)))
			if !known {
				return nil, false
			}
			bytes = append(bytes, byte(v))
		}
		return one(linAtom(stringAtom(string(bytes))))
	case head == "char_code" && len(args) == 1:
		return one(cloneLin(args[0]))
	case head == "char_of_code" && len(args) == 1:
		n := args[0]
		scalar := conj(atomF(cloneLin(n), CompGe, linConstant(0)), atomF(cloneLin(n), CompLe, linConstant(0x10FFFF)),
			disj(atomF(cloneLin(n), CompLt, linConstant(0xD800)), atomF(cloneLin(n), CompGt, linConstant(0xDFFF))))
		return withResidual([]gval{{scalar, cloneLin(n)}}, self), true
	}
	return nil, false
}

// arrayGetCases is the read-over-write cases of array_get(a, j).
func (env *proofEnv) arrayGetCases(a, j, self *LinExpr) ([]gval, bool) {
	head, args, ok := env.builtinOf(a)
	if !ok {
		return nil, false
	}
	switch {
	case head == "array_set" && len(args) == 3:
		b, i, x := args[0], args[1], args[2]
		lens := env.lenCases(b, 1)
		inI := anyCase(lens, func(n *LinExpr) *Formula { return within(i, n) })
		inJ := anyCase(lens, func(n *LinExpr) *Formula { return within(j, n) })
		return withResidual([]gval{
			{conj(inI, atomF(cloneLin(j), CompEq, cloneLin(i))), cloneLin(x)},
			{conj(inI, inJ, atomF(cloneLin(j), CompNe, cloneLin(i))), appAtom("array_get", b, j)},
		}, self), true
	case head == "array_new" && len(args) == 2:
		return withResidual([]gval{{within(j, args[0]), cloneLin(args[1])}}, self), true
	case head == "array_resize" && len(args) == 3:
		b, n, x := args[0], args[1], args[2]
		lens := env.lenCases(b, 1)
		below := anyCase(lens, func(m *LinExpr) *Formula { return atomF(cloneLin(j), CompLt, cloneLin(m)) })
		above := anyCase(lens, func(m *LinExpr) *Formula { return atomF(cloneLin(j), CompGe, cloneLin(m)) })
		return withResidual([]gval{
			{conj(within(j, n), below), appAtom("array_get", b, j)},
			{conj(within(j, n), above), cloneLin(x)},
		}, self), true
	}
	return nil, false
}

// stringByteCases is the cases of string_byte(s, k).
func (env *proofEnv) stringByteCases(s, k, self *LinExpr) ([]gval, bool) {
	if lit, ok := literalOf(s); ok {
		if isConstLin(k) && 0 <= k.Const && k.Const < int64(len(lit)) {
			return []gval{{val: linConstant(int64(lit[k.Const]))}}, true
		}
		return nil, false
	}
	head, args, ok := env.builtinOf(s)
	if !ok {
		return nil, false
	}
	var defined []gval
	switch {
	case head == "string_concat" && len(args) == 2:
		a, b := args[0], args[1]
		la, lb := env.strLenCases(a, 1), env.strLenCases(b, 1)
		for _, ca := range la {
			defined = append(defined, gval{guardAnd(ca.guard, within(k, ca.val)), appAtom("string_byte", a, k)})
		}
		for _, ca := range la {
			for _, cb := range lb {
				end, off := linPlus(ca.val, cb.val, 1), linPlus(k, ca.val, -1)
				if end == nil || off == nil {
					return nil, false
				}
				g := conj(atomF(cloneLin(k), CompGe, cloneLin(ca.val)), atomF(cloneLin(k), CompLt, end))
				defined = append(defined, gval{guardAnd(guardAnd(ca.guard, cb.guard), g), appAtom("string_byte", b, off)})
			}
		}
	case head == "string_slice" && len(args) == 3, head == "string_of_bytes" && len(args) == 3:
		src, i, j := args[0], args[1], args[2]
		width, at := linPlus(j, i, -1), linPlus(i, k, 1)
		if width == nil || at == nil {
			return nil, false
		}
		if head == "string_of_bytes" {
			// Each element is taken modulo 256: a byte already. The
			// element is itself read by the array axioms (arrayGetCases),
			// so the byte of a buffer an update built is known.
			elems := []gval{{val: appAtom("array_get", src, at)}}
			if cs, ok := env.arrayGetCases(src, at, appAtom("array_get", src, at)); ok {
				elems = cs
			}
			for _, c := range env.lenCases(src, 1) {
				for _, el := range elems {
					inRange := conj(atomF(cloneLin(el.val), CompGe, linConstant(0)), atomF(cloneLin(el.val), CompLe, linConstant(255)))
					g := guardAnd(guardAnd(c.guard, el.guard), conj(slicing(i, j, c.val), within(k, width), inRange))
					defined = append(defined, gval{g, cloneLin(el.val)})
				}
			}
			break
		}
		val := appAtom("string_byte", src, at)
		for _, c := range env.strLenCases(src, 1) {
			defined = append(defined, gval{guardAnd(c.guard, conj(slicing(i, j, c.val), within(k, width))), cloneLin(val)})
		}
	default:
		return nil, false
	}
	if len(defined) > maxUnfoldCases {
		return nil, false
	}
	return withResidual(defined, self), true
}

// theoryIn is the cases of the builtin application at of goal, the one
// the step names (theoryCandidates proposes it), by its axioms.
func (env *proofEnv) theoryIn(goal *Formula, at string) ([]gval, error) {
	atoms := map[string]bool{}
	formulaAtoms(goal, atoms)
	alts, ok := env.theoryCases(at)
	if !atoms[at] || !ok {
		return nil, fmt.Errorf("core: no axiom of a builtin rewrites %q", at)
	}
	return alts, nil
}

// theoryRewrite rewrites the builtin application at where it occurs:
// each comparison A mentioning it becomes ⋀ (¬guard ∨ A[t := value]) over
// its cases (theoryIn; a quantifier whose range mentions it is split
// whole), which the context of A then simplifies. As the cases are
// exhaustive and their guards do not mention quantified variables, A and
// its replacement are equivalent.
func (env *proofEnv) theoryRewrite(goal *Formula, c *pctx, at string) (*Formula, error) {
	alts, err := env.theoryIn(goal, at)
	if err != nil {
		return nil, err
	}
	f, err := splitAtoms(goal, at, alts)
	if err != nil {
		return nil, err
	}
	return env.contextSimplify(f, c), nil
}

func splitAtoms(f *Formula, key string, alts []gval) (*Formula, error) {
	split := func() (*Formula, error) {
		parts := make([]*Formula, 0, len(alts))
		for _, alt := range alts {
			g, err := substFormula(f, map[string]*LinExpr{key: alt.val})
			if err != nil {
				return nil, err
			}
			if alt.guard != nil {
				g = disj(negateFormula(alt.guard), g)
			}
			parts = append(parts, g)
		}
		return conj(parts...), nil
	}
	switch f.Kind {
	case FormAtom:
		if !mentionsAtom(f, key) {
			return f, nil
		}
		return split()
	case FormAnd, FormOr, FormNot:
		out := &Formula{Kind: f.Kind, Args: make([]*Formula, len(f.Args))}
		for i, a := range f.Args {
			g, err := splitAtoms(a, key, alts)
			if err != nil {
				return nil, err
			}
			out.Args[i] = g
		}
		return out, nil
	case FormForall, FormExists:
		if mentionsAtom(&Formula{Kind: FormAtom, Comp: CompEq, Left: f.Left, Right: f.Right}, key) {
			return split()
		}
		body, err := splitAtoms(f.Args[0], key, alts)
		if err != nil {
			return nil, err
		}
		return &Formula{Kind: f.Kind, Var: f.Var, Left: f.Left, Right: f.Right, Args: []*Formula{body}, Span: f.Span}, nil
	}
	return f, nil
}

// theoryCandidates are the theory rewrites simp tries: one per builtin
// application among atoms an axiom applies to, in key order.
func (env *proofEnv) theoryCandidates(atoms map[string]bool) []*Proof {
	keys := make([]string, 0, len(atoms))
	for k := range atoms {
		if _, ok := env.theoryCases(k); ok {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	out := make([]*Proof, len(keys))
	for i, k := range keys {
		out[i] = &Proof{Kind: PRewrite, Tactic: stepTheory, Goal: k}
	}
	return out
}

// mentionsAtom reports whether the atom key occurs in f.
func mentionsAtom(f *Formula, key string) bool {
	atoms := map[string]bool{}
	formulaAtoms(f, atoms)
	return atoms[key]
}

// builtinFacts are the facts every application of a builtin satisfies
// (canonical texts): array and string lengths are non-negative, a byte
// lies in [0, 255], string_eq is a Bool, a Float ordinal lies in
// [−floatOrdInf, floatOrdNaN], and the quotient $div(a, b) and
// remainder $mod(a, b) of truncating division are bounded (divFacts).
func builtinFacts(head, key string, args []string) []string {
	at := linAtom(key)
	var fs []*Formula
	switch {
	case head == "len" && len(args) == 1, head == "string_len" && len(args) == 1:
		fs = []*Formula{atomF(at, CompGe, linConstant(0))}
	case head == "string_byte" && len(args) == 2:
		fs = []*Formula{atomF(at, CompGe, linConstant(0)), atomF(cloneLin(at), CompLe, linConstant(255))}
	case head == "string_eq" && len(args) == 2:
		fs = []*Formula{atomF(at, CompGe, linConstant(0)), atomF(cloneLin(at), CompLe, linConstant(1))}
	case head == floatOrd && len(args) == 1:
		fs = floatOrdRange(at)
	case (head == "$div" || head == "$mod") && len(args) == 2:
		a, err1 := parseLinText(args[0])
		b, err2 := parseLinText(args[1])
		if err1 != nil || err2 != nil {
			return nil
		}
		if head == "$div" {
			fs, _ = divFacts(a, b, at)
		} else {
			fs, _ = remFacts(a, b, at)
		}
	}
	out := make([]string, 0, len(fs))
	for _, f := range fs {
		if t, err := canonText(f); err == nil {
			out = append(out, t)
		}
	}
	return out
}

// builtinLaw is an axiom the kernel states as a law, which have
// instantiates like a theorem:
//
//	string_ext s t   string_eq(s, t) = 1 ∨ string_len(s) ≠ string_len(t) ∨
//	                 ∃ k ∈ [0, string_len(s) − 1], string_byte(s, k) ≠ string_byte(t, k)
//
// Strings are extensional: a string is its bytes, so strings of one length
// whose bytes agree are equal (in the model every integer encodes one byte
// sequence). The other builtin laws state axioms above for every argument
// at once, the byte reads quantified (so instantiation finds the index a
// proof needs, a skolem constant of string_ext included):
//
//	string_concat_assoc s t u   (s ++ t) ++ u = s ++ (t ++ u)
//	string_concat_bytes s t     string_len(s ++ t) = string_len(s) + string_len(t),
//	                            string_byte(s ++ t, k) = string_byte(s, k) for k ∈ [0, string_len(s) − 1],
//	                            string_byte(s ++ t, string_len(s) + k) = string_byte(t, k) for k ∈ [0, string_len(t) − 1]
//	string_slice_bytes s i j    where 0 ≤ i ≤ j ≤ string_len(s): string_len(string_slice(s, i, j)) = j − i,
//	                            string_byte(string_slice(s, i, j), k) = string_byte(s, i + k) for k ∈ [0, j − i − 1]
//	string_of_bytes_bytes a i j where 0 ≤ i ≤ j ≤ len(a): string_len(string_of_bytes(a, i, j)) = j − i,
//	                            string_byte(string_of_bytes(a, i, j), k) = array_get(a, i + k) for k ∈ [0, j − i − 1]
//	                            where 0 ≤ array_get(a, i + k) ≤ 255
//
// As axioms they hold of the logic's every value, so have states no range
// premise for their arguments. A declaration of the same name takes
// precedence.
func builtinLaw(name string) (*lawSig, bool) {
	b, ok := builtinLaws[name]
	if !ok {
		return nil, false
	}
	stmt, err := decodeFormula(b.stmt)
	if err != nil {
		panic(err)
	}
	params := make([]*Binding, len(b.params))
	for i, p := range b.params {
		ty := con("Int")
		switch p[1] {
		case 'S':
			ty = con("String")
		case 'A':
			ty = &Term{Kind: KCon, Name: "Array", Args: []*Term{con("Int")}}
		}
		params[i] = &Binding{Name: p[:1], Type: ty, Mult: ir.Unrestricted}
	}
	var requires []*Formula
	if b.requires != "" {
		r, err := decodeFormula(b.requires)
		if err != nil {
			panic(err)
		}
		requires = []*Formula{r}
	}
	return &lawSig{params: params, tvars: map[string]bool{}, requires: requires, stmt: stmt, axiom: true}, true
}

// builtinLaws are the builtin laws by name: each parameter is its name
// and its type (S a String, A an Array Int, I an Int), then the premise
// and the statement.
var builtinLaws = map[string]struct {
	params         []string
	requires, stmt string
}{
	"string_ext": {[]string{"sS", "tS"}, "",
		"(string_eq(s,t) = 1 ∨ string_len(s) ≠ string_len(t) ∨ (∃ %0 ∈ [0, -1 + string_len(s)], string_byte(s,%0) ≠ string_byte(t,%0)))"},
	"string_concat_assoc": {[]string{"sS", "tS", "uS"}, "",
		"string_concat(string_concat(s,t),u) = string_concat(s,string_concat(t,u))"},
	"string_concat_bytes": {[]string{"sS", "tS"}, "",
		"(string_len(string_concat(s,t)) = string_len(s) + string_len(t) ∧ (∀ %0 ∈ [0, -1 + string_len(s)], string_byte(string_concat(s,t),%0) = string_byte(s,%0)) ∧ (∀ %0 ∈ [0, -1 + string_len(t)], string_byte(string_concat(s,t),%0 + string_len(s)) = string_byte(t,%0)))"},
	"string_slice_bytes": {[]string{"sS", "iI", "jI"}, "(0 ≤ i ∧ i ≤ j ∧ j ≤ string_len(s))",
		"(string_len(string_slice(s,i,j)) = j - i ∧ (∀ %0 ∈ [0, -1 + j - i], string_byte(string_slice(s,i,j),%0) = string_byte(s,i + %0)))"},
	"string_of_bytes_bytes": {[]string{"aA", "iI", "jI"}, "(0 ≤ i ∧ i ≤ j ∧ j ≤ len(a))",
		"(string_len(string_of_bytes(a,i,j)) = j - i ∧ (∀ %0 ∈ [0, -1 + j - i], (array_get(a,i + %0) < 0 ∨ array_get(a,i + %0) > 255 ∨ string_byte(string_of_bytes(a,i,j),%0) = array_get(a,i + %0))))"},
}

// divFacts state that q is a / b truncated toward zero (choices.md C1),
// through the remainder a − b·q (remFacts). With b a constant they are
// linear (b·q is k·q): for a positive k, 0 ≤ a − k·q ≤ k − 1 when a ≥ 0
// and −(k − 1) ≤ a − k·q ≤ 0 when a ≤ 0. Every reader of division in the
// logic (the kernel, vcgen, the resource and termination bounds) states
// it with these.
func divFacts(a, b, q *LinExpr) ([]*Formula, error) {
	bq, err := mulLin(b, q)
	if err != nil {
		return nil, err
	}
	r, err := linSub(a, bq)
	if err != nil {
		return nil, err
	}
	return remFacts(a, b, r)
}

// remFacts state that r is the remainder of a by b in truncating
// division: where b ≠ 0, |r| < |b|, and r is 0 or has the sign of a.
// Division by zero traps, so b = 0 constrains nothing.
func remFacts(a, b, r *LinExpr) ([]*Formula, error) {
	signed := func(m *LinExpr) []*Formula {
		negM := cloneLin(m)
		if negateLin(negM) != nil {
			return nil
		}
		return []*Formula{
			disj(atomF(cloneLin(a), CompLt, linConstant(0)), conj(atomF(cloneLin(r), CompGe, linConstant(0)), atomF(cloneLin(r), CompLt, cloneLin(m)))),
			disj(atomF(cloneLin(a), CompGt, linConstant(0)), conj(atomF(cloneLin(r), CompLe, linConstant(0)), atomF(cloneLin(r), CompGt, negM))),
		}
	}
	negB := cloneLin(b)
	if err := negateLin(negB); err != nil {
		return nil, err
	}
	if isConstLin(b) {
		switch {
		case b.Const > 0:
			return signed(b), nil
		case b.Const < 0:
			return signed(negB), nil
		}
		return nil, nil
	}
	var out []*Formula
	for _, f := range signed(b) {
		out = append(out, disj(atomF(cloneLin(b), CompLe, linConstant(0)), f))
	}
	for _, f := range signed(negB) {
		out = append(out, disj(atomF(cloneLin(b), CompGe, linConstant(0)), f))
	}
	return out, nil
}

// divValue is a / b (or a % b, rem) in the logic: the value when both are
// constants and the division does not trap, else the atom $div(a, b)
// (a − k·$div(a, k) for the remainder by a constant k, $mod(a, b) by any
// other divisor).
func divValue(a, b *LinExpr, rem bool) (*LinExpr, error) {
	if isConstLin(a) && isConstLin(b) && b.Const != 0 && !(a.Const == math.MinInt64 && b.Const == -1) {
		if rem {
			return linConstant(a.Const % b.Const), nil
		}
		return linConstant(a.Const / b.Const), nil
	}
	q := appAtom("$div", a, b)
	switch {
	case !rem:
		return q, nil
	case isConstLin(b) && b.Const != 0:
		kq, err := mulLin(b, q)
		if err != nil {
			return nil, err
		}
		return linSub(a, kq)
	}
	return appAtom("$mod", a, b), nil
}

// literalFacts are the disequalities of the distinct string literals
// among atoms.
func literalFacts(atoms map[string]bool) []string {
	var lits []string
	for k := range atoms {
		if _, ok := stringAtomValue(k); ok {
			lits = append(lits, k)
		}
	}
	sort.Strings(lits)
	var out []string
	for i, a := range lits {
		for _, b := range lits[i+1:] {
			if t, err := canonText(atomF(linAtom(a), CompNe, linAtom(b))); err == nil {
				out = append(out, t)
			}
		}
	}
	return out
}
