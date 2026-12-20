package core

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/bv"
)

// The Float sort of the refinement logic. Floats are IEEE-754 binary64
// values; the source logic keeps them apart from the integers (an
// operator never mixes the two sorts, formula.go) and the kernel's logic
// embeds them in its integers:
//
//   - a Float value is the integer of its 64 bits (two's complement), so
//     equal integers are bitwise identical floats and functional
//     congruence over them is sound; a literal is the constant of its
//     bits;
//   - $fadd, $fsub, $fmul, $fdiv and $fneg are the operations (round to
//     nearest, ties to even): uninterpreted functions of the bits, except
//     that on literal operands with a non-NaN result they evaluate to the
//     result's bits — a NaN's bits are not determined (its payload and
//     sign depend on the target), so a NaN result stays an application,
//     known only to be a NaN;
//   - $ford(x) is the ordinal of x: the magnitude bits of a positive
//     value, their negation for a negative one, so −0 and +0 are 0 and the
//     ordinals of the non-NaN values run from −floatOrdInf (−∞) to
//     floatOrdInf (+∞) in their numeric order, every integer between them
//     the ordinal of one value; every NaN has floatOrdNaN. The ordinal of
//     a literal, or of an operation on literals, evaluates.
//
// A comparison of Floats is a comparison of ordinals that holds exactly
// when its IEEE-754 comparison does (floatCompare): NaN is unordered (every
// comparison with it is false but ≠), and −0 = +0. Nothing else is assumed
// of a Float variable: the ordinals are integers in
// [−floatOrdInf, floatOrdNaN] (floatOrdRange), which makes the comparisons
// a partial order on the non-NaN values with x = x exactly when x is not a
// NaN; algebraic laws (x + 0.0 = x, associativity) and the monotonicity of
// rounding are not facts of the logic. The kernel evaluates literals
// itself, by the same binary64 operations the backend folds constants
// with (bv.EvalOp), wherever it builds or reads an application
// (floatApp).

const (
	floatOrdInf = 0x7FF0000000000000 // the ordinal of +∞; −∞ is its negation
	floatOrdNaN = floatOrdInf + 1    // the ordinal of every NaN

	floatOrd = "$ford"
	floatNeg = "$fneg"
)

// floatBinary maps the logic's binary Float operations to the bv
// operations that evaluate them.
var floatBinary = map[string]string{"$fadd": "fadd", "$fsub": "fsub", "$fmul": "fmul", "$fdiv": "fdiv"}

// floatPrimHead maps the Float primitives of CORE to the logic's
// operations.
var floatPrimHead = map[string]string{"fadd": "$fadd", "fsub": "$fsub", "fmul": "$fmul", "fdiv": "$fdiv", "fneg": floatNeg}

// floatPrimComp maps the Float comparison primitives of CORE (builtins.go
// FloatPrim) to comparisons.
var floatPrimComp = map[string]CompOp{"feq": CompEq, "fne": CompNe, "flt": CompLt, "fle": CompLe, "fgt": CompGt, "fge": CompGe}

// isFloatHead reports whether head is an operation of the Float sort.
func isFloatHead(head string) bool {
	_, ok := floatBinary[head]
	return ok || head == floatOrd || head == floatNeg
}

// floatArity is the number of operands of a Float operation.
func floatArity(head string) int {
	if head == floatNeg || head == floatOrd {
		return 1
	}
	return 2
}

// floatLiteral is the bits of a Float literal, read as the backend reads
// it; a literal beyond the range of binary64 is an error.
func floatLiteral(text string) (int64, error) {
	f, err := strconv.ParseFloat(strings.ReplaceAll(text, "_", ""), 64)
	if err != nil {
		return 0, fmt.Errorf("core: float literal %q is not a binary64 value", text)
	}
	return int64(math.Float64bits(f)), nil
}

// floatOrdinal is the ordinal of the float with the given bits.
func floatOrdinal(bits uint64) int64 {
	if math.IsNaN(math.Float64frombits(bits)) {
		return floatOrdNaN
	}
	mag := int64(bits &^ (1 << 63))
	if bits>>63 != 0 {
		return -mag
	}
	return mag
}

// floatEval is the value of a Float term built from literals: its bits,
// or nan for a NaN, whose bits the logic leaves open. ok is false for a
// term with a variable or another application in it.
func floatEval(l *LinExpr) (bits uint64, nan, ok bool) {
	if isConstLin(l) {
		bits = uint64(l.Const)
		return bits, math.IsNaN(math.Float64frombits(bits)), true
	}
	key, single := singleAtom(l)
	if !single || !strings.HasPrefix(key, "$f") {
		return 0, false, false
	}
	head, texts, isApp := splitApp(key)
	op, binary := floatBinary[head]
	if !isApp || !(binary || head == floatNeg) || len(texts) != floatArity(head) {
		return 0, false, false
	}
	var args [2]uint64
	anyNaN := false
	for i, t := range texts {
		a, err := parseLinText(t)
		if err != nil {
			return 0, false, false
		}
		b, n, known := floatEval(a)
		if !known {
			return 0, false, false
		}
		args[i], anyNaN = b, anyNaN || n
	}
	if anyNaN {
		return 0, true, true // every operation on a NaN is a NaN
	}
	if head == floatNeg {
		return args[0] ^ 1<<63, false, true
	}
	r, defined := bv.EvalOp(op, args[0], args[1])
	if !defined {
		return 0, true, true // bv.EvalOp leaves exactly the NaN results undefined
	}
	return r, false, true
}

// floatApp is the application of a Float operation to args: evaluated
// where the operands are literals (see floatEval), else the atom.
func floatApp(head string, args ...*LinExpr) *LinExpr {
	if head == floatOrd && len(args) == 1 {
		if bits, nan, ok := floatEval(args[0]); ok {
			if nan {
				return linConstant(floatOrdNaN)
			}
			return linConstant(floatOrdinal(bits))
		}
		return linAtom(appKey(head, args))
	}
	app := linAtom(appKey(head, args))
	if bits, nan, ok := floatEval(app); ok && !nan {
		return linConstant(int64(bits))
	}
	return app
}

// floatCompare is the IEEE-754 comparison a op b of Floats as a formula
// over their ordinals (o):
//
//	a < b   o(a) < o(b) ∧ o(b) ≤ floatOrdInf
//	a ≤ b   o(a) ≤ o(b) ∧ o(b) ≤ floatOrdInf
//	a = b   o(a) = o(b) ∧ o(a) ≤ floatOrdInf
//	a ≠ b   ¬(a = b)
//
// (> and ≥ exchange the sides). The bound excludes NaN, whose ordinal
// exceeds every other; on the ordinals of floats each formula holds
// exactly when the comparison does. Parts the literals decide are folded.
func floatCompare(a *LinExpr, op CompOp, b *LinExpr) *Formula {
	switch op {
	case CompGt:
		a, b, op = b, a, CompLt
	case CompGe:
		a, b, op = b, a, CompLe
	}
	oa, ob := floatApp(floatOrd, a), floatApp(floatOrd, b)
	inf := linConstant(floatOrdInf)
	var out *Formula
	switch op {
	case CompLt, CompLe:
		out = foldedConj(atomF(oa, op, ob), atomF(cloneLin(ob), CompLe, inf))
	default:
		out = foldedConj(atomF(oa, CompEq, ob), atomF(cloneLin(oa), CompLe, inf))
		if op == CompNe {
			out = negateFormula(out)
		}
	}
	return out
}

// foldedConj is the conjunction of atoms, those without atoms decided.
func foldedConj(fs ...*Formula) *Formula {
	parts := make([]*Formula, 0, len(fs))
	for _, f := range fs {
		if v, known := formulaValue(f); known {
			if !v {
				return &Formula{Kind: FormFalse}
			}
			continue
		}
		parts = append(parts, f)
	}
	return conj(parts...)
}

// floatOrdRange states that an ordinal lies in [−floatOrdInf, floatOrdNaN].
func floatOrdRange(ord *LinExpr) []*Formula {
	return []*Formula{atomF(linConstant(-floatOrdInf), CompLe, cloneLin(ord)), atomF(cloneLin(ord), CompLe, linConstant(floatOrdNaN))}
}

// floatFacts are the ranges of the ordinals among the ground atoms of fs.
func floatFacts(fs []*Formula) []*Formula {
	atoms := map[string]bool{}
	for _, f := range fs {
		formulaAtoms(f, atoms)
	}
	keys := make([]string, 0, len(atoms))
	for k := range atoms {
		if strings.HasPrefix(k, floatOrd+"(") && len(monomialFactors(k)) == 1 {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	var out []*Formula
	for _, k := range keys {
		out = append(out, floatOrdRange(linAtom(k))...)
	}
	return out
}
