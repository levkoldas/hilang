package codec

import (
	"fmt"
	"strconv"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/domains/laws"
	"hilang/internal/domains/typed"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of a rejected codec or column.
const DiagCode = "domain-codec"

const lib = "std::codec::"

// RoundTrip is the class law of std::codec::Codec.
var RoundTrip = []laws.Law{{Name: "round-trip", Statement: lib + "decompress(I," + lib + "compress(I,$1)) = $1"}}

// storeFns are the functions storing a list as a column, by the codec
// they store under.
var storeFns = map[string]string{lib + "store": "plain", lib + "storeDelta": "delta", lib + "storeRle": "rle"}

// storeOf is the stored-codec function of a codec.
var storeOf = map[string]string{"plain": lib + "store", "delta": lib + "storeDelta", "rle": lib + "storeRle"}

// Column is a constant column of the program: a store call of a constant
// list.
type Column struct {
	Decl   string
	Span   ir.Span
	Codec  string // the codec its store call stores under
	Values []int64
}

// Columns returns the program's constant columns.
func Columns(v *domains.View) ([]Column, error) {
	r := typed.Reader{V: v, Code: DiagCode}
	var out []Column
	for _, fn := range []string{lib + "store", lib + "storeDelta", lib + "storeRle"} {
		for _, c := range typed.Calls(v, fn) {
			args := c.Args()
			if len(args) != 1 {
				continue
			}
			val, ok := v.Eval(args[0])
			if !ok {
				continue // a column computed at run time
			}
			xs, err := r.Ints(val, c.Term.Span, "a stored column")
			if err != nil {
				return nil, err
			}
			out = append(out, Column{Decl: c.Decl.Name, Span: c.Term.Span, Codec: storeFns[fn], Values: xs})
		}
	}
	return out, nil
}

// Instances checks the round-trip law of every Codec instance ("codec-law-
// check").
func Instances(v *domains.View) ([]laws.Instance, error) {
	return laws.Check(v, lib+"Codec", RoundTrip, DiagCode)
}

// listTerm is the CORE term of a constant Int list.
func listTerm(xs []int64, span ir.Span) *core.Term {
	intT := &core.Term{Kind: core.KCon, Name: "Int", Span: span}
	t := &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Nil", Span: span}, intT}}
	for i := len(xs) - 1; i >= 0; i-- {
		x := xs[i]
		lit := &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(x, 10), Value: uint64(x), Type: intT, Span: span}
		t = &core.Term{Kind: core.KApp, Span: span, Args: []*core.Term{{Kind: core.KVar, Name: "std::list::Cons", Span: span}, intT, lit, t}}
	}
	return t
}

func call(fn string, span ir.Span, args ...*core.Term) *core.Term {
	return &core.Term{Kind: core.KApp, Span: span, Args: append([]*core.Term{{Kind: core.KVar, Name: fn, Span: span}}, args...)}
}

// evalInts evaluates a closed term of type List Int.
func evalInts(v *domains.View, t *core.Term, what string) ([]int64, error) {
	val, ok := v.Eval(t)
	if !ok {
		return nil, domains.Diagnostic(DiagCode, t.Span, "%s does not evaluate to a constant", what)
	}
	return typed.Reader{V: v, Code: DiagCode}.Ints(val, t.Span, what)
}

// FuzzInputs are generated columns of varied length, range and runs
// (xorshift), plus the program's own constant columns.
func FuzzInputs(cols []Column, cases int) [][]int64 {
	s := uint64(88172645463325252)
	next := func() uint64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
	var out [][]int64
	for range cases {
		n := int(next() % 24)
		span := int64(1) << (next() % 20)
		vs := make([]int64, n)
		for i := range vs {
			if i > 0 && next()%3 == 0 {
				vs[i] = vs[i-1]
			} else {
				vs[i] = int64(next()%uint64(span)) - span/2
			}
		}
		out = append(out, vs)
	}
	for _, c := range cols {
		out = append(out, c.Values)
	}
	return out
}

// VerifyRoundTrip runs every Codec instance's HILANG encode and decode on the
// inputs ("roundtrip-verify"): decode (encode xs) must be xs. A lossy
// codec is rejected at its instance with the counterexample.
func VerifyRoundTrip(v *domains.View, inputs [][]int64) (map[string]int, error) {
	out := map[string]int{}
	for _, inst := range laws.Instances(v, lib+"Codec") {
		for _, xs := range inputs {
			t := call(inst.Name+".decode", inst.Span, call(inst.Name+".encode", inst.Span, listTerm(xs, inst.Span)))
			got, err := evalInts(v, t, "decode (encode xs) of "+inst.Name)
			if err != nil {
				return nil, err
			}
			if fmt.Sprint(got) != fmt.Sprint(xs) {
				return nil, domains.Diagnostic(DiagCode, inst.Span, "codec %s does not round-trip: %v decodes to %v", inst.Name, xs, got)
			}
		}
		out[inst.Name] = len(inputs)
	}
	return out, nil
}

// VerifyOps evaluates the HILANG column operations on the encoding of each
// constant column under every stored codec and compares them with the
// operation on the values ("compressed-op-verify"): columnSum against the
// sum and columnCountBelow against the count, at bounds around every
// value.
func VerifyOps(v *domains.View, c Column) (int, error) {
	checks := 0
	var sum int64
	for _, x := range c.Values {
		sum += x
	}
	for _, codec := range Stored {
		col := call(storeOf[codec], c.Span, listTerm(c.Values, c.Span))
		got, ok := v.Eval(call(lib+"columnSum", c.Span, col))
		if !ok || got.Int != sum {
			return checks, domains.Diagnostic(DiagCode, c.Span, "the %s column sum is %v, the values sum to %d", codec, got, sum)
		}
		checks++
		for _, b := range probeBounds(c.Values) {
			want := 0
			for _, x := range c.Values {
				if x < b {
					want++
				}
			}
			bound := &core.Term{Kind: core.KLit, Name: "int", Text: strconv.FormatInt(b, 10), Value: uint64(b), Span: c.Span,
				Type: &core.Term{Kind: core.KCon, Name: "Int"}}
			got, ok := v.Eval(call(lib+"columnCountBelow", c.Span, bound, col))
			if !ok || got.Int != int64(want) {
				return checks, domains.Diagnostic(DiagCode, c.Span, "the %s column counts %v values below %d, the values have %d", codec, got, b, want)
			}
			checks++
		}
	}
	return checks, nil
}

// SelectCodecs rewrites the store call of every constant column to the
// stored codec of smallest encoding ("codec-select"). It returns the
// rewritten module and the choice per column.
func SelectCodecs(v *domains.View) (core.ModuleData, []map[string]any, error) {
	var record []map[string]any
	var failure error
	md, _ := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		if name != lib+"store" || len(args) != 1 || failure != nil {
			return t
		}
		val, ok := v.Eval(args[0])
		if !ok {
			return t
		}
		xs, err := typed.Reader{V: v, Code: DiagCode}.Ints(val, t.Span, "a stored column")
		if err != nil {
			failure = err
			return t
		}
		best, sizes, err := Select(xs)
		if err != nil {
			failure = domains.Diagnostic(DiagCode, t.Span, "%v", err)
			return t
		}
		record = append(record, map[string]any{"codec": best, "bytes": sizes})
		if best == "plain" {
			return t
		}
		d := typed.Decl(v.Data, storeOf[best])
		if d == nil {
			failure = domains.Diagnostic(DiagCode, t.Span, "the std::codec the module imports has no %s", storeOf[best])
			return t
		}
		c := *t
		c.Args = append([]*core.Term{domains.FnRef(d, t.Args[0].Span)}, t.Args[1:]...)
		return &c
	})
	return md, record, failure
}

// storedColumn reports whether c is a column built by a store function:
// a call of one, or a parameterless global whose body is one.
func storedColumn(v *domains.View, c *core.Term) bool {
	if c.Kind == core.KVar {
		if d := v.Decl(c.Name); d != nil && len(d.Params) == 0 && d.Body != nil {
			c = d.Body
		}
	}
	name, _ := typed.Applied(c)
	_, ok := storeFns[name]
	return ok
}

// Pushdown rewrites op (values c) of a stored column c to the column
// operation on the encoding, justified by the std::codec laws
// below_*/sum_* over every stored codec: countBelow p (values c) becomes
// columnCountBelow p c ("predicate-pushdown-lower") when outer is
// countBelow, sum (values c) becomes columnSum c ("compressed-store-lower")
// when outer is std::list::sum.
func Pushdown(v *domains.View, outer string) (core.ModuleData, int, error) {
	target := map[string]string{lib + "countBelow": lib + "columnCountBelow", "std::list::sum": lib + "columnSum"}[outer]
	d := typed.Decl(v.Data, target)
	if d == nil {
		return core.ModuleData{}, 0, nil // the module does not use std::codec
	}
	md, n := typed.Rewrite(v.Data, func(t *core.Term) *core.Term {
		name, args := typed.Applied(t)
		if name != outer || len(args) == 0 {
			return t
		}
		inner, cargs := typed.Applied(args[len(args)-1])
		if inner != lib+"values" || len(cargs) != 1 || !storedColumn(v, cargs[0]) {
			return t
		}
		return domains.Call(d, t.Span, append(append([]*core.Term(nil), args[:len(args)-1]...), cargs[0])...)
	})
	return md, n, nil
}
