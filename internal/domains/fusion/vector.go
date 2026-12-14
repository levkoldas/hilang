package fusion

import (
	"fmt"
	"strings"
)

// generateVector writes the loop of a std::vector pipeline: an entry with
// the pipeline's arguments in evaluation order, and a counted loop over
// the source array's indices that runs every stage on element i and
// accumulates it (a fold, or a wrapping sum) or stores it into the one
// result array (in place: the destination is linear). The loop's
// precondition bounds its index by every array it reads, so the accesses
// need no checks and the backend's vectorizer finds the canonical counted
// loop it splits into SIMD lanes; a zip whose array may be short checks
// it before the loop when no earlier stage can trap (its trap is then the
// first either way), and at each element otherwise.
func (p *Pipeline) generateVector(name string) (string, []param) {
	var params []param
	if c := p.consumer; c != nil && c.fn {
		params = append(params, param{"k", "Int -> Int -> Int", p.combine}, param{"z", "Int", p.init})
	}
	for i := len(p.stages) - 1; i >= 0; i-- {
		s := p.stages[i]
		if s.kind.zip {
			params = append(params, param{fmt.Sprintf("s%d", i+1), "Int -> Int -> Int", s.fn},
				param{fmt.Sprintf("o%d", i+1), "Array Int", s.other})
			continue
		}
		params = append(params, param{fmt.Sprintf("s%d", i+1), "Int -> Int", s.fn})
	}
	params = append(params, param{"xs", "Array Int", p.source})
	var decls, fixed, fixedDecls []string
	for _, q := range params {
		decls = append(decls, fmt.Sprintf("(%s : %s)", q.name, q.ty))
		if q.name != "z" {
			fixed = append(fixed, q.name)
			fixedDecls = append(fixedDecls, fmt.Sprintf("(%s : %s)", q.name, q.ty))
		}
	}
	fixed = append(fixed, "n")
	fixedDecls = append(fixedDecls, "(n : Int)")
	requires := []string{"0 ≤ i", "n ≤ len(xs)"}
	var hoisted []string
	for i, s := range p.stages {
		if s.kind.zip && s.hoist {
			o := fmt.Sprintf("o%d", i+1)
			requires = append(requires, "n ≤ len("+o+")")
			hoisted = append(hoisted, o)
		}
	}
	loop := name + "Loop"
	var state, result, init, done, step string
	switch {
	case p.consumer == nil:
		state, result = "(1 d : Array Int)", "Array Int"
		init, done = "(array_new n 0)", "d"
		step = "(array_set d i %s)"
		requires = append(requires, "n ≤ len(d)")
	case p.consumer.kind == "vecSum":
		state, result = "(acc : Int)", "Int"
		init, done = "0", "acc"
		step = "(acc +%% %s)"
	default:
		state, result = "(acc : Int)", "Int"
		init, done = "z", "acc"
		step = "(k acc %s)"
	}
	var body func(i int, v string) string
	body = func(i int, v string) string {
		if i == len(p.stages) {
			return fmt.Sprintf("%s %s "+step+" (i + 1)", loop, strings.Join(fixed, " "), v)
		}
		w := fmt.Sprintf("v%d", i+1)
		f := fmt.Sprintf("s%d %s", i+1, v)
		if p.stages[i].kind.zip {
			f = fmt.Sprintf("s%d (array_get o%d i) %s", i+1, i+1, v)
		}
		return fmt.Sprintf("(let %s = %s in %s)", w, f, body(i+1, w))
	}
	// A short zip array traps where the zip stage would: reading it at
	// its length.
	entry := fmt.Sprintf("%s %s %s 0", loop, strings.Join(fixed, " "), init)
	for i := len(hoisted) - 1; i >= 0; i-- {
		o := hoisted[i]
		trap := fmt.Sprintf("array_get %s (array_len %s)", o, o)
		if p.consumer == nil {
			trap = "array_new (" + trap + ") 0"
		}
		entry = fmt.Sprintf("if array_len %s < n then %s else %s", o, trap, entry)
	}
	var b strings.Builder
	b.WriteString("module fusion::generated where\n")
	fmt.Fprintf(&b, "  total fn %s %s : %s\n    = let n = array_len xs in %s\n\n", name, strings.Join(decls, " "), result, entry)
	fmt.Fprintf(&b, "  total fn %s %s %s (i : Int) : %s\n    requires %s\n    decreases n - i\n    = if n ≤ i then %s else %s\n",
		loop, strings.Join(fixedDecls, " "), state, result, strings.Join(requires, " ∧ "), done, body(0, "(array_get xs i)"))
	return b.String(), params
}
