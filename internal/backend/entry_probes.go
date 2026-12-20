package backend

import (
	"math"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/core"
)

// entryArgvProbes are the command lines (after the program name) on which
// validation runs an entry wrapper of shape against the version it is
// checked against, so the argument handling of choices.md C18 — parsing,
// the argument exit, overflow, the refinement checks — is exercised and
// not only the empty command line. For Int and Nat arguments they are:
// none; every argument 0, 1, −1, 5, either word bound, a magnitude past
// either bound, and "-0"; each argument in turn malformed ("", "-", "x",
// "1x", "+1", "--1", " 1"); one argument too few and one too many (a
// malformed extra, which the entry ignores); and,
// for each refinement atom on one argument, the atom's boundary value and
// its neighbours. An entry taking the arguments as an Array String or
// List String gets none, one, several and empty arguments.
func entryArgvProbes(shape EntryShape) [][]string {
	if shape.Args != "" {
		return [][]string{{}, {"1"}, {"x", "-2", "3"}, {"", " "}}
	}
	n := len(shape.Ints)
	if n == 0 {
		return nil
	}
	fill := func(v string) []string {
		out := make([]string, n)
		for i := range out {
			out[i] = v
		}
		return out
	}
	probes := [][]string{{}}
	for _, v := range []string{"0", "1", "-1", "5", "9223372036854775807", "-9223372036854775808", "9223372036854775808", "-9223372036854775809", "-0"} {
		probes = append(probes, fill(v))
	}
	for i := range n {
		for _, bad := range []string{"", "-", "x", "1x", "+1", "--1", " 1"} {
			p := fill("1")
			p[i] = bad
			probes = append(probes, p)
		}
	}
	probes = append(probes, fill("1")[:n-1], append(fill("1"), "x"))
	var atoms func(f *entryFormula)
	atoms = func(f *entryFormula) {
		switch f.kind {
		case core.FormNot, core.FormAnd, core.FormOr:
			for _, a := range f.args {
				atoms(a)
			}
		case core.FormAtom:
			if len(f.terms) != 1 || f.terms[0].c == 0 {
				return
			}
			k := int64(f.k[0])
			if f.k[1] != uint64(k>>63) || k == math.MinInt64 {
				return // −k is not a word
			}
			t := f.terms[0]
			x := -k / t.c // c·x + k = 0, rounded toward zero: |x| ≤ MaxInt64
			for d := int64(-1); d <= 1; d++ {
				if d == 1 && x == math.MaxInt64 {
					continue
				}
				p := fill("1")
				p[t.arg] = strconv.FormatInt(x+d, 10)
				probes = append(probes, p)
			}
		}
	}
	for _, f := range shape.Checks {
		atoms(f)
	}
	seen := make(map[string]bool, len(probes))
	return slices.DeleteFunc(probes, func(p []string) bool {
		key := strings.Join(p, "\x00") + "\x01" + strconv.Itoa(len(p))
		if seen[key] {
			return true
		}
		seen[key] = true
		return false
	})
}
