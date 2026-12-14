// Package debuginfo implements the optimized-code debugging passes of
// §26.4: propagation of source locations through optimization steps,
// verification of the final line table and of optimized-away variable
// certificates, ghost-state emission for DAP, and an empirical stepping
// quality metric in the spirit of DExTer (Kendrick et al.). A function
// records its optimization with the operations of std::debuginfo's Debug
// effect.
package debuginfo

import (
	"fmt"
	"sort"
	"strings"

	"hilang/internal/domains"
	"hilang/internal/domains/spec"
	"hilang/internal/ir"
)

// DiagCode is the diagnostic code of the debuginfo passes.
const DiagCode = "domain-debuginfo"

// Op is one recorded operation: its names (S), the instructions a merge
// combines or a recovery reads (L), and its span.
type Op struct {
	Kind string
	S    []string
	L    []string
	Span ir.Span
}

type Program struct {
	Decl string
	Ops  []Op
}

func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range v.Traces {
		g := Program{Decl: t.Decl}
		r := &spec.Reader{View: v, Code: DiagCode, Decl: t.Decl}
		for _, ev := range t.Events {
			if ev.Effect != "Debug" {
				continue
			}
			op := Op{Kind: ev.Op, Span: ev.Span}
			for _, a := range ev.Values {
				switch {
				case a.Kind == domains.VStr:
					op.S = append(op.S, a.Str)
				case a.Kind == domains.VCtor && strings.HasSuffix(a.Name, "SourceLoc.mk"):
					op.S = append(op.S, fmt.Sprintf("%s:%d", r.Str(r.Field(a, "file")), r.Int(r.Field(a, "line"))))
				case a.Kind == domains.VCtor:
					op.L = r.Strings(a)
				case a.Kind == domains.VGlobal:
					d := r.Global(a)
					var ps []string
					for _, p := range d.Params {
						ps = append(ps, p.Name)
					}
					op.S = append(op.S, d.Name+"("+strings.Join(ps, ", ")+")")
				default:
					r.Fail(ev.Span, "%s takes names, locations, lists and functions, not %s", ev.Op, a)
				}
			}
			g.Ops = append(g.Ops, op)
		}
		if err := r.Err(); err != nil {
			return nil, err
		}
		if len(g.Ops) > 0 {
			out = append(out, g)
		}
	}
	return out, nil
}

func (g Program) fail(op Op, format string, args ...any) error {
	return domains.Diagnostic(DiagCode, op.Span, "%s: %s", g.Decl, fmt.Sprintf(format, args...))
}

// Line 0 marks compiler-generated code (DWARF convention): a merged
// instruction whose sources have different lines gets line 0 rather than
// a misleading one.
const generated = "<generated>:0"

// Refine propagates locations through every transformation ("debug-
// refine"): merges keep a location only when all sources agree, moved
// instructions keep theirs (stepping order is checked separately), erased
// instructions lose theirs.
func (g Program) Refine() (map[string]string, error) {
	locs := map[string]string{}
	for _, op := range g.Ops {
		switch op.Kind {
		case "loc":
			if len(op.S) < 2 {
				return nil, g.fail(op, "malformed loc operation")
			}
			locs[op.S[0]] = op.S[1]
		case "merge":
			if len(op.S) < 2 {
				return nil, g.fail(op, "malformed merge operation")
			}
			var srcs []string
			for _, x := range op.L {
				l, ok := locs[x]
				if !ok {
					return nil, g.fail(op, "%s merges unknown instruction %s", op.S[0], x)
				}
				srcs = append(srcs, l)
				delete(locs, x)
			}
			loc := generated
			if len(srcs) > 0 {
				loc = srcs[0]
				for _, s := range srcs[1:] {
					if s != srcs[0] {
						loc = generated
					}
				}
			}
			locs[op.S[1]] = loc
		case "move":
			if len(op.S) < 2 {
				return nil, g.fail(op, "malformed move operation")
			}
			if _, ok := locs[op.S[1]]; !ok {
				return nil, g.fail(op, "%s moves unknown %s", op.S[0], op.S[1])
			}
		case "erase":
			if len(op.S) < 2 {
				return nil, g.fail(op, "malformed erase operation")
			}
			if _, ok := locs[op.S[1]]; !ok {
				return nil, g.fail(op, "%s erases unknown %s", op.S[0], op.S[1])
			}
			delete(locs, op.S[1])
		}
	}
	return locs, nil
}

// Verify validates the final mapping ("debug-verify"): every instruction
// in the binary has a location (possibly line 0), no erased instruction
// appears, and every optimized-away variable has a location expression
// over surviving instructions or constants.
func (g Program) Verify() (int, error) {
	locs, err := g.Refine()
	if err != nil {
		return 0, err
	}
	n := 0
	for _, op := range g.Ops {
		switch op.Kind {
		case "final":
			if len(op.S) < 1 {
				return 0, g.fail(op, "malformed final operation")
			}
			if _, ok := locs[op.S[0]]; !ok {
				return 0, g.fail(op, "binary instruction %s has no source location", op.S[0])
			}
			n++
		case "optout":
			if len(op.S) < 1 {
				return 0, g.fail(op, "malformed optout operation")
			}
			for _, x := range op.L {
				if _, ok := locs[x]; !ok {
					return 0, g.fail(op, "%s is recovered from %s, which did not survive", op.S[0], x)
				}
			}
		}
	}
	return n, nil
}

// Ghosts emits ghost variables as DAP variables ("ghost-state-emit"):
// name, value expression, and the "ghost" presentation hint so debuggers
// show them read-only.
func (g Program) Ghosts() []map[string]string {
	var out []map[string]string
	for _, op := range g.Ops {
		if op.Kind == "ghost" && len(op.S) >= 2 {
			out = append(out, map[string]string{"name": op.S[0], "evaluateName": op.S[1], "presentationHint": "ghost,readOnly"})
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i]["name"] < out[j]["name"] })
	return out
}

// Quality measures stepping quality ("optimized-debug-check"): the line
// sequence a debugger shows (locations of stepped instructions, line-0
// and repeats collapsed) is compared with the expected source steps; the
// score is the longest common subsequence over the expected length (DExTer
// style), and backward jumps not in the expectation are counted.
func (g Program) Quality() (int, int, error) {
	locs, err := g.Refine()
	if err != nil {
		return 0, 0, err
	}
	var shown, want []string
	for _, op := range g.Ops {
		switch op.Kind {
		case "step":
			if len(op.S) < 1 {
				return 0, 0, g.fail(op, "malformed step operation")
			}
			l, ok := locs[op.S[0]]
			if !ok {
				return 0, 0, g.fail(op, "stepped instruction %s has no location", op.S[0])
			}
			if l != generated && (len(shown) == 0 || shown[len(shown)-1] != l) {
				shown = append(shown, l)
			}
		case "expect":
			if len(op.S) < 1 {
				return 0, 0, g.fail(op, "malformed expect operation")
			}
			want = append(want, op.S[0])
		}
	}
	if len(want) == 0 {
		return 1000, 0, nil
	}
	dp := make([][]int, len(shown)+1)
	for i := range dp {
		dp[i] = make([]int, len(want)+1)
	}
	for i := 1; i <= len(shown); i++ {
		for j := 1; j <= len(want); j++ {
			if shown[i-1] == want[j-1] {
				dp[i][j] = dp[i-1][j-1] + 1
			} else {
				dp[i][j] = max(dp[i-1][j], dp[i][j-1])
			}
		}
	}
	score := dp[len(shown)][len(want)] * 1000 / len(want)
	pos := map[string]int{}
	for i, w := range want {
		if _, ok := pos[w]; !ok {
			pos[w] = i
		}
	}
	back := 0
	for i := 1; i < len(shown); i++ {
		a, okA := pos[shown[i-1]]
		b, okB := pos[shown[i]]
		if okA && okB && b < a {
			back++
		}
	}
	return score, back, nil
}
