package core

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"

	"hilang/internal/ir"
)

// The CORE mid-end (§4.4): fact-driven rewrites run after the kernel has
// admitted the module and before code generation.
//
//   - bce: array accesses whose bounds follow from the facts at the access
//     (path conditions, lengths of arrays bound by let, a specialized
//     function's precondition) use the unchecked primitives.
//   - inplace-update: array_set on a linear array, or on a freshly built
//     array no one else can see, updates in place (FP², Lorenzen et al.,
//     ICFP 2023: a uniquely owned input may be reused).
//   - proof-rewrite: calls matching the left side of a proved law over
//     data (an @[law] theorem such as std::list::map_fusion) are rewritten
//     to its right side; an array read already bound by an enclosing let
//     is reused (arrays are values, so the equality is definitional), and
//     casts to the term's own type are erased.
//   - smt-peephole: conditions and comparisons decided by the facts are
//     replaced by the taken branch or the boolean, each by a replayed
//     arithmetic certificate. A checked `+ - *` whose result the facts
//     prove in [−2^63, 2^63) becomes its wrapping form `+% -% *%`, and a
//     `/` or `%` whose divisor is proved nonzero (and not −1 for a minimum
//     dividend) becomes div%unchecked / mod%unchecked (choices.md C1):
//     neither traps, so no check is emitted.
//   - lifetime-place: a linear array read by its single use is released
//     right after the read (array_get%last).
//   - effect-fuse: for an effect marked @[state] (operations get and put
//     obeying the state laws get after put = the put value, put after put
//     = the later put), a get whose value is known from a dominating put
//     in the same straight-line let chain becomes that value, and a put
//     overwritten by a later put with no get or call between is dropped,
//     leaving one write.
//   - cap-strip: capability parameters a function never reads carry no
//     runtime value; they are removed from its parameters and every call
//     before code generation.
//   - contract-specialize / pre-minversion: a function with a `requires`
//     precondition gets a clone optimized under it; calls that prove the
//     precondition call the clone, others guard it with the precondition
//     (multi-versioning) when the clone is cheaper.
//
// Facts come only from the program text the kernel checked: a branch's
// condition holds inside it, `let a = array_new n x` gives len(a) = n, and a
// precondition is assumed only inside a clone reached through a proof or
// a guard.

// MidendReport counts the rewrites.
type MidendReport struct {
	BoundsChecksEliminated int
	InPlaceUpdates         int
	ValuesReused           int
	CastsErased            int
	BranchesDecided        int
	Specialized            int
	Versioned              int
	ArraysReleased         int
	CapsStripped           int
	ArithChecksEliminated  int
	StateOpsFused          int
	FencesElided           int
	LawsApplied            int
}

// MidendPasses are the CORE mid-end passes in document order; Midend runs
// them in this order and PassInput.Run runs each one alone.
var MidendPasses = []string{
	"proof-rewrite", "bce", "contract-specialize", "pre-minversion",
	"smt-peephole", "effect-fuse", "atom-linearize", "inplace-update",
	"lifetime-place", "cap-strip",
}

// Midend runs every CORE mid-end pass in document order: what the pass
// registry runs when all of them are selected.
func Midend(md ModuleData) (ModuleData, MidendReport, error) {
	var rep MidendReport
	for _, name := range MidendPasses {
		md = midendPass(name, md, &rep)
	}
	return md, rep, nil
}

// isMidendPass reports whether name is one of MidendPasses.
func isMidendPass(name string) bool {
	for _, n := range MidendPasses {
		if n == name {
			return true
		}
	}
	return false
}

// midendPass runs one CORE mid-end pass, adding its rewrites to rep.
func midendPass(name string, md ModuleData, rep *MidendReport) ModuleData {
	out := md
	switch name {
	case "effect-fuse":
		out.Decls = slices.Clone(md.Decls)
		n := fuseStateEffects(&out)
		rep.StateOpsFused += n
		if n == 0 {
			return md
		}
		return out
	case "cap-strip":
		out.Decls = slices.Clone(md.Decls)
		// A capability only forwarded to a callee that drops it becomes
		// unread in turn: strip to a fixpoint.
		for n := stripCapabilities(&out, true); n > 0; n = stripCapabilities(&out, true) {
			rep.CapsStripped += n
		}
		return out
	case "contract-specialize":
		out.Decls = slices.Clone(md.Decls)
		return specializeContracts(out, rep)
	}
	if name == "proof-rewrite" {
		md = rewriteWithLaws(md, rep)
		out = md
	}
	o := &optimizer{rep: rep, enabled: name}
	if name == "pre-minversion" {
		o.fns = functionDecls(md)
		o.clones = existingClones(o.fns)
	}
	copied := false
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		if body := o.rewriteBody(d, nil); body != d.Body {
			if !copied {
				out.Decls = slices.Clone(md.Decls)
				copied = true
			}
			out.Decls[i].Body = body
		}
	}
	return out
}

// specCloneSuffix names a function's clone optimized under its
// precondition.
const specCloneSuffix = "%spec"

func functionDecls(md ModuleData) map[string]*Decl {
	fns := map[string]*Decl{}
	for i := range md.Decls {
		if md.Decls[i].Kind == "fn" && md.Decls[i].Body != nil {
			fns[md.Decls[i].Name] = &md.Decls[i]
		}
	}
	return fns
}

// existingClones maps each function to its specialized clone in md.
func existingClones(fns map[string]*Decl) map[string]*Decl {
	clones := map[string]*Decl{}
	for name, d := range fns {
		if base, ok := strings.CutSuffix(name, specCloneSuffix); ok && fns[base] != nil {
			clones[base] = d
		}
	}
	return clones
}

// specializeContracts is contract-specialize: a function with a precondition gets a
// clone optimized with every rewrite under that precondition, kept only
// when it removes work, and calls that prove the precondition call it.
func specializeContracts(out ModuleData, rep *MidendReport) ModuleData {
	fns := functionDecls(out)
	clones := map[string]*Decl{}
	names := make([]string, 0, len(fns))
	for name := range fns {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		d := fns[name]
		pre := preconditions(d)
		if len(pre) == 0 || strings.HasSuffix(name, specCloneSuffix) || fns[name+specCloneSuffix] != nil {
			continue
		}
		var gain MidendReport
		clone := *d
		clone.Name = d.Name + specCloneSuffix
		o := &optimizer{fns: fns, rep: &gain}
		clone.Body = o.rewriteBody(d, pre)
		gainScore := func(r MidendReport) int {
			return r.BoundsChecksEliminated + r.BranchesDecided + r.ArithChecksEliminated + r.InPlaceUpdates
		}
		if gainScore(gain) == 0 {
			continue
		}
		baseline := MidendReport{}
		ob := &optimizer{fns: fns, rep: &baseline}
		ob.rewriteBody(d, nil)
		if gainScore(gain) <= gainScore(baseline) {
			continue
		}
		clones[d.Name] = &clone
		rep.Specialized++
	}
	o := &optimizer{fns: fns, clones: clones, rep: rep, enabled: "contract-specialize"}
	for i := range out.Decls {
		d := &out.Decls[i]
		if d.Kind != "fn" || d.Body == nil {
			continue
		}
		d.Body = o.rewriteBody(d, nil)
	}
	cloneNames := make([]string, 0, len(clones))
	for name := range clones {
		cloneNames = append(cloneNames, name)
	}
	sort.Strings(cloneNames)
	for _, name := range cloneNames {
		c := *clones[name]
		oc := &optimizer{fns: fns, clones: clones, rep: &MidendReport{}}
		c.Body = oc.rewriteBody(fns[name], preconditions(fns[name]))
		out.Decls = append(out.Decls, c)
	}
	return out
}

// EraseCapabilities returns md without capability parameters and the
// arguments that pass them: the part of the cap-strip pass native code
// generation needs whether or not the mid-end ran, since a capability has
// no runtime value.
func EraseCapabilities(md ModuleData) ModuleData {
	out := md
	out.Decls = slices.Clone(md.Decls)
	stripCapabilities(&out, false)
	return out
}

// stripCapabilities removes capability parameters and the corresponding
// call arguments. A capability has no
// runtime value: no code can construct or inspect one, so it can only be
// passed on, to a function (whose parameter is stripped too, in its own
// module when it is imported); a builtin it authorizes checks that the
// caller holds it (checkCapabilities).
//
// types also strips the builtins' erased type arguments (the cap-strip
// pass; EraseCapabilities leaves them). A function's own type parameters
// stay: monomorphization (Monomorphize) specializes on them and on the
// instance arguments, and a projection's instance follows its class's
// type parameters, so stripping them first would leave an instance
// projection with no instance.
func stripCapabilities(md *ModuleData, types bool) int {
	strip := map[string]map[int]bool{}
	capVars := make([]map[string]bool, len(md.Decls))
	count := 0
	for i := range md.Decls {
		d := &md.Decls[i]
		if (d.Kind != "fn" && d.Kind != "research") || d.Body == nil {
			continue
		}
		var kept []*Binding
		for j, p := range d.Params {
			if p.Type != nil && p.Type.Kind == KCap {
				if capVars[i] == nil {
					capVars[i] = map[string]bool{}
				}
				capVars[i][p.Name] = true
				if kept == nil {
					kept = make([]*Binding, j, len(d.Params)-1)
					copy(kept, d.Params[:j])
				}
				if strip[d.Name] == nil {
					strip[d.Name] = map[int]bool{}
				}
				strip[d.Name][j] = true
				count++
				continue
			}
			if kept != nil {
				kept = append(kept, p)
			}
		}
		if kept != nil {
			d.Params = kept
		}
	}
	// Apply signature edits and remove implicit builtin arguments in the
	// same traversal: a call of one of md's functions drops the arguments
	// of its stripped parameters; a call of an imported function drops
	// the enclosing function's capabilities (caps). Reuse branches that
	// contain no edited calls.
	local := map[string]bool{}
	for i := range md.Decls {
		local[md.Decls[i].Name] = true
		for _, c := range md.Decls[i].Ctors {
			local[c.Name] = true
		}
	}
	var caps map[string]bool
	var rewrite func(t *Term, bound map[string]bool) *Term
	withBound := func(bound map[string]bool, names ...string) map[string]bool {
		next := make(map[string]bool, len(bound)+len(names))
		for k, v := range bound {
			next[k] = v
		}
		for _, n := range names {
			if n != "" && n != "_" {
				next[n] = true
			}
		}
		return next
	}
	rewrite = func(t *Term, bound map[string]bool) *Term {
		if t == nil {
			return nil
		}
		var drop map[int]bool
		implicit := 0
		imported := false
		if t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar {
			name := t.Args[0].Name
			drop = strip[name]
			// Only an unqualified/imported global not bound as a local parameter
			// or variable is treated as an imported function call.
			imported = drop == nil && len(caps) > 0 && !local[name] && !bound[name] && !IsBuiltin(name)
			if types && len(t.Args) > 1 && !builtinStripped(name, len(t.Args)-1) {
				ty, _ := builtinType(name)
				for ty != nil && ty.Kind == KPi && len(ty.Binds) > 0 && ty.Binds[0].Implicit {
					implicit++
					ty = ty.Args[0]
				}
				if implicit != 0 {
					drop = nil // the builtin's signature takes precedence
				}
			}
		}
		var args []*Term
		for i, a := range t.Args {
			if i > 0 && (i <= implicit || drop[i-1] || imported && a.Kind == KVar && caps[a.Name]) {
				if args == nil {
					args = make([]*Term, i, len(t.Args)-1)
					copy(args, t.Args[:i])
				}
				continue
			}
			childBound := bound
			if t.Kind == KLet && i == 1 && len(t.Binds) > 0 {
				childBound = withBound(bound, t.Binds[0].Name)
			} else if t.Kind == KLam && len(t.Binds) > 0 {
				names := make([]string, 0, len(t.Binds))
				for _, b := range t.Binds {
					names = append(names, b.Name)
				}
				childBound = withBound(bound, names...)
			}
			next := rewrite(a, childBound)
			if args == nil && next != a {
				args = make([]*Term, i, len(t.Args))
				copy(args, t.Args[:i])
			}
			if args != nil {
				args = append(args, next)
			}
		}
		var cases []*Case
		for i, cs := range t.Cases {
			patBound := bound
			if pnames := patternNames(cs.Pattern); len(pnames) > 0 {
				names := make([]string, 0, len(pnames))
				for n := range pnames {
					names = append(names, n)
				}
				patBound = withBound(bound, names...)
			}
			if body := rewrite(cs.Body, patBound); body != cs.Body {
				if cases == nil {
					cases = slices.Clone(t.Cases)
				}
				nc := *cs
				nc.Body = body
				cases[i] = &nc
			}
		}
		if args == nil && cases == nil {
			return t
		}
		c := *t
		if args != nil {
			c.Args = args
		}
		if cases != nil {
			c.Cases = cases
		}
		return &c
	}
	for i := range md.Decls {
		caps = capVars[i]
		bound := make(map[string]bool, len(md.Decls[i].Params))
		for _, p := range md.Decls[i].Params {
			if p != nil && p.Name != "" && p.Name != "_" {
				bound[p.Name] = true
			}
		}
		md.Decls[i].Body = rewrite(md.Decls[i].Body, bound)
	}
	return count
}

func preconditions(d *Decl) []*Formula {
	var out []*Formula
	for _, c := range d.Contracts {
		if c.Kind == "requires" && c.Formula != nil {
			out = append(out, c.Formula)
		}
	}
	return out
}

// optimizer performs the term rewrites of the pass named enabled, or of
// every pass when enabled is empty (clone bodies are optimized with all of
// them under the precondition).
type optimizer struct {
	fns      map[string]*Decl
	clones   map[string]*Decl
	rep      *MidendReport
	enabled  string
	facts    []string // active facts in depth-first traversal order
	factBase int      // closures cannot see facts below this mark
	ints     map[string]bool
	// uses counts each name's occurrences in the body being rewritten: a
	// linear array read where it occurs once is its last use.
	uses map[string]int
}

// countUses computes the maximum dynamic occurrences along any control-flow
// path of each free variable of t, respecting shadowing in let/lam/match.
func countUses(t *Term, uses map[string]int) {
	if t == nil {
		return
	}
	switch t.Kind {
	case KVar:
		uses[t.Name]++
	case KIf:
		if len(t.Args) == 3 {
			countUses(t.Args[0], uses)
			thenU, elseU := map[string]int{}, map[string]int{}
			countUses(t.Args[1], thenU)
			countUses(t.Args[2], elseU)
			mergeMaxUses(uses, thenU, elseU)
			return
		}
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) == 1 {
			countUses(t.Args[0], uses)
			bodyU := map[string]int{}
			countUses(t.Args[1], bodyU)
			delete(bodyU, t.Binds[0].Name)
			for k, n := range bodyU {
				uses[k] += n
			}
			return
		}
	case KLam:
		bodyU := map[string]int{}
		for _, a := range t.Args {
			countUses(a, bodyU)
		}
		for _, b := range t.Binds {
			delete(bodyU, b.Name)
		}
		for k, n := range bodyU {
			// A closure may run multiple times, so a captured variable is
			// never a single-use last read.
			uses[k] += n + 1
		}
		return
	case KMatch:
		if len(t.Args) >= 1 {
			countUses(t.Args[0], uses)
		}
		if len(t.Cases) > 0 {
			branches := make([]map[string]int, len(t.Cases))
			for i, c := range t.Cases {
				bu := map[string]int{}
				countUses(c.Body, bu)
				for n := range patternNames(c.Pattern) {
					delete(bu, n)
				}
				branches[i] = bu
			}
			mergeMaxUses(uses, branches...)
			return
		}
	}
	for _, a := range t.Args {
		countUses(a, uses)
	}
	for _, c := range t.Cases {
		countUses(c.Body, uses)
	}
}

func mergeMaxUses(dst map[string]int, branches ...map[string]int) {
	peak := map[string]int{}
	for _, b := range branches {
		for k, n := range b {
			if n > peak[k] {
				peak[k] = n
			}
		}
	}
	for k, n := range peak {
		dst[k] += n
	}
}

// on reports whether the rewrite belonging to pass runs.
func (o *optimizer) on(pass string) bool {
	return o.enabled == "" || o.enabled == pass
}

// scope is what holds at a program point.
type scope struct {
	linear map[string]bool   // variables bound with multiplicity 1
	reads  map[string]string // "array|index" → variable bound to that read
}

func (o *optimizer) rewriteBody(d *Decl, pre []*Formula) *Term {
	o.facts = o.facts[:0]
	o.factBase = 0
	o.ints = map[string]bool{}
	o.uses = map[string]int{}
	countUses(d.Body, o.uses)
	var s scope
	for _, b := range d.Params {
		// The parameters' refinements hold in the whole body.
		if fs, err := instPreds(predsOf(b.Type), linAtom(b.Name), nil); err == nil {
			for _, f := range fs {
				if text, err := canonText(f); err == nil {
					o.facts = append(o.facts, text)
				}
			}
		}
		if isIntType(b.Type) {
			o.ints[b.Name] = true
		}
	}
	for _, b := range d.Params {
		if b.Mult == ir.Linear {
			if s.linear == nil {
				s.linear = make(map[string]bool)
			}
			s.linear[b.Name] = true
		}
	}
	for _, f := range pre {
		o.facts = append(o.facts, f.String())
	}
	return o.term(d.Body, s)
}

func (o *optimizer) termWithFact(t *Term, s scope, fact string) *Term {
	mark := len(o.facts)
	o.facts = append(o.facts, fact)
	out := o.term(t, s)
	o.facts = o.facts[:mark]
	return out
}

func (s scope) bind(name string, mult ir.Mult) scope {
	c := s
	if linear := mult == ir.Linear; s.linear[name] != linear {
		c.linear = maps.Clone(s.linear)
		if linear {
			if c.linear == nil {
				c.linear = make(map[string]bool)
			}
			c.linear[name] = true
		} else {
			delete(c.linear, name)
		}
	}
	c.reads = nil
	for k, v := range s.reads {
		// A rebound name invalidates reads of it and reads it names.
		if !strings.HasPrefix(k, name+"|") && v != name && !strings.Contains(k, "|"+name) {
			if c.reads == nil {
				c.reads = make(map[string]string)
			}
			c.reads[k] = v
		}
	}
	return c
}

// midLin is termToLin extended with array lengths as atoms len(a), the
// array a variable or an effect-free application of a global to
// variables (a projection of a structure: len(S.f(s))).
func midLin(t *Term) *LinExpr {
	if name, args, ok := ArrayCall(t); ok && name == "array_len" && len(args) == 1 {
		if atom, ok := pureAtom(args[0]); ok {
			return &LinExpr{Coeff: map[string]int64{"len(" + atom + ")": 1}}
		}
	}
	if t != nil && t.Kind == KPrim && len(t.Args) == 2 && (t.Name == "+" || t.Name == "-") {
		a, b := midLin(t.Args[0]), midLin(t.Args[1])
		if a == nil || b == nil {
			return nil
		}
		sign := int64(1)
		if t.Name == "-" {
			sign = -1
		}
		if addLinChecked(a, b, sign) != nil {
			return nil
		}
		return a
	}
	return termToLin(t)
}

// midCond renders a boolean condition as a formula when it is linear.
func midCond(t *Term) (string, bool) {
	if t == nil || t.Kind != KPrim || len(t.Args) != 2 {
		return "", false
	}
	switch t.Name {
	case "∧", "&&", "∨", "||":
		a, ok1 := midCond(t.Args[0])
		b, ok2 := midCond(t.Args[1])
		if !ok1 || !ok2 {
			return "", false
		}
		op := " ∧ "
		if t.Name == "∨" || t.Name == "||" {
			op = " ∨ "
		}
		return "(" + a + ")" + op + "(" + b + ")", true
	case "≤", "<", "≥", ">", "=", "==", "≡", "≠", "!=":
		// A boolean compared with a literal (`¬ c` is `c = false`).
		for i, lit := range t.Args {
			if lit.Kind != KLit || lit.Name != "bool" {
				continue
			}
			c, ok := midCond(t.Args[1-i])
			if !ok {
				return "", false
			}
			positive := lit.Text == "true"
			if t.Name == "≠" || t.Name == "!=" {
				positive = !positive
			} else if t.Name != "=" && t.Name != "==" && t.Name != "≡" {
				return "", false
			}
			if positive {
				return c, true
			}
			return "¬(" + c + ")", true
		}
		a, b := midLin(t.Args[0]), midLin(t.Args[1])
		if a == nil || b == nil {
			return "", false
		}
		op := map[string]string{"==": "=", "≡": "=", "!=": "≠"}[t.Name]
		if op == "" {
			op = t.Name
		}
		return a.String() + " " + op + " " + b.String(), true
	}
	return "", false
}

func (o *optimizer) proves(goal string) bool {
	return proves(goal, o.facts[o.factBase:])
}

// uncheckedArith maps checked operators to the forms that do not trap.
var uncheckedArith = map[string]string{
	"+": PrimAddWrap, "-": PrimSubWrap, "*": PrimMulWrap, "/": DivUnchecked, "%": ModUnchecked,
}

// uncheck rewrites a checked arithmetic primitive whose trap the facts
// rule out; nil when it cannot.
func (o *optimizer) uncheck(t *Term) *Term {
	name, ok := uncheckedArith[t.Name]
	if !ok || len(t.Args) != 2 || !isIntType(t.Type) && t.Type != nil {
		return nil
	}
	var goal string
	switch t.Name {
	case "/", "%":
		a, d := midLin(t.Args[0]), midLin(t.Args[1])
		if a == nil || d == nil {
			return nil
		}
		notMin := atomF(cloneLin(a), CompGe, linConstant(math.MinInt64+1))
		f := conj(atomF(cloneLin(d), CompNe, linConstant(0)), disj(atomF(cloneLin(d), CompNe, linConstant(-1)), notMin))
		goal = f.String()
	default:
		l := midLin(t)
		if l == nil {
			return nil
		}
		goal = inRange(l).String()
	}
	if !o.provesWithRanges(goal) {
		return nil
	}
	o.rep.ArithChecksEliminated++
	c := *t
	c.Name = name
	return &c
}

// inRange states MIN ≤ l ≤ MAX with l's constant moved to the bounds; a
// bound past the int64 range is replaced by the int64 bound, which is
// stronger.
func inRange(l *LinExpr) *Formula {
	v := cloneLin(l)
	c := v.Const
	v.Const = 0
	lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
	if c <= 0 {
		lo -= c
	} else {
		hi -= c
	}
	return conj(atomF(v, CompGe, linConstant(lo)), atomF(cloneLin(v), CompLe, linConstant(hi)))
}

// provesWithRanges proves goal from the facts and the Int range of the
// variables and array lengths it mentions.
func (o *optimizer) provesWithRanges(goal string) bool {
	facts := o.facts[o.factBase:]
	f, err := decodeFormula(goal)
	if err != nil {
		return false
	}
	atoms := map[string]bool{}
	formulaAtoms(f, atoms)
	var ints []string
	for a := range atoms {
		head, _, isApp := splitApp(a)
		if o.ints[a] || isApp && head == "len" {
			ints = append(ints, a)
		}
	}
	sort.Strings(ints)
	if proves(goal, facts) {
		return true
	}
	if len(ints) == 0 {
		return false
	}
	return proves(goal, append(slices.Clone(facts), rangeFacts(ints)...))
}

func isCall(t *Term, name string) bool {
	return t != nil && t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar && t.Args[0].Name == name
}

// freshArray reports whether t evaluates to an array nothing else refers
// to: a new array or the result of a copying update.
func freshArray(t *Term) bool {
	return isCall(t, "array_new") || isCall(t, "array_set") || isCall(t, ArraySetUnchecked)
}

// rewriteArgs allocates a new argument slice only when a child changes.
// A nil result means the caller can keep the original slice.
func (o *optimizer) rewriteArgs(t *Term, start int, s scope) []*Term {
	var args []*Term
	for i := start; i < len(t.Args); i++ {
		a := o.term(t.Args[i], s)
		if args == nil && a != t.Args[i] {
			args = slices.Clone(t.Args)
		}
		if args != nil {
			args[i] = a
		}
	}
	return args
}

func (o *optimizer) children(t *Term, s scope) *Term {
	if args := o.rewriteArgs(t, 0, s); args != nil {
		c := *t
		c.Args = args
		return &c
	}
	return t
}

func replaceArgs(t *Term, args ...*Term) *Term {
	if slices.Equal(t.Args, args) {
		return t
	}
	c := *t
	c.Args = slices.Clone(args)
	return &c
}

func (o *optimizer) usesFacts() bool {
	return o.on("bce") || o.on("smt-peephole") || len(o.clones) != 0
}

func (o *optimizer) term(t *Term, s scope) *Term {
	if t == nil {
		return nil
	}
	switch t.Kind {
	case KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		value := o.term(t.Args[0], s)
		b := t.Binds[0]
		inner := s.bind(b.Name, b.Mult)
		mark := len(o.facts)
		facts := o.usesFacts()
		if name, args, ok := ArrayCall(value); ok && len(args) >= 1 {
			switch {
			case facts && name == "array_new":
				if n := midLin(args[0]); n != nil {
					o.facts = append(o.facts, "len("+b.Name+") = "+n.String())
				}
			case facts && strings.HasPrefix(name, "array_set") && args[0].Kind == KVar:
				o.facts = append(o.facts, "len("+b.Name+") = len("+args[0].Name+")")
			case o.on("proof-rewrite") && strings.HasPrefix(name, "array_get") && args[0].Kind == KVar && len(args) == 2:
				if inner.reads == nil {
					inner.reads = make(map[string]string)
				}
				inner.reads[args[0].Name+"|"+args[1].String()] = b.Name
			}
		}
		if facts && value.Kind != KVar {
			if l := midLin(value); l != nil {
				o.facts = append(o.facts, b.Name+" = "+l.String())
			}
		}
		if isIntType(b.Type) {
			o.ints[b.Name] = true
		}
		prevUse, hadUse := o.uses[b.Name]
		if b.Mult == ir.Linear {
			bodyU := map[string]int{}
			countUses(t.Args[1], bodyU)
			o.uses[b.Name] = bodyU[b.Name]
		} else {
			delete(o.uses, b.Name)
		}
		body := o.term(t.Args[1], inner)
		if hadUse {
			o.uses[b.Name] = prevUse
		} else {
			delete(o.uses, b.Name)
		}
		o.facts = o.facts[:mark]
		return replaceArgs(t, value, body)
	case KIf:
		if len(t.Args) != 3 {
			break
		}
		cond := o.term(t.Args[0], s)
		if o.usesFacts() {
			if f, ok := midCond(cond); ok {
				not := "¬(" + f + ")"
				if o.on("smt-peephole") {
					switch {
					case o.proves(f):
						o.rep.BranchesDecided++
						return o.termWithFact(t.Args[1], s, f)
					case o.proves(not):
						o.rep.BranchesDecided++
						return o.termWithFact(t.Args[2], s, not)
					}
				}
				left := o.termWithFact(t.Args[1], s, f)
				right := o.termWithFact(t.Args[2], s, not)
				return replaceArgs(t, cond, left, right)
			}
		}
		return replaceArgs(t, cond, o.term(t.Args[1], s), o.term(t.Args[2], s))
	case KPrim:
		out := o.children(t, s)
		if !o.on("smt-peephole") {
			return out
		}
		if r := o.uncheck(out); r != nil {
			return r
		}
		if len(o.facts) == o.factBase {
			return out
		}
		if f, ok := midCond(out); ok {
			switch {
			case o.proves(f):
				o.rep.BranchesDecided++
				return &Term{Kind: KLit, Name: "bool", Text: "true", Type: boolType(), Span: t.Span}
			case o.proves("¬(" + f + ")"):
				o.rep.BranchesDecided++
				return &Term{Kind: KLit, Name: "bool", Text: "false", Type: boolType(), Span: t.Span}
			}
		}
		return out
	case KCast:
		if o.on("proof-rewrite") && len(t.Args) >= 1 && t.Args[0].Type != nil && t.Type != nil && alphaEqual(unwrapComputation(t.Args[0].Type), unwrapComputation(t.Type)) {
			o.rep.CastsErased++
			return o.term(t.Args[0], s)
		}
	case KApp:
		return o.app(t, s)
	case KAtomic:
		// atom-linearize: an atomic section whose arrays are all linear or
		// freshly built is exclusive — no other thread can observe them —
		// and needs no fences.
		out := o.children(t, s)
		if o.on("atom-linearize") && exclusiveArrays(t, s) {
			if out.Text != AtomicExclusive {
				if out == t {
					c := *t
					out = &c
				}
				out.Text = AtomicExclusive
			}
			o.rep.FencesElided++
		}
		return out
	case KMatch:
		out := replaceArgs(t, o.term(t.Args[0], s))
		var cases []*Case
		for i, cs := range t.Cases {
			inner := s
			for n := range patternNames(cs.Pattern) {
				inner = inner.bind(n, ir.Unrestricted)
			}
			if body := o.term(cs.Body, inner); body != cs.Body {
				if cases == nil {
					cases = slices.Clone(t.Cases)
				}
				nc := *cs
				nc.Body = body
				cases[i] = &nc
			}
		}
		if cases != nil {
			if out == t {
				c := *t
				out = &c
			}
			out.Cases = cases
		}
		return out
	case KLam:
		inner := s
		for _, b := range t.Binds {
			inner = inner.bind(b.Name, b.Mult)
		}
		base := o.factBase
		o.factBase = len(o.facts) // a closure may run anywhere
		out := o.children(t, inner)
		o.factBase = base
		return out
	}
	return o.children(t, s)
}

func (o *optimizer) app(t *Term, s scope) *Term {
	out := t
	if args := o.rewriteArgs(t, 1, s); args != nil {
		c := *t
		c.Args = args
		out = &c
	}
	args := out.Args
	if len(args) == 0 || args[0].Kind != KVar {
		return out
	}
	name := args[0].Name
	inBounds := func(arr, idx *Term) bool {
		if arr.Kind != KVar {
			return false
		}
		i := midLin(idx)
		if i == nil {
			return false
		}
		index := i.String()
		return o.proves("0 ≤ " + index + " ∧ " + index + " < len(" + arr.Name + ")")
	}
	setCallee := func(callee *Term) {
		if out == t {
			c := *t
			c.Args = slices.Clone(args)
			out = &c
		}
		out.Args[0] = callee
	}
	setName := func(n string) {
		callee := &Term{Kind: KVar, Name: n, Span: args[0].Span}
		if ty, ok := builtinType(n); ok {
			callee.Type = ty
		}
		setCallee(callee)
	}
	_, rt, _ := ArrayCall(out) // the runtime arguments of an array builtin
	switch {
	case (name == "array_get" || name == ArrayGetUnchecked || name == ArrayGetLast) && len(rt) == 2:
		if name == "array_get" && rt[0].Kind == KVar && o.on("proof-rewrite") {
			if v, ok := s.reads[rt[0].Name+"|"+rt[1].String()]; ok {
				o.rep.ValuesReused++
				return &Term{Kind: KVar, Name: v, Type: t.Type, Span: t.Span}
			}
		}
		checked := name == "array_get" || name == ArrayGetLast
		last := name == ArrayGetLast
		if !last && o.on("lifetime-place") && rt[0].Kind == KVar && s.linear[rt[0].Name] && o.uses[rt[0].Name] == 1 {
			o.rep.ArraysReleased++
			last = true
		}
		if checked && o.on("bce") && inBounds(rt[0], rt[1]) {
			o.rep.BoundsChecksEliminated++
			checked = false
		}
		switch {
		case last && !checked && name != ArrayGetLastUnchecked:
			setName(ArrayGetLastUnchecked)
		case last && checked && name != ArrayGetLast:
			setName(ArrayGetLast)
		case !last && !checked && name != ArrayGetUnchecked:
			setName(ArrayGetUnchecked)
		}
	case (name == "array_set" || name == ArraySetUnchecked) && len(rt) == 3:
		owned := o.on("inplace-update") && (freshArray(rt[0]) || (rt[0].Kind == KVar && s.linear[rt[0].Name]))
		checked := name == "array_set"
		if checked && o.on("bce") && inBounds(rt[0], rt[1]) {
			o.rep.BoundsChecksEliminated++
			checked = false
		}
		switch {
		case owned && checked:
			o.rep.InPlaceUpdates++
			setName(ArraySetInPlace)
		case owned:
			o.rep.InPlaceUpdates++
			setName(ArraySetInPlaceUnchecked)
		case !checked:
			setName(ArraySetUnchecked)
		}
	default:
		if clone, ok := o.clones[name]; ok {
			callee := o.fns[name]
			pre := preconditions(callee)
			guard, ok := instantiate(pre, callee.Params, args[1:])
			if !ok {
				break
			}
			if o.proves(guard) {
				if !o.on("contract-specialize") {
					break
				}
				o.rep.Specialized++
				setCallee(&Term{Kind: KVar, Name: clone.Name, Type: args[0].Type, Span: args[0].Span})
				return out
			}
			cond, ok := formulaTerm(guard, args[1:])
			if !ok || !o.on("pre-minversion") {
				break
			}
			o.rep.Versioned++
			fast := *out
			fast.Args = slices.Clone(args)
			fast.Args[0] = &Term{Kind: KVar, Name: clone.Name, Type: args[0].Type, Span: args[0].Span}
			if out == t {
				slow := *t
				out = &slow
			}
			return &Term{Kind: KIf, Args: []*Term{cond, &fast, out}, Type: t.Type, Effect: t.Effect, Grade: t.Grade, Span: t.Span}
		}
	}
	return out
}

// unboundArg stands in instantiate for a call argument the preconditions
// cannot name; % keeps it apart from every source name.
const unboundArg = "unbound%arg"

// instantiate substitutes call arguments into preconditions. An argument
// that is not linear arithmetic (a closure, an array built in place) may
// still be named through its length when it is an array whose length is
// known; any other mention of it makes the precondition unprovable.
func instantiate(pre []*Formula, params []*Binding, args []*Term) (string, bool) {
	if len(args) != len(params) {
		return "", false
	}
	sub := map[string]*LinExpr{}
	for i, p := range params {
		if l := midLin(args[i]); l != nil {
			sub[p.Name] = l
			continue
		}
		sub[p.Name] = linAtom(unboundArg)
		if n := arrayLength(args[i]); n != nil {
			sub["len("+p.Name+")"] = n
		}
	}
	var parts []string
	for _, f := range pre {
		g, err := substFormula(f, sub)
		if err != nil {
			return "", false
		}
		text := g.String()
		if strings.Contains(text, unboundArg) {
			return "", false
		}
		parts = append(parts, "("+text+")")
	}
	return strings.Join(parts, " ∧ "), true
}

// arrayLength is the length of the array t evaluates to, as a linear
// expression: len(a) for a variable a, n for array_new n x, and the
// length of a for any update of a; nil when it is unknown.
func arrayLength(t *Term) *LinExpr {
	if t != nil && t.Kind == KVar {
		return linAtom("len(" + t.Name + ")")
	}
	name, args, ok := ArrayCall(t)
	switch {
	case !ok || len(args) == 0:
		return nil
	case name == "array_new":
		return midLin(args[0])
	case strings.HasPrefix(name, "array_set"):
		return arrayLength(args[0])
	}
	return nil
}

// formulaTerm builds the boolean CORE term of a formula over variables
// and the lengths of arrays among the call arguments args (whose types
// give the element type array_len is applied at).
func formulaTerm(src string, args []*Term) (*Term, bool) {
	f, err := decodeFormula(src)
	if err != nil {
		return nil, false
	}
	var build func(f *Formula) (*Term, bool)
	lin := func(l *LinExpr) (*Term, bool) {
		var t *Term
		add := func(x *Term) {
			if t == nil {
				t = x
				return
			}
			t = &Term{Kind: KPrim, Name: "+", Args: []*Term{t, x}, Type: con("Int")}
		}
		keys := make([]string, 0, len(l.Coeff))
		for v := range l.Coeff {
			keys = append(keys, v)
		}
		sort.Strings(keys)
		for _, v := range keys {
			k := l.Coeff[v]
			if k == 0 {
				continue
			}
			var x *Term
			if strings.HasPrefix(v, "len(") {
				arr := strings.TrimSuffix(strings.TrimPrefix(v, "len("), ")")
				i := slices.IndexFunc(args, func(a *Term) bool { return a.Kind == KVar && a.Name == arr && ArrayElem(a.Type) != nil })
				if i < 0 {
					return nil, false
				}
				x = &Term{Kind: KApp, Args: []*Term{{Kind: KVar, Name: "array_len"}, ArrayElem(args[i].Type), {Kind: KVar, Name: arr, Type: args[i].Type}}, Type: con("Int")}
			} else {
				x = &Term{Kind: KVar, Name: v, Type: con("Int")}
			}
			if k != 1 {
				x = &Term{Kind: KPrim, Name: "*", Args: []*Term{intLit(k), x}, Type: con("Int")}
			}
			add(x)
		}
		if l.Const != 0 || t == nil {
			add(intLit(l.Const))
		}
		return t, true
	}
	build = func(f *Formula) (*Term, bool) {
		switch f.Kind {
		case FormAtom:
			a, okA := lin(f.Left)
			b, okB := lin(f.Right)
			op := map[CompOp]string{CompLe: "≤", CompLt: "<", CompEq: "=", CompNe: "≠", CompGe: "≥", CompGt: ">"}[f.Comp]
			return &Term{Kind: KPrim, Name: op, Args: []*Term{a, b}, Type: boolType()}, okA && okB && op != ""
		case FormAnd, FormOr:
			name := "∧"
			if f.Kind == FormOr {
				name = "∨"
			}
			var t *Term
			for _, a := range f.Args {
				x, ok := build(a)
				if !ok {
					return nil, false
				}
				if t == nil {
					t = x
				} else {
					t = &Term{Kind: KPrim, Name: name, Args: []*Term{t, x}, Type: boolType()}
				}
			}
			return t, t != nil
		case FormTrue:
			return &Term{Kind: KLit, Name: "bool", Text: "true", Type: boolType()}, true
		}
		return nil, false
	}
	return build(f)
}

func intLit(n int64) *Term {
	return &Term{Kind: KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Type: con("Int")}
}

// fuseStateEffects applies the @[state] laws along let chains, tracking each
// @[state] effect independently so distinct state effects or non-state effects
// with get/put operations are never cross-fused.
func fuseStateEffects(md *ModuleData) int {
	stateEffects := map[string]bool{}
	allEffectsWithGetPut := 0
	var soleState string
	for _, d := range md.Decls {
		if d.Kind != "effect" {
			continue
		}
		marked, get, put := false, false, false
		for _, a := range d.Attributes {
			marked = marked || a == "state"
		}
		for _, op := range d.Ops {
			get = get || op.Name == "get"
			put = put || op.Name == "put"
		}
		if get || put {
			allEffectsWithGetPut++
		}
		if marked && get && put {
			stateEffects[d.Name] = true
			soleState = d.Name
		}
	}
	if len(stateEffects) == 0 {
		return 0
	}
	// stateEffectOf returns the canonical state-effect key for a perform term
	// if and only if it belongs to a @[state] effect.
	stateEffectOf := func(t *Term, wantOp string) (string, bool) {
		if t == nil || t.Kind != KPerform || OperationName(t.Name) != wantOp {
			return "", false
		}
		eff := OperationEffect(t.Name)
		if eff == "" {
			if len(stateEffects) == 1 && allEffectsWithGetPut == 1 {
				return soleState, true
			}
			return "", false
		}
		base := eff
		if i := strings.IndexByte(base, '<'); i >= 0 {
			base = base[:i]
		}
		if !stateEffects[base] {
			return "", false
		}
		return eff, true
	}
	fused := 0
	atomic := func(t *Term) bool { return t != nil && (t.Kind == KVar || t.Kind == KLit) }
	// opaque reports whether evaluating t may perform or observe state.
	var opaque func(t *Term) bool
	opaque = func(t *Term) bool {
		if t == nil {
			return false
		}
		switch t.Kind {
		case KApp:
			if len(t.Args) > 0 && t.Args[0].Kind == KVar && IsBuiltin(t.Args[0].Name) {
				break
			}
			return true
		case KPerform, KHandle, KResume:
			return true
		}
		for _, a := range t.Args {
			if opaque(a) {
				return true
			}
		}
		for _, c := range t.Cases {
			if opaque(c.Body) {
				return true
			}
		}
		return false
	}
	cloneKnown := func(m map[string]*Term) map[string]*Term {
		if len(m) == 0 {
			return nil
		}
		cp := make(map[string]*Term, len(m))
		maps.Copy(cp, m)
		return cp
	}
	shadowKnown := func(m map[string]*Term, name string) map[string]*Term {
		if len(m) == 0 {
			return nil
		}
		var cp map[string]*Term
		for eff, val := range m {
			if val != nil && val.Kind == KVar && val.Name == name {
				if cp == nil {
					cp = cloneKnown(m)
				}
				delete(cp, eff)
			}
		}
		if cp != nil {
			return cp
		}
		return m
	}
	var walk func(t *Term, known map[string]*Term) *Term
	walk = func(t *Term, known map[string]*Term) *Term {
		if t == nil {
			return nil
		}
		if t.Kind == KLet && len(t.Args) == 2 && len(t.Binds) == 1 {
			v := t.Args[0]
			nextKnown := shadowKnown(known, t.Binds[0].Name)
			if eff, ok := stateEffectOf(v, "get"); ok && known[eff] != nil {
				fused++
				c := *t
				c.Args = []*Term{CloneTerm(known[eff]), walk(t.Args[1], nextKnown)}
				return &c
			}
			if eff, ok := stateEffectOf(v, "put"); ok && len(v.Args) == 1 && atomic(v.Args[0]) {
				body := t.Args[1]
				free := map[string]bool{}
				freeNames(body, free)
				// put; put on the SAME state effect: drop the first when its
				// result is unused and the next operation on this effect is
				// another put with no intervening get or opaque call.
				for next := body; !free[t.Binds[0].Name] && next != nil && next.Kind == KLet && len(next.Args) == 2; next = next.Args[1] {
					if eff2, ok2 := stateEffectOf(next.Args[0], "put"); ok2 && eff2 == eff {
						fused++
						return walk(body, nextKnown)
					}
					if opaque(next.Args[0]) {
						break
					}
				}
				updated := cloneKnown(nextKnown)
				if updated == nil {
					updated = map[string]*Term{}
				}
				updated[eff] = v.Args[0]
				c := *t
				c.Args = []*Term{v, walk(body, updated)}
				return &c
			}
			if opaque(v) {
				c := *t
				c.Args = []*Term{walk(v, nil), walk(t.Args[1], nil)}
				return &c
			}
			c := *t
			c.Args = []*Term{walk(v, known), walk(t.Args[1], nextKnown)}
			return &c
		}
		if eff, ok := stateEffectOf(t, "get"); ok && known[eff] != nil {
			fused++
			return CloneTerm(known[eff])
		}
		if len(t.Args) == 0 && len(t.Cases) == 0 {
			return t
		}
		c := *t
		if t.Args != nil {
			c.Args = make([]*Term, len(t.Args))
			for i, a := range t.Args {
				c.Args[i] = walk(a, nil)
			}
		}
		if t.Cases != nil {
			c.Cases = make([]*Case, len(t.Cases))
			for i, cs := range t.Cases {
				nc := *cs
				nc.Body = walk(cs.Body, nil)
				c.Cases[i] = &nc
			}
		}
		return &c
	}
	for i := range md.Decls {
		if md.Decls[i].Body != nil {
			md.Decls[i].Body = walk(md.Decls[i].Body, nil)
		}
	}
	return fused
}

// exclusiveArrays reports whether every array accessed in t is a linear
// variable in scope or built inside t, with no opaque calls or effects that
// could observe shared memory.
func exclusiveArrays(t *Term, s scope) bool {
	if t == nil {
		return true
	}
	switch t.Kind {
	case KPerform, KHandle, KResume:
		return false
	case KApp:
		if len(t.Args) == 0 || t.Args[0].Kind != KVar || !IsBuiltin(t.Args[0].Name) {
			return false
		}
	}
	if name, args, ok := ArrayCall(t); ok && name != "array_new" && len(args) > 0 {
		a := args[0]
		if !(a.Kind == KVar && s.linear[a.Name]) && !freshArray(a) {
			return false
		}
	}
	for _, a := range t.Args {
		if !exclusiveArrays(a, s) {
			return false
		}
	}
	for _, c := range t.Cases {
		if !exclusiveArrays(c.Body, s) {
			return false
		}
	}
	return true
}

// pureAtom renders an array operand as a length atom: a variable, or an
// effect-free application of a global to variables (erased type
// arguments are skipped).
func pureAtom(t *Term) (string, bool) {
	switch {
	case t == nil:
		return "", false
	case t.Kind == KVar:
		return t.Name, true
	case t.Kind != KApp || len(t.Args) < 2 || t.Args[0].Kind != KVar:
		return "", false
	}
	if r := appRow(t); len(r.Labels) > 0 || r.Tail != "" {
		return "", false
	}
	var args []string
	for _, a := range t.Args[1:] {
		switch {
		case a.IsType():
		case a.Kind == KVar:
			args = append(args, a.Name)
		default:
			return "", false
		}
	}
	return t.Args[0].Name + "(" + strings.Join(args, ",") + ")", true
}
