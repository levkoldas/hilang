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
//     ICFP 2023: a uniquely owned input may be reused); a match on a
//     unique local builds the constructor its arm returns in the matched
//     cell when that fits (cell reuse, uniqueness.go).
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
	CellsReused            int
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
	if name == "inplace-update" {
		if split := splitSharedCalls(md); split != nil {
			md, out = *split, *split
		}
	}
	o := &optimizer{rep: rep, enabled: name}
	switch name {
	case "inplace-update", "lifetime-place", "atom-linearize":
		o.uniq = moduleUniqueness(md)
	}
	if name == "pre-minversion" || o.usesFacts() {
		o.fns = functionDecls(md)
	}
	if name == "pre-minversion" {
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
// precondition. No source name contains $, and unlike %, which the
// formula notation reserves for bound variables, $ continues a name in
// the kernel's formulas, where calls of the clone appear as atoms.
const specCloneSuffix = "$spec"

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
	var uniq uniqueEnv // computed for the first function with a precondition
	clones := map[string]*Decl{}
	names := make([]string, 0, len(fns))
	for name := range fns {
		names = append(names, name)
	}
	sort.Strings(names)
	// A clone pays for itself when its precondition removes work from
	// its body, or proves the precondition of a call to another clone
	// (whose caller would otherwise call the checked version): clones
	// are found to a fixpoint, so a chain of calls that each pass the
	// precondition on (rows → cols → dot) is specialized down to the
	// function whose checks it removes.
	gainScore := func(r MidendReport) int {
		return r.BoundsChecksEliminated + r.BranchesDecided + r.ArithChecksEliminated + r.InPlaceUpdates + r.Specialized
	}
	for found := true; found; {
		found = false
		for _, name := range names {
			d := fns[name]
			pre := contractFormulas(d, "requires")
			if len(pre) == 0 || clones[name] != nil || strings.HasSuffix(name, specCloneSuffix) || fns[name+specCloneSuffix] != nil {
				continue
			}
			var gain MidendReport
			if uniq == nil {
				uniq = moduleUniqueness(out)
			}
			o := &optimizer{fns: fns, clones: clones, rep: &gain, uniq: uniq}
			o.rewriteBody(d, pre)
			if gainScore(gain) == 0 {
				continue
			}
			baseline := MidendReport{}
			ob := &optimizer{fns: fns, clones: clones, rep: &baseline, uniq: uniq}
			ob.rewriteBody(d, nil)
			if gainScore(gain) <= gainScore(baseline) {
				continue
			}
			clone := *d
			clone.Name = d.Name + specCloneSuffix
			clones[d.Name] = &clone
			rep.Specialized++
			found = true
		}
	}
	o := &optimizer{fns: fns, clones: clones, rep: rep, enabled: "contract-specialize", uniq: uniq}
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
		oc := &optimizer{fns: fns, clones: clones, rep: &MidendReport{}, uniq: uniq}
		c.Body = oc.rewriteBody(fns[name], contractFormulas(fns[name], "requires"))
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
		if d.Kind != "fn" || d.Body == nil {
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
		if t.Kind == KPrim && isAuthorityPrim(t.Name) {
			// revoke and revise act on capabilities, which have no
			// runtime value; consume(x) is x.
			if t.Name == "consume" && unwrapComputation(t.Type).Kind != KCap {
				return rewrite(t.Args[0], bound)
			}
			return &Term{Kind: KUnit, Span: t.Span, Type: unitType()}
		}
		var drop map[int]bool
		implicit := 0
		imported, builtin := false, false
		if t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar {
			name := t.Args[0].Name
			drop = strip[name]
			// Only an unqualified/imported global not bound as a local parameter
			// or variable is treated as an imported function call.
			imported = drop == nil && len(caps) > 0 && !local[name] && !bound[name] && !IsBuiltin(name)
			builtin = len(caps) > 0 && !local[name] && !bound[name] && IsBuiltin(name)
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
			if i > 0 && builtin && a.Kind == KVar && caps[a.Name] {
				// A builtin's capability argument (a device access's)
				// authorizes it at compile time only: it is the unit
				// value at run time.
				if args == nil {
					args = make([]*Term, i, len(t.Args))
					copy(args, t.Args[:i])
				}
				args = append(args, &Term{Kind: KUnit, Span: a.Span, Type: unitType()})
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

func contractFormulas(d *Decl, kind string) []*Formula {
	var out []*Formula
	for _, c := range d.Contracts {
		if c.Kind == kind && c.Formula != nil {
			out = append(out, c.Formula)
		}
	}
	return out
}

// optimizer performs the term rewrites of the pass named enabled, or of
// every pass when enabled is empty (clone bodies are optimized with all of
// them under the precondition).
type optimizer struct {
	fns    map[string]*Decl
	clones map[string]*Decl
	// self is the function whose body is being rewritten.
	self     string
	rep      *MidendReport
	enabled  string
	facts    []string // active facts in depth-first traversal order
	factBase int      // closures cannot see facts below this mark
	ints     map[string]bool
	// uses counts each name's occurrences in the body being rewritten: a
	// linear array read where it occurs once is its last use.
	uses map[string]int
	// uniq is the module's uniqueness environment (uniqueness.go), set
	// for the passes that update in place; nil: no value is unique.
	uniq uniqueEnv
	// locals counts the bindings in scope of each name, so a local is
	// told from a global of the same name.
	locals map[string]int
	// noReuse counts the closures, handled computations and regions
	// around the term being rewritten: no cell is reused there.
	noReuse int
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
	binds map[string]uniqueBinding // variables bound with multiplicity 1, and whether each is unique
	reads map[string]string        // "array|index" → variable bound to that read
}

// unique reports whether name is a unique binding.
func (s scope) unique(name string) bool { return s.binds[name].unique }

// midLocals is the uniqueness judgment's view of the optimizer's scope.
type midLocals struct {
	o *optimizer
	s scope
}

func (m midLocals) local(name string) (uniqueBinding, bool) {
	if m.o.locals[name] == 0 {
		return uniqueBinding{}, false
	}
	return m.s.binds[name], true
}

// judge is the uniqueness judgment at scope s.
func (o *optimizer) judge(s scope) *uniqueJudge {
	return &uniqueJudge{env: o.uniq, base: midLocals{o: o, s: s}}
}

// uniqueValue reports whether t evaluates to a unique value at s.
func (o *optimizer) uniqueValue(t *Term, s scope) bool {
	return o.uniq != nil && o.judge(s).value(t)
}

// enter counts names as bound until the matching leave.
func (o *optimizer) enter(names ...string) int {
	base := o.factBase
	for _, n := range names {
		if o.locals[n] != 0 {
			o.factBase = len(o.facts)
		}
		o.locals[n]++
	}
	return base
}

func (o *optimizer) leave(base int, names ...string) {
	o.factBase = base
	for _, n := range names {
		if o.locals[n]--; o.locals[n] == 0 {
			delete(o.locals, n)
		}
	}
}

func (o *optimizer) rewriteBody(d *Decl, pre []*Formula) *Term {
	o.self = d.Name
	o.facts = o.facts[:0]
	o.factBase = 0
	o.ints = map[string]bool{}
	o.uses = map[string]int{}
	o.locals = map[string]int{}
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
	var unique []bool
	if o.uniq != nil {
		if f := o.uniq.function(d.Name); f != nil {
			unique = f.params
		}
	}
	for i, b := range d.Params {
		o.enter(b.Name)
		lin := b.Mult == ir.Linear
		s = o.bind(s, b.Name, uniqueBinding{linear: lin, unique: lin && i < len(unique) && unique[i]})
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

// bind rebinds name in s as b (an ω binding is neither linear nor unique).
func (o *optimizer) bind(s scope, name string, b uniqueBinding) scope {
	c := s
	if s.binds[name] != b {
		c.binds = maps.Clone(s.binds)
		if b.linear {
			if c.binds == nil {
				c.binds = make(map[string]uniqueBinding)
			}
			c.binds[name] = b
		} else {
			delete(c.binds, name)
		}
	}
	if o.locals[name] != 0 {
		c.reads = nil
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
	// A string's length is an atom too (an index counting up to it).
	if t != nil && t.Kind == KApp && len(t.Args) == 2 && t.Args[0].Kind == KVar && t.Args[0].Name == "string_len" {
		if atom, ok := pureAtom(t.Args[1]); ok {
			return &LinExpr{Coeff: map[string]int64{"string_len(" + atom + ")": 1}}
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

func discardableCondition(t *Term) bool {
	switch t.Kind {
	case KLit, KVar:
		return true
	case KPrim:
		switch t.Name {
		case "∧", "&&", "∨", "||", "≤", "<", "≥", ">", "=", "==", "≡", "≠", "!=":
			return len(t.Args) == 2 && discardableCondition(t.Args[0]) && discardableCondition(t.Args[1])
		}
	case KApp:
		if name, args, ok := ArrayCall(t); ok && name == "array_len" && len(args) == 1 {
			return args[0].Kind == KVar
		}
		return len(t.Args) == 2 && t.Args[0].Kind == KVar && t.Args[0].Name == "string_len" && t.Args[1].Kind == KVar
	}
	return false
}

func (o *optimizer) proves(goal string) bool {
	return proves(goal, o.facts[o.factBase:])
}

// uncheckedArith maps checked operators to the forms that do not trap.
var uncheckedArith = map[string]string{
	"+": PrimAddWrap, "-": PrimSubWrap, "*": PrimMulWrap, "/": DivUnchecked, "%": ModUnchecked,
}

// uncheck rewrites out, the checked arithmetic primitive t with its
// operands rewritten, when the facts rule out its trap; nil when they
// cannot. The facts are about t as written: an operand made wrapping
// (proved in range, so of equal value) is no longer linear arithmetic.
func (o *optimizer) uncheck(t, out *Term) *Term {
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
	c := *out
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
// variables and array lengths it mentions, and for a goal over a product
// those the facts mention: a product is in range because a fact bounds
// it by an array length (row·n ≤ n·n ≤ len(a) < 2⁶³).
func (o *optimizer) provesWithRanges(goal string) bool {
	facts := o.facts[o.factBase:]
	f, err := decodeFormula(goal)
	if err != nil {
		return false
	}
	if proves(goal, facts) {
		return true
	}
	atoms := map[string]bool{}
	formulaAtoms(f, atoms)
	for a := range atoms {
		if len(monomialFactors(a)) <= 1 {
			continue
		}
		for _, text := range facts {
			if g, err := decodeFormula(text); err == nil {
				formulaAtoms(g, atoms)
			}
		}
		break
	}
	var ints []string
	for a := range atoms {
		head, _, isApp := splitApp(a)
		if o.ints[a] || isApp && head == "len" {
			ints = append(ints, a)
		}
	}
	if len(ints) == 0 {
		return false
	}
	sort.Strings(ints)
	return proves(goal, append(slices.Clone(facts), rangeFacts(ints)...))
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
		lin := b.Mult == ir.Linear
		inner := o.bind(s, b.Name, uniqueBinding{linear: lin, unique: lin && o.uniqueValue(value, s)})
		mark := len(o.facts)
		base := o.enter(b.Name)
		fresh := o.locals[b.Name] == 1
		facts := fresh && o.usesFacts()
		if name, args, ok := ArrayCall(value); ok && len(args) >= 1 {
			switch {
			case facts && name == "array_new":
				if n := midLin(args[0]); n != nil {
					o.facts = append(o.facts, "len("+b.Name+") = "+n.String())
				}
			case facts && strings.HasPrefix(name, "array_set") && args[0].Kind == KVar:
				o.facts = append(o.facts, "len("+b.Name+") = len("+args[0].Name+")")
			case fresh && o.on("proof-rewrite") && strings.HasPrefix(name, "array_get") && args[0].Kind == KVar && len(args) == 2 && isPureValue(args[1]):
				inner.reads = maps.Clone(inner.reads)
				if inner.reads == nil {
					inner.reads = make(map[string]string)
				}
				inner.reads[args[0].Name+"|"+args[1].String()] = b.Name
			}
		}
		if facts && t.Args[0].Kind == KApp {
			o.assumeCallResult(b.Name, t.Args[0])
		}
		if facts && value.Kind != KVar {
			if l := midLin(value); l != nil {
				o.facts = append(o.facts, b.Name+" = "+l.String())
			}
		}
		wasInt := o.ints[b.Name]
		if isIntType(b.Type) {
			o.ints[b.Name] = true
		} else if wasInt {
			delete(o.ints, b.Name)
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
		o.leave(base, b.Name)
		if wasInt {
			o.ints[b.Name] = true
		} else {
			delete(o.ints, b.Name)
		}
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
				if o.on("smt-peephole") && discardableCondition(cond) {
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
		if r := o.uncheck(t, out); r != nil {
			return r
		}
		if len(o.facts) == o.factBase || !discardableCondition(out) {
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
		// atom-linearize: an atomic section whose arrays are all unique
		// is exclusive — no other thread can observe them — and needs no
		// fences.
		out := o.children(t, s)
		if o.on("atom-linearize") && len(out.Args) == 1 && o.uniq != nil && o.judge(s).exclusive(out.Args[0]) {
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
		var cell uniqueBinding
		if o.uniq != nil {
			cell = o.judge(s).cell(t.Args[0])
		}
		var cases []*Case
		for i, cs := range t.Cases {
			inner, names := o.bindPattern(cs.Pattern, cell, s)
			base := o.enter(names...)
			body := o.term(cs.Body, inner)
			o.leave(base, names...)
			if body != cs.Body {
				if cases == nil {
					cases = slices.Clone(t.Cases)
				}
				nc := *cs
				nc.Body = body
				cases[i] = &nc
			}
		}
		marked := false
		if cell.unique && o.on("inplace-update") && o.noReuse == 0 {
			// Cell reuse: an arm returning a constructor of the
			// scrutinee's type builds it in the scrutinee's cell.
			arms := t.Cases
			if cases != nil {
				arms = cases
			}
			if reused := o.reuseCells(t.Args[0].Name, arms); reused != nil {
				cases, marked = reused, true
			}
		}
		if cases != nil {
			if out == t {
				c := *t
				out = &c
			}
			out.Cases = cases
			if marked {
				out.Text = CellReuse
			}
		}
		return out
	case KLam:
		inner := s
		names := make([]string, 0, len(t.Binds))
		for _, b := range t.Binds {
			inner = o.bind(inner, b.Name, uniqueBinding{linear: b.Mult == ir.Linear})
			names = append(names, b.Name)
		}
		base := o.factBase
		o.factBase = len(o.facts) // a closure may run anywhere
		o.enter(names...)
		o.noReuse++
		out := o.children(t, inner)
		o.noReuse--
		o.leave(base, names...)
		return out
	case KHandle:
		o.noReuse++
		out := o.children(t, s)
		o.noReuse--
		return out
	}
	if len(t.Binds) > 0 {
		// A region, a borrow: its binders are in scope in its body.
		inner := s
		names := make([]string, 0, len(t.Binds))
		for _, b := range t.Binds {
			if b != nil {
				inner = o.bind(inner, b.Name, uniqueBinding{linear: b.Mult == ir.Linear})
				names = append(names, b.Name)
			}
		}
		if t.Kind == KNewRegion {
			o.noReuse++
			defer func() { o.noReuse-- }()
		}
		base := o.enter(names...)
		out := o.children(t, inner)
		o.leave(base, names...)
		return out
	}
	return o.children(t, s)
}

// reuseCells marks, in the arms of a match on the unique local name, the
// constructor applications each arm returns that fit the matched cell
// (markCellReuse) where the arm matches a constructor and refers to name
// nowhere else. It returns the new arms, or nil when none changed.
func (o *optimizer) reuseCells(name string, arms []*Case) []*Case {
	var out []*Case
	for i, cs := range arms {
		if cs == nil || cs.Pattern == nil || cs.Pattern.Kind != PatCtor {
			continue
		}
		data, fields := ctorShape(o.uniq.ctor(cs.Pattern.Name))
		if data == "" {
			continue
		}
		var sites []*Term
		if n, other := reusePaths(cs.Body, name, true, &sites); n > 0 || other {
			continue
		}
		body, ok := markCellReuse(cs.Body, name, data, fields, o.uniq.ctor)
		if !ok {
			continue
		}
		if out == nil {
			out = slices.Clone(arms)
		}
		c := *cs
		c.Body = body
		out[i] = &c
		o.rep.CellsReused++
	}
	return out
}

// bindPattern binds p's variables in s for an arm of a match whose
// scrutinee has binding cell, returning the names it bound.
func (o *optimizer) bindPattern(p *Pattern, cell uniqueBinding, s scope) (scope, []string) {
	var names []string
	bind := func(n string, b uniqueBinding) {
		s = o.bind(s, n, b)
		names = append(names, n)
	}
	if o.uniq == nil {
		for n := range patternNames(p) {
			bind(n, uniqueBinding{})
		}
		return s, names
	}
	(&uniqueJudge{env: o.uniq}).bindPattern(p, cell, bind)
	return s, names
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
	if o.locals[name] != 0 {
		return out
	}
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
	// Bounds and preconditions are decided on the arguments as written:
	// a checked operation the rewrite made wrapping (proved in range,
	// so of equal value) is no longer linear arithmetic.
	_, logical, _ := ArrayCall(t)
	switch {
	case (name == "array_get" || name == ArrayGetUnchecked || name == ArrayGetLast) && len(rt) == 2:
		if len(s.reads) != 0 && name == "array_get" && rt[0].Kind == KVar && o.on("proof-rewrite") && isPureValue(rt[1]) {
			if v, ok := s.reads[rt[0].Name+"|"+rt[1].String()]; ok {
				o.rep.ValuesReused++
				return &Term{Kind: KVar, Name: v, Type: t.Type, Span: t.Span}
			}
		}
		checked := name == "array_get" || name == ArrayGetLast
		last := name == ArrayGetLast
		if !last && o.on("lifetime-place") && rt[0].Kind == KVar && s.unique(rt[0].Name) && o.uses[rt[0].Name] == 1 {
			o.rep.ArraysReleased++
			last = true
		}
		if checked && o.on("bce") && inBounds(logical[0], logical[1]) {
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
		owned := o.on("inplace-update") && o.uniqueValue(rt[0], s)
		checked := name == "array_set"
		if checked && o.on("bce") && inBounds(logical[0], logical[1]) {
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
			pre := contractFormulas(callee, "requires")
			guard, ok := instantiate(pre, callee.Params, t.Args[1:], "")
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
			if !o.on("pre-minversion") || o.clones[o.self] != nil || o.proves("¬("+guard+")") {
				break
			}
			cond, ok := formulaTerm(guard, t.Args[1:], func(l *LinExpr) bool {
				return o.provesWithRanges(inRange(l).String())
			})
			if !ok {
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

func (o *optimizer) assumeCallResult(result string, call *Term) {
	if len(call.Args) == 0 || call.Args[0].Kind != KVar {
		return
	}
	name := call.Args[0].Name
	d := o.fns[name]
	if d == nil || o.locals[name] != 0 || len(d.Contracts) == 0 {
		return
	}
	post := contractFormulas(d, "ensures")
	if len(post) == 0 {
		return
	}
	args := call.Args[1:]
	if pre := contractFormulas(d, "requires"); len(pre) != 0 {
		guard, ok := instantiate(pre, d.Params, args, "")
		if !ok || !o.proves(guard) {
			return
		}
	}
	if fact, ok := instantiate(post, d.Params, args, result); ok {
		o.facts = append(o.facts, fact)
	}
}

// unboundArg stands in instantiate for a call argument the preconditions
// cannot name; % keeps it apart from every source name.
const unboundArg = "unbound%arg"

func instantiate(forms []*Formula, params []*Binding, args []*Term, result string) (string, bool) {
	if len(args) != len(params) {
		return "", false
	}
	sub := map[string]*LinExpr{}
	for i, p := range params {
		if l := midLin(args[i]); l != nil {
			sub[p.Name] = l
			continue
		}
		opaque := unboundArg + p.Name
		sub[p.Name] = linAtom(opaque)
		if n := arrayLength(args[i]); n != nil {
			sub["len("+opaque+")"] = n
		}
	}
	if result != "" {
		if sub["result"] != nil {
			return "", false
		}
		sub["result"] = linAtom(result)
	}
	var parts []string
	for _, f := range forms {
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
// give the element type array_len is applied at). A product of two
// variables is built as a checked multiplication only where fits proves
// it in range: the guard must not trap where the call it guards would
// not.
func formulaTerm(src string, args []*Term, fits func(*LinExpr) bool) (*Term, bool) {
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
		var prefix LinExpr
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
			} else if fs := monomialFactors(v); len(fs) == 2 && !strings.ContainsAny(v, "(") && fits(linAtom(v)) {
				x = &Term{Kind: KPrim, Name: "*", Args: []*Term{{Kind: KVar, Name: fs[0], Type: con("Int")}, {Kind: KVar, Name: fs[1], Type: con("Int")}}, Type: con("Int")}
			} else if strings.ContainsAny(v, "*(") {
				// Any other product or application has no guard term that
				// evaluates it without a trap of its own.
				return nil, false
			} else {
				x = &Term{Kind: KVar, Name: v, Type: con("Int")}
			}
			if k != 1 {
				if !fits(&LinExpr{Coeff: map[string]int64{v: k}}) {
					return nil, false
				}
				x = &Term{Kind: KPrim, Name: "*", Args: []*Term{intLit(k), x}, Type: con("Int")}
			}
			if len(keys) > 1 {
				if prefix.Coeff == nil {
					prefix.Coeff = make(map[string]int64, len(keys))
				}
				prefix.Coeff[v] = k
				if t != nil && !fits(&prefix) {
					return nil, false
				}
			}
			add(x)
		}
		if l.Const != 0 || t == nil {
			if t != nil && !fits(l) {
				return nil, false
			}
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
		marked, get, put := d.HasAttr("state"), false, false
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
