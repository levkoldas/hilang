package core

import (
	"fmt"
	"hilang/internal/ir"
	"slices"
	"sort"
	"strings"
)

// usage is one path's state: how often each linear variable was consumed,
// the regions in scope and reset, the borrowed variables, and whether the
// path ends in a throw (a Never path, which agrees with any usage).
type usage struct {
	counts  map[string]int
	resets  map[string]bool
	regions map[string]bool
	borrows map[string]bool
	never   bool
}

func newUsage() *usage {
	return &usage{
		counts: map[string]int{}, resets: map[string]bool{},
		regions: map[string]bool{}, borrows: map[string]bool{},
	}
}

func (u *usage) clone() *usage {
	n := newUsage()
	for k, v := range u.counts {
		n.counts[k] = v
	}
	for k := range u.resets {
		n.resets[k] = true
	}
	for k := range u.regions {
		n.regions[k] = true
	}
	for k := range u.borrows {
		n.borrows[k] = true
	}
	n.never = u.never
	return n
}

// Usage scales of the {0, 1, ω} semiring.
const (
	scaleZero = 0
	scaleOne  = 1
	scaleMany = 2
)

func scaleOf(m ir.Mult) int {
	switch m {
	case ir.Erased:
		return scaleZero
	case ir.Linear:
		return scaleOne
	}
	return scaleMany
}

func scaleMul(a, b int) int {
	if a == scaleZero || b == scaleZero {
		return scaleZero
	}
	if a == scaleOne {
		return b
	}
	return scaleMany
}

// qctx is the context of the usage walk: the multiplicity and type of each
// local, the scale the current subterm runs at (an argument of an ω
// parameter runs ω times, of an erased one never), and why.
type qctx struct {
	k     *kenv
	mults map[string]ir.Mult
	types map[string]*Term
	scale int
	why   string
	// closure is set inside a λ body: it runs when the closure is
	// called, possibly after its captures are consumed, so a read there
	// is a use like any other.
	closure bool
}

func (c *qctx) with(scale int, why string) *qctx {
	n := *c
	n.scale, n.why = scale, why
	return &n
}

// bind returns the context with local names bound at the given
// multiplicities and types (nil when unknown).
func (c *qctx) bind(names []string, mults []ir.Mult, types []*Term) *qctx {
	n := *c
	n.mults = make(map[string]ir.Mult, len(c.mults)+len(names))
	for k, v := range c.mults {
		n.mults[k] = v
	}
	n.types = make(map[string]*Term, len(c.types)+len(names))
	for k, v := range c.types {
		n.types[k] = v
	}
	for i, name := range names {
		n.mults[name] = mults[i]
		n.types[name] = types[i]
	}
	return &n
}

// checkLinearity enforces QTT usage for one declaration: erased binders are
// unavailable at runtime; linear binders are consumed at most once, never
// at multiplicity ω (passed to an unrestricted
// parameter, or captured by a closure that is); usage is scaled by the
// callee's parameter multiplicities; closures capturing linear values are
// linear; pattern variables get the scrutinee's multiplicity times their
// field's; regions are reset and borrows never outlive their frame. A
// linear value a path does not consume is dropped there (the
// linear-drop-insert pass places the drop) unless it is a resource that
// cannot be dropped — a capability, a session endpoint, a region — which
// every returning path must consume exactly once.
func checkLinearity(k *kenv, d *Decl) error {
	names := make([]string, len(d.Params))
	mults := make([]ir.Mult, len(d.Params))
	types := make([]*Term, len(d.Params))
	for i, b := range d.Params {
		names[i], mults[i], types[i] = b.Name, b.Mult, b.Type
	}
	c := (&qctx{k: k, scale: scaleOne}).bind(names, mults, types)
	results, err := walkUsage(d.Body, newUsage(), c)
	if err != nil {
		return err
	}
	for _, end := range results {
		if end.never {
			continue
		}
		for _, b := range d.Params {
			if b.Mult == ir.Linear && !droppable(b.Type) && end.counts[b.Name] != 1 {
				return typeError(d.Span, "linear parameter %s used %d times (expected exactly once)", b.Name, end.counts[b.Name])
			}
		}
		for region := range end.regions {
			if !end.resets[region] {
				return typeError(d.Span, "region %s has no explicit reset on every path", region)
			}
		}
	}
	return nil
}

// walkSeq walks terms in order at the given scales, threading every path.
func walkSeq(ts []*Term, scales []int, whys []string, states []*usage, c *qctx) ([]*usage, error) {
	for i, a := range ts {
		var next []*usage
		for _, s := range states {
			if s.never {
				next = append(next, s)
				continue
			}
			r, err := walkUsage(a, s, c.with(scales[i], whys[i]))
			if err != nil {
				return nil, err
			}
			next = append(next, r...)
		}
		states = next
	}
	return states, nil
}

// uniform is the scale list running every term at the current scale.
func uniform(c *qctx, n int) ([]int, []string) {
	scales, whys := make([]int, n), make([]string, n)
	for i := range scales {
		scales[i], whys[i] = c.scale, c.why
	}
	return scales, whys
}

// argScales are the scales of an application's arguments: the current
// scale times the callee's parameter multiplicities. A callee whose type
// is unknown takes its arguments at ω.
func (c *qctx) argScales(t *Term) ([]int, []string) {
	n := len(t.Args) - 1
	scales, whys := make([]int, n), make([]string, n)
	fn := t.Args[0]
	var ty *Term
	callee := "the callee"
	switch fn.Kind {
	case KVar:
		callee = fn.Name
		if _, local := c.mults[fn.Name]; local {
			ty = c.types[fn.Name]
		} else if g, ok := c.k.globalType(fn.Name); ok {
			ty = g
		}
	case KLam:
		ty = &Term{Kind: KPi, Binds: fn.Binds, Args: []*Term{{Kind: KUnit}}}
	}
	i := 0
	for cur := unwrapComputation(ty); i < n && cur != nil && cur.Kind == KPi && len(cur.Args) > 0; cur = unwrapComputation(cur.Args[0]) {
		for _, b := range cur.Binds {
			if i == n {
				break
			}
			scales[i] = scaleMul(c.scale, scaleOf(b.Mult))
			whys[i] = fmt.Sprintf("argument %d of %s is an unrestricted (ω) parameter", i+1, callee)
			if c.scale == scaleMany {
				whys[i] = c.why
			}
			i++
		}
	}
	for ; i < n; i++ {
		scales[i] = scaleMul(c.scale, scaleMany)
		whys[i] = fmt.Sprintf("argument %d of %s is passed to a function of unknown multiplicity", i+1, callee)
		if c.scale == scaleMany {
			whys[i] = c.why
		}
	}
	return scales, whys
}

// walkUsage returns the possible usage states after evaluating t. Branching
// forms return one state per path; the caller checks agreement.
func walkUsage(t *Term, u *usage, c *qctx) ([]*usage, error) {
	if t == nil || u.never {
		return []*usage{u}, nil
	}
	switch t.Kind {
	case KVar:
		m, local := c.mults[t.Name]
		if !local || c.scale == scaleZero {
			return []*usage{u}, nil
		}
		switch m {
		case ir.Erased:
			return nil, typeError(t.Span, "erased variable %s used at runtime", t.Name)
		case ir.Linear:
			if u.borrows[t.Name] {
				return nil, typeError(t.Span, "linear variable %s used while borrowed", t.Name)
			}
			if c.scale == scaleMany {
				return nil, typeError(t.Span, "linear variable %s is duplicated: %s", t.Name, c.why)
			}
			u.counts[t.Name]++
			if u.counts[t.Name] > 1 {
				return nil, typeError(t.Span, "linear variable %s used more than once", t.Name)
			}
		}
		return []*usage{u}, nil
	case KProof, KAssume, KType, KProp, KSProp, KPi, KSigma, KCon, KRefine, KCap, KSess, KGrade, KRow, KSum, KComputation, KGradeAnn, KMult, KLit, KUnit:
		return []*usage{u}, nil
	case KDrop:
		if len(t.Args) == 1 && t.Args[0].Kind == KVar {
			name := t.Args[0].Name
			if c.mults[name] == ir.Linear && c.scale != scaleZero {
				u.counts[name]++
			}
			if u.regions[name] {
				u.resets[name] = true
			}
			return []*usage{u}, nil
		}
		return walkUsage(t.Args[0], u, c)
	case KReset:
		name := t.Name
		if name == "" && len(t.Args) > 0 && t.Args[0].Kind == KVar {
			name = t.Args[0].Name
		}
		if name == "" {
			return nil, typeError(t.Span, "reset without a region")
		}
		if !u.regions[name] {
			return nil, typeError(t.Span, "reset of region %s outside its scope", name)
		}
		u.resets[name] = true
		return []*usage{u}, nil
	case KPerform:
		scales, whys := uniform(c, len(t.Args))
		if op := findOperation(c.k.effects, effectLabelName(t.Name)); op != nil {
			ty := op.Type
			for {
				b, rest, ok := piHead(ty)
				if !ok || !b.Implicit {
					break
				}
				ty = rest
			}
			i := 0
			if len(t.Args) > 0 && t.Args[0].Kind == KVar && isSessionType(c.types[t.Args[0].Name]) {
				if b, _, ok := piHead(ty); !ok || !isSessionType(b.Type) {
					i = 1 // the endpoint a session operation acts on
				}
			}
			for cur := ty; i < len(t.Args) && cur != nil && cur.Kind == KPi && len(cur.Args) > 0; cur = cur.Args[0] {
				for _, b := range cur.Binds {
					if i == len(t.Args) {
						break
					}
					scales[i] = scaleMul(c.scale, scaleOf(b.Mult))
					whys[i] = fmt.Sprintf("argument %d of operation %s is an unrestricted (ω) parameter", i+1, t.Name)
					i++
				}
			}
		}
		states, err := walkSeq(t.Args, scales, whys, []*usage{u}, c)
		if err != nil {
			return nil, err
		}
		if t.Name == "throw" {
			for _, s := range states {
				s.never = true
			}
		}
		return states, nil
	case KApp:
		if len(t.Args) == 0 {
			return []*usage{u}, nil
		}
		if arr, ok := c.borrowedRead(t); ok {
			// A read of a linear array (its length or an element, both
			// words that cannot hold the array) borrows it for the read
			// only: allowed while the array is not yet consumed, and not a
			// consumption.
			if u.counts[arr] > 0 {
				return nil, typeError(t.Span, "linear array %s is read after it was consumed", arr)
			}
			if u.borrows[arr] {
				return nil, typeError(t.Span, "linear variable %s used while borrowed", arr)
			}
			_, args, _ := ArrayCall(t)
			scales, whys := uniform(c, len(args)-1)
			return walkSeq(args[1:], scales, whys, []*usage{u}, c)
		}
		scales, whys := c.argScales(t)
		states, err := walkSeq(t.Args[:1], []int{c.scale}, []string{c.why}, []*usage{u}, c)
		if err != nil {
			return nil, err
		}
		// Two-phase: a linear variable passed as an argument is consumed
		// by the call, after every argument is evaluated, so the other
		// arguments are checked first and may still read it (borrowedRead).
		args := t.Args[1:]
		var early, late []int
		for i, a := range args {
			if a != nil && a.Kind == KVar && c.mults[a.Name] == ir.Linear {
				late = append(late, i)
			} else {
				early = append(early, i)
			}
		}
		for _, group := range [][]int{early, late} {
			ts, ss, ws := make([]*Term, len(group)), make([]int, len(group)), make([]string, len(group))
			for j, i := range group {
				ts[j], ss[j], ws[j] = args[i], scales[i], whys[i]
			}
			if states, err = walkSeq(ts, ss, ws, states, c); err != nil {
				return nil, err
			}
		}
		return states, nil
	case KLet:
		if len(t.Binds) == 0 || len(t.Args) < 2 {
			return nil, typeError(t.Span, "malformed let")
		}
		b := t.Binds[0]
		valueScale := scaleMul(c.scale, scaleOf(b.Mult))
		if b.Mult == ir.Unrestricted && c.scale != scaleZero {
			// An ω let still evaluates its value once; what it binds
			// is linear when it holds a linear resource (below).
			valueScale = c.scale
		}
		before := u.clone()
		states, err := walkUsage(t.Args[0], u, c.with(valueScale, c.why))
		if err != nil {
			return nil, err
		}
		var out []*usage
		for _, s := range states {
			if s.never {
				out = append(out, s)
				continue
			}
			mult := b.Mult
			if mult == ir.Unrestricted && holdsLinear(t.Args[0], b.Type, before, s, c) {
				mult = ir.Linear
			}
			inner := c.bind([]string{b.Name}, []ir.Mult{mult}, []*Term{b.Type})
			saved, had := s.counts[b.Name]
			delete(s.counts, b.Name)
			body, err := walkUsage(t.Args[1], s, inner)
			if err != nil {
				return nil, err
			}
			for _, end := range body {
				if !end.never && mult == ir.Linear && !droppable(b.Type) && c.scale != scaleZero && end.counts[b.Name] != 1 {
					return nil, typeError(t.Span, "linear let binding %s used %d times", b.Name, end.counts[b.Name])
				}
				delete(end.counts, b.Name)
				if had {
					end.counts[b.Name] = saved
				}
				out = append(out, end)
			}
		}
		return out, nil
	case KLam, KNewRegion, KBorrow:
		if len(t.Args) == 0 || len(t.Binds) == 0 {
			return nil, typeError(t.Span, "malformed binder form")
		}
		names := make([]string, len(t.Binds))
		mults := make([]ir.Mult, len(t.Binds))
		types := make([]*Term, len(t.Binds))
		s := u.clone()
		for i, b := range t.Binds {
			names[i], mults[i], types[i] = b.Name, b.Mult, b.Type
			if t.Kind == KNewRegion {
				s.regions[b.Name] = true
			}
			if t.Kind == KBorrow {
				s.borrows[b.Name] = true
			}
			delete(s.counts, b.Name)
		}
		// A closure's body runs once per call; the closure's own scale
		// is the scale of what it captures (a closure captured into an ω
		// position duplicates its linear captures).
		inner := c.bind(names, mults, types)
		if t.Kind == KLam {
			inner.closure = true
		}
		ends, err := walkUsage(t.Args[0], s, inner)
		if err != nil {
			return nil, err
		}
		for _, end := range ends {
			for _, b := range t.Binds {
				if t.Kind == KNewRegion && !end.never && !end.resets[b.Name] {
					return nil, typeError(t.Span, "region %s is not reset", b.Name)
				}
				if t.Kind == KLam && b.Mult == ir.Linear && !droppable(b.Type) && !end.never && end.counts[b.Name] != 1 {
					return nil, typeError(t.Span, "linear parameter %s used %d times (expected exactly once)", b.Name, end.counts[b.Name])
				}
				delete(end.counts, b.Name)
				delete(end.regions, b.Name)
				delete(end.resets, b.Name)
				delete(end.borrows, b.Name)
				if n, ok := u.counts[b.Name]; ok {
					end.counts[b.Name] = n
				}
			}
			if t.Kind == KLam {
				// A closure does not throw when it is built.
				end.never = u.never
			}
		}
		return ends, nil
	case KIf:
		cond, err := walkUsage(t.Args[0], u, c)
		if err != nil {
			return nil, err
		}
		var out []*usage
		for _, s := range cond {
			if s.never {
				out = append(out, s)
				continue
			}
			a, err := walkUsage(t.Args[1], s.clone(), c)
			if err != nil {
				return nil, err
			}
			b, err := walkUsage(t.Args[2], s.clone(), c)
			if err != nil {
				return nil, err
			}
			if err = agreeLinear(append(a, b...), t.Span, c); err != nil {
				return nil, err
			}
			out = append(out, a...)
			out = append(out, b...)
		}
		return out, nil
	case KMatch:
		scrut, err := walkUsage(t.Args[0], u, c)
		if err != nil {
			return nil, err
		}
		// Pattern variables have the scrutinee's multiplicity times their
		// field's: a consumed linear variable hands its linear fields on.
		scrutMult := ir.Unrestricted
		if s := t.Args[0]; s.Kind == KVar && c.mults[s.Name] == ir.Linear {
			scrutMult = ir.Linear
		}
		var out []*usage
		for _, s := range scrut {
			if s.never {
				out = append(out, s)
				continue
			}
			var branchStates []*usage
			for _, cs := range t.Cases {
				var names []string
				var mults []ir.Mult
				var types []*Term
				var scrutTy *Term
				if s := t.Args[0]; s.Kind == KVar {
					scrutTy = c.types[s.Name]
				}
				c.patternMults(cs.Pattern, scrutMult, scrutTy, &names, &mults, &types)
				arm := s.clone()
				for _, n := range names {
					delete(arm.counts, n)
				}
				branches, err := walkUsage(cs.Body, arm, c.bind(names, mults, types))
				if err != nil {
					return nil, err
				}
				for _, end := range branches {
					for i, n := range names {
						if mults[i] == ir.Linear && !droppable(types[i]) && !end.never && c.scale != scaleZero && end.counts[n] != 1 {
							return nil, typeError(cs.Span, "linear pattern variable %s used %d times (expected exactly once)", n, end.counts[n])
						}
						delete(end.counts, n)
						if v, ok := s.counts[n]; ok {
							end.counts[n] = v
						}
					}
				}
				branchStates = append(branchStates, branches...)
			}
			if err = agreeLinear(branchStates, t.Span, c); err != nil {
				return nil, err
			}
			out = append(out, branchStates...)
		}
		return out, nil
	case KHandle:
		// The handler's parameter values (`handle h e… with`) are used
		// once each, before the handled computation.
		starts := []*usage{u}
		if len(t.Args) > 1 && t.Args[1].Kind == KApp && len(t.Args[1].Args) > 1 {
			params := t.Args[1].Args[1:]
			scales, whys := uniform(c, len(params))
			var err error
			if starts, err = walkSeq(params, scales, whys, starts, c); err != nil {
				return nil, err
			}
		}
		var out []*usage
		for _, s := range starts {
			ends, err := walkUsage(t.Args[0], s, c)
			if err != nil {
				return nil, err
			}
			out = append(out, ends...)
		}
		return out, nil
	case KResume:
		u.counts["k"]++
		if c.mults["k"] == ir.Linear && u.counts["k"] > 1 {
			return nil, typeError(t.Span, "linear continuation resumed more than once")
		}
		// The value, then the handler's new parameters (resume … with).
		scales, whys := uniform(c, len(t.Args))
		return walkSeq(t.Args, scales, whys, []*usage{u}, c)
	case KCast, KProj:
		return walkUsage(t.Args[0], u, c)
	case KAtomic, KPrim, KTick, KInl, KInr, KProd:
		scales, whys := uniform(c, len(t.Args))
		return walkSeq(t.Args, scales, whys, []*usage{u}, c)
	}
	return []*usage{u}, nil
}

// borrowedRead recognizes a read of a linear local array: array_len a,
// array_get a i (checked or with a bounds proof), or the prefetch hint
// array_prefetch a i. Outside a closure
// the read is evaluated once, where it stands, whatever the scale of its
// result's use. The release at a
// last read (array_get%last) consumes the array and is not a read.
func (c *qctx) borrowedRead(t *Term) (string, bool) {
	if c.closure {
		return "", false
	}
	name, args, ok := ArrayCall(t)
	if !ok || len(args) == 0 || args[0] == nil || args[0].Kind != KVar || c.mults[args[0].Name] != ir.Linear {
		return "", false
	}
	switch name {
	case "array_len", "array_get", ArrayGetUnchecked, "array_prefetch":
		return args[0].Name, true
	}
	return "", false
}

// holdsLinear reports whether a let's value carries a linear resource: a
// linear variable itself, or a closure, pair, injection, constructor
// application, call or performed operation that consumed one. A call or
// operation hands a consumed resource on through its result unless the
// result is a scalar (Int, Nat, Bool, …), which cannot hold one: the
// result of `h : 1 Qubit -> Qubit` applied to a linear qubit is linear.
func holdsLinear(v *Term, ty *Term, before, after *usage, c *qctx) bool {
	switch v.Kind {
	case KVar, KLam, KProd, KInl, KInr, KCast:
	case KApp, KPerform:
		ctor := v.Kind == KApp && len(v.Args) > 0 && v.Args[0].Kind == KVar && c.k.ctors[v.Args[0].Name] != nil
		if !ctor && scalar(ty) {
			return false
		}
	default:
		return false
	}
	for name, n := range after.counts {
		if n > before.counts[name] && c.mults[name] == ir.Linear {
			return true
		}
	}
	return false
}

// scalar reports whether values of type t are scalars, which carry no
// resource: the numeric, Boolean, character, string and unit types and
// their refinements.
func scalar(t *Term) bool {
	t = typeBase(t)
	for t != nil && t.Kind == KRefine && len(t.Args) > 0 {
		t = typeBase(t.Args[0])
	}
	if t == nil {
		return false
	}
	switch t.Kind {
	case KUnit:
		return true
	case KCon:
		switch t.Name {
		case "Int", "Nat", "Bool", "Float", "Char", "String", "Unit":
			return len(t.Args) == 0
		}
	}
	return false
}

// patternMults lists the variables a pattern binds with their
// multiplicities: a constructor's index variables are erased; a field's
// variable has the scrutinee's multiplicity times the field's.
func (c *qctx) patternMults(p *Pattern, scrut ir.Mult, ty *Term, names *[]string, mults *[]ir.Mult, types *[]*Term) {
	if p == nil {
		return
	}
	switch p.Kind {
	case PatVar:
		*names, *mults, *types = append(*names, p.Name), append(*mults, scrut), append(*types, ty)
	case PatCtor:
		ci := c.k.ctorInfo[p.Name]
		for i, a := range p.Args {
			m, ft := multMul(scrut, ir.Unrestricted), (*Term)(nil)
			switch {
			case i < p.Implicit:
				m = ir.Erased
			case ci != nil && i-p.Implicit < len(ci.fields):
				f := ci.fields[i-p.Implicit]
				m, ft = multMul(scrut, f.Mult), f.Type
			}
			c.patternMults(a, m, ft, names, mults, types)
		}
	default:
		for _, a := range p.Args {
			c.patternMults(a, multMul(scrut, ir.Unrestricted), nil, names, mults, types)
		}
	}
}

func multMul(a, b ir.Mult) ir.Mult {
	switch scaleMul(scaleOf(a), scaleOf(b)) {
	case scaleZero:
		return ir.Erased
	case scaleOne:
		return ir.Linear
	}
	return ir.Unrestricted
}

// agreeLinear requires every returning path to consume each linear
// resource that cannot be dropped equally; paths that throw agree with
// anything.
func agreeLinear(states []*usage, span ir.Span, c *qctx) error {
	var first *usage
	for _, s := range states {
		if s.never {
			continue
		}
		if first == nil {
			first = s
			continue
		}
		keys := map[string]bool{}
		for k := range s.counts {
			keys[k] = true
		}
		for k := range first.counts {
			keys[k] = true
		}
		list := make([]string, 0, len(keys))
		for k := range keys {
			list = append(list, k)
		}
		sort.Strings(list)
		for _, k := range list {
			if first.counts[k] != s.counts[k] && !droppable(c.types[k]) {
				return typeError(span, "linear resource %s has inconsistent usage across branches (%d vs %d)", k, first.counts[k], s.counts[k])
			}
		}
	}
	return nil
}

// checkCapabilities enforces the no-ambient-authority rule: privileged effect
// operations require a linear capability parameter carrying the right.
type capability struct {
	Resource string
	Role     string
	Rights   string
	Holder   string
}

func parseCapability(text string) (capability, bool) {
	if !strings.HasPrefix(text, "cap<") || !strings.HasSuffix(text, ">") {
		return capability{}, false
	}
	parts := splitCapArgs(strings.TrimSuffix(strings.TrimPrefix(text, "cap<"), ">"))
	if len(parts) < 2 {
		return capability{}, false
	}
	return capability{Resource: parts[0], Role: strings.TrimSpace(parts[1]), Rights: strings.TrimSpace(parts[len(parts)-1])}, true
}

func splitCapArgs(s string) []string {
	var out []string
	depth := 0
	start := 0
	for i, r := range s {
		switch r {
		case '(', '<':
			depth++
		case ')', '>':
			depth--
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	out = append(out, strings.TrimSpace(s[start:]))
	return out
}

var privilegedEffects = map[string]string{
	"io": "W", "net<S>": "X", "alloc<R>": "W", "atom<L>": "W",
	"enclave<A,I>": "X", "shader<Stage,G,U>": "X", "agent_action<C,P>": "X",
	"crypto_protocol<M,A>": "X", "hls<T,A>": "X", "storage<C,L,S>": "W",
	"qos<QoS>": "X", "reliability<R>": "X", "stm<I,C>": "W",
	"transaction<I,L>": "W", "temporal<LTL>": "R", "tla<Spec>": "R",
}

func capabilityRights(cap capability) string {
	if cap.Rights == "" {
		return "R"
	}
	return strings.ToUpper(cap.Rights)
}

func checkCapabilities(d *Decl, globals map[string]*Decl) error {
	caps := map[string]capability{}
	for _, b := range d.Params {
		text := ""
		if b.Type != nil {
			text = b.Type.Name
			for _, a := range b.Type.Args {
				text += "<" + a.Name + ">"
			}
		}
		if c, ok := parseCapability(text); ok {
			c.Holder = b.Name
			caps[c.Resource] = c
		}
	}
	holdsSBI := slices.ContainsFunc(d.Params, func(b *Binding) bool {
		return b.Type != nil && b.Type.Kind == KCap && b.Type.Name == "SBI"
	})
	var walk func(*Term) error
	walk = func(t *Term) error {
		if t == nil {
			return nil
		}
		if t.Kind == KApp && len(t.Args) > 0 && t.Args[0].Kind == KVar && (t.Args[0].Name == "sbi_call" || t.Args[0].Name == "sbi_value") && !holdsSBI {
			return typeError(t.Span, "%s requires a cap<SBI> parameter (no ambient authority)", t.Args[0].Name)
		}
		if t.Kind == KPerform || (t.Kind == KPrim && (strings.HasPrefix(t.Name, "syscall") || strings.HasPrefix(t.Name, "mmio"))) {
			need := privilegedEffects[effectLabelName(t.Name)]
			if need == "" && t.Kind == KPrim {
				need = "X"
			}
			if need != "" && len(caps) == 0 {
				return typeError(t.Span, "effect %s requires a capability argument (no ambient authority)", t.Name)
			}
			for _, c := range caps {
				rights := capabilityRights(c)
				if need == "X" && !strings.Contains(rights, "X") {
					return typeError(t.Span, "capability %s does not grant execute authority for %s", c.Resource, t.Name)
				}
				if need == "W" && !strings.Contains(rights, "W") {
					return typeError(t.Span, "capability %s does not grant write authority for %s", c.Resource, t.Name)
				}
				if c.Role == "val" && need != "R" {
					return typeError(t.Span, "role val is immutable and cannot authorize %s", t.Name)
				}
			}
		}
		for _, a := range t.Args {
			if err := walk(a); err != nil {
				return err
			}
		}
		for _, c := range t.Cases {
			if err := walk(c.Body); err != nil {
				return err
			}
		}
		return nil
	}
	return walk(d.Body)
}

func capabilityDescription(b *Binding) string {
	if b == nil || b.Type == nil {
		return ""
	}
	return fmt.Sprintf("%s: %s", b.Name, b.Type.String())
}

// checkBorrowEscape rejects a borrow whose view outlives it: the view's
// region tag (the borrowed variable) may not occur in the body's type, and
// the value the body returns may not be the view or contain it, directly
// or captured by a closure.
func checkBorrowEscape(k *kenv, t *Term, ty *Term) error {
	view := t.Binds[0].Name
	if mentions(unwrapComputation(ty), view) || containsCon(ty, "View") {
		return typeError(t.Span, "borrowed view %s escapes its borrow through the result type %s", view, ty)
	}
	if escapes(k, t.Args[0], view) {
		return typeError(t.Span, "borrowed view %s escapes its borrow: the borrow's value refers to it", view)
	}
	return nil
}

func containsCon(t *Term, name string) bool {
	if t == nil {
		return false
	}
	if t.Kind == KCon && t.Name == name {
		return true
	}
	for _, a := range t.Args {
		if containsCon(a, name) {
			return true
		}
	}
	for _, b := range t.Binds {
		if containsCon(b.Type, name) {
			return true
		}
	}
	return false
}

// escapes reports whether the value of t can be or contain the view.
func escapes(k *kenv, t *Term, view string) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case KVar:
		return t.Name == view
	case KLam:
		free := map[string]bool{}
		freeNames(t, free)
		return free[view]
	case KLet:
		if len(t.Args) == 2 && len(t.Binds) > 0 {
			if t.Binds[0].Name == view {
				return false
			}
			if escapes(k, t.Args[0], view) {
				// The value is bound; it escapes if the body returns it.
				return escapes(k, t.Args[1], view) || escapes(k, t.Args[1], t.Binds[0].Name)
			}
			return escapes(k, t.Args[1], view)
		}
	case KIf:
		return len(t.Args) == 3 && (escapes(k, t.Args[1], view) || escapes(k, t.Args[2], view))
	case KMatch:
		for _, c := range t.Cases {
			if !patternBinds(c.Pattern, view) && escapes(k, c.Body, view) {
				return true
			}
		}
		return false
	case KProd, KInl, KInr, KCast, KAtomic:
		for _, a := range t.Args {
			if escapes(k, a, view) {
				return true
			}
		}
		return false
	case KApp:
		// An application can return or store what it is given: the view
		// escapes through an argument when the result's type can hold it
		// (a constructor stores its arguments; a function may return a
		// closure capturing them) or when the call has effects (it may put
		// the view into state or a shared cell).
		for _, a := range t.Args[1:] {
			if !escapes(k, a, view) {
				continue
			}
			if len(appRow(t).Labels) > 0 || appRow(t).Tail != "" || k.canHoldView(t.Type, map[string]bool{}) {
				return true
			}
		}
	}
	return false
}

// appRow is the effect row of an application: its own row and the latent
// row of the function type it applies.
func appRow(t *Term) Row {
	r := t.Effect
	if len(t.Args) > 0 && t.Args[0] != nil {
		if pi := unwrapComputation(t.Args[0].Type); pi != nil && pi.Kind == KPi {
			r = rowUnion(r, latentRow(pi))
		}
	}
	return r
}

// canHoldView reports whether a value of type ty can contain a view:
// View itself, a function or closure (it may capture one), a type
// variable or an unknown type, or data whose constructor fields can,
// transitively, with the family's parameters instantiated. Scalars,
// strings, arrays of words and data built only from them cannot.
func (k *kenv) canHoldView(ty *Term, seen map[string]bool) bool {
	ty = unwrapComputation(ty)
	if ty == nil {
		return true
	}
	switch ty.Kind {
	case KRefine:
		return len(ty.Args) == 0 || k.canHoldView(ty.Args[0], seen)
	case KSum, KSigma:
		for _, a := range ty.Args {
			if k.canHoldView(a, seen) {
				return true
			}
		}
		for _, b := range ty.Binds {
			if k.canHoldView(b.Type, seen) {
				return true
			}
		}
		return false
	case KCon:
	default:
		return true
	}
	switch ty.Name {
	case "View":
		return true
	case "Int", "Nat", "Bool", "Unit", "Never", "String", "Float", "Bytes", "FD":
		return false
	case "Array", "Matrix":
		// Arrays hold words (an element type, when given, is checked).
		for _, a := range ty.Args {
			if k.canHoldView(a, seen) {
				return true
			}
		}
		return false
	}
	info := k.data[ty.Name]
	if info == nil {
		return true
	}
	key := ty.String()
	if seen[key] {
		return false // a recursive occurrence adds nothing new
	}
	seen[key] = true
	for _, cn := range info.ctors {
		ci := k.ctorInfo[cn]
		if ci == nil {
			return true
		}
		sub := map[string]*Term{}
		for i, p := range info.params {
			if p < len(ty.Args) && i < len(ci.params) {
				sub[ci.params[i].Name] = ty.Args[p]
			}
		}
		for _, f := range ci.fields {
			ft := f.Type
			if len(sub) > 0 {
				ft = subst(ft, sub)
			}
			if k.canHoldView(ft, seen) {
				return true
			}
		}
	}
	return false
}

// droppable reports whether a linear value of type t can be reclaimed where
// a path stops using it: data and arrays can, while capabilities, session
// endpoints, regions and values of unknown type must be consumed.
func droppable(t *Term) bool {
	t = unwrapComputation(t)
	if t == nil {
		return false
	}
	switch t.Kind {
	case KCap, KSess:
		return false
	case KCon:
		return t.Name != "Region"
	}
	return true
}
