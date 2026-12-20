package compiler

import (
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/core"
)

// evalCtx is the state of compile-time evaluation: local values and the
// module's declarations. Effects are lowered before evaluation
// (core.LowerEffects), so handlers are ordinary data, calls and cells.
type evalCtx struct {
	env   map[string]cval
	funcs map[string]*core.Decl
	ctors map[string]bool
	steps *int // shared by every context of one evaluation
}

// cval is a compile-time value: a machine word, or a constructed object
// (data constructor, pair, injection or array) by reference.
type cval struct {
	n   uint64
	obj *cobj
}

type cobj struct {
	ctor   string // "" for an array
	fields []cval
}

// The constructors of compile-time pairs and injections. No data
// constructor can be named so: inl and inr are keywords, and "(,)" is not
// an identifier.
const (
	pairObj = "(,)"
	inlObj  = "inl"
	inrObj  = "inr"
)

// structuralCtor is the constructor of a pair (KProd) or an injection
// (KInl, KInr).
func structuralCtor(k core.TermKind) string {
	switch k {
	case core.KInl:
		return inlObj
	case core.KInr:
		return inrObj
	}
	return pairObj
}

// maxEvalSteps bounds compile-time evaluation; a longer computation is
// left to run time.
const maxEvalSteps = 1 << 16

func newEvalCtx(md core.ModuleData) *evalCtx {
	ctx := &evalCtx{env: map[string]cval{}, funcs: map[string]*core.Decl{}, ctors: map[string]bool{}, steps: new(int)}
	for i := range md.Decls {
		d := &md.Decls[i]
		ctx.funcs[d.Name] = d
		for _, c := range d.Ctors {
			ctx.ctors[c.Name] = true
		}
	}
	return ctx
}

// lowerEffectsFor lowers md's effect handlers from its native roots: the
// exported functions of a library (markSeparate), else the entry.
func lowerEffectsFor(md core.ModuleData) (core.ModuleData, error) {
	root, ok := backend.EffectRoot(md)
	if !ok {
		return md, nil
	}
	lowered, _, err := core.LowerEffects(md, root)
	return lowered, err
}

// lowerConstants evaluates every closed declaration of the effect-lowered
// module md at compile time with the semantics of native code
// (backend.EvalPrimitive): a declaration whose evaluation would trap, run
// too long or perform a native operation is not constant. The backend uses
// these results as facts.
func lowerConstants(md core.ModuleData) map[string]uint64 {
	out := map[string]uint64{}
	for i := range md.Decls {
		d := &md.Decls[i]
		if d.Body == nil || len(d.Params) != 0 {
			continue
		}
		if value, ok := evalCoreConst(d.Body, newEvalCtx(md), 0); ok {
			out[d.Name] = value
		}
	}
	return out
}

// evalCoreConst evaluates t to a machine word.
func evalCoreConst(t *core.Term, ctx *evalCtx, depth int) (uint64, bool) {
	v, ok := evalValue(t, ctx, depth)
	if !ok || v.obj != nil {
		return 0, false
	}
	return v.n, true
}

func word(n uint64) cval { return cval{n: n} }

func evalValue(t *core.Term, ctx *evalCtx, depth int) (cval, bool) {
	if t == nil || depth > 256 {
		return cval{}, false
	}
	if ctx.steps != nil {
		if *ctx.steps++; *ctx.steps > maxEvalSteps {
			return cval{}, false
		}
	}
	switch t.Kind {
	case core.KLit:
		switch t.Name {
		case "int", "nat":
			return word(t.Value), true
		case "bool":
			if strings.EqualFold(t.Text, "true") {
				return word(1), true
			}
			return word(0), true
		}
		return cval{}, false
	case core.KVar:
		if v, ok := ctx.env[t.Name]; ok {
			return v, true
		}
		if ctx.ctors[t.Name] {
			return cval{obj: &cobj{ctor: t.Name}}, true
		}
		return cval{}, false
	case core.KUnit:
		return word(0), true
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			return cval{}, false
		}
		v, ok := evalValue(t.Args[0], ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		return evalValue(t.Args[1], ctx.bind(t.Binds[0].Name, v), depth+1)
	case core.KIf:
		if len(t.Args) != 3 {
			return cval{}, false
		}
		c, ok := evalCoreConst(t.Args[0], ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		if c != 0 {
			return evalValue(t.Args[1], ctx, depth+1)
		}
		return evalValue(t.Args[2], ctx, depth+1)
	case core.KMatch:
		if len(t.Args) != 1 {
			return cval{}, false
		}
		s, ok := evalValue(t.Args[0], ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		for _, c := range t.Cases {
			if c == nil {
				return cval{}, false
			}
			env, matched, ok := matchConst(c.Pattern, s, ctx)
			if !ok {
				return cval{}, false
			}
			if matched {
				return evalValue(c.Body, env, depth+1)
			}
		}
		return cval{}, false
	case core.KApp:
		return evalApp(t, ctx, depth)
	case core.KPrim:
		if len(t.Args) != 2 {
			return cval{}, false
		}
		a, ok := evalCoreConst(t.Args[0], ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		b, ok := evalCoreConst(t.Args[1], ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		n, ok := backend.EvalPrimitive(t.Name, a, b)
		return word(n), ok
	case core.KProd, core.KInl, core.KInr:
		fields := make([]cval, len(t.Args))
		for i, a := range t.Args {
			v, ok := evalValue(a, ctx, depth+1)
			if !ok {
				return cval{}, false
			}
			fields[i] = v
		}
		return cval{obj: &cobj{ctor: structuralCtor(t.Kind), fields: fields}}, true
	case core.KProj:
		if len(t.Args) != 1 {
			return cval{}, false
		}
		v, ok := evalValue(t.Args[0], ctx, depth+1)
		if !ok || v.obj == nil || v.obj.ctor != pairObj || t.Value < 1 || t.Value > 2 {
			return cval{}, false
		}
		return v.obj.fields[t.Value-1], true
	}
	return cval{}, false
}

func (ctx *evalCtx) bind(name string, v cval) *evalCtx {
	child := *ctx
	child.env = make(map[string]cval, len(ctx.env)+1)
	for k, x := range ctx.env {
		child.env[k] = x
	}
	child.env[name] = v
	return &child
}

// matchConst matches v against p, returning the extended context.
func matchConst(p *core.Pattern, v cval, ctx *evalCtx) (*evalCtx, bool, bool) {
	if p == nil {
		return ctx, false, false
	}
	switch p.Kind {
	case core.PatWildcard:
		return ctx, true, true
	case core.PatVar:
		if ctx.ctors[p.Name] {
			return ctx, v.obj != nil && v.obj.ctor == p.Name, v.obj != nil
		}
		return ctx.bind(p.Name, v), true, true
	case core.PatLiteral:
		var want uint64
		switch p.Lit {
		case "true":
			want = 1
		case "false", "()":
		default:
			n, err := strconv.ParseInt(p.Lit, 0, 64)
			if err != nil {
				return ctx, false, false
			}
			want = uint64(n)
		}
		if v.obj != nil {
			return ctx, false, false
		}
		return ctx, v.n == want, true
	case core.PatCtor:
		return matchFieldsConst(p.Name, p.Args[p.Implicit:], v, ctx)
	case core.PatTuple:
		return matchFieldsConst(pairObj, p.Args, v, ctx)
	case core.PatInl:
		return matchFieldsConst(inlObj, p.Args, v, ctx)
	case core.PatInr:
		return matchFieldsConst(inrObj, p.Args, v, ctx)
	}
	return ctx, false, false
}

// matchFieldsConst matches v against the constructor ctor with field
// patterns args.
func matchFieldsConst(ctor string, args []*core.Pattern, v cval, ctx *evalCtx) (*evalCtx, bool, bool) {
	if v.obj == nil || v.obj.ctor == "" {
		return ctx, false, false
	}
	if v.obj.ctor != ctor {
		return ctx, false, true
	}
	if len(args) != len(v.obj.fields) {
		return ctx, false, false
	}
	for i, a := range args {
		next, matched, ok := matchConst(a, v.obj.fields[i], ctx)
		if !ok || !matched {
			return ctx, matched, ok
		}
		ctx = next
	}
	return ctx, true, true
}

// evalApp evaluates a call of a declared function, a constructor, or an
// array builtin.
func evalApp(t *core.Term, ctx *evalCtx, depth int) (cval, bool) {
	if len(t.Args) == 0 || t.Args[0].Kind != core.KVar {
		return cval{}, false
	}
	name := t.Args[0].Name
	argTerms := t.Args[1:]
	if _, rt, ok := core.ArrayCall(t); ok {
		argTerms = rt // without the erased element type
	}
	args := make([]cval, 0, len(argTerms))
	for _, a := range argTerms {
		v, ok := evalValue(a, ctx, depth+1)
		if !ok {
			return cval{}, false
		}
		args = append(args, v)
	}
	if d := ctx.funcs[name]; d != nil && d.Body != nil {
		if len(d.Params) != len(args) {
			return cval{}, false
		}
		callee := *ctx
		callee.env = make(map[string]cval, len(args))
		for i, p := range d.Params {
			callee.env[p.Name] = args[i]
		}
		return evalValue(d.Body, &callee, depth+1)
	}
	if ctx.ctors[name] {
		return cval{obj: &cobj{ctor: name, fields: args}}, true
	}
	index := func(a cval, i cval) (int, bool) {
		if a.obj == nil || a.obj.ctor != "" || i.obj != nil || i.n >= uint64(len(a.obj.fields)) {
			return 0, false
		}
		return int(i.n), true
	}
	switch name {
	case "array_new":
		if len(args) != 2 || args[0].obj != nil || args[0].n > 1<<16 {
			return cval{}, false
		}
		fields := make([]cval, args[0].n)
		for i := range fields {
			fields[i] = args[1]
		}
		return cval{obj: &cobj{fields: fields}}, true
	case core.ArrayGetUnchecked, core.ArrayGetLast, core.ArrayGetLastUnchecked, "array_get":
		if len(args) != 2 {
			return cval{}, false
		}
		i, ok := index(args[0], args[1])
		if !ok {
			return cval{}, false
		}
		return args[0].obj.fields[i], true
	case core.ArraySetInPlaceUnchecked, core.ArraySetInPlace:
		if len(args) != 3 {
			return cval{}, false
		}
		i, ok := index(args[0], args[1])
		if !ok {
			return cval{}, false
		}
		args[0].obj.fields[i] = args[2]
		return args[0], true
	case "array_len":
		if len(args) != 1 || args[0].obj == nil || args[0].obj.ctor != "" {
			return cval{}, false
		}
		return word(uint64(len(args[0].obj.fields))), true
	}
	return cval{}, false
}
