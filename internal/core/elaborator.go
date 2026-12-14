package core

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/syntax"
)

type elaborator struct {
	file    hash.Hash
	nextID  ir.NodeID
	globals map[string]*Term
	effects map[string][]*Op
	// ownEffects are the effects the module itself declares: their
	// operations win over an imported effect's of the same name.
	ownEffects  map[string]bool
	ctors       map[string]*Term
	types       map[string]*Term
	protocols   map[string]*sessionType
	decls       map[string]*Decl
	budget      uint64
	obligations []Obligation
	certs       []Certificate
	md          ModuleData
	aliases     map[string]string // import alias → module path
	linked      map[string]bool   // imported declarations by name and kind
	handlerOps  map[string]map[string]bool
	dataDecls   map[string]*Decl // elaborated data declarations
	data        map[string]*dataInfo
	ctorInfo    map[string]*ctorInfo
	rowExpect   Row // the declared row of the declaration being elaborated
	// Structures, classes and instances (structures.go).
	projDecls     map[string][]Decl                    // a structure's generated projections
	methods       map[string]string                    // class method → its projection
	classDefaults map[string]map[string]*syntax.Clause // class → method → default
	instances     []*instanceInfo                      // the instance table, in declaration order
	instanceOf    map[*syntax.Decl]*instanceInfo
	// Imports (modules.go).
	local     map[string]bool   // names declared by the module itself
	open      map[string]string // short name → qualified, of opened modules ("" when two define it)
	eager     map[string]bool   // linked declarations the module keeps whatever it uses
	lazyDecls []Decl            // the prelude's declarations, kept where reached
	// metas holds the metavariables of the outermost application being
	// elaborated; nested applications share it, so an argument's
	// implicit arguments are solved by its parameter's type.
	metas *metaStore
	// clause is the handler clause being elaborated (evidence_elab.go).
	clause *clauseScope
	// effectParams are each effect's parameters (evidence_elab.go).
	effectParams map[string][]*Binding
}

// Elaborate parses and elaborates source bytes into a kernel-checkable CORE
// module. Every generated obligation carries an in-process certificate that
// Check re-verifies before admission.
func Elaborate(src []byte, file hash.Hash) (ir.Module, error) {
	return elaborateModule(src, file, nil, nil)
}

func elaborateModule(src []byte, file hash.Hash, resolve Resolver, stack []string) (ir.Module, error) {
	f, err := syntax.Parse(src, file)
	if err != nil {
		return ir.Module{}, err
	}
	return elaborateParsed(f, resolve, stack)
}

func elaborateParsed(f *syntax.File, resolve Resolver, stack []string) (ir.Module, error) {
	flattenMutual(f)
	if err := syntax.Expand(f); err != nil {
		return ir.Module{}, err
	}
	e := &elaborator{
		file:    f.FileHash,
		globals: map[string]*Term{}, effects: map[string][]*Op{},
		ctors: map[string]*Term{}, types: map[string]*Term{},
		protocols: map[string]*sessionType{}, decls: map[string]*Decl{},
		md:      ModuleData{Version: 1, Module: f.Module, Source: f.FileHash, Spans: f.Spans},
		aliases: map[string]string{}, linked: map[string]bool{},
		handlerOps: map[string]map[string]bool{}, effectParams: map[string][]*Binding{},
		dataDecls: map[string]*Decl{}, data: map[string]*dataInfo{}, ctorInfo: map[string]*ctorInfo{},
		projDecls: map[string][]Decl{}, methods: map[string]string{},
		classDefaults: map[string]map[string]*syntax.Clause{}, instanceOf: map[*syntax.Decl]*instanceInfo{},
		local: map[string]bool{}, open: map[string]string{}, eager: map[string]bool{},
	}
	if err := e.importAll(f, resolve, stack); err != nil {
		return ir.Module{}, err
	}
	if err := e.registerAll(f); err != nil {
		return ir.Module{}, err
	}
	for i := range f.Decls {
		sd := &f.Decls[i]
		decls, err := e.elabDecls(sd)
		if err != nil {
			name := sd.Name
			if inst := e.instanceOf[sd]; inst != nil {
				name = inst.name
			}
			return ir.Module{}, fmt.Errorf("core: declaration %s: %w", name, err)
		}
		for _, coreDecl := range decls {
			if err := e.admit(coreDecl); err != nil {
				return ir.Module{}, fmt.Errorf("core: declaration %s: %w", coreDecl.Name, err)
			}
		}
	}
	e.keepReached()
	// Verification conditions are generated once every declaration's
	// signature (with its inferred effect row) is final: they must be the
	// ones Check derives from the finished module.
	fns := map[string]*Decl{}
	for i := range e.md.Decls {
		if d := &e.md.Decls[i]; d.Kind == "fn" || d.Kind == "research" {
			fns[d.Name] = d
		}
	}
	for i := range e.md.Decls {
		if d := &e.md.Decls[i]; d.Body != nil || len(d.Clauses) != 0 {
			if err := e.verifyBody(d, fns); err != nil {
				return ir.Module{}, fmt.Errorf("core: declaration %s: %w", d.Name, err)
			}
		}
	}
	e.md.Obligations = e.obligations
	e.md.Certificates = e.certs
	data := Encode(e.md)
	return ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}, nil
}

// flattenMutual replaces each `mutual … end` block by its declarations:
// declarations may refer to each other anywhere in a module, and the
// kernel finds the mutually recursive groups (termination.go) and the
// mutually inductive blocks (data.go) itself.
func flattenMutual(f *syntax.File) {
	if !slices.ContainsFunc(f.Decls, func(d syntax.Decl) bool { return d.Kind == syntax.DeclMutual }) {
		return
	}
	var out []syntax.Decl
	for _, d := range f.Decls {
		if d.Kind == syntax.DeclMutual {
			out = append(out, d.Where...)
		} else {
			out = append(out, d)
		}
	}
	f.Decls = out
}

// elabDecls elaborates one source declaration into its CORE declarations:
// a structure is its data type and projections, an instance its methods
// and itself.
func (e *elaborator) elabDecls(sd *syntax.Decl) ([]Decl, error) {
	switch sd.Kind {
	case syntax.DeclStructure, syntax.DeclClass:
		dd, err := e.structureData(sd)
		if err != nil {
			return nil, err
		}
		d, err := e.elabDecl(*dd)
		if err != nil {
			return nil, err
		}
		out := append([]Decl{d}, e.projDecls[sd.Name]...)
		if sd.Kind == syntax.DeclClass {
			defaults, err := e.elabDefaults(sd)
			if err != nil {
				return nil, err
			}
			out = append(out, defaults...)
		}
		return out, nil
	case syntax.DeclInstance:
		return e.elabInstance(sd)
	}
	d, err := e.elabDecl(*sd)
	if err != nil {
		return nil, err
	}
	return []Decl{d}, nil
}

// admit checks an elaborated declaration's coverage and adds it to the
// module.
func (e *elaborator) admit(coreDecl Decl) error {
	if coreDecl.Body != nil {
		diags, err := checkCoverage(e.env(), &coreDecl)
		if err != nil {
			return err
		}
		e.md.Diagnostics = append(e.md.Diagnostics, diags...)
	}
	if coreDecl.Name != "" {
		e.decls[coreDecl.Name] = &coreDecl
		if (coreDecl.Kind == "fn" || coreDecl.Kind == "research") && coreDecl.Body != nil {
			// Later callers see the inferred effect row and grade.
			e.globals[coreDecl.Name] = signatureOf(&coreDecl)
		}
	}
	e.md.Decls = append(e.md.Decls, coreDecl)
	return nil
}

func (e *elaborator) node(kind TermKind, span ir.Span) *Term {
	e.nextID++
	return &Term{ID: e.nextID, Span: span, Kind: kind}
}

func (e *elaborator) env() *kenv {
	return &kenv{globals: e.globals, effects: e.effects, ctors: e.ctors, file: e.file,
		defs: e.decls, data: e.data, ctorInfo: e.ctorInfo}
}

// registerAll declares every declaration of a module before any body is
// elaborated, in dependency layers, so declarations may refer to each
// other in any order:
//
//  1. data heads: each family's telescope and universe (data, structures,
//     classes);
//  2. effect headers: parameters and operation labels, which is all a row
//     needs;
//  3. type aliases, then constructors, structure projections and class
//     methods (field types may name any family, alias and effect);
//  4. effect operation types, function signatures, protocols, handlers
//     and measures (they may name any type and class);
//  5. instances (their headers are class applications).
func (e *elaborator) registerAll(f *syntax.File) error {
	var data, structures []*syntax.Decl
	for i := range f.Decls {
		switch f.Decls[i].Kind {
		case syntax.DeclData:
			data = append(data, &f.Decls[i])
		case syntax.DeclStructure, syntax.DeclClass:
			dd, err := e.structureData(&f.Decls[i])
			if err != nil {
				return err
			}
			data = append(data, dd)
			structures = append(structures, &f.Decls[i])
		}
	}
	if err := e.registerDataHeads(data); err != nil {
		return err
	}
	for i := range f.Decls {
		if d := &f.Decls[i]; d.Kind == syntax.DeclEffect {
			if err := e.declareEffect(d); err != nil {
				return err
			}
		}
	}
	for i := range f.Decls {
		if d := &f.Decls[i]; d.Kind == syntax.DeclType {
			ty, err := e.elabType(d.Result, e.env(), map[string]bool{})
			if err != nil {
				return err
			}
			e.types[d.Name] = ty
			e.globals[d.Name] = ty
		}
	}
	if err := e.registerDataCtors(data); err != nil {
		return err
	}
	for _, sd := range structures {
		projs, err := e.projections(sd.Name)
		if err != nil {
			return err
		}
		e.projDecls[sd.Name] = projs
		if sd.Kind == syntax.DeclClass {
			if err := e.registerClass(sd); err != nil {
				return err
			}
		}
	}
	for i := range f.Decls {
		d := &f.Decls[i]
		switch d.Kind {
		case syntax.DeclEffect:
			if err := e.elabEffectOps(d); err != nil {
				return err
			}
		case syntax.DeclFn, syntax.DeclResearch, syntax.DeclTheorem, syntax.DeclLemma, syntax.DeclLaw:
			sig, err := e.signature(d)
			if err != nil {
				return err
			}
			e.globals[d.Name] = sig
		case syntax.DeclProtocol:
			fields := map[string]*sessionType{}
			for _, field := range d.Fields {
				text := field.Name
				if field.Type != nil && field.Type.Name != "" {
					text = field.Type.Name
				}
				s, err := parseSession(text)
				if err != nil {
					return typeError(field.Span, "invalid protocol field %s: %v", field.Name, err)
				}
				fields[field.Name] = s
			}
			for name, s := range fields {
				e.protocols[name] = s
			}
			e.globals[d.Name] = &Term{Kind: KSess, Name: d.Name}
		case syntax.DeclHandler:
			if !isInterruptHandler(d) {
				e.registerHandler(d)
			}
		case syntax.DeclMeasure:
			ty, err := e.elabType(d.Result, e.env(), map[string]bool{})
			if err != nil {
				return err
			}
			e.globals[d.Name] = ty
		}
	}
	for i := range f.Decls {
		if d := &f.Decls[i]; d.Kind == syntax.DeclInstance {
			if err := e.registerInstance(d); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *elaborator) signature(d *syntax.Decl) (*Term, error) {
	binds, k, err := e.declBinders(d, e.env())
	if err != nil {
		return nil, err
	}
	locals := map[string]bool{}
	result, err := e.elabType(d.Result, k, locals)
	if err != nil {
		return nil, err
	}
	if result == nil {
		result = unitType()
	}
	theorem := d.Kind == syntax.DeclTheorem || d.Kind == syntax.DeclLemma || d.Kind == syntax.DeclLaw
	row := e.elabRowOrEmpty(d.Effect)
	if d.Effect == nil && result.Kind == KComputation {
		row = result.Effect // `: T ! row`
	}
	// The row and grade are latent at the last argument: a partial
	// application performs nothing (latentRow).
	for i := len(binds) - 1; i >= 0; i-- {
		pi := e.node(KPi, binds[i].Span)
		pi.Binds = []*Binding{binds[i]}
		pi.Args = []*Term{result}
		if !theorem && i == len(binds)-1 {
			pi.Effect, pi.Grade = row, e.elabGradeOrZero(d.Grade)
		}
		pi.Type = &Term{Kind: KType}
		result = pi
	}
	if len(binds) == 0 && !theorem {
		result.Effect = row
		result.Grade = e.elabGradeOrZero(d.Grade)
	}
	return result, nil
}

func (e *elaborator) elabDecl(sd syntax.Decl) (Decl, error) {
	d := Decl{Kind: strings.ToLower(sd.Kind.String()), Name: sd.Name, Span: sd.Span, Modifiers: append([]string(nil), sd.Modifiers...)}
	for _, c := range sd.Contracts {
		if c.Kind == syntax.ContractProofBudget {
			d.ProofBudget, _ = strconv.ParseUint(c.Text, 10, 64)
		}
	}
	e.budget = d.ProofBudget
	for _, a := range sd.Attributes {
		// Each argument of @[a, b(1, 2)] is one attribute: "a", "b(1,2)".
		for _, arg := range a.Args {
			text := arg.Name
			if len(arg.Values) > 0 {
				text += "(" + strings.Join(arg.Values, ",") + ")"
			}
			d.Attributes = append(d.Attributes, text)
		}
	}
	locals := map[string]bool{}
	params, k, err := e.declBinders(&sd, e.env())
	if err != nil {
		return d, err
	}
	d.Params = params
	result, err := e.elabType(sd.Result, k, locals)
	if err != nil {
		return d, err
	}
	d.Result = result
	d.Effect = e.elabRowOrEmpty(sd.Effect)
	d.Grade = e.elabGradeOrZero(sd.Grade)
	for _, c := range sd.Contracts {
		cc, err := e.elabContract(&c, k, locals)
		if err != nil {
			return d, err
		}
		d.Contracts = append(d.Contracts, cc)
	}

	switch sd.Kind {
	case syntax.DeclEffect:
		d.Kind = "effect"
		d.Ops = e.effects[sd.Name]
	case syntax.DeclData:
		dd := e.dataDecls[sd.Name]
		d.Kind, d.Params, d.Result, d.Ctors = "data", dd.Params, dd.Result, dd.Ctors
		if err := checkData(e.env(), &d); err != nil {
			return d, err
		}
	case syntax.DeclProtocol:
		d.Kind = "protocol"
		for _, f := range sd.Fields {
			// A protocol field is a session type, kept as its text.
			text := f.Name
			if f.Type != nil && f.Type.Name != "" {
				text = f.Type.Name
			}
			if _, err := parseSession(text); err != nil {
				return d, typeError(f.Span, "invalid session %s: %v", f.Name, err)
			}
			d.Fields = append(d.Fields, &Field{Name: f.Name, Type: &Term{Kind: KSess, Name: text, Span: f.Span}, Span: f.Span})
		}
		if err = checkSessionProtocol(&d); err != nil {
			return d, err
		}
	case syntax.DeclHandler:
		if isInterruptHandler(&sd) {
			if err := e.elabInterruptHandler(&d, &sd, k); err != nil {
				return d, err
			}
			break
		}
		d.Kind = "handler"
		if err := e.elabHandlerClauses(&d, &sd, k); err != nil {
			return d, err
		}
	case syntax.DeclTheorem, syntax.DeclLemma, syntax.DeclLaw:
		d.Kind = strings.ToLower(sd.Kind.String())
		if err = e.elabTheorem(&d, k, &sd); err != nil {
			return d, err
		}
	default:
		if sd.Body != nil {
			e.rowExpect = d.Effect
			if sd.Effect == nil && d.Result != nil && d.Result.Kind == KComputation {
				e.rowExpect = d.Result.Effect
			}
			if d.Body, err = e.checkExpr(k, sd.Body, d.Result); err != nil {
				return d, err
			}
			if d.Result == nil {
				d.Result = d.Body.Type
			}
			declared := sd.Effect != nil
			if !declared && d.Result != nil && d.Result.Kind == KComputation {
				// `: T ! row` declares the row on the result type.
				d.Effect, declared = d.Result.Effect, true
			}
			bound := d.Grade
			if sd.Grade == nil {
				bound = d.Body.Grade // undeclared grades are inferred below
			}
			if !declared {
				d.Effect = d.Body.Effect
			} else if err = subeffect(d.Body.Effect, d.Effect, d.Body.Grade, bound); err != nil {
				return d, typeError(sd.Span, "%v", err)
			}
			if sd.Grade == nil {
				d.Grade = d.Body.Grade
			}
		}
	}

	for i, c := range d.Contracts {
		if c.Kind == "decreases" && i < len(sd.Contracts) && sd.Contracts[i].Term != nil {
			d.Metric, err = e.checkExpr(k, sd.Contracts[i].Term, nil)
			if err != nil {
				return d, err
			}
		}
		if c.Kind == "decreasing_by" {
			for _, t := range sd.Contracts {
				if t.Kind == syntax.ContractDecreasingBy && len(t.Tactics) > 0 {
					d.DecreaseProof = &Proof{Kind: PTactic, Tactic: t.Tactics[0].Name, Goal: "decrease"}
				}
			}
		}
		if c.Kind == "proof_budget" {
			d.ProofBudget, _ = strconv.ParseUint(c.Text, 10, 64)
		}
		if c.Kind == "solver" {
			d.Solver = c.Text
		}
	}
	if err = e.dischargeContracts(&d); err != nil {
		return d, err
	}
	return d, nil
}

// declBinders elaborates a declaration's binders, preceded by the
// implicit arguments its signature uses without binding (functions and
// theorems only).
func (e *elaborator) declBinders(sd *syntax.Decl, k *kenv) ([]*Binding, *kenv, error) {
	var binds []*Binding
	switch sd.Kind {
	case syntax.DeclFn, syntax.DeclResearch, syntax.DeclTheorem, syntax.DeclLemma, syntax.DeclLaw, syntax.DeclInstance:
		names := make([]string, len(sd.Binders))
		types := make([]*syntax.TypeExpr, 0, len(sd.Binders)+1)
		for i := range sd.Binders {
			names[i] = sd.Binders[i].Name
			types = append(types, sd.Binders[i].Type)
		}
		types = append(types, sd.Result)
		for _, b := range e.autoImplicits(k, names, types...) {
			b.Span = sd.Span
			binds = append(binds, b)
			k = k.bind(b.Name, b.Type, b.Mult)
		}
	}
	for i := range sd.Binders {
		b, err := e.elabBinder(&sd.Binders[i], k, map[string]bool{})
		if err != nil {
			return nil, nil, err
		}
		if b.Implicit && b.Type != nil {
			if s, err := sortOfSort(b.Type); err == nil || s.prop {
				b.Mult = ir.Erased // type and proof arguments have no runtime representation
			}
		}
		binds = append(binds, b)
		k = e.bindAll(k, []*Binding{b})
	}
	return binds, k, nil
}

func (e *elaborator) bindAll(k *kenv, binds []*Binding) *kenv {
	for _, b := range binds {
		typ := b.Type
		if typ == nil {
			typ = unitType()
		}
		k = k.bind(b.Name, typ, b.Mult)
	}
	return k
}

func (e *elaborator) elabBinder(b *syntax.Binder, k *kenv, locals map[string]bool) (*Binding, error) {
	out := &Binding{Name: b.Name, Mult: b.Mult, Implicit: b.Kind == syntax.BinderImplicit, Instance: b.Kind == syntax.BinderInstance, Span: b.Span}
	if b.Type != nil {
		ty, err := e.elabType(b.Type, k, locals)
		if err != nil {
			return nil, err
		}
		// `(x : 1 T)` is the binder's multiplicity.
		if ty.Kind == KMult && len(ty.Args) == 1 {
			out.Mult, ty = ty.Mult, ty.Args[0]
		}
		out.Type = ty
	}
	return out, nil
}

func (e *elaborator) elabType(t *syntax.TypeExpr, k *kenv, locals map[string]bool) (*Term, error) {
	if t == nil {
		return nil, nil
	}
	switch t.Kind {
	case syntax.TypeName:
		if locals[t.Name] {
			return &Term{Kind: KVar, Name: t.Name, Span: t.Span}, nil
		}
		if _, ok := k.lookup(t.Name); ok {
			// A local type variable, or a term variable used as an index.
			return &Term{Kind: KVar, Name: t.Name, Span: t.Span}, nil
		}
		switch t.Name {
		case "()":
			return unitType(), nil
		case "Type":
			return e.node(KType, t.Span), nil
		case "Prop":
			return e.node(KProp, t.Span), nil
		case "SProp":
			return e.node(KSProp, t.Span), nil
		}
		name := e.canon(t.Name)
		if !isBuiltinTypeName(name) {
			if g, ok := k.globalType(name); !ok || g == nil {
				if !isDataConstructor(k, name) {
					return nil, typeError(t.Span, "unknown type constructor %s", t.Name)
				}
			}
		}
		if name == "Array" && len(t.Args) != 1 {
			return nil, typeError(t.Span, "Array takes its element type: Array T")
		}
		out := e.node(KCon, t.Span)
		out.Name = name
		for i := range t.Args {
			a, err := e.elabType(&t.Args[i], k, locals)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, a)
		}
		return out, nil
	case syntax.TypeUniverse:
		out := e.node(KType, t.Span)
		out.Universe = uint32(t.Universe)
		return out, nil
	case syntax.TypeProp:
		return e.node(KProp, t.Span), nil
	case syntax.TypeSProp:
		return e.node(KSProp, t.Span), nil
	case syntax.TypeParen:
		return e.elabType(t.Result, k, locals)
	case syntax.TypeRefine:
		base, err := e.elabType(t.Left, k, locals)
		if err != nil {
			return nil, err
		}
		out := e.node(KRefine, t.Span)
		out.Name = t.Name
		out.Args = []*Term{base}
		f, err := lowerFormula(t.Pred, e.formulaNames(k, t.Name))
		if err != nil {
			return nil, err
		}
		out.Formula = f
		return out, nil
	case syntax.TypeArrow, syntax.TypeSigma, syntax.TypeForall:
		// `∀ a. T` is the Π over the implicit, erased binder a.
		kind := KPi
		if t.Kind == syntax.TypeSigma {
			kind = KSigma
		}
		if len(t.Binders) > 0 {
			out := e.node(kind, t.Span)
			inner := k
			for _, b := range t.Binders {
				cb, err := e.elabBinder(&b, inner, locals)
				if err != nil {
					return nil, err
				}
				out.Binds = append(out.Binds, cb)
				if cb.Type != nil {
					inner = inner.bind(cb.Name, cb.Type, cb.Mult)
				}
			}
			res, err := e.elabType(t.Result, inner, locals)
			if err != nil {
				return nil, err
			}
			out.Args = []*Term{res}
			return out, nil
		}
		left, err := e.elabType(t.Left, k, locals)
		if err != nil {
			return nil, err
		}
		out := e.node(kind, t.Span)
		if left != nil {
			mult := ir.Unrestricted
			if left.Kind == KMult && len(left.Args) == 1 {
				mult, left = left.Mult, left.Args[0]
			}
			out.Binds = []*Binding{{Name: "_", Mult: mult, Type: left}}
		}
		res, err := e.elabType(t.Result, k, locals)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{res}
		return out, nil
	case syntax.TypeMult:
		inner, err := e.elabType(t.Result, k, locals)
		if err != nil {
			return nil, err
		}
		out := e.node(KMult, t.Span)
		out.Mult = t.Mult
		out.Args = []*Term{inner}
		return out, nil
	case syntax.TypeComputation:
		base, err := e.elabType(t.Left, k, locals)
		if err != nil {
			return nil, err
		}
		out := e.node(KComputation, t.Span)
		out.Args = []*Term{base}
		if t.Row != nil {
			out.Effect = e.elabRow(t.Row)
		}
		return out, nil
	case syntax.TypeGraded:
		base, err := e.elabType(t.Left, k, locals)
		if err != nil {
			return nil, err
		}
		out := e.node(KGradeAnn, t.Span)
		out.Args = []*Term{base}
		if t.Grade != nil {
			out.Grade = e.elabGrade(t.Grade)
		}
		return out, nil
	case syntax.TypeCap:
		out := e.node(KCap, t.Span)
		out.Name = t.Cap
		return out, nil
	case syntax.TypeSess:
		out := e.node(KSess, t.Span)
		out.Name = t.Name
		for i := range t.Args {
			a, err := e.elabType(&t.Args[i], k, locals)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, a)
		}
		return out, nil
	case syntax.TypeSum:
		return e.elabTypeSum(t, k, locals)
	case syntax.TypeLit, syntax.TypeOp:
		return e.elabIndexTerm(t, k, locals)
	case syntax.TypeLens, syntax.TypeApp:
		if t.Name == "Array" && len(t.Args) != 1 {
			return nil, typeError(t.Span, "Array takes its element type: Array<T>")
		}
		out := e.node(KCon, t.Span)
		out.Name = t.Name
		if out.Name == "" {
			out.Name = "Tuple"
		}
		for i := range t.Args {
			a, err := e.elabType(&t.Args[i], k, locals)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, a)
		}
		return out, nil
	default:
		return nil, typeError(t.Span, "unsupported type form %s", t.Kind)
	}
}

func isDataConstructor(k *kenv, name string) bool {
	_, ok := k.ctors[name]
	return ok
}

// expandRow replaces each declared effect name in a row by its
// operation labels (evidence_elab.go): rows are sets of operation labels,
// which is what perform contributes and handlers discharge.
func (e *elaborator) expandRow(r Row) Row {
	return e.expandRowLabels(r)
}

func (e *elaborator) elabRowOrEmpty(r *syntax.Row) Row {
	if r == nil {
		return Row{Closed: true}
	}
	return e.elabRow(r)
}

func (e *elaborator) elabRow(r *syntax.Row) Row {
	if r == nil {
		return Row{Closed: true}
	}
	switch r.Kind {
	case syntax.RowEmpty:
		return Row{Closed: true}
	case syntax.RowVar:
		return Row{Tail: r.Name}
	}
	out := Row{Closed: r.Tail == "∅" || r.Tail == ""}
	for _, item := range r.Items {
		label := item.Name
		if len(item.Args) > 0 || item.Pred != nil {
			parts := make([]string, 0, len(item.Args))
			for _, a := range item.Args {
				parts = append(parts, typeText(&a))
			}
			label += "<" + strings.Join(parts, ",") + ">"
			if item.Pred != nil {
				label += "[" + item.Pred.String() + "]"
			}
		}
		out.Labels = append(out.Labels, label)
	}
	out.Tail = r.Tail
	if out.Tail == "∅" {
		out.Tail = ""
		out.Closed = true
	}
	return e.expandRow(out)
}

func typeText(t *syntax.TypeExpr) string {
	if t == nil {
		return ""
	}
	switch t.Kind {
	case syntax.TypeName, syntax.TypeCap, syntax.TypeSess, syntax.TypeApp, syntax.TypeLens:
		parts := make([]string, 0, len(t.Args))
		for i := range t.Args {
			parts = append(parts, typeText(&t.Args[i]))
		}
		if len(parts) == 0 {
			return t.Name
		}
		return t.Name + "<" + strings.Join(parts, ",") + ">"
	case syntax.TypeRefine:
		return "{v:" + typeText(t.Left) + "|" + t.Pred.String() + "}"
	case syntax.TypeParen:
		return "(" + typeText(t.Result) + ")"
	default:
		if t.Name != "" {
			return t.Name
		}
		return t.Kind.String()
	}
}

func (e *elaborator) elabGradeOrZero(g *syntax.GradeExpr) Grade {
	if g == nil {
		return gradeZero()
	}
	return e.elabGrade(g)
}

func (e *elaborator) elabGrade(g *syntax.GradeExpr) Grade {
	out := Grade{}
	switch g.Kind {
	case syntax.GradeInt:
		out.Op, out.Value = 255, g.Value
	case syntax.GradeVar:
		out.Op, out.Name = ir.GVar, g.Name
	case syntax.GradeInf:
		out.Op = ir.GInf
	case syntax.GradeAdd, syntax.GradeMul, syntax.GradeMin, syntax.GradeMax:
		switch g.Kind {
		case syntax.GradeAdd:
			out.Op = ir.GAdd
		case syntax.GradeMul:
			out.Op = ir.GMul
		case syntax.GradeMin:
			out.Op = ir.GMin
		case syntax.GradeMax:
			out.Op = ir.GMax
		}
		for i := range g.Args {
			a := e.elabGrade(&g.Args[i])
			out.Args = append(out.Args, &a)
		}
	case syntax.GradeCeil:
		out.Op, out.Text = ir.GCeil, exprText(g.Term)
	}
	return out
}

func exprText(x *syntax.Expr) string {
	if x == nil {
		return "0"
	}
	switch x.Kind {
	case syntax.ExprLit:
		return x.Text
	case syntax.ExprIdent:
		return x.Name
	case syntax.ExprOp:
		return "(" + exprText(x.Fn) + " " + x.Name + " " + exprText(x.Args[0]) + ")"
	case syntax.ExprApp:
		parts := []string{exprText(x.Fn)}
		for _, a := range x.Args {
			parts = append(parts, exprText(a))
		}
		return "(" + strings.Join(parts, " ") + ")"
	default:
		return x.Kind.String()
	}
}

func (e *elaborator) elabContract(c *syntax.Contract, k *kenv, locals map[string]bool) (*Contract, error) {
	out := &Contract{Kind: c.Kind.String(), Text: c.Text, Span: c.Span, Values: append([]string(nil), c.Values...)}
	if c.Kind == syntax.ContractFlow {
		clause, err := parseFlowClause(c.Text)
		if err != nil {
			return nil, typeError(c.Span, "%v", err)
		}
		out.Values = []string{clause.Source, clause.SourceLabel, clause.Sink, clause.SinkLabel}
		return out, nil
	}
	if c.Pred != nil {
		f, err := lowerFormula(c.Pred, e.formulaNames(k, "result"))
		if err != nil {
			return nil, err
		}
		out.Formula = f
		out.Text = c.Pred.String()
	}
	if c.Term != nil {
		t, err := e.checkExpr(k, c.Term, nil)
		if err != nil {
			return nil, err
		}
		out.Term = t
	}
	if c.Grade != nil {
		g := e.elabGrade(c.Grade)
		out.Grade = &g
	}
	return out, nil
}

// completePattern adds the variables binding a constructor's erased index
// arguments to its patterns, named after the constructor's binders and
// distinct from the names in scope (and from the pattern's own).
func (e *elaborator) completePattern(k *kenv, p *Pattern, used map[string]bool) {
	if p == nil {
		return
	}
	for n := range patternNames(p) {
		used[n] = true
	}
	if p.Kind == PatCtor && p.Implicit == 0 {
		if ci := e.ctorInfo[p.Name]; ci != nil && len(ci.locals) > 0 {
			locals := make([]*Pattern, len(ci.locals))
			for i, l := range ci.locals {
				name := l.Name
				for n := 1; used[name] || hasBinding(k, name); n++ {
					name = l.Name + strconv.Itoa(n)
				}
				used[name] = true
				locals[i] = &Pattern{Kind: PatVar, Name: name, Lit: name, Span: p.Span}
			}
			p.Args = append(locals, p.Args...)
			p.Implicit = len(locals)
		}
	}
	for _, a := range p.Args[p.Implicit:] {
		e.completePattern(k, a, used)
	}
}

func hasBinding(k *kenv, name string) bool {
	_, ok := k.lookup(name)
	return ok
}

func (e *elaborator) elabPattern(p *syntax.Pattern) *Pattern {
	name := p.Name
	if p.Kind == syntax.PatternCtor || p.Kind == syntax.PatternIdent {
		if _, isCtor := e.ctors[e.canon(name)]; isCtor {
			name = e.canon(name)
		}
	}
	out := &Pattern{Name: name, Lit: name, Span: p.Span}
	switch p.Kind {
	case syntax.PatternWildcard:
		out.Kind = PatWildcard
	case syntax.PatternLiteral:
		out.Kind = PatLiteral
	case syntax.PatternCtor:
		out.Kind = PatCtor
	case syntax.PatternTuple:
		out.Kind = PatTuple
	case syntax.PatternInl:
		out.Kind = PatInl
	case syntax.PatternInr:
		out.Kind = PatInr
	default:
		out.Kind = PatVar
		if _, isCtor := e.ctors[name]; isCtor {
			out.Kind = PatCtor // a nullary constructor, not a binder
		}
	}
	for i := range p.Args {
		out.Args = append(out.Args, e.elabPattern(&p.Args[i]))
	}
	return out
}

// elabBranching elaborates let, if and match; a known expected type is
// pushed into the body and branches (bidirectional checking), so each
// branch is checked against it under its own path condition.
func (e *elaborator) elabBranching(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	sub := func(k *kenv, x *syntax.Expr) (*Term, error) {
		if want != nil {
			return e.checkExpr(k, x, want)
		}
		return e.inferExpr(k, x)
	}
	switch x.Kind {
	case syntax.ExprLet:
		out := e.node(KLet, x.Span)
		b := &Binding{Name: x.Name, Mult: x.Mult, Span: x.Span}
		value, err := e.inferExpr(k, x.Value)
		if err != nil {
			return nil, err
		}
		b.Type = value.Type
		out.Binds = []*Binding{b}
		out.Args = append(out.Args, value)
		body, err := sub(k.bind(b.Name, b.Type, b.Mult), x.Body)
		if err != nil {
			return nil, err
		}
		out.Args = append(out.Args, body)
		out.Type = body.Type
		out.Effect = rowUnion(value.Effect, body.Effect)
		out.Grade = gradeSeq(value.Grade, body.Grade)
		return out, nil
	case syntax.ExprIf:
		out := e.node(KIf, x.Span)
		cond, err := e.checkExpr(k, x.Value, boolType())
		if err != nil {
			return nil, err
		}
		then, err := sub(k, x.Then)
		if err != nil {
			return nil, err
		}
		els, err := sub(k, x.Else)
		if err != nil {
			return nil, err
		}
		joined := want
		if want == nil {
			if joined, err = branchJoin(k, then.Type, els.Type); err != nil {
				return nil, typeError(x.Span, "if %v", err)
			}
		}
		out.Args = []*Term{cond, then, els}
		out.Type = joined
		out.Effect = rowUnion(cond.Effect, rowUnion(then.Effect, els.Effect))
		out.Grade = gradeJoin(then.Grade, els.Grade)
		return out, nil
	case syntax.ExprMatch:
		out := e.node(KMatch, x.Span)
		scrut, err := e.inferExpr(k, x.Scrut)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{scrut}
		out.Effect = scrut.Effect
		var result *Term
		scrutTy := unwrapComputation(scrut.Type)
		for _, c := range x.Cases {
			pat := e.elabPattern(&c.Patterns[0])
			e.completePattern(k, pat, map[string]bool{})
			inner, absurd, err := patternContext(k, pat, scrutTy, scrut)
			if err != nil {
				return nil, err
			}
			if absurd {
				// The constructor cannot build the scrutinee's indices:
				// the arm is unreachable and is not elaborated further.
				out.Cases = append(out.Cases, &Case{Pattern: pat, Body: e.node(KUnit, c.Span), Span: c.Span})
				continue
			}
			body, err := sub(inner, c.Body)
			if err != nil {
				return nil, err
			}
			if result == nil {
				result = body.Type
			} else if want == nil {
				if result, err = branchJoin(inner, result, body.Type); err != nil {
					return nil, typeError(c.Span, "match %v", err)
				}
			}
			out.Cases = append(out.Cases, &Case{Pattern: pat, Body: body, Span: c.Span})
			out.Effect = rowUnion(out.Effect, body.Effect)
			out.Grade = gradeJoin(out.Grade, body.Grade)
		}
		out.Type = result
		if want != nil {
			// Each arm was checked against want in its own context (a
			// dependent match refines the indices there).
			out.Type = want
		}
		return out, nil
	}
	return nil, typeError(x.Span, "unexpected %s", x.Kind)
}

// baseCompatible reports whether a value of type got may stand where want
// is expected up to refinements: equal types, or equal value bases (Nat
// widened to Int, top-level refinements erased). Refinements are not
// checked here: the verification conditions (vcgen.go) carry them.
func baseCompatible(k *kenv, got, want *Term) bool {
	g, w := unwrapComputation(got), unwrapComputation(want)
	if g != nil && g.Kind == KCon && g.Name == "Never" {
		return true
	}
	if defEqIn(k, g, w) {
		return true
	}
	return defEqIn(k, valueBase(g), valueBase(w))
}

// checkExpr is the checking direction of bidirectional elaboration.
func (e *elaborator) checkExpr(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	if x == nil {
		return nil, errors.New("core: missing expression")
	}
	if want != nil {
		w := unwrapComputation(want)
		if e.metas != nil {
			w, _ = e.metas.zonk(w)
		}
		if b, rest, ok := piHead(w); ok && b.Implicit && !b.Instance && !(x.Kind == syntax.ExprLambda && len(x.Binders) > 0 && x.Binders[0].Kind == syntax.BinderImplicit) {
			return e.checkGeneralized(k, x, w, b, rest)
		}
	}
	if x.Kind == syntax.ExprLambda && want != nil && (unwrapComputation(want).Kind == KPi) {
		return e.elabLambda(k, x, unwrapComputation(want))
	}
	var got *Term
	var err error
	switch {
	case x.Kind == syntax.ExprIdent && (e.implicitHead(k, x) || polymorphicLocal(k, x)):
		// A polymorphic name where a less polymorphic type is expected
		// is instantiated (Dunfield–Krishnaswami's ∀L): its implicit
		// arguments are solved against the expected type.
		got, err = e.elabApp(k, &syntax.Expr{Kind: syntax.ExprApp, Fn: x, Span: x.Span}, want)
	case x.Kind == syntax.ExprApp && want != nil:
		got, err = e.elabApp(k, x, want)
	case want != nil && (x.Kind == syntax.ExprLet || x.Kind == syntax.ExprIf || x.Kind == syntax.ExprMatch):
		got, err = e.elabBranching(k, x, want)
	case want != nil && x.Kind == syntax.ExprPerform:
		got, err = e.elabPerformAt(k, x.Name, x.Args, x.Span, want)
	case want != nil && x.Kind == syntax.ExprPure:
		return e.checkExpr(k, x.Value, want)
	case want != nil && x.Kind == syntax.ExprBlock:
		got, err = e.elabBlockChecked(k, x, want)
	case want != nil && x.Kind == syntax.ExprRecord:
		got, err = e.elabRecord(k, x, want)
	case want != nil && x.Kind == syntax.ExprField:
		if name, ok := e.qualified(k, x); ok {
			return e.checkExpr(k, &syntax.Expr{Kind: syntax.ExprIdent, Name: name, Span: x.Span}, want)
		}
		got, err = e.elabField(k, x, nil)
	case want != nil && (x.Kind == syntax.ExprInl || x.Kind == syntax.ExprInr):
		if sum := whnfType(k, unwrapComputation(want)); sum != nil && sum.Kind == KSum && len(sum.Args) == 2 {
			out := e.node(KInl, x.Span)
			comp := sum.Args[0]
			if x.Kind == syntax.ExprInr {
				out.Kind, comp = KInr, sum.Args[1]
			}
			v, err := e.checkExpr(k, x.Value, comp)
			if err != nil {
				return nil, err
			}
			out.Args = []*Term{v}
			out.Type, out.Effect, out.Grade = sum, v.Effect, v.Grade
			return out, nil
		}
		got, err = e.inferExpr(k, x)
	default:
		got, err = e.inferExpr(k, x)
	}
	if err != nil {
		return nil, err
	}
	if want == nil {
		return got, nil
	}
	if e.metas != nil {
		// Inside an application: types may hold its metavariables.
		w, wantPending := e.metas.zonk(want)
		g, gotPending := e.metas.zonk(got.Type)
		if wantPending || gotPending {
			if err := e.metas.unify(w, g, nil); err != nil {
				return nil, typeError(x.Span, "%v", err)
			}
			return got, nil
		}
		want, got.Type = w, g
	}
	if !baseCompatible(k, got.Type, want) {
		return nil, mismatch(k, got, got.Type, want)
	}
	return got, nil
}

// checkGeneralized checks x against the polymorphic type want = Π{b}.
// rest (Dunfield–Krishnaswami's ∀I): b becomes a rigid type variable in
// scope while x is checked against rest, and x is abstracted over it. So
// `apply ident` passes ident at an abstract type, `Λa. ident {a}`, and a
// monomorphic argument (`fn (x : Int) => x`) is rejected: Int is not the
// rigid a.
func (e *elaborator) checkGeneralized(k *kenv, x *syntax.Expr, want *Term, b *Binding, rest *Term) (*Term, error) {
	name := b.Name
	for i := 1; hasBinding(k, name) || name == "_"; i++ {
		name = fmt.Sprintf("%s'%d", b.Name, i)
	}
	nb := &Binding{Name: name, Mult: ir.Erased, Type: b.Type, Implicit: true, Span: x.Span}
	body, err := e.checkExpr(k.bind(name, b.Type, ir.Erased), x, substTerm(rest, b.Name, &Term{Kind: KVar, Name: name, Type: b.Type}))
	if err != nil {
		return nil, err
	}
	out := e.node(KLam, x.Span)
	out.Binds = []*Binding{nb}
	out.Args = []*Term{body}
	out.Type = want
	return out, nil
}

// closedPolyArg checks that an argument for the rank-n parameter param
// captures no runtime local: the callee is specialized on it (see
// Monomorphize). Type variables and the caller's own rank-n parameters,
// themselves resolved at compile time, may occur.
func closedPolyArg(k *kenv, arg *Term, param string) error {
	free := map[string]bool{}
	freeNames(arg, free)
	names := make([]string, 0, len(free))
	for n := range free {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		l, ok := k.lookup(n)
		if ok && l.Mult != ir.Erased && !polyParam(&Binding{Name: n, Mult: l.Mult, Type: l.Type}) {
			return fmt.Errorf("the polymorphic argument for %s captures the local %s: a rank-n argument is specialized into the callee at compile time, so it must not capture run-time values (pass %s as an argument instead)", param, n, n)
		}
	}
	return nil
}

// polymorphicLocal reports whether x names a local whose type is
// polymorphic (Π over an implicit binder): a rank-n parameter.
func polymorphicLocal(k *kenv, x *syntax.Expr) bool {
	l, ok := k.lookup(x.Name)
	if !ok || l.Type == nil {
		return false
	}
	b, _, isPi := piHead(unwrapComputation(l.Type))
	return isPi && b.Implicit && !b.Instance
}

func (e *elaborator) elabLambda(k *kenv, x *syntax.Expr, pi *Term) (*Term, error) {
	if len(x.Binders) == 0 || len(pi.Binds) == 0 {
		return e.inferExpr(k, x)
	}
	out := e.node(KLam, x.Span)
	inner := k
	cur := pi
	last := pi
	for i := range x.Binders {
		pb, rest, ok := piHead(cur)
		if !ok {
			return nil, typeError(x.Span, "the lambda takes %d arguments, its expected type %s fewer", len(x.Binders), pi)
		}
		last = cur
		b, err := e.elabBinder(&x.Binders[i], inner, map[string]bool{})
		if err != nil {
			return nil, err
		}
		if e.metas != nil {
			// Inside an application the expected type may hold its
			// metavariables: the binder's annotation solves them.
			if err := e.metas.unify(b.Type, pb.Type, nil); err != nil {
				return nil, typeError(x.Span, "lambda binder %s has type %s, expected %s", b.Name, b.Type, pb.Type)
			}
		} else if !defEqIn(inner, unwrapComputation(b.Type), unwrapComputation(pb.Type)) {
			return nil, typeError(x.Span, "lambda binder %s has type %s, expected %s", b.Name, b.Type, pb.Type)
		}
		b.Mult = pb.Mult
		out.Binds = append(out.Binds, b)
		inner = inner.bind(b.Name, b.Type, b.Mult)
		cur = substTerm(rest, pb.Name, &Term{Kind: KVar, Name: b.Name, Type: b.Type})
		if i+1 < len(x.Binders) {
			cur = unwrapComputation(cur)
		}
	}
	body, err := e.checkExpr(inner, x.Body, cur)
	if err != nil {
		return nil, err
	}
	out.Args = []*Term{body}
	out.Effect, out.Grade = last.Effect, last.Grade
	out.Type = pi
	return out, nil
}

func (e *elaborator) inferExpr(k *kenv, x *syntax.Expr) (*Term, error) {
	if x == nil {
		return nil, errors.New("core: missing expression")
	}
	switch x.Kind {
	case syntax.ExprIdent:
		if e.implicitHead(k, x) {
			// A polymorphic global used bare (`Nil`): its implicit
			// arguments are inserted.
			return e.elabApp(k, &syntax.Expr{Kind: syntax.ExprApp, Fn: x, Span: x.Span}, nil)
		}
		if out, ok := e.elabIdent(k, x); ok {
			return out, nil
		}
		if e.isOperation(x.Name) {
			// An operation named without arguments performs it.
			return e.elabPerform(k, x.Name, nil, x.Span)
		}
		return nil, typeError(x.Span, "unbound name %s", x.Name)
	case syntax.ExprType:
		// A sort used as a term: `Type u : Type (u+1)`, `Prop : Type`.
		sortTerm, err := e.elabType(x.Type, k, map[string]bool{})
		if err != nil {
			return nil, err
		}
		if sortTerm.Type, err = infer(k, sortTerm); err != nil {
			return nil, err
		}
		return sortTerm, nil
	case syntax.ExprLit:
		if x.Text == "()" {
			out := e.node(KUnit, x.Span)
			out.Type = unitType()
			return out, nil
		}
		out := e.node(KLit, x.Span)
		switch x.Lit {
		case syntax.LitInt:
			out.Name, out.Text = "int", x.Text
			n, _ := strconv.ParseInt(x.Text, 0, 64)
			out.Value = uint64(n)
		case syntax.LitFloat:
			out.Name, out.Text = "float", x.Text
		case syntax.LitString:
			out.Name, out.Text = "string", x.Text
		case syntax.LitChar:
			out.Name, out.Text = "char", x.Text
		case syntax.LitBool:
			out.Name, out.Text = "bool", x.Text
		}
		out.Type = e.typeOfLit(out)
		return out, nil
	case syntax.ExprLambda:
		out := e.node(KLam, x.Span)
		inner := k
		for i := range x.Binders {
			b, err := e.elabBinder(&x.Binders[i], inner, map[string]bool{})
			if err != nil {
				return nil, err
			}
			if b.Type == nil {
				return nil, typeError(x.Span, "lambda binder %s needs a type for synthesis", b.Name)
			}
			out.Binds = append(out.Binds, b)
			inner = inner.bind(b.Name, b.Type, b.Mult)
		}
		body, err := e.checkExpr(inner, x.Body, nil)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{body}
		out.Effect, out.Grade = body.Effect, body.Grade
		pi := e.node(KPi, x.Span)
		pi.Binds = out.Binds
		pi.Args = []*Term{unwrapComputation(body.Type)}
		pi.Effect, pi.Grade = out.Effect, out.Grade
		out.Type, pi.Type = pi, &Term{Kind: KType}
		return out, nil
	case syntax.ExprApp:
		return e.elabApp(k, x, nil)
	case syntax.ExprLet, syntax.ExprIf, syntax.ExprMatch:
		return e.elabBranching(k, x, nil)
	case syntax.ExprBy:
		return e.elabByExpr(k, x)
	case syntax.ExprComptime:
		inner, err := e.inferExpr(k, x.Body)
		if err != nil {
			return nil, err
		}
		n, isBool, err := comptimeEval(inner, e.decls)
		if err != nil {
			return nil, typeError(x.Span, "%v", err)
		}
		out := e.node(KLit, x.Span)
		if isBool {
			out.Name, out.Text = "bool", strconv.FormatBool(n != 0)
		} else {
			out.Name, out.Text, out.Value = "int", strconv.FormatInt(n, 10), uint64(n)
		}
		out.Type = e.typeOfLit(out)
		return out, nil
	case syntax.ExprQuote, syntax.ExprUnquote:
		return nil, typeError(x.Span, "%s is only valid inside a macro body", x.Kind)
	case syntax.ExprAtomic, syntax.ExprSynchronous:
		out := e.node(KAtomic, x.Span)
		out.Name = strings.ToLower(x.Kind.String())
		inner, err := e.inferExpr(k, x.Body)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{inner}
		out.Type = inner.Type
		out.Effect = rowUnion(inner.Effect, Row{Labels: []string{"atom<L>"}})
		out.Grade = gradeSeq(inner.Grade, gradeOne())
		return out, nil
	case syntax.ExprHandle:
		return e.elabHandle(k, x)
	case syntax.ExprPerform:
		return e.elabPerform(k, x.Name, x.Args, x.Span)
	case syntax.ExprResume:
		return e.elabResume(k, x)
	case syntax.ExprThrow:
		out := e.node(KPerform, x.Span)
		out.Name = "throw"
		var arg *Term
		var err error
		if payload := exnPayload(e.rowExpect); payload != nil {
			// The declared row fixes the exception's type: the payload is
			// checked against it (and converted, so its type is the row's).
			if arg, err = e.checkExpr(k, x.Body, payload); err != nil {
				return nil, err
			}
			if !defEqIn(k, unwrapComputation(arg.Type), payload) {
				cast := e.node(KCast, x.Body.Span)
				cast.Args = []*Term{arg, payload}
				cast.Type, cast.Effect, cast.Grade = payload, arg.Effect, arg.Grade
				arg = cast
			}
		} else if arg, err = e.inferExpr(k, x.Body); err != nil {
			return nil, err
		}
		out.Args = []*Term{arg}
		out.Effect = rowUnion(arg.Effect, Row{Labels: []string{exnLabel(arg.Type)}})
		out.Grade = gradeOne()
		out.Type = con("Never") // throw does not return: it fits any type
		return out, nil
	case syntax.ExprDrop:
		out := e.node(KDrop, x.Span)
		arg, err := e.inferExpr(k, x.Body)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{arg}
		out.Type = unitType()
		return out, nil
	case syntax.ExprRevise, syntax.ExprRevoke, syntax.ExprConsume:
		out := e.node(KPrim, x.Span)
		out.Name = strings.ToLower(x.Kind.String())
		for _, a := range x.Args {
			arg, err := e.inferExpr(k, a)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, arg)
		}
		out.Type = unitType()
		return out, nil
	case syntax.ExprBorrow:
		out := e.node(KBorrow, x.Span)
		orig, ok := k.lookup(x.Name)
		if !ok {
			return nil, typeError(x.Span, "borrow of %s, which is not a variable in scope", x.Name)
		}
		view := con("View")
		if orig.Type != nil {
			view.Args = []*Term{orig.Type}
		}
		b := &Binding{Name: x.Name, Mult: ir.Unrestricted, Type: view, Span: x.Span}
		out.Binds = []*Binding{b}
		body, err := e.inferExpr(k.bind(b.Name, b.Type, b.Mult), x.Body)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{body}
		out.Type, out.Effect, out.Grade = body.Type, body.Effect, body.Grade
		if err := checkBorrowEscape(k, out, body.Type); err != nil {
			return nil, err
		}
		return out, nil
	case syntax.ExprRegion:
		out := e.node(KNewRegion, x.Span)
		b := &Binding{Name: x.Name, Mult: ir.Linear, Type: con("Region"), Span: x.Span}
		out.Binds = []*Binding{b}
		body, err := e.inferExpr(k.bind(b.Name, b.Type, b.Mult), x.Body)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{body}
		out.Type = body.Type
		out.Effect = rowUnion(body.Effect, Row{Labels: []string{"alloc<R>"}})
		return out, nil
	case syntax.ExprAs:
		// Type ascription: the value is checked against the target, which
		// also guides implicit arguments.
		out := e.node(KCast, x.Span)
		target, err := e.elabType(x.Type, k, map[string]bool{})
		if err != nil {
			return nil, err
		}
		inner, err := e.checkExpr(k, x.Value, target)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{inner, target}
		out.Type = target
		out.Effect, out.Grade = inner.Effect, inner.Grade
		return out, nil
	case syntax.ExprCast:
		out := e.node(KCast, x.Span)
		inner, err := e.inferExpr(k, x.Value)
		if err != nil {
			return nil, err
		}
		target, err := e.elabType(x.Type, k, map[string]bool{})
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{inner, target}
		out.Type = target
		return out, nil
	case syntax.ExprField:
		return e.elabField(k, x, nil)
	case syntax.ExprRecord:
		return e.elabRecord(k, x, nil)
	case syntax.ExprTuple:
		out := e.node(KProd, x.Span)
		ty := e.node(KCon, x.Span)
		ty.Name = "Prod"
		for _, a := range x.Args {
			v, err := e.inferExpr(k, a)
			if err != nil {
				return nil, err
			}
			out.Args = append(out.Args, v)
			ty.Args = append(ty.Args, unwrapComputation(v.Type))
			out.Effect = rowUnion(out.Effect, v.Effect)
			out.Grade = gradeSeq(out.Grade, v.Grade)
		}
		out.Type = ty
		return out, nil
	case syntax.ExprInl, syntax.ExprInr:
		out := e.node(KInl, x.Span)
		if x.Kind == syntax.ExprInr {
			out.Kind = KInr
		}
		v, err := e.inferExpr(k, x.Value)
		if err != nil {
			return nil, err
		}
		out.Args = []*Term{v}
		sum := e.node(KSum, x.Span)
		if out.Kind == KInl {
			sum.Args = []*Term{unwrapComputation(v.Type), con("Never")}
		} else {
			sum.Args = []*Term{con("Never"), unwrapComputation(v.Type)}
		}
		out.Type = sum
		out.Effect, out.Grade = v.Effect, v.Grade
		return out, nil
	case syntax.ExprRefl:
		out := e.node(KProof, x.Span)
		out.Proof = &Proof{Kind: PRefl, Goal: "", Span: x.Span}
		out.Type = propType()
		return out, nil
	case syntax.ExprAssume:
		// `assume φ` asserts φ: a verification condition proves it where
		// it occurs (vcgen.go).
		out := e.node(KAssume, x.Span)
		f, err := lowerFormula(x.Pred, e.formulaNames(k))
		if err != nil {
			return nil, err
		}
		out.Formula = f
		out.Type = propType()
		return out, nil
	case syntax.ExprTick:
		out := e.node(KTick, x.Span)
		out.Type = unitType()
		out.Grade = gradeOne()
		return out, nil
	case syntax.ExprBlock:
		return e.elabBlock(k, x)
	case syntax.ExprPure:
		// `pure e` injects a value into a computation: its value is e's.
		return e.inferExpr(k, x.Value)
	case syntax.ExprUnary:
		inner, err := e.inferExpr(k, x.Value)
		if err != nil {
			return nil, err
		}
		if x.Name == "¬" || x.Name == "!" {
			falseLit := e.node(KLit, x.Span)
			falseLit.Name = "bool"
			falseLit.Text = "false"
			falseLit.Type = boolType()
			out := e.node(KPrim, x.Span)
			out.Name = "="
			out.Args = []*Term{inner, falseLit}
			out.Type = boolType()
			out.Effect = inner.Effect
			out.Grade = gradeSeq(inner.Grade, gradeOne())
			return out, nil
		}
		if isFloat(inner.Type) {
			out := e.node(KPrim, x.Span)
			out.Name = "fneg"
			out.Args = []*Term{inner}
			out.Type = con("Float")
			out.Effect = inner.Effect
			out.Grade = gradeSeq(inner.Grade, gradeOne())
			return out, nil
		}
		zero := e.node(KLit, x.Span)
		zero.Name = "int"
		zero.Text = "0"
		zero.Value = 0
		zero.Type = con("Int")
		out := e.node(KPrim, x.Span)
		out.Name = "-"
		out.Args = []*Term{zero, inner}
		out.Type = con("Int")
		out.Effect = inner.Effect
		out.Grade = gradeSeq(inner.Grade, gradeOne())
		return out, nil
	case syntax.ExprOp:
		return e.elabOp(k, x)
	case syntax.ExprTypeArg:
		return nil, typeError(x.Span, "a type argument @%s is an argument of an application", x.Type.Name)
	default:
		return nil, typeError(x.Span, "unsupported expression form %s", x.Kind)
	}
}

func (e *elaborator) typeOfLit(t *Term) *Term {
	switch t.Name {
	case "bool":
		return boolType()
	case "string", "char":
		return con("String")
	case "float":
		return con("Float")
	default:
		return con("Int")
	}
}

// elabPerform elaborates an operation call: its arguments are checked
// against the operation's parameters.
func (e *elaborator) elabPerform(k *kenv, name string, args []*syntax.Expr, span ir.Span) (*Term, error) {
	return e.elabPerformAt(k, name, args, span, nil)
}

// exnPayload is the payload type of the one `exn<T>` label of a row.
func exnPayload(r Row) *Term {
	var out *Term
	for _, l := range r.Labels {
		if strings.HasPrefix(l, "exn<") && strings.HasSuffix(l, ">") {
			if out != nil {
				return nil
			}
			name := l[4 : len(l)-1]
			if name == "E" {
				return nil
			}
			out = con(name)
		}
	}
	return out
}

func (e *elaborator) elabOp(k *kenv, x *syntax.Expr) (*Term, error) {
	left, err := e.inferExpr(k, x.Fn)
	if err != nil {
		return nil, err
	}
	right, err := e.inferExpr(k, x.Args[0])
	if err != nil {
		return nil, err
	}
	out := e.node(KPrim, x.Span)
	out.Name = x.Name
	out.Args = []*Term{left, right}
	out.Effect = rowUnion(left.Effect, right.Effect)
	out.Grade = gradeSeq(left.Grade, right.Grade)
	if lf, rf := isFloat(left.Type), isFloat(right.Type); lf || rf {
		if !lf || !rf {
			other := right.Type
			if !lf {
				other = left.Type
			}
			return nil, typeError(x.Span, "%s mixes Float and %s; convert with float_of_int or int_of_float", x.Name, other)
		}
		name, ok := FloatPrim[x.Name]
		if !ok {
			return nil, typeError(x.Span, "operator %s is not defined on Float", x.Name)
		}
		out.Name = name
		out.Type = con("Float")
		if name != "fadd" && name != "fsub" && name != "fmul" && name != "fdiv" {
			out.Type = boolType()
		}
		return out, nil
	}
	out.Type = primResultType(x.Name, left.Type, right.Type, nil)
	return out, nil
}

// isFloat reports whether ty is the Float type.
func isFloat(ty *Term) bool {
	ty = unwrapComputation(ty)
	return ty != nil && ty.Kind == KCon && ty.Name == "Float"
}

// elabByExpr elaborates a proof expression `by { … }` inside a program: it
// states no proposition of its own (the formula positions of the logic
// are refinements, contracts, theorem statements and assume), so its
// tactics are checked against the trivial goal, without hypotheses.
func (e *elaborator) elabByExpr(k *kenv, x *syntax.Expr) (*Term, error) {
	tactics := x.Tactics
	goal := &Formula{Kind: FormTrue}
	// The kernel checks such a proof without the module's definitions.
	env := newProofEnv(e.env(), nil)
	tp := &tacticProver{env: env, source: e.file}
	c := &pctx{vars: map[string]*Term{}}
	proof, err := tp.prove(goal, c, tactics)
	if err != nil {
		return nil, typeError(x.Span, "%v", err)
	}
	proof.Goal = goal.String()
	if err := env.check(proof, goal, c, 0); err != nil {
		return nil, typeError(x.Span, "%v", err)
	}
	out := e.node(KProof, x.Span)
	out.Proof = proof
	out.Type = propType()
	return out, nil
}

// proofEnv is the proof kernel's view of the declarations so far.
func (e *elaborator) proofEnv() *proofEnv {
	decls := make([]*Decl, 0, len(e.lazyDecls)+len(e.md.Decls))
	for i := range e.lazyDecls {
		decls = append(decls, &e.lazyDecls[i])
	}
	for i := range e.md.Decls {
		decls = append(decls, &e.md.Decls[i])
	}
	return newProofEnv(e.env(), decls)
}

// elabTheorem proves a theorem's statement: a proposition by its tactics
// or proof term (by the arithmetic decision procedure when none is
// given), any other type by a value of it.
func (e *elaborator) elabTheorem(d *Decl, k *kenv, sd *syntax.Decl) error {
	env := e.proofEnv()
	goal, isProp := theoremGoal(d)
	if !isProp {
		if sd.Proof == nil || sd.Proof.Kind != syntax.ProofTerm || sd.Proof.Term == nil {
			return typeError(d.Span, "the statement %s is not a proposition; prove it with a value of that type", d.Result)
		}
		body, err := e.checkExpr(k, sd.Proof.Term, d.Result)
		if err != nil {
			return err
		}
		d.Body, d.Proof = body, &Proof{Kind: PExact, Span: sd.Proof.Span}
		return nil
	}
	c := declContext(d)
	tp := &tacticProver{env: env, source: e.file}
	var proof *Proof
	var err error
	switch {
	case sd.Proof == nil:
		proof, err = tp.prove(goal, c, []syntax.Tactic{{Name: "smt", Span: d.Span}})
	case sd.Proof.Kind == syntax.ProofTerm && sd.Proof.Term != nil:
		proof, err = e.proofTerm(goal, c, sd.Proof.Term)
	default:
		if len(sd.Proof.Tactics) == 0 {
			return typeError(d.Span, "empty proof block")
		}
		if e.budget > 0 && uint64(len(sd.Proof.Tactics)) > e.budget {
			return typeError(d.Span, "proof budget %d exceeded by %d tactics", e.budget, len(sd.Proof.Tactics))
		}
		proof, err = tp.prove(goal, c, e.canonTactics(sd.Proof.Tactics))
	}
	if err != nil {
		return typeError(d.Span, "%v", err)
	}
	proof.Goal = goal.String()
	d.Proof = proof
	if isLaw(d) && !integerLaw(d) {
		if err := e.elabLawSides(d, k, sd.Result.Pred); err != nil {
			return typeError(d.Span, "%v", err)
		}
	}
	if err := env.checkTheorem(d); err != nil {
		return typeError(d.Span, "%v", err)
	}
	return nil
}

// formulaNames resolves the names of a formula: a name bound in k (or one
// of the formula's own binders, bound) stays; a global — a constructor, a
// function, by short opened or alias-qualified name — becomes canonical.
func (e *elaborator) formulaNames(k *kenv, bound ...string) func(string) string {
	return func(name string) string {
		if hasBinding(k, name) || slices.Contains(bound, name) {
			return name
		}
		return e.canon(name)
	}
}

func varNames(c *pctx) []string {
	out := make([]string, 0, len(c.vars))
	for n := range c.vars {
		out = append(out, n)
	}
	return out
}

// canonTactics resolves the declaration names tactics cite (the laws of
// `simp l`, the functions of `unfold f`) to their canonical names, so a
// law of an imported or opened module is cited as it is declared.
func (e *elaborator) canonTactics(ts []syntax.Tactic) []syntax.Tactic {
	out := slices.Clone(ts)
	for i := range out {
		args := slices.Clone(out[i].Args)
		for j, a := range args {
			if c := e.canon(a); c != a && e.decls[c] != nil {
				args[j] = c
			}
		}
		out[i].Args = args
	}
	return out
}

// proofTerm elaborates `:= refl` and `:= assume φ` (φ a hypothesis).
func (e *elaborator) proofTerm(goal *Formula, c *pctx, x *syntax.Expr) (*Proof, error) {
	switch x.Kind {
	case syntax.ExprRefl:
		if !trivial(goal) {
			return nil, fmt.Errorf("core: refl does not prove %s: its sides are not equal", goal)
		}
		return &Proof{Kind: PRefl, Span: x.Span}, nil
	case syntax.ExprAssume:
		f, err := lowerFormula(x.Pred, e.formulaNames(nil, varNames(c)...))
		if err != nil {
			return nil, err
		}
		key := formulaKey(f)
		for _, h := range c.hyps {
			if hf, err := decodeFormula(h); err == nil && formulaKey(hf) == key {
				return &Proof{Kind: PAssumption, Formula: h, Span: x.Span}, nil
			}
		}
		return nil, typeError(x.Pred.Span, "%s is not a hypothesis in context", x.Pred)
	case syntax.ExprBy:
		tp := &tacticProver{env: e.proofEnv(), source: e.file}
		return tp.prove(goal, c, e.canonTactics(x.Tactics))
	}
	return nil, fmt.Errorf("core: %s is not a proof of %s", x.Kind, goal)
}

// verifyBody generates the declaration's verification conditions and
// certifies each. Subtractions of Nat operands are typed Nat first where
// the path condition proves them non-negative (choices.md C1).
func (e *elaborator) verifyBody(d *Decl, decls map[string]*Decl) error {
	g := newVCGen(e.env(), decls)
	if hasNatSubtraction(d.Body) {
		g.natSub = func(ctx *lctx, t *Term, a, b *LinExpr) {
			diff, err := linSub(a, b)
			if err != nil {
				return
			}
			text, err := canonText(atomF(diff, CompGe, &LinExpr{}))
			if err != nil {
				return
			}
			if _, _, err := certify(text, dedupe(ctx.hyps), dedupe(ctx.ints), e.file); err == nil {
				t.Type = con("Nat")
			}
		}
		g.declVCs(d)
		g.natSub = nil
	}
	for _, vc := range g.declVCs(d) {
		if err := e.discharge(vc); err != nil {
			return err
		}
	}
	return nil
}

func dedupe(xs []string) []string {
	out := make([]string, 0, len(xs))
	seen := make(map[string]bool, len(xs))
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

func hasNatSubtraction(t *Term) bool {
	if t == nil {
		return false
	}
	if t.Kind == KPrim && t.Name == "-" && len(t.Args) == 2 && natOperand(t.Args[0]) && natOperand(t.Args[1]) {
		return true
	}
	for _, a := range t.Args {
		if hasNatSubtraction(a) {
			return true
		}
	}
	for _, c := range t.Cases {
		if hasNatSubtraction(c.Body) {
			return true
		}
	}
	return false
}

// discharge certifies one verification condition and records it.
func (e *elaborator) discharge(vc VC) error {
	where := vc.Kind
	if vc.Decl != "" {
		where += " of " + vc.Decl
	}
	if vc.Err != nil {
		return Diagnostic{Code: "core-refinement", Span: vc.Span,
			Message: fmt.Sprintf("obligation %s cannot be stated: %v", where, vc.Err)}
	}
	cert, used, err := certify(vc.Goal, vc.Hyps, relevantVCInts(vc), e.file)
	if err != nil {
		hyps := "no hypotheses"
		if len(vc.Hyps) > 0 {
			hyps = strings.Join(vc.Hyps, "; ")
		}
		return Diagnostic{Code: "core-refinement", Span: vc.Span,
			Message: fmt.Sprintf("obligation %s not discharged: %s does not follow from %s: %v", where, vc.Goal, hyps, err)}
	}
	o := Obligation{
		ID:          uint64(len(e.obligations) + 1),
		Kind:        vc.Kind,
		Goal:        vc.Goal,
		Assumptions: used,
		Formula:     formulaOrNil(vc.Goal),
		Span:        vc.Span,
		CertHash:    cert.Hash(),
		Discharged:  true,
		Solver:      cert.Solver,
	}
	e.obligations = append(e.obligations, o)
	e.certs = append(e.certs, *cert)
	return nil
}

// relevantVCInts restricts a condition's Int atoms to those it mentions.
func relevantVCInts(vc VC) []string {
	atoms := map[string]bool{}
	for _, text := range append([]string{vc.Goal}, vc.Hyps...) {
		if f, err := decodeFormula(text); err == nil {
			formulaAtoms(f, atoms)
		}
	}
	var out []string
	for _, x := range vc.Ints {
		if atoms[x] {
			out = append(out, x)
		}
	}
	return out
}

func formulaOrNil(goal string) *Formula {
	f, err := decodeFormula(goal)
	if err != nil {
		return nil
	}
	return f
}

func (e *elaborator) dischargeContracts(d *Decl) error {
	constraints := []gradeConstraint{}
	for _, c := range d.Contracts {
		switch c.Kind {
		case "ensures":
			if d.Body == nil {
				return typeError(c.Span, "ensures needs a body to verify it against")
			}
		case "allocation", "stack":
			expr, inf := gradeAffine(*c.Grade)
			if inf || expr == nil {
				return typeError(c.Span, "%s bound is infinite", c.Kind)
			}
			constraints = append(constraints, gradeConstraint{Expr: expr, Kind: c.Kind, Span: c.Span})
		case "no_alloc":
			if d.Effect.Contains("alloc<R>") || d.Effect.Contains("alloc") {
				return typeError(c.Span, "function declares no_alloc but its row contains alloc")
			}
		case "no_race":
			if d.Effect.Contains("atom<L>") && len(d.Params) == 0 {
				return typeError(c.Span, "atom effect without a location capability can race")
			}
		case "no_syscall":
			if d.Effect.Contains("io") {
				return typeError(c.Span, "effect io violates no_syscall")
			}
		}
	}
	if len(constraints) > 0 {
		if _, err := solveGrades(constraints, nil); err != nil {
			return err
		}
	}
	return nil
}

// elabApp elaborates an application; want, when known, is the expected
// result type.
// elabIdent elaborates a name bound locally or globally, as it stands.
func (e *elaborator) elabIdent(k *kenv, x *syntax.Expr) (*Term, bool) {
	if b, ok := k.lookup(x.Name); ok {
		out := e.node(KVar, x.Span)
		out.Name, out.Type = x.Name, b.Type
		return out, true
	}
	name, g, ok := e.resolveGlobal(k, x.Name)
	if !ok {
		return nil, false
	}
	out := e.node(KVar, x.Span)
	out.Name, out.Type = name, g
	if g != nil && unwrapComputation(g).Kind != KPi {
		// A parameterless function runs its effect when referenced.
		out.Effect, out.Grade = g.Effect, g.Grade
	}
	return out, true
}

// implicitHead reports whether a name denotes a global whose type begins
// with an implicit binder.
func (e *elaborator) implicitHead(k *kenv, x *syntax.Expr) bool {
	if hasBinding(k, x.Name) {
		return false
	}
	_, g, ok := e.resolveGlobal(k, x.Name)
	if !ok {
		return false
	}
	b, _, isPi := piHead(unwrapComputation(g))
	return isPi && (b.Implicit || b.Instance)
}

func (e *elaborator) elabApp(k *kenv, x *syntax.Expr, want *Term) (*Term, error) {
	if name, ok := e.qualified(k, x.Fn); ok {
		app := *x
		app.Fn = &syntax.Expr{Kind: syntax.ExprIdent, Name: name, Span: x.Fn.Span}
		x = &app
	}
	if f := x.Fn; f != nil && f.Kind == syntax.ExprIdent && !hasBinding(k, f.Name) && e.isOperation(f.Name) {
		if _, global := k.globalType(e.canon(f.Name)); !global {
			return e.elabPerformAt(k, f.Name, x.Args, x.Span, want)
		}
	}
	out := e.node(KApp, x.Span)
	var fn *Term
	if x.Fn.Kind == syntax.ExprIdent {
		head, ok := e.elabIdent(k, x.Fn)
		if !ok {
			return nil, typeError(x.Fn.Span, "unbound name %s", x.Fn.Name)
		}
		fn = head
	} else {
		head, err := e.inferExpr(k, x.Fn)
		if err != nil {
			return nil, err
		}
		fn = head
	}
	var err error
	out.Args = append(out.Args, fn)
	outermost := e.metas == nil
	if outermost {
		e.metas = newMetaStore()
		e.metas.env = k
		defer func() { e.metas = nil }()
	}
	metas := e.metas
	rows := map[string]Row{} // the callee's row variables, from function arguments
	ty := unwrapComputation(fn.Type)
	for next := 0; ; {
		ty, _ = metas.zonk(ty)
		ty = unwrapComputation(ty)
		b, rest, isPi := piHead(ty)
		if next == len(x.Args) && (!isPi || !b.Implicit && !b.Instance) {
			break
		}
		if !isPi {
			return nil, typeError(x.Span, "application of non-function %s", ty)
		}
		// The callee's latent effect and grade (as the kernel's KApp rule).
		out.Effect = rowUnion(out.Effect, latentRow(ty))
		out.Grade = gradeSeq(out.Grade, latentGrade(ty))
		if b.Implicit && !b.Instance && next < len(x.Args) && x.Args[next].Kind == syntax.ExprTypeArg {
			// An explicit type argument `@T` fills the implicit binder.
			arg := x.Args[next]
			next++
			targ, err := e.elabType(arg.Type, k, map[string]bool{})
			if err != nil {
				return nil, err
			}
			if s, err := infer(k, targ); err != nil {
				return nil, typeError(arg.Span, "%v", err)
			} else if !baseCompatible(k, s, b.Type) {
				return nil, typeError(arg.Span, "type argument %s has type %s, expected %s", targ, s, b.Type)
			}
			out.Args = append(out.Args, targ)
			ty = substTerm(rest, b.Name, targ)
			continue
		}
		if next < len(x.Args) && x.Args[next].Kind == syntax.ExprTypeArg && !b.Instance {
			return nil, typeError(x.Args[next].Span, "%s takes no implicit argument here for the type argument", exprText(x.Fn))
		}
		if b.Implicit || b.Instance {
			// Implicit argument: a metavariable solved by unification
			// against the explicit arguments' types and the expected
			// result. An instance argument's is solved by instance
			// search once its class type is known.
			m := metas.fresh(x.Span)
			if b.Instance {
				metas.goals = append(metas.goals, instanceGoal{meta: m.Name, typ: b.Type, k: k, span: x.Span})
			}
			out.Args = append(out.Args, m)
			ty = substTerm(rest, b.Name, m)
			continue
		}
		arg := x.Args[next]
		next++
		var checked *Term
		want, _ := metas.zonk(b.Type)
		if hasOpenRow(want) {
			// A row-polymorphic parameter: its row variables are solved
			// from the argument's rows before the types are compared.
			if checked, err = e.inferExpr(k, arg); err != nil {
				return nil, err
			}
			if err := rowInstantiation(want, checked.Type, rows); err != nil {
				return nil, typeError(arg.Span, "%v", err)
			}
			if inst := substRows(want, rows); !baseCompatible(k, checked.Type, inst) {
				return nil, typeError(arg.Span, "expected %s but expression has type %s", inst, checked.Type)
			}
		} else if checked, err = e.checkExpr(k, arg, want); err != nil {
			return nil, err
		}
		if polyParam(b) {
			if err := closedPolyArg(k, checked, b.Name); err != nil {
				return nil, typeError(arg.Span, "%v", err)
			}
		}
		out.Args = append(out.Args, checked)
		ty = substTerm(rest, b.Name, checked)
		out.Effect = rowUnion(out.Effect, checked.Effect)
		out.Grade = gradeSeq(out.Grade, checked.Grade)
	}
	if want != nil {
		// Checking mode: the expected type solves metavariables the
		// arguments left open (channel_new's protocol, say).
		if _, pending := metas.zonk(ty); pending {
			if err := metas.unify(unwrapComputation(ty), unwrapComputation(want), nil); err != nil {
				return nil, typeError(x.Span, "result type: %v", err)
			}
		}
	}
	if !outermost {
		// The outermost application zonks the whole tree.
		out.Type = ty
		out.Effect = rowSubst(out.Effect, rows)
		return out, nil
	}
	if err := e.solveInstances(metas); err != nil {
		return nil, err
	}
	zonked, pending := metas.zonk(out)
	if pending {
		return nil, typeError(x.Span, "cannot infer the implicit arguments of %s", exprText(x.Fn))
	}
	out = zonked
	out.Type, _ = metas.zonk(ty)
	out.Effect = rowSubst(out.Effect, rows)
	return out, nil
}
