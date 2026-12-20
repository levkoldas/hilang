package core

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"
	"sync"

	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
	"hilang/internal/syntax"
	"hilang/std"
)

// Resolver returns the source text of the module with the given qualified
// path (`util::math`).
type Resolver func(path string) ([]byte, error)

// ElaborateModule elaborates src, loading its imports through resolve.
// Each import is elaborated and kernel-checked on its own, its source
// hash is compared with the `hash` literal when one is given (content
// addressing: an import names exactly one module text), and its
// declarations are linked into this module under their qualified names
// (`util::math::double`); `as` aliases resolve to those names. Import
// cycles, duplicate top-level names, and aliases that collide with each
// other or with local declarations are errors.
func ElaborateModule(src []byte, file hash.Hash, resolve Resolver) (ir.Module, error) {
	return elaborateModule(src, file, resolve, nil)
}

// ElaborateParsed elaborates an already parsed module and loads its imports
// through resolve. Macro expansion may modify f.
func ElaborateParsed(f *syntax.File, resolve Resolver) (ir.Module, error) {
	return elaborateParsed(f, resolve, nil)
}

// The standard library (specification.md Appendix B) is HILANG source
// embedded in the compiler (package hilang/std): `import std::list` loads
// module std::list from it, whatever the resolver. Every module outside the
// library opens std::prelude implicitly unless it carries the module
// attribute @[no_prelude] (freestanding and bootstrap code). An open import
// (`@[open] import p`, and the implicit prelude) makes the names of the
// imported module — including what it imported — usable unqualified, below
// every local declaration and builtin; a short name two opened modules
// both define stays qualified-only.
//
// The prelude's declarations are linked lazily: they are available to
// elaboration, but the module keeps only those its own declarations reach
// (by reference, instance resolution or proof citation), so a module that
// uses nothing from the library elaborates to exactly the CORE it would
// without it. Library modules are elaborated and kernel-checked once per
// compiler build (stdcache.go keeps them across processes); their
// declarations are content-addressed with the importing module and
// re-certified in it, like any import.

const (
	preludePath = "std::prelude"
	openAttr    = "open"
	noPrelude   = "no_prelude"
)

// stdModule is a checked library module, elaborated once.
type stdModule struct {
	once sync.Once
	mod  ir.Module
	md   ModuleData
	hash hash.Hash
	err  error
}

var stdModules sync.Map // path → *stdModule

// loadStd elaborates and checks the library module path (once per
// process), or loads it from the persistent library cache.
func loadStd(path string, stack []string) (ModuleData, hash.Hash, error) {
	src, ok := std.Source(path)
	if !ok {
		return ModuleData{}, hash.Hash{}, fmt.Errorf("the standard library has no module %s", path)
	}
	v, _ := stdModules.LoadOrStore(path, &stdModule{})
	m := v.(*stdModule)
	m.once.Do(func() {
		m.hash = hash.Bytes(src)
		store, err := query.ToolStore()
		if err != nil {
			m.err = fmt.Errorf("the library cache: %w", err)
			return
		}
		m.mod, m.md, m.err = checkedStd(store, path, src, m.hash, stack)
	})
	return m.md, m.hash, m.err
}

// checkedStd elaborates and checks the library module path from its source
// src (whose hash is h), or decodes the module an earlier compilation
// stored in store for exactly that source (stdcache.go); store may be nil.
func checkedStd(store *query.Store, path string, src []byte, h hash.Hash, stack []string) (ir.Module, ModuleData, error) {
	var key hash.Hash
	if store != nil {
		var err error
		if key, err = stdCacheKey(path, h); err != nil {
			return ir.Module{}, ModuleData{}, err
		}
		if mod, ok := cachedStd(store, key); ok {
			md, err := DecodeData(mod.Data)
			return mod, md, err
		}
	}
	mod, err := elaborateModule(src, h, nil, stack)
	if err != nil {
		return ir.Module{}, ModuleData{}, err
	}
	md, err := CheckAndDecode(mod, nil)
	if err != nil {
		return ir.Module{}, ModuleData{}, err
	}
	if store != nil {
		if err := storeStd(store, key, mod); err != nil {
			return ir.Module{}, ModuleData{}, fmt.Errorf("the library cache: %w", err)
		}
	}
	return mod, md, nil
}

// StdModule returns the checked standard library module path (`std::list`)
// with the hash of its source: its CORE module, admitted by Check, and the
// decoded tree. Each module is elaborated once per compiler build.
func StdModule(path string) (ir.Module, ModuleData, hash.Hash, error) {
	md, h, err := loadStd(path, nil)
	if err != nil {
		return ir.Module{}, ModuleData{}, hash.Hash{}, err
	}
	v, _ := stdModules.Load(path)
	return v.(*stdModule).mod, md, h, nil
}

// Signature is a declaration's type: its parameters over its result.
func (d *Decl) Signature() *Term { return signatureOf(d) }

// importAll links every import of f into e.
func (e *elaborator) importAll(f *syntax.File, resolve Resolver, stack []string) error {
	local := map[string]bool{}
	for _, d := range f.Decls {
		if d.Kind == syntax.DeclImport || d.Name == "" {
			continue
		}
		names := []string{d.Name}
		for _, c := range d.Ctors {
			names = append(names, c.Name)
		}
		for _, n := range names {
			if local[n] {
				return typeError(d.Span, "%s is declared twice", n)
			}
			local[n] = true
		}
	}
	// Names that shadow opened ones: the local declarations, and the names
	// they introduce besides their own.
	e.local = maps.Clone(local)
	for _, d := range f.Decls {
		switch d.Kind {
		case syntax.DeclStructure, syntax.DeclClass:
			e.local[d.Name+".mk"] = true
			for _, fl := range d.Fields {
				e.local[d.Name+"."+fl.Name] = true
				if d.Kind == syntax.DeclClass {
					e.local[fl.Name] = true
				}
			}
			for _, law := range d.Where {
				e.local[d.Name+"."+law.Name] = true
			}
		case syntax.DeclEffect:
			for _, op := range d.Ops {
				e.local[op.Name] = true
			}
		}
	}
	if implicitPrelude(f) {
		md, _, err := loadStd(preludePath, append(stack, f.Module))
		if err != nil {
			return fmt.Errorf("core: the prelude: %w", err)
		}
		linked, err := e.link(md, preludePath, true)
		if err != nil {
			return err
		}
		e.openModule(linked)
	}
	for _, d := range f.Decls {
		if d.Kind != syntax.DeclImport {
			continue
		}
		for _, s := range append(stack, f.Module) {
			if s == d.Path {
				return typeError(d.Span, "import cycle: %s imports itself through %s", d.Path, strings.Join(append(stack, f.Module), " → "))
			}
		}
		var md ModuleData
		var h hash.Hash
		if strings.HasPrefix(d.Path, std.Prefix) {
			var err error
			if md, h, err = loadStd(d.Path, append(stack, f.Module)); err != nil {
				return fmt.Errorf("import %s: %w", d.Path, err)
			}
		} else {
			if resolve == nil {
				return typeError(d.Span, "import %s: no module resolver is configured", d.Path)
			}
			src, err := resolve(d.Path)
			if err != nil {
				return typeError(d.Span, "import %s: %v", d.Path, err)
			}
			h = hash.Bytes(src)
			if md, err = checkedImport(src, h, resolve, append(stack, f.Module)); err != nil {
				return fmt.Errorf("import %s: %w", d.Path, err)
			}
		}
		if d.Hash != "" && d.Hash != h.String() {
			return typeError(d.Span, "import %s: source hash %s does not match the pinned %s", d.Path, h, d.Hash)
		}
		if md.Module != d.Path {
			return typeError(d.Span, "import %s resolved to module %s", d.Path, md.Module)
		}
		alias := d.Alias
		if alias == "" {
			alias = d.Path
		}
		if _, dup := e.aliases[alias]; dup || local[alias] {
			return typeError(d.Span, "import alias %s collides with another name", alias)
		}
		e.aliases[alias] = d.Path
		linked, err := e.link(md, d.Path, false)
		if err != nil {
			return err
		}
		if HasSyntaxAttr(d.Attributes, openAttr) {
			e.openModule(linked)
		}
	}
	return nil
}

// implicitPrelude reports whether f opens std::prelude implicitly: it is
// outside the library, does not import the prelude itself, and has no
// @[no_prelude].
func implicitPrelude(f *syntax.File) bool {
	if strings.HasPrefix(f.Module, std.Prefix) || HasSyntaxAttr(f.Attributes, noPrelude) {
		return false
	}
	return !slices.ContainsFunc(f.Decls, func(d syntax.Decl) bool { return d.Kind == syntax.DeclImport && d.Path == preludePath })
}

// openModule makes the linked declarations' short names resolve to them.
func (e *elaborator) openModule(linked []Decl) {
	add := func(qualified string) {
		short := qualified[strings.LastIndex(qualified, "::")+2:]
		if prev, ok := e.open[short]; ok && prev != qualified {
			e.open[short] = "" // defined by two opened modules: qualified only
			return
		}
		e.open[short] = qualified
	}
	for i := range linked {
		d := &linked[i]
		if !strings.Contains(d.Name, "::") {
			continue
		}
		add(d.Name)
		for _, c := range d.Ctors {
			add(c.Name)
		}
		if d.Kind == "data" && slices.Contains(d.Modifiers, "class") {
			if ci := e.ctorInfo[d.Name+".mk"]; ci != nil {
				prefix := d.Name[:strings.LastIndex(d.Name, "::")+2]
				for _, f := range ci.fields {
					if !f.Instance {
						add(prefix + f.Name)
					}
				}
			}
		}
	}
}

// link adds md's declarations under path-qualified names and returns them
// as renamed. Lazily linked declarations (lazy) are held back until
// keepReached decides which the module uses; linking one again eagerly
// keeps it.
func (e *elaborator) link(md ModuleData, path string, lazy bool) ([]Decl, error) {
	ren := map[string]string{}
	for _, d := range md.Decls {
		if d.Name == "" || strings.Contains(d.Name, "::") {
			continue // already-qualified transitive imports keep their names
		}
		switch d.Kind {
		case "fn", "theorem", "lemma", "data", "type", "handler":
			ren[d.Name] = path + "::" + d.Name
		}
		for _, c := range d.Ctors {
			ren[c.Name] = path + "::" + c.Name
		}
	}
	var out []Decl
	for _, d := range md.Decls {
		if d.Kind == "import" {
			continue
		}
		d := renameDecl(d, ren)
		out = append(out, d)
		key := d.Name + "\x00" + d.Kind
		if e.linked[key] {
			// Diamond import: the same qualified declaration.
			if !lazy {
				e.eager[key] = true
			}
			continue
		}
		switch d.Kind {
		case "effect":
			if _, clash := e.effects[d.Name]; clash {
				return nil, fmt.Errorf("core: imported effect %s clashes with an existing effect", d.Name)
			}
			e.effects[d.Name] = d.Ops
			e.effectParams[d.Name] = d.Params
			e.native[d.Name] = d.HasAttr("native")
			e.globals[d.Name] = &Term{Kind: KType, Name: "effect"}
		case "data":
			dd := d
			if err := e.env().registerData(&dd); err != nil {
				return nil, err
			}
			e.dataDecls[d.Name] = &dd
		case "type":
			e.types[d.Name] = d.Result
			e.globals[d.Name] = d.Result
		case "protocol":
			e.globals[d.Name] = &Term{Kind: KSess, Name: d.Name}
		case "handler":
			e.globals[d.Name] = con("Handler")
			ops := map[string]bool{}
			for _, c := range d.Clauses {
				ops[c.Name] = true
			}
			e.handlerOps[d.Name] = ops
		default:
			e.globals[d.Name] = signatureOf(&d)
		}
		e.linked[key] = true
		dd := d
		e.decls[d.Name] = &dd
		if lazy {
			e.lazyDecls = append(e.lazyDecls, d)
		} else {
			e.eager[key] = true
			e.md.Decls = append(e.md.Decls, d)
		}
	}
	e.env().registerRecursors()
	return out, e.registerLinked(md, ren)
}

// keepReached puts the lazily linked declarations the module reaches
// ahead of its own (in link order) and drops the rest.
func (e *elaborator) keepReached() {
	if len(e.lazyDecls) == 0 {
		return
	}
	byName := map[string][]int{}
	note := func(name string, i int) { byName[name] = append(byName[name], i) }
	for i := range e.lazyDecls {
		d := &e.lazyDecls[i]
		note(d.Name, i)
		for _, c := range d.Ctors {
			note(c.Name, i)
		}
		for _, op := range d.Ops {
			note(op.Name, i)
			note(d.Name+"."+op.Name, i) // a perform's label
		}
		if d.Kind == "fn" {
			// A structure's projections are kept with it.
			if info, _, _, ok := projectionOf(e.env(), d.Name); ok {
				note(info.name, i)
			}
		}
	}
	keep := make([]bool, len(e.lazyDecls))
	var work []int
	reach := func(names map[string]bool) {
		for n := range names {
			for _, i := range byName[n] {
				if !keep[i] {
					keep[i] = true
					work = append(work, i)
				}
			}
		}
	}
	for i := range e.lazyDecls {
		d := &e.lazyDecls[i]
		if e.eager[d.Name+"\x00"+d.Kind] && !keep[i] {
			keep[i] = true
			work = append(work, i)
		}
	}
	for i := range e.md.Decls {
		names := map[string]bool{}
		declNames(&e.md.Decls[i], names)
		reach(names)
	}
	drain := func() {
		for len(work) > 0 {
			i := work[len(work)-1]
			work = work[:len(work)-1]
			names := map[string]bool{}
			declNames(&e.lazyDecls[i], names)
			reach(names)
		}
	}
	drain()
	// A law over data is kept when the module may use its left side: every
	// declaration it applies is the module's own or kept (the mid-end
	// rewrites with it).
	own := map[string]bool{}
	for i := range e.md.Decls {
		own[e.md.Decls[i].Name] = true
	}
	for changed := true; changed; {
		changed = false
		for i := range e.lazyDecls {
			d := &e.lazyDecls[i]
			if keep[i] || d.LawLHS == nil {
				continue
			}
			names := map[string]bool{}
			termNames(d.LawLHS, names)
			usable := true
			for n := range names {
				if is, ok := byName[n]; ok && !own[n] && !slices.ContainsFunc(is, func(j int) bool { return keep[j] }) {
					usable = false
					break
				}
			}
			if usable {
				keep[i], changed = true, true
				work = append(work, i)
				drain()
			}
		}
	}
	var kept []Decl
	for i, d := range e.lazyDecls {
		if keep[i] {
			kept = append(kept, d)
		}
	}
	e.md.Decls = append(kept, e.md.Decls...)
	e.lazyDecls = nil
}

// declNames collects every name a declaration mentions (an
// over-approximation: variables, constructors, types, operations, the
// heads of formula atoms, and the hypotheses and laws its proofs cite).
func declNames(d *Decl, out map[string]bool) {
	for _, b := range d.Params {
		termNames(b.Type, out)
	}
	for _, t := range []*Term{d.Result, d.Body, d.Metric} {
		termNames(t, out)
	}
	for _, c := range d.Contracts {
		termNames(c.Term, out)
		formulaNames(c.Formula, out)
	}
	for _, c := range d.Ctors {
		termNames(c.Type, out)
	}
	for _, op := range d.Ops {
		termNames(op.Type, out)
	}
	for _, c := range d.Clauses {
		termNames(c.Body, out)
		for _, p := range c.Patterns {
			patternNamesAll(p, out)
		}
	}
	for _, f := range d.Fields {
		termNames(f.Type, out)
		if hasModifier(d, "class") || hasModifier(d, "instance") {
			out[f.Name] = true // a class's laws, an instance's proofs of them
		}
	}
	proofNames(d.Proof, out)
	proofNames(d.DecreaseProof, out)
}

func termNames(t *Term, out map[string]bool) {
	if t == nil {
		return
	}
	if t.Name != "" {
		out[t.Name] = true
	}
	for _, a := range t.Args {
		termNames(a, out)
	}
	for _, b := range t.Binds {
		termNames(b.Type, out)
	}
	for _, c := range t.Cases {
		patternNamesAll(c.Pattern, out)
		termNames(c.Body, out)
	}
	patternNamesAll(t.Pattern, out)
	termNames(t.Type, out)
	formulaNames(t.Formula, out)
	proofNames(t.Proof, out)
}

func patternNamesAll(p *Pattern, out map[string]bool) {
	if p == nil {
		return
	}
	if p.Name != "" {
		out[p.Name] = true
	}
	for _, a := range p.Args {
		patternNamesAll(a, out)
	}
}

func formulaNames(f *Formula, out map[string]bool) {
	if f == nil {
		return
	}
	atoms := map[string]bool{}
	formulaAtoms(f, atoms)
	for a := range atoms {
		for _, m := range monomialFactors(a) {
			if head, _, ok := splitApp(m); ok {
				out[head] = true
			}
			out[m] = true
		}
	}
}

func proofNames(p *Proof, out map[string]bool) {
	if p == nil {
		return
	}
	switch {
	case p.Kind == PHave:
		atomHeads(p.Formula, out)
	case p.Formula != "":
		out[p.Formula] = true
	}
	if p.Tactic != "" {
		out[p.Tactic] = true
	}
	for _, a := range p.Args {
		proofNames(a, out)
	}
}

// canon resolves an alias-qualified name to its canonical path, and a
// short name of an opened module to its qualified name (below local
// declarations and builtins).
func (e *elaborator) canon(name string) string {
	if !strings.Contains(name, "::") {
		if q := e.open[name]; q != "" && !e.local[name] && !isBuiltinName(name) {
			return q
		}
		return name
	}
	// The longest alias prefix wins (aliases may themselves be paths).
	best, bestPath := "", ""
	for a, p := range e.aliases {
		if (name == a || strings.HasPrefix(name, a+"::")) && len(a) > len(best) {
			best, bestPath = a, p
		}
	}
	if best == "" {
		return name
	}
	return bestPath + strings.TrimPrefix(name, best)
}

func isBuiltinName(name string) bool {
	if isBuiltinTypeName(name) {
		return true
	}
	_, ok := builtinType(name)
	return ok
}

func renameDecl(d Decl, ren map[string]string) Decl {
	if n, ok := ren[d.Name]; ok {
		d.Name = n
	}
	params := make([]*Binding, len(d.Params))
	bound := map[string]bool{}
	for i, b := range d.Params {
		nb := *b
		nb.Type = renameTerm(b.Type, ren, bound)
		params[i] = &nb
		bound[b.Name] = true
	}
	d.Params = params
	d.Result = renameTerm(d.Result, ren, bound)
	d.Body = renameTerm(d.Body, ren, bound)
	d.Metric = renameTerm(d.Metric, ren, bound)
	d.LawLHS = renameTerm(d.LawLHS, ren, bound)
	d.LawRHS = renameTerm(d.LawRHS, ren, bound)
	ctors := make([]*Ctor, len(d.Ctors))
	for i, c := range d.Ctors {
		nc := *c
		if n, ok := ren[c.Name]; ok {
			nc.Name = n
		}
		nc.Type = renameTerm(c.Type, ren, nil)
		ctors[i] = &nc
	}
	d.Ctors = ctors
	if hasModifier(&d, "class") || hasModifier(&d, "instance") {
		fields := make([]*Field, len(d.Fields))
		for i, f := range d.Fields {
			nf := *f
			if n, ok := ren[f.Name]; ok {
				nf.Name = n
			}
			fields[i] = &nf
		}
		d.Fields = fields
	}
	ops := make([]*Op, len(d.Ops))
	for i, op := range d.Ops {
		no := *op
		no.Type = renameTerm(op.Type, ren, nil)
		ops[i] = &no
	}
	d.Ops = ops
	if len(d.Clauses) > 0 {
		// A handler's clauses call the module's functions by their
		// local names, like any body.
		clauses := make([]*Clause, len(d.Clauses))
		for i, c := range d.Clauses {
			nc := *c
			scope := map[string]bool{"k": true}
			for n := range bound {
				scope[n] = true
			}
			for _, p := range c.Patterns {
				for n := range patternNames(p) {
					scope[n] = true
				}
			}
			nc.Body = renameTerm(c.Body, ren, scope)
			clauses[i] = &nc
		}
		d.Clauses = clauses
	}
	contracts := make([]*Contract, len(d.Contracts))
	for i, c := range d.Contracts {
		nc := *c
		nc.Term = renameTerm(c.Term, ren, bound)
		nc.Formula = renameFormula(c.Formula, ren, bound)
		contracts[i] = &nc
	}
	d.Contracts = contracts
	d.Proof = renameProof(d.Proof, ren, bound)
	d.DecreaseProof = renameProof(d.DecreaseProof, ren, bound)
	return d
}

// renameFormula renames the top-level names a formula's atoms apply
// (`power(b,0)`) or are (a parameterless definition).
func renameFormula(f *Formula, ren map[string]string, bound map[string]bool) *Formula {
	if f == nil {
		return nil
	}
	c := *f
	c.Left = renameLin(f.Left, ren, bound)
	c.Right = renameLin(f.Right, ren, bound)
	if len(f.Args) > 0 {
		c.Args = make([]*Formula, len(f.Args))
		for i, a := range f.Args {
			c.Args[i] = renameFormula(a, ren, bound)
		}
	}
	if c.Text != "" && (!equalLin(c.Left, f.Left) || !equalLin(c.Right, f.Right)) {
		c.Text = "" // the source spelling names the old atoms
	}
	return &c
}

func equalLin(a, b *LinExpr) bool { return a.String() == b.String() }

func renameLin(l *LinExpr, ren map[string]string, bound map[string]bool) *LinExpr {
	if l == nil {
		return nil
	}
	out := &LinExpr{Const: l.Const, Coeff: make(map[string]int64, len(l.Coeff)), Terms: l.Terms}
	for k, v := range l.Coeff {
		out.Coeff[renameAtom(k, ren, bound)] += v
	}
	return out
}

// renameAtom renames an atom key: the factors of a monomial, the head and
// arguments of an application, a variable.
func renameAtom(key string, ren map[string]string, bound map[string]bool) string {
	if fs := monomialFactors(key); len(fs) > 1 {
		for i, x := range fs {
			fs[i] = renameAtom(x, ren, bound)
		}
		sort.Strings(fs)
		return strings.Join(fs, "*")
	}
	if head, args, ok := splitApp(key); ok {
		if n, ok := ren[head]; ok && !bound[head] {
			head = n
		}
		lins := make([]*LinExpr, len(args))
		for i, a := range args {
			l, err := parseLinText(a)
			if err != nil {
				return key
			}
			lins[i] = renameLin(l, ren, bound)
		}
		return appKey(head, lins)
	}
	if n, ok := ren[key]; ok && !bound[key] {
		return n
	}
	return key
}

// renameText renames the atoms of a proposition in canonical text.
func renameText(text string, ren map[string]string, bound map[string]bool) string {
	f, err := decodeFormula(text)
	if err != nil {
		return text
	}
	out, err := canonText(renameFormula(f, ren, bound))
	if err != nil {
		return text
	}
	return out
}

// renameProof renames the declarations a proof cites (laws, unfolded
// functions), the atoms of the propositions it records and those of its
// certificates (Certificate.renamed).
func renameProof(p *Proof, ren map[string]string, bound map[string]bool) *Proof {
	if p == nil {
		return nil
	}
	c := *p
	switch {
	case p.Kind == PHave:
		c.Formula = renameAtom(p.Formula, ren, bound)
	case p.Kind == PInduction:
		// The induction and generalized variables are no declarations.
	case ren[p.Formula] != "":
		c.Formula = ren[p.Formula]
	case p.Formula != "":
		c.Formula = renameText(p.Formula, ren, bound)
	}
	switch {
	case p.Kind == PRewrite && (p.Tactic == stepUnfold || p.Tactic == stepTheory || p.Tactic == stepLaw) && p.Goal != "":
		c.Goal = renameAtom(p.Goal, ren, bound) // the application rewritten
	case p.Goal != "":
		c.Goal = renameText(p.Goal, ren, bound)
	}
	if n, ok := ren[p.Tactic]; ok && p.Kind != PIntro {
		c.Tactic = n // intro's variable is fresh: no declaration's name
	}
	if p.Cert != nil {
		c.Cert = p.Cert.renamed(ren, bound)
	}
	if len(p.Args) > 0 {
		c.Args = make([]*Proof, len(p.Args))
		for i, a := range p.Args {
			c.Args[i] = renameProof(a, ren, bound)
		}
	}
	return &c
}

// renameTerm renames free references to top-level names (variables,
// type and constructor names, constructor patterns), respecting binders
// and pattern variables.
func renameTerm(t *Term, ren map[string]string, bound map[string]bool) *Term {
	if t == nil {
		return nil
	}
	c := *t
	if (t.Kind == KVar || t.Kind == KCon) && !bound[t.Name] {
		if n, ok := ren[t.Name]; ok {
			c.Name = n
		}
	}
	c.Type = renameTerm(t.Type, ren, bound)
	c.Formula = renameFormula(t.Formula, ren, bound)
	c.Proof = renameProof(t.Proof, ren, bound)
	inner := bound
	if len(t.Binds) > 0 {
		inner = map[string]bool{}
		for k := range bound {
			inner[k] = true
		}
		c.Binds = make([]*Binding, len(t.Binds))
		for i, b := range t.Binds {
			nb := *b
			nb.Type = renameTerm(b.Type, ren, inner)
			c.Binds[i] = &nb
			inner[b.Name] = true
		}
	}
	c.Args = make([]*Term, len(t.Args))
	for i, a := range t.Args {
		c.Args[i] = renameTerm(a, ren, inner)
	}
	if t.Cases != nil {
		c.Cases = make([]*Case, len(t.Cases))
		for i, cs := range t.Cases {
			nc := *cs
			nc.Pattern = renamePattern(cs.Pattern, ren)
			scope := map[string]bool{}
			for k := range inner {
				scope[k] = true
			}
			for n := range patternNames(cs.Pattern) {
				scope[n] = true
			}
			nc.Body = renameTerm(cs.Body, ren, scope)
			c.Cases[i] = &nc
		}
	}
	return &c
}

func renamePattern(p *Pattern, ren map[string]string) *Pattern {
	if p == nil {
		return nil
	}
	c := *p
	if p.Kind == PatCtor {
		if n, ok := ren[p.Name]; ok {
			c.Name = n
		}
	}
	c.Args = make([]*Pattern, len(p.Args))
	for i, a := range p.Args {
		c.Args[i] = renamePattern(a, ren)
	}
	return &c
}
