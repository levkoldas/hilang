package verify

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
)

// The trusted base of §8.1 is the code admission runs: every declaration
// reachable from the kernel's entry points (core.Check and
// core.CheckAndDecode) in a conservative call graph over the module's
// packages, built with go/types:
//
//   - a reference to a function, method, type, variable or constant of
//     the module from a reachable declaration reaches it, whether it is
//     called or used as a value (a function value is called only after
//     reachable code produced it);
//   - a package variable also reaches what any assignment to it anywhere
//     stores (a hook set outside admission is still called by it);
//   - a method is reached by a reachable reference to it, or, when its
//     receiver type is reachable, by a call through an interface with a
//     method of its name, or by being exported (the standard library
//     calls String, Error, Len, … through its own interfaces);
//   - the init functions of a package with reachable code run.
//
// The standard library and the module's dependencies are outside the
// count. The measure is the source lines of the reachable declarations
// (a function from its func keyword to its closing brace, a type, variable
// or constant specification whole; doc comments not counted).

// kernelEntries are the admission entry points of the kernel.
var kernelEntries = []string{"Check", "CheckAndDecode"}

// kernelForbidden are the packages the trusted base must not use: the
// external SMT solvers and process execution (§8.1: the kernel never calls
// an SMT solver).
var kernelForbidden = []string{"hilang/internal/solver", "os/exec"}

// kernelLOCLimit is §8.1's bound on the trusted base.
const kernelLOCLimit = 10_000

// TrustedBase is the measured trusted base.
type TrustedBase struct {
	Lines    int            // source lines of the reachable declarations
	Files    map[string]int // lines per file, relative to the module root
	Packages map[string]int // lines per package import path
	// Forbidden lists each reachable use of a forbidden package, as
	// "file:line: package.Name".
	Forbidden []string
}

// MeasureKernelTrustedBase measures the trusted base of the module at
// root: what core.Check reaches.
func MeasureKernelTrustedBase(root string) (TrustedBase, error) {
	return measureTrustedBase(root, "internal/core", kernelEntries, kernelForbidden)
}

// measureTrustedBase measures what the functions entries of the package
// entryDir (relative to root) reach in the module at root, and the
// reachable uses of the forbidden import paths.
func measureTrustedBase(root, entryDir string, entries, forbidden []string) (TrustedBase, error) {
	l := &tcbLoader{
		fset: token.NewFileSet(), pkgs: map[string]*tcbPackage{},
		info: &types.Info{Uses: map[*ast.Ident]types.Object{}, Defs: map[*ast.Ident]types.Object{}},
	}
	entry, err := l.load(root, entryDir)
	if err != nil {
		return TrustedBase{}, err
	}
	g := newTCBGraph(l)
	var roots []types.Object
	for _, name := range entries {
		obj, ok := entry.pkg.Scope().Lookup(name).(*types.Func)
		if !ok {
			return TrustedBase{}, fmt.Errorf("trusted base: %s has no function %s", entryDir, name)
		}
		roots = append(roots, obj)
	}
	reached := g.reach(roots)
	return g.measure(reached, forbidden), nil
}

type tcbLoader struct {
	root string
	fset *token.FileSet
	deps types.Importer
	pkgs map[string]*tcbPackage
	info *types.Info
}

type tcbPackage struct {
	pkg   *types.Package
	files []*ast.File
}

func (l *tcbLoader) Import(path string) (*types.Package, error) {
	if p := l.pkgs[path]; p != nil {
		return p.pkg, nil
	}
	return l.deps.Import(path)
}

func (l *tcbLoader) load(root, entryDir string) (*tcbPackage, error) {
	cmd := exec.Command("go", "list", "-deps", "-export", "-json=Dir,ImportPath,GoFiles,Export,Module,DepOnly", "./"+filepath.ToSlash(entryDir))
	cmd.Dir = root
	cmd.Env = append(os.Environ(), "CGO_ENABLED=0", "GOWORK=off")
	var stderr strings.Builder
	cmd.Stderr = &stderr
	data, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("trusted base: go list: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	exports := make(map[string]string)
	l.deps = importer.ForCompiler(l.fset, "gc", func(path string) (io.ReadCloser, error) {
		file, ok := exports[path]
		if !ok {
			return nil, fmt.Errorf("trusted base: missing export data for %s", path)
		}
		return os.Open(file)
	})
	conf := types.Config{Importer: l}
	dec := json.NewDecoder(bytes.NewReader(data))
	var entry *tcbPackage
	for {
		var bp struct {
			Dir, ImportPath, Export string
			GoFiles                 []string
			DepOnly                 bool
			Module                  *struct {
				Main bool
				Dir  string
			}
		}
		if err := dec.Decode(&bp); err == io.EOF {
			break
		} else if err != nil {
			return nil, fmt.Errorf("trusted base: go list: %w", err)
		}
		if bp.Module == nil || !bp.Module.Main {
			if bp.Export != "" {
				exports[bp.ImportPath] = bp.Export
			}
			continue
		}
		p := &tcbPackage{files: make([]*ast.File, len(bp.GoFiles))}
		for i, name := range bp.GoFiles {
			f, err := parser.ParseFile(l.fset, filepath.Join(bp.Dir, name), nil, parser.SkipObjectResolution)
			if err != nil {
				return nil, err
			}
			p.files[i] = f
		}
		pkg, err := conf.Check(bp.ImportPath, l.fset, p.files, l.info)
		if err != nil {
			return nil, fmt.Errorf("trusted base: %w", err)
		}
		p.pkg = pkg
		l.pkgs[bp.ImportPath] = p
		if !bp.DepOnly {
			l.root = bp.Module.Dir
			entry = p
		}
	}
	if entry == nil {
		return nil, fmt.Errorf("trusted base: go list did not find %s in the main module", entryDir)
	}
	return entry, nil
}

// tcbDecl is a declaration of the module: what it references, and its
// source lines.
type tcbDecl struct {
	file       string // relative to the module root
	line, size int
	refs       []types.Object // module objects it references
	ifaceCalls []string       // names of interface methods it references
	foreign    []string       // its uses of other packages, "line: path.Name"
}

type tcbGraph struct {
	l       *tcbLoader
	decls   map[types.Object]*tcbDecl
	stores  map[types.Object][]types.Object   // package variable → what assignments store in it
	methods map[*types.TypeName][]*types.Func // receiver type → its methods
	inits   map[*types.Package][]types.Object // package → its init functions
	pkgOf   map[types.Object]*types.Package
}

func newTCBGraph(l *tcbLoader) *tcbGraph {
	g := &tcbGraph{l: l, decls: map[types.Object]*tcbDecl{}, stores: map[types.Object][]types.Object{},
		methods: map[*types.TypeName][]*types.Func{}, inits: map[*types.Package][]types.Object{}, pkgOf: map[types.Object]*types.Package{}}
	for _, p := range l.pkgs {
		for _, f := range p.files {
			for _, d := range f.Decls {
				g.addDecl(p.pkg, d)
				g.addStores(d)
			}
		}
	}
	return g
}

func (g *tcbGraph) addDecl(pkg *types.Package, d ast.Decl) {
	switch d := d.(type) {
	case *ast.FuncDecl:
		fn := g.l.info.Defs[d.Name].(*types.Func)
		g.decls[fn] = g.scan(d, d.Pos(), d.End())
		g.pkgOf[fn] = pkg
		if d.Recv == nil && d.Name.Name == "init" {
			g.inits[pkg] = append(g.inits[pkg], fn)
		}
		if recv := fn.Signature().Recv(); recv != nil {
			if tn := receiverType(recv.Type()); tn != nil {
				g.methods[tn] = append(g.methods[tn], fn)
			}
		}
	case *ast.GenDecl:
		for _, s := range d.Specs {
			var names []*ast.Ident
			switch s := s.(type) {
			case *ast.TypeSpec:
				names = []*ast.Ident{s.Name}
			case *ast.ValueSpec:
				names = s.Names
			default:
				continue
			}
			start, end := s.Pos(), s.End()
			if !d.Lparen.IsValid() {
				start, end = d.Pos(), d.End()
			}
			decl := g.scan(s, start, end)
			for _, n := range names {
				if obj := g.l.info.Defs[n]; obj != nil {
					g.decls[obj] = decl // one declaration however many names it binds
					g.pkgOf[obj] = pkg
				}
			}
		}
	}
}

func receiverType(t types.Type) *types.TypeName {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	if n, ok := t.(*types.Named); ok {
		return n.Origin().Obj()
	}
	return nil
}

// scan reads what the node n, spanning start to end, references.
func (g *tcbGraph) scan(n ast.Node, start, end token.Pos) *tcbDecl {
	from, to := g.l.fset.Position(start), g.l.fset.Position(end)
	rel, err := filepath.Rel(g.l.root, from.Filename)
	if err != nil {
		rel = from.Filename
	}
	d := &tcbDecl{file: filepath.ToSlash(rel), line: from.Line, size: to.Line - from.Line + 1}
	ast.Inspect(n, func(x ast.Node) bool {
		id, ok := x.(*ast.Ident)
		if !ok {
			return true
		}
		obj := g.l.info.Uses[id]
		if fn, ok := obj.(*types.Func); ok {
			obj = fn.Origin()
			if recv := fn.Signature().Recv(); recv != nil && types.IsInterface(recv.Type()) {
				d.ifaceCalls = append(d.ifaceCalls, fn.Name())
				return true
			}
		}
		if obj == nil || obj.Pkg() == nil {
			return true
		}
		path := obj.Pkg().Path()
		if g.l.pkgs[path] == nil {
			d.foreign = append(d.foreign, fmt.Sprintf("%d: %s.%s", g.l.fset.Position(id.Pos()).Line, path, obj.Name()))
			return true
		}
		switch o := obj.(type) {
		case *types.Func:
			d.refs = append(d.refs, o)
		case *types.TypeName, *types.Const:
			if o.Parent() == o.Pkg().Scope() {
				d.refs = append(d.refs, o)
			}
		case *types.Var:
			if !o.IsField() && o.Parent() == o.Pkg().Scope() {
				d.refs = append(d.refs, o)
			}
		}
		return true
	})
	return d
}

// addStores records what d's assignments to package variables store.
func (g *tcbGraph) addStores(d ast.Decl) {
	ast.Inspect(d, func(x ast.Node) bool {
		as, ok := x.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for _, lhs := range as.Lhs {
			v := g.packageVar(lhs)
			if v == nil {
				continue
			}
			for _, rhs := range as.Rhs {
				g.stores[v] = append(g.stores[v], g.scan(rhs, rhs.Pos(), rhs.End()).refs...)
			}
		}
		return true
	})
}

// packageVar is the package variable an assignment's target stores in
// (v, v.f, v[i], *v), or nil.
func (g *tcbGraph) packageVar(e ast.Expr) types.Object {
	for {
		switch x := e.(type) {
		case *ast.SelectorExpr:
			if v, ok := g.l.info.Uses[x.Sel].(*types.Var); ok && !v.IsField() {
				e = x.Sel
				continue
			}
			e = x.X
		case *ast.IndexExpr:
			e = x.X
		case *ast.StarExpr:
			e = x.X
		case *ast.ParenExpr:
			e = x.X
		case *ast.Ident:
			if v, ok := g.l.info.Uses[x].(*types.Var); ok && !v.IsField() && v.Pkg() != nil && v.Parent() == v.Pkg().Scope() {
				return v
			}
			return nil
		default:
			return nil
		}
	}
}

// reach is the closure of roots under the call graph's rules.
func (g *tcbGraph) reach(roots []types.Object) map[types.Object]bool {
	reached := map[types.Object]bool{}
	dynamic := map[string]bool{}
	var work []types.Object
	visit := func(o types.Object) {
		if !reached[o] {
			reached[o] = true
			work = append(work, o)
		}
	}
	for _, r := range roots {
		visit(r)
	}
	for {
		for len(work) > 0 {
			o := work[len(work)-1]
			work = work[:len(work)-1]
			if d := g.decls[o]; d != nil {
				for _, r := range d.refs {
					visit(r)
				}
				for _, name := range d.ifaceCalls {
					dynamic[name] = true
				}
			}
			for _, r := range g.stores[o] {
				visit(r)
			}
		}
		// A package with reachable code runs its init functions; a
		// reachable type's method runs when exported or called through an
		// interface.
		for o := range reached {
			if p := g.pkgOf[o]; p != nil {
				for _, in := range g.inits[p] {
					visit(in)
				}
			}
			if tn, ok := o.(*types.TypeName); ok {
				for _, m := range g.methods[tn] {
					if m.Exported() || dynamic[m.Name()] {
						visit(m)
					}
				}
			}
		}
		if len(work) == 0 {
			return reached
		}
	}
}

func (g *tcbGraph) measure(reached map[types.Object]bool, forbidden []string) TrustedBase {
	tb := TrustedBase{Files: map[string]int{}, Packages: map[string]int{}}
	counted := map[*tcbDecl]bool{}
	for o := range reached {
		d := g.decls[o]
		if d == nil || counted[d] {
			continue
		}
		counted[d] = true
		tb.Lines += d.size
		tb.Files[d.file] += d.size
		tb.Packages[g.pkgOf[o].Path()] += d.size
		for _, use := range d.foreign {
			if forbiddenUse(use, forbidden) {
				tb.Forbidden = append(tb.Forbidden, d.file+":"+use)
			}
		}
		if slices.Contains(forbidden, g.pkgOf[o].Path()) {
			tb.Forbidden = append(tb.Forbidden, fmt.Sprintf("%s:%d: %s.%s", d.file, d.line, g.pkgOf[o].Path(), o.Name()))
		}
	}
	slices.Sort(tb.Forbidden)
	tb.Forbidden = slices.Compact(tb.Forbidden)
	return tb
}

// forbiddenUse reports whether a foreign use ("line: path.Name") is of a
// forbidden package.
func forbiddenUse(use string, forbidden []string) bool {
	_, ref, _ := strings.Cut(use, ": ")
	i := strings.LastIndexByte(ref, '.')
	return i > 0 && slices.Contains(forbidden, ref[:i])
}
