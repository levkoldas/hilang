package toolkit

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"hilang/internal/codegen"
	"hilang/internal/compiler"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/passes"
	"hilang/internal/query"
	"hilang/internal/stdlib"
	"hilang/internal/syntax"
)

// Source is one loaded HILANG input file with its content address.
type Source struct {
	Path string
	Data []byte
	Hash hash.Hash
}

// LoadSources resolves files and directories into a deterministic source list.
// Directories are walked recursively; hidden paths and .git are excluded.
func LoadSources(paths []string) ([]Source, error) {
	seen := map[string]bool{}
	var files []string
	for _, p := range paths {
		info, err := os.Stat(p)
		if err != nil {
			return nil, err
		}
		if info.IsDir() {
			err = filepath.WalkDir(p, func(path string, d os.DirEntry, err error) error {
				if err != nil {
					return err
				}
				if d.IsDir() {
					name := d.Name()
					if name == ".git" || (strings.HasPrefix(name, ".") && path != p) {
						return filepath.SkipDir
					}
					return nil
				}
				if strings.HasSuffix(path, ".hi") && filepath.Base(path) != "BUILD.hi" {
					files = append(files, path)
				}
				return nil
			})
			if err != nil {
				return nil, err
			}
			continue
		}
		files = append(files, p)
	}
	sort.Strings(files)
	var out []Source
	for _, p := range files {
		abs, err := filepath.Abs(p)
		if err != nil {
			return nil, err
		}
		if seen[abs] {
			continue
		}
		seen[abs] = true
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		out = append(out, Source{Path: p, Data: data, Hash: hash.Bytes(data)})
	}
	return out, nil
}

// DeclInfo is the tool-facing summary of a declaration.
type DeclInfo struct {
	Kind      string   `json:"kind"`
	Name      string   `json:"name"`
	Path      string   `json:"path"`
	Span      Span     `json:"span"`
	Docs      []string `json:"docs"`
	Type      string   `json:"type"`
	Effect    string   `json:"effect"`
	Grade     string   `json:"grade"`
	Contracts []string `json:"contracts"`
}

// SourceInfo is the static analysis summary of one source file.
type SourceInfo struct {
	Path         string     `json:"path"`
	Hash         string     `json:"hash"`
	Module       string     `json:"module"`
	Tokens       int        `json:"tokens"`
	Spans        int        `json:"spans"`
	Decls        []DeclInfo `json:"decls"`
	Imports      []string   `json:"imports"`
	ProofNotes   []string   `json:"proofNotes"`
	Obligations  int        `json:"obligations"`
	ProofsErased int        `json:"proofsErased"`
	Verified     bool       `json:"verified"`
}

// AnalyzeSource lexes, parses, elaborates, and checks a source file. It never
// panics on malformed input: parse and kernel errors are recorded as
func AnalyzeSource(src Source, modulePath []string) (SourceInfo, []Diagnostic, error) {
	info := SourceInfo{
		Path: src.Path, Hash: src.Hash.String(), Module: "",
		Decls: []DeclInfo{}, Imports: []string{},
		ProofNotes: []string{},
	}
	var diags []Diagnostic
	// A lexical error is also the parse error reported below.
	toks, _ := syntax.Lex(src.Data, src.Hash)
	for _, t := range toks {
		if t.Kind != syntax.TokEOF {
			info.Tokens++
		}
	}
	f, parseErr := syntax.Parse(src.Data, src.Hash)
	if parseErr != nil {
		diags = append(diags, SourceDiagnostics(src, "E.SYNTAX", parseErr)...)
		return info, diags, parseErr
	}
	info.Module = f.Module
	info.Spans = len(f.Spans)
	info.ProofNotes = append(info.ProofNotes, f.ProofNotes...)
	for _, d := range f.Decls {
		di := DeclInfo{
			Kind: d.Kind.String(), Name: d.Name, Path: d.Path,
			Span: SourceSpan(src.Path, src.Data, d.Span), Docs: append([]string{}, d.Docs...),
			Type: typeString(d.Result), Contracts: []string{},
		}
		if d.Effect != nil {
			di.Effect = rowString(d.Effect)
		}
		if d.Grade != nil {
			di.Grade = gradeString(d.Grade)
		}
		for _, c := range d.Contracts {
			s := c.Kind.String()
			if c.Pred != nil {
				s += ": " + c.Pred.String()
			} else if c.Text != "" {
				s += ": " + c.Text
			}
			di.Contracts = append(di.Contracts, s)
		}
		if d.Kind == syntax.DeclImport {
			info.Imports = append(info.Imports, d.Path)
		}
		info.Decls = append(info.Decls, di)
		for _, sub := range d.Where {
			info.Decls = append(info.Decls, DeclInfo{
				Kind: sub.Kind.String(), Name: sub.Name, Path: sub.Path,
				Span: SourceSpan(src.Path, src.Data, sub.Span), Docs: append([]string{}, sub.Docs...),
				Type: typeString(sub.Result), Contracts: []string{},
			})
		}
	}
	sort.Strings(info.Imports)
	im, err := compiler.DiscoverImports(src.Path, modulePath)
	if err == nil {
		err = im.CheckSource(src.Path, src.Data)
	}
	if err != nil {
		diags = append(diags, SourceDiagnostics(src, "E.PACKAGES", err)...)
		return info, diags, err
	}
	m, err := core.ElaborateParsed(f, compiler.ModuleResolver(im, nil))
	if err != nil {
		code := "E.ELABORATE"
		if errors.As(err, new(*core.AdmissionError)) {
			code = "E.CHECK"
		}
		diags = append(diags, SourceDiagnostics(src, code, err)...)
		return info, diags, err
	}
	info.Obligations, info.ProofsErased = core.Stats(m)
	if err := core.Check(m); err != nil {
		diags = append(diags, SourceDiagnostics(src, "E.CHECK", err)...)
		return info, diags, err
	}
	for _, cd := range core.Diagnostics(m) {
		diags = append(diags, NewDiagnostic("warning", "W.CORE", SourceSpan(src.Path, src.Data, cd.Span), cd.Message).
			WithFact("kernel-code", cd.Code))
	}
	info.Verified = true
	return info, diags, nil
}

func typeString(t *syntax.TypeExpr) string {
	if t == nil {
		return ""
	}
	if len(t.Args) == 0 {
		return t.Name
	}
	args := make([]string, 0, len(t.Args))
	for _, a := range t.Args {
		args = append(args, typeString(&a))
	}
	return t.Name + "<" + strings.Join(args, ",") + ">"
}

func rowString(r *syntax.Row) string {
	items := make([]string, 0, len(r.Items))
	for _, it := range r.Items {
		items = append(items, it.Name)
	}
	if r.Tail != "" {
		items = append(items, "|"+r.Tail)
	}
	return "{" + strings.Join(items, ",") + "}"
}

func gradeString(g *syntax.GradeExpr) string {
	switch g.Kind {
	case syntax.GradeInt:
		return fmt.Sprint(g.Value)
	case syntax.GradeVar, syntax.GradeInf:
		return g.Name
	default:
		args := make([]string, 0, len(g.Args))
		for _, a := range g.Args {
			args = append(args, gradeString(&a))
		}
		return g.Name + "(" + strings.Join(args, ",") + ")"
	}
}

// targetOrHost is the --target value, or the host's triple when it is empty.
func targetOrHost(flag string) (string, error) {
	if flag != "" {
		return flag, nil
	}
	return compiler.HostTriple(false)
}

// CompilerOptions maps common flags onto the compiler contract.
func CompilerOptions(f *Flags) compiler.Options {
	o := compiler.Options{
		Target: f.String("target"), TargetCPU: f.String("target-cpu"), Emit: f.String("emit"),
		Opt: f.Int("opt"), OptSet: f.Used("opt"), Solver: f.String("solver"),
		Freestanding: f.Bool("freestanding"), Image: f.String("image"), Arena: f.String("arena"),
		Backend: f.String("backend"), Explain: f.Bool("explain"),
		ModulePath:      f.Strings("module-path"),
		ProfileGenerate: f.Bool("profile-generate"),
		ProfileUse:      f.String("profile-use"),
		CacheDir:        f.String("cache-dir"),
		Library:         f.Bool("library"),
		Separate:        f.Bool("separate"),
		Strict:          f.Bool("strict"),
		DisableStages:   f.Strings("disable-pass"),
	}
	if o.Emit == "" {
		o.Emit = "obj"
	}
	if o.Solver == "" {
		o.Solver = "both"
	}
	if o.Backend == "" {
		o.Backend = "custom"
	}
	if o.Image == "" && o.Freestanding {
		o.Image = "bin"
	}
	return o
}

// CompileResult is the tool-facing compiler outcome.
type CompileResult struct {
	Output       []byte
	Report       compiler.Report
	Diagnostics  []Diagnostic
	ManifestHash hash.Hash
}

// Compile invokes the shared compiler and converts its report diagnostics.
// A failed compilation's error is among the report's diagnostics.
func Compile(src Source, opt compiler.Options) (CompileResult, error) {
	opt.SourcePath = src.Path
	out, rep, err := compiler.Compile(src.Data, opt)
	res := CompileResult{Output: out, Report: rep, Diagnostics: make([]Diagnostic, 0, len(rep.Diagnostics))}
	for _, line := range rep.Diagnostics {
		res.Diagnostics = append(res.Diagnostics, ParseDiagnosticLine(line, "E.COMPILE"))
	}
	// Diagnostics name source paths, which are not part of the build key.
	keyed := rep
	keyed.Diagnostics = nil
	res.ManifestHash = hash.From(map[string]any{
		"source": src.Hash.String(), "target": opt.Target, "emit": opt.Emit,
		"opt": opt.Opt, "solver": opt.Solver, "image": opt.Image, "arena": opt.Arena,
		"freestanding": opt.Freestanding,
		"report":       keyed,
	})
	return res, err
}

// ClassifyDiagnostics maps error diagnostics onto the documented exit-code
// classes by their codes: type error (1), proof failure (2), target error
// (3), internal (4). A code's class is that of its first dotted component
// after "E" (E.TARGET.CPU is a target error); unlisted codes are errors.
func ClassifyDiagnostics(diags []Diagnostic) int {
	code := ExitOK
	for _, d := range diags {
		if d.Severity != "error" {
			continue
		}
		code = maxExit(code, exitClass(d.Code))
	}
	return code
}

var exitClasses = map[string]int{
	"E.OPTIONS": ExitTarget, "E.TARGET": ExitTarget, "E.IMAGE": ExitTarget,
	"E.VALIDATION": ExitProof, "E.PROOF": ExitProof, "E.STRATEGY": ExitProof,
	"E.INTERNAL": ExitInternal, "E.CACHE": ExitInternal, "E.CORE": ExitInternal,
	"E.BACKEND": ExitInternal, "E.CODEGEN": ExitInternal,
}

func exitClass(code string) int {
	family := code
	if i := strings.IndexByte(code, '.'); i >= 0 {
		if j := strings.IndexByte(code[i+1:], '.'); j >= 0 {
			family = code[:i+1+j]
		}
	}
	if class, ok := exitClasses[family]; ok {
		return class
	}
	return ExitError
}

// SourceDiagnostics are the error diagnostics for err, located in src: one
// per syntax error, or the kernel error's, or err's text unlocated.
func SourceDiagnostics(src Source, code string, err error) []Diagnostic {
	if list := syntax.Errors(err); len(list) > 0 {
		out := make([]Diagnostic, 0, len(list))
		for _, se := range list {
			d := NewDiagnostic("error", code, SourceSpan(src.Path, src.Data, se.Span), se.Message)
			for _, e := range se.Expected {
				d = d.WithFact("expected", e)
			}
			out = append(out, d)
		}
		return out
	}
	var cd core.Diagnostic
	if errors.As(err, &cd) {
		return []Diagnostic{NewDiagnostic("error", code, SourceSpan(src.Path, src.Data, cd.Span), cd.Message).
			WithFact("kernel-code", cd.Code)}
	}
	return []Diagnostic{NewDiagnostic("error", code, Span{File: src.Path}, err.Error())}
}

func maxExit(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// WriteOutput writes compiler bytes to path (or stdout when path is "-").
func WriteOutput(ctx *Context, path string, data []byte) error {
	if path == "" || path == "-" {
		_, err := ctx.Stdout.Write(data)
		return err
	}
	return writeFileAtomic(path, data, 0o755)
}

// writeFileAtomic replaces path with data: it writes a temporary file in
// the same directory and renames it over path, so a failure leaves no
// partial file behind.
func writeFileAtomic(path string, data []byte, perm os.FileMode) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			os.Remove(tmp.Name())
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// PassReport summarizes the pass registry: the inventory, what implements
// each pass (Mechanisms counts passes per passes.Mechanism), and the
// dependency order.
type PassReport struct {
	Frontend      int            `json:"frontend"`
	Midend        int            `json:"midend"`
	Registered    int            `json:"registered"`
	Mechanisms    map[string]int `json:"mechanisms"`
	Names         []string       `json:"names"`
	FrontendNames []string       `json:"frontendNames"`
	MidendNames   []string       `json:"midendNames"`
	CheckNames    []string       `json:"checkNames"`
}

// DescribePasses builds a deterministic snapshot of the authoritative registry.
func DescribePasses() (PassReport, error) {
	r, err := passes.NewRegistry()
	if err != nil {
		return PassReport{}, err
	}
	fe, me := passes.Counts()
	order, err := r.Order()
	if err != nil {
		return PassReport{}, err
	}
	rpt := PassReport{
		Frontend: fe, Midend: me, Registered: len(order),
		Mechanisms: map[string]int{}, Names: order,
		FrontendNames: passes.FrontendNames(), MidendNames: passes.MidendNames(),
		CheckNames: passes.CheckNames(),
	}
	for _, name := range order {
		rpt.Mechanisms[string(passes.MechanismOf(name))]++
	}
	return rpt, nil
}

// TargetReport summarizes backend capabilities.
type TargetReport struct {
	Supported    []string `json:"supported"`
	EmitFormats  []string `json:"emitFormats"`
	ImageFormats []string `json:"imageFormats"`
}

// DescribeTargets returns deterministic codegen capability data.
func DescribeTargets() TargetReport {
	return TargetReport{
		Supported:    codegen.Supported(),
		EmitFormats:  []string{"elf", "obj", "asm", "llvm", "check"},
		ImageFormats: []string{"bin", "hex"},
	}
}

// StoreReport describes a content-addressable store.
type StoreReport struct {
	Dir     string   `json:"dir"`
	Objects []string `json:"objects"`
	Queries []string `json:"queries"`
}

// InspectStore lists content addresses in a CAS directory using the shared
// query store. An empty dir uses the in-memory store.
func InspectStore(dir string) (StoreReport, error) {
	s, err := query.NewStore(dir)
	if err != nil {
		return StoreReport{}, err
	}
	rpt := StoreReport{Dir: dir, Objects: []string{}, Queries: []string{}}
	if dir == "" {
		return rpt, nil
	}
	objDir := filepath.Join(dir, "objects")
	entries, err := os.ReadDir(objDir)
	if err != nil {
		return rpt, err
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if h, err := hash.Parse(name); err == nil {
			if _, ok := s.Get(h); ok {
				rpt.Objects = append(rpt.Objects, h.String())
			}
		}
	}
	sort.Strings(rpt.Objects)
	return rpt, nil
}

// StdlibReport summarizes the standard library: its kernel-checked
// modules and their content-addressed declarations.
type StdlibReport struct {
	Count        int            `json:"count"`
	Manifest     string         `json:"manifest"`
	Modules      []StdlibModule `json:"modules"`
	Declarations []StdlibDecl   `json:"declarations"`
}

// StdlibModule is one standard library module.
type StdlibModule struct {
	Path         string `json:"path"`
	Core         string `json:"core"`
	Obligations  int    `json:"obligations"`
	Certificates int    `json:"certificates"`
	Declarations int    `json:"declarations"`
}

// StdlibDecl is one standard library declaration; Law is the statement of
// a theorem, lemma or law.
type StdlibDecl struct {
	Module    string `json:"module"`
	Name      string `json:"name"`
	Kind      string `json:"kind"`
	Signature string `json:"signature"`
	Law       string `json:"law,omitempty"`
	Hash      string `json:"hash"`
}

// DescribeStdlib loads the standard library from its sources and indexes
// it.
func DescribeStdlib() (StdlibReport, error) {
	mods, err := stdlib.Modules()
	if err != nil {
		return StdlibReport{}, err
	}
	manifest, err := stdlib.ManifestHash()
	if err != nil {
		return StdlibReport{}, err
	}
	rpt := StdlibReport{Manifest: manifest.String(), Modules: []StdlibModule{}, Declarations: []StdlibDecl{}}
	for _, m := range mods {
		rpt.Modules = append(rpt.Modules, StdlibModule{Path: m.Path, Core: m.Core.String(),
			Obligations: m.Obligations, Certificates: m.Certificates, Declarations: len(m.Decls)})
		for _, d := range m.Decls {
			rpt.Declarations = append(rpt.Declarations, StdlibDecl{
				Module: d.Module, Name: d.Name, Kind: d.Kind, Signature: d.Signature, Law: d.Statement,
				Hash: d.Hash.String(),
			})
		}
	}
	rpt.Count = len(rpt.Declarations)
	return rpt, nil
}
