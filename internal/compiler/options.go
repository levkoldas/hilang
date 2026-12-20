package compiler

import (
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/codegen"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/passes"
	"hilang/internal/pkgs"
	"hilang/std"
)

// Version is the toolchain version every tool and the public API report.
const Version = "hilang-1.0.0"

// Options controls one compilation. Every field is significant: an omitted
// field selects the documented default rather than disabling the feature.
type Options struct {
	// Target is the target triple; empty selects the host's.
	Target string
	// TargetCPU names the exact CPU the program runs on (backend.ParseCPU):
	// "native", a level such as x86-64-v3, either followed by ",+feature"
	// or ",-feature" edits. Empty selects native, which exists only when
	// Target is the host; Wasm and eBPF triples take no CPU.
	TargetCPU    string
	Emit         string
	Opt          int
	OptSet       bool
	Solver       string
	Freestanding bool
	Image        string
	// Arena is a freestanding program's arena size in bytes, decimal
	// with an optional K, M or G (binary multiples): "65536", "16M".
	// Empty sizes it from the entry's proved allocation bound, else
	// codegen.DefaultArenaBytes (choices.md C6).
	Arena       string
	Backend     string
	Explain     bool
	LLMStrategy bool
	// ModulePath lists directories searched for imports: module a::b is
	// the file a/b.hi under the first directory containing it.
	ModulePath []string
	// Packages are the roots of the packages imports may name, by package
	// name (internal/pkgs). Package p owns module p and every module p::…:
	// they are loaded from its root only (p/a/b.hi for p::a::b), never
	// from the module path. nil discovers them from SourcePath: the nearest
	// workspace manifest (hi.pkg) at or above the source resolves them
	// offline from hi.lock and the workspace's package store, its
	// directory joins the module path, and the source may import only the
	// packages the manifest requires (DiscoverImports). hibuild's workers
	// pass the packages it resolved, so they discover nothing.
	Packages map[string]pkgs.Root
	// SourcePath is the path of the compiled source, used only to locate
	// diagnostics; it is not part of the build key.
	SourcePath string
	// Provenance is the build provenance statement (JSON) embedded in the
	// artifact's manifest; nil embeds none.
	Provenance []byte
	// ProfileGenerate instruments native code to count block executions;
	// the program writes the counts to hilang.profile when it exits.
	ProfileGenerate bool
	// ProfileUse names a profile written by an instrumented build of the
	// same program, which then guides optimization.
	ProfileUse string
	// CacheDir is the content-addressed cache of backend queries and
	// proof payloads; empty keeps them in memory for one compilation.
	CacheDir string
	// Library compiles the module as a library object for separate
	// compilation: no entry, its functions exported under their
	// qualified names (backend separate.go). It needs --emit=obj.
	Library bool
	// Separate compiles each imported module to its own object instead of
	// optimizing the whole program together (the default, which inlines
	// and specializes across modules): calls into other modules become
	// relocations, and an executable is linked from the objects.
	Separate bool
	// Strict enforces release-grade validation: fails compilation on any
	// unverified pass, refused optimization change, or missing/inconclusive
	// requested external solver.
	Strict bool
	// DisableStages names individual backend optimization stages to disable
	// for per-pass A/B performance ablation (e.g. "aegraph", "vectorize").
	DisableStages []string
	// Link are C objects and static archives (.a) the executable links
	// (hic --link): the definitions of the program's foreign functions
	// (choices.md C21), by name and contents. They need --emit=elf on a
	// hosted target.
	Link []codegen.Foreign
}

// config is the normalized, validated form of Options used by the pipeline.
type config struct {
	target          string
	cpu             backend.Features
	emit            string
	opt             int
	solver          string
	freestanding    bool
	image           string
	arena           uint64 // 0: from the program (arenaFor)
	backend         string
	explain         bool
	llmStrategy     bool
	imports         Imports
	library         bool
	separate        bool
	profileGenerate bool
	profileUse      []byte
	cacheDir        string
	strict          bool
	disableStages   []string
	// link are the C objects and archives of Options.Link, read.
	link []codegen.Foreign
}

const (
	defaultEmit    = "obj"
	defaultSolver  = "both"
	defaultBackend = "custom"
	defaultOpt     = 4 // every optimization: compile time is spent for the best binary
)

// validEmit: an executable, a relocatable object, an assembly listing,
// LLVM IR, or check (the front and middle end with every proof obligation
// and pass certificate, no code generation: the output is the manifest).
// The domain artifacts (passes.DomainEmits) are the other modes.
var validEmit = [...]string{"elf", "obj", "asm", "llvm", "check"}

// EmitModes lists the supported --emit values.
func EmitModes() []string { return append(validEmit[:], passes.DomainEmits()...) }

var validSolver = [...]string{"z3", "cvc5", "both", "kernel"}
var validImage = [...]string{"bin", "hex"}
var validBackend = [...]string{"custom", "llvm"}

func normalizeOptions(o Options) (config, error) {
	c := config{
		target:          o.Target,
		emit:            o.Emit,
		opt:             o.Opt,
		solver:          o.Solver,
		freestanding:    o.Freestanding,
		image:           o.Image,
		backend:         o.Backend,
		explain:         o.Explain,
		llmStrategy:     o.LLMStrategy,
		imports:         Imports{Dirs: slices.Clone(o.ModulePath), Packages: o.Packages},
		library:         o.Library,
		separate:        o.Separate,
		profileGenerate: o.ProfileGenerate,
		cacheDir:        o.CacheDir,
		strict:          o.Strict,
		disableStages:   append([]string(nil), o.DisableStages...),
	}
	if o.ProfileUse != "" {
		if o.ProfileGenerate {
			return c, errors.New("a build either generates a profile or uses one")
		}
		data, err := os.ReadFile(o.ProfileUse)
		if err != nil {
			return c, fmt.Errorf("profile: %w", err)
		}
		c.profileUse = data
	}
	for name := range o.Packages {
		if name == "" || strings.Contains(name, ":") || name+"::" == std.Prefix {
			return c, fmt.Errorf("package %q: a package name is a namespace identifier other than std", name)
		}
	}
	if o.Packages == nil && o.SourcePath != "" {
		im, err := DiscoverImports(o.SourcePath, c.imports.Dirs)
		if err != nil {
			return c, err
		}
		c.imports = im
	}
	if !o.OptSet && o.Opt == 0 {
		c.opt = defaultOpt
	}

	target, cpu, err := ResolveTarget(c.target, o.TargetCPU, c.freestanding)
	if err != nil {
		return config{}, err
	}
	c.target, c.cpu = target, cpu

	// An *-unknown-none-elf triple is freestanding whether or not the flag was
	// supplied. The reverse is not true: asking for freestanding output while
	// naming a hosted target is a configuration error, never a silent rewrite.
	if strings.Contains(c.target, "-none-elf") {
		c.freestanding = true
	} else if c.freestanding {
		return config{}, fmt.Errorf("freestanding compilation requires a *-unknown-none-elf target, got %q", c.target)
	}

	if c.emit == "" {
		c.emit = defaultEmit
	}
	if c.emit == "object" {
		c.emit = "obj"
	}
	if !contains(validEmit[:], c.emit) && !passes.IsDomainEmit(c.emit) {
		return config{}, fmt.Errorf("unsupported emit mode %q (supported: %s)", c.emit, strings.Join(EmitModes(), ", "))
	}
	if c.backend == "" {
		c.backend = defaultBackend
	}
	if !contains(validBackend[:], c.backend) {
		return config{}, fmt.Errorf("unsupported backend %q (supported: %s)", c.backend, strings.Join(validBackend[:], ", "))
	}
	if c.solver == "" {
		c.solver = defaultSolver
	}
	if !contains(validSolver[:], c.solver) {
		return config{}, fmt.Errorf("unsupported solver %q (supported: %s)", c.solver, strings.Join(validSolver[:], ", "))
	}

	if c.opt < 0 || c.opt > 4 {
		return config{}, fmt.Errorf("opt level %d out of range (0..4)", c.opt)
	}

	if c.image != "" && !contains(validImage[:], c.image) {
		return config{}, fmt.Errorf("unsupported image format %q (supported: %s)", c.image, strings.Join(validImage[:], ", "))
	}
	if o.Arena != "" {
		if !c.freestanding {
			return config{}, fmt.Errorf("an arena size applies to a freestanding target, not %q", c.target)
		}
		n, err := parseBytes(o.Arena)
		if err != nil {
			return config{}, fmt.Errorf("arena size %q: %w", o.Arena, err)
		}
		c.arena = n
	}
	if c.library && c.emit != "obj" {
		return config{}, fmt.Errorf("a library is compiled to an object (--emit=obj), not %q", c.emit)
	}
	if (c.library || c.separate) && c.backend != "custom" {
		return config{}, fmt.Errorf("separate compilation needs the custom backend")
	}
	if c.image != "" && c.emit != "elf" && c.emit != "obj" {
		return config{}, fmt.Errorf("image format %q requires emit mode \"elf\" or \"obj\", got %q", c.image, c.emit)
	}
	if len(o.Link) > 0 {
		if c.emit != "elf" || c.backend != "custom" || c.freestanding {
			return config{}, errors.New("C objects and archives (--link) link into a hosted executable of the custom backend (--emit=elf)")
		}
		c.link = slices.Clone(o.Link)
	}

	return c, nil
}

// HostTriple is the target triple of the machine running the compiler, or
// of a freestanding image for its architecture.
func HostTriple(freestanding bool) (string, error) {
	arch, ok := hostArch()
	if !ok {
		return "", fmt.Errorf("no default target for a %s/%s host: name one with --target", runtime.GOOS, runtime.GOARCH)
	}
	if freestanding {
		return arch + "-unknown-none-elf", nil
	}
	return arch + "-unknown-linux-gnu", nil
}

// hostArch is the backend architecture name of the machine running the
// compiler, if it is a Linux machine the backend targets.
func hostArch() (string, bool) {
	if runtime.GOOS != "linux" {
		return "", false
	}
	arch, ok := map[string]string{"amd64": "x86_64", "arm64": "aarch64", "riscv64": "riscv64"}[runtime.GOARCH]
	return arch, ok
}

// ResolveTarget is the exact machine a build is for: the triple (empty
// selects the host's, freestanding or not) and the features of its CPU.
// cpu is a --target-cpu specification; native, the default, reads the
// host's /proc/cpuinfo and exists only when the target is the host, so a
// cross or freestanding build must name the machine it is for.
func ResolveTarget(triple, cpu string, freestanding bool) (string, backend.Features, error) {
	if triple == "" {
		host, err := HostTriple(freestanding)
		if err != nil {
			return "", 0, err
		}
		triple = host
	}
	if !codegen.IsSupported(triple) {
		supported := codegen.Supported()
		return "", 0, fmt.Errorf("unsupported target %q (supported: %s)", triple, strings.Join(supported, ", "))
	}
	features, err := resolveCPU(triple, cpu)
	return triple, features, err
}

func resolveCPU(triple, spec string) (backend.Features, error) {
	arch, err := backend.ParseTarget(triple)
	if err != nil {
		return 0, err
	}
	if !backend.HasCPU(arch) {
		if spec != "" {
			return 0, fmt.Errorf("--target-cpu does not apply to %s: the triple fixes its instruction set", triple)
		}
		return backend.FixedFeatures(triple), nil
	}
	if spec == "" {
		spec = "native"
	}
	native := func() (backend.Features, error) {
		host, ok := hostArch()
		if !ok || host != string(arch) || !strings.HasSuffix(triple, "-linux-gnu") {
			return 0, fmt.Errorf("target %s is not this machine, so it has no native CPU: name it with --target-cpu (for example %s)", triple, exampleCPU(arch))
		}
		info, err := os.ReadFile("/proc/cpuinfo")
		if err != nil {
			return 0, fmt.Errorf("reading the native CPU: %w", err)
		}
		return backend.CPUInfoFeatures(arch, string(info))
	}
	return backend.ParseCPU(arch, spec, native)
}

func exampleCPU(arch backend.Target) string {
	return map[backend.Target]string{backend.X86_64: "x86-64-v3", backend.AArch64: "armv8.1-a", backend.RISCV64: "rva22u64"}[arch]
}

func contains(list []string, value string) bool {
	for _, v := range list {
		if v == value {
			return true
		}
	}
	return false
}

// parseBytes reads a positive size in bytes: decimal digits with an
// optional K, M or G suffix (2^10, 2^20, 2^30).
func parseBytes(s string) (uint64, error) {
	shift := 0
	switch {
	case strings.HasSuffix(s, "K"):
		shift = 10
	case strings.HasSuffix(s, "M"):
		shift = 20
	case strings.HasSuffix(s, "G"):
		shift = 30
	}
	digits := s
	if shift > 0 {
		digits = s[:len(s)-1]
	}
	n, err := strconv.ParseUint(digits, 10, 64)
	if err != nil || n == 0 {
		return 0, errors.New("not a positive decimal size with an optional K, M or G")
	}
	if n > math.MaxUint64>>shift {
		return 0, errors.New("too large")
	}
	return n << shift, nil
}

// arenaPage is the granule a proved allocation bound is rounded up to.
const arenaPage = 4096

// arenaFor is the arena of a freestanding program md (choices.md C6):
// the size the options give, else the entry's proved constant
// allocation bound (core.AllocationBound) rounded up to a page, else
// codegen.DefaultArenaBytes. An allocation beyond it traps with 71.
func arenaFor(cfg config, md core.ModuleData) uint64 {
	if cfg.arena != 0 {
		return cfg.arena
	}
	if d := backend.EntryOf(md); d != nil {
		if n, ok := core.AllocationBound(d); ok && n <= math.MaxUint64-arenaPage {
			return max(arenaPage, (n+arenaPage-1)/arenaPage*arenaPage)
		}
	}
	return codegen.DefaultArenaBytes
}

// digestData is the set of compiler settings that must be content-hashed with
// the source. It intentionally excludes no field of Options.
func (c config) digestData() map[string]any {
	d := map[string]any{
		"target":           c.target,
		"cpu":              c.cpu.String(),
		"emit":             c.emit,
		"opt":              uint64(c.opt),
		"solver":           c.solver,
		"freestanding":     c.freestanding,
		"image":            c.image,
		"arena":            c.arena,
		"backend":          c.backend,
		"explain":          c.explain,
		"llm_strategy":     c.llmStrategy,
		"profile_generate": c.profileGenerate,
		"profile_use":      hash.Bytes(c.profileUse),
		"library":          c.library,
		"separate":         c.separate,
	}
	if len(c.link) > 0 {
		// The linked C code by content, in link order.
		var h []byte
		for _, f := range c.link {
			sum := hash.Bytes(f.Data)
			h = append(h, sum[:]...)
		}
		d["link"] = hash.Bytes(h)
	}
	return d
}

// resolver loads imports from the packages and the module path,
// recording each loaded file in loc (when non-nil) so diagnostics in
// imports name their paths. The imported source's hash pins it (checked
// by the elaborator against `hash` literals), and the interface seal of
// the importing module covers every linked declaration, so the search
// path itself is not part of the build key.
func (c config) resolver(loc *locator) core.Resolver {
	if len(c.imports.Dirs) == 0 && len(c.imports.Packages) == 0 {
		return nil
	}
	var loaded func(file, rel string, src []byte)
	if loc != nil {
		loaded = loc.add
	}
	return c.imports.resolver(loaded)
}

// Imports is where a source's imports are found: the roots of its
// packages and the module-path directories.
type Imports struct {
	Dirs     []string
	Packages map[string]pkgs.Root
	// Workspace is the directory of the workspace whose packages these
	// are; empty outside every workspace.
	Workspace string
	// graph is the discovered workspace's package graph, which checks the
	// source's imports; nil when the packages were given.
	graph *pkgs.Graph
}

// DiscoverImports is the import search of the source at path over the
// module-path directories dirs: the packages of the nearest workspace
// manifest at or above it, resolved offline (pkgs.Discover), with the
// workspace directory searched after dirs. Outside every workspace it is
// dirs alone.
func DiscoverImports(path string, dirs []string) (Imports, error) {
	w, err := pkgs.Discover(path)
	if err != nil || w == nil {
		return Imports{Dirs: dirs}, err
	}
	if !slices.Contains(dirs, w.Dir) {
		dirs = append(slices.Clone(dirs), w.Dir)
	}
	return Imports{Dirs: dirs, Packages: w.Graph.Roots(), Workspace: w.Dir, graph: w.Graph}, nil
}

// CheckSource checks the imports of the source at path against its
// workspace manifest: it may import only the packages the manifest
// requires, and defines no module a package owns. Given packages are not
// checked here (hibuild checked them).
func (im Imports) CheckSource(path string, src []byte) error {
	if im.graph == nil {
		return nil
	}
	_, err := im.graph.WorkspaceImports(map[string][]byte{path: src})
	return err
}

// ModuleResolver is the module loader over im: a module a package owns is
// read from that package's root, any other module a::b is the file a/b.hi
// in the first directory of im.Dirs that holds it. loaded, when non-nil,
// is told each file it reads. The standard library's modules (std::…) are
// not looked up here: the elaborator loads them from the sources embedded
// in the compiler (package hilang/std), so neither a package nor a
// directory on the module path can replace them.
func ModuleResolver(im Imports, loaded func(file string, src []byte)) core.Resolver {
	if loaded == nil {
		return im.resolver(nil)
	}
	return im.resolver(func(file, _ string, src []byte) { loaded(file, src) })
}

// resolver is ModuleResolver telling loaded each file it reads with its
// path rel under the root or directory that holds it (a/b.hi).
func (im Imports) resolver(loaded func(file, rel string, src []byte)) core.Resolver {
	return func(path string) ([]byte, error) {
		segments := strings.Split(path, "::")
		rel := strings.Join(segments, "/") + ".hi"
		if root, owned := im.Packages[segments[0]]; owned {
			src, file, err := root.ReadFile(segments[0], rel)
			if errors.Is(err, fs.ErrNotExist) {
				return nil, fmt.Errorf("package %s has no module %s", segments[0], path)
			}
			if err != nil {
				return nil, err
			}
			if loaded != nil {
				loaded(file, rel, src)
			}
			return src, nil
		}
		for _, dir := range im.Dirs {
			file := filepath.Join(dir, filepath.FromSlash(rel))
			src, err := os.ReadFile(file)
			if err == nil {
				if loaded != nil {
					loaded(file, rel, src)
				}
				return src, nil
			}
			if !errors.Is(err, fs.ErrNotExist) {
				return nil, err
			}
		}
		return nil, fmt.Errorf("module %s not found on the module path (%s)", path, strings.Join(im.Dirs, ", "))
	}
}
