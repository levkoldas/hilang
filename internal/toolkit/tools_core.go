package toolkit

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"slices"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"hilang/internal/build"
	"hilang/internal/codegen"
	"hilang/internal/compiler"
	"hilang/internal/dap"
	"hilang/internal/hash"
	"hilang/internal/lint"
	"hilang/internal/lsp"
	"hilang/internal/passes"
	"hilang/internal/pkgs"
	"hilang/internal/syntax"
	"hilang/internal/verify"
	"hilang/pkg/manifest"
)

func sourceArgs(f *Flags) []string {
	args := f.Args()
	if len(args) == 0 {
		return []string{"."}
	}
	return args
}

func loadOrReport(ctx *Context) ([]Source, bool) {
	srcs, err := LoadSources(sourceArgs(ctx.Flags))
	if err != nil {
		ctx.Error("E.IO", "cannot load sources: "+err.Error())
		return nil, false
	}
	if len(srcs) == 0 {
		ctx.Warn("E.IO.EMPTY", "no HILANG sources found")
	}
	return srcs, true
}

func textReport(title string, lines []string) string {
	var b strings.Builder
	b.WriteString(title)
	b.WriteByte('\n')
	for _, l := range lines {
		b.WriteString("  ")
		b.WriteString(l)
		b.WriteByte('\n')
	}
	return b.String()
}

func init() {
	Register(Command{
		Name:    "hic",
		Summary: "Compile HILANG sources: parse, elaborate, check, optimize, and emit target code.",
		Options: []Option{
			{Name: "target", Kind: FlagValue, Help: "target triple (default: this machine)"},
			{Name: "target-cpu", Kind: FlagValue, Help: "the exact CPU: native (default; this machine) or a level such as x86-64-v3, armv8.1-a, rva22u64, then ,+feature or ,-feature edits"},
			{Name: "emit", Kind: FlagValue, Default: "obj", Help: "elf|obj|asm|llvm|check (no code generation; the output is the manifest), or a domain artifact: " + strings.Join(passes.DomainEmits(), "|")},
			{Name: "backend", Kind: FlagValue, Default: "custom", Help: "custom|llvm"},
			{Name: "opt", Kind: FlagValue, Default: "4", Help: "optimization level 0..4 (default 4: every optimization)"},
			{Name: "solver", Kind: FlagValue, Default: "both", Help: "z3|cvc5|both|kernel"},
			{Name: "strict", Kind: FlagBool, Help: "enforce strict release validation (forbid unverified passes, refused changes, or missing requested solvers)"},
			{Name: "disable-pass", Kind: FlagList, Help: "disable a backend optimization stage for A/B measurements (repeatable)"},
			{Name: "freestanding", Kind: FlagBool, Help: "freestanding target"},
			{Name: "image", Kind: FlagValue, Default: "", Help: "bin|hex"},
			{Name: "arena", Kind: FlagValue, Default: "", Help: "freestanding arena size in bytes, with an optional K, M or G (default: the entry's proved allocation bound, else 64M)"},
			{Name: "explain", Kind: FlagBool, Help: "emit structured JSON explanations"},
			{Name: "llm-strategy", Kind: FlagBool, Help: "use LLM-guided proof synthesis strategy"},
			{Name: "module-path", Kind: FlagList, Help: "directory searched for imports (a::b is a/b.hi); repeatable"},
			{Name: "library", Kind: FlagBool, Help: "compile a module as a library object for separate compilation (with --emit=obj)"},
			{Name: "separate", Kind: FlagBool, Help: "compile each imported module to its own object and link them (default: whole-program optimization)"},
			{Name: "link", Kind: FlagList, Help: "a C object or static archive (.a) defining foreign functions, linked into the executable (--emit=elf); repeatable"},
			{Name: "profile-generate", Kind: FlagBool, Help: "instrument native code; the program writes hilang.profile at exit"},
			{Name: "profile-use", Kind: FlagValue, Help: "optimize with a profile an instrumented build wrote"},
			{Name: "cache-dir", Kind: FlagValue, Default: "", Help: "content-addressed cache for backend queries (empty: in-memory)"},
			{Name: "profile", Kind: FlagBool, Help: "include timing profile facts"},
			{Name: "repro", Kind: FlagBool, Help: "verify byte-identical output under different parallelism"},
			{Name: "manifest", Kind: FlagBool, Help: "write a JSON manifest sidecar"},
			{Name: "worker", Kind: FlagBool, Help: "run as a persistent length-prefixed worker"},
			{Name: "request", Kind: FlagValue, Help: "compile the worker request in this JSON file (with --response)"},
			{Name: "response", Kind: FlagValue, Help: "write the worker response for --request to this file"},
			{Name: "output", Short: "o", Kind: FlagValue, Default: "-", Help: "output path"},
			{Name: "cpuprofile", Kind: FlagValue, Help: "write a pprof CPU profile of the compilation to this file"},
		},
		Run: runHicProfiled,
	})
	Register(Command{
		Name:    "hibuild",
		Summary: "Hermetic, cached builds from a Starlark BUILD.hi file (local CAS, REAPI remote cache, sandboxed actions).",
		Options: []Option{
			{Name: "config", Kind: FlagValue, Default: "BUILD.hi", Help: "build config path"},
			{Name: "remote", Kind: FlagValue, Help: "REAPI v2 cache endpoint grpc://host:port[/instance]"},
			{Name: "sandbox", Kind: FlagValue, Default: "linux", Help: "linux (user/mount/net/pid namespaces + seccomp) | none"},
			{Name: "hic", Kind: FlagValue, Help: "hic binary for the persistent worker (default: beside hibuild, then PATH)"},
			{Name: "dry-run", Kind: FlagBool, Help: "use caches but execute nothing"},
			{Name: "remote-exec", Kind: FlagList, Help: "REAPI v2 endpoint grpc://host:port that executes actions; repeat for interchangeable workers"},
			{Name: "listen", Kind: FlagValue, Default: "127.0.0.1:8980", Help: "serve: address to listen on"},
			{Name: "root", Kind: FlagValue, Default: ".hiserve", Help: "serve/release: workspace or repository root"},
			{Name: "out", Kind: FlagValue, Default: "dist/release", Help: "release/verify-release: output bundle directory"},
			{Name: "lock", Kind: FlagBool, Help: "write hi.lock"},
			{Name: "verify-lock", Kind: FlagBool, Help: "fail on lockfile drift"},
			{Name: "plan", Kind: FlagValue, Help: "write the serialized plan to a file"},
			{Name: "max-actions", Kind: FlagValue, Default: "0", Help: "action budget (0 = unlimited)"},
		},
		Run: runHibuild,
	})
	Register(Command{
		Name:    "hils",
		Summary: "LSP 3.18 language server: diagnostics and lint fixes, hover with proof state, definitions, references, rename, completion, signature help, inlay hints, semantic tokens, symbols and formatting.",
		Options: []Option{
			{Name: "stdio", Kind: FlagBool, Help: "use stdio framing"},
			{Name: "port", Kind: FlagValue, Help: "TCP port for LSP JSON-RPC"},
		},
		Run: runHils,
	})
	Register(Command{
		Name:    "hidap",
		Summary: "Debug Adapter Protocol adapter: debugs native executables under ptrace (DWARF line table, call frame unwinding, parameter locations) with proof, effect, grade and region scopes.",
		Options: []Option{
			{Name: "stdio", Kind: FlagBool, Help: "use stdio framing"},
			{Name: "port", Kind: FlagValue, Help: "TCP port for DAP"},
		},
		Run: runHidap,
	})
	Register(Command{
		Name:    "hitest",
		Summary: "Run unit, cross-target, property, golden, fuzz, metamorphic, repro, kernel-corpus, differential and cost tests.",
		Options: []Option{
			{Name: "suite", Kind: FlagValue, Default: ".", Help: "test suite file or directory"},
			{Name: "module-path", Kind: FlagList, Help: "import directory searched before the suite root; repeatable"},
			{Name: "domains", Kind: FlagBool, Help: "run the foundational (parse, check, codegen, validation) and domain-tool semantic suites"},
			{Name: "domain-out", Kind: FlagValue, Help: "write the domain suite report to a JSON file"},
			{Name: "mode", Kind: FlagValue, Default: "all", Help: "unit|cross|matrix|property|golden|fuzz|metamorphic|repro|kernel|reject|differential|cost|perf|ab|conformance|all (all: unit, property, golden, kernel, reject, differential, cost)"},
			{Name: "cross", Kind: FlagValue, Help: "run each program on these targets (comma-separated triples, or all) and compare with this machine"},
			{Name: "update", Kind: FlagBool, Help: "golden: (re)write the .golden sidecars from this run; conformance: (re)write docs/reference/conformance-audit.md"},
			{Name: "cases", Kind: FlagValue, Default: "100", Help: "property: generated inputs per property"},
			{Name: "iterations", Kind: FlagValue, Default: "200", Help: "fuzz: mutated inputs per program"},
			{Name: "kernel-corpus", Kind: FlagValue, Help: "kernel: corpus directory with accept/ and reject/ (default: <suite>/kernel)"},
			{Name: "opt", Kind: FlagValue, Default: "4", Help: "optimization level 0..4 (default 4: every optimization)"},
			{Name: "seed", Kind: FlagValue, Default: "0", Help: "deterministic property and fuzz seed"},
		},
		Run: runHitest,
	})
	Register(Command{
		Name:    "hifmt",
		Summary: "Deterministic, hash-stable formatter for HILANG sources.",
		Options: []Option{
			{Name: "check", Kind: FlagBool, Help: "report differences without writing"},
			{Name: "write", Kind: FlagBool, Help: "rewrite files in place"},
		},
		Run: runHifmt,
	})
	Register(Command{
		Name:    "hilint",
		Summary: "Agent-facing lints for proofs, effect rows, grades, and contracts.",
		Options: []Option{
			{Name: "level", Kind: FlagValue, Default: "warn", Help: "warn|error"},
			{Name: "rules", Kind: FlagList, Help: "only run named rules: unused-binding, shadowing, redundant-refinement, unreachable-arm, wide-effect-row, missing-total"},
			{Name: "fix", Kind: FlagBool, Help: "apply the fix-its to the sources"},
		},
		Run: runHilint,
	})
	Register(Command{
		Name:    "hidoc",
		Summary: "Generate deterministic documentation from /// docs and declarations.",
		Options: []Option{
			{Name: "out", Kind: FlagValue, Default: "docs", Help: "output directory"},
			{Name: "module-path", Kind: FlagList, Help: "directory searched for imports; repeatable"},
		},
		Run: runHidoc,
	})
	Register(Command{
		Name:    "hirepl",
		Summary: "REPL: declarations join an incrementally elaborated session; expressions of any type are evaluated under the backend's reference interpreter and printed with their Display instance.",
		Options: []Option{
			{Name: "target", Kind: FlagValue, Help: "target triple (default: this machine)"},
			{Name: "target-cpu", Kind: FlagValue, Help: "the exact CPU (default: native)"},
			{Name: "module-path", Kind: FlagList, Help: "directory searched for imports; repeatable"},
		},
		Run: runHirepl,
	})
	Register(Command{
		Name:    "himanifest",
		Summary: "Show or verify an artifact's .note.hilang.manifest and proof chain.",
		Options: []Option{
			{Name: "source", Kind: FlagValue, Help: "also check that the artifact was compiled from this source file"},
			{Name: "strict", Kind: FlagBool, Help: "fail on any unverified pass, refused optimization change, or Axiom A13 violation"},
			{Name: "require-provenance", Kind: FlagBool, Help: "fail if SLSA v1.1 build provenance is missing"},
			{Name: "require-machine-proof", Kind: FlagBool, Help: "fail if any function fell back to structural decoded validation instead of machine-value-graph"},
		},
		Run: runHimanifest,
	})
	Register(Command{
		Name:    "hiboot",
		Summary: "Bootstrap inventory (tools, standard library, passes, targets) and, with --verify, the rebuild chain.",
		Options: []Option{
			{Name: "verify", Kind: FlagBool, Help: "verify the bootstrap chain: pinned inputs, hic rebuilt twice byte-identically, both rebuilds and this toolchain emitting identical outputs, and the front end written in HILANG (stage hi1) matching the Go front end on every source of the tree"},
			{Name: "src", Kind: FlagValue, Default: ".", Help: "the HILANG source tree (module root with go.mod) to rebuild"},
		},
		Run: runHiboot,
	})
}

// runHicProfiled runs hic under the pprof CPU profiler when --cpuprofile
// names a file (`go tool pprof hic <file>` reads it). SIGINT or SIGTERM
// (a timeout killing a slow compile) stops the profiler and flushes the
// file before exiting, so an interrupted compile still leaves a profile.
func runHicProfiled(ctx *Context) Result {
	path := ctx.Flags.String("cpuprofile")
	if path == "" {
		return runHic(ctx)
	}
	out, err := os.Create(path)
	if err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitError}
	}
	if err := pprof.StartCPUProfile(out); err != nil {
		out.Close()
		ctx.Error("E.IO", "cpu profile: "+err.Error())
		return Result{Code: ExitError}
	}
	var once sync.Once
	var closeErr error
	stop := func() {
		once.Do(func() {
			pprof.StopCPUProfile()
			closeErr = out.Close()
		})
	}
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, os.Interrupt, syscall.SIGTERM)
	done := make(chan struct{})
	go func() {
		select {
		case sig := <-sigs:
			stop()
			code := 130
			if sig == syscall.SIGTERM {
				code = 143
			}
			if closeErr != nil {
				fmt.Fprintln(os.Stderr, "hic: cpu profile:", closeErr)
			}
			os.Exit(code)
		case <-done:
		}
	}()
	res := runHic(ctx)
	signal.Stop(sigs)
	close(done)
	stop()
	if closeErr != nil {
		ctx.Error("E.IO", "cpu profile: "+closeErr.Error())
		res.Code = max(res.Code, ExitError)
	}
	return res
}

func runHic(ctx *Context) Result {
	f := ctx.Flags
	if f.Bool("worker") {
		return runHicWorker(ctx)
	}
	if req := f.String("request"); req != "" {
		return runHicRequest(ctx, req, f.String("response"))
	}
	if objects := objectArgs(f); len(objects) > 0 {
		return runHicLink(ctx, objects)
	}
	srcs, ok := loadOrReport(ctx)
	if !ok {
		return Result{Code: ExitError}
	}
	opt := CompilerOptions(f)
	opt.Emit = strings.ToLower(opt.Emit)
	foreign, err := readForeign(f.Strings("link"))
	if err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitError}
	}
	opt.Link = foreign
	if f.Bool("repro") {
		// A persistent cache carries saturated e-graphs across
		// compilations (backend egraph_merge.go), so the output would
		// depend on its history; reproducible builds compile without it.
		opt.CacheDir = ""
	}
	if !slices.Contains(compiler.EmitModes(), opt.Emit) {
		ctx.Error("E.TARGET.EMIT", "unsupported emit format: "+opt.Emit)
		return Result{Code: ExitTarget}
	}
	if opt.Opt < 0 || opt.Opt > 4 {
		ctx.Error("E.TARGET.OPT", "opt level must be 0..4")
		return Result{Code: ExitTarget}
	}
	switch opt.Solver {
	case "z3", "cvc5", "both", "kernel":
	default:
		ctx.Error("E.TARGET.SOLVER", "unsupported solver: "+opt.Solver)
		return Result{Code: ExitTarget}
	}
	triple, cpu, err := compiler.ResolveTarget(opt.Target, opt.TargetCPU, opt.Freestanding)
	if err != nil {
		ctx.Error("E.TARGET.CPU", err.Error())
		return Result{Code: ExitTarget}
	}
	opt.Target = triple
	roots, err := programRoots(srcs, opt.ModulePath)
	if err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitError}
	}
	if len(roots) > 1 {
		paths := make([]string, len(roots))
		for i, r := range roots {
			paths[i] = r.Path
		}
		ctx.Error("E.HIC.PROGRAMS", fmt.Sprintf("%d independent programs (%s) cannot be compiled into one output: "+
			"an output holds one program, whose other sources it imports", len(roots), strings.Join(paths, ", ")))
		return Result{Code: ExitError}
	}
	data := map[string]any{"target": opt.Target, "targetCpu": cpu.Names(), "emit": opt.Emit, "files": []map[string]any{}}
	if len(roots) == 0 {
		return Result{Code: ExitOK, Data: data, Text: "hic: no sources\n"}
	}
	root := roots[0]
	compileStart := time.Now()
	cres, err := Compile(root, opt)
	compileElapsed := time.Since(compileStart)
	for _, d := range cres.Diagnostics {
		ctx.Diag(d)
	}
	code := ClassifyDiagnostics(cres.Diagnostics)
	if err != nil && code == ExitOK {
		code = ExitInternal
	}
	if opt.Explain {
		for _, line := range cres.Report.Diagnostics {
			ctx.Diag(NewDiagnostic("info", "I.EXPLAIN", Span{}, line).WithFact("kind", "explanation"))
		}
	}
	rep := cres.Report
	file := map[string]any{
		"path": root.Path, "hash": root.Hash.String(), "bytes": len(cres.Output),
		"obligations": rep.Obligations, "proofsErased": rep.ProofsErased,
		"passes": rep.Passes, "manifest": cres.ManifestHash.String(),
	}
	data["files"] = []map[string]any{file}
	data["obligations"] = rep.Obligations
	data["proofsErased"] = rep.ProofsErased
	data["passes"] = rep.Passes
	if code != ExitOK {
		return Result{Code: code, Data: data}
	}
	if f.Bool("repro") {
		compileVariant := func(procs int, env map[string]string, path string) ([]byte, error) {
			old := runtime.GOMAXPROCS(procs)
			defer runtime.GOMAXPROCS(old)
			for k, v := range env {
				prev, had := os.LookupEnv(k)
				if err := os.Setenv(k, v); err != nil {
					return nil, err
				}
				defer func() {
					if had {
						os.Setenv(k, prev)
					} else {
						os.Unsetenv(k)
					}
				}()
			}
			o := opt
			o.SourcePath = path
			out, _, err := compiler.Compile(root.Data, o)
			return out, err
		}
		one, errOne := compileVariant(1, nil, root.Path)
		four, errFour := compileVariant(4, nil, root.Path)
		envRun, errEnv := compileVariant(2, map[string]string{"TZ": "Asia/Kathmandu", "LANG": "tr_TR.UTF-8"}, root.Path)
		pathRun, errPath := compileVariant(1, nil, "/elsewhere/relocated/"+filepath.Base(root.Path))
		if err := errors.Join(errOne, errFour, errEnv, errPath); err != nil {
			ctx.Error("E.REPRO", root.Path+": reproducibility compilation failed: "+err.Error())
			return Result{Code: ExitError, Data: data}
		}
		for _, check := range []struct {
			label string
			out   []byte
		}{
			{"GOMAXPROCS=4", four},
			{"environment", envRun},
			{"relocated-path", pathRun},
		} {
			result := verify.ByteIdentical(one, check.out)
			if !result.OK {
				ctx.Error("E.REPRO", fmt.Sprintf("%s (%s): %s (%s vs %s)", root.Path, check.label, result.Message, result.Expected.String(), result.Actual.String()))
				return Result{Code: ExitError, Data: data}
			}
		}
		ctx.Diag(NewDiagnostic("info", "I.REPRO", Span{}, "byte-identical across GOMAXPROCS, environment, and path").
			WithFact("file", root.Path).
			WithFact("hash", hash.Bytes(one).String()))
	}
	outPath := f.String("output")
	if f.Bool("manifest") && outPath != "-" {
		m := map[string]any{
			"schema": "hilang.manifest", "version": 1, "compiler": compiler.Version,
			"target": opt.Target, "targetCpu": cpu.Names(), "emit": opt.Emit, "opt": opt.Opt, "solver": opt.Solver,
			"files": data["files"], "obligations": rep.Obligations, "proofsErased": rep.ProofsErased,
			"passes": rep.Passes, "outputHash": hashBytes(cres.Output),
		}
		b, err := json.MarshalIndent(m, "", "  ")
		if err != nil {
			ctx.Error("E.INTERNAL", err.Error())
			return Result{Code: ExitInternal, Data: data}
		}
		if err := writeFileAtomic(outPath+".manifest.json", append(b, '\n'), 0o644); err != nil {
			ctx.Error("E.IO.MANIFEST", err.Error())
			return Result{Code: ExitInternal, Data: data}
		}
	}
	if err := WriteOutput(ctx, outPath, cres.Output); err != nil {
		ctx.Error("E.IO.OUTPUT", err.Error())
		return Result{Code: ExitInternal, Data: data}
	}
	if f.Bool("profile") {
		textBytes := verify.ELFTextSize(cres.Output)
		fnSizes := verify.ELFFunctionSizes(cres.Output)
		compileMs := float64(compileElapsed.Nanoseconds()) / 1e6
		prof := map[string]any{
			"compile_ms":   compileMs,
			"output_bytes": len(cres.Output),
			"text_bytes":   textBytes,
			"files":        len(srcs),
			"obligations":  rep.Obligations,
			"proofsErased": rep.ProofsErased,
		}
		if len(fnSizes) > 0 {
			prof["functions"] = fnSizes
		}
		data["profile"] = prof
		ctx.Diag(NewDiagnostic("info", "I.PROFILE", Span{}, "compilation profile").
			WithFact("compileMs", fmt.Sprintf("%.2f", compileMs)).
			WithFact("outputBytes", fmt.Sprint(len(cres.Output))).
			WithFact("textBytes", fmt.Sprint(textBytes)).
			WithFact("functions", fmt.Sprint(len(fnSizes))).
			WithFact("files", fmt.Sprint(len(srcs))).
			WithFact("obligations", fmt.Sprint(rep.Obligations)).
			WithFact("proofsErased", fmt.Sprint(rep.ProofsErased)))
	}
	lines := []string{
		fmt.Sprintf("%s -> %s (%d obligations)", root.Path, opt.Emit, rep.Obligations),
		"passes: " + rep.Passes.String(),
	}
	return Result{Code: ExitOK, Data: data, Text: textReport("hic: compiled "+fmt.Sprint(len(srcs))+" file(s)", lines)}
}

// objectArgs are the arguments naming relocatable objects (*.o).
func objectArgs(f *Flags) []string {
	var out []string
	for _, a := range f.Args() {
		if strings.HasSuffix(a, ".o") {
			out = append(out, a)
		}
	}
	return out
}

// runHicLink links separately compiled objects (hic --emit=elf a.o b.o)
// into an executable with HILANG's linker (internal/link).
func runHicLink(ctx *Context, objects []string) Result {
	f := ctx.Flags
	if len(objects) != len(f.Args()) {
		ctx.Error("E.HIC.LINK", "compile the sources to objects first (--emit=obj), then link the objects alone")
		return Result{Code: ExitError}
	}
	if e := strings.ToLower(f.String("emit")); e != "elf" {
		ctx.Error("E.HIC.LINK", "objects link into an executable: use --emit=elf, not "+e)
		return Result{Code: ExitError}
	}
	triple, _, err := compiler.ResolveTarget(f.String("target"), f.String("target-cpu"), f.Bool("freestanding"))
	if err != nil {
		ctx.Error("E.TARGET.CPU", err.Error())
		return Result{Code: ExitTarget}
	}
	data := make([][]byte, len(objects))
	for i, path := range objects {
		if data[i], err = os.ReadFile(path); err != nil {
			ctx.Error("E.IO", err.Error())
			return Result{Code: ExitError}
		}
	}
	foreign, err := readForeign(f.Strings("link"))
	if err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitError}
	}
	exe, err := codegen.Link(triple, objects, data, foreign)
	if err != nil {
		ctx.Error("E.LINK", err.Error())
		return Result{Code: ExitError}
	}
	if image := f.String("image"); image != "" {
		if exe, err = codegen.Image(exe, image); err != nil {
			ctx.Error("E.IMAGE", err.Error())
			return Result{Code: ExitError}
		}
	}
	if err := WriteOutput(ctx, f.String("output"), exe); err != nil {
		ctx.Error("E.IO.OUTPUT", err.Error())
		return Result{Code: ExitInternal}
	}
	return Result{Code: ExitOK, Data: map[string]any{"target": triple, "objects": objects, "bytes": len(exe)},
		Text: fmt.Sprintf("hic: linked %d object(s)\n", len(objects))}
}

// readForeign reads the C objects and archives of hic --link.
func readForeign(paths []string) ([]codegen.Foreign, error) {
	var out []codegen.Foreign
	for _, path := range paths {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, err
		}
		out = append(out, codegen.Foreign{Name: path, Data: data})
	}
	return out, nil
}

// programRoots returns the sources no other listed source imports: the
// programs among srcs. A source whose module a::b is resolved by an import
// of another source (as a/b.hi under a module-path directory) belongs to
// that program. Unparsable sources are roots, so their errors are reported.
func programRoots(srcs []Source, modulePath []string) ([]Source, error) {
	imported := map[string]bool{}
	for _, s := range srcs {
		f, err := syntax.Parse(s.Data, s.Hash)
		if err != nil {
			continue
		}
		for _, d := range f.Decls {
			if d.Kind != syntax.DeclImport {
				continue
			}
			rel := filepath.Join(strings.Split(d.Path, "::")...) + ".hi"
			for _, dir := range modulePath {
				abs, err := filepath.Abs(filepath.Join(dir, rel))
				if err != nil {
					return nil, err
				}
				_, err = os.Stat(abs)
				if err == nil {
					imported[abs] = true
					break
				}
				if !errors.Is(err, fs.ErrNotExist) {
					return nil, err
				}
			}
		}
	}
	var roots []Source
	for _, s := range srcs {
		abs, err := filepath.Abs(s.Path)
		if err != nil {
			return nil, err
		}
		if !imported[abs] {
			roots = append(roots, s)
		}
	}
	return roots, nil
}

// runHicWorker implements the persistent worker protocol used by hibuild:
// 4-byte big-endian length followed by a JSON request, and the same framing
// for the response.
// runHicRequest compiles one worker request read from a file and writes
// the response to another: the persistent worker's protocol as a single
// command, which remote executors run.
func runHicRequest(ctx *Context, reqPath, respPath string) Result {
	if respPath == "" {
		ctx.Error("E.WORKER.REQUEST", "--request needs --response")
		return Result{Code: ExitError}
	}
	data, err := os.ReadFile(reqPath)
	if err != nil {
		ctx.Error("E.WORKER.REQUEST", err.Error())
		return Result{Code: ExitError}
	}
	var req build.WorkerRequest
	if err := json.Unmarshal(data, &req); err != nil {
		ctx.Error("E.WORKER.REQUEST", err.Error())
		return Result{Code: ExitError}
	}
	out, err := json.Marshal(serveWorkerRequest(req))
	if err == nil {
		err = writeFileAtomic(respPath, out, 0o644)
	}
	if err != nil {
		ctx.Error("E.WORKER.RESPONSE", err.Error())
		return Result{Code: ExitInternal}
	}
	return Result{Code: ExitOK, Text: "hic: wrote " + respPath + "\n"}
}

// runHicWorker serves the persistent worker protocol hibuild uses
// (build.ReadFrame/WriteFrame framing of build.WorkerRequest and
// build.WorkerResponse). Each request carries its source and every module
// it may import, so the worker reads no workspace file.
func runHicWorker(ctx *Context) Result {
	count := 0
	for {
		var req build.WorkerRequest
		err := build.ReadFrame(ctx.Stdin, &req)
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			ctx.Error("E.WORKER.REQUEST", err.Error())
			return Result{Code: ExitInternal}
		}
		resp := serveWorkerRequest(req)
		if err := build.WriteFrame(ctx.Stdout, resp); err != nil {
			ctx.Error("E.WORKER.RESPONSE", err.Error())
			return Result{Code: ExitInternal}
		}
		count++
	}
	return Result{Code: ExitOK, Data: map[string]any{"requests": count},
		Text: fmt.Sprintf("hic worker: served %d request(s)\n", count)}
}

func serveWorkerRequest(req build.WorkerRequest) build.WorkerResponse {
	resp := build.WorkerResponse{Diagnostics: []string{}, Solvers: []string{}}
	opt := compiler.Options{
		Target: req.Target, TargetCPU: req.TargetCPU, Emit: req.Emit, Opt: req.Opt, OptSet: true,
		Solver: req.Solver, SourcePath: req.SourcePath,
		Provenance: req.Provenance, Link: req.Link,
	}
	if opt.Emit == "" {
		opt.Emit = "obj"
	}
	if opt.Solver == "" {
		opt.Solver = "z3"
	}
	// The packages hibuild resolved, read from the request: the worker
	// discovers none of its own.
	opt.Packages = make(map[string]pkgs.Root, len(req.Packages))
	for name, files := range req.Packages {
		opt.Packages[name] = pkgs.Root{Files: files}
	}
	if len(req.Modules) > 0 {
		dir, err := os.MkdirTemp("", "hic-worker-")
		if err != nil {
			resp.Error = err.Error()
			return resp
		}
		defer os.RemoveAll(dir)
		if err := stageFiles(dir, req.Modules); err != nil {
			resp.Error = err.Error()
			return resp
		}
		opt.ModulePath = []string{dir}
	}
	out, rep, err := compiler.Compile(req.Source, opt)
	resp.Output, resp.Obligations, resp.ProofsErased, resp.Passes = out, rep.Obligations, rep.ProofsErased, rep.Passes
	resp.Diagnostics = append(resp.Diagnostics, rep.Diagnostics...)
	for _, line := range rep.Diagnostics {
		if d := ParseDiagnosticLine(line, "I.SOLVER"); d.Code == "I.SOLVER" {
			for _, f := range d.Facts {
				if f.Kind == "method" {
					resp.Solvers = append(resp.Solvers, strings.Split(f.Value, "+")...)
				}
			}
		}
	}
	if err != nil {
		resp.Error = err.Error()
	}
	return resp
}

// stageFiles writes files (relative path → bytes) read-only under dir.
func stageFiles(dir string, files map[string][]byte) error {
	for path, data := range files {
		if !filepath.IsLocal(path) {
			return fmt.Errorf("path %s is not relative", path)
		}
		full := filepath.Join(dir, path)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(full, data, 0o444); err != nil {
			return err
		}
	}
	return nil
}

func hashBytes(b []byte) string {
	return hash.Bytes(b).String()
}

func runHibuild(ctx *Context) Result {
	f := ctx.Flags
	if args := f.Args(); len(args) > 0 {
		switch args[0] {
		case "serve":
			if len(args) != 1 {
				ctx.Error("E.CLI.ARGS", "usage: hibuild serve --listen ADDR --root DIR")
				return Result{Code: ExitError}
			}
			return runHibuildServe(ctx)
		case "release":
			repo := f.String("root")
			if repo == ".hiserve" || repo == "" {
				repo = "."
			}
			outDir := f.String("out")
			summary, err := verify.BuildReleaseBundle(repo, outDir)
			if err != nil {
				ctx.Error("E.RELEASE", err.Error())
				return Result{Code: ExitError}
			}
			if err := verify.VerifyReleaseBundle(outDir); err != nil {
				ctx.Error("E.RELEASE.VERIFY", err.Error())
				return Result{Code: ExitError}
			}
			return Result{
				Code: ExitOK,
				Data: summary,
				Text: textReport("hibuild release", []string{
					fmt.Sprintf("version: %s (%s)", summary.Version, summary.Target),
					fmt.Sprintf("tools: %d, std files: %d, subjects: %d, reproducible: %v",
						summary.ToolCount, summary.StdFileCount, len(summary.Subjects), summary.Reproducible),
					"bundle: " + outDir,
				}),
			}
		case "verify-release":
			outDir := f.String("out")
			if err := verify.VerifyReleaseBundle(outDir); err != nil {
				ctx.Error("E.RELEASE.VERIFY", err.Error())
				return Result{Code: ExitError}
			}
			return Result{
				Code: ExitOK,
				Data: map[string]any{"bundle": outDir, "verified": true},
				Text: fmt.Sprintf("hibuild verify-release: %s verified\n", outDir),
			}
		default:
			ctx.Error("E.CLI.ARGS", "usage: hibuild [flags] | hibuild serve | hibuild release --out DIR | hibuild verify-release --out DIR")
			return Result{Code: ExitError}
		}
	}
	rep, err := build.Run(context.Background(), build.Options{
		RemoteExec: f.Strings("remote-exec"),
		ConfigPath: f.String("config"), Remote: f.String("remote"),
		Sandbox: f.String("sandbox"), DryRun: f.Bool("dry-run"), Lock: f.Bool("lock"),
		VerifyLock: f.Bool("verify-lock"), PlanPath: f.String("plan"), MaxActions: f.Int("max-actions"),
		Hic: f.String("hic"), Stdout: ctx.Stderr, Stderr: ctx.Stderr,
	})
	code := ExitOK
	failed := false
	for _, a := range rep.Actions {
		failed = failed || a.Status == "failed"
	}
	switch {
	case err == nil:
	case failed:
		code = ExitProof // hibuild: 2 is an action failure
		ctx.Error("E.BUILD.ACTION", err.Error())
	case errors.Is(err, build.ErrDryRun):
		ctx.Info("I.BUILD.DRYRUN", err.Error())
	default:
		code = ExitError
		ctx.Error("E.BUILD.PLAN", err.Error())
	}
	lines := []string{fmt.Sprintf("config: %s", rep.Config),
		fmt.Sprintf("actions: %d (executed %d of which remotely %d, cached %d, remote cache hits %d)",
			len(rep.Actions), rep.Executed, rep.RemoteExecuted, rep.Cached, rep.RemoteHits)}
	for _, a := range rep.Actions {
		key := a.Key
		if len(key) > 12 {
			key = key[:12]
		}
		line := fmt.Sprintf("%s: %s %s", a.Name, a.Status, key)
		if a.Worker != "" {
			line += " on " + a.Worker
		}
		lines = append(lines, line)
	}
	return Result{Code: code, Data: rep, Text: textReport("hibuild", lines)}
}

// runHibuildServe runs a REAPI v2 endpoint that caches and executes
// actions in the sandbox with this toolchain's hic.
func runHibuildServe(ctx *Context) Result {
	f := ctx.Flags
	hic := f.String("hic")
	if hic == "" {
		self, err := os.Executable()
		if err != nil {
			ctx.Error("E.SERVE", err.Error())
			return Result{Code: ExitInternal}
		}
		hic = filepath.Join(filepath.Dir(self), "hic")
	}
	sandbox := f.String("sandbox")
	srv, err := build.NewServer("hibuild serve "+f.String("listen"), f.String("root"), hic, sandbox)
	if err != nil {
		ctx.Error("E.SERVE", err.Error())
		return Result{Code: ExitInternal}
	}
	lis, err := net.Listen("tcp", f.String("listen"))
	if err != nil {
		ctx.Error("E.SERVE", err.Error())
		return Result{Code: ExitInternal}
	}
	fmt.Fprintf(ctx.Stderr, "hibuild serve: REAPI v2 on grpc://%s (root %s)\n", lis.Addr(), f.String("root"))
	if err := srv.Serve(lis); err != nil {
		ctx.Error("E.SERVE", err.Error())
		return Result{Code: ExitInternal}
	}
	return Result{Code: ExitOK}
}

func runHils(ctx *Context) Result {
	opt := lsp.Options{Stdio: ctx.Flags.Bool("stdio"), Port: ctx.Flags.Int("port"), Root: ctx.Dir, Log: ctx.Stderr}
	if !opt.Stdio && opt.Port == 0 {
		opt.Stdio = true
	}
	srv, err := lsp.New(opt)
	if err != nil {
		ctx.Error("E.LSP", err.Error())
		return Result{Code: ExitInternal}
	}
	if err := srv.Serve(ctx.Stdin, ctx.Stdout); err != nil {
		ctx.Error("E.LSP.SERVE", err.Error())
		return Result{Code: ExitInternal}
	}
	return Result{Code: ExitOK, Text: "hils: server exited cleanly\n", Data: map[string]any{"port": opt.Port, "stdio": opt.Stdio}}
}

func runHidap(ctx *Context) Result {
	opt := dap.Options{Stdio: ctx.Flags.Bool("stdio"), Port: ctx.Flags.Int("port")}
	if !opt.Stdio && opt.Port == 0 {
		opt.Stdio = true
	}
	srv, err := dap.New(opt)
	if err != nil {
		ctx.Error("E.DAP", err.Error())
		return Result{Code: ExitInternal}
	}
	if err := srv.Serve(ctx.Stdin, ctx.Stdout); err != nil {
		ctx.Error("E.DAP.SERVE", err.Error())
		return Result{Code: ExitInternal}
	}
	res := Result{Code: ExitOK, Data: map[string]any{"port": opt.Port, "stdio": opt.Stdio}}
	if !opt.Stdio {
		// With --stdio, stdout carries the protocol and nothing follows it.
		res.Text = "hidap: adapter exited cleanly\n"
	}
	return res
}

// hitestModes are the suites `--mode all` runs; cross, matrix, fuzz,
// metamorphic and repro build each program many times and run when named.
var hitestModes = []string{"unit", "property", "golden", "kernel", "reject", "differential", "cost"}

// runRecordedBench runs the benchmark suite mode (perf or ab) for suite
// and records its outcome as evidence for the conformance audit of the
// module whose benchmarks it ran (verify.StartEvidence); a run that cannot
// be recorded adds a failed case.
func runRecordedBench(suite, mode string, run func(benchDir string) []verify.Case) []verify.Case {
	benchDir := suite
	if info, err := os.Stat(filepath.Join(suite, "benchmarks")); err == nil && info.IsDir() {
		benchDir = filepath.Join(suite, "benchmarks")
	} else if info, err := os.Stat("benchmarks"); err == nil && info.IsDir() {
		if _, err := verify.LoadBenchmarks(benchDir); err != nil {
			benchDir = "benchmarks"
		}
	}
	rec, err := verify.StartEvidence(benchDir, mode)
	cases := run(benchDir)
	if err == nil && rec != nil {
		err = rec.Finish(cases)
	}
	if err != nil {
		cases = append(cases, verify.Case{Name: benchDir, Mode: mode, Target: "evidence", Status: "fail", Detail: err.Error()})
	}
	return cases
}

func runHitest(ctx *Context) Result {
	f := ctx.Flags
	suite := f.String("suite")
	info, err := os.Stat(suite)
	if err != nil {
		ctx.Error("E.TEST.SUITE", err.Error())
		return Result{Code: ExitError}
	}
	root := filepath.Clean(suite)
	if !info.IsDir() {
		root = filepath.Dir(root)
	}
	if !slices.Contains(f.list["module-path"], root) {
		f.list["module-path"] = append(f.list["module-path"], root)
	}
	opt := CompilerOptions(f)
	opt.Explain = false
	modes := map[string]bool{}
	switch m := f.String("mode"); m {
	case "all":
		for _, x := range hitestModes {
			modes[x] = true
		}
	case "unit", "cross", "matrix", "property", "golden", "fuzz", "metamorphic", "repro", "kernel", "reject", "differential", "cost", "perf", "ab", "conformance":
		modes[m] = true
	default:
		ctx.Error("E.TEST.MODE", "unknown mode "+m)
		return Result{Code: ExitError}
	}
	var crossTargets []string
	if c := f.String("cross"); c != "" {
		modes["cross"] = true
		if c != "all" {
			crossTargets = strings.Split(c, ",")
		}
	} else if modes["cross"] {
		ctx.Error("E.TEST.CROSS", "--mode cross needs --cross=<triples>|all")
		return Result{Code: ExitError}
	}
	seed := uint64(f.Int("seed"))
	cases := []verify.Case{}
	corpus := f.String("kernel-corpus")
	if corpus == "" {
		corpus = filepath.Join(suite, "kernel")
		if info, err := os.Stat(filepath.Join(suite, "accept")); err == nil && info.IsDir() {
			corpus = suite // the suite is the corpus itself
		}
	}
	corpusAbs, err := filepath.Abs(corpus)
	if err != nil {
		ctx.Error("E.TEST.KERNEL", err.Error())
		return Result{Code: ExitInternal}
	}
	rejectDir := filepath.Join(root, "reject")
	if filepath.Base(root) == "reject" {
		rejectDir = root
	}
	rejectAbs, err := filepath.Abs(rejectDir)
	if err != nil {
		ctx.Error("E.TEST.SUITE", err.Error())
		return Result{Code: ExitError}
	}
	var rejectSrcs, declaredRejects, positiveSrcs []Source
	runPrograms := modes["golden"] || modes["cross"] || modes["matrix"] || modes["fuzz"] || modes["metamorphic"] || modes["repro"] || modes["cost"] || modes["differential"]
	needsPositive := modes["unit"] || modes["property"] || runPrograms
	var srcs []Source
	if needsPositive || modes["reject"] || f.Bool("domains") {
		srcs, err = LoadSources([]string{suite})
		if err != nil {
			ctx.Error("E.TEST.SUITE", err.Error())
			return Result{Code: ExitError}
		}
	}
	for _, s := range srcs {
		abs, absErr := filepath.Abs(s.Path)
		// The kernel corpus holds deliberately rejected sources: only the
		// kernel suite runs them.
		if absErr == nil && strings.HasPrefix(abs, corpusAbs+string(filepath.Separator)) {
			continue
		}
		// Reject fixtures are intentionally invalid inputs: the sources
		// under reject/ and every source declaring the diagnostic it must
		// be rejected with. The reject suite asserts each fails with its
		// declared diagnostic; none runs as a program.
		inRejectDir := absErr == nil && rejectAbs != "" && strings.HasPrefix(abs, rejectAbs+string(filepath.Separator))
		if inRejectDir || verify.DeclaresRejection(s.Data) {
			rejectSrcs = append(rejectSrcs, s)
			if !inRejectDir {
				declaredRejects = append(declaredRejects, s)
			}
			continue
		}
		positiveSrcs = append(positiveSrcs, s)
	}
	var roots []Source
	if runPrograms {
		roots, err = programRoots(positiveSrcs, opt.ModulePath)
		if err != nil {
			ctx.Error("E.TEST.SUITE", err.Error())
			return Result{Code: ExitError}
		}
	}
	for _, s := range positiveSrcs {
		if !needsPositive {
			break
		}
		isRoot := len(roots) > 0 && roots[0].Path == s.Path
		if isRoot {
			roots = roots[1:]
		}
		p, rep, err := verify.Program{Path: s.Path, Src: s.Data, Opt: opt}.Checked()
		for _, line := range rep.Diagnostics {
			ctx.Diag(ParseDiagnosticLine(line, "E.TEST.UNIT"))
		}
		if modes["unit"] || err != nil {
			c := verify.Case{Name: s.Path, Mode: "unit", Status: "pass", Detail: fmt.Sprintf("%d obligations", rep.Obligations)}
			if err != nil {
				c.Status, c.Detail = "fail", err.Error()
			}
			cases = append(cases, c)
		}
		if err != nil {
			continue
		}
		if modes["property"] {
			cases = append(cases, verify.Properties(p, f.Int("cases"), seed)...)
		}
		if !isRoot || !verify.IsProgram(s.Data) {
			continue
		}
		if modes["golden"] {
			cases = append(cases, verify.Golden(p, f.Bool("update"))...)
		}
		if modes["cross"] {
			cases = append(cases, verify.Cross(p, crossTargets)...)
		}
		if modes["matrix"] {
			cases = append(cases, verify.DifferentialMatrix(p)...)
		}
		if modes["fuzz"] {
			cases = append(cases, verify.Fuzz(p, f.Int("iterations"), seed)...)
		}
		if modes["metamorphic"] {
			cases = append(cases, verify.Metamorphic(p)...)
		}
		if modes["repro"] {
			cases = append(cases, verify.ReproCase(p)...)
		}
		if modes["cost"] {
			cases = append(cases, verify.Cost(p)...)
		}
		if modes["differential"] {
			cases = append(cases, verify.Differential(p, "custom", "llvm"))
		}
	}
	// The reject suite runs every fixture; the program modes assert the
	// declared fixtures among the sources they would otherwise have run.
	var rejectRun []Source
	switch {
	case modes["reject"]:
		rejectRun = rejectSrcs
	case needsPositive:
		rejectRun = declaredRejects
	}
	if len(rejectRun) > 0 {
		fixtures := make([]verify.Program, len(rejectRun))
		for i, s := range rejectRun {
			fixtures[i] = verify.Program{Path: s.Path, Src: s.Data, Opt: opt}
		}
		cases = append(cases, verify.RejectSuite(fixtures)...)
	}
	if modes["perf"] {
		cases = append(cases, runRecordedBench(suite, "perf", func(dir string) []verify.Case { return verify.PerfCases(dir, 5) })...)
	}
	if modes["ab"] {
		cases = append(cases, runRecordedBench(suite, "ab", verify.ABCases)...)
	}
	if modes["conformance"] {
		repo := "."
		if _, err := os.Stat(filepath.Join(suite, "go.mod")); err == nil {
			repo = suite
		}
		rep, err := verify.RunConformanceAudit(repo)
		if err != nil {
			ctx.Error("E.TEST.CONFORMANCE", err.Error())
			return Result{Code: ExitInternal}
		}
		if f.Bool("update") {
			path := filepath.Join(repo, "docs", "reference", "conformance-audit.md")
			if err := writeFileAtomic(path, []byte(verify.FormatConformanceMarkdown(rep)), 0o644); err != nil {
				ctx.Error("E.IO.WRITE", err.Error())
				return Result{Code: ExitInternal}
			}
		}
		cases = append(cases, verify.ConformanceCases(rep)...)
	}
	if modes["kernel"] {
		dir := corpus
		if info, err := os.Stat(dir); err == nil && info.IsDir() {
			kc, err := verify.Kernel(dir, opt)
			if err != nil {
				ctx.Error("E.TEST.KERNEL", err.Error())
				return Result{Code: ExitInternal}
			}
			cases = append(cases, kc...)
		} else if f.String("kernel-corpus") != "" {
			ctx.Error("E.TEST.KERNEL", "kernel corpus "+dir+" is not a directory")
			return Result{Code: ExitError}
		}
	}
	failed, skipped := 0, 0
	for _, c := range cases {
		switch c.Status {
		case "fail":
			failed++
			ctx.Diag(NewDiagnostic("error", "E.TEST."+strings.ToUpper(c.Mode), Span{File: c.Name}, c.Detail).WithFact("target", c.Target))
		case "skip":
			skipped++
		}
	}
	var domainResults []domainSuiteResult
	if f.Bool("domains") {
		domainResults = runDomainSuites(ctx, positiveSrcs, opt)
		for _, d := range domainResults {
			switch d.Status {
			case "fail":
				failed++
				ctx.Error("E.TEST.DOMAINS", d.Name+": "+d.Evidence)
			case "skip":
				skipped++
			}
		}
		if outPath := f.String("domain-out"); outPath != "" {
			b, err := json.MarshalIndent(map[string]any{"suites": domainResults}, "", "  ")
			if err == nil {
				err = writeFileAtomic(outPath, append(b, '\n'), 0o644)
			}
			if err != nil {
				ctx.Error("E.TEST.DOMAINS", err.Error())
				failed++
			}
		}
	}
	code := ExitOK
	if failed > 0 {
		code = ExitError
	}
	lines := []string{fmt.Sprintf("cases: %d", len(cases)), fmt.Sprintf("failed: %d", failed), fmt.Sprintf("skipped: %d", skipped)}
	for _, c := range cases {
		line := fmt.Sprintf("%s %s", c.Mode, c.Name)
		if c.Target != "" {
			line += " [" + c.Target + "]"
		}
		line += ": " + c.Status
		if c.Detail != "" {
			line += " — " + c.Detail
		}
		lines = append(lines, line)
	}
	for _, d := range domainResults {
		lines = append(lines, fmt.Sprintf("domain %s %s: %s", d.Section, d.Name, d.Status))
	}
	return Result{Code: code,
		Data: map[string]any{"cases": cases, "failed": failed, "skipped": skipped, "seed": seed, "domains": domainResults},
		Text: textReport("hitest", lines)}
}

func runHifmt(ctx *Context) Result {
	srcs, ok := loadOrReport(ctx)
	if !ok {
		return Result{Code: ExitError}
	}
	changed := 0
	type formatted struct {
		Path string `json:"path"`
		Hash string `json:"hash"`
		Diff bool   `json:"changed"`
	}
	items := []formatted{}
	failed := 0
	for _, s := range srcs {
		f, err := syntax.Parse(s.Data, s.Hash)
		if err != nil {
			for _, d := range SourceDiagnostics(s, "E.SYNTAX", err) {
				ctx.Diag(d)
			}
			failed++
			continue
		}
		out, err := syntax.Format(f)
		if err != nil {
			ctx.Error("E.FORMAT", err.Error())
			failed++
			continue
		}
		diff := !bytes.Equal(out, s.Data)
		if diff {
			changed++
			if ctx.Flags.Bool("write") {
				if err := writeFileAtomic(s.Path, out, 0o644); err != nil {
					ctx.Error("E.IO.WRITE", err.Error())
					failed++
				}
			} else if !ctx.Flags.Bool("check") {
				fmt.Fprint(ctx.Stdout, string(out))
			}
		} else if !ctx.Flags.Bool("check") && len(srcs) == 1 && ctx.Flags.String("output") == "-" {
			fmt.Fprint(ctx.Stdout, string(out))
		}
		items = append(items, formatted{Path: s.Path, Hash: hashBytes(out), Diff: diff})
	}
	code := ExitOK
	if failed > 0 {
		code = ExitError
	}
	if ctx.Flags.Bool("check") && changed > 0 {
		code = ExitError
		ctx.Diag(NewDiagnostic("error", "E.FMT.DIFF", Span{}, fmt.Sprintf("%d file(s) not formatted", changed)))
	}
	lines := []string{fmt.Sprintf("files: %d", len(items)), fmt.Sprintf("changed: %d", changed)}
	for _, it := range items {
		lines = append(lines, fmt.Sprintf("%s: %s", it.Path, map[bool]string{true: "diff", false: "clean"}[it.Diff]))
	}
	return Result{Code: code, Data: map[string]any{"files": items, "changed": changed}, Text: textReport("hifmt", lines)}
}

// runHilint runs the CORE lints (lint.Rules) and reports each finding with
// its fix-it; --fix applies the fixes to the sources.
func runHilint(ctx *Context) Result {
	srcs, ok := loadOrReport(ctx)
	if !ok {
		return Result{Code: ExitError}
	}
	level := ctx.Flags.String("level")
	only := map[string]bool{}
	for _, r := range ctx.Flags.Strings("rules") {
		if !slices.Contains(lint.Rules, r) {
			ctx.Error("E.LINT.RULE", "unknown rule "+r+" (rules: "+strings.Join(lint.Rules, ", ")+")")
			return Result{Code: ExitError}
		}
		only[r] = true
	}
	severity := "warning"
	if level == "error" {
		severity = "error"
	}
	type lint struct {
		Rule    string `json:"rule"`
		Path    string `json:"path"`
		Decl    string `json:"decl"`
		Message string `json:"message"`
		Span    Span   `json:"span"`
		Fix     string `json:"fix"`
	}
	findings := []lint{}
	failed := 0
	fixed := 0
	for _, s := range srcs {
		found, err := Lint(s, only)
		if err != nil {
			for _, d := range SourceDiagnostics(s, "E.LINT.INPUT", err) {
				ctx.Diag(d)
			}
			failed++
			continue
		}
		var edits []Edit
		for _, f := range found {
			findings = append(findings, lint{Rule: f.Rule, Path: s.Path, Decl: f.Decl, Message: f.Message, Span: f.Span, Fix: f.Fix})
			d := NewDiagnostic(severity, "W.LINT."+strings.ToUpper(strings.ReplaceAll(f.Rule, "-", "_")), f.Span, f.Message).
				WithFact("rule", f.Rule)
			if f.Decl != "" {
				d = d.WithFact("decl", f.Decl)
			}
			if len(f.Edits) > 0 {
				d = d.WithFix(f.Fix, f.Edits...)
				edits = append(edits, f.Edits...)
			}
			ctx.Diag(d)
		}
		if ctx.Flags.Bool("fix") && len(edits) > 0 {
			out, n := applyEdits(s.Data, edits)
			if err := writeFileAtomic(s.Path, out, 0o644); err != nil {
				ctx.Error("E.LINT.FIX", s.Path+": "+err.Error())
				failed++
				continue
			}
			fixed += n
		}
	}
	code := ExitOK
	if failed > 0 || len(findings) > 0 && level == "error" && !ctx.Flags.Bool("fix") {
		code = ExitError
	}
	lines := []string{fmt.Sprintf("findings: %d", len(findings)), "level: " + level}
	if ctx.Flags.Bool("fix") {
		lines = append(lines, fmt.Sprintf("edits applied: %d", fixed))
	}
	for _, f := range findings {
		lines = append(lines, fmt.Sprintf("%s:%d:%d: %s [%s] fix: %s", f.Path, f.Span.Line, f.Span.Col, f.Message, f.Rule, f.Fix))
	}
	return Result{Code: code, Data: map[string]any{"findings": findings}, Text: textReport("hilint", lines)}
}

// applyEdits applies non-overlapping edits (overlapping ones after the
// first are left for a later run) and returns how many it applied.
func applyEdits(src []byte, edits []Edit) ([]byte, int) {
	sort.SliceStable(edits, func(i, j int) bool { return edits[i].Span.Lo < edits[j].Span.Lo })
	var b bytes.Buffer
	at, n := uint32(0), 0
	for _, e := range edits {
		if e.Span.Lo < at || int(e.Span.Hi) > len(src) {
			continue
		}
		b.Write(src[at:e.Span.Lo])
		b.WriteString(e.Text)
		at = e.Span.Hi
		n++
	}
	b.Write(src[at:])
	return b.Bytes(), n
}

func runHidoc(ctx *Context) Result {
	srcs, ok := loadOrReport(ctx)
	if !ok {
		return Result{Code: ExitError}
	}
	outDir := ctx.Flags.String("out")
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		ctx.Error("E.IO", err.Error())
		return Result{Code: ExitInternal}
	}
	type docFile struct {
		Module string `json:"module"`
		Path   string `json:"path"`
		Hash   string `json:"hash"`
	}
	docs := []docFile{}
	code := ExitOK
	modulePath := ctx.Flags.Strings("module-path")
	for _, s := range srcs {
		info, diags, err := AnalyzeSource(s, modulePath)
		for _, d := range diags {
			ctx.Diag(d)
		}
		if err != nil {
			code = ExitError
			continue
		}
		var b strings.Builder
		fmt.Fprintf(&b, "# %s\n\nSource: `%s` (`%s`)\n\n", info.Module, s.Path, s.Hash.String())
		for _, d := range info.Decls {
			fmt.Fprintf(&b, "## %s %s\n\n", d.Kind, d.Name)
			for _, doc := range d.Docs {
				fmt.Fprintf(&b, "%s\n\n", strings.TrimPrefix(doc, "///"))
			}
			if d.Type != "" {
				fmt.Fprintf(&b, "Type: `%s`\n\n", d.Type)
			}
			if d.Effect != "" {
				fmt.Fprintf(&b, "Effects: `%s`\n\n", d.Effect)
			}
			if d.Grade != "" {
				fmt.Fprintf(&b, "Grade: `%s`\n\n", d.Grade)
			}
			for _, c := range d.Contracts {
				fmt.Fprintf(&b, "- contract: %s\n", c)
			}
			b.WriteByte('\n')
		}
		name := info.Module
		if name == "" {
			name = strings.TrimSuffix(filepath.Base(s.Path), ".hi")
		}
		path := filepath.Join(outDir, name+".md")
		if err := writeFileAtomic(path, []byte(b.String()), 0o644); err != nil {
			code = ExitInternal
			ctx.Error("E.IO.WRITE", err.Error())
			continue
		}
		docs = append(docs, docFile{Module: name, Path: path, Hash: hashBytes([]byte(b.String()))})
	}
	idx := "# HILANG documentation index\n\n"
	sort.Slice(docs, func(i, j int) bool { return docs[i].Module < docs[j].Module })
	for _, d := range docs {
		idx += fmt.Sprintf("- [%s](%s)\n", d.Module, filepath.Base(d.Path))
	}
	if err := writeFileAtomic(filepath.Join(outDir, "index.md"), []byte(idx), 0o644); err != nil {
		ctx.Error("E.IO.WRITE", err.Error())
		code = ExitInternal
	}
	lines := []string{fmt.Sprintf("documents: %d", len(docs)), "out: " + outDir}
	return Result{Code: code, Data: map[string]any{"documents": docs}, Text: textReport("hidoc", lines)}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// runHimanifest shows or verifies the manifest an ELF or Wasm artifact
// embeds. Verification re-checks every certificate with the independent
// checkers (pkg/manifest) and, given --source, that the manifest names
// that source's content address.
func runHimanifest(ctx *Context) Result {
	args := ctx.Flags.Args()
	if len(args) != 2 || (args[0] != "verify" && args[0] != "show") {
		ctx.Error("E.MANIFEST.ARGS", "usage: himanifest verify|show <artifact>")
		return Result{Code: ExitError}
	}
	data, err := os.ReadFile(args[1])
	if err != nil {
		ctx.Error("E.MANIFEST.IO", err.Error())
		return Result{Code: ExitError}
	}
	m, rep := manifest.VerifyArtifactWithOptions(data, manifest.VerifyOptions{
		Strict:              ctx.Flags.Bool("strict"),
		RequireProvenance:   ctx.Flags.Bool("require-provenance"),
		RequireMachineProof: ctx.Flags.Bool("require-machine-proof"),
	})
	if path := ctx.Flags.String("source"); path != "" && m.Raw != nil {
		src, err := os.ReadFile(path)
		if err != nil {
			ctx.Error("E.MANIFEST.IO", err.Error())
			return Result{Code: ExitError}
		}
		if hash.Bytes(src) == m.Source {
			rep.Checks = append(rep.Checks, "source-hash")
		} else {
			rep.Failures = append(rep.Failures, "source-hash: "+path+" is not the compiled source")
			rep.Valid = false
		}
	}
	for _, f := range rep.Failures {
		ctx.Error("E.MANIFEST.VERIFY", f)
	}
	code := ExitOK
	if !rep.Valid {
		code = ExitError
	}
	if args[0] == "show" {
		b, err := json.MarshalIndent(m.Fields, "", "  ")
		if err != nil {
			ctx.Error("E.INTERNAL", err.Error())
			return Result{Code: ExitInternal}
		}
		return Result{Code: code, Data: map[string]any{"manifest": m.Fields, "verification": rep},
			Text: string(b) + "\n" + textReport("himanifest", manifestSummary(rep))}
	}
	return Result{Code: code, Data: rep,
		Text: textReport(fmt.Sprintf("himanifest: valid=%t", rep.Valid), manifestSummary(rep))}
}

func runHiboot(ctx *Context) Result {
	pr, err := DescribePasses()
	if err != nil {
		ctx.Error("E.BOOT.PASSES", err.Error())
		return Result{Code: ExitInternal}
	}
	targets := DescribeTargets()
	lib, err := DescribeStdlib()
	if err != nil {
		ctx.Error("E.BOOT.STDLIB", err.Error())
		return Result{Code: ExitInternal}
	}
	tools := CommandNames()
	lines := []string{
		fmt.Sprintf("tools: %d", len(tools)),
		fmt.Sprintf("passes: %d frontend + %d midend", pr.Frontend, pr.Midend),
		fmt.Sprintf("targets: %d", len(targets.Supported)),
		fmt.Sprintf("stdlib: %d modules, %d declarations (%s)", len(lib.Modules), lib.Count, lib.Manifest[:12]),
	}
	data := map[string]any{"tools": tools, "passes": pr, "targets": targets, "stdlib": lib.Manifest}
	code := ExitOK
	if ctx.Flags.Bool("verify") {
		root := ctx.Flags.String("src")
		chain, err := verify.Bootstrap(root)
		data["chain"] = chain
		for _, step := range chain.Steps {
			lines = append(lines, fmt.Sprintf("%s: %s", step.Name, step.Detail))
		}
		if err != nil {
			ctx.Error("E.BOOT.CHAIN", err.Error())
			return Result{Code: ExitError, Data: data, Text: textReport("hiboot", lines)}
		}
		// The running toolchain must be the tree's: its hic compiles
		// every bootstrap build to the output the rebuilt hic emitted.
		for _, b := range verify.BootBuilds {
			digest, err := bootCompile(b.Args(root))
			switch {
			case err != nil:
				ctx.Error("E.BOOT.SELF", b.Source+": "+err.Error())
				code = ExitError
			case digest != chain.Artifacts[b.Source]:
				ctx.Error("E.BOOT.SELF", fmt.Sprintf("%s: this toolchain emits sha256 %s, the hic rebuilt from %s emits %s", b.Source, digest, root, chain.Artifacts[b.Source]))
				code = ExitError
			default:
				lines = append(lines, fmt.Sprintf("%s: this toolchain emits the rebuilt hic's output", b.Source))
			}
		}
	}
	return Result{Code: code, Data: data, Text: textReport("hiboot", lines)}
}

// bootCompile runs this toolchain's hic (`hic -o - args…`) and returns
// the SHA-256 of its output.
func bootCompile(args []string) (string, error) {
	hic, ok := Lookup("hic")
	if !ok {
		return "", fmt.Errorf("hic is not registered")
	}
	flags, err := ParseFlags(hic.Options, append([]string{"-o", "-"}, args...))
	if err != nil {
		return "", err
	}
	var out bytes.Buffer
	sub := &Context{Tool: "hic", Flags: flags, Stdout: &out, Stderr: io.Discard, Stdin: strings.NewReader("")}
	if res := hic.Run(sub); res.Code != ExitOK {
		msgs := make([]string, 0, len(sub.Diagnostics))
		for _, d := range sub.Diagnostics {
			if d.Severity == "error" {
				msgs = append(msgs, d.Code+": "+d.Message)
			}
		}
		return "", fmt.Errorf("hic exited %d: %s", res.Code, strings.Join(msgs, "; "))
	}
	return fmt.Sprintf("%x", sha256.Sum256(out.Bytes())), nil
}
