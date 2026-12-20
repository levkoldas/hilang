// Package build implements hibuild: BUILD files in Starlark, actions keyed
// by content, a zstd-compressed local CAS with an action cache, a REAPI v2
// remote cache, persistent `hic --worker` processes and Linux namespace
// sandboxes, packages resolved by minimal version selection and vendored
// into the CAS (pkg.go), plus the hi.lock lockfile and SLSA provenance.
package build

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"hilang/internal/backend"
	"hilang/internal/blobstore"
	"hilang/internal/codegen"
	"hilang/internal/compiler"
	"hilang/internal/hash"
	"hilang/internal/pkgs"
	"hilang/internal/stdlib"
	"hilang/pkg/manifest"
)

// Options controls one hibuild run.
type Options struct {
	ConfigPath string
	// Remote is a cache endpoint: REAPI v2 grpc://host:port[/instance]
	// or bazel-remote HTTP http(s)://host[:port][/prefix]; empty builds
	// without one.
	Remote string
	// RemoteExec are REAPI v2 endpoints (grpc://...) that execute the
	// actions, interchangeably: actions go to them in turn. Empty
	// executes on this machine.
	RemoteExec []string
	// Sandbox is "linux" (namespaces, the default) or "none".
	Sandbox string
	// DryRun stops before executing any action that is not cached.
	DryRun     bool
	Lock       bool
	VerifyLock bool
	PlanPath   string
	MaxActions int
	// Hic is the compiler binary run as the persistent worker; empty
	// finds hic beside the running executable, then on PATH.
	Hic            string
	Stdout, Stderr io.Writer
}

// ActionReport is the outcome of one action.
type ActionReport struct {
	Name       string       `json:"name"`
	Kind       string       `json:"kind"`
	Key        string       `json:"key,omitempty"`
	Status     string       `json:"status"` // executed, cached, remote, planned, blocked, failed
	Outputs    []OutputFile `json:"outputs"`
	Solvers    []string     `json:"solvers"`
	Provenance string       `json:"provenance,omitempty"`
	// Worker is the executor that ran an executed action.
	Worker string `json:"worker,omitempty"`
	Error  string `json:"error,omitempty"`
}

// Report is the result of a hibuild run.
type Report struct {
	Config    string `json:"config"`
	Workspace string `json:"workspace"`
	// Packages are the package versions resolution read.
	Packages   []pkgs.Pin     `json:"packages"`
	Actions    []ActionReport `json:"actions"`
	Lockfile   string         `json:"lockfile,omitempty"`
	Executed   int            `json:"executed"`
	Cached     int            `json:"cached"`
	RemoteHits int            `json:"remoteHits"`
	// RemoteExecuted counts the executed actions a remote worker ran.
	RemoteExecuted int `json:"remoteExecuted"`
}

// ErrDryRun reports a dry run that found uncached actions.
var ErrDryRun = errors.New("dry run: uncached actions were not executed")

// session is the state of one run.
type session struct {
	opt       Options
	workspace string
	cas       *CAS
	pkgs      *pkgs.Graph
	remote    remoteCache
	local     *localExecutor
	remotes   []*Remote
	executors []executor
	next      int
	hic       string
	hicDigest hash.Hash
	workers   map[string]*worker
	results   map[string]*ActionReport
}

// Run evaluates the BUILD file and builds every target.
func Run(ctx context.Context, opt Options) (Report, error) {
	rep := Report{Config: opt.ConfigPath, Actions: []ActionReport{}, Packages: []pkgs.Pin{}}
	workspace, err := filepath.Abs(filepath.Dir(opt.ConfigPath))
	if err != nil {
		return rep, err
	}
	rep.Workspace = workspace
	rep.Lockfile = filepath.Join(workspace, pkgs.LockFile)
	switch opt.Sandbox {
	case "":
		opt.Sandbox = "linux"
	case "linux", "none":
	default:
		return rep, fmt.Errorf("unknown sandbox %q (want linux or none)", opt.Sandbox)
	}
	// The store directory is the workspace's setting (pkgs.CachePath),
	// which hic and hils read too.
	cache, err := pkgs.CachePath(workspace)
	if err != nil {
		return rep, err
	}
	s := &session{opt: opt, workspace: workspace, workers: map[string]*worker{}, results: map[string]*ActionReport{}}
	if s.cas, err = OpenCAS(cache); err != nil {
		return rep, err
	}
	pins, err := pkgs.ReadPins(rep.Lockfile, opt.Lock)
	if err != nil {
		return rep, err
	}
	if s.pkgs, err = pkgs.Resolve(ctx, workspace, s.cas.Store, pins, true); err != nil {
		return rep, err
	}
	rep.Packages = s.pkgs.Pins()
	cfg, err := LoadConfig(opt.ConfigPath, s.pkgs)
	if err != nil {
		return rep, err
	}
	order, err := resolve(cfg)
	if err != nil {
		return rep, err
	}
	if opt.MaxActions > 0 && len(order) > opt.MaxActions {
		return rep, fmt.Errorf("%d actions exceed the budget of %d", len(order), opt.MaxActions)
	}
	if opt.PlanPath != "" {
		plan := make([]map[string]any, len(order))
		for i, n := range order {
			deps := make([]string, len(n.deps))
			for j, d := range n.deps {
				deps[j] = d.rule.Name
			}
			plan[i] = map[string]any{"rule": n.rule, "outputs": n.outputs, "deps": deps}
		}
		b, err := json.MarshalIndent(map[string]any{"config": opt.ConfigPath, "packages": s.pkgs.Pins(), "actions": plan}, "", "  ")
		if err != nil {
			return rep, err
		}
		if err := blobstore.WriteAtomic(opt.PlanPath, append(b, '\n'), 0o644); err != nil {
			return rep, err
		}
	}
	s.local = &localExecutor{sandbox: opt.Sandbox}
	runErr := s.connect(ctx)
	if runErr == nil {
		runErr = s.build(ctx, order, &rep)
	}
	closeErr := s.close()
	if err := errors.Join(runErr, closeErr); err != nil {
		return rep, err
	}
	lock, err := s.lockfile(cfg, order)
	if err != nil {
		return rep, err
	}
	encoded, err := json.MarshalIndent(lock, "", "  ")
	if err != nil {
		return rep, err
	}
	encoded = append(encoded, '\n')
	if opt.VerifyLock {
		have, err := os.ReadFile(rep.Lockfile)
		if err != nil {
			return rep, fmt.Errorf("hi.lock: %w", err)
		}
		if !bytes.Equal(have, encoded) {
			return rep, errors.New("hi.lock does not match the build's packages, sources, tools, solvers, targets or actions")
		}
	}
	if opt.Lock {
		if err := blobstore.WriteAtomic(rep.Lockfile, encoded, 0o644); err != nil {
			return rep, err
		}
	}
	return rep, nil
}

// connect dials the cache and the remote executors.
func (s *session) connect(ctx context.Context) error {
	var err error
	if s.opt.Remote != "" {
		if s.remote, err = DialCache(s.opt.Remote); err != nil {
			return err
		}
		if r, ok := s.remote.(*Remote); ok {
			if err := r.CheckCapabilities(ctx, false); err != nil {
				return err
			}
		}
	}
	for _, endpoint := range s.opt.RemoteExec {
		r, err := DialRemote(endpoint)
		if err != nil {
			return err
		}
		s.remotes = append(s.remotes, r)
		if err := r.CheckCapabilities(ctx, true); err != nil {
			return err
		}
		s.executors = append(s.executors, &remoteExecutor{r: r})
	}
	return nil
}

// executor picks the executor of the next command: the remote workers in
// turn, or this machine.
func (s *session) executor() executor {
	if len(s.executors) == 0 {
		return s.local
	}
	x := s.executors[s.next%len(s.executors)]
	s.next++
	return x
}

func (s *session) close() error {
	var errs []error
	for _, w := range s.workers {
		errs = append(errs, w.stop())
	}
	if s.remote != nil {
		errs = append(errs, s.remote.Close())
	}
	for _, r := range s.remotes {
		errs = append(errs, r.Close())
	}
	return errors.Join(errs...)
}

func (s *session) build(ctx context.Context, order []*node, rep *Report) error {
	var errs []error
	for _, n := range order {
		ar := &ActionReport{Name: n.rule.Name, Kind: n.rule.Kind, Outputs: []OutputFile{}, Solvers: []string{}}
		s.results[n.rule.Name] = ar
		blocked := false
		for _, d := range n.deps {
			if st := s.results[d.rule.Name].Status; st == "failed" || st == "blocked" || st == "planned" {
				blocked = true
			}
		}
		if blocked {
			ar.Status = "blocked"
		} else if err := s.runAction(ctx, n, ar); err != nil {
			if errors.Is(err, ErrDryRun) {
				ar.Status = "planned"
			} else {
				ar.Status, ar.Error = "failed", err.Error()
			}
			errs = append(errs, fmt.Errorf("%s: %w", n.rule.Name, err))
		}
		switch ar.Status {
		case "executed":
			rep.Executed++
			if ar.Worker != "local" {
				rep.RemoteExecuted++
			}
		case "cached":
			rep.Cached++
		case "remote":
			rep.RemoteHits++
		}
		rep.Actions = append(rep.Actions, *ar)
	}
	return errors.Join(errs...)
}

// prepared is an action ready to look up or execute.
type prepared struct {
	key      hash.Hash
	keyBlob  []byte
	material KeyMaterial
	inputs   map[string][]byte
	// packages are the module sources of the packages a HILANG action
	// imports, transitively: package name → path → bytes.
	packages map[string]map[string][]byte
	platform Platform
	cpuSpec  string
}

func (s *session) prepare(n *node) (*prepared, error) {
	r := n.rule
	p := &prepared{inputs: map[string][]byte{}}
	var files []string
	if r.Kind == "action" {
		files = r.Srcs
	} else {
		files = hiSources(n)
		for _, path := range r.Link {
			if !slices.Contains(files, path) {
				files = append(files, path)
			}
		}
	}
	for _, d := range n.deps {
		for _, o := range s.results[d.rule.Name].Outputs {
			if !slices.Contains(files, o.Path) {
				files = append(files, o.Path)
			}
		}
	}
	data, err := readSources(s.workspace, files)
	if err != nil {
		return nil, err
	}
	p.inputs = data
	k := KeyMaterial{
		Inputs: map[string]hash.Hash{}, Outputs: n.outputs, Tools: map[string]hash.Hash{},
		Env: map[string]string{}, Flags: map[string]any{"kind": r.Kind, "sandbox": s.opt.Sandbox},
	}
	for path, b := range data {
		k.Inputs[path] = hash.Bytes(b)
	}
	if r.Kind == "action" {
		host, err := compiler.HostTriple(false)
		if err != nil {
			return nil, err
		}
		p.platform = Platform{Target: host}
		k.Env["PATH"] = "/usr/bin:/bin"
		for key, v := range r.Env {
			k.Env[key] = v
		}
		k.Flags["argv"] = r.Cmd
		tool, err := hostTool(r.Cmd[0])
		if err != nil {
			return nil, err
		}
		k.Tools[r.Cmd[0]] = tool
	} else {
		triple, features, err := compiler.ResolveTarget(r.Target, r.CPU, false)
		if err != nil {
			return nil, fmt.Errorf("platform: %w", err)
		}
		p.platform = Platform{Target: triple, CPU: features.Names()}
		if p.cpuSpec, err = explicitCPU(triple, p.platform.CPU); err != nil {
			return nil, err
		}
		if err := s.findHic(); err != nil {
			return nil, err
		}
		k.Tools["hic"] = s.hicDigest
		k.Flags["solver"] = r.Solver
		k.Flags["opt"] = r.Opt
		k.Flags["srcs"] = r.Srcs
		if len(r.Link) > 0 {
			k.Flags["link"] = r.Link
		}
		k.Flags["budgets"] = r.Budgets
		sources := map[string][]byte{}
		for _, path := range hiSources(n) {
			sources[path] = data[path]
		}
		used, err := s.pkgs.WorkspaceImports(sources)
		if err != nil {
			return nil, err
		}
		p.packages = s.pkgs.ModuleFiles(used)
		for name, files := range p.packages {
			for path, b := range files {
				k.Inputs["@"+name+"//"+path] = hash.Bytes(b)
			}
		}
	}
	k.Platform = p.platform
	p.material = k
	p.key, p.keyBlob = ActionKey(k)
	return p, nil
}

// explicitCPU spells resolved features as a --target-cpu spec that needs
// no host probing: the architecture's baseline level plus each feature,
// or nothing for a triple that fixes its features (backend.FixedFeatures).
func explicitCPU(triple string, features []string) (string, error) {
	base := map[string]string{"x86_64": "x86-64", "aarch64": "armv8-a", "riscv64": "rv64gc"}
	arch, _, _ := strings.Cut(triple, "-")
	b, ok := base[arch]
	if !ok {
		if !slices.Equal(features, backend.FixedFeatures(triple).Names()) {
			return "", fmt.Errorf("target %s has CPU features but no baseline level", triple)
		}
		return "", nil
	}
	spec := b
	for _, f := range features {
		spec += ",+" + f
	}
	return spec, nil
}

// hostTool is the digest of the binary a command runs.
func hostTool(name string) (hash.Hash, error) {
	path, err := exec.LookPath(name)
	if err != nil {
		return hash.Hash{}, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return hash.Hash{}, err
	}
	return hash.Bytes(data), nil
}

func (s *session) findHic() error {
	if s.hic != "" {
		return nil
	}
	path := s.opt.Hic
	if path == "" {
		self, err := os.Executable()
		if err != nil {
			return err
		}
		path = filepath.Join(filepath.Dir(self), "hic")
		if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
			if path, err = exec.LookPath("hic"); err != nil {
				return fmt.Errorf("hic not found beside %s or on PATH: %w", self, err)
			}
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("hic: %w", err)
	}
	s.hic, s.hicDigest = path, hash.Bytes(data)
	s.local.hic, s.local.hicDigest = s.hic, s.hicDigest
	return nil
}

func (s *session) runAction(ctx context.Context, n *node, ar *ActionReport) error {
	p, err := s.prepare(n)
	if err != nil {
		return err
	}
	ar.Key = p.key.String()
	rec, found, err := s.cas.GetAction(p.key)
	if err != nil {
		return err
	}
	status := "cached"
	if !found && s.remote != nil {
		var blobs map[hash.Hash][]byte
		if rec, blobs, found, err = s.remote.GetAction(ctx, p.key, p.keyBlob, s.cas.Has); err != nil {
			return err
		}
		if found {
			status = "remote"
			for _, b := range blobs {
				if _, err := s.cas.Put(b); err != nil {
					return err
				}
			}
			if err := s.cas.PutAction(p.key, rec); err != nil {
				return err
			}
		}
	}
	var enforced *Enforcement
	if !found {
		if s.opt.DryRun {
			return ErrDryRun
		}
		var e Enforcement
		if rec, e, ar.Worker, err = s.execute(ctx, n, p); err != nil {
			return err
		}
		enforced, status = &e, "executed"
		if err := s.cas.PutAction(p.key, rec); err != nil {
			return err
		}
		if s.remote != nil {
			blobs := map[hash.Hash][]byte{}
			for _, o := range rec.Outputs {
				if blobs[o.Digest], err = s.cas.Get(o.Digest); err != nil {
					return err
				}
			}
			if err := s.remote.PutAction(ctx, p.key, p.keyBlob, rec, blobs); err != nil {
				return err
			}
		}
	}
	if err := s.materialize(rec); err != nil {
		return err
	}
	ar.Status, ar.Outputs, ar.Solvers = status, rec.Outputs, rec.Solvers
	ar.Provenance, err = s.provenance(n, p, rec, status, enforced)
	return err
}

// materialize writes an action's outputs from the CAS into the workspace.
func (s *session) materialize(rec ActionRecord) error {
	for _, o := range rec.Outputs {
		path, err := workspacePath(s.workspace, o.Path)
		if err != nil {
			return err
		}
		perm := os.FileMode(0o644)
		if o.Executable {
			perm = 0o755
		}
		if have, err := os.ReadFile(path); err == nil && hash.Bytes(have) == o.Digest {
			if err := os.Chmod(path, perm); err != nil {
				return err
			}
			continue
		}
		data, err := s.cas.Get(o.Digest)
		if err != nil {
			return fmt.Errorf("output %s: %w", o.Path, err)
		}
		if err := blobstore.WriteAtomic(path, data, perm); err != nil {
			return err
		}
	}
	return nil
}

// store puts an output into the CAS and returns its record entry.
func (s *session) store(path string, data []byte, executable bool) (OutputFile, error) {
	h, err := s.cas.Put(data)
	return OutputFile{Path: path, Digest: h, Size: int64(len(data)), Executable: executable}, err
}

// execute runs an action and returns its result, the isolation it ran
// under and the executor that ran it.
func (s *session) execute(ctx context.Context, n *node, p *prepared) (ActionRecord, Enforcement, string, error) {
	switch n.rule.Kind {
	case "action":
		return s.executeCommand(ctx, n, p)
	case "hi_library":
		return s.executeLibrary(ctx, n, p)
	default:
		return s.executeBinary(ctx, n, p)
	}
}

// runCommand runs cmd on the next executor and fails when cmd does.
func (s *session) runCommand(ctx context.Context, cmd command) (commandResult, string, error) {
	x := s.executor()
	res, err := x.run(ctx, cmd)
	if err == nil {
		err = res.err(cmd.Argv)
	}
	if err != nil {
		return res, x.name(), fmt.Errorf("on %s: %w", x.name(), err)
	}
	return res, x.name(), nil
}

func (s *session) executeCommand(ctx context.Context, n *node, p *prepared) (ActionRecord, Enforcement, string, error) {
	res, worker, err := s.runCommand(ctx, command{
		Argv: n.rule.Cmd, Env: p.material.Env, Inputs: p.inputs, Outputs: n.outputs, Tools: p.material.Tools,
	})
	if err != nil {
		return ActionRecord{}, res.Enforced, worker, err
	}
	if len(res.Stdout) > 0 && s.opt.Stdout != nil {
		if _, err := s.opt.Stdout.Write(res.Stdout); err != nil {
			return ActionRecord{}, res.Enforced, worker, err
		}
	}
	rec := ActionRecord{Solvers: []string{}}
	for _, o := range n.outputs {
		data, err := res.file(o)
		if err != nil {
			return rec, res.Enforced, worker, err
		}
		f, err := s.store(o, data, false)
		if err != nil {
			return rec, res.Enforced, worker, err
		}
		rec.Outputs = append(rec.Outputs, f)
	}
	return rec, res.Enforced, worker, nil
}

// worker returns the persistent worker for the session's hic and platform.
func (s *session) worker(p Platform) (*worker, error) {
	key := s.hicDigest.String() + "|" + p.Target + "|" + strings.Join(p.CPU, ",")
	if w, ok := s.workers[key]; ok {
		return w, nil
	}
	w := &worker{}
	var cmd *exec.Cmd
	if s.opt.Sandbox == "none" {
		cmd = exec.Command(s.hic, "--worker")
		cmd.Env = []string{}
		w.enforced = Enforcement{Kind: "none", Env: []string{}}
	} else {
		real, err := filepath.EvalSymlinks(s.hic)
		if err != nil {
			return nil, err
		}
		root, binds, err := prepareRoot(nil, nil, nil, []bind{{Host: real, Target: toolDir + "/hic"}})
		if err != nil {
			return nil, err
		}
		w.cleanup = func() error { return os.RemoveAll(root) }
		cmd, w.enforced, err = startSandboxedPiped(sandboxSpec{Root: root, Binds: binds, Argv: []string{toolDir + "/hic", "--worker"}, Env: []string{}}, w)
		if err != nil {
			os.RemoveAll(root)
			return nil, err
		}
		w.cmd = cmd
		s.workers[key] = w
		return w, nil
	}
	var err error
	if w.stdin, err = cmd.StdinPipe(); err != nil {
		return nil, err
	}
	if w.stdout, err = cmd.StdoutPipe(); err != nil {
		return nil, err
	}
	cmd.Stderr = s.opt.Stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	w.cmd = cmd
	s.workers[key] = w
	return w, nil
}

// startSandboxedPiped starts a sandboxed worker connected to w's pipes.
func startSandboxedPiped(spec sandboxSpec, w *worker) (*exec.Cmd, Enforcement, error) {
	inR, inW, err := os.Pipe()
	if err != nil {
		return nil, Enforcement{}, err
	}
	outR, outW, err := os.Pipe()
	if err != nil {
		inR.Close()
		inW.Close()
		return nil, Enforcement{}, err
	}
	cmd, e, err := startSandboxed(spec, inR, outW, os.Stderr)
	inR.Close()
	outW.Close()
	if err != nil {
		inW.Close()
		outR.Close()
		return nil, e, err
	}
	w.stdin, w.stdout = inW, outR
	return cmd, e, nil
}

// compile runs one compilation: on the persistent local worker, or as a
// one-shot `hic --request` command on a remote worker. A failed
// compilation is an error carrying its located diagnostics.
func (s *session) compile(ctx context.Context, p *prepared, req WorkerRequest) (WorkerResponse, Enforcement, string, error) {
	var resp WorkerResponse
	var e Enforcement
	var workerName string
	if len(s.executors) == 0 {
		w, err := s.worker(p.platform)
		if err != nil {
			return resp, e, "", err
		}
		e, workerName = w.enforced, "local"
		if resp, err = w.compile(req); err != nil {
			return resp, e, workerName, err
		}
	} else {
		encoded, err := json.Marshal(req)
		if err != nil {
			return resp, e, "", err
		}
		res, worker, err := s.runCommand(ctx, command{
			Argv:    []string{"hic", "--request", "request.json", "--response", "response.json"},
			Env:     map[string]string{"PATH": toolDir + ":/usr/bin:/bin"},
			Inputs:  map[string][]byte{"request.json": encoded},
			Outputs: []string{"response.json"},
			Tools:   map[string]hash.Hash{"hic": s.hicDigest},
		})
		e, workerName = res.Enforced, worker
		if err != nil {
			return resp, e, workerName, err
		}
		data, err := res.file("response.json")
		if err != nil {
			return resp, e, workerName, fmt.Errorf("worker response from %s: %w", worker, err)
		}
		if err := json.Unmarshal(data, &resp); err != nil {
			return resp, e, workerName, fmt.Errorf("worker response from %s: %w", worker, err)
		}
	}
	if resp.Error != "" {
		var msgs []string
		for _, line := range resp.Diagnostics {
			var d struct {
				Severity, Code, Message string
				Span                    struct {
					File      string
					Line, Col int
				}
			}
			if json.Unmarshal([]byte(line), &d) == nil && d.Severity == "error" {
				msgs = append(msgs, fmt.Sprintf("%s:%d:%d: %s: %s", d.Span.File, d.Span.Line, d.Span.Col, d.Code, d.Message))
			}
		}
		if len(msgs) == 0 {
			msgs = []string{resp.Error}
		}
		return resp, e, workerName, errors.New(strings.Join(msgs, "; "))
	}
	return resp, e, workerName, nil
}

// request is the compilation of src for n. Its embedded provenance
// depends only on the action, so the artifact is the same whichever
// worker compiles it.
func (s *session) request(n *node, p *prepared, src string, emit string) (WorkerRequest, error) {
	modules := map[string][]byte{}
	for _, path := range hiSources(n) {
		modules[path] = p.inputs[path]
	}
	prov, err := json.Marshal(s.statement(n, p, nil))
	if err != nil {
		return WorkerRequest{}, err
	}
	req := WorkerRequest{
		Source: p.inputs[src], SourcePath: src, Modules: modules, Packages: p.packages,
		Target: p.platform.Target, TargetCPU: p.cpuSpec, Emit: emit, Opt: n.rule.Opt, Solver: n.rule.Solver,
		Provenance: prov,
	}
	if emit == "elf" {
		// The executable links the rule's C code (compiler.Options.Link).
		for _, path := range n.rule.Link {
			req.Link = append(req.Link, codegen.Foreign{Name: path, Data: p.inputs[path]})
		}
	}
	return req, nil
}

func (s *session) executeLibrary(ctx context.Context, n *node, p *prepared) (ActionRecord, Enforcement, string, error) {
	var e Enforcement
	var worker string
	solvers := map[string]bool{}
	obligations := 0
	srcs := map[string]string{}
	for _, src := range n.rule.Srcs {
		req, err := s.request(n, p, src, "check")
		if err != nil {
			return ActionRecord{}, e, worker, err
		}
		resp, enforced, w, err := s.compile(ctx, p, req)
		e, worker = enforced, w
		if err != nil {
			return ActionRecord{}, e, worker, err
		}
		obligations += resp.Obligations
		for _, sv := range resp.Solvers {
			solvers[sv] = true
		}
		srcs[src] = hash.Bytes(p.inputs[src]).String()
	}
	budgets := n.rule.Budgets
	if budgets == nil {
		budgets = map[string]string{}
	}
	iface, err := json.MarshalIndent(map[string]any{
		"name": n.rule.Name, "srcs": srcs, "obligations": obligations,
		"solver": n.rule.Solver, "budgets": budgets,
	}, "", "  ")
	if err != nil {
		return ActionRecord{}, e, worker, err
	}
	f, err := s.store(n.outputs[0], append(iface, '\n'), false)
	return ActionRecord{Outputs: []OutputFile{f}, Solvers: sortedKeys(solvers)}, e, worker, err
}

func (s *session) executeBinary(ctx context.Context, n *node, p *prepared) (ActionRecord, Enforcement, string, error) {
	candidates := n.rule.Srcs
	if len(candidates) == 0 {
		candidates = hiSources(n)
	}
	modules := map[string][]byte{}
	for _, path := range hiSources(n) {
		modules[path] = p.inputs[path]
	}
	root, err := programRoot(n.rule.Name, candidates, modules)
	if err != nil {
		return ActionRecord{}, Enforcement{}, "", err
	}
	req, err := s.request(n, p, root, "elf")
	if err != nil {
		return ActionRecord{}, Enforcement{}, "", err
	}
	resp, e, worker, err := s.compile(ctx, p, req)
	if err != nil {
		return ActionRecord{}, e, worker, err
	}
	if limit, from, ok, err := sizeBudget(n); err != nil {
		return ActionRecord{}, e, worker, err
	} else if ok {
		size, err := codeSize(resp.Output)
		if err != nil {
			return ActionRecord{}, e, worker, err
		}
		if size > limit {
			return ActionRecord{}, e, worker, fmt.Errorf("binary has %d bytes of code, over the %d-byte size budget of %s", size, limit, from)
		}
	}
	rec := ActionRecord{Solvers: resp.Solvers}
	if n.rule.Kind == "hi_binary" {
		f, err := s.store(n.outputs[0], resp.Output, true)
		rec.Outputs = []OutputFile{f}
		return rec, e, worker, err
	}
	res, worker, err := s.runCommand(ctx, command{
		Argv: []string{"./" + n.rule.Name}, Env: map[string]string{},
		Inputs: map[string][]byte{n.rule.Name: resp.Output}, Executable: map[string]bool{n.rule.Name: true},
	})
	log := append(append([]byte{}, res.Stdout...), res.Stderr...)
	if err != nil {
		return rec, res.Enforced, worker, fmt.Errorf("test failed: %w\n%s", err, log)
	}
	f, err := s.store(n.outputs[0], log, false)
	rec.Outputs = []OutputFile{f}
	return rec, res.Enforced, worker, err
}

// sizeBudget is the smallest "size" budget among the libraries a binary
// depends on, transitively.
func sizeBudget(n *node) (int64, string, bool, error) {
	var best int64
	from, found := "", false
	var walk func(*node) error
	walk = func(m *node) error {
		if text, ok := m.rule.Budgets["size"]; ok {
			v, err := parseSize(text)
			if err != nil {
				return fmt.Errorf("%s size budget: %w", m.rule.Name, err)
			}
			if !found || v < best {
				best, from, found = v, m.rule.Name, true
			}
		}
		for _, d := range m.deps {
			if err := walk(d); err != nil {
				return err
			}
		}
		return nil
	}
	err := walk(n)
	return best, from, found, err
}

// codeSize is the bytes of an ELF's executable sections: what a size
// budget bounds (the manifest note carrying proofs is not code).
func codeSize(binary []byte) (int64, error) {
	f, err := elf.NewFile(bytes.NewReader(binary))
	if err != nil {
		return 0, fmt.Errorf("size budget: %w", err)
	}
	var n int64
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_EXECINSTR != 0 {
			n += int64(s.Size)
		}
	}
	return n, nil
}

func parseSize(text string) (int64, error) {
	units := []struct {
		suffix string
		scale  int64
	}{{"GiB", 1 << 30}, {"MiB", 1 << 20}, {"KiB", 1 << 10}, {"B", 1}}
	for _, u := range units {
		if num, ok := strings.CutSuffix(text, u.suffix); ok {
			v, err := strconv.ParseInt(strings.TrimSpace(num), 10, 64)
			if err != nil || v < 0 {
				return 0, fmt.Errorf("%q is not a size", text)
			}
			return v * u.scale, nil
		}
	}
	return 0, fmt.Errorf("%q is not a size (want a number with B, KiB, MiB or GiB)", text)
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// SolverVersion pins a solver binary found on PATH.
type SolverVersion struct {
	Name    string    `json:"name"`
	Version string    `json:"version"`
	Digest  hash.Hash `json:"digest"`
}

// Lockfile is hi.lock: everything outside the workspace a build used.
// Packages pins every package version resolution read to its tree digest.
type Lockfile struct {
	Version  int                  `json:"version"`
	Packages []pkgs.Pin           `json:"packages"`
	Sources  map[string]hash.Hash `json:"sources"`
	Tools    map[string]hash.Hash `json:"tools"`
	Solvers  []SolverVersion      `json:"solvers"`
	Targets  []string             `json:"targets"`
	LawSet   hash.Hash            `json:"lawSet"`
	Actions  map[string]string    `json:"actions"`
}

func (s *session) lockfile(cfg *Config, order []*node) (Lockfile, error) {
	lawSet, err := stdlib.ManifestHash()
	if err != nil {
		return Lockfile{}, err
	}
	l := Lockfile{
		Version: pkgs.LockVersion, Packages: s.pkgs.Pins(), Sources: map[string]hash.Hash{}, Tools: map[string]hash.Hash{},
		Solvers: []SolverVersion{}, Targets: []string{}, LawSet: lawSet, Actions: map[string]string{},
	}
	targets := map[string]bool{}
	for _, n := range order {
		r := s.results[n.rule.Name]
		l.Actions[n.rule.Name] = r.Key
		if n.rule.Kind != "action" {
			for _, src := range n.rule.Srcs {
				data, err := os.ReadFile(filepath.Join(s.workspace, src))
				if err != nil {
					return l, err
				}
				l.Sources[src] = hash.Bytes(data)
			}
			triple, _, err := compiler.ResolveTarget(n.rule.Target, n.rule.CPU, false)
			if err != nil {
				return l, err
			}
			targets[triple] = true
		} else {
			tool, err := hostTool(n.rule.Cmd[0])
			if err != nil {
				return l, err
			}
			l.Tools[n.rule.Cmd[0]] = tool
		}
	}
	if s.hic != "" {
		l.Tools["hic"] = s.hicDigest
	}
	l.Targets = sortedKeys(targets)
	for _, name := range []string{"z3", "cvc5"} {
		path, err := exec.LookPath(name)
		if errors.Is(err, exec.ErrNotFound) {
			continue
		}
		if err != nil {
			return l, err
		}
		out, err := exec.Command(path, "--version").Output()
		if err != nil {
			return l, fmt.Errorf("%s --version: %w", name, err)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return l, err
		}
		first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
		l.Solvers = append(l.Solvers, SolverVersion{Name: name, Version: first, Digest: hash.Bytes(data)})
	}
	return l, nil
}

// provenance writes the action's SLSA v1.1 provenance statement into the
// cache and returns its path. enforced is the isolation this build
// observed; nil for a cache hit, whose execution this build did not see.
func (s *session) provenance(n *node, p *prepared, rec ActionRecord, status string, enforced *Enforcement) (string, error) {
	path := filepath.Join(s.cas.dir, "provenance", p.key.String()+".json")
	if enforced == nil {
		if _, err := os.Stat(path); err == nil {
			return path, nil
		} else if !errors.Is(err, fs.ErrNotExist) {
			return "", err
		}
	}
	st := s.statement(n, p, &rec)
	run := &st.Predicate.RunDetails
	run.Byproducts = []manifest.ResourceDescriptor{{Name: "solvers", Content: mustJSON(rec.Solvers)}}
	if enforced != nil {
		run.Byproducts = append(run.Byproducts, manifest.ResourceDescriptor{Name: "sandbox", Content: mustJSON(enforced)})
	} else {
		run.Byproducts = append(run.Byproducts, manifest.ResourceDescriptor{Name: "origin",
			Content: []byte("result taken from the " + status + " action cache; this build observed no execution")})
	}
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return "", err
	}
	return path, blobstore.WriteAtomic(path, append(b, '\n'), 0o644)
}

// statement is the action's provenance: its build definition and builder,
// with rec's outputs as subjects (none for provenance embedded in the
// output itself).
func (s *session) statement(n *node, p *prepared, rec *ActionRecord) manifest.Statement {
	st := manifest.Statement{Type: manifest.StatementType, PredicateType: manifest.PredicateType, Subject: []manifest.ResourceDescriptor{}}
	if rec != nil {
		for _, o := range rec.Outputs {
			st.Subject = append(st.Subject, manifest.ResourceDescriptor{Name: o.Path, Digest: map[string]string{manifest.DigestAlgorithm: o.Digest.String()}})
		}
	}
	def := &st.Predicate.BuildDefinition
	def.BuildType = manifest.BuildType
	def.ExternalParameters = map[string]any{"rule": n.rule}
	def.InternalParameters = map[string]any{"platform": p.platform, "env": p.material.Env, "flags": p.material.Flags}
	def.ResolvedDependencies = []manifest.ResourceDescriptor{}
	for path, h := range p.material.Inputs {
		def.ResolvedDependencies = append(def.ResolvedDependencies, manifest.ResourceDescriptor{Name: path, Digest: map[string]string{manifest.DigestAlgorithm: h.String()}})
	}
	for name, h := range p.material.Tools {
		def.ResolvedDependencies = append(def.ResolvedDependencies, manifest.ResourceDescriptor{Name: "tool:" + name, Digest: map[string]string{manifest.DigestAlgorithm: h.String()}})
	}
	sort.Slice(def.ResolvedDependencies, func(i, j int) bool { return def.ResolvedDependencies[i].Name < def.ResolvedDependencies[j].Name })
	run := &st.Predicate.RunDetails
	run.Builder.ID = "https://hilang.dev/hibuild@" + compiler.Version
	run.Metadata.InvocationID = p.key.String()
	run.Byproducts = []manifest.ResourceDescriptor{}
	return st
}

func mustJSON(v any) []byte {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err) // the values above are plain data
	}
	return b
}
