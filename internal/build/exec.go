package build

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"syscall"

	"cloud.google.com/go/longrunning/autogen/longrunningpb"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"

	"hilang/internal/hash"
)

// command is one process an action runs: argv over the declared inputs
// (paths relative to the input root), producing the declared outputs.
type command struct {
	Argv       []string
	Env        map[string]string
	Inputs     map[string][]byte
	Executable map[string]bool
	// Symlinks are input symbolic links by path: their targets, relative
	// and inside the input root.
	Symlinks map[string]string
	// Dir is the working directory relative to the input root; empty is
	// the root. Outputs are relative to it.
	Dir     string
	Outputs []string
	// Tools are the digests of the tool binaries the command needs; an
	// executor runs it only with exactly these tools.
	Tools map[string]hash.Hash
}

// outputNode is one node of an output tree.
type outputNode struct {
	Kind       nodeKind
	Data       []byte
	Executable bool
	// Target is a symlink's target.
	Target string
}

type nodeKind uint8

const (
	nodeFile nodeKind = iota
	nodeDir
	nodeSymlink
)

// commandResult is a finished command.
type commandResult struct {
	ExitCode int
	// Outputs are the nodes the command left at its declared output
	// paths, by slash-separated path relative to its working directory: a
	// declared file or symlink, or a declared directory with every node
	// beneath it. A declared path the command did not create is absent.
	Outputs map[string]outputNode
	Stdout  []byte
	Stderr  []byte
	// Enforced is the isolation the executor reports; Worker names it.
	Enforced Enforcement
	Worker   string
}

// err is the command's failure, if it failed.
func (r *commandResult) err(argv []string) error {
	if r.ExitCode == 0 {
		return nil
	}
	msg := strings.TrimSpace(string(r.Stderr))
	if msg == "" {
		msg = strings.TrimSpace(string(r.Stdout))
	}
	return fmt.Errorf("%s: exit status %d: %s", strings.Join(argv, " "), r.ExitCode, msg)
}

// file is the content of the declared output file p.
func (r *commandResult) file(p string) ([]byte, error) {
	n, ok := r.Outputs[p]
	switch {
	case !ok:
		return nil, fmt.Errorf("declared output %s was not produced", p)
	case n.Kind != nodeFile:
		return nil, fmt.Errorf("declared output %s is not a regular file", p)
	}
	return n.Data, nil
}

// executor runs commands.
type executor interface {
	run(ctx context.Context, cmd command) (commandResult, error)
	name() string
}

// toolPath is where a sandbox mounts the hic binary; hic commands find it
// on the PATH they declare.
const toolDir = "/tool"

// localExecutor runs commands on this machine in the configured sandbox.
type localExecutor struct {
	sandbox string
	// hic is the compiler binary mounted at /tool/hic and its digest.
	hic       string
	hicDigest hash.Hash
}

func (l *localExecutor) name() string { return "local" }

func (l *localExecutor) run(_ context.Context, cmd command) (commandResult, error) {
	var res commandResult
	if err := l.checkTools(cmd.Tools); err != nil {
		return res, err
	}
	if cmd.Dir != "" && !filepath.IsLocal(cmd.Dir) {
		return res, fmt.Errorf("working directory %q is not inside the input root", cmd.Dir)
	}
	keys := make([]string, 0, len(cmd.Env))
	for k := range cmd.Env {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	env := make([]string, 0, len(keys))
	for _, k := range keys {
		env = append(env, k+"="+cmd.Env[k])
	}
	var extra []bind
	if _, ok := cmd.Tools["hic"]; ok {
		real, err := filepath.EvalSymlinks(l.hic)
		if err != nil {
			return res, err
		}
		extra = append(extra, bind{Host: real, Target: toolDir + "/hic"})
	}
	root, binds, err := prepareRoot(cmd.Inputs, cmd.Executable, cmd.Symlinks, extra)
	if err != nil {
		return res, err
	}
	defer os.RemoveAll(root)
	wd := filepath.Join(root, "work", filepath.FromSlash(cmd.Dir))
	// The command finds its working directory and the parents of its
	// outputs in place.
	if err := os.MkdirAll(wd, 0o755); err != nil {
		return res, err
	}
	for _, o := range cmd.Outputs {
		if !filepath.IsLocal(o) {
			return res, fmt.Errorf("output %q is not inside the working directory", o)
		}
		if err := os.MkdirAll(filepath.Dir(filepath.Join(wd, o)), 0o755); err != nil {
			return res, err
		}
	}
	var stdout, stderr bytes.Buffer
	var c *exec.Cmd
	if l.sandbox == "none" {
		argv0 := cmd.Argv[0]
		if argv0 == "hic" {
			argv0 = l.hic
		} else if strings.Contains(argv0, "/") && !filepath.IsAbs(argv0) {
			argv0 = filepath.Join(wd, argv0)
		}
		path, err := exec.LookPath(argv0)
		if err != nil {
			return res, err
		}
		c = exec.Command(path, cmd.Argv[1:]...)
		c.Dir, c.Env = wd, env
		c.Stdout, c.Stderr = &stdout, &stderr
		res.Enforced = Enforcement{Kind: "none", Env: envKeys(env)}
		if err := c.Start(); err != nil {
			return res, err
		}
	} else {
		spec := sandboxSpec{Root: root, Binds: binds, Argv: cmd.Argv, Env: env, Dir: cmd.Dir}
		c, res.Enforced, err = startSandboxed(spec, nil, &stdout, &stderr)
		if err != nil {
			return res, err
		}
	}
	res.Worker = "local"
	err = c.Wait()
	res.Stdout, res.Stderr = stdout.Bytes(), stderr.Bytes()
	var exit *exec.ExitError
	if errors.As(err, &exit) {
		res.ExitCode = exit.ExitCode()
		if ws, ok := exit.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
			res.ExitCode = 128 + int(ws.Signal())
		}
		return res, nil
	}
	if err != nil {
		return res, err
	}
	res.Outputs, err = collectOutputs(wd, cmd.Outputs)
	return res, err
}

// collectOutputs reads the declared output paths under dir: files,
// symlinks, and directories with everything beneath them.
func collectOutputs(dir string, declared []string) (map[string]outputNode, error) {
	out := map[string]outputNode{}
	var add func(rel string) error
	add = func(rel string) error {
		full := filepath.Join(dir, filepath.FromSlash(rel))
		info, err := os.Lstat(full)
		if err != nil {
			return err
		}
		switch mode := info.Mode(); {
		case mode.IsRegular():
			data, err := os.ReadFile(full)
			if err != nil {
				return err
			}
			out[rel] = outputNode{Kind: nodeFile, Data: data, Executable: mode&0o111 != 0}
		case mode&fs.ModeSymlink != 0:
			target, err := os.Readlink(full)
			if err != nil {
				return err
			}
			out[rel] = outputNode{Kind: nodeSymlink, Target: target}
		case mode.IsDir():
			out[rel] = outputNode{Kind: nodeDir}
			entries, err := os.ReadDir(full)
			if err != nil {
				return err
			}
			for _, e := range entries {
				if err := add(path.Join(rel, e.Name())); err != nil {
					return err
				}
			}
		default:
			return fmt.Errorf("output %s is a %s, not a file, directory or symlink", rel, mode.Type())
		}
		return nil
	}
	for _, o := range declared {
		rel := path.Clean(filepath.ToSlash(o))
		if _, err := os.Lstat(filepath.Join(dir, filepath.FromSlash(rel))); errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err := add(rel); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// checkTools refuses a command whose tools differ from this executor's.
func (l *localExecutor) checkTools(tools map[string]hash.Hash) error {
	for name, want := range tools {
		var have hash.Hash
		var err error
		if name == "hic" {
			have = l.hicDigest
		} else if have, err = hostTool(name); err != nil {
			return err
		}
		if have != want {
			return fmt.Errorf("tool %s here is %s, the action needs %s", name, have, want)
		}
	}
	return nil
}

// toolProperty is the platform property pinning a tool's digest.
func toolProperty(name string) string { return "hilang-tool:" + name }

// remoteExecutor runs commands through REAPI Execute.
type remoteExecutor struct {
	r *Remote
}

func (x *remoteExecutor) name() string { return x.r.endpoint }

// inputTree encodes an input root as REAPI Directory messages: the root's
// digest, with every blob (files and directories) added to blobs.
func inputTree(inputs map[string][]byte, executable map[string]bool, symlinks map[string]string, blobs wireBlobs) (*repb.Digest, error) {
	type dir struct {
		files    map[string]*repb.FileNode
		symlinks map[string]*repb.SymlinkNode
		dirs     map[string]*dir
	}
	newDir := func() *dir {
		return &dir{files: map[string]*repb.FileNode{}, symlinks: map[string]*repb.SymlinkNode{}, dirs: map[string]*dir{}}
	}
	root := newDir()
	parent := func(name string) (*dir, string, error) {
		if !filepath.IsLocal(name) {
			return nil, "", fmt.Errorf("input %q is not inside the input root", name)
		}
		parts := strings.Split(filepath.ToSlash(name), "/")
		d := root
		for _, p := range parts[:len(parts)-1] {
			if d.dirs[p] == nil {
				d.dirs[p] = newDir()
			}
			d = d.dirs[p]
		}
		return d, parts[len(parts)-1], nil
	}
	for name, data := range inputs {
		d, base, err := parent(name)
		if err != nil {
			return nil, err
		}
		d.files[base] = &repb.FileNode{Name: base, Digest: blobs.add(data), IsExecutable: executable[name]}
	}
	for name, target := range symlinks {
		d, base, err := parent(name)
		if err != nil {
			return nil, err
		}
		d.symlinks[base] = &repb.SymlinkNode{Name: base, Target: target}
	}
	var encode func(*dir) (*repb.Digest, error)
	encode = func(d *dir) (*repb.Digest, error) {
		msg := &repb.Directory{}
		for _, n := range sortedNames(d.files) {
			msg.Files = append(msg.Files, d.files[n])
		}
		for _, n := range sortedNames(d.dirs) {
			child, err := encode(d.dirs[n])
			if err != nil {
				return nil, err
			}
			msg.Directories = append(msg.Directories, &repb.DirectoryNode{Name: n, Digest: child})
		}
		for _, n := range sortedNames(d.symlinks) {
			msg.Symlinks = append(msg.Symlinks, d.symlinks[n])
		}
		return blobs.addProto(msg)
	}
	return encode(root)
}

func sortedNames[V any](m map[string]V) []string {
	names := make([]string, 0, len(m))
	for n := range m {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

func (x *remoteExecutor) run(ctx context.Context, cmd command) (commandResult, error) {
	var res commandResult
	blobs := wireBlobs{}
	rootDigest, err := inputTree(cmd.Inputs, cmd.Executable, cmd.Symlinks, blobs)
	if err != nil {
		return res, err
	}
	platform := &repb.Platform{Properties: []*repb.Platform_Property{{Name: "OSFamily", Value: "linux"}}}
	for _, name := range sortedNames(cmd.Tools) {
		platform.Properties = append(platform.Properties, &repb.Platform_Property{Name: toolProperty(name), Value: cmd.Tools[name].String()})
	}
	sort.Slice(platform.Properties, func(i, j int) bool { return platform.Properties[i].Name < platform.Properties[j].Name })
	command := &repb.Command{
		Arguments: cmd.Argv, OutputPaths: append([]string(nil), cmd.Outputs...), Platform: platform,
		WorkingDirectory: cmd.Dir,
	}
	sort.Strings(command.OutputPaths)
	for _, k := range sortedNames(cmd.Env) {
		command.EnvironmentVariables = append(command.EnvironmentVariables, &repb.Command_EnvironmentVariable{Name: k, Value: cmd.Env[k]})
	}
	commandDigest, err := blobs.addProto(command)
	if err != nil {
		return res, err
	}
	actionDigest, err := blobs.addProto(&repb.Action{CommandDigest: commandDigest, InputRootDigest: rootDigest, Platform: platform})
	if err != nil {
		return res, err
	}
	if err := x.r.Upload(ctx, blobs); err != nil {
		return res, err
	}
	op, err := x.r.execute(ctx, &repb.ExecuteRequest{InstanceName: x.r.instance, ActionDigest: actionDigest, DigestFunction: DigestFunction})
	if err != nil {
		return res, err
	}
	if e := op.GetError(); e != nil {
		return res, fmt.Errorf("remote execution on %s: %w", x.r.endpoint, status.ErrorProto(e))
	}
	var resp repb.ExecuteResponse
	if err := op.GetResponse().UnmarshalTo(&resp); err != nil {
		return res, fmt.Errorf("remote execution on %s: %w", x.r.endpoint, err)
	}
	if err := status.ErrorProto(resp.Status); err != nil {
		return res, fmt.Errorf("remote execution on %s: %w", x.r.endpoint, err)
	}
	ar := resp.Result
	if ar == nil {
		return res, fmt.Errorf("remote execution on %s returned no result", x.r.endpoint)
	}
	want := map[wireHash]int64{}
	files := map[string]wireHash{}
	for _, f := range ar.OutputFiles {
		h, err := parseWire(f.Digest)
		if err != nil {
			return res, err
		}
		want[h], files[f.Path] = f.Digest.SizeBytes, h
	}
	var stdoutH, stderrH wireHash
	for _, s := range []struct {
		d *repb.Digest
		h *wireHash
	}{{ar.StdoutDigest, &stdoutH}, {ar.StderrDigest, &stderrH}} {
		if s.d != nil {
			if *s.h, err = parseWire(s.d); err != nil {
				return res, err
			}
			want[*s.h] = s.d.SizeBytes
		}
	}
	fetched, err := x.r.Fetch(ctx, want)
	if err != nil {
		return res, err
	}
	res.ExitCode = int(ar.ExitCode)
	res.Stdout, res.Stderr = fetched[stdoutH], fetched[stderrH]
	if meta := ar.ExecutionMetadata; meta != nil {
		res.Worker = meta.Worker
		for _, a := range meta.AuxiliaryMetadata {
			var s structpb.Struct
			if a.MessageIs(&s) {
				if err := a.UnmarshalTo(&s); err != nil {
					return res, err
				}
				if res.Enforced, err = enforcementFromStruct(&s); err != nil {
					return res, err
				}
			}
		}
	}
	if res.ExitCode != 0 {
		return res, nil
	}
	res.Outputs = map[string]outputNode{}
	for _, f := range ar.OutputFiles {
		res.Outputs[path.Clean(f.Path)] = outputNode{Kind: nodeFile, Data: fetched[files[f.Path]], Executable: f.IsExecutable}
	}
	return res, nil
}

// execute runs Execute to completion, resuming with WaitExecution when
// the stream breaks after the operation was named.
func (r *Remote) execute(ctx context.Context, req *repb.ExecuteRequest) (*longrunningpb.Operation, error) {
	stream, err := r.ex.Execute(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("remote Execute on %s: %w", r.endpoint, err)
	}
	name := ""
	for {
		op, err := stream.Recv()
		if err == nil {
			if op.Done {
				return op, nil
			}
			name = op.Name
			continue
		}
		if name == "" {
			return nil, fmt.Errorf("remote Execute on %s: %w", r.endpoint, err)
		}
		if errors.Is(err, io.EOF) || status.Code(err) == codes.Unavailable {
			if stream, err = r.ex.WaitExecution(ctx, &repb.WaitExecutionRequest{Name: name}); err != nil {
				return nil, fmt.Errorf("remote WaitExecution on %s: %w", r.endpoint, err)
			}
			continue
		}
		return nil, fmt.Errorf("remote Execute on %s: %w", r.endpoint, err)
	}
}
