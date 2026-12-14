package build

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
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
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"

	"hilang/internal/hash"
)

// command is one process an action runs: argv over the declared inputs
// (workspace-relative paths), producing the declared outputs.
type command struct {
	Argv       []string
	Env        map[string]string
	Inputs     map[string][]byte
	Executable map[string]bool
	Outputs    []string
	// Tools are the digests of the tool binaries the command needs; an
	// executor runs it only with exactly these tools.
	Tools map[string]hash.Hash
}

// commandResult is a finished command.
type commandResult struct {
	ExitCode int
	Outputs  map[string][]byte
	Stdout   []byte
	Stderr   []byte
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
	root, binds, err := prepareRoot(cmd.Inputs, cmd.Executable, extra)
	if err != nil {
		return res, err
	}
	defer os.RemoveAll(root)
	var stdout, stderr bytes.Buffer
	var c *exec.Cmd
	if l.sandbox == "none" {
		argv0 := cmd.Argv[0]
		if argv0 == "hic" {
			argv0 = l.hic
		} else if rel, ok := strings.CutPrefix(argv0, "./"); ok {
			argv0 = filepath.Join(root, "work", rel)
		}
		path, err := exec.LookPath(argv0)
		if err != nil {
			return res, err
		}
		c = exec.Command(path, cmd.Argv[1:]...)
		c.Dir, c.Env = filepath.Join(root, "work"), env
		c.Stdout, c.Stderr = &stdout, &stderr
		res.Enforced = Enforcement{Kind: "none", Env: envKeys(env)}
		if err := c.Start(); err != nil {
			return res, err
		}
	} else {
		c, res.Enforced, err = startSandboxed(sandboxSpec{Root: root, Binds: binds, Argv: cmd.Argv, Env: env}, nil, &stdout, &stderr)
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
	res.Outputs = map[string][]byte{}
	for _, o := range cmd.Outputs {
		data, err := os.ReadFile(filepath.Join(root, "work", o))
		if err != nil {
			return res, fmt.Errorf("declared output %s was not produced: %w", o, err)
		}
		res.Outputs[o] = data
	}
	return res, nil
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

// inputTree encodes inputs as REAPI Directory messages: the root's digest
// and every blob (files and directories) by address.
func inputTree(inputs map[string][]byte, executable map[string]bool) (*repb.Digest, map[hash.Hash][]byte, error) {
	blobs := map[hash.Hash][]byte{}
	type dir struct {
		files map[string]*repb.FileNode
		dirs  map[string]*dir
	}
	newDir := func() *dir { return &dir{files: map[string]*repb.FileNode{}, dirs: map[string]*dir{}} }
	root := newDir()
	for name, data := range inputs {
		if !filepath.IsLocal(name) {
			return nil, nil, fmt.Errorf("input %q is not inside the workspace", name)
		}
		parts := strings.Split(filepath.ToSlash(name), "/")
		d := root
		for _, p := range parts[:len(parts)-1] {
			if d.dirs[p] == nil {
				d.dirs[p] = newDir()
			}
			d = d.dirs[p]
		}
		h := hash.Bytes(data)
		blobs[h] = data
		d.files[parts[len(parts)-1]] = &repb.FileNode{Name: parts[len(parts)-1], Digest: digestOf(h, len(data)), IsExecutable: executable[name]}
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
		return putProto(blobs, msg)
	}
	digest, err := encode(root)
	return digest, blobs, err
}

func sortedNames[V any](m map[string]V) []string {
	names := make([]string, 0, len(m))
	for n := range m {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// putProto adds msg's deterministic encoding to blobs.
func putProto(blobs map[hash.Hash][]byte, msg proto.Message) (*repb.Digest, error) {
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(msg)
	if err != nil {
		return nil, err
	}
	h := hash.Bytes(data)
	blobs[h] = data
	return digestOf(h, len(data)), nil
}

func (x *remoteExecutor) run(ctx context.Context, cmd command) (commandResult, error) {
	var res commandResult
	rootDigest, blobs, err := inputTree(cmd.Inputs, cmd.Executable)
	if err != nil {
		return res, err
	}
	platform := &repb.Platform{Properties: []*repb.Platform_Property{{Name: "OSFamily", Value: "linux"}}}
	for _, name := range sortedNames(cmd.Tools) {
		platform.Properties = append(platform.Properties, &repb.Platform_Property{Name: toolProperty(name), Value: cmd.Tools[name].String()})
	}
	sort.Slice(platform.Properties, func(i, j int) bool { return platform.Properties[i].Name < platform.Properties[j].Name })
	command := &repb.Command{Arguments: cmd.Argv, OutputPaths: append([]string(nil), cmd.Outputs...), Platform: platform}
	sort.Strings(command.OutputPaths)
	for _, k := range sortedNames(cmd.Env) {
		command.EnvironmentVariables = append(command.EnvironmentVariables, &repb.Command_EnvironmentVariable{Name: k, Value: cmd.Env[k]})
	}
	commandDigest, err := putProto(blobs, command)
	if err != nil {
		return res, err
	}
	actionDigest, err := putProto(blobs, &repb.Action{CommandDigest: commandDigest, InputRootDigest: rootDigest, Platform: platform})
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
	want := map[hash.Hash]int64{}
	paths := map[string]hash.Hash{}
	for _, f := range ar.OutputFiles {
		h, err := parseDigest(f.Digest)
		if err != nil {
			return res, err
		}
		want[h], paths[f.Path] = f.Digest.SizeBytes, h
	}
	var stdoutH, stderrH hash.Hash
	for _, s := range []struct {
		d *repb.Digest
		h *hash.Hash
	}{{ar.StdoutDigest, &stdoutH}, {ar.StderrDigest, &stderrH}} {
		if s.d != nil {
			if *s.h, err = parseDigest(s.d); err != nil {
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
	res.Outputs = map[string][]byte{}
	for _, o := range cmd.Outputs {
		h, ok := paths[path.Clean(o)]
		if !ok {
			return res, fmt.Errorf("remote execution on %s did not produce %s", x.r.endpoint, o)
		}
		res.Outputs[o] = fetched[h]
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
