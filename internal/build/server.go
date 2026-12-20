package build

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"path"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"cloud.google.com/go/longrunning/autogen/longrunningpb"
	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"
	smpb "github.com/bazelbuild/remote-apis/build/bazel/semver"
	bspb "google.golang.org/genproto/googleapis/bytestream"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/anypb"

	"hilang/internal/blobstore"
	"hilang/internal/hash"
)

// Server is a complete REAPI v2 endpoint — Capabilities, CAS, ByteStream,
// ActionCache and Execution — that executes actions in the Linux sandbox
// with its own hic. Any number of servers with the same tools are
// interchangeable workers: results depend only on the action.
type Server struct {
	repb.UnimplementedCapabilitiesServer
	repb.UnimplementedContentAddressableStorageServer
	repb.UnimplementedActionCacheServer
	repb.UnimplementedExecutionServer
	bspb.UnimplementedByteStreamServer

	name  string
	blobs *blobstore.Store[wireHash]
	root  string
	exec  *localExecutor

	mu  sync.Mutex
	ops map[string]*longrunningpb.Operation
	seq atomic.Uint64
	// Executed counts the actions this server ran.
	Executed atomic.Int64
}

// NewServer serves the store under root, executing with hic in sandbox
// ("linux" or "none"); name identifies it in results' metadata. Blobs
// are addressed by SHA-256 (DigestFunction).
func NewServer(name, root, hic, sandbox string) (*Server, error) {
	blobs := blobstore.Open(filepath.Join(root, "cas-sha256"), wireSum)
	if err := os.MkdirAll(filepath.Join(root, "reapi-ac"), 0o755); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(hic)
	if err != nil {
		return nil, fmt.Errorf("hic: %w", err)
	}
	return &Server{
		name: name, blobs: blobs, root: root, ops: map[string]*longrunningpb.Operation{},
		exec: &localExecutor{sandbox: sandbox, hic: hic, hicDigest: hash.Bytes(data)},
	}, nil
}

// Register adds the server's services to g.
func (s *Server) Register(g *grpc.Server) {
	repb.RegisterCapabilitiesServer(g, s)
	repb.RegisterContentAddressableStorageServer(g, s)
	repb.RegisterActionCacheServer(g, s)
	repb.RegisterExecutionServer(g, s)
	bspb.RegisterByteStreamServer(g, s)
}

// Serve accepts connections on lis until it fails or is closed.
func (s *Server) Serve(lis net.Listener) error {
	g := grpc.NewServer(grpc.MaxRecvMsgSize(8 << 20))
	s.Register(g)
	return g.Serve(lis)
}

// checkDigestFunction accepts SHA-256, named or (REAPI's default) left
// unset.
func checkDigestFunction(f repb.DigestFunction_Value) error {
	if f != DigestFunction && f != repb.DigestFunction_UNKNOWN {
		return status.Errorf(codes.InvalidArgument, "digest function %s: this server addresses blobs by SHA-256", f)
	}
	return nil
}

func (s *Server) GetCapabilities(context.Context, *repb.GetCapabilitiesRequest) (*repb.ServerCapabilities, error) {
	return &repb.ServerCapabilities{
		CacheCapabilities: &repb.CacheCapabilities{
			DigestFunctions:               []repb.DigestFunction_Value{DigestFunction},
			ActionCacheUpdateCapabilities: &repb.ActionCacheUpdateCapabilities{UpdateEnabled: true},
			MaxBatchTotalSizeBytes:        4 << 20,
			SymlinkAbsolutePathStrategy:   repb.SymlinkAbsolutePathStrategy_DISALLOWED,
		},
		ExecutionCapabilities: &repb.ExecutionCapabilities{
			DigestFunction: DigestFunction, DigestFunctions: []repb.DigestFunction_Value{DigestFunction}, ExecEnabled: true,
		},
		LowApiVersion:  &smpb.SemVer{Major: 2},
		HighApiVersion: &smpb.SemVer{Major: 2, Minor: 3},
	}, nil
}

// blob reads a blob by REAPI digest.
func (s *Server) blob(d *repb.Digest) ([]byte, error) {
	h, err := parseWire(d)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	data, err := s.blobs.Get(h)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, status.Errorf(codes.NotFound, "blob %s", d.Hash)
	}
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	if int64(len(data)) != d.SizeBytes {
		return nil, status.Errorf(codes.InvalidArgument, "blob %s has %d bytes, not %d", d.Hash, len(data), d.SizeBytes)
	}
	return data, nil
}

func (s *Server) putBlob(d *repb.Digest, data []byte) error {
	if wireSum(data).String() != d.GetHash() || int64(len(data)) != d.GetSizeBytes() {
		return status.Errorf(codes.InvalidArgument, "blob does not match digest %s/%d", d.GetHash(), d.GetSizeBytes())
	}
	if _, err := s.blobs.Put(data); err != nil {
		return status.Error(codes.Internal, err.Error())
	}
	return nil
}

func (s *Server) FindMissingBlobs(_ context.Context, req *repb.FindMissingBlobsRequest) (*repb.FindMissingBlobsResponse, error) {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return nil, err
	}
	res := &repb.FindMissingBlobsResponse{}
	for _, d := range req.BlobDigests {
		h, err := parseWire(d)
		if err != nil {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		ok, err := s.blobs.Has(h)
		if err != nil {
			return nil, status.Error(codes.Internal, err.Error())
		}
		if !ok {
			res.MissingBlobDigests = append(res.MissingBlobDigests, d)
		}
	}
	return res, nil
}

func (s *Server) BatchUpdateBlobs(_ context.Context, req *repb.BatchUpdateBlobsRequest) (*repb.BatchUpdateBlobsResponse, error) {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return nil, err
	}
	res := &repb.BatchUpdateBlobsResponse{}
	for _, r := range req.Requests {
		if r.Compressor != repb.Compressor_IDENTITY {
			return nil, status.Error(codes.InvalidArgument, "only identity-compressed blobs are accepted")
		}
		res.Responses = append(res.Responses, &repb.BatchUpdateBlobsResponse_Response{
			Digest: r.Digest, Status: status.Convert(s.putBlob(r.Digest, r.Data)).Proto(),
		})
	}
	return res, nil
}

func (s *Server) BatchReadBlobs(_ context.Context, req *repb.BatchReadBlobsRequest) (*repb.BatchReadBlobsResponse, error) {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return nil, err
	}
	res := &repb.BatchReadBlobsResponse{}
	for _, d := range req.Digests {
		data, err := s.blob(d)
		res.Responses = append(res.Responses, &repb.BatchReadBlobsResponse_Response{Digest: d, Data: data, Status: status.Convert(err).Proto()})
	}
	return res, nil
}

func (s *Server) GetTree(req *repb.GetTreeRequest, stream repb.ContentAddressableStorage_GetTreeServer) error {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return err
	}
	var dirs []*repb.Directory
	var walk func(*repb.Digest) error
	walk = func(d *repb.Digest) error {
		data, err := s.blob(d)
		if err != nil {
			return err
		}
		var dir repb.Directory
		if err := proto.Unmarshal(data, &dir); err != nil {
			return status.Errorf(codes.InvalidArgument, "directory %s: %v", d.Hash, err)
		}
		dirs = append(dirs, &dir)
		for _, child := range dir.Directories {
			if err := walk(child.Digest); err != nil {
				return err
			}
		}
		return nil
	}
	if err := walk(req.RootDigest); err != nil {
		return err
	}
	return stream.Send(&repb.GetTreeResponse{Directories: dirs})
}

// resourceDigest parses "[instance/]{blobs|uploads/<uuid>/blobs}/hash/size",
// the form of SHA-256 resource names (REAPI omits the digest function).
func resourceDigest(name string) (*repb.Digest, error) {
	parts := strings.Split(name, "/")
	if len(parts) < 3 || parts[len(parts)-3] != "blobs" {
		return nil, status.Errorf(codes.InvalidArgument, "resource name %q is not [instance/]blobs/{hash}/{size} or [instance/]uploads/{uuid}/blobs/{hash}/{size}", name)
	}
	size, err := strconv.ParseInt(parts[len(parts)-1], 10, 64)
	if err != nil || size < 0 {
		return nil, status.Errorf(codes.InvalidArgument, "resource name %q: size %q", name, parts[len(parts)-1])
	}
	return &repb.Digest{Hash: parts[len(parts)-2], SizeBytes: size}, nil
}

func (s *Server) Read(req *bspb.ReadRequest, stream bspb.ByteStream_ReadServer) error {
	d, err := resourceDigest(req.ResourceName)
	if err != nil {
		return err
	}
	data, err := s.blob(d)
	if err != nil {
		return err
	}
	if req.ReadOffset < 0 || req.ReadOffset > int64(len(data)) {
		return status.Error(codes.OutOfRange, "read offset")
	}
	data = data[req.ReadOffset:]
	if req.ReadLimit > 0 && req.ReadLimit < int64(len(data)) {
		data = data[:req.ReadLimit]
	}
	for off := 0; off < len(data); off += batchLimit {
		if err := stream.Send(&bspb.ReadResponse{Data: data[off:min(off+batchLimit, len(data))]}); err != nil {
			return err
		}
	}
	return nil
}

func (s *Server) Write(stream bspb.ByteStream_WriteServer) error {
	var name string
	var data []byte
	for {
		req, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			return status.Error(codes.InvalidArgument, "write ended before finish_write")
		}
		if err != nil {
			return err
		}
		if name == "" {
			name = req.ResourceName
		}
		if req.WriteOffset != int64(len(data)) {
			return status.Errorf(codes.InvalidArgument, "write offset %d, want %d", req.WriteOffset, len(data))
		}
		data = append(data, req.Data...)
		if req.FinishWrite {
			break
		}
	}
	d, err := resourceDigest(name)
	if err != nil {
		return err
	}
	if err := s.putBlob(d, data); err != nil {
		return err
	}
	return stream.SendAndClose(&bspb.WriteResponse{CommittedSize: int64(len(data))})
}

func (s *Server) QueryWriteStatus(_ context.Context, req *bspb.QueryWriteStatusRequest) (*bspb.QueryWriteStatusResponse, error) {
	d, err := resourceDigest(req.ResourceName)
	if err != nil {
		return nil, err
	}
	h, err := parseWire(d)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	ok, err := s.blobs.Has(h)
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	if ok {
		return &bspb.QueryWriteStatusResponse{CommittedSize: d.SizeBytes, Complete: true}, nil
	}
	return &bspb.QueryWriteStatusResponse{}, nil
}

func (s *Server) acPath(d *repb.Digest) (string, error) {
	h, err := parseWire(d)
	if err != nil {
		return "", status.Error(codes.InvalidArgument, err.Error())
	}
	return filepath.Join(s.root, "reapi-ac", h.String()), nil
}

func (s *Server) GetActionResult(_ context.Context, req *repb.GetActionResultRequest) (*repb.ActionResult, error) {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return nil, err
	}
	p, err := s.acPath(req.ActionDigest)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(p)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, status.Error(codes.NotFound, "no action result")
	}
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	var res repb.ActionResult
	if err := proto.Unmarshal(data, &res); err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	return &res, nil
}

func (s *Server) UpdateActionResult(_ context.Context, req *repb.UpdateActionResultRequest) (*repb.ActionResult, error) {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return nil, err
	}
	if err := s.storeResult(req.ActionDigest, req.ActionResult); err != nil {
		return nil, err
	}
	return req.ActionResult, nil
}

// storeResult records a result whose outputs are all in the CAS.
func (s *Server) storeResult(d *repb.Digest, res *repb.ActionResult) error {
	var refs []*repb.Digest
	var paths []string
	for _, f := range res.OutputFiles {
		refs, paths = append(refs, f.Digest), append(paths, f.Path)
	}
	for _, o := range res.OutputDirectories {
		refs, paths = append(refs, o.TreeDigest), append(paths, o.Path)
	}
	for i, ref := range refs {
		h, err := parseWire(ref)
		if err != nil {
			return status.Error(codes.InvalidArgument, err.Error())
		}
		if ok, err := s.blobs.Has(h); err != nil || !ok {
			return status.Errorf(codes.FailedPrecondition, "output %s is not in the CAS", paths[i])
		}
	}
	p, err := s.acPath(d)
	if err != nil {
		return err
	}
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(res)
	if err != nil {
		return status.Error(codes.Internal, err.Error())
	}
	if err := blobstore.WriteAtomic(p, data, 0o644); err != nil {
		return status.Error(codes.Internal, err.Error())
	}
	return nil
}

func (s *Server) Execute(req *repb.ExecuteRequest, stream repb.Execution_ExecuteServer) error {
	if err := checkDigestFunction(req.DigestFunction); err != nil {
		return err
	}
	name := fmt.Sprintf("operations/%s/%d", req.ActionDigest.GetHash(), s.seq.Add(1))
	meta, err := anypb.New(&repb.ExecuteOperationMetadata{Stage: repb.ExecutionStage_EXECUTING, ActionDigest: req.ActionDigest, DigestFunction: DigestFunction})
	if err != nil {
		return err
	}
	if err := stream.Send(&longrunningpb.Operation{Name: name, Metadata: meta}); err != nil {
		return err
	}
	resp, err := s.execute(stream.Context(), req)
	op := &longrunningpb.Operation{Name: name, Done: true}
	if err != nil {
		op.Result = &longrunningpb.Operation_Error{Error: status.Convert(err).Proto()}
	} else {
		packed, err := anypb.New(resp)
		if err != nil {
			return err
		}
		op.Result = &longrunningpb.Operation_Response{Response: packed}
	}
	s.mu.Lock()
	s.ops[name] = op
	s.mu.Unlock()
	return stream.Send(op)
}

func (s *Server) WaitExecution(req *repb.WaitExecutionRequest, stream repb.Execution_WaitExecutionServer) error {
	s.mu.Lock()
	op, ok := s.ops[req.Name]
	s.mu.Unlock()
	if !ok {
		return status.Errorf(codes.NotFound, "operation %s", req.Name)
	}
	return stream.Send(op)
}

// tree reads an input root into cmd: its files and symlinks by path.
func (s *Server) tree(d *repb.Digest, prefix string, cmd *command) error {
	data, err := s.inputBlob(d)
	if err != nil {
		return err
	}
	var dir repb.Directory
	if err := proto.Unmarshal(data, &dir); err != nil {
		return status.Errorf(codes.InvalidArgument, "directory %s: %v", d.Hash, err)
	}
	name := func(n string) (string, error) {
		if !filepath.IsLocal(n) || strings.Contains(n, "/") {
			return "", status.Errorf(codes.InvalidArgument, "name %q in directory %s", n, d.Hash)
		}
		return path.Join(prefix, n), nil
	}
	for _, f := range dir.Files {
		p, err := name(f.Name)
		if err != nil {
			return err
		}
		content, err := s.inputBlob(f.Digest)
		if err != nil {
			return err
		}
		cmd.Inputs[p], cmd.Executable[p] = content, f.IsExecutable
	}
	for _, l := range dir.Symlinks {
		p, err := name(l.Name)
		if err != nil {
			return err
		}
		if err := checkSymlink(p, l.Target); err != nil {
			return status.Errorf(codes.InvalidArgument, "input symlink %s: %v", p, err)
		}
		cmd.Symlinks[p] = l.Target
	}
	for _, c := range dir.Directories {
		p, err := name(c.Name)
		if err != nil {
			return err
		}
		if err := s.tree(c.Digest, p, cmd); err != nil {
			return err
		}
	}
	return nil
}

// inputBlob reads a blob an action references: a missing one fails the
// precondition that the client uploaded its inputs (REAPI Execute).
func (s *Server) inputBlob(d *repb.Digest) ([]byte, error) {
	data, err := s.blob(d)
	if status.Code(err) == codes.NotFound {
		return nil, status.Errorf(codes.FailedPrecondition, "missing blob %s/%d", d.GetHash(), d.GetSizeBytes())
	}
	return data, err
}

func (s *Server) execute(ctx context.Context, req *repb.ExecuteRequest) (*repb.ExecuteResponse, error) {
	if !req.SkipCacheLookup {
		if res, err := s.GetActionResult(ctx, &repb.GetActionResultRequest{ActionDigest: req.ActionDigest}); err == nil {
			return &repb.ExecuteResponse{Result: res, CachedResult: true}, nil
		} else if status.Code(err) != codes.NotFound {
			return nil, err
		}
	}
	var action repb.Action
	var command repb.Command
	data, err := s.inputBlob(req.ActionDigest)
	if err != nil {
		return nil, err
	}
	if err := proto.Unmarshal(data, &action); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "action: %v", err)
	}
	data, err = s.inputBlob(action.CommandDigest)
	if err != nil {
		return nil, err
	}
	if err := proto.Unmarshal(data, &command); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "command: %v", err)
	}
	cmd, outs, err := actionCommand(&command)
	if err != nil {
		return nil, err
	}
	if err := s.tree(action.InputRootDigest, "", &cmd); err != nil {
		return nil, err
	}
	for _, p := range platformProperties(&action, &command) {
		if name, ok := strings.CutPrefix(p.Name, "hilang-tool:"); ok {
			h, err := hash.Parse(p.Value)
			if err != nil {
				return nil, status.Errorf(codes.InvalidArgument, "tool %s digest: %v", name, err)
			}
			cmd.Tools[name] = h
		} else if p.Name != "OSFamily" || p.Value != "linux" {
			return nil, status.Errorf(codes.InvalidArgument, "unsupported platform property %s=%s", p.Name, p.Value)
		}
	}
	if err := s.exec.checkTools(cmd.Tools); err != nil {
		return nil, status.Error(codes.FailedPrecondition, err.Error())
	}
	run, err := s.exec.run(ctx, cmd)
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	s.Executed.Add(1)
	aux, err := enforcementStruct(run.Enforced)
	if err != nil {
		return nil, err
	}
	auxAny, err := anypb.New(aux)
	if err != nil {
		return nil, err
	}
	res := &repb.ActionResult{
		ExitCode:          int32(run.ExitCode),
		ExecutionMetadata: &repb.ExecutedActionMetadata{Worker: s.name, AuxiliaryMetadata: []*anypb.Any{auxAny}},
	}
	blobs := wireBlobs{}
	res.StdoutDigest, res.StderrDigest = blobs.add(run.Stdout), blobs.add(run.Stderr)
	if run.ExitCode == 0 {
		if err := outputResult(outs, run.Outputs, res, blobs); err != nil {
			return nil, status.Error(codes.Internal, err.Error())
		}
	}
	for _, b := range blobs {
		if _, err := s.blobs.Put(b); err != nil {
			return nil, status.Error(codes.Internal, err.Error())
		}
	}
	if run.ExitCode == 0 && !action.DoNotCache {
		if err := s.storeResult(req.ActionDigest, res); err != nil {
			return nil, err
		}
	}
	return &repb.ExecuteResponse{Result: res}, nil
}

// outputKind is how a Command declares an output path: in output_paths
// (REAPI v2.1, any kind of node), output_files or output_directories.
type outputKind uint8

const (
	declaredPath outputKind = iota
	declaredFile
	declaredDir
)

// declaredOutput is one declared output path, relative to the working
// directory.
type declaredOutput struct {
	path string
	kind outputKind
}

// actionCommand is the command a Command message describes, without its
// inputs, and its declared outputs.
func actionCommand(c *repb.Command) (command, []declaredOutput, error) {
	cmd := command{
		Argv: c.Arguments, Env: map[string]string{}, Tools: map[string]hash.Hash{}, Dir: c.WorkingDirectory,
		Inputs: map[string][]byte{}, Executable: map[string]bool{}, Symlinks: map[string]string{},
	}
	if len(cmd.Argv) == 0 {
		return cmd, nil, status.Error(codes.InvalidArgument, "command has no arguments")
	}
	if cmd.Dir != "" && !filepath.IsLocal(cmd.Dir) {
		return cmd, nil, status.Errorf(codes.InvalidArgument, "working directory %q is not inside the input root", cmd.Dir)
	}
	for _, e := range c.EnvironmentVariables {
		cmd.Env[e.Name] = e.Value
	}
	var outs []declaredOutput
	if len(c.OutputPaths) > 0 {
		for _, p := range c.OutputPaths {
			outs = append(outs, declaredOutput{p, declaredPath})
		}
	} else {
		for _, p := range c.OutputFiles {
			outs = append(outs, declaredOutput{p, declaredFile})
		}
		for _, p := range c.OutputDirectories {
			outs = append(outs, declaredOutput{p, declaredDir})
		}
	}
	for _, o := range outs {
		if !filepath.IsLocal(o.path) {
			return cmd, nil, status.Errorf(codes.InvalidArgument, "output path %q is not inside the working directory", o.path)
		}
		cmd.Outputs = append(cmd.Outputs, o.path)
	}
	return cmd, outs, nil
}

// outputResult fills res with the declared outputs among nodes — files,
// directories (as Tree messages, every Directory stored too) and symlinks
// — adding the blobs they reference to blobs.
func outputResult(outs []declaredOutput, nodes map[string]outputNode, res *repb.ActionResult, blobs wireBlobs) error {
	for _, o := range outs {
		p := path.Clean(filepath.ToSlash(o.path))
		n, ok := nodes[p]
		if !ok {
			continue
		}
		switch n.Kind {
		case nodeFile:
			if o.kind == declaredDir {
				return fmt.Errorf("output directory %s is a file", p)
			}
			res.OutputFiles = append(res.OutputFiles, &repb.OutputFile{Path: o.path, Digest: blobs.add(n.Data), IsExecutable: n.Executable})
		case nodeDir:
			if o.kind == declaredFile {
				return fmt.Errorf("output file %s is a directory", p)
			}
			tree, root, err := outputTree(p, nodes, blobs)
			if err != nil {
				return err
			}
			res.OutputDirectories = append(res.OutputDirectories, &repb.OutputDirectory{
				Path: o.path, TreeDigest: tree, IsTopologicallySorted: true, RootDirectoryDigest: root,
			})
		case nodeSymlink:
			l := &repb.OutputSymlink{Path: o.path, Target: n.Target}
			switch o.kind {
			case declaredPath:
				res.OutputSymlinks = append(res.OutputSymlinks, l)
			case declaredFile:
				res.OutputFileSymlinks = append(res.OutputFileSymlinks, l)
			case declaredDir:
				res.OutputDirectorySymlinks = append(res.OutputDirectorySymlinks, l)
			}
		}
	}
	return nil
}

// outputTree encodes the output directory at prefix among nodes as a
// REAPI Tree, its children in topological order without duplicates. It
// adds the tree, every Directory and every file to blobs and returns the
// digests of the tree and of its root Directory.
func outputTree(prefix string, nodes map[string]outputNode, blobs wireBlobs) (*repb.Digest, *repb.Digest, error) {
	type dir struct {
		files    map[string]*repb.FileNode
		symlinks map[string]*repb.SymlinkNode
		dirs     map[string]*dir
	}
	newDir := func() *dir {
		return &dir{files: map[string]*repb.FileNode{}, symlinks: map[string]*repb.SymlinkNode{}, dirs: map[string]*dir{}}
	}
	root := newDir()
	for p, n := range nodes {
		rel, ok := strings.CutPrefix(p, prefix+"/")
		if !ok {
			continue
		}
		parts := strings.Split(rel, "/")
		d := root
		for _, part := range parts[:len(parts)-1] {
			if d.dirs[part] == nil {
				d.dirs[part] = newDir()
			}
			d = d.dirs[part]
		}
		base := parts[len(parts)-1]
		switch n.Kind {
		case nodeFile:
			d.files[base] = &repb.FileNode{Name: base, Digest: blobs.add(n.Data), IsExecutable: n.Executable}
		case nodeSymlink:
			d.symlinks[base] = &repb.SymlinkNode{Name: base, Target: n.Target}
		case nodeDir:
			if d.dirs[base] == nil {
				d.dirs[base] = newDir()
			}
		}
	}
	// Post-order: each directory after its descendants.
	var post []*repb.Directory
	var encode func(*dir) (*repb.Directory, *repb.Digest, error)
	encode = func(d *dir) (*repb.Directory, *repb.Digest, error) {
		msg := &repb.Directory{}
		for _, n := range sortedNames(d.files) {
			msg.Files = append(msg.Files, d.files[n])
		}
		for _, n := range sortedNames(d.dirs) {
			_, child, err := encode(d.dirs[n])
			if err != nil {
				return nil, nil, err
			}
			msg.Directories = append(msg.Directories, &repb.DirectoryNode{Name: n, Digest: child})
		}
		for _, n := range sortedNames(d.symlinks) {
			msg.Symlinks = append(msg.Symlinks, d.symlinks[n])
		}
		digest, err := blobs.addProto(msg)
		post = append(post, msg)
		return msg, digest, err
	}
	rootMsg, rootDigest, err := encode(root)
	if err != nil {
		return nil, nil, err
	}
	tree := &repb.Tree{Root: rootMsg}
	seen := map[string]bool{rootDigest.Hash: true}
	for i := len(post) - 2; i >= 0; i-- {
		data, err := proto.MarshalOptions{Deterministic: true}.Marshal(post[i])
		if err != nil {
			return nil, nil, err
		}
		if h := wireSum(data).String(); !seen[h] {
			seen[h] = true
			tree.Children = append(tree.Children, post[i])
		}
	}
	treeDigest, err := blobs.addProto(tree)
	return treeDigest, rootDigest, err
}

func platformProperties(a *repb.Action, c *repb.Command) []*repb.Platform_Property {
	if a.Platform != nil {
		return a.Platform.Properties
	}
	return c.GetPlatform().GetProperties()
}
