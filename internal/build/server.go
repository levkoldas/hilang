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

	name string
	cas  *CAS
	root string
	exec *localExecutor

	mu  sync.Mutex
	ops map[string]*longrunningpb.Operation
	seq atomic.Uint64
	// Executed counts the actions this server ran.
	Executed atomic.Int64
}

// NewServer serves the store under root, executing with hic in sandbox
// ("linux" or "none"); name identifies it in results' metadata.
func NewServer(name, root, hic, sandbox string) (*Server, error) {
	cas, err := OpenCAS(root)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(filepath.Join(root, "reapi-ac"), 0o755); err != nil {
		return nil, err
	}
	data, err := os.ReadFile(hic)
	if err != nil {
		return nil, fmt.Errorf("hic: %w", err)
	}
	return &Server{
		name: name, cas: cas, root: root, ops: map[string]*longrunningpb.Operation{},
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

func checkDigestFunction(f repb.DigestFunction_Value) error {
	if f != DigestFunction && f != repb.DigestFunction_UNKNOWN {
		return status.Errorf(codes.InvalidArgument, "digest function %d: this server addresses blobs by BLAKE2b-256 (%d)", f, DigestFunction)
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
	h, err := parseDigest(d)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	data, err := s.cas.Get(h)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, status.Errorf(codes.NotFound, "blob %s", d.Hash)
	}
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	return data, nil
}

func (s *Server) putBlob(d *repb.Digest, data []byte) error {
	if hash.Bytes(data).String() != d.GetHash() || int64(len(data)) != d.GetSizeBytes() {
		return status.Errorf(codes.InvalidArgument, "blob does not match digest %s/%d", d.GetHash(), d.GetSizeBytes())
	}
	if _, err := s.cas.Put(data); err != nil {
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
		h, err := parseDigest(d)
		if err != nil {
			return nil, status.Error(codes.InvalidArgument, err.Error())
		}
		ok, err := s.cas.Has(h)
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

// resourceDigest parses "[instance/]{blobs|uploads/<id>/blobs}/[fn/]hash/size".
func resourceDigest(name string) (*repb.Digest, error) {
	parts := strings.Split(name, "/")
	if len(parts) < 3 {
		return nil, status.Errorf(codes.InvalidArgument, "resource name %q", name)
	}
	size, err := strconv.ParseInt(parts[len(parts)-1], 10, 64)
	if err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "resource name %q: %v", name, err)
	}
	if fn := parts[len(parts)-3]; fn != "blobs" && fn != DigestFunctionName {
		return nil, status.Errorf(codes.InvalidArgument, "resource name %q: digest function %q", name, fn)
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
	h, err := parseDigest(d)
	if err != nil {
		return nil, status.Error(codes.InvalidArgument, err.Error())
	}
	ok, err := s.cas.Has(h)
	if err != nil {
		return nil, status.Error(codes.Internal, err.Error())
	}
	if ok {
		return &bspb.QueryWriteStatusResponse{CommittedSize: d.SizeBytes, Complete: true}, nil
	}
	return &bspb.QueryWriteStatusResponse{}, nil
}

func (s *Server) acPath(d *repb.Digest) (string, error) {
	h, err := parseDigest(d)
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
	for _, f := range res.OutputFiles {
		h, err := parseDigest(f.Digest)
		if err != nil {
			return status.Error(codes.InvalidArgument, err.Error())
		}
		if ok, err := s.cas.Has(h); err != nil || !ok {
			return status.Errorf(codes.FailedPrecondition, "output %s is not in the CAS", f.Path)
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
	if err := writeAtomic(p, data, 0o644); err != nil {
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

// tree reads the files of an input root.
func (s *Server) tree(d *repb.Digest, prefix string, files map[string][]byte, exec map[string]bool) error {
	data, err := s.blob(d)
	if err != nil {
		return err
	}
	var dir repb.Directory
	if err := proto.Unmarshal(data, &dir); err != nil {
		return status.Errorf(codes.InvalidArgument, "directory %s: %v", d.Hash, err)
	}
	if len(dir.Symlinks) > 0 {
		return status.Error(codes.InvalidArgument, "input symlinks are not supported")
	}
	for _, f := range dir.Files {
		if !filepath.IsLocal(f.Name) || strings.Contains(f.Name, "/") {
			return status.Errorf(codes.InvalidArgument, "file name %q", f.Name)
		}
		content, err := s.blob(f.Digest)
		if err != nil {
			return err
		}
		p := path.Join(prefix, f.Name)
		files[p], exec[p] = content, f.IsExecutable
	}
	for _, c := range dir.Directories {
		if !filepath.IsLocal(c.Name) || strings.Contains(c.Name, "/") {
			return status.Errorf(codes.InvalidArgument, "directory name %q", c.Name)
		}
		if err := s.tree(c.Digest, path.Join(prefix, c.Name), files, exec); err != nil {
			return err
		}
	}
	return nil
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
	data, err := s.blob(req.ActionDigest)
	if err != nil {
		return nil, err
	}
	if err := proto.Unmarshal(data, &action); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "action: %v", err)
	}
	data, err = s.blob(action.CommandDigest)
	if err != nil {
		return nil, err
	}
	if err := proto.Unmarshal(data, &command); err != nil {
		return nil, status.Errorf(codes.InvalidArgument, "command: %v", err)
	}
	if command.WorkingDirectory != "" || len(command.OutputDirectories) > 0 {
		return nil, status.Error(codes.InvalidArgument, "working directories and output directories are not supported")
	}
	cmd := actionCommand(&command)
	cmd.Inputs, cmd.Executable = map[string][]byte{}, map[string]bool{}
	if err := s.tree(action.InputRootDigest, "", cmd.Inputs, cmd.Executable); err != nil {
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
	for _, out := range []struct {
		data []byte
		d    **repb.Digest
	}{{run.Stdout, &res.StdoutDigest}, {run.Stderr, &res.StderrDigest}} {
		h, err := s.cas.Put(out.data)
		if err != nil {
			return nil, status.Error(codes.Internal, err.Error())
		}
		*out.d = digestOf(h, len(out.data))
	}
	if run.ExitCode == 0 {
		for _, p := range cmd.Outputs {
			data := run.Outputs[p]
			h, err := s.cas.Put(data)
			if err != nil {
				return nil, status.Error(codes.Internal, err.Error())
			}
			res.OutputFiles = append(res.OutputFiles, &repb.OutputFile{Path: p, Digest: digestOf(h, len(data))})
		}
		if !action.DoNotCache {
			if err := s.storeResult(req.ActionDigest, res); err != nil {
				return nil, err
			}
		}
	}
	return &repb.ExecuteResponse{Result: res}, nil
}

// actionCommand is the command a Command message describes, without
// its inputs.
func actionCommand(c *repb.Command) command {
	cmd := command{Argv: c.Arguments, Env: map[string]string{}, Tools: map[string]hash.Hash{}}
	for _, e := range c.EnvironmentVariables {
		cmd.Env[e.Name] = e.Value
	}
	cmd.Outputs = append(cmd.Outputs, c.OutputPaths...)
	if len(cmd.Outputs) == 0 {
		cmd.Outputs = append(cmd.Outputs, c.OutputFiles...)
	}
	return cmd
}

func platformProperties(a *repb.Action, c *repb.Command) []*repb.Platform_Property {
	if a.Platform != nil {
		return a.Platform.Properties
	}
	return c.GetPlatform().GetProperties()
}
