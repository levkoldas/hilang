package build

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"
	bspb "google.golang.org/genproto/googleapis/bytestream"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	"hilang/internal/hash"
)

// DigestFunction is how HILANG identifies its digests on the REAPI wire.
// REAPI v2 enumerates its digest functions and has no BLAKE2b; proto3
// enums are open, so HILANG carries BLAKE2b-256 as this private value in
// every digest_function field (requests and Capabilities) and as the name
// DigestFunctionName in ByteStream resource names, as REAPI v2.3 does for
// every non-SHA-256 function. Digests are the 64-hex-digit BLAKE2b-256
// of the blob with its size. Servers that do not know the value reject
// the requests instead of misreading the digests (choices.md C7).
const DigestFunction = repb.DigestFunction_Value(0x4859)

// DigestFunctionName is DigestFunction in ByteStream resource names.
const DigestFunctionName = "hilangblake2b256"

// remoteCache is an action cache with a CAS: REAPI over gRPC or the
// bazel-remote HTTP protocol.
type remoteCache interface {
	// GetAction returns the result of the action whose key material is
	// keyBlob; false when there is none.
	GetAction(ctx context.Context, key hash.Hash, keyBlob []byte) (ActionRecord, bool, error)
	// PutAction stores the key material, the outputs (blobs holds their
	// bytes) and the result.
	PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error
	// Fetch downloads blobs by address and size.
	Fetch(ctx context.Context, want map[hash.Hash]int64) (map[hash.Hash][]byte, error)
	Close() error
}

// DialCache connects to a cache endpoint: grpc://host:port[/instance]
// (REAPI v2) or http(s)://host[:port][/prefix] (bazel-remote HTTP).
func DialCache(endpoint string) (remoteCache, error) {
	if strings.HasPrefix(endpoint, "http://") || strings.HasPrefix(endpoint, "https://") {
		return newHTTPCache(endpoint), nil
	}
	return DialRemote(endpoint)
}

// Remote is a Remote Execution API v2 endpoint: action cache, CAS (batch
// calls for small blobs, ByteStream for large ones) and execution.
type Remote struct {
	endpoint string
	conn     *grpc.ClientConn
	ac       repb.ActionCacheClient
	cas      repb.ContentAddressableStorageClient
	bs       bspb.ByteStreamClient
	ex       repb.ExecutionClient
	caps     repb.CapabilitiesClient
	instance string
}

// batchLimit is the largest blob sent or fetched through batch calls.
const batchLimit = 1 << 20

// recordPath is the auxiliary output carrying an action's HILANG record.
const recordPath = ".hilang/action-record.json"

// DialRemote connects to a REAPI endpoint "grpc://host:port[/instance]".
func DialRemote(endpoint string) (*Remote, error) {
	target, ok := strings.CutPrefix(endpoint, "grpc://")
	if !ok {
		return nil, fmt.Errorf("remote %q: want grpc://host:port[/instance]", endpoint)
	}
	target, instance, _ := strings.Cut(target, "/")
	conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, fmt.Errorf("remote %s: %w", endpoint, err)
	}
	return &Remote{
		endpoint: endpoint, conn: conn, instance: instance,
		ac:   repb.NewActionCacheClient(conn),
		cas:  repb.NewContentAddressableStorageClient(conn),
		bs:   bspb.NewByteStreamClient(conn),
		ex:   repb.NewExecutionClient(conn),
		caps: repb.NewCapabilitiesClient(conn),
	}, nil
}

// Close closes the connection.
func (r *Remote) Close() error { return r.conn.Close() }

// CheckCapabilities verifies that the endpoint speaks HILANG's digests and,
// when execution is needed, executes.
func (r *Remote) CheckCapabilities(ctx context.Context, execution bool) error {
	caps, err := r.caps.GetCapabilities(ctx, &repb.GetCapabilitiesRequest{InstanceName: r.instance})
	if err != nil {
		return fmt.Errorf("remote %s capabilities: %w", r.endpoint, err)
	}
	ok := false
	for _, f := range caps.GetCacheCapabilities().GetDigestFunctions() {
		ok = ok || f == DigestFunction
	}
	if !ok {
		return fmt.Errorf("remote %s does not accept HILANG BLAKE2b-256 digests (digest function %d)", r.endpoint, DigestFunction)
	}
	if execution && !caps.GetExecutionCapabilities().GetExecEnabled() {
		return fmt.Errorf("remote %s does not execute actions", r.endpoint)
	}
	return nil
}

func digestOf(h hash.Hash, size int) *repb.Digest {
	return &repb.Digest{Hash: h.String(), SizeBytes: int64(size)}
}

func parseDigest(d *repb.Digest) (hash.Hash, error) {
	if d == nil {
		return hash.Hash{}, errors.New("missing digest")
	}
	return hash.Parse(d.Hash)
}

// recordResult is the REAPI ActionResult of rec, with the blobs it
// references (outputs and the record) and their bytes.
func recordResult(rec ActionRecord, blobs map[hash.Hash][]byte) (*repb.ActionResult, map[hash.Hash][]byte, error) {
	record, err := json.Marshal(map[string]any{"solvers": rec.Solvers})
	if err != nil {
		return nil, nil, err
	}
	upload := map[hash.Hash][]byte{hash.Bytes(record): record}
	result := &repb.ActionResult{}
	for _, o := range rec.Outputs {
		data, ok := blobs[o.Digest]
		if !ok {
			return nil, nil, fmt.Errorf("output %s: blob %s not supplied", o.Path, o.Digest)
		}
		upload[o.Digest] = data
		result.OutputFiles = append(result.OutputFiles, &repb.OutputFile{
			Path: o.Path, Digest: digestOf(o.Digest, len(data)), IsExecutable: o.Executable,
		})
	}
	result.OutputFiles = append(result.OutputFiles, &repb.OutputFile{Path: recordPath, Digest: digestOf(hash.Bytes(record), len(record))})
	return result, upload, nil
}

// resultRecord reads an ActionResult written by recordResult.
func resultRecord(ctx context.Context, res *repb.ActionResult, fetch func(context.Context, map[hash.Hash]int64) (map[hash.Hash][]byte, error)) (ActionRecord, error) {
	var rec ActionRecord
	if res.ExitCode != 0 {
		return rec, fmt.Errorf("cached result of a failed action (exit %d)", res.ExitCode)
	}
	var recordDigest *repb.Digest
	for _, f := range res.OutputFiles {
		if f.Path == recordPath {
			recordDigest = f.Digest
			continue
		}
		h, err := parseDigest(f.Digest)
		if err != nil {
			return rec, fmt.Errorf("output %s: %w", f.Path, err)
		}
		rec.Outputs = append(rec.Outputs, OutputFile{Path: f.Path, Digest: h, Size: f.Digest.SizeBytes, Executable: f.IsExecutable})
	}
	if recordDigest == nil {
		return rec, fmt.Errorf("cached result has no %s", recordPath)
	}
	h, err := parseDigest(recordDigest)
	if err != nil {
		return rec, err
	}
	blobs, err := fetch(ctx, map[hash.Hash]int64{h: recordDigest.SizeBytes})
	if err != nil {
		return rec, err
	}
	var meta struct {
		Solvers []string `json:"solvers"`
	}
	if err := json.Unmarshal(blobs[h], &meta); err != nil {
		return rec, fmt.Errorf("cached record %s: %w", h, err)
	}
	rec.Solvers = meta.Solvers
	return rec, nil
}

// GetAction implements remoteCache.
func (r *Remote) GetAction(ctx context.Context, key hash.Hash, keyBlob []byte) (ActionRecord, bool, error) {
	res, err := r.ac.GetActionResult(ctx, &repb.GetActionResultRequest{
		InstanceName: r.instance, ActionDigest: digestOf(key, len(keyBlob)), DigestFunction: DigestFunction,
	})
	if status.Code(err) == codes.NotFound {
		return ActionRecord{}, false, nil
	}
	if err != nil {
		return ActionRecord{}, false, fmt.Errorf("remote action cache: %w", err)
	}
	rec, err := resultRecord(ctx, res, r.Fetch)
	if err != nil {
		return rec, false, fmt.Errorf("remote %s: %w", key, err)
	}
	return rec, true, nil
}

// PutAction implements remoteCache.
func (r *Remote) PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error {
	result, upload, err := recordResult(rec, blobs)
	if err != nil {
		return err
	}
	upload[key] = keyBlob
	if err := r.Upload(ctx, upload); err != nil {
		return err
	}
	_, err = r.ac.UpdateActionResult(ctx, &repb.UpdateActionResultRequest{
		InstanceName: r.instance, ActionDigest: digestOf(key, len(keyBlob)), ActionResult: result, DigestFunction: DigestFunction,
	})
	if err != nil {
		return fmt.Errorf("remote action cache update: %w", err)
	}
	return nil
}

// Upload stores the blobs the remote is missing.
func (r *Remote) Upload(ctx context.Context, blobs map[hash.Hash][]byte) error {
	req := &repb.FindMissingBlobsRequest{InstanceName: r.instance, DigestFunction: DigestFunction}
	for h, data := range blobs {
		req.BlobDigests = append(req.BlobDigests, digestOf(h, len(data)))
	}
	missing, err := r.cas.FindMissingBlobs(ctx, req)
	if err != nil {
		return fmt.Errorf("remote FindMissingBlobs: %w", err)
	}
	batch := &repb.BatchUpdateBlobsRequest{InstanceName: r.instance, DigestFunction: DigestFunction}
	for _, d := range missing.MissingBlobDigests {
		h, err := parseDigest(d)
		if err != nil {
			return err
		}
		data, ok := blobs[h]
		if !ok {
			return fmt.Errorf("remote reports %s missing, which was not offered", d.Hash)
		}
		if len(data) > batchLimit {
			if err := r.write(ctx, h, data); err != nil {
				return err
			}
			continue
		}
		batch.Requests = append(batch.Requests, &repb.BatchUpdateBlobsRequest_Request{Digest: d, Data: data})
	}
	if len(batch.Requests) == 0 {
		return nil
	}
	res, err := r.cas.BatchUpdateBlobs(ctx, batch)
	if err != nil {
		return fmt.Errorf("remote BatchUpdateBlobs: %w", err)
	}
	for _, x := range res.Responses {
		if err := status.ErrorProto(x.Status); err != nil {
			return fmt.Errorf("remote upload %s: %w", x.Digest.GetHash(), err)
		}
	}
	return nil
}

// resourcePrefix is the instance part of a ByteStream resource name.
func (r *Remote) resourcePrefix() string {
	if r.instance == "" {
		return ""
	}
	return r.instance + "/"
}

func (r *Remote) write(ctx context.Context, h hash.Hash, data []byte) error {
	stream, err := r.bs.Write(ctx)
	if err != nil {
		return fmt.Errorf("remote ByteStream.Write: %w", err)
	}
	name := fmt.Sprintf("%suploads/%s/blobs/%s/%s/%d", r.resourcePrefix(), h, DigestFunctionName, h, len(data))
	for off := 0; ; {
		end := min(off+batchLimit, len(data))
		err := stream.Send(&bspb.WriteRequest{
			ResourceName: name, WriteOffset: int64(off), Data: data[off:end], FinishWrite: end == len(data),
		})
		if err != nil {
			return fmt.Errorf("remote ByteStream.Write %s: %w", h, err)
		}
		off = end
		if off == len(data) {
			break
		}
	}
	res, err := stream.CloseAndRecv()
	if err != nil {
		return fmt.Errorf("remote ByteStream.Write %s: %w", h, err)
	}
	if res.CommittedSize != int64(len(data)) {
		return fmt.Errorf("remote committed %d of %d bytes of %s", res.CommittedSize, len(data), h)
	}
	return nil
}

// Fetch implements remoteCache, checking each blob against its address.
func (r *Remote) Fetch(ctx context.Context, want map[hash.Hash]int64) (map[hash.Hash][]byte, error) {
	out := make(map[hash.Hash][]byte, len(want))
	batch := &repb.BatchReadBlobsRequest{InstanceName: r.instance, DigestFunction: DigestFunction}
	for h, size := range want {
		if size > batchLimit {
			data, err := r.read(ctx, h, size)
			if err != nil {
				return nil, err
			}
			out[h] = data
			continue
		}
		batch.Digests = append(batch.Digests, &repb.Digest{Hash: h.String(), SizeBytes: size})
	}
	if len(batch.Digests) > 0 {
		res, err := r.cas.BatchReadBlobs(ctx, batch)
		if err != nil {
			return nil, fmt.Errorf("remote BatchReadBlobs: %w", err)
		}
		for _, x := range res.Responses {
			if err := status.ErrorProto(x.Status); err != nil {
				return nil, fmt.Errorf("remote read %s: %w", x.Digest.GetHash(), err)
			}
			h, err := parseDigest(x.Digest)
			if err != nil {
				return nil, err
			}
			out[h] = x.Data
		}
	}
	for h := range want {
		data, ok := out[h]
		if !ok {
			return nil, fmt.Errorf("remote did not return blob %s", h)
		}
		if hash.Bytes(data) != h {
			return nil, fmt.Errorf("remote blob %s does not match its address", h)
		}
	}
	return out, nil
}

func (r *Remote) read(ctx context.Context, h hash.Hash, size int64) ([]byte, error) {
	name := fmt.Sprintf("%sblobs/%s/%s/%d", r.resourcePrefix(), DigestFunctionName, h, size)
	stream, err := r.bs.Read(ctx, &bspb.ReadRequest{ResourceName: name})
	if err != nil {
		return nil, fmt.Errorf("remote ByteStream.Read %s: %w", h, err)
	}
	data := make([]byte, 0, size)
	for {
		res, err := stream.Recv()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("remote ByteStream.Read %s: %w", h, err)
		}
		data = append(data, res.Data...)
	}
	return data, nil
}
