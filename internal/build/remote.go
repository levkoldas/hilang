package build

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"
	bspb "google.golang.org/genproto/googleapis/bytestream"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	"hilang/internal/hash"
)

// DigestFunction is the REAPI digest function of every remote exchange:
// SHA-256, REAPI v2's default, which every REAPI server (Buildbarn,
// BuildBuddy, bazel-remote, EngFlow, hibuild serve) and the bazel-remote
// HTTP protocol accept. HILANG's own identities stay BLAKE2b-256 (action
// keys, the local CAS, manifests, lockfiles): the remote layer addresses
// each blob it sends by the SHA-256 of its bytes, carries the BLAKE2b
// digests of an action's outputs in the result's record, and checks every
// blob it receives against both.
const DigestFunction = repb.DigestFunction_SHA256

// wireHash is a SHA-256 blob address on the REAPI wire.
type wireHash [32]byte

func wireSum(data []byte) wireHash { return sha256.Sum256(data) }

func (h wireHash) String() string { return hex.EncodeToString(h[:]) }

func wireDigest(data []byte) *repb.Digest {
	h := wireSum(data)
	return &repb.Digest{Hash: h.String(), SizeBytes: int64(len(data))}
}

func parseWire(d *repb.Digest) (wireHash, error) {
	var h wireHash
	if d == nil {
		return h, errors.New("missing digest")
	}
	if len(d.Hash) != 2*len(h) {
		return h, fmt.Errorf("digest %q: %d hex digits, want %d", d.Hash, len(d.Hash), 2*len(h))
	}
	if _, err := hex.Decode(h[:], []byte(d.Hash)); err != nil {
		return h, fmt.Errorf("digest %q: %w", d.Hash, err)
	}
	if d.SizeBytes < 0 {
		return h, fmt.Errorf("digest %q: negative size", d.Hash)
	}
	return h, nil
}

// wireBlobs are blobs by wire address.
type wireBlobs map[wireHash][]byte

// add adds data and returns its digest.
func (b wireBlobs) add(data []byte) *repb.Digest {
	h := wireSum(data)
	b[h] = data
	return &repb.Digest{Hash: h.String(), SizeBytes: int64(len(data))}
}

// addProto adds msg's deterministic encoding.
func (b wireBlobs) addProto(msg proto.Message) (*repb.Digest, error) {
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(msg)
	if err != nil {
		return nil, err
	}
	return b.add(data), nil
}

// actionKeyFile is the input of a cache action: the key material.
const actionKeyFile = "hilang-action.cbor"

// cacheAction is the REAPI Action under which a HILANG action's result is
// cached: the command `hilang-action hilang-action.cbor` over an input
// root holding only the action's key material, so the action digest is a
// function of the key material alone. It returns the action digest and
// every blob the Action references.
func cacheAction(keyBlob []byte) (*repb.Digest, wireBlobs, error) {
	blobs := wireBlobs{}
	root, err := blobs.addProto(&repb.Directory{Files: []*repb.FileNode{{Name: actionKeyFile, Digest: blobs.add(keyBlob)}}})
	if err != nil {
		return nil, nil, err
	}
	cmd, err := blobs.addProto(&repb.Command{Arguments: []string{"hilang-action", actionKeyFile}})
	if err != nil {
		return nil, nil, err
	}
	action, err := blobs.addProto(&repb.Action{CommandDigest: cmd, InputRootDigest: root})
	return action, blobs, err
}

// remoteCache is an action cache with a CAS: REAPI over gRPC or the
// bazel-remote HTTP protocol.
type remoteCache interface {
	// GetAction returns the result of the action whose key material is
	// keyBlob, with the bytes of each output have reports the local store
	// lacks; false when the cache holds no result.
	GetAction(ctx context.Context, key hash.Hash, keyBlob []byte, have func(hash.Hash) (bool, error)) (ActionRecord, map[hash.Hash][]byte, bool, error)
	// PutAction stores the key material, the outputs (blobs holds their
	// bytes) and the result.
	PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error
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

// recordPath is the auxiliary output carrying an action's HILANG record:
// its solvers and the BLAKE2b-256 digest of each output.
const recordPath = ".hilang/action-record.json"

// actionMeta is the record's content.
type actionMeta struct {
	Solvers []string             `json:"solvers"`
	Outputs map[string]hash.Hash `json:"outputs"`
}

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

// CheckCapabilities verifies that the endpoint addresses blobs by SHA-256
// and, when execution is needed, executes.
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
		return fmt.Errorf("remote %s does not address blobs by SHA-256", r.endpoint)
	}
	if execution {
		ex := caps.GetExecutionCapabilities()
		if !ex.GetExecEnabled() {
			return fmt.Errorf("remote %s does not execute actions", r.endpoint)
		}
		if ex.GetDigestFunction() != DigestFunction && !containsDigestFunction(ex.GetDigestFunctions()) {
			return fmt.Errorf("remote %s does not execute SHA-256 actions", r.endpoint)
		}
	}
	return nil
}

func containsDigestFunction(fs []repb.DigestFunction_Value) bool {
	for _, f := range fs {
		if f == DigestFunction {
			return true
		}
	}
	return false
}

// recordResult is the REAPI ActionResult of rec, with the blobs it
// references (outputs and the record).
func recordResult(rec ActionRecord, blobs map[hash.Hash][]byte) (*repb.ActionResult, wireBlobs, error) {
	meta := actionMeta{Solvers: rec.Solvers, Outputs: map[string]hash.Hash{}}
	upload := wireBlobs{}
	result := &repb.ActionResult{}
	for _, o := range rec.Outputs {
		data, ok := blobs[o.Digest]
		if !ok {
			return nil, nil, fmt.Errorf("output %s: blob %s not supplied", o.Path, o.Digest)
		}
		meta.Outputs[o.Path] = o.Digest
		result.OutputFiles = append(result.OutputFiles, &repb.OutputFile{Path: o.Path, Digest: upload.add(data), IsExecutable: o.Executable})
	}
	record, err := json.Marshal(meta)
	if err != nil {
		return nil, nil, err
	}
	result.OutputFiles = append(result.OutputFiles, &repb.OutputFile{Path: recordPath, Digest: upload.add(record)})
	sort.Slice(result.OutputFiles, func(i, j int) bool { return result.OutputFiles[i].Path < result.OutputFiles[j].Path })
	return result, upload, nil
}

// fetcher downloads blobs by wire address and size, checking each
// against its address.
type fetcher func(ctx context.Context, want map[wireHash]int64) (wireBlobs, error)

// resultRecord reads an ActionResult written by recordResult: the record
// and the bytes of each output have reports missing, each checked against
// its BLAKE2b-256 digest.
func resultRecord(ctx context.Context, res *repb.ActionResult, fetch fetcher, have func(hash.Hash) (bool, error)) (ActionRecord, map[hash.Hash][]byte, error) {
	var rec ActionRecord
	if res.ExitCode != 0 {
		return rec, nil, fmt.Errorf("cached result of a failed action (exit %d)", res.ExitCode)
	}
	if len(res.OutputDirectories) > 0 || len(res.OutputSymlinks) > 0 || len(res.OutputFileSymlinks) > 0 || len(res.OutputDirectorySymlinks) > 0 {
		return rec, nil, errors.New("cached result has outputs other than files, which no HILANG action declares")
	}
	var recordDigest *repb.Digest
	for _, f := range res.OutputFiles {
		if f.Path == recordPath {
			recordDigest = f.Digest
		}
	}
	if recordDigest == nil {
		return rec, nil, fmt.Errorf("cached result has no %s", recordPath)
	}
	rh, err := parseWire(recordDigest)
	if err != nil {
		return rec, nil, err
	}
	got, err := fetch(ctx, map[wireHash]int64{rh: recordDigest.SizeBytes})
	if err != nil {
		return rec, nil, err
	}
	var meta actionMeta
	if err := json.Unmarshal(got[rh], &meta); err != nil {
		return rec, nil, fmt.Errorf("cached record %s: %w", rh, err)
	}
	rec.Solvers = meta.Solvers
	want := map[wireHash]int64{}
	expect := map[wireHash]hash.Hash{}
	for _, f := range res.OutputFiles {
		if f.Path == recordPath {
			continue
		}
		w, err := parseWire(f.Digest)
		if err != nil {
			return rec, nil, fmt.Errorf("output %s: %w", f.Path, err)
		}
		h, ok := meta.Outputs[f.Path]
		if !ok {
			return rec, nil, fmt.Errorf("cached record has no digest of output %s", f.Path)
		}
		rec.Outputs = append(rec.Outputs, OutputFile{Path: f.Path, Digest: h, Size: f.Digest.SizeBytes, Executable: f.IsExecutable})
		local, err := have(h)
		if err != nil {
			return rec, nil, err
		}
		if !local {
			want[w], expect[w] = f.Digest.SizeBytes, h
		}
	}
	if len(rec.Outputs) != len(meta.Outputs) {
		return rec, nil, errors.New("cached record names outputs the result does not hold")
	}
	fetched, err := fetch(ctx, want)
	if err != nil {
		return rec, nil, err
	}
	blobs := make(map[hash.Hash][]byte, len(fetched))
	for w, data := range fetched {
		h := expect[w]
		if hash.Bytes(data) != h {
			return rec, nil, fmt.Errorf("cached output blob %s does not match its BLAKE2b-256 digest %s", w, h)
		}
		blobs[h] = data
	}
	return rec, blobs, nil
}

// GetAction implements remoteCache.
func (r *Remote) GetAction(ctx context.Context, key hash.Hash, keyBlob []byte, have func(hash.Hash) (bool, error)) (ActionRecord, map[hash.Hash][]byte, bool, error) {
	action, _, err := cacheAction(keyBlob)
	if err != nil {
		return ActionRecord{}, nil, false, err
	}
	res, err := r.ac.GetActionResult(ctx, &repb.GetActionResultRequest{
		InstanceName: r.instance, ActionDigest: action, DigestFunction: DigestFunction,
	})
	if status.Code(err) == codes.NotFound {
		return ActionRecord{}, nil, false, nil
	}
	if err != nil {
		return ActionRecord{}, nil, false, fmt.Errorf("remote action cache: %w", err)
	}
	rec, blobs, err := resultRecord(ctx, res, r.Fetch, have)
	if err != nil {
		return rec, nil, false, fmt.Errorf("remote %s: %w", key, err)
	}
	return rec, blobs, true, nil
}

// PutAction implements remoteCache.
func (r *Remote) PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error {
	result, upload, err := recordResult(rec, blobs)
	if err != nil {
		return err
	}
	action, actionBlobs, err := cacheAction(keyBlob)
	if err != nil {
		return err
	}
	for h, data := range actionBlobs {
		upload[h] = data
	}
	if err := r.Upload(ctx, upload); err != nil {
		return err
	}
	_, err = r.ac.UpdateActionResult(ctx, &repb.UpdateActionResultRequest{
		InstanceName: r.instance, ActionDigest: action, ActionResult: result, DigestFunction: DigestFunction,
	})
	if err != nil {
		return fmt.Errorf("remote action cache update %s: %w", key, err)
	}
	return nil
}

// Upload stores the blobs the remote is missing.
func (r *Remote) Upload(ctx context.Context, blobs wireBlobs) error {
	req := &repb.FindMissingBlobsRequest{InstanceName: r.instance, DigestFunction: DigestFunction}
	for h, data := range blobs {
		req.BlobDigests = append(req.BlobDigests, &repb.Digest{Hash: h.String(), SizeBytes: int64(len(data))})
	}
	missing, err := r.cas.FindMissingBlobs(ctx, req)
	if err != nil {
		return fmt.Errorf("remote FindMissingBlobs: %w", err)
	}
	batch := &repb.BatchUpdateBlobsRequest{InstanceName: r.instance, DigestFunction: DigestFunction}
	for _, d := range missing.MissingBlobDigests {
		h, err := parseWire(d)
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

// uploadID is a random (version 4) UUID naming one ByteStream upload.
func uploadID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	x := hex.EncodeToString(b[:])
	return x[:8] + "-" + x[8:12] + "-" + x[12:16] + "-" + x[16:20] + "-" + x[20:], nil
}

// write uploads a large blob through ByteStream as
// {instance}/uploads/{uuid}/blobs/{hash}/{size} (REAPI omits the digest
// function component for SHA-256).
func (r *Remote) write(ctx context.Context, h wireHash, data []byte) error {
	id, err := uploadID()
	if err != nil {
		return err
	}
	stream, err := r.bs.Write(ctx)
	if err != nil {
		return fmt.Errorf("remote ByteStream.Write: %w", err)
	}
	name := fmt.Sprintf("%suploads/%s/blobs/%s/%d", r.resourcePrefix(), id, h, len(data))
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

// Fetch downloads blobs by wire address and size, checking each against
// its address.
func (r *Remote) Fetch(ctx context.Context, want map[wireHash]int64) (wireBlobs, error) {
	out := make(wireBlobs, len(want))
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
			h, err := parseWire(x.Digest)
			if err != nil {
				return nil, err
			}
			out[h] = x.Data
		}
	}
	for h, size := range want {
		data, ok := out[h]
		if !ok {
			return nil, fmt.Errorf("remote did not return blob %s", h)
		}
		if wireSum(data) != h || int64(len(data)) != size {
			return nil, fmt.Errorf("remote blob %s does not match its digest", h)
		}
	}
	return out, nil
}

// read downloads a large blob through ByteStream as
// {instance}/blobs/{hash}/{size}.
func (r *Remote) read(ctx context.Context, h wireHash, size int64) ([]byte, error) {
	name := fmt.Sprintf("%sblobs/%s/%d", r.resourcePrefix(), h, size)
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
