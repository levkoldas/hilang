package build

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"

	repb "github.com/bazelbuild/remote-apis/build/bazel/remote/execution/v2"
	"google.golang.org/protobuf/proto"

	"hilang/internal/hash"
)

// httpCache speaks the bazel-remote HTTP cache protocol: action results
// as serialized REAPI ActionResult messages under /ac/<action digest>,
// blobs under /cas/<digest>; GET reads, PUT writes, 404 is a miss.
// Digests are SHA-256 in hex (DigestFunction), and action digests those of
// cacheAction, as for the REAPI cache.
type httpCache struct {
	base   string
	client *http.Client
}

func newHTTPCache(base string) *httpCache {
	return &httpCache{base: strings.TrimRight(base, "/"), client: &http.Client{}}
}

func (c *httpCache) Close() error { return nil }

func (c *httpCache) get(ctx context.Context, kind string, h wireHash) ([]byte, bool, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base+"/"+kind+"/"+h.String(), nil)
	if err != nil {
		return nil, false, err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return nil, false, fmt.Errorf("http cache: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, false, nil
	}
	if resp.StatusCode != http.StatusOK {
		return nil, false, fmt.Errorf("http cache GET /%s/%s: %s", kind, h, resp.Status)
	}
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, false, fmt.Errorf("http cache GET /%s/%s: %w", kind, h, err)
	}
	return data, true, nil
}

func (c *httpCache) put(ctx context.Context, kind string, h wireHash, data []byte) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, c.base+"/"+kind+"/"+h.String(), bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.ContentLength = int64(len(data))
	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("http cache: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode/100 != 2 {
		return fmt.Errorf("http cache PUT /%s/%s: %s", kind, h, resp.Status)
	}
	return nil
}

func (c *httpCache) GetAction(ctx context.Context, key hash.Hash, keyBlob []byte, have func(hash.Hash) (bool, error)) (ActionRecord, map[hash.Hash][]byte, bool, error) {
	action, _, err := cacheAction(keyBlob)
	if err != nil {
		return ActionRecord{}, nil, false, err
	}
	ah, err := parseWire(action)
	if err != nil {
		return ActionRecord{}, nil, false, err
	}
	data, ok, err := c.get(ctx, "ac", ah)
	if err != nil || !ok {
		return ActionRecord{}, nil, false, err
	}
	var res repb.ActionResult
	if err := proto.Unmarshal(data, &res); err != nil {
		return ActionRecord{}, nil, false, fmt.Errorf("http cache /ac/%s: %w", ah, err)
	}
	rec, blobs, err := resultRecord(ctx, &res, c.fetch, have)
	if err != nil {
		return rec, nil, false, fmt.Errorf("http cache %s: %w", key, err)
	}
	return rec, blobs, true, nil
}

func (c *httpCache) PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error {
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
	for h, data := range upload {
		if err := c.put(ctx, "cas", h, data); err != nil {
			return err
		}
	}
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(result)
	if err != nil {
		return err
	}
	ah, err := parseWire(action)
	if err != nil {
		return err
	}
	return c.put(ctx, "ac", ah, data)
}

// fetch downloads blobs, checking each against its address.
func (c *httpCache) fetch(ctx context.Context, want map[wireHash]int64) (wireBlobs, error) {
	out := make(wireBlobs, len(want))
	for h, size := range want {
		data, ok, err := c.get(ctx, "cas", h)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, fmt.Errorf("http cache has no blob %s", h)
		}
		if wireSum(data) != h || int64(len(data)) != size {
			return nil, fmt.Errorf("http cache blob %s does not match its digest", h)
		}
		out[h] = data
	}
	return out, nil
}
