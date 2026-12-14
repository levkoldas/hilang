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
// as serialized REAPI ActionResult messages under /ac/<digest>, blobs
// under /cas/<digest>; GET reads, PUT writes, 404 is a miss. Digests are
// HILANG's BLAKE2b-256 in hex.
type httpCache struct {
	base   string
	client *http.Client
}

func newHTTPCache(base string) *httpCache {
	return &httpCache{base: strings.TrimRight(base, "/"), client: &http.Client{}}
}

func (c *httpCache) Close() error { return nil }

func (c *httpCache) get(ctx context.Context, kind string, h hash.Hash) ([]byte, bool, error) {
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

func (c *httpCache) put(ctx context.Context, kind string, h hash.Hash, data []byte) error {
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

func (c *httpCache) GetAction(ctx context.Context, key hash.Hash, _ []byte) (ActionRecord, bool, error) {
	data, ok, err := c.get(ctx, "ac", key)
	if err != nil || !ok {
		return ActionRecord{}, false, err
	}
	var res repb.ActionResult
	if err := proto.Unmarshal(data, &res); err != nil {
		return ActionRecord{}, false, fmt.Errorf("http cache /ac/%s: %w", key, err)
	}
	rec, err := resultRecord(ctx, &res, c.Fetch)
	if err != nil {
		return rec, false, fmt.Errorf("http cache %s: %w", key, err)
	}
	return rec, true, nil
}

func (c *httpCache) PutAction(ctx context.Context, key hash.Hash, keyBlob []byte, rec ActionRecord, blobs map[hash.Hash][]byte) error {
	result, upload, err := recordResult(rec, blobs)
	if err != nil {
		return err
	}
	upload[key] = keyBlob
	for h, data := range upload {
		if err := c.put(ctx, "cas", h, data); err != nil {
			return err
		}
	}
	data, err := proto.MarshalOptions{Deterministic: true}.Marshal(result)
	if err != nil {
		return err
	}
	return c.put(ctx, "ac", key, data)
}

func (c *httpCache) Fetch(ctx context.Context, want map[hash.Hash]int64) (map[hash.Hash][]byte, error) {
	out := make(map[hash.Hash][]byte, len(want))
	for h := range want {
		data, ok, err := c.get(ctx, "cas", h)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, fmt.Errorf("http cache has no blob %s", h)
		}
		if hash.Bytes(data) != h {
			return nil, fmt.Errorf("http cache blob %s does not match its address", h)
		}
		out[h] = data
	}
	return out, nil
}
