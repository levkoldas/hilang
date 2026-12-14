package passes

import (
	"fmt"
	"os"
	"testing"

	"hilang/internal/cbor"
	"hilang/internal/core"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/pass"
)

func coreModuleFrom(t *testing.T, path string) ir.Module {
	t.Helper()
	src, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		t.Fatal(err)
	}
	m.Hash = pass.Address(m.Data)
	return m
}

// runDomainPasses runs names in order on m, requires each to report the
// status its class gives (a transform transformed, a check checked, any
// other domain) under a certificate that checks, and returns their
// artifacts by pass name.
func runDomainPasses(t *testing.T, m ir.Module, names ...string) *cval {
	t.Helper()
	r, err := NewRegistry()
	if err != nil {
		t.Fatal(err)
	}
	ctx := &pass.Context{}
	arts := &cval{kind: cMap, fields: map[string]*cval{}}
	for _, name := range names {
		p, ok := r.Get(name)
		if !ok {
			t.Fatalf("%s is not registered", name)
		}
		res, err := pass.Execute(ctx, p, m)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if want := domainStatus(t, name); res.Status != want {
			t.Fatalf("%s: status %s (%s), want %s", name, res.Status, res.Reason, want)
		}
		if err := pass.Check(name, res.Relation, m, res.Module, res.Artifact, res.Certificate); err != nil {
			t.Fatalf("%s certificate: %v", name, err)
		}
		arts.fields[name] = decodeArtifact(t, res.Artifact)
	}
	return arts
}

// domainStatus is the status a domain pass reports when it runs.
func domainStatus(t *testing.T, name string) pass.Status {
	t.Helper()
	class, ok := DomainClassOf(name)
	if !ok {
		t.Fatalf("%s is not a domain pass", name)
	}
	switch class {
	case Transform:
		return pass.Transformed
	case Check:
		return pass.Checked
	}
	return pass.Domain
}

// cval is a decoded CBOR artifact with nil-safe navigation.
type cval struct {
	kind   cvalKind
	b      bool
	u      uint64
	i      int64
	f      float64
	text   string
	bytes  []byte
	items  []*cval
	fields map[string]*cval
}

type cvalKind int

const (
	cNull cvalKind = iota
	cBool
	cUint
	cInt
	cFloat
	cText
	cBytes
	cArray
	cMap
)

func decodeArtifact(t *testing.T, data []byte) *cval {
	t.Helper()
	v, err := cbor.Decode(data)
	if err != nil {
		t.Fatalf("artifact: %v", err)
	}
	return toCval(v)
}

func toCval(v any) *cval {
	switch x := v.(type) {
	case nil:
		return &cval{kind: cNull}
	case bool:
		return &cval{kind: cBool, b: x}
	case uint64:
		return &cval{kind: cUint, u: x}
	case int64:
		return &cval{kind: cInt, i: x}
	case float64:
		return &cval{kind: cFloat, f: x}
	case string:
		return &cval{kind: cText, text: x}
	case []byte:
		return &cval{kind: cBytes, bytes: x}
	case []any:
		c := &cval{kind: cArray, items: make([]*cval, len(x))}
		for i, it := range x {
			c.items[i] = toCval(it)
		}
		return c
	case map[string]any:
		c := &cval{kind: cMap, fields: make(map[string]*cval, len(x))}
		for k, it := range x {
			c.fields[k] = toCval(it)
		}
		return c
	}
	panic(fmt.Sprintf("unexpected decoded CBOR %T", v))
}

func (c *cval) get(key string) *cval {
	if c == nil || c.kind != cMap {
		return nil
	}
	return c.fields[key]
}

func (c *cval) uintValue() (uint64, bool) {
	if c == nil || c.kind != cUint {
		return 0, false
	}
	return c.u, true
}
