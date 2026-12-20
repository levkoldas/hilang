package manifest

import (
	"fmt"

	"hilang/internal/cbor"
	"hilang/internal/cert"
	"hilang/internal/hash"
)

// Manifest is a decoded artifact manifest.
type Manifest struct {
	// Fields holds every manifest entry as decoded from canonical CBOR.
	Fields map[string]any
	// Raw is the manifest's canonical encoding.
	Raw []byte

	Source, Core, Final   hash.Hash
	Target                string
	CertificateChain      hash.Hash
	TranslationValidation hash.Hash
	Validation            Validation
}

// Decode parses a canonical manifest encoding.
func Decode(raw []byte) (Manifest, error) {
	v, err := cbor.Decode(raw)
	if err != nil {
		return Manifest{}, fmt.Errorf("manifest: %w", err)
	}
	r := reader{path: "manifest"}
	m := r.object(v)
	out := Manifest{Fields: m, Raw: raw}
	if version := r.uint(m, KeyVersion); r.err == nil && version != Version {
		return out, fmt.Errorf("manifest: unsupported version %d", version)
	}
	out.Source = r.hash(m, KeySource)
	out.Core = r.hash(m, KeyCore)
	out.Final = r.hash(m, KeyFinal)
	out.Target = r.text(m, KeyTarget)
	out.CertificateChain = r.hash(m, KeyCertificateChain)
	out.TranslationValidation = r.hash(m, KeyTranslationValidation)
	out.Validation = r.validation(r.field(m, KeyValidation))
	return out, r.err
}

// reader decodes typed fields of decoded CBOR, keeping the first error.
type reader struct {
	path string
	err  error
}

func (r *reader) fail(format string, args ...any) {
	if r.err == nil {
		r.err = fmt.Errorf("manifest: %s: "+format, append([]any{r.path}, args...)...)
	}
}

func (r *reader) object(v any) map[string]any {
	m, ok := v.(map[string]any)
	if !ok {
		r.fail("not a map")
	}
	return m
}

func (r *reader) field(m map[string]any, key string) any {
	v, ok := m[key]
	if !ok {
		r.fail("missing %s", key)
	}
	return v
}

// done reports the first error, or an unexpected field count: a record
// with fields this schema does not define is not this schema's record.
func (r *reader) done(m map[string]any, fields int) error {
	if r.err == nil && len(m) != fields {
		r.fail("%d fields, want %d", len(m), fields)
	}
	return r.err
}

func (r *reader) uint(m map[string]any, key string) uint64 {
	n, ok := r.field(m, key).(uint64)
	if !ok {
		r.fail("%s is not an unsigned integer", key)
	}
	return n
}

func (r *reader) text(m map[string]any, key string) string {
	s, ok := r.field(m, key).(string)
	if !ok {
		r.fail("%s is not text", key)
	}
	return s
}

func (r *reader) bytes(m map[string]any, key string) []byte {
	b, ok := r.field(m, key).([]byte)
	if !ok {
		r.fail("%s is not a byte string", key)
	}
	return b
}

func (r *reader) digest(v any, what string) hash.Hash {
	var h hash.Hash
	b, ok := v.([]byte)
	if !ok || len(b) != len(h) {
		r.fail("%s is not a %d-byte digest", what, len(h))
		return h
	}
	copy(h[:], b)
	return h
}

func (r *reader) hash(m map[string]any, key string) hash.Hash {
	return r.digest(r.field(m, key), key)
}

func (r *reader) list(m map[string]any, key string) []any {
	v := r.field(m, key)
	if v == nil {
		return nil // an empty Go slice encodes as null
	}
	l, ok := v.([]any)
	if !ok {
		r.fail("%s is not an array", key)
	}
	return l
}

func (r *reader) texts(m map[string]any, key string) []string {
	items := r.list(m, key)
	out := make([]string, 0, len(items))
	for _, it := range items {
		s, ok := it.(string)
		if !ok {
			r.fail("%s holds a non-text item", key)
		}
		out = append(out, s)
	}
	return out
}

func (r *reader) hashes(m map[string]any, key string) []hash.Hash {
	items := r.list(m, key)
	out := make([]hash.Hash, 0, len(items))
	for _, it := range items {
		out = append(out, r.digest(it, key))
	}
	return out
}

func (r *reader) certificate(v any) cert.Certificate {
	m := r.object(v)
	c := cert.Certificate{
		Version:   r.uint(m, "Version"),
		Source:    r.hash(m, "Source"),
		Goal:      r.hash(m, "Goal"),
		Solver:    r.text(m, "Solver"),
		Proof:     r.bytes(m, "Proof"),
		Checker:   r.text(m, "Checker"),
		EnvDigest: r.hash(m, "EnvDigest"),
	}
	r.done(m, 7)
	return c
}

func (r *reader) entry(v any) Entry {
	m := r.object(v)
	e := Entry{
		Pass:        r.text(m, "Pass"),
		Status:      r.text(m, "Status"),
		Reason:      r.text(m, "Reason"),
		Relation:    r.text(m, "Relation"),
		Before:      r.hash(m, "Before"),
		After:       r.hash(m, "After"),
		Artifact:    r.hash(m, "Artifact"),
		Hash:        r.hash(m, "Hash"),
		Certificate: r.certificate(r.field(m, "Certificate")),
	}
	r.done(m, 9)
	return e
}

func (r *reader) reflCert(v any) cert.ReflCert {
	m := r.object(v)
	c := cert.ReflCert{
		Version:            r.uint(m, "Version"),
		Function:           r.hash(m, "Function"),
		Pass:               r.text(m, "Pass"),
		BeforeIR:           r.hash(m, "BeforeIR"),
		AfterIR:            r.hash(m, "AfterIR"),
		Precondition:       r.hash(m, "Precondition"),
		SolverCertificates: r.hashes(m, "SolverCertificates"),
	}
	for _, item := range r.list(m, "Claims") {
		cm := r.object(item)
		c.Claims = append(c.Claims, cert.Claim{
			Relation: r.text(cm, "Relation"),
			Before:   r.hash(cm, "Before"),
			After:    r.hash(cm, "After"),
			Solver:   r.hash(cm, "Solver"),
			Proof:    r.hash(cm, "Proof"),
		})
		r.done(cm, 5)
	}
	r.done(m, 8)
	return c
}

// validation reads the packed proof material (PackedValidation) and
// restores its items.
func (r *reader) validation(v any) Validation {
	m := r.object(v)
	var p PackedValidation
	p.Start = r.hash(m, "Start")
	for _, e := range r.list(m, "Entries") {
		p.Entries = append(p.Entries, r.entry(e))
	}
	for _, c := range r.list(m, "Backend") {
		p.Backend = append(p.Backend, r.reflCert(c))
	}
	p.Evidence = r.bytes(m, "Evidence")
	p.Chunks = r.uints(r.list(m, "Chunks"), "Chunks")
	p.Core = r.uints(r.list(m, "Core"), "Core")
	for _, refs := range r.list(m, "Modules") {
		p.Modules = append(p.Modules, r.uints(r.items(refs, "Modules"), "Modules"))
	}
	for _, refs := range r.list(m, "Payloads") {
		p.Payloads = append(p.Payloads, r.uints(r.items(refs, "Payloads"), "Payloads"))
	}
	if r.done(m, 8) != nil {
		return Validation{}
	}
	out, err := p.unpack()
	if err != nil && r.err == nil {
		r.err = err
	}
	return out
}

// items is v as an array (null for an empty one).
func (r *reader) items(v any, what string) []any {
	if v == nil {
		return nil
	}
	l, ok := v.([]any)
	if !ok {
		r.fail("%s holds a non-array item", what)
	}
	return l
}

// uints reads an array of unsigned integers.
func (r *reader) uints(items []any, what string) []uint64 {
	out := make([]uint64, 0, len(items))
	for _, it := range items {
		n, ok := it.(uint64)
		if !ok {
			r.fail("%s holds a non-integer item", what)
		}
		out = append(out, n)
	}
	return out
}
