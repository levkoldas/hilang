package core

import (
	"bytes"
	"slices"
	"sync"

	"hilang/internal/cbor"
	"hilang/internal/ir"
)

// Encode returns the canonical CBOR payload used as ir.Module.Data.
func Encode(md ModuleData) []byte {
	return encodeScratch(&md).ownedBytes()
}

// Fixed record keys below are written in encoded key order (shorter text
// keys first, then bytewise order). Only affine coefficients have dynamic keys.
type wireEncoder struct{ cbor.Encoder }

var wireScratch = sync.Pool{New: func() any { return new(wireEncoder) }}

const maxWireScratch = 1 << 20

func encodeScratch(md *ModuleData) *wireEncoder {
	e := wireScratch.Get().(*wireEncoder)
	e.module(md)
	return e
}

func (e *wireEncoder) release() {
	if cap(e.Encoder) <= maxWireScratch {
		e.Encoder = e.Encoder[:0]
		wireScratch.Put(e)
	}
}

func (e *wireEncoder) ownedBytes() []byte {
	if cap(e.Encoder) > maxWireScratch {
		return e.Encoder // too large to put back in the pool; transfer ownership
	}
	out := bytes.Clone(e.Encoder)
	e.release()
	return out
}

// EncodeChanged returns data unchanged if it is already the canonical
// encoding of md. Otherwise it returns a newly owned canonical payload.
func EncodeChanged(md ModuleData, data []byte) ([]byte, bool) {
	e := encodeScratch(&md)
	if !bytes.Equal(e.Encoder, data) {
		return e.ownedBytes(), true
	}
	e.release()
	return data, false
}

// MatchesEncoding reports whether data is exactly the canonical encoding of md.
func MatchesEncoding(md ModuleData, data []byte) bool {
	e := encodeScratch(&md)
	match := bytes.Equal(e.Encoder, data)
	e.release()
	return match
}

// normalizeModule applies the wire decoder's defaults and conversions for
// synthetic CORE checks. The decoded tree owns its strings and byte strings.
func normalizeModule(md *ModuleData) (ModuleData, error) {
	e := encodeScratch(md)
	out, err := DecodeData(e.Encoder)
	e.release()
	return out, err
}

func (e *wireEncoder) module(md *ModuleData) {
	e.Map(9)
	e.Text("decls")
	e.Array(len(md.Decls))
	for i := range md.Decls {
		e.decl(&md.Decls[i])
	}
	e.Text("spans")
	e.Array(len(md.Spans))
	for i := range md.Spans {
		e.span(&md.Spans[i])
	}
	e.Text("erased")
	e.Uint(md.ProofsErased)
	e.Text("module")
	e.Text(md.Module)
	e.Text("source")
	e.ByteString(md.Source[:])
	e.Text("version")
	e.Uint(md.Version)
	e.Text("diagnostics")
	e.Array(len(md.Diagnostics))
	for i := range md.Diagnostics {
		d := &md.Diagnostics[i]
		e.Map(3)
		e.Text("code")
		e.Text(d.Code)
		e.Text("span")
		e.span(&d.Span)
		e.Text("message")
		e.Text(d.Message)
	}
	e.Text("obligations")
	e.Array(len(md.Obligations))
	for i := range md.Obligations {
		e.obligation(&md.Obligations[i])
	}
	e.Text("certificates")
	e.Array(len(md.Certificates))
	for i := range md.Certificates {
		e.certificate(&md.Certificates[i])
	}
}

func (e *wireEncoder) decl(d *Decl) {
	if d.LawLHS != nil {
		e.Map(22)
	} else {
		e.Map(20)
	}
	e.Text("ops")
	e.Array(len(d.Ops))
	for _, o := range d.Ops {
		e.signature(o.Name, o.Type, &o.Span)
	}
	e.Text("body")
	e.term(d.Body)
	e.Text("kind")
	e.Text(d.Kind)
	e.Text("name")
	e.Text(d.Name)
	e.Text("span")
	e.span(&d.Span)
	e.Text("ctors")
	e.Array(len(d.Ctors))
	for _, c := range d.Ctors {
		e.signature(c.Name, c.Type, &c.Span)
	}
	e.Text("grade")
	e.grade(&d.Grade)
	e.Text("proof")
	e.proof(d.Proof)
	e.Text("effect")
	e.row(&d.Effect)
	e.Text("fields")
	e.Array(len(d.Fields))
	for _, f := range d.Fields {
		e.signature(f.Name, f.Type, &f.Span)
	}
	e.Text("metric")
	e.term(d.Metric)
	e.Text("params")
	e.bindings(d.Params)
	e.Text("result")
	e.term(d.Result)
	e.Text("solver")
	e.Text(d.Solver)
	e.Text("clauses")
	e.Array(len(d.Clauses))
	for _, c := range d.Clauses {
		e.Map(4)
		e.Text("body")
		e.term(c.Body)
		e.Text("name")
		e.Text(c.Name)
		e.Text("span")
		e.span(&c.Span)
		e.Text("patterns")
		e.patterns(c.Patterns)
	}
	if d.LawLHS != nil {
		e.Text("law_lhs")
		e.term(d.LawLHS)
		e.Text("law_rhs")
		e.term(d.LawRHS)
	}
	e.Text("contracts")
	e.Array(len(d.Contracts))
	for _, c := range d.Contracts {
		e.contract(c)
	}
	e.Text("modifiers")
	e.texts(d.Modifiers)
	e.Text("attributes")
	e.texts(d.Attributes)
	e.Text("proof_budget")
	e.Uint(d.ProofBudget)
	e.Text("decrease_proof")
	e.proof(d.DecreaseProof)
}

func (e *wireEncoder) signature(name string, typ *Term, span *ir.Span) {
	e.Map(3)
	e.Text("name")
	e.Text(name)
	e.Text("span")
	e.span(span)
	e.Text("type")
	e.term(typ)
}

func (e *wireEncoder) contract(c *Contract) {
	e.Map(7)
	e.Text("kind")
	e.Text(c.Kind)
	e.Text("span")
	e.span(&c.Span)
	e.Text("term")
	e.term(c.Term)
	e.Text("text")
	e.Text(c.Text)
	e.Text("grade")
	e.grade(c.Grade)
	e.Text("values")
	e.texts(c.Values)
	e.Text("formula")
	e.formula(c.Formula)
}

func (e *wireEncoder) span(s *ir.Span) {
	e.Map(3)
	e.Text("hi")
	e.Uint(uint64(s.Hi))
	e.Text("lo")
	e.Uint(uint64(s.Lo))
	e.Text("file")
	e.ByteString(s.File[:])
}

func (e *wireEncoder) row(r *Row) {
	e.Map(3)
	e.Text("tail")
	e.Text(r.Tail)
	e.Text("closed")
	e.Bool(r.Closed)
	e.Text("labels")
	e.texts(r.Labels)
}

func (e *wireEncoder) texts(values []string) {
	e.Array(len(values))
	for _, s := range values {
		e.Text(s)
	}
}

func (e *wireEncoder) terms(terms []*Term) {
	e.Array(len(terms))
	for _, t := range terms {
		e.term(t)
	}
}

func (e *wireEncoder) term(t *Term) {
	if t == nil {
		e.Null()
		return
	}
	e.Map(17)
	e.Text("id")
	e.Uint(uint64(t.ID))
	e.Text("args")
	e.terms(t.Args)
	e.Text("kind")
	e.Uint(uint64(t.Kind))
	e.Text("mult")
	e.Uint(uint64(t.Mult))
	e.Text("name")
	e.Text(t.Name)
	e.Text("span")
	e.span(&t.Span)
	e.Text("text")
	e.Text(t.Text)
	e.Text("type")
	e.term(t.Type)
	e.Text("binds")
	e.bindings(t.Binds)
	e.Text("cases")
	e.Array(len(t.Cases))
	for _, c := range t.Cases {
		e.Map(3)
		e.Text("body")
		e.term(c.Body)
		e.Text("span")
		e.span(&c.Span)
		e.Text("pattern")
		e.pattern(c.Pattern)
	}
	e.Text("grade")
	e.grade(&t.Grade)
	e.Text("proof")
	e.proof(t.Proof)
	e.Text("value")
	e.Uint(t.Value)
	e.Text("effect")
	e.row(&t.Effect)
	e.Text("formula")
	e.formula(t.Formula)
	e.Text("pattern")
	e.pattern(t.Pattern)
	e.Text("universe")
	e.Uint(uint64(t.Universe))
}

func (e *wireEncoder) bindings(bindings []*Binding) {
	e.Array(len(bindings))
	for _, b := range bindings {
		if b == nil {
			e.Map(0)
			continue
		}
		e.Map(6)
		e.Text("mult")
		e.Uint(uint64(b.Mult))
		e.Text("name")
		e.Text(b.Name)
		e.Text("span")
		e.span(&b.Span)
		e.Text("type")
		e.term(b.Type)
		e.Text("implicit")
		e.Bool(b.Implicit)
		e.Text("instance")
		e.Bool(b.Instance)
	}
}

func (e *wireEncoder) patterns(patterns []*Pattern) {
	e.Array(len(patterns))
	for _, p := range patterns {
		e.pattern(p)
	}
}

func (e *wireEncoder) pattern(p *Pattern) {
	if p == nil {
		e.Null()
		return
	}
	e.Map(6)
	e.Text("lit")
	e.Text(p.Lit)
	e.Text("args")
	e.patterns(p.Args)
	e.Text("kind")
	e.Uint(uint64(p.Kind))
	e.Text("name")
	e.Text(p.Name)
	e.Text("span")
	e.span(&p.Span)
	e.Text("implicit")
	e.Uint(uint64(p.Implicit))
}

func (e *wireEncoder) grade(g *Grade) {
	if g == nil {
		e.Null()
		return
	}
	e.Map(5)
	e.Text("op")
	e.Uint(uint64(g.Op))
	e.Text("args")
	e.Array(len(g.Args))
	for _, a := range g.Args {
		e.grade(a)
	}
	e.Text("name")
	e.Text(g.Name)
	e.Text("text")
	e.Text(g.Text)
	e.Text("value")
	e.Uint(g.Value)
}

func (e *wireEncoder) linExpr(l *LinExpr) {
	if l == nil {
		e.Null()
		return
	}
	e.Map(3)
	e.Text("coeff")
	e.Map(len(l.Coeff))
	var small [8]string
	keys := small[:0]
	if len(l.Coeff) > len(small) {
		keys = make([]string, 0, len(l.Coeff))
	}
	for k := range l.Coeff {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, cbor.CompareTextKeys)
	for _, k := range keys {
		e.Text(k)
		e.Int(l.Coeff[k])
	}
	e.Text("const")
	e.Int(l.Const)
	e.Text("terms")
	e.terms(l.Terms)
}

func (e *wireEncoder) formula(f *Formula) {
	if f == nil {
		e.Null()
		return
	}
	e.Map(7)
	e.Text("args")
	e.Array(len(f.Args))
	for _, a := range f.Args {
		e.formula(a)
	}
	e.Text("comp")
	e.Uint(uint64(f.Comp))
	e.Text("kind")
	e.Uint(uint64(f.Kind))
	e.Text("left")
	e.linExpr(f.Left)
	e.Text("span")
	e.span(&f.Span)
	e.Text("text")
	e.Text(f.Text)
	e.Text("right")
	e.linExpr(f.Right)
}

func (e *wireEncoder) proof(p *Proof) {
	if p == nil {
		e.Null()
		return
	}
	e.Map(7)
	e.Text("args")
	e.Array(len(p.Args))
	for _, a := range p.Args {
		e.proof(a)
	}
	e.Text("cert")
	e.certificate(p.Cert)
	e.Text("goal")
	e.Text(p.Goal)
	e.Text("kind")
	e.Uint(uint64(p.Kind))
	e.Text("span")
	e.span(&p.Span)
	e.Text("tactic")
	e.Text(p.Tactic)
	e.Text("formula")
	e.Text(p.Formula)
}

func (e *wireEncoder) certificate(c *Certificate) {
	if c == nil {
		e.Null()
		return
	}
	e.Map(7)
	e.Text("env")
	e.ByteString(c.EnvDigest[:])
	e.Text("goal")
	e.ByteString(c.Goal[:])
	e.Text("proof")
	e.ByteString(c.Proof)
	e.Text("solver")
	e.Text(c.Solver)
	e.Text("source")
	e.ByteString(c.Source[:])
	e.Text("checker")
	e.Text(c.Checker)
	e.Text("version")
	e.Uint(c.Version)
}

func (e *wireEncoder) obligation(o *Obligation) {
	e.Map(9)
	e.Text("id")
	e.Uint(o.ID)
	e.Text("cert")
	e.ByteString(o.CertHash[:])
	e.Text("goal")
	e.Text(o.Goal)
	e.Text("kind")
	e.Text(o.Kind)
	e.Text("span")
	e.span(&o.Span)
	e.Text("solver")
	e.Text(o.Solver)
	e.Text("formula")
	e.formula(o.Formula)
	e.Text("discharged")
	e.Bool(o.Discharged)
	e.Text("assumptions")
	e.texts(o.Assumptions)
}
