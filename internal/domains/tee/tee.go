// Package tee implements the trusted-execution passes of §35.3: enclave
// partitioning, information flow across the enclave boundary, robust
// declassification, attestation and constant-time checks, and lowering to
// SGX, TrustZone and SEV-SNP.
//
// An enclave function is a HILANG function performing operations of the
// std::tee `Enclave` interface. Its information flow is computed on its
// CORE term over two lattices — confidentiality (`classified` data is
// secret) and integrity (`untrusted` data is attacker-influenced) — with
// a program-counter label for implicit flows (Volpano, Smith & Irvine,
// JCS 1996). The enclave's attestation is the std::tee Attestation value
// it declares with `attest`.
package tee

import (
	"fmt"
	"maps"
	"slices"
	"sort"
	"strings"
	"sync"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/std"
)

// DiagCode is the diagnostic code of a rejected enclave.
const DiagCode = "domain-tee"

// Use is an operation of an enclave function at a source span, with the
// labels of the data it involves.
type Use struct {
	Span      ir.Span
	Secret    bool // depends on classified data (explicitly or through control flow)
	Untrusted bool // depends on untrusted data
}

// Program is one enclave function and its flows.
type Program struct {
	Decl     string
	Span     ir.Span
	Host     []HostUse // ambient host accesses
	Exports  []Use
	Releases []Use // declassify points; Untrusted: the release is attacker-influenced
	Branches []Use // conditions and match scrutinees
	Indexes  []Use // array indices
}

// HostUse is an access to an ambient host resource.
type HostUse struct {
	Label string
	Span  ir.Span
}

// Measurement is a measured component.
type Measurement struct {
	Component string
	Digest    int64
	Span      ir.Span
}

// Attestation is the attestation an enclave declares.
type Attestation struct {
	Decl     string
	Name     string
	Span     ir.Span
	Platform string // SGX, TrustZone or SevSnp
	Measured []Measurement
	Evidence []Measurement
	Chain    [][2]string
	Links    []ir.Span
}

// Extract returns every enclave function with its flows.
func Extract(v *domains.View) ([]Program, error) {
	var out []Program
	for _, t := range v.Traces {
		if !slices.ContainsFunc(t.Events, func(e domains.Event) bool { return e.Effect == "Enclave" }) {
			continue
		}
		d := v.Decl(t.Decl)
		p := Program{Decl: d.Name, Span: d.Span}
		a := &analysis{v: v, p: &p}
		env := map[string]label{}
		for _, b := range d.Params {
			env[b.Name] = label{}
		}
		a.label(d.Body, env, label{})
		out = append(out, p)
	}
	return out, nil
}

type label struct{ secret, untrusted bool }

func (l label) join(m label) label { return label{l.secret || m.secret, l.untrusted || m.untrusted} }

type analysis struct {
	v *domains.View
	p *Program
}

func (a *analysis) use(t *core.Term, l label) Use {
	return Use{Span: t.Span, Secret: l.secret, Untrusted: l.untrusted}
}

// label computes the label of t under the program-counter label pc and
// records the enclave's flow facts.
func (a *analysis) label(t *core.Term, env map[string]label, pc label) label {
	if t == nil {
		return label{}
	}
	switch t.Kind {
	case core.KVar:
		return env[t.Name]
	case core.KLet:
		if len(t.Args) != 2 || len(t.Binds) == 0 {
			break
		}
		v := a.label(t.Args[0], env, pc)
		inner := maps.Clone(env)
		inner[t.Binds[0].Name] = v
		return a.label(t.Args[1], inner, pc)
	case core.KIf:
		if len(t.Args) != 3 {
			break
		}
		c := a.label(t.Args[0], env, pc)
		a.p.Branches = append(a.p.Branches, a.use(t.Args[0], c))
		in := pc.join(c)
		return c.join(a.label(t.Args[1], env, in)).join(a.label(t.Args[2], env, in))
	case core.KMatch:
		if len(t.Args) == 0 {
			break
		}
		s := a.label(t.Args[0], env, pc)
		if len(t.Cases) > 1 {
			a.p.Branches = append(a.p.Branches, a.use(t.Args[0], s))
		}
		in := pc.join(s)
		out := s
		for _, c := range t.Cases {
			inner := maps.Clone(env)
			for _, n := range patternNames(c.Pattern, nil) {
				inner[n] = s
			}
			out = out.join(a.label(c.Body, inner, in))
		}
		return out
	case core.KPerform:
		return a.perform(t, env, pc)
	case core.KApp:
		var l label
		for _, x := range t.Args[1:] {
			l = l.join(a.label(x, env, pc))
		}
		if name, args, ok := core.ArrayCall(t); ok && strings.HasPrefix(name, "array_get") && len(args) >= 2 {
			a.p.Indexes = append(a.p.Indexes, a.use(args[1], a.label(args[1], env, pc)))
		}
		if len(t.Args) > 0 && t.Args[0].Kind == core.KVar {
			name := t.Args[0].Name
			if d := a.v.Decl(name); d != nil {
				for _, lbl := range d.Effect.Labels {
					if core.OperationEffect(lbl) == "Host" {
						a.p.Host = append(a.p.Host, HostUse{Label: lbl, Span: t.Span})
					}
				}
			}
		}
		return l
	}
	var l label
	for _, x := range t.Args {
		l = l.join(a.label(x, env, pc))
	}
	return l
}

func (a *analysis) perform(t *core.Term, env map[string]label, pc label) label {
	var arg label
	for _, x := range t.Args {
		arg = arg.join(a.label(x, env, pc))
	}
	switch core.OperationEffect(t.Name) {
	case "Host":
		a.p.Host = append(a.p.Host, HostUse{Label: t.Name, Span: t.Span})
		return label{untrusted: true}
	case "Enclave":
	default:
		return arg
	}
	in := arg.join(pc)
	switch core.OperationName(t.Name) {
	case "classified":
		return label{secret: true, untrusted: arg.untrusted}
	case "untrusted":
		return label{secret: arg.secret, untrusted: true}
	case "declassify":
		a.p.Releases = append(a.p.Releases, a.use(t, in))
		return label{untrusted: arg.untrusted}
	case "export":
		a.p.Exports = append(a.p.Exports, a.use(t, in))
		return label{}
	case "seal":
		// Sealed data is encrypted under the platform key: it may leave.
		return label{untrusted: arg.untrusted}
	}
	return arg
}

func patternNames(p *core.Pattern, out []string) []string {
	if p == nil {
		return out
	}
	if p.Kind == core.PatVar {
		out = append(out, p.Name)
	}
	for _, x := range p.Args {
		out = patternNames(x, out)
	}
	return out
}

// CheckPartition validates the partition ("enclave-partition-check"): an
// enclave function never touches an ambient host resource, directly or
// through a function it calls.
func (g Program) CheckPartition() error {
	if len(g.Host) > 0 {
		h := g.Host[0]
		return domains.Diagnostic(DiagCode, h.Span, "%s: enclave code accesses the host resource %s", g.Decl, h.Label)
	}
	return nil
}

// CheckBoundary proves noninterference at the enclave edge ("ifc-
// boundary-check"): no export depends, explicitly or through control
// flow, on classified data that was not declassified.
func (g Program) CheckBoundary() error {
	for _, e := range g.Exports {
		if e.Secret {
			return domains.Diagnostic(DiagCode, e.Span, "%s: the exported value depends on classified data", g.Decl)
		}
	}
	return nil
}

// CheckDeclassification proves robust declassification (Zdancewic &
// Myers, CSFW 2001; Myers, Sabelfeld & Zdancewic, JCS 2006): an attacker
// cannot influence what is released, so neither the released value nor
// the control flow reaching the release depends on untrusted data
// ("declassification-verify").
func (g Program) CheckDeclassification() error {
	for _, r := range g.Releases {
		if r.Untrusted {
			return domains.Diagnostic(DiagCode, r.Span, "%s: untrusted data influences this release", g.Decl)
		}
	}
	return nil
}

// CheckSideChannels proves constant-time behaviour inside the enclave
// ("side-channel-tee-check"): no branch condition and no memory index
// depends on classified data, so the control flow and address trace (the
// speculative and cache channels of SGX-class TEEs) are secret-independent.
func (g Program) CheckSideChannels() error {
	for _, b := range g.Branches {
		if b.Secret {
			return domains.Diagnostic(DiagCode, b.Span, "%s: a branch on classified data", g.Decl)
		}
	}
	for _, ix := range g.Indexes {
		if ix.Secret {
			return domains.Diagnostic(DiagCode, ix.Span, "%s: a memory access indexed by classified data", g.Decl)
		}
	}
	return nil
}

// ExtractAttestations reads every `Enclave.attest(a)`.
func ExtractAttestations(v *domains.View) ([]Attestation, error) {
	var out []Attestation
	for _, t := range v.Traces {
		for _, ev := range t.Events {
			if ev.Effect != "Enclave" || ev.Op != "attest" {
				continue
			}
			if len(ev.Values) != 1 || ev.Values[0].Kind != domains.VCtor {
				return nil, domains.Diagnostic(DiagCode, ev.Span, "%s: attest takes a constant Attestation", t.Decl)
			}
			a, err := attestation(v, t.Decl, ev.Values[0])
			if err != nil {
				return nil, err
			}
			out = append(out, a)
		}
	}
	return out, nil
}

func listElems(v domains.Value) []domains.Value {
	var out []domains.Value
	for v.Kind == domains.VCtor && strings.HasSuffix(v.Name, "Cons") && len(v.Fields) == 2 {
		out = append(out, v.Fields[0])
		v = v.Fields[1]
	}
	return out
}

func attestation(v *domains.View, decl string, val domains.Value) (Attestation, error) {
	a := Attestation{Decl: decl, Name: decl, Span: val.Span}
	if val.Via != "" {
		a.Name = val.Via
	}
	field := func(s domains.Value, name string) (domains.Value, error) {
		f, ok := v.Field(s, name)
		if !ok {
			return f, domains.Diagnostic(DiagCode, s.Span, "%s: %s has no field %s", decl, s.Name, name)
		}
		return f, nil
	}
	str := func(s domains.Value, name string) (string, error) {
		f, err := field(s, name)
		if err != nil {
			return "", err
		}
		if f.Kind != domains.VStr {
			return "", domains.Diagnostic(DiagCode, f.Span, "%s: %s is a constant string", decl, name)
		}
		return f.Str, nil
	}
	p, err := field(val, "platform")
	if err != nil {
		return a, err
	}
	a.Platform = p.Name[strings.LastIndex(p.Name, ":")+1:]
	for _, set := range []struct {
		name string
		into *[]Measurement
	}{{"measured", &a.Measured}, {"evidence", &a.Evidence}} {
		f, err := field(val, set.name)
		if err != nil {
			return a, err
		}
		for _, m := range listElems(f) {
			c, err := str(m, "component")
			if err != nil {
				return a, err
			}
			dg, err := field(m, "digest")
			if err != nil {
				return a, err
			}
			if dg.Kind != domains.VNat && dg.Kind != domains.VInt {
				return a, domains.Diagnostic(DiagCode, dg.Span, "%s: a digest is a constant number", decl)
			}
			*set.into = append(*set.into, Measurement{Component: c, Digest: dg.Int, Span: m.Span})
		}
	}
	chain, err := field(val, "chain")
	if err != nil {
		return a, err
	}
	for _, l := range listElems(chain) {
		parent, err := str(l, "parent")
		if err != nil {
			return a, err
		}
		child, err := str(l, "child")
		if err != nil {
			return a, err
		}
		a.Chain = append(a.Chain, [2]string{parent, child})
		a.Links = append(a.Links, l.Span)
	}
	return a, nil
}

func (a Attestation) measured(c string) (Measurement, bool) {
	i := slices.IndexFunc(a.Measured, func(m Measurement) bool { return m.Component == c })
	if i < 0 {
		return Measurement{}, false
	}
	return a.Measured[i], true
}

// CheckAttestation binds measurements to evidence ("attestation-proof-
// check"): the toolchain and version are measured, every measured
// component appears in the evidence with the same digest, and the
// evidence claims nothing unmeasured.
func (a Attestation) CheckAttestation() ([]string, error) {
	for _, required := range []string{"code", "toolchain", "version"} {
		if _, ok := a.measured(required); !ok {
			return nil, domains.Diagnostic(DiagCode, a.Span, "%s: the measurement does not bind the %s", a.Name, required)
		}
	}
	var comps []string
	for _, m := range a.Measured {
		i := slices.IndexFunc(a.Evidence, func(e Measurement) bool { return e.Component == m.Component })
		if i < 0 {
			return nil, domains.Diagnostic(DiagCode, m.Span, "%s: no evidence for %s", a.Name, m.Component)
		}
		if e := a.Evidence[i]; e.Digest != m.Digest {
			return nil, domains.Diagnostic(DiagCode, e.Span, "%s: %s measured %#x, evidence %#x", a.Name, m.Component, m.Digest, e.Digest)
		}
		comps = append(comps, m.Component)
	}
	for _, e := range a.Evidence {
		if _, ok := a.measured(e.Component); !ok {
			return nil, domains.Diagnostic(DiagCode, e.Span, "%s: evidence for the unmeasured %s", a.Name, e.Component)
		}
	}
	sort.Strings(comps)
	return comps, nil
}

// CheckNesting validates nested attestation chains ("nested-enclave-
// check"): the nesting forms a tree rooted at the hardware root "hw",
// every node has one parent, and every node in the chain is measured.
func (a Attestation) CheckNesting() (map[string]int, error) {
	parent := map[string]string{}
	spans := map[string]ir.Span{}
	for i, n := range a.Chain {
		if p, ok := parent[n[1]]; ok && p != n[0] {
			return nil, domains.Diagnostic(DiagCode, a.Links[i], "%s: %s has parents %s and %s", a.Name, n[1], p, n[0])
		}
		parent[n[1]] = n[0]
		spans[n[1]] = a.Links[i]
	}
	depth := map[string]int{}
	for _, child := range slices.Sorted(maps.Keys(parent)) {
		d := 0
		for x := child; x != "hw"; x = parent[x] {
			if _, ok := parent[x]; !ok {
				return nil, domains.Diagnostic(DiagCode, spans[child], "%s: the chain of %s is not rooted in hw", a.Name, child)
			}
			if _, ok := a.measured(x); !ok {
				return nil, domains.Diagnostic(DiagCode, spans[x], "%s: %s in the chain is unmeasured", a.Name, x)
			}
			if d++; d > len(parent) {
				return nil, domains.Diagnostic(DiagCode, spans[child], "%s: the attestation chain of %s is cyclic", a.Name, child)
			}
		}
		depth[child] = d
	}
	return depth, nil
}

// Primitives maps the unified interface's operations to each platform's
// effect operations (std::tee).
var Primitives = map[string]map[string]string{
	"SGX":       {"seal": "Sgx.egetkey", "report": "Sgx.ereport"},
	"TrustZone": {"seal": "OpTee.hukSeal", "report": "OpTee.ptaReport"},
	"SevSnp":    {"seal": "Snp.msgKeyReq", "report": "Snp.msgReportReq"},
}

// platformEffects is the std::tee declarations of the platform effects.
var platformEffects = sync.OnceValues(func() (map[string]core.Decl, error) {
	src, ok := std.Source("std::tee")
	if !ok {
		return nil, fmt.Errorf("tee: std::tee is missing")
	}
	m, err := core.Elaborate(src, hash.Bytes(src))
	if err != nil {
		return nil, err
	}
	md, err := core.Decode(m)
	if err != nil {
		return nil, err
	}
	out := map[string]core.Decl{}
	for _, d := range md.Decls {
		if d.Kind == "effect" {
			out[d.Name] = d
		}
	}
	return out, nil
})

// Lower rewrites the module for the platform ("tee-unify-lower"): every
// performed `Enclave.seal` and `Enclave.report` becomes the platform's
// operation and every effect row names it instead; the platform's effect
// declaration joins the module. It returns the rewritten module and the
// number of operations lowered.
func Lower(md *core.ModuleData, platform string) (core.ModuleData, int, error) {
	prims, ok := Primitives[platform]
	if !ok {
		return core.ModuleData{}, 0, fmt.Errorf("tee: no lowering for platform %s", platform)
	}
	effects, err := platformEffects()
	if err != nil {
		return core.ModuleData{}, 0, err
	}
	ren := map[string]string{}
	for op, target := range prims {
		ren["Enclave."+op] = target
	}
	out := *md
	out.Decls = make([]core.Decl, 0, len(md.Decls)+1)
	lowered := 0
	for _, d := range md.Decls {
		d.Effect = relabelRow(d.Effect, ren)
		d.Result = relabel(d.Result, ren, &lowered)
		params := make([]*core.Binding, len(d.Params))
		for i, b := range d.Params {
			nb := *b
			nb.Type = relabel(b.Type, ren, &lowered)
			params[i] = &nb
		}
		d.Params = params
		d.Body = relabel(d.Body, ren, &lowered)
		out.Decls = append(out.Decls, d)
	}
	name := core.OperationEffect(prims["seal"])
	if !slices.ContainsFunc(out.Decls, func(d core.Decl) bool { return d.Kind == "effect" && d.Name == name }) {
		out.Decls = append(out.Decls, effects[name])
	}
	return out, lowered, nil
}

func relabelRow(r core.Row, ren map[string]string) core.Row {
	changed := false
	labels := make([]string, len(r.Labels))
	for i, l := range r.Labels {
		labels[i] = l
		if n, ok := ren[l]; ok {
			labels[i], changed = n, true
		}
	}
	if !changed {
		return r
	}
	sort.Strings(labels)
	r.Labels = slices.Compact(labels)
	return r
}

// relabel copies t with the operations and row labels renamed; lowered
// counts the renamed performs.
func relabel(t *core.Term, ren map[string]string, lowered *int) *core.Term {
	if t == nil {
		return nil
	}
	n := *t
	if n.Kind == core.KPerform {
		if to, ok := ren[n.Name]; ok {
			n.Name = to
			*lowered++
		}
	}
	n.Effect = relabelRow(n.Effect, ren)
	n.Type = relabel(t.Type, ren, lowered)
	if t.Args != nil {
		n.Args = make([]*core.Term, len(t.Args))
		for i, a := range t.Args {
			n.Args[i] = relabel(a, ren, lowered)
		}
	}
	if t.Binds != nil {
		n.Binds = make([]*core.Binding, len(t.Binds))
		for i, b := range t.Binds {
			if b == nil {
				continue
			}
			nb := *b
			nb.Type = relabel(b.Type, ren, lowered)
			n.Binds[i] = &nb
		}
	}
	if t.Cases != nil {
		n.Cases = make([]*core.Case, len(t.Cases))
		for i, c := range t.Cases {
			if c == nil {
				continue
			}
			nc := *c
			nc.Body = relabel(c.Body, ren, lowered)
			n.Cases[i] = &nc
		}
	}
	return &n
}

// AttestFunction is the platform attestation flow as HILANG code
// ("tee-attest-lower"): `name_attest (nonce : Int) (data : Int) : Int`
// binds the verifier's nonce, the caller's report data and every measured
// digest into the report data (a wrapping polynomial hash in the order
// of the measurements) and performs the unified report operation on it,
// which tee-unify-lower maps to the platform's.
func (a Attestation) AttestFunction(md *core.ModuleData) (core.Decl, error) {
	comps, err := a.CheckAttestation()
	if err != nil {
		return core.Decl{}, err
	}
	var report *core.Decl
	for i := range md.Decls {
		if d := &md.Decls[i]; d.Kind == "effect" && d.Name == "Enclave" {
			report = d
		}
	}
	if report == nil {
		return core.Decl{}, fmt.Errorf("tee: %s: the module has no Enclave effect", a.Name)
	}
	span := a.Span
	intT := &core.Term{Kind: core.KCon, Name: "Int", Span: span}
	v := func(n string) *core.Term { return &core.Term{Kind: core.KVar, Name: n, Type: intT, Span: span} }
	lit := func(n int64) *core.Term {
		return &core.Term{Kind: core.KLit, Name: "int", Text: fmt.Sprint(n), Value: uint64(n), Type: intT, Span: span}
	}
	prim := func(op string, x, y *core.Term) *core.Term {
		return &core.Term{Kind: core.KPrim, Name: op, Args: []*core.Term{x, y}, Type: intT, Span: span}
	}
	// h = ((nonce ·% P +% data) ·% P +% d₁) ·% P +% … over the measured digests.
	const p = 1_000_003
	acc := prim(core.PrimAddWrap, prim(core.PrimMulWrap, v("nonce"), lit(p)), v("data"))
	for _, c := range comps {
		m, _ := a.measured(c)
		acc = prim(core.PrimAddWrap, prim(core.PrimMulWrap, acc, lit(p)), lit(m.Digest))
	}
	row := core.Row{Labels: []string{"Enclave.report"}}
	result := &core.Term{Kind: core.KComputation, Args: []*core.Term{intT}, Effect: row, Span: span}
	body := &core.Term{Kind: core.KPerform, Name: "Enclave.report", Args: []*core.Term{acc}, Type: intT, Span: span}
	param := func(n string) *core.Binding {
		return &core.Binding{Name: n, Mult: ir.Unrestricted, Type: intT, Span: span}
	}
	return core.Decl{Kind: "fn", Name: a.Name + "_attest", Modifiers: []string{"total"}, Params: []*core.Binding{param("nonce"), param("data")},
		Result: result, Effect: row, Span: span, Body: body}, nil
}
