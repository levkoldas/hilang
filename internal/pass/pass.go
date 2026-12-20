// Package pass is the pass framework of specification.md §4.3: the
// Pass contract, typed invariants, the dependency-ordered registry, and the
// independent checking of every pass result.
//
// A pass only computes. Execute checks its declared preconditions on the
// input, runs it, checks its postconditions on the output, and then issues
// the pass certificate itself, binding the pass, the checked relation and
// the content addresses of input, output and artifact. The certificate is
// accepted only after a checker that shares no code with the pass has
// recomputed the goal from the input and output bytes and re-established
// the relation from them: byte identity for a pass that checks or analyses
// without changing the module, kernel re-admission of the output for a
// pass that rewrites CORE, and recomputation from the admitted input for
// proof erasure. A rewrite whose relation does not hold is refused: the
// module is kept and the pass is recorded as declined with the checker's
// reason (translation validation). A pass that did not run on the module
// reports the reason it declined, and gets no certificate.
package pass

import (
	"bytes"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"

	"hilang/internal/cbor"
	"hilang/internal/cert"
	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
	"hilang/internal/query"
)

// Diagnostic is a structured compiler diagnostic.
type Diagnostic struct {
	Code    string
	Span    ir.Span
	Message string
}

// Context supplies shared services to the passes of one pipeline. The CORE
// decoder it shares serves passes and invariants, never the checkers: the
// checkers decode with their own, whose trees no pass sees.
type Context struct {
	Query   *query.Engine
	core    core.Decoder
	checker core.Decoder
	program *core.ModuleData
	input   core.PassInput
	view    *domains.View
	refused int // RefusedChanges
	// addressed are the payloads whose addresses the pipeline computed
	// last (a pass's input and output), with their addresses.
	addressed [2]addressedPayload
}

type addressedPayload struct {
	data []byte // a private copy, so a change to the caller's bytes is seen
	hash hash.Hash
}

// address is Address(data). A payload byte-identical to one of the last
// two addressed keeps its address: comparing the bytes is the same check
// as hashing them, at a fraction of the cost, and most passes leave the
// module unchanged.
func (c *Context) address(data []byte) hash.Hash {
	for i := range c.addressed {
		if a := &c.addressed[i]; a.data != nil && bytes.Equal(a.data, data) {
			return a.hash
		}
	}
	h := Address(data)
	c.addressed[1] = c.addressed[0]
	c.addressed[0] = addressedPayload{data: bytes.Clone(data), hash: h}
	if c.addressed[0].data == nil {
		c.addressed[0].data = []byte{}
	}
	return h
}

// DecodeCore returns a read-only view of a CORE payload.
func (c *Context) DecodeCore(data []byte) (core.ModuleData, error) {
	md, err := c.decodeCore(data)
	if err != nil {
		return core.ModuleData{}, err
	}
	return *md, nil
}

// CheckCore admits a CORE/ELAB module and shares its decoded tree.
func (c *Context) CheckCore(m ir.Module) (core.ModuleData, error) {
	return core.CheckAndDecode(m, &c.core)
}

// CorePassInput shares the read-only preparation of a decoded module across
// the CORE passes run on it.
func (c *Context) CorePassInput(data []byte) (*core.PassInput, error) {
	if _, err := c.decodeCore(data); err != nil {
		return nil, err
	}
	return &c.input, nil
}

// DomainView returns the typed domain view of a CORE payload (shared by
// the domain passes run on it; read-only).
func (c *Context) DomainView(data []byte) (*domains.View, error) {
	md, err := c.decodeCore(data)
	if err != nil {
		return nil, err
	}
	if c.view == nil {
		c.view = domains.Load(md)
		c.view.TallyRefused(&c.refused)
	}
	return c.view, nil
}

// RefusedChanges is the number of backend optimization changes the
// native compilations of the domain passes run in this context have
// refused (domains.View.NoteRefused).
func (c *Context) RefusedChanges() int { return c.refused }

func (c *Context) decodeCore(data []byte) (*core.ModuleData, error) {
	md, err := c.core.Decode(data)
	if err != nil {
		return nil, err
	}
	if c.program != md {
		c.program, c.input, c.view = md, core.NewPassInput(md), nil
	}
	return md, nil
}

// Address is the content address of a module payload.
func Address(data []byte) hash.Hash { return hash.Bytes(data) }

// Invariant is a typed property of a module that Execute checks before
// (precondition) or after (postcondition) a pass.
type Invariant struct {
	Name  string
	Check func(*Context, ir.Module) error
}

// The invariants of the pipeline's modules.
var (
	// Addressed: the module's hash is its payload's content address.
	Addressed = Invariant{"addressed", func(c *Context, m ir.Module) error {
		if a := c.address(m.Data); m.Hash != a {
			return fmt.Errorf("module hash %s is not the address %s of its payload", m.Hash, a)
		}
		return nil
	}}
	// CoreDecodes: the payload is a decodable CORE module.
	CoreDecodes = Invariant{"core-decodes", func(c *Context, m ir.Module) error {
		if m.IR != ir.CORE && m.IR != ir.ELAB {
			return fmt.Errorf("IR is %s, not CORE", m.IR)
		}
		_, err := c.decodeCore(m.Data)
		return err
	}}
)

// Status is what a pass did to a module.
type Status string

const (
	// Transformed: the pass rewrote the module; the relation is checked.
	Transformed Status = "transformed"
	// Checked: the pass verified or analysed the module without changing it.
	Checked Status = "checked"
	// Domain: a domain pass computed an artifact or a report from the
	// module's typed domain view without changing it.
	Domain Status = "domain"
	// Declined: the pass did not run on this module; Reason says why.
	Declined Status = "declined"
	// Unverified: the pass ran (in the backend) but no checker can
	// validate its change; Reason says what is missing.
	Unverified Status = "unverified"
)

// Relation is the checked relation between a pass's input and output.
type Relation string

const (
	// Identity: the output is the input, byte for byte.
	Identity Relation = "identity"
	// KernelReadmitted: the output is a CORE module the kernel admits
	// (well-typed, every obligation's certificate replayed).
	KernelReadmitted Relation = "kernel-readmitted"
	// ProofErased: the input is a module the kernel admits and the output
	// is that module with its proof terms erased (core.EraseProofs).
	ProofErased Relation = "proof-erased"
	// BackendValidated: the backend stages' changes are justified by the
	// claims of a validation certificate (cert.ReflCert, the artifact),
	// which its verifier re-checks from their payloads.
	BackendValidated Relation = "backend"
)

// Outcome is what a pass reports. Artifact is the canonical CBOR record of
// what the pass established (checks) or computed (analyses). Fields are
// the manifest fields a report pass contributes (recorded under its name).
type Outcome struct {
	Module      ir.Module
	Status      Status
	Reason      string
	Artifact    []byte
	Diagnostics []Diagnostic
	Fields      map[string]any
}

// Pass is the contract of every registered pass. Run must not mutate its
// input payload.
type Pass interface {
	Name() string
	In() ir.IRKind
	Out() ir.IRKind
	// DependsOn names the passes that must run before this one.
	DependsOn() []string
	Preconditions() []Invariant
	Postconditions() []Invariant
	// Rewrites is the relation the pass's changes are checked against
	// when it transforms a module ("" when it never transforms).
	Rewrites() Relation
	Run(*Context, ir.Module) (Outcome, error)
}

// Result is a pass outcome with its checked certificate (zero when the pass
// declined).
type Result struct {
	Outcome
	Relation    Relation
	Certificate cert.Certificate
}

// Execute runs p on m and checks the result independently of p.
func Execute(c *Context, p Pass, m ir.Module) (Result, error) {
	for _, inv := range p.Preconditions() {
		if err := inv.Check(c, m); err != nil {
			return Result{}, fmt.Errorf("pass %s: precondition %s: %w", p.Name(), inv.Name, err)
		}
	}
	out, err := p.Run(c, m)
	if err != nil {
		return Result{}, fmt.Errorf("pass %s: %w", p.Name(), err)
	}
	res := Result{Outcome: out}
	switch out.Status {
	case Declined:
		if out.Reason == "" {
			return Result{}, fmt.Errorf("pass %s declined without a reason", p.Name())
		}
		if !bytes.Equal(out.Module.Data, m.Data) || out.Module.Hash != m.Hash {
			return Result{}, fmt.Errorf("pass %s declined but changed the module", p.Name())
		}
		return res, nil
	case Checked, Domain:
		res.Relation = Identity
	case Transformed:
		res.Relation = p.Rewrites()
		if res.Relation == "" {
			return Result{}, fmt.Errorf("pass %s transformed the module but declares no relation", p.Name())
		}
	default:
		return Result{}, fmt.Errorf("pass %s reported status %q", p.Name(), out.Status)
	}
	for _, inv := range p.Postconditions() {
		if err := inv.Check(c, out.Module); err != nil {
			return Result{}, fmt.Errorf("pass %s: postcondition %s: %w", p.Name(), inv.Name, err)
		}
	}
	before, after := c.address(m.Data), c.address(out.Module.Data)
	// Translation validation: a rewrite whose relation does not hold is
	// refused, and the pass declines with the checker's reason.
	if err := checkRelation(res.Relation, m, out.Module, before, after, &c.checker); err != nil {
		if out.Status == Transformed {
			return Result{Outcome: Outcome{Module: m, Status: Declined, Reason: "rewrite refused: " + err.Error(),
				Diagnostics: out.Diagnostics}}, nil
		}
		return Result{}, fmt.Errorf("pass %s: %w", p.Name(), err)
	}
	artifact := hash.Bytes(out.Artifact)
	res.Certificate = CertifyAddresses(p.Name(), res.Relation, before, after, artifact)
	if err := CheckAddresses(p.Name(), res.Relation, before, after, artifact, res.Certificate); err != nil {
		return Result{}, fmt.Errorf("pass %s: %w", p.Name(), err)
	}
	return res, nil
}

// Certificate fields of pass certificates.
const (
	certSolver  = "hilang-pass-relation"
	certChecker = "hilang-pass-checker-v2"
)

// Certify issues the certificate of a pass result: its proof is the
// canonical record of the pass, relation and addresses, its goal the
// address of that record.
func Certify(name string, rel Relation, before, after ir.Module, artifact []byte) cert.Certificate {
	return CertifyAddresses(name, rel, Address(before.Data), Address(after.Data), hash.Bytes(artifact))
}

// CertifyAddresses issues a pass certificate for content addresses.
func CertifyAddresses(name string, rel Relation, before, after, artifact hash.Hash) cert.Certificate {
	proof := proofRecord(name, rel, before, after, artifact)
	return cert.Certificate{
		Version: 1, Source: before, Goal: hash.Bytes(proof),
		Solver: certSolver + "/" + string(rel), Proof: proof, Checker: certChecker,
		EnvDigest: hash.Bytes([]byte(certChecker)),
	}
}

func proofRecord(name string, rel Relation, before, after, artifact hash.Hash) []byte {
	var e cbor.Encoder
	e.Map(5)
	e.Text("pass")
	e.Text(name)
	e.Text("after")
	e.ByteString(after[:])
	e.Text("before")
	e.ByteString(before[:])
	e.Text("artifact")
	e.ByteString(artifact[:])
	e.Text("relation")
	e.Text(string(rel))
	return []byte(e)
}

// Check accepts cv as the certificate of pass name's result only if it is
// the certificate of the record recomputed from before, after and the
// artifact, and the relation holds between before and after.
func Check(name string, rel Relation, before, after ir.Module, artifact []byte, cv cert.Certificate) error {
	if err := CheckAddresses(name, rel, Address(before.Data), Address(after.Data), hash.Bytes(artifact), cv); err != nil {
		return err
	}
	return CheckRelation(rel, before, after)
}

// CheckAddresses checks cv against the pass record recomputed from the
// given addresses: its goal, proof, source and solver must all be that
// record's.
func CheckAddresses(name string, rel Relation, before, after, artifact hash.Hash, cv cert.Certificate) error {
	proof := proofRecord(name, rel, before, after, artifact)
	if err := cv.Verify(hash.Bytes(proof)); err != nil {
		return fmt.Errorf("certificate: %w", err)
	}
	if !bytes.Equal(cv.Proof, proof) || cv.Source != before || cv.Solver != certSolver+"/"+string(rel) || cv.Checker != certChecker {
		return errors.New("certificate: not the certificate of this pass result")
	}
	return nil
}

// CheckRelation re-establishes rel between before and after from their
// bytes alone.
func CheckRelation(rel Relation, before, after ir.Module) error {
	return checkRelation(rel, before, after, Address(before.Data), Address(after.Data), nil)
}

// checkRelation is CheckRelation given the addresses of before's and
// after's payloads, decoding with dec (nil: a fresh decode).
func checkRelation(rel Relation, before, after ir.Module, beforeAddress, afterAddress hash.Hash, dec *core.Decoder) error {
	switch rel {
	case Identity:
		if !bytes.Equal(before.Data, after.Data) || before.IR != after.IR {
			return errors.New("identity: the output differs from the input")
		}
		return nil
	case KernelReadmitted:
		if after.IR != ir.CORE && after.IR != ir.ELAB {
			return fmt.Errorf("kernel re-admission: the output IR is %s", after.IR)
		}
		if _, err := core.CheckAndDecode(ir.Module{IR: after.IR, Hash: afterAddress, Data: after.Data}, dec); err != nil {
			return fmt.Errorf("kernel re-admission: %w", err)
		}
		return nil
	case ProofErased:
		if err := core.Check(ir.Module{IR: before.IR, Hash: beforeAddress, Data: before.Data}); err != nil {
			return fmt.Errorf("proof erasure: the input is not admitted: %w", err)
		}
		md, err := core.DecodeData(before.Data)
		if err != nil {
			return fmt.Errorf("proof erasure: %w", err)
		}
		erased, _ := core.EraseProofs(md)
		if !bytes.Equal(core.Encode(erased), after.Data) {
			return errors.New("proof erasure: the output is not the input with its proofs erased")
		}
		return nil
	}
	return fmt.Errorf("no checker for relation %q", rel)
}

// Registry is the set of named passes, ordered by declared dependencies.
type Registry struct {
	mu     sync.RWMutex
	passes map[string]Pass
	tie    map[string]int // tie-break rank among ready passes
	order  []string
}

// NewRegistry creates an empty registry.
func NewRegistry() *Registry { return &Registry{passes: map[string]Pass{}, tie: map[string]int{}} }

// Register adds a pass; rank orders it among passes whose dependencies are
// equally satisfied. Duplicate names are an error.
func (r *Registry) Register(p Pass, rank int) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.passes[p.Name()]; exists {
		return fmt.Errorf("duplicate pass %s", p.Name())
	}
	r.passes[p.Name()] = p
	r.tie[p.Name()] = rank
	r.order = nil
	return nil
}

// Get returns a pass by name.
func (r *Registry) Get(name string) (Pass, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	p, ok := r.passes[name]
	return p, ok
}

// Len returns the number of registered passes.
func (r *Registry) Len() int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.passes)
}

// Order returns the pass names topologically sorted by their declared
// dependencies (§4.3 rule 1); among passes ready at the same time, the
// lower rank goes first. It fails on an unknown dependency or a cycle.
func (r *Registry) Order() ([]string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.order != nil {
		return slices.Clone(r.order), nil
	}
	indegree := make(map[string]int, len(r.passes))
	users := map[string][]string{}
	for name, p := range r.passes {
		for _, dep := range p.DependsOn() {
			if _, ok := r.passes[dep]; !ok {
				return nil, fmt.Errorf("pass %s depends on unknown pass %s", name, dep)
			}
			indegree[name]++
			users[dep] = append(users[dep], name)
		}
	}
	var ready []string
	for name := range r.passes {
		if indegree[name] == 0 {
			ready = append(ready, name)
		}
	}
	order := make([]string, 0, len(r.passes))
	for len(ready) > 0 {
		slices.SortFunc(ready, func(a, b string) int {
			if d := r.tie[a] - r.tie[b]; d != 0 {
				return d
			}
			return strings.Compare(a, b)
		})
		next := ready[0]
		ready = ready[1:]
		order = append(order, next)
		for _, u := range users[next] {
			if indegree[u]--; indegree[u] == 0 {
				ready = append(ready, u)
			}
		}
	}
	if len(order) != len(r.passes) {
		var cyclic []string
		for name := range r.passes {
			if indegree[name] > 0 {
				cyclic = append(cyclic, name)
			}
		}
		slices.Sort(cyclic)
		return nil, fmt.Errorf("pass dependencies form a cycle among %s", strings.Join(cyclic, ", "))
	}
	r.order = order
	return slices.Clone(order), nil
}

// All returns every registered pass in dependency order.
func (r *Registry) All() ([]Pass, error) {
	order, err := r.Order()
	if err != nil {
		return nil, err
	}
	out := make([]Pass, len(order))
	for i, name := range order {
		out[i], _ = r.Get(name)
	}
	return out, nil
}
