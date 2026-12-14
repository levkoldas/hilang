package proof

import (
	"fmt"
	"sort"

	"hilang/internal/core"
	"hilang/internal/domains"
	"hilang/internal/hash"
	"hilang/internal/ir"
)

// obligationDiag is a diagnostic at an obligation.
func obligationDiag(o core.Obligation, format string, args ...any) error {
	return domains.Diagnostic(DiagCode, o.Span, "obligation %d (%s, %s): %s", o.ID, o.Kind, o.Goal, fmt.Sprintf(format, args...))
}

// certificates indexes the module's certificates by content address.
func (l *Library) certificates() map[hash.Hash]*core.Certificate {
	out := make(map[hash.Hash]*core.Certificate, len(l.Data.Certificates))
	for i := range l.Data.Certificates {
		out[l.Data.Certificates[i].Hash()] = &l.Data.Certificates[i]
	}
	return out
}

// verifyObligations re-checks every obligation's certificate on the
// obligation's own goal and hypotheses.
func (l *Library) verifyObligations() error {
	certs := l.certificates()
	for _, o := range l.Data.Obligations {
		c := certs[o.CertHash]
		if !o.Discharged || c == nil {
			return obligationDiag(o, "no certificate discharges it")
		}
		if err := core.VerifyCertificate(c, o.Goal, o.Assumptions); err != nil {
			return obligationDiag(o, "%v", err)
		}
	}
	return nil
}

// Replay re-derives the module from its encoding and replays every proof
// and certificate in it twice (proof-replay-verify): the decoded module
// must have the same content address, every theorem's statement and
// proof must check in both runs, and both runs must agree. It returns the
// environment's content address and the replayed counts.
func (l *Library) Replay() (map[string]any, error) {
	data := core.Encode(*l.Data)
	env := hash.Bytes(data)
	for run := range 2 {
		md, err := core.DecodeData(data)
		if err != nil {
			return nil, err
		}
		if again := hash.Bytes(core.Encode(md)); again != env {
			return nil, fmt.Errorf("proof: run %d: the module re-encodes to %s, not %s", run, again, env)
		}
		p := core.NewProver(&md)
		for _, t := range l.Theorems {
			if err := p.Check(t.Decl.Name); err != nil {
				return nil, domains.Diagnostic(DiagCode, t.Decl.Span, "%s does not replay: %v", t.Decl.Name, err)
			}
			goal, _, ok, err := p.Statement(t.Decl.Name)
			if err != nil {
				return nil, err
			}
			if ok && goal != t.Statement {
				return nil, domains.Diagnostic(DiagCode, t.Decl.Span, "%s replays to the statement %s, not %s", t.Decl.Name, goal, t.Statement)
			}
		}
	}
	if err := l.verifyObligations(); err != nil {
		return nil, err
	}
	return map[string]any{"env": env.String(), "theorems": uint64(len(l.Theorems)), "obligations": uint64(len(l.Data.Obligations))}, nil
}

// ExternalCheck re-checks the module outside the pipeline's kernel run
// (external-kernel-check): the full kernel admits the module decoded from
// its bytes alone, and every certificate replays in exact arithmetic on
// the obligation it is recorded for.
func (l *Library) ExternalCheck() (map[string]any, error) {
	data := core.Encode(*l.Data)
	if err := core.Check(ir.Module{IR: ir.CORE, Data: data, Hash: hash.Bytes(data)}); err != nil {
		return nil, fmt.Errorf("proof: the independent kernel run rejects the module: %w", err)
	}
	if err := l.verifyObligations(); err != nil {
		return nil, err
	}
	return map[string]any{"theorems": uint64(len(l.Theorems)), "certificates": uint64(len(l.Data.Certificates))}, nil
}

// CertBoundary is what one certificate establishes (zk-cert-check): the
// statement it is bound to, by digest, and the explicit trust boundary.
type CertBoundary struct {
	Obligation string `json:"obligation"`
	Goal       string `json:"goal_digest"`
	Checker    string `json:"checker"`
	Boundary   string `json:"boundary"`
}

// boundary is the caveat every certificate carries: it certifies that the
// checking ran on this statement, not anything the statement leaves out.
const boundary = "certifies that the kernel's checker accepts the refutation of this goal under these hypotheses; not the program's behaviour beyond the statement"

// CheckCerts binds every certificate to the statement it proves: its goal
// digest must be the digest of its obligation's goal (not of its own
// recorded goal), and its environment digest that of the obligation's
// hypotheses. A certificate proving another statement is rejected at the
// obligation.
func (l *Library) CheckCerts() ([]CertBoundary, error) {
	certs := l.certificates()
	var out []CertBoundary
	for _, o := range l.Data.Obligations {
		c := certs[o.CertHash]
		if c == nil {
			return nil, obligationDiag(o, "no certificate discharges it")
		}
		if c.Goal != hash.Bytes([]byte(o.Goal)) {
			return nil, obligationDiag(o, "its certificate proves the statement with digest %s, not this goal", c.Goal)
		}
		if err := core.VerifyCertificate(c, o.Goal, o.Assumptions); err != nil {
			return nil, obligationDiag(o, "%v", err)
		}
		out = append(out, CertBoundary{Obligation: fmt.Sprintf("%d:%s", o.ID, o.Kind), Goal: c.Goal.String(), Checker: c.Checker, Boundary: boundary})
	}
	return out, nil
}

// Compression is one theorem's proof before and after compression.
type Compression struct {
	Script     string `json:"script"`
	Before     int    `json:"before"`
	After      int    `json:"after"`
	Compressed bool   `json:"compressed"`
}

// Compress looks for a smaller proof of every local theorem with the
// search and accepts it only after the kernel checks it (proof-compress-
// verify): the compressed proof replaces the recorded one only when it
// has fewer nodes.
func (l *Library) Compress(found map[string]SearchResult) (map[string]Compression, error) {
	out := map[string]Compression{}
	for name, r := range found {
		c := Compression{Before: r.Recorded, After: r.Recorded}
		if r.Script != "" && r.ProofSize < r.Recorded {
			s, err := ParseScript(r.Script)
			if err != nil {
				return nil, err
			}
			p, err := l.prover.Prove(name, s.Tactics)
			if err != nil {
				return nil, fmt.Errorf("proof: %s: the compressed proof does not recheck: %w", name, err)
			}
			c.Script, c.After, c.Compressed = r.Script, ProofSize(p), true
		}
		out[name] = c
	}
	return out, nil
}

// Index indexes atoms by the digest of their statement (the formal
// obligation they prove, so two proofs of one statement share an entry)
// and by each declaration they depend on (proof-atom-index).
func Index(atoms []Atom) (map[string][]string, map[string][]string) {
	byStmt, byDep := map[string][]string{}, map[string][]string{}
	for _, a := range atoms {
		k := hash.Bytes([]byte(a.Statement)).String()
		byStmt[k] = append(byStmt[k], a.Name)
		for _, d := range append(append([]string{}, a.TypeDeps...), a.ProofDeps...) {
			byDep[d] = append(byDep[d], a.Name)
		}
	}
	for _, m := range []map[string][]string{byStmt, byDep} {
		for k := range m {
			sort.Strings(m[k])
		}
	}
	return byStmt, byDep
}

// Reuse classifies what each local theorem's proof reuses (provenance-
// safe-reuse): every cited declaration as proved here, imported from a
// library (re-certified by this module), a definition (unfolded), or an
// assumption (a conditional or vacuous theorem).
func (l *Library) Reuse() (map[string]map[string]string, error) {
	taint, err := l.Taint()
	if err != nil {
		return nil, err
	}
	out := map[string]map[string]string{}
	for _, t := range l.Theorems {
		if !t.Local {
			continue
		}
		m := map[string]string{}
		for _, d := range t.ProofDeps {
			switch s, theorem := taint[d]; {
			case !theorem:
				m[d] = "definition"
			case s == Conditional || s == Vacuous:
				m[d] = "assumed"
			default:
				m[d] = s
			}
		}
		out[t.Decl.Name] = m
	}
	return out, nil
}
